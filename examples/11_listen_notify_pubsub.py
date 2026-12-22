#!/usr/bin/env python3
"""
11_listen_notify_pubsub.py — Native Transactional LISTEN / NOTIFY Showcase

Uses a tiny zero-dependency PostgreSQL v3 Simple Query client built purely on
the Python 3 standard library to open concurrent sessions against
`rocksql-server` and demonstrate native transactional Pub/Sub:

  Demo A — Real-Time Idle Async Push & Transactional Semantics:
    A listener subscribes with `LISTEN order_events` and blocks on socket read
    (zero polling). A publisher runs a rolled-back transaction (silent), a
    nested `SAVEPOINT` rollback (cancels only the inner notify), and a
    committed `NOTIFY` + `pg_notify(...)` pair. The idle listener receives the
    PostgreSQL v3 `NotificationResponse` ('A') frames immediately upon COMMIT.

  Demo B — Reactive Event-Driven Job Queue (`LISTEN/NOTIFY` + `SKIP LOCKED`):
    A producer inserts a new job and calls `pg_notify('job_queue', ...)` in the
    SAME atomic transaction. The idle worker wakes up instantly on the `'A'`
    push, immediately sees the committed row (commit-before-notify MVCC
    visibility), claims it with `FOR UPDATE SKIP LOCKED`, and prints live
    telemetry from `pg_catalog.rocksql_notify_stats`.

Usage:
  python3 examples/11_listen_notify_pubsub.py --host 127.0.0.1 --port 7654
"""

from __future__ import annotations

import argparse
import select
import socket
import struct
import sys
import threading
import time
from dataclasses import dataclass


class PgError(RuntimeError):
    def __init__(self, sqlstate: str, message: str) -> None:
        super().__init__(f"[{sqlstate}] {message}")
        self.sqlstate = sqlstate
        self.message = message


@dataclass
class PgNotification:
    sender_pid: int
    channel: str
    payload: str


class MiniPgNotifyClient:
    """Zero-dependency PostgreSQL v3 client with async `'A'` notification support."""

    def __init__(self, host: str, port: int, user: str = "postgres") -> None:
        self._sock = socket.create_connection((host, port), timeout=10.0)
        self.backend_pid: int = 0
        self.notifications: list[PgNotification] = []
        self._startup(user)

    def close(self) -> None:
        try:
            self._sock.sendall(b"X" + struct.pack("!I", 4))
        except OSError:
            pass
        self._sock.close()

    def _recv_exact(self, n: int) -> bytes:
        chunks = []
        remaining = n
        while remaining > 0:
            data = self._sock.recv(remaining)
            if not data:
                raise EOFError("Connection closed by server")
            chunks.append(data)
            remaining -= len(data)
        return b"".join(chunks)

    def _read_msg(self) -> tuple[str, bytes]:
        header = self._recv_exact(5)
        msg_type = chr(header[0])
        length = struct.unpack("!I", header[1:5])[0]
        payload = self._recv_exact(length - 4) if length > 4 else b""
        return msg_type, payload

    @staticmethod
    def _parse_notification(payload: bytes) -> PgNotification:
        sender_pid = struct.unpack("!I", payload[:4])[0]
        ch_end = payload.index(0, 4)
        channel = payload[4:ch_end].decode("utf-8")
        pay_end = payload.index(0, ch_end + 1)
        body = payload[ch_end + 1 : pay_end].decode("utf-8")
        return PgNotification(sender_pid=sender_pid, channel=channel, payload=body)

    @staticmethod
    def _parse_error(payload: bytes) -> PgError:
        fields = {}
        idx = 0
        while idx < len(payload) and payload[idx] != 0:
            code = chr(payload[idx])
            end = payload.index(0, idx + 1)
            fields[code] = payload[idx + 1 : end].decode("utf-8", errors="replace")
            idx = end + 1
        return PgError(fields.get("C", "?????"), fields.get("M", "unknown error"))

    def _startup(self, user: str) -> None:
        body = (
            struct.pack("!I", 196608)
            + b"user\x00"
            + user.encode()
            + b"\x00database\x00postgres\x00\x00"
        )
        self._sock.sendall(struct.pack("!I", len(body) + 4) + body)
        while True:
            t, payload = self._read_msg()
            if t == "K":  # BackendKeyData
                self.backend_pid = struct.unpack("!I", payload[:4])[0]
            elif t == "Z":  # ReadyForQuery
                return
            elif t == "E":
                raise self._parse_error(payload)

    def query(self, sql: str) -> list[list[str | None]]:
        data = sql.encode("utf-8") + b"\x00"
        self._sock.sendall(b"Q" + struct.pack("!I", len(data) + 4) + data)
        rows: list[list[str | None]] = []
        err: PgError | None = None
        while True:
            t, payload = self._read_msg()
            if t == "A":  # NotificationResponse
                self.notifications.append(self._parse_notification(payload))
            elif t == "D":  # DataRow
                ncols = struct.unpack("!H", payload[:2])[0]
                pos = 2
                row: list[str | None] = []
                for _ in range(ncols):
                    flen = struct.unpack("!i", payload[pos : pos + 4])[0]
                    pos += 4
                    if flen == -1:
                        row.append(None)
                    else:
                        row.append(payload[pos : pos + flen].decode("utf-8"))
                        pos += flen
                rows.append(row)
            elif t == "E":
                err = self._parse_error(payload)
            elif t == "Z":  # ReadyForQuery
                if err is not None:
                    raise err
                return rows

    def wait_notification(self, timeout: float = 3.0) -> PgNotification:
        if self.notifications:
            return self.notifications.pop(0)
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Timed out waiting for async notification")
            readable, _, _ = select.select([self._sock], [], [], remaining)
            if not readable:
                raise TimeoutError("Timed out waiting for async notification")
            t, payload = self._read_msg()
            if t == "A":
                return self._parse_notification(payload)
            if t == "E":
                raise self._parse_error(payload)


def run_demo_transactional_pubsub(host: str, port: int) -> None:
    print("\n=== Demo A: Real-Time Idle Push & Transactional LISTEN / NOTIFY ===")
    listener = MiniPgNotifyClient(host, port)
    publisher = MiniPgNotifyClient(host, port)
    try:
        listener.query("LISTEN order_events")
        channels = [
            r[0] for r in listener.query("SELECT * FROM pg_listening_channels()")
        ]
        print(f"  [Listener pid={listener.backend_pid}] Active channels: {channels}")
        assert channels == ["order_events"]

        def publish_sequence() -> None:
            time.sleep(0.08)
            # 1. Rolled-back transaction never delivers.
            publisher.query("BEGIN")
            publisher.query("NOTIFY order_events, 'aborted-order'")
            publisher.query("ROLLBACK")

            # 2. Savepoint rollback cancels inner NOTIFY, keeps outer NOTIFY.
            publisher.query("BEGIN")
            publisher.query("NOTIFY order_events, 'order-1001:created'")
            publisher.query("SAVEPOINT sp_cancel")
            publisher.query("NOTIFY order_events, 'order-1001:discarded'")
            publisher.query("ROLLBACK TO SAVEPOINT sp_cancel")
            publisher.query("SELECT pg_notify('order_events', 'order-1001:paid')")
            publisher.query("COMMIT")

        t = threading.Thread(target=publish_sequence, daemon=True)
        t.start()

        n1 = listener.wait_notification(timeout=3.0)
        n2 = listener.wait_notification(timeout=3.0)
        t.join(timeout=3.0)

        print(
            f"  [Listener] Pushed #1: pid={n1.sender_pid} ch={n1.channel!r} payload={n1.payload!r}"
        )
        print(
            f"  [Listener] Pushed #2: pid={n2.sender_pid} ch={n2.channel!r} payload={n2.payload!r}"
        )
        assert n1.sender_pid == publisher.backend_pid
        assert n1.payload == "order-1001:created"
        assert n2.payload == "order-1001:paid"
        print(
            "  -> Verified: rolled-back & savepoint-aborted notifications suppressed; committed pair pushed live."
        )
    finally:
        listener.close()
        publisher.close()


def run_demo_reactive_job_queue(host: str, port: int) -> None:
    print(
        "\n=== Demo B: Reactive Job Queue (LISTEN/NOTIFY + FOR UPDATE SKIP LOCKED) ==="
    )
    setup = MiniPgNotifyClient(host, port)
    setup.query("DROP SCHEMA IF EXISTS pubsub_demo CASCADE")
    setup.query("CREATE SCHEMA pubsub_demo")
    setup.query("SET search_path TO pubsub_demo")
    setup.query(
        "CREATE TABLE job_queue ("
        "  job_id INT PRIMARY KEY, task TEXT NOT NULL, status TEXT NOT NULL"
        ")"
    )
    setup.close()

    worker = MiniPgNotifyClient(host, port)
    producer = MiniPgNotifyClient(host, port)
    try:
        worker.query("SET search_path TO pubsub_demo")
        producer.query("SET search_path TO pubsub_demo")

        worker.query("LISTEN job_queue_ch")
        print(
            f"  [Worker pid={worker.backend_pid}] Parked idle waiting on channel 'job_queue_ch'..."
        )

        def enqueue_job() -> None:
            time.sleep(0.08)
            producer.query("BEGIN")
            producer.query(
                "INSERT INTO job_queue VALUES (42, 'rebuild-hnsw-index', 'pending')"
            )
            producer.query("SELECT pg_notify('job_queue_ch', '42')")
            producer.query("COMMIT")

        t = threading.Thread(target=enqueue_job, daemon=True)
        t.start()

        # Worker wakes immediately on async `'A'` frame with zero polling.
        notif = worker.wait_notification(timeout=3.0)
        t.join(timeout=3.0)
        print(
            f"  [Worker] Woke up on async push: channel={notif.channel!r} job_id={notif.payload!r}"
        )
        assert notif.payload == "42"

        # Commit-before-notify MVCC visibility guarantees the inserted row is
        # immediately visible and lockable with `FOR UPDATE SKIP LOCKED`.
        worker.query("BEGIN")
        claimed = worker.query(
            "SELECT job_id, task FROM job_queue "
            "WHERE status = 'pending' ORDER BY job_id LIMIT 1 "
            "FOR UPDATE SKIP LOCKED"
        )
        assert claimed == [["42", "rebuild-hnsw-index"]], claimed
        worker.query("UPDATE job_queue SET status = 'done' WHERE job_id = 42")
        worker.query("COMMIT")
        print(f"  [Worker] Claimed & completed job: {claimed[0]}")

        stats = worker.query(
            "SELECT active_channels, active_listeners, total_published, "
            "total_delivered, total_dropped "
            "FROM pg_catalog.rocksql_notify_stats"
        )[0]
        print(
            f"  [Telemetry] rocksql_notify_stats -> channels={stats[0]}, "
            f"listeners={stats[1]}, published={stats[2]}, delivered={stats[3]}, "
            f"dropped={stats[4]}"
        )
        worker.query("UNLISTEN *")
    finally:
        worker.close()
        producer.close()
        cleanup = MiniPgNotifyClient(host, port)
        cleanup.query("DROP SCHEMA IF EXISTS pubsub_demo CASCADE")
        cleanup.close()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="RockSQL LISTEN/NOTIFY Pub/Sub Showcase"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7654)
    args = parser.parse_args()

    run_demo_transactional_pubsub(args.host, args.port)
    run_demo_reactive_job_queue(args.host, args.port)
    print("\nALL DEMOS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
