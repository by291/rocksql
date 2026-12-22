#!/usr/bin/env python3
"""
08_concurrency_ssi_and_skip_locked.py — Dual-Connection Concurrency Showcase

Uses a tiny zero-dependency PostgreSQL v3 Simple Query client built purely on
the Python 3 standard library to open two concurrent sessions against
`rocksql-server` and demonstrate two core concurrency capabilities:

  Demo A — True SERIALIZABLE (SSI) Write-Skew Detection (On-Call Doctors):
    Two doctors are on call (`on_call = true`). Session A and Session B both
    verify `COUNT(*) >= 2` and independently mark themselves off duty (updating
    disjoint rows, so there is no write-write conflict). Plain Snapshot
    Isolation allows both commits, leaving 0 doctors on call; RockSQL's
    `SsiManager` detects the rw-antidependency cycle and aborts Session B with
    SQLSTATE `40001`.

  Demo B — Non-Blocking Job Queue (`FOR UPDATE SKIP LOCKED`):
    While Worker A holds a row lock on job #1, Worker B concurrently claims
    the next available pending job (#2) immediately with zero blocking.

Usage:
  python3 examples/08_concurrency_ssi_and_skip_locked.py --host 127.0.0.1 --port 7654
"""

from __future__ import annotations

import argparse
import socket
import struct
import sys


class PgError(RuntimeError):
    def __init__(self, sqlstate: str, message: str) -> None:
        super().__init__(f"[{sqlstate}] {message}")
        self.sqlstate = sqlstate
        self.message = message


class MiniPgClient:
    """Zero-dependency PostgreSQL v3 Simple Query client over TCP."""

    def __init__(self, host: str, port: int, user: str = "postgres") -> None:
        self._sock = socket.create_connection((host, port), timeout=10.0)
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

    def _startup(self, user: str) -> None:
        body = (
            struct.pack("!I", 196608)  # protocol 3.0
            + b"user\x00"
            + user.encode()
            + b"\x00database\x00postgres\x00\x00"
        )
        self._sock.sendall(struct.pack("!I", len(body) + 4) + body)
        while True:
            t, payload = self._read_msg()
            if t == "Z":  # ReadyForQuery
                return
            if t == "E":
                raise self._parse_error(payload)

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

    def query(self, sql: str) -> list[list[str | None]]:
        data = sql.encode("utf-8") + b"\x00"
        self._sock.sendall(b"Q" + struct.pack("!I", len(data) + 4) + data)
        rows: list[list[str | None]] = []
        err: PgError | None = None
        while True:
            t, payload = self._read_msg()
            if t == "D":  # DataRow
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


def run_demo_ssi(host: str, port: int) -> None:
    print("\n=== Demo A: True SERIALIZABLE (SSI) Write-Skew Detection ===")
    setup = MiniPgClient(host, port)
    setup.query("DROP SCHEMA IF EXISTS concurrency CASCADE")
    setup.query("CREATE SCHEMA concurrency")
    setup.query("SET search_path TO concurrency")
    setup.query(
        "CREATE TABLE oncall_doctors ("
        "  doc_id INT PRIMARY KEY, name TEXT NOT NULL, on_call BOOLEAN NOT NULL"
        ")"
    )
    setup.query(
        "INSERT INTO oncall_doctors VALUES (1, 'Dr. Alice', true), (2, 'Dr. Bob', true)"
    )
    setup.close()

    tx_a = MiniPgClient(host, port)
    tx_b = MiniPgClient(host, port)
    try:
        tx_a.query("SET search_path TO concurrency")
        tx_b.query("SET search_path TO concurrency")
        tx_a.query("BEGIN ISOLATION LEVEL SERIALIZABLE")
        tx_b.query("BEGIN ISOLATION LEVEL SERIALIZABLE")

        cnt_a = tx_a.query("SELECT COUNT(*) FROM oncall_doctors WHERE on_call = true")[
            0
        ][0]
        cnt_b = tx_b.query("SELECT COUNT(*) FROM oncall_doctors WHERE on_call = true")[
            0
        ][0]
        print(
            f"  [Session A] Observed on-call count = {cnt_a} (>= 2, safe to go off duty)"
        )
        print(
            f"  [Session B] Observed on-call count = {cnt_b} (>= 2, safe to go off duty)"
        )

        tx_a.query("UPDATE oncall_doctors SET on_call = false WHERE doc_id = 1")
        tx_b.query("UPDATE oncall_doctors SET on_call = false WHERE doc_id = 2")
        print(
            "  [Session A] Marks Dr. Alice off duty; [Session B] Marks Dr. Bob off duty (disjoint rows)"
        )

        tx_a.query("COMMIT")
        print("  [Session A] COMMIT succeeded.")

        try:
            tx_b.query("COMMIT")
            raise AssertionError("Expected SSI serialization failure 40001!")
        except PgError as e:
            print(f"  [Session B] COMMIT aborted by SSI -> {e}")
            assert e.sqlstate == "40001", f"Expected 40001, got {e.sqlstate}"

        check = MiniPgClient(host, port)
        check.query("SET search_path TO concurrency")
        remaining = check.query(
            "SELECT doc_id, name, on_call FROM oncall_doctors ORDER BY doc_id"
        )
        print(
            f"  [Verified] Final schedule (at least 1 doctor remains on call): {remaining}"
        )
        check.close()
    finally:
        tx_a.close()
        tx_b.close()


def run_demo_skip_locked(host: str, port: int) -> None:
    print("\n=== Demo B: Non-Blocking Job Queue (FOR UPDATE SKIP LOCKED) ===")
    setup = MiniPgClient(host, port)
    setup.query("CREATE SCHEMA IF NOT EXISTS concurrency")
    setup.query("SET search_path TO concurrency")
    setup.query("DROP TABLE IF EXISTS job_queue")
    setup.query(
        "CREATE TABLE job_queue ("
        "  job_id INT PRIMARY KEY, payload TEXT NOT NULL, state TEXT NOT NULL"
        ")"
    )
    setup.query(
        "INSERT INTO job_queue VALUES "
        "(1, 'send_email', 'pending'), "
        "(2, 'build_report', 'pending'), "
        "(3, 'sync_metrics', 'pending')"
    )
    setup.close()

    worker_a = MiniPgClient(host, port)
    worker_b = MiniPgClient(host, port)
    try:
        worker_a.query("SET search_path TO concurrency")
        worker_b.query("SET search_path TO concurrency")

        worker_a.query("BEGIN")
        job_a = worker_a.query(
            "SELECT job_id, payload FROM job_queue "
            "WHERE state = 'pending' ORDER BY job_id LIMIT 1 FOR UPDATE SKIP LOCKED"
        )
        print(f"  [Worker A] Claimed and locked job -> {job_a}")

        worker_b.query("BEGIN")
        job_b = worker_b.query(
            "SELECT job_id, payload FROM job_queue "
            "WHERE state = 'pending' ORDER BY job_id LIMIT 1 FOR UPDATE SKIP LOCKED"
        )
        print(f"  [Worker B] Skipped locked row without blocking, claimed -> {job_b}")
        assert job_a[0][0] == "1" and job_b[0][0] == "2"

        worker_a.query("UPDATE job_queue SET state = 'done' WHERE job_id = 1")
        worker_b.query("UPDATE job_queue SET state = 'done' WHERE job_id = 2")
        worker_a.query("COMMIT")
        worker_b.query("COMMIT")

        check = MiniPgClient(host, port)
        check.query("SET search_path TO concurrency")
        final_rows = check.query(
            "SELECT job_id, payload, state FROM job_queue ORDER BY job_id"
        )
        print(f"  [Verified] Final job queue state: {final_rows}")
        check.query("RESET search_path")
        check.query("DROP SCHEMA concurrency CASCADE")
        check.close()
    finally:
        worker_a.close()
        worker_b.close()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="RockSQL dual-connection concurrency demo"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7654)
    args = parser.parse_args()

    run_demo_ssi(args.host, args.port)
    run_demo_skip_locked(args.host, args.port)
    print("\nAll concurrency demos PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
