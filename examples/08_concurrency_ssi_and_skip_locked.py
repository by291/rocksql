#!/usr/bin/env python3
"""
08_concurrency_ssi_and_skip_locked.py — 双连接实机并发演示（零第三方依赖）

使用纯 Python 3 标准库实现的极简 PostgreSQL v3 协议客户端，同时开启两个独立
数据库连接，现场演示 RockSQL 两项硬核并发能力：

  Demo A — 真 SERIALIZABLE (SSI) 写偏斜检测（经典「值班医生」问题）：
    两位医生同时在岗，事务 A 和事务 B 同时检查「目前有 2 人在岗」后各自请假。
    在普通 Snapshot Isolation 下两人都会请假成功（导致 0 人在岗，破坏业务不变式）；
    RockSQL 的 SsiManager 会精准捕获 rw-antidependency 环并回滚后者（SQLSTATE 40001）！

  Demo B — FOR UPDATE SKIP LOCKED 无阻塞任务队列：
    Worker A 锁定任务 #1 处理期间，Worker B 并发拉取任务直接跳过被锁的 #1，
    零等待立刻领取任务 #2！

运行方式：
  python3 examples/08_concurrency_ssi_and_skip_locked.py --host 127.0.0.1 --port 7654
"""

from __future__ import annotations

import argparse
import socket
import struct
import sys
from typing import List, Optional, Tuple


class PgError(RuntimeError):
    def __init__(self, sqlstate: str, message: str) -> None:
        super().__init__(f"[{sqlstate}] {message}")
        self.sqlstate = sqlstate
        self.message = message


class MiniPgClient:
    """Zero-dependency PostgreSQL v3 Simple Query client over TCP or UDS."""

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

    def _read_msg(self) -> Tuple[str, bytes]:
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

    def query(self, sql: str) -> List[List[Optional[str]]]:
        data = sql.encode("utf-8") + b"\x00"
        self._sock.sendall(b"Q" + struct.pack("!I", len(data) + 4) + data)
        rows: List[List[Optional[str]]] = []
        err: Optional[PgError] = None
        while True:
            t, payload = self._read_msg()
            if t == "D":  # DataRow
                ncols = struct.unpack("!H", payload[:2])[0]
                pos = 2
                row: List[Optional[str]] = []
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
    print("\n=== Demo A: 真 SERIALIZABLE (SSI) 写偏斜检测（值班医生问题） ===")
    setup = MiniPgClient(host, port)
    setup.query("DROP TABLE IF EXISTS ex_oncall_doctors")
    setup.query(
        "CREATE TABLE ex_oncall_doctors ("
        "  doc_id INT PRIMARY KEY, name TEXT NOT NULL, on_call BOOLEAN NOT NULL"
        ")"
    )
    setup.query(
        "INSERT INTO ex_oncall_doctors VALUES "
        "(1, 'Dr. Alice', true), (2, 'Dr. Bob', true)"
    )
    setup.close()

    tx_a = MiniPgClient(host, port)
    tx_b = MiniPgClient(host, port)
    try:
        tx_a.query("BEGIN ISOLATION LEVEL SERIALIZABLE")
        tx_b.query("BEGIN ISOLATION LEVEL SERIALIZABLE")

        cnt_a = tx_a.query("SELECT COUNT(*) FROM ex_oncall_doctors WHERE on_call = true")[0][0]
        cnt_b = tx_b.query("SELECT COUNT(*) FROM ex_oncall_doctors WHERE on_call = true")[0][0]
        print(f"  [Session A] 查到当前在岗人数 = {cnt_a}（>= 2，认为自己可以请假）")
        print(f"  [Session B] 查到当前在岗人数 = {cnt_b}（>= 2，认为自己也可以请假）")

        tx_a.query("UPDATE ex_oncall_doctors SET on_call = false WHERE doc_id = 1")
        tx_b.query("UPDATE ex_oncall_doctors SET on_call = false WHERE doc_id = 2")
        print("  [Session A] 将 Dr. Alice 设为离岗；[Session B] 将 Dr. Bob 设为离岗（修改不同行，无写写冲突）")

        tx_a.query("COMMIT")
        print("  [Session A] COMMIT 成功！")

        try:
            tx_b.query("COMMIT")
            raise AssertionError("Expected SSI serialization failure 40001!")
        except PgError as e:
            print(f"  [Session B] COMMIT 被 SSI 精准拦截 -> {e}")
            assert e.sqlstate == "40001", f"Expected 40001, got {e.sqlstate}"

        check = MiniPgClient(host, port)
        remaining = check.query("SELECT doc_id, name, on_call FROM ex_oncall_doctors ORDER BY doc_id")
        print(f"  [结果校验] 最终值班表（至少保留 1 人在岗）：{remaining}")
        check.query("DROP TABLE ex_oncall_doctors")
        check.close()
    finally:
        tx_a.close()
        tx_b.close()


def run_demo_skip_locked(host: str, port: int) -> None:
    print("\n=== Demo B: FOR UPDATE SKIP LOCKED 无阻塞任务队列 ===")
    setup = MiniPgClient(host, port)
    setup.query("DROP TABLE IF EXISTS ex_job_queue")
    setup.query(
        "CREATE TABLE ex_job_queue ("
        "  job_id INT PRIMARY KEY, payload TEXT NOT NULL, state TEXT NOT NULL"
        ")"
    )
    setup.query(
        "INSERT INTO ex_job_queue VALUES "
        "(1, 'send_email', 'pending'), "
        "(2, 'build_report', 'pending'), "
        "(3, 'sync_metrics', 'pending')"
    )
    setup.close()

    worker_a = MiniPgClient(host, port)
    worker_b = MiniPgClient(host, port)
    try:
        worker_a.query("BEGIN")
        job_a = worker_a.query(
            "SELECT job_id, payload FROM ex_job_queue "
            "WHERE state = 'pending' ORDER BY job_id LIMIT 1 FOR UPDATE SKIP LOCKED"
        )
        print(f"  [Worker A] 抢占并锁定任务 -> {job_a}")

        worker_b.query("BEGIN")
        job_b = worker_b.query(
            "SELECT job_id, payload FROM ex_job_queue "
            "WHERE state = 'pending' ORDER BY job_id LIMIT 1 FOR UPDATE SKIP LOCKED"
        )
        print(f"  [Worker B] 零等待跳过已锁任务，直接抢占 -> {job_b}")
        assert job_a[0][0] == "1" and job_b[0][0] == "2"

        worker_a.query("UPDATE ex_job_queue SET state = 'done' WHERE job_id = 1")
        worker_b.query("UPDATE ex_job_queue SET state = 'done' WHERE job_id = 2")
        worker_a.query("COMMIT")
        worker_b.query("COMMIT")

        check = MiniPgClient(host, port)
        final_rows = check.query("SELECT job_id, payload, state FROM ex_job_queue ORDER BY job_id")
        print(f"  [结果校验] 队列最终状态：{final_rows}")
        check.query("DROP TABLE ex_job_queue")
        check.close()
    finally:
        worker_a.close()
        worker_b.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="RockSQL dual-connection concurrency demo")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7654)
    args = parser.parse_args()

    run_demo_ssi(args.host, args.port)
    run_demo_skip_locked(args.host, args.port)
    print("\nAll concurrency demos PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
