# =============================================================================
# tests/e2e/test_phase6_1_htap_isolation.py — Phase 6.1 Live Wire E2E Test
# =============================================================================
#
# Verifies Phase 6.1 HTAP Isolation Bleed-Stop over live PostgreSQL v3 wire:
#   - Explicit `--block-cache-bytes`, `--rocksdb-write-buffer-bytes`,
#     `--rocksdb-background-jobs`, and `--max-concurrent-olap-queries` flags.
#   - Concurrent `psycopg` OLAP storm (`HashJoin`/`HashAgg`/`Sort`),
#     `CREATE INDEX`, `ANALYZE`, and live OLTP point reads/updates + sequence
#     keyless inserts running simultaneously without stalls or errors.
# =============================================================================

from __future__ import annotations

import threading
from collections.abc import Callable

import psycopg

from conftest import RockSqlServer


def test_phase6_1_htap_isolation_live_wire(
    server_factory: Callable[..., RockSqlServer],
) -> None:
    server = server_factory(
        extra_args=[
            "--block-cache-bytes=4194304",
            "--rocksdb-write-buffer-bytes=8388608",
            "--rocksdb-background-jobs=2",
            "--max-concurrent-olap-queries=2",
            "--worker-threads=4",
            "--gc-interval-ms=200",
        ]
    )

    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "CREATE TABLE e2e_oltp (id INT PRIMARY KEY, bal INT, tag TEXT)"
            )
            cur.execute(
                "CREATE TABLE e2e_oltp_child ("
                "  cid INT PRIMARY KEY, pid INT REFERENCES e2e_oltp(id)"
                ")"
            )
            cur.execute(
                "INSERT INTO e2e_oltp "
                "SELECT g, 100, 'u_' || g::TEXT "
                "FROM generate_series(1, 200) AS g"
            )
            cur.execute(
                "INSERT INTO e2e_oltp_child "
                "SELECT g, g FROM generate_series(1, 200) AS g"
            )
            cur.execute(
                "CREATE TABLE e2e_dim (dk INT PRIMARY KEY, grp INT, pad TEXT)"
            )
            cur.execute(
                "INSERT INTO e2e_dim "
                "SELECT g, g % 10, repeat('D', 64) || g::TEXT "
                "FROM generate_series(1, 200) AS g"
            )
            cur.execute(
                "CREATE TABLE e2e_fact ("
                "  id INT PRIMARY KEY, dk INT, amt INT, pad TEXT"
                ")"
            )
            cur.execute(
                "INSERT INTO e2e_fact "
                "SELECT g, ((g - 1) % 200) + 1, (g % 50) + 1, "
                "       repeat('F', 180) || g::TEXT "
                "FROM generate_series(1, 4500) AS g"
            )
            cur.execute("CREATE TABLE e2e_log (w INT, seq_v BIGINT)")
            cur.execute("CREATE SEQUENCE e2e_seq START 1")
            cur.execute("ANALYZE e2e_oltp")
            cur.execute("ANALYZE e2e_dim")
            cur.execute("ANALYZE e2e_fact")

            cur.execute(
                "SELECT COUNT(*), SUM(f.amt) "
                "FROM e2e_fact f JOIN e2e_dim d ON f.dk = d.dk"
            )
            expected_cnt, expected_sum = cur.fetchone()
            assert expected_cnt == 4500
            assert expected_sum > 0

    errors: list[str] = []
    err_lock = threading.Lock()

    def record_err(msg: str) -> None:
        with err_lock:
            errors.append(msg)

    def olap_worker(worker_idx: int) -> None:
        try:
            with server.connect(autocommit=True) as c:
                with c.cursor() as cur:
                    for i in range(4):
                        if i % 2 == 0:
                            cur.execute(
                                "SELECT COUNT(*), SUM(f.amt) "
                                "FROM e2e_fact f JOIN e2e_dim d ON f.dk = d.dk"
                            )
                        else:
                            cur.execute(
                                "WITH g AS ("
                                "  SELECT d.grp, COUNT(*) AS c, SUM(f.amt) AS s "
                                "  FROM e2e_fact f JOIN e2e_dim d ON f.dk = d.dk "
                                "  GROUP BY d.grp"
                                ") SELECT SUM(c), SUM(s) FROM g"
                            )
                        cnt, total = cur.fetchone()
                        if cnt != expected_cnt or total != expected_sum:
                            record_err(
                                f"OLAP worker {worker_idx} mismatch: {(cnt, total)}"
                            )
                            return
        except Exception as exc:  # noqa: BLE001
            record_err(f"OLAP worker {worker_idx} raised: {exc}")

    def ddl_worker() -> None:
        try:
            with server.connect(autocommit=True) as c:
                with c.cursor() as cur:
                    cur.execute("CREATE INDEX idx_e2e_fact_dk ON e2e_fact (dk)")
                    cur.execute("ANALYZE e2e_fact")
        except Exception as exc:  # noqa: BLE001
            record_err(f"DDL worker raised: {exc}")

    def oltp_worker(worker_idx: int) -> None:
        try:
            with server.connect(autocommit=True) as c:
                with c.cursor() as cur:
                    for i in range(25):
                        acct_id = 1 + worker_idx * 60 + (i % 50)
                        cur.execute(
                            "SELECT bal FROM e2e_oltp WHERE id = %t",
                            (acct_id,),
                        )
                        row = cur.fetchone()
                        if row is None:
                            record_err(f"OLTP SELECT missing id={acct_id}")
                            return
                        cur.execute(
                            "UPDATE e2e_oltp SET bal = bal + 1 WHERE id = %t",
                            (acct_id,),
                        )
                        cur.execute(
                            "INSERT INTO e2e_log VALUES (%t, nextval('e2e_seq'))",
                            (worker_idx,),
                        )
        except Exception as exc:  # noqa: BLE001
            record_err(f"OLTP worker {worker_idx} raised: {exc}")

    threads = [
        threading.Thread(target=olap_worker, args=(i,)) for i in range(3)
    ]
    threads.append(threading.Thread(target=ddl_worker))
    threads.extend(
        threading.Thread(target=oltp_worker, args=(i,)) for i in range(2)
    )

    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60.0)
        assert not t.is_alive(), "Worker thread hung during mixed HTAP storm"

    assert not errors, f"HTAP live wire errors: {errors}"

    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*), COUNT(DISTINCT seq_v) FROM e2e_log")
            cnt, distinct_cnt = cur.fetchone()
            assert cnt == 50
            assert distinct_cnt == 50

            cur.execute("SELECT SUM(bal) FROM e2e_oltp")
            total_bal = cur.fetchone()[0]
            assert total_bal == 200 * 100 + 50
