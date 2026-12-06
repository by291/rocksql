# =============================================================================
# tests/e2e/test_phase6_3_memory_governance.py — Phase 6.3 Live Wire E2E Test
# =============================================================================
#
# Exercises Phase 6.3 (H7 Unified Memory Governance & OLTP-Shielded Arbitration)
# over live PostgreSQL v3 TCP wire:
#   1. `--total-memory-budget=67108864` (64 MiB): verifies `SHOW
#      total_memory_budget` / `SHOW max_query_memory`, `55P02` rejection on
#      `SET`, `0A000` preservation on `SET server_version`, OLTP `TopN LIMIT 20`
#      zero-spill shielding under concurrent OLAP storm, and spillable
#      `UPDATE ... FROM` / `DELETE ... USING` under `SET work_mem = '64KB'`.
#   2. `--max-query-memory=262144` (256 KiB): verifies `53200 out_of_memory` on
#      runaway uncorrelated `ARRAY(SELECT ...)` subquery cache + clean session
#      recovery, and zero-buffer `EXPLAIN ANALYZE` success on >500 KiB output.
# =============================================================================

from __future__ import annotations

import threading
from collections.abc import Callable

import psycopg
import pytest

from conftest import PgRawClient, RockSqlServer


def test_phase6_3_unified_budget_and_oltp_shield_live_wire(
    server_factory: Callable[..., RockSqlServer],
) -> None:
    server = server_factory(
        extra_args=[
            "--total-memory-budget=67108864",  # 64 MiB -> 32 MiB query budget
            "--worker-threads=4",
            "--gc-interval-ms=0",
        ]
    )

    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            # 1. Verify read-only `SHOW` observability & `55P02` vs `0A000`.
            cur.execute("SHOW total_memory_budget")
            assert cur.fetchone() == ("64MB",)

            cur.execute("SHOW max_query_memory")
            assert cur.fetchone() == ("32MB",)

            with pytest.raises(psycopg.errors.CantChangeRuntimeParam):
                cur.execute("SET max_query_memory = '16MB'")

            with pytest.raises(psycopg.errors.FeatureNotSupported):
                cur.execute("SET server_version = '17.0'")

            # 2. Seed OLAP table (> 4096 rows) and OLTP table (< 4096 rows).
            cur.execute(
                "CREATE TABLE p63_olap (id INT PRIMARY KEY, grp INT, pad TEXT)"
            )
            cur.execute(
                "INSERT INTO p63_olap "
                "SELECT g, g % 800, repeat('A', 200) || g::TEXT "
                "FROM generate_series(1, 5000) AS g"
            )
            cur.execute("ANALYZE p63_olap")

            cur.execute(
                "CREATE TABLE p63_oltp (id INT PRIMARY KEY, pad TEXT)"
            )
            cur.execute(
                "INSERT INTO p63_oltp "
                "SELECT g, repeat('B', 200) || g::TEXT "
                "FROM generate_series(1, 200) AS g"
            )
            cur.execute("ANALYZE p63_oltp")

            # 3. Spillable `UPDATE ... FROM` & `DELETE ... USING` under 64 KiB.
            cur.execute("CREATE TABLE p63_t (id TEXT PRIMARY KEY, v INT)")
            cur.execute("CREATE TABLE p63_s (k TEXT, d INT)")
            cur.execute(
                "INSERT INTO p63_t "
                "SELECT repeat('K', 64) || g::TEXT, 1 "
                "FROM generate_series(1, 500) AS g"
            )
            cur.execute(
                "INSERT INTO p63_s "
                "SELECT repeat('K', 64) || ((g - 1) % 500 + 1)::TEXT, 5 "
                "FROM generate_series(1, 1000) AS g"
            )
            cur.execute("SET work_mem = '64KB'")
            cur.execute(
                "UPDATE p63_t SET v = p63_t.v + p63_s.d "
                "FROM p63_s WHERE p63_t.id = p63_s.k"
            )
            assert cur.rowcount == 500
            cur.execute("SELECT SUM(v) FROM p63_t")
            assert cur.fetchone() == (3000,)
            cur.execute(
                "DELETE FROM p63_t USING p63_s WHERE p63_t.id = p63_s.k"
            )
            assert cur.rowcount == 500
            cur.execute("RESET work_mem")

    # 4. Concurrent OLAP storm + OLTP `TopN LIMIT 20` zero-spill shielding.
    stop_event = threading.Event()
    olap_errors: list[Exception] = []

    def olap_worker() -> None:
        try:
            with server.connect(autocommit=True) as c:
                with c.cursor() as cur:
                    while not stop_event.is_set():
                        cur.execute(
                            "SELECT grp, COUNT(*), MAX(pad) "
                            "FROM p63_olap GROUP BY grp"
                        )
                        cur.fetchall()
        except Exception as exc:  # pragma: no cover - surfaced via assert
            olap_errors.append(exc)

    th = threading.Thread(target=olap_worker)
    th.start()
    try:
        with server.connect(autocommit=True) as oltp_conn:
            with oltp_conn.cursor() as cur:
                for _ in range(5):
                    cur.execute(
                        "EXPLAIN ANALYZE SELECT id, pad FROM p63_oltp "
                        "ORDER BY pad DESC LIMIT 20"
                    )
                    plan_text = "\n".join(r[0] for r in cur.fetchall())
                    assert "TopN" in plan_text, plan_text
                    assert "spill=" not in plan_text, plan_text
    finally:
        stop_event.set()
        th.join(timeout=15)

    assert not olap_errors, f"OLAP worker failed: {olap_errors}"


def test_phase6_3_non_spillable_oom_recovery_and_explain_discard_wire(
    server_factory: Callable[..., RockSqlServer],
) -> None:
    server = server_factory(
        extra_args=[
            "--max-query-memory=262144",  # 256 KiB tight ceiling
            "--worker-threads=4",
            "--gc-interval-ms=0",
        ]
    )

    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("SHOW max_query_memory")
            assert cur.fetchone() == ("256kB",)

            cur.execute(
                "CREATE TABLE p63_big (id INT PRIMARY KEY, pad TEXT NOT NULL)"
            )
            cur.execute(
                "INSERT INTO p63_big "
                "SELECT g, repeat('M', 2000) || g::TEXT "
                "FROM generate_series(1, 250) AS g"
            )

            # 1. Runaway uncorrelated `ARRAY(SELECT ...)` subquery (~500 KiB >
            #    256 KiB cap) fails cleanly with `53200 out_of_memory`.
            with pytest.raises(psycopg.errors.OutOfMemory):
                cur.execute(
                    "SELECT 1 WHERE (SELECT ARRAY(SELECT pad FROM p63_big)) "
                    "IS NOT NULL"
                )

            # 2. Connection stays completely healthy after `53200` OOM, and
            #    `EXPLAIN ANALYZE` on the 500 KiB result succeeds with 0
            #    result-buffer bytes via `discard_results = true`.
            cur.execute("EXPLAIN ANALYZE SELECT id, pad FROM p63_big")
            explain_rows = cur.fetchall()
            assert explain_rows
            assert "actual rows=250" in "\n".join(r[0] for r in explain_rows)

    # 3. Live-wire suspended in-transaction portal materialization hitting
    #    `53200 out_of_memory` -> `25P02` failed transaction -> `ROLLBACK` ->
    #    healthy recovery on the same connection.
    with PgRawClient("127.0.0.1", server.port) as cli:
        cli.startup("postgres", "rocksql")

        cli.send_simple_query("BEGIN")
        msgs, txn_st = cli.read_until_ready()
        assert txn_st == "T"

        cli.send_parse("s_p63_oom", "SELECT id, pad FROM p63_big")
        cli.send_bind("p_p63_oom", "s_p63_oom", [], [], [])
        cli.send_execute("p_p63_oom", max_rows=5)
        cli.send_sync()
        msgs, txn_st = cli.read_until_ready()
        assert txn_st == "T"
        assert len([p for t, p in msgs if t == "D"]) == 5
        assert any(t == "s" for t, _ in msgs)  # PortalSuspended

        # Interleaved query forces `MaterializeSuspendedInTxnPortals()` on the
        # remaining ~245 rows (~490 KiB > 256 KiB cap) -> `53200` + failed txn.
        cli.send_simple_query("SELECT 1")
        msgs, txn_st = cli.read_until_ready()
        assert txn_st == "E"
        err_payloads = [p for t, p in msgs if t == "E"]
        assert err_payloads and b"53200" in err_payloads[0]

        # Next command in failed transaction is rejected with `25P02`.
        cli.send_simple_query("SELECT 1")
        msgs, txn_st = cli.read_until_ready()
        assert txn_st == "E"
        err_payloads = [p for t, p in msgs if t == "E"]
        assert err_payloads and b"25P02" in err_payloads[0]

        # `ROLLBACK` releases all buffers and restores healthy `IDLE` state.
        cli.send_simple_query("ROLLBACK")
        msgs, txn_st = cli.read_until_ready()
        assert txn_st == "I"

        cli.send_simple_query("SELECT 42")
        msgs, txn_st = cli.read_until_ready()
        assert txn_st == "I"
        assert len([p for t, p in msgs if t == "D"]) == 1
