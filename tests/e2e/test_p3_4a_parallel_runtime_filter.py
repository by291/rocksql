# =============================================================================
# tests/e2e/test_p3_4a_parallel_runtime_filter.py — Phase 3.4a Wire E2E Suite
# =============================================================================
#
# Verifies Phase 3.4a end-to-end against live `rocksql-server` over the
# PostgreSQL wire protocol (`psycopg`):
#   1. Star-join Runtime Filter pushdown & parallel `HashAgg` (`EXPLAIN` /
#      `EXPLAIN ANALYZE` reporting `rf_build=`, `rf=`, `rf_filtered=`, and
#      `workers=`), matching `enable_runtime_filter = off` and
#      `max_parallel_workers_per_gather = 0` identically.
#   2. Transactional `SET`/`SHOW`/`RESET` GUC controls and `22023` validation.
#   3. Streaming server-side cursor (`itersize`) over parallel dependency
#      pipelines (`HashAgg` + `Sort` + `HashJoin`).
#   4. Tight `work_mem = '64kB'` parallel spill reconciliation over the wire.
# =============================================================================

from __future__ import annotations

import psycopg
import pytest

from conftest import PgRawClient, RockSqlServer


def _explain(cur: psycopg.Cursor, sql: str, analyze: bool = False) -> str:
    prefix = "EXPLAIN ANALYZE " if analyze else "EXPLAIN "
    cur.execute(prefix + sql)
    return "\n".join(row[0] for row in cur.fetchall())


def test_p3_4a_star_join_rf_parallel_explain_and_gucs_wire(
    server: RockSqlServer,
) -> None:
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "CREATE TABLE fact ("
                "  id INT PRIMARY KEY, da_id INT, db_id INT, val INT"
                ")"
            )
            cur.execute(
                "CREATE TABLE dim_a (id INT PRIMARY KEY, grp TEXT)"
            )
            cur.execute(
                "CREATE TABLE dim_b (id INT PRIMARY KEY, active BOOLEAN)"
            )
            cur.execute(
                "INSERT INTO fact "
                "SELECT g, (g % 200) + 1, (g % 100) + 1, (g * 7) % 500 "
                "FROM generate_series(1, 3000) AS g"
            )
            cur.execute(
                "INSERT INTO dim_a "
                "SELECT g, CASE WHEN g <= 10 THEN 'hot' ELSE 'cold' END "
                "FROM generate_series(1, 200) AS g"
            )
            cur.execute(
                "INSERT INTO dim_b "
                "SELECT g, (g % 10 = 0) FROM generate_series(1, 100) AS g"
            )
            cur.execute("ANALYZE fact")
            cur.execute("ANALYZE dim_a")
            cur.execute("ANALYZE dim_b")

            sql = (
                "SELECT a.id, COUNT(*), SUM(f.val) "
                "FROM fact f "
                "JOIN dim_a a ON f.da_id = a.id "
                "JOIN dim_b b ON f.db_id = b.id "
                "WHERE a.grp = 'hot' AND b.active "
                "GROUP BY a.id ORDER BY a.id"
            )

            cur.execute("SET max_parallel_workers_per_gather = 4")
            cur.execute("SET enable_runtime_filter = on")

            plan = _explain(cur, sql, analyze=True)
            assert "rf_build=" in plan, plan
            assert "rf=" in plan, plan
            assert "rf_filtered=" in plan, plan
            assert "workers=" in plan, plan

            cur.execute(sql)
            par_rf_rows = cur.fetchall()
            assert len(par_rf_rows) > 0

            cur.execute("SET enable_runtime_filter = off")
            cur.execute("SET max_parallel_workers_per_gather = 0")
            seq_plan = _explain(cur, sql, analyze=True)
            assert "workers=" not in seq_plan, seq_plan
            assert "rf_filtered=" not in seq_plan, seq_plan

            cur.execute(sql)
            assert cur.fetchall() == par_rf_rows

            # GUC SHOW / RESET / validation over wire.
            cur.execute("SHOW max_parallel_workers_per_gather")
            assert cur.fetchone() == ("0",)
            cur.execute("SHOW enable_runtime_filter")
            assert cur.fetchone() == ("off",)

            cur.execute("RESET max_parallel_workers_per_gather")
            cur.execute("RESET enable_runtime_filter")
            cur.execute("SHOW enable_runtime_filter")
            assert cur.fetchone() == ("on",)

            with pytest.raises(psycopg.errors.InvalidParameterValue):
                cur.execute("SET max_parallel_workers_per_gather = 99")
            with pytest.raises(psycopg.errors.InvalidParameterValue):
                cur.execute("SET enable_runtime_filter = invalid_bool")


def test_p3_4a_parallel_spill_and_streaming_cursor_wire(
    server: RockSqlServer,
) -> None:
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "CREATE TABLE sp ("
                "  id INT PRIMARY KEY, k INT, val INT, pad TEXT"
                ")"
            )
            cur.execute(
                "INSERT INTO sp "
                "SELECT g, g % 400, (g * 13) % 1000, repeat('Z', 120) "
                "FROM generate_series(1, 2500) AS g"
            )
            cur.execute("ANALYZE sp")

            agg_sql = (
                "SELECT k, COUNT(*), SUM(val), MIN(val), MAX(val) "
                "FROM sp GROUP BY k ORDER BY k"
            )

            cur.execute("SET work_mem = '64kB'")
            cur.execute("SET max_parallel_workers_per_gather = 0")
            cur.execute(agg_sql)
            seq_rows = cur.fetchall()

            cur.execute("SET max_parallel_workers_per_gather = 4")
            cur.execute(agg_sql)
            par_rows = cur.fetchall()
            assert par_rows == seq_rows
            assert len(par_rows) == 400

    # Verify streaming Extended Query Portal (`Execute(max_rows=50)`) pulling
    # incremental `PortalSuspended` batches after parallel dependency pipelines
    # (`HashAgg` + `Sort` under tight `work_mem = '64kB'`).
    with PgRawClient("127.0.0.1", server.port) as raw:
        raw.startup(user="rocksql", database="rocksql", drain=False)
        _, rfq = raw.read_until_ready()
        assert rfq == "I"

        raw.send_parse("s_guc1", "SET max_parallel_workers_per_gather = 4")
        raw.send_bind("p_guc1", "s_guc1")
        raw.send_execute("p_guc1", max_rows=0)
        raw.send_parse("s_guc2", "SET work_mem = '64kB'")
        raw.send_bind("p_guc2", "s_guc2")
        raw.send_execute("p_guc2", max_rows=0)
        raw.send_sync()
        _, rfq = raw.read_until_ready()
        assert rfq == "I"

        raw.send_parse("s_par", agg_sql)
        raw.send_bind("p_par", "s_par")
        raw.send_execute("p_par", max_rows=50)
        raw.send_sync()

        streamed: list[tuple[int, int, int, int, int]] = []
        pkts, rfq = raw.read_until_ready()
        assert rfq == "I"
        for tag, payload in pkts:
            if tag == "D":
                cols = PgRawClient.decode_data_row(payload)
                streamed.append(tuple(int(c) for c in cols))
        assert pkts[-1][0] == "s"
        assert len(streamed) == 50

        # Drain remaining 350 rows in 100-row portal batches.
        while True:
            raw.send_execute("p_par", max_rows=100)
            raw.send_sync()
            pkts, rfq = raw.read_until_ready()
            assert rfq == "I"
            for tag, payload in pkts:
                if tag == "D":
                    cols = PgRawClient.decode_data_row(payload)
                    streamed.append(tuple(int(c) for c in cols))
            if pkts[-1][0] == "C":
                break
            assert pkts[-1][0] == "s"

        assert streamed == seq_rows
        raw.send_terminate()
