# =============================================================================
# tests/e2e/test_phase5_4a_native_parallel.py — Phase 5.4a Live Wire E2E
# =============================================================================
#
# Verifies Phase 5.4a (Native GlobalSourceState / PhysicalSource /
# PhysicalOperator / PhysicalSink Parallel Interfaces, Full-Operator
# Parallelism & OLTP Protection Guardrails G1/G2) end-to-end against live
# `rocksql-server` over the PostgreSQL v3 wire protocol:
#   1. OLTP Guardrail G1: single PK lookup and small `IN` list stay strictly
#      sequential (zero `workers=` telemetry in `EXPLAIN ANALYZE`).
#   2. Parallel `PhysicalIndexScan`: large `IN` (`>= 256` keys) and multi-range
#      `OR` index scans execute in parallel with exact `DOP=4` vs `DOP=0` parity.
#   3. Parallel post-breaker stages (`HashAggSource`, `DistinctSource`,
#      exact-order `SortSource`, `UNION ALL`, `WITH MATERIALIZED` CTE, and
#      partition-sharded `PhysicalWindowOperator` over 8192 rows).
#   4. Spilled Grace-Hash `INNER`/`LEFT`/`FULL`/`ANTI` joins under
#      `work_mem = '64KB'` (`DOP=4` vs `DOP=0` exact parity) + `cur.stream()`
#      early close recovery.
# =============================================================================

from __future__ import annotations

import psycopg
import pytest

from conftest import RockSqlServer


def _explain(cur: psycopg.Cursor, sql: str) -> str:
    cur.execute("EXPLAIN ANALYZE " + sql)
    return "\n".join(row[0] for row in cur.fetchall())


def _assert_par_eq_seq(
    cur: psycopg.Cursor, sql: str, *, ordered: bool = False
) -> list[tuple]:
    cur.execute("SET max_parallel_workers_per_gather = 0")
    cur.execute(sql)
    seq_rows = cur.fetchall()

    cur.execute("SET max_parallel_workers_per_gather = 4")
    cur.execute(sql)
    par_rows = cur.fetchall()

    if ordered:
        assert par_rows == seq_rows, f"Ordered mismatch for:\n{sql}"
    else:
        key_fn = lambda r: tuple(
            (x is None, str(x) if x is not None else "") for x in r
        )
        assert sorted(par_rows, key=key_fn) == sorted(
            seq_rows, key=key_fn
        ), f"Unordered mismatch for:\n{sql}"
    return par_rows


def test_phase5_4a_native_parallel_live_wire(server: RockSqlServer) -> None:
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("SET max_parallel_workers_per_gather = 4")

            # 1. Populate 8192-row table (> min_parallel_rows = 4096) + index.
            cur.execute(
                "CREATE TABLE p54a_main ("
                "  id INT PRIMARY KEY,"
                "  grp INT NOT NULL,"
                "  val INT NOT NULL,"
                "  pad TEXT NOT NULL"
                ")"
            )
            cur.execute(
                "INSERT INTO p54a_main "
                "SELECT g, (g - 1) % 128, (g % 97) - 40, "
                "       repeat('P', 32) || g::TEXT "
                "FROM generate_series(1, 8192) AS g"
            )
            cur.execute("CREATE INDEX p54a_main_grp_idx ON p54a_main(grp)")
            cur.execute("ANALYZE p54a_main")

            # 2. Guardrail G1: single PK point lookup stays strictly sequential.
            ex_pt = _explain(
                cur, "SELECT id, val FROM p54a_main WHERE id = 42"
            )
            assert "workers=" not in ex_pt, ex_pt

            # 3. Parallel `PhysicalIndexScan`: large `IN` (>= 256 keys) and
            #    multi-range `OR` scan match sequential verbatim.
            cur.execute("SET enable_seqscan = off")
            in_keys = ", ".join(str(i * 25) for i in range(1, 301))
            in_sql = (
                f"SELECT COUNT(*), SUM(val) FROM p54a_main "
                f"WHERE id IN ({in_keys})"
            )
            ex_in = _explain(cur, in_sql)
            assert "IndexScan" in ex_in, ex_in
            assert "workers=" in ex_in, ex_in
            _assert_par_eq_seq(cur, in_sql)

            or_sql = (
                "SELECT COUNT(*), SUM(val) FROM p54a_main "
                "WHERE (grp BETWEEN 0 AND 15) "
                "   OR (grp BETWEEN 40 AND 55) "
                "   OR (grp BETWEEN 90 AND 105)"
            )
            ex_or = _explain(cur, or_sql)
            assert "IndexScan" in ex_or, ex_or
            assert "workers=" in ex_or, ex_or
            _assert_par_eq_seq(cur, or_sql)
            cur.execute("SET enable_seqscan = on")

            # 4. Parallel post-breaker sources (`HashAggSource`, `DistinctSource`,
            #    exact-order `SortSource`, `UNION ALL`, `WITH MATERIALIZED` CTE,
            #    and partition-sharded `PhysicalWindowOperator`).
            agg_sql = (
                "SELECT SUM(s), COUNT(*) FROM ("
                "  SELECT id + 0 AS k, SUM(val) AS s "
                "  FROM p54a_main GROUP BY id + 0"
                ") sub"
            )
            ex_agg = _explain(cur, agg_sql)
            assert "HashAgg" in ex_agg, ex_agg
            assert "workers=" in ex_agg, ex_agg
            _assert_par_eq_seq(cur, agg_sql)

            dist_sql = (
                "SELECT COUNT(*), SUM(val) FROM ("
                "  SELECT DISTINCT id, val FROM p54a_main"
                ") d"
            )
            _assert_par_eq_seq(cur, dist_sql)

            sort_sql = (
                "SELECT grp, id, val FROM p54a_main "
                "ORDER BY grp ASC, id DESC"
            )
            ex_sort = _explain(cur, sort_sql)
            assert "workers=" in ex_sort, ex_sort
            sorted_rows = _assert_par_eq_seq(cur, sort_sql, ordered=True)
            assert len(sorted_rows) == 8192

            win_sql = (
                "SELECT id, grp, "
                "       ROW_NUMBER() OVER (PARTITION BY grp ORDER BY id), "
                "       SUM(val) OVER (PARTITION BY grp ORDER BY id) "
                "FROM p54a_main "
                "ORDER BY id"
            )
            ex_win = _explain(cur, win_sql)
            assert "Window" in ex_win, ex_win
            assert "workers=" in ex_win, ex_win
            win_rows = _assert_par_eq_seq(cur, win_sql, ordered=True)
            assert len(win_rows) == 8192

            union_cte_sql = (
                "WITH c AS MATERIALIZED ("
                "  SELECT id, val FROM p54a_main "
                "  UNION ALL "
                "  SELECT id + 10000, val FROM p54a_main"
                ") "
                "SELECT COUNT(*), SUM(val) FROM c"
            )
            _assert_par_eq_seq(cur, union_cte_sql)

            # 5. Spilled Grace-Hash `HashJoin` parallel probe & concurrent drain
            #    across `INNER`, `LEFT`, `FULL`, and `ANTI` joins under 64KB.
            cur.execute(
                "CREATE TABLE p54a_dim ("
                "  id INT PRIMARY KEY,"
                "  k INT,"
                "  pad TEXT NOT NULL"
                ")"
            )
            cur.execute(
                "INSERT INTO p54a_dim "
                "SELECT g, CASE WHEN g % 31 = 0 THEN NULL ELSE g % 2200 END, "
                "       repeat('D', 40) || g::TEXT "
                "FROM generate_series(1, 2600) AS g"
            )
            cur.execute("ANALYZE p54a_dim")

            cur.execute("SET enable_mergejoin = off")
            cur.execute("SET enable_nestloop = off")
            cur.execute("SET work_mem = '64KB'")

            for join_sql in [
                "SELECT COUNT(*), SUM(a.id + b.id) "
                "FROM p54a_main a INNER JOIN p54a_dim b "
                "  ON a.id = b.k WHERE a.id <= 3000",
                "SELECT COUNT(*), SUM(COALESCE(b.id, -1)) "
                "FROM p54a_main a LEFT JOIN p54a_dim b "
                "  ON a.id = b.k WHERE a.id <= 3000",
                "SELECT COUNT(*), SUM(COALESCE(a.id, 0) + COALESCE(b.id, 0)) "
                "FROM p54a_main a FULL JOIN p54a_dim b "
                "  ON a.id = b.k",
                "SELECT COUNT(*), SUM(a.id) FROM p54a_main a "
                "WHERE a.id <= 3000 AND NOT EXISTS ("
                "  SELECT 1 FROM p54a_dim b WHERE b.k = a.id"
                ")",
            ]:
                cur.execute("SET max_parallel_workers_per_gather = 4")
                ex_j = _explain(cur, join_sql)
                assert "HashJoin" in ex_j, ex_j
                assert "spill=" in ex_j, ex_j
                assert "workers=" in ex_j, ex_j
                _assert_par_eq_seq(cur, join_sql)

            # 6. Early streaming cursor close over spilled join leaves session healthy.
            cur.execute("SET max_parallel_workers_per_gather = 4")
            streamed = []
            for row in cur.stream(
                "SELECT a.id, b.id FROM p54a_main a "
                "FULL JOIN p54a_dim b ON a.id = b.k"
            ):
                streamed.append(row)
                if len(streamed) >= 40:
                    break
            assert len(streamed) == 40

            cur.execute("RESET work_mem")
            cur.execute("RESET enable_mergejoin")
            cur.execute("RESET enable_nestloop")
            cur.execute("SELECT 1")
            assert cur.fetchone() == (1,)
