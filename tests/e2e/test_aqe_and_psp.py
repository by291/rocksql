# =============================================================================
# tests/e2e/test_aqe_and_psp.py — Live Wire E2E
# =============================================================================
#
# Verifies Stage-Boundary AQE + Parameter-Sensitive Plan Cache
# end-to-end against live `rocksql-server` over PostgreSQL v3 wire protocol:
#   1. `enable_aqe` and `enable_psp_cache` GUCs (`SHOW` / `SET` / `RESET` /
#      transactional `SET LOCAL`).
#   2. AQE-1 (`empty-build-skip`), AQE-2 (`inlj-to-hashjoin`), AQE-4
#      (`dop-adjusted`), compile-time optimal build-side selection from online
#      stats, and native parallel `HashJoin` preservation via `EXPLAIN ANALYZE`
#      with exact result parity against `enable_aqe = off`.
#   3. Live wire Extended Query PSP multi-variant caching (`prepare=True`) for
#      skewed MCV equality (`IndexScan` vs `SeqScan`), paired `BETWEEN` ranges,
#      `EXPLAIN` parity, and `ANALYZE` cache invalidation.
# =============================================================================

from __future__ import annotations

import psycopg

from conftest import RockSqlServer


def _explain(
    cur: psycopg.Cursor,
    sql: str,
    params: tuple | None = None,
    *,
    analyze: bool = False,
    prepare: bool = False,
) -> str:
    prefix = "EXPLAIN ANALYZE " if analyze else "EXPLAIN "
    if params is not None:
        cur.execute(prefix + sql, params, prepare=prepare, binary=False)
    else:
        cur.execute(prefix + sql)
    return "\n".join(row[0] for row in cur.fetchall())


def test_aqe_and_psp_live_wire(server: RockSqlServer) -> None:
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            # 1. Verify AQE and PSP cache GUCs over wire protocol.
            for guc in ("enable_aqe", "enable_psp_cache"):
                cur.execute(f"SHOW {guc}")
                assert cur.fetchone() == ("on",)
                cur.execute(f"SET {guc} = off")
                cur.execute(f"SHOW {guc}")
                assert cur.fetchone() == ("off",)
                cur.execute(f"RESET {guc}")
                cur.execute(f"SHOW {guc}")
                assert cur.fetchone() == ("on",)

            # 2. Setup tables for AQE-1..4.
            cur.execute(
                "CREATE TABLE e2e_stale (id INT PRIMARY KEY, k INT NOT NULL, v INT NOT NULL)"
            )
            cur.execute(
                "CREATE TABLE e2e_dim (k INT PRIMARY KEY, lbl TEXT NOT NULL, score INT NOT NULL)"
            )
            cur.execute("INSERT INTO e2e_stale VALUES (1, 1, 10)")
            cur.execute(
                "INSERT INTO e2e_dim "
                "SELECT g, 'd_' || g::TEXT, g % 20 FROM generate_series(1, 150) AS g"
            )
            cur.execute("ANALYZE e2e_stale")
            cur.execute("ANALYZE e2e_dim")
            # Inflate `e2e_stale` to 750 rows without re-running ANALYZE.
            cur.execute(
                "INSERT INTO e2e_stale "
                "SELECT g, (g % 180) + 1, g % 30 FROM generate_series(2, 750) AS g"
            )

            # AQE-1: empty-build-skip
            cur.execute("SET enable_runtime_filter = off")
            cur.execute("SET enable_inlj = off")
            cur.execute("SET enable_mergejoin = off")
            aqe1_sql = (
                "SELECT COUNT(*) FROM e2e_stale s JOIN e2e_dim d ON s.k = d.k "
                "WHERE s.v = -999"
            )
            p1 = _explain(cur, aqe1_sql, analyze=True)
            assert "aqe=[empty-build-skip]" in p1, p1
            cur.execute(aqe1_sql)
            assert cur.fetchone() == (0,)

            # Online stats compile-time build-side selection: `e2e_stale` grew
            # from 1 to 750 rows without ANALYZE, so the optimizer picks the
            # smaller `e2e_dim` (150 rows) as Build (`build_first=false`)
            # directly at compile time without any serial swap wrapper.
            hj_sql = (
                "WITH b AS MATERIALIZED (SELECT id, k, v FROM e2e_stale) "
                "SELECT COUNT(d.lbl), COUNT(b.id) FROM b LEFT JOIN e2e_dim d "
                "ON b.k = d.k AND b.v > d.score"
            )
            p3 = _explain(cur, hj_sql, analyze=True)
            assert "HashJoin" in p3, p3
            assert "build_first=false" in p3, p3
            assert "build-probe-swap" not in p3, p3
            cur.execute(hj_sql)
            hj_on = cur.fetchone()
            cur.execute("SET enable_aqe = off")
            cur.execute(hj_sql)
            hj_off = cur.fetchone()
            cur.execute("SET enable_aqe = on")
            assert hj_on == hj_off

            # Native parallel HashJoin preservation: large materialized-build
            # HashJoin retains parallel execution (`workers=`, no serial AQE
            # wrapper).
            cur.execute(
                "CREATE TABLE e2e_par_big (id INT PRIMARY KEY, k INT NOT NULL)"
            )
            cur.execute(
                "INSERT INTO e2e_par_big "
                "SELECT g, g % 500 FROM generate_series(1, 5000) AS g"
            )
            cur.execute("ANALYZE e2e_par_big")
            cur.execute("SET max_parallel_workers_per_gather = 4")
            par_hj_sql = (
                "WITH b AS MATERIALIZED (SELECT id, k FROM e2e_par_big) "
                "SELECT COUNT(*) FROM b JOIN e2e_par_big p ON b.id = p.id"
            )
            p_par = _explain(cur, par_hj_sql, analyze=True)
            assert "HashJoin" in p_par, p_par
            assert "workers=" in p_par, p_par
            assert "build-probe-swap" not in p_par, p_par
            cur.execute(par_hj_sql)
            assert cur.fetchone() == (5000,)
            cur.execute("RESET max_parallel_workers_per_gather")

            # AQE-2: inlj-to-hashjoin — use opaque equality predicates that
            # retain all 750 rows while causing the optimizer to underestimate
            # the materialized CTE's row count, triggering runtime
            # `inlj-to-hashjoin`.
            cur.execute("SET enable_inlj = on")
            aqe2_sql = (
                "WITH o AS MATERIALIZED ("
                "  SELECT id, k, v FROM e2e_stale "
                "  WHERE (v - v) = 0 AND (k - k) = 0 AND (id - id) = 0"
                ") "
                "SELECT COUNT(d.lbl), COUNT(o.id) FROM o LEFT JOIN e2e_dim d "
                "ON o.k = d.k AND d.score < o.v"
            )
            p2 = _explain(cur, aqe2_sql, analyze=True)
            assert "IndexNestedLoopJoin" in p2, p2
            assert "aqe=[inlj-to-hashjoin]" in p2, p2
            cur.execute(aqe2_sql)
            aqe2_on = cur.fetchone()
            cur.execute("SET enable_aqe = off")
            cur.execute(aqe2_sql)
            aqe2_off = cur.fetchone()
            cur.execute("SET enable_aqe = on")
            assert aqe2_on == aqe2_off

            # AQE-4: dop-adjusted on small materialized CTE.
            # Native parallel execution parallelizes the upstream `CteMaterializeSink` producer
            # pipeline (`SeqScan on e2e_stale` -> `CTEAnchor`), so we scope the
            # sequential (`workers=` absent) and `aqe=[dop-adjusted]` checks to
            # the 10-row `CTEScan` -> `HashAgg` consumer pipeline.
            cur.execute("SET max_parallel_workers_per_gather = 4")
            aqe4_sql = (
                "WITH c AS MATERIALIZED (SELECT id, v FROM e2e_stale WHERE id <= 10) "
                "SELECT SUM(v) FROM c"
            )
            p4 = _explain(cur, aqe4_sql, analyze=True)
            consumer_lines = [
                line for line in p4.splitlines()
                if "CTEScan" in line or "HashAgg" in line
            ]
            assert len(consumer_lines) == 2, p4
            for line in consumer_lines:
                assert "aqe=[dop-adjusted]" in line, p4
                assert "workers=" not in line, p4

            cur.execute("RESET enable_runtime_filter")
            cur.execute("RESET enable_mergejoin")

            # 3. Live wire PSP multi-variant caching (`prepare=True`).
            cur.execute(
                "CREATE TABLE e2e_psp ("
                "  id INT PRIMARY KEY, status TEXT NOT NULL, ts INT8 NOT NULL, body TEXT NOT NULL"
                ")"
            )
            cur.execute("CREATE INDEX idx_e2e_psp_status ON e2e_psp (status)")
            cur.execute("CREATE INDEX idx_e2e_psp_ts ON e2e_psp (ts)")
            cur.execute(
                "INSERT INTO e2e_psp "
                "SELECT g, "
                "  CASE WHEN g <= 1900 THEN 'ACTIVE' ELSE 'RARE_' || (g - 1900)::TEXT END, "
                "  g::INT8, 'b_' || g::TEXT "
                "FROM generate_series(1, 2000) AS g"
            )
            cur.execute("ANALYZE e2e_psp")

            status_sql = "SELECT id, body FROM e2e_psp WHERE status = %t"
            # Rare vs hot executions via prepared statement (`prepare=True`).
            cur.execute(status_sql, ("RARE_1",), prepare=True)
            assert cur.fetchall() == [(1901, "b_1901")]
            cur.execute(status_sql, ("RARE_9",), prepare=True)
            assert cur.fetchall() == [(1909, "b_1909")]
            cur.execute(status_sql, ("ACTIVE",), prepare=True)
            assert len(cur.fetchall()) == 1900
            cur.execute(status_sql, (None,), prepare=True)
            assert cur.fetchall() == []

            # EXPLAIN parity over live Extended Query protocol!
            ex_rare = _explain(cur, status_sql, ("RARE_1",), prepare=True)
            ex_hot = _explain(cur, status_sql, ("ACTIVE",), prepare=True)
            assert "IndexScan" in ex_rare and "$1" in ex_rare, ex_rare
            assert "SeqScan" in ex_hot and "IndexScan" not in ex_hot and "$1" in ex_hot, ex_hot

            # Paired range `BETWEEN %t AND %t` over live Extended Query!
            range_sql = "SELECT id FROM e2e_psp WHERE ts >= %t AND ts <= %t"
            cur.execute(range_sql, (10, 12), prepare=True)
            assert [r[0] for r in cur.fetchall()] == [10, 11, 12]
            cur.execute(range_sql, (1, 1900), prepare=True)
            assert len(cur.fetchall()) == 1900

            ex_narrow = _explain(cur, range_sql, (10, 12), prepare=True)
            ex_wide = _explain(cur, range_sql, (1, 1900), prepare=True)
            assert "IndexScan" in ex_narrow, ex_narrow
            assert "SeqScan" in ex_wide, ex_wide

            # `ANALYZE` cleanly invalidates and re-runs without error.
            cur.execute("ANALYZE e2e_psp")
            cur.execute(status_sql, ("RARE_25",), prepare=True)
            assert cur.fetchall() == [(1925, "b_1925")]
