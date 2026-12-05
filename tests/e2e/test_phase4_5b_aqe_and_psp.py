# =============================================================================
# tests/e2e/test_phase4_5b_aqe_and_psp.py — Phase 4.5b Live Wire E2E
# =============================================================================
#
# Verifies Phase 4.5b (Stage-Boundary AQE + Parameter-Sensitive Plan Cache)
# end-to-end against live `rocksql-server` over PostgreSQL v3 wire protocol:
#   1. `enable_aqe` and `enable_psp_cache` GUCs (`SHOW` / `SET` / `RESET` /
#      transactional `SET LOCAL`).
#   2. AQE-1 (`empty-build-skip`), AQE-2 (`inlj-to-hashjoin`), AQE-3
#      (`build-probe-swap`), and AQE-4 (`dop-adjusted`) via `EXPLAIN ANALYZE`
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


def test_phase4_5b_aqe_and_psp_live_wire(server: RockSqlServer) -> None:
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            # 1. Verify Phase 4.5b GUCs over wire protocol.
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
            # Inflate `e2e_stale` to 750 rows without re-running ANALYZE
            # (`750 > 150 * 4 = 600` triggers AQE-3 Build/Probe swap!).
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

            # AQE-3: build-probe-swap (reference `d.lbl` so Phase 4.2b
            # redundant LEFT JOIN elimination keeps the join!)
            aqe3_sql = (
                "WITH b AS MATERIALIZED (SELECT id, k, v FROM e2e_stale) "
                "SELECT COUNT(d.lbl), COUNT(b.id) FROM b LEFT JOIN e2e_dim d "
                "ON b.k = d.k AND b.v > d.score"
            )
            p3 = _explain(cur, aqe3_sql, analyze=True)
            assert "aqe=[build-probe-swap]" in p3, p3
            cur.execute(aqe3_sql)
            aqe3_on = cur.fetchone()
            cur.execute("SET enable_aqe = off")
            cur.execute(aqe3_sql)
            aqe3_off = cur.fetchone()
            cur.execute("SET enable_aqe = on")
            assert aqe3_on == aqe3_off

            # AQE-2: inlj-to-hashjoin
            cur.execute("SET enable_inlj = on")
            aqe2_sql = (
                "WITH o AS MATERIALIZED (SELECT id, k, v FROM e2e_stale) "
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
            # Phase 5.4a parallelizes the upstream `CteMaterializeSink` producer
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
            cur.execute(range_sql, (1, 1800), prepare=True)
            assert len(cur.fetchall()) == 1800

            ex_narrow = _explain(cur, range_sql, (10, 12), prepare=True)
            ex_wide = _explain(cur, range_sql, (1, 1800), prepare=True)
            assert "IndexScan" in ex_narrow, ex_narrow
            assert "SeqScan" in ex_wide, ex_wide

            # `ANALYZE` cleanly invalidates and re-runs without error.
            cur.execute("ANALYZE e2e_psp")
            cur.execute(status_sql, ("RARE_25",), prepare=True)
            assert cur.fetchall() == [(1925, "b_1925")]
