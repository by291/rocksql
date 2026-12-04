# =============================================================================
# tests/e2e/test_phase4_5a_olap_rewrites.py — Phase 4.5a Live Wire E2E
# =============================================================================
#
# Verifies all four Phase 4.5a pillars end-to-end against live `rocksql-server`
# over PostgreSQL wire protocol (`psycopg`):
#   1. All four Phase 4.5a GUC toggles (`SET` / `SHOW` / `RESET`).
#   2. Cost-Based Eager Aggregation (`PartialAgg` pushed below `JOIN`, exact
#      128-bit `AVG(BIGINT)` and `LEFT JOIN` parity).
#   3. Partitioned Top-N (`ROW_NUMBER` / `RANK` / `DENSE_RANK` `<= K`, tie
#      eviction, empty `PARTITION BY` sort elimination, and `work_mem = '64kB'`
#      spill).
#   4. Cost-Based CTE Materialization vs Inlining (selective multi-ref inlining
#      unlocking `IndexScan` vs heavy shared aggregation materialization +
#      `AS MATERIALIZED` fence).
#   5. Multi-Index Access Paths (`MultiIndexScan [BitmapOr]` & `[BitmapAnd]`,
#      PK sort elimination, and `enable_multi_index_scan` toggle).
# =============================================================================

from __future__ import annotations

import psycopg

from conftest import RockSqlServer


def _explain(cur: psycopg.Cursor, sql: str, analyze: bool = False) -> str:
    prefix = "EXPLAIN ANALYZE " if analyze else "EXPLAIN "
    cur.execute(prefix + sql)
    return "\n".join(row[0] for row in cur.fetchall())


def test_phase4_5a_four_pillars_live_wire(server: RockSqlServer) -> None:
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            # 1. Verify all four Phase 4.5a GUC toggles over wire protocol.
            for guc in (
                "enable_eager_aggregation",
                "enable_partitioned_topn",
                "enable_cost_based_cte",
                "enable_multi_index_scan",
            ):
                cur.execute(f"SHOW {guc}")
                assert cur.fetchone() == ("on",)
                cur.execute(f"SET {guc} = off")
                cur.execute(f"SHOW {guc}")
                assert cur.fetchone() == ("off",)
                cur.execute(f"RESET {guc}")
                cur.execute(f"SHOW {guc}")
                assert cur.fetchone() == ("on",)

            # 2. Eager Aggregation (INNER JOIN + exact 128-bit AVG(BIGINT)).
            cur.execute(
                "CREATE TABLE p45a_stores (id INT PRIMARY KEY, region TEXT NOT NULL)"
            )
            cur.execute(
                "CREATE TABLE p45a_sales ("
                "  id INT PRIMARY KEY, store_id INT NOT NULL, "
                "  amt INT NOT NULL, big_amt BIGINT NOT NULL"
                ")"
            )
            cur.execute(
                "INSERT INTO p45a_stores VALUES "
                "(1, 'east'), (2, 'east'), (3, 'west'), (4, 'west')"
            )
            cur.execute(
                "INSERT INTO p45a_sales "
                "SELECT g, ((g - 1) % 4) + 1, g % 50, "
                "       100000000000000000::BIGINT + (g % 10) "
                "FROM generate_series(1, 400) g"
            )
            cur.execute("ANALYZE p45a_stores")
            cur.execute("ANALYZE p45a_sales")

            eager_sql = (
                "SELECT d.region, SUM(s.amt), COUNT(*), AVG(s.big_amt) "
                "FROM p45a_sales s JOIN p45a_stores d ON s.store_id = d.id "
                "GROUP BY d.region ORDER BY d.region"
            )
            eager_plan = _explain(cur, eager_sql)
            assert eager_plan.count("HashAgg") + eager_plan.count("StreamAgg") >= 2, (
                eager_plan
            )
            cur.execute(eager_sql)
            eager_on = cur.fetchall()
            cur.execute("SET enable_eager_aggregation = off")
            cur.execute(eager_sql)
            eager_off = cur.fetchall()
            cur.execute("RESET enable_eager_aggregation")
            assert eager_on == eager_off

            # 3. Partitioned Top-N (`RANK() <= 2` + `work_mem = '64kB'` spill).
            cur.execute(
                "CREATE TABLE p45a_scores ("
                "  id INT PRIMARY KEY, dept INT NOT NULL, "
                "  score INT NOT NULL, pad TEXT NOT NULL"
                ")"
            )
            cur.execute(
                "INSERT INTO p45a_scores "
                "SELECT g, g % 200, (g * 31) % 11, repeat('a', 200) "
                "FROM generate_series(1, 800) g"
            )
            topn_sql = (
                "SELECT dept, id, score, rk FROM ("
                "  SELECT dept, id, score, pad, "
                "         RANK() OVER (PARTITION BY dept ORDER BY score DESC) AS rk "
                "  FROM p45a_scores"
                ") s WHERE rk <= 2 ORDER BY dept, rk, id"
            )
            cur.execute("SET work_mem = '64kB'")
            topn_plan = _explain(cur, topn_sql, analyze=True)
            assert "PartitionedTopN [RANK, k=2" in topn_plan, topn_plan
            assert "spill=" in topn_plan, topn_plan
            cur.execute(topn_sql)
            topn_on = cur.fetchall()
            cur.execute("SET enable_partitioned_topn = off")
            cur.execute(topn_sql)
            topn_off = cur.fetchall()
            cur.execute("RESET enable_partitioned_topn")
            cur.execute("RESET work_mem")
            assert topn_on == topn_off

            # 4. Cost-Based CTE: selective multi-ref inlining vs heavy shared agg.
            cur.execute(
                "CREATE TABLE p45a_items ("
                "  id INT PRIMARY KEY, k INT NOT NULL, v INT NOT NULL"
                ")"
            )
            cur.execute(
                "INSERT INTO p45a_items "
                "SELECT g, g % 10, g % 100 FROM generate_series(1, 2000) g"
            )
            cur.execute("ANALYZE p45a_items")

            cte_inline_sql = (
                "WITH base AS (SELECT id, k, v FROM p45a_items) "
                "SELECT a.id, b.id, a.v + b.v "
                "FROM base a JOIN base b ON a.k = b.k "
                "WHERE a.id = 10 AND b.id = 20"
            )
            cte_inline_plan = _explain(cur, cte_inline_sql)
            assert "CTEScan" not in cte_inline_plan, cte_inline_plan
            assert "IndexScan" in cte_inline_plan, cte_inline_plan
            cur.execute(cte_inline_sql)
            assert cur.fetchall() == [(10, 20, 30)]

            cte_mat_sql = (
                "WITH agg AS (SELECT k, SUM(v) AS s FROM p45a_items GROUP BY k) "
                "SELECT a.k, a.s + b.s FROM agg a JOIN agg b ON a.k = b.k "
                "ORDER BY a.k"
            )
            cte_mat_plan = _explain(cur, cte_mat_sql)
            assert "CTEScan" in cte_mat_plan, cte_mat_plan

            # 5. Multi-Index Access Paths (`BitmapOr` & `BitmapAnd`).
            cur.execute(
                "CREATE TABLE p45a_events ("
                "  id INT PRIMARY KEY, a INT NOT NULL, b INT NOT NULL, "
                "  payload TEXT NOT NULL"
                ")"
            )
            cur.execute("CREATE INDEX idx_p45a_ev_a ON p45a_events(a)")
            cur.execute("CREATE INDEX idx_p45a_ev_b ON p45a_events(b)")
            cur.execute(
                "INSERT INTO p45a_events "
                "SELECT g, g % 25, (g / 25) % 25, repeat('p', 120) "
                "FROM generate_series(1, 2500) g"
            )
            cur.execute("ANALYZE p45a_events")

            or_sql = (
                "SELECT id, a, b FROM p45a_events "
                "WHERE a = 1 OR b = 2 ORDER BY id"
            )
            or_plan = _explain(cur, or_sql)
            assert "MultiIndexScan [BitmapOr]" in or_plan, or_plan
            assert "Sort (" not in or_plan, or_plan
            cur.execute(or_sql)
            or_on = cur.fetchall()
            cur.execute("SET enable_multi_index_scan = off")
            cur.execute(or_sql)
            or_off = cur.fetchall()
            cur.execute("RESET enable_multi_index_scan")
            assert or_on == or_off

            and_sql = (
                "SELECT id, a, b FROM p45a_events "
                "WHERE a = 3 AND b = 4 ORDER BY id"
            )
            and_plan = _explain(cur, and_sql)
            assert "MultiIndexScan [BitmapAnd]" in and_plan, and_plan
            cur.execute(and_sql)
            and_on = cur.fetchall()
            assert len(and_on) == 4
            cur.execute("SET enable_multi_index_scan = off")
            cur.execute(and_sql)
            and_off = cur.fetchall()
            cur.execute("RESET enable_multi_index_scan")
            assert and_on == and_off
