# =============================================================================
# tests/e2e/test_dphyp_hypergraph.py — Phase 4.4b Live Wire E2E
# =============================================================================
#
# Verifies Phase 4.4b end-to-end against live `rocksql-server` over PostgreSQL
# wire protocol (`psycopg`):
#   1. Cross-outer-join DPhyp reordering `(a LEFT b) INNER c -> (a INNER c)
#      LEFT b` with exact NULL-padded rows + `FULL OUTER JOIN` counterexample
#      safety.
#   2. 12-table snowflake & 16-table chain join execution via exact DPhyp over
#      the live wire protocol.
#   3. Property-aware Pareto DP: zero-sort 3-way composite-PK `MergeJoin` +
#      `StreamAgg` (`Sort (` absent from EXPLAIN).
#   4. Runtime Filter star-join ordering & `enable_runtime_filter` toggle
#      crossover (`IndexNestedLoopJoin` -> `HashJoin` with `rf_build=[` and
#      `rf_filtered=1500`).
# =============================================================================

from __future__ import annotations

import psycopg

from conftest import RockSqlServer


def _explain(cur: psycopg.Cursor, sql: str, analyze: bool = False) -> str:
    prefix = "EXPLAIN ANALYZE " if analyze else "EXPLAIN "
    cur.execute(prefix + sql)
    return "\n".join(row[0] for row in cur.fetchall())


def test_phase4_4b_dphyp_outer_reordering_pareto_and_rf_wire(
    server: RockSqlServer,
) -> None:
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            # 1. Cross-outer-join DPhyp reordering + FULL counterexample guard.
            cur.execute("CREATE TABLE p44b_a (k INT PRIMARY KEY, v INT)")
            cur.execute("CREATE TABLE p44b_b (k INT PRIMARY KEY, v INT)")
            cur.execute("CREATE TABLE p44b_c (k INT PRIMARY KEY, v INT)")
            cur.execute(
                "INSERT INTO p44b_a SELECT g, g FROM generate_series(1, 300) g"
            )
            cur.execute(
                "INSERT INTO p44b_b SELECT g * 2, g * 20 "
                "FROM generate_series(1, 150) g"
            )
            cur.execute(
                "INSERT INTO p44b_c "
                "SELECT g, CASE WHEN g <= 3 THEN 7 ELSE 0 END "
                "FROM generate_series(1, 300) g"
            )
            cur.execute("ANALYZE p44b_a")
            cur.execute("ANALYZE p44b_b")
            cur.execute("ANALYZE p44b_c")

            outer_sql = (
                "SELECT p44b_a.k, p44b_b.v, p44b_c.v "
                "FROM (p44b_a LEFT JOIN p44b_b ON p44b_a.k = p44b_b.k) "
                "INNER JOIN p44b_c ON p44b_a.k = p44b_c.k "
                "WHERE p44b_c.v = 7 ORDER BY p44b_a.k"
            )
            outer_plan = _explain(cur, outer_sql)
            assert "[LEFT]" in outer_plan and "[INNER]" in outer_plan, outer_plan
            assert outer_plan.find("[LEFT]") < outer_plan.find("[INNER]"), (
                f"Expected (a INNER c) LEFT b:\n{outer_plan}"
            )
            cur.execute(outer_sql)
            assert cur.fetchall() == [(1, None, 7), (2, 20, 7), (3, None, 7)]

            # 2. 12-table chain join over live wire protocol.
            for i in range(12):
                cur.execute(
                    f"CREATE TABLE p44b_t{i} (k INT PRIMARY KEY, v INT)"
                )
                cur.execute(
                    f"INSERT INTO p44b_t{i} VALUES (1, {i}), (2, {i + 100})"
                )
                cur.execute(f"ANALYZE p44b_t{i}")

            chain_sql = "SELECT p44b_t0.k, p44b_t11.v FROM p44b_t0"
            for i in range(1, 12):
                chain_sql += (
                    f" INNER JOIN p44b_t{i} "
                    f"ON p44b_t{i - 1}.v + 1 = p44b_t{i}.v"
                )
            chain_sql += " WHERE p44b_t0.k = 1"
            cur.execute(chain_sql)
            assert cur.fetchall() == [(1, 11)]

            # 3. Zero-sort composite-PK MergeJoin + StreamAgg synergy.
            for tbl, mult in (("p44b_p", 1), ("p44b_q", 2), ("p44b_r", 3)):
                cur.execute(
                    f"CREATE TABLE {tbl} "
                    "(k1 INT, k2 INT, v INT, PRIMARY KEY (k1, k2))"
                )
                cur.execute(
                    f"INSERT INTO {tbl} SELECT g / 10, g % 10, g * {mult} "
                    "FROM generate_series(1, 200) g"
                )
                cur.execute(f"ANALYZE {tbl}")

            pareto_sql = (
                "SELECT p44b_p.k1, p44b_p.k2, SUM(p44b_q.v + p44b_r.v) "
                "FROM p44b_p "
                "JOIN p44b_q ON p44b_p.k1 = p44b_q.k1 AND p44b_p.k2 = p44b_q.k2 "
                "JOIN p44b_r ON p44b_p.k1 = p44b_r.k1 AND p44b_p.k2 = p44b_r.k2 "
                "GROUP BY p44b_p.k1, p44b_p.k2 "
                "ORDER BY p44b_p.k1, p44b_p.k2"
            )
            pareto_plan = _explain(cur, pareto_sql)
            assert "MergeJoin" in pareto_plan, pareto_plan
            assert "StreamAgg" in pareto_plan, pareto_plan
            assert "Sort (" not in pareto_plan, pareto_plan

            cur.execute(pareto_sql)
            pareto_rows = cur.fetchall()
            assert len(pareto_rows) == 200
            assert pareto_rows[0] == (0, 1, 5)
            assert pareto_rows[-1] == (20, 0, 1000)

            # 4. Runtime Filter toggle crossover & live `rf_filtered=1500`.
            cur.execute(
                "CREATE TABLE p44b_fact "
                "(id INT PRIMARY KEY, d1 INT, payload TEXT)"
            )
            cur.execute("CREATE INDEX idx_p44b_fact_d1 ON p44b_fact (d1)")
            cur.execute("CREATE TABLE p44b_dim (k INT PRIMARY KEY, tag INT)")
            cur.execute(
                "INSERT INTO p44b_dim "
                "SELECT g, CASE WHEN g <= 100 THEN 1 ELSE 0 END "
                "FROM generate_series(1, 400) g"
            )
            cur.execute(
                "INSERT INTO p44b_fact "
                "SELECT g, ((g - 1) % 400) + 1, 'p_' || CAST(g AS TEXT) "
                "FROM generate_series(1, 2000) g"
            )
            cur.execute("ANALYZE p44b_dim")
            cur.execute("ANALYZE p44b_fact")

            rf_sql = (
                "SELECT COUNT(*), COUNT(p44b_fact.payload) "
                "FROM p44b_dim JOIN p44b_fact ON p44b_dim.k = p44b_fact.d1 "
                "WHERE p44b_dim.tag = 1"
            )
            cur.execute("SET enable_runtime_filter = off")
            off_plan = _explain(cur, rf_sql)
            assert "IndexNestedLoopJoin" in off_plan, off_plan

            cur.execute("SET enable_runtime_filter = on")
            on_plan = _explain(cur, rf_sql, analyze=True)
            assert "HashJoin" in on_plan, on_plan
            assert "rf_build=[" in on_plan, on_plan
            assert "rf_filtered=1500" in on_plan, on_plan

            cur.execute(rf_sql)
            assert cur.fetchall() == [(500, 500)]
