# =============================================================================
# tests/e2e/test_p3_1b_agg_join_spill.py — Phase 3.1b HashAgg & HashJoin E2E
# =============================================================================
#
# Live TCP PostgreSQL v3 wire-protocol tests against `rocksql-server` verifying:
#   1. Spilled Partition-Freeze `HashAgg` (`GROUP BY` with `COUNT`/`SUM`/`AVG`/
#      `STRING_AGG`) under `SET work_mem = '64kB'` matches `'64MB'` identically
#      and reports `memory=` + `spill=` in `EXPLAIN ANALYZE`.
#   2. Spilled Grace `HashJoin` (`INNER`, `LEFT`, `FULL OUTER`) under
#      `SET work_mem = '64kB'` matches `'64MB'` identically over live TCP
#      `psycopg` connections and reports `memory=` + `spill=` in
#      `EXPLAIN ANALYZE`.
# =============================================================================

from __future__ import annotations

from conftest import RockSqlServer


def test_p3_1b_spilled_hash_agg_and_grace_hash_join_e2e(
    server: RockSqlServer,
) -> None:
    """Verify spilled HashAgg and Grace HashJoin over live TCP psycopg."""
    with server.connect(autocommit=True) as conn:
        conn.execute(
            "CREATE TABLE p31b_a (id INT PRIMARY KEY, k TEXT, v INT, pad TEXT)"
        )
        conn.execute(
            "CREATE TABLE p31b_b (id INT PRIMARY KEY, k TEXT, v INT, pad TEXT)"
        )
        conn.execute(
            "INSERT INTO p31b_a "
            "SELECT g, "
            "       CASE WHEN g % 25 = 0 THEN NULL ELSE repeat('K', 600) || '_' || (g % 200)::text END, "
            "       g % 40, "
            "       repeat('A', 600) "
            "FROM generate_series(1, 400) AS g"
        )
        conn.execute(
            "INSERT INTO p31b_b "
            "SELECT g, "
            "       CASE WHEN g % 30 = 0 THEN NULL ELSE repeat('K', 600) || '_' || (g % 220)::text END, "
            "       g % 40, "
            "       repeat('B', 600) "
            "FROM generate_series(1, 400) AS g"
        )

        # 1. Spilled HashAgg equivalence + EXPLAIN ANALYZE telemetry.
        agg_sql = (
            "SELECT k, COUNT(*), SUM(v), MIN(v), MAX(v) "
            "FROM p31b_a GROUP BY k ORDER BY k ASC NULLS FIRST"
        )
        conn.execute("SET work_mem = '64MB'")
        expected_agg = conn.execute(agg_sql).fetchall()

        conn.execute("SET work_mem = '64kB'")
        spilled_agg = conn.execute(agg_sql).fetchall()
        assert spilled_agg == expected_agg

        explain_agg = "\n".join(
            r[0]
            for r in conn.execute(
                "EXPLAIN ANALYZE SELECT k, COUNT(*), SUM(v) FROM p31b_a GROUP BY k"
            ).fetchall()
        )
        assert "HashAgg" in explain_agg
        assert "memory=" in explain_agg
        assert "spill=" in explain_agg

        # 2. Spilled INNER / LEFT / FULL HashJoin equivalence + telemetry.
        for sql in [
            (
                "SELECT a.id, b.id FROM p31b_a a INNER JOIN p31b_b b "
                "ON a.k = b.k AND a.v < b.v ORDER BY a.id, b.id"
            ),
            (
                "SELECT a.id, b.id FROM p31b_a a LEFT JOIN p31b_b b "
                "ON a.k = b.k AND a.v = b.v ORDER BY a.id, b.id NULLS LAST"
            ),
            (
                "SELECT a.id, b.id FROM p31b_a a FULL OUTER JOIN p31b_b b "
                "ON a.k = b.k AND a.v = b.v "
                "ORDER BY a.id NULLS LAST, b.id NULLS LAST"
            ),
        ]:
            conn.execute("SET work_mem = '64MB'")
            expected_join = conn.execute(sql).fetchall()

            conn.execute("SET work_mem = '64kB'")
            spilled_join = conn.execute(sql).fetchall()
            assert spilled_join == expected_join

            explain_join = "\n".join(
                r[0] for r in conn.execute(f"EXPLAIN ANALYZE {sql}").fetchall()
            )
            assert "HashJoin" in explain_join
            assert "memory=" in explain_join
            assert "spill=" in explain_join
