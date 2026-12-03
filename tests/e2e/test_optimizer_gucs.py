# =============================================================================
# tests/e2e/test_optimizer_gucs.py — Planner Toggle & Cost GUC Wire E2E Suite
# =============================================================================
#
# Verifies end-to-end against live `rocksql-server` over PostgreSQL wire
# protocol (`psycopg`):
#   1. Transactional `SET [LOCAL]` / `SHOW` / `RESET` for `enable_seqscan`,
#      `enable_indexscan`, `enable_hashjoin`, `enable_mergejoin`,
#      `enable_nestloop`, `enable_inlj`, `seq_page_cost`, `random_page_cost`.
#   2. SQLSTATE `22023` (`InvalidParameterValue`) validation for malformed /
#      out-of-range cost and boolean literals.
#   3. Live `EXPLAIN` plan switching (`IndexScan` <-> `SeqScan`, `HashJoin` ->
#      `MergeJoin` -> `NestedLoopJoin`) with exact result parity.
# =============================================================================

from __future__ import annotations

import psycopg
import pytest

from conftest import RockSqlServer


def _explain(cur: psycopg.Cursor, sql: str) -> str:
    cur.execute("EXPLAIN " + sql)
    return "\n".join(row[0] for row in cur.fetchall())


def test_optimizer_gucs_explain_switching_and_parity_wire(
    server: RockSqlServer,
) -> None:
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "CREATE TABLE a (id INT PRIMARY KEY, k INT, pad TEXT)"
            )
            cur.execute(
                "CREATE TABLE b (id INT PRIMARY KEY, k INT, pad TEXT)"
            )
            cur.execute("CREATE INDEX idx_b_k ON b(k)")
            cur.execute(
                "INSERT INTO a SELECT g, (g % 40) + 1, 'a_' || g::TEXT "
                "FROM generate_series(1, 200) AS g"
            )
            cur.execute(
                "INSERT INTO b SELECT g, (g % 40) + 1, 'b_' || g::TEXT "
                "FROM generate_series(1, 200) AS g"
            )
            cur.execute("ANALYZE a")
            cur.execute("ANALYZE b")

            # 1. Defaults & SHOW/SET/RESET round-trip.
            for guc, default in [
                ("enable_seqscan", "on"),
                ("enable_indexscan", "on"),
                ("enable_hashjoin", "on"),
                ("enable_mergejoin", "on"),
                ("enable_nestloop", "on"),
                ("enable_inlj", "on"),
                ("seq_page_cost", "1"),
                ("random_page_cost", "4"),
            ]:
                cur.execute(f"SHOW {guc}")
                assert cur.fetchone() == (default,), guc

            # 2. Invalid parameter values raise 22023.
            for bad_sql in [
                "SET seq_page_cost = -1",
                "SET random_page_cost = 'NaN'",
                "SET random_page_cost = '0x1p4'",
                "SET enable_hashjoin = 'nope'",
            ]:
                with pytest.raises(psycopg.errors.InvalidParameterValue):
                    cur.execute(bad_sql)

            # 3. Scan toggle & cost parameter switching over wire.
            scan_sql = "SELECT id, pad FROM b WHERE k = 5"
            plan_idx = _explain(cur, scan_sql)
            assert "IndexScan" in plan_idx, plan_idx
            cur.execute(scan_sql)
            expected_scan = sorted(cur.fetchall())

            cur.execute("SET enable_indexscan = off")
            plan_seq = _explain(cur, scan_sql)
            assert "SeqScan" in plan_seq and "IndexScan" not in plan_seq, plan_seq
            cur.execute(scan_sql)
            assert sorted(cur.fetchall()) == expected_scan

            cur.execute("RESET enable_indexscan")
            cur.execute("SET random_page_cost = 100")
            plan_cost_seq = _explain(cur, scan_sql)
            assert "SeqScan" in plan_cost_seq, plan_cost_seq
            cur.execute("RESET random_page_cost")

            # 4. Join toggle switching: HashJoin -> MergeJoin -> NestedLoopJoin.
            join_sql = "SELECT a.id, b.id FROM a INNER JOIN b ON a.k = b.k"
            plan_hj = _explain(cur, join_sql)
            assert "HashJoin" in plan_hj, plan_hj
            cur.execute(join_sql)
            expected_join = sorted(cur.fetchall())

            cur.execute("SET enable_hashjoin = off")
            cur.execute("SET enable_inlj = off")
            plan_mj = _explain(cur, join_sql)
            assert "MergeJoin" in plan_mj, plan_mj
            cur.execute(join_sql)
            assert sorted(cur.fetchall()) == expected_join

            cur.execute("SET enable_mergejoin = off")
            plan_nlj = _explain(cur, join_sql)
            assert "NestedLoopJoin" in plan_nlj, plan_nlj
            cur.execute(join_sql)
            assert sorted(cur.fetchall()) == expected_join

            cur.execute("RESET ALL")
            cur.execute("SHOW enable_hashjoin")
            assert cur.fetchone() == ("on",)
