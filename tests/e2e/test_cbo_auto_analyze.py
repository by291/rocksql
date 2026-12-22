# =============================================================================
# tests/e2e/test_cbo_auto_analyze.py — Live TCP E2E for
#   Background AUTO-ANALYZE, MCV/Histogram Plan Flips, Outer Join Reduction,
#   and Equivalence Class Transitive IndexScan over Real psycopg Wire Protocol
# =============================================================================

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from conftest import RockSqlServer


def _explain_text(cur: Any, sql: str) -> str:
    cur.execute(f"EXPLAIN {sql}")
    return "\n".join(row[0] for row in cur.fetchall())


def test_auto_analyze_skewed_mcv_outer_join_and_ec(
    server_factory: Callable[..., RockSqlServer],
) -> None:
    """Verify background AUTO-ANALYZE + MCV/Histogram CBO + Outer Join + EC."""
    srv = server_factory(
        extra_args=[
            "--auto-analyze-interval-ms",
            "100",
            "--auto-analyze-threshold",
            "50",
            "--auto-analyze-scale-factor",
            "0.1",
        ]
    )

    with srv.connect() as conn:
        conn.autocommit = True
        with conn.cursor() as cur:
            # 1. Create skewed table with secondary index and insert 250 rows
            #    (225 'hot' + 25 distinct 'cold_i') WITHOUT running ANALYZE.
            cur.execute(
                "CREATE TABLE skew_items ("
                "  id INT PRIMARY KEY,"
                "  status TEXT NOT NULL,"
                "  val INT NOT NULL"
                ")"
            )
            cur.execute("CREATE INDEX idx_skew_status ON skew_items (status)")
            cur.execute(
                "INSERT INTO skew_items "
                "SELECT g, CASE WHEN g <= 225 THEN 'hot' ELSE 'cold_' || g::text END, g "
                "FROM generate_series(1, 250) AS g"
            )

            # Wait up to 5s for background AUTO-ANALYZE to populate pg_class.reltuples.
            deadline = time.monotonic() + 5.0
            reltuples = 0
            while time.monotonic() < deadline:
                cur.execute(
                    "SELECT reltuples::int FROM pg_catalog.pg_class "
                    "WHERE relname = 'skew_items'"
                )
                row = cur.fetchone()
                if row is not None and row[0] >= 250:
                    reltuples = row[0]
                    break
                time.sleep(0.05)

            assert reltuples == 250, (
                f"AUTO-ANALYZE did not update reltuples: {reltuples}"
            )

            # 2. Verify MCV-driven plan flip: 'hot' -> SeqScan, 'cold_240' -> IndexScan!
            hot_plan = _explain_text(
                cur, "SELECT id, val FROM skew_items WHERE status = 'hot'"
            )
            assert "SeqScan" in hot_plan, hot_plan
            assert "idx_skew_status" not in hot_plan, hot_plan

            cold_plan = _explain_text(
                cur, "SELECT id, val FROM skew_items WHERE status = 'cold_240'"
            )
            assert "IndexScan" in cold_plan, cold_plan
            assert "idx_skew_status" in cold_plan, cold_plan

            cur.execute("SELECT id, val FROM skew_items WHERE status = 'cold_240'")
            assert cur.fetchall() == [(240, 240)]

            # 3. Verify Outer Join simplification + EC transitive IndexScan over wire.
            cur.execute("CREATE TABLE ec_a (id INT PRIMARY KEY, k INT NOT NULL)")
            cur.execute("CREATE TABLE ec_b (id INT PRIMARY KEY, k INT NOT NULL)")
            cur.execute("CREATE INDEX idx_eca_k ON ec_a (k)")
            cur.execute("CREATE INDEX idx_ecb_k ON ec_b (k)")
            cur.execute(
                "INSERT INTO ec_a SELECT g, g FROM generate_series(1, 100) AS g"
            )
            cur.execute(
                "INSERT INTO ec_b SELECT g, g FROM generate_series(1, 100) AS g"
            )
            cur.execute("ANALYZE ec_a")
            cur.execute("ANALYZE ec_b")

            # `LEFT JOIN` with strict `WHERE ec_b.k = 77` simplifies to `INNER`
            # AND EC propagates `ec_a.k = 77` -> BOTH tables use `IndexScan`!
            ec_oj_sql = (
                "SELECT ec_a.id, ec_b.id "
                "FROM ec_a LEFT JOIN ec_b ON ec_a.k = ec_b.k "
                "WHERE ec_b.k = 77"
            )
            ec_oj_plan = _explain_text(cur, ec_oj_sql)
            assert "[INNER]" in ec_oj_plan, ec_oj_plan
            assert "[LEFT]" not in ec_oj_plan, ec_oj_plan
            assert "idx_eca_k" in ec_oj_plan, ec_oj_plan
            assert "idx_ecb_k" in ec_oj_plan, ec_oj_plan

            cur.execute(ec_oj_sql)
            assert cur.fetchall() == [(77, 77)]
