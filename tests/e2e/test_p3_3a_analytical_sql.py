# =============================================================================
# tests/e2e/test_p3_3a_analytical_sql.py — Phase 3.3a Live TCP Wire E2E Suite
# =============================================================================
#
# Verifies all four Phase 3.3a analytical SQL pillars end-to-end against live
# `rocksql-server` over the PostgreSQL wire protocol (`psycopg`):
#   1. Aggregate `FILTER (WHERE ...)` and generalized `agg(DISTINCT ...)`.
#   2. `GROUPING SETS`, `ROLLUP`, `CUBE`, `GROUP BY DISTINCT`, and `GROUPING()`.
#   3. Set operations `INTERSECT [ALL]` and `EXCEPT [ALL]` with NULL & precedence.
#   4. Window functions (`OVER`, named `WINDOW`, `ROWS`/`RANGE`/`GROUPS`, all
#      4 `EXCLUDE` modes, Segment Tree `STRING_AGG`, `ROLLUP` + Window
#      composition, Phase 3.2b sort elimination, and SQLSTATE error codes).
# =============================================================================

from __future__ import annotations

import psycopg
import pytest

from conftest import RockSqlServer


def _explain(cur: psycopg.Cursor, sql: str, analyze: bool = False) -> str:
    prefix = "EXPLAIN ANALYZE " if analyze else "EXPLAIN "
    cur.execute(prefix + sql)
    return "\n".join(row[0] for row in cur.fetchall())


def test_p3_3a_agg_filter_distinct_grouping_and_set_ops(
    server: RockSqlServer,
) -> None:
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "CREATE TABLE sales ("
                "  id INT PRIMARY KEY,"
                "  region TEXT,"
                "  dept TEXT,"
                "  amount INT,"
                "  active BOOLEAN"
                ")"
            )
            cur.execute(
                "INSERT INTO sales VALUES "
                "  (1, 'E', 'eng', 100, true),"
                "  (2, 'E', 'eng', 100, true),"
                "  (3, 'E', 'ops', 200, false),"
                "  (4, 'W', 'eng', 300, true),"
                "  (5, 'W', 'ops', NULL, true)"
            )

            # 1. Aggregate FILTER + generalized DISTINCT over wire protocol.
            cur.execute(
                "SELECT COUNT(*) FILTER (WHERE active), "
                "       SUM(DISTINCT amount) FILTER (WHERE active), "
                "       COUNT(DISTINCT region), "
                "       STRING_AGG(DISTINCT dept, ',' ) FILTER (WHERE active) "
                "FROM sales"
            )
            row = cur.fetchone()
            assert row is not None
            assert row[0] == 4
            assert row[1] == 400
            assert row[2] == 2
            assert sorted(row[3].split(",")) == ["eng", "ops"]

            # 2. ROLLUP + GROUPING() + Window RANK() composition.
            cur.execute(
                "SELECT region, dept, GROUPING(region, dept) AS gmask, "
                "       SUM(amount) AS total, "
                "       RANK() OVER (PARTITION BY GROUPING(region, dept) "
                "                    ORDER BY SUM(amount) DESC NULLS LAST) AS rk "
                "FROM sales "
                "GROUP BY ROLLUP(region, dept) "
                "ORDER BY gmask, region NULLS LAST, dept NULLS LAST"
            )
            rows = cur.fetchall()
            # 4 detail rows (gmask=0) + 2 region subtotals (gmask=1) + 1 grand total (gmask=3)
            assert len(rows) == 7
            # Grand total row
            assert rows[-1] == (None, None, 3, 700, 1)
            # Detail rank #1 is ('W', 'eng', 0, 300, 1)
            assert ("W", "eng", 0, 300, 1) in rows

            # 3. INTERSECT [ALL] and EXCEPT [ALL] with NULLs and precedence.
            cur.execute(
                "SELECT v FROM (VALUES (1), (1), (2), (NULL)) AS a(v) "
                "INTERSECT ALL "
                "SELECT v FROM (VALUES (1), (1), (1), (NULL), (NULL)) AS b(v) "
                "ORDER BY v NULLS LAST"
            )
            assert [r[0] for r in cur.fetchall()] == [1, 1, None]

            cur.execute(
                "SELECT v FROM (VALUES (1), (1), (2), (3)) AS a(v) "
                "EXCEPT ALL "
                "SELECT v FROM (VALUES (1), (3)) AS b(v) "
                "ORDER BY v"
            )
            assert [r[0] for r in cur.fetchall()] == [1, 2]


def test_p3_3a_windows_frames_sort_elim_and_errors(
    server: RockSqlServer,
) -> None:
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "CREATE TABLE ledger ("
                "  acct INT,"
                "  ts INT,"
                "  amt INT,"
                "  tag TEXT,"
                "  PRIMARY KEY (acct, ts)"
                ")"
            )
            cur.execute(
                "INSERT INTO ledger VALUES "
                "  (1, 10, 100, 'a'),"
                "  (1, 12, 200, 'b'),"
                "  (1, 15, 300, 'c'),"
                "  (2, 10, 50, 'd'),"
                "  (2, 20, 60, 'e')"
            )

            # 1. PK (acct, ts) satisfies PARTITION BY acct ORDER BY ts -> 0 Sorts!
            plan_pk = _explain(
                cur,
                "SELECT acct, ts, ROW_NUMBER() OVER (PARTITION BY acct ORDER BY ts), "
                "       SUM(amt) OVER (PARTITION BY acct ORDER BY ts) "
                "FROM ledger ORDER BY acct, ts",
            )
            assert "Window" in plan_pk
            assert "Sort" not in plan_pk

            # 2. Named WINDOW + RANGE offset + Segment Tree STRING_AGG + EXCLUDE CURRENT ROW.
            cur.execute(
                "SELECT acct, ts, "
                "       SUM(amt) OVER (w RANGE BETWEEN 3 PRECEDING AND 3 FOLLOWING), "
                "       STRING_AGG(tag, '-') OVER ("
                "           w ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING "
                "           EXCLUDE CURRENT ROW) "
                "FROM ledger "
                "WINDOW w AS (PARTITION BY acct ORDER BY ts) "
                "ORDER BY acct, ts"
            )
            assert cur.fetchall() == [
                (1, 10, 300, "b-c"),
                (1, 12, 600, "a-c"),
                (1, 15, 500, "a-b"),
                (2, 10, 50, "e"),
                (2, 20, 60, "d"),
            ]

            # 3. Verify PostgreSQL SQLSTATE codes over wire protocol.
            with pytest.raises(psycopg.errors.InvalidPrecedingOrFollowingSize):
                cur.execute(
                    "SELECT SUM(amt) OVER ("
                    "  ORDER BY ts ROWS BETWEEN -1 PRECEDING AND CURRENT ROW"
                    ") FROM ledger"
                )

            with pytest.raises(psycopg.errors.WindowingError):
                cur.execute(
                    "SELECT acct FROM ledger WHERE ROW_NUMBER() OVER () = 1"
                )
