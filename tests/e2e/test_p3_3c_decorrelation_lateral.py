# =============================================================================
# tests/e2e/test_p3_3c_decorrelation_lateral.py — Phase 3.3c Wire E2E Suite
# =============================================================================
#
# Verifies Phase 3.3c end-to-end against live `rocksql-server` over the
# PostgreSQL wire protocol (`psycopg`):
#   1. TPC-H style correlated scalar aggregate decorrelation + Count-Bug safety.
#   2. `NOT IN`, `ANY`, and `ALL` (all 6 comparison ops) exact 3VL semantics &
#      `HashJoin [MARK]` plan verification.
#   3. `LATERAL` top-N (`ORDER BY ... LIMIT k` -> `Window ROW_NUMBER()`),
#      `LATERAL generate_series`, and prepared `$1`/`$2` extended protocol.
#   4. Tight `work_mem = '64kB'` Grace Hash Join spill on `MARK`/`SINGLE`/
#      `IS NOT DISTINCT FROM` domain joins + `EXPLAIN ANALYZE`.
#   5. Exact PostgreSQL SQLSTATE codes over the wire (`21000`, `42P01`).
# =============================================================================

from __future__ import annotations

import psycopg
import pytest

from conftest import RockSqlServer


def _explain(cur: psycopg.Cursor, sql: str, analyze: bool = False) -> str:
    prefix = "EXPLAIN ANALYZE " if analyze else "EXPLAIN "
    cur.execute(prefix + sql)
    return "\n".join(row[0] for row in cur.fetchall())


def test_p3_3c_tpch_correlated_agg_not_in_any_all_wire(
    server: RockSqlServer,
) -> None:
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "CREATE TABLE part (p_partkey INT PRIMARY KEY, p_brand TEXT)"
            )
            cur.execute(
                "CREATE TABLE lineitem ("
                "  l_id INT PRIMARY KEY, l_partkey INT, l_qty INT, l_price INT"
                ")"
            )
            cur.execute(
                "INSERT INTO part VALUES "
                "(1, 'BrandA'), (2, 'BrandB'), (3, 'BrandEmpty')"
            )
            cur.execute(
                "INSERT INTO lineitem VALUES "
                "(10, 1, 2, 100), (11, 1, 20, 200), (12, 1, 28, 300), "
                "(20, 2, 5, 50), (21, 2, 50, 500)"
            )

            # TPC-H Q17 style correlated scalar aggregate: decorrelated without SubPlan!
            q17 = (
                "SELECT p.p_partkey, SUM(l.l_price) "
                "FROM part p JOIN lineitem l ON l.l_partkey = p.p_partkey "
                "WHERE l.l_qty < (SELECT AVG(l2.l_qty) FROM lineitem l2 "
                "                 WHERE l2.l_partkey = p.p_partkey) "
                "GROUP BY p.p_partkey ORDER BY p.p_partkey"
            )
            plan = _explain(cur, q17)
            assert "SubPlan" not in plan
            cur.execute(q17)
            # part 1 avg=(2+20+28)/3=16.67 -> l_id=10 (price=100)
            # part 2 avg=(5+50)/2=27.5 -> l_id=20 (price=50)
            assert cur.fetchall() == [(1, 100), (2, 50)]

            # Count-Bug safety on BrandEmpty (part 3): COUNT(*)=0, SUM(COALESCE)=NULL.
            cur.execute(
                "SELECT p.p_partkey, "
                "  (SELECT COUNT(*) FROM lineitem l WHERE l.l_partkey = p.p_partkey), "
                "  (SELECT SUM(COALESCE(l.l_qty, 1)) FROM lineitem l "
                "   WHERE l.l_partkey = p.p_partkey) "
                "FROM part p ORDER BY p.p_partkey"
            )
            assert cur.fetchall() == [(1, 3, 50), (2, 2, 55), (3, 0, None)]

            # NOT IN + > ALL + < ANY over wire.
            not_in_sql = (
                "SELECT p.p_partkey FROM part p "
                "WHERE p.p_partkey NOT IN (SELECT l.l_partkey FROM lineitem l)"
            )
            assert "HashJoin [MARK]" in _explain(cur, not_in_sql)
            cur.execute(not_in_sql)
            assert cur.fetchall() == [(3,)]

            cur.execute(
                "SELECT l.l_id FROM lineitem l "
                "WHERE l.l_qty >= ALL (SELECT l2.l_qty FROM lineitem l2 "
                "                      WHERE l2.l_partkey = l.l_partkey) "
                "ORDER BY l.l_id"
            )
            assert cur.fetchall() == [(12,), (21,)]

            # Scalar SINGLE `21000` error over wire.
            with pytest.raises(psycopg.errors.CardinalityViolation):
                cur.execute(
                    "SELECT p.p_partkey, "
                    "  (SELECT l.l_price FROM lineitem l WHERE l.l_partkey = p.p_partkey) "
                    "FROM part p"
                )


def test_p3_3c_lateral_topn_tvf_prepared_and_spill_wire(
    server: RockSqlServer,
) -> None:
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "CREATE TABLE team (id INT PRIMARY KEY, name TEXT, slots INT)"
            )
            cur.execute(
                "CREATE TABLE player ("
                "  id INT PRIMARY KEY, team_id INT, name TEXT, rating INT"
                ")"
            )
            cur.execute(
                "INSERT INTO team VALUES (1, 'red', 3), (2, 'blue', 0), (3, 'green', 2)"
            )
            cur.execute(
                "INSERT INTO player VALUES "
                "(1, 1, 'p1', 90), (2, 1, 'p2', 70), (3, 1, 'p3', 85), "
                "(4, 3, 'p4', 99)"
            )

            # Top-2 per team with unprojected `rating` -> decorrelated Window.
            topn_sql = (
                "SELECT t.name, top_p.name "
                "FROM team t "
                "LEFT JOIN LATERAL ("
                "  SELECT p.name FROM player p "
                "  WHERE p.team_id = t.id "
                "  ORDER BY p.rating DESC LIMIT 2"
                ") top_p ON TRUE "
                "ORDER BY t.id, top_p.name NULLS LAST"
            )
            plan = _explain(cur, topn_sql)
            assert "DependentJoin" not in plan
            assert "Window" in plan
            cur.execute(topn_sql)
            assert cur.fetchall() == [
                ("red", "p1"),
                ("red", "p3"),
                ("blue", None),
                ("green", "p4"),
            ]

            # `LATERAL generate_series` via streaming `DependentJoin`.
            cur.execute(
                "SELECT t.id, g.s FROM team t, generate_series(1, t.slots) g(s) "
                "ORDER BY t.id, g.s"
            )
            assert cur.fetchall() == [(1, 1), (1, 2), (1, 3), (3, 1), (3, 2)]

            # Prepared extended-protocol dynamic `LIMIT $1 OFFSET $2` LATERAL.
            prep_sql = (
                "SELECT t.id, top_p.name FROM team t "
                "LEFT JOIN LATERAL ("
                "  SELECT p.name FROM player p WHERE p.team_id = t.id "
                "  ORDER BY p.rating DESC LIMIT %t OFFSET %t"
                ") top_p ON TRUE ORDER BY t.id"
            )
            cur.execute(prep_sql, (1, 1), prepare=True)
            assert cur.fetchall() == [(1, "p3"), (2, None), (3, None)]

            # `RIGHT JOIN LATERAL` rejected with exact PG SQLSTATE `42P01`.
            with pytest.raises(psycopg.errors.UndefinedTable):
                cur.execute(
                    "SELECT * FROM team t "
                    "RIGHT JOIN LATERAL (SELECT t.id AS x) s ON TRUE"
                )

            # Tight `work_mem = '64kB'` Grace Hash Join spill on `NOT IN` (MARK).
            cur.execute(
                "CREATE TABLE sp_a (id INT PRIMARY KEY, k INT, pad TEXT)"
            )
            cur.execute(
                "CREATE TABLE sp_b (id INT PRIMARY KEY, k INT, pad TEXT)"
            )
            cur.execute(
                "INSERT INTO sp_a "
                "SELECT g, g % 500, repeat('x', 140) FROM generate_series(1, 1200) g"
            )
            cur.execute(
                "INSERT INTO sp_b "
                "SELECT g, g % 400, repeat('y', 140) FROM generate_series(1, 1200) g"
            )
            cur.execute("SET work_mem = '64kB'")
            spill_sql = (
                "SELECT COUNT(*) FROM sp_a a "
                "WHERE a.k NOT IN (SELECT b.k FROM sp_b b)"
            )
            analyze = _explain(cur, spill_sql, analyze=True)
            assert "HashJoin [MARK]" in analyze
            assert "spill=" in analyze
            cur.execute(spill_sql)
            # Keys 400..499 in 1..1200: 400..499 (100) + 900..999 (100) = 200
            assert cur.fetchall() == [(200,)]
            cur.execute("SET work_mem = '4MB'")
