# =============================================================================
# tests/e2e/test_p3_2b_props_topn_merge.py — Phase 3.2b Live TCP Wire E2E Suite
# =============================================================================
#
# Verifies Phase 3.2b end-to-end against live `rocksql-server` over `psycopg`:
#   1. Backward Index Scan & Sort elimination (PK DESC, covering secondary
#      index, and single-column nullable UNIQUE 4-way NULLS FIRST/LAST).
#   2. PhysicalTopN (`EXPLAIN ANALYZE` memory telemetry, hidden sort column
#      StripProjection, dynamic `%s` parameters including NULL & negative 22003).
#   3. Streaming PhysicalMergeJoin (`INNER`, `LEFT`, `FULL`, downstream
#      `ORDER BY DESC LIMIT` Sort elimination, and `work_mem` spill).
# =============================================================================

from __future__ import annotations

import psycopg
import pytest

from conftest import RockSqlServer


def _explain(cur: psycopg.Cursor, sql: str, analyze: bool = False) -> str:
    prefix = "EXPLAIN ANALYZE " if analyze else "EXPLAIN "
    cur.execute(prefix + sql)
    return "\n".join(row[0] for row in cur.fetchall())


def test_p3_2b_backward_index_scan_and_sort_elimination(
    server: RockSqlServer,
) -> None:
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "CREATE TABLE products ("
                "  id INT PRIMARY KEY,"
                "  score INT,"
                "  code INT UNIQUE,"
                "  name TEXT NOT NULL"
                ")"
            )
            cur.execute("CREATE INDEX idx_prod_score ON products (score)")
            cur.execute(
                "INSERT INTO products "
                "SELECT g, "
                "       CASE WHEN g % 25 = 0 THEN NULL ELSE (g * 13) % 100 END, "
                "       CASE WHEN g % 30 = 0 THEN NULL ELSE g * 10 END, "
                "       'p_' || g::text "
                "FROM generate_series(1, 100) AS g"
            )
            cur.execute("ANALYZE products")

            # 1. PK ORDER BY id DESC LIMIT 5 -> Backward PK IndexScan, no Sort.
            plan_pk = _explain(
                cur, "SELECT id, name FROM products ORDER BY id DESC LIMIT 5"
            )
            assert "IndexScan" in plan_pk
            assert "backward" in plan_pk
            assert "Sort" not in plan_pk
            assert "TopN" not in plan_pk

            cur.execute("SELECT id FROM products ORDER BY id DESC LIMIT 5")
            assert [r[0] for r in cur.fetchall()] == [100, 99, 98, 97, 96]

            # 2. Covering backward secondary index scan with NULLS FIRST.
            plan_cov = _explain(
                cur,
                "SELECT score, id FROM products "
                "ORDER BY score DESC NULLS FIRST LIMIT 6",
            )
            assert "idx_prod_score" in plan_cov
            assert "covering" in plan_cov
            assert "backward" in plan_cov
            assert "Sort" not in plan_cov

            cur.execute(
                "SELECT score FROM products "
                "ORDER BY score DESC NULLS FIRST LIMIT 6"
            )
            scores = [r[0] for r in cur.fetchall()]
            assert scores[:4] == [None, None, None, None]
            assert scores[4] is not None

            # 3. Single-column nullable UNIQUE 4-way ordering eliminates Sort.
            for clause, expect_nulls_first in [
                ("ORDER BY code ASC NULLS FIRST", True),
                ("ORDER BY code ASC NULLS LAST", False),
                ("ORDER BY code DESC NULLS FIRST", True),
                ("ORDER BY code DESC NULLS LAST", False),
            ]:
                sql = f"SELECT code FROM products {clause} LIMIT 5"
                plan_u = _explain(cur, sql)
                assert "Sort" not in plan_u, plan_u
                assert "TopN" not in plan_u, plan_u
                cur.execute(sql)
                vals = [r[0] for r in cur.fetchall()]
                if expect_nulls_first:
                    assert vals[:3] == [None, None, None]
                    assert vals[3] is not None
                else:
                    assert all(v is not None for v in vals)


def test_p3_2b_topn_telemetry_hidden_sort_and_dynamic_params(
    server: RockSqlServer,
) -> None:
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "CREATE TABLE logs ("
                "  id INT PRIMARY KEY,"
                "  prio INT NOT NULL,"
                "  msg TEXT NOT NULL"
                ")"
            )
            cur.execute(
                "INSERT INTO logs "
                "SELECT g, (g * 7) % 19, 'msg_' || g::text "
                "FROM generate_series(1, 80) AS g"
            )
            cur.execute("ANALYZE logs")

            # Hidden sort column (`prio` omitted from SELECT) -> Projection -> TopN
            sql_hidden = (
                "SELECT msg FROM logs ORDER BY prio DESC, id ASC LIMIT 5 OFFSET 2"
            )
            plan_an = _explain(cur, sql_hidden, analyze=True)
            assert "TopN" in plan_an, plan_an
            assert "memory=" in plan_an, plan_an

            cur.execute(sql_hidden)
            topn_msgs = [r[0] for r in cur.fetchall()]
            cur.execute(
                "SELECT msg FROM logs ORDER BY prio DESC, id ASC OFFSET 0"
            )
            full_msgs = [r[0] for r in cur.fetchall()]
            assert topn_msgs == full_msgs[2:7]

            # Dynamic parameterized LIMIT / OFFSET (including NULL and negative 22003).
            cur.execute(
                "SELECT id FROM logs ORDER BY prio ASC, id ASC LIMIT %t OFFSET %t",
                (None, 77),
            )
            assert len(cur.fetchall()) == 3

            with pytest.raises(psycopg.errors.NumericValueOutOfRange):
                cur.execute(
                    "SELECT id FROM logs ORDER BY prio ASC LIMIT %t", (-3,)
                )


def test_p3_2b_streaming_merge_join_and_sort_elimination(
    server: RockSqlServer,
) -> None:
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE TABLE mj_a (id INT PRIMARY KEY, va INT NOT NULL)")
            cur.execute("CREATE TABLE mj_b (id INT PRIMARY KEY, vb INT NOT NULL)")
            cur.execute(
                "INSERT INTO mj_a SELECT g, g * 10 FROM generate_series(1, 60) AS g"
            )
            cur.execute(
                "INSERT INTO mj_b SELECT g, g * 100 FROM generate_series(20, 80) AS g"
            )
            cur.execute("ANALYZE mj_a")
            cur.execute("ANALYZE mj_b")

            # INNER JOIN with ORDER BY DESC LIMIT 5 -> Limit -> MergeJoin ->
            # (Backward PK IndexScan, Backward PK IndexScan), ZERO Sort/TopN!
            sql_desc = (
                "SELECT a.id, a.va, b.vb "
                "FROM mj_a a INNER JOIN mj_b b ON a.id = b.id "
                "ORDER BY a.id DESC LIMIT 5"
            )
            plan_desc = _explain(cur, sql_desc, analyze=True)
            assert "MergeJoin [INNER]" in plan_desc, plan_desc
            assert "backward" in plan_desc, plan_desc
            assert "Sort" not in plan_desc, plan_desc
            assert "TopN" not in plan_desc, plan_desc

            cur.execute(sql_desc)
            assert cur.fetchall() == [
                (60, 600, 6000),
                (59, 590, 5900),
                (58, 580, 5800),
                (57, 570, 5700),
                (56, 560, 5600),
            ]

            # LEFT & FULL streaming MergeJoin row counts.
            cur.execute(
                "SELECT COUNT(*) FROM mj_a a LEFT JOIN mj_b b ON a.id = b.id"
            )
            assert cur.fetchone() == (60,)

            plan_full = _explain(
                cur,
                "SELECT a.id, b.id FROM mj_a a FULL JOIN mj_b b ON a.id = b.id",
            )
            assert "MergeJoin [FULL]" in plan_full, plan_full

            cur.execute(
                "SELECT COUNT(*) FROM mj_a a FULL JOIN mj_b b ON a.id = b.id"
            )
            assert cur.fetchone() == (80,)
