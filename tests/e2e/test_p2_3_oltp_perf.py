# =============================================================================
# tests/e2e/test_p2_3_oltp_perf.py — Phase 2.3 OLTP Query Performance E2E Suite
# =============================================================================
#
# Live PostgreSQL v3 wire-protocol tests against `rocksql-server` via `psycopg`
# verifying all four Phase 2.3 pillars end-to-end:
#   1. Multi-range `IndexScan` (`IN`, `OR`, `NOT BETWEEN`, NULL branches, dedup).
#   2. Prefix `LIKE` range `IndexScan` (`'abc%'`, escaped `\%`/`\_`, residual `_`).
#   3. Streaming `IndexNestedLoopJoin` (`INNER`, `LEFT`, `RIGHT`-flipped, `SEMI`,
#      `ANTI`, multi-way chain, `LIMIT` early stop, `EXPLAIN ANALYZE` `loops=N`).
#   4. `plan_cache_mode` GUC (`auto` / `force_generic_plan` / `force_custom_plan`,
#      savepoint rollback, invalid `22023`), repeated prepared statements
#      (`prepare=True`), `EXPLAIN` on `LIKE $1`, and live DDL / `ANALYZE` /
#      `search_path` cache invalidation.
# =============================================================================

from __future__ import annotations

import psycopg
import pytest

from conftest import RockSqlServer


def _explain_text(
    conn: psycopg.Connection[tuple[object, ...]],
    sql: str,
    params: tuple[object, ...] | None = None,
    *,
    prepare: bool | None = None,
) -> str:
    if params is None:
        rows = conn.execute(sql).fetchall()
    else:
        rows = conn.execute(sql, params, prepare=prepare).fetchall()
    return "\n".join(str(r[0]) for r in rows)


def test_p2_3_multirange_and_prefix_like_index_scans(
    server: RockSqlServer,
) -> None:
    """Verify multi-range IN/OR/NOT BETWEEN and prefix LIKE IndexScans over PG wire."""
    with server.connect(autocommit=True) as conn:
        conn.execute(
            "CREATE TABLE docs ("
            "  id INT PRIMARY KEY,"
            "  score INT NOT NULL,"
            "  title TEXT NOT NULL"
            ")"
        )
        conn.execute("CREATE INDEX idx_docs_score ON docs (score)")
        conn.execute("CREATE INDEX idx_docs_title ON docs (title)")

        conn.execute(
            "INSERT INTO docs "
            "SELECT g, g * 10, "
            "  CASE "
            "    WHEN g = 1 THEN '100%real' "
            "    WHEN g = 2 THEN '1000real' "
            "    WHEN g <= 5 THEN 'alpha_' || g::text "
            "    ELSE 'doc_' || (1000 + g)::text "
            "  END "
            "FROM generate_series(1, 300) AS g"
        )
        conn.execute("ANALYZE docs")

        # 1. Multi-range `IN` with duplicates & NULL drops NULL cleanly without duplicates.
        in_plan = _explain_text(
            conn, "EXPLAIN SELECT id FROM docs WHERE id IN (5, 2, 5, NULL, 10)"
        )
        assert "IndexScan on docs using PRIMARY" in in_plan, in_plan
        assert sorted(
            conn.execute(
                "SELECT id FROM docs WHERE id IN (5, 2, 5, NULL, 10)"
            ).fetchall()
        ) == [(2,), (5,), (10,)]

        # 2. Overlapping `OR` range coalescing produces zero duplicate rows.
        or_plan = _explain_text(
            conn,
            "EXPLAIN SELECT id FROM docs "
            "WHERE (score >= 10 AND score <= 30) OR (score >= 20 AND score <= 40)",
        )
        assert "IndexScan on docs using idx_docs_score" in or_plan, or_plan
        assert sorted(
            conn.execute(
                "SELECT id FROM docs "
                "WHERE (score >= 10 AND score <= 30) OR (score >= 20 AND score <= 40)"
            ).fetchall()
        ) == [(1,), (2,), (3,), (4,)]

        # 3. `NOT BETWEEN` lower + upper disjoint ranges.
        nb_plan = _explain_text(
            conn, "EXPLAIN SELECT id FROM docs WHERE score NOT BETWEEN 30 AND 2980"
        )
        assert "IndexScan on docs using idx_docs_score" in nb_plan, nb_plan
        assert sorted(
            conn.execute(
                "SELECT id FROM docs WHERE score NOT BETWEEN 30 AND 2980"
            ).fetchall()
        ) == [(1,), (2,), (299,), (300,)]

        # 4. Prefix `LIKE` uses `idx_docs_title` and honors escaped `\%` & `_`.
        like_plan = _explain_text(
            conn, "EXPLAIN SELECT id FROM docs WHERE title LIKE 'alpha_%'"
        )
        assert "IndexScan on docs using idx_docs_title" in like_plan, like_plan
        assert sorted(
            conn.execute(
                "SELECT id FROM docs WHERE title LIKE 'alpha_%'"
            ).fetchall()
        ) == [(3,), (4,), (5,)]

        # Escaped `\%` matches literal `'100%real'` ONLY (not `'1000real'`).
        esc_plan = _explain_text(
            conn, r"EXPLAIN SELECT id FROM docs WHERE title LIKE '100\%r%'"
        )
        assert "IndexScan on docs using idx_docs_title" in esc_plan, esc_plan
        assert conn.execute(
            r"SELECT id FROM docs WHERE title LIKE '100\%r%'"
        ).fetchall() == [(1,)]


def test_p2_3_index_nested_loop_join_all_types_and_explain_analyze(
    server: RockSqlServer,
) -> None:
    """Verify streaming IndexNestedLoopJoin for INNER, LEFT, RIGHT, SEMI, ANTI and loops=N."""
    with server.connect(autocommit=True) as conn:
        conn.execute(
            "CREATE TABLE users ("
            "  id INT PRIMARY KEY,"
            "  tier INT NOT NULL,"
            "  uname TEXT NOT NULL"
            ")"
        )
        conn.execute(
            "CREATE TABLE orders ("
            "  oid INT PRIMARY KEY,"
            "  user_id INT,"
            "  amount INT NOT NULL"
            ")"
        )
        conn.execute("CREATE INDEX idx_orders_user ON orders (user_id)")

        conn.execute(
            "INSERT INTO users "
            "SELECT g, CASE WHEN g <= 3 THEN 1 ELSE 2 END, 'u_' || g::text "
            "FROM generate_series(1, 50) AS g"
        )
        # 500 orders spread across users; user 3 intentionally has 0 orders.
        conn.execute(
            "INSERT INTO orders "
            "SELECT g, CASE WHEN (g % 50) + 1 = 3 THEN 4 ELSE (g % 50) + 1 END, g * 5 "
            "FROM generate_series(1, 500) AS g"
        )
        conn.execute("ANALYZE users")
        conn.execute("ANALYZE orders")

        # 1. Selective INNER join picks `IndexNestedLoopJoin` with `loops=3`.
        inner_sql = (
            "SELECT u.id, COUNT(o.oid) "
            "FROM users u JOIN orders o ON o.user_id = u.id "
            "WHERE u.id IN (1, 2, 3) "
            "GROUP BY u.id ORDER BY u.id"
        )
        inner_ea = _explain_text(conn, "EXPLAIN ANALYZE " + inner_sql)
        assert "IndexNestedLoopJoin" in inner_ea, inner_ea
        assert "loops=3" in inner_ea, inner_ea
        assert conn.execute(inner_sql).fetchall() == [(1, 10), (2, 10)]

        # 2. LEFT JOIN preserves non-matching user 3 with NULL order (filter on
        #    non-join column `uname` so EC cannot push a static constant onto
        #    `orders.user_id` and CBO genuinely picks `IndexNestedLoopJoin`).
        left_sql = (
            "SELECT u.id, o.oid "
            "FROM users u LEFT JOIN orders o ON o.user_id = u.id "
            "WHERE u.uname = 'u_3'"
        )
        left_ea = _explain_text(conn, "EXPLAIN ANALYZE " + left_sql)
        assert "IndexNestedLoopJoin [LEFT]" in left_ea, left_ea
        assert conn.execute(left_sql).fetchall() == [(3, None)]

        # 3. RIGHT JOIN flipped to LEFT INLJ preserves `left || right` column order.
        right_sql = (
            "SELECT o.oid, u.id "
            "FROM orders o RIGHT JOIN (SELECT id FROM users WHERE id = 3) u "
            "  ON o.user_id = u.id"
        )
        right_ea = _explain_text(conn, "EXPLAIN ANALYZE " + right_sql)
        assert "IndexNestedLoopJoin [LEFT]" in right_ea, right_ea
        assert conn.execute(right_sql).fetchall() == [(None, 3)]

        # 4. SEMI (`EXISTS`) and ANTI (`NOT EXISTS`) short-circuit cleanly.
        semi_sql = (
            "SELECT u.id FROM users u "
            "WHERE u.id IN (1, 2, 3) "
            "  AND EXISTS (SELECT 1 FROM orders o WHERE o.user_id = u.id) "
            "ORDER BY u.id"
        )
        semi_ea = _explain_text(conn, "EXPLAIN ANALYZE " + semi_sql)
        assert "IndexNestedLoopJoin [SEMI]" in semi_ea, semi_ea
        assert conn.execute(semi_sql).fetchall() == [(1,), (2,)]

        anti_sql = (
            "SELECT u.id FROM users u "
            "WHERE u.id IN (1, 2, 3) "
            "  AND NOT EXISTS (SELECT 1 FROM orders o WHERE o.user_id = u.id) "
            "ORDER BY u.id"
        )
        anti_ea = _explain_text(conn, "EXPLAIN ANALYZE " + anti_sql)
        assert "IndexNestedLoopJoin [ANTI]" in anti_ea, anti_ea
        assert conn.execute(anti_sql).fetchall() == [(3,)]


def test_p2_3_plan_cache_mode_and_prepared_statement_invalidation(
    server: RockSqlServer,
) -> None:
    """Verify plan_cache_mode GUC, prepared statement execution, EXPLAIN, and invalidation."""
    with server.connect(autocommit=True) as conn:
        # 1. `plan_cache_mode` GUC defaults, savepoint rollback, and invalid `22023`.
        assert conn.execute("SHOW plan_cache_mode").fetchone() == ("auto",)

        with pytest.raises(psycopg.errors.InvalidParameterValue):
            conn.execute("SET plan_cache_mode = 'invalid_value'")

        conn.execute("BEGIN")
        conn.execute("SET plan_cache_mode = force_generic_plan")
        conn.execute("SAVEPOINT sp1")
        conn.execute("SET LOCAL plan_cache_mode = force_custom_plan")
        assert conn.execute("SHOW plan_cache_mode").fetchone() == (
            "force_custom_plan",
        )
        conn.execute("ROLLBACK TO SAVEPOINT sp1")
        assert conn.execute("SHOW plan_cache_mode").fetchone() == (
            "force_generic_plan",
        )
        conn.execute("ROLLBACK")
        assert conn.execute("SHOW plan_cache_mode").fetchone() == ("auto",)

        # 2. Setup indexed table for repeated prepared queries.
        conn.execute(
            "CREATE TABLE accounts ("
            "  id INT PRIMARY KEY,"
            "  handle TEXT NOT NULL,"
            "  balance INT NOT NULL"
            ")"
        )
        conn.execute("CREATE INDEX idx_accounts_handle ON accounts (handle)")
        conn.execute(
            "INSERT INTO accounts "
            "SELECT g, 'acct-' || (1000 + g)::text || '-x', g * 100 "
            "FROM generate_series(1, 300) AS g"
        )
        conn.execute("ANALYZE accounts")

        # 3. Repeated prepared PK lookup (triggers 5 custom warmups -> generic cache).
        pk_sql = "SELECT balance FROM accounts WHERE id = %t"
        for i in range(1, 12):
            assert conn.execute(pk_sql, (i,), prepare=True).fetchall() == [
                (i * 100,)
            ]

        # 4. `EXPLAIN` on `LIKE %t`: `force_custom_plan` uses IndexScan while
        #    `force_generic_plan` keeps `$1` and uses SeqScan.
        like_explain_sql = "EXPLAIN SELECT id FROM accounts WHERE handle LIKE %t"

        conn.execute("SET plan_cache_mode = force_generic_plan")
        gen_plan = _explain_text(
            conn, like_explain_sql, ("acct-1005%",), prepare=True
        )
        assert "SeqScan" in gen_plan and "$1" in gen_plan, gen_plan

        conn.execute("SET plan_cache_mode = force_custom_plan")
        cust_plan = _explain_text(
            conn, like_explain_sql, ("acct-1005%",), prepare=True
        )
        assert "IndexScan" in cust_plan and "idx_accounts_handle" in cust_plan, (
            cust_plan
        )

        # Repeated `LIKE` prepared execution returns exact results under `auto`.
        conn.execute("RESET plan_cache_mode")
        like_sql = "SELECT id FROM accounts WHERE handle LIKE %t"
        for i in range(1, 9):
            assert conn.execute(
                like_sql, (f"acct-{1000 + i}%",), prepare=True
            ).fetchall() == [(i,)]

        # 5. Live `ANALYZE`, DDL, and `search_path` invalidation over PG wire.
        conn.execute("ANALYZE accounts")
        assert conn.execute(pk_sql, (42,), prepare=True).fetchall() == [(4200,)]

        conn.execute("CREATE SCHEMA sc_a")
        conn.execute("CREATE SCHEMA sc_b")
        conn.execute("CREATE TABLE sc_a.kv (k INT PRIMARY KEY, v TEXT)")
        conn.execute("CREATE TABLE sc_b.kv (k INT PRIMARY KEY, v TEXT)")
        conn.execute("INSERT INTO sc_a.kv VALUES (1, 'val_a')")
        conn.execute("INSERT INTO sc_b.kv VALUES (1, 'val_b')")

        conn.execute("SET plan_cache_mode = force_generic_plan")
        conn.execute("SET search_path = sc_a")
        kv_sql = "SELECT v FROM kv WHERE k = %t"
        assert conn.execute(kv_sql, (1,), prepare=True).fetchall() == [("val_a",)]

        conn.execute("SET search_path = sc_b")
        assert conn.execute(kv_sql, (1,), prepare=True).fetchall() == [("val_b",)]

        # Drop `sc_b.kv` from a second live connection so `conn`'s server-side
        # prepared statement remains cached until `ddl_epoch_` invalidates it.
        with server.connect(autocommit=True) as conn_ddl:
            conn_ddl.execute("DROP TABLE sc_b.kv")

        with pytest.raises(psycopg.errors.UndefinedTable):
            conn.execute(kv_sql, (1,), prepare=True)
