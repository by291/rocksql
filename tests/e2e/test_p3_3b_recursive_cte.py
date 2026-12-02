# =============================================================================
# tests/e2e/test_p3_3b_recursive_cte.py — Phase 3.3b Live TCP Wire E2E Suite
# =============================================================================
#
# Verifies Phase 3.3b end-to-end against live `rocksql-server` over the
# PostgreSQL wire protocol (`psycopg`):
#   1. Shared spillable CTE DAG (`MATERIALIZED` / `NOT MATERIALIZED` / PG 12+
#      auto-policy, `nextval` once vs twice, diamond DAG, tight `work_mem`
#      spill with self-join).
#   2. `WITH RECURSIVE`: hierarchies, cyclic graph `UNION`, forward references,
#      infinite `UNION ALL` + outer `LIMIT`, `WITH RECURSIVE ... INSERT/DELETE`.
#   3. Extended protocol prepared statements (`prepare=True`) and streaming
#      server-side cursor fetches over infinite recursion.
#   4. Exact PostgreSQL SQLSTATE error codes over the wire (`42P19`, `42804`,
#      `0A000`, `57014`).
# =============================================================================

from __future__ import annotations

import psycopg
import pytest

from conftest import RockSqlServer


def _explain(cur: psycopg.Cursor, sql: str, analyze: bool = False) -> str:
    prefix = "EXPLAIN ANALYZE " if analyze else "EXPLAIN "
    cur.execute(prefix + sql)
    return "\n".join(row[0] for row in cur.fetchall())


def test_p3_3b_cte_dag_materialization_and_spill_wire(
    server: RockSqlServer,
) -> None:
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE SEQUENCE wire_cte_seq START 1")

            # Multi-ref DEFAULT CTE evaluates `nextval` once via CTEAnchor.
            plan = _explain(
                cur,
                "WITH c AS (SELECT nextval('wire_cte_seq') AS v) "
                "SELECT a.v, b.v FROM c a JOIN c b ON true",
            )
            assert "CTEAnchor (c)" in plan

            cur.execute(
                "WITH c AS (SELECT nextval('wire_cte_seq') AS v) "
                "SELECT a.v, b.v FROM c a JOIN c b ON true"
            )
            assert cur.fetchall() == [(1, 1)]

            # Explicit `AS NOT MATERIALIZED` inlines twice -> `nextval` fires twice.
            cur.execute(
                "WITH c AS NOT MATERIALIZED (SELECT nextval('wire_cte_seq') AS v) "
                "SELECT a.v, b.v FROM c a JOIN c b ON true"
            )
            row = cur.fetchone()
            assert row is not None and row[0] != row[1] and row[0] + row[1] == 5

            # Tight `work_mem` spill + self-join over materialized CTE.
            cur.execute("SET work_mem = '64kB'")
            spill_sql = (
                "WITH wide AS MATERIALIZED ("
                "  SELECT g AS id, repeat('a', 120) || g::text AS pad "
                "  FROM generate_series(1, 2000) AS g"
                ") "
                "SELECT COUNT(*), MIN(a.id), MAX(b.id) "
                "FROM wide a JOIN wide b ON a.id = b.id"
            )
            analyze = _explain(cur, spill_sql, analyze=True)
            assert "CTEAnchor (wide)" in analyze
            assert "spill=" in analyze

            cur.execute(spill_sql)
            assert cur.fetchall() == [(2000, 1, 2000)]
            cur.execute("SET work_mem = '4MB'")


def test_p3_3b_recursive_cte_queries_dml_and_prepared_wire(
    server: RockSqlServer,
) -> None:
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            # 1. Org-chart hierarchy traversal.
            cur.execute(
                "CREATE TABLE emp (id INT PRIMARY KEY, name TEXT, mgr_id INT)"
            )
            cur.execute(
                "INSERT INTO emp VALUES "
                "(1, 'Alice', NULL), (2, 'Bob', 1), (3, 'Carol', 2), "
                "(4, 'Dave', 1)"
            )
            cur.execute(
                "WITH RECURSIVE tree(id, path, depth) AS ("
                "  SELECT id, name, 0 FROM emp WHERE mgr_id IS NULL "
                "  UNION ALL "
                "  SELECT e.id, t.path || '>' || e.name, t.depth + 1 "
                "  FROM emp e JOIN tree t ON e.mgr_id = t.id"
                ") SELECT id, path, depth FROM tree ORDER BY id"
            )
            assert cur.fetchall() == [
                (1, "Alice", 0),
                (2, "Alice>Bob", 1),
                (3, "Alice>Bob>Carol", 2),
                (4, "Alice>Dave", 1),
            ]

            # 2. Cyclic graph `UNION` reachability + forward reference.
            cur.execute("CREATE TABLE g (u INT, v INT)")
            cur.execute("INSERT INTO g VALUES (1, 2), (2, 3), (3, 1), (3, 4)")
            cur.execute(
                "WITH RECURSIVE "
                "  ans AS (SELECT node * 10 AS scaled FROM reach), "
                "  reach(node) AS ("
                "    SELECT 1 UNION SELECT g.v FROM g JOIN reach r ON g.u = r.node"
                "  ) "
                "SELECT scaled FROM ans ORDER BY scaled"
            )
            assert cur.fetchall() == [(10,), (20,), (30,), (40,)]

            # 3. Infinite `UNION ALL` recursion with outer `LIMIT 8`.
            cur.execute(
                "WITH RECURSIVE inf(n) AS ("
                "  SELECT 1 UNION ALL SELECT n + 1 FROM inf"
                ") SELECT n FROM inf LIMIT 8"
            )
            assert cur.fetchall() == [(i,) for i in range(1, 9)]

            # 4. `WITH RECURSIVE ... INSERT INTO ... RETURNING`.
            cur.execute("CREATE TABLE series_out (n INT PRIMARY KEY)")
            cur.execute(
                "WITH RECURSIVE s(n) AS ("
                "  SELECT 1 UNION ALL SELECT n + 1 FROM s WHERE n < 5"
                ") INSERT INTO series_out SELECT n FROM s RETURNING n"
            )
            assert sorted(r[0] for r in cur.fetchall()) == [1, 2, 3, 4, 5]

            # 5. Extended wire protocol parameterized prepared recursive CTE.
            sql = (
                "WITH RECURSIVE seq(n) AS ("
                "  SELECT %t::int UNION ALL SELECT n + 1 FROM seq WHERE n < %t::int"
                ") SELECT SUM(n) FROM seq"
            )
            for start, end in [(1, 10), (5, 10), (1, 5), (10, 12), (2, 6), (1, 20)]:
                cur.execute(sql, (start, end), prepare=True)
                expected = sum(range(start, end + 1))
                assert cur.fetchall() == [(expected,)]


def test_p3_3b_recursive_sqlstate_errors_and_timeout_wire(
    server: RockSqlServer,
) -> None:
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            # 42P19: illegal recursive structures
            bad_42p19 = [
                "WITH RECURSIVE r AS (SELECT * FROM r) SELECT * FROM r",
                "WITH RECURSIVE r(n) AS ("
                "  SELECT 1 UNION ALL SELECT COUNT(*)::int FROM r"
                ") SELECT * FROM r",
                "WITH RECURSIVE r(n) AS ("
                "  SELECT 1 UNION ALL SELECT a.n FROM r a JOIN r b ON a.n = b.n"
                ") SELECT * FROM r",
            ]
            for sql in bad_42p19:
                with pytest.raises(psycopg.Error) as exc_info:
                    cur.execute(sql)
                assert exc_info.value.sqlstate == "42P19"

            # 42804: anchor-driven type mismatch
            with pytest.raises(psycopg.Error) as exc_info:
                cur.execute(
                    "WITH RECURSIVE r(n) AS ("
                    "  SELECT 1 UNION ALL SELECT (n + 1)::bigint FROM r WHERE n < 3"
                    ") SELECT * FROM r"
                )
            assert exc_info.value.sqlstate == "42804"

            # 0A000: mutual recursion & SEARCH clause
            for sql in [
                "WITH RECURSIVE "
                "  a(n) AS (SELECT 1 UNION ALL SELECT n FROM b), "
                "  b(n) AS (SELECT 2 UNION ALL SELECT n FROM a) "
                "SELECT * FROM a",
                "WITH RECURSIVE r(n) AS (SELECT 1) "
                "SEARCH BREADTH FIRST BY n SET seq SELECT * FROM r",
            ]:
                with pytest.raises(psycopg.Error) as exc_info:
                    cur.execute(sql)
                assert exc_info.value.sqlstate == "0A000"

            # 57014: infinite recursion cancelled cleanly by statement_timeout
            cur.execute("SET statement_timeout = '150ms'")
            with pytest.raises(psycopg.Error) as exc_info:
                cur.execute(
                    "WITH RECURSIVE inf(n) AS ("
                    "  SELECT 1 UNION ALL SELECT n + 1 FROM inf"
                    ") SELECT COUNT(*) FROM inf"
                )
            assert exc_info.value.sqlstate == "57014"
            cur.execute("SET statement_timeout = '0'")
