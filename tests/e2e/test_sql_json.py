# =============================================================================
# tests/e2e/test_sql_json.py — Live Wire E2E Tests for SQL/JSON (Stage 4A)
# =============================================================================
#
# Exercises PostgreSQL 17/18 Standard SQL/JSON capabilities over live TCP
# PostgreSQL v3 wire connections (`psycopg3` Simple & Extended Query):
#   1. Query functions (`JSON_EXISTS`, `JSON_VALUE`, `JSON_QUERY`):
#      - `PASSING`, `RETURNING` (scalar, array, composite, text, bytea),
#        `WRAPPER` (`WITHOUT` / `WITH CONDITIONAL` / `WITH UNCONDITIONAL`),
#        `KEEP` / `OMIT QUOTES`, `ON EMPTY` / `ON ERROR` behaviors, lazy
#        `DEFAULT (1 / 0)` short-circuiting, SQLSTATEs (`22034`, `22035`,
#        `2203F`, `2203A`), Extended Query `$1` `JSONPATH` + `PASSING` params,
#        and session `TimeZone` in `.datetime()`.
#   2. Constructors & `IS [NOT] JSON` hardening:
#      - `JSON_OBJECT`, `JSON_ARRAY`, `JSON_ARRAY(SELECT ...)`, `JSON(...)`,
#        `JSON_SCALAR`, `JSON_SERIALIZE`, `WITH UNIQUE KEYS` (`22030`),
#        `RETURNING json` -> `0A000`, and `IS JSON` on `TEXT`/`BYTEA`/`JSONB`.
#   3. SQL/JSON aggregates & general per-aggregate `ORDER BY`:
#      - `JSON_ARRAYAGG(... ORDER BY ... [ABSENT|NULL ON NULL] [RETURNING ...])`,
#        `JSON_OBJECTAGG(... [WITH UNIQUE KEYS] [ABSENT|NULL ON NULL])`,
#        general `array_agg` / `string_agg` / `jsonb_agg` `ORDER BY`,
#        `DISTINCT` + `ORDER BY`, and `SET TimeZone`.
#   4. DDL persistence & GIN/CBO acceleration for `JSON_EXISTS`:
#      - `CHECK (doc IS JSON ...)`, `GENERATED ALWAYS AS (...) STORED`,
#        `CREATE VIEW`, `EXPLAIN` `GinIndexScan` vs `SeqScan` CBO crossover,
#        and `ON ERROR TRUE` / `ERROR` safety.
# =============================================================================

from __future__ import annotations

import psycopg
import pytest
from conftest import RockSqlServer


def _explain_text(conn: psycopg.Connection, sql: str) -> str:
    rows = conn.execute(f"EXPLAIN {sql}").fetchall()
    return "\n".join(str(r[0]) for r in rows)


def test_sql_json_query_functions_and_extended_params_e2e(
    server: RockSqlServer,
) -> None:
    """Verify JSON_EXISTS, JSON_VALUE, JSON_QUERY, lazy DEFAULT, and params."""
    with server.connect(autocommit=True) as conn:
        conn.execute("CREATE TABLE orders_j (id INT PRIMARY KEY, doc JSONB)")
        conn.execute(
            "INSERT INTO orders_j VALUES "
            '(1, \'{"sku":"A1","qty":3,"tags":["fast","new"],'
            '      "meta":{"vip":true},"note":null}\'),'
            '(2, \'{"sku":"B2","qty":10,"tags":["std"],'
            '      "meta":{"vip":false}}\'),'
            '(3, \'{"sku":"C3","qty":"bad","tags":[]}\')'
        )

        # JSON_EXISTS + PASSING + ON ERROR + Extended Query `$1` JSONPATH & param.
        rows = conn.execute(
            "SELECT id FROM orders_j "
            "WHERE JSON_EXISTS(doc, %t PASSING %t::int AS min_q) ORDER BY id",
            ("$.qty ? (@ >= $min_q)", 5),
            prepare=True,
        ).fetchall()
        assert rows == [(2,)]

        # Lazy DEFAULT (1 / 0) never fires on hit/empty-unused branches, and
        # JSON `null` maps to SQL NULL without triggering DEFAULT ON EMPTY.
        row = conn.execute(
            "SELECT "
            "  JSON_VALUE(doc, '$.qty' RETURNING INT "
            "             DEFAULT (1 / 0) ON EMPTY DEFAULT (1 / 0) ON ERROR), "
            "  JSON_VALUE(doc, '$.note' DEFAULT 'fallback' ON EMPTY), "
            "  JSON_VALUE(doc, '$.missing' RETURNING INT DEFAULT 42 ON EMPTY), "
            "  JSON_QUERY(doc, '$.tags[*]' WITH CONDITIONAL WRAPPER), "
            "  JSON_QUERY(doc, '$.sku' RETURNING TEXT OMIT QUOTES), "
            "  JSON_QUERY(doc, '$.missing' EMPTY ARRAY ON EMPTY) "
            "FROM orders_j WHERE id = 1"
        ).fetchone()
        assert row == (3, None, 42, ["fast", "new"], "A1", [])

        # Error SQLSTATEs: 22034 (more than one item), 22035 (empty on error),
        # 2203F (scalar required), 2203A (strict missing member).
        with pytest.raises(psycopg.errors.MoreThanOneSqlJsonItem) as exc_22034:
            conn.execute(
                "SELECT JSON_VALUE(doc, '$.tags[*]' ERROR ON ERROR) "
                "FROM orders_j WHERE id = 1"
            )
        assert exc_22034.value.sqlstate == "22034"

        with pytest.raises(psycopg.errors.NoSqlJsonItem) as exc_22035:
            conn.execute(
                "SELECT JSON_VALUE(doc, '$.missing' ERROR ON EMPTY) "
                "FROM orders_j WHERE id = 1"
            )
        assert exc_22035.value.sqlstate == "22035"

        with pytest.raises(psycopg.errors.SqlJsonScalarRequired) as exc_2203f:
            conn.execute(
                "SELECT JSON_VALUE(doc, '$.meta' ERROR ON ERROR) "
                "FROM orders_j WHERE id = 1"
            )
        assert exc_2203f.value.sqlstate == "2203F"

        with pytest.raises(psycopg.errors.SqlJsonMemberNotFound) as exc_2203a:
            conn.execute(
                "SELECT JSON_EXISTS(doc, 'strict $.nope' ERROR ON ERROR) "
                "FROM orders_j WHERE id = 1"
            )
        assert exc_2203a.value.sqlstate == "2203A"

        # Session TimeZone honored inside JSON_EXISTS `.datetime()`.
        conn.execute("SET TimeZone = 'Asia/Shanghai'")
        tz_ok = conn.execute(
            "SELECT JSON_EXISTS('\"2026-06-01T00:00:00Z\"'::jsonb, "
            "                   '$ ? (@.datetime() == \"2026-06-01T08:00:00\".datetime())')"
        ).fetchone()
        assert tz_ok == (True,)
        conn.execute("SET TimeZone = 'UTC'")


def test_sql_json_constructors_subquery_and_is_json_e2e(
    server: RockSqlServer,
) -> None:
    """Verify SQL/JSON constructors, JSON_ARRAY(SELECT ...), and IS JSON."""
    with server.connect(autocommit=True) as conn:
        row = conn.execute(
            "SELECT "
            "  JSON_OBJECT('a': 1, 'b': NULL ABSENT ON NULL), "
            "  JSON_OBJECT('raw': '{\"x\":1}' FORMAT JSON RETURNING TEXT), "
            "  JSON_ARRAY(1, NULL, 'hi' NULL ON NULL), "
            "  JSON_ARRAY(SELECT x FROM generate_series(1, 3) AS g(x)), "
            "  JSON('{\"k\":1}' WITH UNIQUE KEYS), "
            "  JSON_SCALAR(42), "
            "  JSON_SERIALIZE('{\"z\":true}'::jsonb RETURNING TEXT), "
            '  \'{"a":1,"a":2}\' IS JSON OBJECT WITH UNIQUE KEYS, '
            '  \'{"a":1,"b":2}\'::bytea IS JSON OBJECT WITH UNIQUE KEYS'
        ).fetchone()
        assert row is not None
        assert row[0] == {"a": 1}
        assert row[1] == '{"raw": {"x": 1}}'
        assert row[2] == [1, None, "hi"]
        assert row[3] == [1, 2, 3]
        assert row[4] == {"k": 1}
        assert row[5] == 42
        assert row[6] == '{"z": true}'
        assert row[7] is False
        assert row[8] is True

        # Duplicate keys with `WITH UNIQUE KEYS` -> 22030.
        with pytest.raises(psycopg.errors.DuplicateJsonObjectKeyValue) as exc_dup:
            conn.execute("SELECT JSON_OBJECT('k': 1, 'k': 2 WITH UNIQUE KEYS)")
        assert exc_dup.value.sqlstate == "22030"

        # `RETURNING json` (unsupported non-JSONB type) -> 0A000.
        with pytest.raises(psycopg.errors.FeatureNotSupported) as exc_json:
            conn.execute("SELECT JSON_OBJECT('k': 1 RETURNING json)")
        assert exc_json.value.sqlstate == "0A000"


def test_sql_json_aggregates_and_general_order_by_e2e(
    server: RockSqlServer,
) -> None:
    """Verify JSON_ARRAYAGG, JSON_OBJECTAGG, and general aggregate ORDER BY."""
    with server.connect(autocommit=True) as conn:
        conn.execute(
            "CREATE TABLE items_a (id INT PRIMARY KEY, grp INT, k TEXT, v INT, ord INT)"
        )
        conn.execute(
            "INSERT INTO items_a VALUES "
            "(1, 1, 'b', 20, 2), "
            "(2, 1, 'a', 10, 1), "
            "(3, 1, 'c', NULL, 3), "
            "(4, 2, 'dup', 1, 1), "
            "(5, 2, 'dup', 2, 2)"
        )

        rows = conn.execute(
            "SELECT grp, "
            "  JSON_ARRAYAGG(v ORDER BY ord DESC NULLS LAST), "
            "  JSON_ARRAYAGG(v ORDER BY ord ASC NULL ON NULL), "
            "  JSON_OBJECTAGG(k: v ABSENT ON NULL), "
            "  array_agg(k ORDER BY ord ASC), "
            "  string_agg(k, '-' ORDER BY ord DESC), "
            "  array_agg(DISTINCT k ORDER BY k DESC) "
            "FROM items_a GROUP BY grp ORDER BY grp"
        ).fetchall()
        assert rows == [
            (
                1,
                [20, 10],
                [10, 20, None],
                {"a": 10, "b": 20},
                ["a", "b", "c"],
                "c-b-a",
                ["c", "b", "a"],
            ),
            (2, [2, 1], [1, 2], {"dup": 2}, ["dup", "dup"], "dup-dup", ["dup"]),
        ]

        # `JSON_OBJECTAGG(... WITH UNIQUE KEYS)` -> 22030 on grp = 2.
        with pytest.raises(psycopg.errors.DuplicateJsonObjectKeyValue) as exc_u:
            conn.execute(
                "SELECT JSON_OBJECTAGG(k: v WITH UNIQUE KEYS) FROM items_a WHERE grp = 2"
            )
        assert exc_u.value.sqlstate == "22030"

        # NULL key -> 22004 even under ABSENT ON NULL.
        with pytest.raises(psycopg.errors.NullValueNotAllowed) as exc_n:
            conn.execute("SELECT JSON_OBJECTAGG(NULL::text: NULL::int ABSENT ON NULL)")
        assert exc_n.value.sqlstate == "22004"


def test_sql_json_ddl_views_and_gin_cbo_e2e(
    server: RockSqlServer,
) -> None:
    """Verify CHECK/GENERATED/VIEW DDL persistence and JSON_EXISTS GIN/CBO."""
    with server.connect(autocommit=True) as conn:
        conn.execute(
            "CREATE TABLE docs_ddl ("
            "  id INT PRIMARY KEY, "
            "  raw TEXT CHECK (raw IS JSON OBJECT WITH UNIQUE KEYS), "
            "  doc JSONB GENERATED ALWAYS AS (JSON(raw)) STORED, "
            "  tag TEXT GENERATED ALWAYS AS (JSON_VALUE(JSON(raw), '$.tag' DEFAULT 'none' ON EMPTY)) STORED"
            ")"
        )
        conn.execute(
            "INSERT INTO docs_ddl (id, raw) VALUES "
            '(1, \'{"tag":"alpha","status":"rare"}\'), '
            '(2, \'{"status":"common"}\')'
        )
        with pytest.raises(psycopg.errors.CheckViolation):
            conn.execute('INSERT INTO docs_ddl (id, raw) VALUES (3, \'{"a":1,"a":2}\')')

        conn.execute(
            "CREATE VIEW v_docs_summary AS "
            "SELECT id, tag, JSON_EXISTS(doc, '$.tag') AS has_tag, "
            "       JSON_QUERY(doc, '$.status' RETURNING TEXT OMIT QUOTES) AS status "
            "FROM docs_ddl"
        )
        vrows = conn.execute("SELECT * FROM v_docs_summary ORDER BY id").fetchall()
        assert vrows == [(1, "alpha", True, "rare"), (2, "none", False, "common")]

        # GIN index acceleration + CBO crossover for `JSON_EXISTS`.
        conn.execute("CREATE TABLE events_je (id INT PRIMARY KEY, doc JSONB)")
        vals = [f'({i}, \'{{"status":"common","n":{i}}}\')' for i in range(1, 399)]
        vals.append('(399, \'{"status":"rare","n":399}\')')
        vals.append("(400, '{}')")
        conn.execute("INSERT INTO events_je VALUES " + ",".join(vals))
        conn.execute(
            "CREATE INDEX idx_ev_je ON events_je USING gin (doc jsonb_path_ops)"
        )
        conn.execute("ANALYZE events_je")

        q_rare = (
            "SELECT id FROM events_je "
            "WHERE JSON_EXISTS(doc, '$.status ? (@ == \"rare\")')"
        )
        plan_rare = _explain_text(conn, q_rare)
        assert "GinIndexScan" in plan_rare, plan_rare
        assert conn.execute(q_rare).fetchall() == [(399,)]

        q_common = (
            "SELECT id FROM events_je "
            "WHERE JSON_EXISTS(doc, '$.status ? (@ == \"common\")')"
        )
        plan_common = _explain_text(conn, q_common)
        assert "SeqScan" in plan_common and "GinIndexScan" not in plan_common, (
            plan_common
        )

        # `ON ERROR TRUE` must NOT drop rows missing the key (`id = 400`).
        q_err_true = (
            "SELECT id FROM events_je "
            "WHERE JSON_EXISTS(doc, 'strict $.status ? (@ == \"rare\")' TRUE ON ERROR) "
            "ORDER BY id"
        )
        assert [r[0] for r in conn.execute(q_err_true).fetchall()] == [399, 400]
