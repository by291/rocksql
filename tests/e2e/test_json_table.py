# =============================================================================
# tests/e2e/test_json_table.py — Live Wire E2E Tests for JSON_TABLE (Stage 4B)
# =============================================================================
#
# Exercises PostgreSQL 17/18 Standard SQL/JSON `JSON_TABLE` over live TCP
# PostgreSQL v3 wire connections (`psycopg3` Simple & Extended Query):
#   1. All 5 column kinds (`FOR ORDINALITY`, `REGULAR`, `FORMATTED`, `EXISTS`,
#      recursive `NESTED [PATH]`), sibling `UNION` + parent `LEFT OUTER`
#      semantics, and ordinality reset / NULL padding.
#   2. Top-level vs column-level `ON ERROR` isolation, SQL `NULL` context,
#      lazy `DEFAULT (1 / 0)`, sound column pruning, and session `TimeZone`.
#   3. Implicit/explicit `LATERAL`, `LEFT`/`RIGHT`/`FULL` joins (`42P01`),
#      Extended Query prepared `$1`/`$2` parameters, `UPDATE ... FROM`,
#      `CREATE VIEW`, and `EXPLAIN` (`JsonTableScan`).
# =============================================================================

from __future__ import annotations

import psycopg
import pytest

from conftest import RockSqlServer


def _explain_text(conn: psycopg.Connection, sql: str) -> str:
    rows = conn.execute(f"EXPLAIN {sql}").fetchall()
    return "\n".join(str(r[0]) for r in rows)


def test_json_table_columns_nested_union_and_ordinality_e2e(
    server: RockSqlServer,
) -> None:
    """Verify all 5 column kinds, sibling NESTED UNION, LEFT OUTER, ordinality."""
    with server.connect(autocommit=True) as conn:
        # 1. All 4 leaf column kinds + PASSING + default path + alias renames.
        rows = conn.execute(
            "SELECT c1, c2, c3, c4, c5, c6 "
            "FROM JSON_TABLE("
            "  '[{\"id\":1,\"tag\":\"hi\",\"arr\":[1,2]},{\"id\":2,\"tag\":\"lo\"}]'::jsonb, "
            "  '$[*]' PASSING 1 AS min_id "
            "  COLUMNS ("
            "    rn FOR ORDINALITY, "
            "    id INT, "
            "    tag_s TEXT FORMAT JSON PATH '$.tag' WITHOUT WRAPPER OMIT QUOTES, "
            "    arr_j JSONB FORMAT JSON PATH '$.arr[*]' "
            "      WITH UNCONDITIONAL WRAPPER EMPTY ARRAY ON EMPTY, "
            "    has_arr BOOLEAN EXISTS PATH '$.arr', "
            "    is_gt INT EXISTS PATH '$ ? (@.id > $min_id)'"
            "  )"
            ") AS jt(c1, c2, c3, c4, c5, c6)"
        ).fetchall()
        assert rows == [
            (1, 1, "hi", [1, 2], True, 0),
            (2, 2, "lo", [], False, 1),
        ]

        # 2. Sibling NESTED UNION (2+3=5, 2+0=2, 0+0=1) + ordinality reset/NULL.
        nested_rows = conn.execute(
            "SELECT o_rn, oid, a_rn, sku, b_rn, note "
            "FROM JSON_TABLE("
            "  '["
            "    {\"oid\":1,\"items\":[\"s1\",\"s2\"],\"notes\":[\"n1\",\"n2\",\"n3\"]},"
            "    {\"oid\":2,\"items\":[\"s3\",\"s4\"],\"notes\":[]},"
            "    {\"oid\":3,\"items\":[],\"notes\":[]}"
            "  ]'::jsonb, "
            "  '$[*]' COLUMNS ("
            "    o_rn FOR ORDINALITY, "
            "    oid INT, "
            "    NESTED PATH '$.items[*]' COLUMNS (a_rn FOR ORDINALITY, sku TEXT PATH '$'), "
            "    NESTED PATH '$.notes[*]' COLUMNS (b_rn FOR ORDINALITY, note TEXT PATH '$')"
            "  )"
            ")"
        ).fetchall()
        assert nested_rows == [
            (1, 1, 1, "s1", None, None),
            (1, 1, 2, "s2", None, None),
            (1, 1, None, None, 1, "n1"),
            (1, 1, None, None, 2, "n2"),
            (1, 1, None, None, 3, "n3"),
            (2, 2, 1, "s3", None, None),
            (2, 2, 2, "s4", None, None),
            (3, 3, None, None, None, None),
        ]


def test_json_table_error_isolation_lazy_defaults_pruning_and_timezone_e2e(
    server: RockSqlServer,
) -> None:
    """Verify ON ERROR isolation, lazy DEFAULT, sound pruning, and TimeZone."""
    with server.connect(autocommit=True) as conn:
        # SQL NULL context -> 0 rows even with ERROR ON ERROR.
        assert (
            conn.execute(
                "SELECT * FROM JSON_TABLE(NULL::jsonb, '$' COLUMNS (a INT) ERROR ON ERROR)"
            ).fetchall()
            == []
        )

        # Invalid FORMAT JSON context: default EMPTY -> 0 rows; ERROR -> 22032.
        assert (
            conn.execute(
                "SELECT * FROM JSON_TABLE('{bad' FORMAT JSON, '$' COLUMNS (a INT))"
            ).fetchall()
            == []
        )
        with pytest.raises(psycopg.errors.InvalidJsonText) as exc_22032:
            conn.execute(
                "SELECT * FROM JSON_TABLE('{bad' FORMAT JSON, '$' COLUMNS (a INT) ERROR ON ERROR)"
            )
        assert exc_22032.value.sqlstate == "22032"

        # Top-level EMPTY ON ERROR must NOT swallow column-level ERROR ON ERROR.
        with pytest.raises(psycopg.errors.InvalidTextRepresentation):
            conn.execute(
                "SELECT * FROM JSON_TABLE('{\"a\":\"bad\"}'::jsonb, '$' "
                "COLUMNS (a INT ERROR ON ERROR) EMPTY ON ERROR)"
            )

        # Lazy DEFAULT (1 / 0) ON EMPTY: skipped on hit, raises 22012 on empty.
        assert conn.execute(
            "SELECT a FROM JSON_TABLE('{\"a\":7}'::jsonb, '$' "
            "COLUMNS (a INT DEFAULT (1 / 0) ON EMPTY))"
        ).fetchall() == [(7,)]
        with pytest.raises(psycopg.errors.DivisionByZero):
            conn.execute(
                "SELECT a FROM JSON_TABLE('{}'::jsonb, '$' "
                "COLUMNS (a INT DEFAULT (1 / 0) ON EMPTY))"
            )

        # Sound column pruning: unreferenced faulting column still raises.
        with pytest.raises(psycopg.errors.DivisionByZero):
            conn.execute(
                "SELECT a FROM JSON_TABLE('{\"a\":1}'::jsonb, '$' "
                "COLUMNS (a INT, b INT DEFAULT (1 / 0) ON EMPTY))"
            )

        # Session TimeZone honored for TIMESTAMPTZ columns.
        conn.execute("SET TimeZone = 'Asia/Tokyo'")
        ts_row = conn.execute(
            "SELECT to_char(ts, 'YYYY-MM-DD HH24:MI:SS') "
            "FROM JSON_TABLE('{\"t\":\"2026-01-01T00:00:00Z\"}'::jsonb, '$' "
            "COLUMNS (ts TIMESTAMPTZ PATH '$.t'))"
        ).fetchone()
        assert ts_row == ("2026-01-01 09:00:00",)
        conn.execute("RESET TimeZone")


def test_json_table_lateral_params_dml_views_and_explain_e2e(
    server: RockSqlServer,
) -> None:
    """Verify LATERAL, Extended Query params, UPDATE FROM, VIEW, and EXPLAIN."""
    with server.connect(autocommit=True) as conn:
        conn.execute("CREATE TABLE jt_orders (id INT PRIMARY KEY, doc JSONB, fb INT)")
        conn.execute(
            "INSERT INTO jt_orders VALUES "
            "(1, '{\"items\":[{\"v\":10},{\"v\":20}]}', 99), "
            "(2, '{\"items\":[]}', 88), "
            "(3, NULL, 77), "
            "(4, '{\"items\":[{}]}', 66)"
        )

        # Implicit LATERAL + LEFT JOIN LATERAL + forbidden RIGHT/FULL (42P01).
        rows = conn.execute(
            "SELECT o.id, jt.v FROM jt_orders o "
            "LEFT JOIN JSON_TABLE(o.doc, '$.items[*]' COLUMNS ("
            "  v INT PATH '$.v' DEFAULT o.fb ON EMPTY"
            ")) AS jt ON TRUE ORDER BY o.id, jt.v NULLS FIRST"
        ).fetchall()
        assert rows == [(1, 10), (1, 20), (2, None), (3, None), (4, 66)]

        with pytest.raises(psycopg.errors.UndefinedTable) as exc_42p01:
            conn.execute(
                "SELECT * FROM jt_orders o RIGHT JOIN "
                "JSON_TABLE(o.doc, '$' COLUMNS (v INT)) AS jt ON TRUE"
            )
        assert exc_42p01.value.sqlstate == "42P01"

        # Extended Query prepared `$1` JSONB + `$2` INT4 PASSING parameter.
        prep_rows = conn.execute(
            "SELECT x FROM JSON_TABLE(%t::jsonb, '$[*] ? (@ > $min)' PASSING %t::int AS min "
            "COLUMNS (x INT PATH '$')) AS jt ORDER BY x",
            ("[1, 5, 10, 20]", 6),
            prepare=True,
        ).fetchall()
        assert prep_rows == [(10,), (20,)]

        # UPDATE ... FROM JSON_TABLE.
        conn.execute("CREATE TABLE jt_prices (id INT PRIMARY KEY, price INT)")
        conn.execute("INSERT INTO jt_prices VALUES (1, 10), (2, 20)")
        conn.execute(
            "UPDATE jt_prices SET price = jt.p "
            "FROM JSON_TABLE('[{\"id\":1,\"p\":111},{\"id\":2,\"p\":222}]'::jsonb, "
            "'$[*]' COLUMNS (id INT, p INT)) AS jt WHERE jt_prices.id = jt.id"
        )
        assert conn.execute(
            "SELECT id, price FROM jt_prices ORDER BY id"
        ).fetchall() == [(1, 111), (2, 222)]

        # CREATE VIEW + EXPLAIN renders JsonTableScan.
        conn.execute(
            "CREATE VIEW jt_order_items AS "
            "SELECT o.id, jt.rn, jt.v FROM jt_orders o, "
            "JSON_TABLE(o.doc, '$.items[*]' COLUMNS ("
            "  rn FOR ORDINALITY, v INT PATH '$.v' DEFAULT o.fb ON EMPTY"
            ")) AS jt"
        )
        assert conn.execute(
            "SELECT id, rn, v FROM jt_order_items ORDER BY id, rn"
        ).fetchall() == [(1, 1, 10), (1, 2, 20), (4, 1, 66)]

        plan = _explain_text(
            conn,
            "SELECT o.id, jt.v FROM jt_orders o, "
            "JSON_TABLE(o.doc, '$.items[*]' COLUMNS (v INT PATH '$.v')) AS jt",
        )
        assert "DependentJoin" in plan
        assert "JsonTableScan on jt" in plan
