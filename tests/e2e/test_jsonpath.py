# =============================================================================
# tests/e2e/test_jsonpath.py — Live Wire E2E Tests for SQL/JSON Path (Stage 3)
# =============================================================================
#
# Exercises Stage 3 PostgreSQL-compatible SQL/JSON Path capabilities over live
# TCP PostgreSQL v3 wire connections (`psycopg3` Simple & Extended Query):
#   1. First-class non-orderable `JSONPATH` type (PG OID 4072 / `_jsonpath`
#      4073), `pg_type` / `format_type`, canonical text output, DDL/DML/ANALYZE,
#      and non-orderable / non-hashable SQLSTATE rejections (`42883` / `42704`).
#   2. `@?` and `@@` operators, prepared Extended Query `$1` parameter
#      inference (OID 4072), 3VL NULL on UNKNOWN, `silent = true`, and
#      non-literal `TEXT` column rejection (`42883`).
#   3. All 10 `jsonb_path_*` and `jsonb_path_*_tz` functions (`exists`,
#      `match`, `query_array`, `query_first`, and `LATERAL` + `WITH ORDINALITY`
#      `jsonb_path_query[_tz]`), `vars` + `silent`, PG 16/17 item methods,
#      RE2 `like_regex` flags, and `SET TimeZone` `_tz` vs non-`_tz` guards.
#   4. Native GIN pushdown (`jsonb_ops` & `jsonb_path_ops`), `lax` array
#      auto-unwrap parity, `silent = false` `2203A` error parity, prepared `$1`
#      `vars`/`path` pushdown, and CBO rare->`GinIndexScan` vs common->`SeqScan`
#      crossover.
# =============================================================================

from __future__ import annotations

import psycopg
import pytest

from conftest import RockSqlServer


def _explain_text(conn: psycopg.Connection, sql: str) -> str:
    rows = conn.execute(f"EXPLAIN {sql}").fetchall()
    return "\n".join(str(r[0]) for r in rows)


def test_jsonpath_type_wire_oid_and_non_orderable_guards_e2e(
    server: RockSqlServer,
) -> None:
    """Verify JSONPATH OID 4072/4073 wire protocol, storage, ANALYZE, and guards."""
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT 'lax $.a.b ? (@ > 1)'::jsonpath, "
                "ARRAY['$.x'::jsonpath, 'strict $.y'::jsonpath], "
                "format_type(4072, -1), format_type(4073, -1)"
            )
            assert cur.description is not None
            assert cur.description[0].type_code == 4072
            assert cur.description[1].type_code == 4073
            row = cur.fetchone()
            assert row is not None
            assert row[0] == "$.a.b?(@ > 1)"
            assert row[2] == "jsonpath"
            assert row[3] == "jsonpath[]"

        pg_types = conn.execute(
            "SELECT oid, typname, typarray, typelem FROM pg_type "
            "WHERE oid IN (4072, 4073) ORDER BY oid"
        ).fetchall()
        assert pg_types == [
            (4072, "jsonpath", 4073, 0),
            (4073, "_jsonpath", 0, 4072),
        ]

        conn.execute(
            "CREATE TABLE jp_store (id INT PRIMARY KEY, p JSONPATH, pa JSONPATH[])"
        )
        conn.execute(
            "INSERT INTO jp_store VALUES "
            "(1, '$.items[*].price', ARRAY['$.a'::jsonpath]),"
            "(2, NULL, NULL)"
        )
        conn.execute("ANALYZE jp_store")
        rows = conn.execute("SELECT id, p FROM jp_store ORDER BY id").fetchall()
        assert rows == [(1, "$.items[*].price"), (2, None)]

        # Invalid syntax -> 42601.
        with pytest.raises(psycopg.errors.SyntaxError) as exc_syn:
            conn.execute("SELECT '$.'::jsonpath")
        assert exc_syn.value.sqlstate == "42601"

        # Non-orderable / non-hashable SQL guards -> 42883.
        for bad_sql in (
            "SELECT '$.a'::jsonpath = '$.a'::jsonpath",
            "SELECT '$.a'::jsonpath < '$.b'::jsonpath",
            "SELECT p FROM jp_store ORDER BY p",
            "SELECT p FROM jp_store GROUP BY p",
            "SELECT DISTINCT p FROM jp_store",
            "SELECT min(p) FROM jp_store",
            "SELECT pa FROM jp_store ORDER BY pa",
        ):
            with pytest.raises(psycopg.errors.UndefinedFunction) as exc_op:
                conn.execute(bad_sql)
            assert exc_op.value.sqlstate == "42883", bad_sql

        # PK / B-Tree index on jsonpath -> 42704.
        with pytest.raises(psycopg.errors.UndefinedObject) as exc_pk:
            conn.execute("CREATE TABLE bad_jp_pk (p JSONPATH PRIMARY KEY)")
        assert exc_pk.value.sqlstate == "42704"

        with pytest.raises(psycopg.errors.UndefinedObject) as exc_idx:
            conn.execute("CREATE INDEX idx_bad_jp ON jp_store (p)")
        assert exc_idx.value.sqlstate == "42704"


def test_jsonpath_operators_and_all_ten_functions_e2e(
    server: RockSqlServer,
) -> None:
    """Verify @?, @@, Extended Query params, all 10 jsonb_path_*[_tz] funcs."""
    with server.connect(autocommit=True) as conn:
        conn.execute(
            "CREATE TABLE catalog_docs (id INT PRIMARY KEY, doc JSONB, raw_pat TEXT)"
        )
        conn.execute(
            "INSERT INTO catalog_docs VALUES "
            "(1, '{\"sku\":\"A1\",\"price\":19.5,\"tags\":[\"go\",\"cpp\"],"
            "      \"ts\":\"2026-06-01T00:00:00Z\"}', '$.sku'),"
            "(2, '{\"sku\":\"B2\",\"price\":null,\"tags\":[\"rust\"],"
            "      \"ts\":\"2026-06-01T12:00:00Z\"}', '$.missing'),"
            "(3, '{}', '$.sku')"
        )

        # Non-literal TEXT column rejected on `@?` / `@@` -> 42883.
        with pytest.raises(psycopg.errors.UndefinedFunction) as exc_txt:
            conn.execute("SELECT doc @? raw_pat FROM catalog_docs")
        assert exc_txt.value.sqlstate == "42883"

        # `@?` vs `@@` predicate root & 3VL NULL on UNKNOWN.
        res = conn.execute(
            "SELECT "
            "  '{\"a\":1}'::jsonb @? '$.a == 2', "
            "  '{\"a\":1}'::jsonb @@ '$.a == 2', "
            "  '{\"a\":null}'::jsonb @@ '$.a < 1', "
            "  '{}'::jsonb @? 'strict $.missing', "
            "  '{}'::jsonb @@ 'strict $.missing == 1'"
        ).fetchone()
        assert res == (True, False, None, False, None)

        # Extended Query parameterized `$1` inferred as `jsonpath` (OID 4072).
        rows = conn.execute(
            "SELECT id FROM catalog_docs WHERE doc @? %s ORDER BY id",
            ("$.tags[*] ? (@ == \"cpp\")",),
            prepare=True,
        ).fetchall()
        assert rows == [(1,)]

        # `jsonb_path_exists`, `match`, `query_array`, `query_first`, `query`
        # (LATERAL + WITH ORDINALITY) + RE2 flags + PG 17 methods.
        row = conn.execute(
            "SELECT "
            "  jsonb_path_exists(doc, '$.tags[*] ? (@ like_regex \"^c\" flag \"i\")'), "
            "  jsonb_path_match(doc, '$.price >= $p', '{\"p\":15}'::jsonb), "
            "  jsonb_path_query_array(doc, '$.tags[*]'), "
            "  jsonb_path_query_first(doc, '$.price.decimal(6, 2)') "
            "FROM catalog_docs WHERE id = 1"
        ).fetchone()
        assert row is not None
        assert row[0] is True
        assert row[1] is True
        assert row[2] == ["go", "cpp"]
        assert float(row[3]) == pytest.approx(19.5)

        lat_rows = conn.execute(
            "SELECT d.id, q.ord, q.val "
            "FROM catalog_docs d, "
            "     LATERAL jsonb_path_query(d.doc, '$.tags[*]') WITH ORDINALITY AS q(val, ord) "
            "ORDER BY d.id, q.ord"
        ).fetchall()
        assert lat_rows == [
            (1, 1, "go"),
            (1, 2, "cpp"),
            (2, 1, "rust"),
        ]

        # `strict` + `silent = false` -> 2203A; `silent = true` -> False.
        with pytest.raises(psycopg.errors.SqlJsonMemberNotFound) as exc_strict:
            conn.execute(
                "SELECT jsonb_path_exists('{}'::jsonb, 'strict $.x', '{}'::jsonb, false)"
            )
        assert exc_strict.value.sqlstate == "2203A"
        assert (
            conn.execute(
                "SELECT jsonb_path_exists('{}'::jsonb, 'strict $.x', '{}'::jsonb, true)"
            ).fetchone()
            == (False,)
        )

        # Timezone-aware `_tz` vs non-`_tz` immutability guard (`22023` & `42P17`).
        with pytest.raises(psycopg.errors.InvalidParameterValue) as exc_tz:
            conn.execute(
                "SELECT jsonb_path_exists("
                "  '\"2026-06-01T00:00:00Z\"'::jsonb, "
                "  '$ ? (@.datetime() == \"2026-06-01T08:00:00\".datetime())')"
            )
        assert exc_tz.value.sqlstate == "22023"

        conn.execute("SET TimeZone = 'Asia/Shanghai'")
        tz_row = conn.execute(
            "SELECT "
            "  jsonb_path_exists_tz("
            "    '\"2026-06-01T00:00:00Z\"'::jsonb, "
            "    '$ ? (@.datetime() == \"2026-06-01T08:00:00\".datetime())'), "
            "  jsonb_path_match_tz("
            "    '\"2026-06-01T00:00:00Z\"'::jsonb, "
            "    '$.datetime() == \"2026-06-01T08:00:00\".datetime()'), "
            "  jsonb_path_query_array_tz("
            "    '\"2026-06-01T00:00:00Z\"'::jsonb, "
            "    '$ ? (@.datetime() == \"2026-06-01T08:00:00\".datetime())'), "
            "  jsonb_path_query_first_tz("
            "    '\"2026-06-01T00:00:00Z\"'::jsonb, "
            "    '$ ? (@.datetime() == \"2026-06-01T08:00:00\".datetime())')"
        ).fetchone()
        assert tz_row == (
            True,
            True,
            ["2026-06-01T00:00:00Z"],
            "2026-06-01T00:00:00Z",
        )
        tz_q = conn.execute(
            "SELECT * FROM jsonb_path_query_tz("
            "  '\"2026-06-01T00:00:00Z\"'::jsonb, "
            "  '$ ? (@.datetime() == \"2026-06-01T08:00:00\".datetime())')"
        ).fetchall()
        assert tz_q == [("2026-06-01T00:00:00Z",)]

        with pytest.raises(psycopg.errors.InvalidObjectDefinition) as exc_imm:
            conn.execute(
                "CREATE INDEX idx_bad_tz ON catalog_docs (id) "
                "WHERE jsonb_path_exists_tz(doc, '$.sku')"
            )
        assert exc_imm.value.sqlstate == "42P17"


def test_jsonpath_gin_pushdown_and_cbo_crossover_e2e(
    server: RockSqlServer,
) -> None:
    """Verify native GIN pushdown (both opclasses), silent parity, and CBO."""
    with server.connect(autocommit=True) as conn:
        conn.execute("CREATE TABLE jp_events (id INT PRIMARY KEY, doc JSONB)")
        # 400 rows: 396 common + 2 scalar rare + 2 array-unwrapped rare.
        values = []
        for i in range(1, 397):
            values.append(f"({i}, '{{\"status\":\"common\",\"n\":{i}}}')")
        values.append("(397, '{\"status\":\"rare\",\"code\":\"X\"}')")
        values.append("(398, '{\"status\":[\"rare\",\"alt\"]}')")
        values.append("(399, '{}')")
        values.append("(400, NULL)")
        conn.execute("INSERT INTO jp_events VALUES " + ",".join(values))

        for opclass in ("jsonb_ops", "jsonb_path_ops"):
            conn.execute("DROP INDEX IF EXISTS idx_jp_ev")
            conn.execute(
                f"CREATE INDEX idx_jp_ev ON jp_events USING gin (doc {opclass})"
            )
            conn.execute("ANALYZE jp_events")

            # Rare -> GinIndexScan, matching BOTH scalar (397) and lax-unwrapped
            # array (398).
            q_rare = "SELECT id FROM jp_events WHERE doc @@ '$.status == \"rare\"'"
            plan_rare = _explain_text(conn, q_rare)
            assert "GinIndexScan" in plan_rare, f"{opclass}: {plan_rare}"
            assert [r[0] for r in conn.execute(q_rare + " ORDER BY id").fetchall()] == [
                397,
                398,
            ]

            # Common (99%) -> SeqScan via CBO structural stats.
            q_common = (
                "SELECT id FROM jp_events WHERE doc @@ '$.status == \"common\"'"
            )
            plan_common = _explain_text(conn, q_common)
            assert "SeqScan" in plan_common and "GinIndexScan" not in plan_common, (
                f"{opclass}: {plan_common}"
            )

            # `strict` + `silent = false` MUST NOT prune missing rows -> 2203A.
            with pytest.raises(psycopg.errors.SqlJsonMemberNotFound) as exc_s:
                conn.execute(
                    "SELECT id FROM jp_events "
                    "WHERE jsonb_path_exists(doc, 'strict $.status ? (@ == \"rare\")', "
                    "                        '{}'::jsonb, false)"
                )
            assert exc_s.value.sqlstate == "2203A"

            # Prepared `$1` vars pushdown on both `jsonb_ops` and `jsonb_path_ops`.
            p_rows = conn.execute(
                "SELECT id FROM jp_events "
                "WHERE jsonb_path_exists(doc, '$.status ? (@ == $v)', %s::jsonb) "
                "ORDER BY id",
                ('{"v":"rare"}',),
                prepare=True,
            ).fetchall()
            assert [r[0] for r in p_rows] == [397, 398]
