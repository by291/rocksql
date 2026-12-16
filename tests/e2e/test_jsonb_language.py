# =============================================================================
# tests/e2e/test_jsonb_language.py — Live Wire E2E Tests for JSONB Language
# =============================================================================
#
# Exercises Stage 1 JSONB language capabilities over live TCP PostgreSQL v3
# wire connections (`psycopg3` Simple & Extended Query with `prepare=True`):
#   1. Zero-DOM mutating functions (`jsonb_set_lax`, `jsonb_insert`,
#      `jsonb_object`, `jsonb_concat`, `jsonb_delete`, `jsonb_delete_path`,
#      `jsonb - text[]`).
#   2. Chained JSONB subscript reads and batched multi-path `UPDATE` /
#      `ON CONFLICT DO UPDATE` with parameterized `$1` bindings.
#   3. `LATERAL` JSONB expansion (`jsonb_array_elements(_text)`,
#      `jsonb_each(_text)`, `jsonb_object_keys`, `jsonb_to_record(set)`,
#      `jsonb_populate_record(set)`) with `WITH ORDINALITY` and `coldeflist`.
#   4. Spillable `jsonb_agg` / `jsonb_object_agg` and `IS [NOT] JSON`.
# =============================================================================

from __future__ import annotations

from psycopg.types.json import Jsonb

from conftest import RockSqlServer


def test_jsonb_subscripting_batched_update_and_upsert_wire(
    server: RockSqlServer,
) -> None:
    """Verify chained JSONB subscript read and batched DML updates over wire."""
    with server.connect(autocommit=True) as conn:
        conn.execute("CREATE TABLE doc_profiles (id INT PRIMARY KEY, doc JSONB)")
        conn.execute(
            "INSERT INTO doc_profiles VALUES (%t, %t), (%t, NULL)",
            (1, Jsonb({"user": {"name": "alice", "views": 10}}), 2),
            prepare=True,
        )

        # Multi-path batched parameterized UPDATE + RETURNING.
        row = conn.execute(
            "UPDATE doc_profiles "
            "SET doc['user']['name'] = %t, "
            "    doc['meta'] = %t, "
            "    doc['meta']['verified'] = 'true'::jsonb, "
            "    doc['cleared'] = NULL "
            "WHERE id = %t "
            "RETURNING doc['user']['name'], doc['meta']['verified'], doc['cleared']",
            (Jsonb("bob"), Jsonb({"tier": "pro"}), 1),
            prepare=True,
        ).fetchone()
        assert row == ("bob", True, None)

        # Auto-vivify SQL NULL base into object + null-padded array.
        conn.execute(
            "UPDATE doc_profiles SET doc['scores'][2] = '42'::jsonb WHERE id = 2"
        )
        row2 = conn.execute(
            "SELECT doc FROM doc_profiles WHERE id = 2"
        ).fetchone()
        assert row2 == ({"scores": [None, None, 42]},)

        # ON CONFLICT DO UPDATE subscript assignment referencing EXCLUDED.
        conn.execute(
            "INSERT INTO doc_profiles VALUES (1, '{\"delta\": 7}'::jsonb) "
            "ON CONFLICT (id) DO UPDATE "
            "SET doc['last_delta'] = EXCLUDED.doc['delta']"
        )
        row3 = conn.execute(
            "SELECT doc['user']['name'], doc['last_delta'] "
            "FROM doc_profiles WHERE id = 1"
        ).fetchone()
        assert row3 == ("bob", 7)


def test_jsonb_tvfs_ordinality_aggregates_and_is_json_wire(
    server: RockSqlServer,
) -> None:
    """Verify JSONB TVFs, WITH ORDINALITY, coldeflist, aggregates, and IS JSON."""
    with server.connect(autocommit=True) as conn:
        conn.execute("CREATE TABLE orders_doc (id INT PRIMARY KEY, payload JSONB)")
        conn.execute(
            "INSERT INTO orders_doc VALUES "
            "(1, '{\"items\": [{\"sku\": \"A\", \"qty\": 2}, {\"sku\": \"B\", \"qty\": 5}]}'), "
            "(2, '{\"items\": [{\"sku\": \"C\", \"qty\": 1}]}')"
        )

        # LATERAL jsonb_to_recordset + WITH ORDINALITY.
        rows = conn.execute(
            "SELECT o.id, item.sku, item.qty, item.ordinality "
            "FROM orders_doc o, "
            "     LATERAL jsonb_to_recordset(o.payload -> 'items') "
            "       WITH ORDINALITY AS item(sku TEXT, qty INT) "
            "ORDER BY o.id, item.ordinality"
        ).fetchall()
        assert rows == [
            (1, "A", 2, 1),
            (1, "B", 5, 2),
            (2, "C", 1, 1),
        ]

        # jsonb_each_text + jsonb_agg + jsonb_object_agg.
        agg_row = conn.execute(
            "SELECT jsonb_agg(k), jsonb_object_agg(k, v) "
            "FROM jsonb_each_text('{\"b\": \"2\", \"a\": \"1\"}'::jsonb) AS t(k, v)"
        ).fetchone()
        assert agg_row is not None
        assert sorted(agg_row[0]) == ["a", "b"]
        assert agg_row[1] == {"a": "1", "b": "2"}

        # IS [NOT] JSON + WITH UNIQUE KEYS.
        is_json_row = conn.execute(
            "SELECT "
            "  '{\"a\":1,\"a\":2}' IS JSON WITHOUT UNIQUE KEYS, "
            "  '{\"a\":1,\"a\":2}' IS JSON WITH UNIQUE KEYS, "
            "  '{broken' IS NOT JSON, "
            "  (NULL::text) IS JSON"
        ).fetchone()
        assert is_json_row == (True, False, True, None)
