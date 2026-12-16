# =============================================================================
# tests/e2e/test_document_indexing.py — Live Wire E2E Tests for Document Indexing
# =============================================================================
#
# Exercises Stage 2 Part 2A & Part 2B document indexing capabilities over live
# TCP PostgreSQL v3 wire connections (`psycopg3` Simple & Extended Query):
#   1. `GENERATED ALWAYS AS (expr) STORED` columns across `CREATE TABLE`,
#      `INSERT`, `UPDATE` (including JSONB subscript mutations), `COPY FROM`,
#      `ALTER TABLE ADD / RENAME / DROP EXPRESSION`, `428C9` rejections, and
#      `pg_attribute` / `pg_attrdef` catalog introspection.
#   2. Expression and Partial (`WHERE`) B-Tree indexes across `CREATE INDEX`,
#      `ON CONFLICT (...) WHERE ...`, `ANALYZE` expression/partial CBO stats,
#      `EXPLAIN` plan verification (expression `IndexScan`, `doc['k']`
#      canonical match, compact partial index selection, skewed MCV `SeqScan`
#      fallback, localized expression `ORDER BY` sort elision), and
#      `pg_index` / `pg_get_indexdef` catalog introspection.
#   3. Inline Transactional `USING gin` inverted indexes (`jsonb_ops` and
#      `jsonb_path_ops`), expression/partial GIN, streaming Zig-Zag execution,
#      `ANALYZE` JSONB structural CBO, prepared `$1` generic plan fallback
#      (`'{}'` -> `FULL_SCAN_REQUIRED`, `NULL` -> `EMPTY_MATCH`), transactional
#      RYOW/savepoint visibility, and `pg_am`/`pg_get_indexdef` introspection.
# =============================================================================

from __future__ import annotations

import psycopg
import pytest

from conftest import RockSqlServer


def _explain_text(conn: psycopg.Connection, sql: str) -> str:
    rows = conn.execute(f"EXPLAIN {sql}").fetchall()
    return "\n".join(str(r[0]) for r in rows)


def test_generated_stored_columns_e2e(server: RockSqlServer) -> None:
    """Verify GENERATED ALWAYS AS STORED across DML, COPY, ALTER, and pg_catalog."""
    with server.connect(autocommit=True) as conn:
        conn.execute(
            "CREATE TABLE gen_docs ("
            "  id INT PRIMARY KEY,"
            "  doc JSONB NOT NULL,"
            "  email TEXT GENERATED ALWAYS AS (lower(doc->>'email')) STORED,"
            "  age_plus INT GENERATED ALWAYS AS (CAST(doc->>'age' AS INT) + 1) STORED"
            ")"
        )

        # INSERT omitting generated columns + explicit DEFAULT.
        conn.execute(
            "INSERT INTO gen_docs (id, doc) VALUES "
            "(1, '{\"email\": \"Alice@Example.COM\", \"age\": 29}'::jsonb)"
        )
        conn.execute(
            "INSERT INTO gen_docs VALUES "
            "(2, '{\"email\": \"Bob@Example.COM\", \"age\": 41}'::jsonb, DEFAULT, DEFAULT)"
        )
        rows = conn.execute(
            "SELECT id, email, age_plus FROM gen_docs ORDER BY id"
        ).fetchall()
        assert rows == [
            (1, "alice@example.com", 30),
            (2, "bob@example.com", 42),
        ]

        # Explicit non-DEFAULT write to GENERATED ALWAYS column -> SQLSTATE 428C9.
        with pytest.raises(psycopg.errors.GeneratedAlways) as exc_ins:
            conn.execute(
                "INSERT INTO gen_docs (id, doc, email) VALUES "
                "(3, '{\"email\":\"x@y.com\",\"age\":10}'::jsonb, 'forced@y.com')"
            )
        assert exc_ins.value.sqlstate == "428C9"

        with pytest.raises(psycopg.errors.GeneratedAlways) as exc_upd:
            conn.execute("UPDATE gen_docs SET email = 'hacked@y.com' WHERE id = 1")
        assert exc_upd.value.sqlstate == "428C9"

        # UPDATE base JSONB via subscript assignment recomputes generated columns.
        row = conn.execute(
            "UPDATE gen_docs SET doc['email'] = '\"Carol@Example.COM\"'::jsonb "
            "WHERE id = 1 RETURNING email, age_plus"
        ).fetchone()
        assert row == ("carol@example.com", 30)

        # COPY FROM STDIN populates generated columns automatically.
        with conn.cursor().copy("COPY gen_docs (id, doc) FROM STDIN WITH (FORMAT csv)") as cp:
            cp.write('3,"{""email"":""Dave@Example.COM"",""age"":19}"\n')
        row3 = conn.execute(
            "SELECT email, age_plus FROM gen_docs WHERE id = 3"
        ).fetchone()
        assert row3 == ("dave@example.com", 20)

        # Inspect pg_attribute (attgenerated = 's') and pg_attrdef.
        meta_rows = conn.execute(
            "SELECT a.attname, a.attgenerated, pg_get_expr(d.adbin, d.adrelid) "
            "FROM pg_attribute a "
            "JOIN pg_class c ON c.oid = a.attrelid "
            "LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum "
            "WHERE c.relname = 'gen_docs' AND a.attnum > 0 "
            "ORDER BY a.attnum"
        ).fetchall()
        by_name = {r[0]: (r[1], r[2]) for r in meta_rows}
        assert by_name["email"][0] == "s"
        assert by_name["email"][1] is not None and "email" in by_name["email"][1]
        assert by_name["age_plus"][0] == "s"
        assert by_name["doc"][0] == ""

        # ALTER TABLE ADD COLUMN GENERATED STORED + RENAME + DROP EXPRESSION.
        conn.execute(
            "ALTER TABLE gen_docs "
            "ADD COLUMN domain TEXT GENERATED ALWAYS AS (split_part(doc->>'email', '@', 2)) STORED"
        )
        doms = conn.execute(
            "SELECT id, domain FROM gen_docs ORDER BY id"
        ).fetchall()
        assert doms == [(1, "Example.COM"), (2, "Example.COM"), (3, "Example.COM")]

        conn.execute("ALTER TABLE gen_docs RENAME COLUMN doc TO payload")
        conn.execute(
            "UPDATE gen_docs SET payload = '{\"email\":\"Eve@New.ORG\",\"age\":50}'::jsonb "
            "WHERE id = 2"
        )
        row2 = conn.execute(
            "SELECT email, age_plus, domain FROM gen_docs WHERE id = 2"
        ).fetchone()
        assert row2 == ("eve@new.org", 51, "New.ORG")

        conn.execute(
            "ALTER TABLE gen_docs ALTER COLUMN domain DROP EXPRESSION IF EXISTS"
        )
        # Now `domain` is a regular column and accepts direct UPDATEs.
        conn.execute("UPDATE gen_docs SET domain = 'custom.io' WHERE id = 1")
        assert conn.execute(
            "SELECT domain FROM gen_docs WHERE id = 1"
        ).fetchone() == ("custom.io",)


def test_expr_and_partial_btree_indexes_e2e(server: RockSqlServer) -> None:
    """Verify expression/partial B-Tree indexes, ON CONFLICT, CBO stats, and pg_index."""
    with server.connect(autocommit=True) as conn:
        conn.execute(
            "CREATE TABLE events ("
            "  id INT PRIMARY KEY,"
            "  active BOOLEAN NOT NULL,"
            "  code TEXT NOT NULL,"
            "  doc JSONB NOT NULL"
            ")"
        )

        # Insert 1,000 rows:
        #   - 100 rows (`10%`, id 1..100) have `active = true` with unique codes.
        #   - 900 rows (`90%`, id 101..1000) have `active = false` (duplicate codes ok).
        #   - 85% overall (and 85% of active: id 16..100) have city = 'common'.
        #   - 15% overall (150 rows: id 1..15 and 101..235) have rare_001..rare_150.
        with conn.transaction():
            rare_seq = 0
            for i in range(1, 1001):
                active = i <= 100
                code = f"ACT_{i}" if active else "ARCHIVED_DUP"
                is_rare = (i <= 15) or (101 <= i <= 235)
                if is_rare:
                    rare_seq += 1
                    city = f"rare_{rare_seq:03d}"
                else:
                    city = "common"
                created_at = f"2026-01-{(i % 28) + 1:02d}T{(i % 24):02d}:{i % 60:02d}:{i:04d}"
                email = f"user{i}@example.com"
                conn.execute(
                    "INSERT INTO events VALUES (%t, %t, %t, %t::jsonb)",
                    (
                        i,
                        active,
                        code,
                        (
                            f'{{"city":"{city}","created_at":"{created_at}",'
                            f'"profile":{{"email":"{email}"}}}}'
                        ),
                    ),
                    prepare=True,
                )

        conn.execute("CREATE INDEX idx_ev_city ON events ((doc->>'city'))")
        conn.execute(
            "CREATE INDEX idx_ev_active_city ON events ((doc->>'city')) "
            "WHERE active = true"
        )
        conn.execute(
            "CREATE INDEX idx_ev_prof_email ON events ((doc->'profile'->'email'))"
        )
        conn.execute(
            "CREATE INDEX idx_ev_created_desc ON events ((doc->>'created_at') DESC)"
        )
        conn.execute(
            "CREATE UNIQUE INDEX idx_ev_active_code ON events (code) "
            "WHERE active = true"
        )
        conn.execute("ANALYZE events")

        # 1. Partial unique enforcement + ON CONFLICT (...) WHERE ... upsert.
        with pytest.raises(psycopg.errors.UniqueViolation):
            conn.execute(
                "INSERT INTO events VALUES "
                "(2001, true, 'ACT_1', '{\"city\":\"rare_999\"}'::jsonb)"
            )
        # Duplicate code with active = false is permitted by the partial unique index.
        conn.execute(
            "INSERT INTO events VALUES "
            "(2002, false, 'ACT_1', '{\"city\":\"inactive_dup\"}'::jsonb)"
        )
        # Upsert targeting the partial unique arbiter.
        up_row = conn.execute(
            "INSERT INTO events VALUES "
            "(2003, true, 'ACT_2', '{\"city\":\"rare_002\",\"updated\":true}'::jsonb) "
            "ON CONFLICT (code) WHERE active = true DO UPDATE "
            "SET doc = EXCLUDED.doc "
            "RETURNING id, doc->>'updated'"
        ).fetchone()
        assert up_row == (2, "true")

        # 2. Expression IndexScan on rare value (`rare_001`) vs SeqScan on skewed MCV (`common`).
        plan_rare = _explain_text(
            conn, "SELECT id FROM events WHERE doc->>'city' = 'rare_001'"
        )
        assert "IndexScan" in plan_rare and "idx_ev_city" in plan_rare, plan_rare
        assert conn.execute(
            "SELECT id FROM events WHERE doc->>'city' = 'rare_001'"
        ).fetchall() == [(1,)]

        plan_common = _explain_text(
            conn, "SELECT id FROM events WHERE doc->>'city' = 'common'"
        )
        assert "SeqScan" in plan_common and "IndexScan" not in plan_common, plan_common

        # 3. Canonical JSONB subscript (`doc['profile']['email']`) matches `doc->'profile'->'email'`.
        plan_sub = _explain_text(
            conn,
            "SELECT id FROM events "
            "WHERE doc['profile']['email'] = '\"user42@example.com\"'::jsonb",
        )
        assert "IndexScan" in plan_sub and "idx_ev_prof_email" in plan_sub, plan_sub
        assert conn.execute(
            "SELECT id FROM events "
            "WHERE doc['profile']['email'] = '\"user42@example.com\"'::jsonb"
        ).fetchall() == [(42,)]

        # 4. Compact partial index beats full index when `active = true` is implied.
        plan_partial = _explain_text(
            conn,
            "SELECT id FROM events "
            "WHERE active = true AND doc->>'city' = 'rare_001'",
        )
        assert (
            "IndexScan" in plan_partial and "idx_ev_active_city" in plan_partial
        ), plan_partial

        # 5. Localized expression ORDER BY sort elision (zero Sort / TopN).
        plan_ord = _explain_text(
            conn,
            "SELECT id, doc->>'created_at' FROM events "
            "ORDER BY doc->>'created_at' DESC LIMIT 5",
        )
        assert "IndexScan" in plan_ord and "idx_ev_created_desc" in plan_ord, plan_ord
        assert "Sort" not in plan_ord and "TopN" not in plan_ord, plan_ord
        top5 = conn.execute(
            "SELECT id, doc->>'created_at' FROM events "
            "ORDER BY doc->>'created_at' DESC LIMIT 5"
        ).fetchall()
        assert len(top5) == 5
        # PostgreSQL `DESC` defaults to `NULLS FIRST`: rows 2 and 2002 lack
        # `created_at`, followed by the 3 largest timestamps in descending order.
        assert [r[1] for r in top5[:2]] == [None, None]
        non_null_ts = [r[1] for r in top5[2:]]
        assert all(isinstance(v, str) for v in non_null_ts)
        assert non_null_ts == sorted(non_null_ts, reverse=True)

        # 6. pg_index & pg_get_indexdef introspection over wire.
        idx_info = conn.execute(
            "SELECT c.relname, i.indkey, i.indexprs IS NOT NULL, "
            "       i.indpred IS NOT NULL, pg_get_indexdef(c.oid) "
            "FROM pg_index i "
            "JOIN pg_class c ON c.oid = i.indexrelid "
            "JOIN pg_class t ON t.oid = i.indrelid "
            "WHERE t.relname = 'events' "
            "ORDER BY c.relname"
        ).fetchall()
        idx_map = {r[0]: r[1:] for r in idx_info}
        assert "idx_ev_active_city" in idx_map
        indkey, has_exprs, has_pred, idxdef = idx_map["idx_ev_active_city"]
        assert "0" in str(indkey)
        assert has_exprs is True
        assert has_pred is True
        assert "WHERE" in idxdef and "active" in idxdef


def test_jsonb_gin_indexes_e2e(server: RockSqlServer) -> None:
    """Verify inline transactional GIN indexes, CBO, prepared fallback, and pg_am."""
    with server.connect(autocommit=True) as conn:
        conn.execute(
            "CREATE TABLE gin_events ("
            "  id INT PRIMARY KEY,"
            "  active BOOLEAN NOT NULL,"
            "  doc JSONB NOT NULL"
            ")"
        )

        # Populate 400 rows with wide JSONB payloads (> 1.2 KiB each) so
        # ANALYZE's dedicated JSONB reservoir captures top keys & path-value
        # frequencies independent of the 1 KiB scalar cap.
        pad = "p" * 1200
        with conn.transaction():
            for i in range(1, 401):
                active = i <= 40
                tier = "vip" if i <= 8 else "std"
                extra = ', "rare_key": 1' if i <= 6 else ""
                common = ', "common_key": 1' if i <= 380 else ""
                tag_a = "gin" if i <= 12 else "bulk"
                doc_json = (
                    f'{{"tier":"{tier}","tags":["{tag_a}","t{i % 20}"],'
                    f'"pad":"{pad}"{extra}{common}}}'
                )
                conn.execute(
                    "INSERT INTO gin_events VALUES (%t, %t, %t::jsonb)",
                    (i, active, doc_json),
                    prepare=True,
                )

        conn.execute("CREATE INDEX idx_g_ops ON gin_events USING gin (doc)")
        conn.execute(
            "CREATE INDEX idx_g_path ON gin_events USING gin (doc jsonb_path_ops)"
        )
        conn.execute(
            "CREATE INDEX idx_g_tags ON gin_events USING gin ((doc->'tags'))"
        )
        conn.execute(
            "CREATE INDEX idx_g_active_path ON gin_events "
            "USING gin (doc jsonb_path_ops) WHERE active = true"
        )
        conn.execute("ANALYZE gin_events")

        # 1. `@>` prefers `jsonb_path_ops` over `jsonb_ops`, and partial
        #    `idx_g_active_path` when `active = true` is implied.
        plan_contains = _explain_text(
            conn,
            "SELECT id FROM gin_events WHERE doc @> '{\"tier\": \"vip\"}'::jsonb",
        )
        assert (
            "GinIndexScan" in plan_contains and "idx_g_path" in plan_contains
        ), plan_contains
        assert conn.execute(
            "SELECT id FROM gin_events WHERE doc @> '{\"tier\": \"vip\"}'::jsonb "
            "ORDER BY id"
        ).fetchall() == [(i,) for i in range(1, 9)]

        plan_partial = _explain_text(
            conn,
            "SELECT id FROM gin_events "
            "WHERE active = true AND doc @> '{\"tier\": \"vip\"}'::jsonb",
        )
        assert (
            "GinIndexScan" in plan_partial and "idx_g_active_path" in plan_partial
        ), plan_partial

        # 2. `?`, `?|`, `?&` use `jsonb_ops` for selective keys, while 95%
        #    `common_key` falls back to `SeqScan` driven by JSONB CBO stats.
        plan_rare_exists = _explain_text(
            conn, "SELECT id FROM gin_events WHERE doc ? 'rare_key'"
        )
        assert (
            "GinIndexScan" in plan_rare_exists and "idx_g_ops" in plan_rare_exists
        ), plan_rare_exists
        assert conn.execute(
            "SELECT id FROM gin_events WHERE doc ? 'rare_key' ORDER BY id"
        ).fetchall() == [(i,) for i in range(1, 7)]

        plan_common_exists = _explain_text(
            conn, "SELECT id FROM gin_events WHERE doc ? 'common_key'"
        )
        assert (
            "SeqScan" in plan_common_exists
            and "GinIndexScan" not in plan_common_exists
        ), plan_common_exists

        assert conn.execute(
            "SELECT id FROM gin_events "
            "WHERE doc ?& ARRAY['rare_key', 'common_key'] ORDER BY id"
        ).fetchall() == [(i,) for i in range(1, 7)]

        # 3. Expression GIN accelerates `(doc->'tags') @> '["gin"]'`.
        plan_expr_gin = _explain_text(
            conn,
            "SELECT id FROM gin_events WHERE (doc->'tags') @> '[\"gin\"]'::jsonb",
        )
        assert (
            "GinIndexScan" in plan_expr_gin and "idx_g_tags" in plan_expr_gin
        ), plan_expr_gin
        assert conn.execute(
            "SELECT id FROM gin_events "
            "WHERE (doc->'tags') @> '[\"gin\"]'::jsonb ORDER BY id"
        ).fetchall() == [(i,) for i in range(1, 13)]

        # 4. Prepared Extended Query (`prepare=True`) with generic plan caching:
        #    selective value, `'{}'` (`FULL_SCAN_REQUIRED`), and `NULL` (`EMPTY_MATCH`).
        with server.connect(autocommit=True) as prep_conn:
            prep_conn.execute("SET plan_cache_mode = 'force_generic_plan'")
            sql_prep = (
                "SELECT id FROM gin_events WHERE doc @> %t::jsonb ORDER BY id"
            )
            for _ in range(3):
                assert prep_conn.execute(
                    sql_prep, ('{"tier": "vip"}',), prepare=True
                ).fetchall() == [(i,) for i in range(1, 9)]
            assert (
                len(prep_conn.execute(sql_prep, ("{}",), prepare=True).fetchall())
                == 400
            )
            assert (
                prep_conn.execute(sql_prep, (None,), prepare=True).fetchall()
                == []
            )

        # 5. Inline transactional RYOW + SAVEPOINT / ROLLBACK TO SAVEPOINT.
        with server.connect(autocommit=True) as tx_conn:
            tx_conn.execute("BEGIN")
            tx_conn.execute(
                "INSERT INTO gin_events VALUES "
                "(901, true, '{\"tier\":\"vip\",\"rare_key\":1}'::jsonb)"
            )
            tx_conn.execute("SAVEPOINT sp1")
            tx_conn.execute(
                "INSERT INTO gin_events VALUES "
                "(902, true, '{\"tier\":\"vip\",\"rare_key\":1}'::jsonb)"
            )
            assert (902,) in tx_conn.execute(
                "SELECT id FROM gin_events WHERE doc ? 'rare_key'"
            ).fetchall()
            tx_conn.execute("ROLLBACK TO SAVEPOINT sp1")
            ids_after_rb = [
                r[0]
                for r in tx_conn.execute(
                    "SELECT id FROM gin_events WHERE doc ? 'rare_key' ORDER BY id"
                ).fetchall()
            ]
            assert 901 in ids_after_rb and 902 not in ids_after_rb
            tx_conn.execute("COMMIT")

        # 6. pg_am (oid = 2742, amname = 'gin') & pg_get_indexdef introspection.
        am_row = conn.execute(
            "SELECT oid, amname, amtype FROM pg_am WHERE amname = 'gin'"
        ).fetchone()
        assert am_row == (2742, "gin", "i")

        gin_defs = dict(
            conn.execute(
                "SELECT c.relname, pg_get_indexdef(c.oid) "
                "FROM pg_index i "
                "JOIN pg_class c ON c.oid = i.indexrelid "
                "JOIN pg_class t ON t.oid = i.indrelid "
                "WHERE t.relname = 'gin_events'"
            ).fetchall()
        )
        assert "USING gin" in gin_defs["idx_g_ops"]
        assert "jsonb_path_ops" in gin_defs["idx_g_path"]
        assert "WHERE" in gin_defs["idx_g_active_path"]
