# =============================================================================
# tests/e2e/test_document_indexing.py — Live Wire E2E Tests for Document Indexing
# =============================================================================
#
# Exercises Stage 2 Part 2A document indexing capabilities over live TCP
# PostgreSQL v3 wire connections (`psycopg3` Simple & Extended Query):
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
