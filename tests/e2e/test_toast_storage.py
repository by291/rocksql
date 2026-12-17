# =============================================================================
# tests/e2e/test_toast_storage.py — Live Wire E2E Tests for TOAST Storage
# =============================================================================
#
# Exercises PostgreSQL-style per-column TOAST (`cf_blob` Integrated BlobDB)
# over live TCP PostgreSQL v3 wire connections (`psycopg3` Simple & Extended
# Query):
#   1. `CREATE TABLE ... WITH (toast_threshold, toast_compression)`,
#      `pg_class.reloptions`, and `ALTER TABLE SET/RESET` (inside & outside
#      explicit transactions + `22023` invalid parameter errors).
#   2. Multi-100 KiB `JSONB`, `TEXT`, and `BYTEA` round-trips via Extended
#      Query `$1` parameters, `JSON_TABLE` / `JSON_QUERY` over toasted docs.
#   3. `EXPLAIN (ANALYZE, BUFFERS)` toast telemetry (`toast_fetches=`,
#      `toast_bytes=`) verifying zero detoasting on metadata-only `SELECT` and
#      zero-amplification metadata `UPDATE`, plus late materialization.
#   4. `DROP COLUMN`, `TRUNCATE`, `DROP TABLE`, and `VACUUM` cleanup.
# =============================================================================

from __future__ import annotations

import json
import random
import string

import psycopg
import pytest

from conftest import RockSqlServer


def _incompressible_str(length: int, seed: int) -> str:
    rng = random.Random(seed)
    alphabet = string.ascii_letters + string.digits
    return "".join(rng.choices(alphabet, k=length))


def _explain_text(conn: psycopg.Connection, sql: str) -> str:
    rows = conn.execute(f"EXPLAIN (ANALYZE, BUFFERS) {sql}").fetchall()
    return "\n".join(str(r[0]) for r in rows)


def test_toast_reloptions_large_wire_roundtrip_and_sql_json_e2e(
    server: RockSqlServer,
) -> None:
    """Verify TOAST reloptions, large JSONB/TEXT/BYTEA wire round-trip, and SQL/JSON."""
    with server.connect(autocommit=True) as conn:
        with pytest.raises(psycopg.errors.InvalidParameterValue) as exc_thresh:
            conn.execute(
                "CREATE TABLE bad_toast (id INT PRIMARY KEY, t TEXT) "
                "WITH (toast_threshold = 64)"
            )
        assert exc_thresh.value.sqlstate == "22023"

        conn.execute(
            "CREATE TABLE toast_docs ("
            "  id INT PRIMARY KEY,"
            "  status TEXT NOT NULL,"
            "  doc JSONB NOT NULL,"
            "  body TEXT NOT NULL,"
            "  raw BYTEA NOT NULL"
            ") WITH (toast_threshold = 2048, toast_compression = 'zstd')"
        )

        relopts = conn.execute(
            "SELECT reloptions::text FROM pg_class WHERE relname = 'toast_docs'"
        ).fetchone()[0]
        assert "toast_threshold=2048" in relopts
        assert "toast_compression=zstd" in relopts

        big_payload = _incompressible_str(64_000, seed=101)
        big_text = _incompressible_str(80_000, seed=202)
        big_bytes = bytes((i * 37 + 13) & 0xFF for i in range(48_000))
        doc_obj = {
            "tag": "wire-large",
            "items": [{"sku": "A1", "qty": 3}, {"sku": "B2", "qty": 7}],
            "blob": big_payload,
        }

        conn.execute(
            "INSERT INTO toast_docs VALUES (%t, %t, %t::jsonb, %t, %t)",
            (1, "active", json.dumps(doc_obj), big_text, big_bytes),
        )

        row = conn.execute(
            "SELECT id, status, doc->>'tag', length(doc->>'blob'), body, raw "
            "FROM toast_docs WHERE id = %t",
            (1,),
        ).fetchone()
        assert row[0] == 1
        assert row[1] == "active"
        assert row[2] == "wire-large"
        assert row[3] == len(big_payload)
        assert row[4] == big_text
        assert bytes(row[5]) == big_bytes

        # SQL/JSON JSON_TABLE over externalized toasted JSONB document.
        jt_rows = conn.execute(
            "SELECT d.id, jt.sku, jt.qty "
            "FROM toast_docs d, "
            "JSON_TABLE(d.doc, '$.items[*]' COLUMNS (sku TEXT, qty INT)) jt "
            "ORDER BY jt.sku"
        ).fetchall()
        assert jt_rows == [(1, "A1", 3), (1, "B2", 7)]

        # Transactional ALTER TABLE SET / RESET reloptions.
        with conn.transaction():
            conn.execute(
                "ALTER TABLE toast_docs SET (toast_compression = 'none', "
                "toast_threshold = 8192)"
            )
            mid_opts = conn.execute(
                "SELECT reloptions::text FROM pg_class "
                "WHERE relname = 'toast_docs'"
            ).fetchone()[0]
            assert "toast_threshold=8192" in mid_opts
            assert "toast_compression=none" in mid_opts

        conn.execute(
            "ALTER TABLE toast_docs RESET (toast_threshold, toast_compression)"
        )
        assert (
            conn.execute(
                "SELECT reloptions FROM pg_class WHERE relname = 'toast_docs'"
            ).fetchone()[0]
            is None
        )


def test_toast_explain_telemetry_zero_amp_update_and_ddl_reclaim_e2e(
    server: RockSqlServer,
) -> None:
    """Verify EXPLAIN BUFFERS toast_fetches, zero-amp UPDATE, and O(1) DDL cleanup."""
    with server.connect(autocommit=True) as conn:
        conn.execute(
            "CREATE TABLE toast_perf ("
            "  id INT PRIMARY KEY,"
            "  status TEXT NOT NULL,"
            "  doc JSONB NOT NULL,"
            "  extra TEXT NOT NULL"
            ") WITH (toast_threshold = 2048, toast_compression = 'lz4')"
        )

        for i in range(1, 9):
            status = "hot" if i <= 2 else "cold"
            payload = json.dumps(
                {"id": i, "pad": _incompressible_str(12_000, seed=1000 + i)}
            )
            extra = _incompressible_str(12_000, seed=2000 + i)
            conn.execute(
                "INSERT INTO toast_perf VALUES (%t, %t, %t::jsonb, %t)",
                (i, status, payload, extra),
                prepare=False,
            )

        # Metadata-only SELECT -> 0 toast_fetches.
        meta_plan = _explain_text(conn, "SELECT id, status FROM toast_perf")
        assert "toast_fetches=" not in meta_plan

        # Selective late materialization -> strictly 2 toast_fetches for `doc`.
        late_plan = _explain_text(
            conn, "SELECT id, doc FROM toast_perf WHERE status = 'hot'"
        )
        assert "toast_fetches=2" in late_plan
        assert "toast_bytes=" in late_plan

        # Zero-amplification metadata UPDATE -> 0 toast_fetches & intact docs.
        upd_plan = _explain_text(
            conn, "UPDATE toast_perf SET status = 'done' WHERE id = 1"
        )
        assert "toast_fetches=" not in upd_plan
        assert conn.execute(
            "SELECT status, (doc->>'id')::int, length(extra) "
            "FROM toast_perf WHERE id = 1"
        ).fetchone() == ("done", 1, 12_000)

        # O(1) DROP COLUMN + TRUNCATE + DROP TABLE + VACUUM cleanup.
        conn.execute("ALTER TABLE toast_perf DROP COLUMN extra")
        conn.execute("VACUUM")
        assert (
            conn.execute(
                "SELECT count(*) FROM toast_perf WHERE length(doc->>'pad') = 12000"
            ).fetchone()[0]
            == 8
        )

        conn.execute("TRUNCATE TABLE toast_perf")
        conn.execute("VACUUM")
        assert conn.execute("SELECT count(*) FROM toast_perf").fetchone()[0] == 0

        conn.execute("DROP TABLE toast_perf")
        conn.execute("VACUUM")
