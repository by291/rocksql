# =============================================================================
# tests/e2e/test_p2_4b_types_and_functions.py — Phase 2.4b Wire & Driver E2E
# =============================================================================
#
# Live TCP PostgreSQL v3 wire-protocol tests against `rocksql-server` verifying:
#   1. Native `psycopg` driver round-trip of all 5 new PostgreSQL types
#      (`TIMESTAMPTZ`, `INTERVAL`, `UUID`, `BYTEA`, `JSONB`) over both Simple
#      Query and Extended Query (`prepare=True`), including binary NULs in
#      `BYTEA` and auto-decoded Python `dict`/`UUID`/`timedelta`/`datetime`.
#   2. Live `SET TIME ZONE` GUC + `ParameterStatus('TimeZone', ...)` wire
#      notification and DST-aware `TIMESTAMPTZ` / `AT TIME ZONE` formatting.
#   3. Real `psql` client compatibility for JSONB operators, `ARRAY[...]`,
#      `to_char`, `gen_random_uuid`, `encode`/`decode`, and `GREATEST`/`LEAST`.
# =============================================================================

from __future__ import annotations

import datetime
import shutil
import subprocess
import uuid

import pytest
from psycopg.types.json import Jsonb

from conftest import PgRawClient, RockSqlServer


def test_p2_4b_five_new_types_psycopg_roundtrip_and_extended_params(
    server: RockSqlServer,
) -> None:
    """Verify native psycopg round-trip for TIMESTAMPTZ, INTERVAL, UUID, BYTEA, JSONB."""
    with server.connect(autocommit=True) as conn:
        conn.execute(
            "CREATE TABLE p24b_items ("
            "  id UUID PRIMARY KEY, "
            "  created_at TIMESTAMPTZ NOT NULL, "
            "  ttl INTERVAL NOT NULL, "
            "  blob BYTEA, "
            "  doc JSONB NOT NULL"
            ")"
        )

        item_id = uuid.UUID("550e8400-e29b-41d4-a716-446655440000")
        created_at = datetime.datetime(
            2026, 6, 15, 8, 30, 0, tzinfo=datetime.timezone.utc
        )
        ttl = datetime.timedelta(days=3, hours=4, minutes=5, seconds=6)
        blob = b"\x00\x01\xde\xad\xbe\xef\xff\x00"
        doc = {"user": "alice", "tags": ["db", "sql"], "score": 99.5}

        conn.execute(
            "INSERT INTO p24b_items VALUES (%s, %s, %s, %s, %s)",
            (item_id, created_at, ttl, blob, Jsonb(doc)),
            prepare=True,
        )

        row = conn.execute(
            "SELECT id, created_at, ttl, blob, doc FROM p24b_items WHERE id = %s",
            (item_id,),
            prepare=True,
        ).fetchone()
        assert row is not None
        assert row[0] == item_id
        assert row[1] == created_at
        assert row[2] == ttl
        assert bytes(row[3]) == blob
        assert row[4] == doc

        # Verify JSONB operators and built-in functions over live wire.
        meta = conn.execute(
            "SELECT doc ->> 'user', "
            "       doc #>> ARRAY['tags', '0'], "
            "       doc @> '{\"user\": \"alice\"}'::jsonb, "
            "       jsonb_array_length(doc -> 'tags'), "
            "       encode(blob, 'hex'), "
            "       length(blob) "
            "FROM p24b_items"
        ).fetchone()
        assert meta == ("alice", "db", True, 2, "0001deadbeefff00", 8)


def test_p2_4b_timezone_guc_parameter_status_and_dst_over_wire(
    server: RockSqlServer,
) -> None:
    """Verify SET TIME ZONE syncs ParameterStatus('TimeZone') and shifts TIMESTAMPTZ."""
    with server.connect(autocommit=True) as conn:
        assert conn.info.parameter_status("TimeZone") == "UTC"

        conn.execute("SET TIME ZONE 'Asia/Shanghai'")
        assert conn.info.parameter_status("TimeZone") == "Asia/Shanghai"
        ts_sh = conn.execute(
            "SELECT TIMESTAMPTZ '2026-06-15 00:00:00+00'::text"
        ).fetchone()
        assert ts_sh == ("2026-06-15 08:00:00+08",)

        conn.execute("SET TIME ZONE 'America/New_York'")
        assert conn.info.parameter_status("TimeZone") == "America/New_York"
        ts_ny = conn.execute(
            "SELECT TIMESTAMPTZ '2026-01-15 12:00:00+00'::text, "
            "       TIMESTAMPTZ '2026-06-15 12:00:00+00'::text"
        ).fetchone()
        assert ts_ny == ("2026-01-15 07:00:00-05", "2026-06-15 08:00:00-04")

        conn.execute("RESET TIME ZONE")
        assert conn.info.parameter_status("TimeZone") == "UTC"

    # Finding #6 regression: `SET TIME ZONE` inside an explicit transaction
    # followed by `ROLLBACK` must synchronize `ParameterStatus('TimeZone', ...)`
    # back to `'UTC'`.
    with server.connect(autocommit=False) as tx_conn:
        assert tx_conn.info.parameter_status("TimeZone") == "UTC"
        tx_conn.execute("SET TIME ZONE 'Asia/Tokyo'")
        assert tx_conn.info.parameter_status("TimeZone") == "Asia/Tokyo"
        tx_conn.rollback()
        assert tx_conn.info.parameter_status("TimeZone") == "UTC"

    # Also verify Extended Query wire ordering: `ParameterStatus('TimeZone')`
    # ('S') arrives strictly BEFORE `CommandComplete` ('C').
    with PgRawClient("127.0.0.1", server.port) as raw:
        raw.startup(user="tz_wire", database="rocksql", drain=False)
        _, rfq = raw.read_until_ready()
        assert rfq == "I"

        raw.send_parse("s_tz", "SET TIME ZONE 'Asia/Tokyo'")
        raw.send_bind("p_tz", "s_tz")
        raw.send_execute("p_tz", 0)
        raw.send_sync()
        msgs, rfq = raw.read_until_ready()
        assert rfq == "I"
        tags = [m[0] for m in msgs]
        assert "S" in tags and "C" in tags
        assert tags.index("S") < tags.index("C")


def test_p2_4b_psql_cli_types_and_functions(server: RockSqlServer) -> None:
    """Verify real `psql` client executes Phase 2.4b types and functions cleanly."""
    psql_bin = shutil.which("psql")
    if psql_bin is None:
        pytest.skip("psql binary not installed on PATH")

    sql = (
        "SELECT "
        "  to_char(TIMESTAMPTZ '2026-12-01 00:00:00+00' AT TIME ZONE 'Asia/Shanghai', "
        "          'YYYY-MM-DD HH24:MI'), "
        "  jsonb_build_object('a', 1, 'b', NULL) ->> 'a', "
        "  GREATEST(NULL, 10, 25, 3), "
        "  round(3.14159::numeric(10,5), 2), "
        "  length(gen_random_uuid()::text);"
    )
    proc = subprocess.run(
        [
            psql_bin,
            "-h",
            "127.0.0.1",
            "-p",
            str(server.port),
            "-U",
            "rocksql",
            "-d",
            "rocksql",
            "-t",
            "-A",
            "-F",
            "|",
            "-c",
            sql,
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"psql failed:\n{proc.stderr}"
    assert proc.stdout.strip() == "2026-12-01 08:00|1|25|3.14|36"
