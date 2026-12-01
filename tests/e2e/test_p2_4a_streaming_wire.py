# =============================================================================
# tests/e2e/test_p2_4a_streaming_wire.py — Phase 2.4a Streaming Portal & Wire E2E
# =============================================================================
#
# Live TCP PostgreSQL v3 wire-protocol tests against `rocksql-server` verifying:
#   1. Large-result multi-batch wire streaming (50,000 rows) over both Simple
#      Query and Extended Query (`max_rows=0`), plus columnar wire encoding
#      accuracy across all scalar types & NULLs.
#   2. Lazy `PortalSuspended` pagination via `PgRawClient`: `Execute(max_rows=5)`
#      on a query with `1 / 0` at row 5000 succeeds and `Close` releases the
#      portal without ever evaluating row 5000; exact `2048 / 1024` lookahead.
#   3. Mid-stream error recovery (`'T'` -> partial `'D'`s -> `'E' 22012` -> `'Z'`)
#      and abrupt client TCP disconnect mid-stream with clean server recovery &
#      zero leaked table MDL locks.
# =============================================================================

from __future__ import annotations

import datetime
from decimal import Decimal

import pytest

from conftest import PgRawClient, RockSqlServer


def test_p2_4a_large_result_streaming_simple_and_extended(
    server: RockSqlServer,
) -> None:
    """Verify 50K-row streaming over Simple & Extended Query and all wire types."""
    with server.connect(autocommit=True) as conn:
        # 1. Verify direct columnar wire encoder matches exact PG text across
        #    every scalar type and NULL.
        row = conn.execute(
            "SELECT "
            "  true, false, NULL::boolean, "
            "  42, -7, 9000000000::bigint, "
            "  3.5::float8, 12.34::numeric(10, 2), "
            "  'hello_stream', NULL::text, "
            "  DATE '2026-12-01', TIMESTAMP '2026-12-01 08:30:45.5'"
        ).fetchone()
        assert row == (
            True,
            False,
            None,
            42,
            -7,
            9000000000,
            3.5,
            Decimal("12.34"),
            "hello_stream",
            None,
            datetime.date(2026, 12, 1),
            datetime.datetime(2026, 12, 1, 8, 30, 45, 500000),
        )

        # 2. 50,000-row streaming over Simple Query (multi-batch `SendRawBytes`).
        simple_rows = conn.execute(
            "SELECT g, 'row_' || g::text, g * 2 "
            "FROM generate_series(1, 50000) AS g"
        ).fetchall()
        assert len(simple_rows) == 50000
        assert simple_rows[0] == (1, "row_1", 2)
        assert simple_rows[24999] == (25000, "row_25000", 50000)
        assert simple_rows[-1] == (50000, "row_50000", 100000)

        # 3. 50,000-row streaming over Extended Query (`prepare=True`, `max_rows=0`).
        ext_rows = conn.execute(
            "SELECT g, 'ext_' || g::text "
            "FROM generate_series(1, %t) AS g",
            (50000,),
            prepare=True,
        ).fetchall()
        assert len(ext_rows) == 50000
        assert ext_rows[0] == (1, "ext_1")
        assert ext_rows[-1] == (50000, "ext_50000")


def test_p2_4a_lazy_suspended_portal_and_early_close_over_wire(
    server: RockSqlServer,
) -> None:
    """Verify lazy `max_rows` skips unread faulting chunks and exact 1-chunk lookahead."""
    with PgRawClient("127.0.0.1", server.port) as raw:
        raw.startup(user="stream", database="rocksql", drain=False)
        _, rfq = raw.read_until_ready()
        assert rfq == "I"

        # 1. Lazy evaluation over live TCP: row 5000 throws `1 / 0`, yet
        #    `Execute(max_rows=5)` + `Close` completes with ZERO error.
        raw.send_parse(
            "s_lazy",
            "SELECT g, CASE WHEN g = 5000 THEN 1 / 0 ELSE g END "
            "FROM generate_series(1, 10000) AS g",
        )
        raw.send_bind("p_lazy", "s_lazy")
        raw.send_execute("p_lazy", max_rows=5)
        raw.send_sync()

        pkts, rfq = raw.read_until_ready()
        assert rfq == "I"
        tags = [tag for tag, _ in pkts]
        assert tags == ["1", "2", "D", "D", "D", "D", "D", "s"]
        assert PgRawClient.decode_data_row(pkts[2][1]) == ["1", "1"]
        assert PgRawClient.decode_data_row(pkts[6][1]) == ["5", "5"]

        raw.send_close("P", "p_lazy")
        raw.send_sync()
        pkts, rfq = raw.read_until_ready()
        assert rfq == "I"
        assert [tag for tag, _ in pkts] == ["3"]

        # 2. Exact boundary `2048` rows with `max_rows=1024`:
        #    First Execute -> 1024 DataRows + PortalSuspended ('s').
        #    Second Execute -> 1024 DataRows + CommandComplete ("SELECT 2048").
        raw.send_parse("s_exact", "SELECT g FROM generate_series(1, 2048) AS g")
        raw.send_bind("p_exact", "s_exact")
        raw.send_execute("p_exact", max_rows=1024)
        raw.send_sync()

        pkts1, rfq = raw.read_until_ready()
        assert rfq == "I"
        data1 = [p for tag, p in pkts1 if tag == "D"]
        assert len(data1) == 1024
        assert pkts1[-1][0] == "s"

        raw.send_execute("p_exact", max_rows=1024)
        raw.send_sync()
        pkts2, rfq = raw.read_until_ready()
        assert rfq == "I"
        data2 = [p for tag, p in pkts2 if tag == "D"]
        assert len(data2) == 1024
        assert pkts2[-1][0] == "C"
        assert PgRawClient.decode_command_complete(pkts2[-1][1]) == "SELECT 2048"

        raw.send_terminate()


def test_p2_4a_mid_stream_error_and_abrupt_disconnect_recovery(
    server: RockSqlServer,
) -> None:
    """Verify mid-stream error framing and clean server recovery on abrupt TCP drop."""
    with server.connect(autocommit=True) as conn:
        conn.execute("CREATE TABLE stream_tbl (id INT PRIMARY KEY, body TEXT)")
        conn.execute(
            "INSERT INTO stream_tbl "
            "SELECT g, 'payload_' || g::text || '_0123456789abcdef' "
            "FROM generate_series(1, 8000) AS g"
        )

    # 1. Mid-stream runtime error during Simple Query: receives RowDescription,
    #    early DataRows, then ErrorResponse (22012) + ReadyForQuery ('I'), and
    #    connection remains healthy for subsequent queries.
    with PgRawClient("127.0.0.1", server.port) as raw:
        raw.startup(user="err_test", database="rocksql", drain=False)
        _, rfq = raw.read_until_ready()
        assert rfq == "I"

        raw.send_simple_query(
            "SELECT g, CASE WHEN g = 6000 THEN 1 / 0 ELSE g END "
            "FROM generate_series(1, 10000) AS g"
        )
        pkts, rfq = raw.read_until_ready()
        assert rfq == "I"
        assert pkts[0][0] == "T"
        data_rows = [p for tag, p in pkts if tag == "D"]
        # Batch #1 flushes early once the 64 KiB wire target is crossed
        # (3072 rows for two-column integer rows), well before row 6000 fails.
        assert 1024 <= len(data_rows) < 6000
        err_pkts = [p for tag, p in pkts if tag == "E"]
        assert len(err_pkts) == 1
        assert PgRawClient.decode_error_fields(err_pkts[0]).get("C") == "22012"

        # Same connection recovers cleanly.
        raw.send_simple_query("SELECT 777")
        pkts_ok, rfq = raw.read_until_ready()
        assert rfq == "I"
        assert PgRawClient.decode_data_row(pkts_ok[1][1]) == ["777"]
        raw.send_terminate()

    # 2. Abrupt TCP disconnect mid-stream while reading `stream_tbl`:
    #    Server aborts the active stream, releases `SHARE` MDL immediately, and
    #    a subsequent `DROP TABLE stream_tbl` on a new connection succeeds.
    raw_drop = PgRawClient("127.0.0.1", server.port)
    raw_drop.startup(user="drop_test", database="rocksql", drain=False)
    _, rfq = raw_drop.read_until_ready()
    assert rfq == "I"
    raw_drop.send_simple_query(
        "SELECT a.id, a.body FROM stream_tbl a, generate_series(1, 20) AS g"
    )
    # Read just the first backend frame (`RowDescription`) and slam socket shut.
    tag, _ = raw_drop.read_packet()
    assert tag == "T"
    raw_drop.close()

    # Verify zero leaked MDL locks and healthy server on a new connection.
    with server.connect(autocommit=True) as conn2:
        conn2.execute("SET lock_timeout = '3s'")
        conn2.execute("DROP TABLE stream_tbl")
        assert conn2.execute("SELECT 42").fetchone() == (42,)
