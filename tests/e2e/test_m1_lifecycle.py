# =============================================================================
# tests/e2e/test_m1_lifecycle.py — M1 Lifecycle, Types, SSL & Concurrency E2E
# =============================================================================
#
# Migrated from `tests/integration/psql_e2e_test.cpp` and expanded to verify
# real `psycopg` (psycopg3) driver compatibility alongside `psql` and raw TCP
# socket probes against live `rocksql-server`:
#   1. Full CRUD lifecycle, multi-statement batches, empty query `; `, NULL
#      handling, SQL error recovery (`42703` without dropping session),
#      `SSLRequest -> 'N'` negotiation (`sslmode="prefer"` in psycopg + default
#      `psql`), and data persistence across `server.restart()`.
#   2. Single-packet multi-statement (`psql -c`) and all M1-M3 SQL types
#      (`BOOLEAN`, `INT4`, `INT8`, `FLOAT8`, `TEXT`, `NUMERIC`, `DATE`,
#      `TIMESTAMP`, `NULL`) verified through both `psycopg` and `psql`.
#   3. Concurrent client execution across multiple threads/connections and raw
#      TCP wire recovery after an unsupported `'F'` FunctionCall frame.
# =============================================================================

from __future__ import annotations

import datetime as dt
import threading
from decimal import Decimal

import psycopg
import pytest

from conftest import PgRawClient, RockSqlServer


def test_full_lifecycle_multi_statement_errors_ssl_and_restart(
    server: RockSqlServer,
) -> None:
    """Verify CRUD, empty queries, error recovery, SSL fallback, and restart.

    Exercises both `psycopg` (including `sslmode="prefer"` to trigger real
    `SSLRequest -> 'N'` negotiation) and `psql` (default SSL negotiation +
    batch stdin scripts), then restarts `rocksql-server` on the same `data_dir`
    to verify RocksDB durability across process boundaries.
    """
    # 1. Connect with `sslmode="prefer"` so psycopg sends `SSLRequest`, receives
    #    `'N'`, and cleanly falls back to plaintext v3.0 startup.
    with server.connect(autocommit=True, sslmode="prefer") as conn:
        # Full CRUD + NULL handling + empty query (`; `) via psycopg.
        conn.execute("CREATE TABLE users (id INT PRIMARY KEY, name TEXT)")
        conn.execute("INSERT INTO users VALUES (1, 'alice'), (2, NULL), (3, 'charlie')")
        conn.execute("; ")

        assert conn.execute("SELECT id, name FROM users WHERE id = 1").fetchone() == (
            1,
            "alice",
        )
        assert conn.execute("SELECT id FROM users WHERE name IS NULL").fetchall() == [
            (2,)
        ]

        conn.execute("UPDATE users SET name = 'charlie_v2' WHERE id = 3")
        assert conn.execute("SELECT name FROM users WHERE id = 3").fetchone() == (
            "charlie_v2",
        )
        conn.execute("DELETE FROM users WHERE id = 3")
        assert conn.execute("SELECT id FROM users ORDER BY id").fetchall() == [
            (1,),
            (2,),
        ]

        # Multi-statement SimpleQuery batch in psycopg using `nextset()`.
        with conn.execute("SELECT 10; SELECT 20;") as cur:
            assert cur.fetchall() == [(10,)]
            assert cur.nextset() is True
            assert cur.fetchall() == [(20,)]
            assert cur.nextset() is None

        # Invalid SQL (`42703` UndefinedColumn) must raise a clean driver
        # exception without poisoning or dropping the live session.
        with pytest.raises(psycopg.errors.UndefinedColumn) as exc_info:
            conn.execute("SELECT nonexistent FROM users")
        assert exc_info.value.sqlstate == "42703"

        assert conn.execute("SELECT 42").fetchone() == (42,)

    # 2. Exercise the exact multi-statement batch, empty query, and same-session
    #    error recovery path via `psql` (also exercising `psql`'s `SSLRequest`).
    rc1, out1 = server.run_psql(
        "CREATE TABLE psql_users (id INT PRIMARY KEY, name TEXT);"
        "INSERT INTO psql_users VALUES (1, 'alice'), (2, NULL);"
        "; "
        "SELECT id, name FROM psql_users WHERE id = 1;"
        "SELECT id FROM psql_users WHERE name IS NULL;"
    )
    assert rc1 == 0, out1
    assert "1|alice\n" in out1, out1
    assert "\n2\n" in out1, out1

    rc2, out2 = server.run_psql("SELECT nonexistent FROM psql_users;\nSELECT 42;")
    assert "ERROR" in out2, out2
    assert "42" in out2, out2

    # 3. Restart the server against the same `data_dir` and verify both
    #    tables persisted via both `psycopg` and `psql`.
    server.restart()

    with server.connect(autocommit=True) as conn:
        assert conn.execute(
            "SELECT id, name FROM users ORDER BY id"
        ).fetchall() == [(1, "alice"), (2, None)]

    rc3, out3 = server.run_psql("SELECT id, name FROM psql_users WHERE id = 1;")
    assert rc3 == 0, out3
    assert "1|alice" in out3, out3


def test_single_packet_multi_statement_all_types_and_nulls(
    server: RockSqlServer,
) -> None:
    """Verify single-packet `psql -c` and all M1-M3 SQL types + NULL handling.

    Preserves the exact `psql -c` single-packet multi-statement test from
    `psql_e2e_test.cpp` and validates every supported M1-M3 column type
    (`BOOLEAN`, `INT4`, `INT8`, `FLOAT8`, `TEXT`, `NUMERIC`, `DATE`,
    `TIMESTAMP`, and `NULL`) through both `psql -c` and `psycopg`.
    """
    # 1. Original `psql -c` single-packet SimpleQuery batch (`metrics`).
    rc, out = server.run_psql(
        "CREATE TABLE metrics (id INT PRIMARY KEY, active BOOLEAN, big BIGINT, "
        "score DOUBLE PRECISION, note TEXT);"
        "INSERT INTO metrics VALUES (1, true, 9000000000, 1.5, 'ok'), "
        "(2, false, -7, NULL, NULL);"
        "SELECT id, active, big, score, note FROM metrics ORDER BY id;"
        "SELECT 10 + 20;",
        single_packet=True,
    )
    assert rc == 0, out
    assert "1|t|9000000000|1.5|ok" in out, out
    assert "2|f|-7||" in out, out
    assert "30" in out, out

    # 2. Comprehensive M1-M3 all-types table verified in a single `psql -c`
    #    packet AND via native `psycopg` Python type deserialization.
    rc_m3, out_m3 = server.run_psql(
        "CREATE TABLE all_types ("
        "id INT PRIMARY KEY, "
        "flag BOOLEAN, "
        "small_num INT, "
        "big_num BIGINT, "
        "ratio DOUBLE PRECISION, "
        "label TEXT, "
        "amount NUMERIC(10, 2), "
        "dt DATE, "
        "ts TIMESTAMP"
        ");"
        "INSERT INTO all_types VALUES "
        "(1, true, 42, 9000000000, 1.5, 'alpha', 123.45, '2026-01-15', '2026-01-15 09:30:00.5'), "
        "(2, false, -7, NULL, NULL, NULL, NULL, NULL, NULL);"
        "SELECT id, flag, small_num, big_num, ratio, label, amount, dt, ts "
        "FROM all_types ORDER BY id;",
        single_packet=True,
    )
    assert rc_m3 == 0, out_m3
    assert (
        "1|t|42|9000000000|1.5|alpha|123.45|2026-01-15|2026-01-15 09:30:00.5"
        in out_m3
    ), out_m3
    assert "2|f|-7||||||" in out_m3, out_m3

    with server.connect(autocommit=True) as conn:
        rows = conn.execute(
            "SELECT id, flag, small_num, big_num, ratio, label, amount, dt, ts "
            "FROM all_types ORDER BY id"
        ).fetchall()
        assert rows == [
            (
                1,
                True,
                42,
                9000000000,
                1.5,
                "alpha",
                Decimal("123.45"),
                dt.date(2026, 1, 15),
                dt.datetime(2026, 1, 15, 9, 30, 0, 500000),
            ),
            (2, False, -7, None, None, None, None, None, None),
        ]

        # Also verify `metrics` round-trips natively through psycopg.
        metric_rows = conn.execute(
            "SELECT id, active, big, score, note FROM metrics ORDER BY id"
        ).fetchall()
        assert metric_rows == [
            (1, True, 9000000000, 1.5, "ok"),
            (2, False, -7, None, None),
        ]

        # Verify Extended Query text-mode (`%t`) parameter binding across all
        # M1-M3 types (`None`, `bool`, `int4`, `int8`, `float8`, `str`,
        # `Decimal`, `date`, `datetime`) since RockSQL supports text format (0).
        conn.execute(
            "INSERT INTO all_types VALUES "
            "(%t, %t, %t, %t, %t, %t, %t, %t, %t)",
            (
                3,
                True,
                77,
                9000000001,
                2.25,
                "param_row",
                Decimal("99.95"),
                dt.date(2026, 2, 2),
                dt.datetime(2026, 2, 2, 12, 30, 45),
            ),
        )
        conn.execute(
            "INSERT INTO all_types VALUES "
            "(%t, %t, %t, %t, %t, %t, %t, %t, %t)",
            (4, False, None, None, None, None, None, None, None),
        )
        param_rows = conn.execute(
            "SELECT id, flag, small_num, big_num, ratio, label, amount, dt, ts "
            "FROM all_types WHERE id >= %t ORDER BY id",
            (3,),
        ).fetchall()
        assert param_rows == [
            (
                3,
                True,
                77,
                9000000001,
                2.25,
                "param_row",
                Decimal("99.95"),
                dt.date(2026, 2, 2),
                dt.datetime(2026, 2, 2, 12, 30, 45),
            ),
            (4, False, None, None, None, None, None, None, None),
        ]


def test_concurrent_clients_and_unsupported_wire_message_recovery(
    server: RockSqlServer,
) -> None:
    """Verify concurrent client execution and raw wire `0A000` recovery.

    1. Spawns 4 concurrent `psycopg` worker threads performing independent
       INSERT + SELECT operations on the same table and checks all worker rows.
    2. Spawns 4 concurrent `psql` worker threads to retain parity with live CLI
       concurrency.
    3. Connects via `PgRawClient`, sends an unsupported `'F'` (`FunctionCall`)
       wire frame, verifies `ErrorResponse` (`0A000`) + `ReadyForQuery` (`'I'`),
       and confirms the same TCP connection executes `SELECT 77;` afterwards.
    """
    with server.connect(autocommit=True) as conn:
        conn.execute("CREATE TABLE log (worker INT NOT NULL, msg TEXT)")
        conn.execute("CREATE TABLE psql_log (worker INT NOT NULL, msg TEXT)")

    # 1. Concurrent `psycopg` threads.
    errors: list[BaseException] = []
    lock = threading.Lock()

    def psycopg_worker(worker_id: int) -> None:
        try:
            with server.connect(autocommit=True) as conn:
                # Use `%t` (`PyFormat.TEXT`) so psycopg3 binds parameters in
                # PG text format (0), matching RockSQL's text-only wire mode.
                conn.execute(
                    "INSERT INTO log VALUES (%t, %t)",
                    (worker_id, "ok"),
                )
                row = conn.execute(
                    "SELECT worker, msg FROM log WHERE worker = %t",
                    (worker_id,),
                ).fetchone()
                assert row == (worker_id, "ok")
        except BaseException as exc:  # pragma: no cover - captured for thread rethrow
            with lock:
                errors.append(exc)

    threads = [
        threading.Thread(target=psycopg_worker, args=(i,)) for i in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
        assert not t.is_alive(), "Concurrent psycopg worker timed out"
    assert not errors, f"Concurrent psycopg workers failed: {errors!r}"

    with server.connect(autocommit=True) as conn:
        assert conn.execute(
            "SELECT worker, msg FROM log ORDER BY worker"
        ).fetchall() == [(i, "ok") for i in range(4)]

    # 2. Concurrent `psql` threads.
    def psql_worker(worker_id: int) -> None:
        try:
            rc, out = server.run_psql(
                f"INSERT INTO psql_log VALUES ({worker_id}, 'ok'); "
                f"SELECT worker, msg FROM psql_log WHERE worker = {worker_id};"
            )
            assert rc == 0, out
            assert f"{worker_id}|ok" in out, out
        except BaseException as exc:  # pragma: no cover - captured for thread rethrow
            with lock:
                errors.append(exc)

    psql_threads = [
        threading.Thread(target=psql_worker, args=(i,)) for i in range(4)
    ]
    for t in psql_threads:
        t.start()
    for t in psql_threads:
        t.join(timeout=15.0)
        assert not t.is_alive(), "Concurrent psql worker timed out"
    assert not errors, f"Concurrent psql workers failed: {errors!r}"

    # 3. Raw TCP probe: SSLRequest -> 'N', Startup, then unsupported 'F'
    #    (FunctionCall) -> 'E' (0A000) + 'Z', followed by a healthy Simple Query
    #    ('Q') on the exact same socket.
    with PgRawClient("127.0.0.1", server.port) as raw:
        assert raw.send_ssl_request() == b"N"
        startup_pkts = raw.startup(user="raw", database="rocksql")
        assert any(tag == "R" for tag, _ in startup_pkts)

        # FunctionCall ('F'): oid=0 (int32), 0 arg fmts (int16),
        # 0 args (int16), result fmt=0 (int16) -> 10 zero bytes.
        raw.send_packet("F", b"\x00" * 10)
        err_pkts, rfq_status = raw.read_until_ready()
        assert rfq_status == "I"
        assert len(err_pkts) == 1
        assert err_pkts[0][0] == "E"
        err_fields = PgRawClient.decode_error_fields(err_pkts[0][1])
        assert err_fields.get("C") == "0A000", err_fields

        # Connection must stay aligned and execute `SELECT 77;`.
        raw.send_simple_query("SELECT 77;")
        q_pkts, rfq_status2 = raw.read_until_ready()
        assert rfq_status2 == "I"
        data_rows = [
            PgRawClient.decode_data_row(body)
            for tag, body in q_pkts
            if tag == "D"
        ]
        assert data_rows == [["77"]]

        raw.send_terminate()
