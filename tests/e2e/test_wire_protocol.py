# =============================================================================
# tests/e2e/test_wire_protocol.py — Raw PG v3 Wire, Limits & Graceful Stop E2E
# =============================================================================
#
# Migrated from raw-socket & server-lifecycle cases in:
#   - `psql_m2_e2e_test.cpp`: `WireReadyForQueryStatusCharsAndNonPrintableMessageType`
#   - `psql_m3_e2e_test.cpp`: `WireReadyForQueryAfterExplainAnalyzeError`
#   - `psql_m4_e2e_test.cpp`: `PsqlExtendedQueryBindAndParameterizedDml` (part 4)
#     and `AsioTcpMaxConnectionsAndGracefulStop`
#
# Exercises exact PostgreSQL v3.0 wire framing over raw TCP (`PgRawClient`):
#   1. `ReadyForQuery` ('Z') status transitions `'I'` / `'T'` / `'E'` across
#      empty queries, unsupported printable (`'F'`) and non-printable (`0x00`)
#      message tags (`0A000` with safe hex escaping so NUL bytes never truncate
#      `ErrorResponse`), `08P01` protocol violations, `25P02` aborted-txn
#      rejection, and `COMMIT`/`ROLLBACK` cleanup.
#   2. `ReadyForQuery` transitions after successful vs failing (`22012`)
#      `EXPLAIN ANALYZE` inside an explicit transaction.
#   3. Extended Query pipelining: `Parse`/`Describe`/`Bind`/`Execute(max_rows=1)`
#      -> `PortalSuspended` ('s') resume, pipelined error skip-until-`Sync`,
#      and wire-level SQL NULL (`len = -1`) parameter binding.
#   4. `--max-connections 2` capping (2 idle connections succeed, 3rd closed),
#      `SIGTERM` graceful shutdown interrupting idle TCP clients with exit
#      code 0, and clean restart on the same RocksDB `data_dir`.
# =============================================================================

from __future__ import annotations

import socket
import stat
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

import psycopg
from conftest import PgRawClient, RockSqlServer, find_psql_binary


def test_ready_for_query_status_and_non_printable_message_type(
    server: RockSqlServer,
) -> None:
    """Verify `'I'`/`'T'`/`'E'` ReadyForQuery transitions and wire error framing."""
    with PgRawClient("127.0.0.1", server.port) as raw:
        # Startup ends with ReadyForQuery('I').
        raw.startup(user="raw", database="rocksql", drain=False)
        pkts, rfq = raw.read_until_ready()
        assert rfq == "I"
        assert any(tag == "R" for tag, _ in pkts)

        # BEGIN -> ReadyForQuery('T').
        raw.send_simple_query("BEGIN;")
        pkts, rfq = raw.read_until_ready()
        assert rfq == "T"
        assert [
            PgRawClient.decode_command_complete(b) for t, b in pkts if t == "C"
        ] == ["BEGIN"]

        # Empty query inside BEGIN emits EmptyQueryResponse ('I') and preserves 'T'.
        raw.send_simple_query(";")
        pkts, rfq = raw.read_until_ready()
        assert rfq == "T"
        assert pkts == [("I", b"")]

        # Unsupported non-printable frontend message byte `0x00` MUST hex-escape
        # to `"0x00"` (preventing NUL byte truncation inside ErrorResponse 'E')
        # with SQLSTATE `0A000` and preserve active `'T'` transaction state.
        raw.send_packet(b"\x00", b"")
        pkts, rfq = raw.read_until_ready()
        assert rfq == "T"
        assert len(pkts) == 1
        assert pkts[0][0] == "E"
        err_nul = PgRawClient.decode_error_fields(pkts[0][1])
        assert err_nul.get("C") == "0A000", err_nul
        assert "0x00" in err_nul.get("M", ""), err_nul

        # Unsupported printable tag `'F'` (FunctionCall) also returns `0A000`
        # cleanly and preserves `'T'`.
        raw.send_packet("F", b"\x00" * 10)
        pkts, rfq = raw.read_until_ready()
        assert rfq == "T"
        assert len(pkts) == 1
        assert pkts[0][0] == "E"
        err_fn = PgRawClient.decode_error_fields(pkts[0][1])
        assert err_fn.get("C") == "0A000", err_fn
        assert "'F'" in err_fn.get("M", ""), err_fn

        # Failing SQL inside BEGIN transitions ReadyForQuery to `'E'`.
        raw.send_simple_query("SELECT missing FROM nonexistent;")
        pkts, rfq = raw.read_until_ready()
        assert rfq == "E"
        assert len(pkts) == 1
        assert pkts[0][0] == "E"
        assert PgRawClient.decode_error_fields(pkts[0][1]).get("C") == "42P01"

        # Subsequent SQL returns `25P02` and stays `'E'`.
        raw.send_simple_query("SELECT 1;")
        pkts, rfq = raw.read_until_ready()
        assert rfq == "E"
        assert len(pkts) == 1
        assert pkts[0][0] == "E"
        assert PgRawClient.decode_error_fields(pkts[0][1]).get("C") == "25P02"

        # COMMIT on an aborted transaction rolls back cleanly and emits 'I'.
        raw.send_simple_query("COMMIT;")
        pkts, rfq = raw.read_until_ready()
        assert rfq == "I"
        assert len(pkts) == 1
        assert pkts[0][0] == "C"
        assert "ROLLBACK" in PgRawClient.decode_command_complete(pkts[0][1])

        # Malformed Extended Query frame (`Describe` with invalid target `'X'`)
        # emits `08P01` (`PROTOCOL_VIOLATION`), skips the pipelined `Execute`
        # until `Sync` ('S'), and preserves framing on the same TCP socket.
        raw.send_simple_query("BEGIN;")
        _, rfq = raw.read_until_ready()
        assert rfq == "T"

        raw.send_packet("D", b"X\x00")
        raw.send_execute("", 0)
        raw.send_sync()
        pkts, rfq = raw.read_until_ready()
        assert rfq == "E"
        assert len(pkts) == 1
        assert pkts[0][0] == "E"
        assert PgRawClient.decode_error_fields(pkts[0][1]).get("C") == "08P01"

        raw.send_simple_query("ROLLBACK;")
        _, rfq = raw.read_until_ready()
        assert rfq == "I"

        raw.send_terminate()


def test_ready_for_query_after_explain_analyze_error(
    server: RockSqlServer,
) -> None:
    """Verify ReadyForQuery `'I'`/`'T'`/`'E'` around EXPLAIN ANALYZE errors."""
    with PgRawClient("127.0.0.1", server.port) as raw:
        raw.startup(user="raw", database="rocksql", drain=False)
        _, rfq = raw.read_until_ready()
        assert rfq == "I"

        raw.send_simple_query("CREATE TABLE t (id INT PRIMARY KEY);")
        _, rfq = raw.read_until_ready()
        assert rfq == "I"

        raw.send_simple_query("BEGIN;")
        _, rfq = raw.read_until_ready()
        assert rfq == "T"

        # Successful EXPLAIN ANALYZE inside BEGIN keeps `'T'`.
        raw.send_simple_query("EXPLAIN ANALYZE SELECT id FROM t;")
        _, rfq = raw.read_until_ready()
        assert rfq == "T"

        # Failing EXPLAIN ANALYZE (division by zero) transitions to `'E'`.
        raw.send_simple_query("EXPLAIN ANALYZE SELECT 1 / 0;")
        pkts, rfq = raw.read_until_ready()
        assert rfq == "E"
        assert len(pkts) == 1
        assert pkts[0][0] == "E"
        assert PgRawClient.decode_error_fields(pkts[0][1]).get("C") == "22012"

        # Subsequent query emits `25P02` and keeps `'E'`.
        raw.send_simple_query("SELECT 1;")
        pkts, rfq = raw.read_until_ready()
        assert rfq == "E"
        assert len(pkts) == 1
        assert pkts[0][0] == "E"
        assert PgRawClient.decode_error_fields(pkts[0][1]).get("C") == "25P02"

        # ROLLBACK restores `'I'`.
        raw.send_simple_query("ROLLBACK;")
        _, rfq = raw.read_until_ready()
        assert rfq == "I"

        raw.send_terminate()


def test_extended_query_portal_suspended_and_pipelined_error_recovery(
    server: RockSqlServer,
) -> None:
    """Verify `PortalSuspended` resume, skip-until-`Sync`, and wire NULL bind."""
    rc_seed, out_seed = server.run_psql(
        "CREATE TABLE customers ("
        "  id INT PRIMARY KEY,"
        "  name TEXT NOT NULL,"
        "  balance NUMERIC(10, 2),"
        "  joined DATE"
        ");\n"
        "INSERT INTO customers VALUES "
        "  (1, 'Alice', 100.50, '2026-01-15'),"
        "  (2, 'Bob', 25.00, '2026-02-20');"
    )
    assert rc_seed == 0, out_seed

    with PgRawClient("127.0.0.1", server.port) as raw:
        raw.startup(user="probe", database="rocksql", drain=False)
        _, rfq = raw.read_until_ready()
        assert rfq == "I"

        # 1. Pipeline Parse -> Describe('S') -> Bind -> Describe('P') ->
        #    Execute(max_rows=1) -> Sync.
        #    Expect ParseComplete('1'), ParameterDescription('t'),
        #    RowDescription('T'), BindComplete('2'), RowDescription('T'),
        #    1 DataRow('D'), PortalSuspended('s'), ReadyForQuery('I').
        raw.send_parse(
            "q_cust",
            "SELECT id, name FROM customers WHERE id <= $1 ORDER BY id",
        )
        raw.send_describe("S", "q_cust")
        raw.send_bind("p_cust", "q_cust", param_values=["2"])
        raw.send_describe("P", "p_cust")
        raw.send_execute("p_cust", max_rows=1)
        raw.send_sync()

        pkts, rfq = raw.read_until_ready()
        assert rfq == "I"
        assert [tag for tag, _ in pkts] == ["1", "t", "T", "2", "T", "D", "s"]
        assert PgRawClient.decode_data_row(pkts[5][1]) == ["1", "Alice"]

        # 2. Resume suspended portal (`max_rows=0`) -> row 2 ('Bob') +
        #    CommandComplete('C': "SELECT 2") + ReadyForQuery('I').
        raw.send_execute("p_cust", max_rows=0)
        raw.send_sync()
        pkts, rfq = raw.read_until_ready()
        assert rfq == "I"
        assert [tag for tag, _ in pkts] == ["D", "C"]
        assert PgRawClient.decode_data_row(pkts[0][1]) == ["2", "Bob"]
        assert PgRawClient.decode_command_complete(pkts[1][1]) == "SELECT 2"

        # 3. Pipelined error skip-until-`Sync`: Parse fails (`42P01`), so
        #    RockSQL MUST discard Bind/Describe/Execute until Sync ('S') arrives
        #    and emit only ONE ErrorResponse('E') before ReadyForQuery('I').
        raw.send_parse("bad_stmt", "SELECT * FROM no_such_table")
        raw.send_bind("", "bad_stmt")
        raw.send_describe("P", "")
        raw.send_execute("", max_rows=0)
        raw.send_sync()

        pkts, rfq = raw.read_until_ready()
        assert rfq == "I"
        assert len(pkts) == 1
        assert pkts[0][0] == "E"
        assert PgRawClient.decode_error_fields(pkts[0][1]).get("C") == "42P01"

        # 4. Previously parsed named statement `q_cust` remains intact after
        #    the error-recovery Sync.
        raw.send_bind("", "q_cust", param_values=["1"])
        raw.send_execute("", max_rows=0)
        raw.send_sync()
        pkts, rfq = raw.read_until_ready()
        assert rfq == "I"
        assert [tag for tag, _ in pkts] == ["2", "D", "C"]
        assert PgRawClient.decode_data_row(pkts[1][1]) == ["1", "Alice"]

        # 5. Wire-level SQL NULL parameter bind (`len = -1` encoded by `None`).
        raw.send_parse(
            "ins_null",
            "INSERT INTO customers VALUES ($1, $2, $3, $4)",
        )
        raw.send_bind(
            "",
            "ins_null",
            param_values=["101", "WireNull", None, None],
        )
        raw.send_execute("", max_rows=0)
        raw.send_parse(
            "sel_null",
            "SELECT id, name, balance, joined FROM customers WHERE id = $1",
        )
        raw.send_bind("", "sel_null", param_values=["101"])
        raw.send_execute("", max_rows=0)
        raw.send_sync()

        pkts, rfq = raw.read_until_ready()
        assert rfq == "I"
        assert [tag for tag, _ in pkts] == ["1", "2", "C", "1", "2", "D", "C"]
        assert PgRawClient.decode_data_row(pkts[5][1]) == [
            "101",
            "WireNull",
            None,
            None,
        ]

        raw.send_terminate()


def test_max_connections_graceful_sigterm_and_restart(
    server_factory: Callable[..., RockSqlServer],
) -> None:
    """Verify `--max-connections 2`, SIGTERM interrupting idle clients, and restart."""
    srv = server_factory("--max-connections", "2", "--worker-threads", "2")

    with (
        PgRawClient("127.0.0.1", srv.port) as c1,
        PgRawClient("127.0.0.1", srv.port) as c2,
    ):
        # 1. Fill both connection slots (`max_connections=2`) and persist a row
        #    on `c1` before leaving both sockets idle.
        c1.startup(user="limit_test_1", database="rocksql")
        c2.startup(user="limit_test_2", database="rocksql")

        c1.send_simple_query(
            "CREATE TABLE shutdown_probe (id INT PRIMARY KEY, note TEXT);"
            "INSERT INTO shutdown_probe VALUES (42, 'durable');"
        )
        _, rfq = c1.read_until_ready()
        assert rfq == "I"

        # 2. A 3rd TCP connection exceeding `--max-connections 2` must be
        #    rejected/closed immediately by the server acceptor loop.
        with socket.create_connection(("127.0.0.1", srv.port), timeout=5.0) as c3:
            c3.settimeout(5.0)
            try:
                peer_data = c3.recv(1)
            except ConnectionResetError:
                peer_data = b""
            assert peer_data == b"", f"Expected closed 3rd socket, got {peer_data!r}"

        # 3. `SIGTERM` (`srv.stop()`) must interrupt the 2 still-idle TCP
        #    clients cleanly and exit with status 0 (never hanging to SIGKILL).
        exit_code = srv.stop(timeout=10.0)
        assert exit_code == 0, f"Expected clean SIGTERM exit 0, got {exit_code}"

        # Confirm the idle client sockets observe peer closure after shutdown.
        for idle_sock in (c1, c2):
            assert idle_sock.wait_for_peer_close(timeout=2.0)

    # 4. Restart a fresh `rocksql-server` on the exact same `data_dir` and
    #    verify normal client connectivity and RocksDB persistence.
    srv_restarted = server_factory(
        "--max-connections",
        "2",
        "--worker-threads",
        "2",
        data_dir=srv.data_dir,
    )
    with srv_restarted.connect(autocommit=True) as conn:
        assert conn.execute(
            "SELECT id, note FROM shutdown_probe WHERE id = 42"
        ).fetchone() == (42, "durable")
    assert srv_restarted.stop(timeout=10.0) == 0


def test_unix_domain_socket_default_and_custom(
    server_factory: Callable[..., RockSqlServer],
) -> None:
    """Verify default `/tmp` UDS, custom `--unix-socket-dir`, and `--unix-socket-dir ""`."""
    # 1. Default CLI args enable UDS in `/tmp/.s.PGSQL.<port>` with mode 0700.
    srv_default = server_factory()
    default_sock = Path(f"/tmp/.s.PGSQL.{srv_default.port}")
    assert default_sock.exists(), f"missing default UDS {default_sock}"
    default_mode = default_sock.lstat().st_mode
    assert stat.S_ISSOCK(default_mode)
    assert (default_mode & 0o777) == 0o700
    assert f'unix_socket="{default_sock}"' in srv_default.stderr_log()

    with psycopg.connect(
        host="/tmp",
        port=srv_default.port,
        user="rocksql",
        dbname="rocksql",
        autocommit=True,
    ) as conn:
        assert conn.execute("SELECT 1").fetchone() == (1,)

    assert srv_default.stop(timeout=10.0) == 0
    assert not default_sock.exists()

    # 2. Custom short `--unix-socket-dir` works with both `psycopg` and `psql`,
    #    and unlinks the socket file cleanly on stop.
    with tempfile.TemporaryDirectory(prefix="rsql_uds_", dir="/tmp") as uds_dir:
        srv_custom = server_factory("--unix-socket-dir", uds_dir)
        custom_sock = Path(uds_dir) / f".s.PGSQL.{srv_custom.port}"
        assert custom_sock.exists(), f"missing custom UDS {custom_sock}"
        custom_mode = custom_sock.lstat().st_mode
        assert stat.S_ISSOCK(custom_mode)
        assert (custom_mode & 0o777) == 0o700
        assert not Path(f"/tmp/.s.PGSQL.{srv_custom.port}").exists()

        with psycopg.connect(
            host=uds_dir,
            port=srv_custom.port,
            user="rocksql",
            dbname="rocksql",
            autocommit=True,
        ) as conn:
            assert conn.execute("SELECT 42").fetchone() == (42,)

        psql_bin = find_psql_binary()
        proc = subprocess.run(
            [
                str(psql_bin),
                "-X",
                "-h",
                uds_dir,
                "-p",
                str(srv_custom.port),
                "-At",
                "-c",
                "SELECT 123;",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15.0,
            check=False,
        )
        assert proc.returncode == 0, proc.stdout
        assert proc.stdout.strip() == "123"

        assert srv_custom.stop(timeout=10.0) == 0
        assert not custom_sock.exists()

    # 3. `--unix-socket-dir ""` disables UDS completely while keeping TCP active.
    srv_disabled = server_factory("--unix-socket-dir", "")
    disabled_port = srv_disabled.port
    assert not Path(f"/tmp/.s.PGSQL.{disabled_port}").exists()
    assert 'unix_socket=""' in srv_disabled.stderr_log()
    with srv_disabled.connect(autocommit=True) as conn:
        assert conn.execute("SELECT 7").fetchone() == (7,)
    assert srv_disabled.stop(timeout=10.0) == 0
