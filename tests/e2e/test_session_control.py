# =============================================================================
# tests/e2e/test_session_control.py — Timeouts, Cancel & Activity E2E
# =============================================================================
#
# Live TCP E2E verification against `rocksql-server` via `psycopg` (psycopg3):
#   1. Real PostgreSQL v3 wire `CancelRequest` (`conn.cancel()`) using random
#      `BackendKeyData` secret keys interrupting `SELECT pg_sleep(10)` ->
#      `QueryCanceled` (`57014`) while keeping the connection healthy.
#   2. Proactive Asio-timer `idle_in_transaction_session_timeout` (`25P03`)
#      terminating an idle connection mid-transaction and releasing table MDL
#      so concurrent same-table DDL succeeds immediately.
#   3. `pg_cancel_backend(pid)` interrupting another TCP connection running
#      `pg_sleep(10)` and same-table DDL blocked on table MDL (`57014`).
#   4. `pg_terminate_backend(pid)` terminating both an active TCP query and an
#      idle TCP connection holding `BEGIN` (`57P01` / closed socket).
#   5. Live `pg_catalog.pg_stat_activity` metadata (`pid`, `usename`, `datname`,
#      `application_name`, `client_addr`, `backend_start`, `xact_start`,
#      `state`, `backend_xid`, `query`).
# =============================================================================

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

import psycopg
import pytest
from conftest import RockSqlServer
from psycopg.pq import TransactionStatus


def _wait_until(
    predicate: Callable[[], Any],
    *,
    timeout: float = 5.0,
    interval: float = 0.01,
    description: str = "condition",
) -> Any:
    """Poll `predicate()` until it returns a truthy value or `timeout` expires."""
    deadline = time.monotonic() + timeout
    while True:
        val = predicate()
        if val:
            return val
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Timed out after {timeout:.1f}s waiting for {description}"
            )
        time.sleep(interval)


def _wait_for_session_absent(
    observer: psycopg.Connection[Any],
    target_pid: int,
    *,
    timeout: float = 3.0,
) -> None:
    """Wait until `target_pid` is no longer present in `pg_stat_activity`."""

    def _is_gone() -> bool:
        row = observer.execute(
            "SELECT COUNT(*) FROM pg_catalog.pg_stat_activity WHERE pid = %t",
            (target_pid,),
        ).fetchone()
        return row == (0,)

    _wait_until(
        _is_gone,
        timeout=timeout,
        description=f"pid {target_pid} removal from pg_stat_activity",
    )


def _wait_for_session_state(
    observer: psycopg.Connection[Any],
    target_pid: int,
    expected_state: str,
    *,
    query_substring: str | None = None,
    expected_wait_event: str | None = None,
    timeout: float = 3.0,
) -> tuple[Any, ...]:
    """Wait until `pg_stat_activity` shows `target_pid` in `expected_state`."""

    def _matches() -> tuple[Any, ...] | None:
        row = observer.execute(
            "SELECT pid, state, query, xact_start, backend_xid, "
            "       wait_event_type, wait_event, workload_tier, backend_xmin "
            "FROM pg_catalog.pg_stat_activity WHERE pid = %t",
            (target_pid,),
        ).fetchone()
        if row is None or row[1] != expected_state:
            return None
        if query_substring is not None and query_substring not in (row[2] or ""):
            return None
        if expected_wait_event is not None and row[6] != expected_wait_event:
            return None
        return row

    res = _wait_until(
        _matches,
        timeout=timeout,
        description=(
            f"pid {target_pid} state={expected_state!r}"
            + (f" query~={query_substring!r}" if query_substring else "")
            + (f" wait_event={expected_wait_event!r}" if expected_wait_event else "")
        ),
    )
    assert res is not None
    return res


def test_wire_cancel_request_interrupts_pg_sleep_and_keeps_connection_healthy(
    server: RockSqlServer,
) -> None:
    """Verify real wire `CancelRequest` via `conn.cancel()` interrupts `pg_sleep`."""
    with (
        server.connect(autocommit=True, application_name="cancel_target") as conn,
        server.connect(autocommit=True, application_name="cancel_observer") as obs,
    ):
        pid_row = conn.execute("SELECT pg_backend_pid()").fetchone()
        assert pid_row is not None
        target_pid = pid_row[0]
        assert conn.info.backend_pid == target_pid

        worker_err: list[BaseException] = []

        def run_sleep() -> None:
            try:
                conn.execute("SELECT pg_sleep(10)")
            except BaseException as exc:  # noqa: BLE001 - captured for assertion
                worker_err.append(exc)

        t0 = time.monotonic()
        worker = threading.Thread(target=run_sleep, daemon=True)
        worker.start()

        _wait_for_session_state(
            obs,
            target_pid,
            "active",
            query_substring="pg_sleep",
        )

        # `conn.cancel()` opens a secondary TCP connection and sends a PG v3
        # `CancelRequest` carrying `(backend_pid, secret_key)` from `BackendKeyData`.
        conn.cancel()

        worker.join(timeout=5.0)
        elapsed = time.monotonic() - t0
        assert not worker.is_alive(), "pg_sleep did not unwind after conn.cancel()"
        assert elapsed < 3.0, f"Cancel took unexpectedly long: {elapsed:.2f}s"

        assert len(worker_err) == 1
        exc = worker_err[0]
        assert isinstance(exc, psycopg.errors.QueryCanceled), exc
        assert exc.sqlstate == "57014"

        # The cancelled connection must stay alive and execute new queries cleanly.
        assert conn.info.transaction_status == TransactionStatus.IDLE
        assert conn.execute("SELECT 42").fetchone() == (42,)


def test_wire_idle_in_transaction_timeout_terminates_and_unlocks_ddl(
    server: RockSqlServer,
) -> None:
    """Verify Asio idle-in-txn timer fires proactively and releases table MDL."""
    with server.connect(autocommit=True) as conn2:
        conn2.execute("CREATE TABLE idle_probe (id INT PRIMARY KEY, v INT)")
        conn2.execute("INSERT INTO idle_probe VALUES (1, 10)")

        with server.connect(autocommit=True, application_name="idle_victim") as conn1:
            pid_row = conn1.execute("SELECT pg_backend_pid()").fetchone()
            assert pid_row is not None
            pid1 = pid_row[0]

            conn1.execute("SET idle_in_transaction_session_timeout = '150ms'")
            conn1.execute("BEGIN")
            conn1.execute("UPDATE idle_probe SET v = 99 WHERE id = 1")
            assert conn1.info.transaction_status == TransactionStatus.INTRANS

            # Sit completely idle without sending any packet from `conn1`: the
            # server's Asio `steady_timer` must fire at ~150ms, abort the active
            # txn, release table MDL, emit `FATAL 25P03`, and close `conn1`.
            time.sleep(0.35)
            _wait_for_session_absent(conn2, pid1, timeout=2.0)

            # `conn2` same-table DDL succeeds immediately and uncommitted writes
            # are rolled back.
            conn2.execute("CREATE INDEX idx_after_idle_timeout ON idle_probe (v)")
            conn2.execute("DROP INDEX idx_after_idle_timeout")
            assert conn2.execute(
                "SELECT v FROM idle_probe WHERE id = 1"
            ).fetchone() == (10,)

            # `conn1`'s next call observes `25P03` / closed connection error.
            with pytest.raises(
                (
                    psycopg.errors.IdleInTransactionSessionTimeout,
                    psycopg.OperationalError,
                )
            ) as exc_info:
                conn1.execute("SELECT 1")
            if isinstance(
                exc_info.value, psycopg.errors.IdleInTransactionSessionTimeout
            ):
                assert exc_info.value.sqlstate == "25P03"


def test_pg_cancel_backend_interrupts_active_sleep_and_blocked_ddl(
    server: RockSqlServer,
) -> None:
    """Verify `pg_cancel_backend(pid)` interrupts remote `pg_sleep` and blocked DDL."""
    with (
        server.connect(autocommit=True, application_name="cancel_sleep") as conn_sleep,
        server.connect(autocommit=True, application_name="lock_holder") as conn_holder,
        server.connect(autocommit=True, application_name="cancel_ddl") as conn_ddl,
        server.connect(autocommit=True, application_name="admin_ctl") as conn_admin,
    ):
        conn_holder.execute("CREATE TABLE lock_probe (id INT PRIMARY KEY)")

        sleep_pid_row = conn_sleep.execute("SELECT pg_backend_pid()").fetchone()
        ddl_pid_row = conn_ddl.execute("SELECT pg_backend_pid()").fetchone()
        assert sleep_pid_row is not None and ddl_pid_row is not None
        sleep_pid = sleep_pid_row[0]
        ddl_pid = ddl_pid_row[0]

        # 1. Cancel another TCP connection executing `SELECT pg_sleep(10)`.
        sleep_err: list[BaseException] = []

        def run_sleep() -> None:
            try:
                conn_sleep.execute("SELECT pg_sleep(10)")
            except BaseException as exc:  # noqa: BLE001
                sleep_err.append(exc)

        sleep_thread = threading.Thread(target=run_sleep, daemon=True)
        sleep_thread.start()
        _wait_for_session_state(
            conn_admin,
            sleep_pid,
            "active",
            query_substring="pg_sleep",
        )

        assert conn_admin.execute(
            "SELECT pg_cancel_backend(%t)", (sleep_pid,)
        ).fetchone() == (True,)

        sleep_thread.join(timeout=5.0)
        assert not sleep_thread.is_alive()
        assert len(sleep_err) == 1
        assert isinstance(sleep_err[0], psycopg.errors.QueryCanceled)
        assert sleep_err[0].sqlstate == "57014"
        assert conn_sleep.execute("SELECT 99").fetchone() == (99,)

        # 2. Cancel a TCP connection whose `CREATE INDEX`
        #    (`ShareRowExclusiveLock`) is blocked waiting on `lock_probe`'s
        #    `RowExclusiveLock` MDL behind `conn_holder`'s open DML txn.
        conn_holder.execute("BEGIN")
        conn_holder.execute("DELETE FROM lock_probe WHERE id = -1")

        ddl_err: list[BaseException] = []

        def run_blocked_ddl() -> None:
            try:
                conn_ddl.execute("CREATE INDEX idx_blocked_ddl ON lock_probe (id)")
            except BaseException as exc:  # noqa: BLE001
                ddl_err.append(exc)

        ddl_thread = threading.Thread(target=run_blocked_ddl, daemon=True)
        ddl_thread.start()

        # `conn_admin` uses schema-qualified `pg_catalog.pg_stat_activity`
        # (`IsLockFreeAdminSelect`) so it never blocks on user-table MDL.
        _wait_for_session_state(
            conn_admin,
            ddl_pid,
            "active",
            query_substring="idx_blocked_ddl",
        )

        assert conn_admin.execute(
            "SELECT pg_cancel_backend(%t)", (ddl_pid,)
        ).fetchone() == (True,)

        ddl_thread.join(timeout=5.0)
        assert not ddl_thread.is_alive()
        assert len(ddl_err) == 1
        assert isinstance(ddl_err[0], psycopg.errors.QueryCanceled)
        assert ddl_err[0].sqlstate == "57014"

        # Release the holder's shared MDL and confirm `conn_ddl` now succeeds.
        conn_holder.execute("COMMIT")
        conn_ddl.execute("CREATE INDEX idx_blocked_ddl ON lock_probe (id)")
        conn_ddl.execute("DROP INDEX idx_blocked_ddl")


def test_pg_terminate_backend_terminates_active_and_idle_tcp_connections(
    server: RockSqlServer,
) -> None:
    """Verify `pg_terminate_backend(pid)` ends both active and idle TCP sessions."""
    with server.connect(autocommit=True, application_name="admin_term") as conn_admin:
        conn_admin.execute("CREATE TABLE term_probe (id INT PRIMARY KEY)")

        # 1. Terminate an active TCP query inside an explicit transaction.
        with server.connect(
            autocommit=True, application_name="active_term_victim"
        ) as conn_active:
            active_pid_row = conn_active.execute("SELECT pg_backend_pid()").fetchone()
            assert active_pid_row is not None
            active_pid = active_pid_row[0]

            conn_active.execute("BEGIN")
            conn_active.execute("INSERT INTO term_probe VALUES (1)")
            active_err: list[BaseException] = []

            def run_active_sleep() -> None:
                try:
                    conn_active.execute("SELECT pg_sleep(10)")
                except BaseException as exc:  # noqa: BLE001
                    active_err.append(exc)

            worker = threading.Thread(target=run_active_sleep, daemon=True)
            worker.start()
            _wait_for_session_state(
                conn_admin,
                active_pid,
                "active",
                query_substring="pg_sleep",
            )

            assert conn_admin.execute(
                "SELECT pg_terminate_backend(%t)", (active_pid,)
            ).fetchone() == (True,)

            worker.join(timeout=5.0)
            assert not worker.is_alive()
            assert len(active_err) == 1
            assert isinstance(
                active_err[0],
                (psycopg.errors.AdminShutdown, psycopg.OperationalError),
            )
            if isinstance(active_err[0], psycopg.errors.AdminShutdown):
                assert active_err[0].sqlstate == "57P01"

            _wait_for_session_absent(conn_admin, active_pid, timeout=3.0)
            conn_admin.execute("CREATE INDEX idx_after_active_term ON term_probe (id)")
            conn_admin.execute("DROP INDEX idx_after_active_term")
            assert conn_admin.execute("SELECT COUNT(*) FROM term_probe").fetchone() == (
                0,
            )

        # 2. Terminate an idle TCP connection holding `BEGIN` + table MDL.
        with server.connect(
            autocommit=True, application_name="idle_term_victim"
        ) as conn_idle:
            idle_pid_row = conn_idle.execute("SELECT pg_backend_pid()").fetchone()
            assert idle_pid_row is not None
            idle_pid = idle_pid_row[0]

            conn_idle.execute("BEGIN")
            conn_idle.execute("INSERT INTO term_probe VALUES (2)")
            _wait_for_session_state(conn_admin, idle_pid, "idle in transaction")

            assert conn_admin.execute(
                "SELECT pg_terminate_backend(%t)", (idle_pid,)
            ).fetchone() == (True,)

            # Asio `wake_timer` wakes the idle TCP coroutine without waiting for
            # any packet from `conn_idle`, closing it and freeing table MDL.
            _wait_for_session_absent(conn_admin, idle_pid, timeout=3.0)
            conn_admin.execute("CREATE INDEX idx_after_idle_term ON term_probe (id)")
            conn_admin.execute("DROP INDEX idx_after_idle_term")
            assert conn_admin.execute("SELECT COUNT(*) FROM term_probe").fetchone() == (
                0,
            )

            with pytest.raises(
                (psycopg.errors.AdminShutdown, psycopg.OperationalError)
            ) as idle_exc:
                conn_idle.execute("SELECT 1")
            if isinstance(idle_exc.value, psycopg.errors.AdminShutdown):
                assert idle_exc.value.sqlstate == "57P01"


def test_pg_stat_activity_shows_live_wire_metadata(
    server: RockSqlServer,
) -> None:
    """Verify `pg_stat_activity` reports live TCP metadata, states, and timestamps."""
    with (
        server.connect(
            autocommit=True, application_name="rocksql_e2e_probe"
        ) as conn_probe,
        server.connect(autocommit=True, application_name="obs") as conn_obs,
    ):
        pid_row = conn_probe.execute("SELECT pg_backend_pid()").fetchone()
        assert pid_row is not None
        probe_pid = pid_row[0]

        # Seed one DDL commit so `CurrentTimestamp() >= 1` and active snapshots
        # expose strictly positive `backend_xmin`.
        conn_probe.execute("CREATE TABLE pg_stat_seed (id INT PRIMARY KEY)")

        # 1. Self-inspection during active autocommit (`state = 'active'`).
        self_row = conn_probe.execute(
            "SELECT datid, datname, pid, usename, application_name, client_addr, "
            "       backend_start, xact_start, query_start, state_change, state, "
            "       backend_xid, query, wait_event_type, wait_event, "
            "       workload_tier, backend_xmin "
            "FROM pg_catalog.pg_stat_activity "
            "WHERE pid = pg_backend_pid()"
        ).fetchone()
        assert self_row is not None
        (
            datid,
            datname,
            pid,
            usename,
            app_name,
            client_addr,
            backend_start,
            xact_start,
            query_start,
            state_change,
            state,
            backend_xid,
            query_text,
            wait_event_type,
            wait_event,
            workload_tier,
            backend_xmin,
        ) = self_row
        assert datid == 16384
        assert datname == "rocksql"
        assert pid == probe_pid
        assert usename == "rocksql"
        assert app_name == "rocksql_e2e_probe"
        assert isinstance(client_addr, str) and client_addr.startswith("127.0.0.1:")
        assert backend_start is not None
        assert xact_start is not None
        assert query_start is not None
        assert state_change is not None
        assert state == "active"
        assert backend_xid is not None and backend_xid > 0
        assert "pg_stat_activity" in query_text
        assert wait_event_type is None
        assert wait_event is None
        assert workload_tier == "L0_OLTP"
        assert backend_xmin is not None and backend_xmin > 0

        # 2. Peer-observed `'active'` state during `pg_sleep`.
        sleep_err: list[BaseException] = []

        def run_sleep() -> None:
            try:
                conn_probe.execute("SELECT pg_sleep(5)")
            except BaseException as exc:  # noqa: BLE001
                sleep_err.append(exc)

        worker = threading.Thread(target=run_sleep, daemon=True)
        worker.start()

        active_row = _wait_for_session_state(
            conn_obs,
            probe_pid,
            "active",
            query_substring="pg_sleep",
            expected_wait_event="PgSleep",
        )
        assert active_row[3] is not None
        assert active_row[4] is not None and active_row[4] > 0
        assert active_row[5] == "Timeout"
        assert active_row[6] == "PgSleep"
        assert active_row[8] is not None and active_row[8] > 0

        conn_probe.cancel()
        worker.join(timeout=5.0)
        assert not worker.is_alive()
        assert len(sleep_err) == 1
        assert isinstance(sleep_err[0], psycopg.errors.QueryCanceled)

        # 3. Peer-observed `'idle in transaction'` after `BEGIN` + `SELECT 1`.
        conn_probe.execute("BEGIN")
        conn_probe.execute("SELECT 1")
        in_txn_row = _wait_for_session_state(
            conn_obs,
            probe_pid,
            "idle in transaction",
            query_substring="SELECT 1",
        )
        assert in_txn_row[3] is not None
        assert in_txn_row[4] is not None and in_txn_row[4] > 0

        # 4. Peer-observed `'idle'` after `COMMIT`.
        conn_probe.execute("COMMIT")
        idle_row = _wait_for_session_state(
            conn_obs,
            probe_pid,
            "idle",
            query_substring="COMMIT",
        )
        assert idle_row[3] is None
        assert idle_row[4] is None
        assert idle_row[5] is None
        assert idle_row[6] is None
        assert idle_row[7] is None
        assert idle_row[8] is None
