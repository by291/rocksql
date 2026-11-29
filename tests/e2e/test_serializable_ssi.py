# =============================================================================
# tests/e2e/test_serializable_ssi.py — Phase 2.2 SERIALIZABLE SSI Live TCP E2E
# =============================================================================
#
# Live TCP E2E verification against `rocksql-server` via `psycopg` (psycopg3):
#   1. Multi-connection Doctor-on-Call Write Skew (`SerializationFailure` /
#      SQLSTATE `40001`), plus disjoint secondary-index-range concurrent commits
#      succeeding without false aborts.
#   2. 3-connection Fekete Read-Only Anomaly (`40001`).
#   3. `SERIALIZABLE READ ONLY DEFERRABLE` blocking behind an active RW
#      `SERIALIZABLE` txn, unblocking cleanly on commit, AND PostgreSQL v3 wire
#      `CancelRequest` (`conn.cancel()` -> `QueryCanceled` / `57014`)
#      interrupting a waiting `DEFERRABLE` reader over real TCP.
#   4. Live `pg_catalog.pg_locks JOIN pg_catalog.pg_class JOIN
#      pg_catalog.pg_stat_activity` observing `SIReadLock` (`tuple` &
#      `relation`) while active and disappearing after commit.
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
    """Poll `predicate()` until truthy or raise `TimeoutError` after `timeout`."""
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


def _wait_for_session_state(
    observer: psycopg.Connection[Any],
    target_pid: int,
    expected_state: str,
    *,
    timeout: float = 5.0,
) -> None:
    """Wait until `pg_stat_activity` shows `target_pid` in `expected_state`."""

    def _matches() -> bool:
        row = observer.execute(
            "SELECT state FROM pg_catalog.pg_stat_activity WHERE pid = %t",
            (target_pid,),
        ).fetchone()
        return row is not None and row[0] == expected_state

    _wait_until(
        _matches,
        timeout=timeout,
        description=f"pid={target_pid} state={expected_state!r}",
    )


def _wait_for_siread_lock(
    observer: psycopg.Connection[Any],
    target_pid: int,
    *,
    locktype: str | None = None,
    timeout: float = 5.0,
) -> None:
    """Wait until `pg_locks` exposes a granted `SIReadLock` for `target_pid`."""

    def _present() -> bool:
        if locktype is None:
            row = observer.execute(
                "SELECT COUNT(*) FROM pg_catalog.pg_locks "
                "WHERE pid = %t AND mode = 'SIReadLock' AND granted = true",
                (target_pid,),
            ).fetchone()
        else:
            row = observer.execute(
                "SELECT COUNT(*) FROM pg_catalog.pg_locks "
                "WHERE pid = %t AND mode = 'SIReadLock' "
                "AND locktype = %t AND granted = true",
                (target_pid, locktype),
            ).fetchone()
        return row is not None and row[0] > 0

    _wait_until(
        _present,
        timeout=timeout,
        description=f"pid={target_pid} SIReadLock",
    )


def test_write_skew_and_disjoint_index_range_concurrent_commits(
    server: RockSqlServer,
) -> None:
    """Verify Doctor-on-Call write skew (`40001`) and disjoint index commits."""
    with (
        server.connect(autocommit=True, application_name="ssi_c1") as c1,
        server.connect(autocommit=True, application_name="ssi_c2") as c2,
        server.connect(autocommit=True, application_name="ssi_obs") as obs,
    ):
        # 1. Classic Doctor-on-Call Write Skew across two TCP connections.
        c1.execute(
            "CREATE TABLE doctors (id INT PRIMARY KEY, on_call BOOLEAN NOT NULL)"
        )
        c1.execute("INSERT INTO doctors VALUES (1, true), (2, true)")

        c1.execute("BEGIN ISOLATION LEVEL SERIALIZABLE")
        c2.execute("BEGIN ISOLATION LEVEL SERIALIZABLE")

        assert c1.execute(
            "SELECT COUNT(*) FROM doctors WHERE on_call = true"
        ).fetchone() == (2,)
        assert c2.execute(
            "SELECT COUNT(*) FROM doctors WHERE on_call = true"
        ).fetchone() == (2,)

        c1.execute("UPDATE doctors SET on_call = false WHERE id = 1")
        c2.execute("UPDATE doctors SET on_call = false WHERE id = 2")

        c1.execute("COMMIT")
        assert c1.info.transaction_status == TransactionStatus.IDLE

        with pytest.raises(psycopg.errors.SerializationFailure) as exc_info:
            c2.execute("COMMIT")
        assert exc_info.value.sqlstate == "40001"
        assert c2.info.transaction_status == TransactionStatus.IDLE

        assert obs.execute(
            "SELECT COUNT(*) FROM doctors WHERE on_call = true"
        ).fetchone() == (1,)

        # 2. Disjoint secondary-index-range reads & writes commit concurrently.
        c1.execute(
            "CREATE TABLE emp (id INT PRIMARY KEY, dept TEXT NOT NULL, "
            "salary INT NOT NULL)"
        )
        c1.execute("CREATE INDEX idx_emp_dept ON emp (dept)")
        c1.execute("INSERT INTO emp VALUES (1, 'eng', 100), (2, 'sales', 200)")

        c1.execute("BEGIN ISOLATION LEVEL SERIALIZABLE")
        c2.execute("BEGIN ISOLATION LEVEL SERIALIZABLE")

        assert c1.execute(
            "SELECT id, salary FROM emp WHERE dept = 'eng'"
        ).fetchall() == [(1, 100)]
        assert c2.execute(
            "SELECT id, salary FROM emp WHERE dept = 'sales'"
        ).fetchall() == [(2, 200)]

        c1.execute("UPDATE emp SET salary = salary + 25 WHERE dept = 'eng'")
        c2.execute("UPDATE emp SET salary = salary + 35 WHERE dept = 'sales'")
        c2.execute("INSERT INTO emp VALUES (3, 'sales', 250)")

        c1.execute("COMMIT")
        c2.execute("COMMIT")

        assert obs.execute(
            "SELECT id, dept, salary FROM emp ORDER BY id"
        ).fetchall() == [(1, "eng", 125), (2, "sales", 235), (3, "sales", 250)]
        assert obs.execute("SELECT COUNT(*) FROM pg_catalog.pg_locks").fetchone() == (
            0,
        )


def test_three_connection_fekete_read_only_anomaly(
    server: RockSqlServer,
) -> None:
    """Verify 3-connection Fekete Read-Only Anomaly raises `40001` over TCP."""
    with (
        server.connect(autocommit=True, application_name="fek_t2") as t2,
        server.connect(autocommit=True, application_name="fek_t3") as t3,
        server.connect(autocommit=True, application_name="fek_tro") as t_ro,
        server.connect(autocommit=True, application_name="fek_obs") as obs,
    ):
        t2.execute("CREATE TABLE acct (id INT PRIMARY KEY, bal INT NOT NULL)")
        t2.execute("INSERT INTO acct VALUES (1, 100), (2, 100)")

        # Case A: `T_ro` commits before `T2` -> `T2` fails at COMMIT with 40001.
        t2.execute("BEGIN ISOLATION LEVEL SERIALIZABLE")
        t3.execute("BEGIN ISOLATION LEVEL SERIALIZABLE")

        t3.execute("UPDATE acct SET bal = 200 WHERE id = 2")
        t3.execute("COMMIT")

        t_ro.execute("BEGIN ISOLATION LEVEL SERIALIZABLE, READ ONLY")
        assert t_ro.execute("SELECT bal FROM acct WHERE id = 1").fetchone() == (100,)
        assert t_ro.execute("SELECT bal FROM acct WHERE id = 2").fetchone() == (200,)
        t_ro.execute("COMMIT")

        assert t2.execute("SELECT bal FROM acct WHERE id = 2").fetchone() == (100,)
        t2.execute("UPDATE acct SET bal = 150 WHERE id = 1")
        with pytest.raises(psycopg.errors.SerializationFailure) as exc_a:
            t2.execute("COMMIT")
        assert exc_a.value.sqlstate == "40001"
        assert t2.info.transaction_status == TransactionStatus.IDLE

        # Case B: `T2` commits before `T_ro` finishes reading -> `T_ro` fails
        # immediately with `40001` on reading `id = 1`.
        obs.execute("UPDATE acct SET bal = 100")

        t2.execute("BEGIN ISOLATION LEVEL SERIALIZABLE")
        t3.execute("BEGIN ISOLATION LEVEL SERIALIZABLE")
        t3.execute("UPDATE acct SET bal = 200 WHERE id = 2")
        t3.execute("COMMIT")

        t_ro.execute("BEGIN ISOLATION LEVEL SERIALIZABLE, READ ONLY")
        assert t_ro.execute("SELECT bal FROM acct WHERE id = 2").fetchone() == (200,)

        assert t2.execute("SELECT bal FROM acct WHERE id = 2").fetchone() == (100,)
        t2.execute("UPDATE acct SET bal = 150 WHERE id = 1")
        t2.execute("COMMIT")

        with pytest.raises(psycopg.errors.SerializationFailure) as exc_b:
            t_ro.execute("SELECT bal FROM acct WHERE id = 1")
        assert exc_b.value.sqlstate == "40001"
        assert t_ro.info.transaction_status == TransactionStatus.INERROR
        t_ro.execute("ROLLBACK")
        assert t_ro.info.transaction_status == TransactionStatus.IDLE

        assert obs.execute("SELECT COUNT(*) FROM pg_catalog.pg_locks").fetchone() == (
            0,
        )


def test_deferrable_safe_snapshot_blocking_and_wire_cancel(
    server: RockSqlServer,
) -> None:
    """Verify `DEFERRABLE` waits behind RW txn, unblocks, and honors `cancel()`."""
    with (
        server.connect(autocommit=True, application_name="def_rw") as rw,
        server.connect(autocommit=True, application_name="def_reader") as reader,
        server.connect(autocommit=True, application_name="def_obs") as obs,
    ):
        rw.execute("CREATE TABLE balances (id INT PRIMARY KEY, bal INT NOT NULL)")
        rw.execute("INSERT INTO balances VALUES (1, 100)")

        # 1. `DEFERRABLE` reader blocks on first SELECT behind active RW txn
        #    and unblocks cleanly when RW commits.
        rw.execute("BEGIN ISOLATION LEVEL SERIALIZABLE")
        assert rw.execute("SELECT bal FROM balances WHERE id = 1").fetchone() == (100,)
        rw.execute("UPDATE balances SET bal = 175 WHERE id = 1")
        _wait_for_siread_lock(obs, rw.info.backend_pid, locktype="tuple")

        reader.execute("BEGIN ISOLATION LEVEL SERIALIZABLE, READ ONLY, DEFERRABLE")
        assert reader.execute("SHOW transaction_deferrable").fetchone() == ("on",)

        rows_out: list[tuple[Any, ...] | None] = []
        err_out: list[BaseException] = []

        def run_deferrable_select() -> None:
            try:
                rows_out.append(
                    reader.execute("SELECT bal FROM balances WHERE id = 1").fetchone()
                )
            except BaseException as exc:  # noqa: BLE001
                err_out.append(exc)

        worker = threading.Thread(target=run_deferrable_select, daemon=True)
        worker.start()
        _wait_for_session_state(obs, reader.info.backend_pid, "active")
        # Allow the server worker thread to advance from `ScopedStatementActivity`
        # into `SsiManager::AcquireSafeSnapshot` before committing `rw`.
        time.sleep(0.05)

        t_unblock = time.monotonic()
        rw.execute("COMMIT")

        worker.join(timeout=5.0)
        elapsed_unblock = time.monotonic() - t_unblock
        assert not worker.is_alive()
        assert elapsed_unblock < 2.0
        assert not err_out, err_out
        # Because `rw` committed with zero outgoing `rw-conflicts`, `reader`'s
        # pre-commit snapshot `S` is already provably safe without retrying, so
        # `reader` serializes cleanly before `rw` and sees `100`.
        assert rows_out == [(100,)]
        reader.execute("COMMIT")

        # 2. Wire `CancelRequest` (`reader.cancel()`) interrupts a waiting
        #    `SERIALIZABLE READ ONLY DEFERRABLE` reader with `57014`.
        rw.execute("BEGIN ISOLATION LEVEL SERIALIZABLE")
        assert rw.execute("SELECT bal FROM balances WHERE id = 1").fetchone() == (175,)
        _wait_for_siread_lock(obs, rw.info.backend_pid, locktype="tuple")

        reader.execute("BEGIN ISOLATION LEVEL SERIALIZABLE, READ ONLY, DEFERRABLE")
        cancel_err: list[BaseException] = []

        def run_blocked_deferrable() -> None:
            try:
                reader.execute("SELECT bal FROM balances WHERE id = 1").fetchall()
            except BaseException as exc:  # noqa: BLE001
                cancel_err.append(exc)

        t_cancel = time.monotonic()
        cancel_worker = threading.Thread(target=run_blocked_deferrable, daemon=True)
        cancel_worker.start()
        _wait_for_session_state(obs, reader.info.backend_pid, "active")
        time.sleep(0.05)

        reader.cancel()
        cancel_worker.join(timeout=5.0)
        elapsed_cancel = time.monotonic() - t_cancel

        assert not cancel_worker.is_alive()
        assert elapsed_cancel < 2.0
        assert len(cancel_err) == 1
        assert isinstance(cancel_err[0], psycopg.errors.QueryCanceled)
        assert cancel_err[0].sqlstate == "57014"
        assert reader.info.transaction_status == TransactionStatus.INERROR

        reader.execute("ROLLBACK")
        assert reader.info.transaction_status == TransactionStatus.IDLE
        assert reader.execute("SELECT 42").fetchone() == (42,)

        rw.execute("ROLLBACK")
        assert obs.execute("SELECT COUNT(*) FROM pg_catalog.pg_locks").fetchone() == (
            0,
        )


def test_pg_locks_sireadlock_join_pg_class_and_pg_stat_activity(
    server: RockSqlServer,
) -> None:
    """Verify `pg_locks` `SIReadLock` (`tuple` & `relation`) and post-commit cleanup."""
    with (
        server.connect(autocommit=True, application_name="siread_s1") as s1,
        server.connect(autocommit=True, application_name="siread_s2") as s2,
        server.connect(autocommit=True, application_name="siread_obs") as obs,
    ):
        s1.execute("CREATE TABLE t_pt (id INT PRIMARY KEY, v INT NOT NULL)")
        s1.execute("INSERT INTO t_pt VALUES (1, 10), (2, 20)")
        s1.execute("CREATE TABLE t_seq (id INT PRIMARY KEY, v INT NOT NULL)")
        s1.execute("INSERT INTO t_seq VALUES (1, 100)")

        s1_pid = s1.info.backend_pid

        s1.execute("BEGIN ISOLATION LEVEL SERIALIZABLE")
        assert s1.execute("SELECT v FROM t_pt WHERE id = 1").fetchone() == (10,)
        assert s1.execute("SELECT COUNT(*) FROM t_seq").fetchone() == (1,)

        s2.execute("BEGIN ISOLATION LEVEL SERIALIZABLE")

        rows = obs.execute(
            "SELECT l.locktype, c.relname, l.mode, l.granted, "
            "       l.waitstart IS NULL, l.pid, a.application_name, "
            "       a.state, l.database, l.transactionid > 0 "
            "FROM pg_catalog.pg_locks l "
            "JOIN pg_catalog.pg_class c ON l.relation = c.oid "
            "JOIN pg_catalog.pg_stat_activity a ON l.pid = a.pid "
            "WHERE l.pid = %t AND l.mode = 'SIReadLock' "
            "ORDER BY c.relname, l.locktype",
            (s1_pid,),
        ).fetchall()

        assert rows == [
            (
                "tuple",
                "t_pt",
                "SIReadLock",
                True,
                True,
                s1_pid,
                "siread_s1",
                "idle in transaction",
                16384,
                True,
            ),
            (
                "relation",
                "t_seq",
                "SIReadLock",
                True,
                True,
                s1_pid,
                "siread_s1",
                "idle in transaction",
                16384,
                True,
            ),
        ]

        # Commit `s1` while `s2` remains open -> retained with `pid IS NULL`,
        # then cleared completely once `s2` commits.
        s1.execute("UPDATE t_pt SET v = 11 WHERE id = 1")
        s1.execute("COMMIT")

        retained = obs.execute(
            "SELECT l.locktype, c.relname, l.mode, l.pid IS NULL, l.granted "
            "FROM pg_catalog.pg_locks l "
            "JOIN pg_catalog.pg_class c ON l.relation = c.oid "
            "ORDER BY c.relname, l.locktype"
        ).fetchall()
        assert retained == [
            ("tuple", "t_pt", "SIReadLock", True, True),
            ("relation", "t_seq", "SIReadLock", True, True),
        ]

        s2.execute("COMMIT")
        assert obs.execute("SELECT COUNT(*) FROM pg_catalog.pg_locks").fetchone() == (
            0,
        )
