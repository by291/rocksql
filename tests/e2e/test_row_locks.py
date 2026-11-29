# =============================================================================
# tests/e2e/test_row_locks.py — Phase 2.1 Row Locking, Deadlock & pg_locks E2E
# =============================================================================
#
# Live TCP E2E verification against `rocksql-server` via `psycopg` (psycopg3):
#   1. `FOR UPDATE` blocking + `READ COMMITTED` `UPDATE acct SET bal = bal + 10`
#      lost-update prevention (`100 -> 110 -> 120`).
#   2. `ORDER BY id LIMIT 1 FOR UPDATE SKIP LOCKED` job queue across 3 live TCP
#      connections claiming 3 distinct rows with zero overlap, plus >1024-row
#      1-row streaming verification.
#   3. Live TCP AB-BA deadlock (`psycopg.errors.DeadlockDetected` / `40P01`),
#      verifying survivor finishes and commits cleanly.
#   4. Live `lock_timeout` (`psycopg.errors.LockNotAvailable` / `55P03`) AND
#      PostgreSQL v3 wire `CancelRequest` (`conn.cancel()` -> `QueryCanceled` /
#      `57014`) interrupting a blocked `FOR UPDATE` waiter over real TCP.
#   5. Live `pg_catalog.pg_locks` joined with `pg_catalog.pg_class` and
#      `pg_catalog.pg_stat_activity` showing both `granted = True` holder and
#      `granted = False` blocked waiter.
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


def _wait_for_lock(
    observer: psycopg.Connection[Any],
    target_pid: int,
    *,
    granted: bool,
    mode: str | None = None,
    timeout: float = 5.0,
) -> None:
    """Wait until `pg_catalog.pg_locks` shows a matching lock for `target_pid`."""

    def _present() -> bool:
        if mode is None:
            row = observer.execute(
                "SELECT COUNT(*) FROM pg_catalog.pg_locks "
                "WHERE pid = %t AND granted = %t",
                (target_pid, granted),
            ).fetchone()
        else:
            row = observer.execute(
                "SELECT COUNT(*) FROM pg_catalog.pg_locks "
                "WHERE pid = %t AND granted = %t AND mode = %t",
                (target_pid, granted, mode),
            ).fetchone()
        return row is not None and row[0] > 0

    _wait_until(
        _present,
        timeout=timeout,
        description=(
            f"pid={target_pid} lock granted={granted}"
            + (f" mode={mode}" if mode else "")
        ),
    )


def test_for_update_blocking_and_read_committed_lost_update_prevention(
    server: RockSqlServer,
) -> None:
    """Verify `FOR UPDATE` serialization and `READ COMMITTED` EPQ `bal = bal + 10`."""
    with (
        server.connect(autocommit=True, application_name="rc_holder") as conn1,
        server.connect(autocommit=True, application_name="rc_waiter") as conn2,
        server.connect(autocommit=True, application_name="rc_obs") as obs,
    ):
        conn1.execute("CREATE TABLE acct (id INT PRIMARY KEY, bal INT NOT NULL)")
        conn1.execute("INSERT INTO acct VALUES (1, 100)")
        pid2 = conn2.info.backend_pid

        # 1. Explicit `SELECT ... FOR UPDATE` blocks concurrent `FOR UPDATE` until
        #    holder commits, then `READ COMMITTED` EPQ refreshes the committed row.
        conn1.execute("BEGIN ISOLATION LEVEL READ COMMITTED")
        assert conn1.execute(
            "SELECT bal FROM acct WHERE id = 1 FOR UPDATE"
        ).fetchone() == (100,)

        conn2.execute("BEGIN ISOLATION LEVEL READ COMMITTED")
        sel_res: list[tuple[Any, ...] | None] = []
        sel_err: list[BaseException] = []

        def run_wait_for_update() -> None:
            try:
                sel_res.append(
                    conn2.execute(
                        "SELECT bal FROM acct WHERE id = 1 FOR UPDATE"
                    ).fetchone()
                )
            except BaseException as exc:  # noqa: BLE001
                sel_err.append(exc)

        worker = threading.Thread(target=run_wait_for_update, daemon=True)
        worker.start()
        _wait_for_lock(obs, pid2, granted=False, mode="ExclusiveLock")

        conn1.execute("UPDATE acct SET bal = 105 WHERE id = 1")
        conn1.execute("COMMIT")

        worker.join(timeout=5.0)
        assert not worker.is_alive()
        assert not sel_err, sel_err
        assert sel_res == [(105,)]
        conn2.execute("COMMIT")

        # 2. Concurrent `UPDATE acct SET bal = bal + 10 WHERE id = 1` under
        #    `READ COMMITTED` serializes on the row lock and re-evaluates `SET`
        #    against the newly committed value (`100 -> 110 -> 120`).
        conn1.execute("UPDATE acct SET bal = 100 WHERE id = 1")

        conn1.execute("BEGIN ISOLATION LEVEL READ COMMITTED")
        conn1.execute("UPDATE acct SET bal = bal + 10 WHERE id = 1")

        conn2.execute("BEGIN ISOLATION LEVEL READ COMMITTED")
        upd_err: list[BaseException] = []

        def run_wait_update() -> None:
            try:
                conn2.execute("UPDATE acct SET bal = bal + 10 WHERE id = 1")
            except BaseException as exc:  # noqa: BLE001
                upd_err.append(exc)

        upd_worker = threading.Thread(target=run_wait_update, daemon=True)
        upd_worker.start()
        _wait_for_lock(obs, pid2, granted=False, mode="ExclusiveLock")

        conn1.execute("COMMIT")
        upd_worker.join(timeout=5.0)
        assert not upd_worker.is_alive()
        assert not upd_err, upd_err
        conn2.execute("COMMIT")

        assert obs.execute("SELECT bal FROM acct WHERE id = 1").fetchone() == (120,)


def test_skip_locked_job_queue_across_three_connections(
    server: RockSqlServer,
) -> None:
    """Verify `ORDER BY id LIMIT 1 FOR UPDATE SKIP LOCKED` claims distinct rows."""
    with (
        server.connect(autocommit=True, application_name="job_w1") as c1,
        server.connect(autocommit=True, application_name="job_w2") as c2,
        server.connect(autocommit=True, application_name="job_w3") as c3,
        server.connect(autocommit=True, application_name="job_obs") as obs,
    ):
        c1.execute("CREATE TABLE jobs (id INT PRIMARY KEY, payload TEXT NOT NULL)")
        c1.execute(
            "INSERT INTO jobs VALUES (1, 'task-a'), (2, 'task-b'), (3, 'task-c')"
        )

        # Claim 3 jobs concurrently across 3 live TCP connections with zero
        # overlap and zero blocking.
        for conn in (c1, c2, c3):
            conn.execute("BEGIN")

        barrier = threading.Barrier(3)
        claimed: dict[int, int] = {}
        errors: list[BaseException] = []

        def claim(idx: int, conn: psycopg.Connection[Any]) -> None:
            try:
                barrier.wait(timeout=3.0)
                row = conn.execute(
                    "SELECT id FROM jobs ORDER BY id LIMIT 1 FOR UPDATE SKIP LOCKED"
                ).fetchone()
                assert row is not None
                claimed[idx] = row[0]
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [
            threading.Thread(target=claim, args=(i, conn), daemon=True)
            for i, conn in enumerate((c1, c2, c3))
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
            assert not t.is_alive()

        assert not errors, errors
        assert set(claimed.values()) == {1, 2, 3}
        assert (
            obs.execute(
                "SELECT id FROM jobs ORDER BY id LIMIT 1 FOR UPDATE SKIP LOCKED"
            ).fetchall()
            == []
        )

        lock_rows = obs.execute(
            "SELECT pid, mode, granted FROM pg_catalog.pg_locks "
            "WHERE locktype = 'tuple' ORDER BY pid"
        ).fetchall()
        assert len(lock_rows) == 3
        assert all(
            mode == "ExclusiveLock" and granted for _, mode, granted in lock_rows
        )

        for conn in (c1, c2, c3):
            conn.execute("COMMIT")

        # Also verify 1-row streaming above `kStandardVectorSize` (1024 rows) so
        # `LIMIT 1 FOR UPDATE SKIP LOCKED` does not lock a full 1024-row chunk.
        c1.execute("CREATE TABLE big_jobs (id INT PRIMARY KEY, v INT NOT NULL)")
        values_sql = ", ".join(f"({i}, {i * 10})" for i in range(1, 1101))
        c1.execute(f"INSERT INTO big_jobs VALUES {values_sql}")

        c1.execute("BEGIN")
        assert c1.execute(
            "SELECT id FROM big_jobs ORDER BY id LIMIT 1 FOR UPDATE SKIP LOCKED"
        ).fetchone() == (1,)
        assert obs.execute(
            "SELECT COUNT(*) FROM pg_catalog.pg_locks "
            "WHERE pid = %t AND locktype = 'tuple'",
            (c1.info.backend_pid,),
        ).fetchone() == (1,)
        assert c2.execute(
            "SELECT id FROM big_jobs ORDER BY id LIMIT 1 FOR UPDATE SKIP LOCKED"
        ).fetchone() == (2,)
        c1.execute("COMMIT")


def test_live_tcp_ab_ba_deadlock(server: RockSqlServer) -> None:
    """Verify AB-BA deadlock over live TCP raises `40P01` and survivor commits."""
    with (
        server.connect(autocommit=True, application_name="dl_s1") as c1,
        server.connect(autocommit=True, application_name="dl_s2") as c2,
        server.connect(autocommit=True, application_name="dl_obs") as obs,
    ):
        c1.execute("CREATE TABLE dl (id INT PRIMARY KEY, v INT NOT NULL)")
        c1.execute("INSERT INTO dl VALUES (1, 10), (2, 20)")

        c1.execute("BEGIN ISOLATION LEVEL READ COMMITTED")
        assert c1.execute("SELECT id FROM dl WHERE id = 1 FOR UPDATE").fetchone() == (
            1,
        )

        c2.execute("BEGIN ISOLATION LEVEL READ COMMITTED")
        assert c2.execute("SELECT id FROM dl WHERE id = 2 FOR UPDATE").fetchone() == (
            2,
        )

        # `c1` waits for row 2 held by `c2`.
        c1_err: list[BaseException] = []

        def wait_on_row2() -> None:
            try:
                c1.execute("UPDATE dl SET v = 100 WHERE id = 2")
            except BaseException as exc:  # noqa: BLE001
                c1_err.append(exc)

        t1 = threading.Thread(target=wait_on_row2, daemon=True)
        t1.start()
        _wait_for_lock(obs, c1.info.backend_pid, granted=False, mode="ExclusiveLock")

        # `c2` closes the AB-BA cycle by requesting row 1 held by `c1` -> `40P01`.
        t0 = time.monotonic()
        with pytest.raises(psycopg.errors.DeadlockDetected) as dl_exc:
            c2.execute("UPDATE dl SET v = 200 WHERE id = 1")
        elapsed = time.monotonic() - t0
        assert dl_exc.value.sqlstate == "40P01"
        assert elapsed < 1.0
        assert c2.info.transaction_status == TransactionStatus.INERROR

        # Rolling back `c2` unblocks `c1`, which finishes and commits cleanly.
        c2.execute("ROLLBACK")
        assert c2.info.transaction_status == TransactionStatus.IDLE

        t1.join(timeout=5.0)
        assert not t1.is_alive()
        assert not c1_err, c1_err
        c1.execute("COMMIT")

        assert obs.execute("SELECT id, v FROM dl ORDER BY id").fetchall() == [
            (1, 10),
            (2, 100),
        ]


def test_lock_timeout_and_wire_cancel_interrupt_blocked_waiter(
    server: RockSqlServer,
) -> None:
    """Verify `lock_timeout` (`55P03`) and `conn.cancel()` (`57014`) on row locks."""
    with (
        server.connect(autocommit=True, application_name="lt_holder") as holder,
        server.connect(autocommit=True, application_name="lt_waiter") as waiter,
        server.connect(autocommit=True, application_name="lt_obs") as obs,
    ):
        holder.execute("CREATE TABLE lt (id INT PRIMARY KEY, v INT NOT NULL)")
        holder.execute("INSERT INTO lt VALUES (1, 10)")

        holder.execute("BEGIN")
        assert holder.execute(
            "SELECT id FROM lt WHERE id = 1 FOR UPDATE"
        ).fetchone() == (1,)

        # 1. Live `lock_timeout` (`55P03`) on blocked `FOR UPDATE`.
        waiter.execute("SET lock_timeout = '80ms'")
        waiter.execute("BEGIN")
        t0 = time.monotonic()
        with pytest.raises(psycopg.errors.LockNotAvailable) as lt_exc:
            waiter.execute("SELECT id FROM lt WHERE id = 1 FOR UPDATE")
        elapsed_lt = time.monotonic() - t0
        assert lt_exc.value.sqlstate == "55P03"
        assert elapsed_lt < 1.0
        assert waiter.info.transaction_status == TransactionStatus.INERROR
        waiter.execute("ROLLBACK")
        assert waiter.info.transaction_status == TransactionStatus.IDLE
        assert obs.execute(
            "SELECT COUNT(*) FROM pg_catalog.pg_locks WHERE granted = false"
        ).fetchone() == (0,)

        # 2. Live PostgreSQL v3 `CancelRequest` (`waiter.cancel()`) interrupts
        #    a blocked `FOR UPDATE` waiter (`57014`) and keeps `waiter` healthy.
        waiter.execute("RESET lock_timeout")
        waiter_err: list[BaseException] = []

        def run_blocked_for_update() -> None:
            try:
                waiter.execute("SELECT id FROM lt WHERE id = 1 FOR UPDATE")
            except BaseException as exc:  # noqa: BLE001
                waiter_err.append(exc)

        t_cancel = time.monotonic()
        worker = threading.Thread(target=run_blocked_for_update, daemon=True)
        worker.start()
        _wait_for_lock(
            obs, waiter.info.backend_pid, granted=False, mode="ExclusiveLock"
        )

        waiter.cancel()
        worker.join(timeout=5.0)
        elapsed_cancel = time.monotonic() - t_cancel

        assert not worker.is_alive()
        assert elapsed_cancel < 2.0
        assert len(waiter_err) == 1
        assert isinstance(waiter_err[0], psycopg.errors.QueryCanceled)
        assert waiter_err[0].sqlstate == "57014"

        assert waiter.info.transaction_status == TransactionStatus.IDLE
        assert waiter.execute("SELECT 42").fetchone() == (42,)

        holder.execute("COMMIT")


def test_pg_locks_join_pg_stat_activity_holder_and_waiter(
    server: RockSqlServer,
) -> None:
    """Verify `pg_catalog.pg_locks` joined with `pg_stat_activity` live."""
    with (
        server.connect(autocommit=True, application_name="locks_holder") as holder,
        server.connect(autocommit=True, application_name="locks_waiter") as waiter,
        server.connect(autocommit=True, application_name="locks_obs") as obs,
    ):
        holder.execute("CREATE TABLE t_obs (id INT PRIMARY KEY, v INT NOT NULL)")
        holder.execute("INSERT INTO t_obs VALUES (1, 77)")
        holder_pid = holder.info.backend_pid
        waiter_pid = waiter.info.backend_pid

        holder.execute("BEGIN")
        assert holder.execute(
            "SELECT v FROM t_obs WHERE id = 1 FOR UPDATE"
        ).fetchone() == (77,)

        waiter_res: list[tuple[Any, ...] | None] = []
        waiter_err: list[BaseException] = []

        def run_waiter() -> None:
            try:
                waiter.execute("BEGIN")
                waiter_res.append(
                    waiter.execute(
                        "SELECT v FROM t_obs WHERE id = 1 FOR UPDATE"
                    ).fetchone()
                )
                waiter.execute("COMMIT")
            except BaseException as exc:  # noqa: BLE001
                waiter_err.append(exc)

        worker = threading.Thread(target=run_waiter, daemon=True)
        worker.start()
        _wait_for_lock(obs, waiter_pid, granted=False, mode="ExclusiveLock")

        rows = obs.execute(
            "SELECT l.locktype, c.relname, l.mode, l.granted, "
            "       l.waitstart IS NOT NULL, l.pid, a.application_name, "
            "       a.state, l.database, l.transactionid > 0 "
            "FROM pg_catalog.pg_locks l "
            "JOIN pg_catalog.pg_class c ON l.relation = c.oid "
            "JOIN pg_catalog.pg_stat_activity a ON l.pid = a.pid "
            "WHERE l.locktype = 'tuple' "
            "ORDER BY l.granted DESC, l.pid"
        ).fetchall()

        assert len(rows) == 2
        assert rows[0] == (
            "tuple",
            "t_obs",
            "ExclusiveLock",
            True,
            False,
            holder_pid,
            "locks_holder",
            "idle in transaction",
            16384,
            True,
        )
        assert rows[1] == (
            "tuple",
            "t_obs",
            "ExclusiveLock",
            False,
            True,
            waiter_pid,
            "locks_waiter",
            "active",
            16384,
            True,
        )

        holder.execute("COMMIT")
        worker.join(timeout=5.0)
        assert not worker.is_alive()
        assert not waiter_err, waiter_err
        assert waiter_res == [(77,)]

        assert obs.execute("SELECT COUNT(*) FROM pg_catalog.pg_locks").fetchone() == (
            0,
        )
