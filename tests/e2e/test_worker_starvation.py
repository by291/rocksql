# =============================================================================
# tests/e2e/test_worker_starvation.py — Phase 3.2 Worker-Pool Starvation E2E
# =============================================================================
#
# Live TCP E2E verification against `rocksql-server` via `psycopg` (psycopg3)
# proving end-to-end immunity to thread-pool starvation deadlocks across all 4
# synchronous engine wait sites and under full `max_worker_threads` saturation:
#   1. `test_row_lock_starvation_holder_update_and_commit_succeed`:
#      Launches `rocksql-server` with `--worker-threads 2 --max-worker-threads 6`
#      and verifies across BOTH Simple Query and Extended Query (`prepare=True`
#      / parameterized `%t`) that 4 concurrent `IDLE` waiters blocking on
#      `LockManager` (`> worker_threads = 2`) trigger compensation threads so an
#      observer connection still reads `pg_locks` (`granted = false` == 4) and
#      the lock holder completes mid-transaction `UPDATE` + `COMMIT` cleanly
#      (exact final value == `104`, zero lost updates).
#   2. `test_max_worker_threads_saturated_holder_progresses_via_reserved_lane`:
#      Launches `rocksql-server` with `--worker-threads 2 --max-worker-threads 2`
#      (hard general cap = 2). Saturates both general slots with blocked `IDLE`
#      row-lock waiters (plus 2 more queued behind them in `normal_queue_`),
#      verifies the `IN_TXN` holder inspects `pg_locks` (`granted = false` == 2),
#      updates (`+ 50`), and commits via the reserved `Priority::HIGH` lane,
#      producing exact final value == `54` and exiting cleanly on `SIGTERM`.
#   3. `test_pg_sleep_and_schema_lock_and_deferrable_starvation_protection`:
#      Launches `rocksql-server` with `--worker-threads 2 --max-worker-threads 8`
#      and exercises the remaining 3 engine wait sites:
#        - Sub-case A (`pg_sleep`): 2 active `SELECT pg_sleep(10)` sessions
#          occupy both core threads while an `admin` session inspects
#          `pg_stat_activity` via compensation threads and terminates both with
#          `pg_terminate_backend(pid)` (`57P01`).
#        - Sub-case B (`SharedGate` DDL): 2 `CREATE TABLE` connections block all
#          2 core threads waiting for exclusive `schema_lock_` behind Conn 1's
#          open transaction; Conn 1 runs another `SELECT` + `COMMIT` promptly
#          and unblocks both DDLs cleanly.
#        - Sub-case C (`SERIALIZABLE READ ONLY DEFERRABLE`): 2 `DEFERRABLE`
#          readers block all 2 core threads inside `SsiManager::AcquireSafeSnapshot`
#          behind Conn 1's active RW `SERIALIZABLE` txn; Conn 1 commits promptly
#          and unblocks both readers cleanly.
# =============================================================================

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any

import psycopg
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


def _wait_for_ungranted_lock_count(
    conn: psycopg.Connection[Any],
    expected_count: int,
    *,
    use_extended: bool = False,
    timeout: float = 5.0,
) -> None:
    """Poll `pg_catalog.pg_locks` until `granted = false` reaches `expected_count`."""

    def _matches() -> bool:
        if use_extended:
            row = conn.execute(
                "SELECT COUNT(*) FROM pg_catalog.pg_locks WHERE granted = %t",
                (False,),
                prepare=True,
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT COUNT(*) FROM pg_catalog.pg_locks WHERE granted = false"
            ).fetchone()
        return row == (expected_count,)

    _wait_until(
        _matches,
        timeout=timeout,
        description=f"pg_locks ungranted count == {expected_count}",
    )


def _wait_for_active_queries(
    observer: psycopg.Connection[Any],
    expected_substrings: dict[int, str],
    *,
    timeout: float = 5.0,
) -> None:
    """Wait until every `pid` in `expected_substrings` is active on that query."""

    def _all_active() -> bool:
        rows = observer.execute(
            "SELECT pid, state, query FROM pg_catalog.pg_stat_activity"
        ).fetchall()
        by_pid = {pid: (state, query or "") for pid, state, query in rows}
        for pid, substr in expected_substrings.items():
            entry = by_pid.get(pid)
            if entry is None or entry[0] != "active" or substr not in entry[1]:
                return False
        return True

    _wait_until(
        _all_active,
        timeout=timeout,
        description=f"active queries {expected_substrings}",
    )


def _wait_for_session_absent(
    observer: psycopg.Connection[Any],
    target_pid: int,
    *,
    timeout: float = 5.0,
) -> None:
    """Wait until `target_pid` is no longer listed in `pg_stat_activity`."""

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


def _cleanup_blocked_workers(
    srv: RockSqlServer,
    threads: Sequence[threading.Thread],
    *,
    waiter_conns: Sequence[psycopg.Connection[Any]] = (),
    holder_conn: psycopg.Connection[Any] | None = None,
    barrier: threading.Barrier | None = None,
) -> None:
    """Unwind blocked worker threads and connections before `with` blocks exit.

    Why this is required on failure paths:
        In `psycopg` 3, `Connection.__exit__` invokes `self.rollback()` when an
        exception unwinds a `with` block, and `rollback()` acquires
        `Connection.lock` — the exact mutex held by `Cursor.execute()` inside
        blocked worker threads. Because Python exits `with (...)` connections in
        reverse order (waiters before `holder`/`c1`), unwinding while waiters
        are still blocked would deadlock pytest indefinitely on `waiter.lock`.
        Cancelling waiters out-of-band via `conn.cancel()` (which does not
        acquire `Connection.lock`), rolling back an open holder transaction on
        a bounded helper thread if needed, joining all threads, and falling back
        to `srv.stop()` guarantees fast, deadlock-free teardown on any failure.
    """
    if not any(t.is_alive() for t in threads):
        return

    if barrier is not None:
        barrier.abort()

    # 1. Send out-of-band PG v3 `CancelRequest` frames (`conn.cancel()` never
    #    acquires `Connection.lock`) so blocked waiters unwind with `57014`.
    for conn in waiter_conns:
        with contextlib.suppress(Exception):
            conn.cancel()

    for t in threads:
        if t.ident is not None:
            t.join(timeout=1.5)

    # 2. If any waiter missed `CancelRequest` before entering its engine wait,
    #    roll back an open `holder_conn` transaction from a bounded helper
    #    thread so the main thread never hangs if `HIGH` lane itself stalled.
    rb_thread: threading.Thread | None = None
    if (
        any(t.is_alive() for t in threads)
        and holder_conn is not None
        and not holder_conn.closed
        and holder_conn.info.transaction_status
        in (TransactionStatus.INTRANS, TransactionStatus.INERROR)
    ):

        def _rollback_holder(conn: psycopg.Connection[Any]) -> None:
            with contextlib.suppress(Exception):
                conn.rollback()

        rb_thread = threading.Thread(
            target=_rollback_holder, args=(holder_conn,), daemon=True
        )
        rb_thread.start()
        rb_thread.join(timeout=1.5)
        for t in threads:
            if t.ident is not None:
                t.join(timeout=1.5)

    # 3. Last-resort fallback: stop the server (`SIGTERM` -> `SIGKILL`) to sever
    #    all client TCP sockets so stuck worker threads and `Connection.__exit__`
    #    unwind immediately instead of hanging pytest.
    if any(t.is_alive() for t in threads) or (
        rb_thread is not None and rb_thread.is_alive()
    ):
        srv.stop(timeout=5.0)
        for t in threads:
            if t.ident is not None:
                t.join(timeout=2.0)
        if rb_thread is not None:
            rb_thread.join(timeout=2.0)


def test_row_lock_starvation_holder_update_and_commit_succeed(
    server_factory: Callable[..., RockSqlServer],
) -> None:
    """Verify compensation threads prevent row-lock starvation across Simple & Extended."""
    srv = server_factory("--worker-threads", "2", "--max-worker-threads", "6")

    startup_logs = srv.stderr_log()
    assert "worker_threads=2" in startup_logs, startup_logs
    assert "max_worker_threads=6" in startup_logs, startup_logs

    with srv.connect(autocommit=True, application_name="starve_setup") as setup:
        setup.execute("CREATE TABLE items (id INT PRIMARY KEY, v INT NOT NULL)")
        setup.execute("INSERT INTO items VALUES (1, 0)")

    # Exercise BOTH PostgreSQL v3 Simple Query ('Q') and Extended Query
    # (`Parse`/`Bind`/`Execute` via `prepare=True` and `%t` text parameters).
    for mode in ("simple", "extended"):
        use_extended = mode == "extended"

        with (
            srv.connect(autocommit=True, application_name=f"{mode}_holder") as holder,
            srv.connect(autocommit=True, application_name=f"{mode}_obs") as obs,
            srv.connect(autocommit=True, application_name=f"{mode}_w0") as w0,
            srv.connect(autocommit=True, application_name=f"{mode}_w1") as w1,
            srv.connect(autocommit=True, application_name=f"{mode}_w2") as w2,
            srv.connect(autocommit=True, application_name=f"{mode}_w3") as w3,
        ):
            waiters = (w0, w1, w2, w3)
            obs.execute("UPDATE items SET v = 0 WHERE id = 1")

            # RockSQL defaults to `REPEATABLE READ` (which raises `40001` on
            # concurrent write-write conflicts). Switching waiters to session-
            # default `READ COMMITTED` while keeping them `IDLE` (`autocommit`)
            # guarantees two things simultaneously:
            #   1. Their `UPDATE`s dispatch at `Priority::NORMAL`, so they can
            #      never use `reserved_high_threads` and MUST trigger general
            #      compensation spawns beyond `worker_threads = 2`.
            #   2. After `holder` commits `+ 100`, all 4 waiters wake up and
            #      re-evaluate `v = v + 1` sequentially via EvalPlanQual (EPQ).
            for w in waiters:
                w.execute(
                    "SET SESSION CHARACTERISTICS AS "
                    "TRANSACTION ISOLATION LEVEL READ COMMITTED"
                )
                assert w.info.transaction_status == TransactionStatus.IDLE

            # Conn 1 acquires the exclusive row lock on `(items, id=1)` first.
            holder.execute("BEGIN")
            assert holder.info.transaction_status == TransactionStatus.INTRANS
            if use_extended:
                row = holder.execute(
                    "SELECT v FROM items WHERE id = %t FOR UPDATE",
                    (1,),
                    prepare=True,
                ).fetchone()
            else:
                row = holder.execute(
                    "SELECT v FROM items WHERE id = 1 FOR UPDATE"
                ).fetchone()
            assert row == (0,)

            # Launch 4 concurrent waiters (> `worker_threads = 2`). On a fixed
            # 2-thread pool, waiters 0 and 1 would wedge both worker threads
            # inside `LockManager::Acquire`, starving waiters 2 & 3, the
            # `obs` `pg_locks` probe, AND `holder`'s mid-txn `UPDATE`/`COMMIT`.
            start_barrier = threading.Barrier(len(waiters))
            errors: list[BaseException] = []
            err_lock = threading.Lock()

            def run_waiter(
                conn: psycopg.Connection[Any],
                barrier: threading.Barrier,
                extended: bool,
                err_out: list[BaseException],
                lock: threading.Lock,
            ) -> None:
                try:
                    barrier.wait(timeout=5.0)
                    if extended:
                        conn.execute(
                            "UPDATE items SET v = v + %t WHERE id = %t",
                            (1, 1),
                            prepare=True,
                        )
                    else:
                        conn.execute("UPDATE items SET v = v + 1 WHERE id = 1")
                except BaseException as exc:  # noqa: BLE001
                    with lock:
                        err_out.append(exc)

            threads = [
                threading.Thread(
                    target=run_waiter,
                    args=(w, start_barrier, use_extended, errors, err_lock),
                    daemon=True,
                )
                for w in waiters
            ]
            try:
                for t in threads:
                    t.start()

                # Deterministically wait on a separate `IDLE` observer (`obs`)
                # until all 4 waiters hold ungranted lock requests in `pg_locks`.
                # Reaching `4` here already proves elastic compensation threads
                # expanded the general pool past `worker_threads = 2` so `obs`
                # still had an unblocked compute thread to serve this query.
                _wait_for_ungranted_lock_count(
                    obs, expected_count=4, use_extended=use_extended, timeout=5.0
                )

                # `holder` must complete its mid-transaction `UPDATE` (+ 100) and
                # `COMMIT` promptly while all 4 waiter threads remain blocked.
                t0 = time.monotonic()
                if use_extended:
                    holder.execute(
                        "UPDATE items SET v = v + %t WHERE id = %t",
                        (100, 1),
                        prepare=True,
                    )
                    holder.execute("COMMIT", prepare=True)
                else:
                    holder.execute("UPDATE items SET v = v + 100 WHERE id = 1")
                    holder.execute("COMMIT")
                elapsed = time.monotonic() - t0
                assert elapsed < 2.0, (
                    f"{mode} holder UPDATE+COMMIT stalled ({elapsed:.2f}s)"
                )
                assert holder.info.transaction_status == TransactionStatus.IDLE

                for t in threads:
                    t.join(timeout=10.0)
                    assert not t.is_alive(), f"{mode} waiter thread timed out"
                assert not errors, errors
            finally:
                _cleanup_blocked_workers(
                    srv,
                    threads,
                    waiter_conns=waiters,
                    holder_conn=holder,
                    barrier=start_barrier,
                )

            # Exact `0 + 100 + 4 * 1 == 104` proves zero lost updates across all
            # 4 serialized EPQ wakeups, and zero lingering row locks.
            if use_extended:
                final_row = obs.execute(
                    "SELECT v FROM items WHERE id = %t",
                    (1,),
                    prepare=True,
                ).fetchone()
            else:
                final_row = obs.execute("SELECT v FROM items WHERE id = 1").fetchone()
            assert final_row == (104,)
            assert obs.execute(
                "SELECT COUNT(*) FROM pg_catalog.pg_locks"
            ).fetchone() == (0,)


def test_max_worker_threads_saturated_holder_progresses_via_reserved_lane(
    server_factory: Callable[..., RockSqlServer],
) -> None:
    """Verify `IN_TXN` holder beats hard `max_worker_threads=2` `IDLE` saturation."""
    srv = server_factory("--worker-threads", "2", "--max-worker-threads", "2")

    startup_logs = srv.stderr_log()
    assert "worker_threads=2" in startup_logs, startup_logs
    assert "max_worker_threads=2" in startup_logs, startup_logs

    with (
        srv.connect(autocommit=True, application_name="cap_holder") as holder,
        srv.connect(autocommit=True, application_name="cap_w0") as w0,
        srv.connect(autocommit=True, application_name="cap_w1") as w1,
        srv.connect(autocommit=True, application_name="cap_w2") as w2,
        srv.connect(autocommit=True, application_name="cap_w3") as w3,
    ):
        holder.execute("CREATE TABLE items (id INT PRIMARY KEY, v INT NOT NULL)")
        holder.execute("INSERT INTO items VALUES (1, 0)")

        waiters = (w0, w1, w2, w3)
        for w in waiters:
            # Keep every waiter `IDLE` (`Priority::NORMAL`) while switching its
            # isolation mode to `READ COMMITTED` so EPQ applies `+ 1` cleanly
            # once `holder` commits `+ 50`.
            w.execute(
                "SET SESSION CHARACTERISTICS AS "
                "TRANSACTION ISOLATION LEVEL READ COMMITTED"
            )
            assert w.info.transaction_status == TransactionStatus.IDLE

        # Conn 1 enters `IN_TXN` and locks row `id = 1`. Because `holder` is now
        # `IN_TXN`, every subsequent Conn 1 request dispatches at
        # `Priority::HIGH` and can spill onto lazily spawned
        # `reserved_high_threads` even when all general threads hit the hard cap.
        holder.execute("BEGIN")
        assert holder.info.transaction_status == TransactionStatus.INTRANS
        assert holder.execute(
            "SELECT v FROM items WHERE id = 1 FOR UPDATE"
        ).fetchone() == (0,)

        # Launch 4 concurrent `IDLE` updates. Two consume BOTH general threads
        # (`max_worker_threads = 2`) blocking on `LockManager`; no compensation
        # threads can spawn past 2, so the remaining two `IDLE` updates sit
        # queued in `normal_queue_` behind them.
        start_barrier = threading.Barrier(len(waiters))
        errors: list[BaseException] = []
        err_lock = threading.Lock()

        def run_idle_waiter(conn: psycopg.Connection[Any]) -> None:
            try:
                start_barrier.wait(timeout=5.0)
                conn.execute("UPDATE items SET v = v + 1 WHERE id = 1")
            except BaseException as exc:  # noqa: BLE001
                with err_lock:
                    errors.append(exc)

        threads = [
            threading.Thread(target=run_idle_waiter, args=(w,), daemon=True)
            for w in waiters
        ]
        try:
            for t in threads:
                t.start()

            # Poll `pg_locks` from `holder` itself (`IN_TXN` -> `Priority::HIGH`
            # reserved lane!). An `IDLE` observer connection would queue behind the
            # saturated general threads, whereas `holder` proves both that all
            # `max_worker_threads = 2` general slots are blocked (`granted = false`
            # count == 2) AND that `Priority::HIGH` executes immediately anyway.
            _wait_for_ungranted_lock_count(
                holder, expected_count=2, use_extended=False, timeout=5.0
            )

            # Execute `holder`'s mid-transaction `UPDATE` (+ 50) and `COMMIT` via
            # the reserved `HIGH` lane, releasing the lock and draining all waiters.
            t0 = time.monotonic()
            holder.execute("UPDATE items SET v = v + 50 WHERE id = 1")
            holder.execute("COMMIT")
            elapsed = time.monotonic() - t0
            assert elapsed < 2.0, (
                f"Reserved-lane holder UPDATE+COMMIT stalled ({elapsed:.2f}s)"
            )
            assert holder.info.transaction_status == TransactionStatus.IDLE

            for t in threads:
                t.join(timeout=10.0)
                assert not t.is_alive(), "IDLE waiter thread timed out after COMMIT"
            assert not errors, errors
        finally:
            _cleanup_blocked_workers(
                srv,
                threads,
                waiter_conns=waiters,
                holder_conn=holder,
                barrier=start_barrier,
            )

        assert holder.execute("SELECT v FROM items WHERE id = 1").fetchone() == (54,)
        assert holder.execute(
            "SELECT COUNT(*) FROM pg_catalog.pg_locks"
        ).fetchone() == (0,)

    # Confirm `rocksql-server` stops cleanly with exit code 0 on `SIGTERM` after
    # spawning and retiring/joining reserved-lane threads.
    exit_code = srv.stop(timeout=10.0)
    assert exit_code == 0, f"Expected clean SIGTERM exit 0, got {exit_code}"


def test_pg_sleep_and_schema_lock_and_deferrable_starvation_protection(
    server_factory: Callable[..., RockSqlServer],
) -> None:
    """Verify starvation immunity across `pg_sleep`, `SharedGate` DDL, and `DEFERRABLE`."""
    srv = server_factory("--worker-threads", "2", "--max-worker-threads", "8")

    startup_logs = srv.stderr_log()
    assert "worker_threads=2" in startup_logs, startup_logs
    assert "max_worker_threads=8" in startup_logs, startup_logs

    with srv.connect(autocommit=True, application_name="w3_setup") as setup:
        setup.execute("CREATE TABLE items (id INT PRIMARY KEY, v INT NOT NULL)")
        setup.execute("INSERT INTO items VALUES (1, 10)")

    # -------------------------------------------------------------------------
    # Sub-case A (`pg_sleep`): 2 sleeping queries occupy both core threads
    # (`SessionActivity::SleepUntilInterruptible`), while compensation threads
    # let `admin` query `pg_stat_activity` and call `pg_terminate_backend`.
    # -------------------------------------------------------------------------
    with (
        srv.connect(autocommit=True, application_name="sleep_1") as sleep_1,
        srv.connect(autocommit=True, application_name="sleep_2") as sleep_2,
        srv.connect(autocommit=True, application_name="sleep_admin") as admin,
    ):
        pid1 = sleep_1.info.backend_pid
        pid2 = sleep_2.info.backend_pid
        sleep_errors: dict[int, BaseException] = {}
        err_lock = threading.Lock()

        def run_sleep(idx: int, conn: psycopg.Connection[Any]) -> None:
            try:
                conn.execute("SELECT pg_sleep(10)")
            except BaseException as exc:  # noqa: BLE001
                with err_lock:
                    sleep_errors[idx] = exc

        t_sleep_start = time.monotonic()
        t_s1 = threading.Thread(target=run_sleep, args=(1, sleep_1), daemon=True)
        t_s2 = threading.Thread(target=run_sleep, args=(2, sleep_2), daemon=True)
        try:
            t_s1.start()
            t_s2.start()

            # Without `ScopedBlockingWait` around `SleepUntilInterruptible`, these
            # two `pg_sleep(10)` calls would consume all `worker_threads = 2` and
            # wedge `admin` for the full 10 seconds before `pg_stat_activity` or
            # `pg_terminate_backend` could ever run.
            _wait_for_active_queries(
                admin,
                {pid1: "pg_sleep", pid2: "pg_sleep"},
                timeout=5.0,
            )

            assert admin.execute(
                "SELECT pg_terminate_backend(%t)", (pid1,)
            ).fetchone() == (True,)
            assert admin.execute(
                "SELECT pg_terminate_backend(%t)", (pid2,)
            ).fetchone() == (True,)

            t_s1.join(timeout=5.0)
            t_s2.join(timeout=5.0)
            sleep_elapsed = time.monotonic() - t_sleep_start
            assert not t_s1.is_alive() and not t_s2.is_alive()
            assert sleep_elapsed < 3.0, (
                f"Terminated pg_sleep took too long to unwind ({sleep_elapsed:.2f}s)"
            )
        finally:
            _cleanup_blocked_workers(
                srv,
                (t_s1, t_s2),
                waiter_conns=(sleep_1, sleep_2),
            )

        assert set(sleep_errors.keys()) == {1, 2}, sleep_errors
        for idx in (1, 2):
            exc = sleep_errors[idx]
            assert isinstance(exc, psycopg.errors.AdminShutdown), exc
            assert exc.sqlstate == "57P01"

        _wait_for_session_absent(admin, pid1, timeout=5.0)
        _wait_for_session_absent(admin, pid2, timeout=5.0)

    # -------------------------------------------------------------------------
    # Sub-case B (`SharedGate` DDL starvation): 2 `CREATE TABLE` waiters block
    # both core threads on exclusive `schema_lock_` behind Conn 1's shared
    # hold. Conn 1's `IN_TXN` `SELECT` + `COMMIT` still complete immediately
    # (reusing `txn_schema_lock_` on compensation/reserved threads) and unblock
    # both DDL statements cleanly.
    # -------------------------------------------------------------------------
    with (
        srv.connect(autocommit=True, application_name="ddl_holder") as c1,
        srv.connect(autocommit=True, application_name="ddl_w1") as c2,
        srv.connect(autocommit=True, application_name="ddl_w2") as c3,
        srv.connect(autocommit=True, application_name="ddl_obs") as obs,
    ):
        c1.execute("BEGIN")
        assert c1.execute("SELECT * FROM items").fetchall() == [(1, 10)]

        ddl_errors: list[BaseException] = []
        ddl_lock = threading.Lock()

        def run_ddl(conn: psycopg.Connection[Any], sql: str) -> None:
            try:
                conn.execute(sql)
            except BaseException as exc:  # noqa: BLE001
                with ddl_lock:
                    ddl_errors.append(exc)

        t_d1 = threading.Thread(
            target=run_ddl,
            args=(c2, "CREATE TABLE ddl_waiter_1 (id INT PRIMARY KEY)"),
            daemon=True,
        )
        t_d2 = threading.Thread(
            target=run_ddl,
            args=(c3, "CREATE TABLE ddl_waiter_2 (id INT PRIMARY KEY)"),
            daemon=True,
        )
        try:
            t_d1.start()
            t_d2.start()

            # `pg_catalog.pg_stat_activity` is lock-free (`IsLockFreeAdminSelect`)
            # so `obs` skips `SharedGate`'s `waiting_writers` queue and runs on a
            # compensation thread while `c2` & `c3` hold both core worker threads.
            _wait_for_active_queries(
                obs,
                {
                    c2.info.backend_pid: "ddl_waiter_1",
                    c3.info.backend_pid: "ddl_waiter_2",
                },
                timeout=5.0,
            )
            # Allow both worker threads to step from `ScopedStatementActivity`
            # into `SharedGate::LockExclusiveInterruptible` before `c1` commits.
            time.sleep(0.05)

            t_ddl_unblock = time.monotonic()
            assert c1.execute("SELECT v FROM items WHERE id = 1").fetchone() == (10,)
            c1.execute("COMMIT")
            ddl_elapsed = time.monotonic() - t_ddl_unblock
            assert ddl_elapsed < 2.0, (
                f"Holder SELECT+COMMIT stalled behind blocked DDLs ({ddl_elapsed:.2f}s)"
            )

            t_d1.join(timeout=5.0)
            t_d2.join(timeout=5.0)
            assert not t_d1.is_alive() and not t_d2.is_alive()
            assert not ddl_errors, ddl_errors
        finally:
            _cleanup_blocked_workers(
                srv,
                (t_d1, t_d2),
                waiter_conns=(c2, c3),
                holder_conn=c1,
            )

        obs.execute("INSERT INTO ddl_waiter_1 VALUES (1)")
        obs.execute("INSERT INTO ddl_waiter_2 VALUES (2)")
        assert obs.execute("SELECT id FROM ddl_waiter_1").fetchone() == (1,)
        assert obs.execute("SELECT id FROM ddl_waiter_2").fetchone() == (2,)

    # -------------------------------------------------------------------------
    # Sub-case C (`SERIALIZABLE READ ONLY DEFERRABLE` safe-snapshot starvation):
    # Conn 1 opens an active RW `SERIALIZABLE` txn while Conn 2 & Conn 3 block
    # both core threads inside `SsiManager::AcquireSafeSnapshot`. Conn 1's
    # `COMMIT` runs immediately via compensation/reserved threads and unblocks
    # both `DEFERRABLE` readers cleanly.
    # -------------------------------------------------------------------------
    with (
        srv.connect(autocommit=True, application_name="def_rw") as c1,
        srv.connect(autocommit=True, application_name="def_r1") as c2,
        srv.connect(autocommit=True, application_name="def_r2") as c3,
        srv.connect(autocommit=True, application_name="def_obs") as obs,
    ):
        c1.execute("BEGIN ISOLATION LEVEL SERIALIZABLE")
        c1.execute("UPDATE items SET v = v + 1 WHERE id = 1")

        c2.execute("BEGIN ISOLATION LEVEL SERIALIZABLE READ ONLY DEFERRABLE")
        c3.execute("BEGIN ISOLATION LEVEL SERIALIZABLE READ ONLY DEFERRABLE")
        assert c2.execute("SHOW transaction_deferrable").fetchone() == ("on",)
        assert c3.execute("SHOW transaction_deferrable").fetchone() == ("on",)

        def_results: dict[int, tuple[Any, ...] | None] = {}
        def_errors: list[BaseException] = []
        def_lock = threading.Lock()

        def run_deferrable_reader(idx: int, conn: psycopg.Connection[Any]) -> None:
            try:
                row = conn.execute("SELECT v FROM items WHERE id = 1").fetchone()
                with def_lock:
                    def_results[idx] = row
            except BaseException as exc:  # noqa: BLE001
                with def_lock:
                    def_errors.append(exc)

        t_r1 = threading.Thread(target=run_deferrable_reader, args=(1, c2), daemon=True)
        t_r2 = threading.Thread(target=run_deferrable_reader, args=(2, c3), daemon=True)
        try:
            t_r1.start()
            t_r2.start()

            _wait_for_active_queries(
                obs,
                {
                    c2.info.backend_pid: "SELECT v FROM items WHERE id = 1",
                    c3.info.backend_pid: "SELECT v FROM items WHERE id = 1",
                },
                timeout=5.0,
            )
            # Allow both reader worker threads to enter
            # `SsiManager::AcquireSafeSnapshot`.
            time.sleep(0.05)

            t_def_unblock = time.monotonic()
            c1.execute("COMMIT")
            def_elapsed = time.monotonic() - t_def_unblock
            assert def_elapsed < 2.0, (
                f"SERIALIZABLE RW COMMIT stalled behind DEFERRABLE readers "
                f"({def_elapsed:.2f}s)"
            )

            t_r1.join(timeout=5.0)
            t_r2.join(timeout=5.0)
            assert not t_r1.is_alive() and not t_r2.is_alive()
            assert not def_errors, def_errors
        finally:
            _cleanup_blocked_workers(
                srv,
                (t_r1, t_r2),
                waiter_conns=(c2, c3),
                holder_conn=c1,
            )

        # `c1` committed with zero outgoing `rw-conflicts`, so both `DEFERRABLE`
        # readers keep their pre-commit safe snapshot (`v == 10`) while new
        # transactions after `c1` commit observe `v == 11`.
        assert def_results == {1: (10,), 2: (10,)}
        c2.execute("COMMIT")
        c3.execute("COMMIT")

        assert obs.execute("SELECT v FROM items WHERE id = 1").fetchone() == (11,)
        assert obs.execute("SELECT COUNT(*) FROM pg_catalog.pg_locks").fetchone() == (
            0,
        )
