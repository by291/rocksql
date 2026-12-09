# =============================================================================
# tests/e2e/test_table_mdl.py — Table-Level MDL & Deferred Drop E2E
# =============================================================================
#
# Live TCP E2E verification against `rocksql-server` via `psycopg` (psycopg3):
#   1. `test_table_mdl_zero_head_of_line_blocking_and_pg_locks`:
#      Proves over 3 concurrent TCP connections that a long-running `BEGIN`
#      reading `t1` holds `AccessShareLock` only on `t1` while concurrent
#      `CREATE/DROP TABLE|INDEX` on `t2` and DML on `t3` finish immediately
#      with zero stall, and `pg_catalog.pg_locks` joined with `pg_class`
#      accurately displays `locktype = 'relation'` with `AccessShareLock` and
#      `AccessExclusiveLock`.
#   2. `test_table_mdl_abba_and_cross_layer_deadlocks_over_wire`:
#      Proves live TCP cross-table AB-BA MDL deadlocks (`40P01`) and multi-hop
#      `MDL <-> RowLock` deadlocks (`40P01`) resolve immediately via unified
#      `LockManager` WFG detection with deadlock-free `try/finally` teardown.
#   3. `test_table_mdl_index_visibility_and_deferred_drop_restart_vacuum`:
#      Proves live TCP `CREATE INDEX` `created_commit_ts` snapshot safety
#      (`SeqScan` fallback + Option 1 OCC `40001` for pre-index `REPEATABLE
#      READ` snapshots vs `IndexScan` for fresh snapshots), and deferred `DROP
#      TABLE` surviving `server.stop()` + `server.start()` (`restart`) under
#      active-snapshot watermark gating followed by physical `VACUUM` cleanup.
# =============================================================================

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable, Sequence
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


def _wait_for_relation_lock(
    observer: psycopg.Connection[Any],
    target_pid: int,
    *,
    granted: bool,
    mode: str,
    timeout: float = 5.0,
) -> None:
    """Poll `pg_catalog.pg_locks` until `target_pid` holds/waits on `relation` MDL."""

    def _present() -> bool:
        row = observer.execute(
            "SELECT COUNT(*) FROM pg_catalog.pg_locks "
            "WHERE pid = %t AND locktype = 'relation' "
            "AND granted = %t AND mode = %t",
            (target_pid, granted, mode),
        ).fetchone()
        return row is not None and row[0] > 0

    _wait_until(
        _present,
        timeout=timeout,
        description=f"pid={target_pid} relation lock {mode} granted={granted}",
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
        In `psycopg` 3, `Connection.__exit__` invokes `self.rollback()`, which
        acquires `Connection.lock` — the mutex held by `Cursor.execute()` on
        any blocked worker thread. Sending out-of-band `conn.cancel()` frames,
        rolling back an open holder transaction on a bounded helper thread,
        and falling back to `srv.stop()` guarantees deadlock-free teardown even
        if a test assertion fails mid-wait.
    """
    if not any(t.is_alive() for t in threads):
        return

    if barrier is not None:
        barrier.abort()

    for conn in waiter_conns:
        with contextlib.suppress(Exception):
            conn.cancel()

    for t in threads:
        if t.ident is not None:
            t.join(timeout=1.5)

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

    if any(t.is_alive() for t in threads) or (
        rb_thread is not None and rb_thread.is_alive()
    ):
        srv.stop(timeout=5.0)
        for t in threads:
            if t.ident is not None:
                t.join(timeout=2.0)
        if rb_thread is not None:
            rb_thread.join(timeout=2.0)


def test_table_mdl_zero_head_of_line_blocking_and_pg_locks(
    server: RockSqlServer,
) -> None:
    """Verify disjoint DDL/DML proceed concurrently and `pg_locks` shows relation MDL."""
    with (
        server.connect(autocommit=True, application_name="mdl_c1") as c1,
        server.connect(autocommit=True, application_name="mdl_c2") as c2,
        server.connect(autocommit=True, application_name="mdl_c3") as c3,
        server.connect(autocommit=True, application_name="mdl_obs") as obs,
    ):
        c1.execute("CREATE TABLE t1 (id INT PRIMARY KEY, v INT NOT NULL)")
        c1.execute("INSERT INTO t1 VALUES (1, 100)")
        c1.execute("CREATE TABLE t3 (id INT PRIMARY KEY, v INT NOT NULL)")
        c1.execute("INSERT INTO t3 VALUES (1, 10)")

        # Conn 1 pins `AccessShareLock` ONLY on `t1`.
        c1.execute("BEGIN")
        assert c1.execute("SELECT v FROM t1 WHERE id = 1").fetchone() == (100,)

        rel_locks = obs.execute(
            "SELECT l.locktype, c.relname, l.mode, l.granted "
            "FROM pg_catalog.pg_locks l "
            "JOIN pg_catalog.pg_class c ON l.relation = c.oid "
            "WHERE l.pid = %t",
            (c1.info.backend_pid,),
        ).fetchall()
        assert rel_locks == [("relation", "t1", "AccessShareLock", True)]

        # Conn 2 runs full `CREATE/DROP TABLE|INDEX` lifecycle on `t2` while
        # Conn 3 runs `INSERT`/`SELECT` on `t3` concurrently without stalling.
        start_barrier = threading.Barrier(2)
        errors: list[BaseException] = []
        err_lock = threading.Lock()

        def run_t2_ddl() -> None:
            try:
                start_barrier.wait(timeout=5.0)
                c2.execute("CREATE TABLE t2 (id INT PRIMARY KEY, v INT NOT NULL)")
                c2.execute("INSERT INTO t2 VALUES (1, 10), (2, 20)")
                c2.execute("CREATE INDEX idx_t2_v ON t2 (v)")
                assert c2.execute("SELECT id FROM t2 WHERE v = 20").fetchone() == (2,)
                c2.execute("DROP INDEX idx_t2_v")
                c2.execute("DROP TABLE t2")
            except BaseException as exc:  # noqa: BLE001
                with err_lock:
                    errors.append(exc)

        def run_t3_dml() -> None:
            try:
                start_barrier.wait(timeout=5.0)
                c3.execute("INSERT INTO t3 VALUES (2, 20), (3, 30)")
                assert c3.execute("SELECT SUM(v) FROM t3").fetchone() == (60,)
            except BaseException as exc:  # noqa: BLE001
                with err_lock:
                    errors.append(exc)

        t_ddl = threading.Thread(target=run_t2_ddl, daemon=True)
        t_dml = threading.Thread(target=run_t3_dml, daemon=True)
        t0 = time.monotonic()
        try:
            t_ddl.start()
            t_dml.start()
            t_ddl.join(timeout=5.0)
            t_dml.join(timeout=5.0)
            elapsed = time.monotonic() - t0
            assert not t_ddl.is_alive() and not t_dml.is_alive()
            assert elapsed < 2.0, f"Disjoint DDL/DML stalled ({elapsed:.2f}s)"
            assert not errors, errors
        finally:
            _cleanup_blocked_workers(
                server,
                (t_ddl, t_dml),
                waiter_conns=(c2, c3),
                holder_conn=c1,
                barrier=start_barrier,
            )

        # Now prove same-table `DROP TABLE t1` blocks on `c1`'s `AccessShareLock`
        # and exposes `AccessExclusiveLock` (`granted = False`) in `pg_locks`.
        drop_err: list[BaseException] = []

        def run_blocked_drop() -> None:
            try:
                c2.execute("DROP TABLE t1")
            except BaseException as exc:  # noqa: BLE001
                drop_err.append(exc)

        t_drop = threading.Thread(target=run_blocked_drop, daemon=True)
        try:
            t_drop.start()
            _wait_for_relation_lock(
                obs,
                c2.info.backend_pid,
                granted=False,
                mode="AccessExclusiveLock",
                timeout=5.0,
            )

            joined = obs.execute(
                "SELECT l.pid, l.locktype, c.relname, l.mode, l.granted "
                "FROM pg_catalog.pg_locks l "
                "JOIN pg_catalog.pg_class c ON l.relation = c.oid "
                "WHERE l.locktype = 'relation' AND c.relname = 't1' "
                "ORDER BY l.granted DESC"
            ).fetchall()
            assert joined == [
                (c1.info.backend_pid, "relation", "t1", "AccessShareLock", True),
                (c2.info.backend_pid, "relation", "t1", "AccessExclusiveLock", False),
            ]

            c1.execute("COMMIT")
            t_drop.join(timeout=5.0)
            assert not t_drop.is_alive()
            assert not drop_err, drop_err
        finally:
            _cleanup_blocked_workers(
                server,
                (t_drop,),
                waiter_conns=(c2,),
                holder_conn=c1,
            )

        with pytest.raises(psycopg.errors.UndefinedTable) as gone:
            obs.execute("SELECT * FROM t1")
        assert gone.value.sqlstate == "42P01"
        assert obs.execute("SELECT SUM(v) FROM t3").fetchone() == (60,)
        obs.execute("VACUUM")
        assert obs.execute("SELECT COUNT(*) FROM pg_catalog.pg_locks").fetchone() == (
            0,
        )


def test_table_mdl_abba_and_cross_layer_deadlocks_over_wire(
    server: RockSqlServer,
) -> None:
    """Verify AB-BA MDL (`40P01`) and `MDL <-> RowLock` (`40P01`) deadlocks over TCP."""
    with (
        server.connect(autocommit=True, application_name="dl_c1") as c1,
        server.connect(autocommit=True, application_name="dl_c2") as c2,
        server.connect(autocommit=True, application_name="dl_obs") as obs,
    ):
        c1.execute("CREATE TABLE t1 (id INT PRIMARY KEY, v INT NOT NULL)")
        c1.execute("INSERT INTO t1 VALUES (1, 10)")
        c1.execute("CREATE TABLE t2 (id INT PRIMARY KEY, v INT NOT NULL)")
        c1.execute("INSERT INTO t2 VALUES (1, 20)")

        # ---------------------------------------------------------------------
        # 1. Cross-table AB-BA MDL deadlock: `c1` holds `t1` SHARE and waits on
        #    `t2` EXCLUSIVE; `c2` holds `t2` SHARE and requests `t1` EXCLUSIVE.
        # ---------------------------------------------------------------------
        c1.execute("BEGIN")
        assert c1.execute("SELECT v FROM t1 WHERE id = 1").fetchone() == (10,)
        c2.execute("BEGIN")
        assert c2.execute("SELECT v FROM t2 WHERE id = 1").fetchone() == (20,)

        c1_err: list[BaseException] = []

        def run_c1_drop_t2() -> None:
            try:
                c1.execute("DROP TABLE t2")
            except BaseException as exc:  # noqa: BLE001
                c1_err.append(exc)

        t_abba = threading.Thread(target=run_c1_drop_t2, daemon=True)
        try:
            t_abba.start()
            _wait_for_relation_lock(
                obs,
                c1.info.backend_pid,
                granted=False,
                mode="AccessExclusiveLock",
                timeout=5.0,
            )

            t0 = time.monotonic()
            with pytest.raises(psycopg.errors.DeadlockDetected) as dl_exc:
                c2.execute("DROP TABLE t1")
            assert dl_exc.value.sqlstate == "40P01"
            assert time.monotonic() - t0 < 2.0
            assert c2.info.transaction_status == TransactionStatus.INERROR

            c2.execute("ROLLBACK")
            t_abba.join(timeout=5.0)
            assert not t_abba.is_alive()
            assert not c1_err, c1_err
            c1.execute("COMMIT")
        finally:
            _cleanup_blocked_workers(
                server,
                (t_abba,),
                waiter_conns=(c1,),
                holder_conn=c2,
            )

        assert obs.execute("SELECT v FROM t1 WHERE id = 1").fetchone() == (10,)
        with pytest.raises(psycopg.errors.UndefinedTable):
            obs.execute("SELECT * FROM t2")
        obs.execute("VACUUM")

        # ---------------------------------------------------------------------
        # 2. Multi-hop `MDL <-> RowLock` deadlock: `c1` holds `t1.id=1` row lock
        #    and waits on `t2` EXCLUSIVE MDL behind `c2`'s `t2` SHARE MDL; `c2`
        #    then requests row lock `t1.id=1` -> unified WFG returns `40P01`.
        # ---------------------------------------------------------------------
        c1.execute("CREATE TABLE t2 (id INT PRIMARY KEY, v INT NOT NULL)")
        c1.execute("INSERT INTO t2 VALUES (1, 20)")

        c1.execute("BEGIN")
        assert c1.execute("SELECT v FROM t1 WHERE id = 1 FOR UPDATE").fetchone() == (
            10,
        )
        c2.execute("BEGIN")
        assert c2.execute("SELECT v FROM t2 WHERE id = 1").fetchone() == (20,)

        cross_err: list[BaseException] = []

        def run_c1_mdl_wait() -> None:
            try:
                c1.execute("DROP TABLE t2")
            except BaseException as exc:  # noqa: BLE001
                cross_err.append(exc)

        t_cross = threading.Thread(target=run_c1_mdl_wait, daemon=True)
        try:
            t_cross.start()
            _wait_for_relation_lock(
                obs,
                c1.info.backend_pid,
                granted=False,
                mode="AccessExclusiveLock",
                timeout=5.0,
            )

            t0 = time.monotonic()
            with pytest.raises(psycopg.errors.DeadlockDetected) as cross_dl:
                c2.execute("UPDATE t1 SET v = 99 WHERE id = 1")
            assert cross_dl.value.sqlstate == "40P01"
            assert time.monotonic() - t0 < 2.0
            assert c2.info.transaction_status == TransactionStatus.INERROR

            c2.execute("ROLLBACK")
            t_cross.join(timeout=5.0)
            assert not t_cross.is_alive()
            assert not cross_err, cross_err
            c1.execute("COMMIT")
        finally:
            _cleanup_blocked_workers(
                server,
                (t_cross,),
                waiter_conns=(c1,),
                holder_conn=c2,
            )

        assert obs.execute("SELECT v FROM t1 WHERE id = 1").fetchone() == (10,)
        with pytest.raises(psycopg.errors.UndefinedTable):
            obs.execute("SELECT * FROM t2")
        obs.execute("VACUUM")
        assert obs.execute("SELECT COUNT(*) FROM pg_catalog.pg_locks").fetchone() == (
            0,
        )


def test_table_mdl_index_visibility_and_deferred_drop_restart_vacuum(
    server: RockSqlServer,
) -> None:
    """Verify `created_commit_ts` index fallback and deferred drop restart/VACUUM."""
    # Part 1: Live TCP `CREATE INDEX` `created_commit_ts` `SeqScan` fallback for
    # older `REPEATABLE READ` snapshots vs `IndexScan` for fresh snapshots.
    with (
        server.connect(autocommit=True, application_name="vis_setup") as setup,
        server.connect(autocommit=True, application_name="vis_old") as c_old,
        server.connect(autocommit=True, application_name="vis_old_upd") as c_old_upd,
        server.connect(autocommit=True, application_name="vis_ddl") as c_ddl,
        server.connect(autocommit=True, application_name="vis_new") as c_new,
    ):
        setup.execute("CREATE TABLE t1 (id INT PRIMARY KEY, v INT NOT NULL)")
        setup.execute("INSERT INTO t1 VALUES (1, 100)")
        setup.execute(
            "CREATE TABLE t2 (id INT PRIMARY KEY, v INT NOT NULL, note TEXT NOT NULL)"
        )
        setup.execute("INSERT INTO t2 VALUES (1, 10, 'a'), (2, 20, 'b')")

        c_old.execute("BEGIN ISOLATION LEVEL REPEATABLE READ")
        assert c_old.execute("SELECT v FROM t1 WHERE id = 1").fetchone() == (100,)
        c_old_upd.execute("BEGIN ISOLATION LEVEL REPEATABLE READ")
        assert c_old_upd.execute("SELECT v FROM t1 WHERE id = 1").fetchone() == (100,)

        # Disjoint `CREATE INDEX` on `t2` commits immediately with
        # `created_commit_ts > c_old.read_ts`.
        c_ddl.execute("CREATE INDEX idx_t2_v ON t2 (v)")

        old_plan = "\n".join(
            r[0]
            for r in c_old.execute(
                "EXPLAIN SELECT id, v, note FROM t2 WHERE v = 20"
            ).fetchall()
        )
        assert "SeqScan" in old_plan, old_plan
        assert "IndexScan" not in old_plan, old_plan
        assert c_old.execute("SELECT id, v, note FROM t2 WHERE v = 20").fetchall() == [
            (2, 20, "b")
        ]

        # Under true MVCC catalog snapshots, `c_old` and `c_old_upd` bound `t2`
        # at their pre-`CREATE INDEX` snapshot, so DML writes against `t2` are
        # fenced with `40001` (`SerializationFailure`) rather than silently
        # missing the newly created secondary index.
        with pytest.raises(psycopg.errors.SerializationFailure) as ins_exc:
            c_old.execute("INSERT INTO t2 VALUES (3, 30, 'c')")
        assert ins_exc.value.sqlstate == "40001"
        c_old.execute("ROLLBACK")
        assert c_old.info.transaction_status == TransactionStatus.IDLE

        with pytest.raises(psycopg.errors.SerializationFailure) as occ_exc:
            c_old_upd.execute("UPDATE t2 SET v = 22 WHERE id = 2")
        assert occ_exc.value.sqlstate == "40001"
        c_old_upd.execute("ROLLBACK")
        assert c_old_upd.info.transaction_status == TransactionStatus.IDLE

        # Fresh `c_new` (`read_ts >= created_commit_ts`) maintains `idx_t2_v`
        # on new inserts and serves lookups via `IndexScan`.
        c_new.execute("INSERT INTO t2 VALUES (3, 30, 'c')")
        new_plan = "\n".join(
            r[0]
            for r in c_new.execute(
                "EXPLAIN SELECT id, v, note FROM t2 WHERE v = 20"
            ).fetchall()
        )
        assert "IndexScan" in new_plan, new_plan
        assert "idx_t2_v" in new_plan, new_plan
        assert c_new.execute("SELECT id, v, note FROM t2 WHERE v = 20").fetchall() == [
            (2, 20, "b")
        ]
        assert c_new.execute("SELECT id, v, note FROM t2 WHERE v = 30").fetchall() == [
            (3, 30, "c")
        ]

    # Part 2: Deferred `DROP TABLE` gated by an active snapshot across `VACUUM`,
    # surviving `server.stop()` + `server.start()` (`restart`), and reclaimed by
    # post-restart `VACUUM`.
    with (
        server.connect(autocommit=True, application_name="drop_pin") as c_pin,
        server.connect(autocommit=True, application_name="drop_ddl") as c_ddl,
    ):
        c_ddl.execute("CREATE TABLE t_drop (id INT PRIMARY KEY, v INT NOT NULL)")
        c_ddl.execute("CREATE INDEX idx_t_drop_v ON t_drop (v)")
        c_ddl.execute("INSERT INTO t_drop VALUES (1, 10), (2, 20)")

        c_pin.execute("BEGIN")
        assert c_pin.execute("SELECT v FROM t1 WHERE id = 1").fetchone() == (100,)

        c_ddl.execute("DROP TABLE t_drop")
        with pytest.raises(psycopg.errors.UndefinedTable):
            c_ddl.execute("SELECT * FROM t_drop")

        # `VACUUM` while `c_pin` keeps `OldestActiveReadTs() < drop_ts` must
        # retain the deferred physical drop (`reclaimed_drops=0`).
        vac_gated = c_ddl.execute("VACUUM")
        assert vac_gated.statusmessage == "VACUUM"

    # Restart `rocksql-server` on the same `data_dir` before any safe `VACUUM`
    # runs; verify `reclaimed_drops=0` from the pre-restart run, then reclaim
    # after restart and verify `reclaimed_drops=1`.
    assert server.stop() == 0
    assert "reclaimed_drops=0" in server.stderr_log(), server.stderr_log()

    server.start()
    with server.connect(autocommit=True, application_name="drop_post") as c_post:
        with pytest.raises(psycopg.errors.UndefinedTable) as still_gone:
            c_post.execute("SELECT * FROM t_drop")
        assert still_gone.value.sqlstate == "42P01"

        vac_reclaim = c_post.execute("VACUUM")
        assert vac_reclaim.statusmessage == "VACUUM"

        # Existing tables & secondary indexes survived restart intact, and a
        # fresh `t_drop` can be recreated cleanly with zero stale residue.
        assert c_post.execute("SELECT id, note FROM t2 WHERE v = 20").fetchall() == [
            (2, "b")
        ]
        c_post.execute("CREATE TABLE t_drop (id INT PRIMARY KEY, v INT NOT NULL)")
        c_post.execute("INSERT INTO t_drop VALUES (1, 999)")
        assert c_post.execute("SELECT v FROM t_drop WHERE id = 1").fetchone() == (999,)

    assert server.stop() == 0
    assert "reclaimed_drops=1" in server.stderr_log(), server.stderr_log()
