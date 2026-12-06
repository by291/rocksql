# =============================================================================
# tests/e2e/test_transactional_ddl.py — Transactional DDL Live E2E
# =============================================================================
#
# Live TCP E2E verification against `rocksql-server` via `psycopg` (psycopg3):
#   1. Transactional `CREATE TABLE` + `INSERT` + `CREATE UNIQUE INDEX` +
#      `COMMIT` (plus `ROLLBACK` cross-connection invisibility &
#      `server.restart()` durability).
#   2. Mixed DDL & DML `SAVEPOINT` / `ROLLBACK TO SAVEPOINT` (including
#      `UPDATE` -> `SAVEPOINT` -> `DROP TABLE` -> `ROLLBACK TO` -> `COMMIT` and
#      `CREATE UNIQUE INDEX` `23505` recovery).
#   3. Dual-connection schema-lock upgrade deadlock (`DeadlockDetected` /
#      `40P01`) AND cross-lock row-vs-schema deadlock (`40P01`).
#   4. Live wire `CancelRequest` (`conn.cancel()` -> `QueryCanceled` / `57014`)
#      interrupting a blocked schema-lock upgrade while `pg_stat_activity`
#      remains observable, PLUS `SERIALIZABLE READ ONLY DEFERRABLE` +
#      concurrent `SERIALIZABLE` DDL both succeeding without deadlock.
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
    query_substring: str | None = None,
    timeout: float = 5.0,
) -> tuple[Any, ...]:
    """Wait until `pg_stat_activity` shows `target_pid` in `expected_state`."""

    def _matches() -> tuple[Any, ...] | None:
        row = observer.execute(
            "SELECT pid, state, query FROM pg_catalog.pg_stat_activity WHERE pid = %t",
            (target_pid,),
        ).fetchone()
        if row is None or row[1] != expected_state:
            return None
        if query_substring is not None and query_substring not in (row[2] or ""):
            return None
        return row

    res = _wait_until(
        _matches,
        timeout=timeout,
        description=f"pid={target_pid} state={expected_state!r}",
    )
    assert res is not None
    return res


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
        description=f"pid={target_pid} lock granted={granted}",
    )


def test_transactional_ddl_commit_rollback_and_restart_durability(
    server: RockSqlServer,
) -> None:
    """Verify transactional DDL commit, rollback invisibility, and restart."""
    with (
        server.connect(autocommit=True, application_name="ddl_writer") as c1,
        server.connect(autocommit=True, application_name="ddl_reader") as c2,
    ):
        # 1. Uncommitted DDL + DML rolled back leaves zero trace on peer `c2`.
        c1.execute("BEGIN")
        assert c1.info.transaction_status == TransactionStatus.INTRANS
        c1.execute("CREATE TABLE rolled_t (id INT PRIMARY KEY, tag TEXT NOT NULL)")
        c1.execute("INSERT INTO rolled_t VALUES (1, 'ephemeral')")
        c1.execute("CREATE UNIQUE INDEX idx_rolled_tag ON rolled_t(tag)")
        assert c1.execute(
            "SELECT id FROM rolled_t WHERE tag = 'ephemeral'"
        ).fetchone() == (1,)
        c1.execute("ROLLBACK")
        assert c1.info.transaction_status == TransactionStatus.IDLE

        with pytest.raises(psycopg.errors.UndefinedTable) as missing_exc:
            c2.execute("SELECT * FROM rolled_t")
        assert missing_exc.value.sqlstate == "42P01"

        # 2. Atomic `CREATE TABLE` + `INSERT` + `CREATE UNIQUE INDEX` + `COMMIT`.
        c1.execute("BEGIN")
        c1.execute(
            "CREATE TABLE orders (id INT PRIMARY KEY, sku TEXT NOT NULL, qty INT)"
        )
        c1.execute("INSERT INTO orders VALUES (1, 'sku-a', 5), (2, 'sku-b', 9)")
        c1.execute("CREATE UNIQUE INDEX idx_orders_sku ON orders(sku)")

        in_txn_plan = "\n".join(
            r[0]
            for r in c1.execute(
                "EXPLAIN SELECT qty FROM orders WHERE sku = 'sku-b'"
            ).fetchall()
        )
        assert "IndexScan" in in_txn_plan, in_txn_plan
        assert "idx_orders_sku" in in_txn_plan, in_txn_plan
        assert c1.execute("SELECT qty FROM orders WHERE sku = 'sku-b'").fetchone() == (
            9,
        )

        c1.execute("INSERT INTO orders VALUES (3, 'sku-c', 12)")
        c1.execute("COMMIT")
        assert c1.info.transaction_status == TransactionStatus.IDLE

        assert c2.execute("SELECT id, sku, qty FROM orders ORDER BY id").fetchall() == [
            (1, "sku-a", 5),
            (2, "sku-b", 9),
            (3, "sku-c", 12),
        ]

    # 3. Full server restart preserves committed DDL + index + rows.
    server.restart()

    with server.connect(autocommit=True, application_name="ddl_post_restart") as c3:
        post_plan = "\n".join(
            r[0]
            for r in c3.execute(
                "EXPLAIN SELECT qty FROM orders WHERE sku = 'sku-c'"
            ).fetchall()
        )
        assert "IndexScan" in post_plan, post_plan
        assert "idx_orders_sku" in post_plan, post_plan
        assert c3.execute("SELECT qty FROM orders WHERE sku = 'sku-c'").fetchone() == (
            12,
        )
        assert c3.execute("SELECT id, sku, qty FROM orders ORDER BY id").fetchall() == [
            (1, "sku-a", 5),
            (2, "sku-b", 9),
            (3, "sku-c", 12),
        ]


def test_transactional_ddl_savepoint_mixed_ddl_and_dml(
    server: RockSqlServer,
) -> None:
    """Verify `SAVEPOINT` / `ROLLBACK TO` across `UPDATE`, `DROP`, and `23505`."""
    with server.connect(autocommit=True, application_name="ddl_sp") as conn:
        conn.execute("CREATE TABLE base_sp (id INT PRIMARY KEY, v INT NOT NULL)")
        conn.execute("INSERT INTO base_sp VALUES (1, 10)")

        # 1. `UPDATE` -> `SAVEPOINT sp1` -> `DROP TABLE` -> `ROLLBACK TO sp1` ->
        #    `COMMIT` preserves the pre-savepoint `UPDATE`.
        conn.execute("BEGIN")
        conn.execute("UPDATE base_sp SET v = 77 WHERE id = 1")
        conn.execute("SAVEPOINT sp1")
        conn.execute("DROP TABLE base_sp")
        conn.execute("ROLLBACK TO SAVEPOINT sp1")
        conn.execute("COMMIT")
        assert conn.execute("SELECT v FROM base_sp WHERE id = 1").fetchone() == (77,)

        # 2. Mixed `CREATE TABLE` + `INSERT` + `SAVEPOINT` + `23505` recovery +
        #    nested `SAVEPOINT sp2` + `DROP TABLE` -> `ROLLBACK TO sp2`.
        conn.execute("BEGIN")
        conn.execute("CREATE TABLE sp_mix (id INT PRIMARY KEY, k INT NOT NULL)")
        conn.execute("INSERT INTO sp_mix VALUES (1, 100)")
        conn.execute("SAVEPOINT sp1")
        conn.execute("INSERT INTO sp_mix VALUES (2, 100)")

        with pytest.raises(psycopg.errors.UniqueViolation) as dup_exc:
            conn.execute("CREATE UNIQUE INDEX idx_sp_mix_k ON sp_mix(k)")
        assert dup_exc.value.sqlstate == "23505"
        assert conn.info.transaction_status == TransactionStatus.INERROR

        conn.execute("ROLLBACK TO SAVEPOINT sp1")
        assert conn.info.transaction_status == TransactionStatus.INTRANS

        conn.execute("INSERT INTO sp_mix VALUES (2, 200)")
        conn.execute("CREATE UNIQUE INDEX idx_sp_mix_k ON sp_mix(k)")
        conn.execute("SAVEPOINT sp2")
        conn.execute("DROP TABLE sp_mix")
        conn.execute("ROLLBACK TO SAVEPOINT sp2")
        conn.execute("RELEASE SAVEPOINT sp1")
        conn.execute("COMMIT")

        assert conn.execute("SELECT id, k FROM sp_mix ORDER BY id").fetchall() == [
            (1, 100),
            (2, 200),
        ]
        with pytest.raises(psycopg.errors.UniqueViolation) as dup_after:
            conn.execute("INSERT INTO sp_mix VALUES (3, 200)")
        assert dup_after.value.sqlstate == "23505"


def test_transactional_ddl_upgrade_and_cross_lock_deadlocks(
    server: RockSqlServer,
) -> None:
    """Verify dual-upgrade (`40P01`) and row-vs-MDL (`40P01`) deadlocks."""
    with (
        server.connect(autocommit=True, application_name="dl_c1") as c1,
        server.connect(autocommit=True, application_name="dl_c2") as c2,
        server.connect(autocommit=True, application_name="dl_obs") as obs,
    ):
        # 1. Dual-connection MDL upgrade deadlock: both hold `RowExclusiveLock`
        #    on `dual_base` via disjoint rows, both attempt
        #    `CREATE INDEX ... ON dual_base` (`ShareRowExclusiveLock`)
        #    concurrently; strictly one gets `40P01` and rolls back while the
        #    other upgrades and commits.
        c1.execute("CREATE TABLE dual_base (id INT PRIMARY KEY, v INT NOT NULL)")
        c1.execute("INSERT INTO dual_base VALUES (1, 10), (2, 20)")

        c1.execute("BEGIN")
        c2.execute("BEGIN")
        c1.execute("UPDATE dual_base SET v = 10 WHERE id = 1")
        c2.execute("UPDATE dual_base SET v = 20 WHERE id = 2")

        barrier = threading.Barrier(2)
        outcomes: dict[int, BaseException | None] = {}

        def run_create_index(
            idx: int, conn: psycopg.Connection[Any], idx_name: str
        ) -> None:
            try:
                barrier.wait(timeout=3.0)
                conn.execute(f"CREATE INDEX {idx_name} ON dual_base (v)")
                outcomes[idx] = None
            except BaseException as exc:  # noqa: BLE001
                outcomes[idx] = exc

        t1 = threading.Thread(
            target=run_create_index, args=(1, c1, "idx_dual_1"), daemon=True
        )
        t2 = threading.Thread(
            target=run_create_index, args=(2, c2, "idx_dual_2"), daemon=True
        )
        t1.start()
        t2.start()

        # Wait deterministically for the loser to fail with `40P01` while the
        # winner stays blocked on the loser's `AccessShareLock`.
        def _one_finished() -> int | None:
            if not t1.is_alive():
                return 1
            if not t2.is_alive():
                return 2
            return None

        loser_idx = _wait_until(
            _one_finished,
            timeout=5.0,
            description="first upgrade deadlock victim",
        )
        loser_conn = c1 if loser_idx == 1 else c2
        winner_conn = c2 if loser_idx == 1 else c1
        winner_thread = t2 if loser_idx == 1 else t1

        loser_exc = outcomes[loser_idx]
        assert isinstance(loser_exc, psycopg.errors.DeadlockDetected), loser_exc
        assert loser_exc.sqlstate == "40P01"
        assert loser_conn.info.transaction_status == TransactionStatus.INERROR

        loser_conn.execute("ROLLBACK")
        assert loser_conn.info.transaction_status == TransactionStatus.IDLE

        winner_thread.join(timeout=5.0)
        assert not winner_thread.is_alive()
        winner_idx = 2 if loser_idx == 1 else 1
        assert outcomes[winner_idx] is None
        winner_conn.execute("COMMIT")

        surviving_idx = "idx_dual_2" if loser_idx == 1 else "idx_dual_1"
        dropped_idx = "idx_dual_1" if loser_idx == 1 else "idx_dual_2"
        obs.execute(f"DROP INDEX {surviving_idx}")
        with pytest.raises(psycopg.errors.UndefinedObject) as missing_idx:
            obs.execute(f"DROP INDEX {dropped_idx}")
        assert missing_idx.value.sqlstate == "42704"

        # 2. Cross-lock `RowLock <-> Table MDL` deadlock (`40P01`).
        c1.execute("CREATE TABLE cross_dl (id INT PRIMARY KEY, v INT NOT NULL)")
        c1.execute("INSERT INTO cross_dl VALUES (1, 10)")

        c1.execute("BEGIN")
        assert c1.execute(
            "SELECT id FROM cross_dl WHERE id = 1 FOR UPDATE"
        ).fetchone() == (1,)

        c2.execute("BEGIN")
        c2_err: list[BaseException] = []

        def run_blocked_update() -> None:
            try:
                c2.execute("UPDATE cross_dl SET v = 88 WHERE id = 1")
            except BaseException as exc:  # noqa: BLE001
                c2_err.append(exc)

        upd_worker = threading.Thread(target=run_blocked_update, daemon=True)
        upd_worker.start()
        _wait_for_lock(obs, c2.info.backend_pid, granted=False, mode="ExclusiveLock")

        t0 = time.monotonic()
        with pytest.raises(psycopg.errors.DeadlockDetected) as cross_exc:
            c1.execute("CREATE INDEX idx_cross_blocked ON cross_dl (v)")
        elapsed = time.monotonic() - t0
        assert cross_exc.value.sqlstate == "40P01"
        assert elapsed < 2.0
        assert c1.info.transaction_status == TransactionStatus.INERROR

        c1.execute("ROLLBACK")
        upd_worker.join(timeout=5.0)
        assert not upd_worker.is_alive()
        assert not c2_err, c2_err
        c2.execute("COMMIT")

        assert obs.execute("SELECT v FROM cross_dl WHERE id = 1").fetchone() == (88,)
        with pytest.raises(psycopg.errors.UndefinedObject) as missing_cross:
            obs.execute("DROP INDEX idx_cross_blocked")
        assert missing_cross.value.sqlstate == "42704"


def test_wire_cancel_blocked_ddl_upgrade_and_deferrable_concurrent_ddl(
    server: RockSqlServer,
) -> None:
    """Verify `conn.cancel()` on blocked MDL upgrade and `DEFERRABLE` + DDL."""
    with (
        server.connect(autocommit=True, application_name="ddl_holder") as holder,
        server.connect(autocommit=True, application_name="ddl_upgrader") as upg,
        server.connect(autocommit=True, application_name="def_reader") as reader,
        server.connect(autocommit=True, application_name="ddl_obs") as obs,
    ):
        holder.execute("CREATE TABLE probe (id INT PRIMARY KEY, v INT NOT NULL)")
        holder.execute("INSERT INTO probe VALUES (1, 10)")

        # 1. Live wire `CancelRequest` (`upg.cancel()` -> `57014`) interrupts
        #    blocked table MDL upgrade (`ShareRowExclusiveLock` behind
        #    `RowExclusiveLock`) while `pg_stat_activity` stays visible.
        holder.execute("BEGIN")
        holder.execute("UPDATE probe SET v = 10 WHERE id = 1")

        upg.execute("BEGIN")
        upg_err: list[BaseException] = []

        def run_blocked_upgrade() -> None:
            try:
                upg.execute("CREATE INDEX idx_canceled_upg ON probe (v)")
            except BaseException as exc:  # noqa: BLE001
                upg_err.append(exc)

        t_cancel = time.monotonic()
        upg_worker = threading.Thread(target=run_blocked_upgrade, daemon=True)
        upg_worker.start()

        row = _wait_for_session_state(
            obs,
            upg.info.backend_pid,
            "active",
            query_substring="idx_canceled_upg",
        )
        assert row[1] == "active"
        _wait_for_lock(
            obs,
            upg.info.backend_pid,
            granted=False,
            mode="ShareRowExclusiveLock",
        )

        upg.cancel()
        upg_worker.join(timeout=5.0)
        elapsed_cancel = time.monotonic() - t_cancel

        assert not upg_worker.is_alive()
        assert elapsed_cancel < 2.0
        assert len(upg_err) == 1
        assert isinstance(upg_err[0], psycopg.errors.QueryCanceled)
        assert upg_err[0].sqlstate == "57014"
        assert upg.info.transaction_status == TransactionStatus.INERROR

        upg.execute("ROLLBACK")
        assert upg.info.transaction_status == TransactionStatus.IDLE
        holder.execute("COMMIT")
        upg.execute("CREATE INDEX idx_canceled_upg ON probe (v)")
        upg.execute("DROP INDEX idx_canceled_upg")
        assert upg.execute("SELECT 42").fetchone() == (42,)

        # 2. `SERIALIZABLE READ ONLY DEFERRABLE` waiting behind an active RW
        #    `SERIALIZABLE` txn MUST NOT deadlock when the RW txn runs DDL
        #    before committing: BOTH succeed cleanly!
        rw = holder
        rw.execute("BEGIN ISOLATION LEVEL SERIALIZABLE")
        assert rw.execute("SELECT v FROM probe WHERE id = 1").fetchone() == (10,)

        reader.execute("BEGIN ISOLATION LEVEL SERIALIZABLE, READ ONLY, DEFERRABLE")
        def_rows: list[tuple[Any, ...] | None] = []
        def_err: list[BaseException] = []

        def run_deferrable() -> None:
            try:
                def_rows.append(
                    reader.execute("SELECT v FROM probe WHERE id = 1").fetchone()
                )
            except BaseException as exc:  # noqa: BLE001
                def_err.append(exc)

        def_worker = threading.Thread(target=run_deferrable, daemon=True)
        def_worker.start()
        _wait_for_session_state(obs, reader.info.backend_pid, "active")
        # Allow the server worker thread to transition from
        # `ScopedStatementActivity` into `SsiManager::AcquireSafeSnapshot`.
        time.sleep(0.05)

        t_ddl = time.monotonic()
        rw.execute("CREATE TABLE ser_live_ddl (id INT PRIMARY KEY, x INT)")
        rw.execute("INSERT INTO ser_live_ddl VALUES (1, 42)")
        rw.execute("COMMIT")

        def_worker.join(timeout=5.0)
        assert not def_worker.is_alive()
        assert time.monotonic() - t_ddl < 2.0
        assert not def_err, def_err
        assert def_rows == [(10,)]
        reader.execute("COMMIT")

        assert obs.execute("SELECT x FROM ser_live_ddl WHERE id = 1").fetchone() == (
            42,
        )
