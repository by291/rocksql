# =============================================================================
# tests/e2e/test_group_commit.py — Phase 3.1 Group Commit Live TCP E2E
# =============================================================================
#
# Live TCP E2E verification against `rocksql-server` via `psycopg` (psycopg3):
#   1. `test_group_commit_sync_wal_concurrent_writes_and_restart`:
#      Spawns `rocksql-server` with `--sync-wal=true --group-commit-delay-us=2000
#      --group-commit-max-batch-size=32`, drives 8 concurrent TCP clients doing
#      disjoint writes and hot-row balance transfers across `READ COMMITTED` and
#      `REPEATABLE READ`, restarts the server on the same `data_dir`, and checks
#      exact row count, balance sum conservation, and crash-safe durability.
#   2. `test_group_commit_serializable_write_skew_over_wire`:
#      Spawns `rocksql-server` with `--sync-wal=true --group-commit-delay-us=5000`,
#      aligns two `SERIALIZABLE` TCP connections on a `threading.Barrier` right
#      before `COMMIT`, and verifies strictly one commits while the other fails
#      with `SerializationFailure` (`40001`), preserving the write-skew
#      invariant across server restart.
# =============================================================================

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

import psycopg
from conftest import RockSqlServer
from psycopg.pq import TransactionStatus


def test_group_commit_sync_wal_concurrent_writes_and_restart(
    server_factory: Callable[..., RockSqlServer],
) -> None:
    """Verify sync_wal=true group-commit concurrent writes and restart durability."""
    srv = server_factory(
        "--sync-wal=true",
        "--group-commit-delay-us=2000",
        "--group-commit-max-batch-size=32",
    )

    startup_logs = srv.stderr_log()
    assert "sync_wal=true" in startup_logs, startup_logs
    assert "group_commit_delay_us=2000" in startup_logs, startup_logs
    assert "group_commit_max_batch_size=32" in startup_logs, startup_logs

    num_workers = 8
    txns_per_worker = 10
    total_rows = num_workers * txns_per_worker
    rc_workers = 4
    expected_hot_hits = rc_workers * txns_per_worker
    expected_val_sum = sum((i * 10) for i in range(1, total_rows + 1))

    with srv.connect(autocommit=True, application_name="gc_setup") as setup:
        setup.execute(
            "CREATE TABLE gc_items ("
            "id INT PRIMARY KEY, worker INT NOT NULL, val INT NOT NULL)"
        )
        setup.execute("CREATE TABLE accounts (id INT PRIMARY KEY, bal INT NOT NULL)")
        setup.execute(
            "INSERT INTO accounts VALUES (1, 1000), (2, 1000), (3, 1000), (4, 1000)"
        )
        setup.execute(
            "CREATE TABLE hot_counter (id INT PRIMARY KEY, hits INT NOT NULL)"
        )
        setup.execute("INSERT INTO hot_counter VALUES (1, 0)")

    # Align the start of the worker burst so all 8 TCP connections enter the
    # `group_commit_delay_us=2000` pipeline together. Canonical `(lo < hi)`
    # account lock ordering eliminates AB-BA deadlocks while keeping hot-row
    # lock contention and `REPEATABLE READ` `40001` retries active.
    start_barrier = threading.Barrier(num_workers)
    rr_overlap_barrier = threading.Barrier(num_workers - rc_workers)
    errors: list[str] = []
    err_lock = threading.Lock()
    rr_aborts = 0

    def run_worker(worker_id: int) -> None:
        nonlocal rr_aborts
        is_rc = worker_id < rc_workers
        begin_sql = (
            "BEGIN ISOLATION LEVEL READ COMMITTED"
            if is_rc
            else "BEGIN ISOLATION LEVEL REPEATABLE READ"
        )
        try:
            with srv.connect(
                autocommit=True, application_name=f"gc_worker_{worker_id}"
            ) as conn:
                start_barrier.wait(timeout=10.0)
                first_rr_attempt = not is_rc
                for step in range(txns_per_worker):
                    row_id = worker_id * txns_per_worker + step + 1
                    row_val = row_id * 10
                    src = (worker_id + step) % 4 + 1
                    dst = (worker_id + step + 1) % 4 + 1
                    lo = min(src, dst)
                    hi = max(src, dst)
                    delta_lo = -10 if lo == src else 10
                    delta_hi = -delta_lo

                    while True:
                        conn.execute(begin_sql)
                        # Align all 4 REPEATABLE READ connections right after
                        # BEGIN on step 0 so their snapshots are guaranteed to
                        # overlap on accounts (1..4), exercising 40001 retries.
                        if first_rr_attempt:
                            first_rr_attempt = False
                            rr_overlap_barrier.wait(timeout=10.0)
                        try:
                            conn.execute(
                                "INSERT INTO gc_items VALUES (%t, %t, %t)",
                                (row_id, worker_id, row_val),
                            )
                            conn.execute(
                                "UPDATE accounts SET bal = bal + (%t) WHERE id = %t",
                                (delta_lo, lo),
                            )
                            conn.execute(
                                "UPDATE accounts SET bal = bal + (%t) WHERE id = %t",
                                (delta_hi, hi),
                            )
                            if is_rc:
                                conn.execute(
                                    "UPDATE hot_counter SET hits = hits + 1 "
                                    "WHERE id = 1"
                                )
                            conn.execute("COMMIT")
                            assert (
                                conn.info.transaction_status == TransactionStatus.IDLE
                            )
                            break
                        except psycopg.errors.SerializationFailure:
                            assert not is_rc, (
                                "READ COMMITTED single-table transfer hit 40001"
                            )
                            with err_lock:
                                rr_aborts += 1
                            if (
                                conn.info.transaction_status
                                == TransactionStatus.INERROR
                            ):
                                conn.execute("ROLLBACK")
                            assert (
                                conn.info.transaction_status == TransactionStatus.IDLE
                            )
        except BaseException as exc:  # noqa: BLE001
            with err_lock:
                errors.append(f"worker {worker_id}: {exc!r}")

    threads = [
        threading.Thread(target=run_worker, args=(w,), daemon=True)
        for w in range(num_workers)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30.0)
        assert not t.is_alive(), "Worker thread timed out"

    assert not errors, errors
    assert rr_aborts > 0

    # Verify exact state before restarting `rocksql-server`.
    with srv.connect(autocommit=True, application_name="gc_pre_restart") as check:
        assert check.execute(
            "SELECT COUNT(*), MIN(id), MAX(id), SUM(val) FROM gc_items"
        ).fetchone() == (total_rows, 1, total_rows, expected_val_sum)
        assert check.execute("SELECT COUNT(*), SUM(bal) FROM accounts").fetchone() == (
            4,
            4000,
        )
        assert check.execute(
            "SELECT hits FROM hot_counter WHERE id = 1"
        ).fetchone() == (expected_hot_hits,)

    # Full stop + restart on the exact same `data_dir` with `sync_wal=true`.
    srv.restart()
    assert "sync_wal=true" in srv.stderr_log()

    with srv.connect(autocommit=True, application_name="gc_post_restart") as post:
        assert post.execute(
            "SELECT COUNT(*), MIN(id), MAX(id), SUM(val) FROM gc_items"
        ).fetchone() == (total_rows, 1, total_rows, expected_val_sum)

        rows = post.execute(
            "SELECT id, worker, val FROM gc_items ORDER BY id"
        ).fetchall()
        assert rows == [
            (i, (i - 1) // txns_per_worker, i * 10) for i in range(1, total_rows + 1)
        ]

        assert post.execute("SELECT COUNT(*), SUM(bal) FROM accounts").fetchone() == (
            4,
            4000,
        )
        assert post.execute("SELECT hits FROM hot_counter WHERE id = 1").fetchone() == (
            expected_hot_hits,
        )


def test_group_commit_serializable_write_skew_over_wire(
    server_factory: Callable[..., RockSqlServer],
) -> None:
    """Verify barrier-aligned SERIALIZABLE write skew fails with 40001 under GC."""
    srv = server_factory(
        "--sync-wal=true",
        "--group-commit-delay-us=5000",
    )

    startup_logs = srv.stderr_log()
    assert "sync_wal=true" in startup_logs, startup_logs
    assert "group_commit_delay_us=5000" in startup_logs, startup_logs

    with srv.connect(autocommit=True, application_name="skew_setup") as setup:
        setup.execute(
            "CREATE TABLE doctors (id INT PRIMARY KEY, on_call BOOLEAN NOT NULL)"
        )
        setup.execute("INSERT INTO doctors VALUES (1, true), (2, true)")

    expected_post_restart_rows: list[tuple[Any, ...]] = []

    with (
        srv.connect(autocommit=True, application_name="skew_c1") as c1,
        srv.connect(autocommit=True, application_name="skew_c2") as c2,
        srv.connect(autocommit=True, application_name="skew_obs") as obs,
    ):
        # Run multiple barrier-aligned write-skew rounds, ending with the
        # surviving invariant persisted before restarting the server.
        for round_idx in range(3):
            if round_idx > 0:
                obs.execute("UPDATE doctors SET on_call = true")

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

            # Align both connections right before `COMMIT` so both enter the
            # 5ms Group Commit delay window together and exercise same-batch SSI
            # validation (`pending_new_in_conflicts`).
            commit_barrier = threading.Barrier(2)
            outcomes: dict[int, BaseException | None] = {}

            def commit_conn(
                idx: int,
                conn: psycopg.Connection[Any],
                barrier: threading.Barrier,
                results: dict[int, BaseException | None],
            ) -> None:
                try:
                    barrier.wait(timeout=10.0)
                    conn.execute("COMMIT")
                    results[idx] = None
                except BaseException as exc:  # noqa: BLE001
                    results[idx] = exc

            t1 = threading.Thread(
                target=commit_conn,
                args=(1, c1, commit_barrier, outcomes),
                daemon=True,
            )
            t2 = threading.Thread(
                target=commit_conn,
                args=(2, c2, commit_barrier, outcomes),
                daemon=True,
            )
            t1.start()
            t2.start()
            t1.join(timeout=15.0)
            t2.join(timeout=15.0)
            assert not t1.is_alive() and not t2.is_alive()

            winners = [idx for idx, err in outcomes.items() if err is None]
            losers = [(idx, err) for idx, err in outcomes.items() if err is not None]
            assert len(winners) == 1, outcomes
            assert len(losers) == 1, outcomes

            loser_exc = losers[0][1]
            assert isinstance(loser_exc, psycopg.errors.SerializationFailure), loser_exc
            assert loser_exc.sqlstate == "40001"
            assert c1.info.transaction_status == TransactionStatus.IDLE
            assert c2.info.transaction_status == TransactionStatus.IDLE

            assert obs.execute(
                "SELECT COUNT(*) FROM doctors WHERE on_call = true"
            ).fetchone() == (1,)

        expected_post_restart_rows = obs.execute(
            "SELECT id, on_call FROM doctors ORDER BY id"
        ).fetchall()
        assert len(expected_post_restart_rows) == 2
        assert sum(1 for _, on_call in expected_post_restart_rows if on_call) == 1
        assert obs.execute("SELECT COUNT(*) FROM pg_catalog.pg_locks").fetchone() == (
            0,
        )

    # Restart on the same `data_dir` and confirm the write-skew invariant and
    # surviving commit remain durable across restart.
    srv.restart()
    assert "sync_wal=true" in srv.stderr_log()

    with srv.connect(autocommit=True, application_name="skew_post") as post:
        assert post.execute(
            "SELECT COUNT(*) FROM doctors WHERE on_call = true"
        ).fetchone() == (1,)
        assert (
            post.execute("SELECT id, on_call FROM doctors ORDER BY id").fetchall()
            == expected_post_restart_rows
        )
