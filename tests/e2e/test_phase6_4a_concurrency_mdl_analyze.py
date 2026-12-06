# =============================================================================
# tests/e2e/test_phase6_4a_concurrency_mdl_analyze.py — Phase 6.4a Live Wire E2E
# =============================================================================
#
# Live TCP PostgreSQL wire verification (`psycopg` v3 against `rocksql-server`):
#   1. `pg_catalog.pg_locks` exposes authentic PostgreSQL multi-granularity
#      lock mode strings (`AccessShareLock`, `RowExclusiveLock`,
#      `ShareUpdateExclusiveLock`, `ShareRowExclusiveLock`,
#      `AccessExclusiveLock`), and `BEGIN; CREATE INDEX ...` runs online
#      alongside concurrent `SELECT` while blocking concurrent DML (`55P03`).
#   2. `CREATE STATISTICS` and `ANALYZE` (`ShareUpdateExclusiveLock`) run
#      concurrently with BOTH `SELECT` and DML (`INSERT`/`UPDATE`/`DELETE`)
#      over separate TCP connections, while conflicting with peer
#      `ShareUpdateExclusiveLock` / `AccessExclusiveLock`.
#   3. Long-running `SERIALIZABLE` OLAP scan alongside concurrent
#      `SERIALIZABLE` OLTP commits on disjoint tables succeeds with zero false
#      `40001` aborts, while true write skew still raises
#      `SerializationFailure` (`40001`).
# =============================================================================

from __future__ import annotations

import threading
from typing import Any

import psycopg
import pytest
from conftest import RockSqlServer


def _held_relation_modes(
    obs: psycopg.Connection[Any], table_name: str, target_pid: int
) -> set[str]:
    rows = obs.execute(
        "SELECT l.mode "
        "FROM pg_catalog.pg_locks l "
        "JOIN pg_catalog.pg_class c ON l.relation = c.oid "
        "WHERE l.pid = %t AND c.relname = %t AND l.granted = true "
        "AND l.locktype = 'relation'",
        (target_pid, table_name),
    ).fetchall()
    return {str(r[0]) for r in rows}


def test_pg_locks_six_mode_names_and_online_create_index_with_select(
    server: RockSqlServer,
) -> None:
    """Verify PostgreSQL lock mode strings in pg_locks and online CREATE INDEX."""
    with (
        server.connect(autocommit=True, application_name="p64a_setup") as obs,
        server.connect(autocommit=False, application_name="p64a_holder") as c1,
        server.connect(autocommit=True, application_name="p64a_oltp") as c2,
    ):
        obs.execute(
            "CREATE TABLE p64a_orders (id INT PRIMARY KEY, grp INT, amt INT)"
        )
        obs.execute(
            "INSERT INTO p64a_orders "
            "SELECT g, g % 10, g * 5 FROM generate_series(1, 100) AS g"
        )

        c1_pid = c1.execute("SELECT pg_backend_pid()").fetchone()[0]
        c1.commit()

        # 1. AccessShareLock from SELECT
        c1.execute("SELECT COUNT(*) FROM p64a_orders").fetchone()
        assert "AccessShareLock" in _held_relation_modes(
            obs, "p64a_orders", c1_pid
        )
        c1.commit()

        # 2. RowExclusiveLock from DML
        c1.execute("UPDATE p64a_orders SET amt = amt + 1 WHERE id = 1")
        assert "RowExclusiveLock" in _held_relation_modes(
            obs, "p64a_orders", c1_pid
        )
        c1.commit()

        # 3. ShareUpdateExclusiveLock from CREATE STATISTICS
        c1.execute(
            "CREATE STATISTICS p64a_st (ndistinct) ON grp, amt FROM p64a_orders"
        )
        assert "ShareUpdateExclusiveLock" in _held_relation_modes(
            obs, "p64a_orders", c1_pid
        )
        c1.commit()

        # 4. ShareRowExclusiveLock from CREATE INDEX — concurrent SELECT runs
        #    online with zero blocking, while concurrent DML blocks (`55P03`)!
        c1.execute("CREATE INDEX idx_p64a_grp ON p64a_orders (grp)")
        assert "ShareRowExclusiveLock" in _held_relation_modes(
            obs, "p64a_orders", c1_pid
        )

        c2.execute("SET lock_timeout = '120ms'")
        cnt = c2.execute("SELECT COUNT(*) FROM p64a_orders").fetchone()[0]
        assert cnt == 100

        with pytest.raises(psycopg.errors.LockNotAvailable):
            c2.execute("INSERT INTO p64a_orders VALUES (999, 1, 10)")

        c1.commit()

        # 5. AccessExclusiveLock from ALTER TABLE
        c1.execute("ALTER TABLE p64a_orders ADD COLUMN note TEXT")
        assert "AccessExclusiveLock" in _held_relation_modes(
            obs, "p64a_orders", c1_pid
        )
        with pytest.raises(psycopg.errors.LockNotAvailable):
            c2.execute("SELECT COUNT(*) FROM p64a_orders")
        c1.commit()


def test_online_create_statistics_and_analyze_concurrent_with_dml(
    server: RockSqlServer,
) -> None:
    """Verify ShareUpdateExclusiveLock allows concurrent SELECT and DML."""
    with (
        server.connect(autocommit=False, application_name="p64a_stats") as c1,
        server.connect(autocommit=True, application_name="p64a_dml") as c2,
    ):
        c2.execute(
            "CREATE TABLE p64a_metrics (id INT PRIMARY KEY, k INT, v INT)"
        )
        c2.execute(
            "INSERT INTO p64a_metrics "
            "SELECT g, g % 5, g FROM generate_series(1, 80) AS g"
        )

        # Hold ShareUpdateExclusiveLock via CREATE STATISTICS inside a txn.
        c1.execute(
            "CREATE STATISTICS p64a_m_st (ndistinct) ON k, v FROM p64a_metrics"
        )

        # Concurrent SELECT, INSERT, UPDATE, and DELETE MUST all succeed with
        # zero blocking!
        c2.execute("SET lock_timeout = '120ms'")
        assert (
            c2.execute("SELECT COUNT(*) FROM p64a_metrics").fetchone()[0] == 80
        )
        c2.execute("INSERT INTO p64a_metrics VALUES (81, 1, 81)")
        c2.execute("UPDATE p64a_metrics SET v = 810 WHERE id = 81")
        c2.execute("DELETE FROM p64a_metrics WHERE id = 81")

        # Concurrent ANALYZE on the same table (`ShareUpdateExclusiveLock`)
        # MUST conflict (`55P03`).
        with pytest.raises(psycopg.errors.LockNotAvailable):
            c2.execute("ANALYZE p64a_metrics")

        c1.commit()

        # Named ANALYZE and bare ANALYZE both succeed cleanly over TCP.
        c2.execute("ANALYZE p64a_metrics")
        c2.execute("ANALYZE")


def test_serializable_olap_and_oltp_concurrent_wire_storm(
    server: RockSqlServer,
) -> None:
    """Verify sharded SSI: disjoint OLAP+OLTP storm has 0 false 40001 aborts."""
    with (
        server.connect(autocommit=True, application_name="p64a_init") as init,
        server.connect(
            autocommit=False, application_name="p64a_olap_ser"
        ) as olap,
    ):
        init.execute("CREATE TABLE p64a_olap (id INT PRIMARY KEY, v INT)")
        init.execute("CREATE TABLE p64a_oltp (id INT PRIMARY KEY, v INT)")
        init.execute(
            "INSERT INTO p64a_olap "
            "SELECT g, g FROM generate_series(1, 200) AS g"
        )
        init.execute(
            "INSERT INTO p64a_oltp "
            "SELECT g, 0 FROM generate_series(1, 200) AS g"
        )

        # Pin a SERIALIZABLE OLAP scan on `p64a_olap`.
        olap.execute("SET TRANSACTION ISOLATION LEVEL SERIALIZABLE")
        total = olap.execute("SELECT SUM(v) FROM p64a_olap").fetchone()[0]
        assert total == 20100

        # Concurrently commit 80 disjoint SERIALIZABLE OLTP txns across 4
        # live TCP connections on `p64a_oltp`.
        errors: list[Exception] = []
        err_lock = threading.Lock()

        def worker(worker_idx: int) -> None:
            try:
                with server.connect(
                    autocommit=False,
                    application_name=f"p64a_oltp_ser_{worker_idx}",
                ) as conn:
                    for i in range(20):
                        pk = worker_idx * 20 + i + 1
                        conn.execute(
                            "SET TRANSACTION ISOLATION LEVEL SERIALIZABLE"
                        )
                        conn.execute(
                            "UPDATE p64a_oltp SET v = v + 1 WHERE id = %t",
                            (pk,),
                        )
                        conn.commit()
            except Exception as exc:
                with err_lock:
                    errors.append(exc)

        threads = [
            threading.Thread(target=worker, args=(w,)) for w in range(4)
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        assert errors == [], f"Unexpected OLTP errors: {errors}"
        olap.commit()

        # Confirm real Write Skew on `p64a_oltp` STILL trips `40001`!
        with (
            server.connect(autocommit=False, application_name="ws_a") as ca,
            server.connect(autocommit=False, application_name="ws_b") as cb,
        ):
            ca.execute("SET TRANSACTION ISOLATION LEVEL SERIALIZABLE")
            cb.execute("SET TRANSACTION ISOLATION LEVEL SERIALIZABLE")

            ca.execute("SELECT v FROM p64a_oltp WHERE id = 1").fetchone()
            cb.execute("SELECT v FROM p64a_oltp WHERE id = 2").fetchone()

            ca.execute("UPDATE p64a_oltp SET v = v + 10 WHERE id = 2")
            cb.execute("UPDATE p64a_oltp SET v = v + 10 WHERE id = 1")

            ca.commit()
            with pytest.raises(psycopg.errors.SerializationFailure):
                cb.commit()
            cb.rollback()
