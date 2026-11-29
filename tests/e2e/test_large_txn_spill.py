# =============================================================================
# tests/e2e/test_large_txn_spill.py — Phase 3.4 Large-Txn Spill & 53400 E2E
# =============================================================================
#
# Live TCP E2E verification against `rocksql-server` via `psycopg` (psycopg3):
#   1. `test_large_txn_spill_insert_update_savepoint_and_restart`:
#      Launches `rocksql-server` with `--txn-buffer-spill-bytes 8192
#      --txn-max-write-bytes 2097152`, drives multi-statement `INSERT`,
#      streaming `UPDATE`, PK-shifting `UPDATE t SET id = id + 1`, `SAVEPOINT`
#      + large spilled mutation + `ROLLBACK TO SAVEPOINT`, and `COMMIT` inside
#      an explicit transaction, confirms real `.spill` files appear mid-txn
#      and vanish on `COMMIT`, restarts the server on the same `data_dir`, and
#      verifies durable rows and secondary/unique index scans.
#   2. `test_large_txn_max_write_bytes_53400_and_savepoint_recovery`:
#      Launches `rocksql-server` with `--txn-buffer-spill-bytes 4096
#      --txn-max-write-bytes 32768`, verifies exceeding `--txn-max-write-bytes`
#      via bulk `INSERT`, streaming `UPDATE`, or PK-shifting `UPDATE` raises
#      `psycopg.errors.ConfigurationLimitExceeded` (`sqlstate == "53400"`),
#      verifies `ROLLBACK TO SAVEPOINT` recovers the explicit transaction
#      cleanly and commits prior smaller writes with zero leaked `.spill`
#      files, and verifies boot-time cleanup of stale `.spill` files across a
#      server restart.
# =============================================================================

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import psycopg
import pytest
from conftest import RockSqlServer
from psycopg.pq import TransactionStatus


def _list_spill_files(data_dir: Path) -> list[Path]:
    """Return sorted `.spill` files currently present in `<data_dir>/tmp`."""
    tmp_dir = data_dir / "tmp"
    if not tmp_dir.is_dir():
        return []
    return sorted(p for p in tmp_dir.iterdir() if p.is_file() and p.suffix == ".spill")


def _build_four_col_insert_sql(
    table: str,
    start_id: int,
    count: int,
    *,
    pad_len: int = 160,
    tag: str = "row",
) -> str:
    """Build a multi-row `INSERT INTO <table> VALUES ...` statement."""
    values: list[str] = []
    for offset in range(count):
        row_id = start_id + offset
        pad = f"{tag}_{row_id}_".ljust(pad_len, "x")
        values.append(f"({row_id}, {row_id}, {row_id * 10}, '{pad}')")
    return f"INSERT INTO {table} VALUES " + ", ".join(values)


def _build_three_col_insert_sql(
    table: str,
    start_id: int,
    count: int,
    *,
    pad_len: int = 160,
    tag: str = "cap",
) -> str:
    """Build a multi-row `(id, v, pad)` `INSERT` statement."""
    values: list[str] = []
    for offset in range(count):
        row_id = start_id + offset
        pad = f"{tag}_{row_id}_".ljust(pad_len, "y")
        values.append(f"({row_id}, {row_id * 10}, '{pad}')")
    return f"INSERT INTO {table} VALUES " + ", ".join(values)


def test_large_txn_spill_insert_update_savepoint_and_restart(
    server_factory: Callable[..., RockSqlServer],
) -> None:
    """Verify spilled multi-stmt INSERT/UPDATE/SAVEPOINT/COMMIT and restart."""
    srv = server_factory(
        "--txn-buffer-spill-bytes",
        "8192",
        "--txn-max-write-bytes",
        "2097152",
    )

    with srv.connect(autocommit=True, application_name="spill_e2e_main") as conn:
        conn.execute(
            "CREATE TABLE items ("
            "id INT PRIMARY KEY, "
            "u INT NOT NULL, "
            "v INT NOT NULL, "
            "note TEXT NOT NULL)"
        )
        conn.execute("CREATE UNIQUE INDEX idx_items_u ON items (u)")
        conn.execute("CREATE INDEX idx_items_v ON items (v)")

        # Seed 150 committed baseline rows in two small batches.
        conn.execute(_build_four_col_insert_sql("items", 1, 75, tag="base"))
        conn.execute(_build_four_col_insert_sql("items", 76, 75, tag="base"))
        assert _list_spill_files(srv.data_dir) == []

        # Open an explicit transaction exceeding `--txn-buffer-spill-bytes 8192`.
        conn.execute("BEGIN")
        assert conn.info.transaction_status == TransactionStatus.INTRANS

        # 1. Multi-statement large INSERT triggers `txn_*.spill` in `<data_dir>/tmp`.
        conn.execute(_build_four_col_insert_sql("items", 151, 80, tag="txn1"))
        conn.execute(_build_four_col_insert_sql("items", 231, 70, tag="txn2"))
        mid_spill_files = _list_spill_files(srv.data_dir)
        assert len(mid_spill_files) >= 1
        assert all(p.name.startswith("txn_") for p in mid_spill_files)

        # 2. Streaming non-PK/non-UNIQUE UPDATE leaves zero `upd_*.spill` residue.
        conn.execute("UPDATE items SET v = v + 1 WHERE id <= 300")
        assert not any(
            p.name.startswith("upd_") for p in _list_spill_files(srv.data_dir)
        )

        # 3. PK-shifting UPDATE (`id = id + 1`) across 300 rows (150 in RocksDB +
        #    150 in spilled txn buffer) reuses vacated PKs cleanly.
        conn.execute("UPDATE items SET id = id + 1")
        assert not any(
            p.name.startswith("upd_") for p in _list_spill_files(srv.data_dir)
        )
        assert conn.execute(
            "SELECT COUNT(*), MIN(id), MAX(id) FROM items"
        ).fetchone() == (300, 2, 301)
        assert conn.execute("SELECT id FROM items WHERE u = 1").fetchone() == (2,)
        assert conn.execute("SELECT id FROM items WHERE u = 300").fetchone() == (301,)

        # 4. SAVEPOINT + large spilled UPDATE/DELETE/INSERT + ROLLBACK TO SAVEPOINT
        #    restores pre-savepoint rows and baseline committed visibility.
        conn.execute("SAVEPOINT sp_spill")
        conn.execute("UPDATE items SET v = v + 10000 WHERE id >= 2 AND id <= 250")
        conn.execute("DELETE FROM items WHERE id >= 251 AND id <= 301")
        conn.execute(_build_four_col_insert_sql("items", 501, 120, tag="post_sp"))
        assert len(_list_spill_files(srv.data_dir)) >= 2
        assert conn.execute("SELECT COUNT(*) FROM items").fetchone() == (369,)

        conn.execute("ROLLBACK TO SAVEPOINT sp_spill")
        assert conn.info.transaction_status == TransactionStatus.INTRANS
        assert conn.execute(
            "SELECT COUNT(*), MIN(id), MAX(id) FROM items"
        ).fetchone() == (300, 2, 301)
        assert conn.execute(
            "SELECT COUNT(*) FROM items WHERE v >= 10000"
        ).fetchone() == (0,)
        assert conn.execute("SELECT v FROM items WHERE id = 2").fetchone() == (11,)
        assert conn.execute("SELECT v FROM items WHERE id = 290").fetchone() == (2891,)

        # Perform a small post-rollback write and COMMIT; all `.spill` files
        # must be unlinked immediately on COMMIT.
        conn.execute("INSERT INTO items VALUES (999, 999, 9990, 'post_rb')")
        conn.execute("COMMIT")
        assert conn.info.transaction_status == TransactionStatus.IDLE
        assert _list_spill_files(srv.data_dir) == []

    # Restart server on the same `data_dir` and confirm durable rows & indexes.
    srv.restart()
    assert _list_spill_files(srv.data_dir) == []

    with srv.connect(autocommit=True, application_name="spill_e2e_post") as post:
        assert post.execute(
            "SELECT COUNT(*), MIN(id), MAX(id) FROM items"
        ).fetchone() == (301, 2, 999)
        assert post.execute(
            "SELECT COUNT(*) FROM items WHERE id <= 301"
        ).fetchone() == (300,)

        u_plan = "\n".join(
            row[0]
            for row in post.execute(
                "EXPLAIN SELECT id FROM items WHERE u = 150"
            ).fetchall()
        )
        assert "IndexScan" in u_plan, u_plan
        assert "idx_items_u" in u_plan, u_plan
        assert post.execute("SELECT id FROM items WHERE u = 150").fetchone() == (151,)

        v_plan = "\n".join(
            row[0]
            for row in post.execute(
                "EXPLAIN SELECT id FROM items WHERE v = 1501"
            ).fetchall()
        )
        assert "IndexScan" in v_plan, v_plan
        assert "idx_items_v" in v_plan, v_plan
        assert post.execute("SELECT id FROM items WHERE v = 1501").fetchone() == (151,)
        assert post.execute("SELECT note FROM items WHERE id = 999").fetchone() == (
            "post_rb",
        )
        assert _list_spill_files(srv.data_dir) == []


def test_large_txn_max_write_bytes_53400_and_savepoint_recovery(
    server_factory: Callable[..., RockSqlServer],
) -> None:
    """Verify `--txn-max-write-bytes` raises 53400 and recovers via savepoint."""
    srv = server_factory(
        "--txn-buffer-spill-bytes",
        "4096",
        "--txn-max-write-bytes",
        "32768",
    )

    with srv.connect(autocommit=True, application_name="cap_e2e") as conn:
        conn.execute(
            "CREATE TABLE cap_items ("
            "id INT PRIMARY KEY, "
            "v INT NOT NULL, "
            "pad TEXT NOT NULL)"
        )
        conn.execute("CREATE INDEX idx_cap_v ON cap_items (v)")

        # Seed 250 rows across small batches (~10 KiB each < 32 KiB cap) so
        # full-table updates exceed `--txn-max-write-bytes 32768`.
        for start in range(1, 251, 50):
            conn.execute(_build_three_col_insert_sql("cap_items", start, 50))
        assert _list_spill_files(srv.data_dir) == []

        # 1. Auto-commit bulk INSERT exceeding 32 KiB fails with 53400 cleanly.
        with pytest.raises(psycopg.errors.ConfigurationLimitExceeded) as auto_exc:
            conn.execute(_build_three_col_insert_sql("cap_items", 5000, 160))
        assert auto_exc.value.sqlstate == "53400"
        assert conn.info.transaction_status == TransactionStatus.IDLE
        assert _list_spill_files(srv.data_dir) == []

        # 2. Explicit transaction: stage small prior writes, SAVEPOINT, spill,
        #    trigger 53400 across INSERT / streaming UPDATE / PK-shift UPDATE,
        #    recover cleanly via ROLLBACK TO SAVEPOINT, and COMMIT prior writes.
        conn.execute("BEGIN")
        conn.execute(_build_three_col_insert_sql("cap_items", 1001, 15, tag="keep"))
        conn.execute("SAVEPOINT sp1")
        conn.execute(_build_three_col_insert_sql("cap_items", 1016, 20, tag="drop"))
        assert len(_list_spill_files(srv.data_dir)) >= 1

        # 2a. Bulk INSERT -> 53400 -> 25P02 until ROLLBACK TO SAVEPOINT.
        with pytest.raises(psycopg.errors.ConfigurationLimitExceeded) as ins_exc:
            conn.execute(_build_three_col_insert_sql("cap_items", 2001, 160))
        assert ins_exc.value.sqlstate == "53400"
        assert conn.info.transaction_status == TransactionStatus.INERROR

        with pytest.raises(psycopg.errors.InFailedSqlTransaction) as aborted_exc:
            conn.execute("SELECT COUNT(*) FROM cap_items")
        assert aborted_exc.value.sqlstate == "25P02"

        conn.execute("ROLLBACK TO SAVEPOINT sp1")
        assert conn.info.transaction_status == TransactionStatus.INTRANS

        # 2b. Streaming UPDATE -> 53400 -> ROLLBACK TO SAVEPOINT.
        big_pad = "Z" * 180
        with pytest.raises(psycopg.errors.ConfigurationLimitExceeded) as upd_exc:
            conn.execute(
                f"UPDATE cap_items SET v = v + 1, pad = '{big_pad}' WHERE id <= 250"
            )
        assert upd_exc.value.sqlstate == "53400"
        assert conn.info.transaction_status == TransactionStatus.INERROR

        conn.execute("ROLLBACK TO SAVEPOINT sp1")
        assert conn.info.transaction_status == TransactionStatus.INTRANS

        # 2c. PK-shifting UPDATE -> early fail-fast 53400 -> ROLLBACK TO SAVEPOINT.
        with pytest.raises(psycopg.errors.ConfigurationLimitExceeded) as pk_exc:
            conn.execute("UPDATE cap_items SET id = id + 10000 WHERE id <= 250")
        assert pk_exc.value.sqlstate == "53400"
        assert conn.info.transaction_status == TransactionStatus.INERROR
        assert not any(
            p.name.startswith("upd_") for p in _list_spill_files(srv.data_dir)
        )

        conn.execute("ROLLBACK TO SAVEPOINT sp1")
        assert conn.info.transaction_status == TransactionStatus.INTRANS

        # Commit a small post-recovery row alongside `1001..1015`.
        conn.execute("INSERT INTO cap_items VALUES (1099, 10990, 'recovered')")
        conn.execute("COMMIT")
        assert conn.info.transaction_status == TransactionStatus.IDLE
        assert _list_spill_files(srv.data_dir) == []

        assert conn.execute("SELECT COUNT(*) FROM cap_items").fetchone() == (266,)
        assert conn.execute(
            "SELECT COUNT(*) FROM cap_items WHERE id >= 1016 AND id < 1099"
        ).fetchone() == (0,)
        assert conn.execute("SELECT pad FROM cap_items WHERE id = 1099").fetchone() == (
            "recovered",
        )

    # 3. Verify startup cleanup sweeps orphaned `.spill` files on restart.
    assert srv.stop() == 0
    tmp_dir = srv.data_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    (tmp_dir / "txn_888_committed_1.spill").write_bytes(b"stale_txn_spill")
    (tmp_dir / "upd_888_plans_1.spill").write_bytes(b"stale_upd_spill")
    assert len(_list_spill_files(srv.data_dir)) == 2

    srv.start()
    assert _list_spill_files(srv.data_dir) == []
    with srv.connect(autocommit=True, application_name="cap_e2e_post") as post:
        assert post.execute("SELECT COUNT(*) FROM cap_items").fetchone() == (266,)
        assert post.execute("SELECT pad FROM cap_items WHERE id = 1099").fetchone() == (
            "recovered",
        )
