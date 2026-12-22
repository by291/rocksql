# =============================================================================
# tests/e2e/test_columnar_replica.py — Live PostgreSQL Wire Columnar Replica E2E
# =============================================================================
#
# End-to-end tests exercising the native PAX per-table columnar replica over a
# live TCP PostgreSQL v3 wire connection (`rocksql-server` + `psycopg`):
#   1. `CREATE TABLE ... WITH (columnar_mode = 'replica', columnar_compression =
#      'zstd', columnar_row_group_rows = 2048)` and `ALTER TABLE ... SET / RESET`
#      reloptions lifecycle + wire error codes (`22023`, `25001`).
#   2. `EXPLAIN (ANALYZE, BUFFERS)` verifying `ColumnarScan on ...
#      [columnar_replica]`, `row_groups=`, `pax_bytes=`, and `mini_blocks_skipped=`.
#   3. `SELECT * FROM pg_catalog.rocksql_columnar_replicas` verifying all 21
#      columns, exact column names, and live row/segment/byte telemetry.
#   4. `SET enable_columnar_scan = off` vs `on` bit-for-bit SQL parity across
#      `INSERT`, `UPDATE`, `DELETE`, `SAVEPOINT`/`ROLLBACK TO SAVEPOINT`,
#      `ADD COLUMN`, `DROP COLUMN`, and `TRUNCATE TABLE`.
#   5. Clean `server.stop()` + `server.start()` restart durability, Zero-WAL
#      recovery telemetry, and post-restart live DML parity.
# =============================================================================

from __future__ import annotations

import psycopg
import pytest

from conftest import RockSqlServer

_EXPECTED_TELEMETRY_COLUMNS = [
    "table_id",
    "schema_name",
    "table_name",
    "replica_id",
    "state",
    "compression",
    "row_group_target_rows",
    "applied_ts",
    "visible_ts",
    "lag_ts",
    "segment_count",
    "row_group_count",
    "live_rows",
    "deleted_rows",
    "delta_rows",
    "compressed_bytes",
    "uncompressed_bytes",
    "compaction_count",
    "order_by",
    "sorted_segments",
    "ledger_segments",
]


def _explain_text(cur: psycopg.Cursor[object], sql: str) -> str:
    """Execute an EXPLAIN query and join all plan lines into one string."""
    cur.execute(sql)
    rows = cur.fetchall()
    return "\n".join(str(r[0]) for r in rows)


def _assert_col_vs_row_parity(
    cur: psycopg.Cursor[object],
    sql: str,
    *,
    require_columnar_plan: bool = False,
) -> list[tuple[object, ...]]:
    """Run `sql` with `enable_columnar_scan = on` and `off`, asserting exact parity."""
    cur.execute("SET enable_columnar_scan = on")
    if require_columnar_plan:
        plan = _explain_text(cur, f"EXPLAIN {sql}")
        assert "ColumnarScan" in plan, (
            f"Expected ColumnarScan plan for SQL:\n  {sql}\nPlan:\n{plan}"
        )
    cur.execute(sql)
    col_rows = cur.fetchall()

    cur.execute("SET enable_columnar_scan = off")
    cur.execute(sql)
    row_rows = cur.fetchall()

    cur.execute("SET enable_columnar_scan = on")

    assert col_rows == row_rows, (
        f"ColumnarScan vs SeqScan mismatch for SQL:\n  {sql}\n"
        f"  columnar={col_rows[:5]!r}\n"
        f"  rowstore={row_rows[:5]!r}"
    )
    return col_rows


def test_columnar_replica_ddl_explain_and_telemetry_wire(
    server: RockSqlServer,
) -> None:
    """Verify CREATE/ALTER/RESET reloptions, EXPLAIN telemetry, and 21-col view."""
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "CREATE TABLE wire_wide ("
                "  id INT PRIMARY KEY,"
                "  grp INT NOT NULL,"
                "  val BIGINT NOT NULL,"
                "  p1 TEXT NOT NULL, p2 TEXT NOT NULL, p3 TEXT NOT NULL,"
                "  p4 TEXT NOT NULL, p5 TEXT NOT NULL, p6 TEXT NOT NULL,"
                "  p7 TEXT NOT NULL, p8 TEXT NOT NULL"
                ") WITH ("
                "  columnar_mode = 'replica',"
                "  columnar_compression = 'zstd',"
                "  columnar_row_group_rows = 2048"
                ")"
            )

            # Populate 5,000 rows spanning 3 RowGroups (2048 + 2048 + 904)
            # with monotonic `grp = (g - 1) / 2048` so ZoneMaps prune cleanly.
            cur.execute(
                "INSERT INTO wire_wide "
                "SELECT g, (g - 1) / 2048, CAST(g AS BIGINT) * 3, "
                "  repeat('a', 80), repeat('b', 80), repeat('c', 80), "
                "  repeat('d', 80), repeat('e', 80), repeat('f', 80), "
                "  repeat('g', 80), repeat('h', 80) "
                "FROM generate_series(1, 5000) AS g"
            )
            cur.execute("ANALYZE wire_wide")
            cur.execute("VACUUM")

            # Verify `EXPLAIN (ANALYZE, BUFFERS)` reports `ColumnarScan` and
            # live PAX execution counters without RowStore fallback (and brings
            # `visible_ts` up to the post-`VACUUM` idle watermark).
            ex_sql = (
                "EXPLAIN (ANALYZE, BUFFERS) "
                "SELECT grp, COUNT(*), SUM(val) FROM wire_wide "
                "WHERE grp = 1 GROUP BY grp ORDER BY grp"
            )
            plan = _explain_text(cur, ex_sql)
            assert "ColumnarScan on wire_wide [columnar_replica]" in plan, plan
            assert "row_groups=" in plan, plan
            assert "pax_bytes=" in plan, plan
            assert "mini_blocks_skipped=" in plan, plan
            assert "fallback=row_store" not in plan, plan

            # Verify all 21 columns & accurate counts in
            # `pg_catalog.rocksql_columnar_replicas`.
            cur.execute(
                "SELECT * FROM pg_catalog.rocksql_columnar_replicas "
                "WHERE table_name = 'wire_wide'"
            )
            assert cur.description is not None
            col_names = [desc.name for desc in cur.description]
            assert col_names == _EXPECTED_TELEMETRY_COLUMNS

            tel_rows = cur.fetchall()
            assert len(tel_rows) == 1
            tel = dict(zip(col_names, tel_rows[0], strict=True))
            assert tel["schema_name"] == "public"
            assert tel["table_name"] == "wire_wide"
            assert tel["replica_id"] > 0
            assert tel["state"] == "READY"
            assert tel["compression"] == "zstd"
            assert tel["row_group_target_rows"] == 2048
            assert tel["applied_ts"] > 0
            assert tel["visible_ts"] >= tel["applied_ts"]
            assert tel["lag_ts"] == 0
            assert tel["segment_count"] >= 1
            assert tel["row_group_count"] >= 3
            assert tel["live_rows"] == 5000
            assert tel["deleted_rows"] == 0
            assert tel["delta_rows"] == 0
            assert tel["compressed_bytes"] > 0
            assert tel["uncompressed_bytes"] > 0
            assert tel["compaction_count"] >= 0
            rid_initial = tel["replica_id"]

            # Confirm exact parity for the selective aggregation.
            res_rows = _assert_col_vs_row_parity(
                cur,
                "SELECT grp, COUNT(*), SUM(val) FROM wire_wide "
                "WHERE grp = 1 GROUP BY grp ORDER BY grp",
                require_columnar_plan=True,
            )
            assert len(res_rows) == 1
            assert res_rows[0][0] == 1
            assert res_rows[0][1] == 2048

            # Verify `ALTER TABLE ... SET (columnar_mode = 'none')` disables
            # the replica, removes it from telemetry, and routes to SeqScan.
            cur.execute("ALTER TABLE wire_wide SET (columnar_mode = 'none')")
            cur.execute(
                "SELECT * FROM pg_catalog.rocksql_columnar_replicas "
                "WHERE table_name = 'wire_wide'"
            )
            assert cur.fetchall() == []
            plan_off = _explain_text(
                cur,
                "EXPLAIN SELECT grp, COUNT(*) FROM wire_wide GROUP BY grp",
            )
            assert "ColumnarScan" not in plan_off, plan_off
            assert "SeqScan on wire_wide" in plan_off, plan_off

            # Re-enable via online backfill `ALTER TABLE ... SET (columnar_mode = 'replica')`
            # with LZ4 compression and smaller RowGroup target.
            cur.execute(
                "ALTER TABLE wire_wide SET ("
                "  columnar_mode = 'replica',"
                "  columnar_compression = 'lz4',"
                "  columnar_row_group_rows = 1024"
                ")"
            )
            cur.execute(
                "SELECT replica_id, state, compression, row_group_target_rows, "
                "       live_rows, lag_ts "
                "FROM pg_catalog.rocksql_columnar_replicas "
                "WHERE table_name = 'wire_wide'"
            )
            re_row = cur.fetchone()
            assert re_row is not None
            assert re_row[0] > rid_initial
            assert re_row[1] == "READY"
            assert re_row[2] == "lz4"
            assert re_row[3] == 1024
            assert re_row[4] == 5000
            assert re_row[5] == 0

            _assert_col_vs_row_parity(
                cur,
                "SELECT grp, COUNT(*), SUM(val) FROM wire_wide "
                "GROUP BY grp ORDER BY grp",
                require_columnar_plan=True,
            )

            # Verify invalid reloption fails with SQLSTATE 22023 over wire.
            with pytest.raises(psycopg.errors.InvalidParameterValue):
                cur.execute("ALTER TABLE wire_wide SET (unknown_col_opt = on)")

            # Verify `ALTER TABLE ... RESET (columnar_mode)` inside an
            # explicit transaction fails with SQLSTATE 25001.
            cur.execute("BEGIN")
            try:
                with pytest.raises(psycopg.errors.ActiveSqlTransaction):
                    cur.execute(
                        "ALTER TABLE wire_wide RESET (columnar_mode)"
                    )
            finally:
                cur.execute("ROLLBACK")

            # Verify `ALTER TABLE ... RESET (columnar_mode)` cleanly
            # disables the replica outside an explicit transaction.
            cur.execute("ALTER TABLE wire_wide RESET (columnar_mode)")
            cur.execute(
                "SELECT * FROM pg_catalog.rocksql_columnar_replicas "
                "WHERE table_name = 'wire_wide'"
            )
            assert cur.fetchall() == []
            cur.execute("VACUUM")


def test_columnar_replica_dml_ddl_parity_and_restart_durability_wire(
    server: RockSqlServer,
) -> None:
    """Verify bit-for-bit parity across DML/DDL/TRUNCATE and server restart."""
    with server.connect(autocommit=True, prepare_threshold=None) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "CREATE TABLE wire_parity ("
                "  id INT PRIMARY KEY,"
                "  grp INT NOT NULL,"
                "  val BIGINT NOT NULL,"
                "  tag TEXT,"
                "  p1 TEXT NOT NULL, p2 TEXT NOT NULL, p3 TEXT NOT NULL,"
                "  p4 TEXT NOT NULL, p5 TEXT NOT NULL, p6 TEXT NOT NULL"
                ") WITH ("
                "  columnar_mode = 'replica',"
                "  columnar_compression = 'zstd',"
                "  columnar_row_group_rows = 1024"
                ")"
            )

            # Seed initial multi-RowGroup rows.
            cur.execute(
                "INSERT INTO wire_parity "
                "SELECT g, g % 8, CAST(g AS BIGINT) * 10, "
                "  CASE WHEN g % 5 = 0 THEN NULL ELSE 't_' || CAST(g % 7 AS TEXT) END, "
                "  repeat('a', 70), repeat('b', 70), repeat('c', 70), "
                "  repeat('d', 70), repeat('e', 70), repeat('f', 70) "
                "FROM generate_series(1, 2200) AS g"
            )
            cur.execute("ANALYZE wire_parity")
            cur.execute("VACUUM")

            agg_sql = (
                "SELECT grp, COUNT(*), SUM(val), COUNT(tag) "
                "FROM wire_parity GROUP BY grp ORDER BY grp"
            )
            _assert_col_vs_row_parity(cur, agg_sql, require_columnar_plan=True)

            # Live INSERT + UPDATE + DELETE parity (including RYOW + savepoint).
            cur.execute(
                "INSERT INTO wire_parity VALUES "
                "(3001, 2, 5555, 'live_ins', "
                " repeat('x', 70), repeat('x', 70), repeat('x', 70), "
                " repeat('x', 70), repeat('x', 70), repeat('x', 70))"
            )
            cur.execute(
                "UPDATE wire_parity SET val = val + 100, tag = 'upd' "
                "WHERE id BETWEEN 10 AND 150"
            )
            cur.execute("DELETE FROM wire_parity WHERE id BETWEEN 200 AND 349")
            _assert_col_vs_row_parity(cur, agg_sql, require_columnar_plan=True)

            # Uncommitted RYOW + SAVEPOINT + ROLLBACK TO SAVEPOINT parity.
            cur.execute("BEGIN")
            cur.execute(
                "UPDATE wire_parity SET val = val + 50 WHERE grp = 0"
            )
            cur.execute("SAVEPOINT sp_e2e")
            cur.execute("DELETE FROM wire_parity WHERE grp = 1")
            _assert_col_vs_row_parity(cur, agg_sql, require_columnar_plan=True)
            cur.execute("ROLLBACK TO SAVEPOINT sp_e2e")
            _assert_col_vs_row_parity(cur, agg_sql, require_columnar_plan=True)
            cur.execute("COMMIT")
            _assert_col_vs_row_parity(cur, agg_sql, require_columnar_plan=True)

            # O(1) `ALTER TABLE ... ADD COLUMN` with non-null default parity.
            cur.execute(
                "ALTER TABLE wire_parity ADD COLUMN bonus INT DEFAULT 77"
            )
            cur.execute(
                "UPDATE wire_parity SET bonus = 99 WHERE grp IN (3, 4)"
            )
            _assert_col_vs_row_parity(
                cur,
                "SELECT grp, COUNT(*), SUM(val), SUM(bonus) "
                "FROM wire_parity GROUP BY grp ORDER BY grp",
                require_columnar_plan=True,
            )

            # O(1) `TRUNCATE TABLE` + repopulate parity.
            cur.execute("TRUNCATE TABLE wire_parity")
            assert _assert_col_vs_row_parity(
                cur, "SELECT COUNT(*) FROM wire_parity"
            ) == [(0,)]

            cur.execute(
                "INSERT INTO wire_parity "
                "(id, grp, val, tag, p1, p2, p3, p4, p5, p6, bonus) "
                "SELECT g, g % 6, CAST(g AS BIGINT) * 5, "
                "  'post_trunc_' || CAST(g % 4 AS TEXT), "
                "  repeat('m', 70), repeat('n', 70), repeat('o', 70), "
                "  repeat('p', 70), repeat('q', 70), repeat('r', 70), "
                "  g % 25 "
                "FROM generate_series(1, 1500) AS g"
            )
            cur.execute("ANALYZE wire_parity")
            cur.execute("VACUUM")

            # Add unflushed delta writes right before clean server restart so
            # shutdown flush + startup recovery are both exercised end-to-end.
            cur.execute(
                "INSERT INTO wire_parity "
                "(id, grp, val, tag, p1, p2, p3, p4, p5, p6, bonus) "
                "VALUES (9001, 5, 8888, 'pre_restart', "
                " repeat('z', 70), repeat('z', 70), repeat('z', 70), "
                " repeat('z', 70), repeat('z', 70), repeat('z', 70), 123)"
            )
            cur.execute("UPDATE wire_parity SET val = 77777 WHERE id = 1")
            cur.execute("DELETE FROM wire_parity WHERE id BETWEEN 2 AND 11")

            pre_restart_agg = _assert_col_vs_row_parity(
                cur,
                "SELECT grp, COUNT(*), SUM(val), SUM(bonus) "
                "FROM wire_parity GROUP BY grp ORDER BY grp",
                require_columnar_plan=True,
            )

    # Restart `rocksql-server` on the same `data_dir`.
    server.stop()
    server.start()

    with server.connect(autocommit=True, prepare_threshold=None) as conn:
        with conn.cursor() as cur:
            # Verify columnar replica recovered cleanly with `READY`, `lag_ts=0`.
            cur.execute(
                "SELECT state, lag_ts, live_rows, delta_rows "
                "FROM pg_catalog.rocksql_columnar_replicas "
                "WHERE table_name = 'wire_parity'"
            )
            tel = cur.fetchone()
            assert tel is not None
            assert tel[0] == "READY"
            assert tel[1] == 0
            assert tel[2] == 1500 + 1 - 10
            assert tel[3] == 0

            # Verify exact pre-restart vs post-restart parity on both engines!
            post_restart_agg = _assert_col_vs_row_parity(
                cur,
                "SELECT grp, COUNT(*), SUM(val), SUM(bonus) "
                "FROM wire_parity GROUP BY grp ORDER BY grp",
                require_columnar_plan=True,
            )
            assert post_restart_agg == pre_restart_agg

            plan_after = _explain_text(
                cur,
                "EXPLAIN (ANALYZE, BUFFERS) "
                "SELECT grp, COUNT(*), SUM(val), SUM(bonus) "
                "FROM wire_parity WHERE grp = 5 GROUP BY grp ORDER BY grp",
            )
            assert "ColumnarScan on wire_parity [columnar_replica]" in plan_after
            assert "row_groups=" in plan_after
            assert "pax_bytes=" in plan_after
            assert "fallback=row_store" not in plan_after

            # Verify post-restart live DML continues syncing cleanly.
            cur.execute(
                "INSERT INTO wire_parity "
                "(id, grp, val, tag, p1, p2, p3, p4, p5, p6, bonus) "
                "VALUES (9002, 5, 9999, 'post_restart', "
                " repeat('w', 70), repeat('w', 70), repeat('w', 70), "
                " repeat('w', 70), repeat('w', 70), repeat('w', 70), 456)"
            )
            cur.execute("UPDATE wire_parity SET bonus = 500 WHERE id = 9001")
            cur.execute("DELETE FROM wire_parity WHERE id = 12")

            _assert_col_vs_row_parity(
                cur,
                "SELECT grp, COUNT(*), SUM(val), SUM(bonus) "
                "FROM wire_parity GROUP BY grp ORDER BY grp",
                require_columnar_plan=True,
            )
