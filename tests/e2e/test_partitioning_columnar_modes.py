# =============================================================================
# tests/e2e/test_partitioning_columnar_modes.py — Partitioning & Columnar E2E
# =============================================================================
#
# End-to-end Tier-3 verification of Declarative Partitioning and the Three-Mode
# Columnar Storage stack over live PostgreSQL v3 wire (`psycopg3` + `psql`):
#   1. `PARTITION BY RANGE` / `LIST` / `HASH` with `DEFAULT` partitions,
#      tuple routing, cross-partition `UPDATE`, `DETACH` / `ATTACH PARTITION`,
#      and `EXPLAIN` static partition pruning + `PartitionAppend`.
#   2. Automatic time-interval partition creation (`partition_interval`,
#      `partition_precreate`, `retention`) inspected via `pg_inherits`.
#   3. `TIERED` mode (`columnar_mode = 'tiered'`): online seal/thaw between
#      `hot` and `cold`, live OLTP patch writes on a sealed partition, targeted
#      `VACUUM <table>;`, and `pg_catalog.rocksql_columnar_tables` (13 cols).
#   4. `APPEND_ONLY` mode (`USING pax`, `columnar_order_by`): bulk
#      direct-to-PAX insert + micro-batch stage insert + targeted `VACUUM`.
#   5. Live `psql \d+` on parent and child partitions + `server.restart()`
#      durability verification.
# =============================================================================

from __future__ import annotations

import psycopg
from conftest import RockSqlServer

_EXPECTED_COLUMNAR_TABLE_COLUMNS = [
    "table_id",
    "schema_name",
    "table_name",
    "parent_table_name",
    "columnar_mode",
    "storage_tier",
    "ledger_segments",
    "total_rows",
    "pax_disk_bytes",
    "patch_rows",
    "order_by",
    "tier_after",
    "retention",
]


def _explain_text(cur: psycopg.Cursor[object], sql: str) -> str:
    """Execute an EXPLAIN statement and join all plan lines into one string."""
    cur.execute(sql)
    return "\n".join(str(row[0]) for row in cur.fetchall())


def test_declarative_partitioning_pruning_and_psql_describe(
    server: RockSqlServer,
) -> None:
    """Verify RANGE/LIST/HASH + DEFAULT, auto-interval, ATTACH/DETACH, and \\d+."""
    with server.connect(autocommit=True) as conn, conn.cursor() as cur:
        # 1. RANGE partitioning with DEFAULT partition and cross-partition UPDATE.
        cur.execute(
            "CREATE TABLE orders_part ("
            "  order_id BIGINT NOT NULL,"
            "  region TEXT NOT NULL,"
            "  order_day DATE NOT NULL,"
            "  amount DOUBLE PRECISION NOT NULL,"
            "  PRIMARY KEY (order_id, order_day)"
            ") PARTITION BY RANGE (order_day)"
        )
        cur.execute(
            "CREATE TABLE orders_2026_q1 PARTITION OF orders_part "
            "FOR VALUES FROM ('2026-01-01') TO ('2026-04-01')"
        )
        cur.execute(
            "CREATE TABLE orders_2026_q2 PARTITION OF orders_part "
            "FOR VALUES FROM ('2026-04-01') TO ('2026-07-01')"
        )
        cur.execute(
            "CREATE TABLE orders_2026_q3 PARTITION OF orders_part "
            "FOR VALUES FROM ('2026-07-01') TO ('2026-10-01')"
        )
        cur.execute("CREATE TABLE orders_default PARTITION OF orders_part DEFAULT")

        cur.execute(
            "INSERT INTO orders_part (order_id, region, order_day, amount) "
            "SELECT "
            "  g, "
            "  CASE (g % 4) "
            "    WHEN 0 THEN 'us-east' WHEN 1 THEN 'eu-west' "
            "    WHEN 2 THEN 'ap-south' ELSE 'us-west' "
            "  END, "
            "  DATE '2026-01-01' + ((g * 7) % 360), "
            "  ((g % 250) + 12.50)::DOUBLE PRECISION "
            "FROM generate_series(1, 2000) AS g"
        )

        cur.execute(
            "UPDATE orders_part "
            "SET order_day = DATE '2026-08-15', amount = 999.99 "
            "WHERE order_id = 1 AND order_day = DATE '2026-01-08'"
        )
        cur.execute(
            "SELECT COUNT(*) FROM orders_2026_q3 "
            "WHERE order_id = 1 AND order_day = DATE '2026-08-15'"
        )
        assert cur.fetchone() == (1,)

        cur.execute("SELECT COUNT(*) FROM orders_default")
        default_row = cur.fetchone()
        assert default_row is not None and default_row[0] > 0

        cur.execute("SELECT COUNT(*) FROM orders_2026_q3")
        q3_row = cur.fetchone()
        assert q3_row is not None and q3_row[0] > 0
        q3_count = q3_row[0]

        cur.execute("ANALYZE orders_part")

        # Single-partition static pruning touches only Q2.
        single_plan = _explain_text(
            cur,
            "EXPLAIN SELECT COUNT(*) FROM orders_part "
            "WHERE order_day >= DATE '2026-04-10' "
            "AND order_day < DATE '2026-05-01'",
        )
        assert "orders_2026_q2" in single_plan, single_plan
        assert "orders_2026_q1" not in single_plan, single_plan
        assert "orders_2026_q3" not in single_plan, single_plan
        assert "orders_default" not in single_plan, single_plan

        # Multi-partition query emits PartitionAppend with static pruning count.
        multi_plan = _explain_text(
            cur,
            "EXPLAIN SELECT region, COUNT(*) FROM orders_part "
            "WHERE order_day >= DATE '2026-01-01' "
            "AND order_day < DATE '2026-06-01' "
            "GROUP BY region",
        )
        assert "PartitionAppend on orders_part (partitions=2/4, pruned_static=2" in (
            multi_plan
        ), multi_plan

        # Zero-copy DETACH and re-ATTACH PARTITION.
        cur.execute("ALTER TABLE orders_part DETACH PARTITION orders_2026_q3")
        cur.execute("SELECT COUNT(*) FROM orders_part")
        assert cur.fetchone() == (2000 - q3_count,)
        cur.execute("SELECT COUNT(*) FROM orders_2026_q3")
        assert cur.fetchone() == (q3_count,)

        cur.execute(
            "ALTER TABLE orders_part ATTACH PARTITION orders_2026_q3 "
            "FOR VALUES FROM ('2026-07-01') TO ('2026-10-01')"
        )
        cur.execute("SELECT COUNT(*) FROM orders_part")
        assert cur.fetchone() == (2000,)

        # 2. LIST partitioning with DEFAULT partition.
        cur.execute(
            "CREATE TABLE region_events ("
            "  id INT NOT NULL, region TEXT NOT NULL, val INT NOT NULL"
            ") PARTITION BY LIST (region)"
        )
        cur.execute(
            "CREATE TABLE region_events_amer PARTITION OF region_events "
            "FOR VALUES IN ('us', 'ca')"
        )
        cur.execute(
            "CREATE TABLE region_events_emea PARTITION OF region_events "
            "FOR VALUES IN ('eu', 'uk')"
        )
        cur.execute(
            "CREATE TABLE region_events_other PARTITION OF region_events DEFAULT"
        )
        cur.execute(
            "INSERT INTO region_events VALUES "
            "(1, 'us', 10), (2, 'eu', 20), (3, 'ap', 30)"
        )
        cur.execute("SELECT COUNT(*) FROM region_events_amer")
        assert cur.fetchone() == (1,)
        cur.execute("SELECT COUNT(*) FROM region_events_emea")
        assert cur.fetchone() == (1,)
        cur.execute("SELECT COUNT(*) FROM region_events_other")
        assert cur.fetchone() == (1,)

        # 3. HASH partitioning.
        cur.execute(
            "CREATE TABLE hash_buckets ("
            "  user_id INT NOT NULL, score INT NOT NULL"
            ") PARTITION BY HASH (user_id)"
        )
        cur.execute(
            "CREATE TABLE hash_buckets_0 PARTITION OF hash_buckets "
            "FOR VALUES WITH (MODULUS 2, REMAINDER 0)"
        )
        cur.execute(
            "CREATE TABLE hash_buckets_1 PARTITION OF hash_buckets "
            "FOR VALUES WITH (MODULUS 2, REMAINDER 1)"
        )
        cur.execute(
            "INSERT INTO hash_buckets SELECT g, g * 10 FROM generate_series(1, 200) AS g"
        )
        cur.execute("SELECT COUNT(*) FROM hash_buckets_0")
        b0 = cur.fetchone()
        cur.execute("SELECT COUNT(*) FROM hash_buckets_1")
        b1 = cur.fetchone()
        assert b0 is not None and b1 is not None
        assert b0[0] > 0 and b1[0] > 0
        assert b0[0] + b1[0] == 200

        # 4. Auto-interval partition creation via reloptions.
        cur.execute(
            "CREATE TABLE sensor_stream ("
            "  ts TIMESTAMPTZ NOT NULL,"
            "  sensor_id INT NOT NULL,"
            "  temp_c DOUBLE PRECISION NOT NULL"
            ") PARTITION BY RANGE (ts) WITH ("
            "  partition_interval = '1 day',"
            "  partition_precreate = 2,"
            "  retention = '30 days'"
            ")"
        )
        cur.execute(
            "INSERT INTO sensor_stream (ts, sensor_id, temp_c) VALUES "
            "('2026-06-01 08:15:00+00', 101, 22.4),"
            "('2026-06-02 09:00:00+00', 101, 23.0),"
            "('2026-06-03 18:45:00+00', 103, 21.8)"
        )
        cur.execute(
            "SELECT c.relname, pg_get_expr(c.relpartbound, c.oid) "
            "FROM pg_catalog.pg_inherits i "
            "JOIN pg_catalog.pg_class p ON p.oid = i.inhparent "
            "JOIN pg_catalog.pg_class c ON c.oid = i.inhrelid "
            "WHERE p.relname = 'sensor_stream' "
            "ORDER BY c.relname"
        )
        auto_parts = cur.fetchall()
        assert len(auto_parts) >= 3, auto_parts
        assert all("FOR VALUES FROM" in str(row[1]) for row in auto_parts)

    # 5. Live psql `\d+` on parent, range child, and default child partitions.
    rc_parent, out_parent = server.run_psql("\\d+ orders_part", aligned=True)
    assert rc_parent == 0, out_parent
    assert "ERROR" not in out_parent, out_parent
    for token in (
        "orders_part",
        "partition key: range (order_day)",
        "partitions:",
        "for values from ('2026-01-01') to ('2026-04-01')",
        "default",
    ):
        assert token in out_parent.lower(), out_parent

    rc_child, out_child = server.run_psql("\\d+ orders_2026_q1", aligned=True)
    assert rc_child == 0, out_child
    assert "ERROR" not in out_child, out_child
    for token in (
        "orders_2026_q1",
        "partition of:",
        "for values from ('2026-01-01') to ('2026-04-01')",
        "partition constraint:",
        "order_day >= '2026-01-01'::date",
        "order_day < '2026-04-01'::date",
    ):
        assert token in out_child.lower(), out_child

    rc_def, out_def = server.run_psql("\\d+ orders_default", aligned=True)
    assert rc_def == 0, out_def
    assert "ERROR" not in out_def, out_def
    for token in (
        "orders_default",
        "partition of:",
        "default",
        "partition constraint: not (",
    ):
        assert token in out_def.lower(), out_def


def test_tiered_and_append_only_columnar_modes_and_restart(
    server: RockSqlServer,
) -> None:
    """Verify TIERED seal/thaw, APPEND_ONLY USING pax, telemetry, and restart."""
    with server.connect(autocommit=True) as conn, conn.cursor() as cur:
        # Verify `pax` table access method is registered (`oid = 3301`).
        cur.execute(
            "SELECT oid, amname, amtype FROM pg_catalog.pg_am WHERE amname = 'pax'"
        )
        assert cur.fetchone() == (3301, "pax", "t")

        # 1. TIERED hot/cold partitioned table.
        cur.execute(
            "CREATE TABLE metrics_tiered ("
            "  metric_id BIGINT NOT NULL,"
            "  ts TIMESTAMPTZ NOT NULL,"
            "  host_id INT NOT NULL,"
            "  cpu_pct DOUBLE PRECISION NOT NULL,"
            "  PRIMARY KEY (metric_id, ts)"
            ") PARTITION BY RANGE (ts) WITH ("
            "  columnar_mode = 'tiered',"
            "  columnar_order_by = 'ts',"
            "  columnar_tier_after = '7 days'"
            ")"
        )
        cur.execute(
            "CREATE TABLE metrics_tiered_jan PARTITION OF metrics_tiered "
            "FOR VALUES FROM ('2026-01-01 00:00:00+00') "
            "TO ('2026-02-01 00:00:00+00')"
        )
        cur.execute(
            "CREATE TABLE metrics_tiered_feb PARTITION OF metrics_tiered "
            "FOR VALUES FROM ('2026-02-01 00:00:00+00') "
            "TO ('2026-03-01 00:00:00+00')"
        )
        cur.execute(
            "INSERT INTO metrics_tiered (metric_id, ts, host_id, cpu_pct) "
            "SELECT g, "
            "  TIMESTAMPTZ '2026-01-01 00:00:00+00' + ((g % 30) * INTERVAL '1 day'), "
            "  (g % 32) + 1, "
            "  15.0 + (g % 70) "
            "FROM generate_series(1, 5000) AS g"
        )
        cur.execute(
            "INSERT INTO metrics_tiered (metric_id, ts, host_id, cpu_pct) "
            "SELECT 5000 + g, "
            "  TIMESTAMPTZ '2026-02-01 00:00:00+00' + ((g % 25) * INTERVAL '1 day'), "
            "  (g % 32) + 1, "
            "  20.0 + (g % 60) "
            "FROM generate_series(1, 5000) AS g"
        )

        # Seal Jan partition online HOT -> COLD.
        cur.execute("ALTER TABLE metrics_tiered_jan SET (columnar_tier = 'cold')")

        # Apply live OLTP overlay writes (`S_patch`) onto the sealed COLD partition.
        cur.execute(
            "UPDATE metrics_tiered SET cpu_pct = 99.5 "
            "WHERE metric_id = 42 AND ts = TIMESTAMPTZ '2026-01-13 00:00:00+00'"
        )
        cur.execute(
            "DELETE FROM metrics_tiered "
            "WHERE metric_id = 43 AND ts = TIMESTAMPTZ '2026-01-14 00:00:00+00'"
        )
        cur.execute(
            "INSERT INTO metrics_tiered VALUES "
            "(99999, '2026-01-15 12:00:00+00', 7, 88.8)"
        )

        # Targeted VACUUM compacts `S_patch` back into pure PAX.
        cur.execute("VACUUM metrics_tiered_jan")

        cur.execute(
            "SELECT * FROM pg_catalog.rocksql_columnar_tables "
            "WHERE table_name IN ('metrics_tiered_jan', 'metrics_tiered_feb') "
            "ORDER BY table_name"
        )
        assert cur.description is not None
        col_names = [desc.name for desc in cur.description]
        assert len(col_names) == 13
        assert col_names == _EXPECTED_COLUMNAR_TABLE_COLUMNS

        tiered_rows = [dict(zip(col_names, row, strict=True)) for row in cur.fetchall()]
        assert len(tiered_rows) == 2
        feb_row, jan_row = tiered_rows
        assert jan_row["table_name"] == "metrics_tiered_jan"
        assert jan_row["columnar_mode"] == "tiered"
        assert jan_row["storage_tier"] == "cold"
        assert jan_row["total_rows"] == 5000
        assert jan_row["patch_rows"] == 0
        assert jan_row["pax_disk_bytes"] > 0
        assert feb_row["table_name"] == "metrics_tiered_feb"
        assert feb_row["columnar_mode"] == "tiered"
        assert feb_row["storage_tier"] == "hot"

        cur.execute("SELECT COUNT(*), SUM(cpu_pct) FROM metrics_tiered")
        expected_tiered_agg = cur.fetchone()

        # Thaw back to HOT and verify exact parity, then re-seal to COLD.
        cur.execute("ALTER TABLE metrics_tiered_jan SET (columnar_tier = 'hot')")
        cur.execute(
            "SELECT storage_tier FROM pg_catalog.rocksql_columnar_tables "
            "WHERE table_name = 'metrics_tiered_jan'"
        )
        assert cur.fetchone() == ("hot",)
        cur.execute("SELECT COUNT(*), SUM(cpu_pct) FROM metrics_tiered")
        assert cur.fetchone() == expected_tiered_agg

        cur.execute("ALTER TABLE metrics_tiered_jan SET (columnar_tier = 'cold')")

        # 2. APPEND_ONLY (`USING pax`, `columnar_order_by`, targeted VACUUM).
        cur.execute(
            "CREATE TABLE telemetry_ao ("
            "  ts TIMESTAMPTZ NOT NULL,"
            "  host_id INT NOT NULL,"
            "  status INT NOT NULL,"
            "  bytes_in BIGINT NOT NULL,"
            "  msg TEXT NOT NULL"
            ") PARTITION BY RANGE (ts) USING pax WITH ("
            "  columnar_order_by = 'ts, host_id',"
            "  partition_interval = '1 day'"
            ")"
        )
        # Bulk insert (>= 4,096 rows) writes directly to PAX.
        cur.execute(
            "INSERT INTO telemetry_ao (ts, host_id, status, bytes_in, msg) "
            "SELECT "
            "  TIMESTAMPTZ '2026-06-10 00:00:00+00' + ((g % 86400) * INTERVAL '1 second'), "
            "  (g % 64) + 1, "
            "  CASE WHEN g % 20 = 0 THEN 500 ELSE 200 END, "
            "  (g % 4096) * 16, "
            "  'bulk_direct_pax_' || (g % 50)::TEXT "
            "FROM generate_series(1, 8192) AS g"
        )
        # Micro-batch lands in `S_stage`.
        cur.execute(
            "INSERT INTO telemetry_ao (ts, host_id, status, bytes_in, msg) VALUES "
            "('2026-06-10 23:59:55+00', 1, 200, 1024, 'stage_1'),"
            "('2026-06-10 23:59:56+00', 2, 503, 2048, 'stage_2'),"
            "('2026-06-10 23:59:57+00', 3, 200, 512, 'stage_3')"
        )
        cur.execute("ANALYZE telemetry_ao")
        cur.execute("VACUUM telemetry_ao")

        cur.execute(
            "SELECT status, COUNT(*), SUM(bytes_in) FROM telemetry_ao "
            "GROUP BY status ORDER BY status"
        )
        expected_ao_agg = cur.fetchall()
        assert sum(row[1] for row in expected_ao_agg) == 8195

        cur.execute(
            "SELECT columnar_mode, ledger_segments, total_rows, pax_disk_bytes, order_by "
            "FROM pg_catalog.rocksql_columnar_tables "
            "WHERE parent_table_name = 'telemetry_ao' OR table_name = 'telemetry_ao'"
        )
        ao_rows = cur.fetchall()
        assert len(ao_rows) >= 1
        assert any(row[0] == "append_only" and row[2] == 8195 for row in ao_rows), (
            ao_rows
        )
        assert any(
            "ts" in str(row[4]) and "host_id" in str(row[4]) for row in ao_rows
        ), ao_rows

    # 3. Verify `psql \d+` on tiered child partition shows partition metadata.
    rc_jan, out_jan = server.run_psql("\\d+ metrics_tiered_jan", aligned=True)
    assert rc_jan == 0, out_jan
    assert "ERROR" not in out_jan, out_jan
    for token in ("metrics_tiered_jan", "partition of:", "partition constraint:"):
        assert token in out_jan.lower(), out_jan

    # 4. Restart durability across cold/hot tiered and append_only tables.
    server.restart()

    with server.connect(autocommit=True) as conn, conn.cursor() as cur:
        cur.execute("SELECT COUNT(*), SUM(cpu_pct) FROM metrics_tiered")
        assert cur.fetchone() == expected_tiered_agg

        cur.execute(
            "SELECT storage_tier, total_rows "
            "FROM pg_catalog.rocksql_columnar_tables "
            "WHERE table_name = 'metrics_tiered_jan'"
        )
        assert cur.fetchone() == ("cold", 5000)

        cur.execute(
            "SELECT status, COUNT(*), SUM(bytes_in) FROM telemetry_ao "
            "GROUP BY status ORDER BY status"
        )
        assert cur.fetchall() == expected_ao_agg
