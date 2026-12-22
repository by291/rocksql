# =============================================================================
# tests/e2e/test_timeseries_cagg.py — Time-Series & Continuous Aggregate E2E
# =============================================================================
#
# End-to-end Tier-3 verification of RockSQL's Time-Series stack over live TCP
# PostgreSQL v3 wire connections (`psycopg3`):
#   1. `time_bucket`, `time_bucket_gapfill` (`locf`, `interpolate`),
#      `first`, `last`, `counter_delta`, and `rate` (including counter reset).
#   2. `CREATE MATERIALIZED VIEW ... WITH (continuous = on, realtime = on)`,
#      `rocksql_refresh_continuous_aggregate`, `EXPLAIN` dead-branch elimination,
#      and incremental `REFRESH MATERIALIZED VIEW CONCURRENTLY`.
#   3. `pg_catalog.rocksql_continuous_aggregates` (14 cols) and
#      `pg_catalog.rocksql_pax_encoding_stats` (11 cols).
#   4. `GLOBAL_ADMIN` GUCs `rocksql.cagg_refresh_interval_ms` and
#      `rocksql.pax_enable_ts_codecs` (`SHOW`, `SET`, cross-session visibility,
#      `SET LOCAL` rejection, `RESET`).
#   5. Clean `server.restart()` durability and post-restart parity.
# =============================================================================

from __future__ import annotations

import math

import psycopg
import pytest
from conftest import RockSqlServer

_EXPECTED_CAGG_COLUMNS = [
    "schema_name",
    "view_name",
    "source_table",
    "bucket_width",
    "realtime",
    "is_populated",
    "materialized_watermark",
    "pending_dirty_ranges",
    "refresh_interval_ms",
    "refresh_lag_ms",
    "last_refresh_commit_ts",
    "backing_partitions",
    "backing_pax_segments",
    "backing_pax_bytes",
]

_EXPECTED_PAX_ENCODING_COLUMNS = [
    "table_id",
    "schema_name",
    "table_name",
    "columnar_mode",
    "column_name",
    "encoding",
    "mini_block_count",
    "row_count",
    "encoded_bytes",
    "compressed_bytes",
    "compression_ratio",
]


def _explain_text(cur: psycopg.Cursor[object], sql: str) -> str:
    """Execute an EXPLAIN statement and join all plan lines into one string."""
    cur.execute(sql)
    return "\n".join(str(row[0]) for row in cur.fetchall())


def test_timeseries_functions_cagg_telemetry_gucs_and_restart(
    server: RockSqlServer,
) -> None:
    """Verify TS analytics, CAGG lifecycle, 14/11-col views, GUCs, and restart."""
    with server.connect(autocommit=True) as conn, conn.cursor() as cur:
        # 1. Create partitioned APPEND_ONLY (`USING pax`) sensor table.
        cur.execute(
            "CREATE TABLE sensor_readings ("
            "  ts TIMESTAMP NOT NULL,"
            "  device_id INT NOT NULL,"
            "  temp_c DOUBLE PRECISION NOT NULL,"
            "  humidity DOUBLE PRECISION NOT NULL"
            ") PARTITION BY RANGE (ts) "
            "USING pax WITH ("
            "  partition_interval = '1 day',"
            "  columnar_order_by = 'device_id, ts',"
            "  retention = '3650 days'"
            ")"
        )

        # Seed 48 hours across 3 devices, omitting g=3 so device 1 has a gap
        # in the [03:00, 06:00) 3-hour bucket.
        cur.execute(
            "INSERT INTO sensor_readings "
            "SELECT "
            "  '2025-06-01 00:05:00'::timestamp + (g::text || ' hours')::interval, "
            "  (g % 3) + 1, "
            "  20.0 + ((g % 12) * 0.5), "
            "  50.0 + ((g % 6) * 1.25) "
            "FROM generate_series(0, 47) AS g "
            "WHERE NOT (g = 3)"
        )
        cur.execute("VACUUM sensor_readings")

        # Verify `first` and `last`.
        cur.execute(
            "SELECT device_id, first(temp_c, ts), last(temp_c, ts), COUNT(*) "
            "FROM sensor_readings GROUP BY device_id ORDER BY device_id"
        )
        fl_rows = cur.fetchall()
        assert len(fl_rows) == 3
        assert fl_rows[0] == (1, 20.0, 24.5, 15)

        # Verify `time_bucket_gapfill` with `locf` and `interpolate`.
        cur.execute(
            "SELECT "
            "  time_bucket_gapfill("
            "    '3 hours', ts, "
            "    '2025-06-01 00:00:00'::timestamp, "
            "    '2025-06-01 12:00:00'::timestamp"
            "  ) AS bucket, "
            "  AVG(temp_c) AS raw_avg, "
            "  locf(AVG(temp_c)) AS locf_temp, "
            "  interpolate(AVG(temp_c)) AS interp_temp "
            "FROM sensor_readings "
            "WHERE device_id = 1 "
            "  AND ts >= '2025-06-01 00:00:00' "
            "  AND ts < '2025-06-01 12:00:00' "
            "GROUP BY 1 ORDER BY 1"
        )
        gap_rows = cur.fetchall()
        assert len(gap_rows) == 4
        assert gap_rows[0][1] == pytest.approx(20.0)
        assert gap_rows[1][1] is None
        assert gap_rows[1][2] == pytest.approx(20.0)  # locf carries 20.0 forward
        assert gap_rows[1][3] == pytest.approx(21.5)  # midpoint of 20.0 and 23.0
        assert gap_rows[2][1] == pytest.approx(23.0)
        assert gap_rows[3][1] == pytest.approx(24.5)

        # Verify `counter_delta` and `rate` (including counter reset and 1-row device).
        cur.execute(
            "CREATE TABLE net_counters ("
            "  id INT PRIMARY KEY,"
            "  dev INT NOT NULL,"
            "  ts TIMESTAMP NOT NULL,"
            "  bytes DOUBLE PRECISION NOT NULL"
            ")"
        )
        cur.execute(
            "INSERT INTO net_counters VALUES "
            "(1, 1, '2025-06-01 00:00:00', 100.0),"
            "(2, 1, '2025-06-01 00:00:10', 250.0),"
            "(3, 1, '2025-06-01 00:00:20', 50.0),"
            "(4, 1, '2025-06-01 00:00:30', 200.0),"
            "(5, 2, '2025-06-01 00:00:00', 77.0)"
        )
        cur.execute(
            "SELECT dev, counter_delta(bytes, ts), rate(bytes, ts) "
            "FROM net_counters GROUP BY dev ORDER BY dev"
        )
        counter_rows = cur.fetchall()
        assert len(counter_rows) == 2
        assert counter_rows[0][0] == 1
        assert counter_rows[0][1] == pytest.approx(350.0)
        assert math.isclose(float(counter_rows[0][2]), 350.0 / 30.0, rel_tol=1e-9)
        assert counter_rows[1][0] == 2
        assert counter_rows[1][1] == pytest.approx(0.0)
        assert counter_rows[1][2] is None

        # 2. Continuous Aggregate (`WITH (continuous = on, realtime = on)`).
        cur.execute(
            "CREATE MATERIALIZED VIEW mv_sensor_hourly WITH ("
            "  continuous = on,"
            "  realtime = on,"
            "  refresh_interval = '5 minutes',"
            "  refresh_lag = '0 seconds',"
            "  partition_interval = '1 day',"
            "  columnar_tier_after = '7 days',"
            "  retention = '3650 days'"
            ") AS "
            "SELECT "
            "  time_bucket('1 hour', ts) AS bucket, "
            "  device_id, "
            "  COUNT(*) AS sample_count, "
            "  AVG(temp_c) AS avg_temp, "
            "  MIN(temp_c) AS min_temp, "
            "  MAX(temp_c) AS max_temp "
            "FROM sensor_readings "
            "GROUP BY 1, 2 "
            "WITH NO DATA"
        )

        cur.execute(
            "SELECT rocksql_refresh_continuous_aggregate("
            "  'mv_sensor_hourly', "
            "  '2025-06-01 00:00:00'::timestamp, "
            "  '2025-06-02 00:00:00'::timestamp"
            ")"
        )
        refreshed = cur.fetchone()
        assert refreshed is not None and refreshed[0] > 0

        # Verify EXPLAIN dead-branch folding on historical vs tail slices.
        hist_plan = _explain_text(
            cur,
            "EXPLAIN SELECT bucket, device_id, avg_temp "
            "FROM mv_sensor_hourly WHERE bucket < '2025-06-02 00:00:00'",
        )
        assert "sensor_readings" not in hist_plan, hist_plan

        tail_plan = _explain_text(
            cur,
            "EXPLAIN SELECT bucket, device_id, avg_temp "
            "FROM mv_sensor_hourly WHERE bucket >= '2025-06-02 00:00:00'",
        )
        assert "__cagg_" not in tail_plan, tail_plan

        # Realtime fusion parity against raw ground-truth query.
        mv_sql = (
            "SELECT bucket, device_id, sample_count, avg_temp, min_temp, max_temp "
            "FROM mv_sensor_hourly ORDER BY bucket, device_id"
        )
        raw_sql = (
            "SELECT time_bucket('1 hour', ts) AS bucket, device_id, "
            "  COUNT(*), AVG(temp_c), MIN(temp_c), MAX(temp_c) "
            "FROM sensor_readings GROUP BY 1, 2 ORDER BY 1, 2"
        )
        cur.execute(mv_sql)
        mv_before = cur.fetchall()
        cur.execute(raw_sql)
        assert mv_before == cur.fetchall()

        # Late-arriving correction + new future bucket + concurrent refresh.
        cur.execute(
            "INSERT INTO sensor_readings VALUES "
            "('2025-06-01 00:35:00', 1, 25.0, 55.0),"
            "('2025-06-03 00:15:00', 1, 21.5, 51.0)"
        )
        cur.execute("REFRESH MATERIALIZED VIEW CONCURRENTLY mv_sensor_hourly")

        cur.execute(mv_sql)
        expected_mv_rows = cur.fetchall()
        cur.execute(raw_sql)
        assert expected_mv_rows == cur.fetchall()

        # 3. Verify 14-column `pg_catalog.rocksql_continuous_aggregates`.
        cur.execute(
            "SELECT * FROM pg_catalog.rocksql_continuous_aggregates "
            "WHERE view_name = 'mv_sensor_hourly'"
        )
        assert cur.description is not None
        cagg_cols = [desc.name for desc in cur.description]
        assert len(cagg_cols) == 14
        assert cagg_cols == _EXPECTED_CAGG_COLUMNS

        cagg_rows = cur.fetchall()
        assert len(cagg_rows) == 1
        cagg = dict(zip(cagg_cols, cagg_rows[0], strict=True))
        assert cagg["schema_name"] == "public"
        assert cagg["view_name"] == "mv_sensor_hourly"
        assert "sensor_readings" in str(cagg["source_table"])
        assert cagg["realtime"] is True
        assert cagg["is_populated"] is True
        assert cagg["materialized_watermark"] is not None
        assert cagg["backing_partitions"] >= 1

        # 4. Verify 11-column `pg_catalog.rocksql_pax_encoding_stats`.
        cur.execute("VACUUM sensor_readings")
        cur.execute(
            "SELECT * FROM pg_catalog.rocksql_pax_encoding_stats "
            "WHERE table_name LIKE 'sensor_readings%' "
            "ORDER BY table_name, column_name, encoding"
        )
        assert cur.description is not None
        enc_cols = [desc.name for desc in cur.description]
        assert len(enc_cols) == 11
        assert enc_cols == _EXPECTED_PAX_ENCODING_COLUMNS

        enc_rows = [dict(zip(enc_cols, row, strict=True)) for row in cur.fetchall()]
        assert len(enc_rows) > 0
        assert all(row["row_count"] > 0 for row in enc_rows)
        assert all(row["encoded_bytes"] > 0 for row in enc_rows)
        assert all(row["compressed_bytes"] > 0 for row in enc_rows)

        # 5. Verify GLOBAL_ADMIN GUCs across two independent wire sessions.
        cur.execute("SHOW rocksql.cagg_refresh_interval_ms")
        assert cur.fetchone() == ("5000",)
        cur.execute("SHOW rocksql.pax_enable_ts_codecs")
        assert cur.fetchone() == ("on",)

        with pytest.raises(psycopg.Error):
            cur.execute("SET LOCAL rocksql.cagg_refresh_interval_ms = 500")
        with pytest.raises(psycopg.Error):
            cur.execute("SET LOCAL rocksql.pax_enable_ts_codecs = off")

        cur.execute("SET rocksql.cagg_refresh_interval_ms = 12000")
        cur.execute("SET rocksql.pax_enable_ts_codecs = off")

        with server.connect(autocommit=True) as conn2, conn2.cursor() as cur2:
            cur2.execute("SHOW rocksql.cagg_refresh_interval_ms")
            assert cur2.fetchone() == ("12000",)
            cur2.execute("SHOW rocksql.pax_enable_ts_codecs")
            assert cur2.fetchone() == ("off",)

        cur.execute("RESET rocksql.cagg_refresh_interval_ms")
        cur.execute("RESET rocksql.pax_enable_ts_codecs")
        cur.execute("SHOW rocksql.cagg_refresh_interval_ms")
        assert cur.fetchone() == ("5000",)
        cur.execute("SHOW rocksql.pax_enable_ts_codecs")
        assert cur.fetchone() == ("on",)

    # 6. Restart durability across raw PAX table and continuous aggregate.
    server.restart()

    with server.connect(autocommit=True) as conn, conn.cursor() as cur:
        cur.execute(mv_sql)
        assert cur.fetchall() == expected_mv_rows

        cur.execute(
            "SELECT realtime, is_populated, backing_partitions "
            "FROM pg_catalog.rocksql_continuous_aggregates "
            "WHERE view_name = 'mv_sensor_hourly'"
        )
        post_cagg = cur.fetchone()
        assert post_cagg is not None
        assert post_cagg[0] is True
        assert post_cagg[1] is True
        assert post_cagg[2] >= 1

        cur.execute("SELECT COUNT(*) FROM sensor_readings")
        assert cur.fetchone() == (49,)
