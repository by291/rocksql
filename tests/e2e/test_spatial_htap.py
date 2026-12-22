# =============================================================================
# tests/e2e/test_spatial_htap.py — Live PostgreSQL Wire Spatial HTAP E2E
# =============================================================================
#
# End-to-end Tier-3 verification of RockSQL's native Spatial HTAP engine over
# live TCP PostgreSQL v3 wire connections (`psycopg3` + `psql`):
#   1. `GEOMETRY(Point|Polygon, 4326)` EWKB hex wire round-trip and
#      parameterized `ST_AsBinary` / `ST_GeomFromWKB` binary round-trip.
#   2. `CREATE INDEX ... USING gist (geom) WITH (node_capacity = 16)`,
#      `pg_catalog.pg_am` registration, and `pg_catalog.rocksql_spatial_indexes`
#      (all 19 columns and live telemetry values).
#   3. `EXPLAIN` / `EXPLAIN (ANALYZE, BUFFERS)` verifying `SpatialIndexScan`
#      for `ST_DWithin`, `&&`, and `<->` KNN, plus `SpatialJoin` parity against
#      `SET spatial.enable_join = off` (`NestedLoopJoin`).
#   4. Live `psql` `\d <table>` and `\di` metadata inspection.
#   5. Clean `server.restart()` durability and post-restart query/plan parity.
# =============================================================================

from __future__ import annotations

import psycopg
from conftest import RockSqlServer

_EXPECTED_SPATIAL_INDEX_COLUMNS = [
    "table_id",
    "index_id",
    "schema_name",
    "table_name",
    "index_name",
    "artifact_id",
    "state",
    "opclass",
    "node_capacity",
    "applied_ts",
    "visible_ts",
    "lag_ts",
    "live_items",
    "empty_items",
    "delta_versions",
    "index_bytes",
    "uniform_srid",
    "compaction_count",
    "reload_count",
]


def _explain_text(cur: psycopg.Cursor[object], sql: str) -> str:
    """Execute an EXPLAIN statement and join all plan lines into one string."""
    cur.execute(sql)
    return "\n".join(str(row[0]) for row in cur.fetchall())


def test_spatial_ewkb_gist_explain_psql_and_restart(server: RockSqlServer) -> None:
    """Verify EWKB round-trip, GiST telemetry, EXPLAIN plans, psql, and restart."""
    with server.connect(autocommit=True) as conn, conn.cursor() as cur:
        cur.execute(
            "CREATE TABLE districts ("
            "  district_id INT PRIMARY KEY,"
            "  district_name TEXT NOT NULL,"
            "  geom GEOMETRY(Polygon, 4326) NOT NULL"
            ")"
        )
        cur.execute(
            "CREATE TABLE pois ("
            "  poi_id INT PRIMARY KEY,"
            "  name TEXT NOT NULL,"
            "  category TEXT NOT NULL,"
            "  geom GEOMETRY(Point, 4326) NOT NULL"
            ")"
        )

        # Seed a 4x4 grid of urban districts covering [116.0, 117.0] x [39.5, 40.5].
        cur.execute(
            "INSERT INTO districts (district_id, district_name, geom) "
            "SELECT "
            "  (gy * 4) + gx + 1, "
            "  'district_' || ((gy * 4) + gx + 1)::TEXT, "
            "  ST_MakeEnvelope("
            "    116.00 + gx * 0.25 + 0.01, "
            "    39.50 + gy * 0.25 + 0.01, "
            "    116.00 + (gx + 1) * 0.25 - 0.01, "
            "    39.50 + (gy + 1) * 0.25 - 0.01, "
            "    4326"
            "  ) "
            "FROM generate_series(0, 3) AS gy, "
            "     generate_series(0, 3) AS gx"
        )

        # Seed 2,000 distributed POIs across 5 categories.
        cur.execute(
            "INSERT INTO pois (poi_id, name, category, geom) "
            "SELECT "
            "  g, "
            "  'POI #' || g::TEXT, "
            "  CASE (g % 5) "
            "    WHEN 0 THEN 'cafe' "
            "    WHEN 1 THEN 'restaurant' "
            "    WHEN 2 THEN 'hotel' "
            "    WHEN 3 THEN 'park' "
            "    ELSE 'shop' "
            "  END, "
            "  ST_SetSRID("
            "    ST_MakePoint("
            "      116.02 + ((g * 37 + (g / 5) * 19) % 960) / 1000.0, "
            "      39.52 + ((g * 53 + (g / 7) * 23) % 960) / 1000.0"
            "    ), "
            "    4326"
            "  ) "
            "FROM generate_series(1, 2000) AS g"
        )

        # 1. GEOMETRY EWKB hex wire round-trip and WKB bytea parameter round-trip.
        cur.execute(
            "SELECT geom, ST_AsEWKT(geom), ST_AsBinary(geom) FROM pois WHERE poi_id = 1"
        )
        ewkb_row = cur.fetchone()
        assert ewkb_row is not None
        raw_ewkb_hex, orig_ewkt, raw_wkb = ewkb_row
        assert isinstance(raw_ewkb_hex, str)
        assert raw_ewkb_hex.lower().startswith("0101000020e6100000")
        assert isinstance(raw_wkb, (bytes, memoryview))

        cur.execute(
            "SELECT ST_AsEWKT(%s::geometry), "
            "       ST_SRID(%s::geometry), "
            "       ST_Equals(%s::geometry, ST_GeomFromWKB(%s, 4326))",
            (raw_ewkb_hex, raw_ewkb_hex, raw_ewkb_hex, bytes(raw_wkb)),
        )
        rt_row = cur.fetchone()
        assert rt_row is not None
        assert rt_row[0] == orig_ewkt
        assert rt_row[1] == 4326
        assert rt_row[2] is True

        # 2. Build Sidecar STR-Tree index (`USING gist`) and collect stats.
        cur.execute(
            "CREATE INDEX idx_pois_geom ON pois USING gist (geom) "
            "WITH (node_capacity = 16)"
        )
        cur.execute("ANALYZE pois")
        cur.execute("ANALYZE districts")

        cur.execute("SELECT amname, oid FROM pg_catalog.pg_am WHERE amname = 'gist'")
        assert cur.fetchone() == ("gist", 783)

        cur.execute(
            "SELECT * FROM pg_catalog.rocksql_spatial_indexes WHERE table_name = 'pois'"
        )
        assert cur.description is not None
        col_names = [desc.name for desc in cur.description]
        assert len(col_names) == 19
        assert col_names == _EXPECTED_SPATIAL_INDEX_COLUMNS

        idx_rows = cur.fetchall()
        assert len(idx_rows) == 1
        tel = dict(zip(col_names, idx_rows[0], strict=True))
        assert tel["schema_name"] == "public"
        assert tel["table_name"] == "pois"
        assert tel["index_name"] == "idx_pois_geom"
        assert tel["state"] == "READY"
        assert tel["node_capacity"] == 16
        assert tel["lag_ts"] == 0
        assert tel["live_items"] == 2000
        assert tel["empty_items"] == 0
        assert tel["index_bytes"] > 0
        assert tel["uniform_srid"] == 4326

        # 3. EXPLAIN plans verifying SpatialIndexScan (`ST_DWithin`, `&&`, `<->`).
        dwithin_sql = (
            "SELECT poi_id FROM pois "
            "WHERE ST_DWithin("
            "  geom, ST_SetSRID(ST_MakePoint(116.40, 39.90), 4326), 0.04"
            ") ORDER BY poi_id"
        )
        dwithin_plan = _explain_text(cur, f"EXPLAIN {dwithin_sql}")
        assert "SpatialIndexScan on pois using idx_pois_geom" in dwithin_plan, (
            dwithin_plan
        )
        assert "mode=filter" in dwithin_plan, dwithin_plan
        cur.execute(dwithin_sql)
        dwithin_rows = cur.fetchall()
        assert len(dwithin_rows) > 0

        bbox_sql = (
            "SELECT poi_id FROM pois "
            "WHERE geom && ST_MakeEnvelope(116.35, 39.85, 116.45, 39.95, 4326) "
            "ORDER BY poi_id"
        )
        bbox_plan = _explain_text(cur, f"EXPLAIN {bbox_sql}")
        assert "SpatialIndexScan on pois using idx_pois_geom" in bbox_plan, bbox_plan
        assert "mode=filter" in bbox_plan, bbox_plan
        cur.execute(bbox_sql)
        bbox_rows = cur.fetchall()
        assert len(bbox_rows) > 0

        knn_sql = (
            "SELECT poi_id, name FROM pois "
            "WHERE category = 'cafe' "
            "ORDER BY geom <-> ST_SetSRID(ST_MakePoint(116.40, 39.90), 4326) "
            "LIMIT 5"
        )
        knn_plan = _explain_text(cur, f"EXPLAIN {knn_sql}")
        assert "SpatialIndexScan on pois using idx_pois_geom" in knn_plan, knn_plan
        assert "mode=knn" in knn_plan, knn_plan
        cur.execute(knn_sql)
        knn_rows = cur.fetchall()
        assert len(knn_rows) == 5

        # 4. EXPLAIN verifying native SpatialJoin + parity vs NestedLoopJoin.
        join_sql = (
            "SELECT d.district_name, COUNT(*) AS poi_count "
            "FROM pois p "
            "JOIN districts d ON ST_Within(p.geom, d.geom) "
            "GROUP BY d.district_name "
            "ORDER BY d.district_name"
        )
        join_plan = _explain_text(cur, f"EXPLAIN (ANALYZE, BUFFERS) {join_sql}")
        assert "SpatialJoin [INNER]" in join_plan, join_plan
        cur.execute(join_sql)
        join_rows = cur.fetchall()
        assert len(join_rows) > 0

        cur.execute("SET spatial.enable_join = off")
        nlj_plan = _explain_text(cur, f"EXPLAIN {join_sql}")
        assert "SpatialJoin" not in nlj_plan, nlj_plan
        cur.execute(join_sql)
        nlj_rows = cur.fetchall()
        cur.execute("RESET spatial.enable_join")
        assert join_rows == nlj_rows

        # 5. Add a live point right before restart to verify WAL + index recovery.
        cur.execute(
            "INSERT INTO pois (poi_id, name, category, geom) VALUES "
            "(9001, 'Flagship Cafe', 'cafe', "
            " ST_SetSRID(ST_MakePoint(116.40001, 39.90001), 4326))"
        )
        cur.execute(dwithin_sql)
        pre_dwithin = cur.fetchall()
        cur.execute(bbox_sql)
        pre_bbox = cur.fetchall()
        cur.execute(knn_sql)
        pre_knn = cur.fetchall()
        assert pre_knn[0] == (9001, "Flagship Cafe")
        cur.execute(join_sql)
        pre_join = cur.fetchall()
        cur.execute("SELECT geom FROM pois WHERE poi_id = 9001")
        pre_flagship_ewkb = cur.fetchone()

    # 6. Verify psql `\d` and `\di` display geometry typmod and GiST index.
    rc_d, out_d = server.run_psql("\\d pois", aligned=True)
    assert rc_d == 0, out_d
    assert "ERROR" not in out_d, out_d
    for token in ("pois", "geom", "geometry", "idx_pois_geom", "gist"):
        assert token in out_d.lower(), out_d

    rc_di, out_di = server.run_psql("\\di", aligned=True)
    assert rc_di == 0, out_di
    assert "ERROR" not in out_di, out_di
    assert "idx_pois_geom" in out_di, out_di

    # 7. Restart durability and post-restart query/plan parity.
    server.restart()

    with server.connect(autocommit=True) as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT state, lag_ts, live_items, uniform_srid "
            "FROM pg_catalog.rocksql_spatial_indexes "
            "WHERE table_name = 'pois'"
        )
        assert cur.fetchone() == ("READY", 0, 2001, 4326)

        cur.execute("SELECT geom FROM pois WHERE poi_id = 9001")
        assert cur.fetchone() == pre_flagship_ewkb

        assert "SpatialIndexScan" in _explain_text(cur, f"EXPLAIN {dwithin_sql}")
        cur.execute(dwithin_sql)
        assert cur.fetchall() == pre_dwithin

        assert "SpatialIndexScan" in _explain_text(cur, f"EXPLAIN {bbox_sql}")
        cur.execute(bbox_sql)
        assert cur.fetchall() == pre_bbox

        assert "SpatialIndexScan" in _explain_text(cur, f"EXPLAIN {knn_sql}")
        cur.execute(knn_sql)
        assert cur.fetchall() == pre_knn

        assert "SpatialJoin [INNER]" in _explain_text(cur, f"EXPLAIN {join_sql}")
        cur.execute(join_sql)
        assert cur.fetchall() == pre_join
