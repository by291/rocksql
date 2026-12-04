# =============================================================================
# tests/e2e/test_extended_stats.py — Phase 4.3a Extended Statistics Wire E2E
# =============================================================================
#
# Verifies end-to-end against live `rocksql-server` over PostgreSQL wire
# protocol (`psycopg`):
#   1. `CREATE STATISTICS` (named & anonymous, kinds & default), `ANALYZE`,
#      and SQL introspection of `pg_catalog.pg_statistic_ext` &
#      `pg_catalog.pg_stats_ext`.
#   2. `EXPLAIN` multi-column MCV filter, `GROUP BY`, and `DISTINCT` row
#      cardinality accuracy vs `SET enable_extended_stats = off` and
#      `SET enable_exponential_backoff = off` (including SQLSTATE `22023`
#      validation on invalid boolean literals).
#   3. `DROP STATISTICS [IF EXISTS]` and `ALTER TABLE DROP COLUMN` cascade
#      cleanup.
# =============================================================================

from __future__ import annotations

import re

import psycopg
import pytest

from conftest import RockSqlServer


def _explain(cur: psycopg.Cursor, sql: str) -> str:
    cur.execute("EXPLAIN " + sql)
    return "\n".join(row[0] for row in cur.fetchall())


def _extract_rows(explain: str, op_name: str) -> float:
    m = re.search(rf"{op_name}[^\n]*rows=([0-9]+(?:\.[0-9]+)?)", explain)
    assert m is not None, f"Operator {op_name!r} not found in EXPLAIN:\n{explain}"
    return float(m.group(1))


def test_extended_stats_lifecycle_explain_and_gucs_wire(
    server: RockSqlServer,
) -> None:
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            # 1. Default GUC values & invalid-value rejection (22023).
            cur.execute("SHOW enable_extended_stats")
            assert cur.fetchone() == ("on",)
            cur.execute("SHOW enable_exponential_backoff")
            assert cur.fetchone() == ("on",)

            with pytest.raises(psycopg.errors.InvalidParameterValue):
                cur.execute("SET enable_extended_stats = 'bogus'")
            with pytest.raises(psycopg.errors.InvalidParameterValue):
                cur.execute("SET enable_exponential_backoff = 'bogus'")

            # 2. Populate correlated dataset:
            #    400 rows ('Shanghai', 'Shanghai') + 600 rows across 20 pairs
            #    ('City_i', 'Prov_i') => exact joint ndistinct = 21.
            cur.execute(
                "CREATE TABLE locations ("
                "  id INT PRIMARY KEY,"
                "  city TEXT NOT NULL,"
                "  province TEXT NOT NULL,"
                "  extra INT NOT NULL"
                ")"
            )
            cur.execute(
                "INSERT INTO locations "
                "SELECT g, "
                "       CASE WHEN g <= 400 THEN 'Shanghai' "
                "            ELSE 'City_' || ((g % 20) + 1)::TEXT END, "
                "       CASE WHEN g <= 400 THEN 'Shanghai' "
                "            ELSE 'Prov_' || ((g % 20) + 1)::TEXT END, "
                "       g % 10 "
                "FROM generate_series(1, 1000) AS g"
            )

            # Create named + anonymous extended statistics and run ANALYZE.
            cur.execute(
                "CREATE STATISTICS loc_cp_stat (ndistinct, dependencies, mcv) "
                "ON city, province FROM locations"
            )
            cur.execute(
                "CREATE STATISTICS (ndistinct) ON city, extra FROM locations"
            )
            cur.execute("ANALYZE locations")

            # 3. Introspect pg_statistic_ext & pg_stats_ext over wire.
            cur.execute(
                "SELECT stxname, stxkind FROM pg_catalog.pg_statistic_ext "
                "ORDER BY stxname"
            )
            ext_rows = cur.fetchall()
            assert len(ext_rows) == 2, ext_rows
            names = [r[0] for r in ext_rows]
            assert "loc_cp_stat" in names
            assert "locations_city_extra_stat" in names

            cur.execute(
                "SELECT n_distinct, dependencies, most_common_vals "
                "FROM pg_catalog.pg_stats_ext "
                "WHERE statistics_name = 'loc_cp_stat'"
            )
            stat_row = cur.fetchone()
            assert stat_row is not None
            assert stat_row[0] is not None
            assert stat_row[1] is not None
            assert stat_row[2] is not None and "Shanghai" in stat_row[2]

            # 4. EXPLAIN cardinality verification with GUCs on vs off.
            filter_sql = (
                "SELECT id FROM locations "
                "WHERE city = 'Shanghai' AND province = 'Shanghai'"
            )
            gb_sql = (
                "SELECT city, province, COUNT(*) FROM locations "
                "GROUP BY city, province"
            )
            dist_sql = "SELECT DISTINCT city, province FROM locations"

            assert 380.0 <= _extract_rows(_explain(cur, filter_sql), "Filter") <= 420.0
            assert 19.0 <= _extract_rows(_explain(cur, gb_sql), "HashAgg") <= 23.0
            assert 19.0 <= _extract_rows(_explain(cur, dist_sql), "Distinct") <= 23.0

            # Toggle GUCs off: filter reverts to independent 160, GROUP BY to
            # 441, and DISTINCT to 700.
            cur.execute("SET enable_extended_stats = off")
            cur.execute("SET enable_exponential_backoff = off")

            assert 145.0 <= _extract_rows(_explain(cur, filter_sql), "Filter") <= 175.0
            assert 420.0 <= _extract_rows(_explain(cur, gb_sql), "HashAgg") <= 460.0
            assert 690.0 <= _extract_rows(_explain(cur, dist_sql), "Distinct") <= 710.0

            cur.execute("RESET ALL")
            cur.execute("SHOW enable_extended_stats")
            assert cur.fetchone() == ("on",)

            # 5. Cascade on ALTER TABLE DROP COLUMN and explicit DROP STATISTICS.
            cur.execute("ALTER TABLE locations DROP COLUMN extra")
            cur.execute(
                "SELECT COUNT(*) FROM pg_catalog.pg_statistic_ext "
                "WHERE stxname = 'locations_city_extra_stat'"
            )
            assert cur.fetchone() == (0,)

            cur.execute("DROP STATISTICS loc_cp_stat")
            cur.execute("DROP STATISTICS IF EXISTS loc_cp_stat")
            cur.execute("SELECT COUNT(*) FROM pg_catalog.pg_statistic_ext")
            assert cur.fetchone() == (0,)
