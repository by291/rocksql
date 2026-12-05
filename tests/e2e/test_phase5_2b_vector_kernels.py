# =============================================================================
# tests/e2e/test_phase5_2b_vector_kernels.py — Phase 5.2b Live Wire E2E
# =============================================================================
#
# Verifies Phase 5.2b end-to-end against live `rocksql-server` over the
# PostgreSQL v3 wire protocol:
#   1. Multi-batch (> 2500 rows) chained conjunctive `WHERE` `AND` filters with
#      short-circuited `100 / denom >= 10` division guards, `IS NOT NULL`,
#      `IS DISTINCT FROM`, `LIKE`/`ILIKE`, and RE2 `~`.
#   2. Vectorized unboxed `CAST` pipelines (`INT4`/`INT8`/`FLOAT8`/`NUMERIC`/
#      `DATE`/`TIMESTAMP`/`TIMESTAMPTZ`/`TEXT`) under non-UTC `TimeZone`.
#   3. `FLOAT8` PostgreSQL total ordering (`NaN = NaN`, `NaN > Infinity`,
#      `-0.0 = 0.0`) in fused `SelectNode` and arithmetic projections.
#   4. Exact SQLSTATE error parity & session recovery (`22003`, `22012`,
#      `22P02`, `22007`, `2201B`).
#   5. Parallel (`DOP=4`) vs sequential (`DOP=0`) exact parity and
#      `cur.stream()` streaming portal pagination.
# =============================================================================

from __future__ import annotations

import psycopg
import pytest

from conftest import RockSqlServer


def test_phase5_2b_vector_kernels_live_wire(server: RockSqlServer) -> None:
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            # 1. Populate > 2500 rows across 3 standard vector batches.
            cur.execute(
                "CREATE TABLE p52b_data ("
                "  id INT PRIMARY KEY,"
                "  grp INT NOT NULL,"
                "  denom INT,"
                "  score DOUBLE PRECISION,"
                "  amt NUMERIC(12, 2),"
                "  ev_date DATE,"
                "  tag TEXT"
                ")"
            )
            cur.execute(
                "INSERT INTO p52b_data "
                "SELECT g, g % 16, "
                "  CASE WHEN g % 13 = 0 THEN NULL "
                "       WHEN g % 5 = 0 THEN 0 "
                "       ELSE (g % 20) + 1 END, "
                "  CASE WHEN g % 101 = 0 THEN 'NaN'::DOUBLE PRECISION "
                "       WHEN g % 103 = 0 THEN 'Infinity'::DOUBLE PRECISION "
                "       WHEN g % 107 = 0 THEN '-Infinity'::DOUBLE PRECISION "
                "       WHEN g % 19 = 0 THEN NULL "
                "       WHEN g % 7 = 0 THEN (-0.0)::DOUBLE PRECISION "
                "       ELSE (g::DOUBLE PRECISION) * 0.25 END, "
                "  CASE WHEN g % 23 = 0 THEN NULL "
                "       ELSE ((g % 400) - 200)::NUMERIC(12, 2) / 10.00::NUMERIC(12, 2) END, "
                "  DATE '2026-01-01' + (g % 365), "
                "  CASE WHEN g % 17 = 0 THEN NULL "
                "       WHEN g % 2 = 0 THEN 'Prod_' || g::TEXT || '_ok' "
                "       ELSE 'Test_' || g::TEXT || '_warn' END "
                "FROM generate_series(1, 2600) AS g"
            )
            cur.execute("ANALYZE p52b_data")

            # 2. Chained conjunctive AND filter with short-circuit division guard.
            cur.execute(
                "SELECT COUNT(*), SUM((100 / denom) + grp) "
                "FROM p52b_data "
                "WHERE id > 100 "
                "  AND denom IS NOT NULL "
                "  AND denom <> 0 "
                "  AND (100 / denom) >= 10 "
                "  AND amt IS DISTINCT FROM 0.00::NUMERIC(12, 2) "
                "  AND ev_date >= DATE '2026-03-01' "
                "  AND tag ILIKE 'prod_%' "
                "  AND tag ~ '^Prod_[0-9]+_ok$'"
            )
            cnt, total = cur.fetchone()
            assert cnt > 200
            assert total is not None

            # 3. FLOAT8 PG total ordering (`NaN = NaN`, `NaN > +Inf`, `-0.0 = 0.0`).
            cur.execute(
                "SELECT COUNT(*) FROM p52b_data WHERE score = 'NaN'::DOUBLE PRECISION"
            )
            assert cur.fetchone()[0] == 2600 // 101

            cur.execute(
                "SELECT COUNT(*) FROM p52b_data WHERE score > 'Infinity'::DOUBLE PRECISION"
            )
            assert cur.fetchone()[0] == 2600 // 101

            cur.execute(
                "SELECT COUNT(*) FROM p52b_data WHERE score = 0.0::DOUBLE PRECISION"
            )
            assert cur.fetchone()[0] > 300

            # 4. Vectorized CAST pipelines & non-UTC session TimeZone hoisting.
            cur.execute("SET TIME ZONE '+08:00'")
            cur.execute(
                "SELECT id, id::BIGINT::TEXT, (id::TEXT)::INT, "
                "       amt::NUMERIC(18, 4)::TEXT, "
                "       (ev_date::TIMESTAMP)::TIMESTAMPTZ::TEXT, "
                "       (ev_date::TIMESTAMPTZ)::DATE = ev_date "
                "FROM p52b_data WHERE id IN (1, 2, 3) ORDER BY id"
            )
            cast_rows = cur.fetchall()
            assert len(cast_rows) == 3
            assert cast_rows[0][1] == "1"
            assert cast_rows[0][2] == 1
            assert "+08" in cast_rows[0][4]
            assert cast_rows[0][5] is True
            cur.execute("SET TIME ZONE 'UTC'")

            # 5. Exact SQLSTATE error checks & clean recovery.
            with pytest.raises(psycopg.errors.NumericValueOutOfRange):
                cur.execute("SELECT 2147483647 + 1")

            with pytest.raises(psycopg.errors.DivisionByZero):
                cur.execute("SELECT 10 / 0")

            with pytest.raises(psycopg.errors.InvalidTextRepresentation):
                cur.execute("SELECT 'bad_int'::INT")

            with pytest.raises(psycopg.errors.InvalidDatetimeFormat):
                cur.execute("SELECT '2026-02-30'::DATE")

            with pytest.raises(psycopg.errors.InvalidRegularExpression):
                cur.execute("SELECT 'abc' ~ '['")

            # Verify INT_MIN % -1 == 0 & NULL-before-error after recovery.
            cur.execute(
                "SELECT (-2147483648)::INT % -1, NULL::INT / 0, NULL::TEXT ~ '['"
            )
            assert cur.fetchone() == (0, None, None)

            # 6. Parallel (`DOP=4`) vs sequential (`DOP=0`) exact parity.
            agg_sql = (
                "SELECT grp, COUNT(*), "
                "       SUM(denom::BIGINT * 3 + (100 / denom)::BIGINT), "
                "       SUM(amt) "
                "FROM p52b_data "
                "WHERE denom IS NOT NULL AND denom <> 0 "
                "  AND (100 / denom) > 5 "
                "  AND amt IS NOT NULL "
                "  AND tag ILIKE 'prod_%' "
                "GROUP BY grp ORDER BY grp"
            )
            cur.execute("SET max_parallel_workers_per_gather = 0")
            cur.execute(agg_sql)
            seq_rows = cur.fetchall()

            cur.execute("SET max_parallel_workers_per_gather = 4")
            cur.execute(agg_sql)
            par_rows = cur.fetchall()
            assert len(seq_rows) > 0
            assert par_rows == seq_rows

            # 7. Streaming portal (`cur.stream()`) over fused Select + CAST proj.
            stream_sql = (
                "SELECT id, (id::BIGINT * 10)::TEXT, amt::NUMERIC(14, 3) "
                "FROM p52b_data "
                "WHERE denom IS NOT NULL AND denom > 0 AND (100 / denom) >= 10 "
                "  AND tag ~ '^Prod_[0-9]+_ok$' "
                "ORDER BY id"
            )
            streamed = list(cur.stream(stream_sql, size=40))
            cur.execute(stream_sql)
            full = cur.fetchall()
            assert len(streamed) > 200
            assert streamed == full
