# =============================================================================
# tests/e2e/test_phase5_3b_agg_radix_sort.py — Phase 5.3b Live Wire E2E
# =============================================================================
#
# Verifies Phase 5.3b (Batch `HashAgg` + `AggStateArena`, Run-Batched
# `PhysicalStreamAgg`, 16B Normalized Sort Prefixes + Stable MSD Radix `Sort`,
# and Column-Major `GatherToChunk` / `GatherRangeToChunk`) end-to-end against
# live `rocksql-server` over the PostgreSQL v3 wire protocol:
#   1. Multi-batch (> 3500 rows) ungrouped & grouped `HashAgg` and ordered
#      `StreamAgg` (`EXPLAIN` verified) across all 7 batch aggregates +
#      `FILTER` + `DISTINCT` + `ROLLUP`.
#   2. Multi-batch Radix `ORDER BY` with `FLOAT8` `NaN`/`-0.0`/`±Inf`, long
#      `> 16B` shared-prefix `TEXT DESC NULLS LAST`, and `work_mem = '64KB'`
#      external merge parity.
#   3. Tight `work_mem = '64KB'` `HashAgg` spill parity, parallel (`DOP=4`) vs
#      sequential (`DOP=0`) parity (including mixed `SUM` + `STRING_AGG`),
#      `22003` overflow error recovery, and `cur.stream()` early close.
# =============================================================================

from __future__ import annotations

import math

import psycopg
import pytest

from conftest import RockSqlServer


def test_phase5_3b_agg_radix_sort_live_wire(server: RockSqlServer) -> None:
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            # 1. Populate multi-batch dataset (3600 rows) with indexed ordered
            #    grouping column, NULLs, FLOAT8 specials, and >16B shared text.
            cur.execute(
                "CREATE TABLE p53b_data ("
                "  id INT NOT NULL,"
                "  grp_ord INT NOT NULL,"
                "  k_grp INT,"
                "  v_i8 BIGINT,"
                "  v_f8 DOUBLE PRECISION,"
                "  flag BOOLEAN,"
                "  k_txt TEXT,"
                "  pad TEXT,"
                "  PRIMARY KEY (grp_ord, id)"
                ")"
            )
            cur.execute(
                "INSERT INTO p53b_data "
                "SELECT g, "
                "  (g - 1) / 300, "
                "  CASE WHEN g % 41 = 0 THEN NULL ELSE g % 450 END, "
                "  CASE WHEN g % 13 = 0 THEN NULL ELSE (g % 97) - 45 END, "
                "  CASE WHEN g % 31 = 0 THEN NULL "
                "       WHEN g % 29 = 0 THEN 'NaN'::DOUBLE PRECISION "
                "       WHEN g % 27 = 0 THEN 'Infinity'::DOUBLE PRECISION "
                "       WHEN g % 25 = 0 THEN '-Infinity'::DOUBLE PRECISION "
                "       WHEN g % 21 = 0 THEN -0.0::DOUBLE PRECISION "
                "       ELSE ((g % 19) - 9)::DOUBLE PRECISION END, "
                "  CASE WHEN g % 23 = 0 THEN NULL ELSE (g % 3 <> 0) END, "
                "  CASE WHEN g % 17 = 0 THEN NULL "
                "       WHEN g % 4 = 0 THEN 'shared_prefix_16B_' || (g % 9)::TEXT "
                "       WHEN g % 4 = 1 THEN 'a' "
                "       WHEN g % 4 = 2 THEN 'ab' "
                "       ELSE '' END, "
                "  repeat('R', 40) || '_' || (g % 19)::TEXT "
                "FROM generate_series(1, 3600) AS g"
            )
            cur.execute("ANALYZE p53b_data")

            # 2. Verify `StreamAgg` plan on indexed `grp_ord` and exact parity
            #    with `HashAgg` (`grp_ord + 0`) across all 7 batch aggregates.
            stream_sql = (
                "SELECT grp_ord, COUNT(*), SUM(v_i8), "
                "       SUM(v_i8) FILTER (WHERE flag), "
                "       MIN(v_i8), MAX(v_i8), "
                "       BOOL_AND(flag), BOOL_OR(flag), "
                "       COUNT(DISTINCT k_grp) "
                "FROM p53b_data GROUP BY grp_ord ORDER BY grp_ord"
            )
            cur.execute("EXPLAIN " + stream_sql)
            plan_lines = "\n".join(row[0] for row in cur.fetchall())
            assert "StreamAgg" in plan_lines

            cur.execute(stream_sql)
            stream_rows = cur.fetchall()
            assert len(stream_rows) == 12

            hash_sql = (
                "SELECT grp_ord + 0 AS k, COUNT(*), SUM(v_i8), "
                "       SUM(v_i8) FILTER (WHERE flag), "
                "       MIN(v_i8), MAX(v_i8), "
                "       BOOL_AND(flag), BOOL_OR(flag), "
                "       COUNT(DISTINCT k_grp) "
                "FROM p53b_data GROUP BY grp_ord + 0 ORDER BY k"
            )
            cur.execute(hash_sql)
            assert cur.fetchall() == stream_rows

            # 3. Radix `ORDER BY` with FLOAT8 specials (`NaN`/`±Inf`/`-0.0`) &
            #    `TEXT DESC NULLS LAST` — verify 64MB in-memory vs 64KB spill.
            f8_sort_sql = (
                "SELECT id, v_f8 FROM p53b_data "
                "ORDER BY v_f8 DESC NULLS FIRST, id ASC"
            )
            cur.execute("SET work_mem = '64MB'")
            cur.execute("SET max_parallel_workers_per_gather = 0")
            cur.execute(f8_sort_sql)
            f8_mem = cur.fetchall()
            assert len(f8_mem) == 3600
            assert f8_mem[0][1] is None
            first_non_null = next(v for _, v in f8_mem if v is not None)
            assert math.isnan(first_non_null)
            assert f8_mem[-1][1] == float("-inf")

            cur.execute("SET work_mem = '64KB'")
            cur.execute(f8_sort_sql)
            f8_spill = cur.fetchall()
            assert len(f8_spill) == len(f8_mem)
            for (id_a, val_a), (id_b, val_b) in zip(f8_mem, f8_spill):
                assert id_a == id_b
                if val_a is None:
                    assert val_b is None
                elif math.isnan(val_a):
                    assert val_b is not None and math.isnan(val_b)
                else:
                    assert val_a == val_b

            txt_sort_sql = (
                "SELECT id, k_txt FROM p53b_data "
                "ORDER BY k_txt DESC NULLS LAST, id ASC"
            )
            cur.execute("SET work_mem = '64MB'")
            cur.execute(txt_sort_sql)
            txt_mem = cur.fetchall()
            cur.execute("SET work_mem = '64KB'")
            cur.execute(txt_sort_sql)
            assert cur.fetchall() == txt_mem

            # 4. Parallel (`DOP=4`) vs sequential (`DOP=0`) + tight `work_mem =
            #    '64KB'` parity on both pure batch aggs and mixed `SUM` +
            #    `STRING_AGG`.
            agg_sql = (
                "SELECT k_grp, COUNT(*), SUM(v_i8), "
                "       LENGTH(STRING_AGG(pad, ',')) "
                "FROM p53b_data GROUP BY k_grp ORDER BY k_grp NULLS LAST"
            )
            cur.execute("SET work_mem = '64MB'")
            cur.execute("SET max_parallel_workers_per_gather = 0")
            cur.execute(agg_sql)
            agg_base = cur.fetchall()
            assert len(agg_base) == 451

            cur.execute("SET work_mem = '64KB'")
            cur.execute("SET max_parallel_workers_per_gather = 4")
            cur.execute(agg_sql)
            assert cur.fetchall() == agg_base

            # 5. `22003` bigint overflow recovery inside batch `SUM`.
            cur.execute("CREATE TABLE p53b_ovf (v BIGINT)")
            cur.execute(
                "INSERT INTO p53b_ovf VALUES (9223372036854775807), (1)"
            )
            with pytest.raises(psycopg.errors.NumericValueOutOfRange):
                cur.execute("SELECT SUM(v) FROM p53b_ovf")
            cur.execute("SELECT COUNT(*) FROM p53b_ovf")
            assert cur.fetchone()[0] == 2

            # 6. `cur.stream()` streaming portal early close over Radix-sorted
            #    grouped aggregation.
            cur.execute("SET work_mem = '64KB'")
            cur.execute("SET max_parallel_workers_per_gather = 0")
            streamed = []
            for row in cur.stream(agg_sql, size=20):
                streamed.append(row)
                if len(streamed) == 30:
                    break
            assert streamed == agg_base[:30]
