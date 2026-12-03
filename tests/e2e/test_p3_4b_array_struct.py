# =============================================================================
# tests/e2e/test_p3_4b_array_struct.py — Phase 3.4b Wire Protocol E2E Suite
# =============================================================================
#
# Verifies Phase 3.4b native recursive `ARRAY<T>` and `STRUCT` (`RECORD`)
# composite types end-to-end against live `rocksql-server` over PostgreSQL wire
# protocol (`psycopg`):
#   1. Native Python `list` round-trip (`int[]`, `text[]`, `float8[]`,
#      `numeric[]`, `int[][]`, `jsonb[]`) with proper PG array OIDs.
#   2. Extended Query parameter binding: `$1::int[]`, `$1::numeric(10,2)[]`
#      (verifying recursive `NUMERIC` rescaling from `OID 1231`), untyped
#      `x = ANY($1)` parameter inference, and JSONB `doc #>> $1`.
#   3. `CREATE TYPE` + composite table column + `(c).field` / `(c).*` +
#      `DROP TYPE CASCADE`.
#   4. `array_agg` + `LATERAL unnest` + parallel `EXPLAIN ANALYZE` under tight
#      `work_mem = '64kB'`.
# =============================================================================

from __future__ import annotations

from decimal import Decimal

import psycopg
import pytest

from conftest import RockSqlServer


def test_p3_4b_native_array_roundtrip_and_extended_params_wire(
    server: RockSqlServer,
) -> None:
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            # 1. Native Python list round-trips across built-in array OIDs.
            cur.execute(
                "SELECT "
                "  ARRAY[1, NULL, 3], "
                "  ARRAY['a,b', '\"q\"', 'NULL', NULL, ''], "
                "  ARRAY[1.5::float8, -2.25::float8], "
                "  ARRAY[1.25::numeric(10,2), 3.50::numeric(10,2)], "
                "  ARRAY[ARRAY[1, 2], ARRAY[3, 4]], "
                "  ARRAY['{\"k\":1}'::jsonb, '[10,20]'::jsonb]"
            )
            row = cur.fetchone()
            assert row is not None
            assert row[0] == [1, None, 3]
            assert row[1] == ["a,b", '"q"', "NULL", None, ""]
            assert row[2] == [1.5, -2.25]
            assert row[3] == [Decimal("1.25"), Decimal("3.50")]
            assert row[4] == [[1, 2], [3, 4]]
            assert row[5] == [{"k": 1}, [10, 20]]

            # 2. Extended Query parameter binding: int[], numeric(10,2)[]
            #    rescaling (OID 1231), untyped ANY($1), and JSONB #>> $1.
            cur.execute(
                "CREATE TABLE wire_arr ("
                "  id INT PRIMARY KEY,"
                "  nums INT[],"
                "  prices NUMERIC(10, 2)[],"
                "  doc JSONB"
                ")"
            )
            cur.execute(
                "INSERT INTO wire_arr VALUES (%t, %t, %t, %t)",
                (
                    1,
                    [10, 20, None],
                    [Decimal("12.34"), Decimal("56.78")],
                    '{"user": {"name": "alice"}}',
                ),
                prepare=True,
            )
            cur.execute(
                "INSERT INTO wire_arr VALUES (%t, %t, %t, %t)",
                (
                    2,
                    [30, 40],
                    [Decimal("9.90")],
                    '{"user": {"name": "bob"}}',
                ),
                prepare=True,
            )

            cur.execute(
                "SELECT id, nums, prices FROM wire_arr ORDER BY id",
            )
            assert cur.fetchall() == [
                (1, [10, 20, None], [Decimal("12.34"), Decimal("56.78")]),
                (2, [30, 40], [Decimal("9.90")]),
            ]

            # Untyped `$1` inference in `id = ANY($1)` and `doc #>> $1`.
            cur.execute(
                "SELECT id, doc #>> %t FROM wire_arr "
                "WHERE id = ANY(%t) ORDER BY id",
                (["user", "name"], [2, 99]),
                prepare=True,
            )
            assert cur.fetchall() == [(2, "bob")]


def test_p3_4b_composite_type_array_agg_unnest_and_parallel_spill_wire(
    server: RockSqlServer,
) -> None:
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE TYPE addr AS (city TEXT, zip INT)")
            cur.execute(
                "CREATE TABLE people ("
                "  id INT PRIMARY KEY,"
                "  grp INT,"
                "  home addr,"
                "  tags TEXT[]"
                ")"
            )
            cur.execute(
                "INSERT INTO people VALUES "
                "(1, 1, ROW('NYC', 10001), ARRAY['dev', 'sql']), "
                "(2, 1, ROW('LA', 90001), ARRAY['ops']), "
                "(3, 2, NULL, ARRAY[]::text[])"
            )

            cur.execute(
                "SELECT id, (home).city, (home).* FROM people ORDER BY id"
            )
            assert cur.fetchall() == [
                (1, "NYC", "NYC", 10001),
                (2, "LA", "LA", 90001),
                (3, None, None, None),
            ]

            # LATERAL unnest + array_agg round-trip.
            cur.execute(
                "SELECT p.grp, array_agg(t) "
                "FROM people p, unnest(p.tags) AS t "
                "GROUP BY p.grp ORDER BY p.grp"
            )
            agg_rows = cur.fetchall()
            assert len(agg_rows) == 1
            assert agg_rows[0][0] == 1
            assert sorted(agg_rows[0][1]) == ["dev", "ops", "sql"]

            # Parallel + tight work_mem `array_agg` spill over wire.
            cur.execute(
                "CREATE TABLE big_agg (id INT PRIMARY KEY, k INT, pad TEXT)"
            )
            cur.execute(
                "INSERT INTO big_agg "
                "SELECT g, g % 4, 'v_' || repeat('A', 150) "
                "FROM generate_series(1, 1000) AS g"
            )
            cur.execute("SET work_mem = '64kB'")
            cur.execute("SET max_parallel_workers_per_gather = 4")

            cur.execute(
                "EXPLAIN ANALYZE "
                "SELECT k, cardinality(array_agg(pad)) "
                "FROM big_agg GROUP BY k ORDER BY k"
            )
            plan = "\n".join(r[0] for r in cur.fetchall())
            assert "HashAgg" in plan, plan
            assert "spill=" in plan, plan
            assert "workers=4" in plan, plan

            cur.execute(
                "SELECT k, cardinality(array_agg(pad)) "
                "FROM big_agg GROUP BY k ORDER BY k"
            )
            assert cur.fetchall() == [(0, 250), (1, 250), (2, 250), (3, 250)]

            # Cleanup & DROP TYPE CASCADE enforcement.
            with pytest.raises(psycopg.errors.DependentObjectsStillExist):
                cur.execute("DROP TYPE addr CASCADE")
            cur.execute("DROP TABLE people")
            cur.execute("DROP TYPE addr CASCADE")
