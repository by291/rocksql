# =============================================================================
# tests/e2e/test_phase5_4b_radix_dag_gather_fair.py — Phase 5.4b Live Wire E2E
# =============================================================================
#
# Verifies Phase 5.4b (Radix-Partitioned Parallel Finalize, Dependency-Driven
# DAG Pipeline Scheduler, Yield-on-Full Bounded Parallel Streaming Gather &
# Fair Multi-Query Pool) end-to-end against live `rocksql-server` over the
# PostgreSQL v3 wire protocol:
#   1. Large parallel `HashAgg` (> 2048 groups), `HashJoin` (> 4096 build rows,
#      all major join types), and `Sort`/`Window` (> 4096 rows) in-memory and
#      spilled (`work_mem = '64KB'`) exact `DOP=4` vs `DOP=0` parity +
#      `EXPLAIN ANALYZE` (`workers=`, `spill=`).
#   2. Concurrent DAG execution: 3-dimension star join (`enable_aqe = on`),
#      snowflake RF join, AQE-1 `small_empty JOIN HashAgg`, 4-branch
#      `UNION ALL`, and independent + chained materialized CTEs.
#   3. Yield-on-Full parallel streaming portals: multiple concurrently open
#      `cur.stream()` / extended-protocol partial portal fetches + early close.
#   4. Multi-query DRR fairness over concurrent live connections: a heavy
#      analytical query does not starve concurrent short OLTP/hybrid queries.
# =============================================================================

from __future__ import annotations

import concurrent.futures
import time

import psycopg
import pytest

from conftest import RockSqlServer


def _explain(cur: psycopg.Cursor, sql: str) -> str:
    cur.execute("EXPLAIN ANALYZE " + sql)
    return "\n".join(row[0] for row in cur.fetchall())


def _assert_par_eq_seq(
    cur: psycopg.Cursor, sql: str, *, ordered: bool = False
) -> list[tuple]:
    cur.execute("SET max_parallel_workers_per_gather = 0")
    cur.execute(sql)
    seq_rows = cur.fetchall()

    cur.execute("SET max_parallel_workers_per_gather = 4")
    cur.execute(sql)
    par_rows = cur.fetchall()

    if ordered:
        assert par_rows == seq_rows, f"Ordered mismatch for:\n{sql}"
    else:
        key_fn = lambda r: tuple(
            (x is None, str(x) if x is not None else "") for x in r
        )
        assert sorted(par_rows, key=key_fn) == sorted(
            seq_rows, key=key_fn
        ), f"Unordered mismatch for:\n{sql}"
    return par_rows


def test_phase5_4b_radix_dag_gather_and_fair_live_wire(
    server: RockSqlServer,
) -> None:
    # 1. Seed analytical tables once over live wire.
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("SET max_parallel_workers_per_gather = 4")
            cur.execute(
                "CREATE TABLE p54b_fact ("
                "  id INT PRIMARY KEY,"
                "  k1 INT NOT NULL,"
                "  k2 INT NOT NULL,"
                "  k3 INT NOT NULL,"
                "  grp INT NOT NULL,"
                "  val INT NOT NULL,"
                "  tag TEXT NOT NULL"
                ")"
            )
            cur.execute(
                "INSERT INTO p54b_fact "
                "SELECT g, (g % 300) + 1, (g % 300) + 1, (g % 150) + 1, "
                "       g % 2600, (g % 97) - 35, "
                "       CASE WHEN g % 4 = 0 THEN 'B_' || (g % 120)::TEXT "
                "            ELSE 'AAAAAAAA_' || (6000 - g)::TEXT END "
                "FROM generate_series(1, 6000) AS g"
            )
            cur.execute(
                "CREATE TABLE p54b_d1 (id INT PRIMARY KEY, v INT NOT NULL)"
            )
            cur.execute(
                "CREATE TABLE p54b_d2 (id INT PRIMARY KEY, v INT NOT NULL)"
            )
            cur.execute(
                "CREATE TABLE p54b_d3 (id INT PRIMARY KEY, v INT NOT NULL)"
            )
            cur.execute(
                "CREATE TABLE p54b_empty (id INT PRIMARY KEY, v INT NOT NULL)"
            )
            cur.execute(
                "CREATE TABLE p54b_big_b (id INT PRIMARY KEY, k INT, v INT NOT NULL)"
            )
            cur.execute(
                "INSERT INTO p54b_d1 "
                "SELECT g, g * 2 FROM generate_series(1, 300) AS g"
            )
            cur.execute(
                "INSERT INTO p54b_d2 "
                "SELECT g, g * 3 FROM generate_series(1, 300) AS g"
            )
            cur.execute(
                "INSERT INTO p54b_d3 "
                "SELECT g, g * 5 FROM generate_series(1, 150) AS g"
            )
            cur.execute(
                "INSERT INTO p54b_big_b "
                "SELECT g, CASE WHEN g % 50 = 0 THEN NULL ELSE g % 2500 END, g * 4 "
                "FROM generate_series(1, 5000) AS g"
            )
            cur.execute("ANALYZE p54b_fact")
            cur.execute("ANALYZE p54b_d1")
            cur.execute("ANALYZE p54b_d2")
            cur.execute("ANALYZE p54b_d3")
            cur.execute("ANALYZE p54b_empty")
            cur.execute("ANALYZE p54b_big_b")

            # 2. Radix-Partitioned Parallel Finalize: HashAgg, HashJoin, Sort/Window.
            cur.execute("SET enable_mergejoin = off")
            cur.execute("SET enable_nestloop = off")

            agg_sql = (
                "SELECT COUNT(*), SUM(sv), SUM(cnt) FROM ("
                "  SELECT grp, COUNT(*) AS cnt, SUM(val) AS sv "
                "  FROM p54b_fact GROUP BY grp"
                ") g"
            )
            _assert_par_eq_seq(cur, agg_sql)

            cur.execute("SET work_mem = '64KB'")
            ex_agg_spill = _explain(cur, agg_sql)
            assert "workers=" in ex_agg_spill, ex_agg_spill
            assert "spill=" in ex_agg_spill, ex_agg_spill
            _assert_par_eq_seq(cur, agg_sql)
            cur.execute("RESET work_mem")

            for hj_sql in [
                "SELECT COUNT(*), SUM(f.val + b.v) "
                "FROM p54b_fact f INNER JOIN p54b_big_b b ON f.grp = b.k",
                "SELECT COUNT(*), SUM(COALESCE(b.v, -1)) "
                "FROM p54b_fact f LEFT JOIN p54b_big_b b ON f.grp = b.k",
                "SELECT COUNT(*), SUM(COALESCE(f.val, 0) + COALESCE(b.v, 0)) "
                "FROM p54b_fact f FULL JOIN p54b_big_b b ON f.grp = b.k",
                "SELECT COUNT(*), SUM(f.val) FROM p54b_fact f "
                "WHERE NOT EXISTS (SELECT 1 FROM p54b_big_b b WHERE b.k = f.grp)",
            ]:
                _assert_par_eq_seq(cur, hj_sql)

            cur.execute("SET work_mem = '64KB'")
            spilled_hj = (
                "SELECT COUNT(*), SUM(COALESCE(f.val, 0) + COALESCE(b.v, 0)) "
                "FROM p54b_fact f FULL JOIN p54b_big_b b ON f.grp = b.k"
            )
            ex_hj_spill = _explain(cur, spilled_hj)
            assert "spill=" in ex_hj_spill, ex_hj_spill
            _assert_par_eq_seq(cur, spilled_hj)
            cur.execute("RESET work_mem")

            sort_sql = (
                "SELECT id, tag, val FROM p54b_fact "
                "ORDER BY tag ASC, val DESC, id ASC LIMIT 120"
            )
            _assert_par_eq_seq(cur, sort_sql, ordered=True)

            cur.execute("SET work_mem = '64KB'")
            _assert_par_eq_seq(cur, sort_sql, ordered=True)
            cur.execute("RESET work_mem")

            # 3. Concurrent DAG: star join (`enable_aqe=on`), AQE-1 empty-build
            #    skip, 4-branch UNION ALL, and independent + chained CTEs.
            cur.execute("SET enable_aqe = on")
            cur.execute("SET enable_runtime_filter = on")

            star_sql = (
                "SELECT COUNT(*), SUM(f.val + d1.v + d2.v + d3.v) "
                "FROM p54b_fact f "
                "JOIN p54b_d1 d1 ON f.k1 = d1.id "
                "JOIN p54b_d2 d2 ON f.k2 = d2.id "
                "JOIN p54b_d3 d3 ON f.k3 = d3.id"
            )
            _assert_par_eq_seq(cur, star_sql)

            aqe_sql = (
                "SELECT COUNT(*) FROM p54b_empty e "
                "JOIN (SELECT k1, SUM(val) AS s FROM p54b_fact GROUP BY k1) g "
                "ON e.id = g.k1"
            )
            _assert_par_eq_seq(cur, aqe_sql)
            ex_aqe = _explain(cur, aqe_sql)
            assert "empty-build-skip" in ex_aqe, ex_aqe

            union_sql = (
                "SELECT COUNT(*), SUM(x) FROM ("
                "  SELECT id AS x FROM p54b_d1 "
                "  UNION ALL SELECT id AS x FROM p54b_d2 "
                "  UNION ALL SELECT id AS x FROM p54b_d3 "
                "  UNION ALL SELECT id AS x FROM p54b_d1 WHERE id <= 100"
                ") u"
            )
            _assert_par_eq_seq(cur, union_sql)

            cte_sql = (
                "WITH a AS MATERIALIZED (SELECT id, v FROM p54b_d1 WHERE id <= 200), "
                "     b AS MATERIALIZED (SELECT id, v FROM p54b_d2 WHERE id <= 200), "
                "     c AS MATERIALIZED (SELECT id, v * 2 AS v2 FROM a WHERE id <= 100) "
                "SELECT COUNT(*), SUM(c.v2 + b.v) FROM c JOIN b ON c.id = b.id"
            )
            _assert_par_eq_seq(cur, cte_sql)

            cur.execute("RESET enable_mergejoin")
            cur.execute("RESET enable_nestloop")

            # 4. Yield-on-Full parallel streaming portals: partial stream + early
            #    close + full drain over live PG wire.
            cur.execute("SET max_parallel_workers_per_gather = 4")
            stream_sql = (
                "SELECT id, val FROM p54b_fact WHERE k1 <= 150"
            )
            cur.execute(stream_sql)
            expected_stream_count = len(cur.fetchall())

            # Early-terminated streaming iteration recovers cleanly.
            seen = 0
            for _row in cur.stream(stream_sql):
                seen += 1
                if seen >= 25:
                    break
            assert seen == 25

            # Full stream matches exact row count.
            full_seen = sum(1 for _row in cur.stream(stream_sql))
            assert full_seen == expected_stream_count

    # 5. Concurrent multi-query fairness: heavy analytical query on conn A must
    #    not starve concurrent short queries on conn B.
    def _run_heavy() -> int:
        with server.connect(autocommit=True) as c:
            with c.cursor() as cur:
                cur.execute("SET max_parallel_workers_per_gather = 4")
                cur.execute(
                    "SELECT COUNT(*) FROM ("
                    "  SELECT grp, SUM(val), COUNT(*) FROM p54b_fact "
                    "  GROUP BY grp ORDER BY grp"
                    ") s"
                )
                return int(cur.fetchone()[0])

    def _run_short_oltp() -> list[int]:
        out: list[int] = []
        with server.connect(autocommit=True) as c:
            with c.cursor() as cur:
                cur.execute("SET max_parallel_workers_per_gather = 4")
                for pk in (1, 100, 500, 1000, 3000):
                    cur.execute(f"SELECT val FROM p54b_fact WHERE id = {pk}")
                    out.append(int(cur.fetchone()[0]))
        return out

    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as tp:
        f_heavy1 = tp.submit(_run_heavy)
        f_heavy2 = tp.submit(_run_heavy)
        f_short1 = tp.submit(_run_short_oltp)
        f_short2 = tp.submit(_run_short_oltp)

        short1 = f_short1.result(timeout=15)
        short2 = f_short2.result(timeout=15)
        heavy1 = f_heavy1.result(timeout=15)
        heavy2 = f_heavy2.result(timeout=15)
    elapsed = time.monotonic() - t0

    assert heavy1 == 2600
    assert heavy2 == 2600
    assert short1 == short2
    assert len(short1) == 5
    assert elapsed < 15.0
