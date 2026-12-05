# =============================================================================
# tests/e2e/test_phase5_5b_range_asof_rf_profiling.py — Phase 5.5b Live Wire E2E
# =============================================================================
#
# End-to-end live `rocksql-server` PostgreSQL v3 wire tests for Phase 5.5b:
#   1. `PhysicalRangeJoin`: interval `BETWEEN` and equi+band joins with
#      `work_mem = '64KB'` spill parity and `EXPLAIN ANALYZE` verification.
#   2. `PhysicalAsOfJoin`: standard PG `LEFT JOIN LATERAL (... ORDER BY ts
#      DESC/ASC LIMIT 1) ON true`, zero-sort PK scan optimization, and parity.
#   3. Enhanced & Transitive Runtime Filters: exact `IN`-list PK point-lookup
#      tightening (`actual rows=5`), multi-column composite RF, and transitive
#      pushdown across `HashAgg` and nested `HashJoin`.
#   4. Fine-Grained `EXPLAIN (ANALYZE, BUFFERS)`: `cpu`/`io`/`lock`, RocksDB
#      `storage: cache_hit/cache_miss/read/multiget`, spill ` (ratio=X.Xx)`,
#      `EXPLAIN (BUFFERS)` error rejection, and 2-connection `FOR UPDATE`
#      row-lock wait attribution.
# =============================================================================

from __future__ import annotations

import threading
import time
from collections.abc import Callable

import psycopg
import pytest

from conftest import RockSqlServer


def _explain(
    cur: psycopg.Cursor, sql: str, *, analyze: bool = True, buffers: bool = False
) -> str:
    if analyze and buffers:
        prefix = "EXPLAIN (ANALYZE, BUFFERS) "
    elif analyze:
        prefix = "EXPLAIN ANALYZE "
    else:
        prefix = "EXPLAIN "
    cur.execute(prefix + sql)
    return "\n".join(row[0] for row in cur.fetchall())


def test_phase5_5b_range_asof_rf_and_buffers_profiling(
    server_factory: Callable[..., RockSqlServer],
) -> None:
    server = server_factory()

    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            # ------------------------------------------------------------------
            # 1. PhysicalRangeJoin (interval + equi+band + spill parity)
            # ------------------------------------------------------------------
            cur.execute(
                "CREATE TABLE e2e_ev ("
                "  id INT PRIMARY KEY, grp INT, ts INT, pad TEXT"
                ")"
            )
            cur.execute(
                "CREATE TABLE e2e_win ("
                "  wid INT PRIMARY KEY, grp INT, lo INT, hi INT, pad TEXT"
                ")"
            )
            cur.execute(
                "INSERT INTO e2e_ev "
                "SELECT g, g % 4, (g * 5) % 400, repeat('A', 120) || g::TEXT "
                "FROM generate_series(1, 300) AS g"
            )
            cur.execute(
                "INSERT INTO e2e_win "
                "SELECT g, g % 4, (g * 3) % 360, ((g * 3) % 360) + 15, "
                "       repeat('B', 140) || g::TEXT "
                "FROM generate_series(1, 200) AS g"
            )
            cur.execute("ANALYZE e2e_ev")
            cur.execute("ANALYZE e2e_win")

            rj_sql = (
                "SELECT COUNT(*), COALESCE(SUM(e.id + w.wid), 0) "
                "FROM e2e_ev e JOIN e2e_win w "
                "  ON e.grp = w.grp AND e.ts BETWEEN w.lo AND w.hi"
            )
            rj_plan = _explain(cur, rj_sql)
            assert "RangeJoin" in rj_plan, rj_plan

            cur.execute(rj_sql)
            rj_mem_res = cur.fetchall()

            cur.execute("SET work_mem = '64KB'")
            cur.execute(rj_sql)
            rj_spill_res = cur.fetchall()
            assert rj_spill_res == rj_mem_res
            cur.execute("RESET work_mem")

            # ------------------------------------------------------------------
            # 2. PhysicalAsOfJoin (PG LATERAL ... LIMIT 1 + zero-sort PK)
            # ------------------------------------------------------------------
            cur.execute(
                "CREATE TABLE e2e_trades ("
                "  sym INT, ts INT, tid INT, PRIMARY KEY (sym, ts, tid)"
                ")"
            )
            cur.execute(
                "CREATE TABLE e2e_quotes ("
                "  sym INT, ts INT, px INT, PRIMARY KEY (sym, ts)"
                ")"
            )
            cur.execute(
                "INSERT INTO e2e_trades "
                "SELECT (g % 5) + 1, g * 4, g FROM generate_series(1, 120) AS g"
            )
            cur.execute(
                "INSERT INTO e2e_quotes "
                "SELECT (g % 5) + 1, g * 3, g * 100 "
                "FROM generate_series(1, 150) AS g"
            )
            cur.execute("ANALYZE e2e_trades")
            cur.execute("ANALYZE e2e_quotes")

            asof_sql = (
                "SELECT t.sym, t.ts, q.px "
                "FROM e2e_trades t LEFT JOIN LATERAL ("
                "  SELECT px FROM e2e_quotes q "
                "  WHERE q.sym = t.sym AND q.ts <= t.ts "
                "  ORDER BY q.ts DESC LIMIT 1"
                ") q ON true "
                "ORDER BY t.sym, t.ts, t.tid LIMIT 10"
            )
            asof_plan = _explain(cur, asof_sql)
            assert "AsOfJoin" in asof_plan, asof_plan
            assert "Sort (" not in asof_plan.split("AsOfJoin", 1)[1], asof_plan

            cur.execute(asof_sql)
            asof_rows = cur.fetchall()
            assert len(asof_rows) == 10
            assert all(r[2] is not None for r in asof_rows)

            # ------------------------------------------------------------------
            # 3. Enhanced, Composite & Transitive Runtime Filters
            # ------------------------------------------------------------------
            cur.execute(
                "CREATE TABLE e2e_dim (id INT PRIMARY KEY, k2 INT, tag TEXT)"
            )
            cur.execute(
                "CREATE TABLE e2e_fact (id INT PRIMARY KEY, k2 INT, v INT)"
            )
            cur.execute(
                "INSERT INTO e2e_dim VALUES "
                "(10, 1, 'x'), (50, 2, 'y'), (100, 3, 'z'), "
                "(200, 4, 'w'), (500, 5, 'q')"
            )
            cur.execute(
                "INSERT INTO e2e_fact "
                "SELECT g, (g % 5) + 1, g * 2 FROM generate_series(1, 2500) AS g"
            )
            cur.execute("ANALYZE e2e_dim")
            cur.execute("ANALYZE e2e_fact")

            cur.execute("SET enable_nestloop = off")
            cur.execute("SET enable_mergejoin = off")
            rf_idx_sql = (
                "SELECT f.id, d.tag FROM e2e_fact f JOIN e2e_dim d "
                "ON f.id = d.id WHERE f.id >= 1 AND f.id <= 600 ORDER BY f.id"
            )
            rf_idx_plan = _explain(cur, rf_idx_sql, analyze=True, buffers=True)
            assert "IndexScan" in rf_idx_plan, rf_idx_plan
            assert "actual rows=5 " in rf_idx_plan, rf_idx_plan
            assert "multiget=1/5" in rf_idx_plan, rf_idx_plan
            assert "read=0B" not in rf_idx_plan, rf_idx_plan

            rf_trans_sql = (
                "SELECT g.id, g.sv FROM "
                "  (SELECT id, SUM(v) AS sv FROM e2e_fact GROUP BY id) g "
                "JOIN e2e_dim d ON g.id = d.id ORDER BY g.id"
            )
            rf_trans_plan = _explain(cur, rf_trans_sql)
            assert "rf_filtered=" in rf_trans_plan or "actual rows=5 " in rf_trans_plan, (
                rf_trans_plan
            )
            cur.execute("RESET enable_nestloop")
            cur.execute("RESET enable_mergejoin")

            # ------------------------------------------------------------------
            # 4. EXPLAIN (ANALYZE, BUFFERS) + Spill Ratio + Validation
            # ------------------------------------------------------------------
            with pytest.raises(psycopg.errors.FeatureNotSupported):
                cur.execute("EXPLAIN (BUFFERS) SELECT 1")

            buf_plan = _explain(
                cur,
                "SELECT id, v FROM e2e_fact WHERE id IN (10, 50, 100, 200, 500)",
                analyze=True,
                buffers=True,
            )
            assert "(cpu=" in buf_plan, buf_plan
            assert "io=" in buf_plan, buf_plan
            assert "lock=" in buf_plan, buf_plan
            assert "(storage: cache_hit=" in buf_plan, buf_plan
            assert "multiget=" in buf_plan, buf_plan

            cur.execute("SET work_mem = '64KB'")
            cur.execute("SET enable_spill_compression = on")
            spill_plan = _explain(
                cur,
                "SELECT id, pad FROM e2e_ev ORDER BY pad DESC, id",
                analyze=True,
                buffers=True,
            )
            assert "spill=" in spill_plan, spill_plan
            assert "raw=" in spill_plan, spill_plan
            assert " (ratio=" in spill_plan, spill_plan
            cur.execute("RESET work_mem")

    # 5. Live 2-connection `FOR UPDATE` row-lock wait profiling over PG Wire.
    waiter_out: list[str] = []
    with server.connect(autocommit=False) as holder_conn:
        with holder_conn.cursor() as hcur:
            hcur.execute("SELECT id FROM e2e_fact WHERE id = 10 FOR UPDATE")
            assert hcur.fetchall() == [(10,)]

        def _run_waiter() -> None:
            with server.connect(autocommit=True) as wconn:
                with wconn.cursor() as wcur:
                    waiter_out.append(
                        _explain(
                            wcur,
                            "SELECT id FROM e2e_fact WHERE id = 10 FOR UPDATE",
                            analyze=True,
                            buffers=True,
                        )
                    )

        t = threading.Thread(target=_run_waiter)
        t.start()
        time.sleep(0.035)
        holder_conn.commit()
        t.join(timeout=10.0)
        assert not t.is_alive()

    assert len(waiter_out) == 1
    lr_lines = [ln for ln in waiter_out[0].splitlines() if "LockRows" in ln]
    assert len(lr_lines) == 1, waiter_out[0]
    assert "lock=" in lr_lines[0], lr_lines[0]
    assert "lock=0.00ms" not in lr_lines[0], lr_lines[0]
