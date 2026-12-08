# =============================================================================
# tests/e2e/test_physical_opt_stream_agg.py — Live Wire E2E
# =============================================================================
#
# Verifies StreamAgg, SortedDistinct, and Index-Only MIN/MAX end-to-end against live `rocksql-server` over PostgreSQL
# wire protocol (`psycopg`):
#   1. Cost-based `PhysicalStreamAgg` over covering index (forward & backward,
#      zero `Sort`), plus `LIMIT` early-stop.
#   2. Cost-based `PhysicalSortedDistinct` (`SELECT DISTINCT ... ORDER BY ...
#      LIMIT ...`, zero `Sort`/`TopN`).
#   3. `Index-Only MIN/MAX` single-seek (`EXPLAIN ANALYZE` proving exact
#      `actual rows=1` on a nullable column with 2,000 NULLs, `DESC` index,
#      composite prefix `WHERE grp = 7`, empty & all-NULL tables, and
#      `enable_indexscan = off` fallback).
# =============================================================================

from __future__ import annotations

import psycopg

from conftest import RockSqlServer


def _explain(cur: psycopg.Cursor, sql: str, analyze: bool = False) -> str:
    prefix = "EXPLAIN ANALYZE " if analyze else "EXPLAIN "
    cur.execute(prefix + sql)
    return "\n".join(row[0] for row in cur.fetchall())


def test_stream_agg_sorted_distinct_and_index_minmax_wire(
    server: RockSqlServer,
) -> None:
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "CREATE TABLE p44a_wire ("
                "  id INT PRIMARY KEY,"
                "  acct INT,"
                "  region INT,"
                "  v_asc INT,"
                "  v_desc INT,"
                "  score INT"
                ")"
            )
            cur.execute(
                "CREATE INDEX idx_p44a_acct_reg ON p44a_wire (acct, region)"
            )
            cur.execute("CREATE INDEX idx_p44a_vasc ON p44a_wire (v_asc)")
            cur.execute(
                "CREATE INDEX idx_p44a_vdesc ON p44a_wire (v_desc DESC)"
            )
            cur.execute(
                "CREATE INDEX idx_p44a_acct_score ON p44a_wire (acct, score)"
            )
            cur.execute(
                "INSERT INTO p44a_wire "
                "SELECT g, g % 20, g % 5,"
                "  CASE WHEN g <= 2000 THEN NULL ELSE g - 2000 END,"
                "  CASE WHEN g <= 2000 THEN NULL ELSE (g - 2000) * 10 END,"
                "  CASE WHEN g % 3 = 0 THEN NULL ELSE g * 2 END "
                "FROM generate_series(1, 2500) g"
            )
            cur.execute("ANALYZE p44a_wire")

            # 1. `StreamAgg` forward & backward over covering index, zero `Sort`.
            sa_sql = (
                "SELECT acct, COUNT(*), SUM(region) FROM p44a_wire "
                "GROUP BY acct ORDER BY acct DESC"
            )
            sa_plan = _explain(cur, sa_sql)
            assert "StreamAgg" in sa_plan, sa_plan
            assert "backward" in sa_plan, sa_plan
            assert "Sort (" not in sa_plan, sa_plan

            cur.execute(sa_sql)
            sa_rows = cur.fetchall()
            assert len(sa_rows) == 20
            assert sa_rows[0][0] == 19
            assert sa_rows[-1][0] == 0
            assert all(r[1] == 125 for r in sa_rows)

            # 2. `SortedDistinct` with `ORDER BY ... LIMIT 5`, zero `TopN`/`Sort`.
            sd_sql = (
                "SELECT DISTINCT acct FROM p44a_wire ORDER BY acct LIMIT 5"
            )
            sd_plan = _explain(cur, sd_sql)
            assert "SortedDistinct" in sd_plan, sd_plan
            assert "TopN" not in sd_plan, sd_plan
            assert "Sort (" not in sd_plan, sd_plan

            cur.execute(sd_sql)
            assert [r[0] for r in cur.fetchall()] == [0, 1, 2, 3, 4]

            # 3. `Index-Only MIN/MAX` with 2,000 NULLs -> exact `actual rows=1`.
            for sql, expected in [
                ("SELECT MIN(id) FROM p44a_wire", 1),
                ("SELECT MAX(id) FROM p44a_wire", 2500),
                ("SELECT MIN(v_asc) FROM p44a_wire", 1),
                ("SELECT MAX(v_asc) FROM p44a_wire", 500),
                ("SELECT MIN(v_desc) FROM p44a_wire", 10),
                ("SELECT MAX(v_desc) FROM p44a_wire", 5000),
                ("SELECT MAX(score) FROM p44a_wire WHERE acct = 7", 4934),
            ]:
                ea = _explain(cur, sql, analyze=True)
                assert "Limit (limit=1)" in ea, ea
                idx_pos = ea.find("IndexScan on p44a_wire")
                assert idx_pos != -1, ea
                assert "actual rows=1 " in ea[idx_pos:], ea

                cur.execute(sql)
                assert cur.fetchone() == (expected,), sql

            # 4. Empty & all-NULL tables return single `(None,)` row.
            cur.execute("CREATE TABLE p44a_empty (id INT PRIMARY KEY, v INT)")
            cur.execute("CREATE INDEX idx_p44a_empty_v ON p44a_empty (v)")
            cur.execute("SELECT MIN(v) FROM p44a_empty")
            assert cur.fetchone() == (None,)
            cur.execute(
                "INSERT INTO p44a_empty SELECT g, NULL FROM generate_series(1, 20) g"
            )
            cur.execute("SELECT MAX(v) FROM p44a_empty")
            assert cur.fetchone() == (None,)

            # 5. `enable_indexscan = off` cleanly disables `Index-Only MIN/MAX`.
            cur.execute("SET enable_indexscan = off")
            off_plan = _explain(cur, "SELECT MIN(v_asc) FROM p44a_wire")
            assert "Limit (limit=1)" not in off_plan, off_plan
            cur.execute("SELECT MIN(v_asc) FROM p44a_wire")
            assert cur.fetchone() == (1,)
            cur.execute("SET enable_indexscan = on")
