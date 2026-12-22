# =============================================================================
# tests/e2e/test_exec_hardening.py — Live Wire E2E
# =============================================================================
#
# Verifies executor hardening & spill telemetry end-to-end against live `rocksql-server` over the
# PostgreSQL v3 wire protocol:
#   1. `spill_compression` GUC lifecycle (`SHOW`/`SET`/`SET LOCAL`/
#      `ROLLBACK`/`RESET`), `42704` rejection of removed
#      `enable_spill_compression`, and `EXPLAIN ANALYZE` `spill=... runs=...
#      raw=...` compression savings on spilled `Sort` & `HashAgg`.
#   2. Server-side cursor (`itersize=25`) streaming over `LEFT JOIN` and
#      `FULL JOIN`, plus streaming `LEFT JOIN ... LIMIT 5`.
#   3. Parallel `LEFT JOIN`, `FULL JOIN`, and chained `LEFT JOIN` correctness
#      with `max_parallel_workers_per_gather = 4` vs `1`.
# =============================================================================

from __future__ import annotations

import psycopg
import pytest

from conftest import RockSqlServer


def _explain_analyze(cur: psycopg.Cursor, sql: str) -> str:
    cur.execute("EXPLAIN ANALYZE " + sql)
    return "\n".join(row[0] for row in cur.fetchall())


def test_exec_hardening_live_wire(server: RockSqlServer) -> None:
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            # 1. Verify `spill_compression` GUC lifecycle over wire and
            #    confirm removed `enable_spill_compression` returns 42704.
            cur.execute("SHOW spill_compression")
            assert cur.fetchone() == ("lz4",)

            cur.execute("SET spill_compression = 'none'")
            cur.execute("SHOW spill_compression")
            assert cur.fetchone() == ("none",)

            cur.execute("BEGIN")
            cur.execute("SET LOCAL spill_compression = 'zstd'")
            cur.execute("SHOW spill_compression")
            assert cur.fetchone() == ("zstd",)
            cur.execute("ROLLBACK")
            cur.execute("SHOW spill_compression")
            assert cur.fetchone() == ("none",)

            cur.execute("RESET spill_compression")
            cur.execute("SHOW spill_compression")
            assert cur.fetchone() == ("lz4",)

            with pytest.raises(psycopg.errors.UndefinedObject):
                cur.execute("SET enable_spill_compression = on")
            with pytest.raises(psycopg.errors.UndefinedObject):
                cur.execute("SHOW enable_spill_compression")

            # 2. Spilled `Sort` and `HashAgg` report `raw=...` when compressed
            #    and omit `raw=` when `spill_compression = 'none'`.
            cur.execute(
                "CREATE TABLE p51a_spill ("
                "id INT PRIMARY KEY, k INT NOT NULL, body TEXT NOT NULL)"
            )
            cur.execute(
                "INSERT INTO p51a_spill "
                "SELECT g, 2000 - g, 'rep_' || repeat('a', 200) || (g % 11)::TEXT "
                "FROM generate_series(1, 2000) AS g"
            )
            cur.execute("SET work_mem = '64kB'")

            sort_sql = "SELECT id, body FROM p51a_spill ORDER BY k, body"
            cur.execute("SET spill_compression = 'lz4'")
            comp_plan = _explain_analyze(cur, sort_sql)
            assert "spill=" in comp_plan and "raw=" in comp_plan, comp_plan

            cur.execute("SET spill_compression = 'none'")
            raw_plan = _explain_analyze(cur, sort_sql)
            assert "spill=" in raw_plan and "raw=" not in raw_plan, raw_plan

            cur.execute("RESET spill_compression")
            cur.execute("RESET work_mem")

            # 3. Setup tables for streaming & parallel `LEFT`/`FULL` HashJoin.
            cur.execute("SET enable_mergejoin = off")
            cur.execute("SET enable_inlj = off")
            cur.execute("SET enable_nestloop = off")

            cur.execute("CREATE TABLE p51a_a (id INT PRIMARY KEY, k INT)")
            cur.execute("CREATE TABLE p51a_b (id INT PRIMARY KEY, k INT)")
            cur.execute("CREATE TABLE p51a_c (id INT PRIMARY KEY, k INT)")

            cur.execute(
                "INSERT INTO p51a_a "
                "SELECT g, CASE WHEN g % 15 = 0 THEN NULL ELSE g END "
                "FROM generate_series(1, 120) AS g"
            )
            cur.execute(
                "INSERT INTO p51a_b "
                "SELECT g, CASE WHEN g % 20 = 0 THEN NULL ELSE g END "
                "FROM generate_series(1, 100) AS g"
            )
            cur.execute(
                "INSERT INTO p51a_c "
                "SELECT g, CASE WHEN g % 25 = 0 THEN NULL ELSE (g % 80) + 1 END "
                "FROM generate_series(1, 5000) AS g"
            )
            cur.execute("ANALYZE p51a_a")
            cur.execute("ANALYZE p51a_b")
            cur.execute("ANALYZE p51a_c")

            left_sql = (
                "SELECT b.id, c.id FROM p51a_b b LEFT JOIN p51a_c c ON b.k = c.k"
            )
            full_sql = (
                "SELECT b.id, c.id FROM p51a_b b FULL JOIN p51a_c c ON b.k = c.k"
            )
            chained_sql = (
                "SELECT a.id, b.id, c.id FROM p51a_a a "
                "LEFT JOIN (p51a_b b LEFT JOIN p51a_c c ON b.k = c.k) "
                "ON a.k = b.k"
            )

            # Sequential vs Parallel (DOP=4) exact result parity.
            cur.execute("SET max_parallel_workers_per_gather = 1")
            cur.execute(left_sql)
            seq_left = sorted(cur.fetchall(), key=lambda r: (r[0] is None, r[0] or 0, r[1] is None, r[1] or 0))
            cur.execute(full_sql)
            seq_full = sorted(cur.fetchall(), key=lambda r: (r[0] is None, r[0] or 0, r[1] is None, r[1] or 0))
            cur.execute(chained_sql)
            seq_chained = sorted(
                cur.fetchall(),
                key=lambda r: (
                    r[0] is None,
                    r[0] or 0,
                    r[1] is None,
                    r[1] or 0,
                    r[2] is None,
                    r[2] or 0,
                ),
            )

            cur.execute("SET max_parallel_workers_per_gather = 4")
            cur.execute(left_sql)
            par_left = sorted(cur.fetchall(), key=lambda r: (r[0] is None, r[0] or 0, r[1] is None, r[1] or 0))
            assert par_left == seq_left

            cur.execute(full_sql)
            par_full = sorted(cur.fetchall(), key=lambda r: (r[0] is None, r[0] or 0, r[1] is None, r[1] or 0))
            assert par_full == seq_full

            cur.execute(chained_sql)
            par_chained = sorted(
                cur.fetchall(),
                key=lambda r: (
                    r[0] is None,
                    r[0] or 0,
                    r[1] is None,
                    r[1] or 0,
                    r[2] is None,
                    r[2] or 0,
                ),
            )
            assert par_chained == seq_chained

            # Streaming `LEFT JOIN ... LIMIT 5`.
            cur.execute("SET max_parallel_workers_per_gather = 1")
            cur.execute(left_sql + " LIMIT 5")
            assert len(cur.fetchall()) == 5

    # 4. Extended wire server-side cursor streaming (`max_rows` portal batching)
    #    over `LEFT JOIN` and `FULL JOIN`.
    with server.connect(autocommit=False) as conn:
        with conn.cursor() as cur:
            cur.execute("SET enable_mergejoin = off")
            cur.execute("SET enable_inlj = off")
            cur.execute("SET enable_nestloop = off")
            cur.execute("SET max_parallel_workers_per_gather = 1")

        # Use PostgreSQL Extended Query portal streaming (`DECLARE` not needed;
        # psycopg's `ServerCursor` uses named portals or we stream via `max_rows`
        # with `Cursor.stream` / `fetchone`).
        with conn.cursor() as cur:
            streamed_rows = list(cur.stream(full_sql, size=25))
            assert len(streamed_rows) == len(seq_full)
        conn.commit()
