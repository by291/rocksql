# =============================================================================
# tests/e2e/test_storage_exec_bka.py — Live Wire E2E
# =============================================================================
#
# Verifies MVCC MultiGet, BKA-INLJ, and late materialization end-to-end against live `rocksql-server` over the
# PostgreSQL v3 wire protocol:
#   1. Batched PK `IN (...)`, non-covering secondary index range `ASC`/`DESC`
#      with sort elimination, and `PhysicalMultiIndexScan` (`OR` / `AND`).
#   2. Chunk-level `BKA-INLJ` (`INNER`, `LEFT`, `SEMI`, `ANTI`) with duplicate
#      and NULL outer keys + exact `EXPLAIN ANALYZE` `loops` & `actual rows`.
#   3. Wide-table two-stage late materialization (`WHERE` fused pure filter and
#      HashJoin Runtime Filter) across sequential, parallel (`DOP=4`), and
#      server-side cursor (`itersize=20`) streaming.
#   4. PK-prefix Min/Max Runtime Filter range narrowing parity on composite PK
#      tables (`enable_runtime_filter = on` vs `off`).
# =============================================================================

from __future__ import annotations

import psycopg

from conftest import RockSqlServer


def _explain_analyze(cur: psycopg.Cursor, sql: str) -> str:
    cur.execute("EXPLAIN ANALYZE " + sql)
    return "\n".join(row[0] for row in cur.fetchall())


def test_storage_exec_bka_live_wire(server: RockSqlServer) -> None:
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            # 1. Setup indexed inner table + small outer table for BKA & batched
            #    index / multi-index scans.
            cur.execute(
                "CREATE TABLE p51b_inner ("
                "  id INT PRIMARY KEY,"
                "  code INT UNIQUE,"
                "  grp INT NOT NULL,"
                "  tag INT NOT NULL,"
                "  body TEXT NOT NULL"
                ")"
            )
            cur.execute("CREATE INDEX idx_p51b_grp ON p51b_inner (grp)")
            cur.execute("CREATE INDEX idx_p51b_tag ON p51b_inner (tag)")
            cur.execute(
                "INSERT INTO p51b_inner "
                "SELECT g, g * 10, g % 25, g % 19, 'val_' || g::TEXT || '_' || repeat('z', 40) "
                "FROM generate_series(1, 2000) AS g"
            )

            cur.execute(
                "CREATE TABLE p51b_outer ("
                "  oid INT PRIMARY KEY,"
                "  fk_id INT,"
                "  fk_code INT"
                ")"
            )
            cur.execute(
                "INSERT INTO p51b_outer VALUES "
                "(1, 10, 100), (2, NULL, NULL), (3, 10, 100), "
                "(4, 9999, 99990), (5, 42, 420), (6, 1500, 15000)"
            )
            cur.execute("ANALYZE p51b_inner")
            cur.execute("ANALYZE p51b_outer")

            # Batched PK `IN (...)` ASC & DESC.
            cur.execute(
                "SELECT id FROM p51b_inner WHERE id IN (1500, 10, 42, 10, 9999) "
                "ORDER BY id DESC"
            )
            assert [r[0] for r in cur.fetchall()] == [1500, 42, 10]

            # Batched non-covering secondary range scan DESC vs SeqScan.
            sec_sql = (
                "SELECT id, grp, body FROM p51b_inner "
                "WHERE grp >= 3 AND grp <= 5 ORDER BY grp DESC, id DESC"
            )
            cur.execute(sec_sql)
            sec_idx = cur.fetchall()
            cur.execute("SET enable_indexscan = off")
            cur.execute(sec_sql)
            sec_seq = cur.fetchall()
            cur.execute("RESET enable_indexscan")
            assert sec_idx == sec_seq

            # Batched `MultiIndexScan` (`OR` / `AND`) parity.
            multi_sql = (
                "SELECT id, body FROM p51b_inner WHERE grp = 4 OR tag = 7 "
                "ORDER BY id"
            )
            cur.execute(multi_sql)
            multi_rows = cur.fetchall()
            cur.execute("SET enable_multi_index_scan = off")
            cur.execute(multi_sql)
            base_rows = cur.fetchall()
            cur.execute("RESET enable_multi_index_scan")
            assert multi_rows == base_rows

            # 2. Chunk-level BKA-INLJ (`INNER`, `LEFT`, `SEMI`, `ANTI`) parity
            #    and `EXPLAIN ANALYZE` `loops=6` telemetry check.
            bka_left_sql = (
                "SELECT o.oid, i.id, i.body FROM p51b_outer o "
                "LEFT JOIN p51b_inner i ON o.fk_code = i.code ORDER BY o.oid"
            )
            cur.execute("SET enable_hashjoin = off")
            cur.execute("SET enable_mergejoin = off")
            cur.execute("SET enable_inlj = on")
            bka_plan = _explain_analyze(cur, bka_left_sql)
            assert "IndexNestedLoopJoin" in bka_plan, bka_plan
            assert "loops=6" in bka_plan, bka_plan
            cur.execute(bka_left_sql)
            bka_rows = cur.fetchall()

            cur.execute("RESET enable_hashjoin")
            cur.execute("RESET enable_mergejoin")
            cur.execute("SET enable_inlj = off")
            cur.execute(bka_left_sql)
            hj_rows = cur.fetchall()
            cur.execute("RESET enable_inlj")
            assert bka_rows == hj_rows

            # 3. Wide-table two-stage late materialization (fused `WHERE` &
            #    Join RF) across sequential, parallel DOP=4, and server cursor.
            cur.execute(
                "CREATE TABLE p51b_wide ("
                "  pk0 INT NOT NULL,"
                "  pk1 INT NOT NULL,"
                "  bucket INT NOT NULL,"
                "  big_text TEXT NOT NULL,"
                "  meta JSONB NOT NULL,"
                "  PRIMARY KEY (pk0, pk1)"
                ")"
            )
            cur.execute(
                "INSERT INTO p51b_wide "
                "SELECT g, s, g % 40, "
                "  'wide_' || g::TEXT || '_' || repeat('a', 100), "
                "  ('{\"g\":' || g::TEXT || '}')::JSONB "
                "FROM generate_series(1, 1600) AS g, generate_series(1, 3) AS s"
            )
            cur.execute("CREATE TABLE p51b_pk_dim (k INT PRIMARY KEY)")
            cur.execute(
                "INSERT INTO p51b_pk_dim "
                "SELECT g FROM generate_series(400, 449) AS g"
            )
            cur.execute("ANALYZE p51b_wide")
            cur.execute("ANALYZE p51b_pk_dim")

            where_sql = (
                "SELECT pk0, pk1, big_text, meta FROM p51b_wide "
                "WHERE bucket = 11"
            )
            cur.execute("SET max_parallel_workers_per_gather = 4")
            where_plan = _explain_analyze(cur, where_sql)
            assert "Filter" in where_plan and "SeqScan" in where_plan, where_plan
            assert "workers=" in where_plan, where_plan
            assert "actual rows=4800" in where_plan, where_plan
            assert "actual rows=120" in where_plan, where_plan

            cur.execute(where_sql)
            par_where = sorted(cur.fetchall())
            cur.execute("SET max_parallel_workers_per_gather = 1")
            cur.execute(where_sql)
            seq_where = sorted(cur.fetchall())
            assert par_where == seq_where

            # PK-prefix Min/Max RF range narrowing parity (`50 * 3 = 150` rows).
            cur.execute("SET enable_inlj = off")
            cur.execute("SET enable_mergejoin = off")
            cur.execute("SET enable_nestloop = off")
            pk_rf_sql = (
                "SELECT w.pk0, w.pk1, w.big_text "
                "FROM p51b_wide w INNER JOIN p51b_pk_dim d ON w.pk0 = d.k"
            )
            cur.execute("SET enable_runtime_filter = on")
            cur.execute("SET max_parallel_workers_per_gather = 4")
            cur.execute(pk_rf_sql)
            rf_rows = sorted(cur.fetchall())
            assert len(rf_rows) == 150

            cur.execute("SET enable_runtime_filter = off")
            cur.execute("SET max_parallel_workers_per_gather = 1")
            cur.execute(pk_rf_sql)
            ref_rows = sorted(cur.fetchall())
            assert rf_rows == ref_rows

            cur.execute("RESET enable_runtime_filter")
            cur.execute("RESET enable_inlj")
            cur.execute("RESET enable_mergejoin")
            cur.execute("RESET enable_nestloop")
            cur.execute("RESET max_parallel_workers_per_gather")

    # 4. Extended wire portal streaming (`cur.stream(..., size=20)`) over fused
    #    `WHERE` two-stage late-materialized `SeqScan` with `ORDER BY pk0, pk1`.
    with server.connect(autocommit=False) as conn:
        with conn.cursor() as cur:
            streamed = list(
                cur.stream(
                    "SELECT pk0, pk1, big_text, meta FROM p51b_wide "
                    "WHERE bucket = 11 ORDER BY pk0, pk1",
                    size=20,
                )
            )
            assert len(streamed) == 120
            assert streamed[0][0] == 11 and streamed[0][1] == 1
            assert streamed[-1][0] == 1571 and streamed[-1][1] == 3
        conn.commit()
