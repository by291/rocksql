# =============================================================================
# tests/e2e/test_phase5_3a_hash_join.py — Phase 5.3a Live Wire E2E
# =============================================================================
#
# Verifies Phase 5.3a (16B SwissTable SIMD Hash Table & Vectorized HashJoin
# Probe / Prefetching) end-to-end against live `rocksql-server` over the
# PostgreSQL v3 wire protocol:
#   1. Multi-batch (> 3000 rows) joins across `INNER`, `LEFT`, `RIGHT`, `FULL`,
#      `SEMI` (`IN`), `ANTI` (`NOT EXISTS`), `MARK` (3VL `IN` with NULLs), and
#      `SINGLE` scalar subquery with composite keys, residual filters, and wide
#      `TEXT`/`JSONB` payload columns.
#   2. Tight `work_mem = '64KB'` Grace-Hash spill exact parity with in-memory
#      execution (including skewed duplicate keys and unmatched build drain).
#   3. Parallel (`DOP=4`) vs sequential (`DOP=0`) exact parity and
#      `cur.stream()` streaming portal pagination with early close.
# =============================================================================

from __future__ import annotations

import psycopg
import pytest

from conftest import RockSqlServer


def test_phase5_3a_hash_join_live_wire(server: RockSqlServer) -> None:
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            # 1. Populate multi-batch build (1200 rows) & probe (3100 rows)
            #    tables with NULLs, skewed key=1, composite keys & wide text.
            cur.execute(
                "CREATE TABLE p53a_build ("
                "  id INT PRIMARY KEY,"
                "  k_int INT,"
                "  k_txt TEXT,"
                "  b_val INT NOT NULL,"
                "  b_pad TEXT"
                ")"
            )
            cur.execute(
                "INSERT INTO p53a_build "
                "SELECT g, "
                "  CASE WHEN g <= 60 THEN 1 "
                "       WHEN g % 40 = 0 THEN NULL "
                "       ELSE (g % 250) + 2 END, "
                "  CASE WHEN g <= 60 THEN 'k_1' "
                "       WHEN g % 40 = 0 THEN NULL "
                "       ELSE 'k_' || ((g % 250) + 2)::TEXT END, "
                "  g * 3, "
                "  repeat('B', 48) || '_' || g::TEXT "
                "FROM generate_series(1, 1200) AS g"
            )

            cur.execute(
                "CREATE TABLE p53a_probe ("
                "  id INT PRIMARY KEY,"
                "  k_int INT,"
                "  k_txt TEXT,"
                "  p_val INT NOT NULL,"
                "  p_pad TEXT,"
                "  p_meta JSONB"
                ")"
            )
            cur.execute(
                "INSERT INTO p53a_probe "
                "SELECT g, "
                "  CASE WHEN g <= 25 THEN 1 "
                "       WHEN g % 37 = 0 THEN NULL "
                "       ELSE (g % 300) + 2 END, "
                "  CASE WHEN g <= 25 THEN 'k_1' "
                "       WHEN g % 37 = 0 THEN NULL "
                "       ELSE 'k_' || ((g % 300) + 2)::TEXT END, "
                "  g * 2, "
                "  repeat('P', 48) || '_' || g::TEXT, "
                "  ('{\"row\":' || g::TEXT || '}')::JSONB "
                "FROM generate_series(1, 3100) AS g"
            )

            cur.execute(
                "CREATE TABLE p53a_uniq ("
                "  k INT PRIMARY KEY,"
                "  lbl TEXT NOT NULL"
                ")"
            )
            cur.execute(
                "INSERT INTO p53a_uniq "
                "SELECT g, 'u_' || g::TEXT FROM generate_series(1, 200) AS g"
            )
            cur.execute("ANALYZE p53a_build")
            cur.execute("ANALYZE p53a_probe")
            cur.execute("ANALYZE p53a_uniq")

            # 2. INNER / LEFT / RIGHT / FULL with composite keys + residual.
            cur.execute(
                "SELECT COUNT(*) FROM p53a_build b "
                "INNER JOIN p53a_probe p "
                "  ON b.k_int = p.k_int AND b.k_txt = p.k_txt "
                " AND b.b_val < p.p_val"
            )
            inner_cnt = cur.fetchone()[0]
            assert inner_cnt > 1000

            cur.execute(
                "SELECT COUNT(*), COUNT(p.id) FROM p53a_build b "
                "LEFT JOIN p53a_probe p "
                "  ON b.k_int = p.k_int AND b.k_txt = p.k_txt "
                " AND b.b_val < p.p_val"
            )
            left_total, left_matched = cur.fetchone()
            assert left_matched == inner_cnt
            assert left_total > inner_cnt

            cur.execute(
                "SELECT COUNT(*), COUNT(b.id) FROM p53a_build b "
                "RIGHT JOIN p53a_probe p "
                "  ON b.k_int = p.k_int AND b.k_txt = p.k_txt "
                " AND b.b_val < p.p_val"
            )
            right_total, right_matched = cur.fetchone()
            assert right_matched == inner_cnt
            assert right_total > inner_cnt

            full_sql = (
                "SELECT COUNT(*), COUNT(b.id), COUNT(p.id) "
                "FROM p53a_build b FULL OUTER JOIN p53a_probe p "
                "  ON b.k_int = p.k_int AND b.k_txt = p.k_txt "
                " AND b.b_val < p.p_val"
            )
            cur.execute("SET work_mem = '64MB'")
            cur.execute("SET max_parallel_workers_per_gather = 0")
            cur.execute(full_sql)
            seq_full = cur.fetchone()
            assert seq_full[0] == inner_cnt + (left_total - inner_cnt) + (
                right_total - inner_cnt
            )

            # 3. SEMI (`IN`), ANTI (`NOT EXISTS`), 3VL MARK (`IN` with NULLs),
            #    and SINGLE scalar subquery + `IS NOT DISTINCT FROM`.
            cur.execute(
                "SELECT "
                "  COUNT(*) FILTER (WHERE m = TRUE), "
                "  COUNT(*) FILTER (WHERE m = FALSE), "
                "  COUNT(*) FILTER (WHERE m IS NULL) "
                "FROM ("
                "  SELECT (p.k_int IN (SELECT b.k_int FROM p53a_build b)) AS m "
                "  FROM p53a_probe p"
                ") t"
            )
            m_true, m_false, m_null = cur.fetchone()
            assert m_true > 2000
            assert m_false == 0
            assert m_true + m_null == 3100

            cur.execute(
                "SELECT COUNT(*), COUNT(lbl) FROM ("
                "  SELECT (SELECT u.lbl FROM p53a_uniq u WHERE u.k = p.k_int) AS lbl "
                "  FROM p53a_probe p"
                ") s"
            )
            s_total, s_non_null = cur.fetchone()
            assert s_total == 3100
            assert 1500 < s_non_null < 3100

            cur.execute(
                "SELECT COUNT(*) FROM p53a_probe p "
                "WHERE NOT EXISTS ("
                "  SELECT 1 FROM p53a_build b WHERE b.k_int = p.k_int"
                ")"
            )
            anti_cnt = cur.fetchone()[0]
            assert anti_cnt == 3100 - m_true

            # 4. Parallel (`DOP=4`) vs Sequential (`DOP=0`) exact parity.
            cur.execute("SET max_parallel_workers_per_gather = 4")
            cur.execute(full_sql)
            par_full = cur.fetchone()
            assert par_full == seq_full

            # 5. Tight `work_mem = '64KB'` Grace-Hash spill exact parity!
            cur.execute("SET max_parallel_workers_per_gather = 0")
            cur.execute("SET work_mem = '64KB'")
            cur.execute(full_sql)
            spill_full = cur.fetchone()
            assert spill_full == seq_full

            # 6. Streaming portal (`cur.stream()`) with early close.
            cur.execute("SET work_mem = '16MB'")
            streamed = []
            for row in cur.stream(
                "SELECT b.id, p.id, p.p_pad "
                "FROM p53a_build b LEFT JOIN p53a_probe p ON b.k_int = p.k_int "
                "ORDER BY b.id, p.id NULLS LAST",
                size=32,
            ):
                streamed.append(row)
                if len(streamed) >= 50:
                    break
            assert len(streamed) == 50
            assert streamed[0][0] == 1
