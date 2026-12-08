# =============================================================================
# tests/e2e/test_cost_model_fk.py — Cost Model & FK-PK Wire E2E
# =============================================================================
#
# Verifies FK-PK cardinality & cost-model GUCs end-to-end against live `rocksql-server` over PostgreSQL
# wire protocol (`psycopg`):
#   1. `parallel_setup_cost` and `parallel_tuple_cost` GUCs (`SHOW`, `SET`,
#      `SET LOCAL` savepoint rollback, `RESET`, and SQLSTATE `22023` error).
#   2. Composite FK-PK join cardinality estimation & query results over wire.
#   3. Wide-table covering index selection, `work_mem = '64kB'` width-aware
#      `HashJoin` build-side flip, and `generate_series(1, 10000)` join build
#      orientation over wire.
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


def _first_scan_after_hash_join(explain: str) -> str:
    idx = explain.find("HashJoin")
    assert idx != -1, f"HashJoin not found in EXPLAIN:\n{explain}"
    m = re.search(r"(?:SeqScan|IndexScan) on ([a-zA-Z0-9_]+)", explain[idx:])
    return m.group(1) if m else ""


def test_fk_cost_model_gucs_and_table_func_wire(
    server: RockSqlServer,
) -> None:
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            # 1. Parallel cost GUCs: SHOW, SET, 22023 validation, savepoint rollback.
            cur.execute("SHOW parallel_setup_cost")
            assert cur.fetchone() == ("1000",)
            cur.execute("SHOW parallel_tuple_cost")
            assert cur.fetchone() == ("0.1",)

            with pytest.raises(psycopg.errors.InvalidParameterValue):
                cur.execute("SET parallel_setup_cost = -5")
            with pytest.raises(psycopg.errors.InvalidParameterValue):
                cur.execute("SET parallel_tuple_cost = 'NaN'")

            cur.execute("SET parallel_setup_cost = 400")
            cur.execute("SHOW parallel_setup_cost")
            assert cur.fetchone() == ("400",)

            cur.execute("BEGIN")
            cur.execute("SAVEPOINT sp_guc")
            cur.execute("SET LOCAL parallel_setup_cost = 10")
            cur.execute("SHOW parallel_setup_cost")
            assert cur.fetchone() == ("10",)
            cur.execute("ROLLBACK TO SAVEPOINT sp_guc")
            cur.execute("SHOW parallel_setup_cost")
            assert cur.fetchone() == ("400",)
            cur.execute("COMMIT")
            cur.execute("RESET ALL")

            # 2. Composite FK-PK join cardinality over wire.
            cur.execute(
                "CREATE TABLE fk_parent ("
                "  k1 INT NOT NULL,"
                "  k2 INT NOT NULL,"
                "  grp INT NOT NULL,"
                "  PRIMARY KEY (k1, k2)"
                ")"
            )
            cur.execute(
                "CREATE TABLE fk_child ("
                "  id INT PRIMARY KEY,"
                "  k1 INT NOT NULL,"
                "  k2 INT NOT NULL,"
                "  FOREIGN KEY (k1, k2) REFERENCES fk_parent(k1, k2)"
                ")"
            )
            cur.execute(
                "INSERT INTO fk_parent "
                "SELECT ((g - 1) / 10) + 1, ((g - 1) % 10) + 1, (g % 2) + 1 "
                "FROM generate_series(1, 100) AS g"
            )
            cur.execute(
                "INSERT INTO fk_child "
                "SELECT g, (((g - 1) % 100) / 10) + 1, (((g - 1) % 100) % 10) + 1 "
                "FROM generate_series(1, 600) AS g"
            )
            cur.execute("ANALYZE fk_parent")
            cur.execute("ANALYZE fk_child")

            fk_sql = (
                "SELECT c.id, p.grp FROM fk_child c "
                "JOIN fk_parent p ON c.k1 = p.k1 AND c.k2 = p.k2 "
                "WHERE p.grp = 1"
            )
            fk_exp = _explain(cur, fk_sql)
            assert 250.0 <= _extract_rows(fk_exp, "HashJoin") <= 350.0, fk_exp
            cur.execute(f"SELECT COUNT(*) FROM ({fk_sql}) sub")
            assert cur.fetchone() == (300,)

            # 3. Wide-table covering index + work_mem build-side flip.
            cur.execute(
                "CREATE TABLE e2e_wide ("
                "  id INT PRIMARY KEY,"
                "  k INT NOT NULL,"
                "  payload TEXT NOT NULL"
                ")"
            )
            cur.execute("CREATE INDEX idx_e2e_wide_k ON e2e_wide (k)")
            cur.execute(
                "INSERT INTO e2e_wide "
                "SELECT g, g, repeat('W', 2000) "
                "FROM generate_series(1, 120) AS g"
            )
            cur.execute(
                "CREATE TABLE e2e_narrow (id INT PRIMARY KEY, k INT NOT NULL)"
            )
            cur.execute(
                "INSERT INTO e2e_narrow "
                "SELECT g, g FROM generate_series(1, 180) AS g"
            )
            cur.execute("ANALYZE e2e_wide")
            cur.execute("ANALYZE e2e_narrow")

            cov_exp = _explain(
                cur, "SELECT id, k FROM e2e_wide WHERE k <= 60"
            )
            assert "IndexScan" in cov_exp and "covering=true" in cov_exp, cov_exp

            cur.execute("SET enable_inlj = off")
            join_sql = (
                "SELECT w.id, w.payload, n.id FROM e2e_wide w "
                "JOIN e2e_narrow n ON w.k = n.k"
            )
            cur.execute("SET work_mem = '4MB'")
            assert _first_scan_after_hash_join(_explain(cur, join_sql)) == "e2e_wide"
            cur.execute("SET work_mem = '64kB'")
            assert (
                _first_scan_after_hash_join(_explain(cur, join_sql))
                == "e2e_narrow"
            )
            cur.execute(f"SELECT COUNT(*) FROM ({join_sql}) sub")
            assert cur.fetchone() == (120,)

            # 4. generate_series(1, 10000) join build orientation.
            cur.execute("RESET ALL")
            cur.execute("SET enable_inlj = off")
            gs_sql = (
                "SELECT n.id FROM generate_series(1, 10000) AS g "
                "JOIN e2e_narrow n ON g = n.id"
            )
            gs_exp = _explain(cur, gs_sql)
            assert _first_scan_after_hash_join(gs_exp) == "e2e_narrow", gs_exp
            cur.execute(f"SELECT COUNT(*) FROM ({gs_sql}) sub")
            assert cur.fetchone() == (180,)
