# =============================================================================
# tests/e2e/test_work_mem_spill.py — work_mem & Spill E2E
# =============================================================================
#
# Live TCP PostgreSQL v3 wire-protocol tests against `rocksql-server` verifying:
#   1. `SET [LOCAL] work_mem`, `SHOW work_mem`, and `RESET work_mem` over live
#      `psycopg` connections (including `22023` error rejection on out-of-range
#      values).
#   2. Spilled external `ORDER BY` and partitioned Grace-Hash `SELECT DISTINCT`
#      under `SET work_mem = '64kB'` produce exact identical results to
#      `SET work_mem = '64MB'` and report `memory=` + `spill=` in
#      `EXPLAIN ANALYZE`.
# =============================================================================

from __future__ import annotations

from collections.abc import Callable

import psycopg
import pytest

from conftest import RockSqlServer


def _parse_pg_size_bytes(raw: str) -> int:
    if raw.endswith("GB"):
        return int(raw[:-2]) * 1024 * 1024 * 1024
    if raw.endswith("MB"):
        return int(raw[:-2]) * 1024 * 1024
    if raw.endswith("kB"):
        return int(raw[:-2]) * 1024
    if raw.endswith("B"):
        return int(raw[:-1])
    raise ValueError(f"unexpected PG size string: {raw!r}")


def test_work_mem_guc_and_spilled_sort_distinct_e2e(
    server: RockSqlServer,
    server_factory: Callable[..., RockSqlServer],
) -> None:
    """Verify work_mem GUC and spilled Sort/Distinct over live TCP psycopg."""
    with server.connect(autocommit=True) as conn:
        max_qm_row = conn.execute("SHOW max_query_memory").fetchone()
        assert max_qm_row is not None
        max_qm_bytes = _parse_pg_size_bytes(max_qm_row[0])
        expected_wm_mib = min(64, max(4, (max_qm_bytes // 16) // (1024 * 1024)))
        expected_default_wm = f"{expected_wm_mib}MB"
        assert conn.execute("SHOW work_mem").fetchone() == (expected_default_wm,)

        conn.execute("SET work_mem = '64kB'")
        assert conn.execute("SHOW work_mem").fetchone() == ("64kB",)

        with pytest.raises(psycopg.errors.InvalidParameterValue):
            conn.execute("SET work_mem = '32kB'")

        conn.execute(
            "CREATE TABLE p31a_spill ("
            "  id INT PRIMARY KEY, "
            "  grp INT, "
            "  payload TEXT"
            ")"
        )
        conn.execute(
            "INSERT INTO p31a_spill "
            "SELECT g, (g * 17) % 100, repeat('X', 600) || '_' || (g % 250)::text "
            "FROM generate_series(1, 500) AS g"
        )

        # Compare spilled Sort (64kB) against in-memory Sort (64MB).
        sort_sql = "SELECT id, grp, length(payload) FROM p31a_spill ORDER BY payload DESC, id ASC"
        conn.execute("SET work_mem = '64MB'")
        expected_sort = conn.execute(sort_sql).fetchall()
        assert len(expected_sort) == 500

        conn.execute("SET work_mem = '64kB'")
        spilled_sort = conn.execute(sort_sql).fetchall()
        assert spilled_sort == expected_sort

        explain_sort = "\n".join(
            r[0] for r in conn.execute(f"EXPLAIN ANALYZE {sort_sql}").fetchall()
        )
        assert "memory=" in explain_sort
        assert "spill=" in explain_sort

        # Compare spilled Distinct (64kB) against in-memory Distinct (64MB).
        distinct_sql = "SELECT DISTINCT payload FROM p31a_spill ORDER BY payload ASC"
        conn.execute("SET work_mem = '64MB'")
        expected_dist = conn.execute(distinct_sql).fetchall()
        assert len(expected_dist) == 250

        conn.execute("SET work_mem = '64kB'")
        spilled_dist = conn.execute(distinct_sql).fetchall()
        assert spilled_dist == expected_dist

        explain_dist = "\n".join(
            r[0]
            for r in conn.execute(
                "EXPLAIN ANALYZE SELECT DISTINCT payload FROM p31a_spill"
            ).fetchall()
        )
        assert "memory=" in explain_dist
        assert "spill=" in explain_dist

        conn.execute("RESET work_mem")
        assert conn.execute("SHOW work_mem").fetchone() == (expected_default_wm,)

    explicit_srv = server_factory(extra_args=["--work-mem=4194304"])
    with explicit_srv.connect(autocommit=True) as conn:
        assert conn.execute("SHOW work_mem").fetchone() == ("4MB",)
