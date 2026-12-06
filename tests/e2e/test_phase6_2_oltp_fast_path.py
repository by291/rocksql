# =============================================================================
# tests/e2e/test_phase6_2_oltp_fast_path.py — Phase 6.2 Live Wire E2E Test
# =============================================================================
#
# Exercises Phase 6.2 (H5 & H6) end-to-end over live PostgreSQL v3 TCP wire:
#   - Single-hop Simple Query SELECT / INSERT / UPDATE / DELETE, immediate
#     error deferral before RowDescription, multi-statement scripts, and large
#     multi-batch streaming SELECT (> 2,500 rows).
#   - Prepared Extended Query PK SELECT / UPDATE / DELETE (0-warmup Generic
#     Plan + Parse bind reuse) and one-shot parameterized queries (`%t`).
#   - Wide 50-column table UPDATE, column-pruned DELETE, secondary index
#     consistency, and `DELETE ... RETURNING`.
#   - `EXPLAIN (ANALYZE, BUFFERS)` verifying non-parallel 1-row PK IndexScan
#     and wide PK range IndexScan preference over SeqScan.
# =============================================================================

from __future__ import annotations

from collections.abc import Callable

import psycopg
import pytest

from conftest import RockSqlServer


def test_phase6_2_oltp_fast_path_live_wire(
    server_factory: Callable[..., RockSqlServer],
) -> None:
    server = server_factory(
        extra_args=[
            "--worker-threads=4",
            "--gc-interval-ms=0",
        ]
    )

    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            # 1. Single-hop Simple Query DDL / DML / SELECT / error deferral.
            cur.execute(
                "CREATE TABLE p62_kv (id INT PRIMARY KEY, v INT NOT NULL, label TEXT)"
            )
            cur.execute("INSERT INTO p62_kv VALUES (1, 10, 'one')")
            cur.execute("INSERT INTO p62_kv VALUES (2, 20, 'two')")
            cur.execute("UPDATE p62_kv SET v = 25 WHERE id = 2")
            cur.execute("SELECT id, v, label FROM p62_kv WHERE id = 2")
            assert cur.fetchone() == (2, 25, "two")

            with pytest.raises(psycopg.errors.DivisionByZero):
                cur.execute("SELECT 1 / 0")

            # Connection stays completely healthy after error deferral.
            cur.execute("SELECT id, v FROM p62_kv WHERE id = 1")
            assert cur.fetchone() == (1, 10)

            # 2. Multi-statement Simple Query script (`has_more_statements == true`).
            cur.execute(
                "INSERT INTO p62_kv VALUES (3, 30, 'three');"
                "UPDATE p62_kv SET v = 35 WHERE id = 3;"
                "SELECT id, v FROM p62_kv WHERE id = 3"
            )
            assert cur.nextset()
            assert cur.nextset()
            assert cur.fetchone() == (3, 35)

            # 3. Large multi-batch streaming Simple Query (> 2,500 rows).
            cur.execute(
                "INSERT INTO p62_kv "
                "SELECT g, g * 2, 'r_' || g::TEXT "
                "FROM generate_series(10, 2609) AS g"
            )
            cur.execute("ANALYZE p62_kv")
            cur.execute("SELECT id, v FROM p62_kv ORDER BY id")
            rows = cur.fetchall()
            assert len(rows) == 2603
            assert rows[0] == (1, 10)
            assert rows[-1] == (2609, 5218)

            # 4. Prepared Extended Query (`%t` text format): instant unique-PK
            #    Generic Plan + Parse bind reuse across repeated executions.
            for pk in (10, 500, 1500, 2609):
                cur.execute(
                    "SELECT v, label FROM p62_kv WHERE id = %t",
                    (pk,),
                    prepare=True,
                )
                assert cur.fetchone() == (pk * 2, f"r_{pk}")

            for pk in (10, 500):
                cur.execute(
                    "UPDATE p62_kv SET v = v + %t WHERE id = %t",
                    (7, pk),
                    prepare=True,
                )
            cur.execute("SELECT v FROM p62_kv WHERE id = %t", (500,))
            assert cur.fetchone() == (1007,)

            cur.execute(
                "DELETE FROM p62_kv WHERE id = %t",
                (2609,),
                prepare=True,
            )
            cur.execute("SELECT COUNT(*) FROM p62_kv WHERE id = %t", (2609,))
            assert cur.fetchone() == (0,)

            # 5. EXPLAIN (ANALYZE, BUFFERS) verifies non-parallel 1-row PK
            #    IndexScan and wide PK range IndexScan preference over SeqScan.
            cur.execute(
                "EXPLAIN (ANALYZE, BUFFERS) "
                "SELECT v FROM p62_kv WHERE id = 500"
            )
            pt_plan = "\n".join(r[0] for r in cur.fetchall())
            assert "IndexScan" in pt_plan
            assert "workers=" not in pt_plan

            cur.execute(
                "EXPLAIN SELECT id, v FROM p62_kv WHERE id BETWEEN 100 AND 2000"
            )
            rng_plan = "\n".join(r[0] for r in cur.fetchall())
            assert "IndexScan" in rng_plan

            # 6. Wide 50-column table low-boxing UPDATE, column-pruned DELETE,
            #    secondary index maintenance, and DELETE ... RETURNING.
            cols = ", ".join(
                f"c{i} INT" if i % 2 == 0 else f"c{i} TEXT"
                for i in range(2, 50)
            )
            cur.execute(
                f"CREATE TABLE p62_wide (id INT PRIMARY KEY, tag TEXT NOT NULL, {cols})"
            )
            cur.execute("CREATE INDEX idx_p62_wide_tag ON p62_wide (tag)")

            for wid in (1, 2, 3):
                vals = ", ".join(
                    str(wid * 100 + i) if i % 2 == 0 else f"'w{wid}_{i}'"
                    for i in range(2, 50)
                )
                cur.execute(
                    f"INSERT INTO p62_wide VALUES ({wid}, 't{wid}', {vals})"
                )

            cur.execute(
                "UPDATE p62_wide SET tag = %t, c2 = c2 + 10 WHERE id = %t",
                ("t2_new", 2),
            )
            cur.execute(
                "SELECT id, c2, c48, c49 FROM p62_wide WHERE tag = %t",
                ("t2_new",),
            )
            assert cur.fetchone() == (2, 212, 248, "w2_49")

            cur.execute(
                "DELETE FROM p62_wide WHERE id = %t RETURNING id, c49",
                (2,),
            )
            assert cur.fetchone() == (2, "w2_49")

            cur.execute("SELECT id FROM p62_wide WHERE tag = %t", ("t2_new",))
            assert cur.fetchone() is None
