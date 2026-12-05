# =============================================================================
# tests/e2e/test_phase5_5a_zero_copy_mem_disk_window.py — Phase 5.5a Live Wire E2E
# =============================================================================
#
# End-to-end live `rocksql-server` PostgreSQL v3 wire tests for Phase 5.5a
# (Bottleneck E5-b):
#   1. Large multi-chunk zero-copy result set delivery + timezone-aware
#      `TIMESTAMPTZ` formatting (`SET TIME ZONE '+08:00'`).
#   2. Suspended Extended Query portal + interleaved DML triggering
#      `MaterializeSuspendedInTxnPortals()`, resuming cleanly to
#      `CommandComplete` and returning 0 rows + `SELECT <N>` on re-execute.
#   3. Concurrent 4-connection heavy analytical queries (`Sort`, `HashAgg`,
#      `HashJoin`) under tight `--max-query-memory 524288` (`512 KiB`).
#   4. Out-of-core block-paged sliding/navigation/`RANGE`/`GROUPS`/`EXCLUDE`
#      SQL window queries under `work_mem = '64KB'` vs `'64MB'` (`DOP = 0` &
#      `DOP = 4`) with `EXPLAIN ANALYZE` asserting `spill=`.
# =============================================================================

from __future__ import annotations

import concurrent.futures
from collections.abc import Callable

import psycopg

from conftest import PgRawClient, RockSqlServer


def _explain(cur: psycopg.Cursor, sql: str) -> str:
    cur.execute("EXPLAIN ANALYZE " + sql)
    return "\n".join(row[0] for row in cur.fetchall())


def test_phase5_5a_zero_copy_wire_mem_arb_and_disk_window(
    server_factory: Callable[..., RockSqlServer],
) -> None:
    server = server_factory(extra_args=["--max-query-memory", "524288"])

    # 1. Seed tables + verify large multi-chunk result delivery & TIMESTAMPTZ.
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("SET TIME ZONE '+08:00'")
            cur.execute(
                "CREATE TABLE p55a_wire ("
                "  id INT PRIMARY KEY,"
                "  part_id INT NOT NULL,"
                "  grp INT NOT NULL,"
                "  val INT NOT NULL,"
                "  ts TIMESTAMPTZ NOT NULL,"
                "  tag TEXT NOT NULL,"
                "  pad TEXT NOT NULL"
                ")"
            )
            cur.execute(
                "INSERT INTO p55a_wire "
                "SELECT g, (g % 4) + 1, (g / 4) % 250, (g % 31) - 10,"
                "       TIMESTAMP WITH TIME ZONE '2025-07-01 00:00:00+00',"
                "       't' || (g % 13)::TEXT,"
                "       repeat(substr('ABCDEFGHIJKLMNOPQRSTUVWXYZ', (g % 26) + 1, 1), 220) || g::TEXT "
                "FROM generate_series(1, 3200) AS g"
            )

            # Large multi-chunk query verifying exact row count and `+08:00` TZ.
            cur.execute(
                "SELECT id, ts::TEXT, length(pad) FROM p55a_wire ORDER BY id"
            )
            rows = cur.fetchall()
            assert len(rows) == 3200
            assert rows[0][0] == 1
            assert rows[0][1] == "2025-07-01 08:00:00+08"
            assert rows[-1][0] == 3200

    # 2. Suspended Extended Query portal materialized by interleaved DML, then
    #    resumed to EOF and re-executed cleanly over raw PostgreSQL v3 wire.
    with PgRawClient("127.0.0.1", server.port) as cli:
        cli.startup("postgres", "rocksql")

        # BEGIN
        cli.send_simple_query("BEGIN")
        msgs, txn_st = cli.read_until_ready()
        assert txn_st == "T"
        assert any(t == "C" and b"BEGIN" in p for t, p in msgs)

        # Parse + Bind + Execute(max_rows=5) on named portal `p_mat`.
        cli.send_parse(
            "s_mat",
            "SELECT id, tag FROM p55a_wire WHERE id <= 30 ORDER BY id",
        )
        cli.send_bind("p_mat", "s_mat", [], [], [])
        cli.send_execute("p_mat", max_rows=5)
        cli.send_sync()
        msgs, txn_st = cli.read_until_ready()
        assert txn_st == "T"
        data_rows_1 = [p for t, p in msgs if t == "D"]
        assert len(data_rows_1) == 5
        assert any(t == "s" for t, _ in msgs)  # PortalSuspended

        # Interleaved DML in the same txn triggers `MaterializeSuspendedInTxnPortals()`.
        cli.send_simple_query(
            "INSERT INTO p55a_wire VALUES "
            "(9999, 1, 1, 1, TIMESTAMP WITH TIME ZONE '2025-07-01 00:00:00+00', 'x', 'y')"
        )
        msgs, txn_st = cli.read_until_ready()
        assert txn_st == "T"
        assert any(t == "C" and b"INSERT 0 1" in p for t, p in msgs)

        # Resume materialized portal `p_mat` for remaining 25 rows.
        cli.send_execute("p_mat", max_rows=0)
        cli.send_sync()
        msgs, txn_st = cli.read_until_ready()
        assert txn_st == "T"
        data_rows_2 = [p for t, p in msgs if t == "D"]
        assert len(data_rows_2) == 25
        assert any(t == "C" and b"SELECT 30" in p for t, p in msgs)

        # Re-execute exhausted portal -> 0 rows + `SELECT 30`.
        cli.send_execute("p_mat", max_rows=0)
        cli.send_sync()
        msgs, txn_st = cli.read_until_ready()
        assert txn_st == "T"
        assert [p for t, p in msgs if t == "D"] == []
        assert any(t == "C" and b"SELECT 30" in p for t, p in msgs)

        cli.send_close("P", "p_mat")
        cli.send_sync()
        cli.read_until_ready()

        cli.send_simple_query("ROLLBACK")
        cli.read_until_ready()

    # 3. Concurrent 4-connection heavy analytical queries under `--max-query-memory 524288`.
    queries = [
        "SELECT id, val FROM p55a_wire ORDER BY pad DESC, id ASC LIMIT 150",
        "SELECT grp, COUNT(*), SUM(val), MAX(pad) FROM p55a_wire GROUP BY grp ORDER BY grp",
        (
            "SELECT a.grp, COUNT(*), SUM(a.val + b.val) "
            "FROM p55a_wire a JOIN p55a_wire b "
            "  ON a.grp = b.grp AND b.id <= 600 "
            "WHERE a.id <= 1200 "
            "GROUP BY a.grp ORDER BY a.grp"
        ),
        "SELECT DISTINCT grp, val FROM p55a_wire ORDER BY grp, val LIMIT 200",
    ]

    expected_by_q: list[list[tuple]] = []
    with server.connect(autocommit=True) as ref_conn:
        with ref_conn.cursor() as cur:
            cur.execute("SET work_mem = '512KB'")
            for q in queries:
                cur.execute(q)
                expected_by_q.append(cur.fetchall())

    def _run_worker(worker_idx: int) -> None:
        with server.connect(autocommit=True) as wconn:
            with wconn.cursor() as wcur:
                wcur.execute("SET work_mem = '512KB'")
                for r in range(2):
                    qi = (worker_idx + r) % len(queries)
                    wcur.execute(queries[qi])
                    assert wcur.fetchall() == expected_by_q[qi]

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_run_worker, i) for i in range(4)]
        for fut in futs:
            fut.result()

    # 4. Out-of-core block-paged sliding/navigation/GROUPS/RANGE/EXCLUDE window
    #    parity under `work_mem = '64KB'` vs `'64MB'` (`DOP = 0` and `DOP = 4`).
    #    Order-sensitive ROWS/LAG/LEAD/STRING_AGG use unique `(grp, id)` order;
    #    tie-rich GROUPS/RANGE use peer-order-invariant aggregates.
    win_sql = (
        "SELECT id, "
        "  SUM(val) OVER (PARTITION BY part_id ORDER BY grp, id "
        "    ROWS BETWEEN 90 PRECEDING AND 90 FOLLOWING EXCLUDE CURRENT ROW), "
        "  MAX(pad) OVER (PARTITION BY part_id ORDER BY grp, id "
        "    ROWS BETWEEN 40 PRECEDING AND 40 FOLLOWING), "
        "  STRING_AGG(tag, ',') OVER (PARTITION BY part_id ORDER BY grp, id "
        "    ROWS BETWEEN 2 PRECEDING AND 2 FOLLOWING EXCLUDE CURRENT ROW), "
        "  LAG(val, 80, -9) OVER (PARTITION BY part_id ORDER BY grp, id), "
        "  LEAD(val, 80, -8) OVER (PARTITION BY part_id ORDER BY grp, id), "
        "  SUM(val) OVER (PARTITION BY part_id ORDER BY grp "
        "    GROUPS BETWEEN 2 PRECEDING AND 2 FOLLOWING EXCLUDE GROUP), "
        "  SUM(val) OVER (PARTITION BY part_id ORDER BY grp "
        "    GROUPS BETWEEN 2 PRECEDING AND 2 FOLLOWING EXCLUDE TIES), "
        "  SUM(val) OVER (PARTITION BY part_id ORDER BY grp "
        "    RANGE BETWEEN 5 PRECEDING AND 5 FOLLOWING) "
        "FROM p55a_wire ORDER BY id"
    )

    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("SET max_parallel_workers_per_gather = 0")
            cur.execute("SET work_mem = '64MB'")
            cur.execute(win_sql)
            expected_win = cur.fetchall()

            cur.execute("SET work_mem = '64KB'")
            cur.execute(win_sql)
            assert cur.fetchall() == expected_win

            cur.execute("SET max_parallel_workers_per_gather = 4")
            cur.execute(win_sql)
            assert cur.fetchall() == expected_win

            plan = _explain(cur, win_sql)
            assert "spill=" in plan, f"Expected spill= in EXPLAIN ANALYZE:\n{plan}"
