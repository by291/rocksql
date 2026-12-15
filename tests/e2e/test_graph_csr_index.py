# =============================================================================
# tests/e2e/test_graph_csr_index.py — Live TCP Wire Native Graph CSR Index E2E
# =============================================================================
#
# End-to-end tests exercising RockSQL's native `USING graph` CSR/CSC sidecar
# index and all 10 SQL graph functions over a live PostgreSQL v3 TCP server
# (`rocksql-server` + `psycopg` v3 + `psql`):
#   1. Online DDL lifecycle, `pg_am` / `pg_get_indexdef` / `rocksql_graph_indexes`
#      21-column telemetry, clean server restart Zero-WAL persistence,
#      `ALTER TABLE`, `TRUNCATE`, and `DROP INDEX`.
#   2. All 10 SQL graph built-ins across `INT64`, `UUID`, and `TEXT` node keys
#      via Extended Query Protocol (`%t` bound parameters), wire array `path`
#      decoding, and exact PostgreSQL SQLSTATE error codes (`22023`, `42704`,
#      `0A000`).
#   3. Dual-connection MVCC / RYOW / `SAVEPOINT` isolation, `SERIALIZABLE` SSI
#      write-skew detection (`40001`), and standalone autocommit `ACCESS_SHARE`
#      MDL serialization against concurrent `DROP INDEX`.
#   4. Single-snapshot ACID GraphRAG combining HNSW vector KNN, `LATERAL
#      graph_bfs`, BM25 lexical scoring, `graph_pagerank`, and `graph_jaccard`.
#   5. Idempotent live `psql` execution of `examples/14_graph_csr_and_graphrag.sql`
#      twice back-to-back with `ON_ERROR_STOP=1`.
# =============================================================================

from __future__ import annotations

import math
import subprocess
import threading
import time
from pathlib import Path
from uuid import UUID

import psycopg
import pytest

from conftest import RockSqlServer, find_psql_binary

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EXAMPLE_14 = _REPO_ROOT / "examples" / "14_graph_csr_and_graphrag.sql"

_EXPECTED_GRAPH_TELEMETRY_COLUMNS = [
    "index_id",
    "schema_name",
    "table_name",
    "index_name",
    "state",
    "key_type",
    "directed",
    "has_weights",
    "has_labels",
    "node_count",
    "live_edge_count",
    "deleted_edge_count",
    "delta_edge_count",
    "segment_gen",
    "resident_bytes",
    "applied_ts",
    "durable_applied_ts",
    "lag_ts",
    "evict_count",
    "reload_count",
    "last_error",
]


def test_graph_ddl_catalog_telemetry_and_restart_persistence(
    server: RockSqlServer,
) -> None:
    """Verify DDL, 21-col telemetry, restart persistence, ALTER/TRUNCATE/DROP."""
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE edges_life (
                    id  INT PRIMARY KEY,
                    src BIGINT,
                    dst BIGINT,
                    w   FLOAT8,
                    lbl TEXT
                )
                """
            )
            cur.execute(
                """
                INSERT INTO edges_life VALUES
                    (1, 1, 2, 1.5, 'knows'),
                    (2, 2, 3, 2.5, 'knows'),
                    (3, 1, 3, 5.0, 'direct')
                """
            )
            cur.execute(
                """
                CREATE INDEX idx_life_g ON edges_life
                USING graph (src, dst)
                WITH (weight_col = 'w', label_col = 'lbl')
                """
            )

            # Verify `pg_am` (`oid = 603`), `pg_get_indexdef`, and all 21 columns
            # of `pg_catalog.rocksql_graph_indexes`.
            cur.execute("SELECT oid, amname FROM pg_catalog.pg_am WHERE amname = 'graph'")
            assert cur.fetchall() == [(603, "graph")]

            cur.execute(
                """
                SELECT pg_get_indexdef(oid)
                FROM pg_catalog.pg_class
                WHERE relname = 'idx_life_g'
                """
            )
            indexdef = cur.fetchone()[0]
            assert "USING graph" in indexdef
            assert "weight_col='w'" in indexdef
            assert "label_col='lbl'" in indexdef

            cur.execute(
                "SELECT * FROM pg_catalog.rocksql_graph_indexes "
                "WHERE index_name = 'idx_life_g'"
            )
            cols = [desc.name for desc in cur.description]
            assert cols == _EXPECTED_GRAPH_TELEMETRY_COLUMNS
            row = cur.fetchone()
            assert row is not None
            info = dict(zip(cols, row, strict=True))
            assert info["state"] == "READY"
            assert info["key_type"] == "bigint"
            assert info["directed"] is True
            assert info["has_weights"] is True
            assert info["has_labels"] is True
            assert info["node_count"] == 3
            assert info["live_edge_count"] == 3
            assert info["resident_bytes"] > 0

            # `CREATE INDEX ... USING graph` inside an explicit txn -> 25001.
            cur.execute("BEGIN")
            with pytest.raises(psycopg.errors.ActiveSqlTransaction):
                cur.execute(
                    "CREATE INDEX idx_bad_tx ON edges_life USING graph (src, dst)"
                )
            cur.execute("ROLLBACK")

    # Clean restart must recover the graph index seamlessly via Zero-WAL path.
    server.restart()

    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT step, node_id, cum_weight
                FROM graph_dijkstra('idx_life_g', 1, 3, NULL, 'out')
                ORDER BY step
                """
            )
            assert cur.fetchall() == [(0, 1, 0.0), (1, 2, 1.5), (2, 3, 4.0)]

            # O(1) `ALTER TABLE ADD COLUMN` + `INSERT` stays consistent.
            cur.execute("ALTER TABLE edges_life ADD COLUMN meta TEXT DEFAULT 'ok'")
            cur.execute("INSERT INTO edges_life VALUES (4, 3, 4, 1.0, 'knows', 'm')")
            cur.execute("SELECT graph_reachable('idx_life_g', 1, 4, 4, 'out')")
            assert cur.fetchone() == (True,)

            # O(1) `TRUNCATE TABLE` empties graph queries immediately.
            cur.execute("TRUNCATE TABLE edges_life")
            cur.execute("SELECT * FROM graph_wcc('idx_life_g')")
            assert cur.fetchall() == []
            cur.execute("SELECT graph_degree('idx_life_g', 1, 'out')")
            assert cur.fetchone() == (0,)

            # `DROP INDEX` causes subsequent graph queries to raise `42704`.
            cur.execute("DROP INDEX idx_life_g")
            with pytest.raises(psycopg.errors.UndefinedObject):
                cur.execute("SELECT * FROM graph_neighbors('idx_life_g', 1)")


def test_all_ten_graph_functions_polymorphic_and_prepared_wire(
    server: RockSqlServer,
) -> None:
    """Verify all 10 SQL graph functions over Extended Query across INT64/UUID/TEXT."""
    u1 = UUID("11111111-1111-1111-1111-111111111111")
    u2 = UUID("22222222-2222-2222-2222-222222222222")
    u3 = UUID("33333333-3333-3333-3333-333333333333")
    u4 = UUID("44444444-4444-4444-4444-444444444444")

    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            # --- INT64 graph ---
            cur.execute(
                """
                CREATE TABLE g_i64 (
                    id INT PRIMARY KEY, src BIGINT, dst BIGINT, w FLOAT8, lbl TEXT
                )
                """
            )
            cur.execute(
                """
                INSERT INTO g_i64 VALUES
                    (1, 1, 2, 1.0, 'k'),
                    (2, 1, 3, 4.0, 'k'),
                    (3, 2, 3, 1.5, 'k'),
                    (4, 2, 4, 2.0, 'k'),
                    (5, 3, 1, 1.0, 'k'),
                    (6, 10, 20, 1.0, 'k')
                """
            )
            cur.execute(
                "CREATE INDEX idx_w_i64 ON g_i64 USING graph (src, dst) "
                "WITH (weight_col = 'w', label_col = 'lbl')"
            )

            # Extended Query prepared execution for all 10 functions.
            cur.execute(
                "SELECT node_id, label, weight FROM graph_neighbors('idx_w_i64', %t, 'out') "
                "ORDER BY node_id",
                (1,),
                prepare=True,
            )
            assert cur.fetchall() == [(2, "k", 1.0), (3, "k", 4.0)]

            cur.execute(
                "SELECT node_id, hop, path, path_weight "
                "FROM graph_bfs('idx_w_i64', %t, %t, 'out') ORDER BY hop, node_id",
                (1, 2),
                prepare=True,
            )
            bfs_rows = cur.fetchall()
            assert [(r[0], r[1]) for r in bfs_rows] == [
                (1, 0),
                (2, 1),
                (3, 1),
                (4, 2),
            ]
            assert bfs_rows[3][2] == [1, 2, 4]
            assert math.isclose(bfs_rows[3][3], 3.0)

            cur.execute(
                "SELECT step, node_id FROM graph_shortest_path('idx_w_i64', %t, %t, 4) "
                "ORDER BY step",
                (1, 4),
                prepare=True,
            )
            assert cur.fetchall() == [(0, 1), (1, 2), (2, 4)]

            cur.execute(
                "SELECT step, node_id, cum_weight "
                "FROM graph_dijkstra('idx_w_i64', %t, %t, NULL, 'out') ORDER BY step",
                (1, 3),
                prepare=True,
            )
            assert cur.fetchall() == [(0, 1, 0.0), (1, 2, 1.0), (2, 3, 2.5)]

            cur.execute(
                "SELECT graph_degree('idx_w_i64', %t, 'out'), "
                "       graph_reachable('idx_w_i64', %t, %t, 4), "
                "       graph_jaccard('idx_w_i64', %t, %t, 'out')",
                (1, 1, 4, 1, 2),
                prepare=True,
            )
            deg, reach, jacc = cur.fetchone()
            assert deg == 2
            assert reach is True
            assert math.isclose(jacc, 1.0 / 3.0, rel_tol=1e-9)

            cur.execute(
                "SELECT node_id FROM graph_common_neighbors('idx_w_i64', %t, %t, 'out')",
                (1, 2),
                prepare=True,
            )
            assert cur.fetchall() == [(3,)]

            cur.execute(
                "SELECT node_id, score FROM graph_pagerank('idx_w_i64', %t, %t, %t, %t)",
                (0.85, 30, 1e-6, False),
                prepare=True,
            )
            pr_rows = cur.fetchall()
            assert len(pr_rows) == 6
            assert math.isclose(sum(r[1] for r in pr_rows), 1.0, abs_tol=1e-4)

            cur.execute(
                "SELECT node_id, component_id FROM graph_wcc('idx_w_i64') ORDER BY node_id"
            )
            assert cur.fetchall() == [
                (1, 1),
                (2, 1),
                (3, 1),
                (4, 1),
                (10, 10),
                (20, 10),
            ]

            # --- UUID graph ---
            cur.execute(
                "CREATE TABLE g_uuid (id INT PRIMARY KEY, s UUID, d UUID)"
            )
            cur.execute(
                "INSERT INTO g_uuid VALUES (1, %t, %t), (2, %t, %t), (3, %t, %t)",
                (u1, u2, u2, u3, u1, u4),
            )
            cur.execute("CREATE INDEX idx_w_uuid ON g_uuid USING graph (s, d)")

            cur.execute(
                "SELECT node_id, path FROM graph_bfs('idx_w_uuid', %t, 2, 'out') "
                "WHERE hop = 2",
                (u1,),
                prepare=True,
            )
            row_u = cur.fetchone()
            assert row_u == (u3, [u1, u2, u3])

            cur.execute(
                "SELECT DISTINCT component_id FROM graph_wcc('idx_w_uuid')"
            )
            assert cur.fetchall() == [(u1,)]

            # --- TEXT graph ---
            cur.execute(
                "CREATE TABLE g_txt (id INT PRIMARY KEY, s TEXT, d TEXT)"
            )
            cur.execute(
                "INSERT INTO g_txt VALUES "
                "(1, 'service_edge_gw', 'service_auth_core'), "
                "(2, 'service_auth_core', 'service_ledger_db')"
            )
            cur.execute("CREATE INDEX idx_w_txt ON g_txt USING graph (s, d)")
            cur.execute(
                "SELECT node_id, path FROM graph_bfs('idx_w_txt', %t, 2, 'out') "
                "WHERE hop = 2",
                ("service_edge_gw",),
                prepare=True,
            )
            assert cur.fetchone() == (
                "service_ledger_db",
                ["service_edge_gw", "service_auth_core", "service_ledger_db"],
            )

            # Error SQLSTATE contracts over PG v3 wire.
            with pytest.raises(psycopg.errors.InvalidParameterValue):
                cur.execute("SELECT * FROM graph_neighbors(NULL, 1)")
            with pytest.raises(psycopg.errors.InvalidParameterValue):
                cur.execute("SELECT * FROM graph_pagerank('idx_w_i64', 1.5)")
            with pytest.raises(psycopg.errors.FeatureNotSupported):
                cur.execute("SELECT graph_degree(lbl, 1) FROM g_i64")


def test_graph_mvcc_ryow_ssi_and_autocommit_mdl(
    server: RockSqlServer,
) -> None:
    """Verify dual-connection RYOW/SAVEPOINT, SERIALIZABLE SSI, and autocommit MDL."""
    with server.connect(autocommit=True) as setup:
        with setup.cursor() as cur:
            cur.execute(
                "CREATE TABLE g_acid (id INT PRIMARY KEY, src BIGINT, dst BIGINT)"
            )
            cur.execute("INSERT INTO g_acid VALUES (1, 1, 2), (2, 2, 3)")
            cur.execute("CREATE INDEX idx_acid ON g_acid USING graph (src, dst)")

    # 1. RYOW + SAVEPOINT isolation across two live TCP connections.
    with (
        server.connect(autocommit=False) as c1,
        server.connect(autocommit=True) as c2,
    ):
        with c1.cursor() as cur1, c2.cursor() as cur2:
            cur1.execute("INSERT INTO g_acid VALUES (3, 3, 4)")
            cur1.execute("SELECT graph_reachable('idx_acid', 1, 4, 4)")
            assert cur1.fetchone() == (True,)

            # Peer connection stays isolated from c1's uncommitted edge.
            cur2.execute("SELECT graph_reachable('idx_acid', 1, 4, 4)")
            assert cur2.fetchone() == (False,)

            cur1.execute("SAVEPOINT sp_a")
            cur1.execute("INSERT INTO g_acid VALUES (4, 4, 5)")
            cur1.execute("SELECT graph_reachable('idx_acid', 1, 5, 5)")
            assert cur1.fetchone() == (True,)
            cur1.execute("ROLLBACK TO SAVEPOINT sp_a")
            cur1.execute("SELECT graph_reachable('idx_acid', 1, 5, 5)")
            assert cur1.fetchone() == (False,)
            cur1.execute("SELECT graph_reachable('idx_acid', 1, 4, 4)")
            assert cur1.fetchone() == (True,)
            c1.rollback()

    # 2. SERIALIZABLE SSI write-skew detection (`40001`).
    with (
        server.connect(autocommit=False) as t1,
        server.connect(autocommit=False) as t2,
    ):
        with t1.cursor() as cur1, t2.cursor() as cur2:
            cur1.execute("SET TRANSACTION ISOLATION LEVEL SERIALIZABLE")
            cur2.execute("SET TRANSACTION ISOLATION LEVEL SERIALIZABLE")

            cur1.execute("SELECT graph_reachable('idx_acid', 1, 10, 4)")
            assert cur1.fetchone() == (False,)
            cur2.execute("SELECT graph_degree('idx_acid', 2, 'out')")
            assert cur2.fetchone() == (1,)

            cur1.execute("INSERT INTO g_acid VALUES (10, 3, 10)")
            cur2.execute("INSERT INTO g_acid VALUES (11, 2, 11)")

            outcomes: list[str] = []
            for conn in (t1, t2):
                try:
                    conn.commit()
                    outcomes.append("ok")
                except psycopg.errors.SerializationFailure:
                    conn.rollback()
                    outcomes.append("40001")
            assert sorted(outcomes) == ["40001", "ok"]

    # 3. Standalone autocommit `graph_neighbors` blocks behind uncommitted
    #    `DROP INDEX` (`ACCESS_EXCLUSIVE` MDL) until rollback, verified
    #    deterministically via `pg_catalog.pg_locks` (`granted = false`).
    with server.connect(autocommit=False) as holder:
        with holder.cursor() as hcur:
            hcur.execute("DROP INDEX idx_acid")

            pid_ready = threading.Event()
            finished = threading.Event()
            reader_pid_box: list[int] = []
            reader_rows: list[tuple[int]] = []

            def _run_autocommit_reader() -> None:
                with server.connect(autocommit=True) as reader:
                    with reader.cursor() as rcur:
                        rcur.execute("SELECT pg_backend_pid()")
                        reader_pid_box.append(int(rcur.fetchone()[0]))
                        pid_ready.set()
                        rcur.execute(
                            "SELECT node_id FROM graph_neighbors('idx_acid', 1, 'out')"
                        )
                        reader_rows.extend(rcur.fetchall())
                finished.set()

            th = threading.Thread(target=_run_autocommit_reader, daemon=True)
            th.start()
            try:
                assert pid_ready.wait(timeout=5.0)
                reader_pid = reader_pid_box[0]

                # Poll `pg_catalog.pg_locks` deterministically until the
                # autocommit reader is visibly waiting for `AccessShareLock`.
                waiting = False
                deadline = time.monotonic() + 5.0
                with server.connect(autocommit=True) as obs:
                    with obs.cursor() as ocur:
                        while time.monotonic() < deadline:
                            ocur.execute(
                                "SELECT COUNT(*) FROM pg_catalog.pg_locks "
                                "WHERE pid = %t AND granted = false "
                                "  AND mode = 'AccessShareLock'",
                                (reader_pid,),
                            )
                            if ocur.fetchone()[0] >= 1:
                                waiting = True
                                break
                            time.sleep(0.02)

                assert waiting, (
                    "Expected autocommit graph_neighbors to wait on AccessShareLock in pg_locks"
                )
                assert not finished.is_set()
            finally:
                holder.rollback()
                th.join(timeout=5.0)

            assert finished.is_set()
            assert reader_rows == [(2,)]


def test_graphrag_hnsw_lateral_bfs_bm25_and_analytics(
    server: RockSqlServer,
) -> None:
    """Verify single-snapshot ACID GraphRAG over live wire combining HNSW + BFS + BM25 + PageRank."""
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE rag_nodes (
                    id BIGINT PRIMARY KEY,
                    title TEXT,
                    body TEXT,
                    emb VECTOR(4)
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE rag_edges (
                    id INT PRIMARY KEY,
                    src_id BIGINT,
                    dst_id BIGINT,
                    w FLOAT8,
                    rel TEXT
                )
                """
            )
            cur.execute(
                """
                INSERT INTO rag_nodes VALUES
                    (1, 'Seed A',  'vector seed alpha',              '[1.0, 0.0, 0.0, 0.0]'),
                    (2, 'Seed B',  'vector seed beta',               '[0.95, 0.1, 0.0, 0.0]'),
                    (3, 'Hop1',    'graph rag csr engine',           '[0.0, 1.0, 0.0, 0.0]'),
                    (4, 'Hop2',    'graph rag graph rag ranking',    '[0.0, 0.0, 1.0, 0.0]'),
                    (5, 'Orphan',  'graph rag isolated archive',     '[0.0, 0.0, 0.0, 1.0]')
                """
            )
            cur.execute(
                """
                INSERT INTO rag_edges VALUES
                    (1, 1, 3, 1.0, 'cites'),
                    (2, 2, 3, 1.0, 'cites'),
                    (3, 3, 4, 1.5, 'cites')
                """
            )
            cur.execute(
                "CREATE INDEX idx_rag_hnsw ON rag_nodes "
                "USING hnsw (emb vector_cosine_ops) WITH (m = 12, ef_construction = 48)"
            )
            cur.execute(
                "CREATE INDEX idx_rag_bm25 ON rag_nodes USING bm25 (title, body)"
            )
            cur.execute(
                "CREATE INDEX idx_rag_g ON rag_edges USING graph (src_id, dst_id) "
                "WITH (weight_col = 'w', label_col = 'rel')"
            )

            cur.execute(
                """
                WITH seeds AS (
                    SELECT id FROM rag_nodes
                    ORDER BY emb <=> '[1,0,0,0]'::vector LIMIT 2
                ),
                pr AS (
                    SELECT node_id, score
                    FROM graph_pagerank('idx_rag_g', 0.85, 25, 1e-6, true)
                )
                SELECT s.id, g.node_id, g.hop,
                       bm25_score(n.title, n.body, 'graph rag') AS lex,
                       pr.score AS authority,
                       graph_jaccard('idx_rag_g', 1, 2, 'out') AS seed_sim
                FROM seeds s,
                     LATERAL graph_bfs('idx_rag_g', s.id, 2, 'out') AS g
                JOIN rag_nodes n ON n.id = g.node_id
                JOIN pr ON pr.node_id = g.node_id
                WHERE g.hop > 0
                ORDER BY g.hop ASC, lex DESC, s.id ASC, g.node_id ASC
                """
            )
            rows = cur.fetchall()
            # Both seeds (1 and 2) reach node 3 at hop 1 and node 4 at hop 2;
            # node 5 is unreachable. Seeds 1 & 2 share identical out-neighbor {3}
            # -> Jaccard == 1.0.
            assert [(r[0], r[1], r[2]) for r in rows] == [
                (1, 3, 1),
                (2, 3, 1),
                (1, 4, 2),
                (2, 4, 2),
            ]
            assert all(r[3] > 0.0 and r[4] > 0.0 for r in rows)
            assert all(math.isclose(r[5], 1.0) for r in rows)


def test_example_14_graph_csr_and_graphrag_sql(server: RockSqlServer) -> None:
    """Execute `examples/14_graph_csr_and_graphrag.sql` twice via `psql` to verify correctness and idempotency."""
    assert _EXAMPLE_14.is_file(), f"Missing example file: {_EXAMPLE_14}"
    psql = find_psql_binary()
    cmd = [
        str(psql),
        "-h",
        "127.0.0.1",
        "-p",
        str(server.port),
        "-U",
        "postgres",
        "-v",
        "ON_ERROR_STOP=1",
        "-f",
        str(_EXAMPLE_14),
    ]
    for run_idx in range(2):
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30.0,
            check=False,
        )
        assert proc.returncode == 0, (
            f"Example 14 run #{run_idx + 1} failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        assert "idx_ent_graph" in proc.stdout
        assert "visited_nodes=" in proc.stdout
