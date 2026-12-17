# =============================================================================
# tests/e2e/test_htap_isolation.py — Live Wire E2E Test
# =============================================================================
#
# Verifies HTAP Isolation Bleed-Stop over live PostgreSQL v3 wire:
#   - Explicit `--block-cache-bytes`, `--rocksdb-write-buffer-bytes`,
#     `--rocksdb-background-jobs`, and `--olap-max-cores` flags.
#   - Concurrent `psycopg` OLAP storm (`HashJoin`/`HashAgg`/`Sort`),
#     `CREATE INDEX`, `ANALYZE`, and live OLTP point reads/updates + sequence
#     keyless inserts running simultaneously without stalls or errors.
# =============================================================================

from __future__ import annotations

import threading
from collections.abc import Callable

import psycopg
import pytest

from conftest import RockSqlServer


def test_htap_isolation_live_wire(
    server_factory: Callable[..., RockSqlServer],
) -> None:
    server = server_factory(
        extra_args=[
            "--block-cache-bytes=4194304",
            "--rocksdb-write-buffer-bytes=8388608",
            "--rocksdb-background-jobs=2",
            "--olap-max-cores=2",
            "--worker-threads=4",
            "--gc-interval-ms=200",
        ]
    )

    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "CREATE TABLE e2e_oltp (id INT PRIMARY KEY, bal INT, tag TEXT)"
            )
            cur.execute(
                "CREATE TABLE e2e_oltp_child ("
                "  cid INT PRIMARY KEY, pid INT REFERENCES e2e_oltp(id)"
                ")"
            )
            cur.execute(
                "INSERT INTO e2e_oltp "
                "SELECT g, 100, 'u_' || g::TEXT "
                "FROM generate_series(1, 200) AS g"
            )
            cur.execute(
                "INSERT INTO e2e_oltp_child "
                "SELECT g, g FROM generate_series(1, 200) AS g"
            )
            cur.execute(
                "CREATE TABLE e2e_dim (dk INT PRIMARY KEY, grp INT, pad TEXT)"
            )
            cur.execute(
                "INSERT INTO e2e_dim "
                "SELECT g, g % 10, repeat('D', 64) || g::TEXT "
                "FROM generate_series(1, 200) AS g"
            )
            cur.execute(
                "CREATE TABLE e2e_fact ("
                "  id INT PRIMARY KEY, dk INT, amt INT, pad TEXT"
                ")"
            )
            cur.execute(
                "INSERT INTO e2e_fact "
                "SELECT g, ((g - 1) % 200) + 1, (g % 50) + 1, "
                "       repeat('F', 180) || g::TEXT "
                "FROM generate_series(1, 4500) AS g"
            )
            cur.execute("CREATE TABLE e2e_log (w INT, seq_v BIGINT)")
            cur.execute("CREATE SEQUENCE e2e_seq START 1")
            cur.execute("ANALYZE e2e_oltp")
            cur.execute("ANALYZE e2e_dim")
            cur.execute("ANALYZE e2e_fact")

            cur.execute(
                "SELECT COUNT(*), SUM(f.amt) "
                "FROM e2e_fact f JOIN e2e_dim d ON f.dk = d.dk"
            )
            expected_cnt, expected_sum = cur.fetchone()
            assert expected_cnt == 4500
            assert expected_sum > 0

    errors: list[str] = []
    err_lock = threading.Lock()

    def record_err(msg: str) -> None:
        with err_lock:
            errors.append(msg)

    def olap_worker(worker_idx: int) -> None:
        try:
            with server.connect(autocommit=True) as c:
                with c.cursor() as cur:
                    for i in range(4):
                        if i % 2 == 0:
                            cur.execute(
                                "SELECT COUNT(*), SUM(f.amt) "
                                "FROM e2e_fact f JOIN e2e_dim d ON f.dk = d.dk"
                            )
                        else:
                            cur.execute(
                                "WITH g AS ("
                                "  SELECT d.grp, COUNT(*) AS c, SUM(f.amt) AS s "
                                "  FROM e2e_fact f JOIN e2e_dim d ON f.dk = d.dk "
                                "  GROUP BY d.grp"
                                ") SELECT SUM(c), SUM(s) FROM g"
                            )
                        cnt, total = cur.fetchone()
                        if cnt != expected_cnt or total != expected_sum:
                            record_err(
                                f"OLAP worker {worker_idx} mismatch: {(cnt, total)}"
                            )
                            return
        except Exception as exc:  # noqa: BLE001
            record_err(f"OLAP worker {worker_idx} raised: {exc}")

    def ddl_worker() -> None:
        try:
            with server.connect(autocommit=True) as c:
                with c.cursor() as cur:
                    cur.execute("CREATE INDEX idx_e2e_fact_dk ON e2e_fact (dk)")
                    cur.execute("ANALYZE e2e_fact")
        except Exception as exc:  # noqa: BLE001
            record_err(f"DDL worker raised: {exc}")

    def oltp_worker(worker_idx: int) -> None:
        try:
            with server.connect(autocommit=True) as c:
                with c.cursor() as cur:
                    for i in range(25):
                        acct_id = 1 + worker_idx * 60 + (i % 50)
                        cur.execute(
                            "SELECT bal FROM e2e_oltp WHERE id = %t",
                            (acct_id,),
                        )
                        row = cur.fetchone()
                        if row is None:
                            record_err(f"OLTP SELECT missing id={acct_id}")
                            return
                        cur.execute(
                            "UPDATE e2e_oltp SET bal = bal + 1 WHERE id = %t",
                            (acct_id,),
                        )
                        cur.execute(
                            "INSERT INTO e2e_log VALUES (%t, nextval('e2e_seq'))",
                            (worker_idx,),
                        )
        except Exception as exc:  # noqa: BLE001
            record_err(f"OLTP worker {worker_idx} raised: {exc}")

    threads = [
        threading.Thread(target=olap_worker, args=(i,)) for i in range(3)
    ]
    threads.append(threading.Thread(target=ddl_worker))
    threads.extend(
        threading.Thread(target=oltp_worker, args=(i,)) for i in range(2)
    )

    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60.0)
        assert not t.is_alive(), "Worker thread hung during mixed HTAP storm"

    assert not errors, f"HTAP live wire errors: {errors}"

    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*), COUNT(DISTINCT seq_v) FROM e2e_log")
            cnt, distinct_cnt = cur.fetchone()
            assert cnt == 50
            assert distinct_cnt == 50

            cur.execute("SELECT SUM(bal) FROM e2e_oltp")
            total_bal = cur.fetchone()[0]
            assert total_bal == 200 * 100 + 50


def test_bare_cli_safe_defaults_and_telemetry_views_wire(
    server: RockSqlServer,
) -> None:
    """Verify bare `rocksql-server` safe defaults, GUCs, and SQL telemetry views."""
    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            def show_val(name: str) -> str:
                cur.execute(f"SHOW {name}")
                row = cur.fetchone()
                assert row is not None
                return row[0]

            assert show_val("total_memory_budget") != "0B"
            assert show_val("max_query_memory") != "0B"
            assert show_val("block_cache_bytes") != "0B"
            assert show_val("rocksdb_write_buffer_bytes") != "0B"
            assert show_val("idle_in_transaction_session_timeout") == "5min"
            assert show_val("rocksdb_rate_limit_bytes_per_sec") == "104857600"
            assert show_val("temp_file_limit") == "4GB"
            assert show_val("spill_io_limit_bytes_per_sec") == "0"
            assert show_val("rocksdb_max_background_jobs") == "0"
            assert show_val("gc_interval_ms") == "0"
            assert show_val("auto_analyze_interval_ms") == "5000"

            for ro_guc in (
                "block_cache_bytes",
                "rocksdb_write_buffer_bytes",
                "rocksdb_max_background_jobs",
                "rocksdb_rate_limit_bytes_per_sec",
                "temp_file_limit",
                "spill_io_limit_bytes_per_sec",
                "gc_interval_ms",
                "auto_analyze_interval_ms",
            ):
                with pytest.raises(psycopg.errors.CantChangeRuntimeParam):
                    cur.execute(f"SET {ro_guc} = '1'")

            cur.execute("CREATE TABLE e2e_tel (id INT PRIMARY KEY, v TEXT)")
            cur.execute("INSERT INTO e2e_tel VALUES (1, 'ok')")
            cur.execute("SELECT v FROM e2e_tel WHERE id = 1")
            assert cur.fetchone() == ("ok",)

            cur.execute(
                "SELECT pool_name, used_bytes, peak_bytes, limit_bytes, "
                "active_spillable_groups, elastic_block_cache_bytes "
                "FROM pg_catalog.rocksql_memory_pools"
            )
            pool_rows = cur.fetchall()
            assert [r[0] for r in pool_rows] == [
                "root",
                "oltp_shielded",
                "olap_spillable",
                "non_spillable",
                "txn_write",
                "columnar_cache",
                "vector_index",
                "text_index",
                "graph_index",
                "spatial_index",
            ]
            assert pool_rows[0][3] > 0
            assert pool_rows[0][5] > 0

            cur.execute("SELECT * FROM pg_catalog.rocksql_storage_stats")
            stg_rows = cur.fetchall()
            assert len(stg_rows) == 1
            assert len(stg_rows[0]) == 17
            (
                cache_cap,
                cache_min,
                cache_max,
                _cache_usage,
                _cache_hits,
                _cache_misses,
                wbm_cap,
                _wbm_usage,
                _l0_cnt,
                _pending_comp,
                is_write_stopped,
                _delayed_rate,
                _sst_bytes,
                current_ts,
                _oldest_read_ts,
                _ts_low,
                _pending_drops,
            ) = stg_rows[0]
            assert cache_min > 0
            assert cache_max > cache_min
            assert cache_cap == cache_max
            assert wbm_cap > 0
            assert is_write_stopped is False
            assert current_ts > 0

            cur.execute("SELECT * FROM pg_catalog.rocksql_spill_stats")
            spl_rows = cur.fetchall()
            assert len(spl_rows) == 1
            assert len(spl_rows[0]) == 13
            assert spl_rows[0][5] == 4 * 1024 * 1024 * 1024  # 4 GiB max_disk_bytes


def test_manual_sub_knob_and_new_flags_suppress_auto_budget_wire(
    server_factory: Callable[..., RockSqlServer],
) -> None:
    """Manual sub-knobs suppress auto `RAM/2` budget and disable elastic sizing."""
    server = server_factory(
        extra_args=[
            "--max-query-memory=64MiB",
            "--block-cache-bytes=32MiB",
            "--spill-compression=zstd",
            "--spill-io-limit-bytes-per-sec=50MiB",
            "--temp-file-limit=512MiB",
            "--rocksdb-rate-limit-bytes-per-sec=0",
            "--enable-runtime-filter=false",
        ]
    )

    with server.connect(autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("SHOW total_memory_budget")
            assert cur.fetchone() == ("0B",)
            cur.execute("SHOW max_query_memory")
            assert cur.fetchone() == ("64MB",)
            cur.execute("SHOW block_cache_bytes")
            assert cur.fetchone() == ("32MB",)
            cur.execute("SHOW spill_compression")
            assert cur.fetchone() == ("zstd",)
            cur.execute("SHOW enable_runtime_filter")
            assert cur.fetchone() == ("off",)
            cur.execute("SHOW rocksdb_rate_limit_bytes_per_sec")
            assert cur.fetchone() == ("0",)
            cur.execute("SHOW temp_file_limit")
            assert cur.fetchone() == ("512MB",)
            cur.execute("SHOW spill_io_limit_bytes_per_sec")
            assert cur.fetchone() == (str(50 * 1024 * 1024),)

            cur.execute(
                "SELECT block_cache_capacity_bytes, block_cache_min_bytes, "
                "block_cache_max_bytes FROM pg_catalog.rocksql_storage_stats"
            )
            assert cur.fetchone() == (
                32 * 1024 * 1024,
                32 * 1024 * 1024,
                32 * 1024 * 1024,
            )

            cur.execute(
                "SELECT max_disk_bytes, write_rate_limit_bps "
                "FROM pg_catalog.rocksql_spill_stats"
            )
            assert cur.fetchone() == (512 * 1024 * 1024, 50 * 1024 * 1024)
