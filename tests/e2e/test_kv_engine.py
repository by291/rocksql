# =============================================================================
# tests/e2e/test_kv_engine.py — Low-Latency KV Engine (TCP + UDS) E2E
# =============================================================================
#
# End-to-end Tier-3 verification of RockSQL's dedicated `cf_kv` engine over
# BOTH TCP and Unix Domain Socket (`--unix-socket-dir`) PostgreSQL v3 wire
# transports (`psycopg3` + `psql`):
#   1. `rocksql_kv_put` / `get` / `del` / `incr` / `scan` / `compact` for
#      both `TEXT` and `BYTEA` payloads (including embedded NUL bytes).
#   2. TTL expiration and compaction reclamation.
#   3. `KvDirectPlan` hit counter verification over BOTH TCP and UDS via
#      prepared `psycopg3` Extended Query and `psql` Simple Query.
#   4. `rocksql.kv_sync_wal` `USERSET` session-scoped GUC.
#   5. `pg_catalog.rocksql_kv_stats` (all 16 columns) + `server.restart()`
#      durability verification.
# =============================================================================

from __future__ import annotations

import shutil
import stat
import tempfile
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from conftest import RockSqlServer

_EXPECTED_KV_STATS_COLUMNS = [
    "gets",
    "get_hits",
    "get_misses",
    "puts",
    "deletes",
    "prefix_deletes",
    "incrs",
    "cas_successes",
    "cas_failures",
    "scans",
    "ttl_expired_reads",
    "ttl_compacted_keys",
    "direct_plan_hits",
    "estimated_keys",
    "sst_bytes",
    "memtable_bytes",
]


@pytest.fixture
def uds_dir() -> Iterator[Path]:
    """Create a short `/tmp` directory safe for macOS 104-byte `sun_path`."""
    path = Path(tempfile.mkdtemp(prefix="rsq_uds_", dir="/tmp"))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _fetch_kv_stats(server: RockSqlServer) -> dict[str, int]:
    """Query `pg_catalog.rocksql_kv_stats` and assert all 16 column names."""
    with server.connect(autocommit=True) as conn, conn.cursor() as cur:
        cur.execute("SELECT * FROM pg_catalog.rocksql_kv_stats")
        assert cur.description is not None
        cols = [desc.name for desc in cur.description]
        assert len(cols) == 16
        assert cols == _EXPECTED_KV_STATS_COLUMNS
        rows = cur.fetchall()
        assert len(rows) == 1
        return {k: int(v) for k, v in zip(cols, rows[0], strict=True)}


def test_kv_crud_ttl_direct_plan_tcp_uds_guc_and_restart(
    server_factory: Callable[..., RockSqlServer],
    uds_dir: Path,
) -> None:
    """Verify KV TEXT/BYTEA ops, TTL, KvDirectPlan (TCP+UDS), GUC, and restart."""
    srv = server_factory(unix_socket_dir=uds_dir)
    expected_sock = uds_dir / f".s.PGSQL.{srv.port}"
    assert srv.unix_socket_dir == str(uds_dir)
    assert srv.unix_socket_path == str(expected_sock)
    assert expected_sock.exists()
    assert stat.S_ISSOCK(expected_sock.lstat().st_mode)

    raw_payload = b"\x00\x01\x02\xfe\xff"

    # 1. TEXT & BYTEA KV CRUD, atomic counters, CAS, prefix scan, and compact over TCP.
    with srv.connect(autocommit=True) as conn, conn.cursor() as cur:
        assert cur.execute(
            "SELECT rocksql_kv_put('sess', 'u:1', 'alpha')"
        ).fetchone() == (True,)
        assert cur.execute(
            "SELECT rocksql_kv_put('sess', 'u:2', 'beta', 60000)"
        ).fetchone() == (True,)
        assert cur.execute("SELECT rocksql_kv_get('sess', 'u:1')").fetchone() == (
            "alpha",
        )
        assert cur.execute("SELECT rocksql_kv_exists('sess', 'u:1')").fetchone() == (
            True,
        )
        assert cur.execute(
            "SELECT rocksql_kv_put('sess', 'u:1', 'dup', NULL, 'NX')"
        ).fetchone() == (False,)

        # Atomic counter (`rocksql_kv_incr`).
        assert cur.execute("SELECT rocksql_kv_incr('cnt', 'hits', 1)").fetchone() == (
            1,
        )
        assert cur.execute("SELECT rocksql_kv_incr('cnt', 'hits', 9)").fetchone() == (
            10,
        )
        assert cur.execute("SELECT rocksql_kv_incr('cnt', 'hits', -3)").fetchone() == (
            7,
        )

        # CAS success + failure.
        assert cur.execute(
            "SELECT rocksql_kv_cas('lock', 'l1', NULL, 'w1')"
        ).fetchone() == (True,)
        assert cur.execute(
            "SELECT rocksql_kv_cas('lock', 'l1', NULL, 'w2')"
        ).fetchone() == (False,)

        # Binary-safe BYTEA round-trip including embedded NUL bytes.
        assert cur.execute(
            "SELECT rocksql_kv_put_bytes(%s, %s, %s)",
            ("bin", "b:1", raw_payload),
            prepare=True,
        ).fetchone() == (True,)
        bin_row = cur.execute(
            "SELECT rocksql_kv_get_bytes(%s, %s)",
            ("bin", "b:1"),
            prepare=True,
        ).fetchone()
        assert bin_row is not None
        assert bytes(bin_row[0]) == raw_payload

        # Delete & missing get.
        assert cur.execute("SELECT rocksql_kv_put('tmp', 'k1', 'gone')").fetchone() == (
            True,
        )
        assert cur.execute("SELECT rocksql_kv_del('tmp', 'k1')").fetchone() == (True,)
        assert cur.execute("SELECT rocksql_kv_get('tmp', 'k1')").fetchone() == (None,)

        # Prefix scan + keyset pagination + prefix delete.
        cur.execute("SELECT rocksql_kv_put('scan', 'p:a', '1')")
        cur.execute("SELECT rocksql_kv_put('scan', 'p:b', '2')")
        cur.execute("SELECT rocksql_kv_put('scan', 'p:c', '3')")
        cur.execute("SELECT rocksql_kv_put('scan', 'q:z', '9')")
        assert cur.execute(
            "SELECT key, value FROM rocksql_kv_scan('scan', 'p:', 2)"
        ).fetchall() == [("p:a", "1"), ("p:b", "2")]
        assert cur.execute(
            "SELECT key, value FROM rocksql_kv_scan('scan', 'p:', 2, 'p:b')"
        ).fetchall() == [("p:c", "3")]
        assert cur.execute("SELECT rocksql_kv_del_prefix('scan', 'p:')").fetchone() == (
            True,
        )
        assert cur.execute(
            "SELECT key, value FROM rocksql_kv_scan('scan')"
        ).fetchall() == [("q:z", "9")]

        # TTL expiration + compaction.
        assert cur.execute(
            "SELECT rocksql_kv_put('ttl', 'ephem', 'short', 150)"
        ).fetchone() == (True,)
        assert cur.execute("SELECT rocksql_kv_get('ttl', 'ephem')").fetchone() == (
            "short",
        )
        ttl_row = cur.execute("SELECT rocksql_kv_ttl('ttl', 'ephem')").fetchone()
        assert ttl_row is not None and ttl_row[0] > 0

        time.sleep(0.35)
        assert cur.execute("SELECT rocksql_kv_get('ttl', 'ephem')").fetchone() == (
            None,
        )
        assert cur.execute("SELECT rocksql_kv_compact()").fetchone() == (True,)

        # `rocksql.kv_sync_wal` USERSET session-scoped GUC.
        assert cur.execute("SHOW rocksql.kv_sync_wal").fetchone() == ("off",)
        cur.execute("SET rocksql.kv_sync_wal = on")
        assert cur.execute("SHOW rocksql.kv_sync_wal").fetchone() == ("on",)
        assert cur.execute(
            "SELECT rocksql_kv_put('cfg', 'durable', 'yes')"
        ).fetchone() == (True,)
        with srv.connect(autocommit=True) as conn2:
            assert conn2.execute("SHOW rocksql.kv_sync_wal").fetchone() == ("off",)
        cur.execute("SET rocksql.kv_sync_wal = default")
        assert cur.execute("SHOW rocksql.kv_sync_wal").fetchone() == ("off",)

    # 2. Verify KvDirectPlan hit counter increases over TCP (`psycopg3` + `psql`).
    stats_before_tcp = _fetch_kv_stats(srv)
    with srv.connect(autocommit=True) as conn, conn.cursor() as cur:
        assert cur.execute(
            "SELECT rocksql_kv_put(%s, %s, %s)",
            ("direct", "tcp_k", "tcp_v"),
            prepare=True,
        ).fetchone() == (True,)
        assert cur.execute(
            "SELECT rocksql_kv_get(%s, %s)",
            ("direct", "tcp_k"),
            prepare=True,
        ).fetchone() == ("tcp_v",)

    rc_tcp, out_tcp = srv.run_psql(
        "SELECT rocksql_kv_get('direct', 'tcp_k');",
        single_packet=True,
    )
    assert rc_tcp == 0, out_tcp
    assert out_tcp.strip() == "tcp_v"

    stats_after_tcp = _fetch_kv_stats(srv)
    assert (
        stats_after_tcp["direct_plan_hits"] >= stats_before_tcp["direct_plan_hits"] + 3
    )

    # 3. Verify KvDirectPlan hit counter increases over UDS (`psycopg3` + `psql`).
    with srv.connect_uds(autocommit=True) as uds_conn, uds_conn.cursor() as cur:
        assert cur.execute(
            "SELECT rocksql_kv_put(%s, %s, %s)",
            ("direct", "uds_k", "uds_v"),
            prepare=True,
        ).fetchone() == (True,)
        assert cur.execute(
            "SELECT rocksql_kv_get(%s, %s)",
            ("direct", "uds_k"),
            prepare=True,
        ).fetchone() == ("uds_v",)
        assert cur.execute(
            "SELECT rocksql_kv_incr(%s, %s)",
            ("cnt", "uds_hits"),
            prepare=True,
        ).fetchone() == (1,)

    rc_uds, out_uds = srv.run_psql_uds(
        "SELECT rocksql_kv_get('direct', 'uds_k');",
        single_packet=True,
    )
    assert rc_uds == 0, out_uds
    assert out_uds.strip() == "uds_v"

    # 4. Assert 16-column `pg_catalog.rocksql_kv_stats` telemetry counters.
    stats_after_uds = _fetch_kv_stats(srv)
    assert (
        stats_after_uds["direct_plan_hits"] >= stats_after_tcp["direct_plan_hits"] + 4
    )
    assert stats_after_uds["gets"] > 0
    assert stats_after_uds["get_hits"] > 0
    assert stats_after_uds["get_misses"] >= 2
    assert stats_after_uds["puts"] > 0
    assert stats_after_uds["deletes"] >= 1
    assert stats_after_uds["prefix_deletes"] >= 1
    assert stats_after_uds["incrs"] >= 4
    assert stats_after_uds["cas_successes"] >= 1
    assert stats_after_uds["cas_failures"] >= 1
    assert stats_after_uds["scans"] >= 3
    assert stats_after_uds["ttl_expired_reads"] >= 1
    assert stats_after_uds["sst_bytes"] > 0

    # 5. Restart durability over both TCP and UDS.
    srv.restart()
    assert srv.unix_socket_dir == str(uds_dir)
    assert (uds_dir / f".s.PGSQL.{srv.port}").exists()

    with srv.connect(autocommit=True) as conn:
        assert conn.execute("SELECT rocksql_kv_get('sess', 'u:1')").fetchone() == (
            "alpha",
        )
        ttl_after = conn.execute("SELECT rocksql_kv_ttl('sess', 'u:2')").fetchone()
        assert ttl_after is not None and ttl_after[0] > 0
        assert conn.execute("SELECT rocksql_kv_get('cnt', 'hits')").fetchone() == ("7",)
        assert conn.execute("SELECT rocksql_kv_get('cfg', 'durable')").fetchone() == (
            "yes",
        )
        bin_after = conn.execute("SELECT rocksql_kv_get_bytes('bin', 'b:1')").fetchone()
        assert bin_after is not None and bytes(bin_after[0]) == raw_payload

    with srv.connect_uds(autocommit=True) as uds_conn:
        assert uds_conn.execute(
            "SELECT rocksql_kv_get('direct', 'uds_k')"
        ).fetchone() == ("uds_v",)
        assert uds_conn.execute(
            "SELECT rocksql_kv_get('cnt', 'uds_hits')"
        ).fetchone() == ("1",)

    rc_post_uds, out_post_uds = srv.run_psql_uds(
        "SELECT rocksql_kv_get('direct', 'tcp_k');",
        single_packet=True,
    )
    assert rc_post_uds == 0, out_post_uds
    assert out_post_uds.strip() == "tcp_v"

    # Explicit stop verifies socket unlink cleanly.
    post_sock = uds_dir / f".s.PGSQL.{srv.port}"
    assert srv.stop(timeout=10.0) == 0
    assert not post_sock.exists()
