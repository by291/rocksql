# =============================================================================
# tests/e2e/test_examples_smoke.py — Full 20-Example Live E2E Smoke Suite
# =============================================================================
#
# Executes every runnable example under `examples/` (17 `.sql` scripts via
# `psql -v ON_ERROR_STOP=1` and 3 `.py` demos via `sys.executable`) against a
# shared live `rocksql-server` instance to guarantee:
#   - Zero syntax/runtime regressions across all 20 user-facing examples.
#   - Clean schema isolation and teardown (no leftover objects in `public` or
#     leaked demo schemas).
# =============================================================================

from __future__ import annotations

import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from conftest import RockSqlServer, find_psql_binary

_EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples"

_SQL_EXAMPLES: tuple[str, ...] = (
    "00_quickstart_crud.sql",
    "01_joins_indexes_and_explain.sql",
    "02_htap_row_vs_columnar.sql",
    "03_optimizer_cbo_magic.sql",
    "04_analytics_window_recursive.sql",
    "05_modern_types_jsonb_array_struct.sql",
    "06_transactional_ddl_and_schema_evolution.sql",
    "07_observability_pg_catalog.sql",
    "09_vector_rag_search.sql",
    "10_hybrid_search_rag.sql",
    "13_trigram_like_regex_similarity.sql",
    "14_graph_csr_and_graphrag.sql",
    "15_document_db_jsonb_gin_sqljson_toast.sql",
    "16_spatial_htap_gis_rtree_pax_join.sql",
    "17_partitioning_and_three_mode_columnar.sql",
    "18_timeseries_analytics_and_cagg.sql",
    "19_low_latency_kv_store.sql",
)

_PY_EXAMPLES: tuple[str, ...] = (
    "08_concurrency_ssi_and_skip_locked.py",
    "11_listen_notify_pubsub.py",
    "12_copy_csv_jsonl_excel.py",
)


@pytest.fixture(scope="module")
def examples_server(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[RockSqlServer]:
    """Start one shared `rocksql-server` verifying examples isolate/clean schemas."""
    data_dir = tmp_path_factory.mktemp("rocksql_examples_smoke")
    with RockSqlServer(data_dir) as srv:
        yield srv


def test_examples_manifest_covers_every_example_file() -> None:
    """Ensure every `.sql`/`.py` file under `examples/` is covered by this suite."""
    on_disk = {p.name for p in _EXAMPLES_DIR.iterdir() if p.suffix in (".sql", ".py")}
    covered = set(_SQL_EXAMPLES) | set(_PY_EXAMPLES)
    assert len(covered) == 20
    assert covered == on_disk


@pytest.mark.parametrize("filename", _SQL_EXAMPLES)
def test_sql_example_runs_cleanly(
    examples_server: RockSqlServer,
    filename: str,
) -> None:
    """Execute each `.sql` example with `psql -v ON_ERROR_STOP=1`."""
    try:
        psql = find_psql_binary()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))

    example_path = _EXAMPLES_DIR / filename
    assert example_path.is_file(), f"Missing SQL example: {example_path}"

    cmd = [
        str(psql),
        "-h",
        "127.0.0.1",
        "-p",
        str(examples_server.port),
        "-U",
        "postgres",
        "-v",
        "ON_ERROR_STOP=1",
        "-f",
        str(example_path),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=60.0,
        check=False,
    )
    assert proc.returncode == 0, (
        f"SQL example {filename} failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


@pytest.mark.parametrize("filename", _PY_EXAMPLES)
def test_python_example_runs_cleanly(
    examples_server: RockSqlServer,
    filename: str,
) -> None:
    """Execute each Python showcase against the live `rocksql-server` port."""
    example_path = _EXAMPLES_DIR / filename
    assert example_path.is_file(), f"Missing Python example: {example_path}"

    cmd = [
        sys.executable,
        str(example_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(examples_server.port),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=60.0,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Python example {filename} failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


def test_examples_leave_no_tables_in_public_schema(
    examples_server: RockSqlServer,
) -> None:
    """Verify all 20 examples cleaned up their temporary tables and schemas."""
    with examples_server.connect(autocommit=True) as conn:
        public_objects = conn.execute(
            "SELECT c.relname FROM pg_catalog.pg_class c "
            "JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace "
            "WHERE n.nspname = 'public' ORDER BY c.relname"
        ).fetchall()
        user_schemas = conn.execute(
            "SELECT nspname FROM pg_catalog.pg_namespace "
            "WHERE nspname NOT IN ('public', 'pg_catalog', 'information_schema', "
            "'pg_rocksql_internal') ORDER BY nspname"
        ).fetchall()
    assert public_objects == [], f"Leftover objects in public schema: {public_objects}"
    assert user_schemas == [], f"Leftover demo schemas: {user_schemas}"
