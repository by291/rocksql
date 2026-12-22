# RockSQL End-to-End (E2E) Test Suite

This directory holds RockSQL's Tier-3 end-to-end test suite (**59**
`tests/e2e/test_*.py` suites, including `test_examples_smoke.py`), exercising
a live `rocksql-server` process over real TCP loopback and Unix Domain Socket
(UDS) connections using:

- **`psycopg` (psycopg3)** — real PostgreSQL driver compatibility (Simple Query,
  Extended Query, SQLSTATE error mapping, transactions, SSL negotiation, types,
  and UDS connectivity).
- **`psql`** — PostgreSQL CLI client compatibility (batch scripts, single-packet
  `-c` queries, `\bind`, and `\dt` / `\d` / `\di` meta-commands).
- **Raw PG v3 TCP probes (`PgRawClient`)** — explicit wire framing edge cases
  (unsupported message tags, `ReadyForQuery` state transitions, `PortalSuspended`,
  and pipelined Extended Query error recovery).

## Harness & Shared Modules

- **`conftest.py`**:
  - `RockSqlServer`: manages a live `rocksql-server` subprocess with ephemeral
    TCP port allocation (`--port 0`), background stderr draining, graceful
    `SIGTERM` shutdown with `SIGKILL` fallback, `restart()` on the same
    `data_dir`, TCP helpers (`connect`, `run_psql`), and UDS helpers
    (`connect_uds`, `run_psql_uds`) enforcing the macOS `<104`-byte `sun_path`
    limit.
  - `PgRawClient`: minimal PostgreSQL v3.0 raw TCP framing client.
  - Fixtures:
    - `uds_dir` — creates a short `/tmp/rsq_uds_*` directory safe for macOS
      104-byte `sun_path` limits and cleans it up on teardown.
    - `server` — function-scoped `RockSqlServer` with default test flags.
    - `server_factory` — creates one or more `RockSqlServer` instances with
      custom CLI arguments, `data_dir`, `unix_socket_dir`, or deferred startup
      (`start=False`), stopping them in reverse creation order on teardown.
- **`helpers.py`**:
  - `explain_lines(cur, sql, *, analyze=False, options=None)` and
    `explain_text(cur, sql, *, analyze=False, options=None)` for consistent
    `EXPLAIN` / `EXPLAIN ANALYZE` / `EXPLAIN (<options>)` inspection across
    both `psycopg.Cursor` and `psycopg.Connection` objects.
  - `wait_until(predicate, *, timeout=5.0, interval=0.02, message=...)` plus
    catalog polling helpers `wait_for_session_state`, `wait_for_lock`, and
    `wait_for_session_absent` over `pg_catalog.pg_stat_activity` and
    `pg_catalog.pg_locks`.
- **`test_examples_smoke.py`**:
  - Runs all 20 runnable examples under `examples/` (17 `.sql` scripts via
    `psql -v ON_ERROR_STOP=1` and 3 `.py` demos via `sys.executable`) against a
    shared `rocksql-server`, checks manifest completeness, and asserts zero
    leftover objects in `public` or leaked demo schemas.

## Prerequisites

1. Build `rocksql-server`:
   ```bash
   cmake --build build --target rocksql-server
   ```
2. Provision the project-local `.venv/` (one-time setup):
   ```bash
   bash scripts/setup-e2e-venv.sh
   ```
3. Ensure PostgreSQL `psql` is installed (e.g., `brew install postgresql@18` on
   macOS) for tests that invoke `psql`.

## Running the E2E Tests

Run the entire E2E suite via `pytest` or CTest:
```bash
.venv/bin/pytest -v tests/e2e
ctest --test-dir build -L e2e --timeout 60 --output-on-failure
```

Run all sandbox-safe C++ unit, integration, and `sqllogictest` suites (excluding `e2e`):
```bash
ctest --test-dir build -LE e2e --timeout 30 --output-on-failure
```

Run a single module or test case:
```bash
.venv/bin/pytest -v tests/e2e/test_core_lifecycle.py
.venv/bin/pytest -v tests/e2e/test_core_lifecycle.py -k ssl
```

Lint and format-check all E2E Python files:
```bash
.venv/bin/ruff check tests/e2e && .venv/bin/ruff format --check tests/e2e
```

Override the server binary path if using a non-default build directory:
```bash
ROCKSQL_SERVER_BIN=/path/to/rocksql-server .venv/bin/pytest -v tests/e2e
```

## Notes for Test Authors

- **Text-mode parameters in `psycopg`:** RockSQL supports PostgreSQL v3 text
  wire format (`format=0`). In `psycopg` (psycopg3), `%s` (`PyFormat.AUTO`)
  selects binary parameter format for `int`, `bool`, and `float` values, which
  RockSQL rejects with `FeatureNotSupported` (`0A000`). Use `%t`
  (`PyFormat.TEXT`) for parameterized queries (e.g. `WHERE id = %t`).

