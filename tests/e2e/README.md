# RockSQL End-to-End (E2E) Test Suite

This directory holds RockSQL's Tier-3 end-to-end test suite, exercising a live
`rocksql-server` process over real TCP loopback connections using:

- **`psycopg` (psycopg3)** — real PostgreSQL driver compatibility (Simple Query,
  Extended Query, SQLSTATE error mapping, transactions, SSL negotiation, types).
- **`psql`** — PostgreSQL CLI client compatibility (batch scripts, single-packet
  `-c` queries, `\bind`, and `\dt` / `\d` / `\di` meta-commands).
- **Raw PG v3 TCP probes (`PgRawClient`)** — explicit wire framing edge cases
  (unsupported message tags, `ReadyForQuery` state transitions, `PortalSuspended`,
  and pipelined Extended Query error recovery).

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

