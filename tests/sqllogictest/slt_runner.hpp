#pragma once

// =============================================================================
// tests/sqllogictest/slt_runner.hpp — Embedded sqllogictest Runner
// =============================================================================
//
// Executes curated `.test` SQL regression suites directly against an isolated,
// temporary embedded `Database` with one or more named `Session` connections
// and verifies statements, expected command tags, PostgreSQL SQLSTATE error
// codes, transaction block states, column type schemas, restart durability, and
// exact row outputs.
//
// Supported `.test` File Grammar:
//
//   Records in a `.test` file are separated by one or more blank lines.
//   Between records, blank lines and full-line `#` comments (lines whose first
//   non-whitespace character is `#`) are skipped. CRLF (`\r\n`) line endings
//   are normalized transparently.
//
//   1. `halt`
//      Stops parsing and executing the remainder of the `.test` file early and
//      returns success with the accumulated `SltSummary`.
//
//   2. `connection <name>`
//      Single-line directive (no SQL body). Switches the active connection to
//      `<name>` (alphanumeric, `_`, `-`), lazily creating a new `Session` via
//      `Database::CreateSession(next_conn_id++)` if `<name>` is not already
//      open. Startup begins on `"default"` (lazily created on first access).
//
//   3. `disconnect <name>`
//      Single-line directive (no SQL body). Destroys the named `Session`
//      immediately (aborting any uncommitted transaction and releasing its
//      held `txn_schema_lock_`). Fails with `SYNTAX_ERROR` and `<file>:<line>`
//      if `<name>` is not currently open. If `<name>` was the active
//      connection, resets the active connection name to `"default"` (which is
//      lazily recreated on the next statement, query, or `txn-state`).
//
//   4. `txn-state <I|T|E>`
//      Single-line directive (no SQL body). Asserts that the active connection's
//      `Session::TransactionStatusChar()` matches `'I'` (idle), `'T'` (in
//      transaction), or `'E'` (failed transaction).
//
//   5. `restart`
//      Single-line directive (no SQL body). Destroys all open `Session`
//      handles BEFORE closing `Database`, reopens `Database::Open(cfg)` on the
//      same temporary data directory, resets the active connection to
//      `"default"`, and increments `SltSummary::restarts_executed`.
//
//   6. `statement ok [tag=<EXPECTED_TAG>]`
//      Followed by one or more SQL lines up to the next blank line or EOF.
//      Executes the SQL via `Session::Execute(sql)` and fails if it returns a
//      non-OK `Status`. When `tag=<EXPECTED_TAG>` is specified, also verifies
//      `!results.empty()` and `results.back().command_tag == <EXPECTED_TAG>`
//      (preserving internal spaces such as `INSERT 0 2`).
//
//   7. `statement error`  |  `statement error <SQLSTATE>`
//      Followed by one or more SQL lines up to the next blank line or EOF.
//      Executes the SQL via `Session::Execute(sql)` and fails if execution
//      succeeds (`ok()`), or — when a 5-character PostgreSQL `<SQLSTATE>`
//      (e.g. `22012`, `23505`, `25P02`) is specified — if `SqlStateCode(...)`
//      differs from `<SQLSTATE>`.
//
//   8. `query <col_types> [nosort|rowsort]`
//      Followed by one or more SQL lines up to a separator line `----`,
//      followed by zero or more expected output lines up to the next blank
//      line or EOF.
//
//      - `<col_types>` is a non-empty string of type letters, one per column:
//          `I` = integer (`INT4`, `INT8`)
//          `R` = real / fixed-point (`FLOAT8`, `NUMERIC`)
//          `T` = text / boolean / temporal (`TEXT`, `BOOLEAN`, `DATE`,
//                `TIMESTAMP`)
//        Both column count (`col_types.size() == result.columns.size()`) and
//        each column's `LogicalType` are strictly verified.
//
//      - Sort mode defaults to `nosort` when omitted. Under `rowsort`, both
//        formatted actual rows and expected rows are sorted lexicographically
//        (`std::sort`) before comparison.
//
//      - Each result row is formatted as tab-separated (`'\t'`) cell strings,
//        rendering SQL `NULL` as `"NULL"` and non-null cells via
//        `Value::ToPgText()`.
//
//   Malformed directive lines, invalid `<col_types>` letters, unknown sort
//   modes, missing SQL bodies, or missing `----` separators are rejected as
//   explicit syntax errors with `<file>:<line>` diagnostics.
// =============================================================================

#include <cstddef>
#include <filesystem>

#include "common/base/status.hpp"

namespace rocksql {

// Execution counters returned by `SltRunner::RunFile` upon full suite success.
struct SltSummary {
  size_t statements_executed = 0;
  size_t queries_executed = 0;
  size_t expected_errors_verified = 0;
  size_t rows_verified = 0;
  size_t restarts_executed = 0;
};

// Parses and executes `.test` regression scripts against an isolated database.
class SltRunner {
 public:
  // Opens a fresh temporary `Database` (with `gc_interval_ms = 0`, `sync_wal =
  // false`, and RAII cleanup on both success and failure), manages named
  // `Session` connections starting on `"default"`, and executes every record in
  // `slt_path` (including `restart` cycles against the same data directory).
  [[nodiscard]] static Result<SltSummary> RunFile(
      const std::filesystem::path& slt_path);
};

}  // namespace rocksql
