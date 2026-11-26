#pragma once

// =============================================================================
// server/session.hpp — SQL Execution Session & Embedded QueryResult
// =============================================================================
//
// `Session` is the per-connection / per-client SQL execution context shared by
// both the embedded C++ API (`Database::CreateSession()`) and the PostgreSQL
// v3 wire server (`PgServer`).
//
// Statement Execution & Lock Discipline:
//   - Parses raw SQL (including multi-statement batches separated by `;`) via
//     `Parser::Parse()`. Empty / semicolon-only inputs yield an empty vector.
//   - DDL (`CREATE TABLE`, `DROP TABLE`) acquires an EXCLUSIVE `schema_lock_`
//     on `Catalog` so no concurrent query can read/write a table being altered
//     or dropped.
//   - DML / Queries (`INSERT`, `SELECT`) acquire a SHARED `schema_lock_` for
//     the full bind -> optimize -> physical plan -> pipeline -> commit cycle,
//     running inside an auto-commit MVCC `Transaction`. Any mid-statement
//     failure triggers `RollbackStatement()` + `Abort()` so zero partial writes
//     commit.
// =============================================================================

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "common/status.hpp"
#include "common/value.hpp"
#include "planner/logical_plan.hpp"

namespace rocksql {

class Database;

namespace ast {
struct Statement;
}  // namespace ast

// Result of executing a single SQL statement, mirroring PostgreSQL wire output:
//   - `command_tag`: `"CREATE TABLE"`, `"DROP TABLE"`, `"INSERT 0 N"`, or
//     `"SELECT N"`.
//   - `columns`: Result column names & LogicalTypes (populated for `SELECT`).
//   - `rows`: Row-major `Value` matrix (populated for `SELECT`).
//   - `rows_affected`: Inserted/updated/deleted row count (populated for DML).
struct QueryResult {
  std::string command_tag;
  std::vector<ColumnSchema> columns;
  std::vector<std::vector<Value>> rows;
  uint64_t rows_affected = 0;
};

class Session {
 public:
  explicit Session(Database* db);

  ~Session() = default;

  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;
  Session(Session&&) = delete;
  Session& operator=(Session&&) = delete;

  // Parses and executes zero or more semicolon-separated SQL statements.
  // Returns an empty vector on empty or semicolon-only SQL. On any statement
  // failure, stops immediately and returns that statement's error Status.
  [[nodiscard]] Result<std::vector<QueryResult>> Execute(std::string_view sql);

 private:
  [[nodiscard]] Result<QueryResult> ExecuteStatement(const ast::Statement& stmt);

  Database* db_ = nullptr;
};

}  // namespace rocksql
