#pragma once

// =============================================================================
// server/session.hpp — SQL Execution Session, Txn State Machine & QueryResult
// =============================================================================
//
// `Session` is the per-connection / per-client SQL execution context shared by
// both the embedded C++ API (`Database::CreateSession()`) and the PostgreSQL
// v3 wire server (`PgServer`).
//
// PostgreSQL Transaction Block State Machine (`TxnState` / `ReadyForQuery`):
//   - `IDLE` (`'I'`):
//       Not inside an explicit `BEGIN` block. DML/SELECT statements execute in
//       isolated auto-commit MVCC transactions under a temporary shared
//       `schema_lock_`. `CREATE/DROP TABLE|INDEX` acquire an exclusive
//       `schema_lock_`. `VACUUM` triggers `Database::RunVacuum()` without
//       blocking concurrent transactions. `ANALYZE` runs under shared
//       `schema_lock_` to collect and persist table/column optimizer stats.
//       `COMMIT` / `ROLLBACK` are no-ops.
//   - `IN_TXN` (`'T'`):
//       Active explicit transaction started by `BEGIN` / `START TRANSACTION`.
//       Holds `txn_schema_lock_` (shared `Catalog::schema_lock_`) and
//       `active_txn_` across statements until `COMMIT`, `ROLLBACK`, or disconnect.
//       Any parse, bind, plan, runtime, or disallowed-in-txn
//       DDL/VACUUM/ANALYZE error rolls back only the failing statement and
//       transitions to `FAILED_TXN`.
//   - `FAILED_TXN` (`'E'`):
//       Aborted explicit transaction block. Only `ROLLBACK` or `COMMIT` (which
//       PostgreSQL treats identically to `ROLLBACK`, emitting `"ROLLBACK"`) can
//       end the block and restore `IDLE`; all other valid statements are
//       rejected with SQLSTATE `25P02` (`in_failed_sql_transaction`).
//
// Deadlock-Freedom & Teardown Invariants:
//   - DDL (`CREATE/DROP TABLE|INDEX`), `VACUUM`, and `ANALYZE` are rejected
//     immediately with `0A000` inside `IN_TXN` so a session never attempts to
//     upgrade its held shared `txn_schema_lock_` to an exclusive lock (which
//     would deadlock) or run non-transactional maintenance inside a txn block.
//   - Inside `IN_TXN`, `EXPLAIN [ANALYZE]` and DML/SELECT reuse the already-held
//     `txn_schema_lock_` without re-locking `schema_lock_`.
//   - Member declaration order places `txn_schema_lock_` BEFORE `active_txn_`,
//     and `~Session()` explicitly aborts and resets `active_txn_` BEFORE
//     unlocking `txn_schema_lock_`, guaranteeing no active `Transaction` ever
//     outlives its shared schema lock on disconnect or exception unwind.
// =============================================================================

#include <cstdint>
#include <memory>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <vector>

#include "common/status.hpp"
#include "common/value.hpp"
#include "planner/logical_plan.hpp"

namespace rocksql {

class Database;
class Transaction;

namespace ast {
struct Statement;
}  // namespace ast

// Result of executing a single SQL statement, mirroring PostgreSQL wire output:
//   - `command_tag`: e.g. `"CREATE TABLE"`, `"DROP TABLE"`, `"CREATE INDEX"`,
//     `"DROP INDEX"`, `"INSERT 0 N"`, `"UPDATE N"`, `"DELETE N"`,
//     `"SELECT N"`, `"BEGIN"`, `"COMMIT"`, `"ROLLBACK"`, `"EXPLAIN"`,
//     `"VACUUM"`, `"ANALYZE"`.
//   - `columns`: Result column names & LogicalTypes (populated for `SELECT`
//     and `EXPLAIN`).
//   - `rows`: Row-major `Value` matrix (populated for `SELECT` and `EXPLAIN`).
//   - `rows_affected`: Inserted/updated/deleted row count (populated for DML).
struct QueryResult {
  std::string command_tag;
  std::vector<ColumnSchema> columns;
  std::vector<std::vector<Value>> rows;
  uint64_t rows_affected = 0;
};

class Session {
 public:
  // PostgreSQL v3 ReadyForQuery transaction block state.
  enum class TxnState {
    IDLE,
    IN_TXN,
    FAILED_TXN,
  };

  explicit Session(Database* db);

  // Aborts any active explicit transaction before releasing `txn_schema_lock_`.
  ~Session();

  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;
  Session(Session&&) = delete;
  Session& operator=(Session&&) = delete;

  // Parses and executes zero or more semicolon-separated SQL statements.
  // Empty or semicolon-only SQL yields an empty vector without altering
  // transaction state. On any parse or execution error, stops immediately and
  // returns that error Status (transitioning `IN_TXN` -> `FAILED_TXN`).
  [[nodiscard]] Result<std::vector<QueryResult>> Execute(std::string_view sql);

  [[nodiscard]] TxnState txn_state() const noexcept { return txn_state_; }

  // Returns PostgreSQL v3 ReadyForQuery status byte: 'I', 'T', or 'E'.
  [[nodiscard]] char TransactionStatusChar() const noexcept;

 private:
  [[nodiscard]] Result<QueryResult> ExecuteStatement(const ast::Statement& stmt);
  [[nodiscard]] Result<QueryResult> ExecuteInIdleState(
      const ast::Statement& stmt);
  [[nodiscard]] Result<QueryResult> ExecuteInActiveTxnState(
      const ast::Statement& stmt);
  [[nodiscard]] Result<QueryResult> ExecuteInFailedTxnState(
      const ast::Statement& stmt);

  [[nodiscard]] Result<QueryResult> ExecuteDdl(const ast::Statement& stmt);
  [[nodiscard]] Result<QueryResult> ExecuteAnalyze(const ast::Statement& stmt);
  [[nodiscard]] Result<QueryResult> ExecuteExplain(const ast::Statement& stmt,
                                                   Transaction* active_txn);
  [[nodiscard]] Result<QueryResult> ExecutePlanInTxn(const ast::Statement& stmt,
                                                     Transaction* txn);

  void AbortAndResetExplicitTxn();

  Database* db_ = nullptr;

  // Destruction order invariant (C++ destroys members in reverse order):
  // `active_txn_` MUST follow `txn_schema_lock_` so the transaction handle is
  // always unregistered and destroyed before `txn_schema_lock_` unlocks.
  std::shared_lock<std::shared_mutex> txn_schema_lock_;
  std::unique_ptr<Transaction> active_txn_;
  TxnState txn_state_ = TxnState::IDLE;
};

}  // namespace rocksql
