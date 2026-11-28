#pragma once

// =============================================================================
// server/session.hpp — SQL Execution Session, Txn State Machine & Extended Query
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
//       Any parse, bind, describe, plan, runtime, or disallowed-in-txn
//       DDL/VACUUM/ANALYZE error rolls back only the failing statement and
//       transitions to `FAILED_TXN`.
//   - `FAILED_TXN` (`'E'`):
//       Aborted explicit transaction block. Only `ROLLBACK`, `COMMIT` (which
//       PostgreSQL treats identically to `ROLLBACK`, emitting `"ROLLBACK"`),
//       `COMMIT/ROLLBACK AND CHAIN`, or `ROLLBACK TO [SAVEPOINT] <name>` can
//       end or recover the block; all other valid commands are rejected with
//       SQLSTATE `25P02` (`in_failed_sql_transaction`).
//
// Extended Query Protocol State:
//   - `prepared_statements_`: maps statement name (`""` = unnamed) to the
//     parsed SQL text, inferred/hinted parameter types, and result schema.
//     Survives `COMMIT` / `ROLLBACK` and re-parses/re-binds under
//     `schema_lock_` on `ExecutePortal` so concurrent DDL between `Parse` and
//     `Execute` never dereferences stale `TableCatalogEntry` pointers.
//   - `portals_`: maps portal name (`""` = unnamed) to bound parameter `Value`s
//     and cached execution results supporting `max_rows` cursor slicing. Open
//     portals are cleared on `COMMIT` / `ROLLBACK` (including `AND CHAIN`) and
//     pruned back to the target savepoint depth on `ROLLBACK TO SAVEPOINT`.
//
// Deadlock-Freedom & Teardown Invariants:
//   - DDL (`CREATE/DROP TABLE|INDEX`), `VACUUM`, and `ANALYZE` are rejected
//     immediately with `0A000` inside `IN_TXN` so a session never attempts to
//     upgrade its held shared `txn_schema_lock_` to an exclusive lock (which
//     would deadlock) or run non-transactional maintenance inside a txn block.
//   - Inside `IN_TXN`, `Parse`, `EXPLAIN [ANALYZE]`, and DML/SELECT reuse the
//     already-held `txn_schema_lock_` without re-locking `schema_lock_`.
//   - Member declaration order places `txn_schema_lock_` BEFORE `active_txn_`,
//     and `~Session()` explicitly aborts and resets `active_txn_` BEFORE
//     unlocking `txn_schema_lock_`, guaranteeing no active `Transaction` ever
//     outlives its shared schema lock on disconnect or exception unwind.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "common/shared_gate.hpp"
#include "common/status.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "planner/logical_plan.hpp"
#include "txn/txn_write_buffer.hpp"

namespace rocksql {

class Database;
struct ExecContext;
class Transaction;

namespace ast {
struct SetSessionCharacteristicsStmt;
struct Statement;
}  // namespace ast

// Result of executing a single SQL statement, mirroring PostgreSQL wire output:
//   - `command_tag`: e.g. `"CREATE TABLE"`, `"DROP TABLE"`, `"CREATE INDEX"`,
//     `"DROP INDEX"`, `"INSERT 0 N"`, `"UPDATE N"`, `"DELETE N"`,
//     `"SELECT N"`, `"BEGIN"`, `"COMMIT"`, `"ROLLBACK"`, `"SAVEPOINT"`,
//     `"RELEASE"`, `"SET"`, `"EXPLAIN"`, `"VACUUM"`, `"ANALYZE"`.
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

// Metadata returned by `Session::DescribeStatement` and `DescribePortal`.
struct StatementDescription {
  std::vector<LogicalType> param_types;
  std::vector<ColumnSchema> columns;
  bool returns_rows = false;
};

// Result slice returned by `Session::ExecutePortal(..., max_rows)`.
struct PortalExecuteResult {
  std::vector<ColumnSchema> columns;
  std::vector<std::vector<Value>> rows;
  std::string command_tag;
  bool suspended = false;
  bool empty_query = false;
};

class Session {
 public:
  // PostgreSQL v3 ReadyForQuery transaction block state.
  enum class TxnState {
    IDLE,
    IN_TXN,
    FAILED_TXN,
  };

  explicit Session(Database* db, uint32_t conn_id = 0);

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

  // Extended Query Protocol Operations:
  [[nodiscard]] Status Parse(const std::string& stmt_name, std::string_view sql,
                             const std::vector<uint32_t>& param_oids);

  [[nodiscard]] Status Bind(
      const std::string& portal_name, const std::string& stmt_name,
      const std::vector<int16_t>& param_formats,
      const std::vector<std::optional<std::string>>& param_values,
      const std::vector<int16_t>& result_formats);

  [[nodiscard]] Result<StatementDescription> DescribeStatement(
      const std::string& stmt_name);

  [[nodiscard]] Result<StatementDescription> DescribePortal(
      const std::string& portal_name);

  [[nodiscard]] Result<PortalExecuteResult> ExecutePortal(
      const std::string& portal_name, uint32_t max_rows);

  [[nodiscard]] Status CloseStatement(const std::string& stmt_name);

  [[nodiscard]] Status ClosePortal(const std::string& portal_name);

  void Sync();

  // Transitions an active `IN_TXN` block to `FAILED_TXN` when a wire-level
  // `PROTOCOL_VIOLATION` (`08P01`) occurs prior to `Session` dispatch.
  void OnProtocolError() noexcept;

  [[nodiscard]] TxnState txn_state() const noexcept { return txn_state_; }
  [[nodiscard]] uint32_t conn_id() const noexcept { return conn_id_; }

  // Returns PostgreSQL v3 ReadyForQuery status byte: 'I', 'T', or 'E'.
  [[nodiscard]] char TransactionStatusChar() const noexcept;

 private:
  struct PreparedStatement {
    std::string sql;
    std::vector<uint32_t> param_oids;
    std::vector<LogicalType> param_types;
    std::vector<ColumnSchema> columns;
    bool is_empty = false;
    bool returns_rows = false;
    bool is_txn_end = false;
    bool is_rollback_to_savepoint = false;
  };

  struct Portal {
    std::string stmt_name;
    std::string sql;
    std::vector<LogicalType> param_types;
    std::vector<ColumnSchema> columns;
    std::vector<Value> bound_params;
    bool is_empty = false;
    bool returns_rows = false;
    bool is_txn_end = false;
    bool is_rollback_to_savepoint = false;
    size_t created_at_savepoint_depth = 0;
    bool executed = false;
    QueryResult materialized_result;
    size_t row_cursor = 0;
  };

  [[nodiscard]] static bool IsTxnEndStatement(
      const ast::Statement& stmt) noexcept;
  [[nodiscard]] static bool IsRollbackToSavepointStatement(
      const ast::Statement& stmt) noexcept;
  [[nodiscard]] static Status CheckReadOnlyReject(const ast::Statement& stmt,
                                                  AccessMode mode);

  [[nodiscard]] Status FailInTxn(Status err);
  [[nodiscard]] Status HandleParseError(Status err);
  [[nodiscard]] Status BeginChainedTxn(TxnCharacteristics chars);
  [[nodiscard]] Result<QueryResult> ExecuteAbortOrRollback(
      bool chain, std::string_view reason);
  [[nodiscard]] Result<QueryResult> ExecuteRollbackToSavepoint(
      std::string_view name);
  [[nodiscard]] QueryResult ApplySessionCharacteristics(
      const ast::SetSessionCharacteristicsStmt& stmt) noexcept;

  [[nodiscard]] Result<QueryResult> ExecuteStatement(
      const ast::Statement& stmt,
      const std::vector<LogicalType>* param_type_hints = nullptr,
      const ExecContext* exec_ctx = nullptr);
  [[nodiscard]] Result<QueryResult> ExecuteInIdleState(
      const ast::Statement& stmt,
      const std::vector<LogicalType>* param_type_hints,
      const ExecContext* exec_ctx);
  [[nodiscard]] Result<QueryResult> ExecuteInActiveTxnState(
      const ast::Statement& stmt,
      const std::vector<LogicalType>* param_type_hints,
      const ExecContext* exec_ctx);
  [[nodiscard]] Result<QueryResult> ExecuteInFailedTxnState(
      const ast::Statement& stmt);

  [[nodiscard]] Result<QueryResult> ExecuteDdl(const ast::Statement& stmt);
  [[nodiscard]] Result<QueryResult> ExecuteAnalyze(const ast::Statement& stmt);
  [[nodiscard]] Result<QueryResult> ExecuteExplain(
      const ast::Statement& stmt, Transaction* active_txn,
      const std::vector<LogicalType>* param_type_hints = nullptr,
      const ExecContext* exec_ctx = nullptr);
  [[nodiscard]] Result<QueryResult> ExecutePlanInTxn(
      const ast::Statement& stmt, Transaction* txn,
      const std::vector<LogicalType>* param_type_hints = nullptr,
      const ExecContext* exec_ctx = nullptr);

  void AbortAndResetExplicitTxn(std::string_view reason = "rollback");

  [[nodiscard]] bool ShouldLogQueryComplete(double elapsed_ms) const noexcept;
  void LogQueryComplete(std::string_view protocol, std::string_view sql,
                        uint64_t txn_id, std::string_view tag, uint64_t rows,
                        double elapsed_ms) const;
  void LogQueryError(std::string_view protocol, std::string_view sql,
                     uint64_t txn_id, const Status& err,
                     double elapsed_ms) const;

  Database* db_ = nullptr;
  uint32_t conn_id_ = 0;
  uint64_t last_txn_id_ = 0;

  // Session-level default transaction characteristics inherited by `BEGIN`
  // when options are omitted and used for auto-commit queries in `IDLE`.
  TxnCharacteristics session_default_txn_chars_;

  // Transactional GUC rollback state for `SET SESSION CHARACTERISTICS`:
  // - `txn_saved_session_chars_`: snapshot captured on `BEGIN` / chained
  //   start, restored on full `ROLLBACK` or failed `COMMIT`.
  // - `savepoint_session_chars_`: parallel stack indexed identically to
  //   `active_txn_`'s savepoint stack so `ROLLBACK TO` reverts post-savepoint
  //   `SET SESSION CHARACTERISTICS` changes while `RELEASE` keeps them live.
  std::optional<TxnCharacteristics> txn_saved_session_chars_;
  std::vector<TxnCharacteristics> savepoint_session_chars_;

  // Destruction order invariant (C++ destroys members in reverse order):
  // `active_txn_` MUST follow `txn_schema_lock_` so the transaction handle is
  // always unregistered and destroyed before `txn_schema_lock_` unlocks.
  std::shared_lock<SharedGate> txn_schema_lock_;
  std::unique_ptr<Transaction> active_txn_;
  TxnState txn_state_ = TxnState::IDLE;

  std::unordered_map<std::string, PreparedStatement> prepared_statements_;
  std::unordered_map<std::string, Portal> portals_;
};

}  // namespace rocksql
