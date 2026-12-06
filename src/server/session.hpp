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
//       isolated auto-commit MVCC transactions acquiring per-table `SHARE` MDL
//       locks (`AccessShareLock` in `LockManager`). `CREATE/DROP TABLE|INDEX`
//       acquire `EXCLUSIVE` (`AccessExclusiveLock`) MDL strictly on the target
//       table(s)/index name so concurrent work on disjoint tables never stalls.
//       `VACUUM` triggers `Database::RunVacuum()` lock-free without blocking
//       concurrent transactions. `ANALYZE` acquires `SHARE` MDL on target
//       table(s) to collect and persist optimizer stats. `COMMIT` / `ROLLBACK`
//       are no-ops.
//   - `IN_TXN` (`'T'`):
//       Active explicit transaction started by `BEGIN` / `START TRANSACTION`.
//       `BEGIN` acquires ZERO MDL locks (`lazy per-statement MDL`): each
//       statement acquires `SHARE` or `EXCLUSIVE` table/index MDL under
//       `active_txn_->txn_id()`, promotes surviving statement locks past
//       `stmt_undo_mark` on `CommitStatement()`, and unwinds failed statement
//       locks on `RollbackStatement()` (and post-savepoint locks on `ROLLBACK
//       TO SAVEPOINT`). Any parse, bind, describe, plan, runtime, DDL, or
//       disallowed `VACUUM`/`ANALYZE` error rolls back only the failing
//       statement and transitions to `FAILED_TXN`.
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
//     Survives `COMMIT` / `ROLLBACK`. `Parse` acquires only transient `SHARE`
//     MDL (releasing on exit without taking `EXCLUSIVE` DDL locks or leaking
//     into `DEFERRABLE`), and `ExecutePortal` re-parses and re-binds under
//     full statement MDL so concurrent DDL between `Parse` and `Execute` never
//     dereferences stale `TableCatalogEntry` pointers.
//   - `portals_`: maps portal name (`""` = unnamed) to bound parameter `Value`s
//     and cached execution results supporting `max_rows` cursor slicing. Open
//     portals are cleared on `COMMIT` / `ROLLBACK` (including `AND CHAIN`) and
//     pruned back to the target savepoint depth on `ROLLBACK TO SAVEPOINT`.
//
// Deadlock-Freedom & Teardown Invariants:
//   - `VACUUM` and `ANALYZE` are rejected immediately with `0A000` inside
//     `IN_TXN` (non-transactional maintenance).
//   - Unified `LockManager` WFG detects cross-table `MDL <-> MDL` AB-BA cycles,
//     same-table dual `SHARE -> EXCLUSIVE` upgrades, and multi-hop `MDL <->
//     RowLock` cycles immediately with `40P01`.
//   - `SERIALIZABLE READ ONLY DEFERRABLE` queries run `EnsureSafeSnapshot()`
//     BEFORE acquiring statement MDL so sleeping on `SsiManager::State::cv`
//     holds zero MDL locks and cannot deadlock against concurrent RW DDL.
//   - `~Session()` explicitly aborts `Catalog::AbortTxnOverlay()` BEFORE
//     `TxnManager::Abort()` releases MDL/row locks in `LockManager`, ensuring
//     woken waiters always observe cleaned-up catalog state.
// =============================================================================

#include <ankerl/unordered_dense.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/session_activity.hpp"
#include "common/status.hpp"
#include "common/timezone.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "execution/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/memory_manager.hpp"
#include "optimizer/optimizer_context.hpp"
#include "planner/logical_plan.hpp"
#include "server/mdl_extractor.hpp"
#include "server/metadata_lock_planner.hpp"
#include "server/plan_cache_manager.hpp"
#include "server/session_config.hpp"
#include "txn/txn_write_buffer.hpp"

namespace rocksql {

class Database;
struct BoundStatement;
struct ExecContext;
struct PhysicalPlanNode;
struct SessionInitInfo;
class Transaction;
class TxnStatementScope;

namespace ddl {
struct DdlContext;
}  // namespace ddl

namespace ast {
struct DropIndexStmt;
struct DropTableStmt;
struct SetGucStmt;
struct SetSessionCharacteristicsStmt;
struct ShowGucStmt;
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

  // Owned columnar chunks populated on zero-copy PG Wire and suspended Portal
  // materialization paths. When non-empty, wire encoders stream directly from
  // `chunks` via `AppendDataChunkRows()` with zero `Value` boxing.
  std::vector<DataChunk> chunks;
  uint64_t rows_affected = 0;

  // Returns the total logical row count regardless of whether this result is
  // backed by `chunks` or legacy row-major `rows`.
  [[nodiscard]] uint64_t TotalRowCount() const noexcept {
    if (!chunks.empty()) {
      uint64_t total = 0;
      for (const DataChunk& chunk : chunks) {
        total += static_cast<uint64_t>(chunk.size());
      }
      return total;
    }
    return static_cast<uint64_t>(rows.size());
  }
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

// Describes the result of starting the next statement in a wire-streamed
// Simple Query (`Session::StartNextSimpleStatement`).
struct SimpleStatementStart {
  bool done = false;
  bool empty_query = false;
  bool is_streaming = false;
  bool has_more_statements = false;
  std::vector<ColumnSchema> columns;
  QueryResult non_streaming_result;
};

// One bounded wire-encoded batch produced by `Session::FetchNextSimpleWireBatch`
// or `Session::FetchPortalWireBatch` for non-blocking TCP streaming in
// `PgConnection`.
struct WireStreamBatch {
  std::string wire_bytes;
  bool finished = false;
  bool suspended = false;
  bool empty_query = false;
};

// Fused single-hop result for the first statement of a Simple Query
// (`Session::ExecuteSimpleQueryFirstStep`, Phase 6.2 H6.2). Combines
// `BeginSimpleQueryStream` + `StartNextSimpleStatement` + first bounded wire
// batch (for streaming `SELECT`/`RETURNING`) inside ONE `WorkerPool` task so
// single-statement OLTP queries complete in 1 hop instead of 3-4 hops.
struct SimpleFirstStepResult {
  bool done = false;
  bool empty_query = false;
  bool is_streaming = false;
  bool has_more_statements = false;
  std::vector<ColumnSchema> columns;
  QueryResult non_streaming_result;
  WireStreamBatch first_batch;
};

// Public observability snapshot for a session's named or unnamed
// `PreparedStatement` plan cache (`Session::GetPreparedStatementStats`).
struct PreparedStatementStats {
  uint64_t custom_plan_executions = 0;
  uint64_t generic_plan_executions = 0;
  uint64_t cache_invalidations = 0;
  bool has_cached_generic_plan = false;
  double avg_custom_cost = 0.0;
  double cached_generic_cost = 0.0;
  bool psp_enabled_for_stmt = false;
  uint64_t psp_variant_count = 0;
  uint64_t psp_cache_hits = 0;
  uint64_t psp_cache_misses = 0;
  uint64_t parse_bind_reuses = 0;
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
  Session(Database* db, SessionInitInfo init);

  // Aborts any active explicit transaction and catalog overlay before releasing
  // schema locks and unregistering from `Database::session_registry()`.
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

  // Wire-Streaming Simple Query API (used by `PgConnection` for O(chunk)
  // resident memory and non-blocking TCP backpressure across large results):
  [[nodiscard]] Result<SimpleFirstStepResult> ExecuteSimpleQueryFirstStep(
      std::string_view sql);
  [[nodiscard]] Status BeginSimpleQueryStream(std::string_view sql);
  [[nodiscard]] Result<SimpleStatementStart> StartNextSimpleStatement();
  [[nodiscard]] Result<WireStreamBatch> FetchNextSimpleWireBatch();
  void AbortSimpleQueryStream() noexcept;

  // Wire-Streaming Extended Query Portal API (used by `PgConnection` to stream
  // `ExecuteMsg` batches directly from columnar `DataChunk`s to TCP):
  [[nodiscard]] Result<WireStreamBatch> FetchPortalWireBatch(
      const std::string& portal_name, uint32_t max_rows, bool is_first_batch,
      uint64_t* rows_fetched_this_execute);
  void AbortActivePortalExecute(const std::string& portal_name) noexcept;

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

  // Returns plan-cache execution and invalidation statistics for the prepared
  // statement named `stmt_name` (or `std::nullopt` if no such statement is
  // prepared in this session).
  [[nodiscard]] std::optional<PreparedStatementStats> GetPreparedStatementStats(
      const std::string& stmt_name) const;

  void Sync();

  // Transitions an active `IN_TXN` block to `FAILED_TXN` when a wire-level
  // `PROTOCOL_VIOLATION` (`08P01`) occurs prior to `Session` dispatch.
  void OnProtocolError() noexcept;

  // Aborts any active explicit transaction and marks the session terminated
  // upon `idle_in_transaction_session_timeout` expiration (called by both the
  // wire timer in `PgConnection` and embedded entry guards).
  void OnIdleInTransactionTimeout();

  // Aborts any active explicit transaction and releases schema locks on
  // `pg_terminate_backend` or server shutdown (`57P01`).
  void AbortForTermination();

  [[nodiscard]] TxnState txn_state() const noexcept { return txn_state_; }
  [[nodiscard]] uint32_t conn_id() const noexcept { return conn_id_; }
  [[nodiscard]] uint64_t active_txn_id() const noexcept;
  [[nodiscard]] Transaction* active_txn() const noexcept {
    return active_txn_.get();
  }
  [[nodiscard]] uint64_t idle_in_txn_timeout_ms() const noexcept {
    return config_.effective().idle_in_txn_timeout_ms;
  }
  [[nodiscard]] std::shared_ptr<SessionActivity> activity() const noexcept {
    return activity_;
  }
  [[nodiscard]] const std::shared_ptr<const TimeZoneSpec>&
  effective_timezone() const noexcept {
    return config_.effective().timezone_spec;
  }
  [[nodiscard]] const std::string& effective_timezone_name() const noexcept {
    return config_.effective().timezone;
  }
  [[nodiscard]] uint64_t effective_work_mem_bytes() const noexcept {
    return config_.effective().optimizer.work_mem_bytes;
  }
  [[nodiscard]] uint32_t effective_max_parallel_workers() const noexcept {
    return config_.effective().optimizer.max_parallel_workers;
  }
  [[nodiscard]] bool effective_enable_runtime_filter() const noexcept {
    return config_.effective().optimizer.toggles.enable_runtime_filter;
  }
  [[nodiscard]] bool effective_enable_aqe() const noexcept {
    return config_.effective().enable_aqe;
  }
  [[nodiscard]] bool effective_enable_psp_cache() const noexcept {
    return config_.effective().enable_psp_cache;
  }
  [[nodiscard]] bool effective_enable_spill_compression() const noexcept {
    return config_.effective().enable_spill_compression;
  }
  [[nodiscard]] const OptimizerConfig& effective_optimizer_config()
      const noexcept {
    return config_.effective().optimizer;
  }

  // Returns PostgreSQL v3 ReadyForQuery status byte: 'I', 'T', or 'E'.
  [[nodiscard]] char TransactionStatusChar() const noexcept;

 private:
  friend class TxnStatementScope;

  // Builds an effective `ExecContext` by layering this session's activity,
  // registry, sequence state, memory governance, parallel executor, OLAP
  // admission gate, and active execution GUCs onto `base_ctx`.
  [[nodiscard]] ExecContext BuildExecContext(
      const ExecContext* base_ctx = nullptr,
      bool allow_parallel = true) noexcept;

  // RAII guard wrapping per-statement execution (`Session::Execute` loop,
  // `Session::Parse`, and `Session::ExecutePortal`):
  //   - Construction arms `statement_timeout` BEFORE publishing `"active"` +
  //     `query` so any concurrent observer seeing `"active"` in
  //     `pg_stat_activity` finds `query_active_ == true`.
  //   - Destruction clears the statement deadline, syncs explicit-txn metadata,
  //     transitions `pg_stat_activity.state` back to idle/idle-in-txn, and
  //     refreshes `idle_in_txn_since_ns_`.
  class ScopedStatementActivity {
   public:
    ScopedStatementActivity(Session* session, std::string_view sql_text);
    ~ScopedStatementActivity();

    ScopedStatementActivity(const ScopedStatementActivity&) = delete;
    ScopedStatementActivity& operator=(const ScopedStatementActivity&) = delete;
    ScopedStatementActivity(ScopedStatementActivity&&) = delete;
    ScopedStatementActivity& operator=(ScopedStatementActivity&&) = delete;

   private:
    Session* session_ = nullptr;
  };

  struct PreparedStatement {
    std::string sql;
    std::shared_ptr<const ast::Statement> parsed_ast;
    std::shared_ptr<PlanCacheState> plan_cache;
    std::vector<uint32_t> param_oids;
    std::vector<LogicalType> param_types;
    std::vector<ColumnSchema> columns;
    bool is_empty = false;
    bool returns_rows = false;
    bool is_txn_end = false;
    bool is_rollback_to_savepoint = false;
  };

  struct StreamingQueryState;
  struct SimpleQueryStream;

  struct Portal {
    Portal();
    ~Portal();
    Portal(Portal&&) noexcept;
    Portal& operator=(Portal&&) noexcept;

    Portal(const Portal&) = delete;
    Portal& operator=(const Portal&) = delete;

    std::string stmt_name;
    std::string sql;
    std::shared_ptr<const ast::Statement> parsed_ast;
    std::shared_ptr<PlanCacheState> plan_cache;
    std::vector<LogicalType> param_types;
    std::vector<ColumnSchema> columns;
    std::vector<Value> bound_params;
    bool is_empty = false;
    bool returns_rows = false;
    bool is_txn_end = false;
    bool is_rollback_to_savepoint = false;
    size_t created_at_savepoint_depth = 0;
    bool executed = false;
    std::optional<Status> failed_status;
    std::unique_ptr<StreamingQueryState> stream;
    QueryResult materialized_result;
    size_t row_cursor = 0;
    size_t chunk_cursor = 0;
    size_t row_in_chunk_cursor = 0;

    // Non-spillable tracker accounting for `materialized_result.chunks` while
    // this portal is suspended; released immediately at EOF (`!suspended`), on
    // error/abort, on re-bind, or on `ClosePortal()` / `~Portal()`.
    std::unique_ptr<MemoryTracker> materialized_tracker;

    // Clears all materialized state (results, cursors, and tracked RAM).
    void ResetMaterializedState() noexcept;

    // Releases materialized row/chunk buffers and `materialized_tracker` once
    // the portal reaches EOF while retaining `columns` and `command_tag` for
    // PostgreSQL re-execute semantics (0 rows + `SELECT <N>`).
    void ReleaseMaterializedPayload() noexcept;
  };

  [[nodiscard]] OptimizerContext BuildOptimizerContext(
      const Catalog* catalog, uint64_t snapshot_read_ts) const noexcept;

  [[nodiscard]] static bool IsTxnEndStatement(
      const ast::Statement& stmt) noexcept;
  [[nodiscard]] static bool IsRollbackToSavepointStatement(
      const ast::Statement& stmt) noexcept;
  [[nodiscard]] static bool IsLockFreeAdminSelect(const ast::Statement& stmt);
  [[nodiscard]] static Status CheckReadOnlyReject(const ast::Statement& stmt,
                                                  AccessMode mode);

  [[nodiscard]] Status FailInTxn(Status err);
  [[nodiscard]] Status HandleParseError(Status err);
  [[nodiscard]] bool NeedsSafeSnapshot(const Transaction* txn) const noexcept;
  [[nodiscard]] Status EnsureSafeSnapshot(Transaction* txn);
  [[nodiscard]] MdlExecContext BuildMdlExecContext() const noexcept;
  [[nodiscard]] Status AcquireMdlTargets(
      uint64_t owner_id, const std::vector<MdlLockTarget>& targets);
  [[nodiscard]] Status AcquireStatementMdl(
      uint64_t owner_id, const ast::Statement& stmt, bool force_share = false,
      std::vector<MdlLockTarget>* out_locked = nullptr);
  [[nodiscard]] Status AcquirePostBindDmlSequenceMdl(
      uint64_t owner_id, const BoundStatement& bound,
      std::vector<MdlLockTarget>* out_seq_targets = nullptr);
  [[nodiscard]] Status BeginChainedTxn(TxnCharacteristics chars);
  [[nodiscard]] Result<QueryResult> ExecuteAbortOrRollback(
      bool chain, std::string_view reason);
  [[nodiscard]] Result<QueryResult> ExecuteRollbackToSavepoint(
      std::string_view name);
  [[nodiscard]] QueryResult ApplySessionCharacteristics(
      const ast::SetSessionCharacteristicsStmt& stmt) noexcept;
  [[nodiscard]] Result<QueryResult> ExecuteSetGuc(const ast::SetGucStmt& stmt);
  [[nodiscard]] Result<QueryResult> ExecuteShowGuc(
      const ast::ShowGucStmt& stmt) const;

  [[nodiscard]] Status CheckSessionAliveAndIdleTimeout();
  void RefreshIdleInTxnTimer() noexcept;
  void OnNonQueryProtocolStepEnd() noexcept;
  void SyncApplicationName() noexcept;
  void SyncActivityTxnState() noexcept;
  [[nodiscard]] std::string_view IdleStateName() const noexcept;

  [[nodiscard]] Result<QueryResult> ExecuteStatement(
      const ast::Statement& stmt,
      const std::vector<LogicalType>* param_type_hints = nullptr,
      const ExecContext* exec_ctx = nullptr,
      PlanCacheState* plan_cache = nullptr);
  [[nodiscard]] Result<QueryResult> ExecuteInIdleState(
      const ast::Statement& stmt,
      const std::vector<LogicalType>* param_type_hints,
      const ExecContext* exec_ctx, PlanCacheState* plan_cache);
  [[nodiscard]] Result<QueryResult> ExecuteInActiveTxnState(
      const ast::Statement& stmt,
      const std::vector<LogicalType>* param_type_hints,
      const ExecContext* exec_ctx, PlanCacheState* plan_cache);
  [[nodiscard]] Result<QueryResult> ExecuteInFailedTxnState(
      const ast::Statement& stmt);

  [[nodiscard]] ddl::DdlContext BuildDdlContext(
      Transaction* txn, const ExecContext* exec_ctx) noexcept;
  [[nodiscard]] Result<QueryResult> ExecuteDdl(
      const ast::Statement& stmt, const ExecContext* exec_ctx = nullptr);
  [[nodiscard]] Result<QueryResult> ExecuteDdlInTxn(
      const ast::Statement& stmt, const ExecContext* exec_ctx = nullptr);
  [[nodiscard]] Result<QueryResult> ExecuteAnalyze(const ast::Statement& stmt);
  [[nodiscard]] Result<QueryResult> ExecuteExplain(
      const ast::Statement& stmt, Transaction* active_txn,
      const std::vector<LogicalType>* param_type_hints = nullptr,
      const ExecContext* exec_ctx = nullptr);
  [[nodiscard]] Result<PreparedExecutionPlan> PreparePlanForExecution(
      const ast::Statement& stmt, Transaction* txn,
      const std::vector<LogicalType>* param_type_hints,
      const ExecContext* exec_ctx, PlanCacheState* plan_cache);
  [[nodiscard]] Result<std::unique_ptr<StreamingQueryState>> OpenStreamingQuery(
      const ast::Statement& stmt, std::string_view sql,
      const std::vector<LogicalType>* param_type_hints,
      const std::vector<Value>* bound_params, PlanCacheState* plan_cache,
      bool* out_streamable, QueryResult* out_non_streaming);
  [[nodiscard]] Result<std::string> FinishStreamingState(
      StreamingQueryState* state);
  void AbortStreamingState(StreamingQueryState* state,
                           bool fail_in_txn) noexcept;
  [[nodiscard]] Status CloseOrAbortPortalStream(Portal* portal);
  [[nodiscard]] Status MaterializePortalStream(const std::string& portal_name);
  [[nodiscard]] Status MaterializeSuspendedInTxnPortals(
      const std::string* skip_portal_name = nullptr);
  [[nodiscard]] Status MaterializeSuspendedIdlePortals(
      const std::string* skip_portal_name = nullptr);
  [[nodiscard]] Status CloseAllStreamingPortals(bool abort_txns);
  void BeginStreamingStatementActivity(std::string_view sql_text);
  void EndStreamingStatementActivity() noexcept;

  [[nodiscard]] Result<QueryResult> ExecutePlanInTxn(
      const ast::Statement& stmt, Transaction* txn,
      const std::vector<LogicalType>* param_type_hints = nullptr,
      const ExecContext* exec_ctx = nullptr,
      PlanCacheState* plan_cache = nullptr);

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

  // Transactional session GUCs and default transaction characteristics.
  SessionConfig config_;

  // Per-statement Metadata Lock (MDL) acquisition coordinator.
  MetadataLockPlanner mdl_planner_{nullptr, nullptr};

  // Steady-clock timestamp (ns) when the session last finished work while
  // `txn_state_ != IDLE` (`0` when `IDLE`), used for embedded lazy
  // `idle_in_transaction_session_timeout` enforcement.
  int64_t idle_in_txn_since_ns_ = 0;
  uint64_t activity_txn_id_ = 0;
  std::shared_ptr<SessionActivity> activity_;

  std::unique_ptr<Transaction> active_txn_;
  TxnState txn_state_ = TxnState::IDLE;

  // Per-session `currval()` / `lastval()` sequence cache (persists across
  // transaction boundaries for the lifetime of this connection).
  SessionSequenceState seq_state_;

  ankerl::unordered_dense::map<std::string, PreparedStatement>
      prepared_statements_;
  ankerl::unordered_dense::map<std::string, Portal> portals_;
  std::unique_ptr<SimpleQueryStream> simple_stream_;
  std::chrono::steady_clock::time_point active_portal_exec_started_at_{};
  bool active_portal_exec_armed_ = false;
};

}  // namespace rocksql
