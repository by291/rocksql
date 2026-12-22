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

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"
#include "common/obs/session_activity.hpp"
#include "common/types/timezone.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "notify/notification_broker.hpp"
#include "optimizer/optimizer_context.hpp"
#include "server/copy/copy_executor.hpp"
#include "server/copy/session_copy_coordinator.hpp"
#include "server/plan_cache_manager.hpp"
#include "server/session_config.hpp"
#include "server/session_extended_state.hpp"
#include "server/session_stream_runner.hpp"
#include "server/session_txn.hpp"

namespace rocksql {

struct LogContext;
class Database;
struct BoundStatement;
struct PhysicalPlanNode;
struct PointDirectSink;
struct SessionInitInfo;
struct StreamingQueryState;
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

// Zero-boxing columnar result returned by `Session::ExecuteChunks()`.
// Exposes owned `DataChunk`s (holding `std::shared_ptr<VectorBuffer>`, zero
// `RootMemoryPool*` references) directly without boxing row-major `Value`s.
struct ChunkedQueryResult {
  std::string command_tag;
  std::vector<ColumnSchema> columns;
  std::vector<DataChunk> chunks;
  uint64_t rows_affected = 0;

  // Returns the total logical row count summed across `chunks`.
  [[nodiscard]] uint64_t TotalRowCount() const noexcept {
    uint64_t total = 0;
    for (const DataChunk& chunk : chunks) {
      total += static_cast<uint64_t>(chunk.size());
    }
    return total;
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
  copy::CopyStartInfo copy_start;
  std::vector<ColumnSchema> columns;
  QueryResult non_streaming_result;
};

// Outcome of pulling one bounded result batch from a Simple Query or Portal.
struct StreamBatchStatus {
  bool finished = false;
  bool suspended = false;
  bool empty_query = false;
};

// Protocol-agnostic sink receiving zero-copy `DataChunk` slices and statement
// completion markers during streaming execution.
//
// Implementations:
//   - `wire_detail::PgWireBatchSink` (`src/server/wire/wire_codec.{hpp,cpp}`):
//     encodes PG v3 `'D'`/`'C'`/`'s'` frames directly into a `PacketBuffer`
//     inside `CooperativeScheduler` tasks (zero `io_thread_` CPU, exact 64 KiB / 4096-row
//     yield threshold, zero `Value` boxing).
//   - `RowMaterializingSink` (internal to `src/server/`): appends boxed `Value`
//     rows into `std::vector<std::vector<Value>>` for embedded
//     `Session::ExecutePortal`.
class ResultBatchSink {
 public:
  virtual ~ResultBatchSink() = default;

  // Consumes rows `[start_row, start_row + row_count)` of `chunk`.
  virtual void ConsumeChunkSlice(const DataChunk& chunk, size_t start_row,
                                 size_t row_count, const TimeZoneSpec* tz) = 0;

  // Consumes a single materialized row directly without allocating a
  // `DataChunk` or `StringHeap` (used by the zero-pipeline `PointExecutor`
  // fast path). Default fallback wraps `row` in a 1-row `DataChunk` so
  // custom sinks work automatically.
  virtual void ConsumeSingleRow(std::span<const Value> row,
                                const TimeZoneSpec* tz) {
    std::vector<LogicalType> types;
    types.reserve(row.size());
    for (const Value& v : row) {
      types.push_back(v.Type());
    }
    DataChunk chunk;
    chunk.Initialize(types, /*capacity=*/1);
    for (size_t c = 0; c < row.size(); ++c) {
      chunk.data(c).SetValue(0, row[c]);
    }
    chunk.SetCardinality(1);
    ConsumeChunkSlice(chunk, /*start_row=*/0, /*row_count=*/1, tz);
  }

  // Returns `true` when the sink has accumulated enough rows or encoded bytes
  // to yield the current batch back to the caller.
  [[nodiscard]] virtual bool ShouldYieldBatch() const noexcept { return false; }

  // Maximum additional rows this sink will accept in the current batch before
  // yielding (prevents slicing past bounded wire-batch row caps).
  [[nodiscard]] virtual size_t MaxRowsRemaining() const noexcept {
    return std::numeric_limits<size_t>::max();
  }

  // Framing notifications emitted at batch/statement boundaries.
  virtual void OnPortalSuspended() {}
  virtual void OnCommandComplete(std::string_view command_tag) {
    (void)command_tag;
  }
};

// Fused single-hop result for the first statement of a Simple Query
// (`Session::ExecuteSimpleQueryFirstStep`). Combines
// `BeginSimpleQueryStream` + `StartNextSimpleStatement` + first bounded batch
// push into `first_batch_sink` (for streaming `SELECT`/`RETURNING`) inside ONE
// `CooperativeScheduler` task so single-statement OLTP queries complete in 1 hop instead
// of 3-4 hops.
struct SimpleFirstStepResult {
  bool done = false;
  bool empty_query = false;
  bool is_streaming = false;
  bool has_more_statements = false;
  copy::CopyStartInfo copy_start;
  std::vector<ColumnSchema> columns;
  QueryResult non_streaming_result;
  StreamBatchStatus first_batch;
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
  uint64_t point_plan_executions = 0;
  uint64_t mdl_cache_hits = 0;
};

class Session {
 public:
  // PostgreSQL v3 ReadyForQuery transaction block state.
  using TxnState = SessionTxnController::TxnState;

  explicit Session(Database* db, uint32_t conn_id = 0);
  Session(Database* db, SessionInitInfo init);

  // Aborts any active explicit transaction and catalog overlay before releasing
  // schema locks and unregistering from `Database::session_registry()`.
  ~Session();

  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;
  Session(Session&&) = delete;
  Session& operator=(Session&&) = delete;

  // Per-session `LISTEN / NOTIFY` pub/sub state & delivery mailbox accessors
  // (shared by `PgConnection` for async `'A'` wire delivery and embedded C++
  // callers).
  [[nodiscard]] SessionNotifyState* notify_state() noexcept {
    return notify_state_.get();
  }
  [[nodiscard]] const SessionNotifyState* notify_state() const noexcept {
    return notify_state_.get();
  }
  [[nodiscard]] bool HasPendingNotifications() const noexcept {
    return notify_state_ != nullptr && notify_state_->HasPendingNotifications();
  }
  [[nodiscard]] bool HasActiveSubscriptions() const noexcept {
    return notify_state_ != nullptr && notify_state_->HasActiveSubscriptions();
  }
  [[nodiscard]] std::vector<NotificationEvent> DrainPendingNotifications() {
    return (notify_state_ != nullptr)
               ? notify_state_->DrainPendingNotifications()
               : std::vector<NotificationEvent>{};
  }

  // Parses and executes zero or more semicolon-separated SQL statements.
  // Empty or semicolon-only SQL yields an empty vector without altering
  // transaction state. On any parse or execution error, stops immediately and
  // returns that error Status (transitioning `IN_TXN` -> `FAILED_TXN`).
  [[nodiscard]] Result<std::vector<QueryResult>> Execute(std::string_view sql);

  // Parses and executes zero or more semicolon-separated SQL statements,
  // returning owned `DataChunk`s directly with zero `Value` boxing across
  // `SELECT`, `DML ... RETURNING`, `PointPlan`, `KvDirectPlan`, `SHOW`, and
  // `EXPLAIN`. Shares identical transaction, timeout, logging, and error
  // semantics with `Execute()`.
  [[nodiscard]] Result<std::vector<ChunkedQueryResult>> ExecuteChunks(
      std::string_view sql);

  // Streaming Simple Query API (protocol-agnostic; streams zero-copy
  // `DataChunk` slices into a caller-supplied `ResultBatchSink` for O(chunk)
  // resident memory and non-blocking TCP backpressure):
  [[nodiscard]] Result<SimpleFirstStepResult> ExecuteSimpleQueryFirstStep(
      std::string_view sql, ResultBatchSink& first_batch_sink);
  [[nodiscard]] Status BeginSimpleQueryStream(std::string_view sql);
  [[nodiscard]] Result<SimpleStatementStart> StartNextSimpleStatement();
  [[nodiscard]] Result<StreamBatchStatus> FetchNextSimpleBatch(
      ResultBatchSink& sink);
  void AbortSimpleQueryStream() noexcept;

  // Streaming Extended Query Portal API (streams bounded `DataChunk` slices
  // into `sink` without materializing full result sets in server RAM):
  [[nodiscard]] Result<StreamBatchStatus> ExecutePortalBatch(
      const std::string& portal_name, uint32_t max_rows, bool is_first_batch,
      uint64_t* rows_fetched_this_execute, ResultBatchSink& sink);
  void AbortActivePortalExecute(const std::string& portal_name) noexcept;

  // Streaming PostgreSQL v3 Wire `COPY IN` / `COPY OUT` API (used by
  // `PgConnection` for both Simple Query and Extended Query `STDIN`/`STDOUT`
  // sub-protocols):
  [[nodiscard]] bool IsPreparedStatementCopy(std::string_view stmt_name) const;
  [[nodiscard]] bool IsPortalCopy(std::string_view portal_name) const;
  [[nodiscard]] Result<copy::CopyStartInfo> StartPortalCopy(
      const std::string& portal_name);
  [[nodiscard]] Status FeedCopyInChunk(std::string_view bytes);
  [[nodiscard]] Result<QueryResult> FinishCopyIn();
  void AbortCopyIn(bool fail_in_txn,
                   std::string_view reason = "copy_abort") noexcept;
  [[nodiscard]] Result<bool> PullCopyOutChunk(std::string* out_bytes,
                                              std::string* out_command_tag);
  void AbortCopyOut(bool fail_in_txn) noexcept;
  [[nodiscard]] bool HasActiveCopy() const noexcept {
    return copy_coord_.HasActiveCopy();
  }

  // Extended Query Protocol Operations (protocol-agnostic):
  // `tz` carries this session's effective timezone (never null) so wire and
  // text parameter decoders interpret zone-less `TIMESTAMPTZ` strings without
  // thread-local timezone state.
  using BindParamDecoder = ExtendedQueryRegistry::BindParamDecoder;

  [[nodiscard]] Status Parse(const std::string& stmt_name, std::string_view sql,
                             const std::vector<uint32_t>& param_oids);

  // Binds `portal_name` to `stmt_name` by invoking `decode_fn` with this
  // session's effective `TimeZoneSpec*`, preserving unnamed-portal cleanup and
  // `FAILED_TXN` transitions on decode errors. Wire layers pass
  // `wire_detail::DecodeBindParams` here inside a single `CooperativeScheduler` hop.
  [[nodiscard]] Status BindWithDecoder(const std::string& portal_name,
                                       const std::string& stmt_name,
                                       const BindParamDecoder& decode_fn);

  // Binds `portal_name` to `stmt_name` with pre-typed `Value` parameters.
  [[nodiscard]] Status BindValues(const std::string& portal_name,
                                  const std::string& stmt_name,
                                  std::vector<Value> bound_params);

  // Ergonomic embedded C++ helper decoding SQL text literals via
  // `Value::ParseFromText` (zero wire format codes).
  [[nodiscard]] Status BindText(
      const std::string& portal_name, const std::string& stmt_name,
      const std::vector<std::optional<std::string>>& text_params = {});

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

  // Returns the current number of prepared statements in this session holding
  // resident compiled plan payloads and their estimated aggregate heap bytes.
  [[nodiscard]] size_t CachedPlanCount() const noexcept {
    return extended_reg_.CachedPlanCount();
  }
  [[nodiscard]] uint64_t CachedPlanBytes() const noexcept {
    return extended_reg_.CachedPlanBytes();
  }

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

  [[nodiscard]] TxnState txn_state() const noexcept {
    return txn_ctrl_.txn_state();
  }
  [[nodiscard]] uint32_t conn_id() const noexcept { return conn_id_; }
  [[nodiscard]] uint64_t active_txn_id() const noexcept {
    return txn_ctrl_.active_txn_id();
  }
  [[nodiscard]] Transaction* active_txn() const noexcept {
    return txn_ctrl_.active_txn();
  }
  [[nodiscard]] uint64_t idle_in_txn_timeout_ms() const noexcept {
    return config_.effective().idle_in_txn_timeout_ms;
  }
  [[nodiscard]] std::shared_ptr<SessionActivity> activity() const noexcept {
    return activity_;
  }
  [[nodiscard]] const std::shared_ptr<const TimeZoneSpec>& effective_timezone()
      const noexcept {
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
  [[nodiscard]] SpillCompressionCodec effective_spill_compression()
      const noexcept {
    return config_.effective().spill_compression;
  }
  [[nodiscard]] const OptimizerConfig& effective_optimizer_config()
      const noexcept {
    return config_.effective().optimizer;
  }

  // Returns PostgreSQL v3 ReadyForQuery status byte: 'I', 'T', or 'E'.
  [[nodiscard]] char TransactionStatusChar() const noexcept;

  // Returns the live runtime MLFQ `WorkloadTier` of the currently active
  // Simple Query stream or highest-tier suspended portal stream (defaults to
  // `WorkloadTier::L0_OLTP`). Used to schedule streaming continuation batches
  // at their actual demoted tier.
  [[nodiscard]] WorkloadTier ActiveStreamWorkloadTier() const noexcept;

  // Returns the live runtime MLFQ `WorkloadTier` of the named streaming
  // portal (defaults to `WorkloadTier::L0_OLTP` if absent or non-streaming).
  [[nodiscard]] WorkloadTier PortalWorkloadTier(
      const std::string& portal_name) const noexcept;

  // Returns `true` iff `portal_name` currently owns an active open streaming
  // executor (`portal.stream != nullptr`), including suspended `L0_OLTP`
  // cursors awaiting subsequent `Execute(max_rows > 0)` fetches.
  [[nodiscard]] bool HasActivePortalStream(
      const std::string& portal_name) const noexcept;

 private:
  friend class ExtendedQueryRegistry;
  friend class QueryStreamRunner;
  friend class SessionTxnController;
  friend class TxnStatementScope;
  friend class copy::CopyInSession;
  friend class copy::CopyOutSession;
  friend class copy::SessionCopyCoordinator;

  using StreamingQueryState = rocksql::StreamingQueryState;

  // Builds an effective `ExecContext` by layering this session's activity,
  // registry, sequence state, memory governance, cooperative scheduler, and
  // active execution GUCs onto `base_ctx`.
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

  [[nodiscard]] CatalogView MakeCatalogView(
      Transaction* txn = nullptr) const noexcept;

  [[nodiscard]] OptimizerContext BuildOptimizerContext(
      const CatalogView& catalog, uint64_t snapshot_read_ts) const noexcept;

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
  [[nodiscard]] MdlExecContext BuildMdlExecContext(
      Transaction* viewer_txn = nullptr,
      bool use_latest_committed = false) const noexcept;
  [[nodiscard]] Status AcquireMdlTargets(
      uint64_t owner_id, const std::vector<MdlLockTarget>& targets);
  [[nodiscard]] Status AcquireStatementMdl(
      uint64_t owner_id, const ast::Statement& stmt,
      const MdlExecContext& mdl_ctx, bool force_share = false,
      std::vector<MdlLockTarget>* out_locked = nullptr,
      uint64_t* out_verified_ddl_epoch = nullptr);
  [[nodiscard]] Status AcquireStatementMdl(
      uint64_t owner_id, const ast::Statement& stmt, bool force_share = false,
      std::vector<MdlLockTarget>* out_locked = nullptr,
      uint64_t* out_verified_ddl_epoch = nullptr);
  [[nodiscard]] Status AcquirePostBindDmlSequenceMdl(
      uint64_t owner_id, const BoundStatement& bound,
      std::vector<MdlLockTarget>* out_seq_targets = nullptr);
  [[nodiscard]] QueryResult ApplySessionCharacteristics(
      const ast::SetSessionCharacteristicsStmt& stmt) noexcept;
  [[nodiscard]] Result<QueryResult> ExecuteSetGuc(const ast::SetGucStmt& stmt);
  [[nodiscard]] Result<QueryResult> ExecuteShowGuc(
      const ast::ShowGucStmt& stmt) const;
  [[nodiscard]] Result<QueryResult> ExecuteListenUnlistenNotify(
      const ast::Statement& stmt, bool fail_in_txn);

  [[nodiscard]] Status CheckSessionAliveAndIdleTimeout();
  void RefreshIdleInTxnTimer() noexcept;
  void OnNonQueryProtocolStepEnd() noexcept;
  void SyncApplicationName() noexcept;
  void SyncActivityTxnState() noexcept;
  [[nodiscard]] std::string_view IdleStateName() const noexcept;

  [[nodiscard]] Result<std::vector<QueryResult>> ExecuteSqlBatch(
      std::string_view sql, bool materialize_rows);
  [[nodiscard]] Result<QueryResult> ExecuteStatement(
      const ast::Statement& stmt,
      const std::vector<LogicalType>* param_type_hints = nullptr,
      const ExecContext* exec_ctx = nullptr,
      PlanCacheState* plan_cache = nullptr, bool materialize_rows = true);
  [[nodiscard]] Result<QueryResult> ExecuteInIdleState(
      const ast::Statement& stmt,
      const std::vector<LogicalType>* param_type_hints,
      const ExecContext* exec_ctx, PlanCacheState* plan_cache,
      bool materialize_rows = true);
  [[nodiscard]] Result<QueryResult> ExecuteInActiveTxnState(
      const ast::Statement& stmt,
      const std::vector<LogicalType>* param_type_hints,
      const ExecContext* exec_ctx, PlanCacheState* plan_cache,
      bool materialize_rows = true);
  [[nodiscard]] Result<QueryResult> ExecuteInFailedTxnState(
      const ast::Statement& stmt);

  [[nodiscard]] ddl::DdlContext BuildDdlContext(
      Transaction* txn, const ExecContext* exec_ctx) noexcept;
  [[nodiscard]] Result<QueryResult> ExecuteDdl(
      const ast::Statement& stmt, const ExecContext* exec_ctx = nullptr);
  [[nodiscard]] Result<QueryResult> ExecuteAlterColumnarTier(
      const ast::AlterTableStmt& stmt);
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
      bool* out_streamable, QueryResult* out_non_streaming,
      PointDirectSink* point_direct = nullptr);

  using StreamPullOutcome = QueryStreamRunner::StreamPullOutcome;

  [[nodiscard]] Result<std::string> FinishStreamingState(
      StreamingQueryState* state);
  void AbortStreamingState(StreamingQueryState* state,
                           bool fail_in_txn) noexcept;
  [[nodiscard]] Status MaterializeSuspendedInTxnPortals(
      const std::string* skip_portal_name = nullptr);
  [[nodiscard]] Status MaterializeSuspendedIdlePortals(
      const std::string* skip_portal_name = nullptr);
  void BeginStreamingStatementActivity(std::string_view sql_text);
  void EndStreamingStatementActivity() noexcept;

  [[nodiscard]] Result<QueryResult> ExecutePlanInTxn(
      const ast::Statement& stmt, Transaction* txn,
      const std::vector<LogicalType>* param_type_hints = nullptr,
      const ExecContext* exec_ctx = nullptr,
      PlanCacheState* plan_cache = nullptr, bool materialize_rows = true);

  void FinalizeActiveCopyLifecycle(bool from_simple_stream,
                                   bool reset_simple_stream) noexcept;

  [[nodiscard]] LogContext MakeLogContext(
      uint64_t query_id, const char* tier = nullptr) const noexcept;

  [[nodiscard]] bool NeedsQueryCompleteTiming() const noexcept;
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
  uint64_t active_query_id_ = 0;
  // Statement-start UTC timestamp (PostgreSQL epoch microseconds) captured once
  // when entering `ScopedStatementActivity` / `BeginStreamingStatementActivity`
  // so autocommit `Transaction::start_pg_usecs`, `pg_stat_activity.xact_start`,
  // `query_start`, and `statement_timestamp()` share a single clock read.
  int64_t active_stmt_start_pg_usecs_ = 0;

  // Transactional session GUCs and default transaction characteristics.
  SessionConfig config_;

  // Per-session `currval()` / `lastval()` sequence cache (persists across
  // transaction boundaries for the lifetime of this connection).
  SessionSequenceState seq_state_;

  // Reverse-Order Destruction Sequence (mirrors `~Session()`):
  //   `activity_` -> `notify_state_` -> `txn_ctrl_` -> `extended_reg_` ->
  //   `stream_runner_` -> `copy_coord_`.
  // C++ destroys members in exact reverse order so wire COPY, streaming
  // executors, and portals always release `TxnIterator`s BEFORE `txn_ctrl_`
  // destroys `active_txn_`.
  std::shared_ptr<SessionActivity> activity_;
  std::unique_ptr<SessionNotifyState> notify_state_;
  SessionTxnController txn_ctrl_;
  ExtendedQueryRegistry extended_reg_;
  QueryStreamRunner stream_runner_;

  // Declared LAST so wire COPY sessions always tear down BEFORE
  // `stream_runner_`, `extended_reg_`, and `txn_ctrl_` (`active_txn_`).
  copy::SessionCopyCoordinator copy_coord_;
};

}  // namespace rocksql
