// =============================================================================
// server/session.cpp — Per-Session SQL Execution Facade
// =============================================================================
//
// Implements `Session`'s lifecycle, activity/timeout wrappers, Simple Query
// execution loop, state-machine dispatch, and MVCC plan execution. Related
// collaborator modules live in:
//   - `src/server/session_txn.cpp`             (explicit txn, MDL, savepoints)
//   - `src/server/session_extended_state.cpp`  (PostgreSQL v3 Extended Query)
//   - `src/server/session_stream_runner.cpp`   (streaming & Simple Query runner)
//   - `src/server/copy/session_copy_coordinator.cpp` (wire & file COPY)
//   - `src/server/guc_registry.cpp`            (table-driven GUC SET/SHOW/RESET)
//   - `src/server/metadata_lock_planner.cpp`   (statement & closure MDL locking)
//   - `src/server/plan_cache_manager.cpp`      (Generic/Custom/PSP plan caching)
//   - `src/server/session_utility.cpp`         (DDL, ANALYZE, EXPLAIN)
// =============================================================================

#include "server/session.hpp"
#include "server/guc_registry.hpp"
#include "server/session_internal.hpp"

#include <fmt/format.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "common/base/status.hpp"
#include "common/base/text_utils.hpp"
#include "common/obs/logging.hpp"
#include "common/obs/session_activity.hpp"
#include "execution/exec_context.hpp"
#include "execution/pipeline.hpp"
#include "execution/point_executor.hpp"
#include "optimizer/planner.hpp"
#include "parser/ast.hpp"
#include "parser/parser.hpp"
#include "plan/physical_plan.hpp"
#include "server/database.hpp"
#include "server/kv_direct_planner.hpp"
#include "server/partition_lifecycle_manager.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

bool IsDdlStmt(ast::StmtKind kind) noexcept {
  return kind == ast::StmtKind::CREATE_SCHEMA ||
         kind == ast::StmtKind::DROP_SCHEMA ||
         kind == ast::StmtKind::ALTER_SCHEMA ||
         kind == ast::StmtKind::CREATE_TYPE ||
         kind == ast::StmtKind::DROP_TYPE ||
         kind == ast::StmtKind::CREATE_VIEW ||
         kind == ast::StmtKind::DROP_VIEW ||
         kind == ast::StmtKind::ALTER_VIEW ||
         kind == ast::StmtKind::CREATE_MATERIALIZED_VIEW ||
         kind == ast::StmtKind::ALTER_MATERIALIZED_VIEW ||
         kind == ast::StmtKind::RENAME_MATERIALIZED_VIEW ||
         kind == ast::StmtKind::DROP_MATERIALIZED_VIEW ||
         kind == ast::StmtKind::CREATE_TABLE ||
         kind == ast::StmtKind::CREATE_TABLE_AS ||
         kind == ast::StmtKind::ALTER_TABLE ||
         kind == ast::StmtKind::DROP_TABLE || kind == ast::StmtKind::TRUNCATE ||
         kind == ast::StmtKind::CREATE_INDEX ||
         kind == ast::StmtKind::DROP_INDEX ||
         kind == ast::StmtKind::CREATE_SEQUENCE ||
         kind == ast::StmtKind::ALTER_SEQUENCE ||
         kind == ast::StmtKind::DROP_SEQUENCE ||
         kind == ast::StmtKind::CREATE_STATISTICS ||
         kind == ast::StmtKind::DROP_STATISTICS;
}

}  // namespace

namespace session_detail {

Result<std::unique_ptr<PhysicalPlanNode>> BuildPhysicalPlan(
    const BoundStatement& bound, const OptimizerContext& opt_ctx) {
  auto logical_res = Planner::CreateLogicalPlan(bound);
  if (!logical_res.ok()) {
    return logical_res.status();
  }

  std::unique_ptr<LogicalPlanNode> optimized =
      Planner::OptimizeLogicalPlan(std::move(logical_res).value(), opt_ctx);

  return Planner::CreatePhysicalPlan(*optimized, opt_ctx);
}

Result<std::unique_ptr<PipelineExecutor>> ExecutePhysicalPlanInTxn(
    const PhysicalPlanNode& physical_plan, Transaction* txn, Catalog* catalog,
    bool collect_telemetry, const ExecContext* exec_ctx, double* out_elapsed_ms,
    bool discard_results) {
  ExecContext run_ctx;
  if (exec_ctx != nullptr) {
    run_ctx = *exec_ctx;
  }
  if (run_ctx.config.txn_start_pg_usecs == 0 ||
      run_ctx.config.stmt_start_pg_usecs == 0) {
    const int64_t now_usecs = datetime_utils::CurrentUtcPgUsecs();
    if (run_ctx.config.txn_start_pg_usecs == 0) {
      run_ctx.config.txn_start_pg_usecs =
          (txn != nullptr) ? txn->start_pg_usecs() : now_usecs;
    }
    if (run_ctx.config.stmt_start_pg_usecs == 0) {
      run_ctx.config.stmt_start_pg_usecs = now_usecs;
    }
  }

  auto exec_res = PipelineBuilder::BuildExecutor(physical_plan, txn, catalog,
                                                 collect_telemetry, &run_ctx,
                                                 discard_results);
  if (!exec_res.ok()) {
    return exec_res.status();
  }
  std::unique_ptr<PipelineExecutor> exec = std::move(exec_res).value();

  const auto t0 = (out_elapsed_ms != nullptr)
                      ? std::chrono::steady_clock::now()
                      : std::chrono::steady_clock::time_point{};
  Status exec_st = exec->Execute();
  const auto t1 = (out_elapsed_ms != nullptr)
                      ? std::chrono::steady_clock::now()
                      : std::chrono::steady_clock::time_point{};
  if (!exec_st.ok()) {
    txn->RollbackStatement();
    return exec_st;
  }

  if (out_elapsed_ms != nullptr) {
    *out_elapsed_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
  }

  // Promote buffered statement writes into committed state so subsequent
  // statements in an explicit transaction observe their own writes while
  // leaving `txn` open until `COMMIT` / `ROLLBACK`.
  if (Status st = txn->CommitStatement(); !st.ok()) {
    txn->RollbackStatement();
    return st;
  }
  return exec;
}

}  // namespace session_detail

Session::ScopedStatementActivity::ScopedStatementActivity(
    Session* session, std::string_view sql_text)
    : session_(session) {
  if (session_ != nullptr && session_->activity_ != nullptr) {
    // Capture one UTC statement-start timestamp and share it with
    // `UpdateStateAndQuery`, autocommit `Transaction::Begin`,
    // `OnTransactionStart`, and `ExecContext::stmt_start_pg_usecs`.
    const int64_t now_pg_usecs = CurrentPgTimestampUsecs();
    session_->active_stmt_start_pg_usecs_ = now_pg_usecs;
    // Arm `statement_timeout` and `query_active_` BEFORE publishing `"active"`
    // + `query` so any concurrent observer seeing `"active"` in
    // `pg_stat_activity` finds `query_active_ == true`.
    session_->activity_->BeginStatementExecution(
        session_->config_.effective().statement_timeout_ms);
    session_->activity_->UpdateStateAndQuery("active", sql_text,
                                             /*update_query_start=*/true,
                                             now_pg_usecs);
  }
}

Session::ScopedStatementActivity::~ScopedStatementActivity() {
  if (session_ == nullptr || session_->activity_ == nullptr) {
    return;
  }

  session_->active_stmt_start_pg_usecs_ = 0;
  session_->activity_->EndStatementExecution();
  session_->SyncActivityTxnState();
  session_->activity_->UpdateStateAndQuery(session_->IdleStateName(),
                                           std::nullopt,
                                           /*update_query_start=*/false);
  session_->RefreshIdleInTxnTimer();
}

Session::Session(Database* db, uint32_t conn_id)
    : Session(db, SessionInitInfo{
                      conn_id,
                      /*secret_key=*/0,
                      "rocksql",
                      "rocksql",
                      {},
                      {},
                  }) {}

Session::Session(Database* db, SessionInitInfo init)
    : db_(db),
      conn_id_(init.conn_id),
      txn_ctrl_((db != nullptr) ? db->catalog() : nullptr,
                (db != nullptr && db->txn_manager() != nullptr)
                    ? db->txn_manager()->lock_manager()
                    : nullptr),
      extended_reg_(this),
      stream_runner_(this) {
  if (db_ != nullptr && conn_id_ == 0 && db_->session_registry() != nullptr) {
    conn_id_ = db_->session_registry()->AllocateEmbeddedPid();
  }

  config_.Initialize((db_ != nullptr) ? &db_->config() : nullptr,
                     init.application_name, init.timezone);

  activity_ = std::make_shared<SessionActivity>(
      conn_id_, init.secret_key, std::move(init.user), std::move(init.database),
      std::move(init.application_name), std::move(init.client_addr));
  if (db_ != nullptr && db_->session_registry() != nullptr) {
    db_->session_registry()->Register(activity_);
  }
  notify_state_ = std::make_unique<SessionNotifyState>(
      conn_id_, (db_ != nullptr) ? db_->notification_broker() : nullptr);
}

CatalogView Session::MakeCatalogView(Transaction* txn) const noexcept {
  return CatalogView(db_ != nullptr ? db_->catalog() : nullptr, txn,
                     config_.effective().search_path);
}

OptimizerContext Session::BuildOptimizerContext(
    const CatalogView& catalog, uint64_t snapshot_read_ts) const noexcept {
  return PlanCacheManager::BuildOptimizerContext(catalog, config_,
                                                 snapshot_read_ts);
}

ExecContext Session::BuildExecContext(const ExecContext* base_ctx,
                                      bool allow_parallel) noexcept {
  const SessionGucs& eff = config_.effective();

  ExecContext effective_ctx;
  if (base_ctx != nullptr) {
    effective_ctx = *base_ctx;
  }

  if (effective_ctx.services.catalog == nullptr && db_ != nullptr) {
    effective_ctx.services.catalog = db_->catalog();
  }
  if (effective_ctx.services.columnar_manager == nullptr && db_ != nullptr) {
    effective_ctx.services.columnar_manager = db_->columnar_manager();
  }
  if (effective_ctx.services.vector_index_manager == nullptr &&
      db_ != nullptr) {
    effective_ctx.services.vector_index_manager = db_->vector_index_manager();
  }
  if (effective_ctx.services.text_index_manager == nullptr && db_ != nullptr) {
    effective_ctx.services.text_index_manager = db_->text_index_manager();
  }
  if (effective_ctx.services.graph_index_manager == nullptr && db_ != nullptr) {
    effective_ctx.services.graph_index_manager = db_->graph_index_manager();
  }
  if (effective_ctx.services.spatial_index_manager == nullptr &&
      db_ != nullptr) {
    effective_ctx.services.spatial_index_manager = db_->spatial_index_manager();
  }
  if (effective_ctx.services.activity == nullptr) {
    effective_ctx.services.activity = activity_.get();
  }
  if (effective_ctx.services.session_registry == nullptr && db_ != nullptr) {
    effective_ctx.services.session_registry = db_->session_registry();
  }
  if (effective_ctx.services.seq_state == nullptr) {
    effective_ctx.services.seq_state = &seq_state_;
  }
  if (effective_ctx.services.notify_state == nullptr) {
    effective_ctx.services.notify_state = notify_state_.get();
  }
  if (effective_ctx.services.cagg_refresh_provider == nullptr &&
      db_ != nullptr) {
    effective_ctx.services.cagg_refresh_provider =
        db_->continuous_agg_manager();
  }
  if (effective_ctx.services.kv_store == nullptr && db_ != nullptr) {
    effective_ctx.services.kv_store = db_->kv();
  }
  if (!effective_ctx.config.kv_sync_wal.has_value()) {
    effective_ctx.config.kv_sync_wal = eff.kv_sync_wal;
  }
  if (effective_ctx.services.memory_pool == nullptr && db_ != nullptr) {
    effective_ctx.services.memory_pool = db_->memory_pool();
  }
  if (effective_ctx.services.spill_engine == nullptr && db_ != nullptr) {
    effective_ctx.services.spill_engine = db_->spill_engine();
  }
  if (effective_ctx.config.spill_dir.empty() &&
      effective_ctx.config.immutable_spill_dir == nullptr && db_ != nullptr &&
      !db_->spill_dir().empty()) {
    effective_ctx.config.immutable_spill_dir = &db_->spill_dir();
  }
  if (effective_ctx.services.scheduler == nullptr && db_ != nullptr) {
    effective_ctx.services.scheduler = db_->scheduler();
  }
  effective_ctx.config.max_parallel_workers =
      allow_parallel ? eff.optimizer.max_parallel_workers : 0;

  effective_ctx.config.timezone = eff.timezone_spec;
  effective_ctx.config.search_path = eff.search_path_snapshot;
  effective_ctx.config.lock_timeout_ms = eff.lock_timeout_ms;
  effective_ctx.config.work_mem_bytes = eff.optimizer.work_mem_bytes;
  effective_ctx.config.max_gapfill_buckets = eff.max_gapfill_buckets;
  effective_ctx.config.in_explicit_txn =
      (txn_ctrl_.txn_state() == TxnState::IN_TXN);
  const Transaction* active = active_txn();
  effective_ctx.config.is_read_only_txn =
      (active != nullptr)
          ? (active->access_mode() == AccessMode::READ_ONLY)
          : (config_.default_txn_chars().access_mode == AccessMode::READ_ONLY);
  effective_ctx.config.outer_txn_id =
      (active != nullptr) ? active->txn_id() : 0;
  effective_ctx.config.enable_runtime_filter =
      eff.optimizer.toggles.enable_runtime_filter;
  effective_ctx.config.enable_aqe = eff.enable_aqe;
  effective_ctx.config.spill_compression = eff.spill_compression;
  effective_ctx.config.min_parallel_rows = eff.optimizer.cost.min_parallel_rows;
  effective_ctx.config.enable_hashjoin = eff.optimizer.toggles.enable_hashjoin;
  effective_ctx.config.enable_seqscan = eff.optimizer.toggles.enable_seqscan;
  effective_ctx.config.hnsw_ef_search = eff.hnsw_ef_search;
  effective_ctx.config.hnsw_iterative_scan = eff.hnsw_iterative_scan;
  effective_ctx.config.hnsw_max_scan_tuples = eff.hnsw_max_scan_tuples;
  effective_ctx.config.hnsw_catchup_timeout_ms = eff.hnsw_catchup_timeout_ms;
  effective_ctx.config.hnsw_rerank_factor = eff.hnsw_rerank_factor;
  effective_ctx.config.bm25_catchup_timeout_ms = eff.bm25_catchup_timeout_ms;
  effective_ctx.config.trigram_catchup_timeout_ms =
      eff.trigram_catchup_timeout_ms;
  effective_ctx.config.graph_sync_wait_timeout_ms =
      eff.graph_sync_wait_timeout_ms;
  effective_ctx.config.graph_max_hops = eff.graph_max_hops;
  effective_ctx.config.graph_max_visited_nodes = eff.graph_max_visited_nodes;
  effective_ctx.config.spatial_catchup_timeout_ms =
      eff.spatial_catchup_timeout_ms;
  effective_ctx.config.spatial_knn_batch_size = eff.spatial_knn_batch_size;
  effective_ctx.config.pax_direct_write_min_rows =
      eff.pax_direct_write_min_rows;
  if (base_ctx == nullptr && db_ != nullptr) {
    effective_ctx.config.analyze_sampling_threshold_bytes =
        db_->config().analyze_sampling_threshold_bytes;
  }

  // Inject Stage 1C autonomous on-demand partition creation callback via
  // `ExecCallbacks` (preserving the strict `execution -> server/ddl` compile
  // firewall). Stores only database-lifetime `PartitionLifecycleManager*` +
  // session PID (never `Session*`) with zero heap allocation on every query.
  if (!effective_ctx.callbacks.HasEnsureAutoPartition() && db_ != nullptr &&
      db_->partition_lifecycle_manager() != nullptr) {
    effective_ctx.callbacks.ensure_auto_partition_fn =
        [](void* ctx, uint32_t parent_table_id, std::span<const Value> key_vals,
           Transaction* caller_txn, uint32_t session_pid,
           uint64_t lock_timeout_ms,
           SessionActivity* activity) -> Result<uint32_t> {
      return static_cast<PartitionLifecycleManager*>(ctx)
          ->EnsureAutoPartitionForRow(parent_table_id, key_vals, caller_txn,
                                      session_pid, lock_timeout_ms, activity);
    };
    effective_ctx.callbacks.ensure_auto_partition_ctx =
        db_->partition_lifecycle_manager();
    effective_ctx.callbacks.ensure_auto_partition_session_pid =
        (effective_ctx.services.activity != nullptr)
            ? effective_ctx.services.activity->pid()
            : 0u;
  }
  return effective_ctx;
}

namespace session_detail {

const PhysicalPlanNode* UnwrapCteAnchorPlan(
    const PhysicalPlanNode* plan) noexcept {
  const PhysicalPlanNode* effective = plan;
  while (effective != nullptr &&
         effective->kind == PhysicalPlanKind::CTE_ANCHOR &&
         effective->children.size() >= 2 && effective->children[1] != nullptr) {
    effective = effective->children[1].get();
  }
  return effective;
}

std::string FormatPlanCommandTag(const PhysicalPlanNode* root,
                                 BoundStmtKind bound_kind,
                                 uint64_t rows_affected, uint64_t row_count) {
  const PhysicalPlanNode* effective = UnwrapCteAnchorPlan(root);

  if ((effective != nullptr && effective->kind == PhysicalPlanKind::INSERT) ||
      bound_kind == BoundStmtKind::INSERT) {
    return fmt::format("INSERT 0 {}", rows_affected);
  }
  if ((effective != nullptr && effective->kind == PhysicalPlanKind::UPDATE) ||
      bound_kind == BoundStmtKind::UPDATE) {
    return fmt::format("UPDATE {}", rows_affected);
  }
  if ((effective != nullptr && effective->kind == PhysicalPlanKind::DELETE) ||
      bound_kind == BoundStmtKind::DELETE) {
    return fmt::format("DELETE {}", rows_affected);
  }
  return fmt::format("SELECT {}", row_count);
}

}  // namespace session_detail

MdlExecContext Session::BuildMdlExecContext(
    Transaction* viewer_txn, bool use_latest_committed) const noexcept {
  return txn_ctrl_.BuildMdlExecContext(*this, viewer_txn, use_latest_committed);
}

Status Session::AcquireMdlTargets(uint64_t owner_id,
                                  const std::vector<MdlLockTarget>& targets) {
  return txn_ctrl_.AcquireMdlTargets(*this, owner_id, targets);
}

Status Session::AcquireStatementMdl(uint64_t owner_id,
                                    const ast::Statement& stmt,
                                    const MdlExecContext& mdl_ctx,
                                    bool force_share,
                                    std::vector<MdlLockTarget>* out_locked,
                                    uint64_t* out_verified_ddl_epoch) {
  return txn_ctrl_.AcquireStatementMdl(*this, owner_id, stmt, mdl_ctx,
                                       force_share, out_locked,
                                       out_verified_ddl_epoch);
}

Status Session::AcquireStatementMdl(uint64_t owner_id,
                                    const ast::Statement& stmt,
                                    bool force_share,
                                    std::vector<MdlLockTarget>* out_locked,
                                    uint64_t* out_verified_ddl_epoch) {
  return txn_ctrl_.AcquireStatementMdl(*this, owner_id, stmt, force_share,
                                       out_locked, out_verified_ddl_epoch);
}

Status Session::AcquirePostBindDmlSequenceMdl(
    uint64_t owner_id, const BoundStatement& bound,
    std::vector<MdlLockTarget>* out_seq_targets) {
  return txn_ctrl_.AcquirePostBindDmlSequenceMdl(*this, owner_id, bound,
                                                 out_seq_targets);
}

Result<PreparedExecutionPlan> Session::PreparePlanForExecution(
    const ast::Statement& stmt, Transaction* txn,
    const std::vector<LogicalType>* param_type_hints,
    const ExecContext* exec_ctx, PlanCacheState* plan_cache) {
  return PlanCacheManager::PreparePlan(
      db_->catalog(), txn_ctrl_.mdl_planner(), BuildMdlExecContext(txn),
      config_, stmt, txn, param_type_hints, exec_ctx, plan_cache);
}

void Session::SyncApplicationName() noexcept {
  if (activity_ != nullptr) {
    activity_->SetApplicationName(config_.effective().application_name);
  }
}

QueryResult Session::ApplySessionCharacteristics(
    const ast::SetSessionCharacteristicsStmt& stmt) noexcept {
  TxnCharacteristics& chars = config_.mutable_default_txn_chars();
  if (stmt.isolation_level.has_value()) {
    chars.isolation_level = *stmt.isolation_level;
  }
  if (stmt.access_mode.has_value()) {
    chars.access_mode = *stmt.access_mode;
  }
  if (stmt.deferrable.has_value()) {
    chars.deferrable = *stmt.deferrable;
  }
  return QueryResult{.command_tag = "SET"};
}

Result<QueryResult> Session::ExecuteSetGuc(const ast::SetGucStmt& stmt) {
  GucSetContext ctx;
  ctx.config = &config_;
  ctx.db_config = (db_ != nullptr) ? &db_->config() : nullptr;
  ctx.runtime_config = (db_ != nullptr) ? db_->runtime_config() : nullptr;
  ctx.in_active_txn = (txn_ctrl_.txn_state() == TxnState::IN_TXN);
  ctx.on_application_name_changed = [this](std::string_view app_name) {
    if (activity_ != nullptr) {
      activity_->SetApplicationName(std::string(app_name));
    }
  };

  auto tag_res = GucRegistry::Instance().ExecuteSet(stmt, ctx);
  if (!tag_res.ok()) {
    return tag_res.status();
  }
  return QueryResult{.command_tag = std::move(tag_res).value()};
}

Result<QueryResult> Session::ExecuteShowGuc(
    const ast::ShowGucStmt& stmt) const {
  GucShowContext ctx;
  ctx.config = &config_;
  ctx.db_config = (db_ != nullptr) ? &db_->config() : nullptr;
  ctx.active_txn = txn_ctrl_.active_txn();
  ctx.in_active_txn = (txn_ctrl_.txn_state() == TxnState::IN_TXN);
  if (db_ != nullptr) {
    ctx.runtime_config = db_->runtime_config();
    if (db_->scheduler() != nullptr) {
      const CooperativeSchedulerStats sched_stats =
          db_->scheduler()->GetStats();
      ctx.resolved_worker_threads = sched_stats.compute_cores;
      ctx.resolved_olap_max_cores = sched_stats.olap_max_cores;
    }
  }

  auto val_res = GucRegistry::Instance().ExecuteShow(stmt.name, ctx);
  if (!val_res.ok()) {
    return val_res.status();
  }

  QueryResult res;
  res.command_tag = "SHOW";
  res.columns.push_back(ColumnSchema{stmt.name, LogicalType{TypeId::TEXT}});
  const std::string show_value = std::move(val_res).value();
  const std::string_view value_view = show_value;
  res.chunks = session_detail::BuildSingleColumnTextChunks(
      std::span<const std::string_view>(&value_view, 1));
  return res;
}

Session::~Session() {
  // Always abort & destroy any uncommitted catalog overlay BEFORE
  // `TxnManager::Abort()` releases MDL/row locks in `LockManager`, unregister
  // from `NotificationBroker`, and unregister from `SessionRegistry` ONLY AFTER
  // locks are released cleanly.
  txn_ctrl_.AbortAndResetExplicitTxn(this, "disconnect");
  if (notify_state_ != nullptr) {
    notify_state_->Shutdown();
  }
  if (db_ != nullptr && db_->session_registry() != nullptr &&
      activity_ != nullptr) {
    db_->session_registry()->Unregister(activity_->pid());
  }
}

LogContext Session::MakeLogContext(uint64_t query_id,
                                   const char* tier) const noexcept {
  return LogContext{
      .conn_id = conn_id_,
      .txn_id = txn_ctrl_.active_txn_id(),
      .query_id = query_id,
      .workload_tier = tier,
  };
}

bool Session::NeedsQueryCompleteTiming() const noexcept {
  const int64_t threshold_ms =
      config_.effective().log_min_duration_statement_ms;
  return (threshold_ms >= 0 && ShouldLog(LogComp::SQL, LogLevel::WARN)) ||
         ShouldLog(LogComp::SQL, LogLevel::DEBUG);
}

bool Session::ShouldLogQueryComplete(double elapsed_ms) const noexcept {
  const int64_t threshold_ms =
      config_.effective().log_min_duration_statement_ms;
  const bool is_slow =
      (threshold_ms >= 0 && elapsed_ms >= static_cast<double>(threshold_ms));
  return (is_slow && ShouldLog(LogComp::SQL, LogLevel::WARN)) ||
         ShouldLog(LogComp::SQL, LogLevel::DEBUG);
}

void Session::LogQueryComplete(std::string_view protocol, std::string_view sql,
                               uint64_t txn_id, std::string_view tag,
                               uint64_t rows, double elapsed_ms) const {
  const int64_t threshold_ms =
      config_.effective().log_min_duration_statement_ms;
  const bool is_slow =
      (threshold_ms >= 0 && elapsed_ms >= static_cast<double>(threshold_ms));
  const bool need_debug = ShouldLog(LogComp::SQL, LogLevel::DEBUG);
  const bool need_slow = is_slow && ShouldLog(LogComp::SQL, LogLevel::WARN);

  // Skip SQL string sanitization completely on fast queries in INFO mode.
  if (!need_slow && !need_debug) {
    return;
  }

  if (need_debug) {
    RSQL_LOG(SQL, DEBUG, "query_complete", KV("protocol", protocol),
             KV("conn_id", conn_id_), KV("txn_id", txn_id), KV("tag", tag),
             KV("rows", rows), KV("elapsed_ms", LogFixed2{elapsed_ms}),
             KV("sql", LogSql{sql}));
  }

  if (need_slow) {
    RSQL_LOG(SQL, WARN, "slow_query", KV("protocol", protocol),
             KV("conn_id", conn_id_), KV("txn_id", txn_id), KV("tag", tag),
             KV("rows", rows), KV("elapsed_ms", LogFixed2{elapsed_ms}),
             KV("threshold_ms", threshold_ms), KV("sql", LogSql{sql}));
  }
}

void Session::LogQueryError(std::string_view protocol, std::string_view sql,
                            uint64_t txn_id, const Status& err,
                            double elapsed_ms) const {
  // Route severity through the single exhaustive `SqlStateLogLevel()` policy so
  // operational/resource/contention errors surface at `WARN` under default
  // `INFO`, internal invariants emit `ERROR`, and client syntax/constraint
  // errors stay at `DEBUG`.
  const SqlState state = err.sql_state();
  const LogLevel level = SqlStateLogLevel(state);

  RSQL_LOG_LEVEL(SQL, level, "query_error", KV("protocol", protocol),
                 KV("conn_id", conn_id_), KV("txn_id", txn_id),
                 KV("sqlstate", state), KV("elapsed_ms", LogFixed2{elapsed_ms}),
                 KV("msg", err.message()), KV("sql", LogSql{sql}));
}

char Session::TransactionStatusChar() const noexcept {
  return txn_ctrl_.TransactionStatusChar();
}

bool Session::IsTxnEndStatement(const ast::Statement& stmt) noexcept {
  return SessionTxnController::IsTxnEndStatement(stmt);
}

bool Session::IsRollbackToSavepointStatement(
    const ast::Statement& stmt) noexcept {
  return SessionTxnController::IsRollbackToSavepointStatement(stmt);
}

bool Session::IsLockFreeAdminSelect(const ast::Statement& stmt) {
  return SessionTxnController::IsLockFreeAdminSelect(stmt);
}

Status Session::CheckReadOnlyReject(const ast::Statement& stmt,
                                    AccessMode mode) {
  return SessionTxnController::CheckReadOnlyReject(stmt, mode);
}

Status Session::FailInTxn(Status err) {
  return txn_ctrl_.FailInTxn(std::move(err));
}

Status Session::HandleParseError(Status err) {
  return txn_ctrl_.HandleParseError(std::move(err));
}

bool Session::NeedsSafeSnapshot(const Transaction* txn) const noexcept {
  return txn_ctrl_.NeedsSafeSnapshot(*this, txn);
}

Status Session::EnsureSafeSnapshot(Transaction* txn) {
  return txn_ctrl_.EnsureSafeSnapshot(*this, txn);
}

void Session::SyncActivityTxnState() noexcept {
  txn_ctrl_.SyncActivityTxnState(this);
}

std::string_view Session::IdleStateName() const noexcept {
  return txn_ctrl_.IdleStateName();
}

void Session::RefreshIdleInTxnTimer() noexcept {
  txn_ctrl_.RefreshIdleInTxnTimer();
}

void Session::OnNonQueryProtocolStepEnd() noexcept {
  txn_ctrl_.OnNonQueryProtocolStepEnd(this);
}

void Session::OnIdleInTransactionTimeout() {
  txn_ctrl_.OnIdleInTransactionTimeout(this);
}

void Session::AbortForTermination() {
  txn_ctrl_.AbortForTermination(this);
}

Status Session::CheckSessionAliveAndIdleTimeout() {
  return txn_ctrl_.CheckSessionAliveAndIdleTimeout(this);
}

void Session::BeginStreamingStatementActivity(std::string_view sql_text) {
  if (activity_ != nullptr) {
    // Capture one UTC statement-start timestamp so `UpdateStateAndQuery`,
    // autocommit `Transaction::Begin`, `OnTransactionStart`, and
    // `ExecContext::stmt_start_pg_usecs` reuse the same clock read.
    const int64_t now_pg_usecs = CurrentPgTimestampUsecs();
    active_stmt_start_pg_usecs_ = now_pg_usecs;
    activity_->BeginStatementExecution(
        config_.effective().statement_timeout_ms);
    activity_->UpdateStateAndQuery("active", sql_text,
                                   /*update_query_start=*/true, now_pg_usecs);
  }
}

void Session::EndStreamingStatementActivity() noexcept {
  active_stmt_start_pg_usecs_ = 0;
  if (activity_ != nullptr) {
    activity_->EndStatementExecution();
    SyncActivityTxnState();
    activity_->UpdateStateAndQuery(IdleStateName(), std::nullopt,
                                   /*update_query_start=*/false);
  }
  RefreshIdleInTxnTimer();
}

void Session::FinalizeActiveCopyLifecycle(bool from_simple_stream,
                                          bool reset_simple_stream) noexcept {
  if (from_simple_stream) {
    stream_runner_.FinalizeSimpleStreamCopyLifecycle(reset_simple_stream);
  } else {
    extended_reg_.DisarmPortalExecActivityIfArmed();
  }
}

// -----------------------------------------------------------------------------
// Extended Query Facade Delegations (`ExtendedQueryRegistry`)
// -----------------------------------------------------------------------------

Status Session::Parse(const std::string& stmt_name, std::string_view sql,
                      const std::vector<uint32_t>& param_oids) {
  return extended_reg_.Parse(stmt_name, sql, param_oids);
}

Status Session::BindWithDecoder(const std::string& portal_name,
                                const std::string& stmt_name,
                                const BindParamDecoder& decode_fn) {
  return extended_reg_.BindWithDecoder(portal_name, stmt_name, decode_fn);
}

Status Session::BindValues(const std::string& portal_name,
                           const std::string& stmt_name,
                           std::vector<Value> bound_params) {
  return extended_reg_.BindValues(portal_name, stmt_name,
                                  std::move(bound_params));
}

Status Session::BindText(
    const std::string& portal_name, const std::string& stmt_name,
    const std::vector<std::optional<std::string>>& text_params) {
  return extended_reg_.BindText(portal_name, stmt_name, text_params);
}

Result<StatementDescription> Session::DescribeStatement(
    const std::string& stmt_name) {
  return extended_reg_.DescribeStatement(stmt_name);
}

Result<StatementDescription> Session::DescribePortal(
    const std::string& portal_name) {
  return extended_reg_.DescribePortal(portal_name);
}

Result<PortalExecuteResult> Session::ExecutePortal(
    const std::string& portal_name, uint32_t max_rows) {
  return extended_reg_.ExecutePortal(portal_name, max_rows);
}

Result<StreamBatchStatus> Session::ExecutePortalBatch(
    const std::string& portal_name, uint32_t max_rows, bool is_first_batch,
    uint64_t* rows_fetched_this_execute, ResultBatchSink& sink) {
  return extended_reg_.ExecutePortalBatch(portal_name, max_rows, is_first_batch,
                                          rows_fetched_this_execute, sink);
}

void Session::AbortActivePortalExecute(
    const std::string& portal_name) noexcept {
  extended_reg_.AbortActivePortalExecute(portal_name);
}

Status Session::CloseStatement(const std::string& stmt_name) {
  return extended_reg_.CloseStatement(stmt_name);
}

Status Session::ClosePortal(const std::string& portal_name) {
  return extended_reg_.ClosePortal(portal_name);
}

std::optional<PreparedStatementStats> Session::GetPreparedStatementStats(
    const std::string& stmt_name) const {
  return extended_reg_.GetPreparedStatementStats(stmt_name);
}

void Session::OnProtocolError() noexcept {
  extended_reg_.OnProtocolError();
}

void Session::Sync() {
  extended_reg_.Sync();
}

bool Session::IsPreparedStatementCopy(std::string_view stmt_name) const {
  return extended_reg_.IsPreparedStatementCopy(stmt_name);
}

bool Session::IsPortalCopy(std::string_view portal_name) const {
  return extended_reg_.IsPortalCopy(portal_name);
}

Result<copy::CopyStartInfo> Session::StartPortalCopy(
    const std::string& portal_name) {
  return copy_coord_.StartPortalCopy(this, portal_name);
}

WorkloadTier Session::PortalWorkloadTier(
    const std::string& portal_name) const noexcept {
  return extended_reg_.PortalWorkloadTier(portal_name);
}

bool Session::HasActivePortalStream(
    const std::string& portal_name) const noexcept {
  return extended_reg_.HasActivePortalStream(portal_name);
}

Status Session::MaterializeSuspendedInTxnPortals(
    const std::string* skip_portal_name) {
  return extended_reg_.MaterializeSuspendedInTxnPortals(skip_portal_name);
}

Status Session::MaterializeSuspendedIdlePortals(
    const std::string* skip_portal_name) {
  return extended_reg_.MaterializeSuspendedIdlePortals(skip_portal_name);
}

// -----------------------------------------------------------------------------
// Streaming Query Facade Delegations (`QueryStreamRunner`)
// -----------------------------------------------------------------------------

Result<SimpleFirstStepResult> Session::ExecuteSimpleQueryFirstStep(
    std::string_view sql, ResultBatchSink& first_batch_sink) {
  return stream_runner_.ExecuteSimpleQueryFirstStep(sql, first_batch_sink);
}

Status Session::BeginSimpleQueryStream(std::string_view sql) {
  return stream_runner_.BeginSimpleQueryStream(sql);
}

Result<SimpleStatementStart> Session::StartNextSimpleStatement() {
  return stream_runner_.StartNextSimpleStatement();
}

Result<StreamBatchStatus> Session::FetchNextSimpleBatch(ResultBatchSink& sink) {
  return stream_runner_.FetchNextSimpleBatch(sink);
}

void Session::AbortSimpleQueryStream() noexcept {
  stream_runner_.AbortSimpleQueryStream();
}

WorkloadTier Session::ActiveStreamWorkloadTier() const noexcept {
  return stream_runner_.ActiveStreamWorkloadTier();
}

Result<std::unique_ptr<StreamingQueryState>> Session::OpenStreamingQuery(
    const ast::Statement& stmt, std::string_view sql,
    const std::vector<LogicalType>* param_type_hints,
    const std::vector<Value>* bound_params, PlanCacheState* plan_cache,
    bool* out_streamable, QueryResult* out_non_streaming,
    PointDirectSink* point_direct) {
  return stream_runner_.OpenStreamingQuery(
      stmt, sql, param_type_hints, bound_params, plan_cache, out_streamable,
      out_non_streaming, point_direct);
}

Result<std::string> Session::FinishStreamingState(StreamingQueryState* state) {
  return stream_runner_.FinishStreamingState(state);
}

void Session::AbortStreamingState(StreamingQueryState* state,
                                  bool fail_in_txn) noexcept {
  stream_runner_.AbortStreamingState(state, fail_in_txn);
}

Result<QueryResult> Session::ExecuteListenUnlistenNotify(
    const ast::Statement& stmt, bool fail_in_txn) {
  auto wrap_err = [&](Status st) -> Status {
    return fail_in_txn ? FailInTxn(std::move(st)) : st;
  };

  if (stmt.kind == ast::StmtKind::LISTEN) {
    const auto& listen_stmt = static_cast<const ast::ListenStmt&>(stmt);
    if (Status st = ValidateNotifyChannel(listen_stmt.channel); !st.ok()) {
      return wrap_err(std::move(st));
    }
    if (notify_state_ != nullptr) {
      notify_state_->StageOrApplyListen(listen_stmt.channel);
    }
    return QueryResult{.command_tag = "LISTEN"};
  }

  if (stmt.kind == ast::StmtKind::UNLISTEN) {
    const auto& unlisten_stmt = static_cast<const ast::UnlistenStmt&>(stmt);
    if (!unlisten_stmt.unlisten_all) {
      if (Status st = ValidateNotifyChannel(unlisten_stmt.channel); !st.ok()) {
        return wrap_err(std::move(st));
      }
    }
    if (notify_state_ != nullptr) {
      notify_state_->StageOrApplyUnlisten(unlisten_stmt.channel,
                                          unlisten_stmt.unlisten_all);
    }
    return QueryResult{.command_tag = "UNLISTEN"};
  }

  const auto& notify_stmt = static_cast<const ast::NotifyStmt&>(stmt);
  if (Status st = ValidateNotifyChannel(notify_stmt.channel); !st.ok()) {
    return wrap_err(std::move(st));
  }
  if (Status st = ValidateNotifyPayload(notify_stmt.payload); !st.ok()) {
    return wrap_err(std::move(st));
  }
  if (notify_state_ != nullptr) {
    notify_state_->StageOrApplyNotify(notify_stmt.channel, notify_stmt.payload);
  }
  return QueryResult{.command_tag = "NOTIFY"};
}

Status Session::FeedCopyInChunk(std::string_view bytes) {
  return copy_coord_.FeedCopyInChunk(this, bytes);
}

Result<QueryResult> Session::FinishCopyIn() {
  return copy_coord_.FinishCopyIn(this);
}

void Session::AbortCopyIn(bool fail_in_txn, std::string_view reason) noexcept {
  copy_coord_.AbortCopyIn(this, fail_in_txn, reason);
}

Result<bool> Session::PullCopyOutChunk(std::string* out_bytes,
                                       std::string* out_command_tag) {
  return copy_coord_.PullCopyOutChunk(this, out_bytes, out_command_tag);
}

void Session::AbortCopyOut(bool fail_in_txn) noexcept {
  copy_coord_.AbortCopyOut(this, fail_in_txn);
}

Result<std::vector<QueryResult>> Session::Execute(std::string_view sql) {
  return ExecuteSqlBatch(sql, /*materialize_rows=*/true);
}

Result<std::vector<ChunkedQueryResult>> Session::ExecuteChunks(
    std::string_view sql) {
  auto raw_res = ExecuteSqlBatch(sql, /*materialize_rows=*/false);
  if (!raw_res.ok()) {
    return raw_res.status();
  }

  std::vector<QueryResult> raw_results = std::move(raw_res).value();
  std::vector<ChunkedQueryResult> out;
  out.reserve(raw_results.size());
  for (QueryResult& res : raw_results) {
    out.push_back(ChunkedQueryResult{
        .command_tag = std::move(res.command_tag),
        .columns = std::move(res.columns),
        .chunks = std::move(res.chunks),
        .rows_affected = res.rows_affected,
    });
  }
  return out;
}

Result<std::vector<QueryResult>> Session::ExecuteSqlBatch(
    std::string_view sql, bool materialize_rows) {
  active_query_id_ = NextQueryId();
  ScopedLogContext log_ctx_guard(MakeLogContext(
      active_query_id_, WorkloadTierName(WorkloadTier::L0_OLTP)));

  if (db_ == nullptr || db_->catalog() == nullptr ||
      db_->txn_manager() == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        materialize_rows
            ? "Session::Execute called on uninitialized Database"
            : "Session::ExecuteChunks called on uninitialized Database");
  }

  const auto started_at = std::chrono::steady_clock::now();
  last_txn_id_ = txn_ctrl_.active_txn_id();

  auto elapsed_ms = [&started_at]() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - started_at)
        .count();
  };

  if (Status alive_st = CheckSessionAliveAndIdleTimeout(); !alive_st.ok()) {
    LogQueryError("simple", sql, last_txn_id_, alive_st, elapsed_ms());
    return alive_st;
  }

  auto parsed_res = Parser::Parse(sql);
  if (!parsed_res.ok()) {
    Status err = HandleParseError(parsed_res.status());
    if (activity_) {
      activity_->UpdateStateAndQuery(IdleStateName(), sql,
                                     /*update_query_start=*/true);
    }
    RefreshIdleInTxnTimer();
    LogQueryError("simple", sql, last_txn_id_, err, elapsed_ms());
    return err;
  }

  const auto& stmts = parsed_res.value();
  std::vector<QueryResult> results;
  results.reserve(stmts.size());

  if (stmts.empty()) {
    RefreshIdleInTxnTimer();
    return results;
  }

  for (const auto& stmt : stmts) {
    if (activity_ && activity_->IsTerminated()) {
      AbortForTermination();
      Status err =
          Status::Error(SqlState::ADMIN_SHUTDOWN,
                        "terminating connection due to administrator command");
      LogQueryError("simple", sql, last_txn_id_, err, elapsed_ms());
      return err;
    }

    // Arm per-statement `statement_timeout` and `pg_stat_activity` state
    // independently for each statement in the batch so `SET statement_timeout
    // = '50ms'; SELECT pg_sleep(1);` applies `50ms` to the second statement.
    ScopedStatementActivity stmt_guard(this, sql);

    if (stmt == nullptr) {
      Status err = FailInTxn(Status::Error(
          SqlState::INTERNAL_ERROR,
          materialize_rows
              ? "Session::Execute encountered null parsed statement"
              : "Session::ExecuteChunks encountered null parsed statement"));
      LogQueryError("simple", sql, last_txn_id_, err, elapsed_ms());
      return err;
    }

    auto stmt_res = ExecuteStatement(*stmt, /*param_type_hints=*/nullptr,
                                     /*exec_ctx=*/nullptr,
                                     /*plan_cache=*/nullptr, materialize_rows);
    if (!stmt_res.ok()) {
      LogQueryError("simple", sql, last_txn_id_, stmt_res.status(),
                    elapsed_ms());
      return stmt_res.status();
    }
    results.push_back(std::move(stmt_res).value());
  }

  if (!results.empty()) {
    const double ms = elapsed_ms();
    if (ShouldLogQueryComplete(ms)) {
      uint64_t total_rows = 0;
      for (const QueryResult& res : results) {
        const uint64_t n = res.TotalRowCount();
        total_rows += (n > 0) ? n : res.rows_affected;
      }

      if (results.size() == 1) {
        LogQueryComplete("simple", sql, last_txn_id_, results[0].command_tag,
                         total_rows, ms);
      } else {
        const std::string tag = fmt::format("MULTI({})", results.size());
        LogQueryComplete("simple", sql, last_txn_id_, tag, total_rows, ms);
      }
    }
  }

  return results;
}

Result<QueryResult> Session::ExecuteStatement(
    const ast::Statement& stmt,
    const std::vector<LogicalType>* param_type_hints,
    const ExecContext* exec_ctx, PlanCacheState* plan_cache,
    bool materialize_rows) {
  auto dispatch = [&]() -> Result<QueryResult> {
    switch (txn_ctrl_.txn_state()) {
      case TxnState::FAILED_TXN:
        return ExecuteInFailedTxnState(stmt);
      case TxnState::IN_TXN:
        return ExecuteInActiveTxnState(stmt, param_type_hints, exec_ctx,
                                       plan_cache, materialize_rows);
      case TxnState::IDLE:
        return ExecuteInIdleState(stmt, param_type_hints, exec_ctx, plan_cache,
                                  materialize_rows);
    }
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session encountered unknown transaction state");
  };

  Result<QueryResult> res = dispatch();
  if (!res.ok() && res.status().sql_state() == SqlState::ADMIN_SHUTDOWN) {
    // Ensure a terminated session (`57P01`) never leaves `active_txn_`,
    // uncommitted catalog overlays, or MDL/row locks pinned regardless of
    // which statement phase triggered it.
    AbortForTermination();
  }
  if (materialize_rows && res.ok() && !res.value().chunks.empty()) {
    // Preserve `Session::Execute()`'s row-major contract: utility producers
    // (`SHOW`, `EXPLAIN`) always emit owned `DataChunk`s, so box them into
    // `rows` and clear `chunks` to avoid dual population.
    res.value().rows = session_detail::MaterializeChunksToRows(
        res.value().columns, res.value().chunks);
    res.value().chunks.clear();
  }
  return res;
}

Result<QueryResult> Session::ExecuteInFailedTxnState(
    const ast::Statement& stmt) {
  // `ROLLBACK TO [SAVEPOINT] <name>` is the sole non-ending command allowed in
  // `FAILED_TXN` (`'E'`), unwinding buffered writes and recovering to `'T'`
  // (or raising `3B001` while remaining in `'E'` if the savepoint is missing).
  if (stmt.kind == ast::StmtKind::ROLLBACK_TO_SAVEPOINT) {
    const auto& rb_sp = static_cast<const ast::RollbackToSavepointStmt&>(stmt);
    return txn_ctrl_.ExecuteRollbackToSavepoint(this, rb_sp.name);
  }

  // In PostgreSQL's `TBLOCK_ABORT` state, both `ROLLBACK` and `COMMIT` clean up
  // the aborted transaction block, restore any pre-BEGIN session defaults,
  // clear open portals, and emit `"ROLLBACK"`. With `AND CHAIN`, immediately
  // begin a replacement transaction inheriting the ended block's isolation
  // level and access mode.
  if (IsTxnEndStatement(stmt)) {
    const bool chain = (stmt.kind == ast::StmtKind::COMMIT)
                           ? static_cast<const ast::CommitStmt&>(stmt).chain
                           : static_cast<const ast::RollbackStmt&>(stmt).chain;
    return txn_ctrl_.ExecuteAbortOrRollback(this, chain,
                                            chain ? "abort_chain" : "rollback");
  }

  return Status::Error(
      SqlState::IN_FAILED_SQL_TRANSACTION,
      "current transaction is aborted, commands ignored until end of "
      "transaction block");
}

Result<QueryResult> Session::ExecuteInIdleState(
    const ast::Statement& stmt,
    const std::vector<LogicalType>* param_type_hints,
    const ExecContext* exec_ctx, PlanCacheState* plan_cache,
    bool materialize_rows) {
  TxnManager* txn_mgr = db_->txn_manager();

  // Release any suspended `IDLE` streaming portals' `owned_txn` locks before
  // executing another statement (preventing same-session row-lock, MDL, or SSI
  // `DEFERRABLE` self-deadlocks, `SET search_path` drift, or uncommitted `IDLE`
  // `DML ... RETURNING` drops on `COMMIT`/`ROLLBACK`). `SHOW` is read-only and
  // lock-free, so it skips materialization.
  if (stmt.kind == ast::StmtKind::COMMIT ||
      stmt.kind == ast::StmtKind::ROLLBACK) {
    const bool chain = (stmt.kind == ast::StmtKind::COMMIT)
                           ? static_cast<const ast::CommitStmt&>(stmt).chain
                           : static_cast<const ast::RollbackStmt&>(stmt).chain;
    if (!chain) {
      if (Status close_st =
              extended_reg_.CloseAllStreamingPortals(/*abort_txns=*/false);
          !close_st.ok()) {
        return close_st;
      }
    }
  } else if (stmt.kind != ast::StmtKind::SHOW_GUC) {
    if (Status mat_st = MaterializeSuspendedIdlePortals(); !mat_st.ok()) {
      return mat_st;
    }
  }

  // ---------------------------------------------------------------------------
  // Transaction Control in IDLE (`'I'`)
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::BEGIN) {
    return txn_ctrl_.BeginExplicitTxn(this,
                                      static_cast<const ast::BeginStmt&>(stmt));
  }

  if (stmt.kind == ast::StmtKind::COMMIT) {
    const auto& commit_stmt = static_cast<const ast::CommitStmt&>(stmt);
    if (commit_stmt.chain) {
      return Status::Error(
          SqlState::NO_ACTIVE_SQL_TRANSACTION,
          "COMMIT AND CHAIN can only be used in transaction blocks");
    }
    extended_reg_.ClearPortals();
    return QueryResult{.command_tag = "COMMIT"};
  }

  if (stmt.kind == ast::StmtKind::ROLLBACK) {
    const auto& rb_stmt = static_cast<const ast::RollbackStmt&>(stmt);
    if (rb_stmt.chain) {
      return Status::Error(
          SqlState::NO_ACTIVE_SQL_TRANSACTION,
          "ROLLBACK AND CHAIN can only be used in transaction blocks");
    }
    extended_reg_.ClearPortals();
    return QueryResult{.command_tag = "ROLLBACK"};
  }

  if (stmt.kind == ast::StmtKind::SAVEPOINT) {
    return Status::Error(SqlState::NO_ACTIVE_SQL_TRANSACTION,
                         "SAVEPOINT can only be used in transaction blocks");
  }

  if (stmt.kind == ast::StmtKind::ROLLBACK_TO_SAVEPOINT) {
    return Status::Error(
        SqlState::NO_ACTIVE_SQL_TRANSACTION,
        "ROLLBACK TO SAVEPOINT can only be used in transaction blocks");
  }

  if (stmt.kind == ast::StmtKind::RELEASE_SAVEPOINT) {
    return Status::Error(
        SqlState::NO_ACTIVE_SQL_TRANSACTION,
        "RELEASE SAVEPOINT can only be used in transaction blocks");
  }

  if (stmt.kind == ast::StmtKind::SET_TRANSACTION) {
    RSQL_LOG(
        TXN, WARN, "set_transaction_outside_txn", KV("conn_id", conn_id_),
        KV("msg", "SET TRANSACTION can only be used in transaction blocks"));
    return QueryResult{.command_tag = "SET"};
  }

  if (stmt.kind == ast::StmtKind::SET_SESSION_CHARACTERISTICS) {
    return ApplySessionCharacteristics(
        static_cast<const ast::SetSessionCharacteristicsStmt&>(stmt));
  }

  if (stmt.kind == ast::StmtKind::SET_GUC) {
    return ExecuteSetGuc(static_cast<const ast::SetGucStmt&>(stmt));
  }

  if (stmt.kind == ast::StmtKind::SHOW_GUC) {
    return ExecuteShowGuc(static_cast<const ast::ShowGucStmt&>(stmt));
  }

  if (stmt.kind == ast::StmtKind::LISTEN ||
      stmt.kind == ast::StmtKind::UNLISTEN ||
      stmt.kind == ast::StmtKind::NOTIFY) {
    return ExecuteListenUnlistenNotify(stmt, /*fail_in_txn=*/false);
  }

  // ---------------------------------------------------------------------------
  // DDL (`CREATE/DROP TABLE`, `CREATE/DROP INDEX`, `ALTER TABLE`)
  // ---------------------------------------------------------------------------
  // Intercept `ALTER TABLE <child> SET/RESET (columnar_tier = ...)` strictly
  // BEFORE `TxnStatementScope` / `ExecuteDdl` so `TieredStorageManager` owns
  // its two-phase `SUE -> AE` MDL lifecycle with zero self-deadlock.
  if (stmt.kind == ast::StmtKind::ALTER_TABLE) {
    const auto& alter_stmt = static_cast<const ast::AlterTableStmt&>(stmt);
    bool mentions_columnar_tier = false;
    for (const ast::AlterTableAction& act : alter_stmt.actions) {
      if (act.kind != ast::AlterTableActionKind::SET_RELOPTIONS &&
          act.kind != ast::AlterTableActionKind::RESET_RELOPTIONS) {
        continue;
      }
      for (const ast::TableStorageOption& opt : act.storage_options) {
        std::string key;
        key.reserve(opt.key.size());
        for (char ch : opt.key) {
          key.push_back(text_utils::ToLowerAscii(ch));
        }
        if (key == "columnar_tier") {
          mentions_columnar_tier = true;
          break;
        }
      }
      if (mentions_columnar_tier) {
        break;
      }
    }
    if (mentions_columnar_tier) {
      if (Status ro_st = CheckReadOnlyReject(
              stmt, config_.default_txn_chars().access_mode);
          !ro_st.ok()) {
        return ro_st;
      }
      return ExecuteAlterColumnarTier(alter_stmt);
    }
  }

  if (stmt.kind == ast::StmtKind::REFRESH_MATERIALIZED_VIEW) {
    if (Status ro_st =
            CheckReadOnlyReject(stmt, config_.default_txn_chars().access_mode);
        !ro_st.ok()) {
      return ro_st;
    }
    if (db_ == nullptr || db_->continuous_agg_manager() == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "continuous aggregate manager not initialized");
    }
    const auto& rmv =
        static_cast<const ast::RefreshMaterializedViewStmt&>(stmt);
    const SessionGucs& eff = config_.effective();
    const uint32_t session_pid = (activity_ != nullptr) ? activity_->pid() : 0;

    std::string resolved_schema = rmv.schema_name;
    if (resolved_schema.empty()) {
      const CatalogView lookup_view =
          db_->catalog()->View(/*txn=*/nullptr, eff.search_path);
      auto rel_res = lookup_view.ResolveRelation("", rmv.mv_name);
      if (!rel_res.ok()) {
        return rel_res.status();
      }
      if (rel_res.value().kind == ResolvedRelationKind::NONE) {
        return Status::Errorf(SqlState::UNDEFINED_TABLE,
                              "materialized view \"{}\" does not exist",
                              rmv.mv_name);
      }
      if (rel_res.value().kind != ResolvedRelationKind::MATVIEW) {
        return Status::Errorf(SqlState::WRONG_OBJECT_TYPE,
                              "\"{}\" is not a materialized view", rmv.mv_name);
      }
      resolved_schema = rel_res.value().schema_name;
    }

    if (rmv.skip_data) {
      if (Status st = db_->continuous_agg_manager()->RefreshWithNoData(
              resolved_schema, rmv.mv_name, activity_.get(),
              eff.lock_timeout_ms, session_pid);
          !st.ok()) {
        return st;
      }
    } else {
      auto ref_res = db_->continuous_agg_manager()->RefreshIncremental(
          resolved_schema, rmv.mv_name, /*is_manual_refresh=*/true,
          activity_.get(), eff.lock_timeout_ms, session_pid);
      if (!ref_res.ok()) {
        return ref_res.status();
      }
    }
    return QueryResult{.command_tag = "REFRESH MATERIALIZED VIEW"};
  }

  if (IsDdlStmt(stmt.kind)) {
    if (Status ro_st =
            CheckReadOnlyReject(stmt, config_.default_txn_chars().access_mode);
        !ro_st.ok()) {
      return ro_st;
    }
    return ExecuteDdl(stmt, exec_ctx);
  }

  // ---------------------------------------------------------------------------
  // `VACUUM` (MVCC Garbage Collection)
  // ---------------------------------------------------------------------------
  // Runs without an exclusive schema lock; `MvccGc` reads `OldestActiveReadTs()`
  // safely and serializes with background GC via `Database::gc_run_mu_`.
  if (stmt.kind == ast::StmtKind::VACUUM) {
    if (activity_) {
      if (Status st = activity_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    const auto& vac_stmt = static_cast<const ast::VacuumStmt&>(stmt);
    Result<GcStats> gc_res = GcStats{};
    if (!vac_stmt.target_table.empty()) {
      const SessionGucs& eff = config_.effective();
      const uint32_t session_pid =
          (activity_ != nullptr) ? activity_->pid() : 0;
      gc_res = db_->RunVacuumTable(
          vac_stmt.target_schema, vac_stmt.target_table, eff.search_path,
          activity_.get(), eff.lock_timeout_ms, session_pid);
    } else {
      gc_res = db_->RunVacuum();
    }
    if (!gc_res.ok()) {
      return gc_res.status();
    }
    if (activity_) {
      if (Status st = activity_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    return QueryResult{.command_tag = "VACUUM"};
  }

  // ---------------------------------------------------------------------------
  // `ANALYZE [table]` (Table & Column Optimizer Statistics Collection)
  // ---------------------------------------------------------------------------
  // Named `ANALYZE [schema.]tbl` holds `SCHEMA(ACCESS_SHARE)` +
  // `TABLE(SHARE_UPDATE_EXCLUSIVE)` upfront across the two-phase scan/persist
  // pipeline while releasing the MVCC snapshot immediately after Phase 1 scan.
  //
  // Bare `ANALYZE;` acquires `SCHEMA(ACCESS_SHARE)` +
  // `TABLE(SHARE_UPDATE_EXCLUSIVE)` dynamically per table inside
  // `ExecuteAnalyze` so whole-database statistics refreshes never hold
  // database-wide MDL or block unrelated concurrent DDL.
  if (stmt.kind == ast::StmtKind::ANALYZE) {
    const auto& analyze_stmt = static_cast<const ast::AnalyzeStmt&>(stmt);
    if (analyze_stmt.table.has_value()) {
      const uint64_t owner_id = txn_mgr->AllocateLockOwnerId();
      ScopedLockOwnerGuard owner_guard(txn_mgr->lock_manager(), owner_id);

      std::vector<MdlLockTarget> locked_targets;
      if (Status mdl_st =
              AcquireStatementMdl(owner_id, stmt,
                                  /*force_share=*/false, &locked_targets);
          !mdl_st.ok()) {
        return mdl_st;
      }
      return ExecuteAnalyze(stmt);
    }

    if (activity_) {
      if (Status st = activity_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    return ExecuteAnalyze(stmt);
  }

  // ---------------------------------------------------------------------------
  // `EXPLAIN [ANALYZE]` (Plan Formatting & Optional Telemetry Execution)
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::EXPLAIN) {
    if (Status ro_st =
            CheckReadOnlyReject(stmt, config_.default_txn_chars().access_mode);
        !ro_st.ok()) {
      return ro_st;
    }

    return ExecuteExplain(stmt, /*active_txn=*/nullptr, param_type_hints,
                          exec_ctx);
  }

  // ---------------------------------------------------------------------------
  // `COPY ... FROM/TO '<file>'` (Server-Side Sandboxed File Import/Export)
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::COPY) {
    return copy_coord_.ExecuteFileCopy(this,
                                       static_cast<const ast::CopyStmt&>(stmt));
  }

  // ---------------------------------------------------------------------------
  // Zero-Txn / Zero-Pipeline Post-Parse KV Direct Path (IDLE)
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::SELECT &&
      (param_type_hints == nullptr || param_type_hints->empty())) {
    if (auto kv_plan = TryCompileKvDirectPlan(stmt, {});
        kv_plan != nullptr && kv_plan->param_types.empty()) {
      if (activity_ != nullptr) {
        if (Status cancel_st = activity_->CheckCancelled(); !cancel_st.ok()) {
          return cancel_st;
        }
      }
      const bool is_read_only =
          (config_.default_txn_chars().access_mode == AccessMode::READ_ONLY);
      auto kv_res = ExecuteKvDirectPlan(*kv_plan, {}, db_->kv(), is_read_only,
                                        config_.effective().kv_sync_wal);
      if (!kv_res.ok()) {
        return kv_res.status();
      }
      QueryResult out;
      out.columns = {kv_plan->output_column};
      if (materialize_rows) {
        out.rows.push_back({std::move(kv_res).value()});
      } else {
        const Value& kv_val = kv_res.value();
        out.chunks = session_detail::BuildSingleRowChunks(
            out.columns, std::span<const Value>(&kv_val, 1));
      }
      out.command_tag = "SELECT 1";
      return out;
    }
  }

  // ---------------------------------------------------------------------------
  // Auto-Commit DML / `SELECT`
  // ---------------------------------------------------------------------------
  auto scope_res =
      TxnStatementScope::BeginForStatement(this, stmt,
                                           TxnScopeOptions{
                                               .is_ddl = false,
                                               .allow_lock_free_admin = true,
                                               .check_read_only = true,
                                               .plan_cache = plan_cache,
                                           });
  if (!scope_res.ok()) {
    return scope_res.status();
  }
  TxnStatementScope scope = std::move(scope_res).value();

  auto exec_res = ExecutePlanInTxn(stmt, scope.txn(), param_type_hints,
                                   exec_ctx, plan_cache, materialize_rows);
  if (!exec_res.ok()) {
    return scope.Fail(exec_res.status());
  }

  if (Status commit_st = scope.Commit(); !commit_st.ok()) {
    return commit_st;
  }

  return exec_res;
}

Result<QueryResult> Session::ExecuteInActiveTxnState(
    const ast::Statement& stmt,
    const std::vector<LogicalType>* param_type_hints,
    const ExecContext* exec_ctx, PlanCacheState* plan_cache,
    bool materialize_rows) {
  // ---------------------------------------------------------------------------
  // Transaction Control in IN_TXN (`'T'`)
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::BEGIN) {
    txn_ctrl_.set_txn_state(TxnState::FAILED_TXN);
    return Status::Error(SqlState::ACTIVE_SQL_TRANSACTION,
                         "there is already a transaction in progress");
  }

  if (stmt.kind == ast::StmtKind::ROLLBACK) {
    const auto& rb_stmt = static_cast<const ast::RollbackStmt&>(stmt);
    return txn_ctrl_.ExecuteAbortOrRollback(
        this, rb_stmt.chain, rb_stmt.chain ? "rollback_chain" : "rollback");
  }

  if (stmt.kind == ast::StmtKind::COMMIT) {
    return txn_ctrl_.ExecuteCommitExplicitTxn(
        this, static_cast<const ast::CommitStmt&>(stmt));
  }

  if (stmt.kind == ast::StmtKind::ROLLBACK_TO_SAVEPOINT) {
    const auto& rb_sp = static_cast<const ast::RollbackToSavepointStmt&>(stmt);
    return txn_ctrl_.ExecuteRollbackToSavepoint(this, rb_sp.name);
  }

  // Drain and close any suspended `IN_TXN` streaming portals BEFORE running any
  // interleaved statement (preserving each portal's pre-statement snapshot and
  // guaranteeing `active_iterators_ == 0` before `Savepoint`, `BeginStatement`,
  // `CommitStatement`, or `RollbackStatement`).
  if (Status mat_st = MaterializeSuspendedInTxnPortals(); !mat_st.ok()) {
    return mat_st;
  }

  if (stmt.kind == ast::StmtKind::SAVEPOINT) {
    return txn_ctrl_.ExecuteSavepoint(
        this, static_cast<const ast::SavepointStmt&>(stmt));
  }

  if (stmt.kind == ast::StmtKind::RELEASE_SAVEPOINT) {
    return txn_ctrl_.ExecuteReleaseSavepoint(
        this, static_cast<const ast::ReleaseSavepointStmt&>(stmt));
  }

  if (stmt.kind == ast::StmtKind::SET_TRANSACTION) {
    return txn_ctrl_.ExecuteSetTransaction(
        this, static_cast<const ast::SetTransactionStmt&>(stmt));
  }

  if (stmt.kind == ast::StmtKind::SET_SESSION_CHARACTERISTICS) {
    return ApplySessionCharacteristics(
        static_cast<const ast::SetSessionCharacteristicsStmt&>(stmt));
  }

  if (stmt.kind == ast::StmtKind::SET_GUC) {
    auto guc_res = ExecuteSetGuc(static_cast<const ast::SetGucStmt&>(stmt));
    if (!guc_res.ok()) {
      return FailInTxn(guc_res.status());
    }
    return guc_res;
  }

  if (stmt.kind == ast::StmtKind::SHOW_GUC) {
    auto show_res = ExecuteShowGuc(static_cast<const ast::ShowGucStmt&>(stmt));
    if (!show_res.ok()) {
      return FailInTxn(show_res.status());
    }
    return show_res;
  }

  // Transactional `LISTEN` / `UNLISTEN` / `NOTIFY` inside `IN_TXN` (permitted
  // in `READ ONLY` transactions, staged until `COMMIT`, and savepoint-aware).
  if (stmt.kind == ast::StmtKind::LISTEN ||
      stmt.kind == ast::StmtKind::UNLISTEN ||
      stmt.kind == ast::StmtKind::NOTIFY) {
    return ExecuteListenUnlistenNotify(stmt, /*fail_in_txn=*/true);
  }

  // ---------------------------------------------------------------------------
  // Disallowed Inside Explicit Transaction: `VACUUM` & `ANALYZE`
  // ---------------------------------------------------------------------------
  // Non-transactional maintenance commands cannot participate in explicit MVCC
  // commit/rollback semantics and transition the block to `FAILED_TXN` (`'E'`).
  if (stmt.kind == ast::StmtKind::VACUUM ||
      stmt.kind == ast::StmtKind::ANALYZE) {
    txn_ctrl_.set_txn_state(TxnState::FAILED_TXN);
    if (stmt.kind == ast::StmtKind::VACUUM &&
        !static_cast<const ast::VacuumStmt&>(stmt).target_table.empty()) {
      // Targeted `VACUUM [schema.]table;` executes two-phase online PAX
      // flushes/compactions and reports PostgreSQL's `25001`
      // (`ACTIVE_SQL_TRANSACTION`) when invoked inside a transaction block.
      return Status::Error(SqlState::ACTIVE_SQL_TRANSACTION,
                           "VACUUM cannot run inside a transaction block");
    }
    return Status::Errorf(
        SqlState::FEATURE_NOT_SUPPORTED,
        "{} cannot run inside a transaction block",
        stmt.kind == ast::StmtKind::VACUUM ? "VACUUM" : "ANALYZE");
  }

  if (stmt.kind == ast::StmtKind::REFRESH_MATERIALIZED_VIEW) {
    return FailInTxn(Status::Error(
        SqlState::ACTIVE_SQL_TRANSACTION,
        "REFRESH MATERIALIZED VIEW cannot run inside a transaction block"));
  }

  if (stmt.kind == ast::StmtKind::CREATE_MATERIALIZED_VIEW &&
      !static_cast<const ast::CreateMaterializedViewStmt&>(stmt).skip_data) {
    return FailInTxn(Status::Error(
        SqlState::ACTIVE_SQL_TRANSACTION,
        "CREATE MATERIALIZED VIEW ... WITH DATA cannot run inside a "
        "transaction block; use WITH NO DATA inside a transaction"));
  }

  // Disallow `ALTER TABLE ... SET/RESET (columnar_tier = ...)` inside an
  // explicit transaction block (`25001 ACTIVE_SQL_TRANSACTION`) strictly BEFORE
  // acquiring DDL MDL so two-phase online seal/thaw never runs inside a txn.
  if (stmt.kind == ast::StmtKind::ALTER_TABLE) {
    const auto& alter_stmt = static_cast<const ast::AlterTableStmt&>(stmt);
    for (const ast::AlterTableAction& act : alter_stmt.actions) {
      if (act.kind != ast::AlterTableActionKind::SET_RELOPTIONS &&
          act.kind != ast::AlterTableActionKind::RESET_RELOPTIONS) {
        continue;
      }
      for (const ast::TableStorageOption& opt : act.storage_options) {
        std::string key;
        key.reserve(opt.key.size());
        for (char ch : opt.key) {
          key.push_back(text_utils::ToLowerAscii(ch));
        }
        if (key == "columnar_tier") {
          return FailInTxn(Status::Error(
              SqlState::ACTIVE_SQL_TRANSACTION,
              "ALTER TABLE ... SET (columnar_tier = ...) cannot run inside a "
              "transaction block"));
        }
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Zero-Pipeline Post-Parse KV Direct Path (`IN_TXN`)
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::SELECT &&
      (param_type_hints == nullptr || param_type_hints->empty())) {
    if (auto kv_plan = TryCompileKvDirectPlan(stmt, {});
        kv_plan != nullptr && kv_plan->param_types.empty()) {
      if (activity_ != nullptr) {
        if (Status cancel_st = activity_->CheckCancelled(); !cancel_st.ok()) {
          return FailInTxn(std::move(cancel_st));
        }
      }
      const bool is_read_only =
          (active_txn() != nullptr &&
           active_txn()->access_mode() == AccessMode::READ_ONLY);
      auto kv_res = ExecuteKvDirectPlan(*kv_plan, {}, db_->kv(), is_read_only,
                                        config_.effective().kv_sync_wal);
      if (!kv_res.ok()) {
        return FailInTxn(std::move(kv_res.status()));
      }
      QueryResult out;
      out.columns = {kv_plan->output_column};
      if (materialize_rows) {
        out.rows.push_back({std::move(kv_res).value()});
      } else {
        const Value& kv_val = kv_res.value();
        out.chunks = session_detail::BuildSingleRowChunks(
            out.columns, std::span<const Value>(&kv_val, 1));
      }
      out.command_tag = "SELECT 1";
      return out;
    }
  }

  // ---------------------------------------------------------------------------
  // Transactional DDL (`CREATE/DROP TABLE`, `CREATE/DROP INDEX`) Inside
  // `IN_TXN` (Per-Object `AccessExclusiveLock` MDL)
  // ---------------------------------------------------------------------------
  if (IsDdlStmt(stmt.kind)) {
    auto scope_res =
        TxnStatementScope::BeginForStatement(this, stmt,
                                             TxnScopeOptions{
                                                 .is_ddl = true,
                                                 .allow_lock_free_admin = false,
                                                 .check_read_only = true,
                                             });
    if (!scope_res.ok()) {
      return scope_res.status();
    }
    TxnStatementScope scope = std::move(scope_res).value();

    auto ddl_res = ExecuteDdlInTxn(stmt, exec_ctx);
    if (!ddl_res.ok()) {
      return scope.Fail(ddl_res.status());
    }

    // Promote newly acquired `AccessExclusiveLock` MDL past `stmt_undo_mark`
    // even for pure-metadata DDL (`CREATE/DROP TABLE`, `DROP INDEX`) so a
    // later statement failure cannot unwind an earlier succeeded DDL's MDL,
    // while `ROLLBACK TO SAVEPOINT` still unwinds it cleanly.
    if (Status commit_stmt_st = scope.Commit(); !commit_stmt_st.ok()) {
      return commit_stmt_st;
    }
    return ddl_res;
  }

  // ---------------------------------------------------------------------------
  // `EXPLAIN [ANALYZE]` Inside `IN_TXN` (Statement Table-Level `SHARE` MDL)
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::EXPLAIN) {
    Transaction* const cur_txn = txn_ctrl_.active_txn();
    if (cur_txn == nullptr) {
      txn_ctrl_.set_txn_state(TxnState::FAILED_TXN);
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Session missing active transaction");
    }

    if (Status ro_st = CheckReadOnlyReject(stmt, cur_txn->access_mode());
        !ro_st.ok()) {
      return FailInTxn(std::move(ro_st));
    }

    auto explain_res =
        ExecuteExplain(stmt, cur_txn, param_type_hints, exec_ctx);
    if (!explain_res.ok()) {
      cur_txn->RollbackStatement();
      if (explain_res.status().sql_state() == SqlState::ADMIN_SHUTDOWN) {
        AbortForTermination();
      } else {
        txn_ctrl_.set_txn_state(TxnState::FAILED_TXN);
      }
      return explain_res.status();
    }
    return explain_res;
  }

  // ---------------------------------------------------------------------------
  // `COPY ... FROM/TO '<file>'` Inside `IN_TXN`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::COPY) {
    return copy_coord_.ExecuteFileCopy(this,
                                       static_cast<const ast::CopyStmt&>(stmt));
  }

  // ---------------------------------------------------------------------------
  // DML & `SELECT` Inside `IN_TXN` (Lazy Per-Statement `SHARE` MDL)
  // ---------------------------------------------------------------------------
  auto scope_res =
      TxnStatementScope::BeginForStatement(this, stmt,
                                           TxnScopeOptions{
                                               .is_ddl = false,
                                               .allow_lock_free_admin = false,
                                               .check_read_only = true,
                                               .plan_cache = plan_cache,
                                           });
  if (!scope_res.ok()) {
    return scope_res.status();
  }
  TxnStatementScope scope = std::move(scope_res).value();

  auto exec_res = ExecutePlanInTxn(stmt, scope.txn(), param_type_hints,
                                   exec_ctx, plan_cache, materialize_rows);
  if (!exec_res.ok()) {
    return scope.Fail(exec_res.status());
  }

  if (Status commit_st = scope.Commit(); !commit_st.ok()) {
    return commit_st;
  }

  return exec_res;
}

Result<QueryResult> Session::ExecutePlanInTxn(
    const ast::Statement& stmt, Transaction* txn,
    const std::vector<LogicalType>* param_type_hints,
    const ExecContext* exec_ctx, PlanCacheState* plan_cache,
    bool materialize_rows) {
  auto prepared_res = PreparePlanForExecution(stmt, txn, param_type_hints,
                                              exec_ctx, plan_cache);
  if (!prepared_res.ok()) {
    return prepared_res.status();
  }
  PreparedExecutionPlan prepared = std::move(prepared_res).value();

  if (prepared.point_plan != nullptr) {
    ExecContext effective_ctx =
        BuildExecContext(exec_ctx, /*allow_parallel=*/false);
    if (effective_ctx.config.txn_start_pg_usecs == 0 ||
        effective_ctx.config.stmt_start_pg_usecs == 0) {
      const int64_t stmt_start_usecs =
          (active_stmt_start_pg_usecs_ != 0)
              ? active_stmt_start_pg_usecs_
              : datetime_utils::CurrentUtcPgUsecs();
      if (effective_ctx.config.txn_start_pg_usecs == 0) {
        effective_ctx.config.txn_start_pg_usecs =
            (txn != nullptr) ? txn->start_pg_usecs() : stmt_start_usecs;
      }
      if (effective_ctx.config.stmt_start_pg_usecs == 0) {
        effective_ctx.config.stmt_start_pg_usecs = stmt_start_usecs;
      }
    }

    if (activity_ != nullptr) {
      activity_->SetWorkloadTier("L0_OLTP");
    }

    std::vector<Value> row;
    auto found_res =
        ExecutePointSelect(*prepared.point_plan, txn, effective_ctx, &row);
    if (!found_res.ok()) {
      return found_res.status();
    }

    QueryResult result;
    result.columns = prepared.point_plan->output_schema;
    if (found_res.value()) {
      if (materialize_rows) {
        result.rows.push_back(std::move(row));
      } else {
        result.chunks =
            session_detail::BuildSingleRowChunks(result.columns, row);
      }
    }
    result.command_tag = session_detail::FormatPlanCommandTag(
        /*root=*/nullptr, BoundStmtKind::SELECT, /*rows_affected=*/0,
        result.TotalRowCount());
    return result;
  }

  Catalog* catalog = db_->catalog();
  ExecContext effective_ctx = BuildExecContext(exec_ctx);

  auto exec_res = session_detail::ExecutePhysicalPlanInTxn(
      *prepared.physical_plan, txn, catalog, /*collect_telemetry=*/false,
      &effective_ctx, nullptr);
  if (!exec_res.ok()) {
    return exec_res.status();
  }
  std::unique_ptr<PipelineExecutor> exec = std::move(exec_res).value();

  const PhysicalPlanNode* effective_plan =
      session_detail::UnwrapCteAnchorPlan(prepared.physical_plan.get());
  const bool is_non_returning_dml =
      effective_plan != nullptr &&
      (effective_plan->kind == PhysicalPlanKind::INSERT ||
       effective_plan->kind == PhysicalPlanKind::UPDATE ||
       effective_plan->kind == PhysicalPlanKind::DELETE);

  QueryResult result;
  if (is_non_returning_dml) {
    result.rows_affected = exec->rows_affected();
    result.command_tag = session_detail::FormatPlanCommandTag(
        prepared.physical_plan.get(), prepared.bound_kind, result.rows_affected,
        /*row_count=*/0);
    return result;
  }

  result.columns = prepared.physical_plan->schema;
  if (materialize_rows) {
    result.rows = exec->TakeResultRows();
  } else {
    result.chunks = exec->TakeResultChunks();
  }
  if (prepared.bound_kind == BoundStmtKind::INSERT ||
      prepared.bound_kind == BoundStmtKind::UPDATE ||
      prepared.bound_kind == BoundStmtKind::DELETE) {
    result.rows_affected = exec->rows_affected();
  }
  result.command_tag = session_detail::FormatPlanCommandTag(
      prepared.physical_plan.get(), prepared.bound_kind, result.rows_affected,
      result.TotalRowCount());
  return result;
}

}  // namespace rocksql
