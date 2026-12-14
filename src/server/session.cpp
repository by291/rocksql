// =============================================================================
// server/session.cpp — Per-Session SQL Execution & Transaction State Machine
// =============================================================================
//
// Implements `Session`'s lifecycle, activity/timeout tracking, Simple Query
// execution loop, PostgreSQL transaction state machine (`IDLE` / `IN_TXN` /
// `FAILED_TXN`), and MVCC plan execution. Related modules live in:
//   - `src/server/guc_registry.cpp`          (table-driven GUC SET/SHOW/RESET)
//   - `src/server/metadata_lock_planner.cpp` (statement & closure MDL locking)
//   - `src/server/plan_cache_manager.cpp`    (Generic/Custom/PSP plan caching)
//   - `src/server/session_ddl.cpp`           (DDL, ANALYZE, EXPLAIN)
//   - `src/server/session_extended.cpp`      (PostgreSQL v3 Extended Query)
// =============================================================================

#include "server/session.hpp"
#include "server/guc_registry.hpp"
#include "server/session_internal.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "common/base/status.hpp"
#include "common/obs/logging.hpp"
#include "common/obs/session_activity.hpp"
#include "execution/exec_context.hpp"
#include "execution/pipeline.hpp"
#include "execution/point_executor.hpp"
#include "function/function_registry.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/planner.hpp"
#include "parser/ast.hpp"
#include "parser/ast_visitor.hpp"
#include "parser/parser.hpp"
#include "plan/physical_plan.hpp"
#include "server/database.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

std::string_view StmtBlockRejectionName(ast::StmtKind kind) noexcept {
  switch (kind) {
    case ast::StmtKind::CREATE_SCHEMA:
      return "CREATE SCHEMA";
    case ast::StmtKind::DROP_SCHEMA:
      return "DROP SCHEMA";
    case ast::StmtKind::ALTER_SCHEMA:
      return "ALTER SCHEMA";
    case ast::StmtKind::CREATE_TYPE:
      return "CREATE TYPE";
    case ast::StmtKind::DROP_TYPE:
      return "DROP TYPE";
    case ast::StmtKind::CREATE_VIEW:
      return "CREATE VIEW";
    case ast::StmtKind::DROP_VIEW:
      return "DROP VIEW";
    case ast::StmtKind::ALTER_VIEW:
      return "ALTER VIEW";
    case ast::StmtKind::CREATE_STATISTICS:
      return "CREATE STATISTICS";
    case ast::StmtKind::DROP_STATISTICS:
      return "DROP STATISTICS";
    case ast::StmtKind::CREATE_TABLE:
      return "CREATE TABLE";
    case ast::StmtKind::CREATE_TABLE_AS:
      return "CREATE TABLE AS";
    case ast::StmtKind::ALTER_TABLE:
      return "ALTER TABLE";
    case ast::StmtKind::DROP_TABLE:
      return "DROP TABLE";
    case ast::StmtKind::TRUNCATE:
      return "TRUNCATE";
    case ast::StmtKind::CREATE_INDEX:
      return "CREATE INDEX";
    case ast::StmtKind::DROP_INDEX:
      return "DROP INDEX";
    case ast::StmtKind::CREATE_SEQUENCE:
      return "CREATE SEQUENCE";
    case ast::StmtKind::ALTER_SEQUENCE:
      return "ALTER SEQUENCE";
    case ast::StmtKind::DROP_SEQUENCE:
      return "DROP SEQUENCE";
    case ast::StmtKind::VACUUM:
      return "VACUUM";
    case ast::StmtKind::ANALYZE:
      return "ANALYZE";
    default:
      return "statement";
  }
}

bool IsDdlStmt(ast::StmtKind kind) noexcept {
  return kind == ast::StmtKind::CREATE_SCHEMA ||
         kind == ast::StmtKind::DROP_SCHEMA ||
         kind == ast::StmtKind::ALTER_SCHEMA ||
         kind == ast::StmtKind::CREATE_TYPE ||
         kind == ast::StmtKind::DROP_TYPE ||
         kind == ast::StmtKind::CREATE_VIEW ||
         kind == ast::StmtKind::DROP_VIEW ||
         kind == ast::StmtKind::ALTER_VIEW ||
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

// -----------------------------------------------------------------------------
// Lock-Free Admin SELECT Classification (Zero-MDL & DEFERRABLE Bypass Safety)
// -----------------------------------------------------------------------------
//
// Pure monitoring/admin SELECTs (`SELECT pg_cancel_backend(...)`,
// `SELECT pg_terminate_backend(...)`, `SELECT * FROM pg_catalog.pg_locks`,
// `SELECT * FROM pg_catalog.pg_stat_activity`) must never stall behind blocked
// table MDL writers or `SERIALIZABLE READ ONLY DEFERRABLE` safe-snapshot waits
// so operators can always inspect lock chains and cancel/terminate blocked
// sessions.
//
// Strict Safety Invariants (ZERO TOCTOU):
//   1. Table references may ONLY name an in-scope CTE or explicitly
//      schema-qualified `pg_catalog.pg_stat_activity` /
//      `pg_catalog.pg_locks`. Unqualified `pg_stat_activity` / `pg_locks` are
//      intentionally excluded here because a concurrent
//      `CREATE TABLE public.pg_stat_activity` (or `public.pg_locks`) could
//      shadow them between this pre-check and `Binder::Bind`, causing a
//      user-table scan to bypass `DEFERRABLE` safe-snapshot waits.
//   2. `::regclass` casts and any scalar function marked
//      `FunctionVolatility::CATALOG_DEPENDENT` (e.g. `pg_get_indexdef`,
//      `pg_relation_is_publishable`) consult `Catalog` user-table metadata, so
//      they are rejected unconditionally.
//   3. CTE bodies are validated BEFORE inserting `cte.name` into `ctes` so
//      lexical scoping matches PostgreSQL and unreferenced CTEs referencing
//      user tables are also caught.
bool IsLockFreeSelectNode(
    const ast::SelectStmt& sel,
    const std::unordered_set<std::string_view>& outer_ctes);

bool IsLockFreeExpr(const ast::Expr* expr,
                    const std::unordered_set<std::string_view>& ctes) {
  return ast::WalkExprPreOrder(expr, [&](const ast::Expr& node) -> bool {
    if (node.kind == ast::ExprKind::TYPE_CAST) {
      // `'t'::regclass` resolves user tables via `Catalog::GetTable`.
      return !static_cast<const ast::TypeCastExpr&>(node).is_regclass;
    }

    if (node.kind == ast::ExprKind::FUNC_CALL) {
      const auto& fc = static_cast<const ast::FuncCallExpr&>(node);
      // Sequence manipulation functions read/mutate persistent Catalog sequence
      // state and require MDL / read-only transaction enforcement, so they
      // must never take the lock-free admin fast path.
      if (fc.func_name == "nextval" || fc.func_name == "currval" ||
          fc.func_name == "setval" || fc.func_name == "lastval") {
        return false;
      }

      // Reject any `CATALOG_DEPENDENT` function dynamically via
      // `FunctionRegistry` so newly added catalog-reading functions/aliases
      // can never silently bypass `DEFERRABLE` checks.
      const ScalarFunction* fn =
          FunctionRegistry::Instance().LookupScalar(fc.func_name);
      return fn == nullptr ||
             fn->volatility != FunctionVolatility::CATALOG_DEPENDENT;
    }

    if (node.kind == ast::ExprKind::SUBQUERY) {
      const auto& sub = static_cast<const ast::SubqueryExpr&>(node);
      return sub.subquery != nullptr &&
             IsLockFreeSelectNode(*sub.subquery, ctes);
    }

    return true;
  });
}

bool IsLockFreeTableRef(const ast::TableRef& tr,
                        const std::unordered_set<std::string_view>& ctes) {
  if (tr.schema_name.empty() && ctes.contains(tr.table_name)) {
    return true;
  }

  // Only explicitly schema-qualified lock-free live diagnostic views are
  // guaranteed by `BindCatalogOrVirtualTable` to bypass `public.*` lookup and
  // resolve strictly to thread-safe live virtual snapshots without touching
  // persistent user-table metadata — letting operators inspect blocking lock
  // chains, logging counters, and Flight Recorder traces immediately without
  // waiting on MDL or `DEFERRABLE`.
  return tr.schema_name == "pg_catalog" &&
         (tr.table_name == "pg_stat_activity" || tr.table_name == "pg_locks" ||
          tr.table_name == "rocksql_notify_stats" ||
          tr.table_name == "rocksql_copy_stats" ||
          tr.table_name == "rocksql_log_stats" ||
          tr.table_name == "rocksql_flight_recorder");
}

bool IsLockFreeTableExpr(const ast::TableExpr* te,
                         const std::unordered_set<std::string_view>& ctes) {
  if (te == nullptr) {
    return true;
  }

  switch (te->kind) {
    case ast::TableExprKind::TABLE_REF:
      return IsLockFreeTableRef(static_cast<const ast::TableRefExpr&>(*te).ref,
                                ctes);

    case ast::TableExprKind::SUBQUERY: {
      const auto& sub = static_cast<const ast::SubqueryTableExpr&>(*te);
      return sub.query != nullptr && IsLockFreeSelectNode(*sub.query, ctes);
    }

    case ast::TableExprKind::JOIN: {
      const auto& j = static_cast<const ast::JoinTableExpr&>(*te);
      return IsLockFreeTableExpr(j.left.get(), ctes) &&
             IsLockFreeTableExpr(j.right.get(), ctes) &&
             IsLockFreeExpr(j.condition.get(), ctes);
    }

    case ast::TableExprKind::TABLE_FUNC: {
      const auto& tf = static_cast<const ast::TableFuncExpr&>(*te);
      for (const auto& arg : tf.args) {
        if (!IsLockFreeExpr(arg.get(), ctes)) {
          return false;
        }
      }
      return true;
    }
  }
  return false;
}

bool IsLockFreeSelectNode(
    const ast::SelectStmt& sel,
    const std::unordered_set<std::string_view>& outer_ctes) {
  if (!sel.locking_clauses.empty()) {
    return false;
  }

  std::unordered_set<std::string_view> ctes = outer_ctes;
  if (sel.with_recursive) {
    for (const ast::CteDef& cte : sel.ctes) {
      if (!cte.name.empty()) {
        ctes.insert(cte.name);
      }
    }
  }
  for (const ast::CteDef& cte : sel.ctes) {
    if (cte.query == nullptr || !IsLockFreeSelectNode(*cte.query, ctes)) {
      return false;
    }
    ctes.insert(cte.name);
  }

  for (const auto& ob : sel.order_by) {
    if (!IsLockFreeExpr(ob.expr.get(), ctes)) {
      return false;
    }
  }
  if (!IsLockFreeExpr(sel.limit.get(), ctes) ||
      !IsLockFreeExpr(sel.offset.get(), ctes)) {
    return false;
  }

  if (sel.set_op != ast::SetOpKind::NONE) {
    return sel.set_left != nullptr &&
           IsLockFreeSelectNode(*sel.set_left, ctes) &&
           sel.set_right != nullptr &&
           IsLockFreeSelectNode(*sel.set_right, ctes);
  }

  for (const auto& row : sel.values_rows) {
    for (const auto& expr : row) {
      if (!IsLockFreeExpr(expr.get(), ctes)) {
        return false;
      }
    }
  }

  for (const auto& t : sel.targets) {
    if (!IsLockFreeExpr(t.expr.get(), ctes)) {
      return false;
    }
  }

  if (sel.from_expr != nullptr) {
    if (!IsLockFreeTableExpr(sel.from_expr.get(), ctes)) {
      return false;
    }
  } else if (sel.from_table.has_value()) {
    // Defense-in-depth for callers constructing ASTs directly via `from_table`
    // without populating `from_expr` (mirrors `BindSelectFromClause`).
    if (!IsLockFreeTableRef(*sel.from_table, ctes)) {
      return false;
    }
  }

  if (!IsLockFreeExpr(sel.where_clause.get(), ctes) ||
      !IsLockFreeExpr(sel.having.get(), ctes)) {
    return false;
  }

  for (const auto& g : sel.group_by) {
    if (!IsLockFreeExpr(g.get(), ctes)) {
      return false;
    }
  }

  std::function<bool(const ast::GroupingSetItem&)> is_lock_free_gs =
      [&](const ast::GroupingSetItem& item) -> bool {
    for (const auto& e : item.exprs) {
      if (!IsLockFreeExpr(e.get(), ctes))
        return false;
    }
    for (const auto& c : item.children) {
      if (!is_lock_free_gs(c))
        return false;
    }
    return true;
  };
  for (const auto& gs : sel.grouping_sets) {
    if (!is_lock_free_gs(gs)) {
      return false;
    }
  }

  for (const auto& wd : sel.window_clause) {
    for (const auto& p : wd.partition_by) {
      if (!IsLockFreeExpr(p.get(), ctes))
        return false;
    }
    for (const auto& ob : wd.order_by) {
      if (!IsLockFreeExpr(ob.expr.get(), ctes))
        return false;
    }
    if (wd.frame.has_value()) {
      if (!IsLockFreeExpr(wd.frame->start.offset.get(), ctes) ||
          !IsLockFreeExpr(wd.frame->end.offset.get(), ctes)) {
        return false;
      }
    }
  }

  return true;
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
  const int64_t now_usecs = datetime_utils::CurrentUtcPgUsecs();
  if (run_ctx.config.txn_start_pg_usecs == 0) {
    run_ctx.config.txn_start_pg_usecs =
        (txn != nullptr) ? txn->start_pg_usecs() : now_usecs;
  }
  if (run_ctx.config.stmt_start_pg_usecs == 0) {
    run_ctx.config.stmt_start_pg_usecs = now_usecs;
  }

  auto exec_res = PipelineBuilder::BuildExecutor(physical_plan, txn, catalog,
                                                 collect_telemetry, &run_ctx,
                                                 discard_results);
  if (!exec_res.ok()) {
    return exec_res.status();
  }
  std::unique_ptr<PipelineExecutor> exec = std::move(exec_res).value();

  const auto t0 = std::chrono::steady_clock::now();
  Status exec_st = exec->Execute();
  const auto t1 = std::chrono::steady_clock::now();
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
    // Arm `statement_timeout` and `query_active_` BEFORE publishing `"active"`
    // + `query` so any concurrent observer seeing `"active"` in
    // `pg_stat_activity` finds `query_active_ == true`.
    session_->activity_->BeginStatementExecution(
        session_->config_.effective().statement_timeout_ms);
    session_->activity_->UpdateStateAndQuery("active", sql_text,
                                             /*update_query_start=*/true);
  }
}

Session::ScopedStatementActivity::~ScopedStatementActivity() {
  if (session_ == nullptr || session_->activity_ == nullptr) {
    return;
  }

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
      mdl_planner_((db != nullptr) ? db->catalog() : nullptr,
                   (db != nullptr && db->txn_manager() != nullptr)
                       ? db->txn_manager()->lock_manager()
                       : nullptr) {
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
  if (effective_ctx.services.memory_pool == nullptr && db_ != nullptr) {
    effective_ctx.services.memory_pool = db_->memory_pool();
  }
  if (effective_ctx.services.spill_engine == nullptr && db_ != nullptr) {
    effective_ctx.services.spill_engine = db_->spill_engine();
  }
  if (effective_ctx.config.spill_dir.empty() && db_ != nullptr &&
      !db_->spill_dir().empty()) {
    effective_ctx.config.spill_dir = db_->spill_dir();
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
  if (base_ctx == nullptr && db_ != nullptr) {
    effective_ctx.config.analyze_sampling_threshold_bytes =
        db_->config().analyze_sampling_threshold_bytes;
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
  Transaction* effective_txn =
      (viewer_txn != nullptr) ? viewer_txn : active_txn_.get();
  CatalogView view = MakeCatalogView(effective_txn);
  if (use_latest_committed) {
    view = view.WithLatestCommitted();
  }
  return MdlExecContext{
      .activity = activity_.get(),
      .session_pid = conn_id_,
      .lock_timeout_ms = config_.effective().lock_timeout_ms,
      .catalog_view = view,
  };
}

Status Session::AcquireMdlTargets(uint64_t owner_id,
                                  const std::vector<MdlLockTarget>& targets) {
  return mdl_planner_.AcquireMdlTargets(owner_id, targets,
                                        BuildMdlExecContext());
}

Status Session::AcquireStatementMdl(uint64_t owner_id,
                                    const ast::Statement& stmt,
                                    const MdlExecContext& mdl_ctx,
                                    bool force_share,
                                    std::vector<MdlLockTarget>* out_locked,
                                    uint64_t* out_verified_ddl_epoch) {
  return mdl_planner_.AcquireStatementMdl(owner_id, stmt, mdl_ctx, force_share,
                                          out_locked, out_verified_ddl_epoch);
}

Status Session::AcquireStatementMdl(uint64_t owner_id,
                                    const ast::Statement& stmt,
                                    bool force_share,
                                    std::vector<MdlLockTarget>* out_locked,
                                    uint64_t* out_verified_ddl_epoch) {
  return mdl_planner_.AcquireStatementMdl(owner_id, stmt, BuildMdlExecContext(),
                                          force_share, out_locked,
                                          out_verified_ddl_epoch);
}

Status Session::AcquirePostBindDmlSequenceMdl(
    uint64_t owner_id, const BoundStatement& bound,
    std::vector<MdlLockTarget>* out_seq_targets) {
  return mdl_planner_.AcquirePostBindDmlSequenceMdl(
      owner_id, bound, BuildMdlExecContext(), out_seq_targets);
}

Result<PreparedExecutionPlan> Session::PreparePlanForExecution(
    const ast::Statement& stmt, Transaction* txn,
    const std::vector<LogicalType>* param_type_hints,
    const ExecContext* exec_ctx, PlanCacheState* plan_cache) {
  return PlanCacheManager::PreparePlan(
      db_->catalog(), mdl_planner_, BuildMdlExecContext(txn), config_, stmt,
      txn, param_type_hints, exec_ctx, plan_cache);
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
  ctx.in_active_txn = (txn_state_ == TxnState::IN_TXN);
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
  ctx.active_txn = active_txn_.get();
  ctx.in_active_txn = (txn_state_ == TxnState::IN_TXN);
  if (db_ != nullptr && db_->scheduler() != nullptr) {
    const CooperativeSchedulerStats sched_stats = db_->scheduler()->GetStats();
    ctx.resolved_worker_threads = sched_stats.compute_cores;
    ctx.resolved_olap_max_cores = sched_stats.olap_max_cores;
  }

  auto val_res = GucRegistry::Instance().ExecuteShow(stmt.name, ctx);
  if (!val_res.ok()) {
    return val_res.status();
  }

  QueryResult res;
  res.command_tag = "SHOW";
  res.columns.push_back(ColumnSchema{stmt.name, LogicalType{TypeId::TEXT}});
  res.rows.push_back({Value::MakeText(std::move(val_res).value())});
  return res;
}

Session::~Session() {
  // Always abort & destroy any uncommitted catalog overlay BEFORE
  // `TxnManager::Abort()` releases MDL/row locks in `LockManager`, unregister
  // from `NotificationBroker`, and unregister from `SessionRegistry` ONLY AFTER
  // locks are released cleanly.
  AbortAndResetExplicitTxn("disconnect");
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
      .txn_id = active_txn_ ? active_txn_->txn_id() : 0,
      .query_id = query_id,
      .workload_tier = tier,
  };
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
  switch (txn_state_) {
    case TxnState::IDLE:
      return 'I';
    case TxnState::IN_TXN:
      return 'T';
    case TxnState::FAILED_TXN:
      return 'E';
  }
  return 'I';
}

uint64_t Session::active_txn_id() const noexcept {
  return active_txn_ ? active_txn_->txn_id() : 0;
}

bool Session::IsTxnEndStatement(const ast::Statement& stmt) noexcept {
  return stmt.kind == ast::StmtKind::COMMIT ||
         stmt.kind == ast::StmtKind::ROLLBACK;
}

bool Session::IsRollbackToSavepointStatement(
    const ast::Statement& stmt) noexcept {
  return stmt.kind == ast::StmtKind::ROLLBACK_TO_SAVEPOINT;
}

bool Session::IsLockFreeAdminSelect(const ast::Statement& stmt) {
  if (stmt.kind != ast::StmtKind::SELECT) {
    return false;
  }
  const std::unordered_set<std::string_view> empty_ctes;
  return IsLockFreeSelectNode(static_cast<const ast::SelectStmt&>(stmt),
                              empty_ctes);
}

Status Session::CheckReadOnlyReject(const ast::Statement& stmt,
                                    AccessMode mode) {
  if (mode != AccessMode::READ_ONLY) {
    return Status::Ok();
  }

  switch (stmt.kind) {
    case ast::StmtKind::SELECT: {
      const auto& sel = static_cast<const ast::SelectStmt&>(stmt);
      if (!sel.locking_clauses.empty()) {
        return Status::Error(
            SqlState::READ_ONLY_SQL_TRANSACTION,
            "cannot execute SELECT FOR UPDATE/SHARE in a read-only "
            "transaction");
      }
      return Status::Ok();
    }
    case ast::StmtKind::INSERT:
      return Status::Error(SqlState::READ_ONLY_SQL_TRANSACTION,
                           "cannot execute INSERT in a read-only transaction");
    case ast::StmtKind::UPDATE:
      return Status::Error(SqlState::READ_ONLY_SQL_TRANSACTION,
                           "cannot execute UPDATE in a read-only transaction");
    case ast::StmtKind::DELETE:
      return Status::Error(SqlState::READ_ONLY_SQL_TRANSACTION,
                           "cannot execute DELETE in a read-only transaction");
    case ast::StmtKind::COPY: {
      const auto& copy = static_cast<const ast::CopyStmt&>(stmt);
      if (copy.is_from) {
        return Status::Error(
            SqlState::READ_ONLY_SQL_TRANSACTION,
            "cannot execute COPY FROM in a read-only transaction");
      }
      if (copy.query != nullptr) {
        return CheckReadOnlyReject(*copy.query, mode);
      }
      return Status::Ok();
    }
    case ast::StmtKind::CREATE_SCHEMA:
    case ast::StmtKind::DROP_SCHEMA:
    case ast::StmtKind::ALTER_SCHEMA:
    case ast::StmtKind::CREATE_TYPE:
    case ast::StmtKind::DROP_TYPE:
    case ast::StmtKind::CREATE_VIEW:
    case ast::StmtKind::DROP_VIEW:
    case ast::StmtKind::ALTER_VIEW:
    case ast::StmtKind::CREATE_TABLE:
    case ast::StmtKind::CREATE_TABLE_AS:
    case ast::StmtKind::ALTER_TABLE:
    case ast::StmtKind::DROP_TABLE:
    case ast::StmtKind::TRUNCATE:
    case ast::StmtKind::CREATE_INDEX:
    case ast::StmtKind::DROP_INDEX:
    case ast::StmtKind::CREATE_SEQUENCE:
    case ast::StmtKind::ALTER_SEQUENCE:
    case ast::StmtKind::DROP_SEQUENCE:
    case ast::StmtKind::CREATE_STATISTICS:
    case ast::StmtKind::DROP_STATISTICS:
      return Status::Errorf(SqlState::READ_ONLY_SQL_TRANSACTION,
                            "cannot execute {} in a read-only transaction",
                            StmtBlockRejectionName(stmt.kind));
    case ast::StmtKind::EXPLAIN: {
      // Plain `EXPLAIN <DML>` only builds and prints the physical plan without
      // mutating storage, so PostgreSQL permits it even in `READ ONLY`.
      // `EXPLAIN ANALYZE <DML>` executes the plan and must fail with `25006`,
      // whereas `EXPLAIN ANALYZE SELECT` remains permitted.
      const auto& exp = static_cast<const ast::ExplainStmt&>(stmt);
      if (exp.analyze && exp.inner != nullptr) {
        return CheckReadOnlyReject(*exp.inner, mode);
      }
      return Status::Ok();
    }
    default:
      return Status::Ok();
  }
}

Status Session::FailInTxn(Status err) {
  if (txn_state_ == TxnState::IN_TXN) {
    txn_state_ = TxnState::FAILED_TXN;
  }
  return err;
}

Status Session::HandleParseError(Status err) {
  // PostgreSQL aborts an active transaction block even on syntax (`42601`),
  // unsupported-feature (`0A000`), or parse-time numeric overflow (`22003`)
  // failures.
  if (txn_state_ == TxnState::IN_TXN) {
    txn_state_ = TxnState::FAILED_TXN;
  } else if (txn_state_ == TxnState::FAILED_TXN &&
             (err.sql_state() == SqlState::FEATURE_NOT_SUPPORTED ||
              err.sql_state() == SqlState::NUMERIC_OUT_OF_RANGE)) {
    // Valid PostgreSQL SQL that RockSQL rejects at parse time with `0A000`
    // or `22003` would be ignored with `25P02` in an already-failed
    // transaction block.
    return Status::Error(
        SqlState::IN_FAILED_SQL_TRANSACTION,
        "current transaction is aborted, commands ignored until end of "
        "transaction block");
  }
  return err;
}

bool Session::NeedsSafeSnapshot(const Transaction* txn) const noexcept {
  return txn != nullptr && db_ != nullptr && db_->txn_manager() != nullptr &&
         txn->isolation_level() == IsolationLevel::SERIALIZABLE &&
         txn->is_read_only() && txn->is_deferrable() &&
         !txn->safe_snapshot_exempt();
}

Status Session::EnsureSafeSnapshot(Transaction* txn) {
  if (!NeedsSafeSnapshot(txn)) {
    return Status::Ok();
  }

  // Callers MUST invoke `EnsureSafeSnapshot()` strictly BEFORE acquiring any
  // MDL locks for the statement (and before any prior query has acquired MDL)
  // so sleeping on `SsiManager::State::cv` holds zero MDL locks and cannot
  // deadlock against concurrent RW transactions running DDL before committing.
  return db_->txn_manager()->AcquireSafeSnapshot(txn, activity_.get());
}

void Session::SyncActivityTxnState() noexcept {
  const uint64_t cur_txn_id = active_txn_ ? active_txn_->txn_id() : 0;
  ScopedLogContext::SetTxnId(cur_txn_id);

  if (!activity_) {
    return;
  }

  // Update `xact_start` / `backend_xid` / `backend_xmin` ONLY when the active
  // explicit transaction ID actually changes so statements inside `IN_TXN`
  // preserve the original `BEGIN` timestamp in `pg_stat_activity.xact_start`.
  // When `active_txn_` is unchanged, still refresh `backend_xmin` in case
  // `READ COMMITTED` or `SET TRANSACTION` updated `read_ts()`.
  if (cur_txn_id == activity_txn_id_) {
    if (active_txn_) {
      activity_->SetBackendXmin(active_txn_->read_ts());
    }
    return;
  }

  activity_txn_id_ = cur_txn_id;
  if (cur_txn_id != 0) {
    activity_->OnTransactionStart(cur_txn_id, active_txn_->read_ts());
  } else {
    activity_->OnTransactionEnd();
  }
}

std::string_view Session::IdleStateName() const noexcept {
  switch (txn_state_) {
    case TxnState::IDLE:
      return "idle";
    case TxnState::IN_TXN:
      return "idle in transaction";
    case TxnState::FAILED_TXN:
      return "idle in transaction (aborted)";
  }
  return "idle";
}

void Session::RefreshIdleInTxnTimer() noexcept {
  idle_in_txn_since_ns_ = (txn_state_ != TxnState::IDLE) ? NowSteadyNs() : 0;
}

void Session::OnNonQueryProtocolStepEnd() noexcept {
  if (activity_) {
    activity_->SetWorkloadTier(nullptr);
    activity_->UpdateStateAndQuery(IdleStateName(), std::nullopt,
                                   /*update_query_start=*/false);
  }
  RefreshIdleInTxnTimer();
}

void Session::OnIdleInTransactionTimeout() {
  AbortAndResetExplicitTxn("idle_in_transaction_timeout");
  if (activity_) {
    activity_->MarkTerminated();
    activity_->SetWorkloadTier(nullptr);
    activity_->UpdateStateAndQuery("idle", std::nullopt,
                                   /*update_query_start=*/false);
  }
}

void Session::AbortForTermination() {
  AbortAndResetExplicitTxn("terminated");
  if (activity_) {
    if (!activity_->IsTerminated()) {
      activity_->MarkTerminated();
    }
    activity_->SetWorkloadTier(nullptr);
    activity_->UpdateStateAndQuery("idle", std::nullopt,
                                   /*update_query_start=*/false);
  }
}

Status Session::CheckSessionAliveAndIdleTimeout() {
  if (activity_ && activity_->IsTerminated()) {
    AbortForTermination();
    return Status::Error(SqlState::ADMIN_SHUTDOWN,
                         "terminating connection due to administrator command");
  }

  if (txn_state_ != TxnState::IDLE &&
      config_.effective().idle_in_txn_timeout_ms > 0 &&
      idle_in_txn_since_ns_ != 0) {
    constexpr uint64_t kMaxTimeoutNs =
        static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) /
        1'000'000ULL;
    const uint64_t clamped_ms =
        std::min(config_.effective().idle_in_txn_timeout_ms, kMaxTimeoutNs);
    const int64_t timeout_ns = static_cast<int64_t>(clamped_ms * 1'000'000ULL);

    if ((NowSteadyNs() - idle_in_txn_since_ns_) >= timeout_ns) {
      OnIdleInTransactionTimeout();
      return Status::Error(
          SqlState::IDLE_IN_TRANSACTION_SESSION_TIMEOUT,
          "terminating connection due to idle-in-transaction timeout");
    }
  }

  return Status::Ok();
}

Session::Portal::Portal() = default;
Session::Portal::~Portal() = default;
Session::Portal::Portal(Portal&&) noexcept = default;
Session::Portal& Session::Portal::operator=(Portal&&) noexcept = default;

void Session::Portal::ResetMaterializedState() noexcept {
  materialized_columns.clear();
  materialized_chunks.clear();
  materialized_command_tag.clear();
  chunk_cursor = 0;
  row_in_chunk_cursor = 0;
  materialized_pool.reset();
  materialized_query_pool.reset();
}

void Session::Portal::ReleaseMaterializedPayload() noexcept {
  materialized_chunks.clear();
  chunk_cursor = 0;
  row_in_chunk_cursor = 0;
  materialized_pool.reset();
  materialized_query_pool.reset();
}

void Session::BeginStreamingStatementActivity(std::string_view sql_text) {
  if (activity_ != nullptr) {
    activity_->BeginStatementExecution(
        config_.effective().statement_timeout_ms);
    activity_->UpdateStateAndQuery("active", sql_text,
                                   /*update_query_start=*/true);
  }
}

void Session::EndStreamingStatementActivity() noexcept {
  if (activity_ != nullptr) {
    activity_->EndStatementExecution();
    SyncActivityTxnState();
    activity_->UpdateStateAndQuery(IdleStateName(), std::nullopt,
                                   /*update_query_start=*/false);
  }
  RefreshIdleInTxnTimer();
}

void Session::FinalizeActiveCopyLifecycle(bool reset_simple_stream) noexcept {
  if (active_copy_from_simple_stream_) {
    if (simple_stream_ != nullptr) {
      if (simple_stream_->stmt_activity_armed) {
        EndStreamingStatementActivity();
        simple_stream_->stmt_activity_armed = false;
      }
      if (reset_simple_stream ||
          simple_stream_->next_idx >= simple_stream_->stmts.size()) {
        simple_stream_.reset();
      }
    }
  } else if (active_portal_exec_armed_) {
    EndStreamingStatementActivity();
    active_portal_exec_armed_ = false;
  }

  active_copy_from_simple_stream_ = false;
  active_copy_sql_.clear();
  active_copy_portal_name_.clear();
}

void Session::AbortActiveCopy(bool fail_in_txn) noexcept {
  if (active_copy_in_ != nullptr) {
    active_copy_in_->Abort(fail_in_txn, "session_abort");
    active_copy_in_.reset();
    FinalizeActiveCopyLifecycle(/*reset_simple_stream=*/true);
  }
  if (active_copy_out_ != nullptr) {
    active_copy_out_->Abort(fail_in_txn);
    active_copy_out_.reset();
    FinalizeActiveCopyLifecycle(/*reset_simple_stream=*/true);
  }
}

Status Session::FeedCopyInChunk(std::string_view bytes) {
  if (active_copy_in_ == nullptr) {
    return Status::Error(SqlState::PROTOCOL_VIOLATION,
                         "no active COPY FROM STDIN session");
  }
  Status st = active_copy_in_->FeedChunk(bytes);
  if (!st.ok()) {
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - active_copy_started_at_)
            .count();
    const std::string_view proto =
        active_copy_from_simple_stream_ ? "simple" : "extended";
    LogQueryError(proto, active_copy_sql_, last_txn_id_, st, elapsed_ms);
  }
  return st;
}

Result<QueryResult> Session::FinishCopyIn() {
  if (active_copy_in_ == nullptr) {
    return Status::Error(SqlState::PROTOCOL_VIOLATION,
                         "no active COPY FROM STDIN session");
  }

  std::unique_ptr<copy::CopyInSession> copy_in = std::move(active_copy_in_);
  auto res = copy_in->Finish();
  copy_in.reset();

  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - active_copy_started_at_)
          .count();
  const std::string_view proto =
      active_copy_from_simple_stream_ ? "simple" : "extended";

  if (!res.ok()) {
    if (res.status().sql_state() == SqlState::ADMIN_SHUTDOWN) {
      AbortForTermination();
    }
    LogQueryError(proto, active_copy_sql_, last_txn_id_, res.status(),
                  elapsed_ms);
    FinalizeActiveCopyLifecycle(/*reset_simple_stream=*/true);
    return res.status();
  }

  if (!active_copy_from_simple_stream_ && !active_copy_portal_name_.empty()) {
    if (auto it = portals_.find(active_copy_portal_name_);
        it != portals_.end()) {
      it->second.materialized_command_tag = res.value().command_tag;
      it->second.executed = true;
      it->second.failed_status.reset();
    }
  }

  if (ShouldLogQueryComplete(elapsed_ms)) {
    LogQueryComplete(proto, active_copy_sql_, last_txn_id_,
                     res.value().command_tag, res.value().rows_affected,
                     elapsed_ms);
  }
  FinalizeActiveCopyLifecycle(/*reset_simple_stream=*/false);
  return res;
}

void Session::AbortCopyIn(bool fail_in_txn, std::string_view reason) noexcept {
  if (active_copy_in_ == nullptr) {
    return;
  }
  std::unique_ptr<copy::CopyInSession> copy_in = std::move(active_copy_in_);
  copy_in->Abort(fail_in_txn, reason);
  copy_in.reset();
  FinalizeActiveCopyLifecycle(/*reset_simple_stream=*/true);
}

Result<bool> Session::PullCopyOutChunk(std::string* out_bytes,
                                       std::string* out_command_tag) {
  if (active_copy_out_ == nullptr) {
    return Status::Error(SqlState::PROTOCOL_VIOLATION,
                         "no active COPY TO STDOUT session");
  }

  auto res = active_copy_out_->PullNextChunk(out_bytes, out_command_tag);
  if (!res.ok()) {
    active_copy_out_.reset();
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - active_copy_started_at_)
            .count();
    const std::string_view proto =
        active_copy_from_simple_stream_ ? "simple" : "extended";
    if (res.status().sql_state() == SqlState::ADMIN_SHUTDOWN) {
      AbortForTermination();
    }
    LogQueryError(proto, active_copy_sql_, last_txn_id_, res.status(),
                  elapsed_ms);
    FinalizeActiveCopyLifecycle(/*reset_simple_stream=*/true);
    return res.status();
  }

  if (res.value()) {
    active_copy_out_.reset();
    const std::string tag =
        (out_command_tag != nullptr) ? *out_command_tag : std::string("COPY 0");
    if (!active_copy_from_simple_stream_ && !active_copy_portal_name_.empty()) {
      if (auto it = portals_.find(active_copy_portal_name_);
          it != portals_.end()) {
        it->second.materialized_command_tag = tag;
        it->second.executed = true;
        it->second.failed_status.reset();
      }
    }
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - active_copy_started_at_)
            .count();
    const std::string_view proto =
        active_copy_from_simple_stream_ ? "simple" : "extended";
    if (ShouldLogQueryComplete(elapsed_ms)) {
      LogQueryComplete(proto, active_copy_sql_, last_txn_id_, tag, /*rows=*/0,
                       elapsed_ms);
    }
    FinalizeActiveCopyLifecycle(/*reset_simple_stream=*/false);
  }
  return res;
}

void Session::AbortCopyOut(bool fail_in_txn) noexcept {
  if (active_copy_out_ == nullptr) {
    return;
  }
  std::unique_ptr<copy::CopyOutSession> copy_out = std::move(active_copy_out_);
  copy_out->Abort(fail_in_txn);
  copy_out.reset();
  FinalizeActiveCopyLifecycle(/*reset_simple_stream=*/true);
}

void Session::AbortAndResetExplicitTxn(std::string_view reason) {
  // Always close and abort any active wire COPY session, Simple Query stream,
  // and all streaming portals (both `IN_TXN` and `IDLE`) strictly BEFORE
  // aborting/destroying `active_txn_` so zero `TxnIterator`s outlive their
  // owning `Transaction`.
  AbortActiveCopy(/*fail_in_txn=*/false);
  AbortSimpleQueryStream();
  (void)CloseAllStreamingPortals(/*abort_txns=*/true);

  if (active_txn_) {
    const uint64_t txn_id = active_txn_->txn_id();

    if (db_ != nullptr && db_->txn_manager() != nullptr) {
      db_->txn_manager()->Abort(active_txn_.get());
    }
    RSQL_LOG(TXN, DEBUG, "txn_rollback", KV("conn_id", conn_id_),
             KV("txn_id", txn_id), KV("reason", reason));
    active_txn_.reset();
  }

  // Restore transactional GUC, session-default, and `LISTEN / NOTIFY` staging
  // snapshots captured at `BEGIN` so aborted transactions leave zero leaked
  // mutations or phantom notifications.
  config_.OnRollback();
  if (notify_state_ != nullptr) {
    notify_state_->OnRollback();
  }
  SyncApplicationName();

  txn_state_ = TxnState::IDLE;
  idle_in_txn_since_ns_ = 0;
  SyncActivityTxnState();
  portals_.clear();
}

Status Session::BeginChainedTxn(TxnCharacteristics chars) {
  TxnManager* txn_mgr = db_->txn_manager();

  // Lazy per-statement MDL: chained transactions start with ZERO MDL locks so
  // unrelated tables never contend across transaction boundaries.
  std::unique_ptr<Transaction> txn = txn_mgr->Begin(
      chars.isolation_level, chars.access_mode, chars.deferrable, conn_id_);
  if (!txn) {
    txn_state_ = TxnState::IDLE;
    idle_in_txn_since_ns_ = 0;
    SyncActivityTxnState();
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session failed to begin chained transaction");
  }

  active_txn_ = std::move(txn);
  txn_state_ = TxnState::IN_TXN;
  config_.OnBegin();
  if (notify_state_ != nullptr) {
    notify_state_->OnBegin();
  }
  last_txn_id_ = active_txn_->txn_id();
  SyncActivityTxnState();

  RSQL_LOG(TXN, DEBUG, "txn_begin", KV("conn_id", conn_id_),
           KV("txn_id", active_txn_->txn_id()),
           KV("read_ts", active_txn_->read_ts()),
           KV("isolation", session_detail::IsolationLevelName(
                               active_txn_->isolation_level())),
           KV("access_mode",
              session_detail::AccessModeName(active_txn_->access_mode())),
           KV("deferrable", active_txn_->is_deferrable()), KV("chained", true));
  return Status::Ok();
}

Result<QueryResult> Session::ExecuteRollbackToSavepoint(std::string_view name) {
  if (!active_txn_) {
    return FailInTxn(Status::Error(
        SqlState::INTERNAL_ERROR,
        "Session missing active transaction on ROLLBACK TO SAVEPOINT"));
  }

  // Resolve the savepoint's stack index BEFORE unwinding `active_txn_` so we
  // know the exact index into our parallel `savepoint_session_chars_`,
  // `savepoint_gucs_`, and `Catalog`'s overlay savepoint stacks, and which
  // portals (created strictly after that savepoint) must be closed.
  const std::optional<size_t> target_idx =
      active_txn_->FindSavepointIndex(name);
  if (!target_idx.has_value()) {
    return FailInTxn(Status::Errorf(SqlState::INVALID_SAVEPOINT_SPECIFICATION,
                                    "savepoint \"{}\" does not exist", name));
  }

  // Enforce `active_iterators_ == 0` strictly BEFORE `RollbackToSavepoint`:
  //   1. Abort any streaming portal created strictly AFTER the target savepoint
  //      (it is about to be erased below anyway, so never drain it).
  //   2. For surviving pre-savepoint portals holding a live `IN_TXN` stream:
  //      - In `FAILED_TXN`, abort the stream without calling `CommitStatement()`
  //        and reset `executed = false` so the portal can cleanly re-run after
  //        savepoint recovery.
  //      - In `IN_TXN`, materialize remaining rows under the portal's snapshot
  //        so it stays readable after `ROLLBACK TO SAVEPOINT`.
  std::vector<std::string> to_materialize;
  for (auto& [pname, portal] : portals_) {
    if (portal.stream == nullptr || portal.stream->is_idle_autocommit()) {
      continue;
    }
    if (portal.created_at_savepoint_depth > *target_idx) {
      AbortStreamingState(portal.stream.get(), /*fail_in_txn=*/false);
      portal.stream.reset();
    } else if (txn_state_ == TxnState::FAILED_TXN) {
      AbortStreamingState(portal.stream.get(), /*fail_in_txn=*/false);
      portal.stream.reset();
      portal.executed = false;
      portal.failed_status.reset();
    } else {
      to_materialize.push_back(pname);
    }
  }

  for (const std::string& pname : to_materialize) {
    if (Status mat_st = MaterializePortalStream(pname); !mat_st.ok()) {
      return mat_st;
    }
  }

  if (Status st = active_txn_->RollbackToSavepoint(name); !st.ok()) {
    return FailInTxn(std::move(st));
  }

  // Unwind `SessionConfig`'s parallel savepoint stacks to `target_idx`,
  // keeping the target savepoint's snapshot alive so repeated `ROLLBACK TO`
  // calls remain idempotent.
  config_.OnRollbackToSavepoint(*target_idx);
  if (notify_state_ != nullptr) {
    notify_state_->OnRollbackToSavepoint(*target_idx);
    assert(notify_state_->savepoint_depth() == active_txn_->savepoint_depth());
  }
  SyncApplicationName();
  assert(config_.savepoint_depth() == active_txn_->savepoint_depth());

  // Close portals bound strictly after the target savepoint while preserving
  // portals created at or before it (`created_at_savepoint_depth <= target_idx`).
  const size_t target_depth = *target_idx;
  for (auto it = portals_.begin(); it != portals_.end();) {
    if (it->second.created_at_savepoint_depth > target_depth) {
      it = portals_.erase(it);
    } else {
      ++it;
    }
  }

  // `ROLLBACK TO SAVEPOINT` recovers an aborted (`FAILED_TXN` / `'E'`) block
  // back to active `IN_TXN` (`'T'`) while keeping pre-savepoint MDL/row locks.
  txn_state_ = TxnState::IN_TXN;

  RSQL_LOG(TXN, DEBUG, "txn_rollback_to_savepoint", KV("conn_id", conn_id_),
           KV("txn_id", active_txn_->txn_id()), KV("savepoint", name),
           KV("depth", active_txn_->savepoint_depth()));
  return QueryResult{.command_tag = "ROLLBACK"};
}

Result<QueryResult> Session::ExecuteAbortOrRollback(bool chain,
                                                    std::string_view reason) {
  const TxnCharacteristics prev_chars = active_txn_
                                            ? active_txn_->characteristics()
                                            : config_.default_txn_chars();

  AbortAndResetExplicitTxn(reason);

  if (chain) {
    if (Status st = BeginChainedTxn(prev_chars); !st.ok()) {
      return st;
    }
  }

  return QueryResult{.command_tag = "ROLLBACK"};
}

Result<std::vector<QueryResult>> Session::Execute(std::string_view sql) {
  active_query_id_ = NextQueryId();
  ScopedLogContext log_ctx_guard(MakeLogContext(
      active_query_id_, WorkloadTierName(WorkloadTier::L0_OLTP)));

  if (db_ == nullptr || db_->catalog() == nullptr ||
      db_->txn_manager() == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session::Execute called on uninitialized Database");
  }

  const auto started_at = std::chrono::steady_clock::now();
  last_txn_id_ = active_txn_ ? active_txn_->txn_id() : 0;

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
      Status err = FailInTxn(
          Status::Error(SqlState::INTERNAL_ERROR,
                        "Session::Execute encountered null parsed statement"));
      LogQueryError("simple", sql, last_txn_id_, err, elapsed_ms());
      return err;
    }

    auto stmt_res = ExecuteStatement(*stmt);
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
    const ExecContext* exec_ctx, PlanCacheState* plan_cache) {
  auto dispatch = [&]() -> Result<QueryResult> {
    switch (txn_state_) {
      case TxnState::FAILED_TXN:
        return ExecuteInFailedTxnState(stmt);
      case TxnState::IN_TXN:
        return ExecuteInActiveTxnState(stmt, param_type_hints, exec_ctx,
                                       plan_cache);
      case TxnState::IDLE:
        return ExecuteInIdleState(stmt, param_type_hints, exec_ctx, plan_cache);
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
  return res;
}

Result<QueryResult> Session::ExecuteInFailedTxnState(
    const ast::Statement& stmt) {
  // `ROLLBACK TO [SAVEPOINT] <name>` is the sole non-ending command allowed in
  // `FAILED_TXN` (`'E'`), unwinding buffered writes and recovering to `'T'`
  // (or raising `3B001` while remaining in `'E'` if the savepoint is missing).
  if (stmt.kind == ast::StmtKind::ROLLBACK_TO_SAVEPOINT) {
    const auto& rb_sp = static_cast<const ast::RollbackToSavepointStmt&>(stmt);
    return ExecuteRollbackToSavepoint(rb_sp.name);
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
    return ExecuteAbortOrRollback(chain, chain ? "abort_chain" : "rollback");
  }

  return Status::Error(
      SqlState::IN_FAILED_SQL_TRANSACTION,
      "current transaction is aborted, commands ignored until end of "
      "transaction block");
}

Result<QueryResult> Session::ExecuteInIdleState(
    const ast::Statement& stmt,
    const std::vector<LogicalType>* param_type_hints,
    const ExecContext* exec_ctx, PlanCacheState* plan_cache) {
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
      if (Status close_st = CloseAllStreamingPortals(/*abort_txns=*/false);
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
    const auto& begin_stmt = static_cast<const ast::BeginStmt&>(stmt);
    const TxnCharacteristics& def_chars = config_.default_txn_chars();
    const IsolationLevel iso =
        begin_stmt.isolation_level.value_or(def_chars.isolation_level);
    const AccessMode mode =
        begin_stmt.access_mode.value_or(def_chars.access_mode);
    const bool deferrable =
        begin_stmt.deferrable.value_or(def_chars.deferrable);

    if (activity_) {
      if (Status st = activity_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    // Lazy per-statement MDL: `BEGIN` acquires ZERO metadata locks so long-lived
    // explicit transactions touching `t1` never block DDL on unrelated tables.
    std::unique_ptr<Transaction> txn =
        txn_mgr->Begin(iso, mode, deferrable, conn_id_);
    if (!txn) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Session::Execute failed to begin transaction");
    }

    active_txn_ = std::move(txn);
    txn_state_ = TxnState::IN_TXN;
    config_.OnBegin();
    if (notify_state_ != nullptr) {
      notify_state_->OnBegin();
    }
    last_txn_id_ = active_txn_->txn_id();
    SyncActivityTxnState();

    RSQL_LOG(TXN, DEBUG, "txn_begin", KV("conn_id", conn_id_),
             KV("txn_id", active_txn_->txn_id()),
             KV("read_ts", active_txn_->read_ts()),
             KV("isolation", session_detail::IsolationLevelName(
                                 active_txn_->isolation_level())),
             KV("access_mode",
                session_detail::AccessModeName(active_txn_->access_mode())),
             KV("deferrable", active_txn_->is_deferrable()));
    return QueryResult{.command_tag = "BEGIN"};
  }

  if (stmt.kind == ast::StmtKind::COMMIT) {
    const auto& commit_stmt = static_cast<const ast::CommitStmt&>(stmt);
    if (commit_stmt.chain) {
      return Status::Error(
          SqlState::NO_ACTIVE_SQL_TRANSACTION,
          "COMMIT AND CHAIN can only be used in transaction blocks");
    }
    portals_.clear();
    return QueryResult{.command_tag = "COMMIT"};
  }

  if (stmt.kind == ast::StmtKind::ROLLBACK) {
    const auto& rb_stmt = static_cast<const ast::RollbackStmt&>(stmt);
    if (rb_stmt.chain) {
      return Status::Error(
          SqlState::NO_ACTIVE_SQL_TRANSACTION,
          "ROLLBACK AND CHAIN can only be used in transaction blocks");
    }
    portals_.clear();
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

  if (stmt.kind == ast::StmtKind::LISTEN) {
    const auto& listen_stmt = static_cast<const ast::ListenStmt&>(stmt);
    if (Status st = ValidateNotifyChannel(listen_stmt.channel); !st.ok()) {
      return st;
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
        return st;
      }
    }
    if (notify_state_ != nullptr) {
      notify_state_->StageOrApplyUnlisten(unlisten_stmt.channel,
                                          unlisten_stmt.unlisten_all);
    }
    return QueryResult{.command_tag = "UNLISTEN"};
  }

  if (stmt.kind == ast::StmtKind::NOTIFY) {
    const auto& notify_stmt = static_cast<const ast::NotifyStmt&>(stmt);
    if (Status st = ValidateNotifyChannel(notify_stmt.channel); !st.ok()) {
      return st;
    }
    if (Status st = ValidateNotifyPayload(notify_stmt.payload); !st.ok()) {
      return st;
    }
    if (notify_state_ != nullptr) {
      notify_state_->StageOrApplyNotify(notify_stmt.channel,
                                        notify_stmt.payload);
    }
    return QueryResult{.command_tag = "NOTIFY"};
  }

  // ---------------------------------------------------------------------------
  // DDL (`CREATE/DROP TABLE`, `CREATE/DROP INDEX`)
  // ---------------------------------------------------------------------------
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
    auto gc_res = db_->RunVacuum();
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
    const auto& copy_stmt = static_cast<const ast::CopyStmt&>(stmt);
    if (copy_stmt.is_from) {
      auto open_res = copy::CopyInSession::Open(this, copy_stmt,
                                                /*allow_wire_stdin=*/false);
      if (!open_res.ok()) {
        return open_res.status();
      }
      return open_res.value()->ExecuteFromFile();
    }
    auto open_res = copy::CopyOutSession::Open(this, copy_stmt,
                                               /*allow_wire_stdout=*/false);
    if (!open_res.ok()) {
      return open_res.status();
    }
    return open_res.value()->ExecuteToFile();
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
                                   exec_ctx, plan_cache);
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
    const ExecContext* exec_ctx, PlanCacheState* plan_cache) {
  TxnManager* txn_mgr = db_->txn_manager();

  // ---------------------------------------------------------------------------
  // Transaction Control in IN_TXN (`'T'`)
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::BEGIN) {
    txn_state_ = TxnState::FAILED_TXN;
    return Status::Error(SqlState::ACTIVE_SQL_TRANSACTION,
                         "there is already a transaction in progress");
  }

  if (stmt.kind == ast::StmtKind::ROLLBACK) {
    const auto& rb_stmt = static_cast<const ast::RollbackStmt&>(stmt);
    return ExecuteAbortOrRollback(
        rb_stmt.chain, rb_stmt.chain ? "rollback_chain" : "rollback");
  }

  if (stmt.kind == ast::StmtKind::COMMIT) {
    if (!active_txn_) {
      AbortAndResetExplicitTxn("missing_active_txn");
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Session missing active transaction on COMMIT");
    }

    const auto& commit_stmt = static_cast<const ast::CommitStmt&>(stmt);
    const uint64_t txn_id = active_txn_->txn_id();
    const TxnCharacteristics prev_chars = active_txn_->characteristics();
    last_txn_id_ = txn_id;

    // Close and finalize any suspended `IN_TXN` streaming portals (releasing
    // all open `TxnIterator`s and committing their statement locks/writes)
    // strictly BEFORE `TxnManager::Commit()` runs.
    if (Status close_st = CloseAllStreamingPortals(/*abort_txns=*/false);
        !close_st.ok()) {
      AbortAndResetExplicitTxn("commit_failed");
      return close_st;
    }

    const size_t write_count = active_txn_->write_count();

    // Attempt atomic MVCC + transactional catalog commit BEFORE
    // `CompleteCommittedTransaction()` releases MDL/row locks in `LockManager`.
    // Regardless of whether Commit succeeds or fails (e.g. `40001` / `23505`),
    // PostgreSQL ends the transaction block, clears open portals, and restores
    // `'I'` (without chaining on commit failure).
    Status commit_st =
        txn_mgr->Commit(active_txn_.get(), db_->catalog(), activity_.get());
    if (!commit_st.ok()) {
      AbortAndResetExplicitTxn("commit_failed");
      return commit_st;
    }

    RSQL_LOG(TXN, DEBUG, "txn_commit", KV("conn_id", conn_id_),
             KV("txn_id", txn_id), KV("writes", write_count),
             KV("global_ts", txn_mgr->CurrentTimestamp()));

    active_txn_.reset();

    // Commit persists `SET` mutations into `session`, discards `SET LOCAL`
    // overrides (`effective = session`), and commits staged `LISTEN / NOTIFY`
    // ops strictly AFTER RocksDB MVCC commit succeeds so awakened listeners
    // immediately observe all committed writes.
    config_.OnCommit();
    if (notify_state_ != nullptr) {
      notify_state_->OnCommit();
    }
    SyncApplicationName();
    portals_.clear();

    if (commit_stmt.chain) {
      SyncActivityTxnState();
      if (Status chain_st = BeginChainedTxn(prev_chars); !chain_st.ok()) {
        return chain_st;
      }
      return QueryResult{.command_tag = "COMMIT"};
    }

    txn_state_ = TxnState::IDLE;
    idle_in_txn_since_ns_ = 0;
    SyncActivityTxnState();
    return QueryResult{.command_tag = "COMMIT"};
  }

  if (stmt.kind == ast::StmtKind::ROLLBACK_TO_SAVEPOINT) {
    const auto& rb_sp = static_cast<const ast::RollbackToSavepointStmt&>(stmt);
    return ExecuteRollbackToSavepoint(rb_sp.name);
  }

  // Drain and close any suspended `IN_TXN` streaming portals BEFORE running any
  // interleaved statement (preserving each portal's pre-statement snapshot and
  // guaranteeing `active_iterators_ == 0` before `Savepoint`, `BeginStatement`,
  // `CommitStatement`, or `RollbackStatement`).
  if (Status mat_st = MaterializeSuspendedInTxnPortals(); !mat_st.ok()) {
    return mat_st;
  }

  if (stmt.kind == ast::StmtKind::SAVEPOINT) {
    if (!active_txn_) {
      return FailInTxn(
          Status::Error(SqlState::INTERNAL_ERROR,
                        "Session missing active transaction on SAVEPOINT"));
    }

    const auto& sp_stmt = static_cast<const ast::SavepointStmt&>(stmt);

    // Keep `SessionConfig`'s savepoint stack strictly parallel to
    // `active_txn_`'s savepoint stack so `ROLLBACK TO` restores pre-savepoint
    // defaults, GUCs, and DDLs.
    config_.OnSavepoint();
    if (notify_state_ != nullptr) {
      notify_state_->OnSavepoint();
    }
    active_txn_->Savepoint(sp_stmt.name);
    assert(config_.savepoint_depth() == active_txn_->savepoint_depth());
    if (notify_state_ != nullptr) {
      assert(notify_state_->savepoint_depth() ==
             active_txn_->savepoint_depth());
    }

    RSQL_LOG(TXN, DEBUG, "txn_savepoint", KV("conn_id", conn_id_),
             KV("txn_id", active_txn_->txn_id()), KV("savepoint", sp_stmt.name),
             KV("depth", active_txn_->savepoint_depth()));
    return QueryResult{.command_tag = "SAVEPOINT"};
  }

  if (stmt.kind == ast::StmtKind::RELEASE_SAVEPOINT) {
    if (!active_txn_) {
      return FailInTxn(Status::Error(
          SqlState::INTERNAL_ERROR,
          "Session missing active transaction on RELEASE SAVEPOINT"));
    }

    const auto& rel_sp = static_cast<const ast::ReleaseSavepointStmt&>(stmt);
    const std::optional<size_t> target_idx =
        active_txn_->FindSavepointIndex(rel_sp.name);
    if (!target_idx.has_value()) {
      return FailInTxn(Status::Errorf(SqlState::INVALID_SAVEPOINT_SPECIFICATION,
                                      "savepoint \"{}\" does not exist",
                                      rel_sp.name));
    }

    if (Status st = active_txn_->ReleaseSavepoint(rel_sp.name); !st.ok()) {
      return FailInTxn(std::move(st));
    }

    // Truncate `SessionConfig`'s savepoint stack without reverting live values
    // so changes made inside the released savepoint persist into the enclosing
    // scope.
    config_.OnReleaseSavepoint(*target_idx);
    if (notify_state_ != nullptr) {
      notify_state_->OnReleaseSavepoint(*target_idx);
      assert(notify_state_->savepoint_depth() ==
             active_txn_->savepoint_depth());
    }
    assert(config_.savepoint_depth() == active_txn_->savepoint_depth());

    // Clamp surviving portals' depths down to `target_idx` so rolling back a
    // future sibling savepoint at `target_idx` will not mistakenly drop portals
    // created before that sibling savepoint.
    for (auto& [portal_name, portal] : portals_) {
      (void)portal_name;
      portal.created_at_savepoint_depth =
          std::min(portal.created_at_savepoint_depth, *target_idx);
    }

    RSQL_LOG(TXN, DEBUG, "txn_release_savepoint", KV("conn_id", conn_id_),
             KV("txn_id", active_txn_->txn_id()), KV("savepoint", rel_sp.name),
             KV("depth", active_txn_->savepoint_depth()));
    return QueryResult{.command_tag = "RELEASE"};
  }

  if (stmt.kind == ast::StmtKind::SET_TRANSACTION) {
    if (!active_txn_) {
      return FailInTxn(Status::Error(
          SqlState::INTERNAL_ERROR,
          "Session missing active transaction on SET TRANSACTION"));
    }

    const auto& set_txn = static_cast<const ast::SetTransactionStmt&>(stmt);
    if (Status st = txn_mgr->SetTransactionCharacteristics(
            active_txn_.get(), set_txn.isolation_level, set_txn.access_mode,
            set_txn.deferrable);
        !st.ok()) {
      return FailInTxn(std::move(st));
    }
    return QueryResult{.command_tag = "SET"};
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
  if (stmt.kind == ast::StmtKind::LISTEN) {
    const auto& listen_stmt = static_cast<const ast::ListenStmt&>(stmt);
    if (Status st = ValidateNotifyChannel(listen_stmt.channel); !st.ok()) {
      return FailInTxn(std::move(st));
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
        return FailInTxn(std::move(st));
      }
    }
    if (notify_state_ != nullptr) {
      notify_state_->StageOrApplyUnlisten(unlisten_stmt.channel,
                                          unlisten_stmt.unlisten_all);
    }
    return QueryResult{.command_tag = "UNLISTEN"};
  }

  if (stmt.kind == ast::StmtKind::NOTIFY) {
    const auto& notify_stmt = static_cast<const ast::NotifyStmt&>(stmt);
    if (Status st = ValidateNotifyChannel(notify_stmt.channel); !st.ok()) {
      return FailInTxn(std::move(st));
    }
    if (Status st = ValidateNotifyPayload(notify_stmt.payload); !st.ok()) {
      return FailInTxn(std::move(st));
    }
    if (notify_state_ != nullptr) {
      notify_state_->StageOrApplyNotify(notify_stmt.channel,
                                        notify_stmt.payload);
    }
    return QueryResult{.command_tag = "NOTIFY"};
  }

  // ---------------------------------------------------------------------------
  // Disallowed Inside Explicit Transaction: `VACUUM` & `ANALYZE`
  // ---------------------------------------------------------------------------
  // Non-transactional maintenance commands cannot participate in explicit MVCC
  // commit/rollback semantics and transition the block to `FAILED_TXN` (`'E'`).
  if (stmt.kind == ast::StmtKind::VACUUM ||
      stmt.kind == ast::StmtKind::ANALYZE) {
    txn_state_ = TxnState::FAILED_TXN;
    return Status::Errorf(SqlState::FEATURE_NOT_SUPPORTED,
                          "{} cannot run inside a transaction block",
                          StmtBlockRejectionName(stmt.kind));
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
    if (!active_txn_) {
      txn_state_ = TxnState::FAILED_TXN;
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Session missing active transaction");
    }

    if (Status ro_st = CheckReadOnlyReject(stmt, active_txn_->access_mode());
        !ro_st.ok()) {
      return FailInTxn(std::move(ro_st));
    }

    auto explain_res =
        ExecuteExplain(stmt, active_txn_.get(), param_type_hints, exec_ctx);
    if (!explain_res.ok()) {
      active_txn_->RollbackStatement();
      if (explain_res.status().sql_state() == SqlState::ADMIN_SHUTDOWN) {
        AbortForTermination();
      } else {
        txn_state_ = TxnState::FAILED_TXN;
      }
      return explain_res.status();
    }
    return explain_res;
  }

  // ---------------------------------------------------------------------------
  // `COPY ... FROM/TO '<file>'` Inside `IN_TXN`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::COPY) {
    const auto& copy_stmt = static_cast<const ast::CopyStmt&>(stmt);
    if (copy_stmt.is_from) {
      auto open_res = copy::CopyInSession::Open(this, copy_stmt,
                                                /*allow_wire_stdin=*/false);
      if (!open_res.ok()) {
        return open_res.status();
      }
      return open_res.value()->ExecuteFromFile();
    }
    auto open_res = copy::CopyOutSession::Open(this, copy_stmt,
                                               /*allow_wire_stdout=*/false);
    if (!open_res.ok()) {
      return open_res.status();
    }
    return open_res.value()->ExecuteToFile();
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
                                   exec_ctx, plan_cache);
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
    const ExecContext* exec_ctx, PlanCacheState* plan_cache) {
  auto prepared_res = PreparePlanForExecution(stmt, txn, param_type_hints,
                                              exec_ctx, plan_cache);
  if (!prepared_res.ok()) {
    return prepared_res.status();
  }
  PreparedExecutionPlan prepared = std::move(prepared_res).value();

  if (prepared.point_plan != nullptr) {
    ExecContext effective_ctx =
        BuildExecContext(exec_ctx, /*allow_parallel=*/false);
    const int64_t now_usecs = datetime_utils::CurrentUtcPgUsecs();
    if (effective_ctx.config.txn_start_pg_usecs == 0) {
      effective_ctx.config.txn_start_pg_usecs =
          (txn != nullptr) ? txn->start_pg_usecs() : now_usecs;
    }
    if (effective_ctx.config.stmt_start_pg_usecs == 0) {
      effective_ctx.config.stmt_start_pg_usecs = now_usecs;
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
      result.rows.push_back(std::move(row));
    }
    result.command_tag = session_detail::FormatPlanCommandTag(
        /*root=*/nullptr, BoundStmtKind::SELECT, /*rows_affected=*/0,
        result.rows.size());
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
  result.rows = exec->TakeResultRows();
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
