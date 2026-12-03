// =============================================================================
// server/session.cpp — Per-Session SQL Execution & Transaction State Machine
// =============================================================================
//
// Implements `Session`'s lifecycle, activity/timeout tracking, Simple Query
// execution loop, PostgreSQL transaction state machine (`IDLE` / `IN_TXN` /
// `FAILED_TXN`), and MVCC plan execution. Related modules live in:
//   - `src/server/session_guc.cpp`      (GUC parsing/formatting, SET/SHOW/RESET)
//   - `src/server/session_ddl.cpp`      (table-level MDL, DDL, ANALYZE, EXPLAIN)
//   - `src/server/session_extended.cpp` (PostgreSQL v3 Extended Query protocol)
// =============================================================================

#include "server/session.hpp"
#include "server/session_internal.hpp"

#include <fmt/format.h>
#include <spdlog/spdlog.h>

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
#include "common/logging.hpp"
#include "common/session_activity.hpp"
#include "common/status.hpp"
#include "execution/exec_context.hpp"
#include "execution/pipeline.hpp"
#include "execution/tuple_utils.hpp"
#include "function/function_registry.hpp"
#include "optimizer/optimizer.hpp"
#include "parser/ast.hpp"
#include "parser/parser.hpp"
#include "planner/physical_plan.hpp"
#include "planner/planner.hpp"
#include "server/database.hpp"
#include "server/wire_codec.hpp"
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
         kind == ast::StmtKind::DROP_TABLE ||
         kind == ast::StmtKind::TRUNCATE ||
         kind == ast::StmtKind::CREATE_INDEX ||
         kind == ast::StmtKind::DROP_INDEX ||
         kind == ast::StmtKind::CREATE_SEQUENCE ||
         kind == ast::StmtKind::ALTER_SEQUENCE ||
         kind == ast::StmtKind::DROP_SEQUENCE;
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
bool IsLockFreeSelectNode(const ast::SelectStmt& sel,
                          const std::unordered_set<std::string_view>& outer_ctes);

bool IsLockFreeExpr(const ast::Expr* expr,
                    const std::unordered_set<std::string_view>& ctes) {
  if (expr == nullptr) {
    return true;
  }

  switch (expr->kind) {
    case ast::ExprKind::LITERAL:
    case ast::ExprKind::PARAM:
    case ast::ExprKind::COLUMN_REF:
    case ast::ExprKind::STAR:
    case ast::ExprKind::DEFAULT_VALUE:
      return true;

    case ast::ExprKind::UNARY_OP:
      return IsLockFreeExpr(
          static_cast<const ast::UnaryOpExpr&>(*expr).arg.get(), ctes);

    case ast::ExprKind::BINARY_OP: {
      const auto& bin = static_cast<const ast::BinaryOpExpr&>(*expr);
      return IsLockFreeExpr(bin.left.get(), ctes) &&
             IsLockFreeExpr(bin.right.get(), ctes);
    }

    case ast::ExprKind::BOOL_OP: {
      const auto& bo = static_cast<const ast::BoolOpExpr&>(*expr);
      for (const auto& arg : bo.args) {
        if (!IsLockFreeExpr(arg.get(), ctes)) {
          return false;
        }
      }
      return true;
    }

    case ast::ExprKind::NULL_TEST:
      return IsLockFreeExpr(
          static_cast<const ast::NullTestExpr&>(*expr).arg.get(), ctes);

    case ast::ExprKind::TYPE_CAST: {
      const auto& tc = static_cast<const ast::TypeCastExpr&>(*expr);
      // `'t'::regclass` resolves user tables via `Catalog::GetTable`.
      if (tc.is_regclass) {
        return false;
      }
      return IsLockFreeExpr(tc.arg.get(), ctes);
    }

    case ast::ExprKind::CASE: {
      const auto& cs = static_cast<const ast::CaseExpr&>(*expr);
      if (!IsLockFreeExpr(cs.arg.get(), ctes) ||
          !IsLockFreeExpr(cs.else_expr.get(), ctes)) {
        return false;
      }
      for (const auto& w : cs.whens) {
        if (!IsLockFreeExpr(w.cond.get(), ctes) ||
            !IsLockFreeExpr(w.result.get(), ctes)) {
          return false;
        }
      }
      return true;
    }

    case ast::ExprKind::COALESCE: {
      const auto& co = static_cast<const ast::CoalesceExpr&>(*expr);
      for (const auto& arg : co.args) {
        if (!IsLockFreeExpr(arg.get(), ctes)) {
          return false;
        }
      }
      return true;
    }

    case ast::ExprKind::FUNC_CALL: {
      const auto& fc = static_cast<const ast::FuncCallExpr&>(*expr);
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
      if (fn != nullptr &&
          fn->volatility == FunctionVolatility::CATALOG_DEPENDENT) {
        return false;
      }
      for (const auto& arg : fc.args) {
        if (!IsLockFreeExpr(arg.get(), ctes)) {
          return false;
        }
      }
      if (!IsLockFreeExpr(fc.agg_filter.get(), ctes)) {
        return false;
      }
      if (fc.over != nullptr) {
        for (const auto& p : fc.over->partition_by) {
          if (!IsLockFreeExpr(p.get(), ctes)) return false;
        }
        for (const auto& ob : fc.over->order_by) {
          if (!IsLockFreeExpr(ob.expr.get(), ctes)) return false;
        }
        if (fc.over->frame.has_value()) {
          if (!IsLockFreeExpr(fc.over->frame->start.offset.get(), ctes) ||
              !IsLockFreeExpr(fc.over->frame->end.offset.get(), ctes)) {
            return false;
          }
        }
      }
      return true;
    }

    case ast::ExprKind::GROUPING_FUNC: {
      const auto& gf = static_cast<const ast::GroupingFuncExpr&>(*expr);
      for (const auto& arg : gf.args) {
        if (!IsLockFreeExpr(arg.get(), ctes)) {
          return false;
        }
      }
      return true;
    }

    case ast::ExprKind::SUBQUERY: {
      const auto& sub = static_cast<const ast::SubqueryExpr&>(*expr);
      return IsLockFreeExpr(sub.test_expr.get(), ctes) &&
             sub.subquery != nullptr &&
             IsLockFreeSelectNode(*sub.subquery, ctes);
    }
  }
  return false;
}

bool IsLockFreeTableRef(const ast::TableRef& tr,
                        const std::unordered_set<std::string_view>& ctes) {
  if (tr.schema_name.empty() && ctes.contains(tr.table_name)) {
    return true;
  }

  // Only explicitly schema-qualified `pg_catalog.pg_stat_activity` and
  // `pg_catalog.pg_locks` are guaranteed by `BindCatalogOrVirtualTable` to
  // bypass `public.*` lookup and resolve strictly to thread-safe live virtual
  // snapshots (`SessionRegistry::Snapshot()` / `LockManager::Snapshot()`)
  // without touching persistent user-table metadata — letting operators inspect
  // blocking lock chains immediately without waiting on MDL or `DEFERRABLE`.
  return tr.schema_name == "pg_catalog" &&
         (tr.table_name == "pg_stat_activity" || tr.table_name == "pg_locks");
}

bool IsLockFreeTableExpr(const ast::TableExpr* te,
                         const std::unordered_set<std::string_view>& ctes) {
  if (te == nullptr) {
    return true;
  }

  switch (te->kind) {
    case ast::TableExprKind::TABLE_REF:
      return IsLockFreeTableRef(
          static_cast<const ast::TableRefExpr&>(*te).ref, ctes);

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
      if (!IsLockFreeExpr(e.get(), ctes)) return false;
    }
    for (const auto& c : item.children) {
      if (!is_lock_free_gs(c)) return false;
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
      if (!IsLockFreeExpr(p.get(), ctes)) return false;
    }
    for (const auto& ob : wd.order_by) {
      if (!IsLockFreeExpr(ob.expr.get(), ctes)) return false;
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

// Recursively scans `node` (including INLJ inner index scans and precompiled
// `BoundSubqueryExpr::compiled_plan` subplans) to find the maximum
// `created_commit_ts` among all secondary/unique indexes referenced by the
// physical plan. Used to gate cached Generic Plan reuse under older
// `REPEATABLE READ` / `SERIALIZABLE` snapshots.
uint64_t CollectPlanMaxIndexCreatedCommitTs(const PhysicalPlanNode& node) {
  uint64_t max_ts = 0;

  if (node.kind == PhysicalPlanKind::INDEX_SCAN) {
    const auto& iscan = static_cast<const PhysicalIndexScanNode&>(node);
    if (iscan.spec.index.has_value()) {
      max_ts = std::max(max_ts, iscan.spec.index->created_commit_ts);
    }
  }

  for (const auto& child : node.children) {
    if (child != nullptr) {
      max_ts = std::max(max_ts, CollectPlanMaxIndexCreatedCommitTs(*child));
    }
  }

  ForEachPhysicalNodeExpr(
      node,
      [&](const BoundExpr& root_expr) {
        VisitBoundExpr(root_expr, [&](const BoundExpr& expr) {
          if (expr.kind == BoundExprKind::SUBQUERY) {
            const auto& sub = static_cast<const BoundSubqueryExpr&>(expr);
            if (sub.compiled_plan != nullptr) {
              max_ts = std::max(
                  max_ts,
                  CollectPlanMaxIndexCreatedCommitTs(*sub.compiled_plan));
            }
          }
        });
      },
      /*include_epq_predicates=*/true);

  return max_ts;
}

// Captures the current monotonic optimizer statistics version for each
// referenced base table (already sorted & deduplicated by `table_id`).
std::vector<std::pair<uint32_t, uint64_t>> CollectTableStatsVersions(
    const std::vector<std::shared_ptr<const TableCatalogEntry>>& tables,
    const Catalog* catalog) {
  std::vector<std::pair<uint32_t, uint64_t>> versions;
  if (catalog == nullptr) {
    return versions;
  }

  versions.reserve(tables.size());
  for (const auto& tbl : tables) {
    if (tbl != nullptr) {
      versions.emplace_back(tbl->table_id,
                            catalog->GetTableStatsVersion(tbl->table_id));
    }
  }
  return versions;
}

// Returns true if any referenced table has a secondary/unique index whose
// `created_commit_ts > snapshot_read_ts`. When true, a newly compiled Generic
// Plan is NOT persisted into `PlanCacheState::generic_plan` so an older
// `REPEATABLE READ` snapshot can never poison future transactions with a
// degraded `SeqScan` plan.
bool AnyIndexHiddenBySnapshot(
    const std::vector<std::shared_ptr<const TableCatalogEntry>>& tables,
    uint64_t snapshot_read_ts) noexcept {
  for (const auto& tbl : tables) {
    if (tbl == nullptr) {
      continue;
    }
    for (const IndexCatalogEntry& idx : tbl->indexes) {
      if (idx.created_commit_ts > snapshot_read_ts) {
        return true;
      }
    }
  }
  return false;
}

}  // namespace

namespace session_detail {

Result<std::unique_ptr<PhysicalPlanNode>> BuildPhysicalPlan(
    const BoundStatement& bound, const Catalog* catalog,
    uint64_t snapshot_read_ts) {
  auto logical_res = Planner::CreateLogicalPlan(bound);
  if (!logical_res.ok()) {
    return logical_res.status();
  }

  std::unique_ptr<LogicalPlanNode> optimized = Planner::OptimizeLogicalPlan(
      std::move(logical_res).value(), catalog, snapshot_read_ts);

  return Planner::CreatePhysicalPlan(*optimized, catalog, snapshot_read_ts);
}

Result<std::unique_ptr<PipelineExecutor>> ExecutePhysicalPlanInTxn(
    const PhysicalPlanNode& physical_plan, Transaction* txn, Catalog* catalog,
    bool collect_telemetry, const ExecContext* exec_ctx,
    double* out_elapsed_ms) {
  ExecContext run_ctx;
  if (exec_ctx != nullptr) {
    run_ctx = *exec_ctx;
  }
  const int64_t now_usecs = datetime_utils::CurrentUtcPgUsecs();
  if (run_ctx.txn_start_pg_usecs == 0) {
    run_ctx.txn_start_pg_usecs =
        (txn != nullptr) ? txn->start_pg_usecs() : now_usecs;
  }
  if (run_ctx.stmt_start_pg_usecs == 0) {
    run_ctx.stmt_start_pg_usecs = now_usecs;
  }

  auto exec_res = PipelineBuilder::BuildExecutor(
      physical_plan, txn, catalog, collect_telemetry, &run_ctx);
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
        session_->gucs_.effective.statement_timeout_ms);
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
    : db_(db), conn_id_(init.conn_id) {
  if (db_ != nullptr) {
    reset_gucs_.statement_timeout_ms = db_->config().statement_timeout_ms;
    reset_gucs_.idle_in_txn_timeout_ms =
        db_->config().idle_in_transaction_timeout_ms;
    reset_gucs_.lock_timeout_ms = db_->config().lock_timeout_ms;
    reset_gucs_.work_mem_bytes = db_->config().work_mem_bytes;
    reset_gucs_.max_parallel_workers_per_gather =
        db_->config().max_parallel_workers_per_gather;
    reset_gucs_.enable_runtime_filter = db_->config().enable_runtime_filter;
    if (conn_id_ == 0 && db_->session_registry() != nullptr) {
      conn_id_ = db_->session_registry()->AllocateEmbeddedPid();
    }
  }
  reset_gucs_.application_name = init.application_name;
  if (!init.timezone.empty()) {
    if (auto tz_res = ResolveTimeZone(init.timezone); tz_res.ok()) {
      reset_gucs_.timezone_spec = std::move(tz_res).value();
      reset_gucs_.timezone = reset_gucs_.timezone_spec->name();
    }
  }
  gucs_ = GucFrame{reset_gucs_, reset_gucs_};

  activity_ = std::make_shared<SessionActivity>(
      conn_id_, init.secret_key, std::move(init.user),
      std::move(init.database), std::move(init.application_name),
      std::move(init.client_addr));
  if (db_ != nullptr && db_->session_registry() != nullptr) {
    db_->session_registry()->Register(activity_);
  }
}

Session::~Session() {
  // Always abort & destroy any uncommitted catalog overlay BEFORE
  // `TxnManager::Abort()` releases MDL/row locks in `LockManager`, and
  // unregister from `SessionRegistry` ONLY AFTER locks are released cleanly.
  AbortAndResetExplicitTxn("disconnect");
  if (db_ != nullptr && db_->session_registry() != nullptr &&
      activity_ != nullptr) {
    db_->session_registry()->Unregister(activity_->pid());
  }
}

bool Session::ShouldLogQueryComplete(double elapsed_ms) const noexcept {
  const uint64_t threshold_ms =
      (db_ != nullptr) ? db_->config().slow_query_ms : 0;
  const bool is_slow =
      (threshold_ms > 0 && elapsed_ms >= static_cast<double>(threshold_ms));
  return is_slow || spdlog::should_log(spdlog::level::debug);
}

void Session::LogQueryComplete(std::string_view protocol, std::string_view sql,
                               uint64_t txn_id, std::string_view tag,
                               uint64_t rows, double elapsed_ms) const {
  const uint64_t threshold_ms =
      (db_ != nullptr) ? db_->config().slow_query_ms : 0;
  const bool is_slow =
      (threshold_ms > 0 && elapsed_ms >= static_cast<double>(threshold_ms));
  const bool need_debug = spdlog::should_log(spdlog::level::debug);

  // Skip SQL string sanitization completely on fast queries in INFO mode.
  if (!is_slow && !need_debug) {
    return;
  }

  const std::string sql_summary = FormatSqlForLog(sql);
  if (need_debug) {
    spdlog::debug(
        "query_complete protocol={} conn_id={} txn_id={} tag=\"{}\" rows={} "
        "elapsed_ms={:.2f} sql=\"{}\"",
        protocol, conn_id_, txn_id, tag, rows, elapsed_ms, sql_summary);
  }

  if (is_slow) {
    spdlog::warn(
        "slow_query protocol={} conn_id={} txn_id={} tag=\"{}\" rows={} "
        "elapsed_ms={:.2f} threshold_ms={} sql=\"{}\"",
        protocol, conn_id_, txn_id, tag, rows, elapsed_ms, threshold_ms,
        sql_summary);
  }
}

void Session::LogQueryError(std::string_view protocol, std::string_view sql,
                            uint64_t txn_id, const Status& err,
                            double elapsed_ms) const {
  const SqlState state = err.sql_state();
  spdlog::level::level_enum level = spdlog::level::debug;
  if (state == SqlState::INTERNAL_ERROR) {
    level = spdlog::level::err;
  } else if (state == SqlState::SERIALIZATION_FAILURE ||
             state == SqlState::PROTOCOL_VIOLATION) {
    level = spdlog::level::warn;
  }

  if (!spdlog::should_log(level)) {
    return;
  }

  spdlog::log(
      level,
      "query_error protocol={} conn_id={} txn_id={} sqlstate={} "
      "elapsed_ms={:.2f} msg=\"{}\" sql=\"{}\"",
      protocol, conn_id_, txn_id, SqlStateCode(state), elapsed_ms,
      err.message(), FormatSqlForLog(sql));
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
      return Status::Error(
          SqlState::READ_ONLY_SQL_TRANSACTION,
          "cannot execute INSERT in a read-only transaction");
    case ast::StmtKind::UPDATE:
      return Status::Error(
          SqlState::READ_ONLY_SQL_TRANSACTION,
          "cannot execute UPDATE in a read-only transaction");
    case ast::StmtKind::DELETE:
      return Status::Error(
          SqlState::READ_ONLY_SQL_TRANSACTION,
          "cannot execute DELETE in a read-only transaction");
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
      return Status::Errorf(
          SqlState::READ_ONLY_SQL_TRANSACTION,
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
  if (!activity_) {
    return;
  }

  // Update `xact_start` / `backend_xid` ONLY when the active explicit
  // transaction ID actually changes so statements inside `IN_TXN` preserve
  // the original `BEGIN` timestamp in `pg_stat_activity.xact_start`.
  const uint64_t cur_txn_id = active_txn_ ? active_txn_->txn_id() : 0;
  if (cur_txn_id == activity_txn_id_) {
    return;
  }

  activity_txn_id_ = cur_txn_id;
  if (cur_txn_id != 0) {
    activity_->OnTransactionStart(cur_txn_id);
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
  idle_in_txn_since_ns_ =
      (txn_state_ != TxnState::IDLE) ? NowSteadyNs() : 0;
}

void Session::OnNonQueryProtocolStepEnd() noexcept {
  if (activity_) {
    activity_->UpdateStateAndQuery(IdleStateName(), std::nullopt,
                                   /*update_query_start=*/false);
  }
  RefreshIdleInTxnTimer();
}

void Session::OnIdleInTransactionTimeout() {
  AbortAndResetExplicitTxn("idle_in_transaction_timeout");
  if (activity_) {
    activity_->MarkTerminated();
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
    activity_->UpdateStateAndQuery("idle", std::nullopt,
                                   /*update_query_start=*/false);
  }
}

Status Session::CheckSessionAliveAndIdleTimeout() {
  if (activity_ && activity_->IsTerminated()) {
    AbortForTermination();
    return Status::Error(
        SqlState::ADMIN_SHUTDOWN,
        "terminating connection due to administrator command");
  }

  if (txn_state_ != TxnState::IDLE &&
      gucs_.effective.idle_in_txn_timeout_ms > 0 &&
      idle_in_txn_since_ns_ != 0) {
    constexpr uint64_t kMaxTimeoutNs =
        static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) /
        1'000'000ULL;
    const uint64_t clamped_ms =
        std::min(gucs_.effective.idle_in_txn_timeout_ms, kMaxTimeoutNs);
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

void Session::BeginStreamingStatementActivity(std::string_view sql_text) {
  if (activity_ != nullptr) {
    activity_->BeginStatementExecution(gucs_.effective.statement_timeout_ms);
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

void Session::AbortAndResetExplicitTxn(std::string_view reason) {
  // Always close and abort any active Simple Query stream and all streaming
  // portals (both `IN_TXN` and `IDLE`) strictly BEFORE aborting/destroying
  // `active_txn_` so zero `TxnIterator`s outlive their owning `Transaction`.
  AbortSimpleQueryStream();
  (void)CloseAllStreamingPortals(/*abort_txns=*/true);

  if (active_txn_) {
    const uint64_t txn_id = active_txn_->txn_id();

    // Discard any uncommitted transactional catalog overlay strictly BEFORE
    // `TxnManager::Abort()` releases MDL/row locks in `LockManager`, so no
    // woken waiter can ever observe uncommitted DDL state.
    if (db_ != nullptr && db_->catalog() != nullptr) {
      db_->catalog()->AbortTxnOverlay(txn_id);
    }

    if (db_ != nullptr && db_->txn_manager() != nullptr) {
      db_->txn_manager()->Abort(active_txn_.get());
    }
    spdlog::debug("txn_rollback conn_id={} txn_id={} reason={}", conn_id_,
                  txn_id, reason);
    active_txn_.reset();
  }

  // `SET SESSION CHARACTERISTICS` is transactional in PostgreSQL: when an
  // explicit transaction aborts (full ROLLBACK, failed COMMIT, or disconnect),
  // restore the session defaults saved when that transaction began.
  if (txn_saved_session_chars_.has_value()) {
    session_default_txn_chars_ = *txn_saved_session_chars_;
    txn_saved_session_chars_.reset();
  }
  savepoint_session_chars_.clear();

  // Restore transactional GUC snapshot (`SET` and `SET LOCAL`) captured at
  // `BEGIN` so aborted transactions leave zero leaked GUC mutations.
  if (txn_saved_gucs_.has_value()) {
    gucs_ = *txn_saved_gucs_;
    txn_saved_gucs_.reset();
  }
  savepoint_gucs_.clear();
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
  std::unique_ptr<Transaction> txn =
      txn_mgr->Begin(chars.isolation_level, chars.access_mode,
                     chars.deferrable, conn_id_);
  if (!txn) {
    txn_state_ = TxnState::IDLE;
    idle_in_txn_since_ns_ = 0;
    SyncActivityTxnState();
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session failed to begin chained transaction");
  }

  active_txn_ = std::move(txn);
  txn_state_ = TxnState::IN_TXN;
  txn_saved_session_chars_ = session_default_txn_chars_;
  savepoint_session_chars_.clear();
  txn_saved_gucs_ = gucs_;
  savepoint_gucs_.clear();
  last_txn_id_ = active_txn_->txn_id();
  SyncActivityTxnState();

  spdlog::debug(
      "txn_begin conn_id={} txn_id={} read_ts={} isolation={} access_mode={} "
      "deferrable={} chained=true",
      conn_id_, active_txn_->txn_id(), active_txn_->read_ts(),
      session_detail::IsolationLevelName(active_txn_->isolation_level()),
      session_detail::AccessModeName(active_txn_->access_mode()),
      active_txn_->is_deferrable());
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
    return FailInTxn(Status::Errorf(
        SqlState::INVALID_SAVEPOINT_SPECIFICATION,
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
    if (portal.stream == nullptr || portal.stream->is_idle_autocommit) {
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

  if (db_ != nullptr && db_->catalog() != nullptr) {
    db_->catalog()->OnTxnRollbackToSavepoint(active_txn_->txn_id(),
                                             *target_idx);
  }

  // `savepoint_session_chars_` and `savepoint_gucs_` stay strictly parallel to
  // `Transaction`'s savepoint stack: index `i` captures the session defaults &
  // GUC frame active right before savepoint `i` was created. Restoring
  // `[target_idx]` and truncating to `target_idx + 1` keeps the target
  // savepoint's snapshot alive on the stack so repeated `ROLLBACK TO <name>`
  // calls remain idempotent.
  if (*target_idx < savepoint_session_chars_.size()) {
    session_default_txn_chars_ = savepoint_session_chars_[*target_idx];
    savepoint_session_chars_.resize(*target_idx + 1);
  }
  if (*target_idx < savepoint_gucs_.size()) {
    gucs_ = savepoint_gucs_[*target_idx];
    savepoint_gucs_.resize(*target_idx + 1);
    SyncApplicationName();
  }
  assert(savepoint_session_chars_.size() == active_txn_->savepoint_depth());
  assert(savepoint_gucs_.size() == active_txn_->savepoint_depth());

  // Close portals bound strictly after the target savepoint while preserving
  // portals created at or before it (`created_at_savepoint_depth <= target_idx`).
  std::erase_if(portals_, [target_depth = *target_idx](const auto& item) {
    return item.second.created_at_savepoint_depth > target_depth;
  });

  // `ROLLBACK TO SAVEPOINT` recovers an aborted (`FAILED_TXN` / `'E'`) block
  // back to active `IN_TXN` (`'T'`) while keeping pre-savepoint MDL/row locks.
  txn_state_ = TxnState::IN_TXN;

  spdlog::debug(
      "txn_rollback_to_savepoint conn_id={} txn_id={} savepoint=\"{}\" "
      "depth={}",
      conn_id_, active_txn_->txn_id(), name, active_txn_->savepoint_depth());
  return QueryResult{.command_tag = "ROLLBACK"};
}

Result<QueryResult> Session::ExecuteAbortOrRollback(bool chain,
                                                    std::string_view reason) {
  const TxnCharacteristics prev_chars =
      active_txn_ ? active_txn_->characteristics() : session_default_txn_chars_;

  AbortAndResetExplicitTxn(reason);

  if (chain) {
    if (Status st = BeginChainedTxn(prev_chars); !st.ok()) {
      return st;
    }
  }

  return QueryResult{.command_tag = "ROLLBACK"};
}

Result<std::vector<QueryResult>> Session::Execute(std::string_view sql) {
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
      Status err = Status::Error(
          SqlState::ADMIN_SHUTDOWN,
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
        total_rows +=
            !res.rows.empty() ? static_cast<uint64_t>(res.rows.size())
                              : res.rows_affected;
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
  // Activate this session's effective `search_path` for MDL extraction,
  // binding, planning, execution, and `pg_catalog` introspection functions.
  ScopedSearchPath search_path_guard(gucs_.effective.search_path);
  ScopedTimeZone tz_guard(gucs_.effective.timezone_spec);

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
    const bool chain =
        (stmt.kind == ast::StmtKind::COMMIT)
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
    const IsolationLevel iso = begin_stmt.isolation_level.value_or(
        session_default_txn_chars_.isolation_level);
    const AccessMode mode =
        begin_stmt.access_mode.value_or(session_default_txn_chars_.access_mode);
    const bool deferrable =
        begin_stmt.deferrable.value_or(session_default_txn_chars_.deferrable);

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
    txn_saved_session_chars_ = session_default_txn_chars_;
    savepoint_session_chars_.clear();
    txn_saved_gucs_ = gucs_;
    savepoint_gucs_.clear();
    last_txn_id_ = active_txn_->txn_id();
    SyncActivityTxnState();

    spdlog::debug(
        "txn_begin conn_id={} txn_id={} read_ts={} isolation={} access_mode={} "
        "deferrable={}",
        conn_id_, active_txn_->txn_id(), active_txn_->read_ts(),
        session_detail::IsolationLevelName(active_txn_->isolation_level()),
        session_detail::AccessModeName(active_txn_->access_mode()),
        active_txn_->is_deferrable());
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
    spdlog::warn(
        "set_transaction_outside_txn conn_id={} "
        "msg=\"SET TRANSACTION can only be used in transaction blocks\"",
        conn_id_);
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

  // ---------------------------------------------------------------------------
  // DDL (`CREATE/DROP TABLE`, `CREATE/DROP INDEX`)
  // ---------------------------------------------------------------------------
  if (IsDdlStmt(stmt.kind)) {
    if (Status ro_st =
            CheckReadOnlyReject(stmt, session_default_txn_chars_.access_mode);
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
  // Holds `SHARE` MDL on the target table(s) so concurrent SELECT/DML runs
  // freely while DDL on those same tables serializes around `ANALYZE`.
  if (stmt.kind == ast::StmtKind::ANALYZE) {
    const uint64_t owner_id = txn_mgr->AllocateLockOwnerId();
    ScopedLockOwnerGuard owner_guard(txn_mgr->lock_manager(), owner_id);

    std::vector<MdlLockTarget> locked_targets;
    if (Status mdl_st = AcquireStatementMdl(owner_id, stmt,
                                            /*force_share=*/false,
                                            &locked_targets);
        !mdl_st.ok()) {
      return mdl_st;
    }
    return ExecuteAnalyze(stmt, &locked_targets);
  }

  // ---------------------------------------------------------------------------
  // `EXPLAIN [ANALYZE]` (Plan Formatting & Optional Telemetry Execution)
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::EXPLAIN) {
    if (Status ro_st =
            CheckReadOnlyReject(stmt, session_default_txn_chars_.access_mode);
        !ro_st.ok()) {
      return ro_st;
    }

    return ExecuteExplain(stmt, /*active_txn=*/nullptr, param_type_hints,
                          exec_ctx);
  }

  // ---------------------------------------------------------------------------
  // Auto-Commit DML / `SELECT`
  // ---------------------------------------------------------------------------
  if (Status ro_st =
          CheckReadOnlyReject(stmt, session_default_txn_chars_.access_mode);
      !ro_st.ok()) {
    return ro_st;
  }

  // Acquire table/index `SHARE` MDL across bind -> optimize -> plan -> execute
  // -> commit using a pre-allocated `owner_id` adopted into `Transaction` so
  // MDL locks and any row locks share the exact same `LockManager` owner ID.
  //
  // Lock-free admin SELECTs (`pg_catalog.pg_locks`,
  // `pg_catalog.pg_stat_activity`, `pg_cancel_backend`, `pg_sleep`) emit zero
  // MDL targets and skip `EnsureSafeSnapshot()` so monitoring never stalls.
  //
  // For `SERIALIZABLE READ ONLY DEFERRABLE`, start `Transaction` and finish
  // `EnsureSafeSnapshot()` FIRST before acquiring MDL so sleeping on
  // `SsiManager::State::cv` holds zero MDL locks and cannot deadlock against
  // concurrent RW DDL. For all other modes, acquire MDL strictly BEFORE
  // `txn_mgr->Begin(..., owner_id)` so `read_ts_` observes all committed DDL
  // on target tables.
  const uint64_t owner_id = txn_mgr->AllocateLockOwnerId();
  ScopedLockOwnerGuard owner_guard(txn_mgr->lock_manager(), owner_id);

  const bool lock_free_admin = IsLockFreeAdminSelect(stmt);
  const bool defer_mdl =
      !lock_free_admin &&
      session_default_txn_chars_.isolation_level ==
          IsolationLevel::SERIALIZABLE &&
      session_default_txn_chars_.access_mode == AccessMode::READ_ONLY &&
      session_default_txn_chars_.deferrable;

  if (lock_free_admin || defer_mdl) {
    if (activity_) {
      if (Status st = activity_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
  } else {
    if (Status mdl_st = AcquireStatementMdl(owner_id, stmt); !mdl_st.ok()) {
      return mdl_st;
    }
  }

  std::unique_ptr<Transaction> txn = txn_mgr->Begin(
      session_default_txn_chars_.isolation_level,
      session_default_txn_chars_.access_mode,
      session_default_txn_chars_.deferrable, conn_id_, owner_id);
  if (!txn) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session::Execute failed to begin transaction");
  }
  owner_guard.Disarm();
  last_txn_id_ = txn->txn_id();

  if (!lock_free_admin) {
    if (Status safe_st = EnsureSafeSnapshot(txn.get()); !safe_st.ok()) {
      txn_mgr->Abort(txn.get());
      if (safe_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
        AbortForTermination();
      }
      return safe_st;
    }

    if (defer_mdl) {
      if (Status mdl_st = AcquireStatementMdl(txn->txn_id(), stmt);
          !mdl_st.ok()) {
        txn_mgr->Abort(txn.get());
        if (mdl_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
          AbortForTermination();
        }
        return mdl_st;
      }
    }
  }

  auto exec_res = ExecutePlanInTxn(stmt, txn.get(), param_type_hints, exec_ctx,
                                   plan_cache);
  if (!exec_res.ok()) {
    txn_mgr->Abort(txn.get());
    return exec_res.status();
  }

  if (Status commit_st = txn_mgr->Commit(txn.get()); !commit_st.ok()) {
    txn_mgr->Abort(txn.get());
    return commit_st;
  }

  return exec_res;
}

Result<QueryResult> Session::ExecuteInActiveTxnState(
    const ast::Statement& stmt,
    const std::vector<LogicalType>* param_type_hints,
    const ExecContext* exec_ctx, PlanCacheState* plan_cache) {
  TxnManager* txn_mgr = db_->txn_manager();
  // Expose only this transaction's uncommitted DDL overlay to all catalog
  // lookups/allocations during statement execution inside `IN_TXN`.
  ScopedCatalogTxnView catalog_view(active_txn_ ? active_txn_->txn_id() : 0);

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
    Status commit_st = txn_mgr->Commit(active_txn_.get(), db_->catalog());
    if (!commit_st.ok()) {
      AbortAndResetExplicitTxn("commit_failed");
      return commit_st;
    }

    spdlog::debug("txn_commit conn_id={} txn_id={} writes={} global_ts={}",
                  conn_id_, txn_id, write_count, txn_mgr->CurrentTimestamp());

    active_txn_.reset();
    txn_saved_session_chars_.reset();
    savepoint_session_chars_.clear();

    // Commit persists `SET` mutations into `session` and discards `SET LOCAL`
    // overrides (`effective = session`), syncing `application_name` live.
    gucs_.effective = gucs_.session;
    txn_saved_gucs_.reset();
    savepoint_gucs_.clear();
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
      return FailInTxn(Status::Error(
          SqlState::INTERNAL_ERROR,
          "Session missing active transaction on SAVEPOINT"));
    }

    const auto& sp_stmt = static_cast<const ast::SavepointStmt&>(stmt);

    // Maintain `savepoint_session_chars_`, `savepoint_gucs_`, and `Catalog`'s
    // overlay savepoint stack strictly parallel to `active_txn_`'s savepoint
    // stack so `ROLLBACK TO` restores pre-savepoint defaults, GUCs, and DDLs.
    savepoint_session_chars_.push_back(session_default_txn_chars_);
    savepoint_gucs_.push_back(gucs_);
    active_txn_->Savepoint(sp_stmt.name);
    if (db_ != nullptr && db_->catalog() != nullptr) {
      db_->catalog()->OnTxnSavepoint(active_txn_->txn_id());
    }
    assert(savepoint_session_chars_.size() == active_txn_->savepoint_depth());
    assert(savepoint_gucs_.size() == active_txn_->savepoint_depth());

    spdlog::debug("txn_savepoint conn_id={} txn_id={} savepoint=\"{}\" depth={}",
                  conn_id_, active_txn_->txn_id(), sp_stmt.name,
                  active_txn_->savepoint_depth());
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
      return FailInTxn(Status::Errorf(
          SqlState::INVALID_SAVEPOINT_SPECIFICATION,
          "savepoint \"{}\" does not exist", rel_sp.name));
    }

    if (Status st = active_txn_->ReleaseSavepoint(rel_sp.name); !st.ok()) {
      return FailInTxn(std::move(st));
    }

    if (db_ != nullptr && db_->catalog() != nullptr) {
      db_->catalog()->OnTxnReleaseSavepoint(active_txn_->txn_id(), *target_idx);
    }

    // Truncate `savepoint_session_chars_` and `savepoint_gucs_` without
    // reverting live values so changes made inside the released savepoint
    // persist into the enclosing scope.
    if (*target_idx < savepoint_session_chars_.size()) {
      savepoint_session_chars_.resize(*target_idx);
    }
    if (*target_idx < savepoint_gucs_.size()) {
      savepoint_gucs_.resize(*target_idx);
    }
    assert(savepoint_session_chars_.size() == active_txn_->savepoint_depth());
    assert(savepoint_gucs_.size() == active_txn_->savepoint_depth());

    // Clamp surviving portals' depths down to `target_idx` so rolling back a
    // future sibling savepoint at `target_idx` will not mistakenly drop portals
    // created before that sibling savepoint.
    for (auto& [portal_name, portal] : portals_) {
      (void)portal_name;
      portal.created_at_savepoint_depth =
          std::min(portal.created_at_savepoint_depth, *target_idx);
    }

    spdlog::debug(
        "txn_release_savepoint conn_id={} txn_id={} savepoint=\"{}\" depth={}",
        conn_id_, active_txn_->txn_id(), rel_sp.name,
        active_txn_->savepoint_depth());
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
    if (!active_txn_) {
      txn_state_ = TxnState::FAILED_TXN;
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Session missing active transaction");
    }

    // Check read-only rejection (`25006`) strictly BEFORE acquiring
    // `AccessExclusiveLock` MDL so a `READ ONLY` transaction never blocks DDL
    // writers or triggers deadlock detection.
    if (Status ro_st = CheckReadOnlyReject(stmt, active_txn_->access_mode());
        !ro_st.ok()) {
      return FailInTxn(std::move(ro_st));
    }

    if (Status mdl_st = AcquireStatementMdl(active_txn_->txn_id(), stmt);
        !mdl_st.ok()) {
      active_txn_->RollbackStatement();
      if (mdl_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
        AbortForTermination();
        return mdl_st;
      }
      return FailInTxn(std::move(mdl_st));
    }

    // Mark the transaction as having consumed snapshot/catalog state (forbidding
    // subsequent `SET TRANSACTION` with `25001`), and refresh `READ COMMITTED`
    // `read_ts_` strictly AFTER acquiring `AccessExclusiveLock` MDL so
    // `CREATE INDEX` backfills observe `read_ts_ == global_ts_` on the table.
    active_txn_->MarkQueryExecuted();
    txn_mgr->BeginStatement(active_txn_.get());

    auto ddl_res = ExecuteDdlInTxn(stmt, exec_ctx);
    if (!ddl_res.ok()) {
      active_txn_->RollbackStatement();
      if (ddl_res.status().sql_state() == SqlState::ADMIN_SHUTDOWN) {
        AbortForTermination();
      } else {
        txn_state_ = TxnState::FAILED_TXN;
      }
      return ddl_res.status();
    }

    // Promote newly acquired `AccessExclusiveLock` MDL past `stmt_undo_mark`
    // even for pure-metadata DDL (`CREATE/DROP TABLE`, `DROP INDEX`) so a
    // later statement failure cannot unwind an earlier succeeded DDL's MDL,
    // while `ROLLBACK TO SAVEPOINT` still unwinds it cleanly.
    if (Status commit_stmt_st = active_txn_->CommitStatement();
        !commit_stmt_st.ok()) {
      active_txn_->RollbackStatement();
      if (commit_stmt_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
        AbortForTermination();
      } else {
        txn_state_ = TxnState::FAILED_TXN;
      }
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
  // DML & `SELECT` Inside `IN_TXN` (Lazy Per-Statement `SHARE` MDL)
  // ---------------------------------------------------------------------------
  if (!active_txn_) {
    txn_state_ = TxnState::FAILED_TXN;
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session missing active transaction");
  }

  if (Status ro_st = CheckReadOnlyReject(stmt, active_txn_->access_mode());
      !ro_st.ok()) {
    return FailInTxn(std::move(ro_st));
  }

  // Acquire a provably safe snapshot on the first snapshot-consuming query of
  // a `SERIALIZABLE READ ONLY DEFERRABLE` transaction strictly BEFORE
  // acquiring statement MDL so sleeping on `SsiManager::State::cv` holds zero
  // MDL locks and cannot deadlock against concurrent RW DDL.
  if (Status safe_st = EnsureSafeSnapshot(active_txn_.get()); !safe_st.ok()) {
    if (safe_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
      AbortForTermination();
      return safe_st;
    }
    return FailInTxn(std::move(safe_st));
  }

  if (Status mdl_st = AcquireStatementMdl(active_txn_->txn_id(), stmt);
      !mdl_st.ok()) {
    active_txn_->RollbackStatement();
    if (mdl_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
      AbortForTermination();
      return mdl_st;
    }
    return FailInTxn(std::move(mdl_st));
  }

  // Record that a snapshot-consuming query/DML ran in this transaction so any
  // subsequent `SET TRANSACTION` rejects with `25001`.
  active_txn_->MarkQueryExecuted();

  // Refresh statement snapshot `read_ts_` if `READ_COMMITTED`.
  txn_mgr->BeginStatement(active_txn_.get());

  auto exec_res = ExecutePlanInTxn(stmt, active_txn_.get(), param_type_hints,
                                   exec_ctx, plan_cache);
  if (!exec_res.ok()) {
    // Discard only the failing statement's buffered mutations and newly
    // acquired locks, then mark the explicit transaction block aborted (`'E'`)
    // until `ROLLBACK`/`COMMIT` (or abort immediately on `57P01`).
    active_txn_->RollbackStatement();
    if (exec_res.status().sql_state() == SqlState::ADMIN_SHUTDOWN) {
      AbortForTermination();
    } else {
      txn_state_ = TxnState::FAILED_TXN;
    }
    return exec_res.status();
  }

  return exec_res;
}

Result<Session::PreparedExecutionPlan> Session::PreparePlanForExecution(
    const ast::Statement& stmt, Transaction* txn,
    const std::vector<LogicalType>* param_type_hints,
    const ExecContext* exec_ctx, PlanCacheState* plan_cache) {
  Catalog* catalog = db_->catalog();

  auto make_prepared = [](std::shared_ptr<const PhysicalPlanNode> plan,
                          BoundStmtKind kind) {
    return PreparedExecutionPlan{std::move(plan), kind};
  };

  // Bypass persistent plan caching for Simple Query statements, non-DML/SELECT
  // statements, or transactions with staged uncommitted DDL overlays (so RYOW
  // sees uncommitted schema changes and `ROLLBACK` can never leave a poisoned
  // plan in cache).
  const bool cache_eligible =
      plan_cache != nullptr &&
      (stmt.kind == ast::StmtKind::SELECT ||
       stmt.kind == ast::StmtKind::INSERT ||
       stmt.kind == ast::StmtKind::UPDATE ||
       stmt.kind == ast::StmtKind::DELETE) &&
      !catalog->HasActiveTxnOverlay(txn->txn_id());

  if (!cache_eligible) {
    auto bound_res =
        (param_type_hints != nullptr)
            ? Binder::BindWithParams(stmt, *catalog, *param_type_hints, nullptr)
            : Binder::Bind(stmt, *catalog);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    std::unique_ptr<BoundStatement> bound = std::move(bound_res).value();

    // Acquire canonical `SHARE` sequence MDL (`TABLE < SEQUENCE`) for any
    // `IDENTITY` or `DEFAULT nextval(...)` sequences referenced by target table
    // columns on `INSERT` / `UPDATE`.
    if (Status seq_mdl_st = AcquirePostBindDmlSequenceMdl(txn->txn_id(), *bound);
        !seq_mdl_st.ok()) {
      return seq_mdl_st;
    }

    if (plan_cache != nullptr &&
        gucs_.effective.plan_cache_mode == PlanCacheMode::FORCE_CUSTOM_PLAN &&
        exec_ctx != nullptr && exec_ctx->params != nullptr &&
        !exec_ctx->params->empty()) {
      if (Status sub_st = SubstituteParamsInBoundStatement(bound.get(),
                                                           *exec_ctx->params);
          !sub_st.ok()) {
        return sub_st;
      }
    }

    auto physical_res =
        session_detail::BuildPhysicalPlan(*bound, catalog, txn->read_ts());
    if (!physical_res.ok()) {
      return physical_res.status();
    }
    return make_prepared(
        std::shared_ptr<const PhysicalPlanNode>(std::move(physical_res).value()),
        bound->kind);
  }

  // ---------------------------------------------------------------------------
  // PreparedStatement Plan Cache Validation (DDL Epoch, search_path, Stats)
  // ---------------------------------------------------------------------------
  const uint64_t cur_ddl_epoch = catalog->ddl_epoch();
  const std::vector<std::string>& cur_search_path = gucs_.effective.search_path;
  const std::string& cur_timezone = gucs_.effective.timezone;
  const std::vector<LogicalType> cur_param_types =
      (param_type_hints != nullptr) ? *param_type_hints
                                    : std::vector<LogicalType>{};

  auto stats_versions_match =
      [catalog](const std::vector<std::pair<uint32_t, uint64_t>>& recorded) {
        for (const auto& [table_id, ver] : recorded) {
          if (catalog->GetTableStatsVersion(table_id) != ver) {
            return false;
          }
        }
        return true;
      };

  const bool has_tracked_state =
      plan_cache->generic_plan.has_value() || plan_cache->warmup_tracked;
  if (has_tracked_state) {
    bool fingerprint_valid = true;
    if (plan_cache->generic_plan.has_value()) {
      const CachedGenericPlan& gp = *plan_cache->generic_plan;
      fingerprint_valid =
          gp.ddl_epoch == cur_ddl_epoch && gp.search_path == cur_search_path &&
          gp.timezone == cur_timezone && gp.param_types == cur_param_types &&
          stats_versions_match(gp.table_stats_versions);
    }
    if (fingerprint_valid && plan_cache->warmup_tracked) {
      fingerprint_valid =
          plan_cache->tracked_ddl_epoch == cur_ddl_epoch &&
          plan_cache->tracked_search_path == cur_search_path &&
          plan_cache->tracked_timezone == cur_timezone &&
          plan_cache->tracked_param_types == cur_param_types &&
          stats_versions_match(plan_cache->tracked_stats_versions);
    }

    if (!fingerprint_valid) {
      plan_cache->generic_plan.reset();
      plan_cache->warmup_tracked = false;
      plan_cache->tracked_ddl_epoch = 0;
      plan_cache->tracked_search_path.clear();
      plan_cache->tracked_timezone.clear();
      plan_cache->tracked_param_types.clear();
      plan_cache->tracked_stats_versions.clear();
      plan_cache->custom_plan_count = 0;
      plan_cache->total_custom_cost = 0.0;
      ++plan_cache->total_invalidations;
    }
  }

  // ---------------------------------------------------------------------------
  // Plan Builders (Custom Plan vs Generic Plan)
  // ---------------------------------------------------------------------------
  struct BuiltCustomPlan {
    std::unique_ptr<PhysicalPlanNode> physical_plan;
    BoundStmtKind bound_kind = BoundStmtKind::SELECT;
    double estimated_cost = 0.0;
    std::vector<std::pair<uint32_t, uint64_t>> stats_versions;
  };

  struct BuiltGenericPlan {
    CachedGenericPlan entry;
    bool any_index_hidden_by_snapshot = false;
  };

  auto build_custom_plan = [&]() -> Result<BuiltCustomPlan> {
    auto bound_res =
        (param_type_hints != nullptr)
            ? Binder::BindWithParams(stmt, *catalog, *param_type_hints, nullptr)
            : Binder::Bind(stmt, *catalog);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    std::unique_ptr<BoundStatement> bound = std::move(bound_res).value();

    if (Status seq_mdl_st = AcquirePostBindDmlSequenceMdl(txn->txn_id(), *bound);
        !seq_mdl_st.ok()) {
      return seq_mdl_st;
    }

    // Collect referenced base tables BEFORE parameter substitution & constant
    // folding so tables eliminated by dead-branch folding during warmup still
    // trigger cache invalidation when `ANALYZE` runs on them.
    const auto bound_tables = CollectBoundStatementTables(*bound);
    auto stats_versions = CollectTableStatsVersions(bound_tables, catalog);

    if (exec_ctx != nullptr && exec_ctx->params != nullptr &&
        !exec_ctx->params->empty()) {
      if (Status sub_st = SubstituteParamsInBoundStatement(bound.get(),
                                                           *exec_ctx->params);
          !sub_st.ok()) {
        return sub_st;
      }
    }

    auto physical_res =
        session_detail::BuildPhysicalPlan(*bound, catalog, txn->read_ts());
    if (!physical_res.ok()) {
      return physical_res.status();
    }

    BuiltCustomPlan out;
    out.bound_kind = bound->kind;
    out.estimated_cost = physical_res.value()->estimated_cost;
    out.physical_plan = std::move(physical_res).value();
    out.stats_versions = std::move(stats_versions);
    return out;
  };

  auto build_generic_plan = [&]() -> Result<BuiltGenericPlan> {
    auto bound_res =
        (param_type_hints != nullptr)
            ? Binder::BindWithParams(stmt, *catalog, *param_type_hints, nullptr)
            : Binder::Bind(stmt, *catalog);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    std::unique_ptr<BoundStatement> bound = std::move(bound_res).value();

    std::vector<MdlLockTarget> seq_targets;
    if (Status seq_mdl_st =
            AcquirePostBindDmlSequenceMdl(txn->txn_id(), *bound, &seq_targets);
        !seq_mdl_st.ok()) {
      return seq_mdl_st;
    }

    const auto bound_tables = CollectBoundStatementTables(*bound);
    auto stats_versions = CollectTableStatsVersions(bound_tables, catalog);
    const bool any_hidden =
        AnyIndexHiddenBySnapshot(bound_tables, txn->read_ts());

    auto physical_res =
        session_detail::BuildPhysicalPlan(*bound, catalog, txn->read_ts());
    if (!physical_res.ok()) {
      return physical_res.status();
    }

    CachedGenericPlan entry;
    entry.physical_plan =
        std::shared_ptr<const PhysicalPlanNode>(std::move(physical_res).value());
    entry.bound_kind = bound->kind;
    entry.output_schema = entry.physical_plan->schema;
    entry.post_bind_seq_mdl_targets = std::move(seq_targets);
    entry.estimated_cost = entry.physical_plan->estimated_cost;
    entry.ddl_epoch = cur_ddl_epoch;
    entry.search_path = cur_search_path;
    entry.timezone = cur_timezone;
    entry.param_types = cur_param_types;
    entry.table_stats_versions = std::move(stats_versions);
    entry.max_index_created_commit_ts =
        CollectPlanMaxIndexCreatedCommitTs(*entry.physical_plan);

    return BuiltGenericPlan{std::move(entry), any_hidden};
  };

  // ---------------------------------------------------------------------------
  // Plan Cache Mode Decision Matrix
  // ---------------------------------------------------------------------------
  const PlanCacheMode mode = gucs_.effective.plan_cache_mode;

  // 1. `force_custom_plan`: always bind + substitute params + replan fresh.
  if (mode == PlanCacheMode::FORCE_CUSTOM_PLAN) {
    auto custom_res = build_custom_plan();
    if (!custom_res.ok()) {
      return custom_res.status();
    }
    BuiltCustomPlan custom = std::move(custom_res).value();
    ++plan_cache->total_custom_executions;
    return make_prepared(
        std::shared_ptr<const PhysicalPlanNode>(std::move(custom.physical_plan)),
        custom.bound_kind);
  }

  // 2. `force_generic_plan` OR `auto` with 0 parameters:
  //    Cache and reuse a Generic Plan starting from execution #1.
  if (mode == PlanCacheMode::FORCE_GENERIC_PLAN || cur_param_types.empty()) {
    if (plan_cache->generic_plan.has_value() &&
        txn->read_ts() >=
            plan_cache->generic_plan->max_index_created_commit_ts) {
      const CachedGenericPlan& cached = *plan_cache->generic_plan;
      if (!cached.post_bind_seq_mdl_targets.empty()) {
        if (Status seq_st = AcquireMdlTargets(
                txn->txn_id(), cached.post_bind_seq_mdl_targets);
            !seq_st.ok()) {
          return seq_st;
        }
      }
      ++plan_cache->total_generic_executions;
      return make_prepared(cached.physical_plan, cached.bound_kind);
    }

    auto generic_res = build_generic_plan();
    if (!generic_res.ok()) {
      return generic_res.status();
    }
    BuiltGenericPlan local_generic = std::move(generic_res).value();

    // Persist into the session cache strictly when this snapshot saw every
    // committed index on referenced tables, preventing an older REPEATABLE
    // READ snapshot from poisoning future transactions with a degraded SeqScan.
    if (!local_generic.any_index_hidden_by_snapshot &&
        !plan_cache->generic_plan.has_value()) {
      plan_cache->generic_plan = local_generic.entry;
    }

    ++plan_cache->total_generic_executions;
    return make_prepared(local_generic.entry.physical_plan,
                         local_generic.entry.bound_kind);
  }

  // 3. `auto` with parameters:
  //    - Runs 1..5: execute Custom Plans to collect average custom cost.
  //    - Runs 6+: evaluate Generic Plan cost vs `avg_custom_cost`; adopt the
  //      Generic Plan iff `generic_cost <= avg_custom_cost + 1e-9`.
  if (plan_cache->custom_plan_count < PlanCacheState::kCustomPlanWarmupCount) {
    auto custom_res = build_custom_plan();
    if (!custom_res.ok()) {
      return custom_res.status();
    }
    BuiltCustomPlan custom = std::move(custom_res).value();

    plan_cache->warmup_tracked = true;
    plan_cache->tracked_ddl_epoch = cur_ddl_epoch;
    plan_cache->tracked_search_path = cur_search_path;
    plan_cache->tracked_timezone = cur_timezone;
    plan_cache->tracked_param_types = cur_param_types;
    plan_cache->tracked_stats_versions = std::move(custom.stats_versions);
    ++plan_cache->custom_plan_count;
    plan_cache->total_custom_cost += custom.estimated_cost;
    ++plan_cache->total_custom_executions;

    return make_prepared(
        std::shared_ptr<const PhysicalPlanNode>(std::move(custom.physical_plan)),
        custom.bound_kind);
  }

  // Obtain candidate Generic Plan (reuse cached entry when snapshot-safe;
  // otherwise build a local candidate once without poisoning the cache).
  std::optional<CachedGenericPlan> local_generic_holder;
  const CachedGenericPlan* candidate = nullptr;
  bool candidate_from_cache = false;

  if (plan_cache->generic_plan.has_value() &&
      txn->read_ts() >=
          plan_cache->generic_plan->max_index_created_commit_ts) {
    candidate = &(*plan_cache->generic_plan);
    candidate_from_cache = true;
  } else {
    auto generic_res = build_generic_plan();
    if (!generic_res.ok()) {
      return generic_res.status();
    }
    BuiltGenericPlan built = std::move(generic_res).value();

    if (!built.any_index_hidden_by_snapshot &&
        !plan_cache->generic_plan.has_value()) {
      plan_cache->generic_plan = std::move(built.entry);
      candidate = &(*plan_cache->generic_plan);
    } else {
      local_generic_holder = std::move(built.entry);
      candidate = &(*local_generic_holder);
    }
  }

  const double avg_custom_cost =
      plan_cache->total_custom_cost /
      static_cast<double>(plan_cache->custom_plan_count);

  if (candidate->estimated_cost <= avg_custom_cost + 1e-9) {
    if (candidate_from_cache && !candidate->post_bind_seq_mdl_targets.empty()) {
      if (Status seq_st = AcquireMdlTargets(
              txn->txn_id(), candidate->post_bind_seq_mdl_targets);
          !seq_st.ok()) {
        return seq_st;
      }
    }
    ++plan_cache->total_generic_executions;
    return make_prepared(candidate->physical_plan, candidate->bound_kind);
  }

  // Generic Plan is strictly more expensive than `avg_custom_cost` (e.g.,
  // `WHERE name LIKE $1` where custom plans use prefix `IndexScan` while the
  // generic plan falls back to `SeqScan`): stay on a fresh Custom Plan.
  auto custom_res = build_custom_plan();
  if (!custom_res.ok()) {
    return custom_res.status();
  }
  BuiltCustomPlan custom = std::move(custom_res).value();

  ++plan_cache->custom_plan_count;
  plan_cache->total_custom_cost += custom.estimated_cost;
  ++plan_cache->total_custom_executions;
  return make_prepared(
      std::shared_ptr<const PhysicalPlanNode>(std::move(custom.physical_plan)),
      custom.bound_kind);
}

Result<QueryResult> Session::ExecutePlanInTxn(
    const ast::Statement& stmt, Transaction* txn,
    const std::vector<LogicalType>* param_type_hints,
    const ExecContext* exec_ctx, PlanCacheState* plan_cache) {
  auto prepared_res =
      PreparePlanForExecution(stmt, txn, param_type_hints, exec_ctx, plan_cache);
  if (!prepared_res.ok()) {
    return prepared_res.status();
  }
  PreparedExecutionPlan prepared = std::move(prepared_res).value();

  Catalog* catalog = db_->catalog();
  ExecContext effective_ctx = session_detail::BuildEffectiveExecContext(
      exec_ctx, activity_.get(),
      (db_ != nullptr) ? db_->session_registry() : nullptr,
      gucs_.effective.lock_timeout_ms, &seq_state_,
      (db_ != nullptr) ? db_->memory_manager() : nullptr,
      gucs_.effective.work_mem_bytes,
      (db_ != nullptr) ? std::string_view(db_->spill_dir())
                       : std::string_view{},
      (db_ != nullptr) ? db_->parallel_executor() : nullptr,
      gucs_.effective.max_parallel_workers_per_gather,
      gucs_.effective.enable_runtime_filter);

  auto exec_res = session_detail::ExecutePhysicalPlanInTxn(
      *prepared.physical_plan, txn, catalog, /*collect_telemetry=*/false,
      &effective_ctx, nullptr);
  if (!exec_res.ok()) {
    return exec_res.status();
  }
  std::unique_ptr<PipelineExecutor> exec = std::move(exec_res).value();

  // Unwrap leading `PhysicalCteAnchorNode`s to inspect the true consumer kind
  // (`WITH ... INSERT/UPDATE/DELETE` without `RETURNING` wraps the DML sink
  // beneath one or more `CTE_ANCHOR` nodes).
  const PhysicalPlanNode* effective_plan = prepared.physical_plan.get();
  while (effective_plan->kind == PhysicalPlanKind::CTE_ANCHOR &&
         effective_plan->children.size() >= 2 &&
         effective_plan->children[1] != nullptr) {
    effective_plan = effective_plan->children[1].get();
  }

  QueryResult result;
  if (effective_plan->kind == PhysicalPlanKind::INSERT) {
    const uint64_t affected = exec->rows_affected();
    result.command_tag = fmt::format("INSERT 0 {}", affected);
    result.rows_affected = affected;
    return result;
  }

  if (effective_plan->kind == PhysicalPlanKind::UPDATE) {
    const uint64_t affected = exec->rows_affected();
    result.command_tag = fmt::format("UPDATE {}", affected);
    result.rows_affected = affected;
    return result;
  }

  if (effective_plan->kind == PhysicalPlanKind::DELETE) {
    const uint64_t affected = exec->rows_affected();
    result.command_tag = fmt::format("DELETE {}", affected);
    result.rows_affected = affected;
    return result;
  }

  result.columns = prepared.physical_plan->schema;
  result.rows = exec->TakeResultRows();
  if (prepared.bound_kind == BoundStmtKind::INSERT) {
    result.rows_affected = exec->rows_affected();
    result.command_tag = fmt::format("INSERT 0 {}", result.rows_affected);
  } else if (prepared.bound_kind == BoundStmtKind::UPDATE) {
    result.rows_affected = exec->rows_affected();
    result.command_tag = fmt::format("UPDATE {}", result.rows_affected);
  } else if (prepared.bound_kind == BoundStmtKind::DELETE) {
    result.rows_affected = exec->rows_affected();
    result.command_tag = fmt::format("DELETE {}", result.rows_affected);
  } else {
    result.command_tag = fmt::format("SELECT {}", result.rows.size());
  }
  return result;
}

// =============================================================================
// Streaming Query & Portal Lifecycle Helpers (Phase 2.4a)
// =============================================================================

Result<std::unique_ptr<Session::StreamingQueryState>>
Session::OpenStreamingQuery(const ast::Statement& stmt, std::string_view sql,
                            const std::vector<LogicalType>* param_type_hints,
                            const std::vector<Value>* bound_params,
                            PlanCacheState* plan_cache, bool* out_streamable,
                            QueryResult* out_non_streaming) {
  *out_streamable = false;

  const bool candidate_kind = (stmt.kind == ast::StmtKind::SELECT ||
                               stmt.kind == ast::StmtKind::INSERT ||
                               stmt.kind == ast::StmtKind::UPDATE ||
                               stmt.kind == ast::StmtKind::DELETE);

  if (txn_state_ == TxnState::FAILED_TXN || !candidate_kind) {
    ExecContext exec_ctx = session_detail::BuildEffectiveExecContext(
        nullptr, activity_.get(),
        (db_ != nullptr) ? db_->session_registry() : nullptr,
        gucs_.effective.lock_timeout_ms, &seq_state_,
        (db_ != nullptr) ? db_->memory_manager() : nullptr,
        gucs_.effective.work_mem_bytes,
        (db_ != nullptr) ? std::string_view(db_->spill_dir())
                         : std::string_view{},
        (db_ != nullptr) ? db_->parallel_executor() : nullptr,
        gucs_.effective.max_parallel_workers_per_gather,
        gucs_.effective.enable_runtime_filter);
    exec_ctx.params = bound_params;

    auto res = ExecuteStatement(stmt, param_type_hints, &exec_ctx, plan_cache);
    if (!res.ok()) {
      return res.status();
    }
    if (out_non_streaming != nullptr) {
      *out_non_streaming = std::move(res).value();
    }
    return std::unique_ptr<StreamingQueryState>{};
  }

  Catalog* catalog = db_->catalog();
  TxnManager* txn_mgr = db_->txn_manager();
  ScopedSearchPath search_path_guard(gucs_.effective.search_path);
  ScopedTimeZone tz_guard(gucs_.effective.timezone_spec);

  const bool is_idle = (txn_state_ == TxnState::IDLE);
  std::unique_ptr<Transaction> owned_txn;
  Transaction* txn = nullptr;

  if (is_idle) {
    if (Status mat_st = MaterializeSuspendedIdlePortals(); !mat_st.ok()) {
      return mat_st;
    }

    if (Status ro_st =
            CheckReadOnlyReject(stmt, session_default_txn_chars_.access_mode);
        !ro_st.ok()) {
      return ro_st;
    }

    const uint64_t owner_id = txn_mgr->AllocateLockOwnerId();
    ScopedLockOwnerGuard owner_guard(txn_mgr->lock_manager(), owner_id);

    const bool lock_free_admin = IsLockFreeAdminSelect(stmt);
    const bool defer_mdl =
        !lock_free_admin &&
        session_default_txn_chars_.isolation_level ==
            IsolationLevel::SERIALIZABLE &&
        session_default_txn_chars_.access_mode == AccessMode::READ_ONLY &&
        session_default_txn_chars_.deferrable;

    if (lock_free_admin || defer_mdl) {
      if (activity_) {
        if (Status st = activity_->CheckCancelled(); !st.ok()) {
          if (st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
            AbortForTermination();
          }
          return st;
        }
      }
    } else {
      if (Status mdl_st = AcquireStatementMdl(owner_id, stmt); !mdl_st.ok()) {
        if (mdl_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
          AbortForTermination();
        }
        return mdl_st;
      }
    }

    owned_txn = txn_mgr->Begin(
        session_default_txn_chars_.isolation_level,
        session_default_txn_chars_.access_mode,
        session_default_txn_chars_.deferrable, conn_id_, owner_id);
    if (!owned_txn) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Session failed to begin streaming transaction");
    }
    owner_guard.Disarm();
    last_txn_id_ = owned_txn->txn_id();
    txn = owned_txn.get();

    if (!lock_free_admin) {
      if (Status safe_st = EnsureSafeSnapshot(txn); !safe_st.ok()) {
        txn_mgr->Abort(owned_txn.get());
        if (safe_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
          AbortForTermination();
        }
        return safe_st;
      }

      if (defer_mdl) {
        if (Status mdl_st = AcquireStatementMdl(txn->txn_id(), stmt);
            !mdl_st.ok()) {
          txn_mgr->Abort(owned_txn.get());
          if (mdl_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
            AbortForTermination();
          }
          return mdl_st;
        }
      }
    }
  } else {
    // `IN_TXN`: materialize any other suspended `IN_TXN` portals first so
    // `active_iterators_ == 0` before MDL / `BeginStatement`.
    if (!active_txn_) {
      txn_state_ = TxnState::FAILED_TXN;
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Session missing active transaction");
    }

    ScopedCatalogTxnView catalog_view(active_txn_->txn_id());

    if (Status mat_st = MaterializeSuspendedInTxnPortals(); !mat_st.ok()) {
      return mat_st;
    }

    if (Status ro_st = CheckReadOnlyReject(stmt, active_txn_->access_mode());
        !ro_st.ok()) {
      return FailInTxn(std::move(ro_st));
    }

    if (Status safe_st = EnsureSafeSnapshot(active_txn_.get()); !safe_st.ok()) {
      if (safe_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
        AbortForTermination();
        return safe_st;
      }
      return FailInTxn(std::move(safe_st));
    }

    if (Status mdl_st = AcquireStatementMdl(active_txn_->txn_id(), stmt);
        !mdl_st.ok()) {
      active_txn_->RollbackStatement();
      if (mdl_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
        AbortForTermination();
        return mdl_st;
      }
      return FailInTxn(std::move(mdl_st));
    }

    active_txn_->MarkQueryExecuted();
    txn_mgr->BeginStatement(active_txn_.get());
    last_txn_id_ = active_txn_->txn_id();
    txn = active_txn_.get();
  }

  ScopedCatalogTxnView catalog_view(is_idle ? 0 : txn->txn_id());

  auto fail_setup = [&](Status err) -> Status {
    if (is_idle) {
      txn_mgr->Abort(owned_txn.get());
      owned_txn.reset();
      if (err.sql_state() == SqlState::ADMIN_SHUTDOWN) {
        AbortForTermination();
      }
      return err;
    }
    txn->RollbackStatement();
    if (err.sql_state() == SqlState::ADMIN_SHUTDOWN) {
      AbortForTermination();
    } else {
      txn_state_ = TxnState::FAILED_TXN;
    }
    return err;
  };

  ExecContext temp_ctx = session_detail::BuildEffectiveExecContext(
      nullptr, activity_.get(),
      (db_ != nullptr) ? db_->session_registry() : nullptr,
      gucs_.effective.lock_timeout_ms, &seq_state_,
      (db_ != nullptr) ? db_->memory_manager() : nullptr,
      gucs_.effective.work_mem_bytes,
      (db_ != nullptr) ? std::string_view(db_->spill_dir())
                       : std::string_view{},
      (db_ != nullptr) ? db_->parallel_executor() : nullptr,
      gucs_.effective.max_parallel_workers_per_gather,
      gucs_.effective.enable_runtime_filter);
  temp_ctx.params = bound_params;

  auto prepared_res = PreparePlanForExecution(stmt, txn, param_type_hints,
                                              &temp_ctx, plan_cache);
  if (!prepared_res.ok()) {
    return fail_setup(prepared_res.status());
  }
  PreparedExecutionPlan prepared = std::move(prepared_res).value();

  // Plain non-`RETURNING` DML (`INSERT`, `UPDATE`, `DELETE`) — including DML
  // wrapped beneath one or more materialized `PhysicalCteAnchorNode`s —
  // executes directly via `ExecutePhysicalPlanInTxn` with no result rows.
  const PhysicalPlanNode* effective_plan = prepared.physical_plan.get();
  while (effective_plan->kind == PhysicalPlanKind::CTE_ANCHOR &&
         effective_plan->children.size() >= 2 &&
         effective_plan->children[1] != nullptr) {
    effective_plan = effective_plan->children[1].get();
  }

  const bool is_streamable_plan =
      effective_plan->kind != PhysicalPlanKind::INSERT &&
      effective_plan->kind != PhysicalPlanKind::UPDATE &&
      effective_plan->kind != PhysicalPlanKind::DELETE;

  if (!is_streamable_plan) {
    auto exec_res = session_detail::ExecutePhysicalPlanInTxn(
        *prepared.physical_plan, txn, catalog, /*collect_telemetry=*/false,
        &temp_ctx, nullptr);
    if (!exec_res.ok()) {
      return fail_setup(exec_res.status());
    }
    std::unique_ptr<PipelineExecutor> exec = std::move(exec_res).value();

    if (is_idle) {
      if (Status commit_st = txn_mgr->Commit(owned_txn.get());
          !commit_st.ok()) {
        txn_mgr->Abort(owned_txn.get());
        return commit_st;
      }
      owned_txn.reset();
    }

    QueryResult result;
    const uint64_t affected = exec->rows_affected();
    result.rows_affected = affected;
    if (effective_plan->kind == PhysicalPlanKind::INSERT) {
      result.command_tag = fmt::format("INSERT 0 {}", affected);
    } else if (effective_plan->kind == PhysicalPlanKind::UPDATE) {
      result.command_tag = fmt::format("UPDATE {}", affected);
    } else {
      result.command_tag = fmt::format("DELETE {}", affected);
    }
    if (out_non_streaming != nullptr) {
      *out_non_streaming = std::move(result);
    }
    return std::unique_ptr<StreamingQueryState>{};
  }

  // Heap-allocate `StreamingQueryState` and populate `bound_params_keepalive`
  // STRICTLY BEFORE taking `&state->bound_params_keepalive` for
  // `ExecContext::params`, ensuring pointer stability across all batches.
  auto state = std::make_unique<StreamingQueryState>();
  state->plan_keepalive = std::move(prepared.physical_plan);
  if (bound_params != nullptr) {
    state->bound_params_keepalive = *bound_params;
  }
  state->owned_txn = std::move(owned_txn);
  state->txn = txn;
  state->is_idle_autocommit = is_idle;
  state->bound_kind = prepared.bound_kind;
  state->columns = state->plan_keepalive->schema;
  state->sql = std::string(sql);
  state->started_at = std::chrono::steady_clock::now();

  ExecContext stream_ctx = session_detail::BuildEffectiveExecContext(
      nullptr, activity_.get(),
      (db_ != nullptr) ? db_->session_registry() : nullptr,
      gucs_.effective.lock_timeout_ms, &seq_state_,
      (db_ != nullptr) ? db_->memory_manager() : nullptr,
      gucs_.effective.work_mem_bytes,
      (db_ != nullptr) ? std::string_view(db_->spill_dir())
                       : std::string_view{},
      (db_ != nullptr) ? db_->parallel_executor() : nullptr,
      gucs_.effective.max_parallel_workers_per_gather,
      gucs_.effective.enable_runtime_filter);
  stream_ctx.params =
      (bound_params != nullptr) ? &state->bound_params_keepalive : nullptr;
  const int64_t now_usecs = datetime_utils::CurrentUtcPgUsecs();
  stream_ctx.txn_start_pg_usecs =
      (state->txn != nullptr) ? state->txn->start_pg_usecs() : now_usecs;
  stream_ctx.stmt_start_pg_usecs = now_usecs;

  auto exec_res = PipelineBuilder::BuildExecutor(
      *state->plan_keepalive, state->txn, catalog, /*collect_telemetry=*/false,
      &stream_ctx);
  if (!exec_res.ok()) {
    Status err = exec_res.status();
    AbortStreamingState(state.get(), /*fail_in_txn=*/!is_idle);
    if (err.sql_state() == SqlState::ADMIN_SHUTDOWN) {
      AbortForTermination();
    }
    return err;
  }
  state->executor = std::move(exec_res).value();

  // Execute all prerequisite breaker pipelines (`HashJoin` build, `Sort`,
  // `HashAgg`, `Distinct`, and DML `RETURNING` write stage) up front before
  // streaming the root pipeline chunk-by-chunk.
  if (Status dep_st = state->executor->ExecuteDependencies(); !dep_st.ok()) {
    AbortStreamingState(state.get(), /*fail_in_txn=*/!is_idle);
    if (dep_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
      AbortForTermination();
    }
    return dep_st;
  }

  *out_streamable = true;
  return state;
}

Result<std::string> Session::FinishStreamingState(StreamingQueryState* state) {
  if (state == nullptr) {
    return std::string{};
  }

  ScopedSearchPath search_path_guard(gucs_.effective.search_path);
  ScopedTimeZone tz_guard(gucs_.effective.timezone_spec);
  ScopedCatalogTxnView catalog_view(
      (state->is_idle_autocommit || state->txn == nullptr)
          ? 0
          : state->txn->txn_id());

  uint64_t dml_affected = 0;
  if (state->executor != nullptr) {
    dml_affected = state->executor->rows_affected();
    state->executor->CloseStream();
  }
  state->current_chunk.Clear();
  state->chunk_cursor = 0;
  state->stream_exhausted = true;
  state->executor.reset();

  std::string command_tag;
  if (state->bound_kind == BoundStmtKind::INSERT) {
    command_tag = fmt::format("INSERT 0 {}", dml_affected);
  } else if (state->bound_kind == BoundStmtKind::UPDATE) {
    command_tag = fmt::format("UPDATE {}", dml_affected);
  } else if (state->bound_kind == BoundStmtKind::DELETE) {
    command_tag = fmt::format("DELETE {}", dml_affected);
  } else {
    command_tag = fmt::format("SELECT {}", state->total_rows_emitted);
  }

  if (state->finalized) {
    return command_tag;
  }

  TxnManager* txn_mgr = (db_ != nullptr) ? db_->txn_manager() : nullptr;

  if (state->txn != nullptr) {
    if (Status stmt_st = state->txn->CommitStatement(); !stmt_st.ok()) {
      state->txn->RollbackStatement();
      if (state->is_idle_autocommit && state->owned_txn && txn_mgr != nullptr) {
        txn_mgr->Abort(state->owned_txn.get());
        state->owned_txn.reset();
        state->finalized = true;
        if (stmt_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
          AbortForTermination();
        }
        return stmt_st;
      }

      // Mark finalized BEFORE `AbortForTermination()` because termination
      // clears `portals_` and `simple_stream_`, which may own `state`.
      state->finalized = true;
      if (!state->is_idle_autocommit) {
        if (stmt_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
          AbortForTermination();
        } else {
          txn_state_ = TxnState::FAILED_TXN;
        }
      }
      return stmt_st;
    }

    if (state->is_idle_autocommit && state->owned_txn && txn_mgr != nullptr) {
      if (Status commit_st = txn_mgr->Commit(state->owned_txn.get());
          !commit_st.ok()) {
        txn_mgr->Abort(state->owned_txn.get());
        state->owned_txn.reset();
        state->finalized = true;
        if (commit_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
          AbortForTermination();
        }
        return commit_st;
      }
      state->owned_txn.reset();
    }
  }

  state->finalized = true;
  return command_tag;
}

void Session::AbortStreamingState(StreamingQueryState* state,
                                  bool fail_in_txn) noexcept {
  if (state == nullptr) {
    return;
  }

  if (state->executor != nullptr) {
    state->executor->CloseStream();
  }
  state->current_chunk.Clear();
  state->chunk_cursor = 0;
  state->stream_exhausted = true;
  state->executor.reset();

  if (!state->finalized && state->txn != nullptr) {
    state->txn->RollbackStatement();
    if (state->is_idle_autocommit && state->owned_txn) {
      if (db_ != nullptr && db_->txn_manager() != nullptr) {
        db_->txn_manager()->Abort(state->owned_txn.get());
      }
      state->owned_txn.reset();
    } else if (!state->is_idle_autocommit && fail_in_txn) {
      txn_state_ = TxnState::FAILED_TXN;
    }
  }

  state->finalized = true;
}

Status Session::CloseOrAbortPortalStream(Portal* portal) {
  if (portal == nullptr || portal->stream == nullptr) {
    return Status::Ok();
  }

  std::unique_ptr<StreamingQueryState> stream = std::move(portal->stream);
  if (!stream->is_idle_autocommit && txn_state_ == TxnState::FAILED_TXN) {
    AbortStreamingState(stream.get(), /*fail_in_txn=*/false);
    return Status::Ok();
  }

  auto fin_res = FinishStreamingState(stream.get());
  if (!fin_res.ok()) {
    return fin_res.status();
  }
  return Status::Ok();
}

Status Session::MaterializePortalStream(const std::string& portal_name) {
  auto it = portals_.find(portal_name);
  if (it == portals_.end() || it->second.stream == nullptr) {
    return Status::Ok();
  }

  // Detach ownership of the live stream into a local `unique_ptr` so even if
  // `AbortForTermination()` clears `portals_` mid-cleanup, `stream` remains
  // valid for the duration of teardown and we never dereference a freed Portal.
  std::unique_ptr<StreamingQueryState> stream = std::move(it->second.stream);
  StreamingQueryState* st = stream.get();
  ScopedSearchPath search_path_guard(gucs_.effective.search_path);
  ScopedTimeZone tz_guard(gucs_.effective.timezone_spec);
  ScopedCatalogTxnView catalog_view(
      (st->is_idle_autocommit || st->txn == nullptr) ? 0 : st->txn->txn_id());

  // Accumulate all remaining rows into a local buffer so a mid-stream error
  // never strands partial rows inside `portal.materialized_result`.
  std::vector<ColumnSchema> columns = st->columns;
  std::vector<std::vector<Value>> drained_rows;

  // First append any unread residual rows from `current_chunk`.
  if (st->chunk_cursor < st->current_chunk.size()) {
    const size_t rem = st->current_chunk.size() - st->chunk_cursor;
    drained_rows.reserve(rem);
    for (size_t r = st->chunk_cursor; r < st->current_chunk.size(); ++r) {
      drained_rows.push_back(ExtractChunkRow(st->current_chunk, r, {}));
    }
    st->total_rows_emitted += rem;
    st->chunk_cursor = st->current_chunk.size();
  }
  st->current_chunk.Clear();
  st->chunk_cursor = 0;

  // Drain all remaining chunks from `executor`.
  while (!st->stream_exhausted && st->executor != nullptr) {
    DataChunk chunk;
    auto pull_res = st->executor->PullNextChunk(&chunk);
    if (!pull_res.ok()) {
      Status err = pull_res.status();
      AbortStreamingState(st, /*fail_in_txn=*/!st->is_idle_autocommit);
      stream.reset();

      if (err.sql_state() == SqlState::ADMIN_SHUTDOWN) {
        AbortForTermination();
      } else if (auto live = portals_.find(portal_name);
                 live != portals_.end()) {
        live->second.materialized_result = {};
        live->second.row_cursor = 0;
        live->second.failed_status = err;
      }
      return err;
    }

    if (pull_res.value() == SourceResult::FINISHED) {
      st->stream_exhausted = true;
      break;
    }

    const size_t n = chunk.size();
    drained_rows.reserve(drained_rows.size() + n);
    for (size_t r = 0; r < n; ++r) {
      drained_rows.push_back(ExtractChunkRow(chunk, r, {}));
    }
    st->total_rows_emitted += n;
  }

  auto fin_res = FinishStreamingState(st);
  stream.reset();
  if (!fin_res.ok()) {
    Status err = fin_res.status();
    // Re-lookup `portal_name` because `FinishStreamingState` may have called
    // `AbortForTermination()` and cleared `portals_`.
    if (auto live = portals_.find(portal_name); live != portals_.end()) {
      live->second.materialized_result = {};
      live->second.row_cursor = 0;
      live->second.failed_status = err;
    }
    return err;
  }

  if (auto live = portals_.find(portal_name); live != portals_.end()) {
    live->second.materialized_result.columns = std::move(columns);
    live->second.materialized_result.rows = std::move(drained_rows);
    live->second.materialized_result.command_tag = std::move(fin_res).value();
    live->second.row_cursor = 0;
    live->second.executed = true;
    live->second.failed_status.reset();
  }
  return Status::Ok();
}

Status Session::MaterializeSuspendedInTxnPortals(
    const std::string* skip_portal_name) {
  std::vector<std::string> targets;
  for (const auto& [pname, portal] : portals_) {
    if (skip_portal_name != nullptr && pname == *skip_portal_name) {
      continue;
    }
    if (portal.stream == nullptr || portal.stream->is_idle_autocommit) {
      continue;
    }
    targets.push_back(pname);
  }

  for (const std::string& pname : targets) {
    if (Status st = MaterializePortalStream(pname); !st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

Status Session::MaterializeSuspendedIdlePortals(
    const std::string* skip_portal_name) {
  std::vector<std::string> targets;
  for (const auto& [pname, portal] : portals_) {
    if (skip_portal_name != nullptr && pname == *skip_portal_name) {
      continue;
    }
    if (portal.stream == nullptr || !portal.stream->is_idle_autocommit) {
      continue;
    }
    targets.push_back(pname);
  }

  for (const std::string& pname : targets) {
    if (Status st = MaterializePortalStream(pname); !st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

Status Session::CloseAllStreamingPortals(bool abort_txns) {
  // Detach all streams into a local vector FIRST so `FinishStreamingState()`
  // triggering `AbortForTermination()` (which clears `portals_`) can never
  // invalidate map iteration.
  std::vector<std::unique_ptr<StreamingQueryState>> streams;
  for (auto& [pname, portal] : portals_) {
    (void)pname;
    if (portal.stream != nullptr) {
      streams.push_back(std::move(portal.stream));
    }
  }

  Status first_err = Status::Ok();
  for (auto& stream : streams) {
    if (abort_txns ||
        (!stream->is_idle_autocommit && txn_state_ == TxnState::FAILED_TXN)) {
      AbortStreamingState(stream.get(), /*fail_in_txn=*/false);
    } else {
      auto fin_res = FinishStreamingState(stream.get());
      if (!fin_res.ok() && first_err.ok()) {
        first_err = fin_res.status();
      }
    }
  }
  return first_err;
}

// =============================================================================
// Wire-Streaming Simple Query API (used by `PgConnection::Handle(SimpleQueryMsg)`)
// =============================================================================

Status Session::BeginSimpleQueryStream(std::string_view sql) {
  AbortSimpleQueryStream();

  if (db_ == nullptr || db_->catalog() == nullptr ||
      db_->txn_manager() == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Session::BeginSimpleQueryStream called on uninitialized Database");
  }

  last_txn_id_ = active_txn_ ? active_txn_->txn_id() : 0;

  if (Status alive_st = CheckSessionAliveAndIdleTimeout(); !alive_st.ok()) {
    LogQueryError("simple", sql, last_txn_id_, alive_st, 0.0);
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
    LogQueryError("simple", sql, last_txn_id_, err, 0.0);
    return err;
  }

  auto stream = std::make_unique<SimpleQueryStream>();
  stream->sql = std::string(sql);
  stream->stmts = std::move(parsed_res).value();
  stream->next_idx = 0;
  stream->batch_started_at = std::chrono::steady_clock::now();

  if (stream->stmts.empty()) {
    RefreshIdleInTxnTimer();
  }

  simple_stream_ = std::move(stream);
  return Status::Ok();
}

Result<SimpleStatementStart> Session::StartNextSimpleStatement() {
  if (simple_stream_ == nullptr) {
    return SimpleStatementStart{.done = true};
  }

  SimpleQueryStream& sq = *simple_stream_;
  if (sq.stmts.empty()) {
    simple_stream_.reset();
    return SimpleStatementStart{.done = true, .empty_query = true};
  }

  if (sq.next_idx >= sq.stmts.size()) {
    simple_stream_.reset();
    return SimpleStatementStart{.done = true};
  }

  // Copy `sql` and `stmt_started_at` locally BEFORE any helper that may call
  // `AbortForTermination()` (which runs `AbortSimpleQueryStream()` and frees
  // `*simple_stream_`), preventing heap-use-after-free in error logging.
  const std::string sql = sq.sql;

  if (activity_ && activity_->IsTerminated()) {
    AbortForTermination();
    Status err = Status::Error(
        SqlState::ADMIN_SHUTDOWN,
        "terminating connection due to administrator command");
    LogQueryError("simple", sql, last_txn_id_, err, 0.0);
    simple_stream_.reset();
    return err;
  }

  const ast::Statement* stmt_ptr = sq.stmts[sq.next_idx].get();
  ++sq.next_idx;
  const auto stmt_started_at = std::chrono::steady_clock::now();
  sq.stmt_started_at = stmt_started_at;

  BeginStreamingStatementActivity(sql);
  sq.stmt_activity_armed = true;

  auto elapsed_ms = [&stmt_started_at]() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - stmt_started_at)
        .count();
  };

  auto fail_stmt = [&](Status err) -> Status {
    LogQueryError("simple", sql, last_txn_id_, err, elapsed_ms());
    if (simple_stream_ != nullptr) {
      if (simple_stream_->stmt_activity_armed) {
        EndStreamingStatementActivity();
        simple_stream_->stmt_activity_armed = false;
      }
      simple_stream_.reset();
    }
    return err;
  };

  if (stmt_ptr == nullptr) {
    return fail_stmt(FailInTxn(Status::Error(
        SqlState::INTERNAL_ERROR,
        "Session::StartNextSimpleStatement encountered null AST")));
  }

  bool is_streamable = false;
  QueryResult non_streaming;
  auto open_res = OpenStreamingQuery(
      *stmt_ptr, sql, /*param_type_hints=*/nullptr,
      /*bound_params=*/nullptr, /*plan_cache=*/nullptr, &is_streamable,
      &non_streaming);
  if (!open_res.ok()) {
    return fail_stmt(open_res.status());
  }

  if (!is_streamable) {
    const double ms = elapsed_ms();
    if (ShouldLogQueryComplete(ms)) {
      const uint64_t rows =
          !non_streaming.rows.empty()
              ? static_cast<uint64_t>(non_streaming.rows.size())
              : non_streaming.rows_affected;
      LogQueryComplete("simple", sql, last_txn_id_,
                       non_streaming.command_tag, rows, ms);
    }
    if (simple_stream_ != nullptr) {
      if (simple_stream_->stmt_activity_armed) {
        EndStreamingStatementActivity();
        simple_stream_->stmt_activity_armed = false;
      }
    }

    SimpleStatementStart out;
    out.is_streaming = false;
    out.non_streaming_result = std::move(non_streaming);
    return out;
  }

  if (simple_stream_ == nullptr) {
    return Status::Error(
        SqlState::ADMIN_SHUTDOWN,
        "terminating connection due to administrator command");
  }

  simple_stream_->active_stmt = std::move(open_res).value();

  SimpleStatementStart out;
  out.is_streaming = true;
  out.columns = simple_stream_->active_stmt->columns;
  return out;
}

Result<WireStreamBatch> Session::FetchNextSimpleWireBatch() {
  if (simple_stream_ == nullptr || simple_stream_->active_stmt == nullptr) {
    return WireStreamBatch{.finished = true};
  }

  SimpleQueryStream& sq = *simple_stream_;
  StreamingQueryState* st = sq.active_stmt.get();

  // Copy `sql` and `stmt_started_at` locally so error paths remain memory-safe
  // even when `AbortForTermination()` destroys `simple_stream_`.
  const std::string sql = sq.sql;
  const auto stmt_started_at = sq.stmt_started_at;

  ScopedSearchPath search_path_guard(gucs_.effective.search_path);
  ScopedTimeZone tz_guard(gucs_.effective.timezone_spec);
  ScopedCatalogTxnView catalog_view(
      (st->is_idle_autocommit || st->txn == nullptr) ? 0 : st->txn->txn_id());

  auto elapsed_ms = [&stmt_started_at]() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - stmt_started_at)
        .count();
  };

  auto fail_stream = [&](Status err) -> Status {
    std::unique_ptr<StreamingQueryState> owned_st = std::move(sq.active_stmt);
    AbortStreamingState(owned_st.get(),
                        /*fail_in_txn=*/!owned_st->is_idle_autocommit);
    owned_st.reset();
    if (err.sql_state() == SqlState::ADMIN_SHUTDOWN) {
      AbortForTermination();
    }
    LogQueryError("simple", sql, last_txn_id_, err, elapsed_ms());
    if (simple_stream_ != nullptr) {
      if (simple_stream_->stmt_activity_armed) {
        EndStreamingStatementActivity();
        simple_stream_->stmt_activity_armed = false;
      }
      simple_stream_.reset();
    }
    return err;
  };

  wire_detail::PacketBuffer pkt;
  pkt.Reserve(4096);
  size_t batch_rows = 0;

  while (batch_rows < session_detail::kWireStreamBatchMaxRows &&
         pkt.size() < session_detail::kWireStreamBatchTargetBytes) {
    if (st->chunk_cursor >= st->current_chunk.size()) {
      if (st->stream_exhausted || st->executor == nullptr) {
        st->stream_exhausted = true;
        break;
      }

      auto pull_res = st->executor->PullNextChunk(&st->current_chunk);
      if (!pull_res.ok()) {
        return fail_stream(pull_res.status());
      }

      st->chunk_cursor = 0;
      if (pull_res.value() == SourceResult::FINISHED) {
        st->stream_exhausted = true;
        break;
      }
    }

    const size_t avail = st->current_chunk.size() - st->chunk_cursor;
    const size_t take = std::min(
        avail, session_detail::kWireStreamBatchMaxRows - batch_rows);
    wire_detail::AppendDataChunkRows(&pkt, st->current_chunk, st->chunk_cursor,
                                     st->chunk_cursor + take);
    st->chunk_cursor += take;
    st->total_rows_emitted += take;
    batch_rows += take;

    if (st->chunk_cursor >= st->current_chunk.size()) {
      st->current_chunk.Clear();
      st->chunk_cursor = 0;
    }
  }

  WireStreamBatch batch;
  if (st->stream_exhausted && st->chunk_cursor >= st->current_chunk.size()) {
    const uint64_t total_rows = st->total_rows_emitted;
    std::unique_ptr<StreamingQueryState> owned_st = std::move(sq.active_stmt);
    auto fin_res = FinishStreamingState(owned_st.get());
    owned_st.reset();
    if (!fin_res.ok()) {
      Status err = fin_res.status();
      LogQueryError("simple", sql, last_txn_id_, err, elapsed_ms());
      if (simple_stream_ != nullptr) {
        if (simple_stream_->stmt_activity_armed) {
          EndStreamingStatementActivity();
          simple_stream_->stmt_activity_armed = false;
        }
        simple_stream_.reset();
      }
      return err;
    }

    const std::string tag = std::move(fin_res).value();
    wire_detail::AppendCommandComplete(&pkt, tag);

    const double ms = elapsed_ms();
    if (ShouldLogQueryComplete(ms)) {
      LogQueryComplete("simple", sql, last_txn_id_, tag, total_rows, ms);
    }
    if (simple_stream_ != nullptr && simple_stream_->stmt_activity_armed) {
      EndStreamingStatementActivity();
      simple_stream_->stmt_activity_armed = false;
    }

    batch.finished = true;
  }

  batch.wire_bytes = pkt.TakeData();
  return batch;
}

void Session::AbortSimpleQueryStream() noexcept {
  if (simple_stream_ == nullptr) {
    return;
  }

  if (simple_stream_->active_stmt != nullptr) {
    AbortStreamingState(simple_stream_->active_stmt.get(),
                        /*fail_in_txn=*/false);
    simple_stream_->active_stmt.reset();
  }
  if (simple_stream_->stmt_activity_armed) {
    EndStreamingStatementActivity();
    simple_stream_->stmt_activity_armed = false;
  }
  simple_stream_.reset();
}

}  // namespace rocksql
