// =============================================================================
// server/session.cpp — Per-Session SQL Execution & Transaction State Machine
// =============================================================================
//
// Implements `Session`'s Simple Query lifecycle, PG transaction state machine
// (`IDLE` / `IN_TXN` / `FAILED_TXN`), DDL, `VACUUM`, `ANALYZE`, `EXPLAIN`, and
// plan execution inside MVCC transactions. PG v3 Extended Query protocol
// handlers (`Parse`/`Bind`/`Describe`/`ExecutePortal`/`Close`/`Sync`) live in
// `src/server/session_extended.cpp`.
// =============================================================================

#include "server/session.hpp"

#include <fmt/format.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "common/logging.hpp"
#include "execution/exec_context.hpp"
#include "execution/operator.hpp"
#include "execution/pipeline.hpp"
#include "function/function_registry.hpp"
#include "parser/ast.hpp"
#include "parser/parser.hpp"
#include "planner/planner.hpp"
#include "server/database.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

std::string_view StmtBlockRejectionName(ast::StmtKind kind) noexcept {
  switch (kind) {
    case ast::StmtKind::CREATE_TABLE:
      return "CREATE TABLE";
    case ast::StmtKind::DROP_TABLE:
      return "DROP TABLE";
    case ast::StmtKind::CREATE_INDEX:
      return "CREATE INDEX";
    case ast::StmtKind::DROP_INDEX:
      return "DROP INDEX";
    case ast::StmtKind::VACUUM:
      return "VACUUM";
    case ast::StmtKind::ANALYZE:
      return "ANALYZE";
    default:
      return "statement";
  }
}

bool IsDdlStmt(ast::StmtKind kind) noexcept {
  return kind == ast::StmtKind::CREATE_TABLE ||
         kind == ast::StmtKind::DROP_TABLE ||
         kind == ast::StmtKind::CREATE_INDEX ||
         kind == ast::StmtKind::DROP_INDEX;
}

std::string_view IsolationLevelName(IsolationLevel iso) noexcept {
  switch (iso) {
    case IsolationLevel::REPEATABLE_READ:
      return "repeatable_read";
    case IsolationLevel::READ_COMMITTED:
      return "read_committed";
    case IsolationLevel::SERIALIZABLE:
      return "serializable";
  }
  return "unknown";
}

std::string_view AccessModeName(AccessMode mode) noexcept {
  switch (mode) {
    case AccessMode::READ_WRITE:
      return "read_write";
    case AccessMode::READ_ONLY:
      return "read_only";
  }
  return "unknown";
}

std::string_view PgIsolationDisplay(IsolationLevel iso) noexcept {
  switch (iso) {
    case IsolationLevel::REPEATABLE_READ:
      return "repeatable read";
    case IsolationLevel::READ_COMMITTED:
      return "read committed";
    case IsolationLevel::SERIALIZABLE:
      return "serializable";
  }
  return "repeatable read";
}

std::string_view PgReadOnlyDisplay(AccessMode mode) noexcept {
  return (mode == AccessMode::READ_ONLY) ? "on" : "off";
}

std::string_view PgDeferrableDisplay(bool deferrable) noexcept {
  return deferrable ? "on" : "off";
}

bool IsReadOnlyGuc(std::string_view name) noexcept {
  return name == "server_version" || name == "transaction_isolation" ||
         name == "transaction_read_only" || name == "transaction_deferrable" ||
         name == "default_transaction_isolation" ||
         name == "default_transaction_read_only" ||
         name == "default_transaction_deferrable";
}

// -----------------------------------------------------------------------------
// Lock-Free Admin SELECT Classification (`schema_lock_` Bypass Safety)
// -----------------------------------------------------------------------------
//
// `SharedGate` is writer-fair: once a DDL statement queues behind an open
// transaction (`waiting_writers > 0`), every subsequent `IDLE` query that
// acquires `Catalog::schema_lock_` also queues behind that DDL. To let
// operators inspect `pg_catalog.pg_stat_activity` / `pg_catalog.pg_locks` and
// invoke `pg_cancel_backend()` / `pg_terminate_backend()` without deadlocking
// behind a queued DDL writer, pure admin SELECTs that CANNOT touch any
// persistent user table or catalog table map may execute without `schema_lock_`.
//
// Strict Safety Invariants (ZERO TOCTOU):
//   1. Table references may ONLY name an in-scope CTE or explicitly
//      schema-qualified `pg_catalog.pg_stat_activity` /
//      `pg_catalog.pg_locks`. Unqualified `pg_stat_activity` / `pg_locks` are
//      intentionally excluded because a concurrent
//      `CREATE TABLE public.pg_stat_activity` (or `public.pg_locks`) could
//      shadow them between this pre-check and `Binder::Bind`, causing a
//      user-table scan without `schema_lock_`.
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
      // Reject any `CATALOG_DEPENDENT` function dynamically via
      // `FunctionRegistry` so newly added catalog-reading functions/aliases
      // can never silently bypass `schema_lock_`.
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
  // blocking lock chains even while a DDL writer is queued on `schema_lock_`.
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

  return true;
}

// Cap exact per-column distinct-key tracking at 65,536 encoded keys so
// `ANALYZE` keeps bounded memory on high-cardinality columns while remaining
// exact up to 65,536 distinct values and extrapolating linearly above that.
constexpr uint64_t kMaxExactNdvSamples = 65536;

struct ColumnStatsAccumulator {
  uint64_t null_count = 0;
  uint64_t non_null_count = 0;
  std::unordered_set<std::string> distinct_keys;
  bool distinct_capped = false;
  uint64_t non_null_at_cap = 0;
  bool has_min_max = false;
  std::string min_key;
  std::string max_key;
  std::optional<Value> min_val;
  std::optional<Value> max_val;
};

// Scans live committed rows of `table` through the pinned MVCC snapshot `txn`
// (`REPEATABLE_READ`, so `OldestActiveReadTs()` stays <= `txn.read_ts()` and
// concurrent `MvccGc` / `VACUUM` cannot reclaim versions visible to `ANALYZE`)
// and computes `TableStats` across all user columns (excluding hidden `_rowid`).
//
// `KeyCodec::EncodeValueAsc(val)` gives a canonical MemComparable byte string
// for every SQL type:
//   - Bytewise lexicographical order matches PostgreSQL ascending sort order
//     across INT4, INT8, FLOAT8, TEXT, NUMERIC(p, s), DATE, TIMESTAMP, BOOLEAN.
//   - Canonicalizes `FLOAT8` `-0.0 == +0.0` and all `NaN` payloads into a
//     single positive quiet NaN sorting above `+Infinity`, keeping NDV and
//     `min_val`/`max_val` 100% consistent with `KeyCodec` & index ordering.
Result<TableStats> AnalyzeSingleTable(const Transaction& txn,
                                      const TableCatalogEntry& table) {
  const size_t total_cols = table.columns.size();
  const size_t user_col_count =
      (table.has_hidden_rowid && total_cols > 0) ? (total_cols - 1)
                                                 : total_cols;

  std::vector<LogicalType> full_schema;
  full_schema.reserve(total_cols);
  for (const ColumnDef& col : table.columns) {
    full_schema.push_back(col.type);
  }

  std::vector<uint32_t> projected_cols;
  projected_cols.reserve(user_col_count);
  for (size_t i = 0; i < user_col_count; ++i) {
    projected_cols.push_back(static_cast<uint32_t>(i));
  }

  const std::string table_prefix = KeyCodec::EncodeTablePrefix(table.table_id);
  std::unique_ptr<TxnIterator> iter = txn.ScanPrefix(table_prefix);
  if (!iter) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Session::ExecuteAnalyze failed to open MVCC prefix iterator");
  }

  std::vector<ColumnStatsAccumulator> accs(user_col_count);
  uint64_t row_count = 0;
  std::string encoded_key;

  for (; iter->Valid(); iter->Next()) {
    auto decoded =
        RowCodec::DecodeRow(iter->Value(), full_schema, projected_cols);
    if (!decoded.ok()) {
      return decoded.status();
    }

    ++row_count;
    const std::vector<Value>& row_vals = decoded.value();

    for (size_t c = 0; c < user_col_count; ++c) {
      const Value& val = row_vals[c];
      ColumnStatsAccumulator& acc = accs[c];
      if (val.IsNull()) {
        ++acc.null_count;
        continue;
      }

      ++acc.non_null_count;
      encoded_key.clear();
      KeyCodec::EncodeValueAsc(val, &encoded_key);

      if (!acc.has_min_max) {
        acc.min_key = encoded_key;
        acc.max_key = encoded_key;
        acc.min_val = val;
        acc.max_val = val;
        acc.has_min_max = true;
      } else {
        if (encoded_key < acc.min_key) {
          acc.min_key = encoded_key;
          acc.min_val = val;
        }
        if (encoded_key > acc.max_key) {
          acc.max_key = encoded_key;
          acc.max_val = val;
        }
      }

      if (!acc.distinct_capped) {
        acc.distinct_keys.insert(encoded_key);
        if (acc.distinct_keys.size() >= kMaxExactNdvSamples) {
          acc.distinct_capped = true;
          acc.non_null_at_cap = acc.non_null_count;
        }
      }
    }
  }
  if (!iter->status().ok()) {
    return iter->status();
  }

  TableStats stats;
  stats.table_id = table.table_id;
  stats.row_count = row_count;
  stats.column_stats.reserve(user_col_count);

  for (size_t c = 0; c < user_col_count; ++c) {
    ColumnStatsAccumulator& acc = accs[c];
    ColumnStats cs;
    cs.col_id = table.columns[c].col_id;
    cs.null_frac = (row_count == 0)
                       ? 0.0
                       : static_cast<double>(acc.null_count) /
                             static_cast<double>(row_count);

    if (!acc.distinct_capped) {
      cs.ndv = static_cast<uint64_t>(acc.distinct_keys.size());
    } else {
      // Scale observed distinct density linearly across all non-NULL values,
      // clamped cleanly to [kMaxExactNdvSamples, non_null_count].
      const double scaled =
          static_cast<double>(kMaxExactNdvSamples) *
          (static_cast<double>(acc.non_null_count) /
           static_cast<double>(acc.non_null_at_cap));
      const uint64_t est =
          (scaled >= static_cast<double>(acc.non_null_count))
              ? acc.non_null_count
              : static_cast<uint64_t>(std::llround(scaled));
      cs.ndv = std::clamp(est, kMaxExactNdvSamples, acc.non_null_count);
    }

    cs.min_val = std::move(acc.min_val);
    cs.max_val = std::move(acc.max_val);
    stats.column_stats.push_back(std::move(cs));
  }

  return stats;
}

// Lowers a bound DML/SELECT statement through M1-M3 logical optimization (using
// persisted CBO statistics when `catalog` is non-null) into a `PhysicalPlanNode`
// tree ready for `EXPLAIN` formatting or `PipelineBuilder::BuildExecutor`.
Result<std::unique_ptr<PhysicalPlanNode>> BuildPhysicalPlan(
    const BoundStatement& bound, const Catalog* catalog) {
  auto logical_res = Planner::CreateLogicalPlan(bound);
  if (!logical_res.ok()) {
    return logical_res.status();
  }

  std::unique_ptr<LogicalPlanNode> optimized =
      Planner::OptimizeLogicalPlan(std::move(logical_res).value(), catalog);

  return Planner::CreatePhysicalPlan(*optimized, catalog);
}

// Lowers `physical_plan` into a multi-pipeline `PipelineExecutor`, executes all
// stages in topological order inside `txn`, rolls back only `stmt_write_set_`
// on runtime failure, and promotes statement writes into `txn_write_set_` on
// success.
Result<std::unique_ptr<PipelineExecutor>> ExecutePhysicalPlanInTxn(
    const PhysicalPlanNode& physical_plan, Transaction* txn, Catalog* catalog,
    bool collect_telemetry, const ExecContext* exec_ctx,
    double* out_elapsed_ms) {
  auto exec_res = PipelineBuilder::BuildExecutor(
      physical_plan, txn, catalog, collect_telemetry, exec_ctx);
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

  // Promote buffered `stmt_write_set_` writes into `txn_write_set_` so
  // subsequent statements in an explicit transaction observe their own writes
  // while leaving `txn` open until `COMMIT` / `ROLLBACK`.
  txn->CommitStatement();
  return exec;
}

QueryResult FormatExplainQueryResult(const std::string& plan_text) {
  QueryResult result;
  result.command_tag = "EXPLAIN";
  result.columns.push_back(
      ColumnSchema{"QUERY PLAN", LogicalType{TypeId::TEXT}});

  // Split indented multi-line physical plan text into 1-column `TEXT` rows,
  // matching PostgreSQL's `EXPLAIN` output framing.
  std::istringstream lines(plan_text);
  std::string line;
  while (std::getline(lines, line)) {
    result.rows.push_back({Value::MakeText(std::move(line))});
  }

  return result;
}

}  // namespace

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
    if (conn_id_ == 0 && db_->session_registry() != nullptr) {
      conn_id_ = db_->session_registry()->AllocateEmbeddedPid();
    }
  }
  reset_gucs_.application_name = init.application_name;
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
  // Always abort & destroy any catalog overlay and `active_txn_` BEFORE
  // unlocking `txn_schema_excl_lock_` / `txn_schema_lock_`, and unregister
  // from `SessionRegistry` ONLY AFTER any active txn and schema lock are
  // released cleanly.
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
    case ast::StmtKind::CREATE_TABLE:
    case ast::StmtKind::DROP_TABLE:
    case ast::StmtKind::CREATE_INDEX:
    case ast::StmtKind::DROP_INDEX:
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

Status Session::EnsureSafeSnapshot(
    Transaction* txn, std::shared_lock<SharedGate>* held_shared_lock) {
  if (!NeedsSafeSnapshot(txn)) {
    return Status::Ok();
  }

  // `READ ONLY` transactions can never hold an exclusive schema lock.
  // Temporarily releasing any held shared `schema_lock_` while sleeping on
  // `SsiManager::State::cv` prevents cross-subsystem deadlocks when a
  // concurrent `SERIALIZABLE` RW transaction tries to upgrade `schema_lock_`
  // to exclusive for DDL before committing.
  assert(!txn_schema_excl_lock_.owns_lock());
  if (held_shared_lock != nullptr && held_shared_lock->owns_lock()) {
    held_shared_lock->unlock();
  }

  // Wait zero-polling on `SsiManager` until a provably safe snapshot is
  // obtained (honoring `statement_timeout`, `pg_cancel_backend`, and
  // termination).
  Status safe_st = db_->txn_manager()->AcquireSafeSnapshot(txn, activity_.get());
  if (!safe_st.ok()) {
    return safe_st;
  }

  // Re-acquire the caller's shared `schema_lock_` immediately after acquiring
  // the safe snapshot (still before binding/planning any query).
  if (held_shared_lock != nullptr) {
    if (db_->catalog() == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Session missing Catalog while re-acquiring schema lock");
    }
    auto lock_res = db_->catalog()->TryAcquireSchemaSharedLock(
        activity_.get(), gucs_.effective.lock_timeout_ms);
    if (!lock_res.ok()) {
      return lock_res.status();
    }
    *held_shared_lock = std::move(lock_res).value();
  }

  return Status::Ok();
}

void Session::SyncApplicationName() noexcept {
  if (activity_) {
    activity_->SetApplicationName(gucs_.effective.application_name);
  }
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

bool Session::HoldsAnyTxnSchemaLock() const noexcept {
  return txn_schema_lock_.owns_lock() || txn_schema_excl_lock_.owns_lock();
}

void Session::UnlockTxnSchemaLocks() noexcept {
  if (txn_schema_excl_lock_.owns_lock()) {
    txn_schema_excl_lock_.unlock();
  }
  if (txn_schema_lock_.owns_lock()) {
    txn_schema_lock_.unlock();
  }
}

Status Session::UpgradeTxnSchemaLockToExclusive() {
  if (db_ == nullptr || db_->catalog() == nullptr ||
      db_->txn_manager() == nullptr || !active_txn_) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Session::UpgradeTxnSchemaLockToExclusive called without active "
        "transaction");
  }

  if (txn_schema_excl_lock_.owns_lock()) {
    return Status::Ok();
  }

  Catalog* catalog = db_->catalog();

  // Defensive guard: an active `IN_TXN` session normally holds shared
  // `txn_schema_lock_`, unless a prior safe-snapshot wait left it unlocked
  // before recovery. Acquire shared lock first so
  // `TryUpgradeSchemaLockToExclusive` always observes a held shared lock.
  if (!txn_schema_lock_.owns_lock()) {
    auto lock_res = catalog->TryAcquireSchemaSharedLock(
        activity_.get(), gucs_.effective.lock_timeout_ms);
    if (!lock_res.ok()) {
      return lock_res.status();
    }
    txn_schema_lock_ = std::move(lock_res).value();
  }

  // Supply a zero-nesting `LockManager` WFG probe so `SharedGate` can detect
  // cross-lock `RowLock <-> SchemaLock` cycles immediately while waiting for
  // concurrent readers to drain.
  auto deadlock_check = [txn_mgr = db_->txn_manager(),
                         txn_id = active_txn_->txn_id()]() {
    return txn_mgr->lock_manager() != nullptr &&
           txn_mgr->lock_manager()->HasWaiterForHolder(txn_id);
  };

  return catalog->TryUpgradeSchemaLockToExclusive(
      txn_schema_lock_, activity_.get(), gucs_.effective.lock_timeout_ms,
      std::move(deadlock_check), &txn_schema_excl_lock_);
}

void Session::AbortAndResetExplicitTxn(std::string_view reason) {
  if (active_txn_) {
    const uint64_t txn_id = active_txn_->txn_id();

    // Discard any uncommitted transactional catalog overlay strictly BEFORE
    // unlocking `txn_schema_excl_lock_` so no concurrent session can ever
    // observe uncommitted DDL state or collide on the single active overlay.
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

  UnlockTxnSchemaLocks();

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
  Catalog* catalog = db_->catalog();
  TxnManager* txn_mgr = db_->txn_manager();

  // DDL fairness invariant: always release any previous shared or exclusive
  // schema lock BEFORE acquiring the chained transaction's fresh shared lock.
  // `SharedGate` blocks readers whenever `waiting_writers_ > 0`, so dropping
  // and re-acquiring the shared lock gives any queued DDL writer immediate
  // priority between chained transactions instead of starving it indefinitely.
  // `active_txn_` is always reset/aborted prior to calling `BeginChainedTxn`
  // so no `Transaction` handle ever outlives its schema lock.
  UnlockTxnSchemaLocks();

  auto lock_res = catalog->TryAcquireSchemaSharedLock(
      activity_.get(), gucs_.effective.lock_timeout_ms);
  if (!lock_res.ok()) {
    txn_state_ = TxnState::IDLE;
    idle_in_txn_since_ns_ = 0;
    SyncActivityTxnState();
    return lock_res.status();
  }
  std::shared_lock<SharedGate> schema_lock = std::move(lock_res).value();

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

  txn_schema_lock_ = std::move(schema_lock);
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
      IsolationLevelName(active_txn_->isolation_level()),
      AccessModeName(active_txn_->access_mode()),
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

  // If this transaction entered `FAILED_TXN` while `txn_schema_lock_` was
  // temporarily unlocked during a `DEFERRABLE` safe-snapshot wait, re-acquire
  // shared `txn_schema_lock_` BEFORE transitioning back to `IN_TXN` (keeping
  // `FAILED_TXN` intact on timeout/cancel or aborting on `57P01`).
  if (!HoldsAnyTxnSchemaLock()) {
    if (db_ == nullptr || db_->catalog() == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Session missing Catalog on ROLLBACK TO SAVEPOINT");
    }
    auto lock_res = db_->catalog()->TryAcquireSchemaSharedLock(
        activity_.get(), gucs_.effective.lock_timeout_ms);
    if (!lock_res.ok()) {
      if (lock_res.status().sql_state() == SqlState::ADMIN_SHUTDOWN) {
        AbortForTermination();
      }
      return lock_res.status();
    }
    txn_schema_lock_ = std::move(lock_res).value();
  }

  // `ROLLBACK TO SAVEPOINT` recovers an aborted (`FAILED_TXN` / `'E'`) block
  // back to active `IN_TXN` (`'T'`).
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

QueryResult Session::ApplySessionCharacteristics(
    const ast::SetSessionCharacteristicsStmt& stmt) noexcept {
  if (stmt.isolation_level.has_value()) {
    session_default_txn_chars_.isolation_level = *stmt.isolation_level;
  }
  if (stmt.access_mode.has_value()) {
    session_default_txn_chars_.access_mode = *stmt.access_mode;
  }
  if (stmt.deferrable.has_value()) {
    session_default_txn_chars_.deferrable = *stmt.deferrable;
  }
  return QueryResult{.command_tag = "SET"};
}

Result<QueryResult> Session::ExecuteSetGuc(const ast::SetGucStmt& stmt) {
  if (stmt.is_reset_all) {
    gucs_.session = reset_gucs_;
    gucs_.effective = reset_gucs_;
    session_default_txn_chars_ = TxnCharacteristics{
        IsolationLevel::REPEATABLE_READ, AccessMode::READ_WRITE,
        /*deferrable=*/false};
    SyncApplicationName();
    return QueryResult{.command_tag = "RESET"};
  }

  if (IsReadOnlyGuc(stmt.name)) {
    return Status::Errorf(SqlState::FEATURE_NOT_SUPPORTED,
                          "parameter \"{}\" cannot be changed", stmt.name);
  }

  const char* tag = stmt.is_reset ? "RESET" : "SET";
  const bool persist_session = !stmt.is_local;
  const bool apply_effective = (txn_state_ == TxnState::IN_TXN) || !stmt.is_local;

  auto apply_timeout_guc = [&](uint64_t SessionGucs::* field)
      -> Result<QueryResult> {
    uint64_t new_val = reset_gucs_.*field;
    if (!stmt.is_default && !stmt.is_reset) {
      auto parsed = ParsePgTimeoutMs(stmt.value_text);
      if (!parsed.ok()) {
        return parsed.status();
      }
      new_val = parsed.value();
    }
    if (persist_session) {
      gucs_.session.*field = new_val;
    }
    if (apply_effective) {
      gucs_.effective.*field = new_val;
    }
    return QueryResult{.command_tag = tag};
  };

  if (stmt.name == "statement_timeout") {
    return apply_timeout_guc(&SessionGucs::statement_timeout_ms);
  }

  if (stmt.name == "idle_in_transaction_session_timeout") {
    return apply_timeout_guc(&SessionGucs::idle_in_txn_timeout_ms);
  }

  if (stmt.name == "lock_timeout") {
    return apply_timeout_guc(&SessionGucs::lock_timeout_ms);
  }

  if (stmt.name == "application_name") {
    const std::string new_val =
        (stmt.is_default || stmt.is_reset) ? reset_gucs_.application_name
                                           : stmt.value_text;
    if (persist_session) {
      gucs_.session.application_name = new_val;
    }
    if (apply_effective) {
      gucs_.effective.application_name = new_val;
      SyncApplicationName();
    }
    return QueryResult{.command_tag = tag};
  }

  return Status::Errorf(SqlState::UNDEFINED_OBJECT,
                        "unrecognized configuration parameter \"{}\"",
                        stmt.name);
}

Result<QueryResult> Session::ExecuteShowGuc(
    const ast::ShowGucStmt& stmt) const {
  std::optional<std::string> val;
  if (stmt.name == "statement_timeout") {
    val = FormatPgTimeoutMs(gucs_.effective.statement_timeout_ms);
  } else if (stmt.name == "idle_in_transaction_session_timeout") {
    val = FormatPgTimeoutMs(gucs_.effective.idle_in_txn_timeout_ms);
  } else if (stmt.name == "lock_timeout") {
    val = FormatPgTimeoutMs(gucs_.effective.lock_timeout_ms);
  } else if (stmt.name == "application_name") {
    val = gucs_.effective.application_name;
  } else if (stmt.name == "server_version") {
    val = "16.0 (RockSQL)";
  } else if (stmt.name == "transaction_isolation") {
    const IsolationLevel iso =
        (txn_state_ == TxnState::IN_TXN && active_txn_)
            ? active_txn_->isolation_level()
            : session_default_txn_chars_.isolation_level;
    val = std::string(PgIsolationDisplay(iso));
  } else if (stmt.name == "transaction_read_only") {
    const AccessMode mode =
        (txn_state_ == TxnState::IN_TXN && active_txn_)
            ? active_txn_->access_mode()
            : session_default_txn_chars_.access_mode;
    val = std::string(PgReadOnlyDisplay(mode));
  } else if (stmt.name == "transaction_deferrable") {
    const bool deferrable =
        (txn_state_ == TxnState::IN_TXN && active_txn_)
            ? active_txn_->is_deferrable()
            : session_default_txn_chars_.deferrable;
    val = std::string(PgDeferrableDisplay(deferrable));
  } else if (stmt.name == "default_transaction_isolation") {
    val = std::string(
        PgIsolationDisplay(session_default_txn_chars_.isolation_level));
  } else if (stmt.name == "default_transaction_read_only") {
    val = std::string(
        PgReadOnlyDisplay(session_default_txn_chars_.access_mode));
  } else if (stmt.name == "default_transaction_deferrable") {
    val = std::string(
        PgDeferrableDisplay(session_default_txn_chars_.deferrable));
  } else {
    return Status::Errorf(SqlState::UNDEFINED_OBJECT,
                          "unrecognized configuration parameter \"{}\"",
                          stmt.name);
  }

  QueryResult result;
  result.command_tag = "SHOW";
  result.columns.push_back(ColumnSchema{stmt.name, LogicalType{TypeId::TEXT}});
  result.rows.push_back({Value::MakeText(std::move(*val))});
  return result;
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
    const ExecContext* exec_ctx) {
  auto dispatch = [&]() -> Result<QueryResult> {
    switch (txn_state_) {
      case TxnState::FAILED_TXN:
        return ExecuteInFailedTxnState(stmt);
      case TxnState::IN_TXN:
        return ExecuteInActiveTxnState(stmt, param_type_hints, exec_ctx);
      case TxnState::IDLE:
        return ExecuteInIdleState(stmt, param_type_hints, exec_ctx);
    }
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session encountered unknown transaction state");
  };

  Result<QueryResult> res = dispatch();
  if (!res.ok() && res.status().sql_state() == SqlState::ADMIN_SHUTDOWN) {
    // Ensure a terminated session (`57P01`) never leaves `active_txn_` or
    // `txn_schema_lock_` pinned regardless of which statement phase triggered it.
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
    const ExecContext* exec_ctx) {
  Catalog* catalog = db_->catalog();
  TxnManager* txn_mgr = db_->txn_manager();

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

    // Pin shared `schema_lock_` BEFORE creating `active_txn_` so DDL can never
    // run mid-transaction, while concurrent explicit transactions share the lock.
    auto lock_res = catalog->TryAcquireSchemaSharedLock(
        activity_.get(), gucs_.effective.lock_timeout_ms);
    if (!lock_res.ok()) {
      return lock_res.status();
    }
    std::shared_lock<SharedGate> schema_lock = std::move(lock_res).value();
    std::unique_ptr<Transaction> txn =
        txn_mgr->Begin(iso, mode, deferrable, conn_id_);
    if (!txn) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Session::Execute failed to begin transaction");
    }

    txn_schema_lock_ = std::move(schema_lock);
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
        IsolationLevelName(active_txn_->isolation_level()),
        AccessModeName(active_txn_->access_mode()),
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
    return ExecuteDdl(stmt);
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
  // Holds `schema_lock_` SHARED so concurrent SELECT/DML sessions run freely
  // while `DROP TABLE` / DDL serialize around it. `Catalog::UpdateTableStats`
  // takes `cache_mu_` uniquely under shared `schema_lock_` (`schema_lock_` ->
  // `cache_mu_`).
  if (stmt.kind == ast::StmtKind::ANALYZE) {
    auto lock_res = catalog->TryAcquireSchemaSharedLock(
        activity_.get(), gucs_.effective.lock_timeout_ms);
    if (!lock_res.ok()) {
      return lock_res.status();
    }
    auto schema_lock = std::move(lock_res).value();
    return ExecuteAnalyze(stmt);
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

  // Hold `schema_lock_` SHARED across bind -> optimize -> plan -> execute ->
  // commit whenever the statement may touch persistent user tables or catalog
  // schema tables. Pure scalar queries (`pg_cancel_backend`,
  // `pg_terminate_backend`, `pg_backend_pid`, `pg_sleep`) and
  // `pg_stat_activity` / `pg_locks` scans never touch user table keyspaces, so
  // skipping `schema_lock_` lets an admin session inspect live sessions and
  // locks and cancel a blocked DDL writer even while `waiting_writers > 0`.
  //
  // For `SERIALIZABLE READ ONLY DEFERRABLE`, defer acquiring shared
  // `schema_lock_` until AFTER `EnsureSafeSnapshot()` returns so sleeping on
  // `SsiManager::State::cv` never blocks a concurrent RW transaction from
  // upgrading `schema_lock_` for DDL. For all other modes, acquire
  // `schema_lock_` strictly BEFORE `txn_mgr->Begin()` so `read_ts_` observes
  // any just-committed DDL.
  std::shared_lock<SharedGate> schema_lock;
  std::unique_ptr<Transaction> txn;
  const bool lock_free_admin = IsLockFreeAdminSelect(stmt);
  const bool defer_schema_lock =
      !lock_free_admin &&
      session_default_txn_chars_.isolation_level ==
          IsolationLevel::SERIALIZABLE &&
      session_default_txn_chars_.access_mode == AccessMode::READ_ONLY &&
      session_default_txn_chars_.deferrable;

  if (lock_free_admin || defer_schema_lock) {
    if (activity_) {
      if (Status st = activity_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
  } else {
    auto lock_res = catalog->TryAcquireSchemaSharedLock(
        activity_.get(), gucs_.effective.lock_timeout_ms);
    if (!lock_res.ok()) {
      return lock_res.status();
    }
    schema_lock = std::move(lock_res).value();
  }

  txn = txn_mgr->Begin(session_default_txn_chars_.isolation_level,
                       session_default_txn_chars_.access_mode,
                       session_default_txn_chars_.deferrable, conn_id_);
  if (!txn) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session::Execute failed to begin transaction");
  }
  last_txn_id_ = txn->txn_id();

  if (!lock_free_admin) {
    if (Status safe_st = EnsureSafeSnapshot(txn.get(), nullptr);
        !safe_st.ok()) {
      txn_mgr->Abort(txn.get());
      if (safe_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
        AbortForTermination();
      }
      return safe_st;
    }

    if (defer_schema_lock) {
      auto lock_res = catalog->TryAcquireSchemaSharedLock(
          activity_.get(), gucs_.effective.lock_timeout_ms);
      if (!lock_res.ok()) {
        txn_mgr->Abort(txn.get());
        if (lock_res.status().sql_state() == SqlState::ADMIN_SHUTDOWN) {
          AbortForTermination();
        }
        return lock_res.status();
      }
      schema_lock = std::move(lock_res).value();
    }
  }

  auto exec_res =
      ExecutePlanInTxn(stmt, txn.get(), param_type_hints, exec_ctx);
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
    const ExecContext* exec_ctx) {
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
    const size_t write_count = active_txn_->write_count();
    const TxnCharacteristics prev_chars = active_txn_->characteristics();
    last_txn_id_ = txn_id;

    // Attempt atomic MVCC + transactional catalog commit BEFORE releasing
    // `txn_schema_lock_` / `txn_schema_excl_lock_`. Regardless of whether
    // Commit succeeds or fails (e.g. `40001` / `23505`), PostgreSQL ends the
    // transaction block, clears open portals, and restores `'I'` (without
    // chaining on commit failure).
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

    UnlockTxnSchemaLocks();
    txn_state_ = TxnState::IDLE;
    idle_in_txn_since_ns_ = 0;
    SyncActivityTxnState();
    return QueryResult{.command_tag = "COMMIT"};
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

  if (stmt.kind == ast::StmtKind::ROLLBACK_TO_SAVEPOINT) {
    const auto& rb_sp = static_cast<const ast::RollbackToSavepointStmt&>(stmt);
    return ExecuteRollbackToSavepoint(rb_sp.name);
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
  // `IN_TXN` (Upgrades Shared `txn_schema_lock_` -> Exclusive)
  // ---------------------------------------------------------------------------
  if (IsDdlStmt(stmt.kind)) {
    if (!active_txn_) {
      txn_state_ = TxnState::FAILED_TXN;
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Session missing active transaction");
    }

    // Check read-only rejection (`25006`) strictly BEFORE upgrading
    // `schema_lock_` so a `READ ONLY` transaction never blocks DDL writers or
    // triggers upgrade deadlock detection.
    if (Status ro_st = CheckReadOnlyReject(stmt, active_txn_->access_mode());
        !ro_st.ok()) {
      return FailInTxn(std::move(ro_st));
    }

    if (Status up_st = UpgradeTxnSchemaLockToExclusive(); !up_st.ok()) {
      if (up_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
        AbortForTermination();
        return up_st;
      }
      return FailInTxn(std::move(up_st));
    }

    // Mark the transaction as having consumed snapshot/catalog state (forbidding
    // subsequent `SET TRANSACTION` with `25001`), and refresh `READ COMMITTED`
    // `read_ts_` strictly AFTER acquiring exclusive `schema_lock_` so
    // `CREATE INDEX` backfills observe `read_ts_ == global_ts_`.
    active_txn_->MarkQueryExecuted();
    txn_mgr->BeginStatement(active_txn_.get());

    auto ddl_res = ExecuteDdlInTxn(stmt);
    if (!ddl_res.ok()) {
      active_txn_->RollbackStatement();
      if (ddl_res.status().sql_state() == SqlState::ADMIN_SHUTDOWN) {
        AbortForTermination();
      } else {
        txn_state_ = TxnState::FAILED_TXN;
      }
      return ddl_res.status();
    }
    return ddl_res;
  }

  // ---------------------------------------------------------------------------
  // `EXPLAIN [ANALYZE]` Inside `IN_TXN` (Reuses Held `txn_schema_lock_`)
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
  // DML & `SELECT` Inside `IN_TXN` (Reuses Held `txn_schema_lock_`)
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
  // a `SERIALIZABLE READ ONLY DEFERRABLE` transaction (rather than on `BEGIN`
  // or `SET TRANSACTION`), temporarily releasing `txn_schema_lock_` around
  // `AcquireSafeSnapshot` so concurrent DDL upgrades cannot deadlock, then
  // re-acquiring shared `txn_schema_lock_` before marking `query_executed_`.
  if (Status safe_st = EnsureSafeSnapshot(active_txn_.get(), &txn_schema_lock_);
      !safe_st.ok()) {
    if (safe_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
      AbortForTermination();
      return safe_st;
    }
    return FailInTxn(std::move(safe_st));
  }

  // Record that a snapshot-consuming query/DML ran in this transaction so any
  // subsequent `SET TRANSACTION` rejects with `25001`.
  active_txn_->MarkQueryExecuted();

  // Refresh statement snapshot `read_ts_` if `READ_COMMITTED`.
  txn_mgr->BeginStatement(active_txn_.get());

  auto exec_res =
      ExecutePlanInTxn(stmt, active_txn_.get(), param_type_hints, exec_ctx);
  if (!exec_res.ok()) {
    // Discard only the failing statement's buffered mutations, then mark the
    // explicit transaction block aborted (`'E'`) until `ROLLBACK`/`COMMIT`
    // (or abort the entire transaction immediately on `57P01`).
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

Result<QueryResult> Session::ExecuteDdl(const ast::Statement& stmt) {
  Catalog* catalog = db_->catalog();
  TxnManager* txn_mgr = db_->txn_manager();
  const auto t0 = std::chrono::steady_clock::now();

  auto elapsed_ms = [&t0]() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
        .count();
  };

  // Acquire `schema_lock_` EXCLUSIVELY so no concurrent DML/SELECT transaction
  // reads or writes a table while its catalog definition, index metadata, or
  // keyspace range is modified. Lock order: `schema_lock_` -> `cache_mu_` ->
  // `commit_mutex_`. Enforces `lock_timeout` (`55P03`) alongside cancellation.
  auto lock_res = catalog->TryAcquireSchemaExclusiveLock(
      activity_.get(), gucs_.effective.lock_timeout_ms);
  if (!lock_res.ok()) {
    return lock_res.status();
  }
  auto schema_lock = std::move(lock_res).value();

  auto bound_res = Binder::Bind(stmt, *catalog);
  if (!bound_res.ok()) {
    return bound_res.status();
  }

  const BoundStatement& bound = *bound_res.value();
  switch (bound.kind) {
    case BoundStmtKind::CREATE_TABLE: {
      const auto& create = static_cast<const BoundCreateTable&>(bound);
      auto tbl_res = catalog->CreateTable(create.request);
      if (!tbl_res.ok()) {
        return tbl_res.status();
      }
      spdlog::info(
          "ddl_create_table conn_id={} schema={} table={} cols={} "
          "elapsed_ms={:.2f}",
          conn_id_, create.request.schema_name, create.request.table_name,
          create.request.columns.size(), elapsed_ms());
      return QueryResult{.command_tag = "CREATE TABLE"};
    }

    case BoundStmtKind::DROP_TABLE: {
      const auto& drop = static_cast<const BoundDropTable&>(bound);
      if (Status st = catalog->DropTable(drop.schema_name, drop.table_name,
                                         drop.if_exists, txn_mgr);
          !st.ok()) {
        return st;
      }
      spdlog::info(
          "ddl_drop_table conn_id={} schema={} table={} if_exists={} "
          "elapsed_ms={:.2f}",
          conn_id_, drop.schema_name, drop.table_name, drop.if_exists,
          elapsed_ms());
      return QueryResult{.command_tag = "DROP TABLE"};
    }

    case BoundStmtKind::CREATE_INDEX: {
      const auto& create_idx = static_cast<const BoundCreateIndex&>(bound);
      auto idx_res = catalog->CreateIndex(create_idx.request, txn_mgr);
      if (!idx_res.ok()) {
        return idx_res.status();
      }
      spdlog::info(
          "ddl_create_index conn_id={} schema={} index={} table={} unique={} "
          "elapsed_ms={:.2f}",
          conn_id_, create_idx.request.schema_name,
          create_idx.request.index_name, create_idx.request.table_name,
          create_idx.request.is_unique, elapsed_ms());
      return QueryResult{.command_tag = "CREATE INDEX"};
    }

    case BoundStmtKind::DROP_INDEX: {
      const auto& drop_idx = static_cast<const BoundDropIndex&>(bound);
      if (Status st = catalog->DropIndex(drop_idx.schema_name,
                                         drop_idx.index_name,
                                         drop_idx.if_exists, txn_mgr);
          !st.ok()) {
        return st;
      }
      spdlog::info(
          "ddl_drop_index conn_id={} schema={} index={} if_exists={} "
          "elapsed_ms={:.2f}",
          conn_id_, drop_idx.schema_name, drop_idx.index_name,
          drop_idx.if_exists, elapsed_ms());
      return QueryResult{.command_tag = "DROP INDEX"};
    }

    default:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Session::ExecuteDdl encountered non-DDL statement");
  }
}

Result<QueryResult> Session::ExecuteDdlInTxn(const ast::Statement& stmt) {
  if (db_ == nullptr || db_->catalog() == nullptr || !active_txn_) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Session::ExecuteDdlInTxn called without active transaction");
  }

  Catalog* catalog = db_->catalog();
  const uint64_t txn_id = active_txn_->txn_id();
  const size_t sp_depth = active_txn_->savepoint_depth();
  const auto t0 = std::chrono::steady_clock::now();

  auto elapsed_ms = [&t0]() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
        .count();
  };

  // Exclusive `txn_schema_excl_lock_` is already held, and `Binder::Bind`
  // observes `Catalog`'s `active_txn_overlay_` transparently.
  auto bound_res = Binder::Bind(stmt, *catalog);
  if (!bound_res.ok()) {
    return bound_res.status();
  }

  const BoundStatement& bound = *bound_res.value();
  switch (bound.kind) {
    case BoundStmtKind::CREATE_TABLE: {
      const auto& create = static_cast<const BoundCreateTable&>(bound);
      auto tbl_res =
          catalog->CreateTableInTxn(create.request, txn_id, sp_depth);
      if (!tbl_res.ok()) {
        return tbl_res.status();
      }
      spdlog::info(
          "ddl_create_table conn_id={} txn_id={} in_txn=true schema={} "
          "table={} cols={} elapsed_ms={:.2f}",
          conn_id_, txn_id, create.request.schema_name,
          create.request.table_name, create.request.columns.size(),
          elapsed_ms());
      return QueryResult{.command_tag = "CREATE TABLE"};
    }

    case BoundStmtKind::DROP_TABLE: {
      const auto& drop = static_cast<const BoundDropTable&>(bound);
      if (Status st = catalog->DropTableInTxn(
              drop.schema_name, drop.table_name, drop.if_exists, txn_id,
              sp_depth);
          !st.ok()) {
        return st;
      }
      spdlog::info(
          "ddl_drop_table conn_id={} txn_id={} in_txn=true schema={} "
          "table={} if_exists={} elapsed_ms={:.2f}",
          conn_id_, txn_id, drop.schema_name, drop.table_name, drop.if_exists,
          elapsed_ms());
      return QueryResult{.command_tag = "DROP TABLE"};
    }

    case BoundStmtKind::CREATE_INDEX: {
      const auto& create_idx = static_cast<const BoundCreateIndex&>(bound);
      auto idx_res = catalog->CreateIndexInTxn(
          create_idx.request, active_txn_.get(), sp_depth);
      if (!idx_res.ok()) {
        return idx_res.status();
      }
      spdlog::info(
          "ddl_create_index conn_id={} txn_id={} in_txn=true schema={} "
          "index={} table={} unique={} elapsed_ms={:.2f}",
          conn_id_, txn_id, create_idx.request.schema_name,
          create_idx.request.index_name, create_idx.request.table_name,
          create_idx.request.is_unique, elapsed_ms());
      return QueryResult{.command_tag = "CREATE INDEX"};
    }

    case BoundStmtKind::DROP_INDEX: {
      const auto& drop_idx = static_cast<const BoundDropIndex&>(bound);
      if (Status st = catalog->DropIndexInTxn(
              drop_idx.schema_name, drop_idx.index_name, drop_idx.if_exists,
              txn_id, sp_depth);
          !st.ok()) {
        return st;
      }
      spdlog::info(
          "ddl_drop_index conn_id={} txn_id={} in_txn=true schema={} "
          "index={} if_exists={} elapsed_ms={:.2f}",
          conn_id_, txn_id, drop_idx.schema_name, drop_idx.index_name,
          drop_idx.if_exists, elapsed_ms());
      return QueryResult{.command_tag = "DROP INDEX"};
    }

    default:
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Session::ExecuteDdlInTxn encountered non-DDL statement");
  }
}

Result<QueryResult> Session::ExecuteAnalyze(const ast::Statement& stmt) {
  Catalog* catalog = db_->catalog();
  TxnManager* txn_mgr = db_->txn_manager();
  const auto t0 = std::chrono::steady_clock::now();

  auto bound_res = Binder::Bind(stmt, *catalog);
  if (!bound_res.ok()) {
    return bound_res.status();
  }
  if (bound_res.value()->kind != BoundStmtKind::ANALYZE) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session::ExecuteAnalyze expected BoundAnalyze");
  }

  const auto& bound = static_cast<const BoundAnalyze&>(*bound_res.value());
  std::vector<std::shared_ptr<const TableCatalogEntry>> targets;
  if (bound.table.has_value()) {
    targets.push_back(*bound.table);
  } else {
    targets = catalog->ListTables();
  }

  // Pin a read-only REPEATABLE_READ snapshot in `TxnManager::ActiveTxnRegistry`
  // so `OldestActiveReadTs()` stays `<= txn->read_ts()` throughout the scan
  // across one or all tables, preventing concurrent `MvccGc` / `VACUUM` from
  // reclaiming versions visible to `ANALYZE`. Read-only `Commit()` fast-paths
  // without acquiring `commit_mutex_` or touching WAL.
  std::unique_ptr<Transaction> txn =
      txn_mgr->Begin(IsolationLevel::REPEATABLE_READ, AccessMode::READ_ONLY,
                     /*deferrable=*/false, conn_id_);
  if (!txn) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session::ExecuteAnalyze failed to begin transaction");
  }
  last_txn_id_ = txn->txn_id();

  uint64_t total_rows = 0;
  size_t analyzed_tables = 0;

  for (const auto& table : targets) {
    if (!table) {
      continue;
    }

    auto stats_res = AnalyzeSingleTable(*txn, *table);
    if (!stats_res.ok()) {
      txn_mgr->Abort(txn.get());
      return stats_res.status();
    }

    total_rows += stats_res.value().row_count;
    ++analyzed_tables;

    if (Status st = catalog->UpdateTableStats(stats_res.value()); !st.ok()) {
      txn_mgr->Abort(txn.get());
      return st;
    }
  }

  if (Status commit_st = txn_mgr->Commit(txn.get()); !commit_st.ok()) {
    txn_mgr->Abort(txn.get());
    return commit_st;
  }

  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t0)
          .count();
  spdlog::info(
      "analyze_complete conn_id={} tables={} total_rows={} elapsed_ms={:.2f}",
      conn_id_, analyzed_tables, total_rows, elapsed_ms);

  return QueryResult{.command_tag = "ANALYZE"};
}

Result<QueryResult> Session::ExecuteExplain(
    const ast::Statement& stmt, Transaction* active_txn,
    const std::vector<LogicalType>* param_type_hints,
    const ExecContext* exec_ctx) {
  Catalog* catalog = db_->catalog();
  TxnManager* txn_mgr = db_->txn_manager();

  const auto* explain_ast =
      (stmt.kind == ast::StmtKind::EXPLAIN)
          ? &static_cast<const ast::ExplainStmt&>(stmt)
          : nullptr;
  const bool ast_analyze = (explain_ast != nullptr && explain_ast->analyze);
  const bool inner_lock_free_admin =
      (explain_ast != nullptr && explain_ast->inner != nullptr &&
       IsLockFreeAdminSelect(*explain_ast->inner));

  // Destruction order invariant: `owned_txn` MUST follow `owned_schema_lock`
  // so any auto-commit transaction aborts/destroys before unlocking
  // `schema_lock_`.
  std::shared_lock<SharedGate> owned_schema_lock;
  std::unique_ptr<Transaction> owned_txn;
  Transaction* run_txn = active_txn;

  if (active_txn == nullptr) {
    // IDLE `EXPLAIN [ANALYZE]`:
    // When `EXPLAIN ANALYZE` runs on a non-lock-free query under
    // `SERIALIZABLE READ ONLY DEFERRABLE`, acquire the safe snapshot BEFORE
    // acquiring temporary `schema_lock_` so sleeping on `SsiManager::State::cv`
    // never blocks concurrent DDL schema-lock upgrades.
    const bool defer_schema_lock =
        ast_analyze && !inner_lock_free_admin &&
        session_default_txn_chars_.isolation_level ==
            IsolationLevel::SERIALIZABLE &&
        session_default_txn_chars_.access_mode == AccessMode::READ_ONLY &&
        session_default_txn_chars_.deferrable;

    if (defer_schema_lock) {
      if (activity_) {
        if (Status st = activity_->CheckCancelled(); !st.ok()) {
          return st;
        }
      }

      owned_txn = txn_mgr->Begin(session_default_txn_chars_.isolation_level,
                                 session_default_txn_chars_.access_mode,
                                 session_default_txn_chars_.deferrable,
                                 conn_id_);
      if (!owned_txn) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Session::ExecuteExplain failed to begin transaction");
      }
      last_txn_id_ = owned_txn->txn_id();
      run_txn = owned_txn.get();

      if (Status safe_st = EnsureSafeSnapshot(run_txn, nullptr);
          !safe_st.ok()) {
        txn_mgr->Abort(owned_txn.get());
        return safe_st;
      }
    }

    auto lock_res = catalog->TryAcquireSchemaSharedLock(
        activity_.get(), gucs_.effective.lock_timeout_ms);
    if (!lock_res.ok()) {
      if (owned_txn) {
        txn_mgr->Abort(owned_txn.get());
      }
      return lock_res.status();
    }
    owned_schema_lock = std::move(lock_res).value();
  } else if (ast_analyze) {
    // `IN_TXN` `EXPLAIN ANALYZE`: release `txn_schema_lock_` around
    // `AcquireSafeSnapshot` and re-acquire it strictly BEFORE `Binder::Bind`
    // and `BuildPhysicalPlan` so the physical plan never references stale
    // catalog entries modified while waiting.
    if (Status safe_st = EnsureSafeSnapshot(active_txn, &txn_schema_lock_);
        !safe_st.ok()) {
      return safe_st;
    }
  }

  auto bound_res =
      (param_type_hints != nullptr)
          ? Binder::BindWithParams(stmt, *catalog, *param_type_hints, nullptr)
          : Binder::Bind(stmt, *catalog);
  if (!bound_res.ok()) {
    if (owned_txn) {
      txn_mgr->Abort(owned_txn.get());
    }
    return bound_res.status();
  }
  if (bound_res.value()->kind != BoundStmtKind::EXPLAIN) {
    if (owned_txn) {
      txn_mgr->Abort(owned_txn.get());
    }
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session::ExecuteExplain expected BoundExplain");
  }

  const auto& explain = static_cast<const BoundExplain&>(*bound_res.value());
  if (explain.inner == nullptr) {
    if (owned_txn) {
      txn_mgr->Abort(owned_txn.get());
    }
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session::ExecuteExplain missing inner statement");
  }

  auto physical_res = BuildPhysicalPlan(*explain.inner, catalog);
  if (!physical_res.ok()) {
    if (owned_txn) {
      txn_mgr->Abort(owned_txn.get());
    }
    return physical_res.status();
  }
  const PhysicalPlanNode& physical_plan = *physical_res.value();

  if (!explain.analyze) {
    return FormatExplainQueryResult(Planner::FormatExplain(physical_plan));
  }

  // `EXPLAIN ANALYZE`: execute the inner plan with per-operator telemetry inside
  // the active explicit transaction (leaving it open for subsequent COMMIT or
  // ROLLBACK) or inside a dedicated auto-commit transaction (committing DML
  // changes immediately upon completion, matching PostgreSQL). Because
  // `EXPLAIN ANALYZE` actually consumes the MVCC snapshot, it marks
  // `query_executed_` (unlike plain `EXPLAIN`, which only formats the plan).
  if (run_txn == nullptr) {
    owned_txn = txn_mgr->Begin(session_default_txn_chars_.isolation_level,
                               session_default_txn_chars_.access_mode,
                               session_default_txn_chars_.deferrable, conn_id_);
    if (!owned_txn) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Session::ExecuteExplain failed to begin transaction");
    }
    last_txn_id_ = owned_txn->txn_id();
    run_txn = owned_txn.get();
  }

  // Acquire a safe snapshot before marking `query_executed_` when running
  // `EXPLAIN ANALYZE` (plain `EXPLAIN` returned above without consuming a
  // snapshot). Autocommit `EXPLAIN ANALYZE` over lock-free admin SELECTs
  // skips waiting so monitoring queries stay non-blocking.
  const bool skip_safe_snapshot =
      (active_txn == nullptr) && inner_lock_free_admin;
  if (!skip_safe_snapshot) {
    if (Status safe_st = EnsureSafeSnapshot(
            run_txn, (active_txn != nullptr) ? &txn_schema_lock_
                                             : &owned_schema_lock);
        !safe_st.ok()) {
      if (owned_txn) {
        txn_mgr->Abort(owned_txn.get());
      }
      return safe_st;
    }
  }

  run_txn->MarkQueryExecuted();
  if (active_txn != nullptr) {
    // Refresh statement snapshot `read_ts_` if `READ_COMMITTED`.
    txn_mgr->BeginStatement(run_txn);
  }

  ExecContext effective_ctx;
  if (exec_ctx != nullptr) {
    effective_ctx = *exec_ctx;
  }
  if (effective_ctx.activity == nullptr) {
    effective_ctx.activity = activity_.get();
  }
  if (effective_ctx.session_registry == nullptr && db_ != nullptr) {
    effective_ctx.session_registry = db_->session_registry();
  }
  // Thread the session's active `lock_timeout` GUC into row-locking operators
  // (`PhysicalLockRows`, `PhysicalUpdate`, `PhysicalDelete`) during
  // `EXPLAIN ANALYZE`.
  effective_ctx.lock_timeout_ms = gucs_.effective.lock_timeout_ms;

  double elapsed_ms = 0.0;
  auto exec_res = ExecutePhysicalPlanInTxn(
      physical_plan, run_txn, catalog, /*collect_telemetry=*/true,
      &effective_ctx, &elapsed_ms);
  if (!exec_res.ok()) {
    if (owned_txn) {
      txn_mgr->Abort(owned_txn.get());
    }
    return exec_res.status();
  }

  if (owned_txn) {
    if (Status commit_st = txn_mgr->Commit(owned_txn.get()); !commit_st.ok()) {
      txn_mgr->Abort(owned_txn.get());
      return commit_st;
    }
  }

  const std::string plan_text = Planner::FormatExplain(
      physical_plan, &exec_res.value()->telemetry(), elapsed_ms);
  return FormatExplainQueryResult(plan_text);
}

Result<QueryResult> Session::ExecutePlanInTxn(
    const ast::Statement& stmt, Transaction* txn,
    const std::vector<LogicalType>* param_type_hints,
    const ExecContext* exec_ctx) {
  Catalog* catalog = db_->catalog();

  auto bound_res =
      (param_type_hints != nullptr)
          ? Binder::BindWithParams(stmt, *catalog, *param_type_hints, nullptr)
          : Binder::Bind(stmt, *catalog);
  if (!bound_res.ok()) {
    return bound_res.status();
  }
  const BoundStatement& bound = *bound_res.value();

  auto physical_res = BuildPhysicalPlan(bound, catalog);
  if (!physical_res.ok()) {
    return physical_res.status();
  }
  const PhysicalPlanNode& physical_plan = *physical_res.value();

  ExecContext effective_ctx;
  if (exec_ctx != nullptr) {
    effective_ctx = *exec_ctx;
  }
  if (effective_ctx.activity == nullptr) {
    effective_ctx.activity = activity_.get();
  }
  if (effective_ctx.session_registry == nullptr && db_ != nullptr) {
    effective_ctx.session_registry = db_->session_registry();
  }
  // Thread the session's active `lock_timeout` GUC into row-locking operators
  // (`PhysicalLockRows`, `PhysicalUpdate`, `PhysicalDelete`).
  effective_ctx.lock_timeout_ms = gucs_.effective.lock_timeout_ms;

  auto exec_res = ExecutePhysicalPlanInTxn(
      physical_plan, txn, catalog, /*collect_telemetry=*/false, &effective_ctx,
      nullptr);
  if (!exec_res.ok()) {
    return exec_res.status();
  }
  std::unique_ptr<PipelineExecutor> exec = std::move(exec_res).value();

  QueryResult result;
  if (physical_plan.kind == PhysicalPlanKind::INSERT) {
    const uint64_t affected = exec->rows_affected();
    result.command_tag = fmt::format("INSERT 0 {}", affected);
    result.rows_affected = affected;
    return result;
  }

  if (physical_plan.kind == PhysicalPlanKind::UPDATE) {
    const uint64_t affected = exec->rows_affected();
    result.command_tag = fmt::format("UPDATE {}", affected);
    result.rows_affected = affected;
    return result;
  }

  if (physical_plan.kind == PhysicalPlanKind::DELETE) {
    const uint64_t affected = exec->rows_affected();
    result.command_tag = fmt::format("DELETE {}", affected);
    result.rows_affected = affected;
    return result;
  }

  result.columns = physical_plan.schema;
  result.rows = exec->TakeResultRows();
  result.command_tag = fmt::format("SELECT {}", result.rows.size());
  return result;
}

}  // namespace rocksql
