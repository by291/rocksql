// =============================================================================
// server/session_extended_state.cpp — Extended Query Registry & Plan-Cache LRU
// =============================================================================
//
// Implements `ExtendedQueryRegistry`:
//   - Prepared statement lifecycle (`Parse`, `CloseStatement`,
//     `GetPreparedStatementStats`) and O(1) bounded per-session compiled
//     plan-payload LRU eviction (`plan_cache_lru_`, `plan_cache_bytes_`).
//   - Portal binding (`BindWithDecoder`, `BindValues`, `BindText`), schema
//     inspection (`DescribeStatement`, `DescribePortal`), streaming /
//     materialized execution (`ExecutePortal`, `ExecutePortalBatch`,
//     `ExecutePortalWithSink`, `AbortActivePortalExecute`), wire `COPY` portal
//     dispatch (`StartPortalCopy`, `MarkPortalCopyCompleted`), `ClosePortal`,
//     `OnProtocolError`, and `Sync`.
//   - Portal stream materialization & savepoint coordination
//     (`CloseOrAbortPortalStream`, `MaterializePortalStream`,
//     `MaterializeSuspendedInTxnPortals`, `MaterializeSuspendedIdlePortals`,
//     `CloseAllStreamingPortals`, `PreparePortalsForRollbackToSavepoint`,
//     `PrunePortalsAfterSavepoint`, `ClampPortalSavepointDepths`).
// =============================================================================

#include "server/session_extended_state.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "common/base/scope_exit.hpp"
#include "common/obs/logging.hpp"
#include "execution/exec_context.hpp"
#include "execution/tuple_utils.hpp"
#include "optimizer/planner.hpp"
#include "parser/ast.hpp"
#include "parser/parser.hpp"
#include "plan/kv_plan.hpp"
#include "server/database.hpp"
#include "server/kv_direct_planner.hpp"
#include "server/plan_cache_manager.hpp"
#include "server/session.hpp"
#include "server/session_internal.hpp"
#include "txn/lock_manager.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

LogicalType ResolvePgParamOid(const CatalogView& catalog, uint32_t oid) {
  LogicalType t = LogicalType::FromPgOid(oid);
  if (t.id == TypeId::INVALID && catalog && oid >= Catalog::kFirstUserTypeId) {
    auto res = catalog.GetCompositeTypeByOid(oid);
    if (res.ok() && res.value() != nullptr) {
      return res.value()->ToLogicalType();
    }
  }
  return t;
}

Status EnsureParamHintsResolved(const std::vector<LogicalType>& param_hints) {
  for (size_t i = 0; i < param_hints.size(); ++i) {
    if (param_hints[i].id == TypeId::SQL_NULL) {
      return Status::Errorf(SqlState::INDETERMINATE_DATATYPE,
                            "could not determine data type of parameter ${}",
                            i + 1);
    }
  }
  return Status::Ok();
}

// Protocol-agnostic `ResultBatchSink` that materializes boxed `Value` rows for
// embedded C++ `Session::ExecutePortal` callers without yielding mid-batch.
class RowMaterializingSink final : public ResultBatchSink {
 public:
  explicit RowMaterializingSink(PortalExecuteResult* out) noexcept
      : out_(out) {}

  void ConsumeChunkSlice(const DataChunk& chunk, size_t start_row,
                         size_t row_count,
                         const TimeZoneSpec* /*tz*/) override {
    out_->rows.reserve(out_->rows.size() + row_count);
    for (size_t i = 0; i < row_count; ++i) {
      out_->rows.push_back(ExtractChunkRow(chunk, start_row + i, {}));
    }
  }

  void ConsumeSingleRow(std::span<const Value> row,
                        const TimeZoneSpec* /*tz*/) override {
    out_->rows.emplace_back(row.begin(), row.end());
  }

  void OnCommandComplete(std::string_view command_tag) override {
    out_->command_tag.assign(command_tag.data(), command_tag.size());
  }

 private:
  PortalExecuteResult* out_ = nullptr;
};

}  // namespace

// -----------------------------------------------------------------------------
// Portal & Registry Lifecycle
// -----------------------------------------------------------------------------

ExtendedQueryRegistry::Portal::Portal() = default;
ExtendedQueryRegistry::Portal::~Portal() = default;
ExtendedQueryRegistry::Portal::Portal(Portal&&) noexcept = default;
ExtendedQueryRegistry::Portal& ExtendedQueryRegistry::Portal::operator=(
    Portal&&) noexcept = default;

ExtendedQueryRegistry::ExtendedQueryRegistry(Session* session) noexcept
    : session_(session) {}

ExtendedQueryRegistry::~ExtendedQueryRegistry() = default;

// -----------------------------------------------------------------------------
// Plan-Cache LRU Management & Wire Protocol Helpers
// -----------------------------------------------------------------------------

void ExtendedQueryRegistry::OnProtocolError() noexcept {
  if (session_->txn_state() == Session::TxnState::IN_TXN) {
    session_->txn_ctrl_.set_txn_state(Session::TxnState::FAILED_TXN);
    session_->OnNonQueryProtocolStepEnd();
  }
}

void ExtendedQueryRegistry::Sync() noexcept {
  // Auto-commit transactions already complete per statement in `ExecutePortal`,
  // while explicit transactions, prepared statements, and suspended portals
  // persist across `Sync` per PG v3 semantics.
  session_->RefreshIdleInTxnTimer();
}

void ExtendedQueryRegistry::RemovePreparedFromPlanCacheLru(
    PreparedStatement* entry) noexcept {
  if (entry == nullptr || !entry->in_plan_cache_lru) {
    return;
  }
  plan_cache_bytes_ -= std::min(plan_cache_bytes_, entry->cached_plan_bytes);
  plan_cache_lru_.erase(entry->plan_cache_lru_it);
  entry->in_plan_cache_lru = false;
  entry->cached_plan_bytes = 0;
}

void ExtendedQueryRegistry::ErasePreparedStatement(
    const std::string& stmt_name) noexcept {
  if (auto it = prepared_statements_.find(stmt_name);
      it != prepared_statements_.end()) {
    RemovePreparedFromPlanCacheLru(&it->second);
    prepared_statements_.erase(it);
  }
}

void ExtendedQueryRegistry::EvictPlanCacheLruIfNeeded(
    std::string_view protect_stmt_name) noexcept {
  const uint32_t max_plans =
      (session_->db_ != nullptr)
          ? session_->db_->config().max_cached_plans_per_session
          : 256u;
  const uint64_t max_bytes =
      (session_->db_ != nullptr)
          ? session_->db_->config().max_plan_cache_bytes_per_session
          : (8ULL * 1024ULL * 1024ULL);

  while (!plan_cache_lru_.empty()) {
    const bool over_count =
        (max_plans > 0 && plan_cache_lru_.size() > max_plans);
    const bool over_bytes = (max_bytes > 0 && plan_cache_bytes_ > max_bytes);
    if (!over_count && !over_bytes) {
      break;
    }

    const std::string victim_name = plan_cache_lru_.back();
    if (victim_name == protect_stmt_name && plan_cache_lru_.size() == 1) {
      break;
    }

    if (auto it = prepared_statements_.find(victim_name);
        it != prepared_statements_.end()) {
      RemovePreparedFromPlanCacheLru(&it->second);
      if (it->second.plan_cache != nullptr) {
        it->second.plan_cache->EvictCachedPlans();
      }
    } else {
      plan_cache_lru_.pop_back();
    }

    RSQL_LOG(OPTIMIZER, DEBUG, "session_plan_cache_lru_evicted",
             KV("stmt", victim_name),
             KV("cached_plans", plan_cache_lru_.size()),
             KV("cached_bytes", plan_cache_bytes_),
             KV("over_count", over_count), KV("over_bytes", over_bytes));
  }
}

void ExtendedQueryRegistry::SyncPreparedPlanCacheLru(
    const std::string& stmt_name, bool move_to_front) {
  auto it = prepared_statements_.find(stmt_name);
  if (it == prepared_statements_.end()) {
    return;
  }

  PreparedStatement& entry = it->second;
  if (entry.plan_cache == nullptr || !entry.plan_cache->HasCachedPayloads()) {
    RemovePreparedFromPlanCacheLru(&entry);
    return;
  }

  const uint64_t new_bytes = entry.plan_cache->EstimatedBytes();
  if (entry.in_plan_cache_lru) {
    plan_cache_bytes_ -= std::min(plan_cache_bytes_, entry.cached_plan_bytes);
    entry.cached_plan_bytes = new_bytes;
    plan_cache_bytes_ += new_bytes;
    if (move_to_front) {
      plan_cache_lru_.splice(plan_cache_lru_.begin(), plan_cache_lru_,
                             entry.plan_cache_lru_it);
    }
  } else {
    plan_cache_lru_.push_front(stmt_name);
    entry.plan_cache_lru_it = plan_cache_lru_.begin();
    entry.in_plan_cache_lru = true;
    entry.cached_plan_bytes = new_bytes;
    plan_cache_bytes_ += new_bytes;
  }

  EvictPlanCacheLruIfNeeded(stmt_name);
}

// -----------------------------------------------------------------------------
// Parse / Bind / Describe
// -----------------------------------------------------------------------------

Status ExtendedQueryRegistry::Parse(const std::string& stmt_name,
                                    std::string_view sql,
                                    const std::vector<uint32_t>& param_oids) {
  Session* const s = session_;
  s->active_query_id_ = NextQueryId();
  ScopedLogContext log_ctx_guard(s->MakeLogContext(s->active_query_id_));

  const auto started_at = std::chrono::steady_clock::now();
  const uint64_t txn_id = s->active_txn_id();

  auto fail = [&](Status st) {
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - started_at)
                          .count();
    s->LogQueryError("extended_parse", sql, txn_id, st, ms);
    return st;
  };

  if (s->db_ == nullptr || s->db_->catalog() == nullptr ||
      s->db_->txn_manager() == nullptr) {
    return fail(
        Status::Error(SqlState::INTERNAL_ERROR,
                      "Session::Parse called on uninitialized Database"));
  }

  if (Status alive_st = s->CheckSessionAliveAndIdleTimeout(); !alive_st.ok()) {
    return fail(std::move(alive_st));
  }

  // Arm statement timeout & `pg_stat_activity` state around `Parse` so
  // transient `SHARE` MDL acquisition wakes promptly on timeout/cancel/terminate.
  Session::ScopedStatementActivity stmt_guard(s, sql);

  auto parsed_res = Parser::Parse(sql);
  if (!parsed_res.ok()) {
    Status err = s->HandleParseError(parsed_res.status());
    // Do not clobber a previously active unnamed statement when `25P02`
    // rejects a command in an already-aborted transaction block.
    if (stmt_name.empty() &&
        err.sql_state() != SqlState::IN_FAILED_SQL_TRANSACTION) {
      ErasePreparedStatement("");
    }
    return fail(std::move(err));
  }

  auto& stmts = parsed_res.value();
  if (stmts.size() > 1) {
    if (stmt_name.empty() && s->txn_state() != Session::TxnState::FAILED_TXN) {
      ErasePreparedStatement("");
    }
    return fail(s->FailInTxn(Status::Error(
        SqlState::SYNTAX_ERROR,
        "cannot insert multiple commands into a prepared statement")));
  }

  if (s->txn_state() == Session::TxnState::FAILED_TXN && !stmts.empty() &&
      stmts[0] != nullptr && !Session::IsTxnEndStatement(*stmts[0]) &&
      !Session::IsRollbackToSavepointStatement(*stmts[0])) {
    return fail(Status::Error(
        SqlState::IN_FAILED_SQL_TRANSACTION,
        "current transaction is aborted, commands ignored until end of "
        "transaction block"));
  }

  // Unnamed prepared statement is replaced even if subsequent binding fails,
  // deferred until after the `FAILED_TXN` guard so `25P02` cannot clobber it.
  if (stmt_name.empty()) {
    ErasePreparedStatement("");
  }

  // Named statements cannot be silently overwritten without Close ('C').
  if (!stmt_name.empty() && prepared_statements_.contains(stmt_name)) {
    return fail(s->FailInTxn(
        Status::Errorf(SqlState::DUPLICATE_PREPARED_STATEMENT,
                       "prepared statement \"{}\" already exists", stmt_name)));
  }

  Transaction* const cur_txn = s->active_txn();
  const bool parse_use_latest =
      cur_txn != nullptr &&
      cur_txn->isolation_level() == IsolationLevel::READ_COMMITTED;
  const CatalogView parse_cat_view =
      parse_use_latest ? s->MakeCatalogView(cur_txn).WithLatestCommitted()
                       : s->MakeCatalogView(cur_txn);

  std::vector<LogicalType> param_hints;
  param_hints.reserve(param_oids.size());
  for (size_t i = 0; i < param_oids.size(); ++i) {
    const LogicalType t = ResolvePgParamOid(parse_cat_view, param_oids[i]);
    if (t.id == TypeId::INVALID) {
      return fail(s->FailInTxn(Status::Errorf(
          SqlState::FEATURE_NOT_SUPPORTED,
          "unsupported PostgreSQL parameter type OID {} for parameter ${}",
          param_oids[i], i + 1)));
    }
    param_hints.push_back(t);
  }

  auto meta = std::make_shared<PreparedStatementMeta>();
  meta->sql = std::string(sql);

  PreparedStatement entry;
  entry.param_oids = param_oids;

  if (stmts.empty()) {
    if (Status hint_st = EnsureParamHintsResolved(param_hints); !hint_st.ok()) {
      return fail(s->FailInTxn(std::move(hint_st)));
    }
    meta->param_types = std::move(param_hints);
    entry.meta = std::move(meta);
    entry.is_empty = true;
    prepared_statements_.insert_or_assign(stmt_name, std::move(entry));
    return Status::Ok();
  }

  if (stmts[0] == nullptr) {
    return fail(s->FailInTxn(
        Status::Error(SqlState::INTERNAL_ERROR,
                      "Session::Parse encountered null parsed statement")));
  }

  // Zero-catalog permanent `KvDirectPlan` cache for top-level single-call
  // `SELECT rocksql_kv_<op>(...)` statements compiled directly from the real
  // `libpg_query` AST (zero DDL invalidation, zero Binder/MDL overhead).
  if (auto kv_plan = TryCompileKvDirectPlan(*stmts[0], param_hints);
      kv_plan != nullptr) {
    entry.parsed_ast =
        std::shared_ptr<const ast::Statement>(std::move(stmts[0]));
    meta->param_types = kv_plan->param_types;
    entry.param_oids.resize(kv_plan->param_types.size(), 0u);
    for (size_t i = 0; i < kv_plan->param_types.size(); ++i) {
      if (entry.param_oids[i] == 0u) {
        entry.param_oids[i] = kv_plan->param_types[i].PgOid();
      }
    }
    meta->columns = {kv_plan->output_column};
    entry.meta = std::move(meta);
    entry.returns_rows = true;
    entry.kv_plan = std::move(kv_plan);
    prepared_statements_.insert_or_assign(stmt_name, std::move(entry));
    return Status::Ok();
  }

  // Snapshot the parsed immutable AST and allocate a fresh `PlanCacheState`
  // immediately BEFORE any early-return branch (`SET_GUC`, `SHOW_GUC`,
  // `ALTER_TABLE`, `CREATE_TABLE_AS`) so every non-empty `PreparedStatement`
  // carries a non-null `parsed_ast` and `ExecutePortal` never re-parses SQL.
  entry.parsed_ast = std::shared_ptr<const ast::Statement>(std::move(stmts[0]));
  entry.plan_cache = std::make_shared<PlanCacheState>();

  if (entry.parsed_ast->kind == ast::StmtKind::SET_GUC ||
      entry.parsed_ast->kind == ast::StmtKind::SHOW_GUC ||
      entry.parsed_ast->kind == ast::StmtKind::LISTEN ||
      entry.parsed_ast->kind == ast::StmtKind::UNLISTEN ||
      entry.parsed_ast->kind == ast::StmtKind::NOTIFY ||
      entry.parsed_ast->kind == ast::StmtKind::COPY ||
      entry.parsed_ast->kind == ast::StmtKind::ALTER_TABLE ||
      entry.parsed_ast->kind == ast::StmtKind::CREATE_TABLE_AS) {
    if (Status hint_st = EnsureParamHintsResolved(param_hints); !hint_st.ok()) {
      return fail(s->FailInTxn(std::move(hint_st)));
    }

    meta->param_types = std::move(param_hints);
    if (entry.parsed_ast->kind == ast::StmtKind::SHOW_GUC) {
      const auto& show_stmt =
          static_cast<const ast::ShowGucStmt&>(*entry.parsed_ast);
      meta->columns = {ColumnSchema{show_stmt.name, LogicalType{TypeId::TEXT}}};
      entry.returns_rows = true;
    }
    entry.meta = std::move(meta);
    prepared_statements_.insert_or_assign(stmt_name, std::move(entry));
    return Status::Ok();
  }

  TxnManager* const txn_mgr = s->db_->txn_manager();

  // `Parse` only validates/binds metadata and `ExecutePortal` re-binds under
  // full statement MDL on first execution. Therefore `Parse` NEVER acquires
  // `EXCLUSIVE` DDL locks at prepare time (`force_share = true`), and acquires
  // `SHARE` MDL strictly transiently for the duration of `Parse`:
  //   - `IDLE`: under a temporary `owner_id` released on scope exit.
  //   - `IN_TXN`: under `active_txn->txn_id()` wrapped in `CaptureUndoMark` /
  //     `RollbackToUndoMark` so pre-existing locks held by `active_txn` stay
  //     intact while `Parse`-only locks release immediately upon `Parse` return
  //     (guaranteeing `DEFERRABLE` holds zero MDL before `EnsureSafeSnapshot`).
  ScopedLockOwnerGuard idle_parse_guard(
      txn_mgr->lock_manager(),
      cur_txn != nullptr ? 0 : txn_mgr->AllocateLockOwnerId());
  const uint64_t mdl_owner_id =
      cur_txn != nullptr ? cur_txn->txn_id() : idle_parse_guard.owner_id();
  std::optional<size_t> in_txn_parse_undo_mark;
  if (cur_txn != nullptr && txn_mgr->lock_manager() != nullptr) {
    in_txn_parse_undo_mark =
        txn_mgr->lock_manager()->CaptureUndoMark(mdl_owner_id);
  }
  ScopeExit release_in_txn_parse_mdl{[&]() {
    if (in_txn_parse_undo_mark.has_value() && s->active_txn() != nullptr &&
        txn_mgr->lock_manager() != nullptr) {
      txn_mgr->lock_manager()->RollbackToUndoMark(mdl_owner_id,
                                                  *in_txn_parse_undo_mark);
    }
  }};

  if (Status mdl_st = s->AcquireStatementMdl(
          mdl_owner_id, *entry.parsed_ast,
          s->BuildMdlExecContext(cur_txn, parse_use_latest),
          /*force_share=*/true);
      !mdl_st.ok()) {
    if (mdl_st.sql_state() == SqlState::ADMIN_SHUTDOWN) {
      s->AbortForTermination();
    }
    return fail(s->FailInTxn(std::move(mdl_st)));
  }

  std::vector<LogicalType> resolved_params;
  auto bound_res = Binder::BindWithParams(*entry.parsed_ast, parse_cat_view,
                                          param_hints, &resolved_params);
  if (!bound_res.ok()) {
    return fail(s->FailInTxn(bound_res.status()));
  }

  const BoundStatement& bound = *bound_res.value();
  meta->param_types = std::move(resolved_params);
  entry.is_txn_end = Session::IsTxnEndStatement(*entry.parsed_ast);
  entry.is_rollback_to_savepoint =
      Session::IsRollbackToSavepointStatement(*entry.parsed_ast);

  const bool dml_has_returning =
      (bound.kind == BoundStmtKind::INSERT &&
       !static_cast<const BoundInsert&>(bound).returning_list.empty()) ||
      (bound.kind == BoundStmtKind::UPDATE &&
       !static_cast<const BoundUpdate&>(bound).returning_list.empty()) ||
      (bound.kind == BoundStmtKind::DELETE &&
       !static_cast<const BoundDelete&>(bound).returning_list.empty());

  if (bound.kind == BoundStmtKind::SELECT || dml_has_returning) {
    auto logical_res = Planner::CreateLogicalPlan(bound);
    if (!logical_res.ok()) {
      return fail(s->FailInTxn(logical_res.status()));
    }
    meta->columns = logical_res.value()->schema;
    entry.returns_rows = true;
  } else if (bound.kind == BoundStmtKind::EXPLAIN) {
    meta->columns = {ColumnSchema{"QUERY PLAN", LogicalType{TypeId::TEXT}}};
    entry.returns_rows = true;
  }
  entry.meta = std::move(meta);

  // Retain the validated `BoundStatement` inside `PlanCacheState` for single-use
  // reuse on run #1 / one-shot unnamed statements, skipping redundant
  // `Binder::BindWithParams` when per-table dependencies / `search_path` /
  // `timezone` / `param_types` remain unchanged and no overlay is active.
  const bool bind_cacheable =
      (bound.kind == BoundStmtKind::SELECT ||
       bound.kind == BoundStmtKind::INSERT ||
       bound.kind == BoundStmtKind::UPDATE ||
       bound.kind == BoundStmtKind::DELETE) &&
      (cur_txn == nullptr ||
       (!cur_txn->HasMetaWrites() && !parse_cat_view.IsHistoricalSnapshot()));
  if (bind_cacheable && entry.plan_cache != nullptr) {
    PlanDependencySet bind_deps = PlanCacheManager::BuildPlanDependencySet(
        *entry.parsed_ast, bound_res.value().get(), parse_cat_view);
    entry.plan_cache->cached_parse_bind = PlanCacheState::CachedParseBind{
        std::move(bound_res).value(), std::move(bind_deps),
        s->config_.effective().search_path, s->config_.effective().timezone,
        entry.meta->param_types};
  }

  ErasePreparedStatement(stmt_name);
  prepared_statements_.insert_or_assign(stmt_name, std::move(entry));
  SyncPreparedPlanCacheLru(stmt_name, /*move_to_front=*/true);
  return Status::Ok();
}

Status ExtendedQueryRegistry::BindWithDecoder(
    const std::string& portal_name, const std::string& stmt_name,
    const BindParamDecoder& decode_fn) {
  Session* const s = session_;
  s->active_query_id_ = NextQueryId();
  ScopedLogContext log_ctx_guard(s->MakeLogContext(s->active_query_id_));

  const uint64_t txn_id = s->active_txn_id();

  auto fail = [&](std::string_view sql_ctx, Status st) {
    s->LogQueryError("extended_bind", sql_ctx, txn_id, st, 0.0);
    return st;
  };

  if (s->db_ == nullptr) {
    return fail(
        stmt_name,
        Status::Error(
            SqlState::INTERNAL_ERROR,
            "Session::BindWithDecoder called on uninitialized Database"));
  }

  if (Status alive_st = s->CheckSessionAliveAndIdleTimeout(); !alive_st.ok()) {
    return fail(stmt_name, std::move(alive_st));
  }

  ScopeExit refresh_guard{[s]() { s->OnNonQueryProtocolStepEnd(); }};

  const auto stmt_it = prepared_statements_.find(stmt_name);
  if (stmt_it == prepared_statements_.end()) {
    if (portal_name.empty() &&
        s->txn_state() != Session::TxnState::FAILED_TXN) {
      if (auto old_it = portals_.find(""); old_it != portals_.end()) {
        (void)CloseOrAbortPortalStream(&old_it->second);
        // Use key-based erase: `CloseOrAbortPortalStream` may trigger
        // `AbortForTermination()` on `57P01`, which clears `portals_` and
        // invalidates `old_it`.
        portals_.erase("");
      }
    }
    return fail(stmt_name,
                s->FailInTxn(Status::Errorf(
                    SqlState::INVALID_SQL_STATEMENT_NAME,
                    "prepared statement \"{}\" does not exist", stmt_name)));
  }
  const PreparedStatement& stmt = stmt_it->second;
  const PreparedStatementMeta& stmt_meta = *stmt.meta;

  if (s->txn_state() == Session::TxnState::FAILED_TXN && !stmt.is_empty &&
      !stmt.is_txn_end && !stmt.is_rollback_to_savepoint) {
    return fail(
        stmt_meta.sql,
        Status::Error(SqlState::IN_FAILED_SQL_TRANSACTION,
                      "current transaction is aborted, commands ignored until "
                      "end of transaction block"));
  }

  // Cleanly close or abort any existing portal being overwritten (unnamed `""`
  // or a re-bound named portal) strictly BEFORE erasing it so no live
  // `TxnIterator` or auto-commit `owned_txn` is abandoned silently.
  if (auto old_it = portals_.find(portal_name); old_it != portals_.end()) {
    Status close_st = CloseOrAbortPortalStream(&old_it->second);
    // Key-based erase avoids iterator invalidation if `ADMIN_SHUTDOWN` cleared
    // `portals_` inside `CloseOrAbortPortalStream`.
    portals_.erase(portal_name);
    if (!close_st.ok()) {
      return fail(stmt_meta.sql, s->FailInTxn(std::move(close_st)));
    }
  }

  if (!decode_fn) {
    return fail(stmt_meta.sql,
                s->FailInTxn(Status::Error(
                    SqlState::INTERNAL_ERROR,
                    "Session::BindWithDecoder called with empty decoder")));
  }

  auto decoded_res = decode_fn(stmt_meta.param_types, stmt_meta.columns.size(),
                               s->config_.effective().timezone_spec.get());
  if (!decoded_res.ok()) {
    return fail(stmt_meta.sql, s->FailInTxn(decoded_res.status()));
  }

  std::vector<Value> bound_params = std::move(decoded_res).value();
  if (bound_params.size() != stmt_meta.param_types.size()) {
    return fail(
        stmt_meta.sql,
        s->FailInTxn(Status::Errorf(
            SqlState::PROTOCOL_VIOLATION,
            "bind supplies {} parameters, but prepared statement \"{}\" "
            "requires {}",
            bound_params.size(), stmt_name, stmt_meta.param_types.size())));
  }

  // Share immutable `PreparedStatementMeta`, parsed AST, and `PlanCacheState`
  // onto the portal so closing or overwriting `stmt_name` after Bind never
  // aliases or invalidates an already-bound portal, with zero deep copies of
  // `sql`, `param_types`, or `columns`.
  Portal portal;
  portal.stmt_name = stmt_name;
  portal.meta = stmt.meta;
  portal.parsed_ast = stmt.parsed_ast;
  portal.plan_cache = stmt.plan_cache;
  portal.kv_plan = stmt.kv_plan;
  portal.bound_params = std::move(bound_params);
  portal.is_empty = stmt.is_empty;
  portal.returns_rows = stmt.returns_rows;
  portal.is_txn_end = stmt.is_txn_end;
  portal.is_rollback_to_savepoint = stmt.is_rollback_to_savepoint;
  portal.created_at_savepoint_depth =
      s->active_txn() != nullptr ? s->active_txn()->savepoint_depth() : 0;

  portals_.insert_or_assign(portal_name, std::move(portal));
  return Status::Ok();
}

Status ExtendedQueryRegistry::BindValues(const std::string& portal_name,
                                         const std::string& stmt_name,
                                         std::vector<Value> bound_params) {
  return BindWithDecoder(
      portal_name, stmt_name,
      [&bound_params, &stmt_name](
          std::span<const LogicalType> param_types,
          size_t /*result_column_count*/,
          const TimeZoneSpec* /*tz*/) -> Result<std::vector<Value>> {
        if (bound_params.size() != param_types.size()) {
          return Status::Errorf(
              SqlState::PROTOCOL_VIOLATION,
              "bind supplies {} parameters, but prepared statement \"{}\" "
              "requires {}",
              bound_params.size(), stmt_name, param_types.size());
        }

        for (size_t i = 0; i < bound_params.size(); ++i) {
          if (bound_params[i].IsNull()) {
            bound_params[i] = Value::Null(param_types[i]);
            continue;
          }
          if (param_types[i].id != TypeId::SQL_NULL &&
              bound_params[i].Type() != param_types[i]) {
            return Status::Errorf(
                SqlState::DATATYPE_MISMATCH,
                "parameter ${} type mismatch: expected {}, got {}", i + 1,
                param_types[i].Name(), bound_params[i].Type().Name());
          }
        }
        return std::move(bound_params);
      });
}

Status ExtendedQueryRegistry::BindText(
    const std::string& portal_name, const std::string& stmt_name,
    const std::vector<std::optional<std::string>>& text_params) {
  return BindWithDecoder(
      portal_name, stmt_name,
      [&text_params, &stmt_name](
          std::span<const LogicalType> param_types,
          size_t /*result_column_count*/,
          const TimeZoneSpec* tz) -> Result<std::vector<Value>> {
        if (text_params.size() != param_types.size()) {
          return Status::Errorf(
              SqlState::PROTOCOL_VIOLATION,
              "bind supplies {} parameters, but prepared statement \"{}\" "
              "requires {}",
              text_params.size(), stmt_name, param_types.size());
        }

        std::vector<Value> out;
        out.reserve(text_params.size());
        for (size_t i = 0; i < text_params.size(); ++i) {
          if (!text_params[i].has_value()) {
            out.push_back(Value::Null(param_types[i]));
            continue;
          }
          auto parsed =
              Value::ParseFromText(param_types[i], *text_params[i], tz);
          if (!parsed.ok()) {
            return parsed.status();
          }
          out.push_back(std::move(parsed).value());
        }
        return out;
      });
}

Result<StatementDescription> ExtendedQueryRegistry::DescribeStatement(
    const std::string& stmt_name) {
  Session* const s = session_;
  s->active_query_id_ = NextQueryId();
  ScopedLogContext log_ctx_guard(s->MakeLogContext(s->active_query_id_));

  if (Status alive_st = s->CheckSessionAliveAndIdleTimeout(); !alive_st.ok()) {
    s->LogQueryError("extended_describe", stmt_name, s->active_txn_id(),
                     alive_st, 0.0);
    return alive_st;
  }

  ScopeExit refresh_guard{[s]() { s->OnNonQueryProtocolStepEnd(); }};

  const auto it = prepared_statements_.find(stmt_name);
  if (it == prepared_statements_.end()) {
    Status err = s->FailInTxn(
        Status::Errorf(SqlState::INVALID_SQL_STATEMENT_NAME,
                       "prepared statement \"{}\" does not exist", stmt_name));
    s->LogQueryError("extended_describe", stmt_name, s->active_txn_id(), err,
                     0.0);
    return err;
  }

  StatementDescription desc;
  desc.param_types = it->second.meta->param_types;
  desc.columns = it->second.meta->columns;
  desc.returns_rows = it->second.returns_rows;
  return desc;
}

Result<StatementDescription> ExtendedQueryRegistry::DescribePortal(
    const std::string& portal_name) {
  Session* const s = session_;
  s->active_query_id_ = NextQueryId();
  ScopedLogContext log_ctx_guard(s->MakeLogContext(s->active_query_id_));

  if (Status alive_st = s->CheckSessionAliveAndIdleTimeout(); !alive_st.ok()) {
    s->LogQueryError("extended_describe", portal_name, s->active_txn_id(),
                     alive_st, 0.0);
    return alive_st;
  }

  ScopeExit refresh_guard{[s]() { s->OnNonQueryProtocolStepEnd(); }};

  const auto it = portals_.find(portal_name);
  if (it == portals_.end()) {
    Status err = s->FailInTxn(Status::Errorf(SqlState::INVALID_CURSOR_NAME,
                                             "cursor \"{}\" does not exist",
                                             portal_name));
    s->LogQueryError("extended_describe", portal_name, s->active_txn_id(), err,
                     0.0);
    return err;
  }

  StatementDescription desc;
  desc.columns = it->second.effective_columns();
  desc.returns_rows = it->second.returns_rows;
  return desc;
}

// -----------------------------------------------------------------------------
// Portal Execution (Embedded & Wire Streaming)
// -----------------------------------------------------------------------------

Result<PortalExecuteResult> ExtendedQueryRegistry::ExecutePortal(
    const std::string& portal_name, uint32_t max_rows) {
  PortalExecuteResult out;
  RowMaterializingSink sink(&out);
  uint64_t rows_fetched = 0;

  auto status_res =
      ExecutePortalWithSink(portal_name, max_rows, /*is_first_batch=*/true,
                            &rows_fetched, sink, &out.columns);
  if (!status_res.ok()) {
    return status_res.status();
  }

  const StreamBatchStatus& status = status_res.value();
  out.suspended = status.suspended;
  out.empty_query = status.empty_query;
  return out;
}

Result<StreamBatchStatus> ExtendedQueryRegistry::ExecutePortalBatch(
    const std::string& portal_name, uint32_t max_rows, bool is_first_batch,
    uint64_t* rows_fetched_this_execute, ResultBatchSink& sink) {
  return ExecutePortalWithSink(portal_name, max_rows, is_first_batch,
                               rows_fetched_this_execute, sink,
                               /*out_columns=*/nullptr);
}

Result<StreamBatchStatus> ExtendedQueryRegistry::ExecutePortalWithSink(
    const std::string& portal_name, uint32_t max_rows, bool is_first_batch,
    uint64_t* rows_fetched_this_execute, ResultBatchSink& sink,
    std::vector<ColumnSchema>* out_columns) {
  Session* const s = session_;
  if (is_first_batch || s->active_query_id_ == 0) {
    s->active_query_id_ = NextQueryId();
  }
  ScopedLogContext log_ctx_guard(s->MakeLogContext(
      s->active_query_id_, WorkloadTierName(PortalWorkloadTier(portal_name))));

  const uint64_t current_txn_id = s->active_txn_id();

  auto elapsed_ms = [this]() {
    if (active_portal_exec_started_at_ ==
        std::chrono::steady_clock::time_point{}) {
      return 0.0;
    }
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() -
               active_portal_exec_started_at_)
        .count();
  };

  auto disarm_activity = [this, s]() noexcept {
    if (active_portal_exec_armed_) {
      s->EndStreamingStatementActivity();
      active_portal_exec_armed_ = false;
    } else {
      s->OnNonQueryProtocolStepEnd();
    }
  };

  if (s->db_ == nullptr || s->db_->catalog() == nullptr ||
      s->db_->txn_manager() == nullptr) {
    Status err = Status::Error(
        SqlState::INTERNAL_ERROR,
        "Session::ExecutePortalBatch called on uninitialized Database");
    s->LogQueryError("extended", portal_name, current_txn_id, err, 0.0);
    return err;
  }

  if (is_first_batch) {
    if (rows_fetched_this_execute != nullptr) {
      *rows_fetched_this_execute = 0;
    }
    active_portal_exec_started_at_ =
        s->NeedsQueryCompleteTiming() ? std::chrono::steady_clock::now()
                                      : std::chrono::steady_clock::time_point{};

    if (Status alive_st = s->CheckSessionAliveAndIdleTimeout();
        !alive_st.ok()) {
      s->LogQueryError("extended", portal_name, current_txn_id, alive_st, 0.0);
      return alive_st;
    }
  }

  const auto it = portals_.find(portal_name);
  if (it == portals_.end()) {
    Status err = s->FailInTxn(Status::Errorf(SqlState::INVALID_CURSOR_NAME,
                                             "cursor \"{}\" does not exist",
                                             portal_name));
    disarm_activity();
    s->LogQueryError("extended", portal_name, current_txn_id, err, 0.0);
    return err;
  }
  Portal& portal = it->second;

  if (portal.is_empty) {
    portal.executed = true;
    disarm_activity();
    return StreamBatchStatus{.finished = true, .empty_query = true};
  }

  if (s->txn_state() == Session::TxnState::FAILED_TXN && !portal.is_txn_end &&
      !portal.is_rollback_to_savepoint) {
    Status err = Status::Error(
        SqlState::IN_FAILED_SQL_TRANSACTION,
        "current transaction is aborted, commands ignored until end of "
        "transaction block");
    disarm_activity();
    s->LogQueryError("extended", portal.meta->sql, current_txn_id, err, 0.0);
    return err;
  }

  // Pin immutable `PreparedStatementMeta` locally BEFORE any call that may
  // trigger `AbortForTermination()` (which clears `portals_` and frees
  // `portal`), avoiding per-execution heap copies of `sql` and `param_types`.
  const std::shared_ptr<const PreparedStatementMeta> portal_meta = portal.meta;
  const std::string& portal_sql = portal_meta->sql;

  // Reject re-execution of a portal whose prior streaming or materialization
  // attempt failed rather than returning a bogus empty `CommandComplete`.
  if (portal.failed_status.has_value()) {
    Status err = s->FailInTxn(*portal.failed_status);
    disarm_activity();
    s->LogQueryError("extended", portal_sql, current_txn_id, err, 0.0);
    return err;
  }

  // Arm `statement_timeout` and `pg_stat_activity` ONCE on the first batch of
  // this `Execute` message so multi-batch streaming honors the original command
  // deadline instead of resetting it per batch.
  if (is_first_batch) {
    s->BeginStreamingStatementActivity(portal_sql);
    active_portal_exec_armed_ = true;
  }

  bool opened_this_call = false;
  if (!portal.executed && portal.stream == nullptr) {
    opened_this_call = true;
    s->last_txn_id_ = s->active_txn_id();

    // Copy immutable handles locally BEFORE execution because `COMMIT` /
    // `ROLLBACK` clears `portals_` and `ROLLBACK TO SAVEPOINT` can erase this
    // portal if bound after the target savepoint — touching `portal` afterwards
    // would be UAF.
    const std::string& sql = portal_sql;
    const std::string stmt_name_snapshot = portal.stmt_name;
    const std::shared_ptr<const ast::Statement> parsed_ast = portal.parsed_ast;
    const std::shared_ptr<PlanCacheState> plan_cache = portal.plan_cache;
    const std::shared_ptr<const KvDirectPlan> kv_plan = portal.kv_plan;
    const std::vector<LogicalType>& param_types = portal_meta->param_types;
    const std::vector<ColumnSchema>& expected_cols = portal.effective_columns();
    const std::vector<Value> bound_params = portal.bound_params;
    const bool is_txn_end = portal.is_txn_end;
    const bool is_rollback_to_savepoint = portal.is_rollback_to_savepoint;

    // Zero-txn, zero-catalog, zero-pipeline Extended Protocol KV fast path.
    if (kv_plan != nullptr) {
      if (s->activity_ != nullptr) {
        if (Status cancel_st = s->activity_->CheckCancelled();
            !cancel_st.ok()) {
          Status err = s->FailInTxn(std::move(cancel_st));
          if (auto live = portals_.find(portal_name); live != portals_.end()) {
            live->second.failed_status = err;
          }
          disarm_activity();
          s->LogQueryError("extended", sql, s->last_txn_id_, err, elapsed_ms());
          return err;
        }
      }

      const bool is_read_only =
          (s->active_txn() != nullptr)
              ? (s->active_txn()->access_mode() == AccessMode::READ_ONLY)
              : (s->config_.default_txn_chars().access_mode ==
                 AccessMode::READ_ONLY);

      auto kv_res =
          ExecuteKvDirectPlan(*kv_plan, bound_params, s->db_->kv(),
                              is_read_only, s->config_.effective().kv_sync_wal);
      if (!kv_res.ok()) {
        Status err = s->FailInTxn(std::move(kv_res.status()));
        if (auto live = portals_.find(portal_name); live != portals_.end()) {
          live->second.failed_status = err;
        }
        disarm_activity();
        s->LogQueryError("extended", sql, s->last_txn_id_, err, elapsed_ms());
        return err;
      }

      std::vector<Value> row;
      row.push_back(std::move(kv_res).value());
      sink.ConsumeSingleRow(row, s->config_.effective().timezone_spec.get());
      sink.OnCommandComplete("SELECT 1");

      if (rows_fetched_this_execute != nullptr) {
        *rows_fetched_this_execute = 1u;
      }
      if (out_columns != nullptr) {
        *out_columns = {kv_plan->output_column};
      }
      if (auto live = portals_.find(portal_name); live != portals_.end()) {
        live->second.ResetMaterializedState();
        const auto& cur_cols = live->second.effective_columns();
        if (cur_cols.size() != 1u || cur_cols[0] != kv_plan->output_column) {
          live->second.columns_override =
              std::vector<ColumnSchema>{kv_plan->output_column};
        }
        live->second.materialized_command_tag = "SELECT 1";
        live->second.executed = true;
        live->second.failed_status.reset();
      }
      if (s->NeedsQueryCompleteTiming()) {
        const double ms = elapsed_ms();
        if (s->ShouldLogQueryComplete(ms)) {
          s->LogQueryComplete("extended", sql, s->last_txn_id_, "SELECT 1", 1u,
                              ms);
        }
      }
      disarm_activity();
      return StreamBatchStatus{.finished = true, .suspended = false};
    }

    // Keep per-session plan-cache LRU accounting synchronized after execution
    // (checking `PlanCacheState` pointer identity so a closed-and-reprepared
    // statement sharing `stmt_name_snapshot` is never confused with an older
    // portal).
    ScopeExit sync_lru_guard{[this, &stmt_name_snapshot, &plan_cache]() {
      if (plan_cache == nullptr) {
        return;
      }
      auto stmt_it = prepared_statements_.find(stmt_name_snapshot);
      if (stmt_it != prepared_statements_.end() &&
          stmt_it->second.plan_cache == plan_cache) {
        SyncPreparedPlanCacheLru(stmt_name_snapshot, /*move_to_front=*/true);
      }
    }};

    if (parsed_ast == nullptr) {
      Status err = s->FailInTxn(Status::Error(
          SqlState::INTERNAL_ERROR,
          "Session::ExecutePortalBatch encountered null prepared AST"));
      disarm_activity();
      s->LogQueryError("extended", sql, s->last_txn_id_, err, elapsed_ms());
      return err;
    }

    if (!is_txn_end && !is_rollback_to_savepoint) {
      Status mat_st = MaterializeSuspendedPortals(
          /*want_idle_autocommit=*/s->txn_state() != Session::TxnState::IN_TXN,
          &portal_name);
      if (!mat_st.ok()) {
        disarm_activity();
        s->LogQueryError("extended", sql, s->last_txn_id_, mat_st,
                         elapsed_ms());
        return mat_st;
      }
    }

    bool is_streamable = false;
    QueryResult non_streaming;
    uint64_t point_rows = 0;
    std::vector<ColumnSchema> point_cols;
    std::string point_tag;
    PointDirectSink point_direct{
        .sink = &sink,
        .rows_fetched_out = &point_rows,
        .expected_columns = &expected_cols,
        .columns_out = &point_cols,
        .command_tag_out = &point_tag,
        .columns_matched = false,
        .executed = false,
    };
    auto open_res = s->OpenStreamingQuery(
        *parsed_ast, sql, &param_types, &bound_params, plan_cache.get(),
        &is_streamable, &non_streaming, &point_direct);
    if (!open_res.ok()) {
      disarm_activity();
      s->LogQueryError("extended", sql, s->last_txn_id_, open_res.status(),
                       elapsed_ms());
      return open_res.status();
    }

    // Zero-pipeline `PointPlan` fast path already committed its transaction
    // scope and emitted directly into `sink` (0 or 1 rows + `CommandComplete`),
    // finishing in 1 step for any `max_rows >= 0` with zero
    // `StreamingQueryState` or `DataChunk` allocation.
    if (point_direct.executed) {
      if (rows_fetched_this_execute != nullptr) {
        *rows_fetched_this_execute = point_rows;
      }
      if (out_columns != nullptr) {
        *out_columns =
            point_direct.columns_matched ? expected_cols : point_cols;
      }
      if (auto live = portals_.find(portal_name); live != portals_.end()) {
        live->second.ResetMaterializedState();
        if (!point_direct.columns_matched) {
          live->second.MaybeOverrideColumns(std::move(point_cols));
        }
        live->second.materialized_command_tag = point_tag;
        live->second.executed = true;
        live->second.failed_status.reset();
      }
      if (s->NeedsQueryCompleteTiming()) {
        const double ms = elapsed_ms();
        if (s->ShouldLogQueryComplete(ms)) {
          s->LogQueryComplete("extended", sql, s->last_txn_id_, point_tag,
                              point_rows, ms);
        }
      }
      disarm_activity();
      return StreamBatchStatus{.finished = true, .suspended = false};
    }

    if (!is_streamable) {
      if (s->NeedsQueryCompleteTiming()) {
        const double ms = elapsed_ms();
        if (s->ShouldLogQueryComplete(ms)) {
          const uint64_t n = non_streaming.TotalRowCount();
          const uint64_t rows = (n > 0) ? n : non_streaming.rows_affected;
          s->LogQueryComplete("extended", sql, s->last_txn_id_,
                              non_streaming.command_tag, rows, ms);
        }
      }

      if (is_txn_end || is_rollback_to_savepoint) {
        std::string tag = std::move(non_streaming.command_tag);
        if (is_rollback_to_savepoint) {
          if (auto surviving = portals_.find(portal_name);
              surviving != portals_.end()) {
            surviving->second.ResetMaterializedState();
            surviving->second.executed = true;
            surviving->second.materialized_command_tag = tag;
          }
        }

        sink.OnCommandComplete(tag);
        disarm_activity();
        return StreamBatchStatus{.finished = true};
      }

      // Non-streaming portal payloads (`SHOW`, `EXPLAIN`, etc.) already arrive
      // as owned columnar `DataChunk`s tracked by `materialized_pool`.
      portal.ResetMaterializedState();
      std::vector<DataChunk> mat_chunks = std::move(non_streaming.chunks);
      uint64_t mat_bytes = 0;
      for (const DataChunk& c : mat_chunks) {
        mat_bytes += EstimateChunkMemoryBytes(c);
      }
      if (mat_bytes > 0 && s->db_ != nullptr &&
          s->db_->memory_pool() != nullptr) {
        auto mat_qp = std::make_shared<QueryMemoryPool>(
            s->db_->memory_pool(), MemoryClass::OLTP_SHIELDED);
        auto mat_pool = std::make_unique<OperatorMemoryPool>(
            mat_qp, /*work_mem_bytes=*/0, /*is_spillable=*/false);
        if (!mat_pool->TryReserveNonSpillable(mat_bytes)) {
          Status err = s->FailInTxn(Status::Error(
              SqlState::OUT_OF_MEMORY,
              "materialized portal buffer exceeded max_query_memory_bytes"));
          portal.failed_status = err;
          disarm_activity();
          s->LogQueryError("extended", sql, s->last_txn_id_, err, elapsed_ms());
          return err;
        }
        portal.materialized_query_pool = std::move(mat_qp);
        portal.materialized_pool = std::move(mat_pool);
      }
      portal.materialized_columns = std::move(non_streaming.columns);
      portal.materialized_chunks = std::move(mat_chunks);
      portal.materialized_command_tag = std::move(non_streaming.command_tag);
      portal.executed = true;
    } else {
      portal.stream = std::move(open_res).value();
      portal.MaybeOverrideColumns(portal.stream->columns);
      portal.executed = true;
    }
  }

  uint64_t fetched_so_far =
      (rows_fetched_this_execute != nullptr) ? *rows_fetched_this_execute : 0;

  // ---------------------------------------------------------------------------
  // Live Streaming Portal Path (`portal.stream != nullptr`)
  // ---------------------------------------------------------------------------
  if (portal.stream != nullptr) {
    if (is_first_batch && !opened_this_call) {
      Status mat_st = MaterializeSuspendedPortals(
          /*want_idle_autocommit=*/s->txn_state() != Session::TxnState::IN_TXN,
          &portal_name);
      if (!mat_st.ok()) {
        disarm_activity();
        s->LogQueryError("extended", portal_sql, s->last_txn_id_, mat_st,
                         elapsed_ms());
        return mat_st;
      }
    }

    StreamingQueryState* st = portal.stream.get();
    if (out_columns != nullptr) {
      *out_columns = st->columns;
    }

    auto fail_portal_stream = [&](Status err) -> Status {
      std::unique_ptr<StreamingQueryState> owned_st = std::move(portal.stream);
      s->AbortStreamingState(owned_st.get(),
                             /*fail_in_txn=*/!owned_st->is_idle_autocommit());
      owned_st.reset();
      portal.ResetMaterializedState();
      portal.failed_status = err;
      if (err.sql_state() == SqlState::ADMIN_SHUTDOWN) {
        // Call LAST: `AbortForTermination()` clears `portals_` and frees
        // `portal`. Log using local `portal_sql` only.
        s->AbortForTermination();
      }
      disarm_activity();
      s->LogQueryError("extended", portal_sql, s->last_txn_id_, err,
                       elapsed_ms());
      return err;
    };

    auto pull_res = s->stream_runner_.PullStreamingBatch(
        st, max_rows, /*is_portal=*/true, &fetched_so_far, sink);
    if (!pull_res.ok()) {
      return fail_portal_stream(pull_res.status());
    }

    if (rows_fetched_this_execute != nullptr) {
      *rows_fetched_this_execute = fetched_so_far;
    }

    if (pull_res.value() == Session::StreamPullOutcome::YIELD_BATCH) {
      // Mid-stream batch yield: return control to caller for backpressure
      // while keeping `statement_timeout` armed for the next batch.
      return StreamBatchStatus{.finished = false};
    }

    if (pull_res.value() == Session::StreamPullOutcome::PORTAL_SUSPENDED) {
      sink.OnPortalSuspended();
      if (s->NeedsQueryCompleteTiming()) {
        const double ms = elapsed_ms();
        if (s->ShouldLogQueryComplete(ms)) {
          s->LogQueryComplete("extended", portal_sql, s->last_txn_id_,
                              "PORTAL SUSPENDED", fetched_so_far, ms);
        }
      }
      disarm_activity();
      return StreamBatchStatus{.finished = true, .suspended = true};
    }

    std::vector<ColumnSchema> cols = st->columns;
    std::unique_ptr<StreamingQueryState> owned_st = std::move(portal.stream);
    auto fin_res = s->FinishStreamingState(owned_st.get());
    owned_st.reset();
    if (!fin_res.ok()) {
      Status err = fin_res.status();
      if (auto live = portals_.find(portal_name); live != portals_.end()) {
        live->second.ResetMaterializedState();
        live->second.failed_status = err;
      }
      disarm_activity();
      s->LogQueryError("extended", portal_sql, s->last_txn_id_, err,
                       elapsed_ms());
      return err;
    }

    const std::string tag = std::move(fin_res).value();
    portal.ResetMaterializedState();
    portal.materialized_columns = std::move(cols);
    portal.materialized_command_tag = tag;
    portal.executed = true;
    portal.failed_status.reset();

    sink.OnCommandComplete(tag);
    if (s->NeedsQueryCompleteTiming()) {
      const double ms = elapsed_ms();
      if (s->ShouldLogQueryComplete(ms)) {
        s->LogQueryComplete("extended", portal_sql, s->last_txn_id_, tag,
                            fetched_so_far, ms);
      }
    }
    disarm_activity();
    return StreamBatchStatus{.finished = true, .suspended = false};
  }

  // ---------------------------------------------------------------------------
  // Materialized / Exhausted Portal Path (`DataChunk`-Only)
  // ---------------------------------------------------------------------------
  if (out_columns != nullptr) {
    *out_columns = portal.materialized_columns.empty()
                       ? portal.effective_columns()
                       : portal.materialized_columns;
  }

  const auto& chunks = portal.materialized_chunks;
  const TimeZoneSpec* const tz = s->config_.effective().timezone_spec.get();

  while (portal.chunk_cursor < chunks.size() && !sink.ShouldYieldBatch() &&
         (max_rows == 0 || fetched_so_far < static_cast<uint64_t>(max_rows))) {
    const DataChunk& chunk = chunks[portal.chunk_cursor];
    if (portal.row_in_chunk_cursor >= chunk.size()) {
      ++portal.chunk_cursor;
      portal.row_in_chunk_cursor = 0;
      continue;
    }

    const size_t avail = chunk.size() - portal.row_in_chunk_cursor;
    size_t limit_rows = std::min(avail, sink.MaxRowsRemaining());
    if (max_rows > 0) {
      const size_t rem_for_exec =
          static_cast<size_t>(static_cast<uint64_t>(max_rows) - fetched_so_far);
      limit_rows = std::min(limit_rows, rem_for_exec);
    }
    if (limit_rows == 0) {
      break;
    }

    sink.ConsumeChunkSlice(chunk, portal.row_in_chunk_cursor, limit_rows, tz);
    portal.row_in_chunk_cursor += limit_rows;
    fetched_so_far += limit_rows;

    if (portal.row_in_chunk_cursor >= chunk.size()) {
      ++portal.chunk_cursor;
      portal.row_in_chunk_cursor = 0;
    }
  }

  while (portal.chunk_cursor < chunks.size() &&
         chunks[portal.chunk_cursor].size() == 0) {
    ++portal.chunk_cursor;
  }

  if (rows_fetched_this_execute != nullptr) {
    *rows_fetched_this_execute = fetched_so_far;
  }

  const bool at_eof = (portal.chunk_cursor >= chunks.size());
  const bool hit_max_rows =
      (max_rows > 0 && fetched_so_far >= static_cast<uint64_t>(max_rows));

  if (!at_eof && !hit_max_rows) {
    return StreamBatchStatus{.finished = false};
  }

  if (!at_eof) {
    sink.OnPortalSuspended();
    disarm_activity();
    return StreamBatchStatus{.finished = true, .suspended = true};
  }

  const std::string tag = portal.materialized_command_tag;
  // Release resident chunks & `OperatorMemoryPool` immediately on EOF while
  // keeping `materialized_columns` + `materialized_command_tag` so subsequent
  // re-executions return 0 rows + tag.
  portal.ReleaseMaterializedPayload();

  sink.OnCommandComplete(tag);
  disarm_activity();
  return StreamBatchStatus{.finished = true, .suspended = false};
}

void ExtendedQueryRegistry::AbortActivePortalExecute(
    const std::string& portal_name) noexcept {
  if (session_->copy_coord_.HasActivePortalCopy(portal_name)) {
    session_->copy_coord_.AbortActiveCopy(session_, /*fail_in_txn=*/false);
  }
  if (auto it = portals_.find(portal_name); it != portals_.end()) {
    if (it->second.stream != nullptr) {
      std::unique_ptr<StreamingQueryState> owned_st =
          std::move(it->second.stream);
      session_->AbortStreamingState(owned_st.get(), /*fail_in_txn=*/false);
      owned_st.reset();
      it->second.ResetMaterializedState();
      it->second.failed_status =
          Status::Error(SqlState::QUERY_CANCELED, "portal execution aborted");
    }
  }
  DisarmPortalExecActivityIfArmed();
}

// -----------------------------------------------------------------------------
// Wire COPY Portal Coordination
// -----------------------------------------------------------------------------

bool ExtendedQueryRegistry::IsPreparedStatementCopy(
    std::string_view stmt_name) const {
  auto it = prepared_statements_.find(stmt_name);
  if (it == prepared_statements_.end()) {
    return false;
  }
  return !it->second.is_empty && it->second.parsed_ast != nullptr &&
         it->second.parsed_ast->kind == ast::StmtKind::COPY;
}

bool ExtendedQueryRegistry::IsPortalCopy(std::string_view portal_name) const {
  auto it = portals_.find(portal_name);
  if (it == portals_.end() || it->second.is_empty || it->second.executed ||
      it->second.parsed_ast == nullptr ||
      it->second.parsed_ast->kind != ast::StmtKind::COPY) {
    return false;
  }
  const auto& copy_stmt =
      static_cast<const ast::CopyStmt&>(*it->second.parsed_ast);
  return !copy_stmt.filename.has_value();
}

ExtendedQueryRegistry::Portal* ExtendedQueryRegistry::FindPortal(
    const std::string& portal_name) noexcept {
  auto it = portals_.find(portal_name);
  return (it != portals_.end()) ? &it->second : nullptr;
}

void ExtendedQueryRegistry::ArmPortalExecActivity(std::string_view sql_text) {
  session_->BeginStreamingStatementActivity(sql_text);
  active_portal_exec_armed_ = true;
}

void ExtendedQueryRegistry::MarkPortalCopyCompleted(
    std::string_view portal_name, std::string_view command_tag) noexcept {
  if (auto it = portals_.find(portal_name); it != portals_.end()) {
    it->second.materialized_command_tag.assign(command_tag);
    it->second.executed = true;
    it->second.failed_status.reset();
  }
}

void ExtendedQueryRegistry::MarkPortalCopyFailed(std::string_view portal_name,
                                                 Status err) noexcept {
  if (auto it = portals_.find(portal_name); it != portals_.end()) {
    it->second.ResetMaterializedState();
    it->second.executed = true;
    if (!it->second.failed_status.has_value()) {
      it->second.failed_status = std::move(err);
    }
  }
}

void ExtendedQueryRegistry::DisarmPortalExecActivityIfArmed() noexcept {
  if (active_portal_exec_armed_) {
    session_->EndStreamingStatementActivity();
    active_portal_exec_armed_ = false;
  }
}

// -----------------------------------------------------------------------------
// Close & Observability
// -----------------------------------------------------------------------------

Status ExtendedQueryRegistry::CloseStatement(const std::string& stmt_name) {
  if (Status alive_st = session_->CheckSessionAliveAndIdleTimeout();
      !alive_st.ok()) {
    return alive_st;
  }
  ScopeExit refresh_guard{[this]() { session_->OnNonQueryProtocolStepEnd(); }};
  ErasePreparedStatement(stmt_name);
  return Status::Ok();
}

Status ExtendedQueryRegistry::ClosePortal(const std::string& portal_name) {
  if (Status alive_st = session_->CheckSessionAliveAndIdleTimeout();
      !alive_st.ok()) {
    return alive_st;
  }
  ScopeExit refresh_guard{[this]() { session_->OnNonQueryProtocolStepEnd(); }};

  if (auto it = portals_.find(portal_name); it != portals_.end()) {
    Status close_st = CloseOrAbortPortalStream(&it->second);
    // Key-based erase avoids iterator invalidation if `ADMIN_SHUTDOWN` cleared
    // `portals_` inside `CloseOrAbortPortalStream`.
    portals_.erase(portal_name);
    if (!close_st.ok()) {
      return session_->FailInTxn(std::move(close_st));
    }
  }
  return Status::Ok();
}

std::optional<PreparedStatementStats>
ExtendedQueryRegistry::GetPreparedStatementStats(
    const std::string& stmt_name) const {
  const auto it = prepared_statements_.find(stmt_name);
  if (it == prepared_statements_.end()) {
    return std::nullopt;
  }

  PreparedStatementStats stats;
  if (const auto& cache = it->second.plan_cache; cache != nullptr) {
    stats.custom_plan_executions = cache->total_custom_executions;
    stats.generic_plan_executions = cache->total_generic_executions;
    stats.cache_invalidations = cache->total_invalidations;
    stats.has_cached_generic_plan = cache->generic_plan.has_value();

    if (cache->custom_plan_count > 0) {
      stats.avg_custom_cost = cache->total_custom_cost /
                              static_cast<double>(cache->custom_plan_count);
    }

    if (cache->generic_plan.has_value()) {
      stats.cached_generic_cost = cache->generic_plan->estimated_cost;
    }

    stats.psp_enabled_for_stmt =
        cache->psp_profile_computed && cache->psp_profile.is_sensitive;
    stats.psp_variant_count = cache->psp_variants.size();
    stats.psp_cache_hits = cache->total_psp_hits;
    stats.psp_cache_misses = cache->total_psp_misses;
    stats.parse_bind_reuses = cache->total_parse_bind_reuses;
    stats.point_plan_executions = cache->total_point_plan_executions;
    stats.mdl_cache_hits = cache->total_mdl_cache_hits;
  }
  return stats;
}

// -----------------------------------------------------------------------------
// Portal Stream Materialization, Workload Tier & Savepoint Coordination
// -----------------------------------------------------------------------------

Status ExtendedQueryRegistry::CloseOrAbortPortalStream(Portal* portal) {
  if (portal == nullptr || portal->stream == nullptr) {
    return Status::Ok();
  }

  std::unique_ptr<StreamingQueryState> stream = std::move(portal->stream);
  if (!stream->is_idle_autocommit() &&
      session_->txn_state() == Session::TxnState::FAILED_TXN) {
    session_->AbortStreamingState(stream.get(), /*fail_in_txn=*/false);
    return Status::Ok();
  }

  auto fin_res = session_->FinishStreamingState(stream.get());
  if (!fin_res.ok()) {
    return fin_res.status();
  }
  return Status::Ok();
}

Status ExtendedQueryRegistry::MaterializePortalStream(
    const std::string& portal_name) {
  auto it = portals_.find(portal_name);
  if (it == portals_.end() || it->second.stream == nullptr) {
    return Status::Ok();
  }

  // Detach ownership of the live stream into a local `unique_ptr` so even if
  // `AbortForTermination()` clears `portals_` mid-cleanup, `stream` remains
  // valid for the duration of teardown and we never dereference a freed Portal.
  std::unique_ptr<StreamingQueryState> stream = std::move(it->second.stream);
  auto drained_res =
      session_->stream_runner_.DrainStreamingStateToChunks(std::move(stream));
  if (!drained_res.ok()) {
    Status err = drained_res.status();
    // Re-lookup `portal_name` because `ADMIN_SHUTDOWN` may have triggered
    // `AbortForTermination()` and cleared `portals_`.
    if (auto live = portals_.find(portal_name); live != portals_.end()) {
      live->second.ResetMaterializedState();
      live->second.failed_status = err;
    }
    return err;
  }

  DrainedStreamPayload payload = std::move(drained_res).value();
  if (auto live = portals_.find(portal_name); live != portals_.end()) {
    live->second.ResetMaterializedState();
    live->second.materialized_columns = std::move(payload.columns);
    live->second.materialized_chunks = std::move(payload.chunks);
    live->second.materialized_command_tag = std::move(payload.command_tag);
    if (!live->second.materialized_chunks.empty()) {
      live->second.materialized_query_pool = std::move(payload.query_pool);
      live->second.materialized_pool = std::move(payload.pool);
    }
    live->second.executed = true;
    live->second.failed_status.reset();
  }
  return Status::Ok();
}

Status ExtendedQueryRegistry::MaterializeSuspendedPortals(
    bool want_idle_autocommit, const std::string* skip_portal_name) {
  std::vector<std::string> targets;
  for (const auto& [pname, portal] : portals_) {
    if (skip_portal_name != nullptr && pname == *skip_portal_name) {
      continue;
    }
    if (portal.stream == nullptr ||
        portal.stream->is_idle_autocommit() != want_idle_autocommit) {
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

Status ExtendedQueryRegistry::MaterializeSuspendedInTxnPortals(
    const std::string* skip_portal_name) {
  return MaterializeSuspendedPortals(/*want_idle_autocommit=*/false,
                                     skip_portal_name);
}

Status ExtendedQueryRegistry::MaterializeSuspendedIdlePortals(
    const std::string* skip_portal_name) {
  return MaterializeSuspendedPortals(/*want_idle_autocommit=*/true,
                                     skip_portal_name);
}

Status ExtendedQueryRegistry::CloseAllStreamingPortals(bool abort_txns) {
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

  // Step 1: Close and destroy every pipeline executor BEFORE committing or
  // aborting any `TxnStatementScope`, ensuring zero `TxnIterator`s remain alive
  // on `active_txn_` even if an earlier stream triggers `ADMIN_SHUTDOWN`.
  for (auto& stream : streams) {
    if (stream->executor != nullptr) {
      stream->executor->CloseStream();
      stream->executor.reset();
    }
    stream->current_chunk.Clear();
    stream->chunk_cursor = 0;
    stream->stream_exhausted = true;
  }

  // Step 2: Finalize or abort each stream's transaction scope, disarming any
  // remaining `EXPLICIT_IN_TXN` scope whose `active_txn_` was already torn down
  // by an earlier `ADMIN_SHUTDOWN` termination.
  Status first_err = Status::Ok();
  for (auto& stream : streams) {
    if (!stream->is_idle_autocommit() && session_->active_txn() == nullptr) {
      stream->finalized = true;
      stream->txn_scope.DisarmAfterExternalAbort();
      continue;
    }

    if (abort_txns || (!stream->is_idle_autocommit() &&
                       session_->txn_state() != Session::TxnState::IN_TXN)) {
      session_->AbortStreamingState(stream.get(), /*fail_in_txn=*/false);
    } else {
      auto fin_res = session_->FinishStreamingState(stream.get());
      if (!fin_res.ok() && first_err.ok()) {
        first_err = fin_res.status();
      }
    }
  }
  return first_err;
}

void ExtendedQueryRegistry::ClampPortalSavepointDepths(
    size_t target_depth) noexcept {
  for (auto& [portal_name, portal] : portals_) {
    (void)portal_name;
    portal.created_at_savepoint_depth =
        std::min(portal.created_at_savepoint_depth, target_depth);
  }
}

Status ExtendedQueryRegistry::PreparePortalsForRollbackToSavepoint(
    size_t target_depth, bool in_failed_txn) {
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
    if (portal.created_at_savepoint_depth > target_depth) {
      session_->AbortStreamingState(portal.stream.get(), /*fail_in_txn=*/false);
      portal.stream.reset();
    } else if (in_failed_txn) {
      session_->AbortStreamingState(portal.stream.get(), /*fail_in_txn=*/false);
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
  return Status::Ok();
}

void ExtendedQueryRegistry::PrunePortalsAfterSavepoint(
    size_t target_depth) noexcept {
  for (auto it = portals_.begin(); it != portals_.end();) {
    if (it->second.created_at_savepoint_depth > target_depth) {
      it = portals_.erase(it);
    } else {
      ++it;
    }
  }
}

WorkloadTier ExtendedQueryRegistry::PortalWorkloadTier(
    const std::string& portal_name) const noexcept {
  auto it = portals_.find(portal_name);
  return (it != portals_.end())
             ? session_detail::StreamWorkloadTier(it->second.stream.get())
             : WorkloadTier::L0_OLTP;
}

WorkloadTier ExtendedQueryRegistry::MaxActivePortalWorkloadTier()
    const noexcept {
  WorkloadTier highest = WorkloadTier::L0_OLTP;
  for (const auto& [name, portal] : portals_) {
    (void)name;
    const WorkloadTier t =
        session_detail::StreamWorkloadTier(portal.stream.get());
    if (static_cast<uint8_t>(t) > static_cast<uint8_t>(highest)) {
      highest = t;
    }
  }
  return highest;
}

bool ExtendedQueryRegistry::HasActivePortalStream(
    const std::string& portal_name) const noexcept {
  auto it = portals_.find(portal_name);
  return it != portals_.end() && it->second.stream != nullptr;
}

}  // namespace rocksql
