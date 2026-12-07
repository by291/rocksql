// =============================================================================
// server/plan_cache_manager.cpp — Prepared Plan Cache & PSP Dispatch
// =============================================================================
//
// Implements `PlanCacheManager::PreparePlan` and `BuildOptimizerContext`,
// including Generic vs Custom plan caching, Phase 4.5b Parameter-Sensitive
// Plan (PSP) sensitivity analysis & bucketed LRU variant caching, and
// MVCC/stats/GUC invalidation using `ankerl::unordered_dense`.
// =============================================================================

#include "server/plan_cache_manager.hpp"

#include <ankerl/unordered_dense.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "execution/exec_context.hpp"
#include "optimizer/optimizer.hpp"
#include "planner/physical_expr_visitor.hpp"
#include "planner/physical_plan.hpp"
#include "server/session_internal.hpp"
#include "txn/txn.hpp"

namespace rocksql {
namespace {

// Recursively scans `node` (including INLJ inner index scans and precompiled
// `PhysicalSubqueryExpr::compiled_plan` subplans) to find the maximum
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
  } else if (node.kind == PhysicalPlanKind::MULTI_INDEX_SCAN) {
    const auto& mscan = static_cast<const PhysicalMultiIndexScanNode&>(node);
    for (const PhysicalIndexScanSpec& br : mscan.branches) {
      if (br.index.has_value()) {
        max_ts = std::max(max_ts, br.index->created_commit_ts);
      }
    }
  }

  for (const auto& child : node.children) {
    if (child != nullptr) {
      max_ts = std::max(max_ts, CollectPlanMaxIndexCreatedCommitTs(*child));
    }
  }

  ForEachPhysicalNodeExpr(
      node,
      [&](const PhysicalExpr& root_expr) {
        VisitPhysicalExpr(root_expr, [&](const PhysicalExpr& expr) {
          if (expr.kind == PhysicalExprKind::SUBQUERY) {
            const auto& sub = static_cast<const PhysicalSubqueryExpr&>(expr);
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

// Returns true iff `expr` (or any descendant) contains a `BoundSubqueryExpr`.
bool ExprContainsSubquery(const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return false;
  }

  bool found = false;
  VisitBoundExpr(*expr, [&](const BoundExpr& node) {
    if (node.kind == BoundExprKind::SUBQUERY) {
      found = true;
    }
  });
  return found;
}

// Returns true iff `stmt` is a single-table `SELECT` / `UPDATE` (no `FROM`) /
// `DELETE` (no `USING`) with zero joins, CTEs, aggregates, windows, or
// subqueries whose top-level `WHERE` `AND`-conjuncts specify an exact
// type-matched equality (`pk_col = $p` or `pk_col = const`, with at least one
// `$p` binding a PK column) covering EVERY column of the table's explicit
// PRIMARY KEY.
//
// Why this matters (Phase 6.2 H5.4):
//   Unique PK columns have empty MCV lists (`any_duplicate == false` in
//   `stats_analyzer.cpp`), so `PspDispatcher` marks `WHERE pk = $1`
//   non-sensitive. Without this fast path, every new prepared PK lookup/DML
//   would suffer 5 redundant custom-plan compilations (`kCustomPlanWarmupCount`)
//   even though the optimal plan (clustered PK point `IndexScan`) is strictly
//   invariant to the parameter value.
bool IsGuaranteedUniquePkPointLookup(const BoundStatement& stmt) {
  const TableCatalogEntry* table = nullptr;
  uint64_t target_table_index = ColumnBinding::kInvalidTableIndex;
  const BoundExpr* where_expr = nullptr;

  if (stmt.kind == BoundStmtKind::SELECT) {
    const auto& sel = static_cast<const BoundSelect&>(stmt);
    if (!sel.ctes.empty() || sel.set_op != ast::SetOpKind::NONE ||
        !sel.values_rows.empty() || sel.from_ref == nullptr ||
        sel.from_ref->kind != BoundTableRefKind::BASE_TABLE ||
        sel.table == nullptr || sel.is_distinct || !sel.group_by.empty() ||
        !sel.aggregates.empty() || !sel.windows.empty() ||
        sel.having_expr != nullptr || !sel.order_by.empty()) {
      return false;
    }

    for (const BoundSelectItem& item : sel.select_list) {
      if (ExprContainsSubquery(item.expr.get())) {
        return false;
      }
    }
    if (ExprContainsSubquery(sel.limit.get()) ||
        ExprContainsSubquery(sel.offset.get())) {
      return false;
    }

    const auto& base = static_cast<const BoundBaseTableRef&>(*sel.from_ref);
    table = sel.table.get();
    target_table_index = base.table_index;
    where_expr = sel.where_expr.get();
  } else if (stmt.kind == BoundStmtKind::UPDATE) {
    const auto& upd = static_cast<const BoundUpdate&>(stmt);
    if (!upd.ctes.empty() || upd.from_ref != nullptr || upd.table == nullptr) {
      return false;
    }

    for (const BoundUpdateAssignment& a : upd.assignments) {
      if (ExprContainsSubquery(a.value.get())) {
        return false;
      }
    }
    for (const BoundSelectItem& item : upd.returning_list) {
      if (ExprContainsSubquery(item.expr.get())) {
        return false;
      }
    }

    table = upd.table.get();
    target_table_index = upd.table_index;
    where_expr = upd.where_expr.get();
  } else if (stmt.kind == BoundStmtKind::DELETE) {
    const auto& del = static_cast<const BoundDelete&>(stmt);
    if (!del.ctes.empty() || del.using_ref != nullptr || del.table == nullptr) {
      return false;
    }

    for (const BoundSelectItem& item : del.returning_list) {
      if (ExprContainsSubquery(item.expr.get())) {
        return false;
      }
    }

    table = del.table.get();
    target_table_index = del.table_index;
    where_expr = del.where_expr.get();
  } else {
    return false;
  }

  if (table == nullptr || table->has_hidden_rowid ||
      table->pk_col_indices.empty() || where_expr == nullptr) {
    return false;
  }

  // Flatten top-level `AND` conjuncts and verify no subquery or parameter-only
  // constant-foldable predicate (such as `$1 = 1`) is present.
  std::vector<const BoundExpr*> stack{where_expr};
  std::unordered_set<uint32_t> matched_pk_cols;
  bool any_pk_param = false;

  std::unordered_set<uint32_t> pk_set(table->pk_col_indices.begin(),
                                      table->pk_col_indices.end());

  while (!stack.empty()) {
    const BoundExpr* cur = stack.back();
    stack.pop_back();
    if (cur == nullptr) {
      continue;
    }

    if (cur->kind == BoundExprKind::BOOL) {
      const auto& b = static_cast<const BoundBoolExpr&>(*cur);
      if (b.op == BoolOp::AND) {
        for (const auto& arg : b.args) {
          stack.push_back(arg.get());
        }
        continue;
      }
      return false;
    }

    if (ExprContainsSubquery(cur)) {
      return false;
    }

    if (cur->kind != BoundExprKind::BINARY) {
      return false;
    }
    const auto& bin = static_cast<const BoundBinaryExpr&>(*cur);
    if (bin.op != BinaryOp::EQ || bin.left == nullptr || bin.right == nullptr) {
      return false;
    }

    const BoundColumnRefExpr* col = nullptr;
    const BoundExpr* rhs = nullptr;
    if (bin.left->kind == BoundExprKind::COLUMN_REF &&
        (bin.right->kind == BoundExprKind::PARAM ||
         bin.right->kind == BoundExprKind::CONSTANT)) {
      col = static_cast<const BoundColumnRefExpr*>(bin.left.get());
      rhs = bin.right.get();
    } else if (bin.right->kind == BoundExprKind::COLUMN_REF &&
               (bin.left->kind == BoundExprKind::PARAM ||
                bin.left->kind == BoundExprKind::CONSTANT)) {
      col = static_cast<const BoundColumnRefExpr*>(bin.right.get());
      rhs = bin.left.get();
    } else {
      return false;
    }

    if (col->binding.table_index != target_table_index ||
        col->return_type != rhs->return_type) {
      return false;
    }

    if (pk_set.contains(col->binding.column_index)) {
      matched_pk_cols.insert(col->binding.column_index);
      if (rhs->kind == BoundExprKind::PARAM) {
        any_pk_param = true;
      }
    }
  }

  return any_pk_param && matched_pk_cols.size() == pk_set.size();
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

// Computes the highest commit timestamp among `min_compatible_read_ts`,
// secondary/unique indexes, `CHECK` constraints, `FOREIGN KEY` constraints,
// and `SET NOT NULL` columns across `tables`.
uint64_t CollectTablesMaxMetaCommitTs(
    const std::vector<std::shared_ptr<const TableCatalogEntry>>& tables) noexcept {
  uint64_t max_ts = 0;
  for (const auto& tbl : tables) {
    if (tbl == nullptr) {
      continue;
    }
    max_ts = std::max(max_ts, tbl->min_compatible_read_ts);
    for (const IndexCatalogEntry& idx : tbl->indexes) {
      max_ts = std::max(max_ts, idx.created_commit_ts);
    }
    for (const CheckConstraintDef& chk : tbl->check_constraints) {
      max_ts = std::max(max_ts, chk.created_commit_ts);
    }
    for (const ForeignKeyConstraintDef& fk : tbl->foreign_keys) {
      max_ts = std::max(max_ts, fk.created_commit_ts);
    }
    for (const ColumnDef& col : tbl->columns) {
      max_ts = std::max(max_ts, col.not_null_commit_ts);
    }
  }
  return max_ts;
}

// Returns true if any referenced table has a secondary/unique index, CHECK
// constraint, FOREIGN KEY, SET NOT NULL column, or `min_compatible_read_ts`
// newer than `snapshot_read_ts`. When true, a newly compiled Generic Plan is
// NOT persisted into `PlanCacheState::generic_plan` so an older `REPEATABLE
// READ` snapshot can never poison future transactions with a degraded plan.
bool AnyMetadataHiddenBySnapshot(
    const std::vector<std::shared_ptr<const TableCatalogEntry>>& tables,
    uint64_t snapshot_read_ts) noexcept {
  return CollectTablesMaxMetaCommitTs(tables) > snapshot_read_ts;
}


}  // namespace

PlanCacheState::PlanCacheState() = default;
PlanCacheState::~PlanCacheState() = default;

OptimizerContext PlanCacheManager::BuildOptimizerContext(
    const CatalogView& catalog, const SessionConfig& config,
    uint64_t snapshot_read_ts) noexcept {
  OptimizerContext ctx;
  ctx.catalog = catalog;
  ctx.snapshot_read_ts = snapshot_read_ts;
  ctx.config = config.effective().optimizer;
  return ctx;
}

Result<PreparedExecutionPlan> PlanCacheManager::PreparePlan(
    Catalog* catalog, const MetadataLockPlanner& mdl_planner,
    const MdlExecContext& mdl_ctx, const SessionConfig& config,
    const ast::Statement& stmt, Transaction* txn,
    const std::vector<LogicalType>* param_type_hints,
    const ExecContext* exec_ctx, PlanCacheState* plan_cache) {
  const CatalogView cat_view =
      catalog->View(txn, config.effective().search_path);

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
      (txn == nullptr || !txn->HasMetaWrites());

  if (!cache_eligible) {
    auto bound_res =
        (param_type_hints != nullptr)
            ? Binder::BindWithParams(stmt, cat_view, *param_type_hints, nullptr)
            : Binder::Bind(stmt, cat_view);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    std::unique_ptr<BoundStatement> bound = std::move(bound_res).value();

    // Acquire canonical `SHARE` sequence MDL (`TABLE < SEQUENCE`) for any
    // `IDENTITY` or `DEFAULT nextval(...)` sequences referenced by target table
    // columns on `INSERT` / `UPDATE`.
    if (Status seq_mdl_st = mdl_planner.AcquirePostBindDmlSequenceMdl(
            txn->txn_id(), *bound, mdl_ctx);
        !seq_mdl_st.ok()) {
      return seq_mdl_st;
    }

    if (plan_cache != nullptr &&
        config.effective().plan_cache_mode == PlanCacheMode::FORCE_CUSTOM_PLAN &&
        exec_ctx != nullptr && exec_ctx->config.params != nullptr &&
        !exec_ctx->config.params->empty()) {
      if (Status sub_st = SubstituteParamsInBoundStatement(bound.get(),
                                                           *exec_ctx->config.params);
          !sub_st.ok()) {
        return sub_st;
      }
    }

    auto physical_res = session_detail::BuildPhysicalPlan(
        *bound, BuildOptimizerContext(cat_view, config, txn->read_ts()));
    if (!physical_res.ok()) {
      return physical_res.status();
    }
    return make_prepared(
        std::shared_ptr<const PhysicalPlanNode>(std::move(physical_res).value()),
        bound->kind);
  }

  // ---------------------------------------------------------------------------
  // PreparedStatement Plan Cache Validation (DDL Epoch, search_path, Stats,
  // OptimizerConfig)
  // ---------------------------------------------------------------------------
  const uint64_t cur_ddl_epoch = catalog->ddl_epoch();
  const std::vector<std::string>& cur_search_path =
      config.effective().search_path;
  const std::string& cur_timezone = config.effective().timezone;
  const OptimizerConfig& cur_opt_config = config.effective().optimizer;
  const std::vector<LogicalType> cur_param_types =
      (param_type_hints != nullptr) ? *param_type_hints
                                    : std::vector<LogicalType>{};

  // Query `Catalog::GetTableStatsVersion(table_id)` at most once per unique
  // `table_id` across `generic_plan`, `warmup_tracked`, and `psp_variants`.
  ankerl::unordered_dense::map<uint32_t, uint64_t> observed_stats_versions;
  auto stats_versions_match =
      [catalog, &observed_stats_versions](
          const std::vector<std::pair<uint32_t, uint64_t>>& recorded) {
        for (const auto& [table_id, ver] : recorded) {
          auto [it, inserted] = observed_stats_versions.try_emplace(table_id, 0);
          if (inserted) {
            it->second = catalog->GetTableStatsVersion(table_id);
          }
          if (it->second != ver) {
            return false;
          }
        }
        return true;
      };

  const bool has_tracked_state =
      plan_cache->generic_plan.has_value() || plan_cache->warmup_tracked ||
      plan_cache->psp_profile_computed || !plan_cache->psp_variants.empty();
  if (has_tracked_state) {
    bool fingerprint_valid = true;
    if (plan_cache->generic_plan.has_value()) {
      const CachedGenericPlan& gp = *plan_cache->generic_plan;
      fingerprint_valid =
          gp.ddl_epoch == cur_ddl_epoch && gp.search_path == cur_search_path &&
          gp.timezone == cur_timezone && gp.param_types == cur_param_types &&
          gp.optimizer_config == cur_opt_config &&
          stats_versions_match(gp.table_stats_versions);
    }
    if (fingerprint_valid && plan_cache->warmup_tracked) {
      fingerprint_valid =
          plan_cache->tracked_ddl_epoch == cur_ddl_epoch &&
          plan_cache->tracked_search_path == cur_search_path &&
          plan_cache->tracked_timezone == cur_timezone &&
          plan_cache->tracked_param_types == cur_param_types &&
          plan_cache->tracked_optimizer_config == cur_opt_config &&
          stats_versions_match(plan_cache->tracked_stats_versions);
    }
    if (fingerprint_valid && !plan_cache->psp_variants.empty()) {
      const CachedGenericPlan& vp = plan_cache->psp_variants.front().plan;
      fingerprint_valid =
          vp.ddl_epoch == cur_ddl_epoch && vp.search_path == cur_search_path &&
          vp.timezone == cur_timezone && vp.param_types == cur_param_types &&
          vp.optimizer_config == cur_opt_config &&
          stats_versions_match(vp.table_stats_versions);
    }

    if (!fingerprint_valid) {
      plan_cache->generic_plan.reset();
      plan_cache->warmup_tracked = false;
      plan_cache->tracked_ddl_epoch = 0;
      plan_cache->tracked_search_path.clear();
      plan_cache->tracked_timezone.clear();
      plan_cache->tracked_param_types.clear();
      plan_cache->tracked_stats_versions.clear();
      plan_cache->tracked_optimizer_config = OptimizerConfig{};
      plan_cache->custom_plan_count = 0;
      plan_cache->total_custom_cost = 0.0;
      plan_cache->psp_profile_computed = false;
      plan_cache->psp_profile = PspStatementProfile{};
      plan_cache->psp_variants.clear();
      plan_cache->cached_parse_bind.reset();
      ++plan_cache->total_invalidations;
    }
  }

  // Single-use consumer for `Session::Parse()`'s cached `BoundStatement`
  // (Phase 6.2 H6.2). Validates `(ddl_epoch, search_path, timezone,
  // param_types)` and always clears `cached_parse_bind` on consumption or
  // staleness so no moved-out or outdated `BoundStatement` can ever be reused.
  auto take_cached_parse_bind = [&]() -> std::unique_ptr<BoundStatement> {
    if (!plan_cache->cached_parse_bind.has_value()) {
      return nullptr;
    }
    auto& cpb = *plan_cache->cached_parse_bind;
    const bool valid =
        cpb.bound != nullptr && cpb.ddl_epoch == cur_ddl_epoch &&
        cpb.search_path == cur_search_path && cpb.timezone == cur_timezone &&
        cpb.param_types == cur_param_types;
    std::unique_ptr<BoundStatement> taken;
    if (valid) {
      taken = std::move(cpb.bound);
      ++plan_cache->total_parse_bind_reuses;
    }
    plan_cache->cached_parse_bind.reset();
    return taken;
  };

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

  auto build_custom_plan =
      [&](std::unique_ptr<BoundStatement> prebound = nullptr)
      -> Result<BuiltCustomPlan> {
    std::unique_ptr<BoundStatement> bound = std::move(prebound);
    if (bound == nullptr) {
      bound = take_cached_parse_bind();
    }
    if (bound == nullptr) {
      auto bound_res =
          (param_type_hints != nullptr)
              ? Binder::BindWithParams(stmt, cat_view, *param_type_hints,
                                       nullptr)
              : Binder::Bind(stmt, cat_view);
      if (!bound_res.ok()) {
        return bound_res.status();
      }
      bound = std::move(bound_res).value();
    }

    if (Status seq_mdl_st = mdl_planner.AcquirePostBindDmlSequenceMdl(
            txn->txn_id(), *bound, mdl_ctx);
        !seq_mdl_st.ok()) {
      return seq_mdl_st;
    }

    // Collect referenced base tables BEFORE parameter substitution & constant
    // folding so tables eliminated by dead-branch folding during warmup still
    // trigger cache invalidation when `ANALYZE` runs on them.
    const auto bound_tables = CollectBoundStatementTables(*bound);
    auto stats_versions = CollectTableStatsVersions(bound_tables, catalog);

    if (exec_ctx != nullptr && exec_ctx->config.params != nullptr &&
        !exec_ctx->config.params->empty()) {
      if (Status sub_st = SubstituteParamsInBoundStatement(bound.get(),
                                                           *exec_ctx->config.params);
          !sub_st.ok()) {
        return sub_st;
      }
    }

    auto physical_res = session_detail::BuildPhysicalPlan(
        *bound, BuildOptimizerContext(cat_view, config, txn->read_ts()));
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

  auto build_generic_plan =
      [&](const std::vector<Value>* psp_sample_params = nullptr,
          std::unique_ptr<BoundStatement> prebound = nullptr)
      -> Result<BuiltGenericPlan> {
    std::unique_ptr<BoundStatement> bound = std::move(prebound);
    if (bound == nullptr) {
      bound = take_cached_parse_bind();
    }
    if (bound == nullptr) {
      auto bound_res =
          (param_type_hints != nullptr)
              ? Binder::BindWithParams(stmt, cat_view, *param_type_hints,
                                       nullptr)
              : Binder::Bind(stmt, cat_view);
      if (!bound_res.ok()) {
        return bound_res.status();
      }
      bound = std::move(bound_res).value();
    }

    std::vector<MdlLockTarget> seq_targets;
    if (Status seq_mdl_st = mdl_planner.AcquirePostBindDmlSequenceMdl(
            txn->txn_id(), *bound, mdl_ctx, &seq_targets);
        !seq_mdl_st.ok()) {
      return seq_mdl_st;
    }

    const auto bound_tables = CollectBoundStatementTables(*bound);
    auto stats_versions = CollectTableStatsVersions(bound_tables, catalog);
    const bool any_hidden =
        AnyMetadataHiddenBySnapshot(bound_tables, txn->read_ts());

    OptimizerContext opt_ctx =
        BuildOptimizerContext(cat_view, config, txn->read_ts());
    opt_ctx.psp_sample_params = psp_sample_params;
    auto physical_res = session_detail::BuildPhysicalPlan(*bound, opt_ctx);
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
    entry.optimizer_config = cur_opt_config;
    entry.max_meta_created_commit_ts = std::max(
        CollectPlanMaxIndexCreatedCommitTs(*entry.physical_plan),
        CollectTablesMaxMetaCommitTs(bound_tables));

    return BuiltGenericPlan{std::move(entry), any_hidden};
  };

  // ---------------------------------------------------------------------------
  // Plan Cache Mode Decision Matrix
  // ---------------------------------------------------------------------------
  const PlanCacheMode mode = config.effective().plan_cache_mode;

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
            plan_cache->generic_plan->max_meta_created_commit_ts) {
      const CachedGenericPlan& cached = *plan_cache->generic_plan;
      if (!cached.post_bind_seq_mdl_targets.empty()) {
        if (Status seq_st = mdl_planner.AcquireMdlTargets(
                txn->txn_id(), cached.post_bind_seq_mdl_targets, mdl_ctx);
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
  //    - Fast path A (Phase 6.2 H5.4): If a unique-PK point lookup already
  //      adopted `generic_plan` directly (`custom_plan_count == 0`), reuse it
  //      immediately without re-binding or checking PSP.
  if (plan_cache->generic_plan.has_value() &&
      plan_cache->custom_plan_count == 0 &&
      txn->read_ts() >=
          plan_cache->generic_plan->max_meta_created_commit_ts) {
    if (!plan_cache->generic_plan->post_bind_seq_mdl_targets.empty()) {
      if (Status seq_st = mdl_planner.AcquireMdlTargets(
              txn->txn_id(),
              plan_cache->generic_plan->post_bind_seq_mdl_targets, mdl_ctx);
          !seq_st.ok()) {
        return seq_st;
      }
    }
    ++plan_cache->total_generic_executions;
    return make_prepared(plan_cache->generic_plan->physical_plan,
                         plan_cache->generic_plan->bound_kind);
  }

  //    - Phase 4.5b PSP path (when `enable_psp_cache = on`): lazily analyze
  //      parameter sensitivity once per valid cache epoch. Sensitive statements
  //      route to a bounded multi-variant LRU cache (`kMaxPspVariants = 8`)
  //      keyed by 2-bit-per-parameter selectivity buckets, compiling reusable
  //      `$n`-parameterized variant plans via selectivity-only
  //      `psp_sample_params`.
  //    - Non-sensitive statements (or `enable_psp_cache = off`): if the bound
  //      statement is a guaranteed single-table unique-PK point lookup, adopt
  //      the Generic Plan immediately on run #1 (`0` custom warmups); otherwise
  //      fall through to the 5-run Custom Plan warmup + single Generic Plan
  //      heuristic.
  std::unique_ptr<BoundStatement> first_bound;
  if (config.effective().enable_psp_cache && exec_ctx != nullptr &&
      exec_ctx->config.params != nullptr && !exec_ctx->config.params->empty()) {
    PspStatementProfile local_profile;
    const PspStatementProfile* active_profile = nullptr;
    if (plan_cache->psp_profile_computed) {
      active_profile = &plan_cache->psp_profile;
    } else {
      first_bound = take_cached_parse_bind();
      if (first_bound == nullptr) {
        auto bound_res =
            (param_type_hints != nullptr)
                ? Binder::BindWithParams(stmt, cat_view, *param_type_hints,
                                         nullptr)
                : Binder::Bind(stmt, cat_view);
        if (!bound_res.ok()) {
          return bound_res.status();
        }
        first_bound = std::move(bound_res).value();
      }
      const auto bound_tables = CollectBoundStatementTables(*first_bound);
      auto stats_versions = CollectTableStatsVersions(bound_tables, catalog);
      const bool any_hidden =
          AnyMetadataHiddenBySnapshot(bound_tables, txn->read_ts());
      local_profile =
          AnalyzePspSensitivity(*first_bound, cat_view, txn->read_ts());
      if (!any_hidden) {
        plan_cache->psp_profile_computed = true;
        plan_cache->psp_profile = local_profile;
        plan_cache->warmup_tracked = true;
        plan_cache->tracked_ddl_epoch = cur_ddl_epoch;
        plan_cache->tracked_search_path = cur_search_path;
        plan_cache->tracked_timezone = cur_timezone;
        plan_cache->tracked_param_types = cur_param_types;
        plan_cache->tracked_stats_versions = std::move(stats_versions);
        plan_cache->tracked_optimizer_config = cur_opt_config;
        active_profile = &plan_cache->psp_profile;
      } else {
        active_profile = &local_profile;
      }
    }

    if (active_profile != nullptr && active_profile->is_sensitive) {
      const uint32_t bucket_key =
          ClassifyPspBucket(*active_profile, *exec_ctx->config.params,
                            cat_view);
      auto& variants = plan_cache->psp_variants;
      auto hit_it = std::find_if(
          variants.begin(), variants.end(),
          [bucket_key](const PlanCacheState::PspVariantEntry& e) {
            return e.bucket_key == bucket_key;
          });
      if (hit_it != variants.end() &&
          txn->read_ts() >= hit_it->plan.max_meta_created_commit_ts) {
        if (!hit_it->plan.post_bind_seq_mdl_targets.empty()) {
          if (Status seq_st = mdl_planner.AcquireMdlTargets(
                  txn->txn_id(), hit_it->plan.post_bind_seq_mdl_targets,
                  mdl_ctx);
              !seq_st.ok()) {
            return seq_st;
          }
        }
        if (hit_it + 1 != variants.end()) {
          std::rotate(hit_it, hit_it + 1, variants.end());
        }
        ++plan_cache->total_psp_hits;
        ++plan_cache->total_generic_executions;
        return make_prepared(variants.back().plan.physical_plan,
                             variants.back().plan.bound_kind);
      }

      auto variant_res =
          build_generic_plan(exec_ctx->config.params, std::move(first_bound));
      if (!variant_res.ok()) {
        return variant_res.status();
      }
      BuiltGenericPlan built = std::move(variant_res).value();
      if (!built.any_index_hidden_by_snapshot) {
        variants.erase(
            std::remove_if(
                variants.begin(), variants.end(),
                [bucket_key](const PlanCacheState::PspVariantEntry& e) {
                  return e.bucket_key == bucket_key;
                }),
            variants.end());
        variants.push_back(
            PlanCacheState::PspVariantEntry{bucket_key, built.entry});
        if (variants.size() > PlanCacheState::kMaxPspVariants) {
          variants.erase(variants.begin());
        }
      }
      ++plan_cache->total_psp_misses;
      ++plan_cache->total_generic_executions;
      return make_prepared(built.entry.physical_plan, built.entry.bound_kind);
    }
  }

  //    - Fast path B (Phase 6.2 H5.4): On run #1 of a non-PSP-sensitive
  //      parameterized statement, immediately adopt a cached Generic Plan when
  //      the statement is a guaranteed single-table full-PK equality lookup /
  //      DML (`WHERE pk = $1`), skipping the 5-run custom-plan warmup tax.
  if (plan_cache->custom_plan_count == 0 &&
      !plan_cache->generic_plan.has_value()) {
    if (first_bound == nullptr) {
      first_bound = take_cached_parse_bind();
    }
    if (first_bound == nullptr) {
      auto bound_res =
          (param_type_hints != nullptr)
              ? Binder::BindWithParams(stmt, cat_view, *param_type_hints,
                                       nullptr)
              : Binder::Bind(stmt, cat_view);
      if (!bound_res.ok()) {
        return bound_res.status();
      }
      first_bound = std::move(bound_res).value();
    }

    if (IsGuaranteedUniquePkPointLookup(*first_bound)) {
      auto generic_res = build_generic_plan(/*psp_sample_params=*/nullptr,
                                            std::move(first_bound));
      if (!generic_res.ok()) {
        return generic_res.status();
      }
      BuiltGenericPlan built = std::move(generic_res).value();
      std::shared_ptr<const PhysicalPlanNode> plan_ptr =
          built.entry.physical_plan;
      const BoundStmtKind kind = built.entry.bound_kind;
      if (!built.any_index_hidden_by_snapshot) {
        plan_cache->generic_plan = std::move(built.entry);
      }
      ++plan_cache->total_generic_executions;
      return make_prepared(std::move(plan_ptr), kind);
    }
  }

  //    - Runs 1..5: execute Custom Plans to collect average custom cost.
  //    - Runs 6+: evaluate Generic Plan cost vs `avg_custom_cost`; adopt the
  //      Generic Plan iff `generic_cost <= avg_custom_cost + 1e-9`.
  if (plan_cache->custom_plan_count < PlanCacheState::kCustomPlanWarmupCount) {
    auto custom_res = build_custom_plan(std::move(first_bound));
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
    plan_cache->tracked_optimizer_config = cur_opt_config;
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
          plan_cache->generic_plan->max_meta_created_commit_ts) {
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
      if (Status seq_st = mdl_planner.AcquireMdlTargets(
              txn->txn_id(), candidate->post_bind_seq_mdl_targets, mdl_ctx);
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


}  // namespace rocksql
