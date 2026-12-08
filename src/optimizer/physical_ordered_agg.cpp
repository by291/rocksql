// =============================================================================
// optimizer/physical_ordered_agg.cpp — StreamAgg, SortedDistinct & Index MinMax
// =============================================================================
//
// Implements cost-based `PhysicalStreamAggNode` vs `PhysicalHashAggNode`,
// `PhysicalSortedDistinctNode` vs `PhysicalDistinctNode`, and single-seek
// `Index-Only MIN/MAX` aggregate lowering.
// =============================================================================

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr_visitor.hpp"
#include "function/scalar_function.hpp"
#include "optimizer/cost_model.hpp"
#include "optimizer/expr_properties.hpp"
#include "optimizer/logical_properties.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_internal.hpp"
#include "optimizer/physical_optimizer_internal.hpp"
#include "optimizer/physical_properties.hpp"
#include "optimizer/selectivity_estimator.hpp"
#include "optimizer/physical_expr_lowering.hpp"
#include "optimizer/physical_lowering_helpers.hpp"
#include "planner/planner_internal.hpp"

namespace rocksql::physical_opt_detail {
namespace {

using optimizer_detail::ExprHasVolatileOrSubquery;
using planner_detail::AnnotateNodeCost;
using planner_detail::BuildSlotMap;
using planner_detail::LookupLogicalProps;
using planner_detail::LowerContext;
using planner_detail::SlotMap;

// Computes effective cost of a candidate physical plan `est` (with cached
// `row_width` and `parallel_eligible`), adding downstream `Sort` / `TopN` cost
// if `!satisfies_order` or prorating via `EstimateBoundedLimitCost` if
// `enclosing_limit_rows` is active.
double ComputeEffectiveCandidateCost(
    const CostEstimate& est, double row_width, bool parallel_eligible,
    bool satisfies_order, std::optional<double> enclosing_limit_rows,
    const LowerContext& lctx) {
  const CostParameters& cost_params = lctx.opt_ctx.config.cost;
  if (satisfies_order) {
    if (enclosing_limit_rows.has_value()) {
      return CostModel::EstimateBoundedLimitCost(est, *enclosing_limit_rows)
          .cost;
    }
    return est.cost;
  }

  if (enclosing_limit_rows.has_value()) {
    return CostModel::EstimateTopNHeapCost(
               est, *enclosing_limit_rows, cost_params, row_width,
               lctx.opt_ctx.config.work_mem_bytes,
               lctx.opt_ctx.config.max_parallel_workers, parallel_eligible)
        .cost;
  }
  return CostModel::EstimateSortCost(
             est, cost_params, row_width, lctx.opt_ctx.config.work_mem_bytes,
             lctx.opt_ctx.config.max_parallel_workers, parallel_eligible)
      .cost;
}

bool CanProbeOrderedChild(const LogicalPlanNode* child,
                          const LowerContext& lctx) noexcept {
  if (child == nullptr) {
    return false;
  }
  if (!SubtreeContainsJoin(child)) {
    return true;
  }
  if (lctx.merge_explore_budget != nullptr && *lctx.merge_explore_budget > 0) {
    --(*lctx.merge_explore_budget);
    return true;
  }
  return false;
}

bool AggListHasDistinctExpr(
    const std::vector<std::unique_ptr<BoundAggExpr>>& aggs) noexcept {
  for (const auto& a : aggs) {
    if (a != nullptr && a->is_distinct) {
      return true;
    }
  }
  return false;
}

bool IsStreamAggEligible(const LogicalAggregate& agg) noexcept {
  if (agg.group_by.empty() || !agg.grouping_func_args.empty()) {
    return false;
  }
  if (!agg.grouping_sets.empty()) {
    if (agg.grouping_sets.size() != 1 ||
        agg.grouping_sets[0].size() != agg.group_by.size()) {
      return false;
    }
  }

  for (const auto& gb : agg.group_by) {
    if (gb == nullptr || ExprHasVolatileOrSubquery(gb.get())) {
      return false;
    }
    if (gb->kind == BoundExprKind::CONSTANT ||
        gb->kind == BoundExprKind::PARAM) {
      continue;
    }
    if (gb->kind != BoundExprKind::COLUMN_REF ||
        !static_cast<const BoundColumnRefExpr&>(*gb).binding.IsValid()) {
      return false;
    }
  }
  return true;
}

bool IsIndexOrderedScalarType(TypeId id) noexcept {
  switch (id) {
    case TypeId::BOOLEAN:
    case TypeId::INT4:
    case TypeId::INT8:
    case TypeId::FLOAT8:
    case TypeId::NUMERIC:
    case TypeId::TEXT:
    case TypeId::BYTEA:
    case TypeId::DATE:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
    case TypeId::UUID:
      return true;
    default:
      return false;
  }
}

// Returns true if `expr` may raise a runtime SQL error (permitting bare `$n`
// parameters so prepared Generic Plans retain Index-Only MIN/MAX single-seek
// plans).
bool ExprMayFaultAllowingParam(const BoundExpr* expr) noexcept {
  return optimizer_detail::ExprMayRaiseError(expr, /*allow_param=*/true);
}

bool HasUnsafeAggParallelExpr(const LogicalAggregate& agg) {
  for (const auto& gb : agg.group_by) {
    if (CostModel::ExprHasUnsafeParallel(gb.get())) {
      return true;
    }
  }
  for (const auto& a : agg.aggregates) {
    if (a == nullptr) {
      continue;
    }
    for (const auto& arg : a->args) {
      if (CostModel::ExprHasUnsafeParallel(arg.get())) {
        return true;
      }
    }
    if (CostModel::ExprHasUnsafeParallel(a->filter_expr.get())) {
      return true;
    }
  }
  return false;
}

// Rewrites every `BoundColumnRefExpr` in `expr` from leaf binding space into
// full base-table binding space `{base_table_index, table_col_idx}` while
// collecting all referenced base-table column indices into `out_cols`.
// Returns `false` if any column ref cannot be mapped cleanly to `table`.
bool RemapExprToBaseTableCols(
    BoundExpr* expr,
    const ankerl::unordered_dense::map<ColumnBinding, uint32_t>& leaf_binding_to_col,
    uint64_t base_table_index, const TableCatalogEntry& table,
    ankerl::unordered_dense::set<uint32_t>* out_cols) {
  if (expr == nullptr) {
    return true;
  }
  bool ok = true;
  VisitBoundExprMut(*expr, [&](BoundExpr& node) -> VisitControl {
    if (node.kind == BoundExprKind::COLUMN_REF) {
      auto& ref = static_cast<BoundColumnRefExpr&>(node);
      const auto it = leaf_binding_to_col.find(ref.binding);
      if (it == leaf_binding_to_col.end() ||
          it->second >= table.columns.size()) {
        ok = false;
        return VisitControl::STOP;
      }
      const uint32_t col_idx = it->second;
      ref.binding = ColumnBinding{base_table_index, col_idx};
      if (out_cols != nullptr) {
        out_cols->insert(col_idx);
      }
    }
    return VisitControl::CONTINUE;
  });
  return ok;
}

// Collects all base-table column indices referenced by `expr` (already in
// `{base_table_index, table_col_idx}` binding space).
void CollectBaseTableColsFromExpr(const BoundExpr* expr,
                                  uint64_t base_table_index,
                                  ankerl::unordered_dense::set<uint32_t>* out_cols) {
  if (expr == nullptr || out_cols == nullptr) {
    return;
  }
  VisitBoundExpr(*expr, [&](const BoundExpr& node) {
    if (node.kind == BoundExprKind::COLUMN_REF) {
      const auto& ref = static_cast<const BoundColumnRefExpr&>(node);
      if (ref.binding.IsValid() &&
          ref.binding.table_index == base_table_index) {
        out_cols->insert(ref.binding.column_index);
      }
    }
  });
}

// Attempts `Index-Only MIN/MAX` single-seek optimization for ungrouped
// single-aggregate `MIN(col)` / `MAX(col)` queries:
//   `HashAgg(0 group_by, [MIN/MAX]) -> Limit(1) -> [Filter(residual)] ->
//    IndexScan(dir = FORWARD/BACKWARD, exclude_range_col_nulls = true,
//              max_batch_rows = residual ? 0 : 1)`
//
// Safely unwraps pure column-mapping `Projection`/`Subquery` and `Filter`
// layers over either a `LogicalGet` or a single-range `LogicalIndexScan`
// (reconstructing absorbed bounds so Pass 5 index selection on a sibling index
// never blocks `Index-Only MIN/MAX`), enforces multi-column unique `0x00`
// partition safety and strict `VOLATILE` / `MayRaiseRuntimeError`
// disqualification, and returns a physical plan ONLY when strictly cheaper
// than `baseline_cost`.
Result<std::optional<LoweredPlan>> TryOptimizeIndexMinMax(
    const LogicalAggregate& agg, double baseline_cost,
    const LowerContext& lctx) {
  if (!lctx.opt_ctx.config.toggles.enable_indexscan) {
    return std::optional<LoweredPlan>{std::nullopt};
  }
  if (!agg.group_by.empty() || !agg.grouping_func_args.empty() ||
      agg.aggregates.size() != 1 || agg.aggregates[0] == nullptr ||
      agg.children.size() != 1 || agg.children[0] == nullptr) {
    return std::optional<LoweredPlan>{std::nullopt};
  }
  if (!agg.grouping_sets.empty() &&
      !(agg.grouping_sets.size() == 1 && agg.grouping_sets[0].empty())) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  const BoundAggExpr& agg_expr = *agg.aggregates[0];
  if (agg_expr.func == nullptr || agg_expr.filter_expr != nullptr ||
      agg_expr.args.size() != 1 || agg_expr.args[0] == nullptr) {
    return std::optional<LoweredPlan>{std::nullopt};
  }
  const std::string_view fn_name = agg_expr.func->name;
  const bool is_min = (fn_name == "min");
  const bool is_max = (fn_name == "max");
  if (!is_min && !is_max) {
    return std::optional<LoweredPlan>{std::nullopt};
  }
  if (agg_expr.args[0]->kind != BoundExprKind::COLUMN_REF) {
    return std::optional<LoweredPlan>{std::nullopt};
  }
  const auto& target_ref =
      static_cast<const BoundColumnRefExpr&>(*agg_expr.args[0]);
  if (!target_ref.binding.IsValid() ||
      !IsIndexOrderedScalarType(target_ref.return_type.id)) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  // Unwrap pure column-mapping `Subquery` / `Projection` layers and any
  // `Filter` layers above a `LogicalGet` or single-range `LogicalIndexScan`.
  ColumnBinding cur_target = target_ref.binding;
  const LogicalPlanNode* cur = agg.children[0].get();
  std::vector<const BoundExpr*> filter_preds;

  while (cur != nullptr) {
    if (cur->kind == LogicalPlanKind::SUBQUERY) {
      if (!filter_preds.empty() || cur->children.size() != 1 ||
          cur->children[0] == nullptr) {
        return std::optional<LoweredPlan>{std::nullopt};
      }
      const size_t n =
          std::min(cur->bindings.size(), cur->children[0]->bindings.size());
      bool mapped = false;
      for (size_t i = 0; i < n; ++i) {
        if (cur->bindings[i] == cur_target) {
          cur_target = cur->children[0]->bindings[i];
          mapped = cur_target.IsValid();
          break;
        }
      }
      if (!mapped) {
        return std::optional<LoweredPlan>{std::nullopt};
      }
      cur = cur->children[0].get();
      continue;
    }

    if (cur->kind == LogicalPlanKind::PROJECTION) {
      if (!filter_preds.empty() || cur->children.size() != 1 ||
          cur->children[0] == nullptr) {
        return std::optional<LoweredPlan>{std::nullopt};
      }
      const auto& proj = static_cast<const LogicalProjection&>(*cur);
      // Reject if ANY projected expression could raise an error or have side
      // effects so `LIMIT 1` never suppresses errors on later rows.
      for (const auto& e : proj.expressions) {
        if (e != nullptr &&
            (ExprHasVolatileOrSubquery(e.get()) ||
             ExprMayFaultAllowingParam(e.get()))) {
          return std::optional<LoweredPlan>{std::nullopt};
        }
      }
      const size_t n = std::min(proj.bindings.size(), proj.expressions.size());
      bool mapped = false;
      for (size_t i = 0; i < n; ++i) {
        if (proj.bindings[i] == cur_target) {
          const BoundExpr* pe = proj.expressions[i].get();
          if (pe == nullptr || pe->kind != BoundExprKind::COLUMN_REF) {
            return std::optional<LoweredPlan>{std::nullopt};
          }
          cur_target = static_cast<const BoundColumnRefExpr&>(*pe).binding;
          mapped = cur_target.IsValid();
          break;
        }
      }
      if (!mapped) {
        return std::optional<LoweredPlan>{std::nullopt};
      }
      cur = proj.children[0].get();
      continue;
    }

    if (cur->kind == LogicalPlanKind::FILTER) {
      if (cur->children.size() != 1 || cur->children[0] == nullptr) {
        return std::optional<LoweredPlan>{std::nullopt};
      }
      const auto& filt = static_cast<const LogicalFilter&>(*cur);
      if (filt.predicate != nullptr) {
        filter_preds.push_back(filt.predicate.get());
      }
      cur = filt.children[0].get();
      continue;
    }

    if (cur->kind == LogicalPlanKind::GET ||
        cur->kind == LogicalPlanKind::INDEX_SCAN) {
      break;
    }

    return std::optional<LoweredPlan>{std::nullopt};
  }

  if (cur == nullptr) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  std::shared_ptr<const TableCatalogEntry> table;
  uint64_t base_table_index = ColumnBinding::kInvalidTableIndex;
  const std::vector<uint32_t>* leaf_proj_cols = nullptr;
  const LogicalIndexScan* leaf_idx_scan = nullptr;

  if (cur->kind == LogicalPlanKind::GET) {
    const auto& get = static_cast<const LogicalGet&>(*cur);
    table = get.table;
    base_table_index = get.table_index;
    leaf_proj_cols = &get.projected_col_indices;
  } else {
    leaf_idx_scan = static_cast<const LogicalIndexScan*>(cur);
    if (leaf_idx_scan->spec.ranges.size() != 1) {
      // Multi-range `IN` / `OR` scans cannot be collapsed to a single seek.
      return std::optional<LoweredPlan>{std::nullopt};
    }
    table = leaf_idx_scan->table;
    base_table_index = leaf_idx_scan->table_index;
    leaf_proj_cols = &leaf_idx_scan->projected_col_indices;
  }

  if (table == nullptr ||
      base_table_index == ColumnBinding::kInvalidTableIndex ||
      leaf_proj_cols == nullptr) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  // Build leaf binding -> base-table column index map and locate
  // `target_table_col_idx`.
  ankerl::unordered_dense::map<ColumnBinding, uint32_t> leaf_binding_to_col;
  const size_t leaf_n = std::min(cur->bindings.size(), leaf_proj_cols->size());
  leaf_binding_to_col.reserve(leaf_n);
  for (size_t i = 0; i < leaf_n; ++i) {
    if (cur->bindings[i].IsValid()) {
      leaf_binding_to_col.emplace(cur->bindings[i], (*leaf_proj_cols)[i]);
    }
  }
  const auto target_it = leaf_binding_to_col.find(cur_target);
  if (target_it == leaf_binding_to_col.end() ||
      target_it->second >= table->columns.size()) {
    return std::optional<LoweredPlan>{std::nullopt};
  }
  const uint32_t target_table_col_idx = target_it->second;

  // Build unified conjunct list in base-table binding space, reconstructing
  // absorbed single-range predicates when Pass 5 already produced a
  // `LogicalIndexScan`.
  std::vector<std::unique_ptr<BoundExpr>> unified_conjuncts;
  ankerl::unordered_dense::set<uint32_t> needed_cols;
  needed_cols.insert(target_table_col_idx);

  auto make_base_col_ref = [&](uint32_t col_idx) {
    const ColumnDef& col = table->columns[col_idx];
    return std::make_unique<BoundColumnRefExpr>(
        ColumnBinding{base_table_index, col_idx}, col.type, col.name);
  };

  if (leaf_idx_scan != nullptr) {
    const IndexScanRange& rng = leaf_idx_scan->spec.ranges[0];
    std::vector<uint32_t> orig_key_cols;
    if (!leaf_idx_scan->spec.index.has_value()) {
      orig_key_cols = table->pk_col_indices;
    } else {
      orig_key_cols.reserve(leaf_idx_scan->spec.index->key_columns.size());
      for (const IndexColumnDef& kc : leaf_idx_scan->spec.index->key_columns) {
        orig_key_cols.push_back(kc.col_idx);
      }
    }

    for (size_t i = 0; i < rng.eq_prefix_exprs.size(); ++i) {
      if (i >= orig_key_cols.size() || orig_key_cols[i] >= table->columns.size() ||
          rng.eq_prefix_exprs[i] == nullptr) {
        return std::optional<LoweredPlan>{std::nullopt};
      }
      if (ExprHasVolatileOrSubquery(rng.eq_prefix_exprs[i].get()) ||
          ExprMayFaultAllowingParam(rng.eq_prefix_exprs[i].get())) {
        return std::optional<LoweredPlan>{std::nullopt};
      }
      needed_cols.insert(orig_key_cols[i]);
      unified_conjuncts.push_back(std::make_unique<BoundBinaryExpr>(
          BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
          make_base_col_ref(orig_key_cols[i]),
          rng.eq_prefix_exprs[i]->Clone()));
    }

    const size_t rpos = rng.eq_prefix_exprs.size();
    if (rng.range_low.has_value()) {
      if (rpos >= orig_key_cols.size() ||
          orig_key_cols[rpos] >= table->columns.size() ||
          rng.range_low->expr == nullptr) {
        return std::optional<LoweredPlan>{std::nullopt};
      }
      if (ExprHasVolatileOrSubquery(rng.range_low->expr.get()) ||
          ExprMayFaultAllowingParam(rng.range_low->expr.get())) {
        return std::optional<LoweredPlan>{std::nullopt};
      }
      needed_cols.insert(orig_key_cols[rpos]);
      unified_conjuncts.push_back(std::make_unique<BoundBinaryExpr>(
          rng.range_low->inclusive ? BinaryOp::GTE : BinaryOp::GT,
          LogicalType{TypeId::BOOLEAN}, make_base_col_ref(orig_key_cols[rpos]),
          rng.range_low->expr->Clone()));
    }
    if (rng.range_high.has_value()) {
      if (rpos >= orig_key_cols.size() ||
          orig_key_cols[rpos] >= table->columns.size() ||
          rng.range_high->expr == nullptr) {
        return std::optional<LoweredPlan>{std::nullopt};
      }
      if (ExprHasVolatileOrSubquery(rng.range_high->expr.get()) ||
          ExprMayFaultAllowingParam(rng.range_high->expr.get())) {
        return std::optional<LoweredPlan>{std::nullopt};
      }
      needed_cols.insert(orig_key_cols[rpos]);
      unified_conjuncts.push_back(std::make_unique<BoundBinaryExpr>(
          rng.range_high->inclusive ? BinaryOp::LTE : BinaryOp::LT,
          LogicalType{TypeId::BOOLEAN}, make_base_col_ref(orig_key_cols[rpos]),
          rng.range_high->expr->Clone()));
    }
    if (!rng.range_low.has_value() && !rng.range_high.has_value() &&
        rng.exclude_range_col_nulls && rpos < orig_key_cols.size() &&
        orig_key_cols[rpos] < table->columns.size()) {
      needed_cols.insert(orig_key_cols[rpos]);
      unified_conjuncts.push_back(std::make_unique<BoundNullTestExpr>(
          NullTestOp::IS_NOT_NULL, make_base_col_ref(orig_key_cols[rpos])));
    }
  }

  for (const BoundExpr* pred : filter_preds) {
    std::vector<std::unique_ptr<BoundExpr>> parts;
    FlattenAndConjuncts(pred->Clone(), &parts);
    for (auto& c : parts) {
      if (c == nullptr) {
        continue;
      }
      if (ExprHasVolatileOrSubquery(c.get()) ||
          ExprMayFaultAllowingParam(c.get())) {
        return std::optional<LoweredPlan>{std::nullopt};
      }
      if (!RemapExprToBaseTableCols(c.get(), leaf_binding_to_col,
                                    base_table_index, *table, &needed_cols)) {
        return std::optional<LoweredPlan>{std::nullopt};
      }
      unified_conjuncts.push_back(std::move(c));
    }
  }

  // Build synthetic `LogicalGet` carrying all columns needed by `target` and
  // `unified_conjuncts` so `BuildIndexCandidateForOrder` can match any index.
  std::vector<uint32_t> synth_cols(needed_cols.begin(), needed_cols.end());
  std::sort(synth_cols.begin(), synth_cols.end());
  std::vector<ColumnSchema> synth_schema;
  synth_schema.reserve(synth_cols.size());
  for (uint32_t col_idx : synth_cols) {
    synth_schema.push_back(
        ColumnSchema{table->columns[col_idx].name, table->columns[col_idx].type});
  }
  LogicalGet synth_get(table, synth_cols, synth_schema, base_table_index);
  std::unique_ptr<BoundExpr> combined_pred =
      CombineAndConjuncts(std::move(unified_conjuncts));

  // Enumerate explicit PK + all snapshot-visible secondary indexes.
  std::vector<std::optional<IndexCatalogEntry>> candidates;
  if (!table->has_hidden_rowid && !table->pk_col_indices.empty()) {
    candidates.push_back(std::nullopt);
  }
  for (const IndexCatalogEntry& idx : table->indexes) {
    if (idx.created_commit_ts > lctx.opt_ctx.snapshot_read_ts) {
      continue;
    }
    candidates.push_back(idx);
  }

  const CostParameters& cost_params = lctx.opt_ctx.config.cost;
  const SelectivityConfig sel_cfg = SelectivityConfigFrom(lctx.opt_ctx);

  double best_cost = baseline_cost;
  std::unique_ptr<PhysicalPlanNode> best_node;

  for (const std::optional<IndexCatalogEntry>& idx_opt : candidates) {
    auto cand = BuildIndexCandidateForOrder(
        synth_get, combined_pred.get(), idx_opt, ScanDirection::FORWARD,
        std::nullopt, lctx.opt_ctx.catalog, cost_params, sel_cfg);
    if (!cand.has_value() || cand->spec.ranges.size() != 1) {
      continue;
    }

    IndexScanRange& rng = cand->spec.ranges[0];
    const size_t eq_len = rng.eq_prefix_exprs.size();

    struct KeyMeta {
      uint32_t col_idx = 0;
      bool is_desc = false;
    };
    std::vector<KeyMeta> key_cols;
    if (!idx_opt.has_value()) {
      key_cols.reserve(table->pk_col_indices.size());
      for (uint32_t pk_c : table->pk_col_indices) {
        key_cols.push_back(KeyMeta{pk_c, /*is_desc=*/false});
      }
    } else {
      key_cols.reserve(idx_opt->key_columns.size());
      for (const IndexColumnDef& kc : idx_opt->key_columns) {
        key_cols.push_back(KeyMeta{kc.col_idx, kc.is_desc});
      }
    }

    // Check whether `target_table_col_idx` is either:
    //   (a) the leading unconstrained range column `key_cols[eq_len]`, OR
    //   (b) already fixed to a single equality constant in `key_cols[0..eq_len-1]`.
    bool target_in_eq_prefix = false;
    for (size_t i = 0; i < eq_len && i < key_cols.size(); ++i) {
      if (key_cols[i].col_idx == target_table_col_idx) {
        target_in_eq_prefix = true;
        break;
      }
    }
    const bool target_is_range_col =
        !target_in_eq_prefix && (eq_len < key_cols.size()) &&
        (key_cols[eq_len].col_idx == target_table_col_idx);

    if (!target_is_range_col && !target_in_eq_prefix) {
      continue;
    }

    if (target_is_range_col) {
      // Multi-column unique index safety: skipping the `0x00` NULL partition is
      // ONLY sound when every trailing key column `k > eq_len` is catalog
      // `NOT NULL` (otherwise a row with extreme `target` and `trailing IS NULL`
      // lives in `0x00` and would be missed!).
      if (idx_opt.has_value() && idx_opt->is_unique && key_cols.size() > 1) {
        bool trailing_all_not_null = true;
        for (size_t k = eq_len + 1; k < key_cols.size(); ++k) {
          const uint32_t cidx = key_cols[k].col_idx;
          if (cidx >= table->columns.size() || table->columns[cidx].nullable) {
            trailing_all_not_null = false;
            break;
          }
        }
        if (!trailing_all_not_null) {
          continue;
        }
      }

      const bool col_is_desc = key_cols[eq_len].is_desc;
      cand->spec.scan_direction =
          (is_max ^ col_is_desc) ? ScanDirection::BACKWARD
                                 : ScanDirection::FORWARD;

      if (cand->spec.index.has_value() && !rng.is_point_lookup) {
        rng.exclude_range_col_nulls = true;
        if (idx_opt->is_unique && key_cols.size() == 1) {
          cand->spec.unique_nulls_first = false;
        }
      }
    }

    // Narrow projected columns strictly to `target_table_col_idx` plus any
    // columns referenced by `cand->residual_predicate`, then recompute
    // `is_covering` so secondary covering indexes avoid base-table lookups!
    ankerl::unordered_dense::set<uint32_t> final_col_set;
    final_col_set.insert(target_table_col_idx);
    if (cand->residual_predicate != nullptr) {
      CollectBaseTableColsFromExpr(cand->residual_predicate.get(),
                                   base_table_index, &final_col_set);
    }
    std::vector<uint32_t> final_cols(final_col_set.begin(), final_col_set.end());
    std::sort(final_cols.begin(), final_cols.end());

    std::vector<ColumnSchema> final_schema;
    std::vector<ColumnBinding> final_bindings;
    final_schema.reserve(final_cols.size());
    final_bindings.reserve(final_cols.size());
    for (uint32_t col_idx : final_cols) {
      final_schema.push_back(ColumnSchema{table->columns[col_idx].name,
                                          table->columns[col_idx].type});
      final_bindings.push_back(ColumnBinding{base_table_index, col_idx});
    }
    cand->spec.is_covering =
        optimizer_detail::ComputeIsCovering(*table, cand->spec, final_cols);

    const SlotMap empty_slots;
    auto phys_spec_res = LowerIndexScanSpec(cand->spec, empty_slots, lctx);
    if (!phys_spec_res.ok()) {
      return phys_spec_res.status();
    }

    const bool has_residual = (cand->residual_predicate != nullptr);
    auto scan_node = std::make_unique<PhysicalIndexScanNode>(
        table, std::move(phys_spec_res).value(), final_cols, final_schema,
        /*batch_rows_hint=*/has_residual ? 0u : 1u);
    scan_node->preserve_order = true;
    AnnotateNodeCost(scan_node.get(), lctx);

    auto cand_slots_res = BuildSlotMap(final_bindings, "IndexMinMaxScan");
    if (!cand_slots_res.ok()) {
      return cand_slots_res.status();
    }
    const SlotMap& cand_slots = cand_slots_res.value();

    std::unique_ptr<PhysicalPlanNode> limit_input = std::move(scan_node);
    if (has_residual) {
      auto res_pred = LowerBoundExprToPhysical(cand->residual_predicate.get(),
                                               cand_slots, lctx);
      if (!res_pred.ok()) {
        return res_pred.status();
      }
      auto filter_node = std::make_unique<PhysicalFilterNode>(
          std::move(res_pred).value(), final_schema, std::move(limit_input));
      AnnotateNodeCost(filter_node.get(), lctx);
      limit_input = std::move(filter_node);
    }

    auto limit_node = std::make_unique<PhysicalLimitNode>(
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt8(1)), nullptr,
        std::move(limit_input));
    AnnotateNodeCost(limit_node.get(), lctx);

    // Build single-row `PhysicalHashAggNode` evaluating `MIN/MAX(target)` over
    // the at-most-1 row emitted by `Limit(1)` (returns `[NULL]` on 0 rows).
    auto cloned_agg = agg_expr.CloneAgg();
    cloned_agg->args[0] = make_base_col_ref(target_table_col_idx);
    auto phys_agg_res = LowerAggSpec(*cloned_agg, cand_slots, lctx);
    if (!phys_agg_res.ok()) {
      return phys_agg_res.status();
    }
    std::vector<PhysicalAggSpec> phys_aggs;
    phys_aggs.push_back(std::move(phys_agg_res).value());

    auto agg_node = std::make_unique<PhysicalHashAggNode>(
        std::vector<std::unique_ptr<PhysicalExpr>>{}, std::move(phys_aggs),
        agg.schema, std::move(limit_node), agg.grouping_sets,
        agg.grouping_func_args);
    AnnotateNodeCost(agg_node.get(), lctx, LookupLogicalProps(agg, lctx));

    if (agg_node->estimated_cost < best_cost) {
      best_cost = agg_node->estimated_cost;
      best_node = std::move(agg_node);
    }
  }

  if (best_node == nullptr) {
    return std::optional<LoweredPlan>{std::nullopt};
  }
  return std::optional<LoweredPlan>{
      LoweredPlan{std::move(best_node), PhysicalProperties{}}};
}

}  // namespace

// Competes `PhysicalHashAggNode` (unordered, parallel-eligible) against
// zero-breaker `PhysicalStreamAggNode` (already-ordered baseline child, probed
// ordered child via index scan, or `StreamAgg(Sort(baseline))` when `HashAgg`
// spills or `required_order` aligns with `group_by`). Picks the strictly
// cheapest effective cost (tie-breaking toward `HashAgg` on exact equality).
Result<LoweredPlan> OptimizeAggregateNode(
    const LogicalAggregate& agg, const OrderSpec& required_order,
    std::optional<double> enclosing_limit_rows, const LowerContext& lctx) {
  // Detect zero-column-consuming aggregates (e.g. `SELECT COUNT(*) FROM t
  // WHERE a = 1 OR b = 2`) so leaf lowering can price and emit zero-column
  // covering / `MultiIndexScan` plans without fetching base-table rows.
  bool child_zero_cols = false;
  if (agg.group_by.empty() && agg.children.size() == 1 &&
      agg.children[0] != nullptr) {
    ankerl::unordered_dense::set<ColumnBinding> agg_refs;
    for (const auto& a : agg.aggregates) {
      CollectReferencedBindings(a.get(), &agg_refs);
    }
    bool refs_child = false;
    for (const ColumnBinding& b : agg.children[0]->bindings) {
      if (agg_refs.contains(b)) {
        refs_child = true;
        break;
      }
    }
    child_zero_cols = !refs_child;
  }

  auto baseline_res =
      LowerSingleChild(agg, "LogicalAggregate", OrderSpec{}, std::nullopt, lctx,
                       child_zero_cols);
  if (!baseline_res.ok()) {
    return baseline_res.status();
  }

  auto slots_res = BuildSlotMap(agg.children[0]->bindings, "LogicalAggregate");
  if (!slots_res.ok()) {
    return slots_res.status();
  }
  const SlotMap& child_slots = slots_res.value();

  auto resolve_gb_and_aggs =
      [&]() -> Result<std::pair<std::vector<std::unique_ptr<PhysicalExpr>>,
                                std::vector<PhysicalAggSpec>>> {
    auto gb_res = LowerBoundExprListToPhysical(agg.group_by, child_slots, lctx);
    if (!gb_res.ok()) {
      return gb_res.status();
    }
    auto aggs_res = LowerAggSpecList(agg.aggregates, child_slots, lctx);
    if (!aggs_res.ok()) {
      return aggs_res.status();
    }
    return std::make_pair(std::move(gb_res).value(),
                          std::move(aggs_res).value());
  };

  auto base_exprs_res = resolve_gb_and_aggs();
  if (!base_exprs_res.ok()) {
    return base_exprs_res.status();
  }

  PhysicalProperties baseline_props = std::move(baseline_res.value().props);
  auto hash_agg = std::make_unique<PhysicalHashAggNode>(
      std::move(base_exprs_res.value().first),
      std::move(base_exprs_res.value().second), agg.schema,
      std::move(baseline_res.value().node), agg.grouping_sets,
      agg.grouping_func_args);
  AnnotateNodeCost(hash_agg.get(), lctx, LookupLogicalProps(agg, lctx));

  const CostParameters& cost_params = lctx.opt_ctx.config.cost;
  const OptimizerToggles& toggles = lctx.opt_ctx.config.toggles;
  auto seqscan_penalty = [&](const PhysicalPlanNode* node) noexcept -> double {
    if (toggles.enable_seqscan || node == nullptr) {
      return 0.0;
    }
    return static_cast<double>(CountPhysicalSeqScans(node)) *
           cost_params.disable_cost;
  };
  const double base_seq_penalty = seqscan_penalty(hash_agg->children[0].get());

  // Ungrouped single `MIN(col)` / `MAX(col)`: compete `Index-Only MIN/MAX`
  // single-seek (`Limit(1) -> IndexScan`) against baseline `HashAgg`
  // (including `enable_seqscan = off` penalty on baseline `SeqScan` leaves).
  if (agg.group_by.empty()) {
    auto minmax_res = TryOptimizeIndexMinMax(
        agg, hash_agg->estimated_cost + base_seq_penalty, lctx);
    if (!minmax_res.ok()) {
      return minmax_res.status();
    }
    if (minmax_res.value().has_value()) {
      return std::move(*minmax_res.value());
    }
    return LoweredPlan{std::move(hash_agg), PhysicalProperties{}};
  }

  if (!IsStreamAggEligible(agg)) {
    return LoweredPlan{std::move(hash_agg), PhysicalProperties{}};
  }

  const PhysicalPlanNode& base_ch = *hash_agg->children[0];
  const CostEstimate base_ch_est{base_ch.estimated_rows, base_ch.estimated_cost,
                                 base_ch.estimated_startup_cost};
  const double out_width =
      (hash_agg->estimated_row_width_bytes > 0.0)
          ? hash_agg->estimated_row_width_bytes
          : CostModel::EstimateSchemaRowWidthBytes(
                hash_agg->schema,
                CostModel::ResolvePhysicalColumnSources(*hash_agg,
                                                        lctx.opt_ctx));

  double best_cost =
      ComputeEffectiveOrderedCost(*hash_agg, required_order.Empty(),
                                  enclosing_limit_rows, lctx) +
      base_seq_penalty;

  enum class AggWinner : uint8_t {
    HASH_AGG = 0,
    STREAM_ON_BASELINE = 1,
    STREAM_ON_PROBED = 2,
    STREAM_ON_SORT_BASELINE = 3,
  };
  AggWinner winner = AggWinner::HASH_AGG;
  PhysicalProperties winner_props;
  std::unique_ptr<PhysicalPlanNode> probed_stream_node;
  std::vector<BoundOrderByItem> winning_sort_items;

  // Candidate 1: `PhysicalStreamAggNode` directly over `baseline_child` when
  // already ordered by a permutation of `group_by`.
  const bool base_gb_ordered =
      GroupByOrderSatisfied(baseline_props, agg.group_by);
  PhysicalProperties base_sa_props;
  if (base_gb_ordered) {
    base_sa_props = PropagateStreamAggProperties(baseline_props, agg);
    const CostEstimate sa_est = CostModel::EstimateStreamAggCost(
        base_ch_est, hash_agg->estimated_rows, cost_params);
    const bool satisfies_req =
        required_order.Empty() || OrderSatisfies(base_sa_props, required_order);
    const double sa_cost =
        ComputeEffectiveCandidateCost(sa_est, out_width,
                                      /*parallel_eligible=*/false,
                                      satisfies_req, enclosing_limit_rows,
                                      lctx) +
        base_seq_penalty;
    if (sa_cost < best_cost) {
      best_cost = sa_cost;
      winner = AggWinner::STREAM_ON_BASELINE;
      winner_props = base_sa_props;
    }
  }

  // Candidate 2: Probe an ordered child (e.g. covering / backward IndexScan)
  // when `enable_indexscan` is ON and `baseline_child` does not already
  // satisfy both `group_by` and `required_order` (or `enable_seqscan` is OFF
  // and baseline contains a `SeqScan`).
  const OrderSpec child_req = BuildGroupByRequiredOrder(agg, required_order);
  const bool base_already_satisfies_both =
      base_gb_ordered &&
      (required_order.Empty() ||
       OrderSatisfies(base_sa_props, required_order)) &&
      base_seq_penalty == 0.0;
  if (!child_req.Empty() && !base_already_satisfies_both &&
      toggles.enable_indexscan) {
    // Under an enclosing `LIMIT K` on output groups, estimate the expected
    // child input rows needed to produce `K` groups so leaf index scans price
    // streaming early-stop accurately.
    std::optional<double> est_child_fetch;
    if (enclosing_limit_rows.has_value() && hash_agg->estimated_rows > 0.0 &&
        base_ch_est.rows > 0.0) {
      const double frac = std::clamp(
          *enclosing_limit_rows / hash_agg->estimated_rows, 0.0, 1.0);
      est_child_fetch = std::max(1.0, base_ch_est.rows * frac);
    }

    const planner_detail::OrderProbeKey probe_key{
        agg.children[0].get(), child_req, est_child_fetch.value_or(-1.0)};
    const bool probe_cached_failed =
        (lctx.failed_order_probes != nullptr &&
         lctx.failed_order_probes->contains(probe_key));

    if (!probe_cached_failed &&
        CanProbeOrderedChild(agg.children[0].get(), lctx)) {
      auto probed_res = LowerLogicalNode(*agg.children[0], child_req,
                                         est_child_fetch, lctx);
      if (!probed_res.ok()) {
        return probed_res.status();
      }
      if (GroupByOrderSatisfied(probed_res.value().props, agg.group_by)) {
        auto sa_exprs_res = resolve_gb_and_aggs();
        if (!sa_exprs_res.ok()) {
          return sa_exprs_res.status();
        }
        auto sa_node = std::make_unique<PhysicalStreamAggNode>(
            std::move(sa_exprs_res.value().first),
            std::move(sa_exprs_res.value().second), agg.schema,
            std::move(probed_res.value().node));
        AnnotateNodeCost(sa_node.get(), lctx, LookupLogicalProps(agg, lctx));

        PhysicalProperties sa_props =
            PropagateStreamAggProperties(probed_res.value().props, agg);
        const bool satisfies_req =
            required_order.Empty() || OrderSatisfies(sa_props, required_order);
        const double sa_cost =
            ComputeEffectiveOrderedCost(*sa_node, satisfies_req,
                                        enclosing_limit_rows, lctx) +
            seqscan_penalty(sa_node->children[0].get());
        if (sa_cost < best_cost) {
          best_cost = sa_cost;
          winner = AggWinner::STREAM_ON_PROBED;
          winner_props = std::move(sa_props);
          probed_stream_node = std::move(sa_node);
        }
      } else if (lctx.failed_order_probes != nullptr &&
                 !OrderSatisfies(probed_res.value().props, child_req)) {
        lctx.failed_order_probes->emplace(probe_key);
      }
    }
  }

  // Candidate 3: `PhysicalStreamAggNode(PhysicalSortNode(baseline_child))`
  // evaluated ONLY when `HashAgg` spills under `work_mem` OR `!required_order`
  // aligns with `group_by` (allowing one Sort to serve both grouping and the
  // parent `ORDER BY`!).
  if (!child_req.Empty() && !base_already_satisfies_both) {
    bool hash_agg_spilled = false;
    if (lctx.opt_ctx.config.work_mem_bytes > 0) {
      const double ch_width =
          (base_ch.estimated_row_width_bytes > 0.0)
              ? base_ch.estimated_row_width_bytes
              : CostModel::EstimateSchemaRowWidthBytes(
                    base_ch.schema,
                    CostModel::ResolvePhysicalColumnSources(base_ch,
                                                            lctx.opt_ctx));
      const bool ch_par =
          !HasUnsafeAggParallelExpr(agg) &&
          CostModel::PhysicalSubtreeHasParallelSource(base_ch, &lctx.opt_ctx);
      const CostEstimate no_spill_est = CostModel::EstimateHashAggCost(
          base_ch_est, hash_agg->estimated_rows, /*set_count=*/1,
          AggListHasDistinctExpr(agg.aggregates), out_width, ch_width,
          /*work_mem_bytes=*/0, lctx.opt_ctx.config.max_parallel_workers, ch_par,
          cost_params);
      hash_agg_spilled = (hash_agg->estimated_cost > no_spill_est.cost + 1e-6);
    }

    if (hash_agg_spilled || !required_order.Empty()) {
      // Build logical `ORDER BY` items from `child_req` aligned with
      // `required_order` prefix.
      const auto& ch_bindings = agg.children[0]->bindings;
      const auto& ch_schema = agg.children[0]->schema;
      std::vector<BoundOrderByItem> logical_sort_items;
      logical_sort_items.reserve(child_req.keys.size());
      bool all_resolvable = true;
      for (const OrderKey& k : child_req.keys) {
        const auto it = child_slots.find(k.binding);
        if (it == child_slots.end() || it->second >= ch_schema.size()) {
          all_resolvable = false;
          break;
        }
        const uint32_t slot = it->second;
        logical_sort_items.push_back(BoundOrderByItem{
            std::make_unique<BoundColumnRefExpr>(
                ch_bindings[slot], ch_schema[slot].type, ch_schema[slot].name),
            k.is_desc, k.nulls_first});
      }

      if (all_resolvable && !logical_sort_items.empty()) {
        const PhysicalProperties sorted_props =
            DeriveSortProperties(baseline_props, logical_sort_items);
        const PhysicalProperties sa_props =
            PropagateStreamAggProperties(sorted_props, agg);
        const bool satisfies_req =
            required_order.Empty() || OrderSatisfies(sa_props, required_order);

        if (hash_agg_spilled || satisfies_req) {
          const double ch_width =
              (base_ch.estimated_row_width_bytes > 0.0)
                  ? base_ch.estimated_row_width_bytes
                  : CostModel::EstimateSchemaRowWidthBytes(
                        base_ch.schema,
                        CostModel::ResolvePhysicalColumnSources(base_ch,
                                                                lctx.opt_ctx));
          const bool ch_par = CostModel::PhysicalSubtreeHasParallelSource(
              base_ch, &lctx.opt_ctx);
          const CostEstimate sort_est = CostModel::EstimateSortCost(
              base_ch_est, cost_params, ch_width,
              lctx.opt_ctx.config.work_mem_bytes,
              lctx.opt_ctx.config.max_parallel_workers, ch_par);
          const CostEstimate sa_est = CostModel::EstimateStreamAggCost(
              sort_est, hash_agg->estimated_rows, cost_params);
          const double sa_cost =
              ComputeEffectiveCandidateCost(sa_est, out_width,
                                            /*parallel_eligible=*/false,
                                            satisfies_req, enclosing_limit_rows,
                                            lctx) +
              base_seq_penalty;
          if (sa_cost < best_cost) {
            best_cost = sa_cost;
            winner = AggWinner::STREAM_ON_SORT_BASELINE;
            winner_props = sa_props;
            winning_sort_items = std::move(logical_sort_items);
          }
        }
      }
    }
  }

  switch (winner) {
    case AggWinner::HASH_AGG:
      return LoweredPlan{std::move(hash_agg), PhysicalProperties{}};

    case AggWinner::STREAM_ON_BASELINE: {
      MarkSubtreePreserveOrder(hash_agg->children[0].get());
      auto sa_node = std::make_unique<PhysicalStreamAggNode>(
          std::move(hash_agg->group_by), std::move(hash_agg->aggregates),
          hash_agg->schema, std::move(hash_agg->children[0]));
      AnnotateNodeCost(sa_node.get(), lctx, LookupLogicalProps(agg, lctx));
      return LoweredPlan{std::move(sa_node), std::move(winner_props)};
    }

    case AggWinner::STREAM_ON_PROBED:
      return LoweredPlan{std::move(probed_stream_node),
                         std::move(winner_props)};

    case AggWinner::STREAM_ON_SORT_BASELINE: {
      auto sort_items_res =
          LowerOrderByItems(winning_sort_items, child_slots, lctx);
      if (!sort_items_res.ok()) {
        return sort_items_res.status();
      }
      auto sort_node = std::make_unique<PhysicalSortNode>(
          std::move(sort_items_res).value(), std::move(hash_agg->children[0]));
      AnnotateNodeCost(sort_node.get(), lctx);

      auto sa_node = std::make_unique<PhysicalStreamAggNode>(
          std::move(hash_agg->group_by), std::move(hash_agg->aggregates),
          hash_agg->schema, std::move(sort_node));
      AnnotateNodeCost(sa_node.get(), lctx, LookupLogicalProps(agg, lctx));
      return LoweredPlan{std::move(sa_node), std::move(winner_props)};
    }
  }
  return LoweredPlan{std::move(hash_agg), PhysicalProperties{}};
}

// Competes `PhysicalDistinctNode` (unordered hash deduplication) against
// zero-breaker `PhysicalSortedDistinctNode` (already-ordered baseline child,
// probed ordered child, or `SortedDistinct(Sort(baseline))` when `Distinct`
// spills or `required_order` aligns with `dist.bindings`).
Result<LoweredPlan> OptimizeDistinctNode(
    const LogicalDistinct& dist, const OrderSpec& required_order,
    std::optional<double> enclosing_limit_rows, const LowerContext& lctx) {
  auto baseline_res =
      LowerSingleChild(dist, "LogicalDistinct", OrderSpec{}, std::nullopt,
                       lctx);
  if (!baseline_res.ok()) {
    return baseline_res.status();
  }

  PhysicalProperties baseline_props = std::move(baseline_res.value().props);
  auto hash_dist = std::make_unique<PhysicalDistinctNode>(
      std::move(baseline_res.value().node));
  AnnotateNodeCost(hash_dist.get(), lctx, LookupLogicalProps(dist, lctx));

  const CostParameters& cost_params = lctx.opt_ctx.config.cost;
  const OptimizerToggles& toggles = lctx.opt_ctx.config.toggles;
  auto seqscan_penalty = [&](const PhysicalPlanNode* node) noexcept -> double {
    if (toggles.enable_seqscan || node == nullptr) {
      return 0.0;
    }
    return static_cast<double>(CountPhysicalSeqScans(node)) *
           cost_params.disable_cost;
  };
  const double base_seq_penalty = seqscan_penalty(hash_dist->children[0].get());

  const PhysicalPlanNode& base_ch = *hash_dist->children[0];
  const CostEstimate base_ch_est{base_ch.estimated_rows, base_ch.estimated_cost,
                                 base_ch.estimated_startup_cost};
  const double row_width =
      (hash_dist->estimated_row_width_bytes > 0.0)
          ? hash_dist->estimated_row_width_bytes
          : CostModel::EstimateSchemaRowWidthBytes(
                hash_dist->schema,
                CostModel::ResolvePhysicalColumnSources(*hash_dist,
                                                        lctx.opt_ctx));

  double best_cost =
      ComputeEffectiveOrderedCost(*hash_dist, required_order.Empty(),
                                  enclosing_limit_rows, lctx) +
      base_seq_penalty;

  enum class DistinctWinner : uint8_t {
    HASH_DISTINCT = 0,
    SORTED_ON_BASELINE = 1,
    SORTED_ON_PROBED = 2,
    SORTED_ON_SORT_BASELINE = 3,
  };
  DistinctWinner winner = DistinctWinner::HASH_DISTINCT;
  PhysicalProperties winner_props;
  std::unique_ptr<PhysicalPlanNode> probed_sd_node;
  std::vector<BoundOrderByItem> winning_sort_items;

  // Candidate 1: `PhysicalSortedDistinctNode` directly over `baseline_child`.
  const bool base_dist_ordered =
      DistinctOrderSatisfied(baseline_props, dist.bindings);
  if (base_dist_ordered) {
    const PhysicalProperties sd_props =
        PropagateSortedDistinctProperties(baseline_props);
    const CostEstimate sd_est = CostModel::EstimateSortedDistinctCost(
        base_ch_est, hash_dist->estimated_rows, cost_params);
    const bool satisfies_req =
        required_order.Empty() || OrderSatisfies(sd_props, required_order);
    const double sd_cost =
        ComputeEffectiveCandidateCost(sd_est, row_width,
                                      /*parallel_eligible=*/false,
                                      satisfies_req, enclosing_limit_rows,
                                      lctx) +
        base_seq_penalty;
    if (sd_cost < best_cost) {
      best_cost = sd_cost;
      winner = DistinctWinner::SORTED_ON_BASELINE;
      winner_props = sd_props;
    }
  }

  // Candidate 2: Probe an ordered child (e.g. covering / backward IndexScan).
  const OrderSpec child_req =
      BuildDistinctRequiredOrder(dist.bindings, required_order);
  const bool base_already_satisfies_both =
      base_dist_ordered &&
      (required_order.Empty() ||
       OrderSatisfies(baseline_props, required_order)) &&
      base_seq_penalty == 0.0;
  if (!child_req.Empty() && !base_already_satisfies_both &&
      toggles.enable_indexscan) {
    std::optional<double> est_child_fetch;
    if (enclosing_limit_rows.has_value() && hash_dist->estimated_rows > 0.0 &&
        base_ch_est.rows > 0.0) {
      const double frac = std::clamp(
          *enclosing_limit_rows / hash_dist->estimated_rows, 0.0, 1.0);
      est_child_fetch = std::max(1.0, base_ch_est.rows * frac);
    }

    const planner_detail::OrderProbeKey probe_key{
        dist.children[0].get(), child_req, est_child_fetch.value_or(-1.0)};
    const bool probe_cached_failed =
        (lctx.failed_order_probes != nullptr &&
         lctx.failed_order_probes->contains(probe_key));

    if (!probe_cached_failed &&
        CanProbeOrderedChild(dist.children[0].get(), lctx)) {
      auto probed_res = LowerLogicalNode(*dist.children[0], child_req,
                                         est_child_fetch, lctx);
      if (!probed_res.ok()) {
        return probed_res.status();
      }
      if (DistinctOrderSatisfied(probed_res.value().props, dist.bindings)) {
        auto sd_node = std::make_unique<PhysicalSortedDistinctNode>(
            std::move(probed_res.value().node));
        AnnotateNodeCost(sd_node.get(), lctx, LookupLogicalProps(dist, lctx));

        PhysicalProperties sd_props =
            PropagateSortedDistinctProperties(probed_res.value().props);
        const bool satisfies_req =
            required_order.Empty() || OrderSatisfies(sd_props, required_order);
        const double sd_cost =
            ComputeEffectiveOrderedCost(*sd_node, satisfies_req,
                                        enclosing_limit_rows, lctx) +
            seqscan_penalty(sd_node->children[0].get());
        if (sd_cost < best_cost) {
          best_cost = sd_cost;
          winner = DistinctWinner::SORTED_ON_PROBED;
          winner_props = std::move(sd_props);
          probed_sd_node = std::move(sd_node);
        }
      } else if (lctx.failed_order_probes != nullptr &&
                 !OrderSatisfies(probed_res.value().props, child_req)) {
        lctx.failed_order_probes->emplace(probe_key);
      }
    }
  }

  // Candidate 3: `PhysicalSortedDistinctNode(PhysicalSortNode(baseline))` when
  // `Distinct` spills under `work_mem` OR `!required_order.Empty()`.
  if (!child_req.Empty() && !base_already_satisfies_both) {
    bool hash_dist_spilled = false;
    if (lctx.opt_ctx.config.work_mem_bytes > 0) {
      const bool ch_par = CostModel::PhysicalSubtreeHasParallelSource(
          base_ch, &lctx.opt_ctx);
      const CostEstimate no_spill_est = CostModel::EstimateDistinctCost(
          base_ch_est, hash_dist->estimated_rows, row_width,
          /*work_mem_bytes=*/0, lctx.opt_ctx.config.max_parallel_workers, ch_par,
          cost_params);
      hash_dist_spilled =
          (hash_dist->estimated_cost > no_spill_est.cost + 1e-6);
    }

    if (hash_dist_spilled || !required_order.Empty()) {
      auto slots_res = BuildSlotMap(dist.children[0]->bindings,
                                    "LogicalDistinct");
      if (!slots_res.ok()) {
        return slots_res.status();
      }
      const SlotMap& child_slots = slots_res.value();
      const auto& ch_bindings = dist.children[0]->bindings;
      const auto& ch_schema = dist.children[0]->schema;

      std::vector<BoundOrderByItem> logical_sort_items;
      logical_sort_items.reserve(child_req.keys.size());
      bool all_resolvable = true;
      for (const OrderKey& k : child_req.keys) {
        const auto it = child_slots.find(k.binding);
        if (it == child_slots.end() || it->second >= ch_schema.size()) {
          all_resolvable = false;
          break;
        }
        const uint32_t slot = it->second;
        logical_sort_items.push_back(BoundOrderByItem{
            std::make_unique<BoundColumnRefExpr>(
                ch_bindings[slot], ch_schema[slot].type, ch_schema[slot].name),
            k.is_desc, k.nulls_first});
      }

      if (all_resolvable && !logical_sort_items.empty()) {
        const PhysicalProperties sd_props =
            DeriveSortProperties(baseline_props, logical_sort_items);
        const bool satisfies_req =
            required_order.Empty() || OrderSatisfies(sd_props, required_order);

        if (hash_dist_spilled || satisfies_req) {
          const bool ch_par = CostModel::PhysicalSubtreeHasParallelSource(
              base_ch, &lctx.opt_ctx);
          const CostEstimate sort_est = CostModel::EstimateSortCost(
              base_ch_est, cost_params, row_width,
              lctx.opt_ctx.config.work_mem_bytes,
              lctx.opt_ctx.config.max_parallel_workers, ch_par);
          const CostEstimate sd_est = CostModel::EstimateSortedDistinctCost(
              sort_est, hash_dist->estimated_rows, cost_params);
          const double sd_cost =
              ComputeEffectiveCandidateCost(sd_est, row_width,
                                            /*parallel_eligible=*/false,
                                            satisfies_req, enclosing_limit_rows,
                                            lctx) +
              base_seq_penalty;
          if (sd_cost < best_cost) {
            best_cost = sd_cost;
            winner = DistinctWinner::SORTED_ON_SORT_BASELINE;
            winner_props = sd_props;
            winning_sort_items = std::move(logical_sort_items);
          }
        }
      }
    }
  }

  switch (winner) {
    case DistinctWinner::HASH_DISTINCT:
      return LoweredPlan{std::move(hash_dist), PhysicalProperties{}};

    case DistinctWinner::SORTED_ON_BASELINE: {
      MarkSubtreePreserveOrder(hash_dist->children[0].get());
      auto sd_node = std::make_unique<PhysicalSortedDistinctNode>(
          std::move(hash_dist->children[0]));
      AnnotateNodeCost(sd_node.get(), lctx, LookupLogicalProps(dist, lctx));
      return LoweredPlan{std::move(sd_node), std::move(winner_props)};
    }

    case DistinctWinner::SORTED_ON_PROBED:
      return LoweredPlan{std::move(probed_sd_node), std::move(winner_props)};

    case DistinctWinner::SORTED_ON_SORT_BASELINE: {
      auto slots_res = BuildSlotMap(dist.children[0]->bindings,
                                    "LogicalDistinct");
      if (!slots_res.ok()) {
        return slots_res.status();
      }
      auto sort_items_res =
          LowerOrderByItems(winning_sort_items, slots_res.value(), lctx);
      if (!sort_items_res.ok()) {
        return sort_items_res.status();
      }
      auto sort_node = std::make_unique<PhysicalSortNode>(
          std::move(sort_items_res).value(), std::move(hash_dist->children[0]));
      AnnotateNodeCost(sort_node.get(), lctx);

      auto sd_node =
          std::make_unique<PhysicalSortedDistinctNode>(std::move(sort_node));
      AnnotateNodeCost(sd_node.get(), lctx, LookupLogicalProps(dist, lctx));
      return LoweredPlan{std::move(sd_node), std::move(winner_props)};
    }
  }
  return LoweredPlan{std::move(hash_dist), PhysicalProperties{}};
}

}  // namespace rocksql::physical_opt_detail
