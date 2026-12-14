// =============================================================================
// optimizer/physical/physical_scan_candidates.cpp — Leaf Scan, Sort & Limit Lowering
// =============================================================================
//
// Implements unified leaf storage access-path search (`LowerGetLeaf`, competing
// `ROW_ROCKSDB` vs `COLUMNAR_PAX` SeqScan, filter-driven single/multi-index
// candidates, and order-driven index candidates) along with sort-elimination
// (`LowerSortNode`) and Top-N/limit-pushdown lowering (`LowerLimitNode`).
// =============================================================================

#include "optimizer/physical/physical_optimizer_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr_visitor.hpp"
#include "catalog/index_am.hpp"
#include "function/function_registry.hpp"
#include "function/scalar_function.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/physical_properties.hpp"
#include "optimizer/cbo/cost_model.hpp"
#include "optimizer/cbo/selectivity_estimator.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_internal.hpp"
#include "optimizer/physical/index_selection_internal.hpp"
#include "optimizer/physical/physical_expr_lowering.hpp"
#include "optimizer/physical/physical_lowering_helpers.hpp"
#include "optimizer/planner_internal.hpp"
#include "optimizer/rewrites/outer_join_simplify.hpp"
#include "plan/physical_expr.hpp"

namespace rocksql::physical_opt_detail {
namespace {

using planner_detail::AnnotateNodeCost;
using planner_detail::BuildSlotMap;
using planner_detail::LookupLogicalProps;
using planner_detail::LowerContext;
using planner_detail::SlotMap;

// Maximum `limit + offset` threshold for propagating a small per-batch row cap
// onto an unfiltered leaf `PhysicalSeqScanNode` or `PhysicalIndexScanNode`.
// Keeps small-LIMIT OLTP probes on compact `<= 16`-row `DataChunk`s without
// fragmenting larger OLAP scans.
constexpr size_t kMaxSmallLimitBatchCap = 16;

// Walks strictly through pass-through `{PROJECTION, LIMIT}` nodes below a
// bounded `PhysicalLimitNode` and stamps `max_batch_rows` onto an unfiltered
// leaf `PhysicalSeqScanNode` or `PhysicalIndexScanNode` (with empty
// `rf_probes`). Stops immediately on any `FILTER`, `LOCK_ROWS`, `SORT`, `JOIN`,
// `AGG`, etc. so selective operators never starve on tiny batches.
void PropagateSmallLimitBatchCap(PhysicalPlanNode* node, size_t cap) noexcept {
  if (cap == 0 || cap > kMaxSmallLimitBatchCap) {
    return;
  }

  PhysicalPlanNode* cur = node;
  while (cur != nullptr) {
    switch (cur->kind) {
      case PhysicalPlanKind::PROJECTION:
      case PhysicalPlanKind::LIMIT:
        if (cur->children.size() != 1) {
          return;
        }
        cur = cur->children[0].get();
        break;

      case PhysicalPlanKind::SEQ_SCAN: {
        auto* scan = static_cast<PhysicalSeqScanNode*>(cur);
        if (scan->rf_probes.empty()) {
          scan->max_batch_rows = (scan->max_batch_rows == 0)
                                     ? cap
                                     : std::min(scan->max_batch_rows, cap);
        }
        return;
      }

      case PhysicalPlanKind::INDEX_SCAN: {
        auto* idx = static_cast<PhysicalIndexScanNode*>(cur);
        if (idx->rf_probes.empty()) {
          idx->max_batch_rows = (idx->max_batch_rows == 0)
                                    ? cap
                                    : std::min(idx->max_batch_rows, cap);
        }
        return;
      }

      default:
        return;
    }
  }
}

// Returns true iff `expr` references any local table `BoundColumnRefExpr`.
[[nodiscard]] bool BoundExprHasLocalColumnRef(const BoundExpr& expr) noexcept {
  bool found = false;
  VisitBoundExpr(expr, [&](const BoundExpr& e) {
    if (e.kind == BoundExprKind::COLUMN_REF) {
      found = true;
    }
  });
  return found;
}

// Returns true iff `expr` contains a `VOLATILE` scalar function call or
// subquery (unsafe to relocate above/below a `LIMIT` boundary).
[[nodiscard]] bool BoundExprHasVolatileOrSubquery(
    const BoundExpr& expr) noexcept {
  bool unsafe = false;
  VisitBoundExpr(expr, [&](const BoundExpr& e) {
    if (e.kind == BoundExprKind::SUBQUERY) {
      unsafe = true;
    } else if (e.kind == BoundExprKind::SCALAR_FUNC) {
      const auto& fn = static_cast<const BoundScalarFuncExpr&>(e);
      if (fn.func != nullptr &&
          fn.func->volatility == FunctionVolatility::VOLATILE) {
        unsafe = true;
      }
    }
  });
  return unsafe;
}

// Parses a canonical vector distance function name into its `VectorDistanceMetric`.
[[nodiscard]] std::optional<VectorDistanceMetric> MatchVectorDistanceMetric(
    std::string_view func_name) noexcept {
  if (func_name == "l2_distance") {
    return VectorDistanceMetric::L2;
  }
  if (func_name == "cosine_distance") {
    return VectorDistanceMetric::COSINE;
  }
  if (func_name == "neg_inner_product") {
    return VectorDistanceMetric::IP;
  }
  return std::nullopt;
}

// Resolves a `BoundExpr` through an optional single-layer `LogicalProjection`
// if `expr` is a direct `BoundColumnRefExpr` pointing to one of `proj`'s output
// bindings; returns `expr` unchanged otherwise.
[[nodiscard]] const BoundExpr* ResolveSingleProjRef(
    const BoundExpr* expr, const LogicalProjection* proj) noexcept {
  if (expr == nullptr || proj == nullptr ||
      expr->kind != BoundExprKind::COLUMN_REF) {
    return expr;
  }
  const auto& ref = static_cast<const BoundColumnRefExpr&>(*expr);
  for (size_t i = 0; i < proj->bindings.size() && i < proj->expressions.size();
       ++i) {
    if (proj->bindings[i] == ref.binding) {
      return proj->expressions[i].get();
    }
  }
  return expr;
}

[[nodiscard]] std::unique_ptr<BoundExpr> RewriteBm25MatchForTableTokenizers(
    const BoundExpr* pred, const TableCatalogEntry& table,
    const ankerl::unordered_dense::map<ColumnBinding, uint32_t>&
        get_binding_to_col,
    uint64_t snapshot_read_ts);

// Attempts to match a Top-K vector nearest-neighbor query pattern rooted at
// `LogicalLimit( [StripProjection(] LogicalSort( [Projection(] [Filter*(]
// LogicalGet ) ) ) )` and synthesize a costed `PhysicalVectorIndexScanNode`
// candidate (optionally wrapped by a lightweight `PhysicalProjectionNode` when
// output expressions transform scanned columns).
// Returns `std::nullopt` when the pattern does not match or no MVCC-visible
// matching HNSW index exists; propagates any lowering error via `Result`.
[[nodiscard]] Result<std::optional<LoweredPlan>> TryBuildVectorIndexCandidate(
    const LogicalLimit& lim, const LogicalSort& fused_sort,
    const LogicalProjection* strip_proj, std::optional<int64_t> const_limit,
    std::optional<int64_t> const_offset, const LowerContext& lctx) {
  if (!lctx.opt_ctx.config.toggles.enable_indexscan) {
    return std::optional<LoweredPlan>{std::nullopt};
  }
  if (!const_limit.has_value() || !const_offset.has_value() ||
      *const_limit <= 0 || *const_offset < 0) {
    return std::optional<LoweredPlan>{std::nullopt};
  }
  if (fused_sort.order_by.size() != 1 || fused_sort.order_by[0].is_desc ||
      fused_sort.order_by[0].expr == nullptr) {
    return std::optional<LoweredPlan>{std::nullopt};
  }
  if (fused_sort.children.size() != 1 || fused_sort.children[0] == nullptr) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  // Unwrap optional `LogicalProjection` and optional chain of `LogicalFilter`s
  // down to a single base-table `LogicalGet`.
  const LogicalPlanNode* cur = fused_sort.children[0].get();
  const LogicalProjection* inner_proj = nullptr;
  if (cur->kind == LogicalPlanKind::PROJECTION) {
    inner_proj = static_cast<const LogicalProjection*>(cur);
    if (inner_proj->children.size() != 1 ||
        inner_proj->children[0] == nullptr) {
      return std::optional<LoweredPlan>{std::nullopt};
    }
    cur = inner_proj->children[0].get();
  }

  std::vector<const LogicalFilter*> filters;
  while (cur != nullptr && cur->kind == LogicalPlanKind::FILTER) {
    const auto* filt = static_cast<const LogicalFilter*>(cur);
    if (filt->children.size() != 1 || filt->children[0] == nullptr) {
      return std::optional<LoweredPlan>{std::nullopt};
    }
    filters.push_back(filt);
    cur = filt->children[0].get();
  }

  if (cur == nullptr || cur->kind != LogicalPlanKind::GET) {
    return std::optional<LoweredPlan>{std::nullopt};
  }
  const auto* get = static_cast<const LogicalGet*>(cur);
  if (get->table == nullptr ||
      get->bindings.size() != get->projected_col_indices.size()) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  // Map `LogicalGet` bindings -> base table column indices `[0 .. ncols - 1]`.
  ankerl::unordered_dense::map<ColumnBinding, uint32_t> get_binding_to_col;
  get_binding_to_col.reserve(get->bindings.size());
  for (size_t i = 0; i < get->bindings.size(); ++i) {
    get_binding_to_col.emplace(get->bindings[i], get->projected_col_indices[i]);
  }

  // Resolve the primary `ORDER BY` expression down to `get`'s bindings.
  const BoundExpr* dist_expr =
      ResolveSingleProjRef(fused_sort.order_by[0].expr.get(), inner_proj);
  if (dist_expr == nullptr || dist_expr->kind != BoundExprKind::SCALAR_FUNC) {
    return std::optional<LoweredPlan>{std::nullopt};
  }
  const auto& dist_fn = static_cast<const BoundScalarFuncExpr&>(*dist_expr);
  if (dist_fn.func == nullptr || dist_fn.args.size() != 2 ||
      dist_fn.args[0] == nullptr || dist_fn.args[1] == nullptr) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  const auto metric_opt = MatchVectorDistanceMetric(dist_fn.func->name);
  if (!metric_opt.has_value()) {
    return std::optional<LoweredPlan>{std::nullopt};
  }
  const VectorDistanceMetric metric = *metric_opt;

  // Identify `(vector_col_ref, constant/param_query_expr)` in either operand
  // order (all three distance operators are symmetric).
  const BoundExpr* arg0 =
      ResolveSingleProjRef(dist_fn.args[0].get(), inner_proj);
  const BoundExpr* arg1 =
      ResolveSingleProjRef(dist_fn.args[1].get(), inner_proj);
  if (arg0 == nullptr || arg1 == nullptr) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  auto try_match_col = [&](const BoundExpr* e)
      -> std::optional<std::pair<uint32_t, ColumnBinding>> {
    if (e->kind != BoundExprKind::COLUMN_REF) {
      return std::nullopt;
    }
    const auto& ref = static_cast<const BoundColumnRefExpr&>(*e);
    const auto it = get_binding_to_col.find(ref.binding);
    if (it == get_binding_to_col.end()) {
      return std::nullopt;
    }
    return std::make_pair(it->second, ref.binding);
  };

  uint32_t indexed_col_idx = 0;
  ColumnBinding indexed_col_binding;
  const BoundExpr* query_bound_expr = nullptr;

  if (const auto m0 = try_match_col(arg0);
      m0.has_value() && !BoundExprHasLocalColumnRef(*arg1) &&
      !BoundExprHasVolatileOrSubquery(*arg1)) {
    indexed_col_idx = m0->first;
    indexed_col_binding = m0->second;
    query_bound_expr = arg1;
  } else if (const auto m1 = try_match_col(arg1);
             m1.has_value() && !BoundExprHasLocalColumnRef(*arg0) &&
             !BoundExprHasVolatileOrSubquery(*arg0)) {
    indexed_col_idx = m1->first;
    indexed_col_binding = m1->second;
    query_bound_expr = arg0;
  } else {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  if (indexed_col_idx >= get->table->columns.size()) {
    return std::optional<LoweredPlan>{std::nullopt};
  }
  const ColumnDef& vec_col = get->table->columns[indexed_col_idx];
  if (vec_col.type.id != TypeId::VECTOR || vec_col.type.vector_dim == 0) {
    return std::optional<LoweredPlan>{std::nullopt};
  }
  const uint16_t vec_dim = vec_col.type.vector_dim;

  // Find an MVCC-visible HNSW index matching `(indexed_col_idx, metric)`.
  const IndexCatalogEntry* chosen_idx = nullptr;
  for (const IndexCatalogEntry& idx : get->table->indexes) {
    const HnswIndexSpec* hnsw_spec = idx.SpecAs<HnswIndexSpec>();
    if (hnsw_spec == nullptr) {
      continue;
    }
    if (hnsw_spec->metric != metric) {
      continue;
    }
    if (idx.key_columns.size() != 1 ||
        idx.key_columns[0].col_idx != indexed_col_idx) {
      continue;
    }
    if (idx.created_commit_ts > lctx.opt_ctx.snapshot_read_ts) {
      continue;
    }
    if (chosen_idx == nullptr || idx.index_id < chosen_idx->index_id) {
      chosen_idx = &idx;
    }
  }
  if (chosen_idx == nullptr) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  // Determine whether `indexed_col_idx` is provably non-NULL for all matching
  // rows (schema `NOT NULL` or null-rejecting `WHERE` predicate).
  bool col_is_not_null = !vec_col.nullable;
  ankerl::unordered_dense::set<ColumnBinding> vec_col_set{indexed_col_binding};
  for (const LogicalFilter* filt : filters) {
    if (filt->predicate != nullptr &&
        RejectsNulls(*filt->predicate, vec_col_set)) {
      col_is_not_null = true;
      break;
    }
  }

  // `ORDER BY emb <op> q NULLS FIRST` cannot be served by HNSW unless NULLs
  // are provably excluded.
  if (fused_sort.order_by[0].nulls_first && !col_is_not_null) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  // Resolve the final output expressions (at `lim` output) in terms of `get`'s
  // bindings.
  std::vector<const BoundExpr*> final_exprs;
  std::vector<std::unique_ptr<BoundExpr>> synth_get_refs;
  if (strip_proj != nullptr) {
    final_exprs.reserve(strip_proj->expressions.size());
    for (const auto& e : strip_proj->expressions) {
      const BoundExpr* resolved = ResolveSingleProjRef(e.get(), inner_proj);
      if (resolved == nullptr || BoundExprHasVolatileOrSubquery(*resolved)) {
        return std::optional<LoweredPlan>{std::nullopt};
      }
      final_exprs.push_back(resolved);
    }
  } else if (inner_proj != nullptr) {
    final_exprs.reserve(inner_proj->expressions.size());
    for (const auto& e : inner_proj->expressions) {
      if (e == nullptr || BoundExprHasVolatileOrSubquery(*e)) {
        return std::optional<LoweredPlan>{std::nullopt};
      }
      final_exprs.push_back(e.get());
    }
  } else {
    final_exprs.reserve(get->bindings.size());
    synth_get_refs.reserve(get->bindings.size());
    for (size_t i = 0; i < get->bindings.size(); ++i) {
      synth_get_refs.push_back(std::make_unique<BoundColumnRefExpr>(
          get->bindings[i], get->schema[i].type));
      final_exprs.push_back(synth_get_refs.back().get());
    }
  }

  // Collect required base columns and check whether the exact distance column
  // can be emitted directly by `PhysicalVectorIndexScanNode` to eliminate
  // redundant SIMD recomputation.
  std::vector<uint32_t> scan_projected_cols;
  ankerl::unordered_dense::map<uint32_t, size_t> base_col_to_scan_slot;
  auto ensure_scan_col = [&](uint32_t base_col) -> size_t {
    const auto it = base_col_to_scan_slot.find(base_col);
    if (it != base_col_to_scan_slot.end()) {
      return it->second;
    }
    const size_t slot = scan_projected_cols.size();
    scan_projected_cols.push_back(base_col);
    base_col_to_scan_slot.emplace(base_col, slot);
    return slot;
  };

  bool emit_distance_col = false;
  bool direct_identity_output = true;
  std::vector<int64_t> direct_slots;
  direct_slots.reserve(final_exprs.size());

  for (const BoundExpr* expr : final_exprs) {
    if (BoundExprEquals(*expr, *dist_expr)) {
      emit_distance_col = true;
      direct_slots.push_back(-1);  // Sentinel for trailing distance column.
      continue;
    }

    if (expr->kind == BoundExprKind::COLUMN_REF) {
      const auto& ref = static_cast<const BoundColumnRefExpr&>(*expr);
      const auto it = get_binding_to_col.find(ref.binding);
      if (it == get_binding_to_col.end()) {
        return std::optional<LoweredPlan>{std::nullopt};
      }
      const size_t slot = ensure_scan_col(it->second);
      direct_slots.push_back(static_cast<int64_t>(slot));
      continue;
    }

    direct_identity_output = false;
    bool all_refs_in_get = true;
    VisitBoundExpr(*expr, [&](const BoundExpr& sub) {
      if (sub.kind == BoundExprKind::COLUMN_REF) {
        const auto& ref = static_cast<const BoundColumnRefExpr&>(sub);
        const auto it = get_binding_to_col.find(ref.binding);
        if (it == get_binding_to_col.end()) {
          all_refs_in_get = false;
        } else {
          (void)ensure_scan_col(it->second);
        }
      }
    });
    if (!all_refs_in_get) {
      return std::optional<LoweredPlan>{std::nullopt};
    }
  }

  // Check whether `direct_slots` maps 1-to-1 in order to `[0, 1, ..., N-1]`
  // (plus the trailing distance slot if emitted), allowing zero wrapper
  // `PhysicalProjectionNode`.
  if (direct_identity_output) {
    const size_t expected_total =
        scan_projected_cols.size() + (emit_distance_col ? 1U : 0U);
    if (direct_slots.size() != expected_total) {
      direct_identity_output = false;
    } else {
      for (size_t i = 0; i < direct_slots.size(); ++i) {
        const int64_t want =
            (emit_distance_col && i == scan_projected_cols.size())
                ? -1
                : static_cast<int64_t>(i);
        if (direct_slots[i] != want) {
          direct_identity_output = false;
          break;
        }
      }
    }
  }

  // Lower `query_vec_expr` against an empty `SlotMap`.
  const SlotMap empty_slots;
  auto phys_query_res =
      LowerBoundExprToPhysical(query_bound_expr, empty_slots, lctx);
  if (!phys_query_res.ok()) {
    return phys_query_res.status();
  }

  // Lower any residual `WHERE` filter(s) against full base-table slots
  // `[0 .. table->columns.size() - 1]` and estimate filter selectivity.
  std::unique_ptr<PhysicalExpr> phys_residual_filter;
  double filter_selectivity = 1.0;
  if (!filters.empty()) {
    SlotMap base_slots;
    base_slots.reserve(get->bindings.size());
    for (size_t i = 0; i < get->bindings.size(); ++i) {
      base_slots.emplace(get->bindings[i], get->projected_col_indices[i]);
    }

    std::vector<std::unique_ptr<PhysicalExpr>> lowered_preds;
    lowered_preds.reserve(filters.size());
    for (const LogicalFilter* filt : filters) {
      if (filt->predicate == nullptr) {
        continue;
      }
      if (BoundExprHasVolatileOrSubquery(*filt->predicate)) {
        return std::optional<LoweredPlan>{std::nullopt};
      }
      auto rewritten_pred = RewriteBm25MatchForTableTokenizers(
          filt->predicate.get(), *get->table, get_binding_to_col,
          lctx.opt_ctx.snapshot_read_ts);
      const BoundExpr* eff_pred =
          rewritten_pred ? rewritten_pred.get() : filt->predicate.get();
      auto pred_res = LowerBoundExprToPhysical(eff_pred, base_slots, lctx);
      if (!pred_res.ok()) {
        return pred_res.status();
      }
      lowered_preds.push_back(std::move(pred_res).value());
    }

    if (lowered_preds.size() == 1) {
      phys_residual_filter = std::move(lowered_preds[0]);
    } else if (lowered_preds.size() > 1) {
      phys_residual_filter = std::make_unique<PhysicalBoolExpr>(
          BoolOp::AND, std::move(lowered_preds));
    }

    const LogicalProperties* get_props = LookupLogicalProps(*get, lctx);
    const LogicalProperties* filt_props =
        LookupLogicalProps(*filters.front(), lctx);
    if (get_props != nullptr && filt_props != nullptr &&
        get_props->estimated_rows > 0.0) {
      filter_selectivity = std::clamp(
          filt_props->estimated_rows / get_props->estimated_rows, 1e-4, 1.0);
    } else {
      filter_selectivity = 0.1;
    }
  }

  // Build `PhysicalVectorIndexScanNode` output schema.
  std::vector<ColumnSchema> scan_schema;
  if (direct_identity_output) {
    scan_schema = lim.schema;
  } else {
    scan_schema.reserve(scan_projected_cols.size() +
                        (emit_distance_col ? 1U : 0U));
    for (uint32_t base_col : scan_projected_cols) {
      const ColumnDef& cd = get->table->columns[base_col];
      scan_schema.push_back(ColumnSchema{cd.name, cd.type});
    }
    if (emit_distance_col) {
      scan_schema.push_back(
          ColumnSchema{"_vector_dist", LogicalType{TypeId::FLOAT8}});
    }
  }

  auto vscan_node = std::make_unique<PhysicalVectorIndexScanNode>(
      get->table, *chosen_idx, indexed_col_idx, metric, vec_dim,
      std::move(phys_query_res).value(), static_cast<uint64_t>(*const_limit),
      static_cast<uint64_t>(*const_offset), scan_projected_cols,
      emit_distance_col, std::move(scan_schema),
      std::move(phys_residual_filter), col_is_not_null, filter_selectivity);
  AnnotateNodeCost(vscan_node.get(), lctx, LookupLogicalProps(lim, lctx));

  PhysicalProperties out_props;
  if (direct_identity_output) {
    return std::optional<LoweredPlan>{
        LoweredPlan{std::move(vscan_node), std::move(out_props)}};
  }

  // Wrap in a lightweight `PhysicalProjectionNode` running strictly over the
  // `<= limit` rows returned by `PhysicalVectorIndexScanNode`.
  SlotMap scan_slots;
  scan_slots.reserve(get->bindings.size());
  for (size_t i = 0; i < get->bindings.size(); ++i) {
    const auto it = base_col_to_scan_slot.find(get->projected_col_indices[i]);
    if (it != base_col_to_scan_slot.end()) {
      scan_slots.emplace(get->bindings[i], it->second);
    }
  }

  std::vector<std::unique_ptr<PhysicalExpr>> phys_proj_exprs;
  phys_proj_exprs.reserve(final_exprs.size());
  const size_t dist_col_slot = scan_projected_cols.size();
  for (const BoundExpr* expr : final_exprs) {
    if (emit_distance_col && BoundExprEquals(*expr, *dist_expr)) {
      phys_proj_exprs.push_back(std::make_unique<PhysicalColumnRefExpr>(
          dist_col_slot, LogicalType{TypeId::FLOAT8}));
      continue;
    }
    auto lowered_res = LowerBoundExprToPhysical(expr, scan_slots, lctx);
    if (!lowered_res.ok()) {
      return lowered_res.status();
    }
    phys_proj_exprs.push_back(std::move(lowered_res).value());
  }

  auto proj_node = std::make_unique<PhysicalProjectionNode>(
      std::move(phys_proj_exprs), lim.schema, std::move(vscan_node));
  AnnotateNodeCost(proj_node.get(), lctx, LookupLogicalProps(lim, lctx));
  return std::optional<LoweredPlan>{
      LoweredPlan{std::move(proj_node), std::move(out_props)}};
}

// =============================================================================
// BM25 Full-Text Index Recognition, Tokenizer Rewrite & 3-Way CBO Candidates
// =============================================================================

struct MatchedBm25Call {
  std::vector<uint32_t> col_indices;
  const BoundExpr* query_expr = nullptr;
};

// Matches `bm25_score(c1 [, ...], q)` or `bm25_match(c1 [, ...], q)` where
// `c1 .. cN` resolve through optional `inner_proj` to local `LogicalGet`
// columns and `q` is a local-column-free, non-volatile query expression.
[[nodiscard]] std::optional<MatchedBm25Call> MatchBm25Call(
    const BoundExpr* expr,
    const ankerl::unordered_dense::map<ColumnBinding, uint32_t>&
        get_binding_to_col,
    const LogicalProjection* inner_proj, std::string_view expected_func_name) {
  const BoundExpr* resolved = ResolveSingleProjRef(expr, inner_proj);
  if (resolved == nullptr || resolved->kind != BoundExprKind::SCALAR_FUNC) {
    return std::nullopt;
  }
  const auto& fn = static_cast<const BoundScalarFuncExpr&>(*resolved);
  if (fn.func == nullptr || fn.func->name != expected_func_name ||
      fn.args.size() < 2u || fn.args.size() > 9u) {
    return std::nullopt;
  }

  const BoundExpr* q_expr =
      ResolveSingleProjRef(fn.args.back().get(), inner_proj);
  if (q_expr == nullptr || BoundExprHasLocalColumnRef(*q_expr) ||
      BoundExprHasVolatileOrSubquery(*q_expr)) {
    return std::nullopt;
  }

  MatchedBm25Call out;
  out.query_expr = q_expr;
  out.col_indices.reserve(fn.args.size() - 1u);
  for (size_t i = 0; i + 1u < fn.args.size(); ++i) {
    const BoundExpr* arg = ResolveSingleProjRef(fn.args[i].get(), inner_proj);
    if (arg == nullptr || arg->kind != BoundExprKind::COLUMN_REF) {
      return std::nullopt;
    }
    const auto& ref = static_cast<const BoundColumnRefExpr&>(*arg);
    const auto it = get_binding_to_col.find(ref.binding);
    if (it == get_binding_to_col.end()) {
      return std::nullopt;
    }
    out.col_indices.push_back(it->second);
  }
  return out;
}

// Finds the lowest-`index_id` MVCC-visible BM25 index on `table` whose ordered
// `key_columns` match `col_indices` exactly.
[[nodiscard]] const IndexCatalogEntry* FindMatchingBm25Index(
    const TableCatalogEntry& table, const std::vector<uint32_t>& col_indices,
    uint64_t snapshot_read_ts) noexcept {
  const IndexCatalogEntry* chosen = nullptr;
  for (const IndexCatalogEntry& idx : table.indexes) {
    if (!idx.IsBm25() || idx.created_commit_ts > snapshot_read_ts ||
        idx.key_columns.size() != col_indices.size()) {
      continue;
    }
    bool cols_match = true;
    for (size_t i = 0; i < col_indices.size(); ++i) {
      if (idx.key_columns[i].col_idx != col_indices[i]) {
        cols_match = false;
        break;
      }
    }
    if (!cols_match) {
      continue;
    }
    if (chosen == nullptr || idx.index_id < chosen->index_id) {
      chosen = &idx;
    }
  }
  return chosen;
}

// Flattens top-level `AND` conjuncts into `out`.
void CollectAndConjuncts(const BoundExpr* expr,
                         std::vector<const BoundExpr*>* out) {
  if (expr == nullptr) {
    return;
  }
  if (expr->kind == BoundExprKind::BOOL) {
    const auto& b = static_cast<const BoundBoolExpr&>(*expr);
    if (b.op == BoolOp::AND) {
      for (const auto& arg : b.args) {
        CollectAndConjuncts(arg.get(), out);
      }
      return;
    }
  }
  out->push_back(expr);
}

// Rewrites any `bm25_match(c1, ..., q)` matching an MVCC-visible BM25 index
// with a non-`STANDARD` tokenizer on `table` into internal
// Rewrites `bm25_match(c1, ..., q)` and `bm25_score(c1, ..., q)` calls
// targeting columns covered by a non-`STANDARD` BM25 index into internal
// `__bm25_match_tok` / `__bm25_score_tok` so non-BM25 fallback plans
// (`SeqScan`, `B-Tree + Filter`, `VectorIndexScan`, `Projection`, `Sort`/`TopN`)
// preserve exact tokenizer plan invariance. Returns `nullptr` when no rewrite
// is needed.
[[nodiscard]] std::unique_ptr<BoundExpr> RewriteBm25MatchForTableTokenizers(
    const BoundExpr* pred, const TableCatalogEntry& table,
    const ankerl::unordered_dense::map<ColumnBinding, uint32_t>&
        get_binding_to_col,
    uint64_t snapshot_read_ts) {
  if (pred == nullptr) {
    return nullptr;
  }

  bool has_non_standard_bm25 = false;
  for (const IndexCatalogEntry& idx : table.indexes) {
    const Bm25IndexSpec* bm25 = idx.SpecAs<Bm25IndexSpec>();
    if (bm25 != nullptr && idx.created_commit_ts <= snapshot_read_ts &&
        bm25->tokenizer != TextTokenizerKind::STANDARD) {
      has_non_standard_bm25 = true;
      break;
    }
  }
  if (!has_non_standard_bm25) {
    return nullptr;
  }

  const ScalarFunction* match_tok_fn =
      FunctionRegistry::Instance().LookupScalar("__bm25_match_tok");
  const ScalarFunction* score_tok_fn =
      FunctionRegistry::Instance().LookupScalar("__bm25_score_tok");
  if (match_tok_fn == nullptr && score_tok_fn == nullptr) {
    return nullptr;
  }

  auto try_find_target_idx =
      [&](const BoundExpr& e, const ScalarFunction** out_tok_fn,
          LogicalType* out_ret_type) -> const IndexCatalogEntry* {
    if (e.kind != BoundExprKind::SCALAR_FUNC) {
      return nullptr;
    }
    const auto& fn = static_cast<const BoundScalarFuncExpr&>(e);
    if (fn.func == nullptr) {
      return nullptr;
    }
    const ScalarFunction* target_fn = nullptr;
    LogicalType ret_type{TypeId::BOOLEAN};
    std::string_view expected_name;
    if (fn.func->name == "bm25_match" && match_tok_fn != nullptr) {
      target_fn = match_tok_fn;
      ret_type = LogicalType{TypeId::BOOLEAN};
      expected_name = "bm25_match";
    } else if (fn.func->name == "bm25_score" && score_tok_fn != nullptr) {
      target_fn = score_tok_fn;
      ret_type = LogicalType{TypeId::FLOAT8};
      expected_name = "bm25_score";
    } else {
      return nullptr;
    }

    auto matched = MatchBm25Call(&e, get_binding_to_col, /*inner_proj=*/nullptr,
                                 expected_name);
    if (!matched.has_value()) {
      return nullptr;
    }
    const IndexCatalogEntry* idx =
        FindMatchingBm25Index(table, matched->col_indices, snapshot_read_ts);
    const Bm25IndexSpec* bm25 =
        (idx != nullptr) ? idx->SpecAs<Bm25IndexSpec>() : nullptr;
    if (bm25 == nullptr || bm25->tokenizer == TextTokenizerKind::STANDARD) {
      return nullptr;
    }
    if (out_tok_fn != nullptr) {
      *out_tok_fn = target_fn;
    }
    if (out_ret_type != nullptr) {
      *out_ret_type = std::move(ret_type);
    }
    return idx;
  };

  bool needs_rewrite = false;
  VisitBoundExpr(*pred, [&](const BoundExpr& e) {
    if (!needs_rewrite && try_find_target_idx(e, nullptr, nullptr) != nullptr) {
      needs_rewrite = true;
    }
  });
  if (!needs_rewrite) {
    return nullptr;
  }

  std::unique_ptr<BoundExpr> cloned = pred->Clone();
  TransformBoundExpr(cloned, [&](std::unique_ptr<BoundExpr>& node) {
    if (node == nullptr) {
      return VisitControl::CONTINUE;
    }
    const ScalarFunction* target_fn = nullptr;
    LogicalType ret_type{TypeId::BOOLEAN};
    const IndexCatalogEntry* idx =
        try_find_target_idx(*node, &target_fn, &ret_type);
    if (idx == nullptr || target_fn == nullptr) {
      return VisitControl::CONTINUE;
    }

    auto& fn = static_cast<BoundScalarFuncExpr&>(*node);
    std::vector<std::unique_ptr<BoundExpr>> new_args;
    new_args.reserve(fn.args.size() + 1u);
    for (auto& a : fn.args) {
      new_args.push_back(std::move(a));
    }
    new_args.push_back(std::make_unique<BoundConstantExpr>(Value::MakeInt4(
        static_cast<int32_t>(idx->SpecAs<Bm25IndexSpec>()->tokenizer))));
    node = std::make_unique<BoundScalarFuncExpr>(target_fn, ret_type,
                                                 std::move(new_args));
    return VisitControl::SKIP_CHILDREN;
  });
  return cloned;
}

[[nodiscard]] const LogicalGet* FindUnderlyingSingleGet(
    const LogicalPlanNode* node) noexcept {
  const LogicalPlanNode* cur = node;
  while (cur != nullptr) {
    if (cur->kind == LogicalPlanKind::GET) {
      return static_cast<const LogicalGet*>(cur);
    }
    if ((cur->kind == LogicalPlanKind::FILTER ||
         cur->kind == LogicalPlanKind::SORT ||
         cur->kind == LogicalPlanKind::LIMIT ||
         cur->kind == LogicalPlanKind::LOCK_ROWS) &&
        cur->children.size() == 1u) {
      cur = cur->children[0].get();
      continue;
    }
    return nullptr;
  }
  return nullptr;
}

// Estimates combined selectivity strictly over `remaining_conjuncts` against
// `get`'s base table statistics (returns `1.0` when empty).
[[nodiscard]] double EstimateRemainingConjunctSelectivity(
    const LogicalGet& get,
    const ankerl::unordered_dense::map<ColumnBinding, uint32_t>&
        get_binding_to_col,
    const std::vector<const BoundExpr*>& remaining_conjuncts,
    const LowerContext& lctx) {
  if (remaining_conjuncts.empty() || get.table == nullptr) {
    return 1.0;
  }
  auto tbl_stats = lctx.opt_ctx.catalog.GetTableStats(get.table->table_id);

  double sel = 1.0;
  for (const BoundExpr* conj : remaining_conjuncts) {
    if (conj == nullptr) {
      continue;
    }

    double c_sel = 0.25;
    if (conj->kind == BoundExprKind::BINARY) {
      const auto& bin = static_cast<const BoundBinaryExpr&>(*conj);
      if (bin.op == BinaryOp::EQ) {
        c_sel = 0.05;
        const BoundColumnRefExpr* col_ref = nullptr;
        if (bin.left != nullptr &&
            bin.left->kind == BoundExprKind::COLUMN_REF &&
            bin.right != nullptr &&
            (bin.right->kind == BoundExprKind::CONSTANT ||
             bin.right->kind == BoundExprKind::PARAM)) {
          col_ref = static_cast<const BoundColumnRefExpr*>(bin.left.get());
        } else if (bin.right != nullptr &&
                   bin.right->kind == BoundExprKind::COLUMN_REF &&
                   bin.left != nullptr &&
                   (bin.left->kind == BoundExprKind::CONSTANT ||
                    bin.left->kind == BoundExprKind::PARAM)) {
          col_ref = static_cast<const BoundColumnRefExpr*>(bin.right.get());
        }
        if (col_ref != nullptr && tbl_stats != nullptr) {
          const auto bit = get_binding_to_col.find(col_ref->binding);
          if (bit != get_binding_to_col.end() &&
              bit->second < get.table->columns.size()) {
            const ColumnStats* cs = tbl_stats->FindColumnStats(
                get.table->columns[bit->second].col_id);
            if (cs != nullptr && cs->ndv > 0) {
              c_sel = std::clamp(
                  (1.0 - cs->null_frac) / static_cast<double>(cs->ndv), 1e-4,
                  1.0);
            }
          }
        }
      } else if (bin.op == BinaryOp::LT || bin.op == BinaryOp::LTE ||
                 bin.op == BinaryOp::GT || bin.op == BinaryOp::GTE) {
        c_sel = 0.33;
      } else if (bin.op == BinaryOp::NEQ) {
        c_sel = 0.90;
      }
    } else if (conj->kind == BoundExprKind::NULL_TEST) {
      const auto& nt = static_cast<const BoundNullTestExpr&>(*conj);
      c_sel = (nt.op == NullTestOp::IS_NOT_NULL) ? 0.95 : 0.05;
    }
    sel = std::clamp(sel * c_sel, 1e-4, 1.0);
  }
  return sel;
}

// Returns `true` iff `expr` (or any descendant) calls `bm25_score(...)`.
[[nodiscard]] bool BoundExprContainsBm25Score(const BoundExpr& expr) noexcept {
  bool found = false;
  VisitBoundExpr(expr, [&](const BoundExpr& sub) {
    if (sub.kind == BoundExprKind::SCALAR_FUNC) {
      const auto& fn = static_cast<const BoundScalarFuncExpr&>(sub);
      if (fn.func != nullptr && fn.func->name == "bm25_score") {
        found = true;
        return VisitControl::STOP;
      }
    }
    return VisitControl::CONTINUE;
  });
  return found;
}

// Attempts to match a Top-K BM25/BM25F ranked search pattern rooted at
// `LogicalLimit( [StripProjection(] LogicalSort( [Projection(] [Filter*(]
// LogicalGet ) ) ) )` ordered by `bm25_score(c1 [, ...], q) DESC [NULLS LAST]`
// and synthesize a costed `PhysicalBm25IndexScanNode` candidate.
[[nodiscard]] Result<std::optional<LoweredPlan>> TryBuildBm25TopKCandidate(
    const LogicalLimit& lim, const LogicalSort& fused_sort,
    const LogicalProjection* strip_proj, std::optional<int64_t> const_limit,
    std::optional<int64_t> const_offset, const LowerContext& lctx) {
  if (!lctx.opt_ctx.config.toggles.enable_indexscan) {
    return std::optional<LoweredPlan>{std::nullopt};
  }
  if (!const_limit.has_value() || !const_offset.has_value() ||
      *const_limit <= 0 || *const_offset < 0) {
    return std::optional<LoweredPlan>{std::nullopt};
  }
  // Both `DESC NULLS FIRST` (PostgreSQL default for `DESC`) and `DESC NULLS
  // LAST` are valid because `bm25_score` produces non-NULL `FLOAT8 >= 0.0` for
  // every row on any non-NULL query (including NULL text fields) and uniform
  // `NULL` across every row on a NULL query.
  if (fused_sort.order_by.size() != 1 || !fused_sort.order_by[0].is_desc ||
      fused_sort.order_by[0].expr == nullptr) {
    return std::optional<LoweredPlan>{std::nullopt};
  }
  if (fused_sort.children.size() != 1 || fused_sort.children[0] == nullptr) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  const LogicalPlanNode* cur = fused_sort.children[0].get();
  const LogicalProjection* inner_proj = nullptr;
  if (cur->kind == LogicalPlanKind::PROJECTION) {
    inner_proj = static_cast<const LogicalProjection*>(cur);
    if (inner_proj->children.size() != 1 ||
        inner_proj->children[0] == nullptr) {
      return std::optional<LoweredPlan>{std::nullopt};
    }
    cur = inner_proj->children[0].get();
  }

  std::vector<const LogicalFilter*> filters;
  while (cur != nullptr && cur->kind == LogicalPlanKind::FILTER) {
    const auto* filt = static_cast<const LogicalFilter*>(cur);
    if (filt->children.size() != 1 || filt->children[0] == nullptr) {
      return std::optional<LoweredPlan>{std::nullopt};
    }
    filters.push_back(filt);
    cur = filt->children[0].get();
  }

  if (cur == nullptr || cur->kind != LogicalPlanKind::GET) {
    return std::optional<LoweredPlan>{std::nullopt};
  }
  const auto* get = static_cast<const LogicalGet*>(cur);
  if (get->table == nullptr ||
      get->bindings.size() != get->projected_col_indices.size()) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  ankerl::unordered_dense::map<ColumnBinding, uint32_t> get_binding_to_col;
  get_binding_to_col.reserve(get->bindings.size());
  for (size_t i = 0; i < get->bindings.size(); ++i) {
    get_binding_to_col.emplace(get->bindings[i], get->projected_col_indices[i]);
  }

  const BoundExpr* score_expr =
      ResolveSingleProjRef(fused_sort.order_by[0].expr.get(), inner_proj);
  auto matched = MatchBm25Call(score_expr, get_binding_to_col,
                               /*inner_proj=*/nullptr, "bm25_score");
  if (!matched.has_value()) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  const IndexCatalogEntry* chosen_idx = FindMatchingBm25Index(
      *get->table, matched->col_indices, lctx.opt_ctx.snapshot_read_ts);
  if (chosen_idx == nullptr) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  // Split all `WHERE` conjuncts into absorbed matching `bm25_match` / `@@@`
  // predicates (`require_match = true`) vs remaining residual filters.
  bool require_match = false;
  std::vector<const BoundExpr*> remaining_conjuncts;
  for (const LogicalFilter* filt : filters) {
    if (filt->predicate == nullptr) {
      continue;
    }
    if (BoundExprHasVolatileOrSubquery(*filt->predicate)) {
      return std::optional<LoweredPlan>{std::nullopt};
    }
    std::vector<const BoundExpr*> conjs;
    CollectAndConjuncts(filt->predicate.get(), &conjs);
    for (const BoundExpr* c : conjs) {
      auto m_match = MatchBm25Call(c, get_binding_to_col,
                                   /*inner_proj=*/nullptr, "bm25_match");
      if (m_match.has_value() && m_match->col_indices == matched->col_indices &&
          BoundExprEquals(*m_match->query_expr, *matched->query_expr)) {
        require_match = true;
        continue;
      }
      // Decline `Bm25IndexScan` when a residual `WHERE` conjunct invokes
      // `bm25_score(...)` (e.g. `WHERE bm25_score(...) > 0.5`) so filtering
      // and projection never mix standalone single-doc and corpus-IDF scores.
      if (c != nullptr && BoundExprContainsBm25Score(*c)) {
        return std::optional<LoweredPlan>{std::nullopt};
      }
      remaining_conjuncts.push_back(c);
    }
  }

  // Resolve final output expressions in terms of `get`'s bindings.
  std::vector<const BoundExpr*> final_exprs;
  std::vector<std::unique_ptr<BoundExpr>> synth_get_refs;
  if (strip_proj != nullptr) {
    final_exprs.reserve(strip_proj->expressions.size());
    for (const auto& e : strip_proj->expressions) {
      const BoundExpr* resolved = ResolveSingleProjRef(e.get(), inner_proj);
      if (resolved == nullptr || BoundExprHasVolatileOrSubquery(*resolved)) {
        return std::optional<LoweredPlan>{std::nullopt};
      }
      final_exprs.push_back(resolved);
    }
  } else if (inner_proj != nullptr) {
    final_exprs.reserve(inner_proj->expressions.size());
    for (const auto& e : inner_proj->expressions) {
      if (e == nullptr || BoundExprHasVolatileOrSubquery(*e)) {
        return std::optional<LoweredPlan>{std::nullopt};
      }
      final_exprs.push_back(e.get());
    }
  } else {
    final_exprs.reserve(get->bindings.size());
    synth_get_refs.reserve(get->bindings.size());
    for (size_t i = 0; i < get->bindings.size(); ++i) {
      synth_get_refs.push_back(std::make_unique<BoundColumnRefExpr>(
          get->bindings[i], get->schema[i].type));
      final_exprs.push_back(synth_get_refs.back().get());
    }
  }

  std::vector<uint32_t> scan_projected_cols;
  ankerl::unordered_dense::map<uint32_t, size_t> base_col_to_scan_slot;
  auto ensure_scan_col = [&](uint32_t base_col) -> size_t {
    const auto it = base_col_to_scan_slot.find(base_col);
    if (it != base_col_to_scan_slot.end()) {
      return it->second;
    }
    const size_t slot = scan_projected_cols.size();
    scan_projected_cols.push_back(base_col);
    base_col_to_scan_slot.emplace(base_col, slot);
    return slot;
  };

  // Detect both top-level and nested compound `bm25_score(...)` occurrences so
  // expressions like `ROUND(bm25_score(body, 'q')::numeric, 4)` substitute the
  // true corpus-IDF BM25 score column emitted by `PhysicalBm25IndexScanNode`.
  bool emit_score_col = false;
  bool direct_identity_output = true;
  std::vector<int64_t> direct_slots;
  direct_slots.reserve(final_exprs.size());

  for (const BoundExpr* expr : final_exprs) {
    if (BoundExprEquals(*expr, *score_expr)) {
      emit_score_col = true;
      direct_slots.push_back(-1);  // Sentinel for trailing score column.
      continue;
    }

    if (expr->kind == BoundExprKind::COLUMN_REF) {
      const auto& ref = static_cast<const BoundColumnRefExpr&>(*expr);
      const auto it = get_binding_to_col.find(ref.binding);
      if (it == get_binding_to_col.end()) {
        return std::optional<LoweredPlan>{std::nullopt};
      }
      const size_t slot = ensure_scan_col(it->second);
      direct_slots.push_back(static_cast<int64_t>(slot));
      continue;
    }

    direct_identity_output = false;
    bool all_refs_in_get = true;
    VisitBoundExpr(*expr, [&](const BoundExpr& sub) {
      if (BoundExprEquals(sub, *score_expr)) {
        emit_score_col = true;
        return VisitControl::SKIP_CHILDREN;
      }
      if (sub.kind == BoundExprKind::COLUMN_REF) {
        const auto& ref = static_cast<const BoundColumnRefExpr&>(sub);
        const auto it = get_binding_to_col.find(ref.binding);
        if (it == get_binding_to_col.end()) {
          all_refs_in_get = false;
        } else {
          (void)ensure_scan_col(it->second);
        }
      }
      return VisitControl::CONTINUE;
    });
    if (!all_refs_in_get) {
      return std::optional<LoweredPlan>{std::nullopt};
    }
  }

  if (direct_identity_output) {
    const size_t expected_total =
        scan_projected_cols.size() + (emit_score_col ? 1u : 0u);
    if (direct_slots.size() != expected_total) {
      direct_identity_output = false;
    } else {
      for (size_t i = 0; i < direct_slots.size(); ++i) {
        const int64_t want = (emit_score_col && i == scan_projected_cols.size())
                                 ? -1
                                 : static_cast<int64_t>(i);
        if (direct_slots[i] != want) {
          direct_identity_output = false;
          break;
        }
      }
    }
  }

  const SlotMap empty_slots;
  auto phys_query_res =
      LowerBoundExprToPhysical(matched->query_expr, empty_slots, lctx);
  if (!phys_query_res.ok()) {
    return phys_query_res.status();
  }

  // Lower remaining residual filters against full base-table slots.
  std::unique_ptr<PhysicalExpr> phys_residual_filter;
  const double filter_selectivity = EstimateRemainingConjunctSelectivity(
      *get, get_binding_to_col, remaining_conjuncts, lctx);
  if (!remaining_conjuncts.empty()) {
    SlotMap base_slots;
    base_slots.reserve(get->bindings.size());
    for (size_t i = 0; i < get->bindings.size(); ++i) {
      base_slots.emplace(get->bindings[i], get->projected_col_indices[i]);
    }
    std::vector<std::unique_ptr<PhysicalExpr>> lowered_preds;
    lowered_preds.reserve(remaining_conjuncts.size());
    for (const BoundExpr* conj : remaining_conjuncts) {
      auto rewritten = RewriteBm25MatchForTableTokenizers(
          conj, *get->table, get_binding_to_col, lctx.opt_ctx.snapshot_read_ts);
      const BoundExpr* eff = rewritten ? rewritten.get() : conj;
      auto pred_res = LowerBoundExprToPhysical(eff, base_slots, lctx);
      if (!pred_res.ok()) {
        return pred_res.status();
      }
      lowered_preds.push_back(std::move(pred_res).value());
    }
    if (lowered_preds.size() == 1) {
      phys_residual_filter = std::move(lowered_preds[0]);
    } else if (lowered_preds.size() > 1) {
      phys_residual_filter = std::make_unique<PhysicalBoolExpr>(
          BoolOp::AND, std::move(lowered_preds));
    }
  }

  std::vector<ColumnSchema> scan_schema;
  if (direct_identity_output) {
    scan_schema = lim.schema;
  } else {
    scan_schema.reserve(scan_projected_cols.size() +
                        (emit_score_col ? 1u : 0u));
    for (uint32_t base_col : scan_projected_cols) {
      const ColumnDef& cd = get->table->columns[base_col];
      scan_schema.push_back(ColumnSchema{cd.name, cd.type});
    }
    if (emit_score_col) {
      scan_schema.push_back(
          ColumnSchema{"_bm25_score", LogicalType{TypeId::FLOAT8}});
    }
  }

  auto bscan_node = std::make_unique<PhysicalBm25IndexScanNode>(
      get->table, *chosen_idx, matched->col_indices,
      std::move(phys_query_res).value(), /*ordered=*/true, require_match,
      static_cast<uint64_t>(*const_limit), static_cast<uint64_t>(*const_offset),
      scan_projected_cols, emit_score_col, std::move(scan_schema),
      std::move(phys_residual_filter), /*txt_sel=*/0.05, filter_selectivity);
  AnnotateNodeCost(bscan_node.get(), lctx, LookupLogicalProps(lim, lctx));

  PhysicalProperties out_props;
  if (direct_identity_output) {
    return std::optional<LoweredPlan>{
        LoweredPlan{std::move(bscan_node), std::move(out_props)}};
  }

  // Wrap in a lightweight `PhysicalProjectionNode`, substituting both top-level
  // and nested compound `bm25_score(...)` occurrences with the emitted score
  // column slot via `TransformBoundExpr`.
  SlotMap scan_slots;
  scan_slots.reserve(get->bindings.size() + 1u);
  for (size_t i = 0; i < get->bindings.size(); ++i) {
    const auto it = base_col_to_scan_slot.find(get->projected_col_indices[i]);
    if (it != base_col_to_scan_slot.end()) {
      scan_slots.emplace(get->bindings[i], it->second);
    }
  }
  const size_t score_col_slot = scan_projected_cols.size();
  const ColumnBinding score_binding{AllocateTableIndex(), 0};
  if (emit_score_col) {
    scan_slots.emplace(score_binding, score_col_slot);
  }

  std::vector<std::unique_ptr<PhysicalExpr>> phys_proj_exprs;
  phys_proj_exprs.reserve(final_exprs.size());
  for (const BoundExpr* expr : final_exprs) {
    if (emit_score_col) {
      std::unique_ptr<BoundExpr> subbed = expr->Clone();
      TransformBoundExpr(subbed, [&](std::unique_ptr<BoundExpr>& node) {
        if (node != nullptr && BoundExprEquals(*node, *score_expr)) {
          node = std::make_unique<BoundColumnRefExpr>(
              score_binding, LogicalType{TypeId::FLOAT8});
          return VisitControl::SKIP_CHILDREN;
        }
        return VisitControl::CONTINUE;
      });
      auto lowered_res =
          LowerBoundExprToPhysical(subbed.get(), scan_slots, lctx);
      if (!lowered_res.ok()) {
        return lowered_res.status();
      }
      phys_proj_exprs.push_back(std::move(lowered_res).value());
    } else {
      auto lowered_res = LowerBoundExprToPhysical(expr, scan_slots, lctx);
      if (!lowered_res.ok()) {
        return lowered_res.status();
      }
      phys_proj_exprs.push_back(std::move(lowered_res).value());
    }
  }

  auto proj_node = std::make_unique<PhysicalProjectionNode>(
      std::move(phys_proj_exprs), lim.schema, std::move(bscan_node));
  AnnotateNodeCost(proj_node.get(), lctx, LookupLogicalProps(lim, lctx));
  return std::optional<LoweredPlan>{
      LoweredPlan{std::move(proj_node), std::move(out_props)}};
}

// Attempts to match an unordered `@@@` / `bm25_match` filter predicate inside
// `LowerGetLeaf` and construct a costed `PhysicalBm25IndexScanNode` (with
// `zero_output_cols` `COUNT(*)` shrinking when no residual filter remains).
[[nodiscard]] Result<std::optional<LoweredPlan>> TryBuildBm25FilterCandidate(
    const LogicalGet& get, const LogicalFilter& enclosing_filter,
    const OrderSpec& required_order, const LowerContext& lctx,
    bool zero_output_cols) {
  if (!lctx.opt_ctx.config.toggles.enable_indexscan || get.table == nullptr ||
      enclosing_filter.predicate == nullptr ||
      get.bindings.size() != get.projected_col_indices.size() ||
      BoundExprHasVolatileOrSubquery(*enclosing_filter.predicate)) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  ankerl::unordered_dense::map<ColumnBinding, uint32_t> get_binding_to_col;
  get_binding_to_col.reserve(get.bindings.size());
  for (size_t i = 0; i < get.bindings.size(); ++i) {
    get_binding_to_col.emplace(get.bindings[i], get.projected_col_indices[i]);
  }

  std::vector<const BoundExpr*> conjuncts;
  CollectAndConjuncts(enclosing_filter.predicate.get(), &conjuncts);

  const IndexCatalogEntry* chosen_idx = nullptr;
  MatchedBm25Call chosen_match;
  size_t absorbed_idx = conjuncts.size();

  for (size_t i = 0; i < conjuncts.size(); ++i) {
    auto m = MatchBm25Call(conjuncts[i], get_binding_to_col,
                           /*inner_proj=*/nullptr, "bm25_match");
    if (!m.has_value()) {
      continue;
    }
    const IndexCatalogEntry* idx = FindMatchingBm25Index(
        *get.table, m->col_indices, lctx.opt_ctx.snapshot_read_ts);
    if (idx != nullptr) {
      chosen_idx = idx;
      chosen_match = std::move(*m);
      absorbed_idx = i;
      break;
    }
  }
  if (chosen_idx == nullptr) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  std::vector<const BoundExpr*> remaining_conjuncts;
  for (size_t i = 0; i < conjuncts.size(); ++i) {
    if (i == absorbed_idx) {
      continue;
    }
    // Also absorb duplicate identical `bm25_match` conjuncts.
    auto dup = MatchBm25Call(conjuncts[i], get_binding_to_col,
                             /*inner_proj=*/nullptr, "bm25_match");
    if (dup.has_value() && dup->col_indices == chosen_match.col_indices &&
        BoundExprEquals(*dup->query_expr, *chosen_match.query_expr)) {
      continue;
    }
    remaining_conjuncts.push_back(conjuncts[i]);
  }

  const SlotMap empty_slots;
  auto phys_query_res =
      LowerBoundExprToPhysical(chosen_match.query_expr, empty_slots, lctx);
  if (!phys_query_res.ok()) {
    return phys_query_res.status();
  }

  std::unique_ptr<PhysicalExpr> phys_residual_filter;
  const double filter_selectivity = EstimateRemainingConjunctSelectivity(
      get, get_binding_to_col, remaining_conjuncts, lctx);
  if (!remaining_conjuncts.empty()) {
    SlotMap base_slots;
    base_slots.reserve(get.bindings.size());
    for (size_t i = 0; i < get.bindings.size(); ++i) {
      base_slots.emplace(get.bindings[i], get.projected_col_indices[i]);
    }
    std::vector<std::unique_ptr<PhysicalExpr>> lowered_preds;
    lowered_preds.reserve(remaining_conjuncts.size());
    for (const BoundExpr* conj : remaining_conjuncts) {
      auto rewritten = RewriteBm25MatchForTableTokenizers(
          conj, *get.table, get_binding_to_col, lctx.opt_ctx.snapshot_read_ts);
      const BoundExpr* eff = rewritten ? rewritten.get() : conj;
      auto pred_res = LowerBoundExprToPhysical(eff, base_slots, lctx);
      if (!pred_res.ok()) {
        return pred_res.status();
      }
      lowered_preds.push_back(std::move(pred_res).value());
    }
    if (lowered_preds.size() == 1) {
      phys_residual_filter = std::move(lowered_preds[0]);
    } else if (lowered_preds.size() > 1) {
      phys_residual_filter = std::make_unique<PhysicalBoolExpr>(
          BoolOp::AND, std::move(lowered_preds));
    }
  }

  const bool shrink_zero_cols = zero_output_cols && required_order.Empty() &&
                                phys_residual_filter == nullptr;
  const std::vector<uint32_t> empty_cols;
  const std::vector<ColumnSchema> empty_schema;

  auto bscan_node = std::make_unique<PhysicalBm25IndexScanNode>(
      get.table, *chosen_idx, chosen_match.col_indices,
      std::move(phys_query_res).value(), /*ordered=*/false,
      /*req_match=*/true, /*lim=*/0, /*off=*/0,
      shrink_zero_cols ? empty_cols : get.projected_col_indices,
      /*emit_score=*/false, shrink_zero_cols ? empty_schema : get.schema,
      std::move(phys_residual_filter), /*txt_sel=*/0.05, filter_selectivity);
  AnnotateNodeCost(bscan_node.get(), lctx,
                   LookupLogicalProps(enclosing_filter, lctx));

  PhysicalProperties out_props;
  return std::optional<LoweredPlan>{
      LoweredPlan{std::move(bscan_node), std::move(out_props)}};
}

}  // namespace

std::unique_ptr<BoundExpr> RewriteBm25CallsOverLogicalChild(
    const BoundExpr* expr, const LogicalPlanNode* child,
    uint64_t snapshot_read_ts) {
  if (expr == nullptr || child == nullptr) {
    return nullptr;
  }
  const LogicalGet* get = FindUnderlyingSingleGet(child);
  if (get == nullptr || get->table == nullptr) {
    return nullptr;
  }
  ankerl::unordered_dense::map<ColumnBinding, uint32_t> get_binding_to_col;
  for (size_t i = 0;
       i < get->bindings.size() && i < get->projected_col_indices.size(); ++i) {
    get_binding_to_col.emplace(get->bindings[i], get->projected_col_indices[i]);
  }
  return RewriteBm25MatchForTableTokenizers(
      expr, *get->table, get_binding_to_col, snapshot_read_ts);
}

// Unified leaf access-path search for `LogicalGet` (optionally wrapped by an
// enclosing `LogicalFilter`). Competes up to four physical access paths under
// one `(required_order, enclosing_limit_rows, zero_output_cols)` cost model:
//   - Candidate 1: `PhysicalSeqScanNode` (row-store or `COLUMNAR_PAX`) +
//     optional `PhysicalFilterNode`.
//   - Candidate 2a: Filter-driven single-index `PhysicalIndexScanNode`
//     (single-range, single-OR multi-range, or 2-OR cross-product) with
//     direction / single-column unique NULL-partition probing.
//   - Candidate 2b: Filter-driven `PhysicalMultiIndexScanNode` (`BITMAP_OR` /
//     `BITMAP_AND`, including zero-column `COUNT(*)` projection shrinking when
//     `zero_output_cols && required_order.Empty() && residual == nullptr`).
//   - Candidate 3: Order-driven `PhysicalIndexScanNode` across PK and
//     MVCC-visible secondary indexes when `!required_order.Empty()` and the
//     current winner does not yet satisfy `required_order` (or `enable_seqscan`
//     is OFF).
Result<LoweredPlan> LowerGetLeaf(const LogicalGet& get,
                                 const LogicalFilter* enclosing_filter,
                                 const OrderSpec& required_order,
                                 std::optional<double> enclosing_limit_rows,
                                 const LowerContext& lctx,
                                 bool zero_output_cols) {
  const OptimizerToggles& toggles = lctx.opt_ctx.config.toggles;
  const CostParameters& cost_params = lctx.opt_ctx.config.cost;
  const BoundExpr* raw_filter_pred = (enclosing_filter != nullptr)
                                         ? enclosing_filter->predicate.get()
                                         : nullptr;

  // Tokenizer plan invariance: rewrite any `bm25_match(cols..., q)` matching
  // an MVCC-visible non-`STANDARD` BM25 index on `get.table` into internal
  // `__bm25_match_tok(cols..., q, tok_id)` so `SeqScan`, `B-Tree + Filter`,
  // and `MultiIndexScan` evaluate identical tokenization to `Bm25IndexScan`.
  std::unique_ptr<BoundExpr> rewritten_filter_pred;
  if (raw_filter_pred != nullptr && get.table != nullptr &&
      get.bindings.size() == get.projected_col_indices.size()) {
    ankerl::unordered_dense::map<ColumnBinding, uint32_t> get_b2c;
    get_b2c.reserve(get.bindings.size());
    for (size_t i = 0; i < get.bindings.size(); ++i) {
      get_b2c.emplace(get.bindings[i], get.projected_col_indices[i]);
    }
    rewritten_filter_pred = RewriteBm25MatchForTableTokenizers(
        raw_filter_pred, *get.table, get_b2c, lctx.opt_ctx.snapshot_read_ts);
  }
  const BoundExpr* filter_pred =
      rewritten_filter_pred ? rewritten_filter_pred.get() : raw_filter_pred;

  std::optional<SlotMap> get_slots;
  auto ensure_get_slots = [&]() -> Result<const SlotMap*> {
    if (!get_slots.has_value()) {
      auto slots_res = BuildSlotMap(get.bindings, "LogicalFilter");
      if (!slots_res.ok()) {
        return slots_res.status();
      }
      get_slots = std::move(slots_res).value();
    }
    return &(*get_slots);
  };

  struct LoweredSingleIndex {
    LoweredPlan plan;
    bool satisfies_order = false;
    bool always_prefer_pk = false;
  };

  auto lower_single_index_candidate =
      [&](index_selection_detail::FilterSingleIndexCandidate& single)
      -> Result<LoweredSingleIndex> {
    const bool shrink_zero_cols = zero_output_cols && required_order.Empty() &&
                                  single.residual_predicate == nullptr;
    const std::vector<uint32_t> empty_cols;
    const std::vector<ColumnSchema> empty_schema;
    const std::vector<ColumnBinding> empty_bindings;
    const auto& scan_proj_cols =
        shrink_zero_cols ? empty_cols : get.projected_col_indices;
    const auto& scan_schema = shrink_zero_cols ? empty_schema : get.schema;
    const auto& scan_bindings =
        shrink_zero_cols ? empty_bindings : get.bindings;

    IndexScanSpec tuned_spec = std::move(single.spec);
    PhysicalProperties cand_props = DeriveIndexScanProperties(
        *get.table, tuned_spec, scan_proj_cols, scan_bindings);
    cand_props = PropagateFilterProperties(cand_props, filter_pred);
    bool cand_satisfies = OrderSatisfies(cand_props, required_order);

    // Probe direction / single-column unique NULL-partition flips on BOTH
    // single-range and multi-range filter index scans when `required_order`
    // is not yet satisfied.
    if (!required_order.Empty() && !cand_satisfies) {
      const bool is_single_col_unique =
          tuned_spec.index.has_value() && tuned_spec.index->is_unique &&
          tuned_spec.index->key_columns.size() == 1;

      std::vector<std::pair<ScanDirection, std::optional<bool>>> variants;
      if (is_single_col_unique) {
        variants.emplace_back(ScanDirection::BACKWARD, false);
        variants.emplace_back(ScanDirection::FORWARD, false);
        variants.emplace_back(ScanDirection::BACKWARD, true);
        variants.emplace_back(ScanDirection::FORWARD, true);
      } else {
        variants.emplace_back(ScanDirection::BACKWARD, std::nullopt);
        variants.emplace_back(ScanDirection::FORWARD, std::nullopt);
      }

      const ScanDirection orig_dir = tuned_spec.scan_direction;
      const std::optional<bool> orig_unf = tuned_spec.unique_nulls_first;
      for (const auto& [dir, unf] : variants) {
        tuned_spec.scan_direction = dir;
        tuned_spec.unique_nulls_first = unf;
        PhysicalProperties probe_props = DeriveIndexScanProperties(
            *get.table, tuned_spec, scan_proj_cols, scan_bindings);
        probe_props = PropagateFilterProperties(probe_props, filter_pred);
        if (OrderSatisfies(probe_props, required_order)) {
          cand_props = std::move(probe_props);
          cand_satisfies = true;
          break;
        }
      }
      if (!cand_satisfies) {
        tuned_spec.scan_direction = orig_dir;
        tuned_spec.unique_nulls_first = orig_unf;
      }
    }

    tuned_spec.is_covering = optimizer_detail::ComputeIsCovering(
        *get.table, tuned_spec, scan_proj_cols);

    auto phys_spec_res = LowerIndexScanSpec(tuned_spec, SlotMap{}, lctx);
    if (!phys_spec_res.ok()) {
      return phys_spec_res.status();
    }

    const bool always_prefer_pk =
        single.is_pk_point && !tuned_spec.index.has_value() &&
        tuned_spec.ranges.size() == 1 && tuned_spec.ranges[0].is_point_lookup &&
        single.est_scan_rows <= 1.0;

    auto cand_scan = std::make_unique<PhysicalIndexScanNode>(
        get.table, std::move(phys_spec_res).value(), scan_proj_cols,
        scan_schema);
    // Set `preserve_order` BEFORE `AnnotateNodeCost` so `CostModel` disables
    // parallel index-scan speedup accurately when order is required.
    cand_scan->preserve_order = (!required_order.Empty() && cand_satisfies);
    std::unique_ptr<PhysicalPlanNode> cand_node = std::move(cand_scan);

    const LogicalProperties* scan_lp =
        (single.residual_predicate == nullptr)
            ? LookupLogicalProps(*enclosing_filter, lctx)
            : nullptr;
    AnnotateNodeCost(cand_node.get(), lctx, scan_lp);

    if (single.residual_predicate != nullptr) {
      auto slots_res = ensure_get_slots();
      if (!slots_res.ok()) {
        return slots_res.status();
      }
      auto res_pred_res = LowerBoundExprToPhysical(
          single.residual_predicate.get(), *slots_res.value(), lctx);
      if (!res_pred_res.ok()) {
        return res_pred_res.status();
      }
      auto res_filter = std::make_unique<PhysicalFilterNode>(
          std::move(res_pred_res).value(), enclosing_filter->schema,
          std::move(cand_node));
      AnnotateNodeCost(res_filter.get(), lctx,
                       LookupLogicalProps(*enclosing_filter, lctx));
      cand_node = std::move(res_filter);
    }

    return LoweredSingleIndex{
        LoweredPlan{std::move(cand_node), std::move(cand_props)},
        cand_satisfies, always_prefer_pk};
  };

  // ---------------------------------------------------------------------------
  // Pre-Evaluate Filter Index Candidates & Short-Circuit Single-Key PK Point
  // ---------------------------------------------------------------------------
  // Evaluate filter index candidates BEFORE constructing Candidate 1
  // (`PhysicalSeqScanNode` + `PhysicalFilterNode`) so unconditional single-key
  // PK point lookups skip SeqScan + full-predicate lowering completely while
  // still honoring `enable_indexscan`, `enable_seqscan`, and `required_order`.
  std::optional<index_selection_detail::FilterIndexEvalResult> filter_eval;
  if (toggles.enable_indexscan && get.table != nullptr &&
      enclosing_filter != nullptr && filter_pred != nullptr) {
    filter_eval = index_selection_detail::EvaluateFilterIndexCandidates(
        get, *filter_pred, zero_output_cols && required_order.Empty(),
        lctx.opt_ctx);

    if (filter_eval->best_single.has_value()) {
      auto& single = *filter_eval->best_single;
      const bool unconditional_pk_point =
          single.is_pk_point && !single.spec.index.has_value() &&
          single.spec.ranges.size() == 1 &&
          single.spec.ranges[0].is_point_lookup && single.est_scan_rows <= 1.0;
      if (unconditional_pk_point) {
        auto lowered_pk = lower_single_index_candidate(single);
        if (!lowered_pk.ok()) {
          return lowered_pk.status();
        }
        return std::move(lowered_pk).value().plan;
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Candidate 1a vs 1b: `PhysicalSeqScanNode` (`ROW_ROCKSDB` vs `COLUMNAR_PAX`)
  // ---------------------------------------------------------------------------
  // Evaluate BOTH sequential scan formats strictly BEFORE the index fast-exit
  // so tables with a ready columnar replica always compete via
  // `ComputeEffectiveOrderedCost(...)` (accounting for PK order satisfaction
  // vs extra `Sort`/`TopN` cost) while respecting `enable_columnar_scan`,
  // `enable_seqscan` disable penalties, and `lctx.force_row_store` for DML /
  // row-locking scans.
  const bool seq_shrink_zero_cols =
      zero_output_cols && required_order.Empty() && enclosing_filter == nullptr;
  const std::vector<uint32_t> empty_seq_cols;
  const std::vector<ColumnSchema> empty_seq_schema;

  std::unique_ptr<PhysicalExpr> lowered_enclosing_pred;
  if (enclosing_filter != nullptr) {
    auto slots_res = ensure_get_slots();
    if (!slots_res.ok()) {
      return slots_res.status();
    }

    auto pred_res =
        LowerBoundExprToPhysical(filter_pred, *slots_res.value(), lctx);
    if (!pred_res.ok()) {
      return pred_res.status();
    }
    lowered_enclosing_pred = std::move(pred_res).value();
  }

  auto has_simple_zonemap_predicate =
      [](const auto& self, const BoundExpr* expr) noexcept -> bool {
    if (expr == nullptr) {
      return false;
    }
    if (expr->kind == BoundExprKind::BOOL) {
      const auto& b = static_cast<const BoundBoolExpr&>(*expr);
      if (b.op == BoolOp::AND) {
        for (const auto& arg : b.args) {
          if (self(self, arg.get())) {
            return true;
          }
        }
        return false;
      }
      if (b.op == BoolOp::OR && b.args.size() >= 2) {
        for (const auto& arm : b.args) {
          if (arm == nullptr || arm->kind != BoundExprKind::BINARY) {
            return false;
          }
          const auto& bin = static_cast<const BoundBinaryExpr&>(*arm);
          if (bin.op != BinaryOp::EQ || bin.left == nullptr ||
              bin.right == nullptr) {
            return false;
          }
          const bool l_col = (bin.left->kind == BoundExprKind::COLUMN_REF);
          const bool r_col = (bin.right->kind == BoundExprKind::COLUMN_REF);
          const bool l_lit = (bin.left->kind == BoundExprKind::CONSTANT ||
                              bin.left->kind == BoundExprKind::PARAM);
          const bool r_lit = (bin.right->kind == BoundExprKind::CONSTANT ||
                              bin.right->kind == BoundExprKind::PARAM);
          if (!((l_col && r_lit) || (r_col && l_lit))) {
            return false;
          }
        }
        return true;
      }
      return false;
    }
    if (expr->kind == BoundExprKind::NULL_TEST) {
      const auto& nt = static_cast<const BoundNullTestExpr&>(*expr);
      return nt.arg != nullptr && nt.arg->kind == BoundExprKind::COLUMN_REF;
    }
    if (expr->kind == BoundExprKind::BINARY) {
      const auto& bin = static_cast<const BoundBinaryExpr&>(*expr);
      if (bin.op != BinaryOp::EQ && bin.op != BinaryOp::NEQ &&
          bin.op != BinaryOp::LT && bin.op != BinaryOp::LTE &&
          bin.op != BinaryOp::GT && bin.op != BinaryOp::GTE) {
        return false;
      }
      if (bin.left == nullptr || bin.right == nullptr) {
        return false;
      }
      const bool l_col = (bin.left->kind == BoundExprKind::COLUMN_REF);
      const bool r_col = (bin.right->kind == BoundExprKind::COLUMN_REF);
      const bool l_lit = (bin.left->kind == BoundExprKind::CONSTANT ||
                          bin.left->kind == BoundExprKind::PARAM);
      const bool r_lit = (bin.right->kind == BoundExprKind::CONSTANT ||
                          bin.right->kind == BoundExprKind::PARAM);
      return (l_col && r_lit) || (r_col && l_lit);
    }
    return false;
  };

  auto build_seq_candidate = [&](StorageFormat format,
                                 std::unique_ptr<PhysicalExpr> filter_expr)
      -> std::tuple<std::unique_ptr<PhysicalPlanNode>, PhysicalProperties, bool,
                    double> {
    PhysicalProperties props = seq_shrink_zero_cols
                                   ? PhysicalProperties{}
                                   : DeriveSeqScanProperties(get, format);
    if (filter_pred != nullptr) {
      props = PropagateFilterProperties(props, filter_pred);
    }
    const bool satisfies_order = OrderSatisfies(props, required_order);

    auto seq_node = std::make_unique<PhysicalSeqScanNode>(
        get.table,
        seq_shrink_zero_cols ? empty_seq_cols : get.projected_col_indices,
        seq_shrink_zero_cols ? empty_seq_schema : get.schema, format);
    if (format == StorageFormat::ROW_ROCKSDB && !required_order.Empty() &&
        satisfies_order) {
      seq_node->preserve_order = true;
    }
    const LogicalProperties* get_lp = LookupLogicalProps(get, lctx);
    if (format == StorageFormat::COLUMNAR_PAX && enclosing_filter != nullptr &&
        filter_pred != nullptr && get.table != nullptr &&
        get.table->HasReadyColumnarReplica()) {
      const LogicalProperties* flt_lp =
          LookupLogicalProps(*enclosing_filter, lctx);
      const double base_rows =
          (get_lp != nullptr) ? get_lp->estimated_rows : 0.0;
      const double rg_target = static_cast<double>(std::max<uint32_t>(
          1024u, get.table->columnar_replica->row_group_target_rows));
      if (flt_lp != nullptr && base_rows >= 2.0 * rg_target &&
          has_simple_zonemap_predicate(has_simple_zonemap_predicate,
                                       filter_pred)) {
        const double est_sel = std::clamp(
            flt_lp->estimated_rows / std::max(1.0, base_rows), 0.0, 1.0);
        seq_node->estimated_zonemap_skip_ratio =
            std::clamp((1.0 - est_sel) * 0.35, 0.0, 0.85);
      }
    }
    AnnotateNodeCost(seq_node.get(), lctx, get_lp);

    std::unique_ptr<PhysicalPlanNode> node = std::move(seq_node);
    if (enclosing_filter != nullptr) {
      auto filter_node = std::make_unique<PhysicalFilterNode>(
          std::move(filter_expr), enclosing_filter->schema, std::move(node));
      AnnotateNodeCost(filter_node.get(), lctx,
                       LookupLogicalProps(*enclosing_filter, lctx));
      node = std::move(filter_node);
    }

    const double eff_cost =
        ComputeEffectiveOrderedCost(*node, satisfies_order,
                                    enclosing_limit_rows, lctx) +
        (toggles.enable_seqscan ? 0.0 : cost_params.disable_cost);
    return {std::move(node), std::move(props), satisfies_order, eff_cost};
  };

  // Candidate 1a: Authoritative `ROW_ROCKSDB` sequential scan (PK-ordered).
  const bool consider_columnar =
      get.table != nullptr && get.table->HasReadyColumnarReplica() &&
      toggles.enable_columnar_scan && !lctx.force_row_store;

  std::unique_ptr<PhysicalExpr> col_filter_expr =
      (consider_columnar && lowered_enclosing_pred != nullptr)
          ? lowered_enclosing_pred->Clone()
          : nullptr;

  auto [base_node, base_props, base_satisfies_order, seq_eff_cost] =
      build_seq_candidate(StorageFormat::ROW_ROCKSDB,
                          std::move(lowered_enclosing_pred));

  // Candidate 1b: Native PAX `COLUMNAR_PAX` replica scan (empty `OrderSpec`).
  if (consider_columnar) {
    auto [col_node, col_props, col_satisfies_order, col_eff_cost] =
        build_seq_candidate(StorageFormat::COLUMNAR_PAX,
                            std::move(col_filter_expr));
    if (col_eff_cost < seq_eff_cost) {
      base_node = std::move(col_node);
      base_props = std::move(col_props);
      base_satisfies_order = col_satisfies_order;
      seq_eff_cost = col_eff_cost;
    }
  }

  // Fast exit when index scans are disabled, table metadata is absent, or
  // neither a filter predicate nor an ordering requirement exists.
  if (!toggles.enable_indexscan || get.table == nullptr ||
      (filter_pred == nullptr && required_order.Empty())) {
    return LoweredPlan{std::move(base_node), std::move(base_props)};
  }

  double best_cost = seq_eff_cost;
  bool best_satisfies = base_satisfies_order;
  bool winner_is_always_prefer_pk = false;
  LoweredPlan best_plan{std::move(base_node), std::move(base_props)};

  // ---------------------------------------------------------------------------
  // Candidate 2: Filter-Driven `IndexScan` (2a) & `MultiIndexScan` (2b)
  // ---------------------------------------------------------------------------
  if (filter_eval.has_value()) {
    auto& eval = *filter_eval;

    // Candidate 2a: Best single-index scan (single-range or multi-range).
    if (eval.best_single.has_value()) {
      auto lowered_res = lower_single_index_candidate(*eval.best_single);
      if (!lowered_res.ok()) {
        return lowered_res.status();
      }
      LoweredSingleIndex lowered = std::move(lowered_res).value();

      const double cand_cost = ComputeEffectiveOrderedCost(
          *lowered.plan.node, lowered.satisfies_order, enclosing_limit_rows,
          lctx);

      const bool un_analyzed_prefer =
          !eval.has_stats && (required_order.Empty() ||
                              lowered.satisfies_order || !best_satisfies);

      if (lowered.always_prefer_pk || un_analyzed_prefer ||
          cand_cost <= best_cost) {
        best_cost = cand_cost;
        best_satisfies = lowered.satisfies_order;
        winner_is_always_prefer_pk = lowered.always_prefer_pk;
        best_plan = std::move(lowered.plan);
      }
    }

    // Candidate 2b: Best multi-index scan (`BITMAP_OR` / `BITMAP_AND`),
    // competing strictly against `min(best_cost, seq_eff_cost)` and skipped
    // when a single-row PK point lookup already won.
    if (eval.best_multi.has_value() && !winner_is_always_prefer_pk) {
      auto& multi = *eval.best_multi;
      const bool shrink_zero_cols = zero_output_cols &&
                                    required_order.Empty() &&
                                    multi.residual_predicate == nullptr;
      const std::vector<uint32_t> empty_cols;
      const std::vector<ColumnSchema> empty_schema;
      const std::vector<ColumnBinding> empty_bindings;
      const auto& scan_proj_cols =
          shrink_zero_cols ? empty_cols : get.projected_col_indices;
      const auto& scan_schema = shrink_zero_cols ? empty_schema : get.schema;
      const auto& scan_bindings =
          shrink_zero_cols ? empty_bindings : get.bindings;

      const SlotMap empty_slots;
      std::vector<PhysicalIndexScanSpec> phys_branches;
      phys_branches.reserve(multi.branches.size());
      for (const IndexScanSpec& br : multi.branches) {
        auto br_res = LowerIndexScanSpec(br, empty_slots, lctx);
        if (!br_res.ok()) {
          return br_res.status();
        }
        phys_branches.push_back(std::move(br_res).value());
      }

      // Lower `fallback_predicate` against FULL base-table column slots
      // `{get.table_index, col_idx} -> col_idx`, NOT `scan_proj_cols`, so
      // `work_mem` SeqScan fallback works even on zero-column `COUNT(*)`.
      std::unique_ptr<PhysicalExpr> phys_fallback;
      if (multi.fallback_predicate != nullptr) {
        SlotMap full_table_slots;
        full_table_slots.reserve(get.table->columns.size());
        for (uint32_t c = 0;
             c < static_cast<uint32_t>(get.table->columns.size()); ++c) {
          full_table_slots.emplace(ColumnBinding{get.table_index, c}, c);
        }
        auto fb_res = LowerBoundExprToPhysical(multi.fallback_predicate.get(),
                                               full_table_slots, lctx);
        if (!fb_res.ok()) {
          return fb_res.status();
        }
        phys_fallback = std::move(fb_res).value();
      }

      PhysicalProperties cand_props = DeriveMultiIndexScanProperties(
          *get.table, scan_proj_cols, scan_bindings);
      cand_props = PropagateFilterProperties(cand_props, filter_pred);
      const bool cand_satisfies = OrderSatisfies(cand_props, required_order);

      auto multi_scan = std::make_unique<PhysicalMultiIndexScanNode>(
          get.table, multi.combine_op, std::move(phys_branches), scan_proj_cols,
          scan_schema, std::move(phys_fallback));
      std::unique_ptr<PhysicalPlanNode> cand_node = std::move(multi_scan);

      const LogicalProperties* scan_lp =
          (multi.residual_predicate == nullptr)
              ? LookupLogicalProps(*enclosing_filter, lctx)
              : nullptr;
      AnnotateNodeCost(cand_node.get(), lctx, scan_lp);

      if (multi.residual_predicate != nullptr) {
        auto res_pred_res = LowerBoundExprToPhysical(
            multi.residual_predicate.get(), *get_slots, lctx);
        if (!res_pred_res.ok()) {
          return res_pred_res.status();
        }
        auto res_filter = std::make_unique<PhysicalFilterNode>(
            std::move(res_pred_res).value(), enclosing_filter->schema,
            std::move(cand_node));
        AnnotateNodeCost(res_filter.get(), lctx,
                         LookupLogicalProps(*enclosing_filter, lctx));
        cand_node = std::move(res_filter);
      }

      const double cand_cost = ComputeEffectiveOrderedCost(
          *cand_node, cand_satisfies, enclosing_limit_rows, lctx);
      if (cand_cost < std::min(best_cost, seq_eff_cost)) {
        best_cost = cand_cost;
        best_satisfies = cand_satisfies;
        best_plan = LoweredPlan{std::move(cand_node), std::move(cand_props)};
      }
    }
  }

  // Candidate 2c: Unordered BM25 full-text filter scan (`@@@` / `bm25_match`).
  if (toggles.enable_indexscan && enclosing_filter != nullptr &&
      !winner_is_always_prefer_pk) {
    auto bm25_filt_res = TryBuildBm25FilterCandidate(
        get, *enclosing_filter, required_order, lctx, zero_output_cols);
    if (!bm25_filt_res.ok()) {
      return bm25_filt_res.status();
    }
    if (bm25_filt_res.value().has_value()) {
      LoweredPlan bm25_plan = std::move(*bm25_filt_res.value());
      const bool cand_satisfies =
          OrderSatisfies(bm25_plan.props, required_order);
      const double cand_cost = ComputeEffectiveOrderedCost(
          *bm25_plan.node, cand_satisfies, enclosing_limit_rows, lctx);
      if (cand_cost < best_cost) {
        best_cost = cand_cost;
        best_satisfies = cand_satisfies;
        best_plan = std::move(bm25_plan);
      }
    }
  }

  // Candidate 2d: Native Trigram inverted index scan (`LIKE` / `ILIKE` / `~` /
  // `~*` or `similarity(col, q) >= / > thresh`).
  if (toggles.enable_indexscan && enclosing_filter != nullptr &&
      !winner_is_always_prefer_pk) {
    auto trigram_filt_res = TryBuildTrigramFilterCandidate(
        get, *enclosing_filter, required_order, lctx, zero_output_cols);
    if (!trigram_filt_res.ok()) {
      return trigram_filt_res.status();
    }
    if (trigram_filt_res.value().has_value()) {
      LoweredPlan trigram_plan = std::move(*trigram_filt_res.value());
      const bool cand_satisfies =
          OrderSatisfies(trigram_plan.props, required_order);
      const double cand_cost = ComputeEffectiveOrderedCost(
          *trigram_plan.node, cand_satisfies, enclosing_limit_rows, lctx);
      if (cand_cost < best_cost) {
        best_cost = cand_cost;
        best_satisfies = cand_satisfies;
        best_plan = std::move(trigram_plan);
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Candidate 3: Order-Driven `PhysicalIndexScanNode`
  // ---------------------------------------------------------------------------
  // Skip when a single-row PK point lookup already won, no order is requested,
  // or the current winner already satisfies `required_order` while
  // `enable_seqscan` is ON.
  if (winner_is_always_prefer_pk || required_order.Empty() ||
      (best_satisfies && toggles.enable_seqscan)) {
    return best_plan;
  }

  // Collect candidate access paths: explicit Primary Key + snapshot-visible
  // secondary indexes (`created_commit_ts <= snapshot_read_ts`).
  std::vector<std::optional<IndexCatalogEntry>> candidates;
  if (!get.table->has_hidden_rowid && !get.table->pk_col_indices.empty()) {
    candidates.emplace_back(std::nullopt);
  }
  for (const IndexCatalogEntry& idx : get.table->indexes) {
    if (!idx.IsBtree() ||
        idx.created_commit_ts > lctx.opt_ctx.snapshot_read_ts) {
      continue;
    }
    candidates.emplace_back(idx);
  }

  for (const std::optional<IndexCatalogEntry>& idx_opt : candidates) {
    auto base_cand = BuildIndexCandidateForOrder(
        get, filter_pred, idx_opt, ScanDirection::FORWARD, std::nullopt,
        lctx.opt_ctx.catalog, cost_params, SelectivityConfigFrom(lctx.opt_ctx));
    if (!base_cand.has_value()) {
      continue;
    }

    const bool is_single_col_unique = idx_opt.has_value() &&
                                      idx_opt->is_unique &&
                                      idx_opt->key_columns.size() == 1;

    std::vector<std::pair<ScanDirection, std::optional<bool>>> variants;
    if (is_single_col_unique) {
      // Prefer `unique_nulls_first = false` (`0x01` non-NULL partition first)
      // so null-rejecting filters (`WHERE u IS NOT NULL LIMIT 5`) never scan
      // the `0x00` NULL partition before reaching non-NULL rows.
      variants.emplace_back(ScanDirection::FORWARD, false);
      variants.emplace_back(ScanDirection::BACKWARD, false);
      variants.emplace_back(ScanDirection::FORWARD, true);
      variants.emplace_back(ScanDirection::BACKWARD, true);
    } else {
      variants.emplace_back(ScanDirection::FORWARD, std::nullopt);
      variants.emplace_back(ScanDirection::BACKWARD, std::nullopt);
    }

    for (const auto& [dir, unf] : variants) {
      base_cand->spec.scan_direction = dir;
      base_cand->spec.unique_nulls_first = unf;

      PhysicalProperties cand_props = DeriveIndexScanProperties(
          *get.table, base_cand->spec, get.projected_col_indices, get.bindings);
      if (filter_pred != nullptr) {
        cand_props = PropagateFilterProperties(cand_props, filter_pred);
      }

      if (!OrderSatisfies(cand_props, required_order)) {
        continue;
      }

      // Satisfies `required_order`: materialize and cost the physical subtree.
      auto phys_spec_res = LowerIndexScanSpec(base_cand->spec, SlotMap{}, lctx);
      if (!phys_spec_res.ok()) {
        return phys_spec_res.status();
      }

      auto cand_scan = std::make_unique<PhysicalIndexScanNode>(
          get.table, std::move(phys_spec_res).value(),
          get.projected_col_indices, get.schema);
      cand_scan->preserve_order = true;
      std::unique_ptr<PhysicalPlanNode> cand_node = std::move(cand_scan);
      // When a residual filter remains above `cand_node`, the pre-residual
      // index scan produces a superset of the enclosing filter's output rows,
      // so leave `logical_props = nullptr` for the scan and pass the enclosing
      // filter's `LogicalProperties` to `res_filter` below.
      const LogicalProperties* cand_props_lp =
          (enclosing_filter == nullptr)
              ? LookupLogicalProps(get, lctx)
              : (base_cand->residual_predicate == nullptr
                     ? LookupLogicalProps(*enclosing_filter, lctx)
                     : nullptr);
      AnnotateNodeCost(cand_node.get(), lctx, cand_props_lp);

      if (base_cand->residual_predicate != nullptr) {
        if (!get_slots.has_value()) {
          auto slots_res = BuildSlotMap(get.bindings, "LogicalFilter");
          if (!slots_res.ok()) {
            return slots_res.status();
          }
          get_slots = std::move(slots_res).value();
        }
        auto res_pred_res = LowerBoundExprToPhysical(
            base_cand->residual_predicate.get(), *get_slots, lctx);
        if (!res_pred_res.ok()) {
          return res_pred_res.status();
        }
        auto res_filter = std::make_unique<PhysicalFilterNode>(
            std::move(res_pred_res).value(), enclosing_filter->schema,
            std::move(cand_node));
        AnnotateNodeCost(res_filter.get(), lctx,
                         LookupLogicalProps(*enclosing_filter, lctx));
        cand_node = std::move(res_filter);
      }

      const double cand_cost = ComputeEffectiveOrderedCost(
          *cand_node, /*satisfies_order=*/true, enclosing_limit_rows, lctx);
      if (cand_cost < best_cost) {
        best_cost = cand_cost;
        best_plan = LoweredPlan{std::move(cand_node), std::move(cand_props)};
      }

      // Cost of a single index is invariant across direction / NULL-partition
      // variants, so the first satisfying variant is optimal for this index.
      break;
    }
  }

  return best_plan;
}

Result<LoweredPlan> LowerSortNode(const LogicalSort& sort,
                                  std::optional<double> enclosing_limit_rows,
                                  const LowerContext& lctx) {
  std::unique_ptr<PhysicalPlanNode> phys;
  PhysicalProperties out_props;
  const std::optional<OrderSpec> sort_order_opt =
      OrderSpecFromOrderByItems(sort.order_by);
  const OrderSpec child_req =
      sort_order_opt.has_value() ? *sort_order_opt : OrderSpec{};

  auto child = LowerSingleChild(sort, "LogicalSort", child_req,
                                enclosing_limit_rows, lctx);
  if (!child.ok()) {
    return child.status();
  }

  // Sort elimination: when the child subtree already guarantees the
  // required ordering (e.g. PK `SeqScan`, `FORWARD`/`BACKWARD` `IndexScan`,
  // or an already-sorted upstream operator), elide `PhysicalSortNode`!
  if (sort_order_opt.has_value() &&
      OrderSatisfies(child.value().props, *sort_order_opt)) {
    return child;
  }

  auto slots_res = BuildSlotMap(sort.children[0]->bindings, "LogicalSort");
  if (!slots_res.ok()) {
    return slots_res.status();
  }

  out_props = DeriveSortProperties(child.value().props, sort.order_by);

  std::vector<BoundOrderByItem> rewritten_order_by;
  bool any_order_rewritten = false;
  for (const BoundOrderByItem& item : sort.order_by) {
    if (RewriteBm25CallsOverLogicalChild(
            item.expr.get(), sort.children[0].get(),
            lctx.opt_ctx.snapshot_read_ts) != nullptr) {
      any_order_rewritten = true;
      break;
    }
  }
  const std::vector<BoundOrderByItem>* effective_order_by = &sort.order_by;
  if (any_order_rewritten) {
    rewritten_order_by.reserve(sort.order_by.size());
    for (const BoundOrderByItem& item : sort.order_by) {
      auto rw = RewriteBm25CallsOverLogicalChild(item.expr.get(),
                                                 sort.children[0].get(),
                                                 lctx.opt_ctx.snapshot_read_ts);
      rewritten_order_by.push_back(BoundOrderByItem{
          .expr = (rw != nullptr) ? std::move(rw) : item.expr->Clone(),
          .is_desc = item.is_desc,
          .nulls_first = item.nulls_first,
      });
    }
    effective_order_by = &rewritten_order_by;
  }

  auto order_by_res =
      LowerOrderByItems(*effective_order_by, slots_res.value(), lctx);
  if (!order_by_res.ok()) {
    return order_by_res.status();
  }

  phys = std::make_unique<PhysicalSortNode>(std::move(order_by_res).value(),
                                            std::move(child.value().node));
  AnnotateNodeCost(phys.get(), lctx, LookupLogicalProps(sort, lctx));
  return LoweredPlan{std::move(phys), std::move(out_props)};
}

Result<LoweredPlan> LowerLimitNode(const LogicalLimit& lim,
                                   const OrderSpec& required_order,
                                   std::optional<double> enclosing_limit_rows,
                                   const LowerContext& lctx,
                                   bool zero_output_cols) {
  std::unique_ptr<PhysicalPlanNode> phys;
  PhysicalProperties out_props;
  if (lim.children.size() != 1 || lim.children[0] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Planner: LogicalLimit expected 1 child");
  }

  // Compute combined static `offset + limit` fetch bound so downstream
  // ordered index scans and joins price streaming early-stop accurately.
  std::optional<double> child_limit_rows = enclosing_limit_rows;
  const auto const_limit = CostModel::ExtractConstLimitValue(lim.limit.get());
  const auto const_offset =
      (lim.offset == nullptr)
          ? std::optional<int64_t>{0}
          : CostModel::ExtractConstLimitValue(lim.offset.get());
  if (const_limit.has_value() && const_offset.has_value()) {
    // Under an enclosing `LIMIT K`, an inner `OFFSET N LIMIT M` must still
    // skip all `N` rows before delivering `min(K, M)` rows!
    const double eff_limit =
        enclosing_limit_rows.has_value()
            ? std::min(*enclosing_limit_rows, static_cast<double>(*const_limit))
            : static_cast<double>(*const_limit);
    child_limit_rows = static_cast<double>(*const_offset) + eff_limit;
  } else if (!const_limit.has_value() && const_offset.has_value() &&
             enclosing_limit_rows.has_value()) {
    child_limit_rows =
        static_cast<double>(*const_offset) + *enclosing_limit_rows;
  }

  // Compute small bounded `limit + offset` batch cap (`1..16`)
  // adaptive `DataChunk` sizing on unfiltered pass-through leaf scans.
  size_t small_batch_cap = 0;
  if (const_limit.has_value() && const_offset.has_value() &&
      *const_limit >= 0 && *const_offset >= 0 &&
      *const_limit <= static_cast<int64_t>(kMaxSmallLimitBatchCap) &&
      *const_offset <=
          static_cast<int64_t>(kMaxSmallLimitBatchCap) - *const_limit) {
    const size_t total = static_cast<size_t>(*const_limit + *const_offset);
    if (total >= 1 && total <= kMaxSmallLimitBatchCap) {
      small_batch_cap = total;
    }
  }

  // Lower `LIMIT` / `OFFSET` expressions against an empty `SlotMap{}`:
  // parameters and uncorrelated scalar subqueries pass cleanly (and get
  // eagerly pre-planned) while any illegal local `BoundColumnRefExpr`
  // fails fast at physical planning.
  const SlotMap empty_slots;
  auto limit_expr_res =
      LowerBoundExprToPhysical(lim.limit.get(), empty_slots, lctx);
  if (!limit_expr_res.ok()) {
    return limit_expr_res.status();
  }
  auto offset_expr_res =
      LowerBoundExprToPhysical(lim.offset.get(), empty_slots, lctx);
  if (!offset_expr_res.ok()) {
    return offset_expr_res.status();
  }
  auto limit_expr = std::move(limit_expr_res).value();
  auto offset_expr = std::move(offset_expr_res).value();

  // TopN Fusion (`PhysicalTopNNode`):
  // Eligible ONLY when `lim.limit != nullptr` (never pure `OFFSET`) and
  // the child matches:
  //   - Pattern 1: `LogicalLimit(LogicalSort(X))`
  //   - Pattern 2: `LogicalLimit(StripProjection(LogicalSort(X)))` where
  //     every projection expression is a pure `BoundColumnRefExpr` over
  //     `sort->bindings` (allowing `StripProjection` to pull ABOVE `TopN`
  //     so it runs on `<= limit` rows instead of all `N` rows).
  // Precedence: if `X` already satisfies `sort->order_by` (e.g. via
  // Forward/Backward IndexScan or PK SeqScan), emit `PhysicalLimitNode`
  // directly with `Sort` completely eliminated!
  if (lim.limit != nullptr) {
    const LogicalSort* fused_sort = nullptr;
    const LogicalProjection* strip_proj = nullptr;

    if (lim.children[0]->kind == LogicalPlanKind::SORT) {
      fused_sort = static_cast<const LogicalSort*>(lim.children[0].get());
    } else if (lim.children[0]->kind == LogicalPlanKind::PROJECTION) {
      const auto* proj =
          static_cast<const LogicalProjection*>(lim.children[0].get());
      if (proj->children.size() == 1 && proj->children[0] != nullptr &&
          proj->children[0]->kind == LogicalPlanKind::SORT) {
        const auto* inner_sort =
            static_cast<const LogicalSort*>(proj->children[0].get());
        ankerl::unordered_dense::set<ColumnBinding> sort_binding_set(
            inner_sort->bindings.begin(), inner_sort->bindings.end());
        bool all_strip_refs = true;
        for (const auto& e : proj->expressions) {
          if (e == nullptr || e->kind != BoundExprKind::COLUMN_REF) {
            all_strip_refs = false;
            break;
          }
          const auto& ref = static_cast<const BoundColumnRefExpr&>(*e);
          if (!ref.binding.IsValid() ||
              !sort_binding_set.contains(ref.binding)) {
            all_strip_refs = false;
            break;
          }
        }
        if (all_strip_refs) {
          strip_proj = proj;
          fused_sort = inner_sort;
        }
      }
    }

    if (fused_sort != nullptr && fused_sort->children.size() == 1 &&
        fused_sort->children[0] != nullptr) {
      const std::optional<OrderSpec> sort_order_opt =
          OrderSpecFromOrderByItems(fused_sort->order_by);
      const OrderSpec child_req =
          sort_order_opt.has_value() ? *sort_order_opt : OrderSpec{};

      auto sort_child_res = LowerLogicalNode(*fused_sort->children[0],
                                             child_req, child_limit_rows, lctx,
                                             /*zero_output_cols=*/false);
      if (!sort_child_res.ok()) {
        return sort_child_res.status();
      }

      LoweredPlan sort_child = std::move(sort_child_res).value();

      // Precedence: if child ALREADY satisfies `sort_order_opt`, eliminate
      // `Sort` completely and emit streaming `PhysicalLimitNode`!
      if (sort_order_opt.has_value() &&
          OrderSatisfies(sort_child.props, *sort_order_opt)) {
        std::unique_ptr<PhysicalPlanNode> lim_child =
            std::move(sort_child.node);
        PhysicalProperties lim_props = std::move(sort_child.props);

        if (strip_proj != nullptr) {
          auto slots_res =
              BuildSlotMap(fused_sort->bindings, "LogicalProjection");
          if (!slots_res.ok()) {
            return slots_res.status();
          }
          auto exprs_res = LowerBoundExprListToPhysical(
              strip_proj->expressions, slots_res.value(), lctx);
          if (!exprs_res.ok()) {
            return exprs_res.status();
          }
          lim_props = PropagateProjectionProperties(lim_props, *strip_proj);
          auto proj_node = std::make_unique<PhysicalProjectionNode>(
              std::move(exprs_res).value(), strip_proj->schema,
              std::move(lim_child));
          AnnotateNodeCost(proj_node.get(), lctx,
                           LookupLogicalProps(*strip_proj, lctx));
          lim_child = std::move(proj_node);
        }

        auto lim_node = std::make_unique<PhysicalLimitNode>(
            std::move(limit_expr), std::move(offset_expr),
            std::move(lim_child));
        if (small_batch_cap > 0 && !lim_node->children.empty()) {
          PropagateSmallLimitBatchCap(lim_node->children[0].get(),
                                      small_batch_cap);
        }
        AnnotateNodeCost(lim_node.get(), lctx, LookupLogicalProps(lim, lctx));
        return LoweredPlan{std::move(lim_node), std::move(lim_props)};
      }

      // Otherwise fuse `Limit + Sort` into bounded `PhysicalTopNNode`,
      // pulling any hidden-sort-column `StripProjection` above `TopN`!
      auto sort_slots_res =
          BuildSlotMap(fused_sort->children[0]->bindings, "LogicalSort");
      if (!sort_slots_res.ok()) {
        return sort_slots_res.status();
      }

      PhysicalProperties topn_props =
          DeriveSortProperties(sort_child.props, fused_sort->order_by);

      std::vector<BoundOrderByItem> rewritten_topn_order;
      bool any_topn_rewritten = false;
      for (const BoundOrderByItem& item : fused_sort->order_by) {
        if (RewriteBm25CallsOverLogicalChild(
                item.expr.get(), fused_sort->children[0].get(),
                lctx.opt_ctx.snapshot_read_ts) != nullptr) {
          any_topn_rewritten = true;
          break;
        }
      }
      const std::vector<BoundOrderByItem>* eff_topn_order =
          &fused_sort->order_by;
      if (any_topn_rewritten) {
        rewritten_topn_order.reserve(fused_sort->order_by.size());
        for (const BoundOrderByItem& item : fused_sort->order_by) {
          auto rw = RewriteBm25CallsOverLogicalChild(
              item.expr.get(), fused_sort->children[0].get(),
              lctx.opt_ctx.snapshot_read_ts);
          rewritten_topn_order.push_back(BoundOrderByItem{
              .expr = (rw != nullptr) ? std::move(rw) : item.expr->Clone(),
              .is_desc = item.is_desc,
              .nulls_first = item.nulls_first,
          });
        }
        eff_topn_order = &rewritten_topn_order;
      }

      auto order_by_res =
          LowerOrderByItems(*eff_topn_order, sort_slots_res.value(), lctx);
      if (!order_by_res.ok()) {
        return order_by_res.status();
      }

      auto topn_node = std::make_unique<PhysicalTopNNode>(
          std::move(order_by_res).value(), std::move(limit_expr),
          std::move(offset_expr), std::move(sort_child.node));
      AnnotateNodeCost(topn_node.get(), lctx, LookupLogicalProps(lim, lctx));

      LoweredPlan standard_plan{std::move(topn_node), std::move(topn_props)};

      if (strip_proj != nullptr) {
        auto proj_slots_res =
            BuildSlotMap(fused_sort->bindings, "LogicalProjection");
        if (!proj_slots_res.ok()) {
          return proj_slots_res.status();
        }
        auto exprs_res = LowerBoundExprListToPhysical(
            strip_proj->expressions, proj_slots_res.value(), lctx);
        if (!exprs_res.ok()) {
          return exprs_res.status();
        }
        PhysicalProperties proj_props =
            PropagateProjectionProperties(standard_plan.props, *strip_proj);
        auto proj_node = std::make_unique<PhysicalProjectionNode>(
            std::move(exprs_res).value(), strip_proj->schema,
            std::move(standard_plan.node));
        AnnotateNodeCost(proj_node.get(), lctx, LookupLogicalProps(lim, lctx));
        standard_plan =
            LoweredPlan{std::move(proj_node), std::move(proj_props)};
      }

      // 3-way CBO hybrid competition: compete `PhysicalVectorIndexScanNode`
      // and `PhysicalBm25IndexScanNode` against the best standard TopN plan
      // (`B-Tree IndexScan + TopN` or `PAX/RowStore SeqScan + TopN`) using
      // unified `CostModel` pricing.
      auto vec_cand_res = TryBuildVectorIndexCandidate(
          lim, *fused_sort, strip_proj, const_limit, const_offset, lctx);
      if (!vec_cand_res.ok()) {
        return vec_cand_res.status();
      }
      if (vec_cand_res.value().has_value()) {
        LoweredPlan vec_plan = std::move(*vec_cand_res.value());
        if (vec_plan.node != nullptr && standard_plan.node != nullptr &&
            vec_plan.node->estimated_cost <
                standard_plan.node->estimated_cost) {
          return vec_plan;
        }
      }

      auto bm25_cand_res = TryBuildBm25TopKCandidate(
          lim, *fused_sort, strip_proj, const_limit, const_offset, lctx);
      if (!bm25_cand_res.ok()) {
        return bm25_cand_res.status();
      }
      if (bm25_cand_res.value().has_value()) {
        LoweredPlan bm25_plan = std::move(*bm25_cand_res.value());
        if (bm25_plan.node != nullptr && standard_plan.node != nullptr &&
            bm25_plan.node->estimated_cost <
                standard_plan.node->estimated_cost) {
          return bm25_plan;
        }
      }

      if (const_limit.has_value() && const_offset.has_value() &&
          *const_limit > 0 && *const_offset >= 0) {
        auto trigram_cand_res = TryBuildTrigramTopKCandidate(
            lim, *fused_sort, strip_proj, static_cast<uint64_t>(*const_limit),
            static_cast<uint64_t>(*const_offset), lctx);
        if (!trigram_cand_res.ok()) {
          return trigram_cand_res.status();
        }
        if (trigram_cand_res.value().has_value()) {
          LoweredPlan trigram_plan = std::move(*trigram_cand_res.value());
          if (trigram_plan.node != nullptr && standard_plan.node != nullptr &&
              trigram_plan.node->estimated_cost <
                  standard_plan.node->estimated_cost) {
            return trigram_plan;
          }
        }
      }

      return standard_plan;
    }
  }

  auto child = LowerSingleChild(lim, "LogicalLimit", required_order,
                                child_limit_rows, lctx, zero_output_cols);
  if (!child.ok()) {
    return child.status();
  }

  out_props = std::move(child.value().props);
  phys = std::make_unique<PhysicalLimitNode>(std::move(limit_expr),
                                             std::move(offset_expr),
                                             std::move(child.value().node));
  if (small_batch_cap > 0 && !phys->children.empty()) {
    PropagateSmallLimitBatchCap(phys->children[0].get(), small_batch_cap);
  }
  AnnotateNodeCost(phys.get(), lctx, LookupLogicalProps(lim, lctx));
  return LoweredPlan{std::move(phys), std::move(out_props)};
}

}  // namespace rocksql::physical_opt_detail
