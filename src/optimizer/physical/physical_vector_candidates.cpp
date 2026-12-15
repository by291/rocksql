// =============================================================================
// optimizer/physical/physical_vector_candidates.cpp — HNSW Vector Scan Candidates
// =============================================================================
//
// Matches Top-K nearest-neighbor vector search patterns (`ORDER BY
// l2_distance|cosine_distance|neg_inner_product(emb, q) ASC LIMIT k [OFFSET o]`)
// and constructs costed `PhysicalVectorIndexScanNode` candidates competing in
// `LowerLimitNode`'s 3-way CBO search.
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
#include "function/scalar_function.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/physical_properties.hpp"
#include "optimizer/physical/physical_expr_lowering.hpp"
#include "optimizer/physical/physical_lowering_helpers.hpp"
#include "optimizer/rewrites/outer_join_simplify.hpp"
#include "plan/physical_expr.hpp"

namespace rocksql::physical_opt_detail {
namespace {

using planner_detail::AnnotateNodeCost;
using planner_detail::LookupLogicalProps;
using planner_detail::LowerContext;
using planner_detail::SlotMap;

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

}  // namespace

// -----------------------------------------------------------------------------
// HNSW Top-K Nearest-Neighbor Candidate Builder
// -----------------------------------------------------------------------------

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

}  // namespace rocksql::physical_opt_detail
