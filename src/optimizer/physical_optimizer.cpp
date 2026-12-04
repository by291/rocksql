// =============================================================================
// optimizer/physical_optimizer.cpp — Dedicated Physical Optimization Pass
// =============================================================================
//
// Implements `PhysicalOptimizer::Optimize`, hosting all physical search,
// order-aware leaf scan enumeration, join algorithm competition (`HashJoin` vs
// `MergeJoin` vs `NestedLoopJoin`), sort elimination & `TopN` fusion, window
// sort elimination, streaming ordered aggregation & distinct (`StreamAgg` /
// `SortedDistinct`), `Index-Only MIN/MAX` single-seek optimization, and
// post-lowering Runtime Filter pushdown (`AttachRuntimeFilters`).
// =============================================================================

#include "optimizer/physical_optimizer.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "function/scalar_function.hpp"
#include "optimizer/cost_model.hpp"
#include "optimizer/logical_properties.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_internal.hpp"
#include "optimizer/physical_properties.hpp"
#include "optimizer/selectivity_estimator.hpp"
#include "planner/physical_lowering_helpers.hpp"
#include "planner/planner_internal.hpp"

namespace rocksql {
namespace {

using optimizer_detail::ExprHasVolatileOrSubquery;
using planner_detail::AnnotateNodeCost;
using planner_detail::BuildSlotMap;
using planner_detail::CloneAggList;
using planner_detail::CloneOrderByItems;
using planner_detail::CloneUpdateAssignments;
using planner_detail::LowerContext;
using planner_detail::ResolveIndexScanSpecRanges;
using planner_detail::ResolvePhysicalExpr;
using planner_detail::ResolvePhysicalExprList;
using planner_detail::SlotMap;

// Lowered physical subtree paired with its bottom-up `PhysicalProperties`
// expressed in the corresponding `LogicalPlanNode::bindings` space.
struct LoweredPlan {
  std::unique_ptr<PhysicalPlanNode> node;
  PhysicalProperties props;
};

Result<LoweredPlan> LowerLogicalNode(
    const LogicalPlanNode& logical, const OrderSpec& required_order,
    std::optional<double> enclosing_limit_rows, const LowerContext& lctx);

// -----------------------------------------------------------------------------
// Join Lowering & Child Validation Helpers
// -----------------------------------------------------------------------------

JoinType FlipOuterJoinType(JoinType jt) noexcept {
  switch (jt) {
    case JoinType::LEFT:
      return JoinType::RIGHT;
    case JoinType::RIGHT:
      return JoinType::LEFT;
    case JoinType::INNER:
    case JoinType::FULL:
    case JoinType::CROSS:
    case JoinType::SEMI:
    case JoinType::ANTI:
    case JoinType::MARK:
    case JoinType::SINGLE:
      return jt;
  }
  return jt;
}

// Returns true iff `expr` references at least one binding and all referenced
// bindings belong exclusively to `allowed_slots`.
bool ExprUsesOnlyBindings(const BoundExpr* expr, const SlotMap& allowed_slots) {
  std::unordered_set<ColumnBinding> refs;
  CollectReferencedBindings(expr, &refs);
  if (refs.empty()) {
    return false;
  }
  for (const ColumnBinding& b : refs) {
    if (!allowed_slots.contains(b)) {
      return false;
    }
  }
  return true;
}


// Prices a candidate leaf plan under an enclosing `required_order` and optional
// constant `enclosing_limit_rows`:
//   - When `satisfies_order == true`, no parent `Sort`/`TopN` is needed and
//     streaming `LIMIT` early-stop prorates run cost.
//   - When `satisfies_order == false`, the parent must pay `TopN` (under
//     `LIMIT`) or full `Sort` above the candidate.
double ComputeEffectiveOrderedCost(
    const PhysicalPlanNode& node, bool satisfies_order,
    std::optional<double> enclosing_limit_rows,
    const LowerContext& lctx) {
  const CostParameters& cost_params = lctx.opt_ctx.config.cost;
  const CostEstimate est{node.estimated_rows, node.estimated_cost,
                         node.estimated_startup_cost};
  if (satisfies_order) {
    if (enclosing_limit_rows.has_value()) {
      return CostModel::EstimateBoundedLimitCost(est, *enclosing_limit_rows)
          .cost;
    }
    return est.cost;
  }

  const double row_width =
      (node.estimated_row_width_bytes > 0.0)
          ? node.estimated_row_width_bytes
          : CostModel::EstimateSchemaRowWidthBytes(
                node.schema,
                CostModel::ResolvePhysicalColumnSources(node, lctx.opt_ctx));
  const bool child_par =
      CostModel::PhysicalSubtreeHasParallelSource(node, &lctx.opt_ctx);
  if (enclosing_limit_rows.has_value()) {
    return CostModel::EstimateTopNHeapCost(
               est, *enclosing_limit_rows, cost_params, row_width,
               lctx.opt_ctx.config.work_mem_bytes,
               lctx.opt_ctx.config.max_parallel_workers, child_par)
        .cost;
  }
  return CostModel::EstimateSortCost(
             est, cost_params, row_width, lctx.opt_ctx.config.work_mem_bytes,
             lctx.opt_ctx.config.max_parallel_workers, child_par)
      .cost;
}

// Lowers a `LogicalIndexScan` (optionally wrapped by `enclosing_filter`),
// flipping `scan_direction` and/or single-column `unique_nulls_first` when
// doing so satisfies `required_order` at zero additional scan cost.
Result<LoweredPlan> LowerIndexScanLeaf(const LogicalIndexScan& scan,
                                       const LogicalFilter* enclosing_filter,
                                       const OrderSpec& required_order,
                                       const LowerContext& lctx) {
  IndexScanSpec phys_spec = scan.spec.Clone();
  if (Status st = ResolveIndexScanSpecRanges(&phys_spec, lctx); !st.ok()) {
    return st;
  }

  auto scan_node = std::make_unique<PhysicalIndexScanNode>(
      scan.table, std::move(phys_spec), scan.projected_col_indices,
      scan.schema);
  AnnotateNodeCost(scan_node.get(), lctx);

  PhysicalProperties base_props;
  if (scan.table != nullptr) {
    base_props = DeriveIndexScanProperties(*scan.table, scan_node->spec,
                                           scan.projected_col_indices,
                                           scan.bindings);
  }

  // If `required_order` is not yet satisfied, probe direction / single-column
  // unique NULL-partition flips on the exact same index (preserving all bounds
  // and identical scan cost).
  if (!required_order.Empty() && scan.table != nullptr) {
    PhysicalProperties check_props =
        (enclosing_filter != nullptr)
            ? PropagateFilterProperties(base_props,
                                        enclosing_filter->predicate.get())
            : base_props;

    if (!OrderSatisfies(check_props, required_order)) {
      const bool is_single_col_unique =
          scan_node->spec.index.has_value() &&
          scan_node->spec.index->is_unique &&
          scan_node->spec.index->key_columns.size() == 1;

      std::vector<std::pair<ScanDirection, std::optional<bool>>> variants;
      if (is_single_col_unique) {
        // Prefer `unique_nulls_first = false` (non-NULL `0x01` partition first)
        // ahead of `true` so null-rejecting filters (`WHERE u IS NOT NULL`)
        // never scan the `0x00` NULL partition before hitting non-NULL rows!
        variants.emplace_back(ScanDirection::BACKWARD, false);
        variants.emplace_back(ScanDirection::FORWARD, false);
        variants.emplace_back(ScanDirection::BACKWARD, true);
        variants.emplace_back(ScanDirection::FORWARD, true);
      } else {
        variants.emplace_back(ScanDirection::BACKWARD, std::nullopt);
        variants.emplace_back(ScanDirection::FORWARD, std::nullopt);
      }

      const ScanDirection orig_dir = scan_node->spec.scan_direction;
      const std::optional<bool> orig_unf = scan_node->spec.unique_nulls_first;
      bool matched = false;

      for (const auto& [dir, unf] : variants) {
        scan_node->spec.scan_direction = dir;
        scan_node->spec.unique_nulls_first = unf;
        PhysicalProperties cand_props = DeriveIndexScanProperties(
            *scan.table, scan_node->spec, scan.projected_col_indices,
            scan.bindings);
        PhysicalProperties cand_post =
            (enclosing_filter != nullptr)
                ? PropagateFilterProperties(cand_props,
                                            enclosing_filter->predicate.get())
                : cand_props;
        if (OrderSatisfies(cand_post, required_order)) {
          base_props = std::move(cand_props);
          matched = true;
          break;
        }
      }

      if (!matched) {
        scan_node->spec.scan_direction = orig_dir;
        scan_node->spec.unique_nulls_first = orig_unf;
      }
    }
  }

  if (enclosing_filter == nullptr) {
    return LoweredPlan{std::move(scan_node), std::move(base_props)};
  }

  auto slots_res = BuildSlotMap(scan.bindings, "LogicalFilter");
  if (!slots_res.ok()) {
    return slots_res.status();
  }
  auto pred = enclosing_filter->predicate ? enclosing_filter->predicate->Clone()
                                          : nullptr;
  if (Status st = ResolvePhysicalExpr(pred.get(), slots_res.value(), lctx);
      !st.ok()) {
    return st;
  }

  auto filter_node = std::make_unique<PhysicalFilterNode>(
      std::move(pred), enclosing_filter->schema, std::move(scan_node));
  AnnotateNodeCost(filter_node.get(), lctx);

  PhysicalProperties out_props = PropagateFilterProperties(
      base_props, enclosing_filter->predicate.get());
  return LoweredPlan{std::move(filter_node), std::move(out_props)};
}

// Lowers a `LogicalGet` (optionally wrapped by `enclosing_filter`). When an
// ancestor requests `required_order` that the baseline `SeqScan` does not
// satisfy, enumerates PK + snapshot-visible secondary indexes in `FORWARD` /
// `BACKWARD` (and single-column unique `unique_nulls_first`) modes and picks
// the strictly lowest effective cost plan (`IndexScan [+ Filter]` vs
// `SeqScan [+ Filter] + Sort/TopN`, factoring in `enclosing_limit_rows`).
Result<LoweredPlan> LowerGetLeaf(const LogicalGet& get,
                                 const LogicalFilter* enclosing_filter,
                                 const OrderSpec& required_order,
                                 std::optional<double> enclosing_limit_rows,
                                 const LowerContext& lctx) {
  auto seq_node = std::make_unique<PhysicalSeqScanNode>(
      get.table, get.projected_col_indices, get.schema);
  PhysicalSeqScanNode* seq_ptr = seq_node.get();
  AnnotateNodeCost(seq_node.get(), lctx);

  PhysicalProperties base_props = DeriveSeqScanProperties(get);
  std::unique_ptr<PhysicalPlanNode> base_node = std::move(seq_node);

  std::optional<SlotMap> get_slots;
  if (enclosing_filter != nullptr) {
    auto slots_res = BuildSlotMap(get.bindings, "LogicalFilter");
    if (!slots_res.ok()) {
      return slots_res.status();
    }
    get_slots = std::move(slots_res).value();

    auto pred = enclosing_filter->predicate
                    ? enclosing_filter->predicate->Clone()
                    : nullptr;
    if (Status st = ResolvePhysicalExpr(pred.get(), *get_slots, lctx);
        !st.ok()) {
      return st;
    }

    auto filter_node = std::make_unique<PhysicalFilterNode>(
        std::move(pred), enclosing_filter->schema, std::move(base_node));
    AnnotateNodeCost(filter_node.get(), lctx);
    base_node = std::move(filter_node);
    base_props = PropagateFilterProperties(base_props,
                                           enclosing_filter->predicate.get());
  }

  // Fast path: no ordering requested, index scans disabled, table metadata
  // unavailable, or baseline PK-ordered `SeqScan` already satisfies order
  // while `enable_seqscan` is ON. When `enable_seqscan == false` and
  // `enable_indexscan == true`, still evaluate ordered `IndexScan` candidates
  // (including PK `IndexScan`) so they beat `SeqScan + disable_cost`.
  const OptimizerToggles& toggles = lctx.opt_ctx.config.toggles;
  const CostParameters& cost_params = lctx.opt_ctx.config.cost;
  const bool base_satisfies_order = OrderSatisfies(base_props, required_order);
  if (!required_order.Empty() && base_satisfies_order) {
    seq_ptr->preserve_order = true;
  }
  if (required_order.Empty() || !toggles.enable_indexscan ||
      get.table == nullptr ||
      (base_satisfies_order && toggles.enable_seqscan)) {
    return LoweredPlan{std::move(base_node), std::move(base_props)};
  }

  const BoundExpr* filter_pred =
      (enclosing_filter != nullptr) ? enclosing_filter->predicate.get()
                                    : nullptr;

  double best_cost =
      ComputeEffectiveOrderedCost(*base_node, base_satisfies_order,
                                  enclosing_limit_rows, lctx) +
      (toggles.enable_seqscan ? 0.0 : cost_params.disable_cost);
  LoweredPlan best_plan{std::move(base_node), std::move(base_props)};

  // Collect candidate access paths: explicit Primary Key + snapshot-visible
  // secondary indexes (`created_commit_ts <= snapshot_read_ts`).
  std::vector<std::optional<IndexCatalogEntry>> candidates;
  if (!get.table->has_hidden_rowid && !get.table->pk_col_indices.empty()) {
    candidates.push_back(std::nullopt);
  }
  for (const IndexCatalogEntry& idx : get.table->indexes) {
    if (idx.created_commit_ts > lctx.opt_ctx.snapshot_read_ts) {
      continue;
    }
    candidates.push_back(idx);
  }

  for (const std::optional<IndexCatalogEntry>& idx_opt : candidates) {
    auto base_cand = BuildIndexCandidateForOrder(
        get, filter_pred, idx_opt, ScanDirection::FORWARD, std::nullopt,
        lctx.opt_ctx.catalog, cost_params,
        SelectivityConfigFrom(lctx.opt_ctx.config));
    if (!base_cand.has_value()) {
      continue;
    }

    const bool is_single_col_unique =
        idx_opt.has_value() && idx_opt->is_unique &&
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
      IndexScanSpec phys_spec = base_cand->spec.Clone();
      if (Status st = ResolveIndexScanSpecRanges(&phys_spec, lctx); !st.ok()) {
        return st;
      }

      std::unique_ptr<PhysicalPlanNode> cand_node =
          std::make_unique<PhysicalIndexScanNode>(
              get.table, std::move(phys_spec), get.projected_col_indices,
              get.schema);
      AnnotateNodeCost(cand_node.get(), lctx);

      if (base_cand->residual_predicate != nullptr) {
        if (!get_slots.has_value()) {
          auto slots_res = BuildSlotMap(get.bindings, "LogicalFilter");
          if (!slots_res.ok()) {
            return slots_res.status();
          }
          get_slots = std::move(slots_res).value();
        }
        auto res_pred = base_cand->residual_predicate->Clone();
        if (Status st = ResolvePhysicalExpr(res_pred.get(), *get_slots, lctx);
            !st.ok()) {
          return st;
        }
        auto res_filter = std::make_unique<PhysicalFilterNode>(
            std::move(res_pred), enclosing_filter->schema,
            std::move(cand_node));
        AnnotateNodeCost(res_filter.get(), lctx);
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

// Validates that a unary logical operator has exactly 1 non-null child and
// recursively lowers that child into a physical node + properties.
Result<LoweredPlan> LowerSingleChild(const LogicalPlanNode& logical,
                                     std::string_view node_label,
                                     const OrderSpec& required_order,
                                     std::optional<double> enclosing_limit_rows,
                                     const LowerContext& lctx) {
  if (logical.children.size() != 1 || logical.children[0] == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Planner: " + std::string(node_label) + " expected 1 child");
  }
  return LowerLogicalNode(*logical.children[0], required_order,
                          enclosing_limit_rows, lctx);
}

// Returns the underlying `BoundColumnRefExpr` if `expr` is either a direct
// `BoundColumnRefExpr` with a valid `ColumnBinding` or a strictly
// order-preserving lossless widening cast (`INT4 -> INT8`).
const BoundColumnRefExpr* AsOrderPreservingColRef(
    const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return nullptr;
  }
  if (expr->kind == BoundExprKind::COLUMN_REF) {
    const auto* ref = static_cast<const BoundColumnRefExpr*>(expr);
    return ref->binding.IsValid() ? ref : nullptr;
  }
  if (expr->kind == BoundExprKind::CAST) {
    const auto& cast = static_cast<const BoundCastExpr&>(*expr);
    if (cast.return_type.id == TypeId::INT8 && cast.arg != nullptr &&
        cast.arg->return_type.id == TypeId::INT4 &&
        cast.arg->kind == BoundExprKind::COLUMN_REF) {
      const auto* ref = static_cast<const BoundColumnRefExpr*>(cast.arg.get());
      return ref->binding.IsValid() ? ref : nullptr;
    }
  }
  return nullptr;
}

// Returns true iff `node` contains a nested `LogicalJoin` anywhere below it.
bool SubtreeContainsJoin(const LogicalPlanNode* node) noexcept {
  if (node == nullptr) {
    return false;
  }
  if (node->kind == LogicalPlanKind::JOIN) {
    return true;
  }
  for (const auto& ch : node->children) {
    if (SubtreeContainsJoin(ch.get())) {
      return true;
    }
  }
  return false;
}

// Counts `PhysicalSeqScanNode` leaves under `node` so join-operator competition
// can charge `disable_cost` per disabled sequential scan without mutating
// `PhysicalPlanNode::estimated_cost` (keeping `EXPLAIN` and Plan Cache clean).
size_t CountPhysicalSeqScans(const PhysicalPlanNode* node) noexcept {
  if (node == nullptr) {
    return 0;
  }
  size_t count = (node->kind == PhysicalPlanKind::SEQ_SCAN) ? 1 : 0;
  for (const auto& ch : node->children) {
    count += CountPhysicalSeqScans(ch.get());
  }
  return count;
}

// Wraps `child` in an explicit `PhysicalSortNode` over resolved `key_exprs`
// and `key_order_specs` and annotates its CBO cost.
std::unique_ptr<PhysicalPlanNode> WrapChildWithMergeSort(
    std::unique_ptr<PhysicalPlanNode> child,
    const std::vector<std::unique_ptr<BoundExpr>>& resolved_keys,
    const std::vector<MergeKeyOrder>& key_order_specs,
    const LowerContext& lctx) {
  std::vector<BoundOrderByItem> sort_items;
  sort_items.reserve(resolved_keys.size());
  for (size_t i = 0; i < resolved_keys.size(); ++i) {
    sort_items.push_back(BoundOrderByItem{
        resolved_keys[i] ? resolved_keys[i]->Clone() : nullptr,
        key_order_specs[i].is_desc, key_order_specs[i].nulls_first});
  }
  auto sort_node =
      std::make_unique<PhysicalSortNode>(std::move(sort_items), std::move(child));
  AnnotateNodeCost(sort_node.get(), lctx);
  return sort_node;
}

// Lowers a `LogicalJoin` into the lowest-cost physical operator among:
//   - `PhysicalNestedLoopJoinNode` (for `CROSS` and pure non-equi joins),
//   - `PhysicalHashJoinNode` (with build/probe orientation chosen by cardinality),
//   - Streaming `PhysicalMergeJoinNode` (eligible for all 6 join types whenever
//     typed equi-keys exist, aligning key order with `required_order` and
//     factoring in downstream Sort-avoidance & `enclosing_limit_rows`).
Result<LoweredPlan> LowerJoinNode(const LogicalJoin& join,
                                  const OrderSpec& required_order,
                                  std::optional<double> enclosing_limit_rows,
                                  const LowerContext& lctx) {
  if (join.children.size() < 2 || join.children[0] == nullptr ||
      join.children[1] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Planner: LogicalJoin expected 2 children");
  }

  auto left_slots_res =
      BuildSlotMap(join.children[0]->bindings, "LogicalJoin.left");
  if (!left_slots_res.ok()) {
    return left_slots_res.status();
  }
  auto right_slots_res =
      BuildSlotMap(join.children[1]->bindings, "LogicalJoin.right");
  if (!right_slots_res.ok()) {
    return right_slots_res.status();
  }

  const SlotMap& left_slots = left_slots_res.value();
  const SlotMap& right_slots = right_slots_res.value();

  // Residual conditions and NestedLoopJoin predicates ALWAYS evaluate over
  // `logical_left || logical_right`, independent of Build/Probe flip or
  // `SEMI`/`ANTI` output truncation.
  std::vector<ColumnBinding> combined_bindings = join.children[0]->bindings;
  combined_bindings.insert(combined_bindings.end(),
                           join.children[1]->bindings.begin(),
                           join.children[1]->bindings.end());
  auto combined_slots_res =
      BuildSlotMap(combined_bindings, "LogicalJoin.combined");
  if (!combined_slots_res.ok()) {
    return combined_slots_res.status();
  }
  const SlotMap& combined_slots = combined_slots_res.value();

  // Partition `ON` conjuncts into logical equi-join `(left_key, right_key)`
  // pairs (`=` with `null_safe = false`, or `IS NOT DISTINCT FROM` with
  // `null_safe = true`) vs residual non-equi filter predicates using stable
  // `ColumnBinding`s.
  std::vector<std::unique_ptr<BoundExpr>> logical_left_keys;
  std::vector<std::unique_ptr<BoundExpr>> logical_right_keys;
  std::vector<bool> logical_null_safe_keys;
  std::vector<std::unique_ptr<BoundExpr>> logical_residual;
  bool mark_uncorrelated_equi = false;

  if (join.join_type != JoinType::CROSS && join.condition != nullptr) {
    std::vector<const BoundExpr*> conjuncts;
    CollectAndConjunctViews(join.condition.get(), &conjuncts);

    for (const BoundExpr* c : conjuncts) {
      if (c == nullptr) {
        continue;
      }
      if (c->kind == BoundExprKind::BINARY) {
        const auto& bin = static_cast<const BoundBinaryExpr&>(*c);
        const bool is_eq = (bin.op == BinaryOp::EQ);
        const bool is_ndf = (bin.op == BinaryOp::IS_NOT_DISTINCT_FROM);
        if ((is_eq || is_ndf) && bin.left != nullptr && bin.right != nullptr &&
            bin.left->return_type == bin.right->return_type) {
          if (ExprUsesOnlyBindings(bin.left.get(), left_slots) &&
              ExprUsesOnlyBindings(bin.right.get(), right_slots)) {
            logical_left_keys.push_back(bin.left->Clone());
            logical_right_keys.push_back(bin.right->Clone());
            logical_null_safe_keys.push_back(is_ndf);
            continue;
          }
          if (ExprUsesOnlyBindings(bin.left.get(), right_slots) &&
              ExprUsesOnlyBindings(bin.right.get(), left_slots)) {
            logical_left_keys.push_back(bin.right->Clone());
            logical_right_keys.push_back(bin.left->Clone());
            logical_null_safe_keys.push_back(is_ndf);
            continue;
          }
        }
      }
      logical_residual.push_back(c->Clone());
    }
  }

  // Fast path for uncorrelated `IN` / `NOT IN` / `= ANY` `MARK` joins:
  // when `condition == nullptr` and `mark_test_expr` is a single pure `EQ`
  // comparison `(left_expr = right_expr)`, promote it into a `HashJoin [MARK]`
  // key with `mark_uncorrelated_equi = true` (O(1) probe + Grace Hash spill +
  // exact 3VL via `build_row_count` / `build_has_null_key`).
  if (join.join_type == JoinType::MARK && join.condition == nullptr &&
      join.mark_null_aware && join.mark_test_expr != nullptr &&
      join.mark_test_expr->kind == BoundExprKind::BINARY) {
    const auto& bin = static_cast<const BoundBinaryExpr&>(*join.mark_test_expr);
    if (bin.op == BinaryOp::EQ && bin.left != nullptr && bin.right != nullptr &&
        bin.left->return_type == bin.right->return_type) {
      if (ExprUsesOnlyBindings(bin.left.get(), left_slots) &&
          ExprUsesOnlyBindings(bin.right.get(), right_slots)) {
        logical_left_keys.push_back(bin.left->Clone());
        logical_right_keys.push_back(bin.right->Clone());
        logical_null_safe_keys.push_back(false);
        mark_uncorrelated_equi = true;
      } else if (ExprUsesOnlyBindings(bin.left.get(), right_slots) &&
                 ExprUsesOnlyBindings(bin.right.get(), left_slots)) {
        logical_left_keys.push_back(bin.right->Clone());
        logical_right_keys.push_back(bin.left->Clone());
        logical_null_safe_keys.push_back(false);
        mark_uncorrelated_equi = true;
      }
    }
  }

  // Lower unordered baseline children once (used by NLJ, HashJoin, and fast
  // pre-sorted checks for MergeJoin).
  auto left_base_res =
      LowerLogicalNode(*join.children[0], OrderSpec{}, std::nullopt, lctx);
  if (!left_base_res.ok()) {
    return left_base_res.status();
  }
  auto right_base_res =
      LowerLogicalNode(*join.children[1], OrderSpec{}, std::nullopt, lctx);
  if (!right_base_res.ok()) {
    return right_base_res.status();
  }

  LoweredPlan left_base = std::move(left_base_res).value();
  LoweredPlan right_base = std::move(right_base_res).value();

  if (logical_left_keys.empty()) {
    auto nlj_cond = join.condition ? join.condition->Clone() : nullptr;
    if (Status st = ResolvePhysicalExpr(nlj_cond.get(), combined_slots, lctx);
        !st.ok()) {
      return st;
    }
    auto nlj_mark_test =
        join.mark_test_expr ? join.mark_test_expr->Clone() : nullptr;
    if (Status st =
            ResolvePhysicalExpr(nlj_mark_test.get(), combined_slots, lctx);
        !st.ok()) {
      return st;
    }
    auto nlj_node = std::make_unique<PhysicalNestedLoopJoinNode>(
        join.join_type, std::move(nlj_cond), std::move(left_base.node),
        std::move(right_base.node), join.schema, std::move(nlj_mark_test),
        join.mark_null_aware);
    AnnotateNodeCost(nlj_node.get(), lctx);
    return LoweredPlan{std::move(nlj_node), PhysicalProperties{}};
  }

  // Align equi-join key permutation and per-key `{is_desc, nulls_first}` specs
  // with `required_order` when the join type preserves that side's key order.
  const size_t n_keys = logical_left_keys.size();
  std::vector<size_t> key_perm;
  std::vector<MergeKeyOrder> aligned_order_specs;
  key_perm.reserve(n_keys);
  aligned_order_specs.reserve(n_keys);
  std::vector<bool> key_used(n_keys, false);

  const bool left_preserved =
      (join.join_type == JoinType::INNER || join.join_type == JoinType::LEFT ||
       join.join_type == JoinType::SEMI || join.join_type == JoinType::ANTI);
  const bool right_preserved =
      (join.join_type == JoinType::INNER || join.join_type == JoinType::RIGHT);

  for (const OrderKey& req : required_order.keys) {
    // Skip constant keys on the preserved side(s) (`WHERE a.k = 5 ORDER BY
    // a.k ASC, a.y DESC`) instead of prematurely terminating alignment.
    const bool req_is_const =
        (left_preserved &&
         IsBindingConstantInProps(left_base.props, req.binding)) ||
        (right_preserved &&
         IsBindingConstantInProps(right_base.props, req.binding));
    if (req_is_const) {
      continue;
    }

    bool matched = false;
    for (size_t i = 0; i < n_keys; ++i) {
      if (key_used[i]) {
        continue;
      }
      const auto* l_ref = AsOrderPreservingColRef(logical_left_keys[i].get());
      const auto* r_ref = AsOrderPreservingColRef(logical_right_keys[i].get());
      const bool hit_left =
          left_preserved && l_ref != nullptr && l_ref->binding == req.binding;
      const bool hit_right =
          right_preserved && r_ref != nullptr && r_ref->binding == req.binding;
      if (hit_left || hit_right) {
        key_used[i] = true;
        key_perm.push_back(i);
        aligned_order_specs.push_back(
            MergeKeyOrder{req.is_desc, req.nulls_first});
        matched = true;
        break;
      }
    }
    if (!matched) {
      break;
    }
  }
  for (size_t i = 0; i < n_keys; ++i) {
    if (!key_used[i]) {
      key_perm.push_back(i);
      aligned_order_specs.push_back(
          MergeKeyOrder{/*is_desc=*/false, /*nulls_first=*/false});
    }
  }

  // Reorder logical keys to match `key_perm` and construct child `OrderSpec`s
  // for pure `BoundColumnRefExpr` or lossless `INT4 -> INT8` widening-cast key
  // lists (arbitrary expressions always receive an explicit `PhysicalSortNode`).
  std::vector<std::unique_ptr<BoundExpr>> aligned_left_logical;
  std::vector<std::unique_ptr<BoundExpr>> aligned_right_logical;
  aligned_left_logical.reserve(n_keys);
  aligned_right_logical.reserve(n_keys);

  OrderSpec left_merge_req;
  OrderSpec right_merge_req;
  bool left_all_direct_cols = true;
  bool right_all_direct_cols = true;
  bool merge_keys_have_volatile = false;

  for (size_t k = 0; k < n_keys; ++k) {
    const size_t idx = key_perm[k];
    aligned_left_logical.push_back(logical_left_keys[idx]->Clone());
    aligned_right_logical.push_back(logical_right_keys[idx]->Clone());

    if (ExprHasVolatileOrSubquery(aligned_left_logical.back().get()) ||
        ExprHasVolatileOrSubquery(aligned_right_logical.back().get())) {
      merge_keys_have_volatile = true;
    }

    if (const auto* l_ref =
            AsOrderPreservingColRef(aligned_left_logical.back().get())) {
      left_merge_req.keys.push_back(OrderKey{
          l_ref->binding, aligned_order_specs[k].is_desc,
          aligned_order_specs[k].nulls_first});
    } else {
      left_all_direct_cols = false;
    }
    if (const auto* r_ref =
            AsOrderPreservingColRef(aligned_right_logical.back().get())) {
      right_merge_req.keys.push_back(OrderKey{
          r_ref->binding, aligned_order_specs[k].is_desc,
          aligned_order_specs[k].nulls_first});
    } else {
      right_all_direct_cols = false;
    }
  }
  if (!left_all_direct_cols) {
    left_merge_req.keys.clear();
  }
  if (!right_all_direct_cols) {
    right_merge_req.keys.clear();
  }

  // Resolve keys and residual predicate for both HashJoin and MergeJoin.
  auto hash_left_keys = CloneExprList(logical_left_keys);
  auto hash_right_keys = CloneExprList(logical_right_keys);
  auto hash_residual = CloneExprList(logical_residual);
  if (Status st = ResolvePhysicalExprList(hash_left_keys, left_slots, lctx);
      !st.ok()) {
    return st;
  }
  if (Status st = ResolvePhysicalExprList(hash_right_keys, right_slots, lctx);
      !st.ok()) {
    return st;
  }
  if (Status st = ResolvePhysicalExprList(hash_residual, combined_slots, lctx);
      !st.ok()) {
    return st;
  }

  // ---------------------------------------------------------------------------
  // Global Effective-Cost Pricing Across Join Candidates
  // ---------------------------------------------------------------------------
  const OptimizerToggles& toggles = lctx.opt_ctx.config.toggles;
  const CostParameters& cost_params = lctx.opt_ctx.config.cost;

  const CostEstimate l_base_est{left_base.node->estimated_rows,
                                left_base.node->estimated_cost,
                                left_base.node->estimated_startup_cost};
  const CostEstimate r_base_est{right_base.node->estimated_rows,
                                right_base.node->estimated_cost,
                                right_base.node->estimated_startup_cost};

  const auto combined_stat_map = [&]() {
    LogicalColumnStatMap m = CostModel::ResolveLogicalColumnStatMap(
        *join.children[0], lctx.opt_ctx);
    LogicalColumnStatMap rm = CostModel::ResolveLogicalColumnStatMap(
        *join.children[1], lctx.opt_ctx);
    for (auto& [k, v] : rm) {
      m.emplace(k, std::move(v));
    }
    return m;
  }();

  const double left_row_width =
      (left_base.node->estimated_row_width_bytes > 0.0)
          ? left_base.node->estimated_row_width_bytes
          : CostModel::EstimateSchemaRowWidthBytes(
                left_base.node->schema,
                CostModel::ResolvePhysicalColumnSources(*left_base.node,
                                                        lctx.opt_ctx));
  const double right_row_width =
      (right_base.node->estimated_row_width_bytes > 0.0)
          ? right_base.node->estimated_row_width_bytes
          : CostModel::EstimateSchemaRowWidthBytes(
                right_base.node->schema,
                CostModel::ResolvePhysicalColumnSources(*right_base.node,
                                                        lctx.opt_ctx));
  const double join_out_width = std::max(
      CostModel::kTupleHeaderOverheadBytes,
      left_row_width + right_row_width - CostModel::kTupleHeaderOverheadBytes);
  const bool unsafe_join_expr =
      CostModel::ExprHasUnsafeParallel(join.condition.get()) ||
      CostModel::ExprHasUnsafeParallel(join.mark_test_expr.get());
  const bool left_par_eligible =
      !unsafe_join_expr &&
      CostModel::PhysicalSubtreeHasParallelSource(*left_base.node, &lctx.opt_ctx);
  const bool right_par_eligible =
      !unsafe_join_expr && CostModel::PhysicalSubtreeHasParallelSource(
                               *right_base.node, &lctx.opt_ctx);

  auto effective_join_cost = [&](const CostEstimate& est, bool satisfies,
                                 bool output_parallel_eligible) -> double {
    if (!required_order.Empty()) {
      if (satisfies) {
        return enclosing_limit_rows.has_value()
                   ? CostModel::EstimateBoundedLimitCost(est,
                                                         *enclosing_limit_rows)
                         .cost
                   : est.cost;
      }
      return enclosing_limit_rows.has_value()
                 ? CostModel::EstimateTopNHeapCost(
                       est, *enclosing_limit_rows, cost_params, join_out_width,
                       lctx.opt_ctx.config.work_mem_bytes,
                       lctx.opt_ctx.config.max_parallel_workers,
                       output_parallel_eligible)
                       .cost
                 : CostModel::EstimateSortCost(
                       est, cost_params, join_out_width,
                       lctx.opt_ctx.config.work_mem_bytes,
                       lctx.opt_ctx.config.max_parallel_workers,
                       output_parallel_eligible)
                       .cost;
    }
    return enclosing_limit_rows.has_value()
               ? CostModel::EstimateBoundedLimitCost(est, *enclosing_limit_rows)
                     .cost
               : est.cost;
  };

  auto seqscan_penalty = [&](const PhysicalPlanNode* node) noexcept -> double {
    if (toggles.enable_seqscan || node == nullptr) {
      return 0.0;
    }
    return static_cast<double>(CountPhysicalSeqScans(node)) *
           cost_params.disable_cost;
  };
  const double base_seqscan_penalty =
      seqscan_penalty(left_base.node.get()) +
      seqscan_penalty(right_base.node.get());

  const SelectivityConfig sel_cfg = SelectivityConfigFrom(lctx.opt_ctx.config);
  JoinCostContext join_ctx;
  join_ctx.catalog = lctx.opt_ctx.catalog;
  join_ctx.snapshot_read_ts = lctx.opt_ctx.snapshot_read_ts;
  join_ctx.work_mem_bytes = lctx.opt_ctx.config.work_mem_bytes;
  join_ctx.max_parallel_workers = lctx.opt_ctx.config.max_parallel_workers;
  join_ctx.left_width_bytes = left_row_width;
  join_ctx.right_width_bytes = right_row_width;
  join_ctx.left_parallel_eligible = left_par_eligible;
  join_ctx.right_parallel_eligible = right_par_eligible;
  const CostEstimate hash_est = CostModel::EstimateLogicalJoinStep(
      join.join_type, l_base_est, r_base_est, join.condition.get(),
      combined_stat_map, /*is_hash_join=*/true, cost_params, sel_cfg,
      &join_ctx);
  bool hash_build_is_left = true;
  bool hash_spilled = false;
  // Honor DPhyp's Runtime Filter Build/Probe orientation & savings credit when
  // `PREFER_HASH_WITH_RF` is active and `enable_runtime_filter` is enabled.
  std::optional<bool> forced_rf_build;
  if (toggles.enable_runtime_filter &&
      join.order_hint == LogicalJoin::JoinOrderHint::PREFER_HASH_WITH_RF) {
    if (join.join_type == JoinType::INNER || join.join_type == JoinType::LEFT) {
      forced_rf_build = true;
    } else if (join.join_type == JoinType::SEMI ||
               join.join_type == JoinType::RIGHT) {
      forced_rf_build = false;
    }
  }
  const CostEstimate hash_step_est = CostModel::EstimateHashJoinStepCost(
      join.join_type, l_base_est, r_base_est, hash_est.rows, cost_params,
      &join_ctx, forced_rf_build, &hash_build_is_left, &hash_spilled);
  const CostEstimate eff_hash_est =
      forced_rf_build.has_value() ? hash_step_est : hash_est;
  const bool hash_build_outer =
      (join.join_type == JoinType::FULL) ||
      (join.join_type == JoinType::LEFT && hash_build_is_left) ||
      (join.join_type == JoinType::RIGHT && !hash_build_is_left);
  const bool hash_probe_par =
      !hash_build_outer && !hash_spilled &&
      (hash_build_is_left ? right_par_eligible : left_par_eligible);
  const double rf_credit =
      (toggles.enable_runtime_filter &&
       join.order_hint == LogicalJoin::JoinOrderHint::PREFER_HASH_WITH_RF)
          ? std::max(0.0, join.order_hint_credit)
          : 0.0;
  const double hash_eff_cost =
      std::max(0.01,
               effective_join_cost(eff_hash_est, /*satisfies=*/false,
                                   hash_probe_par) -
                   rf_credit) +
      base_seqscan_penalty +
      (toggles.enable_hashjoin ? 0.0 : cost_params.disable_cost);

  // ---------------------------------------------------------------------------
  // Candidate 1: Evaluate Streaming `PhysicalMergeJoinNode`
  // ---------------------------------------------------------------------------
  // Disqualify `MergeJoin` when any join key contains a `VOLATILE` function or
  // subquery, since `WrapChildWithMergeSort` + `MergeJoinSource` would evaluate
  // the key expression twice per row and break sortedness / side effects.
  const bool left_base_ordered =
      left_all_direct_cols && OrderSatisfies(left_base.props, left_merge_req);
  const bool right_base_ordered =
      right_all_direct_cols && OrderSatisfies(right_base.props, right_merge_req);

  // Determine whether we should probe ordered child plans for MergeJoin.
  // Leaf-only children (no nested `LogicalJoin`) are O(1) to probe; nested
  // join children use `lctx.merge_explore_budget` to bound total work to O(N).
  auto can_probe_ordered_child = [&](const LogicalPlanNode& child) -> bool {
    if (!SubtreeContainsJoin(&child)) {
      return true;
    }
    if (lctx.merge_explore_budget != nullptr && *lctx.merge_explore_budget > 0) {
      --(*lctx.merge_explore_budget);
      return true;
    }
    return false;
  };

  bool has_null_safe_key = false;
  for (bool ns : logical_null_safe_keys) {
    if (ns) {
      has_null_safe_key = true;
      break;
    }
  }
  const bool merge_eligible =
      (!merge_keys_have_volatile && !has_null_safe_key &&
       join.join_type != JoinType::MARK && join.join_type != JoinType::SINGLE);
  // Skip MergeJoin child-order probing when `enable_mergejoin == false` while
  // at least one other join operator is enabled (conserving
  // `merge_explore_budget` and avoiding wasted lowering).
  const bool eval_merge_candidate =
      merge_eligible &&
      (toggles.enable_mergejoin ||
       (!toggles.enable_hashjoin && !toggles.enable_nestloop));

  struct MergeCandidateState {
    double eff_cost = std::numeric_limits<double>::infinity();
    std::optional<LoweredPlan> mj_left;
    std::optional<LoweredPlan> mj_right;
    bool l_needs_sort = false;
    bool r_needs_sort = false;
    std::vector<std::unique_ptr<BoundExpr>> left_keys;
    std::vector<std::unique_ptr<BoundExpr>> right_keys;
    std::vector<std::unique_ptr<BoundExpr>> residual;
    PhysicalProperties props;
  };
  std::optional<MergeCandidateState> merge_state;

  if (eval_merge_candidate) {
    auto merge_left_keys = CloneExprList(aligned_left_logical);
    auto merge_right_keys = CloneExprList(aligned_right_logical);
    auto merge_residual = CloneExprList(logical_residual);
    if (Status st = ResolvePhysicalExprList(merge_left_keys, left_slots, lctx);
        !st.ok()) {
      return st;
    }
    if (Status st = ResolvePhysicalExprList(merge_right_keys, right_slots, lctx);
        !st.ok()) {
      return st;
    }
    if (Status st =
            ResolvePhysicalExprList(merge_residual, combined_slots, lctx);
        !st.ok()) {
      return st;
    }

    std::optional<LoweredPlan> mj_left;
    std::optional<LoweredPlan> mj_right;

    const bool force_probe_left =
        !toggles.enable_seqscan && toggles.enable_indexscan &&
        CountPhysicalSeqScans(left_base.node.get()) > 0;
    const bool force_probe_right =
        !toggles.enable_seqscan && toggles.enable_indexscan &&
        CountPhysicalSeqScans(right_base.node.get()) > 0;

    const bool probe_left =
        (!left_base_ordered || force_probe_left) && !left_merge_req.Empty() &&
        can_probe_ordered_child(*join.children[0]);
    const bool probe_right =
        (!right_base_ordered || force_probe_right) &&
        !right_merge_req.Empty() && can_probe_ordered_child(*join.children[1]);

    if (probe_left) {
      auto l_ord = LowerLogicalNode(*join.children[0], left_merge_req,
                                    std::nullopt, lctx);
      if (!l_ord.ok()) {
        return l_ord.status();
      }
      mj_left = std::move(l_ord).value();
    }
    if (probe_right) {
      auto r_ord = LowerLogicalNode(*join.children[1], right_merge_req,
                                    std::nullopt, lctx);
      if (!r_ord.ok()) {
        return r_ord.status();
      }
      mj_right = std::move(r_ord).value();
    }

    const PhysicalPlanNode& l_ref_node =
        mj_left.has_value() ? *mj_left->node : *left_base.node;
    const PhysicalProperties& l_ref_props =
        mj_left.has_value() ? mj_left->props : left_base.props;
    const PhysicalPlanNode& r_ref_node =
        mj_right.has_value() ? *mj_right->node : *right_base.node;
    const PhysicalProperties& r_ref_props =
        mj_right.has_value() ? mj_right->props : right_base.props;

    const bool l_needs_sort =
        !left_all_direct_cols || !OrderSatisfies(l_ref_props, left_merge_req);
    const bool r_needs_sort =
        !right_all_direct_cols || !OrderSatisfies(r_ref_props, right_merge_req);

    const bool l_ref_par =
        CostModel::PhysicalSubtreeHasParallelSource(l_ref_node, &lctx.opt_ctx);
    const bool r_ref_par =
        CostModel::PhysicalSubtreeHasParallelSource(r_ref_node, &lctx.opt_ctx);
    const CostEstimate l_mj_est =
        l_needs_sort ? CostModel::EstimateSortCost(
                           CostEstimate{l_ref_node.estimated_rows,
                                        l_ref_node.estimated_cost,
                                        l_ref_node.estimated_startup_cost},
                           cost_params, left_row_width,
                           lctx.opt_ctx.config.work_mem_bytes,
                           lctx.opt_ctx.config.max_parallel_workers, l_ref_par)
                     : CostEstimate{l_ref_node.estimated_rows,
                                    l_ref_node.estimated_cost,
                                    l_ref_node.estimated_startup_cost};
    const CostEstimate r_mj_est =
        r_needs_sort ? CostModel::EstimateSortCost(
                           CostEstimate{r_ref_node.estimated_rows,
                                        r_ref_node.estimated_cost,
                                        r_ref_node.estimated_startup_cost},
                           cost_params, right_row_width,
                           lctx.opt_ctx.config.work_mem_bytes,
                           lctx.opt_ctx.config.max_parallel_workers, r_ref_par)
                     : CostEstimate{r_ref_node.estimated_rows,
                                    r_ref_node.estimated_cost,
                                    r_ref_node.estimated_startup_cost};

    const CostEstimate mj_est = CostModel::EstimateMergeJoinCost(
        l_mj_est, r_mj_est, hash_est.rows, cost_params);
    PhysicalProperties mj_props = PropagateMergeJoinProperties(
        join.join_type, l_ref_props, r_ref_props, aligned_left_logical,
        aligned_right_logical, aligned_order_specs);
    const bool mj_satisfies =
        required_order.Empty() || OrderSatisfies(mj_props, required_order);

    const double merge_eff_cost =
        effective_join_cost(mj_est, mj_satisfies,
                            /*output_parallel_eligible=*/false) +
        seqscan_penalty(&l_ref_node) + seqscan_penalty(&r_ref_node) +
        (toggles.enable_mergejoin ? 0.0 : cost_params.disable_cost);

    merge_state.emplace(MergeCandidateState{
        merge_eff_cost, std::move(mj_left), std::move(mj_right), l_needs_sort,
        r_needs_sort, std::move(merge_left_keys), std::move(merge_right_keys),
        std::move(merge_residual), std::move(mj_props)});
  }

  // ---------------------------------------------------------------------------
  // Candidate 3: Evaluate `PhysicalNestedLoopJoinNode` Fallback (only when
  // `enable_hashjoin == false`, preserving exact default tiny-table HashJoin)
  // ---------------------------------------------------------------------------
  double nlj_eff_cost = std::numeric_limits<double>::infinity();
  if (!toggles.enable_hashjoin) {
    const CostEstimate nlj_est = CostModel::EstimateLogicalJoinStep(
        join.join_type, l_base_est, r_base_est, join.condition.get(),
        combined_stat_map, /*is_hash_join=*/false, cost_params, sel_cfg,
        &join_ctx);
    nlj_eff_cost =
        effective_join_cost(nlj_est, /*satisfies=*/false,
                            /*output_parallel_eligible=*/false) +
        base_seqscan_penalty +
        (toggles.enable_nestloop ? 0.0 : cost_params.disable_cost);
  }

  // Global minimum winner selection across eligible candidates:
  //   - When `enable_hashjoin == true`: `MergeJoin` wins iff strictly cheaper
  //     than `HashJoin` (exact baseline tie-break toward `HashJoin`).
  //   - When `enable_hashjoin == false`: pick lowest penalized cost among
  //     `{MergeJoin, NestedLoopJoin, HashJoin}` with deterministic tie-break
  //     `MergeJoin < NestedLoopJoin < HashJoin`.
  enum class JoinWinner { HASH, MERGE, NLJ };
  JoinWinner winner = JoinWinner::HASH;
  if (toggles.enable_hashjoin) {
    if (merge_state.has_value() && merge_state->eff_cost < hash_eff_cost) {
      winner = JoinWinner::MERGE;
    }
  } else {
    double best_eff = hash_eff_cost;
    if (nlj_eff_cost <= best_eff) {
      best_eff = nlj_eff_cost;
      winner = JoinWinner::NLJ;
    }
    if (merge_state.has_value() && merge_state->eff_cost <= best_eff) {
      best_eff = merge_state->eff_cost;
      winner = JoinWinner::MERGE;
    }
  }

  if (winner == JoinWinner::MERGE) {
    std::unique_ptr<PhysicalPlanNode> final_left =
        merge_state->mj_left.has_value() ? std::move(merge_state->mj_left->node)
                                         : std::move(left_base.node);
    std::unique_ptr<PhysicalPlanNode> final_right =
        merge_state->mj_right.has_value()
            ? std::move(merge_state->mj_right->node)
            : std::move(right_base.node);

    if (merge_state->l_needs_sort) {
      final_left = WrapChildWithMergeSort(
          std::move(final_left), merge_state->left_keys, aligned_order_specs,
          lctx);
    }
    if (merge_state->r_needs_sort) {
      final_right = WrapChildWithMergeSort(
          std::move(final_right), merge_state->right_keys, aligned_order_specs,
          lctx);
    }

    auto mj_node = std::make_unique<PhysicalMergeJoinNode>(
        join.join_type, std::move(merge_state->left_keys),
        std::move(merge_state->right_keys), std::move(aligned_order_specs),
        CombineAndConjuncts(std::move(merge_state->residual)), join.schema,
        std::move(final_left), std::move(final_right));
    AnnotateNodeCost(mj_node.get(), lctx);
    return LoweredPlan{std::move(mj_node), std::move(merge_state->props)};
  }

  if (winner == JoinWinner::NLJ) {
    // Re-resolve ORIGINAL complete `join.condition` and `join.mark_test_expr`
    // (NOT `logical_residual`, which stripped equi-keys) against
    // `combined_slots` for `PhysicalNestedLoopJoinNode`.
    auto nlj_cond = join.condition ? join.condition->Clone() : nullptr;
    if (Status st = ResolvePhysicalExpr(nlj_cond.get(), combined_slots, lctx);
        !st.ok()) {
      return st;
    }
    auto nlj_mark_test =
        join.mark_test_expr ? join.mark_test_expr->Clone() : nullptr;
    if (Status st =
            ResolvePhysicalExpr(nlj_mark_test.get(), combined_slots, lctx);
        !st.ok()) {
      return st;
    }
    auto nlj_node = std::make_unique<PhysicalNestedLoopJoinNode>(
        join.join_type, std::move(nlj_cond), std::move(left_base.node),
        std::move(right_base.node), join.schema, std::move(nlj_mark_test),
        join.mark_null_aware);
    AnnotateNodeCost(nlj_node.get(), lctx);
    return LoweredPlan{std::move(nlj_node), PhysicalProperties{}};
  }

  // ---------------------------------------------------------------------------
  // Candidate 2: Build `PhysicalHashJoinNode` (baseline)
  // ---------------------------------------------------------------------------
  auto left_phys = std::move(left_base.node);
  auto right_phys = std::move(right_base.node);

  const bool is_right_build_pinned =
      (join.join_type == JoinType::SEMI || join.join_type == JoinType::ANTI ||
       join.join_type == JoinType::MARK || join.join_type == JoinType::SINGLE);

  // For `SEMI` / `ANTI` / `MARK` / `SINGLE`, `children[0]` is ALWAYS Build
  // (subquery / logical right), `children[1]` is ALWAYS Probe (outer / logical
  // left), and `output_build_first = false`.
  // For `INNER` / `OUTER`, use the width- and `work_mem`-aware build
  // orientation chosen by `EstimateHashJoinStepCost` (which naturally falls
  // back to `left_rows <= right_rows` when both sides fit in memory).
  const bool build_is_left =
      is_right_build_pinned ? false : hash_build_is_left;

  JoinType phys_jt = join.join_type;
  bool output_build_first = true;
  std::unique_ptr<PhysicalPlanNode> build_child;
  std::unique_ptr<PhysicalPlanNode> probe_child;
  std::vector<std::unique_ptr<BoundExpr>> build_keys;
  std::vector<std::unique_ptr<BoundExpr>> probe_keys;

  if (build_is_left) {
    build_child = std::move(left_phys);
    probe_child = std::move(right_phys);
    build_keys = std::move(hash_left_keys);
    probe_keys = std::move(hash_right_keys);
    output_build_first = true;
  } else {
    build_child = std::move(right_phys);
    probe_child = std::move(left_phys);
    build_keys = std::move(hash_right_keys);
    probe_keys = std::move(hash_left_keys);
    phys_jt = is_right_build_pinned ? join.join_type
                                    : FlipOuterJoinType(join.join_type);
    output_build_first = false;
  }

  std::unique_ptr<BoundExpr> hash_mark_test;
  if (join.join_type == JoinType::MARK && !mark_uncorrelated_equi &&
      join.mark_test_expr != nullptr) {
    hash_mark_test = join.mark_test_expr->Clone();
    if (Status st =
            ResolvePhysicalExpr(hash_mark_test.get(), combined_slots, lctx);
        !st.ok()) {
      return st;
    }
  }

  auto hj_node = std::make_unique<PhysicalHashJoinNode>(
      phys_jt, std::move(build_keys), std::move(probe_keys),
      CombineAndConjuncts(std::move(hash_residual)), output_build_first,
      join.schema, std::move(build_child), std::move(probe_child),
      std::move(logical_null_safe_keys), std::move(hash_mark_test),
      join.mark_null_aware, mark_uncorrelated_equi);
  AnnotateNodeCost(hj_node.get(), lctx);
  return LoweredPlan{std::move(hj_node), PhysicalProperties{}};
}

// -----------------------------------------------------------------------------
// Cost-Based Streaming Aggregate (`StreamAgg` vs `HashAgg`) & `SortedDistinct`
// -----------------------------------------------------------------------------

namespace {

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

// Like `optimizer_detail::MayRaiseRuntimeError`, except bare `BoundParamExpr`
// leaves are permitted: reading a bound `$n` parameter cannot raise a runtime
// error (and a runtime NULL parameter cleanly drops the index range so
// `HashAgg` returns `[NULL]`), allowing prepared Generic Plans to retain
// `Index-Only MIN/MAX` single-seek plans.
bool MayRaiseRuntimeErrorAllowingParam(const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return false;
  }
  return AnyBoundExpr(*expr, [](const BoundExpr& node) {
    if (node.kind == BoundExprKind::SUBQUERY ||
        node.kind == BoundExprKind::CAST ||
        node.kind == BoundExprKind::SCALAR_FUNC) {
      return true;
    }
    if (node.kind == BoundExprKind::UNARY) {
      return static_cast<const BoundUnaryExpr&>(node).op == UnaryOp::MINUS;
    }
    if (node.kind == BoundExprKind::BINARY) {
      const BinaryOp op = static_cast<const BoundBinaryExpr&>(node).op;
      return op == BinaryOp::ADD || op == BinaryOp::SUB ||
             op == BinaryOp::MUL || op == BinaryOp::DIV ||
             op == BinaryOp::MOD || op == BinaryOp::REGEX_MATCH ||
             op == BinaryOp::REGEX_NOT_MATCH ||
             op == BinaryOp::REGEX_IMATCH || op == BinaryOp::REGEX_NOT_IMATCH ||
             op == BinaryOp::JSON_PATH || op == BinaryOp::JSON_PATH_TEXT ||
             op == BinaryOp::JSON_EXISTS_ANY ||
             op == BinaryOp::JSON_EXISTS_ALL ||
             op == BinaryOp::JSON_DELETE_PATH;
    }
    return false;
  });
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
    const std::unordered_map<ColumnBinding, uint32_t>& leaf_binding_to_col,
    uint64_t base_table_index, const TableCatalogEntry& table,
    std::unordered_set<uint32_t>* out_cols) {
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
                                  std::unordered_set<uint32_t>* out_cols) {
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
             MayRaiseRuntimeErrorAllowingParam(e.get()))) {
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
  std::unordered_map<ColumnBinding, uint32_t> leaf_binding_to_col;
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
  std::unordered_set<uint32_t> needed_cols;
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
          MayRaiseRuntimeErrorAllowingParam(rng.eq_prefix_exprs[i].get())) {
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
          MayRaiseRuntimeErrorAllowingParam(rng.range_low->expr.get())) {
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
          MayRaiseRuntimeErrorAllowingParam(rng.range_high->expr.get())) {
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
          MayRaiseRuntimeErrorAllowingParam(c.get())) {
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
  const SelectivityConfig sel_cfg = SelectivityConfigFrom(lctx.opt_ctx.config);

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
    std::unordered_set<uint32_t> final_col_set;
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

    IndexScanSpec phys_spec = cand->spec.Clone();
    if (Status st = ResolveIndexScanSpecRanges(&phys_spec, lctx); !st.ok()) {
      return st;
    }

    const bool has_residual = (cand->residual_predicate != nullptr);
    auto scan_node = std::make_unique<PhysicalIndexScanNode>(
        table, std::move(phys_spec), final_cols, final_schema,
        /*batch_rows_hint=*/has_residual ? 0u : 1u);
    AnnotateNodeCost(scan_node.get(), lctx);
    const double scan_est_rows = scan_node->estimated_rows;

    auto cand_slots_res = BuildSlotMap(final_bindings, "IndexMinMaxScan");
    if (!cand_slots_res.ok()) {
      return cand_slots_res.status();
    }
    const SlotMap& cand_slots = cand_slots_res.value();

    std::unique_ptr<PhysicalPlanNode> limit_input = std::move(scan_node);
    double filter_est_rows = scan_est_rows;
    double filter_est_cost = limit_input->estimated_cost;
    if (has_residual) {
      auto res_pred = cand->residual_predicate->Clone();
      if (Status st = ResolvePhysicalExpr(res_pred.get(), cand_slots, lctx);
          !st.ok()) {
        return st;
      }
      auto filter_node = std::make_unique<PhysicalFilterNode>(
          std::move(res_pred), final_schema, std::move(limit_input));
      AnnotateNodeCost(filter_node.get(), lctx);
      filter_est_rows = filter_node->estimated_rows;
      filter_est_cost = filter_node->estimated_cost;
      limit_input = std::move(filter_node);
    }

    auto limit_node = std::make_unique<PhysicalLimitNode>(
        std::make_unique<BoundConstantExpr>(Value::MakeInt8(1)), nullptr,
        std::move(limit_input));
    AnnotateNodeCost(limit_node.get(), lctx);

    // Guard against residual filter under-pricing: when `filter_est_rows <= 0`
    // on a non-empty scan, `EstimateBoundedLimitCost` would return only
    // `startup_cost` even though finding 1 match may scan the entire index.
    if (has_residual && filter_est_rows <= 0.0 && scan_est_rows > 0.0) {
      limit_node->estimated_cost = filter_est_cost;
    }

    // Build single-row `PhysicalHashAggNode` evaluating `MIN/MAX(target)` over
    // the at-most-1 row emitted by `Limit(1)` (returns `[NULL]` on 0 rows).
    std::vector<std::unique_ptr<BoundAggExpr>> phys_aggs;
    auto cloned_agg = agg_expr.CloneAgg();
    cloned_agg->args[0] = make_base_col_ref(target_table_col_idx);
    if (Status st = ResolvePhysicalExpr(cloned_agg.get(), cand_slots, lctx);
        !st.ok()) {
      return st;
    }
    phys_aggs.push_back(std::move(cloned_agg));

    auto agg_node = std::make_unique<PhysicalHashAggNode>(
        std::vector<std::unique_ptr<BoundExpr>>{}, std::move(phys_aggs),
        agg.schema, std::move(limit_node), agg.grouping_sets,
        agg.grouping_func_args);
    AnnotateNodeCost(agg_node.get(), lctx);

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
  auto baseline_res =
      LowerSingleChild(agg, "LogicalAggregate", OrderSpec{}, std::nullopt,
                       lctx);
  if (!baseline_res.ok()) {
    return baseline_res.status();
  }

  auto slots_res = BuildSlotMap(agg.children[0]->bindings, "LogicalAggregate");
  if (!slots_res.ok()) {
    return slots_res.status();
  }
  const SlotMap& child_slots = slots_res.value();

  auto resolve_gb_and_aggs =
      [&]() -> Result<std::pair<std::vector<std::unique_ptr<BoundExpr>>,
                                std::vector<std::unique_ptr<BoundAggExpr>>>> {
    auto gb = CloneExprList(agg.group_by);
    if (Status st = ResolvePhysicalExprList(gb, child_slots, lctx); !st.ok()) {
      return st;
    }
    auto aggs = CloneAggList(agg.aggregates);
    for (auto& a : aggs) {
      if (Status st = ResolvePhysicalExpr(a.get(), child_slots, lctx);
          !st.ok()) {
        return st;
      }
    }
    return std::make_pair(std::move(gb), std::move(aggs));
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
  AnnotateNodeCost(hash_agg.get(), lctx);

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
      toggles.enable_indexscan &&
      CanProbeOrderedChild(agg.children[0].get(), lctx)) {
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
      AnnotateNodeCost(sa_node.get(), lctx);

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
      auto sa_node = std::make_unique<PhysicalStreamAggNode>(
          std::move(hash_agg->group_by), std::move(hash_agg->aggregates),
          hash_agg->schema, std::move(hash_agg->children[0]));
      AnnotateNodeCost(sa_node.get(), lctx);
      return LoweredPlan{std::move(sa_node), std::move(winner_props)};
    }

    case AggWinner::STREAM_ON_PROBED:
      return LoweredPlan{std::move(probed_stream_node),
                         std::move(winner_props)};

    case AggWinner::STREAM_ON_SORT_BASELINE: {
      for (BoundOrderByItem& item : winning_sort_items) {
        if (Status st =
                ResolvePhysicalExpr(item.expr.get(), child_slots, lctx);
            !st.ok()) {
          return st;
        }
      }
      auto sort_node = std::make_unique<PhysicalSortNode>(
          std::move(winning_sort_items), std::move(hash_agg->children[0]));
      AnnotateNodeCost(sort_node.get(), lctx);

      auto sa_node = std::make_unique<PhysicalStreamAggNode>(
          std::move(hash_agg->group_by), std::move(hash_agg->aggregates),
          hash_agg->schema, std::move(sort_node));
      AnnotateNodeCost(sa_node.get(), lctx);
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
  AnnotateNodeCost(hash_dist.get(), lctx);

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
      toggles.enable_indexscan &&
      CanProbeOrderedChild(dist.children[0].get(), lctx)) {
    std::optional<double> est_child_fetch;
    if (enclosing_limit_rows.has_value() && hash_dist->estimated_rows > 0.0 &&
        base_ch_est.rows > 0.0) {
      const double frac = std::clamp(
          *enclosing_limit_rows / hash_dist->estimated_rows, 0.0, 1.0);
      est_child_fetch = std::max(1.0, base_ch_est.rows * frac);
    }

    auto probed_res = LowerLogicalNode(*dist.children[0], child_req,
                                       est_child_fetch, lctx);
    if (!probed_res.ok()) {
      return probed_res.status();
    }
    if (DistinctOrderSatisfied(probed_res.value().props, dist.bindings)) {
      auto sd_node = std::make_unique<PhysicalSortedDistinctNode>(
          std::move(probed_res.value().node));
      AnnotateNodeCost(sd_node.get(), lctx);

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
      auto sd_node = std::make_unique<PhysicalSortedDistinctNode>(
          std::move(hash_dist->children[0]));
      AnnotateNodeCost(sd_node.get(), lctx);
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
      for (BoundOrderByItem& item : winning_sort_items) {
        if (Status st = ResolvePhysicalExpr(item.expr.get(), slots_res.value(),
                                            lctx);
            !st.ok()) {
          return st;
        }
      }
      auto sort_node = std::make_unique<PhysicalSortNode>(
          std::move(winning_sort_items), std::move(hash_dist->children[0]));
      AnnotateNodeCost(sort_node.get(), lctx);

      auto sd_node =
          std::make_unique<PhysicalSortedDistinctNode>(std::move(sort_node));
      AnnotateNodeCost(sd_node.get(), lctx);
      return LoweredPlan{std::move(sd_node), std::move(winner_props)};
    }
  }
  return LoweredPlan{std::move(hash_dist), PhysicalProperties{}};
}

// -----------------------------------------------------------------------------
// Recursive Logical -> Physical Lowering Dispatch
// -----------------------------------------------------------------------------

Result<LoweredPlan> LowerLogicalNode(
    const LogicalPlanNode& logical, const OrderSpec& required_order,
    std::optional<double> enclosing_limit_rows, const LowerContext& lctx) {
  std::unique_ptr<PhysicalPlanNode> phys;
  PhysicalProperties out_props;

  switch (logical.kind) {
    case LogicalPlanKind::GET: {
      return LowerGetLeaf(static_cast<const LogicalGet&>(logical),
                          /*enclosing_filter=*/nullptr, required_order,
                          enclosing_limit_rows, lctx);
    }

    case LogicalPlanKind::VIRTUAL_SCAN: {
      const auto& vs = static_cast<const LogicalVirtualScan&>(logical);
      phys = std::make_unique<PhysicalVirtualScanNode>(
          vs.virtual_table, vs.table_name, vs.projected_col_indices, vs.schema);
      break;
    }

    case LogicalPlanKind::INDEX_SCAN: {
      return LowerIndexScanLeaf(static_cast<const LogicalIndexScan&>(logical),
                                /*enclosing_filter=*/nullptr, required_order,
                                lctx);
    }

    case LogicalPlanKind::MULTI_INDEX_SCAN: {
      const auto& scan = static_cast<const LogicalMultiIndexScan&>(logical);
      const SlotMap empty_slots;

      std::vector<IndexScanSpec> phys_branches;
      phys_branches.reserve(scan.branches.size());
      for (const IndexScanSpec& br : scan.branches) {
        IndexScanSpec spec_copy = br.Clone();
        for (IndexScanRange& rng : spec_copy.ranges) {
          if (Status st = ResolvePhysicalExprList(rng.eq_prefix_exprs,
                                                  empty_slots, lctx);
              !st.ok()) {
            return st;
          }
          if (rng.range_low.has_value()) {
            if (Status st = ResolvePhysicalExpr(rng.range_low->expr.get(),
                                                empty_slots, lctx);
                !st.ok()) {
              return st;
            }
          }
          if (rng.range_high.has_value()) {
            if (Status st = ResolvePhysicalExpr(rng.range_high->expr.get(),
                                                empty_slots, lctx);
                !st.ok()) {
              return st;
            }
          }
        }
        phys_branches.push_back(std::move(spec_copy));
      }

      // Resolve `fallback_predicate` against FULL base-table column slots
      // `{scan.table_index, col_idx} -> col_idx` (matching `LogicalLockRows::
      // epq_filter_predicate`), NOT `projected_col_indices`!
      std::unique_ptr<BoundExpr> phys_fallback;
      if (scan.fallback_predicate != nullptr && scan.table != nullptr) {
        SlotMap full_table_slots;
        full_table_slots.reserve(scan.table->columns.size());
        for (uint32_t c = 0;
             c < static_cast<uint32_t>(scan.table->columns.size()); ++c) {
          full_table_slots.emplace(ColumnBinding{scan.table_index, c}, c);
        }
        phys_fallback = scan.fallback_predicate->Clone();
        if (Status st = ResolvePhysicalExpr(phys_fallback.get(),
                                            full_table_slots, lctx);
            !st.ok()) {
          return st;
        }
      }

      out_props = DeriveMultiIndexScanProperties(scan);
      phys = std::make_unique<PhysicalMultiIndexScanNode>(
          scan.table, scan.combine_op, std::move(phys_branches),
          scan.projected_col_indices, scan.schema, std::move(phys_fallback));
      break;
    }

    case LogicalPlanKind::VALUES: {
      const auto& vals = static_cast<const LogicalValues&>(logical);
      const SlotMap empty_slots;
      std::vector<std::vector<std::unique_ptr<BoundExpr>>> cloned_rows;
      cloned_rows.reserve(vals.rows.size());
      for (const auto& row : vals.rows) {
        auto cloned = CloneExprList(row);
        if (Status st = ResolvePhysicalExprList(cloned, empty_slots, lctx);
            !st.ok()) {
          return st;
        }
        cloned_rows.push_back(std::move(cloned));
      }
      phys = std::make_unique<PhysicalValuesNode>(vals.schema,
                                                  std::move(cloned_rows));
      break;
    }

    case LogicalPlanKind::TABLE_FUNC: {
      const auto& tf = static_cast<const LogicalTableFunc&>(logical);
      const SlotMap empty_slots;
      auto args = CloneExprList(tf.args);
      if (Status st = ResolvePhysicalExprList(args, empty_slots, lctx);
          !st.ok()) {
        return st;
      }

      phys = std::make_unique<PhysicalTableFuncNode>(
          tf.func, std::move(args), tf.bind_data, tf.schema);
      break;
    }

    case LogicalPlanKind::UNION: {
      const auto& u = static_cast<const LogicalUnion&>(logical);
      if (u.children.size() < 2 || u.children[0] == nullptr ||
          u.children[1] == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Planner: LogicalUnion expected 2 children");
      }
      auto left_res =
          LowerLogicalNode(*u.children[0], OrderSpec{}, std::nullopt, lctx);
      if (!left_res.ok()) {
        return left_res.status();
      }
      auto right_res =
          LowerLogicalNode(*u.children[1], OrderSpec{}, std::nullopt, lctx);
      if (!right_res.ok()) {
        return right_res.status();
      }
      phys = std::make_unique<PhysicalUnionNode>(
          u.schema, std::move(left_res.value().node),
          std::move(right_res.value().node));
      break;
    }

    case LogicalPlanKind::SET_OP: {
      const auto& s = static_cast<const LogicalSetOp&>(logical);
      if (s.children.size() < 2 || s.children[0] == nullptr ||
          s.children[1] == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Planner: LogicalSetOp expected 2 children");
      }
      auto left_res =
          LowerLogicalNode(*s.children[0], OrderSpec{}, std::nullopt, lctx);
      if (!left_res.ok()) {
        return left_res.status();
      }
      auto right_res =
          LowerLogicalNode(*s.children[1], OrderSpec{}, std::nullopt, lctx);
      if (!right_res.ok()) {
        return right_res.status();
      }
      phys = std::make_unique<PhysicalSetOpNode>(
          s.op, s.schema, std::move(left_res.value().node),
          std::move(right_res.value().node));
      break;
    }

    case LogicalPlanKind::CTE_ANCHOR: {
      const auto& anc = static_cast<const LogicalCteAnchor&>(logical);
      if (anc.children.size() < 2 || anc.children[0] == nullptr ||
          anc.children[1] == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Planner: LogicalCteAnchor expected 2 children");
      }
      auto prod_res =
          LowerLogicalNode(*anc.children[0], OrderSpec{}, std::nullopt, lctx);
      if (!prod_res.ok()) {
        return prod_res.status();
      }

      // Propagate both physical and logical producer summaries into the
      // consumer scope so `PhysicalCteScanNode` and any nested expression
      // subqueries referencing `anc.cte_id` see real cardinality and stats.
      PhysicalCteStatsMap scoped_phys_ctes;
      if (lctx.opt_ctx.physical_cte_stats != nullptr) {
        scoped_phys_ctes = *lctx.opt_ctx.physical_cte_stats;
      }
      scoped_phys_ctes.cte_producers[anc.cte_id] = PhysicalCteStats{
          prod_res.value().node->estimated_rows,
          CostModel::ResolvePhysicalColumnSources(*prod_res.value().node,
                                                  lctx.opt_ctx)};

      CteLogicalPropertiesMap scoped_logical_ctes;
      if (lctx.opt_ctx.cte_props != nullptr) {
        scoped_logical_ctes = *lctx.opt_ctx.cte_props;
      }
      if (lctx.opt_ctx.logical_props != nullptr) {
        scoped_logical_ctes.cte_producers[anc.cte_id] = CteProducerProperties{
            lctx.opt_ctx.logical_props->Derive(*anc.children[0]),
            anc.children[0]->bindings};
      }

      LowerContext cons_lctx = lctx;
      cons_lctx.opt_ctx.physical_cte_stats = &scoped_phys_ctes;
      cons_lctx.opt_ctx.cte_props = &scoped_logical_ctes;

      auto cons_res = LowerLogicalNode(*anc.children[1], required_order,
                                       enclosing_limit_rows, cons_lctx);
      if (!cons_res.ok()) {
        return cons_res.status();
      }
      out_props = std::move(cons_res.value().props);
      phys = std::make_unique<PhysicalCteAnchorNode>(
          anc.cte_id, anc.cte_name, anc.is_recursive,
          std::move(prod_res.value().node), std::move(cons_res.value().node));
      break;
    }

    case LogicalPlanKind::CTE_SCAN: {
      const auto& cs = static_cast<const LogicalCteScan&>(logical);
      phys = std::make_unique<PhysicalCteScanNode>(cs.cte_id, cs.cte_name,
                                                   cs.alias, cs.schema);
      break;
    }

    case LogicalPlanKind::RECURSIVE_UNION: {
      const auto& ru = static_cast<const LogicalRecursiveUnion&>(logical);
      if (ru.children.size() < 2 || ru.children[0] == nullptr ||
          ru.children[1] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Planner: LogicalRecursiveUnion expected 2 children");
      }
      auto anc_res =
          LowerLogicalNode(*ru.children[0], OrderSpec{}, std::nullopt, lctx);
      if (!anc_res.ok()) {
        return anc_res.status();
      }

      PhysicalCteStatsMap scoped_phys_ctes;
      if (lctx.opt_ctx.physical_cte_stats != nullptr) {
        scoped_phys_ctes = *lctx.opt_ctx.physical_cte_stats;
      }
      auto anc_phys_srcs = CostModel::ResolvePhysicalColumnSources(
          *anc_res.value().node, lctx.opt_ctx);
      optimizer_detail::ClearPinnedConstantsPhysical(&anc_phys_srcs);
      scoped_phys_ctes.work_table_producers[ru.cte_id] = PhysicalCteStats{
          anc_res.value().node->estimated_rows, std::move(anc_phys_srcs)};

      CteLogicalPropertiesMap scoped_logical_ctes;
      if (lctx.opt_ctx.cte_props != nullptr) {
        scoped_logical_ctes = *lctx.opt_ctx.cte_props;
      }
      if (lctx.opt_ctx.logical_props != nullptr) {
        const LogicalProperties& anc_lp =
            lctx.opt_ctx.logical_props->Derive(*ru.children[0]);
        LogicalProperties wt_lp;
        wt_lp.estimated_rows = anc_lp.estimated_rows;
        wt_lp.known_empty = anc_lp.known_empty;
        wt_lp.column_stats = anc_lp.column_stats;
        optimizer_detail::ClearPinnedConstantsLogical(&wt_lp.column_stats);
        scoped_logical_ctes.work_table_producers[ru.cte_id] =
            CteProducerProperties{std::move(wt_lp), ru.children[0]->bindings};
      }

      LowerContext rec_lctx = lctx;
      rec_lctx.opt_ctx.physical_cte_stats = &scoped_phys_ctes;
      rec_lctx.opt_ctx.cte_props = &scoped_logical_ctes;

      auto rec_res = LowerLogicalNode(*ru.children[1], OrderSpec{},
                                      std::nullopt, rec_lctx);
      if (!rec_res.ok()) {
        return rec_res.status();
      }
      phys = std::make_unique<PhysicalRecursiveUnionNode>(
          ru.cte_id, ru.cte_name, ru.union_all, ru.schema,
          std::move(anc_res.value().node), std::move(rec_res.value().node));
      break;
    }

    case LogicalPlanKind::WORK_TABLE_SCAN: {
      const auto& wt = static_cast<const LogicalWorkTableScan&>(logical);
      phys = std::make_unique<PhysicalWorkTableScanNode>(wt.cte_id, wt.cte_name,
                                                         wt.alias, wt.schema);
      break;
    }

    case LogicalPlanKind::FILTER: {
      const auto& filter = static_cast<const LogicalFilter&>(logical);
      if (filter.children.size() != 1 || filter.children[0] == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Planner: LogicalFilter expected 1 child");
      }

      // Fuse leaf-level `Filter(Get)` and `Filter(IndexScan)` lowering so
      // order-driven index selection sees the complete local predicate intact
      // and prices `Filter -> IndexScan` directly under `enclosing_limit_rows`.
      if (filter.children[0]->kind == LogicalPlanKind::GET) {
        return LowerGetLeaf(static_cast<const LogicalGet&>(*filter.children[0]),
                            &filter, required_order, enclosing_limit_rows,
                            lctx);
      }
      if (filter.children[0]->kind == LogicalPlanKind::INDEX_SCAN) {
        return LowerIndexScanLeaf(
            static_cast<const LogicalIndexScan&>(*filter.children[0]), &filter,
            required_order, lctx);
      }

      auto child = LowerLogicalNode(*filter.children[0], required_order,
                                    std::nullopt, lctx);
      if (!child.ok()) {
        return child.status();
      }

      auto slots_res =
          BuildSlotMap(filter.children[0]->bindings, "LogicalFilter");
      if (!slots_res.ok()) {
        return slots_res.status();
      }

      auto pred = filter.predicate ? filter.predicate->Clone() : nullptr;
      if (Status st = ResolvePhysicalExpr(pred.get(), slots_res.value(), lctx);
          !st.ok()) {
        return st;
      }

      out_props = PropagateFilterProperties(child.value().props,
                                            filter.predicate.get());
      phys = std::make_unique<PhysicalFilterNode>(
          std::move(pred), filter.schema, std::move(child.value().node));
      break;
    }

    case LogicalPlanKind::PROJECTION: {
      const auto& proj = static_cast<const LogicalProjection&>(logical);
      const OrderSpec child_req =
          MapRequiredOrderThroughProjection(proj, required_order);
      auto child = LowerSingleChild(proj, "LogicalProjection", child_req,
                                    enclosing_limit_rows, lctx);
      if (!child.ok()) {
        return child.status();
      }

      auto slots_res =
          BuildSlotMap(proj.children[0]->bindings, "LogicalProjection");
      if (!slots_res.ok()) {
        return slots_res.status();
      }

      auto exprs = CloneExprList(proj.expressions);
      if (Status st =
              ResolvePhysicalExprList(exprs, slots_res.value(), lctx);
          !st.ok()) {
        return st;
      }

      out_props = PropagateProjectionProperties(child.value().props, proj);
      phys = std::make_unique<PhysicalProjectionNode>(
          std::move(exprs), proj.schema, std::move(child.value().node));
      break;
    }

    case LogicalPlanKind::SUBQUERY: {
      const auto& sub = static_cast<const LogicalSubquery&>(logical);
      const OrderSpec child_req =
          MapRequiredOrderThroughSubquery(sub, required_order);
      auto child = LowerSingleChild(sub, "LogicalSubquery", child_req,
                                    enclosing_limit_rows, lctx);
      if (!child.ok()) {
        return child.status();
      }

      // Lower transparently to the child's physical plan while updating top
      // schema column names to match derived-table / CTE aliases and remapping
      // `PhysicalProperties` positionally into `sub.bindings`.
      LoweredPlan lowered = std::move(child).value();
      for (size_t i = 0; i < lowered.node->schema.size() && i < sub.schema.size();
           ++i) {
        lowered.node->schema[i].name = sub.schema[i].name;
      }
      lowered.props = PropagateSubqueryProperties(lowered.props, sub);
      return lowered;
    }

    case LogicalPlanKind::JOIN: {
      return LowerJoinNode(static_cast<const LogicalJoin&>(logical),
                           required_order, enclosing_limit_rows, lctx);
    }

    case LogicalPlanKind::DEPENDENT_JOIN: {
      const auto& dj = static_cast<const LogicalDependentJoin&>(logical);
      if (dj.children.size() < 2 || dj.children[0] == nullptr ||
          dj.children[1] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "LowerLogicalNode: LogicalDependentJoin requires 2 children");
      }

      auto left_res =
          LowerLogicalNode(*dj.children[0], OrderSpec{}, std::nullopt, lctx);
      if (!left_res.ok()) {
        return left_res.status();
      }
      auto left_slots_res =
          BuildSlotMap(dj.children[0]->bindings, "LogicalDependentJoin.left");
      if (!left_slots_res.ok()) {
        return left_slots_res.status();
      }
      const SlotMap& left_slots = left_slots_res.value();

      // Push `left_slots` onto `outer_slot_stack` so `children[1]` resolves
      // all `outer_depth == 1` references (including `LogicalTableFunc::args`
      // and nested subqueries) into `left`'s physical column slots.
      LowerContext right_lctx = lctx;
      right_lctx.outer_slot_stack.push_back(&left_slots);
      auto right_res = LowerLogicalNode(*dj.children[1], OrderSpec{},
                                        std::nullopt, right_lctx);
      if (!right_res.ok()) {
        return right_res.status();
      }

      std::vector<ColumnBinding> combined_bindings;
      combined_bindings.reserve(dj.children[0]->bindings.size() +
                                dj.children[1]->bindings.size());
      combined_bindings.insert(combined_bindings.end(),
                               dj.children[0]->bindings.begin(),
                               dj.children[0]->bindings.end());
      combined_bindings.insert(combined_bindings.end(),
                               dj.children[1]->bindings.begin(),
                               dj.children[1]->bindings.end());
      auto combined_slots_res =
          BuildSlotMap(combined_bindings, "LogicalDependentJoin.combined");
      if (!combined_slots_res.ok()) {
        return combined_slots_res.status();
      }
      const SlotMap& combined_slots = combined_slots_res.value();

      auto dep_cond = dj.condition ? dj.condition->Clone() : nullptr;
      if (Status st = ResolvePhysicalExpr(dep_cond.get(), combined_slots, lctx);
          !st.ok()) {
        return st;
      }
      auto dep_mark_test =
          dj.mark_test_expr ? dj.mark_test_expr->Clone() : nullptr;
      if (Status st =
              ResolvePhysicalExpr(dep_mark_test.get(), combined_slots, lctx);
          !st.ok()) {
        return st;
      }

      phys = std::make_unique<PhysicalDependentJoinNode>(
          dj.join_type, std::move(dep_cond), dj.schema,
          std::move(left_res.value().node), std::move(right_res.value().node),
          std::move(dep_mark_test), dj.mark_null_aware);
      break;
    }

    case LogicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
      const auto& inlj = static_cast<const LogicalIndexNestedLoopJoin&>(logical);
      if (inlj.children.size() < 2 || inlj.children[0] == nullptr ||
          inlj.children[1] == nullptr ||
          inlj.children[1]->kind != LogicalPlanKind::INDEX_SCAN) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "LowerLogicalNode: LogicalIndexNestedLoopJoin requires outer and "
            "LogicalIndexScan inner children");
      }

      const OrderSpec outer_req =
          MapRequiredOrderThroughInljOuter(inlj, required_order);
      const std::optional<double> outer_limit =
          (inlj.join_type == JoinType::LEFT) ? enclosing_limit_rows
                                             : std::nullopt;
      auto outer_res =
          LowerLogicalNode(*inlj.children[0], outer_req, outer_limit, lctx);
      if (!outer_res.ok()) {
        return outer_res.status();
      }
      auto outer_phys = std::move(outer_res.value().node);
      out_props =
          PropagateInljProperties(outer_res.value().props, inlj.join_type);

      auto outer_slots_res =
          BuildSlotMap(inlj.children[0]->bindings, "INLJ.outer");
      if (!outer_slots_res.ok()) {
        return outer_slots_res.status();
      }
      const SlotMap& outer_slots = outer_slots_res.value();

      const auto& inner_logical =
          static_cast<const LogicalIndexScan&>(*inlj.children[1]);
      auto inner_slots_res =
          BuildSlotMap(inner_logical.bindings, "INLJ.inner");
      if (!inner_slots_res.ok()) {
        return inner_slots_res.status();
      }
      const SlotMap& inner_slots = inner_slots_res.value();

      // Resolve all inner `IndexScanSpec` lookup expressions against `outer`'s
      // `SlotMap` so `IndexNestedLoopProbeOp` can evaluate them directly on
      // outer input chunks.
      IndexScanSpec phys_spec = inner_logical.spec.Clone();
      for (IndexScanRange& rng : phys_spec.ranges) {
        if (Status st = ResolvePhysicalExprList(rng.eq_prefix_exprs,
                                                outer_slots, lctx);
            !st.ok()) {
          return st;
        }
        if (rng.range_low.has_value()) {
          if (Status st = ResolvePhysicalExpr(rng.range_low->expr.get(),
                                              outer_slots, lctx);
              !st.ok()) {
            return st;
          }
        }
        if (rng.range_high.has_value()) {
          if (Status st = ResolvePhysicalExpr(rng.range_high->expr.get(),
                                              outer_slots, lctx);
              !st.ok()) {
            return st;
          }
        }
      }

      auto inner_phys = std::make_unique<PhysicalIndexScanNode>(
          inner_logical.table, std::move(phys_spec),
          inner_logical.projected_col_indices, inner_logical.schema);
      if (inner_phys->table != nullptr) {
        const CostParameters& cost_params = lctx.opt_ctx.config.cost;
        const double per_probe_rows = CostModel::EstimateInljPerProbeRows(
            *inner_phys->table, inner_phys->spec, lctx.opt_ctx.catalog,
            SelectivityConfigFrom(lctx.opt_ctx.config));
        const bool no_extra =
            !inner_phys->spec.index.has_value() || inner_phys->spec.is_covering;
        const bool is_pk_point_get = !inner_phys->spec.index.has_value() &&
                                     inner_phys->spec.AllPointLookups();
        const std::optional<TableStats> inner_tbl_stats =
            (lctx.opt_ctx.catalog != nullptr)
                ? lctx.opt_ctx.catalog->GetTableStats(
                      inner_phys->table->table_id)
                : std::nullopt;
        const double inner_table_width = CostModel::EstimateTableRowWidthBytes(
            *inner_phys->table, inner_tbl_stats);
        const double inner_index_width = CostModel::EstimateIndexKeyWidthBytes(
            *inner_phys->table, inner_phys->spec, inner_tbl_stats);
        inner_phys->estimated_rows = per_probe_rows;
        inner_phys->estimated_cost = CostModel::EstimateIndexScanCost(
            per_probe_rows, no_extra, inner_phys->spec.ranges.size(),
            cost_params, is_pk_point_get, inner_table_width, inner_index_width);
        const double seek_unit = is_pk_point_get ? cost_params.point_get_cost
                                                 : cost_params.index_seek_cost;
        inner_phys->estimated_startup_cost =
            seek_unit *
            static_cast<double>(
                std::max<size_t>(1, inner_phys->spec.ranges.size()));
      }

      // Resolve `inner_residual_filter` against `inner_slots`, and resolve
      // `residual_condition` uniformly against `outer || inner` (matching
      // `IndexNestedLoopProbeOp`'s evaluation layout regardless of
      // `output_outer_first`).
      std::unique_ptr<BoundExpr> phys_inner_filter =
          inlj.inner_residual_filter ? inlj.inner_residual_filter->Clone()
                                     : nullptr;
      if (phys_inner_filter != nullptr) {
        if (Status st = ResolvePhysicalExpr(phys_inner_filter.get(),
                                            inner_slots, lctx);
            !st.ok()) {
          return st;
        }
      }

      std::unique_ptr<BoundExpr> phys_residual =
          inlj.residual_condition ? inlj.residual_condition->Clone() : nullptr;
      if (phys_residual != nullptr) {
        std::vector<ColumnBinding> outer_inner_bindings =
            inlj.children[0]->bindings;
        outer_inner_bindings.insert(outer_inner_bindings.end(),
                                    inner_logical.bindings.begin(),
                                    inner_logical.bindings.end());
        auto combined_slots_res =
            BuildSlotMap(outer_inner_bindings, "INLJ.outer_inner");
        if (!combined_slots_res.ok()) {
          return combined_slots_res.status();
        }
        if (Status st = ResolvePhysicalExpr(
                phys_residual.get(), combined_slots_res.value(), lctx);
            !st.ok()) {
          return st;
        }
      }

      phys = std::make_unique<PhysicalIndexNestedLoopJoinNode>(
          inlj.join_type, inlj.output_outer_first, std::move(phys_inner_filter),
          std::move(phys_residual), inlj.schema, std::move(outer_phys),
          std::move(inner_phys));
      break;
    }

    case LogicalPlanKind::AGGREGATE: {
      const auto& agg = static_cast<const LogicalAggregate&>(logical);
      auto res = OptimizeAggregateNode(agg, required_order,
                                       enclosing_limit_rows, lctx);
      if (!res.ok()) {
        return res.status();
      }
      phys = std::move(res.value().node);
      out_props = std::move(res.value().props);
      break;
    }

    case LogicalPlanKind::WINDOW: {
      const auto& win = static_cast<const LogicalWindow&>(logical);
      const OrderSpec child_req = BuildWindowRequiredOrder(
          win.table_index, win.partition_by, win.order_by, required_order);

      auto child = LowerSingleChild(win, "LogicalWindow", child_req,
                                    std::nullopt, lctx);
      if (!child.ok()) {
        return child.status();
      }

      auto slots_res =
          BuildSlotMap(win.children[0]->bindings, "LogicalWindow");
      if (!slots_res.ok()) {
        return slots_res.status();
      }
      const SlotMap& child_slots = slots_res.value();

      std::unique_ptr<PhysicalPlanNode> input_node =
          std::move(child.value().node);
      const PhysicalProperties& child_props = child.value().props;

      if (WindowOrderSatisfied(child_props, win.partition_by, win.order_by)) {
        // Child stream already groups partitions contiguously and satisfies
        // `win.order_by`: skip `PhysicalSort` and propagate child properties
        // verbatim (`PhysicalWindowOperator` preserves incoming row order).
        out_props = child_props;
      } else {
        // Build combined logical sort keys `[partition_by..., order_by...]`,
        // aligning `partition_by` direction/order with `required_order` prefix
        // when possible so downstream Sorts can also be eliminated.
        std::vector<BoundOrderByItem> logical_sort_items;
        logical_sort_items.reserve(win.partition_by.size() +
                                   win.order_by.size());

        std::vector<bool> part_emitted(win.partition_by.size(), false);
        for (const OrderKey& pk : required_order.keys) {
          size_t match_idx = win.partition_by.size();
          for (size_t i = 0; i < win.partition_by.size(); ++i) {
            if (!part_emitted[i] && win.partition_by[i] != nullptr &&
                win.partition_by[i]->kind == BoundExprKind::COLUMN_REF &&
                static_cast<const BoundColumnRefExpr&>(*win.partition_by[i])
                        .binding == pk.binding) {
              match_idx = i;
              break;
            }
          }
          if (match_idx == win.partition_by.size()) {
            break;
          }
          part_emitted[match_idx] = true;
          logical_sort_items.push_back(BoundOrderByItem{
              win.partition_by[match_idx]->Clone(),
              pk.is_desc,
              pk.nulls_first,
          });
        }
        for (size_t i = 0; i < win.partition_by.size(); ++i) {
          if (!part_emitted[i]) {
            logical_sort_items.push_back(BoundOrderByItem{
                win.partition_by[i]->Clone(),
                /*is_desc=*/false,
                /*nulls_first=*/false,
            });
          }
        }
        for (const BoundOrderByItem& ob : win.order_by) {
          logical_sort_items.push_back(BoundOrderByItem{
              ob.expr->Clone(),
              ob.is_desc,
              ob.nulls_first,
          });
        }

        std::vector<BoundOrderByItem> phys_sort_items =
            CloneOrderByItems(logical_sort_items);
        for (BoundOrderByItem& item : phys_sort_items) {
          if (Status st = ResolvePhysicalExpr(item.expr.get(), child_slots,
                                              lctx);
              !st.ok()) {
            return st;
          }
        }

        auto sort_node = std::make_unique<PhysicalSortNode>(
            std::move(phys_sort_items), std::move(input_node));
        AnnotateNodeCost(sort_node.get(), lctx);

        out_props = DeriveSortProperties(child_props, logical_sort_items);
        input_node = std::move(sort_node);
      }

      auto phys_part = CloneExprList(win.partition_by);
      if (Status st = ResolvePhysicalExprList(phys_part, child_slots, lctx);
          !st.ok()) {
        return st;
      }

      auto phys_order = CloneOrderByItems(win.order_by);
      for (BoundOrderByItem& ob : phys_order) {
        if (Status st = ResolvePhysicalExpr(ob.expr.get(), child_slots, lctx);
            !st.ok()) {
          return st;
        }
      }

      std::vector<std::unique_ptr<BoundWindowExpr>> phys_wins;
      phys_wins.reserve(win.windows.size());
      for (const auto& w : win.windows) {
        auto wc = w->CloneWindow();
        if (Status st = ResolvePhysicalExpr(wc.get(), child_slots, lctx);
            !st.ok()) {
          return st;
        }
        phys_wins.push_back(std::move(wc));
      }

      phys = std::make_unique<PhysicalWindowNode>(
          std::move(phys_part), std::move(phys_order), std::move(phys_wins),
          win.schema, std::move(input_node));
      break;
    }

    case LogicalPlanKind::PARTITIONED_TOP_N: {
      const auto& ptn = static_cast<const LogicalPartitionedTopN&>(logical);
      auto child = LowerSingleChild(ptn, "LogicalPartitionedTopN", OrderSpec{},
                                    std::nullopt, lctx);
      if (!child.ok()) {
        return child.status();
      }

      auto slots_res = BuildSlotMap(ptn.children[0]->bindings,
                                    "LogicalPartitionedTopN");
      if (!slots_res.ok()) {
        return slots_res.status();
      }
      const SlotMap& child_slots = slots_res.value();

      auto phys_part = CloneExprList(ptn.partition_by);
      if (Status st = ResolvePhysicalExprList(phys_part, child_slots, lctx);
          !st.ok()) {
        return st;
      }

      auto phys_order = CloneOrderByItems(ptn.order_by);
      for (BoundOrderByItem& ob : phys_order) {
        if (Status st = ResolvePhysicalExpr(ob.expr.get(), child_slots, lctx);
            !st.ok()) {
          return st;
        }
      }

      // When `partition_by` is empty, `PhysicalPartitionedTopN` emits the
      // single partition in exact ascending `order_by` order (both in-memory
      // and in spill fallback), enabling enclosing `ORDER BY` sort elimination!
      if (ptn.partition_by.empty() && !ptn.order_by.empty()) {
        out_props = DeriveSortProperties(child.value().props, ptn.order_by);
      } else {
        out_props = PhysicalProperties{};
      }

      phys = std::make_unique<PhysicalPartitionedTopNNode>(
          ptn.func_kind, ptn.limit_k, std::move(phys_part),
          std::move(phys_order), ptn.schema, std::move(child.value().node));
      break;
    }

    case LogicalPlanKind::SORT: {
      const auto& sort = static_cast<const LogicalSort&>(logical);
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

      auto order_by = CloneOrderByItems(sort.order_by);
      for (auto& ob : order_by) {
        if (Status st =
                ResolvePhysicalExpr(ob.expr.get(), slots_res.value(), lctx);
            !st.ok()) {
          return st;
        }
      }

      phys = std::make_unique<PhysicalSortNode>(
          std::move(order_by), std::move(child.value().node));
      break;
    }

    case LogicalPlanKind::LIMIT: {
      const auto& lim = static_cast<const LogicalLimit&>(logical);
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
                ? std::min(*enclosing_limit_rows,
                           static_cast<double>(*const_limit))
                : static_cast<double>(*const_limit);
        child_limit_rows = static_cast<double>(*const_offset) + eff_limit;
      } else if (!const_limit.has_value() && const_offset.has_value() &&
                 enclosing_limit_rows.has_value()) {
        child_limit_rows =
            static_cast<double>(*const_offset) + *enclosing_limit_rows;
      }

      // Resolve `LIMIT` / `OFFSET` expressions against an empty `SlotMap{}`:
      // parameters and uncorrelated scalar subqueries pass cleanly (and get
      // eagerly pre-planned) while any illegal local `BoundColumnRefExpr`
      // fails fast at physical planning.
      auto limit_expr = lim.limit ? lim.limit->Clone() : nullptr;
      auto offset_expr = lim.offset ? lim.offset->Clone() : nullptr;
      const SlotMap empty_slots;
      if (Status st = ResolvePhysicalExpr(limit_expr.get(), empty_slots, lctx);
          !st.ok()) {
        return st;
      }
      if (Status st = ResolvePhysicalExpr(offset_expr.get(), empty_slots, lctx);
          !st.ok()) {
        return st;
      }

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
            std::unordered_set<ColumnBinding> sort_binding_set(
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

          auto sort_child_res = LowerLogicalNode(
              *fused_sort->children[0], child_req, child_limit_rows, lctx);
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
              auto slots_res = BuildSlotMap(fused_sort->bindings,
                                            "LogicalProjection");
              if (!slots_res.ok()) {
                return slots_res.status();
              }
              auto exprs = CloneExprList(strip_proj->expressions);
              if (Status st = ResolvePhysicalExprList(
                      exprs, slots_res.value(), lctx);
                  !st.ok()) {
                return st;
              }
              lim_props =
                  PropagateProjectionProperties(lim_props, *strip_proj);
              auto proj_node = std::make_unique<PhysicalProjectionNode>(
                  std::move(exprs), strip_proj->schema, std::move(lim_child));
              AnnotateNodeCost(proj_node.get(), lctx);
              lim_child = std::move(proj_node);
            }

            auto lim_node = std::make_unique<PhysicalLimitNode>(
                std::move(limit_expr), std::move(offset_expr),
                std::move(lim_child));
            AnnotateNodeCost(lim_node.get(), lctx);
            if (lctx.opt_ctx.logical_props != nullptr &&
                lctx.opt_ctx.logical_props->Derive(logical).known_empty) {
              lim_node->estimated_rows = 0.0;
            }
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

          auto order_by = CloneOrderByItems(fused_sort->order_by);
          for (auto& ob : order_by) {
            if (Status st = ResolvePhysicalExpr(
                    ob.expr.get(), sort_slots_res.value(), lctx);
                !st.ok()) {
              return st;
            }
          }

          auto topn_node = std::make_unique<PhysicalTopNNode>(
              std::move(order_by), std::move(limit_expr),
              std::move(offset_expr), std::move(sort_child.node));
          AnnotateNodeCost(topn_node.get(), lctx);
          const bool limit_known_empty =
              lctx.opt_ctx.logical_props != nullptr &&
              lctx.opt_ctx.logical_props->Derive(logical).known_empty;
          if (limit_known_empty) {
            topn_node->estimated_rows = 0.0;
          }

          if (strip_proj != nullptr) {
            auto proj_slots_res =
                BuildSlotMap(fused_sort->bindings, "LogicalProjection");
            if (!proj_slots_res.ok()) {
              return proj_slots_res.status();
            }
            auto exprs = CloneExprList(strip_proj->expressions);
            if (Status st = ResolvePhysicalExprList(
                    exprs, proj_slots_res.value(), lctx);
                !st.ok()) {
              return st;
            }
            PhysicalProperties proj_props =
                PropagateProjectionProperties(topn_props, *strip_proj);
            auto proj_node = std::make_unique<PhysicalProjectionNode>(
                std::move(exprs), strip_proj->schema, std::move(topn_node));
            AnnotateNodeCost(proj_node.get(), lctx);
            if (limit_known_empty) {
              proj_node->estimated_rows = 0.0;
            }
            return LoweredPlan{std::move(proj_node), std::move(proj_props)};
          }

          return LoweredPlan{std::move(topn_node), std::move(topn_props)};
        }
      }

      auto child = LowerSingleChild(lim, "LogicalLimit", required_order,
                                    child_limit_rows, lctx);
      if (!child.ok()) {
        return child.status();
      }

      out_props = std::move(child.value().props);
      phys = std::make_unique<PhysicalLimitNode>(
          std::move(limit_expr), std::move(offset_expr),
          std::move(child.value().node));
      break;
    }

    case LogicalPlanKind::DISTINCT: {
      const auto& dist = static_cast<const LogicalDistinct&>(logical);
      auto res = OptimizeDistinctNode(dist, required_order,
                                      enclosing_limit_rows, lctx);
      if (!res.ok()) {
        return res.status();
      }
      phys = std::move(res.value().node);
      out_props = std::move(res.value().props);
      break;
    }

    case LogicalPlanKind::LOCK_ROWS: {
      const auto& lr = static_cast<const LogicalLockRows&>(logical);
      auto child = LowerSingleChild(lr, "LogicalLockRows", required_order,
                                    enclosing_limit_rows, lctx);
      if (!child.ok()) {
        return child.status();
      }

      const auto& child_bindings = lr.children[0]->bindings;
      auto child_slots_res = BuildSlotMap(child_bindings, "LogicalLockRows");
      if (!child_slots_res.ok()) {
        return child_slots_res.status();
      }
      const SlotMap& child_slots = child_slots_res.value();

      // Resolve each target table's PK / `_rowid` bindings into physical
      // positions inside the child's output chunk.
      std::vector<RowLockPlanTarget> phys_targets;
      phys_targets.reserve(lr.logical_targets.size());
      for (const LogicalRowLockTarget& lt : lr.logical_targets) {
        RowLockPlanTarget pt;
        pt.table = lt.table;
        pt.mode = lt.mode;
        pt.wait_policy = lt.wait_policy;
        pt.pk_col_positions.reserve(lt.pk_col_bindings.size());
        for (const ColumnBinding& pk_b : lt.pk_col_bindings) {
          const auto it = child_slots.find(pk_b);
          if (it == child_slots.end()) {
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                "Planner::CreatePhysicalPlan: unresolved LockRows PK "
                "ColumnBinding (" +
                    std::to_string(pk_b.table_index) + ", " +
                    std::to_string(pk_b.column_index) + ")");
          }
          pt.pk_col_positions.push_back(it->second);
        }
        phys_targets.push_back(std::move(pt));
      }

      // Derive `epq_base_col_map` directly from surviving child bindings
      // belonging to `lr.epq_base_table_index`, mapping each surviving child
      // slot back to its full base-table column index.
      std::vector<std::pair<uint32_t, uint32_t>> epq_base_col_map;
      if (lr.single_base_table_epq &&
          lr.epq_base_table_index != ColumnBinding::kInvalidTableIndex) {
        for (uint32_t i = 0; i < static_cast<uint32_t>(child_bindings.size());
             ++i) {
          if (child_bindings[i].table_index == lr.epq_base_table_index) {
            epq_base_col_map.emplace_back(i, child_bindings[i].column_index);
          }
        }
      }

      // Resolve `epq_filter_predicate` against the full base-table layout
      // (`{epq_base_table_index, c} -> c`) because EPQ re-evaluates the filter
      // on a complete re-fetched base-table row.
      auto epq_pred =
          lr.epq_filter_predicate ? lr.epq_filter_predicate->Clone() : nullptr;
      if (epq_pred != nullptr) {
        SlotMap full_table_slots;
        if (lr.epq_base_table_index != ColumnBinding::kInvalidTableIndex &&
            !lr.logical_targets.empty() &&
            lr.logical_targets[0].table != nullptr) {
          const size_t ncols = lr.logical_targets[0].table->columns.size();
          full_table_slots.reserve(ncols);
          for (uint32_t c = 0; c < static_cast<uint32_t>(ncols); ++c) {
            full_table_slots.emplace(
                ColumnBinding{lr.epq_base_table_index, c}, c);
          }
        }
        if (Status st =
                ResolvePhysicalExpr(epq_pred.get(), full_table_slots, lctx);
            !st.ok()) {
          return st;
        }
      }

      out_props = std::move(child.value().props);
      phys = std::make_unique<PhysicalLockRowsNode>(
          std::move(phys_targets), lr.single_base_table_epq,
          std::move(epq_base_col_map), std::move(epq_pred),
          lr.single_row_streaming, std::move(child.value().node));
      break;
    }

    case LogicalPlanKind::INSERT: {
      const auto& ins = static_cast<const LogicalInsert&>(logical);
      auto child = LowerSingleChild(ins, "LogicalInsert", OrderSpec{},
                                    std::nullopt, lctx);
      if (!child.ok()) {
        return child.status();
      }

      std::optional<BoundOnConflict> phys_conflict;
      if (ins.on_conflict.has_value()) {
        phys_conflict = ins.on_conflict->Clone();
        if (phys_conflict->action == ast::OnConflictAction::DO_UPDATE &&
            ins.table != nullptr) {
          // Lower `DO UPDATE SET` and `WHERE` expressions against a combined
          // `2 * user_col_count` slot layout:
          //   - `[0 .. user_cols - 1]`: existing target row (`ins.table_index`)
          //   - `[user_cols .. 2 * user_cols - 1]`: proposed `EXCLUDED` row
          const size_t total = ins.table->columns.size();
          const uint32_t user_cols =
              (ins.table->has_hidden_rowid && total > 0)
                  ? static_cast<uint32_t>(total - 1)
                  : static_cast<uint32_t>(total);

          SlotMap conflict_slots;
          conflict_slots.reserve(static_cast<size_t>(user_cols) * 2);
          for (uint32_t c = 0; c < user_cols; ++c) {
            conflict_slots.emplace(ColumnBinding{ins.table_index, c}, c);
            conflict_slots.emplace(
                ColumnBinding{phys_conflict->excluded_table_index, c},
                user_cols + c);
          }

          for (BoundUpdateAssignment& assign : phys_conflict->assignments) {
            if (Status st = ResolvePhysicalExpr(assign.value.get(),
                                                conflict_slots, lctx);
                !st.ok()) {
              return st;
            }
          }
          if (Status st = ResolvePhysicalExpr(phys_conflict->where_expr.get(),
                                              conflict_slots, lctx);
              !st.ok()) {
            return st;
          }
        }
      }

      std::vector<BoundCheckConstraint> phys_checks;
      if (!ins.check_constraints.empty() && ins.table != nullptr) {
        const size_t total = ins.table->columns.size();
        const uint32_t user_cols = static_cast<uint32_t>(
            (ins.table->has_hidden_rowid && total > 0) ? (total - 1) : total);
        SlotMap check_slots;
        check_slots.reserve(user_cols);
        for (uint32_t c = 0; c < user_cols; ++c) {
          check_slots.emplace(ColumnBinding{ins.table_index, c}, c);
        }
        phys_checks.reserve(ins.check_constraints.size());
        for (const BoundCheckConstraint& chk : ins.check_constraints) {
          BoundCheckConstraint lowered = chk.Clone();
          if (Status st =
                  ResolvePhysicalExpr(lowered.expr.get(), check_slots, lctx);
              !st.ok()) {
            return st;
          }
          phys_checks.push_back(std::move(lowered));
        }
      }

      phys = std::make_unique<PhysicalInsertNode>(
          ins.table, ins.column_indices, std::move(child.value().node),
          ins.has_returning, ins.schema, std::move(phys_conflict),
          std::move(phys_checks));
      break;
    }

    case LogicalPlanKind::UPDATE: {
      const auto& upd = static_cast<const LogicalUpdate&>(logical);
      auto child = LowerSingleChild(upd, "LogicalUpdate", OrderSpec{},
                                    std::nullopt, lctx);
      if (!child.ok()) {
        return child.status();
      }

      auto slots_res = BuildSlotMap(upd.children[0]->bindings, "LogicalUpdate");
      if (!slots_res.ok()) {
        return slots_res.status();
      }
      const SlotMap& slots = slots_res.value();

      // Resolve every target table column's physical slot in `child` so
      // `JoinOrder` may reorder `target` to either side of a `FROM` join.
      std::vector<uint32_t> target_col_slots;
      std::vector<uint32_t> extra_returning_col_slots;
      if (upd.has_from_clause && upd.table != nullptr) {
        const size_t total = upd.table->columns.size();
        target_col_slots.reserve(total);
        for (uint32_t c = 0; c < static_cast<uint32_t>(total); ++c) {
          const auto it = slots.find(ColumnBinding{upd.table_index, c});
          if (it == slots.end()) {
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                "Planner: LogicalUpdate missing target column binding in "
                "FROM child");
          }
          target_col_slots.push_back(it->second);
        }

        if (upd.has_returning) {
          const size_t user_cols =
              (upd.table->has_hidden_rowid && total > 0) ? (total - 1) : total;
          for (size_t i = user_cols; i < upd.bindings.size(); ++i) {
            const auto it = slots.find(upd.bindings[i]);
            if (it == slots.end()) {
              return Status::Error(
                  SqlState::INTERNAL_ERROR,
                  "Planner: LogicalUpdate missing FROM RETURNING binding in "
                  "child");
            }
            extra_returning_col_slots.push_back(it->second);
          }
        }
      }

      auto assigns = CloneUpdateAssignments(upd.assignments);
      for (BoundUpdateAssignment& assign : assigns) {
        if (Status st = ResolvePhysicalExpr(assign.value.get(), slots, lctx);
            !st.ok()) {
          return st;
        }
      }

      auto where_pred =
          upd.where_predicate ? upd.where_predicate->Clone() : nullptr;
      if (Status st = ResolvePhysicalExpr(where_pred.get(), slots, lctx);
          !st.ok()) {
        return st;
      }

      std::vector<BoundCheckConstraint> phys_checks;
      if (!upd.check_constraints.empty() && upd.table != nullptr) {
        const size_t total = upd.table->columns.size();
        const uint32_t user_cols = static_cast<uint32_t>(
            (upd.table->has_hidden_rowid && total > 0) ? (total - 1) : total);
        SlotMap check_slots;
        check_slots.reserve(user_cols);
        for (uint32_t c = 0; c < user_cols; ++c) {
          check_slots.emplace(ColumnBinding{upd.table_index, c}, c);
        }
        phys_checks.reserve(upd.check_constraints.size());
        for (const BoundCheckConstraint& chk : upd.check_constraints) {
          BoundCheckConstraint lowered = chk.Clone();
          if (Status st =
                  ResolvePhysicalExpr(lowered.expr.get(), check_slots, lctx);
              !st.ok()) {
            return st;
          }
          phys_checks.push_back(std::move(lowered));
        }
      }

      phys = std::make_unique<PhysicalUpdateNode>(
          upd.table, std::move(assigns), std::move(child.value().node),
          std::move(where_pred), upd.has_returning, upd.schema,
          upd.has_from_clause, std::move(target_col_slots),
          std::move(extra_returning_col_slots), std::move(phys_checks));
      break;
    }

    case LogicalPlanKind::DELETE: {
      const auto& del = static_cast<const LogicalDelete&>(logical);
      auto child = LowerSingleChild(del, "LogicalDelete", OrderSpec{},
                                    std::nullopt, lctx);
      if (!child.ok()) {
        return child.status();
      }

      auto slots_res = BuildSlotMap(del.children[0]->bindings, "LogicalDelete");
      if (!slots_res.ok()) {
        return slots_res.status();
      }
      const SlotMap& slots = slots_res.value();

      std::vector<uint32_t> target_col_slots;
      std::vector<uint32_t> extra_returning_col_slots;
      if (del.has_from_clause && del.table != nullptr) {
        const size_t total = del.table->columns.size();
        target_col_slots.reserve(total);
        for (uint32_t c = 0; c < static_cast<uint32_t>(total); ++c) {
          const auto it = slots.find(ColumnBinding{del.table_index, c});
          if (it == slots.end()) {
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                "Planner: LogicalDelete missing target column binding in "
                "USING child");
          }
          target_col_slots.push_back(it->second);
        }

        if (del.has_returning) {
          const size_t user_cols =
              (del.table->has_hidden_rowid && total > 0) ? (total - 1) : total;
          for (size_t i = user_cols; i < del.bindings.size(); ++i) {
            const auto it = slots.find(del.bindings[i]);
            if (it == slots.end()) {
              return Status::Error(
                  SqlState::INTERNAL_ERROR,
                  "Planner: LogicalDelete missing USING RETURNING binding in "
                  "child");
            }
            extra_returning_col_slots.push_back(it->second);
          }
        }
      }

      auto where_pred =
          del.where_predicate ? del.where_predicate->Clone() : nullptr;
      if (Status st = ResolvePhysicalExpr(where_pred.get(), slots, lctx);
          !st.ok()) {
        return st;
      }

      phys = std::make_unique<PhysicalDeleteNode>(
          del.table, std::move(child.value().node), std::move(where_pred),
          del.has_returning, del.schema, del.has_from_clause,
          std::move(target_col_slots), std::move(extra_returning_col_slots));
      break;
    }
  }

  if (phys == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Planner::CreatePhysicalPlan: unknown LogicalPlanKind");
  }

  AnnotateNodeCost(phys.get(), lctx);

  // Align 1:1 physical row estimates with pre-warmed `LogicalProperties` for
  // already-unique `DISTINCT` and `known_empty` `HASH_AGG`/`SET_OP`/
  // `RECURSIVE_UNION` so `LowerJoinNode` Build/Probe decisions match
  // `JoinOrder`.
  if (lctx.opt_ctx.logical_props != nullptr) {
    const LogicalProperties& lp = lctx.opt_ctx.logical_props->Derive(logical);
    if ((phys->kind == PhysicalPlanKind::DISTINCT ||
         phys->kind == PhysicalPlanKind::SORTED_DISTINCT) &&
        !phys->children.empty() && phys->children[0] != nullptr) {
      if (lp.known_empty) {
        phys->estimated_rows = 0.0;
      } else if (logical.children.size() == 1 &&
                 logical.children[0] != nullptr) {
        const LogicalProperties& child_lp =
            lctx.opt_ctx.logical_props->Derive(*logical.children[0]);
        const std::unordered_set<ColumnBinding> all_cols(
            logical.bindings.begin(), logical.bindings.end());
        if (child_lp.max_one_row ||
            child_lp.HasUniqueKeySubsetOf(all_cols, /*require_strict=*/true)) {
          phys->estimated_rows = phys->children[0]->estimated_rows;
        }
      }
    } else if (lp.known_empty &&
               (phys->kind == PhysicalPlanKind::HASH_AGG ||
                phys->kind == PhysicalPlanKind::STREAM_AGG ||
                phys->kind == PhysicalPlanKind::SET_OP ||
                phys->kind == PhysicalPlanKind::RECURSIVE_UNION ||
                phys->kind == PhysicalPlanKind::LIMIT)) {
      phys->estimated_rows = lp.estimated_rows;
    }
  }

  return LoweredPlan{std::move(phys), std::move(out_props)};
}

// -----------------------------------------------------------------------------
// Post-Lowering Runtime Filter Pushdown (`AttachRuntimeFilters`)
// -----------------------------------------------------------------------------
//
// Traces non-null-safe equi-join probe keys from probe-filtering `HashJoin`s
// (`INNER`, `SEMI`, Build-outer `LEFT`) down to Probe-side `SeqScan` /
// `IndexScan` leaves, attaching immutable `RuntimeFilterBuildSpec` and
// `RuntimeFilterProbeSpec` descriptors. Enforces strict C6 nullability and
// `SINGLE` `21000` safety across nested `HashJoin` nodes.
struct RfTargetScan {
  PhysicalPlanNode* scan_node = nullptr;
  uint32_t probe_col_idx = 0;
  uint32_t table_col_idx = 0;
};

std::optional<RfTargetScan> TraceProbeColumnToScan(
    PhysicalPlanNode* node, uint32_t col_idx,
    const LogicalType& expected_type) {
  while (node != nullptr) {
    switch (node->kind) {
      case PhysicalPlanKind::SEQ_SCAN: {
        auto& scan = static_cast<PhysicalSeqScanNode&>(*node);
        if (col_idx >= scan.schema.size() ||
            col_idx >= scan.projected_col_indices.size()) {
          return std::nullopt;
        }
        if (scan.schema[col_idx].type != expected_type) {
          return std::nullopt;
        }
        return RfTargetScan{node, col_idx, scan.projected_col_indices[col_idx]};
      }

      case PhysicalPlanKind::INDEX_SCAN: {
        auto& scan = static_cast<PhysicalIndexScanNode&>(*node);
        if (col_idx >= scan.schema.size() ||
            col_idx >= scan.projected_col_indices.size()) {
          return std::nullopt;
        }
        if (scan.schema[col_idx].type != expected_type) {
          return std::nullopt;
        }
        return RfTargetScan{node, col_idx, scan.projected_col_indices[col_idx]};
      }

      case PhysicalPlanKind::MULTI_INDEX_SCAN: {
        auto& scan = static_cast<PhysicalMultiIndexScanNode&>(*node);
        if (col_idx >= scan.schema.size() ||
            col_idx >= scan.projected_col_indices.size()) {
          return std::nullopt;
        }
        if (scan.schema[col_idx].type != expected_type) {
          return std::nullopt;
        }
        return RfTargetScan{node, col_idx, scan.projected_col_indices[col_idx]};
      }

      case PhysicalPlanKind::FILTER: {
        const auto& filt = static_cast<const PhysicalFilterNode&>(*node);
        if (filt.children.size() != 1) {
          return std::nullopt;
        }
        // Never push a Runtime Filter below a filter containing a `VOLATILE`
        // scalar function or `BoundSubqueryExpr`, which could alter side-effect
        // invocation counts (e.g. `nextval()`).
        if (filt.predicate != nullptr &&
            AnyBoundExpr(*filt.predicate, [](const BoundExpr& e) {
              if (e.kind == BoundExprKind::SUBQUERY) {
                return true;
              }
              if (e.kind == BoundExprKind::SCALAR_FUNC) {
                const auto& sf = static_cast<const BoundScalarFuncExpr&>(e);
                return sf.func != nullptr &&
                       sf.func->volatility == FunctionVolatility::VOLATILE;
              }
              return false;
            })) {
          return std::nullopt;
        }
        node = filt.children[0].get();
        continue;
      }

      case PhysicalPlanKind::PROJECTION: {
        auto& proj = static_cast<PhysicalProjectionNode&>(*node);
        if (proj.children.size() != 1 || col_idx >= proj.expressions.size() ||
            proj.expressions[col_idx] == nullptr ||
            proj.expressions[col_idx]->kind != BoundExprKind::COLUMN_REF) {
          return std::nullopt;
        }
        // Never push a Runtime Filter below a projection evaluating ANY
        // `VOLATILE` scalar function or `BoundSubqueryExpr` (e.g. `nextval()`).
        for (const auto& expr : proj.expressions) {
          if (expr != nullptr &&
              AnyBoundExpr(*expr, [](const BoundExpr& e) {
                if (e.kind == BoundExprKind::SUBQUERY) {
                  return true;
                }
                if (e.kind == BoundExprKind::SCALAR_FUNC) {
                  const auto& sf = static_cast<const BoundScalarFuncExpr&>(e);
                  return sf.func != nullptr &&
                         sf.func->volatility == FunctionVolatility::VOLATILE;
                }
                return false;
              })) {
            return std::nullopt;
          }
        }
        col_idx =
            static_cast<const BoundColumnRefExpr&>(*proj.expressions[col_idx])
                .col_idx;
        node = proj.children[0].get();
        continue;
      }

      case PhysicalPlanKind::HASH_JOIN: {
        auto& hj = static_cast<PhysicalHashJoinNode&>(*node);
        if (hj.children.size() != 2 || hj.children[0] == nullptr ||
            hj.children[1] == nullptr) {
          return std::nullopt;
        }

        const size_t build_cols = hj.children[0]->schema.size();
        const size_t probe_cols = hj.children[1]->schema.size();

        bool trace_build = false;
        uint32_t child_col = 0;

        if (hj.join_type == JoinType::SEMI || hj.join_type == JoinType::ANTI) {
          if (col_idx >= probe_cols) {
            return std::nullopt;
          }
          trace_build = false;
          child_col = col_idx;
        } else if (hj.join_type == JoinType::MARK ||
                   hj.join_type == JoinType::SINGLE ||
                   hj.join_type == JoinType::FULL) {
          // Never push through MARK / SINGLE (preserves 3VL & `21000` errors)
          // or FULL outer joins.
          return std::nullopt;
        } else {
          if (hj.output_build_first) {
            if (col_idx < build_cols) {
              trace_build = true;
              child_col = col_idx;
            } else if (col_idx < build_cols + probe_cols) {
              trace_build = false;
              child_col = static_cast<uint32_t>(col_idx - build_cols);
            } else {
              return std::nullopt;
            }
          } else {
            if (col_idx < probe_cols) {
              trace_build = false;
              child_col = col_idx;
            } else if (col_idx < probe_cols + build_cols) {
              trace_build = true;
              child_col = static_cast<uint32_t>(col_idx - probe_cols);
            } else {
              return std::nullopt;
            }
          }
        }

        // Strict C6 safety check:
        //   - Into Build (`children[0]`): ONLY `INNER` / `LEFT`.
        //   - Into Probe (`children[1]`): ONLY `INNER` / `RIGHT` / `SEMI` /
        //     `ANTI`.
        if (trace_build) {
          if (hj.join_type != JoinType::INNER &&
              hj.join_type != JoinType::LEFT) {
            return std::nullopt;
          }
          node = hj.children[0].get();
        } else {
          if (hj.join_type != JoinType::INNER &&
              hj.join_type != JoinType::RIGHT &&
              hj.join_type != JoinType::SEMI &&
              hj.join_type != JoinType::ANTI) {
            return std::nullopt;
          }
          node = hj.children[1].get();
        }
        col_idx = child_col;
        continue;
      }

      default:
        return std::nullopt;
    }
  }
  return std::nullopt;
}

void AttachRuntimeFiltersRec(PhysicalPlanNode* node, uint32_t* next_filter_id) {
  if (node == nullptr) {
    return;
  }

  if (node->kind == PhysicalPlanKind::HASH_JOIN) {
    auto& hj = static_cast<PhysicalHashJoinNode&>(*node);
    const bool eligible_join =
        (hj.join_type == JoinType::INNER || hj.join_type == JoinType::SEMI ||
         hj.join_type == JoinType::LEFT);
    if (eligible_join && hj.children.size() == 2 && hj.children[1] != nullptr) {
      const size_t n_keys =
          std::min(hj.build_keys.size(), hj.probe_keys.size());
      for (size_t k = 0; k < n_keys; ++k) {
        if (k < hj.null_safe_keys.size() && hj.null_safe_keys[k]) {
          continue;
        }
        const BoundExpr* b_key = hj.build_keys[k].get();
        const BoundExpr* p_key = hj.probe_keys[k].get();
        if (b_key == nullptr || p_key == nullptr ||
            p_key->kind != BoundExprKind::COLUMN_REF) {
          continue;
        }
        if (b_key->return_type.id == TypeId::SQL_NULL ||
            b_key->return_type.id == TypeId::INVALID ||
            b_key->return_type != p_key->return_type) {
          continue;
        }
        if (ExprHasVolatileOrSubquery(b_key) ||
            ExprHasVolatileOrSubquery(p_key)) {
          continue;
        }

        const uint32_t probe_col =
            static_cast<const BoundColumnRefExpr&>(*p_key).col_idx;
        auto target = TraceProbeColumnToScan(hj.children[1].get(), probe_col,
                                             b_key->return_type);
        if (!target.has_value()) {
          continue;
        }

        const uint32_t fid = (*next_filter_id)++;
        hj.rf_builds.push_back(RuntimeFilterBuildSpec{fid, k});
        const RuntimeFilterProbeSpec probe_spec{fid, target->probe_col_idx,
                                                target->table_col_idx};
        if (target->scan_node->kind == PhysicalPlanKind::SEQ_SCAN) {
          static_cast<PhysicalSeqScanNode*>(target->scan_node)
              ->rf_probes.push_back(probe_spec);
        } else if (target->scan_node->kind == PhysicalPlanKind::INDEX_SCAN) {
          static_cast<PhysicalIndexScanNode*>(target->scan_node)
              ->rf_probes.push_back(probe_spec);
        } else if (target->scan_node->kind ==
                   PhysicalPlanKind::MULTI_INDEX_SCAN) {
          static_cast<PhysicalMultiIndexScanNode*>(target->scan_node)
              ->rf_probes.push_back(probe_spec);
        }
      }
    }
  }

  for (auto& child : node->children) {
    AttachRuntimeFiltersRec(child.get(), next_filter_id);
  }
}

}  // namespace

Result<std::unique_ptr<PhysicalPlanNode>> PhysicalOptimizer::Optimize(
    const LogicalPlanNode& logical, const OptimizerContext& ctx,
    SubqueryCompileFn compile_subquery) {
  // Pre-warm one scoped O(N) `LogicalPropertyDeriver` over the immutable
  // logical tree when the caller has not already attached one.
  std::optional<LogicalPropertyDeriver> local_deriver;
  OptimizerContext lower_opt_ctx = ctx;
  if (lower_opt_ctx.logical_props == nullptr) {
    local_deriver.emplace(ctx.catalog, ctx.snapshot_read_ts, ctx.cte_props,
                          SelectivityConfigFrom(ctx.config));
    (void)local_deriver->Derive(logical);
    lower_opt_ctx.logical_props = &(*local_deriver);
  }

  int merge_explore_budget = 16;
  LowerContext lctx{lower_opt_ctx, &merge_explore_budget, {}, compile_subquery};
  auto lowered_res =
      LowerLogicalNode(logical, OrderSpec{}, std::nullopt, lctx);
  if (!lowered_res.ok()) {
    return lowered_res.status();
  }

  std::unique_ptr<PhysicalPlanNode> root = std::move(lowered_res.value().node);
  if (ctx.config.toggles.enable_runtime_filter) {
    uint32_t next_filter_id = 0;
    AttachRuntimeFiltersRec(root.get(), &next_filter_id);
  }
  return root;
}

}  // namespace rocksql
