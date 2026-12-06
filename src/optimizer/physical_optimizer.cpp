// =============================================================================
// optimizer/physical_optimizer.cpp — Dedicated Physical Optimization Pass
// =============================================================================
//
// Implements `PhysicalOptimizer::Optimize`, order-aware leaf scan
// enumeration (`LowerGetLeaf`, `LowerIndexScanLeaf`), and recursive
// `LogicalPlanNode -> PhysicalPlanNode` lowering dispatch. Join algorithm
// competition, ordered aggregation / distinct, and Runtime Filter pushdown
// live in `physical_join_lowering.cpp`, `physical_ordered_agg.cpp`, and
// `runtime_filter_pushdown.cpp`.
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
#include "optimizer/correl_analysis.hpp"
#include "optimizer/cost_model.hpp"
#include "optimizer/logical_properties.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_internal.hpp"
#include "optimizer/physical_optimizer_internal.hpp"
#include "optimizer/physical_properties.hpp"
#include "optimizer/selectivity_estimator.hpp"
#include "planner/physical_lowering_helpers.hpp"
#include "planner/planner_internal.hpp"

namespace rocksql {
namespace physical_opt_detail {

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

// Maximum `limit + offset` threshold for propagating a small per-batch row cap
// onto an unfiltered leaf `PhysicalSeqScanNode` or `PhysicalIndexScanNode`
// (Phase 6.2 H6.4). Keeps small-LIMIT OLTP probes on compact `<= 16`-row
// `DataChunk`s without fragmenting larger OLAP scans.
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


namespace {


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

    if (OrderSatisfies(check_props, required_order)) {
      scan_node->preserve_order = true;
    } else {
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
          scan_node->preserve_order = true;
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
        SelectivityConfigFrom(lctx.opt_ctx));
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

      auto cand_scan = std::make_unique<PhysicalIndexScanNode>(
          get.table, std::move(phys_spec), get.projected_col_indices,
          get.schema);
      cand_scan->preserve_order = true;
      std::unique_ptr<PhysicalPlanNode> cand_node = std::move(cand_scan);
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


}  // namespace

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

void MarkSubtreePreserveOrder(PhysicalPlanNode* node) noexcept {
  PhysicalPlanNode* cur = node;
  while (cur != nullptr) {
    switch (cur->kind) {
      case PhysicalPlanKind::SEQ_SCAN:
        static_cast<PhysicalSeqScanNode*>(cur)->preserve_order = true;
        return;
      case PhysicalPlanKind::INDEX_SCAN:
        static_cast<PhysicalIndexScanNode*>(cur)->preserve_order = true;
        return;
      case PhysicalPlanKind::FILTER:
      case PhysicalPlanKind::PROJECTION:
      case PhysicalPlanKind::LIMIT:
      case PhysicalPlanKind::LOCK_ROWS:
      case PhysicalPlanKind::STREAM_AGG:
      case PhysicalPlanKind::SORTED_DISTINCT:
        cur = cur->children.empty() ? nullptr : cur->children[0].get();
        break;
      case PhysicalPlanKind::CTE_ANCHOR:
        cur = (cur->children.size() >= 2) ? cur->children[1].get() : nullptr;
        break;
      default:
        return;
    }
  }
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

      // Phase 5.5b: Lower canonical PostgreSQL `LATERAL ... LIMIT 1` As-Of
      // joins directly into streaming `PhysicalAsOfJoinNode` with automatic
      // sort elimination on pre-ordered scans (zero custom SQL syntax).
      if (auto asof_pat = optimizer_detail::ExtractAsOfLateralPattern(dj);
          asof_pat.has_value()) {
        auto& pat = *asof_pat;
        const bool preceding =
            (pat.asof_op == BinaryOp::LTE || pat.asof_op == BinaryOp::LT);
        // Match RocksDB index ordering (`ASC NULLS LAST` for forward scan,
        // `DESC NULLS FIRST` for backward scan) so nullable `asof_key`
        // columns eliminate `PhysicalSortNode` cleanly.
        const bool asof_is_desc = !preceding;
        const bool asof_nulls_first = !preceding;

        auto as_direct_col = [](const BoundExpr* e) noexcept
            -> const BoundColumnRefExpr* {
          if (e == nullptr) {
            return nullptr;
          }
          if (e->kind == BoundExprKind::COLUMN_REF) {
            const auto* ref = static_cast<const BoundColumnRefExpr*>(e);
            return ref->binding.IsValid() ? ref : nullptr;
          }
          if (e->kind == BoundExprKind::CAST) {
            const auto& cast = static_cast<const BoundCastExpr&>(*e);
            if (cast.return_type.id == TypeId::INT8 && cast.arg != nullptr &&
                cast.arg->return_type.id == TypeId::INT4 &&
                cast.arg->kind == BoundExprKind::COLUMN_REF) {
              const auto* ref =
                  static_cast<const BoundColumnRefExpr*>(cast.arg.get());
              return ref->binding.IsValid() ? ref : nullptr;
            }
          }
          return nullptr;
        };

        // Construct required `OrderSpec`s for left & right children so
        // pre-ordered PK / secondary index scans eliminate explicit `Sort`.
        OrderSpec left_req;
        bool left_all_direct = true;
        for (const auto& k : pat.left_equi_keys) {
          if (const auto* ref = as_direct_col(k.get())) {
            left_req.keys.push_back(OrderKey{ref->binding, false, false});
          } else {
            left_all_direct = false;
          }
        }
        if (const auto* ref = as_direct_col(pat.left_asof_key.get())) {
          left_req.keys.push_back(
              OrderKey{ref->binding, asof_is_desc, asof_nulls_first});
        } else {
          left_all_direct = false;
        }
        if (!left_all_direct) {
          left_req.keys.clear();
        }

        OrderSpec right_req;
        bool right_all_direct = true;
        for (const auto& k : pat.right_equi_keys) {
          if (const auto* ref = as_direct_col(k.get())) {
            right_req.keys.push_back(OrderKey{ref->binding, false, false});
          } else {
            right_all_direct = false;
          }
        }
        if (const auto* ref = as_direct_col(pat.right_asof_key.get())) {
          right_req.keys.push_back(
              OrderKey{ref->binding, asof_is_desc, asof_nulls_first});
        } else {
          right_all_direct = false;
        }
        for (const BoundOrderByItem& tb : pat.right_tie_breakers) {
          if (const auto* ref = as_direct_col(tb.expr.get())) {
            right_req.keys.push_back(
                OrderKey{ref->binding, tb.is_desc, tb.nulls_first});
          } else {
            right_all_direct = false;
          }
        }
        if (!right_all_direct) {
          right_req.keys.clear();
        }

        auto left_res = LowerLogicalNode(*dj.children[0], left_req,
                                         std::nullopt, lctx);
        if (!left_res.ok()) {
          return left_res.status();
        }
        auto right_res = LowerLogicalNode(*pat.base_rhs, right_req,
                                          std::nullopt, lctx);
        if (!right_res.ok()) {
          return right_res.status();
        }

        auto left_slots_res =
            BuildSlotMap(dj.children[0]->bindings, "AsOfJoin.left");
        if (!left_slots_res.ok()) {
          return left_slots_res.status();
        }
        auto right_slots_res =
            BuildSlotMap(pat.base_rhs->bindings, "AsOfJoin.right");
        if (!right_slots_res.ok()) {
          return right_slots_res.status();
        }
        const SlotMap& left_slots = left_slots_res.value();
        const SlotMap& right_slots = right_slots_res.value();

        // Resolve As-Of key expressions and optional pure RHS filter.
        if (Status st = ResolvePhysicalExprList(pat.left_equi_keys, left_slots,
                                                lctx);
            !st.ok()) {
          return st;
        }
        if (Status st = ResolvePhysicalExprList(pat.right_equi_keys,
                                                right_slots, lctx);
            !st.ok()) {
          return st;
        }
        if (Status st = ResolvePhysicalExpr(pat.left_asof_key.get(), left_slots,
                                            lctx);
            !st.ok()) {
          return st;
        }
        if (Status st = ResolvePhysicalExpr(pat.right_asof_key.get(),
                                            right_slots, lctx);
            !st.ok()) {
          return st;
        }
        for (BoundOrderByItem& tb : pat.right_tie_breakers) {
          if (Status st =
                  ResolvePhysicalExpr(tb.expr.get(), right_slots, lctx);
              !st.ok()) {
            return st;
          }
        }

        LoweredPlan left_low = std::move(left_res).value();
        LoweredPlan right_low = std::move(right_res).value();

        // Retain any pure uncorrelated RHS filter conjuncts below the RHS sort
        // (filter preserves scan ordering cleanly).
        if (!pat.pure_rhs_filters.empty()) {
          if (Status st = ResolvePhysicalExprList(pat.pure_rhs_filters,
                                                  right_slots, lctx);
              !st.ok()) {
            return st;
          }
          auto rhs_pred = CombineAndConjuncts(std::move(pat.pure_rhs_filters));
          auto r_schema = right_low.node->schema;
          auto flt_node = std::make_unique<PhysicalFilterNode>(
              std::move(rhs_pred), std::move(r_schema),
              std::move(right_low.node));
          AnnotateNodeCost(flt_node.get(), lctx);
          right_low.node = std::move(flt_node);
        }

        // Wrap `PhysicalSortNode` strictly when `PhysicalProperties` does not
        // already satisfy the required stream order.
        const bool l_needs_sort =
            !left_all_direct || !OrderSatisfies(left_low.props, left_req);
        if (l_needs_sort) {
          std::vector<BoundOrderByItem> l_items;
          l_items.reserve(pat.left_equi_keys.size() + 1u);
          for (const auto& k : pat.left_equi_keys) {
            l_items.push_back(BoundOrderByItem{k->Clone(), false, false});
          }
          l_items.push_back(BoundOrderByItem{
              pat.left_asof_key->Clone(), asof_is_desc, asof_nulls_first});
          auto l_sort = std::make_unique<PhysicalSortNode>(
              std::move(l_items), std::move(left_low.node));
          AnnotateNodeCost(l_sort.get(), lctx);
          left_low.node = std::move(l_sort);
          left_low.props.order = left_req;
        } else {
          MarkSubtreePreserveOrder(left_low.node.get());
        }

        const bool r_needs_sort =
            !right_all_direct || !OrderSatisfies(right_low.props, right_req);
        if (r_needs_sort) {
          std::vector<BoundOrderByItem> r_items;
          r_items.reserve(pat.right_equi_keys.size() + 1u +
                          pat.right_tie_breakers.size());
          for (const auto& k : pat.right_equi_keys) {
            r_items.push_back(BoundOrderByItem{k->Clone(), false, false});
          }
          r_items.push_back(BoundOrderByItem{
              pat.right_asof_key->Clone(), asof_is_desc, asof_nulls_first});
          for (const BoundOrderByItem& tb : pat.right_tie_breakers) {
            r_items.push_back(BoundOrderByItem{
                tb.expr ? tb.expr->Clone() : nullptr, tb.is_desc,
                tb.nulls_first});
          }
          auto r_sort = std::make_unique<PhysicalSortNode>(
              std::move(r_items), std::move(right_low.node));
          AnnotateNodeCost(r_sort.get(), lctx);
          right_low.node = std::move(r_sort);
        } else {
          MarkSubtreePreserveOrder(right_low.node.get());
        }

        const size_t left_col_count = left_low.node->schema.size();
        std::vector<ColumnSchema> asof_schema;
        asof_schema.reserve(left_col_count + right_low.node->schema.size());
        asof_schema.insert(asof_schema.end(), left_low.node->schema.begin(),
                           left_low.node->schema.end());
        asof_schema.insert(asof_schema.end(), right_low.node->schema.begin(),
                           right_low.node->schema.end());

        auto asof_node = std::make_unique<PhysicalAsOfJoinNode>(
            pat.join_type, pat.asof_op, std::move(pat.left_equi_keys),
            std::move(pat.right_equi_keys), std::move(pat.left_asof_key),
            std::move(pat.right_asof_key), std::move(asof_schema),
            std::move(left_low.node), std::move(right_low.node));
        AnnotateNodeCost(asof_node.get(), lctx);

        // Preserve left-side output ordering (As-Of emits rows in exact left
        // cursor order).
        PhysicalProperties out_props;
        out_props.order = left_low.props.order;
        out_props.constant_bindings = left_low.props.constant_bindings;
        out_props.non_null_bindings = left_low.props.non_null_bindings;

        if (!pat.needs_projection) {
          for (size_t i = 0;
               i < asof_node->schema.size() && i < dj.schema.size(); ++i) {
            asof_node->schema[i].name = dj.schema[i].name;
          }
          return LoweredPlan{std::move(asof_node), std::move(out_props)};
        }

        // Wrap a thin post-join `PhysicalProjectionNode` (`[left || final RHS]`)
        // so output columns match `dj.schema` verbatim even when `LATERAL`
        // omitted `ORDER BY` columns or projected derived expressions.
        std::vector<ColumnBinding> asof_bindings = dj.children[0]->bindings;
        asof_bindings.insert(asof_bindings.end(),
                             pat.base_rhs->bindings.begin(),
                             pat.base_rhs->bindings.end());
        auto asof_slots_res = BuildSlotMap(asof_bindings, "AsOfJoin.combined");
        if (!asof_slots_res.ok()) {
          return asof_slots_res.status();
        }
        const SlotMap& asof_slots = asof_slots_res.value();

        std::vector<std::unique_ptr<BoundExpr>> proj_exprs;
        proj_exprs.reserve(left_col_count + pat.final_rhs_exprs.size());
        for (size_t i = 0; i < left_col_count; ++i) {
          proj_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
              static_cast<uint32_t>(i), asof_node->schema[i].type,
              asof_node->schema[i].name));
        }
        if (Status st = ResolvePhysicalExprList(pat.final_rhs_exprs, asof_slots,
                                                lctx);
            !st.ok()) {
          return st;
        }
        for (auto& e : pat.final_rhs_exprs) {
          proj_exprs.push_back(std::move(e));
        }

        auto proj_node = std::make_unique<PhysicalProjectionNode>(
            std::move(proj_exprs), dj.schema, std::move(asof_node));
        AnnotateNodeCost(proj_node.get(), lctx);
        return LoweredPlan{std::move(proj_node), std::move(out_props)};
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
            SelectivityConfigFrom(lctx.opt_ctx));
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

      // Compute small bounded `limit + offset` batch cap (`1..16`) for H6.4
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
            if (small_batch_cap > 0 && !lim_node->children.empty()) {
              PropagateSmallLimitBatchCap(lim_node->children[0].get(),
                                          small_batch_cap);
            }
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
      if (small_batch_cap > 0 && !phys->children.empty()) {
        PropagateSmallLimitBatchCap(phys->children[0].get(), small_batch_cap);
      }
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
          std::move(phys_checks), ins.fk_cascade_exprs);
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
          std::move(extra_returning_col_slots), std::move(phys_checks),
          upd.fk_cascade_exprs);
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
      } else if (!del.has_from_clause && del.table != nullptr) {
        // Phase 6.2 H6.5a: single-table `DELETE` may receive a column-pruned
        // child chunk. Map each table column `c` to its physical slot in
        // `child`, or `UINT32_MAX` when pruned out by `PruneColumnsInPlan`.
        const size_t total = del.table->columns.size();
        target_col_slots.reserve(total);
        for (uint32_t c = 0; c < static_cast<uint32_t>(total); ++c) {
          const auto it = slots.find(ColumnBinding{del.table_index, c});
          target_col_slots.push_back(it != slots.end() ? it->second
                                                       : UINT32_MAX);
        }
      }

      // Critical EPQ Invariant: `PhysicalDelete`'s `where_predicate_` is ONLY
      // evaluated by `CheckPostLockRow()` against a fresh FULL-TABLE-WIDTH row
      // decoded from RocksDB (`[0 .. total - 1]`). Resolve against full table
      // slots when `!has_from_clause` so pruned `DELETE` scans still re-check
      // arbitrary `WHERE` columns accurately under `READ COMMITTED` EPQ.
      auto where_pred =
          del.where_predicate ? del.where_predicate->Clone() : nullptr;
      if (where_pred != nullptr) {
        if (!del.has_from_clause && del.table != nullptr) {
          SlotMap full_table_slots;
          const size_t total = del.table->columns.size();
          full_table_slots.reserve(total);
          for (uint32_t c = 0; c < static_cast<uint32_t>(total); ++c) {
            full_table_slots.emplace(ColumnBinding{del.table_index, c}, c);
          }
          if (Status st = ResolvePhysicalExpr(where_pred.get(),
                                              full_table_slots, lctx);
              !st.ok()) {
            return st;
          }
        } else {
          if (Status st = ResolvePhysicalExpr(where_pred.get(), slots, lctx);
              !st.ok()) {
            return st;
          }
        }
      }

      phys = std::make_unique<PhysicalDeleteNode>(
          del.table, std::move(child.value().node), std::move(where_pred),
          del.has_returning, del.schema, del.has_from_clause,
          std::move(target_col_slots), std::move(extra_returning_col_slots),
          del.fk_cascade_exprs);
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


}  // namespace physical_opt_detail

Result<std::unique_ptr<PhysicalPlanNode>> PhysicalOptimizer::Optimize(
    const LogicalPlanNode& logical, const OptimizerContext& ctx,
    SubqueryCompileFn compile_subquery) {
  // Pre-warm one scoped O(N) `LogicalPropertyDeriver` over the immutable
  // logical tree when the caller has not already attached one.
  std::optional<LogicalPropertyDeriver> local_deriver;
  OptimizerContext lower_opt_ctx = ctx;
  if (lower_opt_ctx.logical_props == nullptr) {
    local_deriver.emplace(ctx.catalog, ctx.snapshot_read_ts, ctx.cte_props,
                          SelectivityConfigFrom(ctx));
    (void)local_deriver->Derive(logical);
    lower_opt_ctx.logical_props = &(*local_deriver);
  }

  int merge_explore_budget = 16;
  planner_detail::LowerContext lctx{lower_opt_ctx, &merge_explore_budget, {}, compile_subquery};
  auto lowered_res =
      physical_opt_detail::LowerLogicalNode(logical, OrderSpec{}, std::nullopt, lctx);
  if (!lowered_res.ok()) {
    return lowered_res.status();
  }

  std::unique_ptr<PhysicalPlanNode> root = std::move(lowered_res.value().node);
  if (ctx.config.toggles.enable_runtime_filter) {
    physical_opt_detail::AttachRuntimeFilters(root.get());
  }
  return root;
}

}  // namespace rocksql
