// =============================================================================
// optimizer/physical_optimizer.cpp — Dedicated Physical Optimization Pass
// =============================================================================
//
// Implements `PhysicalOptimizer::Optimize`, unified leaf access-path
// enumeration (`LowerGetLeaf`), and recursive `LogicalPlanNode ->
// PhysicalPlanNode` lowering dispatch. Five-way join algorithm competition,
// ordered aggregation / distinct, and Runtime Filter pushdown live in
// `physical_join_lowering.cpp`, `physical_ordered_agg.cpp`, and
// `runtime_filter_pushdown.cpp`.
// =============================================================================

#include "optimizer/physical/physical_optimizer.hpp"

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
#include "optimizer/analysis/correl_analysis.hpp"
#include "optimizer/cbo/cost_model.hpp"
#include "optimizer/physical/index_selection_internal.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_internal.hpp"
#include "optimizer/physical/physical_optimizer_internal.hpp"
#include "optimizer/analysis/physical_properties.hpp"
#include "optimizer/cbo/selectivity_estimator.hpp"
#include "optimizer/physical/physical_expr_lowering.hpp"
#include "optimizer/physical/physical_lowering_helpers.hpp"
#include "plan/physical_expr.hpp"
#include "optimizer/planner_internal.hpp"

namespace rocksql {
namespace physical_opt_detail {

using optimizer_detail::ExprHasVolatileOrSubquery;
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
                                 bool zero_output_cols = false) {
  const OptimizerToggles& toggles = lctx.opt_ctx.config.toggles;
  const CostParameters& cost_params = lctx.opt_ctx.config.cost;
  const BoundExpr* filter_pred =
      (enclosing_filter != nullptr) ? enclosing_filter->predicate.get()
                                    : nullptr;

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
    const bool shrink_zero_cols = zero_output_cols &&
                                  required_order.Empty() &&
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
        tuned_spec.ranges.size() == 1 &&
        tuned_spec.ranges[0].is_point_lookup && single.est_scan_rows <= 1.0;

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
  const bool seq_shrink_zero_cols = zero_output_cols &&
                                    required_order.Empty() &&
                                    enclosing_filter == nullptr;
  const std::vector<uint32_t> empty_seq_cols;
  const std::vector<ColumnSchema> empty_seq_schema;

  std::unique_ptr<PhysicalExpr> lowered_enclosing_pred;
  if (enclosing_filter != nullptr) {
    auto slots_res = ensure_get_slots();
    if (!slots_res.ok()) {
      return slots_res.status();
    }

    auto pred_res = LowerBoundExprToPhysical(
        enclosing_filter->predicate.get(), *slots_res.value(), lctx);
    if (!pred_res.ok()) {
      return pred_res.status();
    }
    lowered_enclosing_pred = std::move(pred_res).value();
  }

  auto has_simple_zonemap_predicate = [](const auto& self,
                                         const BoundExpr* expr) noexcept
      -> bool {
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
    PhysicalProperties props =
        seq_shrink_zero_cols ? PhysicalProperties{}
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

}  // namespace

// Validates that a unary logical operator has exactly 1 non-null child and
// recursively lowers that child into a physical node + properties.
Result<LoweredPlan> LowerSingleChild(const LogicalPlanNode& logical,
                                     std::string_view node_label,
                                     const OrderSpec& required_order,
                                     std::optional<double> enclosing_limit_rows,
                                     const LowerContext& lctx,
                                     bool zero_output_cols) {
  if (logical.children.size() != 1 || logical.children[0] == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Planner: " + std::string(node_label) + " expected 1 child");
  }
  return LowerLogicalNode(*logical.children[0], required_order,
                          enclosing_limit_rows, lctx, zero_output_cols);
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
      case PhysicalPlanKind::SEQ_SCAN: {
        auto* scan = static_cast<PhysicalSeqScanNode*>(cur);
        if (scan->scan_format == StorageFormat::ROW_ROCKSDB) {
          scan->preserve_order = true;
        }
        return;
      }
      case PhysicalPlanKind::INDEX_SCAN:
        static_cast<PhysicalIndexScanNode*>(cur)->preserve_order = true;
        return;
      case PhysicalPlanKind::FILTER:
      case PhysicalPlanKind::PROJECTION:
      case PhysicalPlanKind::LIMIT:
      case PhysicalPlanKind::LOCK_ROWS:
      case PhysicalPlanKind::STREAM_AGG:
      case PhysicalPlanKind::SORTED_DISTINCT:
      case PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN:
        cur = cur->children.empty() ? nullptr : cur->children[0].get();
        break;
      case PhysicalPlanKind::PARTITIONED_TOP_N:
        if (!static_cast<const PhysicalPartitionedTopNNode*>(cur)
                 ->input_presorted) {
          return;
        }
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
    std::optional<double> enclosing_limit_rows, const LowerContext& lctx,
    bool zero_output_cols) {
  std::unique_ptr<PhysicalPlanNode> phys;
  PhysicalProperties out_props;

  switch (logical.kind) {
    case LogicalPlanKind::GET: {
      return LowerGetLeaf(static_cast<const LogicalGet&>(logical),
                          /*enclosing_filter=*/nullptr, required_order,
                          enclosing_limit_rows, lctx, zero_output_cols);
    }

    case LogicalPlanKind::VIRTUAL_SCAN: {
      const auto& vs = static_cast<const LogicalVirtualScan&>(logical);
      phys = std::make_unique<PhysicalVirtualScanNode>(
          vs.virtual_table, vs.table_name, vs.projected_col_indices, vs.schema);
      break;
    }

    case LogicalPlanKind::VALUES: {
      const auto& vals = static_cast<const LogicalValues&>(logical);
      const SlotMap empty_slots;
      std::vector<std::vector<std::unique_ptr<PhysicalExpr>>> phys_rows;
      phys_rows.reserve(vals.rows.size());
      for (const auto& row : vals.rows) {
        auto row_res = LowerBoundExprListToPhysical(row, empty_slots, lctx);
        if (!row_res.ok()) {
          return row_res.status();
        }
        phys_rows.push_back(std::move(row_res).value());
      }
      phys = std::make_unique<PhysicalValuesNode>(vals.schema,
                                                  std::move(phys_rows));
      break;
    }

    case LogicalPlanKind::TABLE_FUNC: {
      const auto& tf = static_cast<const LogicalTableFunc&>(logical);
      const SlotMap empty_slots;
      auto args_res = LowerBoundExprListToPhysical(tf.args, empty_slots, lctx);
      if (!args_res.ok()) {
        return args_res.status();
      }

      phys = std::make_unique<PhysicalTableFuncNode>(
          tf.func, std::move(args_res).value(), tf.bind_data, tf.schema);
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
                                       enclosing_limit_rows, cons_lctx,
                                       zero_output_cols);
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

      // Fuse leaf-level `Filter(Get)` lowering so unified access-path search
      // sees the complete local predicate intact and prices `SeqScan` /
      // `IndexScan` / `MultiIndexScan` directly under `enclosing_limit_rows`.
      if (filter.children[0]->kind == LogicalPlanKind::GET) {
        return LowerGetLeaf(static_cast<const LogicalGet&>(*filter.children[0]),
                            &filter, required_order, enclosing_limit_rows, lctx,
                            zero_output_cols);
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

      auto pred_res = LowerBoundExprToPhysical(filter.predicate.get(),
                                               slots_res.value(), lctx);
      if (!pred_res.ok()) {
        return pred_res.status();
      }

      out_props = PropagateFilterProperties(child.value().props,
                                            filter.predicate.get());
      phys = std::make_unique<PhysicalFilterNode>(
          std::move(pred_res).value(), filter.schema,
          std::move(child.value().node));
      break;
    }

    case LogicalPlanKind::PROJECTION: {
      const auto& proj = static_cast<const LogicalProjection&>(logical);
      const OrderSpec child_req =
          MapRequiredOrderThroughProjection(proj, required_order);

      // Compute `child_zero_cols` strictly from whether `proj.expressions`
      // references zero bindings of `proj.children[0]` (never blindly forward
      // incoming `zero_output_cols` when a projection still evaluates child
      // column expressions such as `SELECT 1 / a`).
      bool child_zero_cols = false;
      if (proj.children.size() == 1 && proj.children[0] != nullptr) {
        ankerl::unordered_dense::set<ColumnBinding> proj_refs;
        for (const auto& expr : proj.expressions) {
          CollectReferencedBindings(expr.get(), &proj_refs);
        }
        bool refs_child = false;
        for (const ColumnBinding& b : proj.children[0]->bindings) {
          if (proj_refs.contains(b)) {
            refs_child = true;
            break;
          }
        }
        child_zero_cols = !refs_child;
      }

      auto child = LowerSingleChild(proj, "LogicalProjection", child_req,
                                    enclosing_limit_rows, lctx,
                                    child_zero_cols);
      if (!child.ok()) {
        return child.status();
      }

      auto slots_res =
          BuildSlotMap(proj.children[0]->bindings, "LogicalProjection");
      if (!slots_res.ok()) {
        return slots_res.status();
      }

      auto exprs_res = LowerBoundExprListToPhysical(proj.expressions,
                                                    slots_res.value(), lctx);
      if (!exprs_res.ok()) {
        return exprs_res.status();
      }

      out_props = PropagateProjectionProperties(child.value().props, proj);
      phys = std::make_unique<PhysicalProjectionNode>(
          std::move(exprs_res).value(), proj.schema,
          std::move(child.value().node));
      break;
    }

    case LogicalPlanKind::SUBQUERY: {
      const auto& sub = static_cast<const LogicalSubquery&>(logical);
      const OrderSpec child_req =
          MapRequiredOrderThroughSubquery(sub, required_order);
      auto child = LowerSingleChild(sub, "LogicalSubquery", child_req,
                                    enclosing_limit_rows, lctx,
                                    zero_output_cols);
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

      // Lower canonical PostgreSQL `LATERAL ... LIMIT 1` As-Of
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

        // Lower As-Of key expressions and optional pure RHS filter.
        auto phys_left_equi_res =
            LowerBoundExprListToPhysical(pat.left_equi_keys, left_slots, lctx);
        if (!phys_left_equi_res.ok()) {
          return phys_left_equi_res.status();
        }
        auto phys_right_equi_res = LowerBoundExprListToPhysical(
            pat.right_equi_keys, right_slots, lctx);
        if (!phys_right_equi_res.ok()) {
          return phys_right_equi_res.status();
        }
        auto phys_left_asof_res = LowerBoundExprToPhysical(
            pat.left_asof_key.get(), left_slots, lctx);
        if (!phys_left_asof_res.ok()) {
          return phys_left_asof_res.status();
        }
        auto phys_right_asof_res = LowerBoundExprToPhysical(
            pat.right_asof_key.get(), right_slots, lctx);
        if (!phys_right_asof_res.ok()) {
          return phys_right_asof_res.status();
        }
        auto phys_tie_breakers_res =
            LowerOrderByItems(pat.right_tie_breakers, right_slots, lctx);
        if (!phys_tie_breakers_res.ok()) {
          return phys_tie_breakers_res.status();
        }

        auto phys_left_equi = std::move(phys_left_equi_res).value();
        auto phys_right_equi = std::move(phys_right_equi_res).value();
        auto phys_left_asof = std::move(phys_left_asof_res).value();
        auto phys_right_asof = std::move(phys_right_asof_res).value();
        auto phys_tie_breakers = std::move(phys_tie_breakers_res).value();

        LoweredPlan left_low = std::move(left_res).value();
        LoweredPlan right_low = std::move(right_res).value();

        // Retain any pure uncorrelated RHS filter conjuncts below the RHS sort
        // (filter preserves scan ordering cleanly).
        if (!pat.pure_rhs_filters.empty()) {
          auto rhs_filters_res = LowerBoundExprListToPhysical(
              pat.pure_rhs_filters, right_slots, lctx);
          if (!rhs_filters_res.ok()) {
            return rhs_filters_res.status();
          }
          auto rhs_pred =
              CombinePhysicalAndConjuncts(std::move(rhs_filters_res).value());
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
          std::vector<PhysicalOrderByItem> l_items;
          l_items.reserve(phys_left_equi.size() + 1u);
          for (const auto& k : phys_left_equi) {
            l_items.push_back(PhysicalOrderByItem{k->Clone(), false, false});
          }
          l_items.push_back(PhysicalOrderByItem{
              phys_left_asof->Clone(), asof_is_desc, asof_nulls_first});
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
          std::vector<PhysicalOrderByItem> r_items;
          r_items.reserve(phys_right_equi.size() + 1u +
                          phys_tie_breakers.size());
          for (const auto& k : phys_right_equi) {
            r_items.push_back(PhysicalOrderByItem{k->Clone(), false, false});
          }
          r_items.push_back(PhysicalOrderByItem{
              phys_right_asof->Clone(), asof_is_desc, asof_nulls_first});
          for (const PhysicalOrderByItem& tb : phys_tie_breakers) {
            r_items.push_back(PhysicalOrderByItem{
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
            pat.join_type, pat.asof_op, std::move(phys_left_equi),
            std::move(phys_right_equi), std::move(phys_left_asof),
            std::move(phys_right_asof), std::move(asof_schema),
            std::move(left_low.node), std::move(right_low.node));
        AnnotateNodeCost(asof_node.get(), lctx, LookupLogicalProps(dj, lctx));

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

        std::vector<std::unique_ptr<PhysicalExpr>> proj_exprs;
        proj_exprs.reserve(left_col_count + pat.final_rhs_exprs.size());
        for (size_t i = 0; i < left_col_count; ++i) {
          proj_exprs.push_back(std::make_unique<PhysicalColumnRefExpr>(
              static_cast<uint32_t>(i), asof_node->schema[i].type,
              asof_node->schema[i].name));
        }
        auto final_rhs_res =
            LowerBoundExprListToPhysical(pat.final_rhs_exprs, asof_slots, lctx);
        if (!final_rhs_res.ok()) {
          return final_rhs_res.status();
        }
        for (auto& e : final_rhs_res.value()) {
          proj_exprs.push_back(std::move(e));
        }

        auto proj_node = std::make_unique<PhysicalProjectionNode>(
            std::move(proj_exprs), dj.schema, std::move(asof_node));
        AnnotateNodeCost(proj_node.get(), lctx, LookupLogicalProps(dj, lctx));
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

      auto dep_cond_res =
          LowerBoundExprToPhysical(dj.condition.get(), combined_slots, lctx);
      if (!dep_cond_res.ok()) {
        return dep_cond_res.status();
      }
      auto dep_mark_test_res = LowerBoundExprToPhysical(
          dj.mark_test_expr.get(), combined_slots, lctx);
      if (!dep_mark_test_res.ok()) {
        return dep_mark_test_res.status();
      }

      phys = std::make_unique<PhysicalDependentJoinNode>(
          dj.join_type, std::move(dep_cond_res).value(), dj.schema,
          std::move(left_res.value().node), std::move(right_res.value().node),
          std::move(dep_mark_test_res).value(), dj.mark_null_aware);
      break;
    }

    case LogicalPlanKind::AGGREGATE: {
      const auto& agg = static_cast<const LogicalAggregate&>(logical);
      return OptimizeAggregateNode(agg, required_order, enclosing_limit_rows,
                                   lctx);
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

        auto phys_sort_items_res =
            LowerOrderByItems(logical_sort_items, child_slots, lctx);
        if (!phys_sort_items_res.ok()) {
          return phys_sort_items_res.status();
        }

        auto sort_node = std::make_unique<PhysicalSortNode>(
            std::move(phys_sort_items_res).value(), std::move(input_node));
        AnnotateNodeCost(sort_node.get(), lctx);

        out_props = DeriveSortProperties(child_props, logical_sort_items);
        input_node = std::move(sort_node);
      }

      auto phys_part_res =
          LowerBoundExprListToPhysical(win.partition_by, child_slots, lctx);
      if (!phys_part_res.ok()) {
        return phys_part_res.status();
      }

      auto phys_order_res =
          LowerOrderByItems(win.order_by, child_slots, lctx);
      if (!phys_order_res.ok()) {
        return phys_order_res.status();
      }

      auto phys_wins_res =
          LowerWindowSpecList(win.windows, child_slots, lctx);
      if (!phys_wins_res.ok()) {
        return phys_wins_res.status();
      }

      phys = std::make_unique<PhysicalWindowNode>(
          std::move(phys_part_res).value(), std::move(phys_order_res).value(),
          std::move(phys_wins_res).value(), win.schema, std::move(input_node));
      break;
    }

    case LogicalPlanKind::PARTITIONED_TOP_N: {
      const auto& ptn = static_cast<const LogicalPartitionedTopN&>(logical);
      if (ptn.children.size() != 1 || ptn.children[0] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Planner::CreatePhysicalPlan: LogicalPartitionedTopN expected 1 "
            "child");
      }

      auto slots_res = BuildSlotMap(ptn.children[0]->bindings,
                                    "LogicalPartitionedTopN");
      if (!slots_res.ok()) {
        return slots_res.status();
      }
      const SlotMap& child_slots = slots_res.value();

      // Candidate 1: Hash-partitioned O(N log K) breaker (`input_presorted =
      // false`, empty child required order). When `partition_by` is empty, the
      // single partition emits in exact `order_by` order (enabling enclosing
      // `ORDER BY` sort elimination); otherwise output is unsorted.
      auto hash_child = LowerSingleChild(ptn, "LogicalPartitionedTopN",
                                         OrderSpec{}, std::nullopt, lctx);
      if (!hash_child.ok()) {
        return hash_child.status();
      }

      auto hash_part_res =
          LowerBoundExprListToPhysical(ptn.partition_by, child_slots, lctx);
      if (!hash_part_res.ok()) {
        return hash_part_res.status();
      }

      auto hash_order_res = LowerOrderByItems(ptn.order_by, child_slots, lctx);
      if (!hash_order_res.ok()) {
        return hash_order_res.status();
      }

      PhysicalProperties hash_props;
      if (ptn.partition_by.empty() && !ptn.order_by.empty()) {
        hash_props =
            DeriveSortProperties(hash_child.value().props, ptn.order_by);
      }

      auto hash_phys = std::make_unique<PhysicalPartitionedTopNNode>(
          ptn.func_kind, ptn.limit_k, std::move(hash_part_res).value(),
          std::move(hash_order_res).value(), ptn.schema,
          std::move(hash_child.value().node), /*input_presorted_in=*/false);
      AnnotateNodeCost(hash_phys.get(), lctx, LookupLogicalProps(logical, lctx));

      if (ptn.partition_by.empty()) {
        return LoweredPlan{std::move(hash_phys), std::move(hash_props)};
      }

      // Candidate 2: Single-operator streaming pre-sorted mode
      // (`input_presorted = true`, O(1)-RAM per-partition ranking). Probe child
      // with `(partition_by, order_by)` order; preserve `(partition_by,
      // order_by)` output order so an already-ordered `IndexScan` or PK
      // `SeqScan` eliminates both the hash heap AND any enclosing
      // `PhysicalSort`.
      const OrderSpec presorted_req = BuildWindowRequiredOrder(
          ptn.table_index, ptn.partition_by, ptn.order_by, required_order);
      const bool child_has_join = SubtreeContainsJoin(ptn.children[0].get());
      const bool can_probe_ordered =
          !presorted_req.Empty() &&
          (!child_has_join || (lctx.merge_explore_budget != nullptr &&
                               *lctx.merge_explore_budget > 0));
      if (can_probe_ordered) {
        if (child_has_join && lctx.merge_explore_budget != nullptr &&
            *lctx.merge_explore_budget > 0) {
          --(*lctx.merge_explore_budget);
        }

        auto ord_child_res = LowerSingleChild(ptn, "LogicalPartitionedTopN",
                                              presorted_req, std::nullopt, lctx);
        if (!ord_child_res.ok()) {
          return ord_child_res.status();
        }
        std::unique_ptr<PhysicalPlanNode> ord_input =
            std::move(ord_child_res.value().node);
        PhysicalProperties ord_props = std::move(ord_child_res.value().props);

        if (WindowOrderSatisfied(ord_props, ptn.partition_by, ptn.order_by)) {
          MarkSubtreePreserveOrder(ord_input.get());
        } else {
          std::vector<BoundOrderByItem> logical_sort_items;
          logical_sort_items.reserve(ptn.partition_by.size() +
                                     ptn.order_by.size());

          std::vector<bool> part_emitted(ptn.partition_by.size(), false);
          for (const OrderKey& pk : required_order.keys) {
            size_t match_idx = ptn.partition_by.size();
            for (size_t i = 0; i < ptn.partition_by.size(); ++i) {
              if (!part_emitted[i] && ptn.partition_by[i] != nullptr &&
                  ptn.partition_by[i]->kind == BoundExprKind::COLUMN_REF &&
                  static_cast<const BoundColumnRefExpr&>(*ptn.partition_by[i])
                          .binding == pk.binding) {
                match_idx = i;
                break;
              }
            }
            if (match_idx == ptn.partition_by.size()) {
              break;
            }
            part_emitted[match_idx] = true;
            logical_sort_items.push_back(BoundOrderByItem{
                ptn.partition_by[match_idx]->Clone(),
                pk.is_desc,
                pk.nulls_first,
            });
          }
          for (size_t i = 0; i < ptn.partition_by.size(); ++i) {
            if (!part_emitted[i]) {
              logical_sort_items.push_back(BoundOrderByItem{
                  ptn.partition_by[i]->Clone(),
                  /*is_desc=*/false,
                  /*nulls_first=*/false,
              });
            }
          }
          for (const BoundOrderByItem& ob : ptn.order_by) {
            logical_sort_items.push_back(BoundOrderByItem{
                ob.expr->Clone(),
                ob.is_desc,
                ob.nulls_first,
            });
          }

          auto sort_items_res =
              LowerOrderByItems(logical_sort_items, child_slots, lctx);
          if (!sort_items_res.ok()) {
            return sort_items_res.status();
          }

          auto sort_node = std::make_unique<PhysicalSortNode>(
              std::move(sort_items_res).value(), std::move(ord_input));
          AnnotateNodeCost(sort_node.get(), lctx);
          ord_props = DeriveSortProperties(ord_props, logical_sort_items);
          ord_input = std::move(sort_node);
        }

        auto ord_part_res =
            LowerBoundExprListToPhysical(ptn.partition_by, child_slots, lctx);
        if (!ord_part_res.ok()) {
          return ord_part_res.status();
        }
        auto ord_order_res = LowerOrderByItems(ptn.order_by, child_slots, lctx);
        if (!ord_order_res.ok()) {
          return ord_order_res.status();
        }

        auto ord_phys = std::make_unique<PhysicalPartitionedTopNNode>(
            ptn.func_kind, ptn.limit_k, std::move(ord_part_res).value(),
            std::move(ord_order_res).value(), ptn.schema, std::move(ord_input),
            /*input_presorted_in=*/true);
        AnnotateNodeCost(ord_phys.get(), lctx,
                         LookupLogicalProps(logical, lctx));

        const bool hash_sat =
            required_order.Empty() || OrderSatisfies(hash_props, required_order);
        const bool ord_sat =
            required_order.Empty() || OrderSatisfies(ord_props, required_order);

        const double hash_eff_cost = ComputeEffectiveOrderedCost(
            *hash_phys, hash_sat, enclosing_limit_rows, lctx);
        const double ord_eff_cost = ComputeEffectiveOrderedCost(
            *ord_phys, ord_sat, enclosing_limit_rows, lctx);

        if (ord_eff_cost < hash_eff_cost) {
          return LoweredPlan{std::move(ord_phys), std::move(ord_props)};
        }
      }

      return LoweredPlan{std::move(hash_phys), std::move(hash_props)};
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

      auto order_by_res =
          LowerOrderByItems(sort.order_by, slots_res.value(), lctx);
      if (!order_by_res.ok()) {
        return order_by_res.status();
      }

      phys = std::make_unique<PhysicalSortNode>(
          std::move(order_by_res).value(), std::move(child.value().node));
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

          auto sort_child_res = LowerLogicalNode(
              *fused_sort->children[0], child_req, child_limit_rows, lctx,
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
              auto slots_res = BuildSlotMap(fused_sort->bindings,
                                            "LogicalProjection");
              if (!slots_res.ok()) {
                return slots_res.status();
              }
              auto exprs_res = LowerBoundExprListToPhysical(
                  strip_proj->expressions, slots_res.value(), lctx);
              if (!exprs_res.ok()) {
                return exprs_res.status();
              }
              lim_props =
                  PropagateProjectionProperties(lim_props, *strip_proj);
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
            AnnotateNodeCost(lim_node.get(), lctx,
                             LookupLogicalProps(logical, lctx));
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

          auto order_by_res = LowerOrderByItems(
              fused_sort->order_by, sort_slots_res.value(), lctx);
          if (!order_by_res.ok()) {
            return order_by_res.status();
          }

          auto topn_node = std::make_unique<PhysicalTopNNode>(
              std::move(order_by_res).value(), std::move(limit_expr),
              std::move(offset_expr), std::move(sort_child.node));
          AnnotateNodeCost(topn_node.get(), lctx,
                           LookupLogicalProps(logical, lctx));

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
                PropagateProjectionProperties(topn_props, *strip_proj);
            auto proj_node = std::make_unique<PhysicalProjectionNode>(
                std::move(exprs_res).value(), strip_proj->schema,
                std::move(topn_node));
            AnnotateNodeCost(proj_node.get(), lctx,
                             LookupLogicalProps(logical, lctx));
            return LoweredPlan{std::move(proj_node), std::move(proj_props)};
          }

          return LoweredPlan{std::move(topn_node), std::move(topn_props)};
        }
      }

      auto child = LowerSingleChild(lim, "LogicalLimit", required_order,
                                    child_limit_rows, lctx, zero_output_cols);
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
      return OptimizeDistinctNode(dist, required_order, enclosing_limit_rows,
                                  lctx);
    }

    case LogicalPlanKind::LOCK_ROWS: {
      const auto& lr = static_cast<const LogicalLockRows&>(logical);
      LowerContext lock_child_lctx = lctx;
      lock_child_lctx.force_row_store = true;
      auto child = LowerSingleChild(lr, "LogicalLockRows", required_order,
                                    enclosing_limit_rows, lock_child_lctx);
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

      // Lower `epq_filter_predicate` against the full base-table layout
      // (`{epq_base_table_index, c} -> c`) because EPQ re-evaluates the filter
      // on a complete re-fetched base-table row.
      std::unique_ptr<PhysicalExpr> epq_pred;
      if (lr.epq_filter_predicate != nullptr) {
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
        auto epq_res = LowerBoundExprToPhysical(lr.epq_filter_predicate.get(),
                                                full_table_slots, lctx);
        if (!epq_res.ok()) {
          return epq_res.status();
        }
        epq_pred = std::move(epq_res).value();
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

      SlotMap conflict_slots;
      if (ins.on_conflict.has_value() &&
          ins.on_conflict->action == OnConflictAction::DO_UPDATE &&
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

        conflict_slots.reserve(static_cast<size_t>(user_cols) * 2);
        for (uint32_t c = 0; c < user_cols; ++c) {
          conflict_slots.emplace(ColumnBinding{ins.table_index, c}, c);
          conflict_slots.emplace(
              ColumnBinding{ins.on_conflict->excluded_table_index, c},
              user_cols + c);
        }
      }
      auto phys_conflict_res =
          LowerOnConflict(ins.on_conflict, conflict_slots, lctx);
      if (!phys_conflict_res.ok()) {
        return phys_conflict_res.status();
      }

      std::vector<PhysicalCheckConstraint> phys_checks;
      if (!ins.check_constraints.empty() && ins.table != nullptr) {
        const size_t total = ins.table->columns.size();
        const uint32_t user_cols = static_cast<uint32_t>(
            (ins.table->has_hidden_rowid && total > 0) ? (total - 1) : total);
        SlotMap check_slots;
        check_slots.reserve(user_cols);
        for (uint32_t c = 0; c < user_cols; ++c) {
          check_slots.emplace(ColumnBinding{ins.table_index, c}, c);
        }
        auto checks_res =
            LowerCheckConstraints(ins.check_constraints, check_slots, lctx);
        if (!checks_res.ok()) {
          return checks_res.status();
        }
        phys_checks = std::move(checks_res).value();
      }

      std::shared_ptr<const PhysicalFkCascadeExprMap> phys_fk_exprs;
      if (ins.fk_cascade_exprs != nullptr) {
        auto fk_res = LowerFkCascadeExprMap(*ins.fk_cascade_exprs);
        if (!fk_res.ok()) {
          return fk_res.status();
        }
        phys_fk_exprs = std::make_shared<const PhysicalFkCascadeExprMap>(
            std::move(fk_res).value());
      }

      phys = std::make_unique<PhysicalInsertNode>(
          ins.table, ins.column_indices, std::move(child.value().node),
          ins.has_returning, ins.schema, std::move(phys_conflict_res).value(),
          std::move(phys_checks), std::move(phys_fk_exprs));
      break;
    }

    case LogicalPlanKind::UPDATE: {
      const auto& upd = static_cast<const LogicalUpdate&>(logical);
      LowerContext dml_child_lctx = lctx;
      dml_child_lctx.force_row_store = true;
      auto child = LowerSingleChild(upd, "LogicalUpdate", OrderSpec{},
                                    std::nullopt, dml_child_lctx);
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

      auto assigns_res = LowerUpdateAssignments(upd.assignments, slots, lctx);
      if (!assigns_res.ok()) {
        return assigns_res.status();
      }

      auto where_pred_res =
          LowerBoundExprToPhysical(upd.where_predicate.get(), slots, lctx);
      if (!where_pred_res.ok()) {
        return where_pred_res.status();
      }

      std::vector<PhysicalCheckConstraint> phys_checks;
      if (!upd.check_constraints.empty() && upd.table != nullptr) {
        const size_t total = upd.table->columns.size();
        const uint32_t user_cols = static_cast<uint32_t>(
            (upd.table->has_hidden_rowid && total > 0) ? (total - 1) : total);
        SlotMap check_slots;
        check_slots.reserve(user_cols);
        for (uint32_t c = 0; c < user_cols; ++c) {
          check_slots.emplace(ColumnBinding{upd.table_index, c}, c);
        }
        auto checks_res =
            LowerCheckConstraints(upd.check_constraints, check_slots, lctx);
        if (!checks_res.ok()) {
          return checks_res.status();
        }
        phys_checks = std::move(checks_res).value();
      }

      std::shared_ptr<const PhysicalFkCascadeExprMap> phys_fk_exprs;
      if (upd.fk_cascade_exprs != nullptr) {
        auto fk_res = LowerFkCascadeExprMap(*upd.fk_cascade_exprs);
        if (!fk_res.ok()) {
          return fk_res.status();
        }
        phys_fk_exprs = std::make_shared<const PhysicalFkCascadeExprMap>(
            std::move(fk_res).value());
      }

      phys = std::make_unique<PhysicalUpdateNode>(
          upd.table, std::move(assigns_res).value(),
          std::move(child.value().node), std::move(where_pred_res).value(),
          upd.has_returning, upd.schema, upd.has_from_clause,
          std::move(target_col_slots), std::move(extra_returning_col_slots),
          std::move(phys_checks), std::move(phys_fk_exprs));
      break;
    }

    case LogicalPlanKind::DELETE: {
      const auto& del = static_cast<const LogicalDelete&>(logical);
      LowerContext dml_child_lctx = lctx;
      dml_child_lctx.force_row_store = true;
      auto child = LowerSingleChild(del, "LogicalDelete", OrderSpec{},
                                    std::nullopt, dml_child_lctx);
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
        // Single-table `DELETE` may receive a column-pruned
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
      // decoded from RocksDB (`[0 .. total - 1]`). Lower against full table
      // slots when `!has_from_clause` so pruned `DELETE` scans still re-check
      // arbitrary `WHERE` columns accurately under `READ COMMITTED` EPQ.
      std::unique_ptr<PhysicalExpr> where_pred;
      if (del.where_predicate != nullptr) {
        if (!del.has_from_clause && del.table != nullptr) {
          SlotMap full_table_slots;
          const size_t total = del.table->columns.size();
          full_table_slots.reserve(total);
          for (uint32_t c = 0; c < static_cast<uint32_t>(total); ++c) {
            full_table_slots.emplace(ColumnBinding{del.table_index, c}, c);
          }
          auto wp_res = LowerBoundExprToPhysical(del.where_predicate.get(),
                                                 full_table_slots, lctx);
          if (!wp_res.ok()) {
            return wp_res.status();
          }
          where_pred = std::move(wp_res).value();
        } else {
          auto wp_res =
              LowerBoundExprToPhysical(del.where_predicate.get(), slots, lctx);
          if (!wp_res.ok()) {
            return wp_res.status();
          }
          where_pred = std::move(wp_res).value();
        }
      }

      std::shared_ptr<const PhysicalFkCascadeExprMap> phys_fk_exprs;
      if (del.fk_cascade_exprs != nullptr) {
        auto fk_res = LowerFkCascadeExprMap(*del.fk_cascade_exprs);
        if (!fk_res.ok()) {
          return fk_res.status();
        }
        phys_fk_exprs = std::make_shared<const PhysicalFkCascadeExprMap>(
            std::move(fk_res).value());
      }

      phys = std::make_unique<PhysicalDeleteNode>(
          del.table, std::move(child.value().node), std::move(where_pred),
          del.has_returning, del.schema, del.has_from_clause,
          std::move(target_col_slots), std::move(extra_returning_col_slots),
          std::move(phys_fk_exprs));
      break;
    }
  }

  if (phys == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Planner::CreatePhysicalPlan: unknown LogicalPlanKind");
  }

  AnnotateNodeCost(phys.get(), lctx, LookupLogicalProps(logical, lctx));

  return LoweredPlan{std::move(phys), std::move(out_props)};
}

}  // namespace physical_opt_detail

Result<std::unique_ptr<PhysicalPlanNode>> PhysicalOptimizer::Optimize(
    const LogicalPlanNode& logical, const OptimizerContext& ctx,
    SubqueryCompileFn compile_subquery) {
  // Always ensure a scoped O(N) `LogicalPropertyDeriver` is pre-warmed from
  // `logical` root (even when caller attached an un-warmed deriver) so CTE /
  // `RecursiveUnion` producer scopes and descendant cardinalities are cached
  // before any physical node is costed.
  std::optional<LogicalPropertyDeriver> local_deriver;
  OptimizerContext lower_opt_ctx = ctx;
  if (lower_opt_ctx.logical_props == nullptr) {
    local_deriver.emplace(ctx.catalog, ctx.snapshot_read_ts, ctx.cte_props,
                          SelectivityConfigFrom(ctx));
    lower_opt_ctx.logical_props = &(*local_deriver);
  }
  (void)lower_opt_ctx.logical_props->Derive(logical);

  // Scope a per-compile `SubqueryCompileMemo` when the caller did not supply
  // one so competing physical candidates reuse compiled expression subqueries
  // in O(1) without leaking cache entries across compiles.
  std::optional<planner_detail::SubqueryCompileMemo> local_subquery_memo;
  if (lower_opt_ctx.subquery_memo == nullptr) {
    local_subquery_memo.emplace();
    lower_opt_ctx.subquery_memo = &(*local_subquery_memo);
  }

  int merge_explore_budget = 16;
  planner_detail::FailedOrderProbeCache failed_order_probes;
  planner_detail::LowerContext lctx{lower_opt_ctx, &merge_explore_budget,
                                    &failed_order_probes, {}, compile_subquery};
  auto lowered_res =
      physical_opt_detail::LowerLogicalNode(logical, OrderSpec{}, std::nullopt, lctx);
  if (!lowered_res.ok()) {
    return lowered_res.status();
  }

  std::unique_ptr<PhysicalPlanNode> root = std::move(lowered_res.value().node);
  if (ctx.config.toggles.enable_runtime_filter) {
    physical_opt_detail::AttachRuntimeFilters(root.get());
  }

  // Record `multi_index_scans_selected` strictly from the final committed
  // physical root so discarded probe branches never pollute optimizer stats.
  if (ctx.stats != nullptr && root != nullptr) {
    auto count_multi = [](const auto& self,
                          const PhysicalPlanNode* node) noexcept -> uint32_t {
      if (node == nullptr) {
        return 0;
      }
      uint32_t total =
          (node->kind == PhysicalPlanKind::MULTI_INDEX_SCAN) ? 1u : 0u;
      for (const auto& ch : node->children) {
        total += self(self, ch.get());
      }
      return total;
    };
    ctx.stats->multi_index_scans_selected += count_multi(count_multi, root.get());
  }

  return root;
}

}  // namespace rocksql
