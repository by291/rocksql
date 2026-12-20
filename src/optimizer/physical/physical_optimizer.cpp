// =============================================================================
// optimizer/physical/physical_optimizer.cpp — Dedicated Physical Optimization Pass
// =============================================================================
//
// Implements `PhysicalOptimizer::Optimize`, shared physical-lowering helpers,
// and recursive `LogicalPlanNode -> PhysicalPlanNode` dispatch. Specialized
// lowerers live in sibling files:
//   - `physical_scan_candidates.cpp`: leaf Seq/Columnar/Index/MultiIndex scan
//     candidate selection, `SORT`, and `LIMIT`/`TopN` fusion
//   - `physical_vector_candidates.cpp`: HNSW Top-K vector scan candidates
//   - `physical_bm25_candidates.cpp`: BM25/BM25F filter/Top-K candidates &
//     tokenizer-invariance rewriting
//   - `physical_trigram_candidates.cpp`: Trigram LIKE/regex/similarity candidates
//   - `physical_dml_lowering.cpp`: `LOCK_ROWS`, `INSERT`, `UPDATE`, `DELETE`
//   - `physical_join_lowering.cpp`: five-way join algorithm competition
//   - `physical_ordered_agg.cpp`: `StreamAgg` vs `HashAgg` and `SortedDistinct`
//   - `rewrites/runtime_filter_pushdown.cpp`: Runtime Bloom/MinMax pushdown
// =============================================================================

#include "optimizer/physical/physical_optimizer.hpp"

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
#include "common/types/jsonpath.hpp"
#include "function/scalar_function.hpp"
#include "optimizer/analysis/correl_analysis.hpp"
#include "optimizer/analysis/expr_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/physical_properties.hpp"
#include "optimizer/cbo/cost_model.hpp"
#include "optimizer/cbo/selectivity_estimator.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_internal.hpp"
#include "optimizer/physical/physical_expr_lowering.hpp"
#include "optimizer/physical/physical_lowering_helpers.hpp"
#include "optimizer/physical/physical_optimizer_internal.hpp"
#include "optimizer/planner_internal.hpp"
#include "plan/physical_expr.hpp"

namespace rocksql {
namespace physical_opt_detail {

using planner_detail::AnnotateNodeCost;
using planner_detail::BuildSlotMap;
using planner_detail::LookupLogicalProps;
using planner_detail::LowerContext;
using planner_detail::SlotMap;

// Prices a candidate leaf plan under an enclosing `required_order` and optional
// constant `enclosing_limit_rows`:
//   - When `satisfies_order == true`, no parent `Sort`/`TopN` is needed and
//     streaming `LIMIT` early-stop prorates run cost.
//   - When `satisfies_order == false`, the parent must pay `TopN` (under
//     `LIMIT`) or full `Sort` above the candidate.
double ComputeEffectiveOrderedCost(const PhysicalPlanNode& node,
                                   bool satisfies_order,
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
      case PhysicalPlanKind::VECTOR_INDEX_SCAN:
      case PhysicalPlanKind::BM25_INDEX_SCAN:
      case PhysicalPlanKind::TRIGRAM_INDEX_SCAN:
      case PhysicalPlanKind::GIN_INDEX_SCAN:
      case PhysicalPlanKind::SPATIAL_INDEX_SCAN:
        return;
      case PhysicalPlanKind::FILTER:
      case PhysicalPlanKind::PROJECTION:
      case PhysicalPlanKind::LIMIT:
      case PhysicalPlanKind::LOCK_ROWS:
      case PhysicalPlanKind::STREAM_AGG:
      case PhysicalPlanKind::GAPFILL:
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

Result<LoweredPlan> LowerLogicalNode(const LogicalPlanNode& logical,
                                     const OrderSpec& required_order,
                                     std::optional<double> enclosing_limit_rows,
                                     const LowerContext& lctx,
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
          tf.func, std::move(args_res).value(), tf.bind_data, tf.schema,
          tf.projected_columns, tf.with_ordinality);
      break;
    }

    case LogicalPlanKind::JSON_TABLE: {
      const auto& jt = static_cast<const LogicalJsonTable&>(logical);
      const SlotMap empty_slots;

      auto ctx_res =
          LowerBoundExprToPhysical(jt.context_expr.get(), empty_slots, lctx);
      if (!ctx_res.ok()) {
        return ctx_res.status();
      }

      std::vector<PhysicalJsonPassingArg> phys_passing;
      phys_passing.reserve(jt.passing.size());
      for (const BoundJsonPassingArg& p : jt.passing) {
        auto p_res = LowerBoundExprToPhysical(p.expr.get(), empty_slots, lctx);
        if (!p_res.ok()) {
          return p_res.status();
        }
        phys_passing.push_back(PhysicalJsonPassingArg{
            .name = p.name,
            .expr = std::move(p_res).value(),
            .format = p.format,
        });
      }

      auto lower_plan =
          [&](auto& self, const BoundJsonTablePlanNode& bplan)
              -> Result<std::unique_ptr<PhysicalJsonTablePlanNode>> {
        auto scan_path = jsonpath::ParseJsonPath(bplan.path_canonical);
        if (!scan_path.ok()) {
          return scan_path.status();
        }

        auto pplan = std::make_unique<PhysicalJsonTablePlanNode>();
        pplan->compiled_path = std::move(scan_path).value();
        pplan->path_name = bplan.path_name;
        pplan->columns.reserve(bplan.columns.size());

        for (const BoundJsonTableColumn& bcol : bplan.columns) {
          PhysicalJsonTableColumn pcol;
          pcol.kind = bcol.kind;
          pcol.name = bcol.name;
          pcol.type = bcol.type;
          pcol.output_col_idx = bcol.output_col_idx;
          pcol.format = bcol.format;
          pcol.wrapper = bcol.wrapper;
          pcol.quotes = bcol.quotes;
          pcol.on_empty = bcol.on_empty;
          pcol.on_error = bcol.on_error;

          if (bcol.kind != JsonTableColKind::ORDINALITY) {
            auto col_path = jsonpath::ParseJsonPath(bcol.path_canonical);
            if (!col_path.ok()) {
              return col_path.status();
            }
            pcol.compiled_path = std::move(col_path).value();
          }

          if (bcol.on_empty_expr != nullptr) {
            pcol.on_empty_volatile = optimizer_detail::ExprHasVolatileOrSubquery(
                bcol.on_empty_expr.get());
            auto e_res = LowerBoundExprToPhysical(bcol.on_empty_expr.get(),
                                                  empty_slots, lctx);
            if (!e_res.ok()) {
              return e_res.status();
            }
            pcol.on_empty_expr = std::move(e_res).value();
          }

          if (bcol.on_error_expr != nullptr) {
            pcol.on_error_volatile = optimizer_detail::ExprHasVolatileOrSubquery(
                bcol.on_error_expr.get());
            auto e_res = LowerBoundExprToPhysical(bcol.on_error_expr.get(),
                                                  empty_slots, lctx);
            if (!e_res.ok()) {
              return e_res.status();
            }
            pcol.on_error_expr = std::move(e_res).value();
          }

          pplan->columns.push_back(std::move(pcol));
        }

        pplan->nested_children.reserve(bplan.nested_children.size());
        for (const auto& bchild : bplan.nested_children) {
          if (bchild == nullptr) {
            continue;
          }
          auto c_res = self(self, *bchild);
          if (!c_res.ok()) {
            return c_res.status();
          }
          pplan->nested_children.push_back(std::move(c_res).value());
        }

        return pplan;
      };

      if (jt.root_plan == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Planner: LogicalJsonTable missing root_plan");
      }
      auto pplan_res = lower_plan(lower_plan, *jt.root_plan);
      if (!pplan_res.ok()) {
        return pplan_res.status();
      }

      phys = std::make_unique<PhysicalJsonTableNode>(
          std::move(ctx_res).value(), jt.context_format, std::move(phys_passing),
          std::move(pplan_res).value(), jt.on_error, jt.alias, jt.schema,
          jt.projected_columns);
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
      scoped_phys_ctes.cte_producers[anc.cte_id] =
          PhysicalCteStats{prod_res.value().node->estimated_rows,
                           CostModel::ResolvePhysicalColumnSources(
                               *prod_res.value().node, lctx.opt_ctx)};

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

      auto cons_res =
          LowerLogicalNode(*anc.children[1], required_order,
                           enclosing_limit_rows, cons_lctx, zero_output_cols);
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

      auto child =
          LowerSingleChild(proj, "LogicalProjection", child_req,
                           enclosing_limit_rows, lctx, child_zero_cols);
      if (!child.ok()) {
        return child.status();
      }

      auto slots_res =
          BuildSlotMap(proj.children[0]->bindings, "LogicalProjection");
      if (!slots_res.ok()) {
        return slots_res.status();
      }

      std::vector<std::unique_ptr<BoundExpr>> rewritten_proj_exprs;
      bool any_proj_rewritten = false;
      for (const auto& e : proj.expressions) {
        if (RewriteBm25CallsOverLogicalChild(e.get(), proj.children[0].get(),
                                             lctx.opt_ctx.snapshot_read_ts) !=
            nullptr) {
          any_proj_rewritten = true;
          break;
        }
      }
      const std::vector<std::unique_ptr<BoundExpr>>* eff_proj_exprs =
          &proj.expressions;
      if (any_proj_rewritten) {
        rewritten_proj_exprs.reserve(proj.expressions.size());
        for (const auto& e : proj.expressions) {
          auto rw = RewriteBm25CallsOverLogicalChild(
              e.get(), proj.children[0].get(), lctx.opt_ctx.snapshot_read_ts);
          rewritten_proj_exprs.push_back((rw != nullptr) ? std::move(rw)
                                                         : e->Clone());
        }
        eff_proj_exprs = &rewritten_proj_exprs;
      }

      auto exprs_res = LowerBoundExprListToPhysical(*eff_proj_exprs,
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
      auto child =
          LowerSingleChild(sub, "LogicalSubquery", child_req,
                           enclosing_limit_rows, lctx, zero_output_cols);
      if (!child.ok()) {
        return child.status();
      }

      // Lower transparently to the child's physical plan while updating top
      // schema column names to match derived-table / CTE aliases and remapping
      // `PhysicalProperties` positionally into `sub.bindings`.
      LoweredPlan lowered = std::move(child).value();
      for (size_t i = 0;
           i < lowered.node->schema.size() && i < sub.schema.size(); ++i) {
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

        auto as_direct_col =
            [](const BoundExpr* e) noexcept -> const BoundColumnRefExpr* {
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

        auto left_res =
            LowerLogicalNode(*dj.children[0], left_req, std::nullopt, lctx);
        if (!left_res.ok()) {
          return left_res.status();
        }
        auto right_res =
            LowerLogicalNode(*pat.base_rhs, right_req, std::nullopt, lctx);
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
        auto phys_left_asof_res =
            LowerBoundExprToPhysical(pat.left_asof_key.get(), left_slots, lctx);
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
            r_items.push_back(
                PhysicalOrderByItem{tb.expr ? tb.expr->Clone() : nullptr,
                                    tb.is_desc, tb.nulls_first});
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
      auto dep_mark_test_res = LowerBoundExprToPhysical(dj.mark_test_expr.get(),
                                                        combined_slots, lctx);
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

    case LogicalPlanKind::GAPFILL: {
      const auto& gf = static_cast<const LogicalGapfill&>(logical);
      if (gf.children.size() != 1 || gf.children[0] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Planner::CreatePhysicalPlan: LogicalGapfill expected 1 child");
      }

      // Build synthetic column-ref exprs for `group_key_bindings` and
      // `bucket_binding` so we reuse `LogicalWindow`'s exact prefix-matching
      // `OrderSpec` alignment (eliminating redundant outer `ORDER BY` Sorts!).
      auto make_col_ref = [&](ColumnBinding b) -> std::unique_ptr<BoundExpr> {
        LogicalType t{TypeId::INVALID};
        std::string name;
        const LogicalPlanNode& ch = *gf.children[0];
        for (size_t i = 0; i < ch.bindings.size() && i < ch.schema.size();
             ++i) {
          if (ch.bindings[i] == b) {
            t = ch.schema[i].type;
            name = ch.schema[i].name;
            break;
          }
        }
        return std::make_unique<BoundColumnRefExpr>(b, std::move(t),
                                                    std::move(name));
      };

      std::vector<std::unique_ptr<BoundExpr>> group_ref_exprs;
      group_ref_exprs.reserve(gf.group_key_bindings.size());
      for (const ColumnBinding& gb : gf.group_key_bindings) {
        group_ref_exprs.push_back(make_col_ref(gb));
      }
      std::vector<BoundOrderByItem> bucket_ord;
      bucket_ord.push_back(BoundOrderByItem{
          make_col_ref(gf.bucket_binding),
          /*is_desc=*/false,
          /*nulls_first=*/false,
      });

      const OrderSpec child_req = BuildWindowRequiredOrder(
          gf.table_index, group_ref_exprs, bucket_ord, required_order);

      auto child = LowerSingleChild(gf, "LogicalGapfill", child_req,
                                    std::nullopt, lctx);
      if (!child.ok()) {
        return child.status();
      }

      auto slots_res = BuildSlotMap(gf.children[0]->bindings, "LogicalGapfill");
      if (!slots_res.ok()) {
        return slots_res.status();
      }
      const SlotMap& child_slots = slots_res.value();

      std::unique_ptr<PhysicalPlanNode> input_node =
          std::move(child.value().node);
      const PhysicalProperties& child_props = child.value().props;

      if (WindowOrderSatisfied(child_props, group_ref_exprs, bucket_ord)) {
        // Child already delivers `(group_keys, bucket ASC)` in order: skip
        // `PhysicalSort` and pin order preservation down through any parallel
        // scans underneath!
        MarkSubtreePreserveOrder(input_node.get());
        out_props = child_props;
      } else {
        std::vector<BoundOrderByItem> logical_sort_items;
        logical_sort_items.reserve(group_ref_exprs.size() + 1);

        std::vector<bool> grp_emitted(gf.group_key_bindings.size(), false);
        for (const OrderKey& pk : required_order.keys) {
          size_t match_idx = gf.group_key_bindings.size();
          for (size_t i = 0; i < gf.group_key_bindings.size(); ++i) {
            if (!grp_emitted[i] && gf.group_key_bindings[i] == pk.binding) {
              match_idx = i;
              break;
            }
          }
          if (match_idx == gf.group_key_bindings.size()) {
            break;
          }
          grp_emitted[match_idx] = true;
          logical_sort_items.push_back(BoundOrderByItem{
              group_ref_exprs[match_idx]->Clone(),
              pk.is_desc,
              pk.nulls_first,
          });
        }
        for (size_t i = 0; i < gf.group_key_bindings.size(); ++i) {
          if (!grp_emitted[i]) {
            logical_sort_items.push_back(BoundOrderByItem{
                group_ref_exprs[i]->Clone(),
                /*is_desc=*/false,
                /*nulls_first=*/false,
            });
          }
        }
        logical_sort_items.push_back(BoundOrderByItem{
            bucket_ord[0].expr->Clone(),
            /*is_desc=*/false,
            /*nulls_first=*/false,
        });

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

      auto bucket_it = child_slots.find(gf.bucket_binding);
      if (bucket_it == child_slots.end()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "LogicalGapfill: bucket_binding missing from child bindings");
      }
      const uint32_t bucket_slot = bucket_it->second;

      std::vector<uint32_t> group_slots;
      group_slots.reserve(gf.group_key_bindings.size());
      for (const ColumnBinding& gb : gf.group_key_bindings) {
        auto git = child_slots.find(gb);
        if (git == child_slots.end()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "LogicalGapfill: group_key_binding missing from child bindings");
        }
        group_slots.push_back(git->second);
      }

      auto lower_opt =
          [&](const std::unique_ptr<BoundExpr>& e)
          -> Result<std::unique_ptr<PhysicalExpr>> {
        if (e == nullptr) {
          return std::unique_ptr<PhysicalExpr>{nullptr};
        }
        return LowerBoundExprToPhysical(e.get(), child_slots, lctx);
      };

      auto width_res = lower_opt(gf.width_expr);
      if (!width_res.ok()) {
        return width_res.status();
      }
      auto start_res = lower_opt(gf.start_expr);
      if (!start_res.ok()) {
        return start_res.status();
      }
      auto finish_res = lower_opt(gf.finish_expr);
      if (!finish_res.ok()) {
        return finish_res.status();
      }
      auto origin_res = lower_opt(gf.origin_expr);
      if (!origin_res.ok()) {
        return origin_res.status();
      }
      auto offset_res = lower_opt(gf.offset_expr);
      if (!offset_res.ok()) {
        return offset_res.status();
      }
      auto tz_res = lower_opt(gf.timezone_expr);
      if (!tz_res.ok()) {
        return tz_res.status();
      }

      std::vector<PhysicalGapfillFillSpec> phys_fills;
      phys_fills.reserve(gf.fill_specs.size());
      for (const LogicalGapfillFillSpec& fs : gf.fill_specs) {
        auto inp_res = lower_opt(fs.input_expr);
        if (!inp_res.ok()) {
          return inp_res.status();
        }
        phys_fills.push_back(PhysicalGapfillFillSpec{
            .func_kind = (fs.func_kind == GapfillFuncKind::LOCF)
                             ? PhysicalGapfillFuncKind::LOCF
                             : PhysicalGapfillFuncKind::INTERPOLATE,
            .treat_null_as_missing = fs.treat_null_as_missing,
            .input_expr = std::move(inp_res).value(),
            .return_type = fs.input_expr ? fs.input_expr->return_type
                                         : LogicalType{TypeId::SQL_NULL},
            .col_name = fs.col_name,
        });
      }

      phys = std::make_unique<PhysicalGapfillNode>(
          bucket_slot, std::move(group_slots), std::move(width_res).value(),
          std::move(start_res).value(), std::move(finish_res).value(),
          std::move(origin_res).value(), std::move(offset_res).value(),
          std::move(tz_res).value(), gf.start_exclusive, gf.finish_inclusive,
          std::move(phys_fills), gf.schema, std::move(input_node));
      break;
    }

    case LogicalPlanKind::WINDOW: {
      const auto& win = static_cast<const LogicalWindow&>(logical);
      const OrderSpec child_req = BuildWindowRequiredOrder(
          win.table_index, win.partition_by, win.order_by, required_order);

      auto child =
          LowerSingleChild(win, "LogicalWindow", child_req, std::nullopt, lctx);
      if (!child.ok()) {
        return child.status();
      }

      auto slots_res = BuildSlotMap(win.children[0]->bindings, "LogicalWindow");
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

      auto phys_order_res = LowerOrderByItems(win.order_by, child_slots, lctx);
      if (!phys_order_res.ok()) {
        return phys_order_res.status();
      }

      auto phys_wins_res = LowerWindowSpecList(win.windows, child_slots, lctx);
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

      auto slots_res =
          BuildSlotMap(ptn.children[0]->bindings, "LogicalPartitionedTopN");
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
      AnnotateNodeCost(hash_phys.get(), lctx,
                       LookupLogicalProps(logical, lctx));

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

        auto ord_child_res = LowerSingleChild(
            ptn, "LogicalPartitionedTopN", presorted_req, std::nullopt, lctx);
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

        const bool hash_sat = required_order.Empty() ||
                              OrderSatisfies(hash_props, required_order);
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

    case LogicalPlanKind::SORT:
      return LowerSortNode(static_cast<const LogicalSort&>(logical),
                           enclosing_limit_rows, lctx);

    case LogicalPlanKind::LIMIT:
      return LowerLimitNode(static_cast<const LogicalLimit&>(logical),
                            required_order, enclosing_limit_rows, lctx,
                            zero_output_cols);

    case LogicalPlanKind::DISTINCT: {
      const auto& dist = static_cast<const LogicalDistinct&>(logical);
      return OptimizeDistinctNode(dist, required_order, enclosing_limit_rows,
                                  lctx);
    }

    case LogicalPlanKind::LOCK_ROWS:
      return LowerLockRowsNode(static_cast<const LogicalLockRows&>(logical),
                               required_order, enclosing_limit_rows, lctx);

    case LogicalPlanKind::INSERT:
      return LowerInsertNode(static_cast<const LogicalInsert&>(logical), lctx);

    case LogicalPlanKind::UPDATE:
      return LowerUpdateNode(static_cast<const LogicalUpdate&>(logical), lctx);

    case LogicalPlanKind::DELETE:
      return LowerDeleteNode(static_cast<const LogicalDelete&>(logical), lctx);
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
  planner_detail::LowerContext lctx{lower_opt_ctx,
                                    &merge_explore_budget,
                                    &failed_order_probes,
                                    {},
                                    compile_subquery};
  auto lowered_res = physical_opt_detail::LowerLogicalNode(logical, OrderSpec{},
                                                           std::nullopt, lctx);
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
    ctx.stats->multi_index_scans_selected +=
        count_multi(count_multi, root.get());
  }

  return root;
}

}  // namespace rocksql
