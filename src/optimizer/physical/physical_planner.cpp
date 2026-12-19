// =============================================================================
// optimizer/physical/physical_planner.cpp — Physical Slot Lowering & Planner Facade
// =============================================================================
//
// Implements the pure logical-to-physical boundary helpers in
// `rocksql::planner_detail` (`BuildSlotMap`, `AnnotateNodeCost`,
// `CompileSubqueryPhysicalPlan`) and the public `Planner` facade
// (`CreateLogicalPlan`, `OptimizeLogicalPlan`, `CreatePhysicalPlan`,
// `FormatExplain`).
// =============================================================================

#include "optimizer/planner.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/cbo/cost_model.hpp"
#include "optimizer/logical_planner.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/physical/physical_lowering_helpers.hpp"
#include "optimizer/physical/physical_optimizer.hpp"
#include "plan/explain.hpp"

namespace rocksql {
namespace planner_detail {

// Eagerly lowers an expression subquery's `BoundSelect` through the full
// `LogicalPlan -> OptimizeLogicalPlan -> PhysicalPlan` pipeline so
// `SubqueryExecutor` never invokes `Planner` at runtime and `EXPLAIN [ANALYZE]`
// can display and instrument the nested physical plan directly.
Result<std::shared_ptr<const PhysicalPlanNode>> CompileSubqueryPhysicalPlan(
    const BoundSelect& subquery, const OptimizerContext& parent_ctx) {
  auto logical_res = LogicalPlanner::CreateLogicalPlan(subquery);
  if (!logical_res.ok()) {
    return logical_res.status();
  }

  // Inherit outer `OptimizerContext` toggles, cost params, and active CTE
  // scopes while clearing `stats`, `logical_props`, and `subquery_memo` (the
  // subquery builds a brand-new `LogicalPlanNode` tree and may execute over a
  // transient `cloned_sub`, so nested subqueries must use their own scoped
  // memo matching `subquery`'s lifetime rather than inserting transient
  // pointers into the enclosing query's memo).
  OptimizerContext sub_ctx = parent_ctx;
  sub_ctx.stats = nullptr;
  sub_ctx.logical_props = nullptr;
  sub_ctx.subquery_memo = nullptr;

  std::unique_ptr<LogicalPlanNode> opt_logical =
      Planner::OptimizeLogicalPlan(std::move(logical_res).value(), sub_ctx);

  auto phys_res = Planner::CreatePhysicalPlan(*opt_logical, sub_ctx);
  if (!phys_res.ok()) {
    return phys_res.status();
  }

  return std::shared_ptr<const PhysicalPlanNode>(std::move(phys_res).value());
}

Result<SlotMap> BuildSlotMap(const std::vector<ColumnBinding>& bindings,
                             std::string_view context_label) {
  SlotMap slots;
  slots.reserve(bindings.size());
  for (size_t i = 0; i < bindings.size(); ++i) {
    if (!bindings[i].IsValid()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Planner::CreatePhysicalPlan: invalid ColumnBinding in " +
              std::string(context_label));
    }
    const auto [it, inserted] =
        slots.try_emplace(bindings[i], static_cast<uint32_t>(i));
    if (!inserted) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Planner::CreatePhysicalPlan: duplicate ColumnBinding (" +
              std::to_string(bindings[i].table_index) + ", " +
              std::to_string(bindings[i].column_index) + ") in " +
              std::string(context_label));
    }
  }
  return slots;
}

void AnnotateNodeCost(PhysicalPlanNode* node, const LowerContext& lctx,
                      const LogicalProperties* logical_props) {
  const CostEstimate est =
      CostModel::EstimatePhysicalNode(*node, lctx.opt_ctx, logical_props);
  node->estimated_rows = est.rows;
  node->estimated_cost = est.cost;
  node->estimated_startup_cost = est.startup_cost;

  // Cache bottom-up output row width in O(1) from child cached widths when
  // possible so parent joins / sorts / `PhysicalSubtreeHasParallelSource` never
  // re-walk descendant subtrees at O(N^2) cost.
  switch (node->kind) {
    case PhysicalPlanKind::FILTER:
    case PhysicalPlanKind::SORT:
    case PhysicalPlanKind::TOP_N:
    case PhysicalPlanKind::LIMIT:
    case PhysicalPlanKind::DISTINCT:
    case PhysicalPlanKind::SORTED_DISTINCT:
    case PhysicalPlanKind::LOCK_ROWS:
      if (!node->children.empty() && node->children[0] != nullptr &&
          node->children[0]->estimated_row_width_bytes > 0.0) {
        node->estimated_row_width_bytes =
            node->children[0]->estimated_row_width_bytes;
        return;
      }
      break;

    case PhysicalPlanKind::CTE_ANCHOR:
      if (node->children.size() >= 2 && node->children[1] != nullptr &&
          node->children[1]->estimated_row_width_bytes > 0.0) {
        node->estimated_row_width_bytes =
            node->children[1]->estimated_row_width_bytes;
        return;
      }
      break;

    case PhysicalPlanKind::HASH_JOIN:
    case PhysicalPlanKind::MERGE_JOIN:
    case PhysicalPlanKind::RANGE_JOIN:
    case PhysicalPlanKind::SPATIAL_JOIN:
    case PhysicalPlanKind::ASOF_JOIN:
    case PhysicalPlanKind::NESTED_LOOP_JOIN:
    case PhysicalPlanKind::DEPENDENT_JOIN:
    case PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
      if (node->children.size() >= 2 && node->children[0] != nullptr &&
          node->children[1] != nullptr &&
          node->children[0]->estimated_row_width_bytes > 0.0 &&
          node->children[1]->estimated_row_width_bytes > 0.0) {
        JoinType jt = JoinType::INNER;
        bool semi_uses_right = false;
        if (node->kind == PhysicalPlanKind::HASH_JOIN) {
          const auto* hj = static_cast<const PhysicalHashJoinNode*>(node);
          jt = hj->join_type;
          semi_uses_right = !hj->output_build_first;
        } else if (node->kind == PhysicalPlanKind::MERGE_JOIN) {
          jt = static_cast<const PhysicalMergeJoinNode*>(node)->join_type;
        } else if (node->kind == PhysicalPlanKind::RANGE_JOIN) {
          jt = static_cast<const PhysicalRangeJoinNode*>(node)->join_type;
          semi_uses_right = true;
        } else if (node->kind == PhysicalPlanKind::SPATIAL_JOIN) {
          jt = static_cast<const PhysicalSpatialJoinNode*>(node)->join_type;
          semi_uses_right = true;
        } else if (node->kind == PhysicalPlanKind::ASOF_JOIN) {
          jt = static_cast<const PhysicalAsOfJoinNode*>(node)->join_type;
        } else if (node->kind == PhysicalPlanKind::NESTED_LOOP_JOIN) {
          jt = static_cast<const PhysicalNestedLoopJoinNode*>(node)->join_type;
        } else if (node->kind == PhysicalPlanKind::DEPENDENT_JOIN) {
          jt = static_cast<const PhysicalDependentJoinNode*>(node)->join_type;
        } else if (node->kind == PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN) {
          jt = static_cast<const PhysicalIndexNestedLoopJoinNode*>(node)
                   ->join_type;
        }
        const double w0 = node->children[0]->estimated_row_width_bytes;
        const double w1 = node->children[1]->estimated_row_width_bytes;
        if (jt == JoinType::SEMI || jt == JoinType::ANTI) {
          node->estimated_row_width_bytes = semi_uses_right ? w1 : w0;
        } else if (jt == JoinType::MARK) {
          node->estimated_row_width_bytes = (semi_uses_right ? w1 : w0) + 1.0;
        } else {
          node->estimated_row_width_bytes =
              std::max(CostModel::kTupleHeaderOverheadBytes,
                       w0 + w1 - CostModel::kTupleHeaderOverheadBytes);
        }
        return;
      }
      break;
    }

    default:
      break;
  }

  const auto srcs =
      CostModel::ResolvePhysicalColumnSources(*node, lctx.opt_ctx);
  node->estimated_row_width_bytes =
      CostModel::EstimateSchemaRowWidthBytes(node->schema, srcs);
}

void AnnotateInljInnerScanCost(PhysicalIndexScanNode* inner_scan,
                               double per_probe_rows,
                               const LowerContext& lctx) {
  if (inner_scan == nullptr || inner_scan->table == nullptr) {
    return;
  }

  const std::shared_ptr<const TableStats> inner_tbl_stats =
      lctx.opt_ctx.catalog
          ? lctx.opt_ctx.catalog.GetTableStats(inner_scan->table->table_id)
          : nullptr;
  const StorageAccessPath path = CostModel::BuildIndexScanAccessPath(
      *inner_scan->table, inner_scan->spec, per_probe_rows, inner_tbl_stats,
      inner_scan->preserve_order);
  const CostEstimate est = CostModel::EstimateAccessPathCost(
      path, lctx.opt_ctx.config.cost, /*max_parallel_workers=*/1u);

  inner_scan->estimated_rows = est.rows;
  inner_scan->estimated_cost = est.cost;
  inner_scan->estimated_startup_cost = est.startup_cost;
  const auto srcs =
      CostModel::ResolvePhysicalColumnSources(*inner_scan, lctx.opt_ctx);
  inner_scan->estimated_row_width_bytes =
      CostModel::EstimateSchemaRowWidthBytes(inner_scan->schema, srcs);
}

}  // namespace planner_detail

// -----------------------------------------------------------------------------
// Public Optimizer & Physical Lowering Entry Points
// -----------------------------------------------------------------------------

Result<std::unique_ptr<LogicalPlanNode>> Planner::CreateLogicalPlan(
    const BoundStatement& stmt) {
  return LogicalPlanner::CreateLogicalPlan(stmt);
}

std::unique_ptr<LogicalPlanNode> Planner::OptimizeLogicalPlan(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx) {
  return Optimizer::Optimize(std::move(plan), ctx);
}

std::unique_ptr<LogicalPlanNode> Planner::OptimizeLogicalPlan(
    std::unique_ptr<LogicalPlanNode> plan, CatalogView catalog,
    uint64_t snapshot_read_ts) {
  OptimizerContext ctx;
  ctx.catalog = catalog;
  ctx.snapshot_read_ts = snapshot_read_ts;
  return OptimizeLogicalPlan(std::move(plan), ctx);
}

Result<std::unique_ptr<PhysicalPlanNode>> Planner::CreatePhysicalPlan(
    const LogicalPlanNode& logical, const OptimizerContext& ctx) {
  return PhysicalOptimizer::Optimize(
      logical, ctx, &planner_detail::CompileSubqueryPhysicalPlan);
}

Result<std::unique_ptr<PhysicalPlanNode>> Planner::CreatePhysicalPlan(
    const LogicalPlanNode& logical, CatalogView catalog,
    uint64_t snapshot_read_ts) {
  OptimizerContext ctx;
  ctx.catalog = catalog;
  ctx.snapshot_read_ts = snapshot_read_ts;
  return CreatePhysicalPlan(logical, ctx);
}

std::string Planner::FormatExplain(
    const PhysicalPlanNode& plan,
    const std::vector<OperatorTelemetry>* actual_stats, double total_elapsed_ms,
    bool show_buffers) {
  return FormatExplainTree(plan, actual_stats, total_elapsed_ms, show_buffers);
}

}  // namespace rocksql
