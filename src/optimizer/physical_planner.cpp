// =============================================================================
// optimizer/physical_planner.cpp — Physical Slot Lowering & Planner Facade
// =============================================================================
//
// Implements the pure logical-to-physical boundary helpers in
// `rocksql::planner_detail` (`BuildSlotMap`, `ResolvePhysicalExpr`,
// `ResolvePhysicalExprList`, `ResolveIndexScanSpecRanges`, `AnnotateNodeCost`)
// and the public `Planner` facade (`CreateLogicalPlan`, `OptimizeLogicalPlan`,
// `CreatePhysicalPlan`, `FormatExplain`).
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

#include "binder/bound_expr_visitor.hpp"
#include "optimizer/cost_model.hpp"
#include "optimizer/logical_properties.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/physical_lowering_helpers.hpp"
#include "optimizer/physical_optimizer.hpp"
#include "planner/explain.hpp"
#include "planner/logical_planner.hpp"

namespace rocksql {
namespace {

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
  // scopes while clearing `stats` and `logical_props` (the subquery builds a
  // brand-new `LogicalPlanNode` tree whose node pointers must not share the
  // outer tree's property cache).
  OptimizerContext sub_ctx = parent_ctx;
  sub_ctx.stats = nullptr;
  sub_ctx.logical_props = nullptr;

  std::unique_ptr<LogicalPlanNode> opt_logical =
      Planner::OptimizeLogicalPlan(std::move(logical_res).value(), sub_ctx);

  auto phys_res = Planner::CreatePhysicalPlan(*opt_logical, sub_ctx);
  if (!phys_res.ok()) {
    return phys_res.status();
  }

  return std::shared_ptr<const PhysicalPlanNode>(std::move(phys_res).value());
}

// Walks `sel` recursively and resolves `BoundOuterColRefExpr::outer_col_idx`
// strictly for references whose `outer_depth == target_depth`. Deeper outer
// refs (`outer_depth > target_depth`) belong to an enclosing ancestor scope
// whose `CreatePhysicalPlan` already resolved them, and shallower refs belong
// to nested subqueries resolved when those subqueries lower.
Status ResolveSubqueryOuterSlots(BoundSelect* sel, uint32_t target_depth,
                                 const planner_detail::SlotMap& outer_slots) {
  if (sel == nullptr) {
    return Status::Ok();
  }

  Status err = Status::Ok();
  VisitBoundSelectAtDepthMut(
      *sel, target_depth,
      [&outer_slots, &err](std::unique_ptr<BoundExpr>& e, uint32_t cur_depth) {
        if (!err.ok() || e == nullptr) {
          return;
        }
        VisitBoundExprMut(*e, [cur_depth, &outer_slots,
                               &err](BoundExpr& node) -> bool {
          if (!err.ok()) {
            return false;
          }

          if (node.kind == BoundExprKind::OUTER_COLUMN_REF) {
            auto& oref = static_cast<BoundOuterColRefExpr&>(node);
            if (oref.outer_depth == cur_depth) {
              if (!oref.binding.IsValid()) {
                err = Status::Error(
                    SqlState::INTERNAL_ERROR,
                    "Planner::CreatePhysicalPlan: BoundOuterColRefExpr missing "
                    "ColumnBinding for '" +
                        oref.col_name + "'");
                return false;
              }
              const auto it = outer_slots.find(oref.binding);
              if (it == outer_slots.end()) {
                err = Status::Error(
                    SqlState::INTERNAL_ERROR,
                    "Planner::CreatePhysicalPlan: unresolved outer "
                    "ColumnBinding (" +
                        std::to_string(oref.binding.table_index) + ", " +
                        std::to_string(oref.binding.column_index) + ") for '" +
                        oref.col_name + "'");
                return false;
              }
              oref.outer_col_idx = it->second;
            }
          } else if (node.kind == BoundExprKind::SUBQUERY) {
            auto& sub = static_cast<BoundSubqueryExpr&>(node);
            if (sub.subquery != nullptr) {
              Status nested = ResolveSubqueryOuterSlots(
                  sub.subquery.get(), cur_depth + 1, outer_slots);
              if (!nested.ok()) {
                err = std::move(nested);
                return false;
              }
            }
          }
          return true;
        });
      });
  return err;
}

}  // namespace

namespace planner_detail {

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

Status ResolvePhysicalExpr(BoundExpr* expr, const SlotMap& input_slots,
                           const LowerContext& lctx) {
  if (expr == nullptr) {
    return Status::Ok();
  }

  Status err = Status::Ok();
  VisitBoundExprMut(*expr, [&input_slots, &lctx, &err](BoundExpr& node) -> bool {
    if (!err.ok()) {
      return false;
    }

    if (node.kind == BoundExprKind::COLUMN_REF) {
      auto& ref = static_cast<BoundColumnRefExpr&>(node);
      if (!ref.binding.IsValid()) {
        err = Status::Error(
            SqlState::INTERNAL_ERROR,
            "Planner::CreatePhysicalPlan: BoundColumnRefExpr missing "
            "ColumnBinding for '" +
                ref.col_name + "'");
        return false;
      }

      const auto it = input_slots.find(ref.binding);
      if (it == input_slots.end()) {
        err = Status::Error(
            SqlState::INTERNAL_ERROR,
            "Planner::CreatePhysicalPlan: unresolved ColumnBinding (" +
                std::to_string(ref.binding.table_index) + ", " +
                std::to_string(ref.binding.column_index) + ") for '" +
                ref.col_name + "'");
        return false;
      }
      ref.col_idx = it->second;
    } else if (node.kind == BoundExprKind::OUTER_COLUMN_REF) {
      auto& oref = static_cast<BoundOuterColRefExpr&>(node);
      if (oref.outer_depth >= 1 &&
          oref.outer_depth <= lctx.outer_slot_stack.size()) {
        const SlotMap* frame =
            lctx.outer_slot_stack[lctx.outer_slot_stack.size() -
                                  oref.outer_depth];
        if (frame == nullptr || !oref.binding.IsValid()) {
          err = Status::Error(
              SqlState::INTERNAL_ERROR,
              "Planner::CreatePhysicalPlan: invalid outer frame/binding for '" +
                  oref.col_name + "'");
          return false;
        }
        const auto it = frame->find(oref.binding);
        if (it == frame->end()) {
          err = Status::Error(
              SqlState::INTERNAL_ERROR,
              "Planner::CreatePhysicalPlan: unresolved outer ColumnBinding (" +
                  std::to_string(oref.binding.table_index) + ", " +
                  std::to_string(oref.binding.column_index) + ") for '" +
                  oref.col_name + "'");
          return false;
        }
        oref.outer_col_idx = it->second;
      }
    } else if (node.kind == BoundExprKind::SUBQUERY) {
      auto& sub = static_cast<BoundSubqueryExpr&>(node);
      if (sub.subquery == nullptr) {
        err = Status::Error(
            SqlState::INTERNAL_ERROR,
            "Planner::CreatePhysicalPlan: BoundSubqueryExpr missing subquery");
        return false;
      }

      // 1. Resolve all outer references targeting this scope (`depth == 1` in
      //    `sub.subquery`) AND any enclosing `DependentJoin` frames on
      //    `lctx.outer_slot_stack` (`depth == k + 2`) strictly BEFORE compiling
      //    `sub.subquery`.
      if (sub.is_correlated) {
        Status sub_st = ResolveSubqueryOuterSlots(
            sub.subquery.get(), /*target_depth=*/1, input_slots);
        if (!sub_st.ok()) {
          err = std::move(sub_st);
          return false;
        }
        for (size_t k = 0; k < lctx.outer_slot_stack.size(); ++k) {
          const SlotMap* frame =
              lctx.outer_slot_stack[lctx.outer_slot_stack.size() - 1 - k];
          if (frame != nullptr) {
            Status outer_st = ResolveSubqueryOuterSlots(
                sub.subquery.get(), static_cast<uint32_t>(k + 2), *frame);
            if (!outer_st.ok()) {
              err = std::move(outer_st);
              return false;
            }
          }
        }
      }

      // Assign a fresh `subquery_id` for every newly compiled physical subplan
      // (both correlated `SubPlan` and uncorrelated `InitPlan`) so each distinct
      // `compiled_plan` tree owns a unique cache key and `EXPLAIN ANALYZE`
      // never reports false `(never executed)` on cloned `InitPlan`s.
      sub.ReassignSubqueryId();

      // 2. Eagerly compile the subquery into an immutable `PhysicalPlanNode`
      //    (recursively lowering any deeper nested subqueries inside it).
      const PhysicalOptimizer::SubqueryCompileFn compile_fn =
          (lctx.compile_subquery != nullptr) ? lctx.compile_subquery
                                             : &CompileSubqueryPhysicalPlan;
      auto compiled_res = compile_fn(*sub.subquery, lctx.opt_ctx);
      if (!compiled_res.ok()) {
        err = compiled_res.status();
        return false;
      }
      sub.compiled_plan = std::move(compiled_res).value();
    }
    return true;
  });
  return err;
}

Status ResolvePhysicalExprList(
    std::vector<std::unique_ptr<BoundExpr>>& exprs,
    const SlotMap& input_slots, const LowerContext& lctx) {
  for (auto& e : exprs) {
    if (Status st = ResolvePhysicalExpr(e.get(), input_slots, lctx); !st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

Status ResolveIndexScanSpecRanges(IndexScanSpec* spec,
                                  const LowerContext& lctx) {
  const SlotMap empty_slots;
  for (IndexScanRange& rng : spec->ranges) {
    if (Status st = ResolvePhysicalExprList(rng.eq_prefix_exprs, empty_slots,
                                            lctx);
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
  return Status::Ok();
}

void AnnotateNodeCost(PhysicalPlanNode* node, const LowerContext& lctx) {
  const CostEstimate est = CostModel::EstimatePhysicalNode(*node, lctx.opt_ctx);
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
          jt = static_cast<const PhysicalHashJoinNode*>(node)->join_type;
          semi_uses_right = true;
        } else if (node->kind == PhysicalPlanKind::MERGE_JOIN) {
          jt = static_cast<const PhysicalMergeJoinNode*>(node)->join_type;
        } else if (node->kind == PhysicalPlanKind::RANGE_JOIN) {
          jt = static_cast<const PhysicalRangeJoinNode*>(node)->join_type;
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
          node->estimated_row_width_bytes = std::max(
              CostModel::kTupleHeaderOverheadBytes,
              w0 + w1 - CostModel::kTupleHeaderOverheadBytes);
        }
        return;
      }
      break;
    }

    default:
      break;
  }

  const auto srcs = CostModel::ResolvePhysicalColumnSources(*node, lctx.opt_ctx);
  node->estimated_row_width_bytes =
      CostModel::EstimateSchemaRowWidthBytes(node->schema, srcs);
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
  return PhysicalOptimizer::Optimize(logical, ctx,
                                     &CompileSubqueryPhysicalPlan);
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
    const std::vector<OperatorTelemetry>* actual_stats,
    double total_elapsed_ms, bool show_buffers) {
  return FormatExplainTree(plan, actual_stats, total_elapsed_ms, show_buffers);
}

}  // namespace rocksql
