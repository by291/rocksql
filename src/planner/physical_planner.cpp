// =============================================================================
// planner/physical_planner.cpp — LogicalPlanNode Lowering & Cost Annotation
// =============================================================================
//
// Implements `Planner::OptimizeLogicalPlan` (forwarding to `Optimizer`) and
// `Planner::CreatePhysicalPlan`, lowering an optimized `LogicalPlanNode` tree
// 1:1 into `PhysicalPlanNode` operators while:
//   - Splitting join predicates into hash equi-keys vs residual conditions and
//     selecting the smaller input as Build side (`PhysicalHashJoinNode`) or
//     falling back to `PhysicalNestedLoopJoinNode` for non-equi / CROSS joins;
//   - Eliminating `LogicalSubquery` barriers transparently while preserving
//     derived-table / CTE column aliases;
//   - Annotating every lowered physical node with `CostModel::EstimatePhysicalNode`.
// =============================================================================

#include "planner/planner.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "optimizer/cost_model.hpp"
#include "optimizer/optimizer.hpp"
#include "planner/planner_internal.hpp"

namespace rocksql {
namespace {

using planner_detail::CloneAggList;
using planner_detail::CloneOrderByItems;
using planner_detail::CloneUpdateAssignments;

Result<std::unique_ptr<PhysicalPlanNode>> LowerLogicalNode(
    const LogicalPlanNode& logical, const Catalog* catalog);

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
      return jt;
  }
  return jt;
}

// Returns true iff `expr` references at least one column and all referenced
// columns lie strictly on the requested side of `left_cols`.
bool ExprUsesOnlySide(const BoundExpr* expr, size_t left_cols, bool want_left) {
  std::set<uint32_t> refs;
  CollectReferencedColumns(expr, &refs);
  if (refs.empty()) {
    return false;
  }
  for (uint32_t c : refs) {
    if (want_left && c >= left_cols) {
      return false;
    }
    if (!want_left && c < left_cols) {
      return false;
    }
  }
  return true;
}

// Validates that a unary logical operator has exactly 1 non-null child and
// recursively lowers that child into a physical node.
Result<std::unique_ptr<PhysicalPlanNode>> LowerSingleChild(
    const LogicalPlanNode& logical, std::string_view node_label,
    const Catalog* catalog) {
  if (logical.children.size() != 1 || logical.children[0] == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Planner: " + std::string(node_label) + " expected 1 child");
  }
  return LowerLogicalNode(*logical.children[0], catalog);
}

// Lowers a `LogicalJoin` into either `PhysicalHashJoinNode` (when at least one
// typed single-side equality conjunct can be extracted) or
// `PhysicalNestedLoopJoinNode` (for `CROSS` and pure non-equi joins).
Result<std::unique_ptr<PhysicalPlanNode>> LowerJoinNode(
    const LogicalJoin& join, const Catalog* catalog) {
  if (join.children.size() < 2 || join.children[0] == nullptr ||
      join.children[1] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Planner: LogicalJoin expected 2 children");
  }

  auto left_res = LowerLogicalNode(*join.children[0], catalog);
  if (!left_res.ok()) {
    return left_res.status();
  }
  auto right_res = LowerLogicalNode(*join.children[1], catalog);
  if (!right_res.ok()) {
    return right_res.status();
  }

  auto left_phys = std::move(left_res.value());
  auto right_phys = std::move(right_res.value());
  const size_t left_cols = left_phys->schema.size();

  // Partition `ON` conjuncts into equi-join `(left_key, right_key)` pairs vs
  // residual non-equi filter predicates.
  std::vector<std::unique_ptr<BoundExpr>> left_keys;
  std::vector<std::unique_ptr<BoundExpr>> right_keys;
  std::vector<std::unique_ptr<BoundExpr>> residual;

  if (join.join_type != JoinType::CROSS && join.condition != nullptr) {
    std::vector<const BoundExpr*> conjuncts;
    CollectAndConjunctViews(join.condition.get(), &conjuncts);

    for (const BoundExpr* c : conjuncts) {
      if (c == nullptr) {
        continue;
      }
      if (c->kind == BoundExprKind::BINARY) {
        const auto& bin = static_cast<const BoundBinaryExpr&>(*c);
        if (bin.op == BinaryOp::EQ && bin.left != nullptr &&
            bin.right != nullptr &&
            bin.left->return_type == bin.right->return_type) {
          if (ExprUsesOnlySide(bin.left.get(), left_cols, true) &&
              ExprUsesOnlySide(bin.right.get(), left_cols, false)) {
            auto lk = bin.left->Clone();
            auto rk = bin.right->Clone();
            ShiftColumnIndices(rk.get(), -static_cast<int32_t>(left_cols));
            left_keys.push_back(std::move(lk));
            right_keys.push_back(std::move(rk));
            continue;
          }
          if (ExprUsesOnlySide(bin.left.get(), left_cols, false) &&
              ExprUsesOnlySide(bin.right.get(), left_cols, true)) {
            auto lk = bin.right->Clone();
            auto rk = bin.left->Clone();
            ShiftColumnIndices(rk.get(), -static_cast<int32_t>(left_cols));
            left_keys.push_back(std::move(lk));
            right_keys.push_back(std::move(rk));
            continue;
          }
        }
      }
      residual.push_back(c->Clone());
    }
  }

  if (left_keys.empty()) {
    return std::make_unique<PhysicalNestedLoopJoinNode>(
        join.join_type, join.condition ? join.condition->Clone() : nullptr,
        std::move(left_phys), std::move(right_phys));
  }

  const bool is_semi_anti =
      (join.join_type == JoinType::SEMI || join.join_type == JoinType::ANTI);

  // For `SEMI` / `ANTI`, `children[0]` is ALWAYS Build (subquery / logical
  // right), `children[1]` is ALWAYS Probe (outer / logical left),
  // `output_build_first = false`, and `schema` is `probe->schema` ONLY.
  // For `INNER` / `OUTER`, choose the smaller estimated input as Build.
  const bool build_is_left =
      is_semi_anti ? false
                   : (left_phys->estimated_rows <= right_phys->estimated_rows);

  JoinType phys_jt = join.join_type;
  bool output_build_first = true;
  std::unique_ptr<PhysicalPlanNode> build_child;
  std::unique_ptr<PhysicalPlanNode> probe_child;
  std::vector<std::unique_ptr<BoundExpr>> build_keys;
  std::vector<std::unique_ptr<BoundExpr>> probe_keys;

  if (build_is_left) {
    build_child = std::move(left_phys);
    probe_child = std::move(right_phys);
    build_keys = std::move(left_keys);
    probe_keys = std::move(right_keys);
    output_build_first = true;
  } else {
    build_child = std::move(right_phys);
    probe_child = std::move(left_phys);
    build_keys = std::move(right_keys);
    probe_keys = std::move(left_keys);
    phys_jt = is_semi_anti ? join.join_type : FlipOuterJoinType(join.join_type);
    output_build_first = false;
  }

  return std::make_unique<PhysicalHashJoinNode>(
      phys_jt, std::move(build_keys), std::move(probe_keys),
      CombineAndConjuncts(std::move(residual)), output_build_first, join.schema,
      std::move(build_child), std::move(probe_child));
}

// -----------------------------------------------------------------------------
// Recursive Logical -> Physical Lowering Dispatch
// -----------------------------------------------------------------------------

Result<std::unique_ptr<PhysicalPlanNode>> LowerLogicalNode(
    const LogicalPlanNode& logical, const Catalog* catalog) {
  std::unique_ptr<PhysicalPlanNode> phys;

  switch (logical.kind) {
    case LogicalPlanKind::GET: {
      const auto& get = static_cast<const LogicalGet&>(logical);
      phys = std::make_unique<PhysicalSeqScanNode>(
          get.table, get.projected_col_indices, get.schema);
      break;
    }

    case LogicalPlanKind::VIRTUAL_SCAN: {
      const auto& vs = static_cast<const LogicalVirtualScan&>(logical);
      phys = std::make_unique<PhysicalVirtualScanNode>(
          vs.virtual_table, vs.table_name, vs.projected_col_indices, vs.schema);
      break;
    }

    case LogicalPlanKind::INDEX_SCAN: {
      const auto& scan = static_cast<const LogicalIndexScan&>(logical);
      phys = std::make_unique<PhysicalIndexScanNode>(
          scan.table, scan.spec, scan.projected_col_indices, scan.schema);
      break;
    }

    case LogicalPlanKind::VALUES: {
      const auto& vals = static_cast<const LogicalValues&>(logical);
      std::vector<std::vector<std::unique_ptr<BoundExpr>>> cloned_rows;
      cloned_rows.reserve(vals.rows.size());
      for (const auto& row : vals.rows) {
        cloned_rows.push_back(CloneExprList(row));
      }
      phys = std::make_unique<PhysicalValuesNode>(vals.schema,
                                                  std::move(cloned_rows));
      break;
    }

    case LogicalPlanKind::TABLE_FUNC: {
      const auto& tf = static_cast<const LogicalTableFunc&>(logical);
      phys = std::make_unique<PhysicalTableFuncNode>(
          tf.func_name, CloneExprList(tf.args), tf.schema);
      break;
    }

    case LogicalPlanKind::UNION: {
      const auto& u = static_cast<const LogicalUnion&>(logical);
      if (u.children.size() < 2 || u.children[0] == nullptr ||
          u.children[1] == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Planner: LogicalUnion expected 2 children");
      }
      auto left_res = LowerLogicalNode(*u.children[0], catalog);
      if (!left_res.ok()) {
        return left_res.status();
      }
      auto right_res = LowerLogicalNode(*u.children[1], catalog);
      if (!right_res.ok()) {
        return right_res.status();
      }
      phys = std::make_unique<PhysicalUnionNode>(
          u.schema, std::move(left_res.value()), std::move(right_res.value()));
      break;
    }

    case LogicalPlanKind::FILTER: {
      const auto& filter = static_cast<const LogicalFilter&>(logical);
      auto child = LowerSingleChild(filter, "LogicalFilter", catalog);
      if (!child.ok()) {
        return child.status();
      }
      phys = std::make_unique<PhysicalFilterNode>(
          filter.predicate ? filter.predicate->Clone() : nullptr, filter.schema,
          std::move(child.value()));
      break;
    }

    case LogicalPlanKind::PROJECTION: {
      const auto& proj = static_cast<const LogicalProjection&>(logical);
      auto child = LowerSingleChild(proj, "LogicalProjection", catalog);
      if (!child.ok()) {
        return child.status();
      }
      phys = std::make_unique<PhysicalProjectionNode>(
          CloneExprList(proj.expressions), proj.schema,
          std::move(child.value()));
      break;
    }

    case LogicalPlanKind::SUBQUERY: {
      const auto& sub = static_cast<const LogicalSubquery&>(logical);
      auto child = LowerSingleChild(sub, "LogicalSubquery", catalog);
      if (!child.ok()) {
        return child.status();
      }

      // Lower transparently to the child's physical plan while updating top
      // schema column names to match derived-table / CTE aliases.
      phys = std::move(child.value());
      for (size_t i = 0; i < phys->schema.size() && i < sub.schema.size();
           ++i) {
        phys->schema[i].name = sub.schema[i].name;
      }
      return phys;
    }

    case LogicalPlanKind::JOIN: {
      auto join_res =
          LowerJoinNode(static_cast<const LogicalJoin&>(logical), catalog);
      if (!join_res.ok()) {
        return join_res.status();
      }
      phys = std::move(join_res.value());
      break;
    }

    case LogicalPlanKind::AGGREGATE: {
      const auto& agg = static_cast<const LogicalAggregate&>(logical);
      auto child = LowerSingleChild(agg, "LogicalAggregate", catalog);
      if (!child.ok()) {
        return child.status();
      }
      phys = std::make_unique<PhysicalHashAggNode>(
          CloneExprList(agg.group_by), CloneAggList(agg.aggregates), agg.schema,
          std::move(child.value()));
      break;
    }

    case LogicalPlanKind::SORT: {
      const auto& sort = static_cast<const LogicalSort&>(logical);
      auto child = LowerSingleChild(sort, "LogicalSort", catalog);
      if (!child.ok()) {
        return child.status();
      }
      phys = std::make_unique<PhysicalSortNode>(
          CloneOrderByItems(sort.order_by), std::move(child.value()));
      break;
    }

    case LogicalPlanKind::LIMIT: {
      const auto& lim = static_cast<const LogicalLimit&>(logical);
      auto child = LowerSingleChild(lim, "LogicalLimit", catalog);
      if (!child.ok()) {
        return child.status();
      }
      phys = std::make_unique<PhysicalLimitNode>(lim.limit, lim.offset,
                                                 std::move(child.value()));
      break;
    }

    case LogicalPlanKind::DISTINCT: {
      const auto& dist = static_cast<const LogicalDistinct&>(logical);
      auto child = LowerSingleChild(dist, "LogicalDistinct", catalog);
      if (!child.ok()) {
        return child.status();
      }
      phys = std::make_unique<PhysicalDistinctNode>(std::move(child.value()));
      break;
    }

    case LogicalPlanKind::LOCK_ROWS: {
      const auto& lr = static_cast<const LogicalLockRows&>(logical);
      auto child = LowerSingleChild(lr, "LogicalLockRows", catalog);
      if (!child.ok()) {
        return child.status();
      }
      phys = std::make_unique<PhysicalLockRowsNode>(
          lr.targets, lr.single_base_table_epq, lr.epq_base_col_map,
          lr.epq_filter_predicate ? lr.epq_filter_predicate->Clone() : nullptr,
          lr.single_row_streaming, std::move(child.value()));
      break;
    }

    case LogicalPlanKind::INSERT: {
      const auto& ins = static_cast<const LogicalInsert&>(logical);
      auto child = LowerSingleChild(ins, "LogicalInsert", catalog);
      if (!child.ok()) {
        return child.status();
      }
      phys = std::make_unique<PhysicalInsertNode>(ins.table, ins.column_indices,
                                                  std::move(child.value()));
      break;
    }

    case LogicalPlanKind::UPDATE: {
      const auto& upd = static_cast<const LogicalUpdate&>(logical);
      auto child = LowerSingleChild(upd, "LogicalUpdate", catalog);
      if (!child.ok()) {
        return child.status();
      }
      phys = std::make_unique<PhysicalUpdateNode>(
          upd.table, CloneUpdateAssignments(upd.assignments),
          std::move(child.value()),
          upd.where_predicate ? upd.where_predicate->Clone() : nullptr);
      break;
    }

    case LogicalPlanKind::DELETE: {
      const auto& del = static_cast<const LogicalDelete&>(logical);
      auto child = LowerSingleChild(del, "LogicalDelete", catalog);
      if (!child.ok()) {
        return child.status();
      }
      phys = std::make_unique<PhysicalDeleteNode>(
          del.table, std::move(child.value()),
          del.where_predicate ? del.where_predicate->Clone() : nullptr);
      break;
    }
  }

  if (phys == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Planner::CreatePhysicalPlan: unknown LogicalPlanKind");
  }

  const CostEstimate est = CostModel::EstimatePhysicalNode(*phys, catalog);
  phys->estimated_rows = est.rows;
  phys->estimated_cost = est.cost;
  return phys;
}

}  // namespace

// -----------------------------------------------------------------------------
// Public Optimizer & Physical Lowering Entry Points
// -----------------------------------------------------------------------------

std::unique_ptr<LogicalPlanNode> Planner::OptimizeLogicalPlan(
    std::unique_ptr<LogicalPlanNode> plan, const Catalog* catalog,
    uint64_t snapshot_read_ts) {
  return Optimizer::Optimize(std::move(plan), catalog, snapshot_read_ts);
}

Result<std::unique_ptr<PhysicalPlanNode>> Planner::CreatePhysicalPlan(
    const LogicalPlanNode& logical, const Catalog* catalog) {
  return LowerLogicalNode(logical, catalog);
}

}  // namespace rocksql
