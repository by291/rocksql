// =============================================================================
// planner/physical_planner.cpp — LogicalPlanNode Lowering & Slot Resolution
// =============================================================================
//
// Implements `Planner::OptimizeLogicalPlan` (forwarding to `Optimizer`) and
// `Planner::CreatePhysicalPlan`, lowering an optimized `LogicalPlanNode` tree
// 1:1 into `PhysicalPlanNode` operators while performing the single, strict
// logical-to-physical boundary translation (`ResolvePhysicalSlots`):
//
//   - Converts every local `BoundColumnRefExpr::binding` -> physical 0-based
//     `col_idx` against the operator's direct input `LogicalPlanNode::bindings`,
//     failing fast with `SqlState::INTERNAL_ERROR` on any unresolved binding.
//   - Recursively resolves correlated `BoundOuterColRefExpr::binding` ->
//     `outer_col_idx` inside `BoundSubqueryExpr::subquery` strictly at
//     `outer_depth == target_depth`, leaving deeper outer-scope references
//     (`outer_depth > target_depth`, already lowered by ancestor scopes)
//     completely untouched.
//   - Partitions `LogicalJoin` predicates into hash equi-keys (`left_keys`
//     resolved in `left_slots`, `right_keys` resolved in `right_slots`) and
//     residual predicates (resolved in `left || right`), flipping Build/Probe
//     to put the smaller estimated input on Build (`PhysicalHashJoinNode`) or
//     falling back to `PhysicalNestedLoopJoinNode`.
//   - Lowers `LogicalLockRows` target `pk_col_bindings` -> `pk_col_positions`,
//     derives `epq_base_col_map` from surviving `epq_base_table_index` child
//     bindings, and resolves `epq_filter_predicate` against the full base-table
//     column layout.
//   - Eliminates `LogicalSubquery` barriers transparently while preserving
//     derived-table / CTE column aliases and annotates every lowered physical
//     node with `CostModel::EstimatePhysicalNode`.
// =============================================================================

#include "planner/planner.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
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
using SlotMap = std::unordered_map<ColumnBinding, uint32_t>;

// Immutable lowering environment threaded recursively through
// `LowerLogicalNode` and `ResolvePhysicalExpr` so nested `BoundSubqueryExpr`
// pre-planning observes the exact same catalog and MVCC `snapshot_read_ts` as
// the enclosing query.
struct LowerContext {
  const Catalog* catalog = nullptr;
  uint64_t snapshot_read_ts = std::numeric_limits<uint64_t>::max();
};

Result<std::unique_ptr<PhysicalPlanNode>> LowerLogicalNode(
    const LogicalPlanNode& logical, const LowerContext& lctx);

// Eagerly lowers an expression subquery's `BoundSelect` through the full
// `LogicalPlan -> OptimizeLogicalPlan -> PhysicalPlan` pipeline so
// `SubqueryExecutor` never invokes `Planner` at runtime and `EXPLAIN [ANALYZE]`
// can display and instrument the nested physical plan directly.
Result<std::shared_ptr<const PhysicalPlanNode>> CompileSubqueryPhysicalPlan(
    const BoundSelect& subquery, const LowerContext& lctx) {
  auto logical_res = Planner::CreateLogicalPlan(subquery);
  if (!logical_res.ok()) {
    return logical_res.status();
  }

  std::unique_ptr<LogicalPlanNode> opt_logical = Planner::OptimizeLogicalPlan(
      std::move(logical_res).value(), lctx.catalog, lctx.snapshot_read_ts);

  auto phys_res = Planner::CreatePhysicalPlan(*opt_logical, lctx.catalog,
                                              lctx.snapshot_read_ts);
  if (!phys_res.ok()) {
    return phys_res.status();
  }

  return std::shared_ptr<const PhysicalPlanNode>(std::move(phys_res).value());
}

// -----------------------------------------------------------------------------
// Physical Slot Resolution (`ColumnBinding` -> Physical `DataChunk` Slot)
// -----------------------------------------------------------------------------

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

// Walks `sel` recursively and resolves `BoundOuterColRefExpr::outer_col_idx`
// strictly for references whose `outer_depth == target_depth`. Deeper outer
// refs (`outer_depth > target_depth`) belong to an enclosing ancestor scope
// whose `CreatePhysicalPlan` already resolved them, and shallower refs belong
// to nested subqueries resolved when those subqueries lower.
Status ResolveSubqueryOuterSlots(BoundSelect* sel, uint32_t target_depth,
                                 const SlotMap& outer_slots) {
  if (sel == nullptr) {
    return Status::Ok();
  }

  Status err = Status::Ok();
  VisitBoundSelectExprsMut(
      *sel, [target_depth, &outer_slots, &err](std::unique_ptr<BoundExpr>& e) {
        if (!err.ok() || e == nullptr) {
          return;
        }
        VisitBoundExprMut(*e, [target_depth, &outer_slots,
                               &err](BoundExpr& node) -> bool {
          if (!err.ok()) {
            return false;
          }

          if (node.kind == BoundExprKind::OUTER_COLUMN_REF) {
            auto& oref = static_cast<BoundOuterColRefExpr&>(node);
            if (oref.outer_depth == target_depth) {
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
                  sub.subquery.get(), target_depth + 1, outer_slots);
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

// Lowers every local `BoundColumnRefExpr::binding` -> `col_idx`, resolves
// correlated `BoundSubqueryExpr`'s `outer_depth == target_depth` outer column
// bindings -> `outer_col_idx` against `input_slots`, and eagerly compiles each
// `BoundSubqueryExpr::subquery` into its immutable `compiled_plan`.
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
    } else if (node.kind == BoundExprKind::SUBQUERY) {
      auto& sub = static_cast<BoundSubqueryExpr&>(node);
      if (sub.subquery == nullptr) {
        err = Status::Error(
            SqlState::INTERNAL_ERROR,
            "Planner::CreatePhysicalPlan: BoundSubqueryExpr missing subquery");
        return false;
      }

      // 1. Resolve all outer references targeting this scope (`depth == 1` in
      //    `sub.subquery`, `depth == 2` in nested subqueries, etc.) strictly
      //    BEFORE compiling `sub.subquery`, so inner plans inherit finalized
      //    `outer_col_idx` values across arbitrary nesting depths.
      if (sub.is_correlated) {
        Status sub_st = ResolveSubqueryOuterSlots(
            sub.subquery.get(), /*target_depth=*/1, input_slots);
        if (!sub_st.ok()) {
          err = std::move(sub_st);
          return false;
        }
      }

      // Assign a fresh `subquery_id` for every newly compiled physical subplan
      // (both correlated `SubPlan` and uncorrelated `InitPlan`) so each distinct
      // `compiled_plan` tree owns a unique cache key and `EXPLAIN ANALYZE`
      // never reports false `(never executed)` on cloned `InitPlan`s.
      sub.ReassignSubqueryId();

      // 2. Eagerly compile the subquery into an immutable `PhysicalPlanNode`
      //    (recursively lowering any deeper nested subqueries inside it).
      auto compiled_res = CompileSubqueryPhysicalPlan(*sub.subquery, lctx);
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

// Validates that a unary logical operator has exactly 1 non-null child and
// recursively lowers that child into a physical node.
Result<std::unique_ptr<PhysicalPlanNode>> LowerSingleChild(
    const LogicalPlanNode& logical, std::string_view node_label,
    const LowerContext& lctx) {
  if (logical.children.size() != 1 || logical.children[0] == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Planner: " + std::string(node_label) + " expected 1 child");
  }
  return LowerLogicalNode(*logical.children[0], lctx);
}

// Lowers a `LogicalJoin` into either `PhysicalHashJoinNode` (when at least one
// typed single-side equality conjunct can be extracted) or
// `PhysicalNestedLoopJoinNode` (for `CROSS` and pure non-equi joins).
Result<std::unique_ptr<PhysicalPlanNode>> LowerJoinNode(
    const LogicalJoin& join, const LowerContext& lctx) {
  if (join.children.size() < 2 || join.children[0] == nullptr ||
      join.children[1] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Planner: LogicalJoin expected 2 children");
  }

  auto left_res = LowerLogicalNode(*join.children[0], lctx);
  if (!left_res.ok()) {
    return left_res.status();
  }
  auto right_res = LowerLogicalNode(*join.children[1], lctx);
  if (!right_res.ok()) {
    return right_res.status();
  }

  auto left_phys = std::move(left_res.value());
  auto right_phys = std::move(right_res.value());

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

  // Partition `ON` conjuncts into equi-join `(left_key, right_key)` pairs vs
  // residual non-equi filter predicates using stable `ColumnBinding` sets.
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
          if (ExprUsesOnlyBindings(bin.left.get(), left_slots) &&
              ExprUsesOnlyBindings(bin.right.get(), right_slots)) {
            left_keys.push_back(bin.left->Clone());
            right_keys.push_back(bin.right->Clone());
            continue;
          }
          if (ExprUsesOnlyBindings(bin.left.get(), right_slots) &&
              ExprUsesOnlyBindings(bin.right.get(), left_slots)) {
            left_keys.push_back(bin.right->Clone());
            right_keys.push_back(bin.left->Clone());
            continue;
          }
        }
      }
      residual.push_back(c->Clone());
    }
  }

  if (left_keys.empty()) {
    auto nlj_cond = join.condition ? join.condition->Clone() : nullptr;
    if (Status st = ResolvePhysicalExpr(nlj_cond.get(), combined_slots, lctx);
        !st.ok()) {
      return st;
    }
    return std::make_unique<PhysicalNestedLoopJoinNode>(
        join.join_type, std::move(nlj_cond), std::move(left_phys),
        std::move(right_phys));
  }

  // Resolve each side's hash keys against its own child's `SlotMap`, and
  // resolve residual predicates against `logical_left || logical_right`.
  if (Status st = ResolvePhysicalExprList(left_keys, left_slots, lctx);
      !st.ok()) {
    return st;
  }
  if (Status st = ResolvePhysicalExprList(right_keys, right_slots, lctx);
      !st.ok()) {
    return st;
  }
  if (Status st = ResolvePhysicalExprList(residual, combined_slots, lctx);
      !st.ok()) {
    return st;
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
    const LogicalPlanNode& logical, const LowerContext& lctx) {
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

      // Deep-clone `IndexScanSpec` and validate every bound expression across
      // all ranges against an empty `SlotMap{}` so parameters, outer column
      // refs, and uncorrelated subqueries survive (and get eagerly pre-planned)
      // while any illegal local `BoundColumnRefExpr` fails fast during lowering.
      IndexScanSpec phys_spec = scan.spec.Clone();
      const SlotMap empty_slots;
      for (IndexScanRange& rng : phys_spec.ranges) {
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

      phys = std::make_unique<PhysicalIndexScanNode>(
          scan.table, std::move(phys_spec), scan.projected_col_indices,
          scan.schema);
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
      auto left_res = LowerLogicalNode(*u.children[0], lctx);
      if (!left_res.ok()) {
        return left_res.status();
      }
      auto right_res = LowerLogicalNode(*u.children[1], lctx);
      if (!right_res.ok()) {
        return right_res.status();
      }
      phys = std::make_unique<PhysicalUnionNode>(
          u.schema, std::move(left_res.value()), std::move(right_res.value()));
      break;
    }

    case LogicalPlanKind::FILTER: {
      const auto& filter = static_cast<const LogicalFilter&>(logical);
      auto child = LowerSingleChild(filter, "LogicalFilter", lctx);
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

      phys = std::make_unique<PhysicalFilterNode>(
          std::move(pred), filter.schema, std::move(child.value()));
      break;
    }

    case LogicalPlanKind::PROJECTION: {
      const auto& proj = static_cast<const LogicalProjection&>(logical);
      auto child = LowerSingleChild(proj, "LogicalProjection", lctx);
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

      phys = std::make_unique<PhysicalProjectionNode>(
          std::move(exprs), proj.schema, std::move(child.value()));
      break;
    }

    case LogicalPlanKind::SUBQUERY: {
      const auto& sub = static_cast<const LogicalSubquery&>(logical);
      auto child = LowerSingleChild(sub, "LogicalSubquery", lctx);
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
          LowerJoinNode(static_cast<const LogicalJoin&>(logical), lctx);
      if (!join_res.ok()) {
        return join_res.status();
      }
      phys = std::move(join_res.value());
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

      auto outer_res = LowerLogicalNode(*inlj.children[0], lctx);
      if (!outer_res.ok()) {
        return outer_res.status();
      }
      auto outer_phys = std::move(outer_res).value();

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
        const double per_probe_rows = CostModel::EstimateInljPerProbeRows(
            *inner_phys->table, inner_phys->spec, lctx.catalog);
        const bool no_extra =
            !inner_phys->spec.index.has_value() || inner_phys->spec.is_covering;
        inner_phys->estimated_rows = per_probe_rows;
        inner_phys->estimated_cost = CostModel::EstimateIndexScanCost(
            per_probe_rows, no_extra, inner_phys->spec.ranges.size());
        inner_phys->estimated_startup_cost =
            2.0 * static_cast<double>(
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
      auto child = LowerSingleChild(agg, "LogicalAggregate", lctx);
      if (!child.ok()) {
        return child.status();
      }

      auto slots_res =
          BuildSlotMap(agg.children[0]->bindings, "LogicalAggregate");
      if (!slots_res.ok()) {
        return slots_res.status();
      }

      auto group_by = CloneExprList(agg.group_by);
      if (Status st =
              ResolvePhysicalExprList(group_by, slots_res.value(), lctx);
          !st.ok()) {
        return st;
      }

      auto aggs = CloneAggList(agg.aggregates);
      for (auto& a : aggs) {
        if (Status st = ResolvePhysicalExpr(a.get(), slots_res.value(), lctx);
            !st.ok()) {
          return st;
        }
      }

      phys = std::make_unique<PhysicalHashAggNode>(
          std::move(group_by), std::move(aggs), agg.schema,
          std::move(child.value()));
      break;
    }

    case LogicalPlanKind::SORT: {
      const auto& sort = static_cast<const LogicalSort&>(logical);
      auto child = LowerSingleChild(sort, "LogicalSort", lctx);
      if (!child.ok()) {
        return child.status();
      }

      auto slots_res = BuildSlotMap(sort.children[0]->bindings, "LogicalSort");
      if (!slots_res.ok()) {
        return slots_res.status();
      }

      auto order_by = CloneOrderByItems(sort.order_by);
      for (auto& ob : order_by) {
        if (Status st =
                ResolvePhysicalExpr(ob.expr.get(), slots_res.value(), lctx);
            !st.ok()) {
          return st;
        }
      }

      phys = std::make_unique<PhysicalSortNode>(std::move(order_by),
                                                std::move(child.value()));
      break;
    }

    case LogicalPlanKind::LIMIT: {
      const auto& lim = static_cast<const LogicalLimit&>(logical);
      auto child = LowerSingleChild(lim, "LogicalLimit", lctx);
      if (!child.ok()) {
        return child.status();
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

      phys = std::make_unique<PhysicalLimitNode>(
          std::move(limit_expr), std::move(offset_expr),
          std::move(child.value()));
      break;
    }

    case LogicalPlanKind::DISTINCT: {
      const auto& dist = static_cast<const LogicalDistinct&>(logical);
      auto child = LowerSingleChild(dist, "LogicalDistinct", lctx);
      if (!child.ok()) {
        return child.status();
      }
      phys = std::make_unique<PhysicalDistinctNode>(std::move(child.value()));
      break;
    }

    case LogicalPlanKind::LOCK_ROWS: {
      const auto& lr = static_cast<const LogicalLockRows&>(logical);
      auto child = LowerSingleChild(lr, "LogicalLockRows", lctx);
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

      phys = std::make_unique<PhysicalLockRowsNode>(
          std::move(phys_targets), lr.single_base_table_epq,
          std::move(epq_base_col_map), std::move(epq_pred),
          lr.single_row_streaming, std::move(child.value()));
      break;
    }

    case LogicalPlanKind::INSERT: {
      const auto& ins = static_cast<const LogicalInsert&>(logical);
      auto child = LowerSingleChild(ins, "LogicalInsert", lctx);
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
          ins.table, ins.column_indices, std::move(child.value()),
          ins.has_returning, ins.schema, std::move(phys_conflict),
          std::move(phys_checks));
      break;
    }

    case LogicalPlanKind::UPDATE: {
      const auto& upd = static_cast<const LogicalUpdate&>(logical);
      auto child = LowerSingleChild(upd, "LogicalUpdate", lctx);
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
          upd.table, std::move(assigns), std::move(child.value()),
          std::move(where_pred), upd.has_returning, upd.schema,
          upd.has_from_clause, std::move(target_col_slots),
          std::move(extra_returning_col_slots), std::move(phys_checks));
      break;
    }

    case LogicalPlanKind::DELETE: {
      const auto& del = static_cast<const LogicalDelete&>(logical);
      auto child = LowerSingleChild(del, "LogicalDelete", lctx);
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
          del.table, std::move(child.value()), std::move(where_pred),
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

  const CostEstimate est = CostModel::EstimatePhysicalNode(*phys, lctx.catalog);
  phys->estimated_rows = est.rows;
  phys->estimated_cost = est.cost;
  phys->estimated_startup_cost = est.startup_cost;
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
    const LogicalPlanNode& logical, const Catalog* catalog,
    uint64_t snapshot_read_ts) {
  return LowerLogicalNode(logical, LowerContext{catalog, snapshot_read_ts});
}

}  // namespace rocksql
