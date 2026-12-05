// =============================================================================
// optimizer/correl_analysis.cpp — Subquery Correlation Analysis & Rewrite Utils
// =============================================================================
//
// Implements depth-aware outer-reference inspection, outer/local binding
// rewriting, fault-safety & cardinality proofs, and binding-preserving plan
// construction helpers for `subquery_decorrelate.cpp`.
// =============================================================================

#include "optimizer/correl_analysis.hpp"

#include <functional>
#include <memory>
#include <optional>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "function/scalar_function.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_internal.hpp"
#include "planner/planner.hpp"

namespace rocksql::optimizer_detail {

// =============================================================================
// 1. Depth-Aware Outer-Reference Inspection & Rewriting
// =============================================================================

BinaryOp NegateComparisonOp(BinaryOp op) noexcept {
  switch (op) {
    case BinaryOp::EQ:
      return BinaryOp::NEQ;
    case BinaryOp::NEQ:
      return BinaryOp::EQ;
    case BinaryOp::LT:
      return BinaryOp::GTE;
    case BinaryOp::LTE:
      return BinaryOp::GT;
    case BinaryOp::GT:
      return BinaryOp::LTE;
    case BinaryOp::GTE:
      return BinaryOp::LT;
    default:
      return op;
  }
}

bool ContainsSubqueryExpr(const BoundExpr* expr) noexcept {
  return expr != nullptr &&
         AnyBoundExpr(*expr, [](const BoundExpr& node) {
           return node.kind == BoundExprKind::SUBQUERY;
         });
}

bool ExprHasOuterRefAtDepth(const BoundExpr* expr,
                            uint32_t target_depth) noexcept {
  if (expr == nullptr) {
    return false;
  }
  bool found = false;
  VisitOuterRefsInExpr(
      expr, /*depth_offset=*/0,
      [&](const BoundOuterColRefExpr&, uint32_t rel_depth) {
        if (rel_depth == target_depth) {
          found = true;
        }
      });
  return found;
}

bool ExprHasOuterRefAtMinDepth(const BoundExpr* expr,
                               uint32_t min_depth) noexcept {
  if (expr == nullptr) {
    return false;
  }
  bool found = false;
  VisitOuterRefsInExpr(
      expr, /*depth_offset=*/0,
      [&](const BoundOuterColRefExpr&, uint32_t rel_depth) {
        if (rel_depth >= min_depth) {
          found = true;
        }
      });
  return found;
}

namespace {

void CollectOrderedOuterBindingsAtDepthImpl(
    const LogicalPlanNode* node, uint32_t target_depth,
    std::unordered_set<ColumnBinding>* seen,
    std::vector<ColumnBinding>* ordered) {
  if (node == nullptr) {
    return;
  }

  ForEachLogicalNodeExpr(*node, [&](const BoundExpr& expr) {
    VisitOuterRefsInExpr(
        &expr, /*depth_offset=*/0,
        [&](const BoundOuterColRefExpr& oref, uint32_t rel_depth) {
          if (rel_depth == target_depth && seen->insert(oref.binding).second) {
            ordered->push_back(oref.binding);
          }
        });
  });

  for (size_t ci = 0; ci < node->children.size(); ++ci) {
    const uint32_t child_depth =
        (node->kind == LogicalPlanKind::DEPENDENT_JOIN && ci == 1)
            ? (target_depth + 1)
            : target_depth;
    CollectOrderedOuterBindingsAtDepthImpl(node->children[ci].get(),
                                           child_depth, seen, ordered);
  }
}

}  // namespace

std::vector<ColumnBinding> CollectOrderedOuterBindingsAtDepth(
    const LogicalPlanNode* node, uint32_t target_depth) {
  std::unordered_set<ColumnBinding> seen;
  std::vector<ColumnBinding> ordered;
  CollectOrderedOuterBindingsAtDepthImpl(node, target_depth, &seen, &ordered);
  return ordered;
}

bool PlanHasOuterRefAtDepth(const LogicalPlanNode* node,
                            uint32_t target_depth) {
  if (node == nullptr) {
    return false;
  }

  bool found = false;
  ForEachLogicalNodeExpr(*node, [&](const BoundExpr& expr) {
    if (!found && ExprHasOuterRefAtDepth(&expr, target_depth)) {
      found = true;
    }
  });
  if (found) {
    return true;
  }

  for (size_t ci = 0; ci < node->children.size(); ++ci) {
    const uint32_t child_depth =
        (node->kind == LogicalPlanKind::DEPENDENT_JOIN && ci == 1)
            ? (target_depth + 1)
            : target_depth;
    if (PlanHasOuterRefAtDepth(node->children[ci].get(), child_depth)) {
      return true;
    }
  }
  return false;
}

bool PlanHasOuterRefAtMinDepth(const LogicalPlanNode* node,
                               uint32_t min_depth) {
  if (node == nullptr) {
    return false;
  }

  bool found = false;
  ForEachLogicalNodeExpr(*node, [&](const BoundExpr& expr) {
    if (!found && ExprHasOuterRefAtMinDepth(&expr, min_depth)) {
      found = true;
    }
  });
  if (found) {
    return true;
  }

  for (size_t ci = 0; ci < node->children.size(); ++ci) {
    const uint32_t child_min =
        (node->kind == LogicalPlanKind::DEPENDENT_JOIN && ci == 1)
            ? (min_depth + 1)
            : min_depth;
    if (PlanHasOuterRefAtMinDepth(node->children[ci].get(), child_min)) {
      return true;
    }
  }
  return false;
}

void RewriteOuterRefsInExprImpl(std::unique_ptr<BoundExpr>& expr,
                                uint32_t target_depth,
                                const OuterBindingMap* corr_map,
                                bool decrement_deeper) {
  if (expr == nullptr) {
    return;
  }

  TransformBoundExpr(expr, [&](std::unique_ptr<BoundExpr>& slot) {
    if (slot == nullptr) {
      return VisitControl::SKIP_CHILDREN;
    }

    if (slot->kind == BoundExprKind::OUTER_COLUMN_REF) {
      auto& oref = static_cast<BoundOuterColRefExpr&>(*slot);
      if (oref.outer_depth == target_depth && corr_map != nullptr) {
        const auto it = corr_map->find(oref.binding);
        if (it != corr_map->end()) {
          if (target_depth == 1) {
            slot = std::make_unique<BoundColumnRefExpr>(
                it->second.binding, it->second.type, it->second.name);
          } else {
            oref.outer_depth = target_depth - 1;
            oref.binding = it->second.binding;
            oref.return_type = it->second.type;
            oref.col_name = it->second.name;
          }
        }
      } else if (decrement_deeper && oref.outer_depth > target_depth) {
        oref.outer_depth -= 1;
      }
      return VisitControl::SKIP_CHILDREN;
    }

    if (slot->kind == BoundExprKind::SUBQUERY) {
      auto& sub = static_cast<BoundSubqueryExpr&>(*slot);
      if (sub.test_expr != nullptr) {
        RewriteOuterRefsInExprImpl(sub.test_expr, target_depth, corr_map,
                                   decrement_deeper);
      }
      if (sub.subquery != nullptr) {
        VisitBoundSelectAtDepthMut(
            *sub.subquery, target_depth + 1,
            [&](std::unique_ptr<BoundExpr>& inner_e, uint32_t cur_depth) {
              if (inner_e == nullptr) {
                return;
              }
              TransformBoundExpr(
                  inner_e, [&](std::unique_ptr<BoundExpr>& inner_slot) {
                    if (inner_slot == nullptr) {
                      return VisitControl::SKIP_CHILDREN;
                    }
                    if (inner_slot->kind == BoundExprKind::OUTER_COLUMN_REF) {
                      auto& oref =
                          static_cast<BoundOuterColRefExpr&>(*inner_slot);
                      if (oref.outer_depth == cur_depth &&
                          corr_map != nullptr) {
                        const auto it = corr_map->find(oref.binding);
                        if (it != corr_map->end()) {
                          oref.outer_depth = cur_depth - 1;
                          oref.binding = it->second.binding;
                          oref.return_type = it->second.type;
                          oref.col_name = it->second.name;
                        }
                      } else if (decrement_deeper &&
                                 oref.outer_depth > cur_depth) {
                        oref.outer_depth -= 1;
                      }
                      return VisitControl::SKIP_CHILDREN;
                    }
                    if (inner_slot->kind == BoundExprKind::SUBQUERY) {
                      auto& nested =
                          static_cast<BoundSubqueryExpr&>(*inner_slot);
                      if (nested.test_expr != nullptr) {
                        RewriteOuterRefsInExprImpl(nested.test_expr, cur_depth,
                                                   corr_map, decrement_deeper);
                      }
                      return VisitControl::SKIP_CHILDREN;
                    }
                    return VisitControl::CONTINUE;
                  });
            });
        VisitBoundSelectAtDepthMut(
            *sub.subquery, 1,
            [](std::unique_ptr<BoundExpr>& inner_e, uint32_t) {
              if (inner_e == nullptr) {
                return;
              }
              TransformBoundExpr(inner_e, [](std::unique_ptr<BoundExpr>& s) {
                if (s != nullptr && s->kind == BoundExprKind::SUBQUERY) {
                  RefreshSubqueryOuterRefs(
                      static_cast<BoundSubqueryExpr*>(s.get()));
                }
                return VisitControl::CONTINUE;
              });
            });
        RefreshSubqueryOuterRefs(&sub);
      }
      return VisitControl::SKIP_CHILDREN;
    }

    return VisitControl::CONTINUE;
  });
}

void RewriteOuterRefsInExpr(std::unique_ptr<BoundExpr>& expr,
                            const OuterBindingMap& corr_map,
                            bool decrement_deeper) {
  RewriteOuterRefsInExprImpl(expr, /*target_depth=*/1, &corr_map,
                             decrement_deeper);
}

void DecrementOuterDepthsInPlan(LogicalPlanNode* node, uint32_t min_depth) {
  if (node == nullptr) {
    return;
  }

  ForEachLogicalNodeExprMut(*node, [&](std::unique_ptr<BoundExpr>& expr) {
    RewriteOuterRefsInExprImpl(expr, /*target_depth=*/min_depth - 1,
                               /*corr_map=*/nullptr,
                               /*decrement_deeper=*/true);
  });

  for (size_t ci = 0; ci < node->children.size(); ++ci) {
    const uint32_t child_min =
        (node->kind == LogicalPlanKind::DEPENDENT_JOIN && ci == 1)
            ? (min_depth + 1)
            : min_depth;
    DecrementOuterDepthsInPlan(node->children[ci].get(), child_min);
  }
}

void RewriteLocalColumnRefs(
    std::unique_ptr<BoundExpr>& expr,
    const std::unordered_map<ColumnBinding, ColumnRefTemplate>& local_map) {
  if (expr == nullptr || local_map.empty()) {
    return;
  }

  TransformBoundExpr(expr, [&](std::unique_ptr<BoundExpr>& slot) {
    if (slot == nullptr) {
      return VisitControl::SKIP_CHILDREN;
    }
    if (slot->kind == BoundExprKind::COLUMN_REF) {
      const auto& col = static_cast<const BoundColumnRefExpr&>(*slot);
      const auto it = local_map.find(col.binding);
      if (it != local_map.end()) {
        slot = std::make_unique<BoundColumnRefExpr>(
            it->second.binding, it->second.type, it->second.name);
      }
      return VisitControl::SKIP_CHILDREN;
    }
    if (slot->kind == BoundExprKind::SUBQUERY) {
      auto& sub = static_cast<BoundSubqueryExpr&>(*slot);
      if (sub.test_expr != nullptr) {
        RewriteLocalColumnRefs(sub.test_expr, local_map);
      }
      if (sub.subquery != nullptr) {
        std::function<void(std::unique_ptr<BoundExpr>&, uint32_t)>
            remap_outer_at_depth = [&](std::unique_ptr<BoundExpr>& target,
                                       uint32_t cur_depth) {
              if (target == nullptr) {
                return;
              }
              TransformBoundExpr(
                  target, [&](std::unique_ptr<BoundExpr>& inner_slot) {
                    if (inner_slot == nullptr) {
                      return VisitControl::SKIP_CHILDREN;
                    }
                    if (inner_slot->kind == BoundExprKind::OUTER_COLUMN_REF) {
                      auto& oref =
                          static_cast<BoundOuterColRefExpr&>(*inner_slot);
                      if (oref.outer_depth == cur_depth) {
                        const auto it = local_map.find(oref.binding);
                        if (it != local_map.end()) {
                          oref.binding = it->second.binding;
                          oref.return_type = it->second.type;
                          oref.col_name = it->second.name;
                        }
                      }
                      return VisitControl::SKIP_CHILDREN;
                    }
                    if (inner_slot->kind == BoundExprKind::SUBQUERY) {
                      auto& nested =
                          static_cast<BoundSubqueryExpr&>(*inner_slot);
                      if (nested.test_expr != nullptr) {
                        remap_outer_at_depth(nested.test_expr, cur_depth);
                      }
                      RefreshSubqueryOuterRefs(&nested);
                      return VisitControl::SKIP_CHILDREN;
                    }
                    return VisitControl::CONTINUE;
                  });
            };

        VisitBoundSelectAtDepthMut(
            *sub.subquery, 1,
            [&](std::unique_ptr<BoundExpr>& inner_e, uint32_t cur_depth) {
              remap_outer_at_depth(inner_e, cur_depth);
            });
        RefreshSubqueryOuterRefs(&sub);
      }
      return VisitControl::SKIP_CHILDREN;
    }
    return VisitControl::CONTINUE;
  });
}

// =============================================================================
// 2. Fault Safety & Cardinality Proofs (`IsHoistSafe`, `AtMostOneRow`)
// =============================================================================

std::optional<int64_t> ExtractConstantNonNegativeLimit(
    const BoundExpr* expr) noexcept {
  if (expr == nullptr || expr->kind != BoundExprKind::CONSTANT) {
    return std::nullopt;
  }
  const Value& v = static_cast<const BoundConstantExpr&>(*expr).value;
  if (v.IsNull()) {
    return std::nullopt;
  }
  if (v.Type().id == TypeId::INT8) {
    const int64_t k = v.GetInt8();
    return (k >= 0) ? std::optional<int64_t>(k) : std::nullopt;
  }
  if (v.Type().id == TypeId::INT4) {
    const int64_t k = v.GetInt4();
    return (k >= 0) ? std::optional<int64_t>(k) : std::nullopt;
  }
  return std::nullopt;
}

bool TableRefHasTableFunc(const BoundTableRef* ref) noexcept {
  if (ref == nullptr) {
    return false;
  }
  switch (ref->kind) {
    case BoundTableRefKind::TABLE_FUNC:
      return true;
    case BoundTableRefKind::SUBQUERY: {
      const auto& sub = static_cast<const BoundSubqueryTableRef&>(*ref);
      return sub.subquery != nullptr &&
             TableRefHasTableFunc(sub.subquery->from_ref.get());
    }
    case BoundTableRefKind::JOIN: {
      const auto& j = static_cast<const BoundJoinRef&>(*ref);
      return TableRefHasTableFunc(j.left.get()) ||
             TableRefHasTableFunc(j.right.get());
    }
    case BoundTableRefKind::BASE_TABLE:
    case BoundTableRefKind::VIRTUAL_TABLE:
    case BoundTableRefKind::CTE_SCAN:
    case BoundTableRefKind::WORK_TABLE:
      return false;
  }
  return false;
}

bool SubqueryMayRaiseRuntimeError(const BoundSelect& sel) {
  if (sel.set_left != nullptr && SubqueryMayRaiseRuntimeError(*sel.set_left)) {
    return true;
  }
  if (sel.set_right != nullptr &&
      SubqueryMayRaiseRuntimeError(*sel.set_right)) {
    return true;
  }
  for (const auto& cte : sel.ctes) {
    if (cte == nullptr) {
      continue;
    }
    if (cte->is_recursive) {
      return true;
    }
    if (cte->query != nullptr && SubqueryMayRaiseRuntimeError(*cte->query)) {
      return true;
    }
  }
  if (TableRefHasTableFunc(sel.from_ref.get())) {
    return true;
  }
  if (!sel.windows.empty()) {
    return true;
  }
  if (sel.limit != nullptr &&
      !ExtractConstantNonNegativeLimit(sel.limit.get()).has_value()) {
    return true;
  }
  if (sel.offset != nullptr &&
      !ExtractConstantNonNegativeLimit(sel.offset.get()).has_value()) {
    return true;
  }

  bool may_raise = false;
  VisitBoundSelectExprs(sel, [&](const BoundExpr& expr) -> bool {
    if (MayRaiseRuntimeError(&expr)) {
      may_raise = true;
      return false;
    }
    return true;
  });
  return may_raise;
}

bool IsGuaranteedAtMostOneRow(const BoundSelect& sel) noexcept {
  if (sel.set_op != ast::SetOpKind::NONE) {
    const auto lim = ExtractConstantNonNegativeLimit(sel.limit.get());
    return lim.has_value() && *lim <= 1;
  }
  if (const auto lim = ExtractConstantNonNegativeLimit(sel.limit.get());
      lim.has_value() && *lim <= 1) {
    return true;
  }
  if (sel.group_by.empty() && sel.grouping_sets.empty() &&
      !sel.aggregates.empty()) {
    return true;
  }
  if (sel.from_ref == nullptr && sel.values_rows.size() <= 1) {
    return true;
  }
  return false;
}

bool IsGuaranteedAtMostOneRowPlan(const LogicalPlanNode* node) noexcept {
  if (node == nullptr) {
    return false;
  }
  switch (node->kind) {
    case LogicalPlanKind::AGGREGATE: {
      const auto& agg = static_cast<const LogicalAggregate&>(*node);
      return agg.group_by.empty() && agg.grouping_sets.empty();
    }
    case LogicalPlanKind::LIMIT: {
      const auto& lim = static_cast<const LogicalLimit&>(*node);
      if (const auto k = ExtractConstantNonNegativeLimit(lim.limit.get());
          k.has_value() && *k <= 1) {
        return true;
      }
      return !lim.children.empty() &&
             IsGuaranteedAtMostOneRowPlan(lim.children[0].get());
    }
    case LogicalPlanKind::VALUES:
      return static_cast<const LogicalValues&>(*node).rows.size() <= 1;
    case LogicalPlanKind::FILTER:
    case LogicalPlanKind::PROJECTION:
    case LogicalPlanKind::SUBQUERY:
    case LogicalPlanKind::SORT:
    case LogicalPlanKind::DISTINCT:
    case LogicalPlanKind::WINDOW:
    case LogicalPlanKind::PARTITIONED_TOP_N:
      return !node->children.empty() &&
             IsGuaranteedAtMostOneRowPlan(node->children[0].get());
    case LogicalPlanKind::CTE_ANCHOR:
      return node->children.size() >= 2 &&
             IsGuaranteedAtMostOneRowPlan(node->children[1].get());
    default:
      return false;
  }
}

bool IsUnsafeToSubstituteExpr(const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return true;
  }
  return AnyBoundExpr(*expr, [](const BoundExpr& node) {
    if (node.kind == BoundExprKind::SUBQUERY ||
        node.kind == BoundExprKind::AGGREGATE ||
        node.kind == BoundExprKind::WINDOW ||
        node.kind == BoundExprKind::OUTER_COLUMN_REF) {
      return true;
    }
    if (node.kind == BoundExprKind::SCALAR_FUNC) {
      const auto& sf = static_cast<const BoundScalarFuncExpr&>(node);
      return sf.func == nullptr ||
             sf.func->volatility == FunctionVolatility::VOLATILE;
    }
    return false;
  });
}

// =============================================================================
// 3. Binding-Preserving Plan Construction Helpers
// =============================================================================

std::unique_ptr<BoundExpr> BuildNotDistinctJoinCondition(
    const std::vector<ColumnBinding>& lhs_bindings,
    const std::vector<ColumnSchema>& lhs_schema,
    const std::vector<ColumnBinding>& rhs_bindings,
    const std::vector<ColumnSchema>& rhs_schema) {
  std::vector<std::unique_ptr<BoundExpr>> eqs;
  eqs.reserve(lhs_bindings.size());
  for (size_t i = 0; i < lhs_bindings.size(); ++i) {
    auto lhs_ref = std::make_unique<BoundColumnRefExpr>(
        lhs_bindings[i], lhs_schema[i].type, lhs_schema[i].name);
    auto rhs_ref = std::make_unique<BoundColumnRefExpr>(
        rhs_bindings[i], rhs_schema[i].type, rhs_schema[i].name);
    eqs.push_back(std::make_unique<BoundBinaryExpr>(
        BinaryOp::IS_NOT_DISTINCT_FROM, LogicalType{TypeId::BOOLEAN},
        std::move(lhs_ref), std::move(rhs_ref)));
  }
  return CombineAndConjuncts(std::move(eqs));
}

std::unique_ptr<BoundExpr> CombineTwoPredicates(
    std::unique_ptr<BoundExpr> a, std::unique_ptr<BoundExpr> b) {
  if (a == nullptr) {
    return b;
  }
  if (b == nullptr) {
    return a;
  }
  std::vector<std::unique_ptr<BoundExpr>> parts;
  parts.push_back(std::move(a));
  parts.push_back(std::move(b));
  return CombineAndConjuncts(std::move(parts));
}

std::unique_ptr<LogicalPlanNode> MakeSelectBindingsProjection(
    std::unique_ptr<LogicalPlanNode> child,
    const std::vector<ColumnSchema>& out_schema,
    const std::vector<ColumnBinding>& out_bindings) {
  std::vector<std::unique_ptr<BoundExpr>> exprs;
  exprs.reserve(out_bindings.size());
  for (size_t i = 0; i < out_bindings.size(); ++i) {
    exprs.push_back(std::make_unique<BoundColumnRefExpr>(
        out_bindings[i], out_schema[i].type, out_schema[i].name));
  }
  return std::make_unique<LogicalProjection>(
      std::move(exprs), out_schema, std::move(child), AllocateTableIndex(),
      out_bindings);
}

}  // namespace rocksql::optimizer_detail
