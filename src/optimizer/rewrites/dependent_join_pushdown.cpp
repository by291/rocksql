// =============================================================================
// optimizer/rewrites/dependent_join_pushdown.cpp — Neumann-Kemper Pushdown
// =============================================================================
//
// Implements Case-2 Neumann-Kemper recursive domain pushdown across every
// relational operator (`Filter`, `Projection`, `Subquery`, `Distinct`, `Sort`,
// `Aggregate`, `Window`, `Limit`, `Join`, `SetOp`, `Union`, `CteAnchor`).
// =============================================================================

#include "optimizer/rewrites/decorrelate_internal.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr_visitor.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "function/scalar_function.hpp"
#include "optimizer/analysis/correl_analysis.hpp"
#include "optimizer/analysis/expr_properties.hpp"
#include "optimizer/logical_planner.hpp"
#include "optimizer/optimizer_internal.hpp"

namespace rocksql::optimizer_detail::decorr {

[[nodiscard]] bool SubtreeUsesCteDomain(const LogicalPlanNode* node,
                                        const CteDomainMap& cte_domains) {
  if (node == nullptr || cte_domains.empty()) {
    return false;
  }
  if (node->kind == LogicalPlanKind::CTE_SCAN) {
    return cte_domains.contains(
        static_cast<const LogicalCteScan&>(*node).cte_id);
  }
  for (const auto& child : node->children) {
    if (SubtreeUsesCteDomain(child.get(), cte_domains)) {
      return true;
    }
  }
  return false;
}

// Checks whether `node` can be unnested by `PushDependentJoin` (Case 2).
// Uncorrelated subtrees are always pushable (via `CROSS JOIN D`).
[[nodiscard]] bool CanPushDependentJoin(
    const LogicalPlanNode* node,
    const ankerl::unordered_dense::set<uint64_t>& widened_ctes) {
  if (node == nullptr) {
    return false;
  }

  const bool has_d1 = PlanHasOuterRefAtDepth(node, /*target_depth=*/1);
  if (!has_d1) {
    // Check if any CTE_SCAN inside references a widened CTE from an enclosing
    // correlated CTE_ANCHOR inside `T2`.
    bool uses_widened = false;
    std::function<void(const LogicalPlanNode*)> check_cte =
        [&](const LogicalPlanNode* n) {
          if (n == nullptr || uses_widened) {
            return;
          }
          if (n->kind == LogicalPlanKind::CTE_SCAN &&
              widened_ctes.contains(
                  static_cast<const LogicalCteScan&>(*n).cte_id)) {
            uses_widened = true;
            return;
          }
          for (const auto& c : n->children) {
            check_cte(c.get());
          }
        };
    if (!widened_ctes.empty()) {
      check_cte(node);
    }
    if (!uses_widened) {
      return true;
    }
  }

  switch (node->kind) {
    case LogicalPlanKind::FILTER:
    case LogicalPlanKind::PROJECTION:
    case LogicalPlanKind::SUBQUERY:
    case LogicalPlanKind::DISTINCT:
    case LogicalPlanKind::SORT:
    case LogicalPlanKind::WINDOW:
      return !node->children.empty() &&
             CanPushDependentJoin(node->children[0].get(), widened_ctes);
    case LogicalPlanKind::GAPFILL:
    case LogicalPlanKind::PARTITIONED_TOP_N:
      return false;

    case LogicalPlanKind::AGGREGATE: {
      const auto& agg = static_cast<const LogicalAggregate&>(*node);
      if (!agg.grouping_sets.empty()) {
        return false;
      }
      return !agg.children.empty() &&
             CanPushDependentJoin(agg.children[0].get(), widened_ctes);
    }

    case LogicalPlanKind::JOIN: {
      const auto& j = static_cast<const LogicalJoin&>(*node);
      if (j.join_type == JoinType::FULL) {
        return false;
      }
      return j.children.size() == 2 &&
             CanPushDependentJoin(j.children[0].get(), widened_ctes) &&
             CanPushDependentJoin(j.children[1].get(), widened_ctes);
    }

    case LogicalPlanKind::UNION:
    case LogicalPlanKind::SET_OP:
      return node->children.size() == 2 &&
             CanPushDependentJoin(node->children[0].get(), widened_ctes) &&
             CanPushDependentJoin(node->children[1].get(), widened_ctes);

    case LogicalPlanKind::LIMIT: {
      const auto& lim = static_cast<const LogicalLimit&>(*node);
      if (lim.offset != nullptr) {
        return false;
      }
      if (lim.limit != nullptr &&
          !ExtractConstantNonNegativeLimit(lim.limit.get()).has_value()) {
        return false;
      }
      return !lim.children.empty() &&
             CanPushDependentJoin(lim.children[0].get(), widened_ctes);
    }

    case LogicalPlanKind::CTE_ANCHOR: {
      const auto& anc = static_cast<const LogicalCteAnchor&>(*node);
      if (anc.is_recursive || anc.children.size() < 2) {
        return false;
      }
      const bool prod_corr =
          PlanHasOuterRefAtDepth(anc.children[0].get(), 1) ||
          (!widened_ctes.empty() && [&]() {
            bool u = false;
            std::function<void(const LogicalPlanNode*)> f =
                [&](const LogicalPlanNode* n) {
                  if (n == nullptr || u)
                    return;
                  if (n->kind == LogicalPlanKind::CTE_SCAN &&
                      widened_ctes.contains(
                          static_cast<const LogicalCteScan&>(*n).cte_id)) {
                    u = true;
                    return;
                  }
                  for (const auto& c : n->children)
                    f(c.get());
                };
            f(anc.children[0].get());
            return u;
          }());
      if (!CanPushDependentJoin(anc.children[0].get(), widened_ctes)) {
        return false;
      }
      if (prod_corr) {
        ankerl::unordered_dense::set<uint64_t> next_widened = widened_ctes;
        next_widened.insert(anc.cte_id);
        return CanPushDependentJoin(anc.children[1].get(), next_widened);
      }
      return CanPushDependentJoin(anc.children[1].get(), widened_ctes);
    }

    case LogicalPlanKind::CTE_SCAN: {
      const auto& scan = static_cast<const LogicalCteScan&>(*node);
      return widened_ctes.contains(scan.cte_id);
    }

    // Correlated leaves or non-unnestable operators fall back to
    // `PhysicalDependentJoinNode` (for `LATERAL`) or `SubqueryExecutor`.
    case LogicalPlanKind::GET:
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::TABLE_FUNC:
    case LogicalPlanKind::JSON_TABLE:
    case LogicalPlanKind::VALUES:
    case LogicalPlanKind::RECURSIVE_UNION:
    case LogicalPlanKind::WORK_TABLE_SCAN:
    case LogicalPlanKind::DEPENDENT_JOIN:
    case LogicalPlanKind::LOCK_ROWS:
    case LogicalPlanKind::INSERT:
    case LogicalPlanKind::UPDATE:
    case LogicalPlanKind::DELETE:
      return false;
  }
  return false;
}

[[nodiscard]] OuterBindingMap BuildCorrMap(
    const std::vector<ColumnBinding>& corr,
    const std::vector<ColumnBinding>& d_bindings,
    const std::vector<ColumnSchema>& d_schema) {
  OuterBindingMap m;
  m.reserve(corr.size());
  for (size_t i = 0; i < corr.size(); ++i) {
    m.emplace(corr[i], ColumnRefTemplate{d_bindings[i], d_schema[i].type,
                                         d_schema[i].name});
  }
  return m;
}

// Neumann-Kemper recursive `PushDependentJoin(D, node)`:
// Returns `PushedPlan{plan, d_bindings, d_schema}` where `plan->bindings`
// ALWAYS begins with `d_bindings` (indices `0 .. corr.size()-1`) followed by
// the exact original `node->bindings` (preserving all original bindings via
// `explicit_bindings`).
PushedPlan PushDependentJoin(std::unique_ptr<LogicalPlanNode> node,
                             const DomainFactory& make_domain,
                             const std::vector<ColumnBinding>& corr,
                             const std::vector<ColumnSchema>& corr_schema,
                             const CteDomainMap& cte_domains);

PushedPlan PushDependentJoinIntoFilterOrProjection(
    std::unique_ptr<LogicalPlanNode> node, const DomainFactory& make_domain,
    const std::vector<ColumnBinding>& corr,
    const std::vector<ColumnSchema>& corr_schema,
    const CteDomainMap& cte_domains);
PushedPlan PushDependentJoinIntoAggregate(
    std::unique_ptr<LogicalPlanNode> node, const DomainFactory& make_domain,
    const std::vector<ColumnBinding>& corr,
    const std::vector<ColumnSchema>& corr_schema,
    const CteDomainMap& cte_domains);
PushedPlan PushDependentJoinIntoWindowOrLimit(
    std::unique_ptr<LogicalPlanNode> node, const DomainFactory& make_domain,
    const std::vector<ColumnBinding>& corr,
    const std::vector<ColumnSchema>& corr_schema,
    const CteDomainMap& cte_domains);
PushedPlan PushDependentJoinIntoJoin(
    std::unique_ptr<LogicalPlanNode> node, const DomainFactory& make_domain,
    const std::vector<ColumnBinding>& corr,
    const std::vector<ColumnSchema>& corr_schema,
    const CteDomainMap& cte_domains);
PushedPlan PushDependentJoinIntoSetOpOrUnion(
    std::unique_ptr<LogicalPlanNode> node, const DomainFactory& make_domain,
    const std::vector<ColumnBinding>& corr,
    const std::vector<ColumnSchema>& corr_schema,
    const CteDomainMap& cte_domains);
PushedPlan PushDependentJoinIntoCteAnchor(
    std::unique_ptr<LogicalPlanNode> node, const DomainFactory& make_domain,
    const std::vector<ColumnBinding>& corr,
    const std::vector<ColumnSchema>& corr_schema,
    const CteDomainMap& cte_domains);

PushedPlan PushDependentJoin(std::unique_ptr<LogicalPlanNode> node,
                             const DomainFactory& make_domain,
                             const std::vector<ColumnBinding>& corr,
                             const std::vector<ColumnSchema>& corr_schema,
                             const CteDomainMap& cte_domains) {
  // Handle widened `LogicalCteScan` before the uncorrelated base check.
  if (node->kind == LogicalPlanKind::CTE_SCAN) {
    auto scan = std::unique_ptr<LogicalCteScan>(
        static_cast<LogicalCteScan*>(node.release()));
    const auto it = cte_domains.find(scan->cte_id);
    if (it != cte_domains.end()) {
      const auto& d_schema = it->second.d_schema;
      const uint64_t d_tbl = AllocateTableIndex();
      std::vector<ColumnBinding> fresh_d =
          LogicalPlanNode::MakeSequentialBindings(d_tbl, d_schema.size());

      std::vector<ColumnSchema> new_schema = d_schema;
      new_schema.insert(new_schema.end(), scan->schema.begin(),
                        scan->schema.end());

      std::vector<ColumnBinding> new_bindings = fresh_d;
      new_bindings.insert(new_bindings.end(), scan->bindings.begin(),
                          scan->bindings.end());

      auto widened = std::make_unique<LogicalCteScan>(
          scan->cte_id, std::move(scan->cte_name), std::move(scan->alias),
          std::move(new_schema), scan->table_index, std::move(new_bindings));
      return PushedPlan{std::move(widened), std::move(fresh_d), d_schema};
    }
    // Unwidened CTE scan falls through to uncorrelated base case below.
    node = std::move(scan);
  }

  // Base case: completely uncorrelated subtree with no widened CTE scans.
  if (!PlanHasOuterRefAtDepth(node.get(), /*target_depth=*/1) &&
      !SubtreeUsesCteDomain(node.get(), cte_domains)) {
    DecrementOuterDepthsInPlan(node.get(), /*min_depth=*/2);
    DomainPlan d = make_domain();
    auto crossed = std::make_unique<LogicalJoin>(
        JoinType::CROSS, nullptr, std::move(d.plan), std::move(node));
    return PushedPlan{std::move(crossed), std::move(d.bindings),
                      std::move(d.schema)};
  }

  switch (node->kind) {
    case LogicalPlanKind::FILTER:
    case LogicalPlanKind::PROJECTION:
    case LogicalPlanKind::SUBQUERY:
    case LogicalPlanKind::DISTINCT:
    case LogicalPlanKind::SORT:
      return PushDependentJoinIntoFilterOrProjection(
          std::move(node), make_domain, corr, corr_schema, cte_domains);

    case LogicalPlanKind::AGGREGATE:
      return PushDependentJoinIntoAggregate(std::move(node), make_domain, corr,
                                            corr_schema, cte_domains);

    case LogicalPlanKind::WINDOW:
    case LogicalPlanKind::LIMIT:
      return PushDependentJoinIntoWindowOrLimit(std::move(node), make_domain,
                                                corr, corr_schema, cte_domains);

    case LogicalPlanKind::JOIN:
      return PushDependentJoinIntoJoin(std::move(node), make_domain, corr,
                                       corr_schema, cte_domains);

    case LogicalPlanKind::UNION:
    case LogicalPlanKind::SET_OP:
      return PushDependentJoinIntoSetOpOrUnion(std::move(node), make_domain,
                                               corr, corr_schema, cte_domains);

    case LogicalPlanKind::CTE_ANCHOR:
      return PushDependentJoinIntoCteAnchor(std::move(node), make_domain, corr,
                                            corr_schema, cte_domains);

    default: {
      // Unreachable when `CanPushDependentJoin` returned `true`.
      DomainPlan d = make_domain();
      auto crossed = std::make_unique<LogicalJoin>(
          JoinType::CROSS, nullptr, std::move(d.plan), std::move(node));
      return PushedPlan{std::move(crossed), std::move(d.bindings),
                        std::move(d.schema)};
    }
  }
}

// Pushes the domain relation `D` through unary relational passthroughs
// (`FILTER`, `PROJECTION`, `SUBQUERY`, `DISTINCT`, `SORT`).
PushedPlan PushDependentJoinIntoFilterOrProjection(
    std::unique_ptr<LogicalPlanNode> node, const DomainFactory& make_domain,
    const std::vector<ColumnBinding>& corr,
    const std::vector<ColumnSchema>& corr_schema,
    const CteDomainMap& cte_domains) {
  switch (node->kind) {
    case LogicalPlanKind::FILTER: {
      auto filter = std::unique_ptr<LogicalFilter>(
          static_cast<LogicalFilter*>(node.release()));
      PushedPlan child =
          PushDependentJoin(std::move(filter->children[0]), make_domain, corr,
                            corr_schema, cte_domains);
      const OuterBindingMap cmap =
          BuildCorrMap(corr, child.d_bindings, child.d_schema);
      RewriteOuterRefsInExpr(filter->predicate, cmap,
                             /*decrement_deeper=*/true);
      auto out = std::make_unique<LogicalFilter>(std::move(filter->predicate),
                                                 std::move(child.plan));
      return PushedPlan{std::move(out), std::move(child.d_bindings),
                        std::move(child.d_schema)};
    }

    case LogicalPlanKind::PROJECTION: {
      auto proj = std::unique_ptr<LogicalProjection>(
          static_cast<LogicalProjection*>(node.release()));
      PushedPlan child =
          PushDependentJoin(std::move(proj->children[0]), make_domain, corr,
                            corr_schema, cte_domains);
      const OuterBindingMap cmap =
          BuildCorrMap(corr, child.d_bindings, child.d_schema);

      std::vector<std::unique_ptr<BoundExpr>> new_exprs;
      std::vector<ColumnSchema> new_schema;
      std::vector<ColumnBinding> new_bindings;
      const size_t total = child.d_bindings.size() + proj->expressions.size();
      new_exprs.reserve(total);
      new_schema.reserve(total);
      new_bindings.reserve(total);

      for (size_t i = 0; i < child.d_bindings.size(); ++i) {
        new_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
            child.d_bindings[i], child.d_schema[i].type,
            child.d_schema[i].name));
        new_schema.push_back(child.d_schema[i]);
        new_bindings.push_back(child.d_bindings[i]);
      }

      for (size_t i = 0; i < proj->expressions.size(); ++i) {
        RewriteOuterRefsInExpr(proj->expressions[i], cmap,
                               /*decrement_deeper=*/true);
        new_exprs.push_back(std::move(proj->expressions[i]));
        new_schema.push_back(std::move(proj->schema[i]));
        new_bindings.push_back(proj->bindings[i]);
      }

      auto out = std::make_unique<LogicalProjection>(
          std::move(new_exprs), std::move(new_schema), std::move(child.plan),
          proj->table_index, std::move(new_bindings));
      return PushedPlan{std::move(out), std::move(child.d_bindings),
                        std::move(child.d_schema)};
    }

    case LogicalPlanKind::SUBQUERY: {
      auto sub = std::unique_ptr<LogicalSubquery>(
          static_cast<LogicalSubquery*>(node.release()));
      PushedPlan child =
          PushDependentJoin(std::move(sub->children[0]), make_domain, corr,
                            corr_schema, cte_domains);

      std::vector<ColumnSchema> new_schema = child.d_schema;
      new_schema.insert(new_schema.end(), sub->schema.begin(),
                        sub->schema.end());

      std::vector<ColumnBinding> new_bindings = child.d_bindings;
      new_bindings.insert(new_bindings.end(), sub->bindings.begin(),
                          sub->bindings.end());

      auto out = std::make_unique<LogicalSubquery>(
          std::move(sub->alias), std::move(new_schema), std::move(child.plan),
          sub->table_index, std::move(new_bindings));
      return PushedPlan{std::move(out), std::move(child.d_bindings),
                        std::move(child.d_schema)};
    }

    case LogicalPlanKind::DISTINCT: {
      auto dist = std::unique_ptr<LogicalDistinct>(
          static_cast<LogicalDistinct*>(node.release()));
      PushedPlan child =
          PushDependentJoin(std::move(dist->children[0]), make_domain, corr,
                            corr_schema, cte_domains);
      auto out = std::make_unique<LogicalDistinct>(std::move(child.plan));
      return PushedPlan{std::move(out), std::move(child.d_bindings),
                        std::move(child.d_schema)};
    }

    case LogicalPlanKind::SORT: {
      auto sort = std::unique_ptr<LogicalSort>(
          static_cast<LogicalSort*>(node.release()));
      PushedPlan child =
          PushDependentJoin(std::move(sort->children[0]), make_domain, corr,
                            corr_schema, cte_domains);
      const OuterBindingMap cmap =
          BuildCorrMap(corr, child.d_bindings, child.d_schema);
      for (BoundOrderByItem& ob : sort->order_by) {
        RewriteOuterRefsInExpr(ob.expr, cmap, /*decrement_deeper=*/true);
      }
      auto out = std::make_unique<LogicalSort>(std::move(sort->order_by),
                                               std::move(child.plan));
      return PushedPlan{std::move(out), std::move(child.d_bindings),
                        std::move(child.d_schema)};
    }

    default:
      return PushedPlan{};
  }
}

// Pushes the domain relation `D` through `LogicalAggregate` (preserving exact
// empty-group / `COUNT(*)` semantics via `LEFT JOIN` against `D`).
PushedPlan PushDependentJoinIntoAggregate(
    std::unique_ptr<LogicalPlanNode> node, const DomainFactory& make_domain,
    const std::vector<ColumnBinding>& corr,
    const std::vector<ColumnSchema>& corr_schema,
    const CteDomainMap& cte_domains) {
  auto agg = std::unique_ptr<LogicalAggregate>(
      static_cast<LogicalAggregate*>(node.release()));

  if (!agg->group_by.empty()) {
    // Grouped aggregate: prepend `d_bindings` to `group_by` and preserve
    // original output bindings via `explicit_bindings`.
    PushedPlan child =
        PushDependentJoin(std::move(agg->children[0]), make_domain, corr,
                          corr_schema, cte_domains);
    const OuterBindingMap cmap =
        BuildCorrMap(corr, child.d_bindings, child.d_schema);

    std::vector<std::unique_ptr<BoundExpr>> new_gb;
    new_gb.reserve(child.d_bindings.size() + agg->group_by.size());
    for (size_t i = 0; i < child.d_bindings.size(); ++i) {
      new_gb.push_back(std::make_unique<BoundColumnRefExpr>(
          child.d_bindings[i], child.d_schema[i].type, child.d_schema[i].name));
    }
    for (auto& g : agg->group_by) {
      RewriteOuterRefsInExpr(g, cmap, /*decrement_deeper=*/true);
      new_gb.push_back(std::move(g));
    }

    for (auto& a : agg->aggregates) {
      if (a == nullptr) {
        continue;
      }
      for (auto& arg : a->args) {
        RewriteOuterRefsInExpr(arg, cmap, /*decrement_deeper=*/true);
      }
      RewriteOuterRefsInExpr(a->filter_expr, cmap,
                             /*decrement_deeper=*/true);
      for (BoundOrderByItem& ob : a->order_by) {
        RewriteOuterRefsInExpr(ob.expr, cmap, /*decrement_deeper=*/true);
      }
    }

    // Shift any `GROUPING(...)` group_by slot references by `d.size()`.
    const size_t d_offset = child.d_bindings.size();
    for (auto& gfunc : agg->grouping_func_args) {
      for (size_t& slot_idx : gfunc) {
        slot_idx += d_offset;
      }
    }

    std::vector<ColumnSchema> new_schema = child.d_schema;
    new_schema.insert(new_schema.end(), agg->schema.begin(), agg->schema.end());

    std::vector<ColumnBinding> new_bindings = child.d_bindings;
    new_bindings.insert(new_bindings.end(), agg->bindings.begin(),
                        agg->bindings.end());

    auto out = std::make_unique<LogicalAggregate>(
        std::move(new_gb), std::move(agg->aggregates), std::move(new_schema),
        std::move(child.plan), agg->table_index, std::move(agg->grouping_sets),
        std::move(agg->grouping_func_args), std::move(new_bindings));
    return PushedPlan{std::move(out), std::move(child.d_bindings),
                      std::move(child.d_schema)};
  }

  // Ungrouped aggregate (empty `group_by`) — Count-Bug & Fault Free!
  //   1. Push `D` into `child` and append non-NULL `__present = TRUE`.
  //   2. `D_outer LEFT JOIN inner_marked ON (d_outer IS NOT DISTINCT FROM
  //      d_inner)` so every domain value produces >= 1 group row, with
  //      `__present IS NULL` on empty groups.
  //   3. Group by `d_outer` and prepend `__present IS NOT NULL` to every
  //      aggregate's `filter_expr` so filter-first `HashAgg` skips args on
  //      NULL-padded empty-group rows and emits the exact empty identity
  //      (`COUNT(*) = 0`, `SUM(COALESCE(v,1)) = NULL`, etc.).
  PushedPlan inner = PushDependentJoin(std::move(agg->children[0]), make_domain,
                                       corr, corr_schema, cte_domains);

  const uint64_t present_tbl = AllocateTableIndex();
  const ColumnBinding present_binding{present_tbl, 0};

  std::vector<std::unique_ptr<BoundExpr>> mark_exprs;
  std::vector<ColumnSchema> mark_schema = inner.plan->schema;
  std::vector<ColumnBinding> mark_bindings = inner.plan->bindings;
  mark_exprs.reserve(mark_bindings.size() + 1);
  for (size_t i = 0; i < mark_bindings.size(); ++i) {
    mark_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
        mark_bindings[i], mark_schema[i].type, mark_schema[i].name));
  }
  mark_exprs.push_back(
      std::make_unique<BoundConstantExpr>(Value::MakeBool(true)));
  mark_schema.push_back(
      ColumnSchema{"__present", LogicalType{TypeId::BOOLEAN}});
  mark_bindings.push_back(present_binding);

  auto inner_marked = std::make_unique<LogicalProjection>(
      std::move(mark_exprs), std::move(mark_schema), std::move(inner.plan),
      AllocateTableIndex(), std::move(mark_bindings));

  DomainPlan d_outer = make_domain();
  auto lj_cond = BuildNotDistinctJoinCondition(
      d_outer.bindings, d_outer.schema, inner.d_bindings, inner.d_schema);
  auto left_joined = std::make_unique<LogicalJoin>(
      JoinType::LEFT, std::move(lj_cond), std::move(d_outer.plan),
      std::move(inner_marked));

  // Map outer correlation refs to `d_outer` (never NULL-padded!).
  const OuterBindingMap cmap =
      BuildCorrMap(corr, d_outer.bindings, d_outer.schema);

  std::vector<std::unique_ptr<BoundExpr>> new_gb;
  new_gb.reserve(d_outer.bindings.size());
  for (size_t i = 0; i < d_outer.bindings.size(); ++i) {
    new_gb.push_back(std::make_unique<BoundColumnRefExpr>(
        d_outer.bindings[i], d_outer.schema[i].type, d_outer.schema[i].name));
  }

  for (auto& a : agg->aggregates) {
    if (a == nullptr) {
      continue;
    }
    for (auto& arg : a->args) {
      RewriteOuterRefsInExpr(arg, cmap, /*decrement_deeper=*/true);
    }
    RewriteOuterRefsInExpr(a->filter_expr, cmap, /*decrement_deeper=*/true);
    for (BoundOrderByItem& ob : a->order_by) {
      RewriteOuterRefsInExpr(ob.expr, cmap, /*decrement_deeper=*/true);
    }

    auto present_ok = std::make_unique<BoundNullTestExpr>(
        NullTestOp::IS_NOT_NULL,
        std::make_unique<BoundColumnRefExpr>(
            present_binding, LogicalType{TypeId::BOOLEAN}, "__present"));
    if (a->filter_expr == nullptr) {
      a->filter_expr = std::move(present_ok);
    } else {
      // Place `present_ok` FIRST so `EvalBool` lazy active-row slicing
      // short-circuits `a->filter_expr` on NULL-padded empty-group rows.
      a->filter_expr = std::make_unique<BoundBoolExpr>(
          BoolOp::AND, std::move(present_ok), std::move(a->filter_expr));
    }
  }

  std::vector<ColumnSchema> new_schema = d_outer.schema;
  new_schema.insert(new_schema.end(), agg->schema.begin(), agg->schema.end());

  std::vector<ColumnBinding> new_bindings = d_outer.bindings;
  new_bindings.insert(new_bindings.end(), agg->bindings.begin(),
                      agg->bindings.end());

  auto out = std::make_unique<LogicalAggregate>(
      std::move(new_gb), std::move(agg->aggregates), std::move(new_schema),
      std::move(left_joined), agg->table_index,
      std::vector<std::vector<size_t>>{}, std::vector<std::vector<size_t>>{},
      std::move(new_bindings));
  return PushedPlan{std::move(out), std::move(d_outer.bindings),
                    std::move(d_outer.schema)};
}

// Pushes the domain relation `D` through `LogicalWindow` (prepending `D` keys
// to `PARTITION BY`) and `LogicalLimit` (translating correlated `LIMIT`/`OFFSET`
// into per-domain `ROW_NUMBER()` windows).
PushedPlan PushDependentJoinIntoWindowOrLimit(
    std::unique_ptr<LogicalPlanNode> node, const DomainFactory& make_domain,
    const std::vector<ColumnBinding>& corr,
    const std::vector<ColumnSchema>& corr_schema,
    const CteDomainMap& cte_domains) {
  switch (node->kind) {
    case LogicalPlanKind::WINDOW: {
      auto win = std::unique_ptr<LogicalWindow>(
          static_cast<LogicalWindow*>(node.release()));
      PushedPlan child =
          PushDependentJoin(std::move(win->children[0]), make_domain, corr,
                            corr_schema, cte_domains);
      const OuterBindingMap cmap =
          BuildCorrMap(corr, child.d_bindings, child.d_schema);

      std::vector<std::unique_ptr<BoundExpr>> new_part;
      new_part.reserve(child.d_bindings.size() + win->partition_by.size());
      for (size_t i = 0; i < child.d_bindings.size(); ++i) {
        new_part.push_back(std::make_unique<BoundColumnRefExpr>(
            child.d_bindings[i], child.d_schema[i].type,
            child.d_schema[i].name));
      }
      for (auto& pb : win->partition_by) {
        RewriteOuterRefsInExpr(pb, cmap, /*decrement_deeper=*/true);
        new_part.push_back(std::move(pb));
      }

      for (BoundOrderByItem& ob : win->order_by) {
        RewriteOuterRefsInExpr(ob.expr, cmap, /*decrement_deeper=*/true);
      }

      // Prepend `d_bindings` to BOTH `LogicalWindow::partition_by` AND every
      // `BoundWindowExpr::partition_by` so physical lowering and column pruning
      // stay completely synchronized.
      for (auto& w : win->windows) {
        if (w == nullptr) {
          continue;
        }
        for (auto& arg : w->args) {
          RewriteOuterRefsInExpr(arg, cmap, /*decrement_deeper=*/true);
        }
        RewriteOuterRefsInExpr(w->filter_expr, cmap, /*decrement_deeper=*/true);

        std::vector<std::unique_ptr<BoundExpr>> w_part;
        w_part.reserve(child.d_bindings.size() + w->partition_by.size());
        for (size_t i = 0; i < child.d_bindings.size(); ++i) {
          w_part.push_back(std::make_unique<BoundColumnRefExpr>(
              child.d_bindings[i], child.d_schema[i].type,
              child.d_schema[i].name));
        }
        for (auto& pb : w->partition_by) {
          RewriteOuterRefsInExpr(pb, cmap, /*decrement_deeper=*/true);
          w_part.push_back(std::move(pb));
        }
        w->partition_by = std::move(w_part);

        for (BoundOrderByItem& ob : w->order_by) {
          RewriteOuterRefsInExpr(ob.expr, cmap, /*decrement_deeper=*/true);
        }
        RewriteOuterRefsInExpr(w->frame.start.offset, cmap,
                               /*decrement_deeper=*/true);
        RewriteOuterRefsInExpr(w->frame.end.offset, cmap,
                               /*decrement_deeper=*/true);
      }

      const size_t num_wins = win->windows.size();
      std::vector<ColumnSchema> win_schemas(
          win->schema.end() - static_cast<std::ptrdiff_t>(num_wins),
          win->schema.end());

      auto out = std::make_unique<LogicalWindow>(
          std::move(new_part), std::move(win->order_by),
          std::move(win->windows), std::move(win_schemas),
          std::move(child.plan), win->table_index);
      return PushedPlan{std::move(out), std::move(child.d_bindings),
                        std::move(child.d_schema)};
    }

    case LogicalPlanKind::LIMIT: {
      auto lim = std::unique_ptr<LogicalLimit>(
          static_cast<LogicalLimit*>(node.release()));
      if (lim->limit == nullptr) {
        return PushDependentJoin(std::move(lim->children[0]), make_domain, corr,
                                 corr_schema, cte_domains);
      }

      const int64_t k = *ExtractConstantNonNegativeLimit(lim->limit.get());
      if (k == 0) {
        // `LIMIT 0`: emit an empty `LogicalValues` preserving
        // `d_bindings || lim->bindings` (zero scans executed).
        const uint64_t d_tbl = AllocateTableIndex();
        std::vector<ColumnBinding> d_bindings =
            LogicalPlanNode::MakeSequentialBindings(d_tbl, corr_schema.size());

        std::vector<ColumnSchema> out_schema = corr_schema;
        out_schema.insert(out_schema.end(), lim->schema.begin(),
                          lim->schema.end());

        std::vector<ColumnBinding> out_bindings = d_bindings;
        out_bindings.insert(out_bindings.end(), lim->bindings.begin(),
                            lim->bindings.end());

        auto empty_vals = std::make_unique<LogicalValues>(
            std::move(out_schema),
            std::vector<std::vector<std::unique_ptr<BoundExpr>>>{},
            AllocateTableIndex(), std::move(out_bindings));
        return PushedPlan{std::move(empty_vals), std::move(d_bindings),
                          corr_schema};
      }

      // Unwrap optional `StripProjection -> LogicalSort` so `ORDER BY` on an
      // unprojected column remains available to `ROW_NUMBER()`.
      std::unique_ptr<LogicalProjection> strip_proj;
      std::vector<BoundOrderByItem> sort_items;
      std::unique_ptr<LogicalPlanNode> body = std::move(lim->children[0]);

      if (body->kind == LogicalPlanKind::PROJECTION &&
          !body->children.empty() &&
          body->children[0]->kind == LogicalPlanKind::SORT) {
        strip_proj = std::unique_ptr<LogicalProjection>(
            static_cast<LogicalProjection*>(body.release()));
        auto sort_node = std::unique_ptr<LogicalSort>(
            static_cast<LogicalSort*>(strip_proj->children[0].release()));
        sort_items = std::move(sort_node->order_by);
        body = std::move(sort_node->children[0]);
      } else if (body->kind == LogicalPlanKind::SORT) {
        auto sort_node = std::unique_ptr<LogicalSort>(
            static_cast<LogicalSort*>(body.release()));
        sort_items = std::move(sort_node->order_by);
        body = std::move(sort_node->children[0]);
      }

      PushedPlan pushed_body = PushDependentJoin(
          std::move(body), make_domain, corr, corr_schema, cte_domains);
      const OuterBindingMap cmap =
          BuildCorrMap(corr, pushed_body.d_bindings, pushed_body.d_schema);

      for (BoundOrderByItem& ob : sort_items) {
        RewriteOuterRefsInExpr(ob.expr, cmap, /*decrement_deeper=*/true);
      }

      std::vector<std::unique_ptr<BoundExpr>> part_by;
      std::vector<std::unique_ptr<BoundExpr>> win_part_by;
      part_by.reserve(pushed_body.d_bindings.size());
      win_part_by.reserve(pushed_body.d_bindings.size());
      for (size_t i = 0; i < pushed_body.d_bindings.size(); ++i) {
        part_by.push_back(std::make_unique<BoundColumnRefExpr>(
            pushed_body.d_bindings[i], pushed_body.d_schema[i].type,
            pushed_body.d_schema[i].name));
        win_part_by.push_back(std::make_unique<BoundColumnRefExpr>(
            pushed_body.d_bindings[i], pushed_body.d_schema[i].type,
            pushed_body.d_schema[i].name));
      }

      std::vector<BoundOrderByItem> win_ord_by;
      win_ord_by.reserve(sort_items.size());
      for (const BoundOrderByItem& ob : sort_items) {
        win_ord_by.push_back(BoundOrderByItem{
            ob.expr ? ob.expr->Clone() : nullptr, ob.is_desc, ob.nulls_first});
      }

      BoundWindowFrame rn_frame;
      rn_frame.mode = WindowFrameMode::RANGE;
      rn_frame.start.kind = WindowFrameBoundKind::UNBOUNDED_PRECEDING;
      rn_frame.end.kind = WindowFrameBoundKind::CURRENT_ROW;

      std::vector<std::unique_ptr<BoundWindowExpr>> win_exprs;
      win_exprs.push_back(std::make_unique<BoundWindowExpr>(
          WindowFuncKind::ROW_NUMBER, nullptr, LogicalType{TypeId::INT8},
          std::vector<std::unique_ptr<BoundExpr>>{}, false, nullptr,
          std::move(win_part_by), std::move(win_ord_by), std::move(rn_frame)));

      const uint64_t win_tbl = AllocateTableIndex();
      const ColumnBinding rn_binding{win_tbl, 0};

      auto win_node = std::make_unique<LogicalWindow>(
          std::move(part_by), std::move(sort_items), std::move(win_exprs),
          std::vector<ColumnSchema>{{"__rn", LogicalType{TypeId::INT8}}},
          std::move(pushed_body.plan), win_tbl);

      auto rn_filter_pred = std::make_unique<BoundBinaryExpr>(
          BinaryOp::LTE, LogicalType{TypeId::BOOLEAN},
          std::make_unique<BoundColumnRefExpr>(
              rn_binding, LogicalType{TypeId::INT8}, "__rn"),
          std::make_unique<BoundConstantExpr>(Value::MakeInt8(k)));

      auto filtered = std::make_unique<LogicalFilter>(std::move(rn_filter_pred),
                                                      std::move(win_node));

      // Strip `__rn` and re-apply `strip_proj` (if unwrapped) while preserving
      // `pushed_body.d_bindings || lim->bindings`.
      std::vector<std::unique_ptr<BoundExpr>> out_exprs;
      std::vector<ColumnSchema> out_schema;
      std::vector<ColumnBinding> out_bindings;

      if (strip_proj != nullptr) {
        const size_t total =
            pushed_body.d_bindings.size() + strip_proj->expressions.size();
        out_exprs.reserve(total);
        out_schema.reserve(total);
        out_bindings.reserve(total);

        for (size_t i = 0; i < pushed_body.d_bindings.size(); ++i) {
          out_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
              pushed_body.d_bindings[i], pushed_body.d_schema[i].type,
              pushed_body.d_schema[i].name));
          out_schema.push_back(pushed_body.d_schema[i]);
          out_bindings.push_back(pushed_body.d_bindings[i]);
        }
        for (size_t i = 0; i < strip_proj->expressions.size(); ++i) {
          RewriteOuterRefsInExpr(strip_proj->expressions[i], cmap,
                                 /*decrement_deeper=*/true);
          out_exprs.push_back(std::move(strip_proj->expressions[i]));
          out_schema.push_back(std::move(strip_proj->schema[i]));
          out_bindings.push_back(strip_proj->bindings[i]);
        }
      } else {
        const size_t total =
            pushed_body.d_bindings.size() + lim->bindings.size();
        out_exprs.reserve(total);
        out_schema.reserve(total);
        out_bindings.reserve(total);

        for (size_t i = 0; i < pushed_body.d_bindings.size(); ++i) {
          out_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
              pushed_body.d_bindings[i], pushed_body.d_schema[i].type,
              pushed_body.d_schema[i].name));
          out_schema.push_back(pushed_body.d_schema[i]);
          out_bindings.push_back(pushed_body.d_bindings[i]);
        }
        for (size_t i = 0; i < lim->bindings.size(); ++i) {
          out_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
              lim->bindings[i], lim->schema[i].type, lim->schema[i].name));
          out_schema.push_back(lim->schema[i]);
          out_bindings.push_back(lim->bindings[i]);
        }
      }

      auto final_proj = std::make_unique<LogicalProjection>(
          std::move(out_exprs), std::move(out_schema), std::move(filtered),
          AllocateTableIndex(), std::move(out_bindings));
      return PushedPlan{std::move(final_proj),
                        std::move(pushed_body.d_bindings),
                        std::move(pushed_body.d_schema)};
    }

    default:
      return PushedPlan{};
  }
}

// Pushes the domain relation `D` through `LogicalJoin`, pushing only into
// correlated side(s) and aligning domain columns with null-safe equality.
PushedPlan PushDependentJoinIntoJoin(
    std::unique_ptr<LogicalPlanNode> node, const DomainFactory& make_domain,
    const std::vector<ColumnBinding>& corr,
    const std::vector<ColumnSchema>& corr_schema,
    const CteDomainMap& cte_domains) {
  auto j =
      std::unique_ptr<LogicalJoin>(static_cast<LogicalJoin*>(node.release()));
  const std::vector<ColumnSchema> orig_schema = j->schema;
  const std::vector<ColumnBinding> orig_bindings = j->bindings;

  const bool left_corr =
      PlanHasOuterRefAtDepth(j->children[0].get(), 1) ||
      SubtreeUsesCteDomain(j->children[0].get(), cte_domains);
  const bool right_corr =
      PlanHasOuterRefAtDepth(j->children[1].get(), 1) ||
      SubtreeUsesCteDomain(j->children[1].get(), cte_domains);

  const JoinType jt = j->join_type;

  // For `LEFT`/`SEMI`/`ANTI`/`SINGLE`/`MARK`, left is the preserved side
  // so `D` MUST always be pushed into left (avoiding NULL-padded `d`).
  if (jt == JoinType::LEFT || jt == JoinType::SEMI || jt == JoinType::ANTI ||
      jt == JoinType::SINGLE || jt == JoinType::MARK) {
    PushedPlan l = PushDependentJoin(std::move(j->children[0]), make_domain,
                                     corr, corr_schema, cte_domains);
    const OuterBindingMap cmap = BuildCorrMap(corr, l.d_bindings, l.d_schema);
    RewriteOuterRefsInExpr(j->condition, cmap, /*decrement_deeper=*/true);
    RewriteOuterRefsInExpr(j->mark_test_expr, cmap,
                           /*decrement_deeper=*/true);

    std::unique_ptr<LogicalPlanNode> r_plan;
    bool need_strip_r_d = false;
    if (right_corr) {
      PushedPlan r = PushDependentJoin(std::move(j->children[1]), make_domain,
                                       corr, corr_schema, cte_domains);
      auto d_eq = BuildNotDistinctJoinCondition(l.d_bindings, l.d_schema,
                                                r.d_bindings, r.d_schema);
      j->condition =
          CombineTwoPredicates(std::move(d_eq), std::move(j->condition));
      r_plan = std::move(r.plan);
      need_strip_r_d = (jt == JoinType::LEFT || jt == JoinType::SINGLE);
    } else {
      DecrementOuterDepthsInPlan(j->children[1].get(), /*min_depth=*/2);
      r_plan = std::move(j->children[1]);
    }

    std::unique_ptr<LogicalPlanNode> out = std::make_unique<LogicalJoin>(
        jt, std::move(j->condition), std::move(l.plan), std::move(r_plan),
        j->mark_binding, std::move(j->mark_col_name),
        std::move(j->mark_test_expr), j->mark_null_aware);

    if (need_strip_r_d) {
      std::vector<ColumnSchema> keep_schema = l.d_schema;
      keep_schema.insert(keep_schema.end(), orig_schema.begin(),
                         orig_schema.end());
      std::vector<ColumnBinding> keep_bindings = l.d_bindings;
      keep_bindings.insert(keep_bindings.end(), orig_bindings.begin(),
                           orig_bindings.end());
      out = MakeSelectBindingsProjection(std::move(out), keep_schema,
                                         keep_bindings);
    }

    return PushedPlan{std::move(out), std::move(l.d_bindings),
                      std::move(l.d_schema)};
  }

  // For `RIGHT`, right is the preserved side so `D` MUST always be pushed
  // into right; reorder `d_R` to the front via thin projection.
  if (jt == JoinType::RIGHT) {
    PushedPlan r = PushDependentJoin(std::move(j->children[1]), make_domain,
                                     corr, corr_schema, cte_domains);
    const OuterBindingMap cmap = BuildCorrMap(corr, r.d_bindings, r.d_schema);
    RewriteOuterRefsInExpr(j->condition, cmap, /*decrement_deeper=*/true);

    std::unique_ptr<LogicalPlanNode> l_plan;
    if (left_corr) {
      PushedPlan l = PushDependentJoin(std::move(j->children[0]), make_domain,
                                       corr, corr_schema, cte_domains);
      auto d_eq = BuildNotDistinctJoinCondition(l.d_bindings, l.d_schema,
                                                r.d_bindings, r.d_schema);
      j->condition =
          CombineTwoPredicates(std::move(d_eq), std::move(j->condition));
      l_plan = std::move(l.plan);
    } else {
      DecrementOuterDepthsInPlan(j->children[0].get(), /*min_depth=*/2);
      l_plan = std::move(j->children[0]);
    }

    std::unique_ptr<LogicalPlanNode> joined =
        std::make_unique<LogicalJoin>(JoinType::RIGHT, std::move(j->condition),
                                      std::move(l_plan), std::move(r.plan));

    std::vector<ColumnSchema> keep_schema = r.d_schema;
    keep_schema.insert(keep_schema.end(), orig_schema.begin(),
                       orig_schema.end());
    std::vector<ColumnBinding> keep_bindings = r.d_bindings;
    keep_bindings.insert(keep_bindings.end(), orig_bindings.begin(),
                         orig_bindings.end());
    auto out = MakeSelectBindingsProjection(std::move(joined), keep_schema,
                                            keep_bindings);
    return PushedPlan{std::move(out), std::move(r.d_bindings),
                      std::move(r.d_schema)};
  }

  // `INNER` or `CROSS`:
  if (left_corr && !right_corr) {
    PushedPlan l = PushDependentJoin(std::move(j->children[0]), make_domain,
                                     corr, corr_schema, cte_domains);
    DecrementOuterDepthsInPlan(j->children[1].get(), /*min_depth=*/2);
    const OuterBindingMap cmap = BuildCorrMap(corr, l.d_bindings, l.d_schema);
    RewriteOuterRefsInExpr(j->condition, cmap, /*decrement_deeper=*/true);
    auto out = std::make_unique<LogicalJoin>(jt, std::move(j->condition),
                                             std::move(l.plan),
                                             std::move(j->children[1]));
    return PushedPlan{std::move(out), std::move(l.d_bindings),
                      std::move(l.d_schema)};
  }

  if (!left_corr && right_corr) {
    DecrementOuterDepthsInPlan(j->children[0].get(), /*min_depth=*/2);
    PushedPlan r = PushDependentJoin(std::move(j->children[1]), make_domain,
                                     corr, corr_schema, cte_domains);
    const OuterBindingMap cmap = BuildCorrMap(corr, r.d_bindings, r.d_schema);
    RewriteOuterRefsInExpr(j->condition, cmap, /*decrement_deeper=*/true);
    auto joined = std::make_unique<LogicalJoin>(jt, std::move(j->condition),
                                                std::move(j->children[0]),
                                                std::move(r.plan));

    // Move `d_R` to front `[d_R..., L..., R...]`.
    std::vector<ColumnSchema> keep_schema = r.d_schema;
    keep_schema.insert(keep_schema.end(), orig_schema.begin(),
                       orig_schema.end());
    std::vector<ColumnBinding> keep_bindings = r.d_bindings;
    keep_bindings.insert(keep_bindings.end(), orig_bindings.begin(),
                         orig_bindings.end());
    auto out = MakeSelectBindingsProjection(std::move(joined), keep_schema,
                                            keep_bindings);
    return PushedPlan{std::move(out), std::move(r.d_bindings),
                      std::move(r.d_schema)};
  }

  if (!left_corr && !right_corr) {
    // Correlation appears solely in `j->condition`; push `D` into left.
    PushedPlan l = PushDependentJoin(std::move(j->children[0]), make_domain,
                                     corr, corr_schema, cte_domains);
    DecrementOuterDepthsInPlan(j->children[1].get(), /*min_depth=*/2);
    const OuterBindingMap cmap = BuildCorrMap(corr, l.d_bindings, l.d_schema);
    RewriteOuterRefsInExpr(j->condition, cmap, /*decrement_deeper=*/true);
    auto out = std::make_unique<LogicalJoin>(jt, std::move(j->condition),
                                             std::move(l.plan),
                                             std::move(j->children[1]));
    return PushedPlan{std::move(out), std::move(l.d_bindings),
                      std::move(l.d_schema)};
  }

  // Both sides correlated: push `D` into both and equate `d_L` and `d_R`.
  PushedPlan l = PushDependentJoin(std::move(j->children[0]), make_domain, corr,
                                   corr_schema, cte_domains);
  PushedPlan r = PushDependentJoin(std::move(j->children[1]), make_domain, corr,
                                   corr_schema, cte_domains);
  const OuterBindingMap cmap = BuildCorrMap(corr, l.d_bindings, l.d_schema);
  RewriteOuterRefsInExpr(j->condition, cmap, /*decrement_deeper=*/true);
  auto d_eq = BuildNotDistinctJoinCondition(l.d_bindings, l.d_schema,
                                            r.d_bindings, r.d_schema);
  j->condition = CombineTwoPredicates(std::move(d_eq), std::move(j->condition));
  const JoinType out_jt = (jt == JoinType::CROSS) ? JoinType::INNER : jt;
  auto joined = std::make_unique<LogicalJoin>(
      out_jt, std::move(j->condition), std::move(l.plan), std::move(r.plan));

  std::vector<ColumnSchema> keep_schema = l.d_schema;
  keep_schema.insert(keep_schema.end(), orig_schema.begin(), orig_schema.end());
  std::vector<ColumnBinding> keep_bindings = l.d_bindings;
  keep_bindings.insert(keep_bindings.end(), orig_bindings.begin(),
                       orig_bindings.end());
  auto out = MakeSelectBindingsProjection(std::move(joined), keep_schema,
                                          keep_bindings);
  return PushedPlan{std::move(out), std::move(l.d_bindings),
                    std::move(l.d_schema)};
}

// Pushes the domain relation `D` through `LogicalUnion` and `LogicalSetOp`
// (`INTERSECT`/`EXCEPT`) by widening both branches with matching domain columns.
PushedPlan PushDependentJoinIntoSetOpOrUnion(
    std::unique_ptr<LogicalPlanNode> node, const DomainFactory& make_domain,
    const std::vector<ColumnBinding>& corr,
    const std::vector<ColumnSchema>& corr_schema,
    const CteDomainMap& cte_domains) {
  const bool is_union = (node->kind == LogicalPlanKind::UNION);
  const ast::SetOpKind set_op_kind =
      is_union ? ast::SetOpKind::UNION_ALL
               : static_cast<const LogicalSetOp&>(*node).op;
  std::vector<ColumnSchema> orig_schema = node->schema;
  std::vector<ColumnBinding> orig_bindings = node->bindings;

  PushedPlan l = PushDependentJoin(std::move(node->children[0]), make_domain,
                                   corr, corr_schema, cte_domains);
  PushedPlan r = PushDependentJoin(std::move(node->children[1]), make_domain,
                                   corr, corr_schema, cte_domains);

  std::vector<ColumnSchema> combined_schema = l.d_schema;
  combined_schema.insert(combined_schema.end(), orig_schema.begin(),
                         orig_schema.end());

  std::unique_ptr<LogicalPlanNode> combined;
  if (is_union) {
    combined =
        std::make_unique<LogicalUnion>(combined_schema, std::move(l.plan),
                                       std::move(r.plan), AllocateTableIndex());
  } else {
    combined = std::make_unique<LogicalSetOp>(
        set_op_kind, combined_schema, std::move(l.plan), std::move(r.plan),
        AllocateTableIndex());
  }

  // `LogicalUnion` / `LogicalSetOp` assign fresh sequential bindings;
  // preserve `orig_bindings` via a thin binding-preserving projection.
  const size_t d_count = l.d_schema.size();
  std::vector<ColumnBinding> new_d(
      combined->bindings.begin(),
      combined->bindings.begin() + static_cast<std::ptrdiff_t>(d_count));

  std::vector<std::unique_ptr<BoundExpr>> exprs;
  std::vector<ColumnBinding> out_bindings;
  exprs.reserve(combined->bindings.size());
  out_bindings.reserve(combined->bindings.size());
  for (size_t i = 0; i < combined->bindings.size(); ++i) {
    exprs.push_back(std::make_unique<BoundColumnRefExpr>(
        combined->bindings[i], combined->schema[i].type,
        combined->schema[i].name));
    out_bindings.push_back(i < d_count ? combined->bindings[i]
                                       : orig_bindings[i - d_count]);
  }

  auto out = std::make_unique<LogicalProjection>(
      std::move(exprs), std::move(combined_schema), std::move(combined),
      AllocateTableIndex(), std::move(out_bindings));
  return PushedPlan{std::move(out), std::move(new_d), std::move(l.d_schema)};
}

// Pushes the domain relation `D` through `LogicalCteAnchor`, widening the CTE
// producer when correlated and recording its domain schema in `cte_domains`.
PushedPlan PushDependentJoinIntoCteAnchor(
    std::unique_ptr<LogicalPlanNode> node, const DomainFactory& make_domain,
    const std::vector<ColumnBinding>& corr,
    const std::vector<ColumnSchema>& corr_schema,
    const CteDomainMap& cte_domains) {
  auto anc = std::unique_ptr<LogicalCteAnchor>(
      static_cast<LogicalCteAnchor*>(node.release()));
  const bool prod_corr =
      PlanHasOuterRefAtDepth(anc->children[0].get(), 1) ||
      SubtreeUsesCteDomain(anc->children[0].get(), cte_domains);

  if (prod_corr) {
    PushedPlan prod =
        PushDependentJoin(std::move(anc->children[0]), make_domain, corr,
                          corr_schema, cte_domains);
    CteDomainMap next_domains = cte_domains;
    next_domains.emplace(anc->cte_id, CteDomainInfo{prod.d_schema});

    PushedPlan cons =
        PushDependentJoin(std::move(anc->children[1]), make_domain, corr,
                          corr_schema, next_domains);
    auto out = std::make_unique<LogicalCteAnchor>(
        anc->cte_id, std::move(anc->cte_name), anc->is_recursive,
        std::move(prod.plan), std::move(cons.plan), anc->explicit_materialized);
    return PushedPlan{std::move(out), std::move(cons.d_bindings),
                      std::move(cons.d_schema)};
  }

  // Uncorrelated producer: keep producer unchanged (decrementing depth>=2)
  // and push `D` only into the correlated consumer.
  DecrementOuterDepthsInPlan(anc->children[0].get(), /*min_depth=*/2);
  PushedPlan cons = PushDependentJoin(std::move(anc->children[1]), make_domain,
                                      corr, corr_schema, cte_domains);
  auto out = std::make_unique<LogicalCteAnchor>(
      anc->cte_id, std::move(anc->cte_name), anc->is_recursive,
      std::move(anc->children[0]), std::move(cons.plan),
      anc->explicit_materialized);
  return PushedPlan{std::move(out), std::move(cons.d_bindings),
                    std::move(cons.d_schema)};
}

}  // namespace rocksql::optimizer_detail::decorr
