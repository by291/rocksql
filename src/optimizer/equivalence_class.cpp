// =============================================================================
// optimizer/equivalence_class.cpp — Column Equivalence Classes & Closure Pass
// =============================================================================
//
// Implements `EquivalenceClassSet` and Pass 5 (`ApplyEquivalenceClassesInPlan`).
//
// Key Soundness Invariants:
//   1. Exact `LogicalType` equality (`==` across `id`, `precision`, `scale`):
//      never merges across `BoundCastExpr` so `LowerJoinNode` retains HashJoin
//      eligibility and `TIMESTAMPTZ` casts remain timezone-safe.
//   2. Scope isolation: `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI`, `AGGREGATE`,
//      `DISTINCT`, `UNION`, `LIMIT`, `LOCK_ROWS`, and `SUBQUERY` boundaries
//      isolate `INNER`-region equivalence classes.
//   3. Contradiction safety:
//      - Contradiction inside a `WHERE` / `INNER` scope replaces that scope
//        with empty `LogicalValues` preserving schema and bindings.
//      - Contradiction inside an outer/semi/anti `ON` clause replaces ONLY
//        `join->condition` with `FALSE`, never discarding preserved rows.
//   4. Projection preservation: never rewrites `SELECT` projection lists
//      (preserving `-0.0::float8::text` vs `0::float8::text`).
// =============================================================================

#include "optimizer/equivalence_class.hpp"

#include <algorithm>
#include <memory>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "optimizer/expr_properties.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_internal.hpp"
#include "optimizer/value_domain.hpp"
#include "storage/key_codec.hpp"

namespace rocksql {
namespace {

std::string EncodeCanonicalAsc(const Value& v) {
  std::string out;
  KeyCodec::EncodeValueAsc(v, &out);
  return out;
}

bool SameExactLogicalType(LogicalType a, LogicalType b) noexcept {
  return a.id != TypeId::INVALID && a.id != TypeId::SQL_NULL && a == b;
}

using optimizer_detail::FlipComparisonOp;
using optimizer_detail::IsOrderableDomainType;
using optimizer_detail::ValueDomain;

// Builds a `ValueDomain` snapshot from `cls` for unified bound tightening,
// singleton pinning, and contradiction detection.
ValueDomain BuildDomainFromEcClass(const EquivalenceClass& cls) {
  ValueDomain dom;
  if (cls.has_contradiction) {
    dom.MarkContradicted();
  }
  for (const Value& c : cls.constants) {
    dom.AddEqual(c, /*tighten_bounds=*/false);
  }
  if (cls.lower_bound.has_value()) {
    dom.TightenLower(cls.lower_bound->value, cls.lower_bound->inclusive,
                     /*pin_singleton=*/false);
  }
  if (cls.upper_bound.has_value()) {
    dom.TightenUpper(cls.upper_bound->value, cls.upper_bound->inclusive,
                     /*pin_singleton=*/false);
  }
  return dom;
}

// Returns true iff a non-NULL value `val` satisfies a lower or upper bound.
bool ValueSatisfiesBound(const Value& val, bool is_lower,
                         const EcRangeBound& bound) noexcept {
  ValueDomain dom;
  if (is_lower) {
    dom.TightenLower(bound.value, bound.inclusive);
  } else {
    dom.TightenUpper(bound.value, bound.inclusive);
  }
  return dom.ValueSatisfiesBounds(val);
}

// Returns true iff an existing bound `existing` on the same side (`is_lower`)
// is at least as tight as `target` (implying `target` is redundant).
bool BoundImpliesTarget(const EcRangeBound& existing, bool is_lower,
                        const EcRangeBound& target) noexcept {
  ValueDomain dom;
  if (is_lower) {
    dom.TightenLower(existing.value, existing.inclusive);
    return dom.ImpliesComparison(
        target.inclusive ? BinaryOp::GTE : BinaryOp::GT, target.value);
  }

  dom.TightenUpper(existing.value, existing.inclusive);
  return dom.ImpliesComparison(
      target.inclusive ? BinaryOp::LTE : BinaryOp::LT, target.value);
}

// Builds `BoundBinaryExpr(op, BoundColumnRefExpr(binding), BoundConstantExpr(val))`.
std::unique_ptr<BoundExpr> MakeColCmpConstExpr(ColumnBinding binding,
                                               LogicalType type,
                                               const std::string& name,
                                               BinaryOp op,
                                               const Value& constant) {
  return std::make_unique<BoundBinaryExpr>(
      op, LogicalType{TypeId::BOOLEAN},
      std::make_unique<BoundColumnRefExpr>(binding, type, name),
      std::make_unique<BoundConstantExpr>(constant));
}

std::unique_ptr<BoundExpr> MakeColEqConstExpr(ColumnBinding binding,
                                              LogicalType type,
                                              const std::string& name,
                                              const Value& constant) {
  return MakeColCmpConstExpr(binding, type, name, BinaryOp::EQ, constant);
}

// Collects all direct `col = <non-null constant>`, `col_a = col_b`, and
// `col {<, <=, >, >=} <non-null constant>` constraints from top-level
// `LogicalFilter` chains sitting directly on `node` (without crossing join /
// aggregate / limit / union / subquery barriers).
void CollectTopFilterConstraints(const LogicalPlanNode* node,
                                 EquivalenceClassSet* ec) {
  while (node != nullptr && node->kind == LogicalPlanKind::FILTER) {
    const auto& filter = static_cast<const LogicalFilter&>(*node);
    if (filter.predicate != nullptr) {
      std::vector<const BoundExpr*> conjuncts;
      CollectAndConjunctViews(filter.predicate.get(), &conjuncts);
      for (const BoundExpr* c : conjuncts) {
        if (c != nullptr) {
          (void)ec->AddPredicateConstraint(*c);
        }
      }
    }
    node = filter.children.empty() ? nullptr : filter.children[0].get();
  }
}

using CteProducerMap = ankerl::unordered_dense::map<uint64_t, const LogicalPlanNode*>;

// Checks whether `node`'s top-level `LogicalFilter` chain already enforces an
// equality or range bound that implies `(is_lower ? >= / > : <= / <) target`.
bool TopFiltersAlreadyGuaranteeColBound(const LogicalPlanNode* node,
                                        ColumnBinding binding,
                                        LogicalType col_type, bool is_lower,
                                        const EcRangeBound& target) {
  while (node != nullptr && node->kind == LogicalPlanKind::FILTER) {
    const auto& filter = static_cast<const LogicalFilter&>(*node);
    if (filter.predicate != nullptr) {
      std::vector<const BoundExpr*> conjuncts;
      CollectAndConjunctViews(filter.predicate.get(), &conjuncts);
      for (const BoundExpr* c : conjuncts) {
        if (c == nullptr || c->kind != BoundExprKind::BINARY) {
          continue;
        }
        const auto& bin = static_cast<const BoundBinaryExpr&>(*c);
        if (bin.left == nullptr || bin.right == nullptr) {
          continue;
        }

        const BoundColumnRefExpr* col_ref = nullptr;
        const BoundConstantExpr* const_expr = nullptr;
        BinaryOp eff_op = bin.op;

        if (bin.left->kind == BoundExprKind::COLUMN_REF &&
            bin.right->kind == BoundExprKind::CONSTANT) {
          col_ref = static_cast<const BoundColumnRefExpr*>(bin.left.get());
          const_expr = static_cast<const BoundConstantExpr*>(bin.right.get());
        } else if (bin.right->kind == BoundExprKind::COLUMN_REF &&
                   bin.left->kind == BoundExprKind::CONSTANT) {
          col_ref = static_cast<const BoundColumnRefExpr*>(bin.right.get());
          const_expr = static_cast<const BoundConstantExpr*>(bin.left.get());
          eff_op = FlipComparisonOp(bin.op);
        }

        if (col_ref == nullptr || const_expr == nullptr ||
            col_ref->binding != binding || const_expr->value.IsNull() ||
            !SameExactLogicalType(col_ref->return_type, col_type) ||
            !SameExactLogicalType(col_type, const_expr->value.Type())) {
          continue;
        }

        if (eff_op == BinaryOp::EQ) {
          if (ValueSatisfiesBound(const_expr->value, is_lower, target)) {
            return true;
          }
          continue;
        }

        if (is_lower &&
            (eff_op == BinaryOp::GT || eff_op == BinaryOp::GTE)) {
          const EcRangeBound cur{const_expr->value, eff_op == BinaryOp::GTE};
          if (BoundImpliesTarget(cur, /*is_lower=*/true, target)) {
            return true;
          }
        } else if (!is_lower &&
                   (eff_op == BinaryOp::LT || eff_op == BinaryOp::LTE)) {
          const EcRangeBound cur{const_expr->value, eff_op == BinaryOp::LTE};
          if (BoundImpliesTarget(cur, /*is_lower=*/false, target)) {
            return true;
          }
        }
      }
    }
    node = filter.children.empty() ? nullptr : filter.children[0].get();
  }
  return false;
}

// Checks whether `node`'s top-level `LogicalFilter` chain already contains an
// exact direct `binding = constant` equality so we never attach duplicates.
bool TopFiltersAlreadyHaveColEqConst(const LogicalPlanNode* node,
                                     ColumnBinding binding,
                                     const Value& constant) {
  const std::string target_enc = EncodeCanonicalAsc(constant);

  while (node != nullptr && node->kind == LogicalPlanKind::FILTER) {
    const auto& filter = static_cast<const LogicalFilter&>(*node);
    if (filter.predicate != nullptr) {
      std::vector<const BoundExpr*> conjuncts;
      CollectAndConjunctViews(filter.predicate.get(), &conjuncts);
      for (const BoundExpr* c : conjuncts) {
        if (c == nullptr || c->kind != BoundExprKind::BINARY) {
          continue;
        }
        const auto& bin = static_cast<const BoundBinaryExpr&>(*c);
        if (bin.op != BinaryOp::EQ || bin.left == nullptr ||
            bin.right == nullptr) {
          continue;
        }

        const BoundColumnRefExpr* col_ref = nullptr;
        const BoundConstantExpr* const_expr = nullptr;
        if (bin.left->kind == BoundExprKind::COLUMN_REF &&
            bin.right->kind == BoundExprKind::CONSTANT) {
          col_ref = static_cast<const BoundColumnRefExpr*>(bin.left.get());
          const_expr = static_cast<const BoundConstantExpr*>(bin.right.get());
        } else if (bin.right->kind == BoundExprKind::COLUMN_REF &&
                   bin.left->kind == BoundExprKind::CONSTANT) {
          col_ref = static_cast<const BoundColumnRefExpr*>(bin.right.get());
          const_expr = static_cast<const BoundConstantExpr*>(bin.left.get());
        }

        if (col_ref != nullptr && const_expr != nullptr &&
            col_ref->binding == binding && !const_expr->value.IsNull() &&
            SameExactLogicalType(col_ref->return_type,
                                 const_expr->value.Type()) &&
            SameExactLogicalType(col_ref->return_type, constant.Type()) &&
            EncodeCanonicalAsc(const_expr->value) == target_enc) {
          return true;
        }
      }
    }
    node = filter.children.empty() ? nullptr : filter.children[0].get();
  }
  return false;
}

bool BindingsContain(const std::vector<ColumnBinding>& bindings,
                     ColumnBinding target) noexcept {
  for (const ColumnBinding& b : bindings) {
    if (b == target) {
      return true;
    }
  }
  return false;
}

// Checks whether `node` (or any transparent SPJ / Subquery / Projection /
// Window / Sort / Distinct / CTE_ANCHOR subtree beneath it) already enforces
// a conjunct structurally equal to `target`.
// Returns true iff `expr` contains a potentially faulting expression,
// `VOLATILE` scalar function, or `BoundSubqueryExpr`, meaning EC contradiction
// folding must NOT silently drop it.
bool ExprContainsUnsafeForEcFold(const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return false;
  }

  const uint32_t props = optimizer_detail::ComputeExprProperties(expr);
  return optimizer_detail::HasAnyExprProp(
      props, optimizer_detail::kExprPropVolatile |
                 optimizer_detail::kExprPropSubquery |
                 optimizer_detail::kExprPropMayFaultCore |
                 optimizer_detail::kExprPropParam);
}

bool TopFiltersHaveUnsafePredicates(const LogicalPlanNode* node) noexcept {
  while (node != nullptr && node->kind == LogicalPlanKind::FILTER) {
    const auto& filter = static_cast<const LogicalFilter&>(*node);
    if (ExprContainsUnsafeForEcFold(filter.predicate.get())) {
      return true;
    }
    node = filter.children.empty() ? nullptr : filter.children[0].get();
  }
  return false;
}

bool InnerRegionHasUnsafePredicates(const LogicalPlanNode* node) noexcept {
  if (node == nullptr) {
    return false;
  }
  if (node->kind == LogicalPlanKind::FILTER) {
    if (TopFiltersHaveUnsafePredicates(node)) {
      return true;
    }
    const LogicalPlanNode* cur = node;
    while (cur != nullptr && cur->kind == LogicalPlanKind::FILTER) {
      cur = cur->children.empty() ? nullptr : cur->children[0].get();
    }
    return InnerRegionHasUnsafePredicates(cur);
  }
  if (node->kind == LogicalPlanKind::JOIN) {
    const auto& j = static_cast<const LogicalJoin&>(*node);
    if (j.join_type == JoinType::INNER || j.join_type == JoinType::CROSS) {
      if (ExprContainsUnsafeForEcFold(j.condition.get())) {
        return true;
      }
      if (j.children.size() >= 2) {
        return InnerRegionHasUnsafePredicates(j.children[0].get()) ||
               InnerRegionHasUnsafePredicates(j.children[1].get());
      }
    }
  }
  return false;
}

// Computes the intersection of `group_by` indices active in every grouping set
// of `agg` (used by `SubtreeAlreadyGuarantees*` to verify pushed grouping-key
// filters).
ankerl::unordered_dense::set<size_t> CommonAggregateGroupByIndices(
    const LogicalAggregate& agg) {
  ankerl::unordered_dense::set<size_t> common;
  if (agg.grouping_sets.empty()) {
    for (size_t i = 0; i < agg.group_by.size(); ++i) {
      common.insert(i);
    }
    return common;
  }
  common.insert(agg.grouping_sets[0].begin(), agg.grouping_sets[0].end());
  for (size_t s = 1; s < agg.grouping_sets.size(); ++s) {
    ankerl::unordered_dense::set<size_t> cur(agg.grouping_sets[s].begin(),
                                   agg.grouping_sets[s].end());
    for (auto it = common.begin(); it != common.end();) {
      if (!cur.contains(*it)) {
        it = common.erase(it);
      } else {
        ++it;
      }
    }
  }
  return common;
}

// Checks whether `node` (or any transparent SPJ / Subquery / Projection /
// Window / Sort / Distinct / Union / SetOp / Aggregate / CTE_ANCHOR / CTE_SCAN
// subtree beneath it) already enforces a conjunct structurally equal to `target`.
bool SubtreeAlreadyHasExprConjunct(
    const LogicalPlanNode* node, const BoundExpr& target,
    const CteProducerMap* cte_producers = nullptr) {
  if (node == nullptr) {
    return false;
  }

  switch (node->kind) {
    case LogicalPlanKind::FILTER: {
      const auto& filter = static_cast<const LogicalFilter&>(*node);
      if (filter.predicate != nullptr) {
        std::vector<const BoundExpr*> conjuncts;
        CollectAndConjunctViews(filter.predicate.get(), &conjuncts);
        for (const BoundExpr* c : conjuncts) {
          if (c != nullptr && BoundExprEquals(*c, target)) {
            return true;
          }
        }
      }
      return !filter.children.empty() &&
             SubtreeAlreadyHasExprConjunct(filter.children[0].get(), target,
                                           cte_producers);
    }

    case LogicalPlanKind::SORT:
    case LogicalPlanKind::DISTINCT:
    case LogicalPlanKind::WINDOW:
    case LogicalPlanKind::PARTITIONED_TOP_N:
      return !node->children.empty() &&
             SubtreeAlreadyHasExprConjunct(node->children[0].get(), target,
                                           cte_producers);

    case LogicalPlanKind::CTE_ANCHOR: {
      if (node->children.size() < 2) {
        return false;
      }
      const auto& anc = static_cast<const LogicalCteAnchor&>(*node);
      CteProducerMap local_prods;
      if (cte_producers != nullptr) {
        local_prods = *cte_producers;
      }
      if (anc.children[0] != nullptr) {
        local_prods[anc.cte_id] = anc.children[0].get();
      }
      return SubtreeAlreadyHasExprConjunct(anc.children[1].get(), target,
                                           &local_prods);
    }

    case LogicalPlanKind::CTE_SCAN: {
      if (cte_producers == nullptr) {
        return false;
      }
      const auto& scan = static_cast<const LogicalCteScan&>(*node);
      const auto it = cte_producers->find(scan.cte_id);
      if (it == cte_producers->end() || it->second == nullptr) {
        return false;
      }
      const LogicalPlanNode& prod = *it->second;
      if (scan.bindings.size() != prod.bindings.size() ||
          prod.schema.size() != prod.bindings.size()) {
        return false;
      }
      std::vector<std::unique_ptr<BoundExpr>> prod_refs;
      prod_refs.reserve(prod.bindings.size());
      ankerl::unordered_dense::map<ColumnBinding, const BoundExpr*> remap;
      remap.reserve(scan.bindings.size());
      for (size_t i = 0; i < scan.bindings.size(); ++i) {
        prod_refs.push_back(std::make_unique<BoundColumnRefExpr>(
            prod.bindings[i], prod.schema[i].type, prod.schema[i].name));
        remap.emplace(scan.bindings[i], prod_refs.back().get());
      }
      auto remapped = optimizer_detail::SubstituteColumnBindings(
          target.Clone(), remap);
      return remapped != nullptr &&
             SubtreeAlreadyHasExprConjunct(&prod, *remapped, cte_producers);
    }

    case LogicalPlanKind::SUBQUERY: {
      if (node->children.empty() || node->children[0] == nullptr) {
        return false;
      }
      const LogicalPlanNode& child = *node->children[0];
      if (node->bindings.size() != child.bindings.size() ||
          child.schema.size() != child.bindings.size()) {
        return false;
      }
      std::vector<std::unique_ptr<BoundExpr>> inner_refs;
      inner_refs.reserve(child.bindings.size());
      ankerl::unordered_dense::map<ColumnBinding, const BoundExpr*> sub_map;
      sub_map.reserve(node->bindings.size());
      for (size_t i = 0; i < node->bindings.size(); ++i) {
        inner_refs.push_back(std::make_unique<BoundColumnRefExpr>(
            child.bindings[i], child.schema[i].type, child.schema[i].name));
        sub_map.emplace(node->bindings[i], inner_refs.back().get());
      }
      auto remapped = optimizer_detail::SubstituteColumnBindings(
          target.Clone(), sub_map);
      return remapped != nullptr &&
             SubtreeAlreadyHasExprConjunct(&child, *remapped, cte_producers);
    }

    case LogicalPlanKind::PROJECTION: {
      const auto& proj = static_cast<const LogicalProjection&>(*node);
      if (proj.children.empty() || proj.children[0] == nullptr) {
        return false;
      }
      ankerl::unordered_dense::map<ColumnBinding, const BoundExpr*> proj_map;
      proj_map.reserve(proj.bindings.size());
      for (size_t i = 0;
           i < proj.bindings.size() && i < proj.expressions.size(); ++i) {
        proj_map.emplace(proj.bindings[i], proj.expressions[i].get());
      }
      auto folded = FoldConstantExpr(
          optimizer_detail::SubstituteColumnBindings(target.Clone(), proj_map));
      if (folded == nullptr) {
        return false;
      }
      if (folded->kind == BoundExprKind::CONSTANT) {
        const Value& v = static_cast<const BoundConstantExpr&>(*folded).value;
        if (!v.IsNull() && v.Type().id == TypeId::BOOLEAN && v.GetBool()) {
          return true;
        }
      }
      return SubtreeAlreadyHasExprConjunct(proj.children[0].get(), *folded,
                                           cte_producers);
    }

    case LogicalPlanKind::UNION: {
      if (node->children.empty()) {
        return false;
      }
      for (const auto& ch : node->children) {
        if (ch == nullptr || ch->bindings.size() != node->bindings.size() ||
            ch->schema.size() != ch->bindings.size()) {
          return false;
        }
        std::vector<std::unique_ptr<BoundExpr>> ch_refs;
        ch_refs.reserve(ch->bindings.size());
        ankerl::unordered_dense::map<ColumnBinding, const BoundExpr*> remap;
        remap.reserve(node->bindings.size());
        for (size_t i = 0; i < node->bindings.size(); ++i) {
          ch_refs.push_back(std::make_unique<BoundColumnRefExpr>(
              ch->bindings[i], ch->schema[i].type, ch->schema[i].name));
          remap.emplace(node->bindings[i], ch_refs.back().get());
        }
        auto remapped = optimizer_detail::SubstituteColumnBindings(
            target.Clone(), remap);
        if (remapped == nullptr ||
            !SubtreeAlreadyHasExprConjunct(ch.get(), *remapped,
                                           cte_producers)) {
          return false;
        }
      }
      return true;
    }

    case LogicalPlanKind::SET_OP: {
      const auto& so = static_cast<const LogicalSetOp&>(*node);
      if (so.children.size() < 2 || so.children[0] == nullptr ||
          so.children[1] == nullptr) {
        return false;
      }
      auto check_branch = [&](const LogicalPlanNode* ch) {
        if (ch == nullptr || ch->bindings.size() != so.bindings.size() ||
            ch->schema.size() != ch->bindings.size()) {
          return false;
        }
        std::vector<std::unique_ptr<BoundExpr>> ch_refs;
        ch_refs.reserve(ch->bindings.size());
        ankerl::unordered_dense::map<ColumnBinding, const BoundExpr*> remap;
        remap.reserve(so.bindings.size());
        for (size_t i = 0; i < so.bindings.size(); ++i) {
          ch_refs.push_back(std::make_unique<BoundColumnRefExpr>(
              ch->bindings[i], ch->schema[i].type, ch->schema[i].name));
          remap.emplace(so.bindings[i], ch_refs.back().get());
        }
        auto remapped = optimizer_detail::SubstituteColumnBindings(
            target.Clone(), remap);
        return remapped != nullptr &&
               SubtreeAlreadyHasExprConjunct(ch, *remapped, cte_producers);
      };
      if (so.op == ast::SetOpKind::EXCEPT || so.op == ast::SetOpKind::EXCEPT_ALL) {
        return check_branch(so.children[0].get());
      }
      return check_branch(so.children[0].get()) ||
             check_branch(so.children[1].get());
    }

    case LogicalPlanKind::AGGREGATE: {
      const auto& agg = static_cast<const LogicalAggregate&>(*node);
      if (agg.children.empty() || agg.children[0] == nullptr) {
        return false;
      }
      const auto common_gb = CommonAggregateGroupByIndices(agg);
      ankerl::unordered_dense::map<ColumnBinding, const BoundExpr*> gb_map;
      for (size_t idx : common_gb) {
        if (idx < agg.bindings.size() && idx < agg.group_by.size() &&
            agg.group_by[idx] != nullptr) {
          gb_map.emplace(agg.bindings[idx], agg.group_by[idx].get());
        }
      }
      ankerl::unordered_dense::set<ColumnBinding> refs;
      CollectReferencedBindings(&target, &refs);
      if (refs.empty()) {
        return false;
      }
      for (const ColumnBinding& b : refs) {
        if (!gb_map.contains(b)) {
          return false;
        }
      }
      auto remapped = FoldConstantExpr(
          optimizer_detail::SubstituteColumnBindings(target.Clone(), gb_map));
      return remapped != nullptr &&
             SubtreeAlreadyHasExprConjunct(agg.children[0].get(), *remapped,
                                           cte_producers);
    }

    case LogicalPlanKind::JOIN: {
      const auto& j = static_cast<const LogicalJoin&>(*node);
      if (j.children.size() < 2) {
        return false;
      }
      if (j.join_type == JoinType::INNER || j.join_type == JoinType::CROSS) {
        return SubtreeAlreadyHasExprConjunct(j.children[0].get(), target,
                                             cte_producers) ||
               SubtreeAlreadyHasExprConjunct(j.children[1].get(), target,
                                             cte_producers);
      }
      if (j.join_type == JoinType::LEFT || j.join_type == JoinType::SEMI ||
          j.join_type == JoinType::ANTI || j.join_type == JoinType::MARK ||
          j.join_type == JoinType::SINGLE) {
        return SubtreeAlreadyHasExprConjunct(j.children[0].get(), target,
                                             cte_producers);
      }
      if (j.join_type == JoinType::RIGHT) {
        return SubtreeAlreadyHasExprConjunct(j.children[1].get(), target,
                                             cte_producers);
      }
      return false;
    }

    default:
      return false;
  }
}

// Recursively verifies whether `node` already enforces `binding = constant`
// (including through pushed-down filters inside transparent `JOIN`, `SUBQUERY`,
// `PROJECTION`, `WINDOW`, `SORT`, `DISTINCT`, `CTE_ANCHOR`, and producer
// subtrees behind `CTE_SCAN`), so repeated Stage 2 rewrite iterations never
// duplicate derived constant filters or re-attach hoisted CTE filters.
bool SubtreeAlreadyGuaranteesColEqConst(
    const LogicalPlanNode* node, ColumnBinding binding, LogicalType col_type,
    const Value& constant, const CteProducerMap* cte_producers = nullptr) {
  if (node == nullptr) {
    return false;
  }

  if (TopFiltersAlreadyHaveColEqConst(node, binding, constant)) {
    return true;
  }

  switch (node->kind) {
    case LogicalPlanKind::FILTER:
      return !node->children.empty() &&
             SubtreeAlreadyGuaranteesColEqConst(node->children[0].get(),
                                                binding, col_type, constant,
                                                cte_producers);

    case LogicalPlanKind::SORT:
    case LogicalPlanKind::DISTINCT:
    case LogicalPlanKind::WINDOW:
    case LogicalPlanKind::PARTITIONED_TOP_N:
      return !node->children.empty() &&
             SubtreeAlreadyGuaranteesColEqConst(node->children[0].get(),
                                                binding, col_type, constant,
                                                cte_producers);

    case LogicalPlanKind::CTE_ANCHOR: {
      if (node->children.size() < 2) {
        return false;
      }
      const auto& anc = static_cast<const LogicalCteAnchor&>(*node);
      CteProducerMap local_prods;
      if (cte_producers != nullptr) {
        local_prods = *cte_producers;
      }
      if (anc.children[0] != nullptr) {
        local_prods[anc.cte_id] = anc.children[0].get();
      }
      return SubtreeAlreadyGuaranteesColEqConst(anc.children[1].get(), binding,
                                                col_type, constant,
                                                &local_prods);
    }

    case LogicalPlanKind::CTE_SCAN: {
      if (cte_producers == nullptr) {
        return false;
      }
      const auto& scan = static_cast<const LogicalCteScan&>(*node);
      const auto it = cte_producers->find(scan.cte_id);
      if (it == cte_producers->end() || it->second == nullptr) {
        return false;
      }
      const LogicalPlanNode* prod = it->second;
      for (size_t i = 0; i < scan.bindings.size() && i < prod->bindings.size() &&
                         i < prod->schema.size();
           ++i) {
        if (scan.bindings[i] == binding &&
            SameExactLogicalType(prod->schema[i].type, col_type)) {
          return SubtreeAlreadyGuaranteesColEqConst(
              prod, prod->bindings[i], col_type, constant, cte_producers);
        }
      }
      return false;
    }

    case LogicalPlanKind::SUBQUERY: {
      if (node->children.empty() || node->children[0] == nullptr) {
        return false;
      }
      const LogicalPlanNode& child = *node->children[0];
      for (size_t i = 0; i < node->bindings.size() && i < child.bindings.size();
           ++i) {
        if (node->bindings[i] == binding) {
          return SubtreeAlreadyGuaranteesColEqConst(
              &child, child.bindings[i], col_type, constant, cte_producers);
        }
      }
      return false;
    }

    case LogicalPlanKind::PROJECTION: {
      const auto& proj = static_cast<const LogicalProjection&>(*node);
      if (proj.children.empty() || proj.children[0] == nullptr) {
        return false;
      }
      for (size_t i = 0;
           i < proj.bindings.size() && i < proj.expressions.size(); ++i) {
        if (proj.bindings[i] != binding) {
          continue;
        }
        const BoundExpr* expr = proj.expressions[i].get();
        if (expr == nullptr) {
          return false;
        }
        if (expr->kind == BoundExprKind::COLUMN_REF) {
          const auto& ref = static_cast<const BoundColumnRefExpr&>(*expr);
          if (ref.binding.IsValid() &&
              SameExactLogicalType(ref.return_type, col_type)) {
            return SubtreeAlreadyGuaranteesColEqConst(
                proj.children[0].get(), ref.binding, col_type, constant,
                cte_producers);
          }
        }
        if (expr->kind == BoundExprKind::CONSTANT) {
          const Value& v = static_cast<const BoundConstantExpr&>(*expr).value;
          if (!v.IsNull() && SameExactLogicalType(v.Type(), constant.Type()) &&
              EncodeCanonicalAsc(v) == EncodeCanonicalAsc(constant)) {
            return true;
          }
          return false;
        }
        auto eq_expr = FoldConstantExpr(std::make_unique<BoundBinaryExpr>(
            BinaryOp::EQ, LogicalType{TypeId::BOOLEAN}, expr->Clone(),
            std::make_unique<BoundConstantExpr>(constant)));
        if (eq_expr == nullptr) {
          return false;
        }
        if (eq_expr->kind == BoundExprKind::CONSTANT) {
          const Value& v = static_cast<const BoundConstantExpr&>(*eq_expr).value;
          if (!v.IsNull() && v.Type().id == TypeId::BOOLEAN && v.GetBool()) {
            return true;
          }
        }
        return SubtreeAlreadyHasExprConjunct(proj.children[0].get(), *eq_expr,
                                             cte_producers);
      }
      return false;
    }

    case LogicalPlanKind::UNION: {
      if (node->children.empty()) {
        return false;
      }
      for (size_t i = 0; i < node->bindings.size(); ++i) {
        if (node->bindings[i] != binding) {
          continue;
        }
        for (const auto& ch : node->children) {
          if (ch == nullptr || i >= ch->bindings.size() ||
              i >= ch->schema.size() ||
              !SameExactLogicalType(ch->schema[i].type, col_type) ||
              !SubtreeAlreadyGuaranteesColEqConst(
                  ch.get(), ch->bindings[i], col_type, constant,
                  cte_producers)) {
            return false;
          }
        }
        return true;
      }
      return false;
    }

    case LogicalPlanKind::SET_OP: {
      const auto& so = static_cast<const LogicalSetOp&>(*node);
      if (so.children.size() < 2 || so.children[0] == nullptr ||
          so.children[1] == nullptr) {
        return false;
      }
      for (size_t i = 0; i < so.bindings.size(); ++i) {
        if (so.bindings[i] != binding) {
          continue;
        }
        auto check_branch = [&](const LogicalPlanNode* ch) {
          return ch != nullptr && i < ch->bindings.size() &&
                 i < ch->schema.size() &&
                 SameExactLogicalType(ch->schema[i].type, col_type) &&
                 SubtreeAlreadyGuaranteesColEqConst(
                     ch, ch->bindings[i], col_type, constant, cte_producers);
        };
        if (so.op == ast::SetOpKind::EXCEPT || so.op == ast::SetOpKind::EXCEPT_ALL) {
          return check_branch(so.children[0].get());
        }
        return check_branch(so.children[0].get()) ||
               check_branch(so.children[1].get());
      }
      return false;
    }

    case LogicalPlanKind::AGGREGATE: {
      const auto& agg = static_cast<const LogicalAggregate&>(*node);
      if (agg.children.empty() || agg.children[0] == nullptr) {
        return false;
      }
      const auto common_gb = CommonAggregateGroupByIndices(agg);
      for (size_t idx : common_gb) {
        if (idx >= agg.bindings.size() || idx >= agg.group_by.size() ||
            agg.bindings[idx] != binding || agg.group_by[idx] == nullptr) {
          continue;
        }
        const BoundExpr* expr = agg.group_by[idx].get();
        if (expr->kind == BoundExprKind::COLUMN_REF) {
          const auto& ref = static_cast<const BoundColumnRefExpr&>(*expr);
          if (ref.binding.IsValid() &&
              SameExactLogicalType(ref.return_type, col_type)) {
            return SubtreeAlreadyGuaranteesColEqConst(
                agg.children[0].get(), ref.binding, col_type, constant,
                cte_producers);
          }
        }
        auto eq_expr = FoldConstantExpr(std::make_unique<BoundBinaryExpr>(
            BinaryOp::EQ, LogicalType{TypeId::BOOLEAN}, expr->Clone(),
            std::make_unique<BoundConstantExpr>(constant)));
        return eq_expr != nullptr &&
               SubtreeAlreadyHasExprConjunct(agg.children[0].get(), *eq_expr,
                                             cte_producers);
      }
      return false;
    }

    case LogicalPlanKind::JOIN: {
      const auto& j = static_cast<const LogicalJoin&>(*node);
      if (j.children.size() < 2) {
        return false;
      }
      if (j.join_type == JoinType::INNER || j.join_type == JoinType::CROSS) {
        if (j.children[0] != nullptr &&
            BindingsContain(j.children[0]->bindings, binding)) {
          return SubtreeAlreadyGuaranteesColEqConst(
              j.children[0].get(), binding, col_type, constant, cte_producers);
        }
        if (j.children[1] != nullptr &&
            BindingsContain(j.children[1]->bindings, binding)) {
          return SubtreeAlreadyGuaranteesColEqConst(
              j.children[1].get(), binding, col_type, constant, cte_producers);
        }
        return false;
      }
      if (j.join_type == JoinType::LEFT || j.join_type == JoinType::SEMI ||
          j.join_type == JoinType::ANTI || j.join_type == JoinType::MARK ||
          j.join_type == JoinType::SINGLE) {
        return j.children[0] != nullptr &&
               BindingsContain(j.children[0]->bindings, binding) &&
               SubtreeAlreadyGuaranteesColEqConst(j.children[0].get(), binding,
                                                  col_type, constant,
                                                  cte_producers);
      }
      if (j.join_type == JoinType::RIGHT) {
        return j.children[1] != nullptr &&
               BindingsContain(j.children[1]->bindings, binding) &&
               SubtreeAlreadyGuaranteesColEqConst(j.children[1].get(), binding,
                                                  col_type, constant,
                                                  cte_producers);
      }
      return false;
    }

    default:
      return false;
  }
}

// Recursively verifies whether `node` already enforces a range bound (or
// constant equality) at least as tight as `target` on `binding`, penetrating
// `CTE_SCAN` into `cte_producers` so hoisted CTE filters are never duplicated.
bool SubtreeAlreadyGuaranteesColBound(
    const LogicalPlanNode* node, ColumnBinding binding, LogicalType col_type,
    bool is_lower, const EcRangeBound& target,
    const CteProducerMap* cte_producers = nullptr) {
  if (node == nullptr) {
    return false;
  }

  if (TopFiltersAlreadyGuaranteeColBound(node, binding, col_type, is_lower,
                                         target)) {
    return true;
  }

  switch (node->kind) {
    case LogicalPlanKind::FILTER:
    case LogicalPlanKind::SORT:
    case LogicalPlanKind::DISTINCT:
    case LogicalPlanKind::WINDOW:
    case LogicalPlanKind::PARTITIONED_TOP_N:
      return !node->children.empty() &&
             SubtreeAlreadyGuaranteesColBound(node->children[0].get(), binding,
                                              col_type, is_lower, target,
                                              cte_producers);

    case LogicalPlanKind::CTE_ANCHOR: {
      if (node->children.size() < 2) {
        return false;
      }
      const auto& anc = static_cast<const LogicalCteAnchor&>(*node);
      CteProducerMap local_prods;
      if (cte_producers != nullptr) {
        local_prods = *cte_producers;
      }
      if (anc.children[0] != nullptr) {
        local_prods[anc.cte_id] = anc.children[0].get();
      }
      return SubtreeAlreadyGuaranteesColBound(anc.children[1].get(), binding,
                                              col_type, is_lower, target,
                                              &local_prods);
    }

    case LogicalPlanKind::CTE_SCAN: {
      if (cte_producers == nullptr) {
        return false;
      }
      const auto& scan = static_cast<const LogicalCteScan&>(*node);
      const auto it = cte_producers->find(scan.cte_id);
      if (it == cte_producers->end() || it->second == nullptr) {
        return false;
      }
      const LogicalPlanNode* prod = it->second;
      for (size_t i = 0; i < scan.bindings.size() && i < prod->bindings.size() &&
                         i < prod->schema.size();
           ++i) {
        if (scan.bindings[i] == binding &&
            SameExactLogicalType(prod->schema[i].type, col_type)) {
          return SubtreeAlreadyGuaranteesColBound(
              prod, prod->bindings[i], col_type, is_lower, target,
              cte_producers);
        }
      }
      return false;
    }

    case LogicalPlanKind::SUBQUERY: {
      if (node->children.empty() || node->children[0] == nullptr) {
        return false;
      }
      const LogicalPlanNode& child = *node->children[0];
      for (size_t i = 0; i < node->bindings.size() && i < child.bindings.size();
           ++i) {
        if (node->bindings[i] == binding) {
          return SubtreeAlreadyGuaranteesColBound(
              &child, child.bindings[i], col_type, is_lower, target,
              cte_producers);
        }
      }
      return false;
    }

    case LogicalPlanKind::PROJECTION: {
      const auto& proj = static_cast<const LogicalProjection&>(*node);
      if (proj.children.empty() || proj.children[0] == nullptr) {
        return false;
      }
      for (size_t i = 0;
           i < proj.bindings.size() && i < proj.expressions.size(); ++i) {
        if (proj.bindings[i] != binding) {
          continue;
        }
        const BoundExpr* expr = proj.expressions[i].get();
        if (expr == nullptr) {
          return false;
        }
        if (expr->kind == BoundExprKind::COLUMN_REF) {
          const auto& ref = static_cast<const BoundColumnRefExpr&>(*expr);
          if (ref.binding.IsValid() &&
              SameExactLogicalType(ref.return_type, col_type)) {
            return SubtreeAlreadyGuaranteesColBound(
                proj.children[0].get(), ref.binding, col_type, is_lower, target,
                cte_producers);
          }
        }
        if (expr->kind == BoundExprKind::CONSTANT) {
          const Value& v = static_cast<const BoundConstantExpr&>(*expr).value;
          return !v.IsNull() && SameExactLogicalType(v.Type(), col_type) &&
                 ValueSatisfiesBound(v, is_lower, target);
        }
        const BinaryOp op = is_lower
                                ? (target.inclusive ? BinaryOp::GTE : BinaryOp::GT)
                                : (target.inclusive ? BinaryOp::LTE : BinaryOp::LT);
        auto cmp_expr = FoldConstantExpr(std::make_unique<BoundBinaryExpr>(
            op, LogicalType{TypeId::BOOLEAN}, expr->Clone(),
            std::make_unique<BoundConstantExpr>(target.value)));
        return cmp_expr != nullptr &&
               SubtreeAlreadyHasExprConjunct(proj.children[0].get(), *cmp_expr,
                                             cte_producers);
      }
      return false;
    }

    case LogicalPlanKind::UNION: {
      if (node->children.empty()) {
        return false;
      }
      for (size_t i = 0; i < node->bindings.size(); ++i) {
        if (node->bindings[i] != binding) {
          continue;
        }
        for (const auto& ch : node->children) {
          if (ch == nullptr || i >= ch->bindings.size() ||
              i >= ch->schema.size() ||
              !SameExactLogicalType(ch->schema[i].type, col_type) ||
              !SubtreeAlreadyGuaranteesColBound(
                  ch.get(), ch->bindings[i], col_type, is_lower, target,
                  cte_producers)) {
            return false;
          }
        }
        return true;
      }
      return false;
    }

    case LogicalPlanKind::SET_OP: {
      const auto& so = static_cast<const LogicalSetOp&>(*node);
      if (so.children.size() < 2 || so.children[0] == nullptr ||
          so.children[1] == nullptr) {
        return false;
      }
      for (size_t i = 0; i < so.bindings.size(); ++i) {
        if (so.bindings[i] != binding) {
          continue;
        }
        auto check_branch = [&](const LogicalPlanNode* ch) {
          return ch != nullptr && i < ch->bindings.size() &&
                 i < ch->schema.size() &&
                 SameExactLogicalType(ch->schema[i].type, col_type) &&
                 SubtreeAlreadyGuaranteesColBound(
                     ch, ch->bindings[i], col_type, is_lower, target,
                     cte_producers);
        };
        if (so.op == ast::SetOpKind::EXCEPT || so.op == ast::SetOpKind::EXCEPT_ALL) {
          return check_branch(so.children[0].get());
        }
        return check_branch(so.children[0].get()) ||
               check_branch(so.children[1].get());
      }
      return false;
    }

    case LogicalPlanKind::AGGREGATE: {
      const auto& agg = static_cast<const LogicalAggregate&>(*node);
      if (agg.children.empty() || agg.children[0] == nullptr) {
        return false;
      }
      const auto common_gb = CommonAggregateGroupByIndices(agg);
      for (size_t idx : common_gb) {
        if (idx >= agg.bindings.size() || idx >= agg.group_by.size() ||
            agg.bindings[idx] != binding || agg.group_by[idx] == nullptr) {
          continue;
        }
        const BoundExpr* expr = agg.group_by[idx].get();
        if (expr->kind == BoundExprKind::COLUMN_REF) {
          const auto& ref = static_cast<const BoundColumnRefExpr&>(*expr);
          if (ref.binding.IsValid() &&
              SameExactLogicalType(ref.return_type, col_type)) {
            return SubtreeAlreadyGuaranteesColBound(
                agg.children[0].get(), ref.binding, col_type, is_lower, target,
                cte_producers);
          }
        }
        const BinaryOp op = is_lower
                                ? (target.inclusive ? BinaryOp::GTE : BinaryOp::GT)
                                : (target.inclusive ? BinaryOp::LTE : BinaryOp::LT);
        auto cmp_expr = FoldConstantExpr(std::make_unique<BoundBinaryExpr>(
            op, LogicalType{TypeId::BOOLEAN}, expr->Clone(),
            std::make_unique<BoundConstantExpr>(target.value)));
        return cmp_expr != nullptr &&
               SubtreeAlreadyHasExprConjunct(agg.children[0].get(), *cmp_expr,
                                             cte_producers);
      }
      return false;
    }

    case LogicalPlanKind::JOIN: {
      const auto& j = static_cast<const LogicalJoin&>(*node);
      if (j.children.size() < 2) {
        return false;
      }
      if (j.join_type == JoinType::INNER || j.join_type == JoinType::CROSS) {
        if (j.children[0] != nullptr &&
            BindingsContain(j.children[0]->bindings, binding)) {
          return SubtreeAlreadyGuaranteesColBound(
              j.children[0].get(), binding, col_type, is_lower, target,
              cte_producers);
        }
        if (j.children[1] != nullptr &&
            BindingsContain(j.children[1]->bindings, binding)) {
          return SubtreeAlreadyGuaranteesColBound(
              j.children[1].get(), binding, col_type, is_lower, target,
              cte_producers);
        }
        return false;
      }
      if (j.join_type == JoinType::LEFT || j.join_type == JoinType::SEMI ||
          j.join_type == JoinType::ANTI || j.join_type == JoinType::MARK ||
          j.join_type == JoinType::SINGLE) {
        return j.children[0] != nullptr &&
               BindingsContain(j.children[0]->bindings, binding) &&
               SubtreeAlreadyGuaranteesColBound(j.children[0].get(), binding,
                                                col_type, is_lower, target,
                                                cte_producers);
      }
      if (j.join_type == JoinType::RIGHT) {
        return j.children[1] != nullptr &&
               BindingsContain(j.children[1]->bindings, binding) &&
               SubtreeAlreadyGuaranteesColBound(j.children[1].get(), binding,
                                                col_type, is_lower, target,
                                                cte_producers);
      }
      return false;
    }

    default:
      return false;
  }
}

// Wraps `node` with a `LogicalFilter` holding `preds` (merging into an
// existing top `LogicalFilter` if present) and runs `PushDownPredicatesInPlan`
// on that subtree so derived constant filters reach underlying `LogicalGet`s.
std::unique_ptr<LogicalPlanNode> AttachAndPushDerivedFilters(
    std::unique_ptr<LogicalPlanNode> node,
    std::vector<std::unique_ptr<BoundExpr>> preds, bool* changed) {
  if (node == nullptr || preds.empty()) {
    return node;
  }

  auto combined = CombineAndConjuncts(std::move(preds));
  if (combined == nullptr) {
    return node;
  }

  if (changed != nullptr) {
    *changed = true;
  }

  auto wrapped =
      std::make_unique<LogicalFilter>(std::move(combined), std::move(node));
  return PushDownPredicatesInPlan(std::move(wrapped), changed);
}

// Extracts all `(binding -> constant)` bindings guaranteed by `ec` (when `!ec.HasAnyContradiction()`).
struct GuaranteedConstant {
  LogicalType type{TypeId::INVALID};
  std::string name;
  Value value;
};
using ConstantBindingMap = ankerl::unordered_dense::map<ColumnBinding, GuaranteedConstant>;

void ExportConstantsFromEc(const EquivalenceClassSet& ec,
                           ConstantBindingMap* out) {
  if (ec.HasAnyContradiction()) {
    return;
  }
  for (size_t cid : ec.ActiveClassIds()) {
    const EquivalenceClass* cls = ec.GetClass(cid);
    if (cls == nullptr || cls->constants.empty()) {
      continue;
    }
    const Value& c_val = cls->constants.front();
    for (const ColumnBinding& b : cls->members) {
      std::string name;
      if (const auto nit = cls->member_names.find(b);
          nit != cls->member_names.end()) {
        name = nit->second;
      }
      out->insert_or_assign(
          b, GuaranteedConstant{cls->member_type, std::move(name), c_val});
    }
  }
}

ConstantBindingMap FilterConstantsForBindings(
    const ConstantBindingMap& src,
    const std::vector<ColumnBinding>& allowed_vec) {
  if (src.empty()) {
    return {};
  }
  ConstantBindingMap out;
  for (const ColumnBinding& b : allowed_vec) {
    if (const auto it = src.find(b); it != src.end()) {
      out.emplace(b, it->second);
    }
  }
  return out;
}

struct GuaranteedBounds {
  LogicalType type{TypeId::INVALID};
  std::string name;
  std::optional<EcRangeBound> lower;
  std::optional<EcRangeBound> upper;
};
using RangeBoundBindingMap =
    ankerl::unordered_dense::map<ColumnBinding, GuaranteedBounds>;

void MergeGuaranteedBoundInto(RangeBoundBindingMap* out, ColumnBinding b,
                              LogicalType type, const std::string& name,
                              const std::optional<EcRangeBound>& lower,
                              const std::optional<EcRangeBound>& upper) {
  if (!lower.has_value() && !upper.has_value()) {
    return;
  }

  auto& slot = (*out)[b];
  if (slot.type.id == TypeId::INVALID) {
    slot.type = type;
  }
  if (slot.name.empty() && !name.empty()) {
    slot.name = name;
  }

  if (lower.has_value()) {
    if (!slot.lower.has_value() ||
        BoundImpliesTarget(*lower, /*is_lower=*/true, *slot.lower)) {
      slot.lower = *lower;
    }
  }
  if (upper.has_value()) {
    if (!slot.upper.has_value() ||
        BoundImpliesTarget(*upper, /*is_lower=*/false, *slot.upper)) {
      slot.upper = *upper;
    }
  }
}

void SeedEcWithOuterConstraints(const ConstantBindingMap& outer_constants,
                                const RangeBoundBindingMap& outer_bounds,
                                EquivalenceClassSet* ec) {
  for (const auto& [b, gc] : outer_constants) {
    (void)ec->AddConstantEquality(b, gc.type, gc.name, gc.value);
  }
  for (const auto& [b, gb] : outer_bounds) {
    if (gb.lower.has_value()) {
      const BinaryOp op = gb.lower->inclusive ? BinaryOp::GTE : BinaryOp::GT;
      (void)ec->AddRangeBound(b, gb.type, gb.name, op, gb.lower->value);
    }
    if (gb.upper.has_value()) {
      const BinaryOp op = gb.upper->inclusive ? BinaryOp::LTE : BinaryOp::LT;
      (void)ec->AddRangeBound(b, gb.type, gb.name, op, gb.upper->value);
    }
  }
}

void ExportBoundsFromEc(const EquivalenceClassSet& ec,
                        const RangeBoundBindingMap& outer_bounds,
                        RangeBoundBindingMap* out) {
  if (ec.HasAnyContradiction()) {
    return;
  }

  for (size_t cid : ec.ActiveClassIds()) {
    const EquivalenceClass* cls = ec.GetClass(cid);
    if (cls == nullptr || !cls->constants.empty() ||
        (!cls->lower_bound.has_value() && !cls->upper_bound.has_value())) {
      continue;
    }

    for (const ColumnBinding& b : cls->members) {
      // Export bounds only for multi-member classes (cross-column propagation)
      // or bindings seeded from an enclosing outer scope.
      if (cls->members.size() < 2 && !outer_bounds.contains(b)) {
        continue;
      }
      std::string name;
      if (const auto nit = cls->member_names.find(b);
          nit != cls->member_names.end()) {
        name = nit->second;
      }
      MergeGuaranteedBoundInto(out, b, cls->member_type, name, cls->lower_bound,
                               cls->upper_bound);
    }
  }
}

RangeBoundBindingMap FilterBoundsForBindings(
    const RangeBoundBindingMap& src,
    const std::vector<ColumnBinding>& allowed_vec) {
  if (src.empty()) {
    return {};
  }
  RangeBoundBindingMap out;
  for (const ColumnBinding& b : allowed_vec) {
    if (const auto it = src.find(b); it != src.end()) {
      out.emplace(b, it->second);
    }
  }
  return out;
}

// Appends any EC-derived constant or range-bound predicates targeting `node`'s
// bindings that are not already guaranteed by `node` (or its CTE producer).
void CollectDerivedPredicatesForNode(const LogicalPlanNode* node,
                                     const ConstantBindingMap& consts,
                                     const RangeBoundBindingMap& bounds,
                                     const CteProducerMap* cte_producers,
                                     std::vector<std::unique_ptr<BoundExpr>>* out) {
  if (node == nullptr || out == nullptr) {
    return;
  }

  for (const ColumnBinding& b : node->bindings) {
    if (const auto cit = consts.find(b); cit != consts.end()) {
      if (!SubtreeAlreadyGuaranteesColEqConst(node, b, cit->second.type,
                                              cit->second.value,
                                              cte_producers)) {
        out->push_back(MakeColEqConstExpr(b, cit->second.type, cit->second.name,
                                          cit->second.value));
      }
      // An equality constant subsumes consistent range bounds on `b`.
      continue;
    }

    const auto bit = bounds.find(b);
    if (bit == bounds.end()) {
      continue;
    }
    const GuaranteedBounds& gb = bit->second;
    if (gb.lower.has_value() &&
        !SubtreeAlreadyGuaranteesColBound(node, b, gb.type, /*is_lower=*/true,
                                          *gb.lower, cte_producers)) {
      const BinaryOp op = gb.lower->inclusive ? BinaryOp::GTE : BinaryOp::GT;
      out->push_back(
          MakeColCmpConstExpr(b, gb.type, gb.name, op, gb.lower->value));
    }
    if (gb.upper.has_value() &&
        !SubtreeAlreadyGuaranteesColBound(node, b, gb.type, /*is_lower=*/false,
                                          *gb.upper, cte_producers)) {
      const BinaryOp op = gb.upper->inclusive ? BinaryOp::LTE : BinaryOp::LT;
      out->push_back(
          MakeColCmpConstExpr(b, gb.type, gb.name, op, gb.upper->value));
    }
  }
}

// Forward declaration for mutual recursion.
std::unique_ptr<LogicalPlanNode> ApplyEcRecursive(
    std::unique_ptr<LogicalPlanNode> node,
    const ConstantBindingMap& outer_constants,
    const RangeBoundBindingMap& outer_bounds,
    const CteProducerMap* cte_producers, bool* changed);

// Collects all `INNER`/`CROSS` `LogicalJoin` `ON` equalities/ranges and
// leaf-level pushed `LogicalFilter` equalities/ranges across a maximal
// contiguous `INNER`/`CROSS` join region into `ec`.
void CollectInnerRegionConstraints(const LogicalPlanNode* node,
                                   EquivalenceClassSet* ec) {
  if (node == nullptr) {
    return;
  }

  if (node->kind == LogicalPlanKind::FILTER) {
    CollectTopFilterConstraints(node, ec);
    const LogicalPlanNode* cur = node;
    while (cur != nullptr && cur->kind == LogicalPlanKind::FILTER) {
      cur = cur->children.empty() ? nullptr : cur->children[0].get();
    }
    CollectInnerRegionConstraints(cur, ec);
    return;
  }

  if (node->kind == LogicalPlanKind::JOIN) {
    const auto& join = static_cast<const LogicalJoin&>(*node);
    if (join.join_type == JoinType::INNER ||
        join.join_type == JoinType::CROSS) {
      if (join.condition != nullptr) {
        std::vector<const BoundExpr*> conjuncts;
        CollectAndConjunctViews(join.condition.get(), &conjuncts);
        for (const BoundExpr* c : conjuncts) {
          if (c != nullptr) {
            (void)ec->AddPredicateConstraint(*c);
          }
        }
      }
      if (join.children.size() >= 2) {
        CollectInnerRegionConstraints(join.children[0].get(), ec);
        CollectInnerRegionConstraints(join.children[1].get(), ec);
      }
    }
    return;
  }
}

// Attaches derived `col = C` and range-bound filters onto each leaf of an
// `INNER`/`CROSS` region (and recurses into opaque barrier leaves with the
// region's guaranteed constraints).
std::unique_ptr<LogicalPlanNode> ApplyConstraintsToInnerRegionLeaves(
    std::unique_ptr<LogicalPlanNode> node,
    const ConstantBindingMap& region_consts,
    const RangeBoundBindingMap& region_bounds,
    const CteProducerMap* cte_producers, bool* changed) {
  if (node == nullptr) {
    return nullptr;
  }

  if (node->kind == LogicalPlanKind::JOIN) {
    auto join = std::unique_ptr<LogicalJoin>(
        static_cast<LogicalJoin*>(node.release()));
    if (join->join_type == JoinType::INNER ||
        join->join_type == JoinType::CROSS) {
      join->children[0] = ApplyConstraintsToInnerRegionLeaves(
          std::move(join->children[0]), region_consts, region_bounds,
          cte_producers, changed);
      join->children[1] = ApplyConstraintsToInnerRegionLeaves(
          std::move(join->children[1]), region_consts, region_bounds,
          cte_producers, changed);
      return join;
    }
    node = std::move(join);
  }

  // `node` is a leaf of the `INNER` region (possibly wrapped in a
  // `LogicalFilter` or an outer/semi/anti join barrier).
  std::vector<std::unique_ptr<BoundExpr>> derived;
  CollectDerivedPredicatesForNode(node.get(), region_consts, region_bounds,
                                  cte_producers, &derived);

  if (!derived.empty()) {
    node = AttachAndPushDerivedFilters(std::move(node), std::move(derived),
                                       changed);
  }

  // Recurse into barrier leaves (e.g. `LEFT`/`RIGHT`/`SEMI`/`ANTI` joins,
  // subqueries, etc.) passing only constraints scoped to this leaf's bindings.
  const ConstantBindingMap leaf_consts =
      FilterConstantsForBindings(region_consts, node->bindings);
  const RangeBoundBindingMap leaf_bounds =
      FilterBoundsForBindings(region_bounds, node->bindings);

  if (node->kind == LogicalPlanKind::FILTER) {
    // Strip past top filters to recurse into any barrier underneath them while
    // keeping `leaf_consts` and `leaf_bounds` intact.
    LogicalPlanNode* cur = node.get();
    while (cur->kind == LogicalPlanKind::FILTER && !cur->children.empty() &&
           cur->children[0] != nullptr &&
           cur->children[0]->kind == LogicalPlanKind::FILTER) {
      cur = cur->children[0].get();
    }
    if (!cur->children.empty() && cur->children[0] != nullptr) {
      const LogicalPlanKind child_kind = cur->children[0]->kind;
      const bool child_is_leaf =
          (child_kind == LogicalPlanKind::GET ||
           child_kind == LogicalPlanKind::VIRTUAL_SCAN ||
           child_kind == LogicalPlanKind::CTE_SCAN ||
           child_kind == LogicalPlanKind::WORK_TABLE_SCAN);
      cur->children[0] = ApplyEcRecursive(
          std::move(cur->children[0]),
          child_is_leaf ? ConstantBindingMap{} : leaf_consts,
          child_is_leaf ? RangeBoundBindingMap{} : leaf_bounds, cte_producers,
          changed);
    }
    return node;
  }

  if (node->kind == LogicalPlanKind::JOIN) {
    return ApplyEcRecursive(std::move(node), leaf_consts, leaf_bounds,
                            cte_producers, changed);
  }

  if (node->kind == LogicalPlanKind::CTE_ANCHOR && node->children.size() >= 2) {
    return ApplyEcRecursive(std::move(node), {}, {}, cte_producers, changed);
  }

  for (auto& ch : node->children) {
    ch = ApplyEcRecursive(std::move(ch), {}, {}, cte_producers, changed);
  }
  return node;
}

// Handles an `INNER` / `CROSS` join (or `Filter` atop one): builds the full
// region `EquivalenceClassSet`, folds contradictions to empty `LogicalValues`,
// and pushes derived single-table constants and range bounds to every leaf.
std::unique_ptr<LogicalPlanNode> ProcessInnerRegion(
    std::unique_ptr<LogicalPlanNode> root,
    const ConstantBindingMap& outer_constants,
    const RangeBoundBindingMap& outer_bounds,
    const CteProducerMap* cte_producers, bool* changed) {
  EquivalenceClassSet ec;
  SeedEcWithOuterConstraints(outer_constants, outer_bounds, &ec);

  CollectInnerRegionConstraints(root.get(), &ec);

  if (ec.HasAnyContradiction() && !InnerRegionHasUnsafePredicates(root.get())) {
    if (changed != nullptr) {
      *changed = true;
    }
    // Root `WHERE` / `INNER` contradiction guarantees 0 rows when no sibling
    // faulting/volatile/subquery predicate exists; preserve exact output
    // `schema` and `bindings` for parent operators (including ungrouped
    // `LogicalAggregate`, which must still synthesize 1 row with `COUNT(*) = 0`).
    return std::make_unique<LogicalValues>(
        root->schema,
        std::vector<std::vector<std::unique_ptr<BoundExpr>>>{},
        AllocateTableIndex(), root->bindings);
  }

  ConstantBindingMap region_consts = outer_constants;
  ExportConstantsFromEc(ec, &region_consts);

  RangeBoundBindingMap region_bounds = outer_bounds;
  ExportBoundsFromEc(ec, outer_bounds, &region_bounds);

  // If `root` is a `LogicalFilter` atop an `INNER`/`CROSS` join, apply derived
  // constraints directly to the join beneath while keeping `root`'s own filter.
  if (root->kind == LogicalPlanKind::FILTER && !root->children.empty() &&
      root->children[0] != nullptr) {
    LogicalPlanNode* cur = root.get();
    while (cur->kind == LogicalPlanKind::FILTER && !cur->children.empty() &&
           cur->children[0] != nullptr &&
           cur->children[0]->kind == LogicalPlanKind::FILTER) {
      cur = cur->children[0].get();
    }
    if (!cur->children.empty() && cur->children[0] != nullptr) {
      cur->children[0] = ApplyConstraintsToInnerRegionLeaves(
          std::move(cur->children[0]), region_consts, region_bounds,
          cte_producers, changed);
    }
    return root;
  }

  return ApplyConstraintsToInnerRegionLeaves(std::move(root), region_consts,
                                             region_bounds, cte_producers,
                                             changed);
}

// Handles `LEFT`, `RIGHT`, `SEMI`, `ANTI`, and `FULL` joins with strict
// outer-join scope isolation and sound one-way constant & range propagation
// into the inner/nullable side.
std::unique_ptr<LogicalPlanNode> ProcessOuterOrSemiJoin(
    std::unique_ptr<LogicalJoin> join,
    const ConstantBindingMap& outer_constants,
    const RangeBoundBindingMap& outer_bounds,
    const CteProducerMap* cte_producers, bool* changed) {
  if (join->children.size() < 2 || join->children[0] == nullptr ||
      join->children[1] == nullptr) {
    return join;
  }

  const JoinType jt = join->join_type;
  if (jt == JoinType::FULL || jt == JoinType::MARK || jt == JoinType::SINGLE) {
    const ConstantBindingMap left_consts =
        (jt == JoinType::FULL)
            ? ConstantBindingMap{}
            : FilterConstantsForBindings(outer_constants,
                                         join->children[0]->bindings);
    const RangeBoundBindingMap left_bounds =
        (jt == JoinType::FULL)
            ? RangeBoundBindingMap{}
            : FilterBoundsForBindings(outer_bounds,
                                      join->children[0]->bindings);
    join->children[0] = ApplyEcRecursive(std::move(join->children[0]),
                                         left_consts, left_bounds,
                                         cte_producers, changed);
    join->children[1] = ApplyEcRecursive(std::move(join->children[1]), {}, {},
                                         cte_producers, changed);
    return join;
  }

  // Identify preserved side vs inner/nullable side:
  //   - `LEFT` / `SEMI` / `ANTI`: preserved = `children[0]`, inner = `children[1]`
  //   - `RIGHT`:                  preserved = `children[1]`, inner = `children[0]`
  const size_t preserved_idx = (jt == JoinType::RIGHT) ? 1 : 0;
  const size_t inner_idx = 1 - preserved_idx;

  // 1. Collect constraints guaranteed on the preserved side (from outer scope
  //    PLUS any top-level `LogicalFilter` already pushed onto `preserved`).
  EquivalenceClassSet on_ec;
  const ConstantBindingMap preserved_outer_consts = FilterConstantsForBindings(
      outer_constants, join->children[preserved_idx]->bindings);
  const RangeBoundBindingMap preserved_outer_bounds = FilterBoundsForBindings(
      outer_bounds, join->children[preserved_idx]->bindings);
  SeedEcWithOuterConstraints(preserved_outer_consts, preserved_outer_bounds,
                             &on_ec);
  CollectTopFilterConstraints(join->children[preserved_idx].get(), &on_ec);

  // 2. Add `ON`-clause equalities/ranges and top-level `inner` filters into
  //    `on_ec` to derive valid constraints for `inner` (or detect `ON`
  //    contradictions).
  if (join->condition != nullptr) {
    std::vector<const BoundExpr*> on_conjuncts;
    CollectAndConjunctViews(join->condition.get(), &on_conjuncts);
    for (const BoundExpr* c : on_conjuncts) {
      if (c != nullptr) {
        (void)on_ec.AddPredicateConstraint(*c);
      }
    }
  }
  CollectTopFilterConstraints(join->children[inner_idx].get(), &on_ec);

  if (on_ec.HasAnyContradiction() &&
      !ExprContainsUnsafeForEcFold(join->condition.get()) &&
      !TopFiltersHaveUnsafePredicates(join->children[preserved_idx].get()) &&
      !TopFiltersHaveUnsafePredicates(join->children[inner_idx].get())) {
    // Only mark changed if `join->condition` is not already `FALSE`.
    const bool already_false =
        join->condition != nullptr &&
        join->condition->kind == BoundExprKind::CONSTANT &&
        !static_cast<const BoundConstantExpr&>(*join->condition)
             .value.IsNull() &&
        static_cast<const BoundConstantExpr&>(*join->condition)
                .value.Type()
                .id == TypeId::BOOLEAN &&
        !static_cast<const BoundConstantExpr&>(*join->condition)
             .value.GetBool();
    if (!already_false && changed != nullptr) {
      *changed = true;
    }

    // Contradiction inside `ON` of `LEFT` / `RIGHT` / `SEMI` / `ANTI` (with no
    // unsafe sibling predicates): NEVER replace the join itself with empty
    // `LogicalValues` — that would illegally drop unmatched preserved rows!
    // Setting `ON = FALSE` preserves exact SQL outer/anti/semi semantics.
    join->condition = std::make_unique<BoundConstantExpr>(Value::MakeBool(false));
    join->children[preserved_idx] = ApplyEcRecursive(
        std::move(join->children[preserved_idx]), preserved_outer_consts,
        preserved_outer_bounds, cte_producers, changed);
    join->children[inner_idx] = ApplyEcRecursive(
        std::move(join->children[inner_idx]), {}, {}, cte_producers, changed);
    return join;
  }

  // 3. Derive missing `inner_col = C` and range predicates and push them
  //    strictly into `children[inner_idx]` (NEVER back into `preserved_idx`!).
  ConstantBindingMap on_consts;
  ExportConstantsFromEc(on_ec, &on_consts);

  RangeBoundBindingMap on_bounds;
  ExportBoundsFromEc(on_ec, preserved_outer_bounds, &on_bounds);

  std::vector<std::unique_ptr<BoundExpr>> derived_for_inner;
  CollectDerivedPredicatesForNode(join->children[inner_idx].get(), on_consts,
                                  on_bounds, cte_producers, &derived_for_inner);

  if (!derived_for_inner.empty()) {
    join->children[inner_idx] = AttachAndPushDerivedFilters(
        std::move(join->children[inner_idx]), std::move(derived_for_inner),
        changed);
  }

  // 4. Recurse independently into both sides with isolated constraint scopes.
  const ConstantBindingMap inner_scoped_consts =
      FilterConstantsForBindings(on_consts, join->children[inner_idx]->bindings);
  const RangeBoundBindingMap inner_scoped_bounds =
      FilterBoundsForBindings(on_bounds, join->children[inner_idx]->bindings);
  join->children[preserved_idx] = ApplyEcRecursive(
      std::move(join->children[preserved_idx]), preserved_outer_consts,
      preserved_outer_bounds, cte_producers, changed);
  join->children[inner_idx] = ApplyEcRecursive(
      std::move(join->children[inner_idx]), inner_scoped_consts,
      inner_scoped_bounds, cte_producers, changed);
  return join;
}

std::unique_ptr<LogicalPlanNode> ApplyEcRecursive(
    std::unique_ptr<LogicalPlanNode> node,
    const ConstantBindingMap& outer_constants,
    const RangeBoundBindingMap& outer_bounds,
    const CteProducerMap* cte_producers, bool* changed) {
  if (node == nullptr) {
    return nullptr;
  }

  switch (node->kind) {
    case LogicalPlanKind::JOIN: {
      auto join = std::unique_ptr<LogicalJoin>(
          static_cast<LogicalJoin*>(node.release()));
      if (join->join_type == JoinType::INNER ||
          join->join_type == JoinType::CROSS) {
        return ProcessInnerRegion(std::move(join), outer_constants,
                                  outer_bounds, cte_producers, changed);
      }
      return ProcessOuterOrSemiJoin(std::move(join), outer_constants,
                                    outer_bounds, cte_producers, changed);
    }

    case LogicalPlanKind::DEPENDENT_JOIN: {
      if (node->children.size() >= 2) {
        if (node->children[0] != nullptr) {
          const ConstantBindingMap left_consts = FilterConstantsForBindings(
              outer_constants, node->children[0]->bindings);
          const RangeBoundBindingMap left_bounds = FilterBoundsForBindings(
              outer_bounds, node->children[0]->bindings);
          node->children[0] = ApplyEcRecursive(
              std::move(node->children[0]), left_consts, left_bounds,
              cte_producers, changed);
        }
        if (node->children[1] != nullptr) {
          node->children[1] = ApplyEcRecursive(
              std::move(node->children[1]), {}, {}, cte_producers, changed);
        }
      }
      return node;
    }

    case LogicalPlanKind::FILTER: {
      // Check if this `LogicalFilter` sits directly atop an `INNER`/`CROSS`
      // join (including chained filters) or if its own constraints contradict
      // outer constraints.
      const LogicalPlanNode* below = node.get();
      while (below != nullptr && below->kind == LogicalPlanKind::FILTER) {
        below = below->children.empty() ? nullptr : below->children[0].get();
      }
      if (below != nullptr && below->kind == LogicalPlanKind::JOIN) {
        const auto& j = static_cast<const LogicalJoin&>(*below);
        if (j.join_type == JoinType::INNER || j.join_type == JoinType::CROSS) {
          return ProcessInnerRegion(std::move(node), outer_constants,
                                    outer_bounds, cte_producers, changed);
        }
      }

      // Single-relation or outer-join-wrapping filter: accumulate local
      // equalities and range bounds to catch contradictions and feed downward.
      EquivalenceClassSet local_ec;
      SeedEcWithOuterConstraints(outer_constants, outer_bounds, &local_ec);
      CollectTopFilterConstraints(node.get(), &local_ec);
      if (local_ec.HasAnyContradiction() &&
          !TopFiltersHaveUnsafePredicates(node.get())) {
        if (changed != nullptr) {
          *changed = true;
        }
        return std::make_unique<LogicalValues>(
            node->schema,
            std::vector<std::vector<std::unique_ptr<BoundExpr>>>{},
            AllocateTableIndex(), node->bindings);
      }

      ConstantBindingMap next_consts = outer_constants;
      ExportConstantsFromEc(local_ec, &next_consts);

      RangeBoundBindingMap next_bounds = outer_bounds;
      ExportBoundsFromEc(local_ec, outer_bounds, &next_bounds);

      if (!node->children.empty() && node->children[0] != nullptr) {
        const LogicalPlanKind child_kind = node->children[0]->kind;
        const bool child_is_leaf =
            (child_kind == LogicalPlanKind::GET ||
             child_kind == LogicalPlanKind::VIRTUAL_SCAN ||
             child_kind == LogicalPlanKind::CTE_SCAN ||
             child_kind == LogicalPlanKind::WORK_TABLE_SCAN);
        node->children[0] = ApplyEcRecursive(
            std::move(node->children[0]),
            child_is_leaf ? ConstantBindingMap{} : next_consts,
            child_is_leaf ? RangeBoundBindingMap{} : next_bounds, cte_producers,
            changed);
      }

      // Materialize any EC-derived constraints targeting columns already
      // present in this filter's output ONLY when the child is a base leaf.
      auto& filter = static_cast<LogicalFilter&>(*node);
      if (!filter.children.empty() && filter.children[0] != nullptr &&
          (filter.children[0]->kind == LogicalPlanKind::GET ||
           filter.children[0]->kind == LogicalPlanKind::VIRTUAL_SCAN ||
           filter.children[0]->kind == LogicalPlanKind::CTE_SCAN ||
           filter.children[0]->kind == LogicalPlanKind::WORK_TABLE_SCAN)) {
        std::vector<std::unique_ptr<BoundExpr>> derived_here;
        CollectDerivedPredicatesForNode(&filter, next_consts, next_bounds,
                                        cte_producers, &derived_here);
        if (!derived_here.empty()) {
          if (changed != nullptr) {
            *changed = true;
          }
          std::vector<std::unique_ptr<BoundExpr>> merged;
          if (filter.predicate != nullptr) {
            merged.push_back(std::move(filter.predicate));
          }
          for (auto& d : derived_here) {
            merged.push_back(std::move(d));
          }
          filter.predicate = CombineAndConjuncts(std::move(merged));
        }
      }
      return node;
    }

    case LogicalPlanKind::CTE_ANCHOR: {
      auto& anc = static_cast<LogicalCteAnchor&>(*node);
      if (anc.children.size() >= 2) {
        if (anc.children[0] != nullptr) {
          anc.children[0] = ApplyEcRecursive(std::move(anc.children[0]), {}, {},
                                             cte_producers, changed);
        }
        // Register the (already EC-processed) producer before descending into
        // the consumer so `SubtreeAlreadyGuarantees*` inspects hoisted CTE
        // producer filters and never re-attaches duplicate filters onto
        // `LogicalCteScan`.
        CteProducerMap local_prods;
        if (cte_producers != nullptr) {
          local_prods = *cte_producers;
        }
        if (anc.children[0] != nullptr) {
          local_prods[anc.cte_id] = anc.children[0].get();
        }
        if (anc.children[1] != nullptr) {
          anc.children[1] = ApplyEcRecursive(std::move(anc.children[1]), {}, {},
                                             &local_prods, changed);
        }
      }
      return node;
    }

    case LogicalPlanKind::PROJECTION:
    case LogicalPlanKind::SUBQUERY:
    case LogicalPlanKind::SORT:
    case LogicalPlanKind::LIMIT:
    case LogicalPlanKind::DISTINCT:
    case LogicalPlanKind::AGGREGATE:
    case LogicalPlanKind::WINDOW:
    case LogicalPlanKind::PARTITIONED_TOP_N:
    case LogicalPlanKind::UNION:
    case LogicalPlanKind::SET_OP:
    case LogicalPlanKind::RECURSIVE_UNION:
    case LogicalPlanKind::LOCK_ROWS:
    case LogicalPlanKind::INDEX_NESTED_LOOP_JOIN:
    case LogicalPlanKind::INSERT:
    case LogicalPlanKind::UPDATE:
    case LogicalPlanKind::DELETE:
      for (auto& ch : node->children) {
        ch = ApplyEcRecursive(std::move(ch), {}, {}, cte_producers, changed);
      }
      return node;

    case LogicalPlanKind::GET:
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::CTE_SCAN:
    case LogicalPlanKind::WORK_TABLE_SCAN: {
      // Materialize any outer constants/bounds propagated down to an unfiltered
      // base leaf (skipping constraints already guaranteed by a CTE producer).
      if (!outer_constants.empty() || !outer_bounds.empty()) {
        std::vector<std::unique_ptr<BoundExpr>> derived_leaf;
        CollectDerivedPredicatesForNode(node.get(), outer_constants,
                                        outer_bounds, cte_producers,
                                        &derived_leaf);
        if (!derived_leaf.empty()) {
          if (changed != nullptr) {
            *changed = true;
          }
          return std::make_unique<LogicalFilter>(
              CombineAndConjuncts(std::move(derived_leaf)), std::move(node));
        }
      }
      return node;
    }

    case LogicalPlanKind::INDEX_SCAN:
    case LogicalPlanKind::MULTI_INDEX_SCAN:
    case LogicalPlanKind::VALUES:
    case LogicalPlanKind::TABLE_FUNC:
      return node;
  }

  return node;
}

}  // namespace

// =============================================================================
// EquivalenceClassSet Implementation
// =============================================================================

size_t EquivalenceClassSet::FindRoot(size_t id) const noexcept {
  size_t root = id;
  while (parent_[root] != root) {
    root = parent_[root];
  }
  while (parent_[id] != root) {
    const size_t next = parent_[id];
    parent_[id] = root;
    id = next;
  }
  return root;
}

size_t EquivalenceClassSet::EnsureBinding(ColumnBinding b, LogicalType type,
                                          std::string name) {
  if (const auto it = binding_to_id_.find(b); it != binding_to_id_.end()) {
    const size_t root = FindRoot(it->second);
    if (!name.empty() && classes_[root].member_names[b].empty()) {
      classes_[root].member_names[b] = std::move(name);
    }
    return root;
  }

  const size_t new_id = classes_.size();
  binding_to_id_.emplace(b, new_id);
  parent_.push_back(new_id);

  EquivalenceClass cls;
  cls.member_type = type;
  cls.members.push_back(b);
  cls.member_names.emplace(b, std::move(name));
  classes_.push_back(std::move(cls));
  return new_id;
}

void EquivalenceClassSet::AddConstantToClass(size_t root_id,
                                             const Value& constant) {
  EquivalenceClass& cls = classes_[root_id];
  const std::string new_enc = EncodeCanonicalAsc(constant);

  for (const Value& existing : cls.constants) {
    if (EncodeCanonicalAsc(existing) == new_enc) {
      CheckClassContradiction(root_id);
      return;  // Already present canonically (e.g. `-0.0 == +0.0`).
    }
  }

  if (!cls.constants.empty()) {
    cls.has_contradiction = true;
  }
  cls.constants.push_back(constant);
  CheckClassContradiction(root_id);
}

void EquivalenceClassSet::MergeLowerBound(size_t root_id,
                                          const EcRangeBound& bound) {
  EquivalenceClass& cls = classes_[root_id];
  ValueDomain dom = BuildDomainFromEcClass(cls);
  dom.TightenLower(bound.value, bound.inclusive, /*pin_singleton=*/false);
  if (dom.lower().has_value()) {
    cls.lower_bound = EcRangeBound{dom.lower()->value, dom.lower()->inclusive};
  }
}

void EquivalenceClassSet::MergeUpperBound(size_t root_id,
                                          const EcRangeBound& bound) {
  EquivalenceClass& cls = classes_[root_id];
  ValueDomain dom = BuildDomainFromEcClass(cls);
  dom.TightenUpper(bound.value, bound.inclusive, /*pin_singleton=*/false);
  if (dom.upper().has_value()) {
    cls.upper_bound = EcRangeBound{dom.upper()->value, dom.upper()->inclusive};
  }
}

void EquivalenceClassSet::CheckClassContradiction(size_t root_id) {
  EquivalenceClass& cls = classes_[root_id];
  ValueDomain dom = BuildDomainFromEcClass(cls);

  // Re-evaluate singleton pinning (`col >= C AND col <= C` -> pin `col = C`)
  // and bound/constant consistency via unified `ValueDomain`.
  if (dom.lower().has_value()) {
    dom.TightenLower(dom.lower()->value, dom.lower()->inclusive,
                     /*pin_singleton=*/true);
  }

  if (dom.IsContradicted()) {
    cls.has_contradiction = true;
    return;
  }

  if (dom.eq_const().has_value()) {
    const Value& pinned = *dom.eq_const();
    const std::string enc = EncodeCanonicalAsc(pinned);
    bool already_pinned = false;
    for (const Value& existing : cls.constants) {
      if (EncodeCanonicalAsc(existing) == enc) {
        already_pinned = true;
        break;
      }
    }
    if (!already_pinned) {
      if (!cls.constants.empty()) {
        cls.has_contradiction = true;
      }
      cls.constants.push_back(pinned);
    }
  }
}

bool EquivalenceClassSet::AddColumnEquality(ColumnBinding a, LogicalType type_a,
                                            std::string name_a,
                                            ColumnBinding b, LogicalType type_b,
                                            std::string name_b) {
  if (!a.IsValid() || !b.IsValid() || !SameExactLogicalType(type_a, type_b)) {
    return false;
  }

  const size_t ra = EnsureBinding(a, type_a, std::move(name_a));
  const size_t rb = EnsureBinding(b, type_b, std::move(name_b));
  if (ra == rb) {
    return true;
  }

  // Guard against conflicting types if an existing binding somehow carried
  // different type metadata.
  if (!SameExactLogicalType(classes_[ra].member_type,
                            classes_[rb].member_type)) {
    return false;
  }

  // Union by member count (keep larger class as root).
  size_t dst = ra;
  size_t src = rb;
  if (classes_[dst].members.size() < classes_[src].members.size()) {
    std::swap(dst, src);
  }

  parent_[src] = dst;
  EquivalenceClass& dst_cls = classes_[dst];
  EquivalenceClass& src_cls = classes_[src];

  for (const ColumnBinding& m : src_cls.members) {
    dst_cls.members.push_back(m);
  }
  for (auto& [m, mname] : src_cls.member_names) {
    if (!mname.empty() && dst_cls.member_names[m].empty()) {
      dst_cls.member_names[m] = std::move(mname);
    }
  }
  if (src_cls.has_contradiction) {
    dst_cls.has_contradiction = true;
  }
  for (const Value& c : src_cls.constants) {
    AddConstantToClass(dst, c);
  }
  if (src_cls.lower_bound.has_value()) {
    MergeLowerBound(dst, *src_cls.lower_bound);
  }
  if (src_cls.upper_bound.has_value()) {
    MergeUpperBound(dst, *src_cls.upper_bound);
  }
  CheckClassContradiction(dst);

  src_cls.members.clear();
  src_cls.member_names.clear();
  src_cls.constants.clear();
  src_cls.lower_bound.reset();
  src_cls.upper_bound.reset();
  return true;
}

bool EquivalenceClassSet::AddConstantEquality(ColumnBinding col,
                                              LogicalType col_type,
                                              std::string col_name,
                                              const Value& constant) {
  if (!col.IsValid() || constant.IsNull() ||
      !SameExactLogicalType(col_type, constant.Type())) {
    return false;
  }

  const size_t root = EnsureBinding(col, col_type, std::move(col_name));
  if (!SameExactLogicalType(classes_[root].member_type, constant.Type())) {
    return false;
  }
  AddConstantToClass(root, constant);
  return true;
}

bool EquivalenceClassSet::AddRangeBound(ColumnBinding col, LogicalType col_type,
                                        std::string col_name, BinaryOp op,
                                        const Value& constant) {
  const bool is_lower = (op == BinaryOp::GT || op == BinaryOp::GTE);
  const bool is_upper = (op == BinaryOp::LT || op == BinaryOp::LTE);
  if ((!is_lower && !is_upper) || !col.IsValid() || constant.IsNull() ||
      !SameExactLogicalType(col_type, constant.Type()) ||
      !IsOrderableDomainType(col_type) || col_type.id == TypeId::BOOLEAN) {
    return false;
  }

  const size_t root = EnsureBinding(col, col_type, std::move(col_name));
  if (!SameExactLogicalType(classes_[root].member_type, constant.Type())) {
    return false;
  }

  const EcRangeBound bound{constant,
                           op == BinaryOp::GTE || op == BinaryOp::LTE};
  if (is_lower) {
    MergeLowerBound(root, bound);
  } else {
    MergeUpperBound(root, bound);
  }
  CheckClassContradiction(root);
  return true;
}

bool EquivalenceClassSet::AddPredicateEquality(const BoundExpr& expr) {
  if (expr.kind != BoundExprKind::BINARY) {
    return false;
  }
  const auto& bin = static_cast<const BoundBinaryExpr&>(expr);
  if (bin.op != BinaryOp::EQ || bin.left == nullptr || bin.right == nullptr) {
    return false;
  }

  // Case 1: direct `col_a = col_b` with exact same `LogicalType`.
  if (bin.left->kind == BoundExprKind::COLUMN_REF &&
      bin.right->kind == BoundExprKind::COLUMN_REF) {
    const auto& l = static_cast<const BoundColumnRefExpr&>(*bin.left);
    const auto& r = static_cast<const BoundColumnRefExpr&>(*bin.right);
    return AddColumnEquality(l.binding, l.return_type, l.col_name, r.binding,
                             r.return_type, r.col_name);
  }

  // Case 2: direct `col = const` (or `const = col`) with exact same `LogicalType`.
  if (bin.left->kind == BoundExprKind::COLUMN_REF &&
      bin.right->kind == BoundExprKind::CONSTANT) {
    const auto& col = static_cast<const BoundColumnRefExpr&>(*bin.left);
    const auto& cst = static_cast<const BoundConstantExpr&>(*bin.right);
    return AddConstantEquality(col.binding, col.return_type, col.col_name,
                               cst.value);
  }
  if (bin.right->kind == BoundExprKind::COLUMN_REF &&
      bin.left->kind == BoundExprKind::CONSTANT) {
    const auto& col = static_cast<const BoundColumnRefExpr&>(*bin.right);
    const auto& cst = static_cast<const BoundConstantExpr&>(*bin.left);
    return AddConstantEquality(col.binding, col.return_type, col.col_name,
                               cst.value);
  }

  return false;
}

bool EquivalenceClassSet::AddPredicateConstraint(const BoundExpr& expr) {
  if (AddPredicateEquality(expr)) {
    return true;
  }
  if (expr.kind != BoundExprKind::BINARY) {
    return false;
  }

  const auto& bin = static_cast<const BoundBinaryExpr&>(expr);
  if ((bin.op != BinaryOp::LT && bin.op != BinaryOp::LTE &&
       bin.op != BinaryOp::GT && bin.op != BinaryOp::GTE) ||
      bin.left == nullptr || bin.right == nullptr) {
    return false;
  }

  if (bin.left->kind == BoundExprKind::COLUMN_REF &&
      bin.right->kind == BoundExprKind::CONSTANT) {
    const auto& col = static_cast<const BoundColumnRefExpr&>(*bin.left);
    const auto& cst = static_cast<const BoundConstantExpr&>(*bin.right);
    return AddRangeBound(col.binding, col.return_type, col.col_name, bin.op,
                         cst.value);
  }
  if (bin.right->kind == BoundExprKind::COLUMN_REF &&
      bin.left->kind == BoundExprKind::CONSTANT) {
    const auto& col = static_cast<const BoundColumnRefExpr&>(*bin.right);
    const auto& cst = static_cast<const BoundConstantExpr&>(*bin.left);
    return AddRangeBound(col.binding, col.return_type, col.col_name,
                         FlipComparisonOp(bin.op), cst.value);
  }

  return false;
}

std::optional<size_t> EquivalenceClassSet::FindClassId(
    ColumnBinding b) const noexcept {
  const auto it = binding_to_id_.find(b);
  if (it == binding_to_id_.end()) {
    return std::nullopt;
  }
  return FindRoot(it->second);
}

bool EquivalenceClassSet::AreEquivalent(ColumnBinding a,
                                        ColumnBinding b) const noexcept {
  if (!a.IsValid() || !b.IsValid()) {
    return false;
  }
  if (a == b) {
    return true;
  }
  const auto ca = FindClassId(a);
  const auto cb = FindClassId(b);
  return ca.has_value() && cb.has_value() && *ca == *cb;
}

const EquivalenceClass* EquivalenceClassSet::GetClass(
    size_t class_id) const noexcept {
  if (class_id >= classes_.size()) {
    return nullptr;
  }
  return &classes_[FindRoot(class_id)];
}

std::vector<size_t> EquivalenceClassSet::ActiveClassIds() const {
  std::vector<size_t> roots;
  for (size_t i = 0; i < classes_.size(); ++i) {
    if (parent_[i] == i && !classes_[i].members.empty()) {
      roots.push_back(i);
    }
  }
  return roots;
}

bool EquivalenceClassSet::HasAnyContradiction() const noexcept {
  for (size_t i = 0; i < classes_.size(); ++i) {
    if (parent_[i] == i && classes_[i].has_contradiction) {
      return true;
    }
  }
  return false;
}

std::unique_ptr<LogicalPlanNode> ApplyEquivalenceClassesInPlan(
    std::unique_ptr<LogicalPlanNode> plan) {
  return ApplyEquivalenceClassesInPlan(std::move(plan), nullptr);
}

std::unique_ptr<LogicalPlanNode> ApplyEquivalenceClassesInPlan(
    std::unique_ptr<LogicalPlanNode> plan, bool* changed) {
  if (plan == nullptr) {
    return nullptr;
  }
  return ApplyEcRecursive(std::move(plan), {}, {}, nullptr, changed);
}

}  // namespace rocksql
