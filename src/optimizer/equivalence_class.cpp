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
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "optimizer/optimizer.hpp"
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

// Builds `BoundBinaryExpr(EQ, BoundColumnRefExpr(binding), BoundConstantExpr(val))`.
std::unique_ptr<BoundExpr> MakeColEqConstExpr(ColumnBinding binding,
                                              LogicalType type,
                                              const std::string& name,
                                              const Value& constant) {
  return std::make_unique<BoundBinaryExpr>(
      BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
      std::make_unique<BoundColumnRefExpr>(binding, type, name),
      std::make_unique<BoundConstantExpr>(constant));
}

// Collects all direct `col = <non-null constant>` and `col_a = col_b`
// equalities from top-level `LogicalFilter` chains sitting directly on `node`
// (without crossing join/aggregate/limit/union/subquery barriers).
void CollectTopFilterEqualities(const LogicalPlanNode* node,
                                EquivalenceClassSet* ec) {
  while (node != nullptr && node->kind == LogicalPlanKind::FILTER) {
    const auto& filter = static_cast<const LogicalFilter&>(*node);
    if (filter.predicate != nullptr) {
      std::vector<const BoundExpr*> conjuncts;
      CollectAndConjunctViews(filter.predicate.get(), &conjuncts);
      for (const BoundExpr* c : conjuncts) {
        if (c != nullptr) {
          (void)ec->AddPredicateEquality(*c);
        }
      }
    }
    node = filter.children.empty() ? nullptr : filter.children[0].get();
  }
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

// Wraps `node` with a `LogicalFilter` holding `preds` (merging into an
// existing top `LogicalFilter` if present) and runs `PushDownPredicatesInPlan`
// on that subtree so derived constant filters reach underlying `LogicalGet`s.
std::unique_ptr<LogicalPlanNode> AttachAndPushDerivedFilters(
    std::unique_ptr<LogicalPlanNode> node,
    std::vector<std::unique_ptr<BoundExpr>> preds) {
  if (node == nullptr || preds.empty()) {
    return node;
  }

  auto combined = CombineAndConjuncts(std::move(preds));
  if (combined == nullptr) {
    return node;
  }

  auto wrapped =
      std::make_unique<LogicalFilter>(std::move(combined), std::move(node));
  return PushDownPredicatesInPlan(std::move(wrapped));
}

// Extracts all `(binding -> constant)` bindings guaranteed by `ec` (when `!ec.HasAnyContradiction()`).
struct GuaranteedConstant {
  LogicalType type{TypeId::INVALID};
  std::string name;
  Value value;
};
using ConstantBindingMap = std::unordered_map<ColumnBinding, GuaranteedConstant>;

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

// Forward declaration for mutual recursion.
std::unique_ptr<LogicalPlanNode> ApplyEcRecursive(
    std::unique_ptr<LogicalPlanNode> node,
    const ConstantBindingMap& outer_constants);

// Collects all `INNER`/`CROSS` `LogicalJoin` `ON` equalities and leaf-level
// pushed `LogicalFilter` equalities across a maximal contiguous `INNER`/`CROSS`
// join region into `ec`.
void CollectInnerRegionEqualities(const LogicalPlanNode* node,
                                  EquivalenceClassSet* ec) {
  if (node == nullptr) {
    return;
  }

  if (node->kind == LogicalPlanKind::FILTER) {
    CollectTopFilterEqualities(node, ec);
    const LogicalPlanNode* cur = node;
    while (cur != nullptr && cur->kind == LogicalPlanKind::FILTER) {
      cur = cur->children.empty() ? nullptr : cur->children[0].get();
    }
    CollectInnerRegionEqualities(cur, ec);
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
            (void)ec->AddPredicateEquality(*c);
          }
        }
      }
      if (join.children.size() >= 2) {
        CollectInnerRegionEqualities(join.children[0].get(), ec);
        CollectInnerRegionEqualities(join.children[1].get(), ec);
      }
    }
    return;
  }
}

// Attaches derived `col = C` constant filters onto each leaf of an
// `INNER`/`CROSS` region (and recurses into opaque barrier leaves with the
// region's guaranteed constants).
std::unique_ptr<LogicalPlanNode> ApplyConstantsToInnerRegionLeaves(
    std::unique_ptr<LogicalPlanNode> node, const ConstantBindingMap& region_consts) {
  if (node == nullptr) {
    return nullptr;
  }

  if (node->kind == LogicalPlanKind::JOIN) {
    auto join = std::unique_ptr<LogicalJoin>(
        static_cast<LogicalJoin*>(node.release()));
    if (join->join_type == JoinType::INNER ||
        join->join_type == JoinType::CROSS) {
      join->children[0] = ApplyConstantsToInnerRegionLeaves(
          std::move(join->children[0]), region_consts);
      join->children[1] = ApplyConstantsToInnerRegionLeaves(
          std::move(join->children[1]), region_consts);
      return join;
    }
    node = std::move(join);
  }

  // `node` is a leaf of the `INNER` region (possibly wrapped in a
  // `LogicalFilter` or an outer/semi/anti join barrier).
  std::vector<std::unique_ptr<BoundExpr>> derived;
  for (const ColumnBinding& b : node->bindings) {
    const auto it = region_consts.find(b);
    if (it == region_consts.end()) {
      continue;
    }
    if (!TopFiltersAlreadyHaveColEqConst(node.get(), b, it->second.value)) {
      derived.push_back(MakeColEqConstExpr(b, it->second.type, it->second.name,
                                           it->second.value));
    }
  }

  if (!derived.empty()) {
    node = AttachAndPushDerivedFilters(std::move(node), std::move(derived));
  }

  // Recurse into barrier leaves (e.g. `LEFT`/`RIGHT`/`SEMI`/`ANTI` joins,
  // subqueries, etc.) passing only constants scoped to this leaf's bindings.
  const ConstantBindingMap leaf_consts =
      FilterConstantsForBindings(region_consts, node->bindings);

  if (node->kind == LogicalPlanKind::FILTER) {
    // Strip past top filters to recurse into any barrier underneath them while
    // keeping `leaf_consts` intact.
    LogicalPlanNode* cur = node.get();
    while (cur->kind == LogicalPlanKind::FILTER && !cur->children.empty() &&
           cur->children[0] != nullptr &&
           cur->children[0]->kind == LogicalPlanKind::FILTER) {
      cur = cur->children[0].get();
    }
    if (!cur->children.empty() && cur->children[0] != nullptr) {
      cur->children[0] =
          ApplyEcRecursive(std::move(cur->children[0]), leaf_consts);
    }
    return node;
  }

  if (node->kind == LogicalPlanKind::JOIN) {
    return ApplyEcRecursive(std::move(node), leaf_consts);
  }

  for (auto& ch : node->children) {
    ch = ApplyEcRecursive(std::move(ch), {});
  }
  return node;
}

// Handles an `INNER` / `CROSS` join (or `Filter` atop one): builds the full
// region `EquivalenceClassSet`, folds contradictions to empty `LogicalValues`,
// and pushes derived single-table constants down to every leaf relation.
std::unique_ptr<LogicalPlanNode> ProcessInnerRegion(
    std::unique_ptr<LogicalPlanNode> root,
    const ConstantBindingMap& outer_constants) {
  EquivalenceClassSet ec;
  for (const auto& [b, gc] : outer_constants) {
    (void)ec.AddConstantEquality(b, gc.type, gc.name, gc.value);
  }

  CollectInnerRegionEqualities(root.get(), &ec);

  if (ec.HasAnyContradiction()) {
    // Root `WHERE` / `INNER` contradiction guarantees 0 rows; preserve exact
    // output `schema` and `bindings` for parent operators (including ungrouped
    // `LogicalAggregate`, which must still synthesize 1 row with `COUNT(*) = 0`).
    return std::make_unique<LogicalValues>(
        root->schema,
        std::vector<std::vector<std::unique_ptr<BoundExpr>>>{},
        AllocateTableIndex(), root->bindings);
  }

  ConstantBindingMap region_consts = outer_constants;
  ExportConstantsFromEc(ec, &region_consts);

  // If `root` is a `LogicalFilter` atop an `INNER`/`CROSS` join, apply derived
  // constants directly to the join beneath while keeping `root`'s own filter.
  if (root->kind == LogicalPlanKind::FILTER && !root->children.empty() &&
      root->children[0] != nullptr) {
    LogicalPlanNode* cur = root.get();
    while (cur->kind == LogicalPlanKind::FILTER && !cur->children.empty() &&
           cur->children[0] != nullptr &&
           cur->children[0]->kind == LogicalPlanKind::FILTER) {
      cur = cur->children[0].get();
    }
    if (!cur->children.empty() && cur->children[0] != nullptr) {
      cur->children[0] = ApplyConstantsToInnerRegionLeaves(
          std::move(cur->children[0]), region_consts);
    }
    return root;
  }

  return ApplyConstantsToInnerRegionLeaves(std::move(root), region_consts);
}

// Handles `LEFT`, `RIGHT`, `SEMI`, `ANTI`, and `FULL` joins with strict
// outer-join scope isolation and sound one-way constant propagation into the
// inner/nullable side.
std::unique_ptr<LogicalPlanNode> ProcessOuterOrSemiJoin(
    std::unique_ptr<LogicalJoin> join,
    const ConstantBindingMap& outer_constants) {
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
    join->children[0] =
        ApplyEcRecursive(std::move(join->children[0]), left_consts);
    join->children[1] = ApplyEcRecursive(std::move(join->children[1]), {});
    return join;
  }

  // Identify preserved side vs inner/nullable side:
  //   - `LEFT` / `SEMI` / `ANTI`: preserved = `children[0]`, inner = `children[1]`
  //   - `RIGHT`:                  preserved = `children[1]`, inner = `children[0]`
  const size_t preserved_idx = (jt == JoinType::RIGHT) ? 1 : 0;
  const size_t inner_idx = 1 - preserved_idx;

  // 1. Collect constants guaranteed on the preserved side (from `outer_constants`
  //    PLUS any top-level `LogicalFilter` already pushed onto `preserved`).
  EquivalenceClassSet on_ec;
  const ConstantBindingMap preserved_outer_consts = FilterConstantsForBindings(
      outer_constants, join->children[preserved_idx]->bindings);
  for (const auto& [b, gc] : preserved_outer_consts) {
    (void)on_ec.AddConstantEquality(b, gc.type, gc.name, gc.value);
  }
  CollectTopFilterEqualities(join->children[preserved_idx].get(), &on_ec);

  // 2. Add `ON`-clause equalities and top-level `inner` filters into `on_ec` to
  //    derive valid constants for `inner` (or detect `ON` contradictions).
  if (join->condition != nullptr) {
    std::vector<const BoundExpr*> on_conjuncts;
    CollectAndConjunctViews(join->condition.get(), &on_conjuncts);
    for (const BoundExpr* c : on_conjuncts) {
      if (c != nullptr) {
        (void)on_ec.AddPredicateEquality(*c);
      }
    }
  }
  CollectTopFilterEqualities(join->children[inner_idx].get(), &on_ec);

  if (on_ec.HasAnyContradiction()) {
    // Contradiction inside `ON` of `LEFT` / `RIGHT` / `SEMI` / `ANTI`:
    // NEVER replace the join itself with empty `LogicalValues` — that would
    // illegally drop unmatched preserved rows! Setting `ON = FALSE` preserves
    // exact SQL outer/anti/semi semantics.
    join->condition = std::make_unique<BoundConstantExpr>(Value::MakeBool(false));
    join->children[preserved_idx] = ApplyEcRecursive(
        std::move(join->children[preserved_idx]), preserved_outer_consts);
    join->children[inner_idx] =
        ApplyEcRecursive(std::move(join->children[inner_idx]), {});
    return join;
  }

  // 3. Derive missing `inner_col = C` predicates and push them strictly into
  //    `children[inner_idx]` (NEVER back into `preserved_idx`!).
  ConstantBindingMap on_consts;
  ExportConstantsFromEc(on_ec, &on_consts);

  std::vector<std::unique_ptr<BoundExpr>> derived_for_inner;
  for (const ColumnBinding& b : join->children[inner_idx]->bindings) {
    const auto it = on_consts.find(b);
    if (it == on_consts.end()) {
      continue;
    }
    if (!TopFiltersAlreadyHaveColEqConst(join->children[inner_idx].get(), b,
                                         it->second.value)) {
      derived_for_inner.push_back(MakeColEqConstExpr(
          b, it->second.type, it->second.name, it->second.value));
    }
  }

  if (!derived_for_inner.empty()) {
    join->children[inner_idx] = AttachAndPushDerivedFilters(
        std::move(join->children[inner_idx]), std::move(derived_for_inner));
  }

  // 4. Recurse independently into both sides with isolated constant scopes.
  const ConstantBindingMap inner_scoped_consts =
      FilterConstantsForBindings(on_consts, join->children[inner_idx]->bindings);
  join->children[preserved_idx] = ApplyEcRecursive(
      std::move(join->children[preserved_idx]), preserved_outer_consts);
  join->children[inner_idx] =
      ApplyEcRecursive(std::move(join->children[inner_idx]), inner_scoped_consts);
  return join;
}

std::unique_ptr<LogicalPlanNode> ApplyEcRecursive(
    std::unique_ptr<LogicalPlanNode> node,
    const ConstantBindingMap& outer_constants) {
  if (node == nullptr) {
    return nullptr;
  }

  switch (node->kind) {
    case LogicalPlanKind::JOIN: {
      auto join = std::unique_ptr<LogicalJoin>(
          static_cast<LogicalJoin*>(node.release()));
      if (join->join_type == JoinType::INNER ||
          join->join_type == JoinType::CROSS) {
        return ProcessInnerRegion(std::move(join), outer_constants);
      }
      return ProcessOuterOrSemiJoin(std::move(join), outer_constants);
    }

    case LogicalPlanKind::DEPENDENT_JOIN: {
      if (node->children.size() >= 2) {
        if (node->children[0] != nullptr) {
          const ConstantBindingMap left_consts = FilterConstantsForBindings(
              outer_constants, node->children[0]->bindings);
          node->children[0] =
              ApplyEcRecursive(std::move(node->children[0]), left_consts);
        }
        if (node->children[1] != nullptr) {
          node->children[1] =
              ApplyEcRecursive(std::move(node->children[1]), {});
        }
      }
      return node;
    }

    case LogicalPlanKind::FILTER: {
      // Check if this `LogicalFilter` sits directly atop an `INNER`/`CROSS`
      // join (including chained filters) or if its own equalities contradict
      // `outer_constants`.
      const LogicalPlanNode* below = node.get();
      while (below != nullptr && below->kind == LogicalPlanKind::FILTER) {
        below = below->children.empty() ? nullptr : below->children[0].get();
      }
      if (below != nullptr && below->kind == LogicalPlanKind::JOIN) {
        const auto& j = static_cast<const LogicalJoin&>(*below);
        if (j.join_type == JoinType::INNER || j.join_type == JoinType::CROSS) {
          return ProcessInnerRegion(std::move(node), outer_constants);
        }
      }

      // Single-relation or outer-join-wrapping filter: accumulate local
      // equalities to catch contradictions and feed constants downward.
      EquivalenceClassSet local_ec;
      for (const auto& [b, gc] : outer_constants) {
        (void)local_ec.AddConstantEquality(b, gc.type, gc.name, gc.value);
      }
      CollectTopFilterEqualities(node.get(), &local_ec);
      if (local_ec.HasAnyContradiction()) {
        return std::make_unique<LogicalValues>(
            node->schema,
            std::vector<std::vector<std::unique_ptr<BoundExpr>>>{},
            AllocateTableIndex(), node->bindings);
      }

      ConstantBindingMap next_consts = outer_constants;
      ExportConstantsFromEc(local_ec, &next_consts);
      if (!node->children.empty() && node->children[0] != nullptr) {
        // Only propagate `next_consts` downward when the child is NOT a base
        // leaf (`GET`/`VIRTUAL_SCAN`), because this `LogicalFilter` itself
        // materializes any missing leaf constants directly into its own
        // predicate below (avoiding stacked `Filter(Filter(Get))` wrappers).
        const LogicalPlanKind child_kind = node->children[0]->kind;
        const bool child_is_leaf =
            (child_kind == LogicalPlanKind::GET ||
             child_kind == LogicalPlanKind::VIRTUAL_SCAN ||
             child_kind == LogicalPlanKind::CTE_SCAN ||
             child_kind == LogicalPlanKind::WORK_TABLE_SCAN);
        node->children[0] = ApplyEcRecursive(
            std::move(node->children[0]),
            child_is_leaf ? ConstantBindingMap{} : next_consts);
      }

      // Materialize any EC-derived constants targeting columns already present
      // in this filter's output ONLY when the child is a base leaf (for joins
      // underneath, `ProcessInnerRegion`/`ProcessOuterOrSemiJoin` already
      // pushed constants onto the appropriate leaves).
      auto& filter = static_cast<LogicalFilter&>(*node);
      if (!filter.children.empty() && filter.children[0] != nullptr &&
          (filter.children[0]->kind == LogicalPlanKind::GET ||
           filter.children[0]->kind == LogicalPlanKind::VIRTUAL_SCAN ||
           filter.children[0]->kind == LogicalPlanKind::CTE_SCAN ||
           filter.children[0]->kind == LogicalPlanKind::WORK_TABLE_SCAN)) {
        std::vector<std::unique_ptr<BoundExpr>> derived_here;
        for (const ColumnBinding& b : filter.bindings) {
          const auto it = next_consts.find(b);
          if (it == next_consts.end()) {
            continue;
          }
          if (!TopFiltersAlreadyHaveColEqConst(&filter, b, it->second.value)) {
            derived_here.push_back(MakeColEqConstExpr(
                b, it->second.type, it->second.name, it->second.value));
          }
        }
        if (!derived_here.empty()) {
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

    case LogicalPlanKind::PROJECTION:
    case LogicalPlanKind::SUBQUERY:
    case LogicalPlanKind::SORT:
    case LogicalPlanKind::LIMIT:
    case LogicalPlanKind::DISTINCT:
    case LogicalPlanKind::AGGREGATE:
    case LogicalPlanKind::WINDOW:
    case LogicalPlanKind::UNION:
    case LogicalPlanKind::SET_OP:
    case LogicalPlanKind::CTE_ANCHOR:
    case LogicalPlanKind::RECURSIVE_UNION:
    case LogicalPlanKind::LOCK_ROWS:
    case LogicalPlanKind::INDEX_NESTED_LOOP_JOIN:
    case LogicalPlanKind::INSERT:
    case LogicalPlanKind::UPDATE:
    case LogicalPlanKind::DELETE:
      for (auto& ch : node->children) {
        ch = ApplyEcRecursive(std::move(ch), {});
      }
      return node;

    case LogicalPlanKind::GET:
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::CTE_SCAN:
    case LogicalPlanKind::WORK_TABLE_SCAN: {
      // Materialize any outer constants propagated down to an unfiltered base
      // leaf (for example, on the preserved side of an outer join when a
      // parent scope pinned one of its columns).
      if (!outer_constants.empty()) {
        std::vector<std::unique_ptr<BoundExpr>> derived_leaf;
        for (const ColumnBinding& b : node->bindings) {
          const auto it = outer_constants.find(b);
          if (it != outer_constants.end()) {
            derived_leaf.push_back(MakeColEqConstExpr(
                b, it->second.type, it->second.name, it->second.value));
          }
        }
        if (!derived_leaf.empty()) {
          return std::make_unique<LogicalFilter>(
              CombineAndConjuncts(std::move(derived_leaf)), std::move(node));
        }
      }
      return node;
    }

    case LogicalPlanKind::INDEX_SCAN:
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
      return;  // Already present canonically (e.g. `-0.0 == +0.0`).
    }
  }

  if (!cls.constants.empty()) {
    cls.has_contradiction = true;
  }
  cls.constants.push_back(constant);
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

  src_cls.members.clear();
  src_cls.member_names.clear();
  src_cls.constants.clear();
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
  if (plan == nullptr) {
    return nullptr;
  }
  return ApplyEcRecursive(std::move(plan), {});
}

}  // namespace rocksql
