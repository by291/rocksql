#pragma once

// =============================================================================
// optimizer/analysis/equivalence_class.hpp — Column Equivalence Classes & Closure Pass
// =============================================================================
//
// Provides two pieces shared across logical optimization (join ordering &
// predicate pushdown) and physical planning (`PhysicalProperties` / Interesting Orders):
//
//   1. `EquivalenceClassSet`:
//      Scope-local Union-Find over `ColumnBinding`s connected by direct,
//      exact-type equality predicates (`col_a = col_b`, `col = const`).
//      Tracks canonical deduplicated constants (via `KeyCodec::EncodeValueAsc`)
//      and contradiction detection (`a.x = 1 AND a.x = b.x AND b.x = 2`).
//      Strict Type-Identity Invariant: NEVER merges across `BoundCastExpr` or
//      differing `LogicalType` (including `NUMERIC(p, s)` scale differences),
//      preserving `LowerJoinNode`'s `HashJoin` eligibility and timezone safety.
//
//   2. `ApplyEquivalenceClassesInPlan(plan)`:
//      Pass 5 of the logical optimizer pipeline (between `predicate_pushdown`
//      and `join_reordering`):
//        - Builds scope-isolated `EquivalenceClassSet`s per maximal contiguous
//          `Filter` + `INNER`/`CROSS` `LogicalJoin` region (collecting both
//          `ON` equalities and leaf-level pushed `LogicalFilter` equalities).
//        - Derives missing single-table constant filters (`b.x = 5`, `c.x = 5`)
//          and pushes them down to base leaves for `IndexSelection`.
//        - Replaces contradicting `WHERE`/`INNER` scopes with empty
//          `LogicalValues` preserving schema and bindings.
//        - Performs sound one-way constant propagation from preserved sides /
//          `ON` clauses into the inner/nullable side of `LEFT`, `RIGHT`,
//          `SEMI`, and `ANTI` joins (replacing contradicting `ON` clauses with
//          `ON FALSE` without ever dropping preserved rows).
// =============================================================================

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "optimizer/logical_plan.hpp"

namespace rocksql {

// One tight canonical range bound (`col > value`, `col >= value`, `col < value`,
// or `col <= value`) shared by all members of an `EquivalenceClass`.
struct EcRangeBound {
  Value value;
  bool inclusive = false;  // true for `>=` / `<=`, false for `>` / `<`
};

// One equivalence class of mutually equal `ColumnBinding`s sharing an exact
// identical `LogicalType`, plus any non-NULL constants and tightest range
// bounds (`lower_bound` / `upper_bound`) pinned to this class.
struct EquivalenceClass {
  LogicalType member_type{TypeId::INVALID};
  std::vector<ColumnBinding> members;
  ankerl::unordered_dense::map<ColumnBinding, std::string> member_names;
  std::vector<Value> constants;
  std::optional<EcRangeBound> lower_bound;  // tightest `col > C` or `col >= C`
  std::optional<EcRangeBound> upper_bound;  // tightest `col < C` or `col <= C`
  bool has_contradiction = false;
};

// Union-Find container managing mutually disjoint `EquivalenceClass`es inside
// a single query/join scope.
class EquivalenceClassSet {
 public:
  EquivalenceClassSet() = default;

  // Merges `a` and `b` iff both bindings are valid and share exact identical
  // `LogicalType` (`type_a == type_b`). Returns `true` if accepted into the EC.
  bool AddColumnEquality(ColumnBinding a, const LogicalType& type_a,
                         std::string name_a, ColumnBinding b,
                         const LogicalType& type_b, std::string name_b);

  // Pins `col` to non-NULL `constant` iff `col.IsValid()` and
  // `col_type == constant.Type()`. Sets `has_contradiction` on the class if a
  // canonically unequal constant was already pinned or violates range bounds.
  bool AddConstantEquality(ColumnBinding col, const LogicalType& col_type,
                           std::string col_name, const Value& constant);

  // Records a tight range bound (`LT`, `LTE`, `GT`, `GTE`) on `col` iff
  // `col.IsValid()`, `constant` is non-NULL, `col_type == constant.Type()`,
  // and `col_type` has a total SQL comparison order matching
  // `CompareNonNullPgValues`. Updates contradictions and pins a constant if
  // `lower_bound == upper_bound` with both inclusive (`col >= C AND col <= C`).
  bool AddRangeBound(ColumnBinding col, const LogicalType& col_type,
                     std::string col_name, BinaryOp op, const Value& constant);

  // Inspects a single predicate `expr`; if it is a direct same-type
  // `BoundBinaryExpr(EQ)` between two `BoundColumnRefExpr`s or a
  // `BoundColumnRefExpr` and a non-NULL `BoundConstantExpr`, records it and
  // returns `true`.
  bool AddPredicateEquality(const BoundExpr& expr);

  // Superset of `AddPredicateEquality`: additionally records direct same-type
  // `LT` / `LTE` / `GT` / `GTE` comparisons between a `BoundColumnRefExpr` and
  // a non-NULL `BoundConstantExpr` (in either operand orientation).
  bool AddPredicateConstraint(const BoundExpr& expr);

  // Returns the canonical class ID for `b`, or `std::nullopt` if `b` is absent.
  [[nodiscard]] std::optional<size_t> FindClassId(
      ColumnBinding b) const noexcept;

  // Returns `true` iff `a` and `b` belong to the same equivalence class (or
  // `a == b` and valid).
  [[nodiscard]] bool AreEquivalent(ColumnBinding a,
                                   ColumnBinding b) const noexcept;

  // Returns the canonical `EquivalenceClass` for `class_id` (or `nullptr`).
  [[nodiscard]] const EquivalenceClass* GetClass(
      size_t class_id) const noexcept;

  // Returns deterministic sorted root class IDs of all active classes.
  [[nodiscard]] std::vector<size_t> ActiveClassIds() const;

  // Returns `true` iff any class in this set contains contradictory constants
  // or inconsistent range bounds.
  [[nodiscard]] bool HasAnyContradiction() const noexcept;

  [[nodiscard]] bool Empty() const noexcept { return binding_to_id_.empty(); }

 private:
  size_t FindRoot(size_t id) const noexcept;
  size_t EnsureBinding(ColumnBinding b, LogicalType type, std::string name);
  void AddConstantToClass(size_t root_id, const Value& constant);
  void MergeLowerBound(size_t root_id, const EcRangeBound& bound);
  void MergeUpperBound(size_t root_id, const EcRangeBound& bound);
  void CheckClassContradiction(size_t root_id);

  ankerl::unordered_dense::map<ColumnBinding, size_t> binding_to_id_;
  mutable std::vector<size_t> parent_;
  std::vector<EquivalenceClass> classes_;
};

// Pass 5 of the logical optimizer pipeline: derives transitive constant filters
// across `INNER` regions and one-way outer/semi/anti joins, pushing derived
// filters down to base relations for `IndexSelection`.
[[nodiscard]] std::unique_ptr<LogicalPlanNode> ApplyEquivalenceClassesInPlan(
    std::unique_ptr<LogicalPlanNode> plan);
[[nodiscard]] std::unique_ptr<LogicalPlanNode> ApplyEquivalenceClassesInPlan(
    std::unique_ptr<LogicalPlanNode> plan, bool* changed);

}  // namespace rocksql
