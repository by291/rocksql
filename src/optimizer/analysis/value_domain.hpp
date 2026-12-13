#pragma once

// =============================================================================
// optimizer/analysis/value_domain.hpp — Unified Constant-Interval & Contradiction Solver
// =============================================================================
//
// Consolidates constant scalar interval tightening, point-pinning, exclusion
// tracking (`<>`), finite `IN`-set intersection, 3VL nullability facts, and
// contradiction/implication/refutation queries across:
//   - `equivalence_class.cpp`  (transitive bound propagation & pinning)
//   - `constraint_rewrites.cpp` (3VL CHECK & NOT NULL pruning)
//   - `selectivity_{scalar,extended}.cpp` (same-column range selectivity)
//   - `index_selection.cpp` (constant bound comparisons)
//
// All comparisons use `CompareNonNullPgValues` directly (zero `KeyCodec`
// `std::string` allocations per comparison) and assume callers validate
// same-type non-NULL inputs.
//
// Visibility Invariant (enforced by `scripts/check_layer_deps.py` Rule 2x):
//   Strictly private to internal `src/optimizer/*` files (NEVER included from
//   `optimizer/optimizer.hpp` or any non-`optimizer/` file under `src/`) and
//   `tests/unit/*`.
// =============================================================================

#include <optional>
#include <vector>

#include "common/base/expr_enums.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"

namespace rocksql::optimizer_detail {

// Single-sided constant scalar bound (`col > value`, `col >= value`, etc.).
struct ScalarBound {
  Value value;
  bool inclusive = false;
};

// Returns true iff `v` is a non-NULL `FLOAT8` IEEE-754 `NaN`.
[[nodiscard]] bool IsFloatNanValue(const Value& v) noexcept;

// Returns true iff `type` supports total SQL ordering compatible with
// `CompareNonNullPgValues` (`BOOLEAN`, `INT4`, `INT8`, `FLOAT8`, `NUMERIC`,
// `TEXT`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `INTERVAL`, `UUID`, `BYTEA`;
// excludes `JSONB`, `ARRAY`, `COMPOSITE`, `SQL_NULL`, and `INVALID`).
[[nodiscard]] bool IsOrderableDomainType(const LogicalType& type) noexcept;

// Evaluates `a <op> b` for two non-NULL same-type `Value`s using
// `CompareNonNullPgValues`.
[[nodiscard]] bool EvalNonNullComparison(BinaryOp op, const Value& a,
                                         const Value& b) noexcept;

// Canonical constant-value domain for a single column or equivalence class.
// Tracks lower/upper interval bounds, exact equality pin, excluded values
// (`<>`), optional finite `IN` candidate set, and 3VL nullability facts.
class ValueDomain {
 public:
  // Tightens `col > v` / `col >= v`. Returns true iff the lower bound became
  // strictly tighter. Updates contradiction state; when `pin_singleton` is
  // true and `lower == upper` with both inclusive, pins `eq_const_`.
  bool TightenLower(const Value& v, bool inclusive,
                    bool pin_singleton = false);

  // Tightens `col < v` / `col <= v`. Returns true iff the upper bound became
  // strictly tighter. Updates contradiction state; when `pin_singleton` is
  // true and `lower == upper` with both inclusive, pins `eq_const_`.
  bool TightenUpper(const Value& v, bool inclusive,
                    bool pin_singleton = false);

  // Pins `col = v`. When `tighten_bounds` is true, also tightens both
  // `lower_` and `upper_` to `[v, v]`. Marks contradicted if an unequal
  // `eq_const_` was already pinned or `v` violates existing bounds/exclusions.
  // Returns true iff a new equality pin was recorded.
  bool AddEqual(const Value& v, bool tighten_bounds = false);

  // Records `col <> v` (deduplicated via `CompareNonNullPgValues`).
  void AddNotEqual(const Value& v);

  // Intersects an `IN (v1, v2, ...)` finite candidate set with existing
  // bounds and any prior `in_set_`. An empty intersection marks contradicted.
  void IntersectInSet(const std::vector<Value>& values);

  void MarkKnownNull() noexcept;
  void MarkKnownNotNull() noexcept;
  void MarkContradicted() noexcept { contradicted_ = true; }

  // Intersects `other` into `*this` (used when unioning equivalence classes).
  void MergeFrom(const ValueDomain& other, bool pin_singleton = false);

  // Returns true iff the accumulated facts are mutually inconsistent.
  [[nodiscard]] bool IsContradicted() const noexcept;

  // Checks `v` against `eq_const_`, `neq_consts_`, `lower_`, and `upper_`
  // ONLY (O(|neq_consts|); avoids O(|in_set|^2) during internal `in_set_`
  // scans).
  [[nodiscard]] bool ValueSatisfiesBounds(const Value& v) const noexcept;

  // Full non-NULL domain membership check including `in_set_` if present.
  [[nodiscard]] bool ValueSatisfies(const Value& v) const noexcept;

  // Returns true iff every non-NULL value satisfying this domain satisfies
  // `col <op> target`. When `IsContradicted()` is true, returns `false`
  // (matching `constraint_rewrites.cpp`'s `any_viable` tautology contract).
  [[nodiscard]] bool ImpliesComparison(BinaryOp op,
                                       const Value& target) const noexcept;

  // Returns true iff NO value satisfying this domain can satisfy
  // `col <op> target`. When `IsContradicted()` is true, returns `true`.
  [[nodiscard]] bool RefutesComparison(BinaryOp op,
                                       const Value& target) const noexcept;

  // Accessors:
  [[nodiscard]] bool is_known_null() const noexcept { return is_known_null_; }
  [[nodiscard]] bool is_known_not_null() const noexcept {
    return is_known_not_null_;
  }
  [[nodiscard]] const std::optional<Value>& eq_const() const noexcept {
    return eq_const_;
  }
  [[nodiscard]] const std::vector<Value>& neq_consts() const noexcept {
    return neq_consts_;
  }
  [[nodiscard]] const std::optional<ScalarBound>& lower() const noexcept {
    return lower_;
  }
  [[nodiscard]] const std::optional<ScalarBound>& upper() const noexcept {
    return upper_;
  }
  [[nodiscard]] const std::optional<std::vector<Value>>& in_set()
      const noexcept {
    return in_set_;
  }

 private:
  void RefreshState(bool pin_singleton);

  bool is_known_null_ = false;
  bool is_known_not_null_ = false;
  bool contradicted_ = false;
  std::optional<Value> eq_const_;
  std::vector<Value> neq_consts_;
  std::optional<ScalarBound> lower_;
  std::optional<ScalarBound> upper_;
  std::optional<std::vector<Value>> in_set_;
};

}  // namespace rocksql::optimizer_detail
