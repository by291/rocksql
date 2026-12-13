#pragma once

// =============================================================================
// common/types/value_compare.hpp — PostgreSQL Total Ordering for `Value`
// =============================================================================
//
// Single source of truth for PostgreSQL total value ordering shared across the
// optimizer (`constant_folding`, `equivalence_class`, `constraint_rewrites`,
// `index_selection`, `logical_properties`), execution operators (`Sort`,
// `HashAgg`, `MergeJoin`, `Window`, vectorized kernels), and aggregates:
//
//   - `CompareFloat8Pg`: `-Inf < finite < +Inf < NaN`, `-0.0 == +0.0`,
//     `NaN == NaN`.
//   - `CompareNonNullPgValues`: Total order across every non-NULL RockSQL
//     `Value` of matching `TypeId` (including lexicographic `ARRAY` / `STRUCT`
//     comparison where NULL elements/fields sort greater than non-NULL ones per
//     PostgreSQL `array_cmp` / `record_cmp`).
//   - `CompareSortValues`: Nullable total order honoring `is_desc` and explicit
//     `nulls_first` placement (NULL ordering is never inverted by `is_desc`).
// =============================================================================

#include <cmath>

#include "common/types/value.hpp"

namespace rocksql {

// Compares two IEEE-754 doubles using PostgreSQL total order:
//   -Inf < finite < +Inf < NaN, with -0.0 == +0.0 and NaN == NaN.
[[nodiscard]] inline int CompareFloat8Pg(double a, double b) noexcept {
  const bool a_nan = std::isnan(a);
  const bool b_nan = std::isnan(b);
  if (a_nan || b_nan) {
    return (a_nan && b_nan) ? 0 : (a_nan ? 1 : -1);
  }

  if (a < b) {
    return -1;
  }
  if (a > b) {
    return 1;
  }
  return 0;
}

// Compares two non-NULL `Value`s of identical `TypeId` (and identical scale for
// `NUMERIC`) using PostgreSQL total order. Returns `< 0`, `0`, or `> 0`.
[[nodiscard]] int CompareNonNullPgValues(const Value& a,
                                         const Value& b) noexcept;

// Compares two possibly-NULL `Value`s obeying `is_desc` and explicit
// `nulls_first` placement (NULL ordering is never flipped by `is_desc`).
[[nodiscard]] int CompareSortValues(const Value& a, const Value& b,
                                    bool is_desc, bool nulls_first) noexcept;

}  // namespace rocksql
