#pragma once

// =============================================================================
// optimizer/selectivity_internal.hpp — Internal Selectivity TU Declarations
// =============================================================================
//
// Private to `src/optimizer/selectivity_*.cpp`. Declares the scalar statistics
// helpers, canonical encoding, lookup traits, and cross-unit utilities shared
// across `selectivity_scalar.cpp`, `selectivity_extended.cpp`, and
// `selectivity_join_index.cpp`.
// =============================================================================

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "binder/bound_expr.hpp"
#include "catalog/catalog.hpp"
#include "optimizer/selectivity_estimator.hpp"

namespace rocksql::optimizer_detail {

// Result of coercing a comparison constant to a column's `LogicalType` before
// querying `ColumnStats` (`mcv`, `histogram_bounds`, `min_val`, `max_val`).
struct CoercedStatComparison {
  enum class Kind : uint8_t {
    EXACT,                 // Safe coerced `value` + possibly adjusted `op`
    ALWAYS_FALSE,          // Predicate can never match any row of `col_type`
    ALWAYS_TRUE_NON_NULL,  // Predicate matches every non-NULL row of `col_type`
    UNCOERCIBLE,           // Cannot safely coerce (e.g. timezone-dependent)
  };

  Kind kind = Kind::UNCOERCIBLE;
  Value value;
  BinaryOp op = BinaryOp::EQ;
};

struct ColumnIntervalAccum {
  std::optional<Value> low_val;
  bool low_inc = true;

  std::optional<Value> high_val;
  bool high_inc = true;

  bool contradictory = false;
  bool touched = false;
};

// -----------------------------------------------------------------------------
// Unified Lookup Traits (Physical `col_idx` vs Logical `ColumnBinding`)
// -----------------------------------------------------------------------------

struct PhysicalColLookup {
  using Key = uint32_t;
  using Map = std::vector<ColumnStatSource>;

  static bool ExtractKey(const BoundColumnRefExpr& ref, Key* out) noexcept {
    *out = ref.col_idx;
    return true;
  }

  static const ColumnStatSource* Find(Key key, const Map& sources) noexcept {
    return (key < sources.size()) ? &sources[key] : nullptr;
  }

  static ColumnStatSource* FindMut(Key key, Map* sources) noexcept {
    return (sources != nullptr && key < sources->size()) ? &(*sources)[key]
                                                         : nullptr;
  }

  template <typename Fn>
  static void ForEachSource(const Map& sources, Fn&& fn) {
    for (const ColumnStatSource& src : sources) {
      fn(src);
    }
  }

  static double EstimateAndConjuncts(
      const std::vector<const BoundExpr*>& conjuncts, const Map& sources,
      SelectivityConfig sel_cfg) {
    return EstimateAndConjunctsSelectivityPhysical(conjuncts, sources, sel_cfg);
  }
};

struct LogicalColLookup {
  using Key = ColumnBinding;
  using Map = LogicalColumnStatMap;

  static bool ExtractKey(const BoundColumnRefExpr& ref, Key* out) noexcept {
    if (!ref.binding.IsValid()) {
      return false;
    }
    *out = ref.binding;
    return true;
  }

  static const ColumnStatSource* Find(Key key, const Map& sources) noexcept {
    if (!key.IsValid()) {
      return nullptr;
    }
    const auto it = sources.find(key);
    return (it != sources.end()) ? &it->second : nullptr;
  }

  static ColumnStatSource* FindMut(Key key, Map* sources) noexcept {
    if (sources == nullptr || !key.IsValid()) {
      return nullptr;
    }
    const auto it = sources->find(key);
    return (it != sources->end()) ? &it->second : nullptr;
  }

  template <typename Fn>
  static void ForEachSource(const Map& sources, Fn&& fn) {
    for (const auto& [binding, src] : sources) {
      (void)binding;
      fn(src);
    }
  }

  static double EstimateAndConjuncts(
      const std::vector<const BoundExpr*>& conjuncts, const Map& sources,
      SelectivityConfig sel_cfg) {
    return EstimateAndConjunctsSelectivityLogical(conjuncts, sources, sel_cfg);
  }
};

// -----------------------------------------------------------------------------
// Scalar Statistics Helpers (defined in `selectivity_scalar.cpp`)
// -----------------------------------------------------------------------------

[[nodiscard]] std::string EncodeCanonicalAsc(const Value& v);
[[nodiscard]] int CompareCanonicalAsc(const Value& a, const Value& b);

[[nodiscard]] CoercedStatComparison CoerceConstantToColumnTypeForStats(
    const Value& constant, LogicalType col_type, BinaryOp op);

[[nodiscard]] LogicalType InferStatColumnType(
    const ColumnStatSource& src) noexcept;
[[nodiscard]] double InferTableRows(const ColumnStatSource& src) noexcept;
[[nodiscard]] double SumMcvFrequencies(const ColumnStats& cs) noexcept;

[[nodiscard]] double EstimateColumnEqualitySelectivity(const ColumnStats& cs,
                                                       LogicalType col_type,
                                                       const Value& constant,
                                                       double table_rows);

[[nodiscard]] double EstimateColumnRangeSelectivity(
    const ColumnStats& cs, LogicalType col_type,
    const std::optional<Value>& low, bool low_inc,
    const std::optional<Value>& high, bool high_inc, double table_rows);

[[nodiscard]] bool AccumulateRangeBound(const ColumnStatSource& src,
                                        BinaryOp op, const Value& constant,
                                        ColumnIntervalAccum* acc);

[[nodiscard]] bool HasLocalColumnRef(const BoundExpr* expr) noexcept;

[[nodiscard]] double EstimateDynamicComparisonSelectivity(
    BinaryOp op, const ColumnStats* cs) noexcept;

[[nodiscard]] double EstimatePrefixLikeSelectivity(
    std::string_view pattern, const ColumnStats* cs) noexcept;

[[nodiscard]] std::optional<double> TryEstimateTextPrefixRangeSelectivity(
    const std::optional<IndexKeyBound>& range_low,
    const std::optional<IndexKeyBound>& range_high,
    const ColumnStats* cs) noexcept;

[[nodiscard]] std::optional<Value> ResolveConstantOrSampleParam(
    const BoundExpr* expr, const std::vector<Value>* sample_params);

// -----------------------------------------------------------------------------
// Extended Stats Helper (defined in `selectivity_extended.cpp`)
// -----------------------------------------------------------------------------

void FilterExtendedStatsForTable(const TableCatalogEntry& table,
                                 TableStats* stats);

}  // namespace rocksql::optimizer_detail
