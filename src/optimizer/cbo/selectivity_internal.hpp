#pragma once

// =============================================================================
// optimizer/cbo/selectivity_internal.hpp — Internal Selectivity TU Declarations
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
#include <utility>
#include <vector>

#include "binder/bound_expr.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "catalog/catalog.hpp"
#include "optimizer/analysis/value_domain.hpp"
#include "optimizer/cbo/selectivity_estimator.hpp"
#include "plan/physical_expr.hpp"
#include "plan/physical_expr_visitor.hpp"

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
  ValueDomain domain;
  bool touched = false;

  [[nodiscard]] bool contradictory() const noexcept {
    return domain.IsContradicted();
  }
  [[nodiscard]] std::optional<Value> low_val() const {
    return domain.lower().has_value()
               ? std::optional<Value>(domain.lower()->value)
               : std::nullopt;
  }
  [[nodiscard]] bool low_inc() const noexcept {
    return domain.lower().has_value() ? domain.lower()->inclusive : true;
  }
  [[nodiscard]] std::optional<Value> high_val() const {
    return domain.upper().has_value()
               ? std::optional<Value>(domain.upper()->value)
               : std::nullopt;
  }
  [[nodiscard]] bool high_inc() const noexcept {
    return domain.upper().has_value() ? domain.upper()->inclusive : true;
  }
};

// -----------------------------------------------------------------------------
// Expression Traits (`BoundExpr` vs `PhysicalExpr`)
// -----------------------------------------------------------------------------

template <typename ExprT>
struct ExprTraits;

template <>
struct ExprTraits<BoundExpr> {
  using Expr = BoundExpr;
  using Kind = BoundExprKind;
  using Constant = BoundConstantExpr;
  using Param = BoundParamExpr;
  using ColumnRef = BoundColumnRefExpr;
  using Unary = BoundUnaryExpr;
  using Binary = BoundBinaryExpr;
  using Bool = BoundBoolExpr;
  using NullTest = BoundNullTestExpr;
  using Cast = BoundCastExpr;
  using ScalarFunc = BoundScalarFuncExpr;
  using JsonExpr = BoundJsonExpr;
  using KeyBound = IndexKeyBound;
  using ScanRange = IndexScanRange;
  using ScanSpec = IndexScanSpec;

  template <typename Fn>
  static void Visit(const BoundExpr& expr, Fn&& fn) {
    VisitBoundExpr(expr, std::forward<Fn>(fn));
  }

  template <typename Pred>
  static bool Any(const BoundExpr& expr, Pred&& pred) {
    return AnyBoundExpr(expr, std::forward<Pred>(pred));
  }
};

template <>
struct ExprTraits<PhysicalExpr> {
  using Expr = PhysicalExpr;
  using Kind = PhysicalExprKind;
  using Constant = PhysicalConstantExpr;
  using Param = PhysicalParamExpr;
  using ColumnRef = PhysicalColumnRefExpr;
  using Unary = PhysicalUnaryExpr;
  using Binary = PhysicalBinaryExpr;
  using Bool = PhysicalBoolExpr;
  using NullTest = PhysicalNullTestExpr;
  using Cast = PhysicalCastExpr;
  using ScalarFunc = PhysicalScalarFuncExpr;
  using JsonExpr = PhysicalJsonExpr;
  using KeyBound = PhysicalIndexKeyBound;
  using ScanRange = PhysicalIndexScanRange;
  using ScanSpec = PhysicalIndexScanSpec;

  template <typename Fn>
  static void Visit(const PhysicalExpr& expr, Fn&& fn) {
    VisitPhysicalExpr(expr, std::forward<Fn>(fn));
  }

  template <typename Pred>
  static bool Any(const PhysicalExpr& expr, Pred&& pred) {
    return AnyPhysicalExpr(expr, std::forward<Pred>(pred));
  }
};

// Unwraps implicit `CAST` wrappers to inspect an underlying column reference
// for either `BoundExpr` or `PhysicalExpr`.
template <typename ExprT>
[[nodiscard]] inline const typename ExprTraits<ExprT>::ColumnRef*
UnwrapCastColumnRefT(const ExprT* expr) noexcept {
  using ET = ExprTraits<ExprT>;
  while (expr != nullptr && expr->kind == ET::Kind::CAST) {
    expr = static_cast<const typename ET::Cast*>(expr)->arg.get();
  }
  if (expr != nullptr && expr->kind == ET::Kind::COLUMN_REF) {
    return static_cast<const typename ET::ColumnRef*>(expr);
  }
  return nullptr;
}

// Flattens top-level `BoolOp::AND` conjunct trees without cloning for either
// `BoundExpr` or `PhysicalExpr`.
template <typename ExprT>
inline void CollectAndConjunctViewsT(const ExprT* expr,
                                     std::vector<const ExprT*>* out) {
  using ET = ExprTraits<ExprT>;
  if (expr == nullptr || out == nullptr) {
    return;
  }
  if (expr->kind == ET::Kind::BOOL) {
    const auto& b = static_cast<const typename ET::Bool&>(*expr);
    if (b.op == BoolOp::AND) {
      for (const auto& arg : b.args) {
        CollectAndConjunctViewsT<ExprT>(arg.get(), out);
      }
      return;
    }
  }
  out->push_back(expr);
}

// -----------------------------------------------------------------------------
// Unified Lookup Traits (Physical `col_idx` vs Logical `ColumnBinding`)
// -----------------------------------------------------------------------------

template <typename ExprT>
struct PhysicalColLookupT {
  using Expr = ExprTraits<ExprT>;
  using Key = uint32_t;
  using Map = std::vector<ColumnStatSource>;

  static bool ExtractKey(const typename Expr::ColumnRef& ref,
                         Key* out) noexcept {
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

  static double EstimateAndConjuncts(const std::vector<const ExprT*>& conjuncts,
                                     const Map& sources,
                                     SelectivityConfig sel_cfg) {
    return EstimateAndConjunctsSelectivityPhysical(conjuncts, sources, sel_cfg);
  }
};

using PhysicalColLookup = PhysicalColLookupT<BoundExpr>;
using PhysicalExprColLookup = PhysicalColLookupT<PhysicalExpr>;

struct LogicalColLookup {
  using Expr = ExprTraits<BoundExpr>;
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
    const Value& constant, const LogicalType& col_type, BinaryOp op);

[[nodiscard]] LogicalType InferStatColumnType(
    const ColumnStatSource& src) noexcept;
[[nodiscard]] double InferTableRows(const ColumnStatSource& src) noexcept;
[[nodiscard]] double SumMcvFrequencies(const ColumnStats& cs) noexcept;

[[nodiscard]] double EstimateColumnEqualitySelectivity(
    const ColumnStats& cs, const LogicalType& col_type, const Value& constant,
    double table_rows);

using rocksql::LiveColumnRangeContext;

[[nodiscard]] double EstimateColumnRangeSelectivity(
    const ColumnStats& cs, LogicalType col_type,
    const std::optional<Value>& low, bool low_inc,
    const std::optional<Value>& high, bool high_inc, double table_rows,
    const LiveColumnRangeContext& live_ctx = {});

[[nodiscard]] bool AccumulateRangeBound(const ColumnStatSource& src,
                                        BinaryOp op, const Value& constant,
                                        ColumnIntervalAccum* acc);

[[nodiscard]] bool HasLocalColumnRef(const BoundExpr* expr) noexcept;
[[nodiscard]] bool HasLocalColumnRef(const PhysicalExpr* expr) noexcept;

[[nodiscard]] double EstimateDynamicComparisonSelectivity(
    BinaryOp op, const ColumnStats* cs) noexcept;

[[nodiscard]] double EstimatePrefixLikeSelectivity(
    std::string_view pattern, const ColumnStats* cs) noexcept;

[[nodiscard]] std::optional<double> TryEstimateTextPrefixRangeSelectivity(
    const std::optional<IndexKeyBound>& range_low,
    const std::optional<IndexKeyBound>& range_high,
    const ColumnStats* cs) noexcept;

[[nodiscard]] std::optional<double> TryEstimateTextPrefixRangeSelectivity(
    const std::optional<PhysicalIndexKeyBound>& range_low,
    const std::optional<PhysicalIndexKeyBound>& range_high,
    const ColumnStats* cs) noexcept;

[[nodiscard]] std::optional<Value> ResolveConstantOrSampleParam(
    const BoundExpr* expr, const std::vector<Value>* sample_params);

[[nodiscard]] std::optional<Value> ResolveConstantOrSampleParam(
    const PhysicalExpr* expr, const std::vector<Value>* sample_params);

// JSONB structural selectivity helpers (defined in `selectivity_jsonb.cpp`).
[[nodiscard]] std::optional<double> TryEstimateJsonbOpSelectivity(
    const BoundBinaryExpr& bin, const std::vector<ColumnStatSource>& sources,
    SelectivityConfig sel_cfg);
[[nodiscard]] std::optional<double> TryEstimateJsonbOpSelectivity(
    const PhysicalBinaryExpr& bin, const std::vector<ColumnStatSource>& sources,
    SelectivityConfig sel_cfg);
[[nodiscard]] std::optional<double> TryEstimateJsonbOpSelectivity(
    const BoundBinaryExpr& bin, const LogicalColumnStatMap& sources,
    SelectivityConfig sel_cfg);

[[nodiscard]] std::optional<double> TryEstimateJsonbPathEqSelectivity(
    const BoundBinaryExpr& bin, const std::vector<ColumnStatSource>& sources,
    SelectivityConfig sel_cfg);
[[nodiscard]] std::optional<double> TryEstimateJsonbPathEqSelectivity(
    const PhysicalBinaryExpr& bin, const std::vector<ColumnStatSource>& sources,
    SelectivityConfig sel_cfg);
[[nodiscard]] std::optional<double> TryEstimateJsonbPathEqSelectivity(
    const BoundBinaryExpr& bin, const LogicalColumnStatMap& sources,
    SelectivityConfig sel_cfg);

[[nodiscard]] std::optional<double> TryEstimateJsonbFuncSelectivity(
    const BoundScalarFuncExpr& sf, const std::vector<ColumnStatSource>& sources,
    SelectivityConfig sel_cfg);
[[nodiscard]] std::optional<double> TryEstimateJsonbFuncSelectivity(
    const PhysicalScalarFuncExpr& sf,
    const std::vector<ColumnStatSource>& sources, SelectivityConfig sel_cfg);
[[nodiscard]] std::optional<double> TryEstimateJsonbFuncSelectivity(
    const BoundScalarFuncExpr& sf, const LogicalColumnStatMap& sources,
    SelectivityConfig sel_cfg);

[[nodiscard]] std::optional<double> TryEstimateJsonExprSelectivity(
    const BoundJsonExpr& je, const std::vector<ColumnStatSource>& sources,
    SelectivityConfig sel_cfg);
[[nodiscard]] std::optional<double> TryEstimateJsonExprSelectivity(
    const PhysicalJsonExpr& je, const std::vector<ColumnStatSource>& sources,
    SelectivityConfig sel_cfg);
[[nodiscard]] std::optional<double> TryEstimateJsonExprSelectivity(
    const BoundJsonExpr& je, const LogicalColumnStatMap& sources,
    SelectivityConfig sel_cfg);

// Spatial 2D grid histogram selectivity helpers (defined in
// `selectivity_spatial.cpp`).
[[nodiscard]] std::optional<double> TryEstimateSpatialFuncSelectivity(
    const BoundScalarFuncExpr& sf, const std::vector<ColumnStatSource>& sources,
    SelectivityConfig sel_cfg);
[[nodiscard]] std::optional<double> TryEstimateSpatialFuncSelectivity(
    const PhysicalScalarFuncExpr& sf,
    const std::vector<ColumnStatSource>& sources, SelectivityConfig sel_cfg);
[[nodiscard]] std::optional<double> TryEstimateSpatialFuncSelectivity(
    const BoundScalarFuncExpr& sf, const LogicalColumnStatMap& sources,
    SelectivityConfig sel_cfg);

// -----------------------------------------------------------------------------
// Extended Stats Helper (defined in `selectivity_extended.cpp`)
// -----------------------------------------------------------------------------

[[nodiscard]] std::shared_ptr<const TableStats> FilterExtendedStatsForTable(
    const TableCatalogEntry& table,
    const std::shared_ptr<const TableStats>& stats);

}  // namespace rocksql::optimizer_detail
