// =============================================================================
// optimizer/cbo/selectivity_scalar.cpp — Single-Column Scalar & Range Selectivity
// =============================================================================
//
// Implements canonical value encoding, cross-type statistics coercion, MCV
// equality lookup, strictly monotonic Equi-Depth Histogram CDF interpolation,
// range interval merging, dynamic/prefix-LIKE heuristics, and PSP parameter
// constant resolution.
// =============================================================================

#include "optimizer/cbo/selectivity_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "common/base/text_utils.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_internal.hpp"
#include "storage/key_codec.hpp"

namespace rocksql::optimizer_detail {
namespace {

std::optional<double> NumericLikeToDouble(const Value& v) noexcept {
  if (v.IsNull()) {
    return std::nullopt;
  }
  switch (v.Type().id) {
    case TypeId::INT4:
      return static_cast<double>(v.GetInt4());
    case TypeId::INT8:
      return static_cast<double>(v.GetInt8());
    case TypeId::FLOAT8: {
      const double d = v.GetFloat8();
      return std::isfinite(d) ? std::optional<double>{d} : std::nullopt;
    }
    case TypeId::NUMERIC: {
      const double scaled = static_cast<double>(v.GetNumeric());
      const double denom = std::pow(10.0, static_cast<int>(v.Type().scale));
      if (denom <= 0.0 || !std::isfinite(scaled)) {
        return std::nullopt;
      }
      return scaled / denom;
    }
    case TypeId::DATE:
      return static_cast<double>(v.GetDate());
    case TypeId::TIMESTAMP:
      return static_cast<double>(v.GetTimestamp());
    case TypeId::TIMESTAMPTZ:
      return static_cast<double>(v.GetTimestampTz());
    case TypeId::INTERVAL:
      return static_cast<double>(IntervalTotalUsecs(v.GetInterval()));
    case TypeId::BOOLEAN:
    case TypeId::TEXT:
    case TypeId::UUID:
    case TypeId::BYTEA:
    case TypeId::JSONB:
    case TypeId::JSONPATH:
    case TypeId::VECTOR:
    case TypeId::GEOMETRY:
    case TypeId::ARRAY:
    case TypeId::STRUCT:
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return std::nullopt;
  }
  return std::nullopt;
}

}  // namespace

// Encodes `v` into its canonical MemComparable ascending key so value
// comparisons match `AnalyzeSingleTable` and index ordering identically.
std::string EncodeCanonicalAsc(const Value& v) {
  std::string out;
  KeyCodec::EncodeValueAsc(v, &out);
  return out;
}

int CompareCanonicalAsc(const Value& a, const Value& b) {
  const std::string ea = EncodeCanonicalAsc(a);
  const std::string eb = EncodeCanonicalAsc(b);
  if (ea < eb)
    return -1;
  if (ea > eb)
    return 1;
  return 0;
}

namespace {

// Resolves `col <op> val` when `val` lies strictly below the column's domain
// minimum (`is_above == false`) or strictly above the maximum (`is_above`).
CoercedStatComparison ResolveOutOfDomainOp(BinaryOp op,
                                           bool is_above) noexcept {
  switch (op) {
    case BinaryOp::EQ:
      return {CoercedStatComparison::Kind::ALWAYS_FALSE, Value{}, op};
    case BinaryOp::NEQ:
      return {CoercedStatComparison::Kind::ALWAYS_TRUE_NON_NULL, Value{}, op};
    case BinaryOp::LT:
    case BinaryOp::LTE:
      return {is_above ? CoercedStatComparison::Kind::ALWAYS_TRUE_NON_NULL
                       : CoercedStatComparison::Kind::ALWAYS_FALSE,
              Value{}, op};
    case BinaryOp::GT:
    case BinaryOp::GTE:
      return {is_above ? CoercedStatComparison::Kind::ALWAYS_FALSE
                       : CoercedStatComparison::Kind::ALWAYS_TRUE_NON_NULL,
              Value{}, op};
    default:
      return {CoercedStatComparison::Kind::UNCOERCIBLE, Value{}, op};
  }
}

// Resolves `integer_col <op> fractional_double` by snapping non-integral
// bounds to the tightest integer boundary (`col < 3.5` -> `col <= 3`,
// `col > 3.5` -> `col >= 4`, `col = 3.5` -> `ALWAYS_FALSE`).
CoercedStatComparison CoerceDoubleToIntColumn(double d, LogicalType col_type,
                                              BinaryOp op) {
  if (std::isnan(d)) {
    return {CoercedStatComparison::Kind::UNCOERCIBLE, Value{}, op};
  }

  const double min_d =
      (col_type.id == TypeId::INT4)
          ? static_cast<double>(std::numeric_limits<int32_t>::min())
          : -9223372036854775808.0;
  // Note: `2^63` (`9223372036854775808.0`) is strictly above `INT64_MAX`.
  const double max_d =
      (col_type.id == TypeId::INT4)
          ? static_cast<double>(std::numeric_limits<int32_t>::max())
          : 9223372036854774784.0;

  if (d < min_d) {
    return ResolveOutOfDomainOp(op, /*is_above=*/false);
  }
  if (d > max_d) {
    return ResolveOutOfDomainOp(op, /*is_above=*/true);
  }

  const double floored = std::floor(d);
  const bool is_integral = (floored == d);

  auto make_int_val = [&](int64_t v) -> Value {
    return (col_type.id == TypeId::INT4)
               ? Value::MakeInt4(static_cast<int32_t>(v))
               : Value::MakeInt8(v);
  };

  if (is_integral) {
    return {CoercedStatComparison::Kind::EXACT,
            make_int_val(static_cast<int64_t>(floored)), op};
  }

  switch (op) {
    case BinaryOp::EQ:
      return {CoercedStatComparison::Kind::ALWAYS_FALSE, Value{}, op};
    case BinaryOp::NEQ:
      return {CoercedStatComparison::Kind::ALWAYS_TRUE_NON_NULL, Value{}, op};
    case BinaryOp::LT:
    case BinaryOp::LTE:
      return {CoercedStatComparison::Kind::EXACT,
              make_int_val(static_cast<int64_t>(floored)), BinaryOp::LTE};
    case BinaryOp::GT:
    case BinaryOp::GTE:
      return {CoercedStatComparison::Kind::EXACT,
              make_int_val(static_cast<int64_t>(std::ceil(d))), BinaryOp::GTE};
    default:
      return {CoercedStatComparison::Kind::UNCOERCIBLE, Value{}, op};
  }
}

// Exact integer power-of-ten helper for fixed-point `NUMERIC` rescaling.
Int128 Pow10Int128(uint8_t exp) noexcept {
  Int128 r = 1;
  for (uint8_t i = 0; i < exp; ++i) {
    r *= 10;
  }
  return r;
}

// Exact fixed-point coercion of a `NUMERIC(p, s)` constant against an `INT4` or
// `INT8` column using `__int128` arithmetic (avoiding IEEE-754 53-bit `double`
// rounding on large 64-bit integers like `INT64_MAX`).
CoercedStatComparison CoerceNumericToIntColumn(const Value& constant,
                                               LogicalType col_type,
                                               BinaryOp op) {
  const Int128 scaled = constant.GetNumeric();
  const uint8_t scale = constant.Type().scale;
  const Int128 denom = Pow10Int128(scale);

  Int128 q = scaled / denom;
  const Int128 rem = scaled % denom;
  const bool is_integral = (rem == 0);

  // Mathematical floor & ceil of `scaled / denom`:
  //   - If `rem > 0`: `floor = q`, `ceil = q + 1`.
  //   - If `rem < 0`: `floor = q - 1`, `ceil = q`.
  const Int128 floor_i = (rem < 0) ? (q - 1) : q;
  const Int128 ceil_i = (rem > 0) ? (q + 1) : q;

  const Int128 min_i =
      (col_type.id == TypeId::INT4)
          ? static_cast<Int128>(std::numeric_limits<int32_t>::min())
          : static_cast<Int128>(std::numeric_limits<int64_t>::min());
  const Int128 max_i =
      (col_type.id == TypeId::INT4)
          ? static_cast<Int128>(std::numeric_limits<int32_t>::max())
          : static_cast<Int128>(std::numeric_limits<int64_t>::max());

  if (ceil_i < min_i || (is_integral && q < min_i)) {
    return ResolveOutOfDomainOp(op, /*is_above=*/false);
  }
  if (floor_i > max_i || (is_integral && q > max_i)) {
    return ResolveOutOfDomainOp(op, /*is_above=*/true);
  }

  auto make_int_val = [&](Int128 v) -> Value {
    return (col_type.id == TypeId::INT4)
               ? Value::MakeInt4(static_cast<int32_t>(v))
               : Value::MakeInt8(static_cast<int64_t>(v));
  };

  if (is_integral) {
    return {CoercedStatComparison::Kind::EXACT, make_int_val(q), op};
  }

  // Strictly fractional value inside `[min_i, max_i]` (note: `floor_i < min_i`
  // or `ceil_i > max_i` can still occur for `min_i - 0.5` or `max_i + 0.5`).
  switch (op) {
    case BinaryOp::EQ:
      return {CoercedStatComparison::Kind::ALWAYS_FALSE, Value{}, op};
    case BinaryOp::NEQ:
      return {CoercedStatComparison::Kind::ALWAYS_TRUE_NON_NULL, Value{}, op};
    case BinaryOp::LT:
    case BinaryOp::LTE:
      if (floor_i < min_i) {
        return ResolveOutOfDomainOp(op, /*is_above=*/false);
      }
      return {CoercedStatComparison::Kind::EXACT, make_int_val(floor_i),
              BinaryOp::LTE};
    case BinaryOp::GT:
    case BinaryOp::GTE:
      if (ceil_i > max_i) {
        return ResolveOutOfDomainOp(op, /*is_above=*/true);
      }
      return {CoercedStatComparison::Kind::EXACT, make_int_val(ceil_i),
              BinaryOp::GTE};
    default:
      return {CoercedStatComparison::Kind::UNCOERCIBLE, Value{}, op};
  }
}

}  // namespace

// Safely coerces `constant` to `col_type` before encoding via
// `KeyCodec::EncodeValueAsc` so cross-type comparisons unwrapped from
// `BoundCastExpr` (e.g. `INT4 col = 5000000000::INT8`, `INT4 col < 3.5`, or
// `NUMERIC(10, 2) col = 12.34::NUMERIC(18, 6)`) never compare incompatible
// MemComparable encodings.
CoercedStatComparison CoerceConstantToColumnTypeForStats(
    const Value& constant, const LogicalType& col_type, BinaryOp op) {
  if (constant.IsNull() || col_type.id == TypeId::INVALID ||
      col_type.id == TypeId::SQL_NULL) {
    return {CoercedStatComparison::Kind::UNCOERCIBLE, Value{}, op};
  }

  const LogicalType ctype = constant.Type();
  if (ctype.id == col_type.id) {
    if (col_type.id != TypeId::NUMERIC || ctype.scale == col_type.scale) {
      return {CoercedStatComparison::Kind::EXACT, constant, op};
    }

    // Exact fixed-point rescaling between `NUMERIC(p1, s1)` and `NUMERIC(p2, s2)`.
    const Int128 src_scaled = constant.GetNumeric();
    const Int128 max_abs = Pow10Int128(col_type.precision) - 1;
    const Int128 min_val = -max_abs;

    if (ctype.scale < col_type.scale) {
      // Scaling UP: always exact unless multiplying by `10^(diff)` overflows
      // `col_type.precision`.
      const uint8_t diff = static_cast<uint8_t>(col_type.scale - ctype.scale);
      const Int128 factor = Pow10Int128(diff);
      const Int128 limit = max_abs / factor;
      if (src_scaled > limit) {
        return ResolveOutOfDomainOp(op, /*is_above=*/true);
      }
      if (src_scaled < -limit) {
        return ResolveOutOfDomainOp(op, /*is_above=*/false);
      }
      return {CoercedStatComparison::Kind::EXACT,
              Value::MakeNumeric(src_scaled * factor, col_type.precision,
                                 col_type.scale),
              op};
    }

    // Scaling DOWN (`ctype.scale > col_type.scale`): compute exact floor & ceil
    // at `col_type.scale` so range bounds snap tightly and overflow resolves
    // cleanly via `ResolveOutOfDomainOp`.
    const uint8_t diff = static_cast<uint8_t>(ctype.scale - col_type.scale);
    const Int128 denom = Pow10Int128(diff);
    const Int128 q = src_scaled / denom;
    const Int128 rem = src_scaled % denom;
    const bool is_exact = (rem == 0);
    const Int128 floor_s = (rem < 0) ? (q - 1) : q;
    const Int128 ceil_s = (rem > 0) ? (q + 1) : q;

    if (ceil_s < min_val || (is_exact && q < min_val)) {
      return ResolveOutOfDomainOp(op, /*is_above=*/false);
    }
    if (floor_s > max_abs || (is_exact && q > max_abs)) {
      return ResolveOutOfDomainOp(op, /*is_above=*/true);
    }

    if (is_exact) {
      return {CoercedStatComparison::Kind::EXACT,
              Value::MakeNumeric(q, col_type.precision, col_type.scale), op};
    }

    switch (op) {
      case BinaryOp::EQ:
        return {CoercedStatComparison::Kind::ALWAYS_FALSE, Value{}, op};
      case BinaryOp::NEQ:
        return {CoercedStatComparison::Kind::ALWAYS_TRUE_NON_NULL, Value{}, op};
      case BinaryOp::LT:
      case BinaryOp::LTE:
        if (floor_s < min_val) {
          return ResolveOutOfDomainOp(op, /*is_above=*/false);
        }
        return {CoercedStatComparison::Kind::EXACT,
                Value::MakeNumeric(floor_s, col_type.precision, col_type.scale),
                BinaryOp::LTE};
      case BinaryOp::GT:
      case BinaryOp::GTE:
        if (ceil_s > max_abs) {
          return ResolveOutOfDomainOp(op, /*is_above=*/true);
        }
        return {CoercedStatComparison::Kind::EXACT,
                Value::MakeNumeric(ceil_s, col_type.precision, col_type.scale),
                BinaryOp::GTE};
      default:
        return {CoercedStatComparison::Kind::UNCOERCIBLE, Value{}, op};
    }
  }

  // `INT4` column compared against `INT8` / `FLOAT8` / `NUMERIC`.
  if (col_type.id == TypeId::INT4) {
    if (ctype.id == TypeId::INT8) {
      const int64_t v = constant.GetInt8();
      if (v < std::numeric_limits<int32_t>::min()) {
        return ResolveOutOfDomainOp(op, /*is_above=*/false);
      }
      if (v > std::numeric_limits<int32_t>::max()) {
        return ResolveOutOfDomainOp(op, /*is_above=*/true);
      }
      return {CoercedStatComparison::Kind::EXACT,
              Value::MakeInt4(static_cast<int32_t>(v)), op};
    }
    if (ctype.id == TypeId::NUMERIC) {
      return CoerceNumericToIntColumn(constant, col_type, op);
    }
    if (const auto d = NumericLikeToDouble(constant); d.has_value()) {
      return CoerceDoubleToIntColumn(*d, col_type, op);
    }
    return {CoercedStatComparison::Kind::UNCOERCIBLE, Value{}, op};
  }

  // `INT8` column compared against `INT4` / `FLOAT8` / `NUMERIC`.
  if (col_type.id == TypeId::INT8) {
    if (ctype.id == TypeId::INT4) {
      return {CoercedStatComparison::Kind::EXACT,
              Value::MakeInt8(static_cast<int64_t>(constant.GetInt4())), op};
    }
    if (ctype.id == TypeId::NUMERIC) {
      return CoerceNumericToIntColumn(constant, col_type, op);
    }
    if (const auto d = NumericLikeToDouble(constant); d.has_value()) {
      return CoerceDoubleToIntColumn(*d, col_type, op);
    }
    return {CoercedStatComparison::Kind::UNCOERCIBLE, Value{}, op};
  }

  // `FLOAT8` column compared against `INT4` / `INT8` / `NUMERIC`.
  if (col_type.id == TypeId::FLOAT8 &&
      (ctype.id == TypeId::INT4 || ctype.id == TypeId::INT8 ||
       ctype.id == TypeId::NUMERIC)) {
    if (const auto d = NumericLikeToDouble(constant); d.has_value()) {
      return {CoercedStatComparison::Kind::EXACT, Value::MakeFloat8(*d), op};
    }
    return {CoercedStatComparison::Kind::UNCOERCIBLE, Value{}, op};
  }

  // `NUMERIC` column compared against `INT4` / `INT8`.
  if (col_type.id == TypeId::NUMERIC &&
      (ctype.id == TypeId::INT4 || ctype.id == TypeId::INT8)) {
    auto cast_res = constant.CastTo(col_type);
    if (cast_res.ok()) {
      return {CoercedStatComparison::Kind::EXACT, std::move(cast_res).value(),
              op};
    }
    const int64_t v =
        (ctype.id == TypeId::INT4) ? constant.GetInt4() : constant.GetInt8();
    return ResolveOutOfDomainOp(op, /*is_above=*/v >= 0);
  }

  // Timezone-dependent `TIMESTAMPTZ <-> DATE/TIMESTAMP` and other disparate
  // pairs fall back safely to default selectivity.
  return {CoercedStatComparison::Kind::UNCOERCIBLE, Value{}, op};
}

// Infers a column's `LogicalType` from `ColumnStatSource` (preferring
// `src.col_type`, falling back to `min_val` / `mcv` / `histogram_bounds` for
// direct unit-test callers that populate `col_stats` without `col_type`).
LogicalType InferStatColumnType(const ColumnStatSource& src) noexcept {
  if (src.col_type.id != TypeId::INVALID &&
      src.col_type.id != TypeId::SQL_NULL) {
    return src.col_type;
  }
  if (src.col_stats != nullptr) {
    const ColumnStats& cs = *src.col_stats;
    if (cs.min_val.has_value())
      return cs.min_val->Type();
    if (cs.max_val.has_value())
      return cs.max_val->Type();
    if (!cs.mcv.empty())
      return cs.mcv.front().value.Type();
    if (!cs.histogram_bounds.empty())
      return cs.histogram_bounds.front().Type();
  }
  return LogicalType{TypeId::INVALID};
}

double InferTableRows(const ColumnStatSource& src) noexcept {
  if (src.table_stats != nullptr) {
    LiveTableStatsView view;
    view.base = src.table_stats;
    view.live_row_delta = src.live_row_delta;
    const uint64_t eff = view.EffectiveRowCount();
    if (eff > 0) {
      return static_cast<double>(eff);
    }
    if (src.table_stats->row_count > 0) {
      return 1.0;
    }
  }
  return CostModel::kDefaultTableRows;
}

double SumMcvFrequencies(const ColumnStats& cs) noexcept {
  double sum = 0.0;
  for (const McvEntry& entry : cs.mcv) {
    sum += entry.freq;
  }
  return sum;
}

namespace {

// Intra-bucket interpolation factor `t in [0.0, 1.0]` for `lo < val < hi`.
// Uses linear numeric interpolation for numeric/temporal types (guarded
// against `Inf`/`NaN` subtraction overflow) and common-prefix 8-byte
// big-endian interpolation for `TEXT`, `BYTEA`, and `UUID`.
double InterpolateInsideBucket(const Value& lo, const Value& hi,
                               const Value& val, std::string_view enc_lo,
                               std::string_view enc_hi,
                               std::string_view enc_v) noexcept {
  const auto lo_d = NumericLikeToDouble(lo);
  const auto hi_d = NumericLikeToDouble(hi);
  const auto val_d = NumericLikeToDouble(val);
  if (lo_d.has_value() && hi_d.has_value() && val_d.has_value()) {
    const double span = *hi_d - *lo_d;
    if (std::isfinite(*lo_d) && std::isfinite(*hi_d) && std::isfinite(*val_d) &&
        std::isfinite(span) && span > 0.0) {
      return std::clamp((*val_d - *lo_d) / span, 0.0, 1.0);
    }
    return 0.5;
  }

  // Strip the longest common byte prefix shared by `(enc_lo, enc_hi, enc_v)`
  // and map the next 8 bytes into big-endian `uint64_t` for smooth monotonic
  // interpolation on `TEXT`, `BYTEA`, and `UUID` buckets.
  const size_t min_len = std::min({enc_lo.size(), enc_hi.size(), enc_v.size()});
  size_t prefix = 0;
  while (prefix < min_len && enc_lo[prefix] == enc_hi[prefix] &&
         enc_lo[prefix] == enc_v[prefix]) {
    ++prefix;
  }

  auto read_be64 = [](std::string_view s, size_t offset) noexcept -> uint64_t {
    uint64_t acc = 0;
    for (size_t i = 0; i < 8; ++i) {
      const uint8_t b =
          (offset + i < s.size()) ? static_cast<uint8_t>(s[offset + i]) : 0;
      acc = (acc << 8) | static_cast<uint64_t>(b);
    }
    return acc;
  };

  const uint64_t u_lo = read_be64(enc_lo, prefix);
  const uint64_t u_hi = read_be64(enc_hi, prefix);
  const uint64_t u_v = read_be64(enc_v, prefix);
  if (u_hi > u_lo && u_v >= u_lo && u_v <= u_hi) {
    return static_cast<double>(u_v - u_lo) / static_cast<double>(u_hi - u_lo);
  }
  return 0.5;
}

// Strictly monotonic equi-depth histogram CDF returning the estimated fraction
// in `[0.0, 1.0]` of non-MCV rows satisfying `< val` (`!inclusive`) or `<= val`
// (`inclusive`).
//
// When `encoded_bounds` is 1:1 aligned with `bounds` (populated once by
// `ColumnStats::BuildEncodedCaches()`), binary search compares directly against
// pre-encoded MemComparable bytes with zero per-query encoding allocations.
//
// Invariant: for any `(v1, inc1) <= (v2, inc2)`, `HistCdf(v1, inc1) <=
// HistCdf(v2, inc2)` ALWAYS holds (including duplicate-bound plateaus). Never
// add a point-mass bump inside `HistCdf`; handle single-point `[x, x]` and
// closed-endpoint floors outside `HistCdf` at the interval level.
double HistCdf(std::span<const Value> bounds,
               std::span<const std::string> encoded_bounds, const Value& val,
               std::string_view enc_v, bool inclusive) {
  if (bounds.size() < 2) {
    return 0.5;
  }

  const size_t bucket_count = bounds.size() - 1;
  const double b_d = static_cast<double>(bucket_count);
  const bool has_encoded = (encoded_bounds.size() == bounds.size());

  // Locate `[lo_idx, hi_idx)`: the contiguous range of bounds equal to `val`.
  size_t lo_idx = 0;
  size_t hi_idx = bounds.size();
  if (has_encoded) {
    const auto lo_it =
        std::lower_bound(encoded_bounds.begin(), encoded_bounds.end(), enc_v,
                         [](const std::string& b, std::string_view target) {
                           return std::string_view(b) < target;
                         });
    lo_idx = static_cast<size_t>(lo_it - encoded_bounds.begin());

    const auto hi_it =
        std::upper_bound(lo_it, encoded_bounds.end(), enc_v,
                         [](std::string_view target, const std::string& b) {
                           return target < std::string_view(b);
                         });
    hi_idx = static_cast<size_t>(hi_it - encoded_bounds.begin());
  } else {
    {
      size_t l = 0;
      size_t r = bounds.size();
      while (l < r) {
        const size_t mid = l + (r - l) / 2;
        if (EncodeCanonicalAsc(bounds[mid]) < enc_v) {
          l = mid + 1;
        } else {
          r = mid;
        }
      }
      lo_idx = l;
    }
    {
      size_t l = lo_idx;
      size_t r = bounds.size();
      while (l < r) {
        const size_t mid = l + (r - l) / 2;
        if (EncodeCanonicalAsc(bounds[mid]) <= enc_v) {
          l = mid + 1;
        } else {
          r = mid;
        }
      }
      hi_idx = l;
    }
  }

  if (lo_idx == 0 && hi_idx == 0) {
    return 0.0;
  }
  if (lo_idx == bounds.size()) {
    return 1.0;
  }

  if (lo_idx < hi_idx) {
    // Exact hit on one or more equal bounds `bounds[lo_idx .. hi_idx - 1]`.
    if (inclusive) {
      if (hi_idx == bounds.size()) {
        return 1.0;
      }
      return static_cast<double>(hi_idx - 1) / b_d;
    }
    return static_cast<double>(lo_idx) / b_d;
  }

  // Strictly inside bucket `k = lo_idx - 1` (`bounds[k] < val < bounds[k + 1]`).
  const size_t k = lo_idx - 1;
  if (has_encoded) {
    const double t = InterpolateInsideBucket(bounds[k], bounds[k + 1], val,
                                             encoded_bounds[k],
                                             encoded_bounds[k + 1], enc_v);
    return std::clamp((static_cast<double>(k) + t) / b_d, 0.0, 1.0);
  }
  const std::string enc_lo = EncodeCanonicalAsc(bounds[k]);
  const std::string enc_hi = EncodeCanonicalAsc(bounds[k + 1]);
  const double t = InterpolateInsideBucket(bounds[k], bounds[k + 1], val,
                                           enc_lo, enc_hi, enc_v);
  return std::clamp((static_cast<double>(k) + t) / b_d, 0.0, 1.0);
}

}  // namespace

// Unified MCV-aware equality selectivity `col = constant` shared across
// physical filters, logical filters, and `EstimateSingleRangeSelectivity`.
double EstimateColumnEqualitySelectivity(const ColumnStats& cs,
                                         const LogicalType& col_type,
                                         const Value& constant,
                                         double table_rows) {
  if (constant.IsNull()) {
    return 0.0;
  }

  const double non_null = std::clamp(1.0 - cs.null_frac, 0.0, 1.0);
  if (non_null <= 0.0) {
    return 0.0;
  }

  const CoercedStatComparison coerced =
      CoerceConstantToColumnTypeForStats(constant, col_type, BinaryOp::EQ);
  if (coerced.kind == CoercedStatComparison::Kind::ALWAYS_FALSE) {
    return 0.0;
  }
  if (coerced.kind == CoercedStatComparison::Kind::ALWAYS_TRUE_NON_NULL) {
    return non_null;
  }
  if (coerced.kind == CoercedStatComparison::Kind::UNCOERCIBLE) {
    const double ndv = static_cast<double>(std::max<uint64_t>(1, cs.ndv));
    return std::clamp(non_null / ndv, 0.0, 1.0);
  }

  const std::string target_enc = EncodeCanonicalAsc(coerced.value);

  // 1. Check MCV list first for an exact canonical hit using pre-encoded keys
  //    when cached (zero per-entry re-encoding).
  const bool has_encoded_mcv = (cs.encoded_mcv_keys.size() == cs.mcv.size());
  double sum_mcv = 0.0;
  for (size_t i = 0; i < cs.mcv.size(); ++i) {
    const McvEntry& entry = cs.mcv[i];
    sum_mcv += entry.freq;
    const bool matched = has_encoded_mcv
                             ? (cs.encoded_mcv_keys[i] == target_enc)
                             : (EncodeCanonicalAsc(entry.value) == target_enc);
    if (matched) {
      return std::clamp(entry.freq, 0.0, 1.0);
    }
  }

  // 2. Non-MCV residual mass distributed uniformly over remaining NDV.
  const double rem_mass = std::max(0.0, non_null - sum_mcv);
  if (rem_mass <= 1e-12) {
    // All distinct values were captured inside `cs.mcv` and `constant` missed.
    return 0.0;
  }

  const double rem_ndv = std::max(
      1.0, static_cast<double>(cs.ndv) - static_cast<double>(cs.mcv.size()));
  double sel = rem_mass / rem_ndv;

  // PostgreSQL rule: a non-MCV value cannot be estimated as MORE common than
  // the least-frequent MCV entry.
  if (!cs.mcv.empty()) {
    sel = std::min(sel, cs.mcv.back().freq);
  }

  // Out-of-domain constant falls outside `[min_val, max_val]`: scale down to a
  // tiny floor so index lookups win cleanly while keeping non-zero safety.
  if (cs.min_val.has_value() && cs.max_val.has_value()) {
    const bool below_min = cs.encoded_min_key.has_value()
                               ? (target_enc < *cs.encoded_min_key)
                               : (target_enc < EncodeCanonicalAsc(*cs.min_val));
    const bool above_max = cs.encoded_max_key.has_value()
                               ? (target_enc > *cs.encoded_max_key)
                               : (target_enc > EncodeCanonicalAsc(*cs.max_val));
    if (below_min || above_max) {
      const double denom = std::max(1.0, table_rows);
      sel = std::min(sel, 0.5 / denom);
    }
  }

  return std::clamp(sel, 0.0, non_null);
}

// Unified MCV + Equi-Depth Histogram range selectivity for `[low, high]` over
// any of RockSQL's 13 ordered SQL types. `low` and `high` must already be
// coerced to `col_type`.
//
// Accounts for post-`ANALYZE` out-of-bounds growth via `live_ctx`:
//   1. Leading-PK columns with live watermarks beyond `bounds.back()` / below
//      `bounds.front()` linearly interpolate the out-of-bounds tail weighted
//      by `max(delta_frac, 1 / max(2, rem_ndv))`.
//   2. Non-PK columns (or tables with `live_row_delta > 0`) allocate tail
//      probability from `delta_frac` blended smoothly with in-histogram mass.
//   3. Unchanged tables (`live_row_delta <= 0`) preserve a tiny non-zero floor
//      for strictly out-of-bounds ranges (when `mcv_match == 0`), while
//      statically contradictory intervals (`x < 5 AND x > 10`) still prune to
//      exact `0.0`.
double EstimateColumnRangeSelectivity(const ColumnStats& cs,
                                      LogicalType col_type,
                                      const std::optional<Value>& low,
                                      bool low_inc,
                                      const std::optional<Value>& high,
                                      bool high_inc, double table_rows,
                                      const LiveColumnRangeContext& live_ctx) {
  const double non_null = std::clamp(1.0 - cs.null_frac, 0.0, 1.0);
  if (non_null <= 0.0) {
    return 0.0;
  }

  const std::optional<std::string> enc_lo =
      low.has_value() ? std::optional<std::string>{EncodeCanonicalAsc(*low)}
                      : std::nullopt;
  const std::optional<std::string> enc_hi =
      high.has_value() ? std::optional<std::string>{EncodeCanonicalAsc(*high)}
                       : std::nullopt;

  // Check contradictory or degenerate single-point intervals `[x, x]`.
  if (enc_lo.has_value() && enc_hi.has_value()) {
    if (*enc_lo > *enc_hi || (*enc_lo == *enc_hi && (!low_inc || !high_inc))) {
      return 0.0;
    }
    if (*enc_lo == *enc_hi && low_inc && high_inc) {
      return EstimateColumnEqualitySelectivity(cs, col_type, *low, table_rows);
    }
  }

  // 1. Exact MCV contribution: sum frequencies of every MCV inside `[low, high]`
  //    using pre-encoded canonical keys when cached.
  const bool has_encoded_mcv = (cs.encoded_mcv_keys.size() == cs.mcv.size());
  double sum_mcv = 0.0;
  double mcv_match = 0.0;
  for (size_t i = 0; i < cs.mcv.size(); ++i) {
    const McvEntry& entry = cs.mcv[i];
    sum_mcv += entry.freq;
    std::string enc_fallback;
    std::string_view enc_e;
    if (has_encoded_mcv) {
      enc_e = cs.encoded_mcv_keys[i];
    } else {
      enc_fallback = EncodeCanonicalAsc(entry.value);
      enc_e = enc_fallback;
    }
    if (enc_lo.has_value()) {
      if (enc_e < *enc_lo || (!low_inc && enc_e == *enc_lo)) {
        continue;
      }
    }
    if (enc_hi.has_value()) {
      if (enc_e > *enc_hi || (!high_inc && enc_e == *enc_hi)) {
        continue;
      }
    }
    mcv_match += entry.freq;
  }

  // 2. Remaining non-MCV mass via unified Equi-Depth Histogram CDF over either
  //    persisted `histogram_bounds` (>= 2) or a synthetic zero-allocation
  //    2-bound `{min_val, max_val}` span covering all 13 ordered SQL types
  //    (including `TEXT`, `BYTEA`, `UUID`, `JSONB`, `INT8`, `NUMERIC`, and
  //    temporal types).
  const double rem_mass = std::max(0.0, non_null - sum_mcv);
  double hist_sel = 0.0;

  const double base_rows =
      std::max(1.0, (live_ctx.base_table_rows > 0.0) ? live_ctx.base_table_rows
                                                     : table_rows);
  const double positive_delta =
      (live_ctx.live_row_delta > 0)
          ? static_cast<double>(live_ctx.live_row_delta)
          : 0.0;
  const double eff_rows = std::max(base_rows, base_rows + positive_delta);
  const double delta_frac =
      (eff_rows > base_rows)
          ? std::clamp((eff_rows - base_rows) / eff_rows, 0.0, 0.999999)
          : 0.0;
  const double rem_ndv = std::max(
      1.0, static_cast<double>(cs.ndv) - static_cast<double>(cs.mcv.size()));
  const double oob_static_floor =
      std::min(0.001, 1.0 / std::max(100.0, base_rows));

  // Extracts the leading primary-key column `Value` and its exact encoded
  // byte prefix from a live PK suffix watermark (handling both single-column
  // and composite PKs because `KeyCodec::EncodeValueAsc` is prefix-free).
  auto decode_live_pk = [&](const std::string* pk_key, Value* out_val,
                            std::string_view* out_enc) -> bool {
    if (pk_key == nullptr || pk_key->empty()) {
      return false;
    }
    std::string_view cursor(*pk_key);
    auto decoded = KeyCodec::DecodeValueAsc(col_type, &cursor);
    if (!decoded.ok() || decoded.value().IsNull()) {
      return false;
    }
    const size_t lead_len = pk_key->size() - cursor.size();
    if (lead_len == 0) {
      return false;
    }
    *out_val = std::move(decoded).value();
    *out_enc = std::string_view(pk_key->data(), lead_len);
    return true;
  };

  // Applies out-of-bounds tail selectivity past `[enc_first, enc_last]` given
  // the in-domain fraction `hist_frac`, domain endpoint values `(first_val,
  // last_val)`, and their canonical encodings `(enc_first, enc_last)`.
  auto apply_oob_tail_adjustment =
      [&](double hist_frac, const Value& first_val, const Value& last_val,
          std::string_view enc_first, std::string_view enc_last) -> double {
    if (!enc_lo.has_value() && !enc_hi.has_value()) {
      return hist_frac;
    }

    const bool extends_above = !enc_hi.has_value() || (*enc_hi > enc_last);
    const bool extends_below = !enc_lo.has_value() || (*enc_lo < enc_first);
    const bool strictly_above =
        enc_lo.has_value() &&
        (*enc_lo > enc_last || (!low_inc && *enc_lo == enc_last));
    const bool strictly_below =
        enc_hi.has_value() &&
        (*enc_hi < enc_first || (!high_inc && *enc_hi == enc_first));

    Value live_max_val;
    std::string_view enc_live_max;
    const bool has_live_max_pk =
        decode_live_pk(live_ctx.live_max_pk_key, &live_max_val, &enc_live_max);
    const bool has_live_above =
        extends_above && has_live_max_pk && (enc_live_max > enc_last);

    Value live_min_val;
    std::string_view enc_live_min;
    const bool has_live_min_pk =
        decode_live_pk(live_ctx.live_min_pk_key, &live_min_val, &enc_live_min);
    const bool has_live_below =
        extends_below && has_live_min_pk && (enc_live_min < enc_first);

    double oob_above = 0.0;
    if (extends_above) {
      if (has_live_above) {
        const double tail_weight =
            std::max(delta_frac, 1.0 / std::max(2.0, eff_rows));
        const double tail_point_step = std::min(
            0.5, 1.0 / std::max(2.0, positive_delta > 0.0 ? positive_delta
                                                          : eff_rows));

        double lo_pos = 0.0;
        if (enc_lo.has_value() && *enc_lo > enc_last) {
          if (*enc_lo > enc_live_max || (!low_inc && *enc_lo == enc_live_max)) {
            lo_pos = 1.0;
          } else if (*enc_lo == enc_live_max) {
            lo_pos = 1.0 - tail_point_step;
          } else {
            lo_pos = InterpolateInsideBucket(last_val, live_max_val, *low,
                                             enc_last, enc_live_max, *enc_lo);
          }
        }

        double hi_pos = 1.0;
        if (enc_hi.has_value()) {
          if (*enc_hi > enc_live_max || (high_inc && *enc_hi == enc_live_max)) {
            hi_pos = 1.0;
          } else if (*enc_hi == enc_live_max) {
            hi_pos = 1.0 - tail_point_step;
          } else {
            hi_pos = InterpolateInsideBucket(last_val, live_max_val, *high,
                                             enc_last, enc_live_max, *enc_hi);
          }
        }

        const double tail_span = std::clamp(hi_pos - lo_pos, 0.0, 1.0);
        if (tail_span > 0.0) {
          oob_above = tail_weight * tail_span;
        } else if (strictly_above && mcv_match == 0.0) {
          oob_above = std::min(0.001, 1.0 / std::max(100.0, eff_rows));
        }
      } else if (!has_live_max_pk && delta_frac > 0.0) {
        // Non-PK column (no exact live upper watermark): allocate heuristic
        // tail probability from `delta_frac`. When `has_live_max_pk` is true
        // with `enc_live_max <= enc_last`, we know zero post-`ANALYZE` rows
        // exceeded `enc_last`, so `oob_above` remains 0.0.
        const double scale = !enc_hi.has_value() ? 0.5 : 0.25;
        oob_above = strictly_above
                        ? std::max(delta_frac * scale, oob_static_floor)
                        : (delta_frac * scale);
      } else if (strictly_above && mcv_match == 0.0) {
        oob_above = std::min(0.001, 1.0 / std::max(100.0, eff_rows));
      }
    }

    double oob_below = 0.0;
    if (extends_below) {
      if (has_live_below) {
        const double tail_weight =
            std::max(delta_frac, 1.0 / std::max(2.0, eff_rows));
        const double tail_point_step = std::min(
            0.5, 1.0 / std::max(2.0, positive_delta > 0.0 ? positive_delta
                                                          : eff_rows));

        double lo_pos = 0.0;
        if (enc_lo.has_value()) {
          if (*enc_lo < enc_live_min || (low_inc && *enc_lo == enc_live_min)) {
            lo_pos = 0.0;
          } else if (*enc_lo == enc_live_min) {
            lo_pos = tail_point_step;
          } else {
            lo_pos = InterpolateInsideBucket(live_min_val, first_val, *low,
                                             enc_live_min, enc_first, *enc_lo);
          }
        }

        double hi_pos = 1.0;
        if (enc_hi.has_value() && *enc_hi < enc_first) {
          if (*enc_hi < enc_live_min ||
              (!high_inc && *enc_hi == enc_live_min)) {
            hi_pos = 0.0;
          } else if (*enc_hi == enc_live_min) {
            hi_pos = tail_point_step;
          } else {
            hi_pos = InterpolateInsideBucket(live_min_val, first_val, *high,
                                             enc_live_min, enc_first, *enc_hi);
          }
        }

        const double tail_span = std::clamp(hi_pos - lo_pos, 0.0, 1.0);
        if (tail_span > 0.0) {
          oob_below = tail_weight * tail_span;
        } else if (strictly_below && mcv_match == 0.0) {
          oob_below = std::min(0.001, 1.0 / std::max(100.0, eff_rows));
        }
      } else if (!has_live_min_pk && delta_frac > 0.0) {
        // Non-PK column (no exact live lower watermark): allocate heuristic
        // tail probability from `delta_frac`. When `has_live_min_pk` is true
        // with `enc_live_min >= enc_first`, we know zero post-`ANALYZE` rows
        // fell below `enc_first`, so `oob_below` remains 0.0.
        const double scale = !enc_lo.has_value() ? 0.5 : 0.25;
        oob_below = strictly_below
                        ? std::max(delta_frac * scale, oob_static_floor)
                        : (delta_frac * scale);
      } else if (strictly_below && mcv_match == 0.0) {
        oob_below = std::min(0.001, 1.0 / std::max(100.0, eff_rows));
      }
    }

    if ((extends_above || extends_below) &&
        (delta_frac > 0.0 || has_live_above || has_live_below)) {
      return std::clamp(hist_frac * (1.0 - delta_frac) + oob_above + oob_below,
                        0.0, 1.0);
    }

    // Table has not grown since `ANALYZE` (`live_row_delta <= 0`) and query is
    // strictly outside the histogram domain with no MCV match: preserve a tiny
    // non-zero floor without breaking contradiction pruning (`x < 5 AND x > 10`).
    if ((strictly_above || strictly_below) && hist_frac == 0.0 &&
        mcv_match == 0.0) {
      return oob_static_floor;
    }

    return hist_frac;
  };

  auto estimate_hist_range_fraction =
      [&](std::span<const Value> bounds,
          std::span<const std::string> encoded_bounds) {
        const double cdf_lo = low.has_value() ? HistCdf(bounds, encoded_bounds,
                                                        *low, *enc_lo, !low_inc)
                                              : 0.0;
        const double cdf_hi =
            high.has_value()
                ? HistCdf(bounds, encoded_bounds, *high, *enc_hi, high_inc)
                : 1.0;
        double hist_frac = std::clamp(cdf_hi - cdf_lo, 0.0, 1.0);

        const bool has_enc = (encoded_bounds.size() == bounds.size());
        std::string first_fallback;
        std::string last_fallback;
        const std::string_view enc_first =
            has_enc ? std::string_view(encoded_bounds.front())
                    : std::string_view(first_fallback =
                                           EncodeCanonicalAsc(bounds.front()));
        const std::string_view enc_last =
            has_enc ? std::string_view(encoded_bounds.back())
                    : std::string_view(last_fallback =
                                           EncodeCanonicalAsc(bounds.back()));

        // Apply closed-endpoint floor strictly OUTSIDE `HistCdf` when an
        // inclusive endpoint touches `[bounds.front(), bounds.back()]` so
        // `col <= bounds.front()` or `col >= bounds.back()` never degenerates
        // to 0.0 while preserving strict `HistCdf` monotonicity everywhere.
        if (hist_frac == 0.0) {
          const bool lo_hits = enc_lo.has_value() && low_inc &&
                               *enc_lo >= enc_first && *enc_lo <= enc_last &&
                               (!enc_hi.has_value() || *enc_lo <= *enc_hi);
          const bool hi_hits = enc_hi.has_value() && high_inc &&
                               *enc_hi >= enc_first && *enc_hi <= enc_last &&
                               (!enc_lo.has_value() || *enc_lo <= *enc_hi);
          if (lo_hits || hi_hits) {
            hist_frac = std::min(1.0, 1.0 / rem_ndv);
          }
        }

        return apply_oob_tail_adjustment(hist_frac, bounds.front(),
                                         bounds.back(), enc_first, enc_last);
      };

  auto default_range_fallback = [&]() noexcept {
    const double def_frac = (low.has_value() && high.has_value())
                                ? (CostModel::kDefaultRangeSelectivity *
                                   CostModel::kDefaultRangeSelectivity)
                                : CostModel::kDefaultRangeSelectivity;
    return rem_mass * def_frac;
  };

  if (rem_mass > 1e-12) {
    if (cs.histogram_bounds.size() >= 2) {
      hist_sel =
          rem_mass * estimate_hist_range_fraction(cs.histogram_bounds,
                                                  cs.encoded_histogram_bounds);
    } else if (cs.min_val.has_value() && cs.max_val.has_value() &&
               !cs.min_val->IsNull() && !cs.max_val->IsNull() &&
               cs.min_val->Type() == col_type &&
               cs.max_val->Type() == col_type) {
      const std::string enc_min = cs.encoded_min_key.has_value()
                                      ? *cs.encoded_min_key
                                      : EncodeCanonicalAsc(*cs.min_val);
      const std::string enc_max = cs.encoded_max_key.has_value()
                                      ? *cs.encoded_max_key
                                      : EncodeCanonicalAsc(*cs.max_val);

      if (enc_min > enc_max) {
        // Inverted/corrupt manual stats: never feed unsorted bounds into
        // binary-search `HistCdf`.
        hist_sel = default_range_fallback();
      } else if (enc_min == enc_max) {
        // Degenerate single-point domain `[v, v]`: check interval membership
        // directly using canonical byte order, then apply out-of-bounds tail
        // adjustment when post-`ANALYZE` rows arrived beyond `v`.
        const bool lo_ok = !enc_lo.has_value() || enc_min > *enc_lo ||
                           (low_inc && enc_min == *enc_lo);
        const bool hi_ok = !enc_hi.has_value() || enc_min < *enc_hi ||
                           (high_inc && enc_min == *enc_hi);
        const double base_frac = (lo_ok && hi_ok) ? 1.0 : 0.0;
        hist_sel =
            rem_mass * apply_oob_tail_adjustment(base_frac, *cs.min_val,
                                                 *cs.max_val, enc_min, enc_max);
      } else {
        const std::array<Value, 2> synth_bounds{*cs.min_val, *cs.max_val};
        const std::array<std::string, 2> synth_enc{enc_min, enc_max};
        hist_sel =
            rem_mass * estimate_hist_range_fraction(synth_bounds, synth_enc);
      }
    } else {
      hist_sel = default_range_fallback();
    }
  } else if (delta_frac > 0.0 || live_ctx.live_min_pk_key != nullptr ||
             live_ctx.live_max_pk_key != nullptr) {
    // Column was MCV-saturated (`rem_mass <= 1e-12`) at last `ANALYZE`, but
    // post-`ANALYZE` rows have since arrived. Blend existing MCV probability
    // with out-of-bounds tail probability when querying beyond `[min, max]`
    // so newly inserted out-of-range values never collapse to `0.0`.
    std::optional<Value> dom_min;
    std::optional<Value> dom_max;
    std::string enc_min;
    std::string enc_max;
    bool has_dom = false;

    if (cs.min_val.has_value() && cs.max_val.has_value() &&
        !cs.min_val->IsNull() && !cs.max_val->IsNull() &&
        cs.min_val->Type() == col_type && cs.max_val->Type() == col_type) {
      dom_min = *cs.min_val;
      dom_max = *cs.max_val;
      enc_min = cs.encoded_min_key.has_value()
                    ? *cs.encoded_min_key
                    : EncodeCanonicalAsc(*cs.min_val);
      enc_max = cs.encoded_max_key.has_value()
                    ? *cs.encoded_max_key
                    : EncodeCanonicalAsc(*cs.max_val);
      has_dom = (enc_min <= enc_max);
    } else if (!cs.mcv.empty()) {
      for (size_t i = 0; i < cs.mcv.size(); ++i) {
        const std::string key = has_encoded_mcv
                                    ? cs.encoded_mcv_keys[i]
                                    : EncodeCanonicalAsc(cs.mcv[i].value);
        if (!has_dom || key < enc_min) {
          enc_min = key;
          dom_min = cs.mcv[i].value;
        }
        if (!has_dom || key > enc_max) {
          enc_max = key;
          dom_max = cs.mcv[i].value;
        }
        has_dom = true;
      }
    }

    if (has_dom) {
      const bool extends_above = !enc_hi.has_value() || (*enc_hi > enc_max);
      const bool extends_below = !enc_lo.has_value() || (*enc_lo < enc_min);
      if (extends_above || extends_below) {
        const double oob_frac = apply_oob_tail_adjustment(
            /*hist_frac=*/0.0, *dom_min, *dom_max, enc_min, enc_max);
        return std::clamp(mcv_match * (1.0 - delta_frac) + non_null * oob_frac,
                          0.0, non_null);
      }
    }
  }

  return std::clamp(mcv_match + hist_sel, 0.0, non_null);
}

// Merges a coerced range bound `(op, val)` into `acc`. Returns `false` if the
// bound could not be coerced and should be estimated independently instead.
bool AccumulateRangeBound(const ColumnStatSource& src, BinaryOp op,
                          const Value& constant, ColumnIntervalAccum* acc) {
  const LogicalType col_type = InferStatColumnType(src);
  const CoercedStatComparison coerced =
      CoerceConstantToColumnTypeForStats(constant, col_type, op);
  if (coerced.kind == CoercedStatComparison::Kind::UNCOERCIBLE) {
    return false;
  }
  if (coerced.kind == CoercedStatComparison::Kind::ALWAYS_FALSE) {
    acc->domain.MarkContradicted();
    acc->touched = true;
    return true;
  }
  if (coerced.kind == CoercedStatComparison::Kind::ALWAYS_TRUE_NON_NULL) {
    // Still rejects NULL rows via the column's `non_null` mass!
    acc->touched = true;
    return true;
  }

  acc->touched = true;
  if (coerced.op == BinaryOp::GT || coerced.op == BinaryOp::GTE) {
    acc->domain.TightenLower(coerced.value, coerced.op == BinaryOp::GTE);
  } else {
    acc->domain.TightenUpper(coerced.value, coerced.op == BinaryOp::LTE);
  }
  return true;
}

namespace {

template <typename ExprT>
bool HasLocalColumnRefT(const ExprT* expr) noexcept {
  using ET = ExprTraits<ExprT>;
  return expr != nullptr && ET::Any(*expr, [](const ExprT& node) {
           return node.kind == ET::Kind::COLUMN_REF;
         });
}

template <typename ExprT>
std::optional<double> TryEstimateTextPrefixRangeSelectivityT(
    const std::optional<IndexKeyBoundT<ExprT>>& range_low,
    const std::optional<IndexKeyBoundT<ExprT>>& range_high,
    const ColumnStats* cs) noexcept {
  using ET = ExprTraits<ExprT>;
  if (!range_low.has_value() || !range_low->inclusive ||
      range_low->expr == nullptr ||
      range_low->expr->kind != ET::Kind::CONSTANT) {
    return std::nullopt;
  }

  const Value& lo_val =
      static_cast<const typename ET::Constant&>(*range_low->expr).value;
  if (lo_val.IsNull() || lo_val.Type().id != TypeId::TEXT ||
      lo_val.GetText().empty()) {
    return std::nullopt;
  }

  const std::string& prefix = lo_val.GetText();
  const std::string expected_upper = KeyCodec::PrefixUpperBound(prefix);

  bool matches_prefix_upper = false;
  if (expected_upper.empty()) {
    matches_prefix_upper = !range_high.has_value();
  } else if (range_high.has_value() && !range_high->inclusive &&
             range_high->expr != nullptr &&
             range_high->expr->kind == ET::Kind::CONSTANT) {
    const Value& hi_val =
        static_cast<const typename ET::Constant&>(*range_high->expr).value;
    matches_prefix_upper = !hi_val.IsNull() &&
                           hi_val.Type().id == TypeId::TEXT &&
                           hi_val.GetText() == expected_upper;
  }

  if (!matches_prefix_upper) {
    return std::nullopt;
  }

  const double non_null =
      (cs != nullptr) ? std::clamp(1.0 - cs->null_frac, 0.0, 1.0) : 1.0;
  const double ndv = (cs != nullptr)
                         ? static_cast<double>(std::max<uint64_t>(1, cs->ndv))
                         : (1.0 / CostModel::kDefaultEqSelectivity);
  const size_t prefix_len = std::min<size_t>(prefix.size(), 6);
  const double heuristic =
      0.25 * std::pow(0.5, static_cast<double>(prefix_len));
  const double floor_sel = 1.0 / ndv;
  return std::clamp(non_null * std::max(floor_sel, heuristic), 0.0, 1.0);
}

template <typename ExprT>
std::optional<Value> ResolveConstantOrSampleParamT(
    const ExprT* expr, const std::vector<Value>* sample_params) {
  using ET = ExprTraits<ExprT>;
  if (expr == nullptr) {
    return std::nullopt;
  }

  switch (expr->kind) {
    case ET::Kind::CONSTANT:
      return static_cast<const typename ET::Constant&>(*expr).value;

    case ET::Kind::PARAM: {
      if (sample_params == nullptr) {
        return std::nullopt;
      }
      const auto& param = static_cast<const typename ET::Param&>(*expr);
      const uint32_t idx = param.param_idx;
      if (idx < 1 || idx > sample_params->size()) {
        return std::nullopt;
      }
      const Value& val = (*sample_params)[idx - 1];
      if (val.IsNull()) {
        return Value::Null(param.return_type);
      }
      if (val.Type() != param.return_type) {
        // Mirror `EvalParam`: rescale `NUMERIC(p, s)` parameters to the bound
        // target typmod and reject any other mismatched sample parameter type.
        if (val.Type().id == TypeId::NUMERIC &&
            param.return_type.id == TypeId::NUMERIC) {
          auto rescaled = val.CastTo(param.return_type, /*tz=*/nullptr);
          if (!rescaled.ok()) {
            return std::nullopt;
          }
          return std::move(rescaled).value();
        }
        return std::nullopt;
      }
      return val;
    }

    case ET::Kind::CAST: {
      const auto& cast = static_cast<const typename ET::Cast&>(*expr);
      auto inner =
          ResolveConstantOrSampleParamT<ExprT>(cast.arg.get(), sample_params);
      if (!inner.has_value()) {
        return std::nullopt;
      }
      auto cast_res = inner->CastTo(cast.return_type, /*tz=*/nullptr);
      if (!cast_res.ok()) {
        return std::nullopt;
      }
      return std::move(cast_res).value();
    }

    case ET::Kind::UNARY: {
      const auto& unary = static_cast<const typename ET::Unary&>(*expr);
      auto inner =
          ResolveConstantOrSampleParamT<ExprT>(unary.arg.get(), sample_params);
      if (!inner.has_value()) {
        return std::nullopt;
      }
      if (inner->IsNull()) {
        return Value::Null(unary.return_type);
      }
      if (inner->Type().id != unary.return_type.id) {
        return std::nullopt;
      }
      if (unary.op == UnaryOp::PLUS) {
        if (!unary.return_type.IsNumeric() &&
            unary.return_type.id != TypeId::INTERVAL) {
          return std::nullopt;
        }
        if (inner->Type() != unary.return_type) {
          auto rescaled = inner->CastTo(unary.return_type, /*tz=*/nullptr);
          if (!rescaled.ok()) {
            return std::nullopt;
          }
          return std::move(rescaled).value();
        }
        return inner;
      }

      switch (unary.return_type.id) {
        case TypeId::INT4: {
          const int32_t v = inner->GetInt4();
          if (v == std::numeric_limits<int32_t>::min()) {
            return std::nullopt;
          }
          return Value::MakeInt4(-v);
        }
        case TypeId::INT8: {
          const int64_t v = inner->GetInt8();
          if (v == std::numeric_limits<int64_t>::min()) {
            return std::nullopt;
          }
          return Value::MakeInt8(-v);
        }
        case TypeId::FLOAT8:
          return Value::MakeFloat8(-inner->GetFloat8());
        case TypeId::NUMERIC: {
          constexpr Int128 kMinInt128 = static_cast<Int128>(UInt128{1} << 127);
          const Int128 v = inner->GetNumeric();
          if (v == kMinInt128) {
            return std::nullopt;
          }
          const LogicalType t = inner->Type();
          Value neg = Value::MakeNumeric(-v, t.precision, t.scale);
          if (t != unary.return_type) {
            auto rescaled = neg.CastTo(unary.return_type, /*tz=*/nullptr);
            if (!rescaled.ok()) {
              return std::nullopt;
            }
            return std::move(rescaled).value();
          }
          return neg;
        }
        case TypeId::INTERVAL: {
          const PgInterval iv = inner->GetInterval();
          if (iv.months == std::numeric_limits<int32_t>::min() ||
              iv.days == std::numeric_limits<int32_t>::min() ||
              iv.usecs == std::numeric_limits<int64_t>::min()) {
            return std::nullopt;
          }
          return Value::MakeInterval(
              PgInterval{-iv.months, -iv.days, -iv.usecs});
        }
        default:
          return std::nullopt;
      }
    }

    default:
      return std::nullopt;
  }
}

}  // namespace

bool HasLocalColumnRef(const BoundExpr* expr) noexcept {
  return HasLocalColumnRefT<BoundExpr>(expr);
}

bool HasLocalColumnRef(const PhysicalExpr* expr) noexcept {
  return HasLocalColumnRefT<PhysicalExpr>(expr);
}

// Estimates selectivity for a dynamic `col <op> <non-col expr>` comparison
// (e.g. `id = $1`, `k >= $1`, `u.id = outer#ref_id`) using `cs` when available.
double EstimateDynamicComparisonSelectivity(BinaryOp op,
                                            const ColumnStats* cs) noexcept {
  if (cs != nullptr) {
    const double non_null = std::clamp(1.0 - cs->null_frac, 0.0, 1.0);
    const double ndv = static_cast<double>(std::max<uint64_t>(1, cs->ndv));
    if (op == BinaryOp::EQ) {
      return std::clamp(non_null / ndv, 0.0, 1.0);
    }
    if (op == BinaryOp::NEQ) {
      return std::clamp(1.0 - (non_null / ndv), 0.0, 1.0);
    }
    if (op == BinaryOp::LT || op == BinaryOp::LTE || op == BinaryOp::GT ||
        op == BinaryOp::GTE) {
      return std::clamp(non_null * CostModel::kDefaultRangeSelectivity, 0.0,
                        1.0);
    }
  }

  if (op == BinaryOp::EQ) {
    return CostModel::kDefaultEqSelectivity;
  }
  if (op == BinaryOp::NEQ) {
    return 1.0 - CostModel::kDefaultEqSelectivity;
  }
  return CostModel::kDefaultRangeSelectivity;
}

// Estimates selectivity for a case-sensitive `col LIKE <const>` pattern using
// `AnalyzeLikePrefix` so longer literal prefixes receive proportionally lower
// selectivity than generic wildcard scans.
double EstimatePrefixLikeSelectivity(std::string_view pattern,
                                     const ColumnStats* cs) noexcept {
  const double non_null =
      (cs != nullptr) ? std::clamp(1.0 - cs->null_frac, 0.0, 1.0) : 1.0;
  const double ndv = (cs != nullptr)
                         ? static_cast<double>(std::max<uint64_t>(1, cs->ndv))
                         : (1.0 / CostModel::kDefaultEqSelectivity);

  const text_utils::LikePrefixAnalysis analysis =
      text_utils::AnalyzeLikePrefix(pattern);
  if (analysis.is_exact_equality) {
    return std::clamp(non_null / ndv, 0.0, 1.0);
  }
  if (!analysis.is_indexable || analysis.literal_prefix.empty()) {
    return std::clamp(non_null * CostModel::kDefaultRangeSelectivity, 0.0, 1.0);
  }

  const size_t prefix_len = std::min<size_t>(analysis.literal_prefix.size(), 6);
  const double heuristic =
      0.25 * std::pow(0.5, static_cast<double>(prefix_len));
  const double floor_sel = 1.0 / ndv;
  return std::clamp(non_null * std::max(floor_sel, heuristic), 0.0, 1.0);
}

std::optional<double> TryEstimateTextPrefixRangeSelectivity(
    const std::optional<IndexKeyBound>& range_low,
    const std::optional<IndexKeyBound>& range_high,
    const ColumnStats* cs) noexcept {
  return TryEstimateTextPrefixRangeSelectivityT<BoundExpr>(range_low,
                                                           range_high, cs);
}

std::optional<double> TryEstimateTextPrefixRangeSelectivity(
    const std::optional<PhysicalIndexKeyBound>& range_low,
    const std::optional<PhysicalIndexKeyBound>& range_high,
    const ColumnStats* cs) noexcept {
  return TryEstimateTextPrefixRangeSelectivityT<PhysicalExpr>(range_low,
                                                              range_high, cs);
}

std::optional<Value> ResolveConstantOrSampleParam(
    const BoundExpr* expr, const std::vector<Value>* sample_params) {
  return ResolveConstantOrSampleParamT<BoundExpr>(expr, sample_params);
}

std::optional<Value> ResolveConstantOrSampleParam(
    const PhysicalExpr* expr, const std::vector<Value>* sample_params) {
  return ResolveConstantOrSampleParamT<PhysicalExpr>(expr, sample_params);
}

}  // namespace rocksql::optimizer_detail

namespace rocksql {

double CostModel::EstimateColumnParamSelectivity(
    const ColumnStats& cs, const LogicalType& col_type, BinaryOp op,
    const Value& val, double table_rows,
    const LiveColumnRangeContext* live_ctx) {
  if (val.IsNull()) {
    return 0.0;
  }
  const double rows = std::max(1.0, table_rows);
  if (op == BinaryOp::EQ) {
    return std::clamp(optimizer_detail::EstimateColumnEqualitySelectivity(
                          cs, col_type, val, rows),
                      0.0, 1.0);
  }
  if (op == BinaryOp::LT || op == BinaryOp::LTE || op == BinaryOp::GT ||
      op == BinaryOp::GTE) {
    ColumnStatSource syn;
    syn.col_type = col_type;
    // Non-owning aliasing shared_ptr avoids deep-copying `ColumnStats` on hot
    // PSP bucket classification paths.
    syn.col_stats =
        std::shared_ptr<const ColumnStats>(std::shared_ptr<void>{}, &cs);
    optimizer_detail::ColumnIntervalAccum acc;
    if (!optimizer_detail::AccumulateRangeBound(syn, op, val, &acc)) {
      const double non_null = std::clamp(1.0 - cs.null_frac, 0.0, 1.0);
      return std::clamp(non_null * CostModel::kDefaultRangeSelectivity, 0.0,
                        1.0);
    }
    if (acc.contradictory()) {
      return 0.0;
    }
    const LiveColumnRangeContext ctx =
        (live_ctx != nullptr) ? *live_ctx : LiveColumnRangeContext{};
    return std::clamp(optimizer_detail::EstimateColumnRangeSelectivity(
                          cs, col_type, acc.low_val(), acc.low_inc(),
                          acc.high_val(), acc.high_inc(), rows, ctx),
                      0.0, 1.0);
  }
  return CostModel::kDefaultOtherSelectivity;
}

double CostModel::EstimateColumnRangeSelectivity(
    const ColumnStats& cs, const LogicalType& col_type, const Value& low_val,
    bool low_inc, const Value& high_val, bool high_inc, double table_rows,
    const LiveColumnRangeContext* live_ctx) {
  if (low_val.IsNull() || high_val.IsNull()) {
    return 0.0;
  }
  const double rows = std::max(1.0, table_rows);
  ColumnStatSource syn;
  syn.col_type = col_type;
  syn.col_stats =
      std::shared_ptr<const ColumnStats>(std::shared_ptr<void>{}, &cs);
  optimizer_detail::ColumnIntervalAccum acc;
  const BinaryOp lo_op = low_inc ? BinaryOp::GTE : BinaryOp::GT;
  const BinaryOp hi_op = high_inc ? BinaryOp::LTE : BinaryOp::LT;
  if (!optimizer_detail::AccumulateRangeBound(syn, lo_op, low_val, &acc) ||
      !optimizer_detail::AccumulateRangeBound(syn, hi_op, high_val, &acc)) {
    const double non_null = std::clamp(1.0 - cs.null_frac, 0.0, 1.0);
    return std::clamp(non_null * CostModel::kDefaultRangeSelectivity, 0.0, 1.0);
  }
  if (acc.contradictory()) {
    return 0.0;
  }
  const LiveColumnRangeContext ctx =
      (live_ctx != nullptr) ? *live_ctx : LiveColumnRangeContext{};
  return std::clamp(optimizer_detail::EstimateColumnRangeSelectivity(
                        cs, col_type, acc.low_val(), acc.low_inc(),
                        acc.high_val(), acc.high_inc(), rows, ctx),
                    0.0, 1.0);
}

}  // namespace rocksql
