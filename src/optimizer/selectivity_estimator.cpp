// =============================================================================
// optimizer/selectivity_estimator.cpp — Unified Selectivity & Column Stat Utils
// =============================================================================
//
// Implements RockSQL's statistics-backed selectivity estimation once across
// both physical (`col_idx`) and logical (`ColumnBinding`) plan representations:
//   - MCV (Most Common Values) exact equality & join overlap (`eqjoinsel`)
//   - Strictly monotonic Equi-Depth Histogram CDF across all ordered SQL types
//   - Cross-type safe constant coercion & merged same-column range intervals
//   - Prefix-LIKE heuristics, pinned equality tracking, and unified join-step
//     cardinality/cost estimation
// =============================================================================

#include "optimizer/selectivity_estimator.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "common/text_utils.hpp"
#include "execution/exec_context.hpp"
#include "execution/expression_executor.hpp"
#include "function/scalar_function.hpp"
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
    case TypeId::ARRAY:
    case TypeId::STRUCT:
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return std::nullopt;
  }
  return std::nullopt;
}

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
  if (ea < eb) return -1;
  if (ea > eb) return 1;
  return 0;
}

// Result of coercing a comparison constant to a column's `LogicalType` before
// querying `ColumnStats` (`mcv`, `histogram_bounds`, `min_val`, `max_val`).
struct CoercedStatComparison {
  enum class Kind : uint8_t {
    EXACT,                // Safe coerced `value` + possibly adjusted `op`
    ALWAYS_FALSE,         // Predicate can never match any row of `col_type`
    ALWAYS_TRUE_NON_NULL, // Predicate matches every non-NULL row of `col_type`
    UNCOERCIBLE,          // Cannot safely coerce (e.g. timezone-dependent)
  };

  Kind kind = Kind::UNCOERCIBLE;
  Value value;
  BinaryOp op = BinaryOp::EQ;
};

// Resolves `col <op> val` when `val` lies strictly below the column's domain
// minimum (`is_above == false`) or strictly above the maximum (`is_above`).
CoercedStatComparison ResolveOutOfDomainOp(BinaryOp op, bool is_above) noexcept {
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

// Safely coerces `constant` to `col_type` before encoding via
// `KeyCodec::EncodeValueAsc` so cross-type comparisons unwrapped from
// `BoundCastExpr` (e.g. `INT4 col = 5000000000::INT8`, `INT4 col < 3.5`, or
// `NUMERIC(10, 2) col = 12.34::NUMERIC(18, 6)`) never compare incompatible
// MemComparable encodings.
CoercedStatComparison CoerceConstantToColumnTypeForStats(const Value& constant,
                                                         LogicalType col_type,
                                                         BinaryOp op) {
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
        return {
            CoercedStatComparison::Kind::EXACT,
            Value::MakeNumeric(floor_s, col_type.precision, col_type.scale),
            BinaryOp::LTE};
      case BinaryOp::GT:
      case BinaryOp::GTE:
        if (ceil_s > max_abs) {
          return ResolveOutOfDomainOp(op, /*is_above=*/true);
        }
        return {
            CoercedStatComparison::Kind::EXACT,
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
  if (src.col_stats.has_value()) {
    const ColumnStats& cs = *src.col_stats;
    if (cs.min_val.has_value()) return cs.min_val->Type();
    if (cs.max_val.has_value()) return cs.max_val->Type();
    if (!cs.mcv.empty()) return cs.mcv.front().value.Type();
    if (!cs.histogram_bounds.empty()) return cs.histogram_bounds.front().Type();
  }
  return LogicalType{TypeId::INVALID};
}

double InferTableRows(const ColumnStatSource& src) noexcept {
  if (src.table_stats.has_value() && src.table_stats->row_count > 0) {
    return static_cast<double>(src.table_stats->row_count);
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

// Legacy linear range interpolation over `[min_val, max_val]` for numeric and
// temporal types (used when `histogram_bounds` is empty, e.g. legacy stats).
double EstimateLegacyRangeFraction(const ColumnStats& cs,
                                   std::optional<double> low_val, bool low_inc,
                                   std::optional<double> high_val,
                                   bool high_inc) {
  const double non_null = std::clamp(1.0 - cs.null_frac, 0.0, 1.0);
  if (!cs.min_val.has_value() || !cs.max_val.has_value()) {
    if (low_val.has_value() && high_val.has_value()) {
      return non_null * CostModel::kDefaultRangeSelectivity *
             CostModel::kDefaultRangeSelectivity;
    }
    return non_null * CostModel::kDefaultRangeSelectivity;
  }

  const auto min_d = NumericLikeToDouble(*cs.min_val);
  const auto max_d = NumericLikeToDouble(*cs.max_val);
  if (!min_d.has_value() || !max_d.has_value()) {
    if (low_val.has_value() && high_val.has_value()) {
      return non_null * CostModel::kDefaultRangeSelectivity *
             CostModel::kDefaultRangeSelectivity;
    }
    return non_null * CostModel::kDefaultRangeSelectivity;
  }

  const double lo_domain = *min_d;
  const double hi_domain = *max_d;
  const double ndv = static_cast<double>(std::max<uint64_t>(1, cs.ndv));
  const double point_sel = 1.0 / ndv;

  // Degenerate single-point domain [v, v].
  if (hi_domain <= lo_domain) {
    const double lo_eff = low_val.value_or(lo_domain);
    const double hi_eff = high_val.value_or(hi_domain);
    if (lo_eff > hi_domain || hi_eff < lo_domain) {
      return 0.0;
    }
    if ((low_val.has_value() && *low_val == lo_domain && !low_inc) ||
        (high_val.has_value() && *high_val == hi_domain && !high_inc)) {
      return 0.0;
    }
    return non_null;
  }

  const double span = hi_domain - lo_domain;
  if (!std::isfinite(span) || span <= 0.0) {
    return non_null * CostModel::kDefaultRangeSelectivity;
  }

  const double lo_frac =
      low_val.has_value() ? std::clamp((*low_val - lo_domain) / span, 0.0, 1.0)
                          : 0.0;
  const double hi_frac =
      high_val.has_value()
          ? std::clamp((*high_val - lo_domain) / span, 0.0, 1.0)
          : 1.0;

  if (low_val.has_value() && high_val.has_value() &&
      (*low_val > *high_val ||
       (*low_val == *high_val && (!low_inc || !high_inc)))) {
    return 0.0;
  }
  if (low_val.has_value() &&
      (*low_val > hi_domain || (*low_val == hi_domain && !low_inc))) {
    return 0.0;
  }
  if (high_val.has_value() &&
      (*high_val < lo_domain || (*high_val == lo_domain && !high_inc))) {
    return 0.0;
  }

  double frac = std::max(0.0, hi_frac - lo_frac);
  if ((low_val.has_value() && low_inc) ||
      (high_val.has_value() && high_inc)) {
    frac = std::min(1.0, frac + point_sel);
  }
  return std::clamp(non_null * frac, 0.0, 1.0);
}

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
      const uint8_t b = (offset + i < s.size())
                            ? static_cast<uint8_t>(s[offset + i])
                            : 0;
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
// Invariant: for any `(v1, inc1) <= (v2, inc2)`, `HistCdf(v1, inc1) <=
// HistCdf(v2, inc2)` ALWAYS holds (including duplicate-bound plateaus). Never
// add a point-mass bump inside `HistCdf`; handle single-point `[x, x]` and
// closed-endpoint floors outside `HistCdf` at the interval level.
double HistCdf(const std::vector<Value>& bounds, const Value& val,
               bool inclusive) {
  if (bounds.size() < 2) {
    return 0.5;
  }

  const size_t bucket_count = bounds.size() - 1;
  const double b_d = static_cast<double>(bucket_count);
  const std::string enc_v = EncodeCanonicalAsc(val);

  // Locate `[lo_idx, hi_idx)`: the contiguous range of bounds equal to `val`.
  size_t lo_idx = 0;
  size_t hi_idx = bounds.size();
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
  const std::string enc_lo = EncodeCanonicalAsc(bounds[k]);
  const std::string enc_hi = EncodeCanonicalAsc(bounds[k + 1]);
  const double t = InterpolateInsideBucket(bounds[k], bounds[k + 1], val,
                                           enc_lo, enc_hi, enc_v);
  return std::clamp((static_cast<double>(k) + t) / b_d, 0.0, 1.0);
}

// Unified MCV-aware equality selectivity `col = constant` shared across
// physical filters, logical filters, and `EstimateSingleRangeSelectivity`.
double EstimateColumnEqualitySelectivity(const ColumnStats& cs,
                                         LogicalType col_type,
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

  // 1. Check MCV list first for an exact canonical hit.
  double sum_mcv = 0.0;
  for (const McvEntry& entry : cs.mcv) {
    sum_mcv += entry.freq;
    if (EncodeCanonicalAsc(entry.value) == target_enc) {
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
    if (target_enc < EncodeCanonicalAsc(*cs.min_val) ||
        target_enc > EncodeCanonicalAsc(*cs.max_val)) {
      const double denom = std::max(1.0, table_rows);
      sel = std::min(sel, 0.5 / denom);
    }
  }

  return std::clamp(sel, 0.0, non_null);
}

// Unified MCV + Equi-Depth Histogram range selectivity for `[low, high]` over
// any of RockSQL's 13 ordered SQL types. `low` and `high` must already be
// coerced to `col_type`.
double EstimateColumnRangeSelectivity(const ColumnStats& cs,
                                      LogicalType col_type,
                                      const std::optional<Value>& low,
                                      bool low_inc,
                                      const std::optional<Value>& high,
                                      bool high_inc, double table_rows) {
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
    if (*enc_lo > *enc_hi ||
        (*enc_lo == *enc_hi && (!low_inc || !high_inc))) {
      return 0.0;
    }
    if (*enc_lo == *enc_hi && low_inc && high_inc) {
      return EstimateColumnEqualitySelectivity(cs, col_type, *low, table_rows);
    }
  }

  // 1. Exact MCV contribution: sum frequencies of every MCV inside `[low, high]`.
  double sum_mcv = 0.0;
  double mcv_match = 0.0;
  for (const McvEntry& entry : cs.mcv) {
    sum_mcv += entry.freq;
    const std::string enc_e = EncodeCanonicalAsc(entry.value);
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

  // 2. Remaining non-MCV mass via Equi-Depth Histogram (or legacy linear
  //    `[min_val, max_val]` fallback when `histogram_bounds` is absent).
  const double rem_mass = std::max(0.0, non_null - sum_mcv);
  double hist_sel = 0.0;

  if (rem_mass > 1e-12) {
    if (cs.histogram_bounds.size() >= 2) {
      const double cdf_lo =
          low.has_value() ? HistCdf(cs.histogram_bounds, *low, !low_inc) : 0.0;
      const double cdf_hi =
          high.has_value() ? HistCdf(cs.histogram_bounds, *high, high_inc)
                           : 1.0;
      double hist_frac = std::clamp(cdf_hi - cdf_lo, 0.0, 1.0);

      // Apply closed-endpoint floor strictly OUTSIDE `HistCdf` when an
      // inclusive endpoint touches `[bounds.front(), bounds.back()]` so
      // `col <= bounds.front()` or `col >= bounds.back()` never degenerates
      // to 0.0 while preserving strict `HistCdf` monotonicity everywhere.
      if (hist_frac == 0.0) {
        const std::string enc_first =
            EncodeCanonicalAsc(cs.histogram_bounds.front());
        const std::string enc_last =
            EncodeCanonicalAsc(cs.histogram_bounds.back());
        const bool lo_hits =
            enc_lo.has_value() && low_inc && *enc_lo >= enc_first &&
            *enc_lo <= enc_last &&
            (!enc_hi.has_value() || *enc_lo <= *enc_hi);
        const bool hi_hits =
            enc_hi.has_value() && high_inc && *enc_hi >= enc_first &&
            *enc_hi <= enc_last &&
            (!enc_lo.has_value() || *enc_lo <= *enc_hi);
        if (lo_hits || hi_hits) {
          const double rem_ndv = std::max(
              1.0, static_cast<double>(cs.ndv) -
                       static_cast<double>(cs.mcv.size()));
          hist_frac = std::min(1.0, 1.0 / rem_ndv);
        }
      }

      hist_sel = rem_mass * hist_frac;
    } else {
      const std::optional<double> lo_d =
          low.has_value() ? NumericLikeToDouble(*low) : std::nullopt;
      const std::optional<double> hi_d =
          high.has_value() ? NumericLikeToDouble(*high) : std::nullopt;
      const double legacy =
          EstimateLegacyRangeFraction(cs, lo_d, low_inc, hi_d, high_inc);
      hist_sel = legacy * (rem_mass / non_null);
    }
  }

  return std::clamp(mcv_match + hist_sel, 0.0, non_null);
}

// Unified PostgreSQL `eqjoinsel` equi-join selectivity estimator for a pair of
// join columns `l_col = r_col`. Checks `pinned_constant` first (avoiding
// selectivity double-counting after EC constant pushdown), then computes exact
// MCV overlap + cross-MCV + remaining non-MCV matching when MCVs exist.

BinaryOp FlipCmpOp(BinaryOp op) noexcept {
  switch (op) {
    case BinaryOp::LT:
      return BinaryOp::GT;
    case BinaryOp::LTE:
      return BinaryOp::GTE;
    case BinaryOp::GT:
      return BinaryOp::LT;
    case BinaryOp::GTE:
      return BinaryOp::LTE;
    default:
      return op;
  }
}


struct ColumnIntervalAccum {
  std::optional<Value> low_val;
  bool low_inc = true;

  std::optional<Value> high_val;
  bool high_inc = true;

  bool contradictory = false;
  bool touched = false;
};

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
    acc->contradictory = true;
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
    const bool inc = (coerced.op == BinaryOp::GTE);
    if (!acc->low_val.has_value()) {
      acc->low_val = coerced.value;
      acc->low_inc = inc;
    } else {
      const int cmp = CompareCanonicalAsc(coerced.value, *acc->low_val);
      if (cmp > 0 || (cmp == 0 && !inc && acc->low_inc)) {
        acc->low_val = coerced.value;
        acc->low_inc = inc;
      }
    }
  } else {
    const bool inc = (coerced.op == BinaryOp::LTE);
    if (!acc->high_val.has_value()) {
      acc->high_val = coerced.value;
      acc->high_inc = inc;
    } else {
      const int cmp = CompareCanonicalAsc(coerced.value, *acc->high_val);
      if (cmp < 0 || (cmp == 0 && !inc && acc->high_inc)) {
        acc->high_val = coerced.value;
        acc->high_inc = inc;
      }
    }
  }
  return true;
}


bool HasLocalColumnRef(const BoundExpr* expr) noexcept {
  return expr != nullptr &&
         AnyBoundExpr(*expr, [](const BoundExpr& node) {
           return node.kind == BoundExprKind::COLUMN_REF;
         });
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
  const double ndv =
      (cs != nullptr) ? static_cast<double>(std::max<uint64_t>(1, cs->ndv))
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
  const double heuristic = 0.25 * std::pow(0.5, static_cast<double>(prefix_len));
  const double floor_sel = 1.0 / ndv;
  return std::clamp(non_null * std::max(floor_sel, heuristic), 0.0, 1.0);
}


std::optional<double> TryEstimateTextPrefixRangeSelectivity(
    const std::optional<IndexKeyBound>& range_low,
    const std::optional<IndexKeyBound>& range_high,
    const ColumnStats* cs) noexcept {
  if (!range_low.has_value() || !range_low->inclusive ||
      range_low->expr == nullptr ||
      range_low->expr->kind != BoundExprKind::CONSTANT) {
    return std::nullopt;
  }

  const Value& lo_val =
      static_cast<const BoundConstantExpr&>(*range_low->expr).value;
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
             range_high->expr->kind == BoundExprKind::CONSTANT) {
    const Value& hi_val =
        static_cast<const BoundConstantExpr&>(*range_high->expr).value;
    matches_prefix_upper = !hi_val.IsNull() &&
                           hi_val.Type().id == TypeId::TEXT &&
                           hi_val.GetText() == expected_upper;
  }

  if (!matches_prefix_upper) {
    return std::nullopt;
  }

  const double non_null =
      (cs != nullptr) ? std::clamp(1.0 - cs->null_frac, 0.0, 1.0) : 1.0;
  const double ndv =
      (cs != nullptr) ? static_cast<double>(std::max<uint64_t>(1, cs->ndv))
                      : (1.0 / CostModel::kDefaultEqSelectivity);
  const size_t prefix_len = std::min<size_t>(prefix.size(), 6);
  const double heuristic = 0.25 * std::pow(0.5, static_cast<double>(prefix_len));
  const double floor_sel = 1.0 / ndv;
  return std::clamp(non_null * std::max(floor_sel, heuristic), 0.0, 1.0);
}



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
};

// Resolves a constant literal, 1-based `BoundParamExpr` (when `sample_params`
// is provided for PSP selectivity-only compilation), or a pure `CAST`/`UNARY`
// wrapper over constants/params into a concrete `Value` for statistics lookup.
// Never mutates the expression tree; returns `std::nullopt` on dynamic/column
// expressions or any evaluation failure.
std::optional<Value> ResolveConstantOrSampleParam(
    const BoundExpr* expr, const std::vector<Value>* sample_params) {
  if (expr == nullptr) {
    return std::nullopt;
  }
  if (expr->kind == BoundExprKind::CONSTANT) {
    return static_cast<const BoundConstantExpr&>(*expr).value;
  }
  if (expr->kind == BoundExprKind::PARAM) {
    if (sample_params == nullptr) {
      return std::nullopt;
    }
    const uint32_t idx = static_cast<const BoundParamExpr&>(*expr).param_idx;
    if (idx < 1 || idx > sample_params->size()) {
      return std::nullopt;
    }
    return (*sample_params)[idx - 1];
  }
  if (expr->kind != BoundExprKind::CAST && expr->kind != BoundExprKind::UNARY) {
    return std::nullopt;
  }

  bool has_param = false;
  bool pure_const_or_param = true;
  VisitBoundExpr(*expr, [&](const BoundExpr& n) -> VisitControl {
    switch (n.kind) {
      case BoundExprKind::CONSTANT:
        return VisitControl::CONTINUE;
      case BoundExprKind::PARAM:
        has_param = true;
        return VisitControl::CONTINUE;
      case BoundExprKind::CAST:
      case BoundExprKind::UNARY:
        return VisitControl::CONTINUE;
      default:
        pure_const_or_param = false;
        return VisitControl::STOP;
    }
  });
  if (!pure_const_or_param || (has_param && sample_params == nullptr)) {
    return std::nullopt;
  }

  DataChunk dummy_chunk;
  dummy_chunk.Initialize(std::vector<LogicalType>{}, 1);
  dummy_chunk.SetCardinality(1);
  Vector out_vec(expr->return_type, 1);
  ExecContext eval_ctx;
  eval_ctx.params = sample_params;
  if (Status st =
          ExpressionExecutor::Evaluate(*expr, dummy_chunk, &out_vec, &eval_ctx);
      !st.ok()) {
    return std::nullopt;
  }
  return out_vec.GetValue(0);
}

template <typename Traits>
struct ColComparisonT {
  typename Traits::Key key{};
  BinaryOp op = BinaryOp::EQ;
  Value constant;
};

template <typename Traits>
std::optional<ColComparisonT<Traits>> ExtractColConstComparisonT(
    const BoundBinaryExpr& bin,
    const std::vector<Value>* sample_params = nullptr) {
  if (bin.left == nullptr || bin.right == nullptr) {
    return std::nullopt;
  }

  const BoundColumnRefExpr* col_ref = nullptr;
  std::optional<Value> const_val;
  BinaryOp op = bin.op;

  if ((col_ref = UnwrapCastColumnRef(bin.left.get())) != nullptr &&
      (const_val = ResolveConstantOrSampleParam(bin.right.get(), sample_params))
          .has_value()) {
    // `col <op> const_or_param`
  } else if ((const_val =
                  ResolveConstantOrSampleParam(bin.left.get(), sample_params))
                 .has_value() &&
             (col_ref = UnwrapCastColumnRef(bin.right.get())) != nullptr) {
    op = FlipCmpOp(bin.op);
  } else {
    return std::nullopt;
  }

  typename Traits::Key key{};
  if (!Traits::ExtractKey(*col_ref, &key)) {
    return std::nullopt;
  }
  return ColComparisonT<Traits>{key, op, std::move(*const_val)};
}

template <typename Traits>
double EstimateEqualitySelectivityT(typename Traits::Key key,
                                    const Value& constant,
                                    const typename Traits::Map& col_sources) {
  if (constant.IsNull()) {
    return 0.0;
  }
  if (const ColumnStatSource* src = Traits::Find(key, col_sources);
      src != nullptr && src->col_stats.has_value()) {
    return EstimateColumnEqualitySelectivity(*src->col_stats,
                                             InferStatColumnType(*src),
                                             constant, InferTableRows(*src));
  }
  return CostModel::kDefaultEqSelectivity;
}

template <typename Traits>
double EstimateSingleComparisonSelectivityT(
    const BoundBinaryExpr& bin, const typename Traits::Map& col_sources,
    SelectivityConfig sel_cfg = {}) {
  if (bin.op == BinaryOp::IS_DISTINCT_FROM ||
      bin.op == BinaryOp::IS_NOT_DISTINCT_FROM) {
    return (bin.op == BinaryOp::IS_NOT_DISTINCT_FROM)
               ? CostModel::kDefaultEqSelectivity
               : (1.0 - CostModel::kDefaultEqSelectivity);
  }

  auto cmp_opt = ExtractColConstComparisonT<Traits>(bin, sel_cfg.sample_params);
  if (!cmp_opt.has_value()) {
    const BoundColumnRefExpr* dyn_col = nullptr;
    BinaryOp dyn_op = bin.op;
    if ((dyn_col = UnwrapCastColumnRef(bin.left.get())) != nullptr &&
        !HasLocalColumnRef(bin.right.get())) {
      // `col <op> dynamic_expr`
    } else if ((dyn_col = UnwrapCastColumnRef(bin.right.get())) != nullptr &&
               !HasLocalColumnRef(bin.left.get())) {
      dyn_op = FlipCmpOp(bin.op);
    } else {
      dyn_col = nullptr;
    }

    const ColumnStats* dyn_cs = nullptr;
    if (dyn_col != nullptr) {
      typename Traits::Key key{};
      if (Traits::ExtractKey(*dyn_col, &key)) {
        if (const ColumnStatSource* src = Traits::Find(key, col_sources);
            src != nullptr && src->col_stats.has_value()) {
          dyn_cs = &(*src->col_stats);
        }
      }
    }
    return EstimateDynamicComparisonSelectivity(dyn_op, dyn_cs);
  }

  const ColComparisonT<Traits>& cmp = *cmp_opt;
  if (cmp.constant.IsNull()) {
    return 0.0;
  }

  const ColumnStatSource* src = Traits::Find(cmp.key, col_sources);
  const ColumnStats* cs =
      (src != nullptr && src->col_stats.has_value()) ? &(*src->col_stats)
                                                     : nullptr;

  switch (cmp.op) {
    case BinaryOp::EQ:
      return EstimateEqualitySelectivityT<Traits>(cmp.key, cmp.constant,
                                                  col_sources);

    case BinaryOp::NEQ: {
      const double non_null =
          (cs != nullptr) ? std::clamp(1.0 - cs->null_frac, 0.0, 1.0) : 1.0;
      return std::clamp(
          non_null - EstimateEqualitySelectivityT<Traits>(cmp.key, cmp.constant,
                                                          col_sources),
          0.0, 1.0);
    }

    case BinaryOp::LT:
    case BinaryOp::LTE:
    case BinaryOp::GT:
    case BinaryOp::GTE: {
      if (cs == nullptr || src == nullptr) {
        return CostModel::kDefaultRangeSelectivity;
      }
      ColumnIntervalAccum acc;
      if (!AccumulateRangeBound(*src, cmp.op, cmp.constant, &acc)) {
        return std::clamp(1.0 - cs->null_frac, 0.0, 1.0) *
               CostModel::kDefaultRangeSelectivity;
      }
      if (acc.contradictory) {
        return 0.0;
      }
      return EstimateColumnRangeSelectivity(
          *cs, InferStatColumnType(*src), acc.low_val, acc.low_inc,
          acc.high_val, acc.high_inc, InferTableRows(*src));
    }

    case BinaryOp::LIKE:
      if (bin.right != nullptr && bin.right->kind == BoundExprKind::CONSTANT &&
          cmp.constant.Type().id == TypeId::TEXT) {
        return EstimatePrefixLikeSelectivity(cmp.constant.GetText(), cs);
      }
      return CostModel::kDefaultRangeSelectivity;

    case BinaryOp::ILIKE:
    case BinaryOp::REGEX_MATCH:
    case BinaryOp::REGEX_NOT_MATCH:
    case BinaryOp::REGEX_IMATCH:
    case BinaryOp::REGEX_NOT_IMATCH:
      return CostModel::kDefaultRangeSelectivity;

    default:
      return CostModel::kDefaultOtherSelectivity;
  }
}

// =============================================================================
// Phase 4.3a Multi-Column Selectivity Engine (`MCV -> Dependencies -> Backoff`)
// =============================================================================

// Filters `stats->extended_stats` in-place to retain only entries whose
// `stat_id` exists in `table.extended_stats`, giving immediate RYOW accuracy
// for uncommitted `DROP STATISTICS` without touching global `TableStats`.
void FilterExtendedStatsForTable(const TableCatalogEntry& table,
                                 TableStats* stats) {
  if (stats == nullptr || stats->extended_stats.empty()) {
    return;
  }
  if (table.extended_stats.empty()) {
    stats->extended_stats.clear();
    return;
  }
  std::unordered_set<uint32_t> visible_ids;
  visible_ids.reserve(table.extended_stats.size());
  for (const ExtendedStatDef& def : table.extended_stats) {
    visible_ids.insert(def.stat_id);
  }
  std::erase_if(stats->extended_stats, [&](const ExtendedStatData& d) {
    return !visible_ids.contains(d.stat_id);
  });
}

// Atomic MCV-evaluable predicate on one `col_id`, or an `OR`-disjunction of
// atomic predicates (e.g., `IN (...)` or `a = 1 OR b = 2`).
struct McvAtom {
  enum class Kind : uint8_t {
    CMP,
    IS_NULL,
    IS_NOT_NULL,
    ALWAYS_FALSE,
    ALWAYS_TRUE_NON_NULL,
  };

  uint32_t col_id = 0;
  Kind kind = Kind::ALWAYS_FALSE;
  BinaryOp op = BinaryOp::EQ;
  Value value;
};

struct McvClause {
  // True if ANY atom in `or_atoms` evaluates to true on the tuple.
  std::vector<McvAtom> or_atoms;
};

bool EvalMcvAtomOnTuple(
    const McvAtom& atom,
    const std::unordered_map<uint32_t, size_t>& cid_to_slot,
    const std::vector<Value>& tuple_vals) {
  const auto it = cid_to_slot.find(atom.col_id);
  if (it == cid_to_slot.end() || it->second >= tuple_vals.size()) {
    return false;
  }
  const Value& tv = tuple_vals[it->second];

  switch (atom.kind) {
    case McvAtom::Kind::ALWAYS_FALSE:
      return false;
    case McvAtom::Kind::IS_NULL:
      return tv.IsNull();
    case McvAtom::Kind::IS_NOT_NULL:
    case McvAtom::Kind::ALWAYS_TRUE_NON_NULL:
      return !tv.IsNull();
    case McvAtom::Kind::CMP: {
      if (tv.IsNull() || atom.value.IsNull()) {
        return false;
      }
      const int cmp = CompareCanonicalAsc(tv, atom.value);
      switch (atom.op) {
        case BinaryOp::EQ:
          return cmp == 0;
        case BinaryOp::NEQ:
          return cmp != 0;
        case BinaryOp::LT:
          return cmp < 0;
        case BinaryOp::LTE:
          return cmp <= 0;
        case BinaryOp::GT:
          return cmp > 0;
        case BinaryOp::GTE:
          return cmp >= 0;
        default:
          return false;
      }
    }
  }
  return false;
}

bool EvalMcvClauseOnTuple(
    const McvClause& clause,
    const std::unordered_map<uint32_t, size_t>& cid_to_slot,
    const std::vector<Value>& tuple_vals) {
  for (const McvAtom& atom : clause.or_atoms) {
    if (EvalMcvAtomOnTuple(atom, cid_to_slot, tuple_vals)) {
      return true;
    }
  }
  return false;
}

// PostgreSQL `mcv_clauselist_selectivity`: combines exact frequency over
// matching MCV tuples with the clamped non-MCV residual `simple_sel -
// mcv_basesel <= 1.0 - mcv_totalsel`.
double EvaluateMcvSelectivity(const ExtendedStatData& ext,
                              const std::vector<const McvClause*>& clauses,
                              double simple_sel) {
  std::unordered_map<uint32_t, size_t> cid_to_slot;
  cid_to_slot.reserve(ext.col_ids.size());
  for (size_t i = 0; i < ext.col_ids.size(); ++i) {
    cid_to_slot.emplace(ext.col_ids[i], i);
  }

  double mcv_sel = 0.0;
  double mcv_basesel = 0.0;
  double mcv_totalsel = 0.0;

  for (const MultiColMcvEntry& entry : ext.mcv) {
    mcv_totalsel += entry.freq;
    bool matches = true;
    for (const McvClause* cl : clauses) {
      if (cl == nullptr ||
          !EvalMcvClauseOnTuple(*cl, cid_to_slot, entry.values)) {
        matches = false;
        break;
      }
    }
    if (matches) {
      mcv_sel += entry.freq;
      mcv_basesel += entry.base_freq;
    }
  }

  const double non_mcv_cap = std::max(0.0, 1.0 - mcv_totalsel);
  const double other_sel =
      std::clamp(simple_sel - mcv_basesel, 0.0, non_mcv_cap);
  return std::clamp(mcv_sel + other_sel, 0.0, 1.0);
}

// Exponential backoff multi-predicate combination: sorts factors `< 1.0`
// ascending (`s_0 <= s_1 <= ...`) and multiplies `s_0 * s_1^(1/2) * s_2^(1/4)
// * ...`. Short-circuits immediately to `0.0` on any zero factor.
double CombineExponentialBackoff(const std::vector<double>& raw_factors) {
  std::vector<double> active;
  active.reserve(raw_factors.size());
  for (double f : raw_factors) {
    if (f <= 0.0) {
      return 0.0;
    }
    if (f < 1.0) {
      active.push_back(f);
    }
  }
  if (active.empty()) {
    return 1.0;
  }
  if (active.size() == 1) {
    return active[0];
  }

  std::sort(active.begin(), active.end());
  double result = 1.0;
  for (size_t i = 0; i < active.size(); ++i) {
    const double exp = std::ldexp(1.0, -static_cast<int>(std::min<size_t>(i, 16)));
    result *= std::pow(active[i], exp);
  }
  return std::clamp(result, 0.0, 1.0);
}

// Descriptor for one clause (or merged same-column range group) belonging to a
// single `(scan_instance_id, table_id)` scan occurrence.
struct TableClauseItem {
  std::vector<uint32_t> col_ids;  // Distinct referenced `col_id`s
  double single_sel = 1.0;
  bool is_equality = false;       // Single-column `col = const` or dynamic EQ
  std::optional<Value> eq_const;  // Non-null constant when `col = const`
  std::vector<McvClause> mcv_clauses;  // Non-empty iff fully MCV-evaluable
};

// Descriptor for one upstream pinned equality (`ColumnStatSource::pinned_constant`)
// on a sibling column of the same `(scan_instance_id, table_id)` (e.g., from a
// single-column `IndexScan` beneath a residual `Filter`).
struct PinnedPriorItem {
  uint32_t col_id = 0;
  double single_sel = 1.0;
  McvClause mcv_clause;
};

// Evaluates all clauses for one `(scan_instance_id, table_id)` scan instance
// using the 3-stage priority pipeline:
//   Stage 1: Multi-Column MCV (`mcv_clauselist_selectivity`)
//   Stage 2: Functional Dependencies (`dependencies_clauselist_selectivity`)
//   Stage 3: Exponential Backoff Fallback (`s_0 * s_1^(1/2) * s_2^(1/4) ...`)
// Conditioned on `priors` (`P(items | priors)`) when sibling pinned equalities
// exist from an upstream single-column `IndexScan`.
double EstimateSingleScanMultiColGroup(
    const TableStats* tbl_stats, const std::vector<TableClauseItem>& items,
    const std::vector<PinnedPriorItem>& priors, SelectivityConfig sel_cfg) {
  if (items.empty()) {
    return 1.0;
  }

  for (const TableClauseItem& it : items) {
    if (it.single_sel <= 0.0) {
      return 0.0;
    }
  }

  const size_t n_items = items.size();
  const size_t n_priors = priors.size();
  std::vector<bool> item_consumed(n_items, false);
  std::vector<bool> prior_consumed(n_priors, false);

  double total_sel = 1.0;

  // Check for contradictory constant equalities on the same `col_id` inside
  // `items` (e.g. `a = 1 AND a = 2`).
  {
    std::unordered_map<uint32_t, const Value*> eq_seen;
    for (const TableClauseItem& it : items) {
      if (it.is_equality && it.col_ids.size() == 1 && it.eq_const.has_value()) {
        const uint32_t cid = it.col_ids[0];
        auto [pos, ins] = eq_seen.emplace(cid, &(*it.eq_const));
        if (!ins && pos->second->Type() == it.eq_const->Type() &&
            CompareCanonicalAsc(*pos->second, *it.eq_const) != 0) {
          return 0.0;
        }
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Stage 1: Multi-Column MCV (`mcv`)
  // ---------------------------------------------------------------------------
  if (sel_cfg.enable_extended_stats && tbl_stats != nullptr &&
      !tbl_stats->extended_stats.empty()) {
    std::unordered_set<uint32_t> used_mcv_stat_ids;

    while (true) {
      const ExtendedStatData* best_ext = nullptr;
      size_t best_col_cover = 0;
      size_t best_item_cover = 0;
      std::vector<size_t> best_item_idxs;
      std::vector<size_t> best_prior_idxs;

      for (const ExtendedStatData& ext : tbl_stats->extended_stats) {
        if (ext.mcv.empty() || used_mcv_stat_ids.contains(ext.stat_id)) {
          continue;
        }
        std::unordered_set<uint32_t> ext_cids(ext.col_ids.begin(),
                                              ext.col_ids.end());

        std::vector<size_t> matched_items;
        std::vector<size_t> matched_priors;
        std::unordered_set<uint32_t> covered_cols;

        for (size_t i = 0; i < n_items; ++i) {
          if (item_consumed[i] || items[i].mcv_clauses.empty() ||
              items[i].col_ids.empty()) {
            continue;
          }
          bool all_in = true;
          for (uint32_t cid : items[i].col_ids) {
            if (!ext_cids.contains(cid)) {
              all_in = false;
              break;
            }
          }
          if (all_in) {
            matched_items.push_back(i);
            for (uint32_t cid : items[i].col_ids) {
              covered_cols.insert(cid);
            }
          }
        }

        if (matched_items.empty()) {
          continue;
        }

        for (size_t p = 0; p < n_priors; ++p) {
          if (!prior_consumed[p] && ext_cids.contains(priors[p].col_id)) {
            matched_priors.push_back(p);
            covered_cols.insert(priors[p].col_id);
          }
        }

        if (covered_cols.size() < 2) {
          continue;
        }

        const bool better =
            (best_ext == nullptr) || (covered_cols.size() > best_col_cover) ||
            (covered_cols.size() == best_col_cover &&
             matched_items.size() > best_item_cover) ||
            (covered_cols.size() == best_col_cover &&
             matched_items.size() == best_item_cover &&
             ext.stat_id < best_ext->stat_id);
        if (better) {
          best_ext = &ext;
          best_col_cover = covered_cols.size();
          best_item_cover = matched_items.size();
          best_item_idxs = std::move(matched_items);
          best_prior_idxs = std::move(matched_priors);
        }
      }

      if (best_ext == nullptr) {
        break;
      }

      used_mcv_stat_ids.insert(best_ext->stat_id);

      std::vector<const McvClause*> joint_clauses;
      double joint_simple = 1.0;
      for (size_t i : best_item_idxs) {
        for (const McvClause& cl : items[i].mcv_clauses) {
          joint_clauses.push_back(&cl);
        }
        joint_simple *= items[i].single_sel;
        item_consumed[i] = true;
      }

      std::vector<const McvClause*> prior_clauses;
      double prior_simple = 1.0;
      for (size_t p : best_prior_idxs) {
        joint_clauses.push_back(&priors[p].mcv_clause);
        prior_clauses.push_back(&priors[p].mcv_clause);
        joint_simple *= priors[p].single_sel;
        prior_simple *= priors[p].single_sel;
        prior_consumed[p] = true;
      }

      const double joint_sel =
          EvaluateMcvSelectivity(*best_ext, joint_clauses, joint_simple);
      if (prior_clauses.empty()) {
        total_sel *= joint_sel;
      } else {
        const double prior_sel =
            EvaluateMcvSelectivity(*best_ext, prior_clauses, prior_simple);
        const double cond_sel =
            (prior_sel > 0.0) ? std::clamp(joint_sel / prior_sel, 0.0, 1.0)
                              : 0.0;
        total_sel *= cond_sel;
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Stage 2: Functional Dependencies (`dependencies`)
  // ---------------------------------------------------------------------------
  if (sel_cfg.enable_extended_stats && tbl_stats != nullptr &&
      !tbl_stats->extended_stats.empty()) {
    // Any equality-constrained column (unpaid, prior pinned, or MCV-consumed)
    // can serve as a determinant `A`; only unpaid equalities can be reduced as
    // dependent `b`.
    std::unordered_set<uint32_t> all_eq_cols;
    std::unordered_map<uint32_t, std::vector<size_t>> unpaid_eq_items;
    std::unordered_map<uint32_t, double> unpaid_eq_sel;

    for (size_t i = 0; i < n_items; ++i) {
      if (items[i].is_equality && items[i].col_ids.size() == 1) {
        const uint32_t cid = items[i].col_ids[0];
        all_eq_cols.insert(cid);
        if (!item_consumed[i]) {
          unpaid_eq_items[cid].push_back(i);
          auto [it, ins] = unpaid_eq_sel.emplace(cid, items[i].single_sel);
          if (!ins) {
            it->second = std::min(it->second, items[i].single_sel);
          }
        }
      }
    }
    for (size_t p = 0; p < n_priors; ++p) {
      all_eq_cols.insert(priors[p].col_id);
    }

    if (!unpaid_eq_items.empty() && all_eq_cols.size() >= 2) {
      struct DepCandidate {
        std::vector<uint32_t> det;
        uint32_t dep = 0;
        double degree = 0.0;
        double dep_sel = 1.0;
      };

      std::vector<DepCandidate> candidates;
      for (const ExtendedStatData& ext : tbl_stats->extended_stats) {
        for (const DependencyEntry& dep : ext.dependencies) {
          if (dep.degree <= 0.0 || !unpaid_eq_items.contains(dep.dep_col_id)) {
            continue;
          }
          bool all_det = true;
          for (uint32_t dcid : dep.det_col_ids) {
            if (!all_eq_cols.contains(dcid)) {
              all_det = false;
              break;
            }
          }
          if (all_det) {
            candidates.push_back(DepCandidate{
                dep.det_col_ids,
                dep.dep_col_id,
                dep.degree,
                unpaid_eq_sel[dep.dep_col_id],
            });
          }
        }
      }

      // Sort by highest `degree`, tie-breaking equal degrees by dropping the
      // LESS selective (larger `dep_sel`) column so the most selective column
      // remains the root determinant on 1:1 bijections.
      std::sort(candidates.begin(), candidates.end(),
                [](const DepCandidate& a, const DepCandidate& b) {
                  if (a.degree != b.degree) return a.degree > b.degree;
                  if (a.dep_sel != b.dep_sel) return a.dep_sel > b.dep_sel;
                  if (a.det.size() != b.det.size()) {
                    return a.det.size() < b.det.size();
                  }
                  if (a.det != b.det) return a.det < b.det;
                  return a.dep < b.dep;
                });

      std::unordered_map<uint32_t, std::vector<uint32_t>> dep_edges;
      std::unordered_set<uint32_t> reduced_deps;
      std::unordered_set<uint32_t> dep_roots;

      auto would_create_cycle = [&](const std::vector<uint32_t>& det,
                                    uint32_t dep) -> bool {
        // Adding `det -> dep` creates a cycle iff `dep` can already reach any
        // `d in det` following `dep -> det` reverse edges (`dep_edges`).
        std::unordered_set<uint32_t> visited;
        std::vector<uint32_t> stack(det.begin(), det.end());
        while (!stack.empty()) {
          const uint32_t cur = stack.back();
          stack.pop_back();
          if (cur == dep) {
            return true;
          }
          if (!visited.insert(cur).second) {
            continue;
          }
          if (const auto it = dep_edges.find(cur); it != dep_edges.end()) {
            for (uint32_t prev : it->second) {
              stack.push_back(prev);
            }
          }
        }
        return false;
      };

      for (const DepCandidate& cand : candidates) {
        if (reduced_deps.contains(cand.dep)) {
          continue;
        }
        if (would_create_cycle(cand.det, cand.dep)) {
          continue;
        }

        const double cond_sel =
            std::clamp(cand.degree + (1.0 - cand.degree) * cand.dep_sel, 0.0,
                       1.0);
        total_sel *= cond_sel;
        reduced_deps.insert(cand.dep);
        dep_edges[cand.dep] = cand.det;

        for (size_t idx : unpaid_eq_items[cand.dep]) {
          item_consumed[idx] = true;
        }
        for (uint32_t dcid : cand.det) {
          dep_roots.insert(dcid);
        }
      }

      // Pay root determinants that participated in a dependency chain once and
      // mark them consumed so Stage 3 backoff does not re-dampen them.
      for (uint32_t root_cid : dep_roots) {
        if (reduced_deps.contains(root_cid)) {
          continue;
        }
        if (const auto it = unpaid_eq_items.find(root_cid);
            it != unpaid_eq_items.end()) {
          total_sel *= unpaid_eq_sel[root_cid];
          for (size_t idx : it->second) {
            item_consumed[idx] = true;
          }
        }
        for (size_t p = 0; p < n_priors; ++p) {
          if (priors[p].col_id == root_cid) {
            prior_consumed[p] = true;
          }
        }
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Stage 3: Exponential Backoff Fallback (Unconsumed Per-Column Factors)
  // ---------------------------------------------------------------------------
  std::unordered_map<uint32_t, double> unpaid_by_col;
  std::vector<double> multi_col_unpaid;
  for (size_t i = 0; i < n_items; ++i) {
    if (item_consumed[i]) {
      continue;
    }
    if (items[i].col_ids.size() == 1) {
      const uint32_t cid = items[i].col_ids[0];
      auto [it, ins] = unpaid_by_col.emplace(cid, items[i].single_sel);
      if (!ins) {
        it->second *= items[i].single_sel;
      }
    } else {
      multi_col_unpaid.push_back(items[i].single_sel);
    }
  }

  std::vector<double> unpaid_factors;
  unpaid_factors.reserve(unpaid_by_col.size() + multi_col_unpaid.size());
  for (const auto& [cid, s] : unpaid_by_col) {
    (void)cid;
    unpaid_factors.push_back(s);
  }
  for (double s : multi_col_unpaid) {
    unpaid_factors.push_back(s);
  }

  if (!unpaid_factors.empty()) {
    if (!sel_cfg.enable_exponential_backoff) {
      for (double f : unpaid_factors) {
        total_sel *= f;
      }
    } else {
      // Prior-only consumption pass: mark sibling priors (`>= 2` pinned
      // columns) already accounted for by an upstream scan's MCV or functional
      // dependency statistics as consumed so Stage 3 backoff does not falsely
      // dampen an unrelated residual filter column against them.
      if (sel_cfg.enable_extended_stats && tbl_stats != nullptr &&
          !tbl_stats->extended_stats.empty() && n_priors >= 2) {
        // 1. Greedy prior-only MCV cover.
        std::unordered_set<uint32_t> prior_mcv_used;
        while (true) {
          const ExtendedStatData* best_ext = nullptr;
          std::vector<size_t> best_priors;
          for (const ExtendedStatData& ext : tbl_stats->extended_stats) {
            if (ext.mcv.empty() || ext.col_ids.size() < 2 ||
                prior_mcv_used.contains(ext.stat_id)) {
              continue;
            }
            std::unordered_set<uint32_t> ext_cids(ext.col_ids.begin(),
                                                  ext.col_ids.end());
            std::vector<size_t> covered;
            for (size_t p = 0; p < n_priors; ++p) {
              if (!prior_consumed[p] && ext_cids.contains(priors[p].col_id)) {
                covered.push_back(p);
              }
            }
            if (covered.size() >= 2 &&
                (best_ext == nullptr || covered.size() > best_priors.size() ||
                 (covered.size() == best_priors.size() &&
                  ext.stat_id < best_ext->stat_id))) {
              best_ext = &ext;
              best_priors = std::move(covered);
            }
          }
          if (best_ext == nullptr) {
            break;
          }
          prior_mcv_used.insert(best_ext->stat_id);
          for (size_t p : best_priors) {
            prior_consumed[p] = true;
          }
        }

        // 2. Prior-only functional dependency cover (both dependent and root
        //    determinant priors are already paid in the upstream scan).
        std::unordered_map<uint32_t, size_t> unconsumed_prior_by_col;
        for (size_t p = 0; p < n_priors; ++p) {
          if (!prior_consumed[p]) {
            unconsumed_prior_by_col.emplace(priors[p].col_id, p);
          }
        }
        if (unconsumed_prior_by_col.size() >= 2) {
          std::unordered_set<uint32_t> prior_eq_cols;
          for (size_t p = 0; p < n_priors; ++p) {
            prior_eq_cols.insert(priors[p].col_id);
          }
          std::vector<size_t> dep_covered_priors;
          for (const ExtendedStatData& ext : tbl_stats->extended_stats) {
            for (const DependencyEntry& dep : ext.dependencies) {
              if (dep.degree <= 0.0 ||
                  !unconsumed_prior_by_col.contains(dep.dep_col_id)) {
                continue;
              }
              bool all_det = true;
              for (uint32_t dcid : dep.det_col_ids) {
                if (!prior_eq_cols.contains(dcid)) {
                  all_det = false;
                  break;
                }
              }
              if (all_det) {
                dep_covered_priors.push_back(
                    unconsumed_prior_by_col[dep.dep_col_id]);
                for (uint32_t dcid : dep.det_col_ids) {
                  if (const auto dit = unconsumed_prior_by_col.find(dcid);
                      dit != unconsumed_prior_by_col.end()) {
                    dep_covered_priors.push_back(dit->second);
                  }
                }
              }
            }
          }
          for (size_t p : dep_covered_priors) {
            prior_consumed[p] = true;
          }
        }
      }

      std::vector<double> prior_factors;
      for (size_t p = 0; p < n_priors; ++p) {
        if (!prior_consumed[p]) {
          prior_factors.push_back(priors[p].single_sel);
        }
      }
      if (prior_factors.empty()) {
        total_sel *= CombineExponentialBackoff(unpaid_factors);
      } else {
        std::vector<double> combined = prior_factors;
        combined.insert(combined.end(), unpaid_factors.begin(),
                        unpaid_factors.end());
        const double p_bo = CombineExponentialBackoff(prior_factors);
        const double j_bo = CombineExponentialBackoff(combined);
        total_sel *=
            (p_bo > 0.0) ? std::clamp(j_bo / p_bo, 0.0, 1.0) : 0.0;
      }
    }
  }

  return std::clamp(total_sel, 0.0, 1.0);
}

// Builds a single `McvAtom` for a single-column comparison `col op const`
// using `CoerceConstantToColumnTypeForStats`.
std::optional<McvAtom> BuildMcvAtomForColConst(const ColumnStatSource& src,
                                               BinaryOp op, const Value& val) {
  if (src.table_id == 0 || val.IsNull()) {
    return std::nullopt;
  }
  if (op != BinaryOp::EQ && op != BinaryOp::NEQ && op != BinaryOp::LT &&
      op != BinaryOp::LTE && op != BinaryOp::GT && op != BinaryOp::GTE) {
    return std::nullopt;
  }
  const CoercedStatComparison coerced =
      CoerceConstantToColumnTypeForStats(val, InferStatColumnType(src), op);
  switch (coerced.kind) {
    case CoercedStatComparison::Kind::EXACT:
      return McvAtom{src.col_id, McvAtom::Kind::CMP, coerced.op, coerced.value};
    case CoercedStatComparison::Kind::ALWAYS_FALSE:
      return McvAtom{src.col_id, McvAtom::Kind::ALWAYS_FALSE, op, Value{}};
    case CoercedStatComparison::Kind::ALWAYS_TRUE_NON_NULL:
      return McvAtom{src.col_id, McvAtom::Kind::ALWAYS_TRUE_NON_NULL, op,
                     Value{}};
    case CoercedStatComparison::Kind::UNCOERCIBLE:
      return std::nullopt;
  }
  return std::nullopt;
}

// Extracts an `McvClause` and owning `(scan_instance_id, table_id, col_ids)`
// from a single predicate (`col op const`, `col IS [NOT] NULL`, or bounded
// `OR` disjunction of atomic single-table predicates).
template <typename Traits>
bool TryExtractMcvClauseT(const BoundExpr* expr,
                          const typename Traits::Map& col_sources,
                          SelectivityConfig sel_cfg, uint64_t* out_scan_id,
                          uint32_t* out_table_id,
                          std::vector<uint32_t>* out_col_ids,
                          McvClause* out_clause) {
  if (expr == nullptr) {
    return false;
  }

  if (expr->kind == BoundExprKind::BINARY) {
    const auto& bin = static_cast<const BoundBinaryExpr&>(*expr);
    auto cmp_opt =
        ExtractColConstComparisonT<Traits>(bin, sel_cfg.sample_params);
    if (!cmp_opt.has_value() || cmp_opt->constant.IsNull()) {
      return false;
    }
    const ColumnStatSource* src = Traits::Find(cmp_opt->key, col_sources);
    if (src == nullptr || src->scan_instance_id == 0 || src->table_id == 0) {
      return false;
    }
    auto atom = BuildMcvAtomForColConst(*src, cmp_opt->op, cmp_opt->constant);
    if (!atom.has_value()) {
      return false;
    }
    *out_scan_id = src->scan_instance_id;
    *out_table_id = src->table_id;
    out_col_ids->assign(1, src->col_id);
    out_clause->or_atoms.assign(1, std::move(*atom));
    return true;
  }

  if (expr->kind == BoundExprKind::NULL_TEST) {
    const auto& nt = static_cast<const BoundNullTestExpr&>(*expr);
    const auto* ref = UnwrapCastColumnRef(nt.arg.get());
    if (ref == nullptr) {
      return false;
    }
    typename Traits::Key key{};
    if (!Traits::ExtractKey(*ref, &key)) {
      return false;
    }
    const ColumnStatSource* src = Traits::Find(key, col_sources);
    if (src == nullptr || src->scan_instance_id == 0 || src->table_id == 0) {
      return false;
    }
    *out_scan_id = src->scan_instance_id;
    *out_table_id = src->table_id;
    out_col_ids->assign(1, src->col_id);
    out_clause->or_atoms.assign(
        1, McvAtom{src->col_id,
                   (nt.op == NullTestOp::IS_NULL) ? McvAtom::Kind::IS_NULL
                                                  : McvAtom::Kind::IS_NOT_NULL,
                   BinaryOp::EQ, Value{}});
    return true;
  }

  if (expr->kind == BoundExprKind::BOOL) {
    const auto& b = static_cast<const BoundBoolExpr&>(*expr);
    if (b.op != BoolOp::OR || b.args.empty()) {
      return false;
    }
    uint64_t common_scan = 0;
    uint32_t common_tid = 0;
    std::unordered_set<uint32_t> cid_set;
    McvClause combined;

    // Flatten nested OR branches up to 128 atoms.
    std::vector<const BoundExpr*> stack;
    for (auto it = b.args.rbegin(); it != b.args.rend(); ++it) {
      stack.push_back(it->get());
    }
    while (!stack.empty()) {
      const BoundExpr* cur = stack.back();
      stack.pop_back();
      if (cur == nullptr) {
        return false;
      }
      if (cur->kind == BoundExprKind::BOOL &&
          static_cast<const BoundBoolExpr&>(*cur).op == BoolOp::OR) {
        const auto& inner = static_cast<const BoundBoolExpr&>(*cur);
        for (auto it = inner.args.rbegin(); it != inner.args.rend(); ++it) {
          stack.push_back(it->get());
        }
        continue;
      }
      if (combined.or_atoms.size() >= 128) {
        return false;
      }
      uint64_t s_id = 0;
      uint32_t t_id = 0;
      std::vector<uint32_t> cids;
      McvClause leaf;
      if (!TryExtractMcvClauseT<Traits>(cur, col_sources, sel_cfg, &s_id, &t_id,
                                        &cids, &leaf) ||
          leaf.or_atoms.size() != 1) {
        return false;
      }
      if (common_scan == 0) {
        common_scan = s_id;
        common_tid = t_id;
      } else if (common_scan != s_id || common_tid != t_id) {
        return false;
      }
      for (uint32_t cid : cids) {
        cid_set.insert(cid);
      }
      combined.or_atoms.push_back(std::move(leaf.or_atoms[0]));
    }

    if (common_scan == 0 || combined.or_atoms.empty()) {
      return false;
    }
    *out_scan_id = common_scan;
    *out_table_id = common_tid;
    out_col_ids->assign(cid_set.begin(), cid_set.end());
    std::sort(out_col_ids->begin(), out_col_ids->end());
    *out_clause = std::move(combined);
    return true;
  }

  return false;
}

// Collects distinct `(scan_instance_id, table_id, col_id)` referenced by an
// arbitrary single-table expression (returning false if the expression touches
// zero columns, any column with `scan_instance_id == 0`, or `>= 2` scan
// instances).
template <typename Traits>
bool TryExtractSingleScanExprColsT(const BoundExpr* expr,
                                   const typename Traits::Map& col_sources,
                                   uint64_t* out_scan_id,
                                   uint32_t* out_table_id,
                                   std::vector<uint32_t>* out_col_ids) {
  if (expr == nullptr) {
    return false;
  }
  uint64_t scan_id = 0;
  uint32_t tid = 0;
  bool valid = true;
  std::unordered_set<uint32_t> cids;

  VisitBoundExpr(*expr, [&](const BoundExpr& e) {
    if (!valid || e.kind != BoundExprKind::COLUMN_REF) {
      return;
    }
    const auto& ref = static_cast<const BoundColumnRefExpr&>(e);
    typename Traits::Key key{};
    if (!Traits::ExtractKey(ref, &key)) {
      valid = false;
      return;
    }
    const ColumnStatSource* src = Traits::Find(key, col_sources);
    if (src == nullptr || src->scan_instance_id == 0 || src->table_id == 0) {
      valid = false;
      return;
    }
    if (scan_id == 0) {
      scan_id = src->scan_instance_id;
      tid = src->table_id;
    } else if (scan_id != src->scan_instance_id || tid != src->table_id) {
      valid = false;
      return;
    }
    cids.insert(src->col_id);
  });

  if (!valid || scan_id == 0 || cids.empty()) {
    return false;
  }
  *out_scan_id = scan_id;
  *out_table_id = tid;
  out_col_ids->assign(cids.begin(), cids.end());
  std::sort(out_col_ids->begin(), out_col_ids->end());
  return true;
}

template <typename Traits>
double EstimateAndConjunctsSelectivityT(
    const std::vector<const BoundExpr*>& conjuncts,
    const typename Traits::Map& col_sources,
    SelectivityConfig sel_cfg = {});

template <typename Traits>
double EstimateSelectivityT(const BoundExpr* predicate,
                            const typename Traits::Map& col_sources,
                            SelectivityConfig sel_cfg = {}) {
  if (predicate == nullptr) {
    return 1.0;
  }

  switch (predicate->kind) {
    case BoundExprKind::CONSTANT: {
      const Value& v =
          static_cast<const BoundConstantExpr&>(*predicate).value;
      if (v.IsNull() || v.Type().id != TypeId::BOOLEAN) {
        return 0.0;
      }
      return v.GetBool() ? 1.0 : 0.0;
    }

    case BoundExprKind::COLUMN_REF: {
      const auto& ref = static_cast<const BoundColumnRefExpr&>(*predicate);
      typename Traits::Key key{};
      if (Traits::ExtractKey(ref, &key)) {
        if (const ColumnStatSource* src = Traits::Find(key, col_sources);
            src != nullptr && src->col_stats.has_value()) {
          const double non_null =
              std::clamp(1.0 - src->col_stats->null_frac, 0.0, 1.0);
          return non_null * 0.5;
        }
      }
      return CostModel::kDefaultOtherSelectivity;
    }

    case BoundExprKind::BOOL: {
      const auto& b = static_cast<const BoundBoolExpr&>(*predicate);
      if (b.op == BoolOp::NOT) {
        if (b.args.empty()) {
          return CostModel::kDefaultOtherSelectivity;
        }
        return std::clamp(
            1.0 - EstimateSelectivityT<Traits>(b.args[0].get(), col_sources,
                                               sel_cfg),
            0.0, 1.0);
      }
      if (b.op == BoolOp::AND) {
        std::vector<const BoundExpr*> conjuncts;
        CollectAndConjunctViews(predicate, &conjuncts);
        return EstimateAndConjunctsSelectivityT<Traits>(conjuncts, col_sources,
                                                        sel_cfg);
      }
      double fail_prob = 1.0;
      for (const auto& arg : b.args) {
        fail_prob *= (1.0 - EstimateSelectivityT<Traits>(arg.get(), col_sources,
                                                         sel_cfg));
      }
      return std::clamp(1.0 - fail_prob, 0.0, 1.0);
    }

    case BoundExprKind::NULL_TEST: {
      const auto& nt = static_cast<const BoundNullTestExpr&>(*predicate);
      if (const auto* ref = UnwrapCastColumnRef(nt.arg.get())) {
        typename Traits::Key key{};
        if (Traits::ExtractKey(*ref, &key)) {
          if (const ColumnStatSource* src = Traits::Find(key, col_sources);
              src != nullptr && src->col_stats.has_value()) {
            const double nf = std::clamp(src->col_stats->null_frac, 0.0, 1.0);
            return (nt.op == NullTestOp::IS_NULL) ? nf : (1.0 - nf);
          }
        }
      }
      return (nt.op == NullTestOp::IS_NULL)
                 ? CostModel::kDefaultNullTestSelectivity
                 : (1.0 - CostModel::kDefaultNullTestSelectivity);
    }

    case BoundExprKind::BINARY:
      return EstimateSingleComparisonSelectivityT<Traits>(
          static_cast<const BoundBinaryExpr&>(*predicate), col_sources,
          sel_cfg);

    case BoundExprKind::PARAM:
    case BoundExprKind::OUTER_COLUMN_REF:
    case BoundExprKind::SUBQUERY:
    case BoundExprKind::CAST:
    case BoundExprKind::CASE:
    case BoundExprKind::COALESCE:
    case BoundExprKind::SCALAR_FUNC:
    case BoundExprKind::UNARY:
    case BoundExprKind::AGGREGATE:
    case BoundExprKind::GROUPING_FUNC:
    case BoundExprKind::WINDOW:
      return CostModel::kDefaultOtherSelectivity;
  }

  return CostModel::kDefaultOtherSelectivity;
}

template <typename Traits>
double EstimateAndConjunctsSelectivityT(
    const std::vector<const BoundExpr*>& conjuncts,
    const typename Traits::Map& col_sources, SelectivityConfig sel_cfg) {
  if (conjuncts.empty()) {
    return 1.0;
  }

  struct RangeGroupAccum {
    ColumnIntervalAccum interval;
    std::vector<McvClause> raw_mcv_clauses;
  };

  std::unordered_map<typename Traits::Key, RangeGroupAccum> intervals;
  std::vector<const BoundExpr*> non_range_conjuncts;
  non_range_conjuncts.reserve(conjuncts.size());

  // 1. Merge same-column range bounds (`<`, `<=`, `>`, `>=`) into tight
  //    single-column intervals while retaining raw MCV clauses for Stage 1.
  for (const BoundExpr* c : conjuncts) {
    if (c == nullptr) {
      continue;
    }

    if (c->kind == BoundExprKind::BINARY) {
      const auto& bin = static_cast<const BoundBinaryExpr&>(*c);
      auto cmp_opt =
          ExtractColConstComparisonT<Traits>(bin, sel_cfg.sample_params);
      if (cmp_opt.has_value() && !cmp_opt->constant.IsNull() &&
          (cmp_opt->op == BinaryOp::LT || cmp_opt->op == BinaryOp::LTE ||
           cmp_opt->op == BinaryOp::GT || cmp_opt->op == BinaryOp::GTE)) {
        const ColumnStatSource* src = Traits::Find(cmp_opt->key, col_sources);
        if (src != nullptr && src->col_stats.has_value()) {
          auto& grp = intervals[cmp_opt->key];
          if (AccumulateRangeBound(*src, cmp_opt->op, cmp_opt->constant,
                                   &grp.interval)) {
            if (auto atom = BuildMcvAtomForColConst(*src, cmp_opt->op,
                                                    cmp_opt->constant);
                atom.has_value()) {
              grp.raw_mcv_clauses.push_back(McvClause{{std::move(*atom)}});
            }
            continue;
          }
        }
      }
    }

    non_range_conjuncts.push_back(c);
  }

  struct ScanGroup {
    uint64_t scan_id = 0;
    uint32_t table_id = 0;
    const TableStats* tbl_stats = nullptr;
    std::vector<TableClauseItem> items;
    std::unordered_set<uint32_t> constrained_col_ids;
  };

  std::unordered_map<uint64_t, ScanGroup> scan_groups;
  double ungrouped_sel = 1.0;

  auto get_or_create_group = [&](uint64_t scan_id, uint32_t tid,
                                 const TableStats* ts) -> ScanGroup& {
    auto [it, ins] = scan_groups.emplace(
        scan_id, ScanGroup{scan_id, tid, ts, {}, {}});
    if (!ins && it->second.tbl_stats == nullptr && ts != nullptr) {
      it->second.tbl_stats = ts;
    }
    return it->second;
  };

  // 2. Add merged same-column ranges into their scan-instance groups.
  for (auto& [key, grp] : intervals) {
    if (!grp.interval.touched) {
      continue;
    }
    if (grp.interval.contradictory) {
      return 0.0;
    }
    const ColumnStatSource* src = Traits::Find(key, col_sources);
    if (src == nullptr || !src->col_stats.has_value()) {
      continue;
    }
    const double r_sel = EstimateColumnRangeSelectivity(
        *src->col_stats, InferStatColumnType(*src), grp.interval.low_val,
        grp.interval.low_inc, grp.interval.high_val, grp.interval.high_inc,
        InferTableRows(*src));

    if (src->scan_instance_id != 0 && src->table_id != 0) {
      const TableStats* ts =
          src->table_stats.has_value() ? &(*src->table_stats) : nullptr;
      ScanGroup& sg = get_or_create_group(src->scan_instance_id, src->table_id,
                                          ts);
      TableClauseItem item;
      item.col_ids = {src->col_id};
      item.single_sel = r_sel;
      item.is_equality = false;
      item.mcv_clauses = std::move(grp.raw_mcv_clauses);
      sg.constrained_col_ids.insert(src->col_id);
      sg.items.push_back(std::move(item));
    } else {
      ungrouped_sel *= r_sel;
    }
  }

  // 3. Classify remaining conjuncts into per-scan-instance groups vs
  //    cross-table / constant ungrouped conjuncts.
  for (const BoundExpr* c : non_range_conjuncts) {
    const double c_sel = EstimateSelectivityT<Traits>(c, col_sources, sel_cfg);

    uint64_t scan_id = 0;
    uint32_t tid = 0;
    std::vector<uint32_t> cids;
    McvClause mcv_cl;
    const bool has_mcv = TryExtractMcvClauseT<Traits>(c, col_sources, sel_cfg,
                                                      &scan_id, &tid, &cids,
                                                      &mcv_cl);

    if (!has_mcv && !TryExtractSingleScanExprColsT<Traits>(
                        c, col_sources, &scan_id, &tid, &cids)) {
      ungrouped_sel *= c_sel;
      continue;
    }

    // Locate `TableStats*` from any column of this scan instance.
    const TableStats* ts = nullptr;
    Traits::ForEachSource(col_sources, [&](const ColumnStatSource& src) {
      if (ts == nullptr && src.scan_instance_id == scan_id &&
          src.table_id == tid && src.table_stats.has_value()) {
        ts = &(*src.table_stats);
      }
    });

    ScanGroup& sg = get_or_create_group(scan_id, tid, ts);
    TableClauseItem item;
    item.col_ids = cids;
    item.single_sel = c_sel;

    if (c->kind == BoundExprKind::BINARY) {
      const auto& bin = static_cast<const BoundBinaryExpr&>(*c);
      auto cmp_opt =
          ExtractColConstComparisonT<Traits>(bin, sel_cfg.sample_params);
      if (cmp_opt.has_value() && cmp_opt->op == BinaryOp::EQ &&
          !cmp_opt->constant.IsNull() && cids.size() == 1) {
        item.is_equality = true;
        item.eq_const = cmp_opt->constant;
      }
    }
    if (has_mcv) {
      item.mcv_clauses.push_back(std::move(mcv_cl));
    }

    for (uint32_t cid : cids) {
      sg.constrained_col_ids.insert(cid);
    }
    sg.items.push_back(std::move(item));
  }

  // 4. Evaluate each scan-instance group with sibling `pinned_constant`
  //    conditioning (split `IndexScan + Filter` parity).
  double grouped_sel = 1.0;
  for (const auto& [scan_id, sg] : scan_groups) {
    std::vector<PinnedPriorItem> priors;
    std::unordered_set<uint32_t> seen_prior_cids;

    Traits::ForEachSource(col_sources, [&](const ColumnStatSource& src) {
      if (src.scan_instance_id != scan_id || src.table_id != sg.table_id ||
          !src.pinned_constant.has_value() ||
          sg.constrained_col_ids.contains(src.col_id) ||
          !seen_prior_cids.insert(src.col_id).second) {
        return;
      }
      auto atom =
          BuildMcvAtomForColConst(src, BinaryOp::EQ, *src.pinned_constant);
      if (!atom.has_value()) {
        return;
      }
      double p_sel = CostModel::kDefaultEqSelectivity;
      if (src.col_stats.has_value()) {
        p_sel = EstimateColumnEqualitySelectivity(
            *src.col_stats, InferStatColumnType(src), *src.pinned_constant,
            InferTableRows(src));
      }
      priors.push_back(PinnedPriorItem{
          src.col_id, p_sel, McvClause{{std::move(*atom)}}});
    });

    grouped_sel *= EstimateSingleScanMultiColGroup(sg.tbl_stats, sg.items,
                                                   priors, sel_cfg);
  }

  return std::clamp(ungrouped_sel * grouped_sel, 0.0, 1.0);
}

template <typename Traits>
CostEstimate EstimateJoinStepT(JoinType join_type, const CostEstimate& left_est,
                               const CostEstimate& right_est,
                               const BoundExpr* condition,
                               const typename Traits::Map& combined_sources,
                               bool is_hash_join,
                               const CostParameters& params,
                               SelectivityConfig sel_cfg = {},
                               const JoinCostContext* join_ctx = nullptr) {
  const double l_rows = std::max(0.0, left_est.rows);
  const double r_rows = std::max(0.0, right_est.rows);

  double out_rows = 0.0;
  if (join_type == JoinType::CROSS || condition == nullptr) {
    if (join_type == JoinType::SEMI) {
      out_rows = (r_rows > 0.0) ? l_rows : 0.0;
    } else if (join_type == JoinType::ANTI) {
      out_rows = (r_rows > 0.0) ? 0.0 : l_rows;
    } else if (join_type == JoinType::MARK || join_type == JoinType::SINGLE) {
      out_rows = l_rows;
    } else {
      out_rows = l_rows * r_rows;
    }
  } else {
    std::vector<const BoundExpr*> conjuncts;
    CollectAndConjunctViews(condition, &conjuncts);

    double total_sel = 1.0;
    std::vector<EquiJoinPairSpec> equi_pairs;
    std::vector<const BoundExpr*> residual_conjuncts;
    equi_pairs.reserve(conjuncts.size());
    residual_conjuncts.reserve(conjuncts.size());

    for (const BoundExpr* c : conjuncts) {
      if (c == nullptr) {
        continue;
      }
      if (c->kind == BoundExprKind::BINARY) {
        const auto& bin = static_cast<const BoundBinaryExpr&>(*c);
        if (bin.op == BinaryOp::EQ ||
            bin.op == BinaryOp::IS_NOT_DISTINCT_FROM) {
          const auto* l_ref = UnwrapCastColumnRef(bin.left.get());
          const auto* r_ref = UnwrapCastColumnRef(bin.right.get());
          typename Traits::Key l_key{};
          typename Traits::Key r_key{};
          if (l_ref != nullptr && r_ref != nullptr &&
              Traits::ExtractKey(*l_ref, &l_key) &&
              Traits::ExtractKey(*r_ref, &r_key) && l_key != r_key) {
            const ColumnStatSource* l_src =
                Traits::Find(l_key, combined_sources);
            const ColumnStatSource* r_src =
                Traits::Find(r_key, combined_sources);
            const bool fk_cast_safe =
                (UnwrapLosslessJoinColRef(bin.left.get()) != nullptr &&
                 UnwrapLosslessJoinColRef(bin.right.get()) != nullptr);
            equi_pairs.push_back(EquiJoinPairSpec{
                l_src,
                r_src,
                bin.op == BinaryOp::IS_NOT_DISTINCT_FROM,
                fk_cast_safe,
            });
            continue;
          }
        }
      }

      residual_conjuncts.push_back(c);
    }

    if (!equi_pairs.empty()) {
      const Catalog* catalog = (join_ctx != nullptr) ? join_ctx->catalog : nullptr;
      const uint64_t snapshot_ts =
          (join_ctx != nullptr) ? join_ctx->snapshot_read_ts
                                : std::numeric_limits<uint64_t>::max();
      total_sel *= EstimateEquiJoinPairsSelectivity(
          equi_pairs, l_rows, r_rows, catalog, snapshot_ts);
    }

    // Evaluate all non-equijoin `ON` conjuncts together through
    // `EstimateAndConjunctsSelectivityT` so single-table multi-column filters
    // in outer-join `ON` clauses (and same-column range bounds) apply Stage 1-3
    // MCV / dependencies / exponential backoff consistently with `HashJoin` and
    // `MergeJoin`.
    if (!residual_conjuncts.empty()) {
      total_sel *= EstimateAndConjunctsSelectivityT<Traits>(
          residual_conjuncts, combined_sources, sel_cfg);
    }

    const double inner_rows = l_rows * r_rows * total_sel;
    switch (join_type) {
      case JoinType::INNER:
      case JoinType::CROSS:
        out_rows = inner_rows;
        break;
      case JoinType::LEFT:
        out_rows = std::max(l_rows, inner_rows);
        break;
      case JoinType::RIGHT:
        out_rows = std::max(r_rows, inner_rows);
        break;
      case JoinType::FULL:
        out_rows = std::max(std::max(l_rows, r_rows), inner_rows);
        break;
      case JoinType::SEMI:
        out_rows = std::min(l_rows, std::max(0.0, inner_rows));
        break;
      case JoinType::ANTI:
        out_rows =
            std::max(0.0, l_rows - std::min(l_rows, std::max(0.0, inner_rows)));
        break;
      case JoinType::MARK:
      case JoinType::SINGLE:
        out_rows = l_rows;
        break;
    }
  }

  if (is_hash_join) {
    return CostModel::EstimateHashJoinStepCost(join_type, left_est, right_est,
                                               out_rows, params, join_ctx);
  }

  const double step_cost = left_est.cost + right_est.cost +
                           l_rows * r_rows * params.nlj_pair_cost;
  const bool right_outer =
      (join_type == JoinType::RIGHT || join_type == JoinType::FULL);
  const double startup_cost =
      right_outer ? step_cost : (right_est.cost + left_est.startup_cost);

  return CostEstimate{out_rows, step_cost, std::min(startup_cost, step_cost)};
}

template <typename Traits>
void ApplyFilterPinnedConstantsT(const BoundExpr* predicate,
                                 typename Traits::Map* col_sources) {
  if (predicate == nullptr || col_sources == nullptr) {
    return;
  }

  std::vector<const BoundExpr*> conjuncts;
  CollectAndConjunctViews(predicate, &conjuncts);
  for (const BoundExpr* c : conjuncts) {
    if (c == nullptr || c->kind != BoundExprKind::BINARY) {
      continue;
    }
    const auto& bin = static_cast<const BoundBinaryExpr&>(*c);
    if (bin.op != BinaryOp::EQ || bin.left == nullptr || bin.right == nullptr) {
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
        !const_expr->value.IsNull()) {
      typename Traits::Key key{};
      if (Traits::ExtractKey(*col_ref, &key)) {
        if (ColumnStatSource* dst = Traits::FindMut(key, col_sources);
            dst != nullptr) {
          dst->pinned_constant = const_expr->value;
        }
      }
    }
  }
}

}  // namespace

const BoundColumnRefExpr* UnwrapLosslessJoinColRef(
    const BoundExpr* expr) noexcept {
  while (expr != nullptr) {
    if (expr->kind == BoundExprKind::COLUMN_REF) {
      return static_cast<const BoundColumnRefExpr*>(expr);
    }
    if (expr->kind == BoundExprKind::CAST) {
      const auto& cast = static_cast<const BoundCastExpr&>(*expr);
      if (cast.arg == nullptr) {
        return nullptr;
      }
      const LogicalType& from = cast.arg->return_type;
      const LogicalType& to = cast.return_type;
      // Allow identity casts and lossless `INT4 -> INT8` widening only; reject
      // narrowing/lossy casts (e.g. `INT8 -> INT4`, `TIMESTAMP -> DATE`).
      const bool lossless =
          (from == to) || (from.id == TypeId::INT4 && to.id == TypeId::INT8);
      if (!lossless) {
        return nullptr;
      }
      expr = cast.arg.get();
      continue;
    }
    return nullptr;
  }
  return nullptr;
}

const ColumnStats* FindColumnStats(const TableStats& tbl_stats,
                                   uint32_t col_id) noexcept {
  for (const ColumnStats& cs : tbl_stats.column_stats) {
    if (cs.col_id == col_id) {
      return &cs;
    }
  }
  return nullptr;
}

double EstimateEquiJoinPairSelectivity(const ColumnStatSource* l_src,
                                       const ColumnStatSource* r_src,
                                       double l_rows, double r_rows) {
  // 1. Constant-pinned short-circuit: when BOTH columns were already filtered
  //    to a known non-NULL constant, every surviving pair either matches (1.0)
  //    or contradicts (0.0) without double-dividing by `max(ndv_L, ndv_R)`.
  if (l_src != nullptr && r_src != nullptr &&
      l_src->pinned_constant.has_value() &&
      r_src->pinned_constant.has_value()) {
    const Value& lc = *l_src->pinned_constant;
    const Value& rc = *r_src->pinned_constant;
    if (lc.Type() == rc.Type()) {
      return (CompareCanonicalAsc(lc, rc) == 0) ? 1.0 : 0.0;
    }
    const CoercedStatComparison coerced =
        CoerceConstantToColumnTypeForStats(rc, lc.Type(), BinaryOp::EQ);
    if (coerced.kind == CoercedStatComparison::Kind::EXACT) {
      return (CompareCanonicalAsc(lc, coerced.value) == 0) ? 1.0 : 0.0;
    }
    if (coerced.kind == CoercedStatComparison::Kind::ALWAYS_FALSE) {
      return 0.0;
    }
  }

  const ColumnStats* l_cs =
      (l_src != nullptr && l_src->col_stats.has_value()) ? &(*l_src->col_stats)
                                                         : nullptr;
  const ColumnStats* r_cs =
      (r_src != nullptr && r_src->col_stats.has_value()) ? &(*r_src->col_stats)
                                                         : nullptr;

  const double l_nf =
      (l_cs != nullptr) ? std::clamp(l_cs->null_frac, 0.0, 1.0) : 0.0;
  const double r_nf =
      (r_cs != nullptr) ? std::clamp(r_cs->null_frac, 0.0, 1.0) : 0.0;

  // 2. MCV-backed `eqjoinsel` when both columns have stats and at least one
  //    has MCV entries over compatible types.
  if (l_cs != nullptr && r_cs != nullptr &&
      (!l_cs->mcv.empty() || !r_cs->mcv.empty())) {
    const LogicalType l_type = InferStatColumnType(*l_src);
    const LogicalType r_type = InferStatColumnType(*r_src);
    const bool same_enc = (l_type.id != TypeId::INVALID && l_type == r_type);

    if (same_enc) {
      const double l_non_null = std::clamp(1.0 - l_nf, 0.0, 1.0);
      const double r_non_null = std::clamp(1.0 - r_nf, 0.0, 1.0);
      const double l_mcv_sum = SumMcvFrequencies(*l_cs);
      const double r_mcv_sum = SumMcvFrequencies(*r_cs);
      const double l_rem_mass = std::max(0.0, l_non_null - l_mcv_sum);
      const double r_rem_mass = std::max(0.0, r_non_null - r_mcv_sum);
      const double l_rem_ndv =
          std::max(1.0, static_cast<double>(l_cs->ndv) -
                            static_cast<double>(l_cs->mcv.size()));
      const double r_rem_ndv =
          std::max(1.0, static_cast<double>(r_cs->ndv) -
                            static_cast<double>(r_cs->mcv.size()));

      std::unordered_map<std::string, double> r_mcv_map;
      r_mcv_map.reserve(r_cs->mcv.size());
      for (const McvEntry& er : r_cs->mcv) {
        r_mcv_map.emplace(EncodeCanonicalAsc(er.value), er.freq);
      }

      double matched_mcv = 0.0;
      double l_unmatched_freq = 0.0;
      double r_matched_freq = 0.0;

      for (const McvEntry& el : l_cs->mcv) {
        const auto it = r_mcv_map.find(EncodeCanonicalAsc(el.value));
        if (it != r_mcv_map.end()) {
          matched_mcv += el.freq * it->second;
          r_matched_freq += it->second;
        } else {
          l_unmatched_freq += el.freq;
        }
      }

      const double r_unmatched_freq = std::max(0.0, r_mcv_sum - r_matched_freq);

      const double cross_lr =
          (r_rem_mass > 1e-12)
              ? (l_unmatched_freq * (r_rem_mass / r_rem_ndv))
              : 0.0;
      const double cross_rl =
          (l_rem_mass > 1e-12)
              ? (r_unmatched_freq * (l_rem_mass / l_rem_ndv))
              : 0.0;
      const double non_mcv_term =
          (l_rem_mass > 1e-12 && r_rem_mass > 1e-12)
              ? ((l_rem_mass * r_rem_mass) / std::max(l_rem_ndv, r_rem_ndv))
              : 0.0;

      return std::clamp(matched_mcv + cross_lr + cross_rl + non_mcv_term, 0.0,
                        1.0);
    }
  }

  // 3. Fallback uniform NDV formula when MCVs are absent or types differ.
  double ndv_max = 1.0;
  if (l_cs != nullptr && r_cs != nullptr) {
    ndv_max = static_cast<double>(std::max<uint64_t>({1, l_cs->ndv, r_cs->ndv}));
  } else if (l_cs != nullptr) {
    ndv_max = std::max(static_cast<double>(std::max<uint64_t>(1, l_cs->ndv)),
                       std::min(l_rows, r_rows));
  } else if (r_cs != nullptr) {
    ndv_max = std::max(static_cast<double>(std::max<uint64_t>(1, r_cs->ndv)),
                       std::min(l_rows, r_rows));
  } else {
    ndv_max = std::max(1.0, std::max(l_rows, r_rows));
  }

  return std::clamp(((1.0 - l_nf) * (1.0 - r_nf)) / ndv_max, 0.0, 1.0);
}



double EstimateSingleRangeSelectivity(
    const TableCatalogEntry& table, const std::vector<uint32_t>& key_cols,
    const IndexScanRange& rng, const std::optional<TableStats>& tbl_stats,
    double base_rows, SelectivityConfig sel_cfg) {
  // Unbounded full-index scan (`ORDER BY` / `MergeJoin` index scan) always
  // covers 100% of the index regardless of whether table stats exist yet.
  if (!rng.is_point_lookup && rng.eq_prefix_exprs.empty() &&
      !rng.range_low.has_value() && !rng.range_high.has_value() &&
      !rng.exclude_range_col_nulls) {
    return 1.0;
  }

  // Any SQL NULL constant (or NULL PSP sample parameter) in an equality prefix
  // or range bound can never match a B-tree key under SQL 3VL comparisons,
  // yielding 0.0 selectivity even when table statistics are absent.
  auto is_null_bound = [&](const BoundExpr* e) {
    auto val = ResolveConstantOrSampleParam(e, sel_cfg.sample_params);
    return val.has_value() && val->IsNull();
  };
  for (const auto& eq_expr : rng.eq_prefix_exprs) {
    if (is_null_bound(eq_expr.get())) {
      return 0.0;
    }
  }
  if ((rng.range_low.has_value() && is_null_bound(rng.range_low->expr.get())) ||
      (rng.range_high.has_value() &&
       is_null_bound(rng.range_high->expr.get()))) {
    return 0.0;
  }

  if (!tbl_stats.has_value() || tbl_stats->row_count == 0) {
    if (rng.is_point_lookup) {
      return 0.01;
    }
    if (!rng.range_low.has_value() && !rng.range_high.has_value() &&
        rng.eq_prefix_exprs.empty() && rng.exclude_range_col_nulls) {
      if (!key_cols.empty() && key_cols[0] < table.columns.size() &&
          !table.columns[key_cols[0]].nullable) {
        return 1.0;
      }
      return 0.95;
    }
    if (rng.range_low.has_value() || rng.range_high.has_value()) {
      if (auto text_sel = TryEstimateTextPrefixRangeSelectivity(
              rng.range_low, rng.range_high, nullptr);
          text_sel.has_value()) {
        return *text_sel;
      }
    }
    return CostModel::kDefaultRangeSelectivity;
  }

  // Filter `extended_stats` against `table.extended_stats` for RYOW safety.
  TableStats filtered_stats = *tbl_stats;
  FilterExtendedStatsForTable(table, &filtered_stats);

  std::vector<TableClauseItem> items;
  items.reserve(rng.eq_prefix_exprs.size() + 1);

  for (size_t i = 0; i < rng.eq_prefix_exprs.size() && i < key_cols.size();
       ++i) {
    const uint32_t col_idx = key_cols[i];
    const bool valid_col = (col_idx < table.columns.size());
    const ColumnStats* cs =
        valid_col ? FindColumnStats(filtered_stats, table.columns[col_idx].col_id)
                  : nullptr;

    double eq_sel = CostModel::kDefaultEqSelectivity;
    TableClauseItem item;
    item.is_equality = true;
    if (valid_col) {
      item.col_ids = {table.columns[col_idx].col_id};
    }

    const BoundExpr* eq_expr = rng.eq_prefix_exprs[i].get();
    if (cs != nullptr) {
      if (auto eq_val_opt =
              ResolveConstantOrSampleParam(eq_expr, sel_cfg.sample_params);
          eq_val_opt.has_value()) {
        const Value& eq_val = *eq_val_opt;
        eq_sel = EstimateColumnEqualitySelectivity(
            *cs, table.columns[col_idx].type, eq_val, base_rows);
        item.eq_const = eq_val;

        ColumnStatSource syn;
        syn.col_type = table.columns[col_idx].type;
        syn.table_id = table.table_id;
        syn.col_id = table.columns[col_idx].col_id;
        if (auto atom = BuildMcvAtomForColConst(syn, BinaryOp::EQ, eq_val);
            atom.has_value()) {
          item.mcv_clauses.push_back(McvClause{{std::move(*atom)}});
        }
      } else {
        // Dynamic non-constant equality (e.g., composite `INLJ` probe
        // `inner.c1 = outer.c1 AND inner.c2 = outer.c2`): participates in
        // Stage 2 (`dependencies`) and Stage 3 (`exponential_backoff`).
        const double non_null = std::clamp(1.0 - cs->null_frac, 0.0, 1.0);
        const double ndv = static_cast<double>(std::max<uint64_t>(1, cs->ndv));
        eq_sel = std::clamp(non_null / ndv, 0.0, 1.0);
      }
    }

    item.single_sel = eq_sel;
    items.push_back(std::move(item));
  }

  const size_t range_pos = rng.eq_prefix_exprs.size();
  if ((rng.range_low.has_value() || rng.range_high.has_value()) &&
      range_pos < key_cols.size()) {
    const uint32_t col_idx = key_cols[range_pos];
    const bool valid_col = (col_idx < table.columns.size());
    const ColumnStats* cs =
        valid_col ? FindColumnStats(filtered_stats, table.columns[col_idx].col_id)
                  : nullptr;
    const bool has_hist_or_mcv =
        (cs != nullptr && (!cs->histogram_bounds.empty() || !cs->mcv.empty()));

    TableClauseItem rng_item;
    if (valid_col) {
      rng_item.col_ids = {table.columns[col_idx].col_id};
    }

    bool handled_text_prefix = false;
    if (!has_hist_or_mcv) {
      if (auto text_sel = TryEstimateTextPrefixRangeSelectivity(
              rng.range_low, rng.range_high, cs);
          text_sel.has_value()) {
        rng_item.single_sel = *text_sel;
        handled_text_prefix = true;
      }
    }

    if (!handled_text_prefix) {
      if (cs != nullptr) {
        const LogicalType col_type = table.columns[col_idx].type;
        ColumnStatSource synthetic_src;
        synthetic_src.col_type = col_type;
        synthetic_src.table_stats = filtered_stats;
        synthetic_src.col_stats = *cs;
        synthetic_src.table_id = table.table_id;
        synthetic_src.col_id = table.columns[col_idx].col_id;

        ColumnIntervalAccum acc;
        bool dynamic_or_uncoercible = false;

        if (rng.range_low.has_value()) {
          if (auto v_opt = ResolveConstantOrSampleParam(
                  rng.range_low->expr.get(), sel_cfg.sample_params);
              v_opt.has_value()) {
            const Value& v = *v_opt;
            const BinaryOp op =
                rng.range_low->inclusive ? BinaryOp::GTE : BinaryOp::GT;
            if (v.IsNull()) {
              return 0.0;
            }
            if (!AccumulateRangeBound(synthetic_src, op, v, &acc)) {
              dynamic_or_uncoercible = true;
            } else if (auto atom = BuildMcvAtomForColConst(synthetic_src, op, v);
                       atom.has_value()) {
              rng_item.mcv_clauses.push_back(McvClause{{std::move(*atom)}});
            }
          } else {
            dynamic_or_uncoercible = true;
          }
        }

        if (rng.range_high.has_value()) {
          if (auto v_opt = ResolveConstantOrSampleParam(
                  rng.range_high->expr.get(), sel_cfg.sample_params);
              v_opt.has_value()) {
            const Value& v = *v_opt;
            const BinaryOp op =
                rng.range_high->inclusive ? BinaryOp::LTE : BinaryOp::LT;
            if (v.IsNull()) {
              return 0.0;
            }
            if (!AccumulateRangeBound(synthetic_src, op, v, &acc)) {
              dynamic_or_uncoercible = true;
            } else if (auto atom = BuildMcvAtomForColConst(synthetic_src, op, v);
                       atom.has_value()) {
              rng_item.mcv_clauses.push_back(McvClause{{std::move(*atom)}});
            }
          } else {
            dynamic_or_uncoercible = true;
          }
        }

        if (acc.contradictory) {
          return 0.0;
        }
        if (dynamic_or_uncoercible) {
          const double non_null = std::clamp(1.0 - cs->null_frac, 0.0, 1.0);
          rng_item.single_sel = std::clamp(
              non_null * CostModel::kDefaultRangeSelectivity, 0.0, 1.0);
          rng_item.mcv_clauses.clear();
        } else {
          rng_item.single_sel = EstimateColumnRangeSelectivity(
              *cs, col_type, acc.low_val, acc.low_inc, acc.high_val,
              acc.high_inc, base_rows);
        }
      } else {
        rng_item.single_sel = CostModel::kDefaultRangeSelectivity;
      }
    }

    items.push_back(std::move(rng_item));
  } else if (rng.exclude_range_col_nulls && range_pos < key_cols.size()) {
    const uint32_t col_idx = key_cols[range_pos];
    const bool valid_col = (col_idx < table.columns.size());
    const ColumnStats* cs =
        valid_col ? FindColumnStats(filtered_stats, table.columns[col_idx].col_id)
                  : nullptr;
    TableClauseItem nn_item;
    if (valid_col) {
      nn_item.col_ids = {table.columns[col_idx].col_id};
    }
    nn_item.single_sel =
        (cs != nullptr) ? std::clamp(1.0 - cs->null_frac, 0.0, 1.0)
                        : ((valid_col && !table.columns[col_idx].nullable)
                               ? 1.0
                               : 0.95);
    items.push_back(std::move(nn_item));
  }

  double sel = 1.0;
  if (items.size() == 1) {
    sel = items[0].single_sel;
  } else if (items.size() >= 2) {
    sel = EstimateSingleScanMultiColGroup(&filtered_stats, items, {}, sel_cfg);
  }

  if (rng.is_point_lookup && base_rows > 0.0) {
    sel = std::min(sel, 1.0 / base_rows);
  }
  return std::clamp(sel, 0.0, 1.0);
}



std::vector<ColumnStatSource> BuildScanColumnSources(
    const TableCatalogEntry& table,
    const std::vector<uint32_t>& projected_col_indices,
    const Catalog* catalog) {
  std::optional<TableStats> tbl_stats;
  if (catalog != nullptr) {
    tbl_stats = catalog->GetTableStats(table.table_id);
    if (tbl_stats.has_value()) {
      FilterExtendedStatsForTable(table, &(*tbl_stats));
    }
  }

  std::vector<ColumnStatSource> sources;
  sources.reserve(projected_col_indices.size());
  for (uint32_t col_idx : projected_col_indices) {
    ColumnStatSource src;
    src.table_id = table.table_id;
    if (col_idx < table.columns.size()) {
      src.col_type = table.columns[col_idx].type;
      src.col_id = table.columns[col_idx].col_id;
    }
    src.table_stats = tbl_stats;
    if (tbl_stats.has_value() && col_idx < table.columns.size()) {
      const ColumnStats* cs =
          FindColumnStats(*tbl_stats, table.columns[col_idx].col_id);
      if (cs != nullptr) {
        src.col_stats = *cs;
      }
    }
    sources.push_back(std::move(src));
  }
  return sources;
}

// Populates `pinned_constant` on projected columns constrained to a single
// non-NULL constant by a single-range `IndexScanSpec::ranges[0].eq_prefix_exprs`.
void ApplyIndexSpecPinnedConstants(
    const TableCatalogEntry& table, const IndexScanSpec& spec,
    const std::vector<uint32_t>& projected_col_indices,
    std::vector<ColumnStatSource>* sources) {
  if (spec.ranges.size() != 1 || sources == nullptr) {
    return;
  }

  std::vector<uint32_t> key_cols;
  if (spec.index.has_value()) {
    key_cols.reserve(spec.index->key_columns.size());
    for (const IndexColumnDef& kc : spec.index->key_columns) {
      key_cols.push_back(kc.col_idx);
    }
  } else {
    key_cols = table.pk_col_indices;
  }

  const IndexScanRange& rng = spec.ranges[0];
  for (size_t i = 0; i < rng.eq_prefix_exprs.size() && i < key_cols.size();
       ++i) {
    const BoundExpr* eq_expr = rng.eq_prefix_exprs[i].get();
    if (eq_expr == nullptr || eq_expr->kind != BoundExprKind::CONSTANT) {
      continue;
    }
    const Value& val = static_cast<const BoundConstantExpr&>(*eq_expr).value;
    if (val.IsNull()) {
      continue;
    }

    const uint32_t key_col_idx = key_cols[i];
    for (size_t p = 0; p < projected_col_indices.size() && p < sources->size();
         ++p) {
      if (projected_col_indices[p] == key_col_idx) {
        (*sources)[p].pinned_constant = val;
      }
    }
  }
}

// Records direct `col = <non-null constant>` equalities from `predicate` onto
// `sources[col_idx].pinned_constant`.


ColumnStatSource ProjectColumnStatSource(const BoundExpr* expr,
                                         const ColumnStatSource& child_src) {
  ColumnStatSource out = child_src;
  if (expr == nullptr || expr->kind == BoundExprKind::COLUMN_REF) {
    return out;
  }

  std::vector<LogicalType> cast_chain;
  const BoundExpr* cur = expr;
  while (cur != nullptr && cur->kind == BoundExprKind::CAST) {
    cast_chain.push_back(cur->return_type);
    cur = static_cast<const BoundCastExpr*>(cur)->arg.get();
  }

  if (out.pinned_constant.has_value()) {
    Value folded = *out.pinned_constant;
    bool cast_ok = true;
    for (auto it = cast_chain.rbegin(); it != cast_chain.rend(); ++it) {
      auto res = folded.CastTo(*it);
      if (!res.ok()) {
        cast_ok = false;
        break;
      }
      folded = std::move(res).value();
    }
    if (cast_ok) {
      out.pinned_constant = std::move(folded);
    } else {
      out.pinned_constant.reset();
    }
  }

  // Only keep base `col_stats` if the output type preserves the original type
  // family cleanly without lossy rounding (e.g., `FLOAT8 -> INT4` changes
  // cardinality/bounds and must not reuse raw `FLOAT8` histograms).
  if (!cast_chain.empty()) {
    const LogicalType target = cast_chain.front();
    const bool safe_widening =
        (out.col_type == target) ||
        (out.col_type.id == TypeId::INT4 && target.id == TypeId::INT8);
    if (!safe_widening) {
      out.col_stats.reset();
      out.scan_instance_id = 0;
      out.col_type = target;
    }
  }
  return out;
}



double EstimateSelectivityPhysical(
    const BoundExpr* predicate,
    const std::vector<ColumnStatSource>& col_sources,
    SelectivityConfig sel_cfg) {
  return EstimateSelectivityT<PhysicalColLookup>(predicate, col_sources,
                                                 sel_cfg);
}

double EstimateAndConjunctsSelectivityPhysical(
    const std::vector<const BoundExpr*>& conjuncts,
    const std::vector<ColumnStatSource>& col_sources,
    SelectivityConfig sel_cfg) {
  return EstimateAndConjunctsSelectivityT<PhysicalColLookup>(
      conjuncts, col_sources, sel_cfg);
}

double EstimateSelectivityLogical(const BoundExpr* predicate,
                                  const LogicalColumnStatMap& col_sources,
                                  SelectivityConfig sel_cfg) {
  return EstimateSelectivityT<LogicalColLookup>(predicate, col_sources,
                                                sel_cfg);
}

double EstimateAndConjunctsSelectivityLogical(
    const std::vector<const BoundExpr*>& conjuncts,
    const LogicalColumnStatMap& col_sources, SelectivityConfig sel_cfg) {
  return EstimateAndConjunctsSelectivityT<LogicalColLookup>(
      conjuncts, col_sources, sel_cfg);
}

CostEstimate EstimateJoinStepPhysical(
    JoinType join_type, const CostEstimate& left_est,
    const CostEstimate& right_est, const BoundExpr* condition,
    const std::vector<ColumnStatSource>& combined_sources, bool is_hash_join,
    const CostParameters& params, SelectivityConfig sel_cfg,
    const JoinCostContext* join_ctx) {
  return EstimateJoinStepT<PhysicalColLookup>(
      join_type, left_est, right_est, condition, combined_sources, is_hash_join,
      params, sel_cfg, join_ctx);
}

CostEstimate EstimateJoinStepLogical(
    JoinType join_type, const CostEstimate& left_est,
    const CostEstimate& right_est, const BoundExpr* condition,
    const LogicalColumnStatMap& combined_sources, bool is_hash_join,
    const CostParameters& params, SelectivityConfig sel_cfg,
    const JoinCostContext* join_ctx) {
  return EstimateJoinStepT<LogicalColLookup>(
      join_type, left_est, right_est, condition, combined_sources, is_hash_join,
      params, sel_cfg, join_ctx);
}

double EstimateEquiJoinPairsSelectivity(
    const std::vector<EquiJoinPairSpec>& pairs, double left_rows,
    double right_rows, const Catalog* catalog, uint64_t snapshot_read_ts) {
  if (pairs.empty()) {
    return 1.0;
  }

  const size_t n = pairs.size();
  std::vector<bool> consumed(n, false);
  double total_sel = 1.0;

  // ---------------------------------------------------------------------------
  // Stage 1: Both-sides-pinned constant fast-path & contradiction check.
  // ---------------------------------------------------------------------------
  // Must execute BEFORE FK-PK matching so contradictory constants (`o.a = 1
  // AND p.a = 2`) always yield `0.0` and EC-pushed composite FK prefixes
  // (`o.a = 1 AND p.a = 1`) do not over-divide by full base `N_parent`.
  for (size_t i = 0; i < n; ++i) {
    const ColumnStatSource* l_src = pairs[i].left_src;
    const ColumnStatSource* r_src = pairs[i].right_src;
    if (l_src != nullptr && r_src != nullptr &&
        l_src->pinned_constant.has_value() &&
        r_src->pinned_constant.has_value()) {
      const double sel = EstimateEquiJoinPairSelectivity(l_src, r_src,
                                                         left_rows, right_rows);
      if (sel <= 0.0) {
        return 0.0;
      }
      total_sel *= sel;
      consumed[i] = true;
    }
  }

  // ---------------------------------------------------------------------------
  // Stage 2: MVCC-safe single & composite FK-PK referential-integrity matching.
  // ---------------------------------------------------------------------------
  if (catalog != nullptr) {
    // Memoize `Catalog::GetTableById` per call so multi-column FKs look up
    // each child table at most once.
    std::unordered_map<uint32_t, std::shared_ptr<const TableCatalogEntry>>
        table_cache;
    auto get_table = [&](uint32_t tid) -> const TableCatalogEntry* {
      auto [it, inserted] = table_cache.try_emplace(tid, nullptr);
      if (inserted) {
        if (auto res = catalog->GetTableById(tid); res.ok()) {
          it->second = std::move(res).value();
        }
      }
      return it->second.get();
    };

    struct FkCandidateMatch {
      std::vector<size_t> pair_indices;
      size_t fk_arity = 0;
      uint64_t child_scan = 0;
      uint64_t parent_scan = 0;
      uint32_t fk_id = 0;
      double selectivity = 1.0;
    };

    struct AppliedFkKey {
      uint64_t child_scan = 0;
      uint64_t parent_scan = 0;
      uint32_t fk_id = 0;
      bool operator==(const AppliedFkKey&) const = default;
    };
    std::vector<AppliedFkKey> applied_fks;

    // Greedily consume the largest-arity matching FK constraint (tie-broken by
    // lowest `fk_id`) until no unconsumed non-null-safe FK group remains.
    while (true) {
      std::optional<FkCandidateMatch> best_match;

      // Examine both directed orientations (`dir == 0`: left=child, right=parent;
      // `dir == 1`: right=child, left=parent).
      struct DirectedKey {
        uint64_t child_scan = 0;
        uint32_t child_tid = 0;
        uint64_t parent_scan = 0;
        uint32_t parent_tid = 0;

        bool operator<(const DirectedKey& o) const noexcept {
          if (child_scan != o.child_scan) return child_scan < o.child_scan;
          if (child_tid != o.child_tid) return child_tid < o.child_tid;
          if (parent_scan != o.parent_scan) return parent_scan < o.parent_scan;
          return parent_tid < o.parent_tid;
        }
      };

      struct DirectedPair {
        size_t pair_idx = 0;
        const ColumnStatSource* child_src = nullptr;
        const ColumnStatSource* parent_src = nullptr;
      };

      std::map<DirectedKey, std::vector<DirectedPair>> groups;
      for (size_t i = 0; i < n; ++i) {
        if (consumed[i] || pairs[i].null_safe || !pairs[i].fk_cast_safe) {
          continue;
        }
        const ColumnStatSource* l_src = pairs[i].left_src;
        const ColumnStatSource* r_src = pairs[i].right_src;
        if (l_src == nullptr || r_src == nullptr ||
            l_src->scan_instance_id == 0 || r_src->scan_instance_id == 0 ||
            l_src->table_id == 0 || r_src->table_id == 0 ||
            l_src->scan_instance_id == r_src->scan_instance_id) {
          continue;
        }

        groups[DirectedKey{l_src->scan_instance_id, l_src->table_id,
                           r_src->scan_instance_id, r_src->table_id}]
            .push_back(DirectedPair{i, l_src, r_src});
        groups[DirectedKey{r_src->scan_instance_id, r_src->table_id,
                           l_src->scan_instance_id, l_src->table_id}]
            .push_back(DirectedPair{i, r_src, l_src});
      }

      for (const auto& [gkey, gpairs] : groups) {
        const TableCatalogEntry* child_table = get_table(gkey.child_tid);
        if (child_table == nullptr || child_table->foreign_keys.empty()) {
          continue;
        }

        for (const ForeignKeyConstraintDef& fk : child_table->foreign_keys) {
          if (fk.created_commit_ts > snapshot_read_ts ||
              fk.ref_table_id != gkey.parent_tid || fk.col_ids.empty() ||
              fk.col_ids.size() != fk.ref_col_ids.size() ||
              fk.col_ids.size() > gpairs.size()) {
            continue;
          }

          const AppliedFkKey afk{gkey.child_scan, gkey.parent_scan, fk.fk_id};
          if (std::find(applied_fks.begin(), applied_fks.end(), afk) !=
              applied_fks.end()) {
            continue;
          }

          std::vector<size_t> matched_indices;
          matched_indices.reserve(fk.col_ids.size());
          double child_non_null = 1.0;
          const TableStats* parent_tbl_stats = nullptr;
          bool all_matched = true;

          for (size_t k = 0; k < fk.col_ids.size(); ++k) {
            const DirectedPair* first_hit = nullptr;
            for (const DirectedPair& dp : gpairs) {
              if (dp.child_src->col_id == fk.col_ids[k] &&
                  dp.parent_src->col_id == fk.ref_col_ids[k]) {
                if (first_hit == nullptr) {
                  first_hit = &dp;
                }
                // Consume every duplicate copy of the exact same FK-PK pair
                // (`b.k = a.id AND b.k = a.id`) so Stage 2 / Stage 3 never
                // square referential selectivity.
                matched_indices.push_back(dp.pair_idx);
              }
            }
            if (first_hit == nullptr) {
              all_matched = false;
              break;
            }

            // PostgreSQL `MATCH SIMPLE`: a child row joins only if every FK
            // column is non-NULL (a column pinned to a non-NULL constant has
            // effective null_frac = 0).
            if (!first_hit->child_src->pinned_constant.has_value() &&
                first_hit->child_src->col_stats.has_value()) {
              child_non_null *=
                  (1.0 - std::clamp(first_hit->child_src->col_stats->null_frac,
                                    0.0, 1.0));
            }
            if (parent_tbl_stats == nullptr &&
                first_hit->parent_src->table_stats.has_value()) {
              parent_tbl_stats = &(*first_hit->parent_src->table_stats);
            }
          }

          if (!all_matched) {
            continue;
          }

          // Prefer zero-copy `parent_src->table_stats`; only consult `catalog`
          // if absent on the `ColumnStatSource`.
          std::optional<TableStats> fallback_parent_stats;
          if (parent_tbl_stats == nullptr) {
            fallback_parent_stats = catalog->GetTableStats(gkey.parent_tid);
            if (fallback_parent_stats.has_value()) {
              parent_tbl_stats = &(*fallback_parent_stats);
            }
          }
          if (parent_tbl_stats == nullptr) {
            continue;
          }

          const double sel_fk =
              (parent_tbl_stats->row_count == 0)
                  ? 0.0
                  : std::clamp(
                        child_non_null /
                            static_cast<double>(parent_tbl_stats->row_count),
                        0.0, 1.0);

          const bool better =
              !best_match.has_value() ||
              fk.col_ids.size() > best_match->fk_arity ||
              (fk.col_ids.size() == best_match->fk_arity &&
               fk.fk_id < best_match->fk_id);
          if (better) {
            best_match = FkCandidateMatch{std::move(matched_indices),
                                          fk.col_ids.size(), gkey.child_scan,
                                          gkey.parent_scan, fk.fk_id, sel_fk};
          }
        }
      }

      if (!best_match.has_value()) {
        break;
      }

      applied_fks.push_back(AppliedFkKey{
          best_match->child_scan, best_match->parent_scan, best_match->fk_id});
      total_sel *= best_match->selectivity;
      for (size_t idx : best_match->pair_indices) {
        consumed[idx] = true;
      }
      if (total_sel <= 0.0) {
        return 0.0;
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Stage 3: Remaining unconsumed equi-join pairs via standard MCV / NDV model.
  // ---------------------------------------------------------------------------
  for (size_t i = 0; i < n; ++i) {
    if (consumed[i]) {
      continue;
    }
    double pair_sel = EstimateEquiJoinPairSelectivity(
        pairs[i].left_src, pairs[i].right_src, left_rows, right_rows);
    if (pairs[i].null_safe && pairs[i].left_src != nullptr &&
        pairs[i].right_src != nullptr &&
        pairs[i].left_src->col_stats.has_value() &&
        pairs[i].right_src->col_stats.has_value()) {
      const double l_nf =
          std::clamp(pairs[i].left_src->col_stats->null_frac, 0.0, 1.0);
      const double r_nf =
          std::clamp(pairs[i].right_src->col_stats->null_frac, 0.0, 1.0);
      pair_sel = std::clamp(pair_sel + l_nf * r_nf, 0.0, 1.0);
    }
    total_sel *= pair_sel;
  }

  return std::clamp(total_sel, 0.0, 1.0);
}

void ApplyFilterPinnedConstantsPhysical(
    const BoundExpr* predicate, std::vector<ColumnStatSource>* sources) {
  ApplyFilterPinnedConstantsT<PhysicalColLookup>(predicate, sources);
}

void ClearPinnedConstantsPhysical(
    std::vector<ColumnStatSource>* sources) noexcept {
  if (sources == nullptr) {
    return;
  }
  for (ColumnStatSource& src : *sources) {
    src.pinned_constant.reset();
    // Clearing nullable outer-join / set-op / recursive boundaries also clears
    // `scan_instance_id` so synthetic NULL-padded or multi-branch rows never
    // invoke base-table extended statistics or backoff.
    src.scan_instance_id = 0;
  }
}

void ApplyFilterPinnedConstantsLogical(const BoundExpr* predicate,
                                       LogicalColumnStatMap* col_sources) {
  ApplyFilterPinnedConstantsT<LogicalColLookup>(predicate, col_sources);
}

void ClearPinnedConstantsLogical(LogicalColumnStatMap* col_sources) noexcept {
  if (col_sources == nullptr) {
    return;
  }
  for (auto& [binding, src] : *col_sources) {
    src.pinned_constant.reset();
    src.scan_instance_id = 0;
  }
}

namespace {

// Shared core for multi-column `GROUP BY` and `DISTINCT` cardinality estimation
// across both logical (`ColumnBinding`) and physical (`col_idx`) plans.
//
// Invariants:
//   1. Columns are partitioned strictly by `(scan_instance_id, table_id)`,
//      skipping `scan_instance_id == 0 || table_id == 0` so self-joins,
//      nullable outer-join sides, and set-op outputs never share base-table
//      `ndistinct` entries.
//   2. Within each scan instance with `>= 2` distinct `col_id`s, greedily
//      covers the largest matching `NdistinctEntry` subset `⊆ remaining`
//      (tie-broken by lowest `ndv` for conservative deduplication, then lowest
//      `stat_id`) before multiplying remaining single-column `ndv`s.
//   3. Caps each scan instance at `table_stats.row_count` and applies smooth
//      Cardenas / Yao occupancy scaling `D * (1 - (1 - 1/D)^child_rows)` when
//      upstream filters reduced `child_rows < total_base_rows`.
double EstimateDistinctFromSources(
    const std::vector<const ColumnStatSource*>& sources,
    size_t unknown_expr_count, double child_rows, bool enable_extended_stats,
    double unknown_col_default_ndv, bool* out_used_extended_ndistinct) {
  if (out_used_extended_ndistinct != nullptr) {
    *out_used_extended_ndistinct = false;
  }

  if (child_rows <= 0.0 || !std::isfinite(child_rows)) {
    return 0.0;
  }

  constexpr double kMaxRawNdv = 1e18;

  struct ScanGroupKey {
    uint64_t scan_instance_id = 0;
    uint32_t table_id = 0;

    bool operator<(const ScanGroupKey& o) const noexcept {
      if (scan_instance_id != o.scan_instance_id) {
        return scan_instance_id < o.scan_instance_id;
      }
      return table_id < o.table_id;
    }
  };

  std::map<ScanGroupKey, std::map<uint32_t, const ColumnStatSource*>>
      scan_groups;
  double extra_ndv = 1.0;

  for (const ColumnStatSource* src : sources) {
    if (src == nullptr || !src->col_stats.has_value()) {
      extra_ndv = std::min(kMaxRawNdv, extra_ndv * unknown_col_default_ndv);
      continue;
    }

    if (src->scan_instance_id != 0 && src->table_id != 0) {
      scan_groups[ScanGroupKey{src->scan_instance_id, src->table_id}]
          .try_emplace(src->col_id, src);
    } else {
      const double ndv =
          static_cast<double>(std::max<uint64_t>(1, src->col_stats->ndv));
      extra_ndv = std::min(kMaxRawNdv, extra_ndv * ndv);
    }
  }

  for (size_t i = 0; i < unknown_expr_count; ++i) {
    extra_ndv = std::min(kMaxRawNdv, extra_ndv * unknown_col_default_ndv);
  }

  double total_raw_ndv = 1.0;
  double total_base_rows = 1.0;
  bool has_base_rows = false;

  for (const auto& [_, col_map] : scan_groups) {
    std::vector<uint32_t> remaining;
    remaining.reserve(col_map.size());
    const TableStats* tbl_stats = nullptr;

    for (const auto& [cid, src] : col_map) {
      remaining.push_back(cid);
      if (tbl_stats == nullptr && src != nullptr &&
          src->table_stats.has_value()) {
        tbl_stats = &(*src->table_stats);
      }
    }

    double group_ndv = 1.0;

    // Greedily cover the largest multi-column `NdistinctEntry` subset of
    // `remaining` until no entry covers `>= 2` uncovered columns.
    if (enable_extended_stats && remaining.size() >= 2 &&
        tbl_stats != nullptr && !tbl_stats->extended_stats.empty()) {
      while (remaining.size() >= 2) {
        const NdistinctEntry* best_entry = nullptr;
        uint32_t best_stat_id = std::numeric_limits<uint32_t>::max();

        for (const ExtendedStatData& ext : tbl_stats->extended_stats) {
          for (const NdistinctEntry& entry : ext.ndistinct) {
            if (entry.col_ids.size() < 2 ||
                entry.col_ids.size() > remaining.size()) {
              continue;
            }
            const bool is_subset = std::includes(
                remaining.begin(), remaining.end(), entry.col_ids.begin(),
                entry.col_ids.end());
            if (!is_subset) {
              continue;
            }
            if (best_entry == nullptr ||
                entry.col_ids.size() > best_entry->col_ids.size() ||
                (entry.col_ids.size() == best_entry->col_ids.size() &&
                 (entry.ndv < best_entry->ndv ||
                  (entry.ndv == best_entry->ndv &&
                   ext.stat_id < best_stat_id)))) {
              best_entry = &entry;
              best_stat_id = ext.stat_id;
            }
          }
        }

        if (best_entry == nullptr) {
          break;
        }

        const double ndv =
            static_cast<double>(std::max<uint64_t>(1, best_entry->ndv));
        group_ndv = std::min(kMaxRawNdv, group_ndv * ndv);

        if (out_used_extended_ndistinct != nullptr) {
          *out_used_extended_ndistinct = true;
        }

        // Remove covered columns from `remaining` (both vectors are sorted).
        std::vector<uint32_t> next_remaining;
        next_remaining.reserve(remaining.size() - best_entry->col_ids.size());
        std::set_difference(remaining.begin(), remaining.end(),
                            best_entry->col_ids.begin(),
                            best_entry->col_ids.end(),
                            std::back_inserter(next_remaining));
        remaining = std::move(next_remaining);
      }
    }

    // Multiply any remaining uncovered single columns in this scan instance.
    for (uint32_t cid : remaining) {
      const ColumnStatSource* src = col_map.at(cid);
      const double ndv =
          (src != nullptr && src->col_stats.has_value())
              ? static_cast<double>(std::max<uint64_t>(1, src->col_stats->ndv))
              : unknown_col_default_ndv;
      group_ndv = std::min(kMaxRawNdv, group_ndv * ndv);
    }

    // Cap per-scan-instance distinct count at base table cardinality.
    if (tbl_stats != nullptr && tbl_stats->row_count > 0) {
      const double base_rows = static_cast<double>(tbl_stats->row_count);
      group_ndv = std::min(group_ndv, base_rows);
      total_base_rows = std::min(kMaxRawNdv, total_base_rows * base_rows);
      has_base_rows = true;
    }

    total_raw_ndv = std::min(kMaxRawNdv, total_raw_ndv * group_ndv);
  }

  total_raw_ndv = std::min(kMaxRawNdv, total_raw_ndv * extra_ndv);

  // Smooth Cardenas / Yao occupancy scaling when upstream filters reduced
  // `child_rows` strictly below the base-table domain cardinality.
  const double cap = std::min(child_rows, total_raw_ndv);
  if (has_base_rows && total_raw_ndv > 1.0 && child_rows < total_base_rows) {
    if (cap <= 1.0) {
      return std::max(0.0, cap);
    }
    const double exponent = child_rows * std::log1p(-1.0 / total_raw_ndv);
    const double scaled = total_raw_ndv * (-std::expm1(exponent));
    if (std::isfinite(scaled)) {
      return std::clamp(scaled, 1.0, cap);
    }
  }

  return std::max(0.0, cap);
}

}  // namespace

double EstimateMultiColDistinctRowsLogical(
    const std::vector<const BoundExpr*>& exprs,
    const LogicalColumnStatMap& col_sources, double child_rows,
    bool enable_extended_stats, double unknown_col_default_ndv) {
  if (exprs.empty()) {
    return 1.0;
  }

  std::vector<const ColumnStatSource*> sources;
  sources.reserve(exprs.size());
  std::unordered_set<ColumnBinding> seen_bindings;
  size_t unknown_count = 0;

  for (const BoundExpr* expr : exprs) {
    const auto* ref = UnwrapCastColumnRef(expr);
    if (ref != nullptr && ref->binding.IsValid()) {
      if (!seen_bindings.insert(ref->binding).second) {
        continue;
      }
      if (const auto it = col_sources.find(ref->binding);
          it != col_sources.end() && it->second.col_stats.has_value()) {
        sources.push_back(&it->second);
        continue;
      }
    }
    ++unknown_count;
  }

  return EstimateDistinctFromSources(sources, unknown_count, child_rows,
                                     enable_extended_stats,
                                     unknown_col_default_ndv, nullptr);
}

double EstimateMultiColDistinctRowsPhysical(
    const std::vector<const BoundExpr*>& exprs,
    const std::vector<ColumnStatSource>& col_sources, double child_rows,
    bool enable_extended_stats, double unknown_col_default_ndv) {
  if (exprs.empty()) {
    return 1.0;
  }

  std::vector<const ColumnStatSource*> sources;
  sources.reserve(exprs.size());
  std::unordered_set<uint32_t> seen_slots;
  size_t unknown_count = 0;

  for (const BoundExpr* expr : exprs) {
    const auto* ref = UnwrapCastColumnRef(expr);
    if (ref != nullptr && ref->col_idx < col_sources.size()) {
      if (!seen_slots.insert(ref->col_idx).second) {
        continue;
      }
      if (col_sources[ref->col_idx].col_stats.has_value()) {
        sources.push_back(&col_sources[ref->col_idx]);
        continue;
      }
    }
    ++unknown_count;
  }

  return EstimateDistinctFromSources(sources, unknown_count, child_rows,
                                     enable_extended_stats,
                                     unknown_col_default_ndv, nullptr);
}

std::optional<double> EstimateDistinctNodeRowsLogical(
    const std::vector<ColumnBinding>& bindings,
    const LogicalColumnStatMap& col_sources, double child_rows,
    bool enable_extended_stats) {
  if (!enable_extended_stats || bindings.empty() || child_rows <= 0.0) {
    return std::nullopt;
  }

  std::vector<const ColumnStatSource*> sources;
  sources.reserve(bindings.size());
  std::unordered_set<ColumnBinding> seen;

  for (const ColumnBinding& b : bindings) {
    if (!seen.insert(b).second) {
      continue;
    }
    const auto it = col_sources.find(b);
    if (it == col_sources.end() || !it->second.col_stats.has_value()) {
      return std::nullopt;
    }
    sources.push_back(&it->second);
  }

  bool used_extended = false;
  const double est = EstimateDistinctFromSources(
      sources, /*unknown_expr_count=*/0, child_rows,
      /*enable_extended_stats=*/true, /*unknown_col_default_ndv=*/10.0,
      &used_extended);
  if (!used_extended) {
    return std::nullopt;
  }
  return (child_rows >= 1.0) ? std::max(1.0, est) : est;
}

std::optional<double> EstimateDistinctNodeRowsPhysical(
    const std::vector<ColumnStatSource>& col_sources, double child_rows,
    bool enable_extended_stats) {
  if (!enable_extended_stats || col_sources.empty() || child_rows <= 0.0) {
    return std::nullopt;
  }

  std::vector<const ColumnStatSource*> sources;
  sources.reserve(col_sources.size());

  for (const ColumnStatSource& src : col_sources) {
    if (!src.col_stats.has_value()) {
      return std::nullopt;
    }
    sources.push_back(&src);
  }

  bool used_extended = false;
  const double est = EstimateDistinctFromSources(
      sources, /*unknown_expr_count=*/0, child_rows,
      /*enable_extended_stats=*/true, /*unknown_col_default_ndv=*/10.0,
      &used_extended);
  if (!used_extended) {
    return std::nullopt;
  }
  return (child_rows >= 1.0) ? std::max(1.0, est) : est;
}

namespace {

// Unwraps lossless integer widening (`INT4 -> INT8`), identity, or `SQL_NULL`
// casts inserted by `BindGenerateSeries` / `BindUnnest` before inspecting a
// constant literal.
const BoundExpr* UnwrapLosslessTableFuncArgCast(const BoundExpr* expr) noexcept {
  while (expr != nullptr && expr->kind == BoundExprKind::CAST) {
    const auto& cast = static_cast<const BoundCastExpr&>(*expr);
    if (cast.arg == nullptr) {
      return expr;
    }
    const TypeId from_id = cast.arg->return_type.id;
    const TypeId to_id = cast.return_type.id;
    const bool same_type = (cast.arg->return_type == cast.return_type);
    const bool int_widen = (from_id == TypeId::INT4 && to_id == TypeId::INT8);
    const bool null_cast = (from_id == TypeId::SQL_NULL);
    if (same_type || int_widen || null_cast) {
      expr = cast.arg.get();
      continue;
    }
    break;
  }
  return expr;
}

struct ConstIntArg {
  bool is_const = false;
  bool is_null = false;
  int64_t value = 0;
};

ConstIntArg ExtractConstIntArg(const BoundExpr* expr) noexcept {
  const BoundExpr* unwrapped = UnwrapLosslessTableFuncArgCast(expr);
  if (unwrapped == nullptr || unwrapped->kind != BoundExprKind::CONSTANT) {
    return {};
  }
  const Value& v = static_cast<const BoundConstantExpr&>(*unwrapped).value;
  if (v.IsNull()) {
    return ConstIntArg{/*is_const=*/true, /*is_null=*/true, 0};
  }
  if (v.Type().id == TypeId::INT4) {
    return ConstIntArg{/*is_const=*/true, /*is_null=*/false,
                       static_cast<int64_t>(v.GetInt4())};
  }
  if (v.Type().id == TypeId::INT8) {
    return ConstIntArg{/*is_const=*/true, /*is_null=*/false, v.GetInt8()};
  }
  return {};
}

// Estimates the non-NULL serialized byte width of a constant `Value` (matching
// `stats_analyzer.cpp` `avg_width` conventions, including nested `ARRAY` and
// `STRUCT` payloads).
int32_t EstimateConstValueWidth(const Value& v) noexcept {
  if (v.IsNull()) {
    return 0;
  }
  constexpr uint64_t kMaxNestedWidth = 1ULL << 20;
  switch (v.Type().id) {
    case TypeId::TEXT:
      return static_cast<int32_t>(
          std::min<size_t>(v.GetText().size(), 1u << 20));
    case TypeId::BYTEA:
      return static_cast<int32_t>(
          std::min<size_t>(v.GetBytea().size(), 1u << 20));
    case TypeId::JSONB:
      return static_cast<int32_t>(
          std::min<size_t>(v.GetJsonb().size(), 1u << 20));
    case TypeId::ARRAY: {
      uint64_t sum = 4;
      for (const Value& elem : v.GetArray()) {
        sum += static_cast<uint64_t>(EstimateConstValueWidth(elem)) + 1u;
        if (sum >= kMaxNestedWidth) {
          return static_cast<int32_t>(kMaxNestedWidth);
        }
      }
      return static_cast<int32_t>(sum);
    }
    case TypeId::STRUCT: {
      uint64_t sum = 4;
      for (const Value& field : v.GetStruct()) {
        sum += static_cast<uint64_t>(EstimateConstValueWidth(field)) + 1u;
        if (sum >= kMaxNestedWidth) {
          return static_cast<int32_t>(kMaxNestedWidth);
        }
      }
      return static_cast<int32_t>(sum);
    }
    default:
      return CostModel::DefaultTypeWidthBytes(v.Type());
  }
}

bool IsSortableScalarType(TypeId id) noexcept {
  switch (id) {
    case TypeId::BOOLEAN:
    case TypeId::INT4:
    case TypeId::INT8:
    case TypeId::FLOAT8:
    case TypeId::NUMERIC:
    case TypeId::TEXT:
    case TypeId::BYTEA:
    case TypeId::DATE:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
    case TypeId::UUID:
      return true;
    case TypeId::INTERVAL:
    case TypeId::JSONB:
    case TypeId::ARRAY:
    case TypeId::STRUCT:
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return false;
  }
  return false;
}

// Populates `TableFuncEstimate` statistics for a constant array element list
// (used for both folded `TypeId::ARRAY` constants and constant `__make_array`).
void PopulateUnnestConstElementsStats(const std::vector<Value>& elems,
                                      const std::vector<ColumnSchema>& schema,
                                      TableFuncEstimate* out) {
  const size_t n = elems.size();
  out->estimated_rows = static_cast<double>(n);
  out->known_empty = (n == 0);
  out->max_one_row = (n <= 1);

  size_t null_count = 0;
  uint64_t total_width = 0;
  std::unordered_set<std::string> distinct_keys;
  distinct_keys.reserve(n);
  const Value* min_v = nullptr;
  const Value* max_v = nullptr;

  const LogicalType col_type =
      schema.empty() ? LogicalType{TypeId::INVALID} : schema[0].type;
  const bool sortable = IsSortableScalarType(col_type.id);

  for (const Value& elem : elems) {
    if (elem.IsNull()) {
      ++null_count;
      continue;
    }
    total_width +=
        static_cast<uint64_t>(std::max(1, EstimateConstValueWidth(elem)));
    // Use canonical MemComparable encoding for sortable scalar types so
    // deduplication is O(M) and treats IEEE `NaN == NaN` consistently with
    // `Distinct` / `HashAgg` / `CompareCanonicalAsc`.
    if (IsSortableScalarType(elem.Type().id)) {
      distinct_keys.insert(EncodeCanonicalAsc(elem));
    } else {
      distinct_keys.insert(elem.ToPgText());
    }
    if (sortable && elem.Type() == col_type) {
      if (min_v == nullptr || CompareCanonicalAsc(elem, *min_v) < 0) {
        min_v = &elem;
      }
      if (max_v == nullptr || CompareCanonicalAsc(elem, *max_v) > 0) {
        max_v = &elem;
      }
    }
  }

  out->col0_non_null = (null_count == 0);
  out->col0_unique = (n > 0 && null_count == 0 && distinct_keys.size() == n);

  if (!schema.empty()) {
    ColumnStatSource src;
    src.col_type = col_type;
    if (n > 0) {
      const size_t non_null_count = n - null_count;
      ColumnStats cs;
      cs.col_id = 0;
      cs.null_frac = static_cast<double>(null_count) / static_cast<double>(n);
      cs.ndv = static_cast<uint64_t>(distinct_keys.size());
      if (min_v != nullptr) {
        cs.min_val = *min_v;
      }
      if (max_v != nullptr) {
        cs.max_val = *max_v;
      }
      cs.avg_width =
          (non_null_count > 0)
              ? static_cast<int32_t>(std::clamp<uint64_t>(
                    (total_width + non_null_count / 2) / non_null_count, 1u,
                    1u << 20))
              : CostModel::DefaultTypeWidthBytes(col_type);
      TableStats ts;
      ts.row_count = static_cast<uint64_t>(n);
      ts.column_stats.push_back(cs);
      src.table_stats = std::move(ts);
      src.col_stats = std::move(cs);
    }
    out->col_sources[0] = std::move(src);
  }
}

// Clamps a row estimate safely into `[0, cap]` (or `[1, cap]` when `cap >= 1`),
// guaranteeing `lo <= hi` so `std::clamp` can NEVER exhibit undefined behavior
// when an upstream filter reduces a branch below `1.0` rows.
double SafeClampRows(double est, double cap) noexcept {
  if (cap <= 0.0) {
    return 0.0;
  }
  if (cap < 1.0) {
    return std::clamp(est, 0.0, cap);
  }
  return std::clamp(est, 1.0, cap);
}

}  // namespace

TableFuncEstimate EstimateTableFuncProperties(
    const TableFunction* func,
    const std::vector<std::unique_ptr<BoundExpr>>& args,
    const std::vector<ColumnSchema>& schema) {
  TableFuncEstimate out;
  out.col_sources.resize(schema.size());
  for (size_t i = 0; i < schema.size(); ++i) {
    out.col_sources[i].col_type = schema[i].type;
  }

  if (func == nullptr) {
    return out;
  }

  if (func->name == "generate_series") {
    // Default calibrated row count for dynamic `generate_series` arguments
    // (matching PostgreSQL's 1000-row SRF estimate).
    out.estimated_rows = 1000.0;

    if (args.size() < 2 || args.size() > 3) {
      return out;
    }

    const ConstIntArg start_arg = ExtractConstIntArg(args[0].get());
    const ConstIntArg stop_arg = ExtractConstIntArg(args[1].get());
    const ConstIntArg step_arg =
        (args.size() >= 3)
            ? ExtractConstIntArg(args[2].get())
            : ConstIntArg{/*is_const=*/true, /*is_null=*/false, 1};

    // Preserve runtime errors in any sibling argument before marking empty,
    // unwrapping lossless `INT4 -> INT8` / `SQL_NULL` casts inserted by
    // `BindGenerateSeries` so unfolded `generate_series(1, NULL)` still prunes.
    const bool any_arg_fault =
        std::any_of(args.begin(), args.end(), [](const auto& a) {
          return MayRaiseRuntimeError(UnwrapLosslessTableFuncArgCast(a.get()));
        });

    if ((start_arg.is_const && start_arg.is_null) ||
        (stop_arg.is_const && stop_arg.is_null) ||
        (step_arg.is_const && step_arg.is_null)) {
      if (!any_arg_fault) {
        out.estimated_rows = 0.0;
        out.known_empty = true;
        out.max_one_row = true;
      }
      return out;
    }

    if (!start_arg.is_const || !stop_arg.is_const || !step_arg.is_const) {
      return out;
    }

    // `step == 0` raises a runtime error (`22023` / `22003`): NEVER mark
    // `known_empty = true` so empty-input pruning cannot swallow the error.
    if (step_arg.value == 0) {
      out.estimated_rows = 1.0;
      out.known_empty = false;
      out.max_one_row = false;
      return out;
    }

    if ((step_arg.value > 0 && start_arg.value > stop_arg.value) ||
        (step_arg.value < 0 && start_arg.value < stop_arg.value)) {
      out.estimated_rows = 0.0;
      out.known_empty = true;
      out.max_one_row = true;
      return out;
    }

    // Compute exact row count and endpoints in 128-bit arithmetic to avoid
    // signed 64-bit overflow on `[INT64_MIN, INT64_MAX]`.
    const __int128 s128 = static_cast<__int128>(start_arg.value);
    const __int128 e128 = static_cast<__int128>(stop_arg.value);
    const __int128 st128 = static_cast<__int128>(step_arg.value);
    const __int128 diff = (st128 > 0) ? (e128 - s128) : (s128 - e128);
    const __int128 abs_step = (st128 > 0) ? st128 : -st128;
    const __int128 cnt = diff / abs_step + 1;
    const __int128 last = s128 + (cnt - 1) * st128;
    const int64_t min_i64 = static_cast<int64_t>(std::min(s128, last));
    const int64_t max_i64 = static_cast<int64_t>(std::max(s128, last));

    out.estimated_rows = static_cast<double>(cnt);
    out.known_empty = false;
    out.max_one_row = (cnt <= 1);
    out.col0_non_null = true;
    out.col0_unique = true;

    if (!schema.empty()) {
      const LogicalType col_type = schema[0].type;
      const uint64_t ucnt =
          (cnt > static_cast<__int128>(std::numeric_limits<uint64_t>::max()))
              ? std::numeric_limits<uint64_t>::max()
              : static_cast<uint64_t>(cnt);
      ColumnStats cs;
      cs.col_id = 0;
      cs.null_frac = 0.0;
      cs.ndv = ucnt;
      if (col_type.id == TypeId::INT4) {
        cs.min_val = Value::MakeInt4(static_cast<int32_t>(min_i64));
        cs.max_val = Value::MakeInt4(static_cast<int32_t>(max_i64));
        cs.avg_width = 4;
      } else {
        cs.min_val = Value::MakeInt8(min_i64);
        cs.max_val = Value::MakeInt8(max_i64);
        cs.avg_width = 8;
      }
      TableStats ts;
      ts.row_count = ucnt;
      ts.column_stats.push_back(cs);
      out.col_sources[0].col_type = col_type;
      out.col_sources[0].table_stats = std::move(ts);
      out.col_sources[0].col_stats = std::move(cs);
    }
    return out;
  }

  if (func->name == "unnest") {
    out.estimated_rows = 10.0;
    if (args.empty() || args[0] == nullptr) {
      return out;
    }

    const BoundExpr* unwrapped = UnwrapLosslessTableFuncArgCast(args[0].get());
    if (unwrapped == nullptr) {
      return out;
    }

    if (unwrapped->kind == BoundExprKind::CONSTANT) {
      const Value& v = static_cast<const BoundConstantExpr&>(*unwrapped).value;
      if (v.IsNull()) {
        out.estimated_rows = 0.0;
        out.known_empty = true;
        out.max_one_row = true;
        return out;
      }
      if (v.Type().id == TypeId::ARRAY) {
        PopulateUnnestConstElementsStats(v.GetArray(), schema, &out);
      }
      return out;
    }

    // Handle unfolded `ARRAY[e1, e2, ...]` (`BoundScalarFuncExpr` with
    // `func->name == "__make_array"`). Check `MayRaiseRuntimeError` per
    // element (never on `__make_array` itself, which is conservatively marked
    // potentially faulting) so fault-bearing elements like `1 / 0` are never
    // pruned away.
    if (unwrapped->kind == BoundExprKind::SCALAR_FUNC) {
      const auto& sf = static_cast<const BoundScalarFuncExpr&>(*unwrapped);
      if (sf.func != nullptr && sf.func->name == "__make_array") {
        const size_t n = sf.args.size();
        const bool any_elem_fault = std::any_of(
            sf.args.begin(), sf.args.end(),
            [](const auto& a) { return MayRaiseRuntimeError(a.get()); });

        if (!any_elem_fault) {
          bool all_const = true;
          std::vector<Value> elems;
          elems.reserve(n);
          for (const auto& a : sf.args) {
            const BoundExpr* ea = UnwrapLosslessTableFuncArgCast(a.get());
            if (ea == nullptr || ea->kind != BoundExprKind::CONSTANT) {
              all_const = false;
              break;
            }
            elems.push_back(static_cast<const BoundConstantExpr&>(*ea).value);
          }
          if (all_const) {
            PopulateUnnestConstElementsStats(elems, schema, &out);
            return out;
          }
        }

        out.estimated_rows = static_cast<double>(n);
        out.known_empty = (n == 0) && !any_elem_fault;
        out.max_one_row = (n <= 1);
      }
    }
    return out;
  }

  return out;
}

double EstimateSetOpRows(
    ast::SetOpKind op, double left_rows, double right_rows,
    const std::vector<const ColumnStatSource*>& left_srcs,
    const std::vector<const ColumnStatSource*>& right_srcs,
    bool enable_extended_stats) {
  const double l = std::max(0.0, left_rows);
  const double r = std::max(0.0, right_rows);
  const bool is_intersect =
      (op == ast::SetOpKind::INTERSECT || op == ast::SetOpKind::INTERSECT_ALL);
  const bool is_dedup =
      (op == ast::SetOpKind::INTERSECT || op == ast::SetOpKind::EXCEPT);

  // Short-circuit provably empty branches first.
  if (l <= 0.0) {
    return 0.0;
  }
  if (is_intersect && r <= 0.0) {
    return 0.0;
  }

  auto try_estimate_distinct =
      [&](const std::vector<const ColumnStatSource*>& srcs,
          double rows) -> std::optional<double> {
    if (srcs.empty() || rows <= 0.0) {
      return std::nullopt;
    }
    for (const ColumnStatSource* src : srcs) {
      if (src == nullptr || !src->col_stats.has_value()) {
        return std::nullopt;
      }
    }
    return EstimateDistinctFromSources(srcs, /*unknown_expr_count=*/0, rows,
                                       enable_extended_stats,
                                       /*unknown_col_default_ndv=*/10.0,
                                       nullptr);
  };

  const std::optional<double> d_left_opt = try_estimate_distinct(left_srcs, l);
  if (!is_intersect && r <= 0.0) {
    return (is_dedup && d_left_opt.has_value())
               ? SafeClampRows(*d_left_opt, std::min(l, *d_left_opt))
               : l;
  }

  const std::optional<double> d_right_opt =
      try_estimate_distinct(right_srcs, r);

  if (d_left_opt.has_value() && d_right_opt.has_value() && *d_left_opt > 0.0 &&
      *d_right_opt > 0.0) {
    const double d_left = *d_left_opt;
    const double d_right = *d_right_opt;
    const double overlap_ratio =
        std::clamp(std::min(d_left, d_right) / std::max(d_left, d_right), 0.0,
                   1.0);

    switch (op) {
      case ast::SetOpKind::INTERSECT: {
        const double cap = std::min({l, r, d_left, d_right});
        const double est = std::min(d_left, d_right) * std::sqrt(overlap_ratio);
        return SafeClampRows(est, cap);
      }
      case ast::SetOpKind::INTERSECT_ALL: {
        const double cap = std::min(l, r);
        const double est =
            cap * std::clamp(std::sqrt(overlap_ratio), 0.05, 1.0);
        return SafeClampRows(est, cap);
      }
      case ast::SetOpKind::EXCEPT: {
        const double elim_frac =
            std::clamp(d_right / std::max(d_left, d_right), 0.0, 0.9);
        const double cap = std::min(l, d_left);
        const double est = d_left * (1.0 - elim_frac);
        return SafeClampRows(est, cap);
      }
      case ast::SetOpKind::EXCEPT_ALL: {
        const double elim_frac =
            std::clamp(r / std::max(1.0, l + r), 0.0, 0.9);
        const double est = l * (1.0 - elim_frac);
        return SafeClampRows(est, l);
      }
      case ast::SetOpKind::UNION:
      case ast::SetOpKind::UNION_ALL:
      case ast::SetOpKind::NONE:
        break;
    }
  }

  // Fallback when column statistics are unavailable on either branch.
  const double cap = is_intersect ? std::min(l, r) : l;
  const double raw = is_intersect ? (std::min(l, r) * 0.5) : (l * 0.5);
  return SafeClampRows(raw, cap);
}

}  // namespace rocksql::optimizer_detail

namespace rocksql {

double CostModel::EstimateColumnParamSelectivity(const ColumnStats& cs,
                                                 LogicalType col_type,
                                                 BinaryOp op, const Value& val,
                                                 double table_rows) {
  if (val.IsNull()) {
    return 0.0;
  }
  const double rows = std::max(1.0, table_rows);
  if (op == BinaryOp::EQ) {
    return std::clamp(
        optimizer_detail::EstimateColumnEqualitySelectivity(cs, col_type, val,
                                                            rows),
        0.0, 1.0);
  }
  if (op == BinaryOp::LT || op == BinaryOp::LTE || op == BinaryOp::GT ||
      op == BinaryOp::GTE) {
    ColumnStatSource syn;
    syn.col_type = col_type;
    syn.col_stats = cs;
    optimizer_detail::ColumnIntervalAccum acc;
    if (!optimizer_detail::AccumulateRangeBound(syn, op, val, &acc)) {
      const double non_null = std::clamp(1.0 - cs.null_frac, 0.0, 1.0);
      return std::clamp(non_null * CostModel::kDefaultRangeSelectivity, 0.0,
                        1.0);
    }
    if (acc.contradictory) {
      return 0.0;
    }
    return std::clamp(
        optimizer_detail::EstimateColumnRangeSelectivity(
            cs, col_type, acc.low_val, acc.low_inc, acc.high_val, acc.high_inc,
            rows),
        0.0, 1.0);
  }
  return CostModel::kDefaultOtherSelectivity;
}

double CostModel::EstimateColumnRangeSelectivity(
    const ColumnStats& cs, LogicalType col_type, const Value& low_val,
    bool low_inc, const Value& high_val, bool high_inc, double table_rows) {
  if (low_val.IsNull() || high_val.IsNull()) {
    return 0.0;
  }
  const double rows = std::max(1.0, table_rows);
  ColumnStatSource syn;
  syn.col_type = col_type;
  syn.col_stats = cs;
  optimizer_detail::ColumnIntervalAccum acc;
  const BinaryOp lo_op = low_inc ? BinaryOp::GTE : BinaryOp::GT;
  const BinaryOp hi_op = high_inc ? BinaryOp::LTE : BinaryOp::LT;
  if (!optimizer_detail::AccumulateRangeBound(syn, lo_op, low_val, &acc) ||
      !optimizer_detail::AccumulateRangeBound(syn, hi_op, high_val, &acc)) {
    const double non_null = std::clamp(1.0 - cs.null_frac, 0.0, 1.0);
    return std::clamp(non_null * CostModel::kDefaultRangeSelectivity, 0.0, 1.0);
  }
  if (acc.contradictory) {
    return 0.0;
  }
  return std::clamp(
      optimizer_detail::EstimateColumnRangeSelectivity(
          cs, col_type, acc.low_val, acc.low_inc, acc.high_val, acc.high_inc,
          rows),
      0.0, 1.0);
}

}  // namespace rocksql
