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
#include "optimizer/optimizer.hpp"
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
};

template <typename Traits>
struct ColComparisonT {
  typename Traits::Key key{};
  BinaryOp op = BinaryOp::EQ;
  Value constant;
};

template <typename Traits>
std::optional<ColComparisonT<Traits>> ExtractColConstComparisonT(
    const BoundBinaryExpr& bin) noexcept {
  if (bin.left == nullptr || bin.right == nullptr) {
    return std::nullopt;
  }

  const BoundColumnRefExpr* col_ref = nullptr;
  const BoundConstantExpr* const_expr = nullptr;
  BinaryOp op = bin.op;

  if ((col_ref = UnwrapCastColumnRef(bin.left.get())) != nullptr &&
      bin.right->kind == BoundExprKind::CONSTANT) {
    const_expr = static_cast<const BoundConstantExpr*>(bin.right.get());
  } else if (bin.left->kind == BoundExprKind::CONSTANT &&
             (col_ref = UnwrapCastColumnRef(bin.right.get())) != nullptr) {
    const_expr = static_cast<const BoundConstantExpr*>(bin.left.get());
    op = FlipCmpOp(bin.op);
  } else {
    return std::nullopt;
  }

  typename Traits::Key key{};
  if (!Traits::ExtractKey(*col_ref, &key)) {
    return std::nullopt;
  }
  return ColComparisonT<Traits>{key, op, const_expr->value};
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
    const BoundBinaryExpr& bin, const typename Traits::Map& col_sources) {
  if (bin.op == BinaryOp::IS_DISTINCT_FROM ||
      bin.op == BinaryOp::IS_NOT_DISTINCT_FROM) {
    return (bin.op == BinaryOp::IS_NOT_DISTINCT_FROM)
               ? CostModel::kDefaultEqSelectivity
               : (1.0 - CostModel::kDefaultEqSelectivity);
  }

  auto cmp_opt = ExtractColConstComparisonT<Traits>(bin);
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

template <typename Traits>
double EstimateAndConjunctsSelectivityT(
    const std::vector<const BoundExpr*>& conjuncts,
    const typename Traits::Map& col_sources);

template <typename Traits>
double EstimateSelectivityT(const BoundExpr* predicate,
                            const typename Traits::Map& col_sources) {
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
            1.0 - EstimateSelectivityT<Traits>(b.args[0].get(), col_sources),
            0.0, 1.0);
      }
      if (b.op == BoolOp::AND) {
        std::vector<const BoundExpr*> conjuncts;
        CollectAndConjunctViews(predicate, &conjuncts);
        return EstimateAndConjunctsSelectivityT<Traits>(conjuncts, col_sources);
      }
      double fail_prob = 1.0;
      for (const auto& arg : b.args) {
        fail_prob *=
            (1.0 - EstimateSelectivityT<Traits>(arg.get(), col_sources));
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
          static_cast<const BoundBinaryExpr&>(*predicate), col_sources);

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
    const typename Traits::Map& col_sources) {
  if (conjuncts.empty()) {
    return 1.0;
  }

  std::unordered_map<typename Traits::Key, ColumnIntervalAccum> intervals;
  double other_sel = 1.0;

  for (const BoundExpr* c : conjuncts) {
    if (c == nullptr) {
      continue;
    }

    if (c->kind == BoundExprKind::BINARY) {
      const auto& bin = static_cast<const BoundBinaryExpr&>(*c);
      auto cmp_opt = ExtractColConstComparisonT<Traits>(bin);
      if (cmp_opt.has_value() && !cmp_opt->constant.IsNull() &&
          (cmp_opt->op == BinaryOp::LT || cmp_opt->op == BinaryOp::LTE ||
           cmp_opt->op == BinaryOp::GT || cmp_opt->op == BinaryOp::GTE)) {
        const ColumnStatSource* src = Traits::Find(cmp_opt->key, col_sources);
        if (src != nullptr && src->col_stats.has_value()) {
          auto& acc = intervals[cmp_opt->key];
          if (AccumulateRangeBound(*src, cmp_opt->op, cmp_opt->constant,
                                   &acc)) {
            continue;
          }
        }
      }
    }

    other_sel *= EstimateSelectivityT<Traits>(c, col_sources);
  }

  double range_sel = 1.0;
  for (const auto& [key, acc] : intervals) {
    if (!acc.touched) {
      continue;
    }
    if (acc.contradictory) {
      return 0.0;
    }
    const ColumnStatSource* src = Traits::Find(key, col_sources);
    if (src == nullptr || !src->col_stats.has_value()) {
      continue;
    }
    range_sel *= EstimateColumnRangeSelectivity(
        *src->col_stats, InferStatColumnType(*src), acc.low_val, acc.low_inc,
        acc.high_val, acc.high_inc, InferTableRows(*src));
  }

  return std::clamp(other_sel * range_sel, 0.0, 1.0);
}

template <typename Traits>
CostEstimate EstimateJoinStepT(JoinType join_type, const CostEstimate& left_est,
                               const CostEstimate& right_est,
                               const BoundExpr* condition,
                               const typename Traits::Map& combined_sources,
                               bool is_hash_join,
                               const CostParameters& params) {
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
    for (const BoundExpr* c : conjuncts) {
      if (c == nullptr) {
        continue;
      }
      if (c->kind == BoundExprKind::BINARY) {
        const auto& bin = static_cast<const BoundBinaryExpr&>(*c);
        if (bin.op == BinaryOp::EQ) {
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
            total_sel *=
                EstimateEquiJoinPairSelectivity(l_src, r_src, l_rows, r_rows);
            continue;
          }
        }
      }

      total_sel *= EstimateSelectivityT<Traits>(c, combined_sources);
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

  double step_cost = 0.0;
  double startup_cost = 0.0;
  if (is_hash_join) {
    const bool is_right_pinned =
        (join_type == JoinType::SEMI || join_type == JoinType::ANTI ||
         join_type == JoinType::MARK || join_type == JoinType::SINGLE);
    const bool left_is_build = !is_right_pinned && (l_rows <= r_rows);
    const CostEstimate& build_est = left_is_build ? left_est : right_est;
    const CostEstimate& probe_est = left_is_build ? right_est : left_est;
    const double build_rows =
        is_right_pinned ? r_rows : std::min(l_rows, r_rows);
    const double probe_rows =
        is_right_pinned ? l_rows : std::max(l_rows, r_rows);
    step_cost = left_est.cost + right_est.cost +
                build_rows * params.hash_build_row_cost +
                probe_rows * params.hash_probe_row_cost +
                out_rows * params.join_output_row_cost;
    const bool build_outer =
        (join_type == JoinType::FULL) ||
        (join_type == JoinType::LEFT && left_is_build) ||
        (join_type == JoinType::RIGHT && !left_is_build);
    startup_cost =
        build_outer ? step_cost
                    : (build_est.cost +
                       build_rows * params.hash_build_row_cost +
                       probe_est.startup_cost);
  } else {
    step_cost = left_est.cost + right_est.cost +
                l_rows * r_rows * params.nlj_pair_cost;
    const bool right_outer =
        (join_type == JoinType::RIGHT || join_type == JoinType::FULL);
    startup_cost =
        right_outer ? step_cost : (right_est.cost + left_est.startup_cost);
  }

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
    double base_rows) {
  // Unbounded full-index scan (`ORDER BY` / `MergeJoin` index scan) always
  // covers 100% of the index regardless of whether table stats exist yet.
  if (!rng.is_point_lookup && rng.eq_prefix_exprs.empty() &&
      !rng.range_low.has_value() && !rng.range_high.has_value()) {
    return 1.0;
  }

  // Any SQL NULL constant in an equality prefix or range bound can never match
  // a B-tree key under SQL 3VL comparisons, yielding 0.0 selectivity even when
  // table statistics are absent.
  auto is_null_const = [](const BoundExpr* e) noexcept {
    return e != nullptr && e->kind == BoundExprKind::CONSTANT &&
           static_cast<const BoundConstantExpr&>(*e).value.IsNull();
  };
  for (const auto& eq_expr : rng.eq_prefix_exprs) {
    if (is_null_const(eq_expr.get())) {
      return 0.0;
    }
  }
  if ((rng.range_low.has_value() && is_null_const(rng.range_low->expr.get())) ||
      (rng.range_high.has_value() &&
       is_null_const(rng.range_high->expr.get()))) {
    return 0.0;
  }

  if (!tbl_stats.has_value() || tbl_stats->row_count == 0) {
    if (rng.is_point_lookup) {
      return 0.01;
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

  double sel = 1.0;
  for (size_t i = 0; i < rng.eq_prefix_exprs.size() && i < key_cols.size();
       ++i) {
    const uint32_t col_idx = key_cols[i];
    const ColumnStats* cs =
        (col_idx < table.columns.size())
            ? FindColumnStats(*tbl_stats, table.columns[col_idx].col_id)
            : nullptr;
    if (cs != nullptr) {
      const BoundExpr* eq_expr = rng.eq_prefix_exprs[i].get();
      if (eq_expr != nullptr && eq_expr->kind == BoundExprKind::CONSTANT) {
        const Value& eq_val = static_cast<const BoundConstantExpr&>(*eq_expr).value;
        sel *= EstimateColumnEqualitySelectivity(
            *cs, table.columns[col_idx].type, eq_val, base_rows);
      } else {
        const double non_null = std::clamp(1.0 - cs->null_frac, 0.0, 1.0);
        const double ndv = static_cast<double>(std::max<uint64_t>(1, cs->ndv));
        sel *= std::clamp(non_null / ndv, 0.0, 1.0);
      }
    } else {
      sel *= CostModel::kDefaultEqSelectivity;
    }
  }

  const size_t range_pos = rng.eq_prefix_exprs.size();
  if ((rng.range_low.has_value() || rng.range_high.has_value()) &&
      range_pos < key_cols.size()) {
    const uint32_t col_idx = key_cols[range_pos];
    const ColumnStats* cs =
        (col_idx < table.columns.size())
            ? FindColumnStats(*tbl_stats, table.columns[col_idx].col_id)
            : nullptr;
    const bool has_hist_or_mcv =
        (cs != nullptr && (!cs->histogram_bounds.empty() || !cs->mcv.empty()));
    if (!has_hist_or_mcv) {
      if (auto text_sel = TryEstimateTextPrefixRangeSelectivity(
              rng.range_low, rng.range_high, cs);
          text_sel.has_value()) {
        sel *= *text_sel;
        if (rng.is_point_lookup && base_rows > 0.0) {
          sel = std::min(sel, 1.0 / base_rows);
        }
        return std::clamp(sel, 0.0, 1.0);
      }
    }

    if (cs != nullptr) {
      const LogicalType col_type = table.columns[col_idx].type;
      ColumnStatSource synthetic_src;
      synthetic_src.col_type = col_type;
      synthetic_src.table_stats = tbl_stats;
      synthetic_src.col_stats = *cs;

      ColumnIntervalAccum acc;
      bool dynamic_or_uncoercible = false;

      if (rng.range_low.has_value()) {
        if (rng.range_low->expr != nullptr &&
            rng.range_low->expr->kind == BoundExprKind::CONSTANT) {
          const Value& v =
              static_cast<const BoundConstantExpr&>(*rng.range_low->expr).value;
          const BinaryOp op =
              rng.range_low->inclusive ? BinaryOp::GTE : BinaryOp::GT;
          if (v.IsNull()) {
            return 0.0;
          }
          if (!AccumulateRangeBound(synthetic_src, op, v, &acc)) {
            dynamic_or_uncoercible = true;
          }
        } else {
          dynamic_or_uncoercible = true;
        }
      }

      if (rng.range_high.has_value()) {
        if (rng.range_high->expr != nullptr &&
            rng.range_high->expr->kind == BoundExprKind::CONSTANT) {
          const Value& v =
              static_cast<const BoundConstantExpr&>(*rng.range_high->expr)
                  .value;
          const BinaryOp op =
              rng.range_high->inclusive ? BinaryOp::LTE : BinaryOp::LT;
          if (v.IsNull()) {
            return 0.0;
          }
          if (!AccumulateRangeBound(synthetic_src, op, v, &acc)) {
            dynamic_or_uncoercible = true;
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
        sel *= std::clamp(non_null * CostModel::kDefaultRangeSelectivity, 0.0,
                          1.0);
      } else {
        sel *= EstimateColumnRangeSelectivity(*cs, col_type, acc.low_val,
                                              acc.low_inc, acc.high_val,
                                              acc.high_inc, base_rows);
      }
    } else {
      sel *= CostModel::kDefaultRangeSelectivity;
    }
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
  }

  std::vector<ColumnStatSource> sources;
  sources.reserve(projected_col_indices.size());
  for (uint32_t col_idx : projected_col_indices) {
    ColumnStatSource src;
    if (col_idx < table.columns.size()) {
      src.col_type = table.columns[col_idx].type;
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
      out.col_type = target;
    }
  }
  return out;
}



double EstimateSelectivityPhysical(
    const BoundExpr* predicate,
    const std::vector<ColumnStatSource>& col_sources) {
  return EstimateSelectivityT<PhysicalColLookup>(predicate, col_sources);
}

double EstimateAndConjunctsSelectivityPhysical(
    const std::vector<const BoundExpr*>& conjuncts,
    const std::vector<ColumnStatSource>& col_sources) {
  return EstimateAndConjunctsSelectivityT<PhysicalColLookup>(conjuncts,
                                                             col_sources);
}

double EstimateSelectivityLogical(const BoundExpr* predicate,
                                  const LogicalColumnStatMap& col_sources) {
  return EstimateSelectivityT<LogicalColLookup>(predicate, col_sources);
}

double EstimateAndConjunctsSelectivityLogical(
    const std::vector<const BoundExpr*>& conjuncts,
    const LogicalColumnStatMap& col_sources) {
  return EstimateAndConjunctsSelectivityT<LogicalColLookup>(conjuncts,
                                                            col_sources);
}

CostEstimate EstimateJoinStepPhysical(
    JoinType join_type, const CostEstimate& left_est,
    const CostEstimate& right_est, const BoundExpr* condition,
    const std::vector<ColumnStatSource>& combined_sources, bool is_hash_join,
    const CostParameters& params) {
  return EstimateJoinStepT<PhysicalColLookup>(
      join_type, left_est, right_est, condition, combined_sources, is_hash_join,
      params);
}

CostEstimate EstimateJoinStepLogical(
    JoinType join_type, const CostEstimate& left_est,
    const CostEstimate& right_est, const BoundExpr* condition,
    const LogicalColumnStatMap& combined_sources, bool is_hash_join,
    const CostParameters& params) {
  return EstimateJoinStepT<LogicalColLookup>(
      join_type, left_est, right_est, condition, combined_sources, is_hash_join,
      params);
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
  }
}

}  // namespace rocksql::optimizer_detail
