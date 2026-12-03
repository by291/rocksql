// =============================================================================
// optimizer/cost_model.cpp — Selectivity, Cardinality & Operator Cost Model
// =============================================================================
//
// Implements RockSQL's statistics-backed selectivity, cardinality, and
// startup/total cost model shared uniformly across logical optimization
// (`ColumnBinding`-keyed), physical costing (slot-indexed), and index range
// selection (`EstimateSingleRangeSelectivity`):
//   - MCV (Most Common Values) exact equality & join overlap (`eqjoinsel`)
//   - Strictly monotonic Equi-Depth Histogram CDF (`HistCdf`) across all 13
//     ordered SQL types (numeric linear interpolation + byte-prefix interpolation
//     for `TEXT`/`BYTEA`/`UUID`), falling back seamlessly to legacy `[min, max]`
//     linear interpolation when histograms are absent
//   - Cross-type safe constant coercion (`CoerceConstantToColumnTypeForStats`)
//   - Constant-pinned column tracking (`pinned_constant`) preventing double-
//     counted equi-join selectivity after Equivalence Class propagation
//   - Startup vs total cost modeling with `LIMIT` early-stop cost discounting
// =============================================================================

#include "optimizer/cost_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "common/text_utils.hpp"
#include "optimizer/optimizer.hpp"
#include "storage/key_codec.hpp"

namespace rocksql {
namespace {

const ColumnStats* FindColumnStats(const TableStats& tbl_stats,
                                   uint32_t col_id) noexcept {
  for (const ColumnStats& cs : tbl_stats.column_stats) {
    if (cs.col_id == col_id) {
      return &cs;
    }
  }
  return nullptr;
}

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
    if (lc.Type().id == rc.Type().id &&
        (lc.Type().id != TypeId::NUMERIC ||
         lc.Type().scale == rc.Type().scale)) {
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
    const bool same_enc =
        (l_type.id != TypeId::INVALID && l_type.id == r_type.id &&
         (l_type.id != TypeId::NUMERIC || l_type.scale == r_type.scale));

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

struct ColComparison {
  uint32_t col_idx = 0;
  BinaryOp op = BinaryOp::EQ;
  Value constant;
};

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

std::optional<ColComparison> ExtractColConstComparison(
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

  return ColComparison{col_ref->col_idx, op, const_expr->value};
}

// Per-column merged range accumulator holding canonical coerced `Value` bounds
// across ALL 13 SQL types (replacing the earlier numeric-only `double` bounds).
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

double EstimateEqualitySelectivity(
    uint32_t col_idx, const Value& constant,
    const std::vector<ColumnStatSource>& col_sources) {
  if (constant.IsNull()) {
    return 0.0;
  }
  if (col_idx < col_sources.size() && col_sources[col_idx].col_stats.has_value()) {
    const ColumnStatSource& src = col_sources[col_idx];
    return EstimateColumnEqualitySelectivity(*src.col_stats,
                                             InferStatColumnType(src), constant,
                                             InferTableRows(src));
  }
  return CostModel::kDefaultEqSelectivity;
}

// Returns true when `expr` references any local `BoundColumnRefExpr` in the
// current query scope (distinguishing `col = col2` join/column comparisons from
// `col = $1` / `col = outer#x` / `col = $1 + 1` dynamic scalar bounds).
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

double EstimateSingleComparisonSelectivity(
    const BoundBinaryExpr& bin,
    const std::vector<ColumnStatSource>& col_sources) {
  if (bin.op == BinaryOp::IS_DISTINCT_FROM ||
      bin.op == BinaryOp::IS_NOT_DISTINCT_FROM) {
    return (bin.op == BinaryOp::IS_NOT_DISTINCT_FROM)
               ? CostModel::kDefaultEqSelectivity
               : (1.0 - CostModel::kDefaultEqSelectivity);
  }

  auto cmp_opt = ExtractColConstComparison(bin);
  if (!cmp_opt.has_value()) {
    // Dynamic scalar bound (`col <op> $1`, `col <op> outer#x`, etc.) uses the
    // column's NDV / `null_frac` rather than falling back to blind defaults.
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

    const ColumnStats* dyn_cs =
        (dyn_col != nullptr && dyn_col->col_idx < col_sources.size() &&
         col_sources[dyn_col->col_idx].col_stats.has_value())
            ? &(*col_sources[dyn_col->col_idx].col_stats)
            : nullptr;
    return EstimateDynamicComparisonSelectivity(dyn_op, dyn_cs);
  }

  const ColComparison& cmp = *cmp_opt;
  if (cmp.constant.IsNull()) {
    return 0.0;
  }

  const ColumnStatSource* src =
      (cmp.col_idx < col_sources.size()) ? &col_sources[cmp.col_idx] : nullptr;
  const ColumnStats* cs =
      (src != nullptr && src->col_stats.has_value()) ? &(*src->col_stats)
                                                     : nullptr;

  switch (cmp.op) {
    case BinaryOp::EQ:
      return EstimateEqualitySelectivity(cmp.col_idx, cmp.constant, col_sources);

    case BinaryOp::NEQ: {
      const double non_null =
          (cs != nullptr) ? std::clamp(1.0 - cs->null_frac, 0.0, 1.0) : 1.0;
      return std::clamp(
          non_null -
              EstimateEqualitySelectivity(cmp.col_idx, cmp.constant, col_sources),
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

// Estimates selectivity for a TEXT `[low_prefix, upper)` prefix range bound
// (`col >= P AND col < PrefixUpperBound(P)`) inside `IndexScanRange`.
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
void ApplyFilterPinnedConstantsPhysical(
    const BoundExpr* predicate, std::vector<ColumnStatSource>* sources) {
  if (predicate == nullptr || sources == nullptr) {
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
        !const_expr->value.IsNull() && col_ref->col_idx < sources->size()) {
      (*sources)[col_ref->col_idx].pinned_constant = const_expr->value;
    }
  }
}

void ClearPinnedConstants(std::vector<ColumnStatSource>* sources) noexcept {
  if (sources == nullptr) {
    return;
  }
  for (ColumnStatSource& src : *sources) {
    src.pinned_constant.reset();
  }
}

// Propagates a `ColumnStatSource` through a `Projection` / `GROUP BY` output
// expression. When `expr` is wrapped in `BoundCastExpr`, casts any
// `pinned_constant` through the exact chain of casts so narrowing/rounding
// casts (e.g. `CAST(1.6 AS INT4)`) yield `2` rather than stale `1.6`, and
// updates `col_type` / clears incompatible raw `col_stats` on lossy casts.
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

std::vector<ColumnStatSource> ResolvePhysicalColumnSources(
    const PhysicalPlanNode& node, const Catalog* catalog) {
  switch (node.kind) {
    case PhysicalPlanKind::SEQ_SCAN: {
      const auto& scan = static_cast<const PhysicalSeqScanNode&>(node);
      if (scan.table == nullptr) {
        return {};
      }
      return BuildScanColumnSources(*scan.table, scan.projected_col_indices,
                                    catalog);
    }

    case PhysicalPlanKind::INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalIndexScanNode&>(node);
      if (scan.table == nullptr) {
        return {};
      }
      auto srcs =
          BuildScanColumnSources(*scan.table, scan.projected_col_indices,
                                 catalog);
      ApplyIndexSpecPinnedConstants(*scan.table, scan.spec,
                                    scan.projected_col_indices, &srcs);
      return srcs;
    }

    case PhysicalPlanKind::VALUES:
    case PhysicalPlanKind::VIRTUAL_SCAN:
    case PhysicalPlanKind::TABLE_FUNC:
    case PhysicalPlanKind::UNION:
    case PhysicalPlanKind::SET_OP:
    case PhysicalPlanKind::CTE_SCAN:
    case PhysicalPlanKind::RECURSIVE_UNION:
    case PhysicalPlanKind::WORK_TABLE_SCAN:
      return std::vector<ColumnStatSource>(node.schema.size());

    case PhysicalPlanKind::CTE_ANCHOR:
      if (node.children.size() >= 2 && node.children[1] != nullptr) {
        return ResolvePhysicalColumnSources(*node.children[1], catalog);
      }
      return std::vector<ColumnStatSource>(node.schema.size());

    case PhysicalPlanKind::FILTER: {
      const auto& filter = static_cast<const PhysicalFilterNode&>(node);
      if (!filter.children.empty() && filter.children[0] != nullptr) {
        auto srcs = ResolvePhysicalColumnSources(*filter.children[0], catalog);
        ApplyFilterPinnedConstantsPhysical(filter.predicate.get(), &srcs);
        return srcs;
      }
      return std::vector<ColumnStatSource>(node.schema.size());
    }

    case PhysicalPlanKind::SORT:
    case PhysicalPlanKind::TOP_N:
    case PhysicalPlanKind::LIMIT:
    case PhysicalPlanKind::DISTINCT:
    case PhysicalPlanKind::LOCK_ROWS:
      if (!node.children.empty() && node.children[0] != nullptr) {
        return ResolvePhysicalColumnSources(*node.children[0], catalog);
      }
      return std::vector<ColumnStatSource>(node.schema.size());

    case PhysicalPlanKind::WINDOW: {
      std::vector<ColumnStatSource> srcs;
      if (!node.children.empty() && node.children[0] != nullptr) {
        srcs = ResolvePhysicalColumnSources(*node.children[0], catalog);
      }
      srcs.resize(node.schema.size());
      return srcs;
    }

    case PhysicalPlanKind::PROJECTION: {
      const auto& proj = static_cast<const PhysicalProjectionNode&>(node);
      std::vector<ColumnStatSource> child_srcs;
      if (!proj.children.empty() && proj.children[0] != nullptr) {
        child_srcs = ResolvePhysicalColumnSources(*proj.children[0], catalog);
      }
      std::vector<ColumnStatSource> out(proj.expressions.size());
      for (size_t i = 0; i < proj.expressions.size(); ++i) {
        if (const auto* ref = UnwrapCastColumnRef(proj.expressions[i].get())) {
          if (ref->col_idx < child_srcs.size()) {
            out[i] = ProjectColumnStatSource(proj.expressions[i].get(),
                                             child_srcs[ref->col_idx]);
          }
        }
      }
      return out;
    }

    case PhysicalPlanKind::HASH_AGG: {
      const auto& agg = static_cast<const PhysicalHashAggNode&>(node);
      std::vector<ColumnStatSource> child_srcs;
      if (!agg.children.empty() && agg.children[0] != nullptr) {
        child_srcs = ResolvePhysicalColumnSources(*agg.children[0], catalog);
      }
      std::vector<ColumnStatSource> out(agg.schema.size());
      for (size_t i = 0; i < agg.group_by.size() && i < out.size(); ++i) {
        if (const auto* ref = UnwrapCastColumnRef(agg.group_by[i].get())) {
          if (ref->col_idx < child_srcs.size()) {
            out[i] = ProjectColumnStatSource(agg.group_by[i].get(),
                                             child_srcs[ref->col_idx]);
          }
        }
      }
      return out;
    }

    case PhysicalPlanKind::HASH_JOIN: {
      const auto& hj = static_cast<const PhysicalHashJoinNode&>(node);
      if (hj.children.size() < 2 || hj.children[0] == nullptr ||
          hj.children[1] == nullptr) {
        return std::vector<ColumnStatSource>(hj.schema.size());
      }
      auto build_srcs = ResolvePhysicalColumnSources(*hj.children[0], catalog);
      auto probe_srcs = ResolvePhysicalColumnSources(*hj.children[1], catalog);
      if (hj.join_type == JoinType::SEMI || hj.join_type == JoinType::ANTI) {
        return probe_srcs;
      }
      if (hj.join_type == JoinType::MARK) {
        probe_srcs.emplace_back();
        return probe_srcs;
      }
      if (hj.join_type == JoinType::LEFT || hj.join_type == JoinType::FULL) {
        ClearPinnedConstants(&probe_srcs);
      }
      if (hj.join_type == JoinType::RIGHT || hj.join_type == JoinType::FULL ||
          hj.join_type == JoinType::SINGLE) {
        ClearPinnedConstants(&build_srcs);
      }
      std::vector<ColumnStatSource> out;
      out.reserve(build_srcs.size() + probe_srcs.size());
      if (hj.output_build_first) {
        out.insert(out.end(), build_srcs.begin(), build_srcs.end());
        out.insert(out.end(), probe_srcs.begin(), probe_srcs.end());
      } else {
        out.insert(out.end(), probe_srcs.begin(), probe_srcs.end());
        out.insert(out.end(), build_srcs.begin(), build_srcs.end());
      }
      return out;
    }

    case PhysicalPlanKind::MERGE_JOIN: {
      const auto& mj = static_cast<const PhysicalMergeJoinNode&>(node);
      if (mj.children.size() < 2 || mj.children[0] == nullptr ||
          mj.children[1] == nullptr) {
        return std::vector<ColumnStatSource>(mj.schema.size());
      }
      auto l_srcs = ResolvePhysicalColumnSources(*mj.children[0], catalog);
      if (mj.join_type == JoinType::SEMI || mj.join_type == JoinType::ANTI) {
        return l_srcs;
      }
      auto r_srcs = ResolvePhysicalColumnSources(*mj.children[1], catalog);
      if (mj.join_type == JoinType::LEFT || mj.join_type == JoinType::FULL) {
        ClearPinnedConstants(&r_srcs);
      }
      if (mj.join_type == JoinType::RIGHT || mj.join_type == JoinType::FULL) {
        ClearPinnedConstants(&l_srcs);
      }
      l_srcs.insert(l_srcs.end(), r_srcs.begin(), r_srcs.end());
      return l_srcs;
    }

    case PhysicalPlanKind::NESTED_LOOP_JOIN: {
      const auto& nlj = static_cast<const PhysicalNestedLoopJoinNode&>(node);
      if (nlj.children.size() < 2 || nlj.children[0] == nullptr ||
          nlj.children[1] == nullptr) {
        return std::vector<ColumnStatSource>(nlj.schema.size());
      }
      auto l_srcs = ResolvePhysicalColumnSources(*nlj.children[0], catalog);
      if (nlj.join_type == JoinType::SEMI || nlj.join_type == JoinType::ANTI) {
        return l_srcs;
      }
      if (nlj.join_type == JoinType::MARK) {
        l_srcs.emplace_back();
        return l_srcs;
      }
      auto r_srcs = ResolvePhysicalColumnSources(*nlj.children[1], catalog);
      if (nlj.join_type == JoinType::LEFT || nlj.join_type == JoinType::FULL ||
          nlj.join_type == JoinType::SINGLE) {
        ClearPinnedConstants(&r_srcs);
      }
      if (nlj.join_type == JoinType::RIGHT || nlj.join_type == JoinType::FULL) {
        ClearPinnedConstants(&l_srcs);
      }
      l_srcs.insert(l_srcs.end(), r_srcs.begin(), r_srcs.end());
      return l_srcs;
    }

    case PhysicalPlanKind::DEPENDENT_JOIN: {
      const auto& dj = static_cast<const PhysicalDependentJoinNode&>(node);
      if (dj.children.size() < 2 || dj.children[0] == nullptr ||
          dj.children[1] == nullptr) {
        return std::vector<ColumnStatSource>(dj.schema.size());
      }
      auto l_srcs = ResolvePhysicalColumnSources(*dj.children[0], catalog);
      if (dj.join_type == JoinType::SEMI || dj.join_type == JoinType::ANTI) {
        return l_srcs;
      }
      if (dj.join_type == JoinType::MARK) {
        l_srcs.emplace_back();
        return l_srcs;
      }
      auto r_srcs = ResolvePhysicalColumnSources(*dj.children[1], catalog);
      if (dj.join_type == JoinType::LEFT || dj.join_type == JoinType::SINGLE) {
        ClearPinnedConstants(&r_srcs);
      }
      l_srcs.insert(l_srcs.end(), r_srcs.begin(), r_srcs.end());
      return l_srcs;
    }

    case PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
      const auto& inlj =
          static_cast<const PhysicalIndexNestedLoopJoinNode&>(node);
      if (inlj.children.size() < 2 || inlj.children[0] == nullptr ||
          inlj.children[1] == nullptr) {
        return std::vector<ColumnStatSource>(inlj.schema.size());
      }
      auto outer_srcs =
          ResolvePhysicalColumnSources(*inlj.children[0], catalog);
      if (inlj.join_type == JoinType::SEMI ||
          inlj.join_type == JoinType::ANTI) {
        return outer_srcs;
      }
      auto inner_srcs =
          ResolvePhysicalColumnSources(*inlj.children[1], catalog);
      if (inlj.join_type == JoinType::LEFT || inlj.join_type == JoinType::FULL) {
        ClearPinnedConstants(&inner_srcs);
      }
      std::vector<ColumnStatSource> out;
      out.reserve(outer_srcs.size() + inner_srcs.size());
      if (inlj.output_outer_first) {
        out.insert(out.end(), outer_srcs.begin(), outer_srcs.end());
        out.insert(out.end(), inner_srcs.begin(), inner_srcs.end());
      } else {
        out.insert(out.end(), inner_srcs.begin(), inner_srcs.end());
        out.insert(out.end(), outer_srcs.begin(), outer_srcs.end());
      }
      return out;
    }

    case PhysicalPlanKind::INSERT:
    case PhysicalPlanKind::UPDATE:
    case PhysicalPlanKind::DELETE:
      return std::vector<ColumnStatSource>(node.schema.size());
  }

  return {};
}

// Extracts a non-negative compile-time constant integer from a `LIMIT` or
// `OFFSET` `BoundExpr`, returning `std::nullopt` for dynamic expressions
// (parameters, scalar functions, or subqueries) or `NULL`.
std::optional<int64_t> ExtractConstLimitValue(const BoundExpr* expr) noexcept {
  return CostModel::ExtractConstLimitValue(expr);
}

// Estimates post-LIMIT/OFFSET row cardinality. Constant expressions use exact
// arithmetic; non-constant dynamic `LIMIT` expressions fall back to a
// conservative cap so upstream operators remain reasonably priced.
double EstimateLimitRows(double child_rows, const BoundExpr* limit_expr,
                         const BoundExpr* offset_expr) noexcept {
  const double offset_rows =
      static_cast<double>(ExtractConstLimitValue(offset_expr).value_or(0));
  double rem = std::max(0.0, child_rows - offset_rows);

  if (limit_expr != nullptr) {
    if (const auto const_limit = ExtractConstLimitValue(limit_expr);
        const_limit.has_value()) {
      rem = std::min(rem, static_cast<double>(*const_limit));
    } else {
      constexpr double kDefaultDynamicLimitRows = 10.0;
      rem = std::min(rem, kDefaultDynamicLimitRows);
    }
  }

  return rem;
}

// Estimates post-LIMIT/OFFSET `(rows, total_cost, startup_cost)` using the
// child's `startup_cost` vs streaming run cost (`child.cost - child.startup_cost`).
// When a static constant `LIMIT` stops a streaming subtree early (e.g.
// `Limit(IndexScan)`), only the fetched fraction of streaming cost is charged,
// whereas full pipeline blockers (`Sort`, `HashAgg`, `Distinct`) still pay
// their full `startup_cost`.
CostEstimate EstimateLimitCost(const CostEstimate& child_est,
                               const BoundExpr* limit_expr,
                               const BoundExpr* offset_expr) noexcept {
  const double rem = EstimateLimitRows(child_est.rows, limit_expr, offset_expr);
  const double child_startup = std::clamp(child_est.startup_cost, 0.0,
                                          std::max(0.0, child_est.cost));
  const double run_cost = std::max(0.0, child_est.cost - child_startup);

  const std::optional<int64_t> const_limit = ExtractConstLimitValue(limit_expr);
  const std::optional<int64_t> const_offset =
      (offset_expr == nullptr) ? std::optional<int64_t>{0}
                               : ExtractConstLimitValue(offset_expr);

  if (!const_limit.has_value() || !const_offset.has_value()) {
    return CostEstimate{rem, child_est.cost, child_startup};
  }

  const double offset_d = static_cast<double>(*const_offset);
  const double fetch_d =
      std::min(std::max(0.0, child_est.rows),
               offset_d + static_cast<double>(*const_limit));
  const double fetch_frac =
      (child_est.rows > 0.0) ? std::clamp(fetch_d / child_est.rows, 0.0, 1.0)
                             : 0.0;
  const double offset_frac =
      (child_est.rows > 0.0) ? std::clamp(offset_d / child_est.rows, 0.0, 1.0)
                             : 0.0;

  return CostEstimate{rem, child_startup + run_cost * fetch_frac,
                      child_startup + run_cost * offset_frac};
}

}  // namespace

double CostModel::EstimateSelectivity(
    const BoundExpr* predicate,
    const std::vector<ColumnStatSource>& col_sources) {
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
      if (ref.col_idx < col_sources.size() &&
          col_sources[ref.col_idx].col_stats.has_value()) {
        const double non_null =
            std::clamp(1.0 - col_sources[ref.col_idx].col_stats->null_frac,
                       0.0, 1.0);
        return non_null * 0.5;
      }
      return kDefaultOtherSelectivity;
    }

    case BoundExprKind::BOOL: {
      const auto& b = static_cast<const BoundBoolExpr&>(*predicate);
      if (b.op == BoolOp::NOT) {
        if (b.args.empty()) {
          return kDefaultOtherSelectivity;
        }
        return std::clamp(1.0 - EstimateSelectivity(b.args[0].get(), col_sources),
                          0.0, 1.0);
      }
      if (b.op == BoolOp::AND) {
        std::vector<const BoundExpr*> conjuncts;
        CollectAndConjunctViews(predicate, &conjuncts);
        return EstimateAndConjunctsSelectivity(conjuncts, col_sources);
      }
      // BoolOp::OR: inclusion-exclusion independence assumption.
      double fail_prob = 1.0;
      for (const auto& arg : b.args) {
        fail_prob *= (1.0 - EstimateSelectivity(arg.get(), col_sources));
      }
      return std::clamp(1.0 - fail_prob, 0.0, 1.0);
    }

    case BoundExprKind::NULL_TEST: {
      const auto& nt = static_cast<const BoundNullTestExpr&>(*predicate);
      if (const auto* ref = UnwrapCastColumnRef(nt.arg.get())) {
        if (ref->col_idx < col_sources.size() &&
            col_sources[ref->col_idx].col_stats.has_value()) {
          const double nf =
              std::clamp(col_sources[ref->col_idx].col_stats->null_frac,
                         0.0, 1.0);
          return (nt.op == NullTestOp::IS_NULL) ? nf : (1.0 - nf);
        }
      }
      return (nt.op == NullTestOp::IS_NULL)
                 ? kDefaultNullTestSelectivity
                 : (1.0 - kDefaultNullTestSelectivity);
    }

    case BoundExprKind::BINARY:
      return EstimateSingleComparisonSelectivity(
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
      return kDefaultOtherSelectivity;
  }

  return kDefaultOtherSelectivity;
}

double CostModel::EstimateAndConjunctsSelectivity(
    const std::vector<const BoundExpr*>& conjuncts,
    const std::vector<ColumnStatSource>& col_sources) {
  if (conjuncts.empty()) {
    return 1.0;
  }

  std::unordered_map<uint32_t, ColumnIntervalAccum> intervals;
  double other_sel = 1.0;

  for (const BoundExpr* c : conjuncts) {
    if (c == nullptr) {
      continue;
    }

    if (c->kind == BoundExprKind::BINARY) {
      const auto& bin = static_cast<const BoundBinaryExpr&>(*c);
      auto cmp_opt = ExtractColConstComparison(bin);
      if (cmp_opt.has_value() && !cmp_opt->constant.IsNull() &&
          (cmp_opt->op == BinaryOp::LT || cmp_opt->op == BinaryOp::LTE ||
           cmp_opt->op == BinaryOp::GT || cmp_opt->op == BinaryOp::GTE) &&
          cmp_opt->col_idx < col_sources.size() &&
          col_sources[cmp_opt->col_idx].col_stats.has_value()) {
        auto& acc = intervals[cmp_opt->col_idx];
        if (AccumulateRangeBound(col_sources[cmp_opt->col_idx], cmp_opt->op,
                                 cmp_opt->constant, &acc)) {
          continue;
        }
      }
    }

    other_sel *= EstimateSelectivity(c, col_sources);
  }

  double range_sel = 1.0;
  for (const auto& [col_idx, acc] : intervals) {
    if (!acc.touched) {
      continue;
    }
    if (acc.contradictory) {
      return 0.0;
    }
    const ColumnStatSource& src = col_sources[col_idx];
    const ColumnStats& cs = *src.col_stats;
    range_sel *= EstimateColumnRangeSelectivity(
        cs, InferStatColumnType(src), acc.low_val, acc.low_inc, acc.high_val,
        acc.high_inc, InferTableRows(src));
  }

  return std::clamp(other_sel * range_sel, 0.0, 1.0);
}

double CostModel::EstimateSeqScanRows(const TableCatalogEntry& table,
                                      const Catalog* catalog) {
  if (catalog != nullptr) {
    if (auto stats = catalog->GetTableStats(table.table_id); stats.has_value()) {
      return static_cast<double>(stats->row_count);
    }
  }
  return kDefaultTableRows;
}

double CostModel::EstimateSeqScanCost(double table_rows) noexcept {
  return std::max(0.0, table_rows) * 1.0;
}

double CostModel::EstimateIndexScanCost(double est_rows, bool no_extra_lookup,
                                        size_t range_count) noexcept {
  const double clamped = std::max(0.0, est_rows);
  const double seeks = static_cast<double>(std::max<size_t>(1, range_count));
  return clamped * (no_extra_lookup ? 1.2 : 4.0) + 2.0 * seeks;
}

double CostModel::EstimateIndexSpecSelectivity(const TableCatalogEntry& table,
                                               const IndexScanSpec& spec,
                                               const Catalog* catalog) {
  if (spec.ranges.empty()) {
    return 0.0;
  }

  std::optional<TableStats> tbl_stats;
  if (catalog != nullptr) {
    tbl_stats = catalog->GetTableStats(table.table_id);
  }
  const double base_rows =
      (tbl_stats.has_value() && tbl_stats->row_count > 0)
          ? static_cast<double>(tbl_stats->row_count)
          : kDefaultTableRows;

  std::vector<uint32_t> key_cols;
  if (spec.index.has_value()) {
    key_cols.reserve(spec.index->key_columns.size());
    for (const IndexColumnDef& kc : spec.index->key_columns) {
      key_cols.push_back(kc.col_idx);
    }
  } else {
    key_cols = table.pk_col_indices;
  }

  // Combine per-range selectivities using inclusion-exclusion independence so
  // overlapping multi-range OR/IN scans remain bounded cleanly in `[0, 1]`.
  double fail_prob = 1.0;
  for (const IndexScanRange& rng : spec.ranges) {
    const double rng_sel = EstimateSingleRangeSelectivity(
        table, key_cols, rng, tbl_stats, base_rows);
    fail_prob *= (1.0 - rng_sel);
  }
  return std::clamp(1.0 - fail_prob, 0.0, 1.0);
}

double CostModel::EstimateInljPerProbeRows(const TableCatalogEntry& table,
                                           const IndexScanSpec& spec,
                                           const Catalog* catalog) {
  if (spec.ranges.empty()) {
    return 0.0;
  }

  const double base_rows = EstimateSeqScanRows(table, catalog);
  const bool has_stats =
      (catalog != nullptr && catalog->GetTableStats(table.table_id).has_value());

  double sel = 0.0;
  if (has_stats) {
    sel = EstimateIndexSpecSelectivity(table, spec, catalog);
  } else {
    // Without table statistics, apply per-prefix equality selectivity (`0.1^m`)
    // so selective FK/PK equality probes accurately beat full-table HashJoin
    // while unfiltered large outer tables still prefer HashJoin.
    double fail_prob = 1.0;
    for (const IndexScanRange& rng : spec.ranges) {
      double r_sel = 1.0;
      if (rng.is_point_lookup) {
        r_sel = 1.0 / std::max(1.0, base_rows);
      } else {
        for (size_t i = 0; i < rng.eq_prefix_exprs.size(); ++i) {
          r_sel *= kDefaultEqSelectivity;
        }
        if (rng.range_low.has_value() || rng.range_high.has_value()) {
          r_sel *= kDefaultRangeSelectivity;
        }
      }
      fail_prob *= (1.0 - std::clamp(r_sel, 0.0, 1.0));
    }
    sel = std::clamp(1.0 - fail_prob, 0.0, 1.0);
  }

  double per_probe = base_rows * sel;
  if (spec.AllPointLookups()) {
    per_probe =
        std::min(per_probe, static_cast<double>(spec.ranges.size()));
  }
  return std::max(0.0, per_probe);
}

double CostModel::EstimateInljCost(const CostEstimate& outer_est,
                                   double per_probe_inner_rows,
                                   bool inner_no_extra_lookup,
                                   size_t inner_range_count, double out_rows,
                                   bool has_residual_filter) noexcept {
  const double outer_rows = std::max(0.0, outer_est.rows);
  const double clamped_inner = std::max(0.0, per_probe_inner_rows);
  const double seeks =
      static_cast<double>(std::max<size_t>(1, inner_range_count));
  const double row_factor =
      (inner_no_extra_lookup ? 1.2 : 4.0) + (has_residual_filter ? 0.5 : 0.0);
  const double per_probe_cost =
      clamped_inner * row_factor + kInljProbeSetupCost * seeks;
  return outer_est.cost + outer_rows * per_probe_cost +
         std::max(0.0, out_rows) * 0.2;
}

CostEstimate CostModel::EstimateJoinStep(
    JoinType join_type, const CostEstimate& left_est,
    const CostEstimate& right_est, const BoundExpr* condition,
    const std::vector<ColumnStatSource>& combined_sources, bool is_hash_join) {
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
    // Split AND conjuncts into equi-join keys and residual filter predicates.
    std::vector<const BoundExpr*> conjuncts;
    CollectAndConjunctViews(condition, &conjuncts);

    // Estimate left boundary from combined_sources by locating where left ends?
    // Note: an equi-join conjunct between two distinct columns `col_a = col_b`
    // uses `max(ndv_a, ndv_b)` regardless of left/right boundary!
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
          if (l_ref != nullptr && r_ref != nullptr &&
              l_ref->col_idx != r_ref->col_idx) {
            const ColumnStatSource* l_src =
                (l_ref->col_idx < combined_sources.size())
                    ? &combined_sources[l_ref->col_idx]
                    : nullptr;
            const ColumnStatSource* r_src =
                (r_ref->col_idx < combined_sources.size())
                    ? &combined_sources[r_ref->col_idx]
                    : nullptr;
            total_sel *=
                EstimateEquiJoinPairSelectivity(l_src, r_src, l_rows, r_rows);
            continue;
          }
        }
      }

      total_sel *= EstimateSelectivity(c, combined_sources);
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
        out_rows = std::max(0.0, l_rows - std::min(l_rows, std::max(0.0, inner_rows)));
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
    step_cost = left_est.cost + right_est.cost + build_rows * 1.5 +
                probe_rows * 1.0 + out_rows * 0.2;
    // Build phase always blocks before the first probe output; build-outer
    // joins (`LEFT` when left=build, `RIGHT` when right=build, `FULL`) also
    // materialize probe outputs before emitting unmatched build rows.
    const bool build_outer =
        (join_type == JoinType::FULL) ||
        (join_type == JoinType::LEFT && left_is_build) ||
        (join_type == JoinType::RIGHT && !left_is_build);
    startup_cost = build_outer
                       ? step_cost
                       : (build_est.cost + build_rows * 1.5 +
                          probe_est.startup_cost);
  } else {
    step_cost = left_est.cost + right_est.cost + l_rows * r_rows * 0.5;
    const bool right_outer =
        (join_type == JoinType::RIGHT || join_type == JoinType::FULL);
    startup_cost =
        right_outer ? step_cost : (right_est.cost + left_est.startup_cost);
  }

  return CostEstimate{out_rows, step_cost, std::min(startup_cost, step_cost)};
}

CostEstimate CostModel::EstimateLogicalPlan(const LogicalPlanNode& node,
                                            const Catalog* catalog) {
  switch (node.kind) {
    case LogicalPlanKind::GET: {
      const auto& get = static_cast<const LogicalGet&>(node);
      const double rows =
          get.table ? EstimateSeqScanRows(*get.table, catalog) : kDefaultTableRows;
      return CostEstimate{rows, EstimateSeqScanCost(rows)};
    }

    case LogicalPlanKind::VIRTUAL_SCAN: {
      const auto& vs = static_cast<const LogicalVirtualScan&>(node);
      const double rows = EstimateVirtualTableRows(vs.virtual_table, catalog);
      return CostEstimate{rows, EstimateSeqScanCost(rows)};
    }

    case LogicalPlanKind::INDEX_SCAN: {
      const auto& scan = static_cast<const LogicalIndexScan&>(node);
      if (scan.table == nullptr) {
        return CostEstimate{1.0, 2.0};
      }
      const double base_rows = EstimateSeqScanRows(*scan.table, catalog);
      const double sel =
          EstimateIndexSpecSelectivity(*scan.table, scan.spec, catalog);
      double est_rows = base_rows * sel;
      if (scan.spec.AllPointLookups()) {
        est_rows = std::min(est_rows,
                            static_cast<double>(scan.spec.ranges.size()));
      }
      const bool no_extra =
          !scan.spec.index.has_value() || scan.spec.is_covering;
      const double total_cost =
          EstimateIndexScanCost(est_rows, no_extra, scan.spec.ranges.size());
      const double startup =
          2.0 *
          static_cast<double>(std::max<size_t>(1, scan.spec.ranges.size()));
      return CostEstimate{est_rows, total_cost, std::min(startup, total_cost)};
    }

    case LogicalPlanKind::VALUES: {
      const auto& vals = static_cast<const LogicalValues&>(node);
      const double rows = static_cast<double>(vals.rows.size());
      return CostEstimate{rows, rows * 0.5, 0.0};
    }

    case LogicalPlanKind::TABLE_FUNC:
      return CostEstimate{10.0, 5.0, 0.0};

    case LogicalPlanKind::CTE_SCAN:
    case LogicalPlanKind::WORK_TABLE_SCAN:
      return CostEstimate{100.0, 10.0, 0.0};

    case LogicalPlanKind::CTE_ANCHOR: {
      if (node.children.size() < 2 || node.children[0] == nullptr ||
          node.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const CostEstimate pe = EstimateLogicalPlan(*node.children[0], catalog);
      const CostEstimate ce = EstimateLogicalPlan(*node.children[1], catalog);
      return CostEstimate{ce.rows, pe.cost + ce.cost,
                          pe.cost + ce.startup_cost};
    }

    case LogicalPlanKind::RECURSIVE_UNION: {
      if (node.children.size() < 2 || node.children[0] == nullptr ||
          node.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const CostEstimate ae = EstimateLogicalPlan(*node.children[0], catalog);
      const CostEstimate re = EstimateLogicalPlan(*node.children[1], catalog);
      const double est_rows = std::max(1.0, ae.rows * 10.0);
      return CostEstimate{est_rows, ae.cost + re.cost * 10.0, ae.startup_cost};
    }

    case LogicalPlanKind::WINDOW: {
      const auto& win = static_cast<const LogicalWindow&>(node);
      if (win.children.empty() || win.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const CostEstimate ce = EstimateLogicalPlan(*win.children[0], catalog);
      const double win_cpu =
          ce.rows * 1.2 * static_cast<double>(std::max<size_t>(1, win.windows.size()));
      return CostEstimate{ce.rows, ce.cost + win_cpu, ce.startup_cost};
    }

    case LogicalPlanKind::SET_OP: {
      const auto& s = static_cast<const LogicalSetOp&>(node);
      if (s.children.size() < 2 || s.children[0] == nullptr ||
          s.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const CostEstimate le = EstimateLogicalPlan(*s.children[0], catalog);
      const CostEstimate re = EstimateLogicalPlan(*s.children[1], catalog);
      const bool is_intersect =
          (s.op == ast::SetOpKind::INTERSECT ||
           s.op == ast::SetOpKind::INTERSECT_ALL);
      const double est_rows = is_intersect ? std::min(le.rows, re.rows) * 0.5
                                           : le.rows * 0.5;
      const double total =
          le.cost + re.cost + (le.rows + re.rows) * 1.5;
      return CostEstimate{std::max(1.0, est_rows), total, total};
    }

    case LogicalPlanKind::UNION: {
      double total_rows = 0.0;
      double total_cost = 0.0;
      double first_startup = 0.0;
      bool saw_child = false;
      for (const auto& ch : node.children) {
        if (ch != nullptr) {
          const CostEstimate ce = EstimateLogicalPlan(*ch, catalog);
          if (!saw_child) {
            first_startup = ce.startup_cost;
            saw_child = true;
          }
          total_rows += ce.rows;
          total_cost += ce.cost;
        }
      }
      return CostEstimate{total_rows, total_cost + total_rows * 0.05,
                          first_startup};
    }

    case LogicalPlanKind::FILTER: {
      const auto& filter = static_cast<const LogicalFilter&>(node);
      if (filter.children.empty() || filter.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const CostEstimate child_est =
          EstimateLogicalPlan(*filter.children[0], catalog);
      const auto stat_map =
          ResolveLogicalColumnStatMap(*filter.children[0], catalog);
      const double sel =
          EstimateLogicalSelectivity(filter.predicate.get(), stat_map);
      return CostEstimate{child_est.rows * sel,
                          child_est.cost + child_est.rows * 0.1,
                          child_est.startup_cost};
    }

    case LogicalPlanKind::PROJECTION: {
      const auto& proj = static_cast<const LogicalProjection&>(node);
      if (proj.children.empty() || proj.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const CostEstimate child_est =
          EstimateLogicalPlan(*proj.children[0], catalog);
      return CostEstimate{child_est.rows,
                          child_est.cost + child_est.rows * 0.05,
                          child_est.startup_cost};
    }

    case LogicalPlanKind::SUBQUERY: {
      if (node.children.empty() || node.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0};
      }
      return EstimateLogicalPlan(*node.children[0], catalog);
    }

    case LogicalPlanKind::JOIN: {
      const auto& join = static_cast<const LogicalJoin&>(node);
      if (join.children.size() < 2 || join.children[0] == nullptr ||
          join.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0};
      }
      const CostEstimate l_est = EstimateLogicalPlan(*join.children[0], catalog);
      const CostEstimate r_est = EstimateLogicalPlan(*join.children[1], catalog);
      auto combined_stats =
          ResolveLogicalColumnStatMap(*join.children[0], catalog);
      auto r_stats = ResolveLogicalColumnStatMap(*join.children[1], catalog);
      for (auto& [b, src] : r_stats) {
        combined_stats.emplace(b, std::move(src));
      }

      const std::unordered_set<ColumnBinding> left_bindings(
          join.children[0]->bindings.begin(), join.children[0]->bindings.end());
      const std::unordered_set<ColumnBinding> right_bindings(
          join.children[1]->bindings.begin(), join.children[1]->bindings.end());

      // Detect whether at least one equi-join pair spans left and right so DP
      // join ordering prices HashJoin vs NestedLoopJoin accurately.
      bool has_equi = false;
      if (join.join_type != JoinType::CROSS && join.condition != nullptr) {
        std::vector<const BoundExpr*> conjuncts;
        CollectAndConjunctViews(join.condition.get(), &conjuncts);
        for (const BoundExpr* c : conjuncts) {
          if (c == nullptr || c->kind != BoundExprKind::BINARY) {
            continue;
          }
          const auto& bin = static_cast<const BoundBinaryExpr&>(*c);
          if (bin.op != BinaryOp::EQ &&
              bin.op != BinaryOp::IS_NOT_DISTINCT_FROM) {
            continue;
          }
          std::unordered_set<ColumnBinding> lset;
          std::unordered_set<ColumnBinding> rset;
          CollectReferencedBindings(bin.left.get(), &lset);
          CollectReferencedBindings(bin.right.get(), &rset);

          auto all_in = [](const std::unordered_set<ColumnBinding>& refs,
                           const std::unordered_set<ColumnBinding>& side) {
            return !refs.empty() &&
                   std::all_of(refs.begin(), refs.end(),
                               [&](const ColumnBinding& b) {
                                 return side.contains(b);
                               });
          };
          if ((all_in(lset, left_bindings) && all_in(rset, right_bindings)) ||
              (all_in(lset, right_bindings) && all_in(rset, left_bindings))) {
            has_equi = true;
            break;
          }
        }
      }
      if (!has_equi && join.join_type == JoinType::MARK &&
          join.condition == nullptr && join.mark_null_aware &&
          join.mark_test_expr != nullptr &&
          join.mark_test_expr->kind == BoundExprKind::BINARY) {
        const auto& bin =
            static_cast<const BoundBinaryExpr&>(*join.mark_test_expr);
        if (bin.op == BinaryOp::EQ) {
          has_equi = true;
        }
      }
      return EstimateLogicalJoinStep(join.join_type, l_est, r_est,
                                     join.condition.get(), combined_stats,
                                     has_equi);
    }

    case LogicalPlanKind::DEPENDENT_JOIN: {
      const auto& dj = static_cast<const LogicalDependentJoin&>(node);
      if (dj.children.size() < 2 || dj.children[0] == nullptr ||
          dj.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0};
      }
      const CostEstimate l_est = EstimateLogicalPlan(*dj.children[0], catalog);
      const CostEstimate r_est = EstimateLogicalPlan(*dj.children[1], catalog);
      double out_rows = l_est.rows;
      if (dj.join_type == JoinType::INNER) {
        out_rows = l_est.rows * std::max(1.0, r_est.rows);
      } else if (dj.join_type == JoinType::LEFT) {
        out_rows = std::max(l_est.rows, l_est.rows * r_est.rows);
      } else if (dj.join_type == JoinType::SEMI ||
                 dj.join_type == JoinType::ANTI) {
        out_rows = l_est.rows * 0.5;
      }
      const double cost = l_est.cost + l_est.rows * std::max(1.0, r_est.cost);
      return CostEstimate{out_rows, cost};
    }

    case LogicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
      const auto& inlj = static_cast<const LogicalIndexNestedLoopJoin&>(node);
      if (inlj.children.size() < 2 || inlj.children[0] == nullptr ||
          inlj.children[1] == nullptr ||
          inlj.children[1]->kind != LogicalPlanKind::INDEX_SCAN) {
        return CostEstimate{0.0, 0.0};
      }

      const CostEstimate outer_est =
          EstimateLogicalPlan(*inlj.children[0], catalog);
      const auto& inner_scan =
          static_cast<const LogicalIndexScan&>(*inlj.children[1]);
      if (inner_scan.table == nullptr) {
        return outer_est;
      }

      const double per_probe_rows =
          EstimateInljPerProbeRows(*inner_scan.table, inner_scan.spec, catalog);
      double residual_sel = 1.0;
      if (inlj.inner_residual_filter != nullptr) {
        const auto inner_stats =
            ResolveLogicalColumnStatMap(inner_scan, catalog);
        residual_sel *= EstimateLogicalSelectivity(
            inlj.inner_residual_filter.get(), inner_stats);
      }
      if (inlj.residual_condition != nullptr) {
        auto combined_stats =
            ResolveLogicalColumnStatMap(*inlj.children[0], catalog);
        auto inner_stats = ResolveLogicalColumnStatMap(inner_scan, catalog);
        for (auto& [b, src] : inner_stats) {
          combined_stats.emplace(b, std::move(src));
        }
        residual_sel *= EstimateLogicalSelectivity(
            inlj.residual_condition.get(), combined_stats);
      }

      const double matched_rows =
          outer_est.rows * per_probe_rows * std::clamp(residual_sel, 0.0, 1.0);
      double out_rows = matched_rows;
      if (inlj.join_type == JoinType::LEFT) {
        out_rows = std::max(outer_est.rows, matched_rows);
      } else if (inlj.join_type == JoinType::SEMI) {
        out_rows = std::min(outer_est.rows, std::max(0.0, matched_rows));
      } else if (inlj.join_type == JoinType::ANTI) {
        out_rows = std::max(
            0.0,
            outer_est.rows - std::min(outer_est.rows, std::max(0.0, matched_rows)));
      }

      const bool no_extra =
          !inner_scan.spec.index.has_value() || inner_scan.spec.is_covering;
      const bool has_residual = inlj.inner_residual_filter != nullptr ||
                                inlj.residual_condition != nullptr;
      const double cost = EstimateInljCost(
          outer_est, per_probe_rows, no_extra, inner_scan.spec.ranges.size(),
          out_rows, has_residual);
      return CostEstimate{out_rows, cost, outer_est.startup_cost};
    }

    case LogicalPlanKind::AGGREGATE: {
      const auto& agg = static_cast<const LogicalAggregate&>(node);
      if (agg.children.empty() || agg.children[0] == nullptr) {
        return CostEstimate{1.0, 1.0, 1.0};
      }
      const CostEstimate child_est =
          EstimateLogicalPlan(*agg.children[0], catalog);
      const size_t set_count =
          agg.grouping_sets.empty() ? 1 : agg.grouping_sets.size();
      const double total =
          child_est.cost + child_est.rows * (1.5 * static_cast<double>(set_count));
      if (agg.group_by.empty()) {
        return CostEstimate{static_cast<double>(set_count), total, total};
      }
      const auto child_stats =
          ResolveLogicalColumnStatMap(*agg.children[0], catalog);
      auto estimate_set_ndv = [&](const std::vector<size_t>& indices) {
        double est = 1.0;
        for (size_t idx : indices) {
          if (idx < agg.group_by.size()) {
            if (const auto* ref = UnwrapCastColumnRef(agg.group_by[idx].get())) {
              if (ref->binding.IsValid()) {
                const auto it = child_stats.find(ref->binding);
                if (it != child_stats.end() && it->second.col_stats.has_value()) {
                  est *= static_cast<double>(
                      std::max<uint64_t>(1, it->second.col_stats->ndv));
                  continue;
                }
              }
            }
          }
          est *= 10.0;
        }
        return std::min(child_est.rows, est);
      };

      double out_rows = 0.0;
      if (agg.grouping_sets.empty()) {
        std::vector<size_t> all_idx(agg.group_by.size());
        for (size_t i = 0; i < agg.group_by.size(); ++i) {
          all_idx[i] = i;
        }
        out_rows = estimate_set_ndv(all_idx);
      } else {
        for (const auto& gs : agg.grouping_sets) {
          out_rows += gs.empty() ? 1.0 : estimate_set_ndv(gs);
        }
      }
      return CostEstimate{std::max(1.0, out_rows), total, total};
    }

    case LogicalPlanKind::SORT: {
      const auto& sort = static_cast<const LogicalSort&>(node);
      if (sort.children.empty() || sort.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const CostEstimate child_est =
          EstimateLogicalPlan(*sort.children[0], catalog);
      const double sort_cost =
          child_est.rows * std::log2(std::max(2.0, child_est.rows)) * 0.5;
      const double total = child_est.cost + sort_cost;
      return CostEstimate{child_est.rows, total, total};
    }

    case LogicalPlanKind::LIMIT: {
      const auto& lim = static_cast<const LogicalLimit&>(node);
      if (lim.children.empty() || lim.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const CostEstimate child_est =
          EstimateLogicalPlan(*lim.children[0], catalog);
      return EstimateLimitCost(child_est, lim.limit.get(), lim.offset.get());
    }

    case LogicalPlanKind::DISTINCT: {
      const auto& dist = static_cast<const LogicalDistinct&>(node);
      if (dist.children.empty() || dist.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const CostEstimate child_est =
          EstimateLogicalPlan(*dist.children[0], catalog);
      const double total = child_est.cost + child_est.rows * 1.2;
      return CostEstimate{child_est.rows * 0.7, total, total};
    }

    case LogicalPlanKind::LOCK_ROWS: {
      if (node.children.empty() || node.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const CostEstimate child_est =
          EstimateLogicalPlan(*node.children[0], catalog);
      return CostEstimate{child_est.rows,
                          child_est.cost + child_est.rows * 0.25,
                          child_est.startup_cost};
    }

    case LogicalPlanKind::INSERT:
    case LogicalPlanKind::UPDATE:
    case LogicalPlanKind::DELETE: {
      if (node.children.empty() || node.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0};
      }
      const CostEstimate child_est =
          EstimateLogicalPlan(*node.children[0], catalog);
      return CostEstimate{child_est.rows,
                          child_est.cost + child_est.rows * 2.0};
    }
  }

  return CostEstimate{1.0, 1.0};
}

CostEstimate CostModel::EstimatePhysicalNode(const PhysicalPlanNode& node,
                                             const Catalog* catalog) {
  switch (node.kind) {
    case PhysicalPlanKind::SEQ_SCAN: {
      const auto& scan = static_cast<const PhysicalSeqScanNode&>(node);
      const double rows =
          scan.table ? EstimateSeqScanRows(*scan.table, catalog)
                     : kDefaultTableRows;
      return CostEstimate{rows, EstimateSeqScanCost(rows)};
    }

    case PhysicalPlanKind::VIRTUAL_SCAN: {
      const auto& vs = static_cast<const PhysicalVirtualScanNode&>(node);
      const double rows = EstimateVirtualTableRows(vs.virtual_table, catalog);
      return CostEstimate{rows, EstimateSeqScanCost(rows)};
    }

    case PhysicalPlanKind::INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalIndexScanNode&>(node);
      if (scan.table == nullptr) {
        return CostEstimate{1.0, 2.0};
      }
      const double base_rows = EstimateSeqScanRows(*scan.table, catalog);
      const double sel =
          EstimateIndexSpecSelectivity(*scan.table, scan.spec, catalog);
      double est_rows = base_rows * sel;
      if (scan.spec.AllPointLookups()) {
        est_rows = std::min(est_rows,
                            static_cast<double>(scan.spec.ranges.size()));
      }
      const bool no_extra =
          !scan.spec.index.has_value() || scan.spec.is_covering;
      const double total_cost =
          EstimateIndexScanCost(est_rows, no_extra, scan.spec.ranges.size());
      const double startup =
          2.0 *
          static_cast<double>(std::max<size_t>(1, scan.spec.ranges.size()));
      return CostEstimate{est_rows, total_cost, std::min(startup, total_cost)};
    }

    case PhysicalPlanKind::VALUES: {
      const auto& vals = static_cast<const PhysicalValuesNode&>(node);
      const double rows = static_cast<double>(vals.rows.size());
      return CostEstimate{rows, rows * 0.5, 0.0};
    }

    case PhysicalPlanKind::TABLE_FUNC:
      return CostEstimate{10.0, 5.0, 0.0};

    case PhysicalPlanKind::CTE_SCAN:
    case PhysicalPlanKind::WORK_TABLE_SCAN:
      return CostEstimate{100.0, 10.0, 0.0};

    case PhysicalPlanKind::CTE_ANCHOR: {
      if (node.children.size() < 2 || node.children[0] == nullptr ||
          node.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& prod = *node.children[0];
      const PhysicalPlanNode& cons = *node.children[1];
      return CostEstimate{cons.estimated_rows,
                          prod.estimated_cost + cons.estimated_cost,
                          prod.estimated_cost + cons.estimated_startup_cost};
    }

    case PhysicalPlanKind::RECURSIVE_UNION: {
      if (node.children.size() < 2 || node.children[0] == nullptr ||
          node.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& anc = *node.children[0];
      const PhysicalPlanNode& rec = *node.children[1];
      const double est_rows = std::max(1.0, anc.estimated_rows * 10.0);
      return CostEstimate{est_rows, anc.estimated_cost + rec.estimated_cost * 10.0,
                          anc.estimated_startup_cost};
    }

    case PhysicalPlanKind::WINDOW: {
      const auto& win = static_cast<const PhysicalWindowNode&>(node);
      if (win.children.empty() || win.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const double rows = win.children[0]->estimated_rows;
      const double win_cpu =
          rows * 1.2 * static_cast<double>(std::max<size_t>(1, win.windows.size()));
      return CostEstimate{rows, win.children[0]->estimated_cost + win_cpu,
                          win.children[0]->estimated_startup_cost};
    }

    case PhysicalPlanKind::SET_OP: {
      const auto& s = static_cast<const PhysicalSetOpNode&>(node);
      if (s.children.size() < 2 || s.children[0] == nullptr ||
          s.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const double lr = s.children[0]->estimated_rows;
      const double rr = s.children[1]->estimated_rows;
      const bool is_intersect =
          (s.op == ast::SetOpKind::INTERSECT ||
           s.op == ast::SetOpKind::INTERSECT_ALL);
      const double est_rows = is_intersect ? std::min(lr, rr) * 0.5 : lr * 0.5;
      const double total = s.children[0]->estimated_cost +
                           s.children[1]->estimated_cost + (lr + rr) * 1.5;
      return CostEstimate{std::max(1.0, est_rows), total, total};
    }

    case PhysicalPlanKind::UNION: {
      double total_rows = 0.0;
      double total_cost = 0.0;
      double first_startup = 0.0;
      bool saw_child = false;
      for (const auto& ch : node.children) {
        if (ch != nullptr) {
          if (!saw_child) {
            first_startup = ch->estimated_startup_cost;
            saw_child = true;
          }
          total_rows += ch->estimated_rows;
          total_cost += ch->estimated_cost;
        }
      }
      return CostEstimate{total_rows, total_cost + total_rows * 0.05,
                          first_startup};
    }

    case PhysicalPlanKind::FILTER: {
      const auto& filter = static_cast<const PhysicalFilterNode&>(node);
      if (filter.children.empty() || filter.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& ch = *filter.children[0];
      const auto col_srcs = ResolvePhysicalColumnSources(ch, catalog);
      const double sel =
          EstimateSelectivity(filter.predicate.get(), col_srcs);
      return CostEstimate{ch.estimated_rows * sel,
                          ch.estimated_cost + ch.estimated_rows * 0.1,
                          ch.estimated_startup_cost};
    }

    case PhysicalPlanKind::PROJECTION: {
      if (node.children.empty() || node.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& ch = *node.children[0];
      return CostEstimate{ch.estimated_rows,
                          ch.estimated_cost + ch.estimated_rows * 0.05,
                          ch.estimated_startup_cost};
    }

    case PhysicalPlanKind::HASH_JOIN: {
      const auto& hj = static_cast<const PhysicalHashJoinNode&>(node);
      if (hj.children.size() < 2 || hj.children[0] == nullptr ||
          hj.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& build = *hj.children[0];
      const PhysicalPlanNode& probe = *hj.children[1];
      const CostEstimate b_est{build.estimated_rows, build.estimated_cost,
                               build.estimated_startup_cost};
      const CostEstimate p_est{probe.estimated_rows, probe.estimated_cost,
                               probe.estimated_startup_cost};

      // Reconstruct equi-pair selectivity over build_keys & probe_keys plus
      // optional residual condition over `hj.schema`.
      auto build_srcs = ResolvePhysicalColumnSources(build, catalog);
      auto probe_srcs = ResolvePhysicalColumnSources(probe, catalog);

      double total_sel = 1.0;
      const size_t n_keys = std::min(hj.build_keys.size(), hj.probe_keys.size());
      for (size_t i = 0; i < n_keys; ++i) {
        const auto* b_ref = UnwrapCastColumnRef(hj.build_keys[i].get());
        const auto* p_ref = UnwrapCastColumnRef(hj.probe_keys[i].get());
        const ColumnStatSource* b_src =
            (b_ref != nullptr && b_ref->col_idx < build_srcs.size())
                ? &build_srcs[b_ref->col_idx]
                : nullptr;
        const ColumnStatSource* p_src =
            (p_ref != nullptr && p_ref->col_idx < probe_srcs.size())
                ? &probe_srcs[p_ref->col_idx]
                : nullptr;
        total_sel *= EstimateEquiJoinPairSelectivity(b_src, p_src, b_est.rows,
                                                     p_est.rows);
      }

      if (hj.residual_condition != nullptr) {
        if (hj.join_type == JoinType::SEMI || hj.join_type == JoinType::ANTI ||
            hj.join_type == JoinType::MARK) {
          std::vector<ColumnStatSource> cond_srcs;
          cond_srcs.reserve(probe_srcs.size() + build_srcs.size());
          cond_srcs.insert(cond_srcs.end(), probe_srcs.begin(),
                           probe_srcs.end());
          cond_srcs.insert(cond_srcs.end(), build_srcs.begin(),
                           build_srcs.end());
          total_sel *=
              EstimateSelectivity(hj.residual_condition.get(), cond_srcs);
        } else {
          const auto out_srcs = ResolvePhysicalColumnSources(hj, catalog);
          total_sel *=
              EstimateSelectivity(hj.residual_condition.get(), out_srcs);
        }
      }

      const double inner_rows = b_est.rows * p_est.rows * total_sel;
      double out_rows = inner_rows;
      if (hj.join_type == JoinType::LEFT) {
        out_rows = std::max(b_est.rows, inner_rows);
      } else if (hj.join_type == JoinType::RIGHT) {
        out_rows = std::max(p_est.rows, inner_rows);
      } else if (hj.join_type == JoinType::FULL) {
        out_rows = std::max(std::max(b_est.rows, p_est.rows), inner_rows);
      } else if (hj.join_type == JoinType::SEMI) {
        out_rows = std::min(p_est.rows, std::max(0.0, inner_rows));
      } else if (hj.join_type == JoinType::ANTI) {
        out_rows = std::max(
            0.0, p_est.rows - std::min(p_est.rows, std::max(0.0, inner_rows)));
      } else if (hj.join_type == JoinType::MARK ||
                 hj.join_type == JoinType::SINGLE) {
        out_rows = p_est.rows;
      }

      const double cost = b_est.cost + p_est.cost + b_est.rows * 1.5 +
                          p_est.rows * 1.0 + out_rows * 0.2;
      const bool build_outer =
          (hj.join_type == JoinType::LEFT || hj.join_type == JoinType::FULL);
      const double startup =
          build_outer ? cost
                      : (b_est.cost + b_est.rows * 1.5 + p_est.startup_cost);
      return CostEstimate{out_rows, cost, std::min(startup, cost)};
    }

    case PhysicalPlanKind::MERGE_JOIN: {
      const auto& mj = static_cast<const PhysicalMergeJoinNode&>(node);
      if (mj.children.size() < 2 || mj.children[0] == nullptr ||
          mj.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& left = *mj.children[0];
      const PhysicalPlanNode& right = *mj.children[1];
      const CostEstimate l_est{left.estimated_rows, left.estimated_cost,
                               left.estimated_startup_cost};
      const CostEstimate r_est{right.estimated_rows, right.estimated_cost,
                               right.estimated_startup_cost};

      auto left_srcs = ResolvePhysicalColumnSources(left, catalog);
      auto right_srcs = ResolvePhysicalColumnSources(right, catalog);

      double total_sel = 1.0;
      const size_t n_keys = std::min(mj.left_keys.size(), mj.right_keys.size());
      for (size_t i = 0; i < n_keys; ++i) {
        const auto* l_ref = UnwrapCastColumnRef(mj.left_keys[i].get());
        const auto* r_ref = UnwrapCastColumnRef(mj.right_keys[i].get());
        const ColumnStatSource* l_src =
            (l_ref != nullptr && l_ref->col_idx < left_srcs.size())
                ? &left_srcs[l_ref->col_idx]
                : nullptr;
        const ColumnStatSource* r_src =
            (r_ref != nullptr && r_ref->col_idx < right_srcs.size())
                ? &right_srcs[r_ref->col_idx]
                : nullptr;
        total_sel *= EstimateEquiJoinPairSelectivity(l_src, r_src, l_est.rows,
                                                     r_est.rows);
      }

      if (mj.residual_condition != nullptr) {
        std::vector<ColumnStatSource> cond_srcs;
        cond_srcs.reserve(left_srcs.size() + right_srcs.size());
        cond_srcs.insert(cond_srcs.end(), left_srcs.begin(), left_srcs.end());
        cond_srcs.insert(cond_srcs.end(), right_srcs.begin(), right_srcs.end());
        total_sel *=
            EstimateSelectivity(mj.residual_condition.get(), cond_srcs);
      }

      const double inner_rows = l_est.rows * r_est.rows * total_sel;
      double out_rows = inner_rows;
      if (mj.join_type == JoinType::LEFT) {
        out_rows = std::max(l_est.rows, inner_rows);
      } else if (mj.join_type == JoinType::RIGHT) {
        out_rows = std::max(r_est.rows, inner_rows);
      } else if (mj.join_type == JoinType::FULL) {
        out_rows = std::max(std::max(l_est.rows, r_est.rows), inner_rows);
      } else if (mj.join_type == JoinType::SEMI) {
        out_rows = std::min(l_est.rows, std::max(0.0, inner_rows));
      } else if (mj.join_type == JoinType::ANTI) {
        out_rows = std::max(
            0.0, l_est.rows - std::min(l_est.rows, std::max(0.0, inner_rows)));
      }

      return EstimateMergeJoinCost(l_est, r_est, out_rows);
    }

    case PhysicalPlanKind::NESTED_LOOP_JOIN: {
      const auto& nlj = static_cast<const PhysicalNestedLoopJoinNode&>(node);
      if (nlj.children.size() < 2 || nlj.children[0] == nullptr ||
          nlj.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const CostEstimate l_est{nlj.children[0]->estimated_rows,
                               nlj.children[0]->estimated_cost,
                               nlj.children[0]->estimated_startup_cost};
      const CostEstimate r_est{nlj.children[1]->estimated_rows,
                               nlj.children[1]->estimated_cost,
                               nlj.children[1]->estimated_startup_cost};
      auto combined = ResolvePhysicalColumnSources(*nlj.children[0], catalog);
      auto r_srcs = ResolvePhysicalColumnSources(*nlj.children[1], catalog);
      combined.insert(combined.end(), r_srcs.begin(), r_srcs.end());
      return EstimateJoinStep(nlj.join_type, l_est, r_est, nlj.condition.get(),
                              combined, /*is_hash_join=*/false);
    }

    case PhysicalPlanKind::DEPENDENT_JOIN: {
      const auto& dj = static_cast<const PhysicalDependentJoinNode&>(node);
      if (dj.children.size() < 2 || dj.children[0] == nullptr ||
          dj.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const double l_rows = std::max(0.0, dj.children[0]->estimated_rows);
      const double r_rows = std::max(0.0, dj.children[1]->estimated_rows);
      double out_rows = l_rows;
      if (dj.join_type == JoinType::INNER) {
        out_rows = l_rows * std::max(1.0, r_rows);
      } else if (dj.join_type == JoinType::LEFT) {
        out_rows = std::max(l_rows, l_rows * r_rows);
      } else if (dj.join_type == JoinType::SEMI ||
                 dj.join_type == JoinType::ANTI) {
        out_rows = l_rows * 0.5;
      }
      const double cost = dj.children[0]->estimated_cost +
                          l_rows * std::max(1.0, dj.children[1]->estimated_cost);
      return CostEstimate{out_rows, cost,
                          dj.children[0]->estimated_startup_cost};
    }

    case PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
      const auto& inlj =
          static_cast<const PhysicalIndexNestedLoopJoinNode&>(node);
      if (inlj.children.size() < 2 || inlj.children[0] == nullptr ||
          inlj.children[1] == nullptr ||
          inlj.children[1]->kind != PhysicalPlanKind::INDEX_SCAN) {
        return CostEstimate{0.0, 0.0, 0.0};
      }

      const CostEstimate outer_est{inlj.children[0]->estimated_rows,
                                   inlj.children[0]->estimated_cost,
                                   inlj.children[0]->estimated_startup_cost};
      const auto& inner_scan =
          static_cast<const PhysicalIndexScanNode&>(*inlj.children[1]);
      if (inner_scan.table == nullptr) {
        return outer_est;
      }

      const double per_probe_rows =
          EstimateInljPerProbeRows(*inner_scan.table, inner_scan.spec, catalog);
      double residual_sel = 1.0;
      if (inlj.inner_residual_filter != nullptr) {
        const auto inner_srcs =
            ResolvePhysicalColumnSources(inner_scan, catalog);
        residual_sel *=
            EstimateSelectivity(inlj.inner_residual_filter.get(), inner_srcs);
      }
      if (inlj.residual_condition != nullptr) {
        auto combined = ResolvePhysicalColumnSources(*inlj.children[0], catalog);
        auto inner_srcs = ResolvePhysicalColumnSources(inner_scan, catalog);
        combined.insert(combined.end(), inner_srcs.begin(), inner_srcs.end());
        residual_sel *=
            EstimateSelectivity(inlj.residual_condition.get(), combined);
      }

      const double matched_rows =
          outer_est.rows * per_probe_rows * std::clamp(residual_sel, 0.0, 1.0);
      double out_rows = matched_rows;
      if (inlj.join_type == JoinType::LEFT) {
        out_rows = std::max(outer_est.rows, matched_rows);
      } else if (inlj.join_type == JoinType::SEMI) {
        out_rows = std::min(outer_est.rows, std::max(0.0, matched_rows));
      } else if (inlj.join_type == JoinType::ANTI) {
        out_rows = std::max(
            0.0,
            outer_est.rows - std::min(outer_est.rows, std::max(0.0, matched_rows)));
      }

      const bool no_extra =
          !inner_scan.spec.index.has_value() || inner_scan.spec.is_covering;
      const bool has_residual = inlj.inner_residual_filter != nullptr ||
                                inlj.residual_condition != nullptr;
      const double cost = EstimateInljCost(
          outer_est, per_probe_rows, no_extra, inner_scan.spec.ranges.size(),
          out_rows, has_residual);
      return CostEstimate{out_rows, cost, outer_est.startup_cost};
    }

    case PhysicalPlanKind::HASH_AGG: {
      const auto& agg = static_cast<const PhysicalHashAggNode&>(node);
      if (agg.children.empty() || agg.children[0] == nullptr) {
        return CostEstimate{1.0, 1.0, 1.0};
      }
      const PhysicalPlanNode& ch = *agg.children[0];
      const size_t set_count =
          agg.grouping_sets.empty() ? 1 : agg.grouping_sets.size();
      const double total =
          ch.estimated_cost +
          ch.estimated_rows * (1.5 * static_cast<double>(set_count));
      if (agg.group_by.empty()) {
        return CostEstimate{static_cast<double>(set_count), total, total};
      }
      const auto ch_srcs = ResolvePhysicalColumnSources(ch, catalog);
      auto estimate_set_ndv = [&](const std::vector<size_t>& indices) {
        double est = 1.0;
        for (size_t idx : indices) {
          if (idx < agg.group_by.size()) {
            if (const auto* ref = UnwrapCastColumnRef(agg.group_by[idx].get())) {
              if (ref->col_idx < ch_srcs.size() &&
                  ch_srcs[ref->col_idx].col_stats.has_value()) {
                est *= static_cast<double>(
                    std::max<uint64_t>(1, ch_srcs[ref->col_idx].col_stats->ndv));
                continue;
              }
            }
          }
          est *= 10.0;
        }
        return std::min(ch.estimated_rows, est);
      };

      double out_rows = 0.0;
      if (agg.grouping_sets.empty()) {
        std::vector<size_t> all_idx(agg.group_by.size());
        for (size_t i = 0; i < agg.group_by.size(); ++i) {
          all_idx[i] = i;
        }
        out_rows = estimate_set_ndv(all_idx);
      } else {
        for (const auto& gs : agg.grouping_sets) {
          out_rows += gs.empty() ? 1.0 : estimate_set_ndv(gs);
        }
      }
      return CostEstimate{std::max(1.0, out_rows), total, total};
    }

    case PhysicalPlanKind::SORT: {
      if (node.children.empty() || node.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& ch = *node.children[0];
      const double sort_cost =
          ch.estimated_rows * std::log2(std::max(2.0, ch.estimated_rows)) * 0.5;
      const double total = ch.estimated_cost + sort_cost;
      return CostEstimate{ch.estimated_rows, total, total};
    }

    case PhysicalPlanKind::TOP_N: {
      const auto& topn = static_cast<const PhysicalTopNNode&>(node);
      if (topn.children.empty() || topn.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& ch = *topn.children[0];
      const CostEstimate ch_est{ch.estimated_rows, ch.estimated_cost,
                                ch.estimated_startup_cost};

      const auto const_limit = ExtractConstLimitValue(topn.limit.get());
      const auto const_offset =
          (topn.offset == nullptr) ? std::optional<int64_t>{0}
                                   : ExtractConstLimitValue(topn.offset.get());

      if (const_limit.has_value() && const_offset.has_value()) {
        if (*const_limit == 0) {
          return CostEstimate{0.0, 0.0, 0.0};
        }
        const double fetch_k = static_cast<double>(*const_offset) +
                               static_cast<double>(*const_limit);
        const CostEstimate heap_est = EstimateTopNHeapCost(ch_est, fetch_k);
        const double out_rows = std::min(
            static_cast<double>(*const_limit),
            std::max(0.0, ch_est.rows - static_cast<double>(*const_offset)));
        return CostEstimate{out_rows, heap_est.cost, heap_est.startup_cost};
      }

      // Dynamic `LIMIT` / `OFFSET`: conservatively price as full Sort with
      // clamped row estimate.
      const CostEstimate sort_est = EstimateSortCost(ch_est);
      const double out_rows = EstimateLimitRows(ch_est.rows, topn.limit.get(),
                                                topn.offset.get());
      return CostEstimate{out_rows, sort_est.cost, sort_est.startup_cost};
    }

    case PhysicalPlanKind::LIMIT: {
      const auto& lim = static_cast<const PhysicalLimitNode&>(node);
      if (lim.children.empty() || lim.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& ch = *lim.children[0];
      const CostEstimate ch_est{ch.estimated_rows, ch.estimated_cost,
                                ch.estimated_startup_cost};
      return EstimateLimitCost(ch_est, lim.limit.get(), lim.offset.get());
    }

    case PhysicalPlanKind::DISTINCT: {
      if (node.children.empty() || node.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& ch = *node.children[0];
      const double total = ch.estimated_cost + ch.estimated_rows * 1.2;
      return CostEstimate{ch.estimated_rows * 0.7, total, total};
    }

    case PhysicalPlanKind::LOCK_ROWS: {
      if (node.children.empty() || node.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& ch = *node.children[0];
      return CostEstimate{ch.estimated_rows,
                          ch.estimated_cost + ch.estimated_rows * 0.25,
                          ch.estimated_startup_cost};
    }

    case PhysicalPlanKind::INSERT:
    case PhysicalPlanKind::UPDATE:
    case PhysicalPlanKind::DELETE: {
      if (node.children.empty() || node.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0};
      }
      const PhysicalPlanNode& ch = *node.children[0];
      return CostEstimate{ch.estimated_rows,
                          ch.estimated_cost + ch.estimated_rows * 2.0};
    }
  }

  return CostEstimate{1.0, 1.0};
}

// -----------------------------------------------------------------------------
// Position-Independent Logical Column-Binding Cost Estimation (P1.1)
// -----------------------------------------------------------------------------

namespace {

struct LogicalColComparison {
  ColumnBinding binding;
  BinaryOp op = BinaryOp::EQ;
  Value constant;
};

std::optional<LogicalColComparison> ExtractLogicalColConstComparison(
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

  if (!col_ref->binding.IsValid()) {
    return std::nullopt;
  }

  return LogicalColComparison{col_ref->binding, op, const_expr->value};
}

const ColumnStatSource* FindLogicalStatSource(
    ColumnBinding binding, const LogicalColumnStatMap& col_sources) noexcept {
  if (!binding.IsValid()) {
    return nullptr;
  }
  const auto it = col_sources.find(binding);
  if (it == col_sources.end()) {
    return nullptr;
  }
  return &it->second;
}

const ColumnStats* FindLogicalStats(
    ColumnBinding binding, const LogicalColumnStatMap& col_sources) noexcept {
  const ColumnStatSource* src = FindLogicalStatSource(binding, col_sources);
  if (src == nullptr || !src->col_stats.has_value()) {
    return nullptr;
  }
  return &(*src->col_stats);
}

double EstimateLogicalEqualitySelectivity(
    ColumnBinding binding, const Value& constant,
    const LogicalColumnStatMap& col_sources) {
  if (constant.IsNull()) {
    return 0.0;
  }
  if (const ColumnStatSource* src = FindLogicalStatSource(binding, col_sources);
      src != nullptr && src->col_stats.has_value()) {
    return EstimateColumnEqualitySelectivity(*src->col_stats,
                                             InferStatColumnType(*src),
                                             constant, InferTableRows(*src));
  }
  return CostModel::kDefaultEqSelectivity;
}

double EstimateLogicalSingleComparisonSelectivity(
    const BoundBinaryExpr& bin, const LogicalColumnStatMap& col_sources) {
  if (bin.op == BinaryOp::IS_DISTINCT_FROM ||
      bin.op == BinaryOp::IS_NOT_DISTINCT_FROM) {
    return (bin.op == BinaryOp::IS_NOT_DISTINCT_FROM)
               ? CostModel::kDefaultEqSelectivity
               : (1.0 - CostModel::kDefaultEqSelectivity);
  }

  auto cmp_opt = ExtractLogicalColConstComparison(bin);
  if (!cmp_opt.has_value()) {
    // Dynamic scalar bound (`col <op> $1`, `col <op> outer#x`, etc.) uses the
    // logical column's NDV / `null_frac` so CBO prices parameterized index
    // scans accurately against `SeqScan`.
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

    const ColumnStats* dyn_cs =
        (dyn_col != nullptr)
            ? FindLogicalStats(dyn_col->binding, col_sources)
            : nullptr;
    return EstimateDynamicComparisonSelectivity(dyn_op, dyn_cs);
  }

  const LogicalColComparison& cmp = *cmp_opt;
  if (cmp.constant.IsNull()) {
    return 0.0;
  }

  const ColumnStatSource* src = FindLogicalStatSource(cmp.binding, col_sources);
  const ColumnStats* cs =
      (src != nullptr && src->col_stats.has_value()) ? &(*src->col_stats)
                                                     : nullptr;

  switch (cmp.op) {
    case BinaryOp::EQ:
      return EstimateLogicalEqualitySelectivity(cmp.binding, cmp.constant,
                                                col_sources);

    case BinaryOp::NEQ: {
      const double non_null =
          (cs != nullptr) ? std::clamp(1.0 - cs->null_frac, 0.0, 1.0) : 1.0;
      return std::clamp(
          non_null - EstimateLogicalEqualitySelectivity(
                         cmp.binding, cmp.constant, col_sources),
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

LogicalColumnStatMap BuildLogicalScanStatMap(
    uint64_t table_index, const TableCatalogEntry& table,
    const std::vector<uint32_t>& projected_col_indices,
    const Catalog* catalog, const IndexScanSpec* spec = nullptr) {
  LogicalColumnStatMap out;
  auto sources = BuildScanColumnSources(table, projected_col_indices, catalog);
  if (spec != nullptr) {
    ApplyIndexSpecPinnedConstants(table, *spec, projected_col_indices, &sources);
  }
  out.reserve(projected_col_indices.size());
  for (size_t i = 0; i < projected_col_indices.size() && i < sources.size();
       ++i) {
    out.emplace(ColumnBinding{table_index, projected_col_indices[i]},
                std::move(sources[i]));
  }
  return out;
}

void ApplyFilterPinnedConstantsLogical(const BoundExpr* predicate,
                                       LogicalColumnStatMap* col_sources) {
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
        !const_expr->value.IsNull() && col_ref->binding.IsValid()) {
      if (auto it = col_sources->find(col_ref->binding);
          it != col_sources->end()) {
        it->second.pinned_constant = const_expr->value;
      }
    }
  }
}

void ClearLogicalPinnedConstants(LogicalColumnStatMap* col_sources) noexcept {
  if (col_sources == nullptr) {
    return;
  }
  for (auto& [binding, src] : *col_sources) {
    src.pinned_constant.reset();
  }
}

}  // namespace

double CostModel::EstimateLogicalSelectivity(
    const BoundExpr* predicate, const LogicalColumnStatMap& col_sources) {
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
      if (const ColumnStats* cs = FindLogicalStats(ref.binding, col_sources);
          cs != nullptr) {
        const double non_null = std::clamp(1.0 - cs->null_frac, 0.0, 1.0);
        return non_null * 0.5;
      }
      return kDefaultOtherSelectivity;
    }

    case BoundExprKind::BOOL: {
      const auto& b = static_cast<const BoundBoolExpr&>(*predicate);
      if (b.op == BoolOp::NOT) {
        if (b.args.empty()) {
          return kDefaultOtherSelectivity;
        }
        return std::clamp(
            1.0 - EstimateLogicalSelectivity(b.args[0].get(), col_sources), 0.0,
            1.0);
      }
      if (b.op == BoolOp::AND) {
        std::vector<const BoundExpr*> conjuncts;
        CollectAndConjunctViews(predicate, &conjuncts);
        return EstimateLogicalAndConjunctsSelectivity(conjuncts, col_sources);
      }
      double fail_prob = 1.0;
      for (const auto& arg : b.args) {
        fail_prob *= (1.0 - EstimateLogicalSelectivity(arg.get(), col_sources));
      }
      return std::clamp(1.0 - fail_prob, 0.0, 1.0);
    }

    case BoundExprKind::NULL_TEST: {
      const auto& nt = static_cast<const BoundNullTestExpr&>(*predicate);
      if (const auto* ref = UnwrapCastColumnRef(nt.arg.get())) {
        if (const ColumnStats* cs = FindLogicalStats(ref->binding, col_sources);
            cs != nullptr) {
          const double nf = std::clamp(cs->null_frac, 0.0, 1.0);
          return (nt.op == NullTestOp::IS_NULL) ? nf : (1.0 - nf);
        }
      }
      return (nt.op == NullTestOp::IS_NULL)
                 ? kDefaultNullTestSelectivity
                 : (1.0 - kDefaultNullTestSelectivity);
    }

    case BoundExprKind::BINARY:
      return EstimateLogicalSingleComparisonSelectivity(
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
      return kDefaultOtherSelectivity;
  }

  return kDefaultOtherSelectivity;
}

double CostModel::EstimateLogicalAndConjunctsSelectivity(
    const std::vector<const BoundExpr*>& conjuncts,
    const LogicalColumnStatMap& col_sources) {
  if (conjuncts.empty()) {
    return 1.0;
  }

  std::unordered_map<ColumnBinding, ColumnIntervalAccum> intervals;
  double other_sel = 1.0;

  for (const BoundExpr* c : conjuncts) {
    if (c == nullptr) {
      continue;
    }

    if (c->kind == BoundExprKind::BINARY) {
      const auto& bin = static_cast<const BoundBinaryExpr&>(*c);
      auto cmp_opt = ExtractLogicalColConstComparison(bin);
      if (cmp_opt.has_value() && !cmp_opt->constant.IsNull() &&
          (cmp_opt->op == BinaryOp::LT || cmp_opt->op == BinaryOp::LTE ||
           cmp_opt->op == BinaryOp::GT || cmp_opt->op == BinaryOp::GTE)) {
        const ColumnStatSource* src =
            FindLogicalStatSource(cmp_opt->binding, col_sources);
        if (src != nullptr && src->col_stats.has_value()) {
          auto& acc = intervals[cmp_opt->binding];
          if (AccumulateRangeBound(*src, cmp_opt->op, cmp_opt->constant,
                                   &acc)) {
            continue;
          }
        }
      }
    }

    other_sel *= EstimateLogicalSelectivity(c, col_sources);
  }

  double range_sel = 1.0;
  for (const auto& [binding, acc] : intervals) {
    if (!acc.touched) {
      continue;
    }
    if (acc.contradictory) {
      return 0.0;
    }
    const ColumnStatSource* src = FindLogicalStatSource(binding, col_sources);
    if (src == nullptr || !src->col_stats.has_value()) {
      continue;
    }
    range_sel *= EstimateColumnRangeSelectivity(
        *src->col_stats, InferStatColumnType(*src), acc.low_val, acc.low_inc,
        acc.high_val, acc.high_inc, InferTableRows(*src));
  }

  return std::clamp(other_sel * range_sel, 0.0, 1.0);
}

LogicalColumnStatMap CostModel::ResolveLogicalColumnStatMap(
    const LogicalPlanNode& node, const Catalog* catalog) {
  switch (node.kind) {
    case LogicalPlanKind::GET: {
      const auto& get = static_cast<const LogicalGet&>(node);
      if (get.table == nullptr) {
        return {};
      }
      return BuildLogicalScanStatMap(get.table_index, *get.table,
                                     get.projected_col_indices, catalog);
    }

    case LogicalPlanKind::INDEX_SCAN: {
      const auto& scan = static_cast<const LogicalIndexScan&>(node);
      if (scan.table == nullptr) {
        return {};
      }
      return BuildLogicalScanStatMap(scan.table_index, *scan.table,
                                     scan.projected_col_indices, catalog,
                                     &scan.spec);
    }

    case LogicalPlanKind::VALUES:
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::TABLE_FUNC:
    case LogicalPlanKind::UNION:
    case LogicalPlanKind::SET_OP:
    case LogicalPlanKind::CTE_SCAN:
    case LogicalPlanKind::RECURSIVE_UNION:
    case LogicalPlanKind::WORK_TABLE_SCAN:
      return {};

    case LogicalPlanKind::CTE_ANCHOR:
      if (node.children.size() >= 2 && node.children[1] != nullptr) {
        return ResolveLogicalColumnStatMap(*node.children[1], catalog);
      }
      return {};

    case LogicalPlanKind::FILTER: {
      const auto& filter = static_cast<const LogicalFilter&>(node);
      if (!filter.children.empty() && filter.children[0] != nullptr) {
        auto out = ResolveLogicalColumnStatMap(*filter.children[0], catalog);
        ApplyFilterPinnedConstantsLogical(filter.predicate.get(), &out);
        return out;
      }
      return {};
    }

    case LogicalPlanKind::SORT:
    case LogicalPlanKind::LIMIT:
    case LogicalPlanKind::DISTINCT:
    case LogicalPlanKind::LOCK_ROWS:
    case LogicalPlanKind::WINDOW:
      if (!node.children.empty() && node.children[0] != nullptr) {
        return ResolveLogicalColumnStatMap(*node.children[0], catalog);
      }
      return {};

    case LogicalPlanKind::SUBQUERY: {
      if (node.children.empty() || node.children[0] == nullptr) {
        return {};
      }
      const LogicalPlanNode& child = *node.children[0];
      const auto child_map = ResolveLogicalColumnStatMap(child, catalog);
      LogicalColumnStatMap out;
      out.reserve(node.bindings.size());
      for (size_t i = 0; i < node.bindings.size() && i < child.bindings.size();
           ++i) {
        if (const auto it = child_map.find(child.bindings[i]);
            it != child_map.end()) {
          out.emplace(node.bindings[i], it->second);
        }
      }
      return out;
    }

    case LogicalPlanKind::PROJECTION: {
      const auto& proj = static_cast<const LogicalProjection&>(node);
      LogicalColumnStatMap child_map;
      if (!proj.children.empty() && proj.children[0] != nullptr) {
        child_map = ResolveLogicalColumnStatMap(*proj.children[0], catalog);
      }
      LogicalColumnStatMap out;
      out.reserve(proj.expressions.size());
      for (size_t i = 0;
           i < proj.expressions.size() && i < proj.bindings.size(); ++i) {
        if (const auto* ref = UnwrapCastColumnRef(proj.expressions[i].get())) {
          if (const auto it = child_map.find(ref->binding);
              it != child_map.end()) {
            out.emplace(proj.bindings[i],
                        ProjectColumnStatSource(proj.expressions[i].get(),
                                                it->second));
          }
        }
      }
      return out;
    }

    case LogicalPlanKind::AGGREGATE: {
      const auto& agg = static_cast<const LogicalAggregate&>(node);
      LogicalColumnStatMap child_map;
      if (!agg.children.empty() && agg.children[0] != nullptr) {
        child_map = ResolveLogicalColumnStatMap(*agg.children[0], catalog);
      }
      LogicalColumnStatMap out;
      out.reserve(agg.group_by.size());
      for (size_t i = 0; i < agg.group_by.size() && i < agg.bindings.size();
           ++i) {
        if (const auto* ref = UnwrapCastColumnRef(agg.group_by[i].get())) {
          if (const auto it = child_map.find(ref->binding);
              it != child_map.end()) {
            out.emplace(agg.bindings[i],
                        ProjectColumnStatSource(agg.group_by[i].get(),
                                                it->second));
          }
        }
      }
      return out;
    }

    case LogicalPlanKind::JOIN: {
      const auto& join = static_cast<const LogicalJoin&>(node);
      if (join.children.size() < 2 || join.children[0] == nullptr ||
          join.children[1] == nullptr) {
        return {};
      }
      auto out = ResolveLogicalColumnStatMap(*join.children[0], catalog);
      if (join.join_type == JoinType::SEMI ||
          join.join_type == JoinType::ANTI ||
          join.join_type == JoinType::MARK) {
        return out;
      }
      auto r_map = ResolveLogicalColumnStatMap(*join.children[1], catalog);
      if (join.join_type == JoinType::LEFT ||
          join.join_type == JoinType::FULL ||
          join.join_type == JoinType::SINGLE) {
        ClearLogicalPinnedConstants(&r_map);
      }
      if (join.join_type == JoinType::RIGHT ||
          join.join_type == JoinType::FULL) {
        ClearLogicalPinnedConstants(&out);
      }
      for (auto& [k, v] : r_map) {
        out.emplace(k, std::move(v));
      }
      return out;
    }

    case LogicalPlanKind::DEPENDENT_JOIN: {
      const auto& dj = static_cast<const LogicalDependentJoin&>(node);
      if (dj.children.size() < 2 || dj.children[0] == nullptr ||
          dj.children[1] == nullptr) {
        return {};
      }
      auto out = ResolveLogicalColumnStatMap(*dj.children[0], catalog);
      if (dj.join_type == JoinType::SEMI || dj.join_type == JoinType::ANTI ||
          dj.join_type == JoinType::MARK) {
        return out;
      }
      auto r_map = ResolveLogicalColumnStatMap(*dj.children[1], catalog);
      if (dj.join_type == JoinType::LEFT || dj.join_type == JoinType::SINGLE) {
        ClearLogicalPinnedConstants(&r_map);
      }
      for (auto& [k, v] : r_map) {
        out.emplace(k, std::move(v));
      }
      return out;
    }

    case LogicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
      const auto& inlj = static_cast<const LogicalIndexNestedLoopJoin&>(node);
      if (inlj.children.size() < 2 || inlj.children[0] == nullptr ||
          inlj.children[1] == nullptr) {
        return {};
      }
      auto out = ResolveLogicalColumnStatMap(*inlj.children[0], catalog);
      if (inlj.join_type == JoinType::SEMI ||
          inlj.join_type == JoinType::ANTI) {
        return out;
      }
      auto inner_map = ResolveLogicalColumnStatMap(*inlj.children[1], catalog);
      if (inlj.join_type == JoinType::LEFT ||
          inlj.join_type == JoinType::FULL) {
        ClearLogicalPinnedConstants(&inner_map);
      }
      for (auto& [k, v] : inner_map) {
        out.emplace(k, std::move(v));
      }
      return out;
    }

    case LogicalPlanKind::INSERT:
    case LogicalPlanKind::UPDATE:
    case LogicalPlanKind::DELETE:
      return {};
  }

  return {};
}

CostEstimate CostModel::EstimateLogicalJoinStep(
    JoinType join_type, const CostEstimate& left_est,
    const CostEstimate& right_est, const BoundExpr* condition,
    const LogicalColumnStatMap& combined_sources, bool is_hash_join) {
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
          if (l_ref != nullptr && r_ref != nullptr &&
              l_ref->binding.IsValid() && r_ref->binding.IsValid() &&
              l_ref->binding != r_ref->binding) {
            const ColumnStatSource* l_src =
                FindLogicalStatSource(l_ref->binding, combined_sources);
            const ColumnStatSource* r_src =
                FindLogicalStatSource(r_ref->binding, combined_sources);
            total_sel *=
                EstimateEquiJoinPairSelectivity(l_src, r_src, l_rows, r_rows);
            continue;
          }
        }
      }

      total_sel *= EstimateLogicalSelectivity(c, combined_sources);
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
    step_cost = left_est.cost + right_est.cost + build_rows * 1.5 +
                probe_rows * 1.0 + out_rows * 0.2;
    // Build phase always blocks before the first probe output; build-outer
    // joins (`LEFT` when left=build, `RIGHT` when right=build, `FULL`) also
    // materialize probe outputs before emitting unmatched build rows.
    const bool build_outer =
        (join_type == JoinType::FULL) ||
        (join_type == JoinType::LEFT && left_is_build) ||
        (join_type == JoinType::RIGHT && !left_is_build);
    startup_cost = build_outer
                       ? step_cost
                       : (build_est.cost + build_rows * 1.5 +
                          probe_est.startup_cost);
  } else {
    step_cost = left_est.cost + right_est.cost + l_rows * r_rows * 0.5;
    const bool right_outer =
        (join_type == JoinType::RIGHT || join_type == JoinType::FULL);
    startup_cost =
        right_outer ? step_cost : (right_est.cost + left_est.startup_cost);
  }

  return CostEstimate{out_rows, step_cost, std::min(startup_cost, step_cost)};
}

std::optional<int64_t> CostModel::ExtractConstLimitValue(
    const BoundExpr* expr) noexcept {
  if (expr == nullptr || expr->kind != BoundExprKind::CONSTANT) {
    return std::nullopt;
  }

  const Value& v = static_cast<const BoundConstantExpr&>(*expr).value;
  if (v.IsNull()) {
    return std::nullopt;
  }

  if (v.Type().id == TypeId::INT8) {
    return std::max<int64_t>(0, v.GetInt8());
  }
  if (v.Type().id == TypeId::INT4) {
    return std::max<int64_t>(0, static_cast<int64_t>(v.GetInt4()));
  }
  return std::nullopt;
}

CostEstimate CostModel::EstimateSortCost(
    const CostEstimate& child_est) noexcept {
  const double rows = std::max(0.0, child_est.rows);
  const double sort_cost = rows * std::log2(std::max(2.0, rows)) * 0.5;
  const double total = child_est.cost + sort_cost;
  return CostEstimate{rows, total, total};
}

CostEstimate CostModel::EstimateTopNHeapCost(const CostEstimate& child_est,
                                             double fetch_rows) noexcept {
  const double rows = std::max(0.0, child_est.rows);
  const double k = std::max(1.0, fetch_rows);

  if (k < rows) {
    const double heap_cost = rows * std::log2(std::max(2.0, k)) * 0.35;
    const double total = child_est.cost + heap_cost;
    return CostEstimate{std::min(rows, k), total, total};
  }

  // When `K >= child_est.rows`, a bounded heap inspects every row and provides
  // no asymptotic reduction over a full sort.
  const CostEstimate sort_est = EstimateSortCost(child_est);
  return CostEstimate{std::min(rows, std::max(0.0, fetch_rows)), sort_est.cost,
                      sort_est.startup_cost};
}

CostEstimate CostModel::EstimateBoundedLimitCost(
    const CostEstimate& child_est, double fetch_rows) noexcept {
  const double rows = std::max(0.0, child_est.rows);
  const double child_startup =
      std::clamp(child_est.startup_cost, 0.0, std::max(0.0, child_est.cost));
  const double run_cost = std::max(0.0, child_est.cost - child_startup);
  const double clamped_fetch = std::min(rows, std::max(0.0, fetch_rows));
  const double fetch_frac =
      (rows > 0.0) ? std::clamp(clamped_fetch / rows, 0.0, 1.0) : 0.0;

  return CostEstimate{clamped_fetch, child_startup + run_cost * fetch_frac,
                      child_startup};
}

CostEstimate CostModel::EstimateMergeJoinCost(const CostEstimate& left_est,
                                              const CostEstimate& right_est,
                                              double out_rows) noexcept {
  const double l_rows = std::max(0.0, left_est.rows);
  const double r_rows = std::max(0.0, right_est.rows);
  const double clamped_out = std::max(0.0, out_rows);

  const double total_cost = left_est.cost + right_est.cost +
                            (l_rows + r_rows) * 0.6 + clamped_out * 0.25;
  const double startup_cost =
      std::max(0.0, left_est.startup_cost) +
      std::max(0.0, right_est.startup_cost);
  return CostEstimate{clamped_out, total_cost,
                      std::min(startup_cost, total_cost)};
}

}  // namespace rocksql
