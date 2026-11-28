// =============================================================================
// execution/expression_executor.cpp — Vectorized Expression Evaluation
// =============================================================================

#include "execution/expression_executor.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <regex>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

#include "catalog/pg_catalog_virtual.hpp"
#include "execution/pipeline.hpp"
#include "planner/planner.hpp"
#include "storage/key_codec.hpp"

namespace rocksql {
namespace {

// -----------------------------------------------------------------------------
// Compile-Time Fixed-Point Powers of 10 & 256-bit Numeric Arithmetic Helpers
// -----------------------------------------------------------------------------

constexpr std::array<UInt128, 39> BuildPow10Table() noexcept {
  std::array<UInt128, 39> table{};
  table[0] = UInt128{1};
  for (size_t i = 1; i < table.size(); ++i) {
    table[i] = table[i - 1] * UInt128{10};
  }
  return table;
}

inline constexpr std::array<UInt128, 39> kPow10 = BuildPow10Table();

// Unsigned 256-bit intermediate used to multiply two 128-bit NUMERIC operands
// (where `|a| * |b|` can reach `10^76 < 2^253`) and round back into `NUMERIC(38, s)`.
struct UInt256 {
  UInt128 hi = 0;
  UInt128 lo = 0;
};

constexpr UInt256 MulUInt128To256(UInt128 a, UInt128 b) noexcept {
  const uint64_t a0 = static_cast<uint64_t>(a);
  const uint64_t a1 = static_cast<uint64_t>(a >> 64);
  const uint64_t b0 = static_cast<uint64_t>(b);
  const uint64_t b1 = static_cast<uint64_t>(b >> 64);

  const UInt128 p00 = static_cast<UInt128>(a0) * b0;
  const UInt128 p01 = static_cast<UInt128>(a0) * b1;
  const UInt128 p10 = static_cast<UInt128>(a1) * b0;
  const UInt128 p11 = static_cast<UInt128>(a1) * b1;

  const UInt128 mid = (p00 >> 64) + static_cast<uint64_t>(p01) +
                      static_cast<uint64_t>(p10);
  const UInt128 lo = (mid << 64) | static_cast<uint64_t>(p00);
  const UInt128 hi = p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64);
  return UInt256{hi, lo};
}

// Divides 256-bit `num` by 128-bit `divisor`, returning false when `hi >= divisor`
// (meaning the quotient >= 2^128, which always exceeds `10^38` and overflows
// `NUMERIC(38, ...)`).
bool DivRem256By128(UInt256 num, UInt128 divisor, UInt128* out_q,
                     UInt128* out_rem) noexcept {
  if (num.hi >= divisor) {
    return false;
  }

  UInt128 rem = num.hi;
  UInt128 q = 0;
  for (int i = 127; i >= 0; --i) {
    const UInt128 bit = (num.lo >> i) & UInt128{1};
    const bool rem_msb = (rem >> 127) != 0;
    rem = (rem << 1) | bit;
    q <<= 1;
    if (rem_msb || rem >= divisor) {
      rem -= divisor;
      q |= UInt128{1};
    }
  }

  *out_q = q;
  *out_rem = rem;
  return true;
}

constexpr LogicalType NormalizeNumericSpec(LogicalType t) noexcept {
  if (t.id == TypeId::NUMERIC && t.precision == 0 && t.scale == 0) {
    return LogicalType::Numeric(LogicalType::kDefaultNumericPrecision,
                                LogicalType::kDefaultNumericScale);
  }
  return t;
}

constexpr void SplitSignedNumeric(Int128 val, bool* out_neg,
                                  UInt128* out_mag) noexcept {
  *out_neg = (val < 0);
  // Compute magnitude in unsigned 128-bit arithmetic to avoid UB on MIN_INT128.
  *out_mag = *out_neg ? (UInt128{0} - static_cast<UInt128>(val))
                      : static_cast<UInt128>(val);
}

constexpr Int128 JoinSignedNumeric(bool neg, UInt128 mag) noexcept {
  // Canonicalize signed zero (`-0`) to `0`.
  if (mag == 0) {
    return 0;
  }
  return neg ? -static_cast<Int128>(mag) : static_cast<Int128>(mag);
}

// -----------------------------------------------------------------------------
// PostgreSQL Comparison & Overflow Helpers (Aligned with Planner Constant Fold)
// -----------------------------------------------------------------------------

// Implements PostgreSQL's total ordering over IEEE-754 doubles:
//   -Inf < finite < +Inf < NaN, with -0.0 == +0.0 and NaN == NaN.
int CompareFloat8Pg(double a, double b) noexcept {
  const bool a_nan = std::isnan(a);
  const bool b_nan = std::isnan(b);
  if (a_nan && b_nan) {
    return 0;
  }
  if (a_nan) {
    return 1;
  }
  if (b_nan) {
    return -1;
  }
  if (a < b) {
    return -1;
  }
  if (a > b) {
    return 1;
  }
  return 0;
}

template <typename T>
bool ApplyComparison(BinaryOp op, const T& lhs, const T& rhs) noexcept {
  switch (op) {
    case BinaryOp::EQ:
      return lhs == rhs;
    case BinaryOp::NEQ:
      return lhs != rhs;
    case BinaryOp::LT:
      return lhs < rhs;
    case BinaryOp::LTE:
      return lhs <= rhs;
    case BinaryOp::GT:
      return lhs > rhs;
    case BinaryOp::GTE:
      return lhs >= rhs;
    case BinaryOp::ADD:
    case BinaryOp::SUB:
    case BinaryOp::MUL:
    case BinaryOp::DIV:
    case BinaryOp::MOD:
    case BinaryOp::CONCAT:
    case BinaryOp::LIKE:
    case BinaryOp::ILIKE:
    case BinaryOp::REGEX_MATCH:
    case BinaryOp::REGEX_NOT_MATCH:
    case BinaryOp::REGEX_IMATCH:
    case BinaryOp::REGEX_NOT_IMATCH:
    case BinaryOp::IS_DISTINCT_FROM:
    case BinaryOp::IS_NOT_DISTINCT_FROM:
      return false;
  }
  return false;
}

bool ApplyFloat8Comparison(BinaryOp op, double lhs, double rhs) noexcept {
  const int cmp = CompareFloat8Pg(lhs, rhs);
  switch (op) {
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
    case BinaryOp::ADD:
    case BinaryOp::SUB:
    case BinaryOp::MUL:
    case BinaryOp::DIV:
    case BinaryOp::MOD:
    case BinaryOp::CONCAT:
    case BinaryOp::LIKE:
    case BinaryOp::ILIKE:
    case BinaryOp::REGEX_MATCH:
    case BinaryOp::REGEX_NOT_MATCH:
    case BinaryOp::REGEX_IMATCH:
    case BinaryOp::REGEX_NOT_IMATCH:
    case BinaryOp::IS_DISTINCT_FROM:
    case BinaryOp::IS_NOT_DISTINCT_FROM:
      return false;
  }
  return false;
}

constexpr bool IsComparisonOp(BinaryOp op) noexcept {
  switch (op) {
    case BinaryOp::EQ:
    case BinaryOp::NEQ:
    case BinaryOp::LT:
    case BinaryOp::LTE:
    case BinaryOp::GT:
    case BinaryOp::GTE:
      return true;
    case BinaryOp::ADD:
    case BinaryOp::SUB:
    case BinaryOp::MUL:
    case BinaryOp::DIV:
    case BinaryOp::MOD:
    case BinaryOp::CONCAT:
    case BinaryOp::LIKE:
    case BinaryOp::ILIKE:
    case BinaryOp::REGEX_MATCH:
    case BinaryOp::REGEX_NOT_MATCH:
    case BinaryOp::REGEX_IMATCH:
    case BinaryOp::REGEX_NOT_IMATCH:
    case BinaryOp::IS_DISTINCT_FROM:
    case BinaryOp::IS_NOT_DISTINCT_FROM:
      return false;
  }
  return false;
}

constexpr bool IsDistinctOp(BinaryOp op) noexcept {
  return op == BinaryOp::IS_DISTINCT_FROM ||
         op == BinaryOp::IS_NOT_DISTINCT_FROM;
}

// -----------------------------------------------------------------------------
// LIKE / ILIKE Linear-Time Two-Pointer Wildcard Matcher & UTF-8 Helpers
// -----------------------------------------------------------------------------

constexpr char ToLowerAscii(char ch) noexcept {
  return (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch - 'A' + 'a') : ch;
}

constexpr char ToUpperAscii(char ch) noexcept {
  return (ch >= 'a' && ch <= 'z') ? static_cast<char>(ch - 'a' + 'A') : ch;
}

Status EvalTextRegex(BinaryOp op, std::string_view text,
                     std::string_view pattern_sv, bool* out_matched) {
  bool matched = false;
  try {
    std::regex::flag_type flags = std::regex::extended | std::regex::nosubs;
    if (op == BinaryOp::REGEX_IMATCH || op == BinaryOp::REGEX_NOT_IMATCH) {
      flags |= std::regex::icase;
    }
    std::regex pattern(pattern_sv.begin(), pattern_sv.end(), flags);
    matched = std::regex_search(text.begin(), text.end(), pattern);
  } catch (const std::regex_error& err) {
    return Status::Error(
        SqlState::INVALID_REGULAR_EXPRESSION,
        std::string("invalid regular expression: ") + err.what());
  }
  const bool negated =
      (op == BinaryOp::REGEX_NOT_MATCH || op == BinaryOp::REGEX_NOT_IMATCH);
  *out_matched = negated ? !matched : matched;
  return Status::Ok();
}

// Parses PostgreSQL text array representations (`{a,b,"c"}` or empty `{}`) as
// well as space-delimited `int2vector`/`oidvector` text (`1 2`). Sets
// `*out_braced = true` when enclosed in `{...}` (1-based SQL array semantics).
void ParsePgArrayText(std::string_view raw,
                      std::vector<std::optional<std::string>>* out,
                      bool* out_braced = nullptr) {
  out->clear();
  auto trim_ws = [](std::string_view sv) -> std::string_view {
    while (!sv.empty() &&
           (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\n' ||
            sv.front() == '\r')) {
      sv.remove_prefix(1);
    }
    while (!sv.empty() &&
           (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\n' ||
            sv.back() == '\r')) {
      sv.remove_suffix(1);
    }
    return sv;
  };

  std::string_view sv = trim_ws(raw);
  const bool braced = (sv.size() >= 2 && sv.front() == '{' && sv.back() == '}');
  if (out_braced != nullptr) {
    *out_braced = braced;
  }

  if (braced) {
    sv = trim_ws(sv.substr(1, sv.size() - 2));
    if (sv.empty()) {
      return;
    }

    size_t pos = 0;
    while (pos <= sv.size()) {
      while (pos < sv.size() && (sv[pos] == ' ' || sv[pos] == '\t')) {
        ++pos;
      }
      if (pos < sv.size() && sv[pos] == '"') {
        ++pos;
        std::string elem;
        while (pos < sv.size()) {
          if (sv[pos] == '\\' && pos + 1 < sv.size()) {
            elem.push_back(sv[pos + 1]);
            pos += 2;
          } else if (sv[pos] == '"') {
            if (pos + 1 < sv.size() && sv[pos + 1] == '"') {
              elem.push_back('"');
              pos += 2;
            } else {
              ++pos;
              break;
            }
          } else {
            elem.push_back(sv[pos++]);
          }
        }
        out->push_back(std::move(elem));
        while (pos < sv.size() && sv[pos] != ',') {
          ++pos;
        }
        if (pos < sv.size() && sv[pos] == ',') {
          ++pos;
          continue;
        }
        break;
      }

      const size_t comma = sv.find(',', pos);
      std::string_view token =
          (comma == std::string_view::npos) ? sv.substr(pos)
                                            : sv.substr(pos, comma - pos);
      token = trim_ws(token);
      const bool is_null =
          (token.size() == 4 && ToLowerAscii(token[0]) == 'n' &&
           ToLowerAscii(token[1]) == 'u' && ToLowerAscii(token[2]) == 'l' &&
           ToLowerAscii(token[3]) == 'l');
      if (is_null) {
        out->push_back(std::nullopt);
      } else {
        out->emplace_back(std::string(token));
      }
      if (comma == std::string_view::npos) {
        break;
      }
      pos = comma + 1;
    }
    return;
  }

  if (sv.empty()) {
    return;
  }

  // Space-delimited vector representation (`int2vector`, `oidvector`, etc.).
  size_t pos = 0;
  while (pos < sv.size()) {
    while (pos < sv.size() &&
           (sv[pos] == ' ' || sv[pos] == '\t' || sv[pos] == '\n' ||
            sv[pos] == '\r')) {
      ++pos;
    }
    if (pos >= sv.size()) {
      break;
    }
    const size_t start = pos;
    while (pos < sv.size() && sv[pos] != ' ' && sv[pos] != '\t' &&
           sv[pos] != '\n' && sv[pos] != '\r') {
      ++pos;
    }
    out->emplace_back(std::string(sv.substr(start, pos - start)));
  }
}

bool ParseArrayElementOp(std::string_view op_sym, BinaryOp* out_op) noexcept {
  if (op_sym == "=") {
    *out_op = BinaryOp::EQ;
    return true;
  }
  if (op_sym == "<>" || op_sym == "!=") {
    *out_op = BinaryOp::NEQ;
    return true;
  }
  if (op_sym == "<") {
    *out_op = BinaryOp::LT;
    return true;
  }
  if (op_sym == "<=") {
    *out_op = BinaryOp::LTE;
    return true;
  }
  if (op_sym == ">") {
    *out_op = BinaryOp::GT;
    return true;
  }
  if (op_sym == ">=") {
    *out_op = BinaryOp::GTE;
    return true;
  }
  if (op_sym == "~") {
    *out_op = BinaryOp::REGEX_MATCH;
    return true;
  }
  if (op_sym == "!~") {
    *out_op = BinaryOp::REGEX_NOT_MATCH;
    return true;
  }
  if (op_sym == "~*") {
    *out_op = BinaryOp::REGEX_IMATCH;
    return true;
  }
  if (op_sym == "!~*") {
    *out_op = BinaryOp::REGEX_NOT_IMATCH;
    return true;
  }
  return false;
}

Status CompareArrayScalarValues(BinaryOp op, const Value& lhs, const Value& rhs,
                                bool* out_bool) {
  if (lhs.Type().id == TypeId::TEXT &&
      (op == BinaryOp::REGEX_MATCH || op == BinaryOp::REGEX_NOT_MATCH ||
       op == BinaryOp::REGEX_IMATCH || op == BinaryOp::REGEX_NOT_IMATCH)) {
    return EvalTextRegex(op, lhs.GetText(), rhs.GetText(), out_bool);
  }
  if (!IsComparisonOp(op)) {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "operator unsupported in ANY/ALL array comparison");
  }
  switch (lhs.Type().id) {
    case TypeId::BOOLEAN:
      *out_bool = ApplyComparison(op, lhs.GetBool(), rhs.GetBool());
      return Status::Ok();
    case TypeId::INT4:
      *out_bool = ApplyComparison(op, lhs.GetInt4(), rhs.GetInt4());
      return Status::Ok();
    case TypeId::INT8:
      *out_bool = ApplyComparison(op, lhs.GetInt8(), rhs.GetInt8());
      return Status::Ok();
    case TypeId::FLOAT8:
      *out_bool = ApplyFloat8Comparison(op, lhs.GetFloat8(), rhs.GetFloat8());
      return Status::Ok();
    case TypeId::TEXT:
      *out_bool = ApplyComparison(op, lhs.GetText(), rhs.GetText());
      return Status::Ok();
    case TypeId::NUMERIC:
      *out_bool = ApplyComparison(op, lhs.GetNumeric(), rhs.GetNumeric());
      return Status::Ok();
    case TypeId::DATE:
      *out_bool = ApplyComparison(op, lhs.GetDate(), rhs.GetDate());
      return Status::Ok();
    case TypeId::TIMESTAMP:
      *out_bool = ApplyComparison(op, lhs.GetTimestamp(), rhs.GetTimestamp());
      return Status::Ok();
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      *out_bool = false;
      return Status::Ok();
  }
  return Status::Ok();
}

// Returns the byte length (1..4) of the UTF-8 character starting at `pos`,
// falling back safely to 1 byte on malformed/truncated byte sequences.
size_t Utf8CharLen(std::string_view sv, size_t pos) noexcept {
  if (pos >= sv.size()) {
    return 0;
  }
  const unsigned char b0 = static_cast<unsigned char>(sv[pos]);
  if ((b0 & 0x80u) == 0) {
    return 1;
  }
  if ((b0 & 0xE0u) == 0xC0u && pos + 1 < sv.size() &&
      (static_cast<unsigned char>(sv[pos + 1]) & 0xC0u) == 0x80u) {
    return 2;
  }
  if ((b0 & 0xF0u) == 0xE0u && pos + 2 < sv.size() &&
      (static_cast<unsigned char>(sv[pos + 1]) & 0xC0u) == 0x80u &&
      (static_cast<unsigned char>(sv[pos + 2]) & 0xC0u) == 0x80u) {
    return 3;
  }
  if ((b0 & 0xF8u) == 0xF0u && pos + 3 < sv.size() &&
      (static_cast<unsigned char>(sv[pos + 1]) & 0xC0u) == 0x80u &&
      (static_cast<unsigned char>(sv[pos + 2]) & 0xC0u) == 0x80u &&
      (static_cast<unsigned char>(sv[pos + 3]) & 0xC0u) == 0x80u) {
    return 4;
  }
  return 1;
}

bool CharsEqualLike(std::string_view a, std::string_view b,
                    bool case_insensitive) noexcept {
  if (a.size() != b.size()) {
    return false;
  }
  if (case_insensitive && a.size() == 1) {
    return ToLowerAscii(a[0]) == ToLowerAscii(b[0]);
  }
  return a == b;
}

// Iterative two-pointer wildcard matcher supporting `%` (0+ chars), `_` (1 UTF-8
// code point), and `\` literal escapes (e.g. `\%`, `\_`, `\\`).
// Tracking only the latest `%` backtrack anchor `(star_pi, star_ti)` prevents
// exponential regex backtracking on pathological patterns like `a%a%a%...%c`
// (worst-case O(|text| * |pattern|) time, O(1) extra space).
bool MatchLike(std::string_view text, std::string_view pattern,
               bool case_insensitive) noexcept {
  size_t ti = 0;
  size_t pi = 0;
  size_t star_pi = std::string_view::npos;
  size_t star_ti = 0;

  while (ti < text.size()) {
    if (pi < pattern.size() && pattern[pi] == '%') {
      // Collapse consecutive '%' wildcards and record the backtrack point just
      // after the '%' run so retries resume at the next concrete token.
      while (pi < pattern.size() && pattern[pi] == '%') {
        ++pi;
      }
      star_pi = pi;
      star_ti = ti;
      if (pi == pattern.size()) {
        return true;
      }
      continue;
    }

    if (pi < pattern.size() && pattern[pi] == '_') {
      ti += Utf8CharLen(text, ti);
      ++pi;
      continue;
    }

    if (pi < pattern.size()) {
      const bool escaped = (pattern[pi] == '\\' && pi + 1 < pattern.size());
      const size_t lit_pi = escaped ? (pi + 1) : pi;
      const size_t plen = Utf8CharLen(pattern, lit_pi);
      const size_t step_pi = (escaped ? 1 : 0) + plen;
      const size_t tlen = Utf8CharLen(text, ti);

      if (tlen == plen &&
          CharsEqualLike(text.substr(ti, tlen), pattern.substr(lit_pi, plen),
                         case_insensitive)) {
        ti += tlen;
        pi += step_pi;
        continue;
      }
    }

    // Mismatch or exhausted pattern while text remains: advance the most recent
    // '%' match by one UTF-8 character and retry.
    if (star_pi != std::string_view::npos) {
      star_ti += Utf8CharLen(text, star_ti);
      ti = star_ti;
      pi = star_pi;
      continue;
    }

    return false;
  }

  while (pi < pattern.size() && pattern[pi] == '%') {
    ++pi;
  }
  return pi == pattern.size();
}

// Evaluates a single non-NULL integer arithmetic (`+`, `-`, `*`, `/`, `%`) or
// comparison operation with full PostgreSQL overflow (`22003`) and division-by-
// zero (`22012`) guards.
template <typename IntT>
Status EvalIntBinaryScalar(BinaryOp op, IntT l, IntT r, bool* out_bool,
                           IntT* out_int) {
  const char* range_msg = std::is_same_v<IntT, int32_t>
                              ? "integer out of range"
                              : "bigint out of range";

  switch (op) {
    case BinaryOp::ADD: {
      IntT res = 0;
      if (__builtin_add_overflow(l, r, &res)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE, range_msg);
      }
      *out_int = res;
      return Status::Ok();
    }

    case BinaryOp::SUB: {
      IntT res = 0;
      if (__builtin_sub_overflow(l, r, &res)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE, range_msg);
      }
      *out_int = res;
      return Status::Ok();
    }

    case BinaryOp::MUL: {
      IntT res = 0;
      if (__builtin_mul_overflow(l, r, &res)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE, range_msg);
      }
      *out_int = res;
      return Status::Ok();
    }

    case BinaryOp::DIV: {
      if (r == 0) {
        return Status::Error(SqlState::DIVISION_BY_ZERO, "division by zero");
      }
      if (l == std::numeric_limits<IntT>::min() && r == -1) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE, range_msg);
      }
      *out_int = l / r;
      return Status::Ok();
    }

    case BinaryOp::MOD: {
      if (r == 0) {
        return Status::Error(SqlState::DIVISION_BY_ZERO, "division by zero");
      }
      // Two's complement `INT_MIN % -1` is UB in C++ hardware instructions,
      // while mathematically and in PostgreSQL the remainder is `0`.
      if (l == std::numeric_limits<IntT>::min() && r == -1) {
        *out_int = 0;
      } else {
        *out_int = l % r;
      }
      return Status::Ok();
    }

    case BinaryOp::EQ:
    case BinaryOp::NEQ:
    case BinaryOp::LT:
    case BinaryOp::LTE:
    case BinaryOp::GT:
    case BinaryOp::GTE:
      *out_bool = ApplyComparison(op, l, r);
      return Status::Ok();

    case BinaryOp::CONCAT:
    case BinaryOp::LIKE:
    case BinaryOp::ILIKE:
    case BinaryOp::REGEX_MATCH:
    case BinaryOp::REGEX_NOT_MATCH:
    case BinaryOp::REGEX_IMATCH:
    case BinaryOp::REGEX_NOT_IMATCH:
    case BinaryOp::IS_DISTINCT_FROM:
    case BinaryOp::IS_NOT_DISTINCT_FROM:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Unexpected non-integer BinaryOp on integer type");
  }

  return Status::Error(SqlState::INTERNAL_ERROR, "Unknown BinaryOp");
}

Status EvalFloatBinaryScalar(BinaryOp op, double l, double r, bool* out_bool,
                             double* out_float) {
  switch (op) {
    case BinaryOp::ADD: {
      const double res = l + r;
      if (std::isfinite(l) && std::isfinite(r) && !std::isfinite(res)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "value out of range: overflow");
      }
      *out_float = res;
      return Status::Ok();
    }

    case BinaryOp::SUB: {
      const double res = l - r;
      if (std::isfinite(l) && std::isfinite(r) && !std::isfinite(res)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "value out of range: overflow");
      }
      *out_float = res;
      return Status::Ok();
    }

    case BinaryOp::MUL: {
      const double res = l * r;
      if (std::isfinite(l) && std::isfinite(r) && !std::isfinite(res)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "value out of range: overflow");
      }
      *out_float = res;
      return Status::Ok();
    }

    case BinaryOp::DIV: {
      // IEEE-754 `r == 0.0` matches both +0.0 and -0.0, covering 1.0/0.0,
      // 1.0/-0.0, and 0.0/0.0 uniformly as PostgreSQL SQLSTATE 22012.
      if (r == 0.0) {
        return Status::Error(SqlState::DIVISION_BY_ZERO, "division by zero");
      }
      const double res = l / r;
      if (std::isfinite(l) && std::isfinite(r) && !std::isfinite(res)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "value out of range: overflow");
      }
      *out_float = res;
      return Status::Ok();
    }

    case BinaryOp::MOD:
      return Status::Error(SqlState::UNDEFINED_FUNCTION,
                           "operator does not exist: FLOAT8 % FLOAT8");

    case BinaryOp::EQ:
    case BinaryOp::NEQ:
    case BinaryOp::LT:
    case BinaryOp::LTE:
    case BinaryOp::GT:
    case BinaryOp::GTE:
      *out_bool = ApplyFloat8Comparison(op, l, r);
      return Status::Ok();

    case BinaryOp::CONCAT:
    case BinaryOp::LIKE:
    case BinaryOp::ILIKE:
    case BinaryOp::REGEX_MATCH:
    case BinaryOp::REGEX_NOT_MATCH:
    case BinaryOp::REGEX_IMATCH:
    case BinaryOp::REGEX_NOT_IMATCH:
    case BinaryOp::IS_DISTINCT_FROM:
    case BinaryOp::IS_NOT_DISTINCT_FROM:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Unexpected non-float BinaryOp on FLOAT8");
  }

  return Status::Error(SqlState::INTERNAL_ERROR, "Unknown BinaryOp");
}

// Evaluates exact fixed-point `NUMERIC(p, s)` arithmetic (`+`, `-`, `*`, `/`, `%`)
// and comparisons with checked overflow (`22003`) and division-by-zero (`22012`):
//   - `+` / `-`: operands are already scale-aligned to `out_type`. Addition and
//     subtraction run over unsigned `UInt128` magnitudes so intermediate sums up
//     to `2 * 10^38 < 2^128` never trigger signed `Int128` overflow UB before
//     checking `< 10^out_p`.
//   - `*`: computes the exact 256-bit unsigned product `|l| * |r|` (`<= 10^76`),
//     divides & rounds half away from zero if `s1 + s2 > out_s` (`> 38`), and
//     checks `< 10^out_p`.
//   - `/`: computes `(mag_l * 10^(out_s + s2 - s1)) / mag_r` via decimal
//     long-division with half-away-from-zero rounding (`2 * rem >= mag_r`).
//   - `%`: requires aligned scales (`s1 == s2 == out_s`) and computes `l % r`.
Status EvalNumericBinaryScalar(BinaryOp op, LogicalType lhs_type,
                               LogicalType rhs_type, LogicalType out_type,
                               Int128 l, Int128 r, bool* out_bool,
                               Int128* out_num) {
  lhs_type = NormalizeNumericSpec(lhs_type);
  rhs_type = NormalizeNumericSpec(rhs_type);
  out_type = NormalizeNumericSpec(out_type);

  if (IsComparisonOp(op)) {
    if (lhs_type != rhs_type) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "ExpressionExecutor: NUMERIC scale mismatch in comparison");
    }
    *out_bool = ApplyComparison(op, l, r);
    return Status::Ok();
  }

  if (op == BinaryOp::ADD || op == BinaryOp::SUB) {
    if (lhs_type != rhs_type || lhs_type != out_type) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "ExpressionExecutor: NUMERIC scale mismatch in +/-");
    }

    bool neg_l = false;
    bool neg_r = false;
    UInt128 mag_l = 0;
    UInt128 mag_r = 0;
    SplitSignedNumeric(l, &neg_l, &mag_l);
    SplitSignedNumeric(r, &neg_r, &mag_r);
    if (op == BinaryOp::SUB && mag_r != 0) {
      neg_r = !neg_r;
    }

    bool neg_out = false;
    UInt128 mag_out = 0;
    if (neg_l == neg_r) {
      mag_out = mag_l + mag_r;
      neg_out = neg_l;
    } else if (mag_l >= mag_r) {
      mag_out = mag_l - mag_r;
      neg_out = neg_l;
    } else {
      mag_out = mag_r - mag_l;
      neg_out = neg_r;
    }

    if (mag_out >= kPow10[out_type.precision]) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "numeric field overflow");
    }
    *out_num = JoinSignedNumeric(neg_out, mag_out);
    return Status::Ok();
  }

  if (op == BinaryOp::MUL) {
    bool neg_l = false;
    bool neg_r = false;
    UInt128 mag_l = 0;
    UInt128 mag_r = 0;
    SplitSignedNumeric(l, &neg_l, &mag_l);
    SplitSignedNumeric(r, &neg_r, &mag_r);

    const bool neg_out = (neg_l != neg_r);
    const UInt256 prod = MulUInt128To256(mag_l, mag_r);
    const uint32_t total_scale =
        static_cast<uint32_t>(lhs_type.scale) + rhs_type.scale;

    UInt128 mag_out = 0;
    if (total_scale <= out_type.scale) {
      // `out_s == min(38, s1 + s2)`, so `total_scale <= out_s` implies exact equality.
      if (prod.hi != 0 || prod.lo >= kPow10[out_type.precision]) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "numeric field overflow");
      }
      mag_out = prod.lo;
    } else {
      const uint32_t excess = total_scale - out_type.scale;
      const UInt128 divisor = kPow10[excess];
      UInt128 q = 0;
      UInt128 rem = 0;
      if (!DivRem256By128(prod, divisor, &q, &rem)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "numeric field overflow");
      }
      // Enforce precision BEFORE rounding (`q < 10^p <= 10^38 < 2^127`) so
      // `q == 2^128 - 1` can never wrap `UInt128` to 0 on `+ 1`, then re-check
      // after rounding to catch `10^p - 1` rounding up to `10^p`.
      if (q >= kPow10[out_type.precision]) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "numeric field overflow");
      }
      // Round half away from zero (`2 * rem >= 10^excess`; note divisor <= 10^38
      // < 2^127 so `2 * rem < 2^128` never overflows).
      if (UInt128{2} * rem >= divisor) {
        q += UInt128{1};
        if (q >= kPow10[out_type.precision]) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "numeric field overflow");
        }
      }
      mag_out = q;
    }

    *out_num = JoinSignedNumeric(neg_out, mag_out);
    return Status::Ok();
  }

  if (op == BinaryOp::DIV) {
    bool neg_l = false;
    bool neg_r = false;
    UInt128 mag_l = 0;
    UInt128 mag_r = 0;
    SplitSignedNumeric(l, &neg_l, &mag_l);
    SplitSignedNumeric(r, &neg_r, &mag_r);

    if (mag_r == 0) {
      return Status::Error(SqlState::DIVISION_BY_ZERO, "division by zero");
    }
    if (out_type.scale + rhs_type.scale < lhs_type.scale) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "ExpressionExecutor: invalid NUMERIC division scale");
    }

    const bool neg_out = (neg_l != neg_r);
    const uint32_t shift = static_cast<uint32_t>(out_type.scale) +
                           rhs_type.scale - lhs_type.scale;
    const UInt128 limit = kPow10[out_type.precision];
    const UInt128 pre_mul_limit = kPow10[out_type.precision - 1];

    UInt128 q = mag_l / mag_r;
    UInt128 rem = mag_l % mag_r;
    if (q >= limit) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "numeric field overflow");
    }

    for (uint32_t step = 0; step < shift; ++step) {
      if (q >= pre_mul_limit) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "numeric field overflow");
      }

      // Compute `digit = floor(10 * rem / mag_r)` and `rem_next = (10 * rem) % mag_r`
      // without 256-bit division using 4-bit restoring binary steps (`digit in 0..9`).
      const UInt256 ten_rem = MulUInt128To256(rem, UInt128{10});
      UInt128 r_hi = ten_rem.hi;
      UInt128 r_lo = ten_rem.lo;
      uint32_t digit = 0;
      for (int bit = 3; bit >= 0; --bit) {
        const UInt128 sub_hi = (bit == 0) ? UInt128{0} : (mag_r >> (128 - bit));
        const UInt128 sub_lo = mag_r << bit;
        if (r_hi > sub_hi || (r_hi == sub_hi && r_lo >= sub_lo)) {
          if (r_lo < sub_lo) {
            --r_hi;
          }
          r_lo -= sub_lo;
          r_hi -= sub_hi;
          digit |= (1u << bit);
        }
      }
      q = q * UInt128{10} + UInt128{digit};
      rem = r_lo;
    }

    // Loop invariant guarantees `q < limit <= 10^38 < 2^127` and `rem < mag_r
    // < 10^38 < 2^127`, so neither `2 * rem` nor `q + 1` can wrap `UInt128`.
    if (q >= limit) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "numeric field overflow");
    }
    if (UInt128{2} * rem >= mag_r) {
      q += UInt128{1};
      if (q >= limit) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "numeric field overflow");
      }
    }

    *out_num = JoinSignedNumeric(neg_out, q);
    return Status::Ok();
  }

  if (op == BinaryOp::MOD) {
    if (lhs_type != rhs_type || lhs_type != out_type) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "ExpressionExecutor: NUMERIC scale mismatch in modulo");
    }
    if (r == 0) {
      return Status::Error(SqlState::DIVISION_BY_ZERO, "division by zero");
    }
    *out_num = l % r;
    return Status::Ok();
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "ExpressionExecutor: unexpected BinaryOp on NUMERIC");
}

// Evaluates row `row_idx` of a binary expression once both inputs are known
// non-NULL, writing into `out` at `out_idx`.
Status EvalBinaryNonNullRow(BinaryOp op, const Vector& left_vec,
                            const Vector& right_vec, size_t row_idx,
                            Vector* out, size_t out_idx) {
  const TypeId l_tid = left_vec.type().id;
  const TypeId r_tid = right_vec.type().id;

  // Temporal DATE arithmetic allows mixed `(DATE, INT4)` / `(INT4, DATE)` plus
  // `(DATE, DATE)` subtraction returning `INT4`.
  if ((l_tid == TypeId::DATE && r_tid == TypeId::INT4) ||
      (l_tid == TypeId::INT4 && r_tid == TypeId::DATE)) {
    const int32_t d = (l_tid == TypeId::DATE) ? left_vec.GetDate(row_idx)
                                              : right_vec.GetDate(row_idx);
    const int32_t delta = (l_tid == TypeId::INT4) ? left_vec.GetInt4(row_idx)
                                                  : right_vec.GetInt4(row_idx);
    int32_t res = 0;
    if (op == BinaryOp::ADD) {
      if (__builtin_add_overflow(d, delta, &res)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "date out of range");
      }
      out->SetDate(out_idx, res);
      return Status::Ok();
    }
    if (op == BinaryOp::SUB && l_tid == TypeId::DATE) {
      if (__builtin_sub_overflow(d, delta, &res)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "date out of range");
      }
      out->SetDate(out_idx, res);
      return Status::Ok();
    }
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "invalid DATE/INT4 operator");
  }

  if (l_tid != r_tid) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ExpressionExecutor: binary operand type mismatch");
  }

  switch (l_tid) {
    case TypeId::INT4: {
      bool bool_res = false;
      int32_t int_res = 0;
      Status st = EvalIntBinaryScalar<int32_t>(
          op, left_vec.GetInt4(row_idx), right_vec.GetInt4(row_idx),
          &bool_res, &int_res);
      if (!st.ok()) {
        return st;
      }
      if (IsComparisonOp(op)) {
        out->SetBool(out_idx, bool_res);
      } else {
        out->SetInt4(out_idx, int_res);
      }
      return Status::Ok();
    }

    case TypeId::INT8: {
      bool bool_res = false;
      int64_t int_res = 0;
      Status st = EvalIntBinaryScalar<int64_t>(
          op, left_vec.GetInt8(row_idx), right_vec.GetInt8(row_idx),
          &bool_res, &int_res);
      if (!st.ok()) {
        return st;
      }
      if (IsComparisonOp(op)) {
        out->SetBool(out_idx, bool_res);
      } else {
        out->SetInt8(out_idx, int_res);
      }
      return Status::Ok();
    }

    case TypeId::FLOAT8: {
      bool bool_res = false;
      double float_res = 0.0;
      Status st = EvalFloatBinaryScalar(op, left_vec.GetFloat8(row_idx),
                                        right_vec.GetFloat8(row_idx),
                                        &bool_res, &float_res);
      if (!st.ok()) {
        return st;
      }
      if (IsComparisonOp(op)) {
        out->SetBool(out_idx, bool_res);
      } else {
        out->SetFloat8(out_idx, float_res);
      }
      return Status::Ok();
    }

    case TypeId::BOOLEAN: {
      if (!IsComparisonOp(op)) {
        return Status::Error(SqlState::UNDEFINED_FUNCTION,
                             "arithmetic operator invalid for BOOLEAN");
      }
      out->SetBool(out_idx, ApplyComparison(op, left_vec.GetBool(row_idx),
                                            right_vec.GetBool(row_idx)));
      return Status::Ok();
    }

    case TypeId::TEXT: {
      const std::string_view l_sv = left_vec.GetText(row_idx);
      const std::string_view r_sv = right_vec.GetText(row_idx);
      if (op == BinaryOp::CONCAT) {
        std::string joined;
        joined.reserve(l_sv.size() + r_sv.size());
        joined.append(l_sv);
        joined.append(r_sv);
        out->SetText(out_idx, joined);
        return Status::Ok();
      }
      if (op == BinaryOp::LIKE || op == BinaryOp::ILIKE) {
        out->SetBool(out_idx,
                     MatchLike(l_sv, r_sv, /*case_insensitive=*/op == BinaryOp::ILIKE));
        return Status::Ok();
      }
      if (op == BinaryOp::REGEX_MATCH || op == BinaryOp::REGEX_NOT_MATCH ||
          op == BinaryOp::REGEX_IMATCH || op == BinaryOp::REGEX_NOT_IMATCH) {
        bool matched = false;
        Status st = EvalTextRegex(op, l_sv, r_sv, &matched);
        if (!st.ok()) {
          return st;
        }
        out->SetBool(out_idx, matched);
        return Status::Ok();
      }
      if (!IsComparisonOp(op)) {
        return Status::Error(SqlState::UNDEFINED_FUNCTION,
                             "arithmetic operator invalid for TEXT");
      }
      out->SetBool(out_idx, ApplyComparison(op, l_sv, r_sv));
      return Status::Ok();
    }

    case TypeId::NUMERIC: {
      bool bool_res = false;
      Int128 num_res = 0;
      Status st = EvalNumericBinaryScalar(
          op, left_vec.type(), right_vec.type(), out->type(),
          left_vec.GetNumeric(row_idx), right_vec.GetNumeric(row_idx),
          &bool_res, &num_res);
      if (!st.ok()) {
        return st;
      }
      if (IsComparisonOp(op)) {
        out->SetBool(out_idx, bool_res);
      } else {
        out->SetNumeric(out_idx, num_res);
      }
      return Status::Ok();
    }

    case TypeId::DATE: {
      const int32_t l_d = left_vec.GetDate(row_idx);
      const int32_t r_d = right_vec.GetDate(row_idx);
      if (op == BinaryOp::SUB) {
        int32_t diff = 0;
        if (__builtin_sub_overflow(l_d, r_d, &diff)) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "integer out of range");
        }
        out->SetInt4(out_idx, diff);
        return Status::Ok();
      }
      if (!IsComparisonOp(op)) {
        return Status::Error(SqlState::UNDEFINED_FUNCTION,
                             "arithmetic operator invalid for DATE");
      }
      out->SetBool(out_idx, ApplyComparison(op, l_d, r_d));
      return Status::Ok();
    }

    case TypeId::TIMESTAMP: {
      if (!IsComparisonOp(op)) {
        return Status::Error(SqlState::UNDEFINED_FUNCTION,
                             "arithmetic operator invalid for TIMESTAMP");
      }
      out->SetBool(out_idx,
                   ApplyComparison(op, left_vec.GetTimestamp(row_idx),
                                   right_vec.GetTimestamp(row_idx)));
      return Status::Ok();
    }

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Unexpected SQL_NULL/INVALID in non-NULL path");
  }

  return Status::Error(SqlState::INTERNAL_ERROR, "Unknown operand TypeId");
}

// Evaluates NULL-safe `IS DISTINCT FROM` / `IS NOT DISTINCT FROM` on `row_idx`,
// always returning a non-NULL boolean (`NULL` vs `NULL` is NOT distinct; `NULL`
// vs non-NULL is distinct; non-NULL `FLOAT8` uses PG equality `-0.0 == +0.0`
// and `NaN == NaN`).
Status EvalDistinctRow(bool want_distinct, const Vector& left_vec,
                       const Vector& right_vec, size_t row_idx,
                       bool* out_bool) {
  const bool l_null = left_vec.IsNull(row_idx);
  const bool r_null = right_vec.IsNull(row_idx);
  if (l_null && r_null) {
    *out_bool = !want_distinct;
    return Status::Ok();
  }
  if (l_null != r_null) {
    *out_bool = want_distinct;
    return Status::Ok();
  }

  if (left_vec.type() != right_vec.type()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ExpressionExecutor: IS DISTINCT FROM operand type mismatch");
  }

  bool eq = false;
  switch (left_vec.type().id) {
    case TypeId::BOOLEAN:
      eq = left_vec.GetBool(row_idx) == right_vec.GetBool(row_idx);
      break;
    case TypeId::INT4:
      eq = left_vec.GetInt4(row_idx) == right_vec.GetInt4(row_idx);
      break;
    case TypeId::INT8:
      eq = left_vec.GetInt8(row_idx) == right_vec.GetInt8(row_idx);
      break;
    case TypeId::FLOAT8:
      eq = ApplyFloat8Comparison(BinaryOp::EQ, left_vec.GetFloat8(row_idx),
                                 right_vec.GetFloat8(row_idx));
      break;
    case TypeId::TEXT:
      eq = left_vec.GetText(row_idx) == right_vec.GetText(row_idx);
      break;
    case TypeId::NUMERIC:
      eq = left_vec.GetNumeric(row_idx) == right_vec.GetNumeric(row_idx);
      break;
    case TypeId::DATE:
      eq = left_vec.GetDate(row_idx) == right_vec.GetDate(row_idx);
      break;
    case TypeId::TIMESTAMP:
      eq = left_vec.GetTimestamp(row_idx) == right_vec.GetTimestamp(row_idx);
      break;
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Unexpected SQL_NULL/INVALID in non-NULL distinct");
  }

  *out_bool = want_distinct ? !eq : eq;
  return Status::Ok();
}

// Copies a single logical slot `src[src_idx]` into `dst[dst_idx]`, deep-copying
// `TEXT` bytes into `dst`'s own `StringHeap` so temporary branch vectors can be
// freed safely right after scattering.
void CopyVectorElement(const Vector& src, size_t src_idx, Vector* dst,
                       size_t dst_idx) {
  if (src.IsNull(src_idx)) {
    dst->SetNull(dst_idx);
    return;
  }

  switch (dst->type().id) {
    case TypeId::BOOLEAN:
      dst->SetBool(dst_idx, src.GetBool(src_idx));
      return;
    case TypeId::INT4:
      dst->SetInt4(dst_idx, src.GetInt4(src_idx));
      return;
    case TypeId::INT8:
      dst->SetInt8(dst_idx, src.GetInt8(src_idx));
      return;
    case TypeId::FLOAT8:
      dst->SetFloat8(dst_idx, src.GetFloat8(src_idx));
      return;
    case TypeId::TEXT:
      dst->SetText(dst_idx, src.GetText(src_idx));
      return;
    case TypeId::NUMERIC:
      dst->SetNumeric(dst_idx, src.GetNumeric(src_idx));
      return;
    case TypeId::DATE:
      dst->SetDate(dst_idx, src.GetDate(src_idx));
      return;
    case TypeId::TIMESTAMP:
      dst->SetTimestamp(dst_idx, src.GetTimestamp(src_idx));
      return;
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      dst->SetNull(dst_idx);
      return;
  }
}

// -----------------------------------------------------------------------------
// Per-Node Expression Evaluators
// -----------------------------------------------------------------------------

Status EvalUnary(const BoundUnaryExpr& unary, const DataChunk& chunk,
                 Vector* out, const ExecContext* ctx) {
  if (unary.arg == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "BoundUnaryExpr missing operand");
  }

  const size_t count = chunk.size();
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  Vector arg_vec(unary.arg->return_type, count);
  Status st = ExpressionExecutor::Evaluate(*unary.arg, chunk, &arg_vec, ctx);
  if (!st.ok()) {
    return st;
  }

  auto eval_row = [&](size_t in_idx, Vector* dst, size_t out_idx) -> Status {
    if (arg_vec.IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }

    if (unary.op == UnaryOp::PLUS) {
      switch (unary.return_type.id) {
        case TypeId::INT4:
          dst->SetInt4(out_idx, arg_vec.GetInt4(in_idx));
          return Status::Ok();
        case TypeId::INT8:
          dst->SetInt8(out_idx, arg_vec.GetInt8(in_idx));
          return Status::Ok();
        case TypeId::FLOAT8:
          dst->SetFloat8(out_idx, arg_vec.GetFloat8(in_idx));
          return Status::Ok();
        case TypeId::NUMERIC:
          dst->SetNumeric(out_idx, arg_vec.GetNumeric(in_idx));
          return Status::Ok();
        case TypeId::BOOLEAN:
        case TypeId::TEXT:
        case TypeId::DATE:
        case TypeId::TIMESTAMP:
        case TypeId::SQL_NULL:
        case TypeId::INVALID:
          return Status::Error(SqlState::UNDEFINED_FUNCTION,
                               "unary '+' requires numeric type");
      }
      return Status::Error(SqlState::UNDEFINED_FUNCTION,
                           "unary '+' requires numeric type");
    }

    switch (unary.return_type.id) {
      case TypeId::INT4: {
        const int32_t v = arg_vec.GetInt4(in_idx);
        if (v == std::numeric_limits<int32_t>::min()) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "integer out of range");
        }
        dst->SetInt4(out_idx, -v);
        return Status::Ok();
      }
      case TypeId::INT8: {
        const int64_t v = arg_vec.GetInt8(in_idx);
        if (v == std::numeric_limits<int64_t>::min()) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "bigint out of range");
        }
        dst->SetInt8(out_idx, -v);
        return Status::Ok();
      }
      case TypeId::FLOAT8:
        dst->SetFloat8(out_idx, -arg_vec.GetFloat8(in_idx));
        return Status::Ok();
      case TypeId::NUMERIC: {
        // Valid NUMERIC(p, s) satisfies |scaled| < 10^38 < 2^127 - 1, so -v
        // cannot overflow Int128; guard kMinInt128 defensively anyway.
        constexpr Int128 kMinInt128 = static_cast<Int128>(UInt128{1} << 127);
        const Int128 v = arg_vec.GetNumeric(in_idx);
        if (v == kMinInt128) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "numeric out of range");
        }
        dst->SetNumeric(out_idx, -v);
        return Status::Ok();
      }
      case TypeId::BOOLEAN:
      case TypeId::TEXT:
      case TypeId::DATE:
      case TypeId::TIMESTAMP:
      case TypeId::SQL_NULL:
      case TypeId::INVALID:
        return Status::Error(SqlState::UNDEFINED_FUNCTION,
                             "unary '-' requires numeric type");
    }
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "unary '-' requires numeric type");
  };

  if (arg_vec.vector_type() == VectorType::CONSTANT) {
    Vector tmp(out->type(), 1);
    st = eval_row(0, &tmp, 0);
    if (!st.ok()) {
      return st;
    }
    out->SetConstant(tmp.GetValue(0));
    return Status::Ok();
  }

  out->Reset(count);
  for (size_t i = 0; i < count; ++i) {
    st = eval_row(i, out, i);
    if (!st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

Status EvalBinary(const BoundBinaryExpr& bin, const DataChunk& chunk,
                  Vector* out, const ExecContext* ctx) {
  if (bin.left == nullptr || bin.right == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "BoundBinaryExpr missing operand");
  }

  const size_t count = chunk.size();
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  Vector left_vec(bin.left->return_type, count);
  Status st = ExpressionExecutor::Evaluate(*bin.left, chunk, &left_vec, ctx);
  if (!st.ok()) {
    return st;
  }

  Vector right_vec(bin.right->return_type, count);
  st = ExpressionExecutor::Evaluate(*bin.right, chunk, &right_vec, ctx);
  if (!st.ok()) {
    return st;
  }

  // Constant fast-path: compute row 0 once and emit a `CONSTANT` vector.
  if (left_vec.vector_type() == VectorType::CONSTANT &&
      right_vec.vector_type() == VectorType::CONSTANT) {
    if (IsDistinctOp(bin.op)) {
      bool distinct_res = false;
      st = EvalDistinctRow(bin.op == BinaryOp::IS_DISTINCT_FROM, left_vec,
                           right_vec, 0, &distinct_res);
      if (!st.ok()) {
        return st;
      }
      out->SetConstant(Value::MakeBool(distinct_res));
      return Status::Ok();
    }

    if (left_vec.IsNull(0) || right_vec.IsNull(0)) {
      out->SetConstant(Value::Null(out->type()));
      return Status::Ok();
    }

    Vector tmp(out->type(), 1);
    st = EvalBinaryNonNullRow(bin.op, left_vec, right_vec, 0, &tmp, 0);
    if (!st.ok()) {
      return st;
    }
    out->SetConstant(tmp.GetValue(0));
    return Status::Ok();
  }

  out->Reset(count);
  if (IsDistinctOp(bin.op)) {
    const bool want_distinct = (bin.op == BinaryOp::IS_DISTINCT_FROM);
    for (size_t i = 0; i < count; ++i) {
      bool distinct_res = false;
      st = EvalDistinctRow(want_distinct, left_vec, right_vec, i,
                           &distinct_res);
      if (!st.ok()) {
        return st;
      }
      out->SetBool(i, distinct_res);
    }
    return Status::Ok();
  }

  for (size_t i = 0; i < count; ++i) {
    // Check NULL propagation before arithmetic so e.g. `1 / NULL -> NULL`
    // never triggers division by zero.
    if (left_vec.IsNull(i) || right_vec.IsNull(i)) {
      out->SetNull(i);
      continue;
    }

    st = EvalBinaryNonNullRow(bin.op, left_vec, right_vec, i, out, i);
    if (!st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

Status EvalBool(const BoundBoolExpr& bool_expr, const DataChunk& chunk,
                Vector* out, const ExecContext* ctx) {
  const size_t count = chunk.size();
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  if (bool_expr.op == BoolOp::NOT) {
    if (bool_expr.args.size() != 1 || bool_expr.args[0] == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "BoundBoolExpr(NOT) expects exactly 1 operand");
    }

    Vector arg_vec(bool_expr.args[0]->return_type, count);
    Status st = ExpressionExecutor::Evaluate(*bool_expr.args[0], chunk,
                                             &arg_vec, ctx);
    if (!st.ok()) {
      return st;
    }

    if (arg_vec.vector_type() == VectorType::CONSTANT) {
      if (arg_vec.IsNull(0)) {
        out->SetConstant(Value::Null(TypeId::BOOLEAN));
      } else {
        out->SetConstant(Value::MakeBool(!arg_vec.GetBool(0)));
      }
      return Status::Ok();
    }

    out->Reset(count);
    for (size_t i = 0; i < count; ++i) {
      if (arg_vec.IsNull(i)) {
        out->SetNull(i);
      } else {
        out->SetBool(i, !arg_vec.GetBool(i));
      }
    }
    return Status::Ok();
  }

  // N-ary `AND` and `OR` using SQL three-valued logic with lazy active-row
  // slicing (`DICTIONARY` wrap on a shallow `DataChunk` copy):
  //   - For `AND`: `FALSE` finalizes a row immediately (`FALSE AND NULL = FALSE`
  //     and short-circuits later operands like `1 / 0`); `TRUE` and `NULL`
  //     remain active because a subsequent `FALSE` flips `NULL` to `FALSE`.
  //   - For `OR`: `TRUE` finalizes a row immediately (`TRUE OR NULL = TRUE`);
  //     `FALSE` and `NULL` remain active because a subsequent `TRUE` flips
  //     `NULL` to `TRUE`.
  const bool is_and = (bool_expr.op == BoolOp::AND);
  if (bool_expr.args.empty()) {
    out->SetConstant(Value::MakeBool(is_and));
    return Status::Ok();
  }
  if (bool_expr.args.size() == 1) {
    if (bool_expr.args[0] == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "BoundBoolExpr missing operand");
    }
    return ExpressionExecutor::Evaluate(*bool_expr.args[0], chunk, out, ctx);
  }

  out->Reset(count);
  uint8_t* out_data = out->GetData<uint8_t>();
  const uint8_t identity_val = is_and ? 1 : 0;
  for (size_t i = 0; i < count; ++i) {
    out_data[i] = identity_val;
  }

  SelectionVector active_sel;
  std::vector<uint32_t> next_active;
  next_active.reserve(count);

  DataChunk working_chunk;
  const DataChunk* cur_chunk = &chunk;
  bool using_selection = false;

  for (size_t arg_idx = 0; arg_idx < bool_expr.args.size(); ++arg_idx) {
    const auto& arg_ptr = bool_expr.args[arg_idx];
    if (arg_ptr == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "BoundBoolExpr missing operand");
    }

    const size_t cur_count = cur_chunk->size();
    Vector arg_vec(arg_ptr->return_type, cur_count);
    Status st =
        ExpressionExecutor::Evaluate(*arg_ptr, *cur_chunk, &arg_vec, ctx);
    if (!st.ok()) {
      return st;
    }

    next_active.clear();
    for (size_t j = 0; j < cur_count; ++j) {
      const uint32_t orig_i =
          using_selection ? active_sel.get_index(j) : static_cast<uint32_t>(j);

      if (arg_vec.IsNull(j)) {
        // Definitive absorbing values were already retired on prior iterations,
        // so `out[orig_i]` is currently either `identity_val` or `NULL`; in
        // both cases combining with `NULL` yields `NULL`.
        out->SetNull(orig_i);
        next_active.push_back(orig_i);
        continue;
      }

      const bool val = arg_vec.GetBool(j);
      if ((is_and && !val) || (!is_and && val)) {
        // Absorbing value (`FALSE` for `AND`, `TRUE` for `OR`): finalize row
        // and retire it from `next_active` so subsequent args skip it.
        out->SetBool(orig_i, val);
      } else {
        // Identity value (`TRUE` for `AND`, `FALSE` for `OR`): preserve
        // existing `out[orig_i]` (`identity_val` or `NULL`) and keep active.
        next_active.push_back(orig_i);
      }
    }

    if (next_active.empty()) {
      break;
    }

    if (arg_idx + 1 < bool_expr.args.size() &&
        next_active.size() < cur_count) {
      active_sel.indices.swap(next_active);
      working_chunk = chunk;
      working_chunk.Slice(active_sel, active_sel.size());
      cur_chunk = &working_chunk;
      using_selection = true;
    }
  }

  return Status::Ok();
}

Status EvalNullTest(const BoundNullTestExpr& nt, const DataChunk& chunk,
                    Vector* out, const ExecContext* ctx) {
  if (nt.arg == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "BoundNullTestExpr missing operand");
  }

  const size_t count = chunk.size();
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  Vector arg_vec(nt.arg->return_type, count);
  Status st = ExpressionExecutor::Evaluate(*nt.arg, chunk, &arg_vec, ctx);
  if (!st.ok()) {
    return st;
  }

  const bool want_null = (nt.op == NullTestOp::IS_NULL);

  if (arg_vec.vector_type() == VectorType::CONSTANT) {
    const bool is_null = arg_vec.IsNull(0);
    out->SetConstant(Value::MakeBool(want_null ? is_null : !is_null));
    return Status::Ok();
  }

  // Fast-path when `arg_vec` is typed and its ValidityMask guarantees no NULLs.
  if (arg_vec.type().id != TypeId::SQL_NULL && arg_vec.validity().AllValid()) {
    out->SetConstant(Value::MakeBool(!want_null));
    return Status::Ok();
  }

  out->Reset(count);
  for (size_t i = 0; i < count; ++i) {
    const bool is_null = arg_vec.IsNull(i);
    out->SetBool(i, want_null ? is_null : !is_null);
  }
  return Status::Ok();
}

Status EvalCast(const BoundCastExpr& cast, const DataChunk& chunk,
                Vector* out, const ExecContext* ctx) {
  if (cast.arg == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "BoundCastExpr missing operand");
  }

  const size_t count = chunk.size();
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  Vector arg_vec(cast.arg->return_type, count);
  Status st = ExpressionExecutor::Evaluate(*cast.arg, chunk, &arg_vec, ctx);
  if (!st.ok()) {
    return st;
  }

  if (arg_vec.type() == cast.return_type) {
    out->Reference(arg_vec);
    return Status::Ok();
  }

  if (arg_vec.vector_type() == VectorType::CONSTANT) {
    auto res = arg_vec.GetValue(0).CastTo(cast.return_type);
    if (!res.ok()) {
      return res.status();
    }
    out->SetConstant(res.value());
    return Status::Ok();
  }

  out->Reset(count);
  for (size_t i = 0; i < count; ++i) {
    if (arg_vec.IsNull(i)) {
      out->SetNull(i);
      continue;
    }

    auto res = arg_vec.GetValue(i).CastTo(cast.return_type);
    if (!res.ok()) {
      return res.status();
    }
    out->SetValue(i, res.value());
  }
  return Status::Ok();
}

// Evaluates `CASE WHEN c_0 THEN r_0 ... [ELSE e] END` with strict per-row
// short-circuiting via `SelectionVector` + `DataChunk::Slice`:
//   - Each `WHEN` condition runs ONLY on still-undecided rows.
//   - Each `THEN` expression runs ONLY on rows where its `WHEN` evaluated to
//     non-NULL `TRUE` (so untaken branches like `CASE WHEN x = 0 THEN 0 ELSE
//     10 / x END` never trigger 22012 on rows where `x = 0`).
//   - `ELSE` runs ONLY on rows left undecided after all `WHEN`s (defaulting to
//     `NULL` when `else_expr == nullptr`).
Status EvalCase(const BoundCaseExpr& cs, const DataChunk& chunk, Vector* out,
                const ExecContext* ctx) {
  const size_t count = chunk.size();
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  out->Reset(count);

  SelectionVector remaining_sel;
  std::vector<uint32_t> next_remaining;
  std::vector<uint32_t> matched_orig;
  next_remaining.reserve(count);
  matched_orig.reserve(count);

  DataChunk working_chunk;
  const DataChunk* cur_chunk = &chunk;
  bool using_selection = false;
  bool all_decided = false;

  for (const BoundCaseWhen& w : cs.whens) {
    if (w.cond == nullptr || w.result == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "BoundCaseExpr missing condition or result");
    }

    const size_t cur_count = cur_chunk->size();
    Vector cond_vec(w.cond->return_type, cur_count);
    Status st =
        ExpressionExecutor::Evaluate(*w.cond, *cur_chunk, &cond_vec, ctx);
    if (!st.ok()) {
      return st;
    }

    matched_orig.clear();
    next_remaining.clear();
    for (size_t j = 0; j < cur_count; ++j) {
      const uint32_t orig_i = using_selection ? remaining_sel.get_index(j)
                                              : static_cast<uint32_t>(j);
      if (!cond_vec.IsNull(j) && cond_vec.GetBool(j)) {
        matched_orig.push_back(orig_i);
      } else {
        next_remaining.push_back(orig_i);
      }
    }

    if (!matched_orig.empty()) {
      if (matched_orig.size() == count) {
        Vector res_vec(cs.return_type, count);
        st = ExpressionExecutor::Evaluate(*w.result, chunk, &res_vec, ctx);
        if (!st.ok()) {
          return st;
        }
        for (size_t k = 0; k < count; ++k) {
          CopyVectorElement(res_vec, k, out, k);
        }
      } else {
        SelectionVector match_sel;
        match_sel.indices = matched_orig;
        DataChunk match_chunk = chunk;
        match_chunk.Slice(match_sel, match_sel.size());

        Vector res_vec(cs.return_type, match_sel.size());
        st = ExpressionExecutor::Evaluate(*w.result, match_chunk, &res_vec,
                                          ctx);
        if (!st.ok()) {
          return st;
        }
        for (size_t k = 0; k < matched_orig.size(); ++k) {
          CopyVectorElement(res_vec, k, out, matched_orig[k]);
        }
      }
    }

    if (next_remaining.empty()) {
      all_decided = true;
      break;
    }

    if (next_remaining.size() < cur_count) {
      remaining_sel.indices.swap(next_remaining);
      working_chunk = chunk;
      working_chunk.Slice(remaining_sel, remaining_sel.size());
      cur_chunk = &working_chunk;
      using_selection = true;
    }
  }

  if (all_decided) {
    return Status::Ok();
  }

  const size_t rem_count = cur_chunk->size();
  if (cs.else_expr == nullptr) {
    for (size_t j = 0; j < rem_count; ++j) {
      const uint32_t orig_i = using_selection ? remaining_sel.get_index(j)
                                              : static_cast<uint32_t>(j);
      out->SetNull(orig_i);
    }
    return Status::Ok();
  }

  Vector else_vec(cs.return_type, rem_count);
  Status st = ExpressionExecutor::Evaluate(*cs.else_expr, *cur_chunk,
                                           &else_vec, ctx);
  if (!st.ok()) {
    return st;
  }

  for (size_t j = 0; j < rem_count; ++j) {
    const uint32_t orig_i = using_selection ? remaining_sel.get_index(j)
                                            : static_cast<uint32_t>(j);
    CopyVectorElement(else_vec, j, out, orig_i);
  }
  return Status::Ok();
}

// Evaluates `COALESCE(arg0, arg1, ...)` with per-row short-circuiting so
// remaining arguments are never evaluated on rows that already yielded non-NULL.
Status EvalCoalesce(const BoundCoalesceExpr& co, const DataChunk& chunk,
                    Vector* out, const ExecContext* ctx) {
  const size_t count = chunk.size();
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  out->Reset(count);

  SelectionVector remaining_sel;
  std::vector<uint32_t> next_remaining;
  next_remaining.reserve(count);

  DataChunk working_chunk;
  const DataChunk* cur_chunk = &chunk;
  bool using_selection = false;

  for (size_t arg_idx = 0; arg_idx < co.args.size(); ++arg_idx) {
    const auto& arg_ptr = co.args[arg_idx];
    if (arg_ptr == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "BoundCoalesceExpr missing argument");
    }

    const size_t cur_count = cur_chunk->size();
    Vector arg_vec(co.return_type, cur_count);
    Status st =
        ExpressionExecutor::Evaluate(*arg_ptr, *cur_chunk, &arg_vec, ctx);
    if (!st.ok()) {
      return st;
    }

    next_remaining.clear();
    for (size_t j = 0; j < cur_count; ++j) {
      const uint32_t orig_i = using_selection ? remaining_sel.get_index(j)
                                              : static_cast<uint32_t>(j);
      if (arg_vec.IsNull(j)) {
        next_remaining.push_back(orig_i);
      } else {
        CopyVectorElement(arg_vec, j, out, orig_i);
      }
    }

    if (next_remaining.empty()) {
      break;
    }

    if (arg_idx + 1 < co.args.size() && next_remaining.size() < cur_count) {
      remaining_sel.indices.swap(next_remaining);
      working_chunk = chunk;
      working_chunk.Slice(remaining_sel, remaining_sel.size());
      cur_chunk = &working_chunk;
      using_selection = true;
    }
  }

  for (uint32_t orig_i : next_remaining) {
    out->SetNull(orig_i);
  }
  return Status::Ok();
}

// Evaluates scalar built-in functions (`ABS`, `LOWER`, `UPPER`, `LENGTH`, and
// PostgreSQL `pg_catalog` metadata / session functions).
Status EvalScalarFunc(const BoundScalarFuncExpr& sf, const DataChunk& chunk,
                      Vector* out, const ExecContext* ctx) {
  size_t min_args = 0;
  size_t max_args = 0;
  switch (sf.func) {
    case ScalarFuncKind::CURRENT_SCHEMA:
    case ScalarFuncKind::CURRENT_DATABASE:
    case ScalarFuncKind::VERSION:
      min_args = 0;
      max_args = 0;
      break;
    case ScalarFuncKind::ABS:
    case ScalarFuncKind::LOWER:
    case ScalarFuncKind::UPPER:
    case ScalarFuncKind::LENGTH:
    case ScalarFuncKind::PG_GET_USERBYID:
    case ScalarFuncKind::PG_TABLE_IS_VISIBLE:
    case ScalarFuncKind::PG_PARTITION_ANCESTORS:
    case ScalarFuncKind::PG_GET_STATISTICSOBJDEF_COLUMNS:
    case ScalarFuncKind::PG_RELATION_IS_PUBLISHABLE:
      min_args = 1;
      max_args = 1;
      break;
    case ScalarFuncKind::FORMAT_TYPE:
    case ScalarFuncKind::ARRAY_UPPER:
    case ScalarFuncKind::ARRAY_SUBSCRIPT:
      min_args = 2;
      max_args = 2;
      break;
    case ScalarFuncKind::PG_GET_EXPR:
    case ScalarFuncKind::ARRAY_TO_STRING:
      min_args = 2;
      max_args = 3;
      break;
    case ScalarFuncKind::PG_GET_INDEXDEF:
      min_args = 1;
      max_args = 3;
      break;
    case ScalarFuncKind::PG_GET_CONSTRAINTDEF:
      min_args = 1;
      max_args = 2;
      break;
    case ScalarFuncKind::ARRAY_OP_ANY:
    case ScalarFuncKind::ARRAY_OP_ALL:
      min_args = 3;
      max_args = 3;
      break;
  }

  if (sf.args.size() < min_args || sf.args.size() > max_args) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "BoundScalarFuncExpr argument count mismatch");
  }

  const size_t count = chunk.size();
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  std::vector<Vector> arg_vecs;
  arg_vecs.reserve(sf.args.size());
  bool all_const = true;
  for (const auto& arg_expr : sf.args) {
    if (arg_expr == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "BoundScalarFuncExpr encountered null argument");
    }
    arg_vecs.emplace_back(arg_expr->return_type, count);
    Status st = ExpressionExecutor::Evaluate(*arg_expr, chunk, &arg_vecs.back(),
                                             ctx);
    if (!st.ok()) {
      return st;
    }
    all_const &= (arg_vecs.back().vector_type() == VectorType::CONSTANT);
  }

  auto eval_row = [&](size_t in_idx, Vector* dst, size_t out_idx) -> Status {
    switch (sf.func) {
      case ScalarFuncKind::ABS: {
        const Vector& arg_vec = arg_vecs[0];
        if (arg_vec.IsNull(in_idx)) {
          dst->SetNull(out_idx);
          return Status::Ok();
        }
        switch (arg_vec.type().id) {
          case TypeId::INT4: {
            const int32_t v = arg_vec.GetInt4(in_idx);
            if (v == std::numeric_limits<int32_t>::min()) {
              return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                   "integer out of range");
            }
            dst->SetInt4(out_idx, v < 0 ? -v : v);
            return Status::Ok();
          }
          case TypeId::INT8: {
            const int64_t v = arg_vec.GetInt8(in_idx);
            if (v == std::numeric_limits<int64_t>::min()) {
              return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                   "bigint out of range");
            }
            dst->SetInt8(out_idx, v < 0 ? -v : v);
            return Status::Ok();
          }
          case TypeId::FLOAT8:
            dst->SetFloat8(out_idx, std::abs(arg_vec.GetFloat8(in_idx)));
            return Status::Ok();
          case TypeId::NUMERIC: {
            constexpr Int128 kMinInt128 =
                static_cast<Int128>(UInt128{1} << 127);
            const Int128 v = arg_vec.GetNumeric(in_idx);
            if (v == kMinInt128) {
              return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                   "numeric out of range");
            }
            dst->SetNumeric(out_idx, v < 0 ? -v : v);
            return Status::Ok();
          }
          case TypeId::BOOLEAN:
          case TypeId::TEXT:
          case TypeId::DATE:
          case TypeId::TIMESTAMP:
          case TypeId::SQL_NULL:
          case TypeId::INVALID:
            return Status::Error(SqlState::UNDEFINED_FUNCTION,
                                 "ABS requires numeric operand");
        }
      }

      case ScalarFuncKind::LOWER:
      case ScalarFuncKind::UPPER: {
        const Vector& arg_vec = arg_vecs[0];
        if (arg_vec.IsNull(in_idx)) {
          dst->SetNull(out_idx);
          return Status::Ok();
        }
        const std::string_view sv = arg_vec.GetText(in_idx);
        std::string res;
        res.reserve(sv.size());
        const bool to_lower = (sf.func == ScalarFuncKind::LOWER);
        for (char ch : sv) {
          res.push_back(to_lower ? ToLowerAscii(ch) : ToUpperAscii(ch));
        }
        dst->SetText(out_idx, res);
        return Status::Ok();
      }

      case ScalarFuncKind::LENGTH: {
        const Vector& arg_vec = arg_vecs[0];
        if (arg_vec.IsNull(in_idx)) {
          dst->SetNull(out_idx);
          return Status::Ok();
        }
        // Count UTF-8 code points (skipping continuation bytes `10xxxxxx`),
        // matching PostgreSQL's character-count LENGTH(text) semantics.
        const std::string_view sv = arg_vec.GetText(in_idx);
        uint64_t cp_count = 0;
        for (unsigned char b : sv) {
          if ((b & 0xC0u) != 0x80u) {
            ++cp_count;
          }
        }
        if (cp_count >
            static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "string length exceeds int32 range");
        }
        dst->SetInt4(out_idx, static_cast<int32_t>(cp_count));
        return Status::Ok();
      }

      case ScalarFuncKind::PG_GET_USERBYID: {
        if (arg_vecs[0].IsNull(in_idx)) {
          dst->SetNull(out_idx);
          return Status::Ok();
        }
        dst->SetText(out_idx, "rocksql");
        return Status::Ok();
      }

      case ScalarFuncKind::PG_TABLE_IS_VISIBLE: {
        if (arg_vecs[0].IsNull(in_idx)) {
          dst->SetNull(out_idx);
          return Status::Ok();
        }
        dst->SetBool(out_idx, true);
        return Status::Ok();
      }

      case ScalarFuncKind::FORMAT_TYPE: {
        if (arg_vecs[0].IsNull(in_idx)) {
          dst->SetNull(out_idx);
          return Status::Ok();
        }
        const int64_t type_oid = arg_vecs[0].GetInt8(in_idx);
        const int32_t typmod =
            arg_vecs[1].IsNull(in_idx) ? -1 : arg_vecs[1].GetInt4(in_idx);
        dst->SetText(out_idx, FormatPgTypeName(type_oid, typmod));
        return Status::Ok();
      }

      case ScalarFuncKind::PG_GET_EXPR: {
        if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
          dst->SetNull(out_idx);
          return Status::Ok();
        }
        dst->SetText(out_idx, "");
        return Status::Ok();
      }

      case ScalarFuncKind::PG_GET_INDEXDEF: {
        for (const Vector& v : arg_vecs) {
          if (v.IsNull(in_idx)) {
            dst->SetNull(out_idx);
            return Status::Ok();
          }
        }
        if (ctx == nullptr || ctx->catalog == nullptr) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "pg_get_indexdef requires ExecContext::catalog");
        }
        const int64_t idx_oid = arg_vecs[0].GetInt8(in_idx);
        const int32_t colno =
            (arg_vecs.size() >= 2) ? arg_vecs[1].GetInt4(in_idx) : 0;
        const std::optional<std::string> def =
            FormatPgIndexDef(*ctx->catalog, idx_oid, colno);
        if (!def.has_value()) {
          dst->SetNull(out_idx);
        } else {
          dst->SetText(out_idx, *def);
        }
        return Status::Ok();
      }

      case ScalarFuncKind::PG_GET_CONSTRAINTDEF: {
        // Virtual `pg_constraint` is empty in RockSQL, so constraint OIDs
        // (including NULL OIDs from LEFT JOIN in `\d <table>`) yield NULL,
        // matching PostgreSQL's strict `pg_get_constraintdef` behavior.
        dst->SetNull(out_idx);
        return Status::Ok();
      }

      case ScalarFuncKind::PG_PARTITION_ANCESTORS: {
        if (arg_vecs[0].IsNull(in_idx)) {
          dst->SetNull(out_idx);
          return Status::Ok();
        }
        // Tables in RockSQL are non-partitioned; `pg_partition_ancestors` yields
        // the table OID itself, matching non-partitioned PostgreSQL tables.
        dst->SetInt8(out_idx, arg_vecs[0].GetInt8(in_idx));
        return Status::Ok();
      }

      case ScalarFuncKind::PG_GET_STATISTICSOBJDEF_COLUMNS: {
        // Virtual `pg_statistic_ext` is empty in RockSQL.
        dst->SetNull(out_idx);
        return Status::Ok();
      }

      case ScalarFuncKind::PG_RELATION_IS_PUBLISHABLE: {
        if (arg_vecs[0].IsNull(in_idx)) {
          dst->SetNull(out_idx);
          return Status::Ok();
        }
        if (ctx == nullptr || ctx->catalog == nullptr) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "pg_relation_is_publishable requires ExecContext::catalog");
        }
        dst->SetBool(out_idx,
                     detail::IsPgRelationPublishable(*ctx->catalog,
                                                     arg_vecs[0].GetInt8(in_idx)));
        return Status::Ok();
      }

      case ScalarFuncKind::ARRAY_UPPER: {
        if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
          dst->SetNull(out_idx);
          return Status::Ok();
        }
        const int32_t dim = arg_vecs[1].GetInt4(in_idx);
        if (dim != 1) {
          dst->SetNull(out_idx);
          return Status::Ok();
        }
        std::vector<std::optional<std::string>> elems;
        ParsePgArrayText(arg_vecs[0].GetText(in_idx), &elems);
        if (elems.empty()) {
          dst->SetNull(out_idx);
        } else {
          dst->SetInt4(out_idx, static_cast<int32_t>(elems.size()));
        }
        return Status::Ok();
      }

      case ScalarFuncKind::ARRAY_SUBSCRIPT: {
        if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
          dst->SetNull(out_idx);
          return Status::Ok();
        }
        const int32_t idx = arg_vecs[1].GetInt4(in_idx);
        std::vector<std::optional<std::string>> elems;
        bool braced = false;
        ParsePgArrayText(arg_vecs[0].GetText(in_idx), &elems, &braced);
        // Perform 1-based -> 0-based index adjustment in int64_t so
        // `idx == INT32_MIN` cannot trigger signed 32-bit overflow UB.
        const int64_t zero_based = braced
                                       ? (static_cast<int64_t>(idx) - 1)
                                       : static_cast<int64_t>(idx);
        if (zero_based < 0 ||
            static_cast<uint64_t>(zero_based) >= elems.size() ||
            !elems[static_cast<size_t>(zero_based)].has_value() ||
            sf.return_type.id == TypeId::SQL_NULL) {
          dst->SetNull(out_idx);
          return Status::Ok();
        }
        auto parsed_res = Value::ParseFromText(
            sf.return_type, *elems[static_cast<size_t>(zero_based)]);
        if (!parsed_res.ok()) {
          return parsed_res.status();
        }
        dst->SetValue(out_idx, std::move(parsed_res).value());
        return Status::Ok();
      }

      case ScalarFuncKind::ARRAY_OP_ANY:
      case ScalarFuncKind::ARRAY_OP_ALL: {
        if (arg_vecs[0].IsNull(in_idx) || arg_vecs[2].IsNull(in_idx)) {
          dst->SetNull(out_idx);
          return Status::Ok();
        }
        BinaryOp cmp_op = BinaryOp::EQ;
        if (!ParseArrayElementOp(arg_vecs[0].GetText(in_idx), &cmp_op)) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "unsupported operator '" +
                  std::string(arg_vecs[0].GetText(in_idx)) + "' in ANY/ALL");
        }
        std::vector<std::optional<std::string>> elems;
        ParsePgArrayText(arg_vecs[2].GetText(in_idx), &elems);
        const bool is_all = (sf.func == ScalarFuncKind::ARRAY_OP_ALL);
        if (elems.empty()) {
          dst->SetBool(out_idx, is_all);
          return Status::Ok();
        }
        if (arg_vecs[1].IsNull(in_idx)) {
          dst->SetNull(out_idx);
          return Status::Ok();
        }
        const Value lhs = arg_vecs[1].GetValue(in_idx);
        bool saw_null = false;
        for (const auto& elem_opt : elems) {
          if (!elem_opt.has_value()) {
            saw_null = true;
            continue;
          }
          auto rhs_res = Value::ParseFromText(lhs.Type(), *elem_opt);
          if (!rhs_res.ok()) {
            return rhs_res.status();
          }
          bool matched = false;
          Status st = CompareArrayScalarValues(cmp_op, lhs, rhs_res.value(),
                                               &matched);
          if (!st.ok()) {
            return st;
          }
          if (!is_all && matched) {
            dst->SetBool(out_idx, true);
            return Status::Ok();
          }
          if (is_all && !matched) {
            dst->SetBool(out_idx, false);
            return Status::Ok();
          }
        }
        if (saw_null) {
          dst->SetNull(out_idx);
        } else {
          dst->SetBool(out_idx, is_all);
        }
        return Status::Ok();
      }

      case ScalarFuncKind::CURRENT_SCHEMA:
        dst->SetText(out_idx, "public");
        return Status::Ok();

      case ScalarFuncKind::CURRENT_DATABASE:
        dst->SetText(out_idx, "rocksql");
        return Status::Ok();

      case ScalarFuncKind::VERSION:
        dst->SetText(out_idx, "PostgreSQL 16.0 (RockSQL)");
        return Status::Ok();

      case ScalarFuncKind::ARRAY_TO_STRING: {
        if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
          dst->SetNull(out_idx);
          return Status::Ok();
        }
        const std::string_view raw_arr = arg_vecs[0].GetText(in_idx);
        std::vector<std::optional<std::string>> elems;
        bool braced = false;
        ParsePgArrayText(raw_arr, &elems, &braced);
        if (!braced) {
          dst->SetText(out_idx, raw_arr);
          return Status::Ok();
        }
        const std::string_view delim = arg_vecs[1].GetText(in_idx);
        const bool has_null_str =
            (arg_vecs.size() >= 3 && !arg_vecs[2].IsNull(in_idx));
        const std::string_view null_str =
            has_null_str ? arg_vecs[2].GetText(in_idx) : std::string_view{};
        std::string joined;
        bool first = true;
        for (const auto& elem : elems) {
          if (!elem.has_value() && !has_null_str) {
            continue;
          }
          if (!first) {
            joined.append(delim);
          }
          first = false;
          joined.append(elem.has_value() ? *elem : null_str);
        }
        dst->SetText(out_idx, joined);
        return Status::Ok();
      }
    }

    return Status::Error(SqlState::INTERNAL_ERROR, "Unknown ScalarFuncKind");
  };

  if (all_const) {
    Vector tmp(out->type(), 1);
    Status st = eval_row(0, &tmp, 0);
    if (!st.ok()) {
      return st;
    }
    out->SetConstant(tmp.GetValue(0));
    return Status::Ok();
  }

  out->Reset(count);
  for (size_t i = 0; i < count; ++i) {
    Status st = eval_row(i, out, i);
    if (!st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

// Broadcasts a scalar `Value` into `out`, preserving `out->type()` when `val`
// is an untyped SQL NULL (`SQL_NULL`) inside a typed expression context.
void SetConstantPreservingType(Vector* out, const Value& val) {
  if (val.IsNull()) {
    if (out->type().id != TypeId::SQL_NULL) {
      out->SetConstant(Value::Null(out->type()));
    } else {
      out->SetConstant(Value::Null());
    }
    return;
  }
  out->SetConstant(val);
}

// Looks up or compiles the optimized immutable `PhysicalPlanNode` for `sub` in
// `ctx->subquery_cache` so correlated outer loops plan the subquery once.
Result<std::shared_ptr<const PhysicalPlanNode>> GetOrCompileSubqueryPlan(
    const BoundSubqueryExpr& sub, const ExecContext* ctx) {
  if (sub.subquery == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ExpressionExecutor: BoundSubqueryExpr missing query");
  }
  if (ctx == nullptr || ctx->txn == nullptr || ctx->catalog == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ExpressionExecutor: ExecContext missing txn/catalog for subquery");
  }

  if (ctx->subquery_cache != nullptr && sub.subquery_id != 0) {
    auto it = ctx->subquery_cache->compiled_plans.find(sub.subquery_id);
    if (it != ctx->subquery_cache->compiled_plans.end()) {
      return it->second;
    }
  }

  auto logical_res = Planner::CreateLogicalPlan(*sub.subquery);
  if (!logical_res.ok()) {
    return logical_res.status();
  }

  auto opt_logical = Planner::OptimizeLogicalPlan(
      std::move(logical_res).value(), ctx->catalog);

  auto phys_res = Planner::CreatePhysicalPlan(*opt_logical, ctx->catalog);
  if (!phys_res.ok()) {
    return phys_res.status();
  }

  std::shared_ptr<const PhysicalPlanNode> shared_plan(
      std::move(phys_res).value());
  if (ctx->subquery_cache != nullptr && sub.subquery_id != 0) {
    ctx->subquery_cache->compiled_plans.emplace(sub.subquery_id, shared_plan);
  }
  return shared_plan;
}

// Executes a compiled subquery physical plan under `ctx` and collects its
// materialized result rows.
Result<std::vector<std::vector<Value>>> RunSubqueryPlan(
    const PhysicalPlanNode& plan, const ExecContext* ctx) {
  auto exec_res = PipelineBuilder::BuildExecutor(
      plan, ctx->txn, ctx->catalog, /*collect_telemetry=*/false, ctx);
  if (!exec_res.ok()) {
    return exec_res.status();
  }
  if (Status st = exec_res.value()->Execute(); !st.ok()) {
    return st;
  }
  return exec_res.value()->TakeResultRows();
}

// Reduces raw subquery result rows into EXISTS / SCALAR / IN_SUBQUERY form,
// enforcing PostgreSQL's 21000 cardinality check for multi-row scalar queries
// and canonicalizing IN RHS keys via `KeyCodec::EncodeValueAsc`.
Result<CachedSubqueryResult> MaterializeSubqueryResult(
    SubqueryKind kind, LogicalType expected_scalar_type,
    const std::vector<std::vector<Value>>& rows) {
  CachedSubqueryResult res;
  switch (kind) {
    case SubqueryKind::EXISTS:
      res.exists = !rows.empty();
      return res;

    case SubqueryKind::SCALAR: {
      if (rows.empty()) {
        res.scalar_value = (expected_scalar_type.id == TypeId::SQL_NULL)
                               ? Value::Null()
                               : Value::Null(expected_scalar_type);
        return res;
      }
      if (rows.size() > 1) {
        return Status::Error(
            SqlState::CARDINALITY_VIOLATION,
            "more than one row returned by a subquery used as an expression");
      }
      if (rows[0].size() != 1) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "ExpressionExecutor: scalar subquery returned wrong column count");
      }
      res.scalar_value = rows[0][0];
      if (!res.scalar_value.IsNull() &&
          expected_scalar_type.id == TypeId::NUMERIC &&
          res.scalar_value.Type().id == TypeId::NUMERIC &&
          res.scalar_value.Type() != expected_scalar_type) {
        auto cast_res = res.scalar_value.CastTo(expected_scalar_type);
        if (!cast_res.ok()) {
          return cast_res.status();
        }
        res.scalar_value = std::move(cast_res).value();
      }
      return res;
    }

    case SubqueryKind::IN_SUBQUERY: {
      res.is_empty = rows.empty();
      std::string key;
      for (const auto& row : rows) {
        if (row.size() != 1) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "ExpressionExecutor: IN subquery returned wrong column count");
        }
        if (row[0].IsNull()) {
          res.has_null = true;
        } else {
          key.clear();
          KeyCodec::EncodeValueAsc(row[0], &key);
          res.encoded_keys.insert(key);
        }
      }
      return res;
    }

    case SubqueryKind::ARRAY: {
      std::string arr = "{";
      for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i].size() != 1) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "ExpressionExecutor: ARRAY subquery returned wrong column count");
        }
        if (i > 0) {
          arr.push_back(',');
        }
        if (rows[i][0].IsNull()) {
          arr += "NULL";
          continue;
        }

        auto txt_res = rows[i][0].CastTo(LogicalType{TypeId::TEXT});
        if (!txt_res.ok()) {
          return txt_res.status();
        }
        const std::string& elem = txt_res.value().GetText();
        bool needs_quote = elem.empty();
        if (elem.size() == 4 && ToLowerAscii(elem[0]) == 'n' &&
            ToLowerAscii(elem[1]) == 'u' && ToLowerAscii(elem[2]) == 'l' &&
            ToLowerAscii(elem[3]) == 'l') {
          needs_quote = true;
        }
        for (char ch : elem) {
          if (ch == '{' || ch == '}' || ch == ',' || ch == '"' || ch == '\\' ||
              ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') {
            needs_quote = true;
            break;
          }
        }
        if (!needs_quote) {
          arr += elem;
        } else {
          arr.push_back('"');
          for (char ch : elem) {
            if (ch == '"' || ch == '\\') {
              arr.push_back('\\');
            }
            arr.push_back(ch);
          }
          arr.push_back('"');
        }
      }
      arr.push_back('}');
      res.scalar_value = Value::MakeText(std::move(arr));
      return res;
    }
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "ExpressionExecutor: unknown SubqueryKind");
}

// Evaluates SQL 3-valued `test_val IN rhs`:
//   - empty RHS             -> FALSE (even when `test_val` is NULL)
//   - non-empty & test NULL -> NULL
//   - canonical key match   -> TRUE
//   - otherwise             -> `rhs.has_null ? NULL : FALSE`
void WriteInResultAtRow(const CachedSubqueryResult& rhs, const Vector& test_vec,
                        size_t test_row, Vector* out, size_t out_row,
                        std::string* scratch_key) {
  if (rhs.is_empty) {
    out->SetBool(out_row, false);
    return;
  }
  if (test_vec.IsNull(test_row)) {
    out->SetNull(out_row);
    return;
  }

  scratch_key->clear();
  KeyCodec::EncodeValueAsc(test_vec.GetValue(test_row), scratch_key);
  if (rhs.encoded_keys.contains(*scratch_key)) {
    out->SetBool(out_row, true);
    return;
  }

  if (rhs.has_null) {
    out->SetNull(out_row);
  } else {
    out->SetBool(out_row, false);
  }
}

Status EvalSubquery(const BoundSubqueryExpr& sub, const DataChunk& chunk,
                    Vector* out, const ExecContext* ctx) {
  const size_t count = chunk.size();
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  auto plan_res = GetOrCompileSubqueryPlan(sub, ctx);
  if (!plan_res.ok()) {
    return plan_res.status();
  }
  const std::shared_ptr<const PhysicalPlanNode>& sub_plan = plan_res.value();

  Vector test_vec(
      sub.test_expr ? sub.test_expr->return_type : LogicalType{TypeId::BOOLEAN},
      count);
  if (sub.sub_kind == SubqueryKind::IN_SUBQUERY) {
    if (sub.test_expr == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "BoundSubqueryExpr(IN_SUBQUERY) missing test_expr");
    }
    if (Status st = ExpressionExecutor::Evaluate(*sub.test_expr, chunk,
                                                 &test_vec, ctx);
        !st.ok()) {
      return st;
    }
  }

  // Fast path: globally uncorrelated subqueries execute at most once per
  // query and cache their reduced outcome in `ctx->subquery_cache` (keyed by
  // `subquery_id`, gated strictly on `!sub.is_correlated` so subqueries that
  // skip an immediate parent to reference a grandparent are never mis-cached).
  if (!sub.is_correlated) {
    CachedSubqueryResult computed;
    const CachedSubqueryResult* rhs = nullptr;

    if (ctx->subquery_cache != nullptr && sub.subquery_id != 0) {
      auto it =
          ctx->subquery_cache->uncorrelated_results.find(sub.subquery_id);
      if (it != ctx->subquery_cache->uncorrelated_results.end()) {
        rhs = &it->second;
      }
    }

    if (rhs == nullptr) {
      ExecContext uncorr_ctx;
      uncorr_ctx.params = ctx->params;
      uncorr_ctx.txn = ctx->txn;
      uncorr_ctx.catalog = ctx->catalog;
      // Preserve `subquery_cache` across nested uncorrelated subqueries, while
      // clearing `outer_rows` since `!sub.is_correlated` binds zero outer refs.
      uncorr_ctx.subquery_cache = ctx->subquery_cache;

      auto rows_res = RunSubqueryPlan(*sub_plan, &uncorr_ctx);
      if (!rows_res.ok()) {
        return rows_res.status();
      }
      auto mat_res = MaterializeSubqueryResult(sub.sub_kind, sub.return_type,
                                               rows_res.value());
      if (!mat_res.ok()) {
        return mat_res.status();
      }
      computed = std::move(mat_res).value();

      if (ctx->subquery_cache != nullptr && sub.subquery_id != 0) {
        auto [ins_it, inserted] =
            ctx->subquery_cache->uncorrelated_results.emplace(
                sub.subquery_id, std::move(computed));
        (void)inserted;
        rhs = &ins_it->second;
      } else {
        rhs = &computed;
      }
    }

    if (sub.sub_kind == SubqueryKind::EXISTS) {
      out->SetConstant(Value::MakeBool(rhs->exists));
      return Status::Ok();
    }
    if (sub.sub_kind == SubqueryKind::SCALAR ||
        sub.sub_kind == SubqueryKind::ARRAY) {
      SetConstantPreservingType(out, rhs->scalar_value);
      return Status::Ok();
    }

    if (rhs->is_empty) {
      out->SetConstant(Value::MakeBool(false));
      return Status::Ok();
    }

    std::string scratch_key;
    if (test_vec.vector_type() == VectorType::CONSTANT) {
      Vector tmp(LogicalType{TypeId::BOOLEAN}, 1);
      WriteInResultAtRow(*rhs, test_vec, 0, &tmp, 0, &scratch_key);
      out->SetConstant(tmp.GetValue(0));
      return Status::Ok();
    }

    out->Reset(count);
    for (size_t i = 0; i < count; ++i) {
      WriteInResultAtRow(*rhs, test_vec, i, out, i, &scratch_key);
    }
    return Status::Ok();
  }

  // Correlated path: append the current chunk's row onto the outer-row scope
  // stack and run the precompiled plan per outer row.
  std::vector<std::vector<Value>> outer_stack;
  if (ctx->outer_rows != nullptr) {
    outer_stack.reserve(ctx->outer_rows->size() + 1);
    outer_stack.insert(outer_stack.end(), ctx->outer_rows->begin(),
                       ctx->outer_rows->end());
  }
  outer_stack.emplace_back();

  const std::vector<LogicalType> chunk_types = chunk.types();

  ExecContext row_ctx;
  row_ctx.params = ctx->params;
  row_ctx.txn = ctx->txn;
  row_ctx.catalog = ctx->catalog;
  row_ctx.outer_rows = &outer_stack;
  row_ctx.subquery_cache = ctx->subquery_cache;

  out->Reset(count);
  std::string scratch_key;

  for (size_t r = 0; r < count; ++r) {
    outer_stack.back() = ExtractChunkRow(chunk, r, chunk_types);

    auto rows_res = RunSubqueryPlan(*sub_plan, &row_ctx);
    if (!rows_res.ok()) {
      return rows_res.status();
    }
    auto mat_res = MaterializeSubqueryResult(sub.sub_kind, sub.return_type,
                                             rows_res.value());
    if (!mat_res.ok()) {
      return mat_res.status();
    }

    const CachedSubqueryResult& row_res = mat_res.value();
    switch (sub.sub_kind) {
      case SubqueryKind::EXISTS:
        out->SetBool(r, row_res.exists);
        break;
      case SubqueryKind::SCALAR:
      case SubqueryKind::ARRAY:
        out->SetValue(r, row_res.scalar_value);
        break;
      case SubqueryKind::IN_SUBQUERY:
        WriteInResultAtRow(row_res, test_vec, r, out, r, &scratch_key);
        break;
    }
  }

  return Status::Ok();
}

}  // namespace

Status ExpressionExecutor::Evaluate(const BoundExpr& expr,
                                    const DataChunk& chunk,
                                    Vector* out,
                                    const ExecContext* ctx) {
  if (out == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ExpressionExecutor::Evaluate: out vector is null");
  }

  if (expr.return_type.id != TypeId::SQL_NULL &&
      out->type() != expr.return_type) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ExpressionExecutor::Evaluate: output vector type mismatch");
  }

  switch (expr.kind) {
    case BoundExprKind::CONSTANT: {
      if (chunk.size() == 0) {
        out->Reset(0);
        return Status::Ok();
      }
      const auto& c = static_cast<const BoundConstantExpr&>(expr);
      if (c.value.Type().id == TypeId::SQL_NULL &&
          out->type().id != TypeId::SQL_NULL) {
        out->SetConstant(Value::Null(out->type()));
      } else {
        out->SetConstant(c.value);
      }
      return Status::Ok();
    }

    case BoundExprKind::PARAM: {
      const auto& param = static_cast<const BoundParamExpr&>(expr);
      if (ctx == nullptr || ctx->params == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "ExpressionExecutor: missing ExecContext parameters for $" +
                std::to_string(param.param_idx));
      }
      if (param.param_idx == 0 || param.param_idx > ctx->params->size()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "ExpressionExecutor: parameter $" +
                std::to_string(param.param_idx) + " index out of bounds");
      }

      const Value& val = (*ctx->params)[param.param_idx - 1];
      if (!val.IsNull() && val.Type() != expr.return_type) {
        if (val.Type().id == TypeId::NUMERIC &&
            expr.return_type.id == TypeId::NUMERIC) {
          auto rescaled = val.CastTo(expr.return_type);
          if (!rescaled.ok()) {
            return rescaled.status();
          }
          if (chunk.size() == 0) {
            out->Reset(0);
            return Status::Ok();
          }
          out->SetConstant(std::move(rescaled.value()));
          return Status::Ok();
        }
        return Status::Error(
            SqlState::UNDEFINED_FUNCTION,
            "parameter $" + std::to_string(param.param_idx) +
                " expected type " + expr.return_type.Name() + ", got " +
                val.Type().Name());
      }

      if (chunk.size() == 0) {
        out->Reset(0);
        return Status::Ok();
      }

      if (val.IsNull()) {
        if (out->type().id != TypeId::SQL_NULL) {
          out->SetConstant(Value::Null(out->type()));
        } else {
          out->SetConstant(Value::Null());
        }
        return Status::Ok();
      }

      out->SetConstant(val);
      return Status::Ok();
    }

    case BoundExprKind::COLUMN_REF: {
      const auto& ref = static_cast<const BoundColumnRefExpr&>(expr);
      if (ref.col_idx >= chunk.column_count()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "ExpressionExecutor: BoundColumnRefExpr col_idx out of bounds");
      }
      const Vector& src_col = chunk.data(ref.col_idx);
      if (src_col.type() != expr.return_type) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "ExpressionExecutor: BoundColumnRefExpr column type mismatch");
      }
      if (src_col.type().id == TypeId::SQL_NULL &&
          out->type().id != TypeId::SQL_NULL) {
        if (chunk.size() == 0) {
          out->Reset(0);
        } else {
          out->SetConstant(Value::Null(out->type()));
        }
        return Status::Ok();
      }
      out->Reference(src_col);
      return Status::Ok();
    }

    case BoundExprKind::OUTER_COLUMN_REF: {
      const auto& outer = static_cast<const BoundOuterColRefExpr&>(expr);
      if (ctx == nullptr || ctx->outer_rows == nullptr ||
          outer.outer_depth == 0 ||
          outer.outer_depth > ctx->outer_rows->size()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "ExpressionExecutor: missing/out-of-range outer_rows for outer "
            "column '" +
                outer.col_name + "'");
      }

      const std::vector<Value>& frame =
          (*ctx->outer_rows)[ctx->outer_rows->size() - outer.outer_depth];
      if (outer.outer_col_idx >= frame.size()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "ExpressionExecutor: BoundOuterColRefExpr outer_col_idx out of "
            "bounds for '" +
                outer.col_name + "'");
      }

      const Value& val = frame[outer.outer_col_idx];
      if (!val.IsNull() && val.Type() != expr.return_type) {
        if (val.Type().id == TypeId::NUMERIC &&
            expr.return_type.id == TypeId::NUMERIC) {
          auto rescaled = val.CastTo(expr.return_type);
          if (!rescaled.ok()) {
            return rescaled.status();
          }
          if (chunk.size() == 0) {
            out->Reset(0);
            return Status::Ok();
          }
          out->SetConstant(rescaled.value());
          return Status::Ok();
        }
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "ExpressionExecutor: BoundOuterColRefExpr type mismatch for '" +
                outer.col_name + "'");
      }

      if (chunk.size() == 0) {
        out->Reset(0);
        return Status::Ok();
      }

      SetConstantPreservingType(out, val);
      return Status::Ok();
    }

    case BoundExprKind::UNARY:
      return EvalUnary(static_cast<const BoundUnaryExpr&>(expr), chunk, out,
                       ctx);

    case BoundExprKind::BINARY:
      return EvalBinary(static_cast<const BoundBinaryExpr&>(expr), chunk, out,
                        ctx);

    case BoundExprKind::BOOL:
      return EvalBool(static_cast<const BoundBoolExpr&>(expr), chunk, out,
                      ctx);

    case BoundExprKind::NULL_TEST:
      return EvalNullTest(static_cast<const BoundNullTestExpr&>(expr), chunk,
                          out, ctx);

    case BoundExprKind::CAST:
      return EvalCast(static_cast<const BoundCastExpr&>(expr), chunk, out,
                      ctx);

    case BoundExprKind::CASE:
      return EvalCase(static_cast<const BoundCaseExpr&>(expr), chunk, out,
                      ctx);

    case BoundExprKind::COALESCE:
      return EvalCoalesce(static_cast<const BoundCoalesceExpr&>(expr), chunk,
                          out, ctx);

    case BoundExprKind::SCALAR_FUNC:
      return EvalScalarFunc(static_cast<const BoundScalarFuncExpr&>(expr),
                            chunk, out, ctx);

    case BoundExprKind::AGGREGATE:
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "feature not supported: aggregate expression evaluation requires "
          "HashAgg operator");

    case BoundExprKind::SUBQUERY:
      return EvalSubquery(static_cast<const BoundSubqueryExpr&>(expr), chunk,
                          out, ctx);
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "ExpressionExecutor: unknown BoundExprKind");
}

Result<size_t> ExpressionExecutor::Select(const BoundExpr& predicate,
                                          const DataChunk& chunk,
                                          SelectionVector* sel,
                                          const ExecContext* ctx) {
  if (sel == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ExpressionExecutor::Select: sel is null");
  }

  if (predicate.return_type.id != TypeId::BOOLEAN &&
      predicate.return_type.id != TypeId::SQL_NULL) {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "argument of WHERE must be type BOOLEAN, not type " +
                             predicate.return_type.Name());
  }

  sel->clear();
  const size_t count = chunk.size();
  if (count == 0) {
    return size_t{0};
  }

  Vector pred_vec(LogicalType{TypeId::BOOLEAN}, count);
  Status st = Evaluate(predicate, chunk, &pred_vec, ctx);
  if (!st.ok()) {
    return st;
  }

  if (pred_vec.type().id == TypeId::SQL_NULL) {
    return size_t{0};
  }

  if (pred_vec.vector_type() == VectorType::CONSTANT) {
    if (pred_vec.IsNull(0) || !pred_vec.GetBool(0)) {
      return size_t{0};
    }
    sel->resize(count);
    for (size_t i = 0; i < count; ++i) {
      sel->indices[i] = static_cast<uint32_t>(i);
    }
    return count;
  }

  sel->reserve(count);
  if (pred_vec.vector_type() == VectorType::FLAT &&
      pred_vec.validity().AllValid()) {
    const uint8_t* flags = pred_vec.GetData<uint8_t>();
    for (size_t i = 0; i < count; ++i) {
      if (flags[i] != 0) {
        sel->indices.push_back(static_cast<uint32_t>(i));
      }
    }
    return sel->size();
  }

  for (size_t i = 0; i < count; ++i) {
    if (!pred_vec.IsNull(i) && pred_vec.GetBool(i)) {
      sel->indices.push_back(static_cast<uint32_t>(i));
    }
  }
  return sel->size();
}

}  // namespace rocksql
