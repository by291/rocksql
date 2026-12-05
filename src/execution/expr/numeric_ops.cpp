// =============================================================================
// execution/expr/numeric_ops.cpp — Fixed-Point 128/256-Bit NUMERIC Arithmetic
// =============================================================================
//
// Implements exact PostgreSQL `NUMERIC(p, s)` arithmetic (`+`, `-`, `*`, `/`,
// `%`) and comparisons over `Int128` scaled integers (`1 <= p <= 38`,
// `0 <= s <= p`):
//   - `Pow10`: compile-time powers `10^0 .. 10^38` in `UInt128` (note `10^38 <
//     2^127`, so every valid magnitude and overflow bound fits cleanly).
//   - `MulU128ToU256` / `DivU256ByU128`: exact 256-bit unsigned intermediate
//     multiplication and division so products up to `10^76 < 2^253` scale and
//     round half-away-from-zero back to `NUMERIC(38, s)` without losing digits.
//   - `EvalNumericAddSub`, `EvalNumericMul`, `EvalNumericDiv`, `EvalNumericMod`:
//     individual checked operators raising SQLSTATE `22003` on precision
//     overflow and `22012` on division/modulo by zero.
// =============================================================================

#include "execution/expr/expr_internal.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace rocksql::expr_detail {
namespace {

// -----------------------------------------------------------------------------
// Compile-Time Powers of 10 & Unsigned 256-Bit Intermediate Arithmetic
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

constexpr UInt128 Pow10(uint32_t exp) noexcept {
  return kPow10[exp];
}

// Unsigned 256-bit intermediate holding exact products of two 128-bit NUMERIC
// magnitudes (`|a| * |b| <= 10^76 < 2^253`) prior to decimal rescaling.
struct UInt256 {
  UInt128 hi = 0;
  UInt128 lo = 0;
};

constexpr UInt256 MulU128ToU256(UInt128 a, UInt128 b) noexcept {
  const uint64_t a0 = static_cast<uint64_t>(a);
  const uint64_t a1 = static_cast<uint64_t>(a >> 64);
  const uint64_t b0 = static_cast<uint64_t>(b);
  const uint64_t b1 = static_cast<uint64_t>(b >> 64);

  const UInt128 p00 = static_cast<UInt128>(a0) * b0;
  const UInt128 p01 = static_cast<UInt128>(a0) * b1;
  const UInt128 p10 = static_cast<UInt128>(a1) * b0;
  const UInt128 p11 = static_cast<UInt128>(a1) * b1;

  const UInt128 mid =
      (p00 >> 64) + static_cast<uint64_t>(p01) + static_cast<uint64_t>(p10);
  const UInt128 lo = (mid << 64) | static_cast<uint64_t>(p00);
  const UInt128 hi = p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64);
  return UInt256{hi, lo};
}

// Divides 256-bit `num` by 128-bit `divisor`, returning false when `hi >=
// divisor` (i.e. quotient >= 2^128, which always exceeds `10^38` and overflows
// `NUMERIC(38, ...)`).
bool DivU256ByU128(UInt256 num, UInt128 divisor, UInt128* out_q,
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

// -----------------------------------------------------------------------------
// Sign / Modifier Normalization Helpers
// -----------------------------------------------------------------------------

LogicalType NormalizeNumericSpec(LogicalType t) noexcept {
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
// Per-Operator Checked Fixed-Point Implementations
// -----------------------------------------------------------------------------

// Addition & subtraction run on unsigned `UInt128` magnitudes after scale
// alignment (`lhs_type == rhs_type == out_type`), so sums up to `2 * 10^38 <
// 2^128` never trigger signed `Int128` overflow UB prior to checking `< 10^p`.
Status EvalNumericAddSub(BinaryOp op, LogicalType lhs_type,
                         LogicalType rhs_type, LogicalType out_type, Int128 l,
                         Int128 r, Int128* out_num) {
  if (lhs_type != rhs_type || lhs_type != out_type) {
    return Status::Error(SqlState::INTERNAL_ERROR,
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

  if (mag_out >= Pow10(out_type.precision)) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "numeric field overflow");
  }
  *out_num = JoinSignedNumeric(neg_out, mag_out);
  return Status::Ok();
}

// Multiplication computes the exact 256-bit product `|l| * |r|` (`<= 10^76`),
// scales down by `10^(s1 + s2 - out_s)` when `s1 + s2 > out_s` with
// half-away-from-zero rounding, and validates `< 10^out_p`.
Status EvalNumericMul(LogicalType lhs_type, LogicalType rhs_type,
                      LogicalType out_type, Int128 l, Int128 r,
                      Int128* out_num) {
  bool neg_l = false;
  bool neg_r = false;
  UInt128 mag_l = 0;
  UInt128 mag_r = 0;
  SplitSignedNumeric(l, &neg_l, &mag_l);
  SplitSignedNumeric(r, &neg_r, &mag_r);

  const bool neg_out = (neg_l != neg_r);
  const UInt256 prod = MulU128ToU256(mag_l, mag_r);
  const uint32_t total_scale =
      static_cast<uint32_t>(lhs_type.scale) + rhs_type.scale;

  UInt128 mag_out = 0;
  if (total_scale <= out_type.scale) {
    // `out_s == min(38, s1 + s2)`, so `total_scale <= out_s` implies exactness.
    if (prod.hi != 0 || prod.lo >= Pow10(out_type.precision)) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "numeric field overflow");
    }
    mag_out = prod.lo;
  } else {
    const uint32_t excess = total_scale - out_type.scale;
    const UInt128 divisor = Pow10(excess);
    UInt128 q = 0;
    UInt128 rem = 0;
    if (!DivU256ByU128(prod, divisor, &q, &rem)) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "numeric field overflow");
    }

    // Enforce precision BEFORE rounding (`q < 10^p <= 10^38 < 2^127`) so
    // `q == 2^128 - 1` can never wrap `UInt128` to 0 on `+ 1`, then re-check
    // after rounding to catch `10^p - 1` rounding up to `10^p`.
    const UInt128 limit = Pow10(out_type.precision);
    if (q >= limit) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "numeric field overflow");
    }

    // Round half away from zero (`2 * rem >= 10^excess`; note `divisor <=
    // 10^38 < 2^127`, so `2 * rem < 2^128` never overflows).
    if (UInt128{2} * rem >= divisor) {
      q += UInt128{1};
      if (q >= limit) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "numeric field overflow");
      }
    }
    mag_out = q;
  }

  *out_num = JoinSignedNumeric(neg_out, mag_out);
  return Status::Ok();
}

// Division computes `(mag_l * 10^(out_s + s2 - s1)) / mag_r` via decimal
// long-division one base-10 digit per step, checking overflow before each
// `* 10` step and rounding half away from zero (`2 * rem >= mag_r`).
Status EvalNumericDiv(LogicalType lhs_type, LogicalType rhs_type,
                      LogicalType out_type, Int128 l, Int128 r,
                      Int128* out_num) {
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
  const uint32_t shift =
      static_cast<uint32_t>(out_type.scale) + rhs_type.scale - lhs_type.scale;
  const UInt128 limit = Pow10(out_type.precision);
  const UInt128 pre_mul_limit = Pow10(out_type.precision - 1);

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

    // Extract `digit = floor(10 * rem / mag_r)` and `(10 * rem) % mag_r`
    // without 256-bit division using 4 restoring binary shifts (`0..9`).
    const UInt256 ten_rem = MulU128ToU256(rem, UInt128{10});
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

  // Loop invariant guarantees `q < limit <= 10^38 < 2^127` and `rem < mag_r <
  // 10^38 < 2^127`, so neither `2 * rem` nor `q + 1` can wrap `UInt128`.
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

// Modulo requires scale-aligned operands (`s1 == s2 == out_s`) and guards `r == 0`.
Status EvalNumericMod(LogicalType lhs_type, LogicalType rhs_type,
                      LogicalType out_type, Int128 l, Int128 r,
                      Int128* out_num) {
  if (lhs_type != rhs_type || lhs_type != out_type) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ExpressionExecutor: NUMERIC scale mismatch in modulo");
  }
  if (r == 0) {
    return Status::Error(SqlState::DIVISION_BY_ZERO, "division by zero");
  }
  *out_num = l % r;
  return Status::Ok();
}

}  // namespace

Status EvalNumericBinaryOp(BinaryOp op, LogicalType lhs_type,
                           LogicalType rhs_type, LogicalType out_type, Int128 l,
                           Int128 r, bool* out_bool, Int128* out_num) {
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

  switch (op) {
    case BinaryOp::ADD:
    case BinaryOp::SUB:
      return EvalNumericAddSub(op, lhs_type, rhs_type, out_type, l, r, out_num);
    case BinaryOp::MUL:
      return EvalNumericMul(lhs_type, rhs_type, out_type, l, r, out_num);
    case BinaryOp::DIV:
      return EvalNumericDiv(lhs_type, rhs_type, out_type, l, r, out_num);
    case BinaryOp::MOD:
      return EvalNumericMod(lhs_type, rhs_type, out_type, l, r, out_num);
    case BinaryOp::EQ:
    case BinaryOp::NEQ:
    case BinaryOp::LT:
    case BinaryOp::LTE:
    case BinaryOp::GT:
    case BinaryOp::GTE:
    case BinaryOp::CONCAT:
    case BinaryOp::LIKE:
    case BinaryOp::ILIKE:
    case BinaryOp::REGEX_MATCH:
    case BinaryOp::REGEX_NOT_MATCH:
    case BinaryOp::REGEX_IMATCH:
    case BinaryOp::REGEX_NOT_IMATCH:
    case BinaryOp::IS_DISTINCT_FROM:
    case BinaryOp::IS_NOT_DISTINCT_FROM:
    case BinaryOp::JSON_GET:
    case BinaryOp::JSON_GET_TEXT:
    case BinaryOp::JSON_PATH:
    case BinaryOp::JSON_PATH_TEXT:
    case BinaryOp::JSON_CONTAINS:
    case BinaryOp::JSON_CONTAINED_BY:
    case BinaryOp::JSON_EXISTS:
    case BinaryOp::JSON_EXISTS_ANY:
    case BinaryOp::JSON_EXISTS_ALL:
    case BinaryOp::JSON_DELETE_PATH:
      break;
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "ExpressionExecutor: unexpected BinaryOp on NUMERIC");
}

namespace {

// Dispatches a single non-NULL `NUMERIC` arithmetic row after types have been
// normalized and validated once at the batch level.
inline Status EvalNumericArithRow(BinaryOp op, LogicalType lhs_type,
                                  LogicalType rhs_type, LogicalType out_type,
                                  Int128 l, Int128 r, Int128* out_num) {
  switch (op) {
    case BinaryOp::ADD:
    case BinaryOp::SUB:
      return EvalNumericAddSub(op, lhs_type, rhs_type, out_type, l, r, out_num);
    case BinaryOp::MUL:
      return EvalNumericMul(lhs_type, rhs_type, out_type, l, r, out_num);
    case BinaryOp::DIV:
      return EvalNumericDiv(lhs_type, rhs_type, out_type, l, r, out_num);
    case BinaryOp::MOD:
      return EvalNumericMod(lhs_type, rhs_type, out_type, l, r, out_num);
    default:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "ExpressionExecutor: unexpected BinaryOp on NUMERIC");
  }
}

// Templated `Int128` comparison loop across `FLAT+FLAT`, `FLAT+CONST`,
// `CONST+FLAT` (`all_valid`), and general `UnifiedVectorFormat` layouts.
template <typename CmpFn>
void EvalNumericCmpLoop(const Vector& left_vec, const Vector& right_vec,
                        size_t count, const UnifiedVectorFormat& left_fmt,
                        const UnifiedVectorFormat& right_fmt, Vector* out,
                        CmpFn&& cmp) {
  out->Reset(count);
  uint8_t* __restrict dst = out->GetData<uint8_t>();
  const Int128* __restrict l = left_fmt.GetData<Int128>();
  const Int128* __restrict r = right_fmt.GetData<Int128>();

  if (left_fmt.all_valid && right_fmt.all_valid) {
    const bool l_flat = (left_vec.vector_type() == VectorType::FLAT);
    const bool r_flat = (right_vec.vector_type() == VectorType::FLAT);
    const bool l_const = (left_vec.vector_type() == VectorType::CONSTANT);
    const bool r_const = (right_vec.vector_type() == VectorType::CONSTANT);

    if (l_flat && r_flat) {
      for (size_t i = 0; i < count; ++i) {
        dst[i] = static_cast<uint8_t>(cmp(l[i], r[i]));
      }
      return;
    }
    if (l_flat && r_const) {
      const Int128 rv = r[0];
      for (size_t i = 0; i < count; ++i) {
        dst[i] = static_cast<uint8_t>(cmp(l[i], rv));
      }
      return;
    }
    if (l_const && r_flat) {
      const Int128 lv = l[0];
      for (size_t i = 0; i < count; ++i) {
        dst[i] = static_cast<uint8_t>(cmp(lv, r[i]));
      }
      return;
    }

    const uint32_t* l_sel = left_fmt.sel;
    const uint32_t* r_sel = right_fmt.sel;
    for (size_t i = 0; i < count; ++i) {
      dst[i] = static_cast<uint8_t>(cmp(l[l_sel[i]], r[r_sel[i]]));
    }
    return;
  }

  ValidityMask& out_val = out->validity();
  const uint32_t* l_sel = left_fmt.sel;
  const uint32_t* r_sel = right_fmt.sel;
  for (size_t i = 0; i < count; ++i) {
    const uint32_t li = l_sel[i];
    const uint32_t ri = r_sel[i];
    if (!left_fmt.IsValid(li) || !right_fmt.IsValid(ri)) {
      out_val.SetInvalid(i);
      continue;
    }
    dst[i] = static_cast<uint8_t>(cmp(l[li], r[ri]));
  }
}

// Templated `Int128` comparison directly into `SelectionVector`.
template <typename CmpFn>
void SelectNumericCmpLoop(const Vector& left_vec, const Vector& right_vec,
                          size_t count, const UnifiedVectorFormat& left_fmt,
                          const UnifiedVectorFormat& right_fmt,
                          SelectionVector* sel, CmpFn&& cmp) {
  sel->clear();
  sel->indices.reserve(count);
  const Int128* __restrict l = left_fmt.GetData<Int128>();
  const Int128* __restrict r = right_fmt.GetData<Int128>();

  if (left_fmt.all_valid && right_fmt.all_valid) {
    const bool l_flat = (left_vec.vector_type() == VectorType::FLAT);
    const bool r_flat = (right_vec.vector_type() == VectorType::FLAT);
    const bool l_const = (left_vec.vector_type() == VectorType::CONSTANT);
    const bool r_const = (right_vec.vector_type() == VectorType::CONSTANT);

    if (l_flat && r_flat) {
      for (size_t i = 0; i < count; ++i) {
        if (cmp(l[i], r[i])) {
          sel->indices.push_back(static_cast<uint32_t>(i));
        }
      }
      return;
    }
    if (l_flat && r_const) {
      const Int128 rv = r[0];
      for (size_t i = 0; i < count; ++i) {
        if (cmp(l[i], rv)) {
          sel->indices.push_back(static_cast<uint32_t>(i));
        }
      }
      return;
    }
    if (l_const && r_flat) {
      const Int128 lv = l[0];
      for (size_t i = 0; i < count; ++i) {
        if (cmp(lv, r[i])) {
          sel->indices.push_back(static_cast<uint32_t>(i));
        }
      }
      return;
    }

    const uint32_t* l_sel = left_fmt.sel;
    const uint32_t* r_sel = right_fmt.sel;
    for (size_t i = 0; i < count; ++i) {
      if (cmp(l[l_sel[i]], r[r_sel[i]])) {
        sel->indices.push_back(static_cast<uint32_t>(i));
      }
    }
    return;
  }

  const uint32_t* l_sel = left_fmt.sel;
  const uint32_t* r_sel = right_fmt.sel;
  for (size_t i = 0; i < count; ++i) {
    const uint32_t li = l_sel[i];
    const uint32_t ri = r_sel[i];
    if (!left_fmt.IsValid(li) || !right_fmt.IsValid(ri)) {
      continue;
    }
    if (cmp(l[li], r[ri])) {
      sel->indices.push_back(static_cast<uint32_t>(i));
    }
  }
}

}  // namespace

Status EvalNumericBinaryBatch(BinaryOp op, const Vector& left_vec,
                              const Vector& right_vec, size_t count,
                              UnifiedVectorFormat* left_fmt,
                              UnifiedVectorFormat* right_fmt, Vector* out) {
  if (left_fmt == nullptr || right_fmt == nullptr || out == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "EvalNumericBinaryBatch requires non-null buffers");
  }

  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  // Upfront strict NULL short-circuit (handles `CONSTANT` NULL and `SQL_NULL`).
  if (left_vec.type().id == TypeId::SQL_NULL ||
      right_vec.type().id == TypeId::SQL_NULL ||
      (left_vec.vector_type() == VectorType::CONSTANT && left_vec.IsNull(0)) ||
      (right_vec.vector_type() == VectorType::CONSTANT &&
       right_vec.IsNull(0))) {
    SetConstantPreservingType(out, Value::Null());
    return Status::Ok();
  }

  const LogicalType lhs_type = NormalizeNumericSpec(left_vec.type());
  const LogicalType rhs_type = NormalizeNumericSpec(right_vec.type());
  const LogicalType out_type = NormalizeNumericSpec(out->type());

  left_vec.ToUnifiedFormat(count, left_fmt);
  right_vec.ToUnifiedFormat(count, right_fmt);

  // ---------------------------------------------------------------------------
  // 1. NUMERIC Comparisons (`=`, `<>`, `<`, `<=`, `>`, `>=`)
  // ---------------------------------------------------------------------------
  if (IsComparisonOp(op)) {
    if (lhs_type != rhs_type) {
      // Preserve NULL-before-error: fail upfront on `all_valid`, or on nullable
      // batches fail ONLY when an actual non-NULL pair `(l_valid && r_valid)`
      // is encountered.
      if (left_fmt->all_valid && right_fmt->all_valid) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "ExpressionExecutor: NUMERIC scale mismatch in comparison");
      }

      out->Reset(count);
      ValidityMask& out_val = out->validity();
      const uint32_t* l_sel = left_fmt->sel;
      const uint32_t* r_sel = right_fmt->sel;
      for (size_t i = 0; i < count; ++i) {
        if (!left_fmt->IsValid(l_sel[i]) || !right_fmt->IsValid(r_sel[i])) {
          out_val.SetInvalid(i);
          continue;
        }
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "ExpressionExecutor: NUMERIC scale mismatch in comparison");
      }
      return Status::Ok();
    }

    switch (op) {
      case BinaryOp::EQ:
        EvalNumericCmpLoop(left_vec, right_vec, count, *left_fmt, *right_fmt,
                           out, [](Int128 a, Int128 b) noexcept { return a == b; });
        return Status::Ok();
      case BinaryOp::NEQ:
        EvalNumericCmpLoop(left_vec, right_vec, count, *left_fmt, *right_fmt,
                           out, [](Int128 a, Int128 b) noexcept { return a != b; });
        return Status::Ok();
      case BinaryOp::LT:
        EvalNumericCmpLoop(left_vec, right_vec, count, *left_fmt, *right_fmt,
                           out, [](Int128 a, Int128 b) noexcept { return a < b; });
        return Status::Ok();
      case BinaryOp::LTE:
        EvalNumericCmpLoop(left_vec, right_vec, count, *left_fmt, *right_fmt,
                           out, [](Int128 a, Int128 b) noexcept { return a <= b; });
        return Status::Ok();
      case BinaryOp::GT:
        EvalNumericCmpLoop(left_vec, right_vec, count, *left_fmt, *right_fmt,
                           out, [](Int128 a, Int128 b) noexcept { return a > b; });
        return Status::Ok();
      case BinaryOp::GTE:
        EvalNumericCmpLoop(left_vec, right_vec, count, *left_fmt, *right_fmt,
                           out, [](Int128 a, Int128 b) noexcept { return a >= b; });
        return Status::Ok();
      default:
        break;
    }
  }

  // ---------------------------------------------------------------------------
  // 2. NUMERIC Arithmetic (`+`, `-`, `*`, `/`, `%`)
  // ---------------------------------------------------------------------------
  const bool scale_mismatch_add_sub =
      (op == BinaryOp::ADD || op == BinaryOp::SUB) &&
      (lhs_type != rhs_type || lhs_type != out_type);
  const bool scale_mismatch_mod =
      (op == BinaryOp::MOD) && (lhs_type != rhs_type || lhs_type != out_type);

  if (scale_mismatch_add_sub || scale_mismatch_mod) {
    const char* err_msg =
        scale_mismatch_add_sub
            ? "ExpressionExecutor: NUMERIC scale mismatch in +/-"
            : "ExpressionExecutor: NUMERIC scale mismatch in modulo";
    if (left_fmt->all_valid && right_fmt->all_valid) {
      return Status::Error(SqlState::INTERNAL_ERROR, err_msg);
    }

    out->Reset(count);
    ValidityMask& out_val = out->validity();
    const uint32_t* l_sel = left_fmt->sel;
    const uint32_t* r_sel = right_fmt->sel;
    for (size_t i = 0; i < count; ++i) {
      if (!left_fmt->IsValid(l_sel[i]) || !right_fmt->IsValid(r_sel[i])) {
        out_val.SetInvalid(i);
        continue;
      }
      return Status::Error(SqlState::INTERNAL_ERROR, err_msg);
    }
    return Status::Ok();
  }

  out->Reset(count);
  Int128* __restrict dst = out->GetData<Int128>();
  const Int128* __restrict l = left_fmt->GetData<Int128>();
  const Int128* __restrict r = right_fmt->GetData<Int128>();

  if (left_fmt->all_valid && right_fmt->all_valid) {
    const bool l_flat = (left_vec.vector_type() == VectorType::FLAT);
    const bool r_flat = (right_vec.vector_type() == VectorType::FLAT);
    const bool l_const = (left_vec.vector_type() == VectorType::CONSTANT);
    const bool r_const = (right_vec.vector_type() == VectorType::CONSTANT);

    if (l_flat && r_flat) {
      for (size_t i = 0; i < count; ++i) {
        Status st = EvalNumericArithRow(op, lhs_type, rhs_type, out_type, l[i],
                                        r[i], &dst[i]);
        if (!st.ok()) {
          return st;
        }
      }
      return Status::Ok();
    }
    if (l_flat && r_const) {
      const Int128 rv = r[0];
      for (size_t i = 0; i < count; ++i) {
        Status st = EvalNumericArithRow(op, lhs_type, rhs_type, out_type, l[i],
                                        rv, &dst[i]);
        if (!st.ok()) {
          return st;
        }
      }
      return Status::Ok();
    }
    if (l_const && r_flat) {
      const Int128 lv = l[0];
      for (size_t i = 0; i < count; ++i) {
        Status st = EvalNumericArithRow(op, lhs_type, rhs_type, out_type, lv,
                                        r[i], &dst[i]);
        if (!st.ok()) {
          return st;
        }
      }
      return Status::Ok();
    }

    const uint32_t* l_sel = left_fmt->sel;
    const uint32_t* r_sel = right_fmt->sel;
    for (size_t i = 0; i < count; ++i) {
      Status st = EvalNumericArithRow(op, lhs_type, rhs_type, out_type,
                                      l[l_sel[i]], r[r_sel[i]], &dst[i]);
      if (!st.ok()) {
        return st;
      }
    }
    return Status::Ok();
  }

  ValidityMask& out_val = out->validity();
  const uint32_t* l_sel = left_fmt->sel;
  const uint32_t* r_sel = right_fmt->sel;
  for (size_t i = 0; i < count; ++i) {
    const uint32_t li = l_sel[i];
    const uint32_t ri = r_sel[i];
    if (!left_fmt->IsValid(li) || !right_fmt->IsValid(ri)) {
      out_val.SetInvalid(i);
      continue;
    }
    Status st = EvalNumericArithRow(op, lhs_type, rhs_type, out_type, l[li],
                                    r[ri], &dst[i]);
    if (!st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

Status SelectNumericComparisonBatch(BinaryOp op, const Vector& left_vec,
                                    const Vector& right_vec, size_t count,
                                    UnifiedVectorFormat* left_fmt,
                                    UnifiedVectorFormat* right_fmt,
                                    SelectionVector* sel) {
  if (left_fmt == nullptr || right_fmt == nullptr || sel == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "SelectNumericComparisonBatch requires non-null buffers");
  }

  sel->clear();
  if (count == 0) {
    return Status::Ok();
  }

  if (left_vec.type().id == TypeId::SQL_NULL ||
      right_vec.type().id == TypeId::SQL_NULL ||
      (left_vec.vector_type() == VectorType::CONSTANT && left_vec.IsNull(0)) ||
      (right_vec.vector_type() == VectorType::CONSTANT &&
       right_vec.IsNull(0))) {
    return Status::Ok();
  }

  const LogicalType lhs_type = NormalizeNumericSpec(left_vec.type());
  const LogicalType rhs_type = NormalizeNumericSpec(right_vec.type());

  left_vec.ToUnifiedFormat(count, left_fmt);
  right_vec.ToUnifiedFormat(count, right_fmt);

  if (lhs_type != rhs_type) {
    if (left_fmt->all_valid && right_fmt->all_valid) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "ExpressionExecutor: NUMERIC scale mismatch in comparison");
    }

    const uint32_t* l_sel = left_fmt->sel;
    const uint32_t* r_sel = right_fmt->sel;
    for (size_t i = 0; i < count; ++i) {
      if (left_fmt->IsValid(l_sel[i]) && right_fmt->IsValid(r_sel[i])) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "ExpressionExecutor: NUMERIC scale mismatch in comparison");
      }
    }
    return Status::Ok();
  }

  switch (op) {
    case BinaryOp::EQ:
      SelectNumericCmpLoop(left_vec, right_vec, count, *left_fmt, *right_fmt,
                           sel, [](Int128 a, Int128 b) noexcept { return a == b; });
      return Status::Ok();
    case BinaryOp::NEQ:
      SelectNumericCmpLoop(left_vec, right_vec, count, *left_fmt, *right_fmt,
                           sel, [](Int128 a, Int128 b) noexcept { return a != b; });
      return Status::Ok();
    case BinaryOp::LT:
      SelectNumericCmpLoop(left_vec, right_vec, count, *left_fmt, *right_fmt,
                           sel, [](Int128 a, Int128 b) noexcept { return a < b; });
      return Status::Ok();
    case BinaryOp::LTE:
      SelectNumericCmpLoop(left_vec, right_vec, count, *left_fmt, *right_fmt,
                           sel, [](Int128 a, Int128 b) noexcept { return a <= b; });
      return Status::Ok();
    case BinaryOp::GT:
      SelectNumericCmpLoop(left_vec, right_vec, count, *left_fmt, *right_fmt,
                           sel, [](Int128 a, Int128 b) noexcept { return a > b; });
      return Status::Ok();
    case BinaryOp::GTE:
      SelectNumericCmpLoop(left_vec, right_vec, count, *left_fmt, *right_fmt,
                           sel, [](Int128 a, Int128 b) noexcept { return a >= b; });
      return Status::Ok();
    default:
      break;
  }

  return Status::Error(
      SqlState::INTERNAL_ERROR,
      "SelectNumericComparisonBatch: non-comparison BinaryOp on NUMERIC");
}

}  // namespace rocksql::expr_detail
