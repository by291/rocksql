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
//   - Batch-hoisted arithmetic kernels (`EvalNumericBinaryBatch`): normalize
//     and validate `(precision, scale)` ONCE per batch, switch `BinaryOp` ONCE
//     per batch, eliminate per-row `LogicalType` copies / `operator==` /
//     `Status` returns, use branchless two's-complement `ADD`/`SUB`, and use a
//     3-tier `MUL` dispatcher (exact 128-bit fast path when `p1 + p2 <= out_p`
//     or `p1, p2 <= 18`, 256-bit scale-down with half-away-from-zero rounding).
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
// Compact Error Code & Hoisted Scalar Arithmetic Kernels
// -----------------------------------------------------------------------------
//
// Every hot per-row helper accepts only pre-hoisted integer scalars (zero
// `LogicalType` copies, zero `operator==`, zero `Status` allocations) and
// returns either `bool` (for single-error `ADD`/`SUB`) or `NumericArithErr`.

enum class NumericArithErr : uint8_t {
  OK = 0,
  NUMERIC_OVERFLOW = 1,
  DIV_BY_ZERO = 2,
};

[[nodiscard]] Status NumericArithErrToStatus(NumericArithErr err) {
  switch (err) {
    case NumericArithErr::OK:
      return Status::Ok();
    case NumericArithErr::NUMERIC_OVERFLOW:
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "numeric field overflow");
    case NumericArithErr::DIV_BY_ZERO:
      return Status::Error(SqlState::DIVISION_BY_ZERO, "division by zero");
  }
  return Status::Ok();
}

// Branchless two's-complement `ADD` for `NUMERIC(p, s)` (`1 <= p <= 38`):
// `max_abs = 10^p - 1 < 2^127`, `two_max_abs = 2 * max_abs < 2^128`.
// Because `(2^127 - 1) + max_abs < 2.71e38 < 2^128` never wraps modulo `2^128`
// and `2^127 + max_abs > two_max_abs`, `(UInt128(res) + max_abs) > two_max_abs`
// detects `|res| >= 10^p` across the entire `Int128` domain without branches.
// Combined with `__builtin_add_overflow`, this is exact with zero UB.
inline bool CheckedAddNumeric128(Int128 a, Int128 b, UInt128 max_abs,
                                 UInt128 two_max_abs, Int128* out) noexcept {
  Int128 res = 0;
  const bool signed_ovf = __builtin_add_overflow(a, b, &res);
  const bool range_ovf = (static_cast<UInt128>(res) + max_abs) > two_max_abs;
  *out = res;
  return !(signed_ovf || range_ovf);
}

// Branchless two's-complement `SUB` for `NUMERIC(p, s)` (`1 <= p <= 38`).
inline bool CheckedSubNumeric128(Int128 a, Int128 b, UInt128 max_abs,
                                 UInt128 two_max_abs, Int128* out) noexcept {
  Int128 res = 0;
  const bool signed_ovf = __builtin_sub_overflow(a, b, &res);
  const bool range_ovf = (static_cast<UInt128>(res) + max_abs) > two_max_abs;
  *out = res;
  return !(signed_ovf || range_ovf);
}

// Exact 256-bit `MUL` when `total_scale <= out_s` (no scale-down division).
inline NumericArithErr MulNumericExactNoScaleDown(Int128 l, Int128 r,
                                                  UInt128 out_limit,
                                                  Int128* out_num) noexcept {
  bool neg_l = false;
  bool neg_r = false;
  UInt128 mag_l = 0;
  UInt128 mag_r = 0;
  SplitSignedNumeric(l, &neg_l, &mag_l);
  SplitSignedNumeric(r, &neg_r, &mag_r);

  const UInt256 prod = MulU128ToU256(mag_l, mag_r);
  if (prod.hi != 0 || prod.lo >= out_limit) {
    return NumericArithErr::NUMERIC_OVERFLOW;
  }
  *out_num = JoinSignedNumeric(neg_l != neg_r, prod.lo);
  return NumericArithErr::OK;
}

// Exact 256-bit `MUL` with scale-down by `divisor = 10^excess` (`1 <= excess
// <= 38`) and half-away-from-zero rounding (`2 * rem >= divisor`).
inline NumericArithErr MulNumericScaleDown(Int128 l, Int128 r, UInt128 divisor,
                                           UInt128 out_limit,
                                           Int128* out_num) noexcept {
  bool neg_l = false;
  bool neg_r = false;
  UInt128 mag_l = 0;
  UInt128 mag_r = 0;
  SplitSignedNumeric(l, &neg_l, &mag_l);
  SplitSignedNumeric(r, &neg_r, &mag_r);

  const UInt256 prod = MulU128ToU256(mag_l, mag_r);
  UInt128 q = 0;
  UInt128 rem = 0;
  if (!DivU256ByU128(prod, divisor, &q, &rem)) {
    return NumericArithErr::NUMERIC_OVERFLOW;
  }

  // Enforce precision BEFORE rounding (`q < out_limit <= 10^38 < 2^127`) so
  // `q == 2^128 - 1` can never wrap `UInt128` to 0 on `+ 1`, then re-check
  // after rounding to catch `10^p - 1` rounding up to `10^p`.
  if (q >= out_limit) {
    return NumericArithErr::NUMERIC_OVERFLOW;
  }

  // Round half away from zero (`divisor <= 10^38 < 2^127`, so `2 * rem` never
  // wraps `UInt128`).
  if (UInt128{2} * rem >= divisor) {
    q += UInt128{1};
    if (q >= out_limit) {
      return NumericArithErr::NUMERIC_OVERFLOW;
    }
  }

  *out_num = JoinSignedNumeric(neg_l != neg_r, q);
  return NumericArithErr::OK;
}

// Defensive two-step exact reduction for synthetic `excess > 38` (e.g.,
// `NUMERIC(38, 38) * NUMERIC(38, 38) -> NUMERIC(38, 0)` where `excess == 76`):
//   1. `prod = q1 * d1 + r1`, `d1 = 10^38` (`prod.hi <= 2^126 < 10^38`).
//   2. `q1   = q2 * d2 + r2`, `d2 = 10^(excess - 38)` (`1 <= excess - 38 <= 38`).
// Exact remainder is `r2 * d1 + r1`. Because `d2 = 10^k` (`k >= 1`) is ALWAYS
// even, `2 * r2 == d2` is exact `0.5` (and `r1 > 0` makes it `> 0.5`), while
// `2 * r2 < d2` implies `2 * r2 <= d2 - 2`, so `2 * (r2 * d1 + r1) <= d2 * d1
// - 2 < d2 * d1`. Thus `2 * r2 >= d2` is exact half-away-from-zero rounding.
inline NumericArithErr MulNumericScaleDownLargeExcess(
    Int128 l, Int128 r, uint32_t excess, UInt128 out_limit,
    Int128* out_num) noexcept {
  bool neg_l = false;
  bool neg_r = false;
  UInt128 mag_l = 0;
  UInt128 mag_r = 0;
  SplitSignedNumeric(l, &neg_l, &mag_l);
  SplitSignedNumeric(r, &neg_r, &mag_r);

  const UInt256 prod = MulU128ToU256(mag_l, mag_r);
  UInt128 q1 = 0;
  UInt128 r1 = 0;
  if (!DivU256ByU128(prod, Pow10(38), &q1, &r1)) {
    return NumericArithErr::NUMERIC_OVERFLOW;
  }
  (void)r1;

  const UInt128 d2 = Pow10(excess - 38);
  UInt128 q2 = q1 / d2;
  const UInt128 r2 = q1 % d2;
  if (q2 >= out_limit) {
    return NumericArithErr::NUMERIC_OVERFLOW;
  }
  if (UInt128{2} * r2 >= d2) {
    q2 += UInt128{1};
    if (q2 >= out_limit) {
      return NumericArithErr::NUMERIC_OVERFLOW;
    }
  }

  *out_num = JoinSignedNumeric(neg_l != neg_r, q2);
  return NumericArithErr::OK;
}

// Decimal long-division `(mag_l * 10^shift) / mag_r` with pre-hoisted `shift =
// out_s + rhs_s - lhs_s`, `out_limit = 10^out_p`, `pre_mul_limit =
// 10^(out_p - 1)`, and half-away-from-zero rounding (`2 * rem >= mag_r`).
inline NumericArithErr DivNumericScalar(Int128 l, Int128 r, uint32_t shift,
                                        UInt128 out_limit,
                                        UInt128 pre_mul_limit,
                                        Int128* out_num) noexcept {
  bool neg_l = false;
  bool neg_r = false;
  UInt128 mag_l = 0;
  UInt128 mag_r = 0;
  SplitSignedNumeric(l, &neg_l, &mag_l);
  SplitSignedNumeric(r, &neg_r, &mag_r);

  if (mag_r == 0) {
    return NumericArithErr::DIV_BY_ZERO;
  }

  UInt128 q = mag_l / mag_r;
  UInt128 rem = mag_l % mag_r;
  if (q >= out_limit) {
    return NumericArithErr::NUMERIC_OVERFLOW;
  }

  for (uint32_t step = 0; step < shift; ++step) {
    if (q >= pre_mul_limit) {
      return NumericArithErr::NUMERIC_OVERFLOW;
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

  // Invariant: `q < out_limit <= 10^38 < 2^127` and `rem < mag_r <= 2^127`,
  // so neither `2 * rem` nor `q + 1` can wrap `UInt128`.
  if (q >= out_limit) {
    return NumericArithErr::NUMERIC_OVERFLOW;
  }
  if (UInt128{2} * rem >= mag_r) {
    q += UInt128{1};
    if (q >= out_limit) {
      return NumericArithErr::NUMERIC_OVERFLOW;
    }
  }

  *out_num = JoinSignedNumeric(neg_l != neg_r, q);
  return NumericArithErr::OK;
}

// Modulo on scale-aligned operands (`s1 == s2 == out_s`), guarding `r == 0` and
// `INT128_MIN % -1` signed UB on synthetic out-of-range inputs.
inline NumericArithErr ModNumericScalar(Int128 l, Int128 r,
                                        Int128* out_num) noexcept {
  if (r == 0) {
    return NumericArithErr::DIV_BY_ZERO;
  }
  if (r == Int128{-1}) {
    *out_num = 0;
    return NumericArithErr::OK;
  }
  *out_num = l % r;
  return NumericArithErr::OK;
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

  if (op != BinaryOp::ADD && op != BinaryOp::SUB && op != BinaryOp::MUL &&
      op != BinaryOp::DIV && op != BinaryOp::MOD) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ExpressionExecutor: unexpected BinaryOp on NUMERIC");
  }

  if (lhs_type.id != TypeId::NUMERIC || rhs_type.id != TypeId::NUMERIC ||
      out_type.id != TypeId::NUMERIC ||
      !LogicalType::IsValidNumericSpec(lhs_type.precision, lhs_type.scale) ||
      !LogicalType::IsValidNumericSpec(rhs_type.precision, rhs_type.scale) ||
      !LogicalType::IsValidNumericSpec(out_type.precision, out_type.scale)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ExpressionExecutor: invalid NUMERIC precision/scale specification");
  }

  const UInt128 out_limit = Pow10(out_type.precision);
  const UInt128 out_max_abs = out_limit - UInt128{1};
  const UInt128 out_two_max_abs = out_max_abs + out_max_abs;

  switch (op) {
    case BinaryOp::ADD:
      if (lhs_type != rhs_type || lhs_type != out_type) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "ExpressionExecutor: NUMERIC scale mismatch in +/-");
      }
      return CheckedAddNumeric128(l, r, out_max_abs, out_two_max_abs, out_num)
                 ? Status::Ok()
                 : NumericArithErrToStatus(NumericArithErr::NUMERIC_OVERFLOW);

    case BinaryOp::SUB:
      if (lhs_type != rhs_type || lhs_type != out_type) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "ExpressionExecutor: NUMERIC scale mismatch in +/-");
      }
      return CheckedSubNumeric128(l, r, out_max_abs, out_two_max_abs, out_num)
                 ? Status::Ok()
                 : NumericArithErrToStatus(NumericArithErr::NUMERIC_OVERFLOW);

    case BinaryOp::MUL: {
      const uint32_t total_scale =
          static_cast<uint32_t>(lhs_type.scale) + rhs_type.scale;
      if (total_scale <= out_type.scale) {
        return NumericArithErrToStatus(
            MulNumericExactNoScaleDown(l, r, out_limit, out_num));
      }
      const uint32_t excess = total_scale - out_type.scale;
      if (excess <= 38) {
        return NumericArithErrToStatus(
            MulNumericScaleDown(l, r, Pow10(excess), out_limit, out_num));
      }
      return NumericArithErrToStatus(
          MulNumericScaleDownLargeExcess(l, r, excess, out_limit, out_num));
    }

    case BinaryOp::DIV: {
      if (static_cast<uint32_t>(out_type.scale) + rhs_type.scale <
          lhs_type.scale) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "ExpressionExecutor: invalid NUMERIC division scale");
      }
      const uint32_t shift = static_cast<uint32_t>(out_type.scale) +
                             rhs_type.scale - lhs_type.scale;
      return NumericArithErrToStatus(DivNumericScalar(
          l, r, shift, out_limit, Pow10(out_type.precision - 1), out_num));
    }

    case BinaryOp::MOD:
      if (lhs_type != rhs_type || lhs_type != out_type) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "ExpressionExecutor: NUMERIC scale mismatch in modulo");
      }
      return NumericArithErrToStatus(ModNumericScalar(l, r, out_num));

    default:
      break;
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "ExpressionExecutor: unexpected BinaryOp on NUMERIC");
}

namespace {

// Preserves PostgreSQL NULL-before-error semantics for batch-level validation
// failures (mismatched scales, invalid specs, invalid division scales): fails
// immediately when `all_valid`, or on nullable batches fills NULLs and fails
// ONLY when an actual non-NULL `(lhs, rhs)` pair is encountered.
Status FailWithNullBeforeError(size_t count,
                               const UnifiedVectorFormat& left_fmt,
                               const UnifiedVectorFormat& right_fmt,
                               Vector* out, SqlState state, const char* msg) {
  if (left_fmt.all_valid && right_fmt.all_valid) {
    return Status::Error(state, msg);
  }

  out->Reset(count);
  ValidityMask& out_val = out->validity();
  const uint32_t* l_sel = left_fmt.sel;
  const uint32_t* r_sel = right_fmt.sel;
  for (size_t i = 0; i < count; ++i) {
    if (!left_fmt.IsValid(l_sel[i]) || !right_fmt.IsValid(r_sel[i])) {
      out_val.SetInvalid(i);
      continue;
    }
    return Status::Error(state, msg);
  }
  return Status::Ok();
}

// Batch-hoisted layout runner for single-error (`NUMERIC_OUT_OF_RANGE`) ops
// (`ADD`, `SUB`): accumulates `uint8_t overflow` branchlessly across all
// `all_valid` layouts (`FLAT+FLAT`, `FLAT+CONST`, `CONST+FLAT`, `DICTIONARY`)
// and enforces strict NULL-before-error on nullable batches.
template <typename BoolOpFn>
Status EvalNumericArithOverflowLoop(const Vector& left_vec,
                                    const Vector& right_vec, size_t count,
                                    const UnifiedVectorFormat& left_fmt,
                                    const UnifiedVectorFormat& right_fmt,
                                    Vector* out, BoolOpFn&& op_fn) {
  out->Reset(count);
  Int128* __restrict dst = out->GetData<Int128>();
  const Int128* __restrict l = left_fmt.GetData<Int128>();
  const Int128* __restrict r = right_fmt.GetData<Int128>();

  if (left_fmt.all_valid && right_fmt.all_valid) {
    const bool l_flat = (left_vec.vector_type() == VectorType::FLAT);
    const bool r_flat = (right_vec.vector_type() == VectorType::FLAT);
    const bool l_const = (left_vec.vector_type() == VectorType::CONSTANT);
    const bool r_const = (right_vec.vector_type() == VectorType::CONSTANT);

    uint8_t overflow = 0;
    if (l_flat && r_flat) {
      for (size_t i = 0; i < count; ++i) {
        overflow |= static_cast<uint8_t>(!op_fn(l[i], r[i], &dst[i]));
      }
    } else if (l_flat && r_const) {
      const Int128 rv = r[0];
      for (size_t i = 0; i < count; ++i) {
        overflow |= static_cast<uint8_t>(!op_fn(l[i], rv, &dst[i]));
      }
    } else if (l_const && r_flat) {
      const Int128 lv = l[0];
      for (size_t i = 0; i < count; ++i) {
        overflow |= static_cast<uint8_t>(!op_fn(lv, r[i], &dst[i]));
      }
    } else {
      const uint32_t* l_sel = left_fmt.sel;
      const uint32_t* r_sel = right_fmt.sel;
      for (size_t i = 0; i < count; ++i) {
        overflow |=
            static_cast<uint8_t>(!op_fn(l[l_sel[i]], r[r_sel[i]], &dst[i]));
      }
    }
    return (overflow != 0)
               ? NumericArithErrToStatus(NumericArithErr::NUMERIC_OVERFLOW)
               : Status::Ok();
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
    if (!op_fn(l[li], r[ri], &dst[i])) {
      return NumericArithErrToStatus(NumericArithErr::NUMERIC_OVERFLOW);
    }
  }
  return Status::Ok();
}

// Batch-hoisted layout runner for `NumericArithErr`-returning scalar kernels
// (`MUL` Tier-2b, `MUL` Tier-3, `DIV`, `MOD`): zero `LogicalType` copies and
// zero per-row `Status` objects inside the hot loop.
template <typename ErrOpFn>
Status EvalNumericArithErrLoop(const Vector& left_vec, const Vector& right_vec,
                               size_t count,
                               const UnifiedVectorFormat& left_fmt,
                               const UnifiedVectorFormat& right_fmt,
                               Vector* out, ErrOpFn&& op_fn) {
  out->Reset(count);
  Int128* __restrict dst = out->GetData<Int128>();
  const Int128* __restrict l = left_fmt.GetData<Int128>();
  const Int128* __restrict r = right_fmt.GetData<Int128>();

  if (left_fmt.all_valid && right_fmt.all_valid) {
    const bool l_flat = (left_vec.vector_type() == VectorType::FLAT);
    const bool r_flat = (right_vec.vector_type() == VectorType::FLAT);
    const bool l_const = (left_vec.vector_type() == VectorType::CONSTANT);
    const bool r_const = (right_vec.vector_type() == VectorType::CONSTANT);

    if (l_flat && r_flat) {
      for (size_t i = 0; i < count; ++i) {
        const NumericArithErr err = op_fn(l[i], r[i], &dst[i]);
        if (err != NumericArithErr::OK) {
          return NumericArithErrToStatus(err);
        }
      }
      return Status::Ok();
    }
    if (l_flat && r_const) {
      const Int128 rv = r[0];
      for (size_t i = 0; i < count; ++i) {
        const NumericArithErr err = op_fn(l[i], rv, &dst[i]);
        if (err != NumericArithErr::OK) {
          return NumericArithErrToStatus(err);
        }
      }
      return Status::Ok();
    }
    if (l_const && r_flat) {
      const Int128 lv = l[0];
      for (size_t i = 0; i < count; ++i) {
        const NumericArithErr err = op_fn(lv, r[i], &dst[i]);
        if (err != NumericArithErr::OK) {
          return NumericArithErrToStatus(err);
        }
      }
      return Status::Ok();
    }

    const uint32_t* l_sel = left_fmt.sel;
    const uint32_t* r_sel = right_fmt.sel;
    for (size_t i = 0; i < count; ++i) {
      const NumericArithErr err = op_fn(l[l_sel[i]], r[r_sel[i]], &dst[i]);
      if (err != NumericArithErr::OK) {
        return NumericArithErrToStatus(err);
      }
    }
    return Status::Ok();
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
    const NumericArithErr err = op_fn(l[li], r[ri], &dst[i]);
    if (err != NumericArithErr::OK) {
      return NumericArithErrToStatus(err);
    }
  }
  return Status::Ok();
}

// Tier-1 `MUL` (`total_scale <= out_s && lhs_p + rhs_p <= out_p`):
// Whenever `|lv| < 10^lhs_p` and `|rv| < 10^rhs_p` (`inputs_ok`), the exact
// product satisfies `|lv * rv| < 10^(lhs_p + rhs_p) <= 10^out_p <= 10^38 <
// 2^127`, so unsigned 128-bit multiplication cast to `Int128` is exact with
// zero UB, zero sign-splitting, and zero 256-bit arithmetic. If a synthetic
// test supplies an out-of-range raw `Int128`, `fallback_needed != 0` triggers
// an exact 256-bit re-pass so `x * 0 == 0` and overflow match bit-identically.
Status EvalNumericMulTier1Batch(const Vector& left_vec, const Vector& right_vec,
                                size_t count,
                                const UnifiedVectorFormat& left_fmt,
                                const UnifiedVectorFormat& right_fmt,
                                uint8_t lhs_p, uint8_t rhs_p, UInt128 out_limit,
                                Vector* out) {
  const UInt128 lhs_max = Pow10(lhs_p) - UInt128{1};
  const UInt128 lhs_two_max = lhs_max + lhs_max;
  const UInt128 rhs_max = Pow10(rhs_p) - UInt128{1};
  const UInt128 rhs_two_max = rhs_max + rhs_max;

  out->Reset(count);
  Int128* __restrict dst = out->GetData<Int128>();
  const Int128* __restrict l = left_fmt.GetData<Int128>();
  const Int128* __restrict r = right_fmt.GetData<Int128>();

  if (left_fmt.all_valid && right_fmt.all_valid) {
    const bool l_flat = (left_vec.vector_type() == VectorType::FLAT);
    const bool r_flat = (right_vec.vector_type() == VectorType::FLAT);
    const bool l_const = (left_vec.vector_type() == VectorType::CONSTANT);
    const bool r_const = (right_vec.vector_type() == VectorType::CONSTANT);

    uint8_t fallback_needed = 0;
    if (l_flat && r_flat) {
      for (size_t i = 0; i < count; ++i) {
        const Int128 lv = l[i];
        const Int128 rv = r[i];
        const bool inputs_ok =
            ((static_cast<UInt128>(lv) + lhs_max) <= lhs_two_max) &
            ((static_cast<UInt128>(rv) + rhs_max) <= rhs_two_max);
        dst[i] = static_cast<Int128>(static_cast<UInt128>(lv) *
                                     static_cast<UInt128>(rv));
        fallback_needed |= static_cast<uint8_t>(!inputs_ok);
      }
    } else if (l_flat && r_const) {
      const Int128 rv = r[0];
      const bool rhs_ok = (static_cast<UInt128>(rv) + rhs_max) <= rhs_two_max;
      for (size_t i = 0; i < count; ++i) {
        const Int128 lv = l[i];
        const bool inputs_ok =
            rhs_ok & ((static_cast<UInt128>(lv) + lhs_max) <= lhs_two_max);
        dst[i] = static_cast<Int128>(static_cast<UInt128>(lv) *
                                     static_cast<UInt128>(rv));
        fallback_needed |= static_cast<uint8_t>(!inputs_ok);
      }
    } else if (l_const && r_flat) {
      const Int128 lv = l[0];
      const bool lhs_ok = (static_cast<UInt128>(lv) + lhs_max) <= lhs_two_max;
      for (size_t i = 0; i < count; ++i) {
        const Int128 rv = r[i];
        const bool inputs_ok =
            lhs_ok & ((static_cast<UInt128>(rv) + rhs_max) <= rhs_two_max);
        dst[i] = static_cast<Int128>(static_cast<UInt128>(lv) *
                                     static_cast<UInt128>(rv));
        fallback_needed |= static_cast<uint8_t>(!inputs_ok);
      }
    } else {
      const uint32_t* l_sel = left_fmt.sel;
      const uint32_t* r_sel = right_fmt.sel;
      for (size_t i = 0; i < count; ++i) {
        const Int128 lv = l[l_sel[i]];
        const Int128 rv = r[r_sel[i]];
        const bool inputs_ok =
            ((static_cast<UInt128>(lv) + lhs_max) <= lhs_two_max) &
            ((static_cast<UInt128>(rv) + rhs_max) <= rhs_two_max);
        dst[i] = static_cast<Int128>(static_cast<UInt128>(lv) *
                                     static_cast<UInt128>(rv));
        fallback_needed |= static_cast<uint8_t>(!inputs_ok);
      }
    }

    if (fallback_needed == 0) {
      return Status::Ok();
    }

    // Rare exact 256-bit re-pass for synthetic out-of-range raw inputs.
    const uint32_t* l_sel = left_fmt.sel;
    const uint32_t* r_sel = right_fmt.sel;
    for (size_t i = 0; i < count; ++i) {
      const NumericArithErr err = MulNumericExactNoScaleDown(
          l[l_sel[i]], r[r_sel[i]], out_limit, &dst[i]);
      if (err != NumericArithErr::OK) {
        return NumericArithErrToStatus(err);
      }
    }
    return Status::Ok();
  }

  ValidityMask& out_val = out->validity();
  const uint32_t* l_sel = left_fmt.sel;
  const uint32_t* r_sel = right_fmt.sel;
  uint8_t fallback_needed = 0;
  for (size_t i = 0; i < count; ++i) {
    const uint32_t li = l_sel[i];
    const uint32_t ri = r_sel[i];
    // Strict NULL-before-error: check validity BEFORE inspecting `inputs_ok`
    // so garbage payloads in NULL slots never trigger fallback or errors.
    if (!left_fmt.IsValid(li) || !right_fmt.IsValid(ri)) {
      out_val.SetInvalid(i);
      continue;
    }
    const Int128 lv = l[li];
    const Int128 rv = r[ri];
    const bool inputs_ok =
        ((static_cast<UInt128>(lv) + lhs_max) <= lhs_two_max) &
        ((static_cast<UInt128>(rv) + rhs_max) <= rhs_two_max);
    dst[i] = static_cast<Int128>(static_cast<UInt128>(lv) *
                                 static_cast<UInt128>(rv));
    fallback_needed |= static_cast<uint8_t>(!inputs_ok);
  }

  if (fallback_needed == 0) {
    return Status::Ok();
  }

  for (size_t i = 0; i < count; ++i) {
    const uint32_t li = l_sel[i];
    const uint32_t ri = r_sel[i];
    if (!left_fmt.IsValid(li) || !right_fmt.IsValid(ri)) {
      continue;
    }
    const NumericArithErr err =
        MulNumericExactNoScaleDown(l[li], r[ri], out_limit, &dst[i]);
    if (err != NumericArithErr::OK) {
      return NumericArithErrToStatus(err);
    }
  }
  return Status::Ok();
}

// Tier-2a `MUL` (`total_scale <= out_s && lhs_p + rhs_p > out_p && lhs_p <= 18
// && rhs_p <= 18`): whenever `inputs_ok` holds, `|lv * rv| < 10^36 < 2^127`,
// so unsigned 128-bit multiplication is exact and precision overflow is tested
// branchlessly via `(UInt128(prod) + out_max_abs) > out_two_max_abs`.
Status EvalNumericMulTier2SmallBatch(const Vector& left_vec,
                                     const Vector& right_vec, size_t count,
                                     const UnifiedVectorFormat& left_fmt,
                                     const UnifiedVectorFormat& right_fmt,
                                     uint8_t lhs_p, uint8_t rhs_p,
                                     UInt128 out_limit, UInt128 out_max_abs,
                                     UInt128 out_two_max_abs, Vector* out) {
  const UInt128 lhs_max = Pow10(lhs_p) - UInt128{1};
  const UInt128 lhs_two_max = lhs_max + lhs_max;
  const UInt128 rhs_max = Pow10(rhs_p) - UInt128{1};
  const UInt128 rhs_two_max = rhs_max + rhs_max;

  out->Reset(count);
  Int128* __restrict dst = out->GetData<Int128>();
  const Int128* __restrict l = left_fmt.GetData<Int128>();
  const Int128* __restrict r = right_fmt.GetData<Int128>();

  if (left_fmt.all_valid && right_fmt.all_valid) {
    const bool l_flat = (left_vec.vector_type() == VectorType::FLAT);
    const bool r_flat = (right_vec.vector_type() == VectorType::FLAT);
    const bool l_const = (left_vec.vector_type() == VectorType::CONSTANT);
    const bool r_const = (right_vec.vector_type() == VectorType::CONSTANT);

    uint8_t fallback_needed = 0;
    uint8_t overflow = 0;
    if (l_flat && r_flat) {
      for (size_t i = 0; i < count; ++i) {
        const Int128 lv = l[i];
        const Int128 rv = r[i];
        const bool inputs_ok =
            ((static_cast<UInt128>(lv) + lhs_max) <= lhs_two_max) &
            ((static_cast<UInt128>(rv) + rhs_max) <= rhs_two_max);
        const Int128 prod = static_cast<Int128>(static_cast<UInt128>(lv) *
                                                static_cast<UInt128>(rv));
        dst[i] = prod;
        fallback_needed |= static_cast<uint8_t>(!inputs_ok);
        overflow |= static_cast<uint8_t>(
            (static_cast<UInt128>(prod) + out_max_abs) > out_two_max_abs);
      }
    } else if (l_flat && r_const) {
      const Int128 rv = r[0];
      const bool rhs_ok = (static_cast<UInt128>(rv) + rhs_max) <= rhs_two_max;
      for (size_t i = 0; i < count; ++i) {
        const Int128 lv = l[i];
        const bool inputs_ok =
            rhs_ok & ((static_cast<UInt128>(lv) + lhs_max) <= lhs_two_max);
        const Int128 prod = static_cast<Int128>(static_cast<UInt128>(lv) *
                                                static_cast<UInt128>(rv));
        dst[i] = prod;
        fallback_needed |= static_cast<uint8_t>(!inputs_ok);
        overflow |= static_cast<uint8_t>(
            (static_cast<UInt128>(prod) + out_max_abs) > out_two_max_abs);
      }
    } else if (l_const && r_flat) {
      const Int128 lv = l[0];
      const bool lhs_ok = (static_cast<UInt128>(lv) + lhs_max) <= lhs_two_max;
      for (size_t i = 0; i < count; ++i) {
        const Int128 rv = r[i];
        const bool inputs_ok =
            lhs_ok & ((static_cast<UInt128>(rv) + rhs_max) <= rhs_two_max);
        const Int128 prod = static_cast<Int128>(static_cast<UInt128>(lv) *
                                                static_cast<UInt128>(rv));
        dst[i] = prod;
        fallback_needed |= static_cast<uint8_t>(!inputs_ok);
        overflow |= static_cast<uint8_t>(
            (static_cast<UInt128>(prod) + out_max_abs) > out_two_max_abs);
      }
    } else {
      const uint32_t* l_sel = left_fmt.sel;
      const uint32_t* r_sel = right_fmt.sel;
      for (size_t i = 0; i < count; ++i) {
        const Int128 lv = l[l_sel[i]];
        const Int128 rv = r[r_sel[i]];
        const bool inputs_ok =
            ((static_cast<UInt128>(lv) + lhs_max) <= lhs_two_max) &
            ((static_cast<UInt128>(rv) + rhs_max) <= rhs_two_max);
        const Int128 prod = static_cast<Int128>(static_cast<UInt128>(lv) *
                                                static_cast<UInt128>(rv));
        dst[i] = prod;
        fallback_needed |= static_cast<uint8_t>(!inputs_ok);
        overflow |= static_cast<uint8_t>(
            (static_cast<UInt128>(prod) + out_max_abs) > out_two_max_abs);
      }
    }

    if (fallback_needed != 0) {
      const uint32_t* l_sel = left_fmt.sel;
      const uint32_t* r_sel = right_fmt.sel;
      for (size_t i = 0; i < count; ++i) {
        const NumericArithErr err = MulNumericExactNoScaleDown(
            l[l_sel[i]], r[r_sel[i]], out_limit, &dst[i]);
        if (err != NumericArithErr::OK) {
          return NumericArithErrToStatus(err);
        }
      }
      return Status::Ok();
    }
    return (overflow != 0)
               ? NumericArithErrToStatus(NumericArithErr::NUMERIC_OVERFLOW)
               : Status::Ok();
  }

  ValidityMask& out_val = out->validity();
  const uint32_t* l_sel = left_fmt.sel;
  const uint32_t* r_sel = right_fmt.sel;
  uint8_t fallback_needed = 0;
  uint8_t overflow = 0;
  for (size_t i = 0; i < count; ++i) {
    const uint32_t li = l_sel[i];
    const uint32_t ri = r_sel[i];
    if (!left_fmt.IsValid(li) || !right_fmt.IsValid(ri)) {
      out_val.SetInvalid(i);
      continue;
    }
    const Int128 lv = l[li];
    const Int128 rv = r[ri];
    const bool inputs_ok =
        ((static_cast<UInt128>(lv) + lhs_max) <= lhs_two_max) &
        ((static_cast<UInt128>(rv) + rhs_max) <= rhs_two_max);
    const Int128 prod = static_cast<Int128>(static_cast<UInt128>(lv) *
                                            static_cast<UInt128>(rv));
    dst[i] = prod;
    fallback_needed |= static_cast<uint8_t>(!inputs_ok);
    overflow |= static_cast<uint8_t>(
        (static_cast<UInt128>(prod) + out_max_abs) > out_two_max_abs);
  }

  if (fallback_needed != 0) {
    for (size_t i = 0; i < count; ++i) {
      const uint32_t li = l_sel[i];
      const uint32_t ri = r_sel[i];
      if (!left_fmt.IsValid(li) || !right_fmt.IsValid(ri)) {
        continue;
      }
      const NumericArithErr err =
          MulNumericExactNoScaleDown(l[li], r[ri], out_limit, &dst[i]);
      if (err != NumericArithErr::OK) {
        return NumericArithErrToStatus(err);
      }
    }
    return Status::Ok();
  }
  return (overflow != 0)
             ? NumericArithErrToStatus(NumericArithErr::NUMERIC_OVERFLOW)
             : Status::Ok();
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
      return FailWithNullBeforeError(
          count, *left_fmt, *right_fmt, out, SqlState::INTERNAL_ERROR,
          "ExpressionExecutor: NUMERIC scale mismatch in comparison");
    }

    switch (op) {
      case BinaryOp::EQ:
        EvalNumericCmpLoop(left_vec, right_vec, count, *left_fmt, *right_fmt,
                           out,
                           [](Int128 a, Int128 b) noexcept { return a == b; });
        return Status::Ok();
      case BinaryOp::NEQ:
        EvalNumericCmpLoop(left_vec, right_vec, count, *left_fmt, *right_fmt,
                           out,
                           [](Int128 a, Int128 b) noexcept { return a != b; });
        return Status::Ok();
      case BinaryOp::LT:
        EvalNumericCmpLoop(left_vec, right_vec, count, *left_fmt, *right_fmt,
                           out,
                           [](Int128 a, Int128 b) noexcept { return a < b; });
        return Status::Ok();
      case BinaryOp::LTE:
        EvalNumericCmpLoop(left_vec, right_vec, count, *left_fmt, *right_fmt,
                           out,
                           [](Int128 a, Int128 b) noexcept { return a <= b; });
        return Status::Ok();
      case BinaryOp::GT:
        EvalNumericCmpLoop(left_vec, right_vec, count, *left_fmt, *right_fmt,
                           out,
                           [](Int128 a, Int128 b) noexcept { return a > b; });
        return Status::Ok();
      case BinaryOp::GTE:
        EvalNumericCmpLoop(left_vec, right_vec, count, *left_fmt, *right_fmt,
                           out,
                           [](Int128 a, Int128 b) noexcept { return a >= b; });
        return Status::Ok();
      default:
        break;
    }
  }

  // ---------------------------------------------------------------------------
  // 2. NUMERIC Arithmetic (`+`, `-`, `*`, `/`, `%`) — Hoisted Once Per Batch
  // ---------------------------------------------------------------------------
  if (op != BinaryOp::ADD && op != BinaryOp::SUB && op != BinaryOp::MUL &&
      op != BinaryOp::DIV && op != BinaryOp::MOD) {
    return FailWithNullBeforeError(
        count, *left_fmt, *right_fmt, out, SqlState::INTERNAL_ERROR,
        "ExpressionExecutor: unexpected BinaryOp on NUMERIC");
  }

  // Validate normalized `(precision, scale)` ONCE per batch (preserving
  // NULL-before-error) so `kPow10[0..38]` and `Pow10(out_p - 1)` can never
  // index out of bounds even on malformed synthetic inputs.
  if (lhs_type.id != TypeId::NUMERIC || rhs_type.id != TypeId::NUMERIC ||
      out_type.id != TypeId::NUMERIC ||
      !LogicalType::IsValidNumericSpec(lhs_type.precision, lhs_type.scale) ||
      !LogicalType::IsValidNumericSpec(rhs_type.precision, rhs_type.scale) ||
      !LogicalType::IsValidNumericSpec(out_type.precision, out_type.scale)) {
    return FailWithNullBeforeError(
        count, *left_fmt, *right_fmt, out, SqlState::INTERNAL_ERROR,
        "ExpressionExecutor: invalid NUMERIC precision/scale specification");
  }

  const uint8_t lhs_p = lhs_type.precision;
  const uint8_t lhs_s = lhs_type.scale;
  const uint8_t rhs_p = rhs_type.precision;
  const uint8_t rhs_s = rhs_type.scale;
  const uint8_t out_p = out_type.precision;
  const uint8_t out_s = out_type.scale;
  const UInt128 out_limit = Pow10(out_p);
  const UInt128 out_max_abs = out_limit - UInt128{1};
  const UInt128 out_two_max_abs = out_max_abs + out_max_abs;

  switch (op) {
    case BinaryOp::ADD:
      if (lhs_type != rhs_type || lhs_type != out_type) {
        return FailWithNullBeforeError(
            count, *left_fmt, *right_fmt, out, SqlState::INTERNAL_ERROR,
            "ExpressionExecutor: NUMERIC scale mismatch in +/-");
      }
      return EvalNumericArithOverflowLoop(
          left_vec, right_vec, count, *left_fmt, *right_fmt, out,
          [out_max_abs, out_two_max_abs](Int128 lv, Int128 rv,
                                         Int128* dst) noexcept {
            return CheckedAddNumeric128(lv, rv, out_max_abs, out_two_max_abs,
                                        dst);
          });

    case BinaryOp::SUB:
      if (lhs_type != rhs_type || lhs_type != out_type) {
        return FailWithNullBeforeError(
            count, *left_fmt, *right_fmt, out, SqlState::INTERNAL_ERROR,
            "ExpressionExecutor: NUMERIC scale mismatch in +/-");
      }
      return EvalNumericArithOverflowLoop(
          left_vec, right_vec, count, *left_fmt, *right_fmt, out,
          [out_max_abs, out_two_max_abs](Int128 lv, Int128 rv,
                                         Int128* dst) noexcept {
            return CheckedSubNumeric128(lv, rv, out_max_abs, out_two_max_abs,
                                        dst);
          });

    case BinaryOp::MUL: {
      const uint32_t total_scale = static_cast<uint32_t>(lhs_s) + rhs_s;
      if (total_scale <= out_s) {
        if (static_cast<uint32_t>(lhs_p) + rhs_p <= out_p) {
          // Tier 1: guaranteed exact 128-bit product without overflow whenever
          // inputs satisfy their declared precisions.
          return EvalNumericMulTier1Batch(left_vec, right_vec, count, *left_fmt,
                                          *right_fmt, lhs_p, rhs_p, out_limit,
                                          out);
        }
        if (lhs_p <= 18 && rhs_p <= 18) {
          // Tier 2a: exact 128-bit product (< 10^36 < 2^127) + branchless range
          // check against `10^out_p - 1`.
          return EvalNumericMulTier2SmallBatch(
              left_vec, right_vec, count, *left_fmt, *right_fmt, lhs_p, rhs_p,
              out_limit, out_max_abs, out_two_max_abs, out);
        }
        // Tier 2b: high-precision exact 256-bit product with hoisted `out_limit`.
        return EvalNumericArithErrLoop(
            left_vec, right_vec, count, *left_fmt, *right_fmt, out,
            [out_limit](Int128 lv, Int128 rv, Int128* dst) noexcept {
              return MulNumericExactNoScaleDown(lv, rv, out_limit, dst);
            });
      }

      // Tier 3: scale-down by `10^(total_scale - out_s)` with half-away-from-0
      // rounding, including defensive two-step reduction for `excess > 38`.
      const uint32_t excess = total_scale - out_s;
      if (excess <= 38) {
        const UInt128 divisor = Pow10(excess);
        return EvalNumericArithErrLoop(
            left_vec, right_vec, count, *left_fmt, *right_fmt, out,
            [divisor, out_limit](Int128 lv, Int128 rv, Int128* dst) noexcept {
              return MulNumericScaleDown(lv, rv, divisor, out_limit, dst);
            });
      }
      return EvalNumericArithErrLoop(
          left_vec, right_vec, count, *left_fmt, *right_fmt, out,
          [excess, out_limit](Int128 lv, Int128 rv, Int128* dst) noexcept {
            return MulNumericScaleDownLargeExcess(lv, rv, excess, out_limit,
                                                  dst);
          });
    }

    case BinaryOp::DIV: {
      if (static_cast<uint32_t>(out_s) + rhs_s < lhs_s) {
        return FailWithNullBeforeError(
            count, *left_fmt, *right_fmt, out, SqlState::INTERNAL_ERROR,
            "ExpressionExecutor: invalid NUMERIC division scale");
      }
      const uint32_t shift = static_cast<uint32_t>(out_s) + rhs_s - lhs_s;
      const UInt128 pre_mul_limit = Pow10(out_p - 1);
      return EvalNumericArithErrLoop(
          left_vec, right_vec, count, *left_fmt, *right_fmt, out,
          [shift, out_limit, pre_mul_limit](Int128 lv, Int128 rv,
                                            Int128* dst) noexcept {
            return DivNumericScalar(lv, rv, shift, out_limit, pre_mul_limit,
                                    dst);
          });
    }

    case BinaryOp::MOD:
      if (lhs_type != rhs_type || lhs_type != out_type) {
        return FailWithNullBeforeError(
            count, *left_fmt, *right_fmt, out, SqlState::INTERNAL_ERROR,
            "ExpressionExecutor: NUMERIC scale mismatch in modulo");
      }
      return EvalNumericArithErrLoop(
          left_vec, right_vec, count, *left_fmt, *right_fmt, out,
          [](Int128 lv, Int128 rv, Int128* dst) noexcept {
            return ModNumericScalar(lv, rv, dst);
          });

    default:
      break;
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "ExpressionExecutor: unexpected BinaryOp on NUMERIC");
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
                           sel,
                           [](Int128 a, Int128 b) noexcept { return a == b; });
      return Status::Ok();
    case BinaryOp::NEQ:
      SelectNumericCmpLoop(left_vec, right_vec, count, *left_fmt, *right_fmt,
                           sel,
                           [](Int128 a, Int128 b) noexcept { return a != b; });
      return Status::Ok();
    case BinaryOp::LT:
      SelectNumericCmpLoop(left_vec, right_vec, count, *left_fmt, *right_fmt,
                           sel,
                           [](Int128 a, Int128 b) noexcept { return a < b; });
      return Status::Ok();
    case BinaryOp::LTE:
      SelectNumericCmpLoop(left_vec, right_vec, count, *left_fmt, *right_fmt,
                           sel,
                           [](Int128 a, Int128 b) noexcept { return a <= b; });
      return Status::Ok();
    case BinaryOp::GT:
      SelectNumericCmpLoop(left_vec, right_vec, count, *left_fmt, *right_fmt,
                           sel,
                           [](Int128 a, Int128 b) noexcept { return a > b; });
      return Status::Ok();
    case BinaryOp::GTE:
      SelectNumericCmpLoop(left_vec, right_vec, count, *left_fmt, *right_fmt,
                           sel,
                           [](Int128 a, Int128 b) noexcept { return a >= b; });
      return Status::Ok();
    default:
      break;
  }

  return Status::Error(
      SqlState::INTERNAL_ERROR,
      "SelectNumericComparisonBatch: non-comparison BinaryOp on NUMERIC");
}

}  // namespace rocksql::expr_detail
