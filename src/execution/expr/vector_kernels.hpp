#pragma once

// =============================================================================
// execution/expr/vector_kernels.hpp — Portable SIMD-Friendly Vector Kernels
// =============================================================================
//
// Header-only internal templates implementing hoisted unary, binary arithmetic,
// binary comparison, `TEXT`/`BYTEA` `CONCAT`, and `IS [NOT] DISTINCT FROM`
// kernels for RockSQL's ExpressionExecutor.
//
// Design Principles:
//   - Hoist `(TypeId, Op, Layout, AllValid)` dispatch strictly OUTSIDE inner
//     row loops so `FLAT+FLAT`, `FLAT+CONST`, and `CONST+FLAT` (`all_valid`)
//     execute contiguous `const T* __restrict` loops that Clang/GCC cleanly
//     auto-vectorize for ARM64 NEON and x86_64 AVX2 without `#ifdef` intrinsics.
//   - Write outputs directly via `out->GetData<OutT>()` and `out->validity()`
//     once per batch (eliminating per-row `DetachForWrite()` and `std::get_if`).
//   - Preserve 100% PostgreSQL semantic parity:
//       * Checked integer overflow (`22003`) via bit-accumulated `uint8_t` flags
//       * Division/modulo by zero (`22012`), `INT_MIN / -1` (`22003`),
//         `INT_MIN % -1 == 0`, and NULL-before-error (`NULL / 0 -> NULL`)
//       * `FLOAT8` finite-to-infinite overflow (`22003`) and PG total ordering
//         (`-Inf < finite < +Inf < NaN`, `-0.0 == +0.0`, `NaN == NaN`) via an
//         auto-vectorized `has_nan` scan gating the pure IEEE SIMD path
//       * Upfront `TypeId::SQL_NULL` (`std::monostate`) handling before touching
//         typed payload pointers
//
// Visibility Invariant:
//   Private to `src/execution/expression_executor.cpp` and unit tests. MUST
//   NEVER be included from `src/execution/expression_executor.hpp`.
// =============================================================================

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>

#include "common/base/expr_enums.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/validity_mask.hpp"
#include "common/vector/vector.hpp"
#include "execution/expr/expr_internal.hpp"

namespace rocksql::expr_detail {

// -----------------------------------------------------------------------------
// Internal Kernel Primitives
// -----------------------------------------------------------------------------
namespace kernel_detail {

[[nodiscard]] inline LogicalType NormalizeNumericTypeLocal(
    LogicalType t) noexcept {
  if (t.id == TypeId::NUMERIC && t.precision == 0 && t.scale == 0) {
    return LogicalType::Numeric(LogicalType::kDefaultNumericPrecision,
                                LogicalType::kDefaultNumericScale);
  }
  return t;
}

template <typename IntT>
[[nodiscard]] constexpr const char* IntRangeErrorMessage() noexcept {
  if constexpr (std::is_same_v<IntT, int32_t>) {
    return "integer out of range";
  } else {
    return "bigint out of range";
  }
}

// -----------------------------------------------------------------------------
// Checked Integer (`INT4`/`INT8`) & `DATE` Add / Sub / Mul Kernels
// -----------------------------------------------------------------------------

enum class ArithTag : uint8_t { ADD, SUB, MUL };

template <typename IntT, ArithTag Tag>
[[nodiscard]] inline bool CheckedIntOp(IntT a, IntT b, IntT* out) noexcept {
  if constexpr (Tag == ArithTag::ADD) {
    return __builtin_add_overflow(a, b, out);
  } else if constexpr (Tag == ArithTag::SUB) {
    return __builtin_sub_overflow(a, b, out);
  } else {
    return __builtin_mul_overflow(a, b, out);
  }
}

// Evaluates checked `ADD` / `SUB` / `MUL` over `IntT` (`int32_t` or `int64_t`)
// using straight-line `uint8_t overflow` bit accumulation on `all_valid` fast
// paths (`FLAT+FLAT`, `FLAT+CONST`, `CONST+FLAT`) so LLVM keeps inner loops
// branch-free and auto-vectorizable.
template <typename IntT, ArithTag Tag>
Status EvalCheckedIntAddSubMul(const Vector& left_vec, const Vector& right_vec,
                               size_t count, const UnifiedVectorFormat& l_fmt,
                               const UnifiedVectorFormat& r_fmt, Vector* out,
                               const char* range_msg) {
  out->Reset(count);
  IntT* __restrict dst = out->GetData<IntT>();
  const IntT* __restrict l = l_fmt.GetData<IntT>();
  const IntT* __restrict r = r_fmt.GetData<IntT>();

  if (l_fmt.all_valid && r_fmt.all_valid) {
    const bool l_flat = (left_vec.vector_type() == VectorType::FLAT);
    const bool r_flat = (right_vec.vector_type() == VectorType::FLAT);
    const bool l_const = (left_vec.vector_type() == VectorType::CONSTANT);
    const bool r_const = (right_vec.vector_type() == VectorType::CONSTANT);

    uint8_t overflow = 0;
    if (l_flat && r_flat) {
      for (size_t i = 0; i < count; ++i) {
        overflow |=
            static_cast<uint8_t>(CheckedIntOp<IntT, Tag>(l[i], r[i], &dst[i]));
      }
    } else if (l_flat && r_const) {
      const IntT rv = r[0];
      for (size_t i = 0; i < count; ++i) {
        overflow |=
            static_cast<uint8_t>(CheckedIntOp<IntT, Tag>(l[i], rv, &dst[i]));
      }
    } else if (l_const && r_flat) {
      const IntT lv = l[0];
      for (size_t i = 0; i < count; ++i) {
        overflow |=
            static_cast<uint8_t>(CheckedIntOp<IntT, Tag>(lv, r[i], &dst[i]));
      }
    } else {
      const uint32_t* l_sel = l_fmt.sel;
      const uint32_t* r_sel = r_fmt.sel;
      for (size_t i = 0; i < count; ++i) {
        overflow |= static_cast<uint8_t>(
            CheckedIntOp<IntT, Tag>(l[l_sel[i]], r[r_sel[i]], &dst[i]));
      }
    }

    if (overflow != 0) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE, range_msg);
    }
    return Status::Ok();
  }

  // Nullable path: skip NULL rows BEFORE checking overflow so `INT_MAX + NULL`
  // evaluates to `NULL` rather than `22003`.
  ValidityMask& out_val = out->validity();
  const uint32_t* l_sel = l_fmt.sel;
  const uint32_t* r_sel = r_fmt.sel;
  for (size_t i = 0; i < count; ++i) {
    const uint32_t li = l_sel[i];
    const uint32_t ri = r_sel[i];
    if (!l_fmt.IsValid(li) || !r_fmt.IsValid(ri)) {
      out_val.SetInvalid(i);
      continue;
    }
    if (CheckedIntOp<IntT, Tag>(l[li], r[ri], &dst[i])) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE, range_msg);
    }
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// Checked Integer `DIV` / `MOD` Kernels (with Hoisted Constant Divisor Path)
// -----------------------------------------------------------------------------

template <typename IntT, bool IsDiv>
Status EvalCheckedIntDivMod(const Vector& left_vec, const Vector& right_vec,
                            size_t count, const UnifiedVectorFormat& l_fmt,
                            const UnifiedVectorFormat& r_fmt, Vector* out) {
  out->Reset(count);
  IntT* __restrict dst = out->GetData<IntT>();
  const IntT* __restrict l = l_fmt.GetData<IntT>();
  const IntT* __restrict r = r_fmt.GetData<IntT>();
  constexpr IntT kMin = std::numeric_limits<IntT>::min();

  const bool r_const = (right_vec.vector_type() == VectorType::CONSTANT);

  // Hoisted constant-divisor fast path when LHS is guaranteed non-NULL:
  //   - `r_val == 0` fails once upfront (safe because `count > 0` and all LHS
  //     rows are valid).
  //   - `r_val == -1` checks `INT_MIN / -1` (`22003`) or emits `0` for `MOD`.
  //   - Otherwise (`r_val != 0 && r_val != -1`), pure branchless division lets
  //     the compiler emit multiply-shift SIMD sequences!
  if (r_const && l_fmt.all_valid && r_fmt.all_valid) {
    const IntT rv = r[0];
    if (rv == 0) {
      return Status::Error(SqlState::DIVISION_BY_ZERO, "division by zero");
    }

    const bool l_flat = (left_vec.vector_type() == VectorType::FLAT);
    if (rv == -1) {
      if constexpr (IsDiv) {
        uint8_t overflow = 0;
        if (l_flat) {
          for (size_t i = 0; i < count; ++i) {
            const IntT lv = l[i];
            const bool is_min = (lv == kMin);
            overflow |= static_cast<uint8_t>(is_min);
            dst[i] = is_min ? IntT{0} : static_cast<IntT>(-lv);
          }
        } else {
          const uint32_t* l_sel = l_fmt.sel;
          for (size_t i = 0; i < count; ++i) {
            const IntT lv = l[l_sel[i]];
            const bool is_min = (lv == kMin);
            overflow |= static_cast<uint8_t>(is_min);
            dst[i] = is_min ? IntT{0} : static_cast<IntT>(-lv);
          }
        }
        if (overflow != 0) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               IntRangeErrorMessage<IntT>());
        }
      } else {
        // Mathematical identity: `x % -1 == 0` for all signed integers,
        // including `INT_MIN` (which would otherwise trap on hardware `IDIV`).
        for (size_t i = 0; i < count; ++i) {
          dst[i] = IntT{0};
        }
      }
      return Status::Ok();
    }

    if (l_flat) {
      for (size_t i = 0; i < count; ++i) {
        if constexpr (IsDiv) {
          dst[i] = static_cast<IntT>(l[i] / rv);
        } else {
          dst[i] = static_cast<IntT>(l[i] % rv);
        }
      }
    } else {
      const uint32_t* l_sel = l_fmt.sel;
      for (size_t i = 0; i < count; ++i) {
        if constexpr (IsDiv) {
          dst[i] = static_cast<IntT>(l[l_sel[i]] / rv);
        } else {
          dst[i] = static_cast<IntT>(l[l_sel[i]] % rv);
        }
      }
    }
    return Status::Ok();
  }

  // General `all_valid` path (non-constant RHS): check `r == 0` before
  // `INT_MIN / -1` in exact row order.
  if (l_fmt.all_valid && r_fmt.all_valid) {
    const uint32_t* l_sel = l_fmt.sel;
    const uint32_t* r_sel = r_fmt.sel;
    for (size_t i = 0; i < count; ++i) {
      const IntT lv = l[l_sel[i]];
      const IntT rv = r[r_sel[i]];
      if (rv == 0) {
        return Status::Error(SqlState::DIVISION_BY_ZERO, "division by zero");
      }
      if (lv == kMin && rv == -1) {
        if constexpr (IsDiv) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               IntRangeErrorMessage<IntT>());
        } else {
          dst[i] = IntT{0};
          continue;
        }
      }
      if constexpr (IsDiv) {
        dst[i] = static_cast<IntT>(lv / rv);
      } else {
        dst[i] = static_cast<IntT>(lv % rv);
      }
    }
    return Status::Ok();
  }

  // Nullable path: MUST check `l_valid && r_valid` BEFORE `rv == 0` so
  // `FLAT all-NULL / CONSTANT 0` returns all `NULL` instead of `22012`.
  ValidityMask& out_val = out->validity();
  const uint32_t* l_sel = l_fmt.sel;
  const uint32_t* r_sel = r_fmt.sel;
  for (size_t i = 0; i < count; ++i) {
    const uint32_t li = l_sel[i];
    const uint32_t ri = r_sel[i];
    if (!l_fmt.IsValid(li) || !r_fmt.IsValid(ri)) {
      out_val.SetInvalid(i);
      continue;
    }
    const IntT lv = l[li];
    const IntT rv = r[ri];
    if (rv == 0) {
      return Status::Error(SqlState::DIVISION_BY_ZERO, "division by zero");
    }
    if (lv == kMin && rv == -1) {
      if constexpr (IsDiv) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             IntRangeErrorMessage<IntT>());
      } else {
        dst[i] = IntT{0};
        continue;
      }
    }
    if constexpr (IsDiv) {
      dst[i] = static_cast<IntT>(lv / rv);
    } else {
      dst[i] = static_cast<IntT>(lv % rv);
    }
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// Checked `FLOAT8` Arithmetic Kernels (`ADD`, `SUB`, `MUL`, `DIV`)
// -----------------------------------------------------------------------------

template <ArithTag Tag>
[[nodiscard]] inline double ApplyFloatArith(double a, double b) noexcept {
  if constexpr (Tag == ArithTag::ADD) {
    return a + b;
  } else if constexpr (Tag == ArithTag::SUB) {
    return a - b;
  } else {
    return a * b;
  }
}

// Evaluates `FLOAT8` `ADD` / `SUB` / `MUL` preserving PostgreSQL finite-to-Inf
// overflow (`22003`) while allowing `Inf + 1.0 == Inf` and `NaN + 1.0 == NaN`.
template <ArithTag Tag>
Status EvalFloat8AddSubMul(const Vector& left_vec, const Vector& right_vec,
                           size_t count, const UnifiedVectorFormat& l_fmt,
                           const UnifiedVectorFormat& r_fmt, Vector* out) {
  out->Reset(count);
  double* __restrict dst = out->GetData<double>();
  const double* __restrict l = l_fmt.GetData<double>();
  const double* __restrict r = r_fmt.GetData<double>();

  if (l_fmt.all_valid && r_fmt.all_valid) {
    const bool l_flat = (left_vec.vector_type() == VectorType::FLAT);
    const bool r_flat = (right_vec.vector_type() == VectorType::FLAT);
    const bool l_const = (left_vec.vector_type() == VectorType::CONSTANT);
    const bool r_const = (right_vec.vector_type() == VectorType::CONSTANT);

    uint8_t ovf = 0;
    if (l_flat && r_flat) {
      for (size_t i = 0; i < count; ++i) {
        const double a = l[i];
        const double b = r[i];
        const double res = ApplyFloatArith<Tag>(a, b);
        dst[i] = res;
        ovf |= static_cast<uint8_t>(std::isfinite(a) && std::isfinite(b) &&
                                    !std::isfinite(res));
      }
    } else if (l_flat && r_const) {
      const double b = r[0];
      const bool b_fin = std::isfinite(b);
      for (size_t i = 0; i < count; ++i) {
        const double a = l[i];
        const double res = ApplyFloatArith<Tag>(a, b);
        dst[i] = res;
        ovf |= static_cast<uint8_t>(b_fin && std::isfinite(a) &&
                                    !std::isfinite(res));
      }
    } else if (l_const && r_flat) {
      const double a = l[0];
      const bool a_fin = std::isfinite(a);
      for (size_t i = 0; i < count; ++i) {
        const double b = r[i];
        const double res = ApplyFloatArith<Tag>(a, b);
        dst[i] = res;
        ovf |= static_cast<uint8_t>(a_fin && std::isfinite(b) &&
                                    !std::isfinite(res));
      }
    } else {
      const uint32_t* l_sel = l_fmt.sel;
      const uint32_t* r_sel = r_fmt.sel;
      for (size_t i = 0; i < count; ++i) {
        const double a = l[l_sel[i]];
        const double b = r[r_sel[i]];
        const double res = ApplyFloatArith<Tag>(a, b);
        dst[i] = res;
        ovf |= static_cast<uint8_t>(std::isfinite(a) && std::isfinite(b) &&
                                    !std::isfinite(res));
      }
    }

    if (ovf != 0) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "value out of range: overflow");
    }
    return Status::Ok();
  }

  ValidityMask& out_val = out->validity();
  const uint32_t* l_sel = l_fmt.sel;
  const uint32_t* r_sel = r_fmt.sel;
  for (size_t i = 0; i < count; ++i) {
    const uint32_t li = l_sel[i];
    const uint32_t ri = r_sel[i];
    if (!l_fmt.IsValid(li) || !r_fmt.IsValid(ri)) {
      out_val.SetInvalid(i);
      continue;
    }
    const double a = l[li];
    const double b = r[ri];
    const double res = ApplyFloatArith<Tag>(a, b);
    if (std::isfinite(a) && std::isfinite(b) && !std::isfinite(res)) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "value out of range: overflow");
    }
    dst[i] = res;
  }
  return Status::Ok();
}

// Evaluates `FLOAT8` `DIV`, preserving exact row-order precedence between
// `r == 0.0` (`22012`, covering `+0.0`, `-0.0`, and `0.0 / 0.0`) and finite
// overflow (`22003`), plus a hoisted constant-divisor fast path.
inline Status EvalFloat8Div(const Vector& left_vec, const Vector& right_vec,
                            size_t count, const UnifiedVectorFormat& l_fmt,
                            const UnifiedVectorFormat& r_fmt, Vector* out) {
  out->Reset(count);
  double* __restrict dst = out->GetData<double>();
  const double* __restrict l = l_fmt.GetData<double>();
  const double* __restrict r = r_fmt.GetData<double>();

  if (right_vec.vector_type() == VectorType::CONSTANT && l_fmt.all_valid &&
      r_fmt.all_valid) {
    const double b = r[0];
    if (b == 0.0) {
      return Status::Error(SqlState::DIVISION_BY_ZERO, "division by zero");
    }

    const bool b_fin = std::isfinite(b);
    uint8_t ovf = 0;
    if (left_vec.vector_type() == VectorType::FLAT) {
      for (size_t i = 0; i < count; ++i) {
        const double a = l[i];
        const double res = a / b;
        dst[i] = res;
        ovf |= static_cast<uint8_t>(b_fin && std::isfinite(a) &&
                                    !std::isfinite(res));
      }
    } else {
      const uint32_t* l_sel = l_fmt.sel;
      for (size_t i = 0; i < count; ++i) {
        const double a = l[l_sel[i]];
        const double res = a / b;
        dst[i] = res;
        ovf |= static_cast<uint8_t>(b_fin && std::isfinite(a) &&
                                    !std::isfinite(res));
      }
    }

    if (ovf != 0) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "value out of range: overflow");
    }
    return Status::Ok();
  }

  if (l_fmt.all_valid && r_fmt.all_valid) {
    const uint32_t* l_sel = l_fmt.sel;
    const uint32_t* r_sel = r_fmt.sel;
    for (size_t i = 0; i < count; ++i) {
      const double a = l[l_sel[i]];
      const double b = r[r_sel[i]];
      if (b == 0.0) {
        return Status::Error(SqlState::DIVISION_BY_ZERO, "division by zero");
      }
      const double res = a / b;
      if (std::isfinite(a) && std::isfinite(b) && !std::isfinite(res)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "value out of range: overflow");
      }
      dst[i] = res;
    }
    return Status::Ok();
  }

  ValidityMask& out_val = out->validity();
  const uint32_t* l_sel = l_fmt.sel;
  const uint32_t* r_sel = r_fmt.sel;
  for (size_t i = 0; i < count; ++i) {
    const uint32_t li = l_sel[i];
    const uint32_t ri = r_sel[i];
    if (!l_fmt.IsValid(li) || !r_fmt.IsValid(ri)) {
      out_val.SetInvalid(i);
      continue;
    }
    const double a = l[li];
    const double b = r[ri];
    if (b == 0.0) {
      return Status::Error(SqlState::DIVISION_BY_ZERO, "division by zero");
    }
    const double res = a / b;
    if (std::isfinite(a) && std::isfinite(b) && !std::isfinite(res)) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "value out of range: overflow");
    }
    dst[i] = res;
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// Templated Comparison Kernels (`EvalCompareLoop` & `EvalFloat8Compare`)
// -----------------------------------------------------------------------------

template <typename T, typename CmpFn>
void EvalCompareLoop(const Vector& left_vec, const Vector& right_vec,
                     size_t count, const UnifiedVectorFormat& l_fmt,
                     const UnifiedVectorFormat& r_fmt, Vector* out,
                     CmpFn&& cmp) {
  out->Reset(count);
  uint8_t* __restrict dst = out->GetData<uint8_t>();
  const T* __restrict l = l_fmt.GetData<T>();
  const T* __restrict r = r_fmt.GetData<T>();

  if (l_fmt.all_valid && r_fmt.all_valid) {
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
      const T rv = r[0];
      for (size_t i = 0; i < count; ++i) {
        dst[i] = static_cast<uint8_t>(cmp(l[i], rv));
      }
      return;
    }
    if (l_const && r_flat) {
      const T lv = l[0];
      for (size_t i = 0; i < count; ++i) {
        dst[i] = static_cast<uint8_t>(cmp(lv, r[i]));
      }
      return;
    }

    const uint32_t* l_sel = l_fmt.sel;
    const uint32_t* r_sel = r_fmt.sel;
    for (size_t i = 0; i < count; ++i) {
      dst[i] = static_cast<uint8_t>(cmp(l[l_sel[i]], r[r_sel[i]]));
    }
    return;
  }

  ValidityMask& out_val = out->validity();
  const uint32_t* l_sel = l_fmt.sel;
  const uint32_t* r_sel = r_fmt.sel;
  for (size_t i = 0; i < count; ++i) {
    const uint32_t li = l_sel[i];
    const uint32_t ri = r_sel[i];
    if (!l_fmt.IsValid(li) || !r_fmt.IsValid(ri)) {
      out_val.SetInvalid(i);
      continue;
    }
    dst[i] = static_cast<uint8_t>(cmp(l[li], r[ri]));
  }
}

template <typename T>
Status DispatchOrderedCompare(BinaryOp op, const Vector& left_vec,
                              const Vector& right_vec, size_t count,
                              const UnifiedVectorFormat& l_fmt,
                              const UnifiedVectorFormat& r_fmt, Vector* out) {
  switch (op) {
    case BinaryOp::EQ:
      EvalCompareLoop<T>(
          left_vec, right_vec, count, l_fmt, r_fmt, out,
          [](const T& a, const T& b) noexcept { return a == b; });
      return Status::Ok();
    case BinaryOp::NEQ:
      EvalCompareLoop<T>(
          left_vec, right_vec, count, l_fmt, r_fmt, out,
          [](const T& a, const T& b) noexcept { return a != b; });
      return Status::Ok();
    case BinaryOp::LT:
      EvalCompareLoop<T>(left_vec, right_vec, count, l_fmt, r_fmt, out,
                         [](const T& a, const T& b) noexcept { return a < b; });
      return Status::Ok();
    case BinaryOp::LTE:
      EvalCompareLoop<T>(
          left_vec, right_vec, count, l_fmt, r_fmt, out,
          [](const T& a, const T& b) noexcept { return a <= b; });
      return Status::Ok();
    case BinaryOp::GT:
      EvalCompareLoop<T>(left_vec, right_vec, count, l_fmt, r_fmt, out,
                         [](const T& a, const T& b) noexcept { return a > b; });
      return Status::Ok();
    case BinaryOp::GTE:
      EvalCompareLoop<T>(
          left_vec, right_vec, count, l_fmt, r_fmt, out,
          [](const T& a, const T& b) noexcept { return a >= b; });
      return Status::Ok();
    default:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "DispatchOrderedCompare: non-comparison op");
  }
}

// `FLOAT8` comparison preserving PostgreSQL total ordering (`-Inf < finite <
// +Inf < NaN`, `-0.0 == +0.0`, `NaN == NaN`): runs a fast auto-vectorized NaN
// scan on `all_valid` batches; when no `NaN` is present (99.99% of real
// queries), executes pure IEEE SIMD `<op>`, otherwise falls back to
// `ApplyFloat8Comparison`.
inline Status EvalFloat8Compare(BinaryOp op, const Vector& left_vec,
                                const Vector& right_vec, size_t count,
                                const UnifiedVectorFormat& l_fmt,
                                const UnifiedVectorFormat& r_fmt, Vector* out) {
  if (l_fmt.all_valid && r_fmt.all_valid) {
    const double* __restrict l = l_fmt.GetData<double>();
    const double* __restrict r = r_fmt.GetData<double>();
    const bool l_flat = (left_vec.vector_type() == VectorType::FLAT);
    const bool r_flat = (right_vec.vector_type() == VectorType::FLAT);
    const bool l_const = (left_vec.vector_type() == VectorType::CONSTANT);
    const bool r_const = (right_vec.vector_type() == VectorType::CONSTANT);

    uint8_t has_nan = 0;
    if (l_flat && r_flat) {
      for (size_t i = 0; i < count; ++i) {
        has_nan |= static_cast<uint8_t>(std::isnan(l[i])) |
                   static_cast<uint8_t>(std::isnan(r[i]));
      }
    } else if (l_flat && r_const) {
      has_nan = static_cast<uint8_t>(std::isnan(r[0]));
      if (has_nan == 0) {
        for (size_t i = 0; i < count; ++i) {
          has_nan |= static_cast<uint8_t>(std::isnan(l[i]));
        }
      }
    } else if (l_const && r_flat) {
      has_nan = static_cast<uint8_t>(std::isnan(l[0]));
      if (has_nan == 0) {
        for (size_t i = 0; i < count; ++i) {
          has_nan |= static_cast<uint8_t>(std::isnan(r[i]));
        }
      }
    } else {
      const uint32_t* l_sel = l_fmt.sel;
      const uint32_t* r_sel = r_fmt.sel;
      for (size_t i = 0; i < count; ++i) {
        const double lv = l[l_sel[i]];
        const double rv = r[r_sel[i]];
        has_nan |= static_cast<uint8_t>(std::isnan(lv)) |
                   static_cast<uint8_t>(std::isnan(rv));
      }
    }

    if (has_nan == 0) {
      // Zero NaNs in batch: IEEE-754 comparisons match PostgreSQL identically
      // for all finite doubles, `-0.0 == +0.0`, and `±Inf`.
      return DispatchOrderedCompare<double>(op, left_vec, right_vec, count,
                                            l_fmt, r_fmt, out);
    }
  }

  EvalCompareLoop<double>(left_vec, right_vec, count, l_fmt, r_fmt, out,
                          [op](double a, double b) noexcept {
                            return ApplyFloat8Comparison(op, a, b);
                          });
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// Single-Scratch-Buffer `TEXT` / `BYTEA` `CONCAT` Kernel
// -----------------------------------------------------------------------------

inline Status EvalConcatStringKernel(const Vector& left_vec,
                                     const Vector& right_vec, size_t count,
                                     const UnifiedVectorFormat& l_fmt,
                                     const UnifiedVectorFormat& r_fmt,
                                     Vector* out) {
  out->Reset(count);
  std::string_view* __restrict dst = out->GetData<std::string_view>();
  const std::string_view* __restrict l = l_fmt.GetData<std::string_view>();
  const std::string_view* __restrict r = r_fmt.GetData<std::string_view>();

  // Reuse one stack-local scratch buffer across all rows so concatenating
  // `count` strings performs O(1) heap growth instead of O(count) allocations.
  std::string scratch;

  if (l_fmt.all_valid && r_fmt.all_valid) {
    const bool l_flat = (left_vec.vector_type() == VectorType::FLAT);
    const bool r_flat = (right_vec.vector_type() == VectorType::FLAT);
    const uint32_t* l_sel = l_fmt.sel;
    const uint32_t* r_sel = r_fmt.sel;

    for (size_t i = 0; i < count; ++i) {
      const std::string_view ls = l_flat ? l[i] : l[l_sel[i]];
      const std::string_view rs = r_flat ? r[i] : r[r_sel[i]];
      scratch.clear();
      scratch.reserve(ls.size() + rs.size());
      scratch.append(ls);
      scratch.append(rs);
      dst[i] = out->AddString(scratch);
    }
    return Status::Ok();
  }

  ValidityMask& out_val = out->validity();
  const uint32_t* l_sel = l_fmt.sel;
  const uint32_t* r_sel = r_fmt.sel;
  for (size_t i = 0; i < count; ++i) {
    const uint32_t li = l_sel[i];
    const uint32_t ri = r_sel[i];
    if (!l_fmt.IsValid(li) || !r_fmt.IsValid(ri)) {
      out_val.SetInvalid(i);
      continue;
    }
    const std::string_view ls = l[li];
    const std::string_view rs = r[ri];
    scratch.clear();
    scratch.reserve(ls.size() + rs.size());
    scratch.append(ls);
    scratch.append(rs);
    dst[i] = out->AddString(scratch);
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// Hoisted `IS [NOT] DISTINCT FROM` Typed Kernel
// -----------------------------------------------------------------------------

template <typename T, typename EqFn>
void EvalDistinctTypedLoop(bool want_distinct, const Vector& left_vec,
                           const Vector& right_vec, size_t count,
                           const UnifiedVectorFormat& l_fmt,
                           const UnifiedVectorFormat& r_fmt, Vector* out,
                           EqFn&& eq) {
  out->Reset(count);
  uint8_t* __restrict dst = out->GetData<uint8_t>();
  const T* __restrict l = l_fmt.GetData<T>();
  const T* __restrict r = r_fmt.GetData<T>();

  if (l_fmt.all_valid && r_fmt.all_valid) {
    const bool l_flat = (left_vec.vector_type() == VectorType::FLAT);
    const bool r_flat = (right_vec.vector_type() == VectorType::FLAT);
    const bool l_const = (left_vec.vector_type() == VectorType::CONSTANT);
    const bool r_const = (right_vec.vector_type() == VectorType::CONSTANT);

    if (l_flat && r_flat) {
      for (size_t i = 0; i < count; ++i) {
        const bool is_distinct = !eq(l[i], r[i]);
        dst[i] =
            static_cast<uint8_t>(want_distinct ? is_distinct : !is_distinct);
      }
      return;
    }
    if (l_flat && r_const) {
      const T rv = r[0];
      for (size_t i = 0; i < count; ++i) {
        const bool is_distinct = !eq(l[i], rv);
        dst[i] =
            static_cast<uint8_t>(want_distinct ? is_distinct : !is_distinct);
      }
      return;
    }
    if (l_const && r_flat) {
      const T lv = l[0];
      for (size_t i = 0; i < count; ++i) {
        const bool is_distinct = !eq(lv, r[i]);
        dst[i] =
            static_cast<uint8_t>(want_distinct ? is_distinct : !is_distinct);
      }
      return;
    }

    const uint32_t* l_sel = l_fmt.sel;
    const uint32_t* r_sel = r_fmt.sel;
    for (size_t i = 0; i < count; ++i) {
      const bool is_distinct = !eq(l[l_sel[i]], r[r_sel[i]]);
      dst[i] = static_cast<uint8_t>(want_distinct ? is_distinct : !is_distinct);
    }
    return;
  }

  const uint32_t* l_sel = l_fmt.sel;
  const uint32_t* r_sel = r_fmt.sel;
  for (size_t i = 0; i < count; ++i) {
    const uint32_t li = l_sel[i];
    const uint32_t ri = r_sel[i];
    const bool lv = l_fmt.IsValid(li);
    const bool rv = r_fmt.IsValid(ri);
    if (!lv && !rv) {
      dst[i] = static_cast<uint8_t>(!want_distinct);
    } else if (lv != rv) {
      dst[i] = static_cast<uint8_t>(want_distinct);
    } else {
      const bool is_distinct = !eq(l[li], r[ri]);
      dst[i] = static_cast<uint8_t>(want_distinct ? is_distinct : !is_distinct);
    }
  }
}

}  // namespace kernel_detail

// =============================================================================
// Public Internal Entry Points (`namespace rocksql::expr_detail`)
// =============================================================================

// Attempts to evaluate `UnaryOp` (`PLUS` / `MINUS`) using hoisted vectorized
// kernels. Sets `*handled = true` if handled; leaves `*handled = false` for
// cold ops (`INTERVAL` negation or unsupported type errors).
[[nodiscard]] inline Status TryEvalUnaryVectorized(
    UnaryOp op, const LogicalType& return_type, const Vector& arg_vec,
    size_t count, UnifiedVectorFormat* fmt, Vector* out, bool* handled) {
  *handled = false;

  if (count == 0) {
    out->Reset(0);
    *handled = true;
    return Status::Ok();
  }

  // Upfront `TypeId::SQL_NULL` and `CONSTANT`-NULL gate (strictly BEFORE
  // touching `out->GetData<T>()` or `arg_vec` payload pointers).
  if (arg_vec.type().id == TypeId::SQL_NULL ||
      (arg_vec.vector_type() == VectorType::CONSTANT && arg_vec.IsNull(0))) {
    SetConstantPreservingType(out, Value::Null());
    *handled = true;
    return Status::Ok();
  }

  const TypeId tid = arg_vec.type().id;

  // Unary `+`: zero-copy `out->Reference(arg_vec)` ONLY after validating that
  // `return_type.id` is a valid numeric/interval type AND `arg_vec.type() ==
  // out->type()` (so `Reference` never mutates `out->type_` on invalid inputs).
  if (op == UnaryOp::PLUS) {
    const bool valid_plus =
        (return_type.id == TypeId::INT4 || return_type.id == TypeId::INT8 ||
         return_type.id == TypeId::FLOAT8 ||
         return_type.id == TypeId::NUMERIC ||
         return_type.id == TypeId::INTERVAL);
    if (valid_plus && arg_vec.type() == out->type()) {
      out->Reference(arg_vec);
      *handled = true;
      return Status::Ok();
    }
    return Status::Ok();
  }

  // Unary `-`: require exact `arg_vec.type() == out->type()` before touching
  // typed payload buffers so malformed synthetic expressions fall back cleanly.
  if (arg_vec.type() != out->type()) {
    return Status::Ok();
  }

  // Unary `-`: hoisted checked negation for `INT4`, `INT8`, `FLOAT8`, `NUMERIC`.
  switch (tid) {
    case TypeId::INT4:
    case TypeId::INT8: {
      *handled = true;
      arg_vec.ToUnifiedFormat(count, fmt);
      out->Reset(count);

      auto eval_neg_int = [&](auto tag_val) -> Status {
        using IntT = decltype(tag_val);
        constexpr IntT kMin = std::numeric_limits<IntT>::min();
        constexpr const char* kRangeMsg =
            kernel_detail::IntRangeErrorMessage<IntT>();

        IntT* __restrict dst = out->GetData<IntT>();
        const IntT* __restrict src = fmt->GetData<IntT>();

        if (arg_vec.vector_type() == VectorType::FLAT && fmt->all_valid) {
          uint8_t overflow = 0;
          for (size_t i = 0; i < count; ++i) {
            const IntT v = src[i];
            const bool is_min = (v == kMin);
            overflow |= static_cast<uint8_t>(is_min);
            dst[i] = is_min ? IntT{0} : static_cast<IntT>(-v);
          }
          if (overflow != 0) {
            return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE, kRangeMsg);
          }
          return Status::Ok();
        }

        if (fmt->all_valid) {
          uint8_t overflow = 0;
          const uint32_t* sel = fmt->sel;
          for (size_t i = 0; i < count; ++i) {
            const IntT v = src[sel[i]];
            const bool is_min = (v == kMin);
            overflow |= static_cast<uint8_t>(is_min);
            dst[i] = is_min ? IntT{0} : static_cast<IntT>(-v);
          }
          if (overflow != 0) {
            return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE, kRangeMsg);
          }
          return Status::Ok();
        }

        ValidityMask& out_val = out->validity();
        const uint32_t* sel = fmt->sel;
        for (size_t i = 0; i < count; ++i) {
          const uint32_t idx = sel[i];
          if (!fmt->IsValid(idx)) {
            out_val.SetInvalid(i);
            continue;
          }
          const IntT v = src[idx];
          if (v == kMin) {
            return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE, kRangeMsg);
          }
          dst[i] = static_cast<IntT>(-v);
        }
        return Status::Ok();
      };

      return (tid == TypeId::INT4) ? eval_neg_int(int32_t{0})
                                   : eval_neg_int(int64_t{0});
    }

    case TypeId::FLOAT8: {
      *handled = true;
      arg_vec.ToUnifiedFormat(count, fmt);
      out->Reset(count);
      double* __restrict dst = out->GetData<double>();
      const double* __restrict src = fmt->GetData<double>();

      if (arg_vec.vector_type() == VectorType::FLAT && fmt->all_valid) {
        for (size_t i = 0; i < count; ++i) {
          dst[i] = -src[i];
        }
        return Status::Ok();
      }
      if (fmt->all_valid) {
        const uint32_t* sel = fmt->sel;
        for (size_t i = 0; i < count; ++i) {
          dst[i] = -src[sel[i]];
        }
        return Status::Ok();
      }

      ValidityMask& out_val = out->validity();
      const uint32_t* sel = fmt->sel;
      for (size_t i = 0; i < count; ++i) {
        const uint32_t idx = sel[i];
        if (!fmt->IsValid(idx)) {
          out_val.SetInvalid(i);
          continue;
        }
        dst[i] = -src[idx];
      }
      return Status::Ok();
    }

    case TypeId::NUMERIC: {
      *handled = true;
      arg_vec.ToUnifiedFormat(count, fmt);
      out->Reset(count);
      Int128* __restrict dst = out->GetData<Int128>();
      const Int128* __restrict src = fmt->GetData<Int128>();

      // Valid `NUMERIC(p, s)` satisfies `|v| < 10^38 < 2^127`, so negation
      // never overflows `Int128` and `-0 == 0`.
      if (arg_vec.vector_type() == VectorType::FLAT && fmt->all_valid) {
        for (size_t i = 0; i < count; ++i) {
          dst[i] = -src[i];
        }
        return Status::Ok();
      }
      if (fmt->all_valid) {
        const uint32_t* sel = fmt->sel;
        for (size_t i = 0; i < count; ++i) {
          dst[i] = -src[sel[i]];
        }
        return Status::Ok();
      }

      ValidityMask& out_val = out->validity();
      const uint32_t* sel = fmt->sel;
      for (size_t i = 0; i < count; ++i) {
        const uint32_t idx = sel[i];
        if (!fmt->IsValid(idx)) {
          out_val.SetInvalid(i);
          continue;
        }
        dst[i] = -src[idx];
      }
      return Status::Ok();
    }

    default:
      // `INTERVAL` negation and unsupported unary types fall back to row loop.
      return Status::Ok();
  }
}

// Attempts to evaluate strict scalar binary arithmetic, comparisons, or
// `TEXT`/`BYTEA` `CONCAT` using hoisted SIMD-friendly kernels. Sets
// `*handled = false` for cold/composite ops (`JSONB`, `ARRAY`, `STRUCT`,
// `INTERVAL` arithmetic, `TIMESTAMP - TIMESTAMP`, `LIKE`, RE2 regex, or
// unsupported operator errors) so `ExpressionExecutor` delegates cleanly.
[[nodiscard]] inline Status TryEvalBinaryVectorized(
    BinaryOp op, const Vector& left_vec, const Vector& right_vec, size_t count,
    UnifiedVectorFormat* left_fmt, UnifiedVectorFormat* right_fmt, Vector* out,
    bool* handled) {
  *handled = false;

  if (count == 0) {
    out->Reset(0);
    *handled = true;
    return Status::Ok();
  }

  // Upfront `TypeId::SQL_NULL` and `CONSTANT`-NULL gate (strictly BEFORE
  // touching `out->GetData<T>()` or operand payload pointers).
  if (left_vec.type().id == TypeId::SQL_NULL ||
      right_vec.type().id == TypeId::SQL_NULL ||
      (left_vec.vector_type() == VectorType::CONSTANT && left_vec.IsNull(0)) ||
      (right_vec.vector_type() == VectorType::CONSTANT &&
       right_vec.IsNull(0))) {
    SetConstantPreservingType(out, Value::Null());
    *handled = true;
    return Status::Ok();
  }

  const TypeId l_tid = left_vec.type().id;
  const TypeId r_tid = right_vec.type().id;

  // ---------------------------------------------------------------------------
  // 1. Mixed-Type Hot Temporal Ops: `DATE +/- INT4` and `INT4 + DATE`
  // ---------------------------------------------------------------------------
  if ((l_tid == TypeId::DATE && r_tid == TypeId::INT4) ||
      (l_tid == TypeId::INT4 && r_tid == TypeId::DATE)) {
    if (op == BinaryOp::ADD) {
      *handled = true;
      left_vec.ToUnifiedFormat(count, left_fmt);
      right_vec.ToUnifiedFormat(count, right_fmt);
      return kernel_detail::EvalCheckedIntAddSubMul<
          int32_t, kernel_detail::ArithTag::ADD>(left_vec, right_vec, count,
                                                 *left_fmt, *right_fmt, out,
                                                 "date out of range");
    }
    if (op == BinaryOp::SUB && l_tid == TypeId::DATE) {
      *handled = true;
      left_vec.ToUnifiedFormat(count, left_fmt);
      right_vec.ToUnifiedFormat(count, right_fmt);
      return kernel_detail::EvalCheckedIntAddSubMul<
          int32_t, kernel_detail::ArithTag::SUB>(left_vec, right_vec, count,
                                                 *left_fmt, *right_fmt, out,
                                                 "date out of range");
    }
    return Status::Ok();
  }

  if (l_tid != r_tid) {
    // Mixed-type cold ops (`TIMESTAMP +/- INTERVAL`, `INTERVAL * FLOAT8`, or
    // type mismatch errors) fall back cleanly.
    return Status::Ok();
  }

  // ---------------------------------------------------------------------------
  // 2. Homogeneous Scalar Types
  // ---------------------------------------------------------------------------
  switch (l_tid) {
    case TypeId::INT4: {
      if (IsComparisonOp(op)) {
        *handled = true;
        left_vec.ToUnifiedFormat(count, left_fmt);
        right_vec.ToUnifiedFormat(count, right_fmt);
        return kernel_detail::DispatchOrderedCompare<int32_t>(
            op, left_vec, right_vec, count, *left_fmt, *right_fmt, out);
      }
      switch (op) {
        case BinaryOp::ADD:
          *handled = true;
          left_vec.ToUnifiedFormat(count, left_fmt);
          right_vec.ToUnifiedFormat(count, right_fmt);
          return kernel_detail::EvalCheckedIntAddSubMul<
              int32_t, kernel_detail::ArithTag::ADD>(left_vec, right_vec, count,
                                                     *left_fmt, *right_fmt, out,
                                                     "integer out of range");
        case BinaryOp::SUB:
          *handled = true;
          left_vec.ToUnifiedFormat(count, left_fmt);
          right_vec.ToUnifiedFormat(count, right_fmt);
          return kernel_detail::EvalCheckedIntAddSubMul<
              int32_t, kernel_detail::ArithTag::SUB>(left_vec, right_vec, count,
                                                     *left_fmt, *right_fmt, out,
                                                     "integer out of range");
        case BinaryOp::MUL:
          *handled = true;
          left_vec.ToUnifiedFormat(count, left_fmt);
          right_vec.ToUnifiedFormat(count, right_fmt);
          return kernel_detail::EvalCheckedIntAddSubMul<
              int32_t, kernel_detail::ArithTag::MUL>(left_vec, right_vec, count,
                                                     *left_fmt, *right_fmt, out,
                                                     "integer out of range");
        case BinaryOp::DIV:
          *handled = true;
          left_vec.ToUnifiedFormat(count, left_fmt);
          right_vec.ToUnifiedFormat(count, right_fmt);
          return kernel_detail::EvalCheckedIntDivMod<int32_t, /*IsDiv=*/true>(
              left_vec, right_vec, count, *left_fmt, *right_fmt, out);
        case BinaryOp::MOD:
          *handled = true;
          left_vec.ToUnifiedFormat(count, left_fmt);
          right_vec.ToUnifiedFormat(count, right_fmt);
          return kernel_detail::EvalCheckedIntDivMod<int32_t, /*IsDiv=*/false>(
              left_vec, right_vec, count, *left_fmt, *right_fmt, out);
        default:
          return Status::Ok();
      }
    }

    case TypeId::INT8: {
      if (IsComparisonOp(op)) {
        *handled = true;
        left_vec.ToUnifiedFormat(count, left_fmt);
        right_vec.ToUnifiedFormat(count, right_fmt);
        return kernel_detail::DispatchOrderedCompare<int64_t>(
            op, left_vec, right_vec, count, *left_fmt, *right_fmt, out);
      }
      switch (op) {
        case BinaryOp::ADD:
          *handled = true;
          left_vec.ToUnifiedFormat(count, left_fmt);
          right_vec.ToUnifiedFormat(count, right_fmt);
          return kernel_detail::EvalCheckedIntAddSubMul<
              int64_t, kernel_detail::ArithTag::ADD>(left_vec, right_vec, count,
                                                     *left_fmt, *right_fmt, out,
                                                     "bigint out of range");
        case BinaryOp::SUB:
          *handled = true;
          left_vec.ToUnifiedFormat(count, left_fmt);
          right_vec.ToUnifiedFormat(count, right_fmt);
          return kernel_detail::EvalCheckedIntAddSubMul<
              int64_t, kernel_detail::ArithTag::SUB>(left_vec, right_vec, count,
                                                     *left_fmt, *right_fmt, out,
                                                     "bigint out of range");
        case BinaryOp::MUL:
          *handled = true;
          left_vec.ToUnifiedFormat(count, left_fmt);
          right_vec.ToUnifiedFormat(count, right_fmt);
          return kernel_detail::EvalCheckedIntAddSubMul<
              int64_t, kernel_detail::ArithTag::MUL>(left_vec, right_vec, count,
                                                     *left_fmt, *right_fmt, out,
                                                     "bigint out of range");
        case BinaryOp::DIV:
          *handled = true;
          left_vec.ToUnifiedFormat(count, left_fmt);
          right_vec.ToUnifiedFormat(count, right_fmt);
          return kernel_detail::EvalCheckedIntDivMod<int64_t, /*IsDiv=*/true>(
              left_vec, right_vec, count, *left_fmt, *right_fmt, out);
        case BinaryOp::MOD:
          *handled = true;
          left_vec.ToUnifiedFormat(count, left_fmt);
          right_vec.ToUnifiedFormat(count, right_fmt);
          return kernel_detail::EvalCheckedIntDivMod<int64_t, /*IsDiv=*/false>(
              left_vec, right_vec, count, *left_fmt, *right_fmt, out);
        default:
          return Status::Ok();
      }
    }

    case TypeId::FLOAT8: {
      if (IsComparisonOp(op)) {
        *handled = true;
        left_vec.ToUnifiedFormat(count, left_fmt);
        right_vec.ToUnifiedFormat(count, right_fmt);
        return kernel_detail::EvalFloat8Compare(op, left_vec, right_vec, count,
                                                *left_fmt, *right_fmt, out);
      }
      switch (op) {
        case BinaryOp::ADD:
          *handled = true;
          left_vec.ToUnifiedFormat(count, left_fmt);
          right_vec.ToUnifiedFormat(count, right_fmt);
          return kernel_detail::EvalFloat8AddSubMul<
              kernel_detail::ArithTag::ADD>(left_vec, right_vec, count,
                                            *left_fmt, *right_fmt, out);
        case BinaryOp::SUB:
          *handled = true;
          left_vec.ToUnifiedFormat(count, left_fmt);
          right_vec.ToUnifiedFormat(count, right_fmt);
          return kernel_detail::EvalFloat8AddSubMul<
              kernel_detail::ArithTag::SUB>(left_vec, right_vec, count,
                                            *left_fmt, *right_fmt, out);
        case BinaryOp::MUL:
          *handled = true;
          left_vec.ToUnifiedFormat(count, left_fmt);
          right_vec.ToUnifiedFormat(count, right_fmt);
          return kernel_detail::EvalFloat8AddSubMul<
              kernel_detail::ArithTag::MUL>(left_vec, right_vec, count,
                                            *left_fmt, *right_fmt, out);
        case BinaryOp::DIV:
          *handled = true;
          left_vec.ToUnifiedFormat(count, left_fmt);
          right_vec.ToUnifiedFormat(count, right_fmt);
          return kernel_detail::EvalFloat8Div(left_vec, right_vec, count,
                                              *left_fmt, *right_fmt, out);
        default:
          return Status::Ok();
      }
    }

    case TypeId::NUMERIC: {
      if (IsComparisonOp(op) || op == BinaryOp::ADD || op == BinaryOp::SUB ||
          op == BinaryOp::MUL || op == BinaryOp::DIV || op == BinaryOp::MOD) {
        *handled = true;
        return EvalNumericBinaryBatch(op, left_vec, right_vec, count, left_fmt,
                                      right_fmt, out);
      }
      return Status::Ok();
    }

    case TypeId::BOOLEAN: {
      if (!IsComparisonOp(op)) {
        return Status::Ok();
      }
      *handled = true;
      left_vec.ToUnifiedFormat(count, left_fmt);
      right_vec.ToUnifiedFormat(count, right_fmt);
      kernel_detail::EvalCompareLoop<uint8_t>(
          left_vec, right_vec, count, *left_fmt, *right_fmt, out,
          [op](uint8_t a, uint8_t b) noexcept {
            return ApplyComparison(op, a != 0, b != 0);
          });
      return Status::Ok();
    }

    case TypeId::DATE: {
      if (op == BinaryOp::SUB) {
        *handled = true;
        left_vec.ToUnifiedFormat(count, left_fmt);
        right_vec.ToUnifiedFormat(count, right_fmt);
        return kernel_detail::EvalCheckedIntAddSubMul<
            int32_t, kernel_detail::ArithTag::SUB>(left_vec, right_vec, count,
                                                   *left_fmt, *right_fmt, out,
                                                   "integer out of range");
      }
      if (!IsComparisonOp(op)) {
        return Status::Ok();
      }
      *handled = true;
      left_vec.ToUnifiedFormat(count, left_fmt);
      right_vec.ToUnifiedFormat(count, right_fmt);
      return kernel_detail::DispatchOrderedCompare<int32_t>(
          op, left_vec, right_vec, count, *left_fmt, *right_fmt, out);
    }

    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ: {
      if (!IsComparisonOp(op)) {
        // `TIMESTAMP - TIMESTAMP -> INTERVAL` delegates to fallback.
        return Status::Ok();
      }
      *handled = true;
      left_vec.ToUnifiedFormat(count, left_fmt);
      right_vec.ToUnifiedFormat(count, right_fmt);
      return kernel_detail::DispatchOrderedCompare<int64_t>(
          op, left_vec, right_vec, count, *left_fmt, *right_fmt, out);
    }

    case TypeId::TEXT:
    case TypeId::BYTEA: {
      if (op == BinaryOp::CONCAT) {
        *handled = true;
        left_vec.ToUnifiedFormat(count, left_fmt);
        right_vec.ToUnifiedFormat(count, right_fmt);
        return kernel_detail::EvalConcatStringKernel(
            left_vec, right_vec, count, *left_fmt, *right_fmt, out);
      }
      if (!IsComparisonOp(op)) {
        return Status::Ok();
      }
      *handled = true;
      left_vec.ToUnifiedFormat(count, left_fmt);
      right_vec.ToUnifiedFormat(count, right_fmt);
      return kernel_detail::DispatchOrderedCompare<std::string_view>(
          op, left_vec, right_vec, count, *left_fmt, *right_fmt, out);
    }

    case TypeId::UUID: {
      if (!IsComparisonOp(op)) {
        return Status::Ok();
      }
      *handled = true;
      left_vec.ToUnifiedFormat(count, left_fmt);
      right_vec.ToUnifiedFormat(count, right_fmt);
      kernel_detail::EvalCompareLoop<PgUuid>(
          left_vec, right_vec, count, *left_fmt, *right_fmt, out,
          [op](const PgUuid& a, const PgUuid& b) noexcept {
            return ApplyComparison(op, ComparePgUuid(a, b), 0);
          });
      return Status::Ok();
    }

    case TypeId::INTERVAL: {
      if (!IsComparisonOp(op)) {
        // `INTERVAL +/- INTERVAL` delegates to fallback.
        return Status::Ok();
      }
      *handled = true;
      left_vec.ToUnifiedFormat(count, left_fmt);
      right_vec.ToUnifiedFormat(count, right_fmt);
      kernel_detail::EvalCompareLoop<PgInterval>(
          left_vec, right_vec, count, *left_fmt, *right_fmt, out,
          [op](const PgInterval& a, const PgInterval& b) noexcept {
            return ApplyComparison(op, ComparePgInterval(a, b), 0);
          });
      return Status::Ok();
    }

    default:
      // Cold types (`JSONB`, `ARRAY`, `STRUCT`) fall back cleanly.
      return Status::Ok();
  }
}

// Attempts to evaluate `IS [NOT] DISTINCT FROM` across `count` rows using
// hoisted typed kernels. Handles `TypeId::SQL_NULL` explicitly BEFORE any
// operand type equality checks, and enforces `NUMERIC(p, s)` modifier equality
// with NULL-before-error preservation.
[[nodiscard]] inline Status TryEvalDistinctVectorized(
    bool want_distinct, const Vector& left_vec, const Vector& right_vec,
    size_t count, UnifiedVectorFormat* left_fmt, UnifiedVectorFormat* right_fmt,
    Vector* out, bool* handled) {
  *handled = false;

  if (count == 0) {
    out->Reset(0);
    *handled = true;
    return Status::Ok();
  }

  const TypeId l_tid = left_vec.type().id;
  const TypeId r_tid = right_vec.type().id;

  // Upfront `TypeId::SQL_NULL` handling (strictly BEFORE `l_tid != r_tid`
  // check or touching typed payload pointers!).
  if (l_tid == TypeId::SQL_NULL && r_tid == TypeId::SQL_NULL) {
    out->SetConstant(Value::MakeBool(!want_distinct));
    *handled = true;
    return Status::Ok();
  }

  if (l_tid == TypeId::SQL_NULL || r_tid == TypeId::SQL_NULL) {
    *handled = true;
    const Vector& other = (l_tid == TypeId::SQL_NULL) ? right_vec : left_vec;
    UnifiedVectorFormat* other_fmt =
        (l_tid == TypeId::SQL_NULL) ? right_fmt : left_fmt;

    if (other.vector_type() == VectorType::CONSTANT) {
      const bool other_null = other.IsNull(0);
      out->SetConstant(
          Value::MakeBool(other_null ? !want_distinct : want_distinct));
      return Status::Ok();
    }

    other.ToUnifiedFormat(count, other_fmt);
    if (other_fmt->all_valid) {
      out->SetConstant(Value::MakeBool(want_distinct));
      return Status::Ok();
    }

    out->Reset(count);
    uint8_t* __restrict dst = out->GetData<uint8_t>();
    const uint32_t* sel = other_fmt->sel;
    for (size_t i = 0; i < count; ++i) {
      const bool other_null = !other_fmt->IsValid(sel[i]);
      dst[i] =
          static_cast<uint8_t>(other_null ? !want_distinct : want_distinct);
    }
    return Status::Ok();
  }

  if (l_tid != r_tid) {
    // Let fallback handle any unexpected cross-type error parity.
    return Status::Ok();
  }

  // `NUMERIC`: enforce full normalized `(precision, scale)` equality with
  // NULL-before-error preservation.
  if (l_tid == TypeId::NUMERIC) {
    const LogicalType l_norm =
        kernel_detail::NormalizeNumericTypeLocal(left_vec.type());
    const LogicalType r_norm =
        kernel_detail::NormalizeNumericTypeLocal(right_vec.type());

    *handled = true;
    left_vec.ToUnifiedFormat(count, left_fmt);
    right_vec.ToUnifiedFormat(count, right_fmt);

    if (l_norm != r_norm) {
      if (left_fmt->all_valid && right_fmt->all_valid) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "ExpressionExecutor: NUMERIC scale mismatch in comparison");
      }

      out->Reset(count);
      uint8_t* __restrict dst = out->GetData<uint8_t>();
      const uint32_t* l_sel = left_fmt->sel;
      const uint32_t* r_sel = right_fmt->sel;
      for (size_t i = 0; i < count; ++i) {
        const bool lv = left_fmt->IsValid(l_sel[i]);
        const bool rv = right_fmt->IsValid(r_sel[i]);
        if (lv && rv) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "ExpressionExecutor: NUMERIC scale mismatch in comparison");
        }
        dst[i] =
            static_cast<uint8_t>((lv != rv) ? want_distinct : !want_distinct);
      }
      return Status::Ok();
    }

    kernel_detail::EvalDistinctTypedLoop<Int128>(
        want_distinct, left_vec, right_vec, count, *left_fmt, *right_fmt, out,
        [](Int128 a, Int128 b) noexcept { return a == b; });
    return Status::Ok();
  }

  switch (l_tid) {
    case TypeId::INT4:
    case TypeId::DATE:
      *handled = true;
      left_vec.ToUnifiedFormat(count, left_fmt);
      right_vec.ToUnifiedFormat(count, right_fmt);
      kernel_detail::EvalDistinctTypedLoop<int32_t>(
          want_distinct, left_vec, right_vec, count, *left_fmt, *right_fmt, out,
          [](int32_t a, int32_t b) noexcept { return a == b; });
      return Status::Ok();

    case TypeId::INT8:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
      *handled = true;
      left_vec.ToUnifiedFormat(count, left_fmt);
      right_vec.ToUnifiedFormat(count, right_fmt);
      kernel_detail::EvalDistinctTypedLoop<int64_t>(
          want_distinct, left_vec, right_vec, count, *left_fmt, *right_fmt, out,
          [](int64_t a, int64_t b) noexcept { return a == b; });
      return Status::Ok();

    case TypeId::FLOAT8:
      *handled = true;
      left_vec.ToUnifiedFormat(count, left_fmt);
      right_vec.ToUnifiedFormat(count, right_fmt);
      kernel_detail::EvalDistinctTypedLoop<double>(
          want_distinct, left_vec, right_vec, count, *left_fmt, *right_fmt, out,
          [](double a, double b) noexcept {
            return CompareFloat8Pg(a, b) == 0;
          });
      return Status::Ok();

    case TypeId::BOOLEAN:
      *handled = true;
      left_vec.ToUnifiedFormat(count, left_fmt);
      right_vec.ToUnifiedFormat(count, right_fmt);
      kernel_detail::EvalDistinctTypedLoop<uint8_t>(
          want_distinct, left_vec, right_vec, count, *left_fmt, *right_fmt, out,
          [](uint8_t a, uint8_t b) noexcept { return (a != 0) == (b != 0); });
      return Status::Ok();

    case TypeId::TEXT:
    case TypeId::BYTEA:
      *handled = true;
      left_vec.ToUnifiedFormat(count, left_fmt);
      right_vec.ToUnifiedFormat(count, right_fmt);
      kernel_detail::EvalDistinctTypedLoop<std::string_view>(
          want_distinct, left_vec, right_vec, count, *left_fmt, *right_fmt, out,
          [](std::string_view a, std::string_view b) noexcept {
            return a == b;
          });
      return Status::Ok();

    case TypeId::UUID:
      *handled = true;
      left_vec.ToUnifiedFormat(count, left_fmt);
      right_vec.ToUnifiedFormat(count, right_fmt);
      kernel_detail::EvalDistinctTypedLoop<PgUuid>(
          want_distinct, left_vec, right_vec, count, *left_fmt, *right_fmt, out,
          [](const PgUuid& a, const PgUuid& b) noexcept {
            return ComparePgUuid(a, b) == 0;
          });
      return Status::Ok();

    case TypeId::INTERVAL:
      *handled = true;
      left_vec.ToUnifiedFormat(count, left_fmt);
      right_vec.ToUnifiedFormat(count, right_fmt);
      kernel_detail::EvalDistinctTypedLoop<PgInterval>(
          want_distinct, left_vec, right_vec, count, *left_fmt, *right_fmt, out,
          [](const PgInterval& a, const PgInterval& b) noexcept {
            return ComparePgInterval(a, b) == 0;
          });
      return Status::Ok();

    default:
      // Cold types (`JSONB`, `ARRAY`, `STRUCT`) fall back to `EvalDistinctRow`.
      return Status::Ok();
  }
}

// =============================================================================
// Fused Direct-to-`SelectionVector` Predicate Kernels
// =============================================================================

namespace kernel_detail {

inline void FillAllRows(size_t count, SelectionVector* sel) {
  sel->resize(count);
  uint32_t* __restrict dst = sel->indices.data();
  for (size_t i = 0; i < count; ++i) {
    dst[i] = static_cast<uint32_t>(i);
  }
}

// Evaluates a strict comparison predicate `cmp(lhs, rhs)` directly into `sel`,
// appending logical row indices `i in [0, count)` where both operands are valid
// and `cmp` returns true (zero intermediate BOOLEAN vector allocation).
template <typename T, typename CmpFn>
void SelectCompareLoop(const Vector& left_vec, const Vector& right_vec,
                       size_t count, const UnifiedVectorFormat& l_fmt,
                       const UnifiedVectorFormat& r_fmt, SelectionVector* sel,
                       CmpFn&& cmp) {
  sel->clear();
  sel->indices.reserve(count);
  const T* __restrict l = l_fmt.GetData<T>();
  const T* __restrict r = r_fmt.GetData<T>();

  if (l_fmt.all_valid && r_fmt.all_valid) {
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
      const T rv = r[0];
      for (size_t i = 0; i < count; ++i) {
        if (cmp(l[i], rv)) {
          sel->indices.push_back(static_cast<uint32_t>(i));
        }
      }
      return;
    }
    if (l_const && r_flat) {
      const T lv = l[0];
      for (size_t i = 0; i < count; ++i) {
        if (cmp(lv, r[i])) {
          sel->indices.push_back(static_cast<uint32_t>(i));
        }
      }
      return;
    }

    const uint32_t* l_sel = l_fmt.sel;
    const uint32_t* r_sel = r_fmt.sel;
    for (size_t i = 0; i < count; ++i) {
      if (cmp(l[l_sel[i]], r[r_sel[i]])) {
        sel->indices.push_back(static_cast<uint32_t>(i));
      }
    }
    return;
  }

  const uint32_t* l_sel = l_fmt.sel;
  const uint32_t* r_sel = r_fmt.sel;
  for (size_t i = 0; i < count; ++i) {
    const uint32_t li = l_sel[i];
    const uint32_t ri = r_sel[i];
    if (!l_fmt.IsValid(li) || !r_fmt.IsValid(ri)) {
      continue;
    }
    if (cmp(l[li], r[ri])) {
      sel->indices.push_back(static_cast<uint32_t>(i));
    }
  }
}

template <typename T>
Status DispatchOrderedSelect(BinaryOp op, const Vector& left_vec,
                             const Vector& right_vec, size_t count,
                             const UnifiedVectorFormat& l_fmt,
                             const UnifiedVectorFormat& r_fmt,
                             SelectionVector* sel) {
  switch (op) {
    case BinaryOp::EQ:
      SelectCompareLoop<T>(
          left_vec, right_vec, count, l_fmt, r_fmt, sel,
          [](const T& a, const T& b) noexcept { return a == b; });
      return Status::Ok();
    case BinaryOp::NEQ:
      SelectCompareLoop<T>(
          left_vec, right_vec, count, l_fmt, r_fmt, sel,
          [](const T& a, const T& b) noexcept { return a != b; });
      return Status::Ok();
    case BinaryOp::LT:
      SelectCompareLoop<T>(
          left_vec, right_vec, count, l_fmt, r_fmt, sel,
          [](const T& a, const T& b) noexcept { return a < b; });
      return Status::Ok();
    case BinaryOp::LTE:
      SelectCompareLoop<T>(
          left_vec, right_vec, count, l_fmt, r_fmt, sel,
          [](const T& a, const T& b) noexcept { return a <= b; });
      return Status::Ok();
    case BinaryOp::GT:
      SelectCompareLoop<T>(
          left_vec, right_vec, count, l_fmt, r_fmt, sel,
          [](const T& a, const T& b) noexcept { return a > b; });
      return Status::Ok();
    case BinaryOp::GTE:
      SelectCompareLoop<T>(
          left_vec, right_vec, count, l_fmt, r_fmt, sel,
          [](const T& a, const T& b) noexcept { return a >= b; });
      return Status::Ok();
    default:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "DispatchOrderedSelect: non-comparison op");
  }
}

// `FLOAT8` fused selection preserving PostgreSQL total ordering (`-Inf < finite
// < +Inf < NaN`, `-0.0 == +0.0`, `NaN == NaN`) via an auto-vectorized NaN scan.
inline Status SelectFloat8Compare(BinaryOp op, const Vector& left_vec,
                                  const Vector& right_vec, size_t count,
                                  const UnifiedVectorFormat& l_fmt,
                                  const UnifiedVectorFormat& r_fmt,
                                  SelectionVector* sel) {
  if (l_fmt.all_valid && r_fmt.all_valid) {
    const double* __restrict l = l_fmt.GetData<double>();
    const double* __restrict r = r_fmt.GetData<double>();
    const bool l_flat = (left_vec.vector_type() == VectorType::FLAT);
    const bool r_flat = (right_vec.vector_type() == VectorType::FLAT);
    const bool l_const = (left_vec.vector_type() == VectorType::CONSTANT);
    const bool r_const = (right_vec.vector_type() == VectorType::CONSTANT);

    uint8_t has_nan = 0;
    if (l_flat && r_flat) {
      for (size_t i = 0; i < count; ++i) {
        has_nan |= static_cast<uint8_t>(std::isnan(l[i])) |
                   static_cast<uint8_t>(std::isnan(r[i]));
      }
    } else if (l_flat && r_const) {
      has_nan = static_cast<uint8_t>(std::isnan(r[0]));
      if (has_nan == 0) {
        for (size_t i = 0; i < count; ++i) {
          has_nan |= static_cast<uint8_t>(std::isnan(l[i]));
        }
      }
    } else if (l_const && r_flat) {
      has_nan = static_cast<uint8_t>(std::isnan(l[0]));
      if (has_nan == 0) {
        for (size_t i = 0; i < count; ++i) {
          has_nan |= static_cast<uint8_t>(std::isnan(r[i]));
        }
      }
    } else {
      const uint32_t* l_sel = l_fmt.sel;
      const uint32_t* r_sel = r_fmt.sel;
      for (size_t i = 0; i < count; ++i) {
        const double lv = l[l_sel[i]];
        const double rv = r[r_sel[i]];
        has_nan |= static_cast<uint8_t>(std::isnan(lv)) |
                   static_cast<uint8_t>(std::isnan(rv));
      }
    }

    if (has_nan == 0) {
      return DispatchOrderedSelect<double>(op, left_vec, right_vec, count,
                                           l_fmt, r_fmt, sel);
    }
  }

  SelectCompareLoop<double>(left_vec, right_vec, count, l_fmt, r_fmt, sel,
                            [op](double a, double b) noexcept {
                              return ApplyFloat8Comparison(op, a, b);
                            });
  return Status::Ok();
}

template <typename T, typename EqFn>
void SelectDistinctTypedLoop(bool want_distinct, const Vector& left_vec,
                             const Vector& right_vec, size_t count,
                             const UnifiedVectorFormat& l_fmt,
                             const UnifiedVectorFormat& r_fmt,
                             SelectionVector* sel, EqFn&& eq) {
  sel->clear();
  sel->indices.reserve(count);
  const T* __restrict l = l_fmt.GetData<T>();
  const T* __restrict r = r_fmt.GetData<T>();

  if (l_fmt.all_valid && r_fmt.all_valid) {
    const bool l_flat = (left_vec.vector_type() == VectorType::FLAT);
    const bool r_flat = (right_vec.vector_type() == VectorType::FLAT);
    const bool l_const = (left_vec.vector_type() == VectorType::CONSTANT);
    const bool r_const = (right_vec.vector_type() == VectorType::CONSTANT);

    if (l_const && r_const) {
      const bool is_distinct = !eq(l[0], r[0]);
      if (want_distinct ? is_distinct : !is_distinct) {
        FillAllRows(count, sel);
      }
      return;
    }
    if (l_flat && r_flat) {
      for (size_t i = 0; i < count; ++i) {
        const bool is_distinct = !eq(l[i], r[i]);
        if (want_distinct ? is_distinct : !is_distinct) {
          sel->indices.push_back(static_cast<uint32_t>(i));
        }
      }
      return;
    }
    if (l_flat && r_const) {
      const T rv = r[0];
      for (size_t i = 0; i < count; ++i) {
        const bool is_distinct = !eq(l[i], rv);
        if (want_distinct ? is_distinct : !is_distinct) {
          sel->indices.push_back(static_cast<uint32_t>(i));
        }
      }
      return;
    }
    if (l_const && r_flat) {
      const T lv = l[0];
      for (size_t i = 0; i < count; ++i) {
        const bool is_distinct = !eq(lv, r[i]);
        if (want_distinct ? is_distinct : !is_distinct) {
          sel->indices.push_back(static_cast<uint32_t>(i));
        }
      }
      return;
    }

    const uint32_t* l_sel = l_fmt.sel;
    const uint32_t* r_sel = r_fmt.sel;
    for (size_t i = 0; i < count; ++i) {
      const bool is_distinct = !eq(l[l_sel[i]], r[r_sel[i]]);
      if (want_distinct ? is_distinct : !is_distinct) {
        sel->indices.push_back(static_cast<uint32_t>(i));
      }
    }
    return;
  }

  const uint32_t* l_sel = l_fmt.sel;
  const uint32_t* r_sel = r_fmt.sel;
  for (size_t i = 0; i < count; ++i) {
    const uint32_t li = l_sel[i];
    const uint32_t ri = r_sel[i];
    const bool lv = l_fmt.IsValid(li);
    const bool rv = r_fmt.IsValid(ri);
    bool match = false;
    if (!lv && !rv) {
      match = !want_distinct;
    } else if (lv != rv) {
      match = want_distinct;
    } else {
      const bool is_distinct = !eq(l[li], r[ri]);
      match = want_distinct ? is_distinct : !is_distinct;
    }
    if (match) {
      sel->indices.push_back(static_cast<uint32_t>(i));
    }
  }
}

}  // namespace kernel_detail

// Returns true if `tid` is supported by the fused comparison / distinct
// selection kernels (excluding `SQL_NULL`, handled separately).
[[nodiscard]] constexpr bool IsFusedSelectCoreScalarType(TypeId tid) noexcept {
  switch (tid) {
    case TypeId::INT4:
    case TypeId::INT8:
    case TypeId::FLOAT8:
    case TypeId::NUMERIC:
    case TypeId::BOOLEAN:
    case TypeId::DATE:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
    case TypeId::TEXT:
    case TypeId::BYTEA:
    case TypeId::UUID:
    case TypeId::INTERVAL:
      return true;
    default:
      return false;
  }
}

// Evaluates a strict scalar comparison directly into `sel`, bypassing boolean
// `Vector` materialization. Sets `*handled = false` for cold/composite types.
[[nodiscard]] inline Status TrySelectBinaryVectorized(
    BinaryOp op, const Vector& left_vec, const Vector& right_vec, size_t count,
    UnifiedVectorFormat* left_fmt, UnifiedVectorFormat* right_fmt,
    SelectionVector* sel, bool* handled) {
  *handled = false;
  sel->clear();

  if (!IsComparisonOp(op)) {
    return Status::Ok();
  }

  // Upfront `TypeId::SQL_NULL` and `CONSTANT`-NULL short-circuit: 0 matches.
  if (count == 0 || left_vec.type().id == TypeId::SQL_NULL ||
      right_vec.type().id == TypeId::SQL_NULL ||
      (left_vec.vector_type() == VectorType::CONSTANT && left_vec.IsNull(0)) ||
      (right_vec.vector_type() == VectorType::CONSTANT &&
       right_vec.IsNull(0))) {
    *handled = true;
    return Status::Ok();
  }

  const TypeId l_tid = left_vec.type().id;
  const TypeId r_tid = right_vec.type().id;
  if (l_tid != r_tid) {
    return Status::Ok();
  }

  switch (l_tid) {
    case TypeId::INT4:
    case TypeId::DATE:
      *handled = true;
      left_vec.ToUnifiedFormat(count, left_fmt);
      right_vec.ToUnifiedFormat(count, right_fmt);
      return kernel_detail::DispatchOrderedSelect<int32_t>(
          op, left_vec, right_vec, count, *left_fmt, *right_fmt, sel);

    case TypeId::INT8:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
      *handled = true;
      left_vec.ToUnifiedFormat(count, left_fmt);
      right_vec.ToUnifiedFormat(count, right_fmt);
      return kernel_detail::DispatchOrderedSelect<int64_t>(
          op, left_vec, right_vec, count, *left_fmt, *right_fmt, sel);

    case TypeId::FLOAT8:
      *handled = true;
      left_vec.ToUnifiedFormat(count, left_fmt);
      right_vec.ToUnifiedFormat(count, right_fmt);
      return kernel_detail::SelectFloat8Compare(op, left_vec, right_vec, count,
                                                *left_fmt, *right_fmt, sel);

    case TypeId::NUMERIC:
      *handled = true;
      return SelectNumericComparisonBatch(op, left_vec, right_vec, count,
                                          left_fmt, right_fmt, sel);

    case TypeId::BOOLEAN:
      *handled = true;
      left_vec.ToUnifiedFormat(count, left_fmt);
      right_vec.ToUnifiedFormat(count, right_fmt);
      kernel_detail::SelectCompareLoop<uint8_t>(
          left_vec, right_vec, count, *left_fmt, *right_fmt, sel,
          [op](uint8_t a, uint8_t b) noexcept {
            return ApplyComparison(op, a != 0, b != 0);
          });
      return Status::Ok();

    case TypeId::TEXT:
    case TypeId::BYTEA:
      *handled = true;
      left_vec.ToUnifiedFormat(count, left_fmt);
      right_vec.ToUnifiedFormat(count, right_fmt);
      return kernel_detail::DispatchOrderedSelect<std::string_view>(
          op, left_vec, right_vec, count, *left_fmt, *right_fmt, sel);

    case TypeId::UUID:
      *handled = true;
      left_vec.ToUnifiedFormat(count, left_fmt);
      right_vec.ToUnifiedFormat(count, right_fmt);
      kernel_detail::SelectCompareLoop<PgUuid>(
          left_vec, right_vec, count, *left_fmt, *right_fmt, sel,
          [op](const PgUuid& a, const PgUuid& b) noexcept {
            return ApplyComparison(op, ComparePgUuid(a, b), 0);
          });
      return Status::Ok();

    case TypeId::INTERVAL:
      *handled = true;
      left_vec.ToUnifiedFormat(count, left_fmt);
      right_vec.ToUnifiedFormat(count, right_fmt);
      kernel_detail::SelectCompareLoop<PgInterval>(
          left_vec, right_vec, count, *left_fmt, *right_fmt, sel,
          [op](const PgInterval& a, const PgInterval& b) noexcept {
            return ApplyComparison(op, ComparePgInterval(a, b), 0);
          });
      return Status::Ok();

    default:
      return Status::Ok();
  }
}

// Evaluates `IS [NOT] DISTINCT FROM` directly into `sel`, handling `SQL_NULL`
// operands upfront and enforcing `NUMERIC(p, s)` equality with NULL-before-error.
[[nodiscard]] inline Status TrySelectDistinctVectorized(
    bool want_distinct, const Vector& left_vec, const Vector& right_vec,
    size_t count, UnifiedVectorFormat* left_fmt, UnifiedVectorFormat* right_fmt,
    SelectionVector* sel, bool* handled) {
  *handled = false;
  sel->clear();

  if (count == 0) {
    *handled = true;
    return Status::Ok();
  }

  const TypeId l_tid = left_vec.type().id;
  const TypeId r_tid = right_vec.type().id;

  // Upfront `TypeId::SQL_NULL` handling before `l_tid != r_tid`.
  if (l_tid == TypeId::SQL_NULL && r_tid == TypeId::SQL_NULL) {
    *handled = true;
    if (!want_distinct) {
      kernel_detail::FillAllRows(count, sel);
    }
    return Status::Ok();
  }

  if (l_tid == TypeId::SQL_NULL || r_tid == TypeId::SQL_NULL) {
    *handled = true;
    const Vector& other = (l_tid == TypeId::SQL_NULL) ? right_vec : left_vec;
    UnifiedVectorFormat* other_fmt =
        (l_tid == TypeId::SQL_NULL) ? right_fmt : left_fmt;

    if (other.vector_type() == VectorType::CONSTANT) {
      const bool other_null = other.IsNull(0);
      if (other_null ? !want_distinct : want_distinct) {
        kernel_detail::FillAllRows(count, sel);
      }
      return Status::Ok();
    }

    other.ToUnifiedFormat(count, other_fmt);
    if (other_fmt->all_valid) {
      if (want_distinct) {
        kernel_detail::FillAllRows(count, sel);
      }
      return Status::Ok();
    }

    sel->indices.reserve(count);
    const uint32_t* o_sel = other_fmt->sel;
    for (size_t i = 0; i < count; ++i) {
      const bool other_null = !other_fmt->IsValid(o_sel[i]);
      if (other_null ? !want_distinct : want_distinct) {
        sel->indices.push_back(static_cast<uint32_t>(i));
      }
    }
    return Status::Ok();
  }

  if (l_tid != r_tid) {
    return Status::Ok();
  }

  // O(1) fast path for `CONSTANT + CONSTANT` distinct comparisons (after
  // verifying `NUMERIC` normalized modifiers match when both sides are valid).
  if (left_vec.vector_type() == VectorType::CONSTANT &&
      right_vec.vector_type() == VectorType::CONSTANT) {
    const bool lv = !left_vec.IsNull(0);
    const bool rv = !right_vec.IsNull(0);
    if (!lv && !rv) {
      *handled = true;
      if (!want_distinct) {
        kernel_detail::FillAllRows(count, sel);
      }
      return Status::Ok();
    }
    if (lv != rv) {
      *handled = true;
      if (want_distinct) {
        kernel_detail::FillAllRows(count, sel);
      }
      return Status::Ok();
    }
  }

  if (l_tid == TypeId::NUMERIC) {
    const LogicalType l_norm =
        kernel_detail::NormalizeNumericTypeLocal(left_vec.type());
    const LogicalType r_norm =
        kernel_detail::NormalizeNumericTypeLocal(right_vec.type());

    *handled = true;
    left_vec.ToUnifiedFormat(count, left_fmt);
    right_vec.ToUnifiedFormat(count, right_fmt);

    if (l_norm != r_norm) {
      if (left_fmt->all_valid && right_fmt->all_valid) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "ExpressionExecutor: NUMERIC scale mismatch in comparison");
      }

      sel->indices.reserve(count);
      const uint32_t* l_sel = left_fmt->sel;
      const uint32_t* r_sel = right_fmt->sel;
      for (size_t i = 0; i < count; ++i) {
        const bool lv = left_fmt->IsValid(l_sel[i]);
        const bool rv = right_fmt->IsValid(r_sel[i]);
        if (lv && rv) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "ExpressionExecutor: NUMERIC scale mismatch in comparison");
        }
        if ((lv != rv) ? want_distinct : !want_distinct) {
          sel->indices.push_back(static_cast<uint32_t>(i));
        }
      }
      return Status::Ok();
    }

    kernel_detail::SelectDistinctTypedLoop<Int128>(
        want_distinct, left_vec, right_vec, count, *left_fmt, *right_fmt, sel,
        [](Int128 a, Int128 b) noexcept { return a == b; });
    return Status::Ok();
  }

  switch (l_tid) {
    case TypeId::INT4:
    case TypeId::DATE:
      *handled = true;
      left_vec.ToUnifiedFormat(count, left_fmt);
      right_vec.ToUnifiedFormat(count, right_fmt);
      kernel_detail::SelectDistinctTypedLoop<int32_t>(
          want_distinct, left_vec, right_vec, count, *left_fmt, *right_fmt, sel,
          [](int32_t a, int32_t b) noexcept { return a == b; });
      return Status::Ok();

    case TypeId::INT8:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
      *handled = true;
      left_vec.ToUnifiedFormat(count, left_fmt);
      right_vec.ToUnifiedFormat(count, right_fmt);
      kernel_detail::SelectDistinctTypedLoop<int64_t>(
          want_distinct, left_vec, right_vec, count, *left_fmt, *right_fmt, sel,
          [](int64_t a, int64_t b) noexcept { return a == b; });
      return Status::Ok();

    case TypeId::FLOAT8:
      *handled = true;
      left_vec.ToUnifiedFormat(count, left_fmt);
      right_vec.ToUnifiedFormat(count, right_fmt);
      kernel_detail::SelectDistinctTypedLoop<double>(
          want_distinct, left_vec, right_vec, count, *left_fmt, *right_fmt, sel,
          [](double a, double b) noexcept {
            return CompareFloat8Pg(a, b) == 0;
          });
      return Status::Ok();

    case TypeId::BOOLEAN:
      *handled = true;
      left_vec.ToUnifiedFormat(count, left_fmt);
      right_vec.ToUnifiedFormat(count, right_fmt);
      kernel_detail::SelectDistinctTypedLoop<uint8_t>(
          want_distinct, left_vec, right_vec, count, *left_fmt, *right_fmt, sel,
          [](uint8_t a, uint8_t b) noexcept { return (a != 0) == (b != 0); });
      return Status::Ok();

    case TypeId::TEXT:
    case TypeId::BYTEA:
      *handled = true;
      left_vec.ToUnifiedFormat(count, left_fmt);
      right_vec.ToUnifiedFormat(count, right_fmt);
      kernel_detail::SelectDistinctTypedLoop<std::string_view>(
          want_distinct, left_vec, right_vec, count, *left_fmt, *right_fmt, sel,
          [](std::string_view a, std::string_view b) noexcept {
            return a == b;
          });
      return Status::Ok();

    case TypeId::UUID:
      *handled = true;
      left_vec.ToUnifiedFormat(count, left_fmt);
      right_vec.ToUnifiedFormat(count, right_fmt);
      kernel_detail::SelectDistinctTypedLoop<PgUuid>(
          want_distinct, left_vec, right_vec, count, *left_fmt, *right_fmt, sel,
          [](const PgUuid& a, const PgUuid& b) noexcept {
            return ComparePgUuid(a, b) == 0;
          });
      return Status::Ok();

    case TypeId::INTERVAL:
      *handled = true;
      left_vec.ToUnifiedFormat(count, left_fmt);
      right_vec.ToUnifiedFormat(count, right_fmt);
      kernel_detail::SelectDistinctTypedLoop<PgInterval>(
          want_distinct, left_vec, right_vec, count, *left_fmt, *right_fmt, sel,
          [](const PgInterval& a, const PgInterval& b) noexcept {
            return ComparePgInterval(a, b) == 0;
          });
      return Status::Ok();

    default:
      return Status::Ok();
  }
}

}  // namespace rocksql::expr_detail
