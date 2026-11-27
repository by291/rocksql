// =============================================================================
// execution/expression_executor.cpp — Vectorized Expression Evaluation
// =============================================================================

#include "execution/expression_executor.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace rocksql {
namespace {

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
      return false;
  }
  return false;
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
  }

  return Status::Error(SqlState::INTERNAL_ERROR, "Unknown BinaryOp");
}

// Evaluates row `row_idx` of a binary expression once both inputs are known
// non-NULL, writing into `out` at `out_idx`.
Status EvalBinaryNonNullRow(BinaryOp op, const Vector& left_vec,
                            const Vector& right_vec, size_t row_idx,
                            Vector* out, size_t out_idx) {
  if (left_vec.type().id != right_vec.type().id) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ExpressionExecutor: binary operand type mismatch");
  }

  switch (left_vec.type().id) {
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
      if (!IsComparisonOp(op)) {
        return Status::Error(SqlState::UNDEFINED_FUNCTION,
                             "arithmetic operator invalid for TEXT");
      }
      out->SetBool(out_idx, ApplyComparison(op, left_vec.GetText(row_idx),
                                            right_vec.GetText(row_idx)));
      return Status::Ok();
    }

    case TypeId::NUMERIC: {
      if (left_vec.type() != right_vec.type()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "ExpressionExecutor: NUMERIC scale mismatch in binary op");
      }
      if (!IsComparisonOp(op)) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "NUMERIC arithmetic operators are not yet implemented");
      }
      out->SetBool(out_idx, ApplyComparison(op, left_vec.GetNumeric(row_idx),
                                            right_vec.GetNumeric(row_idx)));
      return Status::Ok();
    }

    case TypeId::DATE: {
      if (!IsComparisonOp(op)) {
        return Status::Error(SqlState::UNDEFINED_FUNCTION,
                             "arithmetic operator invalid for DATE");
      }
      out->SetBool(out_idx, ApplyComparison(op, left_vec.GetDate(row_idx),
                                            right_vec.GetDate(row_idx)));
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

// -----------------------------------------------------------------------------
// Per-Node Expression Evaluators
// -----------------------------------------------------------------------------

Status EvalUnary(const BoundUnaryExpr& unary, const DataChunk& chunk,
                 Vector* out) {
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
  Status st = ExpressionExecutor::Evaluate(*unary.arg, chunk, &arg_vec);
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
                  Vector* out) {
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
  Status st = ExpressionExecutor::Evaluate(*bin.left, chunk, &left_vec);
  if (!st.ok()) {
    return st;
  }

  Vector right_vec(bin.right->return_type, count);
  st = ExpressionExecutor::Evaluate(*bin.right, chunk, &right_vec);
  if (!st.ok()) {
    return st;
  }

  // Constant fast-path: compute row 0 once and emit a `CONSTANT` vector.
  if (left_vec.vector_type() == VectorType::CONSTANT &&
      right_vec.vector_type() == VectorType::CONSTANT) {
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
                Vector* out) {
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
    Status st =
        ExpressionExecutor::Evaluate(*bool_expr.args[0], chunk, &arg_vec);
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
    return ExpressionExecutor::Evaluate(*bool_expr.args[0], chunk, out);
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
    Status st = ExpressionExecutor::Evaluate(*arg_ptr, *cur_chunk, &arg_vec);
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
                    Vector* out) {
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
  Status st = ExpressionExecutor::Evaluate(*nt.arg, chunk, &arg_vec);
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
                Vector* out) {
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
  Status st = ExpressionExecutor::Evaluate(*cast.arg, chunk, &arg_vec);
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

}  // namespace

Status ExpressionExecutor::Evaluate(const BoundExpr& expr,
                                    const DataChunk& chunk,
                                    Vector* out) {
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

    case BoundExprKind::UNARY:
      return EvalUnary(static_cast<const BoundUnaryExpr&>(expr), chunk, out);

    case BoundExprKind::BINARY:
      return EvalBinary(static_cast<const BoundBinaryExpr&>(expr), chunk, out);

    case BoundExprKind::BOOL:
      return EvalBool(static_cast<const BoundBoolExpr&>(expr), chunk, out);

    case BoundExprKind::NULL_TEST:
      return EvalNullTest(static_cast<const BoundNullTestExpr&>(expr), chunk,
                          out);

    case BoundExprKind::CAST:
      return EvalCast(static_cast<const BoundCastExpr&>(expr), chunk, out);
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "ExpressionExecutor: unknown BoundExprKind");
}

Result<size_t> ExpressionExecutor::Select(const BoundExpr& predicate,
                                          const DataChunk& chunk,
                                          SelectionVector* sel) {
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
  Status st = Evaluate(predicate, chunk, &pred_vec);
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
