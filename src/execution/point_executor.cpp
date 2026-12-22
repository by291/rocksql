// =============================================================================
// execution/point_executor.cpp — Zero-Pipeline Point SELECT & Scalar Evaluator
// =============================================================================
//
// Direct execution kernel for `PointPlan`:
//   1. Checks cancellation (`exec_ctx.CheckCancelled()`) and table MVCC
//      snapshot compatibility (`Catalog::CheckTableSnapshotCompatible`).
//   2. Validates `limit_expr` / `offset_expr` (negative -> `22003` matching
//      `EvaluateLimitOrOffsetExpr`), short-circuiting immediately when
//      `limit == 0 || offset >= 1`.
//   3. Evaluates `key_exprs` via zero-allocation `EvalScalarExpr` (short-
//      circuiting to 0 rows when any key evaluates to SQL `NULL`).
//   4. Performs direct `Transaction::Get()` with `kOltpScanReadOptions`
//      (preserving full `TxnWriteBuffer` RYOW and `SERIALIZABLE` SSI point
//      `SIRead` lock recording!) and decodes ONLY `needed_col_indices` via
//      `DecodeTableRow` (or directly from covering unique index `(key, val)`).
//   5. Evaluates `residual_filter` and `select_exprs` via zero-allocation
//      `EvalScalarExpr`, delegating complex functions/casts/JSONB/ARRAY/LIKE
//      seamlessly to a stack-local 1-row `ExpressionExecutor::Evaluate` so
//      there is zero semantic drift vs `PipelineExecutor`.
// =============================================================================

#include "execution/point_executor.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/table_row_codec.hpp"
#include "columnar/columnar_manager.hpp"
#include "common/obs/logging.hpp"
#include "common/types/value_compare.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/vector.hpp"
#include "execution/expression_executor.hpp"
#include "storage/key_codec.hpp"
#include "storage/scan_options.hpp"
#include "txn/txn.hpp"

namespace rocksql {
namespace {

// -----------------------------------------------------------------------------
// 1-Row `ExpressionExecutor` Fallback for Complex / Non-Core Expressions
// -----------------------------------------------------------------------------

[[nodiscard]] Result<Value> EvalViaFallbackChunk(
    const PhysicalExpr& expr, std::span<const Value> row_vals,
    std::span<const LogicalType> row_types, const ExecContext& exec_ctx) {
  DataChunk single_row;
  single_row.Initialize(
      std::vector<LogicalType>(row_types.begin(), row_types.end()),
      /*capacity=*/1);
  for (size_t c = 0; c < row_vals.size(); ++c) {
    single_row.data(c).SetValue(0, row_vals[c]);
  }
  single_row.SetCardinality(1);

  Vector out(expr.return_type, /*capacity=*/1);
  if (Status st =
          ExpressionExecutor::Evaluate(expr, single_row, &out, &exec_ctx);
      !st.ok()) {
    return st;
  }
  return out.GetValue(0);
}

// -----------------------------------------------------------------------------
// Zero-Allocation Inline Single-Row Scalar Evaluator (`EvalScalarExpr`)
// -----------------------------------------------------------------------------

// Returns true iff `src` and `dst` have identical structure up to `NUMERIC`
// precision/scale differences (recursing through `ARRAY` and `STRUCT`),
// matching `ExpressionExecutor::EvalParam`'s recursive parameter rescaling.
[[nodiscard]] bool NeedsRecursiveNumericRescale(
    const LogicalType& src, const LogicalType& dst) noexcept {
  if (src == dst) {
    return false;
  }
  if (src.id == TypeId::NUMERIC && dst.id == TypeId::NUMERIC) {
    return true;
  }
  if (src.id == TypeId::ARRAY && dst.id == TypeId::ARRAY) {
    return NeedsRecursiveNumericRescale(src.ArrayElemType(),
                                        dst.ArrayElemType());
  }
  if (src.id == TypeId::STRUCT && dst.id == TypeId::STRUCT) {
    const auto* si = src.GetStructInfo();
    const auto* di = dst.GetStructInfo();
    if (si == nullptr || di == nullptr ||
        si->fields.size() != di->fields.size()) {
      return false;
    }
    if (si->type_oid != 0 && di->type_oid != 0 &&
        si->type_oid != di->type_oid) {
      return false;
    }
    bool any_diff = false;
    for (size_t i = 0; i < si->fields.size(); ++i) {
      if (si->fields[i].type == di->fields[i].type) {
        continue;
      }
      if (!NeedsRecursiveNumericRescale(si->fields[i].type,
                                        di->fields[i].type)) {
        return false;
      }
      any_diff = true;
    }
    return any_diff;
  }
  return false;
}

// Normalizes unparameterized `NUMERIC(0, 0)` to default `NUMERIC(18, 6)` so
// `CAST(NULL AS NUMERIC)` matches `vector_cast.cpp` bit-for-bit.
[[nodiscard]] LogicalType NormalizeCastReturnType(LogicalType t) noexcept {
  if (t.id == TypeId::NUMERIC && t.precision == 0 && t.scale == 0) {
    return LogicalType::Numeric(LogicalType::kDefaultNumericPrecision,
                                LogicalType::kDefaultNumericScale);
  }
  return t;
}

[[nodiscard]] bool IsComparisonBinaryOp(BinaryOp op) noexcept {
  return op == BinaryOp::EQ || op == BinaryOp::NEQ || op == BinaryOp::LT ||
         op == BinaryOp::LTE || op == BinaryOp::GT || op == BinaryOp::GTE;
}

[[nodiscard]] bool ApplyCmpResult(BinaryOp op, int cmp) noexcept {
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
    default:
      return false;
  }
}

template <typename IntT>
[[nodiscard]] Result<Value> EvalIntArithmetic(BinaryOp op, IntT l, IntT r) {
  const char* range_msg = std::is_same_v<IntT, int32_t> ? "integer out of range"
                                                        : "bigint out of range";

  auto wrap = [](IntT v) -> Value {
    if constexpr (std::is_same_v<IntT, int32_t>) {
      return Value::MakeInt4(v);
    } else {
      return Value::MakeInt8(v);
    }
  };

  switch (op) {
    case BinaryOp::ADD: {
      IntT res = 0;
      if (__builtin_add_overflow(l, r, &res)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE, range_msg);
      }
      return wrap(res);
    }
    case BinaryOp::SUB: {
      IntT res = 0;
      if (__builtin_sub_overflow(l, r, &res)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE, range_msg);
      }
      return wrap(res);
    }
    case BinaryOp::MUL: {
      IntT res = 0;
      if (__builtin_mul_overflow(l, r, &res)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE, range_msg);
      }
      return wrap(res);
    }
    case BinaryOp::DIV: {
      if (r == 0) {
        return Status::Error(SqlState::DIVISION_BY_ZERO, "division by zero");
      }
      if (l == std::numeric_limits<IntT>::min() && r == -1) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE, range_msg);
      }
      return wrap(static_cast<IntT>(l / r));
    }
    case BinaryOp::MOD: {
      if (r == 0) {
        return Status::Error(SqlState::DIVISION_BY_ZERO, "division by zero");
      }
      if (l == std::numeric_limits<IntT>::min() && r == -1) {
        return wrap(static_cast<IntT>(0));
      }
      return wrap(static_cast<IntT>(l % r));
    }
    default:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "PointExecutor: unexpected integer BinaryOp");
  }
}

[[nodiscard]] Result<Value> EvalFloatArithmetic(BinaryOp op, double l,
                                                double r) {
  switch (op) {
    case BinaryOp::ADD: {
      const double res = l + r;
      if (std::isfinite(l) && std::isfinite(r) && !std::isfinite(res)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "value out of range: overflow");
      }
      return Value::MakeFloat8(res);
    }
    case BinaryOp::SUB: {
      const double res = l - r;
      if (std::isfinite(l) && std::isfinite(r) && !std::isfinite(res)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "value out of range: overflow");
      }
      return Value::MakeFloat8(res);
    }
    case BinaryOp::MUL: {
      const double res = l * r;
      if (std::isfinite(l) && std::isfinite(r) && !std::isfinite(res)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "value out of range: overflow");
      }
      return Value::MakeFloat8(res);
    }
    case BinaryOp::DIV: {
      if (r == 0.0) {
        return Status::Error(SqlState::DIVISION_BY_ZERO, "division by zero");
      }
      const double res = l / r;
      if (std::isfinite(l) && std::isfinite(r) && !std::isfinite(res)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "value out of range: overflow");
      }
      return Value::MakeFloat8(res);
    }
    default:
      return Status::Error(SqlState::UNDEFINED_FUNCTION,
                           "operator does not exist: FLOAT8 % FLOAT8");
  }
}

[[nodiscard]] bool IsInlineComparableType(TypeId id) noexcept {
  switch (id) {
    case TypeId::BOOLEAN:
    case TypeId::INT4:
    case TypeId::INT8:
    case TypeId::FLOAT8:
    case TypeId::TEXT:
    case TypeId::BYTEA:
    case TypeId::DATE:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
    case TypeId::UUID:
    case TypeId::INTERVAL:
    case TypeId::JSONB:
    case TypeId::VECTOR:
    case TypeId::GEOMETRY:
    case TypeId::NUMERIC:
      return true;
    case TypeId::ARRAY:
    case TypeId::STRUCT:
    case TypeId::JSONPATH:
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return false;
  }
  return false;
}

[[nodiscard]] Result<Value> EvalScalarExpr(
    const PhysicalExpr& expr, std::span<const Value> row_vals,
    std::span<const LogicalType> row_types, const ExecContext& exec_ctx) {
  switch (expr.kind) {
    case PhysicalExprKind::CONSTANT:
      return static_cast<const PhysicalConstantExpr&>(expr).value;

    case PhysicalExprKind::PARAM: {
      const auto& param = static_cast<const PhysicalParamExpr&>(expr);
      if (exec_ctx.config.params == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PointExecutor: missing ExecContext parameters for $" +
                std::to_string(param.param_idx));
      }
      if (param.param_idx == 0 ||
          param.param_idx > exec_ctx.config.params->size()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "PointExecutor: parameter $" +
                                 std::to_string(param.param_idx) +
                                 " index out of bounds");
      }

      const Value& val = (*exec_ctx.config.params)[param.param_idx - 1];
      if (val.IsNull()) {
        return Value::Null(param.return_type);
      }
      if (val.Type() != param.return_type) {
        if (NeedsRecursiveNumericRescale(val.Type(), param.return_type)) {
          return val.CastTo(param.return_type, exec_ctx.TimeZone());
        }
        return Status::Error(SqlState::UNDEFINED_FUNCTION,
                             "parameter $" + std::to_string(param.param_idx) +
                                 " expected type " + param.return_type.Name() +
                                 ", got " + val.Type().Name());
      }
      return val;
    }

    case PhysicalExprKind::COLUMN_REF: {
      const auto& ref = static_cast<const PhysicalColumnRefExpr&>(expr);
      if (ref.col_idx >= row_vals.size()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PointExecutor: PhysicalColumnRefExpr col_idx out of bounds");
      }
      return row_vals[ref.col_idx];
    }

    case PhysicalExprKind::NULL_TEST: {
      const auto& nt = static_cast<const PhysicalNullTestExpr&>(expr);
      if (nt.arg == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "PointExecutor: PhysicalNullTestExpr missing arg");
      }
      auto v_res = EvalScalarExpr(*nt.arg, row_vals, row_types, exec_ctx);
      if (!v_res.ok()) {
        return v_res.status();
      }
      const bool is_null = v_res.value().IsNull();
      return Value::MakeBool(nt.op == NullTestOp::IS_NULL ? is_null : !is_null);
    }

    case PhysicalExprKind::BOOL: {
      const auto& b = static_cast<const PhysicalBoolExpr&>(expr);
      if (b.op == BoolOp::NOT) {
        if (b.args.size() != 1 || b.args[0] == nullptr) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "PointExecutor: NOT expects 1 operand");
        }
        auto v_res = EvalScalarExpr(*b.args[0], row_vals, row_types, exec_ctx);
        if (!v_res.ok()) {
          return v_res.status();
        }
        if (v_res.value().IsNull()) {
          return Value::Null(TypeId::BOOLEAN);
        }
        return Value::MakeBool(!v_res.value().GetBool());
      }

      const bool is_and = (b.op == BoolOp::AND);
      bool saw_null = false;
      for (const auto& arg : b.args) {
        if (arg == nullptr) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "PointExecutor: BOOL missing operand");
        }
        auto v_res = EvalScalarExpr(*arg, row_vals, row_types, exec_ctx);
        if (!v_res.ok()) {
          return v_res.status();
        }
        if (v_res.value().IsNull()) {
          saw_null = true;
          continue;
        }
        const bool bv = v_res.value().GetBool();
        if (is_and && !bv) {
          return Value::MakeBool(false);
        }
        if (!is_and && bv) {
          return Value::MakeBool(true);
        }
      }
      if (saw_null) {
        return Value::Null(TypeId::BOOLEAN);
      }
      return Value::MakeBool(is_and);
    }

    case PhysicalExprKind::UNARY: {
      const auto& u = static_cast<const PhysicalUnaryExpr&>(expr);
      if (u.arg == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "PointExecutor: PhysicalUnaryExpr missing arg");
      }
      auto v_res = EvalScalarExpr(*u.arg, row_vals, row_types, exec_ctx);
      if (!v_res.ok()) {
        return v_res.status();
      }
      const Value& v = v_res.value();
      if (v.IsNull()) {
        return Value::Null(u.return_type);
      }
      if (u.op == UnaryOp::PLUS) {
        return v;
      }

      switch (v.Type().id) {
        case TypeId::INT4: {
          const int32_t x = v.GetInt4();
          if (x == std::numeric_limits<int32_t>::min()) {
            return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                 "integer out of range");
          }
          return Value::MakeInt4(-x);
        }
        case TypeId::INT8: {
          const int64_t x = v.GetInt8();
          if (x == std::numeric_limits<int64_t>::min()) {
            return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                 "bigint out of range");
          }
          return Value::MakeInt8(-x);
        }
        case TypeId::FLOAT8:
          return Value::MakeFloat8(-v.GetFloat8());
        default:
          return EvalViaFallbackChunk(expr, row_vals, row_types, exec_ctx);
      }
    }

    case PhysicalExprKind::CAST: {
      const auto& cast_expr = static_cast<const PhysicalCastExpr&>(expr);
      if (cast_expr.arg == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "PointExecutor: PhysicalCastExpr missing arg");
      }
      auto v_res =
          EvalScalarExpr(*cast_expr.arg, row_vals, row_types, exec_ctx);
      if (!v_res.ok()) {
        return v_res.status();
      }
      const Value& v = v_res.value();
      const LogicalType target_type =
          NormalizeCastReturnType(cast_expr.return_type);
      if (v.IsNull()) {
        return Value::Null(target_type);
      }
      if (v.Type() == target_type) {
        return v;
      }

      // Fast inline zero-allocation casts for common OLTP scalar promotions;
      // all parsing, rounding, NUMERIC rescaling, and timezone casts delegate
      // to `ExpressionExecutor` for 100% PostgreSQL parity.
      const TypeId src_id = v.Type().id;
      const TypeId dst_id = cast_expr.return_type.id;
      if (src_id == TypeId::INT4 && dst_id == TypeId::INT8) {
        return Value::MakeInt8(static_cast<int64_t>(v.GetInt4()));
      }
      if (src_id == TypeId::INT8 && dst_id == TypeId::INT4) {
        const int64_t x = v.GetInt8();
        if (x < std::numeric_limits<int32_t>::min() ||
            x > std::numeric_limits<int32_t>::max()) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "integer out of range");
        }
        return Value::MakeInt4(static_cast<int32_t>(x));
      }
      if (src_id == TypeId::INT4 && dst_id == TypeId::FLOAT8) {
        return Value::MakeFloat8(static_cast<double>(v.GetInt4()));
      }
      if (src_id == TypeId::INT8 && dst_id == TypeId::FLOAT8) {
        return Value::MakeFloat8(static_cast<double>(v.GetInt8()));
      }
      if ((src_id == TypeId::INT4 || src_id == TypeId::INT8 ||
           src_id == TypeId::BOOLEAN) &&
          dst_id == TypeId::TEXT) {
        return Value::MakeText(v.ToPgText(exec_ctx.TimeZone()));
      }

      return EvalViaFallbackChunk(expr, row_vals, row_types, exec_ctx);
    }

    case PhysicalExprKind::BINARY: {
      const auto& bin = static_cast<const PhysicalBinaryExpr&>(expr);
      if (bin.left == nullptr || bin.right == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "PointExecutor: PhysicalBinaryExpr missing child");
      }

      // Pattern, regex, and JSONB operators delegate directly to
      // `ExpressionExecutor` so complex kernels are never duplicated.
      const bool is_cmp = IsComparisonBinaryOp(bin.op);
      const bool is_distinct = (bin.op == BinaryOp::IS_DISTINCT_FROM ||
                                bin.op == BinaryOp::IS_NOT_DISTINCT_FROM);
      const bool is_arith =
          (bin.op == BinaryOp::ADD || bin.op == BinaryOp::SUB ||
           bin.op == BinaryOp::MUL || bin.op == BinaryOp::DIV ||
           bin.op == BinaryOp::MOD);
      const bool is_concat = (bin.op == BinaryOp::CONCAT);
      if (!is_cmp && !is_distinct && !is_arith && !is_concat) {
        return EvalViaFallbackChunk(expr, row_vals, row_types, exec_ctx);
      }

      auto l_res = EvalScalarExpr(*bin.left, row_vals, row_types, exec_ctx);
      if (!l_res.ok()) {
        return l_res.status();
      }
      auto r_res = EvalScalarExpr(*bin.right, row_vals, row_types, exec_ctx);
      if (!r_res.ok()) {
        return r_res.status();
      }
      const Value& lv = l_res.value();
      const Value& rv = r_res.value();

      if (is_distinct) {
        if (lv.IsNull() && rv.IsNull()) {
          return Value::MakeBool(bin.op == BinaryOp::IS_NOT_DISTINCT_FROM);
        }
        if (lv.IsNull() || rv.IsNull()) {
          return Value::MakeBool(bin.op == BinaryOp::IS_DISTINCT_FROM);
        }
        if (lv.Type() != rv.Type() || !IsInlineComparableType(lv.Type().id)) {
          return EvalViaFallbackChunk(expr, row_vals, row_types, exec_ctx);
        }
        const bool eq = (CompareNonNullPgValues(lv, rv) == 0);
        return Value::MakeBool(bin.op == BinaryOp::IS_NOT_DISTINCT_FROM ? eq
                                                                        : !eq);
      }

      if (lv.IsNull() || rv.IsNull()) {
        return Value::Null(bin.return_type);
      }

      if (is_cmp) {
        if (lv.Type() == rv.Type() && IsInlineComparableType(lv.Type().id)) {
          const int cmp = CompareNonNullPgValues(lv, rv);
          return Value::MakeBool(ApplyCmpResult(bin.op, cmp));
        }
        return EvalViaFallbackChunk(expr, row_vals, row_types, exec_ctx);
      }

      if (is_concat) {
        if (lv.Type().id == TypeId::TEXT && rv.Type().id == TypeId::TEXT &&
            bin.return_type.id == TypeId::TEXT) {
          std::string out;
          out.reserve(lv.GetText().size() + rv.GetText().size());
          out.append(lv.GetText());
          out.append(rv.GetText());
          return Value::MakeText(std::move(out));
        }
        return EvalViaFallbackChunk(expr, row_vals, row_types, exec_ctx);
      }

      // Arithmetic (`+`, `-`, `*`, `/`, `%`): handle `INT4`, `INT8`, `FLOAT8`
      // inline with exact PG overflow/div-by-zero checks; delegate `NUMERIC`
      // and temporal arithmetic to `ExpressionExecutor`.
      if (lv.Type() == rv.Type() && lv.Type() == bin.return_type) {
        if (lv.Type().id == TypeId::INT4) {
          return EvalIntArithmetic<int32_t>(bin.op, lv.GetInt4(), rv.GetInt4());
        }
        if (lv.Type().id == TypeId::INT8) {
          return EvalIntArithmetic<int64_t>(bin.op, lv.GetInt8(), rv.GetInt8());
        }
        if (lv.Type().id == TypeId::FLOAT8) {
          return EvalFloatArithmetic(bin.op, lv.GetFloat8(), rv.GetFloat8());
        }
      }
      return EvalViaFallbackChunk(expr, row_vals, row_types, exec_ctx);
    }

    case PhysicalExprKind::COALESCE: {
      const auto& co = static_cast<const PhysicalCoalesceExpr&>(expr);
      for (const auto& arg : co.args) {
        if (arg == nullptr) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "PointExecutor: COALESCE missing arg");
        }
        auto v_res = EvalScalarExpr(*arg, row_vals, row_types, exec_ctx);
        if (!v_res.ok()) {
          return v_res.status();
        }
        if (!v_res.value().IsNull()) {
          return std::move(v_res).value();
        }
      }
      return Value::Null(co.return_type);
    }

    case PhysicalExprKind::CASE: {
      const auto& cs = static_cast<const PhysicalCaseExpr&>(expr);
      for (const PhysicalCaseWhen& w : cs.whens) {
        if (w.cond == nullptr || w.result == nullptr) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "PointExecutor: CASE missing when/result");
        }
        auto c_res = EvalScalarExpr(*w.cond, row_vals, row_types, exec_ctx);
        if (!c_res.ok()) {
          return c_res.status();
        }
        if (!c_res.value().IsNull() && c_res.value().GetBool()) {
          return EvalScalarExpr(*w.result, row_vals, row_types, exec_ctx);
        }
      }
      if (cs.else_expr != nullptr) {
        return EvalScalarExpr(*cs.else_expr, row_vals, row_types, exec_ctx);
      }
      return Value::Null(cs.return_type);
    }

    case PhysicalExprKind::SCALAR_FUNC:
    case PhysicalExprKind::SUBQUERY:
    case PhysicalExprKind::JSON_EXPR:
    case PhysicalExprKind::OUTER_COLUMN_REF:
      return EvalViaFallbackChunk(expr, row_vals, row_types, exec_ctx);
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "PointExecutor: unknown PhysicalExprKind");
}

// Evaluates and validates a `LIMIT` or `OFFSET` expression with exact SQLSTATE
// parity to `pipeline_builder_detail::EvaluateLimitOrOffsetExpr`.
[[nodiscard]] Result<std::optional<int64_t>> EvalPointLimitOrOffset(
    const PhysicalExpr* expr, std::string_view clause_name,
    const ExecContext& exec_ctx) {
  if (expr == nullptr) {
    return std::optional<int64_t>{std::nullopt};
  }

  auto val_res = EvalScalarExpr(*expr, {}, {}, exec_ctx);
  if (!val_res.ok()) {
    return val_res.status();
  }

  const Value& val = val_res.value();
  if (val.IsNull()) {
    return std::optional<int64_t>{std::nullopt};
  }

  int64_t count = 0;
  if (val.Type().id == TypeId::INT8) {
    count = val.GetInt8();
  } else if (val.Type().id == TypeId::INT4) {
    count = static_cast<int64_t>(val.GetInt4());
  } else {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "argument of " + std::string(clause_name) +
                             " must be type bigint, not type " +
                             val.Type().Name());
  }

  if (count < 0) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         std::string(clause_name) + " must not be negative");
  }

  return std::optional<int64_t>{count};
}

}  // namespace

Result<bool> ExecutePointSelect(const PointPlan& plan, Transaction* txn,
                                const ExecContext& exec_ctx,
                                std::vector<Value>* out_row) {
  if (plan.table == nullptr || txn == nullptr || out_row == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ExecutePointSelect called with null table, txn, or out_row");
  }

  out_row->clear();

  // 1. Cooperative cancellation and MVCC table-schema compatibility check.
  if (Status st = exec_ctx.CheckCancelled(); !st.ok()) {
    return st;
  }
  if (Status st = Catalog::CheckTableSnapshotCompatible(*plan.table, *txn);
      !st.ok()) {
    return st;
  }

  // 2. Validate LIMIT / OFFSET upfront so negative bounds fail identically to
  //    `PhysicalLimit`, and short-circuit with 0 storage reads when `limit == 0`
  //    or `offset >= 1` (a unique point lookup yields at most 1 row).
  if (plan.limit_expr != nullptr || plan.offset_expr != nullptr) {
    auto lim_res =
        EvalPointLimitOrOffset(plan.limit_expr.get(), "LIMIT", exec_ctx);
    if (!lim_res.ok()) {
      return lim_res.status();
    }
    auto off_res =
        EvalPointLimitOrOffset(plan.offset_expr.get(), "OFFSET", exec_ctx);
    if (!off_res.ok()) {
      return off_res.status();
    }

    if ((lim_res.value().has_value() && *lim_res.value() == 0) ||
        (off_res.value().has_value() && *off_res.value() >= 1)) {
      return false;
    }
  }

  // 3. Evaluate lookup key expressions in key order, breaking immediately on
  //    the first SQL `NULL` key to match `PhysicalIndexScan::EvaluateSpecRanges`
  //    exact short-circuit semantics (e.g. `k1 = NULL AND k2 = (1 / 0)`).
  std::vector<Value> key_vals;
  key_vals.reserve(plan.key_exprs.size());
  for (const auto& kexpr : plan.key_exprs) {
    if (kexpr == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "ExecutePointSelect: null key expression");
    }
    auto kv_res = EvalScalarExpr(*kexpr, {}, {}, exec_ctx);
    if (!kv_res.ok()) {
      return kv_res.status();
    }
    if (kv_res.value().IsNull()) {
      return false;
    }
    key_vals.push_back(std::move(kv_res).value());
  }

  // 4. Perform direct MVCC storage lookup (handles `TxnWriteBuffer` RYOW and
  //    `SERIALIZABLE` SSI point `SIRead` recording automatically) and decode
  //    only `plan.needed_col_indices`. Resolve physical `storage_id` at
  //    execution time against `txn->read_ts()` so cached `PointPlan`s route
  //    older MVCC snapshots to their pre-`TRUNCATE` generation accurately.
  const uint32_t read_sid =
      plan.table->effective_storage_id_for_read_ts(txn->read_ts());
  txn->RecordStorageTableMapping(read_sid, plan.table->table_id);

  std::vector<Value> needed_vals;
  if (!plan.unique_index.has_value()) {
    if (key_vals.size() != plan.table->pk_col_indices.size()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "ExecutePointSelect: PK key arity mismatch");
    }

    const std::string pk_key =
        KeyCodec::EncodeTableLogicalKey(read_sid, key_vals);
    if (plan.table->IsTieredCold()) {
      if (exec_ctx.services.columnar_manager == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "ExecutePointSelect: ColumnarManager unavailable for cold tiered "
            "partition");
      }
      const std::string_view raw_pk = (pk_key.size() >= 6)
                                          ? std::string_view(pk_key).substr(6)
                                          : std::string_view{};
      auto cold_res = exec_ctx.services.columnar_manager->LookupColdRowByPk(
          *plan.table, txn, txn->read_ts(), raw_pk, plan.needed_col_indices,
          /*include_statement=*/false, kOltpScanReadOptions);
      if (!cold_res.ok()) {
        return cold_res.status();
      }
      if (cold_res.value().status == ColdPkLookupStatus::NOT_FOUND ||
          cold_res.value().status == ColdPkLookupStatus::TOMBSTONED_IN_PATCH) {
        return false;
      }
      needed_vals = std::move(cold_res.value().decoded_needed);
    } else {
      auto row_res = txn->Get(pk_key, kOltpScanReadOptions);
      if (!row_res.ok()) {
        return row_res.status();
      }
      if (!row_res.value().has_value()) {
        return false;
      }

      TxnToastResolver toast_resolver(txn, /*include_statement=*/false,
                                      kOltpScanReadOptions);
      auto dec_res =
          DecodeTableRow(*plan.table, *row_res.value(), plan.full_table_types,
                         plan.needed_col_indices, &toast_resolver);
      if (!dec_res.ok()) {
        return dec_res.status();
      }
      needed_vals = std::move(dec_res).value();
    }
  } else {
    const IndexCatalogEntry& idx = *plan.unique_index;
    if (!idx.is_unique || key_vals.size() != idx.key_columns.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "ExecutePointSelect: unique secondary index arity mismatch");
    }

    const std::string idx_key = KeyCodec::EncodeIndexSearchPrefix(
        read_sid, idx.index_id, /*is_unique=*/true, key_vals, plan.idx_is_desc);
    auto idx_res = txn->Get(idx_key, kOltpScanReadOptions);
    if (!idx_res.ok()) {
      return idx_res.status();
    }
    if (!idx_res.value().has_value()) {
      return false;
    }

    if (plan.is_covering) {
      if (!plan.needed_col_indices.empty()) {
        auto dec_idx = KeyCodec::DecodeIndexEntry(
            idx_key, *idx_res.value(), /*is_unique=*/true, plan.idx_types,
            plan.idx_is_desc, plan.pk_types);
        if (!dec_idx.ok()) {
          return dec_idx.status();
        }
        const KeyCodec::DecodedIndexEntry& entry = dec_idx.value();
        needed_vals.reserve(plan.covering_slots.size());
        for (const PointPlan::CoveringSlot& slot : plan.covering_slots) {
          if (slot.from_idx) {
            needed_vals.push_back(entry.idx_vals[slot.pos]);
          } else {
            needed_vals.push_back(entry.pk_vals[slot.pos]);
          }
        }
      }
    } else {
      std::string pk_key;
      if (Status st = KeyCodec::BuildTableLogicalKeyFromIndexEntry(
              read_sid, idx_key, *idx_res.value(), /*is_unique=*/true,
              plan.idx_types, plan.idx_is_desc, plan.pk_types, &pk_key);
          !st.ok()) {
        return st;
      }

      auto base_res = txn->Get(pk_key, kOltpScanReadOptions);
      if (!base_res.ok()) {
        return base_res.status();
      }
      if (!base_res.value().has_value()) {
        RSQL_LOG(EXEC, ERROR, "point_select_orphan_index_entry",
                 KV("table_id", plan.table->table_id),
                 KV("table", plan.table->table_name),
                 KV("index_id", idx.index_id), KV("storage_id", read_sid));
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "ExecutePointSelect: secondary index entry references missing "
            "table row");
      }

      TxnToastResolver toast_resolver(txn, /*include_statement=*/false,
                                      kOltpScanReadOptions);
      auto dec_res =
          DecodeTableRow(*plan.table, *base_res.value(), plan.full_table_types,
                         plan.needed_col_indices, &toast_resolver);
      if (!dec_res.ok()) {
        return dec_res.status();
      }
      needed_vals = std::move(dec_res).value();
    }
  }

  // 5. Evaluate optional residual `WHERE` filter (SQL 3VL: keep strictly TRUE).
  if (plan.residual_filter != nullptr) {
    auto pred_res = EvalScalarExpr(*plan.residual_filter, needed_vals,
                                   plan.needed_col_types, exec_ctx);
    if (!pred_res.ok()) {
      return pred_res.status();
    }
    const Value& pv = pred_res.value();
    if (pv.IsNull()) {
      return false;
    }
    if (pv.Type().id != TypeId::BOOLEAN) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "ExecutePointSelect: residual filter did not evaluate to BOOLEAN");
    }
    if (!pv.GetBool()) {
      return false;
    }
  }

  // 6. Evaluate `SELECT` projection expressions directly into `*out_row`.
  out_row->reserve(plan.select_exprs.size());
  for (const auto& sel_expr : plan.select_exprs) {
    if (sel_expr == nullptr) {
      out_row->clear();
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "ExecutePointSelect: null select expression");
    }
    auto val_res =
        EvalScalarExpr(*sel_expr, needed_vals, plan.needed_col_types, exec_ctx);
    if (!val_res.ok()) {
      out_row->clear();
      return val_res.status();
    }
    out_row->push_back(std::move(val_res).value());
  }

  return true;
}

}  // namespace rocksql
