// =============================================================================
// function/math_functions.cpp — Built-In Numeric & Math Scalar Functions
// =============================================================================
//
// Co-locates binding, metadata, and vectorized execution for SQL math scalar
// functions (`ABS`, with future math built-ins such as `ROUND`, `CEIL`,
// `FLOOR`, `POWER`, etc. added directly to this file).
// =============================================================================

#include "function/function_helpers.hpp"
#include "function/function_registry.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace rocksql::function_detail {
namespace {

// -----------------------------------------------------------------------------
// ABS(numeric) -> same numeric type
// -----------------------------------------------------------------------------

Result<std::unique_ptr<BoundExpr>> BindAbs(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType expected_type) {
  if (fc.args.size() != 1) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + " expects 1 argument, got " +
            std::to_string(fc.args.size()));
  }

  // Propagate numeric context hints so untyped `$1` parameters inside `ABS($1)`
  // inherit the surrounding numeric type when available.
  const LogicalType arg_expected = expected_type.IsNumeric()
                                       ? expected_type
                                       : LogicalType{TypeId::SQL_NULL};
  auto arg_res = binder_detail::BindExpr(*fc.args[0], ctx, arg_expected);
  if (!arg_res.ok()) {
    return arg_res.status();
  }

  std::unique_ptr<BoundExpr> arg = std::move(arg_res.value());
  const LogicalType arg_type = arg->return_type;
  if (!arg_type.IsNumeric() && arg_type.id != TypeId::SQL_NULL) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function abs(" + arg_type.Name() + ") does not exist");
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(arg));
  return MakeScalarFunc(self, arg_type, std::move(args));
}

Status EvalAbsRow(const BoundScalarFuncExpr& /*sf*/,
                  const std::vector<Vector>& arg_vecs, size_t in_idx,
                  Vector* dst, size_t out_idx, const ExecContext* /*ctx*/) {
  const Vector& arg_vec = arg_vecs[0];
  if (arg_vec.IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  // Guard signed two's-complement minimum values (`INT32_MIN`, `INT64_MIN`,
  // `INT128_MIN`) to report PostgreSQL `22003` instead of triggering signed UB.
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
      constexpr Int128 kMinInt128 = static_cast<Int128>(UInt128{1} << 127);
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

  return Status::Error(SqlState::UNDEFINED_FUNCTION,
                       "ABS requires numeric operand");
}

}  // namespace

// -----------------------------------------------------------------------------
// Category Registration
// -----------------------------------------------------------------------------

void RegisterMathFunctions(FunctionRegistry& registry) {
  registry.RegisterScalar(ScalarFunction{
      .name = "abs",
      .explain_name = "ABS",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindAbs,
      .eval = &RunScalarRowLoop<&EvalAbsRow>,
  });
}

}  // namespace rocksql::function_detail
