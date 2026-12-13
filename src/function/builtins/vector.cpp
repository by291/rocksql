// =============================================================================
// function/builtins/vector.cpp — Built-In `VECTOR(dim)` Distance & Utility Ops
// =============================================================================
//
// Self-contained metadata, type resolution, and vectorized evaluation for
// `pgvector`-compatible vector functions:
//   - Distance functions & operator targets:
//       * `l2_distance(vector, vector) -> float8`        (operator `<->`)
//       * `cosine_distance(vector, vector) -> float8`    (operator `<=>`)
//       * `neg_inner_product(vector, vector) -> float8`  (operator `<#>`)
//       * `inner_product(vector, vector) -> float8`      (positive `a · b`)
//   - Vector inspection & transformation:
//       * `vector_dims(vector) -> int4`
//       * `vector_norm(vector) -> float8`
//       * `l2_normalize(vector) -> vector`
//       * `subvector(vector, int4, int4) -> vector`
// =============================================================================

#include "function/builtins/builtin_registration.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/vector_codec.hpp"
#include "common/types/vector_ops.hpp"
#include "common/vector/vector.hpp"
#include "function/eval_helpers.hpp"
#include "function/function_bind.hpp"
#include "function/function_context.hpp"
#include "function/function_registry.hpp"
#include "function/scalar_function.hpp"

namespace rocksql::function_detail {
namespace {

// -----------------------------------------------------------------------------
// Argument Hints & Signature Resolvers
// -----------------------------------------------------------------------------

LogicalType HintAllVector(size_t /*arg_idx*/, size_t /*total_args*/,
                          const std::vector<BoundArgInfo>& bound_so_far,
                          const LogicalType& /*expected_type*/) noexcept {
  for (const BoundArgInfo& arg : bound_so_far) {
    if (arg.type.id == TypeId::VECTOR && arg.type.vector_dim > 0) {
      return arg.type;
    }
  }
  return LogicalType::Vector();
}

LogicalType HintSubvector(size_t arg_idx, size_t /*total_args*/,
                          const std::vector<BoundArgInfo>& /*bound_so_far*/,
                          const LogicalType& /*expected_type*/) noexcept {
  return (arg_idx == 0) ? LogicalType::Vector() : LogicalType{TypeId::INT4};
}

// Accepts `VECTOR`, untyped `SQL_NULL`, or bare string literals (`'[1,2,3]'`)
// with implicit cast to `target_vec_type`.
Result<BoundArgAction> CheckVectorArg(std::string_view func_name,
                                      const BoundArgInfo& arg,
                                      const LogicalType& target_vec_type) {
  if (arg.type.id == TypeId::VECTOR) {
    return BoundArgAction::Keep();
  }
  if (arg.type.id == TypeId::SQL_NULL ||
      (arg.type.id == TypeId::TEXT && arg.is_string_literal)) {
    return BoundArgAction::Cast(target_vec_type);
  }
  return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                        "function {}({}) does not exist", func_name,
                        arg.type.Name());
}

Result<FunctionBindResult> ResolveBinaryVectorToFloat8(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() != 2) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 2 arguments, got {}",
                          input.func_name, input.args.size());
  }

  // Prefer a known fixed dimension from either argument when coercing an
  // untyped literal or `$n` parameter on the opposite side.
  LogicalType target_vec = LogicalType::Vector();
  for (const BoundArgInfo& arg : input.args) {
    if (arg.type.id == TypeId::VECTOR && arg.type.vector_dim > 0) {
      target_vec = arg.type;
      break;
    }
  }

  auto a0 = CheckVectorArg(input.func_name, input.args[0], target_vec);
  if (!a0.ok()) {
    return a0.status();
  }
  auto a1 = CheckVectorArg(input.func_name, input.args[1], target_vec);
  if (!a1.ok()) {
    return a1.status();
  }

  // Reject compile-time fixed-dimension mismatches immediately (`22000`).
  if (input.args[0].type.id == TypeId::VECTOR &&
      input.args[1].type.id == TypeId::VECTOR &&
      input.args[0].type.vector_dim > 0 && input.args[1].type.vector_dim > 0 &&
      input.args[0].type.vector_dim != input.args[1].type.vector_dim) {
    return Status::Errorf(
        SqlState::DATA_EXCEPTION, "different vector dimensions {} and {}",
        input.args[0].type.vector_dim, input.args[1].type.vector_dim);
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::FLOAT8},
      .arg_actions = {std::move(a0.value()), std::move(a1.value())},
  };
}

template <TypeId RetType>
Result<FunctionBindResult> ResolveUnaryVectorScalar(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() != 1) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 1 argument, got {}",
                          input.func_name, input.args.size());
  }

  auto a0 =
      CheckVectorArg(input.func_name, input.args[0], LogicalType::Vector());
  if (!a0.ok()) {
    return a0.status();
  }

  LogicalType ret_t =
      (RetType == TypeId::VECTOR && input.args[0].type.id == TypeId::VECTOR)
          ? input.args[0].type
          : LogicalType{RetType};
  return FunctionBindResult{
      .return_type = std::move(ret_t),
      .arg_actions = {std::move(a0.value())},
  };
}

Result<FunctionBindResult> ResolveSubvector(const ScalarFunction& /*self*/,
                                            const FunctionBindInput& input) {
  if (input.args.size() != 3) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function subvector expects 3 arguments, got {}",
                          input.args.size());
  }

  auto a0 = CheckVectorArg("subvector", input.args[0], LogicalType::Vector());
  if (!a0.ok()) {
    return a0.status();
  }
  auto a1 = CheckIntArg("subvector", input.args[1], LogicalType{TypeId::INT4});
  if (!a1.ok()) {
    return a1.status();
  }
  auto a2 = CheckIntArg("subvector", input.args[2], LogicalType{TypeId::INT4});
  if (!a2.ok()) {
    return a2.status();
  }

  return FunctionBindResult{
      .return_type = LogicalType::Vector(),
      .arg_actions = {std::move(a0.value()), std::move(a1.value()),
                      std::move(a2.value())},
  };
}

// -----------------------------------------------------------------------------
// Vectorized Row Evaluators
// -----------------------------------------------------------------------------

template <Result<double> (*DistFn)(std::string_view, std::string_view)>
Status EvalBinaryVectorDistanceRow(const LogicalType& /*return_type*/,
                                   const std::vector<Vector>& arg_vecs,
                                   size_t in_idx, Vector* dst, size_t out_idx,
                                   const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  auto res = DistFn(arg_vecs[0].GetVectorBytes(in_idx),
                    arg_vecs[1].GetVectorBytes(in_idx));
  if (!res.ok()) {
    return res.status();
  }
  dst->SetFloat8(out_idx, res.value());
  return Status::Ok();
}

Status EvalVectorDimsRow(const LogicalType& /*return_type*/,
                         const std::vector<Vector>& arg_vecs, size_t in_idx,
                         Vector* dst, size_t out_idx,
                         const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const size_t dim =
      vector_codec::VectorDim(arg_vecs[0].GetVectorBytes(in_idx));
  dst->SetInt4(out_idx, static_cast<int32_t>(dim));
  return Status::Ok();
}

Status EvalVectorNormRow(const LogicalType& /*return_type*/,
                         const std::vector<Vector>& arg_vecs, size_t in_idx,
                         Vector* dst, size_t out_idx,
                         const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  dst->SetFloat8(
      out_idx, vector_ops::VectorNormBytes(arg_vecs[0].GetVectorBytes(in_idx)));
  return Status::Ok();
}

Status EvalL2NormalizeRow(const LogicalType& /*return_type*/,
                          const std::vector<Vector>& arg_vecs, size_t in_idx,
                          Vector* dst, size_t out_idx,
                          const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const std::string normalized =
      vector_ops::NormalizeL2Bytes(arg_vecs[0].GetVectorBytes(in_idx));
  dst->SetVectorBytes(out_idx, normalized);
  return Status::Ok();
}

Status EvalSubvectorRow(const LogicalType& /*return_type*/,
                        const std::vector<Vector>& arg_vecs, size_t in_idx,
                        Vector* dst, size_t out_idx,
                        const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx) ||
      arg_vecs[2].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const std::string_view raw = arg_vecs[0].GetVectorBytes(in_idx);
  const int64_t dim = static_cast<int64_t>(vector_codec::VectorDim(raw));
  const int64_t start = static_cast<int64_t>(arg_vecs[1].GetInt4(in_idx));
  const int64_t count = static_cast<int64_t>(arg_vecs[2].GetInt4(in_idx));

  if (count < 1) {
    return Status::Error(SqlState::DATA_EXCEPTION,
                         "vector must have at least 1 dimension");
  }

  // Matches `pgvector` `subvector(vector, start, count)` clamping semantics:
  // `start` is 1-based; computes the intersection `[start, start + count - 1]`
  // with `[1, dim]`.
  const int64_t end = start + count;
  const int64_t eff_start = (start < 1) ? 1 : start;
  const int64_t eff_end = (end > dim + 1) ? (dim + 1) : end;
  const int64_t eff_len = eff_end - eff_start;
  if (eff_len < 1) {
    return Status::Error(SqlState::DATA_EXCEPTION,
                         "vector must have at least 1 dimension");
  }

  const size_t byte_off = static_cast<size_t>(eff_start - 1) * sizeof(float);
  const size_t byte_len = static_cast<size_t>(eff_len) * sizeof(float);
  dst->SetVectorBytes(out_idx, raw.substr(byte_off, byte_len));
  return Status::Ok();
}

}  // namespace

void RegisterVectorBuiltins(FunctionRegistry& registry) {
  registry.RegisterScalar(ScalarFunction{
      .name = "l2_distance",
      .explain_name = "l2_distance",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintAllVector,
      .resolve = &ResolveBinaryVectorToFloat8,
      .eval = &RunScalarRowLoop<
          &EvalBinaryVectorDistanceRow<&vector_ops::L2DistanceBytes>>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "cosine_distance",
      .explain_name = "cosine_distance",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintAllVector,
      .resolve = &ResolveBinaryVectorToFloat8,
      .eval = &RunScalarRowLoop<
          &EvalBinaryVectorDistanceRow<&vector_ops::CosineDistanceBytes>>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "inner_product",
      .explain_name = "inner_product",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintAllVector,
      .resolve = &ResolveBinaryVectorToFloat8,
      .eval = &RunScalarRowLoop<
          &EvalBinaryVectorDistanceRow<&vector_ops::InnerProductBytes>>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "neg_inner_product",
      .explain_name = "neg_inner_product",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintAllVector,
      .resolve = &ResolveBinaryVectorToFloat8,
      .eval = &RunScalarRowLoop<
          &EvalBinaryVectorDistanceRow<&vector_ops::NegInnerProductBytes>>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "vector_dims",
      .explain_name = "vector_dims",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintAllVector,
      .resolve = &ResolveUnaryVectorScalar<TypeId::INT4>,
      .eval = &RunScalarRowLoop<&EvalVectorDimsRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "vector_norm",
      .explain_name = "vector_norm",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintAllVector,
      .resolve = &ResolveUnaryVectorScalar<TypeId::FLOAT8>,
      .eval = &RunScalarRowLoop<&EvalVectorNormRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "l2_normalize",
      .explain_name = "l2_normalize",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintAllVector,
      .resolve = &ResolveUnaryVectorScalar<TypeId::VECTOR>,
      .eval = &RunScalarRowLoop<&EvalL2NormalizeRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "subvector",
      .explain_name = "subvector",
      .aliases = {},
      .min_args = 3,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintSubvector,
      .resolve = &ResolveSubvector,
      .eval = &RunScalarRowLoop<&EvalSubvectorRow>,
      .is_strict = true,
  });
}

}  // namespace rocksql::function_detail
