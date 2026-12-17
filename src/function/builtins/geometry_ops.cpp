// =============================================================================
// function/builtins/geometry_ops.cpp — Built-In Stage 1B Spatial Functions
// =============================================================================
//
// Self-contained metadata, type resolution, and vectorized evaluation for all
// 19 Stage 1B PostGIS-compatible `GEOMETRY` compute scalar functions:
//   - Bounding-box & OGC topological predicates:
//       * `st_bbox_overlaps` (`explain_name = "&&"`), `st_intersects`,
//         `st_contains`, `st_within`, `st_covers`, `st_coveredby`,
//         `st_touches`, `st_crosses`, `st_overlaps`, `st_equals`, `st_disjoint`
//   - Euclidean & WGS84 spherical distance/proximity:
//       * `st_distance(geometry, geometry) -> float8`
//       * `st_dwithin(geometry, geometry, float8) -> boolean`
//       * `st_distancesphere(geometry, geometry) -> float8`
//       * `st_dwithinsphere(geometry, geometry, float8) -> boolean`
//   - Planar measurements & centroid:
//       * `st_area(geometry) -> float8`, `st_length(geometry) -> float8`,
//         `st_perimeter(geometry) -> float8`, `st_centroid(geometry) -> geometry`
//
// Volatility, Strictness & Prepared Caching:
//   - All 19 functions are `FunctionVolatility::IMMUTABLE` and `is_strict = true`.
//   - Binary spatial predicates and distance kernels reuse
//     `FunctionContext::prepared_geom_cache` (owned by `ExpressionState`),
//     preparing `VectorType::CONSTANT` non-point non-empty operands once per
//     chunk (`force_prepare = true`) and repeating non-constant complex operands
//     (`force_prepare = false`) while skipping `POINT` and `EMPTY`.
// =============================================================================

#include "function/builtins/builtin_registration.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/geometry_codec.hpp"
#include "common/types/geometry_geos.hpp"
#include "common/types/geometry_ops.hpp"
#include "common/types/geometry_types.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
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

// Hints `GEOMETRY` for the first `GeomCount` arguments and `FLOAT8` for any
// trailing distance parameter.
template <size_t GeomCount>
LogicalType HintGeomAndOptFloat8(
    size_t arg_idx, size_t /*total_args*/,
    const std::vector<BoundArgInfo>& /*bound_so_far*/,
    const LogicalType& /*expected_type*/) noexcept {
  if (arg_idx < GeomCount) {
    return LogicalType::Geometry();
  }
  return LogicalType{TypeId::FLOAT8};
}

// Accepts `GEOMETRY`, untyped `SQL_NULL` (propagating `GEOMETRY` onto `$n`), or
// bare SQL `'...'` string literals coerced via `Cast(GEOMETRY)`.
[[nodiscard]] Result<BoundArgAction> CheckGeometryArg(
    std::string_view func_name, const BoundArgInfo& arg) {
  if (arg.type.id == TypeId::GEOMETRY) {
    return BoundArgAction::Keep();
  }
  if (arg.type.id == TypeId::SQL_NULL) {
    return BoundArgAction::CastAndPropagate(LogicalType::Geometry(),
                                            /*allow_widen=*/false);
  }
  if (arg.type.id == TypeId::TEXT && arg.is_string_literal) {
    return BoundArgAction::Cast(LogicalType::Geometry());
  }
  return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                        "function {}({}) does not exist", func_name,
                        arg.type.Name());
}

// Resolves unary `(GEOMETRY) -> RetTypeId` scalar functions.
template <TypeId RetTypeId>
Result<FunctionBindResult> ResolveUnaryGeometryOp(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() != 1u) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 1 argument, got {}",
                          input.func_name, input.args.size());
  }

  auto act = CheckGeometryArg(input.func_name, input.args[0]);
  if (!act.ok()) {
    return act.status();
  }

  LogicalType ret_t = (RetTypeId == TypeId::GEOMETRY) ? LogicalType::Geometry()
                                                      : LogicalType{RetTypeId};
  return FunctionBindResult{
      .return_type = std::move(ret_t),
      .arg_actions = {std::move(act).value()},
  };
}

// Resolves binary `(GEOMETRY, GEOMETRY) -> RetTypeId` scalar functions.
template <TypeId RetTypeId>
Result<FunctionBindResult> ResolveBinaryGeometryOp(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() != 2u) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 2 arguments, got {}",
                          input.func_name, input.args.size());
  }

  auto act0 = CheckGeometryArg(input.func_name, input.args[0]);
  if (!act0.ok()) {
    return act0.status();
  }
  auto act1 = CheckGeometryArg(input.func_name, input.args[1]);
  if (!act1.ok()) {
    return act1.status();
  }

  return FunctionBindResult{
      .return_type = LogicalType{RetTypeId},
      .arg_actions = {std::move(act0).value(), std::move(act1).value()},
  };
}

// Resolves ternary `(GEOMETRY, GEOMETRY, FLOAT8) -> BOOLEAN` proximity tests.
Result<FunctionBindResult> ResolveDWithinOp(const ScalarFunction& /*self*/,
                                            const FunctionBindInput& input) {
  if (input.args.size() != 3u) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 3 arguments, got {}",
                          input.func_name, input.args.size());
  }

  auto act0 = CheckGeometryArg(input.func_name, input.args[0]);
  if (!act0.ok()) {
    return act0.status();
  }
  auto act1 = CheckGeometryArg(input.func_name, input.args[1]);
  if (!act1.ok()) {
    return act1.status();
  }

  auto act2 = CheckFloat8Arg(input.func_name, input.args[2]);
  if (!act2.ok()) {
    return act2.status();
  }
  if (input.args[2].type.id == TypeId::SQL_NULL) {
    act2 = BoundArgAction::CastAndPropagate(LogicalType{TypeId::FLOAT8},
                                            /*allow_widen=*/false);
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::BOOLEAN},
      .arg_actions = {std::move(act0).value(), std::move(act1).value(),
                      std::move(act2).value()},
  };
}

// -----------------------------------------------------------------------------
// Prepared Geometry Slot Helper & Vectorized Compute Kernels
// -----------------------------------------------------------------------------

// Obtains a `PreparedGeometryHandle` when `cache != nullptr` and `rsg1` is a
// non-point, non-empty geometry (`POINT` and `EMPTY` skip preparation).
[[nodiscard]] Result<
    std::shared_ptr<const geometry_geos::PreparedGeometryHandle>>
MaybePrepareOperand(geometry_geos::PreparedGeometryCache* cache,
                    size_t slot_idx, std::string_view rsg1,
                    bool force_prepare) {
  if (cache == nullptr) {
    return std::shared_ptr<const geometry_geos::PreparedGeometryHandle>{};
  }

  auto hdr_res = geometry_codec::ReadHeader(rsg1);
  if (!hdr_res.ok()) {
    return hdr_res.status();
  }
  const GeometryHeader& hdr = hdr_res.value();
  if (hdr.is_empty() || hdr.subtype == GeometrySubtype::POINT) {
    return std::shared_ptr<const geometry_geos::PreparedGeometryHandle>{};
  }

  return cache->MaybeGetOrPrepare(slot_idx, geometry_codec::WkbSlice(rsg1),
                                  force_prepare);
}

// Resolves the prepared handle for operand `slot_idx` inside a vectorized chunk,
// preparing `VectorType::CONSTANT` operands at most once per chunk.
[[nodiscard]] Status ResolveSlotHandleForRow(
    geometry_geos::PreparedGeometryCache* cache, size_t slot_idx,
    std::string_view rsg1, bool is_const, bool* const_ready,
    std::shared_ptr<const geometry_geos::PreparedGeometryHandle>* const_handle,
    std::shared_ptr<const geometry_geos::PreparedGeometryHandle>* row_handle,
    const geometry_geos::PreparedGeometryHandle** out_ptr) {
  if (is_const) {
    if (!*const_ready) {
      auto prep_res =
          MaybePrepareOperand(cache, slot_idx, rsg1, /*force_prepare=*/true);
      if (!prep_res.ok()) {
        return prep_res.status();
      }
      *const_handle = std::move(prep_res).value();
      *const_ready = true;
    }
    *out_ptr = const_handle->get();
    return Status::Ok();
  }

  auto prep_res =
      MaybePrepareOperand(cache, slot_idx, rsg1, /*force_prepare=*/false);
  if (!prep_res.ok()) {
    return prep_res.status();
  }
  *row_handle = std::move(prep_res).value();
  *out_ptr = row_handle->get();
  return Status::Ok();
}

// Shared vectorized evaluator for all 14 prepared-aware binary/ternary spatial
// functions (`all_const` -> `VectorType::CONSTANT`; per-chunk constant handle
// caching; `UnifiedVectorFormat` unpack over `FLAT`/`CONSTANT`/`DICTIONARY`).
template <bool HasDistArg, typename RowEvalFn>
Status EvalBinaryGeomOpChunk(const LogicalType& return_type,
                             const std::vector<Vector>& arg_vecs,
                             bool all_const, size_t count, Vector* out,
                             const FunctionContext* ctx, RowEvalFn&& row_eval) {
  if (count == 0u) {
    out->Reset(0);
    return Status::Ok();
  }

  geometry_geos::PreparedGeometryCache* cache =
      (ctx != nullptr) ? ctx->prepared_geom_cache : nullptr;

  if (all_const) {
    for (const Vector& v : arg_vecs) {
      if (v.IsNull(0)) {
        out->SetConstant(Value::Null(return_type));
        return Status::Ok();
      }
    }

    const std::string_view rsg1_a = arg_vecs[0].GetGeometryBytes(0);
    const std::string_view rsg1_b = arg_vecs[1].GetGeometryBytes(0);
    auto prep_a =
        MaybePrepareOperand(cache, 0u, rsg1_a, /*force_prepare=*/false);
    if (!prep_a.ok()) {
      return prep_a.status();
    }
    auto prep_b =
        MaybePrepareOperand(cache, 1u, rsg1_b, /*force_prepare=*/false);
    if (!prep_b.ok()) {
      return prep_b.status();
    }

    const geometry_ops::PreparedPairView prep{prep_a.value().get(),
                                              prep_b.value().get()};
    const double dist = HasDistArg ? arg_vecs[2].GetFloat8(0) : 0.0;
    return row_eval(rsg1_a, rsg1_b, dist, prep, /*set_constant=*/true,
                    return_type, out, 0u);
  }

  for (const Vector& v : arg_vecs) {
    if (v.type().id == TypeId::SQL_NULL ||
        (v.vector_type() == VectorType::CONSTANT && v.IsNull(0))) {
      out->Reset(count);
      for (size_t i = 0; i < count; ++i) {
        out->SetNull(i);
      }
      return Status::Ok();
    }
  }

  constexpr size_t kNumArgs = HasDistArg ? 3u : 2u;
  UnifiedVectorFormat fmts[3];
  for (size_t a = 0; a < kNumArgs; ++a) {
    arg_vecs[a].ToUnifiedFormat(count, &fmts[a]);
  }
  const auto* sv_a = fmts[0].GetData<std::string_view>();
  const auto* sv_b = fmts[1].GetData<std::string_view>();
  const auto* dists = HasDistArg ? fmts[2].GetData<double>() : nullptr;

  const bool const_a = (arg_vecs[0].vector_type() == VectorType::CONSTANT);
  const bool const_b = (arg_vecs[1].vector_type() == VectorType::CONSTANT);
  bool const_a_ready = false;
  bool const_b_ready = false;
  std::shared_ptr<const geometry_geos::PreparedGeometryHandle> const_prep_a;
  std::shared_ptr<const geometry_geos::PreparedGeometryHandle> const_prep_b;

  out->Reset(count);
  for (size_t i = 0; i < count; ++i) {
    const uint32_t ia = fmts[0].get_index(i);
    const uint32_t ib = fmts[1].get_index(i);
    const uint32_t ic = HasDistArg ? fmts[2].get_index(i) : 0u;
    if (!fmts[0].IsValid(ia) || !fmts[1].IsValid(ib) ||
        (HasDistArg && !fmts[2].IsValid(ic))) {
      out->SetNull(i);
      continue;
    }

    const std::string_view rsg1_a = sv_a[ia];
    const std::string_view rsg1_b = sv_b[ib];

    std::shared_ptr<const geometry_geos::PreparedGeometryHandle> row_prep_a;
    std::shared_ptr<const geometry_geos::PreparedGeometryHandle> row_prep_b;
    const geometry_geos::PreparedGeometryHandle* ptr_a = nullptr;
    const geometry_geos::PreparedGeometryHandle* ptr_b = nullptr;

    if (Status st =
            ResolveSlotHandleForRow(cache, 0u, rsg1_a, const_a, &const_a_ready,
                                    &const_prep_a, &row_prep_a, &ptr_a);
        !st.ok()) {
      return st;
    }
    if (Status st =
            ResolveSlotHandleForRow(cache, 1u, rsg1_b, const_b, &const_b_ready,
                                    &const_prep_b, &row_prep_b, &ptr_b);
        !st.ok()) {
      return st;
    }

    const geometry_ops::PreparedPairView prep{ptr_a, ptr_b};
    const double dist = HasDistArg ? dists[ic] : 0.0;
    if (Status st = row_eval(rsg1_a, rsg1_b, dist, prep, /*set_constant=*/false,
                             return_type, out, i);
        !st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

Status WriteBoolOutput(bool val, bool set_constant, Vector* out, size_t idx) {
  if (set_constant) {
    out->SetConstant(Value::MakeBool(val));
  } else {
    out->SetBool(idx, val);
  }
  return Status::Ok();
}

Status WriteOptFloat8Output(const std::optional<double>& val, bool set_constant,
                            const LogicalType& return_type, Vector* out,
                            size_t idx) {
  if (!val.has_value()) {
    if (set_constant) {
      out->SetConstant(Value::Null(return_type));
    } else {
      out->SetNull(idx);
    }
    return Status::Ok();
  }
  if (set_constant) {
    out->SetConstant(Value::MakeFloat8(*val));
  } else {
    out->SetFloat8(idx, *val);
  }
  return Status::Ok();
}

// 10 OGC DE-9IM topological predicates.
template <geometry_geos::SpatialRelOp Op>
Status EvalSpatialRelChunk(const LogicalType& return_type,
                           const std::vector<Vector>& arg_vecs, bool all_const,
                           size_t count, Vector* out,
                           const FunctionContext* ctx) {
  return EvalBinaryGeomOpChunk</*HasDistArg=*/false>(
      return_type, arg_vecs, all_const, count, out, ctx,
      [](std::string_view a, std::string_view b, double /*dist*/,
         geometry_ops::PreparedPairView prep, bool set_constant,
         const LogicalType& /*ret_t*/, Vector* dst, size_t idx) -> Status {
        auto res = geometry_ops::EvalSpatialPredicate(Op, a, b, prep);
        if (!res.ok()) {
          return res.status();
        }
        return WriteBoolOutput(res.value(), set_constant, dst, idx);
      });
}

// `st_distance` and `st_distancesphere`.
template <bool IsSphere>
Status EvalDistanceChunk(const LogicalType& return_type,
                         const std::vector<Vector>& arg_vecs, bool all_const,
                         size_t count, Vector* out,
                         const FunctionContext* ctx) {
  return EvalBinaryGeomOpChunk</*HasDistArg=*/false>(
      return_type, arg_vecs, all_const, count, out, ctx,
      [](std::string_view a, std::string_view b, double /*dist*/,
         geometry_ops::PreparedPairView prep, bool set_constant,
         const LogicalType& ret_t, Vector* dst, size_t idx) -> Status {
        auto res = IsSphere ? geometry_ops::EvalDistanceSphere(a, b, prep)
                            : geometry_ops::EvalDistance(a, b, prep);
        if (!res.ok()) {
          return res.status();
        }
        return WriteOptFloat8Output(res.value(), set_constant, ret_t, dst, idx);
      });
}

// `st_dwithin` and `st_dwithinsphere`.
template <bool IsSphere>
Status EvalDWithinChunk(const LogicalType& return_type,
                        const std::vector<Vector>& arg_vecs, bool all_const,
                        size_t count, Vector* out, const FunctionContext* ctx) {
  return EvalBinaryGeomOpChunk</*HasDistArg=*/true>(
      return_type, arg_vecs, all_const, count, out, ctx,
      [](std::string_view a, std::string_view b, double dist,
         geometry_ops::PreparedPairView prep, bool set_constant,
         const LogicalType& /*ret_t*/, Vector* dst, size_t idx) -> Status {
        auto res = IsSphere ? geometry_ops::EvalDWithinSphere(a, b, dist, prep)
                            : geometry_ops::EvalDWithin(a, b, dist, prep);
        if (!res.ok()) {
          return res.status();
        }
        return WriteBoolOutput(res.value(), set_constant, dst, idx);
      });
}

// `st_bbox_overlaps` (`&&`) uses pure O(1) RSG1 header inspection with zero GEOS.
Status EvalBBoxOverlapsRow(const LogicalType& /*return_type*/,
                           const std::vector<Vector>& arg_vecs, size_t in_idx,
                           Vector* dst, size_t out_idx,
                           const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }
  auto res =
      geometry_ops::EvalBBoxOverlaps(arg_vecs[0].GetGeometryBytes(in_idx),
                                     arg_vecs[1].GetGeometryBytes(in_idx));
  if (!res.ok()) {
    return res.status();
  }
  dst->SetBool(out_idx, res.value());
  return Status::Ok();
}

// Unary metrics (`ST_Area`, `ST_Length`, `ST_Perimeter`).
template <Result<double> (*MetricFn)(std::string_view)>
Status EvalUnaryMetricRow(const LogicalType& /*return_type*/,
                          const std::vector<Vector>& arg_vecs, size_t in_idx,
                          Vector* dst, size_t out_idx,
                          const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }
  auto res = MetricFn(arg_vecs[0].GetGeometryBytes(in_idx));
  if (!res.ok()) {
    return res.status();
  }
  dst->SetFloat8(out_idx, res.value());
  return Status::Ok();
}

Status EvalCentroidRow(const LogicalType& /*return_type*/,
                       const std::vector<Vector>& arg_vecs, size_t in_idx,
                       Vector* dst, size_t out_idx,
                       const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }
  auto res = geometry_ops::EvalCentroid(arg_vecs[0].GetGeometryBytes(in_idx));
  if (!res.ok()) {
    return res.status();
  }
  dst->SetGeometryBytes(out_idx, res.value());
  return Status::Ok();
}

ScalarFunction MakeSpatialOpsScalar(std::string_view name,
                                    std::string_view explain_name, size_t arity,
                                    FuncArgHintFn arg_hint,
                                    ScalarFuncResolveFn resolve,
                                    ScalarFuncEvalFn eval) {
  return ScalarFunction{
      .name = name,
      .explain_name = explain_name,
      .aliases = {},
      .min_args = arity,
      .max_args = arity,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = arg_hint,
      .resolve = resolve,
      .eval = eval,
      .is_strict = true,
  };
}

}  // namespace

void RegisterGeometryOpsBuiltins(FunctionRegistry& registry) {
  using geometry_geos::SpatialRelOp;

  // Bounding-Box & 10 OGC DE-9IM Spatial Predicates
  registry.RegisterScalar(MakeSpatialOpsScalar(
      "st_bbox_overlaps", "&&", 2, &HintGeomAndOptFloat8<2>,
      &ResolveBinaryGeometryOp<TypeId::BOOLEAN>,
      &RunScalarRowLoop<&EvalBBoxOverlapsRow>));

  registry.RegisterScalar(MakeSpatialOpsScalar(
      "st_intersects", "st_intersects", 2, &HintGeomAndOptFloat8<2>,
      &ResolveBinaryGeometryOp<TypeId::BOOLEAN>,
      &EvalSpatialRelChunk<SpatialRelOp::INTERSECTS>));

  registry.RegisterScalar(MakeSpatialOpsScalar(
      "st_contains", "st_contains", 2, &HintGeomAndOptFloat8<2>,
      &ResolveBinaryGeometryOp<TypeId::BOOLEAN>,
      &EvalSpatialRelChunk<SpatialRelOp::CONTAINS>));

  registry.RegisterScalar(MakeSpatialOpsScalar(
      "st_within", "st_within", 2, &HintGeomAndOptFloat8<2>,
      &ResolveBinaryGeometryOp<TypeId::BOOLEAN>,
      &EvalSpatialRelChunk<SpatialRelOp::WITHIN>));

  registry.RegisterScalar(MakeSpatialOpsScalar(
      "st_covers", "st_covers", 2, &HintGeomAndOptFloat8<2>,
      &ResolveBinaryGeometryOp<TypeId::BOOLEAN>,
      &EvalSpatialRelChunk<SpatialRelOp::COVERS>));

  registry.RegisterScalar(MakeSpatialOpsScalar(
      "st_coveredby", "st_coveredby", 2, &HintGeomAndOptFloat8<2>,
      &ResolveBinaryGeometryOp<TypeId::BOOLEAN>,
      &EvalSpatialRelChunk<SpatialRelOp::COVERED_BY>));

  registry.RegisterScalar(MakeSpatialOpsScalar(
      "st_touches", "st_touches", 2, &HintGeomAndOptFloat8<2>,
      &ResolveBinaryGeometryOp<TypeId::BOOLEAN>,
      &EvalSpatialRelChunk<SpatialRelOp::TOUCHES>));

  registry.RegisterScalar(MakeSpatialOpsScalar(
      "st_crosses", "st_crosses", 2, &HintGeomAndOptFloat8<2>,
      &ResolveBinaryGeometryOp<TypeId::BOOLEAN>,
      &EvalSpatialRelChunk<SpatialRelOp::CROSSES>));

  registry.RegisterScalar(MakeSpatialOpsScalar(
      "st_overlaps", "st_overlaps", 2, &HintGeomAndOptFloat8<2>,
      &ResolveBinaryGeometryOp<TypeId::BOOLEAN>,
      &EvalSpatialRelChunk<SpatialRelOp::OVERLAPS>));

  registry.RegisterScalar(MakeSpatialOpsScalar(
      "st_equals", "st_equals", 2, &HintGeomAndOptFloat8<2>,
      &ResolveBinaryGeometryOp<TypeId::BOOLEAN>,
      &EvalSpatialRelChunk<SpatialRelOp::EQUALS>));

  registry.RegisterScalar(MakeSpatialOpsScalar(
      "st_disjoint", "st_disjoint", 2, &HintGeomAndOptFloat8<2>,
      &ResolveBinaryGeometryOp<TypeId::BOOLEAN>,
      &EvalSpatialRelChunk<SpatialRelOp::DISJOINT>));

  // Euclidean & Spherical Distance / Proximity Functions
  registry.RegisterScalar(MakeSpatialOpsScalar(
      "st_distance", "st_distance", 2, &HintGeomAndOptFloat8<2>,
      &ResolveBinaryGeometryOp<TypeId::FLOAT8>,
      &EvalDistanceChunk</*IsSphere=*/false>));

  registry.RegisterScalar(MakeSpatialOpsScalar(
      "st_dwithin", "st_dwithin", 3, &HintGeomAndOptFloat8<2>,
      &ResolveDWithinOp, &EvalDWithinChunk</*IsSphere=*/false>));

  registry.RegisterScalar(MakeSpatialOpsScalar(
      "st_distancesphere", "st_distancesphere", 2, &HintGeomAndOptFloat8<2>,
      &ResolveBinaryGeometryOp<TypeId::FLOAT8>,
      &EvalDistanceChunk</*IsSphere=*/true>));

  registry.RegisterScalar(MakeSpatialOpsScalar(
      "st_dwithinsphere", "st_dwithinsphere", 3, &HintGeomAndOptFloat8<2>,
      &ResolveDWithinOp, &EvalDWithinChunk</*IsSphere=*/true>));

  // Planar Measurements & Centroid
  registry.RegisterScalar(MakeSpatialOpsScalar(
      "st_area", "st_area", 1, &HintGeomAndOptFloat8<1>,
      &ResolveUnaryGeometryOp<TypeId::FLOAT8>,
      &RunScalarRowLoop<&EvalUnaryMetricRow<&geometry_ops::EvalArea>>));

  registry.RegisterScalar(MakeSpatialOpsScalar(
      "st_length", "st_length", 1, &HintGeomAndOptFloat8<1>,
      &ResolveUnaryGeometryOp<TypeId::FLOAT8>,
      &RunScalarRowLoop<&EvalUnaryMetricRow<&geometry_ops::EvalLength>>));

  registry.RegisterScalar(MakeSpatialOpsScalar(
      "st_perimeter", "st_perimeter", 1, &HintGeomAndOptFloat8<1>,
      &ResolveUnaryGeometryOp<TypeId::FLOAT8>,
      &RunScalarRowLoop<&EvalUnaryMetricRow<&geometry_ops::EvalPerimeter>>));

  registry.RegisterScalar(MakeSpatialOpsScalar(
      "st_centroid", "st_centroid", 1, &HintGeomAndOptFloat8<1>,
      &ResolveUnaryGeometryOp<TypeId::GEOMETRY>,
      &RunScalarRowLoop<&EvalCentroidRow>));
}

}  // namespace rocksql::function_detail
