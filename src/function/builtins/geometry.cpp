// =============================================================================
// function/builtins/geometry.cpp — Built-In Stage 1A Spatial Functions (`ST_*`)
// =============================================================================
//
// Self-contained metadata, type resolution, and vectorized evaluation for
// Stage 1A PostGIS-compatible `GEOMETRY` scalar functions:
//   - Constructors & I/O formatters:
//       * `st_geomfromtext(text [, int4]) -> geometry`
//       * `st_geomfromewkt(text) -> geometry`
//       * `st_geomfromwkb(bytea [, int4]) -> geometry`
//       * `st_geomfromgeojson(text | jsonb) -> geometry`
//       * `st_astext(geometry) -> text`
//       * `st_asewkt(geometry) -> text`
//       * `st_asbinary(geometry) -> bytea`
//       * `st_asgeojson(geometry) -> text`
//       * `st_point(float8, float8 [, int4]) -> geometry`
//       * `st_makepoint(float8, float8) -> geometry`
//       * `st_makeenvelope(float8, float8, float8, float8 [, int4]) -> geometry`
//   - Metadata & coordinate accessors:
//       * `st_srid(geometry) -> int4`
//       * `st_setsrid(geometry, int4) -> geometry`
//       * `st_geometrytype(geometry) -> text`
//       * `st_isempty(geometry) -> boolean`
//       * `st_isvalid(geometry) -> boolean`
//       * `st_x(geometry) -> float8`, `st_y(geometry) -> float8`
//       * `st_xmin(geometry) -> float8`, `st_ymin(geometry) -> float8`
//       * `st_xmax(geometry) -> float8`, `st_ymax(geometry) -> float8`
//       * `st_envelope(geometry) -> geometry`
//       * `st_npoints(geometry) -> int8`
//
// Volatility & Strictness:
//   All 24 Stage 1A functions are marked `FunctionVolatility::IMMUTABLE` and
//   `is_strict = true` so expressions like
//   `GENERATED ALWAYS AS (ST_Point(lon, lat, 4326)) STORED` validate cleanly
//   and constant-fold safely in RBO.
// =============================================================================

#include "function/builtins/builtin_registration.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/geometry_codec.hpp"
#include "common/types/geometry_geos.hpp"
#include "common/types/geometry_types.hpp"
#include "common/types/type.hpp"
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

// Hints `Arg0Id` (or unconstrained `GEOMETRY` when `Arg0Id == TypeId::GEOMETRY`)
// for arguments `[0, OptIntStartIdx)` and `INT4` for trailing optional SRID.
template <TypeId Arg0Id, size_t OptIntStartIdx>
LogicalType HintPrefixAndOptInt4(
    size_t arg_idx, size_t /*total_args*/,
    const std::vector<BoundArgInfo>& /*bound_so_far*/,
    const LogicalType& /*expected_type*/) noexcept {
  if (arg_idx < OptIntStartIdx) {
    return (Arg0Id == TypeId::GEOMETRY) ? LogicalType::Geometry()
                                        : LogicalType{Arg0Id};
  }
  return LogicalType{TypeId::INT4};
}

// Accepts `TargetId`, untyped `SQL_NULL` (propagating `target` onto `$n`), or
// bare SQL `'...'` string literals coerced via `Cast(target)`.
template <TypeId TargetId>
Result<BoundArgAction> CheckLiteralOrTypedArg(std::string_view func_name,
                                              const BoundArgInfo& arg) {
  const LogicalType target = (TargetId == TypeId::GEOMETRY)
                                 ? LogicalType::Geometry()
                                 : LogicalType{TargetId};
  if (arg.type.id == TargetId) {
    return BoundArgAction::Keep();
  }
  if (arg.type.id == TypeId::SQL_NULL) {
    return BoundArgAction::CastAndPropagate(target, /*allow_widen=*/false);
  }
  if (arg.type.id == TypeId::TEXT && arg.is_string_literal) {
    return BoundArgAction::Cast(target);
  }
  return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                        "function {}({}) does not exist", func_name,
                        arg.type.Name());
}

// Resolves `(SourceId [, INT4]) -> GEOMETRY` (`st_geomfromtext`,
// `st_geomfromewkt`, `st_geomfromwkb`, `st_setsrid`).
template <TypeId SourceId, size_t MinA, size_t MaxA>
Result<FunctionBindResult> ResolveSourceAndOptSrid(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() < MinA || input.args.size() > MaxA) {
    const std::string expected =
        (MinA == MaxA) ? std::to_string(MinA)
                       : (std::to_string(MinA) + " or " + std::to_string(MaxA));
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects {} argument(s), got {}",
                          input.func_name, expected, input.args.size());
  }

  Result<BoundArgAction> first_act =
      (SourceId == TypeId::TEXT)
          ? CheckTextArg(input.func_name, input.args[0])
          : CheckLiteralOrTypedArg<SourceId>(input.func_name, input.args[0]);
  if (!first_act.ok()) {
    return first_act.status();
  }

  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());
  actions.push_back(std::move(first_act.value()));

  if (input.args.size() == 2u) {
    auto srid_act = CheckIntArg(input.func_name, input.args[1],
                                LogicalType{TypeId::INT4});
    if (!srid_act.ok()) {
      return srid_act.status();
    }
    actions.push_back(std::move(srid_act.value()));
  }

  return FunctionBindResult{
      .return_type = LogicalType::Geometry(),
      .arg_actions = std::move(actions),
  };
}

// Resolves `st_geomfromgeojson(text | jsonb) -> geometry`. Leaves concrete
// `TEXT` and `JSONB` untouched and defaults unhinted `$n` / `NULL` to `TEXT`.
Result<FunctionBindResult> ResolveGeomFromGeoJson(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() != 1u) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 1 argument, got {}",
                          input.func_name, input.args.size());
  }

  const BoundArgInfo& arg = input.args[0];
  BoundArgAction act = BoundArgAction::Keep();
  if (arg.type.id == TypeId::TEXT || arg.type.id == TypeId::JSONB) {
    act = BoundArgAction::Keep();
  } else if (arg.type.id == TypeId::SQL_NULL) {
    act = BoundArgAction::CastAndPropagate(LogicalType{TypeId::TEXT},
                                           /*allow_widen=*/false);
  } else {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {}({}) does not exist", input.func_name,
                          arg.type.Name());
  }

  return FunctionBindResult{
      .return_type = LogicalType::Geometry(),
      .arg_actions = {std::move(act)},
  };
}

// Resolves `(FLOAT8 x CoordCount [, INT4]) -> GEOMETRY` (`st_point`,
// `st_makepoint`, `st_makeenvelope`), coercing any numeric type via `FLOAT8`.
template <size_t CoordCount, size_t MinA, size_t MaxA>
Result<FunctionBindResult> ResolveCoordsAndOptSrid(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() < MinA || input.args.size() > MaxA) {
    const std::string expected =
        (MinA == MaxA) ? std::to_string(MinA)
                       : (std::to_string(MinA) + " or " + std::to_string(MaxA));
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects {} argument(s), got {}",
                          input.func_name, expected, input.args.size());
  }

  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());
  for (size_t i = 0; i < CoordCount; ++i) {
    auto coord_act = CheckFloat8Arg(input.func_name, input.args[i]);
    if (!coord_act.ok()) {
      return coord_act.status();
    }
    actions.push_back(std::move(coord_act.value()));
  }

  if (input.args.size() > CoordCount) {
    auto srid_act = CheckIntArg(input.func_name, input.args[CoordCount],
                                LogicalType{TypeId::INT4});
    if (!srid_act.ok()) {
      return srid_act.status();
    }
    actions.push_back(std::move(srid_act.value()));
  }

  return FunctionBindResult{
      .return_type = LogicalType::Geometry(),
      .arg_actions = std::move(actions),
  };
}

// Resolves any unary `(GEOMETRY) -> RetTypeId` scalar function.
template <TypeId RetTypeId>
Result<FunctionBindResult> ResolveUnaryGeometry(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() != 1u) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 1 argument, got {}",
                          input.func_name, input.args.size());
  }

  auto act =
      CheckLiteralOrTypedArg<TypeId::GEOMETRY>(input.func_name, input.args[0]);
  if (!act.ok()) {
    return act.status();
  }

  LogicalType ret_t = (RetTypeId == TypeId::GEOMETRY)
                          ? LogicalType::Geometry()
                          : LogicalType{RetTypeId};
  return FunctionBindResult{
      .return_type = std::move(ret_t),
      .arg_actions = {std::move(act.value())},
  };
}

// -----------------------------------------------------------------------------
// Vectorized Row Evaluators
// -----------------------------------------------------------------------------

[[nodiscard]] bool AnyArgNull(const std::vector<Vector>& arg_vecs,
                              size_t in_idx) noexcept {
  for (const Vector& v : arg_vecs) {
    if (v.IsNull(in_idx)) {
      return true;
    }
  }
  return false;
}

// Validates an explicit user-supplied SRID before passing to `ParseText` or
// `EncodeFromWkb` (which treat any negative value as "preserve embedded SRID").
[[nodiscard]] Status ValidateExplicitSrid(int32_t srid) {
  if (!IsValidGeometrySrid(srid)) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "geometry SRID {} out of range [0, {}]", srid,
                          kMaxGeometrySrid);
  }
  return Status::Ok();
}

Status EvalGeomFromTextRow(const LogicalType& /*return_type*/,
                           const std::vector<Vector>& arg_vecs, size_t in_idx,
                           Vector* dst, size_t out_idx,
                           const FunctionContext* /*ctx*/) {
  if (AnyArgNull(arg_vecs, in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  int32_t override_srid = -1;
  if (arg_vecs.size() >= 2u) {
    override_srid = arg_vecs[1].GetInt4(in_idx);
    if (Status st = ValidateExplicitSrid(override_srid); !st.ok()) {
      return st;
    }
  }

  auto res =
      geometry_codec::ParseText(arg_vecs[0].GetText(in_idx), override_srid);
  if (!res.ok()) {
    return res.status();
  }
  dst->SetGeometryBytes(out_idx, res.value());
  return Status::Ok();
}

Status EvalGeomFromWkbRow(const LogicalType& /*return_type*/,
                          const std::vector<Vector>& arg_vecs, size_t in_idx,
                          Vector* dst, size_t out_idx,
                          const FunctionContext* /*ctx*/) {
  if (AnyArgNull(arg_vecs, in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  int32_t override_srid = -1;
  if (arg_vecs.size() >= 2u) {
    override_srid = arg_vecs[1].GetInt4(in_idx);
    if (Status st = ValidateExplicitSrid(override_srid); !st.ok()) {
      return st;
    }
  }

  auto res = geometry_codec::EncodeFromWkb(arg_vecs[0].GetBytea(in_idx),
                                           override_srid);
  if (!res.ok()) {
    return res.status();
  }
  dst->SetGeometryBytes(out_idx, res.value());
  return Status::Ok();
}

Status EvalGeomFromGeoJsonRow(const LogicalType& /*return_type*/,
                              const std::vector<Vector>& arg_vecs,
                              size_t in_idx, Vector* dst, size_t out_idx,
                              const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  auto res = (arg_vecs[0].type().id == TypeId::JSONB)
                 ? geometry_codec::ParseGeoJsonBinary(arg_vecs[0].GetJsonb(in_idx))
                 : geometry_codec::ParseGeoJsonText(arg_vecs[0].GetText(in_idx));
  if (!res.ok()) {
    return res.status();
  }
  dst->SetGeometryBytes(out_idx, res.value());
  return Status::Ok();
}

Status EvalPointRow(const LogicalType& /*return_type*/,
                    const std::vector<Vector>& arg_vecs, size_t in_idx,
                    Vector* dst, size_t out_idx,
                    const FunctionContext* /*ctx*/) {
  if (AnyArgNull(arg_vecs, in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const int32_t srid =
      (arg_vecs.size() >= 3u) ? arg_vecs[2].GetInt4(in_idx) : 0;
  auto res = geometry_codec::EncodePoint(arg_vecs[0].GetFloat8(in_idx),
                                         arg_vecs[1].GetFloat8(in_idx), srid);
  if (!res.ok()) {
    return res.status();
  }
  dst->SetGeometryBytes(out_idx, res.value());
  return Status::Ok();
}

Status EvalMakeEnvelopeRow(const LogicalType& /*return_type*/,
                           const std::vector<Vector>& arg_vecs, size_t in_idx,
                           Vector* dst, size_t out_idx,
                           const FunctionContext* /*ctx*/) {
  if (AnyArgNull(arg_vecs, in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const int32_t srid =
      (arg_vecs.size() >= 5u) ? arg_vecs[4].GetInt4(in_idx) : 0;
  auto res = geometry_codec::EncodeEnvelope(
      arg_vecs[0].GetFloat8(in_idx), arg_vecs[1].GetFloat8(in_idx),
      arg_vecs[2].GetFloat8(in_idx), arg_vecs[3].GetFloat8(in_idx), srid);
  if (!res.ok()) {
    return res.status();
  }
  dst->SetGeometryBytes(out_idx, res.value());
  return Status::Ok();
}

Status EvalSetSridRow(const LogicalType& /*return_type*/,
                      const std::vector<Vector>& arg_vecs, size_t in_idx,
                      Vector* dst, size_t out_idx,
                      const FunctionContext* /*ctx*/) {
  if (AnyArgNull(arg_vecs, in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  auto res = geometry_codec::WithSrid(arg_vecs[0].GetGeometryBytes(in_idx),
                                      arg_vecs[1].GetInt4(in_idx));
  if (!res.ok()) {
    return res.status();
  }
  dst->SetGeometryBytes(out_idx, res.value());
  return Status::Ok();
}

// Shared row evaluator for unary `GEOMETRY -> TEXT | BYTEA | GEOMETRY` codecs.
template <Result<std::string> (*CodecFn)(std::string_view), TypeId DstType>
Status EvalUnaryGeometryCodecRow(const LogicalType& /*return_type*/,
                                 const std::vector<Vector>& arg_vecs,
                                 size_t in_idx, Vector* dst, size_t out_idx,
                                 const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  auto res = CodecFn(arg_vecs[0].GetGeometryBytes(in_idx));
  if (!res.ok()) {
    return res.status();
  }

  if constexpr (DstType == TypeId::TEXT) {
    dst->SetText(out_idx, res.value());
  } else if constexpr (DstType == TypeId::BYTEA) {
    dst->SetBytea(out_idx, res.value());
  } else {
    dst->SetGeometryBytes(out_idx, res.value());
  }
  return Status::Ok();
}

Status EvalSridRow(const LogicalType& /*return_type*/,
                   const std::vector<Vector>& arg_vecs, size_t in_idx,
                   Vector* dst, size_t out_idx,
                   const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  auto hdr_res =
      geometry_codec::ReadHeader(arg_vecs[0].GetGeometryBytes(in_idx));
  if (!hdr_res.ok()) {
    return hdr_res.status();
  }
  dst->SetInt4(out_idx, hdr_res.value().srid);
  return Status::Ok();
}

Status EvalGeometryTypeRow(const LogicalType& /*return_type*/,
                           const std::vector<Vector>& arg_vecs, size_t in_idx,
                           Vector* dst, size_t out_idx,
                           const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  auto hdr_res =
      geometry_codec::ReadHeader(arg_vecs[0].GetGeometryBytes(in_idx));
  if (!hdr_res.ok()) {
    return hdr_res.status();
  }
  dst->SetText(out_idx, GeometrySubtypeStName(hdr_res.value().subtype));
  return Status::Ok();
}

Status EvalIsEmptyRow(const LogicalType& /*return_type*/,
                      const std::vector<Vector>& arg_vecs, size_t in_idx,
                      Vector* dst, size_t out_idx,
                      const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  auto hdr_res =
      geometry_codec::ReadHeader(arg_vecs[0].GetGeometryBytes(in_idx));
  if (!hdr_res.ok()) {
    return hdr_res.status();
  }
  dst->SetBool(out_idx, hdr_res.value().is_empty());
  return Status::Ok();
}

Status EvalIsValidRow(const LogicalType& /*return_type*/,
                      const std::vector<Vector>& arg_vecs, size_t in_idx,
                      Vector* dst, size_t out_idx,
                      const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const std::string_view rsg1 = arg_vecs[0].GetGeometryBytes(in_idx);
  if (auto hdr_res = geometry_codec::ReadHeader(rsg1); !hdr_res.ok()) {
    return hdr_res.status();
  }

  auto valid_res = geometry_geos::IsValidWkb(geometry_codec::WkbSlice(rsg1));
  if (!valid_res.ok()) {
    return valid_res.status();
  }
  dst->SetBool(out_idx, valid_res.value());
  return Status::Ok();
}

template <bool IsX>
Status EvalPointCoordRow(const LogicalType& /*return_type*/,
                         const std::vector<Vector>& arg_vecs, size_t in_idx,
                         Vector* dst, size_t out_idx,
                         const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  auto hdr_res =
      geometry_codec::ReadHeader(arg_vecs[0].GetGeometryBytes(in_idx));
  if (!hdr_res.ok()) {
    return hdr_res.status();
  }

  const GeometryHeader& hdr = hdr_res.value();
  if (hdr.subtype != GeometrySubtype::POINT) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         IsX ? "Argument to ST_X() must be a Point"
                             : "Argument to ST_Y() must be a Point");
  }

  if (hdr.is_empty()) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  // Non-empty 2D Point stores exact `(x, y)` in `bbox.{min_x, min_y}`.
  dst->SetFloat8(out_idx, IsX ? hdr.bbox.min_x : hdr.bbox.min_y);
  return Status::Ok();
}

enum class BBoxCoordKind : uint8_t { MIN_X = 0, MIN_Y = 1, MAX_X = 2, MAX_Y = 3 };

template <BBoxCoordKind Kind>
Status EvalBBoxCoordRow(const LogicalType& /*return_type*/,
                        const std::vector<Vector>& arg_vecs, size_t in_idx,
                        Vector* dst, size_t out_idx,
                        const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  auto hdr_res =
      geometry_codec::ReadHeader(arg_vecs[0].GetGeometryBytes(in_idx));
  if (!hdr_res.ok()) {
    return hdr_res.status();
  }

  const GeometryHeader& hdr = hdr_res.value();
  if (hdr.is_empty()) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  double val = 0.0;
  switch (Kind) {
    case BBoxCoordKind::MIN_X:
      val = hdr.bbox.min_x;
      break;
    case BBoxCoordKind::MIN_Y:
      val = hdr.bbox.min_y;
      break;
    case BBoxCoordKind::MAX_X:
      val = hdr.bbox.max_x;
      break;
    case BBoxCoordKind::MAX_Y:
      val = hdr.bbox.max_y;
      break;
  }
  dst->SetFloat8(out_idx, val);
  return Status::Ok();
}

Status EvalNPointsRow(const LogicalType& /*return_type*/,
                      const std::vector<Vector>& arg_vecs, size_t in_idx,
                      Vector* dst, size_t out_idx,
                      const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const std::string_view rsg1 = arg_vecs[0].GetGeometryBytes(in_idx);
  if (auto hdr_res = geometry_codec::ReadHeader(rsg1); !hdr_res.ok()) {
    return hdr_res.status();
  }

  auto cnt_res = geometry_geos::CountWkbPoints(geometry_codec::WkbSlice(rsg1));
  if (!cnt_res.ok()) {
    return cnt_res.status();
  }
  dst->SetInt8(out_idx, cnt_res.value());
  return Status::Ok();
}

ScalarFunction MakeImmutableStrictScalar(std::string_view name, size_t min_args,
                                         size_t max_args,
                                         FuncArgHintFn arg_hint,
                                         ScalarFuncResolveFn resolve,
                                         ScalarFuncEvalFn eval) {
  return ScalarFunction{
      .name = name,
      .explain_name = name,
      .aliases = {},
      .min_args = min_args,
      .max_args = max_args,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = arg_hint,
      .resolve = resolve,
      .eval = eval,
      .is_strict = true,
  };
}

}  // namespace

void RegisterGeometryBuiltins(FunctionRegistry& registry) {
  // Constructors & I/O Formatters
  registry.RegisterScalar(MakeImmutableStrictScalar(
      "st_geomfromtext", 1, 2, &HintPrefixAndOptInt4<TypeId::TEXT, 1>,
      &ResolveSourceAndOptSrid<TypeId::TEXT, 1, 2>,
      &RunScalarRowLoop<&EvalGeomFromTextRow>));

  registry.RegisterScalar(MakeImmutableStrictScalar(
      "st_geomfromewkt", 1, 1, &HintAllText,
      &ResolveSourceAndOptSrid<TypeId::TEXT, 1, 1>,
      &RunScalarRowLoop<&EvalGeomFromTextRow>));

  registry.RegisterScalar(MakeImmutableStrictScalar(
      "st_geomfromwkb", 1, 2, &HintPrefixAndOptInt4<TypeId::BYTEA, 1>,
      &ResolveSourceAndOptSrid<TypeId::BYTEA, 1, 2>,
      &RunScalarRowLoop<&EvalGeomFromWkbRow>));

  registry.RegisterScalar(MakeImmutableStrictScalar(
      "st_geomfromgeojson", 1, 1, nullptr, &ResolveGeomFromGeoJson,
      &RunScalarRowLoop<&EvalGeomFromGeoJsonRow>));

  registry.RegisterScalar(MakeImmutableStrictScalar(
      "st_astext", 1, 1, &HintPrefixAndOptInt4<TypeId::GEOMETRY, 2>,
      &ResolveUnaryGeometry<TypeId::TEXT>,
      &RunScalarRowLoop<
          &EvalUnaryGeometryCodecRow<&geometry_codec::FormatWkt, TypeId::TEXT>>));

  registry.RegisterScalar(MakeImmutableStrictScalar(
      "st_asewkt", 1, 1, &HintPrefixAndOptInt4<TypeId::GEOMETRY, 2>,
      &ResolveUnaryGeometry<TypeId::TEXT>,
      &RunScalarRowLoop<&EvalUnaryGeometryCodecRow<&geometry_codec::FormatEwkt,
                                                   TypeId::TEXT>>));

  registry.RegisterScalar(MakeImmutableStrictScalar(
      "st_asbinary", 1, 1, &HintPrefixAndOptInt4<TypeId::GEOMETRY, 2>,
      &ResolveUnaryGeometry<TypeId::BYTEA>,
      &RunScalarRowLoop<&EvalUnaryGeometryCodecRow<&geometry_codec::FormatWkb,
                                                   TypeId::BYTEA>>));

  registry.RegisterScalar(MakeImmutableStrictScalar(
      "st_asgeojson", 1, 1, &HintPrefixAndOptInt4<TypeId::GEOMETRY, 2>,
      &ResolveUnaryGeometry<TypeId::TEXT>,
      &RunScalarRowLoop<
          &EvalUnaryGeometryCodecRow<&geometry_codec::FormatGeoJson,
                                     TypeId::TEXT>>));

  registry.RegisterScalar(MakeImmutableStrictScalar(
      "st_point", 2, 3, &HintPrefixAndOptInt4<TypeId::FLOAT8, 2>,
      &ResolveCoordsAndOptSrid<2, 2, 3>, &RunScalarRowLoop<&EvalPointRow>));

  registry.RegisterScalar(MakeImmutableStrictScalar(
      "st_makepoint", 2, 2, &HintAllFloat8, &ResolveCoordsAndOptSrid<2, 2, 2>,
      &RunScalarRowLoop<&EvalPointRow>));

  registry.RegisterScalar(MakeImmutableStrictScalar(
      "st_makeenvelope", 4, 5, &HintPrefixAndOptInt4<TypeId::FLOAT8, 4>,
      &ResolveCoordsAndOptSrid<4, 4, 5>,
      &RunScalarRowLoop<&EvalMakeEnvelopeRow>));

  // Metadata & Coordinate Accessors
  registry.RegisterScalar(MakeImmutableStrictScalar(
      "st_srid", 1, 1, &HintPrefixAndOptInt4<TypeId::GEOMETRY, 2>,
      &ResolveUnaryGeometry<TypeId::INT4>, &RunScalarRowLoop<&EvalSridRow>));

  registry.RegisterScalar(MakeImmutableStrictScalar(
      "st_setsrid", 2, 2, &HintPrefixAndOptInt4<TypeId::GEOMETRY, 1>,
      &ResolveSourceAndOptSrid<TypeId::GEOMETRY, 2, 2>,
      &RunScalarRowLoop<&EvalSetSridRow>));

  registry.RegisterScalar(MakeImmutableStrictScalar(
      "st_geometrytype", 1, 1, &HintPrefixAndOptInt4<TypeId::GEOMETRY, 2>,
      &ResolveUnaryGeometry<TypeId::TEXT>,
      &RunScalarRowLoop<&EvalGeometryTypeRow>));

  registry.RegisterScalar(MakeImmutableStrictScalar(
      "st_isempty", 1, 1, &HintPrefixAndOptInt4<TypeId::GEOMETRY, 2>,
      &ResolveUnaryGeometry<TypeId::BOOLEAN>,
      &RunScalarRowLoop<&EvalIsEmptyRow>));

  registry.RegisterScalar(MakeImmutableStrictScalar(
      "st_isvalid", 1, 1, &HintPrefixAndOptInt4<TypeId::GEOMETRY, 2>,
      &ResolveUnaryGeometry<TypeId::BOOLEAN>,
      &RunScalarRowLoop<&EvalIsValidRow>));

  registry.RegisterScalar(MakeImmutableStrictScalar(
      "st_x", 1, 1, &HintPrefixAndOptInt4<TypeId::GEOMETRY, 2>,
      &ResolveUnaryGeometry<TypeId::FLOAT8>,
      &RunScalarRowLoop<&EvalPointCoordRow<true>>));

  registry.RegisterScalar(MakeImmutableStrictScalar(
      "st_y", 1, 1, &HintPrefixAndOptInt4<TypeId::GEOMETRY, 2>,
      &ResolveUnaryGeometry<TypeId::FLOAT8>,
      &RunScalarRowLoop<&EvalPointCoordRow<false>>));

  registry.RegisterScalar(MakeImmutableStrictScalar(
      "st_xmin", 1, 1, &HintPrefixAndOptInt4<TypeId::GEOMETRY, 2>,
      &ResolveUnaryGeometry<TypeId::FLOAT8>,
      &RunScalarRowLoop<&EvalBBoxCoordRow<BBoxCoordKind::MIN_X>>));

  registry.RegisterScalar(MakeImmutableStrictScalar(
      "st_ymin", 1, 1, &HintPrefixAndOptInt4<TypeId::GEOMETRY, 2>,
      &ResolveUnaryGeometry<TypeId::FLOAT8>,
      &RunScalarRowLoop<&EvalBBoxCoordRow<BBoxCoordKind::MIN_Y>>));

  registry.RegisterScalar(MakeImmutableStrictScalar(
      "st_xmax", 1, 1, &HintPrefixAndOptInt4<TypeId::GEOMETRY, 2>,
      &ResolveUnaryGeometry<TypeId::FLOAT8>,
      &RunScalarRowLoop<&EvalBBoxCoordRow<BBoxCoordKind::MAX_X>>));

  registry.RegisterScalar(MakeImmutableStrictScalar(
      "st_ymax", 1, 1, &HintPrefixAndOptInt4<TypeId::GEOMETRY, 2>,
      &ResolveUnaryGeometry<TypeId::FLOAT8>,
      &RunScalarRowLoop<&EvalBBoxCoordRow<BBoxCoordKind::MAX_Y>>));

  registry.RegisterScalar(MakeImmutableStrictScalar(
      "st_envelope", 1, 1, &HintPrefixAndOptInt4<TypeId::GEOMETRY, 2>,
      &ResolveUnaryGeometry<TypeId::GEOMETRY>,
      &RunScalarRowLoop<
          &EvalUnaryGeometryCodecRow<&geometry_codec::ComputeEnvelopeGeometry,
                                     TypeId::GEOMETRY>>));

  registry.RegisterScalar(MakeImmutableStrictScalar(
      "st_npoints", 1, 1, &HintPrefixAndOptInt4<TypeId::GEOMETRY, 2>,
      &ResolveUnaryGeometry<TypeId::INT8>, &RunScalarRowLoop<&EvalNPointsRow>));
}

}  // namespace rocksql::function_detail
