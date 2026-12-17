// =============================================================================
// function/builtins/agg_geometry.cpp — Built-In Spatial Aggregate (`ST_Extent`)
// =============================================================================
//
// Self-contained metadata, type resolution, fixed-size 48-byte POD accumulator
// state (`AggDynamicGrowthKind::NONE`), vectorized batch `Update`/`Combine`,
// and 37-byte LE spill serialization for `st_extent(geometry) -> geometry`.
//
// Semantics:
//   - Ignores SQL `NULL` rows.
//   - Enforces strict SRID compatibility (`CheckCompatibleSrid`) across EVERY
//     non-NULL input — including `EMPTY` geometries with a non-zero SRID —
//     raising SQLSTATE `22023` on mixed non-zero SRIDs.
//   - Returns SQL `NULL` when all inputs are `NULL` or `EMPTY`.
//   - Otherwise emits `EncodeEnvelope(min_x, min_y, max_x, max_y, srid)`:
//     a `POINT` for single-point degenerate extents, a 2-point `LINESTRING`
//     for 1D-degenerate extents, or a 5-vertex closed `POLYGON`.
// =============================================================================

#include "function/builtins/builtin_registration.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <new>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/base/binary_codec.hpp"
#include "common/base/status.hpp"
#include "common/types/geometry_codec.hpp"
#include "common/types/geometry_ops.hpp"
#include "common/types/geometry_types.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/vector.hpp"
#include "function/aggregate_function.hpp"
#include "function/builtins/agg_internal.hpp"
#include "function/function_bind.hpp"
#include "function/function_registry.hpp"

namespace rocksql::function_detail {
namespace {

// Fixed-size 48-byte POD state (`AggDynamicGrowthKind::NONE`, `destroy = nullptr`).
struct StExtentState {
  bool has_bbox = false;
  BBox2D bbox{};
  int32_t srid = 0;
};
static_assert(sizeof(StExtentState) == 48u,
              "StExtentState must remain a fixed 48-byte POD");
static_assert(alignof(StExtentState) == 8u,
              "StExtentState must maintain 8-byte double alignment");
static_assert(std::is_trivially_destructible_v<StExtentState>,
              "StExtentState must be trivially destructible");

inline constexpr size_t kSerializedStExtentBytes = 37u;

LogicalType HintStExtentArg(size_t arg_idx, size_t /*total_args*/,
                            const std::vector<BoundArgInfo>& /*bound_so_far*/,
                            const LogicalType& /*expected_type*/) noexcept {
  return (arg_idx == 0u) ? LogicalType::Geometry()
                         : LogicalType{TypeId::INVALID};
}

Result<FunctionBindResult> ResolveStExtentAgg(const AggregateFunction& /*self*/,
                                              const FunctionBindInput& input) {
  if (input.is_star) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {}(*) does not exist", input.func_name);
  }
  if (input.args.size() != 1u) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 1 argument, got {}",
                          input.func_name, input.args.size());
  }

  const BoundArgInfo& arg = input.args[0];
  BoundArgAction act = BoundArgAction::Keep();
  if (arg.type.id == TypeId::GEOMETRY) {
    act = BoundArgAction::Keep();
  } else if (arg.type.id == TypeId::SQL_NULL) {
    act = BoundArgAction::CastAndPropagate(LogicalType::Geometry(),
                                           /*allow_widen=*/false);
  } else if (arg.type.id == TypeId::TEXT && arg.is_string_literal) {
    act = BoundArgAction::Cast(LogicalType::Geometry());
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

[[nodiscard]] Status AccumulateStExtent(StExtentState* st,
                                        std::string_view rsg1) {
  auto hdr_res = geometry_codec::ReadHeader(rsg1);
  if (!hdr_res.ok()) {
    return hdr_res.status();
  }
  const GeometryHeader& hdr = hdr_res.value();

  // Enforce SRID compatibility even for EMPTY inputs so mixed non-zero SRIDs
  // always surface SQLSTATE 22023.
  if (Status srid_st = geometry_ops::CheckCompatibleSrid(st->srid, hdr.srid);
      !srid_st.ok()) {
    return srid_st;
  }
  if (st->srid == 0 && hdr.srid != 0) {
    st->srid = hdr.srid;
  }

  if (!hdr.is_empty()) {
    if (!st->has_bbox) {
      st->bbox = hdr.bbox;
      st->has_bbox = true;
    } else {
      st->bbox.min_x = std::min(st->bbox.min_x, hdr.bbox.min_x);
      st->bbox.min_y = std::min(st->bbox.min_y, hdr.bbox.min_y);
      st->bbox.max_x = std::max(st->bbox.max_x, hdr.bbox.max_x);
      st->bbox.max_y = std::max(st->bbox.max_y, hdr.bbox.max_y);
    }
  }
  return Status::Ok();
}

[[nodiscard]] Status CombineStExtent(const StExtentState& src,
                                     StExtentState* dst) {
  if (Status srid_st = geometry_ops::CheckCompatibleSrid(dst->srid, src.srid);
      !srid_st.ok()) {
    return srid_st;
  }
  if (dst->srid == 0 && src.srid != 0) {
    dst->srid = src.srid;
  }

  if (src.has_bbox) {
    if (!dst->has_bbox) {
      dst->bbox = src.bbox;
      dst->has_bbox = true;
    } else {
      dst->bbox.min_x = std::min(dst->bbox.min_x, src.bbox.min_x);
      dst->bbox.min_y = std::min(dst->bbox.min_y, src.bbox.min_y);
      dst->bbox.max_x = std::max(dst->bbox.max_x, src.bbox.max_x);
      dst->bbox.max_y = std::max(dst->bbox.max_y, src.bbox.max_y);
    }
  }
  return Status::Ok();
}

void InitStExtentState(const AggregateExecSpec& /*spec*/, uint8_t* state) {
  ::new (static_cast<void*>(state)) StExtentState{};
}

Status UpdateStExtentState(const AggregateExecSpec& /*spec*/,
                           const std::vector<const Vector*>& arg_vecs,
                           size_t row_idx, uint8_t* state) {
  if (arg_vecs.empty() || arg_vecs[0] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ST_EXTENT aggregate missing argument vector");
  }
  if (arg_vecs[0]->IsNull(row_idx)) {
    return Status::Ok();
  }
  auto* st = reinterpret_cast<StExtentState*>(state);
  return AccumulateStExtent(st, arg_vecs[0]->GetGeometryBytes(row_idx));
}

Status CombineStExtentState(const AggregateExecSpec& /*spec*/,
                            const uint8_t* src_state, uint8_t* dst_state) {
  const auto* src = reinterpret_cast<const StExtentState*>(src_state);
  auto* dst = reinterpret_cast<StExtentState*>(dst_state);
  return CombineStExtent(*src, dst);
}

Result<Value> FinalizeStExtentState(const AggregateExecSpec& spec,
                                    const uint8_t* state) {
  const auto* st = reinterpret_cast<const StExtentState*>(state);
  const LogicalType ret_t = (spec.return_type.id == TypeId::GEOMETRY)
                                ? spec.return_type
                                : LogicalType::Geometry();
  if (!st->has_bbox) {
    return Value::Null(ret_t);
  }

  auto env_res = geometry_codec::EncodeEnvelope(
      st->bbox.min_x, st->bbox.min_y, st->bbox.max_x, st->bbox.max_y, st->srid);
  if (!env_res.ok()) {
    return env_res.status();
  }
  return Value::MakeGeometry(std::move(env_res).value());
}

Status SerializeStExtentState(const AggregateExecSpec& /*spec*/,
                              const uint8_t* state, std::string* out) {
  const auto* st = reinterpret_cast<const StExtentState*>(state);
  out->push_back(static_cast<char>(st->has_bbox ? 1u : 0u));
  binary_codec::AppendU32Le(out, static_cast<uint32_t>(st->srid));
  binary_codec::AppendU64Le(out, std::bit_cast<uint64_t>(st->bbox.min_x));
  binary_codec::AppendU64Le(out, std::bit_cast<uint64_t>(st->bbox.min_y));
  binary_codec::AppendU64Le(out, std::bit_cast<uint64_t>(st->bbox.max_x));
  binary_codec::AppendU64Le(out, std::bit_cast<uint64_t>(st->bbox.max_y));
  return Status::Ok();
}

Status DeserializeStExtentState(const AggregateExecSpec& /*spec*/,
                                std::string_view data, uint8_t* state) {
  if (data.size() != kSerializedStExtentBytes) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeserializeStExtentState: invalid payload size");
  }

  size_t pos = 0;
  const uint8_t raw_has_bbox = static_cast<uint8_t>(data[pos++]);
  if (raw_has_bbox > 1u) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeserializeStExtentState: invalid has_bbox flag");
  }

  uint32_t raw_srid = 0;
  uint64_t raw_min_x = 0;
  uint64_t raw_min_y = 0;
  uint64_t raw_max_x = 0;
  uint64_t raw_max_y = 0;
  if (!binary_codec::ReadU32Le(data, &pos, &raw_srid) ||
      !binary_codec::ReadU64Le(data, &pos, &raw_min_x) ||
      !binary_codec::ReadU64Le(data, &pos, &raw_min_y) ||
      !binary_codec::ReadU64Le(data, &pos, &raw_max_x) ||
      !binary_codec::ReadU64Le(data, &pos, &raw_max_y)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeserializeStExtentState: truncated payload");
  }

  const int32_t srid = static_cast<int32_t>(raw_srid);
  if (!IsValidGeometrySrid(srid)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeserializeStExtentState: invalid SRID");
  }

  const BBox2D bbox{
      std::bit_cast<double>(raw_min_x),
      std::bit_cast<double>(raw_min_y),
      std::bit_cast<double>(raw_max_x),
      std::bit_cast<double>(raw_max_y),
  };
  if (raw_has_bbox != 0u) {
    if (!std::isfinite(bbox.min_x) || !std::isfinite(bbox.min_y) ||
        !std::isfinite(bbox.max_x) || !std::isfinite(bbox.max_y) ||
        bbox.min_x > bbox.max_x || bbox.min_y > bbox.max_y) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "DeserializeStExtentState: invalid bounding box");
    }
  }

  auto* st = reinterpret_cast<StExtentState*>(state);
  st->has_bbox = (raw_has_bbox != 0u);
  st->srid = srid;
  st->bbox = bbox;
  return Status::Ok();
}

Status UpdateStExtentBatch(const AggregateExecSpec& /*spec*/,
                           const std::vector<const Vector*>& arg_vecs,
                           size_t input_row_count, const uint32_t* row_indices,
                           size_t count, uint8_t* const* group_states,
                           uint8_t* single_state, size_t state_offset,
                           int64_t* out_dynamic_bytes_delta) {
  (void)out_dynamic_bytes_delta;
  if (count == 0u) {
    return Status::Ok();
  }
  if (arg_vecs.empty() || arg_vecs[0] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ST_EXTENT aggregate missing argument vector");
  }

  const Vector& vec = *arg_vecs[0];
  if (IsAllNullArgVector(vec)) {
    return Status::Ok();
  }

  UnifiedVectorFormat fmt;
  vec.ToUnifiedFormat(input_row_count, &fmt);
  const auto* data = fmt.GetData<std::string_view>();
  const uint32_t* sel = fmt.sel;
  const bool all_valid = fmt.all_valid;

  for (size_t i = 0; i < count; ++i) {
    const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
    const uint32_t phys = sel[r];
    if (!all_valid && !fmt.IsValid(phys)) {
      continue;
    }
    uint8_t* base = (group_states != nullptr) ? group_states[i] : single_state;
    auto* st = reinterpret_cast<StExtentState*>(base + state_offset);
    if (Status err = AccumulateStExtent(st, data[phys]); !err.ok()) {
      return err;
    }
  }
  return Status::Ok();
}

Status CombineStExtentBatch(const AggregateExecSpec& /*spec*/,
                            const uint8_t* const* src_group_states,
                            uint8_t* const* dst_group_states, size_t count,
                            size_t state_offset,
                            int64_t* out_dynamic_bytes_delta) {
  (void)out_dynamic_bytes_delta;
  for (size_t i = 0; i < count; ++i) {
    const auto* src = reinterpret_cast<const StExtentState*>(
        src_group_states[i] + state_offset);
    auto* dst =
        reinterpret_cast<StExtentState*>(dst_group_states[i] + state_offset);
    if (Status err = CombineStExtent(*src, dst); !err.ok()) {
      return err;
    }
  }
  return Status::Ok();
}

}  // namespace

void RegisterAggGeometryBuiltins(FunctionRegistry& registry) {
  registry.RegisterAggregate(AggregateFunction{
      .name = "st_extent",
      .explain_name = "ST_EXTENT",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .allow_star = false,
      .state_size = sizeof(StExtentState),
      .state_align = alignof(StExtentState),
      .arg_hint = &HintStExtentArg,
      .resolve = &ResolveStExtentAgg,
      .init = &InitStExtentState,
      .update = &UpdateStExtentState,
      .combine = &CombineStExtentState,
      .finalize = &FinalizeStExtentState,
      .destroy = nullptr,
      .serialize = &SerializeStExtentState,
      .deserialize = &DeserializeStExtentState,
      .dynamic_bytes = nullptr,
      .dynamic_growth = AggDynamicGrowthKind::NONE,
      .update_batch = &UpdateStExtentBatch,
      .combine_batch = &CombineStExtentBatch,
  });
}

}  // namespace rocksql::function_detail
