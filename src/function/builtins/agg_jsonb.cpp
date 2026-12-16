// =============================================================================
// function/builtins/agg_jsonb.cpp — Spillable JSONB Aggregates
// =============================================================================
//
// Self-contained metadata, type resolution, zero-DOM binary-slice accumulator
// states, dynamic heap accounting (`AggDynamicGrowthKind::UNBOUNDED_PER_ROW`),
// and spill serialization for PostgreSQL JSONB aggregates:
//   - `jsonb_agg(anyelement) -> JSONB`
//       Includes SQL NULL rows as JSON `null`; empty group returns SQL NULL.
//   - `jsonb_object_agg(key, val) -> JSONB`
//       Converts keys to UTF-8 text (rejects NULL keys with `22004`, NUL bytes
//       with `22P05`); preserves last-wins duplicate key semantics across
//       `Update`, `Combine`, and spill `Serialize`/`Deserialize`; empty group
//       returns SQL NULL.
// =============================================================================

#include "function/builtins/builtin_registration.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "common/base/binary_codec.hpp"
#include "common/base/status.hpp"
#include "common/types/jsonb_utils.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/vector.hpp"
#include "function/aggregate_function.hpp"
#include "function/builtins/agg_internal.hpp"
#include "function/function_bind.hpp"
#include "function/function_registry.hpp"

namespace rocksql::function_detail {
namespace {

constexpr char kJsonbNullByte = static_cast<char>(jsonb::BinaryTag::kNull);

// -----------------------------------------------------------------------------
// 1. JSONB_AGG(anyelement) -> JSONB
// -----------------------------------------------------------------------------

Result<FunctionBindResult> ResolveJsonbAgg(const AggregateFunction& /*self*/,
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

  const LogicalType& arg_t = input.args[0].type;
  if (arg_t.id == TypeId::INVALID) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function jsonb_agg({}) does not exist",
                          arg_t.Name());
  }

  BoundArgAction act = BoundArgAction::Keep();
  if (arg_t.id == TypeId::SQL_NULL && !input.args[0].has_unresolved_param) {
    act = BoundArgAction::Cast(LogicalType{TypeId::TEXT});
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::JSONB},
      .arg_actions = {std::move(act)},
  };
}

// Flat binary-slice accumulator for `jsonb_agg`: stores element payloads
// contiguously with relative cumulative end offsets so `Finalize` writes the
// final `kArray` binary buffer in one contiguous allocation with zero DOM.
struct JsonbAggState {
  bool has_rows = false;
  std::vector<uint32_t> end_offsets;
  std::string payload;
};

void InitJsonbAggState(const AggregateExecSpec& /*spec*/, uint8_t* state) {
  ::new (static_cast<void*>(state)) JsonbAggState{};
}

void DestroyJsonbAggState(const AggregateExecSpec& /*spec*/,
                          uint8_t* state) noexcept {
  reinterpret_cast<JsonbAggState*>(state)->~JsonbAggState();
}

Status UpdateJsonbAggState(const AggregateExecSpec& /*spec*/,
                           const std::vector<const Vector*>& arg_vecs,
                           size_t row_idx, uint8_t* state) {
  if (arg_vecs.empty() || arg_vecs[0] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "JSONB_AGG aggregate missing argument vector");
  }

  auto* st = reinterpret_cast<JsonbAggState*>(state);
  st->has_rows = true;

  if (arg_vecs[0]->IsNull(row_idx)) {
    st->payload.push_back(kJsonbNullByte);
    st->end_offsets.push_back(static_cast<uint32_t>(st->payload.size()));
    return Status::Ok();
  }

  if (arg_vecs[0]->type().id == TypeId::JSONB) {
    const std::string_view bin = arg_vecs[0]->GetJsonb(row_idx);
    if (Status st_depth =
            jsonb::CheckBinaryJsonbMaxDepth(bin, jsonb::kMaxNestingDepth - 1u);
        !st_depth.ok()) {
      return st_depth;
    }
    st->payload.append(bin);
    st->end_offsets.push_back(static_cast<uint32_t>(st->payload.size()));
    return Status::Ok();
  }

  auto bin_res = jsonb::ValueToJsonbBinary(arg_vecs[0]->GetValue(row_idx),
                                           /*tz=*/nullptr);
  if (!bin_res.ok()) {
    return bin_res.status();
  }
  if (Status st_depth = jsonb::CheckBinaryJsonbMaxDepth(
          bin_res.value(), jsonb::kMaxNestingDepth - 1u);
      !st_depth.ok()) {
    return st_depth;
  }

  st->payload.append(bin_res.value());
  st->end_offsets.push_back(static_cast<uint32_t>(st->payload.size()));
  return Status::Ok();
}

Status CombineJsonbAggState(const AggregateExecSpec& /*spec*/,
                            const uint8_t* src_state, uint8_t* dst_state) {
  const auto* src = reinterpret_cast<const JsonbAggState*>(src_state);
  if (!src->has_rows) {
    return Status::Ok();
  }

  auto* dst = reinterpret_cast<JsonbAggState*>(dst_state);
  dst->has_rows = true;

  const auto base_off = static_cast<uint32_t>(dst->payload.size());
  dst->end_offsets.reserve(dst->end_offsets.size() + src->end_offsets.size());
  for (uint32_t off : src->end_offsets) {
    dst->end_offsets.push_back(base_off + off);
  }
  dst->payload.append(src->payload);
  return Status::Ok();
}

Result<Value> FinalizeJsonbAggState(const AggregateExecSpec& /*spec*/,
                                    const uint8_t* state) {
  const auto* st = reinterpret_cast<const JsonbAggState*>(state);
  if (!st->has_rows) {
    return Value::Null(LogicalType{TypeId::JSONB});
  }

  const auto count = static_cast<uint32_t>(st->end_offsets.size());
  std::string out;
  out.reserve(5u + static_cast<size_t>(count) * 4u + st->payload.size());
  out.push_back(static_cast<char>(jsonb::BinaryTag::kArray));
  binary_codec::AppendU32Le(&out, count);
  for (uint32_t off : st->end_offsets) {
    binary_codec::AppendU32Le(&out, off);
  }
  out.append(st->payload);
  return Value::MakeJsonb(std::move(out));
}

Status SerializeJsonbAggState(const AggregateExecSpec& /*spec*/,
                              const uint8_t* state, std::string* out) {
  const auto* st = reinterpret_cast<const JsonbAggState*>(state);
  AppendPod(out, static_cast<uint8_t>(st->has_rows ? 1 : 0));
  AppendPod(out, static_cast<uint32_t>(st->end_offsets.size()));
  for (uint32_t off : st->end_offsets) {
    AppendPod(out, off);
  }
  AppendBytes(out, st->payload);
  return Status::Ok();
}

Status DeserializeJsonbAggState(const AggregateExecSpec& /*spec*/,
                                std::string_view data, uint8_t* state) {
  auto* st = reinterpret_cast<JsonbAggState*>(state);
  uint8_t has_rows_byte = 0;
  uint32_t count = 0;
  if (!ReadPod(&data, &has_rows_byte) || !ReadPod(&data, &count)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeserializeJsonbAggState: truncated header");
  }

  st->has_rows = (has_rows_byte != 0);
  st->end_offsets.clear();
  st->end_offsets.reserve(count);
  for (uint32_t i = 0; i < count; ++i) {
    uint32_t off = 0;
    if (!ReadPod(&data, &off)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "DeserializeJsonbAggState: truncated offset");
    }
    st->end_offsets.push_back(off);
  }

  if (!ReadBytes(&data, &st->payload)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeserializeJsonbAggState: truncated payload");
  }
  return Status::Ok();
}

uint64_t DynamicBytesJsonbAggState(const AggregateExecSpec& /*spec*/,
                                   const uint8_t* state) noexcept {
  const auto* st = reinterpret_cast<const JsonbAggState*>(state);
  return static_cast<uint64_t>(st->end_offsets.capacity()) * sizeof(uint32_t) +
         static_cast<uint64_t>(st->payload.capacity());
}

// -----------------------------------------------------------------------------
// 2. JSONB_OBJECT_AGG(key, val) -> JSONB
// -----------------------------------------------------------------------------

Result<FunctionBindResult> ResolveJsonbObjectAgg(
    const AggregateFunction& /*self*/, const FunctionBindInput& input) {
  if (input.is_star) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {}(*) does not exist", input.func_name);
  }
  if (input.args.size() != 2u) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 2 arguments, got {}",
                          input.func_name, input.args.size());
  }

  std::vector<BoundArgAction> actions;
  actions.reserve(2);
  for (size_t i = 0; i < 2u; ++i) {
    const LogicalType& t = input.args[i].type;
    if (t.id == TypeId::INVALID) {
      return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                            "function jsonb_object_agg does not accept {}",
                            t.Name());
    }
    if (t.id == TypeId::SQL_NULL && !input.args[i].has_unresolved_param) {
      actions.push_back(BoundArgAction::Cast(LogicalType{TypeId::TEXT}));
    } else {
      actions.push_back(BoundArgAction::Keep());
    }
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::JSONB},
      .arg_actions = std::move(actions),
  };
}

// Compact insertion-ordered flat accumulator preserving exact last-wins
// semantics across `Update`, `Combine`, and spill `Serialize`/`Deserialize`.
struct JsonbObjectAggState {
  bool has_rows = false;
  std::vector<uint32_t> key_ends;
  std::vector<uint32_t> val_ends;
  std::string keys_buf;
  std::string vals_buf;
};

void InitJsonbObjectAggState(const AggregateExecSpec& /*spec*/,
                             uint8_t* state) {
  ::new (static_cast<void*>(state)) JsonbObjectAggState{};
}

void DestroyJsonbObjectAggState(const AggregateExecSpec& /*spec*/,
                                uint8_t* state) noexcept {
  reinterpret_cast<JsonbObjectAggState*>(state)->~JsonbObjectAggState();
}

Status UpdateJsonbObjectAggState(const AggregateExecSpec& /*spec*/,
                                 const std::vector<const Vector*>& arg_vecs,
                                 size_t row_idx, uint8_t* state) {
  if (arg_vecs.size() != 2u || arg_vecs[0] == nullptr ||
      arg_vecs[1] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "JSONB_OBJECT_AGG aggregate missing argument vectors");
  }

  // PostgreSQL `jsonb_object_agg` rejects SQL NULL keys with `22004`.
  if (arg_vecs[0]->IsNull(row_idx)) {
    return Status::Error(SqlState::NULL_VALUE_NOT_ALLOWED,
                         "field name must not be null");
  }

  std::string key_owned;
  std::string_view key_sv;
  if (arg_vecs[0]->type().id == TypeId::TEXT) {
    key_sv = arg_vecs[0]->GetText(row_idx);
  } else {
    key_owned = arg_vecs[0]->GetValue(row_idx).ToPgText(/*tz=*/nullptr);
    key_sv = key_owned;
  }

  if (key_sv.find('\0') != std::string_view::npos) {
    return Status::Error(SqlState::UNTRANSLATABLE_CHARACTER,
                         "unsupported Unicode escape sequence: \\u0000 cannot "
                         "be converted to jsonb");
  }

  auto* st = reinterpret_cast<JsonbObjectAggState*>(state);

  // Convert value before mutating state so any value error leaves state clean.
  std::string val_owned;
  std::string_view val_sv;
  if (arg_vecs[1]->IsNull(row_idx)) {
    val_sv = std::string_view(&kJsonbNullByte, 1);
  } else if (arg_vecs[1]->type().id == TypeId::JSONB) {
    val_sv = arg_vecs[1]->GetJsonb(row_idx);
    if (Status st_depth = jsonb::CheckBinaryJsonbMaxDepth(
            val_sv, jsonb::kMaxNestingDepth - 1u);
        !st_depth.ok()) {
      return st_depth;
    }
  } else {
    auto bin_res = jsonb::ValueToJsonbBinary(arg_vecs[1]->GetValue(row_idx),
                                             /*tz=*/nullptr);
    if (!bin_res.ok()) {
      return bin_res.status();
    }
    if (Status st_depth = jsonb::CheckBinaryJsonbMaxDepth(
            bin_res.value(), jsonb::kMaxNestingDepth - 1u);
        !st_depth.ok()) {
      return st_depth;
    }
    val_owned = std::move(bin_res.value());
    val_sv = val_owned;
  }

  st->has_rows = true;
  st->keys_buf.append(key_sv);
  st->key_ends.push_back(static_cast<uint32_t>(st->keys_buf.size()));
  st->vals_buf.append(val_sv);
  st->val_ends.push_back(static_cast<uint32_t>(st->vals_buf.size()));
  return Status::Ok();
}

Status CombineJsonbObjectAggState(const AggregateExecSpec& /*spec*/,
                                  const uint8_t* src_state,
                                  uint8_t* dst_state) {
  const auto* src = reinterpret_cast<const JsonbObjectAggState*>(src_state);
  if (!src->has_rows) {
    return Status::Ok();
  }

  auto* dst = reinterpret_cast<JsonbObjectAggState*>(dst_state);
  dst->has_rows = true;

  const auto key_base = static_cast<uint32_t>(dst->keys_buf.size());
  const auto val_base = static_cast<uint32_t>(dst->vals_buf.size());

  dst->key_ends.reserve(dst->key_ends.size() + src->key_ends.size());
  for (uint32_t off : src->key_ends) {
    dst->key_ends.push_back(key_base + off);
  }

  dst->val_ends.reserve(dst->val_ends.size() + src->val_ends.size());
  for (uint32_t off : src->val_ends) {
    dst->val_ends.push_back(val_base + off);
  }

  dst->keys_buf.append(src->keys_buf);
  dst->vals_buf.append(src->vals_buf);
  return Status::Ok();
}

Result<Value> FinalizeJsonbObjectAggState(const AggregateExecSpec& /*spec*/,
                                          const uint8_t* state) {
  const auto* st = reinterpret_cast<const JsonbObjectAggState*>(state);
  if (!st->has_rows) {
    return Value::Null(LogicalType{TypeId::JSONB});
  }

  const size_t n = st->key_ends.size();

  // Deduplicate keys with last-wins semantics in O(N), keeping only raw
  // `std::string_view` slices pointing into `st->keys_buf` / `st->vals_buf`.
  ankerl::unordered_dense::map<std::string_view, std::string_view> dedup;
  dedup.reserve(n);

  for (size_t i = 0; i < n; ++i) {
    const size_t k_start = (i == 0) ? 0u : st->key_ends[i - 1u];
    const size_t k_end = st->key_ends[i];
    const size_t v_start = (i == 0) ? 0u : st->val_ends[i - 1u];
    const size_t v_end = st->val_ends[i];

    const std::string_view k_sv(st->keys_buf.data() + k_start, k_end - k_start);
    const std::string_view v_sv(st->vals_buf.data() + v_start, v_end - v_start);
    dedup.insert_or_assign(k_sv, v_sv);
  }

  std::vector<std::pair<std::string_view, std::string_view>> sorted;
  sorted.reserve(dedup.size());
  size_t total_k = 0;
  size_t total_v = 0;
  for (const auto& [k, v] : dedup) {
    sorted.emplace_back(k, v);
    total_k += k.size();
    total_v += v.size();
  }

  std::sort(sorted.begin(), sorted.end(),
            [](const auto& a, const auto& b) noexcept {
              return jsonb::PgJsonbKeyLess(a.first, b.first);
            });

  std::string out;
  out.reserve(5u + sorted.size() * 8u + total_k + total_v);
  out.push_back(static_cast<char>(jsonb::BinaryTag::kObject));
  binary_codec::AppendU32Le(&out, static_cast<uint32_t>(sorted.size()));

  uint32_t k_acc = 0;
  for (const auto& [k, v] : sorted) {
    k_acc += static_cast<uint32_t>(k.size());
    binary_codec::AppendU32Le(&out, k_acc);
  }

  uint32_t v_acc = 0;
  for (const auto& [k, v] : sorted) {
    v_acc += static_cast<uint32_t>(v.size());
    binary_codec::AppendU32Le(&out, v_acc);
  }

  for (const auto& [k, v] : sorted) {
    out.append(k);
  }
  for (const auto& [k, v] : sorted) {
    out.append(v);
  }

  return Value::MakeJsonb(std::move(out));
}

Status SerializeJsonbObjectAggState(const AggregateExecSpec& /*spec*/,
                                    const uint8_t* state, std::string* out) {
  const auto* st = reinterpret_cast<const JsonbObjectAggState*>(state);
  AppendPod(out, static_cast<uint8_t>(st->has_rows ? 1 : 0));
  AppendPod(out, static_cast<uint32_t>(st->key_ends.size()));
  for (uint32_t off : st->key_ends) {
    AppendPod(out, off);
  }
  for (uint32_t off : st->val_ends) {
    AppendPod(out, off);
  }
  AppendBytes(out, st->keys_buf);
  AppendBytes(out, st->vals_buf);
  return Status::Ok();
}

Status DeserializeJsonbObjectAggState(const AggregateExecSpec& /*spec*/,
                                      std::string_view data, uint8_t* state) {
  auto* st = reinterpret_cast<JsonbObjectAggState*>(state);
  uint8_t has_rows_byte = 0;
  uint32_t count = 0;
  if (!ReadPod(&data, &has_rows_byte) || !ReadPod(&data, &count)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeserializeJsonbObjectAggState: truncated header");
  }

  st->has_rows = (has_rows_byte != 0);
  st->key_ends.clear();
  st->val_ends.clear();
  st->key_ends.reserve(count);
  st->val_ends.reserve(count);

  for (uint32_t i = 0; i < count; ++i) {
    uint32_t off = 0;
    if (!ReadPod(&data, &off)) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "DeserializeJsonbObjectAggState: truncated key offset");
    }
    st->key_ends.push_back(off);
  }
  for (uint32_t i = 0; i < count; ++i) {
    uint32_t off = 0;
    if (!ReadPod(&data, &off)) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "DeserializeJsonbObjectAggState: truncated val offset");
    }
    st->val_ends.push_back(off);
  }

  if (!ReadBytes(&data, &st->keys_buf) || !ReadBytes(&data, &st->vals_buf)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeserializeJsonbObjectAggState: truncated buffers");
  }
  return Status::Ok();
}

uint64_t DynamicBytesJsonbObjectAggState(const AggregateExecSpec& /*spec*/,
                                         const uint8_t* state) noexcept {
  const auto* st = reinterpret_cast<const JsonbObjectAggState*>(state);
  return static_cast<uint64_t>(st->key_ends.capacity() +
                               st->val_ends.capacity()) *
             sizeof(uint32_t) +
         static_cast<uint64_t>(st->keys_buf.capacity() +
                               st->vals_buf.capacity());
}

}  // namespace

void RegisterAggJsonbBuiltins(FunctionRegistry& registry) {
  registry.RegisterAggregate(AggregateFunction{
      .name = "jsonb_agg",
      .explain_name = "JSONB_AGG",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .allow_star = false,
      .state_size = sizeof(JsonbAggState),
      .state_align = alignof(JsonbAggState),
      .arg_hint = nullptr,
      .resolve = &ResolveJsonbAgg,
      .init = &InitJsonbAggState,
      .update = &UpdateJsonbAggState,
      .combine = &CombineJsonbAggState,
      .finalize = &FinalizeJsonbAggState,
      .destroy = &DestroyJsonbAggState,
      .serialize = &SerializeJsonbAggState,
      .deserialize = &DeserializeJsonbAggState,
      .dynamic_bytes = &DynamicBytesJsonbAggState,
      .dynamic_growth = AggDynamicGrowthKind::UNBOUNDED_PER_ROW,
  });

  registry.RegisterAggregate(AggregateFunction{
      .name = "jsonb_object_agg",
      .explain_name = "JSONB_OBJECT_AGG",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .allow_star = false,
      .state_size = sizeof(JsonbObjectAggState),
      .state_align = alignof(JsonbObjectAggState),
      .arg_hint = nullptr,
      .resolve = &ResolveJsonbObjectAgg,
      .init = &InitJsonbObjectAggState,
      .update = &UpdateJsonbObjectAggState,
      .combine = &CombineJsonbObjectAggState,
      .finalize = &FinalizeJsonbObjectAggState,
      .destroy = &DestroyJsonbObjectAggState,
      .serialize = &SerializeJsonbObjectAggState,
      .deserialize = &DeserializeJsonbObjectAggState,
      .dynamic_bytes = &DynamicBytesJsonbObjectAggState,
      .dynamic_growth = AggDynamicGrowthKind::UNBOUNDED_PER_ROW,
  });
}

}  // namespace rocksql::function_detail
