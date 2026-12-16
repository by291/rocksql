// =============================================================================
// function/builtins/agg_sql_json.cpp — Standard SQL/JSON Aggregates
// =============================================================================
//
// Self-contained internal aggregate builtins backing PostgreSQL 17/18 SQL/JSON
// aggregate expressions lowered by `src/binder/bind_json.cpp`:
//   - `__sql_json_arrayagg`  (`JSON_ARRAYAGG(...)`)
//       Supports `ABSENT ON NULL` (default) / `NULL ON NULL`, `FORMAT JSON`,
//       `RETURNING jsonb|text|bytea`, `ORDER BY` (via `OrderedAggTracker`),
//       `FILTER (WHERE ...)`, and session `TimeZone`. Empty or all-skipped
//       groups return SQL `NULL` of the resolved `RETURNING` type.
//   - `__sql_json_objectagg` (`JSON_OBJECTAGG(...)`)
//       Supports `NULL ON NULL` (default) / `ABSENT ON NULL`, `WITHOUT|WITH
//       UNIQUE KEYS` (`22030`), `FORMAT JSON`, `RETURNING jsonb|text|bytea`,
//       `FILTER (WHERE ...)`, and session `TimeZone`. SQL `NULL` keys raise
//       `22004` strictly BEFORE `ABSENT ON NULL` checks; NUL bytes in keys
//       raise `22P05`; empty or all-skipped groups return SQL `NULL`.
// =============================================================================

#include "function/builtins/builtin_registration.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <new>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "common/base/binary_codec.hpp"
#include "common/base/expr_enums.hpp"
#include "common/base/status.hpp"
#include "common/types/jsonb_utils.hpp"
#include "common/types/sql_json_convert.hpp"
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
// 1. `__sql_json_arrayagg(val)` -> JSONB / TEXT / BYTEA
// -----------------------------------------------------------------------------

Result<FunctionBindResult> ResolveSqlJsonArrayAgg(
    const AggregateFunction& /*self*/, const FunctionBindInput& input) {
  if (input.is_star || input.args.size() != 1u) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__sql_json_arrayagg expects exactly 1 argument");
  }
  const LogicalType& arg_t = input.args[0].type;
  if (arg_t.id == TypeId::INVALID) {
    return Status::Errorf(SqlState::DATATYPE_MISMATCH,
                          "cannot use type {} in JSON_ARRAYAGG", arg_t.Name());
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

// Compact flat binary-slice accumulator identical in layout to `JsonbAggState`
// so `Finalize` emits the Binary JSONB `kArray` in one allocation with zero DOM.
struct SqlJsonArrayAggState {
  bool has_rows = false;
  std::vector<uint32_t> end_offsets;
  std::string payload;
};

void InitSqlJsonArrayAggState(const AggregateExecSpec& /*spec*/,
                              uint8_t* state) {
  ::new (static_cast<void*>(state)) SqlJsonArrayAggState{};
}

void DestroySqlJsonArrayAggState(const AggregateExecSpec& /*spec*/,
                                 uint8_t* state) noexcept {
  reinterpret_cast<SqlJsonArrayAggState*>(state)->~SqlJsonArrayAggState();
}

Status UpdateSqlJsonArrayAggState(const AggregateExecSpec& spec,
                                  const std::vector<const Vector*>& arg_vecs,
                                  size_t row_idx, uint8_t* state) {
  if (arg_vecs.empty() || arg_vecs[0] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "JSON_ARRAYAGG aggregate missing argument vector");
  }

  const bool absent_on_null = (spec.agg_flags & kAggFlagJsonAbsentOnNull) != 0u;
  const bool val_format_json =
      (spec.agg_flags & kAggFlagJsonValFormatJson) != 0u;

  auto* st = reinterpret_cast<SqlJsonArrayAggState*>(state);

  if (arg_vecs[0]->IsNull(row_idx)) {
    if (absent_on_null) {
      return Status::Ok();
    }
    st->has_rows = true;
    st->payload.push_back(kJsonbNullByte);
    st->end_offsets.push_back(static_cast<uint32_t>(st->payload.size()));
    return Status::Ok();
  }

  // Fast path: raw `JSONB` input passes through directly (both `FORMAT DEFAULT`
  // and `FORMAT JSON` pass `JSONB` unchanged after depth verification).
  if (arg_vecs[0]->type().id == TypeId::JSONB) {
    const std::string_view bin = arg_vecs[0]->GetJsonb(row_idx);
    if (Status st_depth =
            jsonb::CheckBinaryJsonbMaxDepth(bin, jsonb::kMaxNestingDepth - 1u);
        !st_depth.ok()) {
      return st_depth;
    }
    st->has_rows = true;
    st->payload.append(bin);
    st->end_offsets.push_back(static_cast<uint32_t>(st->payload.size()));
    return Status::Ok();
  }

  const JsonFormatKind fmt =
      val_format_json ? JsonFormatKind::JSON : JsonFormatKind::DEFAULT;
  auto bin_res = sql_json::CoerceJsonInputToBinary(
      arg_vecs[0]->GetValue(row_idx), fmt, /*check_unique_keys=*/false,
      /*is_context_item=*/false, spec.timezone);
  if (!bin_res.ok()) {
    return bin_res.status();
  }
  if (Status st_depth = jsonb::CheckBinaryJsonbMaxDepth(
          bin_res.value(), jsonb::kMaxNestingDepth - 1u);
      !st_depth.ok()) {
    return st_depth;
  }

  st->has_rows = true;
  st->payload.append(bin_res.value());
  st->end_offsets.push_back(static_cast<uint32_t>(st->payload.size()));
  return Status::Ok();
}

Status CombineSqlJsonArrayAggState(const AggregateExecSpec& /*spec*/,
                                   const uint8_t* src_state,
                                   uint8_t* dst_state) {
  const auto* src = reinterpret_cast<const SqlJsonArrayAggState*>(src_state);
  if (!src->has_rows) {
    return Status::Ok();
  }

  auto* dst = reinterpret_cast<SqlJsonArrayAggState*>(dst_state);
  dst->has_rows = true;

  const auto base_off = static_cast<uint32_t>(dst->payload.size());
  dst->end_offsets.reserve(dst->end_offsets.size() + src->end_offsets.size());
  for (uint32_t off : src->end_offsets) {
    dst->end_offsets.push_back(base_off + off);
  }
  dst->payload.append(src->payload);
  return Status::Ok();
}

Result<Value> FinalizeSqlJsonArrayAggState(const AggregateExecSpec& spec,
                                           const uint8_t* state) {
  const auto* st = reinterpret_cast<const SqlJsonArrayAggState*>(state);
  if (!st->has_rows) {
    return Value::Null(spec.return_type);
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

  return sql_json::ConvertBinaryJsonbToReturning(out, spec.return_type);
}

Status SerializeSqlJsonArrayAggState(const AggregateExecSpec& /*spec*/,
                                     const uint8_t* state, std::string* out) {
  const auto* st = reinterpret_cast<const SqlJsonArrayAggState*>(state);
  AppendPod(out, static_cast<uint8_t>(st->has_rows ? 1 : 0));
  AppendPod(out, static_cast<uint32_t>(st->end_offsets.size()));
  for (uint32_t off : st->end_offsets) {
    AppendPod(out, off);
  }
  AppendBytes(out, st->payload);
  return Status::Ok();
}

Status DeserializeSqlJsonArrayAggState(const AggregateExecSpec& /*spec*/,
                                       std::string_view data, uint8_t* state) {
  auto* st = reinterpret_cast<SqlJsonArrayAggState*>(state);
  uint8_t has_rows_byte = 0;
  uint32_t count = 0;
  if (!ReadPod(&data, &has_rows_byte) || !ReadPod(&data, &count)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeserializeSqlJsonArrayAggState: truncated header");
  }

  st->has_rows = (has_rows_byte != 0);
  st->end_offsets.clear();
  st->end_offsets.reserve(count);
  for (uint32_t i = 0; i < count; ++i) {
    uint32_t off = 0;
    if (!ReadPod(&data, &off)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "DeserializeSqlJsonArrayAggState: truncated offset");
    }
    st->end_offsets.push_back(off);
  }
  if (!ReadBytes(&data, &st->payload)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeserializeSqlJsonArrayAggState: truncated payload");
  }
  return Status::Ok();
}

uint64_t DynamicBytesSqlJsonArrayAggState(const AggregateExecSpec& /*spec*/,
                                          const uint8_t* state) noexcept {
  const auto* st = reinterpret_cast<const SqlJsonArrayAggState*>(state);
  return static_cast<uint64_t>(st->end_offsets.capacity()) * sizeof(uint32_t) +
         static_cast<uint64_t>(st->payload.capacity());
}

// -----------------------------------------------------------------------------
// 2. `__sql_json_objectagg(key, val)` -> JSONB / TEXT / BYTEA
// -----------------------------------------------------------------------------

Result<FunctionBindResult> ResolveSqlJsonObjectAgg(
    const AggregateFunction& /*self*/, const FunctionBindInput& input) {
  if (input.is_star || input.args.size() != 2u) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__sql_json_objectagg expects exactly 2 arguments");
  }
  std::vector<BoundArgAction> actions;
  actions.reserve(2u);
  for (size_t i = 0; i < 2u; ++i) {
    const LogicalType& t = input.args[i].type;
    if (t.id == TypeId::INVALID) {
      return Status::Errorf(SqlState::DATATYPE_MISMATCH,
                            "cannot use type {} in JSON_OBJECTAGG", t.Name());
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

// Insertion-ordered flat key/value slice accumulator. Retains all non-skipped
// `(key, val)` entries until `Finalize` so `WITH UNIQUE KEYS` (`22030`) and
// last-wins (`WITHOUT UNIQUE KEYS`) behave identically across serial `Update`,
// parallel `Combine`, `OrderedAggTracker`, and spill `Serialize`/`Deserialize`.
struct SqlJsonObjectAggState {
  bool has_rows = false;
  std::vector<uint32_t> key_ends;
  std::vector<uint32_t> val_ends;
  std::string keys_buf;
  std::string vals_buf;
};

void InitSqlJsonObjectAggState(const AggregateExecSpec& /*spec*/,
                               uint8_t* state) {
  ::new (static_cast<void*>(state)) SqlJsonObjectAggState{};
}

void DestroySqlJsonObjectAggState(const AggregateExecSpec& /*spec*/,
                                  uint8_t* state) noexcept {
  reinterpret_cast<SqlJsonObjectAggState*>(state)->~SqlJsonObjectAggState();
}

Status UpdateSqlJsonObjectAggState(const AggregateExecSpec& spec,
                                   const std::vector<const Vector*>& arg_vecs,
                                   size_t row_idx, uint8_t* state) {
  if (arg_vecs.size() != 2u || arg_vecs[0] == nullptr ||
      arg_vecs[1] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "JSON_OBJECTAGG aggregate missing argument vectors");
  }

  // PostgreSQL 17/18: SQL NULL key ALWAYS raises `22004`, strictly BEFORE
  // checking `ABSENT ON NULL` on the value.
  if (arg_vecs[0]->IsNull(row_idx)) {
    return Status::Error(SqlState::NULL_VALUE_NOT_ALLOWED,
                         "field name must not be null");
  }

  const bool absent_on_null = (spec.agg_flags & kAggFlagJsonAbsentOnNull) != 0u;
  const bool val_format_json =
      (spec.agg_flags & kAggFlagJsonValFormatJson) != 0u;

  std::string key_owned;
  std::string_view key_sv;
  if (arg_vecs[0]->type().id == TypeId::TEXT) {
    key_sv = arg_vecs[0]->GetText(row_idx);
  } else {
    key_owned = arg_vecs[0]->GetValue(row_idx).ToPgText(spec.timezone);
    key_sv = key_owned;
  }

  if (key_sv.find('\0') != std::string_view::npos) {
    return Status::Error(SqlState::UNTRANSLATABLE_CHARACTER,
                         "unsupported Unicode escape sequence: \\u0000 cannot "
                         "be converted to jsonb");
  }

  // Skip NULL value under `ABSENT ON NULL` without mutating `has_rows` or
  // inserting `key_sv` (so a later non-NULL row with the same key does not
  // falsely trigger `WITH UNIQUE KEYS`).
  if (arg_vecs[1]->IsNull(row_idx)) {
    if (absent_on_null) {
      return Status::Ok();
    }
  }

  std::string val_owned;
  std::string_view val_sv;
  if (arg_vecs[1]->IsNull(row_idx)) {
    val_sv = std::string_view(&kJsonbNullByte, 1u);
  } else if (arg_vecs[1]->type().id == TypeId::JSONB) {
    val_sv = arg_vecs[1]->GetJsonb(row_idx);
    if (Status st_depth = jsonb::CheckBinaryJsonbMaxDepth(
            val_sv, jsonb::kMaxNestingDepth - 1u);
        !st_depth.ok()) {
      return st_depth;
    }
  } else {
    const JsonFormatKind fmt =
        val_format_json ? JsonFormatKind::JSON : JsonFormatKind::DEFAULT;
    auto bin_res = sql_json::CoerceJsonInputToBinary(
        arg_vecs[1]->GetValue(row_idx), fmt, /*check_unique_keys=*/false,
        /*is_context_item=*/false, spec.timezone);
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

  auto* st = reinterpret_cast<SqlJsonObjectAggState*>(state);
  st->has_rows = true;
  st->keys_buf.append(key_sv);
  st->key_ends.push_back(static_cast<uint32_t>(st->keys_buf.size()));
  st->vals_buf.append(val_sv);
  st->val_ends.push_back(static_cast<uint32_t>(st->vals_buf.size()));
  return Status::Ok();
}

Status CombineSqlJsonObjectAggState(const AggregateExecSpec& /*spec*/,
                                    const uint8_t* src_state,
                                    uint8_t* dst_state) {
  const auto* src = reinterpret_cast<const SqlJsonObjectAggState*>(src_state);
  if (!src->has_rows) {
    return Status::Ok();
  }

  auto* dst = reinterpret_cast<SqlJsonObjectAggState*>(dst_state);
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

Result<Value> FinalizeSqlJsonObjectAggState(const AggregateExecSpec& spec,
                                            const uint8_t* state) {
  const auto* st = reinterpret_cast<const SqlJsonObjectAggState*>(state);
  if (!st->has_rows) {
    return Value::Null(spec.return_type);
  }

  const bool unique_keys = (spec.agg_flags & kAggFlagJsonUniqueKeys) != 0u;
  const size_t n = st->key_ends.size();

  ankerl::unordered_dense::map<std::string_view, std::string_view> dedup;
  dedup.reserve(n);

  for (size_t i = 0; i < n; ++i) {
    const size_t k_start = (i == 0) ? 0u : st->key_ends[i - 1u];
    const size_t k_end = st->key_ends[i];
    const size_t v_start = (i == 0) ? 0u : st->val_ends[i - 1u];
    const size_t v_end = st->val_ends[i];

    const std::string_view k_sv(st->keys_buf.data() + k_start, k_end - k_start);
    const std::string_view v_sv(st->vals_buf.data() + v_start, v_end - v_start);

    if (unique_keys) {
      if (!dedup.try_emplace(k_sv, v_sv).second) {
        return Status::Error(SqlState::DUPLICATE_JSON_OBJECT_KEY_VALUE,
                             "duplicate JSON object key value");
      }
    } else {
      dedup.insert_or_assign(k_sv, v_sv);
    }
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

  return sql_json::ConvertBinaryJsonbToReturning(out, spec.return_type);
}

Status SerializeSqlJsonObjectAggState(const AggregateExecSpec& /*spec*/,
                                      const uint8_t* state, std::string* out) {
  const auto* st = reinterpret_cast<const SqlJsonObjectAggState*>(state);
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

Status DeserializeSqlJsonObjectAggState(const AggregateExecSpec& /*spec*/,
                                        std::string_view data, uint8_t* state) {
  auto* st = reinterpret_cast<SqlJsonObjectAggState*>(state);
  uint8_t has_rows_byte = 0;
  uint32_t count = 0;
  if (!ReadPod(&data, &has_rows_byte) || !ReadPod(&data, &count)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeserializeSqlJsonObjectAggState: truncated header");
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
          "DeserializeSqlJsonObjectAggState: truncated key offset");
    }
    st->key_ends.push_back(off);
  }
  for (uint32_t i = 0; i < count; ++i) {
    uint32_t off = 0;
    if (!ReadPod(&data, &off)) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "DeserializeSqlJsonObjectAggState: truncated val offset");
    }
    st->val_ends.push_back(off);
  }

  if (!ReadBytes(&data, &st->keys_buf) || !ReadBytes(&data, &st->vals_buf)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeserializeSqlJsonObjectAggState: truncated buffers");
  }
  return Status::Ok();
}

uint64_t DynamicBytesSqlJsonObjectAggState(const AggregateExecSpec& /*spec*/,
                                           const uint8_t* state) noexcept {
  const auto* st = reinterpret_cast<const SqlJsonObjectAggState*>(state);
  return static_cast<uint64_t>(st->key_ends.capacity() +
                               st->val_ends.capacity()) *
             sizeof(uint32_t) +
         static_cast<uint64_t>(st->keys_buf.capacity() +
                               st->vals_buf.capacity());
}

}  // namespace

void RegisterAggSqlJsonBuiltins(FunctionRegistry& registry) {
  registry.RegisterAggregate(AggregateFunction{
      .name = "__sql_json_arrayagg",
      .explain_name = "JSON_ARRAYAGG",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .allow_star = false,
      .is_internal = true,
      .state_size = sizeof(SqlJsonArrayAggState),
      .state_align = alignof(SqlJsonArrayAggState),
      .arg_hint = nullptr,
      .resolve = &ResolveSqlJsonArrayAgg,
      .init = &InitSqlJsonArrayAggState,
      .update = &UpdateSqlJsonArrayAggState,
      .combine = &CombineSqlJsonArrayAggState,
      .finalize = &FinalizeSqlJsonArrayAggState,
      .destroy = &DestroySqlJsonArrayAggState,
      .serialize = &SerializeSqlJsonArrayAggState,
      .deserialize = &DeserializeSqlJsonArrayAggState,
      .dynamic_bytes = &DynamicBytesSqlJsonArrayAggState,
      .dynamic_growth = AggDynamicGrowthKind::UNBOUNDED_PER_ROW,
  });

  registry.RegisterAggregate(AggregateFunction{
      .name = "__sql_json_objectagg",
      .explain_name = "JSON_OBJECTAGG",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .allow_star = false,
      .is_internal = true,
      .state_size = sizeof(SqlJsonObjectAggState),
      .state_align = alignof(SqlJsonObjectAggState),
      .arg_hint = nullptr,
      .resolve = &ResolveSqlJsonObjectAgg,
      .init = &InitSqlJsonObjectAggState,
      .update = &UpdateSqlJsonObjectAggState,
      .combine = &CombineSqlJsonObjectAggState,
      .finalize = &FinalizeSqlJsonObjectAggState,
      .destroy = &DestroySqlJsonObjectAggState,
      .serialize = &SerializeSqlJsonObjectAggState,
      .deserialize = &DeserializeSqlJsonObjectAggState,
      .dynamic_bytes = &DynamicBytesSqlJsonObjectAggState,
      .dynamic_growth = AggDynamicGrowthKind::UNBOUNDED_PER_ROW,
  });
}

}  // namespace rocksql::function_detail
