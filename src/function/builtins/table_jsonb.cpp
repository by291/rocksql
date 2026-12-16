// =============================================================================
// function/builtins/table_jsonb.cpp — JSONB Set-Returning & Record TVFs
// =============================================================================
//
// Self-contained metadata, type/schema resolution, and zero-DOM streaming
// execution for PostgreSQL-compatible JSONB table-valued functions:
//   - `jsonb_array_elements(j)` -> `(value JSONB)`
//   - `jsonb_array_elements_text(j)` -> `(value TEXT)`
//   - `jsonb_each(j)` -> `(key TEXT, value JSONB)`
//   - `jsonb_each_text(j)` -> `(key TEXT, value TEXT)`
//   - `jsonb_object_keys(j)` -> `(jsonb_object_keys TEXT)`
//   - `jsonb_to_record(j) AS alias(c1 t1, ...)` (`coldeflist`)
//   - `jsonb_to_recordset(j) AS alias(c1 t1, ...)` (`coldeflist`)
//   - `jsonb_populate_record(base STRUCT, j)` -> `(<struct fields...>)`
//   - `jsonb_populate_recordset(base STRUCT, j)` -> `(<struct fields...>)`
//
// Every streaming cursor holds only an owned copy of the input Binary JSONB
// bytes plus a `uint32_t` cursor index — zero `JsonbNode` DOM allocations.
// =============================================================================

#include "function/builtins/builtin_registration.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/jsonb_utils.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/vector.hpp"
#include "function/function_bind.hpp"
#include "function/function_context.hpp"
#include "function/function_registry.hpp"
#include "function/table_function.hpp"

namespace rocksql::function_detail {
namespace {

// -----------------------------------------------------------------------------
// Shared Pre-Bind Hints & Argument Validators
// -----------------------------------------------------------------------------

LogicalType HintUnaryJsonb(size_t arg_idx, size_t /*total_args*/,
                           const std::vector<BoundArgInfo>& /*bound_so_far*/,
                           const LogicalType& /*expected_type*/) noexcept {
  return (arg_idx == 0) ? LogicalType{TypeId::JSONB}
                        : LogicalType{TypeId::SQL_NULL};
}

LogicalType HintPopulateRecord(size_t arg_idx, size_t /*total_args*/,
                               const std::vector<BoundArgInfo>& /*bound_so_far*/,
                               const LogicalType& /*expected_type*/) noexcept {
  return (arg_idx == 1) ? LogicalType{TypeId::JSONB}
                        : LogicalType{TypeId::SQL_NULL};
}

Result<BoundArgAction> ValidateJsonbTableArg(std::string_view func_name,
                                             const BoundArgInfo& arg) {
  if (arg.type.id == TypeId::JSONB) {
    return BoundArgAction::Keep();
  }
  if (arg.type.id == TypeId::SQL_NULL) {
    return BoundArgAction::CastAndPropagate(LogicalType{TypeId::JSONB},
                                            /*allow_widen=*/false);
  }
  if (arg.type.id == TypeId::TEXT && arg.is_string_literal) {
    return BoundArgAction::Cast(LogicalType{TypeId::JSONB});
  }
  return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                        "function {}({}) does not exist", func_name,
                        arg.type.Name());
}

// -----------------------------------------------------------------------------
// 1. jsonb_array_elements(_text)
// -----------------------------------------------------------------------------

template <bool kAsText>
Result<TableFuncResolveResult> ResolveJsonbArrayElements(
    const TableFunction& /*self*/, const FunctionBindInput& input) {
  auto arg_act = ValidateJsonbTableArg(input.func_name, input.args[0]);
  if (!arg_act.ok()) {
    return arg_act.status();
  }

  TableFuncResolveResult out;
  out.columns.push_back(TableFuncColumn{
      "value", LogicalType{kAsText ? TypeId::TEXT : TypeId::JSONB}});
  out.arg_actions.push_back(std::move(arg_act.value()));
  return out;
}

template <bool kAsText>
struct JsonbArrayElementsState final : public TableFuncState {
  std::string bin;
  uint32_t count = 0;
  uint32_t cursor = 0;
};

template <bool kAsText>
Result<std::unique_ptr<TableFuncState>> InitJsonbArrayElements(
    const TableFunction& /*self*/, const std::vector<Value>& args,
    const TableFuncBindData* /*bind_data*/,
    const std::vector<LogicalType>& /*output_types*/,
    const FunctionContext* /*ctx*/) {
  auto st = std::make_unique<JsonbArrayElementsState<kAsText>>();
  if (args.empty() || args[0].IsNull()) {
    return std::unique_ptr<TableFuncState>(std::move(st));
  }

  st->bin = args[0].GetJsonb();
  auto cnt_res = jsonb::BinaryArrayCount(st->bin);
  if (!cnt_res.ok()) {
    return cnt_res.status();
  }

  st->count = cnt_res.value();
  return std::unique_ptr<TableFuncState>(std::move(st));
}

template <bool kAsText>
Result<bool> ScanJsonbArrayElements(TableFuncState* raw_state,
                                    DataChunk* chunk) {
  auto* st = static_cast<JsonbArrayElementsState<kAsText>*>(raw_state);
  if (st->cursor >= st->count) {
    return false;
  }

  const size_t cap = std::min<size_t>(chunk->capacity(), kStandardVectorSize);
  const size_t n =
      std::min<size_t>(cap, static_cast<size_t>(st->count - st->cursor));
  Vector& dst = chunk->data(0);

  for (size_t i = 0; i < n; ++i) {
    std::string_view elem;
    if (!jsonb::BinaryArrayElementAt(st->bin, st->cursor++, &elem)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "corrupt binary JSONB array element");
    }

    if constexpr (kAsText) {
      auto txt = jsonb::BinaryToText(elem);
      if (!txt.has_value()) {
        dst.SetNull(i);
      } else {
        dst.SetText(i, *txt);
      }
    } else {
      dst.SetJsonb(i, elem);
    }
  }

  chunk->SetCardinality(n);
  return true;
}

// -----------------------------------------------------------------------------
// 2. jsonb_each(_text) & jsonb_object_keys
// -----------------------------------------------------------------------------

enum class ObjectScanKind : uint8_t {
  kEachJsonb = 0,
  kEachText = 1,
  kKeysOnly = 2,
};

template <ObjectScanKind kKind>
Result<TableFuncResolveResult> ResolveJsonbObjectScan(
    const TableFunction& /*self*/, const FunctionBindInput& input) {
  auto arg_act = ValidateJsonbTableArg(input.func_name, input.args[0]);
  if (!arg_act.ok()) {
    return arg_act.status();
  }

  TableFuncResolveResult out;
  if constexpr (kKind == ObjectScanKind::kKeysOnly) {
    out.columns.push_back(
        TableFuncColumn{"jsonb_object_keys", LogicalType{TypeId::TEXT}});
  } else if constexpr (kKind == ObjectScanKind::kEachJsonb) {
    out.columns.push_back(TableFuncColumn{"key", LogicalType{TypeId::TEXT}});
    out.columns.push_back(TableFuncColumn{"value", LogicalType{TypeId::JSONB}});
  } else {
    out.columns.push_back(TableFuncColumn{"key", LogicalType{TypeId::TEXT}});
    out.columns.push_back(TableFuncColumn{"value", LogicalType{TypeId::TEXT}});
  }
  out.arg_actions.push_back(std::move(arg_act.value()));
  return out;
}

template <ObjectScanKind kKind>
struct JsonbObjectScanState final : public TableFuncState {
  std::string bin;
  uint32_t count = 0;
  uint32_t cursor = 0;
};

template <ObjectScanKind kKind>
Result<std::unique_ptr<TableFuncState>> InitJsonbObjectScan(
    const TableFunction& /*self*/, const std::vector<Value>& args,
    const TableFuncBindData* /*bind_data*/,
    const std::vector<LogicalType>& /*output_types*/,
    const FunctionContext* /*ctx*/) {
  auto st = std::make_unique<JsonbObjectScanState<kKind>>();
  if (args.empty() || args[0].IsNull()) {
    return std::unique_ptr<TableFuncState>(std::move(st));
  }

  st->bin = args[0].GetJsonb();
  auto cnt_res = jsonb::BinaryObjectCount(st->bin);
  if (!cnt_res.ok()) {
    return cnt_res.status();
  }

  st->count = cnt_res.value();
  return std::unique_ptr<TableFuncState>(std::move(st));
}

template <ObjectScanKind kKind>
Result<bool> ScanJsonbObjectScan(TableFuncState* raw_state, DataChunk* chunk) {
  auto* st = static_cast<JsonbObjectScanState<kKind>*>(raw_state);
  if (st->cursor >= st->count) {
    return false;
  }

  const size_t cap = std::min<size_t>(chunk->capacity(), kStandardVectorSize);
  const size_t n =
      std::min<size_t>(cap, static_cast<size_t>(st->count - st->cursor));

  for (size_t i = 0; i < n; ++i) {
    std::string_view key_sv;
    std::string_view val_sv;
    if (!jsonb::BinaryObjectEntryAt(st->bin, st->cursor++, &key_sv, &val_sv)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "corrupt binary JSONB object entry");
    }

    chunk->data(0).SetText(i, key_sv);

    if constexpr (kKind == ObjectScanKind::kEachJsonb) {
      chunk->data(1).SetJsonb(i, val_sv);
    } else if constexpr (kKind == ObjectScanKind::kEachText) {
      auto txt = jsonb::BinaryToText(val_sv);
      if (!txt.has_value()) {
        chunk->data(1).SetNull(i);
      } else {
        chunk->data(1).SetText(i, *txt);
      }
    }
  }

  chunk->SetCardinality(n);
  return true;
}

// -----------------------------------------------------------------------------
// 3. jsonb_to_record & jsonb_to_recordset (Column Definition List Driven)
// -----------------------------------------------------------------------------

struct JsonbRecordBindData final : public TableFuncBindData {
  std::vector<BoundColDef> col_defs;
};

template <bool kIsSet>
Result<TableFuncResolveResult> ResolveJsonbToRecord(
    const TableFunction& /*self*/, const FunctionBindInput& input) {
  if (input.col_defs.empty()) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "a column definition list is required for functions returning "
        "\"record\"");
  }

  auto arg_act = ValidateJsonbTableArg(input.func_name, input.args[0]);
  if (!arg_act.ok()) {
    return arg_act.status();
  }

  auto bd = std::make_shared<JsonbRecordBindData>();
  bd->col_defs = input.col_defs;

  TableFuncResolveResult out;
  out.columns.reserve(input.col_defs.size());
  for (const BoundColDef& cd : input.col_defs) {
    out.columns.push_back(TableFuncColumn{cd.name, cd.type});
  }
  out.arg_actions.push_back(std::move(arg_act.value()));
  out.bind_data = std::move(bd);
  return out;
}

// Populates row `row_idx` of `chunk` from a single JSONB object slice (or
// all-NULL when `obj_bin` is empty or JSON `null`). Rejects non-objects with
// `22023`.
Status WriteJsonbObjectRowToChunk(std::string_view obj_bin,
                                  const std::vector<BoundColDef>& col_defs,
                                  const TimeZoneSpec* tz, DataChunk* chunk,
                                  size_t row_idx) {
  if (obj_bin.empty() ||
      static_cast<jsonb::BinaryTag>(static_cast<uint8_t>(obj_bin[0])) ==
          jsonb::BinaryTag::kNull) {
    for (size_t c = 0; c < col_defs.size(); ++c) {
      chunk->data(c).SetNull(row_idx);
    }
    return Status::Ok();
  }

  if (static_cast<jsonb::BinaryTag>(static_cast<uint8_t>(obj_bin[0])) !=
      jsonb::BinaryTag::kObject) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "cannot call jsonb_to_record on a non-object");
  }

  for (size_t c = 0; c < col_defs.size(); ++c) {
    auto field = jsonb::BinaryGetField(obj_bin, col_defs[c].name);
    if (!field.has_value()) {
      chunk->data(c).SetNull(row_idx);
      continue;
    }

    auto val_res = jsonb::ConvertJsonbSliceToValue(*field, col_defs[c].type, tz);
    if (!val_res.ok()) {
      return val_res.status();
    }
    if (val_res.value().IsNull()) {
      chunk->data(c).SetNull(row_idx);
    } else {
      chunk->data(c).SetValue(row_idx, val_res.value());
    }
  }

  return Status::Ok();
}

struct JsonbToRecordState final : public TableFuncState {
  std::string bin;
  bool input_is_null = false;
  bool emitted = false;
  std::vector<BoundColDef> col_defs;
  const TimeZoneSpec* tz = nullptr;
};

Result<std::unique_ptr<TableFuncState>> InitJsonbToRecord(
    const TableFunction& /*self*/, const std::vector<Value>& args,
    const TableFuncBindData* raw_bind,
    const std::vector<LogicalType>& /*output_types*/,
    const FunctionContext* ctx) {
  const auto* bd = static_cast<const JsonbRecordBindData*>(raw_bind);
  auto st = std::make_unique<JsonbToRecordState>();
  st->col_defs = bd->col_defs;
  st->tz = (ctx != nullptr) ? ctx->TimeZone() : nullptr;

  if (args.empty() || args[0].IsNull()) {
    st->input_is_null = true;
    return std::unique_ptr<TableFuncState>(std::move(st));
  }

  st->bin = args[0].GetJsonb();
  if (!st->bin.empty()) {
    const auto tag =
        static_cast<jsonb::BinaryTag>(static_cast<uint8_t>(st->bin[0]));
    if (tag != jsonb::BinaryTag::kObject && tag != jsonb::BinaryTag::kNull) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "cannot call jsonb_to_record on a non-object");
    }
  }

  return std::unique_ptr<TableFuncState>(std::move(st));
}

Result<bool> ScanJsonbToRecord(TableFuncState* raw_state, DataChunk* chunk) {
  auto* st = static_cast<JsonbToRecordState*>(raw_state);
  if (st->emitted) {
    return false;
  }
  st->emitted = true;

  const std::string_view slice =
      st->input_is_null ? std::string_view{} : std::string_view(st->bin);
  if (Status s = WriteJsonbObjectRowToChunk(slice, st->col_defs, st->tz, chunk,
                                            0u);
      !s.ok()) {
    return s;
  }

  chunk->SetCardinality(1);
  return true;
}

struct JsonbToRecordsetState final : public TableFuncState {
  std::string bin;
  uint32_t count = 0;
  uint32_t cursor = 0;
  std::vector<BoundColDef> col_defs;
  const TimeZoneSpec* tz = nullptr;
};

Result<std::unique_ptr<TableFuncState>> InitJsonbToRecordset(
    const TableFunction& /*self*/, const std::vector<Value>& args,
    const TableFuncBindData* raw_bind,
    const std::vector<LogicalType>& /*output_types*/,
    const FunctionContext* ctx) {
  const auto* bd = static_cast<const JsonbRecordBindData*>(raw_bind);
  auto st = std::make_unique<JsonbToRecordsetState>();
  st->col_defs = bd->col_defs;
  st->tz = (ctx != nullptr) ? ctx->TimeZone() : nullptr;

  if (args.empty() || args[0].IsNull()) {
    return std::unique_ptr<TableFuncState>(std::move(st));
  }

  st->bin = args[0].GetJsonb();
  auto cnt_res = jsonb::BinaryArrayCount(st->bin);
  if (!cnt_res.ok()) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "cannot call jsonb_to_recordset on a non-array");
  }

  st->count = cnt_res.value();
  return std::unique_ptr<TableFuncState>(std::move(st));
}

Result<bool> ScanJsonbToRecordset(TableFuncState* raw_state, DataChunk* chunk) {
  auto* st = static_cast<JsonbToRecordsetState*>(raw_state);
  if (st->cursor >= st->count) {
    return false;
  }

  const size_t cap = std::min<size_t>(chunk->capacity(), kStandardVectorSize);
  const size_t n =
      std::min<size_t>(cap, static_cast<size_t>(st->count - st->cursor));

  for (size_t i = 0; i < n; ++i) {
    std::string_view elem;
    if (!jsonb::BinaryArrayElementAt(st->bin, st->cursor++, &elem)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "corrupt binary JSONB array element");
    }
    if (Status s =
            WriteJsonbObjectRowToChunk(elem, st->col_defs, st->tz, chunk, i);
        !s.ok()) {
      return s;
    }
  }

  chunk->SetCardinality(n);
  return true;
}

// -----------------------------------------------------------------------------
// 4. jsonb_populate_record & jsonb_populate_recordset (STRUCT Driven)
// -----------------------------------------------------------------------------

struct JsonbPopulateBindData final : public TableFuncBindData {
  LogicalType struct_type{TypeId::INVALID};
};

Result<TableFuncResolveResult> ResolveJsonbPopulateRecord(
    const TableFunction& /*self*/, const FunctionBindInput& input) {
  const LogicalType& base_t = input.args[0].type;
  if (base_t.id != TypeId::STRUCT) {
    return Status::Errorf(
        SqlState::DATATYPE_MISMATCH,
        "first argument of {} must be a row (STRUCT) type, got {}",
        input.func_name, base_t.Name());
  }

  auto jsonb_act = ValidateJsonbTableArg(input.func_name, input.args[1]);
  if (!jsonb_act.ok()) {
    return jsonb_act.status();
  }

  auto bd = std::make_shared<JsonbPopulateBindData>();
  bd->struct_type = base_t;

  TableFuncResolveResult out;
  const auto& fields = base_t.StructFields();
  out.columns.reserve(fields.size());
  for (const StructField& f : fields) {
    out.columns.push_back(TableFuncColumn{f.name, f.type});
  }
  out.arg_actions.push_back(BoundArgAction::Keep());
  out.arg_actions.push_back(std::move(jsonb_act.value()));
  out.bind_data = std::move(bd);
  return out;
}

Status WritePopulatedStructRowToChunk(const Value& populated_struct,
                                      DataChunk* chunk, size_t row_idx) {
  const auto& fields = populated_struct.GetStruct();
  for (size_t c = 0; c < fields.size(); ++c) {
    if (fields[c].IsNull()) {
      chunk->data(c).SetNull(row_idx);
    } else {
      chunk->data(c).SetValue(row_idx, fields[c]);
    }
  }
  return Status::Ok();
}

struct JsonbPopulateRecordState final : public TableFuncState {
  LogicalType struct_type{TypeId::INVALID};
  Value base_struct;
  std::string bin;
  bool json_is_null = false;
  bool emitted = false;
  const TimeZoneSpec* tz = nullptr;
};

Result<std::unique_ptr<TableFuncState>> InitJsonbPopulateRecord(
    const TableFunction& /*self*/, const std::vector<Value>& args,
    const TableFuncBindData* raw_bind,
    const std::vector<LogicalType>& /*output_types*/,
    const FunctionContext* ctx) {
  const auto* bd = static_cast<const JsonbPopulateBindData*>(raw_bind);
  auto st = std::make_unique<JsonbPopulateRecordState>();
  st->struct_type = bd->struct_type;
  st->base_struct = args[0];
  st->tz = (ctx != nullptr) ? ctx->TimeZone() : nullptr;

  if (args[1].IsNull()) {
    st->json_is_null = true;
    return std::unique_ptr<TableFuncState>(std::move(st));
  }

  st->bin = args[1].GetJsonb();
  if (!st->bin.empty()) {
    const auto tag =
        static_cast<jsonb::BinaryTag>(static_cast<uint8_t>(st->bin[0]));
    if (tag != jsonb::BinaryTag::kObject && tag != jsonb::BinaryTag::kNull) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "cannot call jsonb_populate_record on a non-object");
    }
  }

  return std::unique_ptr<TableFuncState>(std::move(st));
}

Result<bool> ScanJsonbPopulateRecord(TableFuncState* raw_state,
                                     DataChunk* chunk) {
  auto* st = static_cast<JsonbPopulateRecordState*>(raw_state);
  if (st->emitted) {
    return false;
  }
  st->emitted = true;

  const std::string_view slice =
      st->json_is_null ? std::string_view{} : std::string_view(st->bin);
  auto populated = jsonb::PopulateStructFromJsonb(
      st->base_struct, st->struct_type, slice, st->tz);
  if (!populated.ok()) {
    return populated.status();
  }

  if (Status s = WritePopulatedStructRowToChunk(populated.value(), chunk, 0u);
      !s.ok()) {
    return s;
  }

  chunk->SetCardinality(1);
  return true;
}

struct JsonbPopulateRecordsetState final : public TableFuncState {
  LogicalType struct_type{TypeId::INVALID};
  Value base_struct;
  std::string bin;
  uint32_t count = 0;
  uint32_t cursor = 0;
  const TimeZoneSpec* tz = nullptr;
};

Result<std::unique_ptr<TableFuncState>> InitJsonbPopulateRecordset(
    const TableFunction& /*self*/, const std::vector<Value>& args,
    const TableFuncBindData* raw_bind,
    const std::vector<LogicalType>& /*output_types*/,
    const FunctionContext* ctx) {
  const auto* bd = static_cast<const JsonbPopulateBindData*>(raw_bind);
  auto st = std::make_unique<JsonbPopulateRecordsetState>();
  st->struct_type = bd->struct_type;
  st->base_struct = args[0];
  st->tz = (ctx != nullptr) ? ctx->TimeZone() : nullptr;

  if (args[1].IsNull()) {
    return std::unique_ptr<TableFuncState>(std::move(st));
  }

  st->bin = args[1].GetJsonb();
  auto cnt_res = jsonb::BinaryArrayCount(st->bin);
  if (!cnt_res.ok()) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "cannot call jsonb_populate_recordset on a non-array");
  }

  st->count = cnt_res.value();
  return std::unique_ptr<TableFuncState>(std::move(st));
}

Result<bool> ScanJsonbPopulateRecordset(TableFuncState* raw_state,
                                        DataChunk* chunk) {
  auto* st = static_cast<JsonbPopulateRecordsetState*>(raw_state);
  if (st->cursor >= st->count) {
    return false;
  }

  const size_t cap = std::min<size_t>(chunk->capacity(), kStandardVectorSize);
  const size_t n =
      std::min<size_t>(cap, static_cast<size_t>(st->count - st->cursor));

  for (size_t i = 0; i < n; ++i) {
    std::string_view elem;
    if (!jsonb::BinaryArrayElementAt(st->bin, st->cursor++, &elem)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "corrupt binary JSONB array element");
    }

    auto populated = jsonb::PopulateStructFromJsonb(
        st->base_struct, st->struct_type, elem, st->tz);
    if (!populated.ok()) {
      return populated.status();
    }
    if (Status s = WritePopulatedStructRowToChunk(populated.value(), chunk, i);
        !s.ok()) {
      return s;
    }
  }

  chunk->SetCardinality(n);
  return true;
}

}  // namespace

void RegisterJsonbTableBuiltins(FunctionRegistry& registry) {
  registry.RegisterTable(TableFunction{
      .name = "jsonb_array_elements",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .arg_hint = &HintUnaryJsonb,
      .resolve = &ResolveJsonbArrayElements<false>,
      .init = &InitJsonbArrayElements<false>,
      .scan = &ScanJsonbArrayElements<false>,
      .accepts_coldeflist = false,
  });

  registry.RegisterTable(TableFunction{
      .name = "jsonb_array_elements_text",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .arg_hint = &HintUnaryJsonb,
      .resolve = &ResolveJsonbArrayElements<true>,
      .init = &InitJsonbArrayElements<true>,
      .scan = &ScanJsonbArrayElements<true>,
      .accepts_coldeflist = false,
  });

  registry.RegisterTable(TableFunction{
      .name = "jsonb_each",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .arg_hint = &HintUnaryJsonb,
      .resolve = &ResolveJsonbObjectScan<ObjectScanKind::kEachJsonb>,
      .init = &InitJsonbObjectScan<ObjectScanKind::kEachJsonb>,
      .scan = &ScanJsonbObjectScan<ObjectScanKind::kEachJsonb>,
      .accepts_coldeflist = false,
  });

  registry.RegisterTable(TableFunction{
      .name = "jsonb_each_text",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .arg_hint = &HintUnaryJsonb,
      .resolve = &ResolveJsonbObjectScan<ObjectScanKind::kEachText>,
      .init = &InitJsonbObjectScan<ObjectScanKind::kEachText>,
      .scan = &ScanJsonbObjectScan<ObjectScanKind::kEachText>,
      .accepts_coldeflist = false,
  });

  registry.RegisterTable(TableFunction{
      .name = "jsonb_object_keys",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .arg_hint = &HintUnaryJsonb,
      .resolve = &ResolveJsonbObjectScan<ObjectScanKind::kKeysOnly>,
      .init = &InitJsonbObjectScan<ObjectScanKind::kKeysOnly>,
      .scan = &ScanJsonbObjectScan<ObjectScanKind::kKeysOnly>,
      .accepts_coldeflist = false,
  });

  registry.RegisterTable(TableFunction{
      .name = "jsonb_to_record",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .arg_hint = &HintUnaryJsonb,
      .resolve = &ResolveJsonbToRecord<false>,
      .init = &InitJsonbToRecord,
      .scan = &ScanJsonbToRecord,
      .accepts_coldeflist = true,
  });

  registry.RegisterTable(TableFunction{
      .name = "jsonb_to_recordset",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .arg_hint = &HintUnaryJsonb,
      .resolve = &ResolveJsonbToRecord<true>,
      .init = &InitJsonbToRecordset,
      .scan = &ScanJsonbToRecordset,
      .accepts_coldeflist = true,
  });

  registry.RegisterTable(TableFunction{
      .name = "jsonb_populate_record",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .arg_hint = &HintPopulateRecord,
      .resolve = &ResolveJsonbPopulateRecord,
      .init = &InitJsonbPopulateRecord,
      .scan = &ScanJsonbPopulateRecord,
      .accepts_coldeflist = false,
  });

  registry.RegisterTable(TableFunction{
      .name = "jsonb_populate_recordset",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .arg_hint = &HintPopulateRecord,
      .resolve = &ResolveJsonbPopulateRecord,
      .init = &InitJsonbPopulateRecordset,
      .scan = &ScanJsonbPopulateRecordset,
      .accepts_coldeflist = false,
  });
}

}  // namespace rocksql::function_detail
