// =============================================================================
// catalog/catalog_codec.cpp — `cf_meta` JSON Serialization & Validation Codec
// =============================================================================
//
// Implements JSON encoding, decoding, and structural validation for RockSQL's
// persistent `cf_meta` records (`TableCatalogEntry` and `TableStats`), keeping
// `nlohmann::json` isolated from `catalog.cpp` and all downstream modules.
// =============================================================================

#include "catalog/catalog_codec.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>

#include <nlohmann/json.hpp>

#include "common/value.hpp"
#include "storage/key_codec.hpp"

namespace rocksql::catalog_detail {
namespace {

// Reads a non-negative integer field from JSON object `obj` and verifies it
// fits within `[min_val, max_val]`.
template <typename UIntT>
Result<UIntT> ReadJsonUintField(const nlohmann::json& obj, const char* field,
                                UIntT min_val, UIntT max_val) {
  const auto it = obj.find(field);
  if (it == obj.end() ||
      (!it->is_number_unsigned() &&
       !(it->is_number_integer() && it->get<int64_t>() >= 0))) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Catalog: missing or non-integer field '") + field + "'");
  }
  const uint64_t raw = it->get<uint64_t>();
  if (raw < static_cast<uint64_t>(min_val) ||
      raw > static_cast<uint64_t>(max_val)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Catalog: out-of-range integer field '") + field + "'");
  }
  return static_cast<UIntT>(raw);
}

// Parses and validates one persisted `IndexCatalogEntry` JSON object.
Result<IndexCatalogEntry> DeserializeIndexJson(const nlohmann::json& idx_json,
                                               const TableCatalogEntry& table) {
  if (!idx_json.is_object() ||
      !idx_json.contains("schema_name") || !idx_json["schema_name"].is_string() ||
      !idx_json.contains("index_name") || !idx_json["index_name"].is_string() ||
      !idx_json.contains("is_unique") || !idx_json["is_unique"].is_boolean() ||
      !idx_json.contains("key_columns") || !idx_json["key_columns"].is_array()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: malformed index definition in JSON table metadata");
  }

  auto index_id = ReadJsonUintField<uint32_t>(
      idx_json, "index_id", 1u, std::numeric_limits<uint32_t>::max());
  if (!index_id.ok()) {
    return index_id.status();
  }

  auto idx_table_id = ReadJsonUintField<uint32_t>(
      idx_json, "table_id", 1u, std::numeric_limits<uint32_t>::max());
  if (!idx_table_id.ok()) {
    return idx_table_id.status();
  }
  if (idx_table_id.value() != table.table_id) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: index table_id mismatch in JSON table metadata");
  }

  IndexCatalogEntry idx;
  idx.index_id = index_id.value();
  idx.table_id = idx_table_id.value();
  idx.schema_name = idx_json["schema_name"].get<std::string>();
  idx.index_name = idx_json["index_name"].get<std::string>();
  idx.is_unique = idx_json["is_unique"].get<bool>();

  if (idx.schema_name != table.schema_name || idx.index_name.empty()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: persisted index has invalid schema or empty index_name");
  }

  const auto& key_cols_json = idx_json["key_columns"];
  if (key_cols_json.empty()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: persisted index has empty key_columns");
  }

  idx.key_columns.reserve(key_cols_json.size());
  std::unordered_set<uint32_t> seen_cols;
  for (const auto& kc_json : key_cols_json) {
    if (!kc_json.is_object() ||
        !kc_json.contains("is_desc") || !kc_json["is_desc"].is_boolean()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: malformed key_column in persisted index metadata");
    }

    auto col_idx = ReadJsonUintField<uint32_t>(
        kc_json, "col_idx", 0u,
        static_cast<uint32_t>(table.columns.size() - 1));
    if (!col_idx.ok()) {
      return col_idx.status();
    }
    if (IsHiddenRowIdColumn(table, col_idx.value())) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: persisted index references hidden _rowid column");
    }
    if (!seen_cols.insert(col_idx.value()).second) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: persisted index contains duplicate column index");
    }

    idx.key_columns.push_back(IndexColumnDef{
        col_idx.value(),
        kc_json["is_desc"].get<bool>(),
    });
  }

  // Backward-compatible optional `created_commit_ts` (absent in pre-Phase-3.3
  // metadata, defaulting to `0` so older indexes remain visible to all snaps).
  if (idx_json.contains("created_commit_ts")) {
    auto created_ts = ReadJsonUintField<uint64_t>(
        idx_json, "created_commit_ts", 0u,
        std::numeric_limits<uint64_t>::max());
    if (!created_ts.ok()) {
      return created_ts.status();
    }
    idx.created_commit_ts = created_ts.value();
  }

  // Backward-compatible optional `is_constraint` (defaults to `false` for
  // pre-Phase-2.2a standalone indexes).
  if (const auto ic_it = idx_json.find("is_constraint");
      ic_it != idx_json.end()) {
    if (!ic_it->is_boolean()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: malformed 'is_constraint' field in persisted index JSON");
    }
    idx.is_constraint = ic_it->get<bool>();
  }

  return idx;
}

// Finds the column definition matching `col_id` inside `table.columns`, or
// returns `nullptr` if no such column exists.
const ColumnDef* FindColumnById(const TableCatalogEntry& table,
                                uint32_t col_id) noexcept {
  for (const ColumnDef& col : table.columns) {
    if (col.col_id == col_id) {
      return &col;
    }
  }
  return nullptr;
}

// Validates and normalizes one optional stat boundary (`min_val` / `max_val`)
// against `col.type`. SQL-NULL `Value` wrappers normalize to `std::nullopt`.
// Returns true iff `s` is strictly valid UTF-8 and contains no embedded NUL
// byte (required so `nlohmann::json::dump()` never throws `type_error.316`).
bool IsJsonSafeUtf8(std::string_view s) noexcept {
  size_t i = 0;
  const size_t n = s.size();
  while (i < n) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c == 0x00) {
      return false;
    }
    if (c <= 0x7F) {
      ++i;
      continue;
    }

    size_t extra = 0;
    uint32_t cp = 0;
    if ((c & 0xE0) == 0xC0) {
      extra = 1;
      cp = c & 0x1F;
    } else if ((c & 0xF0) == 0xE0) {
      extra = 2;
      cp = c & 0x0F;
    } else if ((c & 0xF8) == 0xF0) {
      extra = 3;
      cp = c & 0x07;
    } else {
      return false;
    }

    if (i + extra >= n) {
      return false;
    }
    for (size_t k = 1; k <= extra; ++k) {
      const unsigned char cont = static_cast<unsigned char>(s[i + k]);
      if ((cont & 0xC0) != 0x80) {
        return false;
      }
      cp = (cp << 6) | (cont & 0x3F);
    }

    // Reject overlong encodings, UTF-16 surrogates, and code points > U+10FFFF.
    if ((extra == 1 && cp < 0x80) || (extra == 2 && cp < 0x800) ||
        (extra == 3 && cp < 0x10000) || (cp >= 0xD800 && cp <= 0xDFFF) ||
        cp > 0x10FFFF) {
      return false;
    }
    i += extra + 1;
  }
  return true;
}

std::string EncodeHexLower(std::string_view bytes) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(bytes.size() * 2);
  for (unsigned char b : bytes) {
    out.push_back(kHex[b >> 4]);
    out.push_back(kHex[b & 0x0F]);
  }
  return out;
}

Result<std::string> DecodeHexBytes(std::string_view hex) {
  if ((hex.size() & 1U) != 0U) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog: odd-length hex string in persisted stats");
  }

  auto nibble = [](char ch) -> int {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'a' && ch <= 'f') return 10 + (ch - 'a');
    if (ch >= 'A' && ch <= 'F') return 10 + (ch - 'A');
    return -1;
  };

  std::string out;
  out.reserve(hex.size() / 2);
  for (size_t i = 0; i < hex.size(); i += 2) {
    const int hi = nibble(hex[i]);
    const int lo = nibble(hex[i + 1]);
    if (hi < 0 || lo < 0) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Catalog: invalid hex character in persisted stats");
    }
    out.push_back(static_cast<char>((hi << 4) | lo));
  }
  return out;
}

// Validates that a non-NULL stat value matches `col.type` (including exact
// `(precision, scale)` for `NUMERIC`).
Status ValidateStatNonNullValueType(const ColumnDef& col,
                                    std::string_view field_name,
                                    const Value& val) {
  if (val.IsNull()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: unexpected NULL value in '" + std::string(field_name) +
            "' for column '" + col.name + "'");
  }
  if (!(val.Type() == col.type)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: " + std::string(field_name) + " type mismatch for column '" +
            col.name + "'");
  }
  return Status::Ok();
}

Status ValidateStatBoundaryValue(const ColumnDef& col,
                                 std::string_view field_name,
                                 std::optional<Value>* val) {
  if (!val->has_value()) {
    return Status::Ok();
  }
  if ((*val)->IsNull()) {
    val->reset();
    return Status::Ok();
  }
  return ValidateStatNonNullValueType(col, field_name, **val);
}

// Serializes a non-NULL stat `Value` to JSON. Valid UTF-8 `TEXT`, standard
// ISO `DATE`/`TIMESTAMP`/`TIMESTAMPTZ`, and all other types use
// `Value::ToPgText()` (100% compatible with legacy JSON); non-UTF-8/NUL `TEXT`
// uses `{"hex": "..."}`, extended `DATE` outside `0001-01-01..9999-12-31` uses
// `{"days": <int32>}`, and extended `TIMESTAMP`/`TIMESTAMPTZ` outside the
// timezone-safe `0002-01-01..9998-12-31` window use `{"usecs": <int64>}` so
// every valid runtime value round-trips without throwing or failing parse.
nlohmann::json SerializeStatNonNullValue(const Value& val) {
  if (val.Type().id == TypeId::TEXT) {
    const std::string_view tv = val.GetText();
    if (!IsJsonSafeUtf8(tv)) {
      return nlohmann::json{{"hex", EncodeHexLower(tv)}};
    }
  } else if (val.Type().id == TypeId::DATE) {
    // Days since 2000-01-01 corresponding to `0001-01-01` .. `9999-12-31`.
    constexpr int32_t kMinIsoDateDays = -730119;
    constexpr int32_t kMaxIsoDateDays = 2921939;
    const int32_t days = val.GetDate();
    if (days < kMinIsoDateDays || days > kMaxIsoDateDays) {
      return nlohmann::json{{"days", days}};
    }
  } else if (val.Type().id == TypeId::TIMESTAMP ||
             val.Type().id == TypeId::TIMESTAMPTZ) {
    // Microseconds since 2000-01-01 00:00:00 corresponding to `0002-01-01` ..
    // `9998-12-31` (leaving a 1-year margin inside `0001..9999` so no valid
    // timezone offset can shift a formatted TIMESTAMPTZ out of 4-digit years).
    constexpr int64_t kUsecsPerDay = 86400LL * 1000000LL;
    constexpr int64_t kMinSafeIsoUsecs = -729754LL * kUsecsPerDay;
    constexpr int64_t kMaxSafeIsoUsecs = 2921574LL * kUsecsPerDay;
    const int64_t usecs = (val.Type().id == TypeId::TIMESTAMP)
                              ? val.GetTimestamp()
                              : val.GetTimestampTz();
    if (usecs < kMinSafeIsoUsecs || usecs > kMaxSafeIsoUsecs) {
      return nlohmann::json{{"usecs", usecs}};
    }
  }
  return val.ToPgText();
}

nlohmann::json SerializeStatOptionalValue(const std::optional<Value>& val) {
  if (!val.has_value() || val->IsNull()) {
    return nullptr;
  }
  return SerializeStatNonNullValue(*val);
}

// Re-parses a persisted non-NULL stat JSON element (string, `{"hex": ...}`,
// `{"days": ...}`, or `{"usecs": ...}`) using `col.type`.
Result<Value> DeserializeStatNonNullValue(const nlohmann::json& elem,
                                          std::string_view field,
                                          const ColumnDef& col) {
  if (elem.is_object() && col.type.id == TypeId::TEXT) {
    const auto hex_it = elem.find("hex");
    if (hex_it == elem.end() || !hex_it->is_string() || elem.size() != 1) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: malformed hex TEXT stat object in '" + std::string(field) +
              "' for column '" + col.name + "'");
    }
    auto decoded = DecodeHexBytes(hex_it->get<std::string>());
    if (!decoded.ok()) {
      return decoded.status();
    }
    return Value::MakeText(std::move(decoded).value());
  }

  if (elem.is_object() && col.type.id == TypeId::DATE) {
    const auto days_it = elem.find("days");
    if (days_it == elem.end() || !days_it->is_number_integer() ||
        elem.size() != 1) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: malformed DATE stat object in '" + std::string(field) +
              "' for column '" + col.name + "'");
    }
    const int64_t raw_days = days_it->get<int64_t>();
    if (raw_days < std::numeric_limits<int32_t>::min() ||
        raw_days > std::numeric_limits<int32_t>::max()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: out-of-range DATE days in '" + std::string(field) +
              "' for column '" + col.name + "'");
    }
    return Value::MakeDate(static_cast<int32_t>(raw_days));
  }

  if (elem.is_object() && (col.type.id == TypeId::TIMESTAMP ||
                           col.type.id == TypeId::TIMESTAMPTZ)) {
    const auto usecs_it = elem.find("usecs");
    if (usecs_it == elem.end() || !usecs_it->is_number_integer() ||
        elem.size() != 1) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: malformed TIMESTAMP stat object in '" +
              std::string(field) + "' for column '" + col.name + "'");
    }
    const int64_t raw_usecs = usecs_it->get<int64_t>();
    return (col.type.id == TypeId::TIMESTAMP)
               ? Value::MakeTimestamp(raw_usecs)
               : Value::MakeTimestampTz(raw_usecs);
  }

  if (!elem.is_string()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: persisted stat value in '" + std::string(field) +
            "' must be string or hex object");
  }

  auto parsed = Value::ParseFromText(col.type, elem.get<std::string>());
  if (!parsed.ok()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: corrupt stat value in '" + std::string(field) +
            "' for column '" + col.name + "': " + parsed.status().message());
  }
  return std::move(parsed).value();
}

// Re-parses a persisted `min_val` / `max_val` JSON field using `col.type`
// (preserving parameterized `NUMERIC(precision, scale)` metadata).
Result<std::optional<Value>> DeserializeStatOptionalValue(
    const nlohmann::json& obj, const char* field, const ColumnDef& col) {
  const auto it = obj.find(field);
  if (it == obj.end() || it->is_null()) {
    return std::optional<Value>{std::nullopt};
  }

  auto parsed = DeserializeStatNonNullValue(*it, field, col);
  if (!parsed.ok()) {
    return parsed.status();
  }
  return std::optional<Value>{std::move(parsed).value()};
}

}  // namespace

// -----------------------------------------------------------------------------
// Type Token Conversion
// -----------------------------------------------------------------------------

std::string_view TypeToCatalogString(TypeId id) noexcept {
  switch (id) {
    case TypeId::BOOLEAN:
      return "BOOLEAN";
    case TypeId::INT4:
      return "INT4";
    case TypeId::INT8:
      return "INT8";
    case TypeId::FLOAT8:
      return "FLOAT8";
    case TypeId::TEXT:
      return "TEXT";
    case TypeId::NUMERIC:
      return "NUMERIC";
    case TypeId::DATE:
      return "DATE";
    case TypeId::TIMESTAMP:
      return "TIMESTAMP";
    case TypeId::TIMESTAMPTZ:
      return "TIMESTAMPTZ";
    case TypeId::INTERVAL:
      return "INTERVAL";
    case TypeId::UUID:
      return "UUID";
    case TypeId::BYTEA:
      return "BYTEA";
    case TypeId::JSONB:
      return "JSONB";
    case TypeId::ARRAY:
      return "ARRAY";
    case TypeId::STRUCT:
      return "STRUCT";
    case TypeId::INVALID:
    case TypeId::SQL_NULL:
      return "INVALID";
  }
  return "INVALID";
}

Result<LogicalType> TypeFromCatalogString(std::string_view s) {
  if (s == "BOOLEAN") {
    return LogicalType{TypeId::BOOLEAN};
  }
  if (s == "INT4") {
    return LogicalType{TypeId::INT4};
  }
  if (s == "INT8") {
    return LogicalType{TypeId::INT8};
  }
  if (s == "FLOAT8") {
    return LogicalType{TypeId::FLOAT8};
  }
  if (s == "TEXT") {
    return LogicalType{TypeId::TEXT};
  }
  if (s == "NUMERIC") {
    return LogicalType{TypeId::NUMERIC};
  }
  if (s == "DATE") {
    return LogicalType{TypeId::DATE};
  }
  if (s == "TIMESTAMP") {
    return LogicalType{TypeId::TIMESTAMP};
  }
  if (s == "TIMESTAMPTZ") {
    return LogicalType{TypeId::TIMESTAMPTZ};
  }
  if (s == "INTERVAL") {
    return LogicalType{TypeId::INTERVAL};
  }
  if (s == "UUID") {
    return LogicalType{TypeId::UUID};
  }
  if (s == "BYTEA") {
    return LogicalType{TypeId::BYTEA};
  }
  if (s == "JSONB") {
    return LogicalType{TypeId::JSONB};
  }
  if (s == "ARRAY") {
    return LogicalType{TypeId::ARRAY};
  }
  if (s == "STRUCT") {
    return LogicalType{TypeId::STRUCT};
  }
  return Status::Error(
      SqlState::INTERNAL_ERROR,
      "Catalog: unsupported or corrupt column type '" + std::string(s) + "'");
}

namespace {

// Recursively serializes `type` into a JSON object while remaining 100%
// backward-compatible with pre-Phase-3.4b flat scalar column objects.
void WriteLogicalTypeJsonFields(const LogicalType& type, nlohmann::json* obj) {
  (*obj)["type"] = TypeToCatalogString(type.id);
  if (type.id == TypeId::NUMERIC) {
    (*obj)["precision"] = type.precision;
    (*obj)["scale"] = type.scale;
  } else if (type.id == TypeId::ARRAY) {
    nlohmann::json elem_obj = nlohmann::json::object();
    WriteLogicalTypeJsonFields(type.ArrayElemType(), &elem_obj);
    (*obj)["elem_type"] = std::move(elem_obj);
  } else if (type.id == TypeId::STRUCT) {
    const StructTypeInfo* si = type.GetStructInfo();
    if (si != nullptr) {
      if (!si->type_name.empty()) {
        (*obj)["type_name"] = si->type_name;
      }
      if (si->type_oid != 0) {
        (*obj)["type_oid"] = si->type_oid;
      }
      nlohmann::json fields_arr = nlohmann::json::array();
      for (const StructField& f : si->fields) {
        nlohmann::json f_obj = {{"name", f.name}};
        WriteLogicalTypeJsonFields(f.type, &f_obj);
        fields_arr.push_back(std::move(f_obj));
      }
      (*obj)["fields"] = std::move(fields_arr);
    }
  }
}

Result<LogicalType> ReadLogicalTypeJsonFields(const nlohmann::json& obj,
                                              uint8_t depth = 0) {
  if (depth > LogicalType::kMaxNestingDepth) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog: persisted type exceeds max nesting depth");
  }
  if (!obj.is_object() || !obj.contains("type") || !obj["type"].is_string()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog: malformed type object in JSON metadata");
  }
  auto base_res = TypeFromCatalogString(obj["type"].get<std::string>());
  if (!base_res.ok()) {
    return base_res.status();
  }
  LogicalType resolved = base_res.value();

  if (resolved.id == TypeId::NUMERIC) {
    if (!obj.contains("precision") || !obj.contains("scale")) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: NUMERIC type missing precision/scale in JSON metadata");
    }
    auto p_res = ReadJsonUintField<uint8_t>(obj, "precision", 0u, 255u);
    if (!p_res.ok()) {
      return p_res.status();
    }
    auto s_res = ReadJsonUintField<uint8_t>(obj, "scale", 0u, 255u);
    if (!s_res.ok()) {
      return s_res.status();
    }
    const uint8_t precision = p_res.value();
    const uint8_t scale = s_res.value();
    if (!LogicalType::IsValidNumericSpec(precision, scale)) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: invalid NUMERIC precision/scale in JSON metadata");
    }
    resolved.precision = precision;
    resolved.scale = scale;
    return resolved;
  }

  if (resolved.id == TypeId::ARRAY) {
    if (!obj.contains("elem_type") || !obj["elem_type"].is_object()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Catalog: ARRAY type missing elem_type in JSON");
    }
    auto elem = ReadLogicalTypeJsonFields(obj["elem_type"],
                                          static_cast<uint8_t>(depth + 1));
    if (!elem.ok()) {
      return elem.status();
    }
    return LogicalType::Array(std::move(elem).value());
  }

  if (resolved.id == TypeId::STRUCT) {
    if (!obj.contains("fields") || !obj["fields"].is_array()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Catalog: STRUCT type missing fields in JSON");
    }
    std::string type_name;
    if (obj.contains("type_name") && obj["type_name"].is_string()) {
      type_name = obj["type_name"].get<std::string>();
    }
    uint32_t type_oid = 0;
    if (obj.contains("type_oid")) {
      auto oid_res = ReadJsonUintField<uint32_t>(
          obj, "type_oid", 0u, std::numeric_limits<uint32_t>::max());
      if (!oid_res.ok()) {
        return oid_res.status();
      }
      type_oid = oid_res.value();
    }

    std::vector<StructField> fields;
    fields.reserve(obj["fields"].size());
    for (const auto& f_json : obj["fields"]) {
      if (!f_json.is_object() || !f_json.contains("name") ||
          !f_json["name"].is_string()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Catalog: malformed STRUCT field in JSON");
      }
      auto f_type =
          ReadLogicalTypeJsonFields(f_json, static_cast<uint8_t>(depth + 1));
      if (!f_type.ok()) {
        return f_type.status();
      }
      fields.push_back(StructField{f_json["name"].get<std::string>(),
                                   std::move(f_type).value()});
    }
    return LogicalType::Struct(std::move(fields), std::move(type_name),
                               type_oid);
  }

  return resolved;
}

}  // namespace

// -----------------------------------------------------------------------------
// Table Schema JSON Serialization & Deserialization
// -----------------------------------------------------------------------------

Result<std::string> SerializeTableJson(const TableCatalogEntry& entry) {
  try {
    nlohmann::json cols = nlohmann::json::array();
    for (const ColumnDef& col : entry.columns) {
      nlohmann::json col_obj = {
          {"col_id", col.col_id},
          {"name", col.name},
          {"nullable", col.nullable},
      };
      WriteLogicalTypeJsonFields(col.type, &col_obj);
      if (col.default_expr_sql.has_value()) {
        col_obj["default_expr_sql"] = *col.default_expr_sql;
      }
      if (col.identity != IdentityKind::NONE) {
        col_obj["identity"] =
            (col.identity == IdentityKind::ALWAYS) ? "a" : "d";
        col_obj["identity_seq_id"] = col.identity_seq_id;
      }
      if (col.not_null_commit_ts > 0) {
        col_obj["not_null_commit_ts"] = col.not_null_commit_ts;
      }
      cols.push_back(std::move(col_obj));
    }

    nlohmann::json indexes = nlohmann::json::array();
    for (const IndexCatalogEntry& idx : entry.indexes) {
      nlohmann::json key_cols = nlohmann::json::array();
      for (const IndexColumnDef& kc : idx.key_columns) {
        key_cols.push_back({
            {"col_idx", kc.col_idx},
            {"is_desc", kc.is_desc},
        });
      }
      nlohmann::json idx_obj = {
          {"index_id", idx.index_id},
          {"table_id", idx.table_id},
          {"schema_name", idx.schema_name},
          {"index_name", idx.index_name},
          {"is_unique", idx.is_unique},
          {"key_columns", std::move(key_cols)},
          {"created_commit_ts", idx.created_commit_ts},
      };
      if (idx.is_constraint) {
        idx_obj["is_constraint"] = true;
      }
      indexes.push_back(std::move(idx_obj));
    }

    nlohmann::json checks = nlohmann::json::array();
    for (const CheckConstraintDef& chk : entry.check_constraints) {
      nlohmann::json chk_obj = {
          {"name", chk.name},
          {"expr_sql", chk.expr_sql},
      };
      if (chk.created_commit_ts > 0) {
        chk_obj["created_commit_ts"] = chk.created_commit_ts;
      }
      checks.push_back(std::move(chk_obj));
    }

    nlohmann::json fks = nlohmann::json::array();
    for (const ForeignKeyConstraintDef& fk : entry.foreign_keys) {
      nlohmann::json fk_obj = {
          {"fk_id", fk.fk_id},
          {"name", fk.name},
          {"col_ids", fk.col_ids},
          {"ref_table_id", fk.ref_table_id},
          {"ref_col_ids", fk.ref_col_ids},
          {"on_delete", ForeignKeyActionCode(fk.on_delete)},
          {"on_update", ForeignKeyActionCode(fk.on_update)},
      };
      if (fk.created_commit_ts > 0) {
        fk_obj["created_commit_ts"] = fk.created_commit_ts;
      }
      fks.push_back(std::move(fk_obj));
    }

    nlohmann::json doc = {
        {"table_id", entry.table_id},
        {"schema_name", entry.schema_name},
        {"table_name", entry.table_name},
        {"schema_version", entry.schema_version},
        {"has_hidden_rowid", entry.has_hidden_rowid},
        {"pk_col_indices", entry.pk_col_indices},
        {"columns", std::move(cols)},
        {"indexes", std::move(indexes)},
    };
    if (entry.next_col_id > 0) {
      doc["next_col_id"] = entry.next_col_id;
    }
    if (entry.next_fk_id > 1) {
      doc["next_fk_id"] = entry.next_fk_id;
    }
    if (entry.min_compatible_read_ts > 0) {
      doc["min_compatible_read_ts"] = entry.min_compatible_read_ts;
    }
    if (!entry.pk_constraint_name.empty()) {
      doc["pk_constraint_name"] = entry.pk_constraint_name;
    }
    if (!checks.empty()) {
      doc["check_constraints"] = std::move(checks);
    }
    if (!fks.empty()) {
      doc["foreign_keys"] = std::move(fks);
    }

    if (!entry.extended_stats.empty()) {
      nlohmann::json ext_stats = nlohmann::json::array();
      for (const ExtendedStatDef& st : entry.extended_stats) {
        ext_stats.push_back({
            {"stat_id", st.stat_id},
            {"schema", st.schema_name},
            {"name", st.stat_name},
            {"col_ids", st.col_ids},
            {"kinds", st.kinds},
        });
      }
      doc["extended_stats"] = std::move(ext_stats);
    }
    return doc.dump();
  } catch (const nlohmann::json::exception& e) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Catalog: JSON serialization failed: ") + e.what());
  }
}

Result<TableCatalogEntry> DeserializeTableJson(std::string_view raw_json,
                                               uint32_t expected_table_id) {
  try {
    // Use `allow_exceptions = false` so syntax errors return `discarded()`
    // rather than throwing parse_error.
    const nlohmann::json doc =
        nlohmann::json::parse(raw_json.begin(), raw_json.end(),
                              /*cb=*/nullptr, /*allow_exceptions=*/false);
    if (doc.is_discarded() || !doc.is_object()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: corrupt JSON table metadata for table_id " +
              std::to_string(expected_table_id));
    }

    auto tid = ReadJsonUintField<uint32_t>(
        doc, "table_id", 1u, std::numeric_limits<uint32_t>::max());
    if (!tid.ok()) {
      return tid.status();
    }
    if (tid.value() != expected_table_id) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: table_id mismatch between cf_meta key and JSON payload");
    }

    if (!doc.contains("schema_name") || !doc["schema_name"].is_string() ||
        !doc.contains("table_name") || !doc["table_name"].is_string() ||
        !doc.contains("has_hidden_rowid") ||
        !doc["has_hidden_rowid"].is_boolean() ||
        !doc.contains("columns") || !doc["columns"].is_array() ||
        !doc.contains("pk_col_indices") || !doc["pk_col_indices"].is_array()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: missing or malformed fields in JSON table metadata");
    }

    auto schema_ver = ReadJsonUintField<uint16_t>(
        doc, "schema_version", 1u, std::numeric_limits<uint16_t>::max());
    if (!schema_ver.ok()) {
      return schema_ver.status();
    }

    TableCatalogEntry entry;
    entry.table_id = tid.value();
    entry.schema_name = doc["schema_name"].get<std::string>();
    entry.table_name = doc["table_name"].get<std::string>();
    entry.schema_version = schema_ver.value();
    entry.has_hidden_rowid = doc["has_hidden_rowid"].get<bool>();

    if (entry.schema_name.empty() || entry.table_name.empty()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: persisted table has empty schema or table name");
    }

    const auto& cols_json = doc["columns"];
    if (cols_json.empty()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Catalog: persisted table has zero columns");
    }

    entry.columns.reserve(cols_json.size());
    std::unordered_set<std::string_view> seen_cols;
    for (const auto& col_json : cols_json) {
      if (!col_json.is_object() ||
          !col_json.contains("name") || !col_json["name"].is_string() ||
          !col_json.contains("type") || !col_json["type"].is_string() ||
          !col_json.contains("nullable") || !col_json["nullable"].is_boolean()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: malformed column definition in JSON table metadata");
      }

      auto col_id = ReadJsonUintField<uint32_t>(
          col_json, "col_id", 0u, std::numeric_limits<uint32_t>::max());
      if (!col_id.ok()) {
        return col_id.status();
      }

      auto col_type = ReadLogicalTypeJsonFields(col_json);
      if (!col_type.ok()) {
        return col_type.status();
      }

      ColumnDef col{
          col_id.value(),
          col_json["name"].get<std::string>(),
          std::move(col_type).value(),
          col_json["nullable"].get<bool>(),
      };
      if (col.name.empty()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Catalog: persisted column has empty name");
      }

      // Backward-compatible optional `default_expr_sql`, `identity`, and
      // `identity_seq_id` fields (absent in pre-Phase-2.2a table metadata).
      if (const auto def_it = col_json.find("default_expr_sql");
          def_it != col_json.end() && !def_it->is_null()) {
        if (!def_it->is_string() || def_it->get<std::string>().empty()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: malformed or empty 'default_expr_sql' in JSON column "
              "metadata");
        }
        col.default_expr_sql = def_it->get<std::string>();
      }
      if (const auto id_it = col_json.find("identity");
          id_it != col_json.end() && !id_it->is_null()) {
        if (!id_it->is_string()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: malformed 'identity' field in JSON column metadata");
        }
        const std::string id_str = id_it->get<std::string>();
        if (id_str == "a") {
          col.identity = IdentityKind::ALWAYS;
        } else if (id_str == "d") {
          col.identity = IdentityKind::BY_DEFAULT;
        } else if (!id_str.empty()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: invalid 'identity' marker '" + id_str + "'");
        }
      }
      if (col.identity != IdentityKind::NONE) {
        auto iseq = ReadJsonUintField<uint32_t>(
            col_json, "identity_seq_id", 1u,
            std::numeric_limits<uint32_t>::max());
        if (!iseq.ok()) {
          return iseq.status();
        }
        col.identity_seq_id = iseq.value();
      }
      if (col_json.contains("not_null_commit_ts")) {
        auto nn_ts = ReadJsonUintField<uint64_t>(
            col_json, "not_null_commit_ts", 0u,
            std::numeric_limits<uint64_t>::max());
        if (!nn_ts.ok()) {
          return nn_ts.status();
        }
        col.not_null_commit_ts = nn_ts.value();
      }

      entry.columns.push_back(std::move(col));
      if (!seen_cols.insert(entry.columns.back().name).second) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: persisted table contains duplicate column name");
      }
    }

    const auto& pk_json = doc["pk_col_indices"];
    if (pk_json.empty()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: persisted table has empty pk_col_indices");
    }

    entry.pk_col_indices.reserve(pk_json.size());
    std::unordered_set<uint32_t> seen_pk_idx;
    for (const auto& idx_json : pk_json) {
      if (!idx_json.is_number_unsigned() &&
          !(idx_json.is_number_integer() && idx_json.get<int64_t>() >= 0)) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: invalid pk_col_indices element in JSON table metadata");
      }
      const uint64_t raw_idx = idx_json.get<uint64_t>();
      if (raw_idx >= entry.columns.size()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: out-of-bounds pk_col_indices element in JSON metadata");
      }
      const uint32_t idx = static_cast<uint32_t>(raw_idx);
      if (!seen_pk_idx.insert(idx).second) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: duplicate index in persisted pk_col_indices");
      }
      entry.pk_col_indices.push_back(idx);
    }

    // Legacy table JSONs omit `"indexes"` completely; treat missing `"indexes"` as
    // an empty index list while rejecting a present non-array `"indexes"`.
    if (const auto indexes_it = doc.find("indexes"); indexes_it != doc.end()) {
      if (!indexes_it->is_array()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: malformed 'indexes' field in JSON table metadata");
      }

      entry.indexes.reserve(indexes_it->size());
      for (const auto& idx_json : *indexes_it) {
        auto parsed_idx = DeserializeIndexJson(idx_json, entry);
        if (!parsed_idx.ok()) {
          return parsed_idx.status();
        }
        entry.indexes.push_back(std::move(parsed_idx).value());
      }
    }

    // Backward-compatible optional `"check_constraints"` array (absent in
    // pre-Phase-2.2a metadata).
    if (const auto checks_it = doc.find("check_constraints");
        checks_it != doc.end()) {
      if (!checks_it->is_array()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: malformed 'check_constraints' field in JSON table "
            "metadata");
      }

      entry.check_constraints.reserve(checks_it->size());
      for (const auto& chk_json : *checks_it) {
        if (!chk_json.is_object() ||
            !chk_json.contains("name") || !chk_json["name"].is_string() ||
            !chk_json.contains("expr_sql") ||
            !chk_json["expr_sql"].is_string()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: malformed check constraint entry in JSON table "
              "metadata");
        }
        CheckConstraintDef chk{
            chk_json["name"].get<std::string>(),
            chk_json["expr_sql"].get<std::string>(),
            0u,
        };
        if (chk_json.contains("created_commit_ts")) {
          auto chk_ts = ReadJsonUintField<uint64_t>(
              chk_json, "created_commit_ts", 0u,
              std::numeric_limits<uint64_t>::max());
          if (!chk_ts.ok()) {
            return chk_ts.status();
          }
          chk.created_commit_ts = chk_ts.value();
        }
        if (chk.name.empty() || chk.expr_sql.empty()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: persisted check constraint has empty name or expr_sql");
        }
        entry.check_constraints.push_back(std::move(chk));
      }
    }

    // Compute default monotonic `next_col_id` past every existing column ID
    // (handling legacy JSONs without `"next_col_id"` cleanly).
    uint32_t min_next_col_id = 0;
    for (const ColumnDef& col : entry.columns) {
      if (col.col_id < std::numeric_limits<uint32_t>::max()) {
        min_next_col_id = std::max(min_next_col_id, col.col_id + 1);
      }
    }
    entry.next_col_id = min_next_col_id;
    if (const auto ncid_it = doc.find("next_col_id"); ncid_it != doc.end()) {
      auto parsed = ReadJsonUintField<uint32_t>(
          doc, "next_col_id", 0u, std::numeric_limits<uint32_t>::max());
      if (!parsed.ok()) {
        return parsed.status();
      }
      entry.next_col_id = std::max(entry.next_col_id, parsed.value());
    }

    // Backward-compatible optional `"min_compatible_read_ts"` (defaults to 0).
    if (const auto mrs_it = doc.find("min_compatible_read_ts");
        mrs_it != doc.end()) {
      auto parsed = ReadJsonUintField<uint64_t>(
          doc, "min_compatible_read_ts", 0u,
          std::numeric_limits<uint64_t>::max());
      if (!parsed.ok()) {
        return parsed.status();
      }
      entry.min_compatible_read_ts = parsed.value();
    }

    // Backward-compatible optional `"pk_constraint_name"` (empty = default
    // `table_name + "_pkey"`).
    if (const auto pkn_it = doc.find("pk_constraint_name");
        pkn_it != doc.end() && !pkn_it->is_null()) {
      if (!pkn_it->is_string()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: malformed 'pk_constraint_name' in JSON table metadata");
      }
      entry.pk_constraint_name = pkn_it->get<std::string>();
    }

    // Backward-compatible optional `"foreign_keys"` array (absent in pre-2.2b
    // table metadata).
    uint32_t min_next_fk_id = 1;
    if (const auto fks_it = doc.find("foreign_keys"); fks_it != doc.end()) {
      if (!fks_it->is_array()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: malformed 'foreign_keys' field in JSON table metadata");
      }

      const uint32_t user_col_count =
          (entry.has_hidden_rowid && !entry.columns.empty())
              ? static_cast<uint32_t>(entry.columns.size() - 1)
              : static_cast<uint32_t>(entry.columns.size());

      entry.foreign_keys.reserve(fks_it->size());
      std::unordered_set<uint32_t> seen_fk_ids;
      for (const auto& fk_json : *fks_it) {
        if (!fk_json.is_object() ||
            !fk_json.contains("name") || !fk_json["name"].is_string() ||
            !fk_json.contains("col_ids") || !fk_json["col_ids"].is_array() ||
            !fk_json.contains("ref_col_ids") ||
            !fk_json["ref_col_ids"].is_array() ||
            !fk_json.contains("on_delete") ||
            !fk_json["on_delete"].is_string() ||
            !fk_json.contains("on_update") ||
            !fk_json["on_update"].is_string()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: malformed foreign key entry in JSON table metadata");
        }

        auto fk_id_res = ReadJsonUintField<uint32_t>(
            fk_json, "fk_id", 1u, std::numeric_limits<uint32_t>::max());
        if (!fk_id_res.ok()) {
          return fk_id_res.status();
        }
        auto ref_tid_res = ReadJsonUintField<uint32_t>(
            fk_json, "ref_table_id", 1u, std::numeric_limits<uint32_t>::max());
        if (!ref_tid_res.ok()) {
          return ref_tid_res.status();
        }

        const auto on_del =
            ForeignKeyActionFromCode(fk_json["on_delete"].get<std::string>());
        const auto on_upd =
            ForeignKeyActionFromCode(fk_json["on_update"].get<std::string>());
        if (!on_del.has_value() || !on_upd.has_value()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: invalid foreign key action code in JSON metadata");
        }

        ForeignKeyConstraintDef fk;
        fk.fk_id = fk_id_res.value();
        fk.name = fk_json["name"].get<std::string>();
        fk.ref_table_id = ref_tid_res.value();
        fk.on_delete = *on_del;
        fk.on_update = *on_upd;
        if (fk.name.empty() || !seen_fk_ids.insert(fk.fk_id).second) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: empty or duplicate foreign key metadata in JSON");
        }

        const auto& col_ids_json = fk_json["col_ids"];
        const auto& ref_col_ids_json = fk_json["ref_col_ids"];
        if (col_ids_json.empty() ||
            col_ids_json.size() != ref_col_ids_json.size()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: foreign key column list empty or arity mismatch");
        }

        fk.col_ids.reserve(col_ids_json.size());
        fk.ref_col_ids.reserve(ref_col_ids_json.size());
        for (size_t i = 0; i < col_ids_json.size(); ++i) {
          const auto& c_el = col_ids_json[i];
          const auto& r_el = ref_col_ids_json[i];
          if ((!c_el.is_number_unsigned() &&
               !(c_el.is_number_integer() && c_el.get<int64_t>() >= 0)) ||
              (!r_el.is_number_unsigned() &&
               !(r_el.is_number_integer() && r_el.get<int64_t>() >= 0))) {
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                "Catalog: malformed foreign key col_id element in JSON");
          }
          const uint64_t cid64 = c_el.get<uint64_t>();
          const uint64_t rcid64 = r_el.get<uint64_t>();
          if (cid64 > std::numeric_limits<uint32_t>::max() ||
              rcid64 > std::numeric_limits<uint32_t>::max()) {
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                "Catalog: foreign key col_id out of range in JSON");
          }
          const uint32_t cid = static_cast<uint32_t>(cid64);
          const auto local_idx = entry.FindColumnIndexById(cid);
          if (!local_idx.has_value() || *local_idx >= user_col_count) {
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                "Catalog: foreign key references missing or hidden col_id " +
                    std::to_string(cid));
          }
          fk.col_ids.push_back(cid);
          fk.ref_col_ids.push_back(static_cast<uint32_t>(rcid64));
        }

        if (fk_json.contains("created_commit_ts")) {
          auto fk_ts = ReadJsonUintField<uint64_t>(
              fk_json, "created_commit_ts", 0u,
              std::numeric_limits<uint64_t>::max());
          if (!fk_ts.ok()) {
            return fk_ts.status();
          }
          fk.created_commit_ts = fk_ts.value();
        }

        if (fk.fk_id < std::numeric_limits<uint32_t>::max()) {
          min_next_fk_id = std::max(min_next_fk_id, fk.fk_id + 1);
        }
        entry.foreign_keys.push_back(std::move(fk));
      }
    }

    entry.next_fk_id = min_next_fk_id;
    if (const auto nfk_it = doc.find("next_fk_id"); nfk_it != doc.end()) {
      auto parsed = ReadJsonUintField<uint32_t>(
          doc, "next_fk_id", 1u, std::numeric_limits<uint32_t>::max());
      if (!parsed.ok()) {
        return parsed.status();
      }
      entry.next_fk_id = std::max(entry.next_fk_id, parsed.value());
    }

    // Backward-compatible optional `"extended_stats"` array (absent in
    // pre-Phase-4.3a table metadata).
    if (const auto ext_it = doc.find("extended_stats"); ext_it != doc.end()) {
      if (!ext_it->is_array()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: malformed 'extended_stats' field in JSON table metadata");
      }

      entry.extended_stats.reserve(ext_it->size());
      std::unordered_set<uint32_t> seen_stat_ids;
      for (const auto& st_json : *ext_it) {
        if (!st_json.is_object()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: malformed extended_stats element in table JSON");
        }

        auto sid = ReadJsonUintField<uint32_t>(
            st_json, "stat_id", 1u, std::numeric_limits<uint32_t>::max());
        if (!sid.ok()) {
          return sid.status();
        }
        if (!seen_stat_ids.insert(sid.value()).second) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: duplicate stat_id in table JSON extended_stats");
        }

        if (!st_json.contains("schema") || !st_json["schema"].is_string() ||
            !st_json.contains("name") || !st_json["name"].is_string()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: missing schema/name in table JSON extended_stats");
        }

        ExtendedStatDef def;
        def.stat_id = sid.value();
        def.schema_name = st_json["schema"].get<std::string>();
        def.stat_name = st_json["name"].get<std::string>();
        if (def.schema_name.empty() || def.stat_name.empty()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: empty schema/name in table JSON extended_stats");
        }

        auto kinds = ReadJsonUintField<uint8_t>(st_json, "kinds", 1u,
                                                kExtStatAll);
        if (!kinds.ok() || (kinds.value() & ~kExtStatAll) != 0) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: invalid kinds bitmask in table JSON extended_stats");
        }
        def.kinds = kinds.value();

        if (!st_json.contains("col_ids") || !st_json["col_ids"].is_array()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: malformed col_ids in table JSON extended_stats");
        }
        const auto& cids = st_json["col_ids"];
        if (cids.size() < 2 || cids.size() > kMaxExtendedStatColumns) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: invalid col_ids count in table JSON extended_stats");
        }
        def.col_ids.reserve(cids.size());
        for (size_t i = 0; i < cids.size(); ++i) {
          if (!cids[i].is_number_unsigned()) {
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                "Catalog: non-integer col_id in table JSON extended_stats");
          }
          const uint64_t raw_cid = cids[i].get<uint64_t>();
          if (raw_cid > std::numeric_limits<uint32_t>::max()) {
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                "Catalog: out-of-range col_id in table JSON extended_stats");
          }
          const uint32_t cid = static_cast<uint32_t>(raw_cid);
          if (i > 0 && cid <= def.col_ids.back()) {
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                "Catalog: col_ids must be strictly sorted in extended_stats");
          }
          if (!entry.FindColumnIndexById(cid).has_value()) {
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                "Catalog: extended_stats references unknown col_id");
          }
          def.col_ids.push_back(cid);
        }

        entry.extended_stats.push_back(std::move(def));
      }
    }

    return entry;
  } catch (const nlohmann::json::exception& e) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Catalog: JSON parse failure: ") + e.what());
  } catch (const std::exception& e) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Catalog: unexpected error parsing table JSON: ") +
            e.what());
  }
}

// -----------------------------------------------------------------------------
// Optimizer TableStats Validation & JSON Serialization
// -----------------------------------------------------------------------------

Status ValidateAndNormalizeTableStats(const TableStats& stats,
                                      const TableCatalogEntry& table,
                                      TableStats* out_normalized) {
  TableStats normalized;
  normalized.table_id = stats.table_id;
  normalized.row_count = stats.row_count;
  normalized.column_stats.reserve(stats.column_stats.size());

  std::unordered_set<uint32_t> seen_col_ids;
  seen_col_ids.reserve(stats.column_stats.size());

  for (const ColumnStats& cs : stats.column_stats) {
    const ColumnDef* col = FindColumnById(table, cs.col_id);
    if (col == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: stats reference unknown col_id " +
              std::to_string(cs.col_id) + " on table " +
              std::to_string(table.table_id));
    }
    if (!seen_col_ids.insert(cs.col_id).second) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: duplicate col_id " + std::to_string(cs.col_id) +
              " in TableStats");
    }
    if (!std::isfinite(cs.null_frac) || cs.null_frac < 0.0 ||
        cs.null_frac > 1.0) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: invalid null_frac in ColumnStats");
    }
    if (cs.avg_width < 0 || cs.avg_width > kMaxColumnAvgWidthBytes) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: out-of-range avg_width in ColumnStats");
    }

    ColumnStats clean_cs = cs;
    if (Status st =
            ValidateStatBoundaryValue(*col, "min_val", &clean_cs.min_val);
        !st.ok()) {
      return st;
    }
    if (Status st =
            ValidateStatBoundaryValue(*col, "max_val", &clean_cs.max_val);
        !st.ok()) {
      return st;
    }

    // Validate MCV entries: bounded size, type/scale match, finite (0, 1]
    // frequencies, canonical uniqueness, and total mass <= (1 - null_frac).
    if (clean_cs.mcv.size() > kMaxMcvEntries) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: mcv size exceeds kMaxMcvEntries for column '" + col->name +
              "'");
    }

    const double non_null_budget = std::clamp(1.0 - clean_cs.null_frac, 0.0, 1.0);
    if (!clean_cs.mcv.empty() && non_null_budget <= 0.0) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: non-empty mcv with null_frac == 1.0 for column '" +
              col->name + "'");
    }

    std::unordered_set<std::string> seen_mcv_keys;
    seen_mcv_keys.reserve(clean_cs.mcv.size());
    std::vector<std::pair<McvEntry, std::string>> keyed_mcv;
    keyed_mcv.reserve(clean_cs.mcv.size());
    double mcv_freq_sum = 0.0;
    std::string enc_key;

    for (const McvEntry& entry : clean_cs.mcv) {
      if (Status st = ValidateStatNonNullValueType(*col, "mcv", entry.value);
          !st.ok()) {
        return st;
      }
      if (!std::isfinite(entry.freq) || entry.freq <= 0.0 ||
          entry.freq > 1.0) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: invalid mcv frequency for column '" + col->name + "'");
      }

      enc_key.clear();
      KeyCodec::EncodeValueAsc(entry.value, &enc_key);
      if (!seen_mcv_keys.insert(enc_key).second) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: duplicate canonical mcv value for column '" + col->name +
                "'");
      }
      mcv_freq_sum += entry.freq;
      keyed_mcv.emplace_back(entry, enc_key);
    }

    if (mcv_freq_sum > non_null_budget + 1e-6) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: mcv frequencies exceed non-null fraction for column '" +
              col->name + "'");
    }

    // Enforce canonical `(freq DESC, canonical_key ASC)` ordering so
    // `CostModel` can rely on `cs.mcv.back().freq` as the minimum MCV freq.
    std::sort(keyed_mcv.begin(), keyed_mcv.end(),
              [](const auto& a, const auto& b) {
                if (a.first.freq != b.first.freq) {
                  return a.first.freq > b.first.freq;
                }
                return a.second < b.second;
              });
    clean_cs.mcv.clear();
    clean_cs.mcv.reserve(keyed_mcv.size());
    for (auto& [entry, key] : keyed_mcv) {
      clean_cs.mcv.push_back(std::move(entry));
    }

    if (mcv_freq_sum > non_null_budget && mcv_freq_sum > 0.0) {
      // Absorb tiny floating-point rounding overshoot cleanly so downstream
      // selectivity formulas always see `sum(mcv.freq) <= 1.0 - null_frac`.
      const double scale = non_null_budget / mcv_freq_sum;
      for (McvEntry& entry : clean_cs.mcv) {
        entry.freq *= scale;
      }
    }

    // Validate equi-depth histogram bounds: empty or [2, kMaxHistogramBuckets+1]
    // non-NULL values monotonically non-decreasing in canonical PG sort order.
    if (!clean_cs.histogram_bounds.empty()) {
      if (clean_cs.histogram_bounds.size() < 2 ||
          clean_cs.histogram_bounds.size() > kMaxHistogramBuckets + 1) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: invalid histogram_bounds size for column '" + col->name +
                "'");
      }

      std::string prev_key;
      for (size_t i = 0; i < clean_cs.histogram_bounds.size(); ++i) {
        if (Status st = ValidateStatNonNullValueType(
                *col, "histogram_bounds", clean_cs.histogram_bounds[i]);
            !st.ok()) {
          return st;
        }
        enc_key.clear();
        KeyCodec::EncodeValueAsc(clean_cs.histogram_bounds[i], &enc_key);
        if (i > 0 && enc_key < prev_key) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: histogram_bounds not sorted in ascending canonical "
              "order for column '" +
                  col->name + "'");
        }
        prev_key = enc_key;
      }
    }

    normalized.column_stats.push_back(std::move(clean_cs));
  }

  // Validate and normalize optional multi-column `extended_stats` payloads.
  // Orphan `stat_id` entries (from a committed `DROP STATISTICS` whose pure
  // in-memory prune skipped disk I/O) or entries whose `col_ids` no longer
  // match the live `ExtendedStatDef` are silently discarded rather than
  // failing `Catalog::Load()`.
  std::unordered_map<uint32_t, const ExtendedStatDef*> live_ext_defs;
  live_ext_defs.reserve(table.extended_stats.size());
  for (const ExtendedStatDef& def : table.extended_stats) {
    live_ext_defs.emplace(def.stat_id, &def);
  }

  std::unordered_set<uint32_t> seen_ext_stat_ids;
  for (const ExtendedStatData& ext : stats.extended_stats) {
    const auto def_it = live_ext_defs.find(ext.stat_id);
    if (def_it == live_ext_defs.end() ||
        def_it->second->col_ids != ext.col_ids) {
      continue;
    }
    if (!seen_ext_stat_ids.insert(ext.stat_id).second) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: duplicate extended stat_id in TableStats");
    }

    const ExtendedStatDef& def = *def_it->second;
    std::unordered_set<uint32_t> allowed_cids(def.col_ids.begin(),
                                              def.col_ids.end());

    ExtendedStatData clean_ext;
    clean_ext.stat_id = ext.stat_id;
    clean_ext.col_ids = def.col_ids;

    // 1. Validate `ndistinct` entries (subset of `def.col_ids`, `|S| >= 2`).
    for (const NdistinctEntry& nd : ext.ndistinct) {
      if (nd.col_ids.size() < 2 || nd.col_ids.size() > def.col_ids.size()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: invalid col_ids size in extended ndistinct entry");
      }
      for (size_t i = 0; i < nd.col_ids.size(); ++i) {
        if (!allowed_cids.contains(nd.col_ids[i]) ||
            (i > 0 && nd.col_ids[i] <= nd.col_ids[i - 1])) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: invalid or unsorted col_ids in extended ndistinct");
        }
      }
      NdistinctEntry clean_nd = nd;
      if (normalized.row_count > 0 && clean_nd.ndv > normalized.row_count) {
        clean_nd.ndv = normalized.row_count;
      }
      clean_ext.ndistinct.push_back(std::move(clean_nd));
    }

    // 2. Validate `dependencies` entries (`1 <= |det| <= kMaxDependencyDeterminantCols`,
    //    `dep` outside `det`, `degree` finite in `[0.0, 1.0]`).
    if (ext.dependencies.size() > kMaxDependencyEntries) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: extended dependencies entry count exceeds limit");
    }
    for (const DependencyEntry& dep : ext.dependencies) {
      if (dep.det_col_ids.empty() ||
          dep.det_col_ids.size() > kMaxDependencyDeterminantCols ||
          !allowed_cids.contains(dep.dep_col_id)) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: invalid columns in extended dependency entry");
      }
      for (size_t i = 0; i < dep.det_col_ids.size(); ++i) {
        if (!allowed_cids.contains(dep.det_col_ids[i]) ||
            dep.det_col_ids[i] == dep.dep_col_id ||
            (i > 0 && dep.det_col_ids[i] <= dep.det_col_ids[i - 1])) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: invalid determinant in extended dependency entry");
        }
      }
      if (!std::isfinite(dep.degree) || dep.degree < 0.0 || dep.degree > 1.0) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: out-of-range degree in extended dependency entry");
      }
      clean_ext.dependencies.push_back(dep);
    }

    // 3. Validate `mcv` tuples (aligned 1-to-1 with `def.col_ids`, allowing
    //    SQL NULLs, finite frequencies in `(0.0, 1.0]`, sum(freq) <= 1.0).
    if (ext.mcv.size() > kMaxMultiColMcvEntries) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: extended MCV entry count exceeds limit");
    }
    double mcv_sum = 0.0;
    for (const MultiColMcvEntry& m : ext.mcv) {
      if (m.values.size() != def.col_ids.size()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: extended MCV tuple arity mismatch");
      }
      if (!std::isfinite(m.freq) || m.freq <= 0.0 || m.freq > 1.0 ||
          !std::isfinite(m.base_freq) || m.base_freq < 0.0 ||
          m.base_freq > 1.0) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: out-of-range frequency in extended MCV entry");
      }
      for (size_t i = 0; i < def.col_ids.size(); ++i) {
        if (m.values[i].IsNull()) {
          continue;
        }
        const ColumnDef* col = FindColumnById(table, def.col_ids[i]);
        if (col == nullptr) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: extended MCV references unknown col_id");
        }
        if (Status st = ValidateStatNonNullValueType(*col, "extended_mcv",
                                                     m.values[i]);
            !st.ok()) {
          return st;
        }
      }
      mcv_sum += m.freq;
      clean_ext.mcv.push_back(m);
    }
    if (mcv_sum > 1.0 && mcv_sum > 0.0) {
      const double scale = 1.0 / mcv_sum;
      for (MultiColMcvEntry& m : clean_ext.mcv) {
        m.freq *= scale;
      }
    }

    normalized.extended_stats.push_back(std::move(clean_ext));
  }

  *out_normalized = std::move(normalized);
  return Status::Ok();
}

Result<std::string> SerializeTableStatsJson(const TableStats& stats) {
  try {
    nlohmann::json cols_json = nlohmann::json::array();
    for (const ColumnStats& cs : stats.column_stats) {
      nlohmann::json col_obj = {
          {"col_id", cs.col_id},
          {"null_frac", cs.null_frac},
          {"ndv", cs.ndv},
          {"min_val", SerializeStatOptionalValue(cs.min_val)},
          {"max_val", SerializeStatOptionalValue(cs.max_val)},
      };

      if (!cs.mcv.empty()) {
        nlohmann::json mcv_arr = nlohmann::json::array();
        for (const McvEntry& entry : cs.mcv) {
          mcv_arr.push_back({
              {"v", SerializeStatNonNullValue(entry.value)},
              {"f", entry.freq},
          });
        }
        col_obj["mcv"] = std::move(mcv_arr);
      }

      if (!cs.histogram_bounds.empty()) {
        nlohmann::json hist_arr = nlohmann::json::array();
        for (const Value& bound : cs.histogram_bounds) {
          hist_arr.push_back(SerializeStatNonNullValue(bound));
        }
        col_obj["histogram_bounds"] = std::move(hist_arr);
      }

      if (cs.avg_width > 0) {
        col_obj["avg_width"] = cs.avg_width;
      }

      cols_json.push_back(std::move(col_obj));
    }

    nlohmann::json doc = {
        {"table_id", stats.table_id},
        {"row_count", stats.row_count},
        {"column_stats", std::move(cols_json)},
    };

    if (!stats.extended_stats.empty()) {
      nlohmann::json ext_arr = nlohmann::json::array();
      for (const ExtendedStatData& ext : stats.extended_stats) {
        nlohmann::json ext_obj = {
            {"stat_id", ext.stat_id},
            {"col_ids", ext.col_ids},
        };

        if (!ext.ndistinct.empty()) {
          nlohmann::json nd_arr = nlohmann::json::array();
          for (const NdistinctEntry& nd : ext.ndistinct) {
            nd_arr.push_back({{"cols", nd.col_ids}, {"ndv", nd.ndv}});
          }
          ext_obj["ndistinct"] = std::move(nd_arr);
        }

        if (!ext.dependencies.empty()) {
          nlohmann::json dep_arr = nlohmann::json::array();
          for (const DependencyEntry& dep : ext.dependencies) {
            dep_arr.push_back({
                {"det", dep.det_col_ids},
                {"dep", dep.dep_col_id},
                {"deg", dep.degree},
            });
          }
          ext_obj["dependencies"] = std::move(dep_arr);
        }

        if (!ext.mcv.empty()) {
          nlohmann::json mcv_arr = nlohmann::json::array();
          for (const MultiColMcvEntry& m : ext.mcv) {
            nlohmann::json vals_arr = nlohmann::json::array();
            for (const Value& v : m.values) {
              if (v.IsNull()) {
                vals_arr.push_back(nullptr);
              } else {
                vals_arr.push_back(SerializeStatNonNullValue(v));
              }
            }
            mcv_arr.push_back({
                {"vals", std::move(vals_arr)},
                {"freq", m.freq},
                {"base_freq", m.base_freq},
            });
          }
          ext_obj["mcv"] = std::move(mcv_arr);
        }

        ext_arr.push_back(std::move(ext_obj));
      }
      doc["extended_stats"] = std::move(ext_arr);
    }

    return doc.dump();
  } catch (const nlohmann::json::exception& e) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Catalog: stats JSON serialization failed: ") + e.what());
  }
}

Result<TableStats> DeserializeTableStatsJson(std::string_view raw_json,
                                             const TableCatalogEntry& table) {
  try {
    const nlohmann::json doc =
        nlohmann::json::parse(raw_json.begin(), raw_json.end(),
                              /*cb=*/nullptr, /*allow_exceptions=*/false);
    if (doc.is_discarded() || !doc.is_object()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: corrupt JSON stats metadata for table_id " +
              std::to_string(table.table_id));
    }

    auto tid = ReadJsonUintField<uint32_t>(
        doc, "table_id", 1u, std::numeric_limits<uint32_t>::max());
    if (!tid.ok()) {
      return tid.status();
    }
    if (tid.value() != table.table_id) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: stats table_id mismatch between cf_meta key and JSON payload");
    }

    auto row_count = ReadJsonUintField<uint64_t>(
        doc, "row_count", 0u, std::numeric_limits<uint64_t>::max());
    if (!row_count.ok()) {
      return row_count.status();
    }

    if (!doc.contains("column_stats") || !doc["column_stats"].is_array()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: missing or malformed 'column_stats' in JSON stats metadata");
    }

    TableStats stats;
    stats.table_id = tid.value();
    stats.row_count = row_count.value();

    const auto& cols_json = doc["column_stats"];
    stats.column_stats.reserve(cols_json.size());
    std::unordered_set<uint32_t> seen_col_ids;

    for (const auto& cs_json : cols_json) {
      if (!cs_json.is_object()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: malformed column_stats element in JSON stats metadata");
      }

      auto col_id = ReadJsonUintField<uint32_t>(
          cs_json, "col_id", 0u, std::numeric_limits<uint32_t>::max());
      if (!col_id.ok()) {
        return col_id.status();
      }
      if (!seen_col_ids.insert(col_id.value()).second) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: duplicate col_id in persisted TableStats");
      }

      const ColumnDef* col = FindColumnById(table, col_id.value());
      if (col == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: persisted stats reference unknown col_id " +
                std::to_string(col_id.value()));
      }

      if (!cs_json.contains("null_frac") ||
          !cs_json["null_frac"].is_number()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: missing or non-numeric 'null_frac' in persisted stats");
      }
      const double null_frac = cs_json["null_frac"].get<double>();
      if (!std::isfinite(null_frac) || null_frac < 0.0 || null_frac > 1.0) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: out-of-range 'null_frac' in persisted stats");
      }

      auto ndv = ReadJsonUintField<uint64_t>(
          cs_json, "ndv", 0u, std::numeric_limits<uint64_t>::max());
      if (!ndv.ok()) {
        return ndv.status();
      }

      auto min_val = DeserializeStatOptionalValue(cs_json, "min_val", *col);
      if (!min_val.ok()) {
        return min_val.status();
      }

      auto max_val = DeserializeStatOptionalValue(cs_json, "max_val", *col);
      if (!max_val.ok()) {
        return max_val.status();
      }

      // Optional `mcv` array (absent or null in pre-Phase-3.2a persisted stats).
      std::vector<McvEntry> mcv;
      if (const auto mcv_it = cs_json.find("mcv");
          mcv_it != cs_json.end() && !mcv_it->is_null()) {
        if (!mcv_it->is_array()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: persisted 'mcv' field must be an array");
        }
        mcv.reserve(mcv_it->size());
        for (const auto& elem : *mcv_it) {
          if (!elem.is_object() || !elem.contains("v") || !elem.contains("f") ||
              !elem["f"].is_number()) {
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                "Catalog: malformed element in persisted 'mcv' array");
          }
          auto parsed_v = DeserializeStatNonNullValue(elem["v"], "mcv", *col);
          if (!parsed_v.ok()) {
            return parsed_v.status();
          }
          mcv.push_back(
              McvEntry{std::move(parsed_v).value(), elem["f"].get<double>()});
        }
      }

      // Optional `histogram_bounds` array (absent or null in legacy stats).
      std::vector<Value> histogram_bounds;
      if (const auto hist_it = cs_json.find("histogram_bounds");
          hist_it != cs_json.end() && !hist_it->is_null()) {
        if (!hist_it->is_array()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: persisted 'histogram_bounds' field must be an array");
        }
        histogram_bounds.reserve(hist_it->size());
        for (const auto& elem : *hist_it) {
          auto parsed_b =
              DeserializeStatNonNullValue(elem, "histogram_bounds", *col);
          if (!parsed_b.ok()) {
            return parsed_b.status();
          }
          histogram_bounds.push_back(std::move(parsed_b).value());
        }
      }

      // Optional `avg_width` (absent or null in pre-Phase-4.3b persisted stats).
      int32_t avg_width = 0;
      if (const auto w_it = cs_json.find("avg_width");
          w_it != cs_json.end() && !w_it->is_null()) {
        if (!w_it->is_number_integer()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: persisted 'avg_width' field must be an integer");
        }
        const int64_t raw_w = w_it->get<int64_t>();
        if (raw_w < 0 || raw_w > static_cast<int64_t>(kMaxColumnAvgWidthBytes)) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: out-of-range 'avg_width' in persisted stats");
        }
        avg_width = static_cast<int32_t>(raw_w);
      }

      stats.column_stats.push_back(ColumnStats{
          col_id.value(),
          null_frac,
          ndv.value(),
          std::move(min_val).value(),
          std::move(max_val).value(),
          std::move(mcv),
          std::move(histogram_bounds),
          avg_width,
      });
    }

    // Optional `"extended_stats"` array (absent in pre-Phase-4.3a stats).
    if (const auto ext_it = doc.find("extended_stats");
        ext_it != doc.end() && !ext_it->is_null()) {
      if (!ext_it->is_array()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: persisted 'extended_stats' field must be an array");
      }

      std::unordered_map<uint32_t, const ExtendedStatDef*> live_defs;
      for (const ExtendedStatDef& def : table.extended_stats) {
        live_defs.emplace(def.stat_id, &def);
      }

      stats.extended_stats.reserve(ext_it->size());
      for (const auto& ext_json : *ext_it) {
        if (!ext_json.is_object()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: malformed extended_stats element in persisted stats");
        }

        auto sid = ReadJsonUintField<uint32_t>(
            ext_json, "stat_id", 1u, std::numeric_limits<uint32_t>::max());
        if (!sid.ok()) {
          return sid.status();
        }

        // Lazily skip orphan `stat_id` entries dropped prior to restart.
        const auto def_it = live_defs.find(sid.value());
        if (def_it == live_defs.end()) {
          continue;
        }
        const ExtendedStatDef& def = *def_it->second;

        if (!ext_json.contains("col_ids") || !ext_json["col_ids"].is_array()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: malformed col_ids in persisted extended_stats");
        }
        std::vector<uint32_t> ext_cids;
        ext_cids.reserve(ext_json["col_ids"].size());
        for (const auto& cid_j : ext_json["col_ids"]) {
          if (!cid_j.is_number_unsigned()) {
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                "Catalog: non-integer col_id in persisted extended_stats");
          }
          const uint64_t raw = cid_j.get<uint64_t>();
          if (raw > std::numeric_limits<uint32_t>::max()) {
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                "Catalog: out-of-range col_id in persisted extended_stats");
          }
          ext_cids.push_back(static_cast<uint32_t>(raw));
        }
        if (ext_cids != def.col_ids) {
          continue;
        }

        ExtendedStatData ext_data;
        ext_data.stat_id = sid.value();
        ext_data.col_ids = std::move(ext_cids);

        if (const auto nd_it = ext_json.find("ndistinct");
            nd_it != ext_json.end() && !nd_it->is_null()) {
          if (!nd_it->is_array()) {
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                "Catalog: malformed ndistinct array in persisted stats");
          }
          ext_data.ndistinct.reserve(nd_it->size());
          for (const auto& nd_j : *nd_it) {
            if (!nd_j.is_object() || !nd_j.contains("cols") ||
                !nd_j["cols"].is_array()) {
              return Status::Error(
                  SqlState::INTERNAL_ERROR,
                  "Catalog: malformed ndistinct element in persisted stats");
            }
            auto ndv = ReadJsonUintField<uint64_t>(
                nd_j, "ndv", 0u, std::numeric_limits<uint64_t>::max());
            if (!ndv.ok()) {
              return ndv.status();
            }
            std::vector<uint32_t> cols;
            cols.reserve(nd_j["cols"].size());
            for (const auto& cj : nd_j["cols"]) {
              if (!cj.is_number_unsigned() ||
                  cj.get<uint64_t>() > std::numeric_limits<uint32_t>::max()) {
                return Status::Error(
                    SqlState::INTERNAL_ERROR,
                    "Catalog: invalid col_id in persisted ndistinct");
              }
              cols.push_back(static_cast<uint32_t>(cj.get<uint64_t>()));
            }
            ext_data.ndistinct.push_back(
                NdistinctEntry{std::move(cols), ndv.value()});
          }
        }

        if (const auto dep_it = ext_json.find("dependencies");
            dep_it != ext_json.end() && !dep_it->is_null()) {
          if (!dep_it->is_array()) {
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                "Catalog: malformed dependencies array in persisted stats");
          }
          ext_data.dependencies.reserve(dep_it->size());
          for (const auto& dep_j : *dep_it) {
            if (!dep_j.is_object() || !dep_j.contains("det") ||
                !dep_j["det"].is_array() || !dep_j.contains("deg") ||
                !dep_j["deg"].is_number()) {
              return Status::Error(
                  SqlState::INTERNAL_ERROR,
                  "Catalog: malformed dependency element in persisted stats");
            }
            auto dep_cid = ReadJsonUintField<uint32_t>(
                dep_j, "dep", 0u, std::numeric_limits<uint32_t>::max());
            if (!dep_cid.ok()) {
              return dep_cid.status();
            }
            std::vector<uint32_t> det;
            det.reserve(dep_j["det"].size());
            for (const auto& dj : dep_j["det"]) {
              if (!dj.is_number_unsigned() ||
                  dj.get<uint64_t>() > std::numeric_limits<uint32_t>::max()) {
                return Status::Error(
                    SqlState::INTERNAL_ERROR,
                    "Catalog: invalid det col_id in persisted dependency");
              }
              det.push_back(static_cast<uint32_t>(dj.get<uint64_t>()));
            }
            ext_data.dependencies.push_back(DependencyEntry{
                std::move(det), dep_cid.value(), dep_j["deg"].get<double>()});
          }
        }

        if (const auto mcv_it = ext_json.find("mcv");
            mcv_it != ext_json.end() && !mcv_it->is_null()) {
          if (!mcv_it->is_array()) {
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                "Catalog: malformed extended mcv array in persisted stats");
          }
          ext_data.mcv.reserve(mcv_it->size());
          for (const auto& m_j : *mcv_it) {
            if (!m_j.is_object() || !m_j.contains("vals") ||
                !m_j["vals"].is_array() || !m_j.contains("freq") ||
                !m_j["freq"].is_number() || !m_j.contains("base_freq") ||
                !m_j["base_freq"].is_number()) {
              return Status::Error(
                  SqlState::INTERNAL_ERROR,
                  "Catalog: malformed extended mcv element in persisted stats");
            }
            const auto& vals_j = m_j["vals"];
            if (vals_j.size() != ext_data.col_ids.size()) {
              return Status::Error(
                  SqlState::INTERNAL_ERROR,
                  "Catalog: extended mcv tuple size mismatch in persisted stats");
            }
            std::vector<Value> tuple_vals;
            tuple_vals.reserve(vals_j.size());
            for (size_t i = 0; i < vals_j.size(); ++i) {
              const ColumnDef* col = FindColumnById(table, ext_data.col_ids[i]);
              if (col == nullptr) {
                return Status::Error(
                    SqlState::INTERNAL_ERROR,
                    "Catalog: extended mcv col_id missing from table");
              }
              if (vals_j[i].is_null()) {
                tuple_vals.push_back(Value::Null(col->type));
              } else {
                auto pv =
                    DeserializeStatNonNullValue(vals_j[i], "extended_mcv", *col);
                if (!pv.ok()) {
                  return pv.status();
                }
                tuple_vals.push_back(std::move(pv).value());
              }
            }
            ext_data.mcv.push_back(MultiColMcvEntry{
                std::move(tuple_vals),
                m_j["freq"].get<double>(),
                m_j["base_freq"].get<double>(),
            });
          }
        }

        stats.extended_stats.push_back(std::move(ext_data));
      }
    }

    TableStats validated;
    if (Status st = ValidateAndNormalizeTableStats(stats, table, &validated);
        !st.ok()) {
      return st;
    }
    return validated;
  } catch (const nlohmann::json::exception& e) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Catalog: stats JSON parse failure: ") + e.what());
  } catch (const std::exception& e) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Catalog: unexpected error parsing stats JSON: ") +
            e.what());
  }
}

// -----------------------------------------------------------------------------
// Deferred Physical Drop JSON Serialization & Deserialization
// -----------------------------------------------------------------------------

namespace {

std::string HexEncodeBytes(std::string_view raw) {
  static constexpr char kHexDigits[] = "0123456789abcdef";
  std::string out;
  out.resize(raw.size() * 2);
  for (size_t i = 0; i < raw.size(); ++i) {
    const auto byte = static_cast<unsigned char>(raw[i]);
    out[i * 2] = kHexDigits[(byte >> 4) & 0x0F];
    out[i * 2 + 1] = kHexDigits[byte & 0x0F];
  }
  return out;
}

Result<std::string> HexDecodeBytes(std::string_view hex,
                                   std::string_view field_name) {
  if ((hex.size() % 2) != 0) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: deferred drop hex field '" + std::string(field_name) +
            "' has odd length");
  }

  auto decode_nibble = [](char ch) -> int {
    if (ch >= '0' && ch <= '9') {
      return ch - '0';
    }
    if (ch >= 'a' && ch <= 'f') {
      return 10 + (ch - 'a');
    }
    if (ch >= 'A' && ch <= 'F') {
      return 10 + (ch - 'A');
    }
    return -1;
  };

  std::string out;
  out.resize(hex.size() / 2);
  for (size_t i = 0; i < out.size(); ++i) {
    const int hi = decode_nibble(hex[i * 2]);
    const int lo = decode_nibble(hex[i * 2 + 1]);
    if (hi < 0 || lo < 0) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: deferred drop hex field '" + std::string(field_name) +
              "' contains non-hex character");
    }
    out[i] = static_cast<char>((hi << 4) | lo);
  }
  return out;
}

}  // namespace

Result<std::string> SerializeDeferredDropJson(const DeferredDropEntry& entry) {
  if (entry.drop_id == 0) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog: deferred drop entry requires drop_id >= 1");
  }

  try {
    nlohmann::json ranges = nlohmann::json::array();
    for (const auto& [start_bytes, end_bytes] : entry.data_delete_ranges) {
      ranges.push_back({
          {"start_hex", HexEncodeBytes(start_bytes)},
          {"end_hex", HexEncodeBytes(end_bytes)},
      });
    }

    nlohmann::json doc = {
        {"drop_id", entry.drop_id},
        {"drop_ts", entry.drop_ts},
        {"ranges", std::move(ranges)},
    };
    return doc.dump();
  } catch (const nlohmann::json::exception& e) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Catalog: deferred drop JSON serialization failed: ") +
            e.what());
  }
}

Result<DeferredDropEntry> DeserializeDeferredDropJson(
    std::string_view raw_json, std::optional<uint64_t> expected_drop_id) {
  try {
    const nlohmann::json doc =
        nlohmann::json::parse(raw_json.begin(), raw_json.end(),
                              /*cb=*/nullptr, /*allow_exceptions=*/false);
    if (doc.is_discarded() || !doc.is_object()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Catalog: corrupt JSON deferred drop metadata");
    }

    auto drop_id = ReadJsonUintField<uint64_t>(
        doc, "drop_id", 1u, std::numeric_limits<uint64_t>::max());
    if (!drop_id.ok()) {
      return drop_id.status();
    }
    if (expected_drop_id.has_value() && drop_id.value() != *expected_drop_id) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: deferred drop_id mismatch between cf_meta key and JSON");
    }

    auto drop_ts = ReadJsonUintField<uint64_t>(
        doc, "drop_ts", 0u, std::numeric_limits<uint64_t>::max());
    if (!drop_ts.ok()) {
      return drop_ts.status();
    }

    if (!doc.contains("ranges") || !doc["ranges"].is_array()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: missing or malformed 'ranges' in deferred drop JSON");
    }

    DeferredDropEntry entry;
    entry.drop_id = drop_id.value();
    entry.drop_ts = drop_ts.value();

    const auto& ranges_json = doc["ranges"];
    entry.data_delete_ranges.reserve(ranges_json.size());
    for (const auto& range_json : ranges_json) {
      if (!range_json.is_object() ||
          !range_json.contains("start_hex") ||
          !range_json["start_hex"].is_string() ||
          !range_json.contains("end_hex") ||
          !range_json["end_hex"].is_string()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: malformed range entry in deferred drop JSON");
      }

      auto start_bytes =
          HexDecodeBytes(range_json["start_hex"].get<std::string>(), "start_hex");
      if (!start_bytes.ok()) {
        return start_bytes.status();
      }
      auto end_bytes =
          HexDecodeBytes(range_json["end_hex"].get<std::string>(), "end_hex");
      if (!end_bytes.ok()) {
        return end_bytes.status();
      }
      entry.data_delete_ranges.emplace_back(std::move(start_bytes).value(),
                                            std::move(end_bytes).value());
    }

    return entry;
  } catch (const nlohmann::json::exception& e) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Catalog: deferred drop JSON parse failure: ") + e.what());
  } catch (const std::exception& e) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Catalog: unexpected error parsing deferred drop JSON: ") +
            e.what());
  }
}

// -----------------------------------------------------------------------------
// Sequence Definition & Runtime Value JSON Serialization
// -----------------------------------------------------------------------------

Result<std::string> SerializeSequenceJson(const SequenceCatalogEntry& entry) {
  try {
    nlohmann::json doc = {
        {"seq_id", entry.seq_id},
        {"schema_name", entry.schema_name},
        {"seq_name", entry.seq_name},
        {"data_type", TypeToCatalogString(entry.data_type.id)},
        {"increment", entry.increment},
        {"min_value", entry.min_value},
        {"max_value", entry.max_value},
        {"start_value", entry.start_value},
        {"cache_size", entry.cache_size},
        {"cycle", entry.cycle},
        {"owned_by_table_id", entry.owned_by_table_id},
        {"owned_by_col_id", entry.owned_by_col_id},
    };
    return doc.dump();
  } catch (const nlohmann::json::exception& e) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Catalog: sequence JSON serialization failed: ") +
            e.what());
  }
}

Result<SequenceCatalogEntry> DeserializeSequenceJson(std::string_view raw_json,
                                                     uint32_t expected_seq_id) {
  try {
    const nlohmann::json doc =
        nlohmann::json::parse(raw_json.begin(), raw_json.end(),
                              /*cb=*/nullptr, /*allow_exceptions=*/false);
    if (doc.is_discarded() || !doc.is_object()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: corrupt JSON sequence metadata for seq_id " +
              std::to_string(expected_seq_id));
    }

    auto sid = ReadJsonUintField<uint32_t>(
        doc, "seq_id", 1u, std::numeric_limits<uint32_t>::max());
    if (!sid.ok()) {
      return sid.status();
    }
    if (sid.value() != expected_seq_id) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: seq_id mismatch between cf_meta key and JSON payload");
    }

    if (!doc.contains("schema_name") || !doc["schema_name"].is_string() ||
        !doc.contains("seq_name") || !doc["seq_name"].is_string() ||
        !doc.contains("data_type") || !doc["data_type"].is_string() ||
        !doc.contains("increment") || !doc["increment"].is_number_integer() ||
        !doc.contains("min_value") || !doc["min_value"].is_number_integer() ||
        !doc.contains("max_value") || !doc["max_value"].is_number_integer() ||
        !doc.contains("start_value") ||
        !doc["start_value"].is_number_integer() ||
        !doc.contains("cache_size") ||
        !doc["cache_size"].is_number_integer() ||
        !doc.contains("cycle") || !doc["cycle"].is_boolean()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: missing or malformed fields in JSON sequence metadata");
    }

    auto dt = TypeFromCatalogString(doc["data_type"].get<std::string>());
    if (!dt.ok() ||
        (dt.value().id != TypeId::INT4 && dt.value().id != TypeId::INT8)) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: persisted sequence has unsupported data_type");
    }

    auto owned_tid = ReadJsonUintField<uint32_t>(
        doc, "owned_by_table_id", 0u, std::numeric_limits<uint32_t>::max());
    if (!owned_tid.ok()) {
      return owned_tid.status();
    }
    auto owned_cid = ReadJsonUintField<uint32_t>(
        doc, "owned_by_col_id", 0u, std::numeric_limits<uint32_t>::max());
    if (!owned_cid.ok()) {
      return owned_cid.status();
    }

    SequenceCatalogEntry entry;
    entry.seq_id = sid.value();
    entry.schema_name = doc["schema_name"].get<std::string>();
    entry.seq_name = doc["seq_name"].get<std::string>();
    entry.data_type = dt.value();
    entry.increment = doc["increment"].get<int64_t>();
    entry.min_value = doc["min_value"].get<int64_t>();
    entry.max_value = doc["max_value"].get<int64_t>();
    entry.start_value = doc["start_value"].get<int64_t>();
    entry.cache_size = doc["cache_size"].get<int64_t>();
    entry.cycle = doc["cycle"].get<bool>();
    entry.owned_by_table_id = owned_tid.value();
    entry.owned_by_col_id = owned_cid.value();

    if (entry.schema_name.empty() || entry.seq_name.empty()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: persisted sequence has empty schema or seq_name");
    }
    return entry;
  } catch (const nlohmann::json::exception& e) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Catalog: sequence JSON parse failure: ") + e.what());
  } catch (const std::exception& e) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Catalog: unexpected error parsing sequence JSON: ") +
            e.what());
  }
}

Result<std::string> SerializeSequenceValueJson(int64_t last_val,
                                               bool is_called) {
  try {
    nlohmann::json doc = {
        {"last_val", last_val},
        {"is_called", is_called},
    };
    return doc.dump();
  } catch (const nlohmann::json::exception& e) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Catalog: sequence value JSON serialization failed: ") +
            e.what());
  }
}

Result<std::pair<int64_t, bool>> DeserializeSequenceValueJson(
    std::string_view raw_json) {
  try {
    const nlohmann::json doc =
        nlohmann::json::parse(raw_json.begin(), raw_json.end(),
                              /*cb=*/nullptr, /*allow_exceptions=*/false);
    if (doc.is_discarded() || !doc.is_object() ||
        !doc.contains("last_val") || !doc["last_val"].is_number_integer() ||
        !doc.contains("is_called") || !doc["is_called"].is_boolean()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: corrupt JSON sequence value metadata");
    }
    return std::make_pair(doc["last_val"].get<int64_t>(),
                          doc["is_called"].get<bool>());
  } catch (const nlohmann::json::exception& e) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Catalog: sequence value JSON parse failure: ") + e.what());
  } catch (const std::exception& e) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Catalog: unexpected error parsing sequence value JSON: ") +
            e.what());
  }
}

// -----------------------------------------------------------------------------
// Schema & View Metadata JSON Serialization
// -----------------------------------------------------------------------------

Result<std::string> SerializeSchemaJson(const SchemaCatalogEntry& entry) {
  if (entry.schema_id == 0 || entry.schema_name.empty()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: schema entry requires non-zero schema_id and non-empty name");
  }

  try {
    nlohmann::json doc = {
        {"schema_id", entry.schema_id},
        {"schema_name", entry.schema_name},
    };
    return doc.dump();
  } catch (const nlohmann::json::exception& e) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Catalog: schema JSON serialization failed: ") + e.what());
  }
}

Result<SchemaCatalogEntry> DeserializeSchemaJson(std::string_view raw_json,
                                                 uint32_t expected_schema_id) {
  try {
    const nlohmann::json doc =
        nlohmann::json::parse(raw_json.begin(), raw_json.end(),
                              /*cb=*/nullptr, /*allow_exceptions=*/false);
    if (doc.is_discarded() || !doc.is_object() ||
        !doc.contains("schema_name") || !doc["schema_name"].is_string()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: corrupt JSON schema metadata for schema_id " +
              std::to_string(expected_schema_id));
    }

    auto sid = ReadJsonUintField<uint32_t>(
        doc, "schema_id", 1u, std::numeric_limits<uint32_t>::max());
    if (!sid.ok()) {
      return sid.status();
    }
    if (sid.value() != expected_schema_id) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: schema_id mismatch between cf_meta key and JSON payload");
    }

    SchemaCatalogEntry entry;
    entry.schema_id = sid.value();
    entry.schema_name = doc["schema_name"].get<std::string>();
    if (entry.schema_name.empty()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Catalog: persisted schema has empty schema_name");
    }
    return entry;
  } catch (const nlohmann::json::exception& e) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Catalog: schema JSON parse failure: ") + e.what());
  } catch (const std::exception& e) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Catalog: unexpected error parsing schema JSON: ") +
            e.what());
  }
}

Result<std::string> SerializeViewJson(const ViewCatalogEntry& entry) {
  if (entry.view_id == 0 || entry.schema_name.empty() ||
      entry.view_name.empty() || entry.query_sql.empty() ||
      entry.columns.empty()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: view entry requires valid view_id, names, query_sql, and "
        "columns");
  }

  try {
    nlohmann::json cols = nlohmann::json::array();
    for (const ViewColumnDef& col : entry.columns) {
      nlohmann::json col_obj = {
          {"name", col.name},
      };
      WriteLogicalTypeJsonFields(col.type, &col_obj);
      cols.push_back(std::move(col_obj));
    }

    nlohmann::json dep_cols = nlohmann::json::array();
    for (const auto& [tid, cid] : entry.dep_table_cols) {
      dep_cols.push_back(nlohmann::json::array({tid, cid}));
    }

    nlohmann::json doc = {
        {"view_id", entry.view_id},
        {"schema_name", entry.schema_name},
        {"view_name", entry.view_name},
        {"query_sql", entry.query_sql},
        {"columns", std::move(cols)},
        {"created_search_path", entry.created_search_path},
        {"dep_table_ids", entry.dep_table_ids},
        {"dep_view_ids", entry.dep_view_ids},
        {"dep_table_cols", std::move(dep_cols)},
        {"dep_type_ids", entry.dep_type_ids},
    };
    return doc.dump();
  } catch (const nlohmann::json::exception& e) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Catalog: view JSON serialization failed: ") + e.what());
  }
}

Result<ViewCatalogEntry> DeserializeViewJson(std::string_view raw_json,
                                             uint32_t expected_view_id) {
  try {
    const nlohmann::json doc =
        nlohmann::json::parse(raw_json.begin(), raw_json.end(),
                              /*cb=*/nullptr, /*allow_exceptions=*/false);
    if (doc.is_discarded() || !doc.is_object() ||
        !doc.contains("schema_name") || !doc["schema_name"].is_string() ||
        !doc.contains("view_name") || !doc["view_name"].is_string() ||
        !doc.contains("query_sql") || !doc["query_sql"].is_string() ||
        !doc.contains("columns") || !doc["columns"].is_array() ||
        !doc.contains("created_search_path") ||
        !doc["created_search_path"].is_array() ||
        !doc.contains("dep_table_ids") || !doc["dep_table_ids"].is_array() ||
        !doc.contains("dep_view_ids") || !doc["dep_view_ids"].is_array() ||
        !doc.contains("dep_table_cols") || !doc["dep_table_cols"].is_array()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: corrupt or malformed JSON view metadata for view_id " +
              std::to_string(expected_view_id));
    }

    auto vid = ReadJsonUintField<uint32_t>(
        doc, "view_id", 1u, std::numeric_limits<uint32_t>::max());
    if (!vid.ok()) {
      return vid.status();
    }
    if (vid.value() != expected_view_id) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: view_id mismatch between cf_meta key and JSON payload");
    }

    ViewCatalogEntry entry;
    entry.view_id = vid.value();
    entry.schema_name = doc["schema_name"].get<std::string>();
    entry.view_name = doc["view_name"].get<std::string>();
    entry.query_sql = doc["query_sql"].get<std::string>();
    if (entry.schema_name.empty() || entry.view_name.empty() ||
        entry.query_sql.empty()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: persisted view has empty schema, view_name, or query_sql");
    }

    const auto& cols_json = doc["columns"];
    if (cols_json.empty()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Catalog: persisted view has zero columns");
    }
    entry.columns.reserve(cols_json.size());
    std::unordered_set<std::string_view> seen_cols;
    for (const auto& col_json : cols_json) {
      if (!col_json.is_object() || !col_json.contains("name") ||
          !col_json["name"].is_string() || !col_json.contains("type") ||
          !col_json["type"].is_string()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: malformed column definition in JSON view metadata");
      }

      auto col_type = ReadLogicalTypeJsonFields(col_json);
      if (!col_type.ok()) {
        return col_type.status();
      }

      ViewColumnDef col{col_json["name"].get<std::string>(),
                        std::move(col_type).value()};
      if (col.name.empty()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Catalog: persisted view column has empty name");
      }
      entry.columns.push_back(std::move(col));
      if (!seen_cols.insert(entry.columns.back().name).second) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: persisted view contains duplicate column name");
      }
    }

    for (const auto& sp_el : doc["created_search_path"]) {
      if (!sp_el.is_string()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: malformed created_search_path entry in view JSON");
      }
      entry.created_search_path.push_back(sp_el.get<std::string>());
    }

    auto read_uint32_elem = [](const nlohmann::json& el,
                               const char* field) -> Result<uint32_t> {
      if (!el.is_number_unsigned() &&
          !(el.is_number_integer() && el.get<int64_t>() >= 0)) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            std::string("Catalog: malformed integer in view field '") + field +
                "'");
      }
      const uint64_t raw = el.get<uint64_t>();
      if (raw > std::numeric_limits<uint32_t>::max()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            std::string("Catalog: out-of-range integer in view field '") +
                field + "'");
      }
      return static_cast<uint32_t>(raw);
    };

    for (const auto& el : doc["dep_table_ids"]) {
      auto v = read_uint32_elem(el, "dep_table_ids");
      if (!v.ok()) return v.status();
      entry.dep_table_ids.push_back(v.value());
    }
    for (const auto& el : doc["dep_view_ids"]) {
      auto v = read_uint32_elem(el, "dep_view_ids");
      if (!v.ok()) return v.status();
      entry.dep_view_ids.push_back(v.value());
    }
    for (const auto& el : doc["dep_table_cols"]) {
      if (!el.is_array() || el.size() != 2) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: malformed dep_table_cols pair in view JSON");
      }
      auto tid = read_uint32_elem(el[0], "dep_table_cols[0]");
      if (!tid.ok()) return tid.status();
      auto cid = read_uint32_elem(el[1], "dep_table_cols[1]");
      if (!cid.ok()) return cid.status();
      entry.dep_table_cols.emplace_back(tid.value(), cid.value());
    }
    if (doc.contains("dep_type_ids") && doc["dep_type_ids"].is_array()) {
      for (const auto& el : doc["dep_type_ids"]) {
        auto tid = read_uint32_elem(el, "dep_type_ids");
        if (!tid.ok()) return tid.status();
        entry.dep_type_ids.push_back(tid.value());
      }
    }

    return entry;
  } catch (const nlohmann::json::exception& e) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Catalog: view JSON parse failure: ") + e.what());
  } catch (const std::exception& e) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Catalog: unexpected error parsing view JSON: ") +
            e.what());
  }
}

Result<std::string> SerializeCompositeTypeJson(
    const CompositeTypeEntry& entry) {
  if (entry.type_id == 0 || entry.schema_name.empty() ||
      entry.type_name.empty() || entry.fields.empty()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: composite type requires valid type_id, names, and fields");
  }
  try {
    nlohmann::json fields_arr = nlohmann::json::array();
    for (const StructField& f : entry.fields) {
      nlohmann::json f_obj = {{"name", f.name}};
      WriteLogicalTypeJsonFields(f.type, &f_obj);
      fields_arr.push_back(std::move(f_obj));
    }
    nlohmann::json doc = {
        {"type_id", entry.type_id},
        {"schema_name", entry.schema_name},
        {"type_name", entry.type_name},
        {"fields", std::move(fields_arr)},
    };
    return doc.dump();
  } catch (const nlohmann::json::exception& e) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Catalog: composite type JSON serialization failed: ") +
            e.what());
  }
}

Result<CompositeTypeEntry> DeserializeCompositeTypeJson(
    std::string_view raw_json, uint32_t expected_type_id) {
  try {
    const nlohmann::json doc =
        nlohmann::json::parse(raw_json.begin(), raw_json.end(),
                              /*cb=*/nullptr, /*allow_exceptions=*/false);
    if (doc.is_discarded() || !doc.is_object() ||
        !doc.contains("schema_name") || !doc["schema_name"].is_string() ||
        !doc.contains("type_name") || !doc["type_name"].is_string() ||
        !doc.contains("fields") || !doc["fields"].is_array()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: corrupt JSON composite type metadata for type_id " +
              std::to_string(expected_type_id));
    }

    auto tid = ReadJsonUintField<uint32_t>(
        doc, "type_id", 1u, std::numeric_limits<uint32_t>::max());
    if (!tid.ok()) {
      return tid.status();
    }
    if (tid.value() != expected_type_id) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: type_id mismatch between cf_meta key and JSON payload");
    }

    CompositeTypeEntry entry;
    entry.type_id = tid.value();
    entry.schema_name = doc["schema_name"].get<std::string>();
    entry.type_name = doc["type_name"].get<std::string>();
    if (entry.schema_name.empty() || entry.type_name.empty() ||
        doc["fields"].empty()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: persisted composite type has empty name or zero fields");
    }

    entry.fields.reserve(doc["fields"].size());
    std::unordered_set<std::string> seen_fields;
    for (const auto& f_json : doc["fields"]) {
      if (!f_json.is_object() || !f_json.contains("name") ||
          !f_json["name"].is_string()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: malformed field in JSON composite type metadata");
      }
      auto f_type = ReadLogicalTypeJsonFields(f_json);
      if (!f_type.ok()) {
        return f_type.status();
      }
      std::string fname = f_json["name"].get<std::string>();
      if (fname.empty() || !seen_fields.insert(fname).second) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: empty or duplicate field in persisted composite type");
      }
      entry.fields.push_back(
          StructField{std::move(fname), std::move(f_type).value()});
    }
    return entry;
  } catch (const nlohmann::json::exception& e) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Catalog: composite type JSON parse failure: ") + e.what());
  } catch (const std::exception& e) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Catalog: unexpected error parsing composite type JSON: ") +
            e.what());
  }
}

}  // namespace rocksql::catalog_detail
