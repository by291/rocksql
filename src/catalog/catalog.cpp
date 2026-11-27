// =============================================================================
// catalog/catalog.cpp — Persistent JSON Catalog & Chunked Sequence Allocator
// =============================================================================

#include "catalog/catalog.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <exception>
#include <limits>
#include <span>
#include <unordered_set>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>
#include <rocksdb/iterator.h>
#include <rocksdb/options.h>
#include <rocksdb/slice.h>
#include <rocksdb/write_batch.h>

#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn_iterator.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

std::string_view NormalizeSchema(std::string_view schema) noexcept {
  return schema.empty() ? std::string_view{Catalog::kDefaultSchema} : schema;
}

std::string TableMetaKey(uint32_t table_id) {
  return std::string(Catalog::kTableKeyPrefix) + std::to_string(table_id);
}

std::string RowIdSeqMetaKey(uint32_t table_id) {
  return std::string(Catalog::kRowIdSeqKeyPrefix) + std::to_string(table_id);
}

std::string StatsMetaKey(uint32_t table_id) {
  return std::string(Catalog::kStatsKeyPrefix) + std::to_string(table_id);
}

// Strictly parses an entire string_view as an unsigned 64-bit decimal integer
// without throwing exceptions or accepting trailing garbage / leading signs.
bool ParseExactUint64(std::string_view sv, uint64_t* out) noexcept {
  if (sv.empty() || out == nullptr) {
    return false;
  }
  uint64_t value = 0;
  const char* begin = sv.data();
  const char* end = begin + sv.size();
  const auto [ptr, ec] = std::from_chars(begin, end, value);
  if (ec != std::errc{} || ptr != end) {
    return false;
  }
  *out = value;
  return true;
}

// Strictly parses an entire string_view as a non-negative `int64_t`.
bool ParseNonNegativeInt64(std::string_view sv, int64_t* out) noexcept {
  uint64_t raw = 0;
  if (!ParseExactUint64(sv, &raw) ||
      raw > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    return false;
  }
  *out = static_cast<int64_t>(raw);
  return true;
}

bool IsValidColumnStorageType(LogicalType type) noexcept {
  switch (type.id) {
    case TypeId::BOOLEAN:
    case TypeId::INT4:
    case TypeId::INT8:
    case TypeId::FLOAT8:
    case TypeId::TEXT:
    case TypeId::DATE:
    case TypeId::TIMESTAMP:
      return true;
    case TypeId::NUMERIC:
      return LogicalType::IsValidNumericSpec(type.precision, type.scale);
    case TypeId::INVALID:
    case TypeId::SQL_NULL:
      return false;
  }
  return false;
}

std::string_view CatalogTypeString(TypeId id) noexcept {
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
  return Status::Error(
      SqlState::INTERNAL_ERROR,
      "Catalog: unsupported or corrupt column type '" + std::string(s) + "'");
}

// Returns true iff `col_idx` refers to the synthesized hidden `_rowid` column.
bool IsHiddenRowIdColumn(const TableCatalogEntry& table,
                         uint32_t col_idx) noexcept {
  return table.has_hidden_rowid && col_idx < table.columns.size() &&
         table.columns[col_idx].name == Catalog::kHiddenRowIdColumnName;
}

// Validates index key column indices against `table` (bounds, hidden `_rowid`
// exclusion, and duplicate-column rejection).
Status ValidateIndexKeyColumns(const TableCatalogEntry& table,
                               std::string_view index_name,
                               const std::vector<IndexColumnDef>& key_columns) {
  if (key_columns.empty()) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "index \"" + std::string(index_name) +
            "\" must specify at least one column");
  }

  std::unordered_set<uint32_t> seen_cols;
  seen_cols.reserve(key_columns.size());

  for (const IndexColumnDef& kc : key_columns) {
    if (kc.col_idx >= table.columns.size() ||
        IsHiddenRowIdColumn(table, kc.col_idx)) {
      return Status::Error(
          SqlState::UNDEFINED_COLUMN,
          "index \"" + std::string(index_name) +
              "\" references invalid or hidden column index " +
              std::to_string(kc.col_idx));
    }
    if (!seen_cols.insert(kc.col_idx).second) {
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "index \"" + std::string(index_name) +
              "\" contains duplicate column \"" +
              table.columns[kc.col_idx].name + "\"");
    }
  }

  return Status::Ok();
}

// Serializes `entry` (including attached `indexes`) to compact JSON for
// `cf_meta["table:<id>"]`. Catches any `nlohmann::json::exception` so raw
// exceptions never cross the catalog module boundary.
Result<std::string> SerializeTableJson(const TableCatalogEntry& entry) {
  try {
    nlohmann::json cols = nlohmann::json::array();
    for (const ColumnDef& col : entry.columns) {
      nlohmann::json col_obj = {
          {"col_id", col.col_id},
          {"name", col.name},
          {"type", CatalogTypeString(col.type.id)},
          {"nullable", col.nullable},
      };
      if (col.type.id == TypeId::NUMERIC) {
        col_obj["precision"] = col.type.precision;
        col_obj["scale"] = col.type.scale;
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
      indexes.push_back({
          {"index_id", idx.index_id},
          {"table_id", idx.table_id},
          {"schema_name", idx.schema_name},
          {"index_name", idx.index_name},
          {"is_unique", idx.is_unique},
          {"key_columns", std::move(key_cols)},
      });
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
    return doc.dump();
  } catch (const nlohmann::json::exception& e) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Catalog: JSON serialization failed: ") + e.what());
  }
}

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
Result<IndexCatalogEntry> DeserializeIndexJson(
    const nlohmann::json& idx_json, const TableCatalogEntry& table) {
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

  return idx;
}

// Parses and validates a `TableCatalogEntry` JSON document loaded from
// `cf_meta`. Backward-compatible with Milestone 1 JSON payloads where the
// `"indexes"` field is absent (treated as an empty vector). Never throws
// `nlohmann::json` exceptions.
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

      auto col_type =
          TypeFromCatalogString(col_json["type"].get<std::string>());
      if (!col_type.ok()) {
        return col_type.status();
      }

      // Backward-compatible optional precision/scale fields (default 0 for
      // M1/M2 JSON payloads; NUMERIC requires 1 <= precision <= 38, scale <= precision).
      uint8_t precision = 0;
      uint8_t scale = 0;
      if (col_json.contains("precision")) {
        auto p_res = ReadJsonUintField<uint8_t>(col_json, "precision", 0u, 255u);
        if (!p_res.ok()) {
          return p_res.status();
        }
        precision = p_res.value();
      }
      if (col_json.contains("scale")) {
        auto s_res = ReadJsonUintField<uint8_t>(col_json, "scale", 0u, 255u);
        if (!s_res.ok()) {
          return s_res.status();
        }
        scale = s_res.value();
      }

      LogicalType resolved_type = col_type.value();
      if (resolved_type.id == TypeId::NUMERIC) {
        if (!LogicalType::IsValidNumericSpec(precision, scale)) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: invalid NUMERIC precision/scale in JSON table metadata");
        }
        resolved_type.precision = precision;
        resolved_type.scale = scale;
      }

      ColumnDef col{
          col_id.value(),
          col_json["name"].get<std::string>(),
          resolved_type,
          col_json["nullable"].get<bool>(),
      };
      if (col.name.empty()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Catalog: persisted column has empty name");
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

    // M1 table JSONs omit `"indexes"` completely; treat missing `"indexes"` as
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
  if ((*val)->Type().id != col.type.id) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: " + std::string(field_name) + " type mismatch for column '" +
            col.name + "'");
  }
  return Status::Ok();
}

// Validates `stats` against `table`'s column definitions and normalizes any
// SQL-NULL `Value` wrappers inside `min_val`/`max_val` to `std::nullopt` so
// in-memory `TableStats` and JSON persistence stay identical.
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

    normalized.column_stats.push_back(std::move(clean_cs));
  }

  *out_normalized = std::move(normalized);
  return Status::Ok();
}

// Encodes an optional stat boundary (`min_val` / `max_val`) as JSON `null` when
// absent, or as its PostgreSQL text literal (`Value::ToPgText()`). Storing JSON
// `null` vs string cleanly distinguishes SQL NULL from literal TEXT `"NULL"`
// or `""`, while preserving exact `NUMERIC(p, s)` and `FLOAT8` `NaN` values.
nlohmann::json SerializeStatOptionalValue(const std::optional<Value>& val) {
  if (!val.has_value() || val->IsNull()) {
    return nullptr;
  }
  return val->ToPgText();
}

// Serializes `stats` to compact JSON for `cf_meta["stats:<table_id>"]`.
// Catches any `nlohmann::json::exception` so raw exceptions never escape.
Result<std::string> SerializeTableStatsJson(const TableStats& stats) {
  try {
    nlohmann::json cols_json = nlohmann::json::array();
    for (const ColumnStats& cs : stats.column_stats) {
      cols_json.push_back({
          {"col_id", cs.col_id},
          {"null_frac", cs.null_frac},
          {"ndv", cs.ndv},
          {"min_val", SerializeStatOptionalValue(cs.min_val)},
          {"max_val", SerializeStatOptionalValue(cs.max_val)},
      });
    }

    nlohmann::json doc = {
        {"table_id", stats.table_id},
        {"row_count", stats.row_count},
        {"column_stats", std::move(cols_json)},
    };
    return doc.dump();
  } catch (const nlohmann::json::exception& e) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Catalog: stats JSON serialization failed: ") + e.what());
  }
}

// Re-parses a persisted `min_val` / `max_val` JSON field using `col.type`
// (preserving parameterized `NUMERIC(precision, scale)` metadata).
Result<std::optional<Value>> DeserializeStatOptionalValue(
    const nlohmann::json& obj, const char* field, const ColumnDef& col) {
  const auto it = obj.find(field);
  if (it == obj.end() || it->is_null()) {
    return std::optional<Value>{std::nullopt};
  }
  if (!it->is_string()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Catalog: persisted stat field '") + field +
            "' must be string or null");
  }

  auto parsed = Value::ParseFromText(col.type, it->get<std::string>());
  if (!parsed.ok()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: corrupt stat value in '" + std::string(field) +
            "' for column '" + col.name + "': " + parsed.status().message());
  }
  return std::optional<Value>{std::move(parsed).value()};
}

// Parses and validates a `TableStats` JSON payload loaded from `cf_meta` after
// `table` (including column `LogicalType`s) has already been loaded. Never
// throws `nlohmann::json` exceptions.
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

      stats.column_stats.push_back(ColumnStats{
          col_id.value(),
          null_frac,
          ndv.value(),
          std::move(min_val).value(),
          std::move(max_val).value(),
      });
    }

    return stats;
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

// Validates `req` and constructs the normalized `TableCatalogEntry` (with
// `table_id = 0` until assigned under `cache_mu_`).
Status BuildValidatedTableEntry(const CreateTableRequest& req,
                                TableCatalogEntry* out_entry) {
  if (req.table_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "table name cannot be empty");
  }
  if (req.columns.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "table \"" + req.table_name +
                             "\" must have at least one column");
  }

  TableCatalogEntry entry;
  entry.schema_name = std::string(NormalizeSchema(req.schema_name));
  entry.table_name = req.table_name;
  entry.schema_version = 1;
  entry.columns.reserve(req.columns.size() +
                        (req.pk_column_names.empty() ? 1u : 0u));

  // Validate column definitions, assign deterministic sequential `col_id`s,
  // and build a name -> 0-based index lookup map for PK resolution.
  std::unordered_map<std::string_view, uint32_t> col_index_by_name;
  col_index_by_name.reserve(req.columns.size());

  for (size_t i = 0; i < req.columns.size(); ++i) {
    const ColumnDef& src = req.columns[i];
    if (src.name.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "column name cannot be empty");
    }
    if (!IsValidColumnStorageType(src.type)) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "column \"" + src.name + "\" has unsupported type");
    }
    if (req.pk_column_names.empty() &&
        src.name == Catalog::kHiddenRowIdColumnName) {
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "column name \"_rowid\" conflicts with internal row identifier");
    }

    const uint32_t col_idx = static_cast<uint32_t>(i);
    entry.columns.push_back(ColumnDef{
        col_idx,
        src.name,
        src.type,
        src.nullable,
    });

    const auto [it, inserted] =
        col_index_by_name.emplace(entry.columns.back().name, col_idx);
    if (!inserted) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "column \"" + src.name +
                               "\" specified more than once");
    }
  }

  if (req.pk_column_names.empty()) {
    // Tables without an explicit PRIMARY KEY receive a hidden `_rowid` column
    // (`INT8 NOT NULL`) appended at the end so every table maps uniformly to
    // PK-keyed `KeyCodec` storage.
    const uint32_t rowid_idx = static_cast<uint32_t>(entry.columns.size());
    entry.columns.push_back(ColumnDef{
        rowid_idx,
        Catalog::kHiddenRowIdColumnName,
        LogicalType{TypeId::INT8},
        /*nullable=*/false,
    });
    entry.has_hidden_rowid = true;
    entry.pk_col_indices.push_back(rowid_idx);
  } else {
    entry.has_hidden_rowid = false;
    entry.pk_col_indices.reserve(req.pk_column_names.size());
    std::unordered_set<uint32_t> seen_pk_cols;

    for (const std::string& pk_name : req.pk_column_names) {
      const auto col_it = col_index_by_name.find(pk_name);
      if (col_it == col_index_by_name.end()) {
        return Status::Error(SqlState::UNDEFINED_COLUMN,
                             "column \"" + pk_name +
                                 "\" named in key does not exist");
      }

      const uint32_t pk_idx = col_it->second;
      if (!seen_pk_cols.insert(pk_idx).second) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "column \"" + pk_name +
                "\" appears twice in primary key constraint");
      }

      // PostgreSQL semantics: every PRIMARY KEY column is implicitly NOT NULL.
      entry.columns[pk_idx].nullable = false;
      entry.pk_col_indices.push_back(pk_idx);
    }
  }

  *out_entry = std::move(entry);
  return Status::Ok();
}

}  // namespace

Catalog::Catalog(RocksEngine* engine, bool sync_wal) noexcept
    : engine_(engine), sync_wal_(sync_wal) {}

Result<std::unique_ptr<Catalog>> Catalog::Load(RocksEngine* engine,
                                               bool sync_wal) {
  if (engine == nullptr || engine->db() == nullptr ||
      engine->cf_meta() == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog::Load called with invalid RocksEngine");
  }

  std::unique_ptr<Catalog> catalog(new Catalog(engine, sync_wal));

  std::unique_ptr<rocksdb::Iterator> meta_iter(
      engine->db()->NewIterator(rocksdb::ReadOptions(), engine->cf_meta()));
  if (!meta_iter) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog::Load failed to create cf_meta iterator");
  }

  // 1. Load every persisted table JSON entry under prefix `"table:"` and
  // index all attached secondary/unique indexes into `indexes_by_name_`.
  uint64_t max_table_id = 0;
  uint64_t max_index_id = 0;
  std::unordered_set<uint32_t> seen_index_ids;

  const std::string_view table_prefix(kTableKeyPrefix);
  for (meta_iter->Seek(rocksdb::Slice(table_prefix.data(), table_prefix.size()));
       meta_iter->Valid(); meta_iter->Next()) {
    const rocksdb::Slice key_slice = meta_iter->key();
    const std::string_view key(key_slice.data(), key_slice.size());
    if (!key.starts_with(table_prefix)) {
      break;
    }

    uint64_t parsed_id = 0;
    const std::string_view id_suffix = key.substr(table_prefix.size());
    if (!ParseExactUint64(id_suffix, &parsed_id) || parsed_id == 0 ||
        parsed_id > std::numeric_limits<uint32_t>::max()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog::Load encountered invalid table key '" + std::string(key) +
              "'");
    }

    const uint32_t table_id = static_cast<uint32_t>(parsed_id);
    const rocksdb::Slice val_slice = meta_iter->value();
    const std::string_view val(val_slice.data(), val_slice.size());
    auto parsed_entry = DeserializeTableJson(val, table_id);
    if (!parsed_entry.ok()) {
      return parsed_entry.status();
    }

    auto entry_ptr =
        std::make_shared<const TableCatalogEntry>(std::move(parsed_entry).value());

    for (const IndexCatalogEntry& idx : entry_ptr->indexes) {
      if (!seen_index_ids.insert(idx.index_id).second) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog::Load detected duplicate index_id " +
                std::to_string(idx.index_id));
      }
      const SchemaObjectKey idx_name_key{idx.schema_name, idx.index_name};
      if (!catalog->indexes_by_name_
               .emplace(idx_name_key, IndexLocation{table_id, idx.index_id})
               .second) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog::Load detected duplicate index name '" + idx.schema_name +
                "." + idx.index_name + "'");
      }
      max_index_id = std::max<uint64_t>(max_index_id, idx.index_id);
    }

    const SchemaObjectKey name_key{entry_ptr->schema_name,
                                   entry_ptr->table_name};
    if (!catalog->tables_by_name_.emplace(name_key, entry_ptr).second) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog::Load detected duplicate relation name '" +
              entry_ptr->schema_name + "." + entry_ptr->table_name + "'");
    }
    if (!catalog->tables_by_id_.emplace(table_id, std::move(entry_ptr)).second) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog::Load detected duplicate table_id " +
              std::to_string(table_id));
    }

    max_table_id = std::max<uint64_t>(max_table_id, table_id);
  }
  if (!meta_iter->status().ok()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::Load failed scanning table metadata: " +
            meta_iter->status().ToString());
  }

  // 2. Recover `seq:next_table_id`, ensuring it stays strictly above every
  // already-persisted `table_id` even if metadata was written partially.
  uint64_t next_id = max_table_id + 1;
  auto next_tid_meta = engine->GetMeta(kNextTableIdKey);
  if (!next_tid_meta.ok()) {
    return next_tid_meta.status();
  }
  if (next_tid_meta.value().has_value()) {
    uint64_t persisted_next = 0;
    if (!ParseExactUint64(*next_tid_meta.value(), &persisted_next) ||
        persisted_next == 0) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog::Load encountered corrupt seq:next_table_id value");
    }
    next_id = std::max(next_id, persisted_next);
  }
  if (next_id > std::numeric_limits<uint32_t>::max()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog::Load: next_table_id exceeds uint32_t");
  }
  catalog->next_table_id_ = static_cast<uint32_t>(next_id);

  // 3. Recover `seq:next_index_id` as `max(max_loaded_index_id + 1,
  // persisted_next_index_id)` so dropped index IDs are never reused across
  // restarts.
  uint64_t next_idx_id = max_index_id + 1;
  auto next_iid_meta = engine->GetMeta(kNextIndexIdKey);
  if (!next_iid_meta.ok()) {
    return next_iid_meta.status();
  }
  if (next_iid_meta.value().has_value()) {
    uint64_t persisted_next_idx = 0;
    if (!ParseExactUint64(*next_iid_meta.value(), &persisted_next_idx) ||
        persisted_next_idx == 0) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog::Load encountered corrupt seq:next_index_id value");
    }
    next_idx_id = std::max(next_idx_id, persisted_next_idx);
  }
  if (next_idx_id > std::numeric_limits<uint32_t>::max()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog::Load: next_index_id exceeds uint32_t");
  }
  catalog->next_index_id_ = static_cast<uint32_t>(next_idx_id);

  // 4. Recover per-table `_rowid` high-water marks under `"seq:rowid:"`.
  // On recovery, `next_id` starts at `persisted_hwm + 1` so previously issued
  // (or crashed in-flight) IDs inside the last 64-ID chunk are never reused.
  const std::string_view rowid_prefix(kRowIdSeqKeyPrefix);
  for (meta_iter->Seek(rocksdb::Slice(rowid_prefix.data(), rowid_prefix.size()));
       meta_iter->Valid(); meta_iter->Next()) {
    const rocksdb::Slice key_slice = meta_iter->key();
    const std::string_view key(key_slice.data(), key_slice.size());
    if (!key.starts_with(rowid_prefix)) {
      break;
    }

    uint64_t parsed_tid = 0;
    if (!ParseExactUint64(key.substr(rowid_prefix.size()), &parsed_tid) ||
        parsed_tid == 0 ||
        parsed_tid > std::numeric_limits<uint32_t>::max()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog::Load encountered invalid rowid sequence key '" +
              std::string(key) + "'");
    }

    const uint32_t tid = static_cast<uint32_t>(parsed_tid);
    if (catalog->tables_by_id_.find(tid) == catalog->tables_by_id_.end()) {
      continue;
    }

    const rocksdb::Slice val_slice = meta_iter->value();
    int64_t hwm = 0;
    if (!ParseNonNegativeInt64(
            std::string_view(val_slice.data(), val_slice.size()), &hwm)) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog::Load encountered corrupt rowid sequence value for table " +
              std::to_string(tid));
    }

    const int64_t resume_next =
        (hwm == std::numeric_limits<int64_t>::max()) ? hwm : (hwm + 1);
    catalog->rowid_seqs_.emplace(tid, RowIdSequence{resume_next, hwm});
  }
  if (!meta_iter->status().ok()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::Load failed scanning rowid sequences: " +
            meta_iter->status().ToString());
  }

  // 5. Load persisted optimizer statistics under `"stats:"` AFTER all table
  // schemas (including `NUMERIC(p, s)` column types) are populated in
  // `tables_by_id_`. Orphaned stats for deleted/non-existent tables are
  // ignored safely.
  const std::string_view stats_prefix(kStatsKeyPrefix);
  for (meta_iter->Seek(rocksdb::Slice(stats_prefix.data(), stats_prefix.size()));
       meta_iter->Valid(); meta_iter->Next()) {
    const rocksdb::Slice key_slice = meta_iter->key();
    const std::string_view key(key_slice.data(), key_slice.size());
    if (!key.starts_with(stats_prefix)) {
      break;
    }

    uint64_t parsed_tid = 0;
    if (!ParseExactUint64(key.substr(stats_prefix.size()), &parsed_tid) ||
        parsed_tid == 0 ||
        parsed_tid > std::numeric_limits<uint32_t>::max()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog::Load encountered invalid stats key '" + std::string(key) +
              "'");
    }

    const uint32_t tid = static_cast<uint32_t>(parsed_tid);
    const auto tbl_it = catalog->tables_by_id_.find(tid);
    if (tbl_it == catalog->tables_by_id_.end()) {
      continue;
    }

    const rocksdb::Slice val_slice = meta_iter->value();
    const std::string_view val(val_slice.data(), val_slice.size());
    auto parsed_stats = DeserializeTableStatsJson(val, *tbl_it->second);
    if (!parsed_stats.ok()) {
      return parsed_stats.status();
    }

    if (!catalog->stats_by_table_id_
             .emplace(tid, std::move(parsed_stats).value())
             .second) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog::Load detected duplicate stats for table_id " +
              std::to_string(tid));
    }
  }
  if (!meta_iter->status().ok()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::Load failed scanning table stats: " +
            meta_iter->status().ToString());
  }

  return catalog;
}

Result<std::shared_ptr<const TableCatalogEntry>> Catalog::CreateTable(
    const CreateTableRequest& req) {
  if (engine_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog::CreateTable called with null RocksEngine");
  }

  // Validate column list, types, and primary key resolution before taking locks.
  TableCatalogEntry new_entry;
  if (Status st = BuildValidatedTableEntry(req, &new_entry); !st.ok()) {
    return st;
  }

  std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);

  const SchemaObjectView lookup_key{new_entry.schema_name,
                                    new_entry.table_name};
  if (const auto existing_it = tables_by_name_.find(lookup_key);
      existing_it != tables_by_name_.end()) {
    if (req.if_not_exists) {
      return existing_it->second;
    }
    return Status::Error(
        SqlState::DUPLICATE_TABLE,
        "relation \"" + new_entry.table_name + "\" already exists");
  }

  if (next_table_id_ == std::numeric_limits<uint32_t>::max()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog::CreateTable exhausted uint32_t table IDs");
  }

  const uint32_t assigned_id = next_table_id_;
  new_entry.table_id = assigned_id;

  auto serialized = SerializeTableJson(new_entry);
  if (!serialized.ok()) {
    return serialized.status();
  }

  // Persist both the new table definition and the incremented `next_table_id`
  // atomically in `cf_meta` BEFORE publishing to the in-memory cache.
  rocksdb::WriteBatch batch;
  batch.Put(engine_->cf_meta(), TableMetaKey(assigned_id), serialized.value());
  batch.Put(engine_->cf_meta(), kNextTableIdKey,
            std::to_string(static_cast<uint64_t>(assigned_id) + 1));

  if (Status st = engine_->WriteBatch(&batch, sync_wal_); !st.ok()) {
    return st;
  }

  next_table_id_ = assigned_id + 1;
  auto entry_ptr =
      std::make_shared<const TableCatalogEntry>(std::move(new_entry));
  const SchemaObjectKey map_key{entry_ptr->schema_name, entry_ptr->table_name};
  tables_by_name_.emplace(map_key, entry_ptr);
  tables_by_id_.emplace(assigned_id, entry_ptr);

  return entry_ptr;
}

Status Catalog::DropTable(std::string_view schema, std::string_view name,
                          bool if_exists) {
  if (engine_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog::DropTable called with null RocksEngine");
  }

  const std::string_view norm_schema = NormalizeSchema(schema);
  std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);

  const auto it = tables_by_name_.find(SchemaObjectView{norm_schema, name});
  if (it == tables_by_name_.end()) {
    if (if_exists) {
      return Status::Ok();
    }
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "table \"" + std::string(name) + "\" does not exist");
  }

  const std::shared_ptr<const TableCatalogEntry> entry = it->second;
  const std::string data_prefix = KeyCodec::EncodeTablePrefix(entry->table_id);
  const std::string data_upper = KeyCodec::PrefixUpperBound(data_prefix);
  if (data_upper.empty()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::DropTable failed to compute finite prefix upper bound");
  }

  // Atomically wipe the table's primary `cf_data` MVCC key range, every
  // secondary/unique index key range belonging to the table, and its `cf_meta`
  // schema and `_rowid` sequence entries in one WAL WriteBatch. Because
  // `Session` holds `schema_lock_` exclusively during DDL, no active
  // transaction can be reading or writing this table's key ranges.
  rocksdb::WriteBatch batch;
  batch.DeleteRange(engine_->cf_data(), data_prefix, data_upper);

  for (const IndexCatalogEntry& idx : entry->indexes) {
    const std::string idx_prefix =
        KeyCodec::EncodeIndexPrefix(entry->table_id, idx.index_id);
    const std::string idx_upper = KeyCodec::PrefixUpperBound(idx_prefix);
    if (idx_upper.empty()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog::DropTable failed to compute index prefix upper bound");
    }
    batch.DeleteRange(engine_->cf_data(), idx_prefix, idx_upper);
  }

  batch.Delete(engine_->cf_meta(), TableMetaKey(entry->table_id));
  batch.Delete(engine_->cf_meta(), RowIdSeqMetaKey(entry->table_id));
  batch.Delete(engine_->cf_meta(), StatsMetaKey(entry->table_id));

  if (Status st = engine_->WriteBatch(&batch, sync_wal_); !st.ok()) {
    return st;
  }

  // Update in-memory structures only after the RocksDB batch commits cleanly.
  // Lock order: `cache_mu_` (held) -> `seq_mu_`.
  for (const IndexCatalogEntry& idx : entry->indexes) {
    const auto idx_it = indexes_by_name_.find(
        SchemaObjectView{idx.schema_name, idx.index_name});
    if (idx_it != indexes_by_name_.end()) {
      indexes_by_name_.erase(idx_it);
    }
  }
  tables_by_name_.erase(it);
  tables_by_id_.erase(entry->table_id);
  stats_by_table_id_.erase(entry->table_id);
  {
    std::lock_guard<std::mutex> seq_lock(seq_mu_);
    rowid_seqs_.erase(entry->table_id);
  }

  return Status::Ok();
}

Result<IndexCatalogEntry> Catalog::CreateIndex(const CreateIndexRequest& req,
                                               TxnManager* txn_mgr) {
  if (engine_ == nullptr || txn_mgr == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::CreateIndex called with null RocksEngine or TxnManager");
  }
  if (!txn_mgr->init_status().ok()) {
    return txn_mgr->init_status();
  }
  if (req.index_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "index name cannot be empty");
  }
  if (req.table_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "table name cannot be empty");
  }
  if (req.key_columns.empty()) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "index \"" + req.index_name + "\" must specify at least one column");
  }

  const std::string_view norm_schema = NormalizeSchema(req.schema_name);

  // Strict lock hierarchy: `schema_lock_` (held by Session) -> `cache_mu_` ->
  // `TxnManager::commit_mutex_` (acquired inside `CommitExternalBatch`).
  std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);

  const auto tbl_it =
      tables_by_name_.find(SchemaObjectView{norm_schema, req.table_name});
  if (tbl_it == tables_by_name_.end()) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "relation \"" + std::string(norm_schema) + "." + req.table_name +
            "\" does not exist");
  }
  const std::shared_ptr<const TableCatalogEntry> old_table_ptr = tbl_it->second;
  const TableCatalogEntry& old_table = *old_table_ptr;
  const uint32_t table_id = old_table.table_id;

  // Index names are unique within a schema. When `if_not_exists` is set and an
  // index with that name already exists in the schema, return the existing
  // `IndexCatalogEntry` cleanly without modifying storage or sequences.
  if (const auto idx_it = indexes_by_name_.find(
          SchemaObjectView{norm_schema, req.index_name});
      idx_it != indexes_by_name_.end()) {
    if (req.if_not_exists) {
      const auto owner_it = tables_by_id_.find(idx_it->second.table_id);
      if (owner_it != tables_by_id_.end()) {
        for (const IndexCatalogEntry& existing : owner_it->second->indexes) {
          if (existing.index_id == idx_it->second.index_id) {
            return existing;
          }
        }
      }
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog::CreateIndex inconsistent indexes_by_name_ entry");
    }

    return Status::Error(
        SqlState::DUPLICATE_OBJECT,
        "relation \"" + req.index_name + "\" already exists");
  }

  if (Status st =
          ValidateIndexKeyColumns(old_table, req.index_name, req.key_columns);
      !st.ok()) {
    return st;
  }

  if (next_index_id_ == std::numeric_limits<uint32_t>::max()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog::CreateIndex exhausted uint32_t index IDs");
  }

  const uint32_t assigned_index_id = next_index_id_;
  IndexCatalogEntry new_index{
      assigned_index_id,
      old_table.table_id,
      old_table.schema_name,
      req.index_name,
      req.is_unique,
      req.key_columns,
  };

  TableCatalogEntry updated_table = old_table;
  updated_table.indexes.push_back(new_index);
  auto serialized_json = SerializeTableJson(updated_table);
  if (!serialized_json.ok()) {
    return serialized_json.status();
  }

  // Prepare column projection and ordering descriptors for the backfill scan.
  std::vector<LogicalType> full_schema;
  full_schema.reserve(old_table.columns.size());
  for (const ColumnDef& col : old_table.columns) {
    full_schema.push_back(col.type);
  }

  const size_t idx_col_count = req.key_columns.size();
  const size_t pk_col_count = old_table.pk_col_indices.size();
  std::vector<uint32_t> projected_cols;
  projected_cols.reserve(idx_col_count + pk_col_count);

  std::vector<bool> is_desc;
  is_desc.reserve(idx_col_count);
  for (const IndexColumnDef& kc : req.key_columns) {
    projected_cols.push_back(kc.col_idx);
    is_desc.push_back(kc.is_desc);
  }
  for (uint32_t pk_idx : old_table.pk_col_indices) {
    projected_cols.push_back(pk_idx);
  }

  // Scan all live committed rows of `old_table` at `CurrentTimestamp()` using
  // a read-only `TxnIterator` backed by an empty write set (avoiding active
  // transaction registry churn while honoring all MVCC tombstones/versions).
  const std::string table_prefix =
      KeyCodec::EncodeTablePrefix(old_table.table_id);
  const std::string table_upper = KeyCodec::PrefixUpperBound(table_prefix);
  if (table_upper.empty()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::CreateIndex failed to compute table prefix upper bound");
  }

  struct BackfillEntry {
    std::string logical_key;
    std::string encoded_value;
  };
  std::vector<BackfillEntry> backfill_entries;
  std::unordered_set<std::string> seen_unique_keys;

  const std::map<std::string, WriteEntry> empty_write_set;
  const uint64_t read_ts = txn_mgr->CurrentTimestamp();
  TxnIterator iter(engine_, empty_write_set, read_ts, table_prefix,
                   table_upper);

  for (; iter.Valid(); iter.Next()) {
    auto decoded = RowCodec::DecodeRow(iter.Value(), full_schema, projected_cols);
    if (!decoded.ok()) {
      return decoded.status();
    }

    const std::vector<Value>& vals = decoded.value();
    const std::span<const Value> idx_vals(vals.data(), idx_col_count);
    const std::span<const Value> pk_vals(vals.data() + idx_col_count,
                                         pk_col_count);

    if (req.is_unique) {
      // PostgreSQL UNIQUE semantics: multiple rows containing at least one
      // NULL in the indexed columns are distinct (`has_null == true` includes
      // the PK suffix in the key so they do not collide). Rows where every
      // indexed column is non-NULL omit the PK from the logical key and must
      // be unique across the table (`23505` if duplicated).
      bool has_null = false;
      std::string idx_key = KeyCodec::EncodeUniqueIndexKey(
          old_table.table_id, assigned_index_id, idx_vals, is_desc, pk_vals,
          &has_null);
      if (!has_null && !seen_unique_keys.insert(idx_key).second) {
        return Status::Error(
            SqlState::UNIQUE_VIOLATION,
            "could not create unique index \"" + req.index_name +
                "\": duplicate key value violates unique constraint");
      }

      std::string idx_val =
          KeyCodec::EncodeIndexValue(/*is_unique_non_null=*/!has_null, pk_vals);
      backfill_entries.push_back(
          BackfillEntry{std::move(idx_key), std::move(idx_val)});
    } else {
      std::string idx_key = KeyCodec::EncodeNonUniqueIndexKey(
          old_table.table_id, assigned_index_id, idx_vals, is_desc, pk_vals);
      std::string idx_val =
          KeyCodec::EncodeIndexValue(/*is_unique_non_null=*/false, pk_vals);
      backfill_entries.push_back(
          BackfillEntry{std::move(idx_key), std::move(idx_val)});
    }
  }
  if (!iter.status().ok()) {
    return iter.status();
  }

  // Atomically commit every backfilled MVCC index entry in `cf_data`, the
  // updated `"table:<table_id>"` JSON and `"seq:next_index_id"` in `cf_meta`,
  // and `"meta:last_commit_ts"` under `TxnManager::commit_mutex_`. If anything
  // fails, neither storage nor `global_ts_` nor the in-memory cache changes.
  const std::string table_meta_key = TableMetaKey(old_table.table_id);
  const std::string next_idx_id_str =
      std::to_string(static_cast<uint64_t>(assigned_index_id) + 1);

  Status commit_st = txn_mgr->CommitExternalBatch(
      [&](uint64_t commit_ts, rocksdb::WriteBatch* batch) -> Status {
        for (const BackfillEntry& entry : backfill_entries) {
          batch->Put(engine_->cf_data(),
                     KeyCodec::EncodeMvccKey(entry.logical_key, commit_ts),
                     entry.encoded_value);
        }
        batch->Put(engine_->cf_meta(), table_meta_key, serialized_json.value());
        batch->Put(engine_->cf_meta(), kNextIndexIdKey, next_idx_id_str);
        return Status::Ok();
      });
  if (!commit_st.ok()) {
    return commit_st;
  }

  // Publish metadata into in-memory maps ONLY after atomic RocksDB commit.
  next_index_id_ = assigned_index_id + 1;
  auto updated_ptr =
      std::make_shared<const TableCatalogEntry>(std::move(updated_table));
  const SchemaObjectKey tbl_key{updated_ptr->schema_name,
                                updated_ptr->table_name};
  const SchemaObjectKey idx_key{new_index.schema_name, new_index.index_name};

  tables_by_name_[tbl_key] = updated_ptr;
  tables_by_id_[table_id] = std::move(updated_ptr);
  indexes_by_name_.emplace(idx_key,
                           IndexLocation{table_id, assigned_index_id});

  return new_index;
}

Status Catalog::DropIndex(std::string_view schema, std::string_view index_name,
                          bool if_exists) {
  if (engine_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog::DropIndex called with null RocksEngine");
  }

  const std::string_view norm_schema = NormalizeSchema(schema);
  std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);

  const auto idx_it =
      indexes_by_name_.find(SchemaObjectView{norm_schema, index_name});
  if (idx_it == indexes_by_name_.end()) {
    if (if_exists) {
      return Status::Ok();
    }
    return Status::Error(
        SqlState::UNDEFINED_OBJECT,
        "index \"" + std::string(index_name) + "\" does not exist");
  }

  const IndexLocation loc = idx_it->second;
  const auto tbl_it = tables_by_id_.find(loc.table_id);
  if (tbl_it == tables_by_id_.end()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::DropIndex missing owning table for index \"" +
            std::string(index_name) + "\"");
  }

  TableCatalogEntry updated_table = *tbl_it->second;
  const size_t removed = std::erase_if(
      updated_table.indexes, [&](const IndexCatalogEntry& entry) {
        return entry.index_id == loc.index_id;
      });
  if (removed != 1) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::DropIndex failed to locate index entry on owning table");
  }

  auto serialized = SerializeTableJson(updated_table);
  if (!serialized.ok()) {
    return serialized.status();
  }

  const std::string idx_prefix =
      KeyCodec::EncodeIndexPrefix(loc.table_id, loc.index_id);
  const std::string idx_upper = KeyCodec::PrefixUpperBound(idx_prefix);
  if (idx_upper.empty()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::DropIndex failed to compute finite prefix upper bound");
  }

  // Atomically delete the secondary index's `cf_data` MVCC range and persist
  // the updated table JSON in `cf_meta` in a single WriteBatch. Note that
  // `seq:next_index_id` is intentionally retained so dropped IDs never repeat.
  rocksdb::WriteBatch batch;
  batch.DeleteRange(engine_->cf_data(), idx_prefix, idx_upper);
  batch.Put(engine_->cf_meta(), TableMetaKey(loc.table_id), serialized.value());

  if (Status st = engine_->WriteBatch(&batch, sync_wal_); !st.ok()) {
    return st;
  }

  auto updated_ptr =
      std::make_shared<const TableCatalogEntry>(std::move(updated_table));
  const SchemaObjectKey tbl_key{updated_ptr->schema_name,
                                updated_ptr->table_name};
  tables_by_name_[tbl_key] = updated_ptr;
  tables_by_id_[loc.table_id] = std::move(updated_ptr);
  indexes_by_name_.erase(idx_it);

  return Status::Ok();
}

Result<std::shared_ptr<const TableCatalogEntry>> Catalog::GetTable(
    std::string_view schema, std::string_view name) const {
  const std::string_view norm_schema = NormalizeSchema(schema);
  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);

  const auto it = tables_by_name_.find(SchemaObjectView{norm_schema, name});
  if (it == tables_by_name_.end()) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "relation \"" + std::string(norm_schema) + "." + std::string(name) +
            "\" does not exist");
  }

  return it->second;
}

Result<std::shared_ptr<const TableCatalogEntry>> Catalog::GetTableById(
    uint32_t table_id) const {
  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);

  const auto it = tables_by_id_.find(table_id);
  if (it == tables_by_id_.end()) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "table with id " + std::to_string(table_id) + " does not exist");
  }

  return it->second;
}

std::vector<std::shared_ptr<const TableCatalogEntry>> Catalog::ListTables()
    const {
  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);

  std::vector<std::shared_ptr<const TableCatalogEntry>> tables;
  tables.reserve(tables_by_id_.size());
  for (const auto& [tid, entry] : tables_by_id_) {
    (void)tid;
    tables.push_back(entry);
  }

  // Sort deterministically by `table_id` ascending so bare `ANALYZE;`
  // processes tables in a reproducible order across restarts and platforms.
  std::sort(tables.begin(), tables.end(),
            [](const std::shared_ptr<const TableCatalogEntry>& a,
               const std::shared_ptr<const TableCatalogEntry>& b) {
              return a->table_id < b->table_id;
            });

  return tables;
}

Status Catalog::UpdateTableStats(const TableStats& stats) {
  if (engine_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::UpdateTableStats called with null RocksEngine");
  }

  // Hold `cache_mu_` uniquely across verification, RocksDB persistence, and
  // cache publication so concurrent `ANALYZE` runs serialize cleanly and
  // `DropTable` cannot interleave after the existence check.
  // Lock order: `schema_lock_` (held by Session) -> `cache_mu_`.
  std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);

  const auto tbl_it = tables_by_id_.find(stats.table_id);
  if (tbl_it == tables_by_id_.end()) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "table with id " + std::to_string(stats.table_id) + " does not exist");
  }

  TableStats normalized;
  if (Status st =
          ValidateAndNormalizeTableStats(stats, *tbl_it->second, &normalized);
      !st.ok()) {
    return st;
  }

  auto serialized = SerializeTableStatsJson(normalized);
  if (!serialized.ok()) {
    return serialized.status();
  }

  rocksdb::WriteBatch batch;
  batch.Put(engine_->cf_meta(), StatsMetaKey(normalized.table_id),
            serialized.value());
  if (Status st = engine_->WriteBatch(&batch, sync_wal_); !st.ok()) {
    return st;
  }

  stats_by_table_id_[normalized.table_id] = std::move(normalized);
  return Status::Ok();
}

std::optional<TableStats> Catalog::GetTableStats(uint32_t table_id) const {
  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);

  const auto it = stats_by_table_id_.find(table_id);
  if (it == stats_by_table_id_.end()) {
    return std::nullopt;
  }
  return it->second;
}

Result<IndexCatalogEntry> Catalog::GetIndex(std::string_view schema,
                                            std::string_view index_name) const {
  const std::string_view norm_schema = NormalizeSchema(schema);
  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);

  const auto idx_it =
      indexes_by_name_.find(SchemaObjectView{norm_schema, index_name});
  if (idx_it == indexes_by_name_.end()) {
    return Status::Error(
        SqlState::UNDEFINED_OBJECT,
        "index \"" + std::string(norm_schema) + "." + std::string(index_name) +
            "\" does not exist");
  }

  const auto tbl_it = tables_by_id_.find(idx_it->second.table_id);
  if (tbl_it == tables_by_id_.end()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::GetIndex missing owning table for index \"" +
            std::string(index_name) + "\"");
  }

  for (const IndexCatalogEntry& entry : tbl_it->second->indexes) {
    if (entry.index_id == idx_it->second.index_id) {
      return entry;
    }
  }

  return Status::Error(
      SqlState::INTERNAL_ERROR,
      "Catalog::GetIndex inconsistent indexes_by_name_ entry");
}

Result<int64_t> Catalog::AllocateRowId(uint32_t table_id) {
  if (engine_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog::AllocateRowId called with null RocksEngine");
  }

  // Lock order: `cache_mu_` (shared) -> `seq_mu_`.
  // Shared `cache_mu_` lets concurrent DML threads look up tables and allocate
  // `_rowid`s simultaneously without blocking each other on `cache_mu_`, while
  // preventing `DropTable` from racing against sequence persistence.
  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
  if (tables_by_id_.find(table_id) == tables_by_id_.end()) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "table with id " + std::to_string(table_id) + " does not exist");
  }

  std::lock_guard<std::mutex> seq_lock(seq_mu_);
  RowIdSequence& seq = rowid_seqs_[table_id];

  // When the in-memory chunk is exhausted (`next_id > persisted_hwm`), persist
  // the next 64-ID high-water mark to `cf_meta` BEFORE handing out `next_id`.
  // This guarantees crash/restart safety: any ID ever returned to a caller is
  // strictly <= `persisted_hwm`, and recovery starts at `persisted_hwm + 1`.
  if (seq.next_id > seq.persisted_hwm) {
    constexpr int64_t kMaxRowId = std::numeric_limits<int64_t>::max();
    if (seq.persisted_hwm >= kMaxRowId) {
      return Status::Error(
          SqlState::NUMERIC_OUT_OF_RANGE,
          "rowid sequence exhausted for table " + std::to_string(table_id));
    }

    const int64_t step = std::min<int64_t>(kRowIdChunkSize,
                                           kMaxRowId - seq.persisted_hwm);
    const int64_t new_hwm = seq.persisted_hwm + step;

    rocksdb::WriteBatch batch;
    batch.Put(engine_->cf_meta(), RowIdSeqMetaKey(table_id),
              std::to_string(new_hwm));
    if (Status st = engine_->WriteBatch(&batch, sync_wal_); !st.ok()) {
      return st;
    }

    seq.persisted_hwm = new_hwm;
  }

  const int64_t allocated = seq.next_id;
  ++seq.next_id;
  return allocated;
}

}  // namespace rocksql
