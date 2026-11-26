// =============================================================================
// catalog/catalog.cpp — Persistent JSON Catalog & Chunked Sequence Allocator
// =============================================================================

#include "catalog/catalog.hpp"

#include <algorithm>
#include <charconv>
#include <exception>
#include <limits>
#include <unordered_set>
#include <utility>

#include <nlohmann/json.hpp>
#include <rocksdb/iterator.h>
#include <rocksdb/options.h>
#include <rocksdb/slice.h>
#include <rocksdb/write_batch.h>

#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"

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

bool IsValidColumnStorageType(TypeId id) noexcept {
  switch (id) {
    case TypeId::BOOLEAN:
    case TypeId::INT4:
    case TypeId::INT8:
    case TypeId::FLOAT8:
    case TypeId::TEXT:
      return true;
    case TypeId::INVALID:
    case TypeId::SQL_NULL:
      return false;
  }
  return false;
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
  return Status::Error(
      SqlState::INTERNAL_ERROR,
      "Catalog: unsupported or corrupt column type '" + std::string(s) + "'");
}

// Serializes `entry` to compact JSON for `cf_meta["table:<id>"]`.
// Catches any `nlohmann::json::exception` so raw exceptions never cross the
// catalog module boundary.
Result<std::string> SerializeTableJson(const TableCatalogEntry& entry) {
  try {
    nlohmann::json cols = nlohmann::json::array();
    for (const ColumnDef& col : entry.columns) {
      cols.push_back({
          {"col_id", col.col_id},
          {"name", col.name},
          {"type", col.type.Name()},
          {"nullable", col.nullable},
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

// Parses and validates a `TableCatalogEntry` JSON document loaded from
// `cf_meta`. Never throws `nlohmann::json` exceptions.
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

      ColumnDef col{
          col_id.value(),
          col_json["name"].get<std::string>(),
          col_type.value(),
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
    if (!IsValidColumnStorageType(src.type.id)) {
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

  // 1. Load every persisted table JSON entry under prefix `"table:"`.
  uint64_t max_table_id = 0;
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
    const TableNameKey name_key{entry_ptr->schema_name, entry_ptr->table_name};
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

  // 3. Recover per-table `_rowid` high-water marks under `"seq:rowid:"`.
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

  const TableNameView lookup_key{new_entry.schema_name, new_entry.table_name};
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
  const TableNameKey map_key{entry_ptr->schema_name, entry_ptr->table_name};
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

  const auto it = tables_by_name_.find(TableNameView{norm_schema, name});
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

  // Atomically wipe the table's entire `cf_data` MVCC key range along with its
  // `cf_meta` schema and `_rowid` sequence entries in one WAL WriteBatch.
  // Because `Session` holds `schema_lock_` exclusively during DDL, no active
  // transaction can be reading or writing this table's key range.
  rocksdb::WriteBatch batch;
  batch.DeleteRange(engine_->cf_data(), data_prefix, data_upper);
  batch.Delete(engine_->cf_meta(), TableMetaKey(entry->table_id));
  batch.Delete(engine_->cf_meta(), RowIdSeqMetaKey(entry->table_id));

  if (Status st = engine_->WriteBatch(&batch, sync_wal_); !st.ok()) {
    return st;
  }

  // Update in-memory structures only after the RocksDB batch commits cleanly.
  // Lock order: `cache_mu_` (held) -> `seq_mu_`.
  tables_by_name_.erase(it);
  tables_by_id_.erase(entry->table_id);
  {
    std::lock_guard<std::mutex> seq_lock(seq_mu_);
    rowid_seqs_.erase(entry->table_id);
  }

  return Status::Ok();
}

Result<std::shared_ptr<const TableCatalogEntry>> Catalog::GetTable(
    std::string_view schema, std::string_view name) const {
  const std::string_view norm_schema = NormalizeSchema(schema);
  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);

  const auto it = tables_by_name_.find(TableNameView{norm_schema, name});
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
