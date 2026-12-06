// =============================================================================
// catalog/catalog.cpp — Persistent JSON Catalog & Chunked Sequence Allocator
// =============================================================================
//
// Manages persistent `cf_meta` loading (`Catalog::Load`), standalone
// non-transactional DDL (`CreateTable`, `DropTable`, `CreateIndex`,
// `DropIndex`), overlay-aware read-only metadata lookups (`GetTable`,
// `GetTableById`, `ListTables`, `GetIndex`), optimizer statistics
// (`UpdateTableStats`, `GetTableStats`), and chunked `_rowid` sequence
// allocation (`AllocateRowId`).
//
// Transactional DDL overlay staging (`TxnCatalogOverlay`),
// `ScopedCatalogTxnView`, and deferred physical drop garbage collection live
// in `catalog/catalog_txn_overlay.cpp`. JSON serialization and validation live
// in `catalog/catalog_codec.{hpp,cpp}`.
// =============================================================================

#include "catalog/catalog.hpp"
#include "catalog/catalog_codec.hpp"
#include "catalog/catalog_internal.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <rocksdb/comparator.h>
#include <rocksdb/iterator.h>
#include <rocksdb/options.h>
#include <rocksdb/slice.h>
#include <rocksdb/write_batch.h>

#include "common/blocking_wait_scope.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn_iterator.hpp"
#include "txn/txn_manager.hpp"
#include "txn/txn_write_buffer.hpp"

namespace rocksql {
namespace {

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
  if (type.NestingDepth() > LogicalType::kMaxNestingDepth) {
    return false;
  }
  switch (type.id) {
    case TypeId::BOOLEAN:
    case TypeId::INT4:
    case TypeId::INT8:
    case TypeId::FLOAT8:
    case TypeId::TEXT:
    case TypeId::DATE:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
    case TypeId::INTERVAL:
    case TypeId::UUID:
    case TypeId::BYTEA:
    case TypeId::JSONB:
      return true;
    case TypeId::NUMERIC:
      return LogicalType::IsValidNumericSpec(type.precision, type.scale);
    case TypeId::ARRAY:
      if (type.extra_info == nullptr) {
        return false;
      }
      return IsValidColumnStorageType(type.ArrayElemType());
    case TypeId::STRUCT: {
      const StructTypeInfo* si = type.GetStructInfo();
      if (si == nullptr || si->fields.empty()) {
        return false;
      }
      for (const StructField& f : si->fields) {
        if (f.name.empty() || !IsValidColumnStorageType(f.type)) {
          return false;
        }
      }
      return true;
    }
    case TypeId::INVALID:
    case TypeId::SQL_NULL:
      return false;
  }
  return false;
}

}  // namespace

namespace catalog_detail {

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

Result<std::string> ComputePrefixUpper(std::string_view prefix,
                                       std::string_view context) {
  std::string upper = KeyCodec::PrefixUpperBound(prefix);
  if (upper.empty()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string(context) + " failed to compute finite prefix upper bound");
  }
  return upper;
}

Status AppendTableAndIndexDeleteRanges(
    uint32_t table_id, const TableCatalogEntry& table, std::string_view context,
    std::vector<std::pair<std::string, std::string>>* out_ranges) {
  const std::string data_prefix = KeyCodec::EncodeTablePrefix(table_id);
  auto data_upper = ComputePrefixUpper(data_prefix, context);
  if (!data_upper.ok()) {
    return data_upper.status();
  }
  out_ranges->emplace_back(data_prefix, std::move(data_upper).value());

  for (const IndexCatalogEntry& idx : table.indexes) {
    const std::string idx_prefix =
        KeyCodec::EncodeIndexPrefix(table_id, idx.index_id);
    auto idx_upper = ComputePrefixUpper(idx_prefix, context);
    if (!idx_upper.ok()) {
      return idx_upper.status();
    }
    out_ranges->emplace_back(idx_prefix, std::move(idx_upper).value());
  }
  return Status::Ok();
}

Status CollectIndexBackfillEntries(
    const TableCatalogEntry& table, uint32_t index_id,
    const CreateIndexRequest& req, TxnIterator* iter,
    const std::function<Status(std::string, std::string)>& emit) {
  std::vector<LogicalType> full_schema;
  full_schema.reserve(table.columns.size());
  for (const ColumnDef& col : table.columns) {
    full_schema.push_back(col.type);
  }

  const size_t idx_col_count = req.key_columns.size();
  const size_t pk_col_count = table.pk_col_indices.size();
  std::vector<uint32_t> projected_cols;
  projected_cols.reserve(idx_col_count + pk_col_count);

  std::vector<bool> is_desc;
  is_desc.reserve(idx_col_count);
  for (const IndexColumnDef& kc : req.key_columns) {
    projected_cols.push_back(kc.col_idx);
    is_desc.push_back(kc.is_desc);
  }
  for (uint32_t pk_idx : table.pk_col_indices) {
    projected_cols.push_back(pk_idx);
  }

  std::unordered_set<std::string> seen_unique_keys;
  for (; iter->Valid(); iter->Next()) {
    auto decoded = RowCodec::DecodeRow(iter->Value(), full_schema, projected_cols);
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
          table.table_id, index_id, idx_vals, is_desc, pk_vals, &has_null);
      if (!has_null && !seen_unique_keys.insert(idx_key).second) {
        return Status::Error(
            SqlState::UNIQUE_VIOLATION,
            "could not create unique index \"" + req.index_name +
                "\": duplicate key value violates unique constraint");
      }

      std::string idx_val =
          KeyCodec::EncodeIndexValue(/*is_unique_non_null=*/!has_null, pk_vals);
      if (Status st = emit(std::move(idx_key), std::move(idx_val)); !st.ok()) {
        return st;
      }
    } else {
      std::string idx_key = KeyCodec::EncodeNonUniqueIndexKey(
          table.table_id, index_id, idx_vals, is_desc, pk_vals);
      std::string idx_val =
          KeyCodec::EncodeIndexValue(/*is_unique_non_null=*/false, pk_vals);
      if (Status st = emit(std::move(idx_key), std::move(idx_val)); !st.ok()) {
        return st;
      }
    }
  }
  if (!iter->status().ok()) {
    return iter->status();
  }
  return Status::Ok();
}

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
        src.default_expr_sql,
        src.identity,
        src.identity_seq_id,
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
    entry.pk_constraint_name = req.pk_constraint_name;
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

  // Initialize monotonic per-table column & FK ID allocators.
  entry.next_col_id = static_cast<uint32_t>(entry.columns.size());
  entry.next_fk_id = 1;

  // Validate and attach table/column `CHECK` constraints.
  if (!req.check_constraints.empty()) {
    std::unordered_set<std::string_view> seen_check_names;
    entry.check_constraints.reserve(req.check_constraints.size());
    for (const CheckConstraintDef& chk : req.check_constraints) {
      if (chk.name.empty() || chk.expr_sql.empty()) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "CHECK constraint must specify non-empty name and expression");
      }
      entry.check_constraints.push_back(chk);
      if (!seen_check_names.insert(entry.check_constraints.back().name).second) {
        return Status::Error(
            SqlState::DUPLICATE_OBJECT,
            "constraint \"" + chk.name + "\" for relation \"" +
                entry.table_name + "\" already exists");
      }
    }
  }

  *out_entry = std::move(entry);
  return Status::Ok();
}

}  // namespace catalog_detail

Catalog::Catalog(RocksEngine* engine, bool sync_wal) noexcept
    : engine_(engine), sync_wal_(sync_wal) {}

Catalog::~Catalog() = default;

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
  // index all attached secondary/unique indexes and extended statistics.
  uint64_t max_table_id = 0;
  uint64_t max_index_id = 0;
  uint64_t max_stat_id = 0;
  std::unordered_set<uint32_t> seen_index_ids;
  std::unordered_set<uint32_t> seen_stat_ids;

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
    auto parsed_entry = catalog_detail::DeserializeTableJson(val, table_id);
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

    for (const ExtendedStatDef& ext : entry_ptr->extended_stats) {
      if (!seen_stat_ids.insert(ext.stat_id).second) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog::Load detected duplicate extended stat_id " +
                std::to_string(ext.stat_id));
      }
      const SchemaObjectKey ext_name_key{ext.schema_name, ext.stat_name};
      if (!catalog->ext_stats_by_name_
               .emplace(ext_name_key, ExtStatLocation{table_id, ext.stat_id})
               .second) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog::Load detected duplicate extended statistics name '" +
                ext.schema_name + "." + ext.stat_name + "'");
      }
      max_stat_id = std::max<uint64_t>(max_stat_id, ext.stat_id);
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

  // Build the committed O(1) reverse foreign-key index once all table
  // definitions have been loaded.
  catalog->RebuildReverseFkIndexLocked();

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
  catalog->persisted_next_table_id_.store(catalog->next_table_id_,
                                          std::memory_order_relaxed);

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
  catalog->persisted_next_index_id_.store(catalog->next_index_id_,
                                          std::memory_order_relaxed);

  // 3b. Recover `seq:next_stat_id` as `max(max_loaded_stat_id + 1,
  // persisted_next_stat_id)` so dropped extended statistics IDs are never
  // reused across restarts.
  uint64_t next_stat_id = max_stat_id + 1;
  auto next_stat_meta = engine->GetMeta(kNextStatIdKey);
  if (!next_stat_meta.ok()) {
    return next_stat_meta.status();
  }
  if (next_stat_meta.value().has_value()) {
    uint64_t persisted_next_stat = 0;
    if (!ParseExactUint64(*next_stat_meta.value(), &persisted_next_stat) ||
        persisted_next_stat == 0) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog::Load encountered corrupt seq:next_stat_id value");
    }
    next_stat_id = std::max(next_stat_id, persisted_next_stat);
  }
  if (next_stat_id > std::numeric_limits<uint32_t>::max()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog::Load: next_stat_id exceeds uint32_t");
  }
  catalog->next_stat_id_ = static_cast<uint32_t>(next_stat_id);
  catalog->persisted_next_stat_id_.store(catalog->next_stat_id_,
                                         std::memory_order_relaxed);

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
    catalog->rowid_seqs_.emplace(
        tid, std::make_shared<RowIdSequenceSlot>(resume_next, hwm));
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
    auto parsed_stats =
        catalog_detail::DeserializeTableStatsJson(val, *tbl_it->second);
    if (!parsed_stats.ok()) {
      // Zero startup bricking: corrupt or schema-drifted persisted optimizer
      // stats are non-authoritative metadata; warn and skip cleanly so
      // `Database::Open()` always succeeds and `ANALYZE` can rebuild them.
      spdlog::warn(
          "catalog_load_skip_corrupt_stats table_id={} table={} reason=\"{}\"",
          tid, tbl_it->second->table_name, parsed_stats.status().message());
      continue;
    }

    TableStats loaded_stats = std::move(parsed_stats).value();
    if (!catalog->stats_by_table_id_.emplace(tid, loaded_stats).second) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog::Load detected duplicate stats for table_id " +
              std::to_string(tid));
    }
    catalog->versioned_stats_by_table_id_[tid] = std::move(loaded_stats);
  }
  if (!meta_iter->status().ok()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::Load failed scanning table stats: " +
            meta_iter->status().ToString());
  }

  // 6. Recover persistent deferred physical drop records (`cf_meta["gc_drop:"]`)
  //    so any `DropTable` / `DropIndex` whose `DeleteRange` was deferred prior
  //    to a crash or restart is safely reclaimed once `safe_gc_ts >= drop_ts`.
  uint64_t max_drop_id = 0;
  const std::string_view gc_drop_prefix(kGcDropKeyPrefix);
  for (meta_iter->Seek(
           rocksdb::Slice(gc_drop_prefix.data(), gc_drop_prefix.size()));
       meta_iter->Valid(); meta_iter->Next()) {
    const rocksdb::Slice key_slice = meta_iter->key();
    const std::string_view key(key_slice.data(), key_slice.size());
    if (!key.starts_with(gc_drop_prefix)) {
      break;
    }

    uint64_t parsed_drop_id = 0;
    if (!ParseExactUint64(key.substr(gc_drop_prefix.size()), &parsed_drop_id) ||
        parsed_drop_id == 0) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog::Load encountered invalid gc_drop key '" +
              std::string(key) + "'");
    }

    const rocksdb::Slice val_slice = meta_iter->value();
    const std::string_view val(val_slice.data(), val_slice.size());
    auto parsed_drop =
        catalog_detail::DeserializeDeferredDropJson(val, parsed_drop_id);
    if (!parsed_drop.ok()) {
      return parsed_drop.status();
    }

    if (!catalog->pending_drops_
             .emplace(parsed_drop_id, std::move(parsed_drop).value())
             .second) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog::Load detected duplicate gc_drop entry " +
              std::to_string(parsed_drop_id));
    }
    max_drop_id = std::max(max_drop_id, parsed_drop_id);
  }
  if (!meta_iter->status().ok()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::Load failed scanning deferred drops: " +
            meta_iter->status().ToString());
  }

  catalog->next_gc_drop_id_.store(max_drop_id + 1, std::memory_order_relaxed);
  if (!catalog->pending_drops_.empty()) {
    // Wake background GC after crash-recovery restart so recovered deferred
    // drops reclaim immediately (no active snapshots exist at `Load()` time).
    engine->NotifyDataRangeDeleted();
  }

  // 7. Load persisted `SEQUENCE` definitions under `"seq_def:"`, recover
  //    monotonic `seq:next_seq_id`, and load runtime values under `"seq_val:"`.
  uint64_t max_seq_id = 0;
  const std::string_view seq_def_prefix(kSeqDefKeyPrefix);
  for (meta_iter->Seek(
           rocksdb::Slice(seq_def_prefix.data(), seq_def_prefix.size()));
       meta_iter->Valid(); meta_iter->Next()) {
    const rocksdb::Slice key_slice = meta_iter->key();
    const std::string_view key(key_slice.data(), key_slice.size());
    if (!key.starts_with(seq_def_prefix)) {
      break;
    }

    uint64_t parsed_sid = 0;
    if (!ParseExactUint64(key.substr(seq_def_prefix.size()), &parsed_sid) ||
        parsed_sid == 0 ||
        parsed_sid > std::numeric_limits<uint32_t>::max()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog::Load encountered invalid sequence key '" +
              std::string(key) + "'");
    }

    const uint32_t sid = static_cast<uint32_t>(parsed_sid);
    const rocksdb::Slice val_slice = meta_iter->value();
    auto parsed_seq = catalog_detail::DeserializeSequenceJson(
        std::string_view(val_slice.data(), val_slice.size()), sid);
    if (!parsed_seq.ok()) {
      return parsed_seq.status();
    }
    if (Status v_st = catalog_detail::ValidateSequenceEntry(parsed_seq.value());
        !v_st.ok()) {
      return v_st;
    }

    const SchemaObjectKey name_key{parsed_seq.value().schema_name,
                                   parsed_seq.value().seq_name};
    if (!catalog->sequences_by_name_.emplace(name_key, sid).second) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog::Load detected duplicate sequence name '" +
              parsed_seq.value().schema_name + "." +
              parsed_seq.value().seq_name + "'");
    }
    const int64_t start_val = parsed_seq.value().start_value;
    const SequenceCatalogEntry seq_copy = parsed_seq.value();
    catalog->sequences_by_id_.emplace(sid, std::move(parsed_seq).value());
    catalog->seq_runtime_.emplace(
        sid, std::make_shared<SequenceRuntimeSlot>(
                 seq_copy,
                 SequenceRuntimeState{start_val, /*is_called=*/false, start_val,
                                      /*persisted_is_called=*/false}));
    max_seq_id = std::max<uint64_t>(max_seq_id, sid);
  }
  if (!meta_iter->status().ok()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::Load failed scanning sequence definitions: " +
            meta_iter->status().ToString());
  }

  uint64_t next_sid = max_seq_id + 1;
  auto next_sid_meta = engine->GetMeta(kNextSeqIdKey);
  if (!next_sid_meta.ok()) {
    return next_sid_meta.status();
  }
  if (next_sid_meta.value().has_value()) {
    uint64_t persisted_next_sid = 0;
    if (!ParseExactUint64(*next_sid_meta.value(), &persisted_next_sid) ||
        persisted_next_sid == 0) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog::Load encountered corrupt seq:next_seq_id value");
    }
    next_sid = std::max(next_sid, persisted_next_sid);
  }
  if (next_sid > std::numeric_limits<uint32_t>::max()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog::Load: next_seq_id exceeds uint32_t");
  }
  catalog->next_seq_id_ = static_cast<uint32_t>(next_sid);
  catalog->persisted_next_seq_id_.store(catalog->next_seq_id_,
                                        std::memory_order_relaxed);

  const std::string_view seq_val_prefix(kSeqValKeyPrefix);
  for (meta_iter->Seek(
           rocksdb::Slice(seq_val_prefix.data(), seq_val_prefix.size()));
       meta_iter->Valid(); meta_iter->Next()) {
    const rocksdb::Slice key_slice = meta_iter->key();
    const std::string_view key(key_slice.data(), key_slice.size());
    if (!key.starts_with(seq_val_prefix)) {
      break;
    }

    uint64_t parsed_sid = 0;
    if (!ParseExactUint64(key.substr(seq_val_prefix.size()), &parsed_sid) ||
        parsed_sid == 0 ||
        parsed_sid > std::numeric_limits<uint32_t>::max()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog::Load encountered invalid sequence value key '" +
              std::string(key) + "'");
    }

    const uint32_t sid = static_cast<uint32_t>(parsed_sid);
    const auto def_it = catalog->sequences_by_id_.find(sid);
    if (def_it == catalog->sequences_by_id_.end()) {
      continue;
    }

    const rocksdb::Slice val_slice = meta_iter->value();
    auto parsed_val = catalog_detail::DeserializeSequenceValueJson(
        std::string_view(val_slice.data(), val_slice.size()));
    if (!parsed_val.ok()) {
      return parsed_val.status();
    }
    const int64_t last_val = parsed_val.value().first;
    const bool is_called = parsed_val.value().second;
    if (last_val < def_it->second.min_value ||
        last_val > def_it->second.max_value) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog::Load encountered out-of-bounds sequence value for seq_id " +
              std::to_string(sid));
    }
    auto& slot_ptr = catalog->seq_runtime_[sid];
    if (!slot_ptr) {
      slot_ptr = std::make_shared<SequenceRuntimeSlot>(
          def_it->second,
          SequenceRuntimeState{last_val, is_called, last_val, is_called});
    } else {
      slot_ptr->rt =
          SequenceRuntimeState{last_val, is_called, last_val, is_called};
    }
  }
  if (!meta_iter->status().ok()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::Load failed scanning sequence values: " +
            meta_iter->status().ToString());
  }

  // 8. Load persisted `SCHEMA` entries under `"schema:"`, check
  //    `"meta:schemas_initialized"` for legacy DB migration, and recover
  //    monotonic `seq:next_schema_id`.
  uint64_t max_schema_id = kPublicSchemaId;
  const std::string_view schema_prefix(kSchemaKeyPrefix);
  for (meta_iter->Seek(
           rocksdb::Slice(schema_prefix.data(), schema_prefix.size()));
       meta_iter->Valid(); meta_iter->Next()) {
    const rocksdb::Slice key_slice = meta_iter->key();
    const std::string_view key(key_slice.data(), key_slice.size());
    if (!key.starts_with(schema_prefix)) {
      break;
    }

    uint64_t parsed_sch_id = 0;
    if (!ParseExactUint64(key.substr(schema_prefix.size()), &parsed_sch_id) ||
        parsed_sch_id == 0 ||
        parsed_sch_id > std::numeric_limits<uint32_t>::max()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog::Load encountered invalid schema key '" + std::string(key) +
              "'");
    }

    const uint32_t sch_id = static_cast<uint32_t>(parsed_sch_id);
    const rocksdb::Slice val_slice = meta_iter->value();
    auto parsed_schema = catalog_detail::DeserializeSchemaJson(
        std::string_view(val_slice.data(), val_slice.size()), sch_id);
    if (!parsed_schema.ok()) {
      return parsed_schema.status();
    }

    const std::string& sch_name = parsed_schema.value().schema_name;
    if (!catalog->schemas_by_name_.emplace(sch_name, sch_id).second) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog::Load detected duplicate schema name '" + sch_name + "'");
    }
    catalog->schemas_by_id_.emplace(sch_id, std::move(parsed_schema).value());
    max_schema_id = std::max<uint64_t>(max_schema_id, sch_id);
  }
  if (!meta_iter->status().ok()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::Load failed scanning schema metadata: " +
            meta_iter->status().ToString());
  }

  auto sch_init_meta = engine->GetMeta(kSchemasInitializedKey);
  if (!sch_init_meta.ok()) {
    return sch_init_meta.status();
  }
  catalog->schemas_initialized_on_disk_ = sch_init_meta.value().has_value();

  uint64_t next_sch_id = max_schema_id + 1;
  auto next_sch_meta = engine->GetMeta(kNextSchemaIdKey);
  if (!next_sch_meta.ok()) {
    return next_sch_meta.status();
  }
  if (next_sch_meta.value().has_value()) {
    uint64_t persisted_next_sch = 0;
    if (!ParseExactUint64(*next_sch_meta.value(), &persisted_next_sch) ||
        persisted_next_sch < 2) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog::Load encountered corrupt seq:next_schema_id value");
    }
    next_sch_id = std::max(next_sch_id, persisted_next_sch);
  }

  if (!catalog->schemas_initialized_on_disk_) {
    // Fresh or legacy (pre-2.2c) database: seed built-in `"public"` (`id = 1`)
    // plus any distinct non-`"public"` schemas already present on persisted
    // tables or sequences so reopening legacy databases preserves every schema.
    if (!catalog->schemas_by_name_.contains(kDefaultSchema) &&
        !catalog->schemas_by_id_.contains(kPublicSchemaId)) {
      SchemaCatalogEntry pub{kPublicSchemaId, kDefaultSchema};
      catalog->schemas_by_name_.emplace(pub.schema_name, pub.schema_id);
      catalog->schemas_by_id_.emplace(pub.schema_id, std::move(pub));
    }

    auto ensure_legacy_schema = [&](const std::string& sname) {
      if (sname.empty() || sname == kPgCatalogSchema ||
          catalog->schemas_by_name_.contains(sname)) {
        return;
      }
      if (next_sch_id <= std::numeric_limits<uint32_t>::max()) {
        const uint32_t assigned = static_cast<uint32_t>(next_sch_id++);
        SchemaCatalogEntry entry{assigned, sname};
        catalog->schemas_by_name_.emplace(entry.schema_name, assigned);
        catalog->schemas_by_id_.emplace(assigned, std::move(entry));
      }
    };

    // Collect distinct schema names in sorted order for deterministic IDs.
    std::vector<std::string> legacy_schemas;
    for (const auto& [tid, tbl] : catalog->tables_by_id_) {
      (void)tid;
      legacy_schemas.push_back(tbl->schema_name);
    }
    for (const auto& [sid, seq] : catalog->sequences_by_id_) {
      (void)sid;
      legacy_schemas.push_back(seq.schema_name);
    }
    std::sort(legacy_schemas.begin(), legacy_schemas.end());
    legacy_schemas.erase(
        std::unique(legacy_schemas.begin(), legacy_schemas.end()),
        legacy_schemas.end());
    for (const std::string& sname : legacy_schemas) {
      ensure_legacy_schema(sname);
    }

    // Persist the seeded schemas and `meta:schemas_initialized = "1"`
    // atomically during `Catalog::Load()` so concurrent runtime transactions
    // (`DROP SCHEMA public` + `CREATE SCHEMA s2`) never race on lazy on-disk
    // initialization in `PrepareTxnOverlayCommit`.
    rocksdb::WriteBatch init_batch;
    for (const auto& [sid, entry] : catalog->schemas_by_id_) {
      auto json_res = catalog_detail::SerializeSchemaJson(entry);
      if (!json_res.ok()) {
        return json_res.status();
      }
      init_batch.Put(engine->cf_meta(), catalog_detail::SchemaMetaKey(sid),
                     json_res.value());
    }
    init_batch.Put(engine->cf_meta(), kSchemasInitializedKey, "1");
    init_batch.Put(engine->cf_meta(), kNextSchemaIdKey,
                   std::to_string(next_sch_id));
    if (Status wb_st = engine->WriteBatch(&init_batch, /*sync_wal=*/true);
        !wb_st.ok()) {
      return wb_st;
    }
    catalog->schemas_initialized_on_disk_ = true;
  }

  if (next_sch_id > std::numeric_limits<uint32_t>::max()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog::Load: next_schema_id exceeds uint32_t");
  }
  catalog->next_schema_id_ = static_cast<uint32_t>(next_sch_id);
  catalog->persisted_next_schema_id_.store(catalog->next_schema_id_,
                                           std::memory_order_relaxed);

  // 9. Load persisted `VIEW` definitions under `"view:"` and recover monotonic
  //    `seq:next_view_id`.
  uint64_t max_view_id = 0;
  const std::string_view view_prefix(kViewKeyPrefix);
  for (meta_iter->Seek(rocksdb::Slice(view_prefix.data(), view_prefix.size()));
       meta_iter->Valid(); meta_iter->Next()) {
    const rocksdb::Slice key_slice = meta_iter->key();
    const std::string_view key(key_slice.data(), key_slice.size());
    if (!key.starts_with(view_prefix)) {
      break;
    }

    uint64_t parsed_vid = 0;
    if (!ParseExactUint64(key.substr(view_prefix.size()), &parsed_vid) ||
        parsed_vid == 0 ||
        parsed_vid > std::numeric_limits<uint32_t>::max()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog::Load encountered invalid view key '" + std::string(key) +
              "'");
    }

    const uint32_t vid = static_cast<uint32_t>(parsed_vid);
    const rocksdb::Slice val_slice = meta_iter->value();
    auto parsed_view = catalog_detail::DeserializeViewJson(
        std::string_view(val_slice.data(), val_slice.size()), vid);
    if (!parsed_view.ok()) {
      return parsed_view.status();
    }

    auto view_ptr =
        std::make_shared<const ViewCatalogEntry>(std::move(parsed_view).value());
    const SchemaObjectKey name_key{view_ptr->schema_name, view_ptr->view_name};
    if (!catalog->views_by_name_.emplace(name_key, view_ptr).second) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog::Load detected duplicate view name '" +
              view_ptr->schema_name + "." + view_ptr->view_name + "'");
    }
    catalog->views_by_id_.emplace(vid, std::move(view_ptr));
    max_view_id = std::max<uint64_t>(max_view_id, vid);
  }
  if (!meta_iter->status().ok()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::Load failed scanning view metadata: " +
            meta_iter->status().ToString());
  }

  uint64_t next_vid = max_view_id + 1;
  auto next_vid_meta = engine->GetMeta(kNextViewIdKey);
  if (!next_vid_meta.ok()) {
    return next_vid_meta.status();
  }
  if (next_vid_meta.value().has_value()) {
    uint64_t persisted_next_vid = 0;
    if (!ParseExactUint64(*next_vid_meta.value(), &persisted_next_vid) ||
        persisted_next_vid == 0) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog::Load encountered corrupt seq:next_view_id value");
    }
    next_vid = std::max(next_vid, persisted_next_vid);
  }
  if (next_vid > std::numeric_limits<uint32_t>::max()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog::Load: next_view_id exceeds uint32_t");
  }
  catalog->next_view_id_ = static_cast<uint32_t>(next_vid);
  catalog->persisted_next_view_id_.store(catalog->next_view_id_,
                                         std::memory_order_relaxed);

  // 10. Load persisted composite `TYPE` definitions under `"type:"` and recover
  //     monotonic `seq:next_type_id` (>= `kFirstUserTypeId`).
  uint64_t max_type_id = static_cast<uint64_t>(kFirstUserTypeId) - 1;
  const std::string_view type_prefix(kTypeKeyPrefix);
  for (meta_iter->Seek(rocksdb::Slice(type_prefix.data(), type_prefix.size()));
       meta_iter->Valid(); meta_iter->Next()) {
    const rocksdb::Slice key_slice = meta_iter->key();
    const std::string_view key(key_slice.data(), key_slice.size());
    if (!key.starts_with(type_prefix)) {
      break;
    }

    uint64_t parsed_tid = 0;
    if (!ParseExactUint64(key.substr(type_prefix.size()), &parsed_tid) ||
        parsed_tid < kFirstUserTypeId ||
        parsed_tid > std::numeric_limits<uint32_t>::max()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog::Load encountered invalid type key '" + std::string(key) +
              "'");
    }

    const uint32_t tid = static_cast<uint32_t>(parsed_tid);
    const rocksdb::Slice val_slice = meta_iter->value();
    auto parsed_type = catalog_detail::DeserializeCompositeTypeJson(
        std::string_view(val_slice.data(), val_slice.size()), tid);
    if (!parsed_type.ok()) {
      return parsed_type.status();
    }

    auto type_ptr = std::make_shared<const CompositeTypeEntry>(
        std::move(parsed_type).value());
    const SchemaObjectKey name_key{type_ptr->schema_name, type_ptr->type_name};
    if (!catalog->types_by_name_.emplace(name_key, type_ptr).second) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog::Load detected duplicate composite type '" +
              type_ptr->schema_name + "." + type_ptr->type_name + "'");
    }
    catalog->types_by_id_.emplace(tid, std::move(type_ptr));
    max_type_id = std::max<uint64_t>(max_type_id, tid);
  }
  if (!meta_iter->status().ok()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::Load failed scanning composite type metadata: " +
            meta_iter->status().ToString());
  }

  uint64_t next_typid = max_type_id + 1;
  auto next_typid_meta = engine->GetMeta(kNextTypeIdKey);
  if (!next_typid_meta.ok()) {
    return next_typid_meta.status();
  }
  if (next_typid_meta.value().has_value()) {
    uint64_t persisted_next_typid = 0;
    if (!ParseExactUint64(*next_typid_meta.value(), &persisted_next_typid) ||
        persisted_next_typid < kFirstUserTypeId) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog::Load encountered corrupt seq:next_type_id value");
    }
    next_typid = std::max(next_typid, persisted_next_typid);
  }
  if (next_typid > std::numeric_limits<uint32_t>::max()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog::Load: next_type_id exceeds uint32_t");
  }
  catalog->next_type_id_ = static_cast<uint32_t>(next_typid);
  catalog->persisted_next_type_id_.store(catalog->next_type_id_,
                                         std::memory_order_relaxed);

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
  if (Status st = catalog_detail::BuildValidatedTableEntry(req, &new_entry);
      !st.ok()) {
    return st;
  }

  std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);

  if (req.require_schema_exists &&
      !ResolveSchemaByNameLocked(new_entry.schema_name, /*overlay=*/nullptr)
           .has_value()) {
    return Status::Error(
        SqlState::INVALID_SCHEMA_NAME,
        "schema \"" + new_entry.schema_name + "\" does not exist");
  }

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
  if (RelationNameExistsLocked(new_entry.schema_name, new_entry.table_name,
                               /*overlay=*/nullptr)) {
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

  uint32_t next_idx_cursor = next_index_id_;
  uint32_t next_seq_cursor = next_seq_id_;
  std::vector<SequenceCatalogEntry> extra_sequences;
  if (Status st = PrepareCreateTableExtrasLocked(
          req, &new_entry, /*overlay=*/nullptr, &next_idx_cursor,
          &next_seq_cursor, &extra_sequences);
      !st.ok()) {
    return st;
  }

  auto serialized = catalog_detail::SerializeTableJson(new_entry);
  if (!serialized.ok()) {
    return serialized.status();
  }

  std::vector<std::pair<std::string, std::string>> seq_meta_puts;
  seq_meta_puts.reserve(extra_sequences.size() * 2);
  for (const SequenceCatalogEntry& seq : extra_sequences) {
    auto def_json = catalog_detail::SerializeSequenceJson(seq);
    if (!def_json.ok()) {
      return def_json.status();
    }
    auto val_json = catalog_detail::SerializeSequenceValueJson(
        seq.start_value, /*is_called=*/false);
    if (!val_json.ok()) {
      return val_json.status();
    }
    seq_meta_puts.emplace_back(catalog_detail::SeqDefMetaKey(seq.seq_id),
                               std::move(def_json).value());
    seq_meta_puts.emplace_back(catalog_detail::SeqValMetaKey(seq.seq_id),
                               std::move(val_json).value());
  }

  // Persist the table, any owned `SERIAL`/`IDENTITY` sequences, and all
  // monotonic `seq:next_*_id` watermarks atomically in `cf_meta` BEFORE
  // publishing to in-memory maps.
  {
    std::lock_guard<std::mutex> persist_lock(meta_seq_persist_mu_);
    const uint32_t next_tid_to_persist =
        ComputeMonotonicNextTableIdToPersist(assigned_id + 1);

    rocksdb::WriteBatch batch;
    batch.Put(engine_->cf_meta(), catalog_detail::TableMetaKey(assigned_id),
              serialized.value());
    batch.Put(engine_->cf_meta(), kNextTableIdKey,
              std::to_string(next_tid_to_persist));
    if (!new_entry.indexes.empty()) {
      const uint32_t next_iid_to_persist =
          ComputeMonotonicNextIndexIdToPersist(next_idx_cursor);
      batch.Put(engine_->cf_meta(), kNextIndexIdKey,
                std::to_string(next_iid_to_persist));
    }
    if (!extra_sequences.empty()) {
      const uint32_t next_sid_to_persist =
          ComputeMonotonicNextSeqIdToPersist(next_seq_cursor);
      batch.Put(engine_->cf_meta(), kNextSeqIdKey,
                std::to_string(next_sid_to_persist));
      for (const auto& [k, v] : seq_meta_puts) {
        batch.Put(engine_->cf_meta(), k, v);
      }
    }

    if (Status st = engine_->WriteBatch(&batch, sync_wal_); !st.ok()) {
      return st;
    }
  }

  next_table_id_ = assigned_id + 1;
  next_index_id_ = next_idx_cursor;
  next_seq_id_ = next_seq_cursor;
  auto entry_ptr =
      std::make_shared<const TableCatalogEntry>(std::move(new_entry));
  const SchemaObjectKey map_key{entry_ptr->schema_name, entry_ptr->table_name};
  tables_by_name_.emplace(map_key, entry_ptr);
  tables_by_id_.emplace(assigned_id, entry_ptr);
  IndexTableForeignKeysLocked(*entry_ptr);
  for (const IndexCatalogEntry& idx : entry_ptr->indexes) {
    indexes_by_name_.emplace(SchemaObjectKey{idx.schema_name, idx.index_name},
                             IndexLocation{assigned_id, idx.index_id});
  }
  if (!extra_sequences.empty()) {
    std::lock_guard<std::mutex> seq_lock(seq_mu_);
    for (const SequenceCatalogEntry& seq : extra_sequences) {
      sequences_by_id_.emplace(seq.seq_id, seq);
      sequences_by_name_.emplace(SchemaObjectKey{seq.schema_name, seq.seq_name},
                                 seq.seq_id);
      seq_runtime_.emplace(
          seq.seq_id,
          std::make_shared<SequenceRuntimeSlot>(
              seq, SequenceRuntimeState{seq.start_value, /*is_called=*/false,
                                        seq.start_value,
                                        /*persisted_is_called=*/false}));
    }
  }

  ddl_epoch_.fetch_add(1, std::memory_order_release);
  return entry_ptr;
}

Status Catalog::PersistDeferredDropBatchLocked(
    TxnManager* txn_mgr,
    std::vector<std::pair<std::string, std::string>> delete_ranges,
    const std::function<void(rocksdb::WriteBatch*)>& add_meta_mutations,
    DeferredDropEntry* out_drop) {
  auto populate_batch = [&](uint64_t drop_ts,
                            rocksdb::WriteBatch* batch) -> Status {
    const uint64_t drop_id = AllocateDeferredDropId();
    DeferredDropEntry drop_entry{drop_id, drop_ts, delete_ranges};
    auto json_res = catalog_detail::SerializeDeferredDropJson(drop_entry);
    if (!json_res.ok()) {
      return json_res.status();
    }

    add_meta_mutations(batch);
    batch->Put(engine_->cf_meta(), GcDropMetaKey(drop_id), json_res.value());
    *out_drop = std::move(drop_entry);
    return Status::Ok();
  };

  if (txn_mgr != nullptr) {
    return txn_mgr->CommitExternalBatch(
        [&](uint64_t commit_ts, rocksdb::WriteBatch* batch) -> Status {
          return populate_batch(commit_ts, batch);
        });
  }

  rocksdb::WriteBatch batch;
  if (Status st = populate_batch(/*drop_ts=*/0, &batch); !st.ok()) {
    return st;
  }
  return engine_->WriteBatch(&batch, sync_wal_);
}

Status Catalog::DropTable(std::string_view schema, std::string_view name,
                          bool if_exists, TxnManager* txn_mgr) {
  if (engine_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog::DropTable called with null RocksEngine");
  }
  if (txn_mgr != nullptr && !txn_mgr->init_status().ok()) {
    return txn_mgr->init_status();
  }

  const std::string_view norm_schema = catalog_detail::NormalizeSchema(schema);
  uint32_t dropped_tid = 0;
  {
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
    dropped_tid = entry->table_id;

    // Enforce `RESTRICT` referential integrity: reject dropping a table while
    // any other surviving table holds a `FOREIGN KEY` referencing it.
    for (const auto& [other_tid, other_tbl] : tables_by_id_) {
      if (other_tid == entry->table_id || other_tbl == nullptr) {
        continue;
      }
      for (const ForeignKeyConstraintDef& fk : other_tbl->foreign_keys) {
        if (fk.ref_table_id == entry->table_id) {
          return Status::Errorf(
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
              "cannot drop table \"{}\" because constraint \"{}\" on table "
              "\"{}\" depends on it",
              entry->table_name, fk.name, other_tbl->table_name);
        }
      }
    }

    std::vector<std::pair<std::string, std::string>> delete_ranges;
    if (Status st = catalog_detail::AppendTableAndIndexDeleteRanges(
            entry->table_id, *entry, "Catalog::DropTable", &delete_ranges);
        !st.ok()) {
      return st;
    }

    // Collect all committed sequences owned by this table (`SERIAL`,
    // `IDENTITY`, or `OWNED BY`) for atomic cascade cleanup.
    std::vector<SequenceCatalogEntry> owned_seqs;
    for (const auto& [sid, seq] : sequences_by_id_) {
      (void)sid;
      if (seq.owned_by_table_id == entry->table_id) {
        owned_seqs.push_back(seq);
      }
    }

    // Lock the table's `_rowid` slot and all owned sequence slots (sorted by
    // `seq_id` for deterministic multi-slot lock order) across the `cf_meta`
    // delete batch so no concurrent lock-free-catalog `AllocateRowId()` /
    // `NextVal()` / `SetVal()` can resurrect `seq:rowid:<tid>` or
    // `seq_val:<sid>` after `DropTable` deletes them.
    std::shared_ptr<RowIdSequenceSlot> rowid_slot;
    std::vector<std::shared_ptr<SequenceRuntimeSlot>> owned_seq_slots;
    {
      std::lock_guard<std::mutex> seq_lock(seq_mu_);
      if (const auto rit = rowid_seqs_.find(entry->table_id);
          rit != rowid_seqs_.end()) {
        rowid_slot = rit->second;
      }
      std::vector<uint32_t> sorted_seq_ids;
      sorted_seq_ids.reserve(owned_seqs.size());
      for (const SequenceCatalogEntry& seq : owned_seqs) {
        sorted_seq_ids.push_back(seq.seq_id);
      }
      std::sort(sorted_seq_ids.begin(), sorted_seq_ids.end());
      owned_seq_slots.reserve(sorted_seq_ids.size());
      for (uint32_t sid : sorted_seq_ids) {
        if (const auto sit = seq_runtime_.find(sid);
            sit != seq_runtime_.end() && sit->second != nullptr) {
          owned_seq_slots.push_back(sit->second);
        }
      }
    }

    std::unique_lock<std::mutex> rowid_slot_lock;
    if (rowid_slot) {
      rowid_slot_lock = std::unique_lock<std::mutex>(rowid_slot->mu);
    }
    std::vector<std::unique_lock<std::mutex>> seq_slot_locks;
    seq_slot_locks.reserve(owned_seq_slots.size());
    for (const auto& s : owned_seq_slots) {
      seq_slot_locks.emplace_back(s->mu);
    }

    // Never write `cf_data` `DeleteRange` tombstones synchronously during
    // `DropTable`: older active snapshots may still read this table's key
    // ranges until they finish. Instead, atomically remove `cf_meta` schema
    // entries and persist a deferred drop record (`cf_meta["gc_drop:<id>"]`).
    // When `txn_mgr != nullptr`, `CommitExternalBatch` advances `global_ts` as
    // `drop_ts` so every pre-existing active snapshot satisfies
    // `OldestActiveReadTs() < drop_ts`, deferring physical `DeleteRange` until
    // those snapshots close.
    DeferredDropEntry committed_drop;
    if (Status st = PersistDeferredDropBatchLocked(
            txn_mgr, std::move(delete_ranges),
            [&](rocksdb::WriteBatch* batch) {
              batch->Delete(engine_->cf_meta(),
                            catalog_detail::TableMetaKey(entry->table_id));
              batch->Delete(engine_->cf_meta(),
                            catalog_detail::RowIdSeqMetaKey(entry->table_id));
              batch->Delete(engine_->cf_meta(),
                            catalog_detail::StatsMetaKey(entry->table_id));
              for (const SequenceCatalogEntry& seq : owned_seqs) {
                batch->Delete(engine_->cf_meta(),
                              catalog_detail::SeqDefMetaKey(seq.seq_id));
                batch->Delete(engine_->cf_meta(),
                              catalog_detail::SeqValMetaKey(seq.seq_id));
              }
            },
            &committed_drop);
        !st.ok()) {
      return st;
    }

    if (rowid_slot) {
      rowid_slot->dropped = true;
      rowid_slot_lock.unlock();
    }
    for (size_t i = 0; i < owned_seq_slots.size(); ++i) {
      owned_seq_slots[i]->dropped = true;
    }
    seq_slot_locks.clear();

    // Update in-memory catalog and deferred drop queue strictly after durable
    // persistence succeeds. Lock order: `cache_mu_` (held) -> `seq_mu_`.
    pending_drops_.emplace(committed_drop.drop_id, std::move(committed_drop));
    for (const IndexCatalogEntry& idx : entry->indexes) {
      const auto idx_it = indexes_by_name_.find(
          SchemaObjectView{idx.schema_name, idx.index_name});
      if (idx_it != indexes_by_name_.end()) {
        indexes_by_name_.erase(idx_it);
      }
    }
    for (const ExtendedStatDef& ext : entry->extended_stats) {
      const auto ext_it = ext_stats_by_name_.find(
          SchemaObjectView{ext.schema_name, ext.stat_name});
      if (ext_it != ext_stats_by_name_.end() &&
          ext_it->second.table_id == entry->table_id &&
          ext_it->second.stat_id == ext.stat_id) {
        ext_stats_by_name_.erase(ext_it);
      }
    }
    for (const SequenceCatalogEntry& seq : owned_seqs) {
      sequences_by_name_.erase(SchemaObjectKey{seq.schema_name, seq.seq_name});
      sequences_by_id_.erase(seq.seq_id);
    }
    UnindexTableForeignKeysLocked(*entry);
    tables_by_name_.erase(it);
    tables_by_id_.erase(entry->table_id);
    stats_by_table_id_.erase(entry->table_id);
    versioned_stats_by_table_id_.erase(entry->table_id);
    stats_versions_.erase(entry->table_id);
    ddl_epoch_.fetch_add(1, std::memory_order_release);
    {
      std::lock_guard<std::mutex> seq_lock(seq_mu_);
      rowid_seqs_.erase(entry->table_id);
      for (const SequenceCatalogEntry& seq : owned_seqs) {
        seq_runtime_.erase(seq.seq_id);
      }
    }
  }

  EraseTableMutations(dropped_tid);

  // Deferred drops wake background GC via `HasReclaimableDeferredDrops(safe_gc_ts)`
  // once `safe_gc_ts >= drop_ts`, avoiding wasted compactions while a long
  // OLAP snapshot still pins `safe_gc_ts < drop_ts`.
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
  if (Status st = catalog_detail::ValidateCreateIndexRequest(req); !st.ok()) {
    return st;
  }

  const std::string_view norm_schema =
      catalog_detail::NormalizeSchema(req.schema_name);

  // Phase 1 (microsecond unique `cache_mu_`): validate table/index names and
  // key columns, capture immutable `old_table_ptr`, and monotonically advance
  // `next_index_id_++` BEFORE releasing `cache_mu_` so no concurrent
  // `CreateTable` / `CreateIndexInTxn` can ever allocate a duplicate `index_id`.
  std::shared_ptr<const TableCatalogEntry> old_table_ptr;
  uint32_t table_id = 0;
  uint32_t assigned_index_id = 0;
  IndexCatalogEntry new_index;
  TableCatalogEntry updated_table;
  std::string table_prefix;
  std::string table_upper;
  {
    std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);

    const auto tbl_it =
        tables_by_name_.find(SchemaObjectView{norm_schema, req.table_name});
    if (tbl_it == tables_by_name_.end()) {
      return Status::Error(
          SqlState::UNDEFINED_TABLE,
          "relation \"" + std::string(norm_schema) + "." + req.table_name +
              "\" does not exist");
    }
    old_table_ptr = tbl_it->second;
    const TableCatalogEntry& old_table = *old_table_ptr;
    table_id = old_table.table_id;

    // Index names are unique within a schema. When `if_not_exists` is set and
    // an index with that name already exists in the schema, return the existing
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

    // Enforce PostgreSQL's unified schema relation namespace across tables,
    // implicit `<tbl>_pkey` primary keys, sequences, and secondary indexes.
    if (RelationNameExistsLocked(norm_schema, req.index_name, nullptr)) {
      return Status::Error(
          SqlState::DUPLICATE_TABLE,
          "relation \"" + req.index_name + "\" already exists");
    }

    if (Status st = catalog_detail::ValidateIndexKeyColumns(
            old_table, req.index_name, req.key_columns);
        !st.ok()) {
      return st;
    }

    if (next_index_id_ == std::numeric_limits<uint32_t>::max()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Catalog::CreateIndex exhausted uint32_t index IDs");
    }

    assigned_index_id = next_index_id_;
    new_index = IndexCatalogEntry{
        assigned_index_id,
        old_table.table_id,
        old_table.schema_name,
        req.index_name,
        req.is_unique,
        req.key_columns,
        /*created_commit_ts=*/0,
    };

    updated_table = old_table;
    updated_table.indexes.push_back(new_index);
    if (auto pre_check = catalog_detail::SerializeTableJson(updated_table);
        !pre_check.ok()) {
      return pre_check.status();
    }

    table_prefix = KeyCodec::EncodeTablePrefix(old_table.table_id);
    auto table_upper_res = catalog_detail::ComputePrefixUpper(
        table_prefix, "Catalog::CreateIndex table");
    if (!table_upper_res.ok()) {
      return table_upper_res.status();
    }
    table_upper = std::move(table_upper_res).value();

    // Advance `next_index_id_` monotonically BEFORE releasing `cache_mu_` so
    // aborted runs never reuse IDs and concurrent DDL can never collide.
    next_index_id_ = assigned_index_id + 1;
  }

  // Phase 2 (ZERO `cache_mu_` held): scan all live committed rows of
  // `old_table_ptr` at `CurrentTimestamp()` using `kOlapScanReadOptions`
  // (`fill_cache = false`, `auto_readahead = true`) so OLTP metadata lookups,
  // DML on all other tables, and OLTP Block Cache residency stay 100%
  // unblocked across the full-table backfill scan.
  struct BackfillEntry {
    std::string logical_key;
    std::string encoded_value;
  };
  std::vector<BackfillEntry> backfill_entries;

  // Keep `empty_write_buffer` alive across `iter`'s entire lifetime because
  // `TxnWriteBuffer::Iterator` holds non-owning map iterators into it.
  const TxnWriteBuffer empty_write_buffer;
  const uint64_t read_ts = txn_mgr->CurrentTimestamp();
  TxnIterator iter(
      engine_,
      empty_write_buffer.NewCommittedIterator(table_prefix, table_upper),
      read_ts, table_prefix, table_upper, ScanDirection::FORWARD,
      kOlapScanReadOptions);

  if (Status backfill_st = catalog_detail::CollectIndexBackfillEntries(
          *old_table_ptr, assigned_index_id, req, &iter,
          [&](std::string idx_key, std::string idx_val) -> Status {
            backfill_entries.push_back(
                BackfillEntry{std::move(idx_key), std::move(idx_val)});
            return Status::Ok();
          });
      !backfill_st.ok()) {
    return backfill_st;
  }

  // Phase 3 (re-acquire unique `cache_mu_` BEFORE `CommitExternalBatch`):
  // Re-verify that `old_table_ptr` was not altered/dropped and `req.index_name`
  // is still free (preventing TOCTOU resurrection on embedded callers bypassing
  // MDL), then execute `CommitExternalBatch` + map publication atomically under
  // `cache_mu_` (strictly preserving `cache_mu_ -> [TxnManager Active Leader
  // Role] -> meta_seq_persist_mu_` with zero AB-BA deadlock).
  std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);

  const auto cur_tbl_it = tables_by_id_.find(table_id);
  if (cur_tbl_it == tables_by_id_.end()) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "relation \"" + std::string(norm_schema) + "." + req.table_name +
            "\" does not exist");
  }

  // Check `indexes_by_name_` BEFORE comparing `cur_tbl_it->second !=
  // old_table_ptr` so two concurrent `CREATE INDEX IF NOT EXISTS` calls on the
  // same table cleanly return the winning index instead of `40001`.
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
  if (cur_tbl_it->second != old_table_ptr) {
    return Status::Error(
        SqlState::SERIALIZATION_FAILURE,
        "table \"" + req.table_name +
            "\" was modified concurrently during CREATE INDEX");
  }
  if (RelationNameExistsLocked(norm_schema, req.index_name, nullptr)) {
    return Status::Error(
        SqlState::DUPLICATE_TABLE,
        "relation \"" + req.index_name + "\" already exists");
  }

  const std::string table_meta_key =
      catalog_detail::TableMetaKey(old_table_ptr->table_id);
  uint64_t committed_ts = 0;

  Status commit_st = txn_mgr->CommitExternalBatch(
      [&](uint64_t commit_ts, rocksdb::WriteBatch* batch) -> Status {
        TableCatalogEntry stamped_table = updated_table;
        stamped_table.indexes.back().created_commit_ts = commit_ts;
        auto serialized_json =
            catalog_detail::SerializeTableJson(stamped_table);
        if (!serialized_json.ok()) {
          return serialized_json.status();
        }

        uint32_t next_idx_to_persist = 0;
        {
          std::lock_guard<std::mutex> persist_lock(meta_seq_persist_mu_);
          next_idx_to_persist =
              ComputeMonotonicNextIndexIdToPersist(assigned_index_id + 1);
        }

        std::string ts_buf;
        rocksdb::EncodeU64Ts(commit_ts, &ts_buf);
        const rocksdb::Slice ts_slice(ts_buf);

        for (const BackfillEntry& entry : backfill_entries) {
          batch->Put(engine_->cf_index(), entry.logical_key, ts_slice,
                     entry.encoded_value);
        }
        batch->Put(engine_->cf_meta(), table_meta_key, serialized_json.value());
        batch->Put(engine_->cf_meta(), kNextIndexIdKey,
                   std::to_string(next_idx_to_persist));
        committed_ts = commit_ts;
        return Status::Ok();
      });
  if (!commit_st.ok()) {
    return commit_st;
  }

  // Publish metadata (with stamped `created_commit_ts`) into in-memory maps
  // ONLY after atomic RocksDB commit succeeds.
  new_index.created_commit_ts = committed_ts;
  updated_table.indexes.back().created_commit_ts = committed_ts;
  next_index_id_ = std::max(next_index_id_, assigned_index_id + 1);

  auto updated_ptr =
      std::make_shared<const TableCatalogEntry>(std::move(updated_table));
  const SchemaObjectKey tbl_key{updated_ptr->schema_name,
                                updated_ptr->table_name};
  const SchemaObjectKey idx_key{new_index.schema_name, new_index.index_name};

  tables_by_name_[tbl_key] = updated_ptr;
  tables_by_id_[table_id] = std::move(updated_ptr);
  indexes_by_name_.emplace(idx_key,
                           IndexLocation{table_id, assigned_index_id});
  ddl_epoch_.fetch_add(1, std::memory_order_release);

  return new_index;
}

Status Catalog::DropIndex(std::string_view schema, std::string_view index_name,
                          bool if_exists, TxnManager* txn_mgr) {
  if (engine_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog::DropIndex called with null RocksEngine");
  }
  if (txn_mgr != nullptr && !txn_mgr->init_status().ok()) {
    return txn_mgr->init_status();
  }

  const std::string_view norm_schema = catalog_detail::NormalizeSchema(schema);
  {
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
    bool target_is_unique = false;
    std::string target_idx_name;
    for (const IndexCatalogEntry& entry : updated_table.indexes) {
      if (entry.index_id == loc.index_id) {
        if (entry.is_constraint) {
          return Status::Error(
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
              "cannot drop index \"" + entry.index_name +
                  "\" because constraint \"" + entry.index_name +
                  "\" requires it");
        }
        target_is_unique = entry.is_unique;
        target_idx_name = entry.index_name;
        break;
      }
    }
    if (target_is_unique) {
      for (const auto& [other_tid, other_tbl] : tables_by_id_) {
        (void)other_tid;
        if (other_tbl == nullptr) continue;
        for (const ForeignKeyConstraintDef& fk : other_tbl->foreign_keys) {
          if (fk.ref_table_id == loc.table_id &&
              !HasCoveringUniqueKey(*tbl_it->second, fk.ref_col_ids,
                                    /*excluded_index_id=*/loc.index_id)) {
            return Status::Errorf(
                SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                "cannot drop index \"{}\" because constraint \"{}\" on table "
                "\"{}\" depends on it",
                target_idx_name, fk.name, other_tbl->table_name);
          }
        }
      }
    }
    const size_t removed = std::erase_if(
        updated_table.indexes, [&](const IndexCatalogEntry& entry) {
          return entry.index_id == loc.index_id;
        });
    if (removed != 1) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog::DropIndex failed to locate index entry on owning table");
    }

    auto serialized = catalog_detail::SerializeTableJson(updated_table);
    if (!serialized.ok()) {
      return serialized.status();
    }

    const std::string idx_prefix =
        KeyCodec::EncodeIndexPrefix(loc.table_id, loc.index_id);
    auto idx_upper_res = catalog_detail::ComputePrefixUpper(
        idx_prefix, "Catalog::DropIndex");
    if (!idx_upper_res.ok()) {
      return idx_upper_res.status();
    }
    std::vector<std::pair<std::string, std::string>> delete_ranges;
    delete_ranges.emplace_back(idx_prefix, std::move(idx_upper_res).value());

    // Defer physical `DeleteRange(cf_data)` behind `gc_drop:<id>` with
    // `drop_ts = commit_ts` (when `txn_mgr != nullptr`) so any pre-existing
    // older snapshot still scanning or referencing this index finishes safely
    // before range tombstones are emitted. Note `seq:next_index_id` is
    // preserved so dropped index IDs are never reused.
    DeferredDropEntry committed_drop;
    if (Status st = PersistDeferredDropBatchLocked(
            txn_mgr, std::move(delete_ranges),
            [&](rocksdb::WriteBatch* batch) {
              batch->Put(engine_->cf_meta(),
                         catalog_detail::TableMetaKey(loc.table_id),
                         serialized.value());
            },
            &committed_drop);
        !st.ok()) {
      return st;
    }

    pending_drops_.emplace(committed_drop.drop_id, std::move(committed_drop));
    auto updated_ptr =
        std::make_shared<const TableCatalogEntry>(std::move(updated_table));
    const SchemaObjectKey tbl_key{updated_ptr->schema_name,
                                  updated_ptr->table_name};
    tables_by_name_[tbl_key] = updated_ptr;
    tables_by_id_[loc.table_id] = std::move(updated_ptr);
    indexes_by_name_.erase(idx_it);
    ddl_epoch_.fetch_add(1, std::memory_order_release);
  }

  // Deferred drops wake background GC via `HasReclaimableDeferredDrops(safe_gc_ts)`
  // once `safe_gc_ts >= drop_ts`, avoiding wasted compactions while a long
  // OLAP snapshot still pins `safe_gc_ts < drop_ts`.
  return Status::Ok();
}

// =============================================================================
// Overlay-Aware Catalog Lookups & Sequence Allocation
// =============================================================================

Result<std::shared_ptr<const TableCatalogEntry>> Catalog::GetTable(
    std::string_view schema, std::string_view name) const {
  const std::string_view norm_schema = catalog_detail::NormalizeSchema(schema);
  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* viewer_ov =
      FindOverlayLocked(ScopedCatalogTxnView::CurrentTxnId());

  const std::shared_ptr<const TableCatalogEntry> entry =
      ResolveTableByNameLocked(norm_schema, name, viewer_ov);
  if (!entry) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "relation \"" + std::string(norm_schema) + "." + std::string(name) +
            "\" does not exist");
  }

  return entry;
}

Result<std::shared_ptr<const TableCatalogEntry>> Catalog::GetTableById(
    uint32_t table_id) const {
  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* viewer_ov =
      FindOverlayLocked(ScopedCatalogTxnView::CurrentTxnId());

  const std::shared_ptr<const TableCatalogEntry> entry =
      ResolveTableByIdLocked(table_id, viewer_ov);
  if (!entry) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "table with id " + std::to_string(table_id) + " does not exist");
  }

  return entry;
}

std::vector<std::shared_ptr<const TableCatalogEntry>> Catalog::ListTables()
    const {
  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* viewer_ov =
      FindOverlayLocked(ScopedCatalogTxnView::CurrentTxnId());

  std::vector<std::shared_ptr<const TableCatalogEntry>> tables;
  if (viewer_ov == nullptr) {
    tables.reserve(tables_by_id_.size());
    for (const auto& [tid, entry] : tables_by_id_) {
      (void)tid;
      tables.push_back(entry);
    }
  } else {
    const auto& st = viewer_ov->state;
    tables.reserve(tables_by_id_.size() + st.upserted_tables.size());
    for (const auto& [tid, entry] : tables_by_id_) {
      if (st.deleted_table_ids.contains(tid)) {
        continue;
      }
      if (const auto up_it = st.upserted_tables.find(tid);
          up_it != st.upserted_tables.end()) {
        tables.push_back(up_it->second);
      } else {
        tables.push_back(entry);
      }
    }
    for (const auto& [tid, entry] : st.upserted_tables) {
      if (st.deleted_table_ids.contains(tid)) {
        continue;
      }
      if (tables_by_id_.find(tid) == tables_by_id_.end()) {
        tables.push_back(entry);
      }
    }
  }

  // Sort deterministically by `table_id` ascending so bare `ANALYZE;` and
  // `pg_catalog` views process tables in a reproducible order.
  std::sort(tables.begin(), tables.end(),
            [](const std::shared_ptr<const TableCatalogEntry>& a,
               const std::shared_ptr<const TableCatalogEntry>& b) {
              return a->table_id < b->table_id;
            });

  return tables;
}

// Returns true iff refreshed `next` statistics differ materially from `prev`
// (row count crossed `0` or shifted by `>= 20%`, column/extended-stats count
// changed, any column NDV shifted by `>= 2x`, or MCV presence / top-1
// frequency shifted by `>= 0.05`). Used by `AUTO-ANALYZE` (`force_bump_version
// = false`) to avoid invalidating prepared statement caches on steady-state
// OLTP updates while still triggering replans on real data-skew shifts.
[[nodiscard]] bool TableStatsChangedMaterially(
    const TableStats& prev, const TableStats& next) noexcept {
  if ((prev.row_count == 0) != (next.row_count == 0)) {
    return true;
  }

  if (prev.row_count > 0) {
    const uint64_t diff = (next.row_count >= prev.row_count)
                              ? (next.row_count - prev.row_count)
                              : (prev.row_count - next.row_count);
    if (diff >= (prev.row_count + 4) / 5) {
      return true;
    }
  }

  if (prev.column_stats.size() != next.column_stats.size() ||
      prev.extended_stats.size() != next.extended_stats.size()) {
    return true;
  }

  for (const ColumnStats& p : prev.column_stats) {
    const ColumnStats* matched = nullptr;
    for (const ColumnStats& n : next.column_stats) {
      if (n.col_id == p.col_id) {
        matched = &n;
        break;
      }
    }
    if (matched == nullptr) {
      return true;
    }

    if ((p.ndv == 0) != (matched->ndv == 0)) {
      return true;
    }
    if (p.ndv > 0 &&
        (matched->ndv >= p.ndv * 2 || p.ndv >= matched->ndv * 2)) {
      return true;
    }

    if (std::abs(p.null_frac - matched->null_frac) >= 0.05) {
      return true;
    }

    const double prev_top_mcv = p.mcv.empty() ? 0.0 : p.mcv[0].freq;
    const double next_top_mcv = matched->mcv.empty() ? 0.0 : matched->mcv[0].freq;
    if (std::abs(prev_top_mcv - next_top_mcv) >= 0.05) {
      return true;
    }
  }

  return false;
}

Status Catalog::UpdateTableStats(const TableStats& stats,
                                 std::optional<uint64_t> analyzed_at_mods,
                                 bool force_bump_version) {
  if (engine_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::UpdateTableStats called with null RocksEngine");
  }

  // Strict lock hierarchy: `stats_persist_mu_` -> `cache_mu_`. Serializing
  // stats WAL persistence under `stats_persist_mu_` allows the slow RocksDB
  // `WriteBatch(sync_wal_)` fsync to execute completely OUTSIDE `cache_mu_`,
  // preventing `ANALYZE` / `AUTO-ANALYZE` from stalling OLTP metadata readers.
  std::lock_guard<std::mutex> persist_lock(stats_persist_mu_);

  const uint64_t viewer_txn_id = ScopedCatalogTxnView::CurrentTxnId();
  std::shared_ptr<const TableCatalogEntry> tbl;
  std::shared_ptr<const TableCatalogEntry> initial_committed_ptr;
  uint64_t initial_stats_ver = 0;
  uint32_t tid = 0;

  // Phase 1 (microsecond shared `cache_mu_`): snapshot table metadata and
  // `stats_versions_[tid]` so Phase 3 detects any concurrent `DROP TABLE`,
  // `TRUNCATE`, or `ALTER TABLE`. Reject uncommitted transactional DDL targets
  // so `ANALYZE` never leaks uncommitted schema/stats directly into global
  // `cf_meta` or `stats_by_table_id_`.
  {
    std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
    const TxnCatalogOverlay* viewer_ov = FindOverlayLocked(viewer_txn_id);
    tbl = ResolveTableByIdLocked(stats.table_id, viewer_ov);
    if (!tbl) {
      return Status::Error(
          SqlState::UNDEFINED_TABLE,
          "table with id " + std::to_string(stats.table_id) +
              " does not exist");
    }

    tid = tbl->table_id;
    if (viewer_ov != nullptr &&
        (viewer_ov->state.upserted_tables.contains(tid) ||
         viewer_ov->state.deleted_table_ids.contains(tid) ||
         viewer_ov->state.cleared_stats_table_ids.contains(tid))) {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "ANALYZE cannot run on uncommitted transactional DDL changes");
    }

    const auto cit = tables_by_id_.find(tid);
    if (cit == tables_by_id_.end()) {
      return Status::Error(
          SqlState::UNDEFINED_TABLE,
          "table with id " + std::to_string(tid) + " does not exist");
    }
    initial_committed_ptr = cit->second;
    if (const auto vit = stats_versions_.find(tid);
        vit != stats_versions_.end()) {
      initial_stats_ver = vit->second;
    }
  }

  // Phase 2 (ZERO `cache_mu_` held): validate, serialize, and persist stats to
  // `cf_meta` without blocking any concurrent metadata reader or writer.
  TableStats normalized;
  if (Status st = catalog_detail::ValidateAndNormalizeTableStats(stats, *tbl,
                                                                 &normalized);
      !st.ok()) {
    return st;
  }

  auto serialized = catalog_detail::SerializeTableStatsJson(normalized);
  if (!serialized.ok()) {
    return serialized.status();
  }

  {
    rocksdb::WriteBatch batch;
    batch.Put(engine_->cf_meta(),
              catalog_detail::StatsMetaKey(normalized.table_id),
              serialized.value());
    if (Status st = engine_->WriteBatch(&batch, sync_wal_); !st.ok()) {
      return st;
    }
  }

  // Phase 3 (microsecond unique `cache_mu_`): publish in-memory stats ONLY if
  // neither the committed table definition nor `stats_versions_[tid]` changed
  // while the WAL write was in flight; otherwise repair/delete the stale
  // `cf_meta` key outside `cache_mu_` so `DROP`/`TRUNCATE`/`ALTER` clears
  // never resurrect.
  bool published = false;
  bool table_dropped = false;
  bool repair_delete_key = false;
  std::optional<TableStats> repair_repersist;
  {
    std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);
    const auto cur_tbl_it = tables_by_id_.find(tid);
    const uint64_t cur_ver =
        stats_versions_.contains(tid) ? stats_versions_.at(tid) : 0;
    if (cur_tbl_it == tables_by_id_.end()) {
      table_dropped = true;
      repair_delete_key = true;
    } else if (cur_tbl_it->second != initial_committed_ptr ||
               cur_ver != initial_stats_ver) {
      if (const auto cur_st_it = stats_by_table_id_.find(tid);
          cur_st_it != stats_by_table_id_.end()) {
        repair_repersist = cur_st_it->second;
      } else {
        repair_delete_key = true;
      }
    } else {
      const auto prev_ver_it = versioned_stats_by_table_id_.find(tid);
      const bool should_bump_ver =
          force_bump_version ||
          prev_ver_it == versioned_stats_by_table_id_.end() ||
          TableStatsChangedMaterially(prev_ver_it->second, normalized);

      if (should_bump_ver) {
        versioned_stats_by_table_id_[tid] = normalized;
        stats_versions_[tid] = next_stats_version_++;
      }
      stats_by_table_id_[tid] = std::move(normalized);
      published = true;
    }
  }

  if (!published) {
    if (repair_delete_key) {
      rocksdb::WriteBatch cleanup;
      cleanup.Delete(engine_->cf_meta(), catalog_detail::StatsMetaKey(tid));
      (void)engine_->WriteBatch(&cleanup, /*sync_wal=*/false);
    } else if (repair_repersist.has_value()) {
      if (auto re_json =
              catalog_detail::SerializeTableStatsJson(*repair_repersist);
          re_json.ok()) {
        rocksdb::WriteBatch repair;
        repair.Put(engine_->cf_meta(), catalog_detail::StatsMetaKey(tid),
                   re_json.value());
        (void)engine_->WriteBatch(&repair, /*sync_wal=*/false);
      }
    }
    if (table_dropped) {
      return Status::Error(
          SqlState::UNDEFINED_TABLE,
          "table with id " + std::to_string(tid) + " does not exist");
    }
    return Status::Ok();
  }

  // Advance `analyzed_at_modifications` strictly AFTER releasing `cache_mu_` so
  // `mutation_mu_` remains an independent leaf mutex. Use `find()` rather than
  // `operator[]` so a table dropped concurrently via `EraseTableMutations()`
  // is never re-inserted into `mutation_counters_`.
  {
    std::lock_guard<std::mutex> mut_lock(mutation_mu_);
    if (auto it = mutation_counters_.find(tid);
        it != mutation_counters_.end()) {
      TableMutationCounter& counter = it->second;
      const uint64_t observed =
          analyzed_at_mods.value_or(counter.total_modifications);
      counter.analyzed_at_modifications =
          std::max(counter.analyzed_at_modifications,
                   std::min(observed, counter.total_modifications));
    }
  }

  return Status::Ok();
}

void Catalog::RecordCommittedTableMutations(
    const std::unordered_map<uint32_t, uint64_t>& counts) {
  if (counts.empty()) {
    return;
  }

  std::lock_guard<std::mutex> mut_lock(mutation_mu_);
  for (const auto& [tid, delta] : counts) {
    if (delta == 0) {
      continue;
    }
    mutation_counters_[tid].total_modifications += delta;
  }
}

uint64_t Catalog::SnapshotTableModificationCount(
    uint32_t table_id) const noexcept {
  std::lock_guard<std::mutex> mut_lock(mutation_mu_);
  const auto it = mutation_counters_.find(table_id);
  return (it != mutation_counters_.end()) ? it->second.total_modifications : 0;
}

uint64_t Catalog::GetTablePendingModifications(
    uint32_t table_id) const noexcept {
  std::lock_guard<std::mutex> mut_lock(mutation_mu_);
  const auto it = mutation_counters_.find(table_id);
  if (it == mutation_counters_.end()) {
    return 0;
  }
  const TableMutationCounter& c = it->second;
  return (c.total_modifications >= c.analyzed_at_modifications)
             ? (c.total_modifications - c.analyzed_at_modifications)
             : 0;
}

void Catalog::ResetTableMutations(uint32_t table_id) noexcept {
  std::lock_guard<std::mutex> mut_lock(mutation_mu_);
  if (auto it = mutation_counters_.find(table_id);
      it != mutation_counters_.end()) {
    it->second.analyzed_at_modifications = it->second.total_modifications;
  }
}

void Catalog::EraseTableMutations(uint32_t table_id) noexcept {
  std::lock_guard<std::mutex> mut_lock(mutation_mu_);
  mutation_counters_.erase(table_id);
}

std::vector<uint32_t> Catalog::GetTablesDueForAutoAnalyze(
    uint64_t threshold, double scale_factor) const {
  // Phase 1: snapshot candidate `(table_id, pending_changes)` under leaf
  // `mutation_mu_`, then release it BEFORE acquiring shared `cache_mu_`.
  std::vector<std::pair<uint32_t, uint64_t>> candidates;
  {
    std::lock_guard<std::mutex> mut_lock(mutation_mu_);
    candidates.reserve(mutation_counters_.size());
    for (const auto& [tid, c] : mutation_counters_) {
      const uint64_t pending =
          (c.total_modifications >= c.analyzed_at_modifications)
              ? (c.total_modifications - c.analyzed_at_modifications)
              : 0;
      if (pending > 0 && pending >= threshold) {
        candidates.emplace_back(tid, pending);
      }
    }
  }

  if (candidates.empty()) {
    return {};
  }

  // Phase 2: evaluate `pending >= threshold + floor(scale_factor * base_rows)`
  // against live cataloged tables under shared `cache_mu_`.
  const double safe_scale =
      (std::isfinite(scale_factor) && scale_factor > 0.0) ? scale_factor : 0.0;
  std::vector<uint32_t> due;
  {
    std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
    for (const auto& [tid, pending] : candidates) {
      const auto tbl_it = tables_by_id_.find(tid);
      if (tbl_it == tables_by_id_.end() || !tbl_it->second) {
        continue;
      }
      if (tbl_it->second->schema_name == kPgCatalogSchema) {
        continue;
      }

      uint64_t baseline_rows = 0;
      if (const auto st_it = stats_by_table_id_.find(tid);
          st_it != stats_by_table_id_.end()) {
        baseline_rows = st_it->second.row_count;
      }

      const uint64_t scaled_extra = static_cast<uint64_t>(
          std::floor(safe_scale * static_cast<double>(baseline_rows)));
      const uint64_t required =
          (threshold <= std::numeric_limits<uint64_t>::max() - scaled_extra)
              ? (threshold + scaled_extra)
              : std::numeric_limits<uint64_t>::max();
      if (pending >= required) {
        due.push_back(tid);
      }
    }
  }

  std::sort(due.begin(), due.end());
  return due;
}

uint64_t Catalog::GetTableStatsVersion(uint32_t table_id) const noexcept {
  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
  const auto it = stats_versions_.find(table_id);
  return (it != stats_versions_.end()) ? it->second : 0;
}

std::optional<TableStats> Catalog::GetTableStats(uint32_t table_id) const {
  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
  if (const TxnCatalogOverlay* viewer_ov =
          FindOverlayLocked(ScopedCatalogTxnView::CurrentTxnId());
      viewer_ov != nullptr) {
    const auto& st = viewer_ov->state;
    if (st.deleted_table_ids.contains(table_id) ||
        st.created_table_ids.contains(table_id) ||
        st.cleared_stats_table_ids.contains(table_id)) {
      return std::nullopt;
    }
  }

  const auto it = stats_by_table_id_.find(table_id);
  if (it == stats_by_table_id_.end()) {
    return std::nullopt;
  }
  return it->second;
}

Result<IndexCatalogEntry> Catalog::GetIndex(std::string_view schema,
                                            std::string_view index_name) const {
  const std::string_view norm_schema = catalog_detail::NormalizeSchema(schema);
  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* viewer_ov =
      FindOverlayLocked(ScopedCatalogTxnView::CurrentTxnId());

  auto resolved = ResolveIndexLocked(norm_schema, index_name, viewer_ov);
  if (!resolved.ok()) {
    return resolved.status();
  }
  if (!resolved.value().has_value()) {
    return Status::Error(
        SqlState::UNDEFINED_OBJECT,
        "index \"" + std::string(norm_schema) + "." + std::string(index_name) +
            "\" does not exist");
  }
  return *resolved.value();
}

Result<ResolvedExtendedStat> Catalog::GetExtendedStat(
    std::string_view schema_name, std::string_view stat_name) const {
  const std::string_view norm_schema =
      catalog_detail::NormalizeSchema(schema_name);
  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* viewer_ov =
      FindOverlayLocked(ScopedCatalogTxnView::CurrentTxnId());

  auto resolved = ResolveExtStatLocked(norm_schema, stat_name, viewer_ov);
  if (!resolved.has_value()) {
    return Status::Errorf(SqlState::UNDEFINED_OBJECT,
                          "statistics object \"{}.{}\" does not exist",
                          norm_schema, stat_name);
  }
  return *resolved;
}

Result<ResolvedExtendedStat> Catalog::ResolveExtendedStat(
    std::string_view schema_name, std::string_view stat_name) const {
  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* viewer_ov =
      FindOverlayLocked(ScopedCatalogTxnView::CurrentTxnId());

  if (!schema_name.empty()) {
    const std::string_view norm_schema =
        catalog_detail::NormalizeSchema(schema_name);
    auto resolved = ResolveExtStatLocked(norm_schema, stat_name, viewer_ov);
    if (!resolved.has_value()) {
      return Status::Errorf(SqlState::UNDEFINED_OBJECT,
                            "statistics object \"{}.{}\" does not exist",
                            norm_schema, stat_name);
    }
    return *resolved;
  }

  for (const std::string& sch :
       ResolveEffectiveSearchPathLocked(/*prepend_implicit_pg_catalog=*/false,
                                        viewer_ov)) {
    if (auto resolved = ResolveExtStatLocked(sch, stat_name, viewer_ov);
        resolved.has_value()) {
      return *resolved;
    }
  }

  return Status::Errorf(SqlState::UNDEFINED_OBJECT,
                        "statistics object \"{}\" does not exist", stat_name);
}

std::vector<ResolvedExtendedStat> Catalog::ListExtendedStats() const {
  std::vector<ResolvedExtendedStat> out;
  const auto tables = ListTables();
  for (const auto& tbl : tables) {
    if (tbl == nullptr) {
      continue;
    }
    for (const ExtendedStatDef& def : tbl->extended_stats) {
      out.push_back(ResolvedExtendedStat{tbl->table_id, def});
    }
  }
  std::sort(out.begin(), out.end(),
            [](const ResolvedExtendedStat& a, const ResolvedExtendedStat& b) {
              return a.def.stat_id < b.def.stat_id;
            });
  return out;
}

std::vector<std::shared_ptr<const TableCatalogEntry>>
Catalog::ListTablesWithExtendedStatsInSchema(
    std::string_view schema_name) const {
  const std::string_view norm_schema =
      catalog_detail::NormalizeSchema(schema_name);
  std::vector<std::shared_ptr<const TableCatalogEntry>> out;
  for (const auto& tbl : ListTables()) {
    if (tbl == nullptr) {
      continue;
    }
    for (const ExtendedStatDef& def : tbl->extended_stats) {
      if (def.schema_name == norm_schema) {
        out.push_back(tbl);
        break;
      }
    }
  }
  return out;
}

std::string Catalog::SynthesizeAnonymousStatName(
    std::string_view schema_name, std::string_view table_name,
    const std::vector<std::string>& col_names) const {
  constexpr size_t kMaxPgIdentBytes = 63;
  const std::string_view norm_schema =
      catalog_detail::NormalizeSchema(schema_name);

  // Build base `<table_name>_<c1>_<c2>...` without `_stat` suffix, then trim
  // so `base + "_stat"` (and `_<n>` suffix when colliding) fits in 63 bytes.
  std::string stem(table_name);
  for (const std::string& col : col_names) {
    stem.push_back('_');
    stem.append(col);
  }
  const std::string suffix = "_stat";

  auto make_candidate = [&](uint32_t seq) -> std::string {
    std::string tail = suffix;
    if (seq > 0) {
      tail.push_back('_');
      tail += std::to_string(seq);
    }
    const size_t max_stem =
        (kMaxPgIdentBytes > tail.size()) ? (kMaxPgIdentBytes - tail.size()) : 1;
    size_t cut = std::min(stem.size(), max_stem);
    if (cut < stem.size()) {
      // Never slice in the middle of a multi-byte UTF-8 codepoint (continuation
      // bytes start with binary `10xxxxxx`), so persisted catalog JSON always
      // remains valid UTF-8.
      while (cut > 0 &&
             (static_cast<unsigned char>(stem[cut]) & 0xC0u) == 0x80u) {
        --cut;
      }
    }
    std::string cand = stem.substr(0, cut);
    cand += tail;
    return cand;
  };

  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* viewer_ov =
      FindOverlayLocked(ScopedCatalogTxnView::CurrentTxnId());

  for (uint32_t seq = 0; seq < 1000000; ++seq) {
    std::string cand = make_candidate(seq);
    if (!ResolveExtStatLocked(norm_schema, cand, viewer_ov).has_value()) {
      return cand;
    }
  }
  return make_candidate(0);
}

Result<int64_t> Catalog::AllocateRowId(uint32_t table_id) {
  if (engine_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog::AllocateRowId called with null RocksEngine");
  }

  // Phase 1 (microsecond shared `cache_mu_` -> `seq_mu_`): handle uncommitted
  // overlay tables strictly in-memory, or fetch/create the per-table
  // `RowIdSequenceSlot` and immediately release BOTH `seq_mu_` and `cache_mu_`!
  std::shared_ptr<RowIdSequenceSlot> slot;
  {
    std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
    if (TxnCatalogOverlay* viewer_ov =
            FindMutableOverlayLocked(ScopedCatalogTxnView::CurrentTxnId());
        viewer_ov != nullptr) {
      const auto& st = viewer_ov->state;
      if (st.deleted_table_ids.contains(table_id)) {
        return Status::Error(
            SqlState::UNDEFINED_TABLE,
            "table with id " + std::to_string(table_id) + " does not exist");
      }
      if (st.created_table_ids.contains(table_id)) {
        // Uncommitted tables created in the current transaction allocate
        // `_rowid` strictly in memory without writing `seq:rowid:<tid>` to
        // `cf_meta` until `COMMIT`.
        std::lock_guard<std::mutex> seq_lock(seq_mu_);
        auto [seq_it, inserted] =
            viewer_ov->staged_rowid_next.emplace(table_id, 1);
        (void)inserted;
        if (seq_it->second == std::numeric_limits<int64_t>::max()) {
          return Status::Error(
              SqlState::NUMERIC_OUT_OF_RANGE,
              "rowid sequence exhausted for table " + std::to_string(table_id));
        }
        const int64_t allocated = seq_it->second;
        ++(seq_it->second);
        return allocated;
      }
    }

    if (tables_by_id_.find(table_id) == tables_by_id_.end()) {
      return Status::Error(
          SqlState::UNDEFINED_TABLE,
          "table with id " + std::to_string(table_id) + " does not exist");
    }

    std::lock_guard<std::mutex> seq_lock(seq_mu_);
    auto& slot_ptr = rowid_seqs_[table_id];
    if (!slot_ptr) {
      slot_ptr = std::make_shared<RowIdSequenceSlot>();
    }
    slot = slot_ptr;
  }

  // Phase 2 (strictly per-table `slot->mu`, ZERO `cache_mu_` or `seq_mu_`
  // held): wait for any in-flight transactional `DROP TABLE` barrier on this
  // table to finish (so `seq:rowid:<tid>` can never resurrect after commit),
  // then advance `slot->next_id` and persist 64-ID chunk rollover WAL fsync
  // without stalling metadata readers or inserts into any other table.
  std::unique_lock<std::mutex> slot_lock(slot->mu);
  while (slot->pending_ddl_barriers > 0) {
    slot_lock.unlock();
    {
      ScopedBlockingWait blocking_wait;
      slot_lock.lock();
      slot->ddl_cv.wait(slot_lock, [&]() {
        return slot->pending_ddl_barriers == 0;
      });
      slot_lock.unlock();
    }
    slot_lock.lock();
  }
  if (slot->dropped) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "table with id " + std::to_string(table_id) + " does not exist");
  }

  // When the in-memory chunk is exhausted (`next_id > persisted_hwm`), persist
  // the next 64-ID high-water mark to `cf_meta` BEFORE handing out `next_id`.
  // This guarantees crash/restart safety: any ID ever returned to a caller is
  // strictly <= `persisted_hwm`, and recovery starts at `persisted_hwm + 1`.
  if (slot->next_id > slot->persisted_hwm) {
    constexpr int64_t kMaxRowId = std::numeric_limits<int64_t>::max();
    if (slot->persisted_hwm >= kMaxRowId) {
      return Status::Error(
          SqlState::NUMERIC_OUT_OF_RANGE,
          "rowid sequence exhausted for table " + std::to_string(table_id));
    }

    const int64_t step = std::min<int64_t>(kRowIdChunkSize,
                                           kMaxRowId - slot->persisted_hwm);
    const int64_t new_hwm = slot->persisted_hwm + step;

    rocksdb::WriteBatch batch;
    batch.Put(engine_->cf_meta(), catalog_detail::RowIdSeqMetaKey(table_id),
              std::to_string(new_hwm));
    if (Status st = engine_->WriteBatch(&batch, sync_wal_); !st.ok()) {
      return st;
    }

    slot->persisted_hwm = new_hwm;
  }

  const int64_t allocated = slot->next_id;
  ++slot->next_id;
  return allocated;
}

void Catalog::IndexTableForeignKeysLocked(const TableCatalogEntry& table) {
  for (const ForeignKeyConstraintDef& fk : table.foreign_keys) {
    auto& bucket = referencing_fks_by_target_id_[fk.ref_table_id];
    bucket.push_back(ReverseFkEntry{table.table_id, fk});
    std::sort(bucket.begin(), bucket.end(),
              [](const ReverseFkEntry& a, const ReverseFkEntry& b) {
                if (a.child_table_id != b.child_table_id) {
                  return a.child_table_id < b.child_table_id;
                }
                return a.fk.fk_id < b.fk.fk_id;
              });
  }
}

void Catalog::UnindexTableForeignKeysLocked(const TableCatalogEntry& table) {
  for (const ForeignKeyConstraintDef& fk : table.foreign_keys) {
    const auto it = referencing_fks_by_target_id_.find(fk.ref_table_id);
    if (it == referencing_fks_by_target_id_.end()) {
      continue;
    }
    std::erase_if(it->second, [&](const ReverseFkEntry& entry) {
      return entry.child_table_id == table.table_id;
    });
    if (it->second.empty()) {
      referencing_fks_by_target_id_.erase(it);
    }
  }
}

void Catalog::RebuildReverseFkIndexLocked() {
  referencing_fks_by_target_id_.clear();
  for (const auto& [tid, tbl] : tables_by_id_) {
    (void)tid;
    if (tbl != nullptr && !tbl->foreign_keys.empty()) {
      IndexTableForeignKeysLocked(*tbl);
    }
  }
}

std::vector<
    std::pair<std::shared_ptr<const TableCatalogEntry>, ForeignKeyConstraintDef>>
Catalog::ListReferencingForeignKeys(uint32_t parent_table_id) const {
  std::vector<
      std::pair<std::shared_ptr<const TableCatalogEntry>, ForeignKeyConstraintDef>>
      result;

  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* viewer_ov =
      FindOverlayLocked(ScopedCatalogTxnView::CurrentTxnId());

  // OLTP O(1) fast path (`viewer_ov == nullptr` — 99.9% of UPDATE/DELETE):
  // single hash probe into `referencing_fks_by_target_id_`, returning empty
  // immediately with zero allocations when no child table references
  // `parent_table_id`!
  if (viewer_ov == nullptr) {
    const auto it = referencing_fks_by_target_id_.find(parent_table_id);
    if (it == referencing_fks_by_target_id_.end()) {
      return result;
    }
    result.reserve(it->second.size());
    for (const ReverseFkEntry& entry : it->second) {
      if (const auto tbl_it = tables_by_id_.find(entry.child_table_id);
          tbl_it != tables_by_id_.end() && tbl_it->second != nullptr) {
        result.emplace_back(tbl_it->second, entry.fk);
      }
    }
    return result;
  }

  // Transactional-DDL overlay path: merge committed reverse-FK entries
  // (excluding overlay-deleted or overlay-upserted child tables) with only
  // `viewer_ov->state.upserted_tables`.
  const auto& st = viewer_ov->state;
  if (const auto it = referencing_fks_by_target_id_.find(parent_table_id);
      it != referencing_fks_by_target_id_.end()) {
    for (const ReverseFkEntry& entry : it->second) {
      if (st.deleted_table_ids.contains(entry.child_table_id) ||
          st.upserted_tables.contains(entry.child_table_id)) {
        continue;
      }
      if (const auto tbl_it = tables_by_id_.find(entry.child_table_id);
          tbl_it != tables_by_id_.end() && tbl_it->second != nullptr) {
        result.emplace_back(tbl_it->second, entry.fk);
      }
    }
  }

  for (const auto& [tid, tbl] : st.upserted_tables) {
    if (st.deleted_table_ids.contains(tid) || tbl == nullptr ||
        tbl->foreign_keys.empty()) {
      continue;
    }
    for (const ForeignKeyConstraintDef& fk : tbl->foreign_keys) {
      if (fk.ref_table_id == parent_table_id) {
        result.emplace_back(tbl, fk);
      }
    }
  }

  std::sort(result.begin(), result.end(),
            [](const auto& a, const auto& b) {
              if (a.first->table_id != b.first->table_id) {
                return a.first->table_id < b.first->table_id;
              }
              return a.second.fk_id < b.second.fk_id;
            });
  return result;
}

bool Catalog::HasCoveringUniqueKey(const TableCatalogEntry& table,
                                   const std::vector<uint32_t>& ref_col_ids,
                                   uint32_t excluded_index_id,
                                   bool exclude_pk) noexcept {
  if (ref_col_ids.empty()) {
    return false;
  }

  // Sort a copy of `ref_col_ids` for exact order-insensitive set comparison
  // (PostgreSQL allows `REFERENCES parent(b, a)` when `UNIQUE(a, b)` exists).
  std::vector<uint32_t> target = ref_col_ids;
  std::sort(target.begin(), target.end());
  if (std::adjacent_find(target.begin(), target.end()) != target.end()) {
    return false;
  }

  auto matches_col_indices = [&](const std::vector<uint32_t>& col_indices) {
    if (col_indices.size() != target.size()) {
      return false;
    }
    std::vector<uint32_t> candidate;
    candidate.reserve(col_indices.size());
    for (uint32_t ci : col_indices) {
      if (ci >= table.columns.size()) {
        return false;
      }
      candidate.push_back(table.columns[ci].col_id);
    }
    std::sort(candidate.begin(), candidate.end());
    return candidate == target;
  };

  if (!exclude_pk && !table.has_hidden_rowid && !table.pk_col_indices.empty() &&
      matches_col_indices(table.pk_col_indices)) {
    return true;
  }

  for (const IndexCatalogEntry& idx : table.indexes) {
    if (!idx.is_unique || idx.index_id == excluded_index_id) {
      continue;
    }
    std::vector<uint32_t> idx_cols;
    idx_cols.reserve(idx.key_columns.size());
    for (const IndexColumnDef& kc : idx.key_columns) {
      idx_cols.push_back(kc.col_idx);
    }
    if (matches_col_indices(idx_cols)) {
      return true;
    }
  }

  return false;
}

Status Catalog::CheckTableSnapshotCompatible(const TableCatalogEntry& table,
                                             const Transaction& txn) {
  if (table.min_compatible_read_ts > 0 &&
      txn.read_ts() < table.min_compatible_read_ts) {
    return Status::Error(
        SqlState::SERIALIZATION_FAILURE,
        "could not serialize access due to concurrent schema alteration on "
        "table \"" +
            table.table_name + "\"");
  }
  return Status::Ok();
}

}  // namespace rocksql
