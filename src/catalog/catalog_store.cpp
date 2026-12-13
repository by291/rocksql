// =============================================================================
// catalog/catalog_store.cpp — UDT `cf_meta` Catalog Store & Immutable Snapshots
// =============================================================================
//
// Implements:
//   - UDT `cf_meta` (`0x03`) bootstrap (`schema:1 "public"` at `ts = 0` plus
//     `cf_sys["meta:schemas_initialized"] = "1"`), startup scan, and immutable
//     `CatalogSnapshot` construction (`ankerl::unordered_dense`).
//   - Mutex-guarded per-transaction RYOW snapshot cache (`ryow_cache_mu_`)
//     overlaying `txn->ForEachMetaWriteIncludingStatement(...)` onto the
//     committed snapshot.
//   - All transactional DDL staging (`Table`, `Index` with bounded streaming
//     backfill, `ExtendedStat`, `Schema`, `View`, `CompositeType`, `Sequence`).
//   - Commit-time validation, `pending_*_commit_ts_stamp` stamping, ghost
//     delete suppression, `cf_meta` + `cf_sys` staging, and atomic publication.
// =============================================================================

#include "catalog/catalog_store.hpp"

#include <algorithm>
#include <cassert>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "catalog/catalog_codec.hpp"
#include "catalog/deferred_drop_queue.hpp"
#include "catalog/sequence_manager.hpp"
#include "catalog/stats_manager.hpp"
#include "catalog/table_row_codec.hpp"
#include "runtime/observability/logging.hpp"
#include "runtime/observability/session_activity.hpp"
#include "runtime/resource/sorted_spill_file.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"

namespace rocksql {
namespace {

[[nodiscard]] inline uint64_t SnapshotReaderHint(
    const Transaction* viewer_txn) noexcept {
  return viewer_txn != nullptr ? viewer_txn->txn_id() : 0;
}

[[nodiscard]] std::string_view NormalizeSchema(
    std::string_view schema) noexcept {
  return schema.empty() ? std::string_view{CatalogStore::kDefaultSchema}
                        : schema;
}

[[nodiscard]] bool IsReservedSchemaName(std::string_view schema_name) noexcept {
  return schema_name.starts_with("pg_");
}

[[nodiscard]] bool IsHiddenRowIdColumn(const TableCatalogEntry& table,
                                       uint32_t col_idx) noexcept {
  return table.has_hidden_rowid && !table.columns.empty() &&
         col_idx + 1 == table.columns.size();
}

[[nodiscard]] bool IsValidColumnStorageType(const LogicalType& type) noexcept {
  if (type.id == TypeId::INVALID || type.id == TypeId::SQL_NULL) {
    return false;
  }
  if (type.id == TypeId::NUMERIC) {
    return LogicalType::IsValidNumericSpec(type.precision, type.scale);
  }
  if (type.id == TypeId::ARRAY) {
    return type.extra_info != nullptr &&
           IsValidColumnStorageType(type.ArrayElemType());
  }
  if (type.id == TypeId::STRUCT) {
    const StructTypeInfo* si = type.GetStructInfo();
    if (si == nullptr || si->fields.empty()) {
      return false;
    }
    for (const StructField& f : si->fields) {
      if (f.name.empty() || !IsValidColumnStorageType(f.type)) {
        return false;
      }
    }
  }
  return true;
}

[[nodiscard]] bool ParseUnsignedDecimalU64(std::string_view text,
                                           uint64_t* out) noexcept {
  if (text.empty()) {
    return false;
  }
  uint64_t val = 0;
  const char* begin = text.data();
  const char* end = text.data() + text.size();
  const auto [ptr, ec] = std::from_chars(begin, end, val);
  if (ec != std::errc{} || ptr != end) {
    return false;
  }
  *out = val;
  return true;
}

template <typename T>
void DeduplicateAndSort(std::vector<T>& vec) {
  std::sort(vec.begin(), vec.end());
  vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
}

// Returns true iff `old_tbl` and `new_tbl` are identical across every
// persisted field EXCEPT `columnar_replica`. Used as a defense-in-depth guard
// in `ValidateStageAndCommitDdl` so `schema_epoch` bumping can never be skipped
// if any non-replica table field changed.
[[nodiscard]] bool TableDiffersOnlyInColumnarReplica(
    const TableCatalogEntry& old_tbl,
    const TableCatalogEntry& new_tbl) noexcept {
  return old_tbl.table_id == new_tbl.table_id &&
         old_tbl.schema_name == new_tbl.schema_name &&
         old_tbl.table_name == new_tbl.table_name &&
         old_tbl.schema_version == new_tbl.schema_version &&
         old_tbl.next_col_id == new_tbl.next_col_id &&
         old_tbl.next_fk_id == new_tbl.next_fk_id &&
         old_tbl.min_compatible_read_ts == new_tbl.min_compatible_read_ts &&
         old_tbl.pending_min_compatible_read_ts_stamp ==
             new_tbl.pending_min_compatible_read_ts_stamp &&
         old_tbl.pk_constraint_name == new_tbl.pk_constraint_name &&
         old_tbl.columns == new_tbl.columns &&
         old_tbl.pk_col_indices == new_tbl.pk_col_indices &&
         old_tbl.has_hidden_rowid == new_tbl.has_hidden_rowid &&
         old_tbl.indexes == new_tbl.indexes &&
         old_tbl.check_constraints == new_tbl.check_constraints &&
         old_tbl.foreign_keys == new_tbl.foreign_keys &&
         old_tbl.extended_stats == new_tbl.extended_stats &&
         old_tbl.schema_history == new_tbl.schema_history &&
         old_tbl.storage_id == new_tbl.storage_id &&
         old_tbl.storage_history == new_tbl.storage_history;
}

[[nodiscard]] Result<std::string> ComputePrefixUpper(std::string_view prefix,
                                                     std::string_view context) {
  std::string upper = KeyCodec::PrefixUpperBound(prefix);
  if (upper.empty()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string(context) + ": failed to compute exclusive upper bound");
  }
  return upper;
}

[[nodiscard]] Status AppendTableAndIndexDeleteRanges(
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

[[nodiscard]] Status ValidateCreateIndexRequest(const CreateIndexRequest& req) {
  if (req.index_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "index name cannot be empty");
  }
  if (req.table_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "table name cannot be empty");
  }
  if (req.key_columns.empty()) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "index \"" + req.index_name + "\" must specify at least one column");
  }
  return Status::Ok();
}

[[nodiscard]] Status ValidateIndexKeyColumns(
    const TableCatalogEntry& table, std::string_view index_name,
    const std::vector<IndexColumnDef>& key_columns) {
  std::unordered_set<uint32_t> seen_cols;
  seen_cols.reserve(key_columns.size());
  for (const IndexColumnDef& kc : key_columns) {
    if (kc.col_idx >= table.columns.size() ||
        IsHiddenRowIdColumn(table, kc.col_idx)) {
      return Status::Error(
          SqlState::UNDEFINED_COLUMN,
          "column index " + std::to_string(kc.col_idx) + " in index \"" +
              std::string(index_name) + "\" does not exist");
    }
    if (!seen_cols.insert(kc.col_idx).second) {
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "column \"" + table.columns[kc.col_idx].name +
              "\" appears twice in index \"" + std::string(index_name) + "\"");
    }
  }
  return Status::Ok();
}

[[nodiscard]] Status ValidateCreateViewRequest(const CreateViewRequest& req) {
  if (req.view_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "view name cannot be empty");
  }
  if (req.query_sql.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "view query definition cannot be empty");
  }
  if (req.columns.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "view \"" + req.view_name +
                             "\" must have at least one column");
  }

  std::unordered_set<std::string_view> seen_cols;
  seen_cols.reserve(req.columns.size());
  for (const ViewColumnDef& col : req.columns) {
    if (col.name.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "view column name cannot be empty");
    }
    if (col.type.id == TypeId::INVALID || col.type.id == TypeId::SQL_NULL) {
      return Status::Error(
          SqlState::INVALID_TABLE_DEFINITION,
          "view column \"" + col.name + "\" has unsupported type");
    }
    if (!seen_cols.insert(col.name).second) {
      return Status::Error(SqlState::DUPLICATE_COLUMN,
                           "column \"" + col.name +
                               "\" specified more than once");
    }
  }
  return Status::Ok();
}

[[nodiscard]] Status BuildValidatedTableEntry(const CreateTableRequest& req,
                                              TableCatalogEntry* out_entry) {
  if (req.table_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "table name cannot be empty");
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

  ankerl::unordered_dense::map<std::string_view, uint32_t> col_index_by_name;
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
        src.name == CatalogStore::kHiddenRowIdColumnName) {
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "column name \"_rowid\" conflicts with internal row identifier");
    }

    const uint32_t col_idx = static_cast<uint32_t>(i);
    ColumnDef col_def{
        col_idx,
        src.name,
        src.type,
        src.nullable,
        src.default_expr_sql,
        src.identity,
        src.identity_seq_id,
    };
    col_def.default_seq_refs = src.default_seq_refs;
    entry.columns.push_back(std::move(col_def));

    const auto [it, inserted] =
        col_index_by_name.emplace(entry.columns.back().name, col_idx);
    if (!inserted) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "column \"" + src.name +
                               "\" specified more than once");
    }
  }

  if (req.pk_column_names.empty()) {
    const uint32_t rowid_idx = static_cast<uint32_t>(entry.columns.size());
    entry.columns.push_back(ColumnDef{
        rowid_idx,
        CatalogStore::kHiddenRowIdColumnName,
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

      entry.columns[pk_idx].nullable = false;
      entry.pk_col_indices.push_back(pk_idx);
    }
  }

  entry.next_col_id = static_cast<uint32_t>(entry.columns.size());
  entry.next_fk_id = 1;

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
      if (!seen_check_names.insert(entry.check_constraints.back().name)
               .second) {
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

[[nodiscard]] bool LogicalTypeReferencesOid(const LogicalType& t,
                                            uint32_t target_oid) noexcept {
  if (t.id == TypeId::ARRAY && t.extra_info != nullptr) {
    return LogicalTypeReferencesOid(t.ArrayElemType(), target_oid);
  }
  if (t.id == TypeId::STRUCT) {
    const StructTypeInfo* si = t.GetStructInfo();
    if (si == nullptr) {
      return false;
    }
    if (si->type_oid == target_oid) {
      return true;
    }
    for (const StructField& f : si->fields) {
      if (LogicalTypeReferencesOid(f.type, target_oid)) {
        return true;
      }
    }
  }
  return false;
}

// Schema- and string-literal-aware scan over persisted `DEFAULT`/`CHECK` SQL
// detecting explicit type-cast references (`::[schema.]type_name` or
// `CAST(... AS [schema.]type_name)`) to `(doomed_schema, doomed_name)`.
[[nodiscard]] bool SqlExprCastsToCompositeType(
    std::string_view sql, std::string_view tbl_schema,
    std::string_view doomed_schema, std::string_view doomed_name) noexcept {
  if (sql.empty() || doomed_name.empty()) {
    return false;
  }

  auto is_space = [](unsigned char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' ||
           c == '\v';
  };
  auto is_ident = [](unsigned char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_';
  };
  auto to_lower = [](unsigned char c) noexcept -> char {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a')
                                  : static_cast<char>(c);
  };
  auto eq_ci = [&](std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) {
      return false;
    }
    for (size_t k = 0; k < a.size(); ++k) {
      if (to_lower(static_cast<unsigned char>(a[k])) !=
          to_lower(static_cast<unsigned char>(b[k]))) {
        return false;
      }
    }
    return true;
  };
  auto skip_ws = [&](size_t& pos) noexcept {
    while (pos < sql.size() &&
           is_space(static_cast<unsigned char>(sql[pos]))) {
      ++pos;
    }
  };
  auto read_ident = [&](size_t& pos, std::string* out) -> bool {
    skip_ws(pos);
    if (pos >= sql.size()) {
      return false;
    }
    out->clear();
    if (sql[pos] == '"') {
      ++pos;
      while (pos < sql.size()) {
        if (sql[pos] == '"') {
          if (pos + 1 < sql.size() && sql[pos + 1] == '"') {
            out->push_back('"');
            pos += 2;
            continue;
          }
          ++pos;
          return !out->empty();
        }
        out->push_back(sql[pos++]);
      }
      return false;
    }
    const size_t start = pos;
    while (pos < sql.size() &&
           is_ident(static_cast<unsigned char>(sql[pos]))) {
      out->push_back(to_lower(static_cast<unsigned char>(sql[pos++])));
    }
    return pos > start;
  };
  auto check_type_target_at = [&](size_t pos) -> bool {
    std::string first;
    if (!read_ident(pos, &first)) {
      return false;
    }
    skip_ws(pos);
    if (pos < sql.size() && sql[pos] == '.') {
      ++pos;
      std::string second;
      if (!read_ident(pos, &second)) {
        return false;
      }
      return eq_ci(first, doomed_schema) && eq_ci(second, doomed_name);
    }
    if (!eq_ci(first, doomed_name)) {
      return false;
    }
    return eq_ci(doomed_schema, tbl_schema) ||
           eq_ci(doomed_schema, CatalogStore::kDefaultSchema);
  };

  size_t i = 0;
  std::vector<int> cast_depths;
  int paren_depth = 0;

  while (i < sql.size()) {
    const char ch = sql[i];
    if (ch == '\'') {
      ++i;
      while (i < sql.size()) {
        if (sql[i] == '\'') {
          if (i + 1 < sql.size() && sql[i + 1] == '\'') {
            i += 2;
            continue;
          }
          ++i;
          break;
        }
        ++i;
      }
      continue;
    }
    if (ch == '"') {
      ++i;
      while (i < sql.size()) {
        if (sql[i] == '"') {
          if (i + 1 < sql.size() && sql[i + 1] == '"') {
            i += 2;
            continue;
          }
          ++i;
          break;
        }
        ++i;
      }
      continue;
    }
    if (ch == ':' && i + 1 < sql.size() && sql[i + 1] == ':') {
      i += 2;
      if (check_type_target_at(i)) {
        return true;
      }
      continue;
    }
    if (ch == '(') {
      ++paren_depth;
      ++i;
      continue;
    }
    if (ch == ')') {
      if (!cast_depths.empty() && cast_depths.back() == paren_depth) {
        cast_depths.pop_back();
      }
      if (paren_depth > 0) {
        --paren_depth;
      }
      ++i;
      continue;
    }
    if (is_ident(static_cast<unsigned char>(ch))) {
      const size_t start = i;
      while (i < sql.size() && is_ident(static_cast<unsigned char>(sql[i]))) {
        ++i;
      }
      const std::string_view word = sql.substr(start, i - start);
      if (eq_ci(word, "cast")) {
        size_t look = i;
        skip_ws(look);
        if (look < sql.size() && sql[look] == '(') {
          cast_depths.push_back(paren_depth + 1);
        }
      } else if (eq_ci(word, "as") && !cast_depths.empty() &&
                 cast_depths.back() == paren_depth) {
        if (check_type_target_at(i)) {
          return true;
        }
      }
      continue;
    }
    ++i;
  }

  return false;
}

[[nodiscard]] std::string AllocateUniqueRelationName(
    const CatalogSnapshot& snap, std::string_view norm_schema,
    const std::string& base, const std::unordered_set<std::string>& reserved) {
  if (!reserved.contains(base) && !snap.RelationNameExists(norm_schema, base)) {
    return base;
  }
  for (uint32_t suffix = 1; suffix < 1000000; ++suffix) {
    std::string cand = base + std::to_string(suffix);
    if (!reserved.contains(cand) &&
        !snap.RelationNameExists(norm_schema, cand)) {
      return cand;
    }
  }
  return base + "_dup";
}

[[nodiscard]] bool IsIdentitySequence(const CatalogSnapshot& snap,
                                      const SequenceCatalogEntry& seq) {
  if (seq.owned_by_table_id == 0) {
    return false;
  }
  const auto tbl_it = snap.tables_by_id.find(seq.owned_by_table_id);
  if (tbl_it == snap.tables_by_id.end() || !tbl_it->second) {
    return false;
  }
  for (const ColumnDef& col : tbl_it->second->columns) {
    if (col.identity != IdentityKind::NONE &&
        col.identity_seq_id == seq.seq_id) {
      return true;
    }
  }
  return false;
}

// Stamps any transient `pending_*_commit_ts_stamp` booleans on `table` to
// `effective_commit_ts` and clears all transient flags before disk persistence.
void StampTablePendingCommitTs(TableCatalogEntry* table,
                               uint64_t effective_commit_ts) noexcept {
  if (table->pending_min_compatible_read_ts_stamp) {
    table->min_compatible_read_ts = effective_commit_ts;
    table->pending_min_compatible_read_ts_stamp = false;
  }
  for (ColumnDef& col : table->columns) {
    if (col.pending_not_null_commit_ts_stamp) {
      col.not_null_commit_ts = effective_commit_ts;
      col.pending_not_null_commit_ts_stamp = false;
    }
  }
  for (IndexCatalogEntry& idx : table->indexes) {
    if (idx.pending_commit_ts_stamp) {
      idx.created_commit_ts = effective_commit_ts;
      idx.pending_commit_ts_stamp = false;
    }
  }
  for (CheckConstraintDef& chk : table->check_constraints) {
    if (chk.pending_commit_ts_stamp) {
      chk.created_commit_ts = effective_commit_ts;
      chk.pending_commit_ts_stamp = false;
    }
  }
  for (ForeignKeyConstraintDef& fk : table->foreign_keys) {
    if (fk.pending_commit_ts_stamp) {
      fk.created_commit_ts = effective_commit_ts;
      fk.pending_commit_ts_stamp = false;
    }
  }
  for (StorageGenerationEntry& gen : table->storage_history) {
    if (gen.pending_commit_ts_stamp) {
      gen.replaced_commit_ts = effective_commit_ts;
      gen.pending_commit_ts_stamp = false;
    }
  }
}

[[nodiscard]] Status ApplyDecodedMetaEntry(
    CatalogSnapshot* target, char kind, uint32_t obj_id, bool is_delete,
    std::string_view raw_bytes, uint64_t stamp_commit_ts = 0,
    std::string* restamped_bytes_out = nullptr) {
  switch (kind) {
    case KeyCodec::kMetaTableKind: {
      if (is_delete) {
        target->tables_by_id.erase(obj_id);
        return Status::Ok();
      }
      auto dec = catalog_detail::DeserializeTableProto(raw_bytes, obj_id);
      if (!dec.ok()) {
        return dec.status();
      }
      TableCatalogEntry entry = std::move(dec).value();
      if (stamp_commit_ts > 0) {
        StampTablePendingCommitTs(&entry, stamp_commit_ts);
        if (restamped_bytes_out != nullptr) {
          auto enc = catalog_detail::SerializeTableProto(entry);
          if (!enc.ok()) {
            return enc.status();
          }
          *restamped_bytes_out = std::move(enc).value();
        }
      }
      target->tables_by_id[obj_id] =
          std::make_shared<const TableCatalogEntry>(std::move(entry));
      return Status::Ok();
    }

    case KeyCodec::kMetaSchemaKind: {
      if (is_delete) {
        target->schemas_by_id.erase(obj_id);
        return Status::Ok();
      }
      auto dec = catalog_detail::DeserializeSchemaProto(raw_bytes, obj_id);
      if (!dec.ok()) {
        return dec.status();
      }
      target->schemas_by_id[obj_id] = std::move(dec).value();
      return Status::Ok();
    }

    case KeyCodec::kMetaViewKind: {
      if (is_delete) {
        target->views_by_id.erase(obj_id);
        return Status::Ok();
      }
      auto dec = catalog_detail::DeserializeViewProto(raw_bytes, obj_id);
      if (!dec.ok()) {
        return dec.status();
      }
      target->views_by_id[obj_id] =
          std::make_shared<const ViewCatalogEntry>(std::move(dec).value());
      return Status::Ok();
    }

    case KeyCodec::kMetaTypeKind: {
      if (is_delete) {
        target->types_by_id.erase(obj_id);
        return Status::Ok();
      }
      auto dec =
          catalog_detail::DeserializeCompositeTypeProto(raw_bytes, obj_id);
      if (!dec.ok()) {
        return dec.status();
      }
      target->types_by_id[obj_id] =
          std::make_shared<const CompositeTypeEntry>(std::move(dec).value());
      return Status::Ok();
    }

    case KeyCodec::kMetaSequenceKind: {
      if (is_delete) {
        target->sequences_by_id.erase(obj_id);
        return Status::Ok();
      }
      auto dec = catalog_detail::DeserializeSequenceProto(raw_bytes, obj_id);
      if (!dec.ok()) {
        return dec.status();
      }
      target->sequences_by_id[obj_id] = std::move(dec).value();
      return Status::Ok();
    }

    default:
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "CatalogStore: unrecognized cf_meta key kind byte");
  }
}

[[nodiscard]] Status DecodeMetaWriteToDelta(
    char kind, uint32_t obj_id, bool is_delete, std::string_view raw_bytes,
    CatalogSnapshot::ObjectDelta* out_delta, uint64_t stamp_commit_ts = 0,
    std::string* restamped_bytes_out = nullptr) {
  CatalogSnapshot::ObjectDelta delta;
  delta.kind = kind;
  delta.obj_id = obj_id;
  delta.is_delete = is_delete;

  if (is_delete) {
    *out_delta = std::move(delta);
    return Status::Ok();
  }

  switch (kind) {
    case KeyCodec::kMetaTableKind: {
      auto dec = catalog_detail::DeserializeTableProto(raw_bytes, obj_id);
      if (!dec.ok()) {
        return dec.status();
      }
      TableCatalogEntry entry = std::move(dec).value();
      if (stamp_commit_ts > 0) {
        StampTablePendingCommitTs(&entry, stamp_commit_ts);
        if (restamped_bytes_out != nullptr) {
          auto enc = catalog_detail::SerializeTableProto(entry);
          if (!enc.ok()) {
            return enc.status();
          }
          *restamped_bytes_out = std::move(enc).value();
        }
      }
      delta.table = std::make_shared<const TableCatalogEntry>(std::move(entry));
      *out_delta = std::move(delta);
      return Status::Ok();
    }

    case KeyCodec::kMetaSchemaKind: {
      auto dec = catalog_detail::DeserializeSchemaProto(raw_bytes, obj_id);
      if (!dec.ok()) {
        return dec.status();
      }
      delta.schema = std::move(dec).value();
      *out_delta = std::move(delta);
      return Status::Ok();
    }

    case KeyCodec::kMetaViewKind: {
      auto dec = catalog_detail::DeserializeViewProto(raw_bytes, obj_id);
      if (!dec.ok()) {
        return dec.status();
      }
      delta.view = std::make_shared<const ViewCatalogEntry>(std::move(dec).value());
      *out_delta = std::move(delta);
      return Status::Ok();
    }

    case KeyCodec::kMetaTypeKind: {
      auto dec =
          catalog_detail::DeserializeCompositeTypeProto(raw_bytes, obj_id);
      if (!dec.ok()) {
        return dec.status();
      }
      delta.type =
          std::make_shared<const CompositeTypeEntry>(std::move(dec).value());
      *out_delta = std::move(delta);
      return Status::Ok();
    }

    case KeyCodec::kMetaSequenceKind: {
      auto dec = catalog_detail::DeserializeSequenceProto(raw_bytes, obj_id);
      if (!dec.ok()) {
        return dec.status();
      }
      delta.sequence = std::move(dec).value();
      *out_delta = std::move(delta);
      return Status::Ok();
    }

    default:
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "CatalogStore: unrecognized cf_meta key kind byte");
  }
}

}  // namespace

// =============================================================================
// CatalogSnapshot Derived Index Builder & Namespace Checks
// =============================================================================

Status CatalogSnapshot::RebuildDerivedIndexes() {
  table_id_by_name.clear();
  index_loc_by_name.clear();
  ext_stat_loc_by_name.clear();
  pk_table_id_by_name.clear();
  schema_id_by_name.clear();
  view_id_by_name.clear();
  type_id_by_name.clear();
  seq_id_by_name.clear();
  referencing_fks_by_target_id.clear();

  // 1. Schemas.
  for (const auto& [sid, sch] : schemas_by_id) {
    if (!schema_id_by_name.emplace(sch.schema_name, sid).second) {
      return Status::Error(
          SqlState::DUPLICATE_SCHEMA,
          "schema \"" + sch.schema_name + "\" already exists");
    }
  }

  // Track shared schema relation namespace `(schema, name)` across tables,
  // views, sequences, composite types, secondary indexes, and PK index names.
  SchemaObjMap<uint8_t> relation_ns;
  auto claim_rel_name = [&](const std::string& sch, const std::string& name,
                            SqlState dup_state) -> Status {
    if (!relation_ns.emplace(CatalogSchemaObjectKey{sch, name}, 1u).second) {
      return Status::Error(dup_state, "relation \"" + name + "\" already exists");
    }
    return Status::Ok();
  };

  // 2. Tables, indexes, PK names, extended stats, and reverse FK index.
  for (const auto& [tid, tbl] : tables_by_id) {
    if (!tbl) {
      continue;
    }
    if (Status st =
            claim_rel_name(tbl->schema_name, tbl->table_name,
                           SqlState::DUPLICATE_TABLE);
        !st.ok()) {
      return st;
    }
    table_id_by_name.emplace(
        CatalogSchemaObjectKey{tbl->schema_name, tbl->table_name}, tid);

    const std::string pk_name = tbl->EffectivePkName();
    if (!pk_name.empty()) {
      if (Status st = claim_rel_name(tbl->schema_name, pk_name,
                                     SqlState::DUPLICATE_TABLE);
          !st.ok()) {
        return st;
      }
      pk_table_id_by_name.emplace(
          CatalogSchemaObjectKey{tbl->schema_name, pk_name}, tid);
    }

    for (const IndexCatalogEntry& idx : tbl->indexes) {
      if (Status st = claim_rel_name(idx.schema_name, idx.index_name,
                                     SqlState::DUPLICATE_OBJECT);
          !st.ok()) {
        return st;
      }
      index_loc_by_name.emplace(
          CatalogSchemaObjectKey{idx.schema_name, idx.index_name},
          IndexLocation{tid, idx.index_id});
    }

    for (const ExtendedStatDef& ext : tbl->extended_stats) {
      if (!ext_stat_loc_by_name
               .emplace(CatalogSchemaObjectKey{ext.schema_name, ext.stat_name},
                        ExtStatLocation{tid, ext.stat_id})
               .second) {
        return Status::Error(
            SqlState::DUPLICATE_OBJECT,
            "statistics object \"" + ext.stat_name + "\" already exists");
      }
    }

    for (const ForeignKeyConstraintDef& fk : tbl->foreign_keys) {
      referencing_fks_by_target_id[fk.ref_table_id].push_back(
          ReverseFkEntry{tid, fk});
    }
  }

  for (auto& [parent_tid, vec] : referencing_fks_by_target_id) {
    (void)parent_tid;
    std::sort(vec.begin(), vec.end(),
              [](const ReverseFkEntry& a, const ReverseFkEntry& b) {
                if (a.child_table_id != b.child_table_id) {
                  return a.child_table_id < b.child_table_id;
                }
                return a.fk.fk_id < b.fk.fk_id;
              });
  }

  // 3. Views.
  for (const auto& [vid, view] : views_by_id) {
    if (!view) {
      continue;
    }
    if (Status st = claim_rel_name(view->schema_name, view->view_name,
                                   SqlState::DUPLICATE_TABLE);
        !st.ok()) {
      return st;
    }
    view_id_by_name.emplace(
        CatalogSchemaObjectKey{view->schema_name, view->view_name}, vid);
  }

  // 4. Sequences.
  for (const auto& [sid, seq] : sequences_by_id) {
    if (Status st = claim_rel_name(seq.schema_name, seq.seq_name,
                                   SqlState::DUPLICATE_TABLE);
        !st.ok()) {
      return st;
    }
    seq_id_by_name.emplace(
        CatalogSchemaObjectKey{seq.schema_name, seq.seq_name}, sid);
  }

  // 5. Composite Types.
  for (const auto& [typid, ct] : types_by_id) {
    if (!ct) {
      continue;
    }
    if (Status st = claim_rel_name(ct->schema_name, ct->type_name,
                                   SqlState::DUPLICATE_OBJECT);
        !st.ok()) {
      return st;
    }
    type_id_by_name.emplace(
        CatalogSchemaObjectKey{ct->schema_name, ct->type_name}, typid);
  }

  return Status::Ok();
}

bool CatalogSnapshot::RelationNameExists(
    std::string_view norm_schema, std::string_view name) const noexcept {
  const CatalogSchemaObjectView key{norm_schema, name};
  return table_id_by_name.contains(key) || view_id_by_name.contains(key) ||
         seq_id_by_name.contains(key) || type_id_by_name.contains(key) ||
         index_loc_by_name.contains(key) || pk_table_id_by_name.contains(key);
}

void CatalogSnapshot::RemoveTableFromDerivedIndexes(
    uint32_t table_id, const TableCatalogEntry& old_tbl) {
  table_id_by_name.erase(
      CatalogSchemaObjectView{old_tbl.schema_name, old_tbl.table_name});

  const std::string old_pk_name = old_tbl.EffectivePkName();
  if (!old_pk_name.empty()) {
    pk_table_id_by_name.erase(
        CatalogSchemaObjectView{old_tbl.schema_name, old_pk_name});
  }

  for (const IndexCatalogEntry& idx : old_tbl.indexes) {
    index_loc_by_name.erase(
        CatalogSchemaObjectView{idx.schema_name, idx.index_name});
  }

  for (const ExtendedStatDef& ext : old_tbl.extended_stats) {
    ext_stat_loc_by_name.erase(
        CatalogSchemaObjectView{ext.schema_name, ext.stat_name});
  }

  for (const ForeignKeyConstraintDef& fk : old_tbl.foreign_keys) {
    const auto pit = referencing_fks_by_target_id.find(fk.ref_table_id);
    if (pit == referencing_fks_by_target_id.end()) {
      continue;
    }
    auto& vec = pit->second;
    std::erase_if(vec, [table_id](const ReverseFkEntry& entry) noexcept {
      return entry.child_table_id == table_id;
    });
    if (vec.empty()) {
      referencing_fks_by_target_id.erase(pit);
    }
  }
}

void CatalogSnapshot::RemoveObjectFromDerivedIndexes(char kind,
                                                     uint32_t obj_id) {
  switch (kind) {
    case KeyCodec::kMetaTableKind: {
      if (const auto it = tables_by_id.find(obj_id);
          it != tables_by_id.end() && it->second != nullptr) {
        RemoveTableFromDerivedIndexes(obj_id, *it->second);
      }
      break;
    }
    case KeyCodec::kMetaSchemaKind: {
      if (const auto it = schemas_by_id.find(obj_id);
          it != schemas_by_id.end()) {
        schema_id_by_name.erase(it->second.schema_name);
      }
      break;
    }
    case KeyCodec::kMetaViewKind: {
      if (const auto it = views_by_id.find(obj_id);
          it != views_by_id.end() && it->second != nullptr) {
        view_id_by_name.erase(CatalogSchemaObjectView{
            it->second->schema_name, it->second->view_name});
      }
      break;
    }
    case KeyCodec::kMetaTypeKind: {
      if (const auto it = types_by_id.find(obj_id);
          it != types_by_id.end() && it->second != nullptr) {
        type_id_by_name.erase(CatalogSchemaObjectView{
            it->second->schema_name, it->second->type_name});
      }
      break;
    }
    case KeyCodec::kMetaSequenceKind: {
      if (const auto it = sequences_by_id.find(obj_id);
          it != sequences_by_id.end()) {
        seq_id_by_name.erase(CatalogSchemaObjectView{
            it->second.schema_name, it->second.seq_name});
      }
      break;
    }
    default:
      break;
  }
}

Status CatalogSnapshot::InsertObjectIntoDerivedIndexes(
    const ObjectDelta& delta) {
  if (delta.is_delete) {
    return Status::Ok();
  }

  switch (delta.kind) {
    case KeyCodec::kMetaSchemaKind: {
      if (!delta.schema.has_value()) {
        return Status::Ok();
      }
      if (!schema_id_by_name.emplace(delta.schema->schema_name, delta.obj_id)
               .second) {
        return Status::Error(
            SqlState::DUPLICATE_SCHEMA,
            "schema \"" + delta.schema->schema_name + "\" already exists");
      }
      return Status::Ok();
    }

    case KeyCodec::kMetaTableKind: {
      if (delta.table == nullptr) {
        return Status::Ok();
      }
      const TableCatalogEntry& tbl = *delta.table;
      if (RelationNameExists(tbl.schema_name, tbl.table_name)) {
        return Status::Error(
            SqlState::DUPLICATE_TABLE,
            "relation \"" + tbl.table_name + "\" already exists");
      }
      table_id_by_name.emplace(
          CatalogSchemaObjectKey{tbl.schema_name, tbl.table_name},
          delta.obj_id);

      const std::string pk_name = tbl.EffectivePkName();
      if (!pk_name.empty()) {
        if (RelationNameExists(tbl.schema_name, pk_name)) {
          return Status::Error(SqlState::DUPLICATE_TABLE,
                               "relation \"" + pk_name + "\" already exists");
        }
        pk_table_id_by_name.emplace(
            CatalogSchemaObjectKey{tbl.schema_name, pk_name}, delta.obj_id);
      }

      for (const IndexCatalogEntry& idx : tbl.indexes) {
        if (RelationNameExists(idx.schema_name, idx.index_name)) {
          return Status::Error(
              SqlState::DUPLICATE_OBJECT,
              "relation \"" + idx.index_name + "\" already exists");
        }
        index_loc_by_name.emplace(
            CatalogSchemaObjectKey{idx.schema_name, idx.index_name},
            IndexLocation{delta.obj_id, idx.index_id});
      }

      for (const ExtendedStatDef& ext : tbl.extended_stats) {
        if (!ext_stat_loc_by_name
                 .emplace(CatalogSchemaObjectKey{ext.schema_name, ext.stat_name},
                          ExtStatLocation{delta.obj_id, ext.stat_id})
                 .second) {
          return Status::Error(
              SqlState::DUPLICATE_OBJECT,
              "statistics object \"" + ext.stat_name + "\" already exists");
        }
      }

      for (const ForeignKeyConstraintDef& fk : tbl.foreign_keys) {
        auto& vec = referencing_fks_by_target_id[fk.ref_table_id];
        ReverseFkEntry entry{delta.obj_id, fk};
        auto pos = std::lower_bound(
            vec.begin(), vec.end(), entry,
            [](const ReverseFkEntry& a, const ReverseFkEntry& b) noexcept {
              if (a.child_table_id != b.child_table_id) {
                return a.child_table_id < b.child_table_id;
              }
              return a.fk.fk_id < b.fk.fk_id;
            });
        vec.insert(pos, std::move(entry));
      }
      return Status::Ok();
    }

    case KeyCodec::kMetaViewKind: {
      if (delta.view == nullptr) {
        return Status::Ok();
      }
      const ViewCatalogEntry& view = *delta.view;
      if (RelationNameExists(view.schema_name, view.view_name)) {
        return Status::Error(
            SqlState::DUPLICATE_TABLE,
            "relation \"" + view.view_name + "\" already exists");
      }
      view_id_by_name.emplace(
          CatalogSchemaObjectKey{view.schema_name, view.view_name},
          delta.obj_id);
      return Status::Ok();
    }

    case KeyCodec::kMetaSequenceKind: {
      if (!delta.sequence.has_value()) {
        return Status::Ok();
      }
      const SequenceCatalogEntry& seq = *delta.sequence;
      if (RelationNameExists(seq.schema_name, seq.seq_name)) {
        return Status::Error(
            SqlState::DUPLICATE_TABLE,
            "relation \"" + seq.seq_name + "\" already exists");
      }
      seq_id_by_name.emplace(
          CatalogSchemaObjectKey{seq.schema_name, seq.seq_name}, delta.obj_id);
      return Status::Ok();
    }

    case KeyCodec::kMetaTypeKind: {
      if (delta.type == nullptr) {
        return Status::Ok();
      }
      const CompositeTypeEntry& ct = *delta.type;
      if (RelationNameExists(ct.schema_name, ct.type_name)) {
        return Status::Error(
            SqlState::DUPLICATE_OBJECT,
            "relation \"" + ct.type_name + "\" already exists");
      }
      type_id_by_name.emplace(
          CatalogSchemaObjectKey{ct.schema_name, ct.type_name}, delta.obj_id);
      return Status::Ok();
    }

    default:
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "CatalogSnapshot: unrecognized cf_meta key kind byte");
  }
}

Status CatalogSnapshot::ApplyIncrementalMetaDelta(
    std::span<const ObjectDelta> deltas) {
  if (deltas.empty()) {
    return Status::Ok();
  }

  // Phase 1: Remove old derived-index entries for every mutated/deleted object
  // in `deltas` and update primary ID maps first so multi-object renames,
  // swaps, and drop-recreate pairs within one transaction never trigger false
  // self-collisions regardless of object-ID ordering.
  for (const ObjectDelta& delta : deltas) {
    RemoveObjectFromDerivedIndexes(delta.kind, delta.obj_id);

    switch (delta.kind) {
      case KeyCodec::kMetaTableKind:
        if (delta.is_delete) {
          tables_by_id.erase(delta.obj_id);
        } else {
          tables_by_id[delta.obj_id] = delta.table;
        }
        break;

      case KeyCodec::kMetaSchemaKind:
        if (delta.is_delete) {
          schemas_by_id.erase(delta.obj_id);
        } else if (delta.schema.has_value()) {
          schemas_by_id[delta.obj_id] = *delta.schema;
        }
        break;

      case KeyCodec::kMetaViewKind:
        if (delta.is_delete) {
          views_by_id.erase(delta.obj_id);
        } else {
          views_by_id[delta.obj_id] = delta.view;
        }
        break;

      case KeyCodec::kMetaTypeKind:
        if (delta.is_delete) {
          types_by_id.erase(delta.obj_id);
        } else {
          types_by_id[delta.obj_id] = delta.type;
        }
        break;

      case KeyCodec::kMetaSequenceKind:
        if (delta.is_delete) {
          sequences_by_id.erase(delta.obj_id);
        } else if (delta.sequence.has_value()) {
          sequences_by_id[delta.obj_id] = *delta.sequence;
        }
        break;

      default:
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "CatalogSnapshot::ApplyIncrementalMetaDelta unrecognized kind");
    }
  }

  // Phase 2: Validate cross-namespace uniqueness and insert derived-index
  // entries strictly for surviving upserted objects.
  for (const ObjectDelta& delta : deltas) {
    if (Status st = InsertObjectIntoDerivedIndexes(delta); !st.ok()) {
      return st;
    }
  }

  return Status::Ok();
}

Status CatalogSnapshot::ApplyObjectDelta(const ObjectDelta& delta) {
  const std::span<const ObjectDelta> single(&delta, 1);
  return ApplyIncrementalMetaDelta(single);
}

// =============================================================================
// CatalogStore Lifecycle & Startup Load (`cf_meta` UDT + `cf_sys` Subsystems)
// =============================================================================

CatalogStore::CatalogStore(RocksEngine* engine, bool sync_wal,
                           SequenceManager* seq_mgr, StatsManager* stats_mgr,
                           DeferredDropQueue* drop_queue) noexcept
    : engine_(engine),
      sync_wal_(sync_wal),
      seq_mgr_(seq_mgr),
      stats_mgr_(stats_mgr),
      drop_queue_(drop_queue) {
  committed_history_.push_back(
      VersionedCatalogSnapshot{0, std::make_shared<CatalogSnapshot>()});
  snapshot_history_size_.store(1, std::memory_order_release);
}

Status CatalogStore::LoadFromDisk() {
  if (engine_ == nullptr || seq_mgr_ == nullptr || stats_mgr_ == nullptr ||
      drop_queue_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CatalogStore::LoadFromDisk called with null dependency");
  }

  const auto load_start = std::chrono::steady_clock::now();

  auto snap = std::make_shared<CatalogSnapshot>();
  SequenceManager::LoadedIdFloors floors;

  // 1. Scan all live transactional catalog records in UDT `cf_meta`
  //    (`[0x03, 0x04)` at `UINT64_MAX`).
  const std::string meta_prefix = KeyCodec::EncodeMetaPrefix();
  const std::string meta_upper = KeyCodec::EncodeMetaPrefixUpperBound();
  auto iter = engine_->NewStorageIterator(
      meta_prefix, std::numeric_limits<uint64_t>::max(), meta_prefix,
      meta_upper);
  if (!iter) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CatalogStore::LoadFromDisk failed to open UDT cf_meta iterator");
  }

  for (iter->Seek(meta_prefix); iter->Valid(); iter->Next()) {
    char kind = 0;
    uint32_t obj_id = 0;
    if (!KeyCodec::DecodeMetaKey(iter->Key(), &kind, &obj_id) || obj_id == 0) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "CatalogStore::LoadFromDisk encountered malformed "
                           "cf_meta key");
    }

    if (Status st = ApplyDecodedMetaEntry(snap.get(), kind, obj_id,
                                          /*is_delete=*/false, iter->Value());
        !st.ok()) {
      return st;
    }

    switch (kind) {
      case KeyCodec::kMetaTableKind: {
        floors.max_table_id = std::max(floors.max_table_id, obj_id);
        const auto& tbl = snap->tables_by_id.at(obj_id);
        for (const IndexCatalogEntry& idx : tbl->indexes) {
          floors.max_index_id = std::max(floors.max_index_id, idx.index_id);
        }
        for (const ExtendedStatDef& ext : tbl->extended_stats) {
          floors.max_stat_id = std::max(floors.max_stat_id, ext.stat_id);
        }
        break;
      }
      case KeyCodec::kMetaSchemaKind:
        floors.max_schema_id = std::max(floors.max_schema_id, obj_id);
        break;
      case KeyCodec::kMetaViewKind:
        floors.max_view_id = std::max(floors.max_view_id, obj_id);
        break;
      case KeyCodec::kMetaTypeKind:
        floors.max_type_id = std::max(floors.max_type_id, obj_id);
        break;
      case KeyCodec::kMetaSequenceKind:
        floors.max_seq_id = std::max(floors.max_seq_id, obj_id);
        break;
      default:
        break;
    }
  }
  if (Status st = iter->status(); !st.ok()) {
    return st;
  }

  // 2. Bootstrap built-in `"public"` schema (`schema_id = 1`) at `ts = 0` on a
  //    fresh database and persist `cf_sys["meta:schemas_initialized"] = "1"`
  //    so `DROP SCHEMA public; COMMIT; VACUUM;` never resurrects `"public"`.
  auto init_res = engine_->GetSys(kSchemasInitializedKey);
  if (!init_res.ok()) {
    return init_res.status();
  }
  if (!init_res.value().has_value()) {
    if (!snap->schemas_by_id.contains(kPublicSchemaId)) {
      SchemaCatalogEntry pub{kPublicSchemaId, std::string(kDefaultSchema)};
      auto encoded = catalog_detail::SerializeSchemaProto(pub);
      if (!encoded.ok()) {
        return encoded.status();
      }

      StorageWriteBatch batch = engine_->NewWriteBatch();
      batch.PutUdt(KeyCodec::EncodeMetaSchemaKey(kPublicSchemaId), /*ts=*/0,
                   encoded.value());
      batch.PutSys(kSchemasInitializedKey, "1");
      if (Status st = engine_->WriteBatch(&batch, sync_wal_); !st.ok()) {
        return st;
      }
      snap->schemas_by_id.emplace(kPublicSchemaId, std::move(pub));
    } else {
      if (Status st = engine_->PutSys(kSchemasInitializedKey, "1", sync_wal_);
          !st.ok()) {
        return st;
      }
    }
  }

  if (Status st = snap->RebuildDerivedIndexes(); !st.ok()) {
    return st;
  }

  // Initialize every loaded live table to `{1, 1}` and view to `1` (`0`
  // remains the sentinel for dropped or absent objects).
  uint64_t max_replica_id = 0;
  snap->table_epochs.reserve(snap->tables_by_id.size());
  for (const auto& [tid, tbl] : snap->tables_by_id) {
    snap->table_epochs.emplace(tid, TableEpochPair{1u, 1u});
    if (tbl != nullptr && tbl->columnar_replica.has_value()) {
      max_replica_id =
          std::max(max_replica_id, tbl->columnar_replica->replica_id);
    }
  }
  snap->view_schema_epochs.reserve(snap->views_by_id.size());
  for (const auto& [vid, view] : snap->views_by_id) {
    (void)view;
    snap->view_schema_epochs.emplace(vid, 1u);
  }

  // 3. Load non-transactional `cf_sys` subsystems against the loaded catalog.
  ankerl::unordered_dense::set<uint32_t> committed_table_ids;
  committed_table_ids.reserve(snap->tables_by_id.size());
  for (const auto& [tid, tbl] : snap->tables_by_id) {
    (void)tbl;
    committed_table_ids.insert(tid);
  }
  if (Status st = seq_mgr_->LoadFromDisk(floors, snap->sequences_by_id,
                                         committed_table_ids);
      !st.ok()) {
    return st;
  }
  if (Status st = stats_mgr_->LoadFromDisk(snap->tables_by_id); !st.ok()) {
    return st;
  }
  if (Status st = drop_queue_->LoadFromDisk(); !st.ok()) {
    return st;
  }

  // Initialize monotonic columnar replica ID allocator strictly above the
  // persisted `cf_sys["next_columnar_replica_id"]` watermark AND the max
  // `replica_id` across both live tables and pending deferred drops.
  max_replica_id =
      std::max(max_replica_id, drop_queue_->MaxColumnarReplicaId());
  uint64_t persisted_next_replica_id = 1;
  auto rep_id_res = engine_->GetSys(kNextColumnarReplicaIdKey);
  if (!rep_id_res.ok()) {
    return rep_id_res.status();
  }
  if (rep_id_res.value().has_value()) {
    uint64_t parsed = 0;
    if (!ParseUnsignedDecimalU64(*rep_id_res.value(), &parsed) || parsed == 0) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "CatalogStore: corrupt cf_sys next_columnar_replica_id");
    }
    persisted_next_replica_id = parsed;
  }
  const size_t schema_count = snap->schemas_by_id.size();
  const size_t table_count = snap->tables_by_id.size();
  const size_t view_count = snap->views_by_id.size();
  const size_t type_count = snap->types_by_id.size();
  const size_t seq_count = snap->sequences_by_id.size();
  const size_t pending_drops = drop_queue_->PendingCount();
  uint64_t resolved_next_replica_id = 0;
  {
    std::lock_guard<std::mutex> rep_lock(replica_id_mu_);
    const uint64_t next_above_max =
        (max_replica_id < std::numeric_limits<uint64_t>::max())
            ? (max_replica_id + 1)
            : std::numeric_limits<uint64_t>::max();
    next_columnar_replica_id_ =
        std::max<uint64_t>(persisted_next_replica_id, next_above_max);
    resolved_next_replica_id = next_columnar_replica_id_;
  }

  {
    StripedSnapshotLock::WriteGuard lock(snapshot_lock_);
    snap->ddl_epoch = 0;
    snap->schema_ddl_epoch = 0;
    committed_history_.clear();
    committed_history_.push_back(VersionedCatalogSnapshot{0, std::move(snap)});
    latest_ddl_commit_ts_.store(0, std::memory_order_release);
    snapshot_history_size_.store(1, std::memory_order_release);
    ddl_epoch_.store(0, std::memory_order_release);
    schema_ddl_epoch_.store(0, std::memory_order_release);
  }

  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - load_start)
          .count();
  RSQL_LOG(OPS, INFO, "catalog_recovered", KV("schemas", schema_count),
           KV("tables", table_count), KV("views", view_count),
           KV("types", type_count), KV("sequences", seq_count),
           KV("pending_drops", pending_drops),
           KV("next_replica_id", resolved_next_replica_id),
           KV("elapsed_ms", LogFixed2{elapsed_ms}));

  return Status::Ok();
}

const std::shared_ptr<const CatalogSnapshot>&
CatalogStore::SnapshotForReadTsLocked(uint64_t read_ts) const noexcept {
  assert(!committed_history_.empty());

  // O(1) fast path (99.9% of queries): single snapshot or `read_ts >= latest`.
  if (committed_history_.size() == 1 ||
      read_ts >= committed_history_.back().commit_ts) {
    return committed_history_.back().snapshot;
  }

  // Binary search `committed_history_` (sorted strictly ascending by
  // `commit_ts`) for the newest entry with `entry.commit_ts <= read_ts`.
  auto it = std::upper_bound(
      committed_history_.begin(), committed_history_.end(), read_ts,
      [](uint64_t ts, const VersionedCatalogSnapshot& entry) noexcept {
        return ts < entry.commit_ts;
      });
  if (it == committed_history_.begin()) {
    return committed_history_.front().snapshot;
  }
  --it;
  return it->snapshot;
}

void CatalogStore::PruneSnapshotHistoryLocked(uint64_t safe_gc_ts) noexcept {
  // Always keep at least 1 snapshot (`back()` is latest). Front entry `[0]` is
  // unreachable once its successor `[1]` satisfies `commit_ts <= safe_gc_ts`.
  while (committed_history_.size() > 1 &&
         committed_history_[1].commit_ts <= safe_gc_ts) {
    committed_history_.pop_front();
  }
  snapshot_history_size_.store(committed_history_.size(),
                               std::memory_order_release);
}

uint64_t CatalogStore::QuerySafeGcTsForCommit(uint64_t exclude_txn_id) const {
  std::function<uint64_t(uint64_t)> fn;
  {
    std::lock_guard<std::mutex> lock(oldest_active_read_ts_mu_);
    fn = oldest_active_read_ts_fn_;
  }
  if (!fn) {
    return std::numeric_limits<uint64_t>::max();
  }
  return fn(exclude_txn_id);
}

void CatalogStore::SetOldestActiveReadTsCallback(
    std::function<uint64_t(uint64_t)> cb) {
  std::lock_guard<std::mutex> lock(oldest_active_read_ts_mu_);
  oldest_active_read_ts_fn_ = std::move(cb);
}

void CatalogStore::PruneSnapshotHistory(uint64_t safe_gc_ts) {
  // Lock-free fast path when idle clusters already retain strictly 1 snapshot.
  if (snapshot_history_size_.load(std::memory_order_acquire) <= 1) {
    return;
  }
  StripedSnapshotLock::WriteGuard lock(snapshot_lock_);
  PruneSnapshotHistoryLocked(safe_gc_ts);
}

std::shared_ptr<const CatalogSnapshot> CatalogStore::CommittedSnapshot() const {
  StripedSnapshotLock::ReadGuard lock(snapshot_lock_);
  return committed_history_.back().snapshot;
}

bool CatalogStore::IsHistoricalSnapshot(
    const Transaction* viewer_txn) const noexcept {
  if (viewer_txn == nullptr) {
    return false;
  }
  return viewer_txn->read_ts() <
         latest_ddl_commit_ts_.load(std::memory_order_acquire);
}

Status CatalogStore::CheckTableWriteCompatible(uint32_t table_id,
                                               const Transaction& txn) const {
  if (txn.isolation_level() == IsolationLevel::READ_COMMITTED) {
    return Status::Ok();
  }

  // O(1) lock-free fast path when no DDL committed after `txn.read_ts()`.
  if (!IsHistoricalSnapshot(&txn)) {
    return Status::Ok();
  }

  StripedSnapshotLock::ReadGuard lock(snapshot_lock_, txn.txn_id());
  const std::shared_ptr<const CatalogSnapshot>& latest =
      committed_history_.back().snapshot;
  if (txn.read_ts() < committed_history_.front().commit_ts) {
    // Base snapshot predates the oldest retained snapshot (e.g., standalone
    // component test without `SetOldestActiveReadTsCallback`): conservatively
    // reject writes to any table present in `latest` while still allowing
    // writes to uncommitted tables created inside `txn`.
    if (latest->table_epochs.contains(table_id)) {
      return Status::Error(
          SqlState::SERIALIZATION_FAILURE,
          "could not serialize access due to concurrent schema change");
    }
    return Status::Ok();
  }
  const std::shared_ptr<const CatalogSnapshot>& base =
      SnapshotForReadTsLocked(txn.read_ts());
  if (base.get() == latest.get()) {
    return Status::Ok();
  }

  const auto base_ep = base->table_epochs.find(table_id);
  if (base_ep == base->table_epochs.end()) {
    // Table did not exist at `txn.read_ts()` (e.g., created in this txn's own
    // uncommitted RYOW overlay).
    return Status::Ok();
  }

  // Strictly compare `schema_epoch` (never `replica_epoch`) so enabling,
  // disabling, or reconfiguring a table's columnar replica never aborts
  // concurrent in-flight `REPEATABLE READ` / `SERIALIZABLE` OLTP writers.
  const auto latest_ep = latest->table_epochs.find(table_id);
  if (latest_ep == latest->table_epochs.end() ||
      latest_ep->second.schema_epoch != base_ep->second.schema_epoch) {
    return Status::Error(
        SqlState::SERIALIZATION_FAILURE,
        "could not serialize access due to concurrent schema change");
  }
  return Status::Ok();
}

uint64_t CatalogStore::ddl_epoch(const Transaction* viewer_txn) const noexcept {
  if (viewer_txn == nullptr) {
    return ddl_epoch_.load(std::memory_order_acquire);
  }
  StripedSnapshotLock::ReadGuard lock(snapshot_lock_,
                                      SnapshotReaderHint(viewer_txn));
  return SnapshotForReadTsLocked(viewer_txn->read_ts())->ddl_epoch;
}

uint64_t CatalogStore::schema_ddl_epoch(
    const Transaction* viewer_txn) const noexcept {
  if (viewer_txn == nullptr) {
    return schema_ddl_epoch_.load(std::memory_order_acquire);
  }
  StripedSnapshotLock::ReadGuard lock(snapshot_lock_,
                                      SnapshotReaderHint(viewer_txn));
  return SnapshotForReadTsLocked(viewer_txn->read_ts())->schema_ddl_epoch;
}

uint64_t CatalogStore::GetTableSchemaEpoch(
    uint32_t table_id, const Transaction* viewer_txn) const noexcept {
  StripedSnapshotLock::ReadGuard lock(snapshot_lock_,
                                      SnapshotReaderHint(viewer_txn));
  const std::shared_ptr<const CatalogSnapshot>& snap =
      (viewer_txn == nullptr) ? committed_history_.back().snapshot
                              : SnapshotForReadTsLocked(viewer_txn->read_ts());
  if (snap == nullptr) {
    return 0;
  }
  const auto it = snap->table_epochs.find(table_id);
  return (it != snap->table_epochs.end()) ? it->second.schema_epoch : 0;
}

uint64_t CatalogStore::GetTableReplicaEpoch(
    uint32_t table_id, const Transaction* viewer_txn) const noexcept {
  StripedSnapshotLock::ReadGuard lock(snapshot_lock_,
                                      SnapshotReaderHint(viewer_txn));
  const std::shared_ptr<const CatalogSnapshot>& snap =
      (viewer_txn == nullptr) ? committed_history_.back().snapshot
                              : SnapshotForReadTsLocked(viewer_txn->read_ts());
  if (snap == nullptr) {
    return 0;
  }
  const auto it = snap->table_epochs.find(table_id);
  return (it != snap->table_epochs.end()) ? it->second.replica_epoch : 0;
}

Result<uint64_t> CatalogStore::AllocateColumnarReplicaId() {
  if (engine_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CatalogStore::AllocateColumnarReplicaId called with null RocksEngine");
  }

  std::unique_lock<std::mutex> lock(replica_id_mu_);
  if (next_columnar_replica_id_ == std::numeric_limits<uint64_t>::max()) {
    lock.unlock();
    RSQL_LOG(TXN, ERROR, "columnar_replica_id_exhausted");
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CatalogStore::AllocateColumnarReplicaId exhausted uint64_t IDs");
  }

  const uint64_t allocated = next_columnar_replica_id_;
  const uint64_t persisted_next = allocated + 1;
  if (Status st = engine_->PutSys(
          kNextColumnarReplicaIdKey, std::to_string(persisted_next), sync_wal_);
      !st.ok()) {
    return st;
  }

  next_columnar_replica_id_ = persisted_next;
  return allocated;
}

uint64_t CatalogStore::GetViewSchemaEpoch(
    uint32_t view_id, const Transaction* viewer_txn) const noexcept {
  StripedSnapshotLock::ReadGuard lock(snapshot_lock_,
                                      SnapshotReaderHint(viewer_txn));
  const std::shared_ptr<const CatalogSnapshot>& snap =
      (viewer_txn == nullptr) ? committed_history_.back().snapshot
                              : SnapshotForReadTsLocked(viewer_txn->read_ts());
  if (snap == nullptr) {
    return 0;
  }
  const auto it = snap->view_schema_epochs.find(view_id);
  return (it != snap->view_schema_epochs.end()) ? it->second : 0;
}

std::shared_ptr<const CatalogSnapshot> CatalogStore::BuildRyowSnapshot(
    const std::shared_ptr<const CatalogSnapshot>& base,
    const Transaction& txn) const {
  std::vector<CatalogSnapshot::ObjectDelta> deltas;
  Status apply_st = Status::Ok();
  const Status scan_st = txn.ForEachMetaWriteIncludingStatement(
      [&](std::string_view key, const WriteEntry& entry) -> bool {
        char kind = 0;
        uint32_t obj_id = 0;
        if (!KeyCodec::DecodeMetaKey(key, &kind, &obj_id) || obj_id == 0) {
          apply_st = Status::Error(
              SqlState::INTERNAL_ERROR,
              "CatalogStore::BuildRyowSnapshot encountered malformed 0x03 key");
          return false;
        }
        CatalogSnapshot::ObjectDelta delta;
        apply_st = DecodeMetaWriteToDelta(kind, obj_id, entry.is_delete,
                                          entry.value, &delta);
        if (!apply_st.ok()) {
          return false;
        }
        deltas.push_back(std::move(delta));
        return true;
      });

  if (!scan_st.ok() || !apply_st.ok()) {
    // Defensive fallback: should never happen because all staged `0x03` writes
    // were validated and encoded by `CatalogStore`. Log ERROR so any corrupted
    // or mismatched RYOW delta is immediately visible rather than silently
    // serving a stale snapshot.
    const Status& fail_st = !scan_st.ok() ? scan_st : apply_st;
    RSQL_LOG(TXN, ERROR, "catalog_ryow_snapshot_fallback",
             KV("txn_id", txn.txn_id()), KV("sqlstate", fail_st.sql_state()),
             KV("msg", fail_st.message()));
    return base;
  }

  // Shallow-copy `*base` (zero `TableCatalogEntry` deep copies) and apply only
  // this transaction's uncommitted deltas incrementally.
  auto merged = std::make_shared<CatalogSnapshot>(*base);
  if (const Status merge_st = merged->ApplyIncrementalMetaDelta(deltas);
      !merge_st.ok()) {
    RSQL_LOG(TXN, ERROR, "catalog_ryow_snapshot_fallback",
             KV("txn_id", txn.txn_id()), KV("sqlstate", merge_st.sql_state()),
             KV("msg", merge_st.message()));
    return base;
  }
  return merged;
}

std::shared_ptr<const CatalogSnapshot> CatalogStore::GetOrBuildRyowSnapshot(
    const std::shared_ptr<const CatalogSnapshot>& base,
    const Transaction& txn) const {
  const uint64_t tid = txn.txn_id();
  const uint64_t meta_epoch = txn.MetaMutationEpoch();
  const uint64_t base_epoch = base->ddl_epoch;

  {
    std::lock_guard<std::mutex> cache_lock(ryow_cache_mu_);
    if (const auto it = ryow_cache_.find(tid);
        it != ryow_cache_.end() &&
        it->second.meta_mutation_epoch == meta_epoch &&
        it->second.base_ddl_epoch == base_epoch &&
        it->second.snapshot != nullptr) {
      return it->second.snapshot;
    }
  }

  std::shared_ptr<const CatalogSnapshot> built = BuildRyowSnapshot(base, txn);

  {
    std::lock_guard<std::mutex> cache_lock(ryow_cache_mu_);
    if (ryow_cache_.size() >= 64) {
      ryow_cache_.clear();
    }
    ryow_cache_[tid] = RyowCacheEntry{meta_epoch, base_epoch, built};
  }
  return built;
}

std::pair<std::shared_ptr<const CatalogSnapshot>,
          std::shared_ptr<const CatalogSnapshot>>
CatalogStore::VisibleAndCommittedSnapshots(
    const Transaction* viewer_txn) const {
  std::shared_ptr<const CatalogSnapshot> base;
  std::shared_ptr<const CatalogSnapshot> latest;
  {
    StripedSnapshotLock::ReadGuard lock(snapshot_lock_,
                                        SnapshotReaderHint(viewer_txn));
    latest = committed_history_.back().snapshot;
    if (viewer_txn == nullptr) {
      return {latest, latest};
    }
    base = SnapshotForReadTsLocked(viewer_txn->read_ts());
  }

  if (!viewer_txn->HasMetaWrites()) {
    return {std::move(base), std::move(latest)};
  }

  return {GetOrBuildRyowSnapshot(base, *viewer_txn), std::move(latest)};
}

std::shared_ptr<const CatalogSnapshot> CatalogStore::LatestSnapshotWithRyow(
    const Transaction* viewer_txn) const {
  std::shared_ptr<const CatalogSnapshot> latest;
  {
    StripedSnapshotLock::ReadGuard lock(snapshot_lock_,
                                        SnapshotReaderHint(viewer_txn));
    latest = committed_history_.back().snapshot;
  }
  if (viewer_txn == nullptr || !viewer_txn->HasMetaWrites()) {
    return latest;
  }
  return GetOrBuildRyowSnapshot(latest, *viewer_txn);
}

std::shared_ptr<const CatalogSnapshot> CatalogStore::VisibleSnapshot(
    const Transaction* viewer_txn) const {
  return VisibleAndCommittedSnapshots(viewer_txn).first;
}

void CatalogStore::OnTxnAborted(uint64_t txn_id) noexcept {
  std::lock_guard<std::mutex> cache_lock(ryow_cache_mu_);
  ryow_cache_.erase(txn_id);
}

size_t CatalogStore::RyowCacheSize() const noexcept {
  std::lock_guard<std::mutex> cache_lock(ryow_cache_mu_);
  return ryow_cache_.size();
}

// =============================================================================
// Shared Static Helpers
// =============================================================================

bool CatalogStore::HasCoveringUniqueKey(
    const TableCatalogEntry& table, const std::vector<uint32_t>& ref_col_ids,
    uint32_t excluded_index_id, bool exclude_pk) noexcept {
  if (ref_col_ids.empty()) {
    return false;
  }

  std::vector<uint32_t> target = ref_col_ids;
  std::sort(target.begin(), target.end());

  if (!exclude_pk && !table.has_hidden_rowid &&
      table.pk_col_indices.size() == target.size()) {
    std::vector<uint32_t> pk_cids;
    pk_cids.reserve(table.pk_col_indices.size());
    for (uint32_t idx : table.pk_col_indices) {
      if (idx < table.columns.size()) {
        pk_cids.push_back(table.columns[idx].col_id);
      }
    }
    std::sort(pk_cids.begin(), pk_cids.end());
    if (pk_cids == target) {
      return true;
    }
  }

  for (const IndexCatalogEntry& idx : table.indexes) {
    if (!idx.is_unique || idx.index_id == excluded_index_id ||
        idx.key_columns.size() != target.size()) {
      continue;
    }
    std::vector<uint32_t> idx_cids;
    idx_cids.reserve(idx.key_columns.size());
    for (const IndexColumnDef& kc : idx.key_columns) {
      if (kc.col_idx < table.columns.size()) {
        idx_cids.push_back(table.columns[kc.col_idx].col_id);
      }
    }
    std::sort(idx_cids.begin(), idx_cids.end());
    if (idx_cids == target) {
      return true;
    }
  }

  return false;
}

Status CatalogStore::CheckTableSnapshotCompatible(
    const TableCatalogEntry& table, const Transaction& txn) {
  if (table.min_compatible_read_ts > 0 &&
      txn.read_ts() < table.min_compatible_read_ts) {
    return Status::Error(
        SqlState::SERIALIZATION_FAILURE,
        "could not serialize access due to concurrent schema change on "
        "relation \"" +
            table.table_name + "\"");
  }
  return Status::Ok();
}

std::string CatalogStore::QuoteSqlIdent(std::string_view ident) {
  bool simple = !ident.empty();
  if (simple) {
    const unsigned char c0 = static_cast<unsigned char>(ident[0]);
    if (!((c0 >= 'a' && c0 <= 'z') || c0 == '_')) {
      simple = false;
    }
  }
  for (size_t i = 1; simple && i < ident.size(); ++i) {
    const unsigned char ch = static_cast<unsigned char>(ident[i]);
    if (!((ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch == '_')) {
      simple = false;
    }
  }
  if (simple) {
    return std::string(ident);
  }

  std::string out;
  out.reserve(ident.size() + 2);
  out.push_back('"');
  for (char ch : ident) {
    if (ch == '"') {
      out.push_back('"');
    }
    out.push_back(ch);
  }
  out.push_back('"');
  return out;
}

std::string CatalogStore::EscapeSqlSingleQuotes(std::string_view text) {
  std::string out;
  out.reserve(text.size());
  for (char ch : text) {
    if (ch == '\'') {
      out.push_back('\'');
    }
    out.push_back(ch);
  }
  return out;
}

// =============================================================================
// Transactional Table, Index & Extended Statistics DDL Staging
// =============================================================================

Result<std::shared_ptr<const TableCatalogEntry>>
CatalogStore::CreateTableInTxn(const CreateTableRequest& req,
                               Transaction* txn) {
  if (txn == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "CatalogStore::CreateTableInTxn null Transaction");
  }

  TableCatalogEntry new_entry;
  if (Status st = BuildValidatedTableEntry(req, &new_entry); !st.ok()) {
    return st;
  }

  auto snap = VisibleSnapshot(txn);
  if (!snap->schema_id_by_name.contains(new_entry.schema_name)) {
    return Status::Error(
        SqlState::INVALID_SCHEMA_NAME,
        "schema \"" + new_entry.schema_name + "\" does not exist");
  }

  if (const auto tbl_it = snap->table_id_by_name.find(
          CatalogSchemaObjectView{new_entry.schema_name, new_entry.table_name});
      tbl_it != snap->table_id_by_name.end()) {
    if (req.if_not_exists) {
      return snap->tables_by_id.at(tbl_it->second);
    }
    return Status::Error(
        SqlState::DUPLICATE_TABLE,
        "relation \"" + new_entry.table_name + "\" already exists");
  }

  if (snap->RelationNameExists(new_entry.schema_name, new_entry.table_name)) {
    return Status::Error(
        SqlState::DUPLICATE_TABLE,
        "relation \"" + new_entry.table_name + "\" already exists");
  }

  std::unordered_set<std::string> reserved_names;
  reserved_names.insert(new_entry.table_name);

  const std::string pk_name = new_entry.EffectivePkName();
  if (!pk_name.empty()) {
    if (reserved_names.contains(pk_name) ||
        snap->RelationNameExists(new_entry.schema_name, pk_name)) {
      return Status::Error(SqlState::DUPLICATE_TABLE,
                           "relation \"" + pk_name + "\" already exists");
    }
    reserved_names.insert(pk_name);
  }

  auto tid_res = seq_mgr_->AllocateTableId();
  if (!tid_res.ok()) {
    return tid_res.status();
  }
  new_entry.table_id = tid_res.value();

  uint64_t allocated_columnar_rid = 0;
  if (req.columnar_replica.has_value()) {
    auto rid_res = AllocateColumnarReplicaId();
    if (!rid_res.ok()) {
      return rid_res.status();
    }
    allocated_columnar_rid = rid_res.value();
    ColumnarReplicaSpec spec = *req.columnar_replica;
    spec.replica_id = allocated_columnar_rid;
    spec.state = ColumnarReplicaState::READY;
    spec.auto_managed = false;
    new_entry.columnar_replica = spec;
  }

  // 1. Materialize inline/table `UNIQUE` constraint indexes.
  for (const CreateTableUniqueSpec& uq : req.unique_constraints) {
    if (uq.col_names.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "UNIQUE constraint must specify at least one column");
    }
    std::vector<IndexColumnDef> key_cols;
    key_cols.reserve(uq.col_names.size());
    std::unordered_set<uint32_t> seen_uq_cols;
    for (const std::string& col_name : uq.col_names) {
      const auto col_idx = new_entry.FindColumnIndex(col_name);
      if (!col_idx.has_value() || IsHiddenRowIdColumn(new_entry, *col_idx)) {
        return Status::Error(SqlState::UNDEFINED_COLUMN,
                             "column \"" + col_name +
                                 "\" named in key does not exist");
      }
      if (!seen_uq_cols.insert(*col_idx).second) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "column \"" + col_name +
                "\" appears twice in unique constraint");
      }
      key_cols.push_back(IndexColumnDef{*col_idx, /*is_desc=*/false});
    }

    std::string idx_name;
    if (!uq.constraint_name.empty()) {
      if (reserved_names.contains(uq.constraint_name) ||
          snap->RelationNameExists(new_entry.schema_name, uq.constraint_name)) {
        return Status::Error(
            SqlState::DUPLICATE_OBJECT,
            "relation \"" + uq.constraint_name + "\" already exists");
      }
      idx_name = uq.constraint_name;
    } else {
      std::string base = new_entry.table_name;
      for (const std::string& col_name : uq.col_names) {
        base += "_" + col_name;
      }
      base += "_key";
      idx_name = AllocateUniqueRelationName(*snap, new_entry.schema_name, base,
                                            reserved_names);
    }
    reserved_names.insert(idx_name);

    auto iid_res = seq_mgr_->AllocateIndexId();
    if (!iid_res.ok()) {
      return iid_res.status();
    }

    IndexCatalogEntry idx_entry{
        iid_res.value(),
        new_entry.table_id,
        new_entry.schema_name,
        std::move(idx_name),
        /*is_unique=*/true,
        std::move(key_cols),
        /*created_commit_ts=*/0,
        /*is_constraint=*/true,
    };
    idx_entry.pending_commit_ts_stamp = true;
    new_entry.indexes.push_back(std::move(idx_entry));
  }

  // 2. Materialize owned `SERIAL` and `GENERATED AS IDENTITY` sequences.
  std::vector<SequenceCatalogEntry> owned_sequences;
  for (const CreateTableAutoSeqSpec& spec : req.auto_sequences) {
    if (spec.col_idx >= new_entry.columns.size() ||
        IsHiddenRowIdColumn(new_entry, spec.col_idx)) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "CatalogStore::CreateTableInTxn auto_sequence col_idx out of range");
    }

    ColumnDef& col = new_entry.columns[spec.col_idx];
    if (col.type.id != TypeId::INT4 && col.type.id != TypeId::INT8) {
      return Status::Error(
          SqlState::DATATYPE_MISMATCH,
          "identity or serial column \"" + col.name +
              "\" must have integer or bigint type");
    }

    CreateSequenceRequest sreq = spec.seq_options;
    sreq.schema_name = new_entry.schema_name;
    sreq.data_type = col.type;
    if (sreq.seq_name.empty()) {
      const std::string base = new_entry.table_name + "_" + col.name + "_seq";
      sreq.seq_name = AllocateUniqueRelationName(*snap, new_entry.schema_name,
                                                 base, reserved_names);
    } else if (reserved_names.contains(sreq.seq_name) ||
               snap->RelationNameExists(new_entry.schema_name, sreq.seq_name)) {
      return Status::Error(
          SqlState::DUPLICATE_TABLE,
          "relation \"" + sreq.seq_name + "\" already exists");
    }
    reserved_names.insert(sreq.seq_name);

    SequenceCatalogEntry seq_entry;
    if (Status st =
            SequenceManager::BuildValidatedSequenceEntry(sreq, &seq_entry);
        !st.ok()) {
      return st;
    }

    auto sid_res = seq_mgr_->AllocateSeqId();
    if (!sid_res.ok()) {
      return sid_res.status();
    }
    seq_entry.seq_id = sid_res.value();
    seq_entry.owned_by_table_id = new_entry.table_id;
    seq_entry.owned_by_col_id = col.col_id;

    col.nullable = false;
    if (spec.is_identity) {
      col.identity_seq_id = seq_entry.seq_id;
      col.default_expr_sql.reset();
      col.default_seq_refs.clear();
    } else {
      const std::string qualified_seq =
          QuoteSqlIdent(seq_entry.schema_name) + "." +
          QuoteSqlIdent(seq_entry.seq_name);
      col.default_expr_sql =
          "nextval('" + EscapeSqlSingleQuotes(qualified_seq) + "')";
      col.default_seq_refs = {DefaultSequenceRef{
          seq_entry.seq_id,
          seq_entry.schema_name,
          seq_entry.seq_name,
      }};
    }

    owned_sequences.push_back(std::move(seq_entry));
  }

  // 3. Materialize `FOREIGN KEY` constraints (external & self-referencing).
  for (const CreateTableForeignKeySpec& fk_spec : req.foreign_keys) {
    std::vector<uint32_t> child_col_ids;
    child_col_ids.reserve(fk_spec.col_names.size());
    for (const std::string& cn : fk_spec.col_names) {
      const auto cidx = new_entry.FindColumnIndex(cn);
      if (!cidx.has_value() || IsHiddenRowIdColumn(new_entry, *cidx)) {
        return Status::Error(
            SqlState::UNDEFINED_COLUMN,
            "column \"" + cn + "\" referenced in foreign key does not exist");
      }
      child_col_ids.push_back(new_entry.columns[*cidx].col_id);
    }

    const std::string_view ref_schema = NormalizeSchema(fk_spec.ref_schema);
    const bool is_self = (ref_schema == new_entry.schema_name &&
                          fk_spec.ref_table == new_entry.table_name);
    const TableCatalogEntry* parent_ptr = nullptr;
    if (is_self) {
      parent_ptr = &new_entry;
    } else {
      const auto pit = snap->table_id_by_name.find(
          CatalogSchemaObjectView{ref_schema, fk_spec.ref_table});
      if (pit == snap->table_id_by_name.end()) {
        return Status::Error(
            SqlState::UNDEFINED_TABLE,
            "relation \"" + fk_spec.ref_table + "\" does not exist");
      }
      parent_ptr = snap->tables_by_id.at(pit->second).get();
    }

    std::vector<uint32_t> ref_col_ids;
    ref_col_ids.reserve(fk_spec.ref_col_names.size());
    for (const std::string& rcn : fk_spec.ref_col_names) {
      const auto ridx = parent_ptr->FindColumnIndex(rcn);
      if (!ridx.has_value() || IsHiddenRowIdColumn(*parent_ptr, *ridx)) {
        return Status::Error(
            SqlState::UNDEFINED_COLUMN,
            "column \"" + rcn + "\" referenced in foreign key does not exist");
      }
      ref_col_ids.push_back(parent_ptr->columns[*ridx].col_id);
    }

    if (!HasCoveringUniqueKey(*parent_ptr, ref_col_ids)) {
      return Status::Error(
          SqlState::INVALID_FOREIGN_KEY,
          "there is no unique constraint matching given keys for referenced "
          "table \"" +
              parent_ptr->table_name + "\"");
    }

    std::string fk_name = fk_spec.constraint_name;
    if (fk_name.empty()) {
      std::string base = new_entry.table_name;
      for (const std::string& cn : fk_spec.col_names) {
        base += "_" + cn;
      }
      base += "_fkey";
      fk_name = base;
      for (uint32_t suffix = 1; reserved_names.contains(fk_name); ++suffix) {
        fk_name = base + std::to_string(suffix);
      }
    } else if (reserved_names.contains(fk_name)) {
      return Status::Errorf(
          SqlState::DUPLICATE_OBJECT,
          "constraint \"{}\" for relation \"{}\" already exists", fk_name,
          new_entry.table_name);
    }
    reserved_names.insert(fk_name);

    ForeignKeyConstraintDef fk_def;
    fk_def.fk_id = new_entry.next_fk_id++;
    fk_def.name = std::move(fk_name);
    fk_def.col_ids = std::move(child_col_ids);
    fk_def.ref_table_id = parent_ptr->table_id;
    fk_def.ref_col_ids = std::move(ref_col_ids);
    fk_def.on_delete = fk_spec.on_delete;
    fk_def.on_update = fk_spec.on_update;
    new_entry.foreign_keys.push_back(std::move(fk_def));
  }

  // 4. Serialize and stage table + owned sequences into `TxnWriteBuffer`.
  auto tbl_pb = catalog_detail::SerializeTableProto(new_entry);
  if (!tbl_pb.ok()) {
    return tbl_pb.status();
  }

  std::vector<std::pair<std::string, std::string>> seq_pbs;
  seq_pbs.reserve(owned_sequences.size());
  for (const SequenceCatalogEntry& seq : owned_sequences) {
    auto spb = catalog_detail::SerializeSequenceProto(seq);
    if (!spb.ok()) {
      return spb.status();
    }
    seq_pbs.emplace_back(KeyCodec::EncodeMetaSequenceKey(seq.seq_id),
                         std::move(spb).value());
  }

  if (Status st = txn->ApplyMetaPut(
          KeyCodec::EncodeMetaTableKey(new_entry.table_id),
          std::move(tbl_pb).value());
      !st.ok()) {
    return st;
  }

  if (allocated_columnar_rid != 0) {
    txn->ddl_journal().RecordColumnarReplicaOp(
        new_entry.table_id, allocated_columnar_rid, /*old_replica_id=*/0,
        /*prebuilt_already_activated=*/false);
  }

  for (size_t i = 0; i < owned_sequences.size(); ++i) {
    if (Status st = txn->ApplyMetaPut(std::move(seq_pbs[i].first),
                                      std::move(seq_pbs[i].second));
        !st.ok()) {
      return st;
    }
    txn->ddl_journal().RecordSeqRuntime(
        owned_sequences[i].seq_id, owned_sequences[i].start_value,
        /*is_called=*/false, /*is_reset=*/false);
  }

  return std::make_shared<const TableCatalogEntry>(std::move(new_entry));
}

Status CatalogStore::DropTableInTxn(std::string_view schema,
                                    std::string_view name, bool if_exists,
                                    Transaction* txn) {
  if (txn == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "CatalogStore::DropTableInTxn null Transaction");
  }

  const std::string_view norm_schema = NormalizeSchema(schema);
  auto [snap, committed] = VisibleAndCommittedSnapshots(txn);

  const auto tbl_it =
      snap->table_id_by_name.find(CatalogSchemaObjectView{norm_schema, name});
  if (tbl_it == snap->table_id_by_name.end()) {
    if (snap->view_id_by_name.contains(
            CatalogSchemaObjectView{norm_schema, name}) ||
        snap->seq_id_by_name.contains(
            CatalogSchemaObjectView{norm_schema, name})) {
      return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                           "\"" + std::string(name) + "\" is not a table");
    }
    if (if_exists) {
      return Status::Ok();
    }
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "table \"" + std::string(norm_schema) + "." + std::string(name) +
            "\" does not exist");
  }

  const std::shared_ptr<const TableCatalogEntry> target =
      snap->tables_by_id.at(tbl_it->second);
  const uint32_t tid = target->table_id;

  if (Status st = CheckTableWriteCompatible(tid, *txn); !st.ok()) {
    return st;
  }

  // Reject dropping a table still referenced by another surviving table's FK
  // (`CASCADE` callers strip child FKs first).
  if (const auto rfk_it = snap->referencing_fks_by_target_id.find(tid);
      rfk_it != snap->referencing_fks_by_target_id.end()) {
    for (const auto& entry : rfk_it->second) {
      if (entry.child_table_id != tid) {
        const auto& child_tbl = snap->tables_by_id.at(entry.child_table_id);
        return Status::Errorf(
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
            "cannot drop table \"{}\" because constraint \"{}\" on table "
            "\"{}\" depends on it",
            target->table_name, entry.fk.name, child_tbl->table_name);
      }
    }
  }

  // Reject dropping a table while any surviving view depends on it.
  for (const auto& [vid, view] : snap->views_by_id) {
    (void)vid;
    if (view != nullptr &&
        std::find(view->dep_table_ids.begin(), view->dep_table_ids.end(),
                  tid) != view->dep_table_ids.end()) {
      return Status::Errorf(
          SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
          "cannot drop table \"{}\" because view \"{}\" depends on it",
          target->table_name, view->view_name);
    }
  }

  // Collect all owned sequences (`SERIAL` / `IDENTITY`) to cascade-drop.
  std::vector<uint32_t> owned_seq_ids;
  for (const auto& [sid, seq] : snap->sequences_by_id) {
    if (seq.owned_by_table_id == tid) {
      owned_seq_ids.push_back(sid);
    }
  }

  // Compute deferred physical drop ranges when `tid` existed in the committed
  // snapshot (covering both committed table rows and committed index prefixes
  // under the committed physical `storage_id`).
  std::vector<std::pair<std::string, std::string>> deferred_ranges;
  uint32_t dropped_committed_tid = 0;
  uint32_t committed_sid = 0;
  std::vector<uint64_t> deferred_columnar_ids;
  if (const auto cit = committed->tables_by_id.find(tid);
      cit != committed->tables_by_id.end() && cit->second != nullptr) {
    dropped_committed_tid = tid;
    committed_sid = cit->second->effective_storage_id();
    if (Status st = AppendTableAndIndexDeleteRanges(
            committed_sid, *cit->second, "CatalogStore::DropTableInTxn",
            &deferred_ranges);
        !st.ok()) {
      return st;
    }
    if (cit->second->columnar_replica.has_value() &&
        cit->second->columnar_replica->replica_id != 0) {
      deferred_columnar_ids.push_back(
          cit->second->columnar_replica->replica_id);
    }
  }

  // Apply `0x03` deletions to `TxnWriteBuffer`.
  if (Status st = txn->ApplyMetaDelete(KeyCodec::EncodeMetaTableKey(tid));
      !st.ok()) {
    return st;
  }
  for (uint32_t sid : owned_seq_ids) {
    if (Status st = txn->ApplyMetaDelete(KeyCodec::EncodeMetaSequenceKey(sid));
        !st.ok()) {
      return st;
    }
  }

  // Record data-prefix filter (for ALL dropped tables, both same-txn created
  // and pre-existing committed, across both active and committed physical
  // storage generations) and deferred physical drop (for committed).
  const uint32_t target_sid = target->effective_storage_id();
  txn->ddl_journal().RecordDroppedTableDataPrefix(target_sid);
  if (committed_sid != 0 && committed_sid != target_sid) {
    txn->ddl_journal().RecordDroppedTableDataPrefix(committed_sid);
  }
  if (dropped_committed_tid != 0) {
    txn->ddl_journal().RecordDeferredDrop(std::move(deferred_ranges),
                                          dropped_committed_tid,
                                          std::move(deferred_columnar_ids));
  }

  // Record post-commit replica detachment when either the active staged entry
  // or the pre-existing committed entry carried a columnar replica.
  const uint64_t target_rid =
      target->columnar_replica.has_value()
          ? target->columnar_replica->replica_id
          : 0u;
  uint64_t committed_rid = 0;
  if (const auto cit = committed->tables_by_id.find(tid);
      cit != committed->tables_by_id.end() && cit->second != nullptr &&
      cit->second->columnar_replica.has_value()) {
    committed_rid = cit->second->columnar_replica->replica_id;
  }
  if (committed_rid != 0) {
    txn->ddl_journal().RecordColumnarReplicaOp(
        tid, /*new_replica_id=*/0, committed_rid,
        /*prebuilt_already_activated=*/false);
  }
  if (target_rid != 0 && target_rid != committed_rid) {
    txn->ddl_journal().RecordColumnarReplicaOp(
        tid, /*new_replica_id=*/0, target_rid,
        /*prebuilt_already_activated=*/false);
  }
  return Status::Ok();
}

Status CatalogStore::TruncateTableInTxn(uint32_t table_id, Transaction* txn) {
  if (engine_ == nullptr || txn == nullptr || table_id == 0) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CatalogStore::TruncateTableInTxn called with invalid arguments");
  }
  if (txn->state() != Transaction::State::ACTIVE) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CatalogStore::TruncateTableInTxn called on non-active transaction");
  }
  if (txn->is_read_only()) {
    return Status::Error(
        SqlState::READ_ONLY_SQL_TRANSACTION,
        "cannot execute TRUNCATE in a read-only transaction");
  }

  auto [snap, committed] = VisibleAndCommittedSnapshots(txn);

  const auto tbl_it = snap->tables_by_id.find(table_id);
  if (tbl_it == snap->tables_by_id.end() || tbl_it->second == nullptr) {
    return Status::Error(SqlState::UNDEFINED_TABLE,
                         "relation with table_id " + std::to_string(table_id) +
                             " does not exist");
  }
  if (Status st = CheckTableWriteCompatible(table_id, *txn); !st.ok()) {
    return st;
  }
  const std::shared_ptr<const TableCatalogEntry> old_table = tbl_it->second;

  auto new_sid_res = seq_mgr_->AllocateTableId();
  if (!new_sid_res.ok()) {
    return new_sid_res.status();
  }
  const uint32_t new_storage_id = new_sid_res.value();
  const uint32_t old_storage_id = old_table->effective_storage_id();

  TableCatalogEntry updated = *old_table;
  updated.storage_id = new_storage_id;

  // The newly allocated physical `storage_id` starts completely empty with zero
  // old-version rows on disk, so clearing `schema_history` and frozen column
  // `missing_default_value` entries resets schema-evolution history cleanly.
  // Older MVCC snapshots continue reading their pre-truncate immutable
  // `TableCatalogEntry` (with full `schema_history`) from `committed_history_`.
  updated.schema_history.clear();
  for (ColumnDef& col : updated.columns) {
    col.missing_default_value.reset();
  }
  updated.RefreshEvolutionLayouts();

  // Rotate `replica_id` alongside the fresh `storage_id` so post-commit
  // initializes a clean empty replica paired with `new_storage_id`, while the
  // retired pre-truncate replica directory is reclaimed via `DeferredDropQueue`
  // once all older snapshots complete.
  uint64_t old_replica_id = 0;
  uint64_t new_replica_id = 0;
  if (old_table->columnar_replica.has_value()) {
    old_replica_id = old_table->columnar_replica->replica_id;
    auto new_rid_res = AllocateColumnarReplicaId();
    if (!new_rid_res.ok()) {
      return new_rid_res.status();
    }
    new_replica_id = new_rid_res.value();
    updated.columnar_replica->replica_id = new_replica_id;
    updated.columnar_replica->state = ColumnarReplicaState::READY;
  }

  // When `old_storage_id` is the committed physical generation on disk:
  //   1. Prune obsolete `storage_history` entries already below RocksDB's
  //      `FullHistoryTsLow()` GC watermark so `storage_history` stays bounded.
  //   2. Append `{old_storage_id, 0, pending_commit_ts_stamp = true}` (stamped
  //      to `effective_commit_ts` at COMMIT) so older `REPEATABLE READ`
  //      snapshots continue scanning `old_storage_id` cleanly.
  //   3. Enqueue `[old_storage_id data + index ranges]` (and committed
  //      `old_replica_id`, if any) into `DeferredDropQueue` so physical space
  //      is reclaimed once all older snapshots complete.
  std::vector<std::pair<std::string, std::string>> deferred_ranges;
  std::vector<uint64_t> deferred_columnar_ids;
  const auto cit = committed->tables_by_id.find(table_id);
  if (cit != committed->tables_by_id.end() && cit->second != nullptr &&
      cit->second->effective_storage_id() == old_storage_id) {
    const uint64_t gc_low = engine_->FullHistoryTsLow();
    std::erase_if(updated.storage_history,
                  [gc_low](const StorageGenerationEntry& gen) {
                    return !gen.pending_commit_ts_stamp &&
                           gen.replaced_commit_ts <= gc_low;
                  });
    updated.storage_history.push_back(StorageGenerationEntry{
        .storage_id = old_storage_id,
        .replaced_commit_ts = 0,
        .pending_commit_ts_stamp = true,
    });

    if (Status st = AppendTableAndIndexDeleteRanges(
            old_storage_id, *cit->second, "CatalogStore::TruncateTableInTxn",
            &deferred_ranges);
        !st.ok()) {
      return st;
    }
    if (cit->second->columnar_replica.has_value() &&
        cit->second->columnar_replica->replica_id != 0) {
      deferred_columnar_ids.push_back(
          cit->second->columnar_replica->replica_id);
    }
  }

  auto tbl_pb = catalog_detail::SerializeTableProto(updated);
  if (!tbl_pb.ok()) {
    return tbl_pb.status();
  }

  if (Status st = txn->ApplyMetaPut(KeyCodec::EncodeMetaTableKey(table_id),
                                    std::move(tbl_pb).value());
      !st.ok()) {
    return st;
  }

  txn->ddl_journal().RecordTableEpochMutation(
      table_id, /*schema_mutated=*/true,
      /*replica_mutated=*/new_replica_id != 0);

  if (!deferred_ranges.empty() || !deferred_columnar_ids.empty()) {
    txn->ddl_journal().RecordDeferredDrop(std::move(deferred_ranges),
                                          /*dropped_committed_table_id=*/0,
                                          std::move(deferred_columnar_ids));
  }
  if (new_replica_id != 0 || old_replica_id != 0) {
    txn->ddl_journal().RecordColumnarReplicaOp(
        table_id, new_replica_id, old_replica_id,
        /*prebuilt_already_activated=*/false);
  }
  txn->ddl_journal().RecordDroppedTableDataPrefix(old_storage_id);
  txn->ddl_journal().RecordTableWriteEffect(table_id, /*clear_stats=*/true,
                                            /*mark_rewritten=*/false);
  txn->ddl_journal().RecordTruncatedTable(table_id);

  // Register the newly allocated physical `storage_id` so subsequent writes in
  // the same transaction immediately map back to logical `table_id`.
  txn->RecordStorageTableMapping(new_storage_id, table_id);

  return Status::Ok();
}

Result<IndexCatalogEntry> CatalogStore::CreateIndexInTxn(
    const CreateIndexRequest& req, Transaction* txn,
    SessionActivity* activity) {
  if (engine_ == nullptr || txn == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CatalogStore::CreateIndexInTxn null RocksEngine or Transaction");
  }
  if (txn->state() != Transaction::State::ACTIVE) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CatalogStore::CreateIndexInTxn called on non-active transaction");
  }
  if (txn->is_read_only()) {
    return Status::Error(
        SqlState::READ_ONLY_SQL_TRANSACTION,
        "cannot execute CREATE INDEX in a read-only transaction");
  }
  if (Status st = ValidateCreateIndexRequest(req); !st.ok()) {
    return st;
  }

  const std::string_view norm_schema = NormalizeSchema(req.schema_name);
  auto [snap, committed] = VisibleAndCommittedSnapshots(txn);

  const auto tbl_it = snap->table_id_by_name.find(
      CatalogSchemaObjectView{norm_schema, req.table_name});
  if (tbl_it == snap->table_id_by_name.end()) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "relation \"" + std::string(norm_schema) + "." + req.table_name +
            "\" does not exist");
  }
  const std::shared_ptr<const TableCatalogEntry> old_table_ptr =
      snap->tables_by_id.at(tbl_it->second);

  if (Status st = CheckTableWriteCompatible(old_table_ptr->table_id, *txn);
      !st.ok()) {
    return st;
  }

  if (const auto idx_it = snap->index_loc_by_name.find(
          CatalogSchemaObjectView{norm_schema, req.index_name});
      idx_it != snap->index_loc_by_name.end()) {
    if (req.if_not_exists) {
      const auto& owner = snap->tables_by_id.at(idx_it->second.table_id);
      for (const IndexCatalogEntry& existing : owner->indexes) {
        if (existing.index_id == idx_it->second.index_id) {
          return existing;
        }
      }
    }
    return Status::Error(
        SqlState::DUPLICATE_OBJECT,
        "relation \"" + req.index_name + "\" already exists");
  }

  if (snap->RelationNameExists(norm_schema, req.index_name)) {
    return Status::Error(
        SqlState::DUPLICATE_TABLE,
        "relation \"" + req.index_name + "\" already exists");
  }

  if (Status st = ValidateIndexKeyColumns(*old_table_ptr, req.index_name,
                                          req.key_columns);
      !st.ok()) {
    return st;
  }

  const bool is_created_in_txn =
      !committed->tables_by_id.contains(old_table_ptr->table_id);

  // Under `REPEATABLE READ` / `SERIALIZABLE`, reject concurrent table writes
  // committed after `txn->read_ts()` in O(1) via `TableWriteTsTracker`.
  if (!is_created_in_txn &&
      txn->isolation_level() != IsolationLevel::READ_COMMITTED &&
      txn->HasTableWritesAfter(old_table_ptr->table_id)) {
    return Status::Error(
        SqlState::SERIALIZATION_FAILURE,
        "could not serialize access due to concurrent update on table "
        "during CREATE INDEX");
  }

  auto iid_res = seq_mgr_->AllocateIndexId();
  if (!iid_res.ok()) {
    return iid_res.status();
  }
  const uint32_t assigned_index_id = iid_res.value();

  IndexCatalogEntry new_index{
      assigned_index_id,
      old_table_ptr->table_id,
      old_table_ptr->schema_name,
      req.index_name,
      req.is_unique,
      req.key_columns,
      /*created_commit_ts=*/0,
  };
  new_index.pending_commit_ts_stamp = true;

  TableCatalogEntry updated_table = *old_table_ptr;
  updated_table.indexes.push_back(new_index);
  auto tbl_pb = catalog_detail::SerializeTableProto(updated_table);
  if (!tbl_pb.ok()) {
    return tbl_pb.status();
  }

  // Bounded streaming backfill:
  //   - Non-unique indexes and NULL-containing unique entries (distinct per
  //     PostgreSQL semantics) stream directly into `txn->BufferPut(...)`.
  //   - Non-NULL unique index entries accumulate in a bounded in-memory buffer
  //     (up to `min(txn->spill_config().spill_bytes, 16 MiB)`), sort and
  //     adjacent-dedup in RAM, spill sorted runs into a local RAII
  //     `SortedSpillFile` backed by `SpillEngine`, and K-way merge via
  //     `SpillMergeCursor` to detect cross-run `23505` duplicates sequentially
  //     without per-row random `pread()` probes.
  std::vector<LogicalType> full_schema;
  full_schema.reserve(old_table_ptr->columns.size());
  for (const ColumnDef& col : old_table_ptr->columns) {
    full_schema.push_back(col.type);
  }

  const size_t idx_col_count = req.key_columns.size();
  const size_t pk_col_count = old_table_ptr->pk_col_indices.size();
  std::vector<uint32_t> projected_cols;
  projected_cols.reserve(idx_col_count + pk_col_count);

  std::vector<bool> is_desc;
  is_desc.reserve(idx_col_count);
  for (const IndexColumnDef& kc : req.key_columns) {
    projected_cols.push_back(kc.col_idx);
    is_desc.push_back(kc.is_desc);
  }
  for (uint32_t pk_idx : old_table_ptr->pk_col_indices) {
    projected_cols.push_back(pk_idx);
  }

  const uint32_t read_sid =
      old_table_ptr->effective_storage_id_for_read_ts(txn->read_ts());
  const uint32_t write_sid = old_table_ptr->effective_storage_id();
  txn->RecordStorageTableMapping(read_sid, old_table_ptr->table_id);
  txn->RecordStorageTableMapping(write_sid, old_table_ptr->table_id);

  const std::string table_prefix = KeyCodec::EncodeTablePrefix(read_sid);
  std::unique_ptr<TxnIterator> iter =
      txn->ScanPrefix(table_prefix, kOlapScanReadOptions);
  if (!iter) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CatalogStore::CreateIndexInTxn failed to open TxnIterator");
  }

  struct UniqueIndexEntry {
    std::string key;
    std::string val;
  };

  constexpr size_t kMaxUniqueDedupBufferBytes = 16ULL * 1024ULL * 1024ULL;
  const uint64_t cfg_spill_bytes = txn->spill_config().spill_bytes;
  const size_t dedup_budget_bytes =
      (cfg_spill_bytes == 0)
          ? kMaxUniqueDedupBufferBytes
          : static_cast<size_t>(
                std::min<uint64_t>(cfg_spill_bytes, kMaxUniqueDedupBufferBytes));

  std::string spill_dir = txn->spill_config().spill_dir;
  if (spill_dir.empty() && !engine_->data_dir().empty()) {
    spill_dir = (std::filesystem::path(engine_->data_dir()) / "tmp").string();
  }

  std::vector<UniqueIndexEntry> unique_buf;
  size_t unique_buf_bytes = 0;
  SortedSpillFile unique_spill;
  bool unique_spill_configured = false;

  auto make_unique_dup_error = [&]() -> Status {
    return Status::Error(
        SqlState::UNIQUE_VIOLATION,
        "could not create unique index \"" + req.index_name +
            "\": duplicate key value violates unique constraint");
  };

  auto sort_and_check_unique_buf = [&]() -> Status {
    std::sort(unique_buf.begin(), unique_buf.end(),
              [](const UniqueIndexEntry& a, const UniqueIndexEntry& b) {
                return a.key < b.key;
              });
    for (size_t i = 1; i < unique_buf.size(); ++i) {
      if (unique_buf[i].key == unique_buf[i - 1].key) {
        return make_unique_dup_error();
      }
    }
    return Status::Ok();
  };

  auto flush_unique_run = [&]() -> Status {
    if (unique_buf.empty()) {
      return Status::Ok();
    }
    if (Status st = sort_and_check_unique_buf(); !st.ok()) {
      return st;
    }
    if (!unique_spill_configured) {
      const std::string prefix = "uidx_" + std::to_string(txn->txn_id()) +
                                 "_" + std::to_string(assigned_index_id);
      unique_spill.Configure(spill_dir, prefix, txn->spill_engine());
      unique_spill_configured = true;
    }
    size_t pos = 0;
    Status run_st = unique_spill.AppendSortedRun(
        [&](std::string_view* key_out, std::string_view* val_out) -> bool {
          if (pos >= unique_buf.size()) {
            return false;
          }
          *key_out = unique_buf[pos].key;
          *val_out = unique_buf[pos].val;
          ++pos;
          return true;
        });
    unique_buf.clear();
    unique_buf_bytes = 0;
    return run_st;
  };

  Status backfill_st = Status::Ok();
  uint64_t rows_scanned = 0;
  for (; iter->Valid(); iter->Next()) {
    if (activity != nullptr && (++rows_scanned & 0xFFu) == 0) {
      if (Status cancel_st = activity->CheckCancelled(); !cancel_st.ok()) {
        backfill_st = std::move(cancel_st);
        break;
      }
    }

    auto decoded = DecodeTableRow(*old_table_ptr, iter->Value(), full_schema,
                                  projected_cols);
    if (!decoded.ok()) {
      backfill_st = decoded.status();
      break;
    }

    const std::vector<Value>& vals = decoded.value();
    const std::span<const Value> idx_vals(vals.data(), idx_col_count);
    const std::span<const Value> pk_vals(vals.data() + idx_col_count,
                                         pk_col_count);

    if (req.is_unique) {
      bool has_null = false;
      std::string idx_key = KeyCodec::EncodeUniqueIndexKey(
          write_sid, assigned_index_id, idx_vals, is_desc, pk_vals, &has_null);
      std::string idx_val =
          KeyCodec::EncodeIndexValue(/*is_unique_non_null=*/!has_null, pk_vals);

      if (has_null) {
        // PostgreSQL treats NULLs as distinct in UNIQUE indexes: bypass
        // sort/merge dedup and buffer directly.
        if (Status st = txn->BufferPut(std::move(idx_key), std::move(idx_val),
                                       WriteIntent::INSERT);
            !st.ok()) {
          backfill_st = std::move(st);
          break;
        }
        continue;
      }

      unique_buf_bytes +=
          sizeof(UniqueIndexEntry) + idx_key.size() + idx_val.size();
      unique_buf.push_back(
          UniqueIndexEntry{std::move(idx_key), std::move(idx_val)});
      if (!spill_dir.empty() && unique_buf_bytes >= dedup_budget_bytes) {
        if (Status st = flush_unique_run(); !st.ok()) {
          backfill_st = std::move(st);
          break;
        }
      }
    } else {
      std::string idx_key = KeyCodec::EncodeNonUniqueIndexKey(
          write_sid, assigned_index_id, idx_vals, is_desc, pk_vals);
      std::string idx_val =
          KeyCodec::EncodeIndexValue(/*is_unique_non_null=*/false, pk_vals);
      if (Status st = txn->BufferPut(std::move(idx_key), std::move(idx_val),
                                     WriteIntent::INSERT);
          !st.ok()) {
        backfill_st = std::move(st);
        break;
      }
    }
  }

  if (backfill_st.ok() && !iter->status().ok()) {
    backfill_st = iter->status();
  }
  // Close `iter` strictly BEFORE `CommitStatement()` / `RollbackStatement()`.
  iter.reset();

  // Finalize sorted merge-dedup for UNIQUE indexes and emit entries into
  // `txn->BufferPut(...)` in strictly ascending key order.
  if (backfill_st.ok() && req.is_unique) {
    if (!unique_spill.HasRuns()) {
      backfill_st = sort_and_check_unique_buf();
      uint64_t emitted = 0;
      for (UniqueIndexEntry& entry : unique_buf) {
        if (!backfill_st.ok()) {
          break;
        }
        if (activity != nullptr && (++emitted & 0xFFu) == 0) {
          if (Status cancel_st = activity->CheckCancelled(); !cancel_st.ok()) {
            backfill_st = std::move(cancel_st);
            break;
          }
        }
        if (Status st = txn->BufferPut(std::move(entry.key),
                                       std::move(entry.val),
                                       WriteIntent::INSERT);
            !st.ok()) {
          backfill_st = std::move(st);
          break;
        }
      }
    } else {
      backfill_st = flush_unique_run();
      if (backfill_st.ok()) {
        SpillMergeCursor cursor(unique_spill, MergeOrder::OLDEST_FIRST);
        bool has_prev = false;
        std::string prev_key;
        uint64_t merged = 0;

        for (; cursor.Valid(); cursor.Next()) {
          if (activity != nullptr && (++merged & 0xFFu) == 0) {
            if (Status cancel_st = activity->CheckCancelled();
                !cancel_st.ok()) {
              backfill_st = std::move(cancel_st);
              break;
            }
          }

          const std::string_view cur_key = cursor.Key();
          const std::string_view cur_val = cursor.Value();
          if (has_prev && cur_key == prev_key) {
            backfill_st = make_unique_dup_error();
            break;
          }
          prev_key.assign(cur_key.data(), cur_key.size());
          has_prev = true;

          if (Status st = txn->BufferPut(std::string(cur_key),
                                         std::string(cur_val),
                                         WriteIntent::INSERT);
              !st.ok()) {
            backfill_st = std::move(st);
            break;
          }
        }

        if (backfill_st.ok() && !cursor.status().ok()) {
          backfill_st = cursor.status();
        }
      }
    }
  }
  // Explicitly unlink any temporary spill file before returning or committing.
  unique_spill.Reset();

  if (!backfill_st.ok()) {
    txn->RollbackStatement();
    return backfill_st;
  }

  if (Status commit_stmt_st = txn->CommitStatement(); !commit_stmt_st.ok()) {
    txn->RollbackStatement();
    return commit_stmt_st;
  }

  if (Status st = txn->ApplyMetaPut(
          KeyCodec::EncodeMetaTableKey(old_table_ptr->table_id),
          std::move(tbl_pb).value());
      !st.ok()) {
    return st;
  }

  txn->ddl_journal().RecordTableEpochMutation(
      old_table_ptr->table_id, /*schema_mutated=*/true,
      /*replica_mutated=*/false);

  return new_index;
}

Status CatalogStore::DropIndexInTxn(std::string_view schema,
                                    std::string_view index_name, bool if_exists,
                                    Transaction* txn) {
  if (txn == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "CatalogStore::DropIndexInTxn null Transaction");
  }

  const std::string_view norm_schema = NormalizeSchema(schema);
  auto [snap, committed] = VisibleAndCommittedSnapshots(txn);

  const auto idx_it = snap->index_loc_by_name.find(
      CatalogSchemaObjectView{norm_schema, index_name});
  if (idx_it == snap->index_loc_by_name.end()) {
    if (if_exists) {
      return Status::Ok();
    }
    return Status::Error(
        SqlState::UNDEFINED_OBJECT,
        "index \"" + std::string(norm_schema) + "." + std::string(index_name) +
            "\" does not exist");
  }

  const uint32_t tid = idx_it->second.table_id;
  const uint32_t iid = idx_it->second.index_id;
  if (Status st = CheckTableWriteCompatible(tid, *txn); !st.ok()) {
    return st;
  }
  const std::shared_ptr<const TableCatalogEntry> owner =
      snap->tables_by_id.at(tid);

  TableCatalogEntry updated = *owner;
  bool found = false;
  for (auto it = updated.indexes.begin(); it != updated.indexes.end(); ++it) {
    if (it->index_id == iid) {
      if (it->is_constraint) {
        return Status::Errorf(
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
            "cannot drop index \"{}\" because constraint \"{}\" on table "
            "\"{}\" requires it",
            it->index_name, it->index_name, owner->table_name);
      }
      updated.indexes.erase(it);
      found = true;
      break;
    }
  }
  if (!found) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "CatalogStore::DropIndexInTxn index missing on owner");
  }

  // Check whether any surviving foreign key (including self-FK) requires this
  // unique index to remain covering.
  if (const auto rfk_it = snap->referencing_fks_by_target_id.find(tid);
      rfk_it != snap->referencing_fks_by_target_id.end()) {
    for (const auto& ref : rfk_it->second) {
      if (!HasCoveringUniqueKey(updated, ref.fk.ref_col_ids)) {
        const auto& child_tbl = snap->tables_by_id.at(ref.child_table_id);
        return Status::Errorf(
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
            "cannot drop index \"{}\" because constraint \"{}\" on table "
            "\"{}\" depends on it",
            index_name, ref.fk.name, child_tbl->table_name);
      }
    }
  }

  auto tbl_pb = catalog_detail::SerializeTableProto(updated);
  if (!tbl_pb.ok()) {
    return tbl_pb.status();
  }

  // Enqueue deferred physical range drop if this index existed on disk in the
  // committed snapshot (using the committed physical `storage_id`).
  bool existed_committed = false;
  uint32_t committed_sid = 0;
  if (const auto cit = committed->tables_by_id.find(tid);
      cit != committed->tables_by_id.end() && cit->second != nullptr) {
    committed_sid = cit->second->effective_storage_id();
    for (const IndexCatalogEntry& cidx : cit->second->indexes) {
      if (cidx.index_id == iid) {
        existed_committed = true;
        break;
      }
    }
  }

  std::vector<std::pair<std::string, std::string>> deferred_ranges;
  if (existed_committed) {
    const std::string idx_prefix =
        KeyCodec::EncodeIndexPrefix(committed_sid, iid);
    auto upper = ComputePrefixUpper(idx_prefix, "CatalogStore::DropIndexInTxn");
    if (!upper.ok()) {
      return upper.status();
    }
    deferred_ranges.emplace_back(idx_prefix, std::move(upper).value());
  }

  if (Status st = txn->ApplyMetaPut(KeyCodec::EncodeMetaTableKey(tid),
                                    std::move(tbl_pb).value());
      !st.ok()) {
    return st;
  }

  txn->ddl_journal().RecordTableEpochMutation(
      tid, /*schema_mutated=*/true, /*replica_mutated=*/false);

  const uint32_t owner_sid = owner->effective_storage_id();
  txn->ddl_journal().RecordDroppedIndexDataPrefix(owner_sid, iid);
  if (committed_sid != 0 && committed_sid != owner_sid) {
    txn->ddl_journal().RecordDroppedIndexDataPrefix(committed_sid, iid);
  }
  if (!deferred_ranges.empty()) {
    txn->ddl_journal().RecordDeferredDrop(std::move(deferred_ranges));
  }
  return Status::Ok();
}

Status CatalogStore::StageTableMutationInTxn(
    Transaction* txn, std::shared_ptr<const TableCatalogEntry> updated,
    const TableOverlayMutationFlags& flags) {
  if (txn == nullptr || updated == nullptr || updated->table_id == 0) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CatalogStore::StageTableMutationInTxn called with invalid arguments");
  }

  auto [snap, committed] = VisibleAndCommittedSnapshots(txn);

  const uint32_t tid = updated->table_id;
  const auto cur_it = snap->tables_by_id.find(tid);
  if (cur_it == snap->tables_by_id.end() || !cur_it->second) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "relation \"" + updated->table_name + "\" does not exist");
  }
  if (Status st = CheckTableWriteCompatible(tid, *txn); !st.ok()) {
    return st;
  }
  const std::shared_ptr<const TableCatalogEntry> cur = cur_it->second;

  // 1. Validate table rename.
  const bool renamed = (cur->schema_name != updated->schema_name ||
                        cur->table_name != updated->table_name);
  if (renamed &&
      snap->RelationNameExists(updated->schema_name, updated->table_name)) {
    return Status::Error(
        SqlState::DUPLICATE_TABLE,
        "relation \"" + updated->table_name + "\" already exists");
  }

  // 2. Validate PK constraint name change.
  const std::string cur_pk_name = cur->EffectivePkName();
  const std::string new_pk_name = updated->EffectivePkName();
  if (!new_pk_name.empty() && new_pk_name != cur_pk_name) {
    if (new_pk_name == updated->table_name ||
        snap->RelationNameExists(updated->schema_name, new_pk_name)) {
      return Status::Error(SqlState::DUPLICATE_TABLE,
                           "relation \"" + new_pk_name + "\" already exists");
    }
  }

  // 3. Validate newly added or renamed index names.
  std::unordered_set<std::string> self_idx_names;
  for (const IndexCatalogEntry& old_idx : cur->indexes) {
    self_idx_names.insert(old_idx.schema_name + "\x1f" + old_idx.index_name);
  }
  std::unordered_set<std::string> seen_new_idx_names;
  for (const IndexCatalogEntry& idx : updated->indexes) {
    const std::string key = idx.schema_name + "\x1f" + idx.index_name;
    if (!seen_new_idx_names.insert(key).second) {
      return Status::Error(
          SqlState::DUPLICATE_TABLE,
          "relation \"" + idx.index_name + "\" already exists");
    }
    if (self_idx_names.contains(key)) {
      continue;
    }
    if (idx.index_name == updated->table_name ||
        (!new_pk_name.empty() && idx.index_name == new_pk_name) ||
        snap->RelationNameExists(idx.schema_name, idx.index_name)) {
      return Status::Error(
          SqlState::DUPLICATE_TABLE,
          "relation \"" + idx.index_name + "\" already exists");
    }
  }

  // 4. Mark transient `pending_*_commit_ts_stamp` flags directly on the staged
  //    entry so commit stamps exact `effective_commit_ts` and savepoints
  //    restore prior flags automatically via `TxnWriteBuffer`.
  TableCatalogEntry staged = *updated;
  if (flags.row_layout_rewritten) {
    staged.pending_min_compatible_read_ts_stamp = true;
  }

  if (!flags.newly_created_index_ids.empty()) {
    std::unordered_set<uint32_t> new_iids(flags.newly_created_index_ids.begin(),
                                          flags.newly_created_index_ids.end());
    for (IndexCatalogEntry& idx : staged.indexes) {
      if (new_iids.contains(idx.index_id)) {
        idx.pending_commit_ts_stamp = true;
      }
    }
  }
  if (!flags.newly_added_check_names.empty()) {
    std::unordered_set<std::string> new_chks(
        flags.newly_added_check_names.begin(),
        flags.newly_added_check_names.end());
    for (CheckConstraintDef& chk : staged.check_constraints) {
      if (new_chks.contains(chk.name)) {
        chk.pending_commit_ts_stamp = true;
      }
    }
  }
  if (!flags.newly_added_fk_ids.empty()) {
    std::unordered_set<uint32_t> new_fks(flags.newly_added_fk_ids.begin(),
                                         flags.newly_added_fk_ids.end());
    for (ForeignKeyConstraintDef& fk : staged.foreign_keys) {
      if (new_fks.contains(fk.fk_id)) {
        fk.pending_commit_ts_stamp = true;
      }
    }
  }
  if (!flags.newly_set_not_null_col_ids.empty()) {
    std::unordered_set<uint32_t> set_nn(
        flags.newly_set_not_null_col_ids.begin(),
        flags.newly_set_not_null_col_ids.end());
    for (ColumnDef& col : staged.columns) {
      if (set_nn.contains(col.col_id)) {
        col.pending_not_null_commit_ts_stamp = true;
      }
    }
  }
  if (!flags.dropped_not_null_col_ids.empty()) {
    std::unordered_set<uint32_t> drop_nn(flags.dropped_not_null_col_ids.begin(),
                                         flags.dropped_not_null_col_ids.end());
    for (ColumnDef& col : staged.columns) {
      if (drop_nn.contains(col.col_id)) {
        col.pending_not_null_commit_ts_stamp = false;
      }
    }
  }

  auto tbl_pb = catalog_detail::SerializeTableProto(staged);
  if (!tbl_pb.ok()) {
    return tbl_pb.status();
  }

  // Compute deferred drop ranges for any replaced/dropped committed indexes
  // under the committed physical `storage_id`.
  std::vector<std::pair<std::string, std::string>> deferred_ranges;
  uint32_t committed_sid = 0;
  if (!flags.replaced_or_dropped_index_ids.empty()) {
    std::unordered_set<uint32_t> committed_iids;
    if (const auto cit = committed->tables_by_id.find(tid);
        cit != committed->tables_by_id.end() && cit->second != nullptr) {
      committed_sid = cit->second->effective_storage_id();
      for (const IndexCatalogEntry& cidx : cit->second->indexes) {
        committed_iids.insert(cidx.index_id);
      }
    }
    for (uint32_t old_iid : flags.replaced_or_dropped_index_ids) {
      if (committed_iids.contains(old_iid)) {
        const std::string idx_prefix =
            KeyCodec::EncodeIndexPrefix(committed_sid, old_iid);
        auto upper = ComputePrefixUpper(
            idx_prefix, "CatalogStore::StageTableMutationInTxn");
        if (!upper.ok()) {
          return upper.status();
        }
        deferred_ranges.emplace_back(idx_prefix, std::move(upper).value());
      }
    }
  }

  if (Status st = txn->ApplyMetaPut(KeyCodec::EncodeMetaTableKey(tid),
                                    std::move(tbl_pb).value());
      !st.ok()) {
    return st;
  }

  const uint32_t cur_sid = cur->effective_storage_id();
  const uint32_t upd_sid = updated->effective_storage_id();
  for (uint32_t old_iid : flags.replaced_or_dropped_index_ids) {
    txn->ddl_journal().RecordDroppedIndexDataPrefix(cur_sid, old_iid);
    if (upd_sid != cur_sid) {
      txn->ddl_journal().RecordDroppedIndexDataPrefix(upd_sid, old_iid);
    }
    if (committed_sid != 0 && committed_sid != cur_sid &&
        committed_sid != upd_sid) {
      txn->ddl_journal().RecordDroppedIndexDataPrefix(committed_sid, old_iid);
    }
  }
  std::vector<uint64_t> retired_columnar_ids;
  for (uint64_t rid : flags.retired_columnar_replica_ids) {
    if (rid != 0) {
      retired_columnar_ids.push_back(rid);
    }
  }
  if (!deferred_ranges.empty() || !retired_columnar_ids.empty()) {
    txn->ddl_journal().RecordDeferredDrop(std::move(deferred_ranges),
                                          /*dropped_committed_table_id=*/0,
                                          std::move(retired_columnar_ids));
  }
  if (flags.clear_stats || flags.row_layout_rewritten) {
    txn->ddl_journal().RecordTableWriteEffect(tid, flags.clear_stats,
                                              flags.row_layout_rewritten);
  }

  // Classify this mutation so commit-time epoch bumping separates pure
  // columnar-replica metadata updates (`replica_only`, bumping ONLY
  // `replica_epoch`) from schema-level DDL (bumping `schema_epoch`, plus
  // `replica_epoch` whenever replica metadata also changed).
  const bool replica_changed =
      (cur->columnar_replica != updated->columnar_replica);
  txn->ddl_journal().RecordTableEpochMutation(
      tid, /*schema_mutated=*/!flags.replica_only,
      /*replica_mutated=*/flags.replica_only || replica_changed);

  const uint64_t old_replica_id =
      cur->columnar_replica.has_value() ? cur->columnar_replica->replica_id
                                        : 0u;
  const uint64_t new_replica_id =
      updated->columnar_replica.has_value()
          ? updated->columnar_replica->replica_id
          : 0u;
  if (old_replica_id != new_replica_id) {
    txn->ddl_journal().RecordColumnarReplicaOp(
        tid, new_replica_id, old_replica_id,
        flags.prebuilt_columnar_replica_activated);
  } else if (new_replica_id != 0 &&
             (flags.clear_stats || flags.row_layout_rewritten)) {
    // Metadata-only DDL (e.g., O(1) `ADD/DROP COLUMN`) preserves the live
    // replica without rotating `replica_id`, but records a table write effect
    // at `commit_ts`. Record a preserve op (`new == old`) so commit keeps
    // `ChangeStream` capture enabled for any same-txn DML and advances
    // `visible_ts` past `commit_ts` after `ReleaseOrHandoffLeader()`.
    txn->ddl_journal().RecordColumnarReplicaOp(
        tid, new_replica_id, old_replica_id,
        /*prebuilt_already_activated=*/false);
  }

  return Status::Ok();
}

Status CatalogStore::ClearTableStatsInTxn(uint32_t table_id, Transaction* txn) {
  if (txn == nullptr || table_id == 0) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CatalogStore::ClearTableStatsInTxn called with invalid arguments");
  }
  txn->ddl_journal().RecordTableWriteEffect(table_id, /*clear_stats=*/true,
                                            /*mark_rewritten=*/false);
  return Status::Ok();
}

Result<uint32_t> CatalogStore::CreateExtendedStatInTxn(
    const CreateExtendedStatRequest& req, Transaction* txn) {
  if (txn == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CatalogStore::CreateExtendedStatInTxn null Transaction");
  }
  if (req.stat_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "statistics object name cannot be empty");
  }
  if (req.col_ids.size() < 2 || req.col_ids.size() > 8) {
    return Status::Error(
        SqlState::INVALID_TABLE_DEFINITION,
        "extended statistics require between 2 and 8 distinct columns");
  }

  const std::string_view norm_schema = NormalizeSchema(req.schema_name);
  if (norm_schema == kPgCatalogSchema || IsReservedSchemaName(norm_schema)) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot create statistics in system schema \"" +
            std::string(norm_schema) + "\"");
  }

  auto snap = VisibleSnapshot(txn);
  if (!snap->schema_id_by_name.contains(norm_schema)) {
    return Status::Error(
        SqlState::INVALID_SCHEMA_NAME,
        "schema \"" + std::string(norm_schema) + "\" does not exist");
  }

  if (const auto ex_it = snap->ext_stat_loc_by_name.find(
          CatalogSchemaObjectView{norm_schema, req.stat_name});
      ex_it != snap->ext_stat_loc_by_name.end()) {
    if (req.if_not_exists) {
      return ex_it->second.stat_id;
    }
    return Status::Error(
        SqlState::DUPLICATE_OBJECT,
        "statistics object \"" + req.stat_name + "\" already exists");
  }

  const auto tbl_it = snap->tables_by_id.find(req.table_id);
  if (tbl_it == snap->tables_by_id.end() || !tbl_it->second) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "table with id " + std::to_string(req.table_id) + " does not exist");
  }
  if (Status st = CheckTableWriteCompatible(req.table_id, *txn); !st.ok()) {
    return st;
  }
  const std::shared_ptr<const TableCatalogEntry> cur_tbl = tbl_it->second;

  std::vector<uint32_t> sorted_cids = req.col_ids;
  DeduplicateAndSort(sorted_cids);
  if (sorted_cids.size() != req.col_ids.size()) {
    return Status::Error(
        SqlState::DUPLICATE_COLUMN,
        "duplicate column name in statistics definition");
  }
  for (uint32_t cid : sorted_cids) {
    const auto idx = cur_tbl->FindColumnIndexById(cid);
    if (!idx.has_value() || IsHiddenRowIdColumn(*cur_tbl, *idx)) {
      return Status::Error(SqlState::UNDEFINED_COLUMN,
                           "column referenced by statistics does not exist");
    }
  }

  auto sid_res = seq_mgr_->AllocateStatId();
  if (!sid_res.ok()) {
    return sid_res.status();
  }
  const uint32_t assigned_stat_id = sid_res.value();

  ExtendedStatDef def;
  def.stat_id = assigned_stat_id;
  def.schema_name = std::string(norm_schema);
  def.stat_name = req.stat_name;
  def.col_ids = std::move(sorted_cids);
  def.kinds = req.kinds;

  TableCatalogEntry updated = *cur_tbl;
  updated.extended_stats.push_back(std::move(def));

  auto tbl_pb = catalog_detail::SerializeTableProto(updated);
  if (!tbl_pb.ok()) {
    return tbl_pb.status();
  }
  if (Status st = txn->ApplyMetaPut(KeyCodec::EncodeMetaTableKey(updated.table_id),
                                    std::move(tbl_pb).value());
      !st.ok()) {
    return st;
  }

  txn->ddl_journal().RecordTableEpochMutation(
      updated.table_id, /*schema_mutated=*/true, /*replica_mutated=*/false);

  return assigned_stat_id;
}

Status CatalogStore::DropExtendedStatInTxn(std::string_view schema_name,
                                           std::string_view stat_name,
                                           bool if_exists, Transaction* txn) {
  if (txn == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CatalogStore::DropExtendedStatInTxn null Transaction");
  }

  const std::string_view norm_schema = NormalizeSchema(schema_name);
  auto snap = VisibleSnapshot(txn);

  const auto ex_it = snap->ext_stat_loc_by_name.find(
      CatalogSchemaObjectView{norm_schema, stat_name});
  if (ex_it == snap->ext_stat_loc_by_name.end()) {
    if (if_exists) {
      return Status::Ok();
    }
    return Status::Error(
        SqlState::UNDEFINED_OBJECT,
        "statistics object \"" + std::string(stat_name) + "\" does not exist");
  }

  const uint32_t tid = ex_it->second.table_id;
  const uint32_t stat_id = ex_it->second.stat_id;
  if (Status st = CheckTableWriteCompatible(tid, *txn); !st.ok()) {
    return st;
  }
  const auto& cur_tbl = snap->tables_by_id.at(tid);

  TableCatalogEntry updated = *cur_tbl;
  std::erase_if(updated.extended_stats, [&](const ExtendedStatDef& def) {
    return def.stat_id == stat_id;
  });

  auto tbl_pb = catalog_detail::SerializeTableProto(updated);
  if (!tbl_pb.ok()) {
    return tbl_pb.status();
  }
  if (Status st = txn->ApplyMetaPut(KeyCodec::EncodeMetaTableKey(tid),
                                    std::move(tbl_pb).value());
      !st.ok()) {
    return st;
  }
  txn->ddl_journal().RecordTableEpochMutation(
      tid, /*schema_mutated=*/true, /*replica_mutated=*/false);
  return Status::Ok();
}

// =============================================================================
// Transactional Sequence DDL Staging
// =============================================================================

Result<SequenceCatalogEntry> CatalogStore::CreateSequenceInTxn(
    const CreateSequenceRequest& req, Transaction* txn) {
  if (txn == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "CatalogStore::CreateSequenceInTxn null Transaction");
  }

  SequenceCatalogEntry new_entry;
  if (Status st =
          SequenceManager::BuildValidatedSequenceEntry(req, &new_entry);
      !st.ok()) {
    return st;
  }

  auto snap = VisibleSnapshot(txn);
  if (!snap->schema_id_by_name.contains(new_entry.schema_name)) {
    return Status::Error(
        SqlState::INVALID_SCHEMA_NAME,
        "schema \"" + new_entry.schema_name + "\" does not exist");
  }

  if (const auto seq_it = snap->seq_id_by_name.find(
          CatalogSchemaObjectView{new_entry.schema_name, new_entry.seq_name});
      seq_it != snap->seq_id_by_name.end()) {
    if (req.if_not_exists) {
      return snap->sequences_by_id.at(seq_it->second);
    }
    return Status::Error(
        SqlState::DUPLICATE_TABLE,
        "relation \"" + new_entry.seq_name + "\" already exists");
  }

  if (snap->RelationNameExists(new_entry.schema_name, new_entry.seq_name)) {
    return Status::Error(
        SqlState::DUPLICATE_TABLE,
        "relation \"" + new_entry.seq_name + "\" already exists");
  }

  if (!req.owned_by_table.empty()) {
    const std::string_view own_schema =
        !req.owned_by_schema.empty()
            ? std::string_view(req.owned_by_schema)
            : std::string_view(new_entry.schema_name);
    if (own_schema != new_entry.schema_name) {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "sequence must have same owner schema as table it is linked to");
    }
    const auto own_tbl_it = snap->table_id_by_name.find(
        CatalogSchemaObjectView{own_schema, req.owned_by_table});
    if (own_tbl_it == snap->table_id_by_name.end()) {
      return Status::Error(
          SqlState::UNDEFINED_TABLE,
          "relation \"" + req.owned_by_table + "\" does not exist");
    }
    const auto& own_tbl = snap->tables_by_id.at(own_tbl_it->second);
    const auto cidx = !req.owned_by_col.empty()
                          ? own_tbl->FindColumnIndex(req.owned_by_col)
                          : std::nullopt;
    if (!cidx.has_value() || IsHiddenRowIdColumn(*own_tbl, *cidx)) {
      return Status::Error(
          SqlState::UNDEFINED_COLUMN,
          "column \"" + req.owned_by_col + "\" of relation \"" +
              own_tbl->table_name + "\" does not exist");
    }
    new_entry.owned_by_table_id = own_tbl->table_id;
    new_entry.owned_by_col_id = own_tbl->columns[*cidx].col_id;
  }

  auto sid_res = seq_mgr_->AllocateSeqId();
  if (!sid_res.ok()) {
    return sid_res.status();
  }
  new_entry.seq_id = sid_res.value();

  auto seq_pb = catalog_detail::SerializeSequenceProto(new_entry);
  if (!seq_pb.ok()) {
    return seq_pb.status();
  }

  if (Status st = txn->ApplyMetaPut(
          KeyCodec::EncodeMetaSequenceKey(new_entry.seq_id),
          std::move(seq_pb).value());
      !st.ok()) {
    return st;
  }

  txn->ddl_journal().RecordSeqRuntime(new_entry.seq_id, new_entry.start_value,
                                      /*is_called=*/false, /*is_reset=*/false);
  return new_entry;
}

Status CatalogStore::AlterSequenceInTxn(const AlterSequenceRequest& req,
                                        Transaction* txn) {
  if (txn == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "CatalogStore::AlterSequenceInTxn null Transaction");
  }

  const std::string_view norm_schema = NormalizeSchema(req.schema_name);
  auto snap = VisibleSnapshot(txn);
  auto committed = CommittedSnapshot();

  const auto seq_it = snap->seq_id_by_name.find(
      CatalogSchemaObjectView{norm_schema, req.seq_name});
  if (seq_it == snap->seq_id_by_name.end()) {
    if (snap->table_id_by_name.contains(
            CatalogSchemaObjectView{norm_schema, req.seq_name}) ||
        snap->view_id_by_name.contains(
            CatalogSchemaObjectView{norm_schema, req.seq_name})) {
      return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                           "\"" + req.seq_name + "\" is not a sequence");
    }
    if (req.if_exists) {
      return Status::Ok();
    }
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "sequence \"" + req.seq_name + "\" does not exist");
  }

  const SequenceCatalogEntry& base = snap->sequences_by_id.at(seq_it->second);
  const auto [cur_val, cur_called] =
      seq_mgr_->InspectSequenceRuntime(base.seq_id, base, txn);

  SequenceCatalogEntry validated;
  int64_t new_val = cur_val;
  bool new_is_called = cur_called;
  if (Status st = SequenceManager::ApplyAlterSequenceOptions(
          base, req, cur_val, cur_called, &validated, &new_val, &new_is_called);
      !st.ok()) {
    return st;
  }

  if (req.has_owned_by) {
    if (IsIdentitySequence(*snap, base)) {
      return Status::Error(
          SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
          "cannot change ownership of identity sequence");
    }
    if (req.owned_by_none) {
      validated.owned_by_table_id = 0;
      validated.owned_by_col_id = 0;
    } else if (!req.owned_by_table.empty()) {
      const std::string_view own_schema =
          !req.owned_by_schema.empty()
              ? std::string_view(req.owned_by_schema)
              : std::string_view(validated.schema_name);
      if (own_schema != validated.schema_name) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "sequence must have same owner schema as table it is linked to");
      }
      const auto own_tbl_it = snap->table_id_by_name.find(
          CatalogSchemaObjectView{own_schema, req.owned_by_table});
      if (own_tbl_it == snap->table_id_by_name.end()) {
        return Status::Error(
            SqlState::UNDEFINED_TABLE,
            "relation \"" + req.owned_by_table + "\" does not exist");
      }
      const auto& own_tbl = snap->tables_by_id.at(own_tbl_it->second);
      const auto cidx = !req.owned_by_col.empty()
                            ? own_tbl->FindColumnIndex(req.owned_by_col)
                            : std::nullopt;
      if (!cidx.has_value() || IsHiddenRowIdColumn(*own_tbl, *cidx)) {
        return Status::Error(
            SqlState::UNDEFINED_COLUMN,
            "column \"" + req.owned_by_col + "\" of relation \"" +
                own_tbl->table_name + "\" does not exist");
      }
      validated.owned_by_table_id = own_tbl->table_id;
      validated.owned_by_col_id = own_tbl->columns[*cidx].col_id;
    }
  }

  auto seq_pb = catalog_detail::SerializeSequenceProto(validated);
  if (!seq_pb.ok()) {
    return seq_pb.status();
  }

  if (Status st = txn->ApplyMetaPut(
          KeyCodec::EncodeMetaSequenceKey(validated.seq_id),
          std::move(seq_pb).value());
      !st.ok()) {
    return st;
  }

  const bool existed_committed =
      committed->sequences_by_id.contains(validated.seq_id);
  const auto existing_rt =
      txn->ddl_journal().FindLatestSeqRuntime(validated.seq_id);
  if (req.has_restart || !existed_committed ||
      (existing_rt.has_value() &&
       !existing_rt->altered_committed_without_restart)) {
    txn->ddl_journal().RecordSeqRuntime(
        validated.seq_id, new_val, new_is_called, /*is_reset=*/req.has_restart,
        /*altered_committed_without_restart=*/false);
  } else {
    // Committed sequence altered WITHOUT `RESTART`: record marker so commit
    // re-validates live `slot->rt.cur_val` under `slot->mu` and flushes
    // `seq_val` if direction flipped or HWM fell out of bounds.
    txn->ddl_journal().RecordSeqRuntime(
        validated.seq_id, cur_val, cur_called, /*is_reset=*/false,
        /*altered_committed_without_restart=*/true);
  }

  return Status::Ok();
}

Status CatalogStore::DropSequenceInTxn(std::string_view schema,
                                       std::string_view seq_name,
                                       bool if_exists, Transaction* txn) {
  if (txn == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "CatalogStore::DropSequenceInTxn null Transaction");
  }

  const std::string_view norm_schema = NormalizeSchema(schema);
  auto snap = VisibleSnapshot(txn);

  const auto seq_it = snap->seq_id_by_name.find(
      CatalogSchemaObjectView{norm_schema, seq_name});
  if (seq_it == snap->seq_id_by_name.end()) {
    if (snap->table_id_by_name.contains(
            CatalogSchemaObjectView{norm_schema, seq_name}) ||
        snap->view_id_by_name.contains(
            CatalogSchemaObjectView{norm_schema, seq_name})) {
      return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                           "\"" + std::string(seq_name) +
                               "\" is not a sequence");
    }
    if (if_exists) {
      return Status::Ok();
    }
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "sequence \"" + std::string(seq_name) + "\" does not exist");
  }

  const SequenceCatalogEntry& target = snap->sequences_by_id.at(seq_it->second);
  if (target.owned_by_table_id != 0) {
    if (const auto own_it = snap->tables_by_id.find(target.owned_by_table_id);
        own_it != snap->tables_by_id.end() && own_it->second != nullptr) {
      return Status::Errorf(
          SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
          "cannot drop sequence \"{}\" because table \"{}\" depends on it",
          target.seq_name, own_it->second->table_name);
    }
  }

  return txn->ApplyMetaDelete(KeyCodec::EncodeMetaSequenceKey(target.seq_id));
}

Status CatalogStore::DropOwnedSequenceInTxn(uint32_t seq_id, Transaction* txn) {
  if (txn == nullptr || seq_id == 0) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CatalogStore::DropOwnedSequenceInTxn invalid arguments");
  }

  auto snap = VisibleSnapshot(txn);
  if (!snap->sequences_by_id.contains(seq_id)) {
    return Status::Ok();
  }
  return txn->ApplyMetaDelete(KeyCodec::EncodeMetaSequenceKey(seq_id));
}

// =============================================================================
// Transactional Schema, View & Composite Type DDL Staging
// =============================================================================

Result<SchemaCatalogEntry> CatalogStore::CreateSchemaInTxn(
    std::string_view schema_name, bool if_not_exists, Transaction* txn) {
  if (txn == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "CatalogStore::CreateSchemaInTxn null Transaction");
  }
  if (schema_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "schema name cannot be empty");
  }
  if (IsReservedSchemaName(schema_name)) {
    return Status::Error(
        SqlState::RESERVED_NAME,
        "unacceptable schema name \"" + std::string(schema_name) +
            "\": The prefix \"pg_\" is reserved for system schemas.");
  }

  auto snap = VisibleSnapshot(txn);
  if (const auto it = snap->schema_id_by_name.find(schema_name);
      it != snap->schema_id_by_name.end()) {
    if (if_not_exists) {
      return snap->schemas_by_id.at(it->second);
    }
    return Status::Error(
        SqlState::DUPLICATE_SCHEMA,
        "schema \"" + std::string(schema_name) + "\" already exists");
  }

  auto sid_res = seq_mgr_->AllocateSchemaId();
  if (!sid_res.ok()) {
    return sid_res.status();
  }
  SchemaCatalogEntry entry{sid_res.value(), std::string(schema_name)};

  auto sch_pb = catalog_detail::SerializeSchemaProto(entry);
  if (!sch_pb.ok()) {
    return sch_pb.status();
  }
  if (Status st = txn->ApplyMetaPut(
          KeyCodec::EncodeMetaSchemaKey(entry.schema_id),
          std::move(sch_pb).value());
      !st.ok()) {
    return st;
  }

  return entry;
}

Status CatalogStore::DropSchemaInTxn(std::string_view schema_name,
                                     bool if_exists, Transaction* txn) {
  if (txn == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "CatalogStore::DropSchemaInTxn null Transaction");
  }
  if (schema_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "schema name cannot be empty");
  }
  if (schema_name == kPgCatalogSchema || IsReservedSchemaName(schema_name)) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot drop system schema \"" + std::string(schema_name) + "\"");
  }

  auto snap = VisibleSnapshot(txn);
  const auto it = snap->schema_id_by_name.find(schema_name);
  if (it == snap->schema_id_by_name.end()) {
    if (if_exists) {
      return Status::Ok();
    }
    return Status::Error(
        SqlState::INVALID_SCHEMA_NAME,
        "schema \"" + std::string(schema_name) + "\" does not exist");
  }
  const uint32_t target_sid = it->second;

  // Reject dropping a non-empty schema (`CASCADE` callers drop contained
  // objects first).
  for (const auto& [tid, tbl] : snap->tables_by_id) {
    (void)tid;
    if (!tbl) {
      continue;
    }
    if (tbl->schema_name == schema_name) {
      return Status::Errorf(
          SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
          "cannot drop schema \"{}\" because table \"{}\" depends on it",
          schema_name, tbl->table_name);
    }
    for (const ExtendedStatDef& ext : tbl->extended_stats) {
      if (ext.schema_name == schema_name) {
        return Status::Errorf(
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
            "cannot drop schema \"{}\" because statistics object \"{}\" "
            "depends on it",
            schema_name, ext.stat_name);
      }
    }
  }
  for (const auto& [vid, view] : snap->views_by_id) {
    (void)vid;
    if (view != nullptr && view->schema_name == schema_name) {
      return Status::Errorf(
          SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
          "cannot drop schema \"{}\" because view \"{}\" depends on it",
          schema_name, view->view_name);
    }
  }
  for (const auto& [sid, seq] : snap->sequences_by_id) {
    (void)sid;
    if (seq.schema_name == schema_name) {
      return Status::Errorf(
          SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
          "cannot drop schema \"{}\" because sequence \"{}\" depends on it",
          schema_name, seq.seq_name);
    }
  }
  for (const auto& [typid, ct] : snap->types_by_id) {
    (void)typid;
    if (ct != nullptr && ct->schema_name == schema_name) {
      return Status::Errorf(
          SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
          "cannot drop schema \"{}\" because type \"{}\" depends on it",
          schema_name, ct->type_name);
    }
  }

  return txn->ApplyMetaDelete(KeyCodec::EncodeMetaSchemaKey(target_sid));
}

Status CatalogStore::RenameSchemaInTxn(std::string_view old_name,
                                       std::string_view new_name,
                                       Transaction* txn) {
  if (txn == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "CatalogStore::RenameSchemaInTxn null Transaction");
  }
  if (old_name.empty() || new_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "schema name cannot be empty");
  }
  if (old_name == kPgCatalogSchema || IsReservedSchemaName(old_name)) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot rename system schema \"" + std::string(old_name) + "\"");
  }
  if (IsReservedSchemaName(new_name)) {
    return Status::Error(
        SqlState::RESERVED_NAME,
        "unacceptable schema name \"" + std::string(new_name) +
            "\": The prefix \"pg_\" is reserved for system schemas.");
  }

  auto snap = VisibleSnapshot(txn);
  const auto src_it = snap->schema_id_by_name.find(old_name);
  if (src_it == snap->schema_id_by_name.end()) {
    return Status::Error(
        SqlState::INVALID_SCHEMA_NAME,
        "schema \"" + std::string(old_name) + "\" does not exist");
  }
  if (snap->schema_id_by_name.contains(new_name)) {
    return Status::Error(
        SqlState::DUPLICATE_SCHEMA,
        "schema \"" + std::string(new_name) + "\" already exists");
  }

  std::unordered_set<uint32_t> old_table_ids;
  std::unordered_set<uint32_t> old_view_ids;
  std::unordered_set<uint32_t> old_type_ids;

  for (const auto& [tid, tbl] : snap->tables_by_id) {
    if (tbl != nullptr && tbl->schema_name == old_name) {
      old_table_ids.insert(tid);
    }
  }
  for (const auto& [vid, view] : snap->views_by_id) {
    if (view != nullptr && view->schema_name == old_name) {
      old_view_ids.insert(vid);
    }
  }
  for (const auto& [typid, ct] : snap->types_by_id) {
    if (ct != nullptr && ct->schema_name == old_name) {
      old_type_ids.insert(typid);
    }
  }

  // Reject renaming `old_name` while any surviving view depends on a table,
  // view, or composite type in `old_name`.
  for (const auto& [vid, view] : snap->views_by_id) {
    (void)vid;
    if (!view) {
      continue;
    }
    for (uint32_t dep_tid : view->dep_table_ids) {
      if (old_table_ids.contains(dep_tid)) {
        return Status::Errorf(
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
            "cannot rename schema \"{}\" because view \"{}.{}\" depends on "
            "objects in it",
            old_name, view->schema_name, view->view_name);
      }
    }
    for (uint32_t dep_vid : view->dep_view_ids) {
      if (old_view_ids.contains(dep_vid)) {
        return Status::Errorf(
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
            "cannot rename schema \"{}\" because view \"{}.{}\" depends on "
            "objects in it",
            old_name, view->schema_name, view->view_name);
      }
    }
    for (uint32_t dep_typid : view->dep_type_ids) {
      if (old_type_ids.contains(dep_typid)) {
        return Status::Errorf(
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
            "cannot rename schema \"{}\" because view \"{}.{}\" depends on "
            "objects in it",
            old_name, view->schema_name, view->view_name);
      }
    }
    if (!old_type_ids.empty()) {
      for (const ViewColumnDef& vc : view->columns) {
        for (uint32_t old_tid : old_type_ids) {
          if (LogicalTypeReferencesOid(vc.type, old_tid)) {
            return Status::Errorf(
                SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                "cannot rename schema \"{}\" because view \"{}.{}\" depends on "
                "objects in it",
                old_name, view->schema_name, view->view_name);
          }
        }
      }
    }
  }

  // Map `(owned_by_table_id, owned_by_col_id) -> (seq_id, seq_name)` so
  // `SERIAL` column defaults (`nextval('<old_schema>.<seq>')`) and
  // `default_seq_refs` update cleanly on moved tables.
  std::map<std::pair<uint32_t, uint32_t>, std::pair<uint32_t, std::string>>
      owned_seq_by_col;
  std::vector<SequenceCatalogEntry> moved_seqs;
  for (const auto& [sid, seq] : snap->sequences_by_id) {
    (void)sid;
    if (seq.schema_name == old_name) {
      SequenceCatalogEntry updated = seq;
      updated.schema_name = std::string(new_name);
      if (updated.owned_by_table_id != 0) {
        owned_seq_by_col[{updated.owned_by_table_id, updated.owned_by_col_id}] =
            {updated.seq_id, updated.seq_name};
      }
      moved_seqs.push_back(std::move(updated));
    }
  }

  // 1. Update schema entry.
  SchemaCatalogEntry renamed_sch = snap->schemas_by_id.at(src_it->second);
  renamed_sch.schema_name = std::string(new_name);
  auto sch_pb = catalog_detail::SerializeSchemaProto(renamed_sch);
  if (!sch_pb.ok()) {
    return sch_pb.status();
  }
  if (Status st = txn->ApplyMetaPut(
          KeyCodec::EncodeMetaSchemaKey(renamed_sch.schema_id),
          std::move(sch_pb).value());
      !st.ok()) {
    return st;
  }

  // 2. Update tables in `old_name` AND any tables in other schemas owning
  //    cross-schema `ExtendedStatDef`s in `old_name`.
  for (const auto& [tid, tbl] : snap->tables_by_id) {
    if (!tbl) {
      continue;
    }
    bool modified = false;
    TableCatalogEntry updated = *tbl;
    if (updated.schema_name == old_name) {
      updated.schema_name = std::string(new_name);
      for (IndexCatalogEntry& idx : updated.indexes) {
        idx.schema_name = std::string(new_name);
      }
      for (ColumnDef& col : updated.columns) {
        if (col.identity == IdentityKind::NONE &&
            col.default_expr_sql.has_value()) {
          if (const auto sit = owned_seq_by_col.find({tid, col.col_id});
              sit != owned_seq_by_col.end()) {
            const std::string qualified_seq =
                QuoteSqlIdent(new_name) + "." + QuoteSqlIdent(sit->second.second);
            col.default_expr_sql =
                "nextval('" + EscapeSqlSingleQuotes(qualified_seq) + "')";
            for (DefaultSequenceRef& ref : col.default_seq_refs) {
              if (ref.seq_id == sit->second.first) {
                ref.schema_name = std::string(new_name);
              }
            }
          }
        }
      }
      modified = true;
    }

    for (ExtendedStatDef& ext : updated.extended_stats) {
      if (ext.schema_name == old_name) {
        ext.schema_name = std::string(new_name);
        modified = true;
      }
    }

    if (modified) {
      auto tpb = catalog_detail::SerializeTableProto(updated);
      if (!tpb.ok()) {
        return tpb.status();
      }
      if (Status st = txn->ApplyMetaPut(KeyCodec::EncodeMetaTableKey(tid),
                                        std::move(tpb).value());
          !st.ok()) {
        return st;
      }
      txn->ddl_journal().RecordTableEpochMutation(
          tid, /*schema_mutated=*/true, /*replica_mutated=*/false);
    }
  }

  // 3. Update moved sequences.
  for (const SequenceCatalogEntry& seq : moved_seqs) {
    auto spb = catalog_detail::SerializeSequenceProto(seq);
    if (!spb.ok()) {
      return spb.status();
    }
    if (Status st = txn->ApplyMetaPut(
            KeyCodec::EncodeMetaSequenceKey(seq.seq_id),
            std::move(spb).value());
        !st.ok()) {
      return st;
    }
  }

  // 4. Update moved views.
  for (const auto& [vid, view] : snap->views_by_id) {
    if (view != nullptr && view->schema_name == old_name) {
      ViewCatalogEntry updated = *view;
      updated.schema_name = std::string(new_name);
      auto vpb = catalog_detail::SerializeViewProto(updated);
      if (!vpb.ok()) {
        return vpb.status();
      }
      if (Status st = txn->ApplyMetaPut(KeyCodec::EncodeMetaViewKey(vid),
                                        std::move(vpb).value());
          !st.ok()) {
        return st;
      }
    }
  }

  // 5. Update moved composite types.
  for (const auto& [typid, ct] : snap->types_by_id) {
    if (ct != nullptr && ct->schema_name == old_name) {
      CompositeTypeEntry updated = *ct;
      updated.schema_name = std::string(new_name);
      auto cpb = catalog_detail::SerializeCompositeTypeProto(updated);
      if (!cpb.ok()) {
        return cpb.status();
      }
      if (Status st = txn->ApplyMetaPut(KeyCodec::EncodeMetaTypeKey(typid),
                                        std::move(cpb).value());
          !st.ok()) {
        return st;
      }
    }
  }

  return Status::Ok();
}

Result<std::shared_ptr<const ViewCatalogEntry>> CatalogStore::CreateViewInTxn(
    const CreateViewRequest& req, Transaction* txn) {
  if (txn == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "CatalogStore::CreateViewInTxn null Transaction");
  }
  if (Status st = ValidateCreateViewRequest(req); !st.ok()) {
    return st;
  }

  const std::string_view norm_schema = NormalizeSchema(req.schema_name);
  if (norm_schema == kPgCatalogSchema || IsReservedSchemaName(norm_schema)) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot create view in system schema \"" + std::string(norm_schema) +
            "\"");
  }

  auto snap = VisibleSnapshot(txn);
  if (!snap->schema_id_by_name.contains(norm_schema)) {
    return Status::Error(
        SqlState::INVALID_SCHEMA_NAME,
        "schema \"" + std::string(norm_schema) + "\" does not exist");
  }

  std::shared_ptr<const ViewCatalogEntry> existing_view;
  if (const auto vit = snap->view_id_by_name.find(
          CatalogSchemaObjectView{norm_schema, req.view_name});
      vit != snap->view_id_by_name.end()) {
    existing_view = snap->views_by_id.at(vit->second);
  }

  uint32_t target_view_id = 0;
  bool is_replacing = false;

  if (existing_view != nullptr) {
    if (!req.or_replace) {
      return Status::Error(
          SqlState::DUPLICATE_TABLE,
          "relation \"" + req.view_name + "\" already exists");
    }

    if (req.columns.size() < existing_view->columns.size()) {
      return Status::Error(SqlState::INVALID_TABLE_DEFINITION,
                           "cannot drop columns from view");
    }
    for (size_t i = 0; i < existing_view->columns.size(); ++i) {
      const ViewColumnDef& old_col = existing_view->columns[i];
      const ViewColumnDef& new_col = req.columns[i];
      if (old_col.name != new_col.name) {
        return Status::Errorf(
            SqlState::INVALID_TABLE_DEFINITION,
            "cannot change name of view column \"{}\" to \"{}\"", old_col.name,
            new_col.name);
      }
      if (old_col.type != new_col.type) {
        return Status::Errorf(
            SqlState::INVALID_TABLE_DEFINITION,
            "cannot change data type of view column \"{}\" from {} to {}",
            old_col.name, old_col.type.Name(), new_col.type.Name());
      }
    }

    // Cycle detection DFS over `dep_view_ids`.
    std::unordered_set<uint32_t> visited;
    std::vector<uint32_t> stack(req.dep_view_ids.begin(),
                                req.dep_view_ids.end());
    while (!stack.empty()) {
      const uint32_t cur_vid = stack.back();
      stack.pop_back();
      if (cur_vid == existing_view->view_id) {
        return Status::Error(
            SqlState::INVALID_TABLE_DEFINITION,
            "infinite recursion detected in rules for relation \"" +
                req.view_name + "\"");
      }
      if (!visited.insert(cur_vid).second) {
        continue;
      }
      if (const auto dep_it = snap->views_by_id.find(cur_vid);
          dep_it != snap->views_by_id.end() && dep_it->second != nullptr) {
        for (uint32_t next_vid : dep_it->second->dep_view_ids) {
          stack.push_back(next_vid);
        }
      }
    }

    target_view_id = existing_view->view_id;
    is_replacing = true;
  } else if (snap->RelationNameExists(norm_schema, req.view_name)) {
    if (req.or_replace) {
      return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                           "\"" + req.view_name + "\" is not a view");
    }
    return Status::Error(
        SqlState::DUPLICATE_TABLE,
        "relation \"" + req.view_name + "\" already exists");
  }

  if (!is_replacing) {
    auto vid_res = seq_mgr_->AllocateViewId();
    if (!vid_res.ok()) {
      return vid_res.status();
    }
    target_view_id = vid_res.value();
  }

  ViewCatalogEntry entry;
  entry.view_id = target_view_id;
  entry.schema_name = std::string(norm_schema);
  entry.view_name = req.view_name;
  entry.query_sql = req.query_sql;
  entry.columns = req.columns;
  entry.created_search_path = req.created_search_path;
  entry.dep_table_ids = req.dep_table_ids;
  entry.dep_view_ids = req.dep_view_ids;
  entry.dep_table_cols = req.dep_table_cols;
  entry.dep_type_ids = req.dep_type_ids;
  DeduplicateAndSort(entry.dep_table_ids);
  DeduplicateAndSort(entry.dep_view_ids);
  DeduplicateAndSort(entry.dep_table_cols);
  DeduplicateAndSort(entry.dep_type_ids);

  auto view_pb = catalog_detail::SerializeViewProto(entry);
  if (!view_pb.ok()) {
    return view_pb.status();
  }
  if (Status st = txn->ApplyMetaPut(KeyCodec::EncodeMetaViewKey(entry.view_id),
                                    std::move(view_pb).value());
      !st.ok()) {
    return st;
  }

  return std::make_shared<const ViewCatalogEntry>(std::move(entry));
}

Status CatalogStore::DropViewInTxn(std::string_view schema,
                                   std::string_view name, bool if_exists,
                                   Transaction* txn) {
  if (txn == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "CatalogStore::DropViewInTxn null Transaction");
  }

  const std::string_view norm_schema = NormalizeSchema(schema);
  auto snap = VisibleSnapshot(txn);

  const auto vit =
      snap->view_id_by_name.find(CatalogSchemaObjectView{norm_schema, name});
  if (vit == snap->view_id_by_name.end()) {
    if (snap->table_id_by_name.contains(
            CatalogSchemaObjectView{norm_schema, name}) ||
        snap->seq_id_by_name.contains(
            CatalogSchemaObjectView{norm_schema, name})) {
      return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                           "\"" + std::string(name) + "\" is not a view");
    }
    if (if_exists) {
      return Status::Ok();
    }
    return Status::Error(SqlState::UNDEFINED_TABLE,
                         "view \"" + std::string(name) + "\" does not exist");
  }

  const std::shared_ptr<const ViewCatalogEntry> target =
      snap->views_by_id.at(vit->second);

  for (const auto& [other_vid, other] : snap->views_by_id) {
    if (other == nullptr || other_vid == target->view_id) {
      continue;
    }
    if (std::find(other->dep_view_ids.begin(), other->dep_view_ids.end(),
                  target->view_id) != other->dep_view_ids.end()) {
      return Status::Errorf(
          SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
          "cannot drop view \"{}\" because view \"{}\" depends on it",
          target->view_name, other->view_name);
    }
  }

  return txn->ApplyMetaDelete(KeyCodec::EncodeMetaViewKey(target->view_id));
}

Status CatalogStore::RenameViewInTxn(std::string_view schema,
                                     std::string_view old_name,
                                     std::string_view new_name,
                                     Transaction* txn) {
  if (txn == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "CatalogStore::RenameViewInTxn null Transaction");
  }
  if (old_name.empty() || new_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "view name cannot be empty");
  }

  const std::string_view norm_schema = NormalizeSchema(schema);
  auto snap = VisibleSnapshot(txn);

  const auto vit = snap->view_id_by_name.find(
      CatalogSchemaObjectView{norm_schema, old_name});
  if (vit == snap->view_id_by_name.end()) {
    if (snap->table_id_by_name.contains(
            CatalogSchemaObjectView{norm_schema, old_name}) ||
        snap->seq_id_by_name.contains(
            CatalogSchemaObjectView{norm_schema, old_name})) {
      return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                           "\"" + std::string(old_name) + "\" is not a view");
    }
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "view \"" + std::string(old_name) + "\" does not exist");
  }

  const std::shared_ptr<const ViewCatalogEntry> target =
      snap->views_by_id.at(vit->second);
  if (old_name == new_name) {
    return Status::Ok();
  }

  for (const auto& [other_vid, other] : snap->views_by_id) {
    if (other == nullptr || other_vid == target->view_id) {
      continue;
    }
    if (std::find(other->dep_view_ids.begin(), other->dep_view_ids.end(),
                  target->view_id) != other->dep_view_ids.end()) {
      return Status::Errorf(
          SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
          "cannot rename view \"{}\" because view \"{}\" depends on it",
          target->view_name, other->view_name);
    }
  }

  if (snap->RelationNameExists(norm_schema, new_name)) {
    return Status::Error(
        SqlState::DUPLICATE_TABLE,
        "relation \"" + std::string(new_name) + "\" already exists");
  }

  ViewCatalogEntry renamed = *target;
  renamed.view_name = std::string(new_name);
  auto view_pb = catalog_detail::SerializeViewProto(renamed);
  if (!view_pb.ok()) {
    return view_pb.status();
  }
  return txn->ApplyMetaPut(KeyCodec::EncodeMetaViewKey(renamed.view_id),
                           std::move(view_pb).value());
}

Result<std::shared_ptr<const CompositeTypeEntry>>
CatalogStore::CreateCompositeTypeInTxn(const CreateCompositeTypeRequest& req,
                                       Transaction* txn) {
  if (txn == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CatalogStore::CreateCompositeTypeInTxn null Transaction");
  }
  if (req.type_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "type name cannot be empty");
  }
  if (req.fields.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "composite type \"" + req.type_name +
                             "\" must have at least one attribute");
  }

  const std::string_view norm_schema = NormalizeSchema(req.schema_name);
  if (norm_schema == kPgCatalogSchema || IsReservedSchemaName(norm_schema)) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot create type in system schema \"" + std::string(norm_schema) +
            "\"");
  }

  std::unordered_set<std::string_view> seen_fields;
  for (const StructField& f : req.fields) {
    if (f.name.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "composite type attribute name cannot be empty");
    }
    if (!seen_fields.insert(f.name).second) {
      return Status::Error(SqlState::DUPLICATE_COLUMN,
                           "column \"" + f.name +
                               "\" specified more than once");
    }
    if (!IsValidColumnStorageType(f.type)) {
      return Status::Error(SqlState::INVALID_TABLE_DEFINITION,
                           "attribute \"" + f.name + "\" has unsupported type");
    }
    if (f.type.NestingDepth() + 1 > LogicalType::kMaxNestingDepth) {
      return Status::Error(
          SqlState::PROGRAM_LIMIT_EXCEEDED,
          "composite type nesting exceeds maximum supported depth");
    }
  }

  auto snap = VisibleSnapshot(txn);
  if (!snap->schema_id_by_name.contains(norm_schema)) {
    return Status::Error(
        SqlState::INVALID_SCHEMA_NAME,
        "schema \"" + std::string(norm_schema) + "\" does not exist");
  }
  if (snap->RelationNameExists(norm_schema, req.type_name)) {
    return Status::Error(
        SqlState::DUPLICATE_OBJECT,
        "type \"" + req.type_name + "\" already exists");
  }

  auto typid_res = seq_mgr_->AllocateTypeId();
  if (!typid_res.ok()) {
    return typid_res.status();
  }

  CompositeTypeEntry entry;
  entry.type_id = typid_res.value();
  entry.schema_name = std::string(norm_schema);
  entry.type_name = req.type_name;
  entry.fields = req.fields;

  auto type_pb = catalog_detail::SerializeCompositeTypeProto(entry);
  if (!type_pb.ok()) {
    return type_pb.status();
  }
  if (Status st = txn->ApplyMetaPut(KeyCodec::EncodeMetaTypeKey(entry.type_id),
                                    std::move(type_pb).value());
      !st.ok()) {
    return st;
  }

  return std::make_shared<const CompositeTypeEntry>(std::move(entry));
}

Status CatalogStore::DropCompositeTypeInTxn(std::string_view schema,
                                            std::string_view type_name,
                                            bool if_exists, bool cascade,
                                            Transaction* txn) {
  if (txn == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CatalogStore::DropCompositeTypeInTxn null Transaction");
  }

  const std::string_view norm_schema = NormalizeSchema(schema);
  if (norm_schema == kPgCatalogSchema || IsReservedSchemaName(norm_schema)) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot drop type in system schema \"" + std::string(norm_schema) +
            "\"");
  }

  auto snap = VisibleSnapshot(txn);
  const auto tit = snap->type_id_by_name.find(
      CatalogSchemaObjectView{norm_schema, type_name});
  if (tit == snap->type_id_by_name.end()) {
    if (if_exists) {
      return Status::Ok();
    }
    return Status::Errorf(SqlState::UNDEFINED_OBJECT,
                          "type \"{}\" does not exist", type_name);
  }

  const std::shared_ptr<const CompositeTypeEntry> target =
      snap->types_by_id.at(tit->second);

  // 1. Compute transitive closure of dependent composite types.
  std::unordered_set<uint32_t> drop_type_ids{target->type_id};
  std::vector<std::shared_ptr<const CompositeTypeEntry>> drop_types{target};

  bool grew = true;
  while (grew) {
    grew = false;
    for (const auto& [typid, tptr] : snap->types_by_id) {
      if (tptr == nullptr || drop_type_ids.contains(typid)) {
        continue;
      }
      bool depends = false;
      for (const StructField& f : tptr->fields) {
        for (uint32_t doomed : drop_type_ids) {
          if (LogicalTypeReferencesOid(f.type, doomed)) {
            depends = true;
            break;
          }
        }
        if (depends) {
          break;
        }
      }
      if (depends) {
        if (!cascade) {
          return Status::Errorf(
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
              "cannot drop type \"{}\" because type \"{}.{}\" depends on it",
              type_name, tptr->schema_name, tptr->type_name);
        }
        drop_type_ids.insert(typid);
        drop_types.push_back(tptr);
        grew = true;
      }
    }
  }

  // 2. Reject if any live base table column, `DEFAULT`, or `CHECK` references
  //    any doomed composite type (even under `CASCADE`).
  for (const auto& [tid, tbl] : snap->tables_by_id) {
    (void)tid;
    if (!tbl) {
      continue;
    }
    for (const ColumnDef& col : tbl->columns) {
      for (const auto& doomed : drop_types) {
        if (LogicalTypeReferencesOid(col.type, doomed->type_id)) {
          return Status::Errorf(
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
              "cannot drop type \"{}\" because table \"{}.{}\" column \"{}\" "
              "depends on it",
              doomed->type_name, tbl->schema_name, tbl->table_name, col.name);
        }
        if (col.default_expr_sql.has_value() &&
            SqlExprCastsToCompositeType(*col.default_expr_sql, tbl->schema_name,
                                        doomed->schema_name,
                                        doomed->type_name)) {
          return Status::Errorf(
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
              "cannot drop type \"{}\" because default for table \"{}.{}\" "
              "column \"{}\" depends on it",
              doomed->type_name, tbl->schema_name, tbl->table_name, col.name);
        }
      }
    }
    for (const CheckConstraintDef& chk : tbl->check_constraints) {
      for (const auto& doomed : drop_types) {
        if (SqlExprCastsToCompositeType(chk.expr_sql, tbl->schema_name,
                                        doomed->schema_name,
                                        doomed->type_name)) {
          return Status::Errorf(
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
              "cannot drop type \"{}\" because check constraint \"{}\" on "
              "table \"{}.{}\" depends on it",
              doomed->type_name, chk.name, tbl->schema_name, tbl->table_name);
        }
      }
    }
  }

  // 3. Collect dependent views (plus transitive view-on-view dependents under
  //    `CASCADE`).
  std::unordered_set<uint32_t> drop_view_ids;
  for (const auto& [vid, vptr] : snap->views_by_id) {
    if (!vptr) {
      continue;
    }
    bool depends = false;
    for (uint32_t dep_tid : vptr->dep_type_ids) {
      if (drop_type_ids.contains(dep_tid)) {
        depends = true;
        break;
      }
    }
    if (!depends) {
      for (const ViewColumnDef& vc : vptr->columns) {
        for (uint32_t doomed : drop_type_ids) {
          if (LogicalTypeReferencesOid(vc.type, doomed)) {
            depends = true;
            break;
          }
        }
        if (depends) {
          break;
        }
      }
    }
    if (depends) {
      if (!cascade) {
        return Status::Errorf(
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
            "cannot drop type \"{}\" because view \"{}.{}\" depends on it",
            type_name, vptr->schema_name, vptr->view_name);
      }
      drop_view_ids.insert(vid);
    }
  }

  if (cascade && !drop_view_ids.empty()) {
    bool v_grew = true;
    while (v_grew) {
      v_grew = false;
      for (const auto& [vid, vptr] : snap->views_by_id) {
        if (vptr == nullptr || drop_view_ids.contains(vid)) {
          continue;
        }
        for (uint32_t dep_vid : vptr->dep_view_ids) {
          if (drop_view_ids.contains(dep_vid)) {
            drop_view_ids.insert(vid);
            v_grew = true;
            break;
          }
        }
      }
    }
  }

  // 4. Stage deletions of dependent views and composite types.
  for (uint32_t vid : drop_view_ids) {
    if (Status st = txn->ApplyMetaDelete(KeyCodec::EncodeMetaViewKey(vid));
        !st.ok()) {
      return st;
    }
  }
  for (uint32_t typid : drop_type_ids) {
    if (Status st = txn->ApplyMetaDelete(KeyCodec::EncodeMetaTypeKey(typid));
        !st.ok()) {
      return st;
    }
  }

  return Status::Ok();
}

// =============================================================================
// Commit-Time Validation, Stamping, Staging & Atomic Publication
// =============================================================================

Status CatalogStore::ValidateStageAndCommitDdl(
    uint64_t txn_id, uint64_t base_read_ts, bool is_snapshot_isolated,
    uint64_t effective_commit_ts,
    const std::vector<StagedMetaWrite>& meta_writes,
    const TxnDdlJournal& ddl_journal, StorageWriteBatch* batch,
    bool* has_surviving_ddl_writes_out,
    const std::function<Status(bool has_surviving_ddl_writes)>&
        write_and_publish_fn) {
  assert(batch != nullptr && has_surviving_ddl_writes_out != nullptr);
  *has_surviving_ddl_writes_out = false;

  std::shared_ptr<const CatalogSnapshot> committed;
  std::shared_ptr<const CatalogSnapshot> base_snap;
  bool base_pruned = false;
  {
    StripedSnapshotLock::ReadGuard lock(snapshot_lock_, txn_id);
    committed = committed_history_.back().snapshot;
    if (is_snapshot_isolated) {
      base_pruned = (base_read_ts < committed_history_.front().commit_ts);
      base_snap = SnapshotForReadTsLocked(base_read_ts);
    } else {
      base_snap = committed;
    }
  }

  auto exists_in_committed = [&](char kind, uint32_t obj_id) -> bool {
    switch (kind) {
      case KeyCodec::kMetaTableKind:
        return committed->tables_by_id.contains(obj_id);
      case KeyCodec::kMetaSchemaKind:
        return committed->schemas_by_id.contains(obj_id);
      case KeyCodec::kMetaViewKind:
        return committed->views_by_id.contains(obj_id);
      case KeyCodec::kMetaTypeKind:
        return committed->types_by_id.contains(obj_id);
      case KeyCodec::kMetaSequenceKind:
        return committed->sequences_by_id.contains(obj_id);
      default:
        return false;
    }
  };

  // Optimistic per-object concurrency check for non-`READ_COMMITTED` DDL
  // transactions: reject with `40001 SERIALIZATION_FAILURE` if any `0x03`
  // object mutated or deleted by this transaction changed or was dropped
  // between `base_snap` (`base_read_ts`) and `committed` (`latest`), or if
  // `base_read_ts` predates the oldest retained snapshot while `obj_id` exists
  // in `committed`.
  if (is_snapshot_isolated &&
      (base_snap.get() != committed.get() || base_pruned)) {
    for (const StagedMetaWrite& mw : meta_writes) {
      char kind = 0;
      uint32_t obj_id = 0;
      if (!KeyCodec::DecodeMetaKey(mw.key, &kind, &obj_id) || obj_id == 0) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "CatalogStore::ValidateStageAndCommitDdl malformed 0x03 key");
      }

      if (base_pruned) {
        if (exists_in_committed(kind, obj_id)) {
          return Status::Error(
              SqlState::SERIALIZATION_FAILURE,
              "could not serialize access due to concurrent schema change");
        }
        continue;
      }

      bool conflict = false;
      switch (kind) {
        case KeyCodec::kMetaTableKind: {
          if (const auto bit = base_snap->table_epochs.find(obj_id);
              bit != base_snap->table_epochs.end()) {
            const auto lit = committed->table_epochs.find(obj_id);
            if (lit == committed->table_epochs.end() ||
                lit->second != bit->second) {
              conflict = true;
            }
          }
          break;
        }
        case KeyCodec::kMetaViewKind: {
          if (const auto bit = base_snap->view_schema_epochs.find(obj_id);
              bit != base_snap->view_schema_epochs.end()) {
            const auto lit = committed->view_schema_epochs.find(obj_id);
            if (lit == committed->view_schema_epochs.end() ||
                lit->second != bit->second) {
              conflict = true;
            }
          }
          break;
        }
        case KeyCodec::kMetaSchemaKind: {
          if (const auto bit = base_snap->schemas_by_id.find(obj_id);
              bit != base_snap->schemas_by_id.end()) {
            const auto lit = committed->schemas_by_id.find(obj_id);
            if (lit == committed->schemas_by_id.end() ||
                !(lit->second == bit->second)) {
              conflict = true;
            }
          }
          break;
        }
        case KeyCodec::kMetaTypeKind: {
          if (const auto bit = base_snap->types_by_id.find(obj_id);
              bit != base_snap->types_by_id.end() && bit->second != nullptr) {
            const auto lit = committed->types_by_id.find(obj_id);
            if (lit == committed->types_by_id.end() || lit->second == nullptr ||
                !(*lit->second == *bit->second)) {
              conflict = true;
            }
          }
          break;
        }
        case KeyCodec::kMetaSequenceKind: {
          if (const auto bit = base_snap->sequences_by_id.find(obj_id);
              bit != base_snap->sequences_by_id.end()) {
            const auto lit = committed->sequences_by_id.find(obj_id);
            if (lit == committed->sequences_by_id.end() ||
                !(lit->second == bit->second)) {
              conflict = true;
            }
          }
          break;
        }
        default:
          break;
      }

      if (conflict) {
        return Status::Error(
            SqlState::SERIALIZATION_FAILURE,
            "could not serialize access due to concurrent schema change");
      }
    }
  }

  // Build candidate next committed snapshot by shallow-copying `*committed`
  // (zero `TableCatalogEntry` deep copies), applying surviving `0x03` deltas
  // incrementally, suppressing ghost tombstones for IDs absent from
  // `committed`, and stamping `pending_*_commit_ts_stamp` fields to
  // `effective_commit_ts`.
  auto next_snap = std::make_shared<CatalogSnapshot>(*committed);

  struct FinalMetaOp {
    std::string key;
    bool is_delete = false;
    std::string value;
  };
  std::vector<FinalMetaOp> final_meta_ops;
  final_meta_ops.reserve(meta_writes.size());

  std::vector<CatalogSnapshot::ObjectDelta> applied_deltas;
  applied_deltas.reserve(meta_writes.size());

  std::vector<uint32_t> dropped_committed_table_ids;
  std::vector<uint32_t> upserted_table_ids;
  std::unordered_set<uint32_t> bumped_table_ids;
  bool schema_changed = false;
  std::vector<SequenceManager::CommitLockGuard::SeqCommitOp> seq_ops;
  std::unordered_set<uint32_t> seen_seq_ops;

  // Aggregate per-table epoch mutation flags across the transaction so a
  // multi-action `ALTER TABLE` mixing schema DDL + replica options still bumps
  // `schema_epoch` alongside `replica_epoch`, while pure replica-option DDL
  // bumps strictly `replica_epoch`.
  struct AggEpochMutation {
    bool schema_mutated = false;
    bool replica_mutated = false;
  };
  ankerl::unordered_dense::map<uint32_t, AggEpochMutation> table_epoch_muts;
  for (const TxnDdlJournal::TableEpochMutation& mut :
       ddl_journal.table_epoch_mutations()) {
    auto& slot = table_epoch_muts[mut.table_id];
    slot.schema_mutated = slot.schema_mutated || mut.schema_mutated;
    slot.replica_mutated = slot.replica_mutated || mut.replica_mutated;
  }

  for (const StagedMetaWrite& mw : meta_writes) {
    char kind = 0;
    uint32_t obj_id = 0;
    if (!KeyCodec::DecodeMetaKey(mw.key, &kind, &obj_id) || obj_id == 0) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "CatalogStore::ValidateStageAndCommitDdl malformed "
                           "0x03 key");
    }

    const bool existed_committed = exists_in_committed(kind, obj_id);

    // Ghost-delete suppression (`CREATE X; DROP X; COMMIT;`): skip emitting
    // UDT tombstones for IDs never committed to `cf_meta`.
    if (mw.is_delete && !existed_committed) {
      continue;
    }

    std::string stamped_bytes = mw.value;
    CatalogSnapshot::ObjectDelta delta;
    if (Status st = DecodeMetaWriteToDelta(
            kind, obj_id, mw.is_delete, mw.value, &delta, effective_commit_ts,
            (!mw.is_delete && kind == KeyCodec::kMetaTableKind) ? &stamped_bytes
                                                                : nullptr);
        !st.ok()) {
      return st;
    }

    final_meta_ops.push_back(
        FinalMetaOp{mw.key, mw.is_delete, std::move(stamped_bytes)});

    if (kind == KeyCodec::kMetaTableKind) {
      if (mw.is_delete) {
        dropped_committed_table_ids.push_back(obj_id);
        next_snap->table_epochs.erase(obj_id);
      } else {
        upserted_table_ids.push_back(obj_id);
        const auto ep_it = next_snap->table_epochs.find(obj_id);
        if (ep_it == next_snap->table_epochs.end()) {
          next_snap->table_epochs.emplace(obj_id, TableEpochPair{1u, 1u});
          bumped_table_ids.insert(obj_id);
        } else {
          const auto mut_it = table_epoch_muts.find(obj_id);
          const auto old_tbl_it = committed->tables_by_id.find(obj_id);
          const bool has_old_and_new =
              (old_tbl_it != committed->tables_by_id.end() &&
               old_tbl_it->second != nullptr && delta.table != nullptr);
          const bool replica_spec_changed =
              has_old_and_new && (old_tbl_it->second->columnar_replica !=
                                  delta.table->columnar_replica);
          const bool non_replica_changed =
              !has_old_and_new || !TableDiffersOnlyInColumnarReplica(
                                      *old_tbl_it->second, *delta.table);
          const bool replica_only =
              !non_replica_changed &&
              (mut_it != table_epoch_muts.end() &&
               !mut_it->second.schema_mutated &&
               mut_it->second.replica_mutated);

          if (replica_only) {
            ++ep_it->second.replica_epoch;
          } else {
            ++ep_it->second.schema_epoch;
            if ((mut_it != table_epoch_muts.end() &&
                 mut_it->second.replica_mutated) ||
                replica_spec_changed) {
              ++ep_it->second.replica_epoch;
            }
            bumped_table_ids.insert(obj_id);
          }
        }
      }
    } else if (kind == KeyCodec::kMetaViewKind) {
      if (mw.is_delete) {
        next_snap->view_schema_epochs.erase(obj_id);
      } else {
        uint64_t& ep = next_snap->view_schema_epochs[obj_id];
        ep = (ep == 0u) ? 1u : (ep + 1u);
      }
    } else if (kind == KeyCodec::kMetaSchemaKind) {
      schema_changed = true;
    } else if (kind == KeyCodec::kMetaSequenceKind) {
      SequenceManager::CommitLockGuard::SeqCommitOp op;
      op.seq_id = obj_id;
      op.is_delete = mw.is_delete;
      op.existed_committed = existed_committed;
      if (existed_committed) {
        op.prev_def = committed->sequences_by_id.at(obj_id);
      }
      if (!mw.is_delete && delta.sequence.has_value()) {
        op.new_def = *delta.sequence;
        if (auto rt = ddl_journal.FindLatestSeqRuntime(obj_id);
            rt.has_value() && !rt->altered_committed_without_restart) {
          op.has_staged_runtime = true;
          op.staged_last_val = rt->last_val;
          op.staged_is_called = rt->is_called;
        }
      }
      seq_ops.push_back(std::move(op));
      seen_seq_ops.insert(obj_id);
    }

    applied_deltas.push_back(std::move(delta));
  }

  // Incrementally update primary maps and all derived lookup indexes while
  // validating cross-namespace `(schema, name)` uniqueness and cross-object
  // referential integrity before touching `SequenceManager` locks or
  // `StorageWriteBatch`.
  if (!applied_deltas.empty()) {
    if (Status st = next_snap->ApplyIncrementalMetaDelta(applied_deltas);
        !st.ok()) {
      return st;
    }

    const bool rr_snapshot_diverged =
        is_snapshot_isolated &&
        (base_snap.get() != committed.get() || base_pruned);

    auto make_ref_error = [&](SqlState fallback_state,
                              std::string fallback_msg) -> Status {
      if (rr_snapshot_diverged) {
        return Status::Error(
            SqlState::SERIALIZATION_FAILURE,
            "could not serialize access due to concurrent schema change");
      }
      return Status::Error(fallback_state, std::move(fallback_msg));
    };

    // (a) Verify every surviving schema-scoped object (including extended
    //     statistics and indexes on mutated/created tables) still resides in a
    //     live schema in `next_snap`.
    auto verify_schema_alive = [&](std::string_view sch_name) -> Status {
      if (next_snap->schema_id_by_name.contains(sch_name)) {
        return Status::Ok();
      }
      if (is_snapshot_isolated &&
          (base_pruned || base_snap->schema_id_by_name.contains(sch_name))) {
        return Status::Error(
            SqlState::SERIALIZATION_FAILURE,
            "could not serialize access due to concurrent schema change");
      }
      return Status::Error(
          SqlState::INVALID_SCHEMA_NAME,
          "schema \"" + std::string(sch_name) + "\" does not exist");
    };

    auto verify_custom_types_alive = [&](auto&& self,
                                         const LogicalType& t) -> Status {
      if (t.id == TypeId::ARRAY && t.extra_info != nullptr) {
        return self(self, t.ArrayElemType());
      }
      if (t.id == TypeId::STRUCT) {
        const StructTypeInfo* si = t.GetStructInfo();
        if (si != nullptr) {
          if (si->type_oid != 0 &&
              !next_snap->types_by_id.contains(si->type_oid)) {
            return make_ref_error(
                SqlState::UNDEFINED_OBJECT,
                "type with oid " + std::to_string(si->type_oid) +
                    " does not exist");
          }
          for (const StructField& f : si->fields) {
            if (Status st = self(self, f.type); !st.ok()) {
              return st;
            }
          }
        }
      }
      return Status::Ok();
    };

    ankerl::unordered_dense::set<std::string_view> disappeared_schema_names;
    ankerl::unordered_dense::set<std::string_view> renamed_target_schema_names;
    ankerl::unordered_dense::set<uint32_t> dropped_tids;
    ankerl::unordered_dense::set<uint32_t> dropped_vids;
    ankerl::unordered_dense::set<uint32_t> dropped_typids;

    for (const CatalogSnapshot::ObjectDelta& d : applied_deltas) {
      if (d.kind == KeyCodec::kMetaSchemaKind) {
        if (const auto sit = committed->schemas_by_id.find(d.obj_id);
            sit != committed->schemas_by_id.end()) {
          if (d.is_delete) {
            if (!next_snap->schema_id_by_name.contains(
                    sit->second.schema_name)) {
              disappeared_schema_names.insert(sit->second.schema_name);
            }
          } else if (d.schema.has_value() &&
                     d.schema->schema_name != sit->second.schema_name) {
            if (!next_snap->schema_id_by_name.contains(
                    sit->second.schema_name)) {
              disappeared_schema_names.insert(sit->second.schema_name);
            }
            renamed_target_schema_names.insert(d.schema->schema_name);
          }
        }
        continue;
      }

      if (d.is_delete) {
        if (d.kind == KeyCodec::kMetaTableKind) {
          dropped_tids.insert(d.obj_id);
        } else if (d.kind == KeyCodec::kMetaViewKind) {
          dropped_vids.insert(d.obj_id);
        } else if (d.kind == KeyCodec::kMetaTypeKind) {
          dropped_typids.insert(d.obj_id);
        }
        continue;
      }

      switch (d.kind) {
        case KeyCodec::kMetaTableKind:
          if (d.table != nullptr) {
            if (Status st = verify_schema_alive(d.table->schema_name);
                !st.ok()) {
              return st;
            }
            for (const IndexCatalogEntry& idx : d.table->indexes) {
              if (Status st = verify_schema_alive(idx.schema_name); !st.ok()) {
                return st;
              }
            }
            for (const ExtendedStatDef& ext : d.table->extended_stats) {
              if (Status st = verify_schema_alive(ext.schema_name); !st.ok()) {
                return st;
              }
            }
            for (const ColumnDef& col : d.table->columns) {
              if (Status st = verify_custom_types_alive(
                      verify_custom_types_alive, col.type);
                  !st.ok()) {
                return st;
              }
            }

            // (c1) Verify every outgoing FK on a created/mutated table still
            //      targets a live parent table with a covering PK/unique key.
            for (const ForeignKeyConstraintDef& fk : d.table->foreign_keys) {
              const auto pit = next_snap->tables_by_id.find(fk.ref_table_id);
              if (pit == next_snap->tables_by_id.end() ||
                  pit->second == nullptr) {
                return make_ref_error(
                    SqlState::UNDEFINED_TABLE,
                    "referenced table with id " +
                        std::to_string(fk.ref_table_id) + " does not exist");
              }
              if (!HasCoveringUniqueKey(*pit->second, fk.ref_col_ids)) {
                return make_ref_error(
                    SqlState::INVALID_FOREIGN_KEY,
                    "there is no unique constraint matching given keys for "
                    "referenced table \"" +
                        pit->second->table_name + "\"");
              }
            }

            // If an altered table had unique/PK constraints modified, verify
            // every surviving child FK referencing it still has a covering key.
            if (const auto rfk_it =
                    next_snap->referencing_fks_by_target_id.find(d.obj_id);
                rfk_it != next_snap->referencing_fks_by_target_id.end()) {
              for (const CatalogSnapshot::ReverseFkEntry& entry :
                   rfk_it->second) {
                if (!HasCoveringUniqueKey(*d.table, entry.fk.ref_col_ids)) {
                  return make_ref_error(
                      SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                      "cannot alter table \"" + d.table->table_name +
                          "\" because foreign key constraint \"" +
                          entry.fk.name + "\" depends on its unique key");
                }
              }
            }
          }
          break;

        case KeyCodec::kMetaViewKind:
          if (d.view != nullptr) {
            if (Status st = verify_schema_alive(d.view->schema_name);
                !st.ok()) {
              return st;
            }
            // (c2) Verify all objects depended upon by a created/mutated view
            //      still exist in `next_snap`.
            for (uint32_t dep_tid : d.view->dep_table_ids) {
              if (!next_snap->tables_by_id.contains(dep_tid)) {
                return make_ref_error(
                    SqlState::UNDEFINED_TABLE,
                    "relation referenced by view \"" + d.view->view_name +
                        "\" does not exist");
              }
            }
            for (uint32_t dep_vid : d.view->dep_view_ids) {
              if (!next_snap->views_by_id.contains(dep_vid)) {
                return make_ref_error(
                    SqlState::UNDEFINED_TABLE,
                    "view referenced by view \"" + d.view->view_name +
                        "\" does not exist");
              }
            }
            for (uint32_t dep_typid : d.view->dep_type_ids) {
              if (!next_snap->types_by_id.contains(dep_typid)) {
                return make_ref_error(
                    SqlState::UNDEFINED_OBJECT,
                    "type referenced by view \"" + d.view->view_name +
                        "\" does not exist");
              }
            }
          }
          break;

        case KeyCodec::kMetaTypeKind:
          if (d.type != nullptr) {
            if (Status st = verify_schema_alive(d.type->schema_name);
                !st.ok()) {
              return st;
            }
            for (const StructField& field : d.type->fields) {
              if (Status st = verify_custom_types_alive(
                      verify_custom_types_alive, field.type);
                  !st.ok()) {
                return st;
              }
            }
          }
          break;

        case KeyCodec::kMetaSequenceKind:
          if (d.sequence.has_value()) {
            if (Status st = verify_schema_alive(d.sequence->schema_name);
                !st.ok()) {
              return st;
            }
            // (c3) Verify `OWNED BY` target table still exists in `next_snap`.
            if (d.sequence->owned_by_table_id != 0 &&
                !next_snap->tables_by_id.contains(
                    d.sequence->owned_by_table_id)) {
              return make_ref_error(
                  SqlState::UNDEFINED_TABLE,
                  "table owning sequence \"" + d.sequence->seq_name +
                      "\" does not exist");
            }
          }
          break;

        default:
          break;
      }
    }

    // (b) Verify any schema whose old name disappeared in `next_snap` (either
    //     dropped OR renamed via `ALTER SCHEMA s RENAME TO s2`) has ZERO
    //     remaining tables, indexes, extended stats, views, types, or sequences
    //     still referencing that old schema name — and for `ALTER SCHEMA
    //     RENAME`, zero surviving views depending on objects in the renamed
    //     schema.
    if (!disappeared_schema_names.empty()) {
      auto check_no_orphan = [&](std::string_view sch_name) -> Status {
        if (!disappeared_schema_names.contains(sch_name)) {
          return Status::Ok();
        }
        return make_ref_error(
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
            "cannot drop or rename schema \"" + std::string(sch_name) +
                "\" because other objects depend on it");
      };
      for (const auto& [tid, tbl] : next_snap->tables_by_id) {
        (void)tid;
        if (tbl != nullptr) {
          if (Status st = check_no_orphan(tbl->schema_name); !st.ok()) {
            return st;
          }
          for (const IndexCatalogEntry& idx : tbl->indexes) {
            if (Status st = check_no_orphan(idx.schema_name); !st.ok()) {
              return st;
            }
          }
          for (const ExtendedStatDef& ext : tbl->extended_stats) {
            if (Status st = check_no_orphan(ext.schema_name); !st.ok()) {
              return st;
            }
          }
        }
      }
      for (const auto& [vid, view] : next_snap->views_by_id) {
        (void)vid;
        if (view != nullptr) {
          if (Status st = check_no_orphan(view->schema_name); !st.ok()) {
            return st;
          }
        }
      }
      for (const auto& [typid, ct] : next_snap->types_by_id) {
        (void)typid;
        if (ct != nullptr) {
          if (Status st = check_no_orphan(ct->schema_name); !st.ok()) {
            return st;
          }
        }
      }
      for (const auto& [sid, seq] : next_snap->sequences_by_id) {
        (void)sid;
        if (Status st = check_no_orphan(seq.schema_name); !st.ok()) {
          return st;
        }
      }
    }

    if (!renamed_target_schema_names.empty()) {
      ankerl::unordered_dense::set<uint32_t> renamed_tids;
      ankerl::unordered_dense::set<uint32_t> renamed_vids;
      ankerl::unordered_dense::set<uint32_t> renamed_typids;
      for (const auto& [tid, tbl] : next_snap->tables_by_id) {
        if (tbl != nullptr &&
            renamed_target_schema_names.contains(tbl->schema_name)) {
          renamed_tids.insert(tid);
        }
      }
      for (const auto& [vid, view] : next_snap->views_by_id) {
        if (view != nullptr &&
            renamed_target_schema_names.contains(view->schema_name)) {
          renamed_vids.insert(vid);
        }
      }
      for (const auto& [typid, ct] : next_snap->types_by_id) {
        if (ct != nullptr &&
            renamed_target_schema_names.contains(ct->schema_name)) {
          renamed_typids.insert(typid);
        }
      }
      for (const auto& [vid, view] : next_snap->views_by_id) {
        (void)vid;
        if (view == nullptr) {
          continue;
        }
        for (uint32_t dep_tid : view->dep_table_ids) {
          if (renamed_tids.contains(dep_tid)) {
            return make_ref_error(
                SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                "cannot rename schema because view \"" + view->view_name +
                    "\" depends on objects in it");
          }
        }
        for (uint32_t dep_vid : view->dep_view_ids) {
          if (renamed_vids.contains(dep_vid)) {
            return make_ref_error(
                SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                "cannot rename schema because view \"" + view->view_name +
                    "\" depends on objects in it");
          }
        }
        for (uint32_t dep_typid : view->dep_type_ids) {
          if (renamed_typids.contains(dep_typid)) {
            return make_ref_error(
                SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                "cannot rename schema because view \"" + view->view_name +
                    "\" depends on objects in it");
          }
        }
        if (!renamed_typids.empty()) {
          for (const ViewColumnDef& vc : view->columns) {
            for (uint32_t renamed_tid : renamed_typids) {
              if (LogicalTypeReferencesOid(vc.type, renamed_tid)) {
                return make_ref_error(
                    SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                    "cannot rename schema because view \"" + view->view_name +
                        "\" depends on objects in it");
              }
            }
          }
        }
      }
    }

    // (c4) Verify no surviving object in `next_snap` still depends on any
    //      table, view, or composite type dropped in `applied_deltas`.
    if (!dropped_tids.empty()) {
      for (uint32_t tid : dropped_tids) {
        if (const auto rfk_it =
                next_snap->referencing_fks_by_target_id.find(tid);
            rfk_it != next_snap->referencing_fks_by_target_id.end()) {
          for (const CatalogSnapshot::ReverseFkEntry& entry : rfk_it->second) {
            if (entry.child_table_id != tid) {
              return make_ref_error(
                  SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                  "cannot drop table because foreign key constraint \"" +
                      entry.fk.name + "\" depends on it");
            }
          }
        }
      }
      for (const auto& [sid, seq] : next_snap->sequences_by_id) {
        (void)sid;
        if (seq.owned_by_table_id != 0 &&
            dropped_tids.contains(seq.owned_by_table_id)) {
          return make_ref_error(
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
              "cannot drop table because sequence \"" + seq.seq_name +
                  "\" depends on it");
        }
      }
    }

    if (!dropped_tids.empty() || !dropped_vids.empty() ||
        !dropped_typids.empty()) {
      for (const auto& [vid, view] : next_snap->views_by_id) {
        (void)vid;
        if (view == nullptr) {
          continue;
        }
        for (uint32_t dep_tid : view->dep_table_ids) {
          if (dropped_tids.contains(dep_tid)) {
            return make_ref_error(
                SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                "cannot drop table because view \"" + view->view_name +
                    "\" depends on it");
          }
        }
        for (uint32_t dep_vid : view->dep_view_ids) {
          if (dropped_vids.contains(dep_vid)) {
            return make_ref_error(
                SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                "cannot drop view because view \"" + view->view_name +
                    "\" depends on it");
          }
        }
        for (uint32_t dep_typid : view->dep_type_ids) {
          if (dropped_typids.contains(dep_typid)) {
            return make_ref_error(
                SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                "cannot drop type because view \"" + view->view_name +
                    "\" depends on it");
          }
        }
        if (!dropped_typids.empty()) {
          for (const ViewColumnDef& vc : view->columns) {
            for (uint32_t doomed_tid : dropped_typids) {
              if (LogicalTypeReferencesOid(vc.type, doomed_tid)) {
                return make_ref_error(
                    SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                    "cannot drop type because view \"" + view->view_name +
                        "\" depends on it");
              }
            }
          }
        }
      }
    }

    if (!dropped_typids.empty()) {
      for (const auto& [tid, tbl] : next_snap->tables_by_id) {
        (void)tid;
        if (tbl == nullptr) {
          continue;
        }
        for (const ColumnDef& col : tbl->columns) {
          for (uint32_t doomed_tid : dropped_typids) {
            if (LogicalTypeReferencesOid(col.type, doomed_tid)) {
              return make_ref_error(
                  SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                  "cannot drop type because column \"" + col.name +
                      "\" of table \"" + tbl->table_name + "\" depends on it");
            }
          }
        }
      }
      for (const auto& [typid, ct] : next_snap->types_by_id) {
        (void)typid;
        if (ct == nullptr) {
          continue;
        }
        for (const StructField& field : ct->fields) {
          for (uint32_t doomed_tid : dropped_typids) {
            if (LogicalTypeReferencesOid(field.type, doomed_tid)) {
              return make_ref_error(
                  SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                  "cannot drop type because field \"" + field.name +
                      "\" of type \"" + ct->type_name + "\" depends on it");
            }
          }
        }
      }
    }
  }

  // If a created, altered, or dropped child table changed its outgoing foreign
  // keys, bump each referenced live parent table's schema epoch so cached DML
  // plans on the parent refresh their pre-bound FK cascade metadata.
  auto bump_fk_targets_if_changed = [&](uint32_t child_tid) {
    const auto old_it = committed->tables_by_id.find(child_tid);
    const auto new_it = next_snap->tables_by_id.find(child_tid);
    const std::vector<ForeignKeyConstraintDef>* old_fks =
        (old_it != committed->tables_by_id.end() && old_it->second != nullptr)
            ? &old_it->second->foreign_keys
            : nullptr;
    const std::vector<ForeignKeyConstraintDef>* new_fks =
        (new_it != next_snap->tables_by_id.end() && new_it->second != nullptr)
            ? &new_it->second->foreign_keys
            : nullptr;
    const bool fks_unchanged =
        (old_fks == nullptr && new_fks == nullptr) ||
        (old_fks != nullptr && new_fks != nullptr && *old_fks == *new_fks);
    if (fks_unchanged) {
      return;
    }
    auto bump_parent = [&](uint32_t parent_tid) {
      if (parent_tid == child_tid || bumped_table_ids.contains(parent_tid) ||
          !next_snap->tables_by_id.contains(parent_tid)) {
        return;
      }
      const auto ep_it = next_snap->table_epochs.find(parent_tid);
      if (ep_it == next_snap->table_epochs.end()) {
        next_snap->table_epochs.emplace(parent_tid, TableEpochPair{1u, 1u});
      } else {
        ++ep_it->second.schema_epoch;
      }
      bumped_table_ids.insert(parent_tid);
    };
    if (old_fks != nullptr) {
      for (const ForeignKeyConstraintDef& fk : *old_fks) {
        bump_parent(fk.ref_table_id);
      }
    }
    if (new_fks != nullptr) {
      for (const ForeignKeyConstraintDef& fk : *new_fks) {
        bump_parent(fk.ref_table_id);
      }
    }
  };
  for (uint32_t tid : upserted_table_ids) {
    bump_fk_targets_if_changed(tid);
  }
  for (uint32_t tid : dropped_committed_table_ids) {
    bump_fk_targets_if_changed(tid);
  }

  // Filter `staged_rowid_next` to keyless tables that actually survived in
  // `next_snap` (so rolled-back `CREATE TABLE` leaves zero `cf_sys` residue),
  // and collect newly created committed table IDs so `SequenceManager` eagerly
  // registers their in-memory `AtomicRowIdSlot(1, 0)` slots before publishing
  // `committed_snapshot_`.
  std::vector<std::pair<uint32_t, int64_t>> surviving_rowid_hwms;
  for (const auto& [tid, next_rowid] : ddl_journal.staged_rowid_next()) {
    if (next_rowid > 1 && next_snap->tables_by_id.contains(tid)) {
      surviving_rowid_hwms.emplace_back(tid, next_rowid);
    }
  }
  std::vector<uint32_t> new_committed_table_ids;
  for (uint32_t tid : upserted_table_ids) {
    if (!committed->tables_by_id.contains(tid) &&
        next_snap->tables_by_id.contains(tid)) {
      new_committed_table_ids.push_back(tid);
    }
  }

  // Aggregate per-table write/stats effects (`TRUNCATE`, row-rewriting `ALTER`).
  struct AggEffect {
    bool clear_stats = false;
    bool mark_rewritten = false;
  };
  ankerl::unordered_dense::map<uint32_t, AggEffect> table_effects;
  for (const TxnDdlJournal::TableWriteEffect& eff :
       ddl_journal.table_write_effects()) {
    if (next_snap->tables_by_id.contains(eff.table_id)) {
      auto& slot = table_effects[eff.table_id];
      slot.clear_stats = slot.clear_stats || eff.clear_stats;
      slot.mark_rewritten = slot.mark_rewritten || eff.mark_rewritten;
    }
  }

  // Merge all deferred physical drop ranges and retired columnar replica IDs
  // from `ddl_journal`.
  std::vector<std::pair<std::string, std::string>> merged_drop_ranges;
  std::vector<uint64_t> merged_columnar_replica_ids;
  for (const TxnDdlJournal::DeferredDropOp& drop :
       ddl_journal.deferred_drops()) {
    for (const auto& r : drop.ranges) {
      merged_drop_ranges.push_back(r);
    }
    for (uint64_t rid : drop.columnar_replica_ids) {
      if (rid != 0) {
        merged_columnar_replica_ids.push_back(rid);
      }
    }
  }
  DeduplicateAndSort(merged_columnar_replica_ids);

  const bool has_surviving_ddl_writes =
      !final_meta_ops.empty() || !merged_drop_ranges.empty() ||
      !merged_columnar_replica_ids.empty() || !table_effects.empty() ||
      !surviving_rowid_hwms.empty() || !seq_ops.empty();
  *has_surviving_ddl_writes_out = has_surviving_ddl_writes;

  if (!has_surviving_ddl_writes) {
    // Net-empty DDL (e.g., `CREATE TABLE t; DROP TABLE t; COMMIT;`): invoke
    // `write_and_publish_fn(false)` so pure data writes (if any) still commit
    // normally or read-only fast path runs without bumping `commit_ts`.
    Status st = write_and_publish_fn(/*has_surviving_ddl_writes=*/false);
    if (st.ok()) {
      std::lock_guard<std::mutex> cache_lock(ryow_cache_mu_);
      ryow_cache_.erase(txn_id);
    }
    return st;
  }

  // Acquire sorted `SequenceManager` slot locks strictly BEFORE validating
  // `ALTER SEQUENCE` without `RESTART` and staging `WriteBatch`, holding them
  // across `write_and_publish_fn(true)` and `ApplyCommitted()` (acyclic DAG).
  auto seq_guard =
      seq_mgr_->AcquireCommitLocks(seq_ops, dropped_committed_table_ids);

  if (Status st = seq_guard.ValidateAndStageSysWrites(
          seq_ops, dropped_committed_table_ids, surviving_rowid_hwms,
          new_committed_table_ids, batch);
      !st.ok()) {
    return st;
  }

  // Stage surviving `cf_meta` UDT puts/deletes at `effective_commit_ts`.
  for (const FinalMetaOp& op : final_meta_ops) {
    if (op.is_delete) {
      batch->DeleteUdt(op.key, effective_commit_ts);
    } else {
      batch->PutUdt(op.key, effective_commit_ts, op.value);
    }
  }

  // Stage `cf_sys["stats:<tid>"]` deletions for dropped tables and cleared
  // stats (`TRUNCATE` / row-rewriting `ALTER TABLE`).
  for (uint32_t tid : dropped_committed_table_ids) {
    StatsManager::StageDeleteStats(tid, batch);
  }
  for (const auto& [tid, eff] : table_effects) {
    if (eff.clear_stats) {
      StatsManager::StageDeleteStats(tid, batch);
    }
  }

  // Stage deferred physical drop record in `cf_sys["gc_drop:<id>"]` whenever
  // either KV key ranges OR retired columnar replica directories are dropped.
  std::optional<DeferredDropEntry> staged_drop;
  if (!merged_drop_ranges.empty() || !merged_columnar_replica_ids.empty()) {
    DeferredDropEntry drop_entry;
    if (Status st = drop_queue_->StageDeferredDrop(
            effective_commit_ts, std::move(merged_drop_ranges), batch,
            &drop_entry, std::move(merged_columnar_replica_ids));
        !st.ok()) {
      return st;
    }
    staged_drop = std::move(drop_entry);
  }

  // Execute SSI validation + `watermark_->AllocateBatch(1)` + `WriteBatch` +
  // `watermark_->Complete()` + `ssi_manager_->FinalizeCommit()`.
  if (Status st = write_and_publish_fn(/*has_surviving_ddl_writes=*/true);
      !st.ok()) {
    return st;
  }

  // Durable commit succeeded: install new/updated/dropped `SequenceManager`
  // slots strictly BEFORE publishing `committed_snapshot_ = next_snap`, so any
  // concurrent dynamic `nextval()` / `setval()` observing a newly created
  // sequence in `committed_snapshot_` always finds its initialized `SeqSlot`
  // (including in-txn staged advances), and any reader still holding the old
  // snapshot for a dropped sequence immediately observes `42P01`.
  seq_guard.ApplyCommitted();

  if (!final_meta_ops.empty()) {
    // Sample `safe_gc_ts` strictly OUTSIDE `snapshot_lock_` (preserving the
    // leaf lock hierarchy) right after `write_and_publish_fn` published
    // `watermark_->Complete(effective_commit_ts, 1)`.
    const uint64_t safe_gc_ts = QuerySafeGcTsForCommit(txn_id);

    StripedSnapshotLock::WriteGuard lock(snapshot_lock_);
    const uint64_t next_epoch =
        ddl_epoch_.load(std::memory_order_relaxed) + 1;
    next_snap->ddl_epoch = next_epoch;
    const uint64_t next_schema_epoch =
        schema_changed
            ? (schema_ddl_epoch_.load(std::memory_order_relaxed) + 1)
            : schema_ddl_epoch_.load(std::memory_order_relaxed);
    next_snap->schema_ddl_epoch = next_schema_epoch;

    // Publish `next_snap` into `committed_history_` and update
    // `latest_ddl_commit_ts_` strictly BEFORE advancing lock-free
    // `ddl_epoch_` / `schema_ddl_epoch_` atomics so no reader can observe a
    // post-DDL epoch alongside a pre-DDL `latest_ddl_commit_ts_`.
    if (!committed_history_.empty() &&
        committed_history_.back().commit_ts == effective_commit_ts) {
      committed_history_.back().snapshot = next_snap;
    } else {
      committed_history_.push_back(
          VersionedCatalogSnapshot{effective_commit_ts, next_snap});
    }
    latest_ddl_commit_ts_.store(effective_commit_ts, std::memory_order_release);
    ddl_epoch_.store(next_epoch, std::memory_order_release);
    if (schema_changed) {
      schema_ddl_epoch_.store(next_schema_epoch, std::memory_order_release);
    }
    PruneSnapshotHistoryLocked(safe_gc_ts);
  }

  if (staged_drop.has_value()) {
    drop_queue_->OnCommitted(std::move(*staged_drop));
  }

  for (uint32_t tid : dropped_committed_table_ids) {
    stats_mgr_->OnTableDropped(tid);
  }
  for (const auto& [tid, eff] : table_effects) {
    if (eff.clear_stats) {
      stats_mgr_->OnStatsCleared(tid, /*reset_mutations=*/!eff.mark_rewritten);
    }
  }
  for (uint32_t tid : upserted_table_ids) {
    if (const auto tit = next_snap->tables_by_id.find(tid);
        tit != next_snap->tables_by_id.end() && tit->second != nullptr) {
      stats_mgr_->PruneOrphanedExtendedStats(*tit->second);
    }
  }

  {
    std::lock_guard<std::mutex> cache_lock(ryow_cache_mu_);
    ryow_cache_.erase(txn_id);
  }

  return Status::Ok();
}

}  // namespace rocksql
