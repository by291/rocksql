// =============================================================================
// catalog/catalog_ddl_index_seq.cpp — Index, Extended Stats & Sequence DDL
// =============================================================================
//
// Implements transactional staging for:
//   - Secondary index creation (with bounded spill-backed streaming backfill)
//     and index drop.
//   - Table statistics clearing and extended statistics create/drop.
//   - Sequence create, alter, setval, and drop DDL staging.
// =============================================================================

#include "catalog/catalog_store.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "catalog/catalog_codec.hpp"
#include "catalog/catalog_store_internal.hpp"
#include "catalog/sequence_manager.hpp"
#include "catalog/table_row_codec.hpp"
#include "common/obs/logging.hpp"
#include "common/obs/session_activity.hpp"
#include "runtime/sorted_spill_file.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"

namespace rocksql {
namespace {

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
  if (req.access_method == IndexAccessMethod::BTREE) {
    if (req.am_spec != nullptr) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "B-Tree index \"{}\" must not specify an IndexAmSpec",
          req.index_name);
    }
  } else {
    if (req.am_spec == nullptr || req.am_spec->method() != req.access_method) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "index \"{}\" is missing or has mismatched IndexAmSpec for access "
          "method {}",
          req.index_name, static_cast<int>(req.access_method));
    }
  }
  return Status::Ok();
}

[[nodiscard]] Status ValidateIndexKeyColumns(
    const TableCatalogEntry& table, std::string_view index_name,
    const std::vector<IndexColumnDef>& key_columns,
    const std::vector<uint32_t>& predicate_ref_col_ids = {}) {
  std::unordered_set<uint32_t> seen_cols;
  seen_cols.reserve(key_columns.size());
  for (const IndexColumnDef& kc : key_columns) {
    if (kc.is_expression) {
      if (kc.expr_sql.empty() || kc.expr_type.id == TypeId::INVALID) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "expression key in index \"" +
                                 std::string(index_name) +
                                 "\" is missing SQL or return type");
      }
      for (uint32_t ref_cid : kc.referenced_col_ids) {
        const auto ref_idx = table.FindColumnIndexById(ref_cid);
        if (!ref_idx.has_value() ||
            catalog_detail::IsHiddenRowIdColumn(table, *ref_idx)) {
          return Status::Error(
              SqlState::UNDEFINED_COLUMN,
              "expression key in index \"" + std::string(index_name) +
                  "\" references unknown column id " + std::to_string(ref_cid));
        }
      }
      continue;
    }

    if (kc.col_idx >= table.columns.size() ||
        catalog_detail::IsHiddenRowIdColumn(table, kc.col_idx)) {
      return Status::Error(SqlState::UNDEFINED_COLUMN,
                           "column index " + std::to_string(kc.col_idx) +
                               " in index \"" + std::string(index_name) +
                               "\" does not exist");
    }
    if (!seen_cols.insert(kc.col_idx).second) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "column \"" + table.columns[kc.col_idx].name +
                               "\" appears twice in index \"" +
                               std::string(index_name) + "\"");
    }
  }

  for (uint32_t ref_cid : predicate_ref_col_ids) {
    const auto ref_idx = table.FindColumnIndexById(ref_cid);
    if (!ref_idx.has_value() ||
        catalog_detail::IsHiddenRowIdColumn(table, *ref_idx)) {
      return Status::Error(SqlState::UNDEFINED_COLUMN,
                           "predicate in index \"" + std::string(index_name) +
                               "\" references unknown column id " +
                               std::to_string(ref_cid));
    }
  }
  return Status::Ok();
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

}  // namespace

// =============================================================================
// Transactional Index & Extended Statistics DDL Staging
// =============================================================================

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

  const std::string_view norm_schema =
      catalog_detail::NormalizeSchema(req.schema_name);
  auto [snap, committed] = VisibleAndCommittedSnapshots(txn);

  const auto tbl_it = snap->table_id_by_name.find(
      CatalogSchemaObjectView{norm_schema, req.table_name});
  if (tbl_it == snap->table_id_by_name.end()) {
    return Status::Error(SqlState::UNDEFINED_TABLE,
                         "relation \"" + std::string(norm_schema) + "." +
                             req.table_name + "\" does not exist");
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
    return Status::Error(SqlState::DUPLICATE_OBJECT,
                         "relation \"" + req.index_name + "\" already exists");
  }

  if (snap->RelationNameExists(norm_schema, req.index_name)) {
    return Status::Error(SqlState::DUPLICATE_TABLE,
                         "relation \"" + req.index_name + "\" already exists");
  }

  if (Status st =
          ValidateIndexKeyColumns(*old_table_ptr, req.index_name,
                                  req.key_columns, req.predicate_ref_col_ids);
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
      assigned_index_id,    old_table_ptr->table_id, old_table_ptr->schema_name,
      req.index_name,       req.is_unique,           req.key_columns,
      /*created_ts=*/0,
      /*constraint=*/false, req.access_method,       req.sidecar_artifact_id,
      req.am_spec,
  };
  new_index.predicate_sql = req.predicate_sql;
  new_index.predicate_ref_col_ids = req.predicate_ref_col_ids;
  new_index.parent_index_id = req.parent_index_id;
  new_index.pending_commit_ts_stamp = true;

  // Logical partitioned parents never own physical `cf_index` entries or
  // sidecar artifacts (`sidecar_artifact_id = 0`). Stage only the catalog
  // template entry so child partitions inherit/link against `index_id`.
  if (old_table_ptr->IsPartitionedParent()) {
    new_index.sidecar_artifact_id = 0;
  }

  TableCatalogEntry updated_table = *old_table_ptr;
  updated_table.indexes.push_back(new_index);
  auto tbl_pb = catalog_detail::SerializeTableProto(updated_table);
  if (!tbl_pb.ok()) {
    return tbl_pb.status();
  }

  if (old_table_ptr->IsPartitionedParent() || new_index.IsSidecarIndex()) {
    if (Status st = txn->ApplyMetaPut(
            KeyCodec::EncodeMetaTableKey(old_table_ptr->table_id),
            std::move(tbl_pb).value());
        !st.ok()) {
      return st;
    }
    txn->ddl_journal().RecordTableEpochMutation(old_table_ptr->table_id,
                                                /*schema_mutated=*/true,
                                                /*replica_mutated=*/false);
    return new_index;
  }

  if (req.access_method == IndexAccessMethod::GIN) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CatalogStore::CreateIndexInTxn: GIN indexes must backfill via "
        "ddl::BackfillInlineIndexInTxn");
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
          : static_cast<size_t>(std::min<uint64_t>(cfg_spill_bytes,
                                                   kMaxUniqueDedupBufferBytes));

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
      const std::string prefix = "uidx_" + std::to_string(txn->txn_id()) + "_" +
                                 std::to_string(assigned_index_id);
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
  TxnToastResolver toast_resolver(txn, /*include_statement=*/false,
                                  kOlapScanReadOptions);
  for (; iter->Valid(); iter->Next()) {
    if (activity != nullptr && (++rows_scanned & 0xFFu) == 0) {
      if (Status cancel_st = activity->CheckCancelled(); !cancel_st.ok()) {
        backfill_st = std::move(cancel_st);
        break;
      }
    }

    auto decoded = DecodeTableRow(*old_table_ptr, iter->Value(), full_schema,
                                  projected_cols, &toast_resolver);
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
        if (Status st =
                txn->BufferPut(std::move(entry.key), std::move(entry.val),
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

          if (Status st =
                  txn->BufferPut(std::string(cur_key), std::string(cur_val),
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

  txn->ddl_journal().RecordTableEpochMutation(old_table_ptr->table_id,
                                              /*schema_mutated=*/true,
                                              /*replica_mutated=*/false);

  return new_index;
}

Result<BackfillIndexReservation> CatalogStore::AllocateIndexIdForBackfill(
    const CreateIndexRequest& req, Transaction* txn) {
  if (engine_ == nullptr || txn == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "CatalogStore::AllocateIndexIdForBackfill null "
                         "RocksEngine or Transaction");
  }
  if (txn->state() != Transaction::State::ACTIVE) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "CatalogStore::AllocateIndexIdForBackfill called on "
                         "non-active transaction");
  }
  if (txn->is_read_only()) {
    return Status::Error(
        SqlState::READ_ONLY_SQL_TRANSACTION,
        "cannot execute CREATE INDEX in a read-only transaction");
  }
  if (Status st = ValidateCreateIndexRequest(req); !st.ok()) {
    return st;
  }

  const std::string_view norm_schema =
      catalog_detail::NormalizeSchema(req.schema_name);
  auto [snap, committed] = VisibleAndCommittedSnapshots(txn);

  const auto tbl_it = snap->table_id_by_name.find(
      CatalogSchemaObjectView{norm_schema, req.table_name});
  if (tbl_it == snap->table_id_by_name.end()) {
    return Status::Error(SqlState::UNDEFINED_TABLE,
                         "relation \"" + std::string(norm_schema) + "." +
                             req.table_name + "\" does not exist");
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
          return BackfillIndexReservation{/*already_exists=*/true,
                                          old_table_ptr, existing};
        }
      }
    }
    return Status::Error(SqlState::DUPLICATE_OBJECT,
                         "relation \"" + req.index_name + "\" already exists");
  }

  if (snap->RelationNameExists(norm_schema, req.index_name)) {
    return Status::Error(SqlState::DUPLICATE_TABLE,
                         "relation \"" + req.index_name + "\" already exists");
  }

  if (Status st =
          ValidateIndexKeyColumns(*old_table_ptr, req.index_name,
                                  req.key_columns, req.predicate_ref_col_ids);
      !st.ok()) {
    return st;
  }

  const bool is_created_in_txn =
      !committed->tables_by_id.contains(old_table_ptr->table_id);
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

  IndexCatalogEntry new_index{
      iid_res.value(),      old_table_ptr->table_id, old_table_ptr->schema_name,
      req.index_name,       req.is_unique,           req.key_columns,
      /*created_ts=*/0,
      /*constraint=*/false, req.access_method,       req.sidecar_artifact_id,
      req.am_spec,
  };
  new_index.predicate_sql = req.predicate_sql;
  new_index.predicate_ref_col_ids = req.predicate_ref_col_ids;
  new_index.parent_index_id = req.parent_index_id;
  new_index.pending_commit_ts_stamp = true;

  return BackfillIndexReservation{/*already_exists=*/false, old_table_ptr,
                                  std::move(new_index)};
}

Result<IndexCatalogEntry> CatalogStore::CommitIndexMetadataInTxn(
    const IndexCatalogEntry& new_index, Transaction* txn) {
  if (txn == nullptr || txn->state() != Transaction::State::ACTIVE) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "CatalogStore::CommitIndexMetadataInTxn called on "
                         "non-active transaction");
  }

  auto [snap, committed] = VisibleAndCommittedSnapshots(txn);
  (void)committed;
  const auto tbl_it = snap->tables_by_id.find(new_index.table_id);
  if (tbl_it == snap->tables_by_id.end() || tbl_it->second == nullptr) {
    return Status::Error(SqlState::UNDEFINED_TABLE,
                         "target table disappeared during CREATE INDEX");
  }

  TableCatalogEntry updated_table = *tbl_it->second;
  updated_table.indexes.push_back(new_index);
  auto tbl_pb = catalog_detail::SerializeTableProto(updated_table);
  if (!tbl_pb.ok()) {
    return tbl_pb.status();
  }

  if (Status st =
          txn->ApplyMetaPut(KeyCodec::EncodeMetaTableKey(new_index.table_id),
                            std::move(tbl_pb).value());
      !st.ok()) {
    return st;
  }

  txn->ddl_journal().RecordTableEpochMutation(new_index.table_id,
                                              /*schema_mutated=*/true,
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

  const std::string_view norm_schema = catalog_detail::NormalizeSchema(schema);
  auto [snap, committed] = VisibleAndCommittedSnapshots(txn);

  const auto idx_it = snap->index_loc_by_name.find(
      CatalogSchemaObjectView{norm_schema, index_name});
  if (idx_it == snap->index_loc_by_name.end()) {
    if (if_exists) {
      return Status::Ok();
    }
    return Status::Error(SqlState::UNDEFINED_OBJECT,
                         "index \"" + std::string(norm_schema) + "." +
                             std::string(index_name) + "\" does not exist");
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

  // Enqueue deferred physical drop if this index existed on disk in the
  // committed snapshot (B-Tree -> `cf_index` range, sidecar AM ->
  // `sidecar_artifact_id`).
  bool existed_committed = false;
  std::optional<SidecarKind> committed_sidecar_kind;
  uint64_t committed_artifact_id = 0;
  uint32_t committed_sid = 0;
  if (const auto cit = committed->tables_by_id.find(tid);
      cit != committed->tables_by_id.end() && cit->second != nullptr) {
    committed_sid = cit->second->effective_storage_id();
    for (const IndexCatalogEntry& cidx : cit->second->indexes) {
      if (cidx.index_id == iid) {
        existed_committed = true;
        committed_sidecar_kind = cidx.SidecarKindOpt();
        committed_artifact_id = cidx.sidecar_artifact_id;
        break;
      }
    }
  }

  std::vector<std::pair<std::string, std::string>> deferred_ranges;
  std::vector<RetiredSidecarArtifact> retired_sidecars;
  if (existed_committed && !owner->IsPartitionedParent()) {
    if (committed_sidecar_kind.has_value()) {
      if (committed_artifact_id != 0) {
        retired_sidecars.push_back(RetiredSidecarArtifact{
            *committed_sidecar_kind, committed_artifact_id});
      }
    } else {
      const std::string idx_prefix =
          KeyCodec::EncodeIndexPrefix(committed_sid, iid);
      auto upper = catalog_detail::ComputePrefixUpper(
          idx_prefix, "CatalogStore::DropIndexInTxn");
      if (!upper.ok()) {
        return upper.status();
      }
      deferred_ranges.emplace_back(idx_prefix, std::move(upper).value());
    }
  }

  if (Status st = txn->ApplyMetaPut(KeyCodec::EncodeMetaTableKey(tid),
                                    std::move(tbl_pb).value());
      !st.ok()) {
    return st;
  }

  txn->ddl_journal().RecordTableEpochMutation(tid, /*schema_mutated=*/true,
                                              /*replica_mutated=*/false);

  const uint32_t owner_sid = owner->effective_storage_id();
  if (!committed_sidecar_kind.has_value()) {
    txn->ddl_journal().RecordDroppedIndexDataPrefix(owner_sid, iid);
    if (committed_sid != 0 && committed_sid != owner_sid) {
      txn->ddl_journal().RecordDroppedIndexDataPrefix(committed_sid, iid);
    }
  }
  if (!deferred_ranges.empty() || !retired_sidecars.empty()) {
    txn->ddl_journal().RecordDeferredDrop(std::move(deferred_ranges),
                                          /*dropped_committed_table_id=*/0,
                                          std::move(retired_sidecars));
  }
  if (committed_sidecar_kind.has_value()) {
    txn->ddl_journal().RecordSidecarOp(SidecarDdlOp{
        .kind = *committed_sidecar_kind,
        .action = SidecarDdlAction::DROP_INDEX,
        .table_id = tid,
        .index_id = iid,
    });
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

  const std::string_view norm_schema =
      catalog_detail::NormalizeSchema(req.schema_name);
  if (norm_schema == kPgCatalogSchema ||
      catalog_detail::IsReservedSchemaName(norm_schema)) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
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
  catalog_detail::DeduplicateAndSort(sorted_cids);
  if (sorted_cids.size() != req.col_ids.size()) {
    return Status::Error(SqlState::DUPLICATE_COLUMN,
                         "duplicate column name in statistics definition");
  }
  for (uint32_t cid : sorted_cids) {
    const auto idx = cur_tbl->FindColumnIndexById(cid);
    if (!idx.has_value() ||
        catalog_detail::IsHiddenRowIdColumn(*cur_tbl, *idx)) {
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
  if (Status st =
          txn->ApplyMetaPut(KeyCodec::EncodeMetaTableKey(updated.table_id),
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

  const std::string_view norm_schema =
      catalog_detail::NormalizeSchema(schema_name);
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
  txn->ddl_journal().RecordTableEpochMutation(tid, /*schema_mutated=*/true,
                                              /*replica_mutated=*/false);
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
  if (Status st = SequenceManager::BuildValidatedSequenceEntry(req, &new_entry);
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
        !req.owned_by_schema.empty() ? std::string_view(req.owned_by_schema)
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
    if (!cidx.has_value() ||
        catalog_detail::IsHiddenRowIdColumn(*own_tbl, *cidx)) {
      return Status::Error(SqlState::UNDEFINED_COLUMN,
                           "column \"" + req.owned_by_col +
                               "\" of relation \"" + own_tbl->table_name +
                               "\" does not exist");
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

  if (Status st =
          txn->ApplyMetaPut(KeyCodec::EncodeMetaSequenceKey(new_entry.seq_id),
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

  const std::string_view norm_schema =
      catalog_detail::NormalizeSchema(req.schema_name);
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
    return Status::Error(SqlState::UNDEFINED_TABLE,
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
      return Status::Error(SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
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
      if (!cidx.has_value() ||
          catalog_detail::IsHiddenRowIdColumn(*own_tbl, *cidx)) {
        return Status::Error(SqlState::UNDEFINED_COLUMN,
                             "column \"" + req.owned_by_col +
                                 "\" of relation \"" + own_tbl->table_name +
                                 "\" does not exist");
      }
      validated.owned_by_table_id = own_tbl->table_id;
      validated.owned_by_col_id = own_tbl->columns[*cidx].col_id;
    }
  }

  auto seq_pb = catalog_detail::SerializeSequenceProto(validated);
  if (!seq_pb.ok()) {
    return seq_pb.status();
  }

  if (Status st =
          txn->ApplyMetaPut(KeyCodec::EncodeMetaSequenceKey(validated.seq_id),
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

  const std::string_view norm_schema = catalog_detail::NormalizeSchema(schema);
  auto snap = VisibleSnapshot(txn);

  const auto seq_it =
      snap->seq_id_by_name.find(CatalogSchemaObjectView{norm_schema, seq_name});
  if (seq_it == snap->seq_id_by_name.end()) {
    if (snap->table_id_by_name.contains(
            CatalogSchemaObjectView{norm_schema, seq_name}) ||
        snap->view_id_by_name.contains(
            CatalogSchemaObjectView{norm_schema, seq_name})) {
      return Status::Error(
          SqlState::WRONG_OBJECT_TYPE,
          "\"" + std::string(seq_name) + "\" is not a sequence");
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
}  // namespace rocksql
