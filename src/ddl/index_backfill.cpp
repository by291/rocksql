// =============================================================================
// ddl/index_backfill.cpp — Expression & Partial Inline Index Backfill
// =============================================================================

#include "ddl/index_backfill.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "catalog/catalog.hpp"
#include "catalog/table_row_codec.hpp"
#include "common/obs/session_activity.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/inline_index_eval.hpp"
#include "execution/operators/epq_helpers.hpp"
#include "optimizer/physical/physical_expr_lowering.hpp"
#include "runtime/sorted_spill_file.hpp"
#include "storage/key_codec.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"

namespace rocksql::ddl {

Result<IndexCatalogEntry> BackfillInlineIndexInTxn(
    const CreateIndexRequest& req, Transaction* txn, const DdlContext& ctx) {
  Catalog* catalog = ctx.services.catalog;
  if (catalog == nullptr || txn == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ddl::BackfillInlineIndexInTxn: null catalog or transaction");
  }

  // 1. Validate preconditions and reserve an index ID without mutating cf_meta.
  auto res_alloc = catalog->AllocateIndexIdForBackfill(req, txn);
  if (!res_alloc.ok()) {
    return res_alloc.status();
  }
  BackfillIndexReservation reservation = std::move(res_alloc).value();
  if (reservation.already_exists) {
    return reservation.index;
  }

  const TableCatalogEntry& table = *reservation.table;
  const IndexCatalogEntry& new_index = reservation.index;

  // 2. Compile the single inline index's key expressions and partial predicate
  //    against full user-table column slots `0..user_cols-1`.
  CatalogView cat_view = ctx.catalog_view();
  auto bound_idx_res = Binder::BindSingleInlineIndex(
      table, table.indexes.size(), new_index, ColumnBinding::kInvalidTableIndex,
      cat_view);
  if (!bound_idx_res.ok()) {
    return bound_idx_res.status();
  }
  auto compiled_res = LowerSimpleInlineIndex(bound_idx_res.value());
  if (!compiled_res.ok()) {
    return compiled_res.status();
  }
  const CompiledInlineIndex compiled = std::move(compiled_res).value();

  ExecContext eval_exec_ctx = BuildDdlExecContext(ctx);
  SessionActivity* activity = ctx.services.activity;

  // 3. Stream live rows and backfill `cf_index` inside an atomic sub-statement.
  std::vector<LogicalType> full_schema;
  std::vector<uint32_t> all_col_indices;
  detail::BuildFullTableSchemaTypes(table, &full_schema, &all_col_indices);

  const size_t total_cols = table.columns.size();
  const size_t user_cols = (table.has_hidden_rowid && total_cols > 0)
                               ? (total_cols - 1)
                               : total_cols;
  std::vector<LogicalType> user_schema(
      full_schema.begin(),
      full_schema.begin() + static_cast<std::ptrdiff_t>(user_cols));

  const uint32_t read_sid =
      table.effective_storage_id_for_read_ts(txn->read_ts());
  const uint32_t write_sid = table.effective_storage_id();
  txn->RecordStorageTableMapping(read_sid, table.table_id);
  txn->RecordStorageTableMapping(write_sid, table.table_id);

  const std::string table_prefix = KeyCodec::EncodeTablePrefix(read_sid);
  std::unique_ptr<TxnIterator> iter =
      txn->ScanPrefix(table_prefix, kOlapScanReadOptions);
  if (!iter) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ddl::BackfillInlineIndexInTxn: failed to open TxnIterator");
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
  if (spill_dir.empty() && !ctx.spill_dir.empty()) {
    spill_dir.assign(ctx.spill_dir.data(), ctx.spill_dir.size());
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
                                 std::to_string(new_index.index_id);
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
  std::vector<Value> pk_vals;
  pk_vals.reserve(table.pk_col_indices.size());
  DataChunk reusable_chunk;

  TxnToastResolver toast_resolver(txn, /*include_statement=*/false,
                                  kOlapScanReadOptions);
  for (; iter->Valid(); iter->Next()) {
    if (activity != nullptr && (++rows_scanned & 0xFFu) == 0) {
      if (Status cancel_st = activity->CheckCancelled(); !cancel_st.ok()) {
        backfill_st = std::move(cancel_st);
        break;
      }
    }

    auto decoded = DecodeTableRow(table, iter->Value(), full_schema,
                                  all_col_indices, &toast_resolver);
    if (!decoded.ok()) {
      backfill_st = decoded.status();
      break;
    }
    const std::vector<Value>& row = decoded.value();

    pk_vals.clear();
    for (uint32_t pk_idx : table.pk_col_indices) {
      pk_vals.push_back(row[pk_idx]);
    }

    if (compiled.access_method == IndexAccessMethod::GIN) {
      auto keys_res = EvalGinIndexKeys(compiled, user_schema, row,
                                       &eval_exec_ctx, &reusable_chunk);
      if (!keys_res.ok()) {
        backfill_st = keys_res.status();
        break;
      }
      for (const std::string& gk : keys_res.value()) {
        if (Status st =
                txn->BufferPut(KeyCodec::EncodeGinIndexKey(
                                   write_sid, compiled.index_id, gk, pk_vals),
                               std::string{}, WriteIntent::INSERT);
            !st.ok()) {
          backfill_st = std::move(st);
          break;
        }
      }
      if (!backfill_st.ok()) {
        break;
      }
      continue;
    }

    auto eval_res =
        EvalBtreeIndexRecord(compiled, write_sid, user_schema, row, pk_vals,
                             &eval_exec_ctx, &reusable_chunk);
    if (!eval_res.ok()) {
      backfill_st = eval_res.status();
      break;
    }
    if (!eval_res.value().has_value()) {
      // Partial index predicate evaluated to FALSE or NULL; skip this row.
      continue;
    }

    detail::EncodedIndexRecord rec = std::move(*eval_res.value());
    if (rec.is_unique_non_null) {
      unique_buf_bytes +=
          sizeof(UniqueIndexEntry) + rec.key.size() + rec.val.size();
      unique_buf.push_back(
          UniqueIndexEntry{std::move(rec.key), std::move(rec.val)});
      if (!spill_dir.empty() && unique_buf_bytes >= dedup_budget_bytes) {
        if (Status st = flush_unique_run(); !st.ok()) {
          backfill_st = std::move(st);
          break;
        }
      }
    } else {
      if (Status st = txn->BufferPut(std::move(rec.key), std::move(rec.val),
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
          if (has_prev && cur_key == prev_key) {
            backfill_st = make_unique_dup_error();
            break;
          }
          prev_key.assign(cur_key.data(), cur_key.size());
          has_prev = true;
          if (Status st = txn->BufferPut(std::string(cur_key),
                                         std::string(cursor.Value()),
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

  unique_spill.Reset();

  if (!backfill_st.ok()) {
    txn->RollbackStatement();
    return backfill_st;
  }

  if (Status commit_stmt_st = txn->CommitStatement(); !commit_stmt_st.ok()) {
    txn->RollbackStatement();
    return commit_stmt_st;
  }

  // 4. Persist catalog metadata strictly after backfill succeeds.
  return catalog->CommitIndexMetadataInTxn(new_index, txn);
}

}  // namespace rocksql::ddl
