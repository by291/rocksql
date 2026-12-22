// =============================================================================
// ddl/alter_table_rewrite.cpp — Bounded Streaming Validation & Table Rewrites
// =============================================================================
//
// Implements O(1)-RAM cancellable streaming validation (`HasAnyLiveRow`,
// `StreamValidateTableRows`) and spill-backed full-table rewrites
// (`SpillableRowStream`, `StreamRewriteNonPkTable`,
// `StreamRewritePkChangingTable`) governed by `RootMemoryPool` & `SpillEngine`.
// =============================================================================

#include "ddl/alter_table_internal.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "catalog/catalog.hpp"
#include "catalog/table_row_codec.hpp"
#include "common/base/binary_codec.hpp"
#include "common/obs/logging.hpp"
#include "ddl/ddl_context.hpp"
#include "execution/exec_context.hpp"
#include "execution/inline_index_eval.hpp"
#include "execution/operators/epq_helpers.hpp"
#include "execution/spill_telemetry.hpp"
#include "optimizer/physical/physical_expr_lowering.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/spill_engine.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"
#include "execution/scan/columnar_scan_session.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"

namespace rocksql::ddl::alter_detail {

// =============================================================================
// Bounded, Cancellable Streaming Validation & Spill-Backed Rewrite Engine
// =============================================================================

// O(1) check returning `true` iff `tbl` has at least one live row visible in
// `txn` (opens one prefix seek and closes immediately).
Result<bool> HasAnyLiveRow(const TableCatalogEntry& tbl, const Transaction& txn,
                           const ExecContext* exec_ctx) {
  if (tbl.IsAuthoritativePax()) {
    if (exec_ctx == nullptr || exec_ctx->services.columnar_manager == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "ALTER TABLE HasAnyLiveRow: ColumnarManager unavailable for "
          "authoritative PAX table");
    }
    TableScanRequest req;
    req.table = std::make_shared<TableCatalogEntry>(tbl);
    req.projected_col_indices = {};
    req.txn = &txn;
    req.max_batch_rows = 1;
    req.memory_pool = exec_ctx->services.memory_pool;
    req.activity = exec_ctx->services.activity;

    ColumnarScanSession scan(exec_ctx->services.columnar_manager);
    if (Status st = scan.Open(req); !st.ok()) {
      return st;
    }
    if (Status st = scan.OpenWorker(0, 1); !st.ok()) {
      scan.Close();
      return st;
    }
    DataChunk chunk;
    Status next_st = scan.NextChunk(0, &chunk);
    const bool found = next_st.ok() && chunk.size() > 0;
    scan.CloseWorker(0);
    scan.Close();
    if (!next_st.ok()) {
      return next_st;
    }
    return found;
  }

  const uint32_t sid = tbl.effective_storage_id_for_read_ts(txn.read_ts());
  txn.RecordStorageTableMapping(sid, tbl.table_id);
  auto iter =
      txn.ScanPrefix(KeyCodec::EncodeTablePrefix(sid), kOlapScanReadOptions);
  if (!iter) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ALTER TABLE failed to open table existence iterator");
  }
  const bool found = iter->Valid();
  if (!iter->status().ok()) {
    return iter->status();
  }
  return found;
}

// Read-only O(1)-RAM streaming validation over all live rows of `tbl`,
// decoding via `DecodeTableRow` (evolution-aware) and checking cancellation
// every `ddl::kDdlCancelCheckStride` (256) rows.
Status StreamValidateTableRows(
    const TableCatalogEntry& tbl, const Transaction& txn,
    const ExecContext* exec_ctx,
    const std::function<Status(std::span<const Value>)>& validator) {
  std::vector<LogicalType> full_types;
  std::vector<uint32_t> full_indices;
  std::vector<LogicalType> user_types;
  BuildTableTypes(tbl, &full_types, &full_indices, &user_types);

  if (tbl.IsAuthoritativePax()) {
    if (exec_ctx == nullptr || exec_ctx->services.columnar_manager == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "ALTER TABLE StreamValidateTableRows: ColumnarManager unavailable "
          "for authoritative PAX table");
    }
    TableScanRequest req;
    req.table = std::make_shared<TableCatalogEntry>(tbl);
    req.projected_col_indices = full_indices;
    req.txn = &txn;
    req.memory_pool = exec_ctx->services.memory_pool;
    req.activity = exec_ctx->services.activity;

    ColumnarScanSession scan(exec_ctx->services.columnar_manager);
    if (Status st = scan.Open(req); !st.ok()) {
      return st;
    }
    if (Status st = scan.OpenWorker(0, 1); !st.ok()) {
      scan.Close();
      return st;
    }

    DataChunk chunk;
    std::vector<Value> row_vals(full_indices.size());
    uint64_t rows_scanned = 0;
    Status final_st = Status::Ok();
    for (;;) {
      final_st = scan.NextChunk(0, &chunk);
      if (!final_st.ok() || chunk.size() == 0) {
        break;
      }
      for (size_t r = 0; r < chunk.size(); ++r) {
        if ((rows_scanned++ % ddl::kDdlCancelCheckStride) == 0) {
          final_st = exec_ctx->CheckCancelled();
          if (!final_st.ok()) {
            break;
          }
        }
        for (size_t c = 0; c < full_indices.size(); ++c) {
          row_vals[c] = chunk.data(c).GetValue(r);
        }
        final_st = validator(row_vals);
        if (!final_st.ok()) {
          break;
        }
      }
      if (!final_st.ok()) {
        break;
      }
    }
    scan.CloseWorker(0);
    scan.Close();
    return final_st;
  }

  const uint32_t sid = tbl.effective_storage_id_for_read_ts(txn.read_ts());
  txn.RecordStorageTableMapping(sid, tbl.table_id);
  auto iter =
      txn.ScanPrefix(KeyCodec::EncodeTablePrefix(sid), kOlapScanReadOptions);
  if (!iter) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ALTER TABLE failed to open validation scan iterator");
  }

  uint64_t rows_scanned = 0;
  const TxnToastResolver toast_resolver(&txn, /*include_statement=*/false,
                                        kOlapScanReadOptions);
  for (; iter->Valid(); iter->Next()) {
    if (exec_ctx != nullptr &&
        (rows_scanned++ % ddl::kDdlCancelCheckStride) == 0) {
      if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    auto dec = DecodeTableRow(tbl, iter->Value(), full_types, full_indices,
                              &toast_resolver);
    if (!dec.ok()) {
      return dec.status();
    }
    if (Status st = validator(dec.value()); !st.ok()) {
      return st;
    }
  }

  if (!iter->status().ok()) {
    return iter->status();
  }
  return Status::Ok();
}

// RAII bounded, spill-backed stream of `(new_pk_key, new_encoded_row)` pairs
// used between Stage 1 (tombstone old keys) and Stage 2 (insert new keys) of
// `StreamRewritePkChangingTable`.
//
// Memory & Disk Guarantees:
//   - Tracks in-memory pairs strictly against `RootMemoryPool` + `work_mem_bytes`.
//   - On hitting budget, spills seamlessly to a unique temp file under
//     `spill_dir` (framing each record as `[u32 pk_len][pk][u32 row_len][row]`)
//     and releases all buffered RAM immediately.
//   - Unlinks and closes any spill file unconditionally in `~SpillableRowStream()`
//     and releases all tracked bytes BEFORE `tracker_` destroys.
class SpillableRowStream {
 public:
  explicit SpillableRowStream(const ExecContext* exec_ctx) noexcept
      : tracker_(MakeOperatorPool(
            exec_ctx,
            (exec_ctx != nullptr) ? exec_ctx->config.work_mem_bytes
                                  : kDefaultWorkMemBytes,
            ((exec_ctx != nullptr) ? exec_ctx->config.work_mem_bytes
                                   : kDefaultWorkMemBytes) > 0)),
        spill_scratch_pool_(MakeOperatorPool(exec_ctx, /*work_mem_bytes=*/0,
                                             /*is_spillable=*/false)),
        spill_dir_((exec_ctx != nullptr) ? exec_ctx->config.spill_dir
                                         : std::string{}),
        codec_((exec_ctx != nullptr) ? exec_ctx->config.spill_compression
                                     : SpillCompressionCodec::LZ4),
        spill_engine_(SpillEngineForExec(exec_ctx)) {}

  ~SpillableRowStream() noexcept { Cleanup(); }

  SpillableRowStream(const SpillableRowStream&) = delete;
  SpillableRowStream& operator=(const SpillableRowStream&) = delete;
  SpillableRowStream(SpillableRowStream&&) = delete;
  SpillableRowStream& operator=(SpillableRowStream&&) = delete;

  [[nodiscard]] Status Append(std::string pk_key, std::string encoded_row) {
    if (spilled_) {
      return WriteRecordToStream(pk_key, encoded_row);
    }

    const uint64_t entry_bytes =
        static_cast<uint64_t>(sizeof(std::pair<std::string, std::string>)) +
        pk_key.size() + encoded_row.size() + 32u;

    if (!tracker_.TryReserve(entry_bytes)) {
      if (Status st = SpillToDisk(); !st.ok()) {
        return st;
      }
      return WriteRecordToStream(pk_key, encoded_row);
    }

    mem_rows_.emplace_back(std::move(pk_key), std::move(encoded_row));
    mem_bytes_ += entry_bytes;
    return Status::Ok();
  }

  [[nodiscard]] Status RewindForRead() {
    read_idx_ = 0;
    if (!spilled_) {
      return Status::Ok();
    }

    reader_ = stream_.NewReader();
    return reader_.status();
  }

  // Reads the next `(pk_key, encoded_row)` pair; returns `false` at EOF.
  [[nodiscard]] Result<bool> Next(std::string* out_pk_key,
                                  std::string* out_encoded_row) {
    if (!spilled_) {
      if (read_idx_ >= mem_rows_.size()) {
        return false;
      }
      *out_pk_key = std::move(mem_rows_[read_idx_].first);
      *out_encoded_row = std::move(mem_rows_[read_idx_].second);
      ++read_idx_;
      return true;
    }

    if (!reader_.status().ok()) {
      return reader_.status();
    }
    if (!reader_.Valid()) {
      return false;
    }

    const std::string_view rec = reader_.Payload();
    if (rec.size() < 4u) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "ALTER TABLE spill record truncated before pk_len");
    }

    const uint32_t pk_len =
        binary_codec::DecodeU32Le(reinterpret_cast<const uint8_t*>(rec.data()));
    if (static_cast<size_t>(pk_len) > rec.size() - 4u) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "ALTER TABLE spill record truncated inside pk_key");
    }

    out_pk_key->assign(rec.data() + 4u, pk_len);
    out_encoded_row->assign(rec.data() + 4u + pk_len, rec.size() - 4u - pk_len);
    reader_.Next();
    if (!reader_.status().ok()) {
      return reader_.status();
    }
    return true;
  }

  [[nodiscard]] bool spilled() const noexcept { return spilled_; }

 private:
  Status SpillToDisk() {
    std::string dir = spill_dir_.empty()
                          ? std::filesystem::temp_directory_path().string()
                          : spill_dir_;
    stream_.Configure(std::move(dir), "alter_pk_rewrite", codec_, spill_engine_,
                      &spill_scratch_pool_);
    spilled_ = true;

    RSQL_LOG(AUDIT, WARN, "alter_table_pk_rewrite_spilled",
             KV("mem_rows", mem_rows_.size()), KV("mem_bytes", mem_bytes_));

    for (const auto& [pk, row] : mem_rows_) {
      if (Status st = WriteRecordToStream(pk, row); !st.ok()) {
        return st;
      }
    }

    if (Status st = stream_.Flush(); !st.ok()) {
      return st;
    }

    mem_rows_.clear();
    mem_rows_.shrink_to_fit();
    if (mem_bytes_ > 0) {
      tracker_.Release(mem_bytes_);
      mem_bytes_ = 0;
    }
    tracker_.RecordSpill(stream_.TotalUncompressedBytes(),
                         stream_.TotalDiskBytes(), /*runs=*/1);
    return Status::Ok();
  }

  Status WriteRecordToStream(std::string_view pk, std::string_view row) {
    // Pack `[pk_len: u32 LE][pk_bytes][row_bytes]` into one framed
    // `SpillStream` record so both keys and rows inherit LZ4/Zstd framing.
    record_scratch_.clear();
    record_scratch_.resize(4u + pk.size() + row.size());
    binary_codec::EncodeU32Le(
        static_cast<uint32_t>(pk.size()),
        reinterpret_cast<uint8_t*>(record_scratch_.data()));
    if (!pk.empty()) {
      std::memcpy(record_scratch_.data() + 4u, pk.data(), pk.size());
    }
    if (!row.empty()) {
      std::memcpy(record_scratch_.data() + 4u + pk.size(), row.data(),
                  row.size());
    }
    return stream_.AppendRecord(record_scratch_);
  }

  void Cleanup() noexcept {
    reader_ = SpillStream::Reader{};
    stream_.Reset();
    mem_rows_.clear();
    if (mem_bytes_ > 0) {
      tracker_.Release(mem_bytes_);
      mem_bytes_ = 0;
    }
  }

  // Declare `tracker_` and `spill_scratch_pool_` strictly BEFORE `mem_rows_`
  // and `stream_` so cleanup always runs while both pools are alive.
  OperatorMemoryPool tracker_;
  OperatorMemoryPool spill_scratch_pool_;
  std::string spill_dir_;
  SpillCompressionCodec codec_ = SpillCompressionCodec::LZ4;
  SpillEngine* spill_engine_ = nullptr;

  std::vector<std::pair<std::string, std::string>> mem_rows_;
  uint64_t mem_bytes_ = 0;
  size_t read_idx_ = 0;

  bool spilled_ = false;
  SpillStream stream_;
  SpillStream::Reader reader_;
  std::string record_scratch_;
};

// Prepares `new_tbl` and `flags` for a full-table streaming rewrite:
//   - Clears `schema_history` and every column's `missing_default_value`,
//     advancing `schema_version` (`RowCodec::kMaxSchemaVersion` wraps cleanly to `1`).
//   - Detaches all old indexes (`replaced_or_dropped_index_ids`) and allocates
//     fresh monotonic `index_id`s for all indexes in `new_tbl`.
//   - Records newly added `CHECK`, `FOREIGN KEY`, and `NOT NULL` constraints.
Status PrepareFullRewriteCatalogAndFlags(const TableCatalogEntry& old_tbl,
                                         TableCatalogEntry* new_tbl,
                                         TableOverlayMutationFlags* flags,
                                         Catalog* catalog) {
  flags->row_layout_rewritten = true;
  flags->clear_stats = true;

  new_tbl->schema_version = NextRewriteSchemaVersion(old_tbl.schema_version);
  new_tbl->schema_history.clear();
  for (ColumnDef& col : new_tbl->columns) {
    col.missing_default_value.reset();
  }
  new_tbl->RefreshEvolutionLayouts();

  // Logical partitioned parents hold ZERO physical rows, `cf_index` keys,
  // sidecar index artifacts, or columnar replicas (template metadata only).
  // Keep parent `index_id`s stable so every concrete child's `parent_index_id`
  // remains valid across `ALTER TABLE parent ALTER COLUMN ... TYPE ...`, and
  // keep `sidecar_artifact_id = 0` and `columnar_replica->replica_id = 0`.
  if (new_tbl->IsPartitionedParent()) {
    for (IndexCatalogEntry& idx : new_tbl->indexes) {
      idx.table_id = new_tbl->table_id;
      idx.schema_name = new_tbl->schema_name;
      if (idx.IsSidecarIndex()) {
        idx.SetSidecarArtifactId(0);
      }
    }
    PopulateNewConstraintFlags(old_tbl, new_tbl, flags);
    if (new_tbl->columnar_replica.has_value()) {
      new_tbl->columnar_replica->replica_id = 0;
      new_tbl->columnar_replica->state = ColumnarReplicaState::READY;
    }
    return Status::Ok();
  }

  for (const IndexCatalogEntry& old_idx : old_tbl.indexes) {
    const std::optional<SidecarKind> kind = old_idx.SidecarKindOpt();
    if (kind.has_value()) {
      if (old_idx.sidecar_artifact_id != 0) {
        flags->retired_sidecars.push_back(
            RetiredSidecarArtifact{*kind, old_idx.sidecar_artifact_id});
      }
    } else {
      flags->replaced_or_dropped_index_ids.push_back(old_idx.index_id);
    }
  }

  for (IndexCatalogEntry& idx : new_tbl->indexes) {
    auto new_iid_res = catalog->AllocateIndexId();
    if (!new_iid_res.ok()) {
      return new_iid_res.status();
    }
    idx.index_id = new_iid_res.value();
    idx.table_id = new_tbl->table_id;
    idx.schema_name = new_tbl->schema_name;
    idx.created_commit_ts = 0;
    if (idx.IsSidecarIndex()) {
      auto new_aid_res = catalog->AllocateSidecarArtifactId();
      if (!new_aid_res.ok()) {
        return new_aid_res.status();
      }
      idx.SetSidecarArtifactId(new_aid_res.value());
    }
    flags->newly_created_index_ids.push_back(idx.index_id);
  }

  PopulateNewConstraintFlags(old_tbl, new_tbl, flags);

  // Rotate `replica_id` whenever a full-table rewrite mutates a table carrying
  // a columnar replica: `flags->row_layout_rewritten` suppresses `ChangeStream`
  // capture for the bulk rewrite so the ring never overflows, the retired
  // `old_rid` is staged into `DeferredDropQueue`, and post-commit builds a
  // fresh `.pax` replica from the rewritten committed table via
  // `ColumnarManager::OnReplicaCommitted`.
  if (old_tbl.columnar_replica.has_value() &&
      new_tbl->columnar_replica.has_value()) {
    const uint64_t old_rid = old_tbl.columnar_replica->replica_id;
    auto new_rid_res = catalog->AllocateSidecarArtifactId();
    if (!new_rid_res.ok()) {
      return new_rid_res.status();
    }
    if (old_rid != 0) {
      flags->retired_sidecars.push_back(
          RetiredSidecarArtifact{SidecarKind::COLUMNAR_REPLICA, old_rid});
    }
    new_tbl->columnar_replica->replica_id = new_rid_res.value();
    new_tbl->columnar_replica->state = ColumnarReplicaState::READY;
  }

  return Status::Ok();
}

// Single-pass O(1)-RAM streaming rewrite used when PK logical key bytes do NOT
// change (non-PK `ALTER COLUMN TYPE`, volatile/`SERIAL`/`IDENTITY` `ADD COLUMN`,
// or `UINT16_MAX` non-PK wrap rewrite).
//
// `ScanPrefix` observes only the snapshot + prior committed statements, so
// overwriting each `old_pk_key` via `BufferPut(..., WriteIntent::UPDATE)` and
// writing new index keys into fresh `index_id`s completes in 1 streaming pass.
// Lightweight per-statement telemetry accumulated across all actions of a
// single `ALTER TABLE` statement for the final `ddl_alter_table` audit record.

Status StreamRewriteNonPkTable(
    const TableCatalogEntry& old_tbl, TableCatalogEntry new_tbl,
    const std::function<Result<std::vector<Value>>(std::span<const Value>)>&
        transform_row,
    Catalog* catalog, Transaction* txn, const ExecContext* exec_ctx,
    AlterTableExecStats* stats) {
  TableOverlayMutationFlags flags;
  if (Status st =
          PrepareFullRewriteCatalogAndFlags(old_tbl, &new_tbl, &flags, catalog);
      !st.ok()) {
    return st;
  }

  std::vector<LogicalType> old_full_types;
  std::vector<uint32_t> old_full_indices;
  std::vector<LogicalType> old_user_types;
  BuildTableTypes(old_tbl, &old_full_types, &old_full_indices, &old_user_types);

  std::vector<LogicalType> new_full_types;
  std::vector<uint32_t> new_full_indices;
  std::vector<LogicalType> new_user_types;
  BuildTableTypes(new_tbl, &new_full_types, &new_full_indices, &new_user_types);

  std::vector<CompiledInlineIndex> new_inline_idxs;
  if (!new_tbl.indexes.empty()) {
    auto bound_res = Binder::BindTableInlineIndexes(
        new_tbl, ColumnBinding::kInvalidTableIndex, exec_ctx->CatalogView());
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    auto phys_res = LowerSimpleInlineIndexes(bound_res.value());
    if (!phys_res.ok()) {
      return phys_res.status();
    }
    new_inline_idxs = std::move(phys_res).value();
  }

  const uint32_t read_sid =
      old_tbl.effective_storage_id_for_read_ts(txn->read_ts());
  const uint32_t write_sid = new_tbl.effective_storage_id();
  // `ALTER TABLE` holds `ACCESS_EXCLUSIVE` MDL and already rejected post-
  // snapshot writes under RR/SER (while RC refreshed `read_ts` before DDL), so
  // `read_sid` and `write_sid` always match and `iter->LogicalKey()` writes
  // directly into `write_sid`'s physical keyspace.
  assert(read_sid == write_sid);
  txn->RecordStorageTableMapping(read_sid, old_tbl.table_id);
  txn->RecordStorageTableMapping(write_sid, new_tbl.table_id);

  uint64_t rows_rewritten = 0;
  std::vector<uint32_t> new_col_ids;
  new_col_ids.reserve(new_tbl.columns.size());
  for (const ColumnDef& col : new_tbl.columns) {
    new_col_ids.push_back(col.col_id);
  }
  const TxnToastResolver toast_resolver(txn, /*include_statement=*/false,
                                        kOlapScanReadOptions);
  std::vector<ExternalToastPointer> old_ptrs;
  {
    auto iter = txn->ScanPrefix(KeyCodec::EncodeTablePrefix(read_sid),
                                kOlapScanReadOptions);
    if (!iter) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "ALTER TABLE failed to open rewrite scan iterator");
    }

    std::vector<Value> pk_vals;

    for (; iter->Valid(); iter->Next()) {
      if (exec_ctx != nullptr &&
          (rows_rewritten % ddl::kDdlCancelCheckStride) == 0) {
        if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
          return st;
        }
      }
      ++rows_rewritten;

      const std::string_view old_raw = iter->Value();
      auto dec = DecodeTableRow(old_tbl, old_raw, old_full_types,
                                old_full_indices, &toast_resolver);
      if (!dec.ok()) {
        return dec.status();
      }

      old_ptrs.clear();
      if (Status st =
              ToastCodec::ExtractExternalToastPointers(old_raw, &old_ptrs);
          !st.ok()) {
        return st;
      }

      auto new_row_res = transform_row(dec.value());
      if (!new_row_res.ok()) {
        return new_row_res.status();
      }
      const std::vector<Value>& new_row = new_row_res.value();

      auto enc_res = ToastCodec::EncodeRowWithToast(
          new_tbl.schema_version, write_sid, new_col_ids, new_row,
          new_tbl.toast_options, txn->storage_access());
      if (!enc_res.ok()) {
        return enc_res.status();
      }
      ToastEncodedRow& enc = enc_res.value();
      for (auto& [bk, bv] : enc.new_blobs) {
        if (Status st = txn->BufferPut(std::move(bk), std::move(bv),
                                       WriteIntent::INSERT);
            !st.ok()) {
          return st;
        }
      }
      for (const ExternalToastPointer& ptr : old_ptrs) {
        if (Status st = txn->BufferDelete(ptr.BlobKey()); !st.ok()) {
          return st;
        }
      }
      if (Status st = txn->BufferPut(std::string(iter->LogicalKey()),
                                     std::move(enc.encoded_row),
                                     WriteIntent::UPDATE_OR_DELETE);
          !st.ok()) {
        return st;
      }

      if (!new_tbl.indexes.empty()) {
        (void)detail::EncodePkFromRowValues(new_tbl, new_row, &pk_vals);
        DataChunk reusable_idx_chunk;
        for (const IndexCatalogEntry& idx : new_tbl.indexes) {
          if (!idx.IsInlineIndex()) {
            continue;
          }
          if (idx.IsGin()) {
            const CompiledInlineIndex* compiled =
                FindCompiledInlineIndex(new_inline_idxs, idx.index_id);
            if (compiled == nullptr) {
              return Status::Error(
                  SqlState::INTERNAL_ERROR,
                  "StreamRewriteNonPkTable: missing CompiledInlineIndex for "
                  "GIN index");
            }
            auto keys_res = EvalGinIndexKeys(*compiled, new_user_types, new_row,
                                             exec_ctx, &reusable_idx_chunk);
            if (!keys_res.ok()) {
              return keys_res.status();
            }
            for (const std::string& gk : keys_res.value()) {
              if (Status st = txn->BufferPut(
                      KeyCodec::EncodeGinIndexKey(write_sid, idx.index_id, gk,
                                                  pk_vals),
                      std::string{}, WriteIntent::INSERT);
                  !st.ok()) {
                return st;
              }
            }
            continue;
          }
          std::optional<detail::EncodedIndexRecord> rec_opt;
          if (const CompiledInlineIndex* compiled =
                  FindCompiledInlineIndex(new_inline_idxs, idx.index_id);
              compiled != nullptr && !compiled->IsPlainBtree()) {
            auto eval_res = EvalBtreeIndexRecord(*compiled, write_sid,
                                                 new_user_types, new_row,
                                                 pk_vals, exec_ctx,
                                                 &reusable_idx_chunk);
            if (!eval_res.ok()) {
              return eval_res.status();
            }
            rec_opt = std::move(eval_res).value();
          } else {
            rec_opt = detail::EncodeIndexRecordFromRow(write_sid, idx, new_row,
                                                       pk_vals);
          }
          if (!rec_opt.has_value()) {
            continue;
          }
          detail::EncodedIndexRecord rec = std::move(*rec_opt);
          if (rec.is_unique_non_null) {
            auto dup_res = txn->HasPendingStatementWrite(rec.key);
            if (!dup_res.ok()) {
              return dup_res.status();
            }
            if (dup_res.value()) {
              return Status::Errorf(
                  SqlState::UNIQUE_VIOLATION,
                  "could not create unique index \"{}\": duplicate key value",
                  idx.index_name);
            }
          }
          if (Status st = txn->BufferPut(rec.key, std::move(rec.val),
                                         WriteIntent::INSERT);
              !st.ok()) {
            return st;
          }
        }
      }
    }

    if (!iter->status().ok()) {
      return iter->status();
    }
  }  // Destroy `TxnIterator` strictly before `CommitStatement()`.

  if (Status st = catalog->StageTableMutationInTxn(
          txn, std::make_shared<const TableCatalogEntry>(std::move(new_tbl)),
          flags);
      !st.ok()) {
    return st;
  }

  if (Status st = txn->CommitStatement(); !st.ok()) {
    return st;
  }
  if (stats != nullptr) {
    stats->full_rewrite = true;
    stats->rows_rewritten += rows_rewritten;
  }
  return Status::Ok();
}

// Two-stage spill-backed streaming rewrite used when PK logical key bytes
// change (`ADD PRIMARY KEY`, `DROP PRIMARY KEY`, `DROP COLUMN <pk> CASCADE`,
// `ADD COLUMN ... PRIMARY KEY`, or `ALTER COLUMN <pk> TYPE`):
//   - Stage 1: Streams `old_tbl`, transforms rows, spools `(new_pk_key,
//     new_encoded_row)` to `SpillableRowStream`, tombstones every `old_pk_key`,
//     and calls `CommitStatement()` (inside `kInternalSp` / implicit txn).
//   - Stage 2: Rewinds `SpillableRowStream`, checks `HasPendingStatementWrite`
//     for duplicate PK (`23505`, immune to old-vs-new key swaps), writes new
//     base rows and fresh secondary/unique index entries (with `23505` checks),
//     stages `new_tbl`, and calls `CommitStatement()`.
Status StreamRewritePkChangingTable(
    const TableCatalogEntry& old_tbl, TableCatalogEntry new_tbl,
    const std::function<Result<std::vector<Value>>(std::span<const Value>)>&
        transform_row,
    Catalog* catalog, Transaction* txn, const ExecContext* exec_ctx,
    AlterTableExecStats* stats) {
  TableOverlayMutationFlags flags;
  if (Status st =
          PrepareFullRewriteCatalogAndFlags(old_tbl, &new_tbl, &flags, catalog);
      !st.ok()) {
    return st;
  }

  std::vector<LogicalType> old_full_types;
  std::vector<uint32_t> old_full_indices;
  std::vector<LogicalType> old_user_types;
  BuildTableTypes(old_tbl, &old_full_types, &old_full_indices, &old_user_types);

  std::vector<LogicalType> new_full_types;
  std::vector<uint32_t> new_full_indices;
  std::vector<LogicalType> new_user_types;
  BuildTableTypes(new_tbl, &new_full_types, &new_full_indices, &new_user_types);

  std::vector<CompiledInlineIndex> new_inline_idxs;
  if (!new_tbl.indexes.empty()) {
    auto bound_res = Binder::BindTableInlineIndexes(
        new_tbl, ColumnBinding::kInvalidTableIndex, exec_ctx->CatalogView());
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    auto phys_res = LowerSimpleInlineIndexes(bound_res.value());
    if (!phys_res.ok()) {
      return phys_res.status();
    }
    new_inline_idxs = std::move(phys_res).value();
  }

  SpillableRowStream row_stream(exec_ctx);

  const uint32_t read_sid =
      old_tbl.effective_storage_id_for_read_ts(txn->read_ts());
  const uint32_t write_sid = new_tbl.effective_storage_id();
  // `ALTER TABLE` holds `ACCESS_EXCLUSIVE` MDL and already rejected post-
  // snapshot writes under RR/SER (while RC refreshed `read_ts` before DDL), so
  // `read_sid` and `write_sid` always match and `iter->LogicalKey()` writes
  // directly into `write_sid`'s physical keyspace.
  assert(read_sid == write_sid);
  txn->RecordStorageTableMapping(read_sid, old_tbl.table_id);
  txn->RecordStorageTableMapping(write_sid, new_tbl.table_id);

  std::vector<uint32_t> new_col_ids;
  new_col_ids.reserve(new_tbl.columns.size());
  for (const ColumnDef& col : new_tbl.columns) {
    new_col_ids.push_back(col.col_id);
  }
  const TxnToastResolver toast_resolver(txn, /*include_statement=*/false,
                                        kOlapScanReadOptions);
  std::vector<ExternalToastPointer> old_ptrs;

  // --- Stage 1: Transform, spool new rows, and tombstone old PK keys ---
  {
    auto iter = txn->ScanPrefix(KeyCodec::EncodeTablePrefix(read_sid),
                                kOlapScanReadOptions);
    if (!iter) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "ALTER TABLE failed to open PK-rewrite scan iterator");
    }

    std::vector<Value> pk_vals;
    uint64_t rows_scanned = 0;

    for (; iter->Valid(); iter->Next()) {
      if (exec_ctx != nullptr &&
          (rows_scanned++ % ddl::kDdlCancelCheckStride) == 0) {
        if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
          return st;
        }
      }

      const std::string_view old_raw = iter->Value();
      auto dec = DecodeTableRow(old_tbl, old_raw, old_full_types,
                                old_full_indices, &toast_resolver);
      if (!dec.ok()) {
        return dec.status();
      }

      old_ptrs.clear();
      if (Status st =
              ToastCodec::ExtractExternalToastPointers(old_raw, &old_ptrs);
          !st.ok()) {
        return st;
      }

      auto new_row_res = transform_row(dec.value());
      if (!new_row_res.ok()) {
        return new_row_res.status();
      }
      const std::vector<Value>& new_row = new_row_res.value();

      std::string new_pk_key =
          detail::EncodePkFromRowValues(new_tbl, new_row, &pk_vals);
      auto enc_res = ToastCodec::EncodeRowWithToast(
          new_tbl.schema_version, write_sid, new_col_ids, new_row,
          new_tbl.toast_options, txn->storage_access());
      if (!enc_res.ok()) {
        return enc_res.status();
      }
      ToastEncodedRow& enc = enc_res.value();
      for (auto& [bk, bv] : enc.new_blobs) {
        if (Status st = txn->BufferPut(std::move(bk), std::move(bv),
                                       WriteIntent::INSERT);
            !st.ok()) {
          return st;
        }
      }
      for (const ExternalToastPointer& ptr : old_ptrs) {
        if (Status st = txn->BufferDelete(ptr.BlobKey()); !st.ok()) {
          return st;
        }
      }

      if (Status st = row_stream.Append(std::move(new_pk_key),
                                        std::move(enc.encoded_row));
          !st.ok()) {
        return st;
      }

      if (Status st = txn->BufferDelete(std::string(iter->LogicalKey()));
          !st.ok()) {
        return st;
      }
    }

    if (!iter->status().ok()) {
      return iter->status();
    }
  }  // Destroy `TxnIterator` strictly before `CommitStatement()`.

  // Commit Stage-1 tombstones inside `kInternalSp` / implicit txn so Stage 2
  // starts with an empty `stmt_write_set_` for collision-free `23505` checks.
  if (Status st = txn->CommitStatement(); !st.ok()) {
    return st;
  }

  // --- Stage 2: Stream spooled rows, verify PK/UNIQUE, and write new keys ---
  if (Status st = row_stream.RewindForRead(); !st.ok()) {
    return st;
  }

  const std::string pk_name = new_tbl.EffectivePkName();
  std::string new_pk_key;
  std::string new_encoded_row;
  std::vector<Value> pk_vals;
  uint64_t rows_written = 0;

  for (;;) {
    if (exec_ctx != nullptr &&
        (rows_written % ddl::kDdlCancelCheckStride) == 0) {
      if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    auto next_res = row_stream.Next(&new_pk_key, &new_encoded_row);
    if (!next_res.ok()) {
      return next_res.status();
    }
    if (!next_res.value()) {
      break;
    }
    ++rows_written;

    auto pk_dup_res = txn->HasPendingStatementWrite(new_pk_key);
    if (!pk_dup_res.ok()) {
      return pk_dup_res.status();
    }
    if (pk_dup_res.value()) {
      return Status::Errorf(
          SqlState::UNIQUE_VIOLATION,
          "could not create unique index \"{}\": duplicate key value",
          pk_name.empty() ? (new_tbl.table_name + "_pkey") : pk_name);
    }

    if (!new_tbl.indexes.empty()) {
      auto dec = DecodeTableRow(new_tbl, new_encoded_row, new_full_types,
                                new_full_indices, &toast_resolver);
      if (!dec.ok()) {
        return dec.status();
      }
      const std::vector<Value>& row = dec.value();
      (void)detail::EncodePkFromRowValues(new_tbl, row, &pk_vals);

      DataChunk reusable_idx_chunk;
      for (const IndexCatalogEntry& idx : new_tbl.indexes) {
        if (!idx.IsInlineIndex()) {
          continue;
        }
        if (idx.IsGin()) {
          const CompiledInlineIndex* compiled =
              FindCompiledInlineIndex(new_inline_idxs, idx.index_id);
          if (compiled == nullptr) {
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                "StreamRewritePkChangingTable: missing CompiledInlineIndex for "
                "GIN index");
          }
          auto keys_res = EvalGinIndexKeys(*compiled, new_user_types, row,
                                           exec_ctx, &reusable_idx_chunk);
          if (!keys_res.ok()) {
            return keys_res.status();
          }
          for (const std::string& gk : keys_res.value()) {
            if (Status st = txn->BufferPut(
                    KeyCodec::EncodeGinIndexKey(write_sid, idx.index_id, gk,
                                                pk_vals),
                    std::string{}, WriteIntent::INSERT);
                !st.ok()) {
              return st;
            }
          }
          continue;
        }
        std::optional<detail::EncodedIndexRecord> rec_opt;
        if (const CompiledInlineIndex* compiled =
                FindCompiledInlineIndex(new_inline_idxs, idx.index_id);
            compiled != nullptr && !compiled->IsPlainBtree()) {
          auto eval_res = EvalBtreeIndexRecord(*compiled, write_sid,
                                               new_user_types, row, pk_vals,
                                               exec_ctx, &reusable_idx_chunk);
          if (!eval_res.ok()) {
            return eval_res.status();
          }
          rec_opt = std::move(eval_res).value();
        } else {
          rec_opt =
              detail::EncodeIndexRecordFromRow(write_sid, idx, row, pk_vals);
        }
        if (!rec_opt.has_value()) {
          continue;
        }
        detail::EncodedIndexRecord rec = std::move(*rec_opt);
        if (rec.is_unique_non_null) {
          auto dup_res = txn->HasPendingStatementWrite(rec.key);
          if (!dup_res.ok()) {
            return dup_res.status();
          }
          if (dup_res.value()) {
            return Status::Errorf(
                SqlState::UNIQUE_VIOLATION,
                "could not create unique index \"{}\": duplicate key value",
                idx.index_name);
          }
        }
        if (Status st = txn->BufferPut(rec.key, std::move(rec.val),
                                       WriteIntent::INSERT);
            !st.ok()) {
          return st;
        }
      }
    }

    if (Status st =
            txn->BufferPut(std::move(new_pk_key), std::move(new_encoded_row),
                           WriteIntent::INSERT);
        !st.ok()) {
      return st;
    }
  }

  if (Status st = catalog->StageTableMutationInTxn(
          txn, std::make_shared<const TableCatalogEntry>(std::move(new_tbl)),
          flags);
      !st.ok()) {
    return st;
  }

  if (Status st = txn->CommitStatement(); !st.ok()) {
    return st;
  }
  if (stats != nullptr) {
    stats->full_rewrite = true;
    stats->rows_rewritten += rows_written;
    if (row_stream.spilled()) {
      stats->spilled = true;
    }
  }
  return Status::Ok();
}

}  // namespace rocksql::ddl::alter_detail
