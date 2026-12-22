// =============================================================================
// execution/operators/append_only_write_buffer.cpp — Adaptive Dual-Path Write
//                                                    Buffer for `USING pax`
// =============================================================================

#include "execution/operators/append_only_write_buffer.hpp"

#include <algorithm>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/catalog_types.hpp"
#include "columnar/columnar_manager.hpp"
#include "common/base/config.hpp"
#include "execution/exec_context.hpp"
#include "execution/operators/cagg_dirty_hook.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"
#include "storage/toast_codec.hpp"
#include "txn/txn.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

// Default soft ceiling on per-buffer buffered bytes before flushing buffered
// rows to `S_stage` when `work_mem` is larger (8 MiB, matching spec §3.3).
constexpr uint64_t kMaxSingleBufferStageBytes = 8ULL * 1024ULL * 1024ULL;

// Number of monotonic hidden `_rowid`s reserved per refill while streaming in
// `DIRECT_PAX` mode to amortize sequence-counter atomic increments.
constexpr uint64_t kDirectPaxRowIdBatchSize = 256;

// Deterministic fault-injection hook for real `SIGKILL` crash-recovery tests.
// Reads `ROCKSQL_TEST_APPEND_ONLY_CRASH_POINT` (never active in production).
void MaybeTriggerAppendOnlyCrashPoint(std::string_view point_name) noexcept {
  const char* env_val = std::getenv("ROCKSQL_TEST_APPEND_ONLY_CRASH_POINT");
  if (env_val != nullptr && std::string_view(env_val) == point_name) {
    std::raise(SIGKILL);
  }
}

[[nodiscard]] uint64_t EstimateBufferedRowBytes(
    std::span<const Value> user_row) noexcept {
  uint64_t bytes =
      sizeof(std::vector<Value>) + user_row.size() * sizeof(Value) + 32u;
  for (const Value& v : user_row) {
    if (v.IsNull()) {
      continue;
    }
    switch (v.Type().id) {
      case TypeId::TEXT:
        bytes += v.GetText().size();
        break;
      case TypeId::BYTEA:
        bytes += v.GetBytea().size();
        break;
      case TypeId::JSONB:
        bytes += v.GetJsonb().size();
        break;
      case TypeId::JSONPATH:
        bytes += v.GetJsonpath().size();
        break;
      case TypeId::VECTOR:
        bytes += v.GetVectorBytes().size();
        break;
      case TypeId::GEOMETRY:
        bytes += v.GetGeometryBytes().size();
        break;
      default:
        break;
    }
  }
  return bytes;
}

}  // namespace

AppendOnlyWriteBuffer::AppendOnlyWriteBuffer(
    std::shared_ptr<const TableCatalogEntry> table, Transaction* txn,
    Catalog* catalog, const ExecContext* exec_ctx)
    : table_(std::move(table)),
      txn_(txn),
      catalog_(catalog),
      exec_ctx_(exec_ctx),
      mem_tracker_(MakeOperatorPool(exec_ctx,
                                    (exec_ctx != nullptr)
                                        ? exec_ctx->config.work_mem_bytes
                                        : kDefaultWorkMemBytes,
                                    /*is_spillable=*/true)),
      direct_write_min_rows_((exec_ctx != nullptr)
                                 ? exec_ctx->config.pax_direct_write_min_rows
                                 : kDefaultPaxDirectWriteMinRows) {
  const uint64_t work_mem =
      (exec_ctx != nullptr && exec_ctx->config.work_mem_bytes > 0)
          ? exec_ctx->config.work_mem_bytes
          : kDefaultWorkMemBytes;
  stage_flush_byte_cap_ = std::min(work_mem, kMaxSingleBufferStageBytes);

  if (table_ != nullptr) {
    full_col_ids_.reserve(table_->columns.size());
    for (const ColumnDef& col : table_->columns) {
      full_col_ids_.push_back(col.col_id);
    }
  }
}

AppendOnlyWriteBuffer::~AppendOnlyWriteBuffer() noexcept {
  if (mode_ != Mode::FINALIZED) {
    Abort();
  }
}

uint32_t AppendOnlyWriteBuffer::ResolveActiveStageStorageId() const noexcept {
  if (table_ == nullptr) {
    return 0;
  }
  const uint32_t fallback_sid = table_->effective_storage_id();
  if (catalog_ == nullptr) {
    return fallback_sid;
  }

  const uint32_t committed_sid =
      catalog_->CurrentActiveStorageId(table_->table_id);
  if (committed_sid == 0) {
    // Table was created inside this uncommitted transaction.
    return fallback_sid;
  }

  // If this transaction itself ran `TRUNCATE TABLE` on `committed_sid`, the
  // locally staged `table_->effective_storage_id()` supersedes `committed_sid`.
  if (txn_ != nullptr) {
    for (const TxnDdlJournal::DroppedDataPrefix& pref :
         txn_->ddl_journal().dropped_data_prefixes()) {
      if (pref.kind == TxnDdlJournal::DroppedPrefixKind::TABLE &&
          pref.table_id == committed_sid) {
        return fallback_sid;
      }
    }
  }

  // Otherwise route to the latest committed `S_stage` prefix so `REPEATABLE
  // READ` / `SERIALIZABLE` small inserts survive concurrent background
  // `FlushStagingToPax` swaps (`S_old -> S_new`) with zero `40001` aborts and
  // zero writes landing in a deferred-dropped `S_old` prefix.
  return committed_sid;
}

void AppendOnlyWriteBuffer::ReleaseBufferedRows() noexcept {
  buffered_rows_.clear();
  buffered_rows_.shrink_to_fit();
  buffered_bytes_ = 0;
  if (tracked_bytes_ > 0) {
    mem_tracker_.Release(tracked_bytes_);
    tracked_bytes_ = 0;
  }
}

Result<int64_t> AppendOnlyWriteBuffer::NextBatchedRowId() {
  if (rowid_cursor_ >= rowid_end_) {
    auto range_res = catalog_->AllocateRowIdRange(
        table_->table_id, kDirectPaxRowIdBatchSize, txn_);
    if (!range_res.ok()) {
      return range_res.status();
    }
    rowid_cursor_ = range_res.value();
    rowid_end_ = rowid_cursor_ + static_cast<int64_t>(kDirectPaxRowIdBatchSize);
  }
  return rowid_cursor_++;
}

Status AppendOnlyWriteBuffer::AppendRowToDirectStream(
    std::span<const Value> user_row) {
  auto rid_res = NextBatchedRowId();
  if (!rid_res.ok()) {
    return rid_res.status();
  }
  const int64_t rid = rid_res.value();

  std::vector<Value> full_row;
  full_row.reserve(user_row.size() + 1u);
  full_row.assign(user_row.begin(), user_row.end());
  full_row.push_back(Value::MakeInt8(rid));

  std::string pk_bytes;
  KeyCodec::EncodeValueAsc(Value::MakeInt8(rid), &pk_bytes);
  return stream_->AppendRow(pk_bytes, full_row);
}

Status AppendOnlyWriteBuffer::PromoteToDirectPax() {
  if (table_ == nullptr || txn_ == nullptr || catalog_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "AppendOnlyWriteBuffer::PromoteToDirectPax: null context");
  }
  ColumnarManager* col_mgr =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.columnar_manager : nullptr;
  if (col_mgr == nullptr || table_->pax_ledger_artifact_id == 0) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "AppendOnlyWriteBuffer::PromoteToDirectPax: missing ColumnarManager or "
        "pax_ledger_artifact_id");
  }

  RootMemoryPool* pool =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.memory_pool : nullptr;
  auto stream_res = col_mgr->OpenAppendOnlySegmentStream(
      table_, table_->pax_ledger_artifact_id, pool);
  if (!stream_res.ok()) {
    return stream_res.status();
  }
  stream_ = std::move(stream_res).value();

  // Drain all previously buffered rows into the PAX stream using one batched
  // monotonic `_rowid` allocation so ordering matches input order exactly.
  if (!buffered_rows_.empty()) {
    auto first_rid_res = catalog_->AllocateRowIdRange(
        table_->table_id, buffered_rows_.size(), txn_);
    if (!first_rid_res.ok()) {
      stream_->AbortAndUnlinkAll();
      stream_.reset();
      return first_rid_res.status();
    }

    int64_t rid = first_rid_res.value();
    std::vector<Value> full_row;
    std::string pk_bytes;

    for (std::vector<Value>& urow : buffered_rows_) {
      full_row.clear();
      full_row.reserve(urow.size() + 1u);
      for (Value& v : urow) {
        full_row.push_back(std::move(v));
      }
      full_row.push_back(Value::MakeInt8(rid));

      pk_bytes.clear();
      KeyCodec::EncodeValueAsc(Value::MakeInt8(rid), &pk_bytes);
      if (Status st = stream_->AppendRow(pk_bytes, full_row); !st.ok()) {
        stream_->AbortAndUnlinkAll();
        stream_.reset();
        ReleaseBufferedRows();
        return st;
      }
      ++rid;
    }
    ReleaseBufferedRows();
  }

  mode_ = Mode::DIRECT_PAX;
  did_promote_to_direct_pax_ = true;
  return Status::Ok();
}

Status AppendOnlyWriteBuffer::AppendValidatedRow(
    std::span<const Value> user_row) {
  if (mode_ == Mode::FINALIZED || mode_ == Mode::ABORTED) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "AppendOnlyWriteBuffer::AppendValidatedRow called on closed buffer");
  }

  if (mode_ == Mode::DIRECT_PAX) {
    if (Status st = AppendRowToDirectStream(user_row); !st.ok()) {
      return st;
    }
    detail::RecordCaggDirtyTableRow(txn_, catalog_, *table_, user_row);
    ++total_rows_;
    return Status::Ok();
  }

  // `pax_direct_write_min_rows == 0` forces immediate Direct-to-PAX streaming
  // starting from the very first row (zero `S_stage` writes).
  if (direct_write_min_rows_ == 0) {
    if (Status st = PromoteToDirectPax(); !st.ok()) {
      return st;
    }
    if (Status st = AppendRowToDirectStream(user_row); !st.ok()) {
      return st;
    }
    detail::RecordCaggDirtyTableRow(txn_, catalog_, *table_, user_row);
    ++total_rows_;
    return Status::Ok();
  }

  // Buffer the validated row in memory under `OperatorMemoryPool`.
  const uint64_t est_bytes = EstimateBufferedRowBytes(user_row);
  if (!mem_tracker_.TryReserve(est_bytes)) {
    // Reaching `OperatorMemoryPool` capacity during `BUFFERING` (e.g., wide-row
    // bulk `INSERT ... SELECT` / `COPY FROM` filling `work_mem` before 4,096
    // rows): promote directly into streaming `DIRECT_PAX` (releasing buffered
    // RAM) so bulk wide-row loads write zero payloads to `cf_data` / `cf_blob`.
    if (!buffered_rows_.empty()) {
      if (Status st = PromoteToDirectPax(); !st.ok()) {
        return st;
      }
      return AppendValidatedRow(user_row);
    }
    mem_tracker_.Reserve(est_bytes);
  }
  tracked_bytes_ += est_bytes;
  buffered_bytes_ += est_bytes;

  std::vector<Value> copy;
  copy.assign(user_row.begin(), user_row.end());
  detail::RecordCaggDirtyTableRow(txn_, catalog_, *table_, copy);
  buffered_rows_.push_back(std::move(copy));
  ++total_rows_;

  // Crossed `pax_direct_write_min_rows` or the per-buffer resident byte cap
  // (e.g., wide-row bulk `INSERT ... SELECT` / `COPY FROM` reaching 8 MiB
  // before 4,096 rows): promote directly into streaming Direct-to-PAX so bulk
  // wide-row loads write zero payloads to RocksDB `cf_data` / `cf_blob`.
  if (total_rows_ >= direct_write_min_rows_ ||
      (stage_flush_byte_cap_ > 0 && buffered_bytes_ >= stage_flush_byte_cap_)) {
    return PromoteToDirectPax();
  }

  return Status::Ok();
}

Status AppendOnlyWriteBuffer::FlushToStageIfBuffering() {
  if (mode_ != Mode::BUFFERING || buffered_rows_.empty()) {
    return Status::Ok();
  }
  if (table_ == nullptr || txn_ == nullptr || catalog_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "AppendOnlyWriteBuffer::FlushToStageIfBuffering: null context");
  }

  const uint32_t write_sid = ResolveActiveStageStorageId();
  txn_->RecordStorageTableMapping(write_sid, table_->table_id);

  auto first_rid_res = catalog_->AllocateRowIdRange(
      table_->table_id, buffered_rows_.size(), txn_);
  if (!first_rid_res.ok()) {
    return first_rid_res.status();
  }

  const bool has_toast = table_->HasToastEligibleColumn();
  int64_t rid = first_rid_res.value();
  std::vector<Value> full_row;
  std::vector<Value> pk_vals(1);

  for (std::vector<Value>& urow : buffered_rows_) {
    full_row.clear();
    full_row.reserve(urow.size() + 1u);
    for (Value& v : urow) {
      full_row.push_back(std::move(v));
    }
    full_row.push_back(Value::MakeInt8(rid));
    pk_vals[0] = Value::MakeInt8(rid);

    std::string pk_key = KeyCodec::EncodeTableLogicalKey(write_sid, pk_vals);
    std::string encoded_row;

    if (has_toast) {
      // Externalize out-of-line blobs strictly under `write_sid` (not stale
      // `table_->effective_storage_id()`) so a deferred drop of `S_stage_old`
      // never reclaims live blobs written after a concurrent swap.
      auto enc_res = ToastCodec::EncodeRowWithToast(
          table_->schema_version, write_sid, full_col_ids_, full_row,
          table_->toast_options, txn_->storage_access());
      if (!enc_res.ok()) {
        return enc_res.status();
      }
      ToastEncodedRow toast_enc = std::move(enc_res).value();
      for (auto& [blob_key, blob_payload] : toast_enc.new_blobs) {
        if (Status bst =
                txn_->BufferPut(std::move(blob_key), std::move(blob_payload),
                                WriteIntent::INSERT);
            !bst.ok()) {
          return bst;
        }
      }
      encoded_row = std::move(toast_enc.encoded_row);
    } else {
      encoded_row = RowCodec::EncodeLiveRow(table_->schema_version, full_row);
    }

    if (Status pst = txn_->BufferPut(std::move(pk_key), std::move(encoded_row),
                                     WriteIntent::INSERT);
        !pst.ok()) {
      return pst;
    }

    ++rid;
  }

  ReleaseBufferedRows();
  return Status::Ok();
}

Status AppendOnlyWriteBuffer::Finalize() {
  if (mode_ == Mode::FINALIZED) {
    return Status::Ok();
  }
  if (mode_ == Mode::ABORTED) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "AppendOnlyWriteBuffer::Finalize called on aborted buffer");
  }

  if (mode_ == Mode::BUFFERING) {
    if (Status st = FlushToStageIfBuffering(); !st.ok()) {
      Abort();
      return st;
    }
    mode_ = Mode::FINALIZED;
    return Status::Ok();
  }

  // `mode_ == Mode::DIRECT_PAX`: finish and fsync all `.pax` segments, then
  // stage `REGISTER_SEGMENT` records into `TxnPaxWriteBuffer`.
  if (stream_ == nullptr) {
    mode_ = Mode::FINALIZED;
    return Status::Ok();
  }

  auto built_res = stream_->FinishAll();
  stream_.reset();
  if (!built_res.ok()) {
    mode_ = Mode::ABORTED;
    return built_res.status();
  }

  std::vector<BuiltColdSegment> segments = std::move(built_res).value();
  const uint32_t active_sid = ResolveActiveStageStorageId();

  for (size_t i = 0; i < segments.size(); ++i) {
    BuiltColdSegment& seg = segments[i];
    StagedPaxSegmentOp op;
    op.op = PaxLedgerOpKind::REGISTER_SEGMENT;
    op.artifact_id = table_->pax_ledger_artifact_id;
    op.segment_id = seg.segment_id;
    op.table_id = table_->table_id;
    op.storage_id = active_sid;
    op.pax_filename = std::move(seg.pax_filename);
    op.staging_file_path = seg.full_path;
    op.row_count = seg.meta.total_rows;
    op.file_size_bytes = seg.meta.file_size_bytes;
    op.is_sorted = seg.meta.is_sorted;
    op.uses_ledger_commit_ts = true;
    op.order_by_col_id = seg.meta.order_by_col_id;
    op.min_order_key = std::move(seg.meta.min_order_key);
    op.max_order_key = std::move(seg.meta.max_order_key);
    op.schema_version = table_->schema_version;

    if (Status st = txn_->StagePaxSegmentOp(std::move(op)); !st.ok()) {
      // Unlink this and all remaining un-staged segments; already-staged
      // segments are owned by `TxnPaxWriteBuffer` and unlinked on rollback.
      std::error_code ec;
      for (size_t j = i; j < segments.size(); ++j) {
        if (!segments[j].full_path.empty()) {
          fs::remove(segments[j].full_path, ec);
        }
      }
      mode_ = Mode::ABORTED;
      return st;
    }
  }

  MaybeTriggerAppendOnlyCrashPoint("direct_pax_before_commit");

  mode_ = Mode::FINALIZED;
  return Status::Ok();
}

void AppendOnlyWriteBuffer::Abort() noexcept {
  if (stream_ != nullptr) {
    stream_->AbortAndUnlinkAll();
    stream_.reset();
  }
  ReleaseBufferedRows();
  mode_ = Mode::ABORTED;
}

}  // namespace rocksql
