// =============================================================================
// txn/txn_commit_barrier.cpp — Large-Txn Chunked Commit & Barrier DDL Commit
// =============================================================================
//
// Implements:
//   - Manifest-backed chunked streaming commit for spilled large transactions
//     (`CommitChunkedWriteStream`, `ExecuteLargeTxnChunkedCommit`) plus
//     crash-safe rollback & startup recovery (`RollbackPendingLargeTxn`,
//     `RecoverPendingLargeTxns`).
//   - Exclusive barrier commit for transactional DDL (`ExecuteBarrierDdlCommit`)
//     coordinating catalog commit participants and atomic watermark publication.
// =============================================================================

#include "txn/txn_manager.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/base/binary_codec.hpp"
#include "common/obs/blocking_wait_scope.hpp"
#include "common/obs/flight_recorder.hpp"
#include "common/obs/logging.hpp"
#include "common/obs/session_activity.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/active_txn_registry.hpp"
#include "txn/lock_manager.hpp"
#include "txn/ssi_manager.hpp"
#include "txn/txn_manager_internal.hpp"

namespace rocksql {
namespace {

constexpr std::string_view kPendingLargeTxnPrefix = "pending_large_txn:";

// Formats `"pending_large_txn:<20-digit zero-padded ts>:"` for prefix scanning
// every manifest chunk belonging to `commit_ts`.
std::string PendingLargeTxnPrefixForTs(uint64_t commit_ts) {
  char buf[64];
  const int n = std::snprintf(buf, sizeof(buf), "pending_large_txn:%020llu:",
                              static_cast<unsigned long long>(commit_ts));
  return std::string(buf, static_cast<size_t>(n));
}

// Formats `"pending_large_txn:<20-digit zero-padded ts>:<10-digit chunk_idx>"`
// stored in `cf_sys` atomically alongside each intermediate chunk's UDT writes.
std::string PendingLargeTxnChunkKey(uint64_t commit_ts, size_t chunk_idx) {
  char buf[64];
  const int n =
      std::snprintf(buf, sizeof(buf), "pending_large_txn:%020llu:%010zu",
                    static_cast<unsigned long long>(commit_ts), chunk_idx);
  return std::string(buf, static_cast<size_t>(n));
}

bool ParsePendingLargeTxnKey(std::string_view key, uint64_t* commit_ts_out,
                             size_t* chunk_idx_out) noexcept {
  if (!key.starts_with(kPendingLargeTxnPrefix)) {
    return false;
  }
  const std::string_view rest = key.substr(kPendingLargeTxnPrefix.size());
  const size_t sep = rest.find(':');
  if (sep == std::string_view::npos || sep == 0 || sep + 1 >= rest.size()) {
    return false;
  }

  const std::string_view ts_part = rest.substr(0, sep);
  const std::string_view idx_part = rest.substr(sep + 1);

  uint64_t ts = 0;
  const auto ts_res =
      std::from_chars(ts_part.data(), ts_part.data() + ts_part.size(), ts);
  if (ts_res.ec != std::errc{} ||
      ts_res.ptr != ts_part.data() + ts_part.size()) {
    return false;
  }

  size_t idx = 0;
  const auto idx_res =
      std::from_chars(idx_part.data(), idx_part.data() + idx_part.size(), idx);
  if (idx_res.ec != std::errc{} ||
      idx_res.ptr != idx_part.data() + idx_part.size()) {
    return false;
  }

  if (commit_ts_out != nullptr) {
    *commit_ts_out = ts;
  }
  if (chunk_idx_out != nullptr) {
    *chunk_idx_out = idx;
  }
  return true;
}

// Manifest binary format:
//   [uint32_t count (4B BE)]
//   repeated `count` times:
//     [uint32_t key_len (4B BE)][raw logical key bytes]
// Records BOTH `PutUdt` and `DeleteUdt` keys across `cf_data` and `cf_index`
// so rollback never misses deletion tombstones.
void ResetChunkKeyManifest(std::string* manifest, uint32_t* count) {
  manifest->clear();
  manifest->resize(sizeof(uint32_t), '\0');
  *count = 0;
}

void AppendKeyToManifest(std::string* manifest, uint32_t* count,
                         std::string_view logical_key) {
  binary_codec::AppendU32Be(manifest,
                            static_cast<uint32_t>(logical_key.size()));
  manifest->append(logical_key.data(), logical_key.size());
  ++(*count);
}

void FinalizeManifestCount(std::string* manifest, uint32_t count) {
  assert(manifest->size() >= sizeof(uint32_t));
  (*manifest)[0] = static_cast<char>((count >> 24) & 0xFFu);
  (*manifest)[1] = static_cast<char>((count >> 16) & 0xFFu);
  (*manifest)[2] = static_cast<char>((count >> 8) & 0xFFu);
  (*manifest)[3] = static_cast<char>(count & 0xFFu);
}

Status DecodeChunkKeyManifest(
    std::string_view payload,
    const std::function<Status(std::string_view)>& on_key) {
  if (payload.size() < sizeof(uint32_t)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "pending_large_txn manifest truncated before key count");
  }
  const uint32_t count = binary_codec::DecodeU32Be(payload.data());
  size_t pos = sizeof(uint32_t);

  for (uint32_t i = 0; i < count; ++i) {
    if (pos + sizeof(uint32_t) > payload.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "pending_large_txn manifest truncated before key length");
    }
    const uint32_t key_len = binary_codec::DecodeU32Be(payload.data() + pos);
    pos += sizeof(uint32_t);
    if (key_len > payload.size() - pos) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "pending_large_txn manifest truncated inside key payload");
    }
    if (Status st = on_key(payload.substr(pos, key_len)); !st.ok()) {
      return st;
    }
    pos += key_len;
  }

  if (pos != payload.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "pending_large_txn manifest contains unexpected trailing bytes");
  }
  return Status::Ok();
}

}  // namespace

// =============================================================================
// Large-Transaction Chunked Commit & Pending Crash Recovery
// =============================================================================

Status TxnManager::CommitChunkedWriteStream(
    const Transaction& txn, uint64_t commit_ts,
    const TxnDdlJournal* ddl_journal,
    const StorageWriteBatch* ddl_final_meta_batch,
    size_t* flushed_intermediate_chunks_out,
    std::atomic<bool>* pax_submitted_flag) {
  assert(flushed_intermediate_chunks_out != nullptr);
  *flushed_intermediate_chunks_out = 0;

  const uint64_t chunk_limit_bytes = (txn_buffer_config_.commit_chunk_bytes > 0)
                                         ? txn_buffer_config_.commit_chunk_bytes
                                         : kDefaultTxnCommitChunkBytes;

  StorageWriteBatch chunk_batch = engine_->NewWriteBatch();
  std::string chunk_key_manifest;
  uint32_t chunk_key_count = 0;
  ResetChunkKeyManifest(&chunk_key_manifest, &chunk_key_count);

  size_t chunk_idx = 0;
  size_t flushed_intermediate = 0;
  Status stream_status = Status::Ok();

  Status scan_st = txn.write_buffer_.ForEachCommittedWrite(
      [&](std::string_view logical_key, const WriteEntry& entry,
          std::optional<uint64_t> /*recorded_conflict_ts*/) -> bool {
        // `0x03` metadata writes are staged exclusively into
        // `ddl_final_meta_batch` and written atomically in the final chunk.
        if (!logical_key.empty() &&
            static_cast<uint8_t>(logical_key[0]) == KeyCodec::kMetaPrefix) {
          return true;
        }
        if (ddl_journal != nullptr && ddl_journal->IsKeyDropped(logical_key)) {
          return true;
        }

        // Flush the accumulated batch as an intermediate chunk strictly BEFORE
        // appending the next surviving key so we always know at least one more
        // key belongs to a subsequent chunk (avoiding empty trailing chunks).
        if (chunk_batch.Count() > 0 &&
            chunk_batch.ApproximateDataSize() >= chunk_limit_bytes) {
          FinalizeManifestCount(&chunk_key_manifest, chunk_key_count);
          chunk_batch.PutSys(PendingLargeTxnChunkKey(commit_ts, chunk_idx),
                             chunk_key_manifest);

          Status chunk_st = InvokeLargeTxnChunkHook(chunk_idx);
          if (chunk_st.ok()) {
            chunk_st = engine_->WriteBatch(&chunk_batch, /*sync_wal=*/false);
          }
          if (!chunk_st.ok()) {
            stream_status = std::move(chunk_st);
            return false;
          }

          ++flushed_intermediate;
          *flushed_intermediate_chunks_out = flushed_intermediate;
          ++chunk_idx;

          chunk_batch.Clear();
          ResetChunkKeyManifest(&chunk_key_manifest, &chunk_key_count);
        }

        if (entry.is_delete) {
          chunk_batch.DeleteUdt(logical_key, commit_ts);
        } else {
          chunk_batch.PutUdt(logical_key, commit_ts, entry.value);
        }
        AppendKeyToManifest(&chunk_key_manifest, &chunk_key_count, logical_key);
        return true;
      });

  if (!stream_status.ok()) {
    return stream_status;
  }
  if (!scan_st.ok()) {
    return scan_st;
  }

  // Final atomic chunk: merges any remaining `0x01`/`0x02` mutations, ALL
  // pre-staged DDL `cf_meta` (`0x03`) & DDL `cf_sys` entries, the durable
  // `meta:last_commit_ts = commit_ts` watermark, and deletions for every
  // intermediate `pending_large_txn:<commit_ts>:*` manifest.
  if (ddl_final_meta_batch != nullptr && ddl_final_meta_batch->Count() > 0) {
    if (Status app_st = chunk_batch.AppendFrom(*ddl_final_meta_batch);
        !app_st.ok()) {
      return app_st;
    }
  }

  chunk_batch.PutSys(kLastCommitTsMetaKey,
                     txn_detail::EncodeUint64BE(commit_ts));
  for (size_t j = 0; j < flushed_intermediate; ++j) {
    chunk_batch.DeleteSys(PendingLargeTxnChunkKey(commit_ts, j));
  }

  Status final_st = InvokeLargeTxnChunkHook(chunk_idx);
  if (final_st.ok()) {
    if (pax_submitted_flag != nullptr) {
      pax_submitted_flag->store(true, std::memory_order_release);
    }
    final_st = engine_->WriteBatch(&chunk_batch, sync_wal_);
    if (sync_wal_) {
      stat_wal_sync_calls_.fetch_add(1, std::memory_order_relaxed);
    }
  }
  return final_st;
}

Status TxnManager::RollbackPendingLargeTxn(uint64_t pending_ts,
                                           uint64_t restore_ts) {
  if (pending_ts == 0 || restore_ts <= pending_ts) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "RollbackPendingLargeTxn invalid timestamps (pending_ts={}, "
        "restore_ts={})",
        pending_ts, restore_ts);
  }

  constexpr size_t kRollbackMultiGetBatchSize = 256;
  const uint64_t chunk_limit_bytes = (txn_buffer_config_.commit_chunk_bytes > 0)
                                         ? txn_buffer_config_.commit_chunk_bytes
                                         : kDefaultTxnCommitChunkBytes;

  StorageWriteBatch restore_batch = engine_->NewWriteBatch();
  size_t recovery_chunk_idx = 0;
  std::vector<std::string> manifest_keys;
  std::vector<std::string> key_batch;
  key_batch.reserve(kRollbackMultiGetBatchSize);

  std::vector<std::string_view> lookup_views;
  std::vector<std::optional<std::string>> prev_vals;
  std::vector<bool> prev_found;

  auto flush_key_batch = [&]() -> Status {
    if (key_batch.empty()) {
      return Status::Ok();
    }

    // Sort & deduplicate for `MultiGetAtTimestamp(..., sorted_input = true)`.
    std::sort(key_batch.begin(), key_batch.end());
    key_batch.erase(std::unique(key_batch.begin(), key_batch.end()),
                    key_batch.end());

    // Partition UDT keys (`cf_data`/`cf_index`/`cf_meta`) from non-UDT
    // `cf_blob` (`0x04`) keys:
    //   - UDT keys are restored to their pre-crash `pending_ts - 1` state.
    //   - `cf_blob` keys: if `cf_sys["blob_gc:<pending_ts><blob_key>"]` exists,
    //     the crashed txn tried to retire an existing live blob -> delete the
    //     marker so the live blob stays intact; otherwise the crashed txn wrote
    //     a brand-new uncommitted blob -> delete that orphan from `cf_blob`.
    lookup_views.clear();
    lookup_views.reserve(key_batch.size());
    std::vector<std::string_view> blob_keys;
    for (const std::string& k : key_batch) {
      if (KeyCodec::IsBlobKey(k)) {
        blob_keys.emplace_back(k);
      } else {
        lookup_views.emplace_back(k);
      }
    }

    auto maybe_flush_restore_batch = [&]() -> Status {
      if (restore_batch.Count() > 0 &&
          restore_batch.ApproximateDataSize() >= chunk_limit_bytes) {
        Status hook_st = InvokeRecoveryChunkHook(recovery_chunk_idx);
        if (hook_st.ok()) {
          hook_st = engine_->WriteBatch(&restore_batch, /*sync_wal=*/false);
        }
        if (!hook_st.ok()) {
          return hook_st;
        }
        ++recovery_chunk_idx;
        restore_batch.Clear();
      }
      return Status::Ok();
    };

    if (!lookup_views.empty()) {
      if (Status mg_st = engine_->MultiGetAtTimestamp(
              lookup_views, pending_ts - 1, &prev_vals,
              /*commit_ts_out=*/nullptr, &prev_found, kOlapScanReadOptions);
          !mg_st.ok()) {
        return mg_st;
      }

      for (size_t i = 0; i < lookup_views.size(); ++i) {
        if (Status fl_st = maybe_flush_restore_batch(); !fl_st.ok()) {
          return fl_st;
        }
        if (prev_found[i] && prev_vals[i].has_value()) {
          restore_batch.PutUdt(lookup_views[i], restore_ts, *prev_vals[i]);
        } else {
          restore_batch.DeleteUdt(lookup_views[i], restore_ts);
        }
      }
    }

    for (std::string_view bk : blob_keys) {
      if (Status fl_st = maybe_flush_restore_batch(); !fl_st.ok()) {
        return fl_st;
      }
      const std::string gc_key = RocksEngine::EncodeBlobGcKey(pending_ts, bk);
      auto gc_exists = engine_->GetSys(gc_key);
      if (!gc_exists.ok()) {
        return gc_exists.status();
      }
      if (gc_exists.value().has_value()) {
        // Keep `blob_gc:<pending_ts_BE><bk>` intact across intermediate restore
        // chunks so a repeated crash mid-recovery never mistakes this live
        // committed blob for an uncommitted orphan. All `pending_ts` GC
        // markers are deleted atomically in the final `sync_wal = true` batch.
        continue;
      }
      restore_batch.DeleteBlobImmediate(bk);
    }

    key_batch.clear();
    return Status::Ok();
  };

  // Stream every `cf_sys["pending_large_txn:<pending_ts>:*"]` manifest in
  // ascending chunk order, bounding key-lookup and restore-batch memory.
  const std::string prefix = PendingLargeTxnPrefixForTs(pending_ts);
  {
    auto it = engine_->NewSysPrefixIterator(prefix);
    for (it->Seek(prefix); it->Valid(); it->Next()) {
      const std::string_view mkey = it->Key();
      if (!mkey.starts_with(prefix)) {
        break;
      }
      manifest_keys.emplace_back(mkey.data(), mkey.size());

      Status dec_st = DecodeChunkKeyManifest(
          it->Value(), [&](std::string_view logical_key) -> Status {
            key_batch.emplace_back(logical_key.data(), logical_key.size());
            if (key_batch.size() >= kRollbackMultiGetBatchSize) {
              return flush_key_batch();
            }
            return Status::Ok();
          });
      if (!dec_st.ok()) {
        return dec_st;
      }
    }
    if (!it->status().ok()) {
      return it->status();
    }
  }

  if (Status tail_st = flush_key_batch(); !tail_st.ok()) {
    return tail_st;
  }

  // Final atomic restore batch: persists remaining restorations, advances
  // `meta:last_commit_ts = restore_ts`, deletes every `blob_gc:<pending_ts>:*`
  // marker written by the aborted transaction, and deletes all pending
  // manifests with `sync_wal = true`. Leaving both `blob_gc` markers and
  // manifests untouched until this final batch guarantees 100% idempotence
  // across repeated crashes during recovery.
  restore_batch.PutSys(kLastCommitTsMetaKey,
                       txn_detail::EncodeUint64BE(restore_ts));
  {
    const std::string gc_prefix = RocksEngine::EncodeBlobGcKey(pending_ts, "");
    auto gc_it = engine_->NewSysPrefixIterator(gc_prefix);
    for (gc_it->Seek(gc_prefix); gc_it->Valid(); gc_it->Next()) {
      const std::string_view gk = gc_it->Key();
      if (!gk.starts_with(gc_prefix)) {
        break;
      }
      restore_batch.DeleteSys(gk);
    }
    if (!gc_it->status().ok()) {
      return gc_it->status();
    }
  }
  for (const std::string& mk : manifest_keys) {
    restore_batch.DeleteSys(mk);
  }

  Status final_st = InvokeRecoveryChunkHook(recovery_chunk_idx);
  if (final_st.ok()) {
    final_st = engine_->WriteBatch(&restore_batch, /*sync_wal=*/true);
  }
  return final_st;
}

Status TxnManager::RecoverPendingLargeTxns(uint64_t* recovered_ts) {
  assert(recovered_ts != nullptr);

  const auto t0 = std::chrono::steady_clock::now();
  std::set<uint64_t> active_pending_ts;
  std::vector<std::string> stale_manifest_keys;

  {
    auto it = engine_->NewSysPrefixIterator(kPendingLargeTxnPrefix);
    for (it->Seek(kPendingLargeTxnPrefix); it->Valid(); it->Next()) {
      const std::string_view key = it->Key();
      if (!key.starts_with(kPendingLargeTxnPrefix)) {
        break;
      }
      uint64_t pending_ts = 0;
      size_t chunk_idx = 0;
      if (!ParsePendingLargeTxnKey(key, &pending_ts, &chunk_idx)) {
        return Status::Errorf(SqlState::INTERNAL_ERROR,
                              "TxnManager recovery encountered malformed "
                              "pending_large_txn key: {}",
                              key);
      }
      if (pending_ts <= *recovered_ts) {
        stale_manifest_keys.emplace_back(key.data(), key.size());
      } else {
        active_pending_ts.insert(pending_ts);
      }
    }
    if (!it->status().ok()) {
      return it->status();
    }
  }

  // Defensively clean up any stale manifests whose `pending_ts <= recovered_ts`
  // (already committed transactions).
  if (!stale_manifest_keys.empty()) {
    StorageWriteBatch cleanup_batch = engine_->NewWriteBatch();
    for (const std::string& mk : stale_manifest_keys) {
      cleanup_batch.DeleteSys(mk);
    }
    if (Status st = engine_->WriteBatch(&cleanup_batch, /*sync_wal=*/true);
        !st.ok()) {
      return st;
    }
  }

  // Roll back every uncommitted pending large transaction in ascending
  // `pending_ts` order, advancing `*recovered_ts = restore_ts`.
  for (uint64_t pending_ts : active_pending_ts) {
    const uint64_t high = std::max(*recovered_ts, pending_ts);
    if (high == std::numeric_limits<uint64_t>::max()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "TxnManager recovery exhausted uint64_t timestamps during rollback");
    }
    const uint64_t restore_ts = high + 1;
    if (Status st = RollbackPendingLargeTxn(pending_ts, restore_ts); !st.ok()) {
      return st;
    }

    RSQL_LOG(TXN, WARN, "large_txn_recovery_rollback",
             KV("pending_ts", pending_ts), KV("restore_ts", restore_ts));
    *recovered_ts = restore_ts;
  }

  if (!stale_manifest_keys.empty() || !active_pending_ts.empty()) {
    const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count();
    RSQL_LOG(TXN, INFO, "large_txn_recovery_complete",
             KV("rolled_back", active_pending_ts.size()),
             KV("stale_cleaned", stale_manifest_keys.size()),
             KV("final_ts", *recovered_ts),
             KV("elapsed_ms", LogFixed2{elapsed_ms}));
  }

  return Status::Ok();
}

Status TxnManager::ExecuteLargeTxnChunkedCommit(CommitRequest* leader_req) {
  Transaction* txn = leader_req->txn;

  // Drain every in-flight Stage 2/3 DML batch while holding `[Stage 1 Leader
  // Role]` exclusively so `VisibleTs() == AllocatedTs() == base_ts`,
  // `in_flight_ssi_batches_ == 0`, and no concurrent commit can allocate a
  // timestamp between `commit_ts` and any runtime `restore_ts`.
  {
    std::unique_lock<std::mutex> p_lock(publish_mu_);
    const uint64_t target_ts = watermark_->AllocatedTs();
    if ((next_publish_ts_ - 1) != target_ts && !wal_sync_poisoned_) {
      p_lock.unlock();
      {
        ScopedWaitEvent wait_event(leader_req->activity, "WAL",
                                   "PipelineBarrierDrain");
        ScopedBlockingWait blocking_wait;
        p_lock.lock();
        publish_cv_.wait(p_lock, [&]() {
          return (next_publish_ts_ - 1) == target_ts || wal_sync_poisoned_;
        });
        p_lock.unlock();
      }
      p_lock.lock();
    }

    if (wal_sync_poisoned_) {
      const Status err = wal_sync_error_;
      p_lock.unlock();
      ReleaseOrHandoffLeader();
      return err;
    }
  }

  const uint64_t base_ts = watermark_->AllocatedTs();
  // Reserve headroom for both `commit_ts = base_ts + 1` and a potential runtime
  // rollback timestamp `restore_ts = commit_ts + 1`.
  if (base_ts > std::numeric_limits<uint64_t>::max() - 2) {
    ReleaseOrHandoffLeader();
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "TxnManager::Commit exhausted uint64_t commit timestamps");
  }
  const uint64_t commit_ts = base_ts + 1;

  const bool track_ssi =
      txn->isolation_level_ == IsolationLevel::SERIALIZABLE &&
      !txn->safe_snapshot_exempt_ && ssi_manager_ != nullptr;
  const uint64_t stage1_sub_epoch =
      (change_stream_ != nullptr) ? change_stream_->SubscriptionEpoch() : 0u;
  const bool capture_changes =
      change_stream_ != nullptr && change_stream_->HasAnySubscriber();

  // Pass 1: Validate-only streaming scan (`batch == nullptr`, zero monolithic
  // WriteBatch allocation, O(1)-RAM per-table SSI write-set escalation).
  StagedTxnWrites staged;
  if (Status stage_st = StageAndValidateTxnWrites(
          *txn, commit_ts, base_ts, /*batch=*/nullptr,
          /*in_batch_writes=*/nullptr, /*in_flight_table_write_ts=*/nullptr,
          /*ddl_journal=*/nullptr, /*suppress_auto_analyze_tids=*/nullptr,
          /*suppress_change_capture_tids=*/nullptr, track_ssi, capture_changes,
          &staged);
      !stage_st.ok()) {
    ReleaseOrHandoffLeader();
    return stage_st;
  }

  const std::span<const StagedPaxSegmentOp> pax_ops =
      txn->pax_write_buffer_.CommittedOps();
  StagePaxLedgerOpsCallback stage_pax_cb;
  PublishPaxLedgerOpsCallback publish_pax_cb;
  if (!pax_ops.empty()) {
    std::lock_guard<std::mutex> lock(test_hook_mu_);
    stage_pax_cb = stage_pax_ledger_cb_;
    publish_pax_cb = publish_pax_ledger_cb_;
  }

  StorageWriteBatch final_sys_batch = engine_->NewWriteBatch();
  if (!pax_ops.empty()) {
    if (!stage_pax_cb) {
      ReleaseOrHandoffLeader();
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "TxnManager::Commit: PAX ledger stage callback is not installed");
    }
    if (Status pax_st = stage_pax_cb(pax_ops, commit_ts, &final_sys_batch);
        !pax_st.ok()) {
      ReleaseOrHandoffLeader();
      return pax_st;
    }
    for (const StagedPaxSegmentOp& op : pax_ops) {
      if (op.table_id != 0) {
        staged.written_table_ids.insert(op.table_id);
        if (op.op == PaxLedgerOpKind::REGISTER_SEGMENT && op.row_count > 0) {
          TableCommitStatsDelta& delta = staged.table_mutations[op.table_id];
          delta.commit_ts = commit_ts;
          delta.pax_direct_rows += op.row_count;
        }
        if (track_ssi) {
          staged.escalated_write_tables.insert(op.table_id);
        }
      }
    }
  }

  // Stage Continuous Aggregate dirty-bucket markers strictly into
  // `final_sys_batch` so they commit atomically in the final chunk alongside
  // `meta:last_commit_ts` (never in intermediate spill chunks).
  const std::vector<CaggDirtyEntry> cagg_dirty =
      txn->cagg_dirty_tracker_.BuildMergedEntries();
  for (const CaggDirtyEntry& e : cagg_dirty) {
    final_sys_batch.PutSys(
        KeyCodec::EncodeCaggDirtyKey(e.cagg_id, commit_ts),
        KeyCodec::EncodeCaggDirtyValue(e.min_ts, e.max_ts, e.full_resync));
  }

  if (!staged.has_surviving_data_writes && pax_ops.empty() &&
      cagg_dirty.empty()) {
    ReleaseOrHandoffLeader();
    return ExecuteReadOnlyCommitFastPath(txn);
  }

  SsiPreparedCommit ssi_prepared;
  if (track_ssi) {
    if (Status ssi_st = ssi_manager_->ValidateCommit(
            txn->txn_id_, commit_ts, staged.written_keys_by_table,
            &ssi_prepared, /*dropped_table_ids=*/{},
            staged.escalated_write_tables);
        !ssi_st.ok()) {
      ReleaseOrHandoffLeader();
      return ssi_st;
    }
  }

  if (Status hook_st = InvokeBeforeWriteBatchHook(/*batch_txn_count=*/1);
      !hook_st.ok()) {
    if (track_ssi) {
      ssi_manager_->OnAbort(txn->txn_id_);
    }
    stat_failed_batches_.fetch_add(1, std::memory_order_relaxed);
    ReleaseOrHandoffLeader();
    return hook_st;
  }

  // Pass 2: Allocate `commit_ts` (keeping `VisibleTs() == base_ts` so readers
  // remain 100% non-blocking and never observe uncommitted pre-written keys)
  // and stream bounded `commit_chunk_bytes` chunks into RocksDB.
  auto alloc_res = watermark_->AllocateBatch(1);
  if (!alloc_res.ok()) {
    if (track_ssi) {
      ssi_manager_->OnAbort(txn->txn_id_);
    }
    ReleaseOrHandoffLeader();
    return alloc_res.status();
  }
  assert(alloc_res.value() == commit_ts);

  size_t flushed_intermediate_chunks = 0;
  const bool has_final_sys_batch = !pax_ops.empty() || !cagg_dirty.empty();
  Status stream_st = CommitChunkedWriteStream(
      *txn, commit_ts, /*ddl_journal=*/nullptr,
      has_final_sys_batch ? &final_sys_batch : nullptr,
      &flushed_intermediate_chunks,
      pax_ops.empty() ? nullptr : &txn->pax_submitted_to_wal_);

  if (!stream_st.ok()) {
    stat_failed_batches_.fetch_add(1, std::memory_order_relaxed);

    if (flushed_intermediate_chunks == 0) {
      // Chunk 0 failed before entering RocksDB: zero bytes persisted, unwind
      // cleanly without requiring `RollbackPendingLargeTxn`.
      if (track_ssi) {
        ssi_manager_->OnAbort(txn->txn_id_);
      }
      watermark_->RollbackOrSettle(commit_ts, 1);
      ReleaseOrHandoffLeader();
      return stream_st;
    }

    // Chunks `0 .. flushed_intermediate_chunks - 1` entered RocksDB at
    // `commit_ts`: allocate `restore_ts = commit_ts + 1` while still holding
    // exclusive Stage 1 leadership, restore all keys to `commit_ts - 1`, and
    // atomically advance `VisibleTs()` from `base_ts` to `restore_ts`.
    auto restore_alloc = watermark_->AllocateBatch(1);
    assert(restore_alloc.ok() && restore_alloc.value() == commit_ts + 1);
    const uint64_t restore_ts = restore_alloc.value();

    const auto rb_t0 = std::chrono::steady_clock::now();
    Status rb_st = RollbackPendingLargeTxn(commit_ts, restore_ts);
    if (track_ssi) {
      ssi_manager_->OnAbort(txn->txn_id_);
    }

    if (rb_st.ok()) {
      if (table_write_ts_tracker_) {
        for (uint32_t tid : staged.written_table_ids) {
          table_write_ts_tracker_->RecordTableWrite(tid, restore_ts);
        }
      }
      watermark_->CompleteContiguous(commit_ts, 1, 1);
      written_to_wal_ts_.store(restore_ts, std::memory_order_release);
      {
        std::lock_guard<std::mutex> sync_lock(wal_sync_mu_);
        assert(!wal_sync_in_progress_);
        if (sync_wal_) {
          const uint64_t prev_synced =
              synced_ts_.load(std::memory_order_relaxed);
          synced_ts_.store(std::max(prev_synced, restore_ts),
                           std::memory_order_release);
        }
        std::lock_guard<std::mutex> p_lock(publish_mu_);
        next_publish_ts_ = restore_ts + 1;
        publish_cv_.notify_all();
      }
      ReleaseOrHandoffLeader();

      const double rb_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - rb_t0)
                               .count();
      RSQL_LOG(TXN, WARN, "chunked_commit_emergency_rollback",
               KV("source", "large_txn"), KV("txn_id", txn->txn_id_),
               KV("commit_ts", commit_ts), KV("restore_ts", restore_ts),
               KV("chunks_flushed", flushed_intermediate_chunks),
               KV("sqlstate", stream_st.sql_state()),
               KV("msg", stream_st.message()),
               KV("elapsed_ms", LogFixed2{rb_ms}));
      return stream_st;
    }

    // Rollback itself failed (storage unrecoverable): poison `TxnManager`
    // fail-stop without advancing `VisibleTs()`, acquiring `wal_sync_mu_`
    // strictly before `publish_mu_`.
    bool became_poisoned = false;
    {
      std::lock_guard<std::mutex> sync_lock(wal_sync_mu_);
      assert(!wal_sync_in_progress_);
      if (!wal_sync_failed_) {
        wal_sync_failed_ = true;
        wal_sync_fail_status_ = rb_st;
      }
      adaptive_stage1_delay_us_.store(0u, std::memory_order_release);
      wal_sync_cv_.notify_all();
      std::lock_guard<std::mutex> p_lock(publish_mu_);
      if (!wal_sync_poisoned_) {
        wal_sync_poisoned_ = true;
        wal_sync_error_ = rb_st;
        wal_sync_poisoned_fast_.store(true, std::memory_order_release);
        became_poisoned = true;
      }
      next_publish_ts_ = restore_ts + 1;
      publish_cv_.notify_all();
    }
    ReleaseOrHandoffLeader();

    // Emit synchronous CRITICAL log strictly outside `wal_sync_mu_` and
    // `publish_mu_`.
    if (became_poisoned) {
      RSQL_LOG(TXN, CRITICAL, "wal_sync_poisoned",
               KV("source", "large_txn_rollback"), KV("first_ts", commit_ts),
               KV("max_ts", restore_ts), KV("accepted_count", 1u),
               KV("sqlstate", rb_st.sql_state()), KV("msg", rb_st.message()));
    }
    return rb_st;
  }

  // Final chunk committed durably: publish table write watermarks, PAX ledger
  // entries, reader visibility, SSI state, and `ChangeStream` deltas.
  if (table_write_ts_tracker_) {
    for (uint32_t tid : staged.written_table_ids) {
      table_write_ts_tracker_->RecordTableWrite(tid, commit_ts);
    }
  }
  if (!pax_ops.empty() && publish_pax_cb) {
    publish_pax_cb(pax_ops, commit_ts);
  }
  watermark_->Complete(commit_ts, 1);
  if (track_ssi) {
    ssi_manager_->FinalizeCommit(
        txn->txn_id_, commit_ts, staged.written_keys_by_table, ssi_prepared,
        /*dropped_table_ids=*/{}, staged.escalated_write_tables);
  }

  if (change_stream_ != nullptr) {
    const bool sub_epoch_changed =
        staged.has_uncaptured_table_writes &&
        change_stream_->SubscriptionEpoch() != stage1_sub_epoch;
    if (staged.change_events_oversized || sub_epoch_changed) {
      change_stream_->PublishOversized(commit_ts, commit_ts);
    } else if (!staged.change_events.empty()) {
      ChangeBatch cb;
      cb.min_commit_ts = commit_ts;
      cb.max_commit_ts = commit_ts;
      cb.approx_bytes = staged.change_approx_bytes;
      cb.events = std::move(staged.change_events);
      change_stream_->Publish(std::move(cb));
    }
  }

  written_to_wal_ts_.store(commit_ts, std::memory_order_release);
  {
    std::lock_guard<std::mutex> sync_lock(wal_sync_mu_);
    assert(!wal_sync_in_progress_);
    if (sync_wal_) {
      const uint64_t prev_synced = synced_ts_.load(std::memory_order_relaxed);
      synced_ts_.store(std::max(prev_synced, commit_ts),
                       std::memory_order_release);
    }
    std::lock_guard<std::mutex> p_lock(publish_mu_);
    next_publish_ts_ = commit_ts + 1;
    publish_cv_.notify_all();
  }

  stat_total_batches_.fetch_add(1, std::memory_order_relaxed);
  stat_committed_txns_.fetch_add(1, std::memory_order_relaxed);
  UpdateMaxBatchSizeStat(1);

  ReleaseOrHandoffLeader();

  if (!staged.table_mutations.empty()) {
    PostCommitMutationCallback cb;
    {
      std::lock_guard<std::mutex> lock(test_hook_mu_);
      cb = post_commit_mutation_cb_;
    }
    if (cb) {
      cb(staged.table_mutations);
    }
  }
  CompleteCommittedTransaction(txn);
  return Status::Ok();
}

// =============================================================================
// Exclusive Barrier DDL Commit
// =============================================================================

Status TxnManager::ExecuteBarrierDdlCommit(Transaction* txn,
                                           TxnCommitParticipant* participant,
                                           SessionActivity* activity) {
  // Drain every in-flight Stage 2/3 DML batch before running a solo DDL
  // barrier so `VisibleTs() == AllocatedTs()` and `in_flight_ssi_batches_ == 0`.
  // Observe fail-stop WAL poisoning immediately if an earlier batch failed
  // `SyncWAL()`.
  {
    std::unique_lock<std::mutex> p_lock(publish_mu_);
    const uint64_t target_ts = watermark_->AllocatedTs();
    if ((next_publish_ts_ - 1) != target_ts && !wal_sync_poisoned_) {
      p_lock.unlock();
      {
        ScopedWaitEvent wait_event(activity, "WAL", "PipelineBarrierDrain");
        ScopedBlockingWait blocking_wait;
        p_lock.lock();
        publish_cv_.wait(p_lock, [&]() {
          return (next_publish_ts_ - 1) == target_ts || wal_sync_poisoned_;
        });
        p_lock.unlock();
      }
      p_lock.lock();
    }

    if (wal_sync_poisoned_) {
      const Status err = wal_sync_error_;
      p_lock.unlock();
      ReleaseOrHandoffLeader();
      return err;
    }
  }

  const uint64_t current_ts = watermark_->AllocatedTs();
  const bool use_chunked_stream = txn_buffer_config_.commit_chunk_bytes > 0 &&
                                  txn->write_buffer_.EstimatedWriteBytes() >
                                      txn_buffer_config_.commit_chunk_bytes;
  const bool can_bump =
      use_chunked_stream
          ? (current_ts <= std::numeric_limits<uint64_t>::max() - 2)
          : (current_ts < std::numeric_limits<uint64_t>::max());
  const uint64_t commit_ts = can_bump ? (current_ts + 1) : current_ts;

  const bool track_ssi =
      txn->isolation_level_ == IsolationLevel::SERIALIZABLE &&
      !txn->safe_snapshot_exempt_ && ssi_manager_ != nullptr;
  const uint64_t stage1_sub_epoch =
      (change_stream_ != nullptr) ? change_stream_->SubscriptionEpoch() : 0u;
  const bool capture_changes =
      change_stream_ != nullptr && change_stream_->HasAnySubscriber();

  const TxnDdlJournal& journal = txn->ddl_journal_;

  // Derive committed-table drop set and per-table write/stats effects from the
  // transaction's `TxnDdlJournal`. Suppress `AUTO-ANALYZE` mutation counting
  // strictly for dropped tables and pure `TRUNCATE` (`clear_stats &&
  // !mark_rewritten`), matching PostgreSQL semantics.
  std::unordered_set<uint32_t> dropped_committed_table_ids;
  for (const TxnDdlJournal::DeferredDropOp& drop : journal.deferred_drops()) {
    if (drop.dropped_committed_table_id != 0) {
      dropped_committed_table_ids.insert(drop.dropped_committed_table_id);
    }
  }

  struct AggTableEffect {
    bool clear_stats = false;
    bool mark_rewritten = false;
  };
  std::unordered_map<uint32_t, AggTableEffect> table_effects;
  for (const TxnDdlJournal::TableWriteEffect& eff :
       journal.table_write_effects()) {
    auto& slot = table_effects[eff.table_id];
    slot.clear_stats = slot.clear_stats || eff.clear_stats;
    slot.mark_rewritten = slot.mark_rewritten || eff.mark_rewritten;
  }

  // Coalesce `sidecar_ops_` per `table_id` across the entire transaction to
  // decide whether bulk-rewrite `ChangeStream` capture may be suppressed:
  //   - `COLUMNAR_REPLICA`: preserved (MUST keep capture enabled) ONLY when
  //     `first_old_id != 0 && first_old_id == final_new_id`.
  //   - `VECTOR_INDEX` / `TEXT_INDEX`: preserved when `any_preserved &&
  //     !any_rotated_all`.
  struct CoalescedReplicaTransition {
    uint64_t first_old_rid = 0;
    uint64_t final_new_rid = 0;
    bool initialized = false;
  };
  struct CoalescedIndexPreservation {
    bool any_preserved = false;
    bool any_rotated_all = false;
  };

  std::unordered_map<uint32_t, CoalescedReplicaTransition> replica_transitions;
  std::array<std::unordered_map<uint32_t, CoalescedIndexPreservation>,
             kSidecarKindCount>
      index_preservation_by_kind;

  for (const SidecarDdlOp& op : journal.sidecar_ops()) {
    if (op.table_id == 0) {
      continue;
    }
    if (op.kind == SidecarKind::COLUMNAR_REPLICA) {
      auto& tr = replica_transitions[op.table_id];
      if (!tr.initialized) {
        tr.first_old_rid = op.old_artifact_id;
        tr.initialized = true;
      }
      tr.final_new_rid = op.new_artifact_id;
    } else {
      auto& st =
          index_preservation_by_kind[static_cast<size_t>(op.kind)][op.table_id];
      st.any_preserved = st.any_preserved || op.preserves_existing;
      st.any_rotated_all = st.any_rotated_all || op.rotates_all;
    }
  }

  std::unordered_set<uint32_t> suppress_auto_analyze_tids =
      dropped_committed_table_ids;
  // Suppress `StatsManager` mutation and staging-byte accounting on internal
  // storage-generation-only swaps (`AppendOnlyStorageManager::FlushStagingToPax`
  // Phase-2 tail-delta replay) so replayed rows neither double-count
  // `writes_since_storage_swap` / `bytes_since_storage_swap` nor inflate
  // `total_modifications` for `AUTO-ANALYZE`.
  for (const TxnDdlJournal::TableEpochMutation& em :
       journal.table_epoch_mutations()) {
    if (em.storage_gen_mutated && !em.schema_mutated && !em.replica_mutated &&
        !em.topology_mutated) {
      suppress_auto_analyze_tids.insert(em.table_id);
    }
  }
  std::unordered_set<uint32_t> suppress_change_capture_tids;
  for (const auto& [tid, eff] : table_effects) {
    if (eff.clear_stats && !eff.mark_rewritten) {
      suppress_auto_analyze_tids.insert(tid);
    }
    if (eff.mark_rewritten) {
      const auto trit = replica_transitions.find(tid);
      const bool replica_preserved_across_txn =
          (trit != replica_transitions.end() && trit->second.initialized &&
           trit->second.first_old_rid != 0 &&
           trit->second.first_old_rid == trit->second.final_new_rid);

      bool any_index_sidecar_preserved = false;
      for (SidecarKind kind : kSecondaryIndexSidecarKinds) {
        const auto& map = index_preservation_by_kind[static_cast<size_t>(kind)];
        const auto it = map.find(tid);
        if (it != map.end() && it->second.any_preserved &&
            !it->second.any_rotated_all) {
          any_index_sidecar_preserved = true;
          break;
        }
      }

      if (!replica_preserved_across_txn && !any_index_sidecar_preserved) {
        suppress_change_capture_tids.insert(tid);
      }
    }
  }

  // Step 1: Single-pass MVCC validation + UDT WriteBatch staging across all
  // surviving `0x01`/`0x02` buffered writes while collecting `0x03` metadata
  // mutations into `staged.meta_writes`. When `use_chunked_stream` is true,
  // run Pass 1 in validate-only mode (`batch == nullptr`) so `batch` holds ONLY
  // the compact `cf_meta` (`0x03`) + DDL `cf_sys` mutations merged atomically
  // into the final Pass 2 chunk.
  StorageWriteBatch batch = engine_->NewWriteBatch();
  StagedTxnWrites staged;
  Status stage_st = StageAndValidateTxnWrites(
      *txn, commit_ts, current_ts, use_chunked_stream ? nullptr : &batch,
      /*in_batch_writes=*/nullptr, /*in_flight_table_write_ts=*/nullptr,
      &journal, &suppress_auto_analyze_tids, &suppress_change_capture_tids,
      track_ssi, capture_changes, &staged);
  if (!stage_st.ok()) {
    ReleaseOrHandoffLeader();
    return stage_st;
  }

  for (const auto& [tid, eff] : table_effects) {
    (void)eff;
    staged.written_table_ids.insert(tid);
  }
  for (uint32_t tid : dropped_committed_table_ids) {
    staged.written_table_ids.insert(tid);
  }

  // Collect all `table_id`s deleted in `staged.meta_writes` (both committed
  // drops and never-committed `CREATE -> TRUNCATE -> DROP` tables) so we never
  // emit a phantom `ChangeOp::TRUNCATE` event for a table that does not survive
  // the transaction.
  std::unordered_set<uint32_t> deleted_meta_table_ids;
  for (const StagedMetaWrite& mw : staged.meta_writes) {
    if (!mw.is_delete) {
      continue;
    }
    char kind = 0;
    uint32_t obj_id = 0;
    if (KeyCodec::DecodeMetaKey(mw.key, &kind, &obj_id) &&
        kind == KeyCodec::kMetaTableKind && obj_id != 0) {
      deleted_meta_table_ids.insert(obj_id);
    }
  }

  // Treat every truncated table as a whole-table write in `SsiManager`
  // (alongside dropped committed tables) so `SERIALIZABLE` transactions reading
  // pre-truncate rows from `old_storage_id` detect `rw`-antidependencies
  // reliably, and prepend `ChangeOp::TRUNCATE` events ahead of any post-
  // truncate row writes from the same transaction.
  std::unordered_set<uint32_t> ssi_whole_table_write_ids =
      dropped_committed_table_ids;
  if (!journal.truncated_table_ids().empty()) {
    const size_t max_change_ring_bytes =
        (change_stream_ != nullptr) ? change_stream_->config().max_ring_bytes
                                    : 0u;
    std::vector<ChangeEvent> truncate_events;
    std::unordered_set<uint32_t> seen_truncated;
    for (uint32_t tid : journal.truncated_table_ids()) {
      if (tid == 0 || !seen_truncated.insert(tid).second) {
        continue;
      }
      if (dropped_committed_table_ids.contains(tid) ||
          deleted_meta_table_ids.contains(tid)) {
        continue;
      }

      staged.written_table_ids.insert(tid);
      ssi_whole_table_write_ids.insert(tid);

      if (capture_changes && change_stream_ != nullptr &&
          change_stream_->IsTableSubscribed(tid)) {
        if (!staged.change_events_oversized) {
          ChangeEvent ev;
          ev.table_id = tid;
          ev.commit_ts = commit_ts;
          ev.op = ChangeOp::TRUNCATE;
          const size_t ev_bytes = ChangeStream::EstimateEventBytes(ev);
          if (staged.change_approx_bytes + ev_bytes > max_change_ring_bytes) {
            staged.change_events_oversized = true;
            staged.change_events.clear();
            staged.change_events.shrink_to_fit();
            staged.change_approx_bytes = 0;
            truncate_events.clear();
          } else {
            staged.change_approx_bytes += ev_bytes;
            truncate_events.push_back(std::move(ev));
          }
        }
      } else {
        staged.has_uncaptured_table_writes = true;
      }
    }

    if (!truncate_events.empty() && !staged.change_events_oversized) {
      truncate_events.reserve(truncate_events.size() +
                              staged.change_events.size());
      for (ChangeEvent& ev : staged.change_events) {
        truncate_events.push_back(std::move(ev));
      }
      staged.change_events = std::move(truncate_events);
    }
  }

  // Merge surviving PAX ledger ops from both `txn->pax_write_buffer_` (non-
  // barrier DML registrations combined with DDL in an explicit txn) and
  // `journal.pax_segment_ops()` (barrier structural seal/thaw/compaction ops).
  // Filter out any `REGISTER_SEGMENT` targeting a table dropped in this same
  // transaction (plus any paired `RETIRE_SEGMENT` referencing that stripped
  // `REGISTER_SEGMENT` so `PaxSegmentLedger::StageOpsIntoBatch` never raises a
  // spurious `40001`), and schedule its pre-written file for post-commit
  // unlink.
  // `journal.dropped_data_prefixes()` stores the dropped/truncated physical
  // `storage_id` (not the logical `table_id`), so `TRUNCATE` strips ONLY
  // pre-truncate `REGISTER_SEGMENT` ops matching `op.storage_id` while keeping
  // post-truncate `REGISTER_SEGMENT` ops carrying the rotated `new_storage_id`.
  std::unordered_set<uint32_t> dropped_storage_prefix_ids;
  for (const TxnDdlJournal::DroppedDataPrefix& pref :
       journal.dropped_data_prefixes()) {
    if (pref.kind == TxnDdlJournal::DroppedPrefixKind::TABLE &&
        pref.table_id != 0) {
      dropped_storage_prefix_ids.insert(pref.table_id);
    }
  }

  std::vector<StagedPaxSegmentOp> merged_pax_ops;
  std::vector<std::string> post_commit_orphan_pax_paths;
  std::unordered_map<uint64_t, std::unordered_set<uint64_t>>
      dropped_registered_segments;
  auto append_surviving_pax_ops = [&](std::span<const StagedPaxSegmentOp> ops,
                                      bool from_user_dml_buffer) {
    for (const StagedPaxSegmentOp& op : ops) {
      const bool dropped_by_table =
          op.table_id != 0 &&
          (dropped_committed_table_ids.contains(op.table_id) ||
           deleted_meta_table_ids.contains(op.table_id));
      const bool dropped_by_storage_prefix =
          (op.storage_id != 0 &&
           dropped_storage_prefix_ids.contains(op.storage_id)) ||
          (op.storage_id == 0 && op.table_id != 0 &&
           dropped_storage_prefix_ids.contains(op.table_id));
      if ((dropped_by_table || dropped_by_storage_prefix) &&
          op.op == PaxLedgerOpKind::REGISTER_SEGMENT) {
        dropped_registered_segments[op.artifact_id].insert(op.segment_id);
        if (!op.staging_file_path.empty()) {
          post_commit_orphan_pax_paths.push_back(op.staging_file_path);
        }
        continue;
      }
      if (op.op == PaxLedgerOpKind::RETIRE_SEGMENT) {
        auto art_it = dropped_registered_segments.find(op.artifact_id);
        if (art_it != dropped_registered_segments.end() &&
            art_it->second.contains(op.segment_id)) {
          continue;
        }
      }
      merged_pax_ops.push_back(op);
      if (op.table_id != 0) {
        staged.written_table_ids.insert(op.table_id);
        // Strictly count user Direct-to-PAX inserts (`pax_write_buffer_`),
        // NEVER maintenance `ddl_journal().pax_segment_ops()` (Seal / Compact
        // / FlushStagingToPax), avoiding `live_row_delta` double-counting.
        if (from_user_dml_buffer &&
            op.op == PaxLedgerOpKind::REGISTER_SEGMENT && op.row_count > 0 &&
            !suppress_auto_analyze_tids.contains(op.table_id)) {
          TableCommitStatsDelta& delta = staged.table_mutations[op.table_id];
          delta.commit_ts = commit_ts;
          delta.pax_direct_rows += op.row_count;
        }
        if (track_ssi) {
          staged.escalated_write_tables.insert(op.table_id);
        }
      }
    }
  };
  append_surviving_pax_ops(txn->pax_write_buffer_.CommittedOps(),
                           /*from_user_dml_buffer=*/true);
  append_surviving_pax_ops(journal.pax_segment_ops(),
                           /*from_user_dml_buffer=*/false);

  StagePaxLedgerOpsCallback stage_pax_cb;
  PublishPaxLedgerOpsCallback publish_pax_cb;
  if (!merged_pax_ops.empty()) {
    {
      std::lock_guard<std::mutex> lock(test_hook_mu_);
      stage_pax_cb = stage_pax_ledger_cb_;
      publish_pax_cb = publish_pax_ledger_cb_;
    }
    if (!stage_pax_cb) {
      if (!use_chunked_stream) {
        (void)batch.RollbackToSavePoint();
      }
      ReleaseOrHandoffLeader();
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "TxnManager::Commit: PAX ledger stage callback is not installed");
    }
    if (Status pax_st = stage_pax_cb(merged_pax_ops, commit_ts, &batch);
        !pax_st.ok()) {
      if (!use_chunked_stream) {
        (void)batch.RollbackToSavePoint();
      }
      ReleaseOrHandoffLeader();
      return pax_st;
    }
  }

  // Stage surviving Continuous Aggregate dirty-bucket markers (excluding any
  // `cagg_id` dropped inside this same DDL transaction).
  const std::vector<CaggDirtyEntry> raw_cagg_dirty =
      txn->cagg_dirty_tracker_.BuildMergedEntries();
  bool has_surviving_cagg_dirty = false;
  if (!raw_cagg_dirty.empty()) {
    const auto& dropped_mvs = journal.dropped_matview_ids();
    for (const CaggDirtyEntry& e : raw_cagg_dirty) {
      const bool dropped_in_txn =
          std::find(dropped_mvs.begin(), dropped_mvs.end(), e.cagg_id) !=
          dropped_mvs.end();
      if (dropped_in_txn) {
        continue;
      }
      batch.PutSys(
          KeyCodec::EncodeCaggDirtyKey(e.cagg_id, commit_ts),
          KeyCodec::EncodeCaggDirtyValue(e.min_ts, e.max_ts, e.full_resync));
      has_surviving_cagg_dirty = true;
    }
  }

  // Helper executed under `[Stage 1 Leader Role]` (and any sorted
  // `SequenceManager` slot locks held by `participant`) once all `cf_meta` and
  // `cf_sys` mutations have been validated and staged into `batch`.
  bool did_durable_write = false;
  auto write_and_publish_fn = [&](bool has_surviving_ddl_writes) -> Status {
    if (!staged.has_surviving_data_writes && !has_surviving_ddl_writes &&
        merged_pax_ops.empty() && !has_surviving_cagg_dirty) {
      return Status::Ok();
    }

    // Mandatory `commit_ts` bump for every durable UDT `cf_data`/`cf_index`/
    // `cf_meta` or `cf_sys` DDL commit so `write_ts > full_history_ts_low`
    // always holds after GC and consecutive DDLs receive strictly increasing
    // timestamps.
    if (!can_bump) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "TxnManager::Commit exhausted uint64_t commit timestamps");
    }

    SsiPreparedCommit ssi_prepared;
    if (track_ssi) {
      if (Status ssi_st = ssi_manager_->ValidateCommit(
              txn->txn_id_, commit_ts, staged.written_keys_by_table,
              &ssi_prepared, ssi_whole_table_write_ids,
              staged.escalated_write_tables);
          !ssi_st.ok()) {
        return ssi_st;
      }
    }

    if (use_chunked_stream) {
      if (Status hook_st = InvokeBeforeWriteBatchHook(/*batch_txn_count=*/1);
          !hook_st.ok()) {
        if (track_ssi) {
          ssi_manager_->OnAbort(txn->txn_id_);
        }
        stat_failed_batches_.fetch_add(1, std::memory_order_relaxed);
        return hook_st;
      }

      auto alloc_res = watermark_->AllocateBatch(1);
      if (!alloc_res.ok()) {
        if (track_ssi) {
          ssi_manager_->OnAbort(txn->txn_id_);
        }
        return alloc_res.status();
      }
      assert(alloc_res.value() == commit_ts);

      size_t flushed_intermediate_chunks = 0;
      Status stream_st = CommitChunkedWriteStream(
          *txn, commit_ts, &journal, &batch, &flushed_intermediate_chunks,
          merged_pax_ops.empty() ? nullptr : &txn->pax_submitted_to_wal_);
      if (!stream_st.ok()) {
        stat_failed_batches_.fetch_add(1, std::memory_order_relaxed);
        if (flushed_intermediate_chunks == 0) {
          if (track_ssi) {
            ssi_manager_->OnAbort(txn->txn_id_);
          }
          watermark_->RollbackOrSettle(commit_ts, 1);
          return stream_st;
        }

        auto restore_alloc = watermark_->AllocateBatch(1);
        assert(restore_alloc.ok() && restore_alloc.value() == commit_ts + 1);
        const uint64_t restore_ts = restore_alloc.value();

        const auto rb_t0 = std::chrono::steady_clock::now();
        Status rb_st = RollbackPendingLargeTxn(commit_ts, restore_ts);
        if (track_ssi) {
          ssi_manager_->OnAbort(txn->txn_id_);
        }

        if (rb_st.ok()) {
          if (table_write_ts_tracker_) {
            for (uint32_t tid : staged.written_table_ids) {
              table_write_ts_tracker_->RecordTableWrite(tid, restore_ts);
            }
          }
          watermark_->CompleteContiguous(commit_ts, 1, 1);
          written_to_wal_ts_.store(restore_ts, std::memory_order_release);
          {
            std::lock_guard<std::mutex> sync_lock(wal_sync_mu_);
            assert(!wal_sync_in_progress_);
            if (sync_wal_) {
              const uint64_t prev_synced =
                  synced_ts_.load(std::memory_order_relaxed);
              synced_ts_.store(std::max(prev_synced, restore_ts),
                               std::memory_order_release);
            }
            std::lock_guard<std::mutex> p_lock(publish_mu_);
            next_publish_ts_ = restore_ts + 1;
            publish_cv_.notify_all();
          }

          const double rb_ms = std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - rb_t0)
                                   .count();
          RSQL_LOG(TXN, WARN, "chunked_commit_emergency_rollback",
                   KV("source", "barrier_ddl"), KV("txn_id", txn->txn_id_),
                   KV("commit_ts", commit_ts), KV("restore_ts", restore_ts),
                   KV("chunks_flushed", flushed_intermediate_chunks),
                   KV("sqlstate", stream_st.sql_state()),
                   KV("msg", stream_st.message()),
                   KV("elapsed_ms", LogFixed2{rb_ms}));
          return stream_st;
        }

        bool became_poisoned = false;
        {
          std::lock_guard<std::mutex> sync_lock(wal_sync_mu_);
          assert(!wal_sync_in_progress_);
          if (!wal_sync_failed_) {
            wal_sync_failed_ = true;
            wal_sync_fail_status_ = rb_st;
          }
          adaptive_stage1_delay_us_.store(0u, std::memory_order_release);
          wal_sync_cv_.notify_all();
          std::lock_guard<std::mutex> p_lock(publish_mu_);
          if (!wal_sync_poisoned_) {
            wal_sync_poisoned_ = true;
            wal_sync_error_ = rb_st;
            wal_sync_poisoned_fast_.store(true, std::memory_order_release);
            became_poisoned = true;
          }
          next_publish_ts_ = restore_ts + 1;
          publish_cv_.notify_all();
        }

        // Emit synchronous CRITICAL log strictly outside `wal_sync_mu_` and
        // `publish_mu_`.
        if (became_poisoned) {
          RSQL_LOG(TXN, CRITICAL, "wal_sync_poisoned",
                   KV("source", "barrier_ddl_rollback"),
                   KV("first_ts", commit_ts), KV("max_ts", restore_ts),
                   KV("accepted_count", 1u), KV("sqlstate", rb_st.sql_state()),
                   KV("msg", rb_st.message()));
        }
        return rb_st;
      }
    } else {
      (void)batch.PopSavePoint();

      auto alloc_res = watermark_->AllocateBatch(1);
      if (!alloc_res.ok()) {
        if (track_ssi) {
          ssi_manager_->OnAbort(txn->txn_id_);
        }
        return alloc_res.status();
      }
      assert(alloc_res.value() == commit_ts);
      batch.PutSys(kLastCommitTsMetaKey, txn_detail::EncodeUint64BE(commit_ts));

      Status write_status = InvokeBeforeWriteBatchHook(/*batch_txn_count=*/1);
      if (write_status.ok()) {
        if (!merged_pax_ops.empty()) {
          txn->pax_submitted_to_wal_.store(true, std::memory_order_release);
        }
        write_status = engine_->WriteBatch(&batch, sync_wal_);
        if (sync_wal_) {
          stat_wal_sync_calls_.fetch_add(1, std::memory_order_relaxed);
        }
      }
      if (!write_status.ok()) {
        if (track_ssi) {
          ssi_manager_->OnAbort(txn->txn_id_);
        }
        watermark_->RollbackOrSettle(commit_ts, 1);
        stat_failed_batches_.fetch_add(1, std::memory_order_relaxed);
        return write_status;
      }
    }

    if (table_write_ts_tracker_) {
      for (uint32_t tid : staged.written_table_ids) {
        table_write_ts_tracker_->RecordTableWrite(tid, commit_ts);
      }
    }
    if (!merged_pax_ops.empty() && publish_pax_cb) {
      publish_pax_cb(merged_pax_ops, commit_ts);
    }
    watermark_->Complete(commit_ts, 1);
    if (track_ssi) {
      ssi_manager_->FinalizeCommit(
          txn->txn_id_, commit_ts, staged.written_keys_by_table, ssi_prepared,
          ssi_whole_table_write_ids, staged.escalated_write_tables);
    }

    if (change_stream_ != nullptr) {
      const bool sub_epoch_changed =
          staged.has_uncaptured_table_writes &&
          change_stream_->SubscriptionEpoch() != stage1_sub_epoch;
      if (staged.change_events_oversized || sub_epoch_changed) {
        change_stream_->PublishOversized(commit_ts, commit_ts);
      } else if (!staged.change_events.empty()) {
        ChangeBatch cb;
        cb.min_commit_ts = commit_ts;
        cb.max_commit_ts = commit_ts;
        cb.approx_bytes = staged.change_approx_bytes;
        cb.events = std::move(staged.change_events);
        change_stream_->Publish(std::move(cb));
      }
    }

    // Keep Stage 2 / Stage 3 watermarks synchronized past the solo durable DDL
    // commit so subsequent pipelined DML batches publish cleanly.
    written_to_wal_ts_.store(commit_ts, std::memory_order_release);
    {
      std::lock_guard<std::mutex> sync_lock(wal_sync_mu_);
      assert(!wal_sync_in_progress_);
      if (sync_wal_) {
        const uint64_t prev_synced = synced_ts_.load(std::memory_order_relaxed);
        synced_ts_.store(std::max(prev_synced, commit_ts),
                         std::memory_order_release);
      }
      std::lock_guard<std::mutex> p_lock(publish_mu_);
      next_publish_ts_ = commit_ts + 1;
      publish_cv_.notify_all();
    }

    did_durable_write = true;
    return Status::Ok();
  };

  // Step 2: Validate, stamp, stage, persist, and publish catalog + subsystem
  // metadata atomically via `participant` (or stage raw `0x03` keys directly
  // when standalone `TxnManager` unit tests pass `participant == nullptr`).
  bool has_surviving_ddl_writes = false;
  Status commit_st = Status::Ok();
  if (participant != nullptr) {
    commit_st = participant->ValidateStageAndCommitDdl(
        txn->txn_id_, txn->read_ts_,
        txn->isolation_level_ != IsolationLevel::READ_COMMITTED, commit_ts,
        staged.meta_writes, journal, &batch, &has_surviving_ddl_writes,
        write_and_publish_fn);
  } else {
    has_surviving_ddl_writes = !staged.meta_writes.empty() || !journal.Empty();
    for (const StagedMetaWrite& mw : staged.meta_writes) {
      if (mw.is_delete) {
        batch.DeleteUdt(mw.key, commit_ts);
      } else {
        batch.PutUdt(mw.key, commit_ts, mw.value);
      }
    }
    commit_st = write_and_publish_fn(has_surviving_ddl_writes);
  }

  if (!commit_st.ok()) {
    if (!did_durable_write && !use_chunked_stream) {
      (void)batch.RollbackToSavePoint();
    }
    ReleaseOrHandoffLeader();
    return commit_st;
  }

  // If every buffered write belonged to objects dropped (or rolled back) in the
  // same transaction AND zero net DDL mutations survived, release leadership
  // and complete via the read-only fast path without bumping `commit_ts`.
  if (!did_durable_write) {
    if (!use_chunked_stream) {
      (void)batch.RollbackToSavePoint();
    }
    ReleaseOrHandoffLeader();
    Status ro_st = ExecuteReadOnlyCommitFastPath(txn);
    if (ro_st.ok()) {
      txn->CleanupOrphanPaxFiles(post_commit_orphan_pax_paths);
    }
    return ro_st;
  }

  stat_total_batches_.fetch_add(1, std::memory_order_relaxed);
  stat_barrier_batches_.fetch_add(1, std::memory_order_relaxed);
  stat_committed_txns_.fetch_add(1, std::memory_order_relaxed);
  UpdateMaxBatchSizeStat(1);

  ReleaseOrHandoffLeader();

  if (!journal.sidecar_ops().empty()) {
    PostCommitSidecarDdlCallback sidecar_cb;
    {
      std::lock_guard<std::mutex> lock(test_hook_mu_);
      sidecar_cb = post_commit_sidecar_ddl_cb_;
    }
    if (sidecar_cb) {
      sidecar_cb(journal.sidecar_ops(), commit_ts);
    }
  }

  if (!staged.table_mutations.empty()) {
    PostCommitMutationCallback cb;
    {
      std::lock_guard<std::mutex> lock(test_hook_mu_);
      cb = post_commit_mutation_cb_;
    }
    if (cb) {
      cb(staged.table_mutations);
    }
  }
  CompleteCommittedTransaction(txn);
  txn->CleanupOrphanPaxFiles(post_commit_orphan_pax_paths);
  return Status::Ok();
}

}  // namespace rocksql
