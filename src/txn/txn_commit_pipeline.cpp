// =============================================================================
// txn/txn_commit_pipeline.cpp — 3-Stage Pipelined DML Group Commit Engine
// =============================================================================
//
// Implements:
//   - Commit-queue leader election, follower waiting, and leader handoff.
//   - `StageAndValidateTxnWrites`: UDT write-write conflict detection,
//     SSI validation, change-stream capture, and `StorageWriteBatch` encoding.
//   - `ExecuteDmlGroupBatch`: 3-stage pipelined group commit:
//       Stage 1: Queue drain -> validate -> encode -> fast WAL append
//       Stage 2: Decoupled coalesced `SyncWAL()` (`wal_sync_mu_`)
//       Stage 3: Strictly ordered publication (`publish_mu_`)
// =============================================================================

#include "txn/txn_manager.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <limits>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/obs/blocking_wait_scope.hpp"
#include "common/obs/flight_recorder.hpp"
#include "common/obs/logging.hpp"
#include "common/obs/session_activity.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "txn/active_txn_registry.hpp"
#include "txn/lock_manager.hpp"
#include "txn/ssi_manager.hpp"
#include "txn/txn_manager_internal.hpp"

namespace rocksql {
namespace {

// Cross-platform EMA-scaled adaptive WAL sync coalescing bounds:
//   - Below `kAdaptiveMinSyncUs` (e.g., fast local NVMe `fdatasync` at
//     100-250 us), adaptive coalescing stays completely disabled (`0 us`).
//   - Above `kAdaptiveMinSyncUs`, the coalesce budget is `min(ema / 16, 200 us)`
//     so slow fsync devices (cloud EBS, macOS APFS `F_FULLFSYNC`) break 2-wave
//     ping-pong phase-lock at <= ~5% of one fsync cost.
constexpr uint64_t kAdaptiveMinSyncUs = 300;
constexpr uint64_t kAdaptiveMaxDelayUs = 200;

}  // namespace

// =============================================================================
// Commit-Queue Leader Election & Follower Notification
// =============================================================================

bool TxnManager::AcquireLeadershipOrWait(CommitRequest* req) {
  {
    std::lock_guard<std::mutex> q_lock(commit_queue_mu_);
    if (!active_leader_) {
      // Uncontended fast path: skip the queue and assume the active Leader
      // role directly on the calling thread with zero context switches.
      active_leader_ = true;
      leader_dml_bytes_ = req->is_barrier ? 0 : req->estimated_bytes;
      req->role = CommitRequest::Role::LEADER;
      return true;
    }

    commit_queue_.push_back(req);
    if (req->is_barrier) {
      ++queued_barrier_count_;
    } else {
      ++queued_dml_count_;
      if (req->force_solo) {
        ++queued_force_solo_count_;
      }
      queued_dml_bytes_ += req->estimated_bytes;
    }

    // Match Stage 1's active batch-size wakeup threshold: explicit `delay_us > 0`
    // wakes strictly at `max_batch_size`, whereas an active adaptive coalescing
    // window seals early once queued DML count reaches the observed wave size.
    uint64_t seal_size_threshold = group_commit_config_.max_batch_size;
    if (sync_wal_ && group_commit_config_.delay_us == 0 &&
        !has_test_hooks_.load(std::memory_order_acquire) &&
        adaptive_stage1_delay_us_.load(std::memory_order_acquire) > 0) {
      seal_size_threshold = std::min<uint64_t>(
          group_commit_config_.max_batch_size,
          adaptive_target_wave_txns_.load(std::memory_order_acquire));
    }

    // Wake a Leader sleeping inside `delay_us` (or an adaptive coalescing
    // window) immediately if a solo barrier or solo spilled txn arrives, or if
    // queued DML transactions saturate the active batch ceiling.
    if (req->is_barrier || req->force_solo ||
        queued_dml_count_ + 1 >= seal_size_threshold ||
        leader_dml_bytes_ + queued_dml_bytes_ >=
            group_commit_config_.max_batch_bytes) {
      leader_wait_cv_.notify_one();
    }
  }

  // Wait outside `commit_queue_mu_` so `commit_queue_mu_` and
  // `CommitRequest::mu` remain strictly independent leaf mutexes. Wrap the
  // contended sleep in `ScopedWaitEvent("WAL", "GroupCommit")` and
  // `ScopedBlockingWait` (strictly outside `req->mu`) so a follower waiting
  // behind a group-commit WAL fsync publishes live wait telemetry and never
  // pins a `CooperativeScheduler` compute slot.
  std::unique_lock<std::mutex> req_lock(req->mu);
  if (req->role == CommitRequest::Role::FOLLOWER) {
    req_lock.unlock();
    {
      ScopedWaitEvent wait_event(req->activity, "WAL", "GroupCommit");
      ScopedBlockingWait blocking_wait;
      req_lock.lock();
      req->cv.wait(req_lock, [&]() {
        return req->role != CommitRequest::Role::FOLLOWER;
      });
      const bool is_leader = (req->role == CommitRequest::Role::LEADER);
      req_lock.unlock();
      return is_leader;
    }
  }
  return req->role == CommitRequest::Role::LEADER;
}

void TxnManager::ReleaseOrHandoffLeader() {
  CommitRequest* next_leader = nullptr;
  {
    std::lock_guard<std::mutex> q_lock(commit_queue_mu_);
    if (commit_queue_.empty()) {
      assert(queued_dml_count_ == 0 && queued_dml_bytes_ == 0 &&
             queued_barrier_count_ == 0 && queued_force_solo_count_ == 0);
      active_leader_ = false;
      leader_dml_bytes_ = 0;
      return;
    }

    next_leader = commit_queue_.front();
    commit_queue_.pop_front();
    if (next_leader->is_barrier) {
      --queued_barrier_count_;
      leader_dml_bytes_ = 0;
    } else {
      --queued_dml_count_;
      if (next_leader->force_solo) {
        --queued_force_solo_count_;
      }
      queued_dml_bytes_ -= next_leader->estimated_bytes;
      leader_dml_bytes_ = next_leader->estimated_bytes;
    }
  }

  // Critical C++ lifetime rule: `next_leader` lives on the waiter's stack.
  // Hold `next_leader->mu` across `notify_one()` so a spuriously woken waiter
  // cannot observe `role == LEADER`, complete its commit, and destroy its stack
  // frame while `notify_one()` is still accessing `next_leader->cv`.
  std::lock_guard<std::mutex> next_lock(next_leader->mu);
  next_leader->role = CommitRequest::Role::LEADER;
  next_leader->cv.notify_one();
}

void TxnManager::NotifyFollowerLocked(CommitRequest* req, Status status,
                                      uint64_t commit_ts, bool bumped_ts) {
  // Hold `req->mu` across `cv.notify_one()` for the exact same stack-lifetime
  // UAF prevention: a spuriously woken Follower cannot unwind `Commit()` and
  // destroy `req` before `notify_one()` returns.
  std::lock_guard<std::mutex> lock(req->mu);
  req->status = std::move(status);
  req->commit_ts = commit_ts;
  req->bumped_ts = bumped_ts;
  req->role = CommitRequest::Role::DONE;
  req->cv.notify_one();
}

// =============================================================================
// Write Staging, Conflict Validation & 3-Stage DML Group Commit
// =============================================================================

Status TxnManager::StageAndValidateTxnWrites(
    const Transaction& txn, uint64_t candidate_ts, uint64_t base_ts,
    StorageWriteBatch* batch, const InBatchWriteMap* in_batch_writes,
    const std::unordered_map<uint32_t, uint64_t>* in_flight_table_write_ts,
    const TxnDdlJournal* ddl_journal,
    const std::unordered_set<uint32_t>* suppress_auto_analyze_tids,
    const std::unordered_set<uint32_t>* suppress_change_capture_tids,
    bool track_ssi, bool capture_changes, StagedTxnWrites* out) const {
  assert(out != nullptr);
  *out = StagedTxnWrites{};

  constexpr size_t kValidationChunkSize = 256;
  constexpr size_t kBulkTxnCacheBypassWrites = 1000;
  constexpr uint64_t kMaxUdtTs = std::numeric_limits<uint64_t>::max();
  const size_t ssi_write_escalation_limit =
      (ssi_manager_ != nullptr) ? ssi_manager_->max_write_locks_per_table()
                                : SsiManager::kDefaultMaxWriteLocksPerTable;

  const size_t max_change_ring_bytes =
      (change_stream_ != nullptr) ? change_stream_->config().max_ring_bytes
                                  : 0u;

  const ScanReadOptions validation_read_opts =
      (txn.write_count() >= kBulkTxnCacheBypassWrites) ? kOlapScanReadOptions
                                                       : kOltpScanReadOptions;

  struct ChunkEntry {
    std::string logical_key;
    WriteEntry write_entry;
    uint64_t conflict_ts = 0;
    bool from_in_batch = false;
    bool in_batch_is_tombstone = false;
    uint64_t in_batch_commit_ts = 0;
    bool latest_was_live = false;
  };

  std::vector<ChunkEntry> chunk;
  chunk.reserve(kValidationChunkSize);

  std::vector<size_t> db_item_indices;
  std::vector<std::string_view> db_lookup_keys;
  std::vector<uint64_t> db_commit_ts;
  std::vector<bool> db_found;

  std::vector<size_t> notfound_indices;
  std::vector<std::string_view> nf_lookup_keys;
  std::vector<bool> nf_found;
  std::vector<std::string_view> range_probe_keys;
  std::vector<uint64_t> range_probe_start_ts;
  std::vector<bool> range_has_put;

  auto decode_table_row_tid =
      [&](std::string_view lk) noexcept -> std::optional<uint32_t> {
    if (lk.size() < 6 ||
        static_cast<uint8_t>(lk[0]) != KeyCodec::kTablePrefix ||
        lk[5] != '\0') {
      return std::nullopt;
    }
    const uint32_t raw_id =
        (static_cast<uint32_t>(static_cast<uint8_t>(lk[1])) << 24) |
        (static_cast<uint32_t>(static_cast<uint8_t>(lk[2])) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(lk[3])) << 8) |
        static_cast<uint32_t>(static_cast<uint8_t>(lk[4]));
    if (raw_id == 0) {
      return std::nullopt;
    }
    return txn.ResolveLogicalTableId(raw_id);
  };

  // Validates the accumulated ascending-order chunk with ONE batched native
  // `DB::MultiGet` call (plus batched NotFound conflict probes when needed)
  // and immediately appends validated writes into `batch`.
  auto flush_chunk = [&]() -> Status {
    if (chunk.empty()) {
      return Status::Ok();
    }

    db_item_indices.clear();
    db_lookup_keys.clear();
    db_item_indices.reserve(chunk.size());
    db_lookup_keys.reserve(chunk.size());

    for (size_t i = 0; i < chunk.size(); ++i) {
      if (!chunk[i].from_in_batch) {
        db_item_indices.push_back(i);
        db_lookup_keys.emplace_back(chunk[i].logical_key);
      }
    }

    if (!db_lookup_keys.empty()) {
      // `ForEachCommittedWrite` yields keys in strictly ascending order, so
      // `db_lookup_keys` is already sorted for `sorted_input = true`. Pass
      // `values_out = nullptr` to skip row-payload copies during validation.
      // Reading at `kMaxUdtTs` observes prior Stage-1 batches already present
      // in RocksDB's MemTable.
      if (Status mg_st = engine_->MultiGetAtTimestamp(
              db_lookup_keys, kMaxUdtTs, /*values_out=*/nullptr, &db_commit_ts,
              &db_found, validation_read_opts);
          !mg_st.ok()) {
        return mg_st;
      }
    }

    notfound_indices.clear();
    size_t db_pos = 0;
    for (size_t i = 0; i < chunk.size(); ++i) {
      ChunkEntry& item = chunk[i];

      bool latest_exists = false;
      bool latest_is_tombstone = false;
      uint64_t latest_ts = 0;

      if (item.from_in_batch) {
        latest_exists = true;
        latest_is_tombstone = item.in_batch_is_tombstone;
        latest_ts = item.in_batch_commit_ts;
      } else {
        assert(db_pos < db_item_indices.size() && db_item_indices[db_pos] == i);
        if (db_found[db_pos]) {
          latest_exists = true;
          latest_is_tombstone = false;
          latest_ts = db_commit_ts[db_pos];
        }
        ++db_pos;
      }

      // Preserve whether a committed non-tombstone version existed prior to
      // this write so `DELETE` decrements `net_row_delta` strictly when
      // deleting an actually live committed row (making same-txn
      // `INSERT -> DELETE` net 0 without touching `WriteEntry` layout).
      item.latest_was_live = (latest_exists && !latest_is_tombstone);

      if (!item.write_entry.is_delete &&
          item.write_entry.intent == WriteIntent::INSERT) {
        // Concurrent INSERTs enforce uniqueness before timestamp checks so
        // PostgreSQL clients observe SQLSTATE 23505 (unique_violation), while
        // an INSERT following a tombstone (or a `TIERED` `COLD` partition
        // 2-byte `{0x00, 0x00}` cold patch tombstone on a `0x01` table key)
        // succeeds at a newer commit_ts.
        //
        // Zero-overhead OLTP fast path: only on the rare collision case where
        // `db_found` is true for a `0x01` table key do we fetch the value to
        // test `RowCodec::IsColdPatchTombstone`.
        if (latest_exists && !latest_is_tombstone && !item.from_in_batch &&
            !item.logical_key.empty() &&
            static_cast<uint8_t>(item.logical_key[0]) ==
                KeyCodec::kTablePrefix) {
          std::string existing_val;
          auto val_res = engine_->GetAtTimestamp(
              item.logical_key, kMaxUdtTs, &existing_val,
              /*commit_ts_out=*/nullptr, validation_read_opts);
          if (!val_res.ok()) {
            return val_res.status();
          }
          if (val_res.value() && RowCodec::IsColdPatchTombstone(existing_val)) {
            latest_is_tombstone = true;
            item.latest_was_live = false;
          }
        }
        if (latest_exists && !latest_is_tombstone) {
          return Status::Error(
              SqlState::UNIQUE_VIOLATION,
              "duplicate key value violates unique constraint");
        }
      } else {
        if (latest_exists) {
          // First-Committer-Wins: covers both live newer versions in RocksDB
          // (including in-flight Stage 2 MemTable writes) and same-batch
          // `in_batch_writes` live OR tombstone writes.
          if (latest_ts > item.conflict_ts) {
            return Status::Error(
                SqlState::SERIALIZATION_FAILURE,
                "could not serialize access due to concurrent update");
          }
        } else {
          // Defer DB NotFound validation so all NotFound keys in this chunk
          // share batched `MultiGetAtTimestamp(..., conflict_ts)` and
          // `BatchHasPutInTimestampRange(..., base_ts)` calls.
          notfound_indices.push_back(i);
        }
      }
    }

    // Batched NotFound validation for UPDATE / DELETE keys absent at kMaxUdtTs:
    //   1. Detect rows live at `conflict_ts` and subsequently deleted (`40001`)
    //      via batched `MultiGetAtTimestamp` grouped by distinct `conflict_ts`.
    //   2. For keys still absent at `conflict_ts`, skip in O(1) whenever
    //      `max(TableWriteTsTracker::MaxWriteTs(tid),
    //      in_flight_table_write_ts[tid]) <= conflict_ts`.
    //   3. Probe remaining keys with ONE `BatchHasPutInTimestampRange` call
    //      bounded by `end_ts = base_ts` (`watermark_->AllocatedTs()`, NOT
    //      `VisibleTs()`, so in-flight Stage 2 MemTable writes are checked).
    if (!notfound_indices.empty()) {
      const uint64_t first_cts = chunk[notfound_indices[0]].conflict_ts;
      bool single_conflict_ts = true;
      for (size_t k = 1; k < notfound_indices.size(); ++k) {
        if (chunk[notfound_indices[k]].conflict_ts != first_cts) {
          single_conflict_ts = false;
          break;
        }
      }

      if (single_conflict_ts) {
        nf_lookup_keys.clear();
        nf_lookup_keys.reserve(notfound_indices.size());
        for (size_t idx : notfound_indices) {
          nf_lookup_keys.emplace_back(chunk[idx].logical_key);
        }
        if (Status mg_st = engine_->MultiGetAtTimestamp(
                nf_lookup_keys, first_cts, /*values_out=*/nullptr,
                /*commit_ts_out=*/nullptr, &nf_found, validation_read_opts);
            !mg_st.ok()) {
          return mg_st;
        }
        for (bool found_at_snap : nf_found) {
          if (found_at_snap) {
            return Status::Error(
                SqlState::SERIALIZATION_FAILURE,
                "could not serialize access due to concurrent update");
          }
        }
      } else {
        std::unordered_map<uint64_t, std::vector<std::string_view>> grouped;
        for (size_t idx : notfound_indices) {
          grouped[chunk[idx].conflict_ts].emplace_back(chunk[idx].logical_key);
        }
        for (const auto& [cts, group_keys] : grouped) {
          if (Status mg_st = engine_->MultiGetAtTimestamp(
                  group_keys, cts, /*values_out=*/nullptr,
                  /*commit_ts_out=*/nullptr, &nf_found, validation_read_opts);
              !mg_st.ok()) {
            return mg_st;
          }
          for (bool found_at_snap : nf_found) {
            if (found_at_snap) {
              return Status::Error(
                  SqlState::SERIALIZATION_FAILURE,
                  "could not serialize access due to concurrent update");
            }
          }
        }
      }

      range_probe_keys.clear();
      range_probe_start_ts.clear();
      range_probe_keys.reserve(notfound_indices.size());
      range_probe_start_ts.reserve(notfound_indices.size());

      for (size_t idx : notfound_indices) {
        const ChunkEntry& item = chunk[idx];
        if (base_ts <= item.conflict_ts) {
          continue;
        }

        // O(1) table-level skip for `0x01` row keys when neither committed
        // writes nor in-flight Stage 2 writes touched `tid` after
        // `conflict_ts`.
        if (const auto tid = decode_table_row_tid(item.logical_key);
            tid.has_value() && table_write_ts_tracker_ != nullptr) {
          uint64_t max_known_ts = table_write_ts_tracker_->MaxWriteTs(*tid);
          if (in_flight_table_write_ts != nullptr) {
            if (const auto it = in_flight_table_write_ts->find(*tid);
                it != in_flight_table_write_ts->end()) {
              max_known_ts = std::max(max_known_ts, it->second);
            }
          }
          if (max_known_ts <= item.conflict_ts) {
            continue;
          }
        }

        range_probe_keys.emplace_back(item.logical_key);
        range_probe_start_ts.push_back(item.conflict_ts + 1);
      }

      if (!range_probe_keys.empty()) {
        if (Status bp_st = engine_->BatchHasPutInTimestampRange(
                range_probe_keys, range_probe_start_ts, base_ts,
                &range_has_put);
            !bp_st.ok()) {
          return bp_st;
        }
        for (bool has_put : range_has_put) {
          if (has_put) {
            return Status::Error(
                SqlState::SERIALIZATION_FAILURE,
                "could not serialize access due to concurrent update");
          }
        }
      }
    }

    // All entries in `chunk` passed validation: stage directly into `batch`
    // (when non-null), collect bounded-RAM SSI / mutation tracking metadata,
    // and optionally capture subscribed `ChangeStream` events.
    for (auto& item : chunk) {
      if (batch != nullptr) {
        if (item.write_entry.is_delete) {
          batch->DeleteUdt(item.logical_key, candidate_ts);
        } else {
          batch->PutUdt(item.logical_key, candidate_ts, item.write_entry.value);
        }
      }

      if (track_ssi) {
        const uint32_t raw_id = SsiManager::DecodeKeyTableId(item.logical_key);
        const uint32_t table_id = txn.ResolveLogicalTableId(raw_id);
        if (!out->escalated_write_tables.contains(table_id)) {
          auto& keys = out->written_keys_by_table[table_id];
          if (keys.size() + 1 >= ssi_write_escalation_limit) {
            // Escalate early in Pass 1 to bound RAM to O(1) per table even for
            // multi-million-row SERIALIZABLE transactions.
            out->written_keys_by_table.erase(table_id);
            out->escalated_write_tables.insert(table_id);
          } else if (raw_id != 0 && table_id != raw_id &&
                     item.logical_key.size() >= 5) {
            // Normalize physical `storage_id` prefix bytes `[1..4]` to logical
            // `table_id` so committed write keys match SIRead predicates
            // captured against pre-`TRUNCATE` storage generations.
            std::string norm_key = item.logical_key;
            norm_key[1] = static_cast<char>((table_id >> 24) & 0xFFu);
            norm_key[2] = static_cast<char>((table_id >> 16) & 0xFFu);
            norm_key[3] = static_cast<char>((table_id >> 8) & 0xFFu);
            norm_key[4] = static_cast<char>(table_id & 0xFFu);
            keys.push_back(std::move(norm_key));
          } else {
            keys.push_back(item.logical_key);
          }
        }
      }

      if (const auto tid = decode_table_row_tid(item.logical_key);
          tid.has_value()) {
        // Always record `tid` for `TableWriteTsTracker` even when DDL skips
        // `AUTO-ANALYZE` counting (`TRUNCATE`, `DROP TABLE`).
        out->written_table_ids.insert(*tid);
        if (suppress_auto_analyze_tids == nullptr ||
            !suppress_auto_analyze_tids->contains(*tid)) {
          TableCommitStatsDelta& delta = out->table_mutations[*tid];
          delta.commit_ts = candidate_ts;
          ++delta.total_modifications;
          delta.written_bytes +=
              item.logical_key.size() + item.write_entry.value.size();

          if (!item.write_entry.is_delete &&
              item.write_entry.intent == WriteIntent::INSERT) {
            ++delta.net_row_delta;
          } else if (item.write_entry.is_delete && item.latest_was_live) {
            --delta.net_row_delta;
          } else if (!item.write_entry.is_delete &&
                     item.write_entry.intent == WriteIntent::COLD_DELETE) {
            --delta.net_row_delta;
          }
          // `WriteIntent::COLD_DELETE_NEW` deletes a row inserted earlier in
          // the same transaction -> exact net delta 0.

          if (!item.write_entry.is_delete &&
              !IsColdDeleteIntent(item.write_entry.intent) &&
              !RowCodec::IsColdPatchTombstone(item.write_entry.value) &&
              item.logical_key.size() > 6) {
            const std::string_view pk_suffix(item.logical_key.data() + 6,
                                             item.logical_key.size() - 6);
            if (delta.min_pk_prefix.empty() ||
                pk_suffix < delta.min_pk_prefix) {
              delta.min_pk_prefix.assign(pk_suffix);
            }
            if (delta.max_pk_prefix.empty() ||
                pk_suffix > delta.max_pk_prefix) {
              delta.max_pk_prefix.assign(pk_suffix);
            }
          }
        }

        // Full-table DDL rewrites (`eff.mark_rewritten`) rebuild any attached
        // columnar replica directly from snapshot post-commit, so skip BOTH
        // `ChangeEvent` capture and `has_uncaptured_table_writes` to prevent
        // bulk rewrites from overflowing the bounded `ChangeStream` ring or
        // triggering spurious `RESYNC_REQUIRED` on concurrent subscribers.
        const bool suppress_change_capture =
            suppress_change_capture_tids != nullptr &&
            suppress_change_capture_tids->contains(*tid);
        if (!suppress_change_capture) {
          if (capture_changes && change_stream_ != nullptr &&
              change_stream_->IsTableSubscribed(*tid)) {
            if (!out->change_events_oversized) {
              ChangeEvent ev;
              ev.table_id = *tid;
              ev.commit_ts = candidate_ts;
              ev.op =
                  item.write_entry.is_delete ? ChangeOp::DELETE : ChangeOp::PUT;
              ev.logical_pk.assign(item.logical_key.data() + 6,
                                   item.logical_key.size() - 6);
              if (!item.write_entry.is_delete) {
                ev.row_payload = item.write_entry.value;
              }

              const size_t ev_bytes = ChangeStream::EstimateEventBytes(ev);
              if (out->change_approx_bytes + ev_bytes > max_change_ring_bytes) {
                out->change_events_oversized = true;
                out->change_events.clear();
                out->change_events.shrink_to_fit();
                out->change_approx_bytes = 0;
              } else {
                out->change_approx_bytes += ev_bytes;
                out->change_events.push_back(std::move(ev));
              }
            }
          } else {
            out->has_uncaptured_table_writes = true;
          }
        }
      }

      if (in_batch_writes != nullptr) {
        const bool is_logical_tombstone =
            item.write_entry.is_delete ||
            IsColdDeleteIntent(item.write_entry.intent) ||
            (!item.logical_key.empty() &&
             static_cast<uint8_t>(item.logical_key[0]) ==
                 KeyCodec::kTablePrefix &&
             RowCodec::IsColdPatchTombstone(item.write_entry.value));
        out->pending_in_batch_updates.emplace_back(std::move(item.logical_key),
                                                   is_logical_tombstone);
      }
    }

    chunk.clear();
    return Status::Ok();
  };

  // Mark a `WriteBatch` savepoint when staging directly so any conflict, I/O
  // error, or subsequent SSI failure unwinds this transaction's staged writes
  // in O(1) without disturbing earlier accepted siblings in a coalesced Group
  // Commit batch. Validate-only mode (`batch == nullptr`) skips WriteBatch ops.
  if (batch != nullptr) {
    batch->SetSavePoint();
  }

  Status stage_status = Status::Ok();
  const Status scan_st = txn.write_buffer_.ForEachCommittedWrite(
      [&](std::string_view logical_key, const WriteEntry& entry,
          std::optional<uint64_t> recorded_conflict_ts) -> bool {
        // Intercept `KeyCodec::kMetaPrefix (0x03)` keys strictly for
        // `Catalog`'s `SnapshotCatalog` DDL commit validation (never subjected
        // to `read_ts_` FCW, SSI write-key tracking, or `AUTO-ANALYZE`).
        if (!logical_key.empty() &&
            static_cast<uint8_t>(logical_key[0]) == KeyCodec::kMetaPrefix) {
          out->meta_writes.push_back(StagedMetaWrite{
              std::string(logical_key),
              entry.is_delete,
              entry.value,
          });
          return true;
        }

        if (ddl_journal != nullptr && ddl_journal->IsKeyDropped(logical_key)) {
          return true;
        }

        // Fast-path `KeyCodec::kBlobPrefix (0x04)` TOAST blob mutations:
        //   - Single-owner blob lifecycle guarantees every new `blob_id` is
        //     globally unique and tombstones are serialized by the owning
        //     `0x01` row's lock and FCW/SSI checks.
        //   - Bypass FCW, `SsiManager` (`DecodeKeyTableId` returns 0 for 0x04),
        //     `TableWriteTsTracker`, `AUTO-ANALYZE`, and `ChangeStream`.
        if (KeyCodec::IsBlobKey(logical_key)) {
          out->has_surviving_data_writes = true;
          if (!entry.is_delete && logical_key.size() >= 5) {
            const uint32_t raw_id =
                (static_cast<uint32_t>(static_cast<uint8_t>(logical_key[1]))
                 << 24) |
                (static_cast<uint32_t>(static_cast<uint8_t>(logical_key[2]))
                 << 16) |
                (static_cast<uint32_t>(static_cast<uint8_t>(logical_key[3]))
                 << 8) |
                static_cast<uint32_t>(static_cast<uint8_t>(logical_key[4]));
            if (raw_id != 0) {
              const uint32_t tid = txn.ResolveLogicalTableId(raw_id);
              if (suppress_auto_analyze_tids == nullptr ||
                  !suppress_auto_analyze_tids->contains(tid)) {
                // Account external TOAST blob bytes in `written_bytes`
                // (without modifying row counts) so `APPEND_ONLY`
                // byte-threshold staging flushes trigger accurately on wide
                // TOASTed rows as well as inline rows.
                TableCommitStatsDelta& delta = out->table_mutations[tid];
                delta.commit_ts = candidate_ts;
                delta.written_bytes += logical_key.size() + entry.value.size();
              }
            }
          }
          if (batch != nullptr) {
            if (entry.is_delete) {
              batch->DeleteUdt(logical_key, candidate_ts);
            } else {
              batch->PutUdt(logical_key, candidate_ts, entry.value);
            }
          }
          return true;
        }
        out->has_surviving_data_writes = true;

        uint64_t conflict_ts = txn.read_ts_;
        if (txn.isolation_level_ == IsolationLevel::READ_COMMITTED &&
            recorded_conflict_ts.has_value()) {
          conflict_ts = *recorded_conflict_ts;
        }

        ChunkEntry item;
        item.logical_key.assign(logical_key.data(), logical_key.size());
        item.write_entry = entry;
        item.conflict_ts = conflict_ts;

        if (in_batch_writes != nullptr) {
          if (const auto batch_it = in_batch_writes->find(logical_key);
              batch_it != in_batch_writes->end()) {
            item.from_in_batch = true;
            item.in_batch_is_tombstone = batch_it->second.is_tombstone;
            item.in_batch_commit_ts = batch_it->second.commit_ts;
          }
        }

        chunk.push_back(std::move(item));
        if (chunk.size() >= kValidationChunkSize) {
          stage_status = flush_chunk();
          return stage_status.ok();
        }
        return true;
      });

  if (stage_status.ok() && scan_st.ok()) {
    stage_status = flush_chunk();
  }

  Status final_st = !stage_status.ok() ? stage_status : scan_st;
  if (!final_st.ok()) {
    if (batch != nullptr) {
      (void)batch->RollbackToSavePoint();
    }
    return final_st;
  }

  return Status::Ok();
}

Status TxnManager::ExecuteDmlGroupBatch(CommitRequest* leader_req) {
  // ===========================================================================
  // Stage 1: Drain Queue -> Validate -> Encode -> Fast WAL Append (`sync=false`)
  // ===========================================================================
  // Optional `delay_us` accumulation window + FIFO queue drain of non-barrier,
  // non-force_solo DML requests up to `max_batch_size` / `max_batch_bytes`.
  // Stops strictly before any barrier or `force_solo` request so transactional
  // DDL and spilled transactions always execute solo on their calling threads.
  std::vector<CommitRequest*> batch;
  batch.push_back(leader_req);
  uint64_t batch_bytes = leader_req->estimated_bytes;

  if (!leader_req->force_solo) {
    std::unique_lock<std::mutex> q_lock(commit_queue_mu_);
    uint64_t eff_delay_us = 0;
    uint64_t seal_size_threshold = group_commit_config_.max_batch_size;
    if (group_commit_config_.delay_us > 0) {
      // Bound wait duration to avoid `steady_clock::time_point` overflow while
      // preserving exact explicit `delay_us` / `max_batch_size` semantics.
      constexpr uint64_t kMaxDelayUs = 60ULL * 1000ULL * 1000ULL;
      eff_delay_us = std::min(group_commit_config_.delay_us, kMaxDelayUs);
    } else if (sync_wal_ && group_commit_config_.max_batch_size >= 2 &&
               !has_test_hooks_.load(std::memory_order_acquire)) {
      eff_delay_us = adaptive_stage1_delay_us_.load(std::memory_order_acquire);
      if (eff_delay_us > 0) {
        seal_size_threshold = std::min<uint64_t>(
            group_commit_config_.max_batch_size,
            adaptive_target_wave_txns_.load(std::memory_order_acquire));
      }
    }

    if (eff_delay_us > 0) {
      const auto deadline = std::chrono::steady_clock::now() +
                            std::chrono::microseconds(eff_delay_us);
      auto ready_to_seal = [&]() -> bool {
        return queued_barrier_count_ > 0 || queued_force_solo_count_ > 0 ||
               queued_dml_count_ + 1 >= seal_size_threshold ||
               queued_dml_count_ + 1 >= group_commit_config_.max_batch_size ||
               leader_req->estimated_bytes + queued_dml_bytes_ >=
                   group_commit_config_.max_batch_bytes;
      };
      if (!ready_to_seal()) {
        q_lock.unlock();
        {
          ScopedWaitEvent wait_event(leader_req->activity, "WAL",
                                     "GroupCommit");
          ScopedBlockingWait blocking_wait;
          q_lock.lock();
          (void)leader_wait_cv_.wait_until(q_lock, deadline, ready_to_seal);
          q_lock.unlock();
        }
        q_lock.lock();
      }
    }

    while (!commit_queue_.empty() && !commit_queue_.front()->is_barrier &&
           !commit_queue_.front()->force_solo &&
           batch.size() < group_commit_config_.max_batch_size) {
      CommitRequest* candidate = commit_queue_.front();
      if (batch_bytes > group_commit_config_.max_batch_bytes ||
          candidate->estimated_bytes >
              group_commit_config_.max_batch_bytes - batch_bytes) {
        break;
      }

      commit_queue_.pop_front();
      --queued_dml_count_;
      queued_dml_bytes_ -= candidate->estimated_bytes;
      batch_bytes += candidate->estimated_bytes;
      batch.push_back(candidate);
    }
  }

  // Determine up front whether any member requires `SsiManager` validation so
  // we drain in-flight `SERIALIZABLE` Stage 2/3 batches strictly BEFORE
  // staging or calling `SsiManager::ValidateCommit()`. Non-SSI batches
  // (`READ COMMITTED` / `REPEATABLE READ`) never wait.
  bool batch_has_any_ssi_candidate = false;
  if (ssi_manager_ != nullptr) {
    for (const CommitRequest* r : batch) {
      if (r->txn->isolation_level_ == IsolationLevel::SERIALIZABLE &&
          !r->txn->safe_snapshot_exempt_) {
        batch_has_any_ssi_candidate = true;
        break;
      }
    }
  }

  // Check fail-stop WAL poisoning, enforce the SSI exclusion gate if needed,
  // and snapshot conservative `in_flight_table_write_ts_` bounds for Stage 1's
  // O(1) deleted-key skip in one `publish_mu_` critical section.
  std::unordered_map<uint32_t, uint64_t> in_flight_table_ts_snapshot;
  Status pre_stage_poison_err = Status::Ok();
  bool pre_stage_poisoned = false;
  {
    std::unique_lock<std::mutex> p_lock(publish_mu_);
    if (batch_has_any_ssi_candidate && in_flight_ssi_batches_ > 0 &&
        !wal_sync_poisoned_) {
      p_lock.unlock();
      {
        ScopedWaitEvent wait_event(leader_req->activity, "WAL",
                                   "SsiPipelineDrain");
        ScopedBlockingWait blocking_wait;
        p_lock.lock();
        publish_cv_.wait(p_lock, [&]() {
          return in_flight_ssi_batches_ == 0 || wal_sync_poisoned_;
        });
        p_lock.unlock();
      }
      p_lock.lock();
    }

    if (wal_sync_poisoned_) {
      pre_stage_poisoned = true;
      pre_stage_poison_err = wal_sync_error_;
    } else {
      in_flight_table_ts_snapshot = in_flight_table_write_ts_;
    }
  }

  if (pre_stage_poisoned) {
    ReleaseOrHandoffLeader();
    for (size_t i = 1; i < batch.size(); ++i) {
      NotifyFollowerLocked(batch[i], pre_stage_poison_err, /*commit_ts=*/0,
                           /*bumped_ts=*/false);
    }
    return pre_stage_poison_err;
  }

  // Sequential single-pass MVCC validation + UDT WriteBatch staging +
  // same-batch SSI validation across `batch`. Rejected transactions (`23505` /
  // `40001`) roll back their `WriteBatch` savepoint in O(1), leaving
  // `merged_batch`, `in_batch_writes`, and `SsiManager` untouched so innocent
  // siblings still commit together and consume no wasted timestamps.
  struct AcceptedTxn {
    CommitRequest* req = nullptr;
    uint64_t commit_ts = 0;
    bool track_ssi = false;
    std::unordered_map<uint32_t, std::vector<std::string>>
        written_keys_by_table;
    std::unordered_set<uint32_t> escalated_write_tables;
    SsiPreparedCommit ssi_prepared;
    bool has_pax_ops = false;
  };

  std::vector<AcceptedTxn> accepted_txns;
  accepted_txns.reserve(batch.size());

  // Owned `std::string` keys in `in_batch_writes` never dangle even if a
  // transaction's write buffer spilled; skipped entirely when `batch.size() == 1`.
  const bool track_in_batch = (batch.size() > 1);
  InBatchWriteMap in_batch_writes;
  StorageWriteBatch merged_batch = engine_->NewWriteBatch();

  // Only the active Stage 1 Leader ever allocates from `watermark_`, so
  // `base_ts` remains constant throughout this loop and
  // `AllocateBatch(accepted_count)` is guaranteed to return
  // `[base_ts + 1, base_ts + accepted_count]`.
  const uint64_t base_ts = watermark_->AllocatedTs();

  // Sample `SubscriptionEpoch()` (`seq_cst`) STRICTLY BEFORE checking
  // `HasAnySubscriber()` / `IsTableSubscribed()`. Paired with Stage 3's
  // post-`watermark_->Complete()` epoch check, this guarantees Dekker total
  // ordering so no subscriber attaching between Stage 1 and Stage 3 can ever
  // suffer a silent event gap.
  const uint64_t stage1_sub_epoch =
      (change_stream_ != nullptr) ? change_stream_->SubscriptionEpoch() : 0u;
  const bool capture_changes =
      change_stream_ != nullptr && change_stream_->HasAnySubscriber();
  const size_t max_change_ring_bytes =
      (change_stream_ != nullptr) ? change_stream_->config().max_ring_bytes
                                  : 0u;
  ChangeBatch staged_change_batch;
  bool batch_change_oversized = false;
  bool batch_has_uncaptured_table_writes = false;

  // Deduplicated per-table high-water commit timestamps and statistics deltas
  // across all accepted transactions in this atomically published group batch.
  std::unordered_map<uint32_t, TableCommitStatsDelta> batch_table_mutations;
  std::unordered_map<uint32_t, uint64_t> batch_written_table_max_ts;

  // Snapshot optional PAX ledger stage/publish callbacks once strictly outside
  // `publish_mu_` so Stage 3 never nests `test_hook_mu_` under `publish_mu_`.
  StagePaxLedgerOpsCallback stage_pax_cb;
  PublishPaxLedgerOpsCallback publish_pax_cb;
  {
    std::lock_guard<std::mutex> lock(test_hook_mu_);
    stage_pax_cb = stage_pax_ledger_cb_;
    publish_pax_cb = publish_pax_ledger_cb_;
  }
  struct PendingPaxPublish {
    uint64_t commit_ts = 0;
    std::vector<StagedPaxSegmentOp> ops;
  };
  std::vector<PendingPaxPublish> batch_pax_publish_items;

  for (CommitRequest* r : batch) {
    const uint64_t accepted_so_far = accepted_txns.size();
    if (base_ts == std::numeric_limits<uint64_t>::max() ||
        accepted_so_far >= std::numeric_limits<uint64_t>::max() - base_ts) {
      r->status = Status::Error(
          SqlState::INTERNAL_ERROR,
          "TxnManager::Commit exhausted uint64_t commit timestamps");
      continue;
    }
    const uint64_t candidate_ts = base_ts + accepted_so_far + 1;

    const bool track_ssi =
        r->txn->isolation_level_ == IsolationLevel::SERIALIZABLE &&
        !r->txn->safe_snapshot_exempt_ && ssi_manager_ != nullptr;

    StagedTxnWrites staged;
    Status stage_st = StageAndValidateTxnWrites(
        *r->txn, candidate_ts, base_ts, &merged_batch,
        track_in_batch ? &in_batch_writes : nullptr,
        &in_flight_table_ts_snapshot, /*ddl_journal=*/nullptr,
        /*suppress_auto_analyze_tids=*/nullptr,
        /*suppress_change_capture_tids=*/nullptr, track_ssi,
        capture_changes && !batch_change_oversized, &staged);
    if (!stage_st.ok()) {
      r->status = std::move(stage_st);
      continue;
    }

    // Stage any non-barrier DML PAX segment registrations (`TxnPaxWriteBuffer`)
    // directly into `merged_batch` under the active savepoint, and record
    // table-level write touches for `TableWriteTsTracker` + `SERIALIZABLE` SSI.
    const std::span<const StagedPaxSegmentOp> pax_ops =
        r->txn->pax_write_buffer_.CommittedOps();
    if (!pax_ops.empty()) {
      if (!stage_pax_cb) {
        (void)merged_batch.RollbackToSavePoint();
        r->status = Status::Error(
            SqlState::INTERNAL_ERROR,
            "TxnManager::Commit: PAX ledger stage callback is not installed");
        continue;
      }
      if (Status pax_st = stage_pax_cb(pax_ops, candidate_ts, &merged_batch);
          !pax_st.ok()) {
        (void)merged_batch.RollbackToSavePoint();
        r->status = std::move(pax_st);
        continue;
      }
      for (const StagedPaxSegmentOp& op : pax_ops) {
        if (op.table_id != 0) {
          staged.written_table_ids.insert(op.table_id);
          if (op.op == PaxLedgerOpKind::REGISTER_SEGMENT && op.row_count > 0) {
            TableCommitStatsDelta& delta = staged.table_mutations[op.table_id];
            delta.commit_ts = candidate_ts;
            delta.pax_direct_rows += op.row_count;
          }
          if (track_ssi) {
            staged.escalated_write_tables.insert(op.table_id);
          }
        }
      }
    }

    // Stage coalesced Continuous Aggregate dirty-bucket markers into `cf_sys`
    // under the active per-txn `SavePoint` strictly BEFORE SSI validation so
    // any SSI conflict rolls back the `cagg_dirty:` puts automatically.
    const std::vector<CaggDirtyEntry> cagg_dirty =
        r->txn->cagg_dirty_tracker_.BuildMergedEntries();
    for (const CaggDirtyEntry& e : cagg_dirty) {
      merged_batch.PutSys(
          KeyCodec::EncodeCaggDirtyKey(e.cagg_id, candidate_ts),
          KeyCodec::EncodeCaggDirtyValue(e.min_ts, e.max_ts, e.full_resync));
    }

    SsiPreparedCommit ssi_prepared;
    if (track_ssi) {
      if (Status ssi_st = ssi_manager_->ValidateCommit(
              r->txn->txn_id_, candidate_ts, staged.written_keys_by_table,
              &ssi_prepared, /*dropped_table_ids=*/{},
              staged.escalated_write_tables);
          !ssi_st.ok()) {
        (void)merged_batch.RollbackToSavePoint();
        r->status = std::move(ssi_st);
        continue;
      }
    }

    // Transaction accepted into the merged WAL batch: commit its savepoint and
    // publish its keys into `in_batch_writes` so later siblings observe them.
    (void)merged_batch.PopSavePoint();
    if (!pax_ops.empty()) {
      batch_pax_publish_items.push_back(PendingPaxPublish{
          candidate_ts,
          std::vector<StagedPaxSegmentOp>(pax_ops.begin(), pax_ops.end()),
      });
    }
    if (track_in_batch) {
      for (auto& [lk, is_del] : staged.pending_in_batch_updates) {
        in_batch_writes.insert_or_assign(std::move(lk),
                                         InBatchKeyState{
                                             .commit_ts = candidate_ts,
                                             .is_tombstone = is_del,
                                         });
      }
    }

    for (const auto& [tid, delta] : staged.table_mutations) {
      batch_table_mutations[tid].MergeFrom(delta);
    }
    for (uint32_t tid : staged.written_table_ids) {
      auto& max_slot = batch_written_table_max_ts[tid];
      if (candidate_ts > max_slot) {
        max_slot = candidate_ts;
      }
    }

    if (staged.has_uncaptured_table_writes) {
      batch_has_uncaptured_table_writes = true;
    }

    if (capture_changes && !batch_change_oversized) {
      if (staged.change_events_oversized ||
          staged_change_batch.approx_bytes + staged.change_approx_bytes >
              max_change_ring_bytes) {
        batch_change_oversized = true;
        staged_change_batch.events.clear();
        staged_change_batch.approx_bytes = 0;
      } else if (!staged.change_events.empty()) {
        staged_change_batch.approx_bytes += staged.change_approx_bytes;
        staged_change_batch.events.reserve(staged_change_batch.events.size() +
                                           staged.change_events.size());
        for (ChangeEvent& ev : staged.change_events) {
          staged_change_batch.events.push_back(std::move(ev));
        }
      }
    }

    r->status = Status::Ok();
    r->commit_ts = candidate_ts;
    r->bumped_ts = true;
    accepted_txns.push_back(AcceptedTxn{
        .req = r,
        .commit_ts = candidate_ts,
        .track_ssi = track_ssi,
        .written_keys_by_table = std::move(staged.written_keys_by_table),
        .escalated_write_tables = std::move(staged.escalated_write_tables),
        .ssi_prepared = std::move(ssi_prepared),
        .has_pax_ops = !pax_ops.empty(),
    });
  }

  // All-rejected batch (`accepted_count == 0`): skip timestamp allocation,
  // `before_write_batch_hook_`, and `engine_->WriteBatch` (0 fsyncs), release
  // or hand off leadership cleanly, and wake Followers with their per-txn
  // conflict errors.
  if (accepted_txns.empty()) {
    ReleaseOrHandoffLeader();
    for (size_t i = 1; i < batch.size(); ++i) {
      NotifyFollowerLocked(batch[i], batch[i]->status, /*commit_ts=*/0,
                           /*bumped_ts=*/false);
    }
    return leader_req->status;
  }

  // Allocate contiguous timestamps from `CommitWatermarkTracker`, stamp ONE
  // `meta:last_commit_ts = max_ts`, and append the merged batch into RocksDB's
  // MemTable + WAL WITHOUT waiting for `fsync` (`sync_wal = false`).
  const uint64_t accepted_count = accepted_txns.size();
  std::vector<uint64_t> pending_ssi_ids;
  pending_ssi_ids.reserve(accepted_count);
  for (const AcceptedTxn& item : accepted_txns) {
    if (item.track_ssi) {
      pending_ssi_ids.push_back(item.req->txn->txn_id_);
    }
  }
  const bool batch_has_ssi = !pending_ssi_ids.empty();

  auto first_ts_res = watermark_->AllocateBatch(accepted_count);
  if (!first_ts_res.ok()) {
    if (batch_has_ssi && ssi_manager_) {
      ssi_manager_->CancelPendingCommits(pending_ssi_ids);
    }
    for (AcceptedTxn& item : accepted_txns) {
      item.req->status = first_ts_res.status();
      item.req->commit_ts = 0;
      item.req->bumped_ts = false;
    }
    ReleaseOrHandoffLeader();
    for (size_t i = 1; i < batch.size(); ++i) {
      NotifyFollowerLocked(batch[i], batch[i]->status, /*commit_ts=*/0,
                           /*bumped_ts=*/false);
    }
    return leader_req->status;
  }

  const uint64_t first_ts = first_ts_res.value();
  assert(first_ts == base_ts + 1 &&
         "Active Leader timestamp allocation diverged from base_ts");
  const uint64_t max_ts = base_ts + accepted_count;
  merged_batch.PutSys(kLastCommitTsMetaKey, txn_detail::EncodeUint64BE(max_ts));

  Status write_status = InvokeBeforeWriteBatchHook(accepted_count);
  if (write_status.ok()) {
    for (const AcceptedTxn& item : accepted_txns) {
      if (item.has_pax_ops) {
        item.req->txn->pax_submitted_to_wal_.store(true,
                                                   std::memory_order_release);
      }
    }
    write_status = engine_->WriteBatch(&merged_batch, /*sync_wal=*/false);
  }

  // Stage 1 pre-MemTable failure (hook or `WriteBatch(sync=false)` error):
  // zero bytes entered RocksDB MemTable, so unwind cleanly via
  // `RollbackOrSettle` without poisoning `TxnManager`.
  if (!write_status.ok()) {
    if (batch_has_ssi && ssi_manager_) {
      ssi_manager_->CancelPendingCommits(pending_ssi_ids);
    }
    watermark_->RollbackOrSettle(first_ts, accepted_count);
    stat_failed_batches_.fetch_add(1, std::memory_order_relaxed);

    for (AcceptedTxn& item : accepted_txns) {
      item.req->status = write_status;
      item.req->commit_ts = 0;
      item.req->bumped_ts = false;
    }

    ReleaseOrHandoffLeader();
    RSQL_LOG(TXN, ERROR, "group_commit_write_batch_failed",
             KV("first_ts", first_ts), KV("max_ts", max_ts),
             KV("accepted_count", accepted_count),
             KV("sqlstate", write_status.sql_state()),
             KV("msg", write_status.message()));
    for (size_t i = 1; i < batch.size(); ++i) {
      NotifyFollowerLocked(batch[i], batch[i]->status, /*commit_ts=*/0,
                           /*bumped_ts=*/false);
    }
    return leader_req->status;
  }

  // Stage 1 succeeded: publish in-flight SSI and per-table write watermarks
  // under `publish_mu_`, release `written_to_wal_ts_`, and IMMEDIATELY hand
  // off Stage 1 leadership so the next queued batch begins draining,
  // validating, and appending to WAL concurrently with this batch's Stage 2
  // `SyncWAL()`.
  {
    std::lock_guard<std::mutex> p_lock(publish_mu_);
    if (batch_has_ssi) {
      ++in_flight_ssi_batches_;
    }
    for (const auto& [tid, max_tid_ts] : batch_written_table_max_ts) {
      auto& slot = in_flight_table_write_ts_[tid];
      if (max_tid_ts > slot) {
        slot = max_tid_ts;
      }
    }
  }
  written_to_wal_ts_.store(max_ts, std::memory_order_release);
  ReleaseOrHandoffLeader();
  InvokeBeforeStage2Hook(max_ts);

  // ===========================================================================
  // Stage 2: Decoupled Coalesced `SyncWAL()` (`wal_sync_mu_` + `wal_sync_cv_`)
  // ===========================================================================
  Status sync_status = Status::Ok();
  if (sync_wal_ && !wal_sync_poisoned_fast_.load(std::memory_order_acquire)) {
    // Lock-free fast path: `synced_ts_` only advances with `release` after
    // `engine_->SyncWAL()` returns `Status::Ok()`. Already-durable batches skip
    // `wal_sync_mu_` completely so they never suffer mutex-convoy stalls behind
    // an unrelated in-flight `SyncWAL()`.
    if (synced_ts_.load(std::memory_order_acquire) >= max_ts) {
      stat_coalesced_wal_syncs_.fetch_add(1, std::memory_order_relaxed);
    } else {
      std::unique_lock<std::mutex> sync_lock(wal_sync_mu_);
      for (;;) {
        // Strict check order:
        //   1. Already durably covered by a completed `SyncWAL()` (matches the
        //      lock-free fast path even if a subsequent batch failed).
        //   2. Earlier Stage-2 failure: propagate `wal_sync_fail_status_` so an
        //      out-of-order earlier batch (`first_ts < failed_batch.first_ts`)
        //      enters Stage 3 with `!sync_status.ok()`, poisons `publish_mu_`,
        //      and NEVER publishes unsynced MemTable writes!
        //   3. Stage-3 fail-stop poison already published under `publish_mu_`.
        //   4. Another Leader owns `SyncWAL()`: wait on `wal_sync_cv_` wrapped
        //      in `ScopedBlockingWait` so scheduler compute tokens stay free.
        //   5. Claim `wal_sync_in_progress_ = true` and execute `SyncWAL()`
        //      with `wal_sync_mu_` UNLOCKED.
        if (synced_ts_.load(std::memory_order_acquire) >= max_ts) {
          stat_coalesced_wal_syncs_.fetch_add(1, std::memory_order_relaxed);
          break;
        }
        if (wal_sync_failed_) {
          sync_status = wal_sync_fail_status_;
          break;
        }
        if (wal_sync_poisoned_fast_.load(std::memory_order_acquire)) {
          break;
        }
        if (wal_sync_in_progress_) {
          sync_lock.unlock();
          {
            ScopedWaitEvent wait_event(leader_req->activity, "WAL",
                                       "WalSyncWait");
            ScopedBlockingWait blocking_wait;
            sync_lock.lock();
            wal_sync_cv_.wait(sync_lock, [&]() {
              return !wal_sync_in_progress_ ||
                     synced_ts_.load(std::memory_order_acquire) >= max_ts ||
                     wal_sync_failed_ ||
                     wal_sync_poisoned_fast_.load(std::memory_order_acquire);
            });
            sync_lock.unlock();
          }
          sync_lock.lock();
          continue;
        }

        wal_sync_in_progress_ = true;

        // Optional Stage-2 straggler anti-ping-pong grace: if a partial wave
        // arrives right after `SyncWAL #K` woke a larger wave, sleep up to the
        // remaining EMA-scaled budget (`<= 200 us`) with zero mutexes held so
        // the woken wave appends to WAL before `SyncWAL #K+1`. Steady-state
        // full waves (`unsynced_txns >= last_synced_wave_txns_`) add 0 us.
        uint64_t stage2_grace_us = 0;
        std::chrono::steady_clock::time_point grace_deadline{};
        if (!leader_req->force_solo && group_commit_config_.delay_us == 0 &&
            group_commit_config_.max_batch_size >= 2 &&
            has_completed_wal_sync_ && last_synced_wave_txns_ >= 2u &&
            ema_wal_sync_us_ >= kAdaptiveMinSyncUs &&
            !has_test_hooks_.load(std::memory_order_acquire)) {
          const uint64_t cur_written =
              written_to_wal_ts_.load(std::memory_order_acquire);
          const uint64_t cur_synced =
              synced_ts_.load(std::memory_order_relaxed);
          const uint64_t unsynced_txns =
              (cur_written > cur_synced) ? (cur_written - cur_synced) : 0u;
          if (unsynced_txns < last_synced_wave_txns_) {
            const uint64_t budget_us =
                std::min(ema_wal_sync_us_ / 16u, kAdaptiveMaxDelayUs);
            const auto now = std::chrono::steady_clock::now();
            const uint64_t since_last_sync_us =
                (now > last_sync_complete_tp_)
                    ? static_cast<uint64_t>(
                          std::chrono::duration_cast<std::chrono::microseconds>(
                              now - last_sync_complete_tp_)
                              .count())
                    : 0u;
            if (since_last_sync_us < budget_us) {
              stage2_grace_us = budget_us - since_last_sync_us;
              grace_deadline = now + std::chrono::microseconds(stage2_grace_us);
            }
          }
        }

        // Release `wal_sync_mu_` BEFORE any grace sleep, test hook, or
        // `engine_->SyncWAL()` syscall.
        sync_lock.unlock();

        uint64_t target_sync_ts = 0;
        uint64_t sync_elapsed_us = 0;
        {
          ScopedWaitEvent wait_event(leader_req->activity, "WAL", "WalSync");
          ScopedBlockingWait blocking_wait;
          if (stage2_grace_us > 0) {
            std::this_thread::sleep_until(grace_deadline);
          }
          sync_status = InvokeBeforeWalSyncHook(max_ts);
          if (sync_status.ok()) {
            // Snapshot `written_to_wal_ts_` right before `SyncWAL()` so every
            // overlapping Stage 1 batch whose `WriteBatch(sync=false)` already
            // returned is durably covered by this single fsync.
            target_sync_ts = written_to_wal_ts_.load(std::memory_order_acquire);
            const auto sync_start = std::chrono::steady_clock::now();
            sync_status = engine_->SyncWAL();
            const auto sync_end = std::chrono::steady_clock::now();
            if (sync_end > sync_start) {
              sync_elapsed_us = static_cast<uint64_t>(
                  std::chrono::duration_cast<std::chrono::microseconds>(
                      sync_end - sync_start)
                      .count());
            }

            // Surface severe WAL fsync stalls (>= 50 ms) strictly outside
            // `wal_sync_mu_` so disk I/O latency spikes are visible in ops logs.
            constexpr uint64_t kSlowWalSyncThresholdUs = 50'000u;
            if (sync_status.ok() &&
                sync_elapsed_us >= kSlowWalSyncThresholdUs) {
              RecordFlightEvent(LogComp::TXN, FlightEvent::WAL_SYNC_SLOW,
                                static_cast<int64_t>(sync_elapsed_us),
                                static_cast<int64_t>(first_ts),
                                static_cast<int64_t>(accepted_count));
              RSQL_LOG_EVERY_N_MS(
                  TXN, WARN, 5000, "wal_sync_slow",
                  KV("elapsed_ms",
                     LogFixed2{static_cast<double>(sync_elapsed_us) / 1000.0}),
                  KV("first_ts", first_ts), KV("max_ts", max_ts),
                  KV("batch_txns", accepted_count));
            }
          }
        }

        sync_lock.lock();
        wal_sync_in_progress_ = false;
        stat_wal_sync_calls_.fetch_add(1, std::memory_order_relaxed);
        if (sync_status.ok()) {
          const uint64_t prev_synced =
              synced_ts_.load(std::memory_order_relaxed);
          const uint64_t new_synced = std::max(prev_synced, target_sync_ts);
          synced_ts_.store(new_synced, std::memory_order_release);

          ema_wal_sync_us_ =
              has_completed_wal_sync_
                  ? ((ema_wal_sync_us_ * 3u + sync_elapsed_us) / 4u)
                  : sync_elapsed_us;
          last_synced_wave_txns_ =
              (new_synced > prev_synced) ? (new_synced - prev_synced) : 0u;
          last_sync_complete_tp_ = std::chrono::steady_clock::now();
          has_completed_wal_sync_ = true;

          const uint64_t budget_us =
              std::min(ema_wal_sync_us_ / 16u, kAdaptiveMaxDelayUs);
          const bool multi_writer =
              (last_synced_wave_txns_ >= 2u) ||
              (in_flight_dml_commits_.load(std::memory_order_relaxed) >= 2u);
          const bool enable_adaptive =
              (group_commit_config_.max_batch_size >= 2u) && multi_writer &&
              (ema_wal_sync_us_ >= kAdaptiveMinSyncUs);
          // Safe even when `max_batch_size == 1` (avoids `std::clamp` UB).
          const uint64_t target_wave = std::min<uint64_t>(
              std::max<uint64_t>(last_synced_wave_txns_, uint64_t{2}),
              uint64_t{group_commit_config_.max_batch_size});
          adaptive_target_wave_txns_.store(target_wave,
                                           std::memory_order_release);
          adaptive_stage1_delay_us_.store(enable_adaptive ? budget_us : 0u,
                                          std::memory_order_release);
        } else {
          if (!wal_sync_failed_) {
            wal_sync_failed_ = true;
            wal_sync_fail_status_ = sync_status;
          }
          adaptive_stage1_delay_us_.store(0u, std::memory_order_release);
        }
        wal_sync_cv_.notify_all();
        sync_lock.unlock();
        break;
      }
    }
  }

  // ===========================================================================
  // Stage 3: Strictly Ordered Publication (`publish_mu_`)
  // ===========================================================================
  bool published_ok = false;
  bool became_poisoned = false;
  Status publish_error = Status::Ok();
  {
    std::unique_lock<std::mutex> p_lock(publish_mu_);
    if (next_publish_ts_ != first_ts) {
      p_lock.unlock();
      {
        ScopedWaitEvent wait_event(leader_req->activity, "WAL",
                                   "CommitPublishOrder");
        ScopedBlockingWait blocking_wait;
        p_lock.lock();
        publish_cv_.wait(p_lock,
                         [&]() { return next_publish_ts_ == first_ts; });
        p_lock.unlock();
      }
      p_lock.lock();
    }

    if (!sync_status.ok() || wal_sync_poisoned_) {
      // Fail-stop WAL durability poisoning: Stage 1 already inserted writes
      // into RocksDB's MemTable, so we MUST freeze `VisibleTs()` strictly at
      // its pre-failure value (NEVER calling `watermark_->Complete()` or
      // `RollbackOrSettle()` or `ChangeStream::Publish()`), while still
      // advancing `next_publish_ts_` and notifying `publish_cv_` so every
      // subsequent pipelined batch and waiting Stage 1 barrier wakes cleanly.
      if (!wal_sync_poisoned_) {
        wal_sync_poisoned_ = true;
        wal_sync_error_ = sync_status;
        wal_sync_poisoned_fast_.store(true, std::memory_order_release);
        became_poisoned = true;
      }
      publish_error = wal_sync_error_;

      if (batch_has_ssi && ssi_manager_) {
        ssi_manager_->CancelPendingCommits(pending_ssi_ids);
      }
      if (batch_has_ssi) {
        assert(in_flight_ssi_batches_ > 0);
        --in_flight_ssi_batches_;
      }

      next_publish_ts_ = max_ts + 1;
      publish_cv_.notify_all();
    } else {
      // 1. Issue ONE deduplicated `RecordTableWrite` per distinct table and
      //    publish committed PAX ledger entries strictly BEFORE
      //    `watermark_->Complete()` so every reader sampling `VisibleTs() >=
      //    commit_ts` immediately observes the new segments (linearizable).
      if (table_write_ts_tracker_) {
        for (const auto& [tid, max_tid_ts] : batch_written_table_max_ts) {
          table_write_ts_tracker_->RecordTableWrite(tid, max_tid_ts);
        }
      }
      if (publish_pax_cb) {
        for (const PendingPaxPublish& pax_item : batch_pax_publish_items) {
          publish_pax_cb(pax_item.ops, pax_item.commit_ts);
        }
      }

      // 2. Atomically expose `[first_ts, max_ts]` to MVCC readers.
      watermark_->Complete(first_ts, accepted_count);

      // 3. Finalize accepted `SERIALIZABLE` txns in ascending `commit_ts`
      //    order and release the SSI pipeline gate.
      if (batch_has_ssi && ssi_manager_) {
        std::vector<SsiBatchCommitItem> ssi_items;
        ssi_items.reserve(pending_ssi_ids.size());
        for (AcceptedTxn& item : accepted_txns) {
          if (item.track_ssi) {
            ssi_items.push_back(SsiBatchCommitItem{
                item.req->txn->txn_id_,
                item.commit_ts,
                std::move(item.written_keys_by_table),
                std::move(item.ssi_prepared),
                {},
                std::move(item.escalated_write_tables),
            });
          }
        }
        ssi_manager_->FinalizeCommitBatch(std::move(ssi_items));
      }
      if (batch_has_ssi) {
        assert(in_flight_ssi_batches_ > 0);
        --in_flight_ssi_batches_;
      }

      // 4. Publish subscribed post-commit `ChangeStream` deltas (strictly
      //    after `watermark_->Complete()`, leaf lock `ChangeStream::State::mu`).
      //    If any table write was skipped during Stage 1 and a new subscriber
      //    attached before Stage 3 (`SubscriptionEpoch() != stage1_sub_epoch`),
      //    emit `PublishOversized` so the new subscriber cleanly receives
      //    `RESYNC_REQUIRED` instead of a silent gap.
      if (change_stream_ != nullptr) {
        const bool sub_epoch_changed =
            batch_has_uncaptured_table_writes &&
            change_stream_->SubscriptionEpoch() != stage1_sub_epoch;
        if (batch_change_oversized || sub_epoch_changed) {
          change_stream_->PublishOversized(first_ts, max_ts);
        } else if (!staged_change_batch.events.empty()) {
          staged_change_batch.min_commit_ts = first_ts;
          staged_change_batch.max_commit_ts = max_ts;
          change_stream_->Publish(std::move(staged_change_batch));
        }
      }

      // 5. Prune `in_flight_table_write_ts_` entries now covered by
      //    `table_write_ts_tracker_` and advance `next_publish_ts_`.
      for (auto it = in_flight_table_write_ts_.begin();
           it != in_flight_table_write_ts_.end();) {
        if (it->second <= max_ts) {
          it = in_flight_table_write_ts_.erase(it);
        } else {
          ++it;
        }
      }

      next_publish_ts_ = max_ts + 1;
      published_ok = true;
      publish_cv_.notify_all();
    }
  }

  if (!published_ok) {
    // Emit synchronous CRITICAL diagnostics strictly outside `publish_mu_` and
    // `wal_sync_mu_` so emergency log flushing never nests inside commit locks.
    if (became_poisoned) {
      RecordFlightEvent(LogComp::TXN, FlightEvent::WAL_SYNC_POISONED,
                        static_cast<int64_t>(first_ts),
                        static_cast<int64_t>(max_ts),
                        static_cast<int64_t>(accepted_count));
      RSQL_LOG(TXN, CRITICAL, "wal_sync_poisoned", KV("source", "group_commit"),
               KV("first_ts", first_ts), KV("max_ts", max_ts),
               KV("accepted_count", accepted_count),
               KV("sqlstate", publish_error.sql_state()),
               KV("msg", publish_error.message()));
    }

    stat_failed_batches_.fetch_add(1, std::memory_order_relaxed);
    for (AcceptedTxn& item : accepted_txns) {
      item.req->status = publish_error;
      item.req->commit_ts = 0;
      item.req->bumped_ts = false;
    }
    for (size_t i = 1; i < batch.size(); ++i) {
      NotifyFollowerLocked(batch[i], batch[i]->status, /*commit_ts=*/0,
                           /*bumped_ts=*/false);
    }
    return leader_req->status;
  }

  stat_total_batches_.fetch_add(1, std::memory_order_relaxed);
  if (accepted_count >= 2) {
    stat_coalesced_batches_.fetch_add(1, std::memory_order_relaxed);
  }
  stat_committed_txns_.fetch_add(accepted_count, std::memory_order_relaxed);
  UpdateMaxBatchSizeStat(accepted_count);

  for (size_t i = 1; i < batch.size(); ++i) {
    NotifyFollowerLocked(batch[i], batch[i]->status, batch[i]->commit_ts,
                         batch[i]->bumped_ts);
  }

  // Publish committed per-table statistics deltas strictly AFTER Stage 3
  // publication so stats shard locks never contend with commit stages. Because
  // `watermark_->Complete(first_ts, accepted_count)` exposes `[first_ts,
  // max_ts]` atomically, every MVCC snapshot's `read_ts` lies strictly below
  // `first_ts` or at/above `max_ts`, so stamping `max_ts` preserves exact
  // `ANALYZE` linearizability for every merged table delta.
  if (!batch_table_mutations.empty()) {
    for (auto& [_, delta] : batch_table_mutations) {
      delta.commit_ts = max_ts;
    }
    PostCommitMutationCallback cb;
    {
      std::lock_guard<std::mutex> lock(test_hook_mu_);
      cb = post_commit_mutation_cb_;
    }
    if (cb) {
      cb(batch_table_mutations);
    }
  }

  if (!leader_req->status.ok()) {
    return leader_req->status;
  }

  CompleteCommittedTransaction(leader_req->txn);
  return Status::Ok();
}

}  // namespace rocksql
