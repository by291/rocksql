// =============================================================================
// columnar/columnar_replica.cpp — Live Per-Table PAX Columnar Replica Runtime
// =============================================================================

#include "columnar/columnar_replica.hpp"

#include <spdlog/spdlog.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <limits>
#include <utility>

#include "catalog/table_row_codec.hpp"
#include "columnar/pax_segment_writer.hpp"
#include "common/blocking_wait_scope.hpp"
#include "common/cooperative_scheduler.hpp"
#include "common/session_activity.hpp"
#include "runtime/data_chunk.hpp"
#include "storage/key_codec.hpp"
#include "storage/storage_access.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

[[nodiscard]] const char* ReplicaStateName(ColumnarReplicaState st,
                                           bool resyncing) noexcept {
  if (resyncing && st == ColumnarReplicaState::READY) {
    return "RESYNCING";
  }
  switch (st) {
    case ColumnarReplicaState::BACKFILLING:
      return "BACKFILLING";
    case ColumnarReplicaState::READY:
      return "READY";
    case ColumnarReplicaState::DROPPING:
      return "DROPPING";
  }
  return "UNKNOWN";
}

[[nodiscard]] const char* CompressionName(ColumnarCompression comp) noexcept {
  switch (comp) {
    case ColumnarCompression::ZSTD:
      return "zstd";
    case ColumnarCompression::LZ4:
      return "lz4";
    case ColumnarCompression::NONE:
      return "none";
  }
  return "zstd";
}

[[nodiscard]] PaxWriterOptions MakeWriterOptions(
    const ColumnarReplicaSpec& spec) noexcept {
  PaxWriterOptions opts;
  opts.row_group_target_rows =
      spec.row_group_target_rows > 0 ? spec.row_group_target_rows
                                     : kDefaultRowGroupRows;
  opts.mini_block_rows = kMiniBlockRows;
  opts.compression = spec.compression;
  opts.fsync_on_finish = true;
  opts.atomic_rename = true;
  return opts;
}

[[nodiscard]] Status CheckStopFlag(const std::atomic<bool>* stop_flag) {
  if (stop_flag != nullptr && stop_flag->load(std::memory_order_acquire)) {
    return Status::Error(SqlState::QUERY_CANCELED,
                         "columnar replica operation canceled");
  }
  return Status::Ok();
}

}  // namespace

// =============================================================================
// LiveSegment & Free Helpers
// =============================================================================

LiveSegment::~LiveSegment() noexcept {
  // Always close file descriptors and release `COLUMNAR_CACHE` accounting
  // strictly before unlinking retired files.
  reader.reset();
  delete_map.reset();

  if (unlink_on_destroy.load(std::memory_order_acquire)) {
    std::error_code ec;
    if (!pax_path.empty()) {
      fs::remove(pax_path, ec);
    }
    if (!del_path.empty()) {
      fs::remove(del_path, ec);
    }
  }
}

uint64_t ComputeSegmentUncompressedBytes(
    const PaxSegmentFooter& footer) noexcept {
  uint64_t total = 0;
  for (const RowGroupMeta& rg : footer.row_groups) {
    for (const ColumnChunkMeta& col : rg.columns) {
      for (const MiniBlockMeta& mb : col.mini_blocks) {
        total += mb.uncompressed_size;
      }
    }
  }
  return total;
}

std::string FormatPaxFilename(uint64_t segment_id) {
  return "seg_" + std::to_string(segment_id) + ".pax";
}

std::string FormatDelFilename(uint64_t segment_id) {
  return "seg_" + std::to_string(segment_id) + ".del";
}

// =============================================================================
// ColumnarReplica Lifecycle & Snapshot Pinning
// =============================================================================

ColumnarReplica::ColumnarReplica(
    uint64_t replica_id, uint32_t table_id, uint32_t storage_id,
    std::string schema_name, std::string table_name, std::string replica_dir,
    ColumnarReplicaSpec spec,
    std::vector<std::shared_ptr<LiveSegment>> initial_segments,
    std::shared_ptr<DeltaStore> initial_delta, uint64_t applied_ts,
    uint64_t visible_ts, uint64_t next_segment_id, uint64_t generation,
    ChangeStream::Subscription sub, RootMemoryPool* memory_pool)
    : replica_id_(replica_id),
      table_id_(table_id),
      storage_id_(storage_id),
      schema_name_(std::move(schema_name)),
      table_name_(std::move(table_name)),
      replica_dir_(std::move(replica_dir)),
      spec_(spec),
      memory_pool_(memory_pool),
      state_(spec.state),
      visible_ts_(visible_ts),
      applied_ts_(applied_ts),
      sub_(std::move(sub)),
      next_segment_id_(std::max<uint64_t>(1, next_segment_id)),
      generation_(generation) {
  auto snap = std::make_shared<ReplicaSnapshot>();
  snap->replica_id = replica_id_;
  snap->table_id = table_id_;
  snap->storage_id = storage_id_;
  snap->spec = spec_;
  snap->segments = std::move(initial_segments);
  snap->delta_store = initial_delta != nullptr
                          ? std::move(initial_delta)
                          : std::make_shared<DeltaStore>(memory_pool_);
  snap->visible_ts = visible_ts;
  snap->applied_ts = applied_ts;
  snap->generation = generation;
  current_snapshot_ = std::move(snap);
}

ColumnarReplica::~ColumnarReplica() noexcept { StopAndDetach(); }

std::shared_ptr<const ReplicaSnapshot> ColumnarReplica::PinSnapshot() const {
  std::lock_guard<std::mutex> lock(snapshot_mu_);
  return current_snapshot_;
}

Result<bool> ColumnarReplica::WaitForVisibleTs(
    uint64_t target_ts, uint64_t timeout_ms, const SessionActivity* activity,
    const std::atomic<bool>* cancel_flag) const {
  // Fast lock-free check before touching `snapshot_mu_`.
  if (!IsReadyForScan()) {
    return false;
  }
  if (visible_ts_.load(std::memory_order_acquire) >= target_ts) {
    return true;
  }
  if (timeout_ms == 0) {
    return false;
  }

  constexpr uint64_t kMaxWaitMs = 60'000;
  const auto deadline =
      std::chrono::steady_clock::now() +
      std::chrono::milliseconds(std::min(timeout_ms, kMaxWaitMs));

  std::unique_lock<std::mutex> lock(snapshot_mu_);
  for (;;) {
    if (activity != nullptr) {
      if (Status st = activity->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    if (cancel_flag != nullptr &&
        cancel_flag->load(std::memory_order_acquire)) {
      return Status::Error(SqlState::QUERY_CANCELED,
                           "canceling statement due to user request");
    }

    if (!IsReadyForScan()) {
      return false;
    }
    if (visible_ts_.load(std::memory_order_acquire) >= target_ts) {
      return true;
    }

    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
      return false;
    }

    // Wake periodically (every 10 ms) when cancellation hooks are active so
    // `statement_timeout` or `pg_cancel_backend` cancels promptly even if no
    // `ChangeStream` batch arrives.
    auto wake_at = deadline;
    if (activity != nullptr || cancel_flag != nullptr) {
      const auto slice = now + std::chrono::milliseconds(10);
      if (slice < wake_at) {
        wake_at = slice;
      }
    }

    {
      ScopedBlockingWait blocking_guard;
      visible_ts_cv_.wait_until(lock, wake_at, [&]() {
        return !IsReadyForScan() ||
               visible_ts_.load(std::memory_order_acquire) >= target_ts;
      });
    }
  }
}

void ColumnarReplica::MarkDropping() noexcept {
  state_.store(ColumnarReplicaState::DROPPING, std::memory_order_release);
  {
    std::lock_guard<std::mutex> lock(snapshot_mu_);
  }
  visible_ts_cv_.notify_all();
}

void ColumnarReplica::SetResyncing(bool resyncing) noexcept {
  resyncing_.store(resyncing, std::memory_order_release);
  {
    std::lock_guard<std::mutex> lock(snapshot_mu_);
  }
  visible_ts_cv_.notify_all();
}

void ColumnarReplica::StopAndDetach() noexcept {
  MarkDropping();
  std::lock_guard<std::mutex> lock(mutate_mu_);
  sub_.Close();
  {
    std::lock_guard<std::mutex> snap_lock(snapshot_mu_);
    current_snapshot_.reset();
  }
  visible_ts_cv_.notify_all();
}

// =============================================================================
// Live ChangeStream Consumption, Event Application & Flush
// =============================================================================

Status ColumnarReplica::SyncFromChangeStream(
    ChangeStream* change_stream, StorageAccess* storage,
    const std::shared_ptr<const TableCatalogEntry>& table,
    const std::function<uint64_t()>& sample_current_ts,
    const std::function<bool(uint64_t)>& has_table_writes_after,
    uint64_t delta_flush_bytes, const std::atomic<bool>* stop_flag) {
  std::lock_guard<std::mutex> lock(mutate_mu_);

  if (state_.load(std::memory_order_acquire) ==
          ColumnarReplicaState::DROPPING ||
      current_snapshot_ == nullptr || change_stream == nullptr ||
      !sub_.is_open()) {
    return Status::Ok();
  }

  std::vector<ChangeBatch> batches;
  uint64_t resync_through_ts = 0;

  for (;;) {
    if (Status stop_st = CheckStopFlag(stop_flag); !stop_st.ok()) {
      return stop_st;
    }

    const ChangePollStatus poll_st =
        change_stream->Poll(&sub_, /*timeout_ms=*/0, &batches,
                            &resync_through_ts);
    if (poll_st == ChangePollStatus::CLOSED) {
      return Status::Ok();
    }

    if (poll_st == ChangePollStatus::RESYNC_REQUIRED) {
      if (table == nullptr || storage == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "ColumnarReplica: cannot resync without table and storage");
      }

      SetResyncing(true);
      struct ResyncGuard {
        ColumnarReplica* self;
        ~ResyncGuard() { self->SetResyncing(false); }
      } resync_guard{this};

      // Catch-Up Ordering Contract: reset cursor strictly BEFORE reading the
      // live RocksDB snapshot at `resync_ts` so zero deltas are lost across
      // the snapshot-to-stream handoff.
      const uint64_t resync_ts = change_stream->ResetCursorToLatest(&sub_);
      if (Status rebuild_st =
              RebuildFromStorageLocked(table, storage, resync_ts, stop_flag);
          !rebuild_st.ok()) {
        return rebuild_st;
      }

      // Loop once more to drain any deltas published during the rebuild.
      continue;
    }

    if (poll_st == ChangePollStatus::TIMEOUT) {
      break;
    }

    // `ChangePollStatus::OK`: apply all matching table events in commit order.
    uint64_t max_seen_ts = visible_ts_.load(std::memory_order_acquire);
    for (const ChangeBatch& batch : batches) {
      for (const ChangeEvent& ev : batch.events) {
        if (ev.table_id != table_id_) {
          continue;
        }
        if (Status ev_st = ApplyEventLocked(ev); !ev_st.ok()) {
          return ev_st;
        }
        if (ev.commit_ts > max_seen_ts) {
          max_seen_ts = ev.commit_ts;
        }
      }
      if (batch.max_commit_ts > max_seen_ts) {
        max_seen_ts = batch.max_commit_ts;
      }
    }

    AdvanceVisibleTsLocked(max_seen_ts);
  }

  // Advance `visible_ts_` cleanly across commits belonging exclusively to
  // unrelated tables: `TableWriteTsTracker::RecordTableWrite` happens strictly
  // BEFORE `watermark_->Complete()`, so if `!has_table_writes_after(cur_vis)`
  // holds AFTER sampling `now_ts`, zero commits in `(cur_vis, now_ts]` touched
  // `table_id_`.
  if (sample_current_ts && has_table_writes_after) {
    const uint64_t cur_vis = visible_ts_.load(std::memory_order_acquire);
    const uint64_t now_ts = sample_current_ts();
    if (now_ts > cur_vis && !has_table_writes_after(cur_vis)) {
      AdvanceVisibleTsLocked(now_ts);
    }
  }

  // Auto-flush `DeltaStore` once buffered row count reaches
  // `row_group_target_rows` or tracked bytes reach `delta_flush_bytes`.
  if (table != nullptr && current_snapshot_ != nullptr &&
      current_snapshot_->delta_store != nullptr) {
    const DeltaStore& delta = *current_snapshot_->delta_store;
    const uint32_t row_limit = spec_.row_group_target_rows > 0
                                   ? spec_.row_group_target_rows
                                   : kDefaultRowGroupRows;
    const bool hit_rows = delta.RowCount() >= row_limit;
    const bool hit_bytes =
        delta_flush_bytes > 0 && delta.ApproxBytes() >= delta_flush_bytes;
    if (hit_rows || hit_bytes) {
      if (Status flush_st = FlushDeltaLocked(
              table, visible_ts_.load(std::memory_order_acquire));
          !flush_st.ok()) {
        return flush_st;
      }
    }
  }

  return Status::Ok();
}

Status ColumnarReplica::ApplySingleEvent(const ChangeEvent& ev) {
  std::lock_guard<std::mutex> lock(mutate_mu_);
  if (current_snapshot_ == nullptr) {
    return Status::Ok();
  }
  if (Status st = ApplyEventLocked(ev); !st.ok()) {
    return st;
  }
  AdvanceVisibleTsLocked(ev.commit_ts);
  return Status::Ok();
}

void ColumnarReplica::AdvanceVisibleTs(uint64_t new_visible_ts) {
  std::lock_guard<std::mutex> lock(mutate_mu_);
  AdvanceVisibleTsLocked(new_visible_ts);
}

Status ColumnarReplica::FlushDelta(
    const std::shared_ptr<const TableCatalogEntry>& table) {
  std::lock_guard<std::mutex> lock(mutate_mu_);
  if (current_snapshot_ == nullptr) {
    return Status::Ok();
  }
  return FlushDeltaLocked(table, visible_ts_.load(std::memory_order_acquire));
}

Status ColumnarReplica::RebuildFromStorage(
    const std::shared_ptr<const TableCatalogEntry>& table,
    StorageAccess* storage, uint64_t snapshot_ts,
    const std::atomic<bool>* stop_flag) {
  std::lock_guard<std::mutex> lock(mutate_mu_);
  if (current_snapshot_ == nullptr) {
    return Status::Ok();
  }
  return RebuildFromStorageLocked(table, storage, snapshot_ts, stop_flag);
}

// =============================================================================
// Background Compaction
// =============================================================================

bool ColumnarReplica::IsCompactionEligible(
    uint64_t safe_gc_ts, uint32_t min_segments,
    double delete_ratio_threshold) const {
  const std::shared_ptr<const ReplicaSnapshot> snap = PinSnapshot();
  if (snap == nullptr || snap->segments.empty()) {
    return false;
  }

  if (min_segments > 0 && snap->segments.size() >= min_segments) {
    return true;
  }

  uint64_t total_rows = 0;
  uint64_t reclaimable_deleted = 0;
  for (const std::shared_ptr<LiveSegment>& seg : snap->segments) {
    total_rows += seg->row_count;
    if (seg->delete_map != nullptr) {
      reclaimable_deleted += seg->delete_map->CountDeletedAtOrBefore(safe_gc_ts);
    }
  }

  if (total_rows == 0 || reclaimable_deleted == 0) {
    return false;
  }

  const double ratio =
      static_cast<double>(reclaimable_deleted) / static_cast<double>(total_rows);
  return ratio >= delete_ratio_threshold;
}

Status ColumnarReplica::Compact(
    const std::shared_ptr<const TableCatalogEntry>& table, uint64_t safe_gc_ts,
    uint32_t min_segments, double delete_ratio_threshold, bool force,
    CooperativeScheduler* scheduler, const std::atomic<bool>* stop_flag) {
  if (table == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ColumnarReplica::Compact: null table");
  }

  std::lock_guard<std::mutex> lock(mutate_mu_);
  if (state_.load(std::memory_order_acquire) ==
          ColumnarReplicaState::DROPPING ||
      current_snapshot_ == nullptr) {
    return Status::Ok();
  }

  const std::vector<std::shared_ptr<LiveSegment>>& old_segments =
      current_snapshot_->segments;
  if (old_segments.empty()) {
    return Status::Ok();
  }

  if (!force) {
    bool eligible = (min_segments > 0 && old_segments.size() >= min_segments);
    if (!eligible) {
      uint64_t total_rows = 0;
      uint64_t reclaimable_deleted = 0;
      for (const std::shared_ptr<LiveSegment>& seg : old_segments) {
        total_rows += seg->row_count;
        if (seg->delete_map != nullptr) {
          reclaimable_deleted +=
              seg->delete_map->CountDeletedAtOrBefore(safe_gc_ts);
        }
      }
      eligible = (total_rows > 0 && reclaimable_deleted > 0 &&
                  (static_cast<double>(reclaimable_deleted) /
                   static_cast<double>(total_rows)) >= delete_ratio_threshold);
    }
    if (!eligible) {
      return Status::Ok();
    }
  }

  // Prepare output schema matching the table's CURRENT live columns (drops
  // obsolete `DROP COLUMN` data and materializes `ADD COLUMN` defaults).
  const size_t ncols = table->columns.size();
  std::vector<LogicalType> col_types;
  col_types.reserve(ncols);
  for (const ColumnDef& col : table->columns) {
    col_types.push_back(col.type);
  }

  const uint64_t new_seg_id = next_segment_id_++;
  const std::string new_pax_filename = FormatPaxFilename(new_seg_id);
  const std::string new_pax_path =
      (fs::path(replica_dir_) / new_pax_filename).string();
  const std::string new_del_filename = FormatDelFilename(new_seg_id);
  const std::string new_del_path =
      (fs::path(replica_dir_) / new_del_filename).string();

  PaxSegmentWriter writer(table, new_seg_id, new_pax_path,
                          MakeWriterOptions(spec_), memory_pool_);
  if (Status st = writer.Open(); !st.ok()) {
    return st;
  }

  auto new_del_map = std::make_shared<SegmentDeleteMap>(memory_pool_);
  uint64_t next_new_row_id = 0;

  DataChunk mb_chunk;
  mb_chunk.Initialize(col_types, kMiniBlockRows);
  Vector pk_vec(LogicalType{TypeId::BYTEA}, kMiniBlockRows);
  std::vector<uint64_t> commit_ts_buf;
  SelectionVector keep_sel;
  std::vector<std::string_view> kept_pks;
  std::vector<uint64_t> kept_commit_ts;

  for (const std::shared_ptr<LiveSegment>& seg : old_segments) {
    if (seg == nullptr || seg->reader == nullptr) {
      continue;
    }

    const PaxSegmentReader& reader = *seg->reader;
    for (uint32_t rg_idx = 0; rg_idx < reader.RowGroupCount(); ++rg_idx) {
      const RowGroupMeta& rg = reader.RowGroup(rg_idx);
      const uint32_t mb_count = rg.MiniBlockCount();

      for (uint32_t mb_idx = 0; mb_idx < mb_count; ++mb_idx) {
        if (Status stop_st = CheckStopFlag(stop_flag); !stop_st.ok()) {
          writer.Abort();
          return stop_st;
        }
        if (scheduler != nullptr &&
            scheduler->ShouldYieldFast(WorkloadTier::L2_OLAP)) {
          scheduler->YieldIfHigherPriorityWaiting(WorkloadTier::L2_OLAP,
                                                  nullptr, stop_flag);
        }

        const uint32_t mb_start_in_rg = mb_idx * rg.mini_block_rows;
        const uint32_t mb_rows = std::min<uint32_t>(
            rg.mini_block_rows, rg.row_count - mb_start_in_rg);
        if (mb_rows == 0) {
          continue;
        }

        if (Status st =
                reader.DecodeMiniBlockCommitTs(rg_idx, mb_idx, &commit_ts_buf);
            !st.ok()) {
          writer.Abort();
          return st;
        }

        keep_sel.indices.clear();
        keep_sel.indices.reserve(mb_rows);
        kept_commit_ts.clear();
        kept_commit_ts.reserve(mb_rows);

        for (uint32_t r = 0; r < mb_rows; ++r) {
          const uint32_t old_gid =
              static_cast<uint32_t>(rg.base_row_id + mb_start_in_rg + r);
          const std::optional<uint64_t> del_ts =
              (seg->delete_map != nullptr)
                  ? seg->delete_map->FindDeleteTs(old_gid)
                  : std::nullopt;

          // Physically purge rows strictly where `delete_ts <= safe_gc_ts`.
          // Rows deleted AFTER `safe_gc_ts` MUST survive with their original
          // `delete_ts` intact for active historical `REPEATABLE READ` readers!
          if (del_ts.has_value() && *del_ts <= safe_gc_ts) {
            continue;
          }

          keep_sel.indices.push_back(r);
          kept_commit_ts.push_back(commit_ts_buf[r]);
          if (del_ts.has_value()) {
            if (next_new_row_id > std::numeric_limits<uint32_t>::max()) {
              writer.Abort();
              return Status::Error(
                  SqlState::INTERNAL_ERROR,
                  "ColumnarReplica::Compact: compacted row_id exceeds u32");
            }
            new_del_map->MarkRowDeleted(static_cast<uint32_t>(next_new_row_id),
                                        *del_ts);
          }
          ++next_new_row_id;
        }

        const uint32_t keep_count =
            static_cast<uint32_t>(keep_sel.indices.size());
        if (keep_count == 0) {
          continue;
        }

        // Decode surviving `_pk_bytes` and live columns compactly.
        if (Status st = reader.DecodeMiniBlockPkBytes(
                rg_idx, mb_idx, &pk_vec, &keep_sel, keep_count);
            !st.ok()) {
          writer.Abort();
          return st;
        }
        UnifiedVectorFormat pk_uf;
        pk_vec.ToUnifiedFormat(keep_count, &pk_uf);
        const auto* pk_views = pk_uf.GetData<std::string_view>();
        kept_pks.resize(keep_count);
        for (uint32_t k = 0; k < keep_count; ++k) {
          kept_pks[k] = pk_views[pk_uf.get_index(k)];
        }

        mb_chunk.Reset();
        for (size_t c = 0; c < ncols; ++c) {
          const ColumnDef& col = table->columns[c];
          if (Status st = reader.DecodeMiniBlockColumn(
                  rg_idx, mb_idx, col.col_id, col.type, &mb_chunk.data(c),
                  &keep_sel, keep_count, col.missing_default_value);
              !st.ok()) {
            writer.Abort();
            return st;
          }
        }
        mb_chunk.SetCardinality(keep_count);

        if (Status st = writer.AppendBatch(mb_chunk, kept_pks, kept_commit_ts);
            !st.ok()) {
          writer.Abort();
          return st;
        }
      }
    }
  }

  std::vector<std::shared_ptr<LiveSegment>> new_segments;
  if (writer.total_rows_written() > 0) {
    auto meta_res = writer.Finish();
    if (!meta_res.ok()) {
      writer.Abort();
      return meta_res.status();
    }
    const PaxSegmentMeta& meta = meta_res.value();

    auto reader_res = PaxSegmentReader::Open(new_pax_path, memory_pool_);
    if (!reader_res.ok()) {
      std::error_code ec;
      fs::remove(new_pax_path, ec);
      return reader_res.status();
    }

    auto live = std::make_shared<LiveSegment>();
    live->segment_id = new_seg_id;
    live->pax_filename = new_pax_filename;
    live->pax_path = new_pax_path;
    live->reader = std::move(reader_res).value();
    live->delete_map = new_del_map;
    live->row_count = meta.total_rows;
    live->file_size_bytes = meta.file_size_bytes;
    live->uncompressed_bytes = ComputeSegmentUncompressedBytes(meta.footer);
    live->min_commit_ts = meta.min_commit_ts;
    live->max_commit_ts = meta.max_commit_ts;

    if (!new_del_map->Empty()) {
      if (Status del_st = new_del_map->SaveAtomic(new_del_path); !del_st.ok()) {
        std::error_code ec;
        fs::remove(new_pax_path, ec);
        return del_st;
      }
      new_del_map->ClearDirty();
      live->del_filename = new_del_filename;
      live->del_path = new_del_path;
    }

    new_segments.push_back(std::move(live));
  } else {
    writer.Abort();
  }

  const uint64_t new_gen = generation_ + 1;
  const uint64_t cur_applied = applied_ts_.load(std::memory_order_acquire);
  const ColumnarManifest manifest =
      BuildManifestFromSegmentsLocked(new_segments, cur_applied, new_gen);
  if (Status st = ColumnarManifest::SaveAtomic(replica_dir_, manifest);
      !st.ok()) {
    for (const auto& seg : new_segments) {
      seg->unlink_on_destroy.store(true, std::memory_order_release);
    }
    return st;
  }

  // Mark obsolete pre-compaction segments for RAII unlink once all pinned
  // older `ReplicaSnapshot`s finish scanning.
  for (const std::shared_ptr<LiveSegment>& old_seg : old_segments) {
    if (old_seg != nullptr) {
      old_seg->unlink_on_destroy.store(true, std::memory_order_release);
    }
  }

  generation_ = new_gen;
  PublishSnapshotLocked(std::move(new_segments), current_snapshot_->delta_store,
                        visible_ts_.load(std::memory_order_acquire),
                        cur_applied, new_gen);
  compaction_count_.fetch_add(1, std::memory_order_release);

  return Status::Ok();
}

// =============================================================================
// Telemetry
// =============================================================================

ColumnarReplicaTelemetryRow ColumnarReplica::BuildTelemetryRow(
    uint64_t current_db_ts,
    const std::shared_ptr<const TableCatalogEntry>& latest_table) const {
  const std::shared_ptr<const ReplicaSnapshot> snap = PinSnapshot();

  ColumnarReplicaTelemetryRow row;
  row.table_id = table_id_;
  row.schema_name =
      (latest_table != nullptr) ? latest_table->schema_name : schema_name_;
  row.table_name =
      (latest_table != nullptr) ? latest_table->table_name : table_name_;
  row.replica_id = replica_id_;
  row.state = ReplicaStateName(state_.load(std::memory_order_acquire),
                               resyncing_.load(std::memory_order_acquire));
  row.compression = CompressionName(spec_.compression);
  row.row_group_target_rows = spec_.row_group_target_rows;
  row.applied_ts = applied_ts_.load(std::memory_order_acquire);
  row.visible_ts = visible_ts_.load(std::memory_order_acquire);
  row.lag_ts =
      (current_db_ts > row.visible_ts) ? (current_db_ts - row.visible_ts) : 0u;
  row.compaction_count = compaction_count_.load(std::memory_order_acquire);

  if (snap != nullptr) {
    row.segment_count = snap->segments.size();
    for (const std::shared_ptr<LiveSegment>& seg : snap->segments) {
      if (seg == nullptr) {
        continue;
      }
      if (seg->reader != nullptr) {
        row.row_group_count += seg->reader->RowGroupCount();
      }
      const uint64_t del_rows =
          (seg->delete_map != nullptr) ? seg->delete_map->DeletedRowCount() : 0u;
      row.deleted_rows += del_rows;
      row.live_rows +=
          (seg->row_count > del_rows) ? (seg->row_count - del_rows) : 0u;
      row.compressed_bytes += seg->file_size_bytes;
      row.uncompressed_bytes += seg->uncompressed_bytes;
    }

    if (snap->delta_store != nullptr) {
      row.delta_rows = snap->delta_store->RowCount();
    }
  }

  return row;
}

// =============================================================================
// Static Snapshot Builder (Shared by OnReplicaCommitted / Recovery / Resync)
// =============================================================================

Result<std::vector<std::shared_ptr<LiveSegment>>>
ColumnarReplica::BuildSnapshotSegmentsToDir(
    const std::shared_ptr<const TableCatalogEntry>& table,
    StorageAccess* storage, const std::string& replica_dir, uint64_t replica_id,
    uint64_t snapshot_ts, uint64_t* next_segment_id_io, uint64_t generation,
    RootMemoryPool* memory_pool, const std::atomic<bool>* stop_flag) {
  if (table == nullptr || storage == nullptr || next_segment_id_io == nullptr) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "BuildSnapshotSegmentsToDir: null argument");
  }

  std::error_code ec;
  fs::create_directories(replica_dir, ec);
  if (ec) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "BuildSnapshotSegmentsToDir: failed to create {}: {}",
                          replica_dir, ec.message());
  }

  const uint32_t sid = table->effective_storage_id();
  const std::string prefix = KeyCodec::EncodeTablePrefix(sid);
  const std::string prefix_end = KeyCodec::PrefixUpperBound(prefix);

  auto iter = storage->NewStorageIterator(
      prefix, snapshot_ts, prefix, prefix_end, kOlapScanReadOptions,
      ScanDirection::FORWARD);
  if (iter == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "BuildSnapshotSegmentsToDir: null storage iterator");
  }

  const ColumnarReplicaSpec spec =
      table->columnar_replica.value_or(ColumnarReplicaSpec{
          .replica_id = replica_id,
          .state = ColumnarReplicaState::READY,
          .row_group_target_rows = kDefaultRowGroupRows,
          .compression = ColumnarCompression::ZSTD,
          .auto_managed = false,
      });

  const size_t ncols = table->columns.size();
  std::vector<LogicalType> full_schema;
  std::vector<uint32_t> all_indices;
  full_schema.reserve(ncols);
  all_indices.reserve(ncols);
  for (size_t i = 0; i < ncols; ++i) {
    full_schema.push_back(table->columns[i].type);
    all_indices.push_back(static_cast<uint32_t>(i));
  }

  std::vector<std::shared_ptr<LiveSegment>> segments;
  std::unique_ptr<PaxSegmentWriter> writer;
  uint64_t cur_seg_id = 0;
  std::string cur_pax_filename;
  std::string cur_pax_path;

  uint64_t rows_scanned = 0;
  for (iter->SeekToFirst(); iter->Valid(); iter->Next()) {
    if ((rows_scanned++ & 255u) == 0) {
      if (Status stop_st = CheckStopFlag(stop_flag); !stop_st.ok()) {
        if (writer != nullptr) {
          writer->Abort();
        }
        return stop_st;
      }
    }

    const std::string_view key = iter->Key();
    if (key.size() < 6) {
      continue;
    }
    const std::string_view pk_bytes = key.substr(6);

    auto dec_res = DecodeTableRow(*table, iter->Value(), full_schema,
                                  all_indices);
    if (!dec_res.ok()) {
      if (writer != nullptr) {
        writer->Abort();
      }
      return dec_res.status();
    }

    if (writer == nullptr) {
      cur_seg_id = (*next_segment_id_io)++;
      cur_pax_filename = FormatPaxFilename(cur_seg_id);
      cur_pax_path = (fs::path(replica_dir) / cur_pax_filename).string();
      writer = std::make_unique<PaxSegmentWriter>(
          table, cur_seg_id, cur_pax_path, MakeWriterOptions(spec),
          memory_pool);
      if (Status open_st = writer->Open(); !open_st.ok()) {
        return open_st;
      }
    }

    if (Status app_st =
            writer->AppendRow(pk_bytes, iter->Timestamp(), dec_res.value());
        !app_st.ok()) {
      writer->Abort();
      return app_st;
    }
  }

  if (Status iter_st = iter->status(); !iter_st.ok()) {
    if (writer != nullptr) {
      writer->Abort();
    }
    return iter_st;
  }

  if (writer != nullptr && writer->total_rows_written() > 0) {
    auto meta_res = writer->Finish();
    if (!meta_res.ok()) {
      writer->Abort();
      return meta_res.status();
    }
    const PaxSegmentMeta& meta = meta_res.value();

    auto reader_res = PaxSegmentReader::Open(cur_pax_path, memory_pool);
    if (!reader_res.ok()) {
      fs::remove(cur_pax_path, ec);
      return reader_res.status();
    }

    auto live = std::make_shared<LiveSegment>();
    live->segment_id = cur_seg_id;
    live->pax_filename = cur_pax_filename;
    live->pax_path = cur_pax_path;
    live->reader = std::move(reader_res).value();
    live->delete_map = std::make_shared<SegmentDeleteMap>(memory_pool);
    live->row_count = meta.total_rows;
    live->file_size_bytes = meta.file_size_bytes;
    live->uncompressed_bytes = ComputeSegmentUncompressedBytes(meta.footer);
    live->min_commit_ts = meta.min_commit_ts;
    live->max_commit_ts = meta.max_commit_ts;
    segments.push_back(std::move(live));
  } else if (writer != nullptr) {
    writer->Abort();
  }

  ColumnarManifest manifest;
  manifest.format_version = kColumnarManifestVersion;
  manifest.replica_id = replica_id;
  manifest.table_id = table->table_id;
  manifest.storage_id = sid;
  manifest.applied_ts = snapshot_ts;
  manifest.next_segment_id = *next_segment_id_io;
  manifest.generation = generation;
  for (const std::shared_ptr<LiveSegment>& seg : segments) {
    ManifestSegmentEntry entry;
    entry.segment_id = seg->segment_id;
    entry.pax_filename = seg->pax_filename;
    entry.del_filename = seg->del_filename;
    entry.row_count = seg->row_count;
    entry.deleted_row_count =
        seg->delete_map != nullptr ? seg->delete_map->DeletedRowCount() : 0u;
    entry.file_size_bytes = seg->file_size_bytes;
    entry.min_commit_ts = seg->min_commit_ts;
    entry.max_commit_ts = seg->max_commit_ts;
    manifest.segments.push_back(std::move(entry));
  }

  if (Status st = ColumnarManifest::SaveAtomic(replica_dir, manifest);
      !st.ok()) {
    for (const auto& seg : segments) {
      seg->unlink_on_destroy.store(true, std::memory_order_release);
    }
    return st;
  }

  return segments;
}

// =============================================================================
// Private Locked Mutation Helpers
// =============================================================================

Status ColumnarReplica::ApplyEventLocked(const ChangeEvent& ev) {
  if (current_snapshot_ == nullptr) {
    return Status::Ok();
  }

  if (ev.op == ChangeOp::TRUNCATE) {
    const std::vector<std::shared_ptr<LiveSegment>>& old_segments =
        current_snapshot_->segments;

    const uint64_t new_gen = generation_ + 1;
    const uint64_t new_applied =
        std::max(applied_ts_.load(std::memory_order_acquire), ev.commit_ts);
    const ColumnarManifest manifest =
        BuildManifestFromSegmentsLocked({}, new_applied, new_gen);
    if (Status st = ColumnarManifest::SaveAtomic(replica_dir_, manifest);
        !st.ok()) {
      return st;
    }

    // Retire old segments strictly via `unlink_on_destroy` so active pre-
    // truncate `REPEATABLE READ` readers keep their pinned `ReplicaSnapshot`
    // valid until completion.
    for (const std::shared_ptr<LiveSegment>& old_seg : old_segments) {
      if (old_seg != nullptr) {
        old_seg->unlink_on_destroy.store(true, std::memory_order_release);
      }
    }

    generation_ = new_gen;
    auto fresh_delta = std::make_shared<DeltaStore>(memory_pool_);
    const uint64_t new_vis =
        std::max(visible_ts_.load(std::memory_order_acquire), ev.commit_ts);
    PublishSnapshotLocked({}, std::move(fresh_delta), new_vis, new_applied,
                          new_gen);
    return Status::Ok();
  }

  // Mark any superseded physical rows in existing `.pax` segments with
  // `delete_ts = ev.commit_ts`.
  for (const std::shared_ptr<LiveSegment>& seg : current_snapshot_->segments) {
    if (seg == nullptr || seg->reader == nullptr || seg->delete_map == nullptr) {
      continue;
    }
    auto mark_res =
        seg->delete_map->MarkPkDeleted(*seg->reader, ev.logical_pk,
                                       ev.commit_ts);
    if (!mark_res.ok()) {
      return mark_res.status();
    }
  }

  if (current_snapshot_->delta_store != nullptr) {
    if (ev.op == ChangeOp::DELETE) {
      current_snapshot_->delta_store->AppendDelete(ev.logical_pk, ev.commit_ts);
    } else {
      current_snapshot_->delta_store->AppendPut(ev.logical_pk, ev.commit_ts,
                                                ev.row_payload);
    }
  }

  return Status::Ok();
}

Status ColumnarReplica::FlushDeltaLocked(
    const std::shared_ptr<const TableCatalogEntry>& table,
    uint64_t flush_applied_ts) {
  if (current_snapshot_ == nullptr) {
    return Status::Ok();
  }

  const std::shared_ptr<DeltaStore>& delta = current_snapshot_->delta_store;
  const bool has_delta = (delta != nullptr && !delta->Empty());

  bool any_dirty_del = false;
  for (const std::shared_ptr<LiveSegment>& seg : current_snapshot_->segments) {
    if (seg != nullptr && seg->delete_map != nullptr &&
        seg->delete_map->IsDirty()) {
      any_dirty_del = true;
      break;
    }
  }

  const uint64_t cur_applied = applied_ts_.load(std::memory_order_acquire);
  if (!has_delta && !any_dirty_del && flush_applied_ts <= cur_applied) {
    return Status::Ok();
  }

  std::vector<std::shared_ptr<LiveSegment>> new_segments =
      current_snapshot_->segments;
  std::shared_ptr<LiveSegment> created_seg;

  // Flush `DeltaStore` PUT versions (if any) into a new immutable `.pax`
  // segment while preserving multi-version MVCC chains via its companion
  // `SegmentDeleteMap`.
  if (has_delta && table != nullptr) {
    const uint64_t new_seg_id = next_segment_id_++;
    const std::string pax_filename = FormatPaxFilename(new_seg_id);
    const std::string pax_path =
        (fs::path(replica_dir_) / pax_filename).string();
    auto new_del_map = std::make_shared<SegmentDeleteMap>(memory_pool_);

    auto flush_res = delta->FlushToPaxSegment(
        table, new_seg_id, pax_path, MakeWriterOptions(spec_), memory_pool_,
        new_del_map.get());
    if (!flush_res.ok()) {
      return flush_res.status();
    }

    if (flush_res.value().has_value()) {
      const PaxSegmentMeta& meta = *flush_res.value();
      auto reader_res = PaxSegmentReader::Open(pax_path, memory_pool_);
      if (!reader_res.ok()) {
        std::error_code ec;
        fs::remove(pax_path, ec);
        return reader_res.status();
      }

      created_seg = std::make_shared<LiveSegment>();
      created_seg->segment_id = new_seg_id;
      created_seg->pax_filename = pax_filename;
      created_seg->pax_path = pax_path;
      created_seg->reader = std::move(reader_res).value();
      created_seg->delete_map = std::move(new_del_map);
      created_seg->row_count = meta.total_rows;
      created_seg->file_size_bytes = meta.file_size_bytes;
      created_seg->uncompressed_bytes =
          ComputeSegmentUncompressedBytes(meta.footer);
      created_seg->min_commit_ts = meta.min_commit_ts;
      created_seg->max_commit_ts = meta.max_commit_ts;
      new_segments.push_back(created_seg);
    }
  }

  // Persist every dirty companion `.del` map atomically before publishing the
  // updated `manifest.pb`.
  for (const std::shared_ptr<LiveSegment>& seg : new_segments) {
    if (seg == nullptr || seg->delete_map == nullptr) {
      continue;
    }
    if (!seg->delete_map->IsDirty()) {
      continue;
    }
    if (seg->delete_map->Empty()) {
      seg->delete_map->ClearDirty();
      continue;
    }

    const std::string del_filename = FormatDelFilename(seg->segment_id);
    const std::string del_path =
        (fs::path(replica_dir_) / del_filename).string();
    if (Status del_st = seg->delete_map->SaveAtomic(del_path); !del_st.ok()) {
      if (created_seg != nullptr) {
        created_seg->unlink_on_destroy.store(true, std::memory_order_release);
      }
      return del_st;
    }
    seg->del_filename = del_filename;
    seg->del_path = del_path;
    seg->delete_map->ClearDirty();
  }

  const uint64_t new_gen = generation_ + 1;
  const uint64_t new_applied = std::max(cur_applied, flush_applied_ts);
  const ColumnarManifest manifest =
      BuildManifestFromSegmentsLocked(new_segments, new_applied, new_gen);
  if (Status st = ColumnarManifest::SaveAtomic(replica_dir_, manifest);
      !st.ok()) {
    if (created_seg != nullptr) {
      created_seg->unlink_on_destroy.store(true, std::memory_order_release);
    }
    return st;
  }

  generation_ = new_gen;
  // Swap in a fresh `DeltaStore` rather than calling `Clear()` on the previous
  // instance so active readers holding older `ReplicaSnapshot`s never observe
  // rows vanishing from their pinned `DeltaStore`.
  auto next_delta = has_delta ? std::make_shared<DeltaStore>(memory_pool_)
                              : current_snapshot_->delta_store;
  const uint64_t new_vis =
      std::max(visible_ts_.load(std::memory_order_acquire), new_applied);
  PublishSnapshotLocked(std::move(new_segments), std::move(next_delta), new_vis,
                        new_applied, new_gen);

  return Status::Ok();
}

Status ColumnarReplica::RebuildFromStorageLocked(
    const std::shared_ptr<const TableCatalogEntry>& table,
    StorageAccess* storage, uint64_t snapshot_ts,
    const std::atomic<bool>* stop_flag) {
  const uint64_t new_gen = generation_ + 1;
  uint64_t next_seg_id = next_segment_id_;

  auto segs_res = BuildSnapshotSegmentsToDir(
      table, storage, replica_dir_, replica_id_, snapshot_ts, &next_seg_id,
      new_gen, memory_pool_, stop_flag);
  if (!segs_res.ok()) {
    return segs_res.status();
  }

  if (current_snapshot_ != nullptr) {
    for (const std::shared_ptr<LiveSegment>& old_seg :
         current_snapshot_->segments) {
      if (old_seg != nullptr) {
        old_seg->unlink_on_destroy.store(true, std::memory_order_release);
      }
    }
  }

  next_segment_id_ = next_seg_id;
  generation_ = new_gen;
  auto fresh_delta = std::make_shared<DeltaStore>(memory_pool_);
  const uint64_t new_vis =
      std::max(visible_ts_.load(std::memory_order_acquire), snapshot_ts);
  PublishSnapshotLocked(std::move(segs_res).value(), std::move(fresh_delta),
                        new_vis, snapshot_ts, new_gen);

  return Status::Ok();
}

ColumnarManifest ColumnarReplica::BuildManifestFromSegmentsLocked(
    const std::vector<std::shared_ptr<LiveSegment>>& segments,
    uint64_t new_applied_ts, uint64_t new_generation) const {
  ColumnarManifest manifest;
  manifest.format_version = kColumnarManifestVersion;
  manifest.replica_id = replica_id_;
  manifest.table_id = table_id_;
  manifest.storage_id = storage_id_;
  manifest.applied_ts = new_applied_ts;
  manifest.next_segment_id = next_segment_id_;
  manifest.generation = new_generation;
  manifest.segments.reserve(segments.size());

  for (const std::shared_ptr<LiveSegment>& seg : segments) {
    if (seg == nullptr) {
      continue;
    }
    ManifestSegmentEntry entry;
    entry.segment_id = seg->segment_id;
    entry.pax_filename = seg->pax_filename;
    entry.del_filename = seg->del_filename;
    entry.row_count = seg->row_count;
    entry.deleted_row_count =
        seg->delete_map != nullptr ? seg->delete_map->DeletedRowCount() : 0u;
    entry.file_size_bytes = seg->file_size_bytes;
    entry.min_commit_ts = seg->min_commit_ts;
    entry.max_commit_ts = seg->max_commit_ts;
    manifest.segments.push_back(std::move(entry));
  }

  return manifest;
}

void ColumnarReplica::PublishSnapshotLocked(
    std::vector<std::shared_ptr<LiveSegment>> segments,
    std::shared_ptr<DeltaStore> delta_store, uint64_t new_visible_ts,
    uint64_t new_applied_ts, uint64_t new_generation) {
  auto next = std::make_shared<ReplicaSnapshot>();
  next->replica_id = replica_id_;
  next->table_id = table_id_;
  next->storage_id = storage_id_;
  next->spec = spec_;
  next->segments = std::move(segments);
  next->delta_store = std::move(delta_store);
  next->visible_ts = new_visible_ts;
  next->applied_ts = new_applied_ts;
  next->generation = new_generation;

  {
    std::lock_guard<std::mutex> snap_lock(snapshot_mu_);
    current_snapshot_ = std::move(next);
    visible_ts_.store(new_visible_ts, std::memory_order_release);
    applied_ts_.store(new_applied_ts, std::memory_order_release);
  }
  visible_ts_cv_.notify_all();
}

void ColumnarReplica::AdvanceVisibleTsLocked(uint64_t new_visible_ts) {
  const uint64_t prev = visible_ts_.load(std::memory_order_acquire);
  if (new_visible_ts <= prev) {
    return;
  }

  {
    std::lock_guard<std::mutex> snap_lock(snapshot_mu_);
    if (current_snapshot_ != nullptr) {
      auto next = std::make_shared<ReplicaSnapshot>(*current_snapshot_);
      next->visible_ts = new_visible_ts;
      current_snapshot_ = std::move(next);
    }
    visible_ts_.store(new_visible_ts, std::memory_order_release);
  }
  visible_ts_cv_.notify_all();
}

}  // namespace rocksql
