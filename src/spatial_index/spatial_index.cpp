// =============================================================================
// spatial_index/spatial_index.cpp — Per-Index Multi-Version Spatial Runtime
// =============================================================================

#include "spatial_index/spatial_index.hpp"

#include <algorithm>
#include <chrono>
#include <optional>
#include <span>
#include <utility>

#include <ankerl/unordered_dense.h>

#include "catalog/table_row_codec.hpp"
#include "common/obs/blocking_wait_scope.hpp"
#include "common/obs/logging.hpp"
#include "common/obs/session_activity.hpp"
#include "common/types/geometry_codec.hpp"
#include "runtime/memory_pool.hpp"
#include "storage/storage_access.hpp"
#include "storage/toast_codec.hpp"

namespace rocksql {
namespace {

[[nodiscard]] std::vector<LogicalType> ExtractFullSchema(
    const TableCatalogEntry& table) {
  std::vector<LogicalType> schema;
  schema.reserve(table.columns.size());
  for (const ColumnDef& col : table.columns) {
    schema.push_back(col.type);
  }
  return schema;
}

[[nodiscard]] SpatialIndexSpec ExtractSpatialSpec(
    const IndexCatalogEntry& entry) noexcept {
  if (const SpatialIndexSpec* spec = entry.SpecAs<SpatialIndexSpec>();
      spec != nullptr) {
    return *spec;
  }
  return SpatialIndexSpec{};
}

}  // namespace

uint64_t SpatialIndex::SteadyNowNs() noexcept {
  const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count();
  return (ns > 0) ? static_cast<uint64_t>(ns) : 1u;
}

SpatialIndex::SpatialIndex(
    std::shared_ptr<const TableCatalogEntry> table,
    IndexCatalogEntry index_entry, std::filesystem::path artifact_dir,
    RootMemoryPool* memory_pool,
    std::shared_ptr<const SpatialSegment> initial_segment,
    uint64_t initial_applied_ts, uint64_t initial_gen,
    uint64_t initial_tracked_bytes, ChangeStream::Subscription subscription,
    uint64_t initial_min_visible_snapshot_ts, bool start_evicted,
    uint64_t initial_visible_ts, uint64_t initial_item_count,
    uint64_t initial_empty_count, int32_t initial_uniform_srid)
    : table_id_(index_entry.table_id),
      index_id_(index_entry.index_id),
      artifact_id_(index_entry.sidecar_artifact_id),
      spec_(ExtractSpatialSpec(index_entry)),
      schema_name_(index_entry.schema_name),
      table_name_(table != nullptr ? table->table_name : std::string{}),
      index_name_(std::move(index_entry.index_name)),
      artifact_dir_(std::move(artifact_dir)),
      memory_pool_(memory_pool),
      visible_ts_(std::max(initial_applied_ts, initial_visible_ts)),
      applied_ts_(initial_applied_ts),
      active_gen_(initial_gen),
      min_visible_snapshot_ts_(initial_min_visible_snapshot_ts),
      tracked_bytes_(start_evicted ? 0u : initial_tracked_bytes),
      table_(std::move(table)),
      col_idx_(index_entry.key_columns.empty()
                   ? 0u
                   : index_entry.key_columns[0].col_idx),
      full_schema_(table_ != nullptr ? ExtractFullSchema(*table_)
                                     : std::vector<LogicalType>{}),
      segment_(start_evicted ? nullptr : initial_segment),
      tracked_segment_bytes_(start_evicted ? 0u : initial_tracked_bytes),
      last_item_count_(initial_segment != nullptr
                           ? initial_segment->item_count()
                           : initial_item_count),
      last_empty_count_(initial_segment != nullptr
                            ? initial_segment->empty_count()
                            : initial_empty_count),
      last_uniform_srid_(initial_segment != nullptr
                             ? initial_segment->uniform_srid()
                             : initial_uniform_srid),
      sub_(std::move(subscription)) {
  residency_gate_.TouchLru(SteadyNowNs());
  if (start_evicted) {
    residency_gate_.InitializeEvicted();
  }
}

SpatialIndex::~SpatialIndex() noexcept {
  MarkDropping();
}

void SpatialIndex::ReleaseTrackedBytesLocked(uint64_t bytes) noexcept {
  if (memory_pool_ != nullptr && bytes > 0) {
    memory_pool_->ReleaseSpatialIndex(bytes);
  }
  tracked_bytes_.store(tracked_segment_bytes_ + tracked_delta_bytes_,
                       std::memory_order_relaxed);
}

void SpatialIndex::ClearResidentStateLocked() noexcept {
  const uint64_t total = tracked_segment_bytes_ + tracked_delta_bytes_;
  segment_.reset();
  delta_.Clear();
  tracked_segment_bytes_ = 0;
  tracked_delta_bytes_ = 0;
  ReleaseTrackedBytesLocked(total);
}

void SpatialIndex::EvictSelfUnderLockLocked() noexcept {
  const uint64_t epoch = residency_gate_.current_epoch();
  if (!residency_gate_.TryMarkEvicted(epoch)) {
    return;
  }
  ClearResidentStateLocked();
}

void SpatialIndex::AdvanceMinVisibleSnapshotTs(uint64_t ts) noexcept {
  uint64_t cur_min = min_visible_snapshot_ts_.load(std::memory_order_acquire);
  while (cur_min < ts && !min_visible_snapshot_ts_.compare_exchange_weak(
                             cur_min, ts, std::memory_order_release,
                             std::memory_order_relaxed)) {}
}

void SpatialIndex::InstallSegmentLocked(
    std::shared_ptr<const SpatialSegment> new_segment,
    SpatialDeltaStore new_delta, uint64_t new_applied_ts,
    uint64_t new_visible_ts, uint64_t new_gen, uint64_t new_segment_bytes,
    uint64_t new_delta_bytes, ChangeStream::Subscription new_sub,
    uint64_t new_min_visible_snapshot_ts) noexcept {
  sub_.Close();
  sub_ = std::move(new_sub);

  const uint64_t old_total = tracked_segment_bytes_ + tracked_delta_bytes_;
  segment_ = std::move(new_segment);
  delta_ = std::move(new_delta);

  if (segment_ != nullptr) {
    last_item_count_ = segment_->item_count();
    last_empty_count_ = segment_->empty_count();
    last_uniform_srid_ = segment_->uniform_srid();
  }

  tracked_segment_bytes_ = new_segment_bytes;
  tracked_delta_bytes_ = new_delta_bytes;
  ReleaseTrackedBytesLocked(old_total);

  const uint64_t eff_vis = std::max(new_applied_ts, new_visible_ts);
  applied_ts_.store(new_applied_ts, std::memory_order_release);
  visible_ts_.store(eff_vis, std::memory_order_release);
  active_gen_.store(new_gen, std::memory_order_release);
  AdvanceMinVisibleSnapshotTs(new_min_visible_snapshot_ts);
  TouchAccess();
}

void SpatialIndex::NotifyWaiters() noexcept {
  { std::lock_guard<std::mutex> lk(wait_mu_); }
  wait_cv_.notify_all();
}

void SpatialIndex::TouchAccess() const noexcept {
  residency_gate_.TouchLru(SteadyNowNs());
}

void SpatialIndex::AdvanceVisibleTs(uint64_t ts) noexcept {
  if (dropping_.load(std::memory_order_acquire) ||
      residency_gate_.state() != SidecarResidencyState::READY) {
    return;
  }
  uint64_t cur = visible_ts_.load(std::memory_order_acquire);
  while (ts > cur &&
         !visible_ts_.compare_exchange_weak(cur, ts, std::memory_order_release,
                                            std::memory_order_relaxed)) {}
  NotifyWaiters();
}

void SpatialIndex::ClearDeltaForReplay() noexcept {
  std::unique_lock<std::shared_mutex> lk(mu_);
  delta_.Clear();
  if (tracked_delta_bytes_ > 0) {
    const uint64_t old_delta = tracked_delta_bytes_;
    tracked_delta_bytes_ = 0;
    ReleaseTrackedBytesLocked(old_delta);
  }
}

void SpatialIndex::RefreshTable(std::shared_ptr<const TableCatalogEntry> table,
                                uint32_t new_col_idx) {
  if (table == nullptr) {
    return;
  }
  std::unique_lock<std::shared_mutex> lk(mu_);
  if (table_ != nullptr && table->schema_version < table_->schema_version) {
    return;
  }
  table_ = std::move(table);
  col_idx_ = new_col_idx;
  full_schema_ = ExtractFullSchema(*table_);
}

bool SpatialIndex::SnapshotForSearch(uint64_t read_ts,
                                     SpatialSearchSnapshot* out) const {
  if (out == nullptr || dropping_.load(std::memory_order_acquire) ||
      residency_gate_.state() != SidecarResidencyState::READY ||
      read_ts < min_visible_snapshot_ts_.load(std::memory_order_acquire)) {
    return false;
  }

  std::shared_lock<std::shared_mutex> lk(mu_);
  if (dropping_.load(std::memory_order_acquire) ||
      residency_gate_.state() != SidecarResidencyState::READY ||
      segment_ == nullptr ||
      read_ts < min_visible_snapshot_ts_.load(std::memory_order_acquire)) {
    return false;
  }

  TouchAccess();
  out->segment = segment_;
  out->indexed_col_idx = col_idx_;

  bool delta_has_empty = false;
  int32_t delta_uniform_srid = 0;
  BBox2D delta_extent = EmptySpatialBBox();
  delta_.CollectVisibleSnapshot(read_ts, &out->delta_entries,
                                &out->superseded_pks, &delta_has_empty,
                                &delta_uniform_srid, &delta_extent);

  out->has_empty_rows = (segment_->empty_count() > 0) || delta_has_empty;
  out->snapshot_uniform_srid =
      CombineSridSummary(segment_->uniform_srid(), delta_uniform_srid);
  out->snapshot_extent_bbox = UnionBBox(segment_->extent_bbox(), delta_extent);
  return true;
}

Result<bool> SpatialIndex::WaitForVisibleTs(
    uint64_t target_ts, uint64_t timeout_ms, const SessionActivity* activity,
    const std::atomic<bool>* cancel_flag) {
  auto check_cancelled = [&]() -> Status {
    if (cancel_flag != nullptr &&
        cancel_flag->load(std::memory_order_acquire)) {
      return Status::Error(SqlState::QUERY_CANCELED,
                           "canceling statement due to user request");
    }
    if (activity != nullptr) {
      return activity->CheckCancelled();
    }
    return Status::Ok();
  };

  if (Status st = check_cancelled(); !st.ok()) {
    return st;
  }

  auto check_ready = [&]() -> std::optional<bool> {
    if (dropping_.load(std::memory_order_acquire)) {
      return false;
    }
    const SidecarResidencyState st = residency_gate_.state();
    if (st == SidecarResidencyState::READY &&
        visible_ts_.load(std::memory_order_acquire) >= target_ts) {
      return true;
    }
    if (st != SidecarResidencyState::READY &&
        st != SidecarResidencyState::RELOADING) {
      return false;
    }
    return std::nullopt;
  };

  if (const auto immediate = check_ready(); immediate.has_value()) {
    return *immediate;
  }
  if (timeout_ms == 0) {
    return false;
  }

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  ScopedBlockingWait blocking_guard;

  std::unique_lock<std::mutex> lk(wait_mu_);
  for (;;) {
    // Poll cancellation strictly outside `wait_mu_` so user callbacks never
    // run under leaf mutexes.
    lk.unlock();
    if (Status st = check_cancelled(); !st.ok()) {
      return st;
    }
    lk.lock();

    if (const auto done = check_ready(); done.has_value()) {
      return *done;
    }

    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
      return false;
    }
    const auto slice = std::min(deadline, now + std::chrono::milliseconds(10));
    wait_cv_.wait_until(lk, slice);
  }
}

Status SpatialIndex::ApplySingleEvent(const ChangeEvent& ev,
                                      const StorageAccess* storage) {
  if (dropping_.load(std::memory_order_acquire) ||
      residency_gate_.state() != SidecarResidencyState::READY) {
    return Status::Ok();
  }

  if (ev.op == ChangeOp::TRUNCATE) {
    auto empty_seg_res =
        SpatialSegment::BuildFromEntries(spec_.node_capacity, {}, 0, 0);
    if (!empty_seg_res.ok()) {
      return empty_seg_res.status();
    }
    auto empty_seg = std::move(empty_seg_res).value();
    const uint64_t new_seg_bytes = empty_seg->EstimatedMemoryBytes();

    bool evicted = false;
    {
      std::unique_lock<std::shared_mutex> lk(mu_);
      if (dropping_.load(std::memory_order_acquire) ||
          residency_gate_.state() != SidecarResidencyState::READY) {
        return Status::Ok();
      }

      const uint64_t old_total = tracked_segment_bytes_ + tracked_delta_bytes_;
      segment_ = std::move(empty_seg);
      delta_.Clear();
      last_item_count_ = 0;
      last_empty_count_ = 0;
      last_uniform_srid_ = 0;
      // Truncating wipes prior base + delta state, so snapshots strictly older
      // than `ev.commit_ts` must fall back to pre-truncate RocksDB rows.
      AdvanceMinVisibleSnapshotTs(ev.commit_ts);

      if (new_seg_bytes > old_total && memory_pool_ != nullptr) {
        if (!memory_pool_->ReserveSpatialIndex(new_seg_bytes - old_total)) {
          EvictSelfUnderLockLocked();
          evicted = true;
        } else {
          tracked_segment_bytes_ = new_seg_bytes;
          tracked_delta_bytes_ = 0;
          tracked_bytes_.store(new_seg_bytes, std::memory_order_relaxed);
        }
      } else {
        tracked_segment_bytes_ = new_seg_bytes;
        tracked_delta_bytes_ = 0;
        ReleaseTrackedBytesLocked(old_total - new_seg_bytes);
      }
    }
    if (evicted) {
      NotifyWaiters();
    }
    return Status::Ok();
  }

  auto reconcile_delta_budget_locked = [&]() -> bool {
    const uint64_t new_delta_bytes = delta_.EstimatedMemoryBytes();
    if (new_delta_bytes > tracked_delta_bytes_) {
      const uint64_t diff = new_delta_bytes - tracked_delta_bytes_;
      if (memory_pool_ == nullptr || memory_pool_->ReserveSpatialIndex(diff)) {
        tracked_delta_bytes_ = new_delta_bytes;
        tracked_bytes_.store(tracked_segment_bytes_ + tracked_delta_bytes_,
                             std::memory_order_relaxed);
      } else {
        RSQL_LOG(OPS, WARN, "spatial_index_evicted_on_delta_cap",
                 KV("index_id", index_id_), KV("artifact_id", artifact_id_),
                 KV("delta_bytes", new_delta_bytes));
        EvictSelfUnderLockLocked();
        return true;
      }
    } else if (new_delta_bytes < tracked_delta_bytes_) {
      const uint64_t diff = tracked_delta_bytes_ - new_delta_bytes;
      tracked_delta_bytes_ = new_delta_bytes;
      ReleaseTrackedBytesLocked(diff);
    }
    return false;
  };

  if (ev.op == ChangeOp::DELETE) {
    bool evicted = false;
    {
      std::unique_lock<std::shared_mutex> lk(mu_);
      if (dropping_.load(std::memory_order_acquire) ||
          residency_gate_.state() != SidecarResidencyState::READY) {
        return Status::Ok();
      }
      delta_.ApplyDelete(ev.logical_pk, ev.commit_ts);
      evicted = reconcile_delta_budget_locked();
    }
    if (evicted) {
      NotifyWaiters();
    }
    return Status::Ok();
  }

  // Decode strictly the indexed GEOMETRY column outside `mu_` (resolving any
  // externalized TOAST blob via `SnapshotToastResolver` and inspecting ONLY the
  // 40-byte `RSG1` header — never retaining full WKB bodies).
  std::shared_ptr<const TableCatalogEntry> tbl;
  std::vector<LogicalType> schema_copy;
  uint32_t col_idx = 0;
  {
    std::shared_lock<std::shared_mutex> lk(mu_);
    if (dropping_.load(std::memory_order_acquire) ||
        residency_gate_.state() != SidecarResidencyState::READY) {
      return Status::Ok();
    }
    tbl = table_;
    schema_copy = full_schema_;
    col_idx = col_idx_;
  }
  if (tbl == nullptr || col_idx >= tbl->columns.size()) {
    return Status::Ok();
  }

  const uint32_t proj[1] = {col_idx};
  std::optional<SnapshotToastResolver> snap_resolver;
  const ToastResolver* resolver_ptr = nullptr;
  if (storage != nullptr) {
    snap_resolver.emplace(storage,
                          std::max(ev.commit_ts, storage->FullHistoryTsLow()),
                          kOlapScanReadOptions);
    resolver_ptr = &(*snap_resolver);
  }
  auto row_res =
      DecodeTableRow(*tbl, ev.row_payload, schema_copy, proj, resolver_ptr);
  if (!row_res.ok()) {
    return row_res.status();
  }

  const Value& cell = row_res.value()[0];
  bool is_null = cell.IsNull();
  GeometryHeader hdr{};
  if (!is_null) {
    if (cell.Type().id != TypeId::GEOMETRY) {
      return Status::Errorf(
          SqlState::DATATYPE_MISMATCH,
          "SpatialIndex::ApplySingleEvent: expected GEOMETRY column, got {}",
          cell.Type().Name());
    }
    auto hdr_res = geometry_codec::ReadHeader(cell.GetGeometryBytes());
    if (!hdr_res.ok()) {
      return hdr_res.status();
    }
    hdr = hdr_res.value();
  }

  bool evicted = false;
  {
    std::unique_lock<std::shared_mutex> lk(mu_);
    if (dropping_.load(std::memory_order_acquire) ||
        residency_gate_.state() != SidecarResidencyState::READY) {
      return Status::Ok();
    }
    if (is_null) {
      delta_.ApplyNull(ev.logical_pk, ev.commit_ts);
    } else if (hdr.is_empty()) {
      delta_.ApplyEmpty(ev.logical_pk, ev.commit_ts, hdr.srid);
    } else {
      delta_.ApplyPut(ev.logical_pk, ev.commit_ts, hdr.srid, hdr.bbox);
    }
    evicted = reconcile_delta_budget_locked();
  }
  if (evicted) {
    NotifyWaiters();
  }
  return Status::Ok();
}

bool SpatialIndex::NeedsCompaction(size_t delta_merge_threshold,
                                   double dirty_ratio_threshold) const {
  if (dropping_.load(std::memory_order_acquire) ||
      residency_gate_.state() != SidecarResidencyState::READY) {
    return false;
  }

  std::shared_lock<std::shared_mutex> lk(mu_);
  if (segment_ == nullptr) {
    return false;
  }
  if (delta_.VersionCount() >= delta_merge_threshold) {
    return true;
  }

  const uint64_t base_items = segment_->item_count();
  if (base_items > 0) {
    const double dirty_ratio = static_cast<double>(delta_.KeyCount()) /
                               static_cast<double>(base_items);
    if (dirty_ratio >= dirty_ratio_threshold) {
      return true;
    }
  }
  return false;
}

bool SpatialIndex::NeedsExactRocksRebuildForCompaction(
    uint64_t compact_ts) const {
  if (dropping_.load(std::memory_order_acquire) ||
      residency_gate_.state() != SidecarResidencyState::READY) {
    return false;
  }

  std::shared_lock<std::shared_mutex> lk(mu_);
  if (segment_ == nullptr) {
    return false;
  }
  if (segment_->empty_count() == 0 && segment_->uniform_srid() != -1) {
    return false;
  }
  return delta_.HasMutationUpTo(compact_ts);
}

Status SpatialIndex::CompactAndCheckpoint(
    uint64_t compact_ts, bool advance_min_visible_snapshot,
    std::shared_ptr<SpatialSegment> prebuilt_exact_segment) {
  if (dropping_.load(std::memory_order_acquire) ||
      residency_gate_.state() != SidecarResidencyState::READY) {
    return Status::Ok();
  }

  // Phase 1: Snapshot immutable base segment and latest delta states <=
  // `compact_ts` under shared lock so searches and concurrent delta appends
  // never block on STR-Tree packing or disk I/O.
  std::shared_ptr<const SpatialSegment> base_seg;
  std::vector<SpatialDeltaKeyState> delta_latest;
  uint64_t old_gen = 0;
  {
    std::shared_lock<std::shared_mutex> lk(mu_);
    if (dropping_.load(std::memory_order_acquire) ||
        residency_gate_.state() != SidecarResidencyState::READY ||
        segment_ == nullptr) {
      return Status::Ok();
    }

    const uint64_t cur_applied = applied_ts_.load(std::memory_order_acquire);
    if (compact_ts < cur_applied) {
      return Status::Ok();
    }

    base_seg = segment_;
    old_gen = active_gen_.load(std::memory_order_acquire);
    if (prebuilt_exact_segment == nullptr) {
      delta_latest = delta_.SnapshotLatestUpTo(compact_ts);
      if (compact_ts == cur_applied && delta_latest.empty()) {
        if (advance_min_visible_snapshot) {
          AdvanceMinVisibleSnapshotTs(compact_ts);
        }
        return Status::Ok();
      }
    }
  }

  // Phase 2: Build compacted `SpatialSegment` off-lock (either via caller's
  // exact RocksDB-snapshot rebuild or fast in-memory merge).
  std::shared_ptr<const SpatialSegment> new_seg_ptr;
  if (prebuilt_exact_segment != nullptr) {
    new_seg_ptr = std::move(prebuilt_exact_segment);
  } else {
    ankerl::unordered_dense::set<std::string_view, TransparentStringHash,
                                 std::equal_to<>>
        superseded;
    superseded.reserve(delta_latest.size());
    for (const SpatialDeltaKeyState& st : delta_latest) {
      superseded.insert(st.logical_pk);
    }

    std::vector<SpatialSegmentEntry> new_entries;
    new_entries.reserve(base_seg->item_count() + delta_latest.size());

    uint64_t surviving_base_items = 0;
    for (const StrTreeItem& item : base_seg->tree().items()) {
      const std::string_view pk = base_seg->GetPk(item.payload_id);
      if (!superseded.contains(pk)) {
        new_entries.push_back(SpatialSegmentEntry{
            .logical_pk = std::string(pk),
            .bbox = item.bbox,
        });
        ++surviving_base_items;
      }
    }

    uint64_t delta_empty_count = 0;
    int32_t delta_srid = 0;
    for (const SpatialDeltaKeyState& st : delta_latest) {
      switch (st.latest.op) {
        case SpatialDeltaOp::PUT:
          new_entries.push_back(SpatialSegmentEntry{
              .logical_pk = st.logical_pk,
              .bbox = st.latest.bbox,
          });
          delta_srid = CombineSridSummary(delta_srid, st.latest.srid);
          break;
        case SpatialDeltaOp::EMPTY_VAL:
          ++delta_empty_count;
          delta_srid = CombineSridSummary(delta_srid, st.latest.srid);
          break;
        case SpatialDeltaOp::NULL_VAL:
        case SpatialDeltaOp::DELETE_ROW:
          break;
      }
    }

    // Keep prior `base_seg->empty_count()` conservatively sticky when running
    // without an exact RocksDB snapshot rebuild.
    const uint64_t new_empty_count =
        base_seg->empty_count() + delta_empty_count;
    int32_t new_uniform_srid = 0;
    if (new_entries.empty() && new_empty_count == 0) {
      new_uniform_srid = 0;
    } else if (surviving_base_items == 0 && base_seg->empty_count() == 0) {
      new_uniform_srid = delta_srid;
    } else {
      new_uniform_srid =
          CombineSridSummary(base_seg->uniform_srid(), delta_srid);
    }

    auto seg_res = SpatialSegment::BuildFromEntries(
        spec_.node_capacity, std::move(new_entries), new_empty_count,
        new_uniform_srid);
    if (!seg_res.ok()) {
      return seg_res.status();
    }
    new_seg_ptr = std::move(seg_res).value();
  }

  // Phase 3: Durably persist `tree_<next_gen>.rtree` + atomic `manifest.bin`
  // strictly before swapping in memory or unlinking the previous segment file.
  const uint64_t next_gen = old_gen + 1u;
  const std::string tree_filename = spatial_format::TreeFileName(next_gen);
  const std::filesystem::path new_tree_path = artifact_dir_ / tree_filename;
  if (Status st = new_seg_ptr->SaveToFile(new_tree_path); !st.ok()) {
    return st;
  }

  const uint64_t new_min_vis =
      advance_min_visible_snapshot
          ? std::max(min_visible_snapshot_ts_.load(std::memory_order_acquire),
                     compact_ts)
          : min_visible_snapshot_ts_.load(std::memory_order_acquire);

  SpatialManifest manifest;
  manifest.applied_ts = compact_ts;
  manifest.min_visible_snapshot_ts = new_min_vis;
  manifest.active_gen = next_gen;
  manifest.item_count = new_seg_ptr->item_count();
  manifest.empty_count = new_seg_ptr->empty_count();
  manifest.tree_filename = tree_filename;
  if (Status st = WriteSpatialManifestAtomic(artifact_dir_, manifest);
      !st.ok()) {
    std::error_code ec;
    std::filesystem::remove(new_tree_path, ec);
    return st;
  }

  // `manifest.bin` now durably persists `new_min_vis`; advance the atomic
  // floor immediately so even a budget-exhaustion eviction preserves it.
  if (advance_min_visible_snapshot) {
    AdvanceMinVisibleSnapshotTs(new_min_vis);
  }

  // Phase 4: Prune ONLY delta versions `<= compact_ts` (preserving concurrent
  // newer deltas `> compact_ts`), reconcile `RootMemoryPool::SPATIAL_INDEX`,
  // and atomically install `new_seg_ptr`.
  const uint64_t new_seg_bytes = new_seg_ptr->EstimatedMemoryBytes();
  bool evicted_for_budget = false;
  {
    std::unique_lock<std::shared_mutex> lk(mu_);
    if (dropping_.load(std::memory_order_acquire) ||
        residency_gate_.state() != SidecarResidencyState::READY) {
      return Status::Ok();
    }

    delta_.PruneAtOrBelow(compact_ts);
    const uint64_t remaining_delta_bytes = delta_.EstimatedMemoryBytes();
    const uint64_t old_total = tracked_segment_bytes_ + tracked_delta_bytes_;
    const uint64_t new_total = new_seg_bytes + remaining_delta_bytes;

    if (new_total > old_total && memory_pool_ != nullptr) {
      if (!memory_pool_->ReserveSpatialIndex(new_total - old_total)) {
        evicted_for_budget = true;
      }
    }

    applied_ts_.store(compact_ts, std::memory_order_release);
    active_gen_.store(next_gen, std::memory_order_release);
    if (advance_min_visible_snapshot) {
      AdvanceMinVisibleSnapshotTs(compact_ts);
    }

    last_item_count_ = new_seg_ptr->item_count();
    last_empty_count_ = new_seg_ptr->empty_count();
    last_uniform_srid_ = new_seg_ptr->uniform_srid();

    if (evicted_for_budget) {
      EvictSelfUnderLockLocked();
    } else {
      segment_ = std::move(new_seg_ptr);
      tracked_segment_bytes_ = new_seg_bytes;
      tracked_delta_bytes_ = remaining_delta_bytes;
      if (new_total < old_total) {
        ReleaseTrackedBytesLocked(old_total - new_total);
      } else {
        tracked_bytes_.store(new_total, std::memory_order_relaxed);
      }

      uint64_t cur_vis = visible_ts_.load(std::memory_order_acquire);
      while (cur_vis < compact_ts &&
             !visible_ts_.compare_exchange_weak(cur_vis, compact_ts,
                                                std::memory_order_release,
                                                std::memory_order_relaxed)) {}
      compaction_count_.fetch_add(1u, std::memory_order_relaxed);
    }
  }

  if (evicted_for_budget) {
    NotifyWaiters();
  }

  // Phase 5: Unlink superseded `tree_<old_gen>.rtree` strictly after
  // `manifest.bin` is durably fsynced.
  if (old_gen > 0 && old_gen != next_gen) {
    std::error_code ec;
    std::filesystem::remove(
        spatial_format::TreeFilePath(artifact_dir_, old_gen), ec);
  }
  return Status::Ok();
}

bool SpatialIndex::EvictIfClean() noexcept {
  return TryEvictIfClean(residency_gate_.current_epoch());
}

bool SpatialIndex::TryEvictIfClean(uint64_t expected_epoch) noexcept {
  bool evicted = false;
  {
    std::unique_lock<std::shared_mutex> lk(mu_);
    if (dropping_.load(std::memory_order_acquire)) {
      return false;
    }
    if (visible_ts_.load(std::memory_order_acquire) >
            applied_ts_.load(std::memory_order_acquire) ||
        !delta_.Empty()) {
      return false;
    }
    if (!residency_gate_.TryMarkEvicted(expected_epoch)) {
      return false;
    }

    ClearResidentStateLocked();
    evicted = true;
  }

  if (evicted) {
    NotifyWaiters();
  }
  return evicted;
}

bool SpatialIndex::BeginReload(uint64_t* reload_epoch_out) noexcept {
  if (dropping_.load(std::memory_order_acquire)) {
    return false;
  }
  return residency_gate_.TryBeginReload(SteadyNowNs(), reload_epoch_out);
}

void SpatialIndex::AbortReloadToEvicted(uint64_t reload_epoch,
                                        uint64_t backoff_ns,
                                        std::string err) noexcept {
  residency_gate_.AbortReloadToEvicted(reload_epoch, SteadyNowNs(), backoff_ns,
                                       std::move(err));
  NotifyWaiters();
}

bool SpatialIndex::FinishReload(
    uint64_t reload_epoch, std::shared_ptr<const SpatialSegment> new_segment,
    SpatialDeltaStore new_delta, uint64_t new_applied_ts,
    uint64_t new_visible_ts, uint64_t new_gen, uint64_t new_segment_bytes,
    uint64_t new_delta_bytes, ChangeStream::Subscription new_sub,
    uint64_t new_min_visible_snapshot_ts) {
  // Strict lock ordering: `sync_mu_` -> `mu_`, matching `MarkDropping`.
  std::lock_guard<std::mutex> slk(sync_mu_);
  {
    std::unique_lock<std::shared_mutex> lk(mu_);
    if (dropping_.load(std::memory_order_acquire) ||
        !residency_gate_.CompleteReload(reload_epoch)) {
      new_sub.Close();
      const uint64_t total_new = new_segment_bytes + new_delta_bytes;
      if (memory_pool_ != nullptr && total_new > 0) {
        memory_pool_->ReleaseSpatialIndex(total_new);
      }
      return false;
    }

    InstallSegmentLocked(std::move(new_segment), std::move(new_delta),
                         new_applied_ts, new_visible_ts, new_gen,
                         new_segment_bytes, new_delta_bytes, std::move(new_sub),
                         new_min_visible_snapshot_ts);
  }
  NotifyWaiters();
  return true;
}

bool SpatialIndex::MarkResyncing(uint64_t* resync_epoch_out) noexcept {
  if (dropping_.load(std::memory_order_acquire)) {
    return false;
  }
  if (!residency_gate_.TryBeginResync(resync_epoch_out)) {
    return false;
  }
  NotifyWaiters();
  return true;
}

void SpatialIndex::ReleaseResidentForResync() noexcept {
  std::unique_lock<std::shared_mutex> lk(mu_);
  if (residency_gate_.state() == SidecarResidencyState::RESYNCING ||
      dropping_.load(std::memory_order_acquire)) {
    ClearResidentStateLocked();
  }
}

void SpatialIndex::AbortResyncToEvicted(uint64_t resync_epoch) noexcept {
  {
    std::unique_lock<std::shared_mutex> lk(mu_);
    residency_gate_.AbortResyncToEvicted(resync_epoch);
    if (residency_gate_.state() == SidecarResidencyState::EVICTED) {
      sub_.Close();
      ClearResidentStateLocked();
    }
  }
  NotifyWaiters();
}

bool SpatialIndex::FinishResync(
    uint64_t resync_epoch, std::shared_ptr<const SpatialSegment> new_segment,
    uint64_t new_applied_ts, uint64_t new_gen, uint64_t new_tracked_bytes,
    ChangeStream::Subscription new_sub, uint64_t new_min_visible_snapshot_ts) {
  {
    std::unique_lock<std::shared_mutex> lk(mu_);
    if (dropping_.load(std::memory_order_acquire) ||
        !residency_gate_.CompleteResync(resync_epoch)) {
      new_sub.Close();
      if (memory_pool_ != nullptr && new_tracked_bytes > 0) {
        memory_pool_->ReleaseSpatialIndex(new_tracked_bytes);
      }
      return false;
    }

    InstallSegmentLocked(std::move(new_segment), SpatialDeltaStore{},
                         new_applied_ts, new_applied_ts, new_gen,
                         new_tracked_bytes, 0, std::move(new_sub),
                         new_min_visible_snapshot_ts);
  }
  NotifyWaiters();
  return true;
}

void SpatialIndex::MarkDropping() noexcept {
  dropping_.store(true, std::memory_order_release);
  residency_gate_.MarkFailed("index dropped");

  {
    std::lock_guard<std::mutex> slk(sync_mu_);
    sub_.Close();
    std::unique_lock<std::shared_mutex> lk(mu_);
    ClearResidentStateLocked();
  }
  NotifyWaiters();
}

SpatialIndexTelemetryRow SpatialIndex::BuildTelemetryRow(
    uint64_t current_global_ts) const {
  SpatialIndexTelemetryRow row;
  row.table_id = table_id_;
  row.index_id = index_id_;
  row.index_name = index_name_;
  row.artifact_id = artifact_id_;
  row.opclass = std::string(SpatialOpClassName(spec_.opclass));
  row.node_capacity = spec_.node_capacity;

  std::shared_lock<std::shared_mutex> lk(mu_);
  row.state =
      dropping_.load(std::memory_order_acquire)
          ? std::string("DROPPING")
          : std::string(SidecarResidencyStateName(residency_gate_.state()));
  row.applied_ts = applied_ts_.load(std::memory_order_acquire);
  row.visible_ts = visible_ts_.load(std::memory_order_acquire);
  row.lag_ts = (current_global_ts > row.visible_ts)
                   ? (current_global_ts - row.visible_ts)
                   : 0u;

  if (table_ != nullptr) {
    row.schema_name = table_->schema_name;
    row.table_name = table_->table_name;
  } else {
    row.schema_name = schema_name_;
    row.table_name = table_name_;
  }

  if (segment_ != nullptr) {
    row.live_items = segment_->item_count();
    row.empty_items = segment_->empty_count();
    row.uniform_srid = segment_->uniform_srid();
  } else {
    row.live_items = last_item_count_;
    row.empty_items = last_empty_count_;
    row.uniform_srid = last_uniform_srid_;
  }
  row.delta_versions = delta_.VersionCount();
  row.index_bytes = tracked_segment_bytes_ + tracked_delta_bytes_;
  row.compaction_count = compaction_count_.load(std::memory_order_relaxed);
  row.reload_count = residency_gate_.reload_count();
  return row;
}

}  // namespace rocksql
