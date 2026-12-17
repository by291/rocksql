// =============================================================================
// vector_index/vector_index.cpp — Per-Index Multi-Version HNSW Runtime State
// =============================================================================

#include "vector_index/vector_index.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <utility>

#include "catalog/table_row_codec.hpp"
#include "storage/storage_access.hpp"
#include "storage/toast_codec.hpp"
#include "common/obs/blocking_wait_scope.hpp"
#include "common/obs/logging.hpp"
#include "common/obs/session_activity.hpp"
#include "common/types/vector_codec.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "runtime/memory_pool.hpp"
#include "vector_index/hnsw_format.hpp"

namespace rocksql {
namespace {

[[nodiscard]] const char* StateName(VectorIndexState st) noexcept {
  switch (st) {
    case VectorIndexState::READY:
      return "READY";
    case VectorIndexState::RESYNCING:
      return "RESYNCING";
    case VectorIndexState::EVICTED:
      return "EVICTED";
    case VectorIndexState::DROPPING:
      return "DROPPING";
    case VectorIndexState::RELOADING:
      return "RELOADING";
  }
  return "UNKNOWN";
}

[[nodiscard]] const char* MetricName(VectorDistanceMetric m) noexcept {
  switch (m) {
    case VectorDistanceMetric::L2:
      return "l2";
    case VectorDistanceMetric::COSINE:
      return "cosine";
    case VectorDistanceMetric::IP:
      return "ip";
  }
  return "unknown";
}

[[nodiscard]] std::vector<LogicalType> ExtractFullSchema(
    const TableCatalogEntry& table) {
  std::vector<LogicalType> schema;
  schema.reserve(table.columns.size());
  for (const ColumnDef& col : table.columns) {
    schema.push_back(col.type);
  }
  return schema;
}

}  // namespace

uint64_t VectorIndex::SteadyNowNs() noexcept {
  const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count();
  return (ns > 0) ? static_cast<uint64_t>(ns) : 1u;
}

VectorIndex::VectorIndex(std::shared_ptr<const TableCatalogEntry> table,
                         IndexCatalogEntry index_entry, uint16_t dim,
                         std::filesystem::path artifact_dir,
                         RootMemoryPool* memory_pool,
                         std::shared_ptr<const HnswGraph> initial_graph,
                         uint64_t initial_applied_ts, uint64_t initial_gen,
                         uint64_t initial_tracked_bytes,
                         ChangeStream::Subscription subscription,
                         uint64_t initial_min_visible_snapshot_ts)
    : table_id_(index_entry.table_id),
      index_id_(index_entry.index_id),
      artifact_id_(index_entry.sidecar_artifact_id),
      dim_(dim),
      spec_(index_entry.SpecAs<HnswIndexSpec>() != nullptr
                ? *index_entry.SpecAs<HnswIndexSpec>()
                : HnswIndexSpec{}),
      schema_name_(index_entry.schema_name),
      table_name_(table != nullptr ? table->table_name : std::string{}),
      index_name_(std::move(index_entry.index_name)),
      artifact_dir_(std::move(artifact_dir)),
      memory_pool_(memory_pool),
      visible_ts_(initial_applied_ts),
      applied_ts_(initial_applied_ts),
      active_gen_(initial_gen),
      min_visible_snapshot_ts_(initial_min_visible_snapshot_ts),
      last_access_ns_(SteadyNowNs()),
      tracked_bytes_(initial_tracked_bytes),
      table_(std::move(table)),
      col_idx_(index_entry.key_columns.empty()
                   ? 0u
                   : index_entry.key_columns[0].col_idx),
      full_schema_(table_ != nullptr ? ExtractFullSchema(*table_)
                                     : std::vector<LogicalType>{}),
      graph_(std::move(initial_graph)),
      tracked_graph_bytes_(initial_tracked_bytes),
      sub_(std::move(subscription)) {}

VectorIndex::~VectorIndex() noexcept {
  sub_.Close();
  std::unique_lock<std::shared_mutex> lk(mu_);
  const uint64_t total_tracked = tracked_graph_bytes_ + tracked_delta_bytes_;
  tracked_graph_bytes_ = 0;
  tracked_delta_bytes_ = 0;
  tracked_bytes_.store(0u, std::memory_order_relaxed);
  graph_.reset();
  delta_.Clear();
  if (memory_pool_ != nullptr && total_tracked > 0) {
    memory_pool_->ReleaseVectorIndex(total_tracked);
  }
}

void VectorIndex::ReleaseTrackedBytesLocked(uint64_t bytes) noexcept {
  if (memory_pool_ != nullptr && bytes > 0) {
    memory_pool_->ReleaseVectorIndex(bytes);
  }
  tracked_bytes_.store(tracked_graph_bytes_ + tracked_delta_bytes_,
                       std::memory_order_relaxed);
}

void VectorIndex::NotifyWaiters() noexcept {
  std::lock_guard<std::mutex> lk(wait_mu_);
  wait_cv_.notify_all();
}

void VectorIndex::AdvanceVisibleTs(uint64_t ts) noexcept {
  uint64_t cur = visible_ts_.load(std::memory_order_acquire);
  while (ts > cur &&
         !visible_ts_.compare_exchange_weak(cur, ts, std::memory_order_release,
                                            std::memory_order_relaxed)) {}
  NotifyWaiters();
}

void VectorIndex::RefreshTable(std::shared_ptr<const TableCatalogEntry> table,
                               uint32_t new_col_idx) {
  if (table == nullptr) {
    return;
  }
  std::unique_lock<std::shared_mutex> lk(mu_);
  table_ = std::move(table);
  col_idx_ = new_col_idx;
  full_schema_ = ExtractFullSchema(*table_);
}

bool VectorIndex::SnapshotForSearch(uint64_t read_ts,
                                    std::span<const float> query,
                                    VectorIndexSearchSnapshot* out) const {
  if (out == nullptr ||
      state_.load(std::memory_order_acquire) != VectorIndexState::READY) {
    return false;
  }
  if (read_ts < min_visible_snapshot_ts_.load(std::memory_order_acquire)) {
    return false;
  }

  std::shared_lock<std::shared_mutex> lk(mu_);
  if (state_.load(std::memory_order_acquire) != VectorIndexState::READY ||
      graph_ == nullptr ||
      read_ts < min_visible_snapshot_ts_.load(std::memory_order_acquire)) {
    return false;
  }

  last_access_ns_.store(SteadyNowNs(), std::memory_order_relaxed);
  out->graph = graph_;
  out->metric = spec_.metric;
  out->dim = dim_;
  out->indexed_col_idx = col_idx_;
  delta_.CollectVisibleCandidates(read_ts, query, spec_.metric, dim_,
                                  &out->delta_candidates, &out->superseded_pks);
  return true;
}

Result<bool> VectorIndex::WaitForVisibleTs(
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
  {
    const VectorIndexState st = state_.load(std::memory_order_acquire);
    if (st == VectorIndexState::READY &&
        visible_ts_.load(std::memory_order_acquire) >= target_ts) {
      return true;
    }
    if (st != VectorIndexState::READY && st != VectorIndexState::RELOADING) {
      return false;
    }
  }
  if (timeout_ms == 0) {
    return false;
  }

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  ScopedBlockingWait blocking_guard;

  std::unique_lock<std::mutex> lk(wait_mu_);
  for (;;) {
    if (Status st = check_cancelled(); !st.ok()) {
      return st;
    }
    const VectorIndexState st = state_.load(std::memory_order_acquire);
    if (st == VectorIndexState::READY &&
        visible_ts_.load(std::memory_order_acquire) >= target_ts) {
      return true;
    }
    if (st != VectorIndexState::READY && st != VectorIndexState::RELOADING) {
      return false;
    }

    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
      return false;
    }
    const auto slice = std::min(deadline, now + std::chrono::milliseconds(10));
    wait_cv_.wait_until(lk, slice);
  }
}

Status VectorIndex::ApplySingleEvent(const ChangeEvent& ev,
                                     const StorageAccess* storage) {
  if (state_.load(std::memory_order_acquire) != VectorIndexState::READY) {
    return Status::Ok();
  }

  if (ev.op == ChangeOp::TRUNCATE) {
    std::unique_lock<std::shared_mutex> lk(mu_);
    if (state_.load(std::memory_order_acquire) != VectorIndexState::READY) {
      return Status::Ok();
    }
    const uint64_t old_delta = tracked_delta_bytes_;
    delta_.Clear();
    tracked_delta_bytes_ = 0;
    ReleaseTrackedBytesLocked(old_delta);
    return Status::Ok();
  }

  if (ev.op == ChangeOp::DELETE) {
    std::unique_lock<std::shared_mutex> lk(mu_);
    if (state_.load(std::memory_order_acquire) != VectorIndexState::READY) {
      return Status::Ok();
    }
    delta_.ApplyDelete(ev.logical_pk, ev.commit_ts);
    const uint64_t new_delta_bytes = delta_.EstimatedMemoryBytes();
    if (new_delta_bytes > tracked_delta_bytes_) {
      const uint64_t diff = new_delta_bytes - tracked_delta_bytes_;
      if (memory_pool_ == nullptr || memory_pool_->ReserveVectorIndex(diff)) {
        tracked_delta_bytes_ = new_delta_bytes;
        tracked_bytes_.store(tracked_graph_bytes_ + tracked_delta_bytes_,
                             std::memory_order_relaxed);
      } else {
        lk.unlock();
        EvictFromMemory();
        return Status::Ok();
      }
    }
    return Status::Ok();
  }

  // Decode strictly the indexed vector column from `ev.row_payload` (schema-
  // evolution safe via `DecodeTableRow`).
  std::shared_ptr<const TableCatalogEntry> tbl;
  std::vector<LogicalType> schema_copy;
  uint32_t col_idx = 0;
  {
    std::shared_lock<std::shared_mutex> lk(mu_);
    if (state_.load(std::memory_order_acquire) != VectorIndexState::READY) {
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

  std::optional<std::vector<float>> decoded_vec;
  const Value& cell = row_res.value()[0];
  if (!cell.IsNull() && tbl->columns[col_idx].type.id == TypeId::VECTOR) {
    const std::string& bytes = cell.GetVectorBytes();
    if (bytes.size() == static_cast<size_t>(dim_) * sizeof(float)) {
      std::vector<float> floats(dim_);
      std::memcpy(floats.data(), bytes.data(), bytes.size());
      decoded_vec = std::move(floats);
    }
  }

  {
    std::unique_lock<std::shared_mutex> lk(mu_);
    // Re-check `state_` under `mu_` so a concurrent `EvictFromMemory()` or
    // `MarkDroppingAndClose()` cannot be racingly undermined or leak budget.
    if (state_.load(std::memory_order_acquire) != VectorIndexState::READY) {
      return Status::Ok();
    }
    if (decoded_vec.has_value()) {
      delta_.ApplyPut(ev.logical_pk, ev.commit_ts, *decoded_vec);
    } else {
      delta_.ApplyPut(ev.logical_pk, ev.commit_ts, std::nullopt);
    }

    const uint64_t new_delta_bytes = delta_.EstimatedMemoryBytes();
    if (new_delta_bytes > tracked_delta_bytes_) {
      const uint64_t diff = new_delta_bytes - tracked_delta_bytes_;
      if (memory_pool_ == nullptr || memory_pool_->ReserveVectorIndex(diff)) {
        tracked_delta_bytes_ = new_delta_bytes;
        tracked_bytes_.store(tracked_graph_bytes_ + tracked_delta_bytes_,
                             std::memory_order_relaxed);
      } else {
        lk.unlock();
        RSQL_LOG(OPS, WARN, "vector_index_evicted_on_delta_cap",
                 KV("index_id", index_id_), KV("artifact_id", artifact_id_),
                 KV("delta_bytes", new_delta_bytes));
        EvictFromMemory();
        return Status::Ok();
      }
    }
  }

  return Status::Ok();
}

bool VectorIndex::NeedsCompaction(size_t delta_merge_threshold,
                                  double delete_ratio_threshold) const {
  if (state_.load(std::memory_order_acquire) != VectorIndexState::READY) {
    return false;
  }

  std::shared_lock<std::shared_mutex> lk(mu_);
  if (graph_ == nullptr) {
    return false;
  }
  if (delta_.VersionCount() >= delta_merge_threshold) {
    return true;
  }

  const uint64_t total_nodes = graph_->num_nodes();
  if (total_nodes > 0) {
    const double del_ratio = static_cast<double>(graph_->deleted_count()) /
                             static_cast<double>(total_nodes);
    if (del_ratio >= delete_ratio_threshold) {
      return true;
    }
  }
  return false;
}

Status VectorIndex::CompactAndCheckpoint(uint64_t safe_gc_ts, bool force) {
  if (state_.load(std::memory_order_acquire) != VectorIndexState::READY) {
    return Status::Ok();
  }

  // Phase 1: Snapshot immutable base graph + chronological delta versions up
  // to `compact_ts` under shared lock so readers and concurrent delta appends
  // never stall during graph construction or disk I/O.
  std::shared_ptr<const HnswGraph> base_graph;
  std::vector<std::pair<std::string, VectorDeltaVersion>> delta_ops;
  uint64_t compact_ts = 0;
  uint64_t old_gen = 0;
  {
    std::shared_lock<std::shared_mutex> lk(mu_);
    if (graph_ == nullptr) {
      return Status::Ok();
    }
    compact_ts = visible_ts_.load(std::memory_order_acquire);
    const uint64_t cur_applied = applied_ts_.load(std::memory_order_acquire);
    if (!force && delta_.Empty() && compact_ts <= cur_applied &&
        graph_->deleted_count() == 0) {
      return Status::Ok();
    }
    base_graph = graph_;
    delta_ops = delta_.SnapshotChronologicalUpTo(compact_ts);
    old_gen = active_gen_.load(std::memory_order_acquire);
  }

  // Phase 2: Off-lock compaction + chronological replay of folded deltas.
  auto compacted_res = base_graph->Compact(safe_gc_ts);
  if (!compacted_res.ok()) {
    return compacted_res.status();
  }
  HnswGraph new_graph = std::move(compacted_res).value();

  for (const auto& [pk, ver] : delta_ops) {
    if (ver.is_delete || ver.is_null_vec) {
      new_graph.MarkDeleted(pk, ver.commit_ts);
    } else {
      if (Status st = new_graph.Insert(pk, ver.vec, ver.commit_ts); !st.ok()) {
        return st;
      }
    }
  }

  // Phase 3: Durably persist `graph_<next_gen>.hnsw` and atomic `manifest.bin`
  // BEFORE swapping in memory or unlinking the previous generation file.
  const uint64_t next_gen = old_gen + 1u;
  const auto new_graph_path =
      hnsw_format::GraphFilePath(artifact_dir_, next_gen);
  if (Status st = hnsw_format::SaveGraphToFile(new_graph_path, new_graph,
                                               artifact_id_, compact_ts);
      !st.ok()) {
    return st;
  }

  VectorIndexManifest manifest;
  manifest.artifact_id = artifact_id_;
  manifest.active_gen = next_gen;
  manifest.applied_ts = compact_ts;
  manifest.min_visible_snapshot_ts =
      min_visible_snapshot_ts_.load(std::memory_order_acquire);
  manifest.dim = dim_;
  manifest.m = spec_.m;
  manifest.ef_construction = spec_.ef_construction;
  manifest.metric = spec_.metric;
  manifest.encoding = EncodingFromQuantization(spec_.quantization);
  if (Status st = hnsw_format::SaveManifest(artifact_dir_, manifest);
      !st.ok()) {
    std::error_code ec;
    std::filesystem::remove(new_graph_path, ec);
    return st;
  }

  // Phase 4: Account for the new graph's memory under `VECTOR_INDEX` sub-cap.
  // If adding the net delta exceeds budget, the durable checkpoint is already
  // safely on disk — transition cleanly to `EVICTED` rather than overshooting.
  const uint64_t new_graph_bytes = new_graph.EstimatedMemoryBytes();
  auto new_graph_ptr = std::make_shared<const HnswGraph>(std::move(new_graph));

  uint64_t bytes_to_release = 0;
  bool evicted_for_budget = false;
  {
    std::unique_lock<std::shared_mutex> lk(mu_);
    if (state_.load(std::memory_order_acquire) != VectorIndexState::READY) {
      return Status::Ok();
    }

    if (new_graph_bytes > tracked_graph_bytes_ && memory_pool_ != nullptr) {
      const uint64_t extra = new_graph_bytes - tracked_graph_bytes_;
      if (!memory_pool_->ReserveVectorIndex(extra)) {
        evicted_for_budget = true;
      } else {
        tracked_graph_bytes_ = new_graph_bytes;
      }
    } else if (new_graph_bytes < tracked_graph_bytes_) {
      bytes_to_release += (tracked_graph_bytes_ - new_graph_bytes);
      tracked_graph_bytes_ = new_graph_bytes;
    }

    if (!evicted_for_budget) {
      graph_ = std::move(new_graph_ptr);
      delta_.PruneAtOrBelow(compact_ts);
      const uint64_t remaining_delta_bytes = delta_.EstimatedMemoryBytes();
      if (remaining_delta_bytes < tracked_delta_bytes_) {
        bytes_to_release += (tracked_delta_bytes_ - remaining_delta_bytes);
        tracked_delta_bytes_ = remaining_delta_bytes;
      }
      ReleaseTrackedBytesLocked(bytes_to_release);
      applied_ts_.store(compact_ts, std::memory_order_release);
      active_gen_.store(next_gen, std::memory_order_release);
      compaction_count_.fetch_add(1u, std::memory_order_relaxed);
    }
  }

  if (evicted_for_budget) {
    applied_ts_.store(compact_ts, std::memory_order_release);
    active_gen_.store(next_gen, std::memory_order_release);
    EvictFromMemory();
    if (old_gen > 0) {
      std::error_code ec;
      std::filesystem::remove(
          hnsw_format::GraphFilePath(artifact_dir_, old_gen), ec);
    }
    return Status::Ok();
  }

  // Phase 5: Unlink superseded `graph_<old_gen>.hnsw` strictly after the new
  // `manifest.bin` is durably fsynced.
  if (old_gen > 0) {
    std::error_code ec;
    std::filesystem::remove(hnsw_format::GraphFilePath(artifact_dir_, old_gen),
                            ec);
  }
  return Status::Ok();
}

void VectorIndex::EvictFromMemory() noexcept {
  // Hold `mu_` across the state transition AND buffer cleanup so a concurrent
  // `TryBeginReload()` / `InstallReloadedGraph()` can NEVER observe `EVICTED`,
  // install a fresh `READY` graph, and then have `EvictFromMemory()` wipe that
  // freshly reloaded graph out from under `READY`!
  bool evicted = false;
  {
    std::unique_lock<std::shared_mutex> lk(mu_);
    VectorIndexState cur = state_.load(std::memory_order_acquire);
    for (;;) {
      if (cur == VectorIndexState::DROPPING ||
          cur == VectorIndexState::RELOADING) {
        return;
      }
      if (cur == VectorIndexState::EVICTED) {
        break;
      }
      if (state_.compare_exchange_weak(cur, VectorIndexState::EVICTED,
                                       std::memory_order_acq_rel,
                                       std::memory_order_acquire)) {
        break;
      }
    }

    const uint64_t total = tracked_graph_bytes_ + tracked_delta_bytes_;
    graph_.reset();
    delta_.Clear();
    tracked_graph_bytes_ = 0;
    tracked_delta_bytes_ = 0;
    ReleaseTrackedBytesLocked(total);
    evicted = true;
  }
  if (evicted) {
    NotifyWaiters();
  }
}

bool VectorIndex::TryBeginReload() noexcept {
  const uint64_t now_ns = SteadyNowNs();
  if (now_ns < reload_backoff_until_ns_.load(std::memory_order_acquire)) {
    return false;
  }
  VectorIndexState expected = VectorIndexState::EVICTED;
  return state_.compare_exchange_strong(expected, VectorIndexState::RELOADING,
                                        std::memory_order_acq_rel,
                                        std::memory_order_acquire);
}

void VectorIndex::AbortReloadToEvicted(uint64_t backoff_ns) noexcept {
  if (backoff_ns > 0) {
    reload_backoff_until_ns_.store(SteadyNowNs() + backoff_ns,
                                   std::memory_order_release);
  }
  VectorIndexState expected = VectorIndexState::RELOADING;
  (void)state_.compare_exchange_strong(expected, VectorIndexState::EVICTED,
                                       std::memory_order_acq_rel,
                                       std::memory_order_acquire);
  NotifyWaiters();
}

bool VectorIndex::InstallReloadedGraph(
    std::shared_ptr<const HnswGraph> new_graph, VectorDeltaStore new_delta,
    uint64_t new_applied_ts, uint64_t new_visible_ts, uint64_t new_gen,
    uint64_t new_graph_bytes, uint64_t new_delta_bytes,
    ChangeStream::Subscription new_sub, uint64_t new_min_visible_snapshot_ts) {
  // Strict lock ordering: `sync_mu_` -> `mu_`, matching `MarkDroppingAndClose`.
  std::lock_guard<std::mutex> slk(sync_mu_);
  {
    std::unique_lock<std::shared_mutex> lk(mu_);
    if (state_.load(std::memory_order_acquire) != VectorIndexState::RELOADING) {
      new_sub.Close();
      const uint64_t total_new = new_graph_bytes + new_delta_bytes;
      if (memory_pool_ != nullptr && total_new > 0) {
        memory_pool_->ReleaseVectorIndex(total_new);
      }
      return false;
    }

    sub_.Close();
    sub_ = std::move(new_sub);

    const uint64_t old_total = tracked_graph_bytes_ + tracked_delta_bytes_;
    graph_ = std::move(new_graph);
    delta_ = std::move(new_delta);
    tracked_graph_bytes_ = new_graph_bytes;
    tracked_delta_bytes_ = new_delta_bytes;
    ReleaseTrackedBytesLocked(old_total);

    const uint64_t eff_vis = std::max(new_applied_ts, new_visible_ts);
    applied_ts_.store(new_applied_ts, std::memory_order_release);
    visible_ts_.store(eff_vis, std::memory_order_release);
    active_gen_.store(new_gen, std::memory_order_release);

    uint64_t cur_min = min_visible_snapshot_ts_.load(std::memory_order_acquire);
    while (cur_min < new_min_visible_snapshot_ts &&
           !min_visible_snapshot_ts_.compare_exchange_weak(
               cur_min, new_min_visible_snapshot_ts, std::memory_order_release,
               std::memory_order_relaxed)) {}

    reload_backoff_until_ns_.store(0u, std::memory_order_release);
    last_access_ns_.store(SteadyNowNs(), std::memory_order_relaxed);

    // CAS `RELOADING -> READY` so a concurrent `MarkDroppingAndClose()`
    // storing `DROPPING` before blocking on `sync_mu_` can NEVER be
    // resurrected back to `READY`!
    VectorIndexState expected = VectorIndexState::RELOADING;
    if (!state_.compare_exchange_strong(expected, VectorIndexState::READY,
                                        std::memory_order_acq_rel,
                                        std::memory_order_acquire)) {
      sub_.Close();
      const uint64_t total = tracked_graph_bytes_ + tracked_delta_bytes_;
      graph_.reset();
      delta_.Clear();
      tracked_graph_bytes_ = 0;
      tracked_delta_bytes_ = 0;
      ReleaseTrackedBytesLocked(total);
      return false;
    }
    reload_count_.fetch_add(1u, std::memory_order_relaxed);
  }
  NotifyWaiters();
  return true;
}

void VectorIndex::MarkDroppingAndClose() noexcept {
  state_.store(VectorIndexState::DROPPING, std::memory_order_release);
  {
    std::lock_guard<std::mutex> slk(sync_mu_);
    sub_.Close();
  }
  {
    std::unique_lock<std::shared_mutex> lk(mu_);
    const uint64_t total = tracked_graph_bytes_ + tracked_delta_bytes_;
    graph_.reset();
    delta_.Clear();
    tracked_graph_bytes_ = 0;
    tracked_delta_bytes_ = 0;
    ReleaseTrackedBytesLocked(total);
  }
  NotifyWaiters();
}

void VectorIndex::MarkResyncing() noexcept {
  VectorIndexState expected = VectorIndexState::READY;
  state_.compare_exchange_strong(expected, VectorIndexState::RESYNCING,
                                 std::memory_order_acq_rel);
  NotifyWaiters();
}

bool VectorIndex::InstallResyncedGraph(
    std::shared_ptr<const HnswGraph> new_graph, uint64_t new_applied_ts,
    uint64_t new_gen, uint64_t new_tracked_bytes,
    ChangeStream::Subscription new_sub, uint64_t new_min_visible_snapshot_ts) {
  // Strict lock ordering: `sync_mu_` -> `mu_`, matching `MarkDroppingAndClose`.
  std::lock_guard<std::mutex> slk(sync_mu_);
  {
    std::unique_lock<std::shared_mutex> lk(mu_);
    if (state_.load(std::memory_order_acquire) == VectorIndexState::DROPPING) {
      new_sub.Close();
      if (memory_pool_ != nullptr && new_tracked_bytes > 0) {
        memory_pool_->ReleaseVectorIndex(new_tracked_bytes);
      }
      return false;
    }

    sub_.Close();
    sub_ = std::move(new_sub);

    const uint64_t old_total = tracked_graph_bytes_ + tracked_delta_bytes_;
    graph_ = std::move(new_graph);
    delta_.Clear();
    tracked_graph_bytes_ = new_tracked_bytes;
    tracked_delta_bytes_ = 0;
    ReleaseTrackedBytesLocked(old_total);
    applied_ts_.store(new_applied_ts, std::memory_order_release);
    visible_ts_.store(new_applied_ts, std::memory_order_release);
    active_gen_.store(new_gen, std::memory_order_release);
    uint64_t cur_min = min_visible_snapshot_ts_.load(std::memory_order_acquire);
    while (cur_min < new_min_visible_snapshot_ts &&
           !min_visible_snapshot_ts_.compare_exchange_weak(
               cur_min, new_min_visible_snapshot_ts, std::memory_order_release,
               std::memory_order_relaxed)) {}
    last_access_ns_.store(SteadyNowNs(), std::memory_order_relaxed);

    // CAS loop to `READY` that refuses to overwrite a concurrent `DROPPING`.
    VectorIndexState cur_st = state_.load(std::memory_order_acquire);
    while (cur_st != VectorIndexState::DROPPING &&
           !state_.compare_exchange_weak(cur_st, VectorIndexState::READY,
                                         std::memory_order_acq_rel,
                                         std::memory_order_acquire)) {}
    if (cur_st == VectorIndexState::DROPPING) {
      sub_.Close();
      const uint64_t total = tracked_graph_bytes_ + tracked_delta_bytes_;
      graph_.reset();
      delta_.Clear();
      tracked_graph_bytes_ = 0;
      tracked_delta_bytes_ = 0;
      ReleaseTrackedBytesLocked(total);
      return false;
    }
  }
  NotifyWaiters();
  return true;
}

VectorIndexTelemetryRow VectorIndex::GetTelemetryRow(
    uint64_t current_global_ts) const {
  VectorIndexTelemetryRow row;
  row.table_id = table_id_;
  row.index_id = index_id_;
  row.schema_name = schema_name_;
  row.table_name = table_name_;
  row.index_name = index_name_;
  row.artifact_id = artifact_id_;
  row.state = StateName(state_.load(std::memory_order_acquire));
  row.metric = MetricName(spec_.metric);
  row.dim = dim_;
  row.m = spec_.m;
  row.ef_construction = spec_.ef_construction;
  row.applied_ts = applied_ts_.load(std::memory_order_acquire);
  row.visible_ts = visible_ts_.load(std::memory_order_acquire);
  row.lag_ts = (current_global_ts > row.visible_ts)
                   ? (current_global_ts - row.visible_ts)
                   : 0u;
  row.compaction_count = compaction_count_.load(std::memory_order_relaxed);
  row.quantization = std::string(VectorQuantizationName(spec_.quantization));
  row.reload_count = reload_count_.load(std::memory_order_relaxed);

  std::shared_lock<std::shared_mutex> lk(mu_);
  if (graph_ != nullptr) {
    row.live_vectors = graph_->live_count();
    row.deleted_vectors = graph_->deleted_count();
  }
  row.delta_vectors = delta_.VersionCount();
  row.graph_bytes = tracked_graph_bytes_ + tracked_delta_bytes_;
  return row;
}

}  // namespace rocksql
