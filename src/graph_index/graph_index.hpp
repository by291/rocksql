#pragma once

// =============================================================================
// graph_index/graph_index.hpp — Per-Index Native CSR/CSC Runtime & Row Decoder
// =============================================================================
//
// Encapsulates the runtime state of one persistent native CSR/CSC graph index
// (`CREATE INDEX ... USING graph (src_col, dst_col) WITH (...)`):
//   - `GraphEdgeRowDecoder`: Schema-evolution-safe (`DecodeTableRow`) edge
//     extractor resolving `src`, `dst`, optional `weight_col` (by immutable
//     `col_id`), and optional `label_col` (by immutable `col_id`). Skips rows
//     with NULL endpoints and normalizes NULL/NaN weights to `1.0`.
//   - `GraphIndex`:
//       * Embeds `SidecarResidencyGate` directly for epoch-guarded LRU
//         eviction, single-flight reload, anti-thrash backoff, and cooperative
//         reload waits.
//       * Publishes pre-built immutable `GraphSegment`, `GraphTombstoneMap`,
//         and `GraphDeltaSnapshot` handles atomically at `AdvanceVisibleTs()`
//         so concurrent `PinReadView()` / `PinHandles()` callers execute under
//         a brief shared lock with ZERO mutations, ZERO data races, and strict
//         multi-event transaction batch atomicity.
//       * Tracks resident segment + delta bytes against
//         `RootMemoryPool::GRAPH_INDEX` with RAII cleanup on eviction and drop.
//       * Runs off-lock `CompactAndCheckpoint(safe_gc_ts)` persisting
//         `seg_<next_gen>.graph` + atomic `manifest.bin` before swapping in
//         memory and unlinking the superseded generation file.
//
// Lock Hierarchy (strictly enforced to guarantee zero deadlocks):
//   `sync_mu_` -> `mu_` -> `residency_gate_.mu_` (leaf) / `wait_mu_` (leaf).
//   Neither `mu_` nor `sync_mu_` is ever held across disk I/O or blocking waits.
//
// Dependency Invariant (Rule 3j):
//   Depends ONLY on `common/`, `runtime/`, `catalog/`, `txn/change_stream.hpp`,
//   and `graph_index/`.
// =============================================================================

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "catalog/index_am.hpp"
#include "common/base/status.hpp"
#include "common/obs/engine_telemetry.hpp"
#include "graph_index/graph_delta_store.hpp"
#include "graph_index/graph_read_view.hpp"
#include "graph_index/graph_segment.hpp"
#include "graph_index/graph_types.hpp"
#include "runtime/sidecar_residency.hpp"
#include "txn/change_stream.hpp"

namespace rocksql {

class RootMemoryPool;
class SessionActivity;

// Decoded logical edge extracted from one base-table `cf_data` row.
struct DecodedGraphEdge {
  GraphNodeKey src;
  GraphNodeKey dst;
  double weight = 1.0;
  std::optional<std::string> label;
};

// Immutable pinned handles returned by `GraphIndex::PinHandles()` so callers
// constructing a transaction-scoped `GraphRyowOverlay` bind against the exact
// same `(base, tombstones, delta)` tuple later passed to `GraphReadView`.
struct GraphPinnedHandles {
  std::shared_ptr<const GraphSegment> base;
  std::shared_ptr<const GraphTombstoneMap> tombstones;
  std::shared_ptr<const GraphDeltaSnapshot> delta;
};

class StorageAccess;
class ToastResolver;

// Schema-evolution-safe edge decoder bound to one `(TableCatalogEntry,
// IndexCatalogEntry, GraphIndexSpec)` tuple.
class GraphEdgeRowDecoder {
 public:
  GraphEdgeRowDecoder() = default;

  // Resolves `(src_col, dst_col)` from `index_entry.key_columns` and optional
  // `(weight_col, label_col)` from immutable `col_id`s in `spec`, precomputing
  // a deduplicated projection list for `DecodeTableRow`.
  [[nodiscard]] static Result<GraphEdgeRowDecoder> Create(
      const TableCatalogEntry& table, const IndexCatalogEntry& index_entry,
      const GraphIndexSpec& spec);

  // Decodes one raw `cf_data` row payload into a `DecodedGraphEdge`. Returns
  // `std::nullopt` when either endpoint (`src` or `dst`) is SQL `NULL`.
  // Normalizes SQL `NULL` or `NaN` weights to `1.0`.
  [[nodiscard]] Result<std::optional<DecodedGraphEdge>> DecodeRow(
      const TableCatalogEntry& table, std::string_view raw_row_val,
      const ToastResolver* toast_resolver = nullptr) const;

  // Extracts a `DecodedGraphEdge` from already-decoded projected cells aligned
  // 1-to-1 with `projected_col_indices()`. Shared with `ExecGraphQueryAdapter`
  // when building `GraphRyowOverlay` via `sidecar_scan::ScanUncommittedTableRows`
  // so row decoding, weight normalization, and NULL-endpoint suppression live
  // in one single source of truth.
  [[nodiscard]] Result<std::optional<DecodedGraphEdge>> DecodeProjectedValues(
      std::span<const Value> projected_vals) const;

  [[nodiscard]] const GraphSchemaConfig& schema() const noexcept {
    return schema_;
  }
  [[nodiscard]] std::span<const LogicalType> full_schema() const noexcept {
    return full_schema_;
  }
  [[nodiscard]] std::span<const uint32_t> projected_col_indices()
      const noexcept {
    return projected_col_indices_;
  }

 private:
  GraphSchemaConfig schema_{};
  std::vector<LogicalType> full_schema_;
  std::vector<uint32_t> projected_col_indices_;

  uint32_t src_slot_ = 0;
  uint32_t dst_slot_ = 0;
  std::optional<uint32_t> weight_slot_;
  std::optional<uint32_t> label_slot_;
};

// Coordinates per-artifact on-disk segment/manifest writers against
// `DeferredDropQueue` artifact directory reclamation (`ReclaimRetiredArtifact`).
// Once an artifact ID is marked retired, no new disk writer can begin and
// `MarkRetiredAndWait` blocks until all in-flight writers finish, preventing a
// racing compaction, reload, or rebuild from re-creating `g_<artifact_id>/`
// after `std::filesystem::remove_all`.
class GraphArtifactIoGate {
 public:
  class ScopedWriteGuard {
   public:
    ScopedWriteGuard() = default;
    ScopedWriteGuard(GraphArtifactIoGate* gate, uint64_t artifact_id) noexcept
        : gate_(gate), artifact_id_(artifact_id) {}
    ~ScopedWriteGuard() noexcept { Reset(); }

    ScopedWriteGuard(const ScopedWriteGuard&) = delete;
    ScopedWriteGuard& operator=(const ScopedWriteGuard&) = delete;
    ScopedWriteGuard(ScopedWriteGuard&& other) noexcept
        : gate_(other.gate_), artifact_id_(other.artifact_id_) {
      other.gate_ = nullptr;
      other.artifact_id_ = 0;
    }
    ScopedWriteGuard& operator=(ScopedWriteGuard&& other) noexcept {
      if (this != &other) {
        Reset();
        gate_ = other.gate_;
        artifact_id_ = other.artifact_id_;
        other.gate_ = nullptr;
        other.artifact_id_ = 0;
      }
      return *this;
    }

    [[nodiscard]] explicit operator bool() const noexcept {
      return gate_ != nullptr;
    }

    void Reset() noexcept {
      if (gate_ != nullptr) {
        gate_->EndWrite(artifact_id_);
        gate_ = nullptr;
        artifact_id_ = 0;
      }
    }

   private:
    GraphArtifactIoGate* gate_ = nullptr;
    uint64_t artifact_id_ = 0;
  };

  [[nodiscard]] ScopedWriteGuard TryBeginWrite(uint64_t artifact_id) {
    std::lock_guard<std::mutex> lk(mu_);
    if (retired_.contains(artifact_id)) {
      return ScopedWriteGuard{};
    }
    ++active_writers_[artifact_id];
    return ScopedWriteGuard(this, artifact_id);
  }

  void MarkRetired(uint64_t artifact_id) {
    if (artifact_id == 0) {
      return;
    }
    std::lock_guard<std::mutex> lk(mu_);
    retired_.insert(artifact_id);
  }

  void MarkRetiredAndWait(uint64_t artifact_id) {
    if (artifact_id == 0) {
      return;
    }
    std::unique_lock<std::mutex> lk(mu_);
    retired_.insert(artifact_id);
    cv_.wait(lk, [&]() {
      const auto it = active_writers_.find(artifact_id);
      return it == active_writers_.end() || it->second == 0;
    });
  }

 private:
  void EndWrite(uint64_t artifact_id) noexcept {
    bool notify = false;
    {
      std::lock_guard<std::mutex> lk(mu_);
      const auto it = active_writers_.find(artifact_id);
      if (it != active_writers_.end()) {
        if (it->second <= 1) {
          active_writers_.erase(it);
          notify = true;
        } else {
          --it->second;
        }
      }
    }
    if (notify) {
      cv_.notify_all();
    }
  }

  std::mutex mu_;
  std::condition_variable cv_;
  std::unordered_set<uint64_t> retired_;
  std::unordered_map<uint64_t, uint32_t> active_writers_;
};

// Runtime owner of one persistent native CSR/CSC graph index.
class GraphIndex {
 public:
  GraphIndex(std::shared_ptr<const TableCatalogEntry> table,
             IndexCatalogEntry index_entry, GraphIndexSpec spec,
             GraphEdgeRowDecoder decoder, std::filesystem::path artifact_dir,
             RootMemoryPool* memory_pool,
             std::shared_ptr<const GraphSegment> initial_segment,
             uint64_t initial_durable_applied_ts, uint64_t initial_visible_ts,
             uint64_t initial_gen, uint64_t initial_segment_bytes,
             uint64_t initial_delta_bytes,
             ChangeStream::Subscription subscription,
             uint64_t initial_min_visible_snapshot_ts = 0,
             std::optional<GraphDeltaStore> initial_delta = std::nullopt,
             bool start_evicted = false,
             std::shared_ptr<GraphArtifactIoGate> io_gate = nullptr,
             uint64_t initial_node_count = 0,
             uint64_t initial_live_edge_count = 0,
             uint64_t initial_deleted_edge_count = 0);

  ~GraphIndex() noexcept;

  GraphIndex(const GraphIndex&) = delete;
  GraphIndex& operator=(const GraphIndex&) = delete;
  GraphIndex(GraphIndex&&) = delete;
  GraphIndex& operator=(GraphIndex&&) = delete;

  // --- Metadata & Atomic State Accessors -----------------------------------

  [[nodiscard]] uint32_t table_id() const noexcept { return table_id_; }
  [[nodiscard]] uint32_t index_id() const noexcept { return index_id_; }
  [[nodiscard]] uint64_t artifact_id() const noexcept { return artifact_id_; }
  [[nodiscard]] const std::string& index_name() const noexcept {
    return index_name_;
  }
  [[nodiscard]] const GraphIndexSpec& spec() const noexcept { return spec_; }
  [[nodiscard]] const GraphSchemaConfig& schema() const noexcept {
    return schema_;
  }
  [[nodiscard]] const std::filesystem::path& artifact_dir() const noexcept {
    return artifact_dir_;
  }

  [[nodiscard]] std::shared_ptr<const TableCatalogEntry> table() const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return table_;
  }
  [[nodiscard]] GraphEdgeRowDecoder decoder() const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return decoder_;
  }

  [[nodiscard]] bool is_dropping() const noexcept {
    return dropping_.load(std::memory_order_acquire);
  }
  [[nodiscard]] SidecarResidencyState state() const noexcept {
    return residency_gate_.state();
  }
  [[nodiscard]] SidecarResidencyGate& residency_gate() noexcept {
    return residency_gate_;
  }
  [[nodiscard]] const SidecarResidencyGate& residency_gate() const noexcept {
    return residency_gate_;
  }
  [[nodiscard]] uint64_t residency_epoch() const noexcept {
    return residency_gate_.current_epoch();
  }
  [[nodiscard]] uint64_t visible_ts() const noexcept {
    return visible_ts_.load(std::memory_order_acquire);
  }
  [[nodiscard]] uint64_t durable_applied_ts() const noexcept {
    return durable_applied_ts_.load(std::memory_order_acquire);
  }
  [[nodiscard]] uint64_t active_gen() const noexcept {
    return active_gen_.load(std::memory_order_acquire);
  }
  [[nodiscard]] uint64_t min_visible_snapshot_ts() const noexcept {
    return min_visible_snapshot_ts_.load(std::memory_order_acquire);
  }
  [[nodiscard]] uint64_t last_access_ns() const noexcept {
    return residency_gate_.last_access_ns();
  }
  [[nodiscard]] uint64_t tracked_bytes() const noexcept {
    return tracked_bytes_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] uint64_t evict_count() const noexcept {
    return residency_gate_.evict_count();
  }
  [[nodiscard]] uint64_t reload_count() const noexcept {
    return residency_gate_.reload_count();
  }
  [[nodiscard]] bool IsDirty() const noexcept {
    return visible_ts() > durable_applied_ts();
  }

  // --- Lock-Free Read View Pinning & Bounded Catch-Up ----------------------

  // Pins immutable `(base, tombstones, delta)` handles under a brief shared
  // lock and touches the LRU clock. Returns `std::nullopt` if dropping, not
  // `READY`, or `read_ts < min_visible_snapshot_ts()`.
  [[nodiscard]] std::optional<GraphPinnedHandles> PinHandles(
      uint64_t read_ts) const;

  // Pins a lock-free `GraphReadView` at `read_ts` (optionally layering a
  // caller-constructed `ryow` overlay). Returns `std::nullopt` if dropping,
  // not `READY`, or `read_ts < min_visible_snapshot_ts()`.
  [[nodiscard]] std::optional<GraphReadView> PinReadView(
      uint64_t read_ts,
      std::shared_ptr<const GraphRyowOverlay> ryow = nullptr) const;

  // Blocks cooperatively (via `ScopedBlockingWait`) up to `timeout_ms` until
  // `visible_ts() >= target_ts`. Returns `true` if caught up, `false` on
  // timeout / eviction / resync / drop, or `QUERY_CANCELED` on cancellation.
  [[nodiscard]] Result<bool> WaitForVisibleTs(
      uint64_t target_ts, uint64_t timeout_ms,
      const SessionActivity* activity = nullptr,
      const std::atomic<bool>* cancel_flag = nullptr);

  // --- ChangeStream Delta Application & Compaction -------------------------

  // Applies one committed `ChangeEvent` (`PUT` / `DELETE` / `TRUNCATE`) to the
  // in-memory delta buffer WITHOUT advancing `visible_ts_` or publishing the
  // delta snapshot. Callers MUST invoke `AdvanceVisibleTs(batch_max_ts)` once
  // all events in a `ChangeBatch` have been applied so readers never observe a
  // half-applied multi-row transaction.
  [[nodiscard]] Status ApplySingleEvent(const ChangeEvent& ev,
                                        const StorageAccess* storage = nullptr);

  // Atomically publishes any buffered delta mutations into immutable snapshots,
  // advances `visible_ts_` monotonically to at least `ts`, and wakes waiters.
  void AdvanceVisibleTs(uint64_t ts) noexcept;

  // Discards any buffered delta mutations and resets published delta snapshots
  // back to the clean base `segment_`, releasing tracked delta memory. Used
  // when a pre-registration `ChangeStream` drain fails mid-batch and falls back
  // to clean tail replay.
  void ClearDeltaForReplay() noexcept;

  // Returns `true` iff pending delta mutations or base-segment delete ratio
  // warrants background compaction.
  [[nodiscard]] bool NeedsCompaction(size_t delta_merge_threshold,
                                     double delete_ratio_threshold) const;

  // Compacts `segment_ + delta_` off-lock at `visible_ts()`, persists
  // `seg_<next_gen>.graph` + atomic `manifest.bin`, swaps in memory while
  // re-anchoring concurrent post-compact mutations, and unlinks the previous
  // generation file.
  [[nodiscard]] Status CompactAndCheckpoint(uint64_t safe_gc_ts,
                                            bool force = false);

  // --- Residency, Eviction, Reload & Drop Transitions ----------------------

  // Epoch-guarded eviction (`READY -> EVICTED` iff `epoch == expected_epoch`).
  // Releases all resident buffers and `RootMemoryPool::GRAPH_INDEX` bytes.
  [[nodiscard]] bool TryEvictFromMemory(uint64_t expected_epoch) noexcept;

  // Marks this index permanently `DROPPING`, wakes all reload/sync waiters,
  // closes `ChangeStream::Subscription`, and releases all tracked memory.
  void MarkDroppingAndClose() noexcept;

  // Single-flight reload & resync gate wrappers that delegate to
  // `residency_gate_` and wake `WaitForVisibleTs` waiters immediately on state
  // transitions.
  [[nodiscard]] bool TryBeginReload(uint64_t* reload_epoch_out) noexcept;
  void AbortReloadToEvicted(uint64_t reload_epoch, uint64_t backoff_ns,
                            std::string err = {}) noexcept;
  [[nodiscard]] bool TryBeginResync(uint64_t* resync_epoch_out) noexcept;
  void AbortResyncToEvicted(uint64_t resync_epoch) noexcept;

  // Atomically installs a cold-reloaded segment, replayed delta store, and
  // Dekker-fenced subscription iff `!dropping_` and `CompleteReload(epoch)`
  // succeeds. Releases newly reserved bytes and closes `new_sub` on rejection.
  [[nodiscard]] bool InstallReloadedSegment(
      uint64_t reload_epoch, std::shared_ptr<const GraphSegment> new_segment,
      GraphDeltaStore new_delta, uint64_t new_durable_applied_ts,
      uint64_t new_visible_ts, uint64_t new_gen, uint64_t new_segment_bytes,
      uint64_t new_delta_bytes, ChangeStream::Subscription new_sub,
      uint64_t new_min_visible_snapshot_ts);

  // Atomically installs a freshly rebuilt segment after `RESYNC_REQUIRED` iff
  // `!dropping_` and `residency_gate_.CompleteResync(resync_epoch)` succeeds.
  // Caller MUST hold `sync_mutex()`. Releases newly reserved bytes and closes
  // `new_sub` on rejection.
  [[nodiscard]] bool InstallResyncedSegment(
      uint64_t resync_epoch, std::shared_ptr<const GraphSegment> new_segment,
      uint64_t new_durable_applied_ts, uint64_t new_gen,
      uint64_t new_tracked_bytes, ChangeStream::Subscription new_sub,
      uint64_t new_min_visible_snapshot_ts);

  // Refreshes cached table schema & decoder monotonically (ignoring entries
  // whose `schema_version` is not strictly newer than `table_->schema_version`)
  // after non-destructive DDL (e.g., O(1) `ALTER TABLE ADD/DROP/RENAME`).
  void RefreshTable(std::shared_ptr<const TableCatalogEntry> table,
                    GraphEdgeRowDecoder new_decoder);

  [[nodiscard]] std::mutex& sync_mutex() noexcept { return sync_mu_; }
  [[nodiscard]] ChangeStream::Subscription& subscription() noexcept {
    return sub_;
  }

  // Produces one row for `pg_catalog.rocksql_graph_indexes` (21 columns).
  [[nodiscard]] GraphIndexTelemetryRow GetTelemetryRow(
      uint64_t current_global_ts) const;

  [[nodiscard]] static uint64_t SteadyNowNs() noexcept;

 private:
  void PublishDeltaSnapshotsLocked();
  void ReleaseTrackedBytesLocked(uint64_t bytes) noexcept;
  void EvictSelfUnderLockLocked() noexcept;
  void NotifyWaiters() noexcept;

  const uint32_t table_id_ = 0;
  const uint32_t index_id_ = 0;
  const uint64_t artifact_id_ = 0;
  const GraphIndexSpec spec_;
  const GraphSchemaConfig schema_;
  const std::string index_name_;
  const std::filesystem::path artifact_dir_;
  RootMemoryPool* const memory_pool_ = nullptr;
  std::shared_ptr<GraphArtifactIoGate> io_gate_;

  std::atomic<bool> dropping_{false};
  mutable SidecarResidencyGate residency_gate_;

  std::atomic<uint64_t> visible_ts_{0};
  std::atomic<uint64_t> durable_applied_ts_{0};
  std::atomic<uint64_t> active_gen_{0};
  std::atomic<uint64_t> min_visible_snapshot_ts_{0};
  std::atomic<uint64_t> compaction_count_{0};
  std::atomic<uint64_t> tracked_bytes_{0};

  // Protects `table_`, `decoder_`, `segment_`, `delta_`, published snapshots,
  // cached telemetry counts, and tracked byte breakdown. Never held across
  // disk I/O or blocking waits.
  mutable std::shared_mutex mu_;
  std::shared_ptr<const TableCatalogEntry> table_;
  GraphEdgeRowDecoder decoder_;
  std::shared_ptr<const GraphSegment> segment_;
  GraphDeltaStore delta_;
  std::shared_ptr<const GraphDeltaSnapshot> published_delta_snap_;
  std::shared_ptr<const GraphTombstoneMap> published_tombstones_;
  bool delta_dirty_ = false;

  uint64_t tracked_segment_bytes_ = 0;
  uint64_t tracked_delta_bytes_ = 0;

  // Last-known segment counts preserved for telemetry while `EVICTED`.
  uint64_t last_node_count_ = 0;
  uint64_t last_live_edge_count_ = 0;
  uint64_t last_deleted_edge_count_ = 0;

  // Serializes `ChangeStream` polling, delta replay, and compaction per index.
  std::mutex sync_mu_;
  ChangeStream::Subscription sub_;

  // Leaf mutex + CV solely for `WaitForVisibleTs` wakeups.
  mutable std::mutex wait_mu_;
  std::condition_variable wait_cv_;
};

}  // namespace rocksql
