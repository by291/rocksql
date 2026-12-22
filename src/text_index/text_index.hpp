#pragma once

// =============================================================================
// text_index/text_index.hpp — Per-Index Multi-Version BM25F/Trigram Runtime
// =============================================================================
//
// Encapsulates the runtime state of one persistent native BM25/BM25F or trigram
// full-text index:
//   - Embeds `SidecarResidencyGate` directly for epoch-guarded LRU eviction,
//     single-flight reload, anti-thrash backoff, and cooperative reload waits.
//   - Immutable `std::shared_ptr<const Bm25Segment>` snapshot (`segment_`)
//     swapped atomically on checkpoint/compaction so concurrent searches run
//     lock-free with zero posting-list mutation contention.
//   - Multi-version `TextDeltaStore` (`delta_`) buffering recent committed
//     post-checkpoint mutations (`PUT`, `ALL_NULL`, `DELETE`) with descending
//     `commit_ts` version chains so older `REPEATABLE READ` / `SERIALIZABLE`
//     snapshots observe exact point-in-time documents and corpus statistics.
//   - `RootMemoryPool::TEXT_INDEX` budget accounting with RAII cleanup and
//     graceful `EVICTED` transition under memory pressure.
//   - Crash-safe zero-retokenization `CompactAndCheckpoint(safe_gc_ts)`
//     guarding disk I/O with `ArtifactIoGate` and writing `seg_<next_gen>.bm25`
//     + atomic `manifest.bin`.
//
// Strict Lock-Ordering Invariant (TSan-Critical):
//   `sync_mu_` -> `mu_` -> `{residency_gate_.mu_ (leaf), wait_mu_ (leaf)}`.
//   `ArtifactIoGate::mu_` is a strict leaf mutex. Neither `mu_` nor `sync_mu_`
//   is ever held across disk I/O or blocking waits.
// =============================================================================

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <string>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "catalog/index_am.hpp"
#include "common/base/status.hpp"
#include "common/obs/engine_telemetry.hpp"
#include "runtime/sidecar_residency.hpp"
#include "sidecar/artifact_io_gate.hpp"
#include "text/text_query.hpp"
#include "text/trigram_query.hpp"
#include "text_index/bm25_segment.hpp"
#include "text_index/text_delta_store.hpp"
#include "txn/change_stream.hpp"

namespace rocksql {

class RootMemoryPool;
class SessionActivity;
class StorageAccess;

// Lock-free read snapshot returned by `TextIndex::SnapshotForSearch`.
struct TextIndexSearchSnapshot {
  std::shared_ptr<const Bm25Segment> segment;
  EffectiveBm25Stats stats;
  std::vector<TextDeltaCandidate> delta_matches;
  TextDeltaPkSet superseded_pks;
  Bm25IndexSpec spec;
  std::vector<uint32_t> indexed_col_indices;
};

// Lock-free read snapshot returned by `TextIndex::SnapshotForTrigramDnf` and
// `TextIndex::SnapshotForTrigramSimilarity`.
struct TrigramIndexSearchSnapshot {
  std::shared_ptr<const Bm25Segment> segment;
  std::vector<TextDeltaCandidate> delta_matches;
  TextDeltaPkSet superseded_pks;
  TrigramIndexSpec spec;
  uint32_t indexed_col_idx = 0;
};

class TextIndex {
 public:
  TextIndex(std::shared_ptr<const TableCatalogEntry> table,
            IndexCatalogEntry index_entry, std::filesystem::path artifact_dir,
            RootMemoryPool* memory_pool,
            std::shared_ptr<const Bm25Segment> initial_segment,
            uint64_t initial_applied_ts, uint64_t initial_gen,
            uint64_t initial_tracked_bytes,
            ChangeStream::Subscription subscription,
            uint64_t initial_min_visible_snapshot_ts = 0,
            bool start_evicted = false,
            std::shared_ptr<ArtifactIoGate> io_gate = nullptr);

  ~TextIndex() noexcept;

  TextIndex(const TextIndex&) = delete;
  TextIndex& operator=(const TextIndex&) = delete;
  TextIndex(TextIndex&&) = delete;
  TextIndex& operator=(TextIndex&&) = delete;

  // --- Metadata & Atomic State Accessors -----------------------------------

  [[nodiscard]] uint32_t table_id() const noexcept { return table_id_; }
  [[nodiscard]] uint32_t index_id() const noexcept { return index_id_; }
  [[nodiscard]] uint64_t artifact_id() const noexcept { return artifact_id_; }
  [[nodiscard]] IndexAccessMethod access_method() const noexcept {
    return access_method_;
  }
  [[nodiscard]] bool IsTrigram() const noexcept {
    return access_method_ == IndexAccessMethod::TRIGRAM;
  }
  [[nodiscard]] const Bm25IndexSpec& bm25_spec() const noexcept {
    return spec_;
  }
  [[nodiscard]] const TrigramIndexSpec& trigram_spec() const noexcept {
    return trigram_spec_;
  }
  [[nodiscard]] std::vector<uint32_t> indexed_col_indices() const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return col_indices_;
  }
  [[nodiscard]] const std::filesystem::path& artifact_dir() const noexcept {
    return artifact_dir_;
  }
  [[nodiscard]] std::shared_ptr<const TableCatalogEntry> table() const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return table_;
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
  [[nodiscard]] uint64_t applied_ts() const noexcept {
    return durable_applied_ts();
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

  // --- Search & Bounded Catch-Up -------------------------------------------

  // Captures a consistent search snapshot (`segment` + exact point-in-time
  // `EffectiveBm25Stats` combining `segment`, `delta_`, and optional caller
  // `RYOW` overrides + scored `delta_matches` + `superseded_pks`).
  // Returns `false` if dropping, not `READY`, or `read_ts <
  // min_visible_snapshot_ts()` (caller falls back to exact scan).
  [[nodiscard]] bool SnapshotForSearch(
      uint64_t read_ts, const text_query::ParsedBm25Query& query,
      bool ordered_by_score, const TextDeltaPkSet* ryow_superseded_pks,
      uint64_t ryow_extra_live_docs, double ryow_extra_weighted_len,
      std::span<const uint64_t> ryow_extra_term_dfs,
      TextIndexSearchSnapshot* out) const;

  // Captures a consistent trigram DNF search snapshot (`segment` + matching
  // delta PKs + `superseded_pks`) at `read_ts`. Returns `false` if dropping,
  // not `READY`, not a trigram index, or `read_ts < min_visible_snapshot_ts()`.
  [[nodiscard]] bool SnapshotForTrigramDnf(
      uint64_t read_ts, const trigram_query::TrigramDnfQuery& query,
      const TextDeltaPkSet* ryow_superseded_pks,
      TrigramIndexSearchSnapshot* out) const;

  // Captures a consistent trigram Jaccard similarity snapshot at `read_ts`.
  [[nodiscard]] bool SnapshotForTrigramSimilarity(
      uint64_t read_ts, std::span<const std::string> query_grams,
      double min_sim, bool threshold_inclusive, bool ordered,
      const TextDeltaPkSet* ryow_superseded_pks,
      TrigramIndexSearchSnapshot* out) const;

  // Waits up to `timeout_ms` (under `ScopedBlockingWait` + cancellation checks
  // outside `wait_mu_`) for `visible_ts() >= target_ts`. Returns `true` if
  // caught up, `false` if timed out / evicted / resyncing / dropping, or error
  // on cancellation.
  [[nodiscard]] Result<bool> WaitForVisibleTs(
      uint64_t target_ts, uint64_t timeout_ms,
      const SessionActivity* activity = nullptr,
      const std::atomic<bool>* cancel_flag = nullptr);

  // --- ChangeStream Delta Application & Compaction -------------------------

  // Decodes and tokenizes `ev` and applies it to `delta_` without advancing
  // `visible_ts_`. Callers MUST invoke `AdvanceVisibleTs(...)` strictly AFTER
  // applying all events belonging to a `ChangeBatch` / transaction so readers
  // in `WaitForVisibleTs()` never observe a half-applied multi-row commit.
  [[nodiscard]] Status ApplySingleEvent(const ChangeEvent& ev,
                                        const StorageAccess* storage = nullptr);

  // Advances `visible_ts_` monotonically to at least `ts` and wakes waiters.
  void AdvanceVisibleTs(uint64_t ts) noexcept;

  // Advances `min_visible_snapshot_ts_` monotonically to at least `ts`.
  void AdvanceMinVisibleSnapshotTs(uint64_t ts) noexcept;

  // Discards buffered delta mutations and releases tracked delta bytes (used
  // when a pre-registration `ChangeStream` drain falls back to tail replay).
  void ClearDeltaForReplay() noexcept;

  // Returns `true` iff `delta_` version count or tombstone ratio warrants
  // background zero-retokenization compaction.
  [[nodiscard]] bool NeedsCompaction(size_t delta_merge_threshold,
                                     double delete_ratio_threshold) const;

  // Compacts `segment_` off-lock (purging tombstones `<= safe_gc_ts` and
  // folding `delta_` versions `<= compact_ts` without re-tokenizing surviving
  // segment docs), persists `seg_<next_gen>.bm25` + atomic `manifest.bin`
  // guarded by `io_gate_`, swaps in memory, and unlinks `old_gen`.
  [[nodiscard]] Status CompactAndCheckpoint(uint64_t safe_gc_ts,
                                            bool force = false);

  // --- Residency, Eviction, Reload & Drop Transitions ----------------------

  // Epoch-guarded eviction (`READY -> EVICTED` iff `epoch == expected_epoch`).
  // Releases all resident buffers and `RootMemoryPool::TEXT_INDEX` bytes.
  [[nodiscard]] bool TryEvictFromMemory(uint64_t expected_epoch) noexcept;

  // Marks this index permanently dropping (`dropping_ = true` and `FAILED`),
  // closes `ChangeStream::Subscription`, wakes waiters, and releases tracked
  // memory.
  void MarkDroppingAndClose() noexcept;

  // Single-flight reload & resync gate wrappers delegating to `residency_gate_`
  // and waking `WaitForVisibleTs` waiters immediately on state transitions.
  [[nodiscard]] bool TryBeginReload(uint64_t* reload_epoch_out) noexcept;
  void AbortReloadToEvicted(uint64_t reload_epoch, uint64_t backoff_ns,
                            std::string err = {}) noexcept;
  [[nodiscard]] bool TryBeginResync(uint64_t* resync_epoch_out) noexcept;
  // Precondition: caller holds `sync_mutex()`, matching
  // `InstallResyncedSegment`.
  void AbortResyncToEvicted(uint64_t resync_epoch) noexcept;

  // Atomically installs a reloaded segment, off-lock replayed delta store, and
  // Dekker-fenced `ChangeStream` subscription under `sync_mu_ -> mu_` iff
  // `!dropping_` and `CompleteReload(reload_epoch)` succeeds.
  [[nodiscard]] bool InstallReloadedSegment(
      uint64_t reload_epoch, std::shared_ptr<const Bm25Segment> new_segment,
      TextDeltaStore new_delta, uint64_t new_applied_ts,
      uint64_t new_visible_ts, uint64_t new_gen, uint64_t new_segment_bytes,
      uint64_t new_delta_bytes, ChangeStream::Subscription new_sub,
      uint64_t new_min_visible_snapshot_ts);

  // Installs a freshly rebuilt segment after `RESYNC_REQUIRED` iff
  // `!dropping_` and `CompleteResync(resync_epoch)` succeeds.
  // Precondition: caller holds `sync_mutex()`.
  [[nodiscard]] bool InstallResyncedSegment(
      uint64_t resync_epoch, std::shared_ptr<const Bm25Segment> new_segment,
      uint64_t new_applied_ts, uint64_t new_gen, uint64_t new_tracked_bytes,
      ChangeStream::Subscription new_sub, uint64_t new_min_visible_snapshot_ts);

  // Monotonically refreshes cached table schema and column slot indices after
  // non-destructive DDL (including O(1) `ALTER TABLE ADD/DROP/RENAME`).
  void SetTable(std::shared_ptr<const TableCatalogEntry> table);

  [[nodiscard]] std::mutex& sync_mutex() noexcept { return sync_mu_; }
  [[nodiscard]] ChangeStream::Subscription& subscription() noexcept {
    return sub_;
  }

  // Produces one row for `pg_catalog.rocksql_text_indexes`.
  [[nodiscard]] TextIndexTelemetryRow GetTelemetryRow(
      uint64_t current_global_ts) const;

  [[nodiscard]] static uint64_t SteadyNowNs() noexcept;

 private:
  void ReleaseTrackedBytesLocked(uint64_t bytes) noexcept;
  void EvictSelfUnderLockLocked() noexcept;
  void NotifyWaiters() noexcept;

  const uint32_t table_id_ = 0;
  const uint32_t index_id_ = 0;
  const uint64_t artifact_id_ = 0;
  const IndexAccessMethod access_method_ = IndexAccessMethod::BM25;
  const Bm25IndexSpec spec_;
  const TrigramIndexSpec trigram_spec_;
  const std::string schema_name_;
  const std::string table_name_;
  const std::string index_name_;
  const std::filesystem::path artifact_dir_;
  RootMemoryPool* const memory_pool_ = nullptr;
  std::shared_ptr<ArtifactIoGate> io_gate_;

  std::atomic<bool> dropping_{false};
  mutable SidecarResidencyGate residency_gate_;

  std::atomic<uint64_t> visible_ts_{0};
  std::atomic<uint64_t> durable_applied_ts_{0};
  std::atomic<uint64_t> active_gen_{0};
  std::atomic<uint64_t> min_visible_snapshot_ts_{0};
  std::atomic<uint64_t> compaction_count_{0};
  std::atomic<uint64_t> tracked_bytes_{0};

  // Protects `table_`, `col_indices_`, `full_schema_`, `segment_`, `delta_`,
  // and tracked byte breakdown. Never held across disk I/O or compaction.
  mutable std::shared_mutex mu_;
  std::shared_ptr<const TableCatalogEntry> table_;
  std::vector<uint32_t> col_indices_;
  std::vector<LogicalType> full_schema_;
  std::shared_ptr<const Bm25Segment> segment_;
  TextDeltaStore delta_;
  uint64_t tracked_segment_bytes_ = 0;
  uint64_t tracked_delta_bytes_ = 0;

  // Serializes `ChangeStream` polling, delta replay, and compaction per index.
  std::mutex sync_mu_;
  ChangeStream::Subscription sub_;

  // Leaf mutex + CV solely for `WaitForVisibleTs` wakeups.
  mutable std::mutex wait_mu_;
  std::condition_variable wait_cv_;
};

}  // namespace rocksql
