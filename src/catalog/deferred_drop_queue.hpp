#pragma once

// =============================================================================
// catalog/deferred_drop_queue.hpp — Deferred Physical Data/Index Drop Queue
// =============================================================================
//
// Manages persistent `cf_sys["gc_drop:<20-digit-id>"]` entries recording
// half-open `cf_data` (`0x01`) and `cf_index` (`0x02`) key ranges belonging to
// dropped tables and secondary indexes.
//
// Why Deferred Physical Drops Exist:
//   Synchronously issuing `WriteBatch::DeleteRange` during `DROP TABLE` /
//   `DROP INDEX` would destroy rows still needed by older active `REPEATABLE
//   READ` / `SERIALIZABLE` snapshots. Instead, DDL commits persist a
//   `DeferredDropEntry` into non-UDT `cf_sys` with `drop_ts = commit_ts` in
//   the same atomic WAL batch as the `cf_meta` deletion. Background GC and
//   `VACUUM` call `Reclaim(safe_gc_ts)` once `safe_gc_ts >= drop_ts`, issuing
//   one atomic `WriteBatch` containing `DeleteRangeUdt` + `DeleteSys` and
//   waking `RocksEngine::NotifyDataRangeDeleted()`.
//
// Concurrency & Lock Order:
//   - `mu_` is a pure leaf `std::shared_mutex` (never held across RocksDB I/O,
//     never acquires `TxnManager`, `LockManager`, or `CatalogStore` locks).
// =============================================================================

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"

namespace rocksql {

class RocksEngine;
class StorageWriteBatch;

class DeferredDropQueue {
 public:
  static constexpr const char* kGcDropKeyPrefix = "gc_drop:";

  explicit DeferredDropQueue(RocksEngine* engine) noexcept : engine_(engine) {}

  DeferredDropQueue(const DeferredDropQueue&) = delete;
  DeferredDropQueue& operator=(const DeferredDropQueue&) = delete;
  DeferredDropQueue(DeferredDropQueue&&) = delete;
  DeferredDropQueue& operator=(DeferredDropQueue&&) = delete;

  // Formats `cf_sys` key `"gc_drop:<20-digit-zero-padded-drop_id>"`.
  [[nodiscard]] static std::string GcDropKey(uint64_t drop_id);

  // Recovers all persisted `gc_drop:*` entries from `cf_sys` on startup,
  // advances `next_drop_id_` strictly past the maximum recovered ID, and calls
  // `engine_->NotifyDataRangeDeleted()` if any pending drops exist.
  [[nodiscard]] Status LoadFromDisk();

  // Allocates the next strictly monotonic deferred-drop record ID.
  [[nodiscard]] uint64_t AllocateDropId() noexcept {
    return next_drop_id_.fetch_add(1, std::memory_order_relaxed);
  }

  // Serializes a `DeferredDropEntry` with `drop_ts`, `ranges`, and optional
  // `columnar_replica_ids` into `batch` (`cf_sys["gc_drop:<id>"]`) without
  // mutating in-memory `pending_drops_` until `OnCommitted()` is called after
  // WAL persistence succeeds.
  [[nodiscard]] Status StageDeferredDrop(
      uint64_t drop_ts, std::vector<std::pair<std::string, std::string>> ranges,
      StorageWriteBatch* batch, DeferredDropEntry* staged_out,
      std::vector<uint64_t> columnar_replica_ids = {},
      std::vector<uint64_t> vector_artifact_ids = {},
      std::vector<uint64_t> text_artifact_ids = {});

  // Publishes a durably committed `DeferredDropEntry` into `pending_drops_`
  // strictly AFTER the commit `WriteBatch` succeeds.
  void OnCommitted(DeferredDropEntry entry);

  // Installs the post-commit callback invoked for each reclaimed
  // `columnar_replica_id` strictly AFTER the `DeleteSys("gc_drop:<id>")`
  // `WriteBatch` commits (crash-safe directory reclamation).
  void SetColumnarDropCallback(std::function<void(uint64_t)> cb);

  // Installs the post-commit callback invoked for each reclaimed HNSW
  // `vector_artifact_id` strictly AFTER the `DeleteSys("gc_drop:<id>")`
  // `WriteBatch` commits (crash-safe sidecar directory reclamation).
  void SetVectorIndexDropCallback(std::function<void(uint64_t)> cb);

  // Installs the post-commit callback invoked for each reclaimed BM25
  // `text_artifact_id` strictly AFTER the `DeleteSys("gc_drop:<id>")`
  // `WriteBatch` commits (crash-safe sidecar directory reclamation).
  void SetTextIndexDropCallback(std::function<void(uint64_t)> cb);

  // Reclaims all queued deferred drops with `drop_ts <= safe_gc_ts`.
  // Snapshots eligible entries under shared `mu_`, releases `mu_` BEFORE
  // issuing one atomic `WriteBatch` (`DeleteRangeUdt` + `DeleteSys`), calls
  // `engine_->NotifyDataRangeDeleted()` strictly when KV ranges were deleted,
  // erases reclaimed IDs under unique `mu_`, and invokes `columnar_drop_cb_`
  // strictly AFTER the `WriteBatch` commits.
  [[nodiscard]] Result<ReclaimedDropResult> Reclaim(uint64_t safe_gc_ts);

  // Returns the maximum `columnar_replica_id` across all currently queued
  // deferred drops (`0` if none). Used by `CatalogStore::LoadFromDisk()` to
  // guarantee monotonic replica ID allocation across restarts.
  [[nodiscard]] uint64_t MaxColumnarReplicaId() const;

  // Returns the maximum `vector_artifact_id` across all currently queued
  // deferred drops (`0` if none).
  [[nodiscard]] uint64_t MaxVectorArtifactId() const;

  // Returns the maximum `text_artifact_id` across all currently queued
  // deferred drops (`0` if none).
  [[nodiscard]] uint64_t MaxTextArtifactId() const;

  // Returns the number of queued deferred drops in memory.
  [[nodiscard]] size_t PendingCount() const;

  // Returns true iff at least one queued deferred drop satisfies
  // `drop_ts <= safe_gc_ts`.
  [[nodiscard]] bool HasReclaimable(uint64_t safe_gc_ts) const;

 private:
  RocksEngine* engine_ = nullptr;
  mutable std::shared_mutex mu_;
  ankerl::unordered_dense::map<uint64_t, DeferredDropEntry> pending_drops_;
  std::atomic<uint64_t> next_drop_id_{1};

  // Leaf mutex guarding callback installation/copy; never held across callback
  // invocation or nested inside `mu_`.
  mutable std::mutex callback_mu_;
  std::function<void(uint64_t)> columnar_drop_cb_;
  std::function<void(uint64_t)> vector_drop_cb_;
  std::function<void(uint64_t)> text_drop_cb_;
};

}  // namespace rocksql
