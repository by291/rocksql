#pragma once

// =============================================================================
// txn/mvcc_gc.hpp — MVCC Version & Tombstone Garbage Collector
// =============================================================================
//
// Reclaims obsolete MVCC row and secondary-index versions from `cf_data` that
// are strictly older than `safe_gc_ts` (the minimum snapshot `read_ts` across
// all active transactions, or `global_ts_` when idle).
//
// Keyspace & Ordering Invariant:
//   Every entry in `cf_data` is keyed as `[logical_key][~commit_ts: uint64 BE]`.
//   Because `KeyCodec` logical keys within every table and index keyspace are
//   prefix-free and `~commit_ts` bitwise-inverts the commit timestamp, scanning
//   `cf_data` in ascending byte order visits each distinct `logical_key` in a
//   contiguous run sorted newest-first (`commit_ts` strictly descending).
// =============================================================================

#include <atomic>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>

#include <rocksdb/compaction_filter.h>

#include "common/status.hpp"

namespace rocksql {

class RocksEngine;

// Lock-free shared GC watermark and compaction observability state.
//
// Ownership & Lifetime:
//   Owned via `std::shared_ptr<GcState>` by `RocksEngine`, passed into
//   `MvccCompactionFilterFactory`, and shared with `TxnManager` /
//   `ActiveTxnRegistry`. Using `std::shared_ptr` eliminates raw back-pointers
//   from RocksDB compaction callbacks to `TxnManager` or `Database`, avoiding
//   any use-after-free during `RocksEngine::Open()` or `~RocksEngine()`
//   background compactions.
struct GcState {
  static constexpr uint64_t kNoOverride = std::numeric_limits<uint64_t>::max();

  // Live safe GC watermark continuously published by `TxnManager` /
  // `ActiveTxnRegistry` under `registry_->mu`. Starts at 0 so every committed
  // version (`commit_ts >= 1`) is preserved until recovery completes and
  // snapshots advance.
  std::atomic<uint64_t> live_safe_gc_ts{0};

  // Optional explicit watermark override used ONLY by MANUAL compactions
  // (`context.is_manual_compaction == true`) during `MvccGc::RunOnce()` while
  // holding `compact_mu`. Scoping overrides strictly to manual compactions
  // guarantees concurrent background compactions never overshoot active readers.
  std::atomic<uint64_t> override_safe_gc_ts{kNoOverride};

  // Monotonically incremented whenever DDL writes `DeleteRange` tombstones
  // directly into `cf_data` (`Catalog::DropTable`, `Catalog::DropIndex`)
  // without advancing `TxnManager::global_ts_`. Observed by `Database::GcLoop()`
  // so dropped tables/indexes are compacted away even on an idle database.
  std::atomic<uint64_t> ddl_delete_gen{0};

  // Serializes explicit `MvccGc::RunOnce()` sweeps so `override_safe_gc_ts`
  // and manual-compaction counter deltas never interleave across callers.
  std::mutex compact_mu;

  // Cumulative counters across ALL compactions on `cf_data` (background + manual).
  std::atomic<uint64_t> total_keys_scanned{0};
  std::atomic<uint64_t> total_versions_deleted{0};
  std::atomic<uint64_t> total_tombstones_deleted{0};
  std::atomic<uint64_t> total_compactions{0};

  // Cumulative counters for MANUAL compactions only
  // (`context.is_manual_compaction == true`), used by `MvccGc::RunOnce()` to
  // compute exact sweep deltas even if background compactions finish nearby.
  std::atomic<uint64_t> manual_keys_scanned{0};
  std::atomic<uint64_t> manual_versions_deleted{0};
  std::atomic<uint64_t> manual_tombstones_deleted{0};
  // Counts manual compaction jobs that observed `is_full_compaction == true`,
  // allowing `RocksEngine::CompactData()` to detect when cascading upper-level
  // SSTs landed beside non-overlapping bottommost SSTs without merging.
  std::atomic<uint64_t> manual_full_compactions{0};

  // Resolves the safe GC watermark for a single compaction job.
  //
  // Memory Ordering: `acquire` loads pair with `release` stores in
  // `ActiveTxnRegistry` (for `live_safe_gc_ts`) and `MvccGc::RunOnce()` (for
  // `override_safe_gc_ts`).
  [[nodiscard]] uint64_t EffectiveSafeGcTs(
      bool is_manual_compaction) const noexcept {
    if (is_manual_compaction) {
      const uint64_t ov = override_safe_gc_ts.load(std::memory_order_acquire);
      if (ov != kNoOverride) {
        return ov;
      }
    }

    return live_safe_gc_ts.load(std::memory_order_acquire);
  }
};

// Summary counters returned by a single explicit MVCC garbage-collection sweep
// (`MvccGc::RunOnce()` / `Database::RunVacuum()`).
//
// Contract:
//   - `versions_deleted` / `tombstones_deleted`: exact count of MVCC versions
//     and tombstones physically dropped during this manual compaction sweep.
//     Versions already reclaimed earlier by automatic background compactions
//     are already gone and are not double-counted here.
//   - `keys_scanned`: logical-key groups inspected across manual compaction
//     jobs during this sweep. Because `RocksEngine::CompactData()` uses
//     `BottommostLevelCompaction::kForceOptimized` (avoiding re-compacting
//     SSTs newly written within the same `CompactRange` call), single-pass
//     manual compactions (typical on small/medium DBs) report the exact
//     distinct logical-key count; on large multi-level DBs where `CompactRange`
//     cascades across levels (`L0 -> L1`, `L1 -> L2`, ...), this accumulates
//     logical-key groups inspected across those cascading passes.
//   - `safe_gc_ts`: watermark enforced for this sweep.
struct GcStats {
  uint64_t keys_scanned = 0;
  uint64_t versions_deleted = 0;
  uint64_t tombstones_deleted = 0;
  uint64_t safe_gc_ts = 0;
};

// Creates the RocksDB `CompactionFilterFactory` installed on `cf_data` to
// reclaim obsolete MVCC versions and safe tombstones in-stream during
// background and manual compactions.
[[nodiscard]] std::shared_ptr<rocksdb::CompactionFilterFactory>
CreateMvccCompactionFilterFactory(std::shared_ptr<GcState> state);

// LSM-native MVCC garbage collector backed by `MvccCompactionFilterFactory`
// on `cf_data` and exclusive manual compaction (`RocksEngine::CompactData()`).
class MvccGc {
 public:
  // Triggers an exclusive manual compaction over `cf_data` while installing a
  // scoped manual-only watermark override (`safe_gc_ts`) under
  // `GcState::compact_mu`, reclaiming MVCC versions and safe tombstones that
  // are provably invisible to any active or future snapshot (`>= safe_gc_ts`):
  //   - Retains all versions with `commit_ts > safe_gc_ts`.
  //   - Among versions with `commit_ts <= safe_gc_ts`, retains the single
  //     newest live baseline; drops the top tombstone when RocksDB runs a
  //     full compaction (`is_full_compaction == true`) or preserves it in
  //     partial compactions to prevent zombie resurrection from lower SSTs.
  //   - Drops all strictly older shadowed versions at any compaction level.
  //
  // `sync_wal` is retained for API compatibility; compaction writes immutable
  // SSTs and updates MANIFEST atomically without generating WAL records.
  [[nodiscard]] static Result<GcStats> RunOnce(RocksEngine* engine,
                                               uint64_t safe_gc_ts,
                                               bool sync_wal = false);
};

}  // namespace rocksql
