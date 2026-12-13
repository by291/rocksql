#pragma once

// =============================================================================
// txn/mvcc_gc.hpp — Native RocksDB UDT MVCC Garbage Collector
// =============================================================================
//
// Coordinates MVCC version, point-tombstone, and `DeleteRange` tombstone
// reclamation across `cf_data`, `cf_index`, and `cf_meta` using RocksDB
// 11.8.1's native User-Defined Timestamp watermark
// (`DB::IncreaseFullHistoryTsLow`), lightweight background watermark
// advancement (`AdvanceWatermark`), and non-exclusive manual compaction
// (`RocksEngine::CompactData` / `RocksEngine::CompactKeyRanges`).
//
// Reclamation Contract:
//   RocksDB retains full MVCC history for all timestamps `ts >= ts_low` and
//   physically drops superseded versions, point `Delete` tombstones, and
//   `DeleteRange` tombstones with `ts < ts_low` during both organic
//   rate-limited background compactions and explicit `CompactData()` /
//   targeted `CompactKeyRanges()` sweeps.
// =============================================================================

#include <atomic>
#include <cstdint>

#include "common/base/status.hpp"

namespace rocksql {

class RocksEngine;

// Summary metadata returned by a single MVCC garbage-collection sweep
// (`MvccGc::AdvanceWatermark()`, `MvccGc::RunOnce()`, `Database::RunVacuum()`,
// or `Database::RunGcNow()`).
struct GcStats {
  uint64_t safe_gc_ts = 0;
};

// Native RocksDB UDT MVCC garbage collector backed by
// `RocksEngine::AdvanceFullHistoryTsLow()` and `RocksEngine::CompactData()`.
class MvccGc {
 public:
  // Advances RocksDB's `full_history_ts_low` across `cf_data`, `cf_index`, and
  // `cf_meta` to `safe_gc_ts` without triggering any manual compaction, allowing
  // normal rate-limited background compactions to prune obsolete versions.
  //
  // Callers MUST ensure no active or future transaction can read at any
  // timestamp `< safe_gc_ts`.
  [[nodiscard]] static Result<GcStats> AdvanceWatermark(RocksEngine* engine,
                                                        uint64_t safe_gc_ts);

  // Advances RocksDB's `full_history_ts_low` to `gc_ts_low` and triggers a
  // non-exclusive manual compaction sweep (`CompactData`) to physically reclaim
  // obsolete versions, point tombstones, and `DeleteRange` tombstones strictly
  // older than `gc_ts_low`.
  //
  // Callers MUST ensure no active or future transaction can read at any
  // timestamp `< gc_ts_low`.
  [[nodiscard]] static Result<GcStats> RunOnce(
      RocksEngine* engine, uint64_t gc_ts_low,
      std::atomic<bool>* canceled = nullptr);
};

}  // namespace rocksql
