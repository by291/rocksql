#pragma once

// =============================================================================
// txn/mvcc_gc.hpp — Native RocksDB UDT MVCC Garbage Collector
// =============================================================================
//
// Coordinates MVCC version, point-tombstone, and `DeleteRange` tombstone
// reclamation across `cf_data` and `cf_index` using RocksDB 11.8.1's native
// User-Defined Timestamp watermark (`DB::IncreaseFullHistoryTsLow`) and
// parallel manual compaction (`RocksEngine::CompactData`).
//
// Reclamation Contract:
//   RocksDB retains full MVCC history for all timestamps `ts >= ts_low` and
//   physically drops superseded versions, point `Delete` tombstones, and
//   `DeleteRange` tombstones with `ts < ts_low` during both background
//   compactions and explicit `CompactData()` sweeps.
// =============================================================================

#include <atomic>
#include <cstdint>

#include "common/status.hpp"

namespace rocksql {

class RocksEngine;

// Summary metadata returned by a single MVCC garbage-collection sweep
// (`MvccGc::RunOnce()` / `Database::RunVacuum()`).
struct GcStats {
  uint64_t safe_gc_ts = 0;
};

// Native RocksDB UDT MVCC garbage collector backed by
// `RocksEngine::AdvanceFullHistoryTsLow()` and `RocksEngine::CompactData()`.
class MvccGc {
 public:
  // Advances RocksDB's `full_history_ts_low` across both `cf_data` and
  // `cf_index` to `gc_ts_low` and triggers a manual compaction sweep to
  // physically reclaim obsolete versions, point tombstones, and `DeleteRange`
  // tombstones strictly older than `gc_ts_low`.
  //
  // Callers MUST ensure no active or future transaction can read at any
  // timestamp `< gc_ts_low`.
  [[nodiscard]] static Result<GcStats> RunOnce(
      RocksEngine* engine, uint64_t gc_ts_low,
      std::atomic<bool>* canceled = nullptr);
};

}  // namespace rocksql
