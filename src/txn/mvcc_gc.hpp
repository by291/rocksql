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

#include <cstdint>

#include "common/status.hpp"

namespace rocksql {

class RocksEngine;

// Summary counters returned by a single MVCC garbage-collection sweep.
struct GcStats {
  uint64_t keys_scanned = 0;
  uint64_t versions_deleted = 0;
  uint64_t tombstones_deleted = 0;
  uint64_t safe_gc_ts = 0;
};

// Stateless MVCC garbage collector scanning `cf_data` and reclaiming dead
// versions in bounded RocksDB WriteBatches.
class MvccGc {
 public:
  // Scans `cf_data` grouped by logical key and reclaims all MVCC versions
  // provably invisible to any active or future snapshot (`>= safe_gc_ts`):
  //   - Retains all versions with `commit_ts > safe_gc_ts`.
  //   - Among versions with `commit_ts <= safe_gc_ts`, retains only the single
  //     newest version if it is live, or deletes it too if it is a tombstone.
  //   - Deletes all strictly older versions (counting any older tombstones in
  //     `tombstones_deleted`).
  [[nodiscard]] static Result<GcStats> RunOnce(RocksEngine* engine,
                                               uint64_t safe_gc_ts,
                                               bool sync_wal = false);
};

}  // namespace rocksql
