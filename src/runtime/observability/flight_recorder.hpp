#pragma once

// =============================================================================
// runtime/observability/flight_recorder.hpp — Lock-Free Sharded In-Memory Flight Recorder
// =============================================================================
//
// Provides a bounded 2 MiB (16 shards × 2048 cache-line-aligned 64-byte slots)
// lock-free ring buffer recording high-frequency internal engine transitions
// and diagnostic anomalies with ~10–15 ns write overhead and zero heap
// allocations on the hot path:
//
//   - Formally race-free & TSan-clean: every field inside `FlightSlot` is a
//     64-bit `std::atomic<uint64_t>` bracketed by an odd/even release-acquire
//     sequence word (`seq`), with zero `thread_local` state and zero global
//     atomic contention across shards.
//   - Auto-dumped synchronously on `LogLevel::CRITICAL` inside `logging.cpp`
//     (with re-entrancy protection) so fatal failures preserve recent internal
//     causality before process exit.
//   - Exposed to operators via both lock-free `SELECT rocksql_dump_diagnostics()`
//     and `SELECT * FROM pg_catalog.rocksql_flight_recorder`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "runtime/observability/logging.hpp"

namespace rocksql {

// Compact canonical event code recorded in the Flight Recorder ring buffer.
// Keep values sequential and < 256 so each code packs into 1 byte inside the
// 64-byte `FlightSlot` metadata word.
enum class FlightEvent : uint8_t {
  NONE = 0,

  // OPS lifecycle
  DB_OPEN = 1,
  DB_CLOSE = 2,
  LOG_REOPEN = 3,

  // TXN & Concurrency
  WAL_SYNC_POISONED = 10,
  WAL_SYNC_SLOW = 11,
  DEADLOCK_DETECTED = 12,
  LOCK_TIMEOUT = 13,
  LOCK_ESCALATED = 14,
  SSI_ABORT = 15,
  CHANGE_STREAM_RESYNC = 16,

  // STORAGE & Spill
  ROCKSDB_STALL = 20,
  ROCKSDB_BG_ERROR = 21,
  SPILL_QUOTA_EXCEEDED = 22,

  // GOVERNANCE
  MEM_POOL_EXHAUSTED = 30,
  ELASTIC_CACHE_RESIZED = 31,
  SCHED_QUEUE_FULL = 32,

  // COLUMNAR
  COL_REPLICA_ACTIVATED = 40,
  COL_RESYNC_REBUILD = 41,
  COL_COMPACT_COMPLETE = 42,
  COL_SCAN_FALLBACK = 43,

  // EXEC (AQE, Parallel Gather, DAG, Spill, Skew)
  AQE_EMPTY_BUILD_SKIP = 50,
  AQE_INLJ_TO_HJ = 51,
  AQE_DOP_ADJUST = 52,
  PARALLEL_GATHER_FALLBACK = 53,
  OP_SPILL_START = 54,
  HJ_SKEW_SLICE = 55,
  SORT_MULTIPASS_COMPACT = 56,
  DAG_CYCLE_DETECTED = 57,

  // OPTIMIZER & Plan Cache
  DPHYP_BUDGET_EXCEEDED = 60,
  JOIN_GOO_FALLBACK = 61,
  JOIN_AST_FALLBACK = 62,
  OPT_NON_CONVERGE = 63,
  PSP_VARIANT_EVICT = 64,
  PLAN_CACHE_INVALIDATE = 65,
};

// Returns the stable snake_case name for `event`.
[[nodiscard]] const char* FlightEventName(FlightEvent event) noexcept;

// Decoded immutable value snapshot of one committed Flight Recorder record.
struct FlightRecord {
  uint64_t seq = 0;
  uint64_t ts_ns = 0;
  uint32_t tid = 0;
  uint32_t conn_id = 0;
  uint64_t txn_id = 0;
  uint64_t query_id = 0;
  LogComp comp = LogComp::OPS;
  FlightEvent event = FlightEvent::NONE;
  uint8_t shard_id = 0;
  int64_t arg0 = 0;
  int64_t arg1 = 0;
  int64_t arg2 = 0;
};

// Records one compact event into the calling thread's hashed shard.
// Automatically attaches `CurrentLogContext()` (`conn_id`, `txn_id`,
// `query_id`), OS `tid`, and UTC epoch nanoseconds. Lock-free and `noexcept`.
void RecordFlightEvent(LogComp comp, FlightEvent event, int64_t arg0 = 0,
                       int64_t arg1 = 0, int64_t arg2 = 0) noexcept;

// Captures up to `max_events` most-recent committed records across all shards,
// sorted newest-first by `(ts_ns, shard_id, seq)`.
[[nodiscard]] std::vector<FlightRecord> SnapshotFlightRecorder(
    size_t max_events = 256);

// Formats a self-contained human-readable diagnostic report combining live
// logging statistics (`GetLogStats()`) with the newest `max_events` Flight
// Recorder events (used by `SELECT rocksql_dump_diagnostics([max_events])`).
[[nodiscard]] std::string FormatDiagnosticsDump(size_t max_events = 100);

// Clears all Flight Recorder slots (intended strictly for deterministic unit
// test isolation).
void ClearFlightRecorderForTest() noexcept;

}  // namespace rocksql
