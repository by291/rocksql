#pragma once

// =============================================================================
// execution/perf_profiler.hpp — Zero-Overhead RocksDB Execution Perf Profiler
// =============================================================================
//
// Provides a lightweight, thread-local RAII guard (`ScopedRocksPerfGuard`) and
// lock-free accumulator (`RocksPerfAccum`) for capturing fine-grained RocksDB
// storage telemetry during `EXPLAIN ANALYZE` and `EXPLAIN (ANALYZE, BUFFERS)`:
//   - `io_wait_ms`:         block read I/O wall time (`block_read_time`, ns->ms)
//   - `block_cache_hits`:   RocksDB `block_cache_hit_count` delta
//   - `block_cache_misses`: RocksDB `block_read_count` delta (actual block I/O)
//   - `storage_bytes_read`: consistent logical-KV bytes read
//                           (`get_read_bytes + multiget_read_bytes +
//                           iter_read_bytes`; never mixes compressed SST
//                           `block_read_byte`)
//
// Guardrail G1 (Zero Normal-Query Overhead):
//   When `active == false` (`telemetry == nullptr`), `ScopedRocksPerfGuard`
//   executes a single predictable inline branch and NEVER enters `Enter()` /
//   `Exit()` or touches RocksDB TLS counters, ensuring zero overhead on
//   regular OLTP and OLAP queries.
//
// Header Isolation Invariant:
//   `rocksdb/perf_context.h` and `rocksdb/perf_level.h` are intentionally
//   confined to `perf_profiler.cpp` so including `perf_profiler.hpp` never
//   drags RocksDB headers into pure compute operators or server headers.
// =============================================================================

#include <cstddef>
#include <cstdint>

namespace rocksql {

// Per-operator (or per-worker) lock-free accumulator for RocksDB storage
// telemetry and `Transaction::MultiGet` batch counts, flushed once to
// `PipelineTelemetryTable::AddProfileStats()` on EOF or early `Close()`.
struct RocksPerfAccum {
  double io_wait_ms = 0.0;
  uint64_t multiget_calls = 0;
  uint64_t multiget_keys = 0;
  uint64_t block_cache_hits = 0;
  uint64_t block_cache_misses = 0;
  uint64_t storage_bytes_read = 0;

  [[nodiscard]] bool HasAny() const noexcept {
    return io_wait_ms > 0.0 || multiget_calls > 0 || multiget_keys > 0 ||
           block_cache_hits > 0 || block_cache_misses > 0 ||
           storage_bytes_read > 0;
  }

  void RecordMultiGet(size_t key_count) noexcept {
    ++multiget_calls;
    multiget_keys += static_cast<uint64_t>(key_count);
  }

  void Reset() noexcept {
    io_wait_ms = 0.0;
    multiget_calls = 0;
    multiget_keys = 0;
    block_cache_hits = 0;
    block_cache_misses = 0;
    storage_bytes_read = 0;
  }
};

// Thread-local RAII guard capturing RocksDB `PerfContext` deltas for a single
// storage call (`GetData`, `BatchPointLookup`, `MultiGet`, iterator setup)
// strictly when `active == true` (`collect_telemetry`).
class ScopedRocksPerfGuard {
 public:
  ScopedRocksPerfGuard(bool active, RocksPerfAccum* accum) noexcept
      : active_(active && accum != nullptr), accum_(accum) {
    if (active_) {
      Enter();
    }
  }

  ScopedRocksPerfGuard(const ScopedRocksPerfGuard&) = delete;
  ScopedRocksPerfGuard& operator=(const ScopedRocksPerfGuard&) = delete;

  ~ScopedRocksPerfGuard() noexcept {
    if (active_) {
      Exit();
    }
  }

 private:
  void Enter() noexcept;
  void Exit() noexcept;

  bool active_ = false;
  RocksPerfAccum* accum_ = nullptr;
  uint8_t prev_level_ = 0;
  uint64_t start_block_read_time_ = 0;
  uint64_t start_cache_hits_ = 0;
  uint64_t start_cache_misses_ = 0;
  uint64_t start_logical_bytes_ = 0;
};

}  // namespace rocksql
