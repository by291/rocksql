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
//   executes a single predictable branch and NEVER calls
//   `rocksdb::GetPerfLevel()`, `rocksdb::SetPerfLevel()`, or
//   `rocksdb::get_perf_context()`, ensuring zero TLS overhead on regular OLTP
//   and OLAP queries.
// =============================================================================

#include <cstddef>
#include <cstdint>

#include <rocksdb/perf_context.h>
#include <rocksdb/perf_level.h>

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
    if (!active_) {
      return;
    }

    prev_level_ = rocksdb::GetPerfLevel();
    if (prev_level_ < rocksdb::PerfLevel::kEnableTime) {
      rocksdb::SetPerfLevel(rocksdb::PerfLevel::kEnableTime);
    }

    const rocksdb::PerfContext* ctx = rocksdb::get_perf_context();
    start_block_read_time_ = ctx->block_read_time;
    start_cache_hits_ = ctx->block_cache_hit_count;
    start_cache_misses_ = ctx->block_read_count;
    start_logical_bytes_ =
        ctx->get_read_bytes + ctx->multiget_read_bytes + ctx->iter_read_bytes;
  }

  ScopedRocksPerfGuard(const ScopedRocksPerfGuard&) = delete;
  ScopedRocksPerfGuard& operator=(const ScopedRocksPerfGuard&) = delete;

  ~ScopedRocksPerfGuard() noexcept {
    if (!active_) {
      return;
    }

    const rocksdb::PerfContext* ctx = rocksdb::get_perf_context();
    if (ctx->block_read_time >= start_block_read_time_) {
      accum_->io_wait_ms +=
          static_cast<double>(ctx->block_read_time - start_block_read_time_) /
          1'000'000.0;
    }
    if (ctx->block_cache_hit_count >= start_cache_hits_) {
      accum_->block_cache_hits +=
          (ctx->block_cache_hit_count - start_cache_hits_);
    }
    if (ctx->block_read_count >= start_cache_misses_) {
      accum_->block_cache_misses +=
          (ctx->block_read_count - start_cache_misses_);
    }

    const uint64_t end_logical_bytes =
        ctx->get_read_bytes + ctx->multiget_read_bytes + ctx->iter_read_bytes;
    if (end_logical_bytes >= start_logical_bytes_) {
      accum_->storage_bytes_read += (end_logical_bytes - start_logical_bytes_);
    }

    if (prev_level_ < rocksdb::PerfLevel::kEnableTime) {
      rocksdb::SetPerfLevel(prev_level_);
    }
  }

 private:
  bool active_ = false;
  RocksPerfAccum* accum_ = nullptr;
  rocksdb::PerfLevel prev_level_ = rocksdb::PerfLevel::kDisable;
  uint64_t start_block_read_time_ = 0;
  uint64_t start_cache_hits_ = 0;
  uint64_t start_cache_misses_ = 0;
  uint64_t start_logical_bytes_ = 0;
};

}  // namespace rocksql
