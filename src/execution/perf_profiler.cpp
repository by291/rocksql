// =============================================================================
// execution/perf_profiler.cpp — Execution Storage I/O Telemetry Guard
// =============================================================================
//
// Delegates to `storage/storage_perf.hpp` so `src/execution/` has zero direct
// or transitive `<rocksdb/...>` includes.
// =============================================================================

#include "execution/perf_profiler.hpp"

#include "storage/storage_perf.hpp"

namespace rocksql {

void ScopedRocksPerfGuard::Enter() noexcept {
  prev_level_ = EnterStoragePerfTiming();

  const StoragePerfCounters start = ReadStoragePerfCounters();
  start_block_read_time_ = start.block_read_time_ns;
  start_cache_hits_ = start.block_cache_hit_count;
  start_cache_misses_ = start.block_read_count;
  start_logical_bytes_ = start.logical_read_bytes;
}

void ScopedRocksPerfGuard::Exit() noexcept {
  const StoragePerfCounters end = ReadStoragePerfCounters();

  if (end.block_read_time_ns >= start_block_read_time_) {
    accum_->io_wait_ms +=
        static_cast<double>(end.block_read_time_ns - start_block_read_time_) /
        1'000'000.0;
  }

  if (end.block_cache_hit_count >= start_cache_hits_) {
    accum_->block_cache_hits +=
        (end.block_cache_hit_count - start_cache_hits_);
  }

  if (end.block_read_count >= start_cache_misses_) {
    accum_->block_cache_misses +=
        (end.block_read_count - start_cache_misses_);
  }

  if (end.logical_read_bytes >= start_logical_bytes_) {
    accum_->storage_bytes_read +=
        (end.logical_read_bytes - start_logical_bytes_);
  }

  RestoreStoragePerfLevel(prev_level_);
}

}  // namespace rocksql
