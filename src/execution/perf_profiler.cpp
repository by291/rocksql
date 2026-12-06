// =============================================================================
// execution/perf_profiler.cpp — RocksDB PerfContext Telemetry Implementation
// =============================================================================
//
// Isolates `<rocksdb/perf_context.h>` and `<rocksdb/perf_level.h>` strictly in
// this translation unit so `execution/perf_profiler.hpp` and every downstream
// execution/server header remain free of transitive RocksDB header bloat.
// =============================================================================

#include "execution/perf_profiler.hpp"

#include <rocksdb/perf_context.h>
#include <rocksdb/perf_level.h>

namespace rocksql {

void ScopedRocksPerfGuard::Enter() noexcept {
  const rocksdb::PerfLevel prev = rocksdb::GetPerfLevel();
  prev_level_ = static_cast<uint8_t>(prev);

  if (prev < rocksdb::PerfLevel::kEnableTime) {
    rocksdb::SetPerfLevel(rocksdb::PerfLevel::kEnableTime);
  }

  const rocksdb::PerfContext* ctx = rocksdb::get_perf_context();
  start_block_read_time_ = ctx->block_read_time;
  start_cache_hits_ = ctx->block_cache_hit_count;
  start_cache_misses_ = ctx->block_read_count;
  start_logical_bytes_ =
      ctx->get_read_bytes + ctx->multiget_read_bytes + ctx->iter_read_bytes;
}

void ScopedRocksPerfGuard::Exit() noexcept {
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

  const auto prev = static_cast<rocksdb::PerfLevel>(prev_level_);
  if (prev < rocksdb::PerfLevel::kEnableTime) {
    rocksdb::SetPerfLevel(prev);
  }
}

}  // namespace rocksql
