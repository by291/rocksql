// =============================================================================
// storage/storage_perf.cpp — RocksDB PerfContext Telemetry Bridge
// =============================================================================
//
// Isolates `<rocksdb/perf_context.h>` and `<rocksdb/perf_level.h>` strictly in
// `src/storage/` so `rocksql_storage` keeps `RocksDB::rocksdb` `PRIVATE` and
// `src/execution/` has zero direct or transitive `<rocksdb/...>` includes.
// =============================================================================

#include "storage/storage_perf.hpp"

#include <rocksdb/perf_context.h>
#include <rocksdb/perf_level.h>

namespace rocksql {

uint8_t EnterStoragePerfTiming() noexcept {
  const rocksdb::PerfLevel prev = rocksdb::GetPerfLevel();

  if (prev < rocksdb::PerfLevel::kEnableTime) {
    rocksdb::SetPerfLevel(rocksdb::PerfLevel::kEnableTime);
  }

  return static_cast<uint8_t>(prev);
}

StoragePerfCounters ReadStoragePerfCounters() noexcept {
  const rocksdb::PerfContext* ctx = rocksdb::get_perf_context();

  StoragePerfCounters out;
  out.block_read_time_ns = ctx->block_read_time;
  out.block_cache_hit_count = ctx->block_cache_hit_count;
  out.block_read_count = ctx->block_read_count;
  out.logical_read_bytes =
      ctx->get_read_bytes + ctx->multiget_read_bytes + ctx->iter_read_bytes;
  return out;
}

void RestoreStoragePerfLevel(uint8_t prev_level) noexcept {
  const auto prev = static_cast<rocksdb::PerfLevel>(prev_level);
  if (prev < rocksdb::PerfLevel::kEnableTime) {
    rocksdb::SetPerfLevel(prev);
  }
}

}  // namespace rocksql
