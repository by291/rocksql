#pragma once

// =============================================================================
// storage/storage_perf.hpp — RocksDB-Free Thread-Local Storage I/O Telemetry
// =============================================================================
//
// Exposes minimal thread-local storage performance counters (block read time,
// block cache hits/misses, and logical read bytes) to upper layers such as
// `execution/perf_profiler.cpp` without leaking `<rocksdb/perf_context.h>` or
// `<rocksdb/perf_level.h>` outside `src/storage/`.
// =============================================================================

#include <cstdint>

namespace rocksql {

// Snapshot of cumulative thread-local storage read counters.
struct StoragePerfCounters {
  uint64_t block_read_time_ns = 0;
  uint64_t block_cache_hit_count = 0;
  uint64_t block_read_count = 0;
  uint64_t logical_read_bytes = 0;
};

// Enables timing-level storage performance counters on the calling thread if
// currently below timing level, returning an opaque previous-level token that
// must be passed back to `RestoreStoragePerfLevel()`.
[[nodiscard]] uint8_t EnterStoragePerfTiming() noexcept;

// Reads the current thread-local storage performance counters.
[[nodiscard]] StoragePerfCounters ReadStoragePerfCounters() noexcept;

// Restores the thread-local storage performance level to `prev_level` when it
// was raised by `EnterStoragePerfTiming()`.
void RestoreStoragePerfLevel(uint8_t prev_level) noexcept;

}  // namespace rocksql
