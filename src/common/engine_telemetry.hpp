#pragma once

// =============================================================================
// common/engine_telemetry.hpp — Layer-Neutral Live Engine Telemetry Interface
// =============================================================================
//
// Declares plain POD snapshot structs and the pure abstract
// `EngineTelemetryProvider` interface consumed by `Catalog` / `pg_catalog`
// virtual views (`rocksql_memory_pools`, `rocksql_storage_stats`,
// `rocksql_spill_stats`) and implemented by `Database` without introducing
// any upward `catalog -> server/storage/txn` library dependency cycle.
// =============================================================================

#include <cstdint>
#include <string>
#include <vector>

namespace rocksql {

// Point-in-time row exposed by `pg_catalog.rocksql_memory_pools` for each
// memory pool tier (`root`, `oltp_shielded`, `olap_spillable`,
// `non_spillable`, `txn_write`, `columnar_cache`).
struct MemoryPoolSnapshotRow {
  std::string pool_name;
  uint64_t used_bytes = 0;
  uint64_t peak_bytes = 0;
  uint64_t limit_bytes = 0;
  uint32_t active_spillable_groups = 0;
  uint64_t elastic_block_cache_bytes = 0;
};

// Point-in-time summary row exposed by `pg_catalog.rocksql_storage_stats`.
struct StorageStatsSnapshot {
  uint64_t block_cache_capacity_bytes = 0;
  uint64_t block_cache_min_bytes = 0;
  uint64_t block_cache_max_bytes = 0;
  uint64_t block_cache_usage_bytes = 0;
  uint64_t block_cache_hits = 0;
  uint64_t block_cache_misses = 0;
  uint64_t write_buffer_capacity_bytes = 0;
  uint64_t write_buffer_usage_bytes = 0;
  uint64_t l0_file_count = 0;
  uint64_t pending_compaction_bytes = 0;
  bool is_write_stopped = false;
  uint64_t delayed_write_rate_bps = 0;
  uint64_t total_sst_bytes = 0;
  uint64_t current_ts = 0;
  uint64_t oldest_active_read_ts = 0;
  uint64_t full_history_ts_low = 0;
  uint64_t pending_deferred_drops = 0;
};

// Point-in-time summary row exposed by `pg_catalog.rocksql_spill_stats`.
struct SpillStatsSnapshot {
  uint64_t active_blocks = 0;
  uint64_t resident_blocks = 0;
  uint64_t pinned_blocks = 0;
  uint64_t resident_bytes = 0;
  uint64_t live_disk_bytes = 0;
  uint64_t max_disk_bytes = 0;
  uint64_t total_spilled_bytes_disk = 0;
  uint64_t total_spilled_bytes_raw = 0;
  uint64_t eviction_count = 0;
  uint64_t reload_count = 0;
  uint64_t active_stream_files = 0;
  uint64_t active_sorted_files = 0;
  uint64_t write_rate_limit_bps = 0;
};

// Non-owning observability provider registered on `Catalog` by `Database`.
// Lifetime: caller (`Database`) MUST call `catalog->SetTelemetryProvider(nullptr)`
// before tearing down `engine_`, `memory_pool_`, or `spill_engine_`.
class EngineTelemetryProvider {
 public:
  virtual ~EngineTelemetryProvider() = default;

  [[nodiscard]] virtual std::vector<MemoryPoolSnapshotRow>
  SnapshotMemoryPools() const = 0;

  [[nodiscard]] virtual StorageStatsSnapshot SnapshotStorageStats() const = 0;

  [[nodiscard]] virtual SpillStatsSnapshot SnapshotSpillStats() const = 0;
};

}  // namespace rocksql
