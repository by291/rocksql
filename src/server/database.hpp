#pragma once

// =============================================================================
// server/database.hpp — Embedded RockSQL Database Instance
// =============================================================================
//
// Owns the storage engine (`RocksEngine`), MVCC transaction manager
// (`TxnManager`), and persistent schema catalog (`Catalog`) for a single
// RockSQL instance, and vends concurrent `Session` handles.
//
// Member Destruction Order Invariant:
//   `Catalog` and `TxnManager` store non-owning `RocksEngine*` pointers, and
//   `Catalog` also stores a non-owning `SessionRegistry*` pointer. Therefore
//   `engine_` MUST be declared first and `session_registry_` MUST be declared
//   BEFORE `catalog_` so neither `engine_` nor `session_registry_` ever dangles
//   while `Catalog` tears down. Similarly, `resource_scheduler_` owns the
//   unified `CooperativeScheduler` and periodic background GC / `AUTO-ANALYZE`
//   threads that access `catalog_`, `txn_manager_`, and `engine_`, so
//   `resource_scheduler_` MUST be declared LAST and `~Database()` MUST call
//   `resource_scheduler_->Stop()` strictly BEFORE any owned subsystem tears
//   down.
// =============================================================================

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>

#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/obs/engine_telemetry.hpp"
#include "common/obs/session_activity.hpp"
#include "notify/notification_broker.hpp"
#include "runtime/spill_engine.hpp"
#include "server/append_only_storage_manager.hpp"
#include "server/continuous_agg_manager.hpp"
#include "server/partition_lifecycle_manager.hpp"
#include "server/tiered_storage_manager.hpp"
#include "txn/mvcc_gc.hpp"

namespace rocksql {

class Catalog;
class ChangeStream;
class ColumnarManager;
class CooperativeScheduler;
class GraphIndexManager;
class KvStore;
class KvStoreProvider;
class PartitionLifecycleManager;
class ResourceScheduler;
class RocksEngine;
class RootMemoryPool;
class SidecarCoordinator;
class SpatialIndexManager;
class StorageAccess;
class Session;
class TextIndexManager;
class TxnManager;
class VectorIndexManager;

// Session identity and wire metadata supplied when creating a `Session`.
struct SessionInitInfo {
  uint32_t conn_id = 0;
  uint32_t secret_key = 0;
  std::string user = "rocksql";
  std::string database = "rocksql";
  std::string application_name;
  std::string client_addr;
  std::string timezone = "UTC";
};

// Summary counters returned by `Database::RunAutoAnalyzeOnce()`.
struct AutoAnalyzeStats {
  uint32_t tables_checked = 0;
  uint32_t tables_analyzed = 0;
  uint32_t tables_skipped_locked = 0;
};

// Snapshot of instance-wide configured memory budgets and live resident usage
// across RocksDB storage caches, query execution buckets, and transaction write
// buffers.
struct DatabaseMemorySnapshot {
  uint64_t total_memory_budget_bytes = 0;
  uint64_t max_query_memory_bytes = 0;
  uint64_t oltp_shield_bytes = 0;
  uint64_t block_cache_capacity_bytes = 0;
  uint64_t block_cache_min_bytes = 0;
  uint64_t block_cache_max_bytes = 0;
  uint64_t rocksdb_write_buffer_capacity_bytes = 0;

  uint64_t olap_spillable_bytes = 0;
  uint64_t oltp_shielded_bytes = 0;
  uint64_t non_spillable_bytes = 0;
  uint64_t txn_write_bytes = 0;
  uint64_t query_peak_bytes = 0;
  uint32_t active_spillable_groups = 0;

  uint64_t block_cache_usage_bytes = 0;
  uint64_t rocksdb_write_buffer_usage_bytes = 0;
};

// Lock-free instance-wide atomic counters tracking live and cumulative `COPY`
// operations (backing `pg_catalog.rocksql_copy_stats`).
struct CopyStatsCounters {
  std::atomic<int64_t> active_copy_sessions{0};
  std::atomic<uint64_t> total_copy_in{0};
  std::atomic<uint64_t> total_copy_out{0};
  std::atomic<uint64_t> total_rows_imported{0};
  std::atomic<uint64_t> total_rows_exported{0};
  std::atomic<uint64_t> total_rows_skipped{0};
  std::atomic<uint64_t> total_bytes_in{0};
  std::atomic<uint64_t> total_bytes_out{0};
};

class Database final : public EngineTelemetryProvider {
 public:
  ~Database() override;

  Database(const Database&) = delete;
  Database& operator=(const Database&) = delete;
  Database(Database&&) = delete;
  Database& operator=(Database&&) = delete;

  // Opens (or initializes) a RockSQL database at `config.data_dir`, recovering
  // `TxnManager`'s `global_ts_` and loading `Catalog` from `cf_meta`.
  [[nodiscard]] static Result<std::unique_ptr<Database>> Open(
      const DbConfig& config);

  // Creates an independent SQL execution session bound to this database.
  // `conn_id` tags all structured logs emitted by the session (0 allocates a
  // unique embedded PID >= 1,000,000; `backend_pid` for PostgreSQL wire
  // connections). Safe to call concurrently from multiple threads.
  [[nodiscard]] std::unique_ptr<Session> CreateSession(uint32_t conn_id = 0);
  [[nodiscard]] std::unique_ptr<Session> CreateSession(SessionInitInfo init);

  // Executes a synchronous explicit MVCC garbage-collection sweep (reclaiming
  // eligible deferred drops, advancing `full_history_ts_low`, and running
  // non-exclusive `CompactData`) up to `txn_manager_->OldestActiveReadTs()`.
  // Serialized with the background GC worker via `resource_scheduler_`.
  [[nodiscard]] Result<GcStats> RunVacuum();

  // Executes one synchronous background-mode GC pass (reclaiming eligible
  // deferred drops, advancing `full_history_ts_low` via
  // `MvccGc::AdvanceWatermark`, and invoking targeted `CompactKeyRanges` ONLY
  // when deferred-drop ranges were reclaimed — never calling `CompactData`).
  // Serialized with the background GC worker via `resource_scheduler_`.
  [[nodiscard]] Result<GcStats> RunGcNow();

  // Executes one synchronous `AUTO-ANALYZE` pass across all tables whose
  // committed modifications since their last `ANALYZE` satisfy the configured
  // threshold/scale factor. Uses `NOWAIT SHARE` MDL so user DDL is never
  // blocked. Serialized with the background auto-analyze thread via
  // `resource_scheduler_`.
  [[nodiscard]] Result<AutoAnalyzeStats> RunAutoAnalyzeOnce();

  // Installs a custom UTC clock for `PartitionLifecycleManager` (used by
  // deterministic lookahead & TTL retention tests; `nullptr` restores real
  // UTC wall-clock time). Thread-safe.
  void SetPartitionClockForTest(PartitionClockFn fn);

  // Installs a custom UTC Unix-microsecond clock for `KvStore` and RocksDB's
  // `KvTtlCompactionFilter` (`nullptr` restores real `system_clock`).
  void SetKvClockForTest(std::function<int64_t()> fn);

  // Executes one synchronous 3-phase partition lifecycle maintenance pass
  // (temporal lookahead pre-creation + TTL retention reclamation + Stage 2B
  // tiering slot), serialized with the background `PartitionLifecycleWorker`
  // via `resource_scheduler_`.
  [[nodiscard]] Result<PartitionMaintenanceStats> RunPartitionMaintenanceNow();

  // Executes one synchronous `APPEND_ONLY` staging-flush & compaction pass,
  // serialized with the background `append_only_maint_thread_` via
  // `resource_scheduler_`.
  [[nodiscard]] Result<AppendOnlyMaintenanceStats>
  RunAppendOnlyMaintenanceNow(bool force_flush = false,
                              bool force_compact = false);

  // Executes one synchronous Continuous Aggregate background refresh sweep
  // serialized with `cagg_refresh_thread_` via `resource_scheduler_`.
  [[nodiscard]] Result<CaggRefreshStats> RunCaggRefreshNow(
      bool ignore_interval = true);

  // Executes targeted `VACUUM [schema.]table;` (cascading partitioned parents
  // to their concrete children, flushing/compacting `APPEND_ONLY` and cold
  // `TIERED` partitions, and advancing MVCC GC).
  [[nodiscard]] Result<GcStats> RunVacuumTable(
      std::string_view schema_name, std::string_view table_name,
      std::span<const std::string> search_path,
      SessionActivity* activity = nullptr, uint64_t lock_timeout_ms = 0,
      uint32_t session_pid = 0);

  [[nodiscard]] RocksEngine* engine() const noexcept { return engine_.get(); }
  [[nodiscard]] KvStore* kv() const noexcept { return kv_store_.get(); }
  [[nodiscard]] KvStoreProvider* kv_provider() const noexcept {
    return kv_provider_.get();
  }
  [[nodiscard]] StorageAccess* storage_access() const noexcept;
  [[nodiscard]] TxnManager* txn_manager() const noexcept {
    return txn_manager_.get();
  }
  [[nodiscard]] ChangeStream* change_stream() const noexcept;
  [[nodiscard]] SessionRegistry* session_registry() const noexcept {
    return session_registry_.get();
  }
  [[nodiscard]] NotificationBroker* notification_broker() const noexcept {
    return notify_broker_.get();
  }
  [[nodiscard]] Catalog* catalog() const noexcept { return catalog_.get(); }
  [[nodiscard]] SidecarCoordinator* sidecar_coordinator() const noexcept {
    return sidecars_.get();
  }
  [[nodiscard]] PartitionLifecycleManager* partition_lifecycle_manager()
      const noexcept {
    return partition_lifecycle_.get();
  }
  [[nodiscard]] TieredStorageManager* tiered_storage() const noexcept {
    return tiered_storage_.get();
  }
  [[nodiscard]] AppendOnlyStorageManager* append_only_storage() const noexcept {
    return append_only_storage_.get();
  }
  [[nodiscard]] ContinuousAggManager* continuous_agg_manager() const noexcept {
    return continuous_agg_manager_.get();
  }
  [[nodiscard]] ColumnarManager* columnar_manager() const noexcept;
  [[nodiscard]] VectorIndexManager* vector_index_manager() const noexcept;
  [[nodiscard]] TextIndexManager* text_index_manager() const noexcept;
  [[nodiscard]] GraphIndexManager* graph_index_manager() const noexcept;
  [[nodiscard]] SpatialIndexManager* spatial_index_manager() const noexcept;
  [[nodiscard]] Status FlushColumnarReplicas();
  [[nodiscard]] Status FlushVectorIndexes();
  [[nodiscard]] Status FlushTextIndexes();
  [[nodiscard]] Status FlushGraphIndexes();
  [[nodiscard]] Status FlushSpatialIndexes();
  [[nodiscard]] RootMemoryPool* memory_pool() const noexcept {
    return memory_pool_.get();
  }
  [[nodiscard]] SpillEngine* spill_engine() const noexcept {
    return spill_engine_.get();
  }
  [[nodiscard]] ResourceScheduler* resource_scheduler() const noexcept {
    return resource_scheduler_.get();
  }
  [[nodiscard]] CooperativeScheduler* scheduler() const noexcept;
  [[nodiscard]] const std::string& spill_dir() const noexcept {
    return spill_dir_;
  }
  [[nodiscard]] const DbConfig& config() const noexcept { return config_; }

  // Captures a consistent, lock-free snapshot of configured memory ceilings
  // and live resident bytes across `RootMemoryPool`, `TxnWriteBuffer`, and
  // RocksDB's `BlockCache` + `WriteBufferManager`.
  [[nodiscard]] DatabaseMemorySnapshot GetMemorySnapshot() const noexcept;

  // Emits a single-line `OPS INFO health_summary` snapshot aggregating active
  // connections, memory, RocksDB compaction/L0 pressure, MVCC GC lag, spill
  // usage, scheduler queue depth, columnar replica lag, and dropped async logs.
  // When `force == false` (periodic background timer), skips silently if the
  // instance had zero activity delta and zero backlog since the previous tick.
  // Returns `true` iff a `health_summary` event was emitted.
  bool EmitHealthSummaryNow(bool force = false);

  // `EngineTelemetryProvider` implementation backing live
  // `pg_catalog.rocksql_{memory_pools,storage_stats,spill_stats,scheduler_stats}`
  // views.
  [[nodiscard]] std::vector<MemoryPoolSnapshotRow> SnapshotMemoryPools()
      const override;
  [[nodiscard]] StorageStatsSnapshot SnapshotStorageStats() const override;
  [[nodiscard]] SpillStatsSnapshot SnapshotSpillStats() const override;
  [[nodiscard]] SchedulerStatsSnapshot SnapshotSchedulerStats() const override;
  [[nodiscard]] std::vector<ColumnarReplicaTelemetryRow>
  GetColumnarReplicaStats() const override;
  [[nodiscard]] std::vector<ColumnarTableTelemetryRow> GetColumnarTableStats()
      const override;
  [[nodiscard]] std::vector<PaxEncodingTelemetryRow> GetPaxEncodingStats()
      const override;
  [[nodiscard]] std::vector<ContinuousAggTelemetryRow> GetContinuousAggStats()
      const override;
  [[nodiscard]] KvTelemetrySnapshot SnapshotKvStats() const override;

  // Live runtime tiered cold-partition `S_patch` re-compaction thresholds
  // (initialized from `DbConfig`, updated dynamically on `SET rocksql.tiered_*`).
  [[nodiscard]] uint64_t tiered_patch_compact_rows() const noexcept {
    return tiered_patch_compact_rows_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] uint64_t tiered_patch_compact_bytes() const noexcept {
    return tiered_patch_compact_bytes_.load(std::memory_order_relaxed);
  }
  void SetTieredPatchCompactRows(uint64_t rows) noexcept {
    tiered_patch_compact_rows_.store(rows, std::memory_order_relaxed);
  }
  void SetTieredPatchCompactBytes(uint64_t bytes) noexcept {
    tiered_patch_compact_bytes_.store(bytes, std::memory_order_relaxed);
  }
  void SetTieredPatchCompactThresholds(uint64_t rows, uint64_t bytes) noexcept {
    tiered_patch_compact_rows_.store(rows, std::memory_order_relaxed);
    tiered_patch_compact_bytes_.store(bytes, std::memory_order_relaxed);
  }

  // Live runtime Stage 2C `APPEND_ONLY` (`USING pax`) staging-flush and
  // compaction thresholds (initialized from `DbConfig`, updated dynamically via
  // `SET rocksql.pax_*`).
  [[nodiscard]] uint64_t pax_staging_flush_rows() const noexcept {
    return pax_staging_flush_rows_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] uint64_t pax_staging_flush_bytes() const noexcept {
    return pax_staging_flush_bytes_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] uint64_t pax_staging_flush_interval_ms() const noexcept {
    return pax_staging_flush_interval_ms_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] uint64_t pax_compaction_min_segments() const noexcept {
    return pax_compaction_min_segments_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] bool pax_enable_ts_codecs() const noexcept {
    return pax_enable_ts_codecs_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] int64_t cagg_refresh_interval_ms() const noexcept {
    return cagg_refresh_interval_ms_.load(std::memory_order_relaxed);
  }
  void SetPaxStagingFlushRows(uint64_t rows) noexcept {
    pax_staging_flush_rows_.store(rows, std::memory_order_relaxed);
  }
  void SetPaxStagingFlushBytes(uint64_t bytes) noexcept {
    pax_staging_flush_bytes_.store(bytes, std::memory_order_relaxed);
  }
  void SetPaxStagingFlushIntervalMs(uint64_t ms) noexcept {
    pax_staging_flush_interval_ms_.store(ms, std::memory_order_relaxed);
  }
  void SetPaxCompactionMinSegments(uint64_t min_segs) noexcept {
    pax_compaction_min_segments_.store(min_segs, std::memory_order_relaxed);
  }
  void SetPaxEnableTsCodecs(bool enabled) noexcept;
  void SetCaggRefreshIntervalMs(int64_t interval_ms);
  [[nodiscard]] std::vector<VectorIndexTelemetryRow> GetVectorIndexStats()
      const override;
  [[nodiscard]] std::vector<TextIndexTelemetryRow> GetTextIndexStats()
      const override;
  [[nodiscard]] std::vector<GraphIndexTelemetryRow> GetGraphIndexStats()
      const override;
  [[nodiscard]] std::vector<SpatialIndexTelemetryRow> GetSpatialIndexStats()
      const override;
  [[nodiscard]] NotifyStatsSnapshot GetNotifyStats() const override;
  [[nodiscard]] CopyStatsSnapshot GetCopyStats() const override;
  [[nodiscard]] CopyStatsCounters* copy_stats() noexcept {
    return &copy_stats_;
  }

 private:
  Database(DbConfig config, std::string spill_dir,
           uint64_t block_cache_min_bytes, uint64_t block_cache_max_bytes,
           std::unique_ptr<RocksEngine> engine,
           std::unique_ptr<RootMemoryPool> memory_pool,
           std::unique_ptr<SpillEngine> spill_engine,
           std::unique_ptr<TxnManager> txn_manager,
           std::unique_ptr<SessionRegistry> session_registry,
           std::unique_ptr<NotificationBroker> notify_broker,
           std::unique_ptr<Catalog> catalog,
           std::unique_ptr<SidecarCoordinator> sidecars,
           std::unique_ptr<ResourceScheduler> resource_scheduler) noexcept;

  // Must be invoked strictly under `resource_scheduler_->RunGcSerialized` (or
  // from `ResourceScheduler::GcLoop` which holds the same serialization lock).
  [[nodiscard]] Result<GcStats> RunVacuumBody(std::string_view trigger);

  // Must be invoked strictly under
  // `resource_scheduler_->RunAutoAnalyzeSerialized` (or from
  // `ResourceScheduler::AutoAnalyzeLoop`).
  [[nodiscard]] Result<AutoAnalyzeStats> RunAutoAnalyzeBody(
      std::string_view trigger);

  DbConfig config_;
  std::atomic<uint64_t> tiered_patch_compact_rows_{
      kDefaultTieredPatchCompactRows};
  std::atomic<uint64_t> tiered_patch_compact_bytes_{
      kDefaultTieredPatchCompactBytes};
  std::atomic<uint64_t> pax_staging_flush_rows_{kDefaultPaxStagingFlushRows};
  std::atomic<uint64_t> pax_staging_flush_bytes_{kDefaultPaxStagingFlushBytes};
  std::atomic<uint64_t> pax_staging_flush_interval_ms_{
      kDefaultPaxStagingFlushIntervalMs};
  std::atomic<uint64_t> pax_compaction_min_segments_{
      kDefaultPaxCompactionMinSegments};
  std::atomic<bool> pax_enable_ts_codecs_{kDefaultPaxEnableTsCodecs};
  std::atomic<int64_t> cagg_refresh_interval_ms_{0};
  std::string spill_dir_;
  uint64_t block_cache_min_bytes_ = 0;
  uint64_t block_cache_max_bytes_ = 0;

  // Declaration order ensures `memory_pool_` and `spill_engine_` outlive all
  // session/operator trackers and spill streams, `catalog_` is destroyed before
  // `session_registry_`, both `catalog_` and `txn_manager_` are destroyed
  // before `engine_`, and `resource_scheduler_` is declared LAST so its worker
  // and maintenance threads stop before any storage/txn/catalog object
  // destructs.
  std::unique_ptr<RocksEngine> engine_;
  std::unique_ptr<KvStore> kv_store_;
  std::unique_ptr<KvStoreProvider> kv_provider_;
  std::unique_ptr<RootMemoryPool> memory_pool_;
  std::unique_ptr<SpillEngine> spill_engine_;
  std::unique_ptr<TxnManager> txn_manager_;
  std::unique_ptr<SessionRegistry> session_registry_;
  std::unique_ptr<NotificationBroker> notify_broker_;
  std::unique_ptr<Catalog> catalog_;
  std::unique_ptr<SidecarCoordinator> sidecars_;
  std::unique_ptr<PartitionLifecycleManager> partition_lifecycle_;
  std::unique_ptr<TieredStorageManager> tiered_storage_;
  std::unique_ptr<AppendOnlyStorageManager> append_only_storage_;
  std::unique_ptr<ContinuousAggManager> continuous_agg_manager_;

  // High-water marks observed on the most recent successful GC sweep (guarded
  // by `resource_scheduler_`'s GC serialization mutex). Used by background GC
  // ticks to skip idle passes with zero RocksDB I/O when neither commits
  // (`global_ts_`), active-reader snapshots (`OldestActiveReadTs()`), nor DDL
  // `DeleteRange` operations have advanced since the last sweep.
  uint64_t last_gc_global_ts_ = 0;
  uint64_t last_gc_safe_ts_ = 0;
  uint64_t last_gc_ddl_gen_ = 0;

  // Previous health-summary watermark state (guarded by `health_mu_`) enabling
  // active-only periodic `health_summary` heartbeats that stay silent when idle
  // and healthy.
  struct HealthSampleState {
    uint64_t current_ts = 0;
    uint64_t spilled_bytes_raw = 0;
    uint64_t dropped_logs = 0;
    uint64_t cooperative_yields = 0;
    uint64_t rejected_submissions = 0;
  };
  mutable std::mutex health_mu_;
  HealthSampleState last_health_state_;

  CopyStatsCounters copy_stats_;

  std::unique_ptr<ResourceScheduler> resource_scheduler_;
};

}  // namespace rocksql
