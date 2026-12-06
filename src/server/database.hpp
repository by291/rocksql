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
//   intra-query `ParallelExecutor` and periodic background GC / `AUTO-ANALYZE`
//   threads that access `catalog_`, `txn_manager_`, and `engine_`, so
//   `resource_scheduler_` MUST be declared LAST and `~Database()` MUST call
//   `resource_scheduler_->Stop()` strictly BEFORE any owned subsystem tears
//   down.
// =============================================================================

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

#include "common/config.hpp"
#include "common/io/temp_block_manager.hpp"
#include "common/session_activity.hpp"
#include "common/status.hpp"
#include "txn/mvcc_gc.hpp"

namespace rocksql {

class Catalog;
class MemoryManager;
class OlapAdmissionGate;
class ParallelExecutor;
class ResourceScheduler;
class RocksEngine;
class StorageAccess;
class Session;
class TxnManager;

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
// buffers (Phase 6.3 H7.5).
struct DatabaseMemorySnapshot {
  uint64_t total_memory_budget_bytes = 0;
  uint64_t max_query_memory_bytes = 0;
  uint64_t oltp_shield_bytes = 0;
  uint64_t block_cache_capacity_bytes = 0;
  uint64_t rocksdb_write_buffer_capacity_bytes = 0;

  uint64_t olap_spillable_bytes = 0;
  uint64_t oltp_shielded_bytes = 0;
  uint64_t non_spillable_bytes = 0;
  uint64_t txn_write_bytes = 0;
  uint64_t query_peak_bytes = 0;
  uint32_t active_spillable_trackers = 0;

  uint64_t block_cache_usage_bytes = 0;
  uint64_t rocksdb_write_buffer_usage_bytes = 0;
};

class Database {
 public:
  ~Database();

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

  // Executes a synchronous MVCC garbage-collection sweep up to the oldest
  // active transaction snapshot (`txn_manager_->OldestActiveReadTs()`).
  // Serialized with the background GC worker via `resource_scheduler_`.
  [[nodiscard]] Result<GcStats> RunVacuum();

  // Executes one synchronous `AUTO-ANALYZE` pass across all tables whose
  // committed modifications since their last `ANALYZE` satisfy the configured
  // threshold/scale factor. Uses `NOWAIT SHARE` MDL so user DDL is never
  // blocked. Serialized with the background auto-analyze thread via
  // `resource_scheduler_`.
  [[nodiscard]] Result<AutoAnalyzeStats> RunAutoAnalyzeOnce();

  [[nodiscard]] RocksEngine* engine() const noexcept { return engine_.get(); }
  [[nodiscard]] StorageAccess* storage_access() const noexcept;
  [[nodiscard]] TxnManager* txn_manager() const noexcept {
    return txn_manager_.get();
  }
  [[nodiscard]] SessionRegistry* session_registry() const noexcept {
    return session_registry_.get();
  }
  [[nodiscard]] Catalog* catalog() const noexcept { return catalog_.get(); }
  [[nodiscard]] MemoryManager* memory_manager() const noexcept {
    return memory_manager_.get();
  }
  [[nodiscard]] TempBlockManager* temp_block_manager() const noexcept {
    return temp_block_manager_.get();
  }
  [[nodiscard]] ResourceScheduler* resource_scheduler() const noexcept {
    return resource_scheduler_.get();
  }
  [[nodiscard]] ParallelExecutor* parallel_executor() const noexcept;
  [[nodiscard]] OlapAdmissionGate* olap_gate() const noexcept;
  [[nodiscard]] const std::string& spill_dir() const noexcept {
    return spill_dir_;
  }
  [[nodiscard]] const DbConfig& config() const noexcept { return config_; }

  // Captures a consistent, lock-free snapshot of configured memory ceilings
  // and live resident bytes across `MemoryManager`, `TxnWriteBuffer`, and
  // RocksDB's `BlockCache` + `WriteBufferManager`.
  [[nodiscard]] DatabaseMemorySnapshot GetMemorySnapshot() const noexcept;

 private:
  Database(DbConfig config, std::string spill_dir,
           std::unique_ptr<RocksEngine> engine,
           std::unique_ptr<MemoryManager> memory_manager,
           std::unique_ptr<TempBlockManager> temp_block_manager,
           std::unique_ptr<TxnManager> txn_manager,
           std::unique_ptr<SessionRegistry> session_registry,
           std::unique_ptr<Catalog> catalog,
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
  std::string spill_dir_;

  // Declaration order ensures `memory_manager_` outlives all session/operator
  // trackers, `catalog_` is destroyed before `session_registry_`, both
  // `catalog_` and `txn_manager_` are destroyed before `engine_`, and
  // `resource_scheduler_` is declared LAST so its worker and maintenance
  // threads stop before any storage/txn/catalog object destructs.
  std::unique_ptr<RocksEngine> engine_;
  std::unique_ptr<MemoryManager> memory_manager_;
  std::unique_ptr<TempBlockManager> temp_block_manager_;
  std::unique_ptr<TxnManager> txn_manager_;
  std::unique_ptr<SessionRegistry> session_registry_;
  std::unique_ptr<Catalog> catalog_;

  // High-water marks observed on the most recent successful GC sweep (guarded
  // by `resource_scheduler_`'s GC serialization mutex). Used by background GC
  // ticks to skip idle passes with zero RocksDB I/O when neither commits
  // (`global_ts_`), active-reader snapshots (`OldestActiveReadTs()`), nor DDL
  // `DeleteRange` operations have advanced since the last sweep.
  uint64_t last_gc_global_ts_ = 0;
  uint64_t last_gc_safe_ts_ = 0;
  uint64_t last_gc_ddl_gen_ = 0;

  std::unique_ptr<ResourceScheduler> resource_scheduler_;
};

}  // namespace rocksql
