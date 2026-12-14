// =============================================================================
// server/database.cpp — Embedded RockSQL Database Lifecycle & Session Factory
// =============================================================================

#include "server/database.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <utility>

#include "catalog/catalog.hpp"
#include "columnar/columnar_manager.hpp"
#include "common/obs/flight_recorder.hpp"
#include "common/obs/logging.hpp"
#include "execution/expression_executor.hpp"
#include "execution/stats/stats_analyzer.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/spill_engine.hpp"
#include "server/concurrency_policy.hpp"
#include "server/resource_scheduler.hpp"
#include "server/session.hpp"
#include "storage/rocks_engine.hpp"
#include "text_index/text_index_manager.hpp"
#include "txn/change_stream.hpp"
#include "txn/lock_manager.hpp"
#include "txn/txn_manager.hpp"
#include "vector_index/vector_index_manager.hpp"

namespace rocksql {

Database::Database(
    DbConfig config, std::string spill_dir, uint64_t block_cache_min_bytes,
    uint64_t block_cache_max_bytes, std::unique_ptr<RocksEngine> engine,
    std::unique_ptr<RootMemoryPool> memory_pool,
    std::unique_ptr<SpillEngine> spill_engine,
    std::unique_ptr<TxnManager> txn_manager,
    std::unique_ptr<SessionRegistry> session_registry,
    std::unique_ptr<NotificationBroker> notify_broker,
    std::unique_ptr<Catalog> catalog,
    std::unique_ptr<ColumnarManager> columnar_manager,
    std::unique_ptr<VectorIndexManager> vector_index_manager,
    std::unique_ptr<TextIndexManager> text_index_manager,
    std::unique_ptr<ResourceScheduler> resource_scheduler) noexcept
    : config_(std::move(config)),
      spill_dir_(std::move(spill_dir)),
      block_cache_min_bytes_(block_cache_min_bytes),
      block_cache_max_bytes_(block_cache_max_bytes),
      engine_(std::move(engine)),
      memory_pool_(std::move(memory_pool)),
      spill_engine_(std::move(spill_engine)),
      txn_manager_(std::move(txn_manager)),
      session_registry_(std::move(session_registry)),
      notify_broker_(std::move(notify_broker)),
      catalog_(std::move(catalog)),
      columnar_manager_(std::move(columnar_manager)),
      vector_index_manager_(std::move(vector_index_manager)),
      text_index_manager_(std::move(text_index_manager)),
      resource_scheduler_(std::move(resource_scheduler)) {}

StorageAccess* Database::storage_access() const noexcept {
  return engine_.get();
}

ChangeStream* Database::change_stream() const noexcept {
  return (txn_manager_ != nullptr) ? txn_manager_->change_stream() : nullptr;
}

CooperativeScheduler* Database::scheduler() const noexcept {
  return (resource_scheduler_ != nullptr) ? resource_scheduler_->scheduler()
                                          : nullptr;
}

Database::~Database() {
  const auto t0 = std::chrono::steady_clock::now();

  // 1. Explicitly stop the cooperative scheduler and join background
  //    maintenance workers BEFORE detaching callbacks or tearing down owned
  //    subsystems.
  if (resource_scheduler_ != nullptr) {
    resource_scheduler_->Stop();
  }
  const auto t1 = std::chrono::steady_clock::now();

  // 2. Detach all cross-subsystem callbacks before flushing and stopping
  //    `columnar_manager_` and `change_stream`.
  if (txn_manager_ != nullptr) {
    txn_manager_->SetPostCommitMutationCallback(nullptr);
    txn_manager_->SetPostCommitColumnarDdlCallback(nullptr);
    txn_manager_->SetPostCommitVectorDdlCallback(nullptr);
    txn_manager_->SetPostCommitTextDdlCallback(nullptr);
    txn_manager_->SetPostAbortCallback(nullptr);
  }
  if (catalog_ != nullptr) {
    LogIfError(LogComp::GOVERNANCE, LogLevel::WARN,
               "shutdown_flush_mutation_counters_failed",
               catalog_->FlushDirtyMutationCounters());
    catalog_->SetColumnarDropCallback(nullptr);
    catalog_->SetVectorIndexDropCallback(nullptr);
    catalog_->SetTextIndexDropCallback(nullptr);
    catalog_->SetOldestActiveReadTsCallback(nullptr);
    catalog_->SetTelemetryProvider(nullptr);
  }
  const auto t2 = std::chrono::steady_clock::now();

  // 3. Durably flush buffered columnar & vector deltas and unsubscribe all live
  //    sidecars strictly BEFORE closing `ChangeStream` and tearing down
  //    `memory_pool_` / `engine_`.
  if (columnar_manager_ != nullptr) {
    LogIfError(LogComp::COLUMNAR, LogLevel::WARN,
               "shutdown_flush_columnar_replicas_failed",
               columnar_manager_->FlushAllReplicas());
    columnar_manager_->Stop();
  }
  if (vector_index_manager_ != nullptr) {
    LogIfError(LogComp::OPS, LogLevel::WARN,
               "shutdown_flush_vector_indexes_failed",
               vector_index_manager_->FlushAllIndexes());
    vector_index_manager_->Stop();
  }
  if (text_index_manager_ != nullptr) {
    LogIfError(LogComp::OPS, LogLevel::WARN,
               "shutdown_flush_text_indexes_failed",
               text_index_manager_->FlushAllIndexes());
    text_index_manager_->Stop();
  }
  const auto t3 = std::chrono::steady_clock::now();

  // 4. Close `ChangeStream` cleanly and clear the elastic BlockCache hook.
  //    C++ member destruction then tears down `columnar_manager_`, `catalog_`,
  //    `txn_manager_`, and finally `engine_` in strict dependency order.
  if (txn_manager_ != nullptr) {
    if (ChangeStream* cs = txn_manager_->change_stream(); cs != nullptr) {
      cs->Close();
    }
  }
  if (memory_pool_ != nullptr) {
    memory_pool_->ClearElasticCacheHook();
  }

  const auto t4 = std::chrono::steady_clock::now();
  const auto ms = [](auto a, auto b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };
  RecordFlightEvent(LogComp::OPS, FlightEvent::DB_CLOSE,
                    static_cast<int64_t>(ms(t0, t4)));
  RSQL_LOG(OPS, INFO, "database_closed", KV("data_dir", config_.data_dir),
           KV("scheduler_ms", LogFixed2{ms(t0, t1)}),
           KV("catalog_flush_ms", LogFixed2{ms(t1, t2)}),
           KV("columnar_flush_ms", LogFixed2{ms(t2, t3)}),
           KV("total_ms", LogFixed2{ms(t0, t4)}));
}

Result<std::unique_ptr<Database>> Database::Open(const DbConfig& config) {
  // Ensure the optimizer constant-folding evaluator callback is installed once
  // before any query runs (`FunctionRegistry::Instance()` self-initializes).
  execution::EnsureConstEvalRegistered();

  const auto t0 = std::chrono::steady_clock::now();

  // Normalize query memory governance knobs so embedded C++ callers cannot
  // violate `work_mem` GUC invariants (`[64 KiB, 1 GiB]`, default `4 MiB`) or
  // exceed the 64 GiB global query memory ceiling.
  DbConfig normalized = config;
  if (normalized.work_mem_bytes == 0) {
    normalized.work_mem_bytes = kDefaultWorkMemBytes;
  } else {
    normalized.work_mem_bytes = std::clamp(normalized.work_mem_bytes,
                                           kMinWorkMemBytes, kMaxWorkMemBytes);
  }
  normalized.max_query_memory_bytes =
      std::min(normalized.max_query_memory_bytes, kMaxQueryMemoryBytes);
  normalized.max_parallel_workers_per_gather = std::min(
      normalized.max_parallel_workers_per_gather, kMaxParallelWorkersPerGather);
  normalized.temp_file_limit_bytes =
      std::min(normalized.temp_file_limit_bytes, kMaxTempFileLimitBytes);
  normalized.spill_io_limit_bytes_per_sec = std::min(
      normalized.spill_io_limit_bytes_per_sec, kMaxSpillIoLimitBytesPerSec);

  // Normalize `AUTO-ANALYZE` knobs to safe bounded ranges.
  constexpr uint64_t kMaxAutoAnalyzeIntervalMs = 3600000;
  constexpr uint64_t kMaxAutoAnalyzeThreshold = 100000000;
  normalized.auto_analyze_interval_ms =
      std::min(normalized.auto_analyze_interval_ms, kMaxAutoAnalyzeIntervalMs);
  normalized.auto_analyze_threshold = std::clamp<uint64_t>(
      normalized.auto_analyze_threshold, 1, kMaxAutoAnalyzeThreshold);
  if (!std::isfinite(normalized.auto_analyze_scale_factor) ||
      normalized.auto_analyze_scale_factor < 0.0) {
    normalized.auto_analyze_scale_factor = 0.0;
  } else if (normalized.auto_analyze_scale_factor > 10.0) {
    normalized.auto_analyze_scale_factor = 10.0;
  }

  // Normalize HTAP RocksDB cache, write-buffer, unified total memory budget,
  // elastic BlockCache bounds, background job, and OLAP concurrency knobs
  // strictly BEFORE opening `RocksEngine` or `RootMemoryPool`.
  //
  // Unified Budget Partitioning (`total_memory_budget_bytes > 0`, clamped
  // `[32 MiB, 144 GiB]`):
  //   - 10% static headroom (RocksDB table readers, L0 filter/index pins, OS)
  //   - 15% RocksDB `WriteBufferManager` (`clamp(15% B, 4 MiB, 16 GiB)`)
  //   - 75% shared elastic pool:
  //       * `min_oltp_block_cache = clamp(25% B, 1 MiB, 64 GiB)`
  //       * `max_block_cache = clamp(50% B, min_oltp_block_cache, 64 GiB)`
  //       * `max_query_memory = clamp(50% B, 4 MiB, 64 GiB)`
  uint64_t block_cache_min_bytes = 0;
  uint64_t block_cache_max_bytes = 0;
  uint64_t elastic_shared_budget = 0;
  bool enable_elastic_cache = false;

  if (normalized.total_memory_budget_bytes > 0) {
    const uint64_t total =
        std::clamp(normalized.total_memory_budget_bytes,
                   kMinTotalMemoryBudgetBytes, kMaxTotalMemoryBudgetBytes);
    normalized.total_memory_budget_bytes = total;

    const uint64_t usable_budget = (total * 90u) / 100u;
    const bool block_cache_explicit =
        normalized.block_cache_bytes_explicit ||
        (normalized.block_cache_bytes != kDefaultBlockCacheBytes &&
         normalized.block_cache_bytes != 0);
    const bool wbm_explicit = normalized.rocksdb_write_buffer_bytes_explicit ||
                              (normalized.rocksdb_write_buffer_bytes !=
                                   kDefaultRocksDbWriteBufferBytes &&
                               normalized.rocksdb_write_buffer_bytes != 0);

    if (!wbm_explicit) {
      normalized.rocksdb_write_buffer_bytes = std::clamp<uint64_t>(
          (total * 15u) / 100u, kMinRocksDbWriteBufferBytes,
          kMaxRocksDbWriteBufferBytes);
    } else {
      normalized.rocksdb_write_buffer_bytes =
          std::clamp(normalized.rocksdb_write_buffer_bytes,
                     kMinRocksDbWriteBufferBytes, kMaxRocksDbWriteBufferBytes);
    }

    if (block_cache_explicit) {
      normalized.block_cache_bytes =
          std::clamp(normalized.block_cache_bytes, kMinBlockCacheBytes,
                     kMaxBlockCacheBytes);
      block_cache_min_bytes = normalized.block_cache_bytes;
      block_cache_max_bytes = normalized.block_cache_bytes;

      const uint64_t storage_sum =
          normalized.block_cache_bytes + normalized.rocksdb_write_buffer_bytes;
      if (storage_sum >= usable_budget) {
        return Status::Errorf(
            SqlState::INVALID_PARAMETER_VALUE,
            "block_cache_bytes ({}) + rocksdb_write_buffer_bytes ({}) must be "
            "smaller than 90% usable portion ({}) of "
            "total_memory_budget_bytes ({})",
            normalized.block_cache_bytes, normalized.rocksdb_write_buffer_bytes,
            usable_budget, total);
      }

      const uint64_t remaining_for_queries = usable_budget - storage_sum;
      if (normalized.max_query_memory_bytes == 0) {
        if (remaining_for_queries < kMinQueryMemoryBytes) {
          return Status::Errorf(
              SqlState::INVALID_PARAMETER_VALUE,
              "block_cache_bytes ({}) + rocksdb_write_buffer_bytes ({}) "
              "leaves less than 4 MiB for max_query_memory_bytes within 90% "
              "usable budget ({}) of total_memory_budget_bytes ({})",
              normalized.block_cache_bytes,
              normalized.rocksdb_write_buffer_bytes, usable_budget, total);
        }
        normalized.max_query_memory_bytes = std::clamp(
            remaining_for_queries, kMinQueryMemoryBytes, kMaxQueryMemoryBytes);
      } else if (normalized.max_query_memory_bytes > remaining_for_queries) {
        return Status::Errorf(
            SqlState::INVALID_PARAMETER_VALUE,
            "block_cache_bytes ({}) + rocksdb_write_buffer_bytes ({}) + "
            "max_query_memory_bytes ({}) exceeds 90% usable budget ({}) of "
            "total_memory_budget_bytes ({})",
            normalized.block_cache_bytes, normalized.rocksdb_write_buffer_bytes,
            normalized.max_query_memory_bytes, usable_budget, total);
      }
    } else {
      block_cache_min_bytes = std::clamp<uint64_t>(
          (total * 25u) / 100u, kMinBlockCacheBytes, kMaxBlockCacheBytes);
      block_cache_max_bytes = std::clamp<uint64_t>(
          (total * 50u) / 100u, block_cache_min_bytes, kMaxBlockCacheBytes);

      if (normalized.rocksdb_write_buffer_bytes >= usable_budget ||
          block_cache_min_bytes + normalized.rocksdb_write_buffer_bytes >=
              usable_budget) {
        return Status::Errorf(
            SqlState::INVALID_PARAMETER_VALUE,
            "min_oltp_block_cache ({}) + rocksdb_write_buffer_bytes ({}) "
            "exceeds 90% usable budget ({}) of total_memory_budget_bytes ({})",
            block_cache_min_bytes, normalized.rocksdb_write_buffer_bytes,
            usable_budget, total);
      }

      const uint64_t remaining_after_wbm =
          usable_budget - normalized.rocksdb_write_buffer_bytes;
      block_cache_max_bytes = std::clamp<uint64_t>(
          block_cache_max_bytes, block_cache_min_bytes, remaining_after_wbm);

      const uint64_t max_query_headroom =
          remaining_after_wbm - block_cache_min_bytes;
      if (normalized.max_query_memory_bytes == 0) {
        if (max_query_headroom < kMinQueryMemoryBytes) {
          return Status::Errorf(
              SqlState::INVALID_PARAMETER_VALUE,
              "min_oltp_block_cache ({}) + rocksdb_write_buffer_bytes ({}) "
              "leaves less than 4 MiB for max_query_memory_bytes within 90% "
              "usable budget ({}) of total_memory_budget_bytes ({})",
              block_cache_min_bytes, normalized.rocksdb_write_buffer_bytes,
              usable_budget, total);
        }
        const uint64_t default_query = std::clamp<uint64_t>(
            (total * 50u) / 100u, kMinQueryMemoryBytes, kMaxQueryMemoryBytes);
        normalized.max_query_memory_bytes =
            std::min(default_query, max_query_headroom);
      } else if (normalized.max_query_memory_bytes > max_query_headroom) {
        return Status::Errorf(
            SqlState::INVALID_PARAMETER_VALUE,
            "min_oltp_block_cache ({}) + rocksdb_write_buffer_bytes ({}) + "
            "max_query_memory_bytes ({}) exceeds 90% usable budget ({}) of "
            "total_memory_budget_bytes ({})",
            block_cache_min_bytes, normalized.rocksdb_write_buffer_bytes,
            normalized.max_query_memory_bytes, usable_budget, total);
      }

      normalized.block_cache_bytes = block_cache_max_bytes;
      enable_elastic_cache = true;
      elastic_shared_budget =
          std::min(remaining_after_wbm, (total * 75u) / 100u);
    }

    if (!normalized.work_mem_bytes_explicit &&
        normalized.work_mem_bytes == kDefaultWorkMemBytes) {
      constexpr uint64_t kOneMiB = 1024ULL * 1024ULL;
      uint64_t auto_work_mem =
          std::clamp<uint64_t>(normalized.max_query_memory_bytes / 16ULL,
                               kDefaultWorkMemBytes, kMaxAutoWorkMemBytes);
      auto_work_mem = (auto_work_mem / kOneMiB) * kOneMiB;
      auto_work_mem =
          std::min(auto_work_mem, normalized.max_query_memory_bytes);
      normalized.work_mem_bytes =
          std::clamp(auto_work_mem, kMinWorkMemBytes, kMaxWorkMemBytes);
    }
  } else {
    if (normalized.block_cache_bytes == 0) {
      normalized.block_cache_bytes = kDefaultBlockCacheBytes;
    } else {
      normalized.block_cache_bytes =
          std::clamp(normalized.block_cache_bytes, kMinBlockCacheBytes,
                     kMaxBlockCacheBytes);
    }

    if (normalized.rocksdb_write_buffer_bytes == 0) {
      normalized.rocksdb_write_buffer_bytes = kDefaultRocksDbWriteBufferBytes;
    } else {
      normalized.rocksdb_write_buffer_bytes =
          std::clamp(normalized.rocksdb_write_buffer_bytes,
                     kMinRocksDbWriteBufferBytes, kMaxRocksDbWriteBufferBytes);
    }

    block_cache_min_bytes = normalized.block_cache_bytes;
    block_cache_max_bytes = normalized.block_cache_bytes;
  }

  normalized.rocksdb_max_background_jobs = std::min(
      normalized.rocksdb_max_background_jobs, kMaxRocksDbBackgroundJobs);
  normalized.rocksdb_rate_limit_bytes_per_sec =
      std::min(normalized.rocksdb_rate_limit_bytes_per_sec,
               kMaxRocksDbRateLimitBytesPerSec);
  normalized.olap_max_cores =
      std::min(normalized.olap_max_cores, kMaxOlapMaxCoresCeiling);

  const RocksEngineOptions rocks_opts{
      .block_cache_bytes = normalized.block_cache_bytes,
      .write_buffer_bytes = normalized.rocksdb_write_buffer_bytes,
      .max_background_jobs = normalized.rocksdb_max_background_jobs,
      .rate_limit_bytes_per_sec = normalized.rocksdb_rate_limit_bytes_per_sec,
  };
  auto engine_res = RocksEngine::Open(normalized.data_dir, rocks_opts);
  if (!engine_res.ok()) {
    return engine_res.status();
  }
  std::unique_ptr<RocksEngine> engine = std::move(engine_res).value();

  // Sweep any leftover `.spill` files left in `<data_dir>/tmp` after an
  // unclean server crash strictly AFTER `RocksEngine::Open` acquires RocksDB's
  // exclusive directory LOCK.
  const std::string spill_dir =
      (std::filesystem::path(normalized.data_dir) / "tmp").string();
  if (auto cleanup_res = CleanupStaleSpillFiles(spill_dir); !cleanup_res.ok()) {
    return cleanup_res.status();
  }

  // Construct `RootMemoryPool` and `SpillEngine` BEFORE `TxnManager` so
  // `TxnWriteBuffer`s bind to `MemoryPoolKind::TXN_WRITE` and `SpillEngine`
  // (matching `Database`'s member destruction order where `txn_manager_`
  // destructs before `spill_engine_` and `memory_pool_`).
  const uint64_t eff_oltp_shield =
      (normalized.max_query_memory_bytes > 0)
          ? std::min<uint64_t>(normalized.max_query_memory_bytes / 4u,
                               RootMemoryPool::kMaxOltpShieldReserveBytes)
          : 0u;
  auto memory_pool = std::make_unique<RootMemoryPool>(
      normalized.max_query_memory_bytes, eff_oltp_shield);
  if (enable_elastic_cache) {
    RocksEngine* raw_engine = engine.get();
    memory_pool->SetElasticCacheHook(ElasticCacheConfig{
        .min_cache_bytes = block_cache_min_bytes,
        .max_cache_bytes = block_cache_max_bytes,
        .shared_budget_bytes = elastic_shared_budget,
        .resize_fn =
            [raw_engine](size_t new_cap) {
              raw_engine->SetBlockCacheCapacity(new_cap);
            },
    });
  }
  auto spill_engine = std::make_unique<SpillEngine>(SpillEngineConfig{
      .spill_dir = spill_dir,
      .max_disk_bytes = normalized.temp_file_limit_bytes,
      .max_write_bytes_per_sec = normalized.spill_io_limit_bytes_per_sec,
  });

  const GroupCommitConfig group_commit_config{
      .delay_us = normalized.group_commit_delay_us,
      .max_batch_size = normalized.group_commit_max_batch_size,
      .max_batch_bytes = normalized.group_commit_max_batch_bytes,
  };
  if (normalized.txn_commit_chunk_bytes == 0) {
    normalized.txn_commit_chunk_bytes = kDefaultTxnCommitChunkBytes;
  } else {
    normalized.txn_commit_chunk_bytes =
        std::clamp(normalized.txn_commit_chunk_bytes, kMinTxnCommitChunkBytes,
                   kMaxTxnCommitChunkBytes);
  }

  normalized.lock_escalation_threshold = std::min(
      normalized.lock_escalation_threshold, kMaxLockEscalationThreshold);

  const TxnBufferConfig txn_buffer_config{
      .spill_bytes = normalized.txn_buffer_spill_bytes,
      .max_write_bytes = normalized.txn_max_write_bytes,
      .commit_chunk_bytes = normalized.txn_commit_chunk_bytes,
      .spill_dir = spill_dir,
  };
  const LockManagerConfig lock_manager_config{
      .row_lock_escalation_threshold =
          static_cast<size_t>(normalized.lock_escalation_threshold),
  };
  auto txn_manager = std::make_unique<TxnManager>(
      engine.get(), normalized.sync_wal, group_commit_config, txn_buffer_config,
      memory_pool.get(), spill_engine.get(), ChangeStreamConfig{},
      lock_manager_config);
  if (!txn_manager->init_status().ok()) {
    return txn_manager->init_status();
  }

  auto catalog_res = Catalog::Load(engine.get(), normalized.sync_wal);
  if (!catalog_res.ok()) {
    return catalog_res.status();
  }
  std::unique_ptr<Catalog> catalog = std::move(catalog_res).value();

  // Wire `SessionRegistry`, `LockManager`, and `SsiManager` into `Catalog`
  // before launching GC or returning `db` so virtual
  // `pg_catalog.pg_stat_activity` and `pg_catalog.pg_locks` scans always
  // resolve live subsystem pointers safely.
  auto session_registry = std::make_unique<SessionRegistry>();
  NotificationBrokerConfig notify_cfg;
  notify_cfg.max_mailbox_messages = normalized.notify_mailbox_max_messages;
  notify_cfg.max_mailbox_bytes = normalized.notify_mailbox_max_bytes;
  auto notify_broker = std::make_unique<NotificationBroker>(notify_cfg);
  catalog->SetSessionRegistry(session_registry.get());
  catalog->SetLockManager(txn_manager->lock_manager());
  catalog->SetSsiManager(txn_manager->ssi_manager());

  // Resolve unified concurrency & maintenance budgets from `normalized` and
  // instantiate `ResourceScheduler` (constructs lazy `CooperativeScheduler`;
  // maintenance threads start strictly AFTER the startup
  // log below so `spdlog` initializes before `pthread_create`).
  const ConcurrencyPolicy concurrency_policy =
      ConcurrencyPolicy::Resolve(normalized);
  auto resource_scheduler =
      std::make_unique<ResourceScheduler>(normalized, concurrency_policy);

  // Instantiate `ColumnarManager`, wire deferred columnar directory drop
  // reclamation and post-commit sync wakeups, and run Zero-WAL startup
  // recovery strictly BEFORE returning `db` or launching background threads.
  if (normalized.vector_index_memory_budget_bytes > 0) {
    memory_pool->SetVectorIndexMemoryBudget(
        normalized.vector_index_memory_budget_bytes);
  }
  if (normalized.text_index_memory_budget_bytes > 0) {
    memory_pool->SetTextIndexMemoryBudget(
        normalized.text_index_memory_budget_bytes);
  }

  auto columnar_manager = std::make_unique<ColumnarManager>(
      engine.get(), txn_manager.get(), catalog.get(), memory_pool.get(),
      resource_scheduler->scheduler());
  ColumnarManager* raw_col_mgr = columnar_manager.get();

  auto vector_index_manager = std::make_unique<VectorIndexManager>(
      engine.get(), txn_manager.get(), catalog.get(), memory_pool.get(),
      resource_scheduler->scheduler());
  VectorIndexManager* raw_vec_mgr = vector_index_manager.get();

  auto text_index_manager = std::make_unique<TextIndexManager>(
      engine.get(), txn_manager.get(), catalog.get(), memory_pool.get(),
      resource_scheduler->scheduler());
  TextIndexManager* raw_text_mgr = text_index_manager.get();

  // Wire post-commit per-table statistics delta tracking and columnar/vector/
  // text sync wakeups into `Catalog` / `TxnManager`.
  Catalog* raw_catalog = catalog.get();
  TxnManager* raw_txn_mgr = txn_manager.get();
  catalog->SetColumnarDropCallback([raw_col_mgr](uint64_t replica_id) {
    raw_col_mgr->ReclaimRetiredReplicaDir(replica_id);
  });
  catalog->SetVectorIndexDropCallback([raw_vec_mgr](uint64_t artifact_id) {
    raw_vec_mgr->ReclaimRetiredArtifactDir(artifact_id);
  });
  catalog->SetTextIndexDropCallback([raw_text_mgr](uint64_t artifact_id) {
    raw_text_mgr->ReclaimRetiredArtifactDir(artifact_id);
  });
  catalog->SetOldestActiveReadTsCallback(
      [raw_txn_mgr](uint64_t exclude_txn_id) -> uint64_t {
        return raw_txn_mgr->OldestActiveReadTsExcluding(exclude_txn_id);
      });
  txn_manager->SetPostCommitMutationCallback(
      [raw_catalog, raw_col_mgr, raw_vec_mgr, raw_text_mgr](
          const std::unordered_map<uint32_t, TableCommitStatsDelta>& deltas) {
        raw_catalog->RecordCommittedTableMutations(deltas);
        raw_col_mgr->WakeSync();
        raw_vec_mgr->WakeSync();
        raw_text_mgr->WakeSync();
      });
  txn_manager->SetPostCommitColumnarDdlCallback(
      [raw_catalog, raw_col_mgr, raw_txn_mgr](
          const std::vector<TxnDdlJournal::ColumnarReplicaDdlOp>& ops,
          uint64_t commit_ts) {
        if (raw_col_mgr == nullptr || raw_catalog == nullptr || ops.empty()) {
          return;
        }

        // Coalesce multi-DDL operations per `table_id` within a single
        // committed transaction (e.g., `CREATE TABLE ...; TRUNCATE; COMMIT;` or
        // `CREATE TABLE ...; DROP TABLE; COMMIT;`) strictly AFTER
        // `ReleaseOrHandoffLeader()`.
        struct CoalescedTableOp {
          std::vector<uint64_t> old_replica_ids;
          uint64_t final_new_replica_id = 0;
          bool prebuilt_already_activated = false;
        };
        std::unordered_map<uint32_t, CoalescedTableOp> by_table;
        std::vector<uint32_t> table_order;
        for (const TxnDdlJournal::ColumnarReplicaDdlOp& op : ops) {
          auto [it, inserted] =
              by_table.emplace(op.table_id, CoalescedTableOp{});
          if (inserted) {
            table_order.push_back(op.table_id);
          }
          if (op.old_replica_id != 0) {
            it->second.old_replica_ids.push_back(op.old_replica_id);
          }
          it->second.final_new_replica_id = op.new_replica_id;
          it->second.prebuilt_already_activated = op.prebuilt_already_activated;
        }

        for (uint32_t tid : table_order) {
          const CoalescedTableOp& cop = by_table.at(tid);
          if (cop.prebuilt_already_activated) {
            // `Session::ExecuteDdl` owns invoking `ActivatePrebuiltReplica`
            // directly upon commit return (which atomically replaces and
            // detaches any prior replica via `RegisterReplica`).
            continue;
          }

          for (uint64_t old_rid : cop.old_replica_ids) {
            if (old_rid != cop.final_new_replica_id) {
              raw_col_mgr->OnReplicaDisabledOrDropped(tid, old_rid);
            }
          }

          if (cop.final_new_replica_id != 0) {
            // Metadata-only DDL (e.g., O(1) `ADD/DROP COLUMN`) preserves the
            // active replica without rotating `replica_id`: sync any same-txn
            // DML events and advance `visible_ts` past `commit_ts` so
            // immediate scans never stall on the DDL's `TableWriteTsTracker`
            // timestamp.
            if (auto existing = raw_col_mgr->GetReplica(tid);
                existing != nullptr &&
                existing->replica_id() == cop.final_new_replica_id) {
              (void)raw_col_mgr->SyncTableNow(tid);
              if (raw_txn_mgr == nullptr ||
                  !raw_txn_mgr->HasTableWritesAfter(tid, commit_ts)) {
                existing->AdvanceVisibleTs(commit_ts);
              }
              continue;
            }

            auto tbl_res = raw_catalog->GetTableById(tid);
            if (tbl_res.ok() && tbl_res.value() != nullptr &&
                tbl_res.value()->HasReadyColumnarReplica() &&
                tbl_res.value()->columnar_replica->replica_id ==
                    cop.final_new_replica_id) {
              if (Status st = raw_col_mgr->OnReplicaCommitted(tbl_res.value());
                  !st.ok()) {
                RSQL_LOG(COLUMNAR, WARN, "columnar_post_commit_activate_failed",
                         KV("table_id", tid),
                         KV("replica_id", cop.final_new_replica_id),
                         KV("msg", st.message()));
              }
            }
          }
        }
      });
  txn_manager->SetPostCommitVectorDdlCallback(
      [raw_catalog, raw_vec_mgr](
          const std::vector<TxnDdlJournal::VectorIndexDdlOp>& ops,
          uint64_t commit_ts) {
        if (raw_vec_mgr == nullptr || raw_catalog == nullptr || ops.empty()) {
          return;
        }
        for (const TxnDdlJournal::VectorIndexDdlOp& op : ops) {
          if (op.is_drop_table) {
            raw_vec_mgr->OnTableDropped(op.table_id);
          } else if (op.dropped_index_id != 0) {
            raw_vec_mgr->OnIndexDropped(op.dropped_index_id);
          } else if (op.refresh_table_indexes && op.table_id != 0) {
            auto tbl_res = raw_catalog->GetTableById(op.table_id);
            if (tbl_res.ok() && tbl_res.value() != nullptr) {
              LogIfError(
                  LogComp::OPS, LogLevel::WARN,
                  "vector_index_post_commit_refresh_failed",
                  raw_vec_mgr->OnTableCommitted(tbl_res.value(), commit_ts),
                  KV("table_id", op.table_id));
            }
          }
        }
      });
  txn_manager->SetPostCommitTextDdlCallback(
      [raw_catalog, raw_text_mgr](
          const std::vector<TxnDdlJournal::TextIndexDdlOp>& ops,
          uint64_t commit_ts) {
        if (raw_text_mgr == nullptr || raw_catalog == nullptr || ops.empty()) {
          return;
        }
        for (const TxnDdlJournal::TextIndexDdlOp& op : ops) {
          if (op.is_drop_table) {
            raw_text_mgr->OnTableDropped(op.table_id);
          } else if (op.dropped_index_id != 0) {
            raw_text_mgr->OnIndexDropped(op.dropped_index_id);
          } else if (op.refresh_table_indexes && op.table_id != 0) {
            auto tbl_res = raw_catalog->GetTableById(op.table_id);
            if (tbl_res.ok() && tbl_res.value() != nullptr) {
              LogIfError(
                  LogComp::OPS, LogLevel::WARN,
                  "text_index_post_commit_refresh_failed",
                  raw_text_mgr->OnTableCommitted(tbl_res.value(), commit_ts),
                  KV("table_id", op.table_id));
            }
          }
        }
      });
  txn_manager->SetPostAbortCallback(
      [raw_catalog](uint64_t txn_id) { raw_catalog->OnTxnAborted(txn_id); });

  auto rollback_sidecar_callbacks = [&]() noexcept {
    txn_manager->SetPostCommitMutationCallback(nullptr);
    txn_manager->SetPostCommitColumnarDdlCallback(nullptr);
    txn_manager->SetPostCommitVectorDdlCallback(nullptr);
    txn_manager->SetPostCommitTextDdlCallback(nullptr);
    txn_manager->SetPostAbortCallback(nullptr);
    catalog->SetColumnarDropCallback(nullptr);
    catalog->SetVectorIndexDropCallback(nullptr);
    catalog->SetTextIndexDropCallback(nullptr);
    catalog->SetOldestActiveReadTsCallback(nullptr);
    columnar_manager->Stop();
    vector_index_manager->Stop();
    text_index_manager->Stop();
  };

  if (Status rec_st = columnar_manager->RecoverOnOpen(); !rec_st.ok()) {
    rollback_sidecar_callbacks();
    return rec_st;
  }

  if (Status vrec_st = vector_index_manager->RecoverOnOpen(); !vrec_st.ok()) {
    rollback_sidecar_callbacks();
    return vrec_st;
  }

  if (Status trec_st = text_index_manager->RecoverOnOpen(); !trec_st.ok()) {
    rollback_sidecar_callbacks();
    return trec_st;
  }

  const size_t table_count = catalog->ListTables().size();
  const uint64_t recovered_ts = txn_manager->CurrentTimestamp();

  auto db = std::unique_ptr<Database>(new Database(
      normalized, spill_dir, block_cache_min_bytes, block_cache_max_bytes,
      std::move(engine), std::move(memory_pool), std::move(spill_engine),
      std::move(txn_manager), std::move(session_registry),
      std::move(notify_broker), std::move(catalog), std::move(columnar_manager),
      std::move(vector_index_manager), std::move(text_index_manager),
      std::move(resource_scheduler)));
  db->catalog_->SetTelemetryProvider(db.get());

  const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t0)
                                .count();
  // Emit the startup log strictly BEFORE spawning background worker threads so
  // RockSQL's logging runtime is initialized before `pthread_create` establishes
  // a happens-before edge with GC and auto-analyze threads (clean under TSan).
  RecordFlightEvent(
      LogComp::OPS, FlightEvent::DB_OPEN, static_cast<int64_t>(table_count),
      static_cast<int64_t>(recovered_ts), static_cast<int64_t>(elapsed_ms));
  RSQL_LOG(
      OPS, INFO, "database_opened", KV("data_dir", normalized.data_dir),
      KV("tables", table_count), KV("global_ts", recovered_ts),
      KV("sync_wal", normalized.sync_wal),
      KV("gc_interval_ms", normalized.gc_interval_ms),
      KV("group_commit_delay_us", normalized.group_commit_delay_us),
      KV("group_commit_max_batch_size", normalized.group_commit_max_batch_size),
      KV("group_commit_max_batch_bytes",
         normalized.group_commit_max_batch_bytes),
      KV("total_memory_budget_bytes", normalized.total_memory_budget_bytes),
      KV("max_query_memory_bytes", normalized.max_query_memory_bytes),
      KV("work_mem_bytes", normalized.work_mem_bytes),
      KV("block_cache_bytes", normalized.block_cache_bytes),
      KV("block_cache_min_bytes", block_cache_min_bytes),
      KV("block_cache_max_bytes", block_cache_max_bytes),
      KV("write_buffer_bytes", normalized.rocksdb_write_buffer_bytes),
      KV("rocksdb_rate_limit_bps", normalized.rocksdb_rate_limit_bytes_per_sec),
      KV("rocksdb_background_jobs", normalized.rocksdb_max_background_jobs),
      KV("temp_file_limit_bytes", normalized.temp_file_limit_bytes),
      KV("spill_io_limit_bps", normalized.spill_io_limit_bytes_per_sec),
      KV("compute_cores", concurrency_policy.compute_cores),
      KV("olap_max_cores", concurrency_policy.olap_max_cores),
      KV("interactive_max_cores", concurrency_policy.interactive_max_cores),
      KV("auto_analyze_interval_ms", normalized.auto_analyze_interval_ms),
      KV("health_log_interval_ms", normalized.health_log_interval_ms),
      KV("elapsed_ms", LogFixed2{elapsed_ms}));

  // Seed health heartbeat baseline from recovered state so an idle node skips
  // its first tick silently when no connections, writes, or backlogs exist.
  {
    std::lock_guard<std::mutex> h_lk(db->health_mu_);
    db->last_health_state_.current_ts = recovered_ts;
    db->last_health_state_.dropped_logs = GetLogStats().dropped_async_messages;
  }

  // Launch background workers only after all owned subsystems are constructed.
  Database* raw_db = db.get();
  db->resource_scheduler_->StartMaintenance(
      [raw_db]() {
        auto res = raw_db->RunVacuumBody("background");
        if (!res.ok()) {
          LogIfError(LogComp::STORAGE, LogLevel::WARN,
                     "background_vacuum_failed", res.status());
        }
      },
      [raw_db]() {
        auto res = raw_db->RunAutoAnalyzeBody("background");
        if (!res.ok()) {
          LogIfError(LogComp::GOVERNANCE, LogLevel::WARN,
                     "background_auto_analyze_failed", res.status());
        }
      },
      [raw_db]() { (void)raw_db->EmitHealthSummaryNow(/*force=*/false); });

  return db;
}

std::unique_ptr<Session> Database::CreateSession(uint32_t conn_id) {
  SessionInitInfo init;
  init.conn_id = conn_id;
  return CreateSession(std::move(init));
}

std::unique_ptr<Session> Database::CreateSession(SessionInitInfo init) {
  return std::make_unique<Session>(this, std::move(init));
}

DatabaseMemorySnapshot Database::GetMemorySnapshot() const noexcept {
  DatabaseMemorySnapshot snap;
  snap.total_memory_budget_bytes = config_.total_memory_budget_bytes;
  snap.max_query_memory_bytes = config_.max_query_memory_bytes;

  if (memory_pool_ != nullptr) {
    snap.oltp_shield_bytes = memory_pool_->OltpShieldBytes();
    snap.olap_spillable_bytes = memory_pool_->OlapSpillableBytes();
    snap.oltp_shielded_bytes = memory_pool_->OltpShieldedBytes();
    snap.non_spillable_bytes = memory_pool_->NonSpillableBytes();
    snap.txn_write_bytes = memory_pool_->TxnWriteBytes();
    snap.query_peak_bytes = memory_pool_->QueryPeakBytes();
    snap.active_spillable_groups = memory_pool_->ActiveSpillableGroups();
  }

  if (engine_ != nullptr) {
    snap.block_cache_capacity_bytes = engine_->BlockCacheCapacityBytes();
    snap.block_cache_min_bytes = block_cache_min_bytes_;
    snap.block_cache_max_bytes = block_cache_max_bytes_;
    snap.block_cache_usage_bytes = engine_->BlockCacheUsageBytes();
    snap.rocksdb_write_buffer_capacity_bytes =
        engine_->WriteBufferCapacityBytes();
    snap.rocksdb_write_buffer_usage_bytes = engine_->WriteBufferUsageBytes();
  }

  return snap;
}

std::vector<MemoryPoolSnapshotRow> Database::SnapshotMemoryPools() const {
  if (memory_pool_ == nullptr) {
    return {};
  }

  const std::vector<MemoryPoolTierStats> tiers = memory_pool_->SnapshotTiers();
  const uint32_t active_groups = memory_pool_->ActiveSpillableGroups();
  const uint64_t elastic_cache = memory_pool_->CurrentElasticCacheBytes();

  std::vector<MemoryPoolSnapshotRow> rows;
  rows.reserve(tiers.size());
  for (const MemoryPoolTierStats& tier : tiers) {
    MemoryPoolSnapshotRow row;
    row.pool_name = tier.name;
    row.used_bytes = tier.used_bytes;
    row.peak_bytes = tier.peak_bytes;
    row.limit_bytes = tier.limit_bytes;
    row.active_spillable_groups = (tier.kind == MemoryPoolKind::ROOT ||
                                   tier.kind == MemoryPoolKind::OLAP_SPILLABLE)
                                      ? active_groups
                                      : 0u;
    row.elastic_block_cache_bytes =
        (tier.kind == MemoryPoolKind::ROOT) ? elastic_cache : 0u;
    rows.push_back(std::move(row));
  }
  return rows;
}

StorageStatsSnapshot Database::SnapshotStorageStats() const {
  StorageStatsSnapshot out;
  out.block_cache_min_bytes = block_cache_min_bytes_;
  out.block_cache_max_bytes = block_cache_max_bytes_;

  if (engine_ != nullptr) {
    const RocksStorageStats rs = engine_->GetStorageStats();
    out.block_cache_capacity_bytes = rs.block_cache_capacity_bytes;
    out.block_cache_usage_bytes = rs.block_cache_usage_bytes;
    out.block_cache_hits = rs.block_cache_hits;
    out.block_cache_misses = rs.block_cache_misses;
    out.write_buffer_capacity_bytes = rs.write_buffer_capacity_bytes;
    out.write_buffer_usage_bytes = rs.write_buffer_usage_bytes;
    out.l0_file_count = rs.l0_file_count;
    out.pending_compaction_bytes = rs.pending_compaction_bytes;
    out.is_write_stopped = rs.is_write_stopped;
    out.delayed_write_rate_bps = rs.delayed_write_rate_bps;
    out.total_sst_bytes = rs.total_sst_bytes;
    out.full_history_ts_low = engine_->FullHistoryTsLow();
  }

  if (txn_manager_ != nullptr) {
    out.current_ts = txn_manager_->CurrentTimestamp();
    out.oldest_active_read_ts = txn_manager_->OldestActiveReadTs();
  }

  if (catalog_ != nullptr) {
    out.pending_deferred_drops =
        static_cast<uint64_t>(catalog_->PendingDeferredDropCount());
  }

  return out;
}

SpillStatsSnapshot Database::SnapshotSpillStats() const {
  SpillStatsSnapshot out;
  if (spill_engine_ == nullptr) {
    return out;
  }

  const SpillEngineStats ss = spill_engine_->GetStats();
  out.active_blocks = ss.active_blocks;
  out.resident_blocks = ss.resident_blocks;
  out.pinned_blocks = ss.pinned_blocks;
  out.resident_bytes = ss.resident_bytes;
  out.live_disk_bytes = ss.live_disk_bytes;
  out.max_disk_bytes = ss.max_disk_bytes;
  out.total_spilled_bytes_disk = ss.total_spilled_bytes_disk;
  out.total_spilled_bytes_raw = ss.total_spilled_bytes_raw;
  out.eviction_count = ss.eviction_count;
  out.reload_count = ss.reload_count;
  out.active_stream_files = ss.active_stream_files;
  out.active_sorted_files = ss.active_sorted_files;
  out.write_rate_limit_bps = ss.write_rate_limit_bps;
  return out;
}

SchedulerStatsSnapshot Database::SnapshotSchedulerStats() const {
  SchedulerStatsSnapshot out{};
  if (!resource_scheduler_) {
    return out;
  }

  const ResourceSchedulerSnapshot snap = resource_scheduler_->GetSnapshot();
  const CooperativeSchedulerStats& s = snap.scheduler_stats;
  out.compute_cores = s.compute_cores;
  out.olap_max_cores = s.olap_max_cores;
  out.interactive_max_cores = s.interactive_max_cores;
  out.max_threads = s.max_threads;
  out.active_compute_threads = s.active_compute_threads;
  out.active_l1_threads = s.active_l1_threads;
  out.active_l2_threads = s.active_l2_threads;
  out.blocked_threads = s.blocked_threads;
  out.live_os_threads = s.live_os_threads;
  out.peak_os_threads = s.peak_os_threads;
  out.l0_control_queued = s.l0_control_queued;
  out.l0_oltp_queued = s.l0_oltp_queued;
  out.l1_queued = s.l1_queued;
  out.l2_queued = s.l2_queued;
  out.demotions_l0_to_l1 = s.demotions_l0_to_l1;
  out.demotions_l1_to_l2 = s.demotions_l1_to_l2;
  out.cooperative_yields = s.cooperative_yields;
  out.rejected_submissions = s.rejected_submissions;
  out.gc_thread_running = snap.gc_thread_running;
  out.auto_analyze_thread_running = snap.auto_analyze_thread_running;
  return out;
}

std::vector<ColumnarReplicaTelemetryRow> Database::GetColumnarReplicaStats()
    const {
  if (columnar_manager_ == nullptr) {
    return {};
  }
  return columnar_manager_->GetTelemetryRows();
}

std::vector<VectorIndexTelemetryRow> Database::GetVectorIndexStats() const {
  if (vector_index_manager_ == nullptr) {
    return {};
  }
  return vector_index_manager_->GetTelemetryRows();
}

std::vector<TextIndexTelemetryRow> Database::GetTextIndexStats() const {
  if (text_index_manager_ == nullptr) {
    return {};
  }
  return text_index_manager_->GetTelemetryRows();
}

NotifyStatsSnapshot Database::GetNotifyStats() const {
  NotifyStatsSnapshot snap;
  if (notify_broker_ == nullptr) {
    return snap;
  }
  const NotifyBrokerStats st = notify_broker_->SnapshotStats();
  snap.active_listeners = st.active_listeners;
  snap.active_channels = st.active_channels;
  snap.total_subscriptions = st.total_subscriptions;
  snap.pending_notifications = st.pending_notifications;
  snap.pending_bytes = st.pending_bytes;
  snap.total_published = st.total_published;
  snap.total_delivered = st.total_delivered;
  snap.total_dropped = st.total_dropped;
  return snap;
}

CopyStatsSnapshot Database::GetCopyStats() const {
  CopyStatsSnapshot snap;
  const int64_t active =
      copy_stats_.active_copy_sessions.load(std::memory_order_relaxed);
  snap.active_copy_sessions =
      static_cast<uint64_t>(std::max<int64_t>(0, active));
  snap.total_copy_in =
      copy_stats_.total_copy_in.load(std::memory_order_relaxed);
  snap.total_copy_out =
      copy_stats_.total_copy_out.load(std::memory_order_relaxed);
  snap.total_rows_imported =
      copy_stats_.total_rows_imported.load(std::memory_order_relaxed);
  snap.total_rows_exported =
      copy_stats_.total_rows_exported.load(std::memory_order_relaxed);
  snap.total_rows_skipped =
      copy_stats_.total_rows_skipped.load(std::memory_order_relaxed);
  snap.total_bytes_in =
      copy_stats_.total_bytes_in.load(std::memory_order_relaxed);
  snap.total_bytes_out =
      copy_stats_.total_bytes_out.load(std::memory_order_relaxed);
  return snap;
}

bool Database::EmitHealthSummaryNow(bool force) {
  const size_t active_conns =
      (session_registry_ != nullptr) ? session_registry_->Count() : 0u;
  const DatabaseMemorySnapshot mem = GetMemorySnapshot();
  const uint64_t mem_used_bytes = mem.olap_spillable_bytes +
                                  mem.oltp_shielded_bytes +
                                  mem.non_spillable_bytes + mem.txn_write_bytes;
  const StorageStatsSnapshot storage = SnapshotStorageStats();
  const SpillStatsSnapshot spill = SnapshotSpillStats();
  const SchedulerStatsSnapshot sched = SnapshotSchedulerStats();
  const std::vector<ColumnarReplicaTelemetryRow> col_rows =
      GetColumnarReplicaStats();
  const LogStatsSnapshot log_stats = GetLogStats();

  const uint64_t gc_ts_lag =
      (storage.current_ts > storage.oldest_active_read_ts)
          ? (storage.current_ts - storage.oldest_active_read_ts)
          : 0u;
  const uint64_t sched_queued = sched.l0_control_queued + sched.l0_oltp_queued +
                                sched.l1_queued + sched.l2_queued;
  uint64_t columnar_max_lag_ts = 0;
  for (const ColumnarReplicaTelemetryRow& row : col_rows) {
    columnar_max_lag_ts = std::max(columnar_max_lag_ts, row.lag_ts);
  }
  const uint64_t dropped_logs = log_stats.dropped_async_messages;

  bool should_emit = force;
  {
    std::lock_guard<std::mutex> lock(health_mu_);
    const bool has_activity =
        active_conns > 0 ||
        storage.current_ts != last_health_state_.current_ts ||
        spill.total_spilled_bytes_raw != last_health_state_.spilled_bytes_raw ||
        dropped_logs != last_health_state_.dropped_logs ||
        sched.cooperative_yields != last_health_state_.cooperative_yields ||
        sched.rejected_submissions != last_health_state_.rejected_submissions;
    const bool has_backlog =
        storage.is_write_stopped || storage.pending_compaction_bytes > 0 ||
        gc_ts_lag > 0 || storage.pending_deferred_drops > 0 ||
        spill.live_disk_bytes > 0 || sched_queued > 0 ||
        columnar_max_lag_ts > 0;

    last_health_state_.current_ts = storage.current_ts;
    last_health_state_.spilled_bytes_raw = spill.total_spilled_bytes_raw;
    last_health_state_.dropped_logs = dropped_logs;
    last_health_state_.cooperative_yields = sched.cooperative_yields;
    last_health_state_.rejected_submissions = sched.rejected_submissions;

    should_emit = force || has_activity || has_backlog;
  }

  if (!should_emit) {
    return false;
  }

  RSQL_LOG(OPS, INFO, "health_summary", KV("active_conns", active_conns),
           KV("mem_used_bytes", mem_used_bytes),
           KV("block_cache_bytes", storage.block_cache_usage_bytes),
           KV("l0_files", storage.l0_file_count),
           KV("pending_compaction_bytes", storage.pending_compaction_bytes),
           KV("write_stopped", storage.is_write_stopped),
           KV("gc_ts_lag", gc_ts_lag),
           KV("pending_drops", storage.pending_deferred_drops),
           KV("spill_disk_bytes", spill.live_disk_bytes),
           KV("sched_queued", sched_queued),
           KV("columnar_max_lag_ts", columnar_max_lag_ts),
           KV("dropped_logs", dropped_logs));
  return true;
}

Status Database::FlushColumnarReplicas() {
  if (columnar_manager_ == nullptr) {
    return Status::Ok();
  }
  return columnar_manager_->FlushAllReplicas();
}

Status Database::FlushVectorIndexes() {
  if (vector_index_manager_ == nullptr) {
    return Status::Ok();
  }
  return vector_index_manager_->FlushAllIndexes();
}

Status Database::FlushTextIndexes() {
  if (text_index_manager_ == nullptr) {
    return Status::Ok();
  }
  return text_index_manager_->FlushAllIndexes();
}

Result<GcStats> Database::RunVacuum() {
  return resource_scheduler_->RunGcSerialized(
      [this]() { return RunVacuumBody("vacuum"); });
}

Result<GcStats> Database::RunGcNow() {
  return resource_scheduler_->RunGcSerialized(
      [this]() { return RunVacuumBody("background"); });
}

Result<GcStats> Database::RunVacuumBody(std::string_view trigger) {
  // Periodically flush dirty sharded mutation counters (`cf_sys["stats_mut:*"]`,
  // non-sync WAL) from background maintenance even when no GC watermark advance
  // is needed.
  if (catalog_ != nullptr) {
    LogIfError(LogComp::GOVERNANCE, LogLevel::WARN,
               "vacuum_flush_mutation_counters_failed",
               catalog_->FlushDirtyMutationCounters(), KV("trigger", trigger));
  }

  const uint64_t current_global_ts = txn_manager_->CurrentTimestamp();
  const uint64_t oldest_active_read_ts = txn_manager_->OldestActiveReadTs();

  // Coordinate columnar replica maintenance before computing RocksDB's MVCC GC
  // watermark:
  //   - Explicit `VACUUM` flushes buffered columnar deltas so durable
  //     `applied_ts` advances and synchronously compacts eligible replicas.
  //   - Background GC schedules cooperative `L2_OLAP` compaction when any
  //     replica crosses segment-count or reclaimable-delete thresholds.
  if (columnar_manager_ != nullptr &&
      columnar_manager_->ActiveReplicaCount() > 0) {
    if (trigger == "vacuum") {
      LogIfError(LogComp::COLUMNAR, LogLevel::WARN,
                 "vacuum_columnar_flush_failed",
                 columnar_manager_->FlushAllReplicas(), KV("trigger", trigger));
      LogIfError(LogComp::COLUMNAR, LogLevel::WARN,
                 "vacuum_columnar_compact_failed",
                 columnar_manager_->CompactEligibleReplicas(
                     oldest_active_read_ts, /*schedule_async=*/false),
                 KV("trigger", trigger));
    } else {
      columnar_manager_->WakeSync();
      LogIfError(LogComp::COLUMNAR, LogLevel::WARN,
                 "vacuum_columnar_compact_failed",
                 columnar_manager_->CompactEligibleReplicas(
                     oldest_active_read_ts, /*schedule_async=*/true),
                 KV("trigger", trigger));
    }
  }

  if (vector_index_manager_ != nullptr &&
      vector_index_manager_->ActiveIndexCount() > 0) {
    if (trigger == "vacuum") {
      LogIfError(LogComp::OPS, LogLevel::WARN, "vacuum_vector_flush_failed",
                 vector_index_manager_->FlushAllIndexes(),
                 KV("trigger", trigger));
      LogIfError(LogComp::OPS, LogLevel::WARN, "vacuum_vector_compact_failed",
                 vector_index_manager_->CompactEligibleIndexes(
                     oldest_active_read_ts, /*schedule_async=*/false),
                 KV("trigger", trigger));
    } else {
      vector_index_manager_->WakeSync();
      LogIfError(LogComp::OPS, LogLevel::WARN, "vacuum_vector_compact_failed",
                 vector_index_manager_->CompactEligibleIndexes(
                     oldest_active_read_ts, /*schedule_async=*/true),
                 KV("trigger", trigger));
    }
  }

  if (text_index_manager_ != nullptr &&
      text_index_manager_->ActiveIndexCount() > 0) {
    if (trigger == "vacuum") {
      LogIfError(LogComp::OPS, LogLevel::WARN, "vacuum_text_flush_failed",
                 text_index_manager_->FlushAllIndexes(),
                 KV("trigger", trigger));
      LogIfError(LogComp::OPS, LogLevel::WARN, "vacuum_text_compact_failed",
                 text_index_manager_->CompactEligibleIndexes(
                     oldest_active_read_ts, /*schedule_async=*/false),
                 KV("trigger", trigger));
    } else {
      text_index_manager_->WakeSync();
      LogIfError(LogComp::OPS, LogLevel::WARN, "vacuum_text_compact_failed",
                 text_index_manager_->CompactEligibleIndexes(
                     oldest_active_read_ts, /*schedule_async=*/true),
                 KV("trigger", trigger));
    }
  }

  // Coordinate RocksDB's MVCC GC watermark with the minimum durable columnar,
  // vector, and text index `applied_ts` (bounded by a staleness guard so a
  // paused or lagging sidecar never pins RocksDB GC indefinitely; if RocksDB
  // advances past `applied_ts + 1`, `RecoverOnOpen()` detects the gap and
  // rebuilds).
  uint64_t safe_gc_ts = oldest_active_read_ts;
  uint64_t max_columnar_gc_ts_low = std::numeric_limits<uint64_t>::max();
  uint64_t min_sidecar_applied = std::numeric_limits<uint64_t>::max();
  if (columnar_manager_ != nullptr) {
    min_sidecar_applied =
        std::min(min_sidecar_applied, columnar_manager_->MinDurableAppliedTs());
  }
  if (vector_index_manager_ != nullptr) {
    min_sidecar_applied = std::min(
        min_sidecar_applied, vector_index_manager_->MinDurableAppliedTs());
  }
  if (text_index_manager_ != nullptr) {
    min_sidecar_applied = std::min(min_sidecar_applied,
                                   text_index_manager_->MinDurableAppliedTs());
  }
  if (min_sidecar_applied < std::numeric_limits<uint64_t>::max()) {
    const uint64_t min_applied = min_sidecar_applied;
    {
      constexpr uint64_t kColumnarGcLagGuardTs = 100'000;
      const uint64_t min_allowed_gc_ts =
          (oldest_active_read_ts > kColumnarGcLagGuardTs)
              ? (oldest_active_read_ts - kColumnarGcLagGuardTs)
              : 0u;
      if (min_applied < safe_gc_ts) {
        safe_gc_ts = std::max(min_applied, min_allowed_gc_ts);
        if (min_applied < min_allowed_gc_ts) {
          // Staleness escape valve engaged: RocksDB MVCC GC is advancing past
          // the lagging columnar replica so row-store tombstones cannot grow
          // unboundedly; `RecoverOnOpen()` will self-heal via rebuild if needed.
          RSQL_LOG_EVERY_N_MS(
              TXN, WARN, 10000, "mvcc_gc_columnar_lag_guard",
              KV("min_applied_ts", min_applied), KV("safe_gc_ts", safe_gc_ts),
              KV("oldest_active_read_ts", oldest_active_read_ts),
              KV("lag_ts", oldest_active_read_ts - min_applied));
        }
      }
      // `RecoverOnOpen()` performs Zero-WAL incremental tail replay whenever
      // `applied_ts + 1 >= full_history_ts_low`. Cap the final `gc_ts_low`
      // after `TryAdvanceIdleWatermarkForGc()` so concurrent OLTP commits
      // advancing `VisibleTs()` mid-`VACUUM` cannot push `full_history_ts_low`
      // past `min_applied + 1` (while still permitting idle `+1` reclamation
      // and honoring the `kColumnarGcLagGuardTs` staleness escape valve).
      max_columnar_gc_ts_low = std::max(min_applied + 1, min_allowed_gc_ts);
    }
  }

  // Reclaim obsolete historical catalog snapshots once all older active
  // readers have completed (lock-free no-op when idle history size == 1).
  if (catalog_ != nullptr) {
    catalog_->PruneSnapshotHistory(oldest_active_read_ts);
  }
  // `acquire` load pairs with `release` increments in
  // `RocksEngine::NotifyDataRangeDeleted()` after DDL / deferred-drop
  // `DeleteRange` commits.
  const uint64_t current_ddl_gen = engine_->ddl_delete_gen();

  // Smart HTAP background-GC gate: skip with zero RocksDB I/O whenever
  // NEITHER `safe_gc_ts` has advanced above the already-processed watermark
  // NOR any reclaimable/pending DDL drop ranges exist. This covers both:
  //   1. Idle DB (`safe_gc_ts == last_gc_safe_ts_`).
  //   2. Active OLTP commits while a long OLAP snapshot pins `safe_gc_ts` at
  //      or below `last_gc_safe_ts_` (where newly committed versions with
  //      `commit_ts > safe_gc_ts` cannot be reclaimed yet).
  // Explicit `VACUUM` (`trigger != "background"`) always runs unconditionally.
  const bool has_reclaimable_drops =
      catalog_->HasReclaimableDeferredDrops(oldest_active_read_ts);
  const bool safe_ts_advanced = (safe_gc_ts > last_gc_safe_ts_);
  const bool ddl_changed =
      (current_ddl_gen > last_gc_ddl_gen_) || has_reclaimable_drops;

  if (trigger == "background" && !safe_ts_advanced && !ddl_changed) {
    const size_t pending_drops =
        (catalog_ != nullptr) ? catalog_->PendingDeferredDropCount() : 0u;
    const uint64_t ts_lag = (current_global_ts > oldest_active_read_ts)
                                ? (current_global_ts - oldest_active_read_ts)
                                : 0u;
    constexpr uint64_t kGcPinnedLagWarnThreshold = 10'000u;
    constexpr size_t kGcPinnedDropsWarnThreshold = 16u;
    if (ts_lag > 0 && (ts_lag >= kGcPinnedLagWarnThreshold ||
                       pending_drops >= kGcPinnedDropsWarnThreshold)) {
      RSQL_LOG_EVERY_N_MS(TXN, WARN, 30000, "mvcc_gc_pinned",
                          KV("oldest_active_read_ts", oldest_active_read_ts),
                          KV("current_ts", current_global_ts),
                          KV("ts_lag", ts_lag),
                          KV("pending_drops", pending_drops));
    }

    RSQL_LOG(TXN, DEBUG, "mvcc_gc_skipped", KV("trigger", "background"),
             KV("global_ts", current_global_ts), KV("safe_gc_ts", safe_gc_ts),
             KV("ddl_delete_gen", current_ddl_gen));
    GcStats skipped{};
    skipped.safe_gc_ts = safe_gc_ts;
    return skipped;
  }

  const auto t0 = std::chrono::steady_clock::now();

  // Reclaim eligible persistent deferred drops (`drop_ts <=
  // oldest_active_read_ts`) strictly BEFORE advancing the watermark /
  // compacting so newly emitted `DeleteRange` tombstones are purged in the
  // same sweep and retired columnar replica directories reclaim strictly from
  // `oldest_active_read_ts`.
  auto drop_reclaim_res = catalog_->ReclaimDeferredDrops(oldest_active_read_ts);
  if (!drop_reclaim_res.ok()) {
    const double fail_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - t0)
                               .count();
    RSQL_LOG(TXN, WARN, "deferred_drop_reclaim_failed", KV("trigger", trigger),
             KV("safe_gc_ts", oldest_active_read_ts),
             KV("elapsed_ms", LogFixed2{fail_ms}),
             KV("sqlstate", drop_reclaim_res.status().sql_state()),
             KV("msg", drop_reclaim_res.status().message()));
    return drop_reclaim_res.status();
  }
  const ReclaimedDropResult& reclaim = drop_reclaim_res.value();
  const size_t reclaimed_drops = reclaim.reclaimed_entries;

  // Capture `ddl_delete_gen` AFTER `ReclaimDeferredDrops()` emits its
  // `DeleteRange` tombstones so this sweep absorbs them without triggering a
  // redundant follow-up pass on the next tick.
  const uint64_t post_reclaim_ddl_gen = engine_->ddl_delete_gen();

  // Because RocksDB's `full_history_ts_low` drops entries strictly `< ts_low`,
  // advance the idle watermark by +1 when no active transaction pins
  // `safe_gc_ts` so tombstones and deferred-drop `DeleteRange`s written at
  // `ts == safe_gc_ts` are eligible for reclamation immediately. Clamp to
  // `max_columnar_gc_ts_low` so concurrent commits never outrun `applied_ts + 1`.
  const uint64_t gc_ts_low =
      std::min(txn_manager_->TryAdvanceIdleWatermarkForGc(
                   safe_gc_ts, /*force_bump=*/!reclaim.ranges.empty()),
               max_columnar_gc_ts_low);

  // Two-mode smart GC:
  //   - `"background"`: advance `full_history_ts_low` ONLY (organic rate-
  //     limited RocksDB compactions prune live-table obsolete MVCC versions)
  //     and issue non-exclusive `CompactKeyRanges` ONLY when deferred-drop
  //     ranges were reclaimed. Never run full-DB `CompactData()` here.
  //   - `"vacuum"`: explicit SQL `VACUUM` advances `full_history_ts_low` and
  //     runs non-exclusive `CompactData(nullptr)` across all UDT CFs.
  std::atomic<bool>* cancel_flag = (trigger == "background")
                                       ? resource_scheduler_->gc_cancel_flag()
                                       : nullptr;
  Result<GcStats> res = Status::Ok();
  if (trigger == "background") {
    res = MvccGc::AdvanceWatermark(engine_.get(), gc_ts_low);
    if (res.ok() && !reclaim.ranges.empty()) {
      if (Status compact_st =
              engine_->CompactKeyRanges(reclaim.ranges, cancel_flag);
          !compact_st.ok()) {
        res = compact_st;
      }
    }
  } else {
    res = MvccGc::RunOnce(engine_.get(), gc_ts_low, cancel_flag);
  }
  const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t0)
                                .count();

  if (!res.ok()) {
    if (trigger == "background" && cancel_flag != nullptr &&
        cancel_flag->load(std::memory_order_acquire) &&
        res.status().sql_state() == SqlState::QUERY_CANCELED) {
      RSQL_LOG(TXN, DEBUG, "mvcc_gc_canceled_on_shutdown",
               KV("safe_gc_ts", gc_ts_low),
               KV("elapsed_ms", LogFixed2{elapsed_ms}));
      return res.status();
    }
    RSQL_LOG(TXN, WARN, "mvcc_gc_failed", KV("trigger", trigger),
             KV("safe_gc_ts", gc_ts_low),
             KV("elapsed_ms", LogFixed2{elapsed_ms}),
             KV("sqlstate", res.status().sql_state()),
             KV("msg", res.status().message()));
    return res.status();
  }

  // Advance tracked watermarks ONLY after `ReclaimDeferredDrops()` and the
  // watermark / compaction pass succeed. Recording `gc_ts_low` (including any
  // idle +1 bump) prevents an idle background GC tick from re-triggering on
  // its own watermark advancement.
  last_gc_global_ts_ =
      std::max(last_gc_global_ts_, std::max(current_global_ts, gc_ts_low));
  last_gc_safe_ts_ = std::max(last_gc_safe_ts_, gc_ts_low);
  last_gc_ddl_gen_ = std::max(last_gc_ddl_gen_, post_reclaim_ddl_gen);

  const GcStats& stats = res.value();
  const bool reclaimed = (reclaimed_drops > 0 || safe_ts_advanced);
  const size_t targeted_ranges =
      (trigger == "background") ? reclaim.ranges.size() : size_t{0};

  // Explicit VACUUM or background sweeps that advanced the GC watermark or
  // reclaimed deferred drops log at INFO; no-op background ticks stay at DEBUG.
  if (trigger == "vacuum" || reclaimed) {
    RSQL_LOG(TXN, INFO, "mvcc_gc", KV("trigger", trigger),
             KV("safe_gc_ts", stats.safe_gc_ts),
             KV("reclaimed_drops", reclaimed_drops),
             KV("targeted_ranges", targeted_ranges),
             KV("elapsed_ms", LogFixed2{elapsed_ms}));
  } else {
    RSQL_LOG(TXN, DEBUG, "mvcc_gc", KV("trigger", trigger),
             KV("safe_gc_ts", stats.safe_gc_ts),
             KV("elapsed_ms", LogFixed2{elapsed_ms}));
  }

  return res;
}

Result<AutoAnalyzeStats> Database::RunAutoAnalyzeOnce() {
  return resource_scheduler_->RunAutoAnalyzeSerialized(
      [this]() { return RunAutoAnalyzeBody("manual"); });
}

Result<AutoAnalyzeStats> Database::RunAutoAnalyzeBody(
    std::string_view trigger) {
  AutoAnalyzeStats summary;

  // Flush dirty sharded mutation counters before checking due tables so
  // restarts preserve accumulated `AUTO-ANALYZE` progress and live deltas.
  if (catalog_ != nullptr) {
    LogIfError(LogComp::GOVERNANCE, LogLevel::WARN,
               "auto_analyze_flush_mutation_counters_failed",
               catalog_->FlushDirtyMutationCounters(), KV("trigger", trigger),
               KV("phase", "pre"));
  }

  const std::vector<uint32_t> due_tables = catalog_->GetTablesDueForAutoAnalyze(
      config_.auto_analyze_threshold, config_.auto_analyze_scale_factor);
  if (due_tables.empty()) {
    return summary;
  }

  LockManager* lock_mgr = txn_manager_->lock_manager();
  const std::atomic<bool>* stop_flag =
      resource_scheduler_->auto_analyze_stop_flag();
  const auto t0 = std::chrono::steady_clock::now();

  for (uint32_t tid : due_tables) {
    if (stop_flag->load(std::memory_order_relaxed)) {
      break;
    }

    ++summary.tables_checked;

    // Peek table name/schema without holding `cache_mu_` across `LockManager`.
    auto peek_res = catalog_->GetTableById(tid);
    if (!peek_res.ok() || !peek_res.value()) {
      continue;
    }
    const std::string schema_name = peek_res.value()->schema_name;
    const std::string table_name = peek_res.value()->table_name;
    if (schema_name == Catalog::kPgCatalogSchema) {
      continue;
    }

    // Allocate a lock-owner ID with RAII cleanup so MDL locks are ALWAYS
    // released even on early skip, error, or shutdown.
    const uint64_t owner_id = txn_manager_->AllocateLockOwnerId();
    struct ScopedOwnerRelease {
      LockManager* mgr = nullptr;
      uint64_t id = 0;
      ~ScopedOwnerRelease() {
        if (mgr != nullptr) {
          mgr->ReleaseAll(id);
        }
      }
    } owner_guard{lock_mgr, owner_id};

    // Acquire non-blocking `SCHEMA(ACCESS_SHARE)` then
    // `TABLE(SHARE_UPDATE_EXCLUSIVE)` in canonical order so background
    // `AUTO-ANALYZE` runs concurrently with OLTP `SELECT` and DML while
    // skipping tables locked by DDL or peer `ANALYZE`.
    if (lock_mgr != nullptr) {
      const std::string sch_key = LockManager::EncodeSchemaMdlKey(schema_name);
      auto sch_lock = lock_mgr->Acquire(
          owner_id, /*session_pid=*/0, /*table_id=*/0, sch_key,
          RowLockMode::ACCESS_SHARE, LockWaitPolicy::NOWAIT,
          /*activity=*/nullptr, /*lock_timeout_ms=*/0,
          LockResourceKind::OBJECT);
      if (!sch_lock.ok()) {
        if (sch_lock.status().sql_state() == SqlState::LOCK_NOT_AVAILABLE) {
          ++summary.tables_skipped_locked;
          continue;
        }
        return sch_lock.status();
      }

      const std::string tbl_key =
          LockManager::EncodeTableMdlKey(schema_name, table_name);
      auto tbl_lock = lock_mgr->Acquire(
          owner_id, /*session_pid=*/0, tid, tbl_key,
          RowLockMode::SHARE_UPDATE_EXCLUSIVE, LockWaitPolicy::NOWAIT,
          /*activity=*/nullptr, /*lock_timeout_ms=*/0,
          LockResourceKind::RELATION);
      if (!tbl_lock.ok()) {
        if (tbl_lock.status().sql_state() == SqlState::LOCK_NOT_AVAILABLE) {
          ++summary.tables_skipped_locked;
          continue;
        }
        return tbl_lock.status();
      }
    }

    // Re-verify the table entry AND its `(schema_name, table_name)` AFTER
    // acquiring MDL to guard against concurrent `DROP TABLE`, `ALTER TABLE
    // RENAME`, or `SET SCHEMA` racing between the lock-free peek and lock
    // acquisition (otherwise we would hold MDL on a stale name!).
    auto verified_res = catalog_->GetTableById(tid);
    if (!verified_res.ok() || !verified_res.value()) {
      continue;
    }
    const std::shared_ptr<const TableCatalogEntry>& table =
        verified_res.value();
    if (table->schema_name != schema_name || table->table_name != table_name) {
      continue;
    }

    // Run the unified two-phase short-snapshot statistics refresh at
    // `WorkloadTier::L2_OLAP` (`MemoryClass::STANDARD`) so background
    // `AUTO-ANALYZE` never consumes `OLTP_SHIELDED` RAM and yields every
    // `<= 2ms` to waiting `L0_OLTP` queries while MDL stays owned exclusively
    // by `owner_guard`.
    ExecContext auto_analyze_ctx;
    auto_analyze_ctx.services.catalog = catalog_.get();
    auto_analyze_ctx.services.memory_pool = memory_pool_.get();
    auto_analyze_ctx.services.scheduler = (resource_scheduler_ != nullptr)
                                              ? resource_scheduler_->scheduler()
                                              : nullptr;
    auto_analyze_ctx.config.work_mem_bytes = config_.work_mem_bytes;
    auto_analyze_ctx.config.analyze_sampling_threshold_bytes =
        config_.analyze_sampling_threshold_bytes;
    if (memory_pool_ != nullptr) {
      auto_analyze_ctx.state.query_memory_pool =
          std::make_shared<QueryMemoryPool>(memory_pool_.get(),
                                            MemoryClass::STANDARD);
    }
    auto_analyze_ctx.state.workload_budget =
        std::make_shared<QueryExecutionBudget>(
            auto_analyze_ctx.services.scheduler,
            auto_analyze_ctx.state.query_memory_pool, /*activity=*/nullptr,
            WorkloadTier::L2_OLAP, stop_flag);

    AnalyzeRunOptions opts;
    opts.exec_ctx = &auto_analyze_ctx;
    opts.stop_flag = stop_flag;
    opts.workload_budget = auto_analyze_ctx.state.workload_budget.get();
    opts.session_pid = 0;
    opts.force_bump_version = false;
    opts.sampling_threshold_bytes = config_.analyze_sampling_threshold_bytes;

    auto stats_res =
        RunTableAnalyzePass(*catalog_, *txn_manager_, *table, opts);
    if (!stats_res.ok()) {
      if (stats_res.status().sql_state() == SqlState::QUERY_CANCELED) {
        break;
      }
      RSQL_LOG(GOVERNANCE, WARN, "auto_analyze_table_failed",
               KV("table_id", tid), KV("table", table->table_name),
               KV("reason", stats_res.status().message()));
      continue;
    }

    ++summary.tables_analyzed;
  }

  // Persist updated `analyzed_at_modifications` and post-`ANALYZE` live deltas.
  if (catalog_ != nullptr && summary.tables_analyzed > 0) {
    LogIfError(LogComp::GOVERNANCE, LogLevel::WARN,
               "auto_analyze_flush_mutation_counters_failed",
               catalog_->FlushDirtyMutationCounters(), KV("trigger", trigger),
               KV("phase", "post"));
  }

  if (summary.tables_analyzed > 0 || summary.tables_skipped_locked > 0) {
    const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count();
    RSQL_LOG(GOVERNANCE, INFO, "auto_analyze", KV("trigger", trigger),
             KV("checked", summary.tables_checked),
             KV("analyzed", summary.tables_analyzed),
             KV("skipped_locked", summary.tables_skipped_locked),
             KV("elapsed_ms", LogFixed2{elapsed_ms}));
  }

  return summary;
}

}  // namespace rocksql
