// =============================================================================
// server/database.cpp — Embedded RockSQL Database Lifecycle & Session Factory
// =============================================================================

#include "server/database.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <utility>

#include "catalog/catalog.hpp"
#include "execution/memory_manager.hpp"
#include "execution/olap_admission_gate.hpp"
#include "execution/parallel_executor.hpp"
#include "server/session.hpp"
#include "server/stats_analyzer.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/lock_manager.hpp"
#include "txn/spill_store.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

// Cap `wait_for` duration to 365 days so extreme `gc_interval_ms` values near
// `UINT64_MAX` cannot overflow `steady_clock::duration` inside libc++/libstdc++.
constexpr uint64_t kMaxGcWaitIntervalMs = uint64_t{365} * 24 * 3600 * 1000;

}  // namespace

Database::Database(
    DbConfig config, std::string spill_dir, std::unique_ptr<RocksEngine> engine,
    std::unique_ptr<MemoryManager> memory_manager,
    std::unique_ptr<TxnManager> txn_manager,
    std::unique_ptr<SessionRegistry> session_registry,
    std::unique_ptr<Catalog> catalog,
    std::unique_ptr<ParallelExecutor> parallel_executor,
    std::unique_ptr<OlapAdmissionGate> olap_gate) noexcept
    : config_(std::move(config)),
      spill_dir_(std::move(spill_dir)),
      engine_(std::move(engine)),
      memory_manager_(std::move(memory_manager)),
      txn_manager_(std::move(txn_manager)),
      session_registry_(std::move(session_registry)),
      catalog_(std::move(catalog)),
      parallel_executor_(std::move(parallel_executor)),
      olap_gate_(std::move(olap_gate)) {}

StorageAccess* Database::storage_access() const noexcept {
  return engine_.get();
}

Database::~Database() {
  // Explicitly stop the intra-query parallel pool and join background workers
  // BEFORE `catalog_`, `session_registry_`, `txn_manager_`, `memory_manager_`,
  // and `engine_` member destructors run.
  if (parallel_executor_ != nullptr) {
    parallel_executor_->Stop();
  }
  StopAutoAnalyzeThread();
  StopGcThread();
  if (txn_manager_ != nullptr) {
    txn_manager_->SetPostCommitMutationCallback(nullptr);
  }
}

Result<std::unique_ptr<Database>> Database::Open(const DbConfig& config) {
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
  constexpr uint64_t kMaxQueryMemoryCeiling =
      64ULL * 1024ULL * 1024ULL * 1024ULL;
  normalized.max_query_memory_bytes =
      std::min(normalized.max_query_memory_bytes, kMaxQueryMemoryCeiling);
  normalized.max_parallel_workers_per_gather = std::min(
      normalized.max_parallel_workers_per_gather, kMaxParallelWorkersPerGather);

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
  // background job, and OLAP concurrency knobs strictly BEFORE opening
  // `RocksEngine` or `MemoryManager` (Phase 6.1 H1 + Phase 6.3 H7.5).
  if (normalized.total_memory_budget_bytes > 0) {
    const uint64_t total = std::clamp(normalized.total_memory_budget_bytes,
                                      kMinTotalMemoryBudgetBytes,
                                      kMaxTotalMemoryBudgetBytes);
    normalized.total_memory_budget_bytes = total;

    // Round proportional storage splits to the nearest 1 MiB so derived
    // `block_cache_bytes`, `rocksdb_write_buffer_bytes`, and
    // `max_query_memory_bytes` stay cleanly aligned (e.g., 64 MiB -> 22/10/32
    // MiB; 100 MiB -> 35/15/50 MiB) instead of odd byte counts.
    constexpr uint64_t kOneMiB = 1024ULL * 1024ULL;
    auto round_to_mib = [](uint64_t bytes) noexcept -> uint64_t {
      return ((bytes + (kOneMiB / 2u)) / kOneMiB) * kOneMiB;
    };

    if (!normalized.block_cache_bytes_explicit &&
        (normalized.block_cache_bytes == kDefaultBlockCacheBytes ||
         normalized.block_cache_bytes == 0)) {
      normalized.block_cache_bytes = std::clamp<uint64_t>(
          round_to_mib((total * 35u) / 100u), kMinBlockCacheBytes,
          kMaxBlockCacheBytes);
    } else {
      normalized.block_cache_bytes = std::clamp(
          normalized.block_cache_bytes, kMinBlockCacheBytes,
          kMaxBlockCacheBytes);
    }

    if (!normalized.rocksdb_write_buffer_bytes_explicit &&
        (normalized.rocksdb_write_buffer_bytes ==
             kDefaultRocksDbWriteBufferBytes ||
         normalized.rocksdb_write_buffer_bytes == 0)) {
      normalized.rocksdb_write_buffer_bytes = std::clamp<uint64_t>(
          round_to_mib((total * 15u) / 100u), kMinRocksDbWriteBufferBytes,
          kMaxRocksDbWriteBufferBytes);
    } else {
      normalized.rocksdb_write_buffer_bytes = std::clamp(
          normalized.rocksdb_write_buffer_bytes, kMinRocksDbWriteBufferBytes,
          kMaxRocksDbWriteBufferBytes);
    }

    const uint64_t storage_sum =
        normalized.block_cache_bytes + normalized.rocksdb_write_buffer_bytes;
    if (storage_sum >= total) {
      return Status::Errorf(
          SqlState::INVALID_PARAMETER_VALUE,
          "block_cache_bytes ({}) + rocksdb_write_buffer_bytes ({}) must be "
          "smaller than total_memory_budget_bytes ({})",
          normalized.block_cache_bytes, normalized.rocksdb_write_buffer_bytes,
          total);
    }

    if (normalized.max_query_memory_bytes == 0) {
      normalized.max_query_memory_bytes = std::min<uint64_t>(
          kMaxQueryMemoryCeiling,
          std::max<uint64_t>(MemoryManager::kMinArbitratedWorkMemBytes,
                             total - storage_sum));
    } else if (normalized.max_query_memory_bytes > total - storage_sum) {
      return Status::Errorf(
          SqlState::INVALID_PARAMETER_VALUE,
          "block_cache_bytes ({}) + rocksdb_write_buffer_bytes ({}) + "
          "max_query_memory_bytes ({}) exceeds total_memory_budget_bytes ({})",
          normalized.block_cache_bytes, normalized.rocksdb_write_buffer_bytes,
          normalized.max_query_memory_bytes, total);
    }
  } else {
    if (normalized.block_cache_bytes == 0) {
      normalized.block_cache_bytes = kDefaultBlockCacheBytes;
    } else {
      normalized.block_cache_bytes = std::clamp(
          normalized.block_cache_bytes, kMinBlockCacheBytes,
          kMaxBlockCacheBytes);
    }

    if (normalized.rocksdb_write_buffer_bytes == 0) {
      normalized.rocksdb_write_buffer_bytes = kDefaultRocksDbWriteBufferBytes;
    } else {
      normalized.rocksdb_write_buffer_bytes = std::clamp(
          normalized.rocksdb_write_buffer_bytes, kMinRocksDbWriteBufferBytes,
          kMaxRocksDbWriteBufferBytes);
    }
  }

  normalized.rocksdb_max_background_jobs = std::min(
      normalized.rocksdb_max_background_jobs, kMaxRocksDbBackgroundJobs);
  normalized.max_concurrent_olap_queries = std::min(
      normalized.max_concurrent_olap_queries, kMaxConcurrentOlapQueriesCeiling);

  const RocksEngineOptions rocks_opts{
      .block_cache_bytes = normalized.block_cache_bytes,
      .write_buffer_bytes = normalized.rocksdb_write_buffer_bytes,
      .max_background_jobs = normalized.rocksdb_max_background_jobs,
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

  // Construct `MemoryManager` BEFORE `TxnManager` so `TxnWriteBuffer`s share
  // its lock-free `TxnWriteMemoryCounter` (matching `Database`'s member
  // destruction order where `txn_manager_` destructs before `memory_manager_`).
  const uint64_t eff_oltp_shield =
      (normalized.max_query_memory_bytes > 0)
          ? std::min<uint64_t>(normalized.max_query_memory_bytes / 4u,
                               MemoryManager::kMaxOltpShieldReserveBytes)
          : 0u;
  auto memory_manager = std::make_unique<MemoryManager>(
      normalized.max_query_memory_bytes, eff_oltp_shield);

  const GroupCommitConfig group_commit_config{
      .delay_us = normalized.group_commit_delay_us,
      .max_batch_size = normalized.group_commit_max_batch_size,
      .max_batch_bytes = normalized.group_commit_max_batch_bytes,
  };
  const TxnBufferConfig txn_buffer_config{
      .spill_bytes = normalized.txn_buffer_spill_bytes,
      .max_write_bytes = normalized.txn_max_write_bytes,
      .spill_dir = spill_dir,
  };
  auto txn_manager = std::make_unique<TxnManager>(
      engine.get(), normalized.sync_wal, group_commit_config,
      txn_buffer_config, memory_manager->txn_write_counter());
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
  catalog->SetSessionRegistry(session_registry.get());
  catalog->SetLockManager(txn_manager->lock_manager());
  catalog->SetSsiManager(txn_manager->ssi_manager());

  // Wire post-commit per-table mutation tracking into `Catalog` so committed
  // DML batches and barrier commits drive `AUTO-ANALYZE` safely without
  // counting rolled-back transactions.
  Catalog* raw_catalog = catalog.get();
  txn_manager->SetPostCommitMutationCallback(
      [raw_catalog](const std::unordered_map<uint32_t, uint64_t>& counts) {
        raw_catalog->RecordCommittedTableMutations(counts);
      });

  auto parallel_executor =
      std::make_unique<ParallelExecutor>(normalized.parallel_query_threads);

  // Size `OlapAdmissionGate` from effective `WorkerPool` core & max threads:
  //   - `max_concurrent_olap`: default `max(1, core_workers / 2)` so at least
  //     half of core compute threads stay immediately available for OLTP.
  //   - `max_queued_waiters`: `max(4, max_workers / 4)` so queued OLAP bursts
  //     fail fast (`53300`) instead of exhausting all `max_worker_threads`.
  const unsigned int hw = std::thread::hardware_concurrency();
  const uint32_t eff_core_workers =
      (normalized.worker_threads > 0)
          ? normalized.worker_threads
          : std::max<uint32_t>(4u, hw);
  const uint32_t eff_max_workers =
      (normalized.max_worker_threads > 0)
          ? std::max(normalized.max_worker_threads, eff_core_workers)
          : std::max<uint32_t>(eff_core_workers * 8u, 64u);
  const uint32_t eff_max_olap =
      (normalized.max_concurrent_olap_queries > 0)
          ? normalized.max_concurrent_olap_queries
          : std::max<uint32_t>(1u, eff_core_workers / 2u);
  const uint32_t eff_max_olap_waiters =
      std::max<uint32_t>(4u, eff_max_workers / 4u);
  auto olap_gate = std::make_unique<OlapAdmissionGate>(eff_max_olap,
                                                       eff_max_olap_waiters);

  const size_t table_count = catalog->ListTables().size();
  const uint64_t recovered_ts = txn_manager->CurrentTimestamp();

  auto db = std::unique_ptr<Database>(new Database(
      normalized, spill_dir, std::move(engine), std::move(memory_manager),
      std::move(txn_manager), std::move(session_registry), std::move(catalog),
      std::move(parallel_executor), std::move(olap_gate)));

  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t0)
          .count();
  // Emit the startup log strictly BEFORE spawning background worker threads so
  // `spdlog`'s default logger is initialized before `pthread_create` establishes
  // a happens-before edge with GC and auto-analyze threads (clean under TSan).
  spdlog::info(
      "database_opened data_dir=\"{}\" tables={} global_ts={} sync_wal={} "
      "gc_interval_ms={} group_commit_delay_us={} "
      "group_commit_max_batch_size={} group_commit_max_batch_bytes={} "
      "elapsed_ms={:.2f}",
      config.data_dir, table_count, recovered_ts, config.sync_wal,
      config.gc_interval_ms, config.group_commit_delay_us,
      config.group_commit_max_batch_size, config.group_commit_max_batch_bytes,
      elapsed_ms);

  // Launch background workers only after all owned subsystems are constructed.
  db->StartGcThread();
  db->StartAutoAnalyzeThread();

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

  if (memory_manager_ != nullptr) {
    snap.oltp_shield_bytes = memory_manager_->OltpShieldBytes();
    snap.olap_spillable_bytes = memory_manager_->OlapSpillableBytes();
    snap.oltp_shielded_bytes = memory_manager_->OltpShieldedBytes();
    snap.non_spillable_bytes = memory_manager_->NonSpillableBytes();
    snap.txn_write_bytes = memory_manager_->TxnWriteBytes();
    snap.query_peak_bytes = memory_manager_->PeakBytes();
    snap.active_spillable_trackers = memory_manager_->ActiveSpillableTrackers();
  }

  if (engine_ != nullptr) {
    snap.block_cache_capacity_bytes = engine_->BlockCacheCapacityBytes();
    snap.block_cache_usage_bytes = engine_->BlockCacheUsageBytes();
    snap.rocksdb_write_buffer_capacity_bytes =
        engine_->WriteBufferCapacityBytes();
    snap.rocksdb_write_buffer_usage_bytes = engine_->WriteBufferUsageBytes();
  }

  return snap;
}

Result<GcStats> Database::RunVacuum() { return RunVacuumInternal("vacuum"); }

Result<GcStats> Database::RunVacuumInternal(std::string_view trigger) {
  // Serialize with the background GC loop so two sweeps never overlap or issue
  // duplicate compactions against `cf_data`.
  std::lock_guard<std::mutex> lock(gc_run_mu_);

  const uint64_t current_global_ts = txn_manager_->CurrentTimestamp();
  const uint64_t safe_gc_ts = txn_manager_->OldestActiveReadTs();
  // `acquire` load pairs with `release` increments in
  // `RocksEngine::NotifyDataRangeDeleted()` after DDL / deferred-drop
  // `DeleteRange` commits.
  const uint64_t current_ddl_gen = engine_->ddl_delete_gen();

  // Smart HTAP background-GC gate: skip compaction with strictly zero RocksDB
  // read/write I/O whenever NEITHER `safe_gc_ts` has advanced above the
  // already-compacted watermark NOR any synchronous/reclaimable DDL drop
  // ranges exist. This covers both:
  //   1. Idle DB (`safe_gc_ts == last_gc_safe_ts_`).
  //   2. Active OLTP commits while a long OLAP snapshot pins `safe_gc_ts` at
  //      or below `last_gc_safe_ts_` (where newly committed versions with
  //      `commit_ts > safe_gc_ts` cannot be reclaimed yet, so compacting would
  //      only burn I/O and stall OLTP writers).
  // Explicit `VACUUM` (`trigger != "background"`) always runs unconditionally.
  const bool has_reclaimable_drops =
      catalog_->HasReclaimableDeferredDrops(safe_gc_ts);
  const bool safe_ts_advanced = (safe_gc_ts > last_gc_safe_ts_);
  const bool ddl_changed =
      (current_ddl_gen > last_gc_ddl_gen_) || has_reclaimable_drops;

  if (trigger == "background" && !safe_ts_advanced && !ddl_changed) {
    spdlog::debug(
        "mvcc_gc_skipped trigger=background global_ts={} safe_gc_ts={} "
        "ddl_delete_gen={}",
        current_global_ts, safe_gc_ts, current_ddl_gen);
    GcStats skipped{};
    skipped.safe_gc_ts = safe_gc_ts;
    return skipped;
  }

  const auto t0 = std::chrono::steady_clock::now();

  // Reclaim eligible persistent deferred drops (`drop_ts <= safe_gc_ts`)
  // strictly BEFORE `MvccGc::RunOnce(...)` so `RocksEngine::CompactData()`
  // immediately compacts away the newly emitted `DeleteRange` tombstones and
  // SST files in the same sweep.
  auto drop_reclaim_res = catalog_->ReclaimDeferredDrops(safe_gc_ts);
  if (!drop_reclaim_res.ok()) {
    const double fail_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0)
            .count();
    spdlog::warn(
        "deferred_drop_reclaim_failed trigger={} safe_gc_ts={} "
        "elapsed_ms={:.2f} sqlstate={} msg=\"{}\"",
        trigger, safe_gc_ts, fail_ms,
        SqlStateCode(drop_reclaim_res.status().sql_state()),
        drop_reclaim_res.status().message());
    return drop_reclaim_res.status();
  }
  const size_t reclaimed_drops = drop_reclaim_res.value();

  // Capture `ddl_delete_gen` AFTER `ReclaimDeferredDrops()` emits its
  // `DeleteRange` tombstones so this same compaction sweep absorbs them
  // without triggering a redundant follow-up compaction on the next tick.
  const uint64_t post_reclaim_ddl_gen = engine_->ddl_delete_gen();

  // Because RocksDB's `full_history_ts_low` drops entries strictly `< ts_low`,
  // advance the idle watermark by +1 when no active transaction pins
  // `safe_gc_ts` so tombstones and deferred-drop `DeleteRange`s written at
  // `ts == safe_gc_ts` are physically reclaimed in this same sweep.
  const uint64_t gc_ts_low = txn_manager_->TryAdvanceIdleWatermarkForGc(
      safe_gc_ts, /*force_bump=*/reclaimed_drops > 0);

  // Compaction writes immutable SSTs and MANIFEST entries atomically without
  // issuing WAL fsyncs, avoiding writer stalls. Background ticks pass
  // `&gc_cancel_requested_` so `~Database()` aborts promptly.
  std::atomic<bool>* cancel_flag =
      (trigger == "background") ? &gc_cancel_requested_ : nullptr;
  auto res = MvccGc::RunOnce(engine_.get(), gc_ts_low, cancel_flag);
  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t0)
          .count();

  if (!res.ok()) {
    if (trigger == "background" &&
        gc_cancel_requested_.load(std::memory_order_acquire) &&
        res.status().sql_state() == SqlState::QUERY_CANCELED) {
      spdlog::debug(
          "mvcc_gc_canceled_on_shutdown safe_gc_ts={} elapsed_ms={:.2f}",
          gc_ts_low, elapsed_ms);
      return res.status();
    }
    spdlog::warn(
        "mvcc_gc_failed trigger={} safe_gc_ts={} elapsed_ms={:.2f} "
        "sqlstate={} msg=\"{}\"",
        trigger, gc_ts_low, elapsed_ms, SqlStateCode(res.status().sql_state()),
        res.status().message());
    return res.status();
  }

  // Advance tracked watermarks ONLY after `ReclaimDeferredDrops()` and
  // `RunOnce()` both succeed. Recording `gc_ts_low` (including any idle +1
  // bump) prevents an idle background GC tick from re-triggering on its own
  // watermark advancement.
  last_gc_global_ts_ =
      std::max(last_gc_global_ts_, std::max(current_global_ts, gc_ts_low));
  last_gc_safe_ts_ = std::max(last_gc_safe_ts_, gc_ts_low);
  last_gc_ddl_gen_ = std::max(last_gc_ddl_gen_, post_reclaim_ddl_gen);

  const GcStats& stats = res.value();
  const bool reclaimed = (reclaimed_drops > 0 || safe_ts_advanced);

  // Explicit VACUUM or background sweeps that advanced the GC watermark or
  // reclaimed deferred drops log at INFO; no-op background ticks stay at DEBUG.
  if (trigger == "vacuum" || reclaimed) {
    spdlog::info(
        "mvcc_gc trigger={} safe_gc_ts={} reclaimed_drops={} elapsed_ms={:.2f}",
        trigger, stats.safe_gc_ts, reclaimed_drops, elapsed_ms);
  } else {
    spdlog::debug(
        "mvcc_gc trigger={} safe_gc_ts={} elapsed_ms={:.2f}",
        trigger, stats.safe_gc_ts, elapsed_ms);
  }

  return res;
}

void Database::StartGcThread() {
  if (config_.gc_interval_ms == 0) {
    return;
  }

  gc_thread_ = std::thread([this]() { GcLoop(); });
}

void Database::StopGcThread() {
  {
    std::lock_guard<std::mutex> lock(gc_cv_mu_);
    gc_stop_ = true;
    gc_cancel_requested_.store(true, std::memory_order_release);
  }

  // Wake any sleeping `wait_for` immediately without holding `gc_run_mu_`,
  // avoiding any lock-order cycle with `GcLoop()` -> `RunVacuum()`.
  gc_cv_.notify_all();

  if (gc_thread_.joinable()) {
    gc_thread_.join();
  }
}

void Database::GcLoop() {
  const auto interval = std::chrono::milliseconds(
      std::min(config_.gc_interval_ms, kMaxGcWaitIntervalMs));

  while (true) {
    {
      std::unique_lock<std::mutex> lock(gc_cv_mu_);
      if (gc_cv_.wait_for(lock, interval, [this]() { return gc_stop_; })) {
        return;
      }
    }

    // Release `gc_cv_mu_` before invoking `RunVacuumInternal()` (`gc_run_mu_`)
    // so `StopGcThread()` can never deadlock waiting on an active sweep.
    (void)RunVacuumInternal("background");
  }
}

Result<AutoAnalyzeStats> Database::RunAutoAnalyzeOnce() {
  return RunAutoAnalyzeInternal("manual");
}

Result<AutoAnalyzeStats> Database::RunAutoAnalyzeInternal(
    std::string_view trigger) {
  std::lock_guard<std::mutex> run_lock(auto_analyze_run_mu_);

  AutoAnalyzeStats summary;
  const std::vector<uint32_t> due_tables = catalog_->GetTablesDueForAutoAnalyze(
      config_.auto_analyze_threshold, config_.auto_analyze_scale_factor);
  if (due_tables.empty()) {
    return summary;
  }

  LockManager* lock_mgr = txn_manager_->lock_manager();
  const auto t0 = std::chrono::steady_clock::now();

  for (uint32_t tid : due_tables) {
    if (auto_analyze_stop_.load(std::memory_order_relaxed)) {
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
      const std::string sch_key =
          LockManager::EncodeSchemaMdlKey(schema_name);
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

    // Snapshot committed mutation count STRICTLY BEFORE `txn_manager_->Begin()`!
    // Because `TxnManager` completes the commit watermark before firing the
    // post-commit mutation callback, every commit counted in `observed_mods` is
    // guaranteed visible in the snapshot we open next, while concurrent DML
    // commits arriving after `Begin()` can never be masked out.
    const uint64_t observed_mods =
        catalog_->SnapshotTableModificationCount(tid);

    // Open a short-lived `READ_ONLY` `REPEATABLE_READ` snapshot strictly for
    // Phase 1 (MVCC scan + reservoir sampling). CRITICAL (Phase 6.4a H9-a):
    // do NOT pass `owner_id` to `Begin()`! Keeping MDL owned exclusively by
    // `owner_guard` (`ScopedOwnerRelease`) lets us commit and destroy `txn`
    // immediately after `ScanAndSampleTable()` — unpinning MVCC GC before
    // CPU-bound histogram/MCV construction and synchronous WAL stats fsync —
    // while `SHARE_UPDATE_EXCLUSIVE` MDL remains held through
    // `UpdateTableStats()`.
    std::unique_ptr<Transaction> txn = txn_manager_->Begin(
        IsolationLevel::REPEATABLE_READ, AccessMode::READ_ONLY,
        /*deferrable=*/false, /*session_pid=*/0);
    if (!txn) {
      continue;
    }

    auto sample_res = ScanAndSampleTable(*txn, *table, /*exec_ctx=*/nullptr,
                                         &auto_analyze_stop_);
    if (!sample_res.ok()) {
      txn_manager_->Abort(txn.get());
      txn.reset();
      if (sample_res.status().sql_state() == SqlState::QUERY_CANCELED) {
        break;
      }
      spdlog::warn("auto_analyze_table_failed table_id={} table={} reason=\"{}\"",
                   tid, table->table_name, sample_res.status().message());
      continue;
    }

    // Immediately unpin our MVCC snapshot in `ActiveTxnRegistry` before
    // CPU-bound MCV/histogram building and synchronous WAL persistence.
    if (Status commit_st = txn_manager_->Commit(txn.get()); !commit_st.ok()) {
      txn_manager_->Abort(txn.get());
      txn.reset();
      spdlog::warn(
          "auto_analyze_commit_failed table_id={} table={} reason=\"{}\"", tid,
          table->table_name, commit_st.message());
      continue;
    }
    txn.reset();

    auto stats_res = BuildTableStatsFromSample(
        *table, std::move(sample_res.value()), /*exec_ctx=*/nullptr,
        &auto_analyze_stop_);
    if (!stats_res.ok()) {
      if (stats_res.status().sql_state() == SqlState::QUERY_CANCELED) {
        break;
      }
      spdlog::warn("auto_analyze_build_failed table_id={} table={} reason=\"{}\"",
                   tid, table->table_name, stats_res.status().message());
      continue;
    }

    // Background / `RunAutoAnalyzeOnce` stats refreshes always persist fresh
    // statistics into `stats_by_table_id_`, while bumping `stats_versions_`
    // strictly when table row count or column distributions changed materially
    // (Phase 6.2 H5.4) so steady-state OLTP workloads avoid plan-cache thrash.
    if (Status upd_st = catalog_->UpdateTableStats(
            stats_res.value(), observed_mods, /*force_bump_version=*/false);
        !upd_st.ok()) {
      spdlog::warn(
          "auto_analyze_persist_failed table_id={} table={} reason=\"{}\"", tid,
          table->table_name, upd_st.message());
      continue;
    }

    ++summary.tables_analyzed;
  }

  if (summary.tables_analyzed > 0 || summary.tables_skipped_locked > 0) {
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0)
            .count();
    spdlog::info(
        "auto_analyze trigger={} checked={} analyzed={} skipped_locked={} "
        "elapsed_ms={:.2f}",
        trigger, summary.tables_checked, summary.tables_analyzed,
        summary.tables_skipped_locked, elapsed_ms);
  }

  return summary;
}

void Database::StartAutoAnalyzeThread() {
  if (config_.auto_analyze_interval_ms == 0) {
    return;
  }

  auto_analyze_thread_ = std::thread([this]() { AutoAnalyzeLoop(); });
}

void Database::StopAutoAnalyzeThread() {
  {
    std::lock_guard<std::mutex> lock(auto_analyze_cv_mu_);
    auto_analyze_stop_.store(true, std::memory_order_release);
  }

  auto_analyze_cv_.notify_all();

  if (auto_analyze_thread_.joinable()) {
    auto_analyze_thread_.join();
  }
}

void Database::AutoAnalyzeLoop() {
  const auto interval = std::chrono::milliseconds(
      std::min(config_.auto_analyze_interval_ms, kMaxGcWaitIntervalMs));

  while (true) {
    {
      std::unique_lock<std::mutex> lock(auto_analyze_cv_mu_);
      if (auto_analyze_cv_.wait_for(lock, interval, [this]() {
            return auto_analyze_stop_.load(std::memory_order_acquire);
          })) {
        return;
      }
    }

    (void)RunAutoAnalyzeInternal("background");
  }
}

}  // namespace rocksql
