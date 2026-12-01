// =============================================================================
// server/database.cpp — Embedded RockSQL Database Lifecycle & Session Factory
// =============================================================================

#include "server/database.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <utility>

#include "catalog/catalog.hpp"
#include "execution/memory_manager.hpp"
#include "server/session.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/spill_store.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

// Cap `wait_for` duration to 365 days so extreme `gc_interval_ms` values near
// `UINT64_MAX` cannot overflow `steady_clock::duration` inside libc++/libstdc++.
constexpr uint64_t kMaxGcWaitIntervalMs = uint64_t{365} * 24 * 3600 * 1000;

}  // namespace

Database::Database(DbConfig config, std::string spill_dir,
                   std::unique_ptr<RocksEngine> engine,
                   std::unique_ptr<MemoryManager> memory_manager,
                   std::unique_ptr<TxnManager> txn_manager,
                   std::unique_ptr<SessionRegistry> session_registry,
                   std::unique_ptr<Catalog> catalog) noexcept
    : config_(std::move(config)),
      spill_dir_(std::move(spill_dir)),
      engine_(std::move(engine)),
      memory_manager_(std::move(memory_manager)),
      txn_manager_(std::move(txn_manager)),
      session_registry_(std::move(session_registry)),
      catalog_(std::move(catalog)) {}

Database::~Database() {
  // Explicitly join the background GC worker BEFORE `catalog_`,
  // `session_registry_`, `txn_manager_`, and `engine_` member destructors run
  // (C++ destroys members after the destructor body completes, in reverse
  // declaration order).
  StopGcThread();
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

  auto engine_res = RocksEngine::Open(normalized.data_dir);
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
      txn_buffer_config);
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

  auto memory_manager =
      std::make_unique<MemoryManager>(normalized.max_query_memory_bytes);

  const size_t table_count = catalog->ListTables().size();
  const uint64_t recovered_ts = txn_manager->CurrentTimestamp();

  auto db = std::unique_ptr<Database>(new Database(
      normalized, spill_dir, std::move(engine), std::move(memory_manager),
      std::move(txn_manager), std::move(session_registry), std::move(catalog)));

  // Launch background GC only after all owned subsystems are fully constructed.
  db->StartGcThread();

  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t0)
          .count();
  spdlog::info(
      "database_opened data_dir=\"{}\" tables={} global_ts={} sync_wal={} "
      "gc_interval_ms={} group_commit_delay_us={} "
      "group_commit_max_batch_size={} group_commit_max_batch_bytes={} "
      "elapsed_ms={:.2f}",
      config.data_dir, table_count, recovered_ts, config.sync_wal,
      config.gc_interval_ms, config.group_commit_delay_us,
      config.group_commit_max_batch_size, config.group_commit_max_batch_bytes,
      elapsed_ms);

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

Result<GcStats> Database::RunVacuum() { return RunVacuumInternal("vacuum"); }

Result<GcStats> Database::RunVacuumInternal(std::string_view trigger) {
  // Serialize with the background GC loop so two sweeps never overlap or issue
  // duplicate compactions against `cf_data`.
  std::lock_guard<std::mutex> lock(gc_run_mu_);

  const uint64_t current_global_ts = txn_manager_->CurrentTimestamp();
  const uint64_t safe_gc_ts = txn_manager_->OldestActiveReadTs();
  const std::shared_ptr<GcState> gc_state = engine_->gc_state();
  // `acquire` load pairs with `release` increments in
  // `RocksEngine::NotifyDataRangeDeleted()` after DDL `DeleteRange` commits.
  const uint64_t current_ddl_gen =
      gc_state ? gc_state->ddl_delete_gen.load(std::memory_order_acquire) : 0;

  // Idle-zero-I/O fast path for background `GcLoop()` ticks: when no new
  // commits, active-snapshot advances, DDL range-deletes, or newly reclaimable
  // deferred physical drops exist since the last successful sweep, skip
  // compaction completely so an idle DB incurs strictly zero RocksDB
  // read/write I/O. Explicit `VACUUM` (`trigger != "background"`) always
  // executes unconditionally.
  const bool has_reclaimable_drops =
      catalog_->HasReclaimableDeferredDrops(safe_gc_ts);
  if (trigger == "background" && current_global_ts <= last_gc_global_ts_ &&
      safe_gc_ts <= last_gc_safe_ts_ &&
      current_ddl_gen <= last_gc_ddl_gen_ && !has_reclaimable_drops) {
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

  // `sync_wal = false`: compaction writes immutable SSTs and MANIFEST entries
  // atomically without issuing WAL fsyncs, avoiding writer stalls.
  auto res = MvccGc::RunOnce(engine_.get(), safe_gc_ts, /*sync_wal=*/false);
  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t0)
          .count();

  if (!res.ok()) {
    spdlog::warn(
        "mvcc_gc_failed trigger={} safe_gc_ts={} elapsed_ms={:.2f} "
        "sqlstate={} msg=\"{}\"",
        trigger, safe_gc_ts, elapsed_ms, SqlStateCode(res.status().sql_state()),
        res.status().message());
    return res.status();
  }

  // Advance tracked watermarks ONLY after `ReclaimDeferredDrops()` and
  // `RunOnce()` both succeed, using the pre-sweep snapshots so any
  // commit/snapshot-release/DDL that occurred while compaction was running is
  // picked up on the next background tick.
  last_gc_global_ts_ = std::max(last_gc_global_ts_, current_global_ts);
  last_gc_safe_ts_ = std::max(last_gc_safe_ts_, safe_gc_ts);
  last_gc_ddl_gen_ = std::max(last_gc_ddl_gen_, current_ddl_gen);

  const GcStats& stats = res.value();
  const bool reclaimed =
      (reclaimed_drops > 0 || stats.versions_deleted > 0 ||
       stats.tombstones_deleted > 0);

  // Explicit VACUUM or background sweeps that actually reclaimed dead data
  // log at INFO; no-op background ticks stay at DEBUG to avoid idle log noise.
  if (trigger == "vacuum" || reclaimed) {
    spdlog::info(
        "mvcc_gc trigger={} safe_gc_ts={} reclaimed_drops={} keys_scanned={} "
        "versions_deleted={} tombstones_deleted={} elapsed_ms={:.2f}",
        trigger, stats.safe_gc_ts, reclaimed_drops, stats.keys_scanned,
        stats.versions_deleted, stats.tombstones_deleted, elapsed_ms);
  } else {
    spdlog::debug(
        "mvcc_gc trigger={} safe_gc_ts={} keys_scanned={} "
        "versions_deleted=0 tombstones_deleted=0 elapsed_ms={:.2f}",
        trigger, stats.safe_gc_ts, stats.keys_scanned, elapsed_ms);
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

}  // namespace rocksql
