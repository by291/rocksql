// =============================================================================
// server/database.cpp — Embedded RockSQL Database Lifecycle & Session Factory
// =============================================================================

#include "server/database.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <utility>

#include "catalog/catalog.hpp"
#include "server/session.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

// Cap `wait_for` duration to 365 days so extreme `gc_interval_ms` values near
// `UINT64_MAX` cannot overflow `steady_clock::duration` inside libc++/libstdc++.
constexpr uint64_t kMaxGcWaitIntervalMs = uint64_t{365} * 24 * 3600 * 1000;

}  // namespace

Database::Database(DbConfig config, std::unique_ptr<RocksEngine> engine,
                   std::unique_ptr<TxnManager> txn_manager,
                   std::unique_ptr<Catalog> catalog) noexcept
    : config_(std::move(config)),
      engine_(std::move(engine)),
      txn_manager_(std::move(txn_manager)),
      catalog_(std::move(catalog)) {}

Database::~Database() {
  // Explicitly join the background GC worker BEFORE `catalog_`, `txn_manager_`,
  // and `engine_` member destructors run (C++ destroys members after the
  // destructor body completes, in reverse declaration order).
  StopGcThread();
}

Result<std::unique_ptr<Database>> Database::Open(const DbConfig& config) {
  auto engine_res = RocksEngine::Open(config.data_dir);
  if (!engine_res.ok()) {
    return engine_res.status();
  }
  std::unique_ptr<RocksEngine> engine = std::move(engine_res).value();

  auto txn_manager =
      std::make_unique<TxnManager>(engine.get(), config.sync_wal);
  if (!txn_manager->init_status().ok()) {
    return txn_manager->init_status();
  }

  auto catalog_res = Catalog::Load(engine.get(), config.sync_wal);
  if (!catalog_res.ok()) {
    return catalog_res.status();
  }
  std::unique_ptr<Catalog> catalog = std::move(catalog_res).value();

  auto db = std::unique_ptr<Database>(new Database(
      config, std::move(engine), std::move(txn_manager), std::move(catalog)));

  // Launch background GC only after all owned subsystems are fully constructed.
  db->StartGcThread();
  return db;
}

std::unique_ptr<Session> Database::CreateSession() {
  return std::make_unique<Session>(this);
}

Result<GcStats> Database::RunVacuum() {
  // Serialize with the background GC loop so two sweeps never overlap or issue
  // duplicate delete batches against `cf_data`.
  std::lock_guard<std::mutex> lock(gc_run_mu_);

  const uint64_t safe_gc_ts = txn_manager_->OldestActiveReadTs();

  // `sync_wal = false`: GC deletions are idempotent storage cleanup of already-
  // dead versions, so omitting per-sweep fsync avoids stalling writers while
  // preserving correctness on crash recovery.
  return MvccGc::RunOnce(engine_.get(), safe_gc_ts, /*sync_wal=*/false);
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

    // Release `gc_cv_mu_` before invoking `RunVacuum()` (`gc_run_mu_`) so
    // `StopGcThread()` can never deadlock waiting on an active sweep.
    auto res = RunVacuum();
    if (!res.ok()) {
      spdlog::warn("Background MVCC GC sweep failed: {}",
                   res.status().message());
    }
  }
}

}  // namespace rocksql
