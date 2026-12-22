// =============================================================================
// columnar/columnar_manager.cpp — Per-Database PAX Columnar Replica Manager
// =============================================================================

#include "columnar/columnar_manager.hpp"

#include "common/obs/logging.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <limits>
#include <thread>
#include <unordered_set>
#include <utility>

#include "catalog/catalog.hpp"
#include "catalog/deferred_drop_queue.hpp"
#include "catalog/pax_segment_ledger.hpp"
#include "common/base/atomic_file.hpp"
#include "common/obs/blocking_wait_scope.hpp"
#include "common/obs/session_activity.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "runtime/memory_pool.hpp"
#include "storage/key_codec.hpp"
#include "storage/storage_access.hpp"
#include "storage/toast_codec.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

void RemoveDirectoryContents(const fs::path& dir) noexcept {
  std::error_code ec;
  if (!fs::exists(dir, ec)) {
    return;
  }
  for (const auto& entry : fs::directory_iterator(dir, ec)) {
    if (ec) {
      break;
    }
    fs::remove_all(entry.path(), ec);
  }
}

}  // namespace

// =============================================================================
// Construction, Teardown & Directory Layout
// =============================================================================

ColumnarManager::ColumnarManager(StorageAccess* storage, TxnManager* txn_mgr,
                                 Catalog* catalog, RootMemoryPool* memory_pool,
                                 CooperativeScheduler* scheduler,
                                 ColumnarManagerConfig config)
    : storage_(storage),
      txn_mgr_(txn_mgr),
      catalog_(catalog),
      memory_pool_(memory_pool),
      scheduler_(scheduler),
      config_(config),
      enable_ts_codecs_(config.enable_ts_codecs),
      sync_driver_(
          scheduler, (scheduler != nullptr) ? scheduler->NextFairKey() : 0u,
          (scheduler != nullptr) ? scheduler->NextFairKey() : 0u,
          [this]() {
            if (Status st = SyncAllNow(); !st.ok()) {
              if (st.sql_state() != SqlState::QUERY_CANCELED) {
                RSQL_LOG(COLUMNAR, WARN, "columnar_sync_pass_error",
                         KV("sqlstate", st.sql_state()),
                         KV("msg", st.message()));
              }
            }
          },
          [this](uint64_t safe_gc_ts) {
            if (Status st =
                    CompactEligible(safe_gc_ts, /*schedule_async=*/false);
                !st.ok() && st.sql_state() != SqlState::QUERY_CANCELED) {
              RSQL_LOG(COLUMNAR, WARN, "columnar_compaction_error",
                       KV("safe_gc_ts", safe_gc_ts), KV("msg", st.message()));
            }
          }) {}

ColumnarManager::~ColumnarManager() noexcept {
  Stop();
}

std::string ColumnarManager::ColumnarRootDir() const {
  if (storage_ == nullptr || storage_->data_dir().empty()) {
    return {};
  }
  return (fs::path(storage_->data_dir()) / "columnar").string();
}

std::string ColumnarManager::ReplicaDirPath(uint64_t replica_id) const {
  const std::string root = ColumnarRootDir();
  if (root.empty()) {
    return {};
  }
  return (fs::path(root) / ("r_" + std::to_string(replica_id))).string();
}

std::filesystem::path ColumnarManager::ArtifactDirPath(
    uint64_t artifact_id) const {
  return fs::path(ReplicaDirPath(artifact_id));
}

void ColumnarManager::Stop() noexcept {
  // Drain all in-flight cooperative sync/compaction workers first so no
  // background task can observe or race with detached replica handles below.
  sync_driver_.StopAndDrain();

  std::vector<std::shared_ptr<ColumnarReplica>> old_replicas;
  {
    std::unique_lock<std::shared_mutex> lock(registry_mu_);
    old_replicas.reserve(replicas_by_table_.size());
    for (auto& [_, rep] : replicas_by_table_) {
      if (rep != nullptr) {
        rep->MarkDropping();
        old_replicas.push_back(std::move(rep));
      }
    }
    replicas_by_table_.clear();
    retired_replica_ids_.clear();
    retired_replica_order_.clear();
    dropped_table_ids_.clear();
    active_replica_count_.store(0, std::memory_order_release);
  }

  for (const std::shared_ptr<ColumnarReplica>& rep : old_replicas) {
    rep->StopAndDetach();
  }

  // Release cached authoritative ledger readers so file descriptors and
  // `COLUMNAR_CACHE` accounting return cleanly to `0` before pool teardown.
  {
    std::unique_lock<std::shared_mutex> lock(ledger_readers_mu_);
    ledger_readers_.clear();
  }
}

// =============================================================================
// Zero-WAL Startup Recovery
// =============================================================================

Status ColumnarManager::RecoverOnOpen() {
  if (storage_ == nullptr || txn_mgr_ == nullptr || catalog_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ColumnarManager::RecoverOnOpen: missing dependency");
  }

  // ---------------------------------------------------------------------------
  // Step A: Reclaim all pre-crash retired authoritative ledger segments.
  // At startup zero historical MVCC snapshots exist, so every entry with
  // `retired_commit_ts > 0` can be deleted from `cf_sys` and unlinked safely.
  // ---------------------------------------------------------------------------
  PaxSegmentLedger* ledger = catalog_->pax_segment_ledger();
  if (ledger != nullptr) {
    auto unlink_cb = [this](uint64_t artifact_id, uint64_t segment_id,
                            std::string_view pax_filename) {
      EvictLedgerReader(artifact_id, segment_id);
      const std::string dir = ReplicaDirPath(artifact_id);
      if (dir.empty() || pax_filename.empty()) {
        return;
      }
      std::error_code ec;
      fs::remove(fs::path(dir) / std::string(pax_filename), ec);
    };
    auto reclaim_res = ledger->ReclaimRetiredSegments(
        /*safe_gc_ts=*/0, unlink_cb, /*reclaim_all_retired=*/true);
    if (!reclaim_res.ok()) {
      return reclaim_res.status();
    }
  }

  // ---------------------------------------------------------------------------
  // Step B: Collect all live replica IDs, live authoritative ledger artifact
  // IDs (`table->pax_ledger_artifact_id != 0` UNION remaining ledger entries),
  // AND pending `DeferredDropQueue` `COLUMNAR_REPLICA` artifacts so Step D's
  // orphan sweep never deletes a live ledger dir or an artifact awaiting
  // MVCC-safe deferred reclamation.
  // ---------------------------------------------------------------------------
  const std::vector<std::shared_ptr<const TableCatalogEntry>> tables =
      catalog_->ListTables();

  std::unordered_set<uint64_t> owned_replica_ids;
  std::unordered_set<uint64_t> live_ledger_artifact_ids;
  std::unordered_set<uint64_t> pending_drop_artifact_ids;
  std::vector<std::shared_ptr<const TableCatalogEntry>> ready_tables;
  for (const auto& table : tables) {
    if (table == nullptr) {
      continue;
    }
    if (table->HasReadyColumnarReplica()) {
      owned_replica_ids.insert(table->columnar_replica->replica_id);
      ready_tables.push_back(table);
    }
    if (table->pax_ledger_artifact_id != 0) {
      live_ledger_artifact_ids.insert(table->pax_ledger_artifact_id);
    }
  }
  if (ledger != nullptr) {
    for (uint64_t aid : ledger->GetAllArtifactIds()) {
      if (aid != 0) {
        live_ledger_artifact_ids.insert(aid);
      }
    }
  }
  if (DeferredDropQueue* drop_q = catalog_->deferred_drop_queue();
      drop_q != nullptr) {
    for (uint64_t aid : drop_q->CollectPendingSidecarArtifacts(
             SidecarKind::COLUMNAR_REPLICA)) {
      if (aid != 0) {
        pending_drop_artifact_ids.insert(aid);
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Step C: Fail-closed verification of all active authoritative ledger
  // segments + orphan `.pax` / `.tmp*` sweep inside each ledger artifact dir.
  // ---------------------------------------------------------------------------
  if (ledger != nullptr) {
    for (uint64_t artifact_id : live_ledger_artifact_ids) {
      const std::vector<PaxLedgerEntry> entries =
          ledger->GetAllEntries(artifact_id);
      std::unordered_set<std::string> expected_filenames;
      expected_filenames.reserve(entries.size());

      for (const PaxLedgerEntry& entry : entries) {
        if (entry.retired_commit_ts != 0) {
          continue;
        }
        expected_filenames.insert(entry.pax_filename);
        auto reader_res = OpenOrGetLedgerReader(
            entry.artifact_id, entry.segment_id, entry.pax_filename);
        if (!reader_res.ok()) {
          RSQL_LOG(COLUMNAR, ERROR, "columnar_ledger_recovery_corrupt_segment",
                   KV("artifact_id", entry.artifact_id),
                   KV("segment_id", entry.segment_id),
                   KV("filename", entry.pax_filename),
                   KV("msg", reader_res.status().message()));
          return Status::Errorf(SqlState::DATA_CORRUPTED,
                                "missing or corrupt authoritative PAX segment "
                                "{} (artifact_id={}, "
                                "segment_id={}): {}",
                                entry.pax_filename, entry.artifact_id,
                                entry.segment_id,
                                reader_res.status().message());
        }
      }

      // Sweep orphan `.pax` and `.tmp*` files left by pre-WAL `SIGKILL` or
      // aborted transactions inside `<data_dir>/columnar/r_<artifact_id>/`.
      // Defensively skip sweeping `.pax` files if `artifact_id` is also owned
      // by a live replica so replica segments can never be misclassified.
      const std::string dir_str = ReplicaDirPath(artifact_id);
      if (!dir_str.empty() && !owned_replica_ids.contains(artifact_id)) {
        std::error_code ec;
        const fs::path dir_path(dir_str);
        if (fs::exists(dir_path, ec) && !ec && fs::is_directory(dir_path, ec) &&
            !ec) {
          // Collect matching paths before unlinking to avoid mutating the
          // directory stream while `fs::directory_iterator` is active.
          std::vector<fs::path> to_remove;
          fs::directory_iterator it(dir_path, ec);
          for (; !ec && it != fs::directory_iterator(); it.increment(ec)) {
            std::error_code entry_ec;
            if (!it->is_regular_file(entry_ec) || entry_ec) {
              continue;
            }
            const std::string name = it->path().filename().string();
            const bool is_tmp = (name.find(".tmp") != std::string::npos);
            const bool is_pax = (name.size() >= 4 &&
                                 name.compare(name.size() - 4, 4, ".pax") == 0);
            if (is_tmp || (is_pax && !expected_filenames.contains(name))) {
              to_remove.push_back(it->path());
            }
          }
          for (const fs::path& p : to_remove) {
            std::error_code rm_ec;
            fs::remove(p, rm_ec);
          }
        }
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Step D: Sweep stray `.tmp*` entries and unowned `r_<id>` directories in
  // `<data_dir>/columnar/` via shared `atomic_file` helpers (retaining
  // `owned_replica_ids`, `live_ledger_artifact_ids`, AND
  // `pending_drop_artifact_ids`), then sweep `.tmp*` files inside live dirs.
  // ---------------------------------------------------------------------------
  const std::string root_str = ColumnarRootDir();
  if (!root_str.empty()) {
    const fs::path root_path(root_str);
    auto is_live_dir_id = [&](uint64_t id) {
      return owned_replica_ids.contains(id) ||
             live_ledger_artifact_ids.contains(id) ||
             pending_drop_artifact_ids.contains(id);
    };
    (void)atomic_file::SweepOrphanPrefixDirs(root_path, "r_", is_live_dir_id);

    for (uint64_t rid : owned_replica_ids) {
      (void)atomic_file::SweepTempFiles(ReplicaDirPath(rid));
    }
    for (uint64_t aid : live_ledger_artifact_ids) {
      if (!owned_replica_ids.contains(aid)) {
        (void)atomic_file::SweepTempFiles(ReplicaDirPath(aid));
      }
    }
  }

  ChangeStream* change_stream = txn_mgr_->change_stream();
  const uint64_t full_history_ts_low = storage_->FullHistoryTsLow();

  // Step 2: Recover every table with a `READY` columnar replica.
  for (const auto& table : ready_tables) {
    const ColumnarReplicaRuntime& runtime = *table->columnar_replica;
    const ColumnarStorageOptions col_opts =
        table->columnar_options.value_or(ColumnarStorageOptions{});
    const std::string replica_dir = ReplicaDirPath(runtime.replica_id);
    const uint32_t sid = table->effective_storage_id();

    // Dekker fence: subscribe `ChangeStream` strictly BEFORE sampling
    // `recovered_ts = txn_mgr_->CurrentTimestamp()` so every post-recovery
    // commit is captured cleanly in the live subscription.
    ChangeStream::Subscription sub;
    if (change_stream != nullptr) {
      sub = change_stream->Subscribe({table->table_id});
    }
    const uint64_t recovered_ts = txn_mgr_->CurrentTimestamp();

    auto loaded_res = TryLoadAndValidateReplicaDir(replica_dir, table);
    bool valid_manifest = loaded_res.ok();
    bool logged_rebuild_cause = false;
    if (!loaded_res.ok()) {
      // Missing or corrupted manifest / PAX XXH3 checksum failure: log at
      // ERROR before falling through to Branch 3 full snapshot rebuild so disk
      // corruption is never masked by automatic self-healing.
      RSQL_LOG(COLUMNAR, ERROR, "columnar_recovery_corrupt_replica_dir",
               KV("table_id", table->table_id),
               KV("replica_id", runtime.replica_id), KV("dir", replica_dir),
               KV("sqlstate", loaded_res.status().sql_state()),
               KV("msg", loaded_res.status().message()));
      logged_rebuild_cause = true;
    } else {
      const ColumnarManifest& m = loaded_res.value().manifest;
      if (m.storage_id != sid || m.applied_ts > recovered_ts) {
        const char* reason =
            (m.storage_id != sid) ? "storage_id_mismatch" : "applied_ts_ahead";
        RSQL_LOG(COLUMNAR, WARN, "columnar_recovery_rebuild_required",
                 KV("table_id", table->table_id),
                 KV("replica_id", runtime.replica_id), KV("reason", reason),
                 KV("manifest_storage_id", m.storage_id),
                 KV("expected_storage_id", sid), KV("applied_ts", m.applied_ts),
                 KV("recovered_ts", recovered_ts));
        valid_manifest = false;
        logged_rebuild_cause = true;
      }
    }

    if (valid_manifest &&
        loaded_res.value().manifest.applied_ts == recovered_ts) {
      // Branch 1: Manifest is completely up to date — zero replay needed!
      OpenedReplicaState state = std::move(loaded_res).value();
      auto replica = std::make_shared<ColumnarReplica>(
          runtime, table->table_id, sid, table->schema_name, table->table_name,
          replica_dir, col_opts, std::move(state.segments),
          std::make_shared<DeltaStore>(memory_pool_), state.manifest.applied_ts,
          recovered_ts, state.manifest.next_segment_id,
          state.manifest.generation, std::move(sub), memory_pool_,
          &enable_ts_codecs_, artifact_io_gate_);
      RegisterReplica(std::move(replica));
      continue;
    }

    const uint64_t loaded_applied_ts =
        valid_manifest ? loaded_res.value().manifest.applied_ts : 0;

    if (valid_manifest && loaded_applied_ts < recovered_ts &&
        loaded_applied_ts + 1 >= full_history_ts_low) {
      // Branch 2: Zero-WAL incremental tail replay `(applied_ts, recovered_ts]`
      // directly from RocksDB UDT `cf_data` via `ForEachRawDataDeltaInRange`.
      OpenedReplicaState state = std::move(loaded_res).value();
      const uint64_t old_applied_ts = state.manifest.applied_ts;

      auto replica = std::make_shared<ColumnarReplica>(
          runtime, table->table_id, sid, table->schema_name, table->table_name,
          replica_dir, col_opts, std::move(state.segments),
          std::make_shared<DeltaStore>(memory_pool_), old_applied_ts,
          old_applied_ts, state.manifest.next_segment_id,
          state.manifest.generation, std::move(sub), memory_pool_,
          &enable_ts_codecs_, artifact_io_gate_);

      Status tail_st = ReplayDeltaTailIntoReplica(
          replica, table, old_applied_ts + 1, recovered_ts);
      if (tail_st.ok()) {
        replica->AdvanceVisibleTs(recovered_ts);
        tail_st = replica->FlushDelta(table, storage_);
      }

      if (tail_st.ok()) {
        RegisterReplica(std::move(replica));
        RSQL_LOG(COLUMNAR, INFO, "columnar_recovery_tail_replay",
                 KV("table_id", table->table_id),
                 KV("replica_id", runtime.replica_id),
                 KV("from_ts", old_applied_ts), KV("to_ts", recovered_ts));
        continue;
      }

      // If incremental replay encountered any error, fall through to a clean
      // full snapshot rebuild rather than leaving a partial replica.
      RSQL_LOG(
          COLUMNAR, WARN, "columnar_recovery_tail_replay_failed",
          KV("table_id", table->table_id), KV("replica_id", runtime.replica_id),
          KV("reason", tail_st.message()), KV("falling_back_to_rebuild", true));
      logged_rebuild_cause = true;
      // Re-subscribe cleanly since `sub` was moved into `replica`.
      replica->StopAndDetach();
      if (change_stream != nullptr) {
        sub = change_stream->Subscribe({table->table_id});
      } else {
        sub = {};
      }
    }

    // If the manifest was valid on disk but RocksDB MVCC GC already pruned
    // versions past `applied_ts + 1`, record the GC-gap cause at WARN before
    // running a full snapshot rebuild.
    if (!logged_rebuild_cause && valid_manifest) {
      RSQL_LOG(
          COLUMNAR, WARN, "columnar_recovery_rebuild_required",
          KV("table_id", table->table_id), KV("replica_id", runtime.replica_id),
          KV("reason", "gc_history_gap"), KV("applied_ts", loaded_applied_ts),
          KV("full_history_ts_low", full_history_ts_low),
          KV("recovered_ts", recovered_ts));
    }

    // Branch 3: Missing/corrupt manifest, segment checksum failure, storage_id
    // mismatch, or RocksDB GC advanced past `applied_ts + 1` -> rebuild clean
    // `.pax` segments from live RocksDB snapshot at `recovered_ts`.
    const uint64_t rebuild_ts = txn_mgr_->CurrentTimestamp();
    ArtifactIoGate::ScopedWriteGuard io_guard =
        artifact_io_gate_->TryBeginWrite(runtime.replica_id);
    if (!io_guard) {
      continue;
    }
    RemoveDirectoryContents(replica_dir);
    uint64_t next_seg_id = 1;
    auto segs_res = ColumnarReplica::BuildSnapshotSegmentsToDir(
        table, storage_, replica_dir, runtime.replica_id, rebuild_ts,
        &next_seg_id, /*generation=*/1, memory_pool_,
        &sync_driver_.stopped_flag(),
        /*scheduler=*/nullptr, /*cancel_check=*/nullptr, enable_ts_codecs());
    io_guard.Release();
    if (!segs_res.ok()) {
      RSQL_LOG(COLUMNAR, ERROR, "columnar_recovery_rebuild_failed",
               KV("table_id", table->table_id),
               KV("replica_id", runtime.replica_id),
               KV("rebuild_ts", rebuild_ts),
               KV("sqlstate", segs_res.status().sql_state()),
               KV("msg", segs_res.status().message()));
      return segs_res.status();
    }

    auto replica = std::make_shared<ColumnarReplica>(
        runtime, table->table_id, sid, table->schema_name, table->table_name,
        replica_dir, col_opts, std::move(segs_res).value(),
        std::make_shared<DeltaStore>(memory_pool_), rebuild_ts, rebuild_ts,
        next_seg_id, /*generation=*/1, std::move(sub), memory_pool_,
        &enable_ts_codecs_, artifact_io_gate_);
    RegisterReplica(std::move(replica));
    RSQL_LOG(COLUMNAR, INFO, "columnar_recovery_full_rebuild",
             KV("table_id", table->table_id),
             KV("replica_id", runtime.replica_id),
             KV("recovered_ts", rebuild_ts));
  }

  if (ActiveReplicaCount() > 0) {
    WakeSync();
  }

  return Status::Ok();
}

// =============================================================================
// Replica Registry & DDL Lifecycle Hooks
// =============================================================================

std::shared_ptr<ColumnarReplica> ColumnarManager::GetReplica(
    uint32_t table_id) const {
  std::shared_lock<std::shared_mutex> lock(registry_mu_);
  const auto it = replicas_by_table_.find(table_id);
  return (it != replicas_by_table_.end()) ? it->second : nullptr;
}

Status ColumnarManager::OnReplicaCommitted(
    const std::shared_ptr<const TableCatalogEntry>& table) {
  if (table == nullptr || !table->HasReadyColumnarReplica()) {
    return Status::Ok();
  }
  if (storage_ == nullptr || txn_mgr_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ColumnarManager::OnReplicaCommitted: missing storage or txn_mgr");
  }
  if (sync_driver_.IsStopped()) {
    return Status::Ok();
  }

  const ColumnarReplicaRuntime& runtime = *table->columnar_replica;
  const ColumnarStorageOptions col_opts =
      table->columnar_options.value_or(ColumnarStorageOptions{});
  const std::string replica_dir = ReplicaDirPath(runtime.replica_id);
  const uint32_t sid = table->effective_storage_id();

  // Dekker fence: subscribe to `ChangeStream` strictly BEFORE snapshotting
  // RocksDB `cf_data` at `build_ts = sub.attached_visible_ts()`.
  ChangeStream* cs = txn_mgr_->change_stream();
  ChangeStream::Subscription sub;
  uint64_t build_ts = txn_mgr_->CurrentTimestamp();
  if (cs != nullptr) {
    sub = cs->Subscribe({table->table_id});
    build_ts = sub.attached_visible_ts();
  }

  // Guard snapshot directory cleanup and build against concurrent deferred
  // reclamation; if the replica ID was already retired, return cleanly without
  // recreating its unlinked directory.
  ArtifactIoGate::ScopedWriteGuard io_guard =
      artifact_io_gate_->TryBeginWrite(runtime.replica_id);
  if (!io_guard) {
    return Status::Ok();
  }

  // Clear any stale `.pax`/`.del` files if `OnReplicaCommitted` is invoked as
  // a fallback inside an existing prebuilt staging directory.
  RemoveDirectoryContents(replica_dir);

  uint64_t next_seg_id = 1;
  auto segs_res = ColumnarReplica::BuildSnapshotSegmentsToDir(
      table, storage_, replica_dir, runtime.replica_id, build_ts, &next_seg_id,
      /*generation=*/1, memory_pool_, &sync_driver_.stopped_flag(),
      /*scheduler=*/nullptr, /*cancel_check=*/nullptr, enable_ts_codecs());
  if (!segs_res.ok()) {
    std::error_code ec;
    fs::remove_all(replica_dir, ec);
    return segs_res.status();
  }
  io_guard.Release();

  const size_t seg_count = segs_res.value().size();
  auto replica = std::make_shared<ColumnarReplica>(
      runtime, table->table_id, sid, table->schema_name, table->table_name,
      replica_dir, col_opts, std::move(segs_res).value(),
      std::make_shared<DeltaStore>(memory_pool_), build_ts, build_ts,
      next_seg_id,
      /*generation=*/1, std::move(sub), memory_pool_, &enable_ts_codecs_,
      artifact_io_gate_);

  RegisterReplica(std::move(replica));
  WakeSync();

  RSQL_LOG(COLUMNAR, INFO, "columnar_replica_activated",
           KV("table_id", table->table_id),
           KV("replica_id", runtime.replica_id), KV("prebuilt", false),
           KV("visible_ts", build_ts), KV("segments", seg_count));
  return Status::Ok();
}

Status ColumnarManager::PrebuildReplicaSnapshotToDir(
    const std::shared_ptr<const TableCatalogEntry>& table_with_spec,
    uint64_t replica_id, uint64_t snapshot_ts,
    const std::function<Status()>& cancel_check) {
  if (table_with_spec == nullptr || replica_id == 0) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "ColumnarManager::PrebuildReplicaSnapshotToDir: invalid argument");
  }
  if (storage_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ColumnarManager::PrebuildReplicaSnapshotToDir: missing storage");
  }
  if (sync_driver_.IsStopped()) {
    return Status::Error(SqlState::ADMIN_SHUTDOWN,
                         "database is shutting down during columnar backfill");
  }

  const std::string replica_dir = ReplicaDirPath(replica_id);
  if (replica_dir.empty()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ColumnarManager::PrebuildReplicaSnapshotToDir: empty data_dir");
  }

  const auto start_tp = std::chrono::steady_clock::now();
  RSQL_LOG(COLUMNAR, INFO, "columnar_backfill_started",
           KV("table_id", table_with_spec->table_id),
           KV("replica_id", replica_id), KV("snapshot_ts", snapshot_ts));

  ArtifactIoGate::ScopedWriteGuard io_guard =
      artifact_io_gate_->TryBeginWrite(replica_id);
  if (!io_guard) {
    return Status::Error(SqlState::QUERY_CANCELED,
                         "columnar replica artifact was retired");
  }

  uint64_t next_seg_id = 1;
  auto segs_res = ColumnarReplica::BuildSnapshotSegmentsToDir(
      table_with_spec, storage_, replica_dir, replica_id, snapshot_ts,
      &next_seg_id, /*generation=*/1, memory_pool_,
      &sync_driver_.stopped_flag(), scheduler_, cancel_check,
      enable_ts_codecs());
  if (!segs_res.ok()) {
    std::error_code ec;
    fs::remove_all(replica_dir, ec);
    return segs_res.status();
  }
  io_guard.Release();

  uint64_t total_rows = 0;
  uint64_t total_file_bytes = 0;
  const auto& built_segs = segs_res.value();
  for (const auto& seg : built_segs) {
    if (seg != nullptr) {
      total_rows += seg->row_count;
      total_file_bytes += seg->file_size_bytes;
    }
  }
  const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - start_tp)
                                .count();

  RSQL_LOG(COLUMNAR, INFO, "columnar_backfill_complete",
           KV("table_id", table_with_spec->table_id),
           KV("replica_id", replica_id), KV("segments", built_segs.size()),
           KV("rows", total_rows), KV("file_bytes", total_file_bytes),
           KV("elapsed_ms", elapsed_ms));

  // Release temporary readers cleanly; `ActivatePrebuiltReplica` opens and
  // pins the segments strictly after the DDL transaction commits.
  return Status::Ok();
}

Status ColumnarManager::ActivatePrebuiltReplica(
    const std::shared_ptr<const TableCatalogEntry>& table,
    ChangeStream::Subscription pre_backfill_sub, uint64_t backfill_read_ts,
    uint64_t commit_ts) {
  if (table == nullptr || !table->HasReadyColumnarReplica()) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "ColumnarManager::ActivatePrebuiltReplica: table lacks READY replica");
  }
  if (storage_ == nullptr || txn_mgr_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ColumnarManager::ActivatePrebuiltReplica: missing dependency");
  }

  const ColumnarReplicaRuntime& runtime = *table->columnar_replica;
  const ColumnarStorageOptions col_opts =
      table->columnar_options.value_or(ColumnarStorageOptions{});
  const std::string replica_dir = ReplicaDirPath(runtime.replica_id);
  const uint32_t sid = table->effective_storage_id();

  auto loaded_res = TryLoadAndValidateReplicaDir(replica_dir, table);
  if (!loaded_res.ok()) {
    return loaded_res.status();
  }
  OpenedReplicaState state = std::move(loaded_res).value();

  // Drain `(backfill_read_ts, commit_ts]` from `pre_backfill_sub` before
  // moving the subscription into the live replica. If `pre_backfill_sub` hit
  // `RESYNC_REQUIRED` during a heavy burst, preserve the pre-written `.pax`
  // backfill by replaying `(backfill_read_ts, resync_ts]` via
  // `ForEachRawDataDeltaInRange`!
  auto replica = std::make_shared<ColumnarReplica>(
      runtime, table->table_id, sid, table->schema_name, table->table_name,
      replica_dir, col_opts, std::move(state.segments),
      std::make_shared<DeltaStore>(memory_pool_), state.manifest.applied_ts,
      backfill_read_ts, state.manifest.next_segment_id,
      state.manifest.generation, ChangeStream::Subscription{}, memory_pool_,
      &enable_ts_codecs_, artifact_io_gate_);

  ChangeStream* cs = txn_mgr_->change_stream();
  if (cs != nullptr && pre_backfill_sub.is_open()) {
    std::vector<ChangeBatch> batches;
    uint64_t resync_ts = 0;

    for (;;) {
      const ChangePollStatus poll_st =
          cs->Poll(&pre_backfill_sub, /*timeout_ms=*/0, &batches, &resync_ts);
      if (poll_st == ChangePollStatus::CLOSED ||
          poll_st == ChangePollStatus::TIMEOUT) {
        break;
      }

      if (poll_st == ChangePollStatus::RESYNC_REQUIRED) {
        const uint64_t ceiling_ts = cs->ResetCursorToLatest(&pre_backfill_sub);
        bool tail_ok = false;
        if (backfill_read_ts + 1 >= storage_->FullHistoryTsLow()) {
          Status tail_st = ReplayDeltaTailIntoReplica(
              replica, table, backfill_read_ts + 1, ceiling_ts);
          if (tail_st.ok()) {
            replica->AdvanceVisibleTs(ceiling_ts);
            tail_ok = true;
          } else {
            // Concurrent GC may have advanced `FullHistoryTsLow()` past
            // `backfill_read_ts + 1` mid-replay; fall back cleanly in-place to
            // a full storage snapshot rebuild at `ceiling_ts`.
            RSQL_LOG(COLUMNAR, WARN, "columnar_prebuilt_tail_replay_failed",
                     KV("table_id", table->table_id),
                     KV("replica_id", runtime.replica_id),
                     KV("reason", tail_st.message()),
                     KV("falling_back_to_rebuild", true));
          }
        }
        if (!tail_ok) {
          if (Status rebuild_st = replica->RebuildFromStorage(
                  table, storage_, ceiling_ts, &sync_driver_.stopped_flag());
              !rebuild_st.ok()) {
            return rebuild_st;
          }
        }
        break;
      }

      // `ChangePollStatus::OK`
      uint64_t max_seen = replica->visible_ts();
      for (const ChangeBatch& batch : batches) {
        for (const ChangeEvent& ev : batch.events) {
          if (ev.table_id != table->table_id ||
              ev.commit_ts <= backfill_read_ts) {
            continue;
          }
          if (Status ev_st = replica->ApplySingleEvent(ev); !ev_st.ok()) {
            return ev_st;
          }
          if (ev.commit_ts > max_seen) {
            max_seen = ev.commit_ts;
          }
        }
        if (batch.max_commit_ts > max_seen) {
          max_seen = batch.max_commit_ts;
        }
      }
      replica->AdvanceVisibleTs(max_seen);
    }
  }

  // Advance `visible_ts` up to `commit_ts` if no newer unpolled table writes
  // exist beyond `replica->visible_ts()`.
  const uint64_t cur_vis = replica->visible_ts();
  if (commit_ts > cur_vis &&
      !txn_mgr_->HasTableWritesAfter(table->table_id, cur_vis)) {
    replica->AdvanceVisibleTs(commit_ts);
  }

  // Attach `pre_backfill_sub` directly onto the drained `replica` so
  // `next_segment_id_`, `min_visible_snapshot_ts_`, `structural_epoch_`, and
  // `generation_` updated during tail replay or `RebuildFromStorage` are
  // preserved verbatim!
  replica->AttachChangeSubscription(std::move(pre_backfill_sub));

  const auto activated_snap = replica->PinSnapshot();
  const uint64_t activated_vis = activated_snap != nullptr
                                     ? activated_snap->visible_ts
                                     : replica->visible_ts();
  const size_t activated_segs =
      activated_snap != nullptr ? activated_snap->segments.size() : 0;

  RegisterReplica(std::move(replica));
  WakeSync();

  RSQL_LOG(COLUMNAR, INFO, "columnar_replica_activated",
           KV("table_id", table->table_id),
           KV("replica_id", runtime.replica_id), KV("prebuilt", true),
           KV("visible_ts", activated_vis), KV("segments", activated_segs));
  return Status::Ok();
}

void ColumnarManager::ActivatePrebuiltBackfill(PrebuiltSidecarBackfill& pb,
                                               Catalog* catalog,
                                               TxnManager* txn_mgr) {
  if (catalog == nullptr || txn_mgr == nullptr) {
    return;
  }

  pb.DisarmCleanup();

  auto tbl_res = catalog->GetTableById(pb.table_id);
  if (!tbl_res.ok() || tbl_res.value() == nullptr) {
    return;
  }
  const std::shared_ptr<const TableCatalogEntry>& table = tbl_res.value();

  if (!table->HasReadyColumnarReplica() ||
      table->columnar_replica->replica_id != pb.new_replica_id) {
    return;
  }

  const uint64_t commit_ts = txn_mgr->CurrentTimestamp();
  Status act_st = ActivatePrebuiltReplica(table, std::move(pb.pre_backfill_sub),
                                          pb.backfill_read_ts, commit_ts);
  if (!act_st.ok()) {
    if (pb.old_replica_id != 0) {
      OnReplicaDisabledOrDropped(pb.table_id, pb.old_replica_id);
    }
    RSQL_LOG(COLUMNAR, WARN, "columnar_activate_prebuilt_failed",
             KV("table_id", pb.table_id), KV("replica_id", pb.new_replica_id),
             KV("msg", act_st.message()),
             KV("falling_back_to_post_commit_build", true));
    if (Status fb_st = OnReplicaCommitted(table); !fb_st.ok()) {
      RSQL_LOG(COLUMNAR, WARN, "columnar_fallback_build_failed",
               KV("table_id", pb.table_id), KV("replica_id", pb.new_replica_id),
               KV("msg", fb_st.message()));
    }
  }
}

void ColumnarManager::OnReplicaDisabledOrDropped(uint32_t table_id,
                                                 uint64_t old_replica_id) {
  std::shared_ptr<ColumnarReplica> removed;
  {
    std::unique_lock<std::shared_mutex> lock(registry_mu_);
    RecordRetiredReplicaIdLocked(old_replica_id);

    const auto it = replicas_by_table_.find(table_id);
    if (it != replicas_by_table_.end() && it->second != nullptr &&
        (old_replica_id == 0 || it->second->replica_id() == old_replica_id)) {
      removed = std::move(it->second);
      replicas_by_table_.erase(it);
      active_replica_count_.store(replicas_by_table_.size(),
                                  std::memory_order_release);
    }
  }

  // Mark the retired replica ID strictly outside `registry_mu_` so in-flight
  // or future writers abort without recreating an unlinked directory.
  const uint64_t retire_id =
      (old_replica_id != 0)
          ? old_replica_id
          : ((removed != nullptr) ? removed->replica_id() : 0u);
  if (retire_id != 0) {
    artifact_io_gate_->MarkRetired(retire_id);
  }

  const bool was_registered = (removed != nullptr);
  if (removed != nullptr) {
    removed->StopAndDetach();
  }

  // Emit strictly outside `registry_mu_` so log formatting / sink IO never
  // stalls concurrent replica lookups.
  RSQL_LOG(COLUMNAR, INFO, "columnar_replica_disabled",
           KV("table_id", table_id), KV("replica_id", old_replica_id),
           KV("was_registered", was_registered));
}

void ColumnarManager::OnDdlOpsCommitted(std::span<const SidecarDdlOp> ops,
                                        uint64_t commit_ts) {
  if (catalog_ == nullptr || ops.empty()) {
    return;
  }

  // Coalesce multi-DDL operations per `table_id` within a single committed
  // transaction (e.g., `CREATE TABLE ...; TRUNCATE; COMMIT;` or
  // `CREATE TABLE ...; DROP TABLE; COMMIT;`) strictly AFTER
  // `ReleaseOrHandoffLeader()`.
  struct CoalescedTableOp {
    std::vector<uint64_t> old_replica_ids;
    uint64_t final_new_replica_id = 0;
    bool prebuilt_already_activated = false;
    bool dropped_table = false;
  };
  ankerl::unordered_dense::map<uint32_t, CoalescedTableOp> by_table;
  std::vector<uint32_t> table_order;
  for (const SidecarDdlOp& op : ops) {
    if (op.kind != SidecarKind::COLUMNAR_REPLICA) {
      continue;
    }
    auto [it, inserted] = by_table.emplace(op.table_id, CoalescedTableOp{});
    if (inserted) {
      table_order.push_back(op.table_id);
    }
    if (op.action == SidecarDdlAction::DROP_TABLE) {
      it->second.dropped_table = true;
    }
    if (op.old_artifact_id != 0) {
      it->second.old_replica_ids.push_back(op.old_artifact_id);
    }
    it->second.final_new_replica_id = op.new_artifact_id;
    it->second.prebuilt_already_activated = op.prebuilt_already_activated;
  }

  for (uint32_t tid : table_order) {
    const CoalescedTableOp& cop = by_table.at(tid);
    if (cop.dropped_table) {
      // Fence late recoveries/activations for dropped `table_id`s before
      // detaching any live replica. Never set on `DISABLE_OR_DROP_REPLICA` or
      // `TRUNCATE`, which reuse `table_id`.
      std::unique_lock<std::shared_mutex> lock(registry_mu_);
      dropped_table_ids_.insert(tid);
    }
    if (cop.prebuilt_already_activated && !cop.dropped_table) {
      // `Session::ExecuteDdl` owns invoking `ActivatePrebuiltReplica` directly
      // upon commit return (which atomically replaces and detaches any prior
      // replica via `RegisterReplica`).
      continue;
    }

    for (uint64_t old_rid : cop.old_replica_ids) {
      if (old_rid != cop.final_new_replica_id || cop.dropped_table) {
        OnReplicaDisabledOrDropped(tid, old_rid);
      }
    }

    if (cop.dropped_table) {
      if (cop.old_replica_ids.empty()) {
        OnReplicaDisabledOrDropped(tid, /*old_replica_id=*/0);
      }
      continue;
    }

    if (cop.final_new_replica_id != 0) {
      // Metadata-only DDL (e.g., O(1) `ADD/DROP COLUMN`) preserves the active
      // replica without rotating `replica_id`: sync any same-txn DML events
      // and advance `visible_ts` past `commit_ts` so immediate scans never
      // stall on the DDL's `TableWriteTsTracker` timestamp.
      if (auto existing = GetReplica(tid);
          existing != nullptr &&
          existing->replica_id() == cop.final_new_replica_id) {
        (void)SyncTableNow(tid);
        if (txn_mgr_ == nullptr ||
            !txn_mgr_->HasTableWritesAfter(tid, commit_ts)) {
          existing->AdvanceVisibleTs(commit_ts);
        }
        continue;
      }

      auto tbl_res = catalog_->GetTableById(tid);
      if (tbl_res.ok() && tbl_res.value() != nullptr &&
          tbl_res.value()->HasReadyColumnarReplica() &&
          tbl_res.value()->columnar_replica->replica_id ==
              cop.final_new_replica_id) {
        if (Status st = OnReplicaCommitted(tbl_res.value()); !st.ok()) {
          RSQL_LOG(COLUMNAR, WARN, "columnar_post_commit_activate_failed",
                   KV("table_id", tid),
                   KV("replica_id", cop.final_new_replica_id),
                   KV("msg", st.message()));
        }
      }
    }
  }
}

void ColumnarManager::ReclaimRetiredArtifact(uint64_t replica_id) noexcept {
  if (replica_id == 0) {
    return;
  }

  // Record retirement tombstone under `registry_mu_`, then release
  // `registry_mu_` strictly before waiting on `artifact_io_gate_`, acquiring
  // `ledger_readers_mu_`, or unlinking the directory.
  {
    std::unique_lock<std::shared_mutex> lock(registry_mu_);
    RecordRetiredReplicaIdLocked(replica_id);
  }

  artifact_io_gate_->MarkRetiredAndWait(replica_id);
  EvictLedgerReadersForArtifact(replica_id);

  const std::string dir = ReplicaDirPath(replica_id);
  if (dir.empty()) {
    return;
  }

  std::error_code ec;
  fs::remove_all(dir, ec);
  if (ec) {
    RSQL_LOG(COLUMNAR, WARN, "columnar_reclaim_dir_failed",
             KV("replica_id", replica_id), KV("dir", dir),
             KV("err", ec.message()));
  }
}

// =============================================================================
// Cooperative Sync, Catch-Up & Flush
// =============================================================================

void ColumnarManager::WakeSync() noexcept {
  sync_driver_.WakeSync(ActiveCount() > 0);
}

Status ColumnarManager::SyncAllNow() {
  const std::vector<std::shared_ptr<ColumnarReplica>> replicas =
      SnapshotAllReplicas();
  Status first_err = Status::Ok();

  for (const std::shared_ptr<ColumnarReplica>& rep : replicas) {
    if (sync_driver_.IsStopped()) {
      break;
    }
    if (scheduler_ != nullptr &&
        scheduler_->ShouldYieldFast(WorkloadTier::L1_INTERACTIVE)) {
      scheduler_->YieldIfHigherPriorityWaiting(
          WorkloadTier::L1_INTERACTIVE, nullptr, &sync_driver_.stopped_flag());
    }

    if (Status st = SyncOneReplica(rep); !st.ok() && first_err.ok()) {
      first_err = st;
    }
  }

  return first_err;
}

Status ColumnarManager::SyncTableNow(uint32_t table_id) {
  const std::shared_ptr<ColumnarReplica> rep = GetReplica(table_id);
  if (rep == nullptr) {
    return Status::Ok();
  }
  return SyncOneReplica(rep);
}

Result<bool> ColumnarManager::WaitForVisibleTs(
    uint32_t table_id, uint64_t expected_replica_id, uint64_t target_ts,
    uint64_t timeout_ms, const SessionActivity* activity,
    const std::atomic<bool>* cancel_flag) {
  const std::shared_ptr<ColumnarReplica> rep = GetReplica(table_id);
  if (rep == nullptr ||
      (expected_replica_id != 0 && rep->replica_id() != expected_replica_id) ||
      !rep->IsReadyForScan()) {
    return false;
  }

  if (rep->visible_ts() >= target_ts) {
    return true;
  }

  if (timeout_ms == 0) {
    // Attempt one fast non-blocking sync inline when zero timeout requested.
    if (Status st = SyncOneReplica(rep); !st.ok()) {
      RSQL_LOG_EVERY_N_MS(
          COLUMNAR, WARN, 5000, "columnar_wait_sync_failed",
          KV("table_id", table_id), KV("replica_id", rep->replica_id()),
          KV("sqlstate", st.sql_state()), KV("msg", st.message()));
      return false;
    }
    return rep->IsReadyForScan() && rep->visible_ts() >= target_ts;
  }

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);

  for (;;) {
    if (activity != nullptr) {
      if (Status st = activity->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    if (cancel_flag != nullptr &&
        cancel_flag->load(std::memory_order_acquire)) {
      return Status::Error(SqlState::QUERY_CANCELED,
                           "canceling statement due to user request");
    }

    if (!rep->IsReadyForScan()) {
      return false;
    }
    if (rep->visible_ts() >= target_ts) {
      return true;
    }

    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
      return false;
    }
    const uint64_t rem_ms = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now)
            .count());

    if (scheduler_ != nullptr && !scheduler_->IsStopping()) {
      WakeSync();
      // Wait in bounded 5ms slices so if a concurrent commit crossed
      // `watermark_->Complete()` just before `ChangeStream::Publish()`, a
      // follow-up `WakeSync()` picks it up promptly.
      const uint64_t slice_ms =
          std::max<uint64_t>(1, std::min<uint64_t>(rem_ms, 5));
      auto wait_res =
          rep->WaitForVisibleTs(target_ts, slice_ms, activity, cancel_flag);
      if (!wait_res.ok()) {
        return wait_res.status();
      }
      if (wait_res.value()) {
        return true;
      }
    } else {
      if (Status st = SyncOneReplica(rep); !st.ok()) {
        RSQL_LOG_EVERY_N_MS(
            COLUMNAR, WARN, 5000, "columnar_wait_sync_failed",
            KV("table_id", table_id), KV("replica_id", rep->replica_id()),
            KV("sqlstate", st.sql_state()), KV("msg", st.message()));
        return false;
      }
      if (rep->IsReadyForScan() && rep->visible_ts() >= target_ts) {
        return true;
      }
      const uint64_t slice_ms = std::min<uint64_t>(rem_ms, 2);
      if (slice_ms == 0) {
        return false;
      }
      ScopedBlockingWait blocking_guard;
      std::this_thread::sleep_for(std::chrono::milliseconds(slice_ms));
    }
  }
}

Status ColumnarManager::FlushAll() {
  const std::vector<std::shared_ptr<ColumnarReplica>> replicas =
      SnapshotAllReplicas();
  Status first_err = Status::Ok();

  for (const std::shared_ptr<ColumnarReplica>& rep : replicas) {
    if (rep == nullptr) {
      continue;
    }
    LogIfError(LogComp::COLUMNAR, LogLevel::WARN, "columnar_flush_sync_failed",
               SyncOneReplica(rep), KV("table_id", rep->table_id()),
               KV("replica_id", rep->replica_id()));

    std::shared_ptr<const TableCatalogEntry> table;
    if (catalog_ != nullptr) {
      auto tbl_res = catalog_->GetTableById(rep->table_id());
      if (tbl_res.ok()) {
        table = tbl_res.value();
      }
    }
    if (table == nullptr) {
      continue;
    }
    Status st = rep->FlushDelta(table, storage_);
    if (!st.ok() && ToastCodec::IsMissingBlobError(st) && storage_ != nullptr &&
        txn_mgr_ != nullptr) {
      RSQL_LOG(COLUMNAR, WARN, "columnar_flush_all_blob_gc_rebuild",
               KV("table_id", rep->table_id()),
               KV("replica_id", rep->replica_id()), KV("err", st.message()));
      st = rep->RebuildFromStorage(table, storage_,
                                   txn_mgr_->CurrentTimestamp(), nullptr);
    }
    if (!st.ok()) {
      LogIfError(
          LogComp::COLUMNAR, LogLevel::WARN, "columnar_flush_delta_failed", st,
          KV("table_id", rep->table_id()), KV("replica_id", rep->replica_id()));
      if (first_err.ok()) {
        first_err = st;
      }
    }
  }

  return first_err;
}

Status ColumnarManager::FlushReplica(uint32_t table_id) {
  const std::shared_ptr<ColumnarReplica> rep = GetReplica(table_id);
  if (rep == nullptr) {
    return Status::Ok();
  }
  if (Status sync_st = SyncOneReplica(rep); !sync_st.ok()) {
    return sync_st;
  }

  std::shared_ptr<const TableCatalogEntry> table;
  if (catalog_ != nullptr) {
    auto tbl_res = catalog_->GetTableById(table_id);
    if (tbl_res.ok()) {
      table = tbl_res.value();
    }
  }
  if (table == nullptr) {
    return Status::Ok();
  }
  Status st = rep->FlushDelta(table, storage_);
  if (!st.ok() && ToastCodec::IsMissingBlobError(st) && storage_ != nullptr &&
      txn_mgr_ != nullptr) {
    RSQL_LOG(COLUMNAR, WARN, "columnar_flush_blob_gc_rebuild",
             KV("table_id", rep->table_id()),
             KV("replica_id", rep->replica_id()), KV("err", st.message()));
    return rep->RebuildFromStorage(table, storage_,
                                   txn_mgr_->CurrentTimestamp(), nullptr);
  }
  return st;
}

// =============================================================================
// Background Compactor
// =============================================================================

bool ColumnarManager::HasCompactionEligibleReplicas(uint64_t safe_gc_ts) const {
  const std::vector<std::shared_ptr<ColumnarReplica>> replicas =
      SnapshotAllReplicas();
  for (const std::shared_ptr<ColumnarReplica>& rep : replicas) {
    if (rep == nullptr) {
      continue;
    }
    const ColumnarStorageOptions* live_options = nullptr;
    std::shared_ptr<const TableCatalogEntry> tbl;
    if (catalog_ != nullptr) {
      auto tbl_res = catalog_->GetTableById(rep->table_id());
      if (tbl_res.ok() && tbl_res.value() != nullptr &&
          tbl_res.value()->columnar_options.has_value()) {
        tbl = std::move(tbl_res).value();
        live_options = &(*tbl->columnar_options);
      }
    }
    if (rep->IsCompactionEligible(safe_gc_ts, config_.compaction_min_segments,
                                  config_.compaction_delete_ratio_threshold,
                                  live_options)) {
      return true;
    }
  }
  return false;
}

Status ColumnarManager::CompactEligible(uint64_t safe_gc_ts,
                                        bool schedule_async) {
  if (sync_driver_.IsStopped() || ActiveCount() == 0) {
    return Status::Ok();
  }

  if (schedule_async && scheduler_ != nullptr && !scheduler_->IsStopping()) {
    if (!HasCompactionEligibleReplicas(safe_gc_ts)) {
      return Status::Ok();
    }
    (void)sync_driver_.ScheduleCompactionIfIdle(safe_gc_ts);
    return Status::Ok();
  }

  const std::vector<std::shared_ptr<ColumnarReplica>> replicas =
      SnapshotAllReplicas();
  Status first_err = Status::Ok();

  for (const std::shared_ptr<ColumnarReplica>& rep : replicas) {
    if (sync_driver_.IsStopped()) {
      break;
    }
    if (rep == nullptr) {
      continue;
    }

    std::shared_ptr<const TableCatalogEntry> table;
    if (catalog_ != nullptr) {
      auto tbl_res = catalog_->GetTableById(rep->table_id());
      if (tbl_res.ok()) {
        table = tbl_res.value();
      }
    }
    if (table == nullptr || !table->HasReadyColumnarReplica() ||
        table->columnar_replica->replica_id != rep->replica_id()) {
      continue;
    }

    const ColumnarStorageOptions* live_options =
        table->columnar_options.has_value() ? &(*table->columnar_options)
                                            : nullptr;
    if (!rep->IsCompactionEligible(safe_gc_ts, config_.compaction_min_segments,
                                   config_.compaction_delete_ratio_threshold,
                                   live_options)) {
      continue;
    }

    Catalog* raw_catalog = catalog_;
    const uint32_t rep_tid = rep->table_id();
    auto fetch_latest =
        [raw_catalog, rep_tid]() -> std::shared_ptr<const TableCatalogEntry> {
      if (raw_catalog == nullptr) {
        return nullptr;
      }
      auto r = raw_catalog->GetTableById(rep_tid);
      return r.ok() ? r.value() : nullptr;
    };

    if (Status st = rep->Compact(
            table, fetch_latest, safe_gc_ts, config_.compaction_min_segments,
            config_.compaction_delete_ratio_threshold, /*force=*/false,
            scheduler_, &sync_driver_.stopped_flag());
        !st.ok() && first_err.ok()) {
      first_err = st;
    }
  }

  return first_err;
}

Status ColumnarManager::CompactReplica(
    uint32_t table_id, uint64_t safe_gc_ts, bool force,
    const std::function<void()>& after_phase2_hook_for_test) {
  const std::shared_ptr<ColumnarReplica> rep = GetReplica(table_id);
  if (rep == nullptr) {
    return Status::Ok();
  }

  std::shared_ptr<const TableCatalogEntry> table;
  if (catalog_ != nullptr) {
    auto tbl_res = catalog_->GetTableById(table_id);
    if (tbl_res.ok()) {
      table = tbl_res.value();
    }
  }
  if (table == nullptr) {
    return Status::Error(SqlState::UNDEFINED_TABLE,
                         "ColumnarManager::CompactReplica: table not found");
  }

  Catalog* raw_catalog = catalog_;
  auto fetch_latest = [raw_catalog,
                       table_id]() -> std::shared_ptr<const TableCatalogEntry> {
    if (raw_catalog == nullptr) {
      return nullptr;
    }
    auto r = raw_catalog->GetTableById(table_id);
    return r.ok() ? r.value() : nullptr;
  };

  return rep->Compact(
      table, fetch_latest, safe_gc_ts, config_.compaction_min_segments,
      config_.compaction_delete_ratio_threshold, force, scheduler_,
      &sync_driver_.stopped_flag(), after_phase2_hook_for_test);
}

// =============================================================================
// Authoritative PAX Segment Ledger Reader Cache
// =============================================================================

Result<std::shared_ptr<PaxSegmentReader>>
ColumnarManager::OpenOrGetLedgerReader(uint64_t artifact_id,
                                       uint64_t segment_id,
                                       std::string_view pax_filename) {
  const LedgerReaderKey key{artifact_id, segment_id};

  // Fast path: cache hit under shared lock.
  {
    std::shared_lock<std::shared_mutex> lock(ledger_readers_mu_);
    const auto it = ledger_readers_.find(key);
    if (it != ledger_readers_.end() && it->second != nullptr) {
      return it->second;
    }
  }

  const std::string dir = ReplicaDirPath(artifact_id);
  if (dir.empty() || pax_filename.empty()) {
    return Status::Errorf(
        SqlState::DATA_CORRUPTED,
        "ColumnarManager: empty path for ledger segment (artifact_id={}, "
        "segment_id={})",
        artifact_id, segment_id);
  }
  const std::string full_path =
      (fs::path(dir) / std::string(pax_filename)).string();

  // Open and validate file magic/trailer/XXH3 strictly OUTSIDE
  // `ledger_readers_mu_` so disk I/O never blocks concurrent cache hits.
  auto opened_res = PaxSegmentReader::Open(full_path, memory_pool_);
  if (!opened_res.ok()) {
    return Status::Errorf(
        SqlState::DATA_CORRUPTED,
        "ColumnarManager: failed to open authoritative PAX segment {}: {}",
        full_path, opened_res.status().message());
  }
  std::shared_ptr<PaxSegmentReader> reader(std::move(opened_res).value());

  std::unique_lock<std::shared_mutex> lock(ledger_readers_mu_);
  auto [it, inserted] = ledger_readers_.try_emplace(key, std::move(reader));
  return it->second;
}

Result<std::vector<PinnedLedgerSegment>> ColumnarManager::PinLedgerSegments(
    uint64_t artifact_id, uint64_t read_ts, const Transaction* txn,
    std::span<const PushedColumnPredicate> pushed_predicates,
    std::span<const PushedRuntimeFilter> pushed_rfs,
    uint64_t* segments_pruned_out) {
  if (catalog_ == nullptr || catalog_->pax_segment_ledger() == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ColumnarManager::PinLedgerSegments: PaxSegmentLedger unavailable");
  }

  // Collect same-transaction RYOW `REGISTER_SEGMENT` and `RETIRE_SEGMENT` ops
  // across both `pax_write_buffer()` (committed statements only, preserving
  // Halloween safety) and `ddl_journal().pax_segment_ops()`. Exclude any
  // pre-`TRUNCATE` or dropped-table RYOW `REGISTER_SEGMENT` whose physical
  // `storage_id` appears in `ddl_journal().dropped_data_prefixes()` or whose
  // `table_id` was dropped in `ddl_journal().deferred_drops()`.
  ankerl::unordered_dense::set<uint64_t> ryow_retired_ids;
  ankerl::unordered_dense::set<uint32_t> ryow_dropped_storage_ids;
  ankerl::unordered_dense::set<uint32_t> ryow_dropped_table_ids;
  std::vector<const StagedPaxSegmentOp*> ryow_registered_ops;
  if (txn != nullptr) {
    for (const TxnDdlJournal::DroppedDataPrefix& pref :
         txn->ddl_journal().dropped_data_prefixes()) {
      if (pref.kind == TxnDdlJournal::DroppedPrefixKind::TABLE &&
          pref.table_id != 0) {
        ryow_dropped_storage_ids.insert(pref.table_id);
      }
    }
    for (const auto& drop : txn->ddl_journal().deferred_drops()) {
      if (drop.dropped_committed_table_id != 0) {
        ryow_dropped_table_ids.insert(drop.dropped_committed_table_id);
      }
    }

    auto collect_ops = [&](std::span<const StagedPaxSegmentOp> ops) {
      for (const StagedPaxSegmentOp& op : ops) {
        if (op.artifact_id != artifact_id) {
          continue;
        }
        if (op.op == PaxLedgerOpKind::RETIRE_SEGMENT) {
          ryow_retired_ids.insert(op.segment_id);
        } else if (op.op == PaxLedgerOpKind::REGISTER_SEGMENT) {
          const bool dropped_by_table =
              op.table_id != 0 && ryow_dropped_table_ids.contains(op.table_id);
          const bool dropped_by_storage =
              (op.storage_id != 0 &&
               ryow_dropped_storage_ids.contains(op.storage_id)) ||
              (op.storage_id == 0 && op.table_id != 0 &&
               ryow_dropped_storage_ids.contains(op.table_id));
          if (!dropped_by_table && !dropped_by_storage) {
            ryow_registered_ops.push_back(&op);
          }
        }
      }
    };
    collect_ops(txn->pax_write_buffer().CommittedOps());
    collect_ops(txn->ddl_journal().pax_segment_ops());
  }

  const std::vector<PaxLedgerEntry> committed_entries =
      catalog_->pax_segment_ledger()->GetActiveSegments(artifact_id, read_ts);

  std::vector<PinnedLedgerSegment> pinned;
  pinned.reserve(committed_entries.size() + ryow_registered_ops.size());

  // 1. Committed visible segments (pre-open pruned via `PaxLedgerEntry`
  //    bounds before opening `.pax` readers on disk).
  for (const PaxLedgerEntry& entry : committed_entries) {
    if (ryow_retired_ids.contains(entry.segment_id)) {
      continue;
    }

    if (PaxSegmentReader::CanPruneSortedSegmentByLedgerBounds(
            entry, pushed_predicates, pushed_rfs) != ZoneMapPruneResult::KEEP) {
      if (segments_pruned_out != nullptr) {
        ++(*segments_pruned_out);
      }
      continue;
    }

    auto reader_res = OpenOrGetLedgerReader(entry.artifact_id, entry.segment_id,
                                            entry.pax_filename);
    if (!reader_res.ok()) {
      return reader_res.status();
    }
    pinned.push_back(PinnedLedgerSegment{
        .entry = entry,
        .reader = std::move(reader_res).value(),
        .is_uncommitted_ryow = false,
    });
  }

  // 2. Uncommitted same-transaction RYOW segments (opened uncached directly on
  //    `staging_file_path` so uncommitted files never pollute `ledger_readers_`).
  for (const StagedPaxSegmentOp* op : ryow_registered_ops) {
    if (ryow_retired_ids.contains(op->segment_id)) {
      continue;
    }

    PaxLedgerEntry ryow_entry;
    ryow_entry.artifact_id = op->artifact_id;
    ryow_entry.segment_id = op->segment_id;
    ryow_entry.table_id = op->table_id;
    ryow_entry.storage_id = op->storage_id;
    ryow_entry.pax_filename = op->pax_filename;
    ryow_entry.row_count = op->row_count;
    ryow_entry.file_size_bytes = op->file_size_bytes;
    ryow_entry.created_commit_ts = read_ts;
    ryow_entry.retired_commit_ts = 0;
    ryow_entry.is_sorted = op->is_sorted;
    ryow_entry.uses_ledger_commit_ts = op->uses_ledger_commit_ts;
    ryow_entry.order_by_col_id = op->order_by_col_id;
    ryow_entry.min_order_key = op->min_order_key;
    ryow_entry.max_order_key = op->max_order_key;
    ryow_entry.schema_version = op->schema_version;

    if (PaxSegmentReader::CanPruneSortedSegmentByLedgerBounds(
            ryow_entry, pushed_predicates, pushed_rfs) !=
        ZoneMapPruneResult::KEEP) {
      if (segments_pruned_out != nullptr) {
        ++(*segments_pruned_out);
      }
      continue;
    }

    std::string path = op->staging_file_path;
    if (path.empty()) {
      path = (fs::path(ReplicaDirPath(op->artifact_id)) / op->pax_filename)
                 .string();
    }
    auto reader_res = PaxSegmentReader::Open(path, memory_pool_);
    if (!reader_res.ok()) {
      return Status::Errorf(
          SqlState::DATA_CORRUPTED,
          "ColumnarManager: failed to open RYOW PAX segment {}: {}", path,
          reader_res.status().message());
    }
    pinned.push_back(PinnedLedgerSegment{
        .entry = std::move(ryow_entry),
        .reader =
            std::shared_ptr<PaxSegmentReader>(std::move(reader_res).value()),
        .is_uncommitted_ryow = true,
    });
  }

  return pinned;
}

void ColumnarManager::EvictLedgerReader(uint64_t artifact_id,
                                        uint64_t segment_id) noexcept {
  std::unique_lock<std::shared_mutex> lock(ledger_readers_mu_);
  ledger_readers_.erase(LedgerReaderKey{artifact_id, segment_id});
}

void ColumnarManager::EvictLedgerReadersForArtifact(
    uint64_t artifact_id) noexcept {
  if (artifact_id == 0) {
    return;
  }
  std::unique_lock<std::shared_mutex> lock(ledger_readers_mu_);
  for (auto it = ledger_readers_.begin(); it != ledger_readers_.end();) {
    if (it->first.artifact_id == artifact_id) {
      it = ledger_readers_.erase(it);
    } else {
      ++it;
    }
  }
}

// =============================================================================
// Watermarks & Telemetry
// =============================================================================

uint64_t ColumnarManager::MinDurableAppliedTs() const noexcept {
  const std::vector<std::shared_ptr<ColumnarReplica>> replicas =
      SnapshotAllReplicas();
  uint64_t min_ts = std::numeric_limits<uint64_t>::max();
  for (const std::shared_ptr<ColumnarReplica>& rep : replicas) {
    // Pin every non-`DROPPING` replica (`BACKFILLING`, `READY`, and
    // `resyncing_`) so MVCC GC cannot prune history required for catch-up.
    if (rep != nullptr && rep->state() != ColumnarReplicaState::DROPPING) {
      min_ts = std::min(min_ts, rep->applied_ts());
    }
  }
  return min_ts;
}

std::vector<ColumnarReplicaTelemetryRow> ColumnarManager::GetTelemetryRows()
    const {
  const std::vector<std::shared_ptr<ColumnarReplica>> replicas =
      SnapshotAllReplicas();
  const uint64_t current_ts =
      (txn_mgr_ != nullptr) ? txn_mgr_->CurrentTimestamp() : 0u;

  std::vector<ColumnarReplicaTelemetryRow> rows;
  rows.reserve(replicas.size());

  for (const std::shared_ptr<ColumnarReplica>& rep : replicas) {
    if (rep == nullptr) {
      continue;
    }
    std::shared_ptr<const TableCatalogEntry> latest_table;
    if (catalog_ != nullptr) {
      auto tbl_res = catalog_->GetTableById(rep->table_id());
      if (tbl_res.ok()) {
        latest_table = tbl_res.value();
      }
    }
    ColumnarReplicaTelemetryRow row =
        rep->BuildTelemetryRow(current_ts, latest_table);
    if (latest_table != nullptr && latest_table->pax_ledger_artifact_id != 0 &&
        catalog_ != nullptr && catalog_->pax_segment_ledger() != nullptr) {
      row.ledger_segments = catalog_->pax_segment_ledger()->ActiveSegmentCount(
          latest_table->pax_ledger_artifact_id);
    }
    rows.push_back(std::move(row));
  }

  std::sort(rows.begin(), rows.end(),
            [](const ColumnarReplicaTelemetryRow& a,
               const ColumnarReplicaTelemetryRow& b) {
              return a.table_id < b.table_id;
            });

  return rows;
}

namespace {

[[nodiscard]] size_t PaxFixedElementWidth(TypeId id) noexcept {
  switch (id) {
    case TypeId::BOOLEAN:
      return 1;
    case TypeId::INT4:
    case TypeId::DATE:
      return 4;
    case TypeId::INT8:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
    case TypeId::FLOAT8:
      return 8;
    case TypeId::NUMERIC:
    case TypeId::INTERVAL:
    case TypeId::UUID:
      return 16;
    default:
      return 0;
  }
}

}  // namespace

void ColumnarManager::CollectPaxEncodingStats(
    const TableCatalogEntry& table, uint64_t visible_ts,
    std::vector<PaxEncodingTelemetryRow>* out) {
  if (out == nullptr || table.is_partitioned) {
    return;
  }

  const ColumnarStorageMode mode = table.columnar_mode;
  if (mode == ColumnarStorageMode::NONE) {
    return;
  }

  // Gather active `PaxSegmentReader` handles (strictly footer metadata; zero
  // data-page reads). Authoritative PAX relations (`APPEND_ONLY` and `TIERED`
  // `COLD` partitions) read from `PaxSegmentLedger`; `REPLICA` tables and
  // `TIERED` `HOT` partitions with `columnar_hot_replica = on` inspect their
  // pinned `ColumnarReplica` snapshot.
  std::vector<std::shared_ptr<PaxSegmentReader>> readers;
  if (table.IsAuthoritativePax()) {
    if (catalog_ != nullptr && catalog_->pax_segment_ledger() != nullptr &&
        table.pax_ledger_artifact_id != 0) {
      const std::vector<PaxLedgerEntry> active =
          catalog_->pax_segment_ledger()->GetActiveSegments(
              table.pax_ledger_artifact_id, visible_ts);
      readers.reserve(active.size());
      for (const PaxLedgerEntry& e : active) {
        auto r_res = OpenOrGetLedgerReader(table.pax_ledger_artifact_id,
                                           e.segment_id, e.pax_filename);
        if (r_res.ok() && r_res.value() != nullptr) {
          readers.push_back(std::move(r_res).value());
        }
      }
    }
  } else if (auto rep = GetReplica(table.table_id); rep != nullptr) {
    if (auto snap = rep->PinSnapshot(); snap != nullptr) {
      readers.reserve(snap->segments.size());
      for (const auto& seg : snap->segments) {
        if (seg != nullptr && seg->reader != nullptr) {
          readers.push_back(seg->reader);
        }
      }
    }
  }

  if (readers.empty()) {
    return;
  }

  struct EncKey {
    uint32_t col_id = 0;
    uint8_t encoding = 0;

    bool operator==(const EncKey&) const = default;
  };
  struct EncKeyHash {
    using is_avalanching = void;
    [[nodiscard]] size_t operator()(const EncKey& k) const noexcept {
      return ankerl::unordered_dense::hash<uint64_t>{}(
          (static_cast<uint64_t>(k.col_id) << 8u) | k.encoding);
    }
  };
  struct EncAcc {
    TypeId type_id = TypeId::INVALID;
    uint64_t mini_block_count = 0;
    uint64_t row_count = 0;
    uint64_t non_null_rows = 0;
    uint64_t encoded_bytes = 0;
    uint64_t compressed_bytes = 0;
  };

  ankerl::unordered_dense::map<EncKey, EncAcc, EncKeyHash> agg;
  for (const auto& reader : readers) {
    const PaxSegmentFooter& footer = reader->Footer();
    for (const RowGroupMeta& rg : footer.row_groups) {
      for (const ColumnChunkMeta& col : rg.columns) {
        for (const MiniBlockMeta& mb : col.mini_blocks) {
          EncAcc& acc =
              agg[EncKey{col.col_id, static_cast<uint8_t>(mb.encoding)}];
          acc.type_id = col.type_id;
          ++acc.mini_block_count;
          acc.row_count += mb.row_count;
          acc.non_null_rows += (mb.row_count >= mb.null_count)
                                   ? (mb.row_count - mb.null_count)
                                   : 0u;
          acc.encoded_bytes += mb.uncompressed_size;
          acc.compressed_bytes += mb.compressed_size;
        }
      }
    }
  }

  const std::string mode_str(ColumnarStorageModeName(mode));
  for (const auto& [key, acc] : agg) {
    PaxEncodingTelemetryRow row;
    row.table_id = table.table_id;
    row.schema_name = table.schema_name;
    row.table_name = table.table_name;
    row.columnar_mode = mode_str;
    if (key.col_id == kSystemPkColId) {
      row.column_name = "_pk";
    } else if (key.col_id == kSystemCommitTsColId) {
      row.column_name = "_commit_ts";
    } else if (auto idx = table.FindColumnIndexById(key.col_id);
               idx.has_value()) {
      row.column_name = table.columns[*idx].name;
    } else {
      row.column_name = "col#" + std::to_string(key.col_id);
    }
    row.encoding =
        std::string(PaxEncodingName(static_cast<PaxEncoding>(key.encoding)));
    row.mini_block_count = acc.mini_block_count;
    row.row_count = acc.row_count;
    row.encoded_bytes = acc.encoded_bytes;
    row.compressed_bytes = acc.compressed_bytes;

    const size_t elem_bytes = (key.col_id == kSystemCommitTsColId)
                                  ? size_t{8}
                                  : PaxFixedElementWidth(acc.type_id);
    const uint64_t denom = std::max<uint64_t>(1u, acc.compressed_bytes);
    if (elem_bytes > 0) {
      const uint64_t raw_logical =
          acc.non_null_rows * static_cast<uint64_t>(elem_bytes);
      row.compression_ratio =
          (raw_logical == 0)
              ? 0.0
              : static_cast<double>(raw_logical) / static_cast<double>(denom);
    } else {
      row.compression_ratio = (acc.encoded_bytes == 0)
                                  ? 0.0
                                  : static_cast<double>(acc.encoded_bytes) /
                                        static_cast<double>(denom);
    }
    out->push_back(std::move(row));
  }
}

// =============================================================================
// Private Helpers
// =============================================================================

std::vector<std::shared_ptr<ColumnarReplica>>
ColumnarManager::SnapshotAllReplicas() const {
  std::shared_lock<std::shared_mutex> lock(registry_mu_);
  std::vector<std::shared_ptr<ColumnarReplica>> out;
  out.reserve(replicas_by_table_.size());
  for (const auto& [_, rep] : replicas_by_table_) {
    if (rep != nullptr) {
      out.push_back(rep);
    }
  }
  return out;
}

Status ColumnarManager::SyncOneReplica(
    const std::shared_ptr<ColumnarReplica>& replica) {
  if (replica == nullptr || txn_mgr_ == nullptr) {
    return Status::Ok();
  }

  std::shared_ptr<const TableCatalogEntry> table;
  if (catalog_ != nullptr) {
    auto tbl_res = catalog_->GetTableById(replica->table_id());
    if (tbl_res.ok()) {
      table = tbl_res.value();
    }
  }

  TxnManager* raw_txn_mgr = txn_mgr_;
  const uint32_t tid = replica->table_id();

  return replica->SyncFromChangeStream(
      txn_mgr_->change_stream(), storage_, table,
      [raw_txn_mgr]() -> uint64_t { return raw_txn_mgr->CurrentTimestamp(); },
      [raw_txn_mgr, tid](uint64_t after_ts) -> bool {
        return raw_txn_mgr->HasTableWritesAfter(tid, after_ts);
      },
      config_.delta_flush_bytes, &sync_driver_.stopped_flag());
}

void ColumnarManager::RecordRetiredReplicaIdLocked(uint64_t replica_id) {
  if (replica_id == 0) {
    return;
  }
  if (retired_replica_ids_.insert(replica_id).second) {
    retired_replica_order_.push_back(replica_id);
    while (retired_replica_order_.size() > kMaxTrackedRetiredReplicaIds) {
      retired_replica_ids_.erase(retired_replica_order_.front());
      retired_replica_order_.pop_front();
    }
  }
}

void ColumnarManager::RegisterReplica(
    std::shared_ptr<ColumnarReplica> replica) {
  if (replica == nullptr) {
    return;
  }

  const uint32_t tid = replica->table_id();
  const uint64_t rid = replica->replica_id();

  // Verify strictly OUTSIDE `registry_mu_` (preserving lock order) that the
  // manager is not stopping and `Catalog` still owns this exact `READY`
  // `replica_id` (closing the post-MDL TOCTOU window against concurrent
  // `DROP TABLE`, disable, `TRUNCATE`, or full-table rewrite).
  if (sync_driver_.IsStopped()) {
    replica->StopAndDetach();
    return;
  }
  if (catalog_ != nullptr) {
    auto tbl_res = catalog_->GetTableById(tid);
    if (!tbl_res.ok() || tbl_res.value() == nullptr ||
        !tbl_res.value()->HasReadyColumnarReplica() ||
        tbl_res.value()->columnar_replica->replica_id != rid) {
      replica->StopAndDetach();
      return;
    }
  }

  std::shared_ptr<ColumnarReplica> previous;
  std::shared_ptr<ColumnarReplica> rejected;
  {
    std::unique_lock<std::shared_mutex> lock(registry_mu_);
    if (sync_driver_.IsStopped() || retired_replica_ids_.contains(rid) ||
        dropped_table_ids_.contains(tid)) {
      rejected = std::move(replica);
    } else {
      auto it = replicas_by_table_.find(tid);
      if (it != replicas_by_table_.end() && it->second != nullptr &&
          it->second->replica_id() >= rid) {
        // A newer (or identical) replica was already registered for `tid`;
        // refuse to overwrite it with a stale activation.
        rejected = std::move(replica);
      } else if (it != replicas_by_table_.end()) {
        previous = std::move(it->second);
        it->second = std::move(replica);
      } else {
        replicas_by_table_.emplace(tid, std::move(replica));
      }
      active_replica_count_.store(replicas_by_table_.size(),
                                  std::memory_order_release);
    }
  }

  if (rejected != nullptr) {
    rejected->StopAndDetach();
  }
  if (previous != nullptr) {
    // Retire the superseded replica's artifact ID strictly outside
    // `registry_mu_` before detaching it so concurrent flushes/compactions stop
    // touching its directory immediately.
    artifact_io_gate_->MarkRetired(previous->replica_id());
    previous->StopAndDetach();
  }
}

Result<ColumnarManager::OpenedReplicaState>
ColumnarManager::TryLoadAndValidateReplicaDir(
    const std::string& replica_dir,
    const std::shared_ptr<const TableCatalogEntry>& table) const {
  ColumnarManifest manifest;
  if (Status st = ColumnarManifest::Load(replica_dir, &manifest); !st.ok()) {
    return st;
  }

  const ColumnarReplicaRuntime& runtime = *table->columnar_replica;
  if (manifest.replica_id != runtime.replica_id ||
      manifest.table_id != table->table_id) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "ColumnarManifest identity mismatch: expected (rid={}, tid={}), got "
        "(rid={}, tid={})",
        runtime.replica_id, table->table_id, manifest.replica_id,
        manifest.table_id);
  }

  std::unordered_set<std::string> referenced_files;
  referenced_files.insert(kColumnarManifestFilename);

  std::vector<std::shared_ptr<LiveSegment>> segments;
  segments.reserve(manifest.segments.size());

  for (const ManifestSegmentEntry& entry : manifest.segments) {
    referenced_files.insert(entry.pax_filename);
    const std::string pax_path =
        (fs::path(replica_dir) / entry.pax_filename).string();
    auto reader_res = PaxSegmentReader::Open(pax_path, memory_pool_);
    if (!reader_res.ok()) {
      return reader_res.status();
    }

    std::shared_ptr<SegmentDeleteMap> del_map;
    std::string del_path;
    if (!entry.del_filename.empty()) {
      referenced_files.insert(entry.del_filename);
      del_path = (fs::path(replica_dir) / entry.del_filename).string();
      auto del_res = SegmentDeleteMap::Load(del_path, memory_pool_);
      if (!del_res.ok()) {
        return del_res.status();
      }
      del_map = std::move(del_res).value();
    } else {
      del_map = std::make_shared<SegmentDeleteMap>(memory_pool_);
    }

    auto live = std::make_shared<LiveSegment>();
    live->segment_id = entry.segment_id;
    live->pax_filename = entry.pax_filename;
    live->del_filename = entry.del_filename;
    live->pax_path = pax_path;
    live->del_path = del_path;
    live->reader = std::move(reader_res).value();
    live->delete_map = std::move(del_map);
    live->row_count = live->reader->Footer().total_rows;
    live->file_size_bytes = live->reader->FileSizeBytes();
    live->uncompressed_bytes =
        ComputeSegmentUncompressedBytes(live->reader->Footer());
    live->min_commit_ts = live->reader->Footer().min_commit_ts;
    live->max_commit_ts = live->reader->Footer().max_commit_ts;
    segments.push_back(std::move(live));
  }

  // Delete any unreferenced orphan `.pax`/`.del` files inside `replica_dir`
  // left behind by a crash between writing a segment and renaming `manifest.pb`.
  std::error_code ec;
  for (const auto& entry : fs::directory_iterator(replica_dir, ec)) {
    if (ec) {
      break;
    }
    const std::string name = entry.path().filename().string();
    if (entry.is_regular_file(ec) && !referenced_files.contains(name)) {
      fs::remove(entry.path(), ec);
    }
  }

  return OpenedReplicaState{
      .manifest = std::move(manifest),
      .segments = std::move(segments),
  };
}

Status ColumnarManager::ReplayDeltaTailIntoReplica(
    const std::shared_ptr<ColumnarReplica>& replica,
    const std::shared_ptr<const TableCatalogEntry>& table, uint64_t min_ts,
    uint64_t max_ts) const {
  if (min_ts > max_ts) {
    return Status::Ok();
  }

  const uint32_t sid = table->effective_storage_id();
  const std::string prefix = KeyCodec::EncodeTablePrefix(sid);
  const std::string prefix_end = KeyCodec::PrefixUpperBound(prefix);

  return storage_->ForEachRawDataDeltaInRange(
      prefix, prefix_end, min_ts, max_ts,
      [&](std::string_view logical_key, uint64_t commit_ts, bool is_delete,
          std::string_view value) -> Status {
        if (logical_key.size() < 6) {
          return Status::Ok();
        }
        ChangeEvent ev;
        ev.table_id = table->table_id;
        ev.commit_ts = commit_ts;
        ev.op = is_delete ? ChangeOp::DELETE : ChangeOp::PUT;
        ev.logical_pk.assign(logical_key.data() + 6, logical_key.size() - 6);
        if (!is_delete) {
          ev.row_payload.assign(value.data(), value.size());
        }
        return replica->ApplySingleEvent(ev);
      });
}

}  // namespace rocksql
