#pragma once

// =============================================================================
// sidecar/sidecar_index_manager_base.hpp — Shared CRTP Sidecar Index Manager
// =============================================================================
//
// Shared control-plane CRTP base for all secondary-index sidecar managers
// (`GraphIndexManager`, `SpatialIndexManager`, and subsequently
// `VectorIndexManager` and `TextIndexManager`). Consolidates every piece of
// non-domain lifecycle machinery into one audited implementation:
//
//   - `SidecarEngine` contract (`kind`, `ArtifactDirPath`, `RecoverOnOpen`,
//     `Stop`, `ActiveCount`, `WakeSync`, `FlushAll`, `CompactEligible`,
//     `MinDurableAppliedTs`, `OnDdlOpsCommitted`, `ReclaimRetiredArtifact`,
//     `PrebuildIndexSnapshotToDir`, `ActivatePrebuiltBackfill`).
//   - Tombstone-fenced publication (`RegisterIndexIfLive`) preventing late
//     recoveries/activations from resurrecting dropped or artifact-rotated
//     indexes.
//   - Shared `rocksql::ArtifactIoGate` coordinating on-disk writers against
//     deferred directory reclamation (`ReclaimRetiredArtifact`).
//   - Memory budget reservation with deterministic LRU eviction
//     (`TryReserveWithLruEviction`) using `SelectLruEvictionVictims` and
//     epoch-checked `IndexT::TryEvictFromMemory(expected_epoch)`.
//   - Cooperative `ChangeStream` batch drain (`DrainStreamBatchesLocked`),
//     monotonic schema refresh (`ApplyEventWithCatalogRefresh` skipping
//     `ToastCodec::IsMissingBlobError`), continuous-lock `RESYNC_REQUIRED`
//     rebuild handoff (`DoResyncOne`), single-flight cold reload
//     (`TriggerReloadIfEvicted` / `ReloadOneIndex`), and sliced
//     `EnsureResident` / `WaitForVisibleTs` waiting.
//   - Deterministic `index_id`-sorted telemetry collection
//     (`CollectTelemetryRows`).
//
// Required `Derived` Traits (private/protected with
// `friend class SidecarIndexManagerBase<Derived, IndexT>`):
//   - `static constexpr SidecarKind kSidecarKind`
//   - `static constexpr std::string_view kArtifactRootSubdir`
//   - `static constexpr std::string_view kArtifactDirPrefix`
//   - `static constexpr MemoryPoolKind kMemoryPoolKind`
//   - `static constexpr std::string_view kManagerName`
//   - `static constexpr std::string_view kLogPrefix`
//   - `static constexpr uint64_t kSyncFairKey`
//   - `static constexpr uint64_t kCompactFairKey`
//   - `static constexpr uint64_t kReloadFairKey`
//   - `static constexpr bool kSyncBeforeCompactIndex`
//   - `static constexpr bool kForceCompactOnFlush`
//
// Required `Derived` CRTP Domain Hooks:
//   - `bool MatchesIndexEntry(const IndexCatalogEntry& entry) const noexcept`
//   - `bool IsValidIndexEntry(const TableCatalogEntry& table,
//                            const IndexCatalogEntry& entry) const noexcept`
//   - `Status DoPrebuildSnapshotToDir(
//          const std::shared_ptr<const TableCatalogEntry>& table,
//          const IndexCatalogEntry& entry, uint64_t snapshot_ts,
//          const std::function<Status()>& cancel_check)`
//   - `Result<std::shared_ptr<IndexT>> DoOpenOrRecoverIndex(
//          std::shared_ptr<const TableCatalogEntry> table,
//          const IndexCatalogEntry& entry, const std::string& artifact_dir,
//          ChangeStream::Subscription pre_sub, uint64_t backfill_read_ts,
//          uint64_t commit_ts, bool is_prebuilt_activation)`
//   - `Result<std::shared_ptr<IndexT>> DoBuildFreshIndex(
//          std::shared_ptr<const TableCatalogEntry> table,
//          const IndexCatalogEntry& entry, const std::string& artifact_dir,
//          ChangeStream::Subscription sub, uint64_t snap_ts)`
//   - `Status DoApplyEvent(const std::shared_ptr<IndexT>& idx,
//                          const ChangeEvent& ev)`
//   - `void DoRefreshTableSchema(
//          const std::shared_ptr<IndexT>& idx,
//          std::shared_ptr<const TableCatalogEntry> latest_table)`
//   - `bool DoShouldCompactEligible(const std::shared_ptr<IndexT>& idx,
//                                   uint64_t safe_gc_ts) const`
//   - `void DoMaybeScheduleCompaction(const std::shared_ptr<IndexT>& idx)`
//   - `Status DoCompactOne(const std::shared_ptr<IndexT>& idx,
//                          uint64_t safe_gc_ts, bool force)`
//       (disk writes must be guarded by `artifact_io_gate_->TryBeginWrite(...)`)
//   - `Status DoReloadOne(const std::shared_ptr<IndexT>& idx,
//                         uint64_t reload_epoch)`
//   - `Status DoResyncOne(const std::shared_ptr<IndexT>& idx)`
//       (precondition: caller holds `idx->sync_mutex()`)
//   - Optional hook: `void DoOnIndexActivated(const std::shared_ptr<IndexT>&)`
//
// Strict Lock-Ordering Invariant (TSan-Critical):
//   - NEVER hold `registry_mu_` across `Catalog` lookups, disk I/O,
//     `IndexT::sync_mutex()`, `IndexT::MarkDroppingAndClose()`,
//     `artifact_io_gate_->MarkRetired*()`, `ScopedBlockingWait`, or
//     `sync_driver_.StopAndDrain()`.
//   - Per-index lock order is strictly:
//       `sync_mu_` -> `mu_` -> `{residency_gate_.mu_ (leaf), wait_mu_ (leaf)}`.
//   - `ArtifactIoGate::mu_` is a strict leaf mutex; blocking waits inside
//     `MarkRetiredAndWait()` enter `ScopedBlockingWait` outside any other lock.
//
// Destruction-Order Invariant:
//   - Derived destructors MUST call `Stop()` before derived members (such as
//     `config_`) are destroyed, because `~SidecarIndexManagerBase()` executes
//     only after derived members have already torn down.
//
// Layer Boundary Invariant:
//   - Lives strictly in `src/sidecar/` (`rocksql_sidecars`): depends only on
//     `common/`, `runtime/`, `storage/`, `txn/`, `catalog/`, and `sidecar/`
//     (zero `execution/`, `ddl/`, `server/`, or RocksDB headers).
// =============================================================================

#include <fmt/format.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "catalog/catalog.hpp"
#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"
#include "common/obs/blocking_wait_scope.hpp"
#include "common/obs/logging.hpp"
#include "common/obs/session_activity.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/sidecar_residency.hpp"
#include "runtime/sidecar_sync_driver.hpp"
#include "sidecar/artifact_io_gate.hpp"
#include "sidecar/sidecar_engine.hpp"
#include "storage/storage_access.hpp"
#include "txn/change_stream.hpp"

namespace rocksql {

class TxnManager;

// Non-template compile-firewall bridges defined in
// `sidecar_index_manager_base.cpp` so this public CRTP header avoids pulling
// `txn/txn_manager.hpp` (and transitively `txn/txn.hpp`),
// `catalog/deferred_drop_queue.hpp`, `storage/toast_codec.hpp`, and
// `common/base/atomic_file.hpp` into every translation unit that includes a
// secondary index manager header.
namespace sidecar_detail {

[[nodiscard]] ChangeStream* GetChangeStream(TxnManager* txn_mgr) noexcept;
[[nodiscard]] uint64_t GetCurrentTimestamp(TxnManager* txn_mgr) noexcept;
[[nodiscard]] bool HasTableWritesAfter(TxnManager* txn_mgr, uint32_t table_id,
                                       uint64_t ts);
[[nodiscard]] std::vector<uint64_t> CollectPendingSidecarArtifacts(
    Catalog* catalog, SidecarKind kind);
[[nodiscard]] bool IsMissingBlobError(const Status& st) noexcept;
[[nodiscard]] size_t SweepOrphanPrefixDirs(
    const std::filesystem::path& root_dir, std::string_view prefix,
    const std::function<bool(uint64_t)>& is_live_id) noexcept;
[[nodiscard]] size_t SweepTempFiles(
    const std::filesystem::path& dir_path) noexcept;

}  // namespace sidecar_detail

template <typename Derived, typename IndexT>
class SidecarIndexManagerBase : public SidecarEngine {
 public:
  SidecarIndexManagerBase(StorageAccess* storage, TxnManager* txn_mgr,
                          Catalog* catalog, RootMemoryPool* memory_pool,
                          CooperativeScheduler* scheduler)
      : storage_(storage),
        txn_mgr_(txn_mgr),
        catalog_(catalog),
        memory_pool_(memory_pool),
        scheduler_(scheduler),
        sync_driver_(
            scheduler, Derived::kSyncFairKey, Derived::kCompactFairKey,
            [this]() { (void)SyncAllNow(); },
            [this](uint64_t safe_gc_ts) {
              (void)CompactEligible(safe_gc_ts, /*schedule_async=*/false);
            }) {}

  ~SidecarIndexManagerBase() noexcept override { Stop(); }

  SidecarIndexManagerBase(const SidecarIndexManagerBase&) = delete;
  SidecarIndexManagerBase& operator=(const SidecarIndexManagerBase&) = delete;
  SidecarIndexManagerBase(SidecarIndexManagerBase&&) = delete;
  SidecarIndexManagerBase& operator=(SidecarIndexManagerBase&&) = delete;

  // --- SidecarEngine Identity & Paths --------------------------------------

  [[nodiscard]] SidecarKind kind() const noexcept override {
    return Derived::kSidecarKind;
  }

  // Returns `<data_dir>/<kArtifactRootSubdir>`.
  [[nodiscard]] std::filesystem::path RootDir() const {
    if (storage_ == nullptr) {
      return {};
    }
    return std::filesystem::path(storage_->data_dir()) /
           Derived::kArtifactRootSubdir;
  }

  // Returns `<data_dir>/<kArtifactRootSubdir>/<kArtifactDirPrefix><aid>`.
  [[nodiscard]] std::filesystem::path ArtifactDirPath(
      uint64_t artifact_id) const override {
    return RootDir() /
           fmt::format("{}{}", Derived::kArtifactDirPrefix, artifact_id);
  }

  // --- Startup Recovery & Shutdown -----------------------------------------

  // Creates the subsystem root dir, retains both live catalog artifacts and
  // pending `DeferredDropQueue` artifacts, sweeps orphan directories and stray
  // `.tmp*` files, and invokes `DoOpenOrRecoverIndex` under a Dekker-fenced
  // `ChangeStream` subscription for each valid live index.
  [[nodiscard]] Status RecoverOnOpen() override {
    if (storage_ == nullptr || catalog_ == nullptr || txn_mgr_ == nullptr) {
      return Status::Ok();
    }

    const std::filesystem::path root_dir = RootDir();
    if (!root_dir.empty()) {
      std::error_code ec;
      std::filesystem::create_directories(root_dir, ec);
      std::error_code exists_ec;
      if (ec && (!std::filesystem::exists(root_dir, exists_ec) || exists_ec)) {
        return Status::Errorf(
            SqlState::INTERNAL_ERROR,
            "{}::RecoverOnOpen create_directories failed: {}",
            Derived::kManagerName, ec.message());
      }
    }

    struct PendingRecover {
      std::shared_ptr<const TableCatalogEntry> table;
      IndexCatalogEntry index_entry;
    };
    std::vector<PendingRecover> to_recover;
    std::unordered_set<uint64_t> owned_artifact_ids;

    for (const auto& tbl : catalog_->ListTables()) {
      if (tbl == nullptr) {
        continue;
      }
      for (const IndexCatalogEntry& idx : tbl->indexes) {
        if (!derived().MatchesIndexEntry(idx) ||
            idx.sidecar_artifact_id == 0u) {
          continue;
        }
        if (!derived().IsValidIndexEntry(*tbl, idx)) {
          RSQL_LOG(OPS, WARN, "sidecar_index_recover_invalid_metadata_skipped",
                   KV("manager", Derived::kManagerName),
                   KV("index_id", idx.index_id),
                   KV("artifact_id", idx.sidecar_artifact_id));
          continue;
        }
        owned_artifact_ids.insert(idx.sidecar_artifact_id);
        to_recover.push_back(PendingRecover{tbl, idx});
      }
    }

    // Retain pending `DeferredDropQueue` artifacts so startup orphan cleanup
    // never deletes directories awaiting MVCC-safe physical reclamation.
    for (uint64_t aid : sidecar_detail::CollectPendingSidecarArtifacts(
             catalog_, Derived::kSidecarKind)) {
      owned_artifact_ids.insert(aid);
    }

    // Sweep orphaned `<prefix><id>` directories and stray `.tmp*` entries.
    (void)sidecar_detail::SweepOrphanPrefixDirs(
        root_dir, Derived::kArtifactDirPrefix,
        [&](uint64_t id) { return owned_artifact_ids.contains(id); });
    for (const PendingRecover& item : to_recover) {
      (void)sidecar_detail::SweepTempFiles(
          ArtifactDirPath(item.index_entry.sidecar_artifact_id));
    }

    for (const PendingRecover& item : to_recover) {
      const std::filesystem::path dir =
          ArtifactDirPath(item.index_entry.sidecar_artifact_id);

      // Dekker fence: subscribe strictly BEFORE sampling `recovered_ts` so zero
      // commits between tail replay and live streaming can ever be missed.
      ChangeStream::Subscription sub;
      const uint64_t recovered_ts =
          SubscribeWithDekkerTs(item.table->table_id, &sub);

      auto idx_res = derived().DoOpenOrRecoverIndex(
          item.table, item.index_entry, dir.string(), std::move(sub),
          /*backfill_read_ts=*/recovered_ts, /*commit_ts=*/recovered_ts,
          /*is_prebuilt_activation=*/false);
      if (!idx_res.ok()) {
        return idx_res.status();
      }
      if (idx_res.value() != nullptr) {
        (void)RegisterIndexIfLive(std::move(idx_res).value());
      }
    }

    return Status::Ok();
  }

  // Halts background scheduling, drains in-flight tasks, detaches all live
  // indexes, and closes their subscriptions/memory outside `registry_mu_`.
  // Idempotent.
  void Stop() noexcept override {
    sync_driver_.StopAndDrain();

    std::vector<std::shared_ptr<IndexT>> all;
    {
      std::unique_lock<std::shared_mutex> lk(registry_mu_);
      all.reserve(indexes_.size());
      for (auto& [iid, idx] : indexes_) {
        (void)iid;
        all.push_back(std::move(idx));
      }
      indexes_.clear();
      active_index_count_.store(0u, std::memory_order_release);
    }

    for (const auto& idx : all) {
      if (idx != nullptr) {
        idx->MarkDroppingAndClose();
      }
    }
  }

  // --- Registry Accessors --------------------------------------------------

  [[nodiscard]] std::shared_ptr<IndexT> GetIndex(uint32_t index_id) const {
    std::shared_lock<std::shared_mutex> lk(registry_mu_);
    const auto it = indexes_.find(index_id);
    return (it != indexes_.end()) ? it->second : nullptr;
  }

  [[nodiscard]] size_t ActiveCount() const noexcept override {
    return active_index_count_.load(std::memory_order_acquire);
  }

  [[nodiscard]] size_t ActiveIndexCount() const noexcept {
    return ActiveCount();
  }

  // --- Online DDL Backfill, Activation & Table Lifecycle -------------------

  [[nodiscard]] Status PrebuildIndexSnapshotToDir(
      const std::shared_ptr<const TableCatalogEntry>& table,
      const IndexCatalogEntry& index_entry, uint64_t snapshot_ts,
      const std::function<Status()>& cancel_check = {}) override {
    if (table == nullptr || !derived().MatchesIndexEntry(index_entry) ||
        index_entry.sidecar_artifact_id == 0u ||
        !derived().IsValidIndexEntry(*table, index_entry)) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "{}::PrebuildIndexSnapshotToDir: invalid index metadata",
          Derived::kManagerName);
    }

    return derived().DoPrebuildSnapshotToDir(table, index_entry, snapshot_ts,
                                             cancel_check);
  }

  // Activates a pre-built index after DDL commit, delegating snapshot load and
  // `(backfill_read_ts, commit_ts]` catch-up to `DoOpenOrRecoverIndex`.
  [[nodiscard]] Status ActivatePrebuiltIndex(
      const std::shared_ptr<const TableCatalogEntry>& table,
      const IndexCatalogEntry& index_entry,
      ChangeStream::Subscription pre_backfill_sub, uint64_t backfill_read_ts,
      uint64_t commit_ts) {
    if (table == nullptr || !derived().MatchesIndexEntry(index_entry) ||
        index_entry.sidecar_artifact_id == 0u ||
        !derived().IsValidIndexEntry(*table, index_entry)) {
      pre_backfill_sub.Close();
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "{}::ActivatePrebuiltIndex: invalid index",
                            Derived::kManagerName);
    }

    const std::filesystem::path dir =
        ArtifactDirPath(index_entry.sidecar_artifact_id);
    auto idx_res = derived().DoOpenOrRecoverIndex(
        table, index_entry, dir.string(), std::move(pre_backfill_sub),
        backfill_read_ts, commit_ts, /*is_prebuilt_activation=*/true);
    if (!idx_res.ok()) {
      return idx_res.status();
    }

    std::shared_ptr<IndexT> idx = std::move(idx_res).value();
    if (idx != nullptr && RegisterIndexIfLive(idx)) {
      derived().DoOnIndexActivated(idx);
      WakeSync();
    }
    return Status::Ok();
  }

  // Dispatches post-commit activation for a prebuilt sidecar index strictly
  // after releasing the commit leader lock, falling back to
  // `OnTableCommitted()` on activation error.
  void ActivatePrebuiltBackfill(PrebuiltSidecarBackfill& pb, Catalog* catalog,
                                TxnManager* txn_mgr) override {
    if (catalog == nullptr || txn_mgr == nullptr) {
      return;
    }

    pb.DisarmCleanup();

    auto tbl_res = catalog->GetTableById(pb.table_id);
    if (!tbl_res.ok() || tbl_res.value() == nullptr) {
      return;
    }
    const std::shared_ptr<const TableCatalogEntry>& table = tbl_res.value();

    for (const IndexCatalogEntry& idx : table->indexes) {
      if (idx.index_id == pb.index_id && derived().MatchesIndexEntry(idx) &&
          idx.sidecar_artifact_id == pb.new_replica_id) {
        const uint64_t commit_ts = sidecar_detail::GetCurrentTimestamp(txn_mgr);
        Status act_st =
            ActivatePrebuiltIndex(table, idx, std::move(pb.pre_backfill_sub),
                                  pb.backfill_read_ts, commit_ts);
        if (!act_st.ok()) {
          RSQL_LOG(OPS, WARN, "sidecar_index_activate_prebuilt_failed",
                   KV("manager", Derived::kManagerName),
                   KV("table_id", pb.table_id), KV("index_id", pb.index_id),
                   KV("artifact_id", pb.new_replica_id),
                   KV("msg", act_st.message()),
                   KV("falling_back_to_post_commit_build", true));
          if (Status fb_st = OnTableCommitted(table, commit_ts); !fb_st.ok()) {
            RSQL_LOG(OPS, WARN, "sidecar_index_fallback_build_failed",
                     KV("manager", Derived::kManagerName),
                     KV("table_id", pb.table_id), KV("index_id", pb.index_id),
                     KV("artifact_id", pb.new_replica_id),
                     KV("msg", fb_st.message()));
          }
        }
        break;
      }
    }
  }

  // Detaches dropped or artifact-rotated indexes, refreshes surviving indexes
  // (e.g., O(1) `ALTER TABLE ADD/DROP/RENAME COLUMN`), and builds freshly
  // rotated artifacts (e.g., `TRUNCATE TABLE` / rewrite).
  [[nodiscard]] Status OnTableCommitted(
      const std::shared_ptr<const TableCatalogEntry>& table,
      uint64_t commit_ts = 0) {
    if (table == nullptr || storage_ == nullptr || txn_mgr_ == nullptr) {
      return Status::Ok();
    }

    auto has_matching_index_id = [&](uint32_t iid) noexcept {
      for (const IndexCatalogEntry& idx : table->indexes) {
        if (idx.index_id == iid && derived().MatchesIndexEntry(idx)) {
          return true;
        }
      }
      return false;
    };
    auto has_exact_artifact = [&](uint32_t iid, uint64_t aid) noexcept {
      for (const IndexCatalogEntry& idx : table->indexes) {
        if (idx.index_id == iid && derived().MatchesIndexEntry(idx) &&
            idx.sidecar_artifact_id == aid) {
          return true;
        }
      }
      return false;
    };

    // Phase 1: Detach dropped or artifact-rotated indexes under `registry_mu_`.
    std::vector<std::shared_ptr<IndexT>> to_drop;
    {
      std::unique_lock<std::shared_mutex> lk(registry_mu_);
      for (const IndexCatalogEntry& idx : table->indexes) {
        if (derived().MatchesIndexEntry(idx) &&
            idx.sidecar_artifact_id != 0u) {
          uint64_t& latest = latest_artifact_by_index_[idx.index_id];
          latest = std::max(latest, idx.sidecar_artifact_id);
        }
      }
      for (auto it = indexes_.begin(); it != indexes_.end();) {
        const auto& cur = it->second;
        if (cur != nullptr && cur->table_id() == table->table_id &&
            !has_exact_artifact(cur->index_id(), cur->artifact_id())) {
          retired_artifact_ids_.insert(cur->artifact_id());
          if (!has_matching_index_id(cur->index_id())) {
            dropped_index_ids_.insert(cur->index_id());
          }
          to_drop.push_back(std::move(it->second));
          it = indexes_.erase(it);
          continue;
        }
        ++it;
      }
      active_index_count_.store(indexes_.size(), std::memory_order_release);
    }

    // Retire and close strictly outside `registry_mu_`.
    for (const auto& d : to_drop) {
      RetireAndDropIndex(d);
    }

    // Phase 2: Refresh surviving indexes or initialize newly rotated artifacts.
    for (const IndexCatalogEntry& idx : table->indexes) {
      if (!derived().MatchesIndexEntry(idx) || idx.sidecar_artifact_id == 0u ||
          !derived().IsValidIndexEntry(*table, idx)) {
        continue;
      }

      if (auto existing = GetIndex(idx.index_id);
          existing != nullptr &&
          existing->artifact_id() == idx.sidecar_artifact_id) {
        derived().DoRefreshTableSchema(existing, table);
        const Status sync_st = SyncOneIndex(existing);
        if (sync_st.ok() && commit_ts > 0u && txn_mgr_ != nullptr &&
            existing->state() == SidecarResidencyState::READY &&
            !sidecar_detail::HasTableWritesAfter(txn_mgr_, table->table_id,
                                                 commit_ts)) {
          existing->AdvanceVisibleTs(commit_ts);
        }
        continue;
      }

      ChangeStream::Subscription sub;
      const uint64_t snap_ts = SubscribeWithDekkerTs(table->table_id, &sub);
      const std::filesystem::path dir =
          ArtifactDirPath(idx.sidecar_artifact_id);
      auto built_res = derived().DoBuildFreshIndex(table, idx, dir.string(),
                                                   std::move(sub), snap_ts);
      if (!built_res.ok()) {
        return built_res.status();
      }
      if (built_res.value() != nullptr) {
        (void)RegisterIndexIfLive(std::move(built_res).value());
      }
    }

    return Status::Ok();
  }

  void OnIndexDropped(uint32_t index_id) {
    std::shared_ptr<IndexT> removed;
    {
      std::unique_lock<std::shared_mutex> lk(registry_mu_);
      dropped_index_ids_.insert(index_id);
      const auto it = indexes_.find(index_id);
      if (it != indexes_.end()) {
        if (it->second != nullptr) {
          retired_artifact_ids_.insert(it->second->artifact_id());
        }
        removed = std::move(it->second);
        indexes_.erase(it);
        active_index_count_.store(indexes_.size(), std::memory_order_release);
      }
    }

    RetireAndDropIndex(removed);
  }

  void OnTableDropped(uint32_t table_id) {
    std::vector<std::shared_ptr<IndexT>> removed;
    {
      std::unique_lock<std::shared_mutex> lk(registry_mu_);
      dropped_table_ids_.insert(table_id);
      for (auto it = indexes_.begin(); it != indexes_.end();) {
        if (it->second != nullptr && it->second->table_id() == table_id) {
          dropped_index_ids_.insert(it->second->index_id());
          retired_artifact_ids_.insert(it->second->artifact_id());
          removed.push_back(std::move(it->second));
          it = indexes_.erase(it);
        } else {
          ++it;
        }
      }
      active_index_count_.store(indexes_.size(), std::memory_order_release);
    }

    for (const auto& idx : removed) {
      RetireAndDropIndex(idx);
    }
  }

  void OnDdlOpsCommitted(std::span<const SidecarDdlOp> ops,
                         uint64_t commit_ts) override {
    if (catalog_ == nullptr || ops.empty()) {
      return;
    }

    for (const SidecarDdlOp& op : ops) {
      if (op.kind != Derived::kSidecarKind) {
        continue;
      }
      if (op.action == SidecarDdlAction::DROP_TABLE) {
        OnTableDropped(op.table_id);
      } else if (op.action == SidecarDdlAction::DROP_INDEX &&
                 op.index_id != 0u) {
        OnIndexDropped(op.index_id);
      } else if (op.action == SidecarDdlAction::ACTIVATE_OR_REFRESH &&
                 op.table_id != 0u) {
        auto tbl_res = catalog_->GetTableById(op.table_id);
        if (tbl_res.ok() && tbl_res.value() != nullptr) {
          LogIfError(LogComp::OPS, LogLevel::WARN,
                     "sidecar_index_post_commit_refresh_failed",
                     OnTableCommitted(tbl_res.value(), commit_ts),
                     KV("manager", Derived::kManagerName),
                     KV("table_id", op.table_id));
        }
      }
    }
  }

  // Physically removes the retired artifact directory once `DeferredDropQueue`
  // confirms all older MVCC snapshots have completed and all in-flight writers
  // have drained out of `artifact_io_gate_`.
  void ReclaimRetiredArtifact(uint64_t artifact_id) noexcept override {
    if (artifact_id == 0u || storage_ == nullptr) {
      return;
    }

    {
      std::unique_lock<std::shared_mutex> lk(registry_mu_);
      retired_artifact_ids_.insert(artifact_id);
    }

    // Wait strictly outside `registry_mu_` so active writers can finish and
    // no racing writer can recreate files after `remove_all`.
    artifact_io_gate_->MarkRetiredAndWait(artifact_id);
    std::error_code ec;
    std::filesystem::remove_all(ArtifactDirPath(artifact_id), ec);
  }

  // --- Cooperative Sync, Residency & Bounded Catch-Up ----------------------

  void WakeSync() noexcept override {
    sync_driver_.WakeSync(ActiveCount() > 0u);
  }

  [[nodiscard]] Status SyncAllNow() {
    const std::vector<std::shared_ptr<IndexT>> all = SnapshotAllIndexes();
    Status first_err = Status::Ok();
    for (const auto& idx : all) {
      if (sync_driver_.IsStopped()) {
        break;
      }
      if (Status st = SyncOneIndex(idx); !st.ok() && first_err.ok()) {
        first_err = std::move(st);
      }
    }
    return first_err;
  }

  [[nodiscard]] Status SyncIndexNow(uint32_t index_id) {
    auto idx = GetIndex(index_id);
    return (idx != nullptr) ? SyncOneIndex(idx) : Status::Ok();
  }

  // Ensures `index_id` (optionally matching `expected_artifact_id` when != 0)
  // is resident (`READY`), triggering single-flight cold reload if `EVICTED`
  // and waiting cooperatively up to `timeout_ms`.
  [[nodiscard]] Result<bool> EnsureResident(
      uint32_t index_id, uint64_t timeout_ms = 5000,
      uint64_t expected_artifact_id = 0,
      const SessionActivity* activity = nullptr,
      const std::atomic<bool>* cancel_flag = nullptr) {
    return AwaitIndexState(index_id, expected_artifact_id,
                           /*require_exact_artifact=*/false, /*target_ts=*/0u,
                           timeout_ms, activity, cancel_flag);
  }

  // Wakes live sync (or triggers single-flight cold reload if `EVICTED`) and
  // waits up to `timeout_ms` for `index_id` (`expected_artifact_id`) to reach
  // `visible_ts() >= target_ts`.
  [[nodiscard]] Result<bool> WaitForVisibleTs(
      uint32_t index_id, uint64_t expected_artifact_id, uint64_t target_ts,
      uint64_t timeout_ms, const SessionActivity* activity = nullptr,
      const std::atomic<bool>* cancel_flag = nullptr) {
    return AwaitIndexState(index_id, expected_artifact_id,
                           /*require_exact_artifact=*/true, target_ts,
                           timeout_ms, activity, cancel_flag);
  }

  // --- Compaction, Flush & MVCC GC Watermark -------------------------------

  [[nodiscard]] Status CompactEligible(uint64_t safe_gc_ts,
                                       bool schedule_async = false) override {
    if (sync_driver_.IsStopped()) {
      return Status::Ok();
    }
    if (schedule_async && scheduler_ != nullptr && !scheduler_->IsStopping()) {
      (void)sync_driver_.ScheduleCompactionIfIdle(safe_gc_ts);
      return Status::Ok();
    }

    const std::vector<std::shared_ptr<IndexT>> all = SnapshotAllIndexes();
    Status first_err = Status::Ok();
    for (const auto& idx : all) {
      if (sync_driver_.IsStopped() || idx == nullptr || idx->is_dropping() ||
          idx->state() != SidecarResidencyState::READY) {
        continue;
      }
      if (!derived().DoShouldCompactEligible(idx, safe_gc_ts)) {
        continue;
      }
      if (Status st = CompactOneIndex(idx, safe_gc_ts, /*force=*/false);
          !st.ok() && first_err.ok()) {
        first_err = std::move(st);
      }
    }
    return first_err;
  }

  [[nodiscard]] Status CompactIndex(uint32_t index_id, uint64_t safe_gc_ts,
                                    bool force = false) {
    auto idx = GetIndex(index_id);
    if (idx == nullptr || idx->is_dropping()) {
      return Status::Ok();
    }
    if constexpr (Derived::kSyncBeforeCompactIndex) {
      if (Status st = SyncOneIndex(idx); !st.ok()) {
        return st;
      }
    }
    return CompactOneIndex(idx, safe_gc_ts, force);
  }

  [[nodiscard]] Status FlushAll() override {
    if (Status st = SyncAllNow(); !st.ok()) {
      return st;
    }

    const uint64_t safe_gc_ts =
        (storage_ != nullptr) ? storage_->FullHistoryTsLow() : 0u;
    const std::vector<std::shared_ptr<IndexT>> all = SnapshotAllIndexes();
    Status first_err = Status::Ok();
    for (const auto& idx : all) {
      if (idx == nullptr || idx->is_dropping() ||
          idx->state() != SidecarResidencyState::READY) {
        continue;
      }
      if (Status st = CompactOneIndex(idx, safe_gc_ts,
                                      Derived::kForceCompactOnFlush);
          !st.ok() && first_err.ok()) {
        first_err = std::move(st);
      }
    }
    return first_err;
  }

  // Returns the minimum `durable_applied_ts()` across all non-dropping,
  // non-`FAILED` indexes (`READY`, `EVICTED`, `RELOADING`, `RESYNCING`), or
  // `UINT64_MAX` when none exist. Including `EVICTED` / `RELOADING` indexes
  // pins RocksDB's `FullHistoryTsLow()` so concurrent `VACUUM` cannot prune the
  // raw delta tail mid-reload.
  [[nodiscard]] uint64_t MinDurableAppliedTs() const noexcept override {
    std::shared_lock<std::shared_mutex> lk(registry_mu_);
    uint64_t min_ts = std::numeric_limits<uint64_t>::max();
    for (const auto& [iid, idx] : indexes_) {
      (void)iid;
      if (idx != nullptr && !idx->is_dropping() &&
          idx->state() != SidecarResidencyState::FAILED) {
        min_ts = std::min(min_ts, idx->durable_applied_ts());
      }
    }
    return min_ts;
  }

 protected:
  static constexpr uint64_t kReloadFailBackoffNs = 1'000'000'000ULL;
  static constexpr uint64_t kReloadRejectBackoffNs = 100'000'000ULL;

  // Move-only RAII reservation guard targeting `Derived::kMemoryPoolKind`.
  class ScopedSidecarReservation {
   public:
    ScopedSidecarReservation() noexcept = default;
    ScopedSidecarReservation(RootMemoryPool* pool, uint64_t bytes) noexcept
        : pool_(pool), bytes_(bytes) {}
    ~ScopedSidecarReservation() noexcept { Release(); }

    ScopedSidecarReservation(const ScopedSidecarReservation&) = delete;
    ScopedSidecarReservation& operator=(const ScopedSidecarReservation&) =
        delete;

    ScopedSidecarReservation(ScopedSidecarReservation&& other) noexcept
        : pool_(std::exchange(other.pool_, nullptr)),
          bytes_(std::exchange(other.bytes_, 0u)) {}

    ScopedSidecarReservation& operator=(
        ScopedSidecarReservation&& other) noexcept {
      if (this != &other) {
        Release();
        pool_ = std::exchange(other.pool_, nullptr);
        bytes_ = std::exchange(other.bytes_, 0u);
      }
      return *this;
    }

    void Disarm() noexcept { bytes_ = 0u; }

    void Release() noexcept {
      if (pool_ != nullptr && bytes_ > 0u) {
        pool_->ReleaseSidecarIndex(Derived::kMemoryPoolKind, bytes_);
      }
      bytes_ = 0u;
    }

   private:
    RootMemoryPool* pool_ = nullptr;
    uint64_t bytes_ = 0u;
  };

  // Optional hook invoked strictly after `ActivatePrebuiltIndex` registers a
  // live index and before `WakeSync()`.
  void DoOnIndexActivated(const std::shared_ptr<IndexT>& /*idx*/) {}

  [[nodiscard]] std::vector<std::shared_ptr<IndexT>> SnapshotAllIndexes()
      const {
    std::shared_lock<std::shared_mutex> lk(registry_mu_);
    std::vector<std::shared_ptr<IndexT>> out;
    out.reserve(indexes_.size());
    for (const auto& [iid, idx] : indexes_) {
      (void)iid;
      if (idx != nullptr) {
        out.push_back(idx);
      }
    }
    return out;
  }

  // Looks up the live `(TableCatalogEntry, IndexCatalogEntry*)` matching
  // `(table_id, index_id, artifact_id)`. Never call while holding
  // `registry_mu_`.
  [[nodiscard]] bool FetchLiveTableAndEntry(
      uint32_t table_id, uint32_t index_id, uint64_t artifact_id,
      std::shared_ptr<const TableCatalogEntry>* table_out,
      const IndexCatalogEntry** entry_out) const {
    if (catalog_ == nullptr || table_out == nullptr || entry_out == nullptr) {
      return false;
    }
    auto tbl_res = catalog_->GetTableById(table_id);
    if (!tbl_res.ok() || tbl_res.value() == nullptr) {
      return false;
    }
    *table_out = std::move(tbl_res).value();
    for (const IndexCatalogEntry& e : (*table_out)->indexes) {
      if (e.index_id == index_id && derived().MatchesIndexEntry(e) &&
          e.sidecar_artifact_id == artifact_id &&
          derived().IsValidIndexEntry(**table_out, e)) {
        *entry_out = &e;
        return true;
      }
    }
    *entry_out = nullptr;
    return false;
  }

  // Subscribes to `ChangeStream` strictly BEFORE sampling the visible
  // timestamp (Dekker fence) so zero commits are missed between snapshot/tail
  // replay and live streaming.
  [[nodiscard]] uint64_t SubscribeWithDekkerTs(
      uint32_t table_id, ChangeStream::Subscription* sub_out) const {
    ChangeStream* cs = sidecar_detail::GetChangeStream(txn_mgr_);
    if (cs != nullptr && sub_out != nullptr) {
      *sub_out = cs->Subscribe({table_id});
      return sub_out->attached_visible_ts();
    }
    if (sub_out != nullptr) {
      sub_out->Close();
    }
    return sidecar_detail::GetCurrentTimestamp(txn_mgr_);
  }

  void RetireAndDropIndex(const std::shared_ptr<IndexT>& idx) noexcept {
    if (idx != nullptr) {
      artifact_io_gate_->MarkRetired(idx->artifact_id());
      idx->MarkDroppingAndClose();
    }
  }

  // Publishes `idx` into `indexes_` ONLY if its `(index_id, table_id,
  // artifact_id)` has not been concurrently dropped, retired, or superseded by
  // a newer artifact in `Catalog` or registry tombstones. On rejection,
  // immediately calls `idx->MarkDroppingAndClose()`.
  bool RegisterIndexIfLive(std::shared_ptr<IndexT> idx) {
    if (idx == nullptr) {
      return false;
    }

    // Verify liveness in `Catalog` strictly BEFORE acquiring `registry_mu_`.
    if (catalog_ != nullptr) {
      std::shared_ptr<const TableCatalogEntry> live_tbl;
      const IndexCatalogEntry* live_entry = nullptr;
      if (!FetchLiveTableAndEntry(idx->table_id(), idx->index_id(),
                                  idx->artifact_id(), &live_tbl, &live_entry)) {
        idx->MarkDroppingAndClose();
        return false;
      }
    }

    std::shared_ptr<IndexT> replaced;
    bool rejected = false;
    {
      std::unique_lock<std::shared_mutex> lk(registry_mu_);
      const uint32_t iid = idx->index_id();
      const uint32_t tid = idx->table_id();
      const uint64_t aid = idx->artifact_id();

      if (dropped_index_ids_.contains(iid) ||
          dropped_table_ids_.contains(tid) ||
          retired_artifact_ids_.contains(aid)) {
        rejected = true;
      } else if (const auto latest_it = latest_artifact_by_index_.find(iid);
                 latest_it != latest_artifact_by_index_.end() &&
                 latest_it->second > aid) {
        rejected = true;
      } else {
        auto it = indexes_.find(iid);
        if (it != indexes_.end()) {
          if (it->second != nullptr && it->second->artifact_id() > aid) {
            rejected = true;
          } else {
            replaced = std::move(it->second);
            it->second = std::move(idx);
            latest_artifact_by_index_[iid] = aid;
          }
        } else {
          indexes_.emplace(iid, std::move(idx));
          latest_artifact_by_index_[iid] = aid;
        }
        active_index_count_.store(indexes_.size(), std::memory_order_release);
      }
    }

    if (rejected) {
      idx->MarkDroppingAndClose();
      return false;
    }
    RetireAndDropIndex(replaced);
    return true;
  }

  // Attempts to reserve `bytes` from `Derived::kMemoryPoolKind`, invoking
  // `SelectLruEvictionVictims` and epoch-checked `TryEvictFromMemory` strictly
  // outside `registry_mu_` when the sub-cap is tight. Fails fast without
  // evicting any healthy sibling when `bytes` cannot fit even after evicting
  // all eligible candidates.
  [[nodiscard]] bool TryReserveWithLruEviction(uint64_t bytes,
                                               uint32_t exclude_index_id) {
    if (memory_pool_ == nullptr || bytes == 0u) {
      return true;
    }

    const uint64_t limit =
        memory_pool_->SidecarIndexLimitBytes(Derived::kMemoryPoolKind);
    if (limit > 0u && bytes > limit) {
      return false;
    }
    if (memory_pool_->ReserveSidecarIndex(Derived::kMemoryPoolKind, bytes)) {
      return true;
    }

    const std::vector<std::shared_ptr<IndexT>> all = SnapshotAllIndexes();
    if (all.empty()) {
      return false;
    }

    struct CandidateInfo {
      std::shared_ptr<IndexT> index;
      uint64_t captured_epoch = 0;
      size_t candidate_pos = 0;
    };
    ankerl::unordered_dense::map<uint64_t, CandidateInfo> info_by_id;
    info_by_id.reserve(all.size());

    std::vector<LruEvictionCandidate> candidates;
    candidates.reserve(all.size());
    uint64_t total_evictable_bytes = 0;

    for (const auto& idx : all) {
      if (idx == nullptr) {
        continue;
      }
      const uint64_t bytes_used = idx->tracked_bytes();
      const bool evictable = !idx->is_dropping() &&
                             idx->state() == SidecarResidencyState::READY &&
                             bytes_used > 0u;
      if (evictable && idx->index_id() != exclude_index_id) {
        total_evictable_bytes += bytes_used;
      }
      info_by_id.emplace(
          idx->index_id(),
          CandidateInfo{idx, idx->residency_epoch(), candidates.size()});
      candidates.push_back(LruEvictionCandidate{
          .id = idx->index_id(),
          .resident_bytes = bytes_used,
          .last_access_ns = idx->last_access_ns(),
          .evictable = evictable,
      });
    }

    // Never evict healthy siblings when even evicting all eligible candidates
    // cannot free enough budget to cover `bytes`.
    if (limit > 0u) {
      const uint64_t cur_used =
          memory_pool_->SidecarIndexBytes(Derived::kMemoryPoolKind);
      const uint64_t headroom = (limit > cur_used) ? (limit - cur_used) : 0u;
      if (headroom + total_evictable_bytes < bytes) {
        return false;
      }
    }

    for (size_t pass = 0; pass < candidates.size(); ++pass) {
      const std::vector<uint64_t> victim_ids =
          SelectLruEvictionVictims(candidates, bytes, exclude_index_id);
      if (victim_ids.empty()) {
        break;
      }

      for (uint64_t vid : victim_ids) {
        const auto it = info_by_id.find(vid);
        if (it == info_by_id.end() || it->second.index == nullptr) {
          continue;
        }
        candidates[it->second.candidate_pos].evictable = false;
        const std::shared_ptr<IndexT>& victim = it->second.index;

        // Try-lock `sync_mutex()` so LRU eviction never stalls on in-flight
        // compaction/resync and never races on disk files during immediate
        // reload.
        std::unique_lock<std::mutex> slk(victim->sync_mutex(),
                                         std::try_to_lock);
        if (!slk.owns_lock() || victim->is_dropping() ||
            victim->state() != SidecarResidencyState::READY ||
            victim->tracked_bytes() == 0u) {
          continue;
        }

        if (victim->IsDirty()) {
          const uint64_t gc_low =
              (storage_ != nullptr) ? storage_->FullHistoryTsLow() : 0u;
          (void)CompactOneIndexLocked(victim, gc_low, /*force=*/true);
        }

        if (victim->TryEvictFromMemory(it->second.captured_epoch) ||
            victim->state() == SidecarResidencyState::EVICTED) {
          victim->subscription().Close();
        }

        if (memory_pool_->ReserveSidecarIndex(Derived::kMemoryPoolKind,
                                              bytes)) {
          return true;
        }
      }
    }

    return memory_pool_->ReserveSidecarIndex(Derived::kMemoryPoolKind, bytes);
  }

  // Applies `ev` to `idx`, refreshing table metadata monotonically from live
  // `Catalog` once on non-missing-blob `PUT` errors (handling same-transaction
  // O(1) DDL + DML published before post-commit `OnTableCommitted`).
  [[nodiscard]] Status ApplyEventWithCatalogRefresh(
      const std::shared_ptr<IndexT>& idx, const ChangeEvent& ev) {
    Status st = derived().DoApplyEvent(idx, ev);
    if (st.ok() || ev.op != ChangeOp::PUT || catalog_ == nullptr ||
        idx->is_dropping() || sidecar_detail::IsMissingBlobError(st)) {
      return st;
    }

    std::shared_ptr<const TableCatalogEntry> latest;
    const IndexCatalogEntry* entry = nullptr;
    if (!FetchLiveTableAndEntry(idx->table_id(), idx->index_id(),
                                idx->artifact_id(), &latest, &entry)) {
      return st;
    }
    const auto cur_tbl = idx->table();
    if (cur_tbl != nullptr &&
        latest->schema_version <= cur_tbl->schema_version) {
      return st;
    }

    derived().DoRefreshTableSchema(idx, std::move(latest));
    return derived().DoApplyEvent(idx, ev);
  }

  // Drains `ChangeStream` batches with `commit_ts > min_commit_ts` while the
  // caller holds `idx->sync_mutex()`, advancing `visible_ts` strictly at batch
  // boundaries so multi-row transactions remain atomic to concurrent readers.
  [[nodiscard]] Status DrainStreamBatchesLocked(
      ChangeStream* cs, const std::shared_ptr<IndexT>& idx,
      uint64_t min_commit_ts, bool clear_delta_on_error,
      bool* needs_resync_out) {
    if (needs_resync_out != nullptr) {
      *needs_resync_out = false;
    }

    std::vector<ChangeBatch> batches;
    uint64_t resync_ts = 0;

    for (;;) {
      batches.clear();
      const ChangePollStatus poll_st =
          cs->Poll(&idx->subscription(), /*timeout_ms=*/0, &batches,
                   &resync_ts);
      if (poll_st == ChangePollStatus::TIMEOUT ||
          poll_st == ChangePollStatus::CLOSED) {
        break;
      }
      if (poll_st == ChangePollStatus::RESYNC_REQUIRED) {
        if (clear_delta_on_error) {
          idx->ClearDeltaForReplay();
        }
        if (needs_resync_out != nullptr) {
          *needs_resync_out = true;
        }
        break;
      }

      for (const ChangeBatch& batch : batches) {
        for (const ChangeEvent& ev : batch.events) {
          if (ev.table_id != idx->table_id() || ev.commit_ts <= min_commit_ts) {
            continue;
          }
          if (Status ev_st = ApplyEventWithCatalogRefresh(idx, ev);
              !ev_st.ok()) {
            // `ChangeStream::Poll` already advanced `next_seq_no_` past this
            // batch; never return early with a consumed cursor or half-applied
            // batch — trigger an atomic full snapshot resync instead.
            RSQL_LOG(OPS, WARN, "sidecar_index_sync_batch_error_resync",
                     KV("manager", Derived::kManagerName),
                     KV("index_id", idx->index_id()),
                     KV("artifact_id", idx->artifact_id()),
                     KV("err", ev_st.message()));
            if (clear_delta_on_error) {
              idx->ClearDeltaForReplay();
            }
            if (needs_resync_out != nullptr) {
              *needs_resync_out = true;
            }
            return Status::Ok();
          }
          if (idx->state() == SidecarResidencyState::EVICTED) {
            idx->subscription().Close();
            return Status::Ok();
          }
          if (idx->is_dropping() ||
              idx->state() != SidecarResidencyState::READY) {
            return Status::Ok();
          }
        }
        // Advance `visible_ts` strictly after the entire batch succeeds.
        idx->AdvanceVisibleTs(batch.max_commit_ts);
      }
    }

    return Status::Ok();
  }

  [[nodiscard]] Status SyncOneIndex(const std::shared_ptr<IndexT>& idx) {
    if (idx == nullptr || txn_mgr_ == nullptr || idx->is_dropping()) {
      return Status::Ok();
    }

    const SidecarResidencyState st = idx->state();
    if (st == SidecarResidencyState::RELOADING ||
        st == SidecarResidencyState::RESYNCING ||
        st == SidecarResidencyState::FAILED) {
      return Status::Ok();
    }
    if (st == SidecarResidencyState::EVICTED) {
      std::lock_guard<std::mutex> slk(idx->sync_mutex());
      if (idx->state() == SidecarResidencyState::EVICTED) {
        idx->subscription().Close();
      }
      return Status::Ok();
    }

    ChangeStream* cs = sidecar_detail::GetChangeStream(txn_mgr_);
    if (cs == nullptr) {
      return Status::Ok();
    }

    const uint64_t pre_poll_ts = sidecar_detail::GetCurrentTimestamp(txn_mgr_);
    {
      std::lock_guard<std::mutex> slk(idx->sync_mutex());
      if (idx->is_dropping() || idx->state() != SidecarResidencyState::READY ||
          !idx->subscription().is_open()) {
        return Status::Ok();
      }
      bool needs_resync = false;
      (void)DrainStreamBatchesLocked(cs, idx, /*min_commit_ts=*/0u,
                                     /*clear_delta_on_error=*/false,
                                     &needs_resync);
      if (needs_resync) {
        // Hold `sync_mutex()` continuously from drain through rebuild so no
        // concurrent sync can advance `visible_ts` past a skipped event.
        return derived().DoResyncOne(idx);
      }
    }

    if (idx->is_dropping() || idx->state() != SidecarResidencyState::READY) {
      return Status::Ok();
    }

    const uint64_t cur_vis = idx->visible_ts();
    if (pre_poll_ts > cur_vis &&
        !sidecar_detail::HasTableWritesAfter(txn_mgr_, idx->table_id(),
                                             cur_vis)) {
      idx->AdvanceVisibleTs(pre_poll_ts);
    }

    derived().DoMaybeScheduleCompaction(idx);
    return Status::Ok();
  }

  // Caller MUST hold `idx->sync_mutex()`.
  [[nodiscard]] Status CompactOneIndexLocked(const std::shared_ptr<IndexT>& idx,
                                             uint64_t safe_gc_ts, bool force) {
    if (idx == nullptr || idx->is_dropping() ||
        idx->state() != SidecarResidencyState::READY) {
      return Status::Ok();
    }
    Status st = derived().DoCompactOne(idx, safe_gc_ts, force);
    if (idx->state() == SidecarResidencyState::EVICTED) {
      idx->subscription().Close();
    }
    return st;
  }

  [[nodiscard]] Status CompactOneIndex(const std::shared_ptr<IndexT>& idx,
                                       uint64_t safe_gc_ts, bool force) {
    if (idx == nullptr || idx->is_dropping() ||
        idx->state() != SidecarResidencyState::READY) {
      return Status::Ok();
    }
    std::lock_guard<std::mutex> slk(idx->sync_mutex());
    return CompactOneIndexLocked(idx, safe_gc_ts, force);
  }

  void TriggerReloadIfEvicted(const std::shared_ptr<IndexT>& idx) {
    if (idx == nullptr || sync_driver_.IsStopped() || idx->is_dropping()) {
      return;
    }

    uint64_t reload_epoch = 0;
    if (!idx->TryBeginReload(&reload_epoch)) {
      return;
    }

    if (scheduler_ != nullptr && !scheduler_->IsStopping()) {
      if (!sync_driver_.TrySubmitBackgroundTask(
              WorkloadTier::L1_INTERACTIVE,
              [this, idx, reload_epoch]() {
                ReloadOneIndex(idx, reload_epoch);
              },
              Derived::kReloadFairKey, /*bypass_queue_cap=*/true)) {
        idx->AbortReloadToEvicted(reload_epoch, kReloadRejectBackoffNs,
                                  "scheduler rejected reload task");
      }
      return;
    }

    if (sync_driver_.IsStopped()) {
      idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/0u);
      return;
    }
    ReloadOneIndex(idx, reload_epoch);
  }

  void ReloadOneIndex(const std::shared_ptr<IndexT>& idx,
                      uint64_t reload_epoch) {
    Status st = derived().DoReloadOne(idx, reload_epoch);
    if (!st.ok() && idx != nullptr &&
        idx->state() == SidecarResidencyState::RELOADING) {
      idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                                std::string(st.message()));
    }
  }

  // Builds deterministic `index_id`-sorted telemetry rows for `pg_catalog`.
  template <typename RowT, typename BuildFn>
  [[nodiscard]] std::vector<RowT> CollectTelemetryRows(BuildFn&& fn) const {
    const uint64_t cur_ts = sidecar_detail::GetCurrentTimestamp(txn_mgr_);
    std::vector<std::shared_ptr<IndexT>> all = SnapshotAllIndexes();
    std::sort(all.begin(), all.end(),
              [](const std::shared_ptr<IndexT>& a,
                 const std::shared_ptr<IndexT>& b) noexcept {
                return a->index_id() < b->index_id();
              });

    std::vector<RowT> rows;
    rows.reserve(all.size());
    for (const auto& idx : all) {
      rows.push_back(fn(*idx, cur_ts));
    }
    return rows;
  }

  StorageAccess* storage_ = nullptr;
  TxnManager* txn_mgr_ = nullptr;
  Catalog* catalog_ = nullptr;
  RootMemoryPool* memory_pool_ = nullptr;
  CooperativeScheduler* scheduler_ = nullptr;

  std::shared_ptr<ArtifactIoGate> artifact_io_gate_ =
      std::make_shared<ArtifactIoGate>();

  mutable std::shared_mutex registry_mu_;
  ankerl::unordered_dense::map<uint32_t, std::shared_ptr<IndexT>> indexes_;
  ankerl::unordered_dense::set<uint32_t> dropped_index_ids_;
  ankerl::unordered_dense::set<uint32_t> dropped_table_ids_;
  ankerl::unordered_dense::set<uint64_t> retired_artifact_ids_;
  ankerl::unordered_dense::map<uint32_t, uint64_t> latest_artifact_by_index_;
  std::atomic<size_t> active_index_count_{0};

  // Declared last so background sync/compaction/reload tasks drain before
  // base registry state or service pointers tear down.
  SidecarSyncDriver sync_driver_;

 private:
  [[nodiscard]] Derived& derived() noexcept {
    return *static_cast<Derived*>(this);
  }
  [[nodiscard]] const Derived& derived() const noexcept {
    return *static_cast<const Derived*>(this);
  }

  // Unified cooperative residency / catch-up wait loop shared by
  // `EnsureResident` (`target_ts == 0`) and `WaitForVisibleTs`.
  [[nodiscard]] Result<bool> AwaitIndexState(
      uint32_t index_id, uint64_t expected_artifact_id,
      bool require_exact_artifact, uint64_t target_ts, uint64_t timeout_ms,
      const SessionActivity* activity, const std::atomic<bool>* cancel_flag) {
    auto idx = GetIndex(index_id);
    if (idx == nullptr || idx->is_dropping() ||
        ((require_exact_artifact || expected_artifact_id != 0u) &&
         idx->artifact_id() != expected_artifact_id)) {
      return false;
    }

    SidecarResidencyState st = idx->state();
    if (st == SidecarResidencyState::EVICTED) {
      TriggerReloadIfEvicted(idx);
      st = idx->state();
    }
    if (st == SidecarResidencyState::READY && idx->visible_ts() >= target_ts) {
      return true;
    }
    if ((st != SidecarResidencyState::READY &&
         st != SidecarResidencyState::RELOADING) ||
        timeout_ms == 0u) {
      return false;
    }

    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(timeout_ms);
    for (;;) {
      if (idx->is_dropping()) {
        return false;
      }
      st = idx->state();
      if (st == SidecarResidencyState::READY &&
          idx->visible_ts() >= target_ts) {
        return true;
      }
      if (st != SidecarResidencyState::READY &&
          st != SidecarResidencyState::RELOADING) {
        return false;
      }

      const auto now = std::chrono::steady_clock::now();
      if (now >= deadline) {
        return false;
      }
      const uint64_t rem_ms = static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now)
              .count());

      if (st == SidecarResidencyState::RELOADING ||
          (scheduler_ != nullptr && !scheduler_->IsStopping())) {
        if (st == SidecarResidencyState::READY) {
          WakeSync();
        }
        const uint64_t max_slice =
            (st == SidecarResidencyState::RELOADING) ? 10u : 5u;
        const uint64_t slice_ms =
            std::max<uint64_t>(1u, std::min<uint64_t>(rem_ms, max_slice));
        auto wait_res =
            idx->WaitForVisibleTs(target_ts, slice_ms, activity, cancel_flag);
        if (!wait_res.ok() || wait_res.value()) {
          return wait_res;
        }
        continue;
      }

      if (activity != nullptr) {
        if (Status c_st = activity->CheckCancelled(); !c_st.ok()) {
          return c_st;
        }
      }
      if (cancel_flag != nullptr &&
          cancel_flag->load(std::memory_order_acquire)) {
        return Status::Error(SqlState::QUERY_CANCELED,
                             "canceling statement due to user request");
      }
      if (Status sync_st = SyncOneIndex(idx); !sync_st.ok()) {
        return sync_st;
      }
      if (idx->state() == SidecarResidencyState::READY &&
          idx->visible_ts() >= target_ts) {
        return true;
      }
      const uint64_t slice_ms = std::min<uint64_t>(rem_ms, 2u);
      if (slice_ms == 0u) {
        return false;
      }
      ScopedBlockingWait blocking_guard;
      std::this_thread::sleep_for(std::chrono::milliseconds(slice_ms));
    }
  }
};

}  // namespace rocksql
