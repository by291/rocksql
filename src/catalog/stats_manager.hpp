#pragma once

// =============================================================================
// catalog/stats_manager.hpp — Binary TableStats Persistence & Online Deltas
// =============================================================================
//
// Owns all optimizer statistics state for a RockSQL cluster:
//   - Binary Protobuf `TableStats` persistence in non-UDT `cf_sys["stats:<tid>"]`
//   - Zero-copy immutable `std::shared_ptr<const TableStats>` cache and
//     per-table `stats_versions_` counters driving `PlanCache` invalidation
//   - 64 cache-line-aligned shards of per-table atomic mutation counters,
//     non-sync `cf_sys["stats_mut:<tid>"]` persistence, online incremental row
//     deltas (`live_row_delta`), leading-PK min/max key watermarks, and
//     linearizable `ANALYZE` vs. post-commit callback handoff
//
// Concurrency & Lock Hierarchy:
//   - `persist_mu_`: serializes concurrent `UpdateTableStats()`,
//     `FlushDirtyMutationCounters()`, `OnTableDropped()`, and
//     `OnStatsCleared()` disk writes and metadata resets strictly above `mu_`,
//     `mutation_shards_[tid & 63].mu`, and `slot->overlay_mu` without blocking
//     stats readers or unrelated DDL.
//   - `mu_` (`std::shared_mutex`): pure leaf lock guarding `stats_by_table_id_`,
//     `versioned_stats_by_table_id_`, `stats_versions_`, and
//     `next_stats_version_`. Never held across RocksDB I/O or shard locks.
//   - `mutation_shards_[tid & 63].mu` (`std::shared_mutex`): pure leaf lock
//     guarding only the shard's `slots` map (`tid -> shared_ptr<slot>`).
//     Released strictly BEFORE acquiring `slot->overlay_mu`.
//   - `slot->overlay_mu` (`std::mutex`): pure leaf lock guarding per-table
//     `last_analyzed_read_ts`, `live_min/max_pk_suffix`, `active_analyzes`,
//     and `pending_analyze_deltas`. Never nested with `mu_` or shard locks.
// =============================================================================

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"
#include "common/base/table_stats_delta.hpp"

namespace rocksql {

class RocksEngine;
class StorageWriteBatch;
class StatsManager;

// RAII scope bracketing an `ANALYZE` pass on `table_id`.
//
// Must be constructed strictly BEFORE `TxnManager::Begin()` opens the
// `REPEATABLE READ` snapshot so every concurrent commit with
// `commit_ts > analyzed_read_ts` is buffered into `pending_analyze_deltas`
// while `ANALYZE` runs. Call `Disarm()` once `UpdateTableStats()` succeeds;
// any early exit or error automatically invokes `StatsManager::AbortAnalyze()`
// without disturbing `live_row_delta`.
class AnalyzeStatsScope {
 public:
  AnalyzeStatsScope(StatsManager* mgr, uint32_t table_id) noexcept;
  ~AnalyzeStatsScope() noexcept;

  AnalyzeStatsScope(const AnalyzeStatsScope&) = delete;
  AnalyzeStatsScope& operator=(const AnalyzeStatsScope&) = delete;

  AnalyzeStatsScope(AnalyzeStatsScope&& other) noexcept;
  AnalyzeStatsScope& operator=(AnalyzeStatsScope&& other) noexcept;

  void Disarm() noexcept { active_ = false; }

 private:
  StatsManager* mgr_ = nullptr;
  uint32_t table_id_ = 0;
  bool active_ = false;
};

class StatsManager {
 public:
  static constexpr const char* kStatsKeyPrefix = "stats:";
  static constexpr const char* kStatsMutKeyPrefix = "stats_mut:";
  static constexpr size_t kStatsMutRecordBytes = 24;
  static constexpr size_t kMutationShardCount = 64;
  static constexpr size_t kMaxPendingAnalyzeDeltas = 4096;

  StatsManager(RocksEngine* engine, bool sync_wal) noexcept
      : engine_(engine), sync_wal_(sync_wal) {}

  StatsManager(const StatsManager&) = delete;
  StatsManager& operator=(const StatsManager&) = delete;
  StatsManager(StatsManager&&) = delete;
  StatsManager& operator=(StatsManager&&) = delete;

  // Formats `cf_sys` key `"stats:<table_id>"`.
  [[nodiscard]] static std::string StatsKey(uint32_t table_id);

  // Formats `cf_sys` key `"stats_mut:<table_id>"`.
  [[nodiscard]] static std::string StatsMutKey(uint32_t table_id);

  // Recovers all persisted `stats:*` and `stats_mut:*` entries from `cf_sys`
  // against the loaded `tables_by_id` map. Silently ignores orphaned keys for
  // non-existent tables and warns-and-skips corrupt payloads so startup never
  // bricks.
  [[nodiscard]] Status LoadFromDisk(
      const ankerl::unordered_dense::map<
          uint32_t, std::shared_ptr<const TableCatalogEntry>>& tables_by_id);

  // Flushes every dirty mutation counter slot (`total_modifications`,
  // `analyzed_at_modifications`, `live_row_delta`) as a compact 24-byte LE
  // record into `cf_sys["stats_mut:<tid>"]` in one `StorageWriteBatch` with
  // `sync_wal = false`. Returns `Status::Ok()` with zero I/O when nothing is
  // dirty.
  [[nodiscard]] Status FlushDirtyMutationCounters();

  // Marks an `ANALYZE` pass as active on `table_id` so concurrent commits
  // buffer into `pending_analyze_deltas` until `UpdateTableStats` or
  // `AbortAnalyze` completes. Must be called BEFORE opening the snapshot.
  void BeginAnalyze(uint32_t table_id);

  // Balances a prior `BeginAnalyze(table_id)` on failure/cancellation without
  // mutating `live_row_delta`; clears `pending_analyze_deltas` strictly when
  // `active_analyzes` reaches `0`.
  void AbortAnalyze(uint32_t table_id) noexcept;

  // Validates `stats` against the live committed table returned by
  // `lookup_committed_table(table_id)`, persists Protobuf bytes to
  // `cf_sys["stats:<tid>"]`, publishes an immutable shared snapshot into
  // memory (with optimistic schema / version staleness repair if a concurrent
  // DDL dropped or cleared stats while disk I/O was in flight), advances the
  // `AUTO-ANALYZE` baseline, and linearizes `live_row_delta` + live PK bounds
  // against `analyzed_read_ts` when provided.
  [[nodiscard]] Status UpdateTableStats(
      const TableStats& stats,
      const std::function<std::shared_ptr<const TableCatalogEntry>(uint32_t)>&
          lookup_committed_table,
      std::optional<uint64_t> analyzed_at_mods = std::nullopt,
      bool force_bump_version = true,
      std::optional<uint64_t> analyzed_read_ts = std::nullopt);

  // Returns immutable cached committed `TableStats` for `table_id`, or
  // `nullptr` when unanalyzed. Callers share ownership with zero deep copies.
  [[nodiscard]] std::shared_ptr<const TableStats> GetTableStats(
      uint32_t table_id) const;

  // Returns immutable cached `TableStats` paired with online post-`ANALYZE`
  // incremental row deltas and leading-PK min/max key watermarks.
  [[nodiscard]] LiveTableStatsView GetLiveTableStats(uint32_t table_id) const;

  // Returns monotonic optimizer statistics version for `table_id` (0 if never
  // analyzed or dropped).
  [[nodiscard]] uint64_t GetTableStatsVersion(uint32_t table_id) const noexcept;

  // Appends `cf_sys` deletes for `"stats:<table_id>"` and
  // `"stats_mut:<table_id>"` into a DDL commit batch.
  static void StageDeleteStats(uint32_t table_id, StorageWriteBatch* batch);

  // Post-commit DDL cache updates (called strictly after WAL persistence):
  void OnTableDropped(uint32_t table_id);
  void OnStatsCleared(uint32_t table_id, bool reset_mutations);

  // Prunes orphaned `ExtendedStatData` from cached `TableStats` when a table
  // commits with dropped extended statistics definitions, advancing
  // `stats_versions_[table_id]` when anything changed.
  void PruneOrphanedExtendedStats(const TableCatalogEntry& updated_table);

  // --- Committed Table Mutation Tracking (`AUTO-ANALYZE` & Online Deltas) ---

  void RecordCommittedTableMutations(
      const std::unordered_map<uint32_t, TableCommitStatsDelta>& deltas);

  [[nodiscard]] uint64_t SnapshotTableModificationCount(
      uint32_t table_id) const noexcept;

  [[nodiscard]] uint64_t GetTablePendingModifications(
      uint32_t table_id) const noexcept;

  void ResetTableMutations(uint32_t table_id) noexcept;
  void EraseTableMutations(uint32_t table_id) noexcept;

  // Returns `(writes_since_storage_swap, bytes_since_storage_swap)` for O(1)
  // Stage 2B cold `S_patch` automatic re-compaction trigger evaluation.
  [[nodiscard]] std::pair<uint64_t, uint64_t> GetColdPatchCounters(
      uint32_t table_id) const noexcept;

  // Resets the cold `S_patch` write/byte counters for `table_id` after a
  // `storage_id` swap (Seal / Re-Compact / Thaw / Truncate), seeding with any
  // tail-replayed delta writes/bytes copied into the new `S_patch`.
  void ResetColdPatchCounters(uint32_t table_id, uint64_t initial_writes = 0,
                              uint64_t initial_bytes = 0);

  // Atomically subtracts `(sub_writes, sub_bytes)` from
  // `(writes_since_storage_swap, bytes_since_storage_swap)` using saturating
  // CAS loops (clamped at 0) so concurrent writers committing after an online
  // storage swap or snapshot probe never lose their newly recorded counts.
  void SubtractColdPatchCounters(uint32_t table_id, uint64_t sub_writes,
                                 uint64_t sub_bytes) noexcept;

  // Returns the monotonic steady-clock timestamp (ns since epoch) when the
  // current `S_stage` generation first received a committed write (`0` if
  // empty), enabling O(1) Stage 2C `pax_staging_flush_interval_ms` age checks.
  [[nodiscard]] uint64_t GetFirstStageWriteSteadyNs(
      uint32_t table_id) const noexcept;

  // Seeds `(writes_since_storage_swap, first_stage_write_steady_ns)` strictly
  // if `writes_since_storage_swap == 0` (used on startup recovery when
  // pre-restart rows are discovered in an `APPEND_ONLY` `S_stage` prefix).
  void SeedStageWriteIfUnset(uint32_t table_id, uint64_t writes,
                             uint64_t now_steady_ns);

  // Returns sorted `table_id`s eligible for `AUTO-ANALYZE`, using
  // `is_eligible_table(tid)` to verify the table still exists outside
  // `pg_catalog`. Never nests shard locks and `mu_`.
  [[nodiscard]] std::vector<uint32_t> GetTablesDueForAutoAnalyze(
      uint64_t threshold, double scale_factor,
      const std::function<bool(uint32_t)>& is_eligible_table) const;

 private:
  struct PendingAnalyzeDelta {
    uint64_t commit_ts = 0;
    int64_t net_row_delta = 0;
    std::string min_pk_prefix;
    std::string max_pk_prefix;
  };

  struct AtomicTableMutationSlot {
    std::atomic<uint64_t> total_modifications{0};
    std::atomic<uint64_t> analyzed_at_modifications{0};
    std::atomic<int64_t> live_row_delta{0};
    std::atomic<uint64_t> writes_since_storage_swap{0};
    std::atomic<uint64_t> bytes_since_storage_swap{0};
    std::atomic<uint64_t> first_stage_write_steady_ns{0};
    std::atomic<bool> dirty_for_persist{false};

    mutable std::mutex overlay_mu;
    uint64_t reset_generation = 0;
    bool dropped = false;
    uint64_t last_analyzed_read_ts = 0;
    std::string live_min_pk_suffix;
    std::string live_max_pk_suffix;
    uint32_t active_analyzes = 0;
    std::vector<PendingAnalyzeDelta> pending_analyze_deltas;
    bool pending_overflowed = false;
    PendingAnalyzeDelta pending_overflow_agg;
  };

  struct alignas(64) MutationShard {
    mutable std::shared_mutex mu;
    ankerl::unordered_dense::map<uint32_t,
                                 std::shared_ptr<AtomicTableMutationSlot>>
        slots;
    ankerl::unordered_dense::set<uint32_t> dropped_tids;
  };

  [[nodiscard]] static constexpr size_t ShardIndex(uint32_t table_id) noexcept {
    return static_cast<size_t>(table_id) & (kMutationShardCount - 1);
  }

  [[nodiscard]] std::shared_ptr<AtomicTableMutationSlot> FindMutationSlot(
      uint32_t table_id) const noexcept;
  [[nodiscard]] std::shared_ptr<AtomicTableMutationSlot>
  GetOrCreateMutationSlot(uint32_t table_id);

  RocksEngine* engine_ = nullptr;
  bool sync_wal_ = true;

  mutable std::mutex persist_mu_;
  mutable std::shared_mutex mu_;
  ankerl::unordered_dense::map<uint32_t, std::shared_ptr<const TableStats>>
      stats_by_table_id_;
  ankerl::unordered_dense::map<uint32_t, std::shared_ptr<const TableStats>>
      versioned_stats_by_table_id_;
  ankerl::unordered_dense::map<uint32_t, uint64_t> stats_versions_;
  uint64_t next_stats_version_ = 1;

  std::array<MutationShard, kMutationShardCount> mutation_shards_;
};

}  // namespace rocksql
