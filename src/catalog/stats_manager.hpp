#pragma once

// =============================================================================
// catalog/stats_manager.hpp — Binary TableStats Persistence & AUTO-ANALYZE
// =============================================================================
//
// Owns all optimizer statistics state for a RockSQL cluster:
//   - Binary Protobuf `TableStats` persistence in non-UDT `cf_sys["stats:<tid>"]`
//   - Fast `ankerl::unordered_dense`-backed in-memory stats cache and
//     per-table `stats_versions_` counters driving `PlanCache` invalidation
//   - Per-table committed row-modification counters driving `AUTO-ANALYZE`
//
// Concurrency & Lock Hierarchy:
//   - `persist_mu_`: serializes concurrent `UpdateTableStats()` disk writes
//     without blocking readers or unrelated DDL.
//   - `mu_` (`std::shared_mutex`): pure leaf lock guarding `stats_by_table_id_`,
//     `versioned_stats_by_table_id_`, `stats_versions_`, and
//     `next_stats_version_`. Never held across RocksDB I/O.
//   - `mutation_mu_` (`std::mutex`): pure leaf lock guarding `AUTO-ANALYZE`
//     modification counters. Never nested with `mu_` or `CatalogStore` locks.
// =============================================================================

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
#include "common/status.hpp"

namespace rocksql {

class RocksEngine;
class StorageWriteBatch;

class StatsManager {
 public:
  static constexpr const char* kStatsKeyPrefix = "stats:";

  StatsManager(RocksEngine* engine, bool sync_wal) noexcept
      : engine_(engine), sync_wal_(sync_wal) {}

  StatsManager(const StatsManager&) = delete;
  StatsManager& operator=(const StatsManager&) = delete;
  StatsManager(StatsManager&&) = delete;
  StatsManager& operator=(StatsManager&&) = delete;

  // Formats `cf_sys` key `"stats:<table_id>"`.
  [[nodiscard]] static std::string StatsKey(uint32_t table_id);

  // Recovers all persisted `stats:*` entries from `cf_sys` against the loaded
  // `tables_by_id` map. Silently ignores orphaned stats keys for non-existent
  // tables and warns-and-skips corrupt payloads so startup never bricks.
  [[nodiscard]] Status LoadFromDisk(
      const ankerl::unordered_dense::map<
          uint32_t, std::shared_ptr<const TableCatalogEntry>>& tables_by_id);

  // Validates `stats` against the live committed table returned by
  // `lookup_committed_table(table_id)`, persists Protobuf bytes to
  // `cf_sys["stats:<tid>"]`, publishes into memory (with optimistic schema /
  // version staleness repair if a concurrent DDL dropped or cleared stats
  // while disk I/O was in flight), and advances the `AUTO-ANALYZE` baseline.
  [[nodiscard]] Status UpdateTableStats(
      const TableStats& stats,
      const std::function<std::shared_ptr<const TableCatalogEntry>(uint32_t)>&
          lookup_committed_table,
      std::optional<uint64_t> analyzed_at_mods = std::nullopt,
      bool force_bump_version = true);

  // Returns immutable cached committed `TableStats` for `table_id`, or
  // `nullptr` when unanalyzed. Callers share ownership with zero deep copies.
  [[nodiscard]] std::shared_ptr<const TableStats> GetTableStats(
      uint32_t table_id) const;

  // Returns monotonic optimizer statistics version for `table_id` (0 if never
  // analyzed or dropped).
  [[nodiscard]] uint64_t GetTableStatsVersion(uint32_t table_id) const noexcept;

  // Appends `cf_sys` delete for `"stats:<table_id>"` into a DDL commit batch.
  static void StageDeleteStats(uint32_t table_id, StorageWriteBatch* batch);

  // Post-commit DDL cache updates (called strictly after WAL persistence):
  void OnTableDropped(uint32_t table_id);
  void OnStatsCleared(uint32_t table_id, bool reset_mutations);

  // Prunes orphaned `ExtendedStatData` from cached `TableStats` when a table
  // commits with dropped extended statistics definitions, advancing
  // `stats_versions_[table_id]` when anything changed.
  void PruneOrphanedExtendedStats(const TableCatalogEntry& updated_table);

  // --- Committed Table Mutation Tracking (`AUTO-ANALYZE`) ------------------

  void RecordCommittedTableMutations(
      const std::unordered_map<uint32_t, uint64_t>& counts);

  [[nodiscard]] uint64_t SnapshotTableModificationCount(
      uint32_t table_id) const noexcept;

  [[nodiscard]] uint64_t GetTablePendingModifications(
      uint32_t table_id) const noexcept;

  void ResetTableMutations(uint32_t table_id) noexcept;
  void EraseTableMutations(uint32_t table_id) noexcept;

  // Returns sorted `table_id`s eligible for `AUTO-ANALYZE`, using
  // `is_eligible_table(tid)` to verify the table still exists outside
  // `pg_catalog`. Never nests `mutation_mu_` and `mu_`.
  [[nodiscard]] std::vector<uint32_t> GetTablesDueForAutoAnalyze(
      uint64_t threshold, double scale_factor,
      const std::function<bool(uint32_t)>& is_eligible_table) const;

 private:
  struct TableMutationCounter {
    uint64_t total_modifications = 0;
    uint64_t analyzed_at_modifications = 0;
  };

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

  mutable std::mutex mutation_mu_;
  ankerl::unordered_dense::map<uint32_t, TableMutationCounter>
      mutation_counters_;
};

}  // namespace rocksql
