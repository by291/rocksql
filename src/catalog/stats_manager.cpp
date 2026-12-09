// =============================================================================
// catalog/stats_manager.cpp — Binary TableStats Persistence & AUTO-ANALYZE
// =============================================================================

#include "catalog/stats_manager.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <string_view>
#include <utility>

#include "catalog/catalog_codec.hpp"
#include "storage/rocks_engine.hpp"

namespace rocksql {
namespace {

bool ParseUnsignedDecimalU32(std::string_view text, uint32_t* out) noexcept {
  if (text.empty()) {
    return false;
  }
  uint32_t val = 0;
  const char* begin = text.data();
  const char* end = text.data() + text.size();
  const auto [ptr, ec] = std::from_chars(begin, end, val);
  if (ec != std::errc{} || ptr != end) {
    return false;
  }
  *out = val;
  return true;
}

// Returns true iff refreshed `next` statistics differ materially from `prev`
// (row count crossed `0` or shifted by `>= 20%`, column/extended-stats count
// changed, any column NDV shifted by `>= 2x`, or MCV presence / top-1
// frequency shifted by `>= 0.05`). Used by `AUTO-ANALYZE` (`force_bump_version
// = false`) to avoid invalidating prepared statement caches on steady-state
// OLTP updates while still triggering replans on real data-skew shifts.
[[nodiscard]] bool TableStatsChangedMaterially(
    const TableStats& prev, const TableStats& next) noexcept {
  if ((prev.row_count == 0) != (next.row_count == 0)) {
    return true;
  }

  if (prev.row_count > 0) {
    const uint64_t diff = (next.row_count >= prev.row_count)
                              ? (next.row_count - prev.row_count)
                              : (prev.row_count - next.row_count);
    if (diff >= (prev.row_count + 4) / 5) {
      return true;
    }
  }

  if (prev.column_stats.size() != next.column_stats.size() ||
      prev.extended_stats.size() != next.extended_stats.size()) {
    return true;
  }

  for (const ColumnStats& p : prev.column_stats) {
    const ColumnStats* matched = nullptr;
    for (const ColumnStats& n : next.column_stats) {
      if (n.col_id == p.col_id) {
        matched = &n;
        break;
      }
    }
    if (matched == nullptr) {
      return true;
    }

    if ((p.ndv == 0) != (matched->ndv == 0)) {
      return true;
    }
    if (p.ndv > 0 &&
        (matched->ndv >= p.ndv * 2 || p.ndv >= matched->ndv * 2)) {
      return true;
    }

    if (std::abs(p.null_frac - matched->null_frac) >= 0.05) {
      return true;
    }

    const double prev_top_mcv = p.mcv.empty() ? 0.0 : p.mcv[0].freq;
    const double next_top_mcv = matched->mcv.empty() ? 0.0 : matched->mcv[0].freq;
    if (std::abs(prev_top_mcv - next_top_mcv) >= 0.05) {
      return true;
    }
  }

  return false;
}

}  // namespace

std::string StatsManager::StatsKey(uint32_t table_id) {
  return std::string(kStatsKeyPrefix) + std::to_string(table_id);
}

Status StatsManager::LoadFromDisk(
    const ankerl::unordered_dense::map<
        uint32_t, std::shared_ptr<const TableCatalogEntry>>& tables_by_id) {
  if (engine_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "StatsManager::LoadFromDisk called with null "
                         "RocksEngine");
  }

  ankerl::unordered_dense::map<uint32_t, std::shared_ptr<const TableStats>>
      loaded;
  ankerl::unordered_dense::map<uint32_t, std::shared_ptr<const TableStats>>
      loaded_versioned;
  ankerl::unordered_dense::map<uint32_t, uint64_t> loaded_versions;
  uint64_t next_ver = 1;

  const std::string_view prefix(kStatsKeyPrefix);
  auto iter = engine_->NewSysPrefixIterator(prefix);
  for (iter->Seek(prefix); iter->Valid(); iter->Next()) {
    const std::string_view key = iter->Key();
    if (!key.starts_with(prefix)) {
      break;
    }

    uint32_t tid = 0;
    if (!ParseUnsignedDecimalU32(key.substr(prefix.size()), &tid) || tid == 0) {
      spdlog::warn("StatsManager: skipping malformed cf_sys key '{}'", key);
      continue;
    }

    const auto tbl_it = tables_by_id.find(tid);
    if (tbl_it == tables_by_id.end() || !tbl_it->second) {
      // Orphaned stats for a dropped table are silently ignored on startup.
      continue;
    }

    auto dec_res = catalog_detail::DeserializeTableStatsProto(iter->Value(),
                                                            *tbl_it->second);
    if (!dec_res.ok()) {
      // Corrupt statistics payload must never brick startup; warn and skip so
      // `ANALYZE` can rebuild cleanly.
      spdlog::warn(
          "StatsManager: skipping corrupt persisted stats for table_id={}: {}",
          tid, dec_res.status().message());
      continue;
    }

    auto shared_stats =
        std::make_shared<const TableStats>(std::move(dec_res).value());
    loaded_versioned.emplace(tid, shared_stats);
    loaded.emplace(tid, std::move(shared_stats));
    loaded_versions.emplace(tid, next_ver++);
  }

  if (Status st = iter->status(); !st.ok()) {
    return st;
  }

  std::unique_lock<std::shared_mutex> lock(mu_);
  stats_by_table_id_ = std::move(loaded);
  versioned_stats_by_table_id_ = std::move(loaded_versioned);
  stats_versions_ = std::move(loaded_versions);
  next_stats_version_ = next_ver;
  return Status::Ok();
}

Status StatsManager::UpdateTableStats(
    const TableStats& stats,
    const std::function<std::shared_ptr<const TableCatalogEntry>(uint32_t)>&
        lookup_committed_table,
    std::optional<uint64_t> analyzed_at_mods, bool force_bump_version) {
  if (engine_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "StatsManager::UpdateTableStats called with null "
                         "RocksEngine");
  }

  // Serialize concurrent `ANALYZE` disk writes on `persist_mu_` so two parallel
  // `UpdateTableStats` calls on the same table cannot overwrite a newer stats
  // payload with a stale one.
  std::lock_guard<std::mutex> persist_lock(persist_mu_);

  const uint32_t tid = stats.table_id;
  std::shared_ptr<const TableCatalogEntry> initial_tbl =
      lookup_committed_table(tid);
  if (!initial_tbl) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "table with id " + std::to_string(tid) + " does not exist");
  }

  uint64_t initial_stats_ver = 0;
  {
    std::shared_lock<std::shared_mutex> lock(mu_);
    if (const auto vit = stats_versions_.find(tid);
        vit != stats_versions_.end()) {
      initial_stats_ver = vit->second;
    }
  }

  // Validate, normalize, and persist outside `mu_` so concurrent readers never
  // stall behind WAL fsync.
  TableStats normalized;
  if (Status st = catalog_detail::ValidateAndNormalizeTableStats(
          stats, *initial_tbl, &normalized);
      !st.ok()) {
    return st;
  }

  auto serialized = catalog_detail::SerializeTableStatsProto(normalized);
  if (!serialized.ok()) {
    return serialized.status();
  }

  // Defensively guarantee pre-encoded caches and `col_id_to_idx` are built
  // before sealing the immutable shared snapshot.
  if (normalized.col_id_to_idx.size() != normalized.column_stats.size()) {
    normalized.BuildEncodedCaches();
  }
  auto published_stats =
      std::make_shared<const TableStats>(std::move(normalized));

  {
    StorageWriteBatch batch = engine_->NewWriteBatch();
    batch.PutSys(StatsKey(tid), serialized.value());
    if (Status st = engine_->WriteBatch(&batch, sync_wal_); !st.ok()) {
      return st;
    }
  }

  // Publish into memory ONLY if neither the committed table schema pointer nor
  // `stats_versions_[tid]` changed while the WAL write was in flight;
  // otherwise repair/delete the stale `cf_sys` key so concurrent DDL clears
  // (`DROP`/`TRUNCATE`/`ALTER`) never resurrect.
  bool published = false;
  bool table_dropped = false;
  bool repair_delete_key = false;
  std::shared_ptr<const TableStats> repair_repersist;
  {
    std::shared_ptr<const TableCatalogEntry> current_tbl =
        lookup_committed_table(tid);
    std::unique_lock<std::shared_mutex> lock(mu_);
    const uint64_t cur_ver =
        stats_versions_.contains(tid) ? stats_versions_.at(tid) : 0;

    if (!current_tbl) {
      table_dropped = true;
      repair_delete_key = true;
    } else if (current_tbl != initial_tbl || cur_ver != initial_stats_ver) {
      if (const auto st_it = stats_by_table_id_.find(tid);
          st_it != stats_by_table_id_.end() && st_it->second != nullptr) {
        repair_repersist = st_it->second;
      } else {
        repair_delete_key = true;
      }
    } else {
      const auto prev_ver_it = versioned_stats_by_table_id_.find(tid);
      const bool should_bump_ver =
          force_bump_version ||
          prev_ver_it == versioned_stats_by_table_id_.end() ||
          prev_ver_it->second == nullptr ||
          TableStatsChangedMaterially(*prev_ver_it->second, *published_stats);

      if (should_bump_ver) {
        versioned_stats_by_table_id_[tid] = published_stats;
        stats_versions_[tid] = next_stats_version_++;
      }
      stats_by_table_id_[tid] = std::move(published_stats);
      published = true;
    }
  }

  if (!published) {
    if (repair_delete_key) {
      (void)engine_->DeleteSys(StatsKey(tid), /*sync_wal=*/false);
    } else if (repair_repersist != nullptr) {
      if (auto re_pb =
              catalog_detail::SerializeTableStatsProto(*repair_repersist);
          re_pb.ok()) {
        (void)engine_->PutSys(StatsKey(tid), re_pb.value(), /*sync_wal=*/false);
      }
    }
    if (table_dropped) {
      return Status::Error(
          SqlState::UNDEFINED_TABLE,
          "table with id " + std::to_string(tid) + " does not exist");
    }
    return Status::Ok();
  }

  // Advance `analyzed_at_modifications` strictly AFTER releasing `mu_` so
  // `mutation_mu_` remains an independent leaf mutex.
  {
    std::lock_guard<std::mutex> mut_lock(mutation_mu_);
    if (auto it = mutation_counters_.find(tid);
        it != mutation_counters_.end()) {
      TableMutationCounter& counter = it->second;
      const uint64_t observed =
          analyzed_at_mods.value_or(counter.total_modifications);
      counter.analyzed_at_modifications =
          std::max(counter.analyzed_at_modifications,
                   std::min(observed, counter.total_modifications));
    }
  }

  return Status::Ok();
}

std::shared_ptr<const TableStats> StatsManager::GetTableStats(
    uint32_t table_id) const {
  std::shared_lock<std::shared_mutex> lock(mu_);
  const auto it = stats_by_table_id_.find(table_id);
  if (it == stats_by_table_id_.end()) {
    return nullptr;
  }
  return it->second;
}

uint64_t StatsManager::GetTableStatsVersion(uint32_t table_id) const noexcept {
  std::shared_lock<std::shared_mutex> lock(mu_);
  const auto it = stats_versions_.find(table_id);
  return (it != stats_versions_.end()) ? it->second : 0;
}

void StatsManager::StageDeleteStats(uint32_t table_id,
                                    StorageWriteBatch* batch) {
  if (batch != nullptr && table_id != 0) {
    batch->DeleteSys(StatsKey(table_id));
  }
}

void StatsManager::OnTableDropped(uint32_t table_id) {
  {
    std::unique_lock<std::shared_mutex> lock(mu_);
    stats_by_table_id_.erase(table_id);
    versioned_stats_by_table_id_.erase(table_id);
    stats_versions_.erase(table_id);
  }
  EraseTableMutations(table_id);
}

void StatsManager::OnStatsCleared(uint32_t table_id, bool reset_mutations) {
  {
    std::unique_lock<std::shared_mutex> lock(mu_);
    stats_by_table_id_.erase(table_id);
    versioned_stats_by_table_id_.erase(table_id);
    stats_versions_[table_id] = next_stats_version_++;
  }
  if (reset_mutations) {
    ResetTableMutations(table_id);
  }
}

void StatsManager::PruneOrphanedExtendedStats(
    const TableCatalogEntry& updated_table) {
  ankerl::unordered_dense::set<uint32_t> surviving_stat_ids;
  surviving_stat_ids.reserve(updated_table.extended_stats.size());
  for (const ExtendedStatDef& ext : updated_table.extended_stats) {
    surviving_stat_ids.insert(ext.stat_id);
  }

  std::unique_lock<std::shared_mutex> lock(mu_);
  const auto stat_it = stats_by_table_id_.find(updated_table.table_id);
  if (stat_it == stats_by_table_id_.end() || stat_it->second == nullptr) {
    return;
  }

  const auto has_orphaned = [&](const TableStats& ts) {
    for (const ExtendedStatData& d : ts.extended_stats) {
      if (!surviving_stat_ids.contains(d.stat_id)) {
        return true;
      }
    }
    return false;
  };

  if (!has_orphaned(*stat_it->second)) {
    return;
  }

  // Copy-on-write immutable `TableStats` so concurrent readers holding prior
  // `std::shared_ptr<const TableStats>` instances observe zero mutation.
  auto pruned_cur = std::make_shared<TableStats>(*stat_it->second);
  std::erase_if(pruned_cur->extended_stats, [&](const ExtendedStatData& d) {
    return !surviving_stat_ids.contains(d.stat_id);
  });

  const bool same_as_versioned =
      (versioned_stats_by_table_id_.contains(updated_table.table_id) &&
       versioned_stats_by_table_id_[updated_table.table_id] == stat_it->second);

  stat_it->second = pruned_cur;

  if (const auto ver_it =
          versioned_stats_by_table_id_.find(updated_table.table_id);
      ver_it != versioned_stats_by_table_id_.end() &&
      ver_it->second != nullptr) {
    if (same_as_versioned) {
      ver_it->second = pruned_cur;
    } else if (has_orphaned(*ver_it->second)) {
      auto pruned_ver = std::make_shared<TableStats>(*ver_it->second);
      std::erase_if(pruned_ver->extended_stats, [&](const ExtendedStatData& d) {
        return !surviving_stat_ids.contains(d.stat_id);
      });
      ver_it->second = std::move(pruned_ver);
    }
  }

  stats_versions_[updated_table.table_id] = next_stats_version_++;
}

void StatsManager::RecordCommittedTableMutations(
    const std::unordered_map<uint32_t, uint64_t>& counts) {
  if (counts.empty()) {
    return;
  }

  std::lock_guard<std::mutex> mut_lock(mutation_mu_);
  for (const auto& [tid, delta] : counts) {
    if (delta == 0) {
      continue;
    }
    mutation_counters_[tid].total_modifications += delta;
  }
}

uint64_t StatsManager::SnapshotTableModificationCount(
    uint32_t table_id) const noexcept {
  std::lock_guard<std::mutex> mut_lock(mutation_mu_);
  const auto it = mutation_counters_.find(table_id);
  return (it != mutation_counters_.end()) ? it->second.total_modifications : 0;
}

uint64_t StatsManager::GetTablePendingModifications(
    uint32_t table_id) const noexcept {
  std::lock_guard<std::mutex> mut_lock(mutation_mu_);
  const auto it = mutation_counters_.find(table_id);
  if (it == mutation_counters_.end()) {
    return 0;
  }
  const TableMutationCounter& c = it->second;
  return (c.total_modifications >= c.analyzed_at_modifications)
             ? (c.total_modifications - c.analyzed_at_modifications)
             : 0;
}

void StatsManager::ResetTableMutations(uint32_t table_id) noexcept {
  std::lock_guard<std::mutex> mut_lock(mutation_mu_);
  if (auto it = mutation_counters_.find(table_id);
      it != mutation_counters_.end()) {
    it->second.analyzed_at_modifications = it->second.total_modifications;
  }
}

void StatsManager::EraseTableMutations(uint32_t table_id) noexcept {
  std::lock_guard<std::mutex> mut_lock(mutation_mu_);
  mutation_counters_.erase(table_id);
}

std::vector<uint32_t> StatsManager::GetTablesDueForAutoAnalyze(
    uint64_t threshold, double scale_factor,
    const std::function<bool(uint32_t)>& is_eligible_table) const {
  // Phase 1: Snapshot candidates under leaf `mutation_mu_`, then release it
  // BEFORE inspecting table existence and `mu_`.
  std::vector<std::pair<uint32_t, uint64_t>> candidates;
  {
    std::lock_guard<std::mutex> mut_lock(mutation_mu_);
    candidates.reserve(mutation_counters_.size());
    for (const auto& [tid, c] : mutation_counters_) {
      const uint64_t pending =
          (c.total_modifications >= c.analyzed_at_modifications)
              ? (c.total_modifications - c.analyzed_at_modifications)
              : 0;
      if (pending > 0 && pending >= threshold) {
        candidates.emplace_back(tid, pending);
      }
    }
  }

  if (candidates.empty()) {
    return {};
  }

  const double safe_scale =
      (std::isfinite(scale_factor) && scale_factor > 0.0) ? scale_factor : 0.0;
  std::vector<uint32_t> due;
  {
    std::shared_lock<std::shared_mutex> lock(mu_);
    for (const auto& [tid, pending] : candidates) {
      if (!is_eligible_table(tid)) {
        continue;
      }

      uint64_t baseline_rows = 0;
      if (const auto st_it = stats_by_table_id_.find(tid);
          st_it != stats_by_table_id_.end() && st_it->second != nullptr) {
        baseline_rows = st_it->second->row_count;
      }

      const uint64_t scaled_extra = static_cast<uint64_t>(
          std::floor(safe_scale * static_cast<double>(baseline_rows)));
      const uint64_t required =
          (threshold <= std::numeric_limits<uint64_t>::max() - scaled_extra)
              ? (threshold + scaled_extra)
              : std::numeric_limits<uint64_t>::max();
      if (pending >= required) {
        due.push_back(tid);
      }
    }
  }

  std::sort(due.begin(), due.end());
  return due;
}

}  // namespace rocksql
