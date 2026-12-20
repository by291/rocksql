// =============================================================================
// catalog/stats_manager.cpp — Binary TableStats Persistence & Online Deltas
// =============================================================================

#include "catalog/stats_manager.hpp"

#include "common/obs/logging.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <string_view>
#include <utility>

#include "catalog/catalog_codec.hpp"
#include "common/base/binary_codec.hpp"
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

// Encodes `{total_modifications, analyzed_at_modifications, live_row_delta}`
// into a fixed 24-byte little-endian payload for `cf_sys["stats_mut:<tid>"]`.
std::string EncodeMutationRecord(uint64_t total_mods, uint64_t analyzed_at,
                                 int64_t live_delta) {
  std::string buf;
  buf.reserve(StatsManager::kStatsMutRecordBytes);
  binary_codec::AppendU64Le(&buf, total_mods);
  binary_codec::AppendU64Le(&buf, analyzed_at);
  binary_codec::AppendI64Le(&buf, live_delta);
  return buf;
}

// Decodes a 24-byte little-endian `cf_sys["stats_mut:<tid>"]` payload.
bool DecodeMutationRecord(std::string_view raw, uint64_t* out_total,
                          uint64_t* out_analyzed_at,
                          int64_t* out_live_delta) noexcept {
  if (raw.size() != StatsManager::kStatsMutRecordBytes) {
    return false;
  }
  const auto* p = reinterpret_cast<const uint8_t*>(raw.data());
  *out_total = binary_codec::DecodeU64Le(p);
  *out_analyzed_at = binary_codec::DecodeU64Le(p + 8);
  *out_live_delta = static_cast<int64_t>(binary_codec::DecodeU64Le(p + 16));
  return true;
}

// Monotonically widens `dst_min` / `dst_max` with optional non-empty bounds.
void WidenPkBounds(const std::string& src_min, const std::string& src_max,
                   std::string* dst_min, std::string* dst_max) {
  if (!src_min.empty() && (dst_min->empty() || src_min < *dst_min)) {
    *dst_min = src_min;
  }
  if (!src_max.empty() && (dst_max->empty() || src_max > *dst_max)) {
    *dst_max = src_max;
  }
}

// Returns true iff refreshed `next` spatial grid statistics differ materially
// from `prev` (SRID change, empty/non-empty toggle, geographic bounds validity
// toggle, >= 20% extent shift, grid dimension change, or >= 0.25 normalized L1
// cell-distribution shift).
[[nodiscard]] bool SpatialStatsChangedMaterially(
    const SpatialColumnStats& prev, const SpatialColumnStats& next) noexcept {
  if (prev.uniform_srid != next.uniform_srid ||
      (prev.sampled_non_empty == 0u) != (next.sampled_non_empty == 0u) ||
      (prev.sampled_empty == 0u) != (next.sampled_empty == 0u)) {
    return true;
  }

  if (prev.sampled_non_empty == 0u) {
    return false;
  }

  auto is_geo_valid = [](const BBox2D& b) noexcept {
    return b.min_x >= -180.0 && b.max_x <= 180.0 && b.min_y >= -90.0 &&
           b.max_y <= 90.0;
  };
  if (is_geo_valid(prev.observed_extent) !=
      is_geo_valid(next.observed_extent)) {
    return true;
  }

  if (prev.grid_nx != next.grid_nx || prev.grid_ny != next.grid_ny ||
      prev.cell_counts.size() != next.cell_counts.size()) {
    return true;
  }

  auto extent_shifted = [](const BBox2D& a, const BBox2D& b) noexcept {
    const double span_x = std::max(a.max_x - a.min_x, b.max_x - b.min_x);
    const double span_y = std::max(a.max_y - a.min_y, b.max_y - b.min_y);
    const double dx =
        std::max(std::abs(a.min_x - b.min_x), std::abs(a.max_x - b.max_x));
    const double dy =
        std::max(std::abs(a.min_y - b.min_y), std::abs(a.max_y - b.max_y));
    if (!std::isfinite(span_x) || !std::isfinite(dx)) {
      if (a.min_x != b.min_x || a.max_x != b.max_x) {
        return true;
      }
    } else if (span_x > 0.0) {
      if (dx >= 0.20 * span_x) {
        return true;
      }
    } else if (dx > 0.0) {
      return true;
    }
    if (!std::isfinite(span_y) || !std::isfinite(dy)) {
      if (a.min_y != b.min_y || a.max_y != b.max_y) {
        return true;
      }
    } else if (span_y > 0.0) {
      if (dy >= 0.20 * span_y) {
        return true;
      }
    } else if (dy > 0.0) {
      return true;
    }
    return false;
  };

  if (extent_shifted(prev.observed_extent, next.observed_extent) ||
      extent_shifted(prev.grid_extent, next.grid_extent)) {
    return true;
  }

  double prev_sum = 0.0;
  double next_sum = 0.0;
  for (size_t i = 0; i < prev.cell_counts.size(); ++i) {
    prev_sum += static_cast<double>(prev.cell_counts[i]);
    next_sum += static_cast<double>(next.cell_counts[i]);
  }
  if ((prev_sum > 0.0) != (next_sum > 0.0)) {
    return true;
  }
  if (prev_sum > 0.0) {
    double l1 = 0.0;
    for (size_t i = 0; i < prev.cell_counts.size(); ++i) {
      const double p_norm = static_cast<double>(prev.cell_counts[i]) / prev_sum;
      const double n_norm = static_cast<double>(next.cell_counts[i]) / next_sum;
      l1 += std::abs(p_norm - n_norm);
    }
    if (l1 >= 0.25) {
      return true;
    }
  }

  return false;
}

// Returns true iff refreshed `next` statistics differ materially from `prev`
// (row count crossed `0` or shifted by `>= 20%`, column/extended-stats count
// changed, any column NDV shifted by `>= 2x`, MCV presence / top-1 frequency
// shifted by `>= 0.05`, or spatial grid stats drifted materially). Used by
// `AUTO-ANALYZE` (`force_bump_version = false`) to avoid invalidating prepared
// statement caches on steady-state OLTP updates while still triggering replans
// on real data-skew shifts.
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
    const ColumnStats* matched = next.FindColumnStats(p.col_id);
    if (matched == nullptr) {
      return true;
    }

    if ((p.ndv == 0) != (matched->ndv == 0)) {
      return true;
    }
    if (p.ndv > 0 && (matched->ndv >= p.ndv * 2 || p.ndv >= matched->ndv * 2)) {
      return true;
    }

    if (std::abs(p.null_frac - matched->null_frac) >= 0.05) {
      return true;
    }

    const double prev_top_mcv = p.mcv.empty() ? 0.0 : p.mcv[0].freq;
    const double next_top_mcv =
        matched->mcv.empty() ? 0.0 : matched->mcv[0].freq;
    if (std::abs(prev_top_mcv - next_top_mcv) >= 0.05) {
      return true;
    }

    if (p.spatial_stats.has_value() != matched->spatial_stats.has_value()) {
      return true;
    }
    if (p.spatial_stats.has_value() &&
        SpatialStatsChangedMaterially(*p.spatial_stats,
                                      *matched->spatial_stats)) {
      return true;
    }
  }

  return false;
}

}  // namespace

// =============================================================================
// AnalyzeStatsScope
// =============================================================================

AnalyzeStatsScope::AnalyzeStatsScope(StatsManager* mgr,
                                     uint32_t table_id) noexcept
    : mgr_(mgr), table_id_(table_id), active_(mgr != nullptr && table_id != 0) {
  if (active_) {
    mgr_->BeginAnalyze(table_id_);
  }
}

AnalyzeStatsScope::~AnalyzeStatsScope() noexcept {
  if (active_ && mgr_ != nullptr) {
    mgr_->AbortAnalyze(table_id_);
  }
}

AnalyzeStatsScope::AnalyzeStatsScope(AnalyzeStatsScope&& other) noexcept
    : mgr_(other.mgr_), table_id_(other.table_id_), active_(other.active_) {
  other.active_ = false;
  other.mgr_ = nullptr;
}

AnalyzeStatsScope& AnalyzeStatsScope::operator=(
    AnalyzeStatsScope&& other) noexcept {
  if (this != &other) {
    if (active_ && mgr_ != nullptr) {
      mgr_->AbortAnalyze(table_id_);
    }
    mgr_ = other.mgr_;
    table_id_ = other.table_id_;
    active_ = other.active_;
    other.active_ = false;
    other.mgr_ = nullptr;
  }
  return *this;
}

// =============================================================================
// Key Formatting & Sharded Slot Helpers
// =============================================================================

std::string StatsManager::StatsKey(uint32_t table_id) {
  return std::string(kStatsKeyPrefix) + std::to_string(table_id);
}

std::string StatsManager::StatsMutKey(uint32_t table_id) {
  return std::string(kStatsMutKeyPrefix) + std::to_string(table_id);
}

std::shared_ptr<StatsManager::AtomicTableMutationSlot>
StatsManager::FindMutationSlot(uint32_t table_id) const noexcept {
  const MutationShard& shard = mutation_shards_[ShardIndex(table_id)];
  std::shared_lock<std::shared_mutex> lock(shard.mu);
  const auto it = shard.slots.find(table_id);
  return (it != shard.slots.end()) ? it->second : nullptr;
}

std::shared_ptr<StatsManager::AtomicTableMutationSlot>
StatsManager::GetOrCreateMutationSlot(uint32_t table_id) {
  MutationShard& shard = mutation_shards_[ShardIndex(table_id)];
  {
    std::shared_lock<std::shared_mutex> lock(shard.mu);
    if (shard.dropped_tids.contains(table_id)) {
      return nullptr;
    }
    if (const auto it = shard.slots.find(table_id); it != shard.slots.end()) {
      return it->second;
    }
  }

  std::unique_lock<std::shared_mutex> lock(shard.mu);
  if (shard.dropped_tids.contains(table_id)) {
    return nullptr;
  }
  auto& slot = shard.slots[table_id];
  if (!slot) {
    slot = std::make_shared<AtomicTableMutationSlot>();
  }
  return slot;
}

// =============================================================================
// Persistence (`LoadFromDisk` & `FlushDirtyMutationCounters`)
// =============================================================================

Status StatsManager::LoadFromDisk(
    const ankerl::unordered_dense::map<
        uint32_t, std::shared_ptr<const TableCatalogEntry>>& tables_by_id) {
  if (engine_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "StatsManager::LoadFromDisk called with null "
                         "RocksEngine");
  }

  std::lock_guard<std::mutex> persist_lock(persist_mu_);

  ankerl::unordered_dense::map<uint32_t, std::shared_ptr<const TableStats>>
      loaded;
  ankerl::unordered_dense::map<uint32_t, std::shared_ptr<const TableStats>>
      loaded_versioned;
  ankerl::unordered_dense::map<uint32_t, uint64_t> loaded_versions;
  uint64_t next_ver = 1;

  // Phase 1: Load persisted `cf_sys["stats:*"]` Protobuf payloads.
  {
    const std::string_view prefix(kStatsKeyPrefix);
    auto iter = engine_->NewSysPrefixIterator(prefix);
    for (iter->Seek(prefix); iter->Valid(); iter->Next()) {
      const std::string_view key = iter->Key();
      if (!key.starts_with(prefix)) {
        break;
      }

      uint32_t tid = 0;
      if (!ParseUnsignedDecimalU32(key.substr(prefix.size()), &tid) ||
          tid == 0) {
        RSQL_LOG(GOVERNANCE, WARN, "stats_malformed_sys_key",
                 KV("prefix", "stats"), KV("key", key));
        continue;
      }

      const auto tbl_it = tables_by_id.find(tid);
      if (tbl_it == tables_by_id.end() || !tbl_it->second) {
        // Orphaned stats for a dropped table are silently ignored on startup.
        continue;
      }

      auto dec_res = catalog_detail::DeserializeTableStatsProto(
          iter->Value(), *tbl_it->second);
      if (!dec_res.ok()) {
        // Corrupt statistics payload must never brick startup; warn and skip so
        // `ANALYZE` can rebuild cleanly.
        RSQL_LOG(GOVERNANCE, WARN, "stats_corrupt_record_skipped",
                 KV("table_id", tid), KV("msg", dec_res.status().message()));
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
  }

  // Phase 2: Load persisted `cf_sys["stats_mut:*"]` 24-byte LE mutation
  // counter records into the 64 shards (silently ignoring orphaned or corrupt
  // keys so startup never fails).
  struct LoadedMutationRow {
    uint32_t tid = 0;
    uint64_t total_mods = 0;
    uint64_t analyzed_at = 0;
    int64_t live_delta = 0;
  };
  std::vector<LoadedMutationRow> loaded_muts;
  {
    const std::string_view mut_prefix(kStatsMutKeyPrefix);
    auto iter = engine_->NewSysPrefixIterator(mut_prefix);
    for (iter->Seek(mut_prefix); iter->Valid(); iter->Next()) {
      const std::string_view key = iter->Key();
      if (!key.starts_with(mut_prefix)) {
        break;
      }

      uint32_t tid = 0;
      if (!ParseUnsignedDecimalU32(key.substr(mut_prefix.size()), &tid) ||
          tid == 0) {
        RSQL_LOG(GOVERNANCE, WARN, "stats_malformed_sys_key",
                 KV("prefix", "stats_mut"), KV("key", key));
        continue;
      }

      const auto tbl_it = tables_by_id.find(tid);
      if (tbl_it == tables_by_id.end() || !tbl_it->second) {
        continue;
      }

      uint64_t total_mods = 0;
      uint64_t analyzed_at = 0;
      int64_t live_delta = 0;
      if (!DecodeMutationRecord(iter->Value(), &total_mods, &analyzed_at,
                                &live_delta)) {
        RSQL_LOG(GOVERNANCE, WARN, "stats_mut_corrupt_record_skipped",
                 KV("table_id", tid), KV("size", iter->Value().size()));
        continue;
      }

      loaded_muts.push_back(LoadedMutationRow{
          .tid = tid,
          .total_mods = total_mods,
          .analyzed_at = std::min(analyzed_at, total_mods),
          .live_delta = live_delta,
      });
    }

    if (Status st = iter->status(); !st.ok()) {
      return st;
    }
  }

  // Publish stats cache under `mu_` first, then replace shard maps cleanly
  // (never nesting `mu_` with shard locks).
  {
    std::unique_lock<std::shared_mutex> lock(mu_);
    stats_by_table_id_ = std::move(loaded);
    versioned_stats_by_table_id_ = std::move(loaded_versioned);
    stats_versions_ = std::move(loaded_versions);
    next_stats_version_ = next_ver;
  }

  for (MutationShard& shard : mutation_shards_) {
    std::unique_lock<std::shared_mutex> lock(shard.mu);
    shard.slots.clear();
    shard.dropped_tids.clear();
  }

  for (const LoadedMutationRow& row : loaded_muts) {
    auto slot = std::make_shared<AtomicTableMutationSlot>();
    slot->total_modifications.store(row.total_mods, std::memory_order_relaxed);
    slot->analyzed_at_modifications.store(row.analyzed_at,
                                          std::memory_order_relaxed);
    slot->live_row_delta.store(row.live_delta, std::memory_order_relaxed);
    slot->dirty_for_persist.store(false, std::memory_order_relaxed);

    MutationShard& shard = mutation_shards_[ShardIndex(row.tid)];
    std::unique_lock<std::shared_mutex> lock(shard.mu);
    shard.slots.insert_or_assign(row.tid, std::move(slot));
  }

  return Status::Ok();
}

Status StatsManager::FlushDirtyMutationCounters() {
  if (engine_ == nullptr) {
    return Status::Ok();
  }

  // Serialize against `UpdateTableStats()`, `OnTableDropped()`, and
  // `OnStatsCleared()` (respecting the strict lock hierarchy: `persist_mu_`
  // above `mu_`, `shard.mu`, and `slot->overlay_mu`) so a background flush
  // can never overwrite a newer post-`ANALYZE` `stats_mut:<tid>` record or
  // resurrect a dropped/cleared table's `cf_sys["stats_mut:<tid>"]` key.
  std::lock_guard<std::mutex> persist_lock(persist_mu_);

  struct DirtyEntry {
    uint32_t tid = 0;
    std::shared_ptr<AtomicTableMutationSlot> slot;
    uint64_t reset_generation = 0;
  };

  // Collect dirty `(table_id, slot)` pairs across all 64 shards without
  // nesting shard locks with `slot->overlay_mu` or holding any shard lock
  // across RocksDB I/O.
  std::vector<std::pair<uint32_t, std::shared_ptr<AtomicTableMutationSlot>>>
      dirty_slots;
  for (const MutationShard& shard : mutation_shards_) {
    std::shared_lock<std::shared_mutex> lock(shard.mu);
    for (const auto& [tid, slot] : shard.slots) {
      if (slot != nullptr &&
          slot->dirty_for_persist.load(std::memory_order_acquire)) {
        dirty_slots.emplace_back(tid, slot);
      }
    }
  }

  if (dirty_slots.empty()) {
    return Status::Ok();
  }

  std::vector<DirtyEntry> flushed_entries;
  flushed_entries.reserve(dirty_slots.size());
  StorageWriteBatch batch = engine_->NewWriteBatch();
  for (auto& [tid, slot] : dirty_slots) {
    uint64_t reset_gen = 0;
    uint64_t total_mods = 0;
    uint64_t analyzed_at = 0;
    int64_t live_delta = 0;
    {
      std::lock_guard<std::mutex> ov_lock(slot->overlay_mu);
      if (slot->dropped) {
        slot->dirty_for_persist.store(false, std::memory_order_release);
        continue;
      }
      // Clear `dirty_for_persist` BEFORE sampling the counters so any
      // concurrent writer incrementing right after we read re-sets the dirty
      // bit for the next flush tick.
      if (!slot->dirty_for_persist.exchange(false, std::memory_order_acq_rel)) {
        continue;
      }
      reset_gen = slot->reset_generation;
      total_mods = slot->total_modifications.load(std::memory_order_relaxed);
      analyzed_at = std::min(
          slot->analyzed_at_modifications.load(std::memory_order_relaxed),
          total_mods);
      live_delta = slot->live_row_delta.load(std::memory_order_relaxed);
    }

    batch.PutSys(StatsMutKey(tid),
                 EncodeMutationRecord(total_mods, analyzed_at, live_delta));
    flushed_entries.push_back(DirtyEntry{
        .tid = tid,
        .slot = std::move(slot),
        .reset_generation = reset_gen,
    });
  }

  if (flushed_entries.empty()) {
    return Status::Ok();
  }

  // Non-sync WAL write: mutation counters are advisory/recoverable telemetry
  // that must never contend with transactional WAL fsyncs.
  Status st = engine_->WriteBatch(&batch, /*sync_wal=*/false);
  if (!st.ok()) {
    for (const DirtyEntry& entry : flushed_entries) {
      std::lock_guard<std::mutex> ov_lock(entry.slot->overlay_mu);
      if (!entry.slot->dropped &&
          entry.slot->reset_generation == entry.reset_generation) {
        entry.slot->dirty_for_persist.store(true, std::memory_order_release);
      }
    }
    return st;
  }

  return Status::Ok();
}

// =============================================================================
// Linearizable `ANALYZE` Handoff & Stats Publication
// =============================================================================

void StatsManager::BeginAnalyze(uint32_t table_id) {
  if (table_id == 0) {
    return;
  }
  auto slot = GetOrCreateMutationSlot(table_id);
  if (!slot) {
    return;
  }
  std::lock_guard<std::mutex> ov_lock(slot->overlay_mu);
  if (slot->dropped) {
    return;
  }
  ++slot->active_analyzes;
}

void StatsManager::AbortAnalyze(uint32_t table_id) noexcept {
  if (table_id == 0) {
    return;
  }
  auto slot = FindMutationSlot(table_id);
  if (!slot) {
    return;
  }
  std::lock_guard<std::mutex> ov_lock(slot->overlay_mu);
  if (slot->active_analyzes > 0) {
    --slot->active_analyzes;
  }
  if (slot->active_analyzes == 0) {
    slot->pending_analyze_deltas.clear();
    slot->pending_overflowed = false;
    slot->pending_overflow_agg = PendingAnalyzeDelta{};
  }
}

Status StatsManager::UpdateTableStats(
    const TableStats& stats,
    const std::function<std::shared_ptr<const TableCatalogEntry>(uint32_t)>&
        lookup_committed_table,
    std::optional<uint64_t> analyzed_at_mods, bool force_bump_version,
    std::optional<uint64_t> analyzed_read_ts) {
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

  // Capture `initial_slot` + `initial_reset_gen` BEFORE slow validation/WAL
  // I/O and reject stale out-of-order `ANALYZE` snapshots strictly BEFORE
  // persisting to `cf_sys` or overwriting newer in-memory statistics. Because
  // `persist_mu_` serializes `UpdateTableStats`, `FlushDirtyMutationCounters`,
  // `OnTableDropped`, and `OnStatsCleared`, checking `last_analyzed_read_ts`,
  // `dropped`, and `reset_generation` is linearizable with peer publishes.
  std::shared_ptr<AtomicTableMutationSlot> initial_slot = FindMutationSlot(tid);
  uint64_t initial_reset_gen = 0;
  if (initial_slot != nullptr) {
    bool is_dropped = false;
    bool is_stale = false;
    {
      std::lock_guard<std::mutex> ov_lock(initial_slot->overlay_mu);
      initial_reset_gen = initial_slot->reset_generation;
      if (initial_slot->dropped) {
        is_dropped = true;
      } else if (analyzed_read_ts.has_value() &&
                 initial_slot->last_analyzed_read_ts > 0 &&
                 *analyzed_read_ts < initial_slot->last_analyzed_read_ts) {
        is_stale = true;
      }
    }
    if (is_dropped) {
      if (analyzed_read_ts.has_value()) {
        AbortAnalyze(tid);
      }
      return Status::Error(
          SqlState::UNDEFINED_TABLE,
          "table with id " + std::to_string(tid) + " does not exist");
    }
    if (is_stale) {
      AbortAnalyze(tid);
      return Status::Ok();
    }
  }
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
      LogIfError(LogComp::GOVERNANCE, LogLevel::WARN,
                 "stats_sys_persist_failed",
                 engine_->DeleteSys(StatsKey(tid), /*sync_wal=*/false),
                 KV("op", "repair_delete"), KV("table_id", tid));
    } else if (repair_repersist != nullptr) {
      if (auto re_pb =
              catalog_detail::SerializeTableStatsProto(*repair_repersist);
          re_pb.ok()) {
        LogIfError(LogComp::GOVERNANCE, LogLevel::WARN,
                   "stats_sys_persist_failed",
                   engine_->PutSys(StatsKey(tid), re_pb.value(),
                                   /*sync_wal=*/false),
                   KV("op", "repair_repersist"), KV("table_id", tid));
      } else {
        LogIfError(LogComp::GOVERNANCE, LogLevel::WARN,
                   "stats_sys_persist_failed", re_pb.status(),
                   KV("op", "repair_serialize"), KV("table_id", tid));
      }
    }
    if (table_dropped) {
      return Status::Error(
          SqlState::UNDEFINED_TABLE,
          "table with id " + std::to_string(tid) + " does not exist");
    }
    // Concurrent DDL superseded this `ANALYZE`, so release the caller's
    // active-analyze reservation cleanly before returning `Ok()`.
    if (analyzed_read_ts.has_value()) {
      AbortAnalyze(tid);
    }
    return Status::Ok();
  }

  // Linearize `analyzed_at_modifications`, `live_row_delta`, and live PK
  // bounds strictly AFTER releasing `mu_` so shard and slot locks remain
  // independent leaf locks.
  auto slot = analyzed_read_ts.has_value() ? GetOrCreateMutationSlot(tid)
                                           : FindMutationSlot(tid);
  bool persist_mut = false;
  uint64_t expected_reset_gen = 0;
  uint64_t persist_total = 0;
  uint64_t persist_analyzed = 0;
  int64_t persist_delta = 0;
  if (slot != nullptr) {
    std::lock_guard<std::mutex> ov_lock(slot->overlay_mu);
    const bool slot_invalidated =
        slot->dropped ||
        (initial_slot != nullptr &&
         (slot != initial_slot || slot->reset_generation != initial_reset_gen));
    if (!slot_invalidated) {
      const uint64_t total_mods =
          slot->total_modifications.load(std::memory_order_relaxed);
      const uint64_t observed = analyzed_at_mods.value_or(total_mods);
      const uint64_t target_analyzed_at = std::min(observed, total_mods);

      uint64_t prev_analyzed =
          slot->analyzed_at_modifications.load(std::memory_order_relaxed);
      while (
          prev_analyzed < target_analyzed_at &&
          !slot->analyzed_at_modifications.compare_exchange_weak(
              prev_analyzed, target_analyzed_at, std::memory_order_relaxed)) {}

      if (analyzed_read_ts.has_value()) {
        // Advance `last_analyzed_read_ts` monotonically and rebuild
        // `live_row_delta` + live PK watermarks strictly from concurrent
        // commits whose `commit_ts > cutoff` (neither dropping concurrent
        // commits nor double-counting commits already included in the
        // `ANALYZE` snapshot).
        slot->last_analyzed_read_ts =
            std::max(slot->last_analyzed_read_ts, *analyzed_read_ts);
        const uint64_t cutoff = slot->last_analyzed_read_ts;

        int64_t rebuilt_delta = 0;
        std::string rebuilt_min_pk;
        std::string rebuilt_max_pk;

        for (const PendingAnalyzeDelta& entry : slot->pending_analyze_deltas) {
          if (entry.commit_ts > cutoff) {
            rebuilt_delta += entry.net_row_delta;
            WidenPkBounds(entry.min_pk_prefix, entry.max_pk_prefix,
                          &rebuilt_min_pk, &rebuilt_max_pk);
          }
        }
        if (slot->pending_overflowed &&
            slot->pending_overflow_agg.commit_ts > cutoff) {
          rebuilt_delta += slot->pending_overflow_agg.net_row_delta;
          WidenPkBounds(slot->pending_overflow_agg.min_pk_prefix,
                        slot->pending_overflow_agg.max_pk_prefix,
                        &rebuilt_min_pk, &rebuilt_max_pk);
        }

        slot->live_row_delta.store(rebuilt_delta, std::memory_order_relaxed);
        slot->live_min_pk_suffix = std::move(rebuilt_min_pk);
        slot->live_max_pk_suffix = std::move(rebuilt_max_pk);

        if (slot->active_analyzes > 0) {
          --slot->active_analyzes;
        }
        if (slot->active_analyzes == 0) {
          slot->pending_analyze_deltas.clear();
          slot->pending_overflowed = false;
          slot->pending_overflow_agg = PendingAnalyzeDelta{};
        } else {
          std::erase_if(slot->pending_analyze_deltas,
                        [cutoff](const PendingAnalyzeDelta& e) {
                          return e.commit_ts <= cutoff;
                        });
          if (slot->pending_overflowed &&
              slot->pending_overflow_agg.commit_ts <= cutoff) {
            slot->pending_overflowed = false;
            slot->pending_overflow_agg = PendingAnalyzeDelta{};
          }
        }
      } else {
        // Direct stats publication without an `ANALYZE` snapshot scope resets
        // incremental overlays so synthetic test updates reflect exact rows.
        slot->live_row_delta.store(0, std::memory_order_relaxed);
        slot->live_min_pk_suffix.clear();
        slot->live_max_pk_suffix.clear();
      }

      (void)slot->dirty_for_persist.exchange(false, std::memory_order_acq_rel);
      persist_total = slot->total_modifications.load(std::memory_order_relaxed);
      persist_analyzed = std::min(
          slot->analyzed_at_modifications.load(std::memory_order_relaxed),
          persist_total);
      persist_delta = slot->live_row_delta.load(std::memory_order_relaxed);
      expected_reset_gen = slot->reset_generation;
      persist_mut = true;
    } else if (analyzed_read_ts.has_value()) {
      if (slot->active_analyzes > 0) {
        --slot->active_analyzes;
      }
      if (slot->active_analyzes == 0) {
        slot->pending_analyze_deltas.clear();
        slot->pending_overflowed = false;
        slot->pending_overflow_agg = PendingAnalyzeDelta{};
      }
    }
  }

  // Persist the updated 24-byte `stats_mut:<tid>` record (non-sync WAL) right
  // after releasing `overlay_mu` so a crash immediately following manual
  // `ANALYZE` cannot reload a stale pre-`ANALYZE` `live_row_delta` and
  // double-count rows on recovery.
  if (persist_mut && slot != nullptr) {
    if (Status mut_st =
            engine_->PutSys(StatsMutKey(tid),
                            EncodeMutationRecord(
                                persist_total, persist_analyzed, persist_delta),
                            /*sync_wal=*/false);
        !mut_st.ok()) {
      LogIfError(LogComp::GOVERNANCE, LogLevel::WARN,
                 "stats_sys_persist_failed", mut_st, KV("op", "put_mutation"),
                 KV("table_id", tid));
      std::lock_guard<std::mutex> ov_lock(slot->overlay_mu);
      if (!slot->dropped && slot->reset_generation == expected_reset_gen) {
        slot->dirty_for_persist.store(true, std::memory_order_release);
      }
    }
  }

  return Status::Ok();
}

// =============================================================================
// Zero-Copy Read Lookups & DDL Cache Maintenance
// =============================================================================

std::shared_ptr<const TableStats> StatsManager::GetTableStats(
    uint32_t table_id) const {
  std::shared_lock<std::shared_mutex> lock(mu_);
  const auto it = stats_by_table_id_.find(table_id);
  if (it == stats_by_table_id_.end()) {
    return nullptr;
  }
  return it->second;
}

LiveTableStatsView StatsManager::GetLiveTableStats(uint32_t table_id) const {
  LiveTableStatsView view;
  view.base = GetTableStats(table_id);
  if (!view.base) {
    return view;
  }

  auto slot = FindMutationSlot(table_id);
  if (slot != nullptr) {
    std::lock_guard<std::mutex> ov_lock(slot->overlay_mu);
    view.live_row_delta = slot->live_row_delta.load(std::memory_order_relaxed);
    if (!slot->live_min_pk_suffix.empty()) {
      view.live_min_pk_key = slot->live_min_pk_suffix;
    }
    if (!slot->live_max_pk_suffix.empty()) {
      view.live_max_pk_key = slot->live_max_pk_suffix;
    }
  }
  return view;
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
    batch->DeleteSys(StatsMutKey(table_id));
  }
}

void StatsManager::OnTableDropped(uint32_t table_id) {
  std::lock_guard<std::mutex> persist_lock(persist_mu_);
  {
    std::unique_lock<std::shared_mutex> lock(mu_);
    stats_by_table_id_.erase(table_id);
    versioned_stats_by_table_id_.erase(table_id);
    stats_versions_.erase(table_id);
  }

  std::shared_ptr<AtomicTableMutationSlot> slot;
  if (table_id != 0) {
    MutationShard& shard = mutation_shards_[ShardIndex(table_id)];
    std::unique_lock<std::shared_mutex> lock(shard.mu);
    shard.dropped_tids.insert(table_id);
    if (const auto it = shard.slots.find(table_id); it != shard.slots.end()) {
      slot = std::move(it->second);
      shard.slots.erase(it);
    }
  }
  if (slot != nullptr) {
    std::lock_guard<std::mutex> ov_lock(slot->overlay_mu);
    ++slot->reset_generation;
    slot->dropped = true;
    slot->live_row_delta.store(0, std::memory_order_relaxed);
    slot->live_min_pk_suffix.clear();
    slot->live_max_pk_suffix.clear();
    slot->pending_analyze_deltas.clear();
    slot->pending_overflowed = false;
    slot->pending_overflow_agg = PendingAnalyzeDelta{};
    slot->dirty_for_persist.store(false, std::memory_order_release);
  }
  if (engine_ != nullptr && table_id != 0) {
    StorageWriteBatch batch = engine_->NewWriteBatch();
    StageDeleteStats(table_id, &batch);
    LogIfError(LogComp::GOVERNANCE, LogLevel::WARN, "stats_sys_persist_failed",
               engine_->WriteBatch(&batch, /*sync_wal=*/false),
               KV("op", "drop_delete"), KV("table_id", table_id));
  }
}

void StatsManager::OnStatsCleared(uint32_t table_id, bool reset_mutations) {
  std::lock_guard<std::mutex> persist_lock(persist_mu_);
  {
    std::unique_lock<std::shared_mutex> lock(mu_);
    stats_by_table_id_.erase(table_id);
    versioned_stats_by_table_id_.erase(table_id);
    stats_versions_[table_id] = next_stats_version_++;
  }

  // Always clear post-`ANALYZE` online row deltas and leading-PK bounds on
  // `TRUNCATE` or schema-changing DDL so stale pre-clear bounds never leak.
  if (auto slot = FindMutationSlot(table_id); slot != nullptr) {
    std::lock_guard<std::mutex> ov_lock(slot->overlay_mu);
    ++slot->reset_generation;
    slot->live_row_delta.store(0, std::memory_order_relaxed);
    slot->live_min_pk_suffix.clear();
    slot->live_max_pk_suffix.clear();
    slot->pending_analyze_deltas.clear();
    slot->pending_overflowed = false;
    slot->pending_overflow_agg = PendingAnalyzeDelta{};
    if (reset_mutations) {
      const uint64_t total =
          slot->total_modifications.load(std::memory_order_relaxed);
      slot->analyzed_at_modifications.store(total, std::memory_order_relaxed);
      // `TRUNCATE TABLE` swaps to a fresh empty physical storage generation;
      // clear staging/patch counters so background flush workers never spin at
      // 1 Hz on an empty truncated table.
      slot->writes_since_storage_swap.store(0, std::memory_order_relaxed);
      slot->bytes_since_storage_swap.store(0, std::memory_order_relaxed);
      slot->first_stage_write_steady_ns.store(0, std::memory_order_relaxed);
    }
    slot->dirty_for_persist.store(false, std::memory_order_release);
  }
  if (engine_ != nullptr && table_id != 0) {
    StorageWriteBatch batch = engine_->NewWriteBatch();
    StageDeleteStats(table_id, &batch);
    LogIfError(LogComp::GOVERNANCE, LogLevel::WARN, "stats_sys_persist_failed",
               engine_->WriteBatch(&batch, /*sync_wal=*/false),
               KV("op", "clear_delete"), KV("table_id", table_id));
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

// =============================================================================
// 64-Shard Atomic Mutation Tracking & `AUTO-ANALYZE` Selection
// =============================================================================

void StatsManager::RecordCommittedTableMutations(
    const std::unordered_map<uint32_t, TableCommitStatsDelta>& deltas) {
  if (deltas.empty()) {
    return;
  }

  for (const auto& [tid, delta] : deltas) {
    if (tid == 0 || delta.Empty()) {
      continue;
    }

    auto slot = GetOrCreateMutationSlot(tid);
    if (!slot) {
      continue;
    }

    // 1. Always increment cumulative `AUTO-ANALYZE` counters atomically.
    //    Row-store `0x01` writes (`delta.total_modifications`) ALSO increment
    //    `writes_since_storage_swap` / `bytes_since_storage_swap` and stamp
    //    `first_stage_write_steady_ns` on `0 -> >0`; Direct-to-PAX inserts
    //    (`delta.pax_direct_rows`) ONLY update `AUTO-ANALYZE` & `live_row_delta`
    //    so bulk PAX loads never trigger spurious `S_stage` flushes.
    const uint64_t combined_mods =
        delta.total_modifications + delta.pax_direct_rows;
    if (combined_mods > 0) {
      slot->total_modifications.fetch_add(combined_mods,
                                          std::memory_order_relaxed);
      slot->dirty_for_persist.store(true, std::memory_order_release);
    }
    if (delta.total_modifications > 0) {
      const uint64_t prev_writes = slot->writes_since_storage_swap.fetch_add(
          delta.total_modifications, std::memory_order_relaxed);
      if (prev_writes == 0) {
        const uint64_t now_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count());
        uint64_t expected = 0;
        slot->first_stage_write_steady_ns.compare_exchange_strong(
            expected, now_ns, std::memory_order_relaxed);
      }
    }
    if (delta.written_bytes > 0) {
      slot->bytes_since_storage_swap.fetch_add(delta.written_bytes,
                                               std::memory_order_relaxed);
    }

    // 2. Update online incremental row delta and leading-PK bounds under the
    //    per-table leaf lock, ignoring delayed callbacks whose `commit_ts` was
    //    already absorbed by a newer published `ANALYZE` snapshot.
    const int64_t combined_row_delta =
        delta.net_row_delta + static_cast<int64_t>(delta.pax_direct_rows);
    if (combined_row_delta != 0 || !delta.min_pk_prefix.empty() ||
        !delta.max_pk_prefix.empty()) {
      std::lock_guard<std::mutex> ov_lock(slot->overlay_mu);
      if (slot->dropped) {
        continue;
      }
      if (slot->last_analyzed_read_ts > 0 &&
          delta.commit_ts <= slot->last_analyzed_read_ts) {
        continue;
      }

      if (combined_row_delta != 0) {
        slot->live_row_delta.fetch_add(combined_row_delta,
                                       std::memory_order_relaxed);
        slot->dirty_for_persist.store(true, std::memory_order_release);
      }

      WidenPkBounds(delta.min_pk_prefix, delta.max_pk_prefix,
                    &slot->live_min_pk_suffix, &slot->live_max_pk_suffix);

      if (slot->active_analyzes > 0) {
        if (slot->pending_analyze_deltas.size() < kMaxPendingAnalyzeDeltas) {
          slot->pending_analyze_deltas.push_back(PendingAnalyzeDelta{
              .commit_ts = delta.commit_ts,
              .net_row_delta = combined_row_delta,
              .min_pk_prefix = delta.min_pk_prefix,
              .max_pk_prefix = delta.max_pk_prefix,
          });
        } else {
          // Bounded-memory fallback: coalesce excess concurrent commits into
          // one aggregate delta retaining the max commit_ts and widest bounds.
          slot->pending_overflowed = true;
          slot->pending_overflow_agg.commit_ts =
              std::max(slot->pending_overflow_agg.commit_ts, delta.commit_ts);
          slot->pending_overflow_agg.net_row_delta += combined_row_delta;
          WidenPkBounds(delta.min_pk_prefix, delta.max_pk_prefix,
                        &slot->pending_overflow_agg.min_pk_prefix,
                        &slot->pending_overflow_agg.max_pk_prefix);
        }
      }
    }
  }
}

uint64_t StatsManager::SnapshotTableModificationCount(
    uint32_t table_id) const noexcept {
  auto slot = FindMutationSlot(table_id);
  return (slot != nullptr)
             ? slot->total_modifications.load(std::memory_order_relaxed)
             : 0;
}

uint64_t StatsManager::GetTablePendingModifications(
    uint32_t table_id) const noexcept {
  auto slot = FindMutationSlot(table_id);
  if (!slot) {
    return 0;
  }
  const uint64_t total =
      slot->total_modifications.load(std::memory_order_relaxed);
  const uint64_t analyzed_at =
      slot->analyzed_at_modifications.load(std::memory_order_relaxed);
  return (total >= analyzed_at) ? (total - analyzed_at) : 0;
}

void StatsManager::ResetTableMutations(uint32_t table_id) noexcept {
  auto slot = FindMutationSlot(table_id);
  if (!slot) {
    return;
  }
  const uint64_t total =
      slot->total_modifications.load(std::memory_order_relaxed);
  slot->analyzed_at_modifications.store(total, std::memory_order_relaxed);
  slot->writes_since_storage_swap.store(0, std::memory_order_relaxed);
  slot->bytes_since_storage_swap.store(0, std::memory_order_relaxed);
  slot->first_stage_write_steady_ns.store(0, std::memory_order_relaxed);
  {
    std::lock_guard<std::mutex> ov_lock(slot->overlay_mu);
    ++slot->reset_generation;
    slot->live_row_delta.store(0, std::memory_order_relaxed);
    slot->live_min_pk_suffix.clear();
    slot->live_max_pk_suffix.clear();
  }
  slot->dirty_for_persist.store(true, std::memory_order_release);
}

std::pair<uint64_t, uint64_t> StatsManager::GetColdPatchCounters(
    uint32_t table_id) const noexcept {
  auto slot = FindMutationSlot(table_id);
  if (!slot) {
    return {0u, 0u};
  }
  return {slot->writes_since_storage_swap.load(std::memory_order_relaxed),
          slot->bytes_since_storage_swap.load(std::memory_order_relaxed)};
}

void StatsManager::ResetColdPatchCounters(uint32_t table_id,
                                          uint64_t initial_writes,
                                          uint64_t initial_bytes) {
  auto slot = (initial_writes > 0 || initial_bytes > 0)
                  ? GetOrCreateMutationSlot(table_id)
                  : FindMutationSlot(table_id);
  if (!slot) {
    return;
  }
  slot->writes_since_storage_swap.store(initial_writes,
                                        std::memory_order_relaxed);
  slot->bytes_since_storage_swap.store(initial_bytes,
                                       std::memory_order_relaxed);
  if (initial_writes == 0) {
    slot->first_stage_write_steady_ns.store(0, std::memory_order_relaxed);
  } else {
    const uint64_t now_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
    slot->first_stage_write_steady_ns.store(now_ns, std::memory_order_relaxed);
  }
}

void StatsManager::SubtractColdPatchCounters(uint32_t table_id,
                                             uint64_t sub_writes,
                                             uint64_t sub_bytes) noexcept {
  auto slot = FindMutationSlot(table_id);
  if (!slot) {
    return;
  }

  auto sat_sub = [](std::atomic<uint64_t>& counter, uint64_t sub) noexcept {
    if (sub == 0) {
      return counter.load(std::memory_order_relaxed);
    }
    uint64_t cur = counter.load(std::memory_order_relaxed);
    while (cur > 0) {
      const uint64_t next = (cur > sub) ? (cur - sub) : 0u;
      if (counter.compare_exchange_weak(cur, next, std::memory_order_relaxed)) {
        return next;
      }
    }
    return uint64_t{0};
  };
  const uint64_t rem_writes =
      sat_sub(slot->writes_since_storage_swap, sub_writes);
  (void)sat_sub(slot->bytes_since_storage_swap, sub_bytes);

  if (rem_writes == 0) {
    slot->first_stage_write_steady_ns.store(0, std::memory_order_relaxed);
  } else {
    const uint64_t now_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
    slot->first_stage_write_steady_ns.store(now_ns, std::memory_order_relaxed);
  }
}

uint64_t StatsManager::GetFirstStageWriteSteadyNs(
    uint32_t table_id) const noexcept {
  auto slot = FindMutationSlot(table_id);
  return (slot != nullptr)
             ? slot->first_stage_write_steady_ns.load(std::memory_order_relaxed)
             : 0u;
}

void StatsManager::SeedStageWriteIfUnset(uint32_t table_id, uint64_t writes,
                                         uint64_t now_steady_ns) {
  if (writes == 0) {
    return;
  }
  auto slot = GetOrCreateMutationSlot(table_id);
  if (!slot) {
    return;
  }
  uint64_t expected_w = 0;
  if (slot->writes_since_storage_swap.compare_exchange_strong(
          expected_w, writes, std::memory_order_relaxed)) {
    uint64_t expected_ts = 0;
    slot->first_stage_write_steady_ns.compare_exchange_strong(
        expected_ts, now_steady_ns, std::memory_order_relaxed);
  }
}

void StatsManager::EraseTableMutations(uint32_t table_id) noexcept {
  std::shared_ptr<AtomicTableMutationSlot> erased_slot;
  {
    MutationShard& shard = mutation_shards_[ShardIndex(table_id)];
    std::unique_lock<std::shared_mutex> lock(shard.mu);
    if (const auto it = shard.slots.find(table_id); it != shard.slots.end()) {
      erased_slot = std::move(it->second);
      shard.slots.erase(it);
    }
  }
  if (erased_slot != nullptr) {
    std::lock_guard<std::mutex> ov_lock(erased_slot->overlay_mu);
    ++erased_slot->reset_generation;
    erased_slot->live_row_delta.store(0, std::memory_order_relaxed);
    erased_slot->live_min_pk_suffix.clear();
    erased_slot->live_max_pk_suffix.clear();
    erased_slot->pending_analyze_deltas.clear();
    erased_slot->pending_overflowed = false;
    erased_slot->pending_overflow_agg = PendingAnalyzeDelta{};
    erased_slot->dirty_for_persist.store(false, std::memory_order_release);
  }
}

std::vector<uint32_t> StatsManager::GetTablesDueForAutoAnalyze(
    uint64_t threshold, double scale_factor,
    const std::function<bool(uint32_t)>& is_eligible_table) const {
  // Phase 1: Snapshot candidates across the 64 independent shards strictly
  // BEFORE inspecting table existence or `mu_`.
  std::vector<std::pair<uint32_t, uint64_t>> candidates;
  for (const MutationShard& shard : mutation_shards_) {
    std::shared_lock<std::shared_mutex> lock(shard.mu);
    for (const auto& [tid, slot] : shard.slots) {
      if (!slot) {
        continue;
      }
      const uint64_t total =
          slot->total_modifications.load(std::memory_order_relaxed);
      const uint64_t analyzed_at =
          slot->analyzed_at_modifications.load(std::memory_order_relaxed);
      const uint64_t pending =
          (total >= analyzed_at) ? (total - analyzed_at) : 0;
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
