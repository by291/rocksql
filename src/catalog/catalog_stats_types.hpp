#pragma once

// =============================================================================
// catalog/catalog_stats_types.hpp — Optimizer & Extended Statistics Types
// =============================================================================
//
// Zero-cycle leaf header defining persistent optimizer statistics collected by
// `ANALYZE` / `AUTO-ANALYZE` and multi-column extended statistics definitions
// (`CREATE STATISTICS`).
//
// Included by `catalog/catalog_types.hpp` for backward compatibility; focused
// callers may include this header directly.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "common/types/geometry_types.hpp"
#include "common/types/value.hpp"
#include "storage/key_codec.hpp"

namespace rocksql {

// Hard limits and thresholds for PostgreSQL-compatible extended multi-column
// statistics (`CREATE STATISTICS`).
inline constexpr size_t kMaxExtendedStatColumns = 8;
inline constexpr size_t kMaxMultiColMcvEntries = 100;
inline constexpr size_t kMaxDependencyDeterminantCols = 4;
inline constexpr size_t kMaxDependencyEntries = 256;
inline constexpr double kMinDependencyDegree = 0.01;

// Bitmask of collected multi-column statistic kinds requested on an
// `ExtendedStatDef`.
enum ExtendedStatKind : uint8_t {
  kExtStatNone = 0,
  kExtStatNdistinct = 1 << 0,
  kExtStatDependencies = 1 << 1,
  kExtStatMcv = 1 << 2,
  kExtStatAll = kExtStatNdistinct | kExtStatDependencies | kExtStatMcv,
};

// Persistent definition of one multi-column extended statistics object
// (`CREATE STATISTICS [schema.]stat_name [(kinds)] ON c1, c2 ... FROM tbl`).
struct ExtendedStatDef {
  uint32_t stat_id = 0;
  std::string schema_name = "public";
  std::string stat_name;

  // Sorted ascending persistent `ColumnDef::col_id` values (`2..8` columns).
  std::vector<uint32_t> col_ids;
  uint8_t kinds = kExtStatAll;

  bool operator==(const ExtendedStatDef&) const = default;
};

// Input parameters for `Catalog::CreateExtendedStatInTxn`.
struct CreateExtendedStatRequest {
  std::string schema_name = "public";
  std::string stat_name;
  uint32_t table_id = 0;
  std::vector<uint32_t> col_ids;
  uint8_t kinds = kExtStatAll;
  bool if_not_exists = false;
  bool require_schema_exists = false;
};

// Lookup result pairing an `ExtendedStatDef` with its owning `table_id`.
struct ResolvedExtendedStat {
  uint32_t table_id = 0;
  ExtendedStatDef def;

  bool operator==(const ResolvedExtendedStat&) const = default;
};

// Maximum per-column sample rows retained via reservoir sampling during
// `ANALYZE` for MCV and equi-depth histogram construction.
inline constexpr size_t kAnalyzeSampleRows = 30000;

// Maximum Most-Common-Value entries persisted per column in `ColumnStats::mcv`.
inline constexpr size_t kMaxMcvEntries = 100;

// Maximum equi-depth histogram buckets persisted per column (`<= 101` bounds).
inline constexpr size_t kMaxHistogramBuckets = 100;

// Maximum variable-length byte payload sampled into MCV / histogram summaries
// so oversized blobs never bloat `cf_meta["stats:<table_id>"]`.
inline constexpr size_t kMaxStatStringBytes = 1024;

// Upper sanity bound for persisted `ColumnStats::avg_width` (16 MiB).
inline constexpr int32_t kMaxColumnAvgWidthBytes = 1 << 24;

// Most-Common-Value summary entry stored in `ColumnStats::mcv`.
// `freq` is the estimated fraction of ALL table rows (including NULLs) equal
// to `value`, so `0.0 < freq <= 1.0` and `sum(mcv.freq) <= 1.0 - null_frac`.
struct McvEntry {
  Value value;
  double freq = 0.0;

  bool operator==(const McvEntry&) const = default;
};

// One top-level `BinaryExists` (`?`) key frequency entry in `JsonbColumnStats`.
struct JsonbKeyFreq {
  std::string key;
  double freq = 0.0;

  bool operator==(const JsonbKeyFreq&) const = default;
};

// One all-depth `jsonb_path_ops` 64-bit leaf-hash frequency entry in
// `JsonbColumnStats`.
struct JsonbPathValFreq {
  uint64_t path_hash = 0;
  double freq = 0.0;

  bool operator==(const JsonbPathValFreq&) const = default;
};

// Compact structural JSONB statistics (~<= 6 KiB) collected off-snapshot during
// `ANALYZE` / `AUTO-ANALYZE` to estimate `@>`, `<@`, `?`, `?|`, `?&`, and
// unindexed `doc->>'k' = 'v'` / `doc['k'] = '"v"'` selectivities.
struct JsonbColumnStats {
  uint64_t sampled_docs = 0;
  double avg_keys_per_doc = 0.0;
  double default_unseen_key_freq = 0.01;
  double default_unseen_path_val_freq = 0.005;
  std::vector<JsonbKeyFreq> top_keys;          // Up to 128, sorted by `key`
  std::vector<JsonbPathValFreq> top_path_vals; // Up to 128, sorted by `path_hash`

  bool operator==(const JsonbColumnStats&) const = default;
};

// Default and maximum per-axis 2D histogram grid dimensions for `GEOMETRY`.
inline constexpr uint32_t kDefaultSpatialGridNx = 16;
inline constexpr uint32_t kDefaultSpatialGridNy = 16;
inline constexpr uint32_t kMaxSpatialGridDim = 32;

// Compact 2D spatial grid histogram statistics (~1 KiB for 16x16) collected
// during `ANALYZE` / `AUTO-ANALYZE` for `TypeId::GEOMETRY` columns.
struct SpatialColumnStats {
  uint64_t sampled_non_empty = 0;
  uint64_t sampled_empty = 0;
  BBox2D grid_extent{};      // Outlier-clamped (1%..99%) extent spanned by grid
  BBox2D observed_extent{};  // Raw union extent of all sampled non-empty rows
  uint32_t grid_nx = 0;
  uint32_t grid_ny = 0;
  std::vector<float> cell_counts;  // Row-major `[iy * grid_nx + ix]`
  double avg_bbox_width = 0.0;
  double avg_bbox_height = 0.0;
  int32_t uniform_srid = 0;

  bool operator==(const SpatialColumnStats&) const = default;
};

// Per-column optimizer statistics collected by `ANALYZE` and persisted under
// `cf_meta["stats:<table_id>"]`.
struct ColumnStats {
  uint32_t col_id = 0;
  double null_frac = 0.0;
  uint64_t ndv = 0;
  std::optional<Value> min_val;
  std::optional<Value> max_val;

  // Top Most Common Values sorted by descending `freq`, tie-broken by
  // canonical ascending `KeyCodec::EncodeValueAsc` byte order.
  std::vector<McvEntry> mcv;

  // Equi-depth quantile boundaries over non-NULL, non-MCV values sorted in
  // canonical ascending `KeyCodec::EncodeValueAsc` byte order (`B + 1` bounds
  // for `B` buckets, `2 <= size <= kMaxHistogramBuckets + 1`, or empty).
  std::vector<Value> histogram_bounds;

  // Average non-NULL byte width collected by `ANALYZE` (PostgreSQL `stawidth`),
  // measuring full payload length even for wide varlens `> 1024B`. `0` means
  // unpopulated and falls back to `CostModel::DefaultTypeWidthBytes`.
  int32_t avg_width = 0;

  // Optional structural JSONB statistics populated by `ANALYZE` on
  // `TypeId::JSONB` columns (`std::nullopt` for non-JSONB or unanalyzed cols).
  std::optional<JsonbColumnStats> jsonb_stats;

  // Optional 2D spatial grid histogram statistics populated by `ANALYZE` on
  // `TypeId::GEOMETRY` columns (`std::nullopt` for non-geometry or unanalyzed
  // cols).
  std::optional<SpatialColumnStats> spatial_stats;

  // Non-persisted canonical `KeyCodec::EncodeValueAsc` byte caches aligned 1:1
  // with `mcv`, `histogram_bounds`, `min_val`, and `max_val`. Populated once
  // by `BuildEncodedCaches()` on deserialization / analysis so selectivity and
  // PSP bucket classification compare and binary-search directly without
  // re-encoding summary boundaries per query. Excluded from `operator==`.
  std::vector<std::string> encoded_mcv_keys;
  std::vector<std::string> encoded_histogram_bounds;
  std::optional<std::string> encoded_min_key = std::nullopt;
  std::optional<std::string> encoded_max_key = std::nullopt;

  // Populates the derived canonical byte-order caches from `mcv`,
  // `histogram_bounds`, `min_val`, and `max_val`.
  void BuildEncodedCaches() {
    encoded_mcv_keys.clear();
    encoded_mcv_keys.reserve(mcv.size());
    for (const McvEntry& entry : mcv) {
      std::string enc;
      KeyCodec::EncodeValueAsc(entry.value, &enc);
      encoded_mcv_keys.push_back(std::move(enc));
    }

    encoded_histogram_bounds.clear();
    encoded_histogram_bounds.reserve(histogram_bounds.size());
    for (const Value& bound : histogram_bounds) {
      std::string enc;
      KeyCodec::EncodeValueAsc(bound, &enc);
      encoded_histogram_bounds.push_back(std::move(enc));
    }

    if (min_val.has_value() && !min_val->IsNull()) {
      std::string enc;
      KeyCodec::EncodeValueAsc(*min_val, &enc);
      encoded_min_key = std::move(enc);
    } else {
      encoded_min_key.reset();
    }

    if (max_val.has_value() && !max_val->IsNull()) {
      std::string enc;
      KeyCodec::EncodeValueAsc(*max_val, &enc);
      encoded_max_key = std::move(enc);
    } else {
      encoded_max_key.reset();
    }
  }

  // Compares persisted statistical fields only; derived encoded byte caches
  // are intentionally excluded so equality reflects semantic statistics state.
  bool operator==(const ColumnStats& o) const {
    return col_id == o.col_id && null_frac == o.null_frac && ndv == o.ndv &&
           min_val == o.min_val && max_val == o.max_val && mcv == o.mcv &&
           histogram_bounds == o.histogram_bounds && avg_width == o.avg_width &&
           jsonb_stats == o.jsonb_stats && spatial_stats == o.spatial_stats;
  }
};

// One multi-column distinct-value count entry (`ndistinct`) for a subset `S`
// (`|S| >= 2`) of an `ExtendedStatDef`'s columns.
struct NdistinctEntry {
  std::vector<uint32_t> col_ids;
  uint64_t ndv = 0;

  bool operator==(const NdistinctEntry&) const = default;
};

// One functional-dependency strength entry (`dependencies`): `det_col_ids =>
// dep_col_id` with strength `degree` in `(0.0, 1.0]`.
struct DependencyEntry {
  std::vector<uint32_t> det_col_ids;
  uint32_t dep_col_id = 0;
  double degree = 0.0;

  bool operator==(const DependencyEntry&) const = default;
};

// One multi-column Most-Common-Value tuple (`mcv`) aligned 1-to-1 with
// `ExtendedStatData::col_ids` (preserving SQL NULLs).
struct MultiColMcvEntry {
  std::vector<Value> values;
  double freq = 0.0;
  double base_freq = 0.0;

  bool operator==(const MultiColMcvEntry&) const = default;
};

// Collected multi-column statistics payload for one `ExtendedStatDef`,
// persisted alongside per-column `ColumnStats` in `cf_meta["stats:<tid>"]`.
struct ExtendedStatData {
  uint32_t stat_id = 0;
  std::vector<uint32_t> col_ids;
  std::vector<NdistinctEntry> ndistinct;
  std::vector<DependencyEntry> dependencies;
  std::vector<MultiColMcvEntry> mcv;

  bool operator==(const ExtendedStatData&) const = default;
};

// Per-index optimizer statistics collected by `ANALYZE` for expression and
// partial indexes, persisted alongside `ColumnStats` in `cf_sys["stats:<tid>"]`.
//
// Each entry in `expr_key_stats` reuses `ColumnStats` (MCV, equi-depth
// histogram, NDV, null_frac, avg_width, and pre-encoded byte caches), storing
// the 0-based `key_pos` inside `IndexCatalogEntry::key_columns` in `col_id`.
struct IndexStats {
  uint32_t index_id = 0;
  uint64_t indexed_row_count = 0;
  double indexed_frac = 1.0;
  std::vector<ColumnStats> expr_key_stats;

  void BuildEncodedCaches() {
    for (ColumnStats& cs : expr_key_stats) {
      cs.BuildEncodedCaches();
    }
  }

  [[nodiscard]] const ColumnStats* FindExprKeyStats(
      uint32_t key_pos) const noexcept {
    for (const ColumnStats& cs : expr_key_stats) {
      if (cs.col_id == key_pos) {
        return &cs;
      }
    }
    return nullptr;
  }

  bool operator==(const IndexStats&) const = default;
};

// Persistent table- and column-level optimizer statistics for one relation.
struct TableStats {
  uint32_t table_id = 0;
  uint64_t row_count = 0;
  std::vector<ColumnStats> column_stats;
  std::vector<ExtendedStatData> extended_stats;
  std::vector<IndexStats> index_stats;

  // Non-persisted O(1) lookup index mapping `ColumnStats::col_id -> index in
  // column_stats`. Populated by `BuildEncodedCaches()` and excluded from
  // `operator==`.
  ankerl::unordered_dense::map<uint32_t, size_t> col_id_to_idx;

  // Populates `col_id_to_idx` and every column's / expression-key's pre-encoded
  // canonical key caches deterministically.
  void BuildEncodedCaches() {
    col_id_to_idx.clear();
    col_id_to_idx.reserve(column_stats.size());
    for (size_t i = 0; i < column_stats.size(); ++i) {
      column_stats[i].BuildEncodedCaches();
      col_id_to_idx[column_stats[i].col_id] = i;
    }

    for (IndexStats& is : index_stats) {
      is.BuildEncodedCaches();
    }
  }

  // O(1) lookup of `ColumnStats` by `col_id` using `col_id_to_idx`, falling
  // back to a linear scan for hand-constructed stats that skipped
  // `BuildEncodedCaches()`.
  [[nodiscard]] const ColumnStats* FindColumnStats(
      uint32_t col_id) const noexcept {
    if (!col_id_to_idx.empty()) {
      const auto it = col_id_to_idx.find(col_id);
      if (it != col_id_to_idx.end() && it->second < column_stats.size() &&
          column_stats[it->second].col_id == col_id) {
        return &column_stats[it->second];
      }
      if (col_id_to_idx.size() == column_stats.size()) {
        return nullptr;
      }
    }

    for (const ColumnStats& cs : column_stats) {
      if (cs.col_id == col_id) {
        return &cs;
      }
    }
    return nullptr;
  }

  // Looks up collected `IndexStats` by `index_id` (returns `nullptr` if none).
  [[nodiscard]] const IndexStats* FindIndexStats(
      uint32_t index_id) const noexcept {
    for (const IndexStats& is : index_stats) {
      if (is.index_id == index_id) {
        return &is;
      }
    }
    return nullptr;
  }

  // Looks up expression-key `ColumnStats` for `(index_id, key_pos)` where
  // `key_pos` is the 0-based position inside `IndexCatalogEntry::key_columns`.
  [[nodiscard]] const ColumnStats* FindIndexExprKeyStats(
      uint32_t index_id, uint32_t key_pos) const noexcept {
    const IndexStats* is = FindIndexStats(index_id);
    return (is != nullptr) ? is->FindExprKeyStats(key_pos) : nullptr;
  }

  // Compares persisted statistical fields only; derived `col_id_to_idx` is
  // intentionally excluded.
  bool operator==(const TableStats& o) const {
    return table_id == o.table_id && row_count == o.row_count &&
           column_stats == o.column_stats &&
           extended_stats == o.extended_stats &&
           index_stats == o.index_stats;
  }
};

// Zero-copy view combining a table's immutable persisted `TableStats` snapshot
// with online post-`ANALYZE` incremental row deltas and leading-PK bounds.
struct LiveTableStatsView {
  std::shared_ptr<const TableStats> base;
  int64_t live_row_delta = 0;
  std::optional<std::string> live_min_pk_key;
  std::optional<std::string> live_max_pk_key;

  // Returns `max(0, base->row_count + live_row_delta)` with overflow/underflow
  // protection, or `0` when `base == nullptr`.
  [[nodiscard]] uint64_t EffectiveRowCount() const noexcept {
    if (!base) {
      return 0;
    }
    if (live_row_delta >= 0) {
      const uint64_t add = static_cast<uint64_t>(live_row_delta);
      return (base->row_count <= std::numeric_limits<uint64_t>::max() - add)
                 ? (base->row_count + add)
                 : std::numeric_limits<uint64_t>::max();
    }
    const uint64_t sub =
        static_cast<uint64_t>(-(live_row_delta + 1)) + uint64_t{1};
    return (base->row_count > sub) ? (base->row_count - sub) : uint64_t{0};
  }
};

}  // namespace rocksql
