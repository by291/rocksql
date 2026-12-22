// =============================================================================
// catalog/catalog_codec_stats.cpp — TableStats Validation & Protobuf Codec
// =============================================================================
//
// Isolated sibling translation unit of `catalog_codec.cpp` handling optimizer
// statistics validation, normalization, and Protobuf serialization for:
//   - Per-column `ColumnStats` (MCV, equi-depth histogram, JSONB, spatial 2D)
//   - Multi-column `ExtendedStatData` (ndistinct, dependencies, MCV tuples)
//   - Per-index `IndexStats` (partial/expression index summaries)
//   - Shared `StatValue` validation helpers declared in
//     `catalog/catalog_codec_internal.hpp`
//
// Layer Boundary Invariant:
//   Allowlisted via `"catalog/catalog_codec*.cpp"` in
//   `scripts/check_layer_deps.py` so `.pb.h` never escapes `src/catalog/`.
// =============================================================================

#include "catalog/catalog_codec.hpp"
#include "catalog/catalog_codec_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "catalog/proto/catalog.pb.h"
#include "storage/key_codec.hpp"

namespace rocksql::catalog_detail {
namespace {

namespace pb = ::rocksql::catalog::pb;

const ColumnDef* FindColumnById(const TableCatalogEntry& table,
                                uint32_t col_id) noexcept {
  for (const ColumnDef& col : table.columns) {
    if (col.col_id == col_id) {
      return &col;
    }
  }
  return nullptr;
}

// Validates and normalizes one `ColumnStats` payload against `col` (shared
// between base-table `column_stats` and expression-index `expr_key_stats`).
Status ValidateAndNormalizeSingleColumnStats(const ColumnStats& cs,
                                             const ColumnDef& col,
                                             ColumnStats* out_clean) {
  if (!std::isfinite(cs.null_frac) || cs.null_frac < 0.0 ||
      cs.null_frac > 1.0) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog: invalid null_frac in ColumnStats");
  }
  if (cs.avg_width < 0 || cs.avg_width > kMaxColumnAvgWidthBytes) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog: out-of-range avg_width in ColumnStats");
  }

  ColumnStats clean_cs = cs;
  if (Status st =
          ValidateStatBoundaryValueShared(col, "min_val", &clean_cs.min_val);
      !st.ok()) {
    return st;
  }
  if (Status st =
          ValidateStatBoundaryValueShared(col, "max_val", &clean_cs.max_val);
      !st.ok()) {
    return st;
  }

  if (clean_cs.mcv.size() > kMaxMcvEntries) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: mcv size exceeds kMaxMcvEntries for column '" + col.name +
            "'");
  }

  const double non_null_budget = std::clamp(1.0 - clean_cs.null_frac, 0.0, 1.0);
  if (!clean_cs.mcv.empty() && non_null_budget <= 0.0) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: non-empty mcv with null_frac == 1.0 for column '" + col.name +
            "'");
  }

  std::unordered_set<std::string> seen_mcv_keys;
  seen_mcv_keys.reserve(clean_cs.mcv.size());
  std::vector<std::pair<McvEntry, std::string>> keyed_mcv;
  keyed_mcv.reserve(clean_cs.mcv.size());
  double mcv_freq_sum = 0.0;
  std::string enc_key;

  for (const McvEntry& entry : clean_cs.mcv) {
    if (Status st = ValidateStatNonNullValueTypeShared(col, "mcv", entry.value);
        !st.ok()) {
      return st;
    }
    if (!std::isfinite(entry.freq) || entry.freq <= 0.0 || entry.freq > 1.0) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Catalog: invalid mcv frequency for column '" +
                               col.name + "'");
    }

    enc_key.clear();
    KeyCodec::EncodeValueAsc(entry.value, &enc_key);
    if (!seen_mcv_keys.insert(enc_key).second) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Catalog: duplicate canonical mcv value for column '" +
                               col.name + "'");
    }
    mcv_freq_sum += entry.freq;
    keyed_mcv.emplace_back(entry, enc_key);
  }

  if (mcv_freq_sum > non_null_budget + 1e-6) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: mcv frequencies exceed non-null fraction for column '" +
            col.name + "'");
  }

  std::sort(keyed_mcv.begin(), keyed_mcv.end(),
            [](const auto& a, const auto& b) {
              if (a.first.freq != b.first.freq) {
                return a.first.freq > b.first.freq;
              }
              return a.second < b.second;
            });
  clean_cs.mcv.clear();
  clean_cs.mcv.reserve(keyed_mcv.size());
  for (auto& [entry, key] : keyed_mcv) {
    (void)key;
    clean_cs.mcv.push_back(std::move(entry));
  }

  if (mcv_freq_sum > non_null_budget && mcv_freq_sum > 0.0) {
    const double scale = non_null_budget / mcv_freq_sum;
    for (McvEntry& entry : clean_cs.mcv) {
      entry.freq *= scale;
    }
  }

  if (!clean_cs.histogram_bounds.empty()) {
    if (clean_cs.histogram_bounds.size() < 2 ||
        clean_cs.histogram_bounds.size() > kMaxHistogramBuckets + 1) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: invalid histogram_bounds size for column '" + col.name +
              "'");
    }

    std::string prev_key;
    for (size_t i = 0; i < clean_cs.histogram_bounds.size(); ++i) {
      if (Status st = ValidateStatNonNullValueTypeShared(
              col, "histogram_bounds", clean_cs.histogram_bounds[i]);
          !st.ok()) {
        return st;
      }
      enc_key.clear();
      KeyCodec::EncodeValueAsc(clean_cs.histogram_bounds[i], &enc_key);
      if (i > 0 && enc_key < prev_key) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: histogram_bounds not sorted in ascending canonical "
            "order for column '" +
                col.name + "'");
      }
      prev_key = enc_key;
    }
  }

  if (clean_cs.jsonb_stats.has_value()) {
    const JsonbColumnStats& js = *clean_cs.jsonb_stats;
    constexpr size_t kMaxJsonbTopEntries = 128;
    if (!std::isfinite(js.avg_keys_per_doc) || js.avg_keys_per_doc < 0.0 ||
        !std::isfinite(js.default_unseen_key_freq) ||
        js.default_unseen_key_freq < 0.0 || js.default_unseen_key_freq > 1.0 ||
        !std::isfinite(js.default_unseen_path_val_freq) ||
        js.default_unseen_path_val_freq < 0.0 ||
        js.default_unseen_path_val_freq > 1.0 ||
        js.top_keys.size() > kMaxJsonbTopEntries ||
        js.top_path_vals.size() > kMaxJsonbTopEntries) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: invalid jsonb_stats metadata for column '" + col.name +
              "'");
    }
    for (size_t i = 0; i < js.top_keys.size(); ++i) {
      if (!std::isfinite(js.top_keys[i].freq) || js.top_keys[i].freq < 0.0 ||
          js.top_keys[i].freq > 1.0 ||
          (i > 0 && js.top_keys[i].key <= js.top_keys[i - 1].key)) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: invalid or unsorted jsonb_stats.top_keys for column '" +
                col.name + "'");
      }
    }
    for (size_t i = 0; i < js.top_path_vals.size(); ++i) {
      if (!std::isfinite(js.top_path_vals[i].freq) ||
          js.top_path_vals[i].freq < 0.0 || js.top_path_vals[i].freq > 1.0 ||
          (i > 0 &&
           js.top_path_vals[i].path_hash <= js.top_path_vals[i - 1].path_hash)) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: invalid or unsorted jsonb_stats.top_path_vals for "
            "column '" +
                col.name + "'");
      }
    }
  }

  if (clean_cs.spatial_stats.has_value()) {
    const SpatialColumnStats& ss = *clean_cs.spatial_stats;
    auto valid_bbox = [](const BBox2D& b) noexcept {
      return std::isfinite(b.min_x) && std::isfinite(b.min_y) &&
             std::isfinite(b.max_x) && std::isfinite(b.max_y) &&
             b.min_x <= b.max_x && b.min_y <= b.max_y;
    };
    bool ok = (col.type.id == TypeId::GEOMETRY) &&
              (ss.uniform_srid == -1 || IsValidGeometrySrid(ss.uniform_srid));
    if (ok && ss.sampled_non_empty == 0u) {
      ok = (ss.grid_nx == 0u && ss.grid_ny == 0u && ss.cell_counts.empty() &&
            ss.avg_bbox_width == 0.0 && ss.avg_bbox_height == 0.0 &&
            ss.grid_extent == BBox2D{} && ss.observed_extent == BBox2D{});
    } else if (ok) {
      ok = valid_bbox(ss.grid_extent) && valid_bbox(ss.observed_extent) &&
           ss.grid_nx >= 1u && ss.grid_nx <= kMaxSpatialGridDim &&
           ss.grid_ny >= 1u && ss.grid_ny <= kMaxSpatialGridDim &&
           ss.cell_counts.size() ==
               static_cast<size_t>(ss.grid_nx) *
                   static_cast<size_t>(ss.grid_ny) &&
           std::isfinite(ss.avg_bbox_width) && ss.avg_bbox_width >= 0.0 &&
           std::isfinite(ss.avg_bbox_height) && ss.avg_bbox_height >= 0.0;
      if (ok) {
        for (float c : ss.cell_counts) {
          if (!std::isfinite(c) || c < 0.0f) {
            ok = false;
            break;
          }
        }
      }
    }
    if (!ok) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: invalid spatial_stats metadata for column '" + col.name +
              "'");
    }
  }

  *out_clean = std::move(clean_cs);
  return Status::Ok();
}

void WriteColumnStatsPb(const ColumnStats& cs, pb::ColumnStatsPb* cs_pb) {
  cs_pb->set_col_id(cs.col_id);
  cs_pb->set_null_frac(cs.null_frac);
  cs_pb->set_ndv(cs.ndv);
  if (cs.min_val.has_value() && !cs.min_val->IsNull()) {
    WriteStatValuePbShared(*cs.min_val, cs_pb->mutable_min_val());
  }
  if (cs.max_val.has_value() && !cs.max_val->IsNull()) {
    WriteStatValuePbShared(*cs.max_val, cs_pb->mutable_max_val());
  }
  for (const McvEntry& m : cs.mcv) {
    pb::McvEntryPb* m_pb = cs_pb->add_mcv();
    WriteStatValuePbShared(m.value, m_pb->mutable_value());
    m_pb->set_freq(m.freq);
  }
  for (const Value& b : cs.histogram_bounds) {
    WriteStatValuePbShared(b, cs_pb->add_histogram_bounds());
  }
  cs_pb->set_avg_width(cs.avg_width);
  if (cs.jsonb_stats.has_value()) {
    const JsonbColumnStats& js = *cs.jsonb_stats;
    pb::JsonbColumnStatsPb* j_pb = cs_pb->mutable_jsonb_stats();
    j_pb->set_sampled_docs(js.sampled_docs);
    j_pb->set_avg_keys_per_doc(js.avg_keys_per_doc);
    j_pb->set_default_unseen_key_freq(js.default_unseen_key_freq);
    j_pb->set_default_unseen_path_val_freq(js.default_unseen_path_val_freq);
    for (const JsonbKeyFreq& kf : js.top_keys) {
      pb::JsonbKeyFreqPb* kf_pb = j_pb->add_top_keys();
      kf_pb->set_key(kf.key);
      kf_pb->set_freq(kf.freq);
    }
    for (const JsonbPathValFreq& pf : js.top_path_vals) {
      pb::JsonbPathValFreqPb* pf_pb = j_pb->add_top_path_vals();
      pf_pb->set_path_hash(pf.path_hash);
      pf_pb->set_freq(pf.freq);
    }
  }
  if (cs.spatial_stats.has_value()) {
    const SpatialColumnStats& ss = *cs.spatial_stats;
    pb::SpatialColumnStatsPb* s_pb = cs_pb->mutable_spatial_stats();
    s_pb->set_sampled_non_empty(ss.sampled_non_empty);
    s_pb->set_sampled_empty(ss.sampled_empty);
    s_pb->set_extent_min_x(ss.grid_extent.min_x);
    s_pb->set_extent_min_y(ss.grid_extent.min_y);
    s_pb->set_extent_max_x(ss.grid_extent.max_x);
    s_pb->set_extent_max_y(ss.grid_extent.max_y);
    s_pb->set_observed_min_x(ss.observed_extent.min_x);
    s_pb->set_observed_min_y(ss.observed_extent.min_y);
    s_pb->set_observed_max_x(ss.observed_extent.max_x);
    s_pb->set_observed_max_y(ss.observed_extent.max_y);
    s_pb->set_grid_nx(ss.grid_nx);
    s_pb->set_grid_ny(ss.grid_ny);
    for (float c : ss.cell_counts) {
      s_pb->add_cell_counts(c);
    }
    s_pb->set_avg_bbox_width(ss.avg_bbox_width);
    s_pb->set_avg_bbox_height(ss.avg_bbox_height);
    s_pb->set_uniform_srid(ss.uniform_srid);
  }
}

Result<ColumnStats> ReadColumnStatsPb(const pb::ColumnStatsPb& cs_pb,
                                      const ColumnDef& col) {
  ColumnStats cs;
  cs.col_id = cs_pb.col_id();
  cs.null_frac = cs_pb.null_frac();
  cs.ndv = cs_pb.ndv();
  cs.avg_width = cs_pb.avg_width();

  if (cs_pb.has_min_val()) {
    auto v = ReadStatValuePbShared(cs_pb.min_val(), col, "min_val",
                                   /*allow_null=*/false);
    if (!v.ok()) {
      return v.status();
    }
    cs.min_val = std::move(v).value();
  }
  if (cs_pb.has_max_val()) {
    auto v = ReadStatValuePbShared(cs_pb.max_val(), col, "max_val",
                                   /*allow_null=*/false);
    if (!v.ok()) {
      return v.status();
    }
    cs.max_val = std::move(v).value();
  }

  cs.mcv.reserve(static_cast<size_t>(cs_pb.mcv_size()));
  for (const pb::McvEntryPb& m_pb : cs_pb.mcv()) {
    if (!m_pb.has_value()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Catalog: missing value in Protobuf MCV entry");
    }
    auto v = ReadStatValuePbShared(m_pb.value(), col, "mcv",
                                   /*allow_null=*/false);
    if (!v.ok()) {
      return v.status();
    }
    cs.mcv.push_back(McvEntry{std::move(v).value(), m_pb.freq()});
  }

  cs.histogram_bounds.reserve(
      static_cast<size_t>(cs_pb.histogram_bounds_size()));
  for (const pb::StatValuePb& b_pb : cs_pb.histogram_bounds()) {
    auto v = ReadStatValuePbShared(b_pb, col, "histogram_bounds",
                                   /*allow_null=*/false);
    if (!v.ok()) {
      return v.status();
    }
    cs.histogram_bounds.push_back(std::move(v).value());
  }

  if (cs_pb.has_jsonb_stats()) {
    const pb::JsonbColumnStatsPb& j_pb = cs_pb.jsonb_stats();
    JsonbColumnStats js;
    js.sampled_docs = j_pb.sampled_docs();
    js.avg_keys_per_doc = j_pb.avg_keys_per_doc();
    js.default_unseen_key_freq = j_pb.default_unseen_key_freq();
    js.default_unseen_path_val_freq = j_pb.default_unseen_path_val_freq();
    js.top_keys.reserve(static_cast<size_t>(j_pb.top_keys_size()));
    for (const pb::JsonbKeyFreqPb& kf : j_pb.top_keys()) {
      js.top_keys.push_back(JsonbKeyFreq{kf.key(), kf.freq()});
    }
    js.top_path_vals.reserve(static_cast<size_t>(j_pb.top_path_vals_size()));
    for (const pb::JsonbPathValFreqPb& pf : j_pb.top_path_vals()) {
      js.top_path_vals.push_back(JsonbPathValFreq{pf.path_hash(), pf.freq()});
    }
    cs.jsonb_stats = std::move(js);
  }

  if (cs_pb.has_spatial_stats()) {
    const pb::SpatialColumnStatsPb& s_pb = cs_pb.spatial_stats();
    constexpr int kMaxSpatialCells =
        static_cast<int>(kMaxSpatialGridDim * kMaxSpatialGridDim);
    // Reject oversized cell arrays before allocating to guard against corrupt
    // payloads triggering excessive memory allocation on startup.
    if (s_pb.cell_counts_size() > kMaxSpatialCells) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: spatial_stats cell_counts exceeds maximum for column '" +
              col.name + "'");
    }
    SpatialColumnStats ss;
    ss.sampled_non_empty = s_pb.sampled_non_empty();
    ss.sampled_empty = s_pb.sampled_empty();
    ss.grid_extent = BBox2D{s_pb.extent_min_x(), s_pb.extent_min_y(),
                            s_pb.extent_max_x(), s_pb.extent_max_y()};
    ss.observed_extent = BBox2D{s_pb.observed_min_x(), s_pb.observed_min_y(),
                                s_pb.observed_max_x(), s_pb.observed_max_y()};
    ss.grid_nx = s_pb.grid_nx();
    ss.grid_ny = s_pb.grid_ny();
    ss.cell_counts.assign(s_pb.cell_counts().begin(), s_pb.cell_counts().end());
    ss.avg_bbox_width = s_pb.avg_bbox_width();
    ss.avg_bbox_height = s_pb.avg_bbox_height();
    ss.uniform_srid = s_pb.uniform_srid();
    cs.spatial_stats = std::move(ss);
  }

  return cs;
}

}  // namespace

Status ValidateStatNonNullValueTypeShared(const ColumnDef& col,
                                          std::string_view field_name,
                                          const Value& val) {
  if (val.IsNull()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog: unexpected NULL value in '" +
                             std::string(field_name) + "' for column '" +
                             col.name + "'");
  }
  if (!(val.Type() == col.type)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog: " + std::string(field_name) +
                             " type mismatch for column '" + col.name + "'");
  }
  return Status::Ok();
}

Status ValidateStatBoundaryValueShared(const ColumnDef& col,
                                       std::string_view field_name,
                                       std::optional<Value>* val) {
  if (!val->has_value()) {
    return Status::Ok();
  }
  if ((*val)->IsNull()) {
    val->reset();
    return Status::Ok();
  }
  return ValidateStatNonNullValueTypeShared(col, field_name, **val);
}

Status ValidateAndNormalizeTableStats(const TableStats& stats,
                                      const TableCatalogEntry& table,
                                      TableStats* out_normalized) {
  TableStats normalized;
  normalized.table_id = stats.table_id;
  normalized.row_count = stats.row_count;
  normalized.column_stats.reserve(stats.column_stats.size());

  std::unordered_set<uint32_t> seen_col_ids;
  seen_col_ids.reserve(stats.column_stats.size());

  for (const ColumnStats& cs : stats.column_stats) {
    const ColumnDef* col = FindColumnById(table, cs.col_id);
    if (col == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Catalog: stats reference unknown col_id " +
                               std::to_string(cs.col_id) + " on table " +
                               std::to_string(table.table_id));
    }
    if (!seen_col_ids.insert(cs.col_id).second) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Catalog: duplicate col_id " +
                               std::to_string(cs.col_id) + " in TableStats");
    }

    ColumnStats clean_cs;
    if (Status st = ValidateAndNormalizeSingleColumnStats(cs, *col, &clean_cs);
        !st.ok()) {
      return st;
    }

    normalized.column_stats.push_back(std::move(clean_cs));
  }

  // Validate and normalize optional multi-column `extended_stats` payloads.
  std::unordered_map<uint32_t, const ExtendedStatDef*> live_ext_defs;
  live_ext_defs.reserve(table.extended_stats.size());
  for (const ExtendedStatDef& def : table.extended_stats) {
    live_ext_defs.emplace(def.stat_id, &def);
  }

  std::unordered_set<uint32_t> seen_ext_stat_ids;
  for (const ExtendedStatData& ext : stats.extended_stats) {
    const auto def_it = live_ext_defs.find(ext.stat_id);
    if (def_it == live_ext_defs.end() ||
        def_it->second->col_ids != ext.col_ids) {
      continue;
    }
    if (!seen_ext_stat_ids.insert(ext.stat_id).second) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Catalog: duplicate extended stat_id in TableStats");
    }

    const ExtendedStatDef& def = *def_it->second;
    std::unordered_set<uint32_t> allowed_cids(def.col_ids.begin(),
                                              def.col_ids.end());

    ExtendedStatData clean_ext;
    clean_ext.stat_id = ext.stat_id;
    clean_ext.col_ids = def.col_ids;

    for (const NdistinctEntry& nd : ext.ndistinct) {
      if (nd.col_ids.size() < 2 || nd.col_ids.size() > def.col_ids.size()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: invalid col_ids size in extended ndistinct entry");
      }
      for (size_t i = 0; i < nd.col_ids.size(); ++i) {
        if (!allowed_cids.contains(nd.col_ids[i]) ||
            (i > 0 && nd.col_ids[i] <= nd.col_ids[i - 1])) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: invalid or unsorted col_ids in extended ndistinct");
        }
      }
      NdistinctEntry clean_nd = nd;
      if (normalized.row_count > 0 && clean_nd.ndv > normalized.row_count) {
        clean_nd.ndv = normalized.row_count;
      }
      clean_ext.ndistinct.push_back(std::move(clean_nd));
    }

    if (ext.dependencies.size() > kMaxDependencyEntries) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: extended dependencies entry count exceeds limit");
    }
    for (const DependencyEntry& dep : ext.dependencies) {
      if (dep.det_col_ids.empty() ||
          dep.det_col_ids.size() > kMaxDependencyDeterminantCols ||
          !allowed_cids.contains(dep.dep_col_id)) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: invalid columns in extended dependency entry");
      }
      for (size_t i = 0; i < dep.det_col_ids.size(); ++i) {
        if (!allowed_cids.contains(dep.det_col_ids[i]) ||
            dep.det_col_ids[i] == dep.dep_col_id ||
            (i > 0 && dep.det_col_ids[i] <= dep.det_col_ids[i - 1])) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: invalid determinant in extended dependency entry");
        }
      }
      if (!std::isfinite(dep.degree) || dep.degree < 0.0 || dep.degree > 1.0) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: out-of-range degree in extended dependency entry");
      }
      clean_ext.dependencies.push_back(dep);
    }

    if (ext.mcv.size() > kMaxMultiColMcvEntries) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Catalog: extended MCV entry count exceeds limit");
    }
    double mcv_sum = 0.0;
    for (const MultiColMcvEntry& m : ext.mcv) {
      if (m.values.size() != def.col_ids.size()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Catalog: extended MCV tuple arity mismatch");
      }
      if (!std::isfinite(m.freq) || m.freq <= 0.0 || m.freq > 1.0 ||
          !std::isfinite(m.base_freq) || m.base_freq < 0.0 ||
          m.base_freq > 1.0) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: out-of-range frequency in extended MCV entry");
      }
      for (size_t i = 0; i < def.col_ids.size(); ++i) {
        if (m.values[i].IsNull()) {
          continue;
        }
        const ColumnDef* col = FindColumnById(table, def.col_ids[i]);
        if (col == nullptr) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: extended MCV references unknown col_id");
        }
        if (Status st = ValidateStatNonNullValueTypeShared(*col, "extended_mcv",
                                                           m.values[i]);
            !st.ok()) {
          return st;
        }
      }
      mcv_sum += m.freq;
      clean_ext.mcv.push_back(m);
    }
    if (mcv_sum > 1.0 && mcv_sum > 0.0) {
      const double scale = 1.0 / mcv_sum;
      for (MultiColMcvEntry& m : clean_ext.mcv) {
        m.freq *= scale;
      }
    }

    normalized.extended_stats.push_back(std::move(clean_ext));
  }

  // Validate and normalize optional per-index statistics (`index_stats`) for
  // expression and partial indexes. Silently skip orphaned entries whose index
  // was dropped since the last `ANALYZE`.
  std::unordered_map<uint32_t, const IndexCatalogEntry*> live_indexes;
  live_indexes.reserve(table.indexes.size());
  for (const IndexCatalogEntry& idx : table.indexes) {
    live_indexes.emplace(idx.index_id, &idx);
  }

  std::unordered_set<uint32_t> seen_idx_stat_ids;
  for (const IndexStats& is : stats.index_stats) {
    const auto idx_it = live_indexes.find(is.index_id);
    if (idx_it == live_indexes.end()) {
      continue;
    }
    if (!seen_idx_stat_ids.insert(is.index_id).second) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Catalog: duplicate index_id in TableStats");
    }
    if (!std::isfinite(is.indexed_frac) || is.indexed_frac < 0.0 ||
        is.indexed_frac > 1.0) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Catalog: invalid indexed_frac in IndexStats");
    }

    const IndexCatalogEntry& live_idx = *idx_it->second;
    IndexStats clean_is;
    clean_is.index_id = is.index_id;
    clean_is.indexed_row_count = is.indexed_row_count;
    clean_is.indexed_frac = is.indexed_frac;

    std::unordered_set<uint32_t> seen_key_pos;
    for (const ColumnStats& ecs : is.expr_key_stats) {
      const uint32_t key_pos = ecs.col_id;
      if (key_pos >= live_idx.key_columns.size() ||
          !live_idx.key_columns[key_pos].is_expression) {
        continue;
      }
      if (!seen_key_pos.insert(key_pos).second) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: duplicate expression key_pos in IndexStats");
      }

      ColumnDef synth_col(key_pos, live_idx.index_name,
                          live_idx.key_columns[key_pos].expr_type,
                          /*is_nullable=*/true);
      ColumnStats clean_ecs;
      if (Status st =
              ValidateAndNormalizeSingleColumnStats(ecs, synth_col, &clean_ecs);
          !st.ok()) {
        return st;
      }
      clean_is.expr_key_stats.push_back(std::move(clean_ecs));
    }

    normalized.index_stats.push_back(std::move(clean_is));
  }

  // Populate pre-encoded canonical summary keys and the O(1) column-id index
  // once so every downstream consumer reads immutable caches with zero work.
  normalized.BuildEncodedCaches();

  *out_normalized = std::move(normalized);
  return Status::Ok();
}

Result<std::string> SerializeTableStatsProto(const TableStats& stats) {
  pb::TableStatsPb doc;
  doc.set_table_id(stats.table_id);
  doc.set_row_count(stats.row_count);

  for (const ColumnStats& cs : stats.column_stats) {
    WriteColumnStatsPb(cs, doc.add_column_stats());
  }

  for (const ExtendedStatData& ext : stats.extended_stats) {
    pb::ExtendedStatDataPb* e_pb = doc.add_extended_stats();
    e_pb->set_stat_id(ext.stat_id);
    for (uint32_t cid : ext.col_ids) {
      e_pb->add_col_ids(cid);
    }
    for (const NdistinctEntry& nd : ext.ndistinct) {
      pb::NdistinctEntryPb* nd_pb = e_pb->add_ndistinct();
      for (uint32_t cid : nd.col_ids) {
        nd_pb->add_col_ids(cid);
      }
      nd_pb->set_ndv(nd.ndv);
    }
    for (const DependencyEntry& dep : ext.dependencies) {
      pb::DependencyEntryPb* dep_pb = e_pb->add_dependencies();
      for (uint32_t cid : dep.det_col_ids) {
        dep_pb->add_det_col_ids(cid);
      }
      dep_pb->set_dep_col_id(dep.dep_col_id);
      dep_pb->set_degree(dep.degree);
    }
    for (const MultiColMcvEntry& m : ext.mcv) {
      pb::MultiColMcvEntryPb* m_pb = e_pb->add_mcv();
      for (const Value& v : m.values) {
        WriteStatValuePbShared(v, m_pb->add_values());
      }
      m_pb->set_freq(m.freq);
      m_pb->set_base_freq(m.base_freq);
    }
  }

  for (const IndexStats& is : stats.index_stats) {
    pb::IndexStatsPb* is_pb = doc.add_index_stats();
    is_pb->set_index_id(is.index_id);
    is_pb->set_indexed_row_count(is.indexed_row_count);
    is_pb->set_indexed_frac(is.indexed_frac);
    for (const ColumnStats& ecs : is.expr_key_stats) {
      WriteColumnStatsPb(ecs, is_pb->add_expr_key_stats());
    }
  }

  return SerializeProtoStrict(doc, "TableStats");
}

Result<TableStats> DeserializeTableStatsProto(std::string_view raw_bytes,
                                              const TableCatalogEntry& table) {
  if (raw_bytes.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog: empty Protobuf stats payload for table_id " +
                             std::to_string(table.table_id));
  }

  pb::TableStatsPb doc;
  if (Status st = ParseProtoStrict(raw_bytes, "TableStats", &doc); !st.ok()) {
    return st;
  }

  if (doc.table_id() == 0 || doc.table_id() != table.table_id) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog: table_id mismatch in Protobuf TableStats");
  }

  TableStats raw_stats;
  raw_stats.table_id = doc.table_id();
  raw_stats.row_count = doc.row_count();
  raw_stats.column_stats.reserve(static_cast<size_t>(doc.column_stats_size()));

  for (const pb::ColumnStatsPb& cs_pb : doc.column_stats()) {
    const ColumnDef* col = FindColumnById(table, cs_pb.col_id());
    if (col == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Catalog: Protobuf stats reference unknown col_id " +
                               std::to_string(cs_pb.col_id()));
    }

    auto cs_res = ReadColumnStatsPb(cs_pb, *col);
    if (!cs_res.ok()) {
      return cs_res.status();
    }
    raw_stats.column_stats.push_back(std::move(cs_res).value());
  }

  raw_stats.extended_stats.reserve(
      static_cast<size_t>(doc.extended_stats_size()));
  for (const pb::ExtendedStatDataPb& e_pb : doc.extended_stats()) {
    ExtendedStatData ext;
    ext.stat_id = e_pb.stat_id();
    ext.col_ids.assign(e_pb.col_ids().begin(), e_pb.col_ids().end());

    ext.ndistinct.reserve(static_cast<size_t>(e_pb.ndistinct_size()));
    for (const pb::NdistinctEntryPb& nd_pb : e_pb.ndistinct()) {
      NdistinctEntry nd;
      nd.col_ids.assign(nd_pb.col_ids().begin(), nd_pb.col_ids().end());
      nd.ndv = nd_pb.ndv();
      ext.ndistinct.push_back(std::move(nd));
    }

    ext.dependencies.reserve(static_cast<size_t>(e_pb.dependencies_size()));
    for (const pb::DependencyEntryPb& dep_pb : e_pb.dependencies()) {
      DependencyEntry dep;
      dep.det_col_ids.assign(dep_pb.det_col_ids().begin(),
                             dep_pb.det_col_ids().end());
      dep.dep_col_id = dep_pb.dep_col_id();
      dep.degree = dep_pb.degree();
      ext.dependencies.push_back(std::move(dep));
    }

    ext.mcv.reserve(static_cast<size_t>(e_pb.mcv_size()));
    for (const pb::MultiColMcvEntryPb& m_pb : e_pb.mcv()) {
      if (static_cast<size_t>(m_pb.values_size()) != ext.col_ids.size()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: extended MCV tuple arity mismatch in Protobuf");
      }
      MultiColMcvEntry m;
      m.freq = m_pb.freq();
      m.base_freq = m_pb.base_freq();
      m.values.reserve(ext.col_ids.size());

      bool orphan_col = false;
      for (size_t i = 0; i < ext.col_ids.size(); ++i) {
        const ColumnDef* col = FindColumnById(table, ext.col_ids[i]);
        if (col == nullptr) {
          orphan_col = true;
          break;
        }
        auto v = ReadStatValuePbShared(m_pb.values(static_cast<int>(i)), *col,
                                       "extended_mcv", /*allow_null=*/true);
        if (!v.ok()) {
          return v.status();
        }
        m.values.push_back(std::move(v).value());
      }
      if (orphan_col) {
        ext.mcv.clear();
        break;
      }
      ext.mcv.push_back(std::move(m));
    }

    raw_stats.extended_stats.push_back(std::move(ext));
  }

  raw_stats.index_stats.reserve(static_cast<size_t>(doc.index_stats_size()));
  for (const pb::IndexStatsPb& is_pb : doc.index_stats()) {
    const IndexCatalogEntry* live_idx = nullptr;
    for (const IndexCatalogEntry& idx : table.indexes) {
      if (idx.index_id == is_pb.index_id()) {
        live_idx = &idx;
        break;
      }
    }
    if (live_idx == nullptr) {
      continue;
    }

    IndexStats is;
    is.index_id = is_pb.index_id();
    is.indexed_row_count = is_pb.indexed_row_count();
    is.indexed_frac = is_pb.indexed_frac();
    is.expr_key_stats.reserve(
        static_cast<size_t>(is_pb.expr_key_stats_size()));

    for (const pb::ColumnStatsPb& cs_pb : is_pb.expr_key_stats()) {
      const uint32_t key_pos = cs_pb.col_id();
      if (key_pos >= live_idx->key_columns.size() ||
          !live_idx->key_columns[key_pos].is_expression) {
        continue;
      }

      ColumnDef synth_col(key_pos, live_idx->index_name,
                          live_idx->key_columns[key_pos].expr_type,
                          /*is_nullable=*/true);
      auto cs_res = ReadColumnStatsPb(cs_pb, synth_col);
      if (!cs_res.ok()) {
        return cs_res.status();
      }
      is.expr_key_stats.push_back(std::move(cs_res).value());
    }

    raw_stats.index_stats.push_back(std::move(is));
  }

  TableStats normalized;
  if (Status st = ValidateAndNormalizeTableStats(raw_stats, table, &normalized);
      !st.ok()) {
    return st;
  }
  return normalized;
}

}  // namespace rocksql::catalog_detail
