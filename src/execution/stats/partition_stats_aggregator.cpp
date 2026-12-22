// =============================================================================
// execution/stats/partition_stats_aggregator.cpp — Partition Parent Stats Merge
// =============================================================================
//
// Implements `AggregatePartitionParentStats()`, synthesizing persistent
// parent-level `TableStats` / `ColumnStats` from attached concrete child
// partitions:
//   - Resolves each child's column statistics by column ordinal (`child.columns
//     [ordinal].col_id`) rather than assuming matching `col_id`s across
//     schema-evolved `ATTACH PARTITION` children.
//   - Skips unanalyzed (`stats == nullptr`) and empty (`row_count == 0`)
//     children when merging `min_val`, `max_val`, `null_frac`, `avg_width`,
//     MCVs, and histograms (preventing `Value::Null()` poisoning or division
//     by zero; when `total_rows == 0`, emits clean zero-row column stats).
//   - Computes exact disjoint NDV sum for single-column `RANGE`/`LIST`
//     partition keys, and a conservative independence-blended union estimate
//     for multi-column, `HASH`, and non-key columns.
//   - Merges child top-K MCVs weighted by `child.row_count / total_rows` and
//     merges child equi-depth histogram boundaries into a global equi-depth
//     histogram (`<= kMaxHistogramBuckets` buckets).
//   - Publishes the aggregated `TableStats` via `Catalog::UpdateTableStats()`,
//     bumping the parent's `stats_version` for `PlanCache` invalidation and
//     populating `pg_stats`.
// =============================================================================

#include "execution/stats/stats_analyzer.hpp"

#include <ankerl/unordered_dense.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/partition_directory.hpp"
#include "common/base/hash_utils.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/types/value_compare.hpp"
#include "storage/key_codec.hpp"

namespace rocksql {
namespace {

// Fallback per-type average width in bytes when a column has zero non-NULL
// rows across all analyzed children.
[[nodiscard]] int32_t FallbackAvgWidthBytes(LogicalType type) noexcept {
  switch (type.id) {
    case TypeId::BOOLEAN:
      return 1;
    case TypeId::INT4:
    case TypeId::DATE:
      return 4;
    case TypeId::INT8:
    case TypeId::FLOAT8:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
      return 8;
    case TypeId::INTERVAL:
    case TypeId::UUID:
    case TypeId::NUMERIC:
      return 16;
    case TypeId::TEXT:
    case TypeId::BYTEA:
    case TypeId::JSONB:
    case TypeId::JSONPATH:
    case TypeId::ARRAY:
    case TypeId::STRUCT:
    case TypeId::VECTOR:
    case TypeId::GEOMETRY:
      return 32;
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return 8;
  }
  return 8;
}

struct ChildStatsView {
  std::shared_ptr<const TableCatalogEntry> table;
  std::shared_ptr<const TableStats> stats;
};

struct WeightedMcvAccum {
  Value val;
  double weighted_freq = 0.0;
};

struct WeightedHistPoint {
  std::string enc_key;
  Value val;
  double weight = 0.0;
};

}  // namespace

Result<TableStats> AggregatePartitionParentStats(
    Catalog& catalog, const TableCatalogEntry& parent, bool force_bump_version,
    Transaction* caller_txn) {
  if (!parent.IsPartitionedParent()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "AggregatePartitionParentStats called on non-partitioned table");
  }

  const size_t total_cols = parent.columns.size();
  const size_t user_col_count = (parent.has_hidden_rowid && total_cols > 0)
                                    ? (total_cols - 1)
                                    : total_cols;

  std::shared_ptr<const PartitionDirectory> dir =
      catalog.GetPartitionDirectory(parent.table_id, caller_txn);

  std::vector<ChildStatsView> active_children;
  uint64_t total_rows = 0;

  if (dir != nullptr) {
    const auto& child_ids = dir->all_child_ids();
    active_children.reserve(child_ids.size());
    for (uint32_t cid : child_ids) {
      auto tbl_res = catalog.GetTableById(cid, CatalogReadContext{caller_txn});
      if (!tbl_res.ok() || tbl_res.value() == nullptr) {
        continue;
      }
      auto cstats = catalog.GetTableStats(cid, caller_txn);
      if (cstats == nullptr || cstats->row_count == 0) {
        continue;
      }
      total_rows += cstats->row_count;
      active_children.push_back(
          ChildStatsView{std::move(tbl_res).value(), std::move(cstats)});
    }
  }

  // Identify single-column `RANGE` / `LIST` partition key ordinal whose child
  // domains are strictly disjoint (permitting exact additive NDV summation).
  std::optional<size_t> disjoint_key_ordinal;
  if (parent.partition_spec.has_value() &&
      (parent.partition_spec->strategy == PartitionStrategy::RANGE ||
       parent.partition_spec->strategy == PartitionStrategy::LIST) &&
      parent.partition_spec->key_col_ids.size() == 1u) {
    if (auto kidx =
            parent.FindColumnIndexById(parent.partition_spec->key_col_ids[0]);
        kidx.has_value()) {
      disjoint_key_ordinal = *kidx;
    }
  }

  TableStats parent_stats;
  parent_stats.table_id = parent.table_id;
  parent_stats.row_count = total_rows;
  parent_stats.column_stats.reserve(user_col_count);

  for (size_t ord = 0; ord < user_col_count; ++ord) {
    const ColumnDef& pcol = parent.columns[ord];
    ColumnStats cs;
    cs.col_id = pcol.col_id;

    if (total_rows == 0u || active_children.empty()) {
      cs.null_frac = 0.0;
      cs.ndv = 0u;
      cs.avg_width = FallbackAvgWidthBytes(pcol.type);
      parent_stats.column_stats.push_back(std::move(cs));
      continue;
    }

    uint64_t covered_rows = 0u;
    double weighted_null_rows = 0.0;
    double weighted_width_sum = 0.0;
    double non_null_weight_sum = 0.0;
    uint64_t sum_ndv = 0u;
    uint64_t max_ndv = 0u;

    ankerl::unordered_dense::map<std::string, WeightedMcvAccum,
                                 TransparentStringHash, std::equal_to<>>
        mcv_accum;
    std::vector<WeightedHistPoint> hist_points;

    for (const ChildStatsView& cv : active_children) {
      if (ord >= cv.table->columns.size()) {
        continue;
      }
      const uint32_t child_col_id = cv.table->columns[ord].col_id;
      const ColumnStats* ccs = cv.stats->FindColumnStats(child_col_id);
      if (ccs == nullptr) {
        continue;
      }

      const uint64_t crows = cv.stats->row_count;
      const double w_rows = static_cast<double>(crows);
      const double c_null_frac = std::clamp(ccs->null_frac, 0.0, 1.0);
      const double c_non_null_rows = w_rows * (1.0 - c_null_frac);

      covered_rows += crows;
      weighted_null_rows += w_rows * c_null_frac;
      if (ccs->avg_width > 0 && c_non_null_rows > 0.0) {
        weighted_width_sum +=
            c_non_null_rows * static_cast<double>(ccs->avg_width);
        non_null_weight_sum += c_non_null_rows;
      }

      sum_ndv += ccs->ndv;
      max_ndv = std::max(max_ndv, ccs->ndv);

      if (ccs->min_val.has_value() && !ccs->min_val->IsNull()) {
        if (!cs.min_val.has_value() ||
            CompareNonNullPgValues(*ccs->min_val, *cs.min_val) < 0) {
          cs.min_val = *ccs->min_val;
        }
      }
      if (ccs->max_val.has_value() && !ccs->max_val->IsNull()) {
        if (!cs.max_val.has_value() ||
            CompareNonNullPgValues(*ccs->max_val, *cs.max_val) > 0) {
          cs.max_val = *ccs->max_val;
        }
      }

      // Accumulate weighted child MCV frequencies (normalized later by
      // `covered_rows`).
      double child_mcv_mass = 0.0;
      for (size_t m = 0; m < ccs->mcv.size(); ++m) {
        const McvEntry& entry = ccs->mcv[m];
        if (entry.value.IsNull() || entry.freq <= 0.0) {
          continue;
        }
        child_mcv_mass += entry.freq;
        std::string enc;
        if (m < ccs->encoded_mcv_keys.size() &&
            !ccs->encoded_mcv_keys[m].empty()) {
          enc = ccs->encoded_mcv_keys[m];
        } else {
          KeyCodec::EncodeValueAsc(entry.value, &enc);
        }
        auto [it, inserted] = mcv_accum.try_emplace(
            std::move(enc), WeightedMcvAccum{entry.value, 0.0});
        it->second.weighted_freq += w_rows * entry.freq;
      }

      // Collect weighted child histogram boundaries for equi-depth global
      // histogram merging.
      if (ccs->histogram_bounds.size() >= 2u) {
        const double hist_mass =
            std::max(0.0, c_non_null_rows - (w_rows * child_mcv_mass));
        const double per_bound_weight =
            (hist_mass > 0.0)
                ? (hist_mass /
                   static_cast<double>(ccs->histogram_bounds.size()))
                : (c_non_null_rows /
                   static_cast<double>(ccs->histogram_bounds.size()));
        for (size_t h = 0; h < ccs->histogram_bounds.size(); ++h) {
          const Value& hb = ccs->histogram_bounds[h];
          if (hb.IsNull()) {
            continue;
          }
          std::string enc;
          if (h < ccs->encoded_histogram_bounds.size() &&
              !ccs->encoded_histogram_bounds[h].empty()) {
            enc = ccs->encoded_histogram_bounds[h];
          } else {
            KeyCodec::EncodeValueAsc(hb, &enc);
          }
          hist_points.push_back(
              WeightedHistPoint{std::move(enc), hb, per_bound_weight});
        }
      }
    }

    if (covered_rows == 0u) {
      cs.null_frac = 0.0;
      cs.ndv = 0u;
      cs.avg_width = FallbackAvgWidthBytes(pcol.type);
      parent_stats.column_stats.push_back(std::move(cs));
      continue;
    }

    const double denom = static_cast<double>(covered_rows);
    cs.null_frac = std::clamp(weighted_null_rows / denom, 0.0, 1.0);
    const uint64_t est_non_null = static_cast<uint64_t>(
        std::llround(denom * std::clamp(1.0 - cs.null_frac, 0.0, 1.0)));

    if (non_null_weight_sum > 0.0) {
      cs.avg_width = static_cast<int32_t>(std::clamp<int64_t>(
          std::llround(weighted_width_sum / non_null_weight_sum), 1,
          1LL << 20));
    } else {
      cs.avg_width = FallbackAvgWidthBytes(pcol.type);
    }

    // NDV aggregation:
    //   - Disjoint single-column `RANGE` / `LIST` partition key: exact sum
    //     clamped to `est_non_null`.
    //   - Non-key / multi-column / `HASH` columns: conservative union blend
    //     bounded by `[max_ndv, min(sum_ndv, est_non_null)]`.
    if (est_non_null == 0u) {
      cs.ndv = 0u;
    } else if (disjoint_key_ordinal.has_value() &&
               *disjoint_key_ordinal == ord) {
      cs.ndv = std::min(sum_ndv, est_non_null);
    } else {
      const uint64_t cap = std::min(sum_ndv, est_non_null);
      const uint64_t blended =
          max_ndv + static_cast<uint64_t>(std::llround(
                        0.5 * static_cast<double>(sum_ndv - max_ndv)));
      cs.ndv = std::clamp(blended, std::min(max_ndv, est_non_null), cap);
    }

    // Finalize merged top-K MCVs sorted by descending frequency, tie-broken by
    // canonical ascending encoded key.
    if (!mcv_accum.empty()) {
      struct RankedMcv {
        std::string enc;
        Value val;
        double freq = 0.0;
      };
      std::vector<RankedMcv> ranked;
      ranked.reserve(mcv_accum.size());
      for (auto& [enc, acc] : mcv_accum) {
        const double freq = acc.weighted_freq / denom;
        if (freq > 0.0) {
          ranked.push_back(RankedMcv{enc, std::move(acc.val), freq});
        }
      }
      std::sort(ranked.begin(), ranked.end(),
                [](const RankedMcv& a, const RankedMcv& b) {
                  if (a.freq != b.freq) {
                    return a.freq > b.freq;
                  }
                  return a.enc < b.enc;
                });
      if (ranked.size() > kMaxMcvEntries) {
        ranked.resize(kMaxMcvEntries);
      }
      cs.mcv.reserve(ranked.size());
      for (RankedMcv& r : ranked) {
        cs.mcv.push_back(McvEntry{std::move(r.val), r.freq});
      }
    }

    // Finalize merged equi-depth global histogram over weighted child bounds
    // (`<= kMaxHistogramBuckets` buckets).
    if (hist_points.size() >= 2u) {
      std::sort(hist_points.begin(), hist_points.end(),
                [](const WeightedHistPoint& a, const WeightedHistPoint& b) {
                  return a.enc_key < b.enc_key;
                });
      // Deduplicate identical boundary values by summing their weights.
      std::vector<WeightedHistPoint> merged_pts;
      merged_pts.reserve(hist_points.size());
      for (WeightedHistPoint& pt : hist_points) {
        if (!merged_pts.empty() && merged_pts.back().enc_key == pt.enc_key) {
          merged_pts.back().weight += pt.weight;
        } else {
          merged_pts.push_back(std::move(pt));
        }
      }

      if (merged_pts.size() >= 2u) {
        const size_t num_buckets =
            std::min<size_t>(kMaxHistogramBuckets, merged_pts.size() - 1u);
        double total_weight = 0.0;
        for (const WeightedHistPoint& pt : merged_pts) {
          total_weight += std::max(0.0, pt.weight);
        }

        cs.histogram_bounds.reserve(num_buckets + 1u);
        if (total_weight <= 0.0 || merged_pts.size() <= num_buckets + 1u) {
          for (const WeightedHistPoint& pt : merged_pts) {
            cs.histogram_bounds.push_back(pt.val);
          }
        } else {
          cs.histogram_bounds.push_back(merged_pts.front().val);
          double cum = 0.0;
          size_t idx = 0;
          for (size_t b = 1; b < num_buckets; ++b) {
            const double target =
                total_weight *
                (static_cast<double>(b) / static_cast<double>(num_buckets));
            while (idx + 1u < merged_pts.size() &&
                   cum + std::max(0.0, merged_pts[idx].weight) < target) {
              cum += std::max(0.0, merged_pts[idx].weight);
              ++idx;
            }
            const Value& cand = merged_pts[idx].val;
            if (CompareNonNullPgValues(cand, cs.histogram_bounds.back()) > 0) {
              cs.histogram_bounds.push_back(cand);
            }
          }
          if (CompareNonNullPgValues(merged_pts.back().val,
                                     cs.histogram_bounds.back()) > 0) {
            cs.histogram_bounds.push_back(merged_pts.back().val);
          }
          if (cs.histogram_bounds.size() < 2u) {
            cs.histogram_bounds.clear();
          }
        }
      }
    }

    parent_stats.column_stats.push_back(std::move(cs));
  }

  parent_stats.BuildEncodedCaches();

  if (Status st = catalog.UpdateTableStats(parent_stats,
                                           /*observed_mod_count=*/0u,
                                           force_bump_version, caller_txn,
                                           /*analyzed_read_ts=*/0u);
      !st.ok()) {
    return st;
  }

  return parent_stats;
}

}  // namespace rocksql
