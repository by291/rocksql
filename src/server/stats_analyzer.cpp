// =============================================================================
// server/stats_analyzer.cpp — Reservoir Sampling, MCV & Equi-Depth Histograms
// =============================================================================
//
// Implements `AnalyzeSingleTable`:
//   - Exact full-scan `row_count`, `null_frac`, `ndv` (capped at 65,536 exact
//     distinct keys with linear density extrapolation above the cap), and
//     canonical `min_val` / `max_val`.
//   - Deterministic per-column Vitter Algorithm R reservoir sampling
//     (`kAnalyzeSampleRows = 30,000`) excluding oversized varlen payloads
//     (`> kMaxStatStringBytes`) so `cf_meta["stats:<table_id>"]` stays compact.
//   - PostgreSQL-style MCV qualification + remaining-sample equi-depth
//     histogram construction in canonical `KeyCodec::EncodeValueAsc` order.
// =============================================================================

#include "server/stats_analyzer.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "common/value.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn_iterator.hpp"

namespace rocksql {
namespace {

// Cap exact per-column distinct-key tracking at 65,536 encoded keys so
// `ANALYZE` keeps bounded memory on high-cardinality columns while remaining
// exact up to 65,536 distinct values and extrapolating linearly above that.
constexpr uint64_t kMaxExactNdvSamples = 65536;

// Periodic cancellation & shutdown poll interval during the MVCC table scan.
constexpr uint64_t kAnalyzeCancelCheckStride = 1024;

// PostgreSQL-style skew multiplier: in general high-cardinality columns, a
// value qualifies as an MCV only when it appears at least twice AND more than
// 1.25x the average per-distinct-value frequency in the reservoir sample.
constexpr double kMcvSkewMultiplier = 1.25;

// Returns true iff `val` is eligible to be copied into the reservoir sample
// for MCV / histogram summaries (excludes oversized varlen blobs so `cf_meta`
// JSON remains compact even on tables with multi-megabyte TEXT/BYTEA columns).
bool IsEligibleForValueSummary(const Value& val) noexcept {
  switch (val.Type().id) {
    case TypeId::TEXT:
      return val.GetText().size() <= kMaxStatStringBytes;
    case TypeId::BYTEA:
      return val.GetBytea().size() <= kMaxStatStringBytes;
    case TypeId::JSONB:
      return val.GetJsonb().size() <= kMaxStatStringBytes;
    case TypeId::ARRAY:
    case TypeId::STRUCT:
      return false;
    default:
      return true;
  }
}

struct ColumnStatsAccumulator {
  uint64_t null_count = 0;
  uint64_t non_null_count = 0;

  std::unordered_set<std::string> distinct_keys;
  bool distinct_capped = false;
  uint64_t non_null_at_cap = 0;

  bool has_min_max = false;
  std::string min_key;
  std::string max_key;
  std::optional<Value> min_val;
  std::optional<Value> max_val;

  // Deterministic Vitter Algorithm R reservoir sample over eligible non-NULL
  // values (`<= kAnalyzeSampleRows`).
  uint64_t summary_seen = 0;
  std::vector<Value> sample;
};

struct GroupedSampleEntry {
  std::string enc_key;
  Value value;
  uint64_t count = 0;
};

// Builds `cs->mcv` and `cs->histogram_bounds` from one column's reservoir
// sample, using canonical `KeyCodec::EncodeValueAsc` ordering throughout.
void BuildMcvAndHistogram(const std::vector<Value>& sample, double non_null_frac,
                          uint64_t estimated_ndv, ColumnStats* cs) {
  const size_t sample_size = sample.size();
  if (sample_size == 0 || non_null_frac <= 0.0) {
    return;
  }

  // 1. Aggregate sample frequencies keyed by canonical MemComparable bytes
  //    (canonicalizes FLOAT8 -0.0 == +0.0, NaN == NaN, NUMERIC, INTERVAL, etc.).
  std::unordered_map<std::string, size_t> key_to_idx;
  key_to_idx.reserve(std::min<size_t>(sample_size, 4096));

  std::vector<GroupedSampleEntry> grouped;
  std::string enc_key;

  for (const Value& val : sample) {
    enc_key.clear();
    KeyCodec::EncodeValueAsc(val, &enc_key);

    auto [it, inserted] = key_to_idx.emplace(enc_key, grouped.size());
    if (inserted) {
      grouped.push_back(GroupedSampleEntry{enc_key, val, 1});
    } else {
      ++grouped[it->second].count;
    }
  }

  const size_t distinct_in_sample = grouped.size();
  const double sample_d = static_cast<double>(sample_size);

  // Check whether every sampled key occurred only once (e.g., unique PK column
  // or all-distinct sample). In that case, no value is "most common", so skip
  // MCV emission and build a pure equi-depth histogram instead.
  bool any_duplicate = false;
  for (const GroupedSampleEntry& entry : grouped) {
    if (entry.count >= 2) {
      any_duplicate = true;
      break;
    }
  }

  // 2. Case A — Low-cardinality discrete column with repeated values where all
  //    distinct values fit inside `kMaxMcvEntries`: capture the exact discrete
  //    distribution in `mcv` and omit `histogram_bounds` (zero approximation).
  if (any_duplicate && estimated_ndv <= kMaxMcvEntries &&
      distinct_in_sample <= kMaxMcvEntries) {
    std::sort(grouped.begin(), grouped.end(),
              [](const GroupedSampleEntry& a, const GroupedSampleEntry& b) {
                if (a.count != b.count) {
                  return a.count > b.count;
                }
                return a.enc_key < b.enc_key;
              });

    cs->mcv.reserve(grouped.size());
    double freq_sum = 0.0;
    for (const GroupedSampleEntry& entry : grouped) {
      const double freq =
          (static_cast<double>(entry.count) / sample_d) * non_null_frac;
      if (freq > 0.0) {
        cs->mcv.push_back(McvEntry{entry.value, freq});
        freq_sum += freq;
      }
    }

    if (freq_sum > non_null_frac && freq_sum > 0.0) {
      const double scale = non_null_frac / freq_sum;
      for (McvEntry& m : cs->mcv) {
        m.freq *= scale;
      }
    }
    return;
  }

  // 3. Case B — General skewed / high-cardinality column:
  //    Select values that occur >= 2 times AND exceed `1.25 * avg_count` as
  //    MCVs (up to `kMaxMcvEntries`), then build an equi-depth histogram over
  //    all remaining non-MCV sample values.
  const double avg_count =
      sample_d / static_cast<double>(std::max<size_t>(1, distinct_in_sample));

  std::vector<size_t> mcv_indices;
  if (any_duplicate) {
    for (size_t i = 0; i < grouped.size(); ++i) {
      if (grouped[i].count >= 2 &&
          static_cast<double>(grouped[i].count) >
              kMcvSkewMultiplier * avg_count) {
        mcv_indices.push_back(i);
      }
    }

    std::sort(mcv_indices.begin(), mcv_indices.end(),
              [&](size_t lhs, size_t rhs) {
                if (grouped[lhs].count != grouped[rhs].count) {
                  return grouped[lhs].count > grouped[rhs].count;
                }
                return grouped[lhs].enc_key < grouped[rhs].enc_key;
              });

    if (mcv_indices.size() > kMaxMcvEntries) {
      mcv_indices.resize(kMaxMcvEntries);
    }
  }

  std::vector<uint8_t> is_mcv(grouped.size(), 0);
  double mcv_freq_sum = 0.0;
  cs->mcv.reserve(mcv_indices.size());
  for (size_t idx : mcv_indices) {
    is_mcv[idx] = 1;
    const double freq =
        (static_cast<double>(grouped[idx].count) / sample_d) * non_null_frac;
    if (freq > 0.0) {
      cs->mcv.push_back(McvEntry{grouped[idx].value, freq});
      mcv_freq_sum += freq;
    }
  }

  if (mcv_freq_sum > non_null_frac && mcv_freq_sum > 0.0) {
    const double scale = non_null_frac / mcv_freq_sum;
    for (McvEntry& m : cs->mcv) {
      m.freq *= scale;
    }
  }

  // 4. Collect remaining non-MCV entries, sort by canonical ascending byte order,
  //    and emit `B + 1` equi-depth quantile boundaries (`B <= kMaxHistogramBuckets`).
  std::vector<size_t> non_mcv_indices;
  non_mcv_indices.reserve(grouped.size() - mcv_indices.size());
  uint64_t total_non_mcv_rows = 0;

  for (size_t i = 0; i < grouped.size(); ++i) {
    if (is_mcv[i] == 0) {
      non_mcv_indices.push_back(i);
      total_non_mcv_rows += grouped[i].count;
    }
  }

  const size_t distinct_rem = non_mcv_indices.size();
  if (total_non_mcv_rows < 2 || distinct_rem < 2) {
    return;
  }

  std::sort(non_mcv_indices.begin(), non_mcv_indices.end(),
            [&](size_t lhs, size_t rhs) {
              return grouped[lhs].enc_key < grouped[rhs].enc_key;
            });

  const size_t bucket_count = std::min<size_t>(
      {kMaxHistogramBuckets, distinct_rem,
       static_cast<size_t>(total_non_mcv_rows - 1)});

  // Walk cumulative counts across sorted non-MCV entries in O(distinct_rem)
  // without materializing a flat repeated array of `Value` copies.
  cs->histogram_bounds.reserve(bucket_count + 1);
  size_t cur_group = 0;
  uint64_t cum_count = grouped[non_mcv_indices[0]].count;

  for (size_t b = 0; b <= bucket_count; ++b) {
    // Target 0-based rank in `[0, total_non_mcv_rows - 1]`.
    const uint64_t target_rank =
        (static_cast<uint64_t>(b) * (total_non_mcv_rows - 1)) /
        static_cast<uint64_t>(bucket_count);

    while (cur_group + 1 < non_mcv_indices.size() && cum_count <= target_rank) {
      ++cur_group;
      cum_count += grouped[non_mcv_indices[cur_group]].count;
    }

    cs->histogram_bounds.push_back(grouped[non_mcv_indices[cur_group]].value);
  }
}

}  // namespace

Result<TableStats> AnalyzeSingleTable(const Transaction& txn,
                                      const TableCatalogEntry& table,
                                      const ExecContext* exec_ctx,
                                      const std::atomic<bool>* stop_flag) {
  if (Status st = Catalog::CheckTableSnapshotCompatible(table, txn); !st.ok()) {
    return st;
  }

  const size_t total_cols = table.columns.size();
  const size_t user_col_count =
      (table.has_hidden_rowid && total_cols > 0) ? (total_cols - 1)
                                                 : total_cols;

  std::vector<LogicalType> full_schema;
  full_schema.reserve(total_cols);
  for (const ColumnDef& col : table.columns) {
    full_schema.push_back(col.type);
  }

  std::vector<uint32_t> projected_cols;
  projected_cols.reserve(user_col_count);
  for (size_t i = 0; i < user_col_count; ++i) {
    projected_cols.push_back(static_cast<uint32_t>(i));
  }

  const std::string table_prefix = KeyCodec::EncodeTablePrefix(table.table_id);
  std::unique_ptr<TxnIterator> iter = txn.ScanPrefix(table_prefix);
  if (!iter) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "AnalyzeSingleTable failed to open MVCC prefix iterator");
  }

  std::vector<ColumnStatsAccumulator> accs(user_col_count);
  uint64_t row_count = 0;
  std::string encoded_key;

  // Deterministic PRNG seeded by `table_id` so repeated `ANALYZE` runs over
  // identical snapshots produce reproducible MCV / histogram boundaries.
  std::mt19937_64 rng(0x9e3779b97f4a7c15ULL ^
                      static_cast<uint64_t>(table.table_id));

  for (; iter->Valid(); iter->Next()) {
    if ((row_count % kAnalyzeCancelCheckStride) == 0) {
      if (stop_flag != nullptr && stop_flag->load(std::memory_order_relaxed)) {
        return Status::Error(SqlState::QUERY_CANCELED,
                             "auto-analyze canceled during shutdown");
      }
      if (exec_ctx != nullptr) {
        if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
          return st;
        }
      }
    }

    auto decoded =
        RowCodec::DecodeRow(iter->Value(), full_schema, projected_cols);
    if (!decoded.ok()) {
      return decoded.status();
    }

    ++row_count;
    const std::vector<Value>& row_vals = decoded.value();

    for (size_t c = 0; c < user_col_count; ++c) {
      const Value& val = row_vals[c];
      ColumnStatsAccumulator& acc = accs[c];
      if (val.IsNull()) {
        ++acc.null_count;
        continue;
      }

      ++acc.non_null_count;
      encoded_key.clear();
      KeyCodec::EncodeValueAsc(val, &encoded_key);

      if (!acc.has_min_max) {
        acc.min_key = encoded_key;
        acc.max_key = encoded_key;
        acc.min_val = val;
        acc.max_val = val;
        acc.has_min_max = true;
      } else {
        if (encoded_key < acc.min_key) {
          acc.min_key = encoded_key;
          acc.min_val = val;
        }
        if (encoded_key > acc.max_key) {
          acc.max_key = encoded_key;
          acc.max_val = val;
        }
      }

      if (!acc.distinct_capped) {
        acc.distinct_keys.insert(encoded_key);
        if (acc.distinct_keys.size() >= kMaxExactNdvSamples) {
          acc.distinct_capped = true;
          acc.non_null_at_cap = acc.non_null_count;
        }
      }

      // Feed eligible non-NULL values into Vitter's Algorithm R reservoir.
      if (IsEligibleForValueSummary(val)) {
        ++acc.summary_seen;
        if (acc.sample.size() < kAnalyzeSampleRows) {
          acc.sample.push_back(val);
        } else {
          std::uniform_int_distribution<uint64_t> dist(0, acc.summary_seen - 1);
          const uint64_t slot = dist(rng);
          if (slot < kAnalyzeSampleRows) {
            acc.sample[static_cast<size_t>(slot)] = val;
          }
        }
      }
    }
  }
  if (!iter->status().ok()) {
    return iter->status();
  }

  TableStats stats;
  stats.table_id = table.table_id;
  stats.row_count = row_count;
  stats.column_stats.reserve(user_col_count);

  for (size_t c = 0; c < user_col_count; ++c) {
    ColumnStatsAccumulator& acc = accs[c];
    ColumnStats cs;
    cs.col_id = table.columns[c].col_id;
    cs.null_frac = (row_count == 0)
                       ? 0.0
                       : static_cast<double>(acc.null_count) /
                             static_cast<double>(row_count);

    if (!acc.distinct_capped) {
      cs.ndv = static_cast<uint64_t>(acc.distinct_keys.size());
    } else {
      // Scale observed distinct density linearly across all non-NULL values,
      // clamped cleanly to [kMaxExactNdvSamples, non_null_count].
      const double scaled =
          static_cast<double>(kMaxExactNdvSamples) *
          (static_cast<double>(acc.non_null_count) /
           static_cast<double>(acc.non_null_at_cap));
      const uint64_t est =
          (scaled >= static_cast<double>(acc.non_null_count))
              ? acc.non_null_count
              : static_cast<uint64_t>(std::llround(scaled));
      cs.ndv = std::clamp(est, kMaxExactNdvSamples, acc.non_null_count);
    }

    cs.min_val = std::move(acc.min_val);
    cs.max_val = std::move(acc.max_val);

    const double non_null_frac = std::clamp(1.0 - cs.null_frac, 0.0, 1.0);
    BuildMcvAndHistogram(acc.sample, non_null_frac, cs.ndv, &cs);

    stats.column_stats.push_back(std::move(cs));
  }

  return stats;
}

}  // namespace rocksql
