// =============================================================================
// execution/stats/stats_analyzer.cpp — Reservoir Sampling, MCV & Histograms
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

#include "execution/stats/stats_analyzer.hpp"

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
#include "catalog/table_row_codec.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn_iterator.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

// Cap exact per-column distinct-key tracking at 65,536 encoded keys so
// `ANALYZE` keeps bounded memory on high-cardinality columns while remaining
// exact up to 65,536 distinct values and extrapolating linearly above that.
constexpr uint64_t kMaxExactNdvSamples = 65536;

// Periodic cancellation & shutdown poll interval during the MVCC table scan
// and Phase 2 row-sample encoding.
constexpr uint64_t kAnalyzeCancelCheckStride = 1024;

// Shared cooperative cancellation / shutdown check used across both Phase 1
// (`ScanAndSampleTable`) and Phase 2 (`BuildTableStatsFromSample`).
Status CheckAnalyzeCancelled(const ExecContext* exec_ctx,
                             const std::atomic<bool>* stop_flag) {
  if (stop_flag != nullptr && stop_flag->load(std::memory_order_relaxed)) {
    return Status::Error(SqlState::QUERY_CANCELED,
                         "auto-analyze canceled during shutdown");
  }
  if (exec_ctx != nullptr) {
    if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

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

// Returns the estimated stored byte width of one non-NULL `Value` for
// `ColumnStats::avg_width` accumulation (including wide varlens `> 1024B` so
// wide-table cost scaling accurately reflects true RocksDB payload size).
uint64_t EstimateValueByteWidth(const Value& val, int depth = 0) noexcept {
  constexpr uint64_t kMaxSingleValueWidth = 1ULL << 20;
  if (val.IsNull()) {
    return 1;
  }
  switch (val.Type().id) {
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
    case TypeId::UUID:
    case TypeId::INTERVAL:
    case TypeId::NUMERIC:
      return 16;
    case TypeId::TEXT:
      return std::min<uint64_t>(kMaxSingleValueWidth, val.GetText().size());
    case TypeId::BYTEA:
      return std::min<uint64_t>(kMaxSingleValueWidth, val.GetBytea().size());
    case TypeId::JSONB:
      return std::min<uint64_t>(kMaxSingleValueWidth, val.GetJsonb().size());
    case TypeId::ARRAY: {
      if (depth >= 4) {
        return 64;
      }
      uint64_t total = 4;
      for (const Value& elem : val.GetArray()) {
        total += EstimateValueByteWidth(elem, depth + 1) + 1;
        if (total >= kMaxSingleValueWidth) {
          return kMaxSingleValueWidth;
        }
      }
      return total;
    }
    case TypeId::STRUCT: {
      if (depth >= 4) {
        return 64;
      }
      uint64_t total = 4;
      for (const Value& field : val.GetStruct()) {
        total += EstimateValueByteWidth(field, depth + 1) + 1;
        if (total >= kMaxSingleValueWidth) {
          return kMaxSingleValueWidth;
        }
      }
      return total;
    }
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return 8;
  }
  return 8;
}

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

// =============================================================================
// Extended Multi-Column Statistics Builders (`ndistinct`, `dependencies`, `mcv`)
// =============================================================================

// Computes single-column marginal frequency for one element of an MCV tuple so
// `MultiColMcvEntry::base_freq` matches the independent-column baseline.
double SingleColumnMarginalFreq(const ColumnStats& cs,
                                const std::string& enc_key,
                                bool is_null) {
  const double nf = std::clamp(cs.null_frac, 0.0, 1.0);
  if (is_null) {
    return nf;
  }

  double mcv_sum = 0.0;
  std::string m_key;
  for (const McvEntry& m : cs.mcv) {
    m_key.clear();
    KeyCodec::EncodeValueAsc(m.value, &m_key);
    if (m_key == enc_key) {
      return std::clamp(m.freq, 0.0, 1.0);
    }
    mcv_sum += m.freq;
  }

  const double rem_prob = std::max(0.0, (1.0 - nf) - mcv_sum);
  const uint64_t rem_ndv =
      (cs.ndv > cs.mcv.size()) ? (cs.ndv - cs.mcv.size()) : 1u;
  return std::clamp(rem_prob / static_cast<double>(rem_ndv), 0.0, 1.0);
}

// Builds `ExtendedStatData::ndistinct` across all subsets `S` (`2 <= |S| <= k`)
// using exact counts when the full table fits in the reservoir, or PostgreSQL's
// Haas-Stokes / Chao estimator (`src/backend/statistics/mvdistinct.c`) when
// sampled.
void BuildMultiColNdistinct(
    const std::vector<uint32_t>& stat_col_ids,
    const std::vector<size_t>& stat_slots,
    const std::vector<RowReservoirEntry>& row_sample,
    const std::vector<std::vector<std::string>>& encoded_sample,
    uint64_t total_row_count, std::vector<NdistinctEntry>* out) {
  const size_t k = stat_col_ids.size();
  const size_t sample_n = row_sample.size();
  if (k < 2 || sample_n == 0 || total_row_count == 0) {
    return;
  }

  const uint32_t max_mask = (uint32_t{1} << k);
  std::vector<std::pair<size_t, uint32_t>> masks;
  for (uint32_t mask = 1; mask < max_mask; ++mask) {
    const size_t bits = static_cast<size_t>(__builtin_popcount(mask));
    if (bits >= 2) {
      masks.emplace_back(bits, mask);
    }
  }
  std::sort(masks.begin(), masks.end(),
            [](const auto& a, const auto& b) {
              if (a.first != b.first) return a.first < b.first;
              return a.second < b.second;
            });

  std::string tuple_key;
  for (const auto& [bits, mask] : masks) {
    (void)bits;
    std::vector<uint32_t> sub_cids;
    std::vector<size_t> sub_slots;
    for (size_t j = 0; j < k; ++j) {
      if ((mask & (uint32_t{1} << j)) != 0) {
        sub_cids.push_back(stat_col_ids[j]);
        sub_slots.push_back(stat_slots[j]);
      }
    }

    std::unordered_map<std::string, uint64_t> counts;
    counts.reserve(std::min<size_t>(sample_n, 4096));
    uint64_t non_null_sample = 0;

    for (size_t r = 0; r < sample_n; ++r) {
      const RowReservoirEntry& row = row_sample[r];
      bool ok = true;
      for (size_t slot : sub_slots) {
        if (row.eligible[slot] == 0 || row.values[slot].IsNull()) {
          ok = false;
          break;
        }
      }
      if (!ok) {
        continue;
      }

      ++non_null_sample;
      tuple_key.clear();
      for (size_t slot : sub_slots) {
        tuple_key.append(encoded_sample[r][slot]);
      }
      ++counts[tuple_key];
    }

    if (non_null_sample == 0 || counts.empty()) {
      continue;
    }

    const uint64_t d = static_cast<uint64_t>(counts.size());
    uint64_t ndv = d;

    if (sample_n < total_row_count) {
      // PostgreSQL Haas-Stokes / Chao estimator (`src/backend/statistics/mvdistinct.c`):
      //   denom = (n - f1) + f1 * (n / N)
      //   ndv   = (n * d) / denom, clamped to [d, N].
      uint64_t f1 = 0;
      for (const auto& [key, cnt] : counts) {
        (void)key;
        if (cnt == 1) {
          ++f1;
        }
      }
      const double n_d = static_cast<double>(non_null_sample);
      const double N_d = std::max(
          n_d, std::round(static_cast<double>(total_row_count) *
                          (n_d / static_cast<double>(sample_n))));
      const double f1_d = static_cast<double>(f1);
      const double denom = (n_d - f1_d) + f1_d * (n_d / N_d);
      const double est =
          (denom > 0.0) ? ((n_d * static_cast<double>(d)) / denom) : N_d;
      const uint64_t N_u = static_cast<uint64_t>(N_d);
      const uint64_t est_u =
          (!std::isfinite(est) || est >= N_d)
              ? N_u
              : static_cast<uint64_t>(std::llround(est));
      ndv = std::clamp(est_u, d, N_u);
    }

    out->push_back(NdistinctEntry{std::move(sub_cids), ndv});
  }
}

// Builds `ExtendedStatData::dependencies` using PostgreSQL's `dependency_degree`
// algorithm (`src/backend/statistics/dependencies.c`): groups of determinant
// `A` with size `< 2` contribute 0 supporting rows (preventing spurious FDs on
// independent unique columns), and groups of size `>= 2` contribute their group
// size iff every row in the group shares the identical dependent value `b`.
void BuildMultiColDependencies(
    const std::vector<uint32_t>& stat_col_ids,
    const std::vector<size_t>& stat_slots,
    const std::vector<RowReservoirEntry>& row_sample,
    const std::vector<std::vector<std::string>>& encoded_sample,
    std::vector<DependencyEntry>* out) {
  const size_t k = stat_col_ids.size();
  const size_t sample_n = row_sample.size();
  if (k < 2 || sample_n < 2) {
    return;
  }

  const size_t max_det = std::min(k - 1, kMaxDependencyDeterminantCols);
  const uint32_t max_mask = (uint32_t{1} << k);
  std::string det_key;

  struct DepGroupState {
    uint64_t count = 0;
    std::string_view first_dep;
    bool consistent = true;
  };

  for (uint32_t det_mask = 1; det_mask < max_mask; ++det_mask) {
    const size_t det_bits = static_cast<size_t>(__builtin_popcount(det_mask));
    if (det_bits == 0 || det_bits > max_det) {
      continue;
    }

    std::vector<uint32_t> det_cids;
    std::vector<size_t> det_slots;
    det_cids.reserve(det_bits);
    det_slots.reserve(det_bits);
    for (size_t j = 0; j < k; ++j) {
      if ((det_mask & (uint32_t{1} << j)) != 0) {
        det_cids.push_back(stat_col_ids[j]);
        det_slots.push_back(stat_slots[j]);
      }
    }

    for (size_t dep_idx = 0; dep_idx < k; ++dep_idx) {
      if ((det_mask & (uint32_t{1} << dep_idx)) != 0) {
        continue;
      }
      const size_t dep_slot = stat_slots[dep_idx];

      std::unordered_map<std::string, DepGroupState> groups;
      groups.reserve(std::min<size_t>(sample_n, 4096));
      uint64_t n_valid = 0;

      for (size_t r = 0; r < sample_n; ++r) {
        const RowReservoirEntry& row = row_sample[r];
        if (row.eligible[dep_slot] == 0 || row.values[dep_slot].IsNull()) {
          continue;
        }
        bool ok = true;
        for (size_t slot : det_slots) {
          if (row.eligible[slot] == 0 || row.values[slot].IsNull()) {
            ok = false;
            break;
          }
        }
        if (!ok) {
          continue;
        }

        ++n_valid;
        det_key.clear();
        for (size_t slot : det_slots) {
          det_key.append(encoded_sample[r][slot]);
        }

        const std::string_view dep_val = encoded_sample[r][dep_slot];
        auto [it, inserted] =
            groups.emplace(det_key, DepGroupState{1, dep_val, true});
        if (!inserted) {
          ++it->second.count;
          if (it->second.consistent && it->second.first_dep != dep_val) {
            it->second.consistent = false;
          }
        }
      }

      if (n_valid < 2) {
        continue;
      }

      uint64_t n_supporting = 0;
      for (const auto& [key, gs] : groups) {
        (void)key;
        if (gs.count >= 2 && gs.consistent) {
          n_supporting += gs.count;
        }
      }

      const double degree =
          static_cast<double>(n_supporting) / static_cast<double>(n_valid);
      if (degree >= kMinDependencyDegree) {
        out->push_back(DependencyEntry{det_cids, stat_col_ids[dep_idx],
                                       std::clamp(degree, 0.0, 1.0)});
      }
    }
  }

  std::sort(out->begin(), out->end(),
            [](const DependencyEntry& a, const DependencyEntry& b) {
              if (a.degree != b.degree) return a.degree > b.degree;
              if (a.det_col_ids.size() != b.det_col_ids.size()) {
                return a.det_col_ids.size() < b.det_col_ids.size();
              }
              if (a.det_col_ids != b.det_col_ids) {
                return a.det_col_ids < b.det_col_ids;
              }
              return a.dep_col_id < b.dep_col_id;
            });
  if (out->size() > kMaxDependencyEntries) {
    out->resize(kMaxDependencyEntries);
  }
}

// Builds `ExtendedStatData::mcv` (top-`kMaxMultiColMcvEntries` correlated
// tuples, preserving SQL NULLs via canonical `KeyCodec::EncodeValueAsc`
// nullability prefixes) with both observed `freq` and independent `base_freq`.
void BuildMultiColMcv(
    const std::vector<size_t>& stat_slots,
    const std::vector<const ColumnStats*>& stat_col_stats,
    const std::vector<RowReservoirEntry>& row_sample,
    const std::vector<std::vector<std::string>>& encoded_sample,
    std::vector<MultiColMcvEntry>* out) {
  const size_t k = stat_slots.size();
  const size_t sample_n = row_sample.size();
  if (k < 2 || sample_n == 0) {
    return;
  }

  struct TupleGroup {
    std::string key;
    size_t sample_row_idx = 0;
    uint64_t count = 0;
  };

  std::unordered_map<std::string, size_t> key_to_idx;
  key_to_idx.reserve(std::min<size_t>(sample_n, 4096));
  std::vector<TupleGroup> grouped;
  std::string tuple_key;
  uint64_t eligible_rows = 0;

  for (size_t r = 0; r < sample_n; ++r) {
    const RowReservoirEntry& row = row_sample[r];
    bool ok = true;
    for (size_t slot : stat_slots) {
      if (row.eligible[slot] == 0) {
        ok = false;
        break;
      }
    }
    if (!ok) {
      continue;
    }

    ++eligible_rows;
    tuple_key.clear();
    for (size_t slot : stat_slots) {
      tuple_key.append(encoded_sample[r][slot]);
    }

    auto [it, inserted] = key_to_idx.emplace(tuple_key, grouped.size());
    if (inserted) {
      grouped.push_back(TupleGroup{tuple_key, r, 1});
    } else {
      ++grouped[it->second].count;
    }
  }

  if (eligible_rows == 0 || grouped.empty()) {
    return;
  }

  bool any_duplicate = false;
  for (const TupleGroup& g : grouped) {
    if (g.count >= 2) {
      any_duplicate = true;
      break;
    }
  }
  if (!any_duplicate) {
    return;
  }

  std::sort(grouped.begin(), grouped.end(),
            [](const TupleGroup& a, const TupleGroup& b) {
              if (a.count != b.count) return a.count > b.count;
              return a.key < b.key;
            });

  // Scale tuple frequencies against `sample_n` (not `eligible_rows`) so rows
  // skipped for oversized varlen (`> 1024B`) never inflate MCV `freq` or crowd
  // out the `1 - mcv_totalsel` non-MCV mass budget in selectivity estimation.
  const double sample_n_d = static_cast<double>(sample_n);
  const double elig_d = static_cast<double>(eligible_rows);
  const double avg_count =
      elig_d / static_cast<double>(std::max<size_t>(1, grouped.size()));
  const bool keep_all_discrete =
      (eligible_rows == sample_n && grouped.size() <= kMaxMultiColMcvEntries);

  double freq_sum = 0.0;
  for (const TupleGroup& g : grouped) {
    if (out->size() >= kMaxMultiColMcvEntries) {
      break;
    }
    if (!keep_all_discrete) {
      if (g.count < 2 ||
          (grouped.size() > kMaxMultiColMcvEntries &&
           static_cast<double>(g.count) <= kMcvSkewMultiplier * avg_count)) {
        break;
      }
    }

    const double freq = static_cast<double>(g.count) / sample_n_d;
    if (freq <= 0.0) {
      continue;
    }

    const size_t r = g.sample_row_idx;
    std::vector<Value> vals;
    vals.reserve(k);
    double base_freq = 1.0;

    for (size_t j = 0; j < k; ++j) {
      const size_t slot = stat_slots[j];
      const Value& v = row_sample[r].values[slot];
      vals.push_back(v);
      if (stat_col_stats[j] != nullptr) {
        base_freq *= SingleColumnMarginalFreq(
            *stat_col_stats[j], encoded_sample[r][slot], v.IsNull());
      } else {
        base_freq *= 0.1;
      }
    }

    out->push_back(MultiColMcvEntry{
        std::move(vals),
        std::clamp(freq, 0.0, 1.0),
        std::clamp(base_freq, 0.0, 1.0),
    });
    freq_sum += freq;
  }

  if (freq_sum > 1.0 && freq_sum > 0.0) {
    const double scale = 1.0 / freq_sum;
    for (MultiColMcvEntry& m : *out) {
      m.freq *= scale;
    }
  }
}

}  // namespace

Result<TableAnalyzeSample> ScanAndSampleTable(
    const Transaction& txn, const TableCatalogEntry& table,
    const ExecContext* exec_ctx, const std::atomic<bool>* stop_flag) {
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
  std::unique_ptr<TxnIterator> iter =
      txn.ScanPrefix(table_prefix, kOlapScanReadOptions);
  if (!iter) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ScanAndSampleTable failed to open MVCC prefix iterator");
  }

  TableAnalyzeSample out;
  out.table_id = table.table_id;
  out.user_col_count = user_col_count;
  out.accs.resize(user_col_count);

  std::string encoded_key;

  // Deterministic PRNG seeded by `table_id` so repeated `ANALYZE` runs over
  // identical snapshots produce reproducible MCV / histogram boundaries.
  std::mt19937_64 rng(0x9e3779b97f4a7c15ULL ^
                      static_cast<uint64_t>(table.table_id));

  // Optional row-level Vitter Algorithm R reservoir populated ONLY when the
  // table defines at least one `ExtendedStatDef` (zero overhead otherwise).
  if (!table.extended_stats.empty()) {
    std::unordered_set<uint32_t> ext_idx_set;
    for (const ExtendedStatDef& def : table.extended_stats) {
      for (uint32_t cid : def.col_ids) {
        if (auto cidx = table.FindColumnIndexById(cid);
            cidx.has_value() && *cidx < user_col_count) {
          ext_idx_set.insert(*cidx);
        }
      }
    }
    out.ext_col_indices.assign(ext_idx_set.begin(), ext_idx_set.end());
    std::sort(out.ext_col_indices.begin(), out.ext_col_indices.end());
    for (size_t i = 0; i < out.ext_col_indices.size(); ++i) {
      out.col_idx_to_ext_slot.emplace(out.ext_col_indices[i], i);
    }
  }

  std::mt19937_64 ext_rng(0x4558545354415453ULL ^
                          static_cast<uint64_t>(table.table_id));
  if (!out.ext_col_indices.empty()) {
    out.row_sample.reserve(1024);
  }

  for (; iter->Valid(); iter->Next()) {
    if ((out.row_count % kAnalyzeCancelCheckStride) == 0) {
      if (Status st = CheckAnalyzeCancelled(exec_ctx, stop_flag); !st.ok()) {
        return st;
      }
    }

    auto decoded =
        DecodeTableRow(table, iter->Value(), full_schema, projected_cols);
    if (!decoded.ok()) {
      return decoded.status();
    }

    ++out.row_count;
    const std::vector<Value>& row_vals = decoded.value();

    for (size_t c = 0; c < user_col_count; ++c) {
      const Value& val = row_vals[c];
      ColumnStatsAccumulator& acc = out.accs[c];
      if (val.IsNull()) {
        ++acc.null_count;
        continue;
      }

      ++acc.non_null_count;
      acc.total_width_bytes += EstimateValueByteWidth(val);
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

    // Feed aligned row projection into the row-level reservoir when extended
    // statistics are defined on `table`.
    if (!out.ext_col_indices.empty()) {
      auto make_row_entry = [&]() {
        RowReservoirEntry entry;
        entry.values.reserve(out.ext_col_indices.size());
        entry.eligible.reserve(out.ext_col_indices.size());
        for (uint32_t cidx : out.ext_col_indices) {
          const Value& v = row_vals[cidx];
          if (v.IsNull()) {
            entry.values.push_back(v);
            entry.eligible.push_back(1);
          } else if (IsEligibleForValueSummary(v)) {
            entry.values.push_back(v);
            entry.eligible.push_back(1);
          } else {
            entry.values.push_back(Value::Null(table.columns[cidx].type));
            entry.eligible.push_back(0);
          }
        }
        return entry;
      };

      if (out.row_sample.size() < kAnalyzeSampleRows) {
        out.row_sample.push_back(make_row_entry());
      } else {
        std::uniform_int_distribution<uint64_t> dist(0, out.row_count - 1);
        const uint64_t slot = dist(ext_rng);
        if (slot < kAnalyzeSampleRows) {
          out.row_sample[static_cast<size_t>(slot)] = make_row_entry();
        }
      }
    }
  }

  if (!iter->status().ok()) {
    return iter->status();
  }

  return out;
}

Result<TableStats> BuildTableStatsFromSample(
    const TableCatalogEntry& table, TableAnalyzeSample sample,
    const ExecContext* exec_ctx, const std::atomic<bool>* stop_flag) {
  if (Status st = CheckAnalyzeCancelled(exec_ctx, stop_flag); !st.ok()) {
    return st;
  }

  if (sample.accs.size() != sample.user_col_count ||
      sample.user_col_count > table.columns.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "BuildTableStatsFromSample received mismatched sample column count");
  }

  const size_t user_col_count = sample.user_col_count;
  const uint64_t row_count = sample.row_count;

  TableStats stats;
  stats.table_id = table.table_id;
  stats.row_count = row_count;
  stats.column_stats.reserve(user_col_count);

  for (size_t c = 0; c < user_col_count; ++c) {
    if (Status st = CheckAnalyzeCancelled(exec_ctx, stop_flag); !st.ok()) {
      return st;
    }

    ColumnStatsAccumulator& acc = sample.accs[c];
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

    if (acc.non_null_count > 0) {
      const double avg = static_cast<double>(acc.total_width_bytes) /
                         static_cast<double>(acc.non_null_count);
      cs.avg_width = static_cast<int32_t>(std::clamp<int64_t>(
          std::llround(avg), 1, 1LL << 20));
    } else {
      cs.avg_width = DefaultTypeWidthBytes(table.columns[c].type);
    }

    stats.column_stats.push_back(std::move(cs));
  }

  // Compute multi-column extended statistics (`ndistinct`, `dependencies`,
  // `mcv`) over the row-level reservoir sample, pre-encoding each sampled
  // `(row, ext_slot)` once via canonical `KeyCodec::EncodeValueAsc`.
  if (!table.extended_stats.empty() && !sample.row_sample.empty() &&
      !sample.ext_col_indices.empty()) {
    std::vector<std::vector<std::string>> encoded_sample(
        sample.row_sample.size(),
        std::vector<std::string>(sample.ext_col_indices.size()));

    for (size_t r = 0; r < sample.row_sample.size(); ++r) {
      if ((r % kAnalyzeCancelCheckStride) == 0) {
        if (Status st = CheckAnalyzeCancelled(exec_ctx, stop_flag); !st.ok()) {
          return st;
        }
      }
      for (size_t s = 0; s < sample.ext_col_indices.size(); ++s) {
        if (sample.row_sample[r].eligible[s] != 0) {
          KeyCodec::EncodeValueAsc(sample.row_sample[r].values[s],
                                   &encoded_sample[r][s]);
        }
      }
    }

    std::unordered_map<uint32_t, const ColumnStats*> col_stats_by_id;
    col_stats_by_id.reserve(stats.column_stats.size());
    for (const ColumnStats& cs : stats.column_stats) {
      col_stats_by_id.emplace(cs.col_id, &cs);
    }

    stats.extended_stats.reserve(table.extended_stats.size());
    for (const ExtendedStatDef& def : table.extended_stats) {
      if (Status st = CheckAnalyzeCancelled(exec_ctx, stop_flag); !st.ok()) {
        return st;
      }

      std::vector<size_t> stat_slots;
      std::vector<const ColumnStats*> stat_cs;
      stat_slots.reserve(def.col_ids.size());
      stat_cs.reserve(def.col_ids.size());

      bool all_mapped = true;
      for (uint32_t cid : def.col_ids) {
        auto cidx = table.FindColumnIndexById(cid);
        if (!cidx.has_value()) {
          all_mapped = false;
          break;
        }
        auto slot_it = sample.col_idx_to_ext_slot.find(*cidx);
        if (slot_it == sample.col_idx_to_ext_slot.end()) {
          all_mapped = false;
          break;
        }
        stat_slots.push_back(slot_it->second);
        auto cs_it = col_stats_by_id.find(cid);
        stat_cs.push_back((cs_it != col_stats_by_id.end()) ? cs_it->second
                                                           : nullptr);
      }
      if (!all_mapped || stat_slots.size() < 2) {
        continue;
      }

      ExtendedStatData ext_data;
      ext_data.stat_id = def.stat_id;
      ext_data.col_ids = def.col_ids;

      if ((def.kinds & kExtStatNdistinct) != 0) {
        BuildMultiColNdistinct(def.col_ids, stat_slots, sample.row_sample,
                               encoded_sample, row_count, &ext_data.ndistinct);
      }
      if ((def.kinds & kExtStatDependencies) != 0) {
        BuildMultiColDependencies(def.col_ids, stat_slots, sample.row_sample,
                                  encoded_sample, &ext_data.dependencies);
      }
      if ((def.kinds & kExtStatMcv) != 0) {
        BuildMultiColMcv(stat_slots, stat_cs, sample.row_sample, encoded_sample,
                         &ext_data.mcv);
      }

      stats.extended_stats.push_back(std::move(ext_data));
    }
  }

  return stats;
}

Result<TableStats> AnalyzeSingleTable(const Transaction& txn,
                                      const TableCatalogEntry& table,
                                      const ExecContext* exec_ctx,
                                      const std::atomic<bool>* stop_flag) {
  auto sample_res = ScanAndSampleTable(txn, table, exec_ctx, stop_flag);
  if (!sample_res.ok()) {
    return sample_res.status();
  }
  return BuildTableStatsFromSample(table, std::move(sample_res.value()),
                                   exec_ctx, stop_flag);
}

Result<TableStats> RunTableAnalyzePass(Catalog& catalog, TxnManager& txn_mgr,
                                       const TableCatalogEntry& table,
                                       const AnalyzeRunOptions& opts) {
  // Snapshot cumulative DML mutation count strictly BEFORE `Begin()` so every
  // write counted in `observed_mods` is guaranteed visible in our snapshot,
  // while concurrent DML arriving after `Begin()` is never masked out.
  const uint64_t observed_mods =
      catalog.SnapshotTableModificationCount(table.table_id);

  // Phase 1: open a short-lived `READ_ONLY` `REPEATABLE_READ` snapshot without
  // adopting the caller's MDL owner, scan + reservoir sample, then immediately
  // commit and destroy the transaction to unpin MVCC GC.
  std::unique_ptr<Transaction> txn =
      txn_mgr.Begin(IsolationLevel::REPEATABLE_READ, AccessMode::READ_ONLY,
                    /*deferrable=*/false, opts.session_pid);
  if (!txn) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RunTableAnalyzePass failed to begin READ_ONLY transaction");
  }
  if (opts.out_txn_id != nullptr) {
    *opts.out_txn_id = txn->txn_id();
  }

  auto sample_res =
      ScanAndSampleTable(*txn, table, opts.exec_ctx, opts.stop_flag);
  if (!sample_res.ok()) {
    txn_mgr.Abort(txn.get());
    txn.reset();
    return sample_res.status();
  }

  if (Status commit_st = txn_mgr.Commit(txn.get()); !commit_st.ok()) {
    txn_mgr.Abort(txn.get());
    txn.reset();
    return commit_st;
  }
  txn.reset();

  // Phase 2: pure-CPU MCV, histogram, and extended-stats construction followed
  // by persistent `cf_sys` stats publication with zero active MVCC snapshot.
  auto stats_res = BuildTableStatsFromSample(
      table, std::move(sample_res.value()), opts.exec_ctx, opts.stop_flag);
  if (!stats_res.ok()) {
    return stats_res.status();
  }

  if (Status st = catalog.UpdateTableStats(stats_res.value(), observed_mods,
                                           opts.force_bump_version,
                                           opts.caller_txn);
      !st.ok()) {
    return st;
  }

  return stats_res;
}

}  // namespace rocksql
