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
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/stats_manager.hpp"
#include "catalog/table_row_codec.hpp"
#include "common/hash_utils.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "execution/tuple_utils.hpp"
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

[[nodiscard]] std::unique_ptr<OperatorMemoryPool> MakeStatsOperatorPool(
    const ExecContext* ctx) {
  if (ctx != nullptr && ctx->state.query_memory_pool != nullptr &&
      (ctx->services.memory_pool == nullptr ||
       ctx->state.query_memory_pool->root() == ctx->services.memory_pool)) {
    return std::make_unique<OperatorMemoryPool>(
        ctx->state.query_memory_pool, /*work_mem_bytes=*/0u,
        /*is_spillable=*/false);
  }
  return std::make_unique<OperatorMemoryPool>(
      (ctx != nullptr) ? ctx->services.memory_pool : nullptr,
      /*work_mem_bytes=*/0u, /*is_spillable=*/false, ExecMemoryClass(ctx));
}

[[nodiscard]] uint64_t EstimateValueHeapBytes(const Value& val) noexcept {
  const uint64_t total = EstimateValueMemoryBytes(val);
  return (total > sizeof(Value)) ? (total - sizeof(Value)) : 0u;
}

[[nodiscard]] uint64_t EstimateDistinctSetBytes(
    const ankerl::unordered_dense::set<uint64_t>& set) noexcept {
  if (set.empty() && set.bucket_count() == 0u && set.values().capacity() == 0u) {
    return 0u;
  }
  return static_cast<uint64_t>(set.values().capacity() * sizeof(uint64_t) +
                               set.bucket_count() * 8u);
}

[[nodiscard]] uint64_t EstimateMinMaxBytes(
    const ColumnStatsAccumulator& acc) noexcept {
  uint64_t bytes =
      static_cast<uint64_t>(acc.min_key.capacity() + acc.max_key.capacity());
  if (acc.min_val.has_value()) {
    bytes += EstimateValueHeapBytes(*acc.min_val);
  }
  if (acc.max_val.has_value()) {
    bytes += EstimateValueHeapBytes(*acc.max_val);
  }
  return bytes;
}

[[nodiscard]] uint64_t EstimateRowReservoirEntryBytes(
    const RowReservoirEntry& entry) noexcept {
  uint64_t bytes =
      static_cast<uint64_t>(entry.values.capacity() * sizeof(Value) +
                            entry.eligible.capacity() * sizeof(uint8_t));
  for (const Value& v : entry.values) {
    bytes += EstimateValueHeapBytes(v);
  }
  return bytes;
}

[[nodiscard]] Status SyncTrackedDelta(uint64_t new_bytes, uint64_t* cur_bytes,
                                      TrackedReservation* res) {
  if (res == nullptr) {
    *cur_bytes = new_bytes;
    return Status::Ok();
  }
  if (new_bytes > *cur_bytes) {
    if (Status st = res->TryAdd(new_bytes - *cur_bytes); !st.ok()) {
      return st;
    }
    *cur_bytes = new_bytes;
  } else if (*cur_bytes > new_bytes) {
    res->Release(*cur_bytes - new_bytes);
    *cur_bytes = new_bytes;
  }
  return Status::Ok();
}

// Attempts to reserve capacity + element heap bytes in a Vitter reservoir
// vector while keeping fallback growth steps strictly smaller than the failed
// primary target and signaling `*out_capped` / `*out_oom` even when empty.
template <typename ElemT>
[[nodiscard]] bool TryPrepareSampleAppend(
    std::vector<ElemT>* vec, uint64_t elem_heap_bytes, uint64_t soft_budget,
    size_t max_rows, TrackedReservation* res, uint64_t* tracked_bytes,
    bool* out_capped, bool* out_oom) {
  *out_capped = false;
  *out_oom = false;

  if (!vec->empty() &&
      res->reserved_bytes() + elem_heap_bytes >= soft_budget) {
    *out_capped = true;
    return false;
  }

  if (vec->size() == vec->capacity()) {
    const size_t cur_cap = vec->capacity();
    const size_t next_cap =
        std::min<size_t>(max_rows, std::max<size_t>(16u, cur_cap * 2u));

    bool last_failed_oom = false;
    auto try_reserve_cap = [&](size_t target_cap) -> bool {
      if (target_cap <= cur_cap) {
        return false;
      }
      const uint64_t cap_delta =
          static_cast<uint64_t>(target_cap - cur_cap) * sizeof(ElemT);
      if (res->reserved_bytes() + cap_delta + elem_heap_bytes > soft_budget) {
        last_failed_oom = false;
        return false;
      }
      if (!res->TryAdd(cap_delta + elem_heap_bytes).ok()) {
        last_failed_oom = true;
        return false;
      }
      *tracked_bytes += cap_delta + elem_heap_bytes;
      vec->reserve(target_cap);
      return true;
    };

    if (!try_reserve_cap(next_cap)) {
      const size_t step = (next_cap > cur_cap)
                              ? std::max<size_t>(1u, (next_cap - cur_cap) / 4u)
                              : 0u;
      const size_t fallback_cap = std::min<size_t>(max_rows, cur_cap + step);
      bool ok = (fallback_cap < next_cap) && try_reserve_cap(fallback_cap);
      if (!ok && cur_cap == 0u && fallback_cap > 1u) {
        ok = try_reserve_cap(1u);
      }
      if (!ok) {
        if (vec->empty() && last_failed_oom) {
          *out_oom = true;
        } else {
          *out_capped = true;
        }
        return false;
      }
    }
    return true;
  }

  if (elem_heap_bytes > 0u) {
    if (!res->TryAdd(elem_heap_bytes).ok()) {
      if (vec->empty()) {
        *out_oom = true;
      } else {
        *out_capped = true;
      }
      return false;
    }
    *tracked_bytes += elem_heap_bytes;
  }
  return true;
}

// Builds `cs->mcv` and `cs->histogram_bounds` from one column's reservoir
// sample, using canonical `KeyCodec::EncodeValueAsc` ordering throughout and
// sorting directly in-place (zero duplicate `unordered_map<std::string, size_t>`
// key copies) while releasing Phase 1 sample buffers immediately.
[[nodiscard]] Status BuildMcvAndHistogram(ColumnStatsAccumulator* acc,
                                          double non_null_frac,
                                          uint64_t estimated_ndv,
                                          ColumnStats* cs,
                                          TrackedReservation* res) {
  std::vector<Value>& sample = acc->sample;
  const size_t sample_size = sample.size();
  if (sample_size == 0 || non_null_frac <= 0.0) {
    return Status::Ok();
  }

  TrackedReservation local_res(res != nullptr ? res->pool() : nullptr);

  // 1. Encode each sampled value once and move into a compact grouping buffer,
  //    immediately releasing Phase 1 `sample` heap reservations as entries move.
  std::vector<GroupedSampleEntry> raw_entries;
  raw_entries.reserve(sample_size);
  std::string enc_key;

  for (size_t i = 0; i < sample.size(); ++i) {
    Value val = std::move(sample[i]);
    sample[i] = Value();
    enc_key.clear();
    KeyCodec::EncodeValueAsc(val, &enc_key);

    const uint64_t item_bytes =
        static_cast<uint64_t>(sizeof(GroupedSampleEntry) + enc_key.size());
    if (Status st = local_res.TryAdd(item_bytes); !st.ok()) {
      return st;
    }
    raw_entries.push_back(
        GroupedSampleEntry{std::move(enc_key), std::move(val), 1});
  }
  std::vector<Value>().swap(sample);
  if (res != nullptr && acc->tracked_sample_bytes > 0u) {
    res->Release(acc->tracked_sample_bytes);
    acc->tracked_sample_bytes = 0u;
  }

  std::sort(raw_entries.begin(), raw_entries.end(),
            [](const GroupedSampleEntry& a, const GroupedSampleEntry& b) {
              return a.enc_key < b.enc_key;
            });

  std::vector<GroupedSampleEntry> grouped;
  grouped.reserve(raw_entries.size());
  for (GroupedSampleEntry& e : raw_entries) {
    if (!grouped.empty() && grouped.back().enc_key == e.enc_key) {
      ++grouped.back().count;
      const uint64_t dup_bytes = static_cast<uint64_t>(
          sizeof(GroupedSampleEntry) + e.enc_key.size());
      local_res.Release(dup_bytes);
    } else {
      grouped.push_back(std::move(e));
    }
  }
  std::vector<GroupedSampleEntry>().swap(raw_entries);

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
    return Status::Ok();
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
    return Status::Ok();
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
  return Status::Ok();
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
    const ExecContext* exec_ctx, const std::atomic<bool>* stop_flag,
    QueryExecutionBudget* workload_budget) {
  QueryExecutionBudget* const effective_budget =
      (workload_budget != nullptr)
          ? workload_budget
          : ((exec_ctx != nullptr) ? exec_ctx->state.workload_budget.get()
                                   : nullptr);
  int64_t budget_last_clock_ns = 0;
  uint32_t budget_chunk_counter = 0;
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

  const uint32_t read_sid =
      table.effective_storage_id_for_read_ts(txn.read_ts());
  txn.RecordStorageTableMapping(read_sid, table.table_id);

  const std::string table_prefix = KeyCodec::EncodeTablePrefix(read_sid);
  std::unique_ptr<TxnIterator> iter =
      txn.ScanPrefix(table_prefix, kOlapScanReadOptions);
  if (!iter) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ScanAndSampleTable failed to open MVCC prefix iterator");
  }

  TableAnalyzeSample out;
  out.tracker = MakeStatsOperatorPool(exec_ctx);
  out.reservation = TrackedReservation(out.tracker.get());
  out.table_id = table.table_id;
  out.user_col_count = user_col_count;
  {
    const uint64_t accs_bytes =
        static_cast<uint64_t>(user_col_count) * sizeof(ColumnStatsAccumulator);
    if (Status st = SyncTrackedDelta(accs_bytes, &out.tracked_accs_bytes,
                                     &out.reservation);
        !st.ok()) {
      return st;
    }
  }
  out.accs.resize(user_col_count);

  std::string encoded_key;

  // Deterministic PRNG seeded by `table_id` so repeated `ANALYZE` runs over
  // identical snapshots produce reproducible MCV / histogram boundaries.
  std::mt19937_64 rng(0x9e3779b97f4a7c15ULL ^
                      static_cast<uint64_t>(table.table_id));

  // Optional row-level Vitter Algorithm R reservoir populated ONLY when the
  // table defines at least one `ExtendedStatDef` (zero overhead otherwise).
  if (!table.extended_stats.empty()) {
    ankerl::unordered_dense::set<uint32_t> ext_idx_set;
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
    const size_t init_cap = 1024;
    const uint64_t cap_bytes =
        static_cast<uint64_t>(init_cap) * sizeof(RowReservoirEntry);
    if (Status st = out.reservation.TryAdd(cap_bytes); !st.ok()) {
      return st;
    }
    out.tracked_row_sample_bytes += cap_bytes;
    out.row_sample.reserve(init_cap);
  }

  // Reserve at least half of the query ceiling for Phase 2 histogram/MCV
  // grouping buffers before Phase 1 stops expanding column/row reservoirs.
  uint64_t reservoir_soft_budget = std::numeric_limits<uint64_t>::max();
  if (out.tracker != nullptr && out.tracker->Root() != nullptr &&
      out.tracker->Root()->MaxQueryMemoryBytes() > 0u) {
    const RootMemoryPool* root = out.tracker->Root();
    uint64_t effective_limit = root->MaxQueryMemoryBytes();
    if (out.tracker->MemClass() == MemoryClass::OLTP_SHIELDED &&
        root->OltpShieldBytes() > 0u) {
      effective_limit = root->OltpShieldBytes();
    } else if (root->OlapCapBytes() > 0u) {
      effective_limit = root->OlapCapBytes();
    }
    reservoir_soft_budget = std::max<uint64_t>(16384u, effective_limit / 3u);
  }

  for (; iter->Valid(); iter->Next()) {
    if ((out.row_count % kAnalyzeCancelCheckStride) == 0) {
      if (Status st = CheckAnalyzeCancelled(exec_ctx, stop_flag); !st.ok()) {
        return st;
      }
      if (effective_budget != nullptr && out.row_count > 0) {
        effective_budget->OnBatchCheckpoint(
            kAnalyzeCancelCheckStride, /*spilled_now=*/false,
            &budget_last_clock_ns, &budget_chunk_counter);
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
        if (Status st = SyncTrackedDelta(EstimateMinMaxBytes(acc),
                                         &acc.tracked_minmax_bytes,
                                         &out.reservation);
            !st.ok()) {
          return st;
        }
      } else {
        bool mm_changed = false;
        if (encoded_key < acc.min_key) {
          acc.min_key = encoded_key;
          acc.min_val = val;
          mm_changed = true;
        }
        if (encoded_key > acc.max_key) {
          acc.max_key = encoded_key;
          acc.max_val = val;
          mm_changed = true;
        }
        if (mm_changed) {
          if (Status st = SyncTrackedDelta(EstimateMinMaxBytes(acc),
                                           &acc.tracked_minmax_bytes,
                                           &out.reservation);
              !st.ok()) {
            return st;
          }
        }
      }

      if (!acc.distinct_capped) {
        const uint64_t key_hash = HashBytes64(encoded_key);
        const auto [it, inserted] = acc.distinct_keys.insert(key_hash);
        (void)it;
        if (inserted) {
          const size_t cur_cnt = acc.distinct_keys.size();
          if (cur_cnt >= kMaxExactNdvSamples) {
            acc.distinct_capped = true;
            acc.distinct_at_cap = kMaxExactNdvSamples;
            acc.non_null_at_cap = acc.non_null_count;
            acc.distinct_keys.clear();
            ankerl::unordered_dense::set<uint64_t>().swap(acc.distinct_keys);
            (void)SyncTrackedDelta(0u, &acc.tracked_distinct_bytes,
                                   &out.reservation);
          } else {
            Status st = SyncTrackedDelta(
                EstimateDistinctSetBytes(acc.distinct_keys),
                &acc.tracked_distinct_bytes, &out.reservation);
            if (!st.ok()) {
              acc.distinct_capped = true;
              acc.distinct_at_cap = static_cast<uint64_t>(
                  std::max<size_t>(1u, cur_cnt - 1u));
              acc.non_null_at_cap = std::max<uint64_t>(1u, acc.non_null_count);
              acc.distinct_keys.clear();
              ankerl::unordered_dense::set<uint64_t>().swap(acc.distinct_keys);
              (void)SyncTrackedDelta(0u, &acc.tracked_distinct_bytes,
                                     &out.reservation);
            }
          }
        }
      }

      // Feed eligible non-NULL values into Vitter's Algorithm R reservoir,
      // adaptively freezing target sample size `M` if memory pool headroom
      // runs tight while preserving uniform `M / summary_seen` sampling.
      if (IsEligibleForValueSummary(val)) {
        ++acc.summary_seen;
        if (!acc.sample_capped && acc.sample.size() < kAnalyzeSampleRows) {
          const uint64_t val_heap = EstimateValueHeapBytes(val);
          bool capped = false;
          bool oom = false;
          if (TryPrepareSampleAppend(&acc.sample, val_heap,
                                     reservoir_soft_budget, kAnalyzeSampleRows,
                                     &out.reservation, &acc.tracked_sample_bytes,
                                     &capped, &oom)) {
            acc.sample.push_back(val);
          } else if (oom) {
            return Status::Error(
                SqlState::OUT_OF_MEMORY,
                "StatsAnalyzer memory pool exhausted buffering sample");
          } else if (capped) {
            acc.sample_capped = true;
          }
        } else if (acc.sample_capped ||
                   acc.sample.size() >= kAnalyzeSampleRows) {
          const size_t cap_rows = acc.sample.size();
          if (cap_rows > 0u) {
            std::uniform_int_distribution<uint64_t> dist(0,
                                                         acc.summary_seen - 1);
            const uint64_t slot = dist(rng);
            if (slot < cap_rows) {
              const size_t idx = static_cast<size_t>(slot);
              const uint64_t old_heap = EstimateValueHeapBytes(acc.sample[idx]);
              const uint64_t new_heap = EstimateValueHeapBytes(val);
              bool replace_ok = true;
              if (new_heap > old_heap) {
                const uint64_t add = new_heap - old_heap;
                if (out.reservation.TryAdd(add).ok()) {
                  acc.tracked_sample_bytes += add;
                } else {
                  replace_ok = false;
                }
              } else if (old_heap > new_heap) {
                const uint64_t sub = old_heap - new_heap;
                const uint64_t rel = std::min(sub, acc.tracked_sample_bytes);
                out.reservation.Release(rel);
                acc.tracked_sample_bytes -= rel;
              }
              if (replace_ok) {
                acc.sample[idx] = val;
              }
            }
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

      if (!out.row_sample_capped && out.row_sample.size() < kAnalyzeSampleRows) {
        RowReservoirEntry entry = make_row_entry();
        const uint64_t entry_bytes = EstimateRowReservoirEntryBytes(entry);
        bool capped = false;
        bool oom = false;
        if (TryPrepareSampleAppend(&out.row_sample, entry_bytes,
                                   reservoir_soft_budget, kAnalyzeSampleRows,
                                   &out.reservation,
                                   &out.tracked_row_sample_bytes, &capped,
                                   &oom)) {
          out.row_sample.push_back(std::move(entry));
        } else if (oom) {
          return Status::Error(
              SqlState::OUT_OF_MEMORY,
              "StatsAnalyzer memory pool exhausted buffering row sample");
        } else if (capped) {
          out.row_sample_capped = true;
        }
      } else if (out.row_sample_capped ||
                 out.row_sample.size() >= kAnalyzeSampleRows) {
        const size_t cap_rows = out.row_sample.size();
        if (cap_rows > 0u) {
          std::uniform_int_distribution<uint64_t> dist(0, out.row_count - 1);
          const uint64_t slot = dist(ext_rng);
          if (slot < cap_rows) {
            const size_t idx = static_cast<size_t>(slot);
            RowReservoirEntry entry = make_row_entry();
            const uint64_t old_bytes =
                EstimateRowReservoirEntryBytes(out.row_sample[idx]);
            const uint64_t new_bytes = EstimateRowReservoirEntryBytes(entry);
            bool replace_ok = true;
            if (new_bytes > old_bytes) {
              const uint64_t add = new_bytes - old_bytes;
              if (out.reservation.TryAdd(add).ok()) {
                out.tracked_row_sample_bytes += add;
              } else {
                replace_ok = false;
              }
            } else if (old_bytes > new_bytes) {
              const uint64_t sub = old_bytes - new_bytes;
              const uint64_t rel = std::min(sub, out.tracked_row_sample_bytes);
              out.reservation.Release(rel);
              out.tracked_row_sample_bytes -= rel;
            }
            if (replace_ok) {
              out.row_sample[idx] = std::move(entry);
            }
          }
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
    const ExecContext* exec_ctx, const std::atomic<bool>* stop_flag,
    QueryExecutionBudget* workload_budget) {
  QueryExecutionBudget* const effective_budget =
      (workload_budget != nullptr)
          ? workload_budget
          : ((exec_ctx != nullptr) ? exec_ctx->state.workload_budget.get()
                                   : nullptr);
  int64_t budget_last_clock_ns = 0;
  uint32_t budget_chunk_counter = 0;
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

  if (sample.tracker == nullptr) {
    sample.tracker = MakeStatsOperatorPool(exec_ctx);
    sample.reservation = TrackedReservation(sample.tracker.get());
  }

  // Extract NDV estimates first and immediately release all per-column
  // `distinct_keys` hash sets so Phase 2 MCV/histogram grouping reclaims 100%
  // of NDV memory up front.
  std::vector<uint64_t> resolved_ndvs(user_col_count, 0u);
  for (size_t c = 0; c < user_col_count; ++c) {
    ColumnStatsAccumulator& acc = sample.accs[c];
    if (!acc.distinct_capped) {
      resolved_ndvs[c] = static_cast<uint64_t>(acc.distinct_keys.size());
    } else {
      const uint64_t cap_ndv =
          (acc.distinct_at_cap > 0u) ? acc.distinct_at_cap : kMaxExactNdvSamples;
      const double scaled =
          static_cast<double>(cap_ndv) *
          (static_cast<double>(acc.non_null_count) /
           static_cast<double>(std::max<uint64_t>(1u, acc.non_null_at_cap)));
      const uint64_t est =
          (scaled >= static_cast<double>(acc.non_null_count))
              ? acc.non_null_count
              : static_cast<uint64_t>(std::llround(scaled));
      resolved_ndvs[c] = std::clamp(est, cap_ndv, acc.non_null_count);
    }
    acc.distinct_keys.clear();
    ankerl::unordered_dense::set<uint64_t>().swap(acc.distinct_keys);
    (void)SyncTrackedDelta(0u, &acc.tracked_distinct_bytes,
                           &sample.reservation);
  }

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
    cs.ndv = resolved_ndvs[c];

    cs.min_val = std::move(acc.min_val);
    cs.max_val = std::move(acc.max_val);

    const double non_null_frac = std::clamp(1.0 - cs.null_frac, 0.0, 1.0);
    if (Status st = BuildMcvAndHistogram(&acc, non_null_frac, cs.ndv, &cs,
                                         &sample.reservation);
        !st.ok()) {
      return st;
    }

    // Eagerly release per-column Phase 1 buffers and tracked bytes as each
    // column summary completes.
    acc.distinct_keys.clear();
    ankerl::unordered_dense::set<uint64_t>().swap(acc.distinct_keys);
    std::vector<Value>().swap(acc.sample);
    acc.min_key.clear();
    acc.min_key.shrink_to_fit();
    acc.max_key.clear();
    acc.max_key.shrink_to_fit();
    (void)SyncTrackedDelta(0u, &acc.tracked_distinct_bytes,
                           &sample.reservation);
    if (acc.tracked_sample_bytes > 0u) {
      sample.reservation.Release(acc.tracked_sample_bytes);
      acc.tracked_sample_bytes = 0u;
    }
    (void)SyncTrackedDelta(0u, &acc.tracked_minmax_bytes,
                           &sample.reservation);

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
    TrackedReservation ext_encode_res(sample.tracker.get());
    const uint64_t vec_bytes =
        static_cast<uint64_t>(sample.row_sample.size()) *
        (sizeof(std::vector<std::string>) +
         sample.ext_col_indices.size() * sizeof(std::string));
    if (Status st = ext_encode_res.TryAdd(vec_bytes); !st.ok()) {
      return st;
    }
    std::vector<std::vector<std::string>> encoded_sample(
        sample.row_sample.size(),
        std::vector<std::string>(sample.ext_col_indices.size()));

    for (size_t r = 0; r < sample.row_sample.size(); ++r) {
      if ((r % kAnalyzeCancelCheckStride) == 0) {
        if (Status st = CheckAnalyzeCancelled(exec_ctx, stop_flag); !st.ok()) {
          return st;
        }
      }
      uint64_t row_enc_bytes = 0u;
      for (size_t s = 0; s < sample.ext_col_indices.size(); ++s) {
        if (sample.row_sample[r].eligible[s] != 0) {
          KeyCodec::EncodeValueAsc(sample.row_sample[r].values[s],
                                   &encoded_sample[r][s]);
          row_enc_bytes += static_cast<uint64_t>(encoded_sample[r][s].capacity());
        }
      }
      if (row_enc_bytes > 0u) {
        if (Status st = ext_encode_res.TryAdd(row_enc_bytes); !st.ok()) {
          return st;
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
      if (effective_budget != nullptr) {
        effective_budget->OnBatchCheckpoint(/*rows_delta=*/0,
                                            /*spilled_now=*/false,
                                            &budget_last_clock_ns,
                                            &budget_chunk_counter);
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

  // Pre-encode summary bounds and build the O(1) column-id index immediately
  // so standalone callers (`AnalyzeSingleTable` / unit tests) receive cached
  // stats without an extra pass.
  stats.BuildEncodedCaches();

  sample.ReleaseTrackedMemory();
  return stats;
}

Result<TableStats> AnalyzeSingleTable(const Transaction& txn,
                                      const TableCatalogEntry& table,
                                      const ExecContext* exec_ctx,
                                      const std::atomic<bool>* stop_flag,
                                      QueryExecutionBudget* workload_budget) {
  auto sample_res =
      ScanAndSampleTable(txn, table, exec_ctx, stop_flag, workload_budget);
  if (!sample_res.ok()) {
    return sample_res.status();
  }
  return BuildTableStatsFromSample(table, std::move(sample_res.value()),
                                   exec_ctx, stop_flag, workload_budget);
}

Result<TableStats> RunTableAnalyzePass(Catalog& catalog, TxnManager& txn_mgr,
                                       const TableCatalogEntry& table,
                                       const AnalyzeRunOptions& opts) {
  // Register an RAII analyze scope strictly BEFORE `Begin()` so every commit
  // arriving while the `REPEATABLE READ` snapshot and Phase 2 build are in
  // flight is buffered into `pending_analyze_deltas` for linearizable handoff.
  AnalyzeStatsScope analyze_scope(catalog.stats_manager(), table.table_id);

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
  const uint64_t analyzed_read_ts = txn->read_ts();
  if (opts.out_txn_id != nullptr) {
    *opts.out_txn_id = txn->txn_id();
  }

  auto sample_res = ScanAndSampleTable(*txn, table, opts.exec_ctx,
                                       opts.stop_flag, opts.workload_budget);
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
      table, std::move(sample_res.value()), opts.exec_ctx, opts.stop_flag,
      opts.workload_budget);
  if (!stats_res.ok()) {
    return stats_res.status();
  }

  if (Status st = catalog.UpdateTableStats(stats_res.value(), observed_mods,
                                           opts.force_bump_version,
                                           opts.caller_txn, analyzed_read_ts);
      !st.ok()) {
    return st;
  }
  analyze_scope.Disarm();

  return stats_res;
}

}  // namespace rocksql
