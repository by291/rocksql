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
#include "common/base/hash_utils.hpp"
#include "common/types/jsonb_gin.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/vector.hpp"
#include "execution/expression_executor.hpp"
#include "execution/operators/epq_helpers.hpp"
#include "execution/scan/columnar_scan_session.hpp"
#include "execution/tuple_utils.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"
#include "storage/storage_access.hpp"
#include "txn/txn_iterator.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

// Cap exact per-column distinct-key tracking at 65,536 encoded keys so
// `ANALYZE` keeps bounded memory on high-cardinality columns while remaining
// exact up to 65,536 distinct values and extrapolating above that.
constexpr uint64_t kMaxExactNdvSamples = 65536;

// Number of disjoint byte-weighted range buckets requested when sampling
// large tables, and minimum raw scanned bytes per stopped bucket so every
// early-stopped bucket crosses multiple 16 KiB SST data blocks.
constexpr size_t kAnalyzeSampleBuckets = 16;
constexpr uint64_t kMinBucketScanRawBytes = 64ULL * 1024ULL;

// Periodic cancellation & shutdown poll interval during the MVCC table scan
// and Phase 2 row-sample encoding.
constexpr uint64_t kAnalyzeCancelCheckStride = 1024;

// Bounded structural JSONB reservoir parameters (independent of the 1 KiB
// scalar value-summary cap so realistic multi-KiB JSON documents are analyzed).
constexpr size_t kJsonbAnalyzeSampleDocs = 4096;
constexpr size_t kMaxJsonbStatDocBytes = 64 * 1024;
constexpr size_t kMaxJsonbStatKeyBytes = 256;
constexpr size_t kMaxJsonbStatTopEntries = 128;
constexpr uint64_t kJsonbColReservoirSoftBytes = 16ULL * 1024ULL * 1024ULL;

// Forward declaration for cooperative cancellation inside Phase 2 JSONB
// reservoir extraction.
Status CheckAnalyzeCancelled(const ExecContext* exec_ctx,
                             const std::atomic<bool>* stop_flag);

// Computes compact structural `JsonbColumnStats` off-snapshot from `acc->jsonb_docs`
// and immediately releases the reservoir buffers.
Result<std::optional<JsonbColumnStats>> BuildJsonbColumnStatsFromReservoir(
    ColumnStatsAccumulator* acc, TrackedReservation* reservation,
    const ExecContext* exec_ctx, const std::atomic<bool>* stop_flag) {
  if (acc->jsonb_docs.empty()) {
    return std::optional<JsonbColumnStats>{std::nullopt};
  }

  auto release_jsonb_bufs = [&]() {
    acc->jsonb_docs.clear();
    acc->jsonb_docs.shrink_to_fit();
    if (acc->tracked_jsonb_bytes > 0u) {
      reservation->Release(acc->tracked_jsonb_bytes);
      acc->tracked_jsonb_bytes = 0u;
    }
  };

  const uint64_t n_docs = static_cast<uint64_t>(acc->jsonb_docs.size());
  ankerl::unordered_dense::map<std::string, uint64_t, TransparentStringHash,
                               std::equal_to<>>
      key_doc_counts;
  ankerl::unordered_dense::map<uint64_t, uint64_t> path_doc_counts;

  std::vector<std::string> top_keys_buf;
  std::vector<uint64_t> path_hashes_buf;
  std::vector<std::string> gin_keys_buf;
  uint64_t total_gin_keys = 0;

  for (size_t i = 0; i < acc->jsonb_docs.size(); ++i) {
    if ((i & 255u) == 0u) {
      if (Status st = CheckAnalyzeCancelled(exec_ctx, stop_flag); !st.ok()) {
        release_jsonb_bufs();
        return st;
      }
    }
    const std::string& bin = acc->jsonb_docs[i];
    jsonb::ExtractJsonbTopLevelExistsKeys(bin, kMaxJsonbStatKeyBytes,
                                          &top_keys_buf);
    for (const std::string& k : top_keys_buf) {
      ++key_doc_counts[k];
    }

    jsonb::ExtractJsonbPathLeafHashes(bin, &path_hashes_buf);
    for (uint64_t h : path_hashes_buf) {
      ++path_doc_counts[h];
    }

    jsonb::ExtractGinKeys(GinOpClassKind::JSONB_OPS, bin, &gin_keys_buf);
    total_gin_keys += static_cast<uint64_t>(gin_keys_buf.size());
  }

  // Release raw document buffers as soon as counts are aggregated.
  release_jsonb_bufs();

  const double denom = static_cast<double>(n_docs);
  JsonbColumnStats js;
  js.sampled_docs = n_docs;
  js.avg_keys_per_doc = static_cast<double>(total_gin_keys) / denom;

  // Retain Top-128 top-level keys by descending document frequency, then sort
  // lexicographically by `key` for O(log 128) binary-search probes in CBO.
  std::vector<JsonbKeyFreq> keys_all;
  keys_all.reserve(key_doc_counts.size());
  for (const auto& [k, cnt] : key_doc_counts) {
    keys_all.push_back(JsonbKeyFreq{k, static_cast<double>(cnt) / denom});
  }
  if (keys_all.size() > kMaxJsonbStatTopEntries) {
    std::nth_element(
        keys_all.begin(), keys_all.begin() + kMaxJsonbStatTopEntries,
        keys_all.end(), [](const JsonbKeyFreq& a, const JsonbKeyFreq& b) {
          return (a.freq != b.freq) ? (a.freq > b.freq) : (a.key < b.key);
        });
    keys_all.resize(kMaxJsonbStatTopEntries);
  }
  double min_top_key_freq = 1.0;
  for (const JsonbKeyFreq& kf : keys_all) {
    min_top_key_freq = std::min(min_top_key_freq, kf.freq);
  }
  std::sort(keys_all.begin(), keys_all.end(),
            [](const JsonbKeyFreq& a, const JsonbKeyFreq& b) {
              return a.key < b.key;
            });
  js.top_keys = std::move(keys_all);
  js.default_unseen_key_freq =
      std::clamp(0.5 / denom, 1e-4, std::max(1e-4, min_top_key_freq * 0.5));

  // Retain Top-128 `jsonb_path_ops` leaf hashes by descending frequency, then
  // sort ascending by `path_hash` for O(log 128) binary-search probes in CBO.
  std::vector<JsonbPathValFreq> paths_all;
  paths_all.reserve(path_doc_counts.size());
  for (const auto& [h, cnt] : path_doc_counts) {
    paths_all.push_back(JsonbPathValFreq{h, static_cast<double>(cnt) / denom});
  }
  if (paths_all.size() > kMaxJsonbStatTopEntries) {
    std::nth_element(paths_all.begin(),
                     paths_all.begin() + kMaxJsonbStatTopEntries,
                     paths_all.end(),
                     [](const JsonbPathValFreq& a, const JsonbPathValFreq& b) {
                       return (a.freq != b.freq) ? (a.freq > b.freq)
                                                 : (a.path_hash < b.path_hash);
                     });
    paths_all.resize(kMaxJsonbStatTopEntries);
  }
  double min_top_path_freq = 1.0;
  for (const JsonbPathValFreq& pf : paths_all) {
    min_top_path_freq = std::min(min_top_path_freq, pf.freq);
  }
  std::sort(paths_all.begin(), paths_all.end(),
            [](const JsonbPathValFreq& a, const JsonbPathValFreq& b) {
              return a.path_hash < b.path_hash;
            });
  js.top_path_vals = std::move(paths_all);
  js.default_unseen_path_val_freq =
      std::clamp(0.5 / denom, 1e-4, std::max(1e-4, min_top_path_freq * 0.5));

  return std::optional<JsonbColumnStats>(std::move(js));
}

// PostgreSQL `analyze.c` / `mvdistinct.c` Haas-Stokes NDV estimator:
//   D_hat = clamp(round(n * d / (n - f1 + f1 * (n / N))), d, N)
// where `n` is non-NULL sample size, `d` is distinct values observed in the
// sample, `f1` is the count of singleton values (occurring exactly once in the
// sample), and `N >= n` is the estimated non-NULL population size.
[[nodiscard]] uint64_t ComputeHaasStokesNdv(uint64_t n, uint64_t d, uint64_t f1,
                                            uint64_t N) noexcept {
  if (n == 0u || d == 0u) {
    return 0u;
  }

  const uint64_t pop = std::max(N, std::max(n, d));
  if (n >= pop) {
    return std::min(d, pop);
  }

  const double n_d = static_cast<double>(n);
  const double d_d = static_cast<double>(d);
  const double f1_d = static_cast<double>(std::min(f1, d));
  const double N_d = static_cast<double>(pop);
  const double denom = (n_d - f1_d) + f1_d * (n_d / N_d);
  const double est = (denom > 0.0) ? ((n_d * d_d) / denom) : N_d;

  if (!std::isfinite(est) || est >= N_d) {
    return pop;
  }
  const uint64_t est_u =
      (est <= 0.0) ? d : static_cast<uint64_t>(std::llround(est));
  return std::clamp(est_u, d, pop);
}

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
    case TypeId::JSONPATH:
    case TypeId::VECTOR:
    case TypeId::GEOMETRY:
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
    case TypeId::JSONPATH:
      return std::min<uint64_t>(kMaxSingleValueWidth, val.GetJsonpath().size());
    case TypeId::VECTOR:
      return std::min<uint64_t>(kMaxSingleValueWidth,
                                val.GetVectorBytes().size());
    case TypeId::GEOMETRY:
      return std::min<uint64_t>(kMaxSingleValueWidth,
                                val.GetGeometryBytes().size());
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
    return std::make_unique<OperatorMemoryPool>(ctx->state.query_memory_pool,
                                                /*work_mem_bytes=*/0u,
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

[[nodiscard]] uint64_t EstimateDistinctMapBytes(
    const ankerl::unordered_dense::map<uint64_t, uint8_t>& map) noexcept {
  if (map.empty() && map.bucket_count() == 0u &&
      map.values().capacity() == 0u) {
    return 0u;
  }
  using ValueType = ankerl::unordered_dense::map<uint64_t, uint8_t>::value_type;
  return static_cast<uint64_t>(map.values().capacity() * sizeof(ValueType) +
                               map.bucket_count() * 8u);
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
[[nodiscard]] bool TryPrepareSampleAppend(std::vector<ElemT>* vec,
                                          uint64_t elem_heap_bytes,
                                          uint64_t soft_budget, size_t max_rows,
                                          TrackedReservation* res,
                                          uint64_t* tracked_bytes,
                                          bool* out_capped, bool* out_oom) {
  *out_capped = false;
  *out_oom = false;

  if (!vec->empty() && res->reserved_bytes() + elem_heap_bytes >= soft_budget) {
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

  for (auto& i : sample) {
    Value val = std::move(i);
    i = Value();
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
      const uint64_t dup_bytes =
          static_cast<uint64_t>(sizeof(GroupedSampleEntry) + e.enc_key.size());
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
      if (grouped[i].count >= 2 && static_cast<double>(grouped[i].count) >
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

  const size_t bucket_count =
      std::min<size_t>({kMaxHistogramBuckets, distinct_rem,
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
                                const std::string& enc_key, bool is_null) {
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
// Haas-Stokes estimator (`src/backend/statistics/mvdistinct.c`) when sampled.
void BuildMultiColNdistinct(
    const std::vector<uint32_t>& stat_col_ids,
    const std::vector<size_t>& stat_slots,
    const std::vector<RowReservoirEntry>& row_sample,
    const std::vector<std::vector<std::string>>& encoded_sample,
    uint64_t total_row_count, bool is_sampled,
    std::vector<NdistinctEntry>* out) {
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
  std::sort(masks.begin(), masks.end(), [](const auto& a, const auto& b) {
    if (a.first != b.first)
      return a.first < b.first;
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

    // Track per-tuple occurrence counts capped at `2` (`1` = singleton, `2` =
    // repeated) in a compact hash map bounded by `kMaxExactNdvSamples`.
    ankerl::unordered_dense::map<uint64_t, uint8_t> counts;
    counts.reserve(std::min<size_t>(sample_n, 4096));
    uint64_t non_null_sample = 0;
    bool distinct_capped = false;
    uint64_t distinct_at_cap = 0;
    uint64_t non_null_at_cap = 0;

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
      if (distinct_capped) {
        continue;
      }

      tuple_key.clear();
      for (size_t slot : sub_slots) {
        tuple_key.append(encoded_sample[r][slot]);
      }

      const uint64_t tuple_hash = HashBytes64(tuple_key);
      auto [it, inserted] = counts.emplace(tuple_hash, uint8_t{1});
      if (!inserted) {
        if (it->second < 2u) {
          it->second = 2u;
        }
      } else if (counts.size() >= kMaxExactNdvSamples) {
        distinct_capped = true;
        distinct_at_cap = kMaxExactNdvSamples;
        non_null_at_cap = non_null_sample;
        counts.clear();
      }
    }

    if (non_null_sample == 0 || (!distinct_capped && counts.empty())) {
      continue;
    }

    const double n_d = static_cast<double>(non_null_sample);
    const double N_d =
        std::max(n_d, std::round(static_cast<double>(total_row_count) *
                                 (n_d / static_cast<double>(sample_n))));
    const uint64_t N_u = static_cast<uint64_t>(N_d);

    uint64_t ndv = 0;
    if (distinct_capped) {
      const double scaled =
          static_cast<double>(distinct_at_cap) *
          (N_d / static_cast<double>(std::max<uint64_t>(1u, non_null_at_cap)));
      const uint64_t est_u = (!std::isfinite(scaled) || scaled >= N_d)
                                 ? N_u
                                 : static_cast<uint64_t>(std::llround(scaled));
      ndv = std::clamp(est_u, distinct_at_cap, N_u);
    } else {
      const uint64_t d = static_cast<uint64_t>(counts.size());
      if (is_sampled || sample_n < total_row_count) {
        uint64_t f1 = 0;
        for (const auto& [hash, cnt] : counts) {
          (void)hash;
          if (cnt == 1u) {
            ++f1;
          }
        }
        ndv = ComputeHaasStokesNdv(non_null_sample, d, f1, N_u);
      } else {
        ndv = d;
      }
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
              if (a.degree != b.degree)
                return a.degree > b.degree;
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
              if (a.count != b.count)
                return a.count > b.count;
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

// Feeds one evaluated `Value` (from either a base table column or an
// expression index key) into `acc`, updating null/non-null counts, byte width,
// canonical min/max, exact/capped NDV hash set, and Vitter Algorithm R
// reservoir sample under `reservation`.
[[nodiscard]] Status AccumulateSingleColumnValue(
    const Value& val, ColumnStatsAccumulator* acc, std::string* encoded_key,
    std::mt19937_64* rng, uint64_t reservoir_soft_budget,
    TrackedReservation* reservation) {
  if (val.IsNull()) {
    ++acc->null_count;
    return Status::Ok();
  }

  ++acc->non_null_count;
  acc->total_width_bytes += EstimateValueByteWidth(val);
  encoded_key->clear();
  // Non-orderable columns (`JSONPATH`, `JSONPATH[]`, or `STRUCT` containing
  // `JSONPATH`) have no MemComparable key encoding or min/max/NDV/MCV summary;
  // skip key encoding while still preserving `null_frac` and `avg_width`.
  if (!val.Type().IsOrderable()) {
    return Status::Ok();
  }

  KeyCodec::EncodeValueAsc(val, encoded_key);

  if (val.Type().id != TypeId::GEOMETRY) {
    if (!acc->has_min_max) {
      acc->min_key = *encoded_key;
      acc->max_key = *encoded_key;
      acc->min_val = val;
      acc->max_val = val;
      acc->has_min_max = true;
      if (Status st = SyncTrackedDelta(EstimateMinMaxBytes(*acc),
                                       &acc->tracked_minmax_bytes, reservation);
          !st.ok()) {
        return st;
      }
    } else {
      bool mm_changed = false;
      if (*encoded_key < acc->min_key) {
        acc->min_key = *encoded_key;
        acc->min_val = val;
        mm_changed = true;
      }
      if (*encoded_key > acc->max_key) {
        acc->max_key = *encoded_key;
        acc->max_val = val;
        mm_changed = true;
      }
      if (mm_changed) {
        if (Status st =
                SyncTrackedDelta(EstimateMinMaxBytes(*acc),
                                 &acc->tracked_minmax_bytes, reservation);
            !st.ok()) {
          return st;
        }
      }
    }
  }

  if (!acc->distinct_capped) {
    const uint64_t key_hash = HashBytes64(*encoded_key);
    auto [it, inserted] = acc->distinct_keys.emplace(key_hash, uint8_t{1});
    if (!inserted) {
      if (it->second < 2u) {
        it->second = 2u;
      }
    } else {
      const size_t cur_cnt = acc->distinct_keys.size();
      if (cur_cnt >= kMaxExactNdvSamples) {
        acc->distinct_capped = true;
        acc->distinct_at_cap = kMaxExactNdvSamples;
        acc->non_null_at_cap = acc->non_null_count;
        acc->distinct_keys.clear();
        ankerl::unordered_dense::map<uint64_t, uint8_t>().swap(
            acc->distinct_keys);
        (void)SyncTrackedDelta(0u, &acc->tracked_distinct_bytes, reservation);
      } else {
        Status st =
            SyncTrackedDelta(EstimateDistinctMapBytes(acc->distinct_keys),
                             &acc->tracked_distinct_bytes, reservation);
        if (!st.ok()) {
          acc->distinct_capped = true;
          acc->distinct_at_cap =
              static_cast<uint64_t>(std::max<size_t>(1u, cur_cnt - 1u));
          acc->non_null_at_cap = std::max<uint64_t>(1u, acc->non_null_count);
          acc->distinct_keys.clear();
          ankerl::unordered_dense::map<uint64_t, uint8_t>().swap(
              acc->distinct_keys);
          (void)SyncTrackedDelta(0u, &acc->tracked_distinct_bytes, reservation);
        }
      }
    }
  }

  // Route `GEOMETRY` into the dedicated 2D grid collector and skip 1D sample
  // copying while keeping `null_count`, `avg_width`, and `ndv` above.
  if (val.Type().id == TypeId::GEOMETRY) {
    if (acc->spatial_acc != nullptr) {
      acc->spatial_acc->Observe(val.GetGeometryBytes(), reservation);
    }
    return Status::Ok();
  }

  // Feed eligible non-NULL values into Vitter's Algorithm R reservoir,
  // adaptively freezing target sample size `M` if memory pool headroom runs
  // tight while preserving uniform `M / summary_seen` sampling.
  if (IsEligibleForValueSummary(val)) {
    ++acc->summary_seen;
    if (!acc->sample_capped && acc->sample.size() < kAnalyzeSampleRows) {
      const uint64_t val_heap = EstimateValueHeapBytes(val);
      bool capped = false;
      bool oom = false;
      if (TryPrepareSampleAppend(&acc->sample, val_heap, reservoir_soft_budget,
                                 kAnalyzeSampleRows, reservation,
                                 &acc->tracked_sample_bytes, &capped, &oom)) {
        acc->sample.push_back(val);
      } else if (oom) {
        return Status::Error(
            SqlState::OUT_OF_MEMORY,
            "StatsAnalyzer memory pool exhausted buffering sample");
      } else if (capped) {
        acc->sample_capped = true;
      }
    } else if (acc->sample_capped || acc->sample.size() >= kAnalyzeSampleRows) {
      const size_t cap_rows = acc->sample.size();
      if (cap_rows > 0u) {
        std::uniform_int_distribution<uint64_t> dist(0, acc->summary_seen - 1);
        const uint64_t slot = dist(*rng);
        if (slot < cap_rows) {
          const size_t idx = static_cast<size_t>(slot);
          const uint64_t old_heap = EstimateValueHeapBytes(acc->sample[idx]);
          const uint64_t new_heap = EstimateValueHeapBytes(val);
          bool replace_ok = true;
          if (new_heap > old_heap) {
            const uint64_t add = new_heap - old_heap;
            if (reservation->TryAdd(add).ok()) {
              acc->tracked_sample_bytes += add;
            } else {
              replace_ok = false;
            }
          } else if (old_heap > new_heap) {
            const uint64_t sub = old_heap - new_heap;
            const uint64_t rel = std::min(sub, acc->tracked_sample_bytes);
            reservation->Release(rel);
            acc->tracked_sample_bytes -= rel;
          }
          if (replace_ok) {
            acc->sample[idx] = val;
          }
        }
      }
    }
  }

  // Dedicated bounded reservoir for `TypeId::JSONB` documents up to 64 KiB
  // (completely independent of the 1 KiB scalar value-summary cap).
  if (val.Type().id == TypeId::JSONB) {
    const std::string& bin = val.GetJsonb();
    if (!bin.empty() && bin.size() <= kMaxJsonbStatDocBytes) {
      ++acc->jsonb_seen;
      const uint64_t doc_bytes =
          static_cast<uint64_t>(sizeof(std::string) + bin.size());
      if (!acc->jsonb_sample_capped &&
          acc->jsonb_docs.size() < kJsonbAnalyzeSampleDocs) {
        if (acc->tracked_jsonb_bytes + doc_bytes <=
                kJsonbColReservoirSoftBytes &&
            reservation->TryAdd(doc_bytes).ok()) {
          acc->tracked_jsonb_bytes += doc_bytes;
          acc->jsonb_docs.push_back(bin);
        } else {
          acc->jsonb_sample_capped = true;
        }
      } else if (!acc->jsonb_docs.empty()) {
        std::uniform_int_distribution<uint64_t> dist(0, acc->jsonb_seen - 1);
        const uint64_t slot = dist(*rng);
        if (slot < acc->jsonb_docs.size()) {
          const size_t idx = static_cast<size_t>(slot);
          const uint64_t old_bytes = static_cast<uint64_t>(
              sizeof(std::string) + acc->jsonb_docs[idx].size());
          bool replace_ok = true;
          if (doc_bytes > old_bytes) {
            const uint64_t add = doc_bytes - old_bytes;
            if (acc->tracked_jsonb_bytes + add <= kJsonbColReservoirSoftBytes &&
                reservation->TryAdd(add).ok()) {
              acc->tracked_jsonb_bytes += add;
            } else {
              replace_ok = false;
            }
          } else if (old_bytes > doc_bytes) {
            const uint64_t sub = old_bytes - doc_bytes;
            const uint64_t rel = std::min(sub, acc->tracked_jsonb_bytes);
            reservation->Release(rel);
            acc->tracked_jsonb_bytes -= rel;
          }
          if (replace_ok) {
            acc->jsonb_docs[idx] = bin;
          }
        }
      }
    }
  }
  return Status::Ok();
}

// Extracts an NDV estimate from `acc` and immediately releases its Phase 1
// `distinct_keys` hash map so Phase 2 grouping can reuse that memory budget.
[[nodiscard]] uint64_t ExtractAndReleaseNdv(ColumnStatsAccumulator* acc,
                                            bool is_sampled,
                                            double scale_factor,
                                            TrackedReservation* reservation) {
  const uint64_t est_non_null =
      (is_sampled && acc->non_null_count > 0u)
          ? std::max<uint64_t>(acc->non_null_count,
                               static_cast<uint64_t>(std::llround(
                                   static_cast<double>(acc->non_null_count) *
                                   std::max(1.0, scale_factor))))
          : acc->non_null_count;

  uint64_t resolved_ndv = 0u;
  if (!acc->distinct_capped) {
    const uint64_t d = static_cast<uint64_t>(acc->distinct_keys.size());
    if (is_sampled && acc->non_null_count > 0u && d > 0u) {
      uint64_t f1 = 0u;
      for (const auto& [hash, cnt] : acc->distinct_keys) {
        (void)hash;
        if (cnt == 1u) {
          ++f1;
        }
      }
      resolved_ndv =
          ComputeHaasStokesNdv(acc->non_null_count, d, f1, est_non_null);
    } else {
      resolved_ndv = d;
    }
  } else {
    const uint64_t cap_ndv = (acc->distinct_at_cap > 0u) ? acc->distinct_at_cap
                                                         : kMaxExactNdvSamples;
    const double scaled =
        static_cast<double>(cap_ndv) *
        (static_cast<double>(est_non_null) /
         static_cast<double>(std::max<uint64_t>(1u, acc->non_null_at_cap)));
    const uint64_t est =
        (!std::isfinite(scaled) || scaled >= static_cast<double>(est_non_null))
            ? est_non_null
            : static_cast<uint64_t>(std::llround(scaled));
    resolved_ndv = std::clamp(est, cap_ndv, std::max(cap_ndv, est_non_null));
  }

  acc->distinct_keys.clear();
  ankerl::unordered_dense::map<uint64_t, uint8_t>().swap(acc->distinct_keys);
  (void)SyncTrackedDelta(0u, &acc->tracked_distinct_bytes, reservation);
  return resolved_ndv;
}

// Finalizes one `ColumnStats` summary from `acc` and eagerly releases all
// remaining Phase 1 buffers on `acc`.
[[nodiscard]] Result<ColumnStats> FinalizeColumnStatsFromAccum(
    ColumnStatsAccumulator* acc, uint32_t col_id, LogicalType col_type,
    uint64_t denom_rows, uint64_t resolved_ndv, TrackedReservation* reservation,
    const ExecContext* exec_ctx, const std::atomic<bool>* stop_flag) {
  ColumnStats cs;
  cs.col_id = col_id;
  cs.null_frac = (denom_rows == 0u)
                     ? 0.0
                     : std::clamp(static_cast<double>(acc->null_count) /
                                      static_cast<double>(denom_rows),
                                  0.0, 1.0);
  cs.ndv = resolved_ndv;
  cs.min_val = std::move(acc->min_val);
  cs.max_val = std::move(acc->max_val);

  const double non_null_frac = std::clamp(1.0 - cs.null_frac, 0.0, 1.0);
  if (col_type.id != TypeId::GEOMETRY) {
    if (Status st =
            BuildMcvAndHistogram(acc, non_null_frac, cs.ndv, &cs, reservation);
        !st.ok()) {
      return st;
    }
  }

  if (col_type.id == TypeId::JSONB && !acc->jsonb_docs.empty()) {
    auto js_res = BuildJsonbColumnStatsFromReservoir(acc, reservation, exec_ctx,
                                                     stop_flag);
    if (!js_res.ok()) {
      return js_res.status();
    }
    cs.jsonb_stats = std::move(js_res).value();
  }

  if (col_type.id == TypeId::GEOMETRY && acc->spatial_acc != nullptr) {
    cs.spatial_stats = acc->spatial_acc->Finalize(reservation);
    acc->spatial_acc.reset();
  }

  acc->distinct_keys.clear();
  ankerl::unordered_dense::map<uint64_t, uint8_t>().swap(acc->distinct_keys);
  std::vector<Value>().swap(acc->sample);
  acc->min_key.clear();
  acc->min_key.shrink_to_fit();
  acc->max_key.clear();
  acc->max_key.shrink_to_fit();
  (void)SyncTrackedDelta(0u, &acc->tracked_distinct_bytes, reservation);
  if (acc->tracked_sample_bytes > 0u) {
    reservation->Release(acc->tracked_sample_bytes);
    acc->tracked_sample_bytes = 0u;
  }
  (void)SyncTrackedDelta(0u, &acc->tracked_minmax_bytes, reservation);

  if (acc->non_null_count > 0) {
    const double avg = static_cast<double>(acc->total_width_bytes) /
                       static_cast<double>(acc->non_null_count);
    cs.avg_width = static_cast<int32_t>(
        std::clamp<int64_t>(std::llround(avg), 1, 1LL << 20));
  } else {
    cs.avg_width = DefaultTypeWidthBytes(col_type);
  }

  return cs;
}

}  // namespace

Result<TableAnalyzeSample> ScanAndSampleTable(
    const Transaction& txn, const TableCatalogEntry& table,
    const ExecContext* exec_ctx, const std::atomic<bool>* stop_flag,
    QueryExecutionBudget* workload_budget,
    std::optional<uint64_t> sampling_threshold_bytes,
    std::span<const CompiledAnalyzeIndexSpec> compiled_index_specs) {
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
  const size_t user_col_count = (table.has_hidden_rowid && total_cols > 0)
                                    ? (total_cols - 1)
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

  const uint64_t effective_threshold =
      sampling_threshold_bytes.has_value()
          ? *sampling_threshold_bytes
          : ((exec_ctx != nullptr)
                 ? exec_ctx->config.analyze_sampling_threshold_bytes
                 : DbConfig::kDefaultAnalyzeSamplingThresholdBytes);

  const std::string table_prefix = KeyCodec::EncodeTablePrefix(read_sid);
  const std::string table_prefix_end = KeyCodec::PrefixUpperBound(table_prefix);

  TableSamplePlan plan;
  if (StorageAccess* storage = txn.storage_access(); storage != nullptr) {
    plan = storage->PlanTableSampleRanges(read_sid, kAnalyzeSampleBuckets,
                                          effective_threshold);
  }
  if (plan.ranges.empty()) {
    plan.is_sampled = false;
    plan.estimated_sampling_fraction = 1.0;
    plan.ranges.emplace_back(table_prefix, table_prefix_end);
  }

  TableAnalyzeSample out;
  out.tracker = MakeStatsOperatorPool(exec_ctx);
  out.reservation = TrackedReservation(out.tracker.get());
  out.table_id = table.table_id;
  out.user_col_count = user_col_count;
  out.is_sampled = plan.is_sampled;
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
  for (size_t c = 0; c < user_col_count; ++c) {
    if (table.columns[c].type.id == TypeId::GEOMETRY) {
      out.accs[c].spatial_acc = std::make_unique<SpatialStatsAccumulator>(
          table.table_id, table.columns[c].col_id);
    }
  }

  // Initialize per-index accumulators for expression and partial indexes
  // (1-to-1 with `compiled_index_specs`).
  std::vector<LogicalType> user_schema_types;
  DataChunk reusable_eval_chunk;
  if (!compiled_index_specs.empty()) {
    user_schema_types.reserve(user_col_count);
    for (size_t i = 0; i < user_col_count; ++i) {
      user_schema_types.push_back(table.columns[i].type);
    }
    out.index_accs.reserve(compiled_index_specs.size());
    for (const CompiledAnalyzeIndexSpec& spec : compiled_index_specs) {
      IndexStatsAccumulator iacc;
      iacc.index_id = spec.index_id;
      iacc.expr_keys.reserve(spec.expr_keys.size());
      for (const CompiledAnalyzeIndexSpec::ExprKey& ek : spec.expr_keys) {
        IndexStatsAccumulator::ExprKeyAccum eka;
        eka.key_pos = ek.key_pos;
        eka.type = ek.type;
        iacc.expr_keys.push_back(std::move(eka));
      }
      out.index_accs.push_back(std::move(iacc));
    }
  }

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

  // Per-bucket scan caps for sampled tables (`!plan.is_sampled` scans its
  // single full range `[prefix, prefix_end)` to exhaustion with 100% exact
  // row counts). When sampled, each bucket scans at least `max_rows_per_bucket`
  // rows AND continues until accumulating `kMinBucketScanRawBytes` (64 KiB) or
  // `hard_cap_per_bucket` (`4x`) so stopped buckets cross multiple 16 KiB SST
  // data blocks for accurate RocksDB range-size estimation.
  const uint64_t max_rows_per_bucket =
      plan.is_sampled
          ? std::max<uint64_t>(
                64u,
                static_cast<uint64_t>(kAnalyzeSampleRows /
                                      std::max<size_t>(1u, plan.ranges.size())))
          : std::numeric_limits<uint64_t>::max();
  const uint64_t hard_cap_per_bucket =
      plan.is_sampled ? (max_rows_per_bucket * 4u)
                      : std::numeric_limits<uint64_t>::max();

  std::vector<KeyRangeSpec> actual_scanned_subranges;
  if (plan.is_sampled) {
    actual_scanned_subranges.reserve(plan.ranges.size());
  }
  uint64_t total_raw_scanned_bytes = 0u;

  auto accumulate_scanned_row = [&](std::span<const Value> row_vals) -> Status {
    for (size_t c = 0; c < user_col_count; ++c) {
      if (Status st = AccumulateSingleColumnValue(
              row_vals[c], &out.accs[c], &encoded_key, &rng,
              reservoir_soft_budget, &out.reservation);
          !st.ok()) {
        return st;
      }
    }

    if (!compiled_index_specs.empty()) {
      detail::PopulateOneRowChunk(
          user_schema_types,
          std::span<const Value>(row_vals.data(), user_col_count),
          &reusable_eval_chunk);
      for (size_t ii = 0; ii < compiled_index_specs.size(); ++ii) {
        const CompiledAnalyzeIndexSpec& spec = compiled_index_specs[ii];
        IndexStatsAccumulator& iacc = out.index_accs[ii];
        if (spec.predicate != nullptr) {
          Vector pred_vec(LogicalType{TypeId::BOOLEAN}, 1);
          if (Status st = ExpressionExecutor::Evaluate(
                  *spec.predicate, reusable_eval_chunk, &pred_vec, exec_ctx);
              !st.ok()) {
            return st;
          }
          if (pred_vec.IsNull(0) || !pred_vec.GetBool(0)) {
            continue;
          }
        }

        ++iacc.matched_rows;
        for (size_t ki = 0; ki < spec.expr_keys.size(); ++ki) {
          const CompiledAnalyzeIndexSpec::ExprKey& ek = spec.expr_keys[ki];
          if (ek.expr == nullptr) {
            continue;
          }
          Vector key_vec(ek.type, 1);
          if (Status st = ExpressionExecutor::Evaluate(
                  *ek.expr, reusable_eval_chunk, &key_vec, exec_ctx);
              !st.ok()) {
            return st;
          }
          const Value key_val = key_vec.GetValue(0);
          if (Status st = AccumulateSingleColumnValue(
                  key_val, &iacc.expr_keys[ki].acc, &encoded_key, &rng,
                  reservoir_soft_budget, &out.reservation);
              !st.ok()) {
            return st;
          }
        }
      }
    }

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

      if (!out.row_sample_capped &&
          out.row_sample.size() < kAnalyzeSampleRows) {
        RowReservoirEntry entry = make_row_entry();
        const uint64_t entry_bytes = EstimateRowReservoirEntryBytes(entry);
        bool capped = false;
        bool oom = false;
        if (TryPrepareSampleAppend(
                &out.row_sample, entry_bytes, reservoir_soft_budget,
                kAnalyzeSampleRows, &out.reservation,
                &out.tracked_row_sample_bytes, &capped, &oom)) {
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
          std::uniform_int_distribution<uint64_t> dist(0, out.rows_scanned - 1);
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
    return Status::Ok();
  };

  // Authoritative PAX tables (both cold tiered partitions and `APPEND_ONLY`
  // `USING pax` tables) scan merged `.pax` + `S_patch`/`S_stage` rows directly
  // via `ColumnarScanSession`.
  if (table.IsAuthoritativePax()) {
    if (exec_ctx == nullptr || exec_ctx->services.columnar_manager == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "ScanAndSampleTable: ColumnarManager unavailable for authoritative "
          "PAX table");
    }
    plan.is_sampled = false;
    TableScanRequest req;
    req.table = std::make_shared<TableCatalogEntry>(table);
    req.projected_col_indices = projected_cols;
    req.txn = &txn;
    req.memory_pool = exec_ctx->services.memory_pool;
    req.workload_budget = exec_ctx->state.workload_budget;
    req.activity = exec_ctx->services.activity;
    req.cancel_flag = stop_flag;

    ColumnarScanSession scan(exec_ctx->services.columnar_manager);
    if (Status st = scan.Open(req); !st.ok()) {
      return st;
    }
    if (Status st = scan.OpenWorker(0, 1); !st.ok()) {
      scan.Close();
      return st;
    }

    DataChunk chunk;
    std::vector<Value> row_vals(projected_cols.size());
    Status cold_st = Status::Ok();
    for (;;) {
      cold_st = scan.NextChunk(0, &chunk);
      if (!cold_st.ok() || chunk.size() == 0) {
        break;
      }
      for (size_t r = 0; r < chunk.size(); ++r) {
        if ((out.rows_scanned % kAnalyzeCancelCheckStride) == 0) {
          cold_st = CheckAnalyzeCancelled(exec_ctx, stop_flag);
          if (!cold_st.ok()) {
            break;
          }
        }
        for (size_t c = 0; c < projected_cols.size(); ++c) {
          row_vals[c] = chunk.data(c).GetValue(r);
        }
        ++out.rows_scanned;
        cold_st = accumulate_scanned_row(row_vals);
        if (!cold_st.ok()) {
          break;
        }
      }
      if (!cold_st.ok()) {
        break;
      }
    }
    scan.CloseWorker(0);
    scan.Close();
    if (!cold_st.ok()) {
      return cold_st;
    }
  } else {
    // Unified single-path scan loop across all planned ranges (`1` full range
    // for small tables; `K` disjoint byte-weighted buckets for sampled tables).
    const SessionActivity* activity =
        (exec_ctx != nullptr) ? exec_ctx->services.activity : nullptr;
    for (const auto& [range_lo, range_hi] : plan.ranges) {
      std::unique_ptr<TxnIterator> iter =
          txn.ScanRange(range_lo, range_hi, ScanDirection::FORWARD,
                        kOlapScanReadOptions, activity);
      if (!iter) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "ScanAndSampleTable failed to open MVCC range iterator");
      }

      uint64_t bucket_rows = 0u;
      uint64_t bucket_raw_bytes = 0u;
      bool stopped_early = false;
      std::string last_scanned_key;
      TxnToastResolver toast_resolver(&txn, /*include_statement=*/false,
                                      kOlapScanReadOptions);

      for (; iter->Valid(); iter->Next()) {
        if (plan.is_sampled && bucket_rows >= max_rows_per_bucket &&
            (bucket_raw_bytes >= kMinBucketScanRawBytes ||
             bucket_rows >= hard_cap_per_bucket)) {
          stopped_early = true;
          break;
        }

        if ((out.rows_scanned % kAnalyzeCancelCheckStride) == 0) {
          if (Status st = CheckAnalyzeCancelled(exec_ctx, stop_flag);
              !st.ok()) {
            return st;
          }
          if (effective_budget != nullptr && out.rows_scanned > 0) {
            effective_budget->OnBatchCheckpoint(
                kAnalyzeCancelCheckStride, /*spilled_now=*/false,
                &budget_last_clock_ns, &budget_chunk_counter);
          }
        }

        auto decoded = DecodeTableRow(table, iter->Value(), full_schema,
                                      projected_cols, &toast_resolver);
        if (!decoded.ok()) {
          return decoded.status();
        }

        ++out.rows_scanned;
        ++bucket_rows;
        if (plan.is_sampled) {
          const std::string_view lk = iter->LogicalKey();
          const std::string_view val = iter->Value();
          const uint64_t entry_bytes =
              static_cast<uint64_t>(lk.size() + val.size() + sizeof(uint64_t));
          bucket_raw_bytes += entry_bytes;
          total_raw_scanned_bytes += entry_bytes;
          if (bucket_rows >= max_rows_per_bucket) {
            last_scanned_key.assign(lk.data(), lk.size());
          }
        }

        if (Status st = accumulate_scanned_row(decoded.value()); !st.ok()) {
          return st;
        }
      }

      if (!iter->status().ok()) {
        return iter->status();
      }

      if (plan.is_sampled) {
        if (stopped_early && !last_scanned_key.empty() &&
            range_lo <= last_scanned_key) {
          actual_scanned_subranges.push_back(KeyRangeSpec{
              range_lo, std::move(last_scanned_key), /*inclusive_end=*/true});
        } else {
          actual_scanned_subranges.push_back(
              KeyRangeSpec{range_lo, range_hi, /*inclusive_end=*/false});
        }
      }
    }
  }

  // Finalize `row_count` and `scale_factor`: exact count when `!is_sampled`, or
  // RocksDB table-scoped approximate-byte extrapolation with sub-block
  // zero-size defense when `is_sampled`.
  if (!plan.is_sampled) {
    out.row_count = out.rows_scanned;
    out.scale_factor = 1.0;
  } else if (out.rows_scanned == 0u) {
    out.row_count = 0u;
    out.scale_factor = 1.0;
  } else {
    StorageAccess* storage = txn.storage_access();
    const uint64_t sampled_approx_bytes =
        (storage != nullptr)
            ? storage->EstimateRangesApproximateBytes(actual_scanned_subranges)
            : 0u;

    // Sub-block zero-size defense: if RocksDB block-level offset approximation
    // returns 0 (e.g. heavy Zstd compression keeping every stopped bucket
    // inside one 16 KiB SST block), fall back to raw scanned bytes clamped to
    // `estimated_total_bytes` rather than dividing by 1.
    const uint64_t effective_sampled_bytes =
        (sampled_approx_bytes > 0u)
            ? sampled_approx_bytes
            : std::min(plan.estimated_total_bytes,
                       std::max<uint64_t>(1u, total_raw_scanned_bytes));

    const double max_reasonable_scale = std::max(
        1.0,
        (static_cast<double>(plan.estimated_total_bytes) /
         std::max<double>(1.0, static_cast<double>(total_raw_scanned_bytes))) *
            16.0);

    const double raw_scale =
        (effective_sampled_bytes > 0u)
            ? (static_cast<double>(plan.estimated_total_bytes) /
               static_cast<double>(effective_sampled_bytes))
            : 1.0;

    out.scale_factor = std::clamp(raw_scale, 1.0, max_reasonable_scale);
    const double est_rows =
        static_cast<double>(out.rows_scanned) * out.scale_factor;
    out.row_count = std::max<uint64_t>(
        out.rows_scanned, static_cast<uint64_t>(std::llround(est_rows)));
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

  // Extract NDV estimates first and immediately release all per-column and
  // per-expression-key `distinct_keys` hash maps so Phase 2 MCV/histogram
  // grouping reclaims 100% of NDV memory up front.
  std::vector<uint64_t> resolved_ndvs(user_col_count, 0u);
  for (size_t c = 0; c < user_col_count; ++c) {
    resolved_ndvs[c] =
        ExtractAndReleaseNdv(&sample.accs[c], sample.is_sampled,
                             sample.scale_factor, &sample.reservation);
  }
  std::vector<std::vector<uint64_t>> resolved_idx_ndvs(
      sample.index_accs.size());
  for (size_t ii = 0; ii < sample.index_accs.size(); ++ii) {
    auto& iacc = sample.index_accs[ii];
    resolved_idx_ndvs[ii].resize(iacc.expr_keys.size(), 0u);
    for (size_t ki = 0; ki < iacc.expr_keys.size(); ++ki) {
      resolved_idx_ndvs[ii][ki] =
          ExtractAndReleaseNdv(&iacc.expr_keys[ki].acc, sample.is_sampled,
                               sample.scale_factor, &sample.reservation);
    }
  }

  const uint64_t sample_denom_rows =
      (sample.rows_scanned > 0u) ? sample.rows_scanned : row_count;

  for (size_t c = 0; c < user_col_count; ++c) {
    if (Status st = CheckAnalyzeCancelled(exec_ctx, stop_flag); !st.ok()) {
      return st;
    }

    auto cs_res = FinalizeColumnStatsFromAccum(
        &sample.accs[c], table.columns[c].col_id, table.columns[c].type,
        sample_denom_rows, resolved_ndvs[c], &sample.reservation, exec_ctx,
        stop_flag);
    if (!cs_res.ok()) {
      return cs_res.status();
    }
    stats.column_stats.push_back(std::move(cs_res.value()));
  }

  // Finalize per-index expression-key and partial-predicate statistics into
  // `TableStats::index_stats`.
  stats.index_stats.reserve(sample.index_accs.size());
  for (size_t ii = 0; ii < sample.index_accs.size(); ++ii) {
    if (Status st = CheckAnalyzeCancelled(exec_ctx, stop_flag); !st.ok()) {
      return st;
    }

    IndexStatsAccumulator& iacc = sample.index_accs[ii];
    IndexStats is;
    is.index_id = iacc.index_id;
    is.indexed_frac =
        (sample_denom_rows == 0u)
            ? 1.0
            : std::clamp(static_cast<double>(iacc.matched_rows) /
                             static_cast<double>(sample_denom_rows),
                         0.0, 1.0);
    is.indexed_row_count =
        (sample.is_sampled && iacc.matched_rows > 0u)
            ? std::min(row_count,
                       std::max<uint64_t>(
                           iacc.matched_rows,
                           static_cast<uint64_t>(std::llround(
                               static_cast<double>(iacc.matched_rows) *
                               std::max(1.0, sample.scale_factor)))))
            : iacc.matched_rows;

    is.expr_key_stats.reserve(iacc.expr_keys.size());
    for (size_t ki = 0; ki < iacc.expr_keys.size(); ++ki) {
      auto& ek = iacc.expr_keys[ki];
      auto cs_res = FinalizeColumnStatsFromAccum(
          &ek.acc, ek.key_pos, ek.type, iacc.matched_rows,
          resolved_idx_ndvs[ii][ki], &sample.reservation, exec_ctx, stop_flag);
      if (!cs_res.ok()) {
        return cs_res.status();
      }
      is.expr_key_stats.push_back(std::move(cs_res.value()));
    }
    stats.index_stats.push_back(std::move(is));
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
          row_enc_bytes +=
              static_cast<uint64_t>(encoded_sample[r][s].capacity());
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
                               encoded_sample, row_count, sample.is_sampled,
                               &ext_data.ndistinct);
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

Result<TableStats> AnalyzeSingleTable(
    const Transaction& txn, const TableCatalogEntry& table,
    const ExecContext* exec_ctx, const std::atomic<bool>* stop_flag,
    QueryExecutionBudget* workload_budget,
    std::optional<uint64_t> sampling_threshold_bytes,
    std::span<const CompiledAnalyzeIndexSpec> compiled_index_specs) {
  auto sample_res =
      ScanAndSampleTable(txn, table, exec_ctx, stop_flag, workload_budget,
                         sampling_threshold_bytes, compiled_index_specs);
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

  auto sample_res = ScanAndSampleTable(
      *txn, table, opts.exec_ctx, opts.stop_flag, opts.workload_budget,
      opts.sampling_threshold_bytes, opts.compiled_index_specs);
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
