// =============================================================================
// storage/rocks_engine_range.cpp — SST Split-Key Discovery & Range Sampling
// =============================================================================
//
// Implements:
//   - Table and key-range SST boundary discovery (`CollectTableSplitKeys`,
//     `CollectRangeSplitKeys`) for parallel scan morsel partitioning.
//   - Table-scoped approximate byte-size estimation across SSTs & MemTables
//     (`EstimateRangesApproximateBytes*`) and random range sampling
//     (`PlanTableSampleRanges`) for `ANALYZE`.
// =============================================================================

#include "storage/rocks_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <rocksdb/db.h>
#include <rocksdb/metadata.h>
#include <rocksdb/options.h>
#include <rocksdb/slice.h>

#include "common/obs/logging.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine_internal.hpp"

namespace rocksql {
namespace {

constexpr size_t kUdtTimestampBytes = storage_detail::kUdtTimestampBytes;

// Strips the trailing 8-byte User-Defined Timestamp appended by RocksDB's
// `BytewiseComparatorWithU64Ts` from `SstFileMetaData::smallestkey` /
// `largestkey`. Returns false if `raw_key` has no non-empty logical prefix.
bool StripUdtTimestamp(std::string_view raw_key,
                       std::string_view* logical_key_out) noexcept {
  if (raw_key.size() <= kUdtTimestampBytes) {
    return false;
  }
  *logical_key_out = raw_key.substr(0, raw_key.size() - kUdtTimestampBytes);
  return true;
}

}  // namespace

// =============================================================================
// SST Split-Key Discovery (Parallel Range Morsels)
// =============================================================================

std::vector<std::string> RocksEngine::CollectTableSplitKeys(
    uint32_t table_id, size_t max_splits) const {
  if (impl_ == nullptr || impl_->db == nullptr || impl_->cf_data == nullptr ||
      max_splits <= 1) {
    return {};
  }

  const std::string table_prefix = KeyCodec::EncodeTablePrefix(table_id);
  rocksdb::ColumnFamilyMetaData meta;
  impl_->db->GetColumnFamilyMetaData(impl_->cf_data, &meta);

  std::vector<std::string> endpoints;
  for (const rocksdb::LevelMetaData& level : meta.levels) {
    for (const rocksdb::SstFileMetaData& sst : level.files) {
      auto consider = [&](const std::string& raw_key) {
        std::string_view lk;
        if (!StripUdtTimestamp(raw_key, &lk)) {
          return;
        }
        // Strictly verify table prefix membership and non-empty PK suffix so
        // adjacent-table keys or bare prefixes never leak into split points.
        if (lk.size() > table_prefix.size() && lk.starts_with(table_prefix)) {
          endpoints.emplace_back(lk.data(), lk.size());
        }
      };
      consider(sst.smallestkey);
      consider(sst.largestkey);
    }
  }

  if (endpoints.size() < 3) {
    // At most one SST covers this table (<= 2 endpoints): no interior split.
    return {};
  }

  std::sort(endpoints.begin(), endpoints.end());
  endpoints.erase(std::unique(endpoints.begin(), endpoints.end()),
                  endpoints.end());
  if (endpoints.size() < 3) {
    return {};
  }

  // Emit ONLY interior split keys strictly inside `(global_min, global_max)`
  // so single-SST tables produce 0 splits and cleanly use batched morsels.
  const std::string global_min = endpoints.front();
  const std::string global_max = endpoints.back();
  std::vector<std::string> interior;
  interior.reserve(endpoints.size() - 2);
  for (size_t i = 1; i + 1 < endpoints.size(); ++i) {
    if (endpoints[i] > global_min && endpoints[i] < global_max) {
      interior.push_back(std::move(endpoints[i]));
    }
  }

  const size_t max_keys = max_splits - 1;
  if (interior.size() <= max_keys) {
    return interior;
  }

  // Weight elementary disjoint intervals `[table_prefix, interior[0]), ...,
  // [interior.back(), next_table_prefix)` by RocksDB approximate bytes
  // (`INCLUDE_FILES | INCLUDE_MEMTABLES`) so downsampled interior splits
  // partition data evenly by byte volume rather than unweighted L0 file count.
  const std::string next_table_prefix =
      KeyCodec::PrefixUpperBound(table_prefix);
  const size_t elem_count = interior.size() + 1;
  std::vector<KeyRangeSpec> elem_specs;
  elem_specs.reserve(elem_count);
  elem_specs.push_back(
      KeyRangeSpec{table_prefix, interior.front(), /*inclusive_end=*/false});
  for (size_t i = 0; i + 1 < interior.size(); ++i) {
    elem_specs.push_back(
        KeyRangeSpec{interior[i], interior[i + 1], /*inclusive_end=*/false});
  }
  elem_specs.push_back(KeyRangeSpec{interior.back(), next_table_prefix,
                                    /*inclusive_end=*/false});

  std::vector<uint64_t> elem_bytes;
  EstimateRangesApproximateBytesPerRange(elem_specs, &elem_bytes);

  std::vector<uint64_t> cum_bytes(elem_count, 0u);
  uint64_t total_bytes = 0;
  for (size_t i = 0; i < elem_count; ++i) {
    total_bytes += elem_bytes[i];
    cum_bytes[i] = total_bytes;
  }

  std::vector<std::string> sampled;
  sampled.reserve(max_keys);
  if (total_bytes > 0) {
    const size_t buckets = max_keys + 1;
    // `cum_bytes[j]` equals total bytes strictly before `interior[j]`. Pick
    // the earliest `interior[j]` whose preceding cumulative volume reaches each
    // equal-byte quantile `target = total_bytes * (i + 1) / buckets`.
    const auto interior_end =
        cum_bytes.begin() + static_cast<std::ptrdiff_t>(interior.size());
    for (size_t i = 0; i < max_keys; ++i) {
      const uint64_t target = static_cast<uint64_t>(
          (static_cast<unsigned __int128>(total_bytes) * (i + 1)) / buckets);
      auto it = std::lower_bound(cum_bytes.begin(), interior_end, target);
      const size_t idx = (it == interior_end)
                             ? (interior.size() - 1)
                             : static_cast<size_t>(it - cum_bytes.begin());
      sampled.push_back(interior[idx]);
    }
  } else {
    // Sub-block fallback when RocksDB reports 0 approximate bytes across every
    // interval: evenly downsample by interior endpoint index.
    for (size_t i = 0; i < max_keys; ++i) {
      const size_t idx = ((i + 1) * interior.size()) / (max_keys + 1);
      sampled.push_back(interior[std::min(idx, interior.size() - 1)]);
    }
  }

  sampled.erase(std::unique(sampled.begin(), sampled.end()), sampled.end());
  return sampled;
}

std::vector<std::string> RocksEngine::CollectRangeSplitKeys(
    std::string_view start_key, std::string_view end_key,
    size_t max_splits) const {
  if (impl_ == nullptr || impl_->db == nullptr || max_splits <= 1) {
    return {};
  }

  rocksdb::ColumnFamilyHandle* target_cf =
      impl_->DataCfForKey(!start_key.empty() ? start_key : end_key);
  if (target_cf == nullptr) {
    return {};
  }
  if (!end_key.empty() && start_key >= end_key) {
    return {};
  }

  rocksdb::ColumnFamilyMetaData meta;
  impl_->db->GetColumnFamilyMetaData(target_cf, &meta);

  // Collect every SST boundary logical key strictly inside `(start_key,
  // end_key)` BEFORE downsampling so narrow sub-ranges never lose interior
  // splits to unrelated keyspaces.
  std::vector<std::string> interior;
  for (const rocksdb::LevelMetaData& level : meta.levels) {
    for (const rocksdb::SstFileMetaData& sst : level.files) {
      auto consider = [&](const std::string& raw_key) {
        std::string_view lk;
        if (!StripUdtTimestamp(raw_key, &lk)) {
          return;
        }
        if (lk <= start_key) {
          return;
        }
        if (!end_key.empty() && lk >= end_key) {
          return;
        }
        interior.emplace_back(lk.data(), lk.size());
      };
      consider(sst.smallestkey);
      consider(sst.largestkey);
    }
  }

  if (interior.empty()) {
    return {};
  }

  std::sort(interior.begin(), interior.end());
  interior.erase(std::unique(interior.begin(), interior.end()), interior.end());

  const size_t max_keys = max_splits - 1;
  if (interior.size() <= max_keys) {
    return interior;
  }

  // Evenly downsample interior split keys to at most `max_splits - 1`.
  std::vector<std::string> sampled;
  sampled.reserve(max_keys);
  for (size_t i = 0; i < max_keys; ++i) {
    const size_t idx = ((i + 1) * interior.size()) / (max_keys + 1);
    sampled.push_back(interior[std::min(idx, interior.size() - 1)]);
  }
  sampled.erase(std::unique(sampled.begin(), sampled.end()), sampled.end());
  return sampled;
}

// =============================================================================
// Table-Scoped Approximate Range Sizing & Random SST/MemTable Sampling
// =============================================================================

void RocksEngine::EstimateRangesApproximateBytesPerRange(
    std::span<const KeyRangeSpec> ranges,
    std::vector<uint64_t>* out_sizes) const {
  assert(out_sizes != nullptr);
  out_sizes->assign(ranges.size(), 0u);

  if (impl_ == nullptr || impl_->db == nullptr || ranges.empty()) {
    return;
  }

  // RocksDB's `DBImpl::GetApproximateSizes` calls `MaybeAddTimestampsToRange`
  // internally on UDT column families (`BytewiseComparatorWithU64Ts`),
  // appending `kMaxU64Ts` to both `range.start` and `range.limit` to form a
  // half-open `[start, limit)` interval over logical keys. Pass raw logical
  // keys WITHOUT UDT timestamp suffixes:
  //   - Half-open `[start, end)` (`inclusive_end == false`): pass `(start, end)`.
  //   - Closed `[start, end]` (`inclusive_end == true`): pass `(start, end + '\0')`,
  //     which is strictly greater than every version of `end` and strictly less
  //     than every distinct logical key `k > end` in our prefix-free keyspace.
  struct CfBatch {
    rocksdb::ColumnFamilyHandle* cf = nullptr;
    std::vector<size_t> orig_indices;
    std::vector<std::pair<std::string, std::string>> logical_bounds;
  };

  std::vector<CfBatch> cf_batches;
  cf_batches.reserve(4);

  auto find_or_add_batch = [&](rocksdb::ColumnFamilyHandle* cf) -> CfBatch& {
    for (CfBatch& batch : cf_batches) {
      if (batch.cf == cf) {
        return batch;
      }
    }
    cf_batches.push_back(CfBatch{cf, {}, {}});
    return cf_batches.back();
  };

  for (size_t i = 0; i < ranges.size(); ++i) {
    const KeyRangeSpec& spec = ranges[i];
    if (spec.start.empty() || spec.end.empty()) {
      continue;
    }
    if (spec.inclusive_end ? (spec.start > spec.end)
                           : (spec.start >= spec.end)) {
      continue;
    }

    rocksdb::ColumnFamilyHandle* cf = impl_->DataCfForKey(spec.start);
    if (cf == nullptr) {
      continue;
    }

    std::string end_key = spec.end;
    if (spec.inclusive_end) {
      end_key.push_back('\0');
    }

    CfBatch& batch = find_or_add_batch(cf);
    batch.orig_indices.push_back(i);
    batch.logical_bounds.emplace_back(spec.start, std::move(end_key));
  }

  rocksdb::SizeApproximationOptions approx_opts;
  approx_opts.include_files = true;
  approx_opts.include_memtables = true;

  for (const CfBatch& batch : cf_batches) {
    const size_t n = batch.logical_bounds.size();
    if (n == 0) {
      continue;
    }

    // Build `rocksdb::Range` slices strictly after `batch.logical_bounds` has
    // finished growing so every slice remains valid across the RocksDB call.
    std::vector<rocksdb::Range> rocks_ranges;
    rocks_ranges.reserve(n);
    for (const auto& [lo_key, hi_key] : batch.logical_bounds) {
      rocks_ranges.emplace_back(rocksdb::Slice(lo_key), rocksdb::Slice(hi_key));
    }

    std::vector<uint64_t> cf_sizes(n, 0u);
    rocksdb::SizeApproximationOptions batch_opts = approx_opts;
    if (batch.cf == impl_->cf_blob) {
      batch_opts.include_blob_files = true;
    }
    const rocksdb::Status st = impl_->db->GetApproximateSizes(
        batch_opts, batch.cf, rocks_ranges.data(), static_cast<int>(n),
        cf_sizes.data());
    if (!st.ok()) {
      continue;
    }

    for (size_t k = 0; k < n; ++k) {
      (*out_sizes)[batch.orig_indices[k]] = cf_sizes[k];
    }
  }
}

uint64_t RocksEngine::EstimateRangesApproximateBytes(
    std::span<const std::pair<std::string, std::string>> ranges,
    bool inclusive_end) const {
  if (ranges.empty()) {
    return 0u;
  }

  std::vector<KeyRangeSpec> specs;
  specs.reserve(ranges.size());
  for (const auto& [lo, hi] : ranges) {
    specs.push_back(KeyRangeSpec{lo, hi, inclusive_end});
  }
  return EstimateRangesApproximateBytes(specs);
}

uint64_t RocksEngine::EstimateRangesApproximateBytes(
    std::span<const KeyRangeSpec> ranges) const {
  if (ranges.empty()) {
    return 0u;
  }

  std::vector<uint64_t> sizes;
  EstimateRangesApproximateBytesPerRange(ranges, &sizes);

  uint64_t total = 0u;
  for (uint64_t sz : sizes) {
    total += sz;
  }
  return total;
}

TableSamplePlan RocksEngine::PlanTableSampleRanges(
    uint32_t storage_id, size_t target_buckets,
    uint64_t min_bytes_for_sampling) const {
  const std::string table_prefix = KeyCodec::EncodeTablePrefix(storage_id);
  const std::string next_table_prefix =
      KeyCodec::PrefixUpperBound(table_prefix);

  TableSamplePlan exact_plan;
  exact_plan.is_sampled = false;
  exact_plan.estimated_sampling_fraction = 1.0;
  exact_plan.ranges.emplace_back(table_prefix, next_table_prefix);

  if (impl_ == nullptr || impl_->db == nullptr || impl_->cf_data == nullptr ||
      next_table_prefix.empty()) {
    return exact_plan;
  }

  // 1. Compute table-scoped approximate byte footprint (SST files + unflushed
  //    MemTables) strictly inside `[table_prefix, next_table_prefix)` so
  //    adjacent tables sharing SSTs never contaminate the estimate.
  const KeyRangeSpec full_spec{table_prefix, next_table_prefix,
                               /*inclusive_end=*/false};
  std::vector<uint64_t> total_sizes;
  EstimateRangesApproximateBytesPerRange(std::span{&full_spec, 1},
                                         &total_sizes);
  const uint64_t estimated_total_bytes =
      total_sizes.empty() ? 0u : total_sizes[0];
  exact_plan.estimated_total_bytes = estimated_total_bytes;

  // Estimate table-scoped MemTable entry count via `GetApproximateMemTableStats`
  // (like `GetApproximateSizes`, RocksDB applies `MaybeAddTimestampsToRange`
  // internally on UDT column families, so pass raw logical bounds).
  uint64_t estimated_total_entries = 0u;
  {
    uint64_t mem_count = 0u;
    uint64_t mem_size = 0u;
    impl_->db->GetApproximateMemTableStats(
        impl_->cf_data,
        rocksdb::Range(rocksdb::Slice(table_prefix),
                       rocksdb::Slice(next_table_prefix)),
        &mem_count, &mem_size);
    estimated_total_entries += mem_count;
  }

  // 2. Small tables or single-bucket requests stay on the exact 1-range path.
  if (estimated_total_bytes == 0u ||
      estimated_total_bytes < min_bytes_for_sampling || target_buckets <= 1u) {
    exact_plan.estimated_total_entries = estimated_total_entries;
    return exact_plan;
  }

  // 3. Collect SST endpoints strictly inside `(table_prefix, next_table_prefix)`
  //    from `cf_data` metadata, while accumulating exact entry counts from SSTs
  //    fully contained in this table. Strip the global min/max endpoints so
  //    `interior_keys` contains ONLY true interior SST boundaries strictly
  //    inside `(global_min, global_max)` (so a single-SST table with 2
  //    endpoints produces 0 interior keys and triggers midpoint bisection).
  rocksdb::ColumnFamilyMetaData meta;
  impl_->db->GetColumnFamilyMetaData(impl_->cf_data, &meta);

  std::vector<std::string> sst_endpoints;
  for (const rocksdb::LevelMetaData& level : meta.levels) {
    for (const rocksdb::SstFileMetaData& sst : level.files) {
      std::string_view sm_lk;
      std::string_view lg_lk;
      const bool has_sm = StripUdtTimestamp(sst.smallestkey, &sm_lk);
      const bool has_lg = StripUdtTimestamp(sst.largestkey, &lg_lk);

      if (has_sm && has_lg && sm_lk >= table_prefix &&
          lg_lk < next_table_prefix) {
        estimated_total_entries += sst.num_entries;
      }

      auto consider = [&](bool valid, std::string_view lk) {
        if (valid && lk > table_prefix && lk < next_table_prefix) {
          sst_endpoints.emplace_back(lk.data(), lk.size());
        }
      };
      consider(has_sm, sm_lk);
      consider(has_lg, lg_lk);
    }
  }
  exact_plan.estimated_total_entries = estimated_total_entries;

  std::sort(sst_endpoints.begin(), sst_endpoints.end());
  sst_endpoints.erase(std::unique(sst_endpoints.begin(), sst_endpoints.end()),
                      sst_endpoints.end());

  std::vector<std::string> interior_keys;
  if (sst_endpoints.size() >= 3u) {
    interior_keys.reserve(sst_endpoints.size() - 2u);
    for (size_t i = 1; i + 1 < sst_endpoints.size(); ++i) {
      interior_keys.push_back(std::move(sst_endpoints[i]));
    }
  }

  // 4. L0 / Single-SST / MemTable interior boundary fallback: when fewer than
  //    2 distinct interior SST boundaries exist (e.g. a large table living in
  //    1-2 overlapping L0 SSTs or an unflushed MemTable), probe `first_key`
  //    and `last_key` in O(log N) and breadth-first bisect `[first_key,
  //    last_key]` using `KeyCodec::ComputeMidpointKey` up to `target_buckets`
  //    disjoint sub-intervals.
  if (interior_keys.size() < 2u) {
    auto probe_iter = NewStorageIterator(
        table_prefix, std::numeric_limits<uint64_t>::max(), table_prefix,
        next_table_prefix, kOlapScanReadOptions, ScanDirection::BACKWARD);
    if (probe_iter != nullptr) {
      std::string first_key;
      std::string last_key;

      probe_iter->Seek(table_prefix);
      if (probe_iter->Valid() && probe_iter->status().ok()) {
        const std::string_view k = probe_iter->Key();
        if (k > table_prefix && k < next_table_prefix) {
          first_key.assign(k.data(), k.size());
        }
      }

      probe_iter->SeekToLast();
      if (probe_iter->Valid() && probe_iter->status().ok()) {
        const std::string_view k = probe_iter->Key();
        if (k > table_prefix && k < next_table_prefix) {
          last_key.assign(k.data(), k.size());
        }
      }

      if (!first_key.empty() && !last_key.empty() && first_key < last_key) {
        std::deque<std::pair<std::string, std::string>> bisect_q;
        bisect_q.emplace_back(std::move(first_key), std::move(last_key));

        constexpr size_t kMaxBisectRounds = 12;
        for (size_t round = 0;
             round < kMaxBisectRounds && bisect_q.size() < target_buckets;
             ++round) {
          const size_t round_n = bisect_q.size();
          bool any_split = false;

          for (size_t i = 0; i < round_n; ++i) {
            auto cur = std::move(bisect_q.front());
            bisect_q.pop_front();

            if (bisect_q.size() + 1 < target_buckets) {
              auto mid = KeyCodec::ComputeMidpointKey(cur.first, cur.second);
              if (mid.has_value() && *mid > table_prefix &&
                  *mid < next_table_prefix) {
                interior_keys.push_back(*mid);
                bisect_q.emplace_back(std::move(cur.first), *mid);
                bisect_q.emplace_back(std::move(*mid), std::move(cur.second));
                any_split = true;
                continue;
              }
            }

            bisect_q.push_back(std::move(cur));
          }

          if (!any_split) {
            break;
          }
        }

        std::sort(interior_keys.begin(), interior_keys.end());
        interior_keys.erase(
            std::unique(interior_keys.begin(), interior_keys.end()),
            interior_keys.end());
      }
    }
  }

  // Unsplittable keyspace (< 2 distinct keys or adjacent fixed-width keys):
  // fall back cleanly to an exact single-range scan.
  if (interior_keys.empty()) {
    return exact_plan;
  }

  // 5. Form elementary disjoint intervals `[bounds[i], bounds[i + 1])` and
  //    weight every interval in ONE batched `GetApproximateSizes` call.
  std::vector<KeyRangeSpec> elem_specs;
  elem_specs.reserve(interior_keys.size() + 1);
  elem_specs.push_back(KeyRangeSpec{table_prefix, interior_keys.front(),
                                    /*inclusive_end=*/false});
  for (size_t i = 0; i + 1 < interior_keys.size(); ++i) {
    elem_specs.push_back(KeyRangeSpec{interior_keys[i], interior_keys[i + 1],
                                      /*inclusive_end=*/false});
  }
  elem_specs.push_back(KeyRangeSpec{interior_keys.back(), next_table_prefix,
                                    /*inclusive_end=*/false});

  std::vector<uint64_t> elem_sizes;
  EstimateRangesApproximateBytesPerRange(elem_specs, &elem_sizes);

  struct WeightedInterval {
    std::string start;
    std::string end;
    uint64_t bytes = 0;
  };

  // Coalesce adjacent zero-byte sub-block slices with the following interval
  // that crossed the 16 KiB SST block offset boundary so no block's byte weight
  // is credited to only a narrow sub-slice of its rows.
  std::vector<WeightedInterval> weighted;
  weighted.reserve(elem_specs.size());
  size_t pending_start_idx = 0;
  uint64_t pending_bytes = 0u;
  for (size_t i = 0; i < elem_specs.size(); ++i) {
    pending_bytes += elem_sizes[i];
    if (pending_bytes > 0u) {
      weighted.push_back(WeightedInterval{elem_specs[pending_start_idx].start,
                                          elem_specs[i].end, pending_bytes});
      pending_start_idx = i + 1;
      pending_bytes = 0u;
    }
  }
  if (!weighted.empty() && pending_start_idx < elem_specs.size()) {
    weighted.back().end = elem_specs.back().end;
  }

  // If every elementary interval fell below SST block granularity (all 0 bytes)
  // despite `estimated_total_bytes >= min_bytes_for_sampling`, assign uniform
  // weight `1` across the bisected/SST intervals so sampling still spreads
  // across the keyspace (and `StatsAnalyzer`'s zero-size defense handles scaling).
  bool using_uniform_weights = false;
  if (weighted.empty()) {
    using_uniform_weights = true;
    weighted.reserve(elem_specs.size());
    for (const KeyRangeSpec& spec : elem_specs) {
      weighted.push_back(WeightedInterval{spec.start, spec.end, 1u});
    }
  }

  if (weighted.size() <= 1u) {
    return exact_plan;
  }

  const size_t k = std::min(target_buckets, weighted.size());
  std::vector<size_t> selected_indices;
  selected_indices.reserve(k);

  if (weighted.size() <= target_buckets) {
    for (size_t i = 0; i < weighted.size(); ++i) {
      selected_indices.push_back(i);
    }
  } else {
    // Deterministic byte-weighted sampling without replacement using
    // Efraimidis-Spirakis (`score_i = log(u_i) / weight_i`), seeded strictly
    // by `(storage_id, estimated_total_bytes)`.
    std::mt19937_64 rng(0x517cc1b727220a95ULL ^
                        (static_cast<uint64_t>(storage_id) << 32) ^
                        estimated_total_bytes);
    std::uniform_real_distribution<double> unit_dist(1e-15, 1.0 - 1e-15);

    std::vector<std::pair<double, size_t>> scored;
    scored.reserve(weighted.size());
    for (size_t i = 0; i < weighted.size(); ++i) {
      const double u = unit_dist(rng);
      const double w =
          static_cast<double>(std::max<uint64_t>(1u, weighted[i].bytes));
      scored.emplace_back(std::log(u) / w, i);
    }

    std::partial_sort(scored.begin(),
                      scored.begin() + static_cast<std::ptrdiff_t>(k),
                      scored.end(), [](const auto& lhs, const auto& rhs) {
                        if (lhs.first != rhs.first) {
                          return lhs.first > rhs.first;
                        }
                        return lhs.second < rhs.second;
                      });

    for (size_t i = 0; i < k; ++i) {
      selected_indices.push_back(scored[i].second);
    }
    std::sort(selected_indices.begin(), selected_indices.end());
  }

  TableSamplePlan sampled_plan;
  sampled_plan.is_sampled = true;
  sampled_plan.estimated_total_bytes = estimated_total_bytes;
  sampled_plan.estimated_total_entries = estimated_total_entries;
  sampled_plan.ranges.reserve(selected_indices.size());

  uint64_t selected_bytes = 0u;
  for (size_t idx : selected_indices) {
    sampled_plan.ranges.emplace_back(std::move(weighted[idx].start),
                                     std::move(weighted[idx].end));
    selected_bytes += weighted[idx].bytes;
  }

  if (using_uniform_weights) {
    sampled_plan.estimated_sampling_fraction =
        std::clamp(static_cast<double>(selected_indices.size()) /
                       static_cast<double>(weighted.size()),
                   0.0, 1.0);
  } else {
    sampled_plan.estimated_sampling_fraction = std::clamp(
        static_cast<double>(selected_bytes) /
            static_cast<double>(std::max<uint64_t>(1u, estimated_total_bytes)),
        0.0, 1.0);
  }

  return sampled_plan;
}

}  // namespace rocksql
