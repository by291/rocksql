// =============================================================================
// benchmarks/micro/bench_storage_runtime.cpp — Storage & Runtime Microbenchmarks
// =============================================================================
//
// Layer 1 Google Benchmark suite measuring RockSQL's low-level storage codecs
// and in-memory execution runtime primitives:
//   - `RowCodec/*`: `EncodeLiveRow`, zero-boxing `LiveRowBuilder`, full-row
//     `DecodeRow`, narrow projection `DecodeRow`, and zero-allocation
//     `ForEachProjectedCellEx` across narrow (5-col) and wide (50-col) schemas.
//   - `KeyCodec/*`: MemComparable `EncodeTableLogicalKey` / `DecodeTablePkValues`
//     on `INT8` PKs and composite (`INT8`, `TEXT`, `NUMERIC(18,2)`) tuples.
//   - `TupleDataCollection/*`: `AppendChunk` + `GatherRangeToChunk` scan on
//     mixed `INT8` / `FLOAT8` / `TEXT` rows exercising both inline and
//     heap-arena `CompactStringSlot` storage under `OperatorMemoryPool`.
//   - `SwissTable/*`: `LinearProbingHashTable` dynamic build, cache/DRAM random
//     probe hits, and probe misses across 1K, 64K, and 512K entry tables.
// =============================================================================

#include <benchmark/benchmark.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/binary_codec.hpp"
#include "common/base/hash_utils.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/validity_mask.hpp"
#include "common/vector/vector.hpp"
#include "runtime/hash_table.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/tuple_data_collection.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"

namespace rocksql {
namespace {

// -----------------------------------------------------------------------------
// Deterministic Dataset Builders (Executed Strictly Outside Timed Loops)
// -----------------------------------------------------------------------------

constexpr size_t kRowSampleCount = 64;
constexpr size_t kRowSampleMask = kRowSampleCount - 1;
constexpr size_t kKeySampleCount = 256;
constexpr size_t kKeySampleMask = kKeySampleCount - 1;
constexpr size_t kProbeBatchSize = 1024;

// Prebuilt narrow+wide row dataset mirroring RockSQL's 4-narrow + (N-4)-TEXT
// table layout (with periodic NULLs in wide columns to exercise the bitmap).
struct WideRowDataset {
  size_t col_count = 0;
  std::vector<LogicalType> schema;
  std::vector<uint32_t> all_cols;
  std::vector<std::vector<Value>> rows;
  std::vector<std::string> encoded_rows;

  // Unboxed columnar arrays backing `LiveRowBuilder` without `Value` overhead.
  std::vector<int64_t> col0_i8;
  std::vector<int32_t> col1_i4;
  std::vector<double> col2_f8;
  std::vector<bool> col3_bool;
  std::vector<std::string> text_pool;
  std::vector<uint8_t> text_is_null;
};

WideRowDataset MakeWideRowDataset(size_t col_count) {
  WideRowDataset ds;
  ds.col_count = col_count;

  ds.schema.reserve(col_count);
  ds.schema.push_back(LogicalType{TypeId::INT8});
  ds.schema.push_back(LogicalType{TypeId::INT4});
  ds.schema.push_back(LogicalType{TypeId::FLOAT8});
  ds.schema.push_back(LogicalType{TypeId::BOOLEAN});
  for (size_t c = 4; c < col_count; ++c) {
    ds.schema.push_back(LogicalType{TypeId::TEXT});
  }

  ds.all_cols.resize(col_count);
  std::iota(ds.all_cols.begin(), ds.all_cols.end(), uint32_t{0});

  const size_t wide_cols = (col_count > 4) ? (col_count - 4) : 0;
  ds.rows.resize(kRowSampleCount);
  ds.encoded_rows.resize(kRowSampleCount);
  ds.col0_i8.resize(kRowSampleCount);
  ds.col1_i4.resize(kRowSampleCount);
  ds.col2_f8.resize(kRowSampleCount);
  ds.col3_bool.resize(kRowSampleCount);
  ds.text_pool.resize(kRowSampleCount * wide_cols);
  ds.text_is_null.resize(kRowSampleCount * wide_cols, 0);

  for (size_t r = 0; r < kRowSampleCount; ++r) {
    const int64_t v0 = 1'000'000LL + static_cast<int64_t>(r) * 17LL;
    const int32_t v1 = static_cast<int32_t>(r * 13 - 200);
    const double v2 = static_cast<double>(r) * 1.25 - 10.5;
    const bool v3 = (r % 2) == 0;

    ds.col0_i8[r] = v0;
    ds.col1_i4[r] = v1;
    ds.col2_f8[r] = v2;
    ds.col3_bool[r] = v3;

    auto& row = ds.rows[r];
    row.reserve(col_count);
    row.push_back(Value::MakeInt8(v0));
    row.push_back(Value::MakeInt4(v1));
    row.push_back(Value::MakeFloat8(v2));
    row.push_back(Value::MakeBool(v3));

    for (size_t wc = 0; wc < wide_cols; ++wc) {
      const size_t flat_idx = r * wide_cols + wc;
      // Inject ~6% NULLs across wide payload columns so the null bitmap and
      // zero-length directory slots are exercised realistically.
      if ((r + wc) % 16 == 0) {
        ds.text_is_null[flat_idx] = 1;
        row.push_back(Value::Null(TypeId::TEXT));
      } else {
        std::string payload =
            "c" + std::to_string(wc + 4) + "_row" + std::to_string(r) + "_";
        payload.append(48u - std::min<size_t>(payload.size(), 40u),
                       static_cast<char>('a' + (wc % 26)));
        ds.text_pool[flat_idx] = std::move(payload);
        row.push_back(Value::MakeText(ds.text_pool[flat_idx]));
      }
    }

    ds.encoded_rows[r] = RowCodec::EncodeLiveRow(/*schema_version=*/1, row);
  }

  return ds;
}

// Builds a deterministic shuffled array of `n` hash entries and a separate
// array of `n` disjoint miss hashes (`[n, 2*n)`).
struct SwissTableWorkload {
  std::vector<uint64_t> build_hashes;
  std::vector<uint64_t> probe_hit_hashes;
  std::vector<uint64_t> probe_hit_keys;
  std::vector<uint64_t> probe_miss_hashes;
  std::vector<uint64_t> probe_miss_keys;
};

SwissTableWorkload MakeSwissTableWorkload(size_t n) {
  SwissTableWorkload wl;
  wl.build_hashes.resize(n);
  for (uint64_t i = 0; i < n; ++i) {
    wl.build_hashes[i] = HashRawBytes64(&i, sizeof(i), /*seed=*/0x9e3779b9ULL);
  }

  std::vector<uint64_t> perm(n);
  std::iota(perm.begin(), perm.end(), uint64_t{0});
  std::mt19937_64 rng(0x5A17C0DE12345678ULL);
  std::shuffle(perm.begin(), perm.end(), rng);

  wl.probe_hit_hashes.resize(n);
  wl.probe_hit_keys.resize(n);
  wl.probe_miss_hashes.resize(n);
  wl.probe_miss_keys.resize(n);
  for (size_t i = 0; i < n; ++i) {
    const uint64_t hit_k = perm[i];
    wl.probe_hit_keys[i] = hit_k;
    wl.probe_hit_hashes[i] = wl.build_hashes[hit_k];

    const uint64_t miss_k = static_cast<uint64_t>(n) + hit_k;
    wl.probe_miss_keys[i] = miss_k;
    wl.probe_miss_hashes[i] =
        HashRawBytes64(&miss_k, sizeof(miss_k), /*seed=*/0x9e3779b9ULL);
  }

  return wl;
}

// -----------------------------------------------------------------------------
// 1. RowCodec Benchmarks (`RowCodec/*`)
// -----------------------------------------------------------------------------

// Measures boxed `Value`-span live row encoding throughput on 5- and 50-col rows.
void BM_RowCodec_EncodeLiveRow(benchmark::State& state) {
  const size_t col_count = static_cast<size_t>(state.range(0));
  const WideRowDataset ds = MakeWideRowDataset(col_count);

  size_t idx = 0;
  int64_t total_bytes = 0;

  for (auto _ : state) {
    std::string encoded =
        RowCodec::EncodeLiveRow(/*schema_version=*/1, ds.rows[idx]);
    const char* ptr = encoded.data();
    benchmark::DoNotOptimize(ptr);
    benchmark::ClobberMemory();
    total_bytes += static_cast<int64_t>(encoded.size());
    idx = (idx + 1) & kRowSampleMask;
  }

  state.SetItemsProcessed(static_cast<int64_t>(state.iterations()));
  state.SetBytesProcessed(total_bytes);
}

// Measures zero-boxing streaming `RowCodec::LiveRowBuilder` throughput into a
// reused output buffer on the identical 5- and 50-col row distributions.
void BM_RowCodec_LiveRowBuilder(benchmark::State& state) {
  const size_t col_count = static_cast<size_t>(state.range(0));
  const WideRowDataset ds = MakeWideRowDataset(col_count);
  const size_t wide_cols = (col_count > 4) ? (col_count - 4) : 0;

  RowCodec::LiveRowBuilder builder;
  std::string out;
  out.reserve(4096);
  size_t idx = 0;
  int64_t total_bytes = 0;

  for (auto _ : state) {
    builder.Begin(/*schema_version=*/1, static_cast<uint16_t>(col_count), &out);
    builder.AppendInt8(ds.col0_i8[idx]);
    builder.AppendInt4(ds.col1_i4[idx]);
    builder.AppendFloat8(ds.col2_f8[idx]);
    builder.AppendBool(ds.col3_bool[idx]);
    for (size_t wc = 0; wc < wide_cols; ++wc) {
      const size_t flat_idx = idx * wide_cols + wc;
      if (ds.text_is_null[flat_idx] != 0) {
        builder.AppendNull();
      } else {
        builder.AppendRawBytes(ds.text_pool[flat_idx]);
      }
    }
    builder.Finish();

    const char* ptr = out.data();
    benchmark::DoNotOptimize(ptr);
    benchmark::ClobberMemory();
    total_bytes += static_cast<int64_t>(out.size());
    idx = (idx + 1) & kRowSampleMask;
  }

  state.SetItemsProcessed(static_cast<int64_t>(state.iterations()));
  state.SetBytesProcessed(total_bytes);
}

// Measures full-row `Value` materialization via `RowCodec::DecodeRow`.
void BM_RowCodec_DecodeFull(benchmark::State& state) {
  const size_t col_count = static_cast<size_t>(state.range(0));
  const WideRowDataset ds = MakeWideRowDataset(col_count);

  size_t idx = 0;
  int64_t total_bytes = 0;

  for (auto _ : state) {
    auto res =
        RowCodec::DecodeRow(ds.encoded_rows[idx], ds.schema, ds.all_cols);
    if (!res.ok()) {
      state.SkipWithError(std::string(res.status().message()));
      break;
    }
    const Value* ptr = res.value().data();
    benchmark::DoNotOptimize(ptr);
    benchmark::ClobberMemory();
    total_bytes += static_cast<int64_t>(ds.encoded_rows[idx].size());
    idx = (idx + 1) & kRowSampleMask;
  }

  state.SetItemsProcessed(static_cast<int64_t>(state.iterations()));
  state.SetBytesProcessed(total_bytes);
}

// Measures O(1) directory skipping when projecting only 3 narrow columns out
// of a 50-column row via `RowCodec::DecodeRow`.
void BM_RowCodec_DecodeProjectedNarrow(benchmark::State& state) {
  const size_t col_count = static_cast<size_t>(state.range(0));
  const WideRowDataset ds = MakeWideRowDataset(col_count);
  const std::array<uint32_t, 3> narrow_cols = {0, 1, 2};

  size_t idx = 0;
  int64_t total_bytes = 0;

  for (auto _ : state) {
    auto res =
        RowCodec::DecodeRow(ds.encoded_rows[idx], ds.schema, narrow_cols);
    if (!res.ok()) {
      state.SkipWithError(std::string(res.status().message()));
      break;
    }
    const Value* ptr = res.value().data();
    benchmark::DoNotOptimize(ptr);
    benchmark::ClobberMemory();
    total_bytes += static_cast<int64_t>(ds.encoded_rows[idx].size());
    idx = (idx + 1) & kRowSampleMask;
  }

  state.SetItemsProcessed(static_cast<int64_t>(state.iterations()));
  state.SetBytesProcessed(total_bytes);
}

// Measures zero-allocation streaming visitor `RowCodec::ForEachProjectedCellEx`
// decoding 3 narrow columns out of a 50-column row without boxing `Value`s.
void BM_RowCodec_ForEachProjectedNarrow(benchmark::State& state) {
  const size_t col_count = static_cast<size_t>(state.range(0));
  const WideRowDataset ds = MakeWideRowDataset(col_count);
  const std::array<uint32_t, 3> narrow_cols = {0, 1, 2};

  size_t idx = 0;
  int64_t total_bytes = 0;
  uint64_t checksum = 0;

  for (auto _ : state) {
    const Status st = RowCodec::ForEachProjectedCellEx(
        ds.encoded_rows[idx], ds.schema, narrow_cols,
        [&checksum](size_t /*out_c*/, LogicalType col_type, bool is_null,
                    std::string_view cell, bool is_toasted) -> Status {
          if (is_toasted) {
            return Status::Error(SqlState::INTERNAL_ERROR,
                                 "unexpected TOAST cell in microbenchmark");
          }
          if (is_null) {
            return Status::Ok();
          }
          if (col_type.id == TypeId::INT8 || col_type.id == TypeId::FLOAT8) {
            checksum += binary_codec::DecodeU64Le(cell.data());
          } else if (col_type.id == TypeId::INT4) {
            checksum += binary_codec::DecodeU32Le(cell.data());
          }
          return Status::Ok();
        });
    if (!st.ok()) {
      state.SkipWithError(std::string(st.message()));
      break;
    }

    total_bytes += static_cast<int64_t>(ds.encoded_rows[idx].size());
    idx = (idx + 1) & kRowSampleMask;
  }

  benchmark::DoNotOptimize(checksum);
  state.SetItemsProcessed(static_cast<int64_t>(state.iterations()));
  state.SetBytesProcessed(total_bytes);
}

// -----------------------------------------------------------------------------
// 2. KeyCodec Benchmarks (`KeyCodec/*`)
// -----------------------------------------------------------------------------

// Measures MemComparable table key round-trip (`EncodeTableLogicalKey` +
// `DecodeTablePkValues`) for single-column `INT8` primary keys.
void BM_KeyCodec_EncodeDecodePkInt8(benchmark::State& state) {
  const std::array<LogicalType, 1> pk_types = {LogicalType{TypeId::INT8}};
  std::vector<std::vector<Value>> pk_samples(kKeySampleCount);
  for (size_t i = 0; i < kKeySampleCount; ++i) {
    const int64_t pk = (static_cast<int64_t>(i) - 128LL) * 1'000'003LL;
    pk_samples[i].push_back(Value::MakeInt8(pk));
  }

  size_t idx = 0;
  int64_t total_bytes = 0;
  int64_t checksum = 0;

  for (auto _ : state) {
    std::string key =
        KeyCodec::EncodeTableLogicalKey(/*table_id=*/42, pk_samples[idx]);
    auto dec = KeyCodec::DecodeTablePkValues(key, pk_types);
    if (!dec.ok()) {
      state.SkipWithError(std::string(dec.status().message()));
      break;
    }
    checksum += dec.value()[0].GetInt8();
    total_bytes += static_cast<int64_t>(key.size());
    idx = (idx + 1) & kKeySampleMask;
  }

  benchmark::DoNotOptimize(checksum);
  state.SetItemsProcessed(static_cast<int64_t>(state.iterations()));
  state.SetBytesProcessed(total_bytes);
}

// Measures multi-column MemComparable key encoding/decoding across `INT8`,
// chunk-delimited `TEXT` (6..20B crossing 8B boundaries), and 128-bit
// `NUMERIC(18,2)`.
void BM_KeyCodec_EncodeDecodeComposite(benchmark::State& state) {
  const std::array<LogicalType, 3> types = {
      LogicalType{TypeId::INT8},
      LogicalType{TypeId::TEXT},
      LogicalType::Numeric(18, 2),
  };

  std::vector<std::array<Value, 3>> tuples;
  tuples.reserve(kKeySampleCount);
  for (size_t i = 0; i < kKeySampleCount; ++i) {
    std::string txt = "tenant_" + std::to_string(i % 64);
    if (i % 3 == 0) {
      txt.append("_extra_seg");
    }
    const Int128 scaled =
        static_cast<Int128>(i) * Int128{12345} - Int128{500000};
    tuples.push_back({
        Value::MakeInt8(static_cast<int64_t>(i) * 97LL - 1000LL),
        Value::MakeText(std::move(txt)),
        Value::MakeNumeric(scaled, 18, 2),
    });
  }

  std::string encoded;
  encoded.reserve(128);
  size_t idx = 0;
  int64_t total_bytes = 0;
  int64_t checksum = 0;

  for (auto _ : state) {
    encoded.clear();
    for (const Value& v : tuples[idx]) {
      KeyCodec::EncodeValueAsc(v, &encoded);
    }

    std::string_view cursor = encoded;
    for (size_t c = 0; c < types.size(); ++c) {
      auto dec = KeyCodec::DecodeValueAsc(types[c], &cursor);
      if (!dec.ok()) {
        state.SkipWithError(std::string(dec.status().message()));
        break;
      }
      if (c == 0) {
        checksum += dec.value().GetInt8();
      }
    }

    total_bytes += static_cast<int64_t>(encoded.size());
    idx = (idx + 1) & kKeySampleMask;
  }

  benchmark::DoNotOptimize(checksum);
  state.SetItemsProcessed(static_cast<int64_t>(state.iterations()));
  state.SetBytesProcessed(total_bytes);
}

// -----------------------------------------------------------------------------
// 3. TupleDataCollection Benchmarks (`TupleDataCollection/*`)
// -----------------------------------------------------------------------------

// Measures block-allocated `TupleDataCollection::AppendChunk` + full
// `GatherRangeToChunk` scan over mixed `INT8`/`FLOAT8`/`TEXT` rows exercising
// both inline (`<= 12B`) and out-of-line arena (`> 12B`) `CompactStringSlot`s.
void BM_TupleDataCollection_AppendAndScan(benchmark::State& state) {
  const size_t total_rows = static_cast<size_t>(state.range(0));
  const std::vector<LogicalType> types = {
      LogicalType{TypeId::INT8},
      LogicalType{TypeId::FLOAT8},
      LogicalType{TypeId::TEXT},
  };
  const RowLayout layout(types);

  const size_t num_chunks = total_rows / kStandardVectorSize;
  std::vector<DataChunk> input_chunks(num_chunks);
  for (size_t c = 0; c < num_chunks; ++c) {
    input_chunks[c].Initialize(types, kStandardVectorSize);
    for (size_t r = 0; r < kStandardVectorSize; ++r) {
      const size_t global_r = c * kStandardVectorSize + r;
      input_chunks[c].data(0).SetInt8(r, static_cast<int64_t>(global_r));
      input_chunks[c].data(1).SetFloat8(r, static_cast<double>(global_r) * 0.5);
      // Alternate inline (<= 12B) and heap-arena (> 12B) strings evenly.
      if ((global_r & 1u) == 0u) {
        input_chunks[c].data(2).SetText(r, "tag_" + std::to_string(r % 100));
      } else {
        input_chunks[c].data(2).SetText(
            r, "heap_payload_row_" + std::to_string(global_r) + "_abcdefgh");
      }
    }
    input_chunks[c].SetCardinality(kStandardVectorSize);
  }

  DataChunk scan_chunk;
  scan_chunk.Initialize(types, kStandardVectorSize);
  int64_t total_bytes = 0;
  int64_t checksum = 0;

  for (auto _ : state) {
    // Pool must outlive `TupleDataCollection` so teardown releases cleanly.
    RootMemoryPool root_pool;
    OperatorMemoryPool op_pool(&root_pool);
    TupleDataCollection tdc(layout, &op_pool);

    for (const DataChunk& chunk : input_chunks) {
      tdc.AppendChunk(chunk);
    }

    for (uint64_t offset = 0; offset < total_rows;
         offset += kStandardVectorSize) {
      tdc.GatherRangeToChunk(offset, kStandardVectorSize, 0, types.size(),
                             &scan_chunk);
      checksum += scan_chunk.data(0).GetInt8(0);
    }

    total_bytes += static_cast<int64_t>(tdc.ResidentBytes());
  }

  benchmark::DoNotOptimize(checksum);
  state.SetItemsProcessed(static_cast<int64_t>(state.iterations()) *
                          static_cast<int64_t>(total_rows));
  state.SetBytesProcessed(total_bytes);
}

// -----------------------------------------------------------------------------
// 4. SwissTable Benchmarks (`SwissTable/*`)
// -----------------------------------------------------------------------------

// Measures `LinearProbingHashTable` dynamic build including incremental 2x
// rehashes, 16-byte SIMD salt matching, and `OperatorMemoryPool` accounting.
void BM_SwissTable_Build(benchmark::State& state) {
  const size_t n = static_cast<size_t>(state.range(0));
  const SwissTableWorkload wl = MakeSwissTableWorkload(n);

  int64_t total_bytes = 0;
  size_t total_inserted = 0;

  for (auto _ : state) {
    RootMemoryPool root_pool;
    OperatorMemoryPool op_pool(&root_pool);
    LinearProbingHashTable ht(&op_pool);

    for (uint64_t i = 0; i < n; ++i) {
      auto [ptr, inserted] =
          ht.Emplace(wl.build_hashes[i], i,
                     [i](uint64_t payload) noexcept { return payload == i; });
      total_inserted += inserted ? 1u : 0u;
      benchmark::DoNotOptimize(ptr);
    }

    total_bytes += static_cast<int64_t>(ht.MemoryBytes());
  }

  benchmark::DoNotOptimize(total_inserted);
  state.SetItemsProcessed(static_cast<int64_t>(state.iterations()) *
                          static_cast<int64_t>(n));
  state.SetBytesProcessed(total_bytes);
}

// Measures randomized `LinearProbingHashTable::Find` probe hits across L1
// (1K), L2/LLC (64K), and DRAM-resident (512K) table sizes.
void BM_SwissTable_ProbeHit(benchmark::State& state) {
  const size_t n = static_cast<size_t>(state.range(0));
  const SwissTableWorkload wl = MakeSwissTableWorkload(n);

  RootMemoryPool root_pool;
  OperatorMemoryPool op_pool(&root_pool);
  LinearProbingHashTable ht(&op_pool);
  ht.Reserve(n);
  for (uint64_t i = 0; i < n; ++i) {
    (void)ht.InsertUnique(wl.build_hashes[i], i);
  }

  const size_t mask = n - 1;
  size_t offset = 0;
  size_t hits = 0;

  for (auto _ : state) {
    for (size_t k = 0; k < kProbeBatchSize; ++k) {
      const size_t p = (offset + k) & mask;
      const uint64_t expected_key = wl.probe_hit_keys[p];
      const uint64_t* found = ht.Find(
          wl.probe_hit_hashes[p], [expected_key](uint64_t payload) noexcept {
            return payload == expected_key;
          });
      if (found != nullptr) {
        hits += *found;
      }
    }
    offset = (offset + kProbeBatchSize) & mask;
  }

  benchmark::DoNotOptimize(hits);
  state.SetItemsProcessed(static_cast<int64_t>(state.iterations()) *
                          static_cast<int64_t>(kProbeBatchSize));
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          static_cast<int64_t>(kProbeBatchSize) *
                          static_cast<int64_t>(sizeof(uint64_t)));
}

// Measures randomized `LinearProbingHashTable::Find` miss latency (fast
// negative filtering via SIMD empty/salt masks without payload dereference).
void BM_SwissTable_ProbeMiss(benchmark::State& state) {
  const size_t n = static_cast<size_t>(state.range(0));
  const SwissTableWorkload wl = MakeSwissTableWorkload(n);

  RootMemoryPool root_pool;
  OperatorMemoryPool op_pool(&root_pool);
  LinearProbingHashTable ht(&op_pool);
  ht.Reserve(n);
  for (uint64_t i = 0; i < n; ++i) {
    (void)ht.InsertUnique(wl.build_hashes[i], i);
  }

  const size_t mask = n - 1;
  size_t offset = 0;
  size_t hits = 0;

  for (auto _ : state) {
    for (size_t k = 0; k < kProbeBatchSize; ++k) {
      const size_t p = (offset + k) & mask;
      const uint64_t expected_key = wl.probe_miss_keys[p];
      const uint64_t* found = ht.Find(
          wl.probe_miss_hashes[p], [expected_key](uint64_t payload) noexcept {
            return payload == expected_key;
          });
      if (found != nullptr) {
        hits += *found + 1u;
      }
    }
    offset = (offset + kProbeBatchSize) & mask;
  }

  benchmark::DoNotOptimize(hits);
  state.SetItemsProcessed(static_cast<int64_t>(state.iterations()) *
                          static_cast<int64_t>(kProbeBatchSize));
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          static_cast<int64_t>(kProbeBatchSize) *
                          static_cast<int64_t>(sizeof(uint64_t)));
}

// -----------------------------------------------------------------------------
// Benchmark Registration
// -----------------------------------------------------------------------------

BENCHMARK(BM_RowCodec_EncodeLiveRow)
    ->Name("RowCodec/EncodeLiveRow")
    ->Arg(5)
    ->Arg(50);

BENCHMARK(BM_RowCodec_LiveRowBuilder)
    ->Name("RowCodec/LiveRowBuilder")
    ->Arg(5)
    ->Arg(50);

BENCHMARK(BM_RowCodec_DecodeFull)->Name("RowCodec/DecodeFull")->Arg(5)->Arg(50);

BENCHMARK(BM_RowCodec_DecodeProjectedNarrow)
    ->Name("RowCodec/DecodeProjectedNarrow")
    ->Arg(50);

BENCHMARK(BM_RowCodec_ForEachProjectedNarrow)
    ->Name("RowCodec/ForEachProjectedNarrow")
    ->Arg(50);

BENCHMARK(BM_KeyCodec_EncodeDecodePkInt8)->Name("KeyCodec/EncodeDecodePkInt8");

BENCHMARK(BM_KeyCodec_EncodeDecodeComposite)
    ->Name("KeyCodec/EncodeDecodeComposite");

BENCHMARK(BM_TupleDataCollection_AppendAndScan)
    ->Name("TupleDataCollection/AppendAndScan")
    ->Arg(4096)
    ->Arg(65536);

BENCHMARK(BM_SwissTable_Build)
    ->Name("SwissTable/Build")
    ->Arg(1024)
    ->Arg(65536)
    ->Arg(524288);

BENCHMARK(BM_SwissTable_ProbeHit)
    ->Name("SwissTable/ProbeHit")
    ->Arg(1024)
    ->Arg(65536)
    ->Arg(524288);

BENCHMARK(BM_SwissTable_ProbeMiss)
    ->Name("SwissTable/ProbeMiss")
    ->Arg(1024)
    ->Arg(65536)
    ->Arg(524288);

}  // namespace
}  // namespace rocksql
