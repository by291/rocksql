// =============================================================================
// benchmarks/micro/bench_columnar_exec.cpp — Columnar & Vectorized Execution
// =============================================================================
//
// Layer 1 Google Benchmark suite measuring RockSQL's PAX columnar storage
// engine and vectorized expression evaluation primitives:
//   - `PaxCodec/*`: `EncodePaxMiniBlock` and `DecodePaxMiniBlockToVector`
//     across all 5 `PaxEncoding` strategies (`RLE`, `DICTIONARY`,
//     `FOR_BITPACK`, `DELTA_BITPACK`, `PLAIN`) × 3 outer compression modes
//     (`NONE`, `LZ4`, `ZSTD`) on 4096-row `PaxRawColumnSlice`s, recording
//     `compression_ratio`.
//   - `PaxSegment/*`: `PaxSegmentReader` full narrow scan, RowGroup ZoneMap
//     pruning (`grp BETWEEN 8 AND 15`), and Mini-Block Late Materialization
//     (`tag = 999`) over a 50-column, 20,480-row (5 × 4096 RowGroup) `.pax`
//     segment (4 narrow + 46 wide `TEXT` columns), recording `pax_bytes`.
//   - `VectorExpr/*`: stateful `ExpressionExecutor` throughput on 1024-row
//     `DataChunk`s for `(a * b) + c` (`INT8` / `FLOAT8`) and range filtering
//     (`a >= 256 AND a < 768`) producing a `SelectionVector`.
// =============================================================================

#include <benchmark/benchmark.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "columnar/pax_codec.hpp"
#include "columnar/pax_format.hpp"
#include "columnar/pax_segment_reader.hpp"
#include "columnar/pax_segment_writer.hpp"
#include "common/base/binary_codec.hpp"
#include "common/base/expr_enums.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/validity_mask.hpp"
#include "common/vector/vector.hpp"
#include "execution/expression_executor.hpp"
#include "plan/physical_expr.hpp"
#include "runtime/memory_pool.hpp"
#include "storage/scan_predicate.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

constexpr uint32_t kPaxMiniBlockBenchRows = kMiniBlockRows;  // 4,096 rows
constexpr uint32_t kSegmentRowGroupRows = 4096;
constexpr uint32_t kSegmentMiniBlockRows = 1024;
constexpr uint32_t kSegmentRowGroupCount = 5;
constexpr uint32_t kSegmentTotalRows =
    kSegmentRowGroupRows * kSegmentRowGroupCount;  // 20,480 rows
constexpr size_t kSegmentWideTextCols = 46;
constexpr size_t kSegmentTotalCols = 4 + kSegmentWideTextCols;  // 50 columns

void EnsureKernelsRegisteredOnce() {
  static std::once_flag once;
  std::call_once(once, []() { execution::EnsureConstEvalRegistered(); });
}

// -----------------------------------------------------------------------------
// 1. PaxCodec Mini-Block Datasets & Benchmarks (`PaxCodec/*`)
// -----------------------------------------------------------------------------

// Holds backing storage and a bound `PaxRawColumnSlice` for one 4096-row
// Mini-Block input tailored to a specific `PaxEncoding`.
struct PaxSliceInput {
  std::vector<int64_t> i64_vals;
  std::vector<uint64_t> u64_vals;
  std::string varlen_bytes;
  std::vector<uint64_t> varlen_offsets;
  PaxRawColumnSlice slice;
  size_t raw_bytes = 0;
};

PaxSliceInput MakePaxSliceInput(PaxEncoding encoding) {
  PaxSliceInput out;
  out.slice.start_row = 0;
  out.slice.row_count = kPaxMiniBlockBenchRows;
  out.slice.valid = nullptr;  // All non-NULL to isolate encoding speed.

  switch (encoding) {
    case PaxEncoding::RLE: {
      // 64-row runs across 4096 `INT8` values (64 runs total).
      out.slice.type = LogicalType{TypeId::INT8};
      out.i64_vals.resize(kPaxMiniBlockBenchRows);
      for (uint32_t i = 0; i < kPaxMiniBlockBenchRows; ++i) {
        out.i64_vals[i] = static_cast<int64_t>(i / 64u) * 100LL;
      }
      out.slice.i64s = out.i64_vals.data();
      out.raw_bytes = out.i64_vals.size() * sizeof(int64_t);
      break;
    }

    case PaxEncoding::DICTIONARY: {
      // 16 distinct 16-byte category labels interleaved evenly across 4096
      // `TEXT` rows, representing typical low-cardinality string columns.
      out.slice.type = LogicalType{TypeId::TEXT};
      out.varlen_offsets.reserve(kPaxMiniBlockBenchRows + 1u);
      out.varlen_bytes.reserve(kPaxMiniBlockBenchRows * 16u);
      out.varlen_offsets.push_back(0);
      for (uint32_t i = 0; i < kPaxMiniBlockBenchRows; ++i) {
        const uint32_t cat = i % 16u;
        char buf[16] = "category_lbl_00";
        buf[13] = static_cast<char>('0' + (cat / 10u));
        buf[14] = static_cast<char>('0' + (cat % 10u));
        out.varlen_bytes.append(buf, 15u);
        out.varlen_offsets.push_back(out.varlen_bytes.size());
      }
      out.slice.varlen_bytes = out.varlen_bytes.data();
      out.slice.varlen_offsets = out.varlen_offsets.data();
      out.raw_bytes = out.varlen_bytes.size();
      break;
    }

    case PaxEncoding::FOR_BITPACK: {
      // Unsorted narrow-range `INT8` values spanning `[1e9, 1e9 + 4095]`
      // (12-bit Frame-of-Reference bit-packing).
      out.slice.type = LogicalType{TypeId::INT8};
      out.i64_vals.resize(kPaxMiniBlockBenchRows);
      for (uint32_t i = 0; i < kPaxMiniBlockBenchRows; ++i) {
        const uint32_t permuted = (i * 73u + 19u) % kPaxMiniBlockBenchRows;
        out.i64_vals[i] = 1'000'000'000LL + static_cast<int64_t>(permuted);
      }
      out.slice.i64s = out.i64_vals.data();
      out.raw_bytes = out.i64_vals.size() * sizeof(int64_t);
      break;
    }

    case PaxEncoding::DELTA_BITPACK: {
      // Monotonically increasing timestamp-like `INT8` values with small deltas
      // (`[7..11]`), representative of time-ordered event logs.
      out.slice.type = LogicalType{TypeId::INT8};
      out.i64_vals.resize(kPaxMiniBlockBenchRows);
      int64_t cur = 1'700'000'000'000LL;
      for (uint32_t i = 0; i < kPaxMiniBlockBenchRows; ++i) {
        cur += 7LL + static_cast<int64_t>(i % 5u);
        out.i64_vals[i] = cur;
      }
      out.slice.i64s = out.i64_vals.data();
      out.raw_bytes = out.i64_vals.size() * sizeof(int64_t);
      break;
    }

    case PaxEncoding::DELTA_OF_DELTA: {
      // Regular 1-second cadence timestamps with small jitter (`±50` us).
      out.slice.type = LogicalType{TypeId::TIMESTAMPTZ};
      out.i64_vals.resize(kPaxMiniBlockBenchRows);
      for (uint32_t i = 0; i < kPaxMiniBlockBenchRows; ++i) {
        const int64_t jitter = static_cast<int64_t>(i % 7u) - 3LL;
        out.i64_vals[i] = 800'000'000'000'000LL +
                          static_cast<int64_t>(i) * 1'000'000LL + jitter;
      }
      out.slice.i64s = out.i64_vals.data();
      out.raw_bytes = out.i64_vals.size() * sizeof(int64_t);
      break;
    }

    case PaxEncoding::ALP: {
      // 2-decimal IoT telemetry temperatures (`20.00 .. 60.95` C).
      out.slice.type = LogicalType{TypeId::FLOAT8};
      out.u64_vals.resize(kPaxMiniBlockBenchRows);
      for (uint32_t i = 0; i < kPaxMiniBlockBenchRows; ++i) {
        const double v = 20.0 + static_cast<double>(i % 500u) * 0.05;
        out.u64_vals[i] = std::bit_cast<uint64_t>(v);
      }
      out.slice.u64s = out.u64_vals.data();
      out.raw_bytes = out.u64_vals.size() * sizeof(double);
      break;
    }

    case PaxEncoding::CHIMP128: {
      // Smooth high-precision scientific floating-point waveform.
      out.slice.type = LogicalType{TypeId::FLOAT8};
      out.u64_vals.resize(kPaxMiniBlockBenchRows);
      for (uint32_t i = 0; i < kPaxMiniBlockBenchRows; ++i) {
        const double v =
            std::sin(static_cast<double>(i) * 0.017453292519943295) * 100.0;
        out.u64_vals[i] = std::bit_cast<uint64_t>(v);
      }
      out.slice.u64s = out.u64_vals.data();
      out.raw_bytes = out.u64_vals.size() * sizeof(double);
      break;
    }

    case PaxEncoding::PLAIN: {
      // 4096 unique ~56-byte patterned event `TEXT` strings: all distinct
      // (disqualifying RLE/DICTIONARY/bitpack) while still compressible by
      // outer LZ4 and ZSTD block compression.
      out.slice.type = LogicalType{TypeId::TEXT};
      out.varlen_offsets.reserve(kPaxMiniBlockBenchRows + 1u);
      out.varlen_bytes.reserve(kPaxMiniBlockBenchRows * 60u);
      out.varlen_offsets.push_back(0);
      for (uint32_t i = 0; i < kPaxMiniBlockBenchRows; ++i) {
        out.varlen_bytes.append("evt_");
        char num_buf[16];
        auto [ptr, ec] = std::to_chars(num_buf, num_buf + sizeof(num_buf), i);
        (void)ec;
        out.varlen_bytes.append(num_buf, static_cast<size_t>(ptr - num_buf));
        out.varlen_bytes.append("_shard_");
        out.varlen_bytes.push_back(static_cast<char>('0' + (i % 8u)));
        out.varlen_bytes.append("_payload_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa");
        out.varlen_offsets.push_back(out.varlen_bytes.size());
      }
      out.slice.varlen_bytes = out.varlen_bytes.data();
      out.slice.varlen_offsets = out.varlen_offsets.data();
      out.raw_bytes = out.varlen_bytes.size();
      break;
    }
  }

  return out;
}

// Measures `EncodePaxMiniBlock` throughput and resulting end-to-end
// compression ratio (`raw_input_bytes / encoded_payload_bytes`) for one
// `(PaxEncoding, ColumnarCompression)` pair.
void BM_PaxCodec_Encode(benchmark::State& state, PaxEncoding enc,
                        ColumnarCompression comp) {
  const PaxSliceInput input = MakePaxSliceInput(enc);

  size_t last_encoded_bytes = 0;

  for (auto _ : state) {
    auto res = EncodePaxMiniBlock(input.slice, comp, /*zstd_level=*/3, enc);
    if (!res.ok()) {
      state.SkipWithError(std::string(res.status().message()));
      break;
    }
    if (res.value().meta.encoding != enc) {
      state.SkipWithError("EncodePaxMiniBlock did not honor forced encoding");
      break;
    }

    last_encoded_bytes = res.value().payload.size();
    const char* ptr = res.value().payload.data();
    benchmark::DoNotOptimize(ptr);
    benchmark::ClobberMemory();
  }

  state.SetItemsProcessed(static_cast<int64_t>(state.iterations()) *
                          static_cast<int64_t>(kPaxMiniBlockBenchRows));
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          static_cast<int64_t>(input.raw_bytes));
  state.counters["compression_ratio"] = benchmark::Counter(
      (last_encoded_bytes > 0) ? static_cast<double>(input.raw_bytes) /
                                     static_cast<double>(last_encoded_bytes)
                               : 0.0);
}

// Measures `DecodePaxMiniBlockToVector` throughput (XXH3-64 verification,
// decompression, and decoding into a reused `Vector`) for one
// `(PaxEncoding, ColumnarCompression)` pair.
void BM_PaxCodec_Decode(benchmark::State& state, PaxEncoding enc,
                        ColumnarCompression comp) {
  const PaxSliceInput input = MakePaxSliceInput(enc);
  auto enc_res = EncodePaxMiniBlock(input.slice, comp, /*zstd_level=*/3, enc);
  if (!enc_res.ok()) {
    state.SkipWithError(std::string(enc_res.status().message()));
    return;
  }
  const EncodedMiniBlock encoded = std::move(enc_res).value();
  if (encoded.meta.encoding != enc) {
    state.SkipWithError("EncodePaxMiniBlock did not honor forced encoding");
    return;
  }

  Vector out_vec(input.slice.type, kPaxMiniBlockBenchRows);
  PaxDecodeScratch scratch;

  for (auto _ : state) {
    const Status st = DecodePaxMiniBlockToVector(
        encoded.meta, input.slice.type, encoded.payload, &out_vec,
        /*optional_sel=*/nullptr, /*sel_count=*/0, &scratch);
    if (!st.ok()) {
      state.SkipWithError(std::string(st.message()));
      break;
    }

    const void* ptr =
        (input.slice.type.id == TypeId::TEXT)
            ? static_cast<const void*>(out_vec.GetData<std::string_view>())
            : static_cast<const void*>(out_vec.GetData<int64_t>());
    benchmark::DoNotOptimize(ptr);
    benchmark::ClobberMemory();
  }

  state.SetItemsProcessed(static_cast<int64_t>(state.iterations()) *
                          static_cast<int64_t>(kPaxMiniBlockBenchRows));
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          static_cast<int64_t>(input.raw_bytes));
  state.counters["compression_ratio"] =
      benchmark::Counter((!encoded.payload.empty())
                             ? static_cast<double>(input.raw_bytes) /
                                   static_cast<double>(encoded.payload.size())
                             : 0.0);
}

// -----------------------------------------------------------------------------
// 2. PaxSegment Wide-Table Scan Benchmarks (`PaxSegment/*`)
// -----------------------------------------------------------------------------

// Fixture generating a 50-column (4 narrow + 46 wide `TEXT`), 20,480-row
// (5 × 4096-row RowGroup, 4 × 1024-row Mini-Block per RowGroup) ZSTD `.pax`
// segment in a temporary directory cleaned up deterministically in `TearDown`.
class PaxSegmentFixture : public benchmark::Fixture {
 public:
  void SetUp(const benchmark::State& state) override {
    (void)state;
    static std::atomic<uint64_t> dir_seq{0};
    temp_dir_ = fs::temp_directory_path() /
                ("rocksql_bench_pax_" + std::to_string(++dir_seq) + "_" +
                 std::to_string(static_cast<uint64_t>(::getpid())));
    std::error_code ec;
    fs::remove_all(temp_dir_, ec);
    fs::create_directories(temp_dir_, ec);

    table_ = std::make_shared<TableCatalogEntry>();
    table_->table_id = 100;
    table_->storage_id = 100;
    table_->schema_name = "public";
    table_->table_name = "wide_bench";
    table_->schema_version = 1;
    table_->columns.reserve(kSegmentTotalCols);
    table_->columns.push_back(
        ColumnDef{0, "id", LogicalType{TypeId::INT8}, false});
    table_->columns.push_back(
        ColumnDef{1, "grp", LogicalType{TypeId::INT4}, false});
    table_->columns.push_back(
        ColumnDef{2, "val", LogicalType{TypeId::INT8}, false});
    table_->columns.push_back(
        ColumnDef{3, "tag", LogicalType{TypeId::INT4}, false});
    for (size_t c = 0; c < kSegmentWideTextCols; ++c) {
      table_->columns.push_back(ColumnDef{
          static_cast<uint32_t>(4 + c),
          "p" + std::to_string(c + 1),
          LogicalType{TypeId::TEXT},
          false,
      });
    }
    table_->next_col_id = static_cast<uint32_t>(kSegmentTotalCols);
    table_->pk_col_indices = {0};

    std::vector<LogicalType> col_types;
    col_types.reserve(kSegmentTotalCols);
    for (const ColumnDef& col : table_->columns) {
      col_types.push_back(col.type);
    }

    const std::string seg_path = (temp_dir_ / "wide_20480.pax").string();
    PaxWriterOptions opts;
    opts.row_group_target_rows = kSegmentRowGroupRows;
    opts.mini_block_rows = kSegmentMiniBlockRows;
    opts.compression = ColumnarCompression::ZSTD;
    opts.fsync_on_finish = false;

    PaxSegmentWriter writer(table_, /*segment_id=*/1, seg_path, opts,
                            &root_pool_);
    if (const Status st = writer.Open(); !st.ok()) {
      return;
    }

    DataChunk batch;
    batch.Initialize(col_types, kStandardVectorSize);
    std::vector<std::string> pk_storage(kStandardVectorSize);
    std::vector<std::string_view> pk_views(kStandardVectorSize);
    std::vector<uint64_t> ts_batch(kStandardVectorSize);

    // Precompute per-column prefix + 40-char padding outside the row loop and
    // stamp each cell with its row id via `std::to_chars` so wide `TEXT`
    // columns have realistic per-row entropy matching the HTAP benchmark table.
    std::vector<std::string> col_prefixes(kSegmentWideTextCols);
    std::vector<std::string> col_suffixes(kSegmentWideTextCols);
    for (size_t c = 0; c < kSegmentWideTextCols; ++c) {
      col_prefixes[c] = "c" + std::to_string(c + 1) + "_";
      col_suffixes[c] =
          "_" + std::string(40, static_cast<char>('a' + (c % 26)));
    }
    std::string cell_buf;
    cell_buf.reserve(64);

    for (uint32_t base = 0; base < kSegmentTotalRows;
         base += static_cast<uint32_t>(kStandardVectorSize)) {
      batch.Reset();
      for (size_t r = 0; r < kStandardVectorSize; ++r) {
        const uint32_t g = base + static_cast<uint32_t>(r);
        const int64_t id = static_cast<int64_t>(g);
        // `grp` spans [0..7] in RG0, [8..15] in RG1, ..., [32..39] in RG4.
        const int32_t grp = static_cast<int32_t>(g / 512u);
        const int64_t val = static_cast<int64_t>((g * 37u) % 1000u + 1u);
        // `tag == 999` appears solely in 8 rows of Mini-Block 1 inside each
        // RowGroup (rows [1024..1031] mod 4096) so ZoneMaps keep all 5
        // RowGroups while 15 of 20 Mini-Blocks skip Stage-2 wide reads.
        const uint32_t rg_off = g % kSegmentRowGroupRows;
        const int32_t tag = (rg_off >= kSegmentMiniBlockRows &&
                             rg_off < kSegmentMiniBlockRows + 8u)
                                ? 999
                                : static_cast<int32_t>(g % 100u);

        pk_storage[r].clear();
        binary_codec::AppendU64Be(&pk_storage[r], static_cast<uint64_t>(id));
        pk_views[r] = pk_storage[r];
        ts_batch[r] = 1000ULL + g;

        batch.data(0).SetInt8(r, id);
        batch.data(1).SetInt4(r, grp);
        batch.data(2).SetInt8(r, val);
        batch.data(3).SetInt4(r, tag);

        char row_num[16];
        auto [num_end, num_ec] =
            std::to_chars(row_num, row_num + sizeof(row_num), g);
        (void)num_ec;
        const std::string_view row_sv(row_num,
                                      static_cast<size_t>(num_end - row_num));

        for (size_t c = 0; c < kSegmentWideTextCols; ++c) {
          cell_buf.clear();
          cell_buf.append(col_prefixes[c]);
          cell_buf.append(row_sv);
          cell_buf.append(col_suffixes[c]);
          batch.data(4 + c).SetText(r, cell_buf);
        }
      }
      batch.SetCardinality(kStandardVectorSize);
      if (const Status st = writer.AppendBatch(batch, pk_views, ts_batch);
          !st.ok()) {
        writer.Abort();
        return;
      }
    }

    auto meta_res = writer.Finish();
    if (!meta_res.ok()) {
      return;
    }

    auto reader_res = PaxSegmentReader::Open(seg_path, &root_pool_);
    if (reader_res.ok()) {
      reader_ = std::move(reader_res).value();
    }
  }

  void TearDown(const benchmark::State& state) override {
    (void)state;
    if (reader_ != nullptr) {
      reader_->Close();
      reader_.reset();
    }
    table_.reset();
    if (!temp_dir_.empty()) {
      std::error_code ec;
      fs::remove_all(temp_dir_, ec);
      temp_dir_.clear();
    }
  }

  ~PaxSegmentFixture() override {
    if (reader_ != nullptr) {
      reader_->Close();
      reader_.reset();
    }
    if (!temp_dir_.empty()) {
      std::error_code ec;
      fs::remove_all(temp_dir_, ec);
    }
  }

 protected:
  // `root_pool_` is declared before `reader_` so any cached metadata bytes
  // release while the pool is still alive.
  RootMemoryPool root_pool_;
  fs::path temp_dir_;
  std::shared_ptr<TableCatalogEntry> table_;
  std::unique_ptr<PaxSegmentReader> reader_;
};

// Scans 3 narrow columns (`id`, `grp`, `val`) across all 5 RowGroups and 20
// Mini-Blocks, skipping the 46 wide `TEXT` columns by column projection.
BENCHMARK_DEFINE_F(PaxSegmentFixture, FullScan)(benchmark::State& state) {
  if (reader_ == nullptr || reader_->RowGroupCount() != kSegmentRowGroupCount) {
    state.SkipWithError("PaxSegmentFixture setup failed");
    return;
  }

  const std::array<uint32_t, 3> proj_cols = {0, 1, 2};
  std::array<Vector, 3> vecs = {
      Vector(LogicalType{TypeId::INT8}, kSegmentMiniBlockRows),
      Vector(LogicalType{TypeId::INT4}, kSegmentMiniBlockRows),
      Vector(LogicalType{TypeId::INT8}, kSegmentMiniBlockRows),
  };
  PaxDecodeScratch scratch;

  uint64_t last_pax_bytes = 0;
  int64_t checksum = 0;

  for (auto _ : state) {
    uint64_t pax_bytes = 0;
    uint32_t total_rows = 0;

    for (uint32_t rg = 0; rg < reader_->RowGroupCount(); ++rg) {
      const uint32_t mb_count = reader_->RowGroup(rg).MiniBlockCount();
      for (uint32_t mb = 0; mb < mb_count; ++mb) {
        const uint32_t mb_rows =
            reader_->FindColumn(rg, 0)->mini_blocks[mb].row_count;
        for (size_t c = 0; c < proj_cols.size(); ++c) {
          const uint32_t col_id = proj_cols[c];
          const Status st = reader_->DecodeMiniBlockColumn(
              rg, mb, col_id, table_->columns[col_id].type, &vecs[c], nullptr,
              0, std::nullopt, &pax_bytes, &scratch);
          if (!st.ok()) {
            state.SkipWithError(std::string(st.message()));
            return;
          }
        }
        checksum += vecs[2].GetInt8(0);
        total_rows += mb_rows;
      }
    }

    if (total_rows != kSegmentTotalRows) {
      state.SkipWithError("Unexpected row count in PaxSegment/FullScan");
      return;
    }
    last_pax_bytes = pax_bytes;
  }

  benchmark::DoNotOptimize(checksum);
  state.SetItemsProcessed(static_cast<int64_t>(state.iterations()) *
                          static_cast<int64_t>(kSegmentTotalRows));
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          static_cast<int64_t>(last_pax_bytes));
  state.counters["pax_bytes"] =
      benchmark::Counter(static_cast<double>(last_pax_bytes));
}

// Evaluates `WHERE grp BETWEEN 8 AND 15` across all 5 RowGroup ZoneMaps,
// skipping 4 of 5 RowGroups at zero disk I/O and decoding only RowGroup 1.
BENCHMARK_DEFINE_F(PaxSegmentFixture, ZoneMapPruned)(benchmark::State& state) {
  if (reader_ == nullptr || reader_->RowGroupCount() != kSegmentRowGroupCount) {
    state.SkipWithError("PaxSegmentFixture setup failed");
    return;
  }

  PushedColumnPredicate pred;
  pred.col_idx = 1;
  pred.col_id = 1;
  pred.op = ScanPredOp::BETWEEN;
  pred.literal = Value::MakeInt4(8);
  pred.literal_hi = Value::MakeInt4(15);
  if (const Status st =
          PopulatePushedPredicateEncodings(LogicalType{TypeId::INT4}, &pred);
      !st.ok()) {
    state.SkipWithError(std::string(st.message()));
    return;
  }

  const std::array<uint32_t, 3> proj_cols = {0, 1, 2};
  std::array<Vector, 3> vecs = {
      Vector(LogicalType{TypeId::INT8}, kSegmentMiniBlockRows),
      Vector(LogicalType{TypeId::INT4}, kSegmentMiniBlockRows),
      Vector(LogicalType{TypeId::INT8}, kSegmentMiniBlockRows),
  };
  PaxDecodeScratch scratch;
  SelectionVector sel;

  uint64_t last_pax_bytes = 0;
  int64_t checksum = 0;

  for (auto _ : state) {
    uint64_t pax_bytes = 0;
    uint32_t matched_rows = 0;

    for (uint32_t rg = 0; rg < reader_->RowGroupCount(); ++rg) {
      if (reader_->CanPruneRowGroup(rg, {&pred, 1}) !=
          ZoneMapPruneResult::KEEP) {
        continue;
      }

      const uint32_t mb_count = reader_->RowGroup(rg).MiniBlockCount();
      for (uint32_t mb = 0; mb < mb_count; ++mb) {
        const uint32_t mb_rows =
            reader_->FindColumn(rg, 0)->mini_blocks[mb].row_count;
        for (size_t c = 0; c < proj_cols.size(); ++c) {
          const uint32_t col_id = proj_cols[c];
          const Status st = reader_->DecodeMiniBlockColumn(
              rg, mb, col_id, table_->columns[col_id].type, &vecs[c], nullptr,
              0, std::nullopt, &pax_bytes, &scratch);
          if (!st.ok()) {
            state.SkipWithError(std::string(st.message()));
            return;
          }
        }
        sel.clear();
        uint32_t sel_count = mb_rows;
        EvalPushedPredicateOnVector(pred, vecs[1], mb_rows, &sel, &sel_count);
        matched_rows += sel_count;
        if (sel_count > 0) {
          checksum += vecs[2].GetInt8(sel.get_index(0));
        }
      }
    }

    if (matched_rows != kSegmentRowGroupRows) {
      state.SkipWithError(
          "Unexpected matched rows in PaxSegment/ZoneMapPruned");
      return;
    }
    last_pax_bytes = pax_bytes;
  }

  benchmark::DoNotOptimize(checksum);
  state.SetItemsProcessed(static_cast<int64_t>(state.iterations()) *
                          static_cast<int64_t>(kSegmentTotalRows));
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          static_cast<int64_t>(last_pax_bytes));
  state.counters["pax_bytes"] =
      benchmark::Counter(static_cast<double>(last_pax_bytes));
}

// Evaluates `WHERE tag = 999` across all 20 Mini-Blocks: Stage 1 decodes only
// `tag`, skipping Stage-2 disk reads (`sel_count == 0`) on 15/20 Mini-Blocks
// and compactly materializing wide `TEXT` columns (`p01`, `p02`) for only the
// 40 surviving rows.
BENCHMARK_DEFINE_F(PaxSegmentFixture,
                   LateMaterialize)(benchmark::State& state) {
  if (reader_ == nullptr || reader_->RowGroupCount() != kSegmentRowGroupCount) {
    state.SkipWithError("PaxSegmentFixture setup failed");
    return;
  }

  PushedColumnPredicate pred;
  pred.col_idx = 3;
  pred.col_id = 3;
  pred.op = ScanPredOp::EQ;
  pred.literal = Value::MakeInt4(999);
  if (const Status st =
          PopulatePushedPredicateEncodings(LogicalType{TypeId::INT4}, &pred);
      !st.ok()) {
    state.SkipWithError(std::string(st.message()));
    return;
  }

  Vector tag_vec(LogicalType{TypeId::INT4}, kSegmentMiniBlockRows);
  const std::array<uint32_t, 3> stage2_cols = {0, 4, 5};
  std::array<Vector, 3> stage2_vecs = {
      Vector(LogicalType{TypeId::INT8}, kSegmentMiniBlockRows),
      Vector(LogicalType{TypeId::TEXT}, kSegmentMiniBlockRows),
      Vector(LogicalType{TypeId::TEXT}, kSegmentMiniBlockRows),
  };
  PaxDecodeScratch scratch;
  SelectionVector sel;

  uint64_t last_pax_bytes = 0;
  int64_t checksum = 0;

  for (auto _ : state) {
    uint64_t pax_bytes = 0;
    uint32_t matched_rows = 0;

    for (uint32_t rg = 0; rg < reader_->RowGroupCount(); ++rg) {
      if (reader_->CanPruneRowGroup(rg, {&pred, 1}) !=
          ZoneMapPruneResult::KEEP) {
        continue;
      }

      const uint32_t mb_count = reader_->RowGroup(rg).MiniBlockCount();
      for (uint32_t mb = 0; mb < mb_count; ++mb) {
        const uint32_t mb_rows =
            reader_->FindColumn(rg, 3)->mini_blocks[mb].row_count;
        const Status st1 = reader_->DecodeMiniBlockColumn(
            rg, mb, 3, LogicalType{TypeId::INT4}, &tag_vec, nullptr, 0,
            std::nullopt, &pax_bytes, &scratch);
        if (!st1.ok()) {
          state.SkipWithError(std::string(st1.message()));
          return;
        }

        sel.clear();
        uint32_t sel_count = mb_rows;
        EvalPushedPredicateOnVector(pred, tag_vec, mb_rows, &sel, &sel_count);

        for (size_t c = 0; c < stage2_cols.size(); ++c) {
          const uint32_t col_id = stage2_cols[c];
          const Status st2 = reader_->DecodeMiniBlockColumn(
              rg, mb, col_id, table_->columns[col_id].type, &stage2_vecs[c],
              &sel, sel_count, std::nullopt, &pax_bytes, &scratch);
          if (!st2.ok()) {
            state.SkipWithError(std::string(st2.message()));
            return;
          }
        }

        if (sel_count > 0) {
          checksum += stage2_vecs[0].GetInt8(0);
          checksum += static_cast<int64_t>(stage2_vecs[1].GetText(0).size());
          matched_rows += sel_count;
        }
      }
    }

    if (matched_rows != kSegmentRowGroupCount * 8u) {
      state.SkipWithError(
          "Unexpected matched rows in PaxSegment/LateMaterialize");
      return;
    }
    last_pax_bytes = pax_bytes;
  }

  benchmark::DoNotOptimize(checksum);
  state.SetItemsProcessed(static_cast<int64_t>(state.iterations()) *
                          static_cast<int64_t>(kSegmentTotalRows));
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          static_cast<int64_t>(last_pax_bytes));
  state.counters["pax_bytes"] =
      benchmark::Counter(static_cast<double>(last_pax_bytes));
}

// -----------------------------------------------------------------------------
// 3. Vectorized Expression Benchmarks (`VectorExpr/*`)
// -----------------------------------------------------------------------------

// Measures stateful `ExpressionExecutor` evaluation of `(a * b) + c` over a
// 1024-row `DataChunk` with zero steady-state heap allocations.
template <typename ScalarT, TypeId TypeTag>
void RunVectorExprArithmetic(benchmark::State& state) {
  EnsureKernelsRegisteredOnce();

  const LogicalType type{TypeTag};
  const std::vector<LogicalType> schema = {type, type, type};

  DataChunk chunk;
  chunk.Initialize(schema, kStandardVectorSize);
  for (size_t i = 0; i < kStandardVectorSize; ++i) {
    if constexpr (TypeTag == TypeId::INT8) {
      chunk.data(0).SetInt8(i, static_cast<int64_t>(i + 1));
      chunk.data(1).SetInt8(i, static_cast<int64_t>((i % 97u) + 3));
      chunk.data(2).SetInt8(i, static_cast<int64_t>(i * 7u));
    } else {
      chunk.data(0).SetFloat8(i, static_cast<double>(i + 1) * 0.5);
      chunk.data(1).SetFloat8(i, static_cast<double>((i % 97u) + 3) * 0.25);
      chunk.data(2).SetFloat8(i, static_cast<double>(i) * 1.125);
    }
  }
  chunk.SetCardinality(kStandardVectorSize);

  auto mul_expr = std::make_unique<PhysicalBinaryExpr>(
      BinaryOp::MUL, type,
      std::make_unique<PhysicalColumnRefExpr>(0u, type, "a"),
      std::make_unique<PhysicalColumnRefExpr>(1u, type, "b"));
  PhysicalBinaryExpr add_expr(
      BinaryOp::ADD, type, std::move(mul_expr),
      std::make_unique<PhysicalColumnRefExpr>(2u, type, "c"));

  ExpressionExecutor exec(add_expr);
  Vector out(type, kStandardVectorSize);

  for (auto _ : state) {
    const Status st = exec.EvaluateExpression(chunk, &out);
    if (!st.ok()) {
      state.SkipWithError(std::string(st.message()));
      break;
    }

    const ScalarT* ptr = out.GetData<ScalarT>();
    benchmark::DoNotOptimize(ptr);
    benchmark::ClobberMemory();
  }

  state.SetItemsProcessed(static_cast<int64_t>(state.iterations()) *
                          static_cast<int64_t>(kStandardVectorSize));
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          static_cast<int64_t>(kStandardVectorSize) *
                          static_cast<int64_t>(3u * sizeof(ScalarT)));
}

void BM_VectorExpr_ArithmeticInt8(benchmark::State& state) {
  RunVectorExprArithmetic<int64_t, TypeId::INT8>(state);
}

void BM_VectorExpr_ArithmeticFloat8(benchmark::State& state) {
  RunVectorExprArithmetic<double, TypeId::FLOAT8>(state);
}

// Measures stateful `ExpressionExecutor::Select` range filtering
// (`a >= 256 AND a < 768`) over a deterministically shuffled 1024-row `INT8`
// `DataChunk` (~50% selectivity) producing a `SelectionVector`.
void BM_VectorExpr_Filter(benchmark::State& state) {
  EnsureKernelsRegisteredOnce();

  const LogicalType i8_type{TypeId::INT8};
  const LogicalType bool_type{TypeId::BOOLEAN};
  const std::vector<LogicalType> schema = {i8_type};

  std::vector<int64_t> shuffled(kStandardVectorSize);
  for (size_t i = 0; i < kStandardVectorSize; ++i) {
    shuffled[i] = static_cast<int64_t>(i);
  }
  std::mt19937_64 rng(0xF117E2001024ULL);
  std::shuffle(shuffled.begin(), shuffled.end(), rng);

  DataChunk chunk;
  chunk.Initialize(schema, kStandardVectorSize);
  for (size_t i = 0; i < kStandardVectorSize; ++i) {
    chunk.data(0).SetInt8(i, shuffled[i]);
  }
  chunk.SetCardinality(kStandardVectorSize);

  std::vector<std::unique_ptr<PhysicalExpr>> and_args;
  and_args.push_back(std::make_unique<PhysicalBinaryExpr>(
      BinaryOp::GTE, bool_type,
      std::make_unique<PhysicalColumnRefExpr>(0u, i8_type, "a"),
      std::make_unique<PhysicalConstantExpr>(Value::MakeInt8(256))));
  and_args.push_back(std::make_unique<PhysicalBinaryExpr>(
      BinaryOp::LT, bool_type,
      std::make_unique<PhysicalColumnRefExpr>(0u, i8_type, "a"),
      std::make_unique<PhysicalConstantExpr>(Value::MakeInt8(768))));
  PhysicalBoolExpr pred(BoolOp::AND, std::move(and_args));

  ExpressionExecutor exec(pred);
  SelectionVector sel;
  sel.reserve(kStandardVectorSize);

  for (auto _ : state) {
    auto res = exec.Select(chunk, &sel);
    if (!res.ok()) {
      state.SkipWithError(std::string(res.status().message()));
      break;
    }

    size_t matched = res.value();
    benchmark::DoNotOptimize(matched);
    benchmark::DoNotOptimize(sel.indices.data());
    benchmark::ClobberMemory();
  }

  state.SetItemsProcessed(static_cast<int64_t>(state.iterations()) *
                          static_cast<int64_t>(kStandardVectorSize));
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          static_cast<int64_t>(kStandardVectorSize) *
                          static_cast<int64_t>(sizeof(int64_t)));
}

// -----------------------------------------------------------------------------
// Benchmark Registration
// -----------------------------------------------------------------------------

const char* EncodingLabel(PaxEncoding enc) noexcept {
  switch (enc) {
    case PaxEncoding::RLE:
      return "RLE";
    case PaxEncoding::DICTIONARY:
      return "DICTIONARY";
    case PaxEncoding::FOR_BITPACK:
      return "FOR_BITPACK";
    case PaxEncoding::DELTA_BITPACK:
      return "DELTA_BITPACK";
    case PaxEncoding::DELTA_OF_DELTA:
      return "DELTA_OF_DELTA";
    case PaxEncoding::ALP:
      return "ALP";
    case PaxEncoding::CHIMP128:
      return "CHIMP128";
    case PaxEncoding::PLAIN:
      return "PLAIN";
  }
  return "UNKNOWN";
}

const char* CompressionLabel(ColumnarCompression comp) noexcept {
  switch (comp) {
    case ColumnarCompression::NONE:
      return "NONE";
    case ColumnarCompression::LZ4:
      return "LZ4";
    case ColumnarCompression::ZSTD:
      return "ZSTD";
  }
  return "UNKNOWN";
}

bool RegisterPaxCodecMatrix() {
  constexpr std::array<PaxEncoding, 5> kEncodings = {
      PaxEncoding::RLE,         PaxEncoding::DICTIONARY,
      PaxEncoding::FOR_BITPACK, PaxEncoding::DELTA_BITPACK,
      PaxEncoding::PLAIN,
  };
  constexpr std::array<ColumnarCompression, 3> kCompressions = {
      ColumnarCompression::NONE,
      ColumnarCompression::LZ4,
      ColumnarCompression::ZSTD,
  };

  for (PaxEncoding enc : kEncodings) {
    for (ColumnarCompression comp : kCompressions) {
      const std::string suffix =
          std::string("/") + EncodingLabel(enc) + "/" + CompressionLabel(comp);
      benchmark::RegisterBenchmark("PaxCodec/Encode" + suffix,
                                   BM_PaxCodec_Encode, enc, comp);
      benchmark::RegisterBenchmark("PaxCodec/Decode" + suffix,
                                   BM_PaxCodec_Decode, enc, comp);
    }
  }
  return true;
}

const bool kPaxCodecMatrixRegistered = RegisterPaxCodecMatrix();

BENCHMARK_REGISTER_F(PaxSegmentFixture, FullScan)->Name("PaxSegment/FullScan");
BENCHMARK_REGISTER_F(PaxSegmentFixture, ZoneMapPruned)
    ->Name("PaxSegment/ZoneMapPruned");
BENCHMARK_REGISTER_F(PaxSegmentFixture, LateMaterialize)
    ->Name("PaxSegment/LateMaterialize");

BENCHMARK(BM_VectorExpr_ArithmeticInt8)->Name("VectorExpr/ArithmeticInt8");
BENCHMARK(BM_VectorExpr_ArithmeticFloat8)->Name("VectorExpr/ArithmeticFloat8");
BENCHMARK(BM_VectorExpr_Filter)->Name("VectorExpr/Filter");

}  // namespace
}  // namespace rocksql
