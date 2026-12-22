// =============================================================================
// benchmarks/micro/bench_pax_ts_codecs.cpp — PAX Time-Series Lossless Codecs
//                                            Micro-Benchmark Suite
// =============================================================================
//
// Compares compression ratio (`bytes_per_row`, `ratio_vs_plain`), encode MB/s,
// full-block decode MB/s, and 10% late-materialization `SelectionVector` decode
// throughput across PAX time-series lossless codecs (`DELTA_OF_DELTA`, `ALP`,
// `CHIMP128`) vs legacy baselines (`DELTA_BITPACK+ZSTD`, `DICTIONARY+ZSTD`,
// `PLAIN+ZSTD`) on realistic 4,096-row IoT time-series Mini-Blocks.
// =============================================================================

#include <benchmark/benchmark.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

#include "columnar/pax_codec.hpp"
#include "columnar/pax_format.hpp"
#include "common/vector/vector.hpp"

namespace rocksql {
namespace {

constexpr uint32_t kMiniBlockBenchRows = 4096;

enum class TsWorkload : uint8_t {
  TS_REGULAR_CADENCE = 0,    // 1s fixed-cadence TIMESTAMPTZ
  TS_JITTERED_CADENCE = 1,   // 1s cadence with ±50 us jitter
  F8_DECIMAL_TELEMETRY = 2,  // 2-decimal IoT temperatures (500 distinct values)
  F8_SCIENTIFIC_WAVE = 3,    // High-precision sinusoid + harmonic drift
};

struct WorkloadData {
  LogicalType type{TypeId::INVALID};
  std::vector<int64_t> i64_vals;
  std::vector<uint64_t> u64_vals;
  PaxRawColumnSlice slice;
  size_t raw_bytes = 0;
};

WorkloadData BuildWorkload(TsWorkload kind) {
  WorkloadData out;
  out.slice.start_row = 0;
  out.slice.row_count = kMiniBlockBenchRows;
  out.slice.valid = nullptr;

  switch (kind) {
    case TsWorkload::TS_REGULAR_CADENCE: {
      out.type = LogicalType{TypeId::TIMESTAMPTZ};
      out.i64_vals.resize(kMiniBlockBenchRows);
      for (uint32_t i = 0; i < kMiniBlockBenchRows; ++i) {
        out.i64_vals[i] =
            800'000'000'000'000LL + static_cast<int64_t>(i) * 1'000'000LL;
      }
      out.slice.type = out.type;
      out.slice.i64s = out.i64_vals.data();
      out.raw_bytes = kMiniBlockBenchRows * sizeof(int64_t);
      break;
    }

    case TsWorkload::TS_JITTERED_CADENCE: {
      out.type = LogicalType{TypeId::TIMESTAMPTZ};
      out.i64_vals.resize(kMiniBlockBenchRows);
      for (uint32_t i = 0; i < kMiniBlockBenchRows; ++i) {
        const int64_t jitter = static_cast<int64_t>((i * 37u) % 101u) - 50LL;
        out.i64_vals[i] = 800'000'000'000'000LL +
                          static_cast<int64_t>(i) * 1'000'000LL + jitter;
      }
      out.slice.type = out.type;
      out.slice.i64s = out.i64_vals.data();
      out.raw_bytes = kMiniBlockBenchRows * sizeof(int64_t);
      break;
    }

    case TsWorkload::F8_DECIMAL_TELEMETRY: {
      // Non-periodic 2-decimal IoT temperature readings (`20.00 .. 45.00`)
      // matching exact IEEE-754 decimal literals from SQL/JSON ingestion.
      out.type = LogicalType{TypeId::FLOAT8};
      out.u64_vals.resize(kMiniBlockBenchRows);
      uint64_t rng = 0x9E3779B97F4A7C15ULL;
      for (uint32_t i = 0; i < kMiniBlockBenchRows; ++i) {
        rng ^= rng >> 12u;
        rng ^= rng << 25u;
        rng ^= rng >> 27u;
        const uint64_t mixed = rng * 2685821657736338717ULL;
        const int64_t hundredths = 2000 + static_cast<int64_t>(mixed % 2501u);
        const double v = static_cast<double>(hundredths) / 100.0;
        out.u64_vals[i] = std::bit_cast<uint64_t>(v);
      }
      out.slice.type = out.type;
      out.slice.u64s = out.u64_vals.data();
      out.raw_bytes = kMiniBlockBenchRows * sizeof(double);
      break;
    }

    case TsWorkload::F8_SCIENTIFIC_WAVE: {
      // Smoothly varying high-precision 1 kHz sensor wave (full 64-bit
      // mantissa, non-decimal, shared leading bits across consecutive steps).
      out.type = LogicalType{TypeId::FLOAT8};
      out.u64_vals.resize(kMiniBlockBenchRows);
      for (uint32_t i = 0; i < kMiniBlockBenchRows; ++i) {
        const double t = static_cast<double>(i) * 0.0005;
        const double v =
            1000.0 + std::sin(t) * 5.0 + std::cos(t * 3.7) * 0.123456789;
        out.u64_vals[i] = std::bit_cast<uint64_t>(v);
      }
      out.slice.type = out.type;
      out.slice.u64s = out.u64_vals.data();
      out.raw_bytes = kMiniBlockBenchRows * sizeof(double);
      break;
    }
  }
  return out;
}

void RunEncodeBench(benchmark::State& state, TsWorkload kind,
                    std::optional<PaxEncoding> forced, ColumnarCompression comp,
                    bool enable_ts) {
  const WorkloadData data = BuildWorkload(kind);
  size_t last_comp_bytes = 0;
  size_t last_enc_bytes = 0;

  for (auto _ : state) {
    auto res = EncodePaxMiniBlock(data.slice, comp, 3, forced, enable_ts);
    if (!res.ok()) {
      state.SkipWithError(res.status().message().c_str());
      return;
    }
    last_comp_bytes = res.value().meta.compressed_size;
    last_enc_bytes = res.value().meta.uncompressed_size;
    benchmark::DoNotOptimize(res.value().payload.data());
  }

  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          static_cast<int64_t>(data.raw_bytes));
  state.counters["bytes_per_row"] =
      static_cast<double>(last_comp_bytes) / kMiniBlockBenchRows;
  state.counters["encoded_bytes"] = static_cast<double>(last_enc_bytes);
  state.counters["ratio_vs_plain"] =
      static_cast<double>(data.raw_bytes) /
      static_cast<double>(std::max<size_t>(1u, last_comp_bytes));
}

void RunDecodeBench(benchmark::State& state, TsWorkload kind,
                    std::optional<PaxEncoding> forced, ColumnarCompression comp,
                    bool enable_ts, bool sel_10pct) {
  const WorkloadData data = BuildWorkload(kind);
  auto enc_res = EncodePaxMiniBlock(data.slice, comp, 3, forced, enable_ts);
  if (!enc_res.ok()) {
    state.SkipWithError(enc_res.status().message().c_str());
    return;
  }
  const EncodedMiniBlock enc = std::move(enc_res).value();

  SelectionVector sel;
  if (sel_10pct) {
    sel.indices.reserve(kMiniBlockBenchRows / 10u + 1u);
    for (uint32_t i = 0; i < kMiniBlockBenchRows; i += 10u) {
      sel.indices.push_back(i);
    }
  }
  const SelectionVector* sel_ptr = sel_10pct ? &sel : nullptr;
  const uint32_t sel_count =
      sel_10pct ? static_cast<uint32_t>(sel.indices.size()) : 0u;

  PaxDecodeScratch scratch;
  Vector out(data.type, sel_10pct ? sel_count : kMiniBlockBenchRows);

  for (auto _ : state) {
    Status st = DecodePaxMiniBlockToVector(enc.meta, data.type, enc.payload,
                                           &out, sel_ptr, sel_count, &scratch);
    if (!st.ok()) {
      state.SkipWithError(st.message().c_str());
      return;
    }
    if (data.type.id == TypeId::FLOAT8) {
      benchmark::DoNotOptimize(out.GetData<double>());
    } else {
      benchmark::DoNotOptimize(out.GetData<int64_t>());
    }
  }

  const size_t logical_out_bytes =
      sel_10pct ? (sel_count * sizeof(uint64_t)) : data.raw_bytes;
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          static_cast<int64_t>(logical_out_bytes));
  state.counters["bytes_per_row"] =
      static_cast<double>(enc.meta.compressed_size) / kMiniBlockBenchRows;
  state.counters["ratio_vs_plain"] =
      static_cast<double>(data.raw_bytes) /
      static_cast<double>(std::max<uint32_t>(1u, enc.meta.compressed_size));
}

// --- Timestamps: Regular Cadence & Jittered Cadence -------------------------
BENCHMARK_CAPTURE(RunEncodeBench, TsRegular_DeltaOfDelta,
                  TsWorkload::TS_REGULAR_CADENCE, PaxEncoding::DELTA_OF_DELTA,
                  ColumnarCompression::ZSTD, true);
BENCHMARK_CAPTURE(RunEncodeBench, TsRegular_DeltaBitpackZstd,
                  TsWorkload::TS_REGULAR_CADENCE, PaxEncoding::DELTA_BITPACK,
                  ColumnarCompression::ZSTD, false);
BENCHMARK_CAPTURE(RunEncodeBench, TsRegular_PlainZstd,
                  TsWorkload::TS_REGULAR_CADENCE, PaxEncoding::PLAIN,
                  ColumnarCompression::ZSTD, false);

BENCHMARK_CAPTURE(RunDecodeBench, TsRegular_DeltaOfDelta_Full,
                  TsWorkload::TS_REGULAR_CADENCE, PaxEncoding::DELTA_OF_DELTA,
                  ColumnarCompression::ZSTD, true, false);
BENCHMARK_CAPTURE(RunDecodeBench, TsRegular_DeltaBitpackZstd_Full,
                  TsWorkload::TS_REGULAR_CADENCE, PaxEncoding::DELTA_BITPACK,
                  ColumnarCompression::ZSTD, false, false);
BENCHMARK_CAPTURE(RunDecodeBench, TsJitter_DeltaOfDelta_Full,
                  TsWorkload::TS_JITTERED_CADENCE, PaxEncoding::DELTA_OF_DELTA,
                  ColumnarCompression::ZSTD, true, false);
BENCHMARK_CAPTURE(RunDecodeBench, TsJitter_DeltaBitpackZstd_Full,
                  TsWorkload::TS_JITTERED_CADENCE, PaxEncoding::DELTA_BITPACK,
                  ColumnarCompression::ZSTD, false, false);

// --- Decimal Telemetry `FLOAT8` (500 distinct values) -----------------------
BENCHMARK_CAPTURE(RunEncodeBench, DecimalF8_Alp,
                  TsWorkload::F8_DECIMAL_TELEMETRY, PaxEncoding::ALP,
                  ColumnarCompression::ZSTD, true);
BENCHMARK_CAPTURE(RunEncodeBench, DecimalF8_Chimp128,
                  TsWorkload::F8_DECIMAL_TELEMETRY, PaxEncoding::CHIMP128,
                  ColumnarCompression::ZSTD, true);
BENCHMARK_CAPTURE(RunEncodeBench, DecimalF8_DictionaryZstd,
                  TsWorkload::F8_DECIMAL_TELEMETRY, PaxEncoding::DICTIONARY,
                  ColumnarCompression::ZSTD, false);
BENCHMARK_CAPTURE(RunEncodeBench, DecimalF8_PlainZstd,
                  TsWorkload::F8_DECIMAL_TELEMETRY, PaxEncoding::PLAIN,
                  ColumnarCompression::ZSTD, false);

BENCHMARK_CAPTURE(RunDecodeBench, DecimalF8_Alp_Full,
                  TsWorkload::F8_DECIMAL_TELEMETRY, PaxEncoding::ALP,
                  ColumnarCompression::ZSTD, true, false);
BENCHMARK_CAPTURE(RunDecodeBench, DecimalF8_Alp_Sel10Pct,
                  TsWorkload::F8_DECIMAL_TELEMETRY, PaxEncoding::ALP,
                  ColumnarCompression::ZSTD, true, true);
BENCHMARK_CAPTURE(RunDecodeBench, DecimalF8_Chimp128_Full,
                  TsWorkload::F8_DECIMAL_TELEMETRY, PaxEncoding::CHIMP128,
                  ColumnarCompression::ZSTD, true, false);
BENCHMARK_CAPTURE(RunDecodeBench, DecimalF8_PlainZstd_Full,
                  TsWorkload::F8_DECIMAL_TELEMETRY, PaxEncoding::PLAIN,
                  ColumnarCompression::ZSTD, false, false);

// --- High-Precision Scientific `FLOAT8` -------------------------------------
BENCHMARK_CAPTURE(RunEncodeBench, ScientificF8_Chimp128,
                  TsWorkload::F8_SCIENTIFIC_WAVE, PaxEncoding::CHIMP128,
                  ColumnarCompression::ZSTD, true);
BENCHMARK_CAPTURE(RunEncodeBench, ScientificF8_PlainZstd,
                  TsWorkload::F8_SCIENTIFIC_WAVE, PaxEncoding::PLAIN,
                  ColumnarCompression::ZSTD, false);

BENCHMARK_CAPTURE(RunDecodeBench, ScientificF8_Chimp128_Full,
                  TsWorkload::F8_SCIENTIFIC_WAVE, PaxEncoding::CHIMP128,
                  ColumnarCompression::ZSTD, true, false);
BENCHMARK_CAPTURE(RunDecodeBench, ScientificF8_Chimp128_Sel10Pct,
                  TsWorkload::F8_SCIENTIFIC_WAVE, PaxEncoding::CHIMP128,
                  ColumnarCompression::ZSTD, true, true);
BENCHMARK_CAPTURE(RunDecodeBench, ScientificF8_PlainZstd_Full,
                  TsWorkload::F8_SCIENTIFIC_WAVE, PaxEncoding::PLAIN,
                  ColumnarCompression::ZSTD, false, false);

}  // namespace
}  // namespace rocksql
