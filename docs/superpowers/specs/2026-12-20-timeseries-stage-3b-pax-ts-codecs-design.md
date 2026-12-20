# Time-Series Stage 3B: PAX Lossless Time-Series Codecs (`DELTA_OF_DELTA`, `ALP`, `CHIMP128`) — Long-Term Architecture Design Specification

**Date:** 2026-12-20
**Status:** Ready for Approval (Builder Check Completed)
**Scope:** Milestone 3B of RockSQL's Native Time-Series Engine — Backward-Compatible Lossless PAX Time-Series Encodings, Unified Byte-Cost Codec Selection, `GLOBAL_ADMIN` Runtime Toggle, `pg_catalog.rocksql_pax_encoding_stats` Telemetry View, and Micro-Benchmark Suite
**Parent Architecture:** `docs/superpowers/specs/2026-12-20-timeseries-stage-3-architecture-design.md`
**Target Location:** `docs/superpowers/specs/2026-12-20-timeseries-stage-3b-pax-ts-codecs-design.md`

---

## 1. Intent, Goals, Non-Goals & Hard Invariants

### 1.1 Intent & Why

RockSQL's native `.pax` columnar engine (`src/columnar/`) currently supports five per-Mini-Block encodings (`PLAIN`, `RLE`, `DICTIONARY`, `FOR_BITPACK`, `DELTA_BITPACK`) plus optional outer `LZ4`/`ZSTD` block compression. For time-series workloads across all three columnar storage modes (`REPLICA`, `TIERED`, `APPEND_ONLY USING pax`), two major compression and scan-throughput gaps remain:

1. **Floating-Point Metrics (`TypeId::FLOAT8`) Have No Specialized Encoding**: Sensor readings, CPU/memory telemetry, and financial quotes either fall back to `PLAIN + ZSTD` (expensive byte-level decompression, modest ~1.2x–1.8x ratio) or get captured by `DICTIONARY` (which stores an 8-byte raw dictionary table plus bit-packed codes and incurs random dictionary indirection on every row).
2. **Regular-Cadence Timestamps & Counters Waste Bits Under First-Order Delta**: A 4,096-row Mini-Block sampled at fixed 1-second (`1,000,000` µs) or 100-millisecond cadence has a large constant first-order delta (`20` bits/row under `DELTA_BITPACK`), whereas its second-order delta (`d2 = d1[i] - d1[i-1]`) is `0` (`0` payload bits/row, 17 bytes total for the entire 4,096-row Mini-Block).

**Stage 3B** closes both gaps strictly inside `src/columnar/` with three lossless, bit-exact, backward-compatible encodings:
- **`PAX_ENCODING_DELTA_OF_DELTA (5)`**: Unsigned modular second-order delta + ZigZag64 + tight BitPack for `INT4`, `INT8`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, and system `kSystemCommitTsColId`.
- **`PAX_ENCODING_ALP (6)`** (Adaptive Lossless floating-Point, SIGMOD 2024): Decimal exponent/factor integerization + `FOR_BITPACK` + raw-bit exception patching for `FLOAT8` telemetry with SIMD-friendly vectorized decode.
- **`PAX_ENCODING_CHIMP128 (7)`** (VLDB 2022 improved Gorilla XOR): 128-slot ring-buffer XOR bitstream for high-precision / non-decimal `FLOAT8` streams where `ALP` exceeds its exception budget.

Because all three storage modes (`REPLICA`, `TIERED` cold sealing/re-compaction, `APPEND_ONLY` Direct-to-PAX/staging flush/compaction) share `PaxSegmentWriter` -> `EncodePaxMiniBlock` and `PaxSegmentReader` -> `DecodePaxMiniBlockToVector` / `DecodePaxMiniBlockCommitTs`, Stage 3B automatically upgrades every columnar path with **zero** on-disk format migration (`kPaxFormatVersion` stays `1`).

### 1.2 Goals

1. **100% Bit-Exact Lossless Round-Trip**: Every IEEE-754 `FLOAT8` bit pattern (`+0.0`, `-0.0`, subnormals, `±Inf`, quiet/signaling `NaN` with arbitrary payloads, `DBL_MAX`) and every 32-/64-bit signed/unsigned integer (`INT32_MIN..INT32_MAX`, `INT64_MIN..INT64_MAX`, `0..UINT64_MAX`) round-trips bit-for-bit identically across encode -> outer compression -> decode (full scan, NULL-bitmap scan, and sparse `SelectionVector` late-materialization scan).
2. **Unified Byte-Cost Encoding Competition**: Replace `EncodePaxMiniBlock`'s legacy `DICTIONARY` short-circuit with unified encoded-byte competition across all eligible codecs so `ALP`, `CHIMP128`, and `DELTA_OF_DELTA` win whenever they are genuinely smaller and faster than `DICTIONARY`.
3. **Zero Migration & Strict Fail-Closed Compatibility**: Existing `.pax` segments (`PaxEncoding` `0..4`) read unchanged forever; mixed segments written with `rocksql.pax_enable_ts_codecs = off` and `on` coexist seamlessly in the same table/partition; corrupt payloads or unknown encoding tags (`> 7`) fail closed with `SqlState::DATA_CORRUPTED`.
4. **Uniform Runtime A/B Control & Production Observability**: Expose `GLOBAL_ADMIN` GUC `rocksql.pax_enable_ts_codecs` (default `on`) governing all foreground and background PAX writers uniformly, and expose read-only `pg_catalog.rocksql_pax_encoding_stats` summarizing active Mini-Block encoding distribution and compression ratios without scanning data pages.
5. **Measurable Compression & Throughput Wins**: Achieve `>= 2.5x` on-disk reduction on decimal telemetry `FLOAT8` vs `PLAIN+ZSTD`, `>= 10x` on regular-cadence `TIMESTAMPTZ`, and verify via a dedicated Google Benchmark micro-suite (`benchmarks/micro/bench_pax_ts_codecs.cpp`).

### 1.3 Non-Goals

- **Lossy compression** (e.g., swinging-door trending, deadband, float quantization): Strictly out of scope; RockSQL's PAX storage is an authoritative relational store requiring bit-exact SQL semantics.
- **Format Version Bump (`kPaxFormatVersion = 2`)**: Unnecessary; Protobuf enum extension preserves 100% compatibility under `kPaxFormatVersion = 1`.
- **Separate `FLOAT4` / `INT2` codecs**: RockSQL maps SQL `REAL`/`FLOAT4` to `TypeId::FLOAT8` and `SMALLINT` to `INT4`/`INT8`; all float codecs target `TypeId::FLOAT8` with zero dead code.
- **ALP-RD (Real Doubles front-bit dictionary splitting)**: Deferred beyond Stage 3B; `CHIMP128` handles high-precision/non-decimal doubles cleanly while keeping the codec surface compact and maintainable.
- **SIMD-intrinsic hand-tuned assembly (`NEON`/`AVX2`)**: Stage 3B writes auto-vectorizable, branch-minimal tight loops (`-O2`, zero heap allocations via `PaxDecodeScratch`), leaving architecture-specific intrinsics as an optional future micro-optimization without changing the on-disk format.

### 1.4 Anti-Goals (Hard Invariants)

1. **Zero Compile-Firewall Regressions** (`python3 scripts/check_layer_deps.py` exits `0` with 0 SCCs, 0 firewall violations, 0 new >2,500-LOC TU warnings):
   - All Stage 3B codecs live strictly in new `src/columnar/pax_ts_codecs.{hpp,cpp}` plus surgical wiring in `pax_format.hpp`, `pax_codec.hpp`, `pax_codec_internal.hpp`, `pax_encoder.cpp`, `pax_decoder.cpp`, `pax_segment_writer.cpp`, `columnar_replica.{hpp,cpp}`, `columnar_manager.{hpp,cpp}`, `columnar_manager_cold.cpp`, and `proto/columnar.proto`.
   - `scripts/check_layer_deps.py`'s Rule 2ac allowlist regex for `columnar/pax_codec_internal.hpp` is extended explicitly to `r"columnar/pax_(?:bitpack|encoder|decoder|ts_codecs)\.cpp"`.
   - `src/columnar/` retains **zero** includes of `server/`, `execution/`, `rocksdb/`, or `asio/`. Protobuf headers remain strictly confined to `pax_encoder.cpp` and `columnar_manifest.cpp`.
   - `sizeof(LogicalType)` remains `24` bytes unchanged.
2. **Zero Undefined Behavior Under ASan + UBSan & Zero Races Under TSan**:
   - Zero signed integer overflow in `DELTA_OF_DELTA` (all differences, ZigZag64 shifts, and accumulations use `uint64_t`).
   - Zero `float-cast-overflow` in `ALP` (finite & range bounds verified *strictly before* `static_cast<int64_t>`).
   - Zero shift-count `>= 64` or out-of-bounds bit/byte reads in `CHIMP128` (all 64-bit bit-buffer reads/writes guard `nbits == 64` and validate remaining bit count before reading).
   - Zero `thread_local` state (all decode scratch buffers live in caller-owned `PaxDecodeScratch`).
3. **Zero Silent Codec Drift**:
   - `ALP` encoder verification and `ALP` decoder invoke the **exact same inline `DecodeAlpDouble(int_val, e, f)`** function so floating-point contraction / rounding can never diverge between write and read.

---

## 2. Architectural Approaches & Key Decisions

### Decision 1: Time-Series Codec Family — `DELTA_OF_DELTA` + `ALP` + `CHIMP128` vs. Alternatives

| Approach | Compression Ratio (Telemetry) | Decode Throughput | Complexity & Risk | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **A. Adaptive `DELTA_OF_DELTA` + `ALP` + `CHIMP128`** | 10x–40x on cadence timestamps; 3x–6x on decimal floats; 1.8x–3.5x on noisy/scientific floats | `ALP` decodes via tight integer BitUnpack + fused double multiply (5x–10x faster than bit-serial XOR); `DELTA_OF_DELTA` decodes via `BitUnpackStream` | Moderate (~750 LOC in isolated `pax_ts_codecs.cpp`); bit-exact via shared inline check + exception patch list | **Selected** |
| **B. Gorilla / Chimp128 Only (No `ALP`)** | Lower on decimal telemetry (~1.8x–2.5x) | Bit-serial decode across every float; slower on analytical `SUM`/`AVG` scans | Smaller code | Rejected — leaves major decimal-telemetry ratio & scan speed on the table |
| **C. General-Purpose `ZSTD` Only** | Modest (~1.3x–2.0x on raw `FLOAT8` / 8B timestamps) | Slow byte-stream decompression CPU bottleneck | Zero new code | Rejected — misses time-series columnar advantages |

### Decision 2: `EncodePaxMiniBlock` Selection — Unified Byte-Cost Competition vs. Legacy Short-Circuit

**Critical Codebase Finding**: Today `src/columnar/pax_encoder.cpp:959-982` short-circuits in rigid priority order: `RLE` -> `DICTIONARY` (whenever `distinct <= min(4096, n / 2)` and `dict_bytes < plain_size`) -> `DELTA_BITPACK` / `FOR_BITPACK` -> `PLAIN`.
- Under that legacy order, a 4,096-row temperature Mini-Block with 500 distinct values (`20.0..69.9` at 0.1°C step) takes `4 + 500*8 + 1 + 4096*9/8 = 8,613` bytes under `DICTIONARY`, whereas `ALP` encodes it in `13 + 4096*9/8 = 4,621` bytes (**1.86x smaller** AND zero dictionary lookup indirection!).
- Similarly, a 4,096-row timestamp Mini-Block with repeated bursts or regular stride can be smaller under `DELTA_OF_DELTA` than `DICTIONARY`.

**Selected Design**:
- Keep the existing `VECTOR` / `GEOMETRY` direct `PLAIN` fast path (avoiding wasted codec trials on high-entropy embeddings/WKB).
- For integer/temporal/`_commit_ts` columns and `FLOAT8` columns, evaluate all eligible candidates and pick the **lowest encoded byte size** with two decode-throughput tie-break multipliers:
  1. `DELTA_OF_DELTA` beats `DELTA_BITPACK` when `dod_bytes <= delta_bytes * 95 / 100` (5% margin avoids extra 2nd-order dependency when 1st-order delta is already equally compact).
  2. `ALP` beats `CHIMP128` when `alp_bytes <= chimp_bytes * 110 / 100` (10% margin strongly favors `ALP`'s vectorized decode throughput over bit-serial `CHIMP128`).
  3. `RLE` still short-circuits immediately when `n >= 4 && num_runs <= n / 4 && rle_size < plain_size` (only when `num_runs <= 25%` of rows, where RLE is decisively dominant in both size and decode speed; for a constant block `num_runs == 1`, `RLE` is 16 bytes!).
  4. When `enable_ts_codecs == false`, the encoder skips `DELTA_OF_DELTA`, `ALP`, and `CHIMP128` completely and behaves identically to pre-Stage 3B.

### Decision 3: `rocksql.pax_enable_ts_codecs` Scope — `GLOBAL_ADMIN` vs. `USERSET`

- **Selected (`GLOBAL_ADMIN`)**: Registered identically to Stage 2C's `rocksql.pax_compaction_min_segments` (`DbConfig::pax_enable_ts_codecs = true`, `Database::pax_enable_ts_codecs_` atomic mirrored to `ColumnarManager::enable_ts_codecs_` atomic).
- **Why**: Governs ALL three storage modes (`REPLICA` async flush/compaction, `TIERED` cold sealing/re-compaction, `APPEND_ONLY` Direct-to-PAX/staging flush/compaction) uniformly so `SET rocksql.pax_enable_ts_codecs = off / on` produces exact, apples-to-apples A/B results across every mode. Supports `SET`, `SHOW`, `RESET`; survives `RESET ALL`; rejects `SET LOCAL` with `55P02` (`CANT_CHANGE_RUNTIME_PARAM`).

### Decision 4: SQL Encoding Telemetry — `pg_catalog.rocksql_pax_encoding_stats`

- **Selected**: Add read-only virtual system view `pg_catalog.rocksql_pax_encoding_stats` through the existing `EngineTelemetryProvider` interface (`src/common/obs/engine_telemetry.hpp` -> `Database::GetPaxEncodingStats()` -> `src/catalog/pg_catalog/rocksql_telemetry_views.cpp`).
- **Zero Data-Page I/O**: Aggregates strictly from in-memory `PaxSegmentFooter` metadata of active `ColumnarReplica` segments and `PaxSegmentLedger` segments (using `ColumnarManager`'s cached `PaxSegmentReader` handles), grouped by `(table_id, col_id, encoding)`.

### Decision 5: Micro-Benchmark Scope — Dedicated `bench_pax_ts_codecs`

- **Selected**: Add `benchmarks/micro/bench_pax_ts_codecs.cpp` (compiled as target `bench_pax_ts_codecs` in `CMakeLists.txt`) measuring compression ratio (bytes/row), encode MB/s, and decode MB/s (full scan & 10% late-materialization `SelectionVector` scan) across `DELTA_OF_DELTA`, `ALP`, `CHIMP128`, `DELTA_BITPACK`, `DICTIONARY`, and `PLAIN+ZSTD` on realistic IoT workloads. End-to-end `bench_timeseries.cpp` (including Continuous Aggregates) lands at Stage 3C completion.

---

## 3. On-Disk Format & Compatibility Contract

### 3.1 `PaxEncoding` & Protobuf Enum Extensions

In `src/columnar/pax_format.hpp`:
```cpp
enum class PaxEncoding : uint8_t {
  PLAIN = 0,
  RLE = 1,
  DICTIONARY = 2,
  FOR_BITPACK = 3,
  DELTA_BITPACK = 4,
  DELTA_OF_DELTA = 5,  // Stage 3B: modular 2nd-order ZigZag64 + BitPack
  ALP = 6,             // Stage 3B: SIGMOD 2024 Adaptive Lossless Floating-Point (FLOAT8)
  CHIMP128 = 7,        // Stage 3B: VLDB 2022 128-slot ring-buffer XOR (FLOAT8)
};

[[nodiscard]] constexpr std::string_view PaxEncodingName(
    PaxEncoding enc) noexcept {
  switch (enc) {
    case PaxEncoding::PLAIN:          return "PLAIN";
    case PaxEncoding::RLE:            return "RLE";
    case PaxEncoding::DICTIONARY:     return "DICTIONARY";
    case PaxEncoding::FOR_BITPACK:    return "FOR_BITPACK";
    case PaxEncoding::DELTA_BITPACK:  return "DELTA_BITPACK";
    case PaxEncoding::DELTA_OF_DELTA: return "DELTA_OF_DELTA";
    case PaxEncoding::ALP:            return "ALP";
    case PaxEncoding::CHIMP128:       return "CHIMP128";
  }
  return "UNKNOWN";
}
```

In `src/columnar/proto/columnar.proto`:
```protobuf
enum PaxEncodingPb {
  PAX_ENCODING_PLAIN = 0;
  PAX_ENCODING_RLE = 1;
  PAX_ENCODING_DICTIONARY = 2;
  PAX_ENCODING_FOR_BITPACK = 3;
  PAX_ENCODING_DELTA_BITPACK = 4;
  PAX_ENCODING_DELTA_OF_DELTA = 5;
  PAX_ENCODING_ALP = 6;
  PAX_ENCODING_CHIMP128 = 7;
}
```

### 3.2 Backward & Corrupt-Data Compatibility Rules

1. `kPaxFormatVersion` remains `1`.
2. `FromPbEncoding` (`src/columnar/pax_encoder.cpp`) maps `0..7` explicitly and returns `Status::Errorf(SqlState::DATA_CORRUPTED, "PAX footer: unknown PaxEncodingPb {}", static_cast<int>(pb_enc))` on any unrecognized tag.
3. Every Mini-Block payload retains the exact existing outer framing:
   - `[optional validity bitmap: ceil(row_count / 8) bytes iff 0 < null_count < row_count]`
   - `[encoded payload for the n = row_count - null_count non-NULL values]`
   - Optional outer `LZ4`/`ZSTD` compression applied strictly when `compressed_size * 100 < uncompressed_size * 95` (`ApplyOuterCompression`), verified via `XXH3-64` checksum on decode.
   - All-NULL (`null_count == row_count`) and zero-row Mini-Blocks continue to emit `PLAIN` with `0` payload bytes.

---

## 4. Detailed Codec Specifications (`src/columnar/pax_ts_codecs.{hpp,cpp}`)

All three codecs live in dedicated translation unit `src/columnar/pax_ts_codecs.{hpp,cpp}` (private to `src/columnar/`, included by `pax_encoder.cpp` and `pax_decoder.cpp`, and allowlisted for `columnar/pax_codec_internal.hpp` in `scripts/check_layer_deps.py`).

### 4.1 `PAX_ENCODING_DELTA_OF_DELTA (5)`

#### Eligibility
- Column types: `TypeId::INT4`, `TypeId::DATE`, `TypeId::INT8`, `TypeId::TIMESTAMP`, `TypeId::TIMESTAMPTZ`, plus unsigned `kSystemCommitTsColId` (`slice.is_unsigned_u64 == true`).
- Non-NULL count: `n >= 3` (fewer than 3 non-NULL values fall back to `DELTA_BITPACK` / `FOR_BITPACK` / `PLAIN`).

#### Value Conversion & UB-Free Arithmetic
- For signed 32-bit types (`INT4`, `DATE`), values are sign-extended to `int64_t` and cast to `uint64_t` (`ReadIntAsU64` — matching `FOR_BITPACK` / `DELTA_BITPACK`).
- For 64-bit signed/unsigned types (`INT8`, `TIMESTAMP`, `TIMESTAMPTZ`, `_commit_ts`), values are loaded directly as `uint64_t`.
- All differences use wraparound modular `uint64_t` subtraction/addition (guaranteed 2's-complement wraparound in C++20, zero signed-overflow UB):
  ```cpp
  [[nodiscard]] constexpr uint64_t ZigZagEncode64(uint64_t signed_as_u64) noexcept {
    // Portable, UB-free ZigZag64 without signed right-shift:
    // if MSB == 1, mask = ~0ULL; else mask = 0ULL.
    const uint64_t sign_mask = uint64_t{0} - (signed_as_u64 >> 63u);
    return (signed_as_u64 << 1u) ^ sign_mask;
  }

  [[nodiscard]] constexpr uint64_t ZigZagDecode64(uint64_t zz) noexcept {
    return (zz >> 1u) ^ (uint64_t{0} - (zz & uint64_t{1}));
  }
  ```
- **Encoding** over `vals[0 .. n-1]` (`uint64_t`):
  - `v0 = vals[0]`
  - `d1_init = vals[1] - vals[0]` (modular `uint64_t`)
  - `prev_v = vals[1]`, `prev_d1 = d1_init`
  - For `i = 2 .. n - 1`:
    - `d1 = vals[i] - prev_v`
    - `d2 = d1 - prev_d1`
    - `zz[i - 2] = ZigZagEncode64(d2)`
    - `prev_v = vals[i]`, `prev_d1 = d1`
  - `bit_width = max_zz == 0 ? 0 : static_cast<uint8_t>(std::bit_width(max_zz))` (`0..64`).

#### Wire Layout
```
Offset   Size                             Field
------   ------------------------------   ----------------------------------------
0        8 B (LE)                         v0 (uint64_t)
8        8 B (LE)                         d1_init (uint64_t)
16       1 B                              bit_width (0..64)
17       BitPackedBytes(n - 2, bit_width) packed ZigZag64 second-order deltas
```
- Exact size formula: `17 + BitPackedBytes(n - 2, bit_width)` bytes.
- Constant-cadence 4,096-row timestamp block (`d2 == 0` -> `bit_width == 0`): **17 bytes total** (`0.033` bits/row).
- Jittered millisecond-level timestamps (`|d2| <= 500` µs -> `zz <= 1000` -> `bit_width = 10`): `17 + 5,118 = 5,135` bytes (~6.4x smaller than 32,768B `PLAIN`, 2x smaller than 20-bit `DELTA_BITPACK`).

#### Decoding & Validation
- Validation:
  - `if (non_null_count < 3)` -> `DATA_CORRUPTED`.
  - `if (avail < 17u)` -> `DATA_CORRUPTED`.
  - `bit_width = payload[16]`; `if (bit_width > 64u)` -> `DATA_CORRUPTED`.
  - `needed = BitPackedBytes(non_null_count - 2u, bit_width)`; `if (avail - 17u < needed)` -> `DATA_CORRUPTED`.
- Reconstruction into `DstT*` (`int32_t`, `int64_t`, `uint64_t`):
  - **Identity path** (`row_map.is_identity == true`, or `DecodePaxMiniBlockCommitTs`):
    - **Prefix-Selection Safety (`out_count = row_map.out_count <= non_null_count`)**: `BuildRowMapping` sets `is_identity = true` even on prefix `SelectionVector` scans (`out_count < non_null_count`), where `out_vec` only allocates `out_count` slots. Therefore all identity writes MUST be strictly bounded by `out_count`:
      - If `out_count == 0`: return `Status::Ok()`.
      - Write `dst[0] = CastU64ToDst<DstT>(v0)`.
      - If `out_count >= 2`: write `dst[1] = CastU64ToDst<DstT>(v0 + d1_init)`.
      - If `out_count > 2`: stream strictly `out_count - 2` elements via `pax_detail::BitUnpackStream(payload + 17, avail - 17, out_count - 2, bit_width, ...)` maintaining `(cur_v, cur_d1)` in registers (`cur_d1 += ZigZagDecode64(zz); cur_v += cur_d1; dst[idx + 2] = CastU64ToDst<DstT>(cur_v);`).
    - Zero scratch allocation!
  - **NULL / SelectionVector scatter path**:
    - Unpack dense `non_null_count` values into `scratch->u64_buf` using the exact same `BitUnpackStream` loop (stopping early at `max_dense_needed + 1` when `optional_sel` only touches a prefix of the Mini-Block!), then scatter `dst[k] = CastU64ToDst<DstT>(u64_buf[s2d[k]])` (setting validity invalid on `kNull`).
- **Commit-TS Parity**: Add `case PaxEncoding::DELTA_OF_DELTA:` to `DecodePaxMiniBlockCommitTs` (`src/columnar/pax_decoder.cpp`) so monotonic `_commit_ts` Mini-Blocks decode cleanly, and explicitly reject `PaxEncoding::ALP` / `PaxEncoding::CHIMP128` on `_commit_ts` with `SqlState::DATA_CORRUPTED` (satisfying `-Wswitch`).

---

### 4.2 `PAX_ENCODING_ALP (6)` (SIGMOD 2024 Adaptive Lossless Floating-Point)

#### Eligibility
- Column type: `TypeId::FLOAT8` only.
- Non-NULL count: `16 <= n <= 65535` (guarantees `uint16_t` exception positions cover every dense index without overflow; note RockSQL's default `kMiniBlockRows = 4096`).

#### Shared Exact Conversion Formula & Constants
To eliminate any possibility of compiler FMA / rounding divergence between encoder verification and decoder reconstruction, both paths share the exact inline constants and `DecodeAlpDouble` helper in `src/columnar/pax_ts_codecs.hpp`:

```cpp
// Powers of 10 from 10^0 to 10^18 (exact in IEEE-754 double up to 10^22;
// ALP uses e in [0..18] and f in [0..e]).
inline constexpr std::array<double, 19> kAlpPow10 = {
    1.0,    1e1,    1e2,    1e3,    1e4,    1e5,    1e6,
    1e7,    1e8,    1e9,    1e10,   1e11,   1e12,   1e13,
    1e14,   1e15,   1e16,   1e17,   1e18,
};

// Exact IEEE-754 reciprocal powers of 10 from 10^0 to 10^-18 (matching SIGMOD
// 2024 ALP `FACT_ARR`, using multiplication instead of slow FP division).
inline constexpr std::array<double, 19> kAlpInvPow10 = {
    1.0,     1e-1,    1e-2,    1e-3,    1e-4,    1e-5,    1e-6,
    1e-7,    1e-8,    1e-9,    1e-10,   1e-11,   1e-12,   1e-13,
    1e-14,   1e-15,   1e-16,   1e-17,   1e-18,
};

// Maximum safe |scaled| magnitude for ALP's exact IEEE-754 sweet-number
// rounding (`(x + SWEET) - SWEET`) and well within signed `int64_t` range.
inline constexpr double kAlpMaxScaledAbs = static_cast<double>((1LL << 51) - 1);
inline constexpr double kAlpSweet =
    static_cast<double>((1ULL << 51) + (1ULL << 52));

// Exact bit-identical reconstruction formula shared by BOTH encoder check and
// decoder loop (two multiplications, zero division).
[[nodiscard]] inline double DecodeAlpDouble(int64_t int_val, uint8_t e,
                                            uint8_t f) noexcept {
  return (static_cast<double>(int_val) * kAlpPow10[f]) * kAlpInvPow10[e];
}

// Attempts bit-exact ALP encoding of one IEEE-754 double `v` under `(e, f)`.
// UBSan-safe: verifies `std::isfinite` and `std::abs(scaled) <= kAlpMaxScaledAbs`
// strictly BEFORE `static_cast<int64_t>`. Automatically rejects `-0.0`, `±Inf`,
// `NaN`, subnormals, and precision outliers into the exception list.
[[nodiscard]] inline bool TryEncodeAlpDouble(double v, uint8_t e, uint8_t f,
                                             int64_t* out_int) noexcept {
  if (!std::isfinite(v)) {
    return false;
  }
  const double scaled = (v * kAlpPow10[e]) * kAlpInvPow10[f];
  if (!std::isfinite(scaled) || std::abs(scaled) > kAlpMaxScaledAbs) {
    return false;
  }
  const double rounded = (scaled + kAlpSweet) - kAlpSweet;
  const int64_t int_val = static_cast<int64_t>(rounded);
  if (std::bit_cast<uint64_t>(DecodeAlpDouble(int_val, e, f)) !=
      std::bit_cast<uint64_t>(v)) {
    return false;
  }
  *out_int = int_val;
  return true;
}
```

> **Note on Compiler Contraction (`-ffp-contract`)**: Both `TryEncodeAlpDouble` and `DecodeAlpDouble` use `(a * b) * c` with zero FMA-eligible addend (pure multiply-multiply), so IEEE-754 evaluation order is deterministic across clang/GCC/x86-64/ARM64.

#### Two-Stage `(e, f)` Parameter Selection
1. **Stage 1 — Fast Strided Sampling (`<= 32` samples)**:
   - Sample `S = min(n, 32)` evenly spaced values across the Mini-Block (`idx = i * n / S`).
   - Search `e` from `0` to `18` (breaking outer `e` ONLY if `v * kAlpPow10[e]` overflows IEEE-754 `double` to `±Inf` for every finite sample — **NEVER** break outer `e` on `kAlpMaxScaledAbs`, because `kAlpInvPow10[14]` has minimal `0.0075`-ULP error and decimal datasets with `|v| >= 23` require reaching `(e=14, f=13)` or `(e=14, f=12)` to achieve `0%` exceptions!).
   - For each `e`, iterate `f` **downward** from `e` down to `0`: as `f` decreases, `|scaled| = |(v * 10^e) * 10^-f|` increases monotonically, so we may safely break the inner `f` loop once every finite sample exceeds `kAlpMaxScaledAbs`.
   - For each `(e, f)`, count sample exceptions `sample_exc` and compute `sample_bw = bit_width(max_int - min_int)` across encoded samples, estimating full-block bytes as:
     `est_bytes = 13 + BitPackedBytes(n, sample_bw) + (sample_exc * n / S) * 10`.
   - Maintain the single best `(best_e, best_f)` (tie-breaking on smaller `sample_exc`, then smaller `e`, then larger `f`).
   - **Fast bailout**: if `best_sample_exc * 100 > S * 25` (unless `forced_encoding == ALP`), bail out immediately before scanning all `n` values! (Saves full-block work on noisy/scientific float blocks that will go to `CHIMP128`.)
2. **Stage 2 — Full Mini-Block Encoding**:
   - Single pass over `vals[0 .. n-1]`:
     - Call `TryEncodeAlpDouble(v, best_e, best_f, &int_val)`.
     - Track `first_valid_int`, `min_int`, `max_int`, and record any failure in `exceptions` (`uint16_t pos`, `uint64_t raw_bits = std::bit_cast<uint64_t>(v)`).
     - When `forced_encoding != ALP` and `exceptions.size() * 100 > n * 15`, abort early and mark `ALP` ineligible!
   - Replace every exception slot in `int_vals[pos]` with `first_valid_int` (or `0` if `exceptions.size() == n`) so outliers never widen `[min_int, max_int]`.
   - Compute unsigned FOR range `range = static_cast<uint64_t>(max_int) - static_cast<uint64_t>(min_int)` and `bit_width = (range == 0) ? 0 : static_cast<uint8_t>(std::bit_width(range))`.
   - Compute unsigned offsets `offsets[i] = static_cast<uint64_t>(int_vals[i]) - static_cast<uint64_t>(min_int)`.

#### Wire Layout
```
Offset   Size                                      Field
------   ----------------------------------------  ------------------------------------------
0        1 B                                       e (uint8_t, 0..18)
1        1 B                                       f (uint8_t, 0..e)
2        8 B (LE)                                  for_base (int64_t stored as uint64_t LE)
10       1 B                                       bit_width (uint8_t, 0..64)
11       2 B (LE)                                  exc_count (uint16_t, 0..n)
13       BitPackedBytes(n, bit_width)              packed unsigned FOR offsets
+...     2 * exc_count B (LE)                      exc_positions[0 .. exc_count-1] (uint16_t)
+...     8 * exc_count B (LE)                      exc_raw_bits[0 .. exc_count-1] (uint64_t)
```
- Exact size: `13 + BitPackedBytes(n, bit_width) + exc_count * 10` bytes.

#### Decoding & Validation
- Validation (`SqlState::DATA_CORRUPTED` on any violation):
  - `if (non_null_count == 0 || non_null_count > 65535u)` -> error.
  - `if (avail < 13u)` -> error.
  - `e = payload[0]`, `f = payload[1]`, `for_base = static_cast<int64_t>(LoadU64Le(payload + 2))`, `bit_width = payload[10]`, `exc_count = LoadU16Le(payload + 11)`.
  - `if (e > 18u || f > e || bit_width > 64u || exc_count > non_null_count)` -> error.
  - `packed_bytes = BitPackedBytes(non_null_count, bit_width)`.
  - `exc_pos_bytes = static_cast<size_t>(exc_count) * 2u`, `exc_val_bytes = static_cast<size_t>(exc_count) * 8u`.
  - `if (avail - 13u < packed_bytes + exc_pos_bytes + exc_val_bytes)` -> error.
  - Validate every `exc_pos < non_null_count` (strict bounds check before any write!).
- **Identity Fast Path (`row_map.is_identity == true`, `out_count = row_map.out_count <= non_null_count`)**:
  - Writes directly into `double* dst = out_vec->GetData<double>()` strictly bounded by `out_count`:
    1. Validate ALL `exc_count` exception positions satisfy `exc_pos < non_null_count` (`DATA_CORRUPTED` otherwise).
    2. If `out_count == 0`, return `Status::Ok()`.
    3. `const double pow_f = kAlpPow10[f]; const double inv_e = kAlpInvPow10[e];`
    4. `BitUnpackStream(packed_ptr, packed_bytes, out_count, bit_width, [&](size_t i, uint64_t off) { const int64_t iv = static_cast<int64_t>(base_u64 + off); dst[i] = (static_cast<double>(iv) * pow_f) * inv_e; });`
    5. Patch exceptions strictly where `pos < out_count`: `dst[pos] = std::bit_cast<double>(raw_bits);`.
  - Zero intermediate array allocation, branchless inner multiply loop, auto-vectorizable, and 100% OOB-safe on prefix `SelectionVector` scans!
- **NULL / SelectionVector Scatter Path**:
  - Decode all `non_null_count` doubles into `scratch->f64_buf` (reusable `std::vector<double>` added to `PaxDecodeScratch`, zero steady-state heap allocations), patch `exc_count` exceptions in `scratch->f64_buf`, then scatter `dst[k] = f64_buf[s2d[k]]` (marking `kNull` invalid).

---

### 4.3 `PAX_ENCODING_CHIMP128 (7)` (VLDB 2022 128-Slot Ring-Buffer XOR)

#### Eligibility
- Column type: `TypeId::FLOAT8` only.
- Non-NULL count: `n >= 16`.

#### Exact Algorithm (VLDB 2022 Chimp128, UB-Free Bitstream)
- **Parameters**:
  - Ring buffer size `kRingSize = 128` (`kRingMask = 127`, 7-bit ring slot index).
  - Trailing-zero hash-match threshold `kTrailingThreshold = 13` (`6 + log2(128)` per VLDB 2022 §3.2).
  - Hash table size `kHashSize = 16384` (`kHashMask = 0x3FFF`, indexed by lowest 14 bits of raw `uint64_t` float bits, storing the most recent sequence index `int32_t`, initialized to `-1`).
  - Quantized leading-zero 8-entry table (3-bit code `0..7`):
    ```cpp
    inline constexpr std::array<uint8_t, 8> kChimpLeadingDecode = {
        0, 8, 12, 16, 18, 20, 22, 24};
    ```
    With exact O(1) encode table `kChimpLeadingEncode[65]` mapping any `lz in [0..64]` to the largest index `code in [0..7]` such that `kChimpLeadingDecode[code] <= lz` (`0..7 -> 0`, `8..11 -> 1`, `12..15 -> 2`, `16..17 -> 3`, `18..19 -> 4`, `20..21 -> 5`, `22..23 -> 6`, `24..64 -> 7`).

- **Bit-Writer / Bit-Reader Invariants (MSB-First, 100% UB-Free)**:
  - Bits are packed MSB-first into a byte buffer via a 64-bit accumulator (`WriteBits(uint64_t val, unsigned nbits)` where `1 <= nbits <= 64`, splitting `nbits == 64` or masking safely with `nbits == 64 ? val : (val & ((uint64_t{1} << nbits) - 1u))` so shift counts are **always strictly `< 64`**).
  - `BitReader::ReadBits(unsigned nbits, uint64_t* out)` checks `if (bit_pos_ + nbits > total_bits_) return false;` BEFORE every read, preventing any out-of-bounds read on truncated/corrupt streams.

- **Encoding** over `raw_bits[0 .. n-1]` (`uint64_t`):
  - Store `v0 = raw_bits[0]` verbatim in the 8-byte LE header; insert `ring[0] = v0`, `indices[v0 & kHashMask] = 0`, `stored_leading = 65` (sentinel meaning no prior leading-zero window yet).
  - For `i = 1 .. n - 1`:
    1. `cur = raw_bits[i]`; look up `cand_seq = indices[cur & kHashMask]`.
    2. Check ring-buffer validity: `cand_valid = (cand_seq >= 0 && (i - cand_seq) <= 128)`.
    3. Compute `prev_seq = i - 1`; `xor_prev = cur ^ ring[prev_seq & 127]`.
    4. Select reference `(ref_seq, x)`:
       - If `cand_valid`: compute `xor_cand = cur ^ ring[cand_seq & 127]`.
       - If `xor_cand == 0`: use `(cand_seq, 0)` (exact match!).
       - Else if `std::countr_zero(xor_cand) > kTrailingThreshold`: use `(cand_seq, xor_cand)` (strong trailing-zero match!).
       - Else: use `(prev_seq, xor_prev)`.
    5. Emit one of the 4 exact 2-bit control tags:
       - **Case `00` (`x == 0`)**:
         - Emit `0b00` (2b) + `ref_seq & 127` (7b).
         - Reset `stored_leading = 65` (matching VLDB 2022 Chimp128: exact matches do not update `stored_leading`).
       - **Case `01` (`x != 0 && std::countr_zero(x) > kTrailingThreshold`)**:
         - `lz_code = kChimpLeadingEncode[std::countl_zero(x)]`, `lz = kChimpLeadingDecode[lz_code]`.
         - `tz = static_cast<unsigned>(std::countr_zero(x))` (`14..63`).
         - `sig_bits = 64u - lz - tz` (strictly in `[1 .. 50]` since `lz <= 24` and `tz >= 14`; guaranteed `sig_bits >= 1` because `x != 0` and `lz <= countl_zero(x)`!).
         - Emit `0b01` (2b) + `ref_seq & 127` (7b) + `lz_code` (3b) + `(sig_bits - 1u)` (6b) + `(x >> tz)` (`sig_bits` bits).
         - Reset `stored_leading = 65`.
       - **Case `10` (`x != 0 && tz <= kTrailingThreshold` against `prev_seq`, AND `stored_leading <= 24 && std::countl_zero(x) >= stored_leading`)**:
         - Reuse `stored_leading` against `ring[(i - 1) & 127]`:
         - `rem_bits = 64u - stored_leading` (`40..64`).
         - Emit `0b10` (2b) + `x` (`rem_bits` low bits).
       - **Case `11` (`x != 0 && tz <= kTrailingThreshold` against `prev_seq`, updating `stored_leading`)**:
         - `lz_code = kChimpLeadingEncode[std::countl_zero(x)]`; `stored_leading = kChimpLeadingDecode[lz_code]`.
         - `rem_bits = 64u - stored_leading` (`40..64`).
         - Emit `0b11` (2b) + `lz_code` (3b) + `x` (`rem_bits` low bits).
    6. Update ring & hash: `ring[i & 127] = cur; indices[cur & kHashMask] = static_cast<int32_t>(i);`.

> **Subtlety Checked**: Notice that when `cand_valid` matched with `tz <= kTrailingThreshold`, step 4 falls back to `(prev_seq, xor_prev)`. Therefore Cases `10` and `11` **ALWAYS** XOR against `ring[(i - 1) & 127]` — never needing an extra 7-bit ring index! And Case `01` encodes `sig_bits - 1` in 6 bits (`0..63` -> `sig_bits in 1..64`), unambiguously supporting every possible width with zero special cases.

#### Wire Layout
```
Offset   Size               Field
------   -----------------  ----------------------------------------
0        8 B (LE)           first_raw_bits (uint64_t)
8        4 B (LE)           bitstream_len (uint32_t)
12       bitstream_len B    MSB-first Chimp128 bitstream for vals[1..n-1]
```
- Exact size: `12 + bitstream_len` bytes.

#### Decoding & Validation
- Validation (`SqlState::DATA_CORRUPTED` on any violation):
  - `if (non_null_count == 0 || avail < 12u)` -> error.
  - `bitstream_len = LoadU32Le(payload + 8)`; `if (avail - 12u < bitstream_len)` -> error.
  - Initialize `ring[0] = LoadU64Le(payload)`, `stored_leading = 65`.
  - **Prefix-Selection Safety (`out_count = row_map.out_count <= non_null_count`)**:
    - On the identity fast path (`row_map.is_identity == true`), if `out_count == 0` return `Status::Ok()`, write `dst[0] = std::bit_cast<double>(ring[0])`, and decode strictly `i = 1 .. out_count - 1` directly into `dst[i]` (stopping early on prefix scans matching `UnpackBitpackedToPtr`; full Mini-Block integrity is already verified by `XXH3-64`).
    - On the NULL / `SelectionVector` scatter path, decode `i = 1 .. max_dense_needed` (up to `non_null_count - 1`) into `scratch->f64_buf`, then scatter `dst[k] = f64_buf[s2d[k]]`.
  - For each decoded element `i`:
    - Read 2-bit `tag`.
    - `tag == 0b00`: read 7-bit `slot`; verify `slot < i` (if `i < 128`, rejects out-of-history slot on corrupt streams!); `cur = ring[slot]`; `stored_leading = 65`.
    - `tag == 0b01`: read 7-bit `slot` (verify `slot < i` when `i < 128`), 3-bit `lz_code`, 6-bit `sig_m1`; `lz = kChimpLeadingDecode[lz_code]`, `sig_bits = sig_m1 + 1u`; verify `lz + sig_bits <= 64u`; `tz = 64u - lz - sig_bits`; read `sig_bits` into `center`; `cur = ring[slot] ^ (center << tz)` (safe since `tz < 64` because `sig_bits >= 1`); `stored_leading = 65`.
    - `tag == 0b10`: verify `stored_leading <= 24u`; `rem_bits = 64u - stored_leading`; read `rem_bits` into `x`; `cur = ring[(i - 1) & 127] ^ x`.
    - `tag == 0b11`: read 3-bit `lz_code`; `stored_leading = kChimpLeadingDecode[lz_code]`; `rem_bits = 64u - stored_leading`; read `rem_bits` into `x`; `cur = ring[(i - 1) & 127] ^ x`.
    - Store `ring[i & 127] = cur` and emit `std::bit_cast<double>(cur)`.

---

## 5. Unified Cost-Based Selection in `EncodePaxMiniBlock`

Signature update in `src/columnar/pax_codec.hpp`:
```cpp
[[nodiscard]] Result<EncodedMiniBlock> EncodePaxMiniBlock(
    const PaxRawColumnSlice& slice, ColumnarCompression compression,
    int zstd_level = 3,
    std::optional<PaxEncoding> forced_encoding = std::nullopt,
    bool enable_ts_codecs = true);
```
(Defaulting `enable_ts_codecs = true` preserves 100% source compatibility with existing unit-test call sites while `PaxSegmentWriter` forwards `options_.enable_ts_codecs`.)

### Selection Rules

1. **`forced_encoding.has_value()`** (test/diagnostic override):
   - Supports all 8 `PaxEncoding` values:
     - `DELTA_OF_DELTA`: eligible iff `int_bitpackable && n >= 3`, else falls back to `PLAIN`.
     - `ALP`: eligible iff `slice.type.id == TypeId::FLOAT8 && n >= 16 && n <= 65535` (allows up to `n` exceptions when explicitly forced!), else falls back to `PLAIN`.
     - `CHIMP128`: eligible iff `slice.type.id == TypeId::FLOAT8 && n >= 16`, else falls back to `PLAIN`.
2. **High-entropy `VECTOR` / `GEOMETRY`**: Unchanged direct `PLAIN` fast path.
3. **Adaptive Selection (`!forced_encoding.has_value()`)**:
   - **Step A (Fast RLE Dominant Path)**: If `n >= 4 && num_runs <= n / 4 && rle_size < plain_size` -> select `RLE` immediately (constant or heavily run-length data).
   - **Step B (Candidate Byte-Size Competition)**:
     - Start with `best = PLAIN`, `best_bytes = plain_size`.
     - Evaluate `DICTIONARY` when `n >= 4 && dict_cap >= 1` (`dict_cap = min(4096, n / 2)`): if `dict_cand.eligible && dict_cand.encoded_bytes < best_bytes`, record `DICTIONARY` as provisional `best`.
     - **If `int_bitpackable && n >= 2`**:
       - Compute `for_size`, `delta_size` (if `is_monotonic`), and (when `enable_ts_codecs && n >= 3`) `dod_size` via `AnalyzeDeltaOfDelta(...)` in a single linear pass (computing `dod_bw` without allocating the packed buffer unless `DELTA_OF_DELTA` wins!).
       - Pick best integer codec:
         - Start with best of `FOR_BITPACK` and (if `is_monotonic`) `DELTA_BITPACK`.
         - If `enable_ts_codecs && n >= 3`: `DELTA_OF_DELTA` beats `DELTA_BITPACK` iff `dod_size * 100 <= delta_size * 95` (and beats `FOR_BITPACK` when `dod_size < for_size`).
       - If the winning integer codec's size `< best_bytes`, it beats `DICTIONARY` / `PLAIN`!
     - **Else if `enable_ts_codecs && slice.type.id == TypeId::FLOAT8 && n >= 16`**:
       - Try `ALP` (`n <= 65535`, `exc_count * 100 <= n * 15`) -> yields `alp_encoded` buffer + `alp_size` (or ineligible).
       - If `ALP` is ineligible OR `alp_size * 100 > plain_size * 30` (skip `CHIMP128` completely when `ALP` already achieves `>= 3.3x` compression, avoiding unnecessary `CHIMP128` encoding CPU on obviously decimal telemetry!), evaluate `CHIMP128` -> yields `chimp_encoded` buffer + `chimp_size`.
       - Pick between `ALP` and `CHIMP128`: if both eligible, prefer `ALP` whenever `alp_size * 100 <= chimp_size * 110`; else pick the smaller one.
       - If the winning float codec's size `< best_bytes`, it beats `DICTIONARY` / `PLAIN`!
   - **Step C (Outer Compression)**: Existing `ApplyOuterCompression` (`< 95%` threshold) runs unchanged. Because `ALP`/`CHIMP128`/`DELTA_OF_DELTA` already remove redundancy tightly, `ZSTD` is skipped automatically when it saves `< 5%`, avoiding unnecessary decompression CPU on read!

> **Builder Call (Performance Guard)**: Skipping `CHIMP128` trial when `ALP` already compresses below `30%` of `PLAIN` (i.e. `<= 2.4` bytes/double) eliminates double-encoding overhead on decimal telemetry while still comparing `ALP` vs `CHIMP128` on borderline float distributions (`30%..100%` of `PLAIN`).

---

## 6. `GLOBAL_ADMIN` GUC Plumbing (`rocksql.pax_enable_ts_codecs`)

Zero compile-firewall leaks (`src/columnar/` NEVER includes `server/` or `session_config.hpp`):

1. **`src/common/base/config.hpp`**:
   - Add `inline constexpr bool kDefaultPaxEnableTsCodecs = true;`
   - Add `bool pax_enable_ts_codecs = kDefaultPaxEnableTsCodecs;` to `DbConfig`.
2. **`src/columnar/pax_format.hpp`**:
   - Add `bool enable_ts_codecs = true;` to `PaxWriterOptions`.
3. **`src/columnar/columnar_manager.hpp` / `columnar_manager.cpp` / `columnar_manager_cold.cpp` / `columnar_replica.{hpp,cpp}`**:
   - Add `bool enable_ts_codecs = true;` to `ColumnarManagerConfig`.
   - Store `std::atomic<bool> enable_ts_codecs_{true};` on `ColumnarManager`, exposed via:
     - `void SetEnableTsCodecs(bool enabled) noexcept;`
     - `[[nodiscard]] bool enable_ts_codecs() const noexcept;`
   - Propagate cleanly to ALL writer sites (including static snapshot builds and pre-recovery startup!):
     - `ColumnarReplica` holds a `const std::atomic<bool>* enable_ts_codecs_ = nullptr;` pointer owned by `ColumnarManager` (valid for the entire lifetime of `ColumnarManager` since replicas are destroyed in `ColumnarManager::~ColumnarManager()`); `MakeWriterOptions(spec, table, enable_ts_codecs)` sets `opts.enable_ts_codecs = enable_ts_codecs`.
     - Static `ColumnarReplica::BuildSnapshotSegmentsToDir(...)` accepts explicit `bool enable_ts_codecs = true` and forwards it to `MakeWriterOptions(...)` across all 4 call sites:
       1. `ColumnarManager::RecoverOnOpen`
       2. `ColumnarManager::OnReplicaCommitted` (`CREATE TABLE ... WITH (columnar_replica = on)`)
       3. `ColumnarManager::PrebuildReplicaSnapshotToDir` (online `ALTER TABLE SET (columnar_replica = on)`)
       4. `ColumnarReplica::RebuildFromStorageLocked` (`RESYNC_REQUIRED` / `TRUNCATE` rebuild)
     - `BuildColdPaxWriterOptions(table, enable_ts_codecs)` in `columnar_manager_cold.cpp` reads `enable_ts_codecs_.load(std::memory_order_relaxed)` for ALL 4 call sites:
       1. `BuildColdSegmentsFromRowStore` (`TIERED` `HOT -> COLD` sealing + `APPEND_ONLY` staging flush)
       2. `BuildColdSegmentsFromColdMerged` (`TIERED` patch re-compaction)
       3. `OpenAppendOnlySegmentStream` (`APPEND_ONLY` Direct-to-PAX bulk `INSERT` / `COPY FROM`)
       4. `BuildCompactedSegmentsFromSegmentIds` (`APPEND_ONLY` L2 compaction)
4. **`src/server/database.{hpp,cpp}`**, **`src/server/session_config.hpp`**, **`src/server/session.cpp`**, **`src/server/guc_registry.{hpp,cpp}`**:
   - In `Database::Open`, pass `normalized.pax_enable_ts_codecs` into `ColumnarManagerConfig` (or call `columnar_manager_->SetEnableTsCodecs(normalized.pax_enable_ts_codecs)`) **strictly BEFORE `RecoverAllOnOpen()`** so startup rebuilds honor `DbConfig::pax_enable_ts_codecs`.
   - Add `std::atomic<bool> pax_enable_ts_codecs_{kDefaultPaxEnableTsCodecs};` on `Database` with getter/setter (`SetPaxEnableTsCodecs(bool)` updates BOTH `Database::pax_enable_ts_codecs_` AND `columnar_manager_->SetEnableTsCodecs(enabled)`).
   - Register `rocksql.pax_enable_ts_codecs` in `guc_registry.cpp` as **`GLOBAL_ADMIN`** boolean:
     - `SET rocksql.pax_enable_ts_codecs = off / on` updates process-wide immediately across all sessions and background writers.
     - `SET LOCAL rocksql.pax_enable_ts_codecs = ...` rejects with `55P02` (`CANT_CHANGE_RUNTIME_PARAM`).
     - `RESET ALL` leaves `GLOBAL_ADMIN` untouched; explicit `RESET rocksql.pax_enable_ts_codecs` restores `DbConfig::pax_enable_ts_codecs`.
     - `SHOW rocksql.pax_enable_ts_codecs` returns live `"on"` / `"off"`.

---

## 7. Observability View (`pg_catalog.rocksql_pax_encoding_stats`)

### 7.1 Schema (11 Columns)

| Column | Type | Semantics |
| :--- | :--- | :--- |
| `table_id` | `INT4` | Physical table/partition `table_id` |
| `schema_name` | `TEXT` | Schema name |
| `table_name` | `TEXT` | Table or child partition name |
| `columnar_mode` | `TEXT` | `'replica'`, `'tiered'`, or `'append_only'` |
| `column_name` | `TEXT` | User column name, `'_pk'`, `'_commit_ts'`, or `'col#<id>'` for dropped columns |
| `encoding` | `TEXT` | `'PLAIN'`, `'RLE'`, `'DICTIONARY'`, `'FOR_BITPACK'`, `'DELTA_BITPACK'`, `'DELTA_OF_DELTA'`, `'ALP'`, `'CHIMP128'` |
| `mini_block_count` | `INT8` | Total Mini-Blocks with this `(table, column, encoding)` across active `.pax` segments |
| `row_count` | `INT8` | Sum of `MiniBlockMeta::row_count` |
| `encoded_bytes` | `INT8` | Sum of `MiniBlockMeta::uncompressed_size` (post-encoding, pre-outer-compression bytes) |
| `compressed_bytes` | `INT8` | Sum of `MiniBlockMeta::compressed_size` (exact on-disk Mini-Block bytes) |
| `compression_ratio` | `FLOAT8` | True end-to-end compression ratio: for fixed-width columns (`FixedElementBytes(type_id) > 0`, plus `8` B for `kSystemCommitTsColId`), `((row_count - null_count) * elem_bytes) / max(1, compressed_bytes)`; for varlen columns, `encoded_bytes / max(1, compressed_bytes)` (`0.0` when numerator is `0`) |

> **Design Note**: Using `encoded_bytes` for `MiniBlockMeta::uncompressed_size` and computing `compression_ratio` against raw logical width for fixed-width columns ensures that 17-byte `DELTA_OF_DELTA` (where outer `ZSTD` is skipped) accurately reports `~1927x` rather than a misleading `1.0`!

### 7.2 Firewall-Clean Collection Path

1. **`src/common/obs/engine_telemetry.hpp`**:
   - Add `struct PaxEncodingTelemetryRow` and virtual method `GetPaxEncodingStats()` on `EngineTelemetryProvider` (default returns empty vector).
2. **`src/columnar/columnar_replica.{hpp,cpp}` & `src/columnar/columnar_manager.{hpp,cpp}`**:
   - Add `ColumnarReplica::AppendEncodingStats(...)` inspecting the replica's current `SegmentSnapshot` footers (`reader->footer()`).
   - Add `ColumnarManager::CollectPaxEncodingStats(const TableCatalogEntry& table, uint64_t visible_ts, std::vector<PaxEncodingTelemetryRow>* out)` inspecting:
     - For `REPLICA` mode: active `ColumnarReplica` segments.
     - For `TIERED` (`COLD` partitions) and `APPEND_ONLY` mode: active `PaxSegmentLedger` entries visible at `visible_ts`, opening/reusing cached `PaxSegmentReader` handles via `GetOrOpenLedgerReader` (**zero data page reads**, footer metadata only!).
   - Accumulate per `(col_id, PaxEncoding)` in a small flat map, resolve `col_id` -> `column_name` against `table.columns` (plus `kSystemPkColId -> "_pk"`, `kSystemCommitTsColId -> "_commit_ts"`), and emit sorted deterministic rows `(schema_name, table_name, column_name, encoding)`.
3. **`src/server/database.{hpp,cpp}`**:
   - Implement `Database::GetPaxEncodingStats()` pinning one short `READ_ONLY` `REPEATABLE_READ` snapshot (mirroring `GetColumnarTableStats()`), iterating non-`NONE` tables, and delegating to `columnar_manager_->CollectPaxEncodingStats(...)`.
4. **`src/catalog/pg_catalog/rocksql_telemetry_views.cpp`**:
   - Register `rocksql_pax_encoding_stats` in `pg_catalog` virtual table table (`kRocksqlPaxEncodingStatsCols`, `EstimateRocksqlPaxEncodingStatsRows`, `MaterializeRocksqlPaxEncodingStats`).

---

## 8. File Ownership & Compile-Firewall Matrix

| File | Action | Responsibility |
| :--- | :--- | :--- |
| `src/columnar/pax_format.hpp` | Edit | Add `DELTA_OF_DELTA=5`, `ALP=6`, `CHIMP128=7`, `PaxEncodingName()`, `PaxWriterOptions::enable_ts_codecs` |
| `src/columnar/proto/columnar.proto` | Edit | Add `PAX_ENCODING_DELTA_OF_DELTA=5`, `PAX_ENCODING_ALP=6`, `PAX_ENCODING_CHIMP128=7` |
| `src/columnar/pax_codec.hpp` | Edit | Add `bool enable_ts_codecs = true` to `EncodePaxMiniBlock`; add `std::vector<double> f64_buf` to `PaxDecodeScratch` |
| `src/columnar/pax_ts_codecs.hpp` | New | Private `src/columnar/` header: `ZigZagEncode64`/`ZigZagDecode64`, `DecodeAlpDouble`/`TryEncodeAlpDouble`, `DELTA_OF_DELTA`/`ALP`/`CHIMP128` encode/decode declarations |
| `src/columnar/pax_ts_codecs.cpp` | New | Implementation of `DELTA_OF_DELTA`, `ALP` (SIGMOD 2024), and `CHIMP128` (VLDB 2022) (~700–850 LOC, zero Protobuf/ZSTD/LZ4/RocksDB includes) |
| `src/columnar/pax_encoder.cpp` | Edit | Unified byte-cost selection integrating `DELTA_OF_DELTA`/`ALP`/`CHIMP128`, `enable_ts_codecs` gate, `ToPbEncoding`/`FromPbEncoding` (`DATA_CORRUPTED` on `> 7`) |
| `src/columnar/pax_decoder.cpp` | Edit | Wire `DELTA_OF_DELTA`, `ALP`, `CHIMP128` into `DecodePaxMiniBlockToVector` (identity + NULL/`SelectionVector`) and `DELTA_OF_DELTA` into `DecodePaxMiniBlockCommitTs` |
| `src/columnar/pax_segment_writer.cpp` | Edit | Forward `options_.enable_ts_codecs` into `EncodePaxMiniBlock` |
| `src/columnar/columnar_replica.{hpp,cpp}` | Edit | Wire `enable_ts_codecs_` pointer into `MakeWriterOptions` + `AppendEncodingStats()` |
| `src/columnar/columnar_manager.{hpp,cpp}`, `columnar_manager_cold.cpp` | Edit | `enable_ts_codecs_` atomic + `SetEnableTsCodecs` + `BuildColdPaxWriterOptions` + `CollectPaxEncodingStats()` |
| `src/common/base/config.hpp` | Edit | Add `kDefaultPaxEnableTsCodecs` & `DbConfig::pax_enable_ts_codecs` |
| `src/common/obs/engine_telemetry.hpp` | Edit | Add `PaxEncodingTelemetryRow` & `EngineTelemetryProvider::GetPaxEncodingStats()` |
| `src/catalog/pg_catalog/rocksql_telemetry_views.cpp` | Edit | Register read-only `pg_catalog.rocksql_pax_encoding_stats` |
| `src/server/{database,session,session_config,guc_registry}.{hpp,cpp}` | Edit | Register `GLOBAL_ADMIN` GUC `rocksql.pax_enable_ts_codecs` & implement `Database::GetPaxEncodingStats()` |
| `scripts/check_layer_deps.py` | Edit | Extend `pax_codec_internal.hpp` Rule 2ac regex to allow `columnar/pax_ts_codecs.cpp` |
| `CMakeLists.txt` | Edit | Add `pax_ts_codecs.cpp`, `tests/unit/pax_ts_codecs_test.cpp`, `tests/integration/timeseries_stage3b_test.cpp`, and `bench_pax_ts_codecs` target |
| `tests/unit/columnar_pax_test.cpp` | Edit | Set `opts.enable_ts_codecs = false` in `AdaptiveSelectionTriggersAll5EncodingsNaturally` (preserving legacy 5-encoding regression); extend `DecodePaxMiniBlockCommitTsAllEncodingsParity` to cover `DELTA_OF_DELTA` (0 `-Wswitch` warnings) |
| `tests/unit/virtual_catalog_test.cpp` | Edit | Update built-in `pg_catalog` virtual table count assertion `40u -> 41u` for `rocksql_pax_encoding_stats` |
| `tests/unit/pax_ts_codecs_test.cpp` | New | Exhaustive unit, adversarial IEEE-754/int64 bit-exact, prefix-`SelectionVector` identity, NULL+SelectionVector, corrupt-payload, and randomized fuzz tests |
| `tests/integration/timeseries_stage3b_test.cpp` | New | End-to-end SQL tests across `REPLICA`/`TIERED`/`APPEND_ONLY`, `GLOBAL_ADMIN` GUC, `rocksql_pax_encoding_stats`, mixed-segment backward compatibility & restart recovery, compression-ratio gates |
| `benchmarks/micro/bench_columnar_exec.cpp` | Edit | Add `DELTA_OF_DELTA`/`ALP`/`CHIMP128` cases to `MakePaxSliceInput` and `EncodingLabel` (eliminating `-Wswitch` warnings) |
| `benchmarks/micro/bench_pax_ts_codecs.cpp` | New | Google Benchmark micro-suite comparing compression ratio, encode MB/s, and decode MB/s across all codecs |

---

## 9. Verification & Benchmark Plan

### 9.1 Unit & Adversarial Bit-Exact Tests (`tests/unit/pax_ts_codecs_test.cpp`)
1. **`DELTA_OF_DELTA` Exhaustive & Adversarial Suite**:
   - Regular-cadence `TIMESTAMPTZ` (1s / 100ms / 1min -> verifies `17` bytes uncompressed, `bit_width == 0`), jittered cadence, non-monotonic alternating sequences, `INT4` / `DATE` / `INT8` / `TIMESTAMP` / `TIMESTAMPTZ` / unsigned `kSystemCommitTsColId`.
   - Extreme boundary wraparound (`INT64_MIN`, `INT64_MAX`, `INT64_MIN -> INT64_MAX -> INT64_MIN`, `0 -> UINT64_MAX -> 0` under UBSan).
   - Interleaved NULL bitmaps (0%, 1%, 50%, 99%, 100% NULL) + full scan + sparse `SelectionVector` scatter (`sel` touching first/middle/last/random rows).
   - Corrupt payload fuzzing (truncated header, `bit_width = 65`, truncated bitstream, `n = 2` -> `DATA_CORRUPTED`).
2. **`ALP` Exhaustive & Adversarial IEEE-754 Suite**:
   - Decimal telemetry with 0..6 decimal places (IoT temperature, voltages, financial prices, negative values, mixed scales).
   - Bit-exact verification (`memcmp` / `std::bit_cast<uint64_t>`) on `-0.0` vs `+0.0`, `+Inf`, `-Inf`, subnormals (`denorm_min`, `-denorm_min`), `DBL_MAX`, `-DBL_MAX`, multiple distinct `NaN` payloads (`0x7ff8000000000001ULL`, `0x7ff80000deadbeefULL`, `0xfff8000012345678ULL`).
   - 100%-exception block with `forced_encoding = ALP` and 16%-exception block verifying automatic rejection in adaptive mode.
   - `DICTIONARY` competition test: 4,096-row 0.1°C temperature block with 500 distinct values MUST pick `ALP` over `DICTIONARY` and be strictly smaller.
   - NULL bitmaps + sparse `SelectionVector` + corrupt payloads (`e = 19`, `f > e`, `bit_width = 65`, `exc_count > n`, out-of-range `exc_pos >= n` -> `DATA_CORRUPTED`).
3. **`CHIMP128` Exhaustive & Adversarial IEEE-754 Suite**:
   - Smooth high-precision sinusoids, random-walk scientific signals, periodic repeating doubles (ring-buffer exact hit `00`), trailing-zero matches (`01`), unchanged leading window (`10`), updated leading window (`11`).
   - Bit-exact verification on `-0.0`, `±Inf`, subnormals, distinct `NaN` payloads, full-64-bit XOR transitions (`0x0000000000000000` <-> `0xFFFFFFFFFFFFFFFF`).
   - NULL bitmaps + sparse `SelectionVector` + truncated/corrupt bitstreams (invalid ring slot `>= i` when `i < 128`, `lz + sig_bits > 64`, `tag == 10` before any `stored_leading`, truncated bits -> `DATA_CORRUPTED`).
4. **Protobuf Footer & Corrupt Tag Tests**:
   - `EncodePaxFooter` / `DecodePaxFooter` round-trip with `DELTA_OF_DELTA`, `ALP`, `CHIMP128`.
   - Unknown `PaxEncodingPb(99)` fails closed with `SqlState::DATA_CORRUPTED`.
   - Randomized 100-seed property test across all column types and NULL patterns under ASan+UBSan.

### 9.2 End-to-End Integration Tests (`tests/integration/timeseries_stage3b_test.cpp`)
1. **`GLOBAL_ADMIN` GUC Lifecycle**: `SHOW`, `SET`, `RESET`, `SET LOCAL` -> `55P02`, cross-session visibility, `RESET ALL` preservation.
2. **Three-Mode Codec & Compression-Ratio Verification (`REPLICA`, `TIERED` Cold Seal, `APPEND_ONLY USING pax`)**:
   - Populate realistic 16,384-row IoT dataset (`ts` regular 1s cadence, `temp_c` 2-decimal `FLOAT8`, `signal_fft` high-precision `FLOAT8`, `dev_id` low-cardinality `INT4`).
   - Assert via `pg_catalog.rocksql_pax_encoding_stats`:
     - `ts` selects `DELTA_OF_DELTA` with `compression_ratio >= 100.0` (vs 8B raw logical width), `encoded_bytes` `>= 100x` smaller than the `pax_enable_ts_codecs = off` (`DELTA_BITPACK`) baseline, AND strictly smaller on-disk `compressed_bytes` with outer `ZSTD` bypassed!
     - `temp_c` selects `ALP` with `>= 2.5x` smaller on-disk `compressed_bytes` than the `pax_enable_ts_codecs = off` baseline (`PLAIN+ZSTD` / `DICTIONARY+ZSTD`).
     - `signal_fft` selects `CHIMP128` strictly smaller than `PLAIN`.
   - Verify exact SQL aggregate & row-by-row parity between `pax_enable_ts_codecs = off` and `on` (including `-0.0`, `NaN`, `Infinity`, `NULL`).
3. **Mixed Legacy/New Segment Coexistence, Compaction & Restart Recovery**:
   - Write Segment 1 with `pax_enable_ts_codecs = off` (`0..4` encodings), toggle `on`, write Segment 2 (`5..7` encodings), query across both, trigger compaction, close and reopen `Database`, verify exact results and `rocksql_pax_encoding_stats` consistency.

### 9.3 Micro-Benchmark (`benchmarks/micro/bench_pax_ts_codecs.cpp`)
- Measures on-disk bytes/row (user counter `bytes_per_row` & `ratio_vs_plain`), encode MB/s, and decode MB/s (full scan + 10% `SelectionVector` scan) for:
  - Regular-cadence & jittered `TIMESTAMPTZ`: `DELTA_OF_DELTA` vs `DELTA_BITPACK` vs `PLAIN+ZSTD`.
  - Decimal IoT telemetry `FLOAT8` (2 decimals, 500 distinct values): `ALP` vs `CHIMP128` vs `DICTIONARY` vs `PLAIN+ZSTD`.
  - High-precision scientific `FLOAT8` (noisy sinusoid): `CHIMP128` vs `ALP` (fallback) vs `PLAIN+ZSTD`.

### 9.4 Final Verification Gate
- `python3 scripts/check_layer_deps.py` exit `0` (0 warnings on new/touched TUs).
- Default build: full `rocksql_storage_txn_tests`, `rocksql_execution_tests`, `rocksql_frontend_opt_tests`, `rocksql_engine_unit_tests`, `rocksql_server_wire_tests`, `TimeSeriesStage3B*`, `ColumnarStage2*`, `rocksql_bench_columnar_exec` clean compile, and `bench_pax_ts_codecs` smoke run.
- ASan+UBSan (`ASAN_OPTIONS=detect_container_overflow=0`): `PaxTsCodecs*`, `ColumnarPax*`, `TimeSeriesStage3B*`.
- TSan: `PaxTsCodecs*`, `ColumnarManager*`, `TimeSeriesStage3B*`.
- Whole-branch adversarial code review by fresh `research` subagent.
