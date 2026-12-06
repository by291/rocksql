# Wave 1a Implementation Plan: Tiered RocksDB Compression, `simdjson` Binary JSONB, `RowCodec v2` Schema Evolution & `StorageAccess`

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (Native in-session execution) to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver RockSQL's Wave 1a zero-shim HTAP storage and data-representation foundation: `rocksdb[lz4,zstd]` tiered compression, `simdjson`-powered self-contained Binary `JSONB`, `common/composite_codec` + `RowCodec v2` `schema_version` evolution decoding, and the `StorageAccess` facade.

**Architecture:** All four tracks are strictly orthogonal to Wave 1b's atomic UDT / 4-CF switch, keeping all 856+ existing tests green on every commit with zero temporary compatibility shims (A-G2). `simdjson` is linked `PRIVATE` to `rocksql_core`; `TypeId::JSONB` has a single canonical binary representation everywhere internally; `RowCodec` keeps its existing `kLiveTag` header for Wave 1a while activating `schema_version` evolution decoding; and `RocksEngine` implements `StorageAccess` directly so `src/execution/` drops `storage/rocks_engine.hpp`.

**Tech Stack:** C++20, CMake + Ninja + vcpkg, RocksDB 11.8.1 (`lz4`, `zstd`), `simdjson` 5.0.6, GoogleTest, ASan+UBSan, TSan.

**Spec:** [2026-12-06-p7-w1a-tiered-compression-binary-jsonb-rowcodec-v2-design.md](../specs/2026-12-06-p7-w1a-tiered-compression-binary-jsonb-rowcodec-v2-design.md)

## Global Constraints

- Zero compiler warnings under `-Wall -Wextra -Wpedantic`.
- Clean RockSQL code style: logical blank lines separating phases/blocks, detailed banner and inline invariant comments.
- Clean subsystem-scoped commit messages (never `feat(phasexxx)` prefixes).
- `simdjson::simdjson` linked `PRIVATE` to `rocksql_core` (zero `<simdjson.h>` in headers).
- Single canonical Binary `JSONB` internal representation everywhere in `Value`/`Vector`/`RowCodec`/`TupleDataCollection` (zero dual text/binary format sniffing — A-G2).
- `src/common/` stays free of upward domain module includes; `src/execution/` has zero `storage/rocks_engine.hpp` includes; `src/execution/operators/` has zero direct `<rocksdb/...>` includes.

## Review Focus

- **JSONB top-level scalars & trailing garbage in `simdjson`**: `simdjson::ondemand::document` can silently accept trailing tokens after a top-level scalar (`"123 abc"`, `"true false"`, `"null 1"`) unless `doc.at_end()` is checked; every scalar/container parse must reject trailing non-whitespace tokens with `22P02`.
- **JSONB `\u0000` in both object keys AND string values**: `simdjson` decodes `\u0000` into an embedded `'\0'` byte without error; every unescaped key and string must explicitly scan for `'\0'` and return `SqlState::UNTRANSLATABLE_CHARACTER` (`22P05`).
- **JSONB arbitrary-precision numbers & `-0.0` normalization**: `1e500`, `-1e500`, `1e-500`, `1.00`, `1`, and `-0.0` must use `raw_json_token()` (never `get_double()`), compare equal (`1 == 1.00 == 1e0`, `-0.0 == 0`), preserve display text (`1.00` stays `1.00`, `-0.0` formats as `0`), and round-trip identically through `EncodeJsonbAsc` / `DecodeJsonbAsc`.
- **Binary JSONB `kObject` duplicate keys & PG `(len, lex)` ordering**: Duplicate keys (`{"b": 1, "a": 2, "b": 3}`) must keep the **last** value (`{"a": 2, "b": 3}`), and key binary search must order shorter keys before longer keys (`"z" < "aa"`).
- **`RowCodec` evolution bounds & default-value safety**: Historical rows with truncated headers, unknown `schema_version`, mismatched `physical_col_count`, or projected columns referencing added defaults (`kAbsentSlot`) must fail cleanly with `INTERNAL_ERROR` on corruption and never read out-of-bounds offsets.

---

### Task 1: Dependencies (`rocksdb[lz4,zstd]`, `simdjson`) & Tiered RocksDB Compression

**Files:**
- Modify: `vcpkg.json`
- Modify: `CMakeLists.txt`
- Modify: `src/storage/rocks_engine.cpp`
- Test: `tests/unit/storage_codec_test.cpp`

**Interfaces:**
- Produces: `rocksdb[lz4,zstd]` (`kLZ4Compression` + `kZSTD`) and `simdjson::simdjson` (`PRIVATE` on `rocksql_core`); `RocksEngine::Open` configures `cf_data` L0/L1 `kLZ4Compression`, L2+ `kZSTD`, `bottommost_compression = kZSTD`, `cf_meta`/`default` `kLZ4Compression`.

- [ ] **Step 1**: Update `vcpkg.json` (`rocksdb` features `["lz4", "zstd"]`, add `"simdjson"`) and wire `find_package(simdjson CONFIG REQUIRED)` + `PRIVATE simdjson::simdjson` in `CMakeLists.txt`.
- [ ] **Step 2**: Configure `cf_data` tiered compression (`L0/L1 = kLZ4Compression`, `L2..L6 = kZSTD`, `bottommost_compression = kZSTD`) and `cf_meta` / `default` `kLZ4Compression` in `src/storage/rocks_engine.cpp` with `LZ4_Supported()` / `ZSTD_Supported()` assertions.
- [ ] **Step 3**: Add `StorageCodecTest.RocksEngineConfiguresTieredLz4AndZstdCompression` in `tests/unit/storage_codec_test.cpp` verifying `db()->GetOptions(cf_data())` and `cf_meta()`, plus flush + `CompactData()` round-trip across compressed SSTs.
- [ ] **Step 4**: Build (`cmake --preset default && cmake --build --preset default`, 0 warnings), run `./build/rocksql_unit_tests --gtest_filter="StorageCodecTest.*"`, and commit (`perf(storage): enable rocksdb lz4/zstd tiered compression and add simdjson dependency`).

---

### Task 2: Extract `common/composite_codec` & Activate `RowCodec v2` Schema-Version Evolution

**Files:**
- Create: `src/common/composite_codec.hpp`
- Create: `src/common/composite_codec.cpp`
- Modify: `CMakeLists.txt`
- Modify: `src/storage/row_codec.hpp`
- Modify: `src/storage/row_codec.cpp`
- Modify: `src/execution/tuple_data_collection.cpp` and any `execution/` files including `row_codec.hpp` solely for composite cells
- Test: `tests/unit/storage_codec_test.cpp`

**Interfaces:**
- Produces:
  - `common/composite_codec.hpp`: `EncodeCompositeCell(const Value&, std::string*)`, `DecodeCompositeCell(LogicalType, std::string_view) -> Result<Value>`.
  - `storage/row_codec.hpp`: `EvolvedColumnBinding`, `RowVersionLayout`, `RowCodec::ReadSchemaVersion(std::string_view) -> Result<uint16_t>`, `RowCodec::DecodeRowWithEvolution(...)`, `RowCodec::ForEachProjectedCellWithEvolution(...)`.

- [ ] **Step 1**: Create `src/common/composite_codec.{hpp,cpp}` using `common/binary_codec.hpp` helpers and add `src/common/composite_codec.cpp` to `CMakeLists.txt`.
- [ ] **Step 2**: Refactor `src/storage/row_codec.{hpp,cpp}` to delegate to `common/composite_codec.hpp`, deduplicate local endian helpers via `common/binary_codec.hpp`, and implement `ReadSchemaVersion`, `EvolvedColumnBinding`, `RowVersionLayout`, `DecodeRowWithEvolution`, and `ForEachProjectedCellWithEvolution`.
- [ ] **Step 3**: Migrate composite-only callers in `src/execution/` from `storage/row_codec.hpp` to `common/composite_codec.hpp`.
- [ ] **Step 4**: Add unit tests in `tests/unit/storage_codec_test.cpp` covering fast-path current version, historical `ADD COLUMN` (NULL and non-NULL defaults), `DROP COLUMN` (middle & trailing), multi-step `v0 -> v1 -> v2 -> v3` chains, projection pruning, and unknown/corrupt version diagnostics.
- [ ] **Step 5**: Build (0 warnings), run `./build/rocksql_unit_tests --gtest_filter="StorageCodecTest.*:CompositeTypeCodecTest.*:VectorExecTest.*"`, and commit (`refactor(storage): extract common composite codec and add RowCodec schema-version evolution`).

---

### Task 3: `StorageAccess` Facade & Decoupling `execution/` from `RocksEngine`

**Files:**
- Create: `src/storage/storage_access.hpp`
- Create: `src/storage/storage_access.cpp`
- Modify: `CMakeLists.txt`
- Modify: `src/storage/rocks_engine.hpp`
- Modify: `src/txn/txn.hpp`
- Modify: `src/server/database.hpp`
- Modify: `src/execution/operators/seq_scan.cpp`
- Modify: `src/execution/operators/index_scan.cpp`
- Modify: `scripts/check_layer_deps.py`

**Interfaces:**
- Produces: `StorageFormat`, `StorageAccess` (zero `<rocksdb/...>` includes), `RocksEngine : public StorageAccess`, `Transaction::storage_access() const noexcept`, `Database::storage_access() const noexcept`.

- [ ] **Step 1**: Create `src/storage/storage_access.{hpp,cpp}` and add to `CMakeLists.txt`.
- [ ] **Step 2**: Inherit `RocksEngine : public StorageAccess` (`override` `format()`, `data_dir()`, `CollectTableSplitKeys`, `CollectRangeSplitKeys`, `NotifyDataRangeDeleted`), and expose `StorageAccess* storage_access() const noexcept` on `Transaction` and `Database`.
- [ ] **Step 3**: Replace `#include "storage/rocks_engine.hpp"` and `txn_->engine()->Collect*SplitKeys(...)` in `src/execution/operators/seq_scan.cpp` and `src/execution/operators/index_scan.cpp` with `storage/storage_access.hpp` and `txn_->storage_access()->Collect*SplitKeys(...)`.
- [ ] **Step 4**: Tighten `scripts/check_layer_deps.py` to assert zero `storage/rocks_engine.hpp` includes under `src/execution/` and zero direct `<rocksdb/...>` includes under `src/execution/operators/`.
- [ ] **Step 5**: Build (0 warnings), run `python3 scripts/check_layer_deps.py` and `./build/rocksql_unit_tests --gtest_filter="Phase54aTest.*:ReverseScanTest.*"`, and commit (`refactor(storage): add StorageAccess facade and decouple execution scans from RocksEngine`).

---

### Task 4: `simdjson` On-Demand Binary `JSONB` Codec & Zero-DOM Operators

**Files:**
- Modify: `src/common/jsonb_utils.hpp`
- Modify: `src/common/jsonb_utils.cpp`
- Modify: `src/common/value.cpp`
- Modify: `src/server/wire/pg_wire.cpp`
- Modify: `src/storage/key_codec.cpp`
- Modify: `src/execution/expression_executor.cpp`
- Modify: `src/execution/tuple_data_collection.cpp`
- Modify: `src/execution/tuple_utils.cpp`
- Modify: `src/function/jsonb_functions.cpp`
- Modify: `src/function/aggregate_functions.cpp`
- Modify: `src/optimizer/constant_folding.cpp`
- Modify: 8 test files constructing raw `Value::MakeJsonb("...")` (`compact_agg_join_test.cpp`, `phase5_2b_vector_kernels_test.cpp`, `memory_sort_distinct_test.cpp`, `phase5_1b_storage_exec_test.cpp`, `stats_cost_test.cpp`, `extended_types_functions_test.cpp`, `phase6_2_test.cpp`, `sort_distinct_spill_test.cpp`, `agg_join_spill_test.cpp`)

**Interfaces:**
- Produces (in `namespace rocksql::jsonb`):
  - `ParseTextToBinary(std::string_view text) -> Result<std::string>` (`simdjson` On-Demand)
  - `FormatBinaryToText(std::string_view bin) -> std::string`
  - `FormatBinaryPretty(std::string_view bin) -> std::string`
  - `EncodeNodeToBinary(const JsonbNode&) -> std::string`, `DecodeBinaryToNode(std::string_view) -> Result<JsonbNode>`
  - Zero-DOM read/query/compare APIs: `BinaryTypeOf`, `BinaryArrayLength`, `BinaryGetField`, `BinaryGetIndex`, `BinaryExtractPath`, `BinaryToText`, `BinaryExists`, `BinaryContains`, `CompareBinary`, `BinaryReadScalarBool`, `BinaryReadScalarNumberRaw`
  - KeyCodec APIs operating directly on Binary JSONB: `EncodeJsonbAsc(std::string_view binary_jsonb, std::string* out)`, `DecodeJsonbAsc(std::string_view* cursor) -> Result<std::string>`, `ScanInvertedJsonbPayloadSpan(std::string_view)`.

- [ ] **Step 1**: Design and implement the new Binary `JSONB` format + `simdjson` On-Demand ingestion + zero-DOM operators in `src/common/jsonb_utils.{hpp,cpp}` (reusing `common/binary_codec.hpp`, thread-local `simdjson::ondemand::parser` + padded scratch buffer, strict `\u0000` `22P05`, depth `256` `54000`, `raw_json_token()` exact decimals, `at_end()` trailing-garbage rejection, PG `(len, lex)` dedup/sorting).
- [ ] **Step 2**: Migrate `src/common/value.cpp`, `src/server/wire/pg_wire.cpp`, `src/storage/key_codec.cpp`, `src/execution/expression_executor.cpp`, `src/execution/tuple_data_collection.cpp`, `src/execution/tuple_utils.cpp`, `src/function/jsonb_functions.cpp`, `src/function/aggregate_functions.cpp`, and `src/optimizer/constant_folding.cpp` to the Binary `JSONB` APIs.
- [ ] **Step 3**: Update existing tests that passed raw JSON text to `Value::MakeJsonb(...)` / `CompareJsonbText(...)`, and expand `tests/unit/extended_types_functions_test.cpp` with dedicated Binary `JSONB` tests covering all Review Focus items (top-level scalar trailing garbage, `\u0000` in keys & values, `1e500` / `-1e500` / `1.00` / `-0.0`, duplicate-key last-wins, PG `(len, lex)` binary search, nested `->`/`->>`/`#>`/`#>>`/`@>`/`?` zero-DOM extraction, and `EncodeJsonbAsc`/`DecodeJsonbAsc` round-trips).
- [ ] **Step 4**: Build (0 warnings), run `./build/rocksql_unit_tests --gtest_filter="ExtendedTypesFunctionsTest.*:CompactAggJoinTest.*:MemorySortDistinctTest.*:Phase52bVectorKernelsTest.*:Phase51bStorageExecTest.*:StatsCostTest.*:Phase6_2Test.*"`, and commit (`perf(jsonb): implement simdjson-backed binary JSONB storage and zero-DOM operators`).

---

### Task 5: Full Verification Gate, Whole-Branch Code Review & Docs Sync

**Files:**
- Modify: `docs/superpowers/specs/2026-12-06-architecture-clean-slate-htap-roadmap.md`
- Modify: `docs/superpowers/specs/2026-12-06-p7-w1a-tiered-compression-binary-jsonb-rowcodec-v2-design.md`

- [ ] **Step 1**: Run full default suite (`ctest --preset default -LE e2e --output-on-failure -j4` and `ctest --preset default -L e2e --output-on-failure`) and `python3 scripts/check_layer_deps.py`.
- [ ] **Step 2**: Rebuild and run `asan-ubsan` and `tsan` unit test suites covering storage, RowCodec evolution, Binary JSONB, parallel scans, and concurrency.
- [ ] **Step 3**: Dispatch a fresh code review subagent over the Wave 1a diff to verify zero bugs/regressions/style gaps; address any real findings.
- [ ] **Step 4**: Update Wave 1a checklist/ledger in `docs/superpowers/specs/2026-12-06-architecture-clean-slate-htap-roadmap.md` (keeping 1b/1c accurately split per Approach A) and mark the Wave 1a spec `Completed`, then commit cleanly.
