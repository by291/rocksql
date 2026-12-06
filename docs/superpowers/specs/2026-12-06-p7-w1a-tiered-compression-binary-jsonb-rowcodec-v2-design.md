# Phase 7 Wave 1a Design Spec: Tiered RocksDB Compression, `simdjson` Binary JSONB, `RowCodec v2` Schema Evolution & `StorageAccess` Facade

- **Date**: 2026-12-06
- **Status**: Approved (Executing)
- **Parent Roadmap**: [2026-12-06-architecture-clean-slate-htap-roadmap.md](2026-12-06-architecture-clean-slate-htap-roadmap.md)
- **Targets**: `R8-compression`, `R14-row/jsonb`, `R7-storage` (Approach A — clean zero-shim pre-UDT foundation feeding Wave 1b's atomic 4-CF UDT switch)

---

## 1. Intent & Why Now

Wave 1 resets RockSQL's lower storage/transaction/catalog engine for HTAP. During Wave 1a scoping, codebase recon surfaced a hard coupling boundary: once `cf_data` / `cf_index` enable RocksDB User-Defined Timestamps (`BytewiseComparatorWithU64Ts`) and `RowCodec` drops its 1-byte `kLiveTag`/`kTombstoneTag`, RocksDB requires every `Put`/`Delete`/`Get`/`NewIterator` across `txn/` (`Txn`, `TxnIterator`, `TxnManager`, `MvccGc`) to immediately pass 8-byte timestamps and route secondary index keys to `cf_index`.

To avoid building throwaway UDT compatibility shims (violating guardrail **A-G2**), **Wave 1a** delivers four high-value, independently verifiable storage & data-representation upgrades while keeping the entire 856-test suite green on every commit:
1. **Tiered HTAP RocksDB Compression (`LZ4` + `Zstd`)**: Enable `rocksdb[lz4,zstd]` and `simdjson` in `vcpkg.json`; configure `cf_data` with L0/L1 `kLZ4Compression` (low OLTP flush/write CPU) and L2+/bottommost `kZSTD` (high analytical compression density), and `cf_meta` with `kLZ4Compression`.
2. **Self-Contained Binary `JSONB` Powered by `simdjson` On-Demand**: Replace the 1,984-line hand-written JSON lexer/parser/DOM hot path in `src/common/jsonb_utils.{hpp,cpp}` with `simdjson` On-Demand ingestion (`raw_json_token()` preserving PostgreSQL arbitrary-precision decimals like `1e500`) into an offset-indexed, PG-sorted binary format. Eliminate per-operator DOM allocation for all read-only JSONB operations (`->`, `->>`, `#>`, `#>>`, `?`, `?|`, `?&`, `@>`, `<@`, `jsonb_typeof`, `jsonb_array_length`, comparison, and MemComparable key encoding).
3. **`RowCodec v2` Schema-Version Evolution & `common/composite_codec.hpp`**: Extract `EncodeCompositeCell` / `DecodeCompositeCell` into `src/common/composite_codec.{hpp,cpp}` (decoupling `execution/` spill/tuple code from `storage/row_codec.hpp`), and activate `RowCodec`'s existing 2-byte `schema_version` header via an explicit `RowSchemaEvolution` descriptor so Wave 2's O(1) metadata-only `ALTER TABLE ADD/DROP COLUMN` can decode historical rows without table rewrites.
4. **`StorageAccess` Facade**: Introduce `src/storage/storage_access.hpp` (backed by `RocksEngine : public StorageAccess`) and migrate `execution/operators/{seq_scan,index_scan}.cpp` off direct `RocksEngine*` includes, eliminating `storage/rocks_engine.hpp` from all of `src/execution/`. *(Note: transitive `<rocksdb/iterator.h>` via `txn/txn_iterator.hpp` stays untouched in Wave 1a and will be hidden in Wave 1b when `TxnIterator` is rewritten for UDT.)*

### Explicit Non-Goals (Deferred to Wave 1b / Wave 1c)
- Switching `cf_data` / `cf_index` / `cf_meta` to RocksDB UDT (`BytewiseComparatorWithU64Ts`), creating `cf_index` and `cf_sys`, deleting `kLiveTag`/`kTombstoneTag` / `EncodeMvccKey` / `MvccCompactionFilter` / `max_subcompactions = 1`, and switching to native `DB::MultiGet` — all belong atomically in **Wave 1b** so zero temporary UDT shims are ever written.
- Persisting `TableSchemaVersion` history into `Catalog` / `ALTER TABLE` — belongs in **Wave 1c** (Protobuf catalog) and **Wave 2** (`src/ddl/`). Wave 1a provides and unit-tests the complete `RowCodec` evolution codec & descriptor API.

---

## 2. Approaches Considered

- **Approach A (Chosen — Zero-Shim Codec/Compression/JSONB/Facade Wave 1a + Atomic UDT Wave 1b)**:
  - Lands `zstd`/`simdjson`, tiered compression, binary `JSONB`, `RowCodec` schema-evolution decoding, `common/composite_codec.hpp`, and `StorageAccess` in Wave 1a with every commit green across all 856 tests.
  - Leaves the breaking 4-CF UDT + native `DB::MultiGet` + `Txn`/`TxnIterator`/`MvccGc` flip as a single atomic cut in Wave 1b with zero throwaway glue.
- **Approach B (Merge Wave 1a + 1b into One Mega-Wave)**:
  - Avoids shims, but combines ~40 files across JSONB binary codec, RocksDB UDT, transaction engine, SSI, and LockManager into one high-blast-radius changeset. Rejected by user in favor of Approach A's tighter verification loop.
- **Approach C (Enable UDT in Wave 1a with Temporary Glue for Legacy `Txn`, Delete in Wave 1b)**:
  - Violates guardrail **A-G2** (zero temporary compatibility shims) and wastes effort writing and deleting dead adapter code. Rejected.

---

## 3. Detailed Design by Track

### Track 1: Dependencies (`vcpkg.json` / `CMakeLists.txt`) & Tiered RocksDB Compression
1. **`vcpkg.json`**:
   - Replace `"rocksdb"` with:
     ```json
     {
       "name": "rocksdb",
       "features": ["lz4", "zstd"]
     }
     ```
   - Add `"simdjson"` to `"dependencies"`.
2. **`CMakeLists.txt`**:
   - Add `find_package(simdjson CONFIG REQUIRED)` and link `simdjson::simdjson` as `PRIVATE` on `rocksql_core` (so `<simdjson.h>` never leaks into public headers).
   - Add `src/common/composite_codec.cpp` and `src/storage/storage_access.cpp` to `rocksql_core`.
3. **Tiered Compression in `src/storage/rocks_engine.cpp`**:
   - Guard compression selection defensively with `rocksdb::LZ4_Supported()` / `rocksdb::ZSTD_Supported()` assertions (both guaranteed true under `rocksdb[lz4,zstd]`).
   - Configure `cf_data_options`:
     - `cf_data_options.compression = rocksdb::kLZ4Compression;`
     - `cf_data_options.compression_per_level = {rocksdb::kLZ4Compression, rocksdb::kLZ4Compression, rocksdb::kZSTD, rocksdb::kZSTD, rocksdb::kZSTD, rocksdb::kZSTD, rocksdb::kZSTD};` (L0/L1 `LZ4` for lowest OLTP flush/write latency; L2+ `Zstd` for analytical storage density).
     - `cf_data_options.bottommost_compression = rocksdb::kZSTD;`
   - Configure `cf_default_options` and `cf_meta` options:
     - `compression = rocksdb::kLZ4Compression;`
   - Expose `RocksEngine::VerifyCompressionConfig()` or inspect `db_->GetOptions(cf_data_)` in unit tests to verify L0/L1=`kLZ4Compression`, L2+=`kZSTD`, bottommost=`kZSTD`.

### Track 2: Self-Contained Binary `JSONB` Powered by `simdjson` On-Demand
1. **Single Canonical Internal Representation (Zero Dual-Format Sniffing — A-G2)**:
   - Every `TypeId::JSONB` payload stored inside `Value`, `Vector`, `RowCodec`, and `TupleDataCollection` is **always** RockSQL Binary JSONB.
   - `Value::ParseFromText(TypeId::JSONB, text)` calls `jsonb::ParseTextToBinary(text)`.
   - `Value::FormatToText()` and `pg_wire.cpp` (`AppendDataChunkRows`) call `jsonb::FormatBinaryToText(bytes)`.
   - Existing unit tests that directly call `Value::MakeJsonb("...")` with raw JSON text are updated to construct binary JSONB via `jsonb::ParseTextToBinary(...).value()` (or `Value::ParseFromText(TypeId::JSONB, ...)`) and assert formatted text via `FormatToText()` / `FormatBinaryToText(...)`.

2. **Binary `JSONB` Wire/Storage Byte Layout (Self-Contained, Position-Independent)**:
   Every root value AND every nested array element / object value slice is a standalone binary JSONB buffer beginning with a 1-byte `BinaryTag`:
   - `0x01` (`kNull`): `[0x01]` (1 byte).
   - `0x02` (`kBoolFalse`): `[0x02]` (1 byte).
   - `0x03` (`kBoolTrue`): `[0x03]` (1 byte).
   - `0x04` (`kString`): `[0x04][len: u32 LE][utf8_bytes: len]` (no NUL terminator; `\0` forbidden by `22P05`).
   - `0x05` (`kNumber`):
     - `[0x05][flags: u8][exp10: i32 LE][sig_len: u32 LE][sig_digits: sig_len]` + optional `[raw_len: u32 LE][raw_text: raw_len]`.
     - `flags` bit 0 (`0x01`): `neg` (`1` iff strictly negative; `-0.0` normalized to `neg=0, exp10=0, sig_len=0, raw="0"`).
     - `flags` bit 1 (`0x02`): `kRawMatchesSig` (`1` iff `raw_text` equals `sig_digits` verbatim — e.g. positive integers `"42"` — omitting `raw_len` + `raw_text` completely; `0` otherwise, e.g. `"0"`, `"-42"`, `"1.0"`, `"1e500"`).
     - Pre-normalized `(neg, exp10, sig_digits)` makes `CompareBinary` and `EncodeJsonbAsc` O(1) zero-parsing while `raw_text` preserves exact PostgreSQL `jsonb_out` display form (`1.0` stays `1.0`).
   - `0x06` (`kArray`):
     - `[0x06][count: u32 LE][end_offsets: count * u32 LE][elem_0_bytes][elem_1_bytes]...`
     - `end_offsets[i]` is the cumulative end byte offset of element `i` relative to `payload_start = header_size`.
     - Element `i` is extracted in **O(1)** with zero allocation as `payload.substr(start_i, end_i - start_i)`.
   - `0x07` (`kObject`):
     - `[0x07][count: u32 LE][key_end_offsets: count * u32 LE][val_end_offsets: count * u32 LE][key_0 ... key_{n-1}][val_0 ... val_{n-1}]`
     - Entries are **deduplicated (last key wins)** and **sorted strictly in PostgreSQL `(key.size(), memcmp(key))` order**.
     - `key_end_offsets[i]` is cumulative end offset relative to `keys_start`; `val_end_offsets[i]` is cumulative end offset relative to `vals_start = keys_start + total_key_bytes`.
     - Field lookup `BinaryGetField(obj, key)` runs **O(log N) binary search** directly over `(key_end_offsets, keys_start)` with **zero heap allocation**, returning the exact self-contained binary sub-slice `val_slice` in O(1)!

3. **`simdjson` On-Demand Ingestion (`ParseTextToBinary`)**:
   - Uses a `thread_local` reusable `simdjson::ondemand::parser` + padded scratch buffer (`len + simdjson::SIMDJSON_PADDING`, reusing capacity across calls) so high-throughput OLTP/OLAP ingestion incurs zero per-row parser construction overhead.
   - **Strict PostgreSQL Parity Rules**:
     - Rejects invalid UTF-8 / malformed JSON / trailing garbage (`doc.at_end()` check) with `SqlState::INVALID_TEXT_REPRESENTATION` (`22P02`).
     - Rejects `\u0000` (escaped or raw NUL byte in any string value or object key) with `SqlState::UNTRANSLATABLE_CHARACTER` (`22P05`).
     - Enforces `kMaxNestingDepth = 256` explicitly during recursive On-Demand traversal, returning `SqlState::PROGRAM_LIMIT_EXCEEDED` (`54000`).
     - Reads numbers via `raw_json_token()` (never `get_double()`/`get_int64()`) and feeds the exact decimal token into `ParseJsonbNumber()` so `1e500`, `-1e500`, `1.00`, and `-0.0` preserve exact arbitrary-precision PostgreSQL semantics.
     - Note on `simdjson` top-level scalar documents: `ondemand::document::type()` distinguishes `{object, array, string, number, boolean, null}` directly; for top-level strings/numbers/booleans/nulls, `simdjson` validates the entire document and `at_end()` catches any trailing bytes.
     - Deduplicates object keys keeping the **last** occurrence and sorts by `PgJsonbKeyLess` before writing the `kObject` header + keys + values.

4. **Zero-DOM Read-Only Operations Directly on Binary `JSONB` Slices**:
   - `BinaryTypeOf(std::string_view bin) -> std::string_view`: O(1) 1-byte tag switch (`"null"`, `"boolean"`, `"string"`, `"number"`, `"array"`, `"object"`).
   - `BinaryArrayLength(std::string_view bin) -> Result<int32_t>`: O(1) header check (returns `22023` if not array).
   - `BinaryGetField(std::string_view bin, std::string_view key) -> std::optional<std::string_view>`: O(log N) binary search, returns sub-slice directly.
   - `BinaryGetIndex(std::string_view bin, int64_t idx) -> std::optional<std::string_view>`: O(1) offset jump (supports negative indices from end).
   - `BinaryExtractPath(std::string_view bin, std::span<const std::string> path) -> std::optional<std::string_view>`: zero-allocation chained `BinaryGetField` / `BinaryGetIndex`.
   - `BinaryToText(std::string_view bin) -> std::optional<std::string>`: `std::nullopt` for `kNull`, raw unquoted UTF-8 for `kString`, `FormatBinaryToText(bin)` otherwise.
   - `BinaryExists(std::string_view bin, std::string_view key) -> bool`: O(log N) on object, linear string-tag scan on top-level array, O(1) compare on top-level string.
   - `BinaryContains(std::string_view lhs, std::string_view rhs) -> bool`: recursive zero-DOM PostgreSQL `@>` containment directly on binary slices.
   - `CompareBinary(std::string_view a, std::string_view b) -> int`: exact PostgreSQL `compareJsonbContainers` ordering (`NULL < STRING < NUMBER < BOOL < ARRAY < OBJECT`, length-first arrays, pair-count-first objects) directly on binary slices without DOM allocation.
   - `FormatBinaryToText(std::string_view bin) -> std::string` & `FormatBinaryPretty(std::string_view bin) -> std::string`: direct binary -> PG canonical/pretty text formatter.
   - `BinaryReadScalarBool` / `BinaryReadScalarNumberRaw`: direct scalar extraction for `Value::CastTo` (`jsonb::boolean`, `jsonb::int4/int8/float8/numeric`) without DOM parsing.
   - `EncodeJsonbAsc(std::string_view binary_jsonb, std::string* out)` & `DecodeJsonbAsc(std::string_view* cursor) -> Result<std::string>`: encode directly from Binary JSONB to MemComparable ascending bytes, and decode directly back to Binary JSONB (so `KeyCodec` and `TupleDataCollection` never convert through JSON text!).
   - Mutating operations (`JsonbConcat`, `JsonbDeleteKey`, `JsonbDeleteIndex`, `JsonbDeletePath`, `JsonbSet`, `JsonbStripNulls`, `ValueToJsonbNode`) decode via `DecodeBinaryToNode(bin)` and re-encode via `EncodeNodeToBinary(node)`, keeping mutation logic concise, maintainable, and bug-free.

5. **Update All Call Sites**:
   - `src/common/value.cpp`, `src/server/wire/pg_wire.cpp`, `src/storage/key_codec.cpp`, `src/execution/expression_executor.cpp`, `src/execution/tuple_data_collection.cpp`, `src/execution/tuple_utils.cpp`, `src/function/jsonb_functions.cpp`, `src/function/aggregate_functions.cpp`, `src/optimizer/constant_folding.cpp`.
   - Remove the old `CompareJsonbText` / `CanonicalizeJsonb` text-only functions (no dead legacy paths — A-G2) or keep `ParseJsonb` / `SerializeJsonb` strictly for unit tests / `JsonbNode` helpers if needed (prefer clean minimal public API in `jsonb_utils.hpp`).

### Track 3: `RowCodec v2` Schema-Version Evolution & `common/composite_codec.hpp`
1. **Extract `src/common/composite_codec.{hpp,cpp}`**:
   - Move `EncodeCompositeCell(const Value& val, std::string* out)` and `DecodeCompositeCell(LogicalType type, std::string_view cell)` out of `storage/row_codec.{hpp,cpp}` into `namespace rocksql::composite_codec` (or `namespace rocksql`) in `src/common/composite_codec.{hpp,cpp}`.
   - Update `storage/row_codec.cpp`, `execution/tuple_data_collection.cpp`, `execution/tuple_utils.cpp`, and `execution/operators/*` to include `common/composite_codec.hpp` directly instead of `storage/row_codec.hpp` when only composite cell framing is needed.
   - Use `common/binary_codec.hpp` helpers inside `row_codec.cpp` and `composite_codec.cpp`, deleting duplicate local `ReadUint*LE`/`AppendUint*LE` boilerplate.

2. **Activate `RowCodec` `schema_version` Evolution Decoding**:
   - Note on header layout in Wave 1a: keep `[kLiveTag: 1B][schema_version: u16 LE][col_count: u16 LE][null_bitmap][col_offsets][payloads]` during Wave 1a so existing MVCC `Txn`/`TxnIterator`/`MvccGc` remain untouched and green; isolate `kRowHeaderFixedBytes` so Wave 1b drops `kLiveTag` cleanly in one place when switching to UDT native tombstones.
   - Add `RowCodec::ReadSchemaVersion(std::string_view raw_val) -> Result<uint16_t>`.
   - Define lightweight evolution structs in `src/storage/row_codec.hpp`:
     ```cpp
     struct EvolvedColumnBinding {
       static constexpr uint32_t kAbsentSlot = UINT32_MAX;

       // Physical slot index in the historical row version, or `kAbsentSlot`
       // if this column was added AFTER that row's `schema_version`.
       uint32_t physical_slot = kAbsentSlot;

       // Target logical type of the current table column.
       LogicalType type;

       // Pre-evaluated default `Value` used when `physical_slot == kAbsentSlot`
       // (e.g. `ALTER TABLE ADD COLUMN c INT DEFAULT 42`, or `Value::Null(type)`).
       Value default_value;
     };

     struct RowVersionLayout {
       uint16_t schema_version = 0;
       uint16_t physical_col_count = 0;
       // Indexed by CURRENT logical column index (`0 .. current_col_count - 1`).
       std::vector<EvolvedColumnBinding> logical_to_physical;
     };
     ```
   - Add `RowCodec::DecodeRowWithEvolution(raw_val, current_schema_version, current_schema, version_lookup_fn, projected_col_indices)` and `RowCodec::ForEachProjectedCellWithEvolution(...)`:
     - **Zero-cost fast path**: When `row_ver == current_schema_version`, delegates directly to the existing `ForEachProjectedCell` / `DecodeRow` path with zero map lookup or extra branches per column.
     - **Historical version path** (`row_ver != current_schema_version`): Invokes `const RowVersionLayout* layout = version_lookup_fn(row_ver)` (returning `INTERNAL_ERROR` if unknown version or `physical_col_count != row_col_count`). For each projected current column `col_idx`:
       - If `binding.physical_slot == kAbsentSlot`, emits `binding.default_value` (or `on_default_value(out_c, binding.default_value)` in the zero-allocation visitor!).
       - Otherwise reads the historical physical slot `binding.physical_slot` from the row's null bitmap and `col_offsets` (naturally skipping any columns dropped in later schema versions!).
   - Provide comprehensive unit tests verifying `ADD COLUMN` (with NULL and non-NULL defaults), `DROP COLUMN` (middle & trailing columns), chained `v0 -> v1 -> v2 -> v3` multi-version evolution, projection pruning across mixed versions, and corrupt/unknown version diagnostics.

### Track 4: `StorageAccess` Facade & Decoupling `execution/` from `RocksEngine`
1. **Create `src/storage/storage_access.{hpp,cpp}`** (zero `<rocksdb/...>` includes in `storage_access.hpp`!):
   ```cpp
   enum class StorageFormat : uint8_t {
     ROW_ROCKSDB = 0,
     // Reserved for future HTAP columnar/PAX storage engines.
   };

   class StorageAccess {
    public:
     virtual ~StorageAccess() = default;

     [[nodiscard]] virtual StorageFormat format() const noexcept = 0;
     [[nodiscard]] virtual const std::string& data_dir() const noexcept = 0;

     // Collects up to `max_splits - 1` sorted interior logical split keys
     // across SSTs for parallel table/index morsel scanning.
     [[nodiscard]] virtual std::vector<std::string> CollectTableSplitKeys(
         uint32_t table_id, size_t max_splits) const = 0;
     [[nodiscard]] virtual std::vector<std::string> CollectRangeSplitKeys(
         std::string_view start_key, std::string_view end_key,
         size_t max_splits) const = 0;

     virtual void NotifyDataRangeDeleted() noexcept = 0;
   };
   ```
   - `RocksEngine` implements `StorageAccess` directly (zero extra heap indirection or wrapper lifetime management! `RocksEngine : public StorageAccess`), so `Database` and `Transaction` expose `StorageAccess* storage_access() const noexcept` without forcing callers to include `storage/rocks_engine.hpp` or `<rocksdb/...>`.
2. **Migrate `src/execution/operators/{seq_scan,index_scan}.cpp`**:
   - Replace `#include "storage/rocks_engine.hpp"` with `#include "storage/storage_access.hpp"`.
   - Call `txn_->storage_access()->CollectTableSplitKeys(...)` and `txn_->storage_access()->CollectRangeSplitKeys(...)`.
3. **Tighten `scripts/check_layer_deps.py`**:
   - Add an explicit compile-firewall invariant asserting **zero `storage/rocks_engine.hpp` includes anywhere under `src/execution/`** and **zero direct `<rocksdb/...>` includes under `src/execution/operators/`** *(leaving transitive `<rocksdb/iterator.h>` via `txn/txn_iterator.hpp` to be retired during Wave 1b's UDT `TxnIterator` rewrite)*.

---

## 4. What Is Left to the Builder

- Exact helper decomposition inside `src/common/jsonb_utils.cpp` (e.g. splitting binary read/compare helpers vs `simdjson` ingestion vs mutation helpers into cleanly sectioned blocks or internal helpers).
- Exact unit test organization in `tests/unit/storage_codec_test.cpp` and `tests/unit/extended_types_functions_test.cpp` (plus a dedicated `tests/unit/jsonb_binary_test.cpp` if clearer).

---

## 5. Verification Criteria

- `cmake --preset default && cmake --build --preset default`: `0` warnings under `-Wall -Wextra -Wpedantic`.
- `python3 scripts/check_layer_deps.py`: PASS, including the new invariant confirming zero `storage/rocks_engine.hpp` includes under `src/execution/` and zero direct `<rocksdb/...>` includes under `src/execution/operators/`.
- RocksDB tiered compression unit test verifies `cf_data` L0/L1=`kLZ4Compression`, L2+=`kZSTD`, `bottommost_compression = kZSTD`, and `cf_meta`=`kLZ4Compression`, plus round-trip write/flush/compaction/read parity.
- Binary `JSONB` unit tests verify: `simdjson` ingestion (`\u0000` -> `22P05`, depth > 256 -> `54000`, `1e500`/`-1e500`/`1.00`/`-0.0`, surrogate pairs, PG `(len, lex)` key ordering & last-key dedup), zero-DOM read/compare/contains/exists/extract/KeyCodec round-trips, and full SQL/SLT/E2E parity.
- `RowCodec` schema evolution unit tests verify multi-version `ADD COLUMN` (with defaults) + `DROP COLUMN` decoding on both `DecodeRowWithEvolution` and `ForEachProjectedCellWithEvolution`.
- Full default suite (`855+` unit/integration/SLT + live wire `e2e_pytest`) 100% PASS.
- `asan-ubsan` preset clean on storage, JSONB, RowCodec, composite codec, and execution unit tests; `tsan` preset clean on concurrency + parallel scan (`StorageAccess`) unit tests.
