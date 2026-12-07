# Phase 7 Wave 4a Design Spec: `src/runtime/` Extraction, `TypeTraits`/`VisitType`, `value.cpp` Split, Unboxed `KeyCodec`, `src/function/` 3-Way Split & `Parser` Decoupling

- **Date**: 2026-12-07
- **Status**: Completed (`7953434`)
- **Parent Roadmap**: [2026-12-06-architecture-clean-slate-htap-roadmap.md](2026-12-06-architecture-clean-slate-htap-roadmap.md)
- **Targets**: `R1-upper` (first 4 upper acyclic static CMake libraries: `rocksql_runtime`, `rocksql_function`, `rocksql_parser` with `PRIVATE` `libpg-query`, `rocksql_binder`), `R7-ir` (decouple `Parser` from `FunctionRegistry`, decouple `Optimizer` constant folding from `Execution` via `ConstEvalFn`), `R14-expr/types` (`TypeTraits`/`VisitType<Fn>` collapsing `tuple_data_collection.cpp` + `vector.cpp` switches, deleting 5 duplicate `CopyVector*` helpers, unboxing `CopyChunkRowToChunk`, splitting `common/value.cpp`), `R15-array` (`pg_catalog` native `ARRAY<T>`), `R16-codecs` (unboxed `KeyCodec::KeyBuilder`, `ExtractEncodedPkFromIndexEntry`, `ForEachKeyCell`)
- **Predecessor**: [Wave 3c-2](2026-12-07-p7-w3c2-hash-join-agg-split-spill-stream-retirement-design.md) (`Completed`, `82b048e`)
- **Successor**: Wave 4b (`PhysicalExpr` cut at Planner/Physical boundary, zero `binder/` in `src/execution/`, full 12-library acyclic CMake DAG & 0-SCC enforcement) -> Wave 4c (Consolidation of 62 `phase*` test files into domain-named suites and per-subsystem unit test binaries)

---

## 1. Intent & Why Now

With Wave 3 complete, RockSQL's lower engine (`common -> storage -> txn -> catalog`) is strictly acyclic and enforced as 4 static CMake libraries, and the execution engine has been consolidated around a single `PipelineDriver`, unified `TempBlockManager` spill, and modular operator TUs.

However, the upper stack still sits inside one monolithic `rocksql_core` library with a **6-module strongly connected component (SCC)**:

```
binder <-> execution <-> function <-> optimizer <-> parser <-> planner
```

Reconnaissance revealed **why** this 6-module cycle persists and how cleanly Wave 4a can break **4 of the 6 modules** out of the SCC in one coherent foundation wave:

1. **Core vectorized data structures live inside `src/execution/`** (`validity_mask.hpp`, `vector.{hpp,cpp}`, `data_chunk.{hpp,cpp}`, `hash_table.hpp`, `tuple_data_collection.{hpp,cpp}`), forcing `ddl/`, `server/`, `optimizer/`, and `function/` to include `execution/` headers just to pass `Vector`/`DataChunk` values. Every one of these files depends **only on `common/`** once `CompareNonNullPgValues` moves out of `execution/tuple_utils.cpp` into `common/`.
2. **`src/function/` (17 files, 14,877 LOC) mixes three unrelated layers** in one directory: pure function metadata/contracts, semantic bind rules (`binder/` + `parser/`), and vectorized runtime/aggregate kernels (`execution/` + `catalog/` + `txn/`). Because `binder` itself has **zero** edges to `planner`, `optimizer`, or `execution`, it is pulled into the 6-module SCC *solely* through `binder -> function -> binder`.
3. **`src/parser/parse_expr.cpp` has only 2 lines coupling `parser` to `function`** (`#include "function/function_registry.hpp"` and `"function/window_function.hpp"` for `IsSupportedSqlFuncName`), while `parser` already emits a uniform `ast::FuncCallExpr` for scalars, aggregates, and window functions. Meanwhile, 7 files duplicate exhaustive 15-arm `switch (expr.kind)` AST walkers.
4. **`src/optimizer/` has only 2 files coupling `optimizer` to `execution`** (`constant_folding.cpp` and `selectivity_scalar.cpp` calling `ExpressionExecutor::Evaluate`). Replacing those 2 calls with an injected `ConstEvalFn` hook immediately frees `execution` from the SCC as well, collapsing the module-level SCC from **6 modules down to 2 (`optimizer <-> planner` only)**!
5. **Type-switch bloat & hot-path boxing**: `src/` contains 1,522 `case TypeId::` switches (350 in `tuple_data_collection.cpp`, 85 in `vector.cpp`), 5 duplicated 17-case `CopyVector*` helpers alongside `Vector::CopySlotFrom`, a 3,008-LOC `common/value.cpp` monolith, and boxed `std::vector<Value>` round-trips in `storage/key_codec` on every secondary-index lookup (`DecodeIndexEntry` -> `EncodeTableLogicalKey`).

---

## 2. Goals, Non-Goals & Hard Invariants

### Goals
1. **Extract `src/runtime/` as Acyclic Static Library `rocksql_runtime` (depends ONLY on `rocksql_common`)**:
   - Move `validity_mask.hpp`, `vector.{hpp,cpp}` (with `SelectionVector`), `data_chunk.{hpp,cpp}`, `hash_table.hpp`, `tuple_data_collection.{hpp,cpp}` (with `RowLayout`), and pure `DataChunk`/`Vector` helpers (`runtime/chunk_utils.{hpp,cpp}`) into `src/runtime/`.
   - Move `CompareNonNullPgValues` & `CompareSortValues` into `common/value_compare.{hpp,cpp}` (or `common/value.{hpp,cpp}`), deleting the 17-case duplicate `CompareNonNullSqlValues` in `optimizer/constant_folding.cpp`.
   - Introduce C++20 `src/runtime/type_traits.hpp` (`TypeTraits<TypeId>`, `VisitType<Fn>(TypeId)`, `VisitFixedType<Fn>(TypeId)`), collapse the bulk of `case TypeId::` switches in `runtime/tuple_data_collection.cpp` and `runtime/vector.cpp`, delete all 5 duplicated `CopyVector*` / `CopyVectorSpanRowToChunk` helpers across `execution/`, and unbox `CopyChunkRowToChunk` via `Vector::CopySlotFrom`.
   - Retire the temporary `src/execution/memory_manager.hpp` 4-line forwarding shim (switch remaining callers directly to `common/memory_manager.hpp`).
2. **Split `src/common/value.cpp` (3,008 LOC) & Add Unboxed `KeyCodec` Hot-Path Primitives**:
   - Split `src/common/value.cpp` behind strictly private `src/common/value_internal.hpp` into 4 domain TUs: `value.cpp`, `value_datetime.cpp`, `value_numeric_cast.cpp`, `value_composite.cpp`.
   - Extend `src/storage/key_codec.{hpp,cpp}` with unboxed `KeyBuilder`, `SkipKeyCell` + `ExtractEncodedPkFromIndexEntry` (zero-decode/zero-re-encode secondary-index -> table PK lookup), and `ForEachKeyCell` / `DecodeKeyCellUnboxed`, and wire the hottest callers (`index_scan.cpp`, `multi_index_scan.cpp`, `tuple_utils.cpp`, `subquery_executor.cpp`).
3. **3-Way Split of `src/function/` + `pg_catalog` Native `ARRAY<T>`**:
   - **`src/function/` (`rocksql_function`, depends ONLY on `rocksql_common`)**: pure metadata & descriptor contracts (`scalar_function.hpp`, `aggregate_function.hpp`, `table_function.hpp`, `window_function.hpp` minus dead `parser/ast_enums.hpp`, `function_registry.{hpp,cpp}`, `builtin_function_metadata.cpp`).
   - **`src/binder/functions/` (`rocksql_binder`)**: bind helpers (`function_bind_helpers.{hpp,cpp}`) + 9 `*_bind.cpp` files + explicit idempotent `binder::EnsureBuiltinFunctionBindersRegistered()`.
   - **`src/execution/functions/` (`rocksql_core` -> Wave 4b `rocksql_execution`)**: eval helpers (`function_eval_helpers.{hpp,cpp}`) + 9 `*_eval.cpp` / `*_kernels.cpp` files + explicit idempotent `execution::EnsureBuiltinFunctionKernelsRegistered()`.
   - Migrate true PG `{...}` array columns/functions (`current_schemas(bool)` -> `ARRAY<TEXT>`, `pg_constraint.conkey`/`confkey` -> `ARRAY<INT4>`, and any other `{...}` array columns in `live_tables.cpp` without breaking PG `int2vector`/`oidvector` space-separated columns like `pg_index.indkey`) to native `ARRAY<T>`, updating affected integration/E2E assertions and trimming obsolete legacy `TEXT`-array branches safely.
4. **Decouple `src/parser/` (`rocksql_parser`, `libpg-query` `PRIVATE`) & Introduce `ast::ExprVisitor`**:
   - Remove `#include "function/function_registry.hpp"`, `#include "function/window_function.hpp"`, and `IsSupportedSqlFuncName` from `src/parser/parse_expr.cpp`.
   - Add `bool is_internal_op = false;` to `ast::FuncCallExpr` (set `true` ONLY at parser-synthesized internal op sites and preserved in `CloneExpr`), and enforce `if (fn->is_internal && !fc.is_internal_op)` in `Binder::BindFuncCall` so user SQL cannot invoke internal `__*` functions.
   - Introduce `src/parser/ast_visitor.hpp` (`ForEachAstChildExpr`, `ForEachAstChildExprMut`, `VisitAstExpr`, `VisitAstExprMut`, `AnyAstExpr`, `TransformAstExpr`) and collapse duplicated 15-arm switches across `binder/`, `ddl/`, and `server/`.
5. **Decouple `optimizer -> execution` via `ConstEvalFn`, Enforce 4 New Static CMake Libraries & Firewall Rule `2u`**:
   - Inject `ConstEvalFn` into `optimizer/constant_folding.cpp` and `optimizer/selectivity_scalar.cpp`, removing all `#include "execution/..."` from `src/optimizer/`.
   - Extract 4 new acyclic CMake static libraries in `CMakeLists.txt`:
     - `rocksql_runtime` (`PUBLIC rocksql_common`)
     - `rocksql_function` (`PUBLIC rocksql_common`)
     - `rocksql_parser` (`PUBLIC rocksql_common`, `PRIVATE unofficial::libpg-query::libpg-query`)
     - `rocksql_binder` (`PUBLIC rocksql_catalog rocksql_parser rocksql_function`)
   - Add compile-firewall Rule **2u** in `scripts/check_layer_deps.py`:
     - Register `"runtime"` in `DOMAIN_MODULES` (zero includes outside `{common, runtime}`).
     - `src/function/`: zero transitive includes of `{parser, binder, planner, optimizer, execution, ddl, server, catalog, txn, storage}`.
     - `src/parser/`: zero transitive includes of `{function, binder, planner, optimizer, execution, ddl, server}` and zero `<pg_query.h>` outside `src/parser/`.
     - `src/binder/`: zero transitive includes of `{planner, optimizer, execution, ddl, server}`.
     - `src/optimizer/`: zero transitive includes of `execution/`.
     - `common/value_internal.hpp` strictly private to `src/common/value*.cpp`.
     - Zero remaining `execution/memory_manager.hpp` includes across `src/` & `tests/`.
     - Assert module-level SCC count `<= 1` and max SCC size `<= 2` (only `optimizer <-> planner` remains for Wave 4b/5).

### Non-Goals (Deferred to Wave 4b / 4c / 5)
- Do **not** cut `BoundExpr` -> `PhysicalExpr` or move `ExpressionExecutor` into `src/runtime/` (Wave 4b).
- Do **not** break the remaining 2-module `planner <-> optimizer` cycle or split `rocksql_planner`/`rocksql_optimizer`/`rocksql_execution`/`rocksql_ddl`/`rocksql_server` static libraries (Wave 4b).
- Do **not** reorganize the 62 `phase*` test files (Wave 4c).
- Do **not** alter SQL semantics, PG wire protocol behavior (except `current_schemas(bool)` & `pg_constraint.conkey`/`confkey` returning proper native PostgreSQL array OIDs `_text`/`_int4`), or on-disk RocksDB formats.

### Hard Invariants to Preserve Verbatim
- **Zero static-init-order fiasco & zero macOS `ld64` archive dead-stripping**: Function binder registration (`EnsureBuiltinFunctionBindersRegistered()`) and kernel registration (`EnsureBuiltinFunctionKernelsRegistered()`) MUST be invoked via explicit `std::call_once` entry points, NEVER via unreferenced file-scope static initializers in `.a` libraries.
- **Zero internal-function privilege escalation**: User SQL such as `SELECT __array_subscript(1)` MUST be rejected at Bind time with an error (`UNDEFINED_FUNCTION` / `FEATURE_NOT_SUPPORTED`) because `ast::FuncCallExpr::is_internal_op` defaults to `false` and is only set `true` by parser syntax-lowering sites.
- **Exact `KeyCodec` bit-for-bit byte parity**: Every unboxed `KeyBuilder` and `ExtractEncodedPkFromIndexEntry` output MUST produce byte-identical keys to existing `KeyCodec::Encode*` across `ASC`/`DESC`, `NULL`, `-0.0`/`NaN`, `NUMERIC`, `INTERVAL`, `UUID`, `TEXT`/`BYTEA` 8-byte chunking, `JSONB`, and composites.
- **Exact `TypeTraits` physical storage accuracy**: `TypeTraits<TypeId::BOOLEAN>` MUST distinguish `VectorStorageType = uint8_t` from `ValueType = bool`, and varlen types (`TEXT`/`BYTEA`/`JSONB`) MUST distinguish `VectorStorageType = std::string_view` from `ValueType = std::string`.
- **Zero compiler warnings & zero memory/sanitizer regressions**: `-Wall -Wextra -Wpedantic` clean across `default`, `asan-ubsan`, and `tsan`.

---

## 3. Architectural Trade-Offs (Approach A vs Approach B)

| Criterion | Approach A: Full Clean-Cut + 4 New Acyclic Static Libraries + `ConstEvalFn` (`SCC 6 -> 2`) *(Chosen)* | Approach B: Directory Split Inside `rocksql_core` Only (`SCC 6 -> 3`) |
|---|---|---|
| **CMake Library Boundaries** | Immediately enforces `rocksql_runtime`, `rocksql_function`, `rocksql_parser` (`libpg-query` `PRIVATE`), `rocksql_binder` at link time | Defers all CMake static-lib enforcement & `libpg-query` hiding to Wave 4b |
| **SCC Reduction** | Breaks **4** modules out (`parser`, `function`, `binder`, `execution`); SCC shrinks **6 -> 2** (`optimizer <-> planner` only) | Breaks 3 modules out; leaves `optimizer -> execution` cycle until Wave 4b |
| **`pg_catalog` Native `ARRAY<T>`** | Migrates `current_schemas` (`_text`) & `conkey`/`confkey` (`_int4`) in Wave 4a alongside function split | Defers native array cleanup to Wave 4b |
| **Wave 4b Risk Surface** | Wave 4b focuses strictly on `PhysicalExpr` cut + remaining 4 static libs (`planner`, `optimizer`, `execution`, `ddl`, `server`) | Wave 4b carries both `PhysicalExpr` AND 8 simultaneous static library extractions + registration rewrites |

**Decision**: User selected **Approach A**.

---

## 4. Detailed Technical Design

### 4.1 `src/common/value.cpp` Split & `CompareNonNullPgValues` Lowering

1. **Lower PG value comparison to `common/`**:
   - Create `src/common/value_compare.{hpp,cpp}` (or place declarations in `common/value.hpp` and definitions in `common/value.cpp`) exporting `CompareNonNullPgValues(const Value&, const Value&)` and `CompareSortValues(const Value&, const Value&, bool is_desc, bool nulls_first)`.
   - Re-export (or include) in `execution/tuple_utils.hpp` if needed for any remaining internal callers, and **delete** the 17-case duplicate `CompareNonNullSqlValues` in `src/optimizer/constant_folding.cpp:65-166`.
2. **Split `src/common/value.cpp` (3,008 LOC) into 4 Domain TUs + Private `common/value_internal.hpp`**:
   ```
   src/common/
     value.hpp              # Public API unchanged (+ CompareNonNullPgValues / CompareSortValues if co-located)
     value_internal.hpp     # Strictly private to src/common/value*.cpp (Rule 2u)
     value.cpp              # Value factories, ToPgText, ParseFromText, CastTo (~600 LOC)
     value_datetime.cpp     # datetime_utils::* + DATE/TIMESTAMP/TIMESTAMPTZ/INTERVAL format & parse (~950 LOC)
     value_numeric_cast.cpp # scalar_cast::* numeric/float/int/bool/uuid/bytea parse/format/rescale (~750 LOC)
     value_composite.cpp    # ARRAY/STRUCT PG text formatting & recursive parsing (~500 LOC)
   ```
   - `common/value_internal.hpp` declares internal helpers (`TrimAsciiWhitespace`, `FormatIsoDate`, `ParseIsoDateSlice`, `FormatLocalTimestamp`, `FormatPgInterval`, `ParseIntervalText`, `FormatPgUuid`, `ParseUuidText`, `FormatPgBytea`, `ParseByteaText`, `FormatArrayPgText`, `FormatStructPgText`, `ParseCompositeTextRec`, `ParseIntegerText`, `ParseFloat8Text`, `RoundNumericToIntegerMagnitude`) inside `namespace rocksql::value_detail`.

---

### 4.2 `src/runtime/` Extraction (`rocksql_runtime`) & `TypeTraits` / `VisitType<Fn>`

#### Module Layout
```
src/runtime/
  type_traits.hpp          # TypeTraits<TypeId>, VisitType<Fn>, VisitFixedType<Fn>
  validity_mask.hpp        # Moved from execution/validity_mask.hpp
  vector.hpp / vector.cpp  # Moved from execution/vector.{hpp,cpp} (+ SelectionVector, StringHeap, VectorBuffer)
  data_chunk.hpp / .cpp    # Moved from execution/data_chunk.{hpp,cpp}
  hash_table.hpp           # Moved from execution/hash_table.hpp (includes common/memory_manager.hpp)
  tuple_data_collection.hpp / .cpp # Moved from execution/tuple_data_collection.{hpp,cpp} (+ RowLayout)
  chunk_utils.hpp / .cpp   # Pure DataChunk/Vector helpers split out of execution/tuple_utils.{hpp,cpp}
```

#### Key Design Decisions
1. **Zero forwarding shims**: Update all `#include "execution/{validity_mask,vector,data_chunk,hash_table,tuple_data_collection}.hpp"` across `src/` and `tests/` directly to `"runtime/..."`, and remove the legacy `src/execution/memory_manager.hpp` shim (updating all includes to `"common/memory_manager.hpp"`).
2. **`execution/tuple_utils.{hpp,cpp}` clean split**:
   - Pure chunk/vector helpers (`ExtractChunkRow`, `WriteRowValuesToChunk`, `CopyChunkRowToChunk`, `NullPadChunkCols`, `DrainBufferedDataChunk`, `EstimateChunkMemoryBytes`, `EstimateChunkSlicePayloadBytes`, `EstimateValueMemoryBytes`, `EstimateRowsMemoryBytes`, `AppendChunkRows`) move to `runtime/chunk_utils.{hpp,cpp}`.
   - Storage/catalog/operator-coupled helpers (`AppendCanonicalKey`, `AppendCanonicalVectorKey`, `EncodeTupleKey`, `EncodeVectorTupleKey`, `DecodeLiveRowToChunk`, `DecodeLiveRowColumnsToChunk`, `EmitMaterializedRows`, `CollectProbeOperatorChunks`) stay in `execution/tuple_utils.{hpp,cpp}` (which includes `runtime/chunk_utils.hpp` and `common/value_compare.hpp`).
   - `server/session_extended.cpp` & `server/session_streaming.cpp` switch to `runtime/chunk_utils.hpp`; remove the dead `execution/tuple_utils.hpp` include from `server/session.cpp`.
3. **`src/runtime/type_traits.hpp` Design**:
   - `template <TypeId T> struct TypeTraits` defining:
     - `static constexpr TypeId kTypeId = T;`
     - `static constexpr bool kIsFixedWidth`, `kIsVarLenBytes`, `kIsComposite`, `kUsesCompactSlot`, `kIsSentinel`
     - `static constexpr size_t kRowSlotBytes` (`1` for `BOOLEAN`, `4` for `INT4`/`DATE`, `8` for `INT8`/`FLOAT8`/`TIMESTAMP`/`TIMESTAMPTZ`, `16` for `NUMERIC`/`INTERVAL`/`UUID`/`TEXT`/`BYTEA`/`JSONB`/`ARRAY`/`STRUCT`, `0` for `SQL_NULL`/`INVALID`)
     - `using VectorStorageType` (`uint8_t` for `BOOLEAN`, `std::string_view` for `TEXT`/`BYTEA`/`JSONB`, `ListEntry` for `ARRAY`, `std::monostate` for `STRUCT`/`SQL_NULL`/`INVALID`, exact C++ scalar otherwise)
     - `using ValueType` (`bool` for `BOOLEAN`, `std::string` for `TEXT`/`BYTEA`/`JSONB`, `Value::CompositeValues` for `ARRAY`/`STRUCT`, exact C++ scalar otherwise)
   - `VisitType(TypeId id, Fn&& fn)` invoking `fn(std::integral_constant<TypeId, T>{})` across all 17 `TypeId` enumerators (with zero `default:` so adding a future `TypeId` fails `-Wswitch` at compile time).
   - `VisitFixedType(TypeId id, Fn&& fn, Fallback&& fb)` for hot fixed-width loops (`BOOLEAN`, `INT4`, `INT8`, `FLOAT8`, `NUMERIC`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `INTERVAL`, `UUID`).
4. **Switch Collapse & `CopyVector*` Deletion**:
   - Refactor `runtime/tuple_data_collection.cpp` (350 `case TypeId::` switches -> target `< 60`) and `runtime/vector.cpp` (85 -> target `< 25`) using `VisitType` / `VisitFixedType` / `TypeTraits` templates (preserving identical `RowLayout` byte layout, alignment, `XXH3_64bits` canonical hashing, PG comparison semantics, and zero-copy `Vector::CopySlotFrom`).
   - Delete all 5 duplicated 17-case copy helpers:
     1. `CopyVectorElement` (`execution/expression_executor.cpp:1009-1065`) -> `dst->CopySlotFrom`
     2. `CopyAsOfVectorCell` (`execution/operators/asof_join.cpp:40-96`) -> `dst.CopySlotFrom`
     3. `CopyVectorCell` (`execution/operators/merge_join.cpp:48-104`) -> `dst.CopySlotFrom`
     4. `CopyVectorCell` (`execution/operators/range_join.cpp:80-137`) -> `dst.CopySlotFrom`
     5. `CopyVectorSpanRowToChunk` (`execution/operators/hash_join_internal.hpp:387-450`) -> loop calling `out.CopySlotFrom(dst_row, src, src_row)` (checking `src.type().id == TypeId::SQL_NULL || src.IsNull(src_row)` first!).
   - Unbox `CopyChunkRowToChunk` (`runtime/chunk_utils.cpp`) to use `dst_col.CopySlotFrom(dst_row, src_col, src_row)` instead of `GetValue`/`SetValue`.
   - Harden `Vector::CopySlotFrom` (`runtime/vector.cpp`): add debug assertions `assert(src.type().id == type_.id)` and `assert(type_.id != TypeId::NUMERIC || src.type().scale == type_.scale)` after `if (src.IsNull(src_idx))`, and write fixed-width slots directly into `buffer_->data` via `VisitFixedType` after a single `DetachForWrite()` (eliminating double `DetachForWrite()` overhead).

---

### 4.3 Unboxed `KeyCodec` Hot-Path Primitives (`src/storage/key_codec.{hpp,cpp}`)

Keep existing `Encode*`/`Decode*` `Value`-span APIs for DDL/tests/fallbacks, and add three zero-boxing hot-path primitives in `src/storage/key_codec.{hpp,cpp}`:

1. **`KeyCodec::KeyBuilder`**:
   - Wraps a caller-owned `std::string* out` scratch buffer (reusable across rows with zero heap allocations once warmed).
   - Prefix resets (matching exact `uint32_t` IDs in `key_codec.hpp` — `rocksql_storage` has zero `catalog/` includes): `ResetTablePrefix(uint32_t table_id)`, `ResetIndexPrefix(uint32_t table_id, uint32_t index_id)`, `ResetRaw()`.
   - Typed unboxed appenders (sharing the exact internal byte-flip/TiDB-chunk/IEEE-float helpers used by `EncodeValueAsc`/`EncodeValueDesc`):
     `AppendNull(bool is_desc = false)`, `AppendBool(bool, bool is_desc = false)`, `AppendInt4(int32_t, bool is_desc = false)`, `AppendInt8(int64_t, bool is_desc = false)`, `AppendFloat8(double, bool is_desc = false)`, `AppendNumeric(Int128, bool is_desc = false)`, `AppendDate(int32_t, bool is_desc = false)`, `AppendTimestamp(int64_t, bool is_desc = false)`, `AppendTimestampTz(int64_t, bool is_desc = false)`, `AppendInterval(PgInterval, bool is_desc = false)`, `AppendUuid(const PgUuid&, bool is_desc = false)`, `AppendBytes(std::string_view, bool is_desc = false)` (for `TEXT`/`BYTEA`), `AppendJsonb(std::string_view, bool is_desc = false)`, and `AppendValue(const Value&, bool is_desc = false)` (for `ARRAY`/`STRUCT` fallback).
   - Also `AppendRawBytes(std::string_view)` for splicing pre-encoded PK bytes directly onto a table key prefix.
2. **Zero-Decode Secondary Index -> Table PK Extraction**:
   - `Status KeyCodec::SkipKeyCell(const LogicalType& type, bool is_desc, std::string_view* cursor)`: advances `*cursor` past one encoded key cell without allocating strings or `Value`s.
   - `Status KeyCodec::ExtractEncodedPkFromIndexEntry(std::string_view logical_key, std::string_view encoded_val, bool is_unique, std::span<const LogicalType> idx_types, std::span<const bool> is_desc_flags, std::string* pk_bytes_out)` (and convenience `BuildTableLogicalKeyFromIndexEntry(uint32_t table_id, ...)`):
     - Exact binary layout (`key_codec.hpp:41-55`, `key_codec.cpp:830-978`): index prefix is `kIndexPrefixBytes == 9B` (`1B tag + 4B table_id BE + 4B index_id BE`).
     - If `is_unique`: validate `logical_key.size() >= kIndexPrefixBytes + 1` and read the 1-byte unique discriminator at offset `9`:
       - `0x01` (`kUniqueNonNullMarker`): `encoded_val` ALREADY holds the exact `ASC`-encoded `[pk_cols...]` bytes (RockSQL has no `INCLUDE` columns in `encoded_val`) -> copy `encoded_val` directly onto `[0x01][table_id BE][0x00]` with zero key decoding!
       - `0x00` (`kUniqueNullMarker`): header is `10B` (`kIndexPrefixBytes + 1`), validate `encoded_val.empty()`, skip `idx_types` starting at offset `10` via `SkipKeyCell`, and copy the remaining trailing `[pk_cols...]` byte slice directly onto `[0x01][table_id BE][0x00]`!
     - If `!is_unique`: skip `idx_types` starting at offset `9` via `SkipKeyCell` and copy the remaining trailing `[pk_cols...]` byte slice directly onto `[0x01][table_id BE][0x00]`.
   - Provide `template <std::same_as<std::vector<bool>> VecBool>` forwarding overloads on `ExtractEncodedPkFromIndexEntry`, `BuildTableLogicalKeyFromIndexEntry`, and `ForEachKeyCell` (matching `key_codec.hpp:166-254`) so `PhysicalIndexScan::idx_is_desc_` (`std::vector<bool>`) binds cleanly without conversion copies.
3. **`KeyCodec::ForEachKeyCell` / Unboxed Visitor Decoding**:
   - Decodes a sequence of encoded cells from `std::string_view* cursor` given `std::span<const LogicalType>` and `std::span<const bool> is_desc_flags` (plus `std::vector<bool>` overload), invoking a callback `visitor(size_t col_idx, bool is_null, const UnboxedKeyCell& cell)` where `UnboxedKeyCell` holds fixed-width scalars by value, `TEXT`/`BYTEA`/`JSONB` as `std::string_view` backed by a reusable caller `std::string* scratch`, and `ARRAY`/`STRUCT` via `Value`.
4. **Hot-Path Callers Wired in Wave 4a**:
   - `execution/operators/index_scan.cpp` (secondary index -> table PK lookup sites via `BuildTableLogicalKeyFromIndexEntry` + covering index scan decode into `DataChunk` without `std::vector<Value>`).
   - `execution/operators/multi_index_scan.cpp` (secondary index -> table PK lookup via `BuildTableLogicalKeyFromIndexEntry`).
   - `execution/tuple_utils.cpp` (`AppendCanonicalVectorKey` directly via `KeyBuilder` without `vec.GetValue(row_idx)`).
   - `execution/expr/subquery_executor.cpp` (L280 unboxed via `KeyBuilder`).
   - Unit tests in `tests/unit/storage_codec_test.cpp` and `tests/unit/index_codec_range_test.cpp` asserting bit-for-bit parity between `KeyBuilder`/`ExtractEncodedPkFromIndexEntry`/`ForEachKeyCell` and legacy `Encode*`/`Decode*` across all 15 non-sentinel types, `ASC`/`DESC`, `NULL`, `-0.0`/`NaN`, unique non-NULL / unique NULL-key / non-unique secondary indexes.

---

### 4.4 3-Way Split of `src/function/` & `pg_catalog` Native `ARRAY<T>`

#### Target Directory & Static Library Layout
```
src/function/                     # Static lib: rocksql_function (links ONLY rocksql_common)
  scalar_function.hpp             # Pure metadata + opaque callback typedefs (fwd-decls only)
  aggregate_function.hpp          # Pure metadata + opaque callback typedefs (fwd-decls only)
  table_function.hpp              # Pure metadata + opaque callback typedefs (fwd-decls only)
  window_function.hpp             # WindowFuncKind + pure helpers (DELETE dead parser/ast_enums.hpp!)
  function_registry.hpp / .cpp    # Metadata registry + Attach*Binder / Attach*Kernel APIs
  builtin_function_metadata.cpp   # Registers pure metadata for all builtin scalar/agg/table functions

src/binder/functions/             # Static lib: rocksql_binder (links catalog, parser, function)
  function_bind_helpers.hpp/.cpp  # MakeScalarFunc, BindTextArg, BindIntArg, BindUnaryTextFunc, etc.
  builtin_binders.hpp / .cpp      # EnsureBuiltinFunctionBindersRegistered() (std::call_once)
  math_bind.cpp
  string_bind.cpp
  datetime_bind.cpp
  jsonb_bind.cpp
  array_bind.cpp
  pg_catalog_bind.cpp
  sequence_bind.cpp
  aggregate_bind.cpp
  table_bind.cpp

src/execution/functions/          # Static lib: rocksql_core (Wave 4b -> rocksql_execution)
  function_eval_helpers.hpp/.cpp  # RunScalarRowLoop, EvalAlwaysNullRow, EvalConstMetadataRow
  builtin_kernels.hpp / .cpp      # EnsureBuiltinFunctionKernelsRegistered() (std::call_once)
  math_kernels.cpp
  string_kernels.cpp
  datetime_kernels.cpp
  jsonb_kernels.cpp
  array_kernels.cpp
  pg_catalog_kernels.cpp
  sequence_kernels.cpp
  aggregate_kernels.cpp
  table_kernels.cpp
```

#### Explicit, Dead-Strip-Proof & TSan-Safe Registration Contract
1. `FunctionRegistry::Instance()` (in `rocksql_function`) populates pure metadata for every builtin scalar, aggregate, and table function (`name`, `explain_name`, `volatility`, `is_internal`, `allow_star`, etc.) via `RegisterBuiltinFunctionMetadata(*reg)` using dedicated `TryRegister*Metadata` / `Register*Metadata` methods.
   - **Strict validation preserved**: existing `TryRegisterScalar` / `TryRegisterAggregate` / `TryRegisterTable` retain their strict full-descriptor validation (`bind != nullptr`, `eval != nullptr`, `state_size > 0`, etc.) asserted by `function_registry_test.cpp` and `agg_table_registry_test.cpp`.
   - Callers that only need metadata (e.g. `server/session.cpp` `IsLockFreeExpr` checking `fn->volatility`, `optimizer/` checking `LookupAggregate("any_value")` metadata) work immediately with zero dependency on `binder` or `execution`.
2. **TSan-safe split attachment**:
   - `Attach*Binder` mutates **strictly** `.bind` (guarded by `binder_once_flag`, stored via an internal mutex or `std::atomic` binder slot / immutable sub-table so concurrent `EnsureBuiltinFunctionBindersRegistered()` and `Lookup*()` calls NEVER race under TSan!).
   - `Attach*Kernel` mutates **strictly** kernel fields (`.eval` for scalars; `.state_size`/`.state_align`/`.init`/`.update`/`.update_batch`/`.combine`/`.combine_batch`/`.serialize`/`.deserialize`/`.finalize`/`.destroy`/`.dynamic_bytes` for aggregates; `.init`/`.scan` for table functions — note `TableFunction` has only `.init` and `.scan`, no `.close`), guarded by `kernel_once_flag` and synchronized via `acquire`/`release` (or an internal `std::mutex` taken only during the one-time `Attach*` phase paired with `std::call_once` barrier before any reader inspects `.bind` or kernel fields). Specifically, `FunctionRegistry` exposes `EnsureBindersRegistered()` / `EnsureKernelsRegistered()` or callers call `binder::EnsureBuiltinFunctionBindersRegistered()` / `execution::EnsureBuiltinFunctionKernelsRegistered()` which guard attachment under `std::call_once`; because `RegisterBuiltinFunctionMetadata` creates all map nodes before `Instance()` returns, the underlying `std::unordered_map` structure is 100% immutable after first construction, and storing `bind` / kernel-block pointers atomically (`std::atomic` with `acquire`/`release` or separate binder/kernel side-tables) guarantees **zero TSan races** even if a thread inspects a descriptor while another thread attaches the orthogonal half!
3. **Exact entry-point wiring**:
   - `binder::EnsureBuiltinFunctionBindersRegistered()` (in `rocksql_binder`): called automatically at all 6 public `Binder` static entry points (`Binder::Bind`, `Binder::BindWithParams`, `Binder::BindColumnDefaultExpr`, `Binder::BindTableCheckExpr`, `Binder::BindAlterColumnUsingExpr`, `Binder::BindFkCascadeExprs`).
   - `execution::EnsureBuiltinFunctionKernelsRegistered()` (in `rocksql_core`): called automatically in `Database::Open`, `ExpressionExecutor` constructors/eval entry, `HashAggSink`, `StreamAgg`, `TableFuncScan`, and `PhysicalWindowOperator` (and also registers `DefaultConstEvalFn` for `optimizer/constant_folding.cpp`).
   - **Unit test environment**: register a lightweight global GTest `::testing::Environment` in `rocksql_unit_tests` (in addition to explicit calls in standalone tests that inspect `FunctionRegistry::Instance()` directly: `function_registry_test.cpp`, `agg_table_registry_test.cpp`, `phase4_4a_physical_opt_test.cpp`, `phase5_3b_agg_radix_sort_test.cpp`, `phase5_4a_native_parallel_test.cpp`, `phase5_4b_test.cpp`, `phase5_5a_test.cpp`, `session_activity_test.cpp`) so isolated `ctest -R <SingleTest>` runs always have binders, kernels, and `DefaultConstEvalFn` initialized cleanly.

#### `pg_catalog` Native `ARRAY<T>` Migration (Scoped Safely)
1. **`current_schemas(bool)`** (`src/binder/functions/pg_catalog_bind.cpp` & `src/execution/functions/pg_catalog_kernels.cpp`):
   - Return type switches from `LogicalType{TypeId::TEXT}` -> `LogicalType::Array(LogicalType{TypeId::TEXT})` (PG OID `1009`, `_text` — already mapped in `common/type.cpp:153`).
   - Kernel emits native `Value::MakeArray(...)` instead of hand-formatting `{...}` via `FormatPgArrayElement`. (Confirmed `ANY(current_schemas(false))` works natively on `ARRAY<TEXT>`.)
   - Update `tests/integration/pg_catalog_test.cpp:829-836, 853-860, 875-878` (check `.GetArray()` / `.ToPgText()`) and `tests/e2e/test_pg_ecosystem.py:1120, 1133` (psycopg3 decodes OID `1009` into Python `list[str]`: `['pg_catalog', 'public']` / `['app', 'public']`).
2. **`pg_constraint.conkey` & `pg_constraint.confkey`** (`src/catalog/pg_catalog/live_tables.cpp:1027-1216`):
   - Switch column types from `TEXT` -> `LogicalType::Array(LogicalType{TypeId::INT4})` (PG OID `1007`, `_int4` — already mapped in `common/type.cpp:151`), emit native `Value::MakeArray(...)`, and delete the now-dead `FormatConKeyArray` helper (`live_tables.cpp:1031`).
   - Update `tests/integration/pg_catalog_test.cpp:721-722, 732-733, 741-742` accordingly.
3. **Explicitly Preserved `TEXT` Compatibility**:
   - Keep `pg_index.indkey`, `indcollation`, `indclass`, `indoption`, `pg_statistic_ext.stxkeys`, `pg_statistic_ext.stxkind`, and `pg_stats_ext.*` as `TEXT` (explicitly asserted by `pg_catalog_test.cpp`, `pg_catalog.test`, `test_extended_stats.py`, and `phase4_3a_*`).
   - Keep `text_utils::FormatPgArrayElement` (unit-tested in `tests/unit/common_test.cpp:288-304`) and the 4 `ParsePgArrayText` text-literal array fallbacks in `array_kernels.cpp` + JSONB path fallbacks (explicitly tested in `tests/sqllogictest/suites/pg_catalog.test:231-237, 375, 386-421`).

---

### 4.5 `src/parser/` Decoupling (`rocksql_parser`) & `ast::ExprVisitor`

1. **Remove `FunctionRegistry` from `src/parser/`**:
   - Delete `#include "function/function_registry.hpp"`, `#include "function/window_function.hpp"`, and `IsSupportedSqlFuncName` from `src/parser/parse_expr.cpp`.
   - Add `bool is_internal_op = false;` to `ast::FuncCallExpr` (`src/parser/ast.hpp`).
   - Set `is_internal_op = true` ONLY at parser-synthesized internal expression lowering sites (`parse_expr.cpp:540, 1421, 1437, 1490, 1506, 1519, 1531`) and copy it in `CloneExpr` (`parse_expr.cpp:2016`).
   - In `Binder::BindFuncCall` (`src/binder/bind_functions.cpp:698-706`), immediately check:
     ```cpp
     if (fn->is_internal && !fc.is_internal_op) {
       return Status::Error(
           SqlState::UNDEFINED_FUNCTION,
           fmt::format("function {} does not exist", fc.func_name));
     }
     ```
   - **CRITICAL — Guard all pre-`BindFuncCall` internal-op interceptions**: require `fc.is_internal_op &&` at every syntactic internal-function interception site in `src/binder/bind_expr.cpp` (`L908` `AsSyntacticRowExpr` `__row_expr`, `L1014` `__array_subscript`, `L1397-1402` `__make_array`/`__row_expr`/`__make_struct`, `L1595` `__row_expr`, `L2206` `__struct_star`) AND `src/parser/ast_format.cpp:491-572`, so user-written SQL like `SELECT __struct_star(s)` or `SELECT __row_expr(1, 2) = __row_expr(1, 2)` can NEVER bypass the internal-op guard!
   - Update the 2 unit tests that previously asserted parse-time rejection (`tests/unit/function_registry_test.cpp:272-335` and `tests/unit/expressions_test.cpp:163`) to assert that `Parser::Parse` succeeds cleanly and `Binder` rejects unknown / user-written internal functions (including `__struct_star` and `__row_expr`)!
2. **Introduce `src/parser/ast_visitor.hpp`**:
   - Define `enum class AstVisitControl : uint8_t { CONTINUE, SKIP_CHILDREN, STOP };` inside `namespace rocksql::ast` (zero `binder/` dependency).
   - Provide exhaustive 15-arm `ForEachAstChildExpr(const ast::Expr&, Fn&&)` and `ForEachAstChildExprMut(ast::Expr&, Fn&&)` (NO `default:` so `-Wswitch` guards future AST node additions), visiting all child `ast::Expr`s including `FuncCallExpr::{args, agg_filter, over->{partition_by, order_by, frame->{start.offset, end.offset}}}`, `CaseExpr::{arg, whens, else_expr}`, and `SubqueryExpr::test_expr` (stopping at `SubqueryExpr::subquery` so scope-aware callers explicitly handle CTE/subquery scope via `SKIP_CHILDREN` or custom hooks).
   - Provide `VisitAstExpr`, `VisitAstExprMut`, `AnyAstExpr`, and bottom-up `TransformAstExpr`.
   - Collapse the 7 duplicated 15-arm switches across `binder/bind_ddl.cpp`, `binder/bind_select.cpp`, `ddl/alter_table_executor.cpp` (x3), `server/mdl_extractor.cpp`, and `server/session.cpp`.

---

### 4.6 `ConstEvalFn` Decoupling (`optimizer -> execution` = 0) & CMake / Firewall Rules

1. **Decouple `optimizer/constant_folding.cpp` & `optimizer/selectivity_scalar.cpp` from `execution/`**:
   - Define `using ConstEvalFn = Result<Value> (*)(const BoundExpr& expr, const std::vector<Value>* params, const TimeZoneSpec* tz);` in `src/optimizer/const_eval.hpp`, backed by a TSan-safe `std::atomic<ConstEvalFn>` (`acquire`/`release`) via `SetDefaultConstEvalFn(ConstEvalFn)` / `DefaultConstEvalFn()`, plus an optional per-`OptimizerContext` override (`const_eval_fn`).
   - `execution::EnsureBuiltinFunctionKernelsRegistered()` registers the `ExpressionExecutor`-backed `ConstEvalFn` once; the shared GTest `::testing::Environment` in `rocksql_unit_tests` calls `EnsureBuiltinFunctionKernelsRegistered()` so all 10 standalone planner/optimizer unit test files continue exercising full constant folding under isolated `ctest -R`.
   - `optimizer/constant_folding.cpp`: replace `ExpressionExecutor::Evaluate(...)` in `TryFoldViaExecutor` with `const_eval_fn(expr, nullptr, tz)` (gracefully declining to fold if `const_eval_fn == nullptr`).
   - `optimizer/selectivity_scalar.cpp`: `TryEvalSimpleConstOrParamExpr` (`L1026-1059`) only visits `CONSTANT`, `PARAM`, `CAST`, and `UNARY` (`+`/`-`/`NOT`) — replace `ExpressionExecutor::Evaluate` directly with a ~35-line pure recursive evaluator over `Value::CastTo` + unary scalar ops so selectivity estimation has **zero** dependency on `ExpressionExecutor` or `ConstEvalFn`!
   - Remove all `#include "execution/..."` from `src/optimizer/`.
2. **CMake Acyclic Static Library Expansion (`CMakeLists.txt`)**:
   ```
   rocksql_common
     ├── rocksql_runtime   (PUBLIC rocksql_common)
     ├── rocksql_function  (PUBLIC rocksql_common)
     ├── rocksql_parser    (PUBLIC rocksql_common; PRIVATE unofficial::libpg-query::libpg-query)
     └── rocksql_storage   (PUBLIC rocksql_common; PRIVATE RocksDB::rocksdb)
           └── rocksql_txn (PUBLIC rocksql_storage)
                 └── rocksql_catalog (PUBLIC rocksql_txn; PRIVATE protobuf)
                       └── rocksql_binder (PUBLIC rocksql_catalog rocksql_parser rocksql_function)
                             └── rocksql_core (PUBLIC rocksql_binder rocksql_runtime)
   ```
   - Notice `unofficial::libpg-query::libpg-query` is now strictly **`PRIVATE` to `rocksql_parser`** (no longer linked into `rocksql_core` or transitive dependents!).
   - Note: `src/parser/ast.hpp` includes 3 std-only header-only enum leaves (`catalog/ddl_types.hpp`, `txn/lock_mode.hpp`, `txn/txn_types.hpp`) which compile cleanly via `rocksql_common`'s `PUBLIC` `src/` include directory without creating any SCC or link-time dependency.
3. **Compile-Firewall Rule `2u` & Existing Allowlist Update (`scripts/check_layer_deps.py`)**:
   - Update Rule `2n` `tls_allowlist` (`check_layer_deps.py:514-515`): `"function/math_functions.cpp"` -> `"execution/functions/math_kernels.cpp"` and `"function/string_functions.cpp"` -> `"execution/functions/string_kernels.cpp"`.
   - Add `"runtime"` to `DOMAIN_MODULES`.
   - Enforce Rule **2u**:
     1. `src/runtime/`: zero transitive includes outside `{common, runtime}`.
     2. `src/function/`: zero transitive includes of `{parser, binder, planner, optimizer, execution, ddl, server, catalog, txn, storage}`.
     3. `src/parser/`: zero transitive includes of `{function, binder, planner, optimizer, execution, ddl, server}` (explicitly permitting the 3 std-only enum leaf headers in `catalog/ddl_types.hpp`, `txn/lock_mode.hpp`, `txn/txn_types.hpp`), and zero `<pg_query.h>` outside `src/parser/`.
     4. `src/binder/`: zero transitive includes of `{planner, optimizer, execution, ddl, server}`.
     5. `src/optimizer/`: zero transitive includes of `execution/`.
     6. `common/value_internal.hpp` strictly private to `src/common/value*.cpp`.
     7. Zero references to deleted shim `execution/memory_manager.hpp` across `src/` & `tests/`.
     8. Module-level SCC ceiling: `len(sccs) <= 1` and `max(len(c) for c in sccs) <= 2` (enforcing that `parser`, `function`, `binder`, and `execution` can NEVER regress back into the SCC!).

---

## 5. Verification Plan

1. **Compile-Firewall & Zero Warnings**:
   - `python3 scripts/check_layer_deps.py` passes with Rule **2u** and reports only the 2-module SCC `optimizer <-> planner` (`<= 2` modules).
   - Zero warnings under `-Wall -Wextra -Wpedantic` across `default`, `asan-ubsan`, and `tsan`.
2. **Targeted New & Updated Unit/Integration Tests**:
   - `runtime/type_traits.hpp`: `static_assert` coverage for all 17 `TypeId`s (`VectorStorageType` vs `ValueType`, `kRowSlotBytes`, `VisitType` exhaustiveness).
   - `storage/key_codec`: bit-for-bit parity tests for `KeyBuilder`, `ExtractEncodedPkFromIndexEntry` (unique, non-unique, NULL-key), and `ForEachKeyCell` across all 15 data types, `ASC`/`DESC`, `-0.0`/`NaN`, `NUMERIC`, `INTERVAL`, `UUID`, `TEXT`/`BYTEA`, `JSONB`, `ARRAY`/`STRUCT`.
   - `parser` + `binder`: verify `Parser::Parse` parses unknown & internal function calls cleanly without `FunctionRegistry`, and `Binder` rejects both unknown functions and user-written internal `__*` calls while allowing parser-synthesized internal ops (`a[1]`, `ANY`, `ROW(...)`, etc.).
   - `pg_catalog`: verify `current_schemas(bool)` returns native `ARRAY<TEXT>` (OID `1009`) and `pg_constraint.conkey`/`confkey` return native `ARRAY<INT4>` (OID `1007`) in both C++ integration tests and live `psycopg3` E2E tests.
   - `optimizer`: verify `constant_folding` and `selectivity_scalar` work cleanly through `ConstEvalFn` (and degrade safely when `ConstEvalFn == nullptr`).
3. **Full Fresh Regression & Sanitizer Gate**:
   - `ctest --preset default -LE e2e --output-on-failure -j4` (100% PASS).
   - `ctest --preset default -L e2e --output-on-failure` (100% PASS).
   - `ctest --preset asan-ubsan` across runtime, value, key_codec, parser, binder, function, optimizer, index_scan, hash_join, hash_agg, pg_catalog, and Phase 5/6 suites (0 errors, 0 leaks).
   - `ctest --preset tsan` across parallel execution, function registration concurrency (`std::call_once`), index scan, and HTAP suites (0 data races).

---

## 6. Verification Summary

All verification gates were executed strictly sequentially on final commit `7953434` (after addressing all 3 whole-branch adversarial review findings in `e1e4e38` and fixing 8 pre-existing unit-test `Session`/`Database` teardown order bugs in `7953434`):

| Gate | Command / Scope | Result |
| :--- | :--- | :--- |
| **Compile Firewall** | `python3 scripts/check_layer_deps.py` (Rules `2a`–`2u`, SCC ceiling `<= 2`) | **PASS** — 165 headers, 195 TUs; `<rocksdb/...>` `1.0%`; `txn/spill_store.hpp` `19.5%`; SCC reduced from 6 modules to 2 (`optimizer <-> planner` only) |
| **Default Build** | `cmake --build --preset default -j8` (`-Wall -Wextra -Wpedantic`) | **PASS** — **0 warnings** across all 9 static libraries (`rocksql_{common,runtime,function,parser,storage,txn,catalog,binder,core}`) & 4 executables |
| **Default Non-E2E** | `ctest --preset default -LE e2e --output-on-failure -j4` | **889/889 PASS** (599 unit + 270 integration + 20 sqllogictest, 62.27s) |
| **Live Wire E2E** | `ctest --preset default -L e2e --output-on-failure` | **1/1 PASS** (`e2e_pytest`, 20.32s — verified native `current_schemas` `TEXT[]` OID `1009` and `pg_constraint.{conkey,confkey}` `INT4[]` OID `1007` over `psycopg3` & `psql`) |
| **ASan + UBSan** | `cmake --build --preset asan-ubsan -j8` (0 warnings) + targeted `ctest` | **236/236 PASS** (0 errors, 0 leaks, 0 UB, 17.36s) |
| **TSan** | `cmake --build --preset tsan -j8` (0 warnings) + targeted `ctest` | **171/171 PASS** (0 data races across cold & hot concurrent `FunctionRegistry` split attachment, parallel scans/joins/aggs, and HTAP suites, 25.41s) |

### Commits Landed
- `e3780ca`: `refactor(common): split value.cpp into domain modules and lower PG value comparison`
- `d687782`: `refactor(runtime): extract rocksql_runtime library with TypeTraits, VisitType, and unified CopySlotFrom`
- `569c423`: `perf(storage): add unboxed KeyCodec builder/extractor and wire hot index scan paths`
- `fd3eada`: `refactor(parser): extract rocksql_parser, add ast_visitor, and move function validation to binder`
- `0a936e2`: `refactor(function): split function metadata, binders, and kernels with ConstEvalFn and native pg_catalog arrays`
- `38abb5c`: `chore(scripts): enforce runtime, function, parser, binder, and optimizer layer isolation`
- `e1e4e38`: `fix(optimizer): validate and rescale sample params in selectivity evaluator and harden split-bootstrap test`
- `7953434`: `fix(tests): reset Session before Database in expressions and optimizer unit tests`
