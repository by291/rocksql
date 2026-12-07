# Phase 7 Wave 4a Implementation Plan: `src/runtime/`, `value.cpp` Split, Unboxed `KeyCodec`, `src/function/` 3-Way Split & `Parser` Decoupling

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extract `rocksql_runtime`, `rocksql_function`, `rocksql_parser` (`libpg-query` `PRIVATE`), and `rocksql_binder` as acyclic static libraries, collapse the 6-module SCC down to 2 (`optimizer <-> planner`), modularize `common/value.cpp`, add `TypeTraits`/`VisitType` + unboxed `KeyCodec` + `ast::ExprVisitor`, migrate `current_schemas` & `pg_constraint.{conkey,confkey}` to native `ARRAY<T>`, and enforce compile-firewall Rule `2u`.

**Architecture:** Proceed strictly bottom-up in 6 independently testable, incrementally committed tasks: (1) `common/` value split & comparison lowering, (2) `rocksql_runtime` + `VisitType` + `CopyVector*` consolidation, (3) unboxed `KeyCodec` hot paths, (4) `rocksql_parser` + `ast_visitor.hpp` + `is_internal_op` binder guard, (5) `rocksql_function` + `rocksql_binder` + `execution/functions/` 3-way split + `pg_catalog` native arrays + `ConstEvalFn`, (6) firewall Rule `2u`, whole-branch review, full sanitizer gates, and doc sync.

**Tech Stack:** C++20 (`-Wall -Wextra -Wpedantic`), CMake static libraries + Ninja presets (`default`, `asan-ubsan`, `tsan`), GTest, pytest/psycopg3, Python 3 (`scripts/check_layer_deps.py`).

**Spec:** [docs/superpowers/specs/2026-12-07-p7-w4a-runtime-function-parser-split-design.md](../specs/2026-12-07-p7-w4a-runtime-function-parser-split-design.md)

## Global Constraints

- Zero compiler warnings under `-Wall -Wextra -Wpedantic` across `default`, `asan-ubsan`, and `tsan`.
- Logical blank lines separating distinct steps and detailed inline comments explaining ownership, lifetime, and concurrency invariants.
- Clean grouped commits per logical task; NEVER include `phasexxx` or wave-number labels in commit messages.
- Zero static-init-order fiasco or macOS `ld64` `.a` dead-stripping: all binder/kernel registrations use explicit `std::call_once` entry points + TSan-safe atomic attachment.
- `KeyCodec` uses `uint32_t table_id, uint32_t index_id`, `kIndexPrefixBytes == 9`, and unique byte-9 discriminator `0x01` (PK in `encoded_val`) / `0x00` (10B header + PK trailing in `logical_key`).
- Keep `pg_index.indkey` / `pg_statistic_ext` / `pg_stats_ext` as `TEXT`, keep `FormatPgArrayElement`, and keep the 4 `ParsePgArrayText` branches in `array_kernels.cpp` + JSONB path fallbacks.

## Review Focus

- **User-written internal function bypass**: SQL such as `SELECT __struct_star(s)`, `SELECT __row_expr(1, 2) = __row_expr(1, 2)`, `SELECT __array_subscript(a, 1)` MUST be rejected at bind time across all 6 interception sites (`bind_functions.cpp` + `bind_expr.cpp:908, 1014, 1397, 1595, 2206`), while parser-synthesized syntax (`(1,2) = (1,2)`, `a[1]`, `(s).*`) continues working.
- **Unique NULL-key secondary index extraction**: `KeyCodec::ExtractEncodedPkFromIndexEntry` MUST handle all 3 layouts (`is_unique && byte[9] == 0x01`, `is_unique && byte[9] == 0x00` with 10B header, and `!is_unique` with 9B header) plus `DESC` columns and `std::vector<bool>` callers.
- **Concurrent TSan-safe function registration**: Parallel workers / concurrent sessions calling `Lookup*` and `EnsureBuiltinFunction*Registered()` concurrently MUST exhibit 0 TSan data races, and strict `TryRegister*` validation tests MUST continue passing.
- **Isolated `ctest -R` optimizer/registry unit tests**: Standalone unit tests that never call `Database::Open` MUST still have binders, kernels, and `DefaultConstEvalFn` registered (via GTest `::testing::Environment`), while an explicit `const_eval_fn = nullptr` test verifies graceful degradation.
- **Wire OID compatibility for `current_schemas` & `conkey`/`confkey`**: `current_schemas(bool)` emits OID `1009` (`_text`, decoded as Python `list[str]` in psycopg3) and `pg_constraint.{conkey,confkey}` emit OID `1007` (`_int4`).

---

### Task 1: Split `common/value.cpp` & Lower PG Value Comparison to `common/`

**Files:**
- Create: `src/common/value_internal.hpp`, `src/common/value_datetime.cpp`, `src/common/value_numeric_cast.cpp`, `src/common/value_composite.cpp`, `src/common/value_compare.hpp`, `src/common/value_compare.cpp`
- Modify: `src/common/value.cpp`, `src/execution/tuple_utils.hpp`, `src/execution/tuple_utils.cpp`, `src/optimizer/constant_folding.cpp`, `CMakeLists.txt`

**Interfaces:**
- Produces: `rocksql::CompareNonNullPgValues(const Value&, const Value&)`, `rocksql::CompareSortValues(const Value&, const Value&, bool is_desc, bool nulls_first)` in `src/common/value_compare.hpp` (part of `rocksql_common`).

- [ ] **Step 1**: Create `src/common/value_compare.{hpp,cpp}` moving `CompareNonNullPgValues` and `CompareSortValues` from `src/execution/tuple_utils.cpp:37-190`; include `common/value_compare.hpp` in `src/execution/tuple_utils.hpp` and remove the duplicate `CompareNonNullSqlValues` in `src/optimizer/constant_folding.cpp:65-166`.
- [ ] **Step 2**: Split `src/common/value.cpp` (3,008 LOC) behind private `src/common/value_internal.hpp` (`namespace rocksql::value_detail`) into `value.cpp`, `value_datetime.cpp`, `value_numeric_cast.cpp`, and `value_composite.cpp`; update `rocksql_common` sources in `CMakeLists.txt`.
- [ ] **Step 3**: Build `cmake --build --preset default -j8` (0 warnings) and run `ctest --preset default -R 'CommonTest|Value|TypesCodec|ConstantFold|ArrayStruct|Jsonb|DateTime|Interval' --output-on-failure -j4` (100% PASS).
- [ ] **Step 4**: Commit: `refactor(common): split value.cpp into domain modules and lower PG value comparison`.

---

### Task 2: Extract `rocksql_runtime`, Add `TypeTraits`/`VisitType`, & Eliminate Duplicate `CopyVector*`

**Files:**
- Create: `src/runtime/type_traits.hpp`, `src/runtime/validity_mask.hpp`, `src/runtime/vector.hpp`, `src/runtime/vector.cpp`, `src/runtime/data_chunk.hpp`, `src/runtime/data_chunk.cpp`, `src/runtime/hash_table.hpp`, `src/runtime/tuple_data_collection.hpp`, `src/runtime/tuple_data_collection.cpp`, `src/runtime/chunk_utils.hpp`, `src/runtime/chunk_utils.cpp`
- Delete: `src/execution/validity_mask.hpp`, `src/execution/vector.{hpp,cpp}`, `src/execution/data_chunk.{hpp,cpp}`, `src/execution/hash_table.hpp`, `src/execution/tuple_data_collection.{hpp,cpp}`, `src/execution/memory_manager.hpp`
- Modify: `CMakeLists.txt`, `src/execution/tuple_utils.{hpp,cpp}`, `src/execution/expression_executor.cpp`, `src/execution/operators/{asof_join,merge_join,range_join}.cpp`, `src/execution/operators/hash_join_internal.hpp`, `src/server/{session,session_extended,session_streaming}.cpp`, all `#include "execution/{validity_mask,vector,data_chunk,hash_table,tuple_data_collection,memory_manager}.hpp"` sites across `src/` & `tests/`
- Test: `tests/unit/common_test.cpp` (or new `tests/unit/runtime_type_traits_test.cpp` added to `rocksql_unit_tests`)

**Interfaces:**
- Consumes: `common/value_compare.hpp`, `common/memory_manager.hpp`.
- Produces: Static library `rocksql_runtime` (`PUBLIC rocksql_common`); `runtime/type_traits.hpp` (`TypeTraits<TypeId>`, `VisitType`, `VisitFixedType`); `runtime/{validity_mask,vector,data_chunk,hash_table,tuple_data_collection,chunk_utils}.hpp`.

- [ ] **Step 1**: Write `src/runtime/type_traits.hpp` with `static_assert` invariants covering all 17 `TypeId`s (`VectorStorageType` vs `ValueType`, `kRowSlotBytes`, `kIsFixedWidth`, `kIsVarLenBytes`, `kIsComposite`, `kUsesCompactSlot`, `VisitType`, `VisitFixedType`).
- [ ] **Step 2**: Move `validity_mask.hpp`, `vector.{hpp,cpp}`, `data_chunk.{hpp,cpp}`, `hash_table.hpp`, `tuple_data_collection.{hpp,cpp}` into `src/runtime/`; split pure chunk helpers out of `execution/tuple_utils.{hpp,cpp}` into `runtime/chunk_utils.{hpp,cpp}`; update all `#include`s across `src/` & `tests/` (retiring `execution/memory_manager.hpp` and dropping dead `execution/tuple_utils.hpp` from `server/session.cpp`).
- [ ] **Step 3**: Define `rocksql_runtime` in `CMakeLists.txt` (`PUBLIC rocksql_common`) and link `rocksql_core PUBLIC rocksql_catalog rocksql_runtime`.
- [ ] **Step 4**: Harden `Vector::CopySlotFrom` (debug type/scale asserts + single `DetachForWrite()` + `VisitFixedType`), collapse `case TypeId::` switches in `runtime/tuple_data_collection.cpp` and `runtime/vector.cpp` via `VisitType`/`VisitFixedType`, delete all 5 duplicated `CopyVector*` / `CopyVectorSpanRowToChunk` helpers, and unbox `CopyChunkRowToChunk` via `Vector::CopySlotFrom`.
- [ ] **Step 5**: Build `cmake --build --preset default -j8` (0 warnings) and run `ctest --preset default -R 'Vector|Tuple|HashJoin|HashAgg|MergeJoin|RangeJoin|AsOf|NestedLoop|DependentJoin|Streaming|Phase53|Phase54|Phase55' --output-on-failure -j4` (100% PASS).
- [ ] **Step 6**: Commit: `refactor(runtime): extract rocksql_runtime library with TypeTraits, VisitType, and unified CopySlotFrom`.

---

### Task 3: Add Unboxed `KeyCodec` Hot-Path Primitives & Wire Index/Canonical-Key Callers

**Files:**
- Modify: `src/storage/key_codec.hpp`, `src/storage/key_codec.cpp`, `src/execution/operators/index_scan.cpp`, `src/execution/operators/multi_index_scan.cpp`, `src/execution/tuple_utils.cpp`, `src/execution/expr/subquery_executor.cpp`
- Test: `tests/unit/storage_codec_test.cpp`, `tests/unit/index_codec_range_test.cpp`

**Interfaces:**
- Produces: `KeyCodec::KeyBuilder`, `KeyCodec::SkipKeyCell`, `KeyCodec::ExtractEncodedPkFromIndexEntry` (+ `std::vector<bool>` overload), `KeyCodec::BuildTableLogicalKeyFromIndexEntry` (+ `std::vector<bool>` overload), `KeyCodec::UnboxedKeyCell`, `KeyCodec::ForEachKeyCell` (+ `std::vector<bool>` overload) in `rocksql_storage`.

- [ ] **Step 1**: Write unit tests in `tests/unit/storage_codec_test.cpp` and `tests/unit/index_codec_range_test.cpp` covering bit-for-bit parity of `KeyBuilder`, `ExtractEncodedPkFromIndexEntry` / `BuildTableLogicalKeyFromIndexEntry` (unique non-NULL `0x01`, unique NULL-key `0x00` 10B header, non-unique 9B header, `DESC`, `std::vector<bool>`), and `ForEachKeyCell` across all 15 non-sentinel types.
- [ ] **Step 2**: Implement `KeyBuilder`, `SkipKeyCell`, `ExtractEncodedPkFromIndexEntry`, `BuildTableLogicalKeyFromIndexEntry`, and `ForEachKeyCell` in `src/storage/key_codec.{hpp,cpp}` sharing internal low-level codecs.
- [ ] **Step 3**: Wire `BuildTableLogicalKeyFromIndexEntry` & `ForEachKeyCell` into `index_scan.cpp` (secondary-index -> PK lookup + covering scan) and `multi_index_scan.cpp`; wire `KeyBuilder` into `AppendCanonicalVectorKey` (`execution/tuple_utils.cpp`) and `execution/expr/subquery_executor.cpp`.
- [ ] **Step 4**: Build `cmake --build --preset default -j8` (0 warnings) and run `ctest --preset default -R 'StorageCodec|IndexCodec|IndexScan|MultiIndex|Subquery|Inlj|Phase51b|Phase54' --output-on-failure -j4` (100% PASS).
- [ ] **Step 5**: Commit: `perf(storage): add unboxed KeyCodec builder/extractor and wire hot index scan paths`.

---

### Task 4: Decouple `src/parser/` (`rocksql_parser`, `libpg-query` `PRIVATE`), Add `ast_visitor.hpp`, & Guard Internal Ops in `Binder`

**Files:**
- Create: `src/parser/ast_visitor.hpp`
- Modify: `src/parser/ast.hpp`, `src/parser/parse_expr.cpp`, `src/parser/ast_format.cpp`, `src/binder/bind_functions.cpp`, `src/binder/bind_expr.cpp`, `src/binder/bind_ddl.cpp`, `src/binder/bind_select.cpp`, `src/ddl/alter_table_executor.cpp`, `src/server/mdl_extractor.cpp`, `src/server/session.cpp`, `CMakeLists.txt`
- Test: `tests/unit/function_registry_test.cpp`, `tests/unit/expressions_test.cpp`, `tests/unit/parser_test.cpp`

**Interfaces:**
- Produces: Static library `rocksql_parser` (`PUBLIC rocksql_common`, `PRIVATE unofficial::libpg-query::libpg-query`); `ast::FuncCallExpr::is_internal_op`; `src/parser/ast_visitor.hpp` (`AstVisitControl`, `ForEachAstChildExpr`, `ForEachAstChildExprMut`, `VisitAstExpr`, `VisitAstExprMut`, `AnyAstExpr`, `TransformAstExpr`).

- [ ] **Step 1**: Add `bool is_internal_op = false;` to `ast::FuncCallExpr`, set `true` at all parser-synthesized sites in `src/parser/parse_expr.cpp` (`L540, 1421, 1437, 1490, 1506, 1519, 1531`) + copy in `CloneExpr`; delete `IsSupportedSqlFuncName` and both `function/` includes from `parse_expr.cpp`.
- [ ] **Step 2**: Guard all 6 `Binder` internal-op sites (`bind_functions.cpp:698-706` checking `fn->is_internal && !fc.is_internal_op`, plus `bind_expr.cpp:908, 1014, 1397-1402, 1595, 2206`) and `ast_format.cpp:491-572`.
- [ ] **Step 3**: Implement `src/parser/ast_visitor.hpp` and replace the 7 duplicated 15-arm switches in `bind_ddl.cpp`, `bind_select.cpp`, `alter_table_executor.cpp` (x3), `mdl_extractor.cpp`, and `session.cpp`.
- [ ] **Step 4**: Extract `rocksql_parser` in `CMakeLists.txt` with `PRIVATE unofficial::libpg-query::libpg-query`; update `tests/unit/function_registry_test.cpp:272-335` and `tests/unit/expressions_test.cpp:163` + add regression assertions that user SQL calling `__struct_star(s)` and `__row_expr(1,2) = __row_expr(1,2)` is rejected by `Binder`.
- [ ] **Step 5**: Build `cmake --build --preset default -j8` (0 warnings) and run `ctest --preset default -R 'Parser|FunctionRegistry|Expressions|Binder|AlterTruncate|ArrayStruct|Mdl' --output-on-failure -j4` (100% PASS).
- [ ] **Step 6**: Commit: `refactor(parser): extract rocksql_parser, add ast_visitor, and move function validation to binder`.

---

### Task 5: 3-Way Split of `src/function/` (`rocksql_function` + `rocksql_binder` + `execution/functions/`), `pg_catalog` Native `ARRAY<T>`, & `ConstEvalFn`

**Files:**
- Create: `src/function/builtin_function_metadata.cpp`, `src/binder/functions/{function_bind_helpers.hpp,function_bind_helpers.cpp,builtin_binders.hpp,builtin_binders.cpp,math_bind.cpp,string_bind.cpp,datetime_bind.cpp,jsonb_bind.cpp,array_bind.cpp,pg_catalog_bind.cpp,sequence_bind.cpp,aggregate_bind.cpp,table_bind.cpp}`, `src/execution/functions/{function_eval_helpers.hpp,function_eval_helpers.cpp,builtin_kernels.hpp,builtin_kernels.cpp,math_kernels.cpp,string_kernels.cpp,datetime_kernels.cpp,jsonb_kernels.cpp,array_kernels.cpp,pg_catalog_kernels.cpp,sequence_kernels.cpp,aggregate_kernels.cpp,table_kernels.cpp}`, `src/optimizer/const_eval.hpp`, `src/optimizer/const_eval.cpp`, `tests/unit/test_env_init.cpp`
- Delete: `src/function/{function_helpers.hpp,function_helpers.cpp,math_functions.cpp,string_functions.cpp,datetime_functions.cpp,jsonb_functions.cpp,array_functions.cpp,pg_catalog_functions.cpp,sequence_functions.cpp,aggregate_functions.cpp,table_functions.cpp}`
- Modify: `src/function/{scalar_function,aggregate_function,table_function,window_function,function_registry}.hpp`, `src/function/function_registry.cpp`, `src/binder/binder.cpp`, `src/catalog/pg_catalog/live_tables.cpp`, `src/optimizer/{constant_folding,selectivity_scalar}.cpp`, `src/execution/{expression_executor.cpp,operators/hash_agg_sink.cpp,operators/stream_agg.cpp,operators/table_func_scan.cpp,operators/window.cpp}`, `src/server/database.cpp`, `CMakeLists.txt`, `tests/integration/pg_catalog_test.cpp`, `tests/e2e/test_pg_ecosystem.py`, direct-registry unit tests

**Interfaces:**
- Produces: Static libraries `rocksql_function` (`PUBLIC rocksql_common`) and `rocksql_binder` (`PUBLIC rocksql_catalog rocksql_parser rocksql_function`); TSan-safe `FunctionRegistry::TryRegister*Metadata` + `Attach*Binder` + `Attach*Kernel`; `binder::EnsureBuiltinFunctionBindersRegistered()`; `execution::EnsureBuiltinFunctionKernelsRegistered()`; `optimizer/const_eval.hpp` (`ConstEvalFn`, atomic `DefaultConstEvalFn`).

- [ ] **Step 1**: Clean `src/function/window_function.hpp` (remove dead `parser/ast_enums.hpp`), add TSan-safe `TryRegister*Metadata` + `Attach*Binder` + `Attach*Kernel` to `FunctionRegistry` (preserving strict `TryRegister*` validation), and create `src/function/builtin_function_metadata.cpp`.
- [ ] **Step 2**: Split the 9 function files + `function_helpers.{hpp,cpp}` into `src/binder/functions/*_bind.cpp` + `builtin_binders.{hpp,cpp}` and `src/execution/functions/*_kernels.cpp` + `builtin_kernels.{hpp,cpp}` (keeping `function_eval_helpers.hpp` free of `binder/binder_internal.hpp`!). Wire `EnsureBuiltinFunctionBindersRegistered()` into all 6 `Binder::Bind*` entry points and `EnsureBuiltinFunctionKernelsRegistered()` into `Database::Open` + `ExpressionExecutor` + agg/table/window entry points + a shared `tests/unit/test_env_init.cpp` GTest `::testing::Environment`.
- [ ] **Step 3**: Migrate `current_schemas(bool)` -> `ARRAY<TEXT>` (OID `1009`) and `pg_constraint.{conkey,confkey}` -> `ARRAY<INT4>` (OID `1007`), deleting `FormatConKeyArray` while preserving `pg_index.indkey` / `pg_statistic_ext` / `pg_stats_ext` as `TEXT` and preserving the 4 `ParsePgArrayText` branches in `array_kernels.cpp` + JSONB fallbacks. Update `tests/integration/pg_catalog_test.cpp` and `tests/e2e/test_pg_ecosystem.py:1120, 1133`.
- [ ] **Step 4**: Add `src/optimizer/const_eval.{hpp,cpp}` (`std::atomic<ConstEvalFn>`), replace `ExpressionExecutor::Evaluate` in `constant_folding.cpp` with `ConstEvalFn` (adding a unit test with `const_eval_fn = nullptr` to verify graceful degradation), and replace `selectivity_scalar.cpp:1047-1058` with a pure recursive `CONSTANT`/`PARAM`/`CAST`/`UNARY` evaluator (0 `execution/` includes in `src/optimizer/`).
- [ ] **Step 5**: Define `rocksql_function` and `rocksql_binder` in `CMakeLists.txt` and wire `rocksql_core PUBLIC rocksql_binder rocksql_runtime`.
- [ ] **Step 6**: Build `cmake --build --preset default -j8` (0 warnings) and run `ctest --preset default -R 'FunctionRegistry|AggTableRegistry|PgCatalog|ArrayStruct|ConstantFold|Selectivity|Optimizer|Binder|Jsonb|DateTime|Math|String|Sequence' --output-on-failure -j4` + `ctest --preset default -L e2e --output-on-failure` (100% PASS).
- [ ] **Step 7**: Commit: `refactor(function): split function metadata, binders, and kernels with ConstEvalFn and native pg_catalog arrays`.

---

### Task 6: Compile-Firewall Rule `2u`, Whole-Branch Adversarial Review, Full Verification Gates & Doc Sync

**Files:**
- Modify: `scripts/check_layer_deps.py`, `docs/superpowers/specs/2026-12-07-p7-w4a-runtime-function-parser-split-design.md`, `docs/superpowers/specs/2026-12-06-architecture-clean-slate-htap-roadmap.md`

- [ ] **Step 1**: Update `scripts/check_layer_deps.py`: update Rule `2n` `tls_allowlist` to `execution/functions/{math,string}_kernels.cpp`, add `"runtime"` to `DOMAIN_MODULES`, add Rule **2u** (`runtime/`, `function/`, `parser/` + `<pg_query.h>`, `binder/`, `optimizer/` isolation, `common/value_internal.hpp` privacy, zero `execution/memory_manager.hpp`, SCC `<= 2`). Verify `python3 scripts/check_layer_deps.py` passes and commit: `chore(scripts): enforce runtime, function, parser, binder, and optimizer layer isolation`.
- [ ] **Step 2**: Dispatch fresh `research` subagent ("Wave 4a Whole-Branch Reviewer") to adversarially audit all Wave 4a commits; fix any real findings cleanly and commit.
- [ ] **Step 3**: Run ALL fresh verification gates strictly sequentially AFTER final code edit:
  1. `python3 scripts/check_layer_deps.py`
  2. `cmake --build --preset default -j8` (0 warnings) + `ctest --preset default -LE e2e --output-on-failure -j4` (100% PASS) + `ctest --preset default -L e2e --output-on-failure` (100% PASS)
  3. `cmake --build --preset asan-ubsan -j8` (0 warnings) + targeted ASan+UBSan `ctest` (0 errors, 0 leaks)
  4. `cmake --build --preset tsan -j8` (0 warnings) + targeted TSan `ctest` (0 data races)
- [ ] **Step 4**: Update Wave 4a design spec (`Status: Completed` + `## 6. Verification Summary`) and master roadmap (`Wave 4a` `[x]` Complete + Wave 4b/4c ledger entries), and commit: `docs: record runtime, function, and parser modular split completion`.
