# JSONB Language Foundation & Zero-DOM Mutation Kernel Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build RockSQL's Stage 1 PostgreSQL-compatible JSONB language foundation: a zero-DOM binary JSONB mutation kernel, generic `TableFunction` `WITH ORDINALITY` and `coldeflist` support, JSONB set-returning/record functions, type-dispatched JSONB subscript reads and batched DML path assignment, spillable JSONB aggregates, and the `IS JSON` predicate.

**Architecture:** All binary JSONB mutations operate directly on self-contained container-relative binary slices in `src/common/types/jsonb_patch.cpp` (`O(depth)` container rebuild, bulk `memcpy` of untouched sibling subtrees) with a shared JSONB-to-SQL value converter. Generic `WITH ORDINALITY` and `coldeflist` thread cleanly through `Parser` → `Binder` → `LogicalPlan` → `PhysicalPlan` → `PhysicalTableFuncSource`, while `UPDATE` / `ON CONFLICT DO UPDATE` JSONB subscript targets lower in `Binder` into a single batched scalar expression per column so `PhysicalUpdate` and `PointExecutor` stay completely untouched.

**Tech Stack:** C++20, CMake + Ninja, GoogleTest (`ctest`), `libpg-query` (PG 18.4), `simdjson` (strictly confined to `src/common/types/jsonb_codec.cpp`), `ankerl::unordered_dense`, `python3 scripts/check_layer_deps.py`, `pytest` + `psycopg3` (live wire E2E).

**Spec:** `docs/superpowers/specs/2026-12-16-jsonb-language-foundation-design.md`

## Global Constraints

- `JSONB` (OID 3802) is the sole native document type; do NOT add `TypeId::JSON` (OID 114).
- Zero `dynamic_cast<...>`, zero new `thread_local`, zero relative `#include`s, zero `nlohmann-json`, zero exceptions across module boundaries (`Status` / `Result<T>` only).
- `simdjson` stays strictly confined to `src/common/types/jsonb_codec.cpp` (Rule 2ab); `<pg_query.h>` stays strictly confined to `src/parser/` (Rule 2u); `common/types/jsonb_internal.hpp` allowlist in `scripts/check_layer_deps.py` updated for `jsonb_patch.cpp` (Rule 2ac).
- `python3 scripts/check_layer_deps.py` must pass with `0` SCCs, `0` errors, and `0` TU-size warnings (`<= 2,500` LOC per human-authored TU).
- Code style: follow RockSQL's banner headers, detailed inline comments explaining invariants/edge cases, logical blank lines separating phases within functions, and `.clang-format` formatting.
- Commits: logical semantic commits per task; never batch all tasks into one commit and never use `phase*` commit names or test filenames (Rule 2w).
- `PointExecutor` and `PhysicalUpdate` remain unmodified; PK `UPDATE ... SET doc['k'] = $1 WHERE id = $2` continues hitting `PointExecutor`.

## Review Focus

1. **Corrupted / depth-overflowing spliced slices**: Splicing a nested `new_val_bin` of depth $D_2$ at path depth $D_1$ where $D_1 + D_2 > 256$ must return `SQLSTATE 54000`, never overflow the stack or emit invalid binary JSONB. (Pinned in Task 1 `jsonb_patch_test.cpp`.)
2. **`LATERAL` `WITH ORDINALITY` reset & empty/NULL outer rows**: In `LEFT JOIN LATERAL jsonb_array_elements(t.doc) WITH ORDINALITY`, ordinality must reset to `1` per outer row, emit `NULL` ordinality on unmatched `LEFT JOIN` rows, and survive `ColumnPruning` when only `ordinality` or only `value` is selected. (Pinned in Task 2 & Task 3 tests.)
3. **Conflicting / overlapping multi-path `UPDATE` subscript assignments**: `SET doc['a'] = '{"x":1}', doc['a']['y'] = '2'`, `SET doc['a']['x'] = '1', doc['a'] = '99'`, `SET doc['a'] = '1', doc['a'] = '2'`, and `SET doc[NULL] = '1', doc['b'] = '2'` must all match PG left-to-right semantics while rejecting `SET doc = '{}', doc['a'] = '1'` with `42601`. (Pinned in Task 1 & Task 4 tests.)
4. **`jsonb_object_agg` duplicate keys across parallel `Combine` / spilled groups & `NULL` keys**: Last-wins duplicate key resolution must hold across `Serialize`/`Deserialize` spill cycles and `Combine`, and any `NULL` key (unless filtered out by `FILTER`) must raise `22004`. (Pinned in Task 5 tests.)
5. **`IS JSON` edge cases (`NULL`, `IS NOT JSON`, `WITH UNIQUE KEYS` on nested objects)**: `NULL IS JSON` and `NULL IS NOT JSON` must both yield SQL `NULL` (not `false`/`true`); `'{"a":{"x":1,"x":2}}' IS JSON WITH UNIQUE KEYS` must detect nested duplicate keys on `TEXT` (`false`) while returning `true` on `JSONB`. (Pinned in Task 5 tests.)

---

### Task 1: Zero-DOM Binary JSONB Mutation Kernel & Mutating Functions

**Files:**
- Create: `src/common/types/jsonb_patch.cpp`
- Modify: `src/common/types/jsonb_utils.hpp`
- Modify: `src/common/types/jsonb_internal.hpp`
- Modify: `src/common/types/jsonb_ops.cpp`
- Modify: `src/function/builtins/jsonb.cpp`
- Modify: `src/binder/bind_expr_ops.cpp`
- Modify: `CMakeLists.txt`
- Modify: `scripts/check_layer_deps.py` (Rule 2ac allowlist for `jsonb_patch.cpp`)
- Test: `tests/unit/jsonb_patch_test.cpp`

**Interfaces:**
- Produces (`src/common/types/jsonb_utils.hpp`):
  - `enum class JsonbNullTreatment : uint8_t { kUseJsonNull, kRaiseException, kReturnTarget, kDeleteKey };`
  - `struct JsonbPathStep { std::string key; bool is_int_typed = false; int64_t int_val = 0; };`
  - `struct JsonbSubscriptPatch { std::vector<JsonbPathStep> path; bool has_null_step = false; std::string_view new_val_bin; bool val_is_sql_null = false; };`
  - `inline constexpr size_t kMaxSubscriptArrayExpand = 1'000'000;`
  - `Result<std::string> BinaryJsonbSet(std::string_view target_bin, std::span<const std::string> path, std::string_view new_val_bin, bool create_if_missing);`
  - `Result<std::string> BinaryJsonbSetLax(std::string_view target_bin, std::span<const std::string> path, std::optional<std::string_view> new_val_bin, bool create_if_missing, JsonbNullTreatment null_treatment);`
  - `Result<std::string> BinaryJsonbInsert(std::string_view target_bin, std::span<const std::string> path, std::string_view new_val_bin, bool insert_after);`
  - `Result<std::string> BinaryJsonbConcat(std::string_view lhs_bin, std::string_view rhs_bin);`
  - `Result<std::string> BinaryJsonbDeleteKey(std::string_view target_bin, std::string_view key);`
  - `Result<std::string> BinaryJsonbDeleteKeys(std::string_view target_bin, std::span<const std::string_view> keys);`
  - `Result<std::string> BinaryJsonbDeleteIndex(std::string_view target_bin, int64_t idx);`
  - `Result<std::string> BinaryJsonbDeletePath(std::string_view target_bin, std::span<const std::string> path);`
  - `Result<std::optional<std::string>> BinaryJsonbSubscriptAssignBatch(std::optional<std::string_view> target_bin, std::span<const JsonbSubscriptPatch> patches);`
  - `Result<Value> ConvertJsonbSliceToValue(std::string_view bin, const LogicalType& target, const TimeZoneSpec* tz = nullptr);`
  - `Result<std::string> ValueToJsonbBinary(const Value& val, const TimeZoneSpec* tz = nullptr);`

- [ ] **Step 1: Add declarations in `jsonb_utils.hpp`, register `jsonb_patch.cpp` in `CMakeLists.txt` & `scripts/check_layer_deps.py`, and write `tests/unit/jsonb_patch_test.cpp`**
  - Cover all zero-DOM mutators (`Set`, `SetLax` all 4 modes, `Insert` object & array `insert_after=false/true`, `Concat`, `DeleteKey`/`Keys`/`Index`/`Path`), batched subscript assignment (sibling merge, ancestor overwrite, descending into newly assigned object, `NULL` base text vs int, `NULL` RHS → JSON `null`, `NULL` subscript no-op, array `null`-padding, `kMaxSubscriptArrayExpand` → `54000`, spliced depth overflow `> 256` → `54000`), `ConvertJsonbSliceToValue` across scalar/`ARRAY`/`STRUCT`/`VECTOR`, and equivalence checks vs DOM `JsonbSet`/`JsonbConcat`/`JsonbDelete*`.
- [ ] **Step 2: Implement `src/common/types/jsonb_patch.cpp`**
  - Implement zero-DOM `RebuildObjectWithEdits`, `RebuildArrayWithEdits`, depth-measuring helper, single-path operations, patch-trie `BinaryJsonbSubscriptAssignBatch`, `ConvertJsonbSliceToValue`, and `ValueToJsonbBinary`.
- [ ] **Step 3: Migrate existing `||`, `-`, `#-`, `jsonb_set` to zero-DOM and add `jsonb - text[]`, `jsonb_set_lax`, `jsonb_insert`, `jsonb_object`, `jsonb_concat`, `jsonb_delete`, `jsonb_delete_path`**
  - Wire `jsonb - text[]` in `src/binder/bind_expr_ops.cpp` + `src/execution/expr/` (or redirect to `jsonb_delete`), and register the new scalar functions in `src/function/builtins/jsonb.cpp`.
- [ ] **Step 4: Build & verify**
  - Run: `cmake --build build --target rocksql_storage_txn_tests rocksql_engine_unit_tests rocksql_execution_tests -j`
  - Run: `ctest --test-dir build --output-on-failure -R "JsonbPatch|ExtendedTypes" -j`
  - Run: `python3 scripts/check_layer_deps.py`
  - Expected: All pass, 0 firewall violations.
- [ ] **Step 5: Commit**
  - `git commit -m "feat(jsonb): add zero-DOM binary mutation kernel and mutating functions"`

---

### Task 2: Generic `TableFunction` `WITH ORDINALITY` & `coldeflist` Infrastructure

**Files:**
- Modify: `src/parser/ast.hpp`
- Modify: `src/parser/parse_stmt.cpp`
- Modify: `src/function/function_bind.hpp`
- Modify: `src/function/table_function.hpp`
- Modify: `src/binder/bound_stmt.hpp`
- Modify: `src/binder/bound_expr_utils.cpp`
- Modify: `src/binder/bind_from_join.cpp`
- Modify: `src/optimizer/logical_plan.hpp`
- Modify: `src/optimizer/logical_planner.cpp`
- Modify: `src/optimizer/rewrites/column_pruning.cpp`
- Modify: `src/optimizer/rewrites/cte_cost_optimizer.cpp`
- Modify: `src/optimizer/physical/physical_optimizer.cpp`
- Modify: `src/plan/physical_plan.hpp`
- Modify: `src/plan/explain.cpp`
- Modify: `src/execution/operators/scan_operators.hpp`
- Modify: `src/execution/operators/union_table_func.cpp`
- Modify: `src/execution/pipeline_builder_scans.cpp`
- Test: `tests/unit/table_func_ext_test.cpp`

**Interfaces:**
- Produces:
  - `struct ast::TableFuncColDef { std::string name; ast::TypeRef type; };`
  - `ast::TableFuncRef`: adds `bool with_ordinality = false;` and `std::vector<TableFuncColDef> col_defs;`
  - `FunctionBindInput`: adds `std::vector<TableFuncColumn> col_defs;` (or lightweight `{std::string name; LogicalType type;}` shared type in `function_bind.hpp` to avoid circular include between `function_bind.hpp` and `table_function.hpp`)
  - `TableFunction`: adds `bool accepts_coldeflist = false;`
  - `BoundTableFuncRef`, `LogicalTableFunc`, `PhysicalTableFuncNode`, `PhysicalTableFuncSource`: add `bool with_ordinality = false;`

- [ ] **Step 1: Extend Parser AST (`ast.hpp`, `parse_stmt.cpp`)**
  - Parse `rf.ordinality` and `rf.coldeflist` (`PG_QUERY__NODE__NODE_COLUMN_DEF` via `ParseTypeRef`); reject combining `coldeflist` with `alias.colnames` (`42601`).
- [ ] **Step 2: Thread `col_defs` and `with_ordinality` through `function`, `binder`, `optimizer`, `plan`, and `execution`**
  - Centralize `accepts_coldeflist` validation in `bind_from_join.cpp`.
  - Append `("ordinality", INT8)` column before applying `col_aliases`.
  - In `PhysicalTableFuncSource::GetData()`, when `with_ordinality_ == true`, scan base `N` columns into `inner_chunk_`, transfer column vectors to `chunk->Column(0..N-1)`, and write sequential `next_ordinality_++` (`INT8`) into `chunk->Column(N)`. Pass prefix `projected_columns_[0..N)` into `FunctionContext`.
- [ ] **Step 3: Add unit/integration tests in `tests/unit/table_func_ext_test.cpp`**
  - Test `generate_series(10, 12) WITH ORDINALITY`, `unnest(ARRAY['a','b']) WITH ORDINALITY AS t(val, ord)`, `LATERAL unnest(...) WITH ORDINALITY` (resetting ordinality per outer row, `LEFT JOIN` with empty/NULL array), `SELECT ord FROM unnest(...) WITH ORDINALITY` (column pruning), `EXPLAIN` rendering `WITH ORDINALITY`, and `42601` error when passing `coldeflist` to non-record TVF.
- [ ] **Step 4: Build & verify**
  - Run: `cmake --build build --target rocksql_engine_unit_tests rocksql_execution_tests -j`
  - Run: `ctest --test-dir build --output-on-failure -R "TableFunc|BinderPlanner|Optimizer" -j`
  - Run: `python3 scripts/check_layer_deps.py`
- [ ] **Step 5: Commit**
  - `git commit -m "feat(table_func): add generic WITH ORDINALITY and column definition list support"`

---

### Task 3: JSONB Expansion & Record Table Functions

**Files:**
- Create: `src/function/builtins/table_jsonb.cpp`
- Modify: `src/function/builtins/builtin_registration.hpp`
- Modify: `src/function/function_registry.cpp`
- Modify: `src/function/builtins/jsonb.cpp` (register scalar `jsonb_populate_record`)
- Modify: `CMakeLists.txt`
- Test: `tests/integration/jsonb_language_test.cpp`

**Interfaces:**
- Consumes: `ConvertJsonbSliceToValue` (Task 1), `TableFunction::accepts_coldeflist` & `FunctionBindInput::col_defs` & `WITH ORDINALITY` (Task 2), `BinaryArrayView` / `BinaryObjectView` public helpers (expose thin read-only cursor helpers in `jsonb_utils.hpp` so `src/function/` never touches private `jsonb_internal.hpp`!).
  - Specifically add to `src/common/types/jsonb_utils.hpp`:
    - `Result<std::vector<std::string_view>> BinaryArrayElements(std::string_view bin);` (or index-based `BinaryArrayCount` + `BinaryArrayElementAt`)
    - `Result<size_t> BinaryObjectCount(std::string_view bin);` + `bool BinaryObjectEntryAt(std::string_view bin, size_t idx, std::string_view* key_out, std::string_view* val_out) noexcept;`
    - `Result<Value> PopulateStructFromJsonb(const Value& base_struct, const LogicalType& struct_type, std::string_view obj_bin, const TimeZoneSpec* tz);`
- Produces:
  - Registered TVFs: `jsonb_array_elements`, `jsonb_array_elements_text`, `jsonb_each`, `jsonb_each_text`, `jsonb_object_keys`, `jsonb_to_record`, `jsonb_to_recordset`, `jsonb_populate_record`, `jsonb_populate_recordset`.
  - Registered Scalar: `jsonb_populate_record(STRUCT, JSONB) -> STRUCT`.

- [ ] **Step 1: Add zero-copy element/entry accessors & `PopulateStructFromJsonb` to `jsonb_utils.hpp` / `jsonb_ops.cpp`**
- [ ] **Step 2: Implement `src/function/builtins/table_jsonb.cpp` and register in `function_registry.cpp` & `CMakeLists.txt`**
  - Zero-DOM streaming scans (up to `kStandardVectorSize` rows per `scan()` call, holding only the owning `std::string` copy of the input JSONB slice + `size_t cursor` in `TableFuncState`).
  - Also register scalar `jsonb_populate_record` in `src/function/builtins/jsonb.cpp`.
- [ ] **Step 3: Create `tests/integration/jsonb_language_test.cpp` (registered in `CMakeLists.txt`)**
  - Test all 9 TVFs + scalar `jsonb_populate_record`, `LATERAL` + `LEFT JOIN` + `WITH ORDINALITY` + `ColumnPruning`, nested `ARRAY`/`STRUCT`/`NUMERIC`/`TIMESTAMPTZ` conversion in `jsonb_to_record(set)`, and `22023` / `42601` error SQLSTATEs.
- [ ] **Step 4: Build & verify**
  - Run: `cmake --build build --target rocksql_jsonb_language_test rocksql_engine_unit_tests -j`
  - Run: `ctest --test-dir build --output-on-failure -R "JsonbLanguage|FunctionRegistry" -j`
  - Run: `python3 scripts/check_layer_deps.py`
- [ ] **Step 5: Commit**
  - `git commit -m "feat(jsonb): add JSONB set-returning and record conversion functions"`

---

### Task 4: Type-Dispatched JSONB Subscript Read & Batched DML Path Assignment

**Files:**
- Modify: `src/parser/ast.hpp` (`UpdateAssignment::subscripts`)
- Modify: `src/parser/parse_dml.cpp` (`ParseUpdateStmt`, `ParseOnConflictClause`)
- Modify: `src/binder/bind_dml.cpp` (`BindUpdate`, `BindOnConflictClause`)
- Modify: `src/function/builtins/array_ops.cpp` (`ResolveArraySubscript` dispatching `JSONB` -> `__jsonb_subscript`)
- Modify: `src/function/builtins/jsonb.cpp` (`__jsonb_subscript`, `__jsonb_subscript_assign_batch`)
- Test: `tests/integration/jsonb_language_test.cpp` (append subscript read, `UPDATE`, `ON CONFLICT DO UPDATE`, `PointExecutor` `EXPLAIN` verification)

**Interfaces:**
- Consumes: `BinaryJsonbSubscriptAssignBatch` (Task 1), `BinaryGetField` / `BinaryGetIndex` (existing).
- Produces:
  - Internal scalars: `__jsonb_subscript(JSONB, TEXT|INT4|INT8) -> JSONB` and `__jsonb_subscript_assign_batch(JSONB, [INT4 path_len, key..., JSONB val]...) -> JSONB`.

- [ ] **Step 1: Add `__jsonb_subscript` and `__jsonb_subscript_assign_batch` in `src/function/builtins/jsonb.cpp` and dispatch `JSONB` base in `src/function/builtins/array_ops.cpp`**
  - Verify `doc['a'][0]['b']`, negative index `doc['arr'][-1]`, integer key on object, text-integer key on array, slice rejection (`0A000`), and invalid subscript type rejection (`42883`/`42804`).
- [ ] **Step 2: Parse `ResTarget.indirection` in `src/parser/parse_dml.cpp` and lower batched column subscript assignments in `src/binder/bind_dml.cpp`**
  - Group per-column assignments in left-to-right order; reject plain+plain and plain+subscript (`42601`); reject non-`JSONB` subscript target (`0A000`); build one `__jsonb_subscript_assign_batch` `BoundFunctionExpr` per column referencing target column `col_ref(col_idx)` (existing row in `ON CONFLICT DO UPDATE`), preserving each key's static `INT4`/`INT8` vs `TEXT` type.
- [ ] **Step 3: Add comprehensive SQL integration tests in `tests/integration/jsonb_language_test.cpp`**
  - Test chained reads, single/multi-path `UPDATE`, overlapping paths (`SET doc['a'] = '{"x":1}', doc['a']['y'] = '2'`, `SET doc['a']['x'] = '1', doc['a'] = '99'`, `SET doc['a'] = '1', doc['a'] = '2'`), `NULL` base / `NULL` RHS / `NULL` subscript, `RETURNING`, `CHECK` constraints, `ON CONFLICT DO UPDATE` referencing `EXCLUDED`, parameterized `$1` updates, and `EXPLAIN` confirming `PointExecutor` PK fast-path routing.
- [ ] **Step 4: Build & verify**
  - Run: `cmake --build build --target rocksql_jsonb_language_test rocksql_engine_unit_tests -j`
  - Run: `ctest --test-dir build --output-on-failure -R "JsonbLanguage|OltpFastPath|Dml" -j`
  - Run: `python3 scripts/check_layer_deps.py`
- [ ] **Step 5: Commit**
  - `git commit -m "feat(jsonb): add JSONB subscript read and batched DML path assignment"`

---

### Task 5: Spillable JSONB Aggregates & `IS JSON` Predicate

**Files:**
- Create: `src/function/builtins/agg_jsonb.cpp`
- Modify: `src/common/types/jsonb_utils.hpp` (`enum class JsonItemType`, `ValidateJsonText`)
- Modify: `src/common/types/jsonb_codec.cpp` (`ValidateJsonText` using `simdjson` + per-object duplicate key check)
- Modify: `src/parser/parse_expr.cpp` (`PG_QUERY__NODE__NODE_JSON_IS_PREDICATE` -> `__is_json`)
- Modify: `src/function/builtins/jsonb.cpp` (`__is_json`)
- Modify: `src/function/builtins/builtin_registration.hpp`
- Modify: `src/function/function_registry.cpp`
- Modify: `CMakeLists.txt`
- Test: `tests/integration/jsonb_language_test.cpp`

**Interfaces:**
- Consumes: `ValueToJsonbBinary` (Task 1), `PgJsonbKeyLess` (existing), `AggregateFunction` (`UNBOUNDED_PER_ROW` + `Serialize`/`Deserialize`/`Combine`/`DynamicBytes`).
- Produces:
  - `enum class JsonItemType : uint8_t { kValue = 0, kArray = 1, kObject = 2, kScalar = 3 };`
  - `bool ValidateJsonText(std::string_view text, JsonItemType item_type, bool unique_keys);`
  - Registered Aggregates: `jsonb_agg(anyelement) -> JSONB`, `jsonb_object_agg(any, any) -> JSONB`.
  - Registered Scalar: `__is_json(TEXT|JSONB, INT4, BOOLEAN) -> BOOLEAN`.

- [ ] **Step 1: Implement `ValidateJsonText` in `src/common/types/jsonb_codec.cpp`, parser lowering in `src/parser/parse_expr.cpp`, and `__is_json` in `src/function/builtins/jsonb.cpp`**
  - Verify `TEXT` and `JSONB` inputs, all 4 item types (`VALUE`/`ARRAY`/`OBJECT`/`SCALAR`), `WITH UNIQUE KEYS` including deeply nested duplicate keys, `NULL IS JSON` → `NULL`, `NULL IS NOT JSON` → `NULL`, invalid JSON text → `false` (no error).
- [ ] **Step 2: Implement `src/function/builtins/agg_jsonb.cpp` (`jsonb_agg`, `jsonb_object_agg`) and register in `function_registry.cpp` & `CMakeLists.txt`**
  - Binary-slice accumulator for `jsonb_agg` (includes SQL `NULL` as JSON `null`, empty group → SQL `NULL`).
  - Insertion-ordered key-value slice accumulator for `jsonb_object_agg` (last-wins across `Update`/`Combine`/`Serialize`/`Deserialize`, SQL `NULL` key → `22004`, empty group → SQL `NULL`).
  - Accurate `DynamicBytes` tracking (`UNBOUNDED_PER_ROW`).
- [ ] **Step 3: Add aggregate & `IS JSON` tests in `tests/integration/jsonb_language_test.cpp`**
  - Include low `work_mem` spill test (e.g. `SET work_mem = '64kB'` over multi-group `jsonb_agg` & `jsonb_object_agg` with duplicate keys), parallel combine, `FILTER (WHERE ...)`, `DISTINCT`, empty table, `NULL` key error `22004`, and full `IS [NOT] JSON` matrix.
- [ ] **Step 4: Build & verify**
  - Run: `cmake --build build --target rocksql_jsonb_language_test rocksql_engine_unit_tests -j`
  - Run: `ctest --test-dir build --output-on-failure -R "JsonbLanguage|Agg|FunctionRegistry" -j`
  - Run: `python3 scripts/check_layer_deps.py`
- [ ] **Step 5: Commit**
  - `git commit -m "feat(jsonb): add spillable JSONB aggregates and IS JSON predicate"`

---

### Task 6: Live Wire E2E Tests, Documentation Sync & Full Verification

**Files:**
- Create: `tests/e2e/test_jsonb_language.py`
- Modify: `docs/query/sql-reference.md`

- [ ] **Step 1: Add live TCP/UDS `psycopg3` E2E test suite `tests/e2e/test_jsonb_language.py`**
  - Exercise parameterized `$1` subscript updates, `LATERAL` `jsonb_array_elements` / `jsonb_each` / `jsonb_to_recordset` with `WITH ORDINALITY`, `jsonb_agg` / `jsonb_object_agg`, `jsonb_set_lax` / `jsonb_insert`, and `IS JSON`.
- [ ] **Step 2: Update `docs/query/sql-reference.md`**
  - Document all new JSONB operators (`- text[]`, subscript read/assign, `IS JSON`), scalar functions, table functions (`WITH ORDINALITY`, `coldeflist`), and aggregates.
- [ ] **Step 3: Full verification suite**
  - Run: `cmake --build build -j`
  - Run: `ctest --test-dir build --output-on-failure -LE e2e -j`
  - Run: `python3 scripts/check_layer_deps.py`
  - Run: `cmake --build build-asan --target rocksql_storage_txn_tests rocksql_jsonb_language_test rocksql_engine_unit_tests -j` and run new tests under ASan+UBSan.
  - Run: `.venv/bin/pytest tests/e2e/test_jsonb_language.py -v` (if live socket permitted).
- [ ] **Step 4: Commit**
  - `git commit -m "test(jsonb): add wire E2E coverage and update SQL reference"`
