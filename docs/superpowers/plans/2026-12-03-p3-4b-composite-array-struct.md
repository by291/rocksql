# Phase 3.4b Implementation Plan: `LogicalType::ExtraTypeInfo` + `ARRAY<T>` & `STRUCT`

**Spec**: `docs/specs/2026-12-03-p3-4b-composite-array-struct-design.md`
**Base Commit**: `99b39c8`

---

## Pillar 1 — Core Type System, `Value`, Binary & Key Codecs, & `Catalog` Composite Types
**Commit**: `feat(common,storage,catalog): add LogicalType::ExtraTypeInfo, composite Value/codecs, and CREATE/DROP TYPE catalog`

1. **`src/common/type.hpp` (+ `src/common/type.cpp` registered in `CMakeLists.txt`)**:
   - Add `TypeId::ARRAY`, `TypeId::STRUCT`, `ExtraTypeInfo`, `ArrayTypeInfo`, `StructField`, `StructTypeInfo`, `LogicalType::extra_info`.
   - Implement `LogicalType::Array`, `LogicalType::Struct`, `ArrayElemType`, `StructFields`, `GetStructInfo`, `NestingDepth`, `IsComposite`, `UsesCompactSlot` (keeping `IsVarLenBytes` strictly for `TEXT | BYTEA | JSONB`), `TypeContains`, deep `operator==`, `PgOid`, `FromPgOid`, `Name`, and strictly commutative `CommonSuperType`.
   - Remove `constexpr` from `LogicalType` methods, the 23 `kPg*Cols` arrays in `src/catalog/pg_catalog/{static_tables,live_tables,empty_views}.cpp`, `tests/unit/virtual_catalog_test.cpp:40, 45, 50`, and the 5 local `NormalizeNumeric` / `PgTypeSize` helpers.
2. **`src/common/value.{hpp,cpp}` & `src/common/jsonb_utils.cpp`**:
   - Add `CompositeValues` wrapper to `Value::Variant`, `MakeArray`, `MakeStruct` (normalizing `SQL_NULL` and `NUMERIC(p, s)` scales), `GetArray`, `GetStruct`, deep `operator==`.
   - Implement PG-exact `ToPgText`, `ParseFromText`, and `CastTo` (`ARRAY<A> -> ARRAY<B>`, `STRUCT -> STRUCT`, `TEXT <-> ARRAY/STRUCT`, `ARRAY/STRUCT -> JSONB`).
   - Extend `jsonb::ValueToJsonbNode` for `ARRAY` and `STRUCT`.
3. **`src/storage/row_codec.{hpp,cpp}` & `src/storage/key_codec.{hpp,cpp}`**:
   - Implement shared `EncodeCompositeCell` / `DecodeCompositeCell` and wire `AppendColumnPayload` / `DecodeColumnPayload`.
   - Implement recursive MemComparable `EncodeValueAsc`, `DecodeValueAsc`, `EncodeValueDesc`, and inline recursive `DecodeValueDesc` (`depth <= kMaxNestingDepth`).
4. **`src/catalog/` (`catalog_types.hpp`, `catalog.{hpp,cpp}`, `catalog_codec.cpp`, `catalog_txn_overlay.cpp`, `pg_catalog/{static_tables,live_tables,pg_formatters}.cpp`)**:
   - Recursive `SerializeLogicalTypeJson` / `DeserializeLogicalTypeJson`, `IsValidColumnStorageType`, `ValidateStatNonNullValueType`.
   - `CompositeTypeEntry` + `CreateCompositeType` / `DropCompositeType` / `GetCompositeType` / `GetCompositeTypeByOid` with full `TxnCatalogOverlay`, savepoint rollback, `cf_meta` persistence (`"type:<id>"`, `"seq:next_type_id"`), `DROP SCHEMA` / `ALTER SCHEMA` integration, `ViewCatalogEntry::dep_type_ids`, and `RESTRICT`/`CASCADE` `2BP01` dependency checks.
   - Move `pg_type` from `static_tables.cpp` to `live_tables.cpp` (`catalog == nullptr`-safe, 31 built-in rows + user composite types); update `pg_attribute` `attndims`; pass `const Catalog*` to `FormatPgTypeName` / `LookupPgTypeOidByName`; mark `format_type` `CATALOG_DEPENDENT` in `pg_catalog_functions.cpp`.
5. **Pillar 1 Clean-Build Switch Stubs (0-warning gate)**:
   - Add explicit `case TypeId::ARRAY: case TypeId::STRUCT:` stubs across all 16 downstream files (`vector.cpp`, `tuple_data_collection.cpp`, `tuple_utils.cpp`, `runtime_filter.cpp`, `expression_executor.cpp`, `window.cpp`, `hash_join.cpp` incl. L120, `merge_join.cpp`, `aggregate_functions.cpp`, `math_functions.cpp:271`, `bind_expr.cpp`, `constant_folding.cpp`, `cost_model.cpp`, `explain.cpp`, `ast_format.cpp`, `pg_wire.cpp`), plus update `virtual_catalog_test.cpp:145-146`, `function_registry_test.cpp:103`, and `pg_catalog.test:69-89`.
6. **Verification**: `cmake --build build -j 4` (0 warnings) + targeted catalog/storage unit tests.

---

## Pillar 2 — Columnar Nested `Vector`, `RowLayout`/`TupleDataCollection`, Execution Plumbing, & PG Wire
**Commit**: `feat(execution,server): support columnar ARRAY/STRUCT Vector, RowLayout, operators, and PG wire encoding`

1. **`src/execution/vector.{hpp,cpp}`**:
   - Add `ListEntry`, `FLAT` `list_child` (`list_child_size`/`list_child_capacity`), and `FLAT` `struct_children` on `VectorBuffer`.
   - Update `MakeStorage`, `Reset`, recursive `EnsureCapacity`, deep-child CoW `DetachForWrite`, `Flatten`, `GetValue`, `SetValue`.
2. **`src/execution/tuple_data_collection.{hpp,cpp}` & `src/execution/tuple_utils.{hpp,cpp}`**:
   - Replace `IsVarLenBytes()` (and L1834) with `UsesCompactSlot()` across all 9 sites; encode/decode `ARRAY`/`STRUCT` via `EncodeCompositeCell` / `DecodeCompositeCell` into `CompactStringSlot`.
   - Implement recursive canonical PG `HashValueCanonical` (`HashVectorTuple` == `HashCompactRow`), `CompareColumn`, `CompareVectorsToCompactRow`, `CompareVectorColumns`, `Equal*`, `Serialize*`, `Deserialize*`, `AppendCompactRow`, `WriteCompactCellToVector`.
   - Update `CompareNonNullPgValues` and `DecodeLiveRowToChunk` in `tuple_utils.cpp`.
3. **Execution / Optimizer / Server Full Implementations**:
   - `src/execution/expression_executor.cpp`: `EvalBinaryNonNullRow` (`=`, `<>`, `<`, `<=`, `>`, `>=` on `ARRAY`/`STRUCT`), `EvalDistinctRow`, `CopyVectorElement` (`CASE`/`COALESCE`), recursive `NUMERIC` rescale in `EvalParam`, and `EvalJsonbBinaryRow` reading `ARRAY<TEXT>` directly.
   - `src/execution/operators/{hash_join,merge_join,window}.cpp`: full `ARRAY`/`STRUCT` cell copies (incl. `hash_join.cpp:120` & `merge_join.cpp:111` `UsesCompactSlot()`).
   - `src/execution/runtime_filter.cpp`: `SupportsMinMax = false` for `ARRAY`/`STRUCT`, `ExtractCompactColumnValue`.
   - `src/optimizer/{constant_folding,cost_model}.cpp`: recursive `TypeContains(..., TIMESTAMPTZ)` guard in `constant_folding.cpp:753`, full `lc.Type() == rc.Type()` in `cost_model.cpp:870, 904`.
   - `src/planner/explain.cpp`: `FormatConstantValue` for `ARRAY`/`STRUCT`.
   - `src/server/{pg_wire,session_extended,stats_analyzer}.cpp`: `PgTypeSize = -1`, `AppendDataChunkRows`, `ResolvePgParamOid(Catalog*, oid)`, `IsEligibleForValueSummary = false`.
4. **Verification**: Build (0 warnings) + targeted unit tests (`vector_exec_test`, `tuple_data_collection`, `spill_store`).

---

## Pillar 3 — Parser, Binder, Transactional DDL, Functions, `array_agg`, & `unnest`
**Commit**: `feat(parser,binder,function,server): add composite DDL, array/struct expressions, array_agg, and unnest`

1. **`src/parser/` (`ast.hpp`, `parser_internal.hpp`, `parse_expr.cpp`, `parse_stmt.cpp`, `ast_format.cpp`)**:
   - Add `ast::TypeRef` (on `ColumnSpec`, `AlterTableAction::new_type`, `TypeCastExpr`, `CreateTypeStmt`), `ast::CreateTypeStmt`, `ast::DropTypeStmt`, `ast::FuncCallExpr::arg_names`, 4-part `parts` on `ColumnRefExpr` / `StarExpr`.
   - Upgrade `ParseTypeName` for arbitrary `T[]`/`T[][]` (keeping `regclass[]`/`regtype[]` -> `ARRAY<TEXT>`), unresolved composite names; allow in `CREATE TABLE`, `ALTER TABLE`, `CREATE TYPE`, `CAST`.
   - Parse `A_ArrayExpr` (`__make_array`), `RowExpr` (`__row_expr`), `A_Indirection` (`__array_subscript`, `__array_slice`, `__struct_field_by_name`, `__struct_star`), `NamedArgExpr` (`struct_pack` only), `&&` (`array_overlap`), `CompositeTypeStmt`, `DropStmt(OBJECT_TYPE)`; reject `MultiAssignRef` with `0A000`.
   - Update `ast_format.cpp` deparsing.
2. **`src/server/` (`mdl_extractor.{hpp,cpp}`, `session_ddl.cpp`, `session_alter_table.cpp`)**:
   - Add `MdlObjectDomain::TYPE`, extract `EXCLUSIVE`/`SHARE` type MDLs across DDL/views/casts.
   - Dispatch `CREATE TYPE` / `DROP TYPE` via `UsesUnifiedTransactionalDdl`, update `CREATE TABLE`/`ALTER TABLE` to resolve `ast::TypeRef`, wire `DROP SCHEMA` / `ALTER SCHEMA`.
3. **`src/binder/` (`bind_expr.cpp`, `bind_ddl.cpp`, `bind_select.cpp`, `binder.cpp`, `bind_functions.cpp`)**:
   - `ResolveTypeRef` against `Catalog`; update `IsExplicitCastSupported`, `CoerceForAssignment`, `ValidateInsertSelectAssignmentType`, `BindTypeCastExpr`, `ResolveCommonBranchType` (`fallback_expected` before `saw_string_literal`), `CollectViewExprDeps` (`dep_type_ids`).
   - Syntactic `__row_expr <cmp> __row_expr` -> SQL-standard 3VL `RowCompareExpr` desugaring; `__row_expr` elsewhere -> `__make_struct`.
   - Bind `__make_array`, `struct_pack`, `__struct_field_by_name` -> `__struct_field`, 3/4-part `ColumnRef` field resolution, shared `(s).*` / `t.col.*` expansion in BOTH `BindSelectTargets` and `BindReturningClause`.
   - Bind `__array_subscript`, `__array_slice`, `SubqueryKind::ARRAY` (`LogicalType::Array(elem_type)`), array operators (`||` incl. `ARRAY || NULL`, `@>`, `<@`, `&&`, `ANY`/`ALL` with untyped `$1` inference), JSONB path ops (`#>`, `#>>`, `?|`, `?&`, `#-`, `jsonb_set`) with `ARRAY<TEXT>` + legacy `TEXT`.
4. **`src/function/` (`array_functions.cpp`, `aggregate_functions.cpp`, `table_functions.cpp`, `jsonb_functions.cpp`) & `src/execution/` (`expr/subquery_executor.cpp`, `operators/hash_agg.cpp`)**:
   - Implement all native `ARRAY<T>` & `STRUCT` functions in `array_functions.cpp` (preserving `TEXT` compat + `INT32_MIN` guards + safe `__struct_field`).
   - Register `array_agg` in `aggregate_functions.cpp` with `MemoryTracker` accounting + hot-group partial spill flush in `hash_agg.cpp`, plus composite `MIN`/`MAX` serialization.
   - Register `unnest` in `table_functions.cpp`.
   - Update `SubqueryExecutor` (`SubqueryKind::ARRAY`) & `explain.cpp` pretty-printing.
5. **Verification**: Update `p1_4_planner_subquery_plan_test.cpp` (L243, 246, 249) and `pg_catalog.test:353` (`2.5` -> `2.500000`), build (0 warnings), run full `ctest -LE e2e`.

---

## Pillar 4 — Comprehensive Unit, Integration, & Live TCP E2E Tests
**Commit**: `test(common,execution,e2e): add Phase 3.4b composite ARRAY and STRUCT test suites`

1. Add `tests/unit/p3_4b_composite_type_codec_test.cpp` (register in `CMakeLists.txt`).
2. Add `tests/integration/p3_4b_array_struct_test.cpp` (register in `CMakeLists.txt`).
3. Add `tests/e2e/test_p3_4b_array_struct.py`.
4. Build (0 warnings) and verify 100% pass across all new tests.

---

## Pillar 5 — Independent `pro` Whole-Branch Review, Fixes, Docs, & Final Gate
**Commit**: `fix(...): address Phase 3.4b review findings` + `docs(roadmap,agents): mark Phase 3.4b complete`

1. Dispatch fresh `pro`-model read-only reviewer over `99b39c8..HEAD`.
2. Fix all valid Critical/Important/Minor findings + add `ReviewFindingsRegressionSuite`.
3. Update `AGENTS.md` and roadmap.
4. Run final gate: `cmake --build build -j 4` (0 warnings) + `ctest -LE e2e` (100%) + `ctest -L e2e` (100%).
