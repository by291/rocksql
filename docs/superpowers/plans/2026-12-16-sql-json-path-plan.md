# Stage 3: SQL/JSON Path Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver a PostgreSQL 16/17-compatible SQL/JSON Path engine in RockSQL: first-class non-orderable `TypeId::JSONPATH` (OID `4072`), zero-DOM compiled JSONPath parser/evaluator, `@?`/`@@` operators, all 10 `jsonb_path_*`/`jsonb_path_*_tz` functions with zero-lock `ExpressionState` caching, native GIN pushdown (`jsonb_ops` + `jsonb_path_ops`), and JSONPath structural CBO.

**Architecture:** Self-contained C++20 Lexer/Pratt-Parser/Arena-IR/Zero-DOM Evaluator in `src/common/types/jsonpath_*.{hpp,cpp}` reusing existing `CompiledPosixRegex` (RE2, confined to `common/base/text_utils.cpp`), `common/types/datetime_format.{hpp,cpp}`, `jsonb_internal.hpp` binary views, Stage 2B `GinQueryNode` + `PhysicalGinIndexScan`, and `JsonbColumnStats` CBO. `TypeId::JSONPATH` stores canonical PG JSONPath text on disk/wire while `ExpressionState::jsonpath_cache` (propagated via `FunctionContext`) caches `std::shared_ptr<const CompiledJsonPath>` per expression across chunks.

**Tech Stack:** C++20, Google RE2 (via `CompiledPosixRegex`), RocksDB 4-CF UDT, GoogleTest, `psycopg3` / `pytest`, `scripts/check_layer_deps.py`.

**Spec:** `docs/superpowers/specs/2026-12-16-sql-json-path-design.md`

## Global Constraints

- Zero new dependencies in `vcpkg.json`; `<re2/...>` strictly confined to `src/common/base/text_utils.cpp` (Rule 2ab); `<simdjson.h>` confined to `src/common/types/jsonb_codec.cpp`.
- `sizeof(LogicalType) == 24` must remain unchanged (`tests/unit/vector_type_test.cpp:29`).
- Zero `dynamic_cast`, zero new `thread_local`, zero `std::unordered_*` in `src/optimizer/`, zero `src/` compiler warnings, zero `check_layer_deps.py` errors/cycles, and every new `.cpp` TU `<= 2,500` LOC (target `<= 1,500` LOC).
- Code style: logical blank lines, detailed comments explaining non-obvious invariants, grouped semantic commits (never `phase*` messages or filenames).
- Exact `GinIndexScan` == `SeqScan` error parity when `silent = false` (including `strict` mode, non-predicate `jsonb_path_match`, and `silent IS NULL` -> `EMPTY_MATCH`).

## Review Focus

1. **Silent vs. Error Parity in GIN Pushdown**: `WHERE jsonb_path_exists(doc, 'strict $.a ? (@ == 1)')` (`silent = false`) on a table containing `{"b": 2}` MUST raise `2203A` (not prune row `{"b": 2}` via GIN and return 0 rows), whereas `doc @? 'strict $.a ? (@ == 1)'` (`silent = true`) MUST push down to GIN and return 0 rows cleanly.
2. **JSON `null` 3VL Comparisons**: `null == null` -> `TRUE`, `null == 1` -> `FALSE`, `null != 1` -> `TRUE`, `null < 1` -> `UNKNOWN`, `"1" == 1` -> `UNKNOWN`, `"1" != 1` -> `UNKNOWN`, `[1] == [1]` -> `UNKNOWN`.
3. **Latent Varlen Tuple Packing & Non-Orderable Composites**: `VALUES ('$.a'::jsonpath)` / `SELECT ARRAY['$.a'::jsonpath]` / `ANALYZE` / PAX Columnar on tables with `JSONPATH` columns must never crash `PackVectorTupleToBuffer`, `KeyCodec`, or ZoneMap creation; `JSONPATH[]` and `STRUCT<p: JSONPATH>` must inherit `!IsOrderable()` and `!IsHashable()`.
4. **Timezone Immutability Boundary**: Non-`_tz` functions (`@?`, `@@`, `jsonb_path_*`) are `IMMUTABLE` and MUST reject TZ-naive vs TZ-aware comparisons (`DATE`/`TIMESTAMP` vs `TIMESTAMPTZ`) with `22023`, while `*_tz` functions are `STABLE` and honor `SET TIME ZONE`.
5. **Zero-False-Negative `jsonb_ops` String Equality under `lax`**: `doc @? '$.a ? (@ == "x")'` under `jsonb_ops` MUST match BOTH `{"a": "x"}` (`kValString`) AND `{"a": ["x"]}` (`kKeyOrElemString`) via 2-term `OR(kValString, kKeyOrElemString)`.

---

### Task 1: SQL/JSON SQLSTATEs, RE2 `like_regex` Helper & Shared Datetime Template Parser

**Files:**
- Modify: `src/common/base/status.hpp`
- Modify: `src/common/base/text_utils.hpp`, `src/common/base/text_utils.cpp`
- Create: `src/common/types/datetime_format.hpp`, `src/common/types/datetime_format.cpp`
- Modify: `CMakeLists.txt` (add `datetime_format.cpp` to `rocksql_common`)
- Test: `tests/unit/jsonpath_test.cpp` (initial regex & datetime template tests, registered in `rocksql_storage_txn_tests`)

**Interfaces:**
- Produces:
  - `SqlState` enum values `22030`..`2203G` and `SqlStateCode()` mappings.
  - `text_utils::JsonPathRegexFlag` + `CompiledPosixRegex::CompileJsonPathRegex(std::string_view pattern, uint32_t flags_mask)`.
  - `datetime_fmt::CompiledDatetimeTemplate`, `ParseDatetimeTemplate(std::string_view fmt)`, `ParseDatetimeWithTemplate(std::string_view input, const CompiledDatetimeTemplate& tmpl)`, `ParseAutoIsoDatetime(std::string_view input)`, `FormatJsonPathDatetimeIso(...)`.

- [ ] **Step 1:** Add `22030`..`2203G` SQLSTATEs in `src/common/base/status.hpp`.
- [ ] **Step 2:** Add `JsonPathRegexFlag` and `CompiledPosixRegex::CompileJsonPathRegex` (`i`, `m`, `s`, `q`, `x` with free-spacing stripper, `posix_syntax = false`) in `src/common/base/text_utils.{hpp,cpp}`.
- [ ] **Step 3:** Implement `src/common/types/datetime_format.{hpp,cpp}` supporting ISO auto-detection (`DATE`, `TIMESTAMPTZ`, `TIMESTAMP`, `TIMETZ`, `TIME`) and PG template parsing (`YYYY`, `YY`, `MM`, `MON`/`MONTH`, `DD`, `DDD`, `HH24`/`HH12`/`HH`, `MI`, `SS`, `MS`, `US`, `AM`/`PM`, `TZH`, `TZM`, `OF`, `FM`, `"literal"`, `\`).
- [ ] **Step 4:** Add unit tests in `tests/unit/jsonpath_test.cpp`, register in `CMakeLists.txt`, build & run `./build/rocksql_storage_txn_tests --gtest_filter='JsonPath*'`.
- [ ] **Step 5:** Commit: `feat(common): add SQL/JSON SQLSTATEs, RE2 jsonpath regex flags, and datetime template parser`.

---

### Task 2: SQL/JSON Path Lexer, Parser, Canonical Formatter & Arena-Backed Compiled IR

**Files:**
- Create: `src/common/types/jsonpath.hpp`
- Create: `src/common/types/jsonpath_internal.hpp`
- Create: `src/common/types/jsonpath_parser.cpp`
- Modify: `CMakeLists.txt`, `scripts/check_layer_deps.py` (Rule 2ac allowlists for `jsonpath_internal.hpp` & `jsonb_internal.hpp`)
- Test: `tests/unit/jsonpath_test.cpp`

**Interfaces:**
- Consumes: `CompiledPosixRegex::CompileJsonPathRegex`, `datetime_fmt::ParseDatetimeTemplate`, `SqlState` (`42601`, `22P05`, `2201B`, `22023`, `54000`).
- Produces:
  - `jsonpath::CompiledJsonPath`, `jsonpath::JsonPathCompileCache`, `jsonpath::ParseJsonPath(std::string_view raw)`, `jsonpath::ParseAndCanonicalizeJsonPath(std::string_view raw)`, `jsonpath::FormatCanonicalJsonPath(const CompiledJsonPath& path)`.

- [ ] **Step 1:** Define public API in `src/common/types/jsonpath.hpp` and compact arena IR in `src/common/types/jsonpath_internal.hpp` (`JsonPathNode`, `JsonPathOp`, `JsonPathSubscript`, precompiled `regexes` & `datetime_templates`, `is_predicate_root`, `is_strict`).
- [ ] **Step 2:** Implement full PG 16/17 Lexer + Recursive-Descent / Pratt Parser + canonical PG formatter in `src/common/types/jsonpath_parser.cpp` (modes, `$`/`@`/`$var`/`last`, literals incl. hex/octal/binary/underscore/Unicode escapes, accessors `.key`/`.*`/`.**`/`.**{m to n}`/`[*]`/`[i to j]`/`?(...)`, all 14+ item methods, arithmetic, 3VL predicates, precompiled `like_regex` & `.datetime(template)`, nesting depth cap `256`).
- [ ] **Step 3:** Update `CMakeLists.txt` and `scripts/check_layer_deps.py` Rule 2ac.
- [ ] **Step 4:** Add parser/canonicalization/error unit tests in `tests/unit/jsonpath_test.cpp`, run tests & `python3 scripts/check_layer_deps.py`.
- [ ] **Step 5:** Commit: `feat(jsonpath): add SQL/JSON Path lexer, parser, canonical formatter, and compiled IR`.

---

### Task 3: Zero-DOM Evaluator, Stage-4 Result Protocol & GIN/CBO Extractor

**Files:**
- Create: `src/common/types/jsonpath_eval.cpp`
- Create: `src/common/types/jsonpath_gin.cpp`
- Modify: `CMakeLists.txt`
- Test: `tests/unit/jsonpath_test.cpp`

**Interfaces:**
- Consumes: `CompiledJsonPath`, `jsonb_internal.hpp` (`BinaryObjectView`, `BinaryArrayView`, `ReadBinaryStringView`, `EncodeJsonbNumberCanonical`), `jsonb_utils.hpp`, `jsonb_gin.hpp`, `datetime_format.hpp`, `value_numeric_cast`.
- Produces:
  - `EvalJsonPathExists`, `EvalJsonPathMatch`, `EvalJsonPathQuery`, `EvalJsonPathQueryArray`, `EvalJsonPathQueryFirst` (all backed by `EvalJsonPathCore` returning `JsonPathEvalResult{JsonPathOutcome::FOUND|EMPTY|ERROR, items, status}`).
  - `ExtractJsonPathGinQueryPlan(GinOpClassKind, bool is_match, std::string_view path_text, const Value* vars, bool silent)` and `ExtractJsonPathCboProbes(...)`.

- [ ] **Step 1:** Implement `src/common/types/jsonpath_eval.cpp`: zero-copy `BINARY_SLICE` traversal, `lax` auto-unwrap/auto-wrap vs `strict` `2203*` errors, exact PG `compareItems` 3VL matrix (incl. `null == null` `TRUE`, `null == 1` `FALSE`, `null != 1` `TRUE`, cross-type non-null `UNKNOWN`), existential sequence quantification, exact decimal arithmetic, all 14+ item methods (`.type`, `.size`, `.double`, `.ceiling`, `.floor`, `.abs`, `.keyvalue` with unique `id`, `.datetime` with TZ guard, `.string`, `.bigint`, `.integer`, `.number`, `.boolean`, `.decimal`), early-exit `stop_after_first`, item/depth caps, and cancellation polling.
- [ ] **Step 2:** Implement `src/common/types/jsonpath_gin.cpp`: sound `GinQueryNode` extraction for `jsonb_ops` (incl. `OR(kValString, kKeyOrElemString)` for `lax` string equality) and `jsonb_path_ops` (exact deterministic path leaf hashes through `[*]`/`[i]`), `silent = false` error-parity guard (`strict`, non-predicate `match`, top-level throwing steps -> `FULL_SCAN_REQUIRED`), and `ExtractJsonPathCboProbes`.
- [ ] **Step 3:** Add comprehensive unit tests in `tests/unit/jsonpath_test.cpp` (full `lax`/`strict` matrix, `null` 3VL, `.datetime` TZ vs non-TZ, `like_regex`, all item methods, and GIN soundness matrix with 0 false negatives across 100+ cases).
- [ ] **Step 4:** Build & run `./build/rocksql_storage_txn_tests --gtest_filter='JsonPath*:JsonbGin*'` + `python3 scripts/check_layer_deps.py`.
- [ ] **Step 5:** Commit: `feat(jsonpath): add zero-DOM evaluator, Stage-4 result protocol, and GIN/CBO extractor`.

---

### Task 4: First-Class Non-Orderable `TypeId::JSONPATH` (OID `4072`) & Recursive `IsOrderable()`/`IsHashable()`

**Files:**
- Modify: `src/common/types/type.{hpp,cpp}`, `value.{hpp,cpp}`, `value_compare.cpp`, `composite_codec.cpp`, `jsonb_ops.cpp`, `jsonb_patch.cpp`
- Modify: `src/common/vector/type_traits.hpp`, `vector.{hpp,cpp}`
- Modify: `src/runtime/row_layout.cpp`, `row_layout_codec.cpp` (fix latent Pass-1 varlen bug!)
- Modify: `src/storage/key_codec.cpp`, `scan_predicate.cpp`
- Modify: `src/catalog/catalog_codec.cpp`, `pg_catalog/pg_live_catalog_tables.cpp`, `pg_catalog/pg_formatters.cpp`
- Modify: `src/parser/parse_expr.cpp`, `ast_format.cpp`
- Modify: `src/binder/bind_expr.cpp`, `bind_expr_ops.cpp`, `bind_select.cpp`, `bind_functions.cpp`, `bind_from_join.cpp`, `bind_ddl.cpp`, `bind_ddl_index.cpp`
- Modify: `src/ddl/alter_table_columns.cpp`, `alter_table_executor.cpp`
- Modify: `src/function/builtins/agg_ordered.cpp`
- Modify: `src/execution/tuple_utils.cpp`, `point_executor.cpp`, `runtime_filter.cpp`, `operators/update.cpp`, `operators/values.cpp`, `operators/merge_join.cpp` (fix latent varlen bug!), `operators/index_scan_bounds.cpp`, `operators/hash_join_internal.hpp`, `expr/expr_scalar_helpers.cpp`, `stats/stats_analyzer.cpp`
- Modify: `src/columnar/pax_codec_internal.hpp`, `pax_encoder.cpp`, `pax_segment_writer.cpp`
- Modify: `src/optimizer/analysis/value_domain.cpp`, `predicate_properties.cpp`, `cbo/selectivity_scalar.cpp`, `cbo/selectivity_join_index.cpp`, `physical/physical_ordered_agg.cpp`, `rewrites/constant_folding.cpp`, `plan/explain.cpp`
- Modify: `src/server/wire/pg_wire.cpp`, `copy/copy_jsonl.cpp`
- Test: update `tests/unit/virtual_catalog_test.cpp` (`33 -> 35`) & `tests/sqllogictest/suites/pg_catalog.test` (`4072`/`4073`).

**Interfaces:**
- Produces: `TypeId::JSONPATH`, `LogicalType::IsOrderable()`, `LogicalType::IsHashable()`, `Value::MakeJsonpath`/`GetJsonpath`, `Vector::GetJsonpath`/`SetJsonpath`, PG OID `4072`/`4073`.

- [ ] **Step 1:** Add `TypeId::JSONPATH`, recursive `IsOrderable()` / `IsHashable()`, `Value`/`Vector`/`CompositeCodec`/`JSONB` conversion, and fix `row_layout_codec.cpp` + `merge_join.cpp` varlen bugs.
- [ ] **Step 2:** Wire `pg_catalog` (`4072`/`4073`), `CatalogCodec`, `Parser`, `Wire`, `COPY`, `Columnar` (ZoneMap gated on `IsOrderable()`), `StatsAnalyzer` (`AccumulateSingleColumnValue` gated on `IsOrderable()`), and `Execution` type switches.
- [ ] **Step 3:** Wire centralized `!IsOrderable()` / `!IsHashable()` guards across Binder (`=`, `<`, `IN`, `BETWEEN`, `IS DISTINCT FROM`, `USING`, `ORDER BY`, `GROUP BY`, `DISTINCT`, `UNION`/`INTERSECT`/`EXCEPT`, `WINDOW`), DDL (`PK`, `UNIQUE`, `BTREE`, `ALTER TABLE`), and `MIN`/`MAX`.
- [ ] **Step 4:** Build full workspace (`0` warnings), update `virtual_catalog_test.cpp` & `pg_catalog.test`, run `rocksql_storage_txn_tests`, `rocksql_frontend_opt_tests`, `sqllogictest_suite`, and `check_layer_deps.py`.
- [ ] **Step 5:** Commit: `feat(types): add first-class non-orderable JSONPATH type (OID 4072) and recursive orderability guards`.

---

### Task 5: `@?`/`@@` Operators, All 10 `jsonb_path_*` Builtins & Zero-Lock `ExpressionState` Caching

**Files:**
- Modify: `src/common/base/expr_enums.hpp`, `src/parser/ast.hpp`, `parse_expr.cpp`, `ast_format.cpp`, `src/plan/explain.cpp`
- Modify: `src/binder/bind_expr_ops.cpp`, `predicate_implication.cpp`
- Modify: `src/optimizer/analysis/expr_properties.cpp`, `rewrites/subquery_extract.cpp`, `src/execution/aqe_safety_gates.cpp`
- Modify: `src/function/function_context.hpp`, `src/function/builtins/builtin_registration.hpp`, `src/function/function_registry.cpp`
- Create: `src/function/builtins/jsonpath.cpp`
- Modify: `src/execution/expr/expr_internal.hpp`, `expr_eval_nodes.cpp`, `expr_scalar_helpers.cpp`, `CMakeLists.txt`
- Test: `tests/integration/jsonpath_sql_test.cpp` (registered in `CMakeLists.txt`)

**Interfaces:**
- Produces: `BinaryOp::JSON_PATH_EXISTS` (`@?`), `BinaryOp::JSON_PATH_MATCH` (`@@`), all 10 `jsonb_path_*` / `jsonb_path_*_tz` builtins, `ExpressionState::jsonpath_cache` + `FunctionContext::jsonpath_cache`.

- [ ] **Step 1:** Wire `@?` (`JSON_PATH_EXISTS`) and `@@` (`JSON_PATH_MATCH`) through Parser, Binder (literal coercion to `JSONPATH`, rejecting non-literal `TEXT` column), `BinaryOpMayFault`, `PhysicalExprIsPureAndFaultFree`, `IsStrictBinaryPredicateOp`, and `explain.cpp`.
- [ ] **Step 2:** Add `JsonPathCompileCache jsonpath_cache` to `ExpressionState`, expose pointer on `FunctionContext`, and implement cached `EvalJsonPathBinary` in `expr_eval_nodes.cpp`.
- [ ] **Step 3:** Implement all 10 `jsonb_path_*` / `jsonb_path_*_tz` functions (8 scalars + 2 `TableFunction`s with per-state cache) in `src/function/builtins/jsonpath.cpp` and register them.
- [ ] **Step 4:** Write `tests/integration/jsonpath_sql_test.cpp` covering `JSONPATH` columns, non-orderable/non-hashable rejections (including `JSONPATH[]`), `@?`/`@@`, all 10 functions, `LATERAL jsonb_path_query(...) WITH ORDINALITY`, TZ immutability errors (`22023`) vs `*_tz` `SET TIME ZONE`, prepared `$1` caching, `ANALYZE`, and PAX columnar scans.
- [ ] **Step 5:** Build & run `./build/rocksql_integration_tests --gtest_filter='JsonPath*'` + `check_layer_deps.py`, then commit: `feat(jsonpath): add @?/@@ operators, jsonb_path_* builtins, and ExpressionState compiled cache`.

---

### Task 6: Native GIN Pushdown (`jsonb_ops` + `jsonb_path_ops`) & JSONPath CBO

**Files:**
- Modify: `src/plan/physical_plan.hpp` (`GinScanExpr`: `vars_expr`, `silent_expr`, `default_silent`, `Clone`, `ForEachPhysicalNodeExpr`)
- Modify: `src/execution/operators/gin_index_scan.cpp`, `src/execution/aqe_safety_gates.cpp`
- Modify: `src/binder/predicate_implication.cpp` (`SingleAtomImplies` strict `jsonb_path_exists`/`jsonb_path_match`)
- Modify: `src/optimizer/physical/physical_gin_candidates.cpp`
- Modify: `src/optimizer/cbo/selectivity_internal.hpp`, `selectivity_jsonb.cpp`, `selectivity_extended.cpp` (`case ET::Kind::SCALAR_FUNC:`)
- Test: `tests/integration/jsonpath_gin_cbo_test.cpp` (registered in `CMakeLists.txt`)

- [ ] **Step 1:** Extend `GinScanExpr` (`vars_expr`, `silent_expr`, `default_silent`) and update `PhysicalGinIndexScan::EvalGinScanExpr` to call `jsonpath::ExtractJsonPathGinQueryPlan` with exact `NULL -> EMPTY_MATCH` and `silent = false` error-parity rules.
- [ ] **Step 2:** Extend `physical_gin_candidates.cpp` (`MatchGinLeaf`, `SummarizeStaticPlan`, `LowerGinMatchTree`) for `@?`, `@@`, and 2–4 arg `jsonb_path_exists`/`jsonb_path_match` (plain, expression, and partial GIN indexes).
- [ ] **Step 3:** Wire `@?`/`@@` into `TryEstimateJsonbOpSelectivity` and `jsonb_path_exists[_tz]`/`jsonb_path_match[_tz]` into `TryEstimateJsonbFuncSelectivity` via `EstimateSelectivityT(SCALAR_FUNC)`.
- [ ] **Step 4:** Write `tests/integration/jsonpath_gin_cbo_test.cpp` covering differential `GinIndexScan` vs `SeqScan` parity (`jsonb_ops`, `jsonb_path_ops`, `lax` string `{"a":"x"}` vs `{"a":["x"]}`, `strict` + `silent=false` `2203A` error parity, `silent=NULL` -> 0 rows, expression/partial GIN, dynamic `$1` `path` & `vars`, CBO rare vs frequent crossover, `REPEATABLE READ` & `SERIALIZABLE` SSI).
- [ ] **Step 5:** Build & run `./build/rocksql_integration_tests --gtest_filter='JsonPath*:JsonbGin*'` + `check_layer_deps.py`, then commit: `feat(optimizer): add JSONPath GIN pushdown and structural CBO selectivity`.

---

### Task 7: Live Wire E2E, SQL Reference, Full Regression, ASan+UBSan & Independent Whole-Branch Review

**Files:**
- Create: `tests/e2e/test_jsonpath.py`
- Modify: `docs/query/sql-reference.md`

- [ ] **Step 1:** Write `tests/e2e/test_jsonpath.py` testing `jsonpath` columns, `pg_type` OID `4072`, `@?`/`@@`, all `jsonb_path_*` / `*_tz`, `LATERAL jsonb_path_query WITH ORDINALITY`, `EXPLAIN` GIN pushdown vs `SeqScan` CBO crossover, prepared `$1` queries, and exact wire SQLSTATEs.
- [ ] **Step 2:** Document `JSONPATH` type, `@?`/`@@`, `jsonb_path_*` / `*_tz`, and GIN pushdown in `docs/query/sql-reference.md`, and commit: `test(jsonpath): add Stage 3 live wire E2E coverage and update SQL reference`.
- [ ] **Step 3:** Run full verification: `python3 scripts/check_layer_deps.py`, full `ctest --test-dir build --output-on-failure` (plus unsandboxed `AsioServerTest`), `./.venv/bin/pytest tests/e2e/test_jsonpath.py tests/e2e/test_document_indexing.py -v`, and `build-asan/` ASan+UBSan suites.
- [ ] **Step 4:** Dispatch independent whole-branch code review (`research`, `Model: "pro"`) across `4cdd18d..HEAD`; fix every Critical/Important finding via TDD, re-verify, and commit hardening fixes cleanly.
