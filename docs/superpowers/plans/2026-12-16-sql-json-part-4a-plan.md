# Stage 4 (Part 4A) SQL/JSON Standard Expressions & Aggregates Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement PostgreSQL 17/18 standard SQL/JSON query functions (`JSON_EXISTS`, `JSON_VALUE`, `JSON_QUERY`), constructors (`JSON_OBJECT`, `JSON_ARRAY`, `JSON_ARRAY(SELECT ...)`, `JSON(...)`, `JSON_SCALAR`, `JSON_SERIALIZE`), `IS JSON` `BYTEA`/DDL hardening, and SQL/JSON aggregates (`JSON_OBJECTAGG`, `JSON_ARRAYAGG`) backed by general spill-safe per-aggregate `ORDER BY` (`OrderedAggTracker`), while preserving RockSQL's zero-DOM architecture and 19-module compile firewall.

**Architecture:** `JSON_EXISTS`/`JSON_VALUE`/`JSON_QUERY` compile into a first-class `ast::JsonQueryExpr` -> `BoundJsonExpr` -> `PhysicalJsonExpr` node evaluated lazily in `expr_eval_json.cpp` with `ExpressionState::jsonpath_cache` and row-masked `DEFAULT <expr>` evaluation, plus native GIN pushdown & CBO selectivity for `JSON_EXISTS`. Constructors preserve exact AST syntax for `ast::FormatExpr` DDL persistence and lower cleanly to internal builtins (`sql_json.cpp`) or `SubqueryKind::JSON_ARRAY`. `JSON_ARRAYAGG` and `JSON_OBJECTAGG` build on `AggregateExecSpec::{agg_flags, timezone}` and a general single-FD external K-way merge `OrderedAggTracker` across `HashAgg` and `StreamAgg`.

**Tech Stack:** C++20, `libpg_query` (PG 18.4, already compiled in), `simdjson` (confined to `jsonb_codec.cpp`), Stage 3 `CompiledJsonPath` & `EvalJsonPathQueryCore`, RockSQL `SpillStream` / `TupleDataCollection`, GoogleTest, `pytest` + `psycopg3`. Zero new third-party dependencies.

**Spec:** `docs/superpowers/specs/2026-12-16-sql-json-part-4a-design.md`

## Global Constraints

- Zero new entries in `vcpkg.json`; zero `TypeId::JSON` (omitted `RETURNING` defaults to `JSONB` for JSON-returning constructs and `TEXT` for `JSON_VALUE`/`JSON_SERIALIZE`; explicit `RETURNING json` fails with `0A000`).
- Zero `src/` compiler warnings (`-Wall -Wextra -Wpedantic`), `.clang-format` clean, logical blank lines and detailed comments.
- `python3 scripts/check_layer_deps.py` must pass with 0 errors, 0 cycles, 0 new `thread_local`, 0 `dynamic_cast`, and every new or modified `.cpp` TU `<= 2,500` LOC.
- Grouped semantic commits only (no `phase*` commit messages or test filenames).
- Strict TDD per task: write failing test, verify failure, implement minimal clean code, verify pass + firewall + zero warnings, commit.

## Review Focus

1. **Untaken `DEFAULT <expr>` side-effect / fault isolation**: `JSON_VALUE(doc, '$.a' DEFAULT (1/0) ON EMPTY)` and mixed-chunk batches where only some rows hit `EMPTY` or `ERROR` must never evaluate `DEFAULT` on rows that produced a value (pinned in Task 4).
2. **Malformed `TEXT`/`BYTEA` `context_item` vs path/cast errors**: Invalid JSON in `context_item` raises `22032` unconditionally (not caught by `ON ERROR`), whereas path/multiplicity/scalar/cast errors inside `JSON_VALUE`/`JSON_QUERY` route to `ON ERROR` and `NULL` `context_item`/`path_expr` returns SQL `NULL` without invoking `ON EMPTY`/`ON ERROR` (pinned in Task 4).
3. **`JSON_QUERY` `null` preservation vs `JSON_VALUE` `null` mapping**: `JSON_QUERY('{"a":null}'::jsonb, '$.a' RETURNING jsonb)` returns `'null'::jsonb` (NOT SQL `NULL`), while `JSON_VALUE('{"a":null}'::jsonb, '$.a' RETURNING jsonb)` returns SQL `NULL` without triggering `ON EMPTY`/`ON ERROR` (pinned in Task 1 & Task 4).
4. **Ungrouped, skewed, and `StreamAgg` `ORDER BY` aggregate spilling under tight `work_mem`**: `SELECT JSON_ARRAYAGG(v ORDER BY k) FROM big_tbl` and skewed single groups must spill via `OrderedAggTracker`'s single-FD `SpillStream` and produce exact stable-sorted output without OOM or FD exhaustion (pinned in Task 6).
5. **`IS JSON`, `JSON_VALUE`, `JSON_EXISTS`, and `JSON_OBJECT` persistence through `ast::FormatExpr`**: `CHECK (doc IS JSON WITH UNIQUE KEYS)`, `GENERATED ALWAYS AS (JSON_VALUE(...)) STORED`, `DEFAULT JSON_OBJECT(...)`, and expression/partial indexes must serialize and re-parse losslessly across database restart, while `TIMESTAMPTZ`/`.datetime()` variants are rejected with `42P17` / `INVALID_OBJECT_DEFINITION` (pinned in Tasks 2, 3, 4).

---

### Task 1: Shared SQL/JSON Enums, Unique-Key Codec, Zero-DOM Builders & Conversion Kernel (`src/common/`)

**Files:**
- Modify: `src/common/base/expr_enums.hpp:83-94`
- Modify: `src/common/types/jsonb_utils.hpp`
- Modify: `src/common/types/jsonb_codec.cpp`
- Create: `src/common/types/sql_json_convert.hpp`
- Create: `src/common/types/sql_json_convert.cpp`
- Modify: `CMakeLists.txt:137-156, 630-657`
- Modify: `scripts/check_layer_deps.py:216-222`
- Create: `tests/unit/sql_json_test.cpp`

**Interfaces:**
- Consumes: `jsonb::ValidateJsonText`, `jsonb::ParseTextToBinary`, `jsonb::ValueToJsonbBinary`, `jsonb::ConvertJsonbSliceToValue`, `jsonpath::JsonPathQueryResult`
- Produces:
  - `rocksql::JsonQueryOp`, `JsonBehaviorKind`, `JsonWrapperKind`, `JsonQuotesKind`, `JsonFormatKind`, `SubqueryKind::JSON_ARRAY` (`common/base/expr_enums.hpp`)
  - `jsonb::ParseTextToBinary(std::string_view text, bool check_unique_keys)`
  - `jsonb::ValidateUtf8Bytes(std::string_view bytes)`
  - `jsonb::BuildBinaryJsonbObject(std::span<const std::pair<std::string_view, std::string_view>> entries, bool check_unique_keys)`
  - `jsonb::BuildBinaryJsonbArray(std::span<const std::string_view> elems)`
  - `sql_json::CoerceJsonInputToBinary(const Value&, JsonFormatKind, bool check_unique_keys, bool is_context_item, const TimeZoneSpec*)`
  - `sql_json::ConvertBinaryJsonbToReturning(std::string_view bin, const LogicalType& target)`
  - `sql_json::SqlJsonStepOutcome`, `sql_json::SqlJsonEvalStep`, `sql_json::ConvertJsonValueResult(...)`, `sql_json::ConvertJsonQueryResult(...)`

- [ ] **Step 1: Add `tests/unit/sql_json_test.cpp` and register in `CMakeLists.txt` (RED)**
  Write unit tests exercising `ParseTextToBinary(..., true)` duplicate keys (`22030`), `ValidateUtf8Bytes` invalid UTF-8 / embedded NUL, `BuildBinaryJsonbObject` (last-wins vs `unique_keys=true` `22030`), `BuildBinaryJsonbArray`, `ConvertJsonValueResult` (singleton scalar, JSON `null` -> SQL `NULL`, empty -> `EMPTY`, multi-item -> `22034`, container -> `2203F`, cast error -> `ERROR`), and `ConvertJsonQueryResult` (`NONE`/`CONDITIONAL`/`UNCONDITIONAL` × 0/1/N items × `null` stays `'null'::jsonb` × `KEEP`/`OMIT QUOTES` × `TEXT`/`BYTEA`/`INT4[]`).
- [ ] **Step 2: Run build to verify RED**
  Run: `cmake --build build --target rocksql_storage_txn_tests -j8` -> Expected: compile error (missing symbols/headers).
- [ ] **Step 3: Implement enums, unique-key codec, zero-DOM builders, and `sql_json_convert.{hpp,cpp}`**
  Update `expr_enums.hpp`, `jsonb_utils.hpp`, `jsonb_codec.cpp`, create `sql_json_convert.{hpp,cpp}`, register in `CMakeLists.txt` (`rocksql_common`), and extend `scripts/check_layer_deps.py:216-222` to allow `sql_json_convert.cpp` to include `common/types/jsonb_internal.hpp`.
- [ ] **Step 4: Build, run unit tests & check firewall (GREEN)**
  Run: `cmake --build build --target rocksql_storage_txn_tests -j8 && ./build/rocksql_storage_txn_tests --gtest_filter='SqlJson*:JsonPath*:Jsonb*' && python3 scripts/check_layer_deps.py`
  Expected: 0 `src/` warnings, all tests PASS, firewall PASS.
- [ ] **Step 5: Commit**
  `git commit -m "feat(common): add SQL/JSON shared enums, unique-key codec, and value/query conversion kernel"`

---

### Task 2: Parser AST Nodes, PG 17/18 SQL/JSON Parser, Canonical Deparser & `IS JSON` Hardening (`src/parser/` + `src/function/builtins/jsonb.cpp`)

**Files:**
- Modify: `src/parser/ast.hpp:83-109, 401-425` (add `ExprKind::{JSON_QUERY, JSON_OBJECT, JSON_ARRAY, JSON_PARSE, JSON_SCALAR, JSON_SERIALIZE, JSON_IS_PREDICATE, JSON_OBJECTAGG, JSON_ARRAYAGG}`, `ast::SubqueryKind::JSON_ARRAY`, `FuncCallExpr::agg_order`, and the new AST structs)
- Modify: `src/parser/ast_visitor.hpp:69-167`
- Modify: `src/parser/parser_internal.hpp`
- Create: `src/parser/parse_json.cpp`
- Modify: `src/parser/parse_expr.cpp:1116, 2023-2190, 2309-2317`
- Modify: `src/parser/ast_format.cpp:442-825`
- Modify: `src/binder/bind_expr.cpp:1306-1402` (wire `JSON_IS_PREDICATE` cleanly right away + clear `0A000` stubs for Task 3/4/6 nodes until wired)
- Modify: `src/function/builtins/jsonb.cpp` (extend `__is_json` to accept UTF-8 `BYTEA`, returning `false` on invalid UTF-8/JSON)
- Modify: `CMakeLists.txt:465-471, rocksql_frontend_opt_tests`
- Create: `tests/unit/sql_json_parser_test.cpp`

**Interfaces:**
- Consumes: Task 1 `JsonQueryOp`, `JsonBehaviorKind`, `JsonWrapperKind`, `JsonQuotesKind`, `JsonFormatKind`, `SubqueryKind::JSON_ARRAY`, `jsonb::ValidateUtf8Bytes`
- Produces:
  - `ast::JsonQueryExpr`, `ast::JsonObjectExpr`, `ast::JsonArrayExpr`, `ast::JsonParseExpr`, `ast::JsonScalarExpr`, `ast::JsonSerializeExpr`, `ast::JsonIsPredicateExpr`, `ast::JsonObjectAggExpr`, `ast::JsonArrayAggExpr`, `ast::FuncCallExpr::agg_order`, `ast::SubqueryExpr::json_*`
  - `parser_detail::ParseJson*` helpers in `src/parser/parse_json.cpp` (reused by Part 4B `JSON_TABLE`!)
  - Canonical `ast::FormatExpr` round-trip for every Part 4A AST node + `IS [NOT] JSON` + aggregate `ORDER BY`

- [ ] **Step 1: Add `tests/unit/sql_json_parser_test.cpp` (RED)**
  Test parsing + `ast::FormatExpr` -> `Parser::ParseExpr` lossless round-trip for `JSON_EXISTS`, `JSON_VALUE`, `JSON_QUERY` (with `PASSING`, `RETURNING`, `WRAPPER`, `QUOTES`, `ON EMPTY`/`ON ERROR`), `JSON_OBJECT`, `JSON_ARRAY` (value & subquery), `JSON(...)`, `JSON_SCALAR`, `JSON_SERIALIZE`, `IS [NOT] JSON [VALUE|OBJECT|ARRAY|SCALAR] [WITH UNIQUE KEYS]`, `JSON_OBJECTAGG`, `JSON_ARRAYAGG`, and `array_agg(x ORDER BY y DESC NULLS FIRST)`; plus rejections (`RETURNING json` -> `0A000`, `UTF16` -> `0A000`, `OMIT QUOTES` + `WITH WRAPPER` -> `42601`, duplicate `PASSING` var -> `42601`, `JSON_ARRAYAGG(...) OVER ()` -> `0A000`).
- [ ] **Step 2: Run build to verify RED**
  Run: `cmake --build build --target rocksql_frontend_opt_tests -j8` -> Expected: compile error.
- [ ] **Step 3: Implement `ast.hpp`, `parse_json.cpp`, `ast_visitor.hpp`, `parse_expr.cpp`, `ast_format.cpp`, `__is_json` `BYTEA` support**
- [ ] **Step 4: Build & run parser/frontend tests + firewall (GREEN)**
  Run: `cmake --build build --target rocksql_frontend_opt_tests rocksql_integration_tests -j8 && ./build/rocksql_frontend_opt_tests --gtest_filter='SqlJsonParser*:ParserTest.*' && python3 scripts/check_layer_deps.py`
  Expected: 0 `src/` warnings, all tests PASS, firewall PASS.
- [ ] **Step 5: Commit**
  `git commit -m "feat(parser): add PG 17 SQL/JSON AST nodes, parser, canonical deparser, and IS JSON hardening"`

---

### Task 3: SQL/JSON Constructors (`sql_json.cpp`), `SubqueryKind::JSON_ARRAY`, and `IS JSON` DDL/Execution

**Files:**
- Create: `src/function/builtins/sql_json.cpp` (`__sql_json_object`, `__sql_json_array`, `__sql_json_parse`, `__sql_json_scalar`, `__sql_json_serialize`)
- Modify: `src/function/builtins/builtin_registration.hpp`
- Modify: `src/function/function_registry.cpp:42-63`
- Modify: `src/binder/binder_internal.hpp`
- Create: `src/binder/bind_json.cpp` (bind `JSON_OBJECT`, `JSON_ARRAY`, `JSON_PARSE`, `JSON_SCALAR`, `JSON_SERIALIZE`, `JSON_IS_PREDICATE`, plus `JSON_ARRAY(SELECT ...)`)
- Modify: `src/binder/bound_expr.hpp` (add `json_absent_on_null`, `json_elem_format` fields on `BoundSubqueryExpr`)
- Modify: `src/binder/bound_expr_utils.cpp`, `src/binder/bind_expr.cpp:395-435, 1306-1402`, `src/binder/bind_select.cpp:1454-1485`, `src/binder/expr_immutability.cpp` (TZ immutability checks on `__sql_json_*`)
- Modify: `src/plan/physical_expr.hpp`, `src/plan/physical_expr.cpp`, `src/plan/explain.cpp:346-370`
- Modify: `src/optimizer/physical/physical_expr_lowering.cpp`, `src/optimizer/rewrites/subquery_extract.cpp:270, 623`, `src/optimizer/analysis/expr_properties.cpp`
- Modify: `src/execution/expr/subquery_executor.cpp:66-199, 498-499, 583-595`
- Modify: `CMakeLists.txt`, `tests/unit/function_registry_test.cpp:54, 383`
- Create: `tests/integration/sql_json_test.cpp`

**Interfaces:**
- Consumes: Task 1 `CoerceJsonInputToBinary`, `BuildBinaryJsonbObject`, `BuildBinaryJsonbArray`, `ConvertBinaryJsonbToReturning`, Task 2 AST nodes
- Produces:
  - Internal builtins `__sql_json_object`, `__sql_json_array`, `__sql_json_parse`, `__sql_json_scalar`, `__sql_json_serialize`
  - End-to-end `SubqueryKind::JSON_ARRAY` (uncorrelated `InitPlan` + correlated `SubPlan`)
  - Working `CHECK (doc IS JSON ...)`, `DEFAULT JSON_OBJECT(...)`, `GENERATED ALWAYS AS (JSON_OBJECT(...)) STORED`, partial index `WHERE (doc IS JSON)`

- [ ] **Step 1: Add constructor & `IS JSON` DDL tests to `tests/integration/sql_json_test.cpp` (RED)**
  Cover `JSON_OBJECT` (`NULL`/`ABSENT ON NULL`, `WITH`/`WITHOUT UNIQUE KEYS` -> `22030`, NULL key -> `22004`, `FORMAT JSON`, empty `{}`), `JSON_ARRAY` (default `ABSENT ON NULL` vs `NULL ON NULL`, `FORMAT JSON`, `RETURNING text`/`bytea`), `JSON_ARRAY(SELECT ...)` (uncorrelated & correlated, empty `[]`, `ABSENT`/`NULL ON NULL`, `FORMAT JSON`, multi-column rejection), `JSON(...)` (`WITH UNIQUE KEYS` -> `22030`, `BYTEA`), `JSON_SCALAR` (`NULL` -> SQL `NULL`), `JSON_SERIALIZE` (`TEXT`/`BYTEA`), `IS JSON` on `BYTEA` + `CHECK` / partial index round-trip across DB reopen, and `TIMESTAMPTZ` immutability rejection (`42P17` / `INVALID_OBJECT_DEFINITION`).
- [ ] **Step 2: Run build/test to verify RED**
  Run: `cmake --build build --target rocksql_integration_tests -j8 && ./build/rocksql_integration_tests --gtest_filter='SqlJsonTest.*'` -> Expected: FAIL (`0A000` unimplemented).
- [ ] **Step 3: Implement `sql_json.cpp`, `bind_json.cpp`, `SubqueryKind::JSON_ARRAY` end-to-end, and immutability checks**
- [ ] **Step 4: Build & verify tests + `FunctionRegistryTest` + firewall (GREEN)**
  Run: `cmake --build build --target rocksql_frontend_opt_tests rocksql_integration_tests -j8 && ./build/rocksql_frontend_opt_tests --gtest_filter='FunctionRegistryTest.*' && ./build/rocksql_integration_tests --gtest_filter='SqlJsonTest.*' && python3 scripts/check_layer_deps.py`
  Expected: 0 `src/` warnings, all tests PASS, firewall PASS.
- [ ] **Step 5: Commit**
  `git commit -m "feat(sql-json): add SQL/JSON constructors, JSON_ARRAY subquery, and IS JSON DDL support"`

---

### Task 4: First-Class `BoundJsonExpr` / `PhysicalJsonExpr` (`JSON_EXISTS`, `JSON_VALUE`, `JSON_QUERY`) with Lazy `DEFAULT` Evaluation

**Files:**
- Modify: `src/binder/bound_expr.hpp` (`BoundExprKind::JSON_EXPR`, `BoundJsonPassingArg`, `BoundJsonExpr`)
- Modify: `src/binder/bound_expr_visitor.hpp`, `src/binder/bound_expr_utils.cpp`, `src/binder/binder.cpp`, `src/binder/expr_canonicalizer.cpp`, `src/binder/expr_immutability.cpp`, `src/binder/predicate_implication.cpp`, `src/binder/bind_json.cpp`, `src/binder/bind_expr.cpp`
- Modify: `src/plan/physical_expr.hpp` (`PhysicalExprKind::JSON_EXPR`, `PhysicalJsonPassingArg`, `PhysicalJsonExpr`), `src/plan/physical_expr_visitor.hpp`, `src/plan/physical_expr.cpp`, `src/plan/explain.cpp`
- Modify: `src/optimizer/` (all 12 `BoundExprKind`/`PhysicalExprKind` switches: `physical_expr_lowering.cpp`, `constant_folding.cpp`, `subquery_extract.cpp`, `index_selection.cpp`, `inlj_selection.cpp`, `point_planner.cpp`, `expr_properties.cpp`, `predicate_properties.cpp`, `selectivity_extended.cpp`, `constraint_rewrites_check.cpp`, `eager_aggregation.cpp`, `outer_join_simplify.cpp`, `predicate_pushdown.cpp`)
- Create: `src/execution/expr/expr_eval_json.cpp`
- Modify: `src/execution/expr/expr_internal.hpp`, `src/execution/expr/expr_eval_nodes.cpp`, `src/execution/expression_executor.cpp`, `src/execution/operators/seq_scan.cpp`, `src/execution/point_executor.cpp`
- Modify: `CMakeLists.txt`
- Modify: `tests/integration/sql_json_test.cpp`

**Interfaces:**
- Consumes: Task 1 `ConvertJsonValueResult`, `ConvertJsonQueryResult`, `CoerceJsonInputToBinary`, `BuildBinaryJsonbObject`, Stage 3 `EvalJsonPathExists` / `EvalJsonPathQueryCore` / `ExpressionState::jsonpath_cache`, Task 2 `ast::JsonQueryExpr`
- Produces:
  - First-class `BoundJsonExpr` / `PhysicalJsonExpr` with lazy row-masked `on_empty_expr` / `on_error_expr` evaluation, `ExpressionState::jsonpath_cache` reuse, DDL/index immutability validation, and `EXPLAIN` formatting

- [ ] **Step 1: Add `JSON_EXISTS` / `JSON_VALUE` / `JSON_QUERY` integration tests to `tests/integration/sql_json_test.cpp` (RED)**
  Cover all three functions, `PASSING` (constants, columns, `$1` params, `FORMAT JSON`), PG 17 superset `path_expr` (literals, `$1` OID `4072`, `jsonpath` columns), `WRAPPER` (`NONE`/`CONDITIONAL`/`UNCONDITIONAL`), `QUOTES` (`KEEP`/`OMIT`, rejecting `OMIT QUOTES` on `RETURNING jsonb`), JSON `null` semantics (`JSON_VALUE` -> SQL `NULL`, `JSON_QUERY RETURNING jsonb` -> `'null'::jsonb`), **lazy `DEFAULT (1/0)`** on untaken vs mixed chunks, malformed `TEXT FORMAT JSON` context (`22032` NOT caught by `ON ERROR`), `GENERATED STORED` + expression B-Tree index + `CHECK` persistence across DB reopen, and `TIMESTAMPTZ`/`.datetime()` immutability rejection (`42P17`).
- [ ] **Step 2: Run test to verify RED**
  Run: `cmake --build build --target rocksql_integration_tests -j8 && ./build/rocksql_integration_tests --gtest_filter='SqlJsonTest.*'` -> Expected: FAIL (`0A000`).
- [ ] **Step 3: Implement `BoundJsonExpr` / `PhysicalJsonExpr` across binder, plan, optimizer, and `expr_eval_json.cpp`**
- [ ] **Step 4: Build full release & run tests + firewall (GREEN)**
  Run: `cmake --build build -j8 && ./build/rocksql_frontend_opt_tests && ./build/rocksql_integration_tests --gtest_filter='SqlJson*:JsonPath*' && python3 scripts/check_layer_deps.py`
  Expected: 0 `src/` warnings across all targets, all tests PASS, firewall PASS.
- [ ] **Step 5: Commit**
  `git commit -m "feat(sql-json): add first-class BoundJsonExpr/PhysicalJsonExpr for JSON_EXISTS, JSON_VALUE, and JSON_QUERY"`

---

### Task 5: `JSON_EXISTS` Native GIN Pushdown (`jsonb_ops` & `jsonb_path_ops`, with `PASSING`) & CBO Selectivity

**Files:**
- Modify: `src/optimizer/physical/physical_gin_candidates.cpp` (`MatchGinLeaf` for `BoundJsonExpr(op = EXISTS)` with scan-invariant `path_expr` & `passing`, `on_error` in `{FALSE_VAL, UNKNOWN_VAL, ERROR_VAL}`, synthesizing `vars_expr` via `__sql_json_object` when `passing` is non-empty)
- Modify: `src/optimizer/cbo/selectivity_jsonb.cpp` (`EstimateJsonbSelectivity` hook for `BoundJsonExpr(op = EXISTS)`)
- Modify: `src/optimizer/cbo/selectivity_extended.cpp` (wire `BoundExprKind::JSON_EXPR` into `selectivity_jsonb.cpp`)
- Modify: `tests/integration/jsonpath_gin_cbo_test.cpp`

**Interfaces:**
- Consumes: Task 4 `BoundJsonExpr`, Task 3 `__sql_json_object`, Stage 3 `ExtractJsonPathGinQueryPlan` & `ExtractJsonPathCboProbes` & `GinScanExpr`
- Produces: Native GIN acceleration and ANALYZE-driven rare/common CBO crossover for `WHERE JSON_EXISTS(doc, ... [PASSING ...])`

- [ ] **Step 1: Add `JSON_EXISTS` GIN pushdown & CBO tests to `tests/integration/jsonpath_gin_cbo_test.cpp` (RED)**
  Verify `EXPLAIN` picks `GinIndexScan` for `WHERE JSON_EXISTS(doc, '$.items[*] ? (@.sku == "RARE")')` and `WHERE JSON_EXISTS(doc, '$.items[*] ? (@.sku == $s)' PASSING $1 AS s)` on both `jsonb_ops` and `jsonb_path_ops`, picks `SeqScan` on common (`99%`) paths, and falls back safely for `TRUE ON ERROR` and `strict` + `ERROR ON ERROR` (preserving exact `2203A` parity).
- [ ] **Step 2: Run test to verify RED**
  Run: `cmake --build build --target rocksql_integration_tests -j8 && ./build/rocksql_integration_tests --gtest_filter='JsonPathGinCboTest.*'` -> Expected: FAIL (`SeqScan` instead of `GinIndexScan`).
- [ ] **Step 3: Wire `BoundJsonExpr(EXISTS)` into `physical_gin_candidates.cpp`, `selectivity_jsonb.cpp`, and `selectivity_extended.cpp`**
- [ ] **Step 4: Build & verify tests + firewall (GREEN)**
  Run: `cmake --build build --target rocksql_integration_tests -j8 && ./build/rocksql_integration_tests --gtest_filter='JsonPathGinCboTest.*' && python3 scripts/check_layer_deps.py`
  Expected: 0 `src/` warnings, all tests PASS, firewall PASS.
- [ ] **Step 5: Commit**
  `git commit -m "feat(optimizer): add GIN index pushdown and CBO selectivity for JSON_EXISTS"`

---

### Task 6: General Per-Aggregate `ORDER BY`, `OrderedAggTracker` External Spill, `AggregateExecSpec::timezone`, and `JSON_ARRAYAGG` / `JSON_OBJECTAGG`

**Files:**
- Modify: `src/function/aggregate_function.hpp:58-66` (add `uint32_t agg_flags = 0;`, `bool has_order_by = false;`, `const TimeZoneSpec* timezone = nullptr;`)
- Create: `src/function/builtins/agg_sql_json.cpp` (`__sql_json_arrayagg`, `__sql_json_objectagg` — spillable zero-DOM accumulators, `ABSENT`/`NULL ON NULL`, `WITH`/`WITHOUT UNIQUE KEYS` -> `22030`, NULL key -> `22004`, empty -> SQL `NULL`, `FORMAT JSON`, `RETURNING jsonb|text|bytea`)
- Modify: `src/function/builtins/agg_jsonb.cpp` (pass `spec.timezone` to `ValueToJsonbBinary`)
- Modify: `src/function/builtins/builtin_registration.hpp`, `src/function/function_registry.cpp`
- Modify: `src/binder/bound_expr.hpp:452-490`, `src/binder/bound_expr_visitor.hpp`, `src/binder/bound_expr_utils.cpp`, `src/binder/bind_agg.cpp`, `src/binder/bind_json.cpp`, `src/binder/bind_expr.cpp`
- Modify: `src/plan/physical_expr.hpp:402-437`, `src/plan/physical_plan.hpp:1630-1650`, `src/plan/explain.cpp:395-405`
- Modify: `src/optimizer/physical/physical_expr_lowering.cpp:577`, `src/optimizer/physical/physical_ordered_agg.cpp:96,171,258`, `src/optimizer/cbo/cost_model_logical.cpp:138-150`, `src/optimizer/cbo/cost_model_physical.cpp:1733`, `src/optimizer/rewrites/eager_aggregation.cpp:288`
- Create: `src/execution/operators/ordered_agg_tracker.hpp`
- Create: `src/execution/operators/ordered_agg_tracker.cpp` (single-FD `SpillStream` + `(group_id, sort_keys..., seq_no)` bounded-fan-in K-way merge, supporting optional `is_distinct` adjacent dedup)
- Modify: `src/execution/operators/hash_agg_distinct_operators.hpp`, `src/execution/operators/hash_agg_internal.hpp`, `src/execution/operators/hash_agg_state.cpp`, `src/execution/operators/hash_agg_sink.cpp`, `src/execution/operators/hash_agg_source.cpp`, `src/execution/operators/stream_agg_distinct_operators.hpp`, `src/execution/operators/stream_agg.cpp`, `src/execution/operators/window.cpp`
- Modify: `CMakeLists.txt`, `tests/unit/agg_table_registry_test.cpp:339`, `tests/integration/sql_json_test.cpp`

**Interfaces:**
- Consumes: Task 1 `CoerceJsonInputToBinary`, `BuildBinaryJsonbObject`, `BuildBinaryJsonbArray`, `ConvertBinaryJsonbToReturning`, Task 2 `ast::JsonArrayAggExpr`, `ast::JsonObjectAggExpr`, `ast::FuncCallExpr::agg_order`, RockSQL `SpillStream` & `TupleDataCollection`
- Produces:
  - General per-aggregate `ORDER BY` across `HashAgg` and `StreamAgg` with `work_mem`-bounded `OrderedAggTracker` external K-way merge
  - `JSON_ARRAYAGG` and `JSON_OBJECTAGG` with `ORDER BY`, `FILTER`, `ABSENT/NULL ON NULL`, `WITH/WITHOUT UNIQUE KEYS`, `FORMAT JSON`, `RETURNING`, and session `TimeZone` awareness

- [ ] **Step 1: Add aggregate & `ORDER BY` + tight-`work_mem` spill integration tests to `tests/integration/sql_json_test.cpp` (RED)**
  Cover `JSON_ARRAYAGG` (default `ABSENT ON NULL`, `NULL ON NULL`, `ORDER BY` ASC/DESC/NULLS FIRST/LAST, `FILTER`, empty/all-NULL -> SQL `NULL`, `FORMAT JSON`, `RETURNING text`/`bytea`), `JSON_OBJECTAGG` (default `NULL ON NULL`, `ABSENT ON NULL`, `WITH UNIQUE KEYS` -> `22030`, NULL key -> `22004`, `ORDER BY` deterministic last-wins, `FILTER`, empty -> SQL `NULL`), `SET TimeZone = 'Asia/Shanghai'` on `TIMESTAMPTZ`, general `array_agg(x ORDER BY y DESC)` / `string_agg(s, ',' ORDER BY k)` / `array_agg(DISTINCT x ORDER BY x DESC)`, `ORDER BY jsonpath` rejection (`42883`), `OVER ()` rejection (`0A000`), and **tight `work_mem` external spill** for (a) ungrouped `SELECT JSON_ARRAYAGG(v ORDER BY k)` over 10,000+ rows, (b) skewed grouped `HashAgg`, and (c) index-ordered `StreamAgg`!
- [ ] **Step 2: Run test to verify RED**
  Run: `cmake --build build --target rocksql_integration_tests -j8 && ./build/rocksql_integration_tests --gtest_filter='SqlJsonTest.*'` -> Expected: FAIL.
- [ ] **Step 3: Implement `OrderedAggTracker`, `AggregateExecSpec` upgrades, `HashAgg`/`StreamAgg` ordered integration, and `agg_sql_json.cpp`**
- [ ] **Step 4: Build & verify all unit/integration tests + `AggTableRegistryTest` + firewall (GREEN)**
  Run: `cmake --build build -j8 && ./build/rocksql_frontend_opt_tests && ./build/rocksql_integration_tests --gtest_filter='SqlJson*:HashAgg*:StreamAgg*' && python3 scripts/check_layer_deps.py`
  Expected: 0 `src/` warnings, all tests PASS, firewall PASS.
- [ ] **Step 5: Commit**
  Split cleanly into 2 logical commits if large:
  - `feat(execution): add general per-aggregate ORDER BY with spillable OrderedAggTracker`
  - `feat(sql-json): add JSON_ARRAYAGG and JSON_OBJECTAGG aggregates with timezone support`

---

### Task 7: Live Wire E2E Tests, Documentation, Full Verification & Independent Whole-Branch Code Review

**Files:**
- Create: `tests/e2e/test_sql_json.py`
- Modify: `docs/query/sql-reference.md`

- [ ] **Step 1: Add Live Wire E2E test suite `tests/e2e/test_sql_json.py`**
  Test over live PG v3 wire via `psycopg3`: `JSON_EXISTS`/`JSON_VALUE`/`JSON_QUERY` (incl. `$1` `JSONPATH` & `PASSING` prepared params, lazy `DEFAULT (1/0)`, `22034`/`22035`/`2203F` SQLSTATEs), `JSON_OBJECT`/`JSON_ARRAY`/`JSON_ARRAY(SELECT ...)`/`JSON(...)`/`JSON_SCALAR`/`JSON_SERIALIZE`, `JSON_ARRAYAGG(... ORDER BY ...)` & `JSON_OBJECTAGG(... WITH UNIQUE KEYS)` (`22030`), `CHECK (doc IS JSON)` / `GENERATED STORED` / `CREATE VIEW` / GIN index queries.
- [ ] **Step 2: Update `docs/query/sql-reference.md`**
  Document all Stage 4 Part 4A SQL/JSON query functions, constructors, aggregates, and aggregate `ORDER BY`.
- [ ] **Step 3: Commit E2E & docs**
  `git commit -m "test(sql-json): add Stage 4 Part 4A live wire E2E suite and update SQL reference"`
- [ ] **Step 4: Run Full Verification Matrix**
  - Full Release build (`0` `src/` warnings) + full CTest + unsandboxed `AsioServerTest` + unsandboxed `pytest tests/e2e/test_sql_json.py tests/e2e/test_jsonpath.py tests/e2e/test_document_indexing.py -v`
  - ASan+UBSan (`build-asan/`): `rocksql_storage_txn_tests`, `rocksql_frontend_opt_tests`, `rocksql_integration_tests --gtest_filter='SqlJson*:JsonPath*:JsonbGin*'`
  - `python3 scripts/check_layer_deps.py` (`0` errors, `0` cycles, all new TUs `<= 2,500` LOC)
- [ ] **Step 5: Independent Whole-Branch Code Review (`research`, `Model: "pro"`) over `da933a5..HEAD`**
  Verify every Critical/Important finding technically, fix via TDD in one clean pass, re-run full verification (Release + CTest + AsioServerTest + Live Wire E2E + ASan+UBSan + `check_layer_deps.py`), and commit hardening fixes cleanly.
