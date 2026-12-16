# Stage 4 (Part 4B) `JSON_TABLE` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (inline execution approved by user) to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement PostgreSQL 17/18 standard `JSON_TABLE` (`FROM [LATERAL] JSON_TABLE(...)`) with recursive `NESTED PATH` (parent `LEFT OUTER` + sibling `UNION`), `FOR ORDINALITY`, `REGULAR`, `FORMATTED`, `EXISTS` columns, lazy `DEFAULT <expr>`, implicit/explicit `LATERAL`, sound column pruning, `CREATE VIEW` persistence, and streaming O(depth) execution.

**Architecture:** First-class relational IR (`ast::JsonTableExpr` -> `BoundJsonTableRef` -> `LogicalJsonTable` -> `PhysicalJsonTableNode` -> `PhysicalJsonTableSource`) reusing Part 4A's shared Tier-1/Tier-2 SQL/JSON enums and conversion kernel (`src/common/types/sql_json_convert.{hpp,cpp}`), precompiling every constant `CompiledJsonPath` onto `PhysicalJsonTableNode` for zero-reparse `LATERAL` loops via `LogicalDependentJoin`/`PhysicalDependentJoin`, and executing via an O(depth) streaming `PlanCursor` tree state machine in `src/execution/operators/json_table.cpp`.

**Tech Stack:** C++20, `libpg_query` (PG 18.4 protobuf), RocksDB/RockSQL vectorized execution engine, GoogleTest, Python `psycopg3` live wire E2E.

**Spec:** [2026-12-17-sql-json-part-4b-json-table-design.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-12-17-sql-json-part-4b-json-table-design.md)

## Global Constraints

- Zero new third-party dependencies in `vcpkg.json`.
- Zero `src/` compiler warnings (`-Wall -Wextra -Wpedantic`).
- `python3 scripts/check_layer_deps.py` passes with 0 errors, 0 cycles, 0 `dynamic_cast`, 0 new `thread_local`, and every new or touched `.cpp` TU `<= 2,500` LOC.
- No `TypeId::JSON` (`col json` rejected with `0A000`); no non-UTF8 `ENCODING` (`0A000`); nesting depth `<= 64` (`54000`).
- Grouped semantic commits (never `phase*` commit messages or test filenames); RockSQL C++20 style with logical blank lines and detailed comments.

## Review Focus

1. **Multi-level `LATERAL` + enclosing outer subquery**: `JSON_TABLE` inside a correlated scalar/IN subquery referencing BOTH a sibling `FROM` column (`outer_depth == 1`) AND an enclosing outer query column (`outer_depth >= 2`) inside `context_expr`, `PASSING`, or `DEFAULT <expr>` — `BindJsonTableExpr`, `VisitBoundTableRefAtDepth[Mut]`, and `ShiftRemainingOuterDepthsInPlan` must maintain exact `outer_depth` values.
2. **Column pruning vs. faulting / volatile unreferenced columns**: `SELECT a FROM JSON_TABLE(doc, '$[*]' COLUMNS (a INT, b INT ERROR ON ERROR, c INT DEFAULT nextval('s') ON EMPTY))` MUST NOT suppress `b`'s error or skip `c`'s volatile `DEFAULT`, nor skip `NESTED` structural expansion.
3. **Top-level `EMPTY ON ERROR` vs. column-level `ERROR ON ERROR` isolation & hard interrupts**: Top-level `EMPTY ON ERROR` catches `context_item` / `PASSING` / root & nested row path errors, NEVER column-level `ERROR ON EMPTY`/`ERROR ON ERROR` and NEVER `QUERY_CANCELED`/`OUT_OF_MEMORY`.
4. **Sibling `NESTED PATH` edge cases**: (a) `A` emits 2 rows and `B` emits 0 rows -> strictly 2 rows (NOT 3); (b) `A` emits 2 rows and `B` emits 3 rows -> 5 rows (`UNION`, NOT 6 Cartesian); (c) `A` and `B` both emit 0 rows -> 1 parent row with all `A`/`B` columns `NULL` including `FOR ORDINALITY = NULL`; (d) nested `FOR ORDINALITY` resets to 1 on every new parent item.
5. **CTE inlining & `CREATE VIEW` persistence**: `WITH t AS (SELECT ... FROM JSON_TABLE(...)) SELECT * FROM t a JOIN t b ...` (exercising `cte_cost_optimizer.cpp` deep clone & binding remap) and `CREATE VIEW v AS SELECT ... FROM JSON_TABLE(...)` surviving DB close/reopen.

---

### Task 1: Shared Common Helpers, `ast::JsonTableExpr`, Parser, Clone & Server AST Walkers

**Files:**
- Modify: `src/common/base/expr_enums.hpp`
- Modify: `src/common/types/sql_json_convert.hpp`, `src/common/types/sql_json_convert.cpp`
- Modify: `src/execution/expr/expr_eval_json.cpp` (reuse promoted `sql_json::MakeEmptyContainerValue`)
- Modify: `src/parser/ast.hpp`, `src/parser/parser_internal.hpp`, `src/parser/parse_json.cpp`, `src/parser/parse_stmt.cpp`, `src/parser/parse_expr.cpp`
- Modify: `src/binder/bind_cte.cpp`, `src/server/mdl_extractor.cpp`, `src/server/plan_cache_manager.cpp`, `src/server/session_txn.cpp`
- Test: `tests/unit/sql_json_test.cpp`, `tests/unit/sql_json_parser_test.cpp`

**Interfaces:**
- Produces: `JsonTableColKind`, `sql_json::FormatDefaultJsonTableColumnPath(std::string_view)`, `sql_json::MakeEmptyContainerValue(JsonBehaviorKind, const LogicalType&)`, `ast::TableExprKind::JSON_TABLE`, `ast::JsonTableColumnDef`, `ast::JsonTableExpr`, `parser_detail::ParseJsonTable`, `parser_detail::CloneJsonTable`.

- [ ] **Step 1: Add RED unit tests** in `tests/unit/sql_json_test.cpp` (`FormatDefaultJsonTableColumnPath` escaping + `MakeEmptyContainerValue`) and `tests/unit/sql_json_parser_test.cpp` (parsing full PG 17/18 `JSON_TABLE` syntax including `NESTED`, `FOR ORDINALITY`, `EXISTS`, `FORMAT JSON`, `PASSING`, `ON EMPTY`/`ON ERROR`, `LATERAL`, aliases, `CloneTableExpr`, and rejecting `col json` / non-UTF8 / invalid top-level `ON ERROR`).
- [ ] **Step 2: Implement Tier-1/Tier-2 helpers, AST, parser, clone, and server walkers** cleanly keeping `parse_expr.cpp` under 2,500 LOC.
- [ ] **Step 3: Build & verify** `rocksql_storage_txn_tests --gtest_filter='SqlJsonCommonTest.*'`, `rocksql_frontend_opt_tests --gtest_filter='SqlJsonParserTest.*'`, 0 `src/` warnings, `python3 scripts/check_layer_deps.py`.
- [ ] **Step 4: Commit** `feat(parser): add JSON_TABLE AST, parser, common helpers, and server walkers`.

---

### Task 2: Binder (`BoundJsonTableRef`, Shared JSON Helpers, Implicit/Explicit `LATERAL`)

**Files:**
- Modify: `src/binder/bound_stmt.hpp`, `src/binder/binder_internal.hpp`, `src/binder/bind_json.cpp`, `src/binder/bind_from_join.cpp`
- Create: `src/binder/bind_json_table.cpp`
- Modify: `CMakeLists.txt` (`rocksql_frontend`)
- Modify: `src/binder/bound_expr_visitor.hpp`, `src/binder/bound_expr_utils.cpp`, `src/binder/binder.cpp`, `src/binder/bind_cte.cpp`
- Modify: `src/optimizer/analysis/correl_analysis.cpp`, `src/optimizer/rewrites/param_substitution.cpp`, `src/optimizer/psp_dispatcher.cpp`, `src/optimizer/logical_planner.cpp` (stub/wire `BoundTableRefKind::JSON_TABLE` cleanly if needed for compile before Task 3)
- Test: `tests/unit/sql_json_parser_test.cpp` (or binder assertions in `rocksql_frontend_opt_tests`)

**Interfaces:**
- Consumes: Task 1 AST & common helpers.
- Produces: `BoundTableRefKind::JSON_TABLE`, `BoundJsonTableColumn`, `BoundJsonTablePlanNode`, `BoundJsonTableRef`, `binder_detail::BindJsonTableExpr`, plus shared `BindJsonContextExpr` / `BindJsonPassingArgs` / `BindJsonDefaultExpr` / `ValidateJsonQueryEmptyBehavior` helpers in `bind_json.cpp`.

- [ ] **Step 1: Write RED binder tests** covering `JSON_TABLE` column types (`ORDINALITY` -> `INT4`, `REGULAR`, `FORMATTED`, `EXISTS` castability -> `42804` on `JSONB`), default `PATH`, duplicate column (`42701`) & path name (`42601`) rejections, nesting depth `> 64` (`54000`), implicit `LATERAL`, `RIGHT`/`FULL JOIN` `42P01`, multi-level outer depth preservation, and `col_aliases`.
- [ ] **Step 2: Extract shared helpers in `bind_json.cpp` and implement `src/binder/bind_json_table.cpp`** + update all `BoundTableRefKind` visitors/utilities.
- [ ] **Step 3: Build & verify** `rocksql_frontend_opt_tests`, 0 `src/` warnings, `python3 scripts/check_layer_deps.py`.
- [ ] **Step 4: Commit** `feat(binder): add BoundJsonTableRef and implicit LATERAL JSON_TABLE binder`.

---

### Task 3: Logical Plan, Optimizer Passes, Physical Plan & `EXPLAIN`

**Files:**
- Modify: `src/optimizer/logical_plan.hpp`, `src/optimizer/logical_plan_visitor.hpp`, `src/optimizer/logical_planner.cpp`
- Modify: `src/optimizer/rewrites/column_pruning.cpp`, `src/optimizer/rewrites/predicate_pushdown.cpp`, `src/optimizer/rewrites/dependent_join_pushdown.cpp`, `src/optimizer/rewrites/cte_cost_optimizer.cpp`, `src/optimizer/rewrites/constraint_rewrites.cpp`, `src/optimizer/rewrites/constraint_rewrites_joins.cpp`, `src/optimizer/rewrites/outer_join_simplify.cpp`
- Modify: `src/optimizer/analysis/logical_properties.cpp`, `src/optimizer/analysis/equivalence_class.cpp`, `src/optimizer/cbo/cost_model_logical.cpp`, `src/optimizer/cbo/cost_model_physical.cpp`, `src/optimizer/cbo/join_order_dphyp.cpp`
- Modify: `src/plan/physical_plan.hpp`, `src/plan/explain.cpp`
- Modify: `src/optimizer/physical/physical_optimizer.cpp`
- Modify: `src/execution/aqe_safety_gates.cpp`, `src/execution/pipeline_builder.cpp` (keep clean compile)

**Interfaces:**
- Consumes: Task 2 `BoundJsonTableRef`.
- Produces: `LogicalPlanKind::JSON_TABLE`, `LogicalJsonTable`, `PhysicalPlanKind::JSON_TABLE`, `PhysicalJsonTableColumn`, `PhysicalJsonTablePlanNode`, `PhysicalJsonTableNode` (with precompiled `std::shared_ptr<const jsonpath::CompiledJsonPath>` and `on_empty_volatile`/`on_error_volatile` flags).

- [ ] **Step 1: Implement `LogicalJsonTable`, `PhysicalJsonTableNode`, all optimizer/visitor/pruning/CTE/cost/AQE/EXPLAIN hooks, and precompiled JSONPath lowering**.
- [ ] **Step 2: Build & verify** `rocksql_frontend_opt_tests`, 0 `src/` warnings, `python3 scripts/check_layer_deps.py`.
- [ ] **Step 3: Commit** `feat(optimizer): add LogicalJsonTable, PhysicalJsonTableNode, pruning, and precompiled paths`.

---

### Task 4: Streaming `PhysicalJsonTableSource` Execution Engine & Integration Suite

**Files:**
- Create: `src/execution/operators/json_table_operator.hpp`, `src/execution/operators/json_table.cpp`
- Modify: `src/execution/pipeline_builder_scans.cpp`, `src/execution/pipeline_builder.cpp`, `CMakeLists.txt` (`rocksql_execution`, `rocksql_integration_tests`)
- Create: `tests/integration/json_table_test.cpp`

**Interfaces:**
- Consumes: Task 3 `PhysicalJsonTableNode` and `sql_json_convert.hpp` / `jsonpath.hpp`.
- Produces: `PhysicalJsonTableSource` wired into `PipelineBuilder` (`PhysicalPlanKind::JSON_TABLE`).

- [ ] **Step 1: Write RED integration suite** (`tests/integration/json_table_test.cpp`) covering:
  - All 5 column kinds (`ORDINALITY` `INT4`, `REGULAR`, `FORMATTED` with `WRAPPER`/`QUOTES`/`EMPTY ARRAY`/`EMPTY OBJECT`, `EXISTS` with `BOOLEAN`/`INT4`/`TEXT`, recursive `NESTED PATH`).
  - Multi-level & sibling `NESTED PATH` matrix (parent `LEFT OUTER`, sibling `UNION` 2+3=5, 2+0=2, 0+0=1, ordinal reset & NULL on padded rows).
  - Top-level `EMPTY ON ERROR` vs `ERROR ON ERROR` isolation from column-level `ERROR ON EMPTY`/`ERROR ON ERROR`, SQL `NULL` context item -> 0 rows, lazy `DEFAULT (1/0)` short-circuiting, volatile `DEFAULT nextval(...)` across parent `NESTED` fan-out.
  - Implicit & explicit `LATERAL` (`FROM t, JSON_TABLE(t.doc, ...)`, `LEFT JOIN JSON_TABLE(...) ON TRUE`, `RIGHT`/`FULL` `42P01`, multi-level correlated subquery with depth-1 + depth-2 outer refs), `$n` prepared statement parameters, `SET TimeZone` + `.datetime()` / `TIMESTAMPTZ`.
  - Sound column pruning (pruned pure columns skip eval; unreferenced `ERROR ON ERROR` / volatile `DEFAULT` columns still execute; `NESTED` multiplicity preserved), CTE self-join inlining, `UPDATE ... FROM JSON_TABLE(...)`, `CREATE VIEW` restart persistence, `EXPLAIN` (`JsonTableScan`), and large multi-batch (`> 2048` rows) streaming + `LIMIT` early close.
- [ ] **Step 2: Implement `PhysicalJsonTableSource`** (`PlanCursor` tree state machine, `OperatorMemoryPool` tracking, lazy `DEFAULT`, per-parent-item non-volatile cache, cancellation checks) and wire into `PipelineBuilder`.
- [ ] **Step 3: Build & verify** `rocksql_integration_tests --gtest_filter='JsonTableTest.*'`, 0 `src/` warnings, `python3 scripts/check_layer_deps.py`.
- [ ] **Step 4: Commit** `feat(execution): add streaming PhysicalJsonTableSource operator and integration tests`.

---

### Task 5: Live Wire E2E, SQL Reference Docs, Full Verification & Independent `pro` Code Review

**Files:**
- Create: `tests/e2e/test_json_table.py`
- Modify: `docs/query/sql-reference.md`

- [ ] **Step 1: Write live wire E2E suite** (`tests/e2e/test_json_table.py`) testing `JSON_TABLE` over `psycopg3` Simple & Extended Query (all column kinds, multi-level sibling `NESTED`, implicit/explicit `LATERAL`, lazy `DEFAULT (1/0)`, `$n` params, `SET TimeZone`, `CREATE VIEW`, `EXPLAIN`, and PG SQLSTATEs `22032`/`22034`/`22035`/`2203A`/`2203F`/`42P01`/`42701`/`42804`/`0A000`).
- [ ] **Step 2: Update `docs/query/sql-reference.md`** documenting `JSON_TABLE`.
- [ ] **Step 3: Commit** `test(sql-json): add JSON_TABLE live wire E2E suite and update SQL reference`.
- [ ] **Step 4: Run full verification matrix**:
  - Full Release build (`cmake --build build -j8`, 0 `src/` warnings)
  - Full CTest (`ctest --test-dir build --output-on-failure -j4`, 100% pass including `AsioServerTest` & `e2e_pytest`)
  - ASan + UBSan (`build-asan/` running `SqlJson*`, `JsonTable*`, `JsonPath*`)
  - `python3 scripts/check_layer_deps.py` (0 errors, 0 cycles, all new/touched TUs `<= 2,500` LOC)
- [ ] **Step 5: Independent whole-branch `pro` code review** (`8147fd3..HEAD`), fix all genuine Critical/Important issues via TDD, re-verify, commit cleanly, and report concisely in Chinese with clickable `file://` links.
