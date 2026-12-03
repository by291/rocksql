# RockSQL Codebase Readability & Modularization Refactoring Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Dramatically improve readability, navigability, and maintainability across RockSQL's `src/` tree by introducing clean tree-traversal/visitor and function-registry abstractions to eliminate repetitive `switch`-case boilerplate and splitting monolithic multi-responsibility `.cpp`/`.hpp` files into cohesive, single-responsibility modules — with **zero SQL or wire-protocol behavior changes**.

**Architecture:** Refactoring proceeds strictly in 6 behavior-preserving tasks on `main`. Task 1 introduces a shared DuckDB-style `BoundExpr` / `BoundTableRef` visitor & transformer layer (`bound_expr_visitor.hpp`, `bound_expr_utils.cpp`) that collapses ~25 duplicated 13-arm `switch (expr->kind)` walkers across `binder`, `optimizer`, and `planner`. Tasks 2–6 then split the largest multi-responsibility files (`rbo.cpp`, `binder.cpp`, `expression_executor.cpp`, `parser.cpp`, `pg_catalog_virtual.hpp`, `catalog.cpp`, `operator.hpp`/`pipeline.cpp`, `session.cpp`) along clean architectural seams, keeping all 34/34 CTest suites (30 non-loopback + 4 live `psql` 18 E2E) green and 0-warning at every single commit.

**Tech Stack:** Portable C++20, CMake + Ninja, `-Wall -Wextra -Wpedantic` (0 warnings), GoogleTest + `sqllogictest` + live `psql` 18 regression gate (34/34 suites).

**Spec:** [`docs/superpowers/specs/2026-11-26-rocksql-design.md`](../specs/2026-11-26-rocksql-design.md).

## Global Constraints

- **Strictly Behavior-Preserving:** Zero changes to SQL semantics, SQLSTATE codes, `EXPLAIN` output format, PG wire packets, or storage/catalog binary formats. Existing tests MUST NOT be weakened or modified to hide regressions.
- **No Arbitrary Line-Count Quotas:** Split strictly by cohesive responsibility and conceptual clarity — never artificially shatter tightly coupled logic just to hit a line count, and never introduce over-engineered indirection (no unnecessary virtual-dispatch overhead in hot vector loops!).
- **Mandatory User Coding Style:** Clean, readable C++20 with **logical blank lines** separating conceptual blocks and **rich, thorough comments** explaining each file's responsibility, invariants, and algorithms.
- **Zero Warnings & Exception Hygiene:** 0 compiler warnings under `-Wall -Wextra -Wpedantic`; no raw C++ exceptions crossing engine boundaries; no bare `__int128` outside `src/common/type.hpp`.
- **Branching & Workflow:** Commit directly on `main` (no worktree). Run `cmake --build --preset default` + `ctest --preset default -E 'psql_.*_test' --timeout 30 --output-on-failure` (30/30) on every task, plus `ctest --preset default -R 'psql_.*_test' --timeout 30 --output-on-failure` (4/4) on server/final tasks.

## Baseline Audit (`HEAD = 0db6daf`, 43,420 LOC total in `src/`)

| File | LOC | `switch` Count | Primary Readability Pain Point |
|---|---:|---:|---|
| `src/binder/binder.cpp` | 5,208 | 20 | Mixes expression binding, built-in/PG function binding, `FROM`/CTE/`SELECT`, DDL/DML, plus 8 recursive `BoundExpr` walkers |
| `src/optimizer/rbo.cpp` | 3,718 | 30 | Mixes 4 independent optimizer passes + 12 duplicated `BoundExpr`/`BoundTableRef` recursive `switch` walkers |
| `src/parser/parser.cpp` | 3,288 | 2 | Mixes JSON helpers, AST cloning, expression parsing, and all statement parsing |
| `src/execution/expression_executor.cpp` | 3,004 | 17 | Mixes 256-bit `NUMERIC` math, regex/LIKE/PG-array & scalar built-ins, subquery executor, and core vectorized eval |
| `src/catalog/catalog.cpp` | 1,820 | 2 | Mixes JSON metadata/stats codecs with transactional RocksDB/locking catalog operations |
| `src/execution/pipeline.cpp` + `operator.hpp` | 1,371 + 1,003 | 3 | Mixes tuple key/ordering/chunk utilities with pipeline DAG lowering and runtime execution |
| `src/server/session.cpp` | 1,285 | 4 | Mixes Simple Query + txn state machine with Extended Query prepared statement/portal management |
| `src/catalog/pg_catalog_virtual.hpp` | 1,125 | 4 | Header-only implementation of 20 virtual `pg_catalog` tables included across multiple TUs |

## Review Focus

1. **Zero behavioral drift in `BoundExpr` visitor/transformer refactors (Task 1):** Every visitor traversal MUST visit ALL child expressions including `BoundAggExpr::delim`, `BoundSubqueryExpr::test_expr` AND inner `BoundSelect` (when crossing subquery boundaries explicitly vs staying in local scope!), `BoundCaseExpr::{whens, else_expr}`, and `BoundTableRef` (`JOIN::condition`, `SUBQUERY::subquery`, `TABLE_FUNC::args`), so column pruning, outer-ref remapping, and `BoundExprEquals` preserve 100% exact M4 semantics.
2. **Zero-overhead hot loops (Task 4):** Extracting `numeric_ops.cpp`, `scalar_functions.cpp`, and `subquery_executor.cpp` MUST keep per-row vectorized loops flat and direct (function pointers / table dispatch per expression node, NEVER virtual dispatch per row inside tight chunk loops).
3. **Header hygiene & compile-time isolation (Tasks 2–6):** Internal split headers (`*_internal.hpp`) MUST live inside their own module directory, stay private to that module's `.cpp` files, avoid circular includes, and never leak implementation-only headers into public module APIs.
4. **Exhaustive enum safety preserved (Tasks 1–6):** Where a `switch` genuinely handles distinct semantics per variant (e.g., `PhysicalPlanKind` lowering), keep exhaustive switches without `default:` so `-Wswitch` continues catching missing variants at compile time; only replace repetitive structural tree-recursion boilerplate with visitor helpers.
5. **100% green regression gate (Tasks 1–6):** Every single task commit builds cleanly with 0 warnings and passes all 30 non-loopback CTest suites (plus all 4 live `psql` 18 E2E suites on Tasks 4, 5, 6 and final verification).

---

### Task 1: Shared `BoundExpr` / `BoundTableRef` Visitor, Transformer & Deduplicated Utilities

**Files:**
- Create: `src/binder/bound_expr_visitor.hpp`, `src/binder/bound_expr_utils.cpp`
- Modify: `CMakeLists.txt` (add `src/binder/bound_expr_utils.cpp` to `rocksql_core`)
- Modify: `src/binder/binder.cpp`, `src/optimizer/rbo.cpp`, `src/optimizer/join_order.cpp`, `src/optimizer/subquery_decorrelate.cpp`, `src/planner/planner.cpp`

**Interfaces:**
- Produces in `src/binder/bound_expr_visitor.hpp` (in `namespace rocksql`):
  - `ForEachChildExpr(const BoundExpr& expr, Fn&& fn)`: invokes `fn(const BoundExpr&)` on every immediate child expression of `expr` (including `BoundAggExpr::arg`, `BoundAggExpr::delim`, `BoundSubqueryExpr::test_expr` — intentionally stopping at `BoundSubqueryExpr::subquery` scope boundary so callers choose explicitly whether to descend into nested `BoundSelect`s!).
  - `ForEachChildExprMut(BoundExpr& expr, Fn&& fn)`: invokes `fn(std::unique_ptr<BoundExpr>&)` on every immediate child `unique_ptr<BoundExpr>` slot (same scope-boundary invariant!).
  - `VisitBoundExpr(const BoundExpr& expr, Fn&& pre_fn)`: pre-order traversal within the current query scope (returns `bool` to allow short-circuiting / pruning subtrees, e.g., `ContainsParam`, `MayRaiseRuntimeError`, `HasOuterRef`, `CollectReferencedColumns`).
  - `VisitBoundSelectExprs(const BoundSelect& sel, ExprFn&& fn)` & `VisitBoundSelectExprsMut(BoundSelect& sel, ExprFn&& fn)`: traverses every expression in a `BoundSelect` (`from_ref` joins/subqueries/table_funcs, `where_expr`, `group_by`, `aggregates`, `having_expr`, `select_list`, `order_by`, `values_rows`, `set_left`/`set_right`) cleanly in one single place!
  - `BoundExprEquals(const BoundExpr& a, const BoundExpr& b)` (and `BoundSelectEquals` / `BoundTableRefEquals`): ONE canonical structural equality implementation shared by `binder`, `planner`, and `optimizer` (deleting duplicate copies!).
  - `CloneBoundTableRef(const BoundTableRef&)` & `CloneBoundSelect(const BoundSelect&)`: moved into `bound_expr_utils.cpp` (out of `binder.cpp`).
- Refactors existing repetitive `switch (expr->kind)` & `switch (ref->kind)` walkers in `binder.cpp`, `rbo.cpp`, `planner.cpp`, `join_order.cpp`, and `subquery_decorrelate.cpp` onto these helpers while preserving 100% identical behavior.

- [ ] **Step 1: Create `src/binder/bound_expr_visitor.hpp` and `src/binder/bound_expr_utils.cpp` and register in `CMakeLists.txt`**

Implement the clean, heavily documented visitor/transformer templates, `BoundExprEquals`, and `CloneBoundSelect`/`CloneBoundTableRef`.

- [ ] **Step 2: Refactor repetitive `switch (expr->kind)` / `switch (ref->kind)` walkers across `binder.cpp`, `rbo.cpp`, `planner.cpp`, `join_order.cpp`, `subquery_decorrelate.cpp`**

Replace duplicated recursive boilerplate (e.g., `ContainsParam`, `CollectReferencedColumns`, `RemapColumnIndices`, `ShiftColumnIndices`, `MayRaiseRuntimeError`, `HasOuterRef`, `HasInnerColRef`, `CollectSubqueryOuterRefsRecursive`, `RewriteSubqueryOuterRefsRecursive`, `BoundExprStructEquals`/`BoundExprEquals`, `RewriteExprColRefs`) with concise 5–15 line functions built on `VisitBoundExpr`, `ForEachChildExprMut`, and `VisitBoundSelectExprs`.

- [ ] **Step 3: Build with 0 warnings and verify 30/30 non-loopback CTest suites pass**

Run: `cmake --build --preset default && ctest --preset default -E 'psql_.*_test' --timeout 30 --output-on-failure`
Expected: PASS (30/30 passing, 0 warnings).

- [ ] **Step 4: Commit**

```bash
git add CMakeLists.txt src/binder/ src/optimizer/ src/planner/
git commit -m "refactor(ir): introduce BoundExpr/BoundSelect visitors and deduplicate expression walkers"
```

---

### Task 2: Split `src/optimizer/rbo.cpp` into Pass-Per-File Modules

**Files:**
- Create: `src/optimizer/optimizer_internal.hpp`
- Create: `src/optimizer/constant_folding.cpp`
- Create: `src/optimizer/predicate_pushdown.cpp`
- Create: `src/optimizer/index_selection.cpp`
- Create: `src/optimizer/column_pruning.cpp`
- Create: `src/optimizer/optimizer.cpp`
- Delete: `src/optimizer/rbo.cpp`
- Modify: `CMakeLists.txt` (replace `rbo.cpp` with the 5 new optimizer `.cpp` files)

**Interfaces:**
- Public `src/optimizer/optimizer.hpp` remains 100% unchanged!
- `src/optimizer/optimizer_internal.hpp` declares only the shared internal helpers (`namespace rocksql::optimizer_detail`) used across the 5 pass files (e.g., `CollectReferencedColumns`, `RemapColumnIndices`, `ShiftColumnIndices`, `RefreshSubqueryOuterRefs`, `FoldConstantExpr`, `PushDownPredicatesInPlan`, `SelectIndexesInSubtree`, `PruneColumnsInPlan`, `FinalizeCoveringFlags`).
- `src/optimizer/optimizer.cpp` becomes a crystal-clear ~80-line pass-pipeline driver using a small declarative `OptimizerPass` descriptor (`name` + `run` function) executing the 6 passes in readable order (making future passes like window lowering or CTE materialization a 1-line pipeline registration):
  1. `FoldConstantsAndSimplifyPlan`
  2. `DecorrelateSubqueries`
  3. `PushDownPredicatesInPlan`
  4. `ReorderJoinsInPlan`
  5. `SelectIndexesInSubtree`
  6. `PruneColumnsInPlan` + `FinalizeCoveringFlags`

- [ ] **Step 1: Split `rbo.cpp` cleanly into `optimizer_internal.hpp` and the 5 pass `.cpp` files; remove `rbo.cpp` and update `CMakeLists.txt`**

- [ ] **Step 2: Build with 0 warnings and verify 30/30 non-loopback CTest suites pass**

Run: `cmake --build --preset default && ctest --preset default -E 'psql_.*_test' --timeout 30 --output-on-failure`
Expected: PASS (30/30 passing, 0 warnings).

- [ ] **Step 3: Commit**

```bash
git add CMakeLists.txt src/optimizer/
git commit -m "refactor(optimizer): split rbo.cpp into dedicated pass modules"
```

---

### Task 3: Split `src/binder/binder.cpp` into 4 Cohesive Files + Function Registry

**Files:**
- Create: `src/binder/binder_internal.hpp`
- Create: `src/binder/bind_expr.cpp`
- Create: `src/binder/bind_functions.cpp`
- Create: `src/binder/bind_select.cpp`
- Modify: `src/binder/binder.cpp` (retains DDL, DML, `EXPLAIN`, `ANALYZE`, `VACUUM`, txn control, and public `Binder::Bind` / `Binder::BindWithParams`)
- Modify: `CMakeLists.txt`

**Interfaces:**
- Public `src/binder/binder.hpp` remains 100% unchanged!
- `src/binder/binder_internal.hpp` declares `namespace rocksql::binder_detail` types (`BoundRelationColumn`, `TableBinding`, `OutputColumnBinding`, `ParamBindState`, `CteScope`, `BindContext`) and cross-file entry points (`BindExpr`, `BindFuncCall`, `BindSelectNode`, `ResolveColumnRef`, `CoerceForAssignment`, `BindComparisonPair`, `EnsureCast`).
- `src/binder/bind_functions.cpp` organizes scalar and aggregate function binding via a clean `std::unordered_map<std::string_view, ...>` / handler-dispatch table (separating general SQL built-ins, aggregates, and `pg_catalog` metadata functions into clean, individually readable handler functions instead of one massive `if / else if` chain!).

- [ ] **Step 1: Extract `binder_internal.hpp`, `bind_expr.cpp`, `bind_functions.cpp`, `bind_select.cpp`, trim `binder.cpp`, and update `CMakeLists.txt`**

- [ ] **Step 2: Build with 0 warnings and verify 30/30 non-loopback CTest suites pass**

Run: `cmake --build --preset default && ctest --preset default -E 'psql_.*_test' --timeout 30 --output-on-failure`
Expected: PASS (30/30 passing, 0 warnings).

- [ ] **Step 3: Commit**

```bash
git add CMakeLists.txt src/binder/
git commit -m "refactor(binder): split binder.cpp by responsibility and add function-binding dispatch table"
```

---

### Task 4: Split `src/execution/expression_executor.cpp` into Focused Modules + Scalar Function Table

**Files:**
- Create: `src/execution/expr/expr_internal.hpp`
- Create: `src/execution/expr/numeric_ops.cpp`
- Create: `src/execution/expr/scalar_functions.cpp`
- Create: `src/execution/expr/subquery_executor.cpp`
- Modify: `src/execution/expression_executor.cpp` (retains core vectorized dispatch: `Evaluate`, `Select`, `EvalUnary`, `EvalBinary`, `EvalBool`, `EvalNullTest`, `EvalCast`, `EvalCase`, `EvalCoalesce`)
- Modify: `CMakeLists.txt`

**Interfaces:**
- Public `src/execution/expression_executor.hpp` remains 100% unchanged!
- `src/execution/expr/numeric_ops.cpp`: encapsulates `UInt128`/`Int128` 256-bit `NUMERIC` add/sub/mul/div/mod/round helpers with thorough algorithm comments.
- `src/execution/expr/scalar_functions.cpp`: encapsulates `MatchLike`, `EvalTextRegex`, `ParsePgArrayText`, `FormatPgArrayElement`, and `EvalScalarFunc` (dispatching `ScalarFuncKind` cleanly via dedicated small handler functions / table instead of a 450-line mega-switch!).
- `src/execution/expr/subquery_executor.cpp`: encapsulates `RunSubqueryPlan`, `MaterializeSubqueryResult`, `EvalSubquery` (`EXISTS`, `IN_SUBQUERY`, `SCALAR`, `ARRAY`) and `EvalOuterColumnRef`.
- Hot per-row loops stay flat and direct (zero per-row virtual overhead).

- [ ] **Step 1: Create `src/execution/expr/{expr_internal.hpp,numeric_ops.cpp,scalar_functions.cpp,subquery_executor.cpp}`, slim down `expression_executor.cpp`, and update `CMakeLists.txt`**

- [ ] **Step 2: Build with 0 warnings and verify 30/30 non-loopback + 4/4 live `psql` E2E suites pass**

Run: `cmake --build --preset default && ctest --preset default -E 'psql_.*_test' --timeout 30 --output-on-failure` and `ctest --preset default -R 'psql_.*_test' --timeout 30 --output-on-failure`
Expected: PASS (30/30 non-loopback + 4/4 `psql` E2E passing, 0 warnings).

- [ ] **Step 3: Commit**

```bash
git add CMakeLists.txt src/execution/
git commit -m "refactor(execution): split expression_executor into numeric, scalar_functions, and subquery modules"
```

---

### Task 5: Split `src/parser/parser.cpp` into Expression, Statement & JSON Helper Modules

**Files:**
- Create: `src/parser/parser_internal.hpp`
- Create: `src/parser/parse_expr.cpp`
- Create: `src/parser/parse_stmt.cpp`
- Delete: `src/parser/parser.cpp`
- Modify: `CMakeLists.txt` (replace `parser.cpp` with `parse_expr.cpp` and `parse_stmt.cpp`)

**Interfaces:**
- Public `src/parser/parser.hpp` and `src/parser/ast.hpp` remain 100% unchanged!
- `src/parser/parser_internal.hpp`: declares safe protobuf-JSON accessors, `ParseTypeName`, `ParseRangeVar`, `CloneExpr`/`CloneSelectStmt`/`CloneTableExpr`, `ParseExpr`, and `ParseSelectStmtNode` in `namespace rocksql::parser_detail`.
- `src/parser/parse_expr.cpp`: owns `ParseExpr` and all expression-level converters (`AConst`, `ParamRef`, `ColumnRef`, `A_Expr`, `BoolExpr`, `NullTest`, `TypeCast`, `CaseExpr`, `CoalesceExpr`, `FuncCall`, `SubLink`, `CollateClause`, `A_Indirection`, `SQLValueFunction`) using a clean node-tag dispatch map/table instead of one giant `if/else if` ladder!
- `src/parser/parse_stmt.cpp`: owns `ParseTableExpr`, `WithClause`, `ParseSelectStmtNode`, DDL/DML/txn/`EXPLAIN`/`ANALYZE`/`VACUUM` converters, and `Parser::Parse`.

- [ ] **Step 1: Split `parser.cpp` into `parser_internal.hpp`, `parse_expr.cpp`, `parse_stmt.cpp`; remove `parser.cpp` and update `CMakeLists.txt`**

- [ ] **Step 2: Build with 0 warnings and verify 30/30 non-loopback CTest suites pass**

Run: `cmake --build --preset default && ctest --preset default -E 'psql_.*_test' --timeout 30 --output-on-failure`
Expected: PASS (30/30 passing, 0 warnings).

- [ ] **Step 3: Commit**

```bash
git add CMakeLists.txt src/parser/
git commit -m "refactor(parser): split parser.cpp into parse_expr and parse_stmt with dispatch tables"
```

---

### Task 6: De-bloat Secondary Mega-Files & Headers (`pg_catalog_virtual`, `catalog`, `operator.hpp`/`pipeline`, `session`)

**Files:**
- Modify: `src/catalog/pg_catalog_virtual.hpp` (shrink from 1,125-line header-only to ~120-line clean declaration header)
- Create: `src/catalog/pg_catalog_virtual.cpp` (implementation of all 20 virtual `pg_catalog` tables & metadata formatters via a **single declarative `VirtualTableSpec` descriptor registry** `{kind, name, schema_fn, materialize_fn}` — replacing 4 separate `switch (VirtualTableKind)` blocks so adding a new virtual table is one registry entry!)
- Create: `src/catalog/catalog_codec.hpp`, `src/catalog/catalog_codec.cpp` (JSON serialization/deserialization for `TableCatalogEntry` & `TableStats`)
- Modify: `src/catalog/catalog.cpp` (retains transactional RocksDB persistence, locking, and sequence allocation)
- Create: `src/execution/tuple_utils.hpp`, `src/execution/tuple_utils.cpp` (canonical key encoding, PG value ordering, chunk/row materialization & transfer helpers extracted from `operator.hpp` & `pipeline.cpp`)
- Modify: `src/execution/operator.hpp`, `src/execution/pipeline.cpp`
- Create: `src/server/session_extended.cpp` (Extended Query `Parse`/`Bind`/`Describe`/`ExecutePortal`/`Close`/`Sync` extracted from `session.cpp`)
- Modify: `src/server/session.cpp`
- Modify: `CMakeLists.txt`

**Interfaces:**
- All public headers (`catalog.hpp`, `pg_catalog_virtual.hpp`, `operator.hpp`, `pipeline.hpp`, `session.hpp`) remain 100% source-compatible with all callers and tests!

- [ ] **Step 1: Perform the 4 clean extractions (`pg_catalog_virtual.cpp`, `catalog_codec.{hpp,cpp}`, `tuple_utils.{hpp,cpp}`, `session_extended.cpp`) and update `CMakeLists.txt`**

- [ ] **Step 2: Build with 0 warnings and verify ALL 34/34 M1–M4 CTest suites pass**

Run:
- `cmake --build --preset default` (0 warnings under `-Wall -Wextra -Wpedantic`)
- `ctest --preset default -E 'psql_.*_test' --timeout 30 --output-on-failure` (30/30 passing)
- `ctest --preset default -R 'psql_.*_test' --timeout 30 --output-on-failure` (4/4 passing)

Expected: PASS — **34/34 CTest suites passing** with **0 compiler warnings**, plus clean file-size & switch-count audit!

- [ ] **Step 3: Commit**

```bash
git add CMakeLists.txt src/catalog/ src/execution/ src/server/
git commit -m "refactor(core): extract pg_catalog_virtual.cpp, catalog_codec, tuple_utils, and session_extended"
```
