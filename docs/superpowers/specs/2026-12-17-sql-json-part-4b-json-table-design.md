# Stage 4 (Part 4B) Design: PostgreSQL 17/18 Standard SQL/JSON `JSON_TABLE`

**Date**: 2026-12-17
**Status**: Ready for Approval (Builder Check Passed)
**Scope**: Stage 4, Part 4B of RockSQL's 5-Stage SQL Document Database Roadmap — PostgreSQL 17/18 `JSON_TABLE` (`FROM [LATERAL] JSON_TABLE(...)`) with recursive `NESTED PATH`, `FOR ORDINALITY`, `EXISTS`, `FORMAT JSON`, lazy per-column `DEFAULT <expr>`, implicit/explicit `LATERAL`, column pruning, `CREATE VIEW` persistence, and streaming O(depth) execution.

---

## 1. Intent & Context

Part 4B completes Stage 4 (Standard SQL/JSON) of RockSQL's 5-stage SQL document database roadmap:

1. **Stage 1 (Complete)**: JSONB language foundation & Zero-DOM binary mutation kernel.
2. **Stage 2 (Complete)**: Document indexing & CBO (`GENERATED STORED`, expression/partial B-Tree, inline transactional `USING gin` with `jsonb_ops`/`jsonb_path_ops`, `JsonbColumnStats`).
3. **Stage 3 (Complete)**: SQL/JSON Path engine (`TypeId::JSONPATH` OID `4072`/`4073`, zero-DOM `CompiledJsonPath`, `@?`/`@@`, all 10 `jsonb_path_*[_tz]` functions, GIN pushdown + CBO).
4. **Stage 4 — Part 4A (Complete)**: Standard SQL/JSON query functions (`JSON_EXISTS`, `JSON_VALUE`, `JSON_QUERY` with lazy `DEFAULT` and `JSON_EXISTS` GIN/CBO pushdown), constructors (`JSON_OBJECT`, `JSON_ARRAY`, `JSON_ARRAY(SELECT ...)`, `JSON(...)`, `JSON_SCALAR`, `JSON_SERIALIZE`), `IS JSON` hardening, general per-aggregate `ORDER BY` + `OrderedAggTracker`, and `JSON_ARRAYAGG`/`JSON_OBJECTAGG`.
5. **Stage 4 — Part 4B (This Design)**: First-class `JSON_TABLE` relational projection over JSONB/JSON text/UTF-8 `BYTEA` documents, directly reusing Part 4A's shared SQL/JSON enums (`src/common/base/expr_enums.hpp`), conversion kernel (`src/common/types/sql_json_convert.{hpp,cpp}`), `CompiledJsonPath` engine (`src/common/types/jsonpath.hpp`), and RockSQL's existing `LATERAL` / `DependentJoin` pipeline machinery.
6. **Stage 5 (Planned)**: Large-document out-of-line storage separation (BlobDB / TOAST-style storage).

### Why `JSON_TABLE` Must Be a First-Class Relational Operator

Reconnaissance of `libpg_query` (PostgreSQL 18.4, already linked in RockSQL) and RockSQL's planner/execution engine established three hard architectural invariants:

1. **Lazy Column-Level `DEFAULT <expr>` Semantics**: `JSON_TABLE(doc, '$[*]' COLUMNS (x INT PATH '$.x' DEFAULT (1 / 0) ON EMPTY))` MUST NEVER evaluate `DEFAULT (1 / 0)` unless `$.x` produces `EMPTY` on an emitted row. RockSQL's `TableFunction::init` evaluates every argument eagerly upfront, and `src/function/` is barred by compile-firewall Rule 2u from holding `PhysicalExpr`.
2. **Exact PG 17/18 Multi-Level `NESTED PATH` Sibling UNION + Parent LEFT OUTER Semantics**:
   - Parent-to-child nesting is a **LEFT OUTER JOIN**: if all `NESTED` children of a parent item produce 0 rows, the parent item still emits 1 row with `NULL`s in all descendant columns.
   - Multiple sibling `NESTED PATH` clauses at the same level form a **UNION outer join** (NOT a Cartesian product): sibling `A` streams its rows with sibling `B`'s columns set to `NULL`, then sibling `B` streams its rows with sibling `A`'s columns set to `NULL`.
   - Rewriting this into nested `LATERAL jsonb_path_query` + `LEFT JOIN` + `UNION ALL` creates duplicate parent evaluation, breaks clean isolation between top-level `EMPTY ON ERROR` and column-level `ERROR ON ERROR`, and multiplies per-row `DependentJoin` pipeline rebuilds.
3. **Zero-Recompilation `LATERAL` Execution**: `DependentJoinOp` (`src/execution/operators/dependent_join.cpp`) rebuilds the RHS `PipelineExecutor` per outer row. Precompiling every constant `CompiledJsonPath` into immutable `std::shared_ptr<const jsonpath::CompiledJsonPath>` handles on `PhysicalJsonTableNode` guarantees zero JSONPath re-parsing across 1,000,000+ outer `LATERAL` rows.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals

1. **Full PG 17/18 `JSON_TABLE` SQL Grammar & Semantics**:
   ```sql
   [LATERAL] JSON_TABLE (
     context_item [FORMAT JSON [ENCODING UTF8]],
     path_expression [AS path_name]
     [PASSING { expr [FORMAT JSON [ENCODING UTF8]] AS var_name }, ...]
     COLUMNS (
       col_name FOR ORDINALITY
       | col_name data_type [PATH path_expr]
           [{NULL | ERROR | DEFAULT expr} ON EMPTY]
           [{NULL | ERROR | DEFAULT expr} ON ERROR]
       | col_name data_type FORMAT JSON [ENCODING UTF8] [PATH path_expr]
           [{WITHOUT | WITH [CONDITIONAL | UNCONDITIONAL]} [ARRAY] WRAPPER]
           [{KEEP | OMIT} QUOTES [ON SCALAR STRING]]
           [{NULL | ERROR | EMPTY [ARRAY | OBJECT] | DEFAULT expr} ON EMPTY]
           [{NULL | ERROR | EMPTY [ARRAY | OBJECT] | DEFAULT expr} ON ERROR]
       | col_name data_type EXISTS [PATH path_expr]
           [{TRUE | FALSE | UNKNOWN | ERROR} ON ERROR]
       | NESTED [PATH] path_expr [AS path_name] COLUMNS ( ... )
     )
     [{ERROR | EMPTY [ARRAY]} ON ERROR]
   ) [[AS] table_alias [(col_alias, ...)]]
   ```
2. **First-Class IR Across All Layers**:
   - `ast::JsonTableExpr` (`TableExprKind::JSON_TABLE`)
   - `BoundJsonTableRef` (`BoundTableRefKind::JSON_TABLE`)
   - `LogicalJsonTable` (`LogicalPlanKind::JSON_TABLE`)
   - `PhysicalJsonTableNode` (`PhysicalPlanKind::JSON_TABLE`)
   - `PhysicalJsonTableSource` (`src/execution/operators/json_table.cpp`)
3. **Implicit & Explicit `LATERAL` Integration**:
   - Implicit `LATERAL` in `FROM t, JSON_TABLE(t.doc, ...)` and `FROM t [INNER | LEFT | CROSS] JOIN JSON_TABLE(t.doc, ...) ON ...`, matching PostgreSQL 17/18 and RockSQL's existing `BindTableFuncExpr`.
   - Exact `42P01` rejection for `RIGHT JOIN` / `FULL JOIN` lateral references to the LHS.
   - Multi-level outer references (correlated subquery containing `JSON_TABLE` referencing both sibling `FROM` columns at `outer_depth == 1` and enclosing query columns at `outer_depth >= 2`), including inside `context_item`, `PASSING`, and column `DEFAULT <expr>`.
   - Full `Prepared Statement` / Extended Query `$n` parameter support inside `context_item`, `PASSING`, and `DEFAULT <expr>` (including `$n` type inference).
4. **Streaming O(Depth) Tree Cursor & Sound Column Pruning**:
   - Batched `DataChunk` emission (`<= kStandardVectorSize` rows/call), cooperative cancellation checks, `OperatorMemoryPool` tracking for active path item buffers, and `SET TimeZone` support in `.datetime()` and `TIMESTAMPTZ` conversions.
   - Sound 0/1 `projected_columns` mask in `column_pruning.cpp`: skips evaluating unreferenced **pure & fault-free** columns while NEVER pruning columns that can raise errors (`ERROR ON EMPTY` / `ERROR ON ERROR` / faulting `DEFAULT`) or have `VOLATILE` side effects, and ALWAYS running `NESTED` structural scans so row multiplicity never changes.
5. **Views, CTEs, Subqueries, Joins, Aggregates, and `EXPLAIN`**:
   - Seamless `CREATE VIEW ... AS SELECT ... FROM JSON_TABLE(...)` via native `pg_query_deparse_protobuf`, `WITH` CTE inlining/materialization (`cte_cost_optimizer.cpp`), `EXPLAIN` / `EXPLAIN ANALYZE` (`JsonTableScan`), and conservative AQE empty-build safety gating (`aqe_safety_gates.cpp`).

### Non-Goals

- **Custom `PLAN (...)` / `PLAN DEFAULT (...)` Clause**: Not supported in PostgreSQL 17/18 or `libpg_query` (`PgQuery__JsonTable` has no `plan` field); RockSQL implements the standard default plan (parent `LEFT OUTER` + sibling `UNION`).
- **No `TypeId::JSON` (OID `114`)**: Consistent with Stage 1 & Part 4A, a `JSON_TABLE` column declared as `json` is rejected with `0A000` (`FEATURE_NOT_SUPPORTED`) directing users to `jsonb`.
- **Non-UTF8 `ENCODING` (`UTF16` / `UTF32`)**: Rejected with `0A000`, matching PG 17/18 and Part 4A.
- **Non-Literal Row/Column `PATH` Expressions**: In PostgreSQL 17/18 grammar, `JSON_TABLE`'s root path, `NESTED PATH`, and column `PATH` clauses are strictly SQL string literals (`PgQuery__JsonTablePathSpec::string` is `A_Const`), compiled and validated at bind time (`42601` on invalid JSONPath syntax). Dynamic `$1` paths belong to `JSON_EXISTS`/`JSON_VALUE`/`JSON_QUERY` (Part 4A), not `JSON_TABLE`.

### Anti-Goals

- **Zero new third-party dependencies** in `vcpkg.json`.
- **Zero compile-firewall violations**: `python3 scripts/check_layer_deps.py` passes with 0 errors, 0 cycles, 0 `dynamic_cast`, 0 new `thread_local`, and every new or touched `.cpp` TU `<= 2,500` LOC (keep `parse_expr.cpp` [2,368 LOC] untouched except a 2-line `CloneJsonTable` forwarder; isolate new binder/execution logic cleanly).
- **Zero eager evaluation of untaken `DEFAULT <expr>`** and **zero error-swallowing via column pruning or AQE empty-build skip**.
- **Zero per-outer-row JSONPath recompilation** inside `LATERAL` loops.
- **Zero `ON ERROR` scope leaks**: top-level `EMPTY ON ERROR` MUST NOT swallow column-level `ERROR ON EMPTY`/`ERROR ON ERROR`, and hard interrupts (`QUERY_CANCELED`, `ADMIN_SHUTDOWN`, `OUT_OF_MEMORY`) MUST NEVER be caught by any `ON ERROR` clause.

---

## 3. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
|---|---|---|---|
| **A. First-Class `JSON_TABLE` IR + Streaming Tree Cursor Operator** | Dedicated `ast::JsonTableExpr` -> `BoundJsonTableRef` -> `LogicalJsonTable` -> `PhysicalJsonTableNode` -> `PhysicalJsonTableSource` reusing `sql_json_convert`, `CompiledJsonPath`, and `LogicalDependentJoin` / `PhysicalDependentJoin`. | Exact PG 17/18 lazy `DEFAULT`, exact sibling `UNION` + parent `LEFT OUTER` semantics in one O(depth) cursor, zero JSONPath recompilation in `LATERAL`, sound column pruning, clean `EXPLAIN`, 100% firewall-compliant. | **Selected** |
| **B. Rewrite `JSON_TABLE` into Nested `LATERAL jsonb_path_query` + `LEFT JOIN` + `UNION ALL`** | Desugar `JSON_TABLE` in Binder/LogicalPlanner into combinations of existing TVF + join + union nodes. | Sibling `NESTED` `UNION` outer joins require complex parent materialization/re-scans; top-level vs column-level `ON ERROR` separation is fragile; multiplies `DependentJoin` pipeline rebuild overhead per `NESTED` depth. | Rejected |
| **C. Lower `JSON_TABLE` into Existing `TableFunction` (`__json_table`)** | Implement `JSON_TABLE` as an internal `TableFunction` registered in `FunctionRegistry`. | `TableFunction::init` eagerly evaluates all args (breaks lazy `DEFAULT`), and Rule 2u forbids `src/function/` from owning `PhysicalExpr` trees. | Rejected |

---

## 4. Constraints & Codebase Invariants

1. **Module Firewall (`scripts/check_layer_deps.py`)**:
   - `common/base/expr_enums.hpp` (Tier 1): add `enum class JsonTableColKind : uint8_t` (depends only on `<cstdint>`).
   - `common/types/sql_json_convert.{hpp,cpp}` (Tier 2): add shared `FormatDefaultJsonTableColumnPath(std::string_view col_name)` and promote `MakeEmptyContainerValue(JsonBehaviorKind, const LogicalType&)` from `expr_eval_json.cpp` so both `PhysicalJsonExpr` and `PhysicalJsonTableSource` share one implementation.
   - `parser/` (Rule 2u): `<pg_query.h>` strictly confined to `src/parser/`; put `ParseJsonTable` and `CloneJsonTable` in `src/parser/parse_json.cpp` (currently 846 LOC) and add only a 4-line dispatch in `src/parser/parse_stmt.cpp` and a 2-line forwarder in `src/parser/parse_expr.cpp`.
   - `binder/` (Rule 2u): put `BindJsonTableExpr` in a dedicated `src/binder/bind_json_table.cpp` (keeps `bind_from_join.cpp` [1,153 LOC] and `bind_json.cpp` [808 LOC] concise and well below 2,500 LOC), sharing extracted helpers (`BindJsonContextExpr`, `BindJsonPassingArgs`, `BindJsonDefaultExpr`, `ValidateJsonQueryEmptyBehavior`) declared in `src/binder/binder_internal.hpp`.
   - `plan/` (Rule 2v): `PhysicalJsonTableNode` in `src/plan/physical_plan.hpp` may include `common/base/expr_enums.hpp` and `common/types/jsonpath.hpp` (for `std::shared_ptr<const jsonpath::CompiledJsonPath>`), with zero `binder/`, `parser/`, `optimizer/`, or `execution/` includes.
   - `execution/` (Rule 2v & 2ac): implement `PhysicalJsonTableSource` in `src/execution/operators/json_table.cpp` (declared in a new `src/execution/operators/json_table_operator.hpp` or `scan_operators.hpp` — using a dedicated `json_table_operator.hpp` avoids pulling `jsonpath.hpp` into unrelated scan TUs!).
2. **All Exhaustive Enum Switches Must Be Updated**:
   - `ast::TableExprKind`: `parse_stmt.cpp`, `parse_expr.cpp`, `bind_from_join.cpp`, `bind_cte.cpp`, `server/mdl_extractor.cpp`, `server/plan_cache_manager.cpp`, `server/session_txn.cpp`.
   - `BoundTableRefKind`: `bound_expr_visitor.hpp`, `bound_expr_utils.cpp`, `binder.cpp`, `bind_cte.cpp`, `logical_planner.cpp`, `correl_analysis.cpp`, `param_substitution.cpp`, `psp_dispatcher.cpp`.
   - `LogicalPlanKind`: `logical_plan.hpp`, `logical_plan_visitor.hpp`, `logical_planner.cpp`, `column_pruning.cpp`, `predicate_pushdown.cpp`, `dependent_join_pushdown.cpp`, `cte_cost_optimizer.cpp`, `constraint_rewrites.cpp`, `constraint_rewrites_joins.cpp`, `outer_join_simplify.cpp`, `logical_properties.cpp`, `equivalence_class.cpp`, `cost_model_logical.cpp`, `join_order_dphyp.cpp`, `physical_optimizer.cpp`.
   - `PhysicalPlanKind`: `physical_plan.hpp` (`ForEachPhysicalNodeExpr`), `explain.cpp`, `cost_model_physical.cpp`, `pipeline_builder.cpp`, `pipeline_builder_scans.cpp`, `aqe_safety_gates.cpp`.
3. **Nesting Depth Limit**: Enforce `kMaxJsonTableNestingDepth = 64` at bind time (`54000 PROGRAM_LIMIT_EXCEEDED`) so deeply malicious nested `NESTED PATH` SQL cannot overflow the C++ stack during bind/lowering/execution.

---

## 5. Detailed Architectural Design

### 5.1 Shared Enums & Common Conversion Helpers (`src/common/`)

#### `src/common/base/expr_enums.hpp`
```cpp
// Discriminator for `JSON_TABLE` column definitions (maps 1:1 to PG 17/18
// `JsonTableColumnType`).
enum class JsonTableColKind : uint8_t {
  ORDINALITY = 0,  // `name FOR ORDINALITY` (`INT4`, 1-based per scan level)
  REGULAR    = 1,  // `name type [PATH p] [ON EMPTY] [ON ERROR]` (`JSON_VALUE`)
  EXISTS     = 2,  // `name type EXISTS [PATH p] [ON ERROR]` (`JSON_EXISTS`)
  FORMATTED  = 3,  // `name type FORMAT JSON [PATH p] [WRAPPER] [QUOTES] [ON EMPTY] [ON ERROR]` (`JSON_QUERY`)
  NESTED     = 4,  // `NESTED [PATH] p [AS name] COLUMNS (...)`
};
```

#### `src/common/types/sql_json_convert.{hpp,cpp}`
Add two clean Tier-2 helpers:
1. **`std::string FormatDefaultJsonTableColumnPath(std::string_view col_name)`**:
   - Formats `lax $."<escaped>"` escaping `\"`, `\\`, and control characters (`\b`, `\f`, `\n`, `\r`, `\t`, `\u00XX`) per SQL/JSON path string literal rules so any valid SQL identifier (including quoted identifiers containing quotes, spaces, backslashes, or Unicode) produces a valid canonical JSONPath targeting that exact member key.
2. **`Result<Value> MakeEmptyContainerValue(JsonBehaviorKind behavior, const LogicalType& target_type)`**:
   - Promoted from `src/execution/expr/expr_eval_json.cpp` so both `PhysicalJsonExpr` (`JSON_QUERY`) and `PhysicalJsonTableSource` (`FORMATTED` columns) share identical `EMPTY ARRAY` / `EMPTY OBJECT` materialization across `JSONB`, `TEXT`, `BYTEA`, `ARRAY`, and `STRUCT`.

---

### 5.2 Parser & Unbound AST (`src/parser/`)

#### `src/parser/ast.hpp`
Add `TableExprKind::JSON_TABLE`, `ast::JsonTableColumnDef`, and `ast::JsonTableExpr : TableExpr`:

```cpp
struct JsonTableColumnDef {
  JsonTableColKind kind = JsonTableColKind::REGULAR;
  std::string name;                          // empty for `NESTED`
  std::optional<TypeRef> type_ref;           // set for REGULAR / EXISTS / FORMATTED
  std::optional<std::string> path_str;       // explicit PATH or NESTED path literal
  std::string path_name;                     // optional `AS path_name` on NESTED
  JsonFormatKind format = JsonFormatKind::DEFAULT;  // JSON for FORMATTED
  JsonWrapperKind wrapper = JsonWrapperKind::UNSPEC;
  JsonQuotesKind quotes = JsonQuotesKind::UNSPEC;
  JsonBehaviorClause on_empty;
  JsonBehaviorClause on_error;
  std::vector<JsonTableColumnDef> nested_columns;  // non-empty for NESTED
};

struct JsonTableExpr : TableExpr {
  std::unique_ptr<Expr> context_expr;
  JsonFormatKind context_format = JsonFormatKind::DEFAULT;
  std::string root_path_str;
  std::string root_path_name;                // optional `AS path_name`
  std::vector<JsonPassingArg> passing;
  std::vector<JsonTableColumnDef> columns;
  JsonBehaviorKind on_error = JsonBehaviorKind::UNSPEC;  // EMPTY_ARRAY (default) or ERROR
  std::string alias;
  std::vector<std::string> col_aliases;
  bool is_lateral = false;

  JsonTableExpr();
  ~JsonTableExpr() override;
};
```

#### `src/parser/parse_json.cpp` — `ParseJsonTable(const PgQuery__JsonTable& jt)` & `CloneJsonTable`
- Reuses `ParseJsonValueExpr`, `ParseJsonFormat`, `ParseJsonPassingArgs`, `ParseJsonBehavior`, `ParseJsonWrapper`, `ParseJsonQuotes`, and `ParseTypeName` (which already rejects `json` with `0A000`!).
- Extracts `pathspec->string` (`A_Const` string literal -> `root_path_str`) and optional `pathspec->name` (`root_path_name`).
- Validates top-level `jt.on_error`:
  - `nullptr` or `EMPTY_ARRAY` / `EMPTY` -> `JsonBehaviorKind::EMPTY_ARRAY` (PG default: empty on error).
  - `ERROR` -> `JsonBehaviorKind::ERROR`.
  - Any other behavior (e.g., `NULL`, `DEFAULT`, `TRUE`) -> `SYNTAX_ERROR` (`42601`).
- Recursively parses each `PgQuery__JsonTableColumn`:
  - `JTC_FOR_ORDINALITY`: validates `name` non-empty.
  - `JTC_REGULAR`: parses `type_name`, optional `pathspec`, `on_empty`, `on_error` (rejects `WRAPPER`/`QUOTES` if present).
  - `JTC_FORMATTED`: parses `type_name`, `format` (`ParseJsonFormat`, enforcing `ENCODING UTF8` if specified), optional `pathspec`, `wrapper`, `quotes`, `on_empty`, `on_error`.
  - `JTC_EXISTS`: parses `type_name`, optional `pathspec`, `on_error` (validates only `TRUE`/`FALSE`/`UNKNOWN`/`ERROR`/`UNSPEC` on error).
  - `JTC_NESTED`: parses required `pathspec` (`path_str`, optional `path_name`) and recursively parses `columns` (rejects empty `COLUMNS ()`).
- Parses optional `jt.alias` (`aliasname` and `colnames` -> `alias`, `col_aliases`) and `jt.lateral != 0`.
- `src/parser/parse_stmt.cpp`: add `case PG_QUERY__NODE__NODE_JSON_TABLE: return ParseJsonTable(*node->json_table);`.
- `src/parser/parse_expr.cpp`: add `case ast::TableExprKind::JSON_TABLE: return CloneJsonTable(static_cast<const ast::JsonTableExpr&>(tbl));`.

#### Server AST Walkers (`mdl_extractor.cpp`, `plan_cache_manager.cpp`, `session_txn.cpp`, `bind_cte.cpp`)
Walk `jt.context_expr`, `jt.passing[i].expr`, and recursively every `col.on_empty.default_expr` / `col.on_error.default_expr` (across nested `col.nested_columns`) so subqueries referencing tables/CTEs inside `JSON_TABLE` expressions participate properly in MDL locking, plan cache invalidation, read-only transaction guards, and recursive CTE reference checking!

---

### 5.3 Binder (`src/binder/`)

#### Shared Tree Plan Model (`BoundJsonTablePlan`)
To keep `BoundJsonTableRef`, `LogicalJsonTable`, and `PhysicalJsonTableNode` mirror-symmetric with zero redundant flattening logic, represent the nested scan structure directly as a recursive tree whose leaf columns carry their exact flattened `output_col_idx`:

```cpp
// In `src/binder/bound_stmt.hpp`:
struct BoundJsonTableColumn {
  JsonTableColKind kind = JsonTableColKind::REGULAR;  // never NESTED here
  std::string name;
  LogicalType type{TypeId::INVALID};
  size_t output_col_idx = 0;  // 0-based index in flattened output schema
  std::string path_canonical; // validated canonical JSONPath (empty for ORDINALITY)
  JsonFormatKind format = JsonFormatKind::DEFAULT;
  JsonWrapperKind wrapper = JsonWrapperKind::NONE;
  JsonQuotesKind quotes = JsonQuotesKind::KEEP;
  JsonBehaviorKind on_empty = JsonBehaviorKind::UNSPEC;
  std::unique_ptr<BoundExpr> on_empty_expr;
  JsonBehaviorKind on_error = JsonBehaviorKind::UNSPEC;
  std::unique_ptr<BoundExpr> on_error_expr;
};

struct BoundJsonTablePlanNode {
  std::string path_canonical;  // validated canonical JSONPath for this scan level
  std::string path_name;       // optional `AS path_name`
  std::vector<BoundJsonTableColumn> columns;
  std::vector<std::unique_ptr<BoundJsonTablePlanNode>> nested_children;
};

struct BoundJsonTableRef : BoundTableRef {
  std::unique_ptr<BoundExpr> context_expr;
  JsonFormatKind context_format = JsonFormatKind::DEFAULT;
  std::vector<BoundJsonPassingArg> passing;
  std::unique_ptr<BoundJsonTablePlanNode> root_plan;
  JsonBehaviorKind on_error = JsonBehaviorKind::EMPTY_ARRAY;  // EMPTY_ARRAY or ERROR
  std::string alias;
  std::vector<ColumnSchema> columns;  // flattened output schema (with col_aliases applied)
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;
  bool is_lateral = false;
  std::vector<ColumnBinding> lateral_outer_bindings;
};
```

#### Binding Rules (`src/binder/bind_json_table.cpp`)
1. **Implicit & Explicit `LATERAL` Scoping**:
   - Mirror `BindTableFuncExpr` (`src/binder/bind_from_join.cpp:648-715`) identically:
     - When `lateral_ctx != nullptr && !lateral_ctx->tables.empty()`, bind `context_expr`, `passing`, and every column's `on_empty_expr` / `on_error_expr` under `arg_ctx` (`arg_ctx.parent = lateral_ctx`, `arg_ctx.allow_aggregates = false`, `arg_ctx.allow_window_funcs = false`).
     - On `42P01`/`42703` error with non-empty `forbidden_lateral_ctx`, re-probe to emit PG's exact `42P01` `"the combining JOIN type must be INNER or LEFT for a LATERAL reference"`.
     - After binding all expressions, scan every bound expression with `CollectExprOuterBindingsAtDepth(..., /*target_depth=*/1, &lat_set)`.
     - If `!lat_set.empty()` -> `eff_is_lateral = true`, populate `lateral_outer_bindings`.
     - Else -> call `DecrementOuterDepthsInExpr(..., /*min_depth=*/2)` on all bound expressions so any enclosing-query references remain at exact `outer_depth`.
2. **`context_expr` & `PASSING` Binding**:
   - Reuse shared helpers extracted from `BindJsonQueryExpr` (`src/binder/bind_json.cpp`):
     - `FORMAT JSON`: accepts `JSONB`, `TEXT`, `BYTEA`, `SQL_NULL` (propagating `TEXT` to `$n`).
     - `FORMAT DEFAULT`: accepts `JSONB`, string literal auto-cast to `JSONB`, `SQL_NULL` (propagating `JSONB` to `$n`); rejects other types with `DATATYPE_MISMATCH` (`42804`).
     - `PASSING`: rejects duplicate variable names? Wait — check PG 17/18: in PG `JSON_TABLE` (and `JSON_EXISTS`/`VALUE`/`QUERY`), duplicate `PASSING` names are rejected with `42701` (`DUPLICATE_COLUMN` / `SYNTAX_ERROR` `"duplicate JSON_TABLE PASSING variable"`). Keep consistent with Part 4A (`BindJsonPassingArgs`) and reject `JSONPATH` args (`42804`).
3. **Path Names & Flattened Schema Validation**:
   - Maintain `std::unordered_set<std::string> seen_col_names` and `std::unordered_set<std::string> seen_path_names`.
   - Validate `root_path_str` via `jsonpath::ParseAndCanonicalizeJsonPath` (`42601` on invalid syntax). Record non-empty `root_path_name` (duplicate -> `42601` `SYNTAX_ERROR`).
   - Enforce nesting depth `<= 64` (`54000 PROGRAM_LIMIT_EXCEEDED`).
   - Walk `columns` recursively in left-to-right declaration order so `output_col_idx` matches exact SQL output order (`0, 1, ..., N-1`):
     - **`ORDINALITY`**:
       - Reject duplicate `name` (`42701 DUPLICATE_COLUMN`).
       - Type = `LogicalType{TypeId::INT4}` (matches PG 17/18 `integer`).
       - Enforce at most one `FOR ORDINALITY` per scan level? No — PG 17/18 actually ALLOWS multiple `FOR ORDINALITY` columns at the same or different levels (each tracks its own scan level's 1-based ordinal); supporting arbitrary `FOR ORDINALITY` columns per level is trivial and 100% PG-compliant!
     - **`REGULAR` (`JSON_VALUE` semantics)**:
       - Resolve `type_ref` via `Binder::ResolveTypeRef`; reject `ARRAY` / `STRUCT` (`42804`, matching `JSON_VALUE`) and reject `JSON` (already rejected in parser with `0A000`).
       - Default `path` when omitted: `sql_json::FormatDefaultJsonTableColumnPath(col.name)`, then validate via `ParseAndCanonicalizeJsonPath`.
       - Default `on_empty = NULL_VAL`, `on_error = NULL_VAL`; reject `EMPTY_ARRAY` / `EMPTY_OBJECT` / `TRUE_VAL` / `FALSE_VAL` / `UNKNOWN_VAL` on `REGULAR` columns (`42601`).
       - Bind `on_empty.default_expr` / `on_error.default_expr` coerced to `col_type` via shared `BindJsonDefaultExpr`.
     - **`FORMATTED` (`JSON_QUERY` semantics)**:
       - Resolve `type_ref` via `Binder::ResolveTypeRef`.
       - Default `path` when omitted: `FormatDefaultJsonTableColumnPath(col.name)`, validated via `ParseAndCanonicalizeJsonPath`.
       - Default `wrapper = NONE`, `quotes = KEEP`; reject explicit `KEEP`/`OMIT QUOTES` when `type == JSONB` (`42601`), matching `JSON_QUERY`.
       - Default `on_empty = NULL_VAL`, `on_error = NULL_VAL`; validate `EMPTY_ARRAY`/`EMPTY_OBJECT` against `type` (`JSONB`/`TEXT`/`BYTEA`/`ARRAY` or `STRUCT`, matching `JSON_QUERY`).
       - Bind `DEFAULT` expressions coerced to `col_type`.
     - **`EXISTS` (`JSON_EXISTS` semantics)**:
       - Resolve `type_ref` via `Binder::ResolveTypeRef`; validate `BOOLEAN` castability strictly via `col_type.id == TypeId::BOOLEAN || Value::MakeBool(true).CastTo(col_type).ok()` — matching PostgreSQL 17/18 and RockSQL's `Value::CastTo` (`BOOLEAN`, `INT4` [incl. `INT2`/`SMALLINT` aliases], `INT8`, `TEXT`), and rejecting non-castable types such as `JSONB` with `42804` (`DATATYPE_MISMATCH`).
       - Default `path` when omitted: `FormatDefaultJsonTableColumnPath(col.name)`, validated via `ParseAndCanonicalizeJsonPath`.
       - Default `on_error = FALSE_VAL`; allow `TRUE_VAL`, `FALSE_VAL`, `UNKNOWN_VAL`, `ERROR` (reject `DEFAULT`/`NULL`/`EMPTY_*` with `42601`).
     - **`NESTED`**:
       - Validate non-empty `path_str` via `ParseAndCanonicalizeJsonPath`.
       - Check non-empty `path_name` against `seen_path_names` (duplicate -> `42601`).
       - Recursively bind `nested_columns` at `depth + 1` into a child `BoundJsonTablePlanNode`.
   - Reject if total flattened leaf columns == 0 (`42601` `"JSON_TABLE must define at least one column"`).
   - Apply optional `alias` (default `"json_table"`) and `col_aliases` (reject if `col_aliases.size() > columns.size()` with `42601` `"table ... has N columns available but M columns specified"`, and check duplicate aliases -> `42701`).
   - Allocate `table_index = AllocateTableIndex()`, register columns into `BindContext::tables` (`TableScopeEntry`), and return `BoundJsonTableRef`.
   - **Important `Binder` rule**: `JSON_TABLE` inside a `SELECT` expression (not `FROM`) is already rejected by PG grammar; inside `UPDATE ... FROM` / `DELETE ... USING`, `BindFromClause` automatically supports `JSON_TABLE` once `BindTableRef` handles `TableExprKind::JSON_TABLE`!

---

### 5.4 Logical Plan & Optimizer Integration (`src/optimizer/`)

#### `LogicalJsonTable` (`src/optimizer/logical_plan.hpp`)
```cpp
// First-class SQL/JSON relational projection (`FROM [LATERAL] JSON_TABLE(...)`).
// Leaf node (`children.empty()`); `LATERAL` correlations are wrapped above it
// automatically by `LogicalPlanner::BuildJoinFromRef` as `LogicalDependentJoin`.
struct LogicalJsonTable : LogicalPlanNode {
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;
  std::unique_ptr<BoundExpr> context_expr;
  JsonFormatKind context_format = JsonFormatKind::DEFAULT;
  std::vector<BoundJsonPassingArg> passing;
  std::unique_ptr<BoundJsonTablePlanNode> root_plan;
  JsonBehaviorKind on_error = JsonBehaviorKind::EMPTY_ARRAY;
  std::string alias;
  // Optional 0/1 output column projection mask (`empty()` = all columns).
  // Only pure, fault-free unreferenced columns may be marked `0`.
  std::vector<uint8_t> projected_columns;

  LogicalJsonTable(...);
};
```

#### Optimizer Pass Matrix
1. **`logical_plan_visitor.hpp`** (`ForEachLogicalNodeExprMut` & `ForEachLogicalNodeExpr`):
   - Recursively visit `jt.context_expr`, every `jt.passing[i].expr`, and every leaf column's `on_empty_expr` / `on_error_expr` across `jt.root_plan`.
   - Because `correl_analysis.cpp`, `constant_folding.cpp`, `expr_properties.cpp`, and `constraint_rewrites.cpp` all traverse expressions via `ForEachLogicalNodeExpr[Mut]`, they automatically see every expression inside `LogicalJsonTable`!
2. **`logical_planner.cpp`**:
   - `BuildFromPlan`: `case BoundTableRefKind::JSON_TABLE:` builds `LogicalJsonTable` with sequential `bindings = MakeSequentialBindings(jt.table_index, jt.columns.size())`.
   - `BuildJoinFromRef`: automatically detects depth-1 outer references inside `LogicalJsonTable` via `CollectLogicalPlanOuterBindings` (which uses `ForEachLogicalNodeExpr`) and wraps `LogicalDependentJoin` around `(left, LogicalJsonTable)` seamlessly!
   - `ShiftRemainingOuterDepthsInPlan`: automatically shifts remaining outer depths >= 2 via `ForEachLogicalNodeExprMut`.
3. **`dependent_join_pushdown.cpp`**:
   - `CanPushDependentJoin`: return `false` for `LogicalPlanKind::JSON_TABLE` when correlated (same as `TABLE_FUNC`), so `LogicalDependentJoin` lowers directly to `PhysicalDependentJoinNode` without attempting Neumann-Kemper unnesting.
4. **`column_pruning.cpp` (Sound Fault-Preserving Projection Mask)**:
   - Handle `LogicalPlanKind::JSON_TABLE` alongside `TABLE_FUNC` in `PruneScanOrCteNode`:
   - Walk all leaf `BoundJsonTableColumn`s across `jt.root_plan` to build a per-`output_col_idx` `can_prune[i]` flag:
     - `ORDINALITY`: `can_prune = true`.
     - `REGULAR` / `FORMATTED`: `can_prune = (col.on_empty != ERROR && col.on_error != ERROR && (col.on_empty_expr == nullptr || IsSafeToPruneUnusedExpr(col.on_empty_expr.get())) && (col.on_error_expr == nullptr || IsSafeToPruneUnusedExpr(col.on_error_expr.get())))`.
     - `EXISTS`: `can_prune = (col.on_error != ERROR)`.
   - Set `mask[i] = (needed_bindings.contains(jt.bindings[i]) || !can_prune[i]) ? 1u : 0u`.
   - `NESTED` structural scans are ALWAYS executed regardless of `mask` so row counts stay 100% identical!
5. **`predicate_pushdown.cpp`**: leaf barrier (`WrapWithFilterIfNonEmpty`).
6. **`cte_cost_optimizer.cpp`**: deep-clone `LogicalJsonTable` (cloning `context_expr`, `passing`, and `root_plan` with `RemapOwnedExpr` on all expressions) so CTEs containing `JSON_TABLE` inline cleanly.
7. **`constraint_rewrites.cpp` / `constraint_rewrites_joins.cpp` / `outer_join_simplify.cpp`**:
   - Treat `LogicalJsonTable` conservatively as potentially faulting (same as `TABLE_FUNC`), so outer-join elimination NEVER drops a `JSON_TABLE` side that could raise runtime errors.
8. **`logical_properties.cpp` & `cost_model_logical.cpp` & `cost_model_physical.cpp`**:
   - Estimate cardinality (e.g., `kDefaultJsonTableRows = 10.0`, scaled conservatively by `2^nested_depth` capped at `1000.0` when `NESTED` levels exist; `not_null_cols` includes top-level `FOR ORDINALITY` columns only; `unique_key_sets` includes top-level `FOR ORDINALITY` ONLY when `root_plan->nested_children.empty()`!).
   - Cost model prices `JSON_TABLE` alongside `TABLE_FUNC` (`estimated_rows * cpu_tuple_cost + path_eval_cost`).
9. **`join_order_dphyp.cpp`**: leaf case returning `OptimizeNode` directly.
10. **`physical_optimizer.cpp`**: lowers `LogicalJsonTable` -> `PhysicalJsonTableNode`:
    - Lowers `context_expr`, `passing[i].expr`, and every column's `on_empty_expr` / `on_error_expr` using `LowerBoundExprToPhysical(..., lctx)` (resolving any `BoundOuterColRefExpr` into `PhysicalOuterColRefExpr` against `lctx.outer_slot_stack`!).
    - **Precompiles every `path_canonical`** across `root_plan` (scan paths AND column paths) via `jsonpath::ParseJsonPath(path_canonical)` into immutable `std::shared_ptr<const jsonpath::CompiledJsonPath>` handles stored directly on `PhysicalJsonTablePlanNode`!

---

### 5.5 Physical Plan, Explain & Execution Engine (`src/plan/`, `src/execution/`)

#### `PhysicalJsonTableNode` (`src/plan/physical_plan.hpp`)
```cpp
struct PhysicalJsonTableColumn {
  JsonTableColKind kind = JsonTableColKind::REGULAR;
  std::string name;
  LogicalType type{TypeId::INVALID};
  size_t output_col_idx = 0;
  std::shared_ptr<const jsonpath::CompiledJsonPath> compiled_path;  // nullptr for ORDINALITY
  JsonFormatKind format = JsonFormatKind::DEFAULT;
  JsonWrapperKind wrapper = JsonWrapperKind::NONE;
  JsonQuotesKind quotes = JsonQuotesKind::KEEP;
  JsonBehaviorKind on_empty = JsonBehaviorKind::UNSPEC;
  std::unique_ptr<PhysicalExpr> on_empty_expr;
  JsonBehaviorKind on_error = JsonBehaviorKind::UNSPEC;
  std::unique_ptr<PhysicalExpr> on_error_expr;
  bool on_empty_volatile = false;
  bool on_error_volatile = false;
};

struct PhysicalJsonTablePlanNode {
  std::shared_ptr<const jsonpath::CompiledJsonPath> compiled_path;
  std::string path_name;
  std::vector<PhysicalJsonTableColumn> columns;
  std::vector<std::unique_ptr<PhysicalJsonTablePlanNode>> nested_children;
};

struct PhysicalJsonTableNode : PhysicalPlanNode {
  std::unique_ptr<PhysicalExpr> context_expr;
  JsonFormatKind context_format = JsonFormatKind::DEFAULT;
  std::vector<PhysicalJsonPassingArg> passing;
  std::unique_ptr<PhysicalJsonTablePlanNode> root_plan;
  JsonBehaviorKind on_error = JsonBehaviorKind::EMPTY_ARRAY;
  std::string alias;
  std::vector<uint8_t> projected_columns;

  PhysicalJsonTableNode(...);
};
```
- `ForEachPhysicalNodeExpr` (`src/plan/physical_plan.hpp`): visits `context_expr`, every `passing[i].expr`, and recursively every column's `on_empty_expr` / `on_error_expr` across `root_plan`.
- `src/plan/explain.cpp`: renders `"JsonTableScan"` (with alias if non-default, e.g. `"JsonTableScan on jt"`), plus any attached `InitPlan`/`SubPlan` labels.
- `src/execution/aqe_safety_gates.cpp`: `case PhysicalPlanKind::JSON_TABLE: return false;` (conservative fault safety for empty-build skip).

#### Streaming Tree Cursor Execution (`src/execution/operators/json_table_operator.hpp` & `src/execution/operators/json_table.cpp`)

`PhysicalJsonTableSource final : public PhysicalSource` drives execution cleanly without materializing the full expanded table:

1. **Initialization (Lazy on First `GetData` Call, Latched `init_error_`)**:
   - Evaluates `context_expr` against 1-row `one_row_dummy_` + `exec_ctx_` (resolving `PhysicalOuterColRefExpr` from `exec_ctx_->state.outer_rows` automatically in `LATERAL` joins!).
   - If `context_val.IsNull()` -> immediately mark `finished_ = true` (0 rows emitted).
   - Coerces `context_val` via `sql_json::CoerceJsonInputToBinary(context_val, context_format_, /*check_unique_keys=*/false, /*is_context_item=*/true, tz)`:
     - On hard interrupt -> propagate immediately.
     - On SQL/JSON error -> if top-level `on_error_ == ERROR`, latch & return error; else (`EMPTY_ARRAY`) mark `finished_ = true` (0 rows).
   - Evaluates all `passing` expressions once against `one_row_dummy_` + `exec_ctx_`, coercing each non-null arg via `CoerceJsonInputToBinary` and building `vars_jsonb_` via `jsonb::BuildBinaryJsonbObject`:
     - On error -> apply top-level `on_error_` (except hard interrupts).
   - Evaluates root `root_plan_->compiled_path` against `root_context_jsonb_` via `jsonpath::EvalJsonPathQueryCore(..., opts)` (`opts.tz = tz`, `opts.silent = false`, `opts.vars_jsonb = vars_jsonb_`):
     - On `ERROR`: if hard interrupt -> propagate; else if top-level `on_error_ == ERROR` -> return error; else mark `finished_ = true` (0 rows).
     - On `EMPTY` (0 items) -> mark `finished_ = true` (0 rows).
     - Otherwise store root `items` into `root_cursor_.items` (reserving their heap byte size on `tracker_`!).

2. **Recursive Streaming `PlanCursor` State Machine**:
   Each `PlanCursor` mirrors one `PhysicalJsonTablePlanNode` in the tree:
   ```cpp
   struct PlanCursor {
     const PhysicalJsonTablePlanNode* plan = nullptr;
     std::vector<std::string> items;   // active JSONB items for current parent item
     uint64_t tracked_item_bytes = 0;  // reserved in `OperatorMemoryPool`
     size_t item_idx = 0;
     int32_t ordinal = 0;              // 1-based FOR ORDINALITY counter
     bool item_loaded = false;         // true once `cached_vals` / children initialized for `item_idx`
     bool leaf_emitted = false;        // for leaf plan nodes (no nested_children)
     size_t active_child = 0;          // 0..nested_children.size() (sibling UNION index)
     bool child_opened = false;
     bool any_child_emitted = false;   // tracks whether ANY sibling emitted >= 1 row
     std::vector<std::optional<Value>> cached_vals;  // per-item cache for non-volatile cols
     std::vector<PlanCursor> children;
   };
   ```

   **Exact `AdvanceOneRow(PlanCursor& cur, std::vector<Value>* row_out)` Algorithm**:
   - Returns `Result<bool>` (`true` = 1 row populated into `row_out`, `false` = `cur` exhausted for its current parent item):
   - Loop while `cur.item_idx < cur.items.size()`:
     1. Check cooperative cancellation every `kCancelCheckStride` rows (`exec_ctx_->CheckCancelled()`).
     2. If `!cur.item_loaded`:
        - Increment `cur.ordinal` (`cur.ordinal += 1`).
        - Clear `cur.cached_vals` (size `cur.plan->columns.size()`).
        - Reset `cur.leaf_emitted = false`, `cur.active_child = 0`, `cur.child_opened = false`, `cur.any_child_emitted = false`.
        - Set `cur.item_loaded = true`.
     3. **Leaf scan node (`cur.children.empty()`)**:
        - If `!cur.leaf_emitted`:
          - Set `cur.leaf_emitted = true`.
          - Populate THIS level's columns into `*row_out` (evaluated lazily against `cur.items[cur.item_idx]` and `cur.ordinal`; skipped for pruned `mask == 0` columns leaving `SQL_NULL`).
          - Return `true`!
        - Else advance `cur.item_idx++`, `cur.item_loaded = false`, continue loop.
     4. **Internal scan node (`!cur.children.empty()`)**:
        - While `cur.active_child < cur.children.size()`:
          - `PlanCursor& child = cur.children[cur.active_child];`
          - If `!cur.child_opened`:
            - Open `child` against `cur.items[cur.item_idx]` (`OpenChildCursor(child, cur.items[cur.item_idx])`):
              - Resets `child.ordinal = 0`, `child.item_idx = 0`, `child.item_loaded = false`.
              - Evaluates `child.plan->compiled_path` against `cur.items[cur.item_idx]`:
                - On hard interrupt -> propagate immediately.
                - On SQL/JSON error: if top-level `on_error_ == ERROR` -> return error; else (`EMPTY_ARRAY`) `child.items.clear()` (0 items).
            - Set `cur.child_opened = true`.
          - Call `auto child_has_row = AdvanceOneRow(child, row_out);` (propagating errors).
          - If `child_has_row.value()`:
            - `cur.any_child_emitted = true;`
            - Populate THIS level's columns into `*row_out` (from `cur.cached_vals` or evaluated lazily on first emission of this parent item, and re-evaluated if a column's taken `DEFAULT` is volatile!).
            - Return `true`! (Note: `row_out` starts every row pre-initialized to typed `SQL_NULL`s, so every inactive sibling `j != active_child` automatically has `SQL_NULL` in all its columns!)
          - Else (`child` exhausted):
            - Release `child.items` memory back to `tracker_` immediately!
            - `cur.active_child++`, `cur.child_opened = false`.
        - All siblings `0..K-1` finished for `cur.item_idx`:
          - If `!cur.any_child_emitted`:
            - Parent `LEFT OUTER` preservation! Populate THIS level's columns into `*row_out` (all descendant columns remain `SQL_NULL`), advance `cur.item_idx++`, `cur.item_loaded = false`, and return `true`!
          - Else advance `cur.item_idx++`, `cur.item_loaded = false`, continue loop.
   - When `cur.item_idx >= cur.items.size()`: release `cur.items` memory back to `tracker_` and return `false`.

3. **Per-Column Evaluation (`EvalColumnValue`)**:
   - If `projected_columns` is non-empty and `projected_columns[col.output_col_idx] == 0`: leave `Value::Null(col.type)` (sound because `column_pruning.cpp` already proved it pure & fault-free!).
   - **`ORDINALITY`**: `Value::MakeInt4(cur.ordinal)`.
   - **`EXISTS`**:
     - Calls `jsonpath::EvalJsonPathExists(item_jsonb, *col.compiled_path, opts)`.
     - Maps `FOUND` -> `bool`, `ERROR` -> hard interrupt propagates, else `col.on_error` (`FALSE`/`TRUE`/`UNKNOWN` -> `NULL`/`ERROR` -> raise).
     - If `col.type.id != TypeId::BOOLEAN` and non-null: cast via `val.CastTo(col.type)`.
   - **`REGULAR` (`JSON_VALUE`)**:
     - Calls `jsonpath::EvalJsonPathQueryCore(item_jsonb, *col.compiled_path, opts)` -> `sql_json::ConvertJsonValueResult(qres, col.type, tz)`.
     - Dispatches `VALUE` / `EMPTY` / `ERROR` via shared lazy behavior helper (evaluating `col.on_empty_expr` / `col.on_error_expr` against `one_row_dummy_` + `exec_ctx_` ONLY when that branch is taken!).
   - **`FORMATTED` (`JSON_QUERY`)**:
     - Calls `jsonpath::EvalJsonPathQueryCore(item_jsonb, *col.compiled_path, opts)` -> `sql_json::ConvertJsonQueryResult(qres, col.type, col.wrapper, col.quotes, tz)`.
     - Dispatches `VALUE` / `EMPTY` / `ERROR` (including `EMPTY_ARRAY` / `EMPTY_OBJECT` via `sql_json::MakeEmptyContainerValue` and lazy `DEFAULT <expr>`).
   - **Per-Parent-Item Caching Rule**:
     - On an internal `PlanCursor` (parent of `NESTED`), cache `EvalColumnValue` in `cur.cached_vals[k]` on the first emitted row for `cur.item_idx` whenever `!col.on_empty_volatile && !col.on_error_volatile`. If a column's `DEFAULT` expression is volatile (e.g., `nextval(...)`), bypass the cache so every emitted child row evaluates it faithfully per PG 17/18.
     - Note: `on_empty_volatile` / `on_error_volatile` are computed once at lowering time via `optimizer_detail::ExprHasVolatileOrSubquery(...)` (or checking volatility of `BoundExpr` in `physical_optimizer.cpp`).

4. **Batching, Memory Accounting & Lifecycle**:
   - `GetData(DataChunk* chunk)` resets `chunk`, loops up to `kStandardVectorSize` rows calling `AdvanceOneRow(root_cursor_, &row_scratch_)`, writes each `row_scratch_[c]` into `chunk->data(c).SetValue(out_row, ...)`, sets `chunk->SetCardinality(out_row)`, and returns `HAVE_MORE_OUTPUT` or `FINISHED`.
   - `Close()` flushes `tracker_.PeakBytes()` to `PipelineTelemetryTable` and releases all `PlanCursor::items` buffers cleanly (even on early `LIMIT`, error, or cancellation).

---

## 6. Edge Cases & PostgreSQL 17/18 Parity Checklist

| Scenario | Expected PG 17/18 Behavior | Design Handling |
|---|---|---|
| `context_item` is SQL `NULL` | 0 rows emitted (no error even with `ERROR ON ERROR`) | Early `finished_ = true` before path eval |
| `context_item` invalid JSON text with `FORMAT JSON` | `EMPTY ON ERROR` (default) -> 0 rows; `ERROR ON ERROR` -> `22032` | Checked during source init via top-level `on_error_` |
| Root path `strict $.missing` | `EMPTY ON ERROR` -> 0 rows; `ERROR ON ERROR` -> `2203A` | Checked on root `EvalJsonPathQueryCore` |
| `NESTED PATH 'strict $.missing[*]'` | Top-level `EMPTY ON ERROR` -> parent row preserved with NULL child cols; top-level `ERROR ON ERROR` -> `2203A` | Checked inside `OpenChildCursor` |
| Top-level `EMPTY ON ERROR` + column `ERROR ON ERROR` | Column error MUST still raise (not swallowed by top-level `EMPTY`) | Top-level `on_error_` applies strictly to context/passing/row paths |
| Column `DEFAULT (1 / 0) ON EMPTY` when path hits | Never evaluated; returns matched value | Lazy evaluation inside `EvalColumnValue` |
| Column `DEFAULT (1 / 0) ON EMPTY` when path is empty | Evaluates and raises `22012` | Evaluated only on `EMPTY` outcome |
| Unreferenced column with `ERROR ON ERROR` | MUST still raise error | `column_pruning.cpp` sets `mask[i] = 1` for faulting/volatile cols |
| Sibling `NESTED` `A` (2 rows) + `B` (3 rows) | 5 rows (`A` rows have `B=NULL`, `B` rows have `A=NULL`), NOT 6 | Sequential sibling loop in `AdvanceOneRow` |
| Sibling `NESTED` `A` (2 rows) + `B` (0 rows) | 2 rows (`A` rows with `B=NULL`; no extra blank row for `B`) | `cur.any_child_emitted == true` suppresses fallback row |
| Sibling `NESTED` `A` (0 rows) + `B` (0 rows) | 1 parent row with all `A` and `B` columns `NULL` | `!cur.any_child_emitted` emits 1 parent fallback row |
| `FOR ORDINALITY` across `NESTED` levels | `INT4`, 1-based, resets to 1 on each new parent item; `NULL` on NULL-padded parent row | Per-`PlanCursor` `int32_t ordinal` reset in `OpenChildCursor` |
| Implicit `LATERAL` (`FROM t, JSON_TABLE(t.doc, ...)`) | Allowed automatically; `LEFT JOIN JSON_TABLE(...) ON TRUE` preserves unmatched LHS rows | Existing `BindJoinTableExpr` + `LogicalDependentJoin` |
| `RIGHT JOIN` / `FULL JOIN` with LHS reference | Rejected with `42P01` | Re-probe `forbidden_lateral_ctx` in `BindJsonTableExpr` |
| `JSON_TABLE` inside `CREATE VIEW` | Persists and re-queries losslessly across restart | `pg_query_deparse_protobuf` natively deparses `PgQuery__JsonTable` |
| `SET TimeZone` + `.datetime()` or `TIMESTAMPTZ` column | Honors active session `TimeZone` | Uses `exec_ctx_->TimeZone()` at runtime |
| `JSON` column type (`col json`) | Rejected with `0A000` directing user to `jsonb` | Existing `ParseTypeName` rule |

---

## 7. Implementation & Verification Strategy (Left to Plan / Builder)

The implementation cleanly decomposes into 5 incremental, testable commits:
1. **Common + Parser + Server Walkers**: `JsonTableColKind` enum, `FormatDefaultJsonTableColumnPath`, promoted `MakeEmptyContainerValue`, `ast::JsonTableExpr`, `ParseJsonTable`/`CloneJsonTable`, and server AST walkers + parser unit tests.
2. **Binder (`BoundJsonTableRef`)**: shared JSON binding helpers extracted from `bind_json.cpp`, `src/binder/bind_json_table.cpp` with implicit/explicit `LATERAL`, schema/path validation, and binder unit tests.
3. **Logical Plan, Optimizer & Physical Lowering**: `LogicalJsonTable`, `PhysicalJsonTableNode`, all visitor/pruning/CTE/cost/AQE/EXPLAIN hooks, and constant `CompiledJsonPath` precompilation.
4. **Execution Engine (`PhysicalJsonTableSource`)**: streaming O(depth) `PlanCursor` tree state machine (`src/execution/operators/json_table_operator.hpp`, `src/execution/operators/json_table.cpp`), `PipelineBuilder` registration, and comprehensive C++ integration tests (`tests/integration/json_table_test.cpp`).
5. **Live Wire E2E, Docs, Verification & Independent Code Review**: `tests/e2e/test_json_table.py`, `docs/query/sql-reference.md`, full Release + CTest + unsandboxed `AsioServerTest` + live `pytest` + ASan/UBSan + `check_layer_deps.py` + independent `pro` whole-branch code review.
