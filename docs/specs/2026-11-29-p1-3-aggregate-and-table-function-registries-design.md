# Phase 1.3 (`R5-a`) Design: Unified `AggregateFunction` & `TableFunction` Registries

**Date**: 2026-11-29  
**Roadmap Item**: Phase 1, Item 3 (`R5-a`) in [2026-11-29-sql-module-roadmap-and-refactoring.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-11-29-sql-module-roadmap-and-refactoring.md)  
**Prerequisite**: Phase 1.1 (`R1` Stable `ColumnBinding`) & Phase 1.2 (`R2-a / R6-a` Expressionized `IndexScanSpec` & `LIMIT / OFFSET`) — completed.

---

## 1. Problem Statement & Motivation

RockSQL's built-in function architecture is currently asymmetric:

1. **Scalar functions** already live in the pointer-stable, zero-switch `FunctionRegistry` ([function_registry.hpp](file:///Users/by291/devel/cpp/rocksql/src/function/function_registry.hpp), [scalar_function.hpp](file:///Users/by291/devel/cpp/rocksql/src/function/scalar_function.hpp)).
2. **Aggregate functions** are still hardcoded behind the closed `AggFuncKind` enum across 5 subsystems:
   - `BoundAggExpr` hardcodes `AggFuncKind func` plus fixed `arg` and `delim` slots ([bound_expr.hpp](file:///Users/by291/devel/cpp/rocksql/src/binder/bound_expr.hpp#L496-L518)).
   - `Binder` maintains a private static map `GetAggBindRegistry()` ([bind_functions.cpp](file:///Users/by291/devel/cpp/rocksql/src/binder/bind_functions.cpp#L256-L268)).
   - `LogicalPlanner::InferAggLabel` and `ExplainFormatter::AggFuncName` switch over `AggFuncKind`.
   - `HashAggSink` / `HashAggAccumulator` allocate a 10-field monolithic struct for every aggregate slot regardless of function type and switch on `AggFuncKind` inside `UpdateAccumulator` / `FinalizeAccumulator` ([hash_agg.cpp](file:///Users/by291/devel/cpp/rocksql/src/execution/operators/hash_agg.cpp#L98-L414)).
3. **Table-valued functions** are hardcoded to `"generate_series"` in 3 layers:
   - `Parser::ParseRangeFunction` rejects any table function other than `"generate_series"` and rejects multi-column aliases `AS t(c1, c2)` ([parse_stmt.cpp](file:///Users/by291/devel/cpp/rocksql/src/parser/parse_stmt.cpp#L154-L178)).
   - `Binder::BindTableFuncExpr` hardcodes `generate_series` and single-column `(col_name, col_type)` output ([bind_select.cpp](file:///Users/by291/devel/cpp/rocksql/src/binder/bind_select.cpp#L243-L306)).
   - `PhysicalTableFuncSource` embeds `current_`/`stop_`/`step_` directly on the operator class ([union_table_func.cpp](file:///Users/by291/devel/cpp/rocksql/src/execution/operators/union_table_func.cpp#L21-L133)).

Phase 1.3 (`R5-a`) eliminates these asymmetries by extending `FunctionRegistry` to manage **Scalar**, **Aggregate**, and **Table** functions uniformly, introducing an aligned, `Combine`-capable aggregate state lifecycle (`StateSize/StateAlign/Init/Update/Combine/Finalize/Destroy`), and converting `PhysicalTableFuncSource` into a generic multi-column streaming driver.

---

## 2. Core Architecture & Contracts

### 2.1 Unified `FunctionRegistry` ([function_registry.hpp](file:///Users/by291/devel/cpp/rocksql/src/function/function_registry.hpp))

Extend the existing `FunctionRegistry` singleton with symmetric APIs across all three categories:

```cpp
class FunctionRegistry {
 public:
  // Scalar (existing)
  [[nodiscard]] Status TryRegisterScalar(ScalarFunction fn);
  void RegisterScalar(ScalarFunction fn);
  [[nodiscard]] const ScalarFunction* LookupScalar(std::string_view name) const noexcept;
  [[nodiscard]] const std::vector<std::unique_ptr<ScalarFunction>>& AllScalars() const noexcept;

  // Aggregate (new)
  [[nodiscard]] Status TryRegisterAggregate(AggregateFunction fn);
  void RegisterAggregate(AggregateFunction fn);
  [[nodiscard]] const AggregateFunction* LookupAggregate(std::string_view name) const noexcept;
  [[nodiscard]] const std::vector<std::unique_ptr<AggregateFunction>>& AllAggregates() const noexcept;

  // Table-valued (new)
  [[nodiscard]] Status TryRegisterTable(TableFunction fn);
  void RegisterTable(TableFunction fn);
  [[nodiscard]] const TableFunction* LookupTable(std::string_view name) const noexcept;
  [[nodiscard]] const std::vector<std::unique_ptr<TableFunction>>& AllTables() const noexcept;
};
```

**Atomic Release-Safe Invariants** (validated BEFORE mutating internal containers in every build mode, including `-DNDEBUG`):
- **Cross-category expression uniqueness**: Scalar and Aggregate functions share the SQL expression call namespace (`SELECT f(...)`), so `TryRegisterScalar` and `TryRegisterAggregate` BOTH verify that `fn.name` and every alias do not collide with any existing scalar OR aggregate name/alias.
- **Table function uniqueness**: `TryRegisterTable` verifies canonical name and alias uniqueness across all registered table functions.
- **Aggregate descriptor invariants**: non-empty `name` & `explain_name`, `min_args <= max_args`, `state_size > 0`, `state_align > 0` and power-of-two, and non-null `bind`, `init`, `update`, `combine`, `finalize` (`destroy` is optional for trivially destructible states).
- **Table descriptor invariants**: non-empty `name`, `min_args <= max_args`, and non-null `bind`, `init`, `scan`.
- **Deterministic initialization**: `FunctionRegistry::Instance()` explicitly calls:
  1. `RegisterMathFunctions`, `RegisterStringFunctions`, `RegisterArrayFunctions`, `RegisterPgCatalogFunctions`
  2. `RegisterAggregateFunctions` (`src/function/aggregate_functions.cpp`)
  3. `RegisterTableFunctions` (`src/function/table_functions.cpp`)

---

### 2.2 `AggregateFunction` Descriptor & State Lifecycle (`src/function/aggregate_function.hpp`)

```cpp
struct AggregateExecSpec {
  const AggregateFunction* func = nullptr;
  bool is_star = false;
  std::vector<LogicalType> arg_types;
  LogicalType return_type{TypeId::INVALID};
  size_t state_offset = 0;
};

using AggFuncBindFn = Result<std::unique_ptr<BoundExpr>> (*)(
    const AggregateFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType expected_type);

using AggStateInitFn = void (*)(const AggregateExecSpec& spec, uint8_t* state);
using AggStateDestroyFn = void (*)(const AggregateExecSpec& spec, uint8_t* state) noexcept;

using AggStateUpdateFn = Status (*)(const AggregateExecSpec& spec,
                                    const std::vector<const Vector*>& arg_vecs,
                                    size_t row_idx, uint8_t* state);

using AggStateCombineFn = Status (*)(const AggregateExecSpec& spec,
                                     const uint8_t* src_state,
                                     uint8_t* dst_state);

using AggStateFinalizeFn = Result<Value> (*)(const AggregateExecSpec& spec,
                                             const uint8_t* state);

struct AggregateFunction {
  std::string_view name;
  std::string_view explain_name;
  std::vector<std::string_view> aliases;
  size_t min_args = 0;
  size_t max_args = 0;
  bool allow_star = false;

  size_t state_size = 0;
  size_t state_align = 1;

  AggFuncBindFn bind = nullptr;
  AggStateInitFn init = nullptr;
  AggStateUpdateFn update = nullptr;
  AggStateCombineFn combine = nullptr;
  AggStateFinalizeFn finalize = nullptr;
  AggStateDestroyFn destroy = nullptr;  // nullptr for trivially destructible states
};
```

#### `BoundAggExpr` Generalization ([bound_expr.hpp](file:///Users/by291/devel/cpp/rocksql/src/binder/bound_expr.hpp))

- Remove `enum class AggFuncKind` completely.
- Upgrade `BoundAggExpr` to mirror `BoundScalarFuncExpr`:
  ```cpp
  struct BoundAggExpr : BoundExpr {
    const AggregateFunction* func = nullptr;
    std::vector<std::unique_ptr<BoundExpr>> args;
    bool is_star = false;
    ...
  };
  ```
- **Visitor & Equality**:
  - `ForEachChildExpr` / `ForEachChildExprMut` / `VisitBoundSelectExprsMut` iterate over `agg.args` (replacing hardcoded `arg` & `delim`).
  - `BoundExprEqualsImpl` checks `func` identity (pointer or canonical `name`), `is_star`, and structural equality across `args`.
- **Binder (`BindFuncCall`)**:
  - Looks up `FunctionRegistry::Instance().LookupAggregate(fc.func_name)`.
  - Enforces `ctx.allow_aggregates` (`42803`) and `!ctx.inside_aggregate` (`42803`), plus `fc.agg_star && !fn->allow_star` (`42883`).
  - Calls `fn->bind(*fn, fc, ctx, expected_type)`.
  - Automatically deduplicates and records the returned `BoundAggExpr` into `ctx.collected_aggs`, deferring only when `return_type.id == TypeId::SQL_NULL` AND `args` contains an unresolved `BoundParamExpr` (preserving the M4 fixed-point parameter rebinding loop for `SUM($1)` / `AVG($1)`).
- **Planner & EXPLAIN**:
  - `InferAggLabel` and `FormatBoundExpr` render `agg.func->explain_name`, `COUNT(*)` when `agg.is_star`, or `<EXPLAIN_NAME>(arg0, arg1, ...)` — preserving 100% byte-identical `EXPLAIN` and column names for all existing queries.

#### Aligned Per-Group Arena in `HashAgg` ([analytics_operators.hpp](file:///Users/by291/devel/cpp/rocksql/src/execution/analytics_operators.hpp), [hash_agg.cpp](file:///Users/by291/devel/cpp/rocksql/src/execution/operators/hash_agg.cpp))

- Replace the monolithic `HashAggAccumulator` struct with a compact, strictly aligned per-group byte buffer (`AggStateArena` / `AlignedStateBlock`):
  - `HashAggSink` computes `state_offset` for each aggregate `j` respecting `spec.func->state_align`, plus `group_state_align = max(alignof(std::max_align_t), max_j(state_align))` and total `group_state_bytes` (aligned up to `group_state_align`).
  - On macOS arm64 where `alignof(__uint128_t) == 16 > alignof(std::max_align_t) == 8`, each group buffer is allocated via C++17 over-aligned `::operator new(size, std::align_val_t{align})` and freed via matching `::operator delete(ptr, std::align_val_t{align})`, guaranteeing 100% UB-free alignment for `Int128` / `UInt128` states.
  - RAII `HashAggState::~HashAggState()` (and early-release after `Finalize()`) invokes `spec.func->destroy(spec, ptr + spec.state_offset)` on every initialized non-trivial aggregate state (`MinMaxState`, `StringAggState`) even when `Consume()` or `Finalize()` aborts early on overflow (`22003`).

#### Built-In Aggregates (`src/function/aggregate_functions.cpp`)

| SQL Name | Aliases | `explain_name` | Arity / Star | State Struct | `Combine` Semantics |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `count` | — | `COUNT` | `0..1`, `allow_star=true` | `CountState { int64_t count }` (8B) | `dst.count += src.count` (checked overflow) |
| `sum` | — | `SUM` | `1..1` | `SumState` (`i64` / `f64` / `UInt128` + flags) | Checked add for `INT8` / `FLOAT8` / `NUMERIC(38, s)` |
| `avg` | — | `AVG` | `1..1` | `AvgState` (`count` + `Int128` / `f64` / 256-bit `NUMERIC`) | Merge `count` + 128-bit/256-bit sums cleanly |
| `min` | — | `MIN` | `1..1` | `MinMaxState { std::optional<Value> }` (destroy) | Compare via `CompareNonNullPgValues`, keep smaller |
| `max` | — | `MAX` | `1..1` | `MinMaxState { std::optional<Value> }` (destroy) | Compare via `CompareNonNullPgValues`, keep larger |
| `string_agg` | — | `STRING_AGG` | `2..2` | `StringAggState { has_value, acc, first_delim }` (destroy) | Associative join using `src.first_delim` when both non-empty |
| `bool_and` | `every` | `BOOL_AND` | `1..1` | `BoolAggState { bool has_value, acc }` (2B) | `dst.acc = dst.acc && src.acc` (NULL-ignoring; empty → `NULL`) |
| `bool_or` | — | `BOOL_OR` | `1..1` | `BoolAggState { bool has_value, acc }` (2B) | `dst.acc = dst.acc || src.acc` (NULL-ignoring; empty → `NULL`) |

---

### 2.3 `TableFunction` Descriptor & Generic Streaming Source (`src/function/table_function.hpp`)

```cpp
struct TableFuncBindData {
  virtual ~TableFuncBindData() = default;
};

struct TableFuncState {
  virtual ~TableFuncState() = default;
};

struct TableFuncColumn {
  std::string name;
  LogicalType type;
};

struct TableFuncBindResult {
  std::vector<std::unique_ptr<BoundExpr>> bound_args;
  std::vector<TableFuncColumn> columns;
  std::shared_ptr<const TableFuncBindData> bind_data;
};

using TableFuncBindFn = Result<TableFuncBindResult> (*)(
    const TableFunction& self, const ast::TableFuncExpr& tf,
    const binder_detail::BindContext& ctx);

using TableFuncInitFn = Result<std::unique_ptr<TableFuncState>> (*)(
    const TableFunction& self, const std::vector<Value>& evaluated_args,
    const TableFuncBindData* bind_data,
    const std::vector<LogicalType>& output_types, const ExecContext* ctx);

using TableFuncScanFn = Result<SourceResult> (*)(TableFuncState* state,
                                                 DataChunk* chunk);

struct TableFunction {
  std::string_view name;
  std::vector<std::string_view> aliases;
  size_t min_args = 0;
  size_t max_args = 0;
  TableFuncBindFn bind = nullptr;
  TableFuncInitFn init = nullptr;
  TableFuncScanFn scan = nullptr;
};
```

#### Parser, Binder, Planner & Executor Changes

- **Parser ([ast.hpp](file:///Users/by291/devel/cpp/rocksql/src/parser/ast.hpp), [parse_stmt.cpp](file:///Users/by291/devel/cpp/rocksql/src/parser/parse_stmt.cpp), [parse_expr.cpp](file:///Users/by291/devel/cpp/rocksql/src/parser/parse_expr.cpp))**:
  - Replace `ast::TableFuncExpr::col_alias` (`std::string`) with `std::vector<std::string> col_aliases`.
  - Remove hardcoded `func_name != "generate_series"` and single-column alias restrictions in `ParseRangeFunction` so any `FROM fn(args...) [AS alias[(c1, c2, ...)]]` reaches `Binder`.
- **Binder ([bound_stmt.hpp](file:///Users/by291/devel/cpp/rocksql/src/binder/bound_stmt.hpp), [bind_select.cpp](file:///Users/by291/devel/cpp/rocksql/src/binder/bind_select.cpp))**:
  - `BindTableFuncExpr` looks up `FunctionRegistry::Instance().LookupTable(tf.func_name)` (returning `SqlState::FEATURE_NOT_SUPPORTED` if missing), invokes `fn->bind(*fn, tf, arg_ctx)`, applies optional `tf.col_aliases` overrides (rejecting excess aliases with `42601` matching `BuildSubqueryOutputColumns`), and emits `BoundTableFuncRef` carrying `const TableFunction* func`, `args`, `bind_data`, `columns` (`std::vector<TableFuncColumn>`), `alias`, and `table_index`.
- **Planner & EXPLAIN ([logical_plan.hpp](file:///Users/by291/devel/cpp/rocksql/src/planner/logical_plan.hpp), [physical_plan.hpp](file:///Users/by291/devel/cpp/rocksql/src/planner/physical_plan.hpp), [logical_planner.cpp](file:///Users/by291/devel/cpp/rocksql/src/planner/logical_planner.cpp), [physical_planner.cpp](file:///Users/by291/devel/cpp/rocksql/src/planner/physical_planner.cpp), [explain.cpp](file:///Users/by291/devel/cpp/rocksql/src/planner/explain.cpp))**:
  - `LogicalTableFunc` and `PhysicalTableFuncNode` carry `const TableFunction* func`, `args`, `bind_data`, and multi-column `schema`.
  - `EXPLAIN` renders `FunctionScan on <func->name>` (identical for `generate_series`).
- **Executor ([scan_operators.hpp](file:///Users/by291/devel/cpp/rocksql/src/execution/scan_operators.hpp), [union_table_func.cpp](file:///Users/by291/devel/cpp/rocksql/src/execution/operators/union_table_func.cpp), [pipeline.cpp](file:///Users/by291/devel/cpp/rocksql/src/execution/pipeline.cpp))**:
  - `PhysicalTableFuncSource` evaluates `args_` once against a 1-row 0-column `DataChunk` with `exec_ctx_`, initializes `state_` via `func_->init(...)`, and streams batches via `func_->scan(state_.get(), chunk)`.
  - `generate_series` moves into `src/function/table_functions.cpp`, preserving all existing `INT4`/`INT8`, positive/negative step, NULL-arg empty set, overflow stop, and `step == 0` (`22003`) semantics.

---

## 3. Invariants, Compatibility & Verification Strategy

1. **Zero regressions**: All existing 414 non-E2E CTest tests + 43 E2E tests pass unchanged (updating only direct `AggFuncKind` unit-test assertions in `m3_parser_binder_test.cpp`).
2. **Release-safe registration checks**: Unit tests on isolated `FunctionRegistry` instances verify cross-category scalar/aggregate collision rejection, invalid alignment/size/null-callback rejection, and zero-core-edit registration & execution of custom mock aggregate and multi-column table functions.
3. **Full `Combine` + RAII coverage**: Direct unit tests exercise `Init` → `Update` → `Combine` → `Finalize` → `Destroy` across all 8 built-in aggregates (including empty states, overflow errors, 256-bit `NUMERIC` `AVG`, `FLOAT8` `NaN`/`-0.0`, `STRING_AGG` multi-partition concatenation, and `bool_and`/`every`/`bool_or`).
4. **End-to-end SQL & Wire coverage**: SQL tests cover `bool_and`, `every`, `bool_or`, `generate_series`, multi-column table alias errors, and unknown table function errors through `Session` and live PG wire `psycopg`.
