# Self-Contained Built-In Function Subsystem (`src/function/`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate the three-way split registration of built-in SQL functions (`src/function/builtin_function_metadata.cpp` + `src/binder/functions/*_bind.cpp` + `src/execution/functions/*_kernels.cpp`) by introducing a lightweight `FunctionContext` (zero `execution/` deps) and type-level `FunctionBindInput`/`FunctionBindResult` resolution (zero `binder/`/`parser/` deps), so every built-in SQL function defines its metadata, type resolution, and vectorized evaluator together in one self-contained file under `src/function/builtins/`, and `FunctionRegistry::Instance()` becomes 100% immutable after single-pass initialization.

**Architecture:** `rocksql_function` moves cleanly above `rocksql_catalog` (`common -> storage -> txn -> catalog -> function`), with zero dependencies on `parser/`, `binder/`, `planner/`, `optimizer/`, `execution/`, `ddl/`, or `server/`. Both `rocksql_binder` and `rocksql_physical_plan`/`rocksql_execution` consume `rocksql_function` directly (exact same 14 coarse CMake static libraries, `0 SCCs`, zero new micro-libraries). Each domain under `src/function/builtins/` owns its complete function records (≤ 1,200 LOC per file), also decomposing the 3,109-LOC `aggregate_kernels.cpp` god file into `agg_numeric.cpp`, `agg_ordered.cpp`, and `agg_collection.cpp`.

**Tech Stack:** C++20, CMake (14 coarse static libraries, `-Wall -Wextra -Wpedantic`), GoogleTest (`ctest`), Python 3 (`scripts/check_layer_deps.py`).

**Spec:** [2026-12-13-full-repo-modularization-design.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-12-13-full-repo-modularization-design.md) (superseding the earlier directory-only `function/{registry,bind,eval}` split with genuine self-contained unification approved by the user).

## Global Constraints

- Keep the exact 14 coarse CMake static libraries (`0` new micro-libraries, `0 SCCs`).
- Preserve 100% of existing PostgreSQL SQL semantics, error SQLSTATEs, error ordering (arity check vs argument bind errors), untyped string literal coercion, `$n` parameter type inference (`PropagateParamType` with narrow/widen modes), and internal parser-synthesized operator rejection (`is_internal` / `is_internal_op`).
- Every new/unified file under `src/function/builtins/` must stay ≤ 1,200 LOC (hard ceiling 1,500 LOC).
- Follow RockSQL C++20 style (`docs/development-and-conventions.md`): accurate file-header banners, logical blank lines, clear comments, alphabetically sorted canonical `src/`-relative includes, zero RTTI `dynamic_cast`, zero unauthorized `thread_local`.
- Grouped, domain-meaningful conventional commits (`refactor(...)`, `docs(...)`); never use `phase*` labels in commit messages or filenames.
- Sandbox notes: run `python3 scripts/check_layer_deps.py` and non-socket `ctest` inside sandbox; run `cmake --build` and `git add`/`git commit` with `BypassSandbox: true`.

## Review Focus

1. **Sequential argument type hints (`__array_op_any/all`, `array_append`, `ROW()`, `struct_pack`)**: Some functions compute argument `i`'s `expected_type` hint from already-bound arguments `0..i-1` (e.g., `x = ANY($1)` passes `Array(type(x))` when binding `$1`) or from outer `expected_type.StructFields()[i].type`. `ScalarArgHintFn(arg_idx, total_args, bound_so_far, expected_type)` + `BoundArgInfo::arg_name` must preserve every hint identically. Pinned in Tasks 2 & 5.
2. **`PropagateParamType` narrow vs widen modes & unresolved `$n` aggregates**: `jsonb_set` / `array_*` propagate with `allow_widen = false`; `COALESCE` / `GREATEST` / `LEAST` / `ARRAY[...]` propagate with `allow_widen = true`; `SUM($1)` / `AVG($1)` defer recording into `collected_aggs` when `arg` has `has_unresolved_param == true` and `type == SQL_NULL`. `BoundArgAction` must preserve both modes without losing fixed-point parameter convergence. Pinned in Tasks 2, 4, 5, 6.
3. **Compile-time constant extraction & internal redirect (`round(v, 2)`, `__struct_field_by_name`, `struct_pack`)**: `round(v, s)` reads constant `int32_t` scale through casts/unary signs; `__struct_field_by_name(s, 'f')` resolves field index and redirects to `__struct_field(s, idx)`. `BoundArgInfo::const_value` + `BoundArgAction::replace_const` + `FunctionBindResult::redirect_scalar` handle all three cleanly without AST headers in `src/function/`. Pinned in Tasks 1, 2, 4, 5.
4. **Decoupled `const_eval` bootstrap (`ExpressionExecutorConstEval`)**: Removing `builtin_kernels.cpp` must NOT break constant folding in `optimizer/constant_folding.cpp` or `FunctionRegistryTest.ConstantFoldingDegradesGracefullyWithoutConstEvalFn`. Move `EnsureConstEvalRegistered()` into `execution/expression_executor.{hpp,cpp}` and invoke it in `Database::Open`, `ExpressionExecutor`, and test env init. Pinned in Tasks 1 & 7.
5. **Firewall coverage (`check_layer_deps.py` Rules 2e, 2h, 2n, 2u, 2w)**: After removing `src/binder/functions/` and `src/execution/functions/`, `src/function/` must stay strictly free of `parser/`, `binder/`, `planner/`, `optimizer/`, `execution/`, `ddl/`, `server/`, `<rocksdb/...>`, and `<asio/...>`, `tls_allowlist` must list the exact moved files (`math.cpp`, `string.cpp`/`bytea_uuid.cpp`), `agg_internal.hpp` must stay private to `function/builtins/agg_*.cpp`, and `rocksql_storage_txn_tests` must remain isolated from `function/`. Pinned in Tasks 1, 4, 6, 7.

---

### Target Directory Structure (End State)

```text
src/function/
├── function_context.hpp           # FunctionContext + SessionSequenceState (catalog/txn/tz/search_path/activity; zero execution/)
├── function_bind.hpp              # BoundArgInfo, FunctionBindInput, BoundArgAction, FunctionBindResult, shared resolve helpers
├── function_bind.cpp              # Shared resolve helpers + pure ResolveCommonType
├── eval_helpers.hpp               # RunScalarRowLoop, EvalAlwaysNullRow, EvalConstMetadataRow (over FunctionContext*)
├── eval_helpers.cpp               # EvalAlwaysNullRow body
├── scalar_function.hpp            # ScalarFunction (metadata + arg_hint + resolve + eval)
├── aggregate_function.hpp         # AggregateFunction (metadata + arg_hint + resolve + state lifecycle)
├── table_function.hpp             # TableFunction (metadata + arg_hint + resolve + init + scan -> Result<bool>)
├── window_function.hpp            # WindowFuncKind + LookupDedicatedWindowFunc
├── function_registry.hpp          # Immutable FunctionRegistry::Instance() (zero MutableInstance/Attach*)
├── function_registry.cpp          # Single-shot construction calling Register*Builtins() + strict validation
└── builtins/                      # Self-contained per-domain modules (each <= 1,200 LOC; metadata + resolve + eval in ONE file!)
    ├── builtin_registration.hpp   # Internal declarations of Register*Builtins(FunctionRegistry&)
    ├── math.cpp                   # Math scalar functions + COALESCE / GREATEST / LEAST / random
    ├── string.cpp                 # Core TEXT scalar functions
    ├── bytea_uuid.cpp             # BYTEA, encode/decode, regexp_replace, gen_random_uuid
    ├── datetime.cpp               # Clock, timezone, extract, date_trunc, age
    ├── datetime_construct.cpp     # make_date, make_timestamp, make_interval, to_char
    ├── jsonb.cpp                  # JSONB scalar functions
    ├── sequence.cpp               # nextval, currval, setval, lastval, pg_get_serial_sequence
    ├── pg_catalog.cpp             # pg_catalog metadata, session control & diagnostics functions
    ├── struct.cpp                 # ROW, __make_struct, struct_pack, __struct_field_by_name, __struct_field
    ├── array_ops.cpp              # __make_array, __array_subscript, __array_slice, __array_op_any/all, set predicates
    ├── array_funcs.cpp            # array_length, append, prepend, cat, remove, replace, position, trim, string_to_array, etc.
    ├── table.cpp                  # generate_series, unnest
    ├── agg_internal.hpp           # Private shared helpers for agg_{numeric,ordered,collection}.cpp
    ├── agg_numeric.cpp            # COUNT, SUM, AVG
    ├── agg_ordered.cpp            # MIN, MAX, BOOL_AND/EVERY, BOOL_OR, ANY_VALUE
    └── agg_collection.cpp         # STRING_AGG, ARRAY_AGG + compact spill serialization
```

---

### Task 1: Introduce Decoupled `FunctionContext`, `FunctionBind` Contract, `EvalHelpers`, and `EnsureConstEvalRegistered`

**Files:**
- Create:
  - `src/function/function_context.hpp`
  - `src/function/function_bind.hpp`
  - `src/function/function_bind.cpp`
  - `src/function/eval_helpers.hpp`
  - `src/function/eval_helpers.cpp`
  - `src/function/builtins/builtin_registration.hpp`
- Modify:
  - `src/common/types/type.hpp` & `src/common/types/type.cpp` (move `IsAssignmentCoercible` from `binder/bind_expr.cpp` so both `binder` and `function` share it)
  - `src/binder/bind_expr.cpp` & `src/binder/binder_internal.hpp` (delegate `IsAssignmentCoercible` to `common/types/type.hpp`)
  - `src/execution/exec_context.hpp` (include `function/function_context.hpp` for `SessionSequenceState`, add `ExecContext::AsFunctionContext() const noexcept`)
  - `src/function/scalar_function.hpp`, `src/function/aggregate_function.hpp`, `src/function/table_function.hpp` (add `arg_hint` + `resolve` fields alongside transitional `.bind`; switch `ScalarFuncEvalFn` and `TableFuncInitFn` to `const FunctionContext*` and `TableFuncScanFn` to `Result<bool>`)
  - `src/function/function_registry.hpp` & `src/function/function_registry.cpp` (validate `bind != nullptr || resolve != nullptr` during transition)
  - `src/execution/expression_executor.hpp` & `src/execution/expression_executor.cpp` (pass `FunctionContext` to `ScalarFuncEvalFn`; add `execution::EnsureConstEvalRegistered()`)
  - `src/execution/operators/union_table_func.cpp` (pass `FunctionContext` to `TableFuncInitFn`; map `Result<bool>` to `SourceResult`)
  - `src/execution/functions/*.cpp` & `src/execution/functions/function_eval_helpers.{hpp,cpp}` (mechanical parameter type update `const ExecContext*` -> `const FunctionContext*` during transition so everything stays green)
  - `tests/unit/agg_table_registry_test.cpp` & `tests/unit/function_registry_test.cpp` (update mock callback signatures to `const FunctionContext*` / `Result<bool>`)
  - `CMakeLists.txt` (link `rocksql_function PUBLIC rocksql_catalog`; add `function_bind.cpp`, `eval_helpers.cpp`)
  - `scripts/check_layer_deps.py` (update Rule 2u so `src/function/` allows `{common/*, storage, txn, catalog, function}` and forbids `{parser, binder, planner, optimizer, execution, ddl, server}`, `<rocksdb/...>`, `<asio/...>`)

**Interfaces:**
- Produces:
  - `struct rocksql::SessionSequenceState` and `struct rocksql::FunctionContext` (`TimeZone()`, `CatalogView()`, `CheckCancelled()`) in `src/function/function_context.hpp`
  - `struct rocksql::BoundArgInfo`, `struct rocksql::FunctionBindInput`, `struct rocksql::BoundArgAction`, `struct rocksql::FunctionBindResult`, `struct rocksql::TableFuncResolveResult`, `ScalarArgHintFn`, `ScalarFuncResolveFn`, `AggFuncResolveFn`, `TableFuncResolveFn` in `src/function/function_bind.hpp`
  - `rocksql::function_detail::RunScalarRowLoop<RowFn>` over `const FunctionContext*` in `src/function/eval_helpers.hpp`
  - `void rocksql::execution::EnsureConstEvalRegistered()` in `src/execution/expression_executor.hpp`

- [ ] **Step 1: Move `IsAssignmentCoercible` to `src/common/types/type.{hpp,cpp}`**

Move `bool IsAssignmentCoercible(const LogicalType& src, const LogicalType& dst) noexcept` from `src/binder/bind_expr.cpp` into `src/common/types/type.{hpp,cpp}` (namespace `rocksql`) and forward-use it in `src/binder/binder_internal.hpp` / `bind_expr.cpp` / `bind_dml.cpp`.

- [ ] **Step 2: Create `src/function/function_context.hpp` and wire `ExecContext::AsFunctionContext()`**

Move `SessionSequenceState` into `src/function/function_context.hpp`, define `FunctionContext` with fields `{catalog, txn, timezone, search_path, seq_state, activity, session_registry, txn_start_pg_usecs, stmt_start_pg_usecs}` and inline methods `TimeZone()`, `CatalogView()`, `CheckCancelled()`. Update `src/execution/exec_context.hpp` to include `function/function_context.hpp` and provide `ExecContext::AsFunctionContext() const noexcept`.

- [ ] **Step 3: Create `src/function/function_bind.{hpp,cpp}`, `src/function/eval_helpers.{hpp,cpp}`, and `src/function/builtins/builtin_registration.hpp`**

Implement `BoundArgInfo`, `FunctionBindInput`, `BoundArgAction`, `FunctionBindResult`, `TableFuncResolveResult`, shared bind/check helpers (`CheckTextArg`, `CheckIntArg`, `CheckBoolArg`, `CheckFloat8Arg`, `ResolveUnaryText<Ret>`, `ResolveZeroArgText`, `ResolveUnaryOid<Ret>`, `ResolveCommonType`), and `RunScalarRowLoop` / `EvalAlwaysNullRow` / `EvalConstMetadataRow` over `const FunctionContext*`.

- [ ] **Step 4: Update function descriptor headers, `ExpressionExecutor`, `PhysicalTableFuncSource`, `builtin_kernels.cpp`, and transitional eval signatures**

Switch `ScalarFuncEvalFn` / `TableFuncInitFn` to `const FunctionContext*` and `TableFuncScanFn` to `Result<bool>`. Add `arg_hint` and `resolve` members to `ScalarFunction`, `AggregateFunction`, `TableFunction`. Move `ExpressionExecutorConstEval` into `src/execution/expression_executor.{hpp,cpp}` as `execution::EnsureConstEvalRegistered()` (and have `builtin_kernels.cpp` delegate to it during transition). Update `tests/unit/agg_table_registry_test.cpp` and `tests/unit/function_registry_test.cpp` mock signatures.

- [ ] **Step 5: Update `CMakeLists.txt` and `scripts/check_layer_deps.py`**

Link `rocksql_function` against `rocksql_catalog` (`PUBLIC`), add `src/function/function_bind.cpp` and `src/function/eval_helpers.cpp`, and update Rule 2u in `scripts/check_layer_deps.py` for `src/function/` (`{common/*, storage, txn, catalog, function}` allowed; zero `parser/binder/planner/optimizer/execution/ddl/server`, zero `<rocksdb/...>`, zero `<asio/...>`).

- [ ] **Step 6: Verify firewall, build, and tests, then commit**

Run:
1. `python3 scripts/check_layer_deps.py` — Expected: PASS, `0` SCCs.
2. `cmake --build build -j --target all rocksql_benchmarks` (BypassSandbox: true) — Expected: 0 warnings.
3. `ctest --test-dir build --output-on-failure -R "FunctionRegistryTest|AggTableRegistry" -j` — Expected: 100% PASS.
4. Commit: `refactor(function): add decoupled FunctionContext and type-level FunctionBind contract`.

---

### Task 2: Wire Generic Type-Level Resolution Dispatch in `Binder`

**Files:**
- Modify:
  - `src/binder/bind_functions.cpp` (`BindFuncCall`, `BindWindowCall`)
  - `src/binder/bind_select.cpp` (table function call binding site)
  - `src/binder/bind_expr.cpp` (`ResolveCommonBranchType` delegating pure type match to `ResolveCommonType` if helpful)

**Interfaces:**
- Consumes: `FunctionBindInput`, `FunctionBindResult`, `TableFuncResolveResult`, `ScalarFunction::{arg_hint,resolve}`, `AggregateFunction::{arg_hint,resolve}`, `TableFunction::{arg_hint,resolve}` from Task 1.
- Produces: Generic `Binder` dispatch path executing `arg_hint` → `BindExpr` → `BoundArgInfo` (including `TryExtractConstValue`, `IsStringLiteral`, `ContainsUnresolvedParam`, `arg_name`) → `resolve` → `BoundArgAction` application (`replace_const`, `PropagateParamType`, `EnsureCast`) → `redirect_scalar`.

- [ ] **Step 1: Add helper `BindArgsAndResolve` in `src/binder/bind_functions.cpp` for Scalar, Aggregate, and Window-Aggregate calls**

- For `ScalarFunction` with `fn->resolve != nullptr`:
  1. Bind arguments sequentially `i = 0 .. fc.args.size()-1`, passing `hint = fn->arg_hint ? fn->arg_hint(i, fc.args.size(), infos, expected_type) : LogicalType{TypeId::INVALID}` to `BindExpr`.
  2. Fill `BoundArgInfo` (`type`, `is_string_literal`, `has_unresolved_param`, `const_value` via `TryExtractConstValue(*bound_arg)` handling `CONSTANT`/`CAST`/`UNARY +/-`, `arg_name` from `fc.arg_names[i]` when present).
  3. Call `fn->resolve(*fn, input)` (if `fn->arg_hint` needs pre-arity rejection so bad arity fails before binding an invalid column, check `fc.args.size() < fn->min_args || fc.args.size() > fn->max_args` when `!fn->custom_arity_error`).
  4. Apply `res.arg_actions[i]`: if `replace_const` set, replace with `BoundConstantExpr(*replace_const)`; else if `target_type` valid, run `PropagateParamType` (when `propagate_param` is true) and `EnsureCast`.
  5. Resolve final `const ScalarFunction* target_fn = res.redirect_scalar ? registry.LookupScalar(*res.redirect_scalar) : fn`, return `BoundScalarFuncExpr(target_fn, res.return_type, std::move(bound_args))`.
- For `AggregateFunction` with `agg_fn->resolve != nullptr`:
  1. Create `MakeAggArgContext(ctx)` in `bind_functions.cpp` (works identically for both regular aggregates and `BindWindowCall` window aggregates!).
  2. Bind arguments with optional `agg_fn->arg_hint`, populate `FunctionBindInput` (`is_star = fc.agg_star`), call `agg_fn->resolve(*agg_fn, input)`, apply `arg_actions`, construct `BoundAggExpr`.
- For `TableFunction` in `src/binder/bind_select.cpp` with `tf_fn->resolve != nullptr`:
  1. Bind `tf.args` with optional `tf_fn->arg_hint`, call `tf_fn->resolve(*tf_fn, input)`, apply `arg_actions`, populate `TableFuncBindResult`.

- [ ] **Step 2: Verify firewall, build, and frontend/engine unit tests, then commit**

Run:
1. `python3 scripts/check_layer_deps.py` — Expected: PASS.
2. `cmake --build build -j --target rocksql_binder rocksql_frontend_opt_tests rocksql_engine_unit_tests` (BypassSandbox: true) — Expected: 0 warnings.
3. `ctest --test-dir build --output-on-failure -L "frontend_opt|engine_unit" -j` — Expected: 100% PASS.
4. Commit: `refactor(binder): support generic type-level function resolution in Binder`.

---

### Task 3: Unify `table`, `sequence`, `jsonb`, and `pg_catalog` Built-Ins into `src/function/builtins/`

**Files:**
- Create:
  - `src/function/builtins/table.cpp` (~290 LOC)
  - `src/function/builtins/sequence.cpp` (~480 LOC)
  - `src/function/builtins/jsonb.cpp` (~620 LOC)
  - `src/function/builtins/pg_catalog.cpp` (~1,000 LOC)
- Delete:
  - `src/binder/functions/table_bind.cpp`, `src/execution/functions/table_kernels.cpp`
  - `src/binder/functions/sequence_bind.cpp`, `src/execution/functions/sequence_kernels.cpp`
  - `src/binder/functions/jsonb_bind.cpp`, `src/execution/functions/jsonb_kernels.cpp`
  - `src/binder/functions/pg_catalog_bind.cpp`, `src/execution/functions/pg_catalog_kernels.cpp`
- Modify:
  - `src/function/builtins/builtin_registration.hpp`
  - `src/function/function_registry.cpp` (invoke `Register{Table,Sequence,Jsonb,PgCatalog}Builtins(*reg)` directly in `MutableInstance()`)
  - `src/function/builtin_function_metadata.cpp`, `src/binder/functions/builtin_binders.{hpp,cpp}`, `src/execution/functions/builtin_kernels.{hpp,cpp}` (remove migrated 4 categories)
  - `CMakeLists.txt`

- [ ] **Step 1: Implement `src/function/builtins/{table,sequence,jsonb,pg_catalog}.cpp`**

Co-locate each function's metadata + `arg_hint` + `resolve` + `eval`/`init`/`scan` in one clean `TryRegisterScalar` / `TryRegisterTable` record per function (clean logical blank lines and comments matching RockSQL style).

- [ ] **Step 2: Register in `FunctionRegistry`, delete old 8 files, update `CMakeLists.txt`**

- [ ] **Step 3: Verify firewall, build, and targeted tests, then commit**

Run:
1. `python3 scripts/check_layer_deps.py` — Expected: PASS.
2. `cmake --build build -j --target all` (BypassSandbox: true) — Expected: 0 warnings.
3. `ctest --test-dir build --output-on-failure -R "FunctionRegistryTest|AggTableRegistry|PgCatalog|SequencesDefaults|ExtendedTypesFunctions" -j` — Expected: 100% PASS.
4. Commit: `refactor(function): unify table, sequence, jsonb, and pg_catalog builtins`.

---

### Task 4: Unify `math`, `string`/`bytea_uuid`, and `datetime`/`datetime_construct` Built-Ins into `src/function/builtins/`

**Files:**
- Create (each ≤ 1,200 LOC):
  - `src/function/builtins/math.cpp`
  - `src/function/builtins/string.cpp`
  - `src/function/builtins/bytea_uuid.cpp`
  - `src/function/builtins/datetime.cpp`
  - `src/function/builtins/datetime_construct.cpp`
- Delete:
  - `src/binder/functions/{math,string,datetime}_bind.cpp`
  - `src/execution/functions/{math,string,datetime}_kernels.cpp`
- Modify:
  - `src/function/builtins/builtin_registration.hpp`, `src/function/function_registry.cpp`, `src/function/builtin_function_metadata.cpp`, `src/binder/functions/builtin_binders.{hpp,cpp}`, `src/execution/functions/builtin_kernels.{hpp,cpp}`
  - `CMakeLists.txt`
  - `scripts/check_layer_deps.py` (update Rule 2n `tls_allowlist` for PRNG/scratch `thread_local` in `math.cpp` and `bytea_uuid.cpp`/`string.cpp`)

- [ ] **Step 1: Implement `math.cpp`, `string.cpp`, `bytea_uuid.cpp`, `datetime.cpp`, `datetime_construct.cpp`**

Verify every file is ≤ 1,200 LOC with `wc -l`.

- [ ] **Step 2: Register in `FunctionRegistry`, delete old 6 files, update `CMakeLists.txt` and `check_layer_deps.py` Rule 2n**

- [ ] **Step 3: Verify firewall, build, and tests, then commit**

Run:
1. `python3 scripts/check_layer_deps.py` — Expected: PASS.
2. `cmake --build build -j --target all` (BypassSandbox: true) — Expected: 0 warnings.
3. `ctest --test-dir build --output-on-failure -L "frontend_opt|execution" -j` and `-L integration -R "ExtendedTypesFunctions" -j` — Expected: 100% PASS.
4. Commit: `refactor(function): unify math, string, and datetime builtins`.

---

### Task 5: Unify `struct`, `array_ops`, and `array_funcs` Built-Ins into `src/function/builtins/`

**Files:**
- Create (each ≤ 1,100 LOC):
  - `src/function/builtins/struct.cpp` (`__row_expr`, `__make_struct`, `struct_pack`, `__struct_field_by_name`, `__struct_field`)
  - `src/function/builtins/array_ops.cpp` (`__make_array`, `__array_subscript`, `__array_slice`, `__array_op_any`, `__array_op_all`, `array_contains`, `array_contained_by`, `array_overlap`)
  - `src/function/builtins/array_funcs.cpp` (remaining array scalar functions)
- Delete:
  - `src/binder/functions/array_bind.cpp`, `src/execution/functions/array_kernels.cpp`
- Modify:
  - `src/function/builtins/builtin_registration.hpp`, `src/function/function_registry.cpp`, `src/function/builtin_function_metadata.cpp`, `src/binder/functions/builtin_binders.{hpp,cpp}`, `src/execution/functions/builtin_kernels.{hpp,cpp}`, `CMakeLists.txt`

- [ ] **Step 1: Implement `struct.cpp`, `array_ops.cpp`, `array_funcs.cpp`**

Verify every file is ≤ 1,100 LOC, preserving `struct_pack` named-argument checks, `ROW()` composite hint coercion, `__struct_field_by_name` → `__struct_field` redirect with `replace_const`, and `__array_op_any/all` sequential hint + param propagation.

- [ ] **Step 2: Register in `FunctionRegistry`, delete old 2 files, update `CMakeLists.txt`**

- [ ] **Step 3: Verify firewall, build, and array/struct/registry tests, then commit**

Run:
1. `python3 scripts/check_layer_deps.py` — Expected: PASS.
2. `cmake --build build -j --target all` (BypassSandbox: true) — Expected: 0 warnings.
3. `ctest --test-dir build --output-on-failure -R "FunctionRegistryTest|ArrayStruct|ExpressionsTest" -j` — Expected: 100% PASS.
4. Commit: `refactor(function): unify array and struct builtins`.

---

### Task 6: Unify & Decompose Aggregate Built-Ins into `agg_numeric`, `agg_ordered`, and `agg_collection`

**Files:**
- Create (each ≤ 1,200 LOC, resolving God File #7 `aggregate_kernels.cpp` 3,109 LOC!):
  - `src/function/builtins/agg_internal.hpp` (private shared aggregate state/numeric/spill helpers)
  - `src/function/builtins/agg_numeric.cpp` (`COUNT`, `SUM`, `AVG`)
  - `src/function/builtins/agg_ordered.cpp` (`MIN`, `MAX`, `BOOL_AND`/`EVERY`, `BOOL_OR`, `ANY_VALUE`)
  - `src/function/builtins/agg_collection.cpp` (`STRING_AGG`, `ARRAY_AGG` + compact spill serialization)
- Delete:
  - `src/binder/functions/aggregate_bind.cpp`, `src/execution/functions/aggregate_kernels.cpp`
- Modify:
  - `src/function/builtins/builtin_registration.hpp`, `src/function/function_registry.cpp`, `src/function/builtin_function_metadata.cpp`, `src/binder/functions/builtin_binders.{hpp,cpp}`, `src/execution/functions/builtin_kernels.{hpp,cpp}`, `CMakeLists.txt`, `scripts/check_layer_deps.py` (enforce `agg_internal.hpp` privacy)

- [ ] **Step 1: Implement `agg_internal.hpp`, `agg_numeric.cpp`, `agg_ordered.cpp`, `agg_collection.cpp`**

Verify every file is ≤ 1,200 LOC with `wc -l`.

- [ ] **Step 2: Register in `FunctionRegistry`, delete old 2 files, update `CMakeLists.txt` and `check_layer_deps.py`**

- [ ] **Step 3: Verify firewall, build, and aggregate/window/spill tests, then commit**

Run:
1. `python3 scripts/check_layer_deps.py` — Expected: PASS.
2. `cmake --build build -j --target all` (BypassSandbox: true) — Expected: 0 warnings.
3. `ctest --test-dir build --output-on-failure -R "AggTableRegistry|AggRadixSort|AggFilterDistinct|AggSortLimit|AggJoinSpill|WindowTest|WindowPagedSpill" -j` — Expected: 100% PASS.
4. Commit: `refactor(function): unify and decompose aggregate builtins into numeric, ordered, and collection`.

---

### Task 7: Retire Legacy Split-Registration Scaffolding, Lock Immutable `FunctionRegistry`, Tighten Firewall & Sync Spec

**Files:**
- Delete:
  - `src/function/builtin_function_metadata.cpp`
  - `src/binder/functions/` (`builtin_binders.{hpp,cpp}`, `function_bind_helpers.{hpp,cpp}`)
  - `src/execution/functions/` (`builtin_kernels.{hpp,cpp}`, `function_eval_helpers.{hpp,cpp}`)
- Modify:
  - `src/function/scalar_function.hpp`, `src/function/aggregate_function.hpp`, `src/function/table_function.hpp` (remove legacy `.bind` fields and forward decls of `ast::*` / `binder_detail::*` / `BoundExpr` / `ExecContext`!)
  - `src/function/function_registry.{hpp,cpp}` (remove `MutableInstance()`, `Register*Metadata`, `Attach*Binder`, `Attach*Kernel`; `Instance()` constructs and freezes the registry once; require `resolve != nullptr && eval/lifecycle != nullptr`)
  - `src/binder/bind_functions.cpp`, `src/binder/bind_select.cpp`, `src/binder/binder.cpp`, `src/binder/bind_ddl.cpp`, `src/binder/bind_dml.cpp` (remove legacy `.bind` fallback and `EnsureBuiltinFunctionBindersRegistered()` calls)
  - `src/execution/expression_executor.cpp`, `src/execution/operators/{hash_agg_sink,stream_agg,union_table_func,window}.cpp`, `src/server/database.cpp`, `src/planner/const_eval.hpp` (remove `EnsureBuiltinFunctionKernelsRegistered()`; invoke `execution::EnsureConstEvalRegistered()` in `Database::Open`, `ExpressionExecutor`, and `test_env_init.cpp`/`execution_test_env_init.cpp`)
  - `tests/unit/function_registry_test.cpp`, `tests/unit/test_env_init.cpp`, `tests/unit/execution_test_env_init.cpp`, `tests/unit/expr_state_engine_test.cpp`, `benchmarks/micro/bench_columnar_exec.cpp`
  - `CMakeLists.txt` (remove all deleted files, update top DAG comment)
  - `scripts/check_layer_deps.py` (add 4 retired headers to `dead_headers`; enforce `src/binder/functions` & `src/execution/functions` absent; enforce `src/function/` zero `parser/binder/planner/optimizer/execution/ddl/server` + zero `rocksdb/asio` + `agg_internal.hpp` & `builtin_registration.hpp` private)
  - `docs/superpowers/specs/2026-12-13-full-repo-modularization-design.md` (update Sections 5.1, 5.2, 5.4, 6 to document the self-contained `src/function/` subsystem and mark God File #7 resolved)

- [ ] **Step 1: Delete all legacy split-registration files and remove `MutableInstance()` / `Attach*` / legacy `.bind`**

- [ ] **Step 2: Clean up all `EnsureBuiltinFunction{Binders,Kernels}Registered()` call sites across `src/`, `tests/`, `benchmarks/`, and update `function_registry_test.cpp`**

Verify `FunctionRegistryTest` asserts that `FunctionRegistry::Instance()` has all 121 scalars, 10 aggregates, and 2 table functions complete and ready on first access with zero manual bootstrap calls, and verify `ConstantFoldingDegradesGracefullyWithoutConstEvalFn` passes.

- [ ] **Step 3: Tighten `scripts/check_layer_deps.py` and verify RED → GREEN**

Confirm a temporary probe (e.g., adding `#include "binder/binder.hpp"` inside `src/function/builtins/math.cpp`) fails `check_layer_deps.py`, revert probe, and confirm `python3 scripts/check_layer_deps.py` passes with `0 SCCs`.

- [ ] **Step 4: Full build + full verification suite**

Run:
1. `cmake --build build -j --target all rocksql_benchmarks` (BypassSandbox: true) — Expected: all targets build with 0 warnings.
2. `ctest --test-dir build --output-on-failure -L "storage_txn|execution|frontend_opt|engine_unit" -j` — Expected: 100% PASS.
3. `ctest --test-dir build --output-on-failure -L integration -R "ExtendedTypesFunctions|PgCatalog|AggFilterDistinct|AggSortLimit|AggJoinSpill|WindowTest|ArrayStruct|SequencesDefaults|Columnar|Htap" -j` — Expected: 100% PASS.

- [ ] **Step 5: Commit Task 7 + sync master spec (2 clean commits)**

1. `refactor(function): remove legacy split registration and lock immutable FunctionRegistry`
2. `docs(architecture): update design spec for self-contained function subsystem`
