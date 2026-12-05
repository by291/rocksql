# Phase 5.2b: SIMD-Friendly Vector Kernels, Vectorized `CAST` & Fused `Select` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate per-row interpretation and `Value` boxing across RockSQL's expression evaluation hot paths by adding portable SIMD-friendly templated unary/binary/comparison/distinct kernels, unboxed vectorized `CAST`, and fused comparison/predicate-to-`SelectionVector` evaluation with top-level conjunctive `AND` short-circuiting.

**Architecture:** Extract single-source-of-truth unboxed scalar parsing/formatting/rescaling helpers (`rocksql::scalar_cast`) from `src/common/value.cpp` so `vector_cast.cpp` and `Value::CastTo` share exact PostgreSQL rules; add header-only internal templates (`src/execution/expr/vector_kernels.hpp`) plus hoisted batch `NUMERIC` loops (`src/execution/expr/numeric_ops.cpp`) specializing `FLAT+FLAT`, `FLAT+CONST`, `CONST+FLAT` (`all_valid`) and general `UnifiedVectorFormat` layouts; wire `EvalUnary`, `EvalBinary`, `EvalCast`, and fused `SelectNode` in `src/execution/expression_executor.cpp`.

**Tech Stack:** C++20 (`-Wall -Wextra -Wpedantic`), GoogleTest (`rocksql_unit_tests`, `rocksql_integration_tests`), Python `pytest` + `psycopg` (`tests/e2e/`).

**Spec:** [2026-12-05-p5-2b-simd-vector-kernels-cast-fused-select-design.md](../specs/2026-12-05-p5-2b-simd-vector-kernels-cast-fused-select-design.md)

## Global Constraints
- Strictly preserve RockSQL code style: **clean logical blank lines** between logical phases/guards and **detailed comments** explaining invariants, overflow/NaN rules, lifetimes, and edge cases.
- **Zero compiler warnings** under `-Wall -Wextra -Wpedantic`.
- **Zero `git push`**: keep all commits local on `main`.
- **Zero cross-chunk upstream `VectorBuffer` pinning** (Phase 5.2a Critical Invariant C1: `HasSharedBuffer() == false` on upstream chunks after every `EvaluateExpression` / `Select`).
- **Single source of truth for PG casts**: never duplicate complex `NUMERIC` rescaling/rounding or temporal/text parsing logic between `value.cpp` and `vector_cast.cpp`.
- **100% PostgreSQL semantic parity**: checked overflow (`22003`), division/modulo by zero (`22012`), `INT_MIN / -1` (`22003`), `INT_MIN % -1 == 0`, `FLOAT8` finite-to-Inf (`22003`), `FLOAT8` `NaN == NaN` and `NaN > +Inf`, NULL-before-error, and `SQL_NULL` `std::monostate` safety.

## Review Focus
1. **Non-`CONSTANT` `TypeId::SQL_NULL` (`FLAT` / `DICTIONARY` `std::monostate`) inputs**: e.g. `CASE WHEN a > 0 THEN NULL ELSE NULL END` feeding `EvalUnary`, `EvalBinary`, `EvalDistinctKernel`, or `SelectNode` — must never assert in `Vector::GetData<T>()` or overwrite `out->type_` via `Reference()` (pinned in Task 3 & Task 4).
2. **`NUMERIC(0, 0)` normalization on `FLAT` `EvalCast` outputs**: casting into a `Vector(LogicalType{TypeId::NUMERIC})` must normalize `out->type_` to `NUMERIC(18, 6)` identically to `CONSTANT` output so `GetValue()`/`SetValue()` never assert (pinned in Task 1).
3. **Mixed `NaN` / `-0.0` / `±Inf` batches in `FLOAT8` comparisons & fused `Select`**: NaN scan must catch a single `NaN` at the tail of a 1024-row chunk (or on a `CONSTANT` RHS) and switch cleanly to PG `CompareFloat8Pg` ordering (pinned in Task 2 & Task 4).
4. **NULL-before-error on `CONSTANT`-0 RHS division (`NULL / 0 -> NULL`) & mismatched `NUMERIC(p, s)` all-NULL batches**: `FLAT` all-NULL LHS divided by `CONSTANT 0` must return `NULL` (not `22012`), and all-NULL mismatched `NUMERIC` batches must return `NULL`/`0` selected rows rather than `INTERNAL_ERROR` (pinned in Task 2, Task 3 & Task 4).
5. **Nested recursive `AND` chains in fused `SelectNode`**: e.g. `(a > 0 AND b < 10) AND (c IS NOT NULL AND 100 / c > 1)` with `DICTIONARY`-sliced inputs and `working_chunk` RAII cleanup — must compose selection indices accurately across arbitrary nesting depth without pinning upstream buffers or triggering `22012` on excluded `FALSE`/`NULL` rows (pinned in Task 4).

---

### Task 1: Shared Unboxed `scalar_cast` Helpers & Vectorized Unboxed `CAST` Engine

**Files:**
- Modify: `src/common/value.hpp`, `src/common/value.cpp`
- Modify: `src/execution/expr/expr_internal.hpp`
- Create: `src/execution/expr/vector_cast.cpp`
- Modify: `CMakeLists.txt` (register `vector_cast.cpp` in `rocksql_core` and `tests/unit/phase5_2b_vector_kernels_test.cpp` in `rocksql_unit_tests`)
- Create: `tests/unit/phase5_2b_vector_kernels_test.cpp`

**Interfaces:**
- Consumes: `UnifiedVectorFormat`, `ValidityMask`, `Vector::GetData<T>()`, `Vector::AddString()`, `Value::CastTo`, `CurrentTimeZone()`
- Produces:
  - `namespace rocksql::scalar_cast` in `src/common/value.hpp` (`RescaleNumericRaw`, `NumericToInt4`, `NumericToInt8`, `NumericToFloat8`, `Float8ToNumericRaw`, `ParseBoolRaw`, `ParseInt4Raw`, `ParseInt8Raw`, `ParseFloat8Raw`, `ParseNumericRaw`, `ParseDateRaw`, `ParseTimestampRaw`, `ParseTimestampTzRaw`, `FormatInt4ToBuf`, `FormatInt8ToBuf`, `FormatFloat8Raw`, `FormatNumericRaw`, `FormatTimestampRaw`, `FormatTimestampTzRaw`)
  - `Status expr_detail::EvalCastVectorized(const Vector& src, LogicalType target, size_t count, UnifiedVectorFormat* fmt, Vector* out)`

- [ ] **Step 1: Register new source/test files in `CMakeLists.txt` and write failing unit test `Phase52bTest.VectorizedCastParityBoundariesTimezoneAndFallback`**

Cover in `tests/unit/phase5_2b_vector_kernels_test.cpp`:
1. Exhaustive parity against `Value::CastTo` across `FLAT` (`all_valid`), `FLAT` (nullable), `DICTIONARY` (sliced), `CONSTANT` (non-null & NULL), and oversized (`1500`-row) vectors for:
   - `INT4 <-> INT8 <-> FLOAT8 <-> BOOLEAN` (including `INT8 -> INT4` overflow `22003`, `FLOAT8 -> INT4`/`INT8` rounding & `±2^63`/`NaN`/`Inf` boundaries `22003`).
   - `INT4`/`INT8`/`FLOAT8`/`NUMERIC` -> `NUMERIC(p, s)` and `NUMERIC` -> `INT4`/`INT8`/`FLOAT8` (including `NUMERIC(0, 0)` normalization on `FLAT` outputs verifying `out.GetValue(i)` succeeds without assertion!).
   - `DATE <-> TIMESTAMP <-> TIMESTAMPTZ` (verifying timezone-aware conversion under non-UTC `ScopedTimeZone` if available or UTC).
   - Hot `-> TEXT` (`BOOLEAN`, `INT4`, `INT8`, `FLOAT8`, `NUMERIC`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`) and `TEXT ->` scalar parsing (including malformed `22P02` / `22007` / `22003` errors and NULL-before-error).
   - Cold/composite fallback (`ARRAY<INT4> -> ARRAY<INT8>`, `JSONB -> INT4`, `UUID -> TEXT`, `SQL_NULL -> INT4`, non-null `INT4 -> SQL_NULL` error).

- [ ] **Step 2: Run build to verify RED failure**

Run: `cmake --build build --target rocksql_unit_tests -j 4`
Expected: FAIL (`EvalCastVectorized` / `scalar_cast` not defined).

- [ ] **Step 3: Implement `rocksql::scalar_cast` in `src/common/value.{hpp,cpp}` and `expr_detail::EvalCastVectorized` in `src/execution/expr/vector_cast.cpp`**

1. Expose unboxed `scalar_cast::*` helpers in `src/common/value.hpp` and wire `Value::CastTo`, `Value::ParseFromText`, and `Value::ToPgText` in `src/common/value.cpp` to share the exact same underlying functions.
2. Declare `expr_detail::EvalCastVectorized(...)` in `src/execution/expr/expr_internal.hpp`.
3. Implement `src/execution/expr/vector_cast.cpp` with hoisted `(src_type, target_type)` dispatch, `FLAT && all_valid` tight loops, `NUMERIC(0, 0)` normalization on both `src` and `target` (resetting `*out = Vector(target, count)` if `out->type() != target`), hoisted `CurrentTimeZone()` for temporal/text casts, direct stack-buffer `std::to_chars` + `out->AddString()` for `-> TEXT`, and `Value::CastTo` fallback for cold/composite casts.

- [ ] **Step 4: Build & verify cast unit tests + existing type/vector tests pass**

Run: `cmake --build build --target rocksql_unit_tests -j 4 && ctest --test-dir build -R "Phase52b|TypesCodec|VectorExec|ExtendedTypes" -j 4 --output-on-failure`
Expected: PASS (0 warnings, all green).

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/common/value.hpp src/common/value.cpp src/execution/expr/expr_internal.hpp src/execution/expr/vector_cast.cpp tests/unit/phase5_2b_vector_kernels_test.cpp
git commit -m "feat(exec): add unboxed scalar_cast helpers and vectorized CAST engine"
```

---

### Task 2: SIMD-Friendly Templated Unary, Binary, Distinct & Batch `NUMERIC` Kernels

**Files:**
- Create: `src/execution/expr/vector_kernels.hpp`
- Modify: `src/execution/expr/expr_internal.hpp`
- Modify: `src/execution/expr/numeric_ops.cpp`
- Modify: `tests/unit/phase5_2b_vector_kernels_test.cpp`

**Interfaces:**
- Consumes: `UnifiedVectorFormat`, `ValidityMask`, `Vector::GetData<T>()`, `Vector::AddString()`, `expr_detail::CompareFloat8Pg`, `expr_detail::ApplyComparison`, `expr_detail::ApplyFloat8Comparison`, `expr_detail::EvalNumericBinaryOp`
- Produces:
  - `Status expr_detail::EvalNumericBinaryBatch(BinaryOp op, const Vector& left_vec, const Vector& right_vec, size_t count, UnifiedVectorFormat* left_fmt, UnifiedVectorFormat* right_fmt, Vector* out)`
  - `Status expr_detail::SelectNumericComparisonBatch(BinaryOp op, const Vector& left_vec, const Vector& right_vec, size_t count, UnifiedVectorFormat* left_fmt, UnifiedVectorFormat* right_fmt, SelectionVector* sel)`
  - `src/execution/expr/vector_kernels.hpp`:
    - `TryEvalUnaryVectorized(UnaryOp op, LogicalType return_type, const Vector& arg_vec, size_t count, UnifiedVectorFormat* fmt, Vector* out, bool* handled)`
    - `TryEvalBinaryVectorized(BinaryOp op, const Vector& left_vec, const Vector& right_vec, size_t count, UnifiedVectorFormat* left_fmt, UnifiedVectorFormat* right_fmt, Vector* out, bool* handled)`
    - `TryEvalDistinctVectorized(bool want_distinct, const Vector& left_vec, const Vector& right_vec, size_t count, UnifiedVectorFormat* left_fmt, UnifiedVectorFormat* right_fmt, Vector* out, bool* handled)`

- [ ] **Step 1: Write failing unit tests in `tests/unit/phase5_2b_vector_kernels_test.cpp`**

Add:
1. `Phase52bTest.TemplatedUnaryBinaryArithmeticOverflowAndNullSafety`:
   - Tests `FLAT+FLAT`, `FLAT+CONST`, `CONST+FLAT`, `DICTIONARY`, and nullable batches for `INT4`/`INT8` (`+`, `-`, `*`, `/`, `%`, unary `+`/`-`), `FLOAT8` (`+`, `-`, `*`, `/`, unary `+`/`-`), `NUMERIC` (`+`, `-`, `*`, `/`, `%`, unary `+`/`-`), `DATE +/- INT4`, and `DATE - DATE`.
   - Pins exact PG edge cases: `INT32_MIN / -1` (`22003`), `INT32_MIN % -1 == 0`, `INT64_MIN / -1` (`22003`), `INT64_MIN % -1 == 0`, `NULL / 0 -> NULL` (including `FLAT` all-NULL LHS with `CONSTANT 0` RHS!), `INT_MAX + NULL -> NULL`, `1e308 + 1e308` (`22003`), `Inf + 1.0 == Inf`, `1.0 / -0.0` (`22012`), `0.0 / 0.0` (`22012`), mismatched `NUMERIC(p, s)` all-NULL -> `NULL` vs non-NULL -> `INTERNAL_ERROR`.
2. `Phase52bTest.TemplatedComparisonsFloat8NanDistinctConcatAndOversized`:
   - Tests all 6 comparisons (`=`, `<>`, `<`, `<=`, `>`, `>=`) across `INT4`, `INT8`, `FLOAT8` (batches without `NaN` + batches with a single `NaN` at tail + `CONSTANT NaN` RHS + `-0.0 == +0.0` + `±Inf`), `BOOLEAN`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `NUMERIC`, `TEXT`, `BYTEA`, `UUID`, `INTERVAL`.
   - Tests `TEXT`/`BYTEA` `CONCAT`, `IS [NOT] DISTINCT FROM` (including `FLAT SQL_NULL` vs typed column and `SQL_NULL` vs `SQL_NULL`), and oversized `1500`-row batches.

- [ ] **Step 2: Run build to verify RED failure**

Run: `cmake --build build --target rocksql_unit_tests -j 4`
Expected: FAIL (`vector_kernels.hpp` / `EvalNumericBinaryBatch` not found).

- [ ] **Step 3: Implement batch `NUMERIC` kernels in `numeric_ops.cpp` and templated kernels in `vector_kernels.hpp`**

1. Declare `EvalNumericBinaryBatch` and `SelectNumericComparisonBatch` in `expr_internal.hpp` and implement them in `numeric_ops.cpp` (with full `(precision, scale)` equality after `NormalizeNumericSpec` and NULL-before-error preservation).
2. Create `src/execution/expr/vector_kernels.hpp` implementing `TryEvalUnaryVectorized`, `TryEvalBinaryVectorized`, and `TryEvalDistinctVectorized` with:
   - `FLAT+FLAT`, `FLAT+CONST`, `CONST+FLAT` `all_valid` `__restrict` raw-pointer fast paths.
   - Bit-accumulated `uint8_t overflow` for `INT4`/`INT8`/`DATE`/`FLOAT8` `ADD`/`SUB`/`MUL`.
   - Hoisted constant divisor fast path for `INT4`/`INT8`/`FLOAT8` `DIV`/`MOD` (preserving NULL-before-div0!).
   - Auto-vectorized `has_nan` scan + pure IEEE SIMD comparison fast path with `ApplyFloat8Comparison` fallback for `FLOAT8`.
   - Single-scratch-buffer `TEXT`/`BYTEA` `CONCAT`, upfront `SQL_NULL` handling in `EvalDistinct`, and zero-copy `UnaryOp::PLUS`.

- [ ] **Step 4: Build & verify unit tests pass**

Run: `cmake --build build --target rocksql_unit_tests -j 4 && ctest --test-dir build -R "Phase52b|VectorExec" -j 4 --output-on-failure`
Expected: PASS (0 warnings, all green).

- [ ] **Step 5: Commit**

```bash
git add src/execution/expr/expr_internal.hpp src/execution/expr/numeric_ops.cpp src/execution/expr/vector_kernels.hpp tests/unit/phase5_2b_vector_kernels_test.cpp
git commit -m "feat(exec): add SIMD-friendly templated unary, binary, distinct & numeric batch kernels"
```

---

### Task 3: Wire Hoisted Kernels & Vectorized `CAST` into `ExpressionExecutor` (`EvalUnary`, `EvalBinary`, `EvalCast`)

**Files:**
- Modify: `src/execution/expression_executor.cpp`
- Modify: `tests/unit/phase5_2b_vector_kernels_test.cpp`

**Interfaces:**
- Consumes: `expr_detail::TryEvalUnaryVectorized`, `expr_detail::TryEvalBinaryVectorized`, `expr_detail::TryEvalDistinctVectorized`, `expr_detail::EvalCastVectorized`
- Produces: Fully vectorized `EvalUnary`, `EvalBinary`, and `EvalCast` in `ExpressionExecutor` with upfront `TypeId::SQL_NULL` & `CONSTANT`-NULL gates and zero upstream buffer pinning.

- [ ] **Step 1: Add failing unit test `Phase52bTest.ExpressionExecutorHoistedKernelsSqlNullAndZeroPinning`**

Verify through stateful `ExpressionExecutor`:
1. Non-`CONSTANT` (`FLAT` from `CASE WHEN c > 0 THEN NULL ELSE NULL END`) `TypeId::SQL_NULL` feeding `EvalUnary` (`-x`, `+x`), `EvalBinary` (`x + NULL`, `x = NULL`, `x IS DISTINCT FROM c`), and `EvalCast` (`x::INT4`) — zero crashes, exact `NULL` / boolean results, `out->type()` preserved.
2. `UnaryOp::PLUS` zero-copy `Reference` over `COLUMN_REF` does not pin upstream `DataChunk` buffers after `ExpressionExecutor` child cleanup, and returns `UNDEFINED_FUNCTION` on invalid types (e.g. `TEXT`).
3. Multi-chunk reuse across `UNARY`, `BINARY`, `IS DISTINCT FROM`, `CAST`, and cold `JSONB`/`ARRAY` fallback with `HasSharedBuffer() == false` on all upstream input columns.

- [ ] **Step 2: Wire `EvalUnary`, `EvalBinary`, and `EvalCast` in `src/execution/expression_executor.cpp`**

1. Include `"execution/expr/vector_kernels.hpp"` in `expression_executor.cpp`.
2. Update `EvalUnary`: upfront `SQL_NULL` / `CONSTANT`-NULL gate (`SetConstantPreservingType`), then `TryEvalUnaryVectorized`, falling back to `EvalUnaryRow` for `INTERVAL` negation and unsupported type errors.
3. Update `EvalBinary`: keep `TEXT` `LIKE`/`ILIKE`/RE2 cached fast paths and `CONSTANT+CONSTANT` fast path; add upfront `SQL_NULL` / `CONSTANT`-NULL gate for strict ops; dispatch `TryEvalDistinctVectorized` for `IS [NOT] DISTINCT FROM` and `TryEvalBinaryVectorized` for all scalar ops; fall back to `EvalDistinctRow` / `EvalBinaryNonNullRow` for cold `JSONB`/`ARRAY`/`STRUCT`/mixed-temporal ops.
4. Update `EvalCast`: delegate directly to `expr_detail::EvalCastVectorized(arg_vec, cast.return_type, count, &state->left_fmt, out)`.

- [ ] **Step 3: Build & verify expression regression suite passes**

Run: `cmake --build build --target rocksql_unit_tests rocksql_integration_tests -j 4 && ctest --test-dir build -R "Phase52|VectorExec|ExtendedTypes|ArrayStruct|Jsonb|Subquery|ParamsBinding" -j 4 --output-on-failure`
Expected: PASS (0 warnings, all green).

- [ ] **Step 4: Commit**

```bash
git add src/execution/expression_executor.cpp tests/unit/phase5_2b_vector_kernels_test.cpp
git commit -m "feat(exec): wire vectorized kernels and unboxed CAST into ExpressionExecutor"
```

---

### Task 4: Fused Predicate-to-`SelectionVector` & Conjunctive `AND` Short-Circuit in `SelectNode`

**Files:**
- Modify: `src/execution/expr/vector_kernels.hpp`
- Modify: `src/execution/expression_executor.cpp`
- Modify: `tests/unit/phase5_2b_vector_kernels_test.cpp`

**Interfaces:**
- Consumes: `UnifiedVectorFormat`, `ExpressionState`, `expr_detail::SelectNumericComparisonBatch`, `CompiledLikePattern`, `CompiledPosixRegex`
- Produces:
  - Direct-to-`SelectionVector` templates in `vector_kernels.hpp` (`TrySelectBinaryVectorized`, `TrySelectDistinctVectorized`)
  - Fused `SelectNode` in `expression_executor.cpp` handling `BoundBoolExpr(AND)` (recursive short-circuit), `BoundNullTestExpr`, `BoundBinaryExpr` (comparisons, `IS [NOT] DISTINCT FROM`, `LIKE`/`ILIKE`, RE2 `REGEX_*`) without materializing `select_pred_vec`.

- [ ] **Step 1: Write failing unit test `Phase52bTest.FusedSelectComparisonsNullTestLikeRe2AndShortCircuitNoPinning`**

Cover:
1. Direct parity between `ExpressionExecutor::Select(...)` and materializing `Evaluate(...)` across:
   - All 6 comparisons on `INT4`, `INT8`, `FLOAT8` (with & without `NaN`, `-0.0`, `±Inf`), `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `NUMERIC`, `BOOLEAN`, `TEXT`, `BYTEA`, `UUID`, `INTERVAL` over `FLAT`, `CONSTANT`, `DICTIONARY`, nullable, and oversized (`1500`-row) inputs.
   - `IS [NOT] DISTINCT FROM` (including `SQL_NULL` operands) and `IS [NOT] NULL` (`all_valid`, nullable, `CONSTANT`).
   - `LIKE`/`ILIKE` and RE2 `~`/`!~`/`~*`/`!~*` (including `NULL ~ '['` safety and dynamic `$1` rebinding).
   - Nested recursive conjunctive `AND` chains: `(a > 0 AND b < 100) AND (c IS NOT NULL AND 100 / c > 1)` proving both `FALSE` and `NULL` rows short-circuit BEFORE `100 / c` (zero `22012` errors!), all-false short-circuit on conjunct 0, and all-true fast path.
   - Cold binary predicate fallback (`JSONB @>`, `ARRAY @>`) and `OR`/`NOT`/`CASE` fallback.
   - Strict zero upstream buffer pinning: assert `chunk.data(c).HasSharedBuffer() == false` immediately after EVERY fused `Select()` call!

- [ ] **Step 2: Add fused selection templates in `vector_kernels.hpp` and wire fused `SelectNode` in `expression_executor.cpp`**

1. Implement `TrySelectBinaryVectorized` and `TrySelectDistinctVectorized` in `src/execution/expr/vector_kernels.hpp` (mirroring the `FLAT+FLAT`/`FLAT+CONST`/`CONST+FLAT` `all_valid` + `UnifiedVectorFormat` hierarchy, including `FLOAT8` NaN-scan SIMD fast path and `SelectNumericComparisonBatch`).
2. Add `SelectTextLikeBinary` and `SelectTextRegexBinary` in `expression_executor.cpp` (reusing `ExpressionState`'s 1-slot pattern caches with NULL-before-compile `2201B` safety).
3. Upgrade `SelectNode` in `expression_executor.cpp`:
   - Fused `BoundBoolExpr(AND)` with `WorkingChunkClearGuard` and recursive `SelectNode` (avoiding `working_chunk` slice when `sel->size() == count`).
   - Fused `BoundNullTestExpr` with `ChildVecReleaseGuard` and `all_valid` O(1) short-circuit.
   - Fused `BoundBinaryExpr` checking operand type eligibility BEFORE evaluating children (so cold `JSONB`/`ARRAY`/`STRUCT` binary predicates never evaluate children twice).
   - General fallback via `EvaluateNode` + `select_pred_vec` + `PredReleaseGuard`.

- [ ] **Step 3: Build & verify all operator & expression regression suites pass**

Run: `cmake --build build --target rocksql_unit_tests rocksql_integration_tests -j 4 && ctest --test-dir build -R "Phase52|Phase51|VectorExec|JoinExec|Inlj|MergeJoin|AggFilter|Window|ParallelRuntimeFilter|StreamingPortal" -j 4 --output-on-failure`
Expected: PASS (0 warnings, all green).

- [ ] **Step 4: Commit**

```bash
git add src/execution/expr/vector_kernels.hpp src/execution/expression_executor.cpp tests/unit/phase5_2b_vector_kernels_test.cpp
git commit -m "feat(exec): fuse comparisons, pattern ops, null tests & AND chains in SelectNode"
```

---

### Task 5: Integration Suite, Live Wire E2E, Roadmap Ledger Sync, Independent `pro` Review & Final Gate

**Files:**
- Modify: `CMakeLists.txt` (register `tests/integration/phase5_2b_integration_test.cpp`)
- Create: `tests/integration/phase5_2b_integration_test.cpp`
- Create: `tests/e2e/test_phase5_2b_vector_kernels.py`
- Modify: `docs/superpowers/specs/2026-12-05-executor-v2-roadmap-and-refactoring.md` (mark **5.2b** `[x] Done` with spec/plan links and check off the Phase 5.2b Master Capability Checklist items)

- [ ] **Step 1: Write `tests/integration/phase5_2b_integration_test.cpp` and `tests/e2e/test_phase5_2b_vector_kernels.py`**

Cover end-to-end SQL scenarios over multi-batch (`> 2500` rows) tables:
1. Chained conjunctive `WHERE` `AND` filters combining integer/float/numeric/date/timestamp/text comparisons, `IS NOT NULL`, `IS DISTINCT FROM`, `LIKE`/`ILIKE`, RE2 `~`, and short-circuited `100 / x > 1` guards.
2. Heavy vectorized `CAST` pipelines (`INT4`/`INT8`/`FLOAT8`/`NUMERIC(18,4)`/`DATE`/`TIMESTAMP`/`TIMESTAMPTZ`/`TEXT`), `FLOAT8` `NaN`/`Infinity`/`-0.0` SQL queries, `NUMERIC` multi-scale arithmetic, and exact SQLSTATE error checks (`22003`, `22012`, `22P02`, `22007`, `2201B`).
3. Parallel (`max_parallel_workers_per_gather = 4`) vs sequential (`0`) parity, streaming portals (`ExecutePortal` / `cur.stream()` + early close), and zero `MemoryManager` leaks.

- [ ] **Step 2: Update Roadmap Ledger & run Phase 5.2b suites**

Update `docs/superpowers/specs/2026-12-05-executor-v2-roadmap-and-refactoring.md` to mark **5.2b** `[x] Done` with spec/plan links and check off the Phase 5.2b Master Capability Checklist items.

Run: `cmake --build build -j 4 && ctest --test-dir build -R "Phase52b" -j 4 --output-on-failure && ROCKSQL_SERVER_BIN=build/rocksql-server .venv/bin/pytest tests/e2e/test_phase5_2b_vector_kernels.py -v`
Expected: PASS (0 warnings).

- [ ] **Step 3: Commit integration/E2E suites & ledger update**

```bash
git add CMakeLists.txt tests/integration/phase5_2b_integration_test.cpp tests/e2e/test_phase5_2b_vector_kernels.py docs/superpowers/specs/2026-12-05-executor-v2-roadmap-and-refactoring.md
git commit -m "test(exec): add Phase 5.2b integration/E2E suites and mark roadmap 5.2b complete"
```

- [ ] **Step 4: Run independent `pro` whole-branch code review (`<plan-base>..HEAD`) and single TDD hardening pass (if findings exist)**

- Dispatch a fresh `pro` `research` reviewer subagent to audit the entire Phase 5.2b diff against the spec, overflow/NaN/NULL-before-error parity, `SQL_NULL` safety, `NUMERIC(0, 0)` normalization, CoW/buffer-pinning safety, and repository code style (logical blank lines & detailed comments).
- Fix any valid findings in one hardening commit.

- [ ] **Step 5: Run final full verification gate strictly AFTER the final edit**

- `cmake --build build -j 4` (**0 warnings** under `-Wall -Wextra -Wpedantic`)
- `ctest --test-dir build -LE e2e -j 4 --output-on-failure` (**100% PASS**)
- `ctest --test-dir build -L e2e --output-on-failure` (**100% PASS**)
