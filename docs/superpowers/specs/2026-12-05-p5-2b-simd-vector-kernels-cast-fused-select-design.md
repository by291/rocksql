# Phase 5.2b Design: SIMD-Friendly Templated Vector Kernels, Vectorized `CAST` & Fused `Select`

**Date**: 2026-12-05  
**Phase**: Executor v2 Roadmap — Phase 5.2b (Resolves Bottleneck **E1-b**)  
**Depends On**: Phase 5.2a (`UnifiedVectorFormat`, stateful `ExpressionExecutor` / `ExpressionState`, Google `RE2` & `CompiledLikePattern`)  
**Status**: Hardened (Builder Check 3/3 Resolved) — Ready for User Approval

---

## 1. Intent & Why

Phase 5.2a eliminated per-chunk heap allocations and per-row `LIKE`/regex recompilation by introducing `UnifiedVectorFormat`, persistent `ExpressionState` trees, and migrating all 14 hot-path execution operators to stateful `ExpressionExecutor` instances.

However, the inner evaluation loops inside `src/execution/expression_executor.cpp` still pay heavy per-row interpretation overhead:

1. **Row-oriented unary/binary loops**: `EvalUnary`, `EvalBinary`, and `EvalDistinctRow` call `EvalUnaryRow` / `EvalBinaryNonNullRow` / `EvalDistinctRow` once per row. Every element re-dispatches `switch (TypeId)`, `switch (BinaryOp)`, `Vector::IsNull()` (`switch (vector_type_)`), `Vector::Get*()` (`std::get_if`), and `out->Set*()` (`DetachForWrite()` + `std::get_if` + bitmask update), completely preventing Clang/GCC NEON/AVX2 auto-vectorization.
2. **Boxed `CAST` evaluation**: `EvalCast` invokes `arg_vec.GetValue(i).CastTo(target)` and `out->SetValue(i, ...)` for every non-NULL row, boxing and unboxing through `Value` (`std::variant`) on every single element even for trivial casts like `INT4 -> INT8`, `INT4 -> FLOAT8`, or `NUMERIC` rescaling.
3. **Materialized boolean predicates in `Select()`**: `SelectNode` always materializes a full `BOOLEAN` output vector (and `EvalBool(AND)` writes 3VL boolean values + copies sliced chunks) before scanning that boolean vector a second time to build `SelectionVector`.

**Phase 5.2b** resolves all three bottlenecks directly on top of Phase 5.2a's `UnifiedVectorFormat` and `ExpressionState`:
- Hoists `(TypeId, Op, Layout, AllValid)` dispatch outside inner loops into portable, SIMD auto-vectorization-friendly C++20 templated kernels (`src/execution/expr/vector_kernels.hpp` + batch `NUMERIC` kernels in `src/execution/expr/numeric_ops.cpp`).
- Replaces per-row `Value::CastTo` boxing in `EvalCast` with unboxed vectorized cast kernels (`src/execution/expr/vector_cast.cpp`), sharing a single source of truth for PG parsing/rounding/rescaling with `src/common/value.cpp`.
- Fuses comparisons, `IS [NOT] DISTINCT FROM`, `NULL_TEST`, `LIKE`/`ILIKE`, RE2 regex ops, and conjunctive `AND` chains directly into `SelectionVector` inside `SelectNode` with zero intermediate `BOOLEAN` vector materialization.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
1. **SIMD-friendly hoisted unary & binary kernels** (`src/execution/expr/vector_kernels.hpp`, `src/execution/expr/numeric_ops.cpp`):
   - Specialize tight raw-pointer (`const T* __restrict`) loops for `FLAT+FLAT` (`all_valid`), `FLAT+CONSTANT` (`all_valid`), and `CONSTANT+FLAT` (`all_valid`), enabling ARM64 NEON and x86_64 AVX2 auto-vectorization under `-O2`/`-O3`.
   - Use `UnifiedVectorFormat` + direct `out->GetData<OutT>()` / `out->validity()` bitmask writes (zero per-row `DetachForWrite()` or `std::get_if`) for `DICTIONARY` and nullable inputs.
   - Maintain 100% PostgreSQL semantic parity: checked integer overflow (`22003`), division/modulo by zero (`22012`), `INT_MIN / -1` (`22003`), `INT_MIN % -1 == 0`, `FLOAT8` finite-to-infinite overflow (`22003`), `FLOAT8` PG total ordering (`-Inf < finite < +Inf < NaN`, `-0.0 == +0.0`, `NaN == NaN`), exact 128/256-bit `NUMERIC` arithmetic, and NULL-before-error propagation.
2. **Vectorized unboxed `CAST` kernels** (`src/execution/expr/vector_cast.cpp` + shared unboxed helpers in `src/common/value.{hpp,cpp}`):
   - Zero `Value` boxing for all hot scalar casts: numeric widenings/narrowings (`INT4`/`INT8`/`FLOAT8`/`BOOLEAN`/`NUMERIC`), temporal casts (`DATE`/`TIMESTAMP`/`TIMESTAMPTZ` with `CurrentTimeZone()` hoisted once per batch), hot scalar `-> TEXT` (`std::to_chars` / stack formatting directly into `out->AddString`), and hot `TEXT ->` scalar parsing.
   - Preserve exact PostgreSQL rounding, range checks, SQLSTATE codes (`22003`, `22P02`, `22007`, `42846`), and identity zero-copy `Reference()`.
3. **Fused predicate-to-`SelectionVector` evaluation in `SelectNode`**:
   - Eliminate intermediate `BOOLEAN` vector materialization for comparisons (`=`, `<>`, `<`, `<=`, `>`, `>=`), `IS [NOT] DISTINCT FROM`, `IS [NOT] NULL`, `LIKE`/`ILIKE`, RE2 regex ops (`~`/`!~`/`~*`/`!~*`), and recursive conjunctive `AND` chains.
   - Short-circuit top-level `AND` chains strictly left-to-right on both `FALSE` and `NULL` rows (since neither can satisfy `WHERE`), stopping immediately when surviving row count hits `0`.
4. **Zero regressions & strict Phase 5.2a invariant preservation**:
   - Preserve zero cross-chunk upstream `VectorBuffer` pinning (Critical Invariant C1 via `ReleaseSharedRef()` and `WorkingChunkClearGuard`).
   - Compile with **0 warnings** under `-Wall -Wextra -Wpedantic`, pass 100% of unit, integration, SLT, and live wire E2E suites.

### Non-Goals
- Rewriting all ~100 built-in scalar functions across `src/function/{math,string,datetime,array,jsonb}_functions.cpp` (already compiled via inlined `RunScalarRowLoop`; not part of E1-b core bottleneck).
- Hand-written dual-architecture NEON (`<arm_neon.h>`) + AVX2 (`<immintrin.h>`) intrinsics for expression arithmetic (explicit SIMD intrinsics are reserved for Phase 5.3a SwissTable 16B salt probing).
- JIT / LLVM codegen or changes to `DataChunk` / `Vector` memory layout.
- Operator-level hash table / aggregate / sort kernel changes (Phase 5.3a / 5.3b).

### Anti-Goals
- **Silent semantic drift on edge cases**: Any optimization that breaks PG `NaN == NaN`, `INT_MIN % -1 == 0`, `1 / NULL -> NULL` (no `22012`), `NULL ~ '[' -> NULL` (no `2201B`), or `CASE`/`AND` short-circuiting (`(x <> 0) AND (10 / x > 1)`).
- **Duplicated PG parsing/rounding logic**: Copy-pasting complex `ParseNumericText`/`RescaleNumeric`/`ParseDate`/`ParseTimestamp` implementations into `vector_cast.cpp` instead of sharing single-source-of-truth unboxed helpers with `value.cpp`.
- **Upstream `VectorBuffer` pinning**: Allowing fused `SelectNode` or vectorized kernels to retain shared `VectorBuffer` references across chunks.

---

## 3. Approaches Considered

### Scope Decision
- **Approach A (Chosen)**: Focus strictly on the **E1-b expression engine core** (`vector_kernels.hpp`, `vector_cast.cpp`, batch `numeric_ops.cpp`, and fused `SelectNode` in `expression_executor.cpp`), leaving cold composite/JSONB/interval-complex paths to existing fallback helpers and keeping `src/function/` untouched.
- **Approach B (Rejected)**: Also rewrite all scalar functions across `src/function/{math,string,datetime}_functions.cpp` (~180 KB, ~100 functions) to `UnifiedVectorFormat` direct loops. Triples scope and regression surface while yielding minimal incremental gain over the existing compile-time-inlined `RunScalarRowLoop`.

### SIMD Strategy Decision
- **Strategy 1 (Chosen)**: **Portable SIMD-friendly C++20 kernels** with specialized `FLAT+FLAT` / `FLAT+CONST` / `CONST+FLAT` `all_valid` inner loops over `const T* __restrict` pointers and block/flag overflow accumulation, letting Clang/GCC auto-vectorize cleanly for both ARM64 NEON and x86_64 AVX2 with zero `#ifdef` divergence.
- **Strategy 2 (Rejected)**: Hand-written NEON + AVX2 intrinsics with scalar fallback. Doubles code volume and introduces an untested AVX2 branch on Apple Silicon development hosts.

---

## 4. Detailed Architecture & Contracts

### 4.1 Module Map

| File | Role |
| :--- | :--- |
| `src/common/value.hpp` / `src/common/value.cpp` | Expose clean unboxed `scalar_cast` helpers (`RescaleNumericRaw`, `RoundNumericToInt4`, `RoundNumericToInt8`, `NumericToFloat8`, `Float8ToNumericRaw`, `ParseBoolRaw`, `ParseInt4Raw`, `ParseInt8Raw`, `ParseFloat8Raw`, `ParseNumericRaw`, `ParseDateRaw`, `ParseTimestampRaw`, `ParseTimestampTzRaw`, `FormatInt4ToBuf`, `FormatInt8ToBuf`, `FormatFloat8`, `FormatNumeric`, `FormatTimestamp`, `FormatTimestampTz`) shared by both `Value::CastTo`/`ParseFromText`/`ToPgText` and `vector_cast.cpp` (single source of truth). |
| `src/execution/expr/expr_internal.hpp` | Declare internal batch entry points for `vector_cast.cpp`, `numeric_ops.cpp`, and shared scalar comparison/ordering predicates (`CompareFloat8Pg`, `ApplyComparison`, `ApplyFloat8Comparison`). |
| `src/execution/expr/vector_kernels.hpp` (new) | Header-only internal templates (`namespace rocksql::expr_detail`) implementing hoisted SIMD-friendly unary, binary arithmetic, binary comparison, `IS [NOT] DISTINCT FROM`, and direct-to-`SelectionVector` kernels. Included strictly by `src/execution/expression_executor.cpp` (never public). |
| `src/execution/expr/numeric_ops.cpp` | Add hoisted batch functions `EvalNumericBinaryBatch(...)` and `SelectNumericComparisonBatch(...)` reusing existing 128/256-bit `NUMERIC` arithmetic and hoisting `NormalizeNumericSpec` + scale checks out of the row loop. |
| `src/execution/expr/vector_cast.cpp` (new) | Implement `EvalCastVectorized(const Vector& src, LogicalType target, size_t count, UnifiedVectorFormat* fmt, Vector* out)` covering all hot scalar cast pairs without `Value` boxing, delegating cold/composite casts (`ARRAY`, `STRUCT`, `JSONB`, `UUID`, `BYTEA`, `INTERVAL`) to `Value::CastTo`. |
| `src/execution/expression_executor.cpp` | Wire `EvalUnary`, `EvalBinary`, `EvalCast`, and `SelectNode` to the hoisted vector kernels, vectorized cast engine, and fused selection paths (keeping full backward compatibility for static `Evaluate`/`Select` and cold fallback paths). |
| `CMakeLists.txt` | Register `src/execution/expr/vector_cast.cpp` in `rocksql_core` and new Phase 5.2b tests in `rocksql_unit_tests` / `rocksql_integration_tests`. |

---

### 4.2 Pillar 1: Portable SIMD-Friendly Templated Vector Kernels (`vector_kernels.hpp` & `numeric_ops.cpp`)

#### 4.2.1 Layout & Validity Dispatch Hierarchy

For any binary kernel `(left_vec, right_vec, count, left_fmt, right_fmt, out)`:
1. **Upfront `TypeId::SQL_NULL` & `CONSTANT`-NULL Gate (Builder Check Resolution #1 — Executed STRICTLY BEFORE `out->Reset(count)` / `out->GetData<OutT>()`)**:
   - `VectorBuffer` stores `std::monostate{}` for `TypeId::SQL_NULL`, so calling `out->GetData<OutT>()` on a `SQL_NULL` vector or dereferencing `fmt.GetData<T>()` on a non-`CONSTANT` `SQL_NULL` input (e.g., `FLAT` `SQL_NULL` from `CASE WHEN ... THEN NULL ELSE NULL END`) would assert/crash.
   - For **strict (non-`DISTINCT`) binary ops**: if `left_vec.type().id == TypeId::SQL_NULL || right_vec.type().id == TypeId::SQL_NULL`, OR `(left_vec.vector_type() == VectorType::CONSTANT && left_vec.IsNull(0))`, OR `(right_vec.vector_type() == VectorType::CONSTANT && right_vec.IsNull(0))`, immediately call `expr_detail::SetConstantPreservingType(out, Value::Null())` and return `Status::Ok()` (**O(1) short-circuit**, preserving `out->type()` even when `expr.return_type` is `SQL_NULL`).
   - For **`EvalUnary`**: if `arg_vec.type().id == TypeId::SQL_NULL || (arg_vec.vector_type() == VectorType::CONSTANT && arg_vec.IsNull(0))`, immediately call `expr_detail::SetConstantPreservingType(out, Value::Null())` and return `Status::Ok()`.
   - For **`IS [NOT] DISTINCT FROM`** (`EvalDistinctKernel` / `SelectDistinctKernel`): handle `TypeId::SQL_NULL` operands **BEFORE** any operand type-equality check:
     - Both `SQL_NULL`: every row is `(NULL, NULL)` -> emit `CONSTANT` `Value::MakeBool(!want_distinct)` (or `Select`: `0` vs `[0..count-1]`).
     - Exactly one side `SQL_NULL`: unpack the typed operand via `UnifiedVectorFormat`; for each row `i`, `const bool other_null = !other_fmt.IsValid(other_fmt.get_index(i));` -> result is `other_null ? !want_distinct : want_distinct`.
2. `CONSTANT + CONSTANT`: Handled upfront in `EvalBinary` (row 0 computed once, output is `VectorType::CONSTANT`).
3. Prepare output once (now guaranteed concrete non-`SQL_NULL` `OutT`): `out->Reset(count);` and obtain raw output pointer `OutT* __restrict dst = out->GetData<OutT>();` and `ValidityMask& out_val = out->validity();` **once before the loop** (zero per-row `DetachForWrite()`, zero per-row `std::get_if`).
4. Unpack both inputs via `left_vec.ToUnifiedFormat(count, left_fmt)` and `right_vec.ToUnifiedFormat(count, right_fmt)` (zero heap allocations for `count <= 1024`).
5. **Fast-path dispatch** (checked ONCE before the loop):
   - **Case 1 (`FLAT + FLAT`, both `all_valid`)**:
     ```cpp
     const L* __restrict l = left_fmt->GetData<L>();
     const R* __restrict r = right_fmt->GetData<R>();
     // Pure contiguous loop: [0 .. count) with zero sel[] indirection and zero NULL checks.
     ```
   - **Case 2 (`FLAT + CONSTANT`, both `all_valid`)**:
     ```cpp
     const L* __restrict l = left_fmt->GetData<L>();
     const R r_val = right_fmt->GetData<R>()[0];
     // Pure contiguous loop with scalar broadcast `r_val` in a register!
     ```
   - **Case 3 (`CONSTANT + FLAT`, both `all_valid`)**:
     ```cpp
     const L l_val = left_fmt->GetData<L>()[0];
     const R* __restrict r = right_fmt->GetData<R>();
     ```
   - **Case 4 (General `UnifiedVectorFormat` — `DICTIONARY` and/or nullable)**:
     - If `left_fmt->all_valid && right_fmt->all_valid`: skip validity checks, index via `l[l_sel[i]]` and `r[r_sel[i]]`.
     - Else: iterate `i = 0 .. count - 1`; if `!left_fmt->IsValid(li) || !right_fmt->IsValid(ri)`, call `out_val.SetInvalid(i); continue;`, otherwise compute `dst[i]`.

#### 4.2.2 Exact PostgreSQL Overflow & Special-Value Semantics in Tight Loops

1. **Checked `INT4` / `INT8` `ADD` / `SUB` / `MUL`**:
   - On `all_valid` fast paths (`FLAT+FLAT`, `FLAT+CONST`, `CONST+FLAT`), accumulate overflow without an early-exit branch inside the loop:
     ```cpp
     uint8_t overflow = 0;
     for (size_t i = 0; i < count; ++i) {
       overflow |= static_cast<uint8_t>(__builtin_add_overflow(l[i], r[i], &dst[i]));
     }
     if (overflow != 0) {
       return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE, kRangeMsg);
     }
     ```
     Since `ADD`/`SUB`/`MUL` can only ever raise `NUMERIC_OUT_OF_RANGE`, deferring the error check until the end of the `<= 1024`-row batch is 100% semantically identical while allowing LLVM to keep the loop straight-line and auto-vectorizable.
   - On nullable inputs (`Case 4`), NULL rows are skipped BEFORE invoking `__builtin_*_overflow`, guaranteeing `INT_MAX + NULL -> NULL` never triggers `22003`.
2. **Checked `INT4` / `INT8` `DIV` / `MOD`**:
   - When RHS is a non-NULL `CONSTANT` `r_val`:
     - Check `if (r_val == 0) return Status::Error(DIVISION_BY_ZERO, ...)` **once** when any non-NULL LHS row exists (note: if LHS is all-NULL, `NULL / 0` MUST return `NULL`, NOT `22012`! So on `all_valid` LHS with `count > 0`, hoist `r_val == 0` outside the loop; on nullable LHS, only fail if a non-NULL LHS row is actually encountered!).
     - When `r_val != 0 && r_val != -1` on `all_valid` `FLAT + CONST`: pure branchless `dst[i] = l[i] / r_val` (or `% r_val`), letting the compiler replace constant division with multiply-shift SIMD!
     - When `r_val == -1`: `DIV` checks `l[i] == MIN` -> `22003`; `MOD` writes `0` for `l[i] == MIN` (avoiding UB).
   - For general non-constant RHS: check `r_val == 0` (`22012`) before `l_val == MIN && r_val == -1` (`22003` for `DIV`, `0` for `MOD`) in row order.
3. **`FLOAT8` Arithmetic (`ADD`, `SUB`, `MUL`, `DIV`)**:
   - `ADD` / `SUB` / `MUL` on `all_valid`: accumulate finite-to-infinite overflow flag `uint8_t ovf = 0`:
     ```cpp
     for (size_t i = 0; i < count; ++i) {
       const double a = l[i];
       const double b = r[i];
       const double res = a + b;
       dst[i] = res;
       ovf |= static_cast<uint8_t>(std::isfinite(a) && std::isfinite(b) && !std::isfinite(res));
     }
     if (ovf != 0) {
       return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE, "value out of range: overflow");
     }
     ```
   - `DIV`: preserves exact row-order precedence between `r == 0.0` (`22012`) and finite-to-infinite overflow (`22003`). When RHS is a non-zero `CONSTANT` on `all_valid` LHS, `r == 0.0` is hoisted outside the loop and only finite-to-infinite overflow is checked.
4. **`FLOAT8` Comparisons (`EQ`, `NEQ`, `LT`, `LTE`, `GT`, `GTE`) — PostgreSQL `NaN` Parity + SIMD**:
   - PostgreSQL defines `NaN == NaN` and `NaN > +Inf`, whereas IEEE-754 defines `NaN != NaN` and `NaN < x == false`.
   - On `all_valid` fast paths (`FLAT+FLAT`, `FLAT+CONST`, `CONST+FLAT`), run a fast auto-vectorized NaN check:
     ```cpp
     uint8_t has_nan = 0;
     for (size_t i = 0; i < count; ++i) {
       has_nan |= static_cast<uint8_t>((l[i] != l[i]) | (r[i] != r[i]));
     }
     ```
     (For `FLAT+CONST`, check `std::isnan(r_val)` once and only scan `l[i] != l[i]`!)
   - When `has_nan == 0` (99.99% of real queries): execute pure IEEE `dst[i] = static_cast<uint8_t>(l[i] <op> r[i])` — 100% SIMD auto-vectorizable and **exact** for `-Inf`, `+Inf`, `-0.0 == +0.0`, and all finite doubles!
   - When `has_nan != 0` (or on nullable inputs): execute `ApplyFloat8Comparison(op, a, b)`.
5. **Other Scalar Binary & Unary Ops**:
   - **Unary `PLUS` / `MINUS`**: Hoisted kernels for `INT4`, `INT8`, `FLOAT8`, `NUMERIC`. For `UnaryOp::PLUS`, after the upfront `SQL_NULL` gate, validate `return_type.id` is one of `{INT4, INT8, FLOAT8, NUMERIC, INTERVAL}` AND `arg_vec.type() == out->type()`, then zero-copy `out->Reference(arg_vec)` in O(1) (`ChildVecReleaseGuard` releases `arg_vec` while `out` retains its reference cleanly without mutating `out->type_`).
   - **Comparisons**: Templated `EvalCompareKernel<T, CmpOp>` for `INT4`, `INT8`, `BOOLEAN` (`uint8_t`), `DATE` (`int32_t`), `TIMESTAMP` (`int64_t`), `TIMESTAMPTZ` (`int64_t`), `NUMERIC` (`Int128`), `TEXT` (`std::string_view`), `BYTEA` (`std::string_view`), `UUID` (`ComparePgUuid`), `INTERVAL` (`ComparePgInterval`).
   - **`DATE +/- INT4` and `DATE - DATE`**: Hoisted checked `int32_t` add/sub kernels using the same `uint8_t overflow` accumulation pattern (`"date out of range"` / `"integer out of range"`).
   - **`TEXT` / `BYTEA` `CONCAT`**: Hoisted `UnifiedVectorFormat` loop reusing a single stack-local `std::string scratch` across rows (`scratch.clear(); scratch.append(l); scratch.append(r); dst[i] = out->AddString(scratch);`), eliminating per-row heap `std::string` allocation and per-row `SetText`/`DetachForWrite`.
   - **`IS DISTINCT FROM` / `IS NOT DISTINCT FROM`**: Hoisted `EvalDistinctKernel` over `INT4`, `INT8`, `FLOAT8` (PG NaN-aware), `BOOLEAN`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `NUMERIC`, `TEXT`, `BYTEA`, `UUID`, `INTERVAL` (with upfront `SQL_NULL` handling per §4.2.1); cold fallback (`JSONB`, `ARRAY`, `STRUCT`) retains `EvalDistinctRow`.
   - **Batch `NUMERIC` Arithmetic & Type-Mismatch Contract (`numeric_ops.cpp` — Builder Check Resolution #3)**:
     - `EvalNumericBinaryBatch`, `SelectNumericComparisonBatch`, and `EvalDistinctKernel` normalize `lhs_type`/`rhs_type`/`out_type` via `NormalizeNumericSpec` and require **full `(precision, scale)` equality** (`lhs_type == rhs_type` for comparisons/`IS DISTINCT FROM`, and `lhs_type == rhs_type && lhs_type == out_type` for `ADD`/`SUB`/`MOD`), matching `numeric_ops.cpp` verbatim.
     - **NULL-before-error preservation**: On `all_valid` batches (`count > 0`), mismatched `NUMERIC` specs fail immediately with `INTERNAL_ERROR`. On nullable batches (`!left_fmt.all_valid || !right_fmt.all_valid`), if specs mismatch, scan rows and fail with `INTERNAL_ERROR` ONLY when an actual non-NULL pair `(l_valid && r_valid)` is encountered (so all-NULL `FLAT` batches continue returning `NULL` / `0` matches identically to row-by-row `EvalBinary`). For `IS [NOT] DISTINCT FROM`, non-NULL pairs with `left_vec.type() != right_vec.type()` (after normalization) fail with `INTERNAL_ERROR`, while `(NULL, NULL)` and `(NULL, non-NULL)` pairs still resolve cleanly without error.

---

### 4.3 Pillar 2: Vectorized Unboxed `CAST` Engine (`vector_cast.cpp` & `common/value.{hpp,cpp}`)

#### 4.3.1 Shared Single-Source-of-Truth Unboxed Helpers (`namespace rocksql::scalar_cast`)

To guarantee zero semantic drift between `Value::CastTo`/`ParseFromText`/`ToPgText` and vectorized `EvalCast`, we expose clean unboxed functions in `src/common/value.hpp` (implemented directly in `src/common/value.cpp` by forwarding existing internal logic):

- **Numeric rescaling & conversions**:
  - `Result<Int128> RescaleNumericRaw(Int128 scaled, uint8_t src_scale, LogicalType target)` (used for `NUMERIC -> NUMERIC`, `INT4 -> NUMERIC`, `INT8 -> NUMERIC`)
  - `Result<int32_t> NumericToInt4(Int128 raw, uint8_t scale)`
  - `Result<int64_t> NumericToInt8(Int128 raw, uint8_t scale)`
  - `Result<double> NumericToFloat8(Int128 raw, uint8_t scale)`
  - `Result<Int128> Float8ToNumericRaw(double d, LogicalType target)`
- **Unboxed PG text parsing**:
  - `Result<bool> ParseBoolRaw(std::string_view text)`
  - `Result<int32_t> ParseInt4Raw(std::string_view text)`
  - `Result<int64_t> ParseInt8Raw(std::string_view text)`
  - `Result<double> ParseFloat8Raw(std::string_view text)`
  - `Result<Int128> ParseNumericRaw(LogicalType target, std::string_view text)`
  - `Result<int32_t> ParseDateRaw(std::string_view text)`
  - `Result<int64_t> ParseTimestampRaw(std::string_view text)`
  - `Result<int64_t> ParseTimestampTzRaw(std::string_view text, const TimeZoneSpec* tz)` (accepting hoisted `tz`!)
- **Unboxed PG text formatting**:
  - `std::string_view FormatInt4ToBuf(int32_t v, char (&buf)[16]) noexcept` (`std::to_chars`)
  - `std::string_view FormatInt8ToBuf(int64_t v, char (&buf)[32]) noexcept` (`std::to_chars`)
  - `std::string FormatFloat8Raw(double d)`
  - `std::string FormatNumericRaw(Int128 raw, uint8_t scale)`
  - `std::string FormatTimestampRaw(int64_t pg_usecs)`
  - `std::string FormatTimestampTzRaw(int64_t utc_pg_usecs, const TimeZoneSpec* tz)` (accepting hoisted `tz`!)

`Value::CastTo`, `Value::ParseFromText`, and `Value::ToPgText` delegate to these exact helpers so there is ONE implementation of every PostgreSQL parsing/rounding/formatting rule.

#### 4.3.2 Vectorized Cast Matrix (`src/execution/expr/vector_cast.cpp`)

`EvalCastVectorized(const Vector& src, LogicalType target, size_t count, UnifiedVectorFormat* fmt, Vector* out)`:

1. **Type normalization (Builder Check Resolution #2)**:
   - Normalize unparameterized `NUMERIC(0, 0)` to `LogicalType::Numeric(kDefaultNumericPrecision, kDefaultNumericScale)` (`NUMERIC(18, 6)`) on **both** `target` and `src_type` (matching `numeric_ops.cpp`). Validate `target.id != TypeId::INVALID`.
   - If `out->type() != target` after normalization (e.g., caller supplied `Vector out(LogicalType{TypeId::NUMERIC}, count)`), replace `*out = Vector(target, count)` before writing so `out->type_` is guaranteed to equal `NUMERIC(18, 6)` on both `CONSTANT` and `FLAT`/`DICTIONARY` paths (preventing `Value::MakeNumeric` and `Vector::SetValue` scale assertions).
2. **Identity fast path**: If `src_type == target` (and `src.type() == out->type()`) -> `out->Reference(src); return Status::Ok();`.
3. **Untyped `SQL_NULL` fast path**: If `src.type().id == TypeId::SQL_NULL` -> `out->SetConstant(Value::Null(target)); return Status::Ok();`.
4. **Constant fast path**: If `src.vector_type() == VectorType::CONSTANT`:
   - If `src.IsNull(0)` -> `out->SetConstant(Value::Null(target)); return Status::Ok();`.
   - Else cast row 0 via `src.GetValue(0).CastTo(target)` and `out->SetConstant(...)`.
5. **All-NULL check & layout unpack**: Unpack `src.ToUnifiedFormat(count, fmt)`. Ensure `out->Reset(count)` (or `*out = Vector(target, count)` if normalized in Step 1).
6. **Hoisted `(src.type().id, target.id)` dispatch** (switched ONCE per batch):
   - **Lossless SIMD-friendly fixed-width casts** (dedicated `FLAT && all_valid` tight loops + `UnifiedVectorFormat` fallback):
     - `INT4 -> INT8`, `INT4 -> FLOAT8`, `INT4 -> BOOLEAN` (`v != 0`)
     - `INT8 -> FLOAT8`, `INT8 -> BOOLEAN` (`v != 0`)
     - `BOOLEAN -> INT4` (`v ? 1 : 0`), `BOOLEAN -> INT8` (`v ? 1 : 0`)
   - **Checked fixed-width casts**:
     - `INT8 -> INT4` (bounds check `[INT32_MIN, INT32_MAX]`, `22003`)
     - `FLOAT8 -> INT4` (`isnan`/`isinf` + `std::round` bounds check, `22003`)
     - `FLOAT8 -> INT8` (`isnan`/`isinf` + `std::round` bounds check `[-2^63, 2^63)`, `22003`)
   - **NUMERIC casts**:
     - `INT4 -> NUMERIC`, `INT8 -> NUMERIC`, `NUMERIC -> NUMERIC` (with hoisted `RescaleNumericRaw` / `Pow10` fast path when `src_scale <= target.scale` and `target.precision == 38`), `FLOAT8 -> NUMERIC`, `NUMERIC -> INT4`, `NUMERIC -> INT8`, `NUMERIC -> FLOAT8`.
   - **Temporal casts** (hoisting `const TimeZoneSpec* tz = CurrentTimeZone();` ONCE per batch!):
     - `DATE -> TIMESTAMP` (checked `* kUsecsPerDay`), `DATE -> TIMESTAMPTZ`
     - `TIMESTAMP -> DATE`, `TIMESTAMP -> TIMESTAMPTZ`
     - `TIMESTAMPTZ -> TIMESTAMP`, `TIMESTAMPTZ -> DATE`
   - **Scalar `-> TEXT`** (direct `out->GetData<std::string_view>()[i] = out->AddString(...)`, zero `Value` boxing):
     - `BOOLEAN` (`"t"`/`"f"`), `INT4`, `INT8`, `FLOAT8`, `NUMERIC`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ` (with hoisted `tz`).
   - **`TEXT ->` Scalar** (direct `out->GetData<OutT>()[i] = parsed`, zero `Value` boxing):
     - `BOOLEAN`, `INT4`, `INT8`, `FLOAT8`, `NUMERIC`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ` (with hoisted `tz`).
   - **Cold / Composite Fallback** (`ARRAY`, `STRUCT`, `JSONB`, `UUID`, `BYTEA`, `INTERVAL`, and error paths such as casting to `SQL_NULL` or unsupported pairs): falls back cleanly to per-row `src.GetValue(i).CastTo(target)` + `out->SetValue(i, ...)` with exact NULL preservation and error SQLSTATEs.

**Important `EvalCast` Detail**: If `target.id == TypeId::SQL_NULL` and `src` has any non-NULL row, `Value::CastTo` returns `FEATURE_NOT_SUPPORTED` ("Cannot cast non-null value to untyped NULL"); if all rows are NULL, it returns `NULL`. Our fallback handles `target.id == TypeId::SQL_NULL` naturally so this edge case stays 100% preserved.

---

### 4.4 Pillar 3: Fused Predicate-to-`SelectionVector` & Conjunctive `AND` Short-Circuit (`SelectNode`)

`SelectNode(const BoundExpr& predicate, ExpressionState* state, const DataChunk& chunk, SelectionVector* sel, const ExecContext* ctx)` writes every logical row index `i in [0, chunk.size())` where `predicate` evaluates strictly to non-NULL `TRUE` directly into `sel->indices` (in ascending order) and returns `sel->size()`.

#### 4.4.1 Fused Dispatch Table in `SelectNode`

1. **Validation & empty batch**:
   - Check `sel != nullptr && state != nullptr`, `predicate.return_type.id == BOOLEAN || SQL_NULL`.
   - `sel->clear(); if (chunk.size() == 0) return 0;`
   - If `predicate.return_type.id == TypeId::SQL_NULL`: wait — could an untyped `SQL_NULL` expression be a side-effecting or erroring expression? No, `SQL_NULL` is only `BoundConstantExpr(NULL)`, `BoundParamExpr`, `BoundColumnRefExpr`, `BoundCastExpr(->SQL_NULL)`, etc. Still, `EvaluateNode` already handles `BoundCastExpr(->SQL_NULL)` error checking; only short-circuit directly on `CONSTANT` / `NULL_TEST` / `BINARY` / `BOOL` as specified below!

2. **Fused `BoundBoolExpr` (`BoolOp::AND`)**:
   - `args.empty()` -> fill `sel` with `0..count-1` and return `count`.
   - `args.size() == 1` -> validate non-null `args[0]` and `children[0]`, recurse `return SelectNode(*args[0], state->children[0].get(), chunk, sel, ctx)`.
   - `args.size() >= 2`:
     - Guard with `WorkingChunkClearGuard chunk_guard{state};`.
     - Step 0: validate `args[0]` / `children[0]`, call `auto r0 = SelectNode(*args[0], state->children[0].get(), chunk, sel, ctx);`. If `!r0.ok() || r0.value() == 0`, return immediately!
     - Steps `arg_idx = 1 .. args.size() - 1`:
       - Validate `args[arg_idx]` / `children[arg_idx]`.
       - If `sel->size() == count` (all rows survived so far, e.g., `WHERE true AND x > 5`), avoid slicing `working_chunk`! Evaluate `SelectNode(*args[arg_idx], state->children[arg_idx].get(), chunk, &state->match_sel, ctx)` directly on `chunk`, then `sel->indices.swap(state->match_sel.indices)`!
       - Otherwise (`sel->size() < count`):
         - `state->working_chunk.Reference(chunk);`
         - `state->working_chunk.Slice(*sel, sel->size());`
         - Call `auto rk = SelectNode(*args[arg_idx], state->children[arg_idx].get(), state->working_chunk, &state->match_sel, ctx);`
         - Clear `state->working_chunk.Clear();` before next iteration (and RAII guard guarantees cleanup on error!).
         - If `!rk.ok()` -> return error.
         - If `rk.value() == 0` -> `sel->clear(); return 0;` (immediate short-circuit!).
         - Compose in place:
           ```cpp
           const size_t m = state->match_sel.size();
           for (size_t k = 0; k < m; ++k) {
             sel->indices[k] = sel->indices[state->match_sel.indices[k]];
           }
           sel->indices.resize(m);
           ```
     - Return `sel->size()`.
   - **3VL Soundness Proof**: In top-level `WHERE` / `HAVING` / `JOIN ON` (`Select`), SQL retains row `i` iff `(p_0 AND p_1 AND ... AND p_{k-1}) IS TRUE`. Under SQL 3VL, a conjunction is `TRUE` iff **every** conjunct is `TRUE`. Any row where `p_j` is `FALSE` or `NULL` can NEVER become `TRUE` regardless of `p_{j+1..k-1}`, so dropping both `FALSE` and `NULL` rows immediately after `p_j` preserves exact SQL filtering semantics while strictly strengthening error short-circuiting (`WHERE (a IS NOT NULL AND a <> 0) AND (10 / a > 1)`). Meanwhile, `EvaluateNode(BoundBoolExpr)` (used inside `SELECT`, `NOT(...)`, `OR`, `CASE WHEN`) continues full 3VL evaluation unchanged!

3. **Fused `BoundNullTestExpr` (`IS_NULL` / `IS_NOT_NULL`)**:
   - Guard with `ChildVecReleaseGuard release_guard{&state->child_vecs};`.
   - Evaluate child into `state->child_vecs[0]`.
   - If `arg_vec.vector_type() == VectorType::CONSTANT`:
     - `const bool match = (nt.op == NullTestOp::IS_NULL) ? arg_vec.IsNull(0) : !arg_vec.IsNull(0);`
     - If `!match`, return `0`; else fill `0..count-1` and return `count`.
   - Unpack `arg_vec.ToUnifiedFormat(count, &state->left_fmt)`:
     - If `state->left_fmt.all_valid`:
       - `IS_NULL` -> instant `0` rows!
       - `IS_NOT_NULL` -> fill `0..count-1` and return `count`!
     - Else: loop `i = 0 .. count - 1`, push `i` when `want_null != state->left_fmt.IsValid(state->left_fmt.get_index(i))`.

4. **Fused `BoundBinaryExpr` (`EQ`, `NEQ`, `LT`, `LTE`, `GT`, `GTE`, `IS_DISTINCT_FROM`, `IS_NOT_DISTINCT_FROM`, `LIKE`, `ILIKE`, `REGEX_*`)**:
   - Guard with `ChildVecReleaseGuard release_guard{&state->child_vecs};`.
   - Evaluate `left` and `right` children into `state->child_vecs[0..1]`.
   - **Fused `TEXT` `LIKE`/`ILIKE` & RE2 `REGEX_*`**:
     - `SelectTextLikeBinary` / `SelectTextRegexBinary` reuse `state`'s 1-slot pattern cache, respect NULL-before-compile `2201B` safety, and push matching row indices straight into `sel->indices` with zero boolean `Vector` write!
   - **Fused `CONSTANT + CONSTANT`**:
     - Evaluate once; return `0` or fill `0..count-1`.
   - **Fused `IS [NOT] DISTINCT FROM`** (for core scalar types: `INT4`, `INT8`, `FLOAT8`, `BOOLEAN`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `NUMERIC`, `TEXT`, `BYTEA`, `UUID`, `INTERVAL`):
     - Writes matching row indices directly into `sel->indices` with hoisted type/layout dispatch.
   - **Fused Comparisons (`EQ`, `NEQ`, `LT`, `LTE`, `GT`, `GTE`)** (for `INT4`, `INT8`, `FLOAT8` with PG NaN-aware fast path, `BOOLEAN`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `NUMERIC` via `SelectNumericComparisonBatch`, `TEXT`, `BYTEA`, `UUID`, `INTERVAL`):
     - If either side is `TypeId::SQL_NULL` or `CONSTANT` and NULL -> return `0` immediately!
     - `FLAT+FLAT` (`all_valid`), `FLAT+CONST` (`all_valid`), `CONST+FLAT` (`all_valid`), and general `UnifiedVectorFormat` loops append matching `static_cast<uint32_t>(i)` directly into `sel->indices` (pre-reserved to `count`) with zero boolean `Vector` allocation or second scan!
     - On `NUMERIC`: enforce full `(precision, scale)` equality after `NormalizeNumericSpec` with NULL-before-error preservation per §4.2.2 (Resolution #3).
   - **Unsupported / Cold Binary Boolean Ops** (`JSONB` `@>`/`<@`/`?`/`?|`/`?&`, `ARRAY` `@>`/`<@`/cmp, `STRUCT` cmp): fall through cleanly to general `EvaluateNode` + `select_pred_vec` scan!
     - **IMPORTANT**: Do NOT evaluate `left` and `right` twice on fallthrough! Instead, `TrySelectBinary(...)` checks eligibility **before** (or right after evaluating children and passes them into a tiny fallback helper if needed — even simpler: inspect `bin.left->return_type.id` and `bin.right->return_type.id` BEFORE evaluating children so cold `JSONB`/`ARRAY`/`STRUCT` binary predicates go straight to the general `EvaluateNode` path with zero wasted work!).

5. **General Fallback (`OR`, `NOT`, `CASE`, `COALESCE`, `SCALAR_FUNC`, `SUBQUERY`, `COLUMN_REF`, `CONSTANT`, `PARAM`, `CAST`, cold `BINARY`)**:
   - Identical to Phase 5.2a: lazily allocate `state->select_pred_vec`, guard with `PredReleaseGuard`, evaluate via `EvaluateNode`, and extract `sel` via `UnifiedVectorFormat`.

---

## 5. Correctness, Safety & Performance Verification Plan

1. **Unit Tests (`tests/unit/phase5_2b_vector_kernels_test.cpp`)**:
   - **Templated Vector Kernels**: Exhaustive parity tests comparing hoisted `FLAT+FLAT`, `FLAT+CONST`, `CONST+FLAT`, `DICTIONARY` (sliced), and nullable batches against scalar reference behavior across:
     - `INT4`/`INT8` `+`, `-`, `*`, `/`, `%` (including `INT32_MIN / -1` -> `22003`, `INT32_MIN % -1 == 0`, `INT64_MIN / -1` -> `22003`, `INT64_MIN % -1 == 0`, `NULL / 0 -> NULL`, `INT_MAX + NULL -> NULL`, constant RHS `DIV`/`MOD` fast path + `0` + `-1`).
     - `FLOAT8` `+`, `-`, `*`, `/` (finite-to-Inf `22003`, `Inf + 1.0 = Inf`, `NaN + 1.0 = NaN`, `1.0 / -0.0` -> `22012`, `0.0 / 0.0` -> `22012`) and PG comparisons (`-0.0 == +0.0`, `NaN == NaN`, `NaN > +Inf`, mixed batches with & without `NaN`).
     - `NUMERIC` batch arithmetic & comparisons (including `256`-bit product rounding, precision overflow `22003`, div-by-zero `22012`, scale mismatch `INTERNAL_ERROR`).
     - `DATE +/- INT4`, `DATE - DATE`, `TIMESTAMP`/`TIMESTAMPTZ`/`BOOLEAN`/`TEXT`/`BYTEA`/`UUID`/`INTERVAL` comparisons, `TEXT`/`BYTEA` `CONCAT`, `IS [NOT] DISTINCT FROM`, and `UnaryOp::PLUS`/`MINUS` (including `INT_MIN` overflow and zero-copy `PLUS` non-pinning!).
     - Oversized batches (`> 1024` rows, e.g., `1500` rows) to verify `UnifiedVectorFormat::owned_sel` works cleanly across every kernel.
   - **Vectorized Unboxed `CAST`**:
     - Exhaustive parity against `Value::CastTo` across all hot scalar cast pairs (both `FLAT` all-valid, `DICTIONARY`, nullable, and `CONSTANT`), including boundary overflow (`INT8 -> INT4`, `FLOAT8 -> INT4`/`INT8` at `±2^63`, `NaN`/`Inf`), `NUMERIC` rescaling/rounding, `DATE <-> TIMESTAMP <-> TIMESTAMPTZ` across non-UTC timezones, `TEXT ->` malformed errors (`22P02`, `22007`, `22003`), `-> TEXT` formatting, and cold `ARRAY`/`STRUCT`/`JSONB` fallback.
   - **Fused `SelectNode`**:
     - Verifies exact selection parity across all fused predicate kinds (`BINARY` comparisons, `IS [NOT] DISTINCT FROM`, `IS [NOT] NULL`, `LIKE`/`ILIKE`, RE2 `~`/`!~`/`~*`/`!~*`, nested `AND` chains, `AND` short-circuiting `(x IS NOT NULL AND x <> 0) AND (10 / x > 1)`, all-true `CONSTANT` fast path, all-false short-circuit, `NULL ~ '['` safety, and **zero** upstream `VectorBuffer` pinning `HasSharedBuffer() == false` on every fused path!).
2. **Integration & E2E Tests (`tests/integration/phase5_2b_integration_test.cpp`, `tests/e2e/test_phase5_2b_vector_kernels.py`)**:
   - Multi-batch (`> 2500` rows) SQL queries exercising chained `WHERE` `AND` predicates, computed arithmetic projections, heavy `CAST` pipelines (`INT4`/`INT8`/`FLOAT8`/`NUMERIC`/`DATE`/`TIMESTAMP`/`TIMESTAMPTZ`/`TEXT`), `FLOAT8` `NaN`/`Inf` filters, `IS [NOT] DISTINCT FROM`, `LIKE`/RE2 filters, parallel (`DOP=4`) vs sequential (`DOP=0`) parity, streaming portals (`cur.stream()`), and zero `MemoryManager` leaks.
3. **Roadmap Ledger Update**:
   - Mark **5.2b** `[x] Done` in `docs/superpowers/specs/2026-12-05-executor-v2-roadmap-and-refactoring.md` and check off the Phase 5.2b Master Capability Checklist items.

---

## 6. Left to the Builder

- Exact internal helper function names and template parameter organization inside `src/execution/expr/vector_kernels.hpp` and `src/execution/expr/vector_cast.cpp`.
- Exact block size or compiler hints (if any) beyond clean `__restrict` raw-pointer loops, provided `-Wall -Wextra -Wpedantic` produces **0 warnings**.
- Exact decomposition of `scalar_cast` helpers inside `src/common/value.cpp` so `Value::CastTo`/`ParseFromText`/`ToPgText` and `vector_cast.cpp` share a single implementation without duplicate parsing/rounding code.
