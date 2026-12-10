# RockSQL Vectorized NUMERIC Kernels, Two's-Complement SUM/AVG Aggregates, & ExpressionExecutor DAG CSE Design (Iteration E / 1A)

**Date:** 2026-12-11
**Status:** Draft (Builder-Checked — Pending User Approval)
**Scope:**
- **E1 (Vectorized `NUMERIC` Arithmetic & Zero-Copy Widening Cast):** `src/execution/expr/numeric_ops.cpp`, `src/execution/expr/vector_cast.cpp`, `src/runtime/vector.{hpp,cpp}`
- **E2 (Branchless Two's-Complement `SUM`/`AVG` `NUMERIC` Aggregates):** `src/execution/functions/aggregate_kernels.cpp`
- **E3 (`ExpressionExecutor` Multi-Output DAG CSE & Operator Wiring):** `src/execution/expression_executor.{hpp,cpp}`, `src/execution/operators/{hash_agg_distinct_operators.hpp,hash_agg_sink.cpp,stream_agg_distinct_operators.hpp,stream_agg.cpp}`
- **Tests & Docs:** `tests/unit/{vector_kernels_test,expression_executor_test,agg_radix_sort_test}.cpp`, `docs/execution-engine.md`

---

## 1. Intent & Why

Profiling the OLAP columnar suite after Iteration C (`opt-olap-q18-hashagg` baseline) revealed that `olap/tpch_q01/columnar` takes **`7.42 ms`** to aggregate 120k rows into just 3 groups (7.3× slower than `tpch_q06/columnar` at `1.01 ms`), with **`69%+` of total CPU** concentrated in four compounding architectural bottlenecks inside `NUMERIC` execution:

1. **`EvalNumericBinaryBatch` per-row ABI & dispatch overhead (`43.8%` of Q01 CPU):**
   - Although `EvalNumericBinaryBatch` (`src/execution/expr/numeric_ops.cpp:543-739`) already separates `FLAT+FLAT`, `FLAT+CONST`, `CONST+FLAT`, and `DICTIONARY` layouts, every loop invokes `EvalNumericArithRow(op, lhs_type, rhs_type, out_type, l, r, &dst[i])` per row:
     - Passes three `LogicalType` structs by value **twice** per row (`EvalNumericArithRow` → `EvalNumericAddSub`/`EvalNumericMul`). Because `LogicalType` holds a 24-byte non-trivial `std::shared_ptr<const ExtraTypeInfo>` (`src/common/type.hpp:162-171`), each row executes 6 stack-indirect `shared_ptr` copies/destructor checks and blocks inlining (`EvalNumericArithRow` alone is **19.5% CPU**).
     - Returns `Status` (containing `std::string`) by value per row, preventing branchless `uint8_t overflow |= ...` loops.
     - Re-executes two out-of-line `LogicalType::operator==` checks per row inside `EvalNumericAddSub` (`7.4%` CPU!) even though `EvalNumericBinaryBatch` already validated scale equality once per batch.
     - Uses sign-magnitude splitting + 3-way branching + per-row `Pow10` in `ADD`/`SUB` (`8.3%`), and unconditionally computes 4-multiply 256-bit `MulU128ToU256` in `MUL` (`6.0%`) even when `total_scale <= out_scale` and `p1 + p2 <= out_p <= 38` fits natively in exact 128-bit multiplication.
2. **Redundant per-row work on same-scale widening `NUMERIC` casts (`3.2%` of Q01 CPU):**
   - `1 - l_discount` and `1 + l_tax` coerce `NUMERIC(4, 2)` to `NUMERIC(12, 2)` (`CommonSuperType(INT4, NUMERIC(4,2))`). Even though `scale` is unchanged (`diff == 0`) and precision strictly widens (`12 >= 4`) — leaving the underlying `Int128` payload bit-identical — `EvalNumericScaleUpCast<Int128>` (`src/execution/expr/vector_cast.cpp:69-143`) allocates a fresh output buffer, splits sign, multiplies by `factor = 1`, checks overflow, rejoins sign, and copies every row.
3. **Sign-magnitude 256-bit `SUM`/`AVG(NUMERIC)` aggregate accumulation (`14.7%` of Q01 CPU):**
   - `UpdateSumBatch` (`8.9%`) and `UpdateAvgBatch` (`5.8%`) in `src/execution/functions/aggregate_kernels.cpp` still store sign-magnitude state (`num_neg`, `num_mag`), run branchy `SplitSignedNumeric` + `AccumulateSigned256` + per-row `Status` returns, and fail to hoist `group_states == nullptr`, `row_indices == nullptr`, `all_valid`, and `FLAT` layouts (unlike sibling `INT4`/`INT8`/`FLOAT8` loops in the same file).
4. **No Common Subexpression Elimination (CSE) across expressions (doubles Q01 `NUMERIC` arithmetic volume):**
   - `HashAggSink` (`src/execution/operators/hash_agg_sink.cpp:75-102, 316-418`) and `PhysicalStreamAgg` (`src/execution/operators/stream_agg.cpp:685-730`) create an independent `ExpressionExecutor` per aggregate. In TPC-H Q01, `SUM(l_extendedprice * (1 - l_discount))` and `SUM(l_extendedprice * (1 - l_discount) * (1 + l_tax))` evaluate `CAST(l_discount AS NUMERIC(12,2))`, `1 - l_discount`, and `l_extendedprice * (1 - l_discount)` **twice** from scratch on every row.

All four issues affect every analytical query performing `NUMERIC` math or sharing subexpressions across projections and aggregates (TPC-H Q01, Q03, Q05, Q06, Q10, Q17, Q18).

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **E1:** Eliminate per-row `LogicalType` copies, `LogicalType::operator==`, `Status` returns, and `BinaryOp` switches in `EvalNumericBinaryBatch`; implement branchless two's-complement `ADD`/`SUB` and 3-tier exact-128-bit `MUL` fast paths; implement zero-copy aliasing for same-scale widening `NUMERIC` casts (`Vector::ReferenceReinterpretingNumericPrecision`) and a `diff == 0` narrowing specialization in `EvalNumericScaleUpCast`.
- **E2:** Convert `SumState` (`NUMERIC`) to signed two's-complement `Int128` and `AvgState` (`NUMERIC`) to branchless signed two's-complement 256-bit `(Int128 num_sum_hi, UInt128 num_sum_lo)`; hoist `group_states`/`row_indices`/`all_valid`/`FLAT` loops in `UpdateSumBatch` and `UpdateAvgBatch` (and update `CombineSum*`/`CombineAvg*`/`Finalize*`/`Serialize*`/`Deserialize*`).
- **E3:** Add general, epoch-based DAG CSE directly inside `ExpressionExecutor` (`BeginBatch()` scope + size-ordered nested-safe DAG build + lazy `CseSlot` evaluation with exact `borrowed_from_input` ref-release), and wire `HashAggSink` and `PhysicalStreamAgg` to share one `ExpressionExecutor` across all unfiltered aggregate argument expressions (while `PhysicalProjection` benefits automatically via `ExpressionExecutor::Evaluate`).
- **Semantics & Parity:** Preserve 100% PostgreSQL `NUMERIC` exactness (`22003` overflow at `|v| >= 10^p`, `22012` div/mod by zero, half-away-from-zero scale-down rounding, `-0` canonicalization, NULL-before-error on mismatched/invalid specs or overflow/div0, `FILTER (WHERE ...)` row exclusion safety, volatile/subquery/short-circuit non-hoisting).

### Non-Goals / Anti-Goals
- **No dual physical `NUMERIC` storage (`INT64_DECIMAL` vs `INT128_DECIMAL`):** `NUMERIC` remains uniformly 16-byte `Int128` across `Vector`, PAX columnar storage, `RowLayout`, and wire serialization.
- **No optimizer-level logical CSE rewrite or `SUM`+`AVG` state fusion:** Keeping CSE inside `ExpressionExecutor` preserves plan shapes, avoids planner/projection-pruning churn, and works uniformly for `PhysicalProjection`, `HashAggSink`, `PhysicalStreamAgg`, and intra-expression duplicates (`(a+b)*(a+b)`).
- **No `MemoryPool` / `RuntimeFilter` / `HashAgg` grouping changes in this iteration:** Those belong cleanly to Iteration F / 2A.

---

## 3. Architecture & Detailed Design

### E1. Hoisted Columnar `NUMERIC` Arithmetic & Zero-Copy Widening Cast

#### 3.1 Compact Error Code & Batch-Hoisted Arithmetic Dispatch (`src/execution/expr/numeric_ops.cpp`)

Replace per-row `Status EvalNumericArithRow(BinaryOp, LogicalType, LogicalType, LogicalType, ...)` with a batch-hoisted templated layout runner `EvalNumericArithLayoutLoop`:

```cpp
enum class NumericArithErr : uint8_t {
  OK = 0,
  OVERFLOW = 1,
  DIV_BY_ZERO = 2,
};
```

1. **Upfront spec validation & hoisted batch parameters (computed ONCE per chunk, zero `LogicalType` passed into row loops):**
   - Normalize `lhs_type`, `rhs_type`, `out_type` (`NUMERIC(0, 0) -> NUMERIC(18, 6)`).
   - Validate `LogicalType::IsValidNumericSpec` on normalized `lhs_type`, `rhs_type`, `out_type` once per batch (preserving NULL-before-error on nullable batches, identical to the scale-mismatch guard) so `kPow10` (`[0..38]`) and `Pow10(out_p - 1)` in `DIV` can never index out of bounds even on malformed synthetic inputs.
   - Hoist scalar parameters:
     - `const uint8_t lhs_p = lhs_type.precision, lhs_s = lhs_type.scale;`
     - `const uint8_t rhs_p = rhs_type.precision, rhs_s = rhs_type.scale;`
     - `const uint8_t out_p = out_type.precision, out_s = out_type.scale;`
     - `const UInt128 out_limit = Pow10(out_p);`
     - `const UInt128 out_max_abs = out_limit - UInt128{1};`
     - `const UInt128 out_two_max_abs = out_max_abs + out_max_abs;`

2. **Branchless two's-complement `ADD` and `SUB`:**
   - Because `1 <= out_p <= 38`, `out_max_abs <= 10^38 - 1 < 2^127`, and `(2^127 - 1) + out_max_abs ≈ 2.7014e38 < 2^128` never wraps modulo `2^128` for any `Int128` value (`MIN_INT128` through `MAX_INT128`):
     ```cpp
     inline bool CheckedAddNumeric128(Int128 a, Int128 b, UInt128 max_abs,
                                      UInt128 two_max_abs,
                                      Int128* out) noexcept {
       Int128 res = 0;
       const bool signed_ovf = __builtin_add_overflow(a, b, &res);
       const bool range_ovf =
           (static_cast<UInt128>(res) + max_abs) > two_max_abs;
       *out = res;
       return !(signed_ovf || range_ovf);
     }
     ```
   - `CheckedSubNumeric128` is identical using `__builtin_sub_overflow(a, b, &res)`.
   - On `all_valid` fast paths (`FLAT+FLAT`, `FLAT+CONST`, `CONST+FLAT`, `DICTIONARY`), the tight loop accumulates `uint8_t overflow |= static_cast<uint8_t>(!CheckedAddNumeric128(...));` and checks `if (overflow != 0)` **once after the loop** (returning `SqlState::NUMERIC_OUT_OF_RANGE`, `"numeric field overflow"`).
   - On nullable rows, skips `!left_fmt->IsValid(li) || !right_fmt->IsValid(ri)` first (`out_val.SetInvalid(i)`) before evaluating `CheckedAddNumeric128` (strict NULL-before-error).

3. **Three-tier hoisted `MUL` (`total_scale = lhs_s + rhs_s`):**
   - **Tier 1 (`total_scale <= out_s && lhs_p + rhs_p <= out_p` — covers TPC-H Q01/Q03/Q05/Q06/Q10):**
     - Precompute `lhs_max = Pow10(lhs_p) - 1`, `lhs_two_max = 2 * lhs_max`, `rhs_max = Pow10(rhs_p) - 1`, `rhs_two_max = 2 * rhs_max`.
     - Inside the tight `all_valid` loop:
       ```cpp
       const bool inputs_ok =
           ((static_cast<UInt128>(lv) + lhs_max) <= lhs_two_max) &
           ((static_cast<UInt128>(rv) + rhs_max) <= rhs_two_max);
       dst[i] = static_cast<Int128>(static_cast<UInt128>(lv) *
                                    static_cast<UInt128>(rv));
       fallback_needed |= static_cast<uint8_t>(!inputs_ok);
       ```
     - **Soundness proof:** When `inputs_ok` holds, `|lv| < 10^lhs_p` and `|rv| < 10^rhs_p`, so `|lv * rv| < 10^(lhs_p + rhs_p) <= 10^out_p <= 10^38 < 2^127`: unsigned 128-bit product cast to `Int128` is exact (zero UB, zero overflow, zero sign split, zero 256-bit multiply). If a synthetic test supplies an out-of-range raw `Int128`, `fallback_needed != 0` triggers the exact scalar `EvalNumericMulExact` re-pass over the batch so `x * 0 == 0` or `22003` overflow behaves bit-identically.
     - **Nullable Tier 1:** Always checks `!left_fmt->IsValid(li) || !right_fmt->IsValid(ri)` **before** evaluating `inputs_ok` (and skips invalid pairs in any fallback re-pass too), so garbage payloads in NULL slots never raise errors or trigger redundant fallback passes.
   - **Tier 2 (`total_scale <= out_s && lhs_p + rhs_p > out_p`):**
     - If `lhs_p <= 18 && rhs_p <= 18`: `|lv * rv| < 10^36 < 2^127` whenever `inputs_ok` holds; execute exact 128-bit multiply + `(UInt128(prod) + out_max_abs) > out_two_max_abs` (fallback to exact 256-bit if `!inputs_ok`).
     - Otherwise: hoisted `MulU128ToU256` checking `prod.hi != 0 || prod.lo >= out_limit` (zero `LogicalType` copies, zero `Pow10` lookup per row).
   - **Tier 3 (`total_scale > out_s`):**
     - Hoist `excess = total_scale - out_s` and `out_limit = Pow10(out_p)` outside the row loop.
     - For normal `excess <= 38` (all bound plans satisfy `out_s = min(38, s1 + s2)` so `excess <= 38`), hoist `divisor = Pow10(excess)` and run exact `MulU128ToU256` + `DivU256ByU128` + half-away-from-zero rounding (`2 * rem >= divisor`).
     - For defensive synthetic `excess > 38` (e.g., `NUMERIC(38, 38) * NUMERIC(38, 38) -> NUMERIC(38, 0)` where `excess = 76`), perform a two-step exact reduction by `Pow10(38)` then `Pow10(excess - 38)` preserving exact half-away-from-zero rounding with sticky remainder (`(2 * rem2 > d2) || (2 * rem2 == d2 && (rem1 != 0 || exact_half))` -> i.e. `rem2 * 2 + (rem1 != 0 ? 1 : 0) >= d2`? Exact condition: `q1 = prod / 10^38, r1 = prod % 10^38`; `q2 = q1 / d2, r2 = q1 % d2`; exact remainder is `r2 * 10^38 + r1`, so round up iff `2 * r2 > d2 || (2 * r2 == d2 && r1 >= 0)` -> simply `2 * r2 >= d2` when `d2` is even! Wait: `d2 = 10^(excess - 38)` is ALWAYS even for `excess > 38`, so `2 * r2 == d2` is exact `0.5`, and `r1 > 0` makes it `> 0.5`; both round half-away-from-zero to `+1`, so `2 * r2 >= d2` is **still exact** even when `r1 > 0`! Check: if `2 * r2 < d2`, max `2 * r2 <= d2 - 2`, so `2 * (r2 * 10^38 + r1) <= (d2 - 2) * 10^38 + 2 * (10^38 - 1) = d2 * 10^38 - 2 < d2 * 10^38`! Verified mathematically!).

4. **Hoisted `DIV` and `MOD`:**
   - Validate `out_s + rhs_s >= lhs_s` once per batch (preserving NULL-before-error on nullable batches).
   - Hoist `shift = out_s + rhs_s - lhs_s`, `out_limit = Pow10(out_p)`, `pre_mul_limit = Pow10(out_p - 1)` outside the row loop; pass raw scalars (zero `LogicalType` copies, zero `operator==`, return `NumericArithErr`).
   - `EvalNumericBinaryOp` (cold scalar entry point) calls the same compact scalar helpers after normalizing & validating types once.

#### 3.2 Zero-Copy Same-Scale Widening `NUMERIC` Cast (`src/runtime/vector.{hpp,cpp}`, `src/execution/expr/vector_cast.cpp`)

1. Add a narrow, asserted helper on `Vector`:
   ```cpp
   // Zero-copy aliases `other`'s underlying `Int128` `VectorBuffer` and
   // selection vector while stamping a wider same-scale `NUMERIC` `LogicalType`
   // (`target_type` must be a valid normalized `NUMERIC(p, s)` with
   // `target_type.scale == src_norm.scale` and
   // `target_type.precision >= src_norm.precision`, where `NUMERIC(0, 0)` on
   // `other` normalizes to `NUMERIC(18, 6)`).
   // Safe across every `Vector` consumer: `Vector::buffer_` is private, only
   // `Vector::Reset()` and `Vector::SetConstant()` inspect `buffer_->type`
   // (both detach when `buffer_->type != type_`), and all readers (`GetValue`,
   // `ToUnifiedFormat`, `CopySlotFrom`, `DetachForWrite`, `Flatten`,
   // `RowLayout`, `TupleDataCollection`) consult `vec.type_`.
   void ReferenceReinterpretingNumericPrecision(const Vector& other,
                                                LogicalType target_type);
   ```
2. In `EvalCastVectorized` (`src/execution/expr/vector_cast.cpp`):
   - Normalize `target = NormalizeNumericCastType(target)` and `src_type = NormalizeNumericCastType(src.type())`.
   - Handle `count == 0`, `SQL_NULL`, and `CONSTANT` inputs **before** allocating `*out = Vector(target, count)`.
   - Place both zero-copy paths **before** `*out = Vector(target, count)` and **before** `src.ToUnifiedFormat(count, fmt)`:
     1. Exact identity (`src_type == target && src.type() == target`): `out->Reference(src); return Status::Ok();`
     2. Same-scale widening `NUMERIC` (`src_type.id == TypeId::NUMERIC && target.id == TypeId::NUMERIC && LogicalType::IsValidNumericSpec(src_type.precision, src_type.scale) && LogicalType::IsValidNumericSpec(target.precision, target.scale) && target.scale == src_type.scale && target.precision >= src_type.precision`): `out->ReferenceReinterpretingNumericPrecision(src, target); return Status::Ok();` (covers both `NUMERIC(4,2) -> NUMERIC(12,2)` and `NUMERIC(0,0) -> NUMERIC(18,6)` / `NUMERIC(24,6)` with **zero allocation, zero layout unification, and zero row copies**!).
   - Only allocate `if (out->type() != target) { *out = Vector(target, count); }` and call `src.ToUnifiedFormat(count, fmt)` for non-zero-copy casts.
3. In `EvalNumericScaleUpCast<SrcT>` (`src/execution/expr/vector_cast.cpp:69-143`):
   - Specialize `diff == 0` (same-scale narrowing `NUMERIC(p1, s) -> NUMERIC(p2, s)` where `p2 < p1`, or `INT4/INT8 -> NUMERIC(p, 0)`): skip `factor = 1` multiplication and `max_before_mul` check; use two's-complement range check `(static_cast<UInt128>(v) + max_abs) > two_max_abs` directly.

---

### E2. Branchless Two's-Complement `SUM` & `AVG` `NUMERIC` Aggregate Kernels (`src/execution/functions/aggregate_kernels.cpp`)

1. **`SumState` two's-complement representation:**
   - Replace `bool num_neg` + `UInt128 num_mag` with a single `Int128 num_sum = 0;` (retaining `alignof(SumState) == 16`, honored by `HashAggState`, `AggStateArena`, `PhysicalStreamAgg`, `Window`, and `AlignedScratchBuf`).
   - `AddNumeric128ToSumState(Int128 v, SumState* st)` (inline `bool`, zero `Status` allocation):
     ```cpp
     inline bool AddNumeric128ToSumState(Int128 v, SumState* st) noexcept {
       if (!st->has_value) {
         st->num_sum = v;
         st->has_value = true;
         return true;
       }
       return CheckedAddNumeric128(st->num_sum, v, kNumericMaxAbs,
                                   kNumericTwoMaxAbs, &st->num_sum);
     }
     ```
     (Where `kNumericMaxAbs = kPow10[38] - 1` and `kNumericTwoMaxAbs = 2 * kNumericMaxAbs`.)
   - `FinalizeSumState` preserves `const LogicalType out_type = NormalizeNumericSpec(spec.return_type);` before returning `Value::MakeNumeric(st->num_sum, out_type.precision, out_type.scale)`.
   - `SerializeSumState` / `DeserializeSumState` serialize `has_value` + `int_sum` + `float_sum` + `num_sum` + `iv_sum` (spill files are strictly ephemeral per-query).
   - `UpdateSumBatch` (`TypeId::NUMERIC` arm):
     - **Ungrouped (`group_states == nullptr`, `single_state`):**
       - Hoist `Int128 acc = st->num_sum; bool has_val = st->has_value;` into local registers.
       - On the tight `FLAT && row_indices == nullptr && all_valid` fast path (`count > 0`): seed `size_t start = 0; if (!has_val) { acc = data[0]; has_val = true; start = 1; }` (preserving exact first-row parity with `AddNumericToSumState`), then run a branchless loop from `start` to `count` accumulating `uint8_t overflow |= static_cast<uint8_t>(!CheckedAddNumeric128(acc, data[i], kNumericMaxAbs, kNumericTwoMaxAbs, &acc));`. Write back `st->num_sum = acc; st->has_value = has_val;` **only when `overflow == 0`**, otherwise return `SqlState::NUMERIC_OUT_OF_RANGE`.
       - On the general ungrouped path (`sel[r]` / nullable): skip invalid rows, seed `!has_val`, accumulate with `CheckedAddNumeric128`, write back on success.
     - **Grouped (`group_states != nullptr`):**
       - Separate tight `FLAT && row_indices == nullptr && all_valid` loop vs general `sel[r]` / nullable loop, accumulating `uint8_t overflow |= static_cast<uint8_t>(!AddNumeric128ToSumState(data[i], st));` and returning `SqlState::NUMERIC_OUT_OF_RANGE` once after the loop on overflow.
   - `CombineSumState` and `CombineSumBatch` (`TypeId::NUMERIC` arm): use `AddNumeric128ToSumState(src->num_sum, dst)` directly (zero sign split / 256-bit math).

2. **`AvgState` branchless 256-bit two's-complement representation:**
   - Replace `bool num_neg` + `UInt128 num_mag_hi` + `UInt128 num_mag_lo` with `Int128 num_sum_hi = 0;` + `UInt128 num_sum_lo = 0;` (retaining `alignof(AvgState) == 16`). Note `AvgState::has_value` remains strictly for `FLOAT8`; `NUMERIC` keys off `count == 0`.
   - Branchless 256-bit accumulation helper (zero UB, zero branches; max `|sum| <= INT64_MAX * (10^38 - 1) < 2^190 << 2^255`, so `-2^255` is unreachable):
     ```cpp
     inline void AccumulateSigned256TwosComp(Int128 v, Int128* sum_hi,
                                             UInt128* sum_lo) noexcept {
       const UInt128 v_lo = static_cast<UInt128>(v);
       const UInt128 v_hi = (v < 0) ? ~UInt128{0} : UInt128{0};
       const UInt128 new_lo = *sum_lo + v_lo;
       const UInt128 carry = static_cast<UInt128>(new_lo < *sum_lo);
       *sum_lo = new_lo;
       *sum_hi = static_cast<Int128>(static_cast<UInt128>(*sum_hi) + v_hi + carry);
     }
     ```
   - Branchless 256-bit combine helper (`dst += src`):
     ```cpp
     inline void CombineSigned256TwosComp(Int128 src_hi, UInt128 src_lo,
                                          Int128* dst_hi,
                                          UInt128* dst_lo) noexcept {
       const UInt128 new_lo = *dst_lo + src_lo;
       const UInt128 carry = static_cast<UInt128>(new_lo < *dst_lo);
       *dst_lo = new_lo;
       *dst_hi = static_cast<Int128>(
           static_cast<UInt128>(*dst_hi) + static_cast<UInt128>(src_hi) + carry);
     }
     ```
   - `FinalizeNumericAvg`: convert `(acc.num_sum_hi, acc.num_sum_lo)` to `(bool neg, UInt128 mag_hi, UInt128 mag_lo)` **once** via 256-bit two's-complement negation (`if (neg) { mag_lo = ~mag_lo + 1; mag_hi = ~mag_hi + (mag_lo == 0); }`), then run the exact existing 256-bit division, half-away-from-zero rounding, and `JoinSignedNumeric` (`-0 -> 0`).
   - `SerializeAvgState` / `DeserializeAvgState`: serialize `count`, `flags` (`has_value`), `int128_sum`, `float_sum`, `num_sum_hi`, `num_sum_lo`, `iv_sum`.
   - `UpdateAvgBatch` (`TypeId::NUMERIC` arm):
     - **Ungrouped (`single_state`)**: hoist `(sum_hi, sum_lo)` into local registers, count `valid_count` locally, check `CheckedAddCount64(&st->count, valid_count)` **before** committing `st->num_sum_hi` / `st->num_sum_lo` (matching `avg_int_kernel`), splitting `FLAT && row_indices == nullptr && all_valid` from general `sel[r]` / nullable loops.
     - **Grouped (`group_states != nullptr`)**: split `FLAT && row_indices == nullptr && all_valid` from general `sel[r]` / nullable loops; use `AccumulateSigned256TwosComp` and `uint8_t count_ovf |= static_cast<uint8_t>(__builtin_add_overflow(st->count, int64_t{1}, &st->count));` checked once after the loop.
   - `CombineAvgBatch` (`TypeId::NUMERIC` arm): call `CombineSigned256TwosComp` directly.

---

### E3. `ExpressionExecutor` Multi-Output DAG CSE & Operator Wiring

#### 3.1 Architecture (`src/execution/expression_executor.{hpp,cpp}`)

`ExpressionExecutor` already manages `expressions_[0..N-1]` and `states_[0..N-1]`. We extend it with **lazy, epoch-scoped DAG CSE** requiring zero optimizer/planner IR changes and zero extra header dependencies (preserving `scripts/check_layer_deps.py` Rule 2v: `execution/` has zero `optimizer/` includes):

1. **Public API & Lifecycle Invariants (`src/execution/expression_executor.hpp`):**
   ```cpp
   // RAII scope sharing one CSE evaluation epoch across multiple
   // `EvaluateExpression()` calls over the SAME input `DataChunk`.
   // Lifetime invariant: callers MUST NOT move, destroy, `ClearExpressions()`,
   // `AddExpression()`, or nest another `BeginBatch()` on the owning
   // `ExpressionExecutor` while a `BatchScope` is active.
   class BatchScope {
    public:
     BatchScope() = default;
     ~BatchScope() noexcept;
     BatchScope(const BatchScope&) = delete;
     BatchScope& operator=(const BatchScope&) = delete;
     BatchScope(BatchScope&& other) noexcept;
     BatchScope& operator=(BatchScope&& other) noexcept;

    private:
     friend class ExpressionExecutor;
     explicit BatchScope(ExpressionExecutor* owner) noexcept;
     ExpressionExecutor* owner_ = nullptr;
   };

   [[nodiscard]] BatchScope BeginBatch() noexcept;
   ```
   - `BatchScope::operator=(BatchScope&& other)` closes `this->owner_` first if `this != &other && owner_ != nullptr` before transferring `other.owner_`.
   - `ExpressionExecutor` move constructor, move assignment, destructor, `ClearExpressions()`, and `AddExpression()` explicitly `assert(!in_batch_scope_)` (and `!other.in_batch_scope_`). `ClearExpressions()` resets `cse_slots_`, `cse_dirty_`, `has_pruned_state_`, `eval_epoch_`, and `batch_chunk_`.
   - `BeginBatch()` asserts `!in_batch_scope_` (and returns an inert empty `BatchScope{}` in non-debug builds if re-entered).
   - `Evaluate()`, `EvaluateExpression()`, and `Select()` open a local `BatchScope` **only when `!in_batch_scope_`** so external `BatchScope` holders (such as `HashAggSink` and `PhysicalStreamAgg`) share a single epoch across all calls without accidental epoch bumps or premature scope teardown.

2. **Size-Ordered, Nested-Safe CSE DAG Construction (lazy on first evaluation when `cse_dirty_ == true`):**
   - **Incremental rebuild safety:** If `AddExpression()` is called after a previous CSE build pruned duplicate child subtrees (`has_pruned_state_ == true`), `RebuildCse()` first clears `cse_slots_` and re-initializes `states_[i] = InitExpressionState(*expressions_[i])` before collecting the new DAG.
   - **Strict Eligibility & Safety Rules (`IsCseCandidateNode` + `IsCsePureSubtree`, local to `expression_executor.cpp`):**
     - **Candidate non-leaf kinds:** `UNARY`, `BINARY`, `NULL_TEST`, `CAST`, `SCALAR_FUNC` (bare leaves `COLUMN_REF`, `CONSTANT`, `PARAM`, `OUTER_COLUMN_REF` are O(1) zero-copy and never put in CSE slots).
     - **Hard descent barriers (NEVER descend into or deduplicate across):**
       - `CASE`, `COALESCE`, `BOOL` (`AND`/`OR`/`NOT`): their children may evaluate on a sliced `working_chunk` (different cardinality/rows from root `chunk`) or be short-circuited to prevent faulting (`CASE WHEN x <> 0 THEN 1/x END`). As belt-and-suspenders, `EvalBool` (`args.size() > 1`), `EvalCase`, `EvalCoalesce`, and fused `SelectNode(AND)` also pass `cse = nullptr` recursively.
       - `SUBQUERY`: may invoke subplan execution / correlated state.
       - Any subtree containing a `PhysicalScalarFuncExpr` with `func == nullptr || func->volatility == FunctionVolatility::VOLATILE` (`random()`, `nextval()`, `clock_timestamp()`, `gen_random_uuid()`), or containing a `SUBQUERY`, or containing a malformed null child pointer.
     - **Structural equality:** Uses existing `PhysicalExprEquals(*a, *b)` (`src/planner/physical_expr.hpp:632`).
   - **Decreasing-Subtree-Size Algorithm (handles BOTH maximal CSE and nested CSEs):**
     1. Walk all eligible unconditional pure nodes across `states_[0..N-1]`, computing each node's `subtree_size` and assigning each node a flat pre-order DFS span `[enter, exit)` plus an `active = true` flag.
     2. Group eligible nodes by structural equivalence (`PhysicalExprEquals`) into equivalence classes, and sort classes by **strictly decreasing `subtree_size`** (so every ancestor class is decided strictly before all strict descendant classes).
     3. For each equivalence class:
        - Gather occurrences still marked `active == true`. If fewer than `2` active occurrences remain, skip.
        - Allocate a new `CseSlot` (`slot_id`) with `expr = occ[0].expr` and `value = Vector(occ[0].expr->return_type, 0)`.
        - **Move** `occ[0]`'s existing `ExpressionState` children/scratch into `slot.state` (keeping `occ[0]`'s descendant nodes **`active == true`** so nested CSEs inside the canonical copy — e.g. `Expr0 = a + b`, `Expr1 = (a + b) * 2`, `Expr2 = (a + b) * 2 + 1`, or `(a + b) * (a + b)` — are still discovered and deduplicated!).
        - Replace `occ[0]`'s slot in its parent with a lightweight CSE reference state (`cse_slot_id = slot_id`, empty children).
        - For occurrences `1 .. K-1`: mark each occurrence and all of its descendants (`[enter, exit)`) **`active = false`**, prune their duplicate child `ExpressionState`s, and set `cse_slot_id = slot_id`.
     4. Set `has_pruned_state_ = !cse_slots_.empty(); cse_dirty_ = false;`.
     5. When no subexpression repeats (`cse_slots_.empty()`), `cse_slot_id == -1` everywhere → **zero runtime overhead** on non-CSE queries.

3. **Runtime Evaluation & Exact Buffer-Lifetime Safety:**
   - Inside `EvaluateNode`:
     ```cpp
     if (state->cse_slot_id >= 0 && cse != nullptr) {
       CseSlot& slot = cse->slots[static_cast<size_t>(state->cse_slot_id)];
       if (slot.eval_epoch != cse->current_epoch) {
         // Restore `slot.value` type if a prior chunk left it `SQL_NULL`
         // (without discarding normalized `NUMERIC(18, 6)` buffers).
         if (slot.value.type().id == TypeId::SQL_NULL &&
             slot.expr->return_type.id != TypeId::SQL_NULL) {
           slot.value = Vector(slot.expr->return_type, 0u);
         }
         if (Status st = EvaluateNode(*slot.expr, slot.state.get(), chunk,
                                      &slot.value, ctx, cse);
             !st.ok()) {
           return st;
         }
         // Exact O(1) detection of input-borrowed buffers BEFORE any consumer
         // calls `out->Reference(slot.value)`: if `HasSharedBuffer()` is true
         // right now, `slot.value` aliases an upstream `chunk` buffer (e.g.
         // zero-copy widening `CAST`) and must be released on `BatchScope` exit.
         slot.borrowed_from_input = slot.value.HasSharedBuffer();
         slot.eval_epoch = cse->current_epoch;
       }
       out->Reference(slot.value);
       return Status::Ok();
     }
     ```
   - **Zero-allocation steady-state buffer reuse across chunks:**
     - On `BeginBatch()`: `++eval_epoch_` (resetting all `slot.eval_epoch = 0` on rare wraparound to `0`), `batch_chunk_ = nullptr`.
     - On first evaluation inside `BatchScope`: record `batch_chunk_ = &chunk`; if a subsequent evaluation in the same `BatchScope` passes a different `&chunk`, return `Status::Error(SqlState::INTERNAL_ERROR, ...)`.
     - On `BatchScope::~BatchScope()`: for every `CseSlot` where `slot.borrowed_from_input == true`, call `slot.value.ReleaseSharedRef()` and `slot.borrowed_from_input = false`. Privately computed `slot.value` buffers stay resident.
     - In `ExpressionExecutor::Evaluate(chunk, result)`: when `row_count > 0`, call `result->data(i).ReleaseSharedRef()` before opening `BeginBatch()` (instead of `result->Reset()` eagerly CoW-allocating throwaway buffers on columns that are immediately overwritten by `out->Reference(slot.value)` or `COLUMN_REF`), and set `result->SetCardinality(row_count)` after the loop. (Keep `result->Reset(); result->SetCardinality(0);` for `row_count == 0`.)

#### 3.2 Operator Wiring (`HashAggSink` & `PhysicalStreamAgg`)

- **`HashAggSink` (`src/execution/operators/hash_agg_distinct_operators.hpp`, `src/execution/operators/hash_agg_sink.cpp`):**
  - Add a shared `ExpressionExecutor unfiltered_arg_exec_` member on `HashAggSink` declared **after** `aggregates_` (so it destructs strictly before `aggregates_`' `PhysicalExpr` trees), plus `std::vector<size_t> unfiltered_arg_indices;` on `AggExprSlots`.
  - In `HashAggSink`'s constructor:
    - For each aggregate `j` where `agg.filter_expr == nullptr`: validate all `agg.args` are non-null first (preserving `slot.arg_exec_valid = false` cleanly on malformed `nullptr` args without partial registration!), then register each `arg` into `unfiltered_arg_exec_` and record its index in `slot.unfiltered_arg_indices`.
    - For aggregates with `agg.filter_expr != nullptr`: keep the existing per-slot `slot.filter_exec` + `slot.arg_exec` untouched.
  - In `HashAggSink::Consume`:
    - Existing `ConsumeRefGuard` (`hash_agg_sink.cpp:273-294`) already releases shared refs on `slot.arg_vecs` on exit, ensuring `CseSlot::value` drops back to `use_count == 1` before the next chunk!
    - Open `auto arg_cse_batch = unfiltered_arg_exec_.BeginBatch();` before `for (size_t j = 0; j < agg_count; ++j)`.
    - For `agg.filter_expr == nullptr`: validate `slot.arg_exec_valid && slot.unfiltered_arg_indices.size() == agg.args.size()` and evaluate via `unfiltered_arg_exec_.EvaluateExpression(slot.unfiltered_arg_indices[a], chunk, &dst_vec)`.
    - For `agg.filter_expr != nullptr`: keep existing filtered evaluation untouched.
- **`PhysicalStreamAgg` (`src/execution/operators/stream_agg_distinct_operators.hpp`, `src/execution/operators/stream_agg.cpp`):**
  - Apply the exact same `unfiltered_arg_exec_` (declared after `aggregates_`) + `BeginBatch()` wiring, leveraging existing `ExecuteRefGuard` (`stream_agg.cpp:644-662`).

---

## 4. Risks, Edge Cases & Verification Plan

### Edge Cases Checked
1. **`NUMERIC(0, 0)` unparameterized inputs:** Normalized to `NUMERIC(18, 6)` upfront in `EvalNumericBinaryBatch`, `EvalCastVectorized`, `Vector::ReferenceReinterpretingNumericPrecision`, `FinalizeSumState`, and `FinalizeNumericAvg`. Never regresses `out->type_` to `NUMERIC(0, 0)`.
2. **NULL-before-error & synthetic out-of-range inputs:**
   - All-NULL invalid or mismatched `NUMERIC` specs return NULL without error.
   - Nullable overflow / division-by-zero / Tier-1 `MUL` `inputs_ok` checks always test validity first.
   - Synthetic `excess > 38` in Tier-3 `MUL` uses exact two-step scale reduction without `kPow10` OOB.
3. **256-bit `AVG(NUMERIC)` & `SUM(NUMERIC)` boundary cases:**
   - Negative sums (`-3`, `-2^128`, alternating `±(10^38 - 1)` summing to `0`, intermediate sum `> 10^38` before dividing by `count`), ungrouped first-row parity, `SUM` overflow at `>= 10^38`, parallel `CombineSumBatch`/`CombineAvgBatch`, and spill `Serialize`/`Deserialize` round-trips.
4. **CSE safety boundaries:**
   - Nested CSEs (`Expr0 = a + b`, `Expr1 = (a + b) * 2`, `Expr2 = (a + b) * 2 + 1`) and intra-expression duplicates (`(a + b) * (a + b)`).
   - Incremental `AddExpression()` after an earlier `Evaluate()` rebuilds cleanly.
   - `VOLATILE` functions (`random()`, `nextval()`) never deduplicated.
   - `CASE` / `COALESCE` / `AND` / `OR` short-circuit arms and `FILTER (WHERE ...)` aggregates never hoist or share faulting expressions.
   - Out-of-order `EvaluateExpression(1, chunk, &out)` evaluates shared `CseSlot` lazily.
   - Multi-output `SELECT a+b, a+b` CoW safety and zero upstream `VectorBuffer` pinning (`use_count == 1` after `Evaluate` / `Consume` returns).

### Verification Plan
1. **Unit tests:**
   - `tests/unit/vector_kernels_test.cpp`: `NUMERIC` `ADD`/`SUB`/`MUL`/`DIV`/`MOD` across `FLAT+FLAT`, `FLAT+CONST`, `CONST+FLAT`, `DICTIONARY`, nullable rows, overflow boundaries (`10^p - 1` vs `10^p`), Tier-1/Tier-2/Tier-3 `MUL` (including synthetic out-of-range raw input fallback `x * 0 == 0` and `excess > 38`), and zero-copy same-scale widening `CAST` (`NUMERIC(4,2) -> NUMERIC(12,2)`, `NUMERIC(0,0) -> NUMERIC(18,6)` / `NUMERIC(24,6)`, narrowing `NUMERIC(12,2) -> NUMERIC(4,2)` overflow).
   - `tests/unit/agg_radix_sort_test.cpp`: `SUM(NUMERIC)` & `AVG(NUMERIC)` two's-complement parity across ungrouped/grouped, `FLAT`/sliced/nullable, negative/zero/large-sum (`> 10^38` for `AVG`), overflow (`>= 10^38` for `SUM`), parallel `CombineSumBatch`/`CombineAvgBatch`, and spill `Serialize`/`Deserialize` round-trips.
   - `tests/unit/expression_executor_test.cpp`: DAG CSE correctness, nested CSEs, incremental `AddExpression()` after evaluation, evaluation-count verification (proving shared subexpression evaluates once across multiple outputs and inside a single expression), `VOLATILE` non-sharing, `CASE`/`COALESCE`/`AND`/`OR` short-circuit safety, out-of-order `EvaluateExpression(1)` lazy evaluation, and zero upstream buffer pinning.
2. **Full test suite + Sanitizers + Layer Check:**
   - `rocksql_execution_tests`, `rocksql_engine_unit_tests`, OLAP/agg/spill integration tests, ASan+UBSan on touched suites, `-Wall -Wextra -Wpedantic` (0 warnings), `scripts/check_layer_deps.py` (0 SCCs).
3. **`-O3` OLAP Macro Benchmarks & CPU Profile (`opt-olap-q18-hashagg` → `opt-olap-numeric-cse`):**
   - `python3 benchmarks/bench.py run --suite macro --scale quick --filter 'olap/' --compare benchmarks/baselines/opt-olap-q18-hashagg.json --save opt-olap-numeric-cse`
   - `python3 benchmarks/bench.py profile macro 'olap/tpch_q01/columnar' --scale quick --duration 2`
   - Verify 24/24 Row vs Columnar exact parity, major drop in `olap/tpch_q01/columnar` (target `7.42 ms` → `~2.5–3.5 ms`), plus wins on `q03`/`q05`/`q06`/`q10`, and 0 regressions.
