# RockSQL 1A Implementation Plan: Vectorized NUMERIC Kernels, Two's-Complement SUM/AVG, & ExpressionExecutor DAG CSE

**Date:** 2026-12-11
**Spec:** `docs/superpowers/specs/2026-12-11-numeric-vectorization-and-executor-cse-design.md`
**Branch:** `main` (local granular conventional commits; do NOT push to `origin`)

---

## Task Breakdown & Commit Boundaries

### Task 1 — E1: Hoisted Columnar `NUMERIC` Arithmetic & Zero-Copy Widening Cast
- **Files:**
  - `src/runtime/vector.hpp`, `src/runtime/vector.cpp`: Add `Vector::ReferenceReinterpretingNumericPrecision(const Vector& other, LogicalType target_type)` normalizing raw `NUMERIC(0, 0) -> NUMERIC(18, 6)` inside preconditions/asserts and stamping `type_ = target_type` while aliasing `buffer_` and `sel_`.
  - `src/execution/expr/vector_cast.cpp`: In `EvalCastVectorized`, place `count == 0`, `SQL_NULL`, `CONSTANT`, identity `Reference`, and same-scale widening `ReferenceReinterpretingNumericPrecision` **before** `*out = Vector(target, count)` and `src.ToUnifiedFormat(...)`; specialize `diff == 0` in `EvalNumericScaleUpCast<SrcT>` without `factor = 1` multiplication.
  - `src/execution/expr/numeric_ops.cpp`:
    - Introduce `enum class NumericArithErr : uint8_t { OK, OVERFLOW, DIV_BY_ZERO }` and batch-hoisted `EvalNumericArithLayoutLoop` dispatching `ADD`/`SUB`/`MUL`/`DIV`/`MOD` once outside layout loops (zero per-row `LogicalType` copies, zero per-row `LogicalType::operator==`, zero per-row `Status`).
    - Validate `LogicalType::IsValidNumericSpec` on normalized `lhs_type`, `rhs_type`, `out_type` once per batch (preserving NULL-before-error on nullable batches).
    - Branchless two's-complement `CheckedAddNumeric128` / `CheckedSubNumeric128` with batch `uint8_t overflow |= ...` check on `all_valid` paths.
    - 3-tier hoisted `MUL`: Tier-1 (`total_scale <= out_s && lhs_p + rhs_p <= out_p`) unsigned 128-bit multiply + `inputs_ok` guard with exact scalar fallback (checking validity BEFORE `inputs_ok` on nullable rows); Tier-2 (`lhs_p <= 18 && rhs_p <= 18` 128-bit + range check, else hoisted `MulU128ToU256`); Tier-3 (`total_scale > out_s`) hoisted `DivU256ByU128` + half-away-from-zero rounding including defensive two-step `excess > 38` reduction.
    - Hoisted `DIV` and `MOD` with upfront `out_s + rhs_s >= lhs_s` validation (NULL-before-error).
  - `tests/unit/vector_kernels_test.cpp`: Add unit tests covering `ADD`/`SUB`/`MUL`/`DIV`/`MOD` layouts, overflow boundaries, Tier-1/2/3 `MUL` (including synthetic out-of-range `x * 0 == 0` & `excess > 38`), NULL-before-error, and zero-copy same-scale widening `CAST` (`NUMERIC(4,2) -> NUMERIC(12,2)`, `NUMERIC(0,0) -> NUMERIC(18,6)` / `NUMERIC(24,6)`, narrowing overflow).
- **Verification:** `rocksql_execution_tests --gtest_filter='*Numeric*:*VectorKernel*:*Cast*'`, full `rocksql_execution_tests`, ASan+UBSan, 0 warnings, `scripts/check_layer_deps.py`.
- **Commit:** `perf(expr): vectorize NUMERIC arithmetic kernels and zero-copy widening casts`

### Task 2 — E2: Branchless Two's-Complement `SUM` & `AVG` `NUMERIC` Aggregates
- **Files:**
  - `src/execution/functions/aggregate_kernels.cpp`:
    - Convert `SumState` (`NUMERIC`) from `(num_neg, num_mag)` to signed two's-complement `Int128 num_sum = 0`, using `CheckedAddNumeric128` (`kNumericMaxAbs = kPow10[38] - 1`). Preserve `NormalizeNumericSpec(spec.return_type)` in `FinalizeSumState`; update `UpdateSumState`, `CombineSumState`, `CombineSumBatch`, `SerializeSumState`, `DeserializeSumState`.
    - In `UpdateSumBatch` (`TypeId::NUMERIC`): hoist `group_states == nullptr` vs `group_states != nullptr` and `FLAT && row_indices == nullptr && all_valid` fast loops; seed first row in ungrouped `!has_val` path and commit only when `overflow == 0`.
    - Convert `AvgState` (`NUMERIC`) from `(num_neg, num_mag_hi, num_mag_lo)` to branchless 256-bit two's-complement `(Int128 num_sum_hi, UInt128 num_sum_lo)` via `AccumulateSigned256TwosComp` and `CombineSigned256TwosComp`; convert to sign-magnitude once in `FinalizeNumericAvg`; update `UpdateAvgState`, `CombineAvgState`, `CombineAvgBatch`, `SerializeAvgState`, `DeserializeAvgState`.
    - In `UpdateAvgBatch` (`TypeId::NUMERIC`): hoist ungrouped vs grouped and `FLAT && row_indices == nullptr && all_valid` fast loops; check `CheckedAddCount64` before committing `(num_sum_hi, num_sum_lo)` on ungrouped path.
  - `tests/unit/agg_radix_sort_test.cpp`: Add unit tests covering `SUM(NUMERIC)` and `AVG(NUMERIC)` across ungrouped/grouped, `FLAT`/sliced/nullable, negative/zero/large (`> 10^38`) 256-bit sums, `SUM` overflow (`>= 10^38`), parallel `CombineSumBatch`/`CombineAvgBatch`, and spill `Serialize`/`Deserialize` round-trips.
- **Verification:** `rocksql_execution_tests`, `rocksql_engine_unit_tests`, agg/spill integration tests (`AggJoinSpillTest`, `AggRadixSortIntegrationTest`, `PhysicalOptStreamAggIntegrationTest`), ASan+UBSan, 0 warnings, `scripts/check_layer_deps.py`.
- **Commit:** `perf(execution): vectorize two's-complement NUMERIC SUM and AVG aggregate kernels`

### Task 3 — E3: `ExpressionExecutor` Multi-Output DAG CSE & Operator Wiring
- **Files:**
  - `src/execution/expression_executor.hpp`, `src/execution/expression_executor.cpp`:
    - Add `ExpressionExecutor::BatchScope` and `BeginBatch()`, with move/assign/destroy/`ClearExpressions`/`AddExpression` `!in_batch_scope_` assertions and nested `BeginBatch()` guard.
    - Implement lazy `RebuildCse()` (with clean full state reset on incremental `AddExpression()` after prior pruning) using strictly-decreasing-subtree-size structural matching (`PhysicalExprEquals`), keeping canonical occurrence `0` descendants active for nested CSEs while deactivating duplicate occurrences `1..K-1`.
    - Enforce hard barriers (`CASE`, `COALESCE`, `BOOL`, `SUBQUERY`, `FunctionVolatility::VOLATILE`, malformed null children) both during DAG build and via `cse = nullptr` recursive parameter.
    - Track `slot.borrowed_from_input = slot.value.HasSharedBuffer()` immediately after evaluating `*slot.expr` (before `out->Reference(slot.value)`), releasing borrowed buffers on `BatchScope::~BatchScope()` and restoring `slot.value` type if left `SQL_NULL`.
    - In `ExpressionExecutor::Evaluate(chunk, result)`: release shared refs on `result->data(i)` when `row_count > 0` instead of eagerly reallocating throwaway buffers via `result->Reset()`.
  - `src/execution/operators/{hash_agg_distinct_operators.hpp,hash_agg_sink.cpp,stream_agg_distinct_operators.hpp,stream_agg.cpp}`:
    - Add `ExpressionExecutor unfiltered_arg_exec_` (declared after `aggregates_`) and `unfiltered_arg_indices` on `AggExprSlots`; register all unfiltered (`filter_expr == nullptr`) aggregate args into `unfiltered_arg_exec_` (preserving `arg_exec_valid = false` cleanly on malformed `nullptr` args); open `BeginBatch()` in `Consume()` / `Execute()` while keeping filtered aggregates untouched.
  - `tests/unit/expression_executor_test.cpp`: Add unit tests for multi-output CSE, nested CSE, intra-expression CSE, incremental `AddExpression()` after eval, `VOLATILE` non-sharing, `CASE`/`COALESCE`/`AND`/`OR` short-circuit safety, out-of-order `EvaluateExpression(1)`, multi-output CoW safety, zero upstream buffer pinning, and `HashAggSink` / `PhysicalStreamAgg` shared aggregate expression parity.
- **Verification:** `rocksql_execution_tests`, `rocksql_engine_unit_tests`, agg/spill/window integration tests, ASan+UBSan, 0 warnings, `scripts/check_layer_deps.py`.
- **Commit:** `perf(execution): add ExpressionExecutor DAG CSE and share unfiltered aggregate inputs`

### Task 4 — `-O3` Benchmarks, Profiling, Final Whole-Branch Review, & Docs Sync
- Build `build-bench` (`-O3`, 0 warnings).
- Run `python3 benchmarks/bench.py run --suite macro --scale quick --filter 'olap/' --compare benchmarks/baselines/opt-olap-q18-hashagg.json --save opt-olap-numeric-cse`.
- Profile `olap/tpch_q01/columnar` (`--duration 2`) and verify expression + `SUM`/`AVG` hotspot reduction and 24/24 parity.
- Run Final Whole-Branch Review (`research`, `pro`) on the full commit diff.
- Update `docs/execution-engine.md` and mark spec `Status: Implemented (2026-12-11)`, commit cleanly (`docs(olap): sync execution engine docs for NUMERIC vectorization and executor CSE`), and remove `.superpowers/sdd/2026-12-11-numeric-vectorization-and-executor-cse/`.
