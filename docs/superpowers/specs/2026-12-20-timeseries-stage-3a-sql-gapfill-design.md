# Time-Series Stage 3A: SQL Analytical Primitives, Monotonic Pruning Pushdown & Streaming `PhysicalGapfillNode` — Detailed Architecture Design Specification

**Date:** 2026-12-20
**Status:** Approved (Builder Check Completed)
**Parent Architecture:** `docs/superpowers/specs/2026-12-20-timeseries-stage-3-architecture-design.md` (Approved, `b086b519`)
**Target Location:** `docs/superpowers/specs/2026-12-20-timeseries-stage-3a-sql-gapfill-design.md`

---

## 1. Scope, Goals & Architectural Invariants

Stage 3A implements the full SQL analytical time-series layer of RockSQL's Pillar 3 roadmap, engineered to compose cleanly with Declarative Partitioning (`Stages 1A–1C`), PAX Clustering/ZoneMaps (`Stage 2A`), `TIERED` Hot/Cold Storage (`Stage 2B`), `APPEND_ONLY USING pax` (`Stage 2C`), and the upcoming Stage 3C Continuous Aggregates:

1. **General Named Function Arguments & Canonical Reordering** (`src/parser/parse_expr.cpp`, `src/function/function_bind.hpp`, `src/binder/bind_functions.cpp`):
   - Generalize parser support for PostgreSQL named arguments (`=>` and `:=`, mixing positional prefix followed by named suffix) beyond `struct_pack`, with opt-in `accepts_named_args` per function and bind-time `FunctionBindResult::arg_permutation` canonicalization.
2. **Temporal `generate_series` TVF Overloads** (`src/function/builtins/table.cpp`):
   - `generate_series(start TIMESTAMP, stop TIMESTAMP, step INTERVAL) -> SETOF TIMESTAMP`
   - `generate_series(start TIMESTAMPTZ, stop TIMESTAMPTZ, step INTERVAL) -> SETOF TIMESTAMPTZ`
3. **PostgreSQL `date_bin` & TimescaleDB-Compatible `time_bucket` Scalar Functions** (`src/common/types/time_bucket_math.{hpp,cpp}`, `src/function/builtins/datetime.cpp`):
   - `date_bin(stride INTERVAL, source TIMESTAMP[TZ], origin TIMESTAMP[TZ])`
   - `time_bucket` across 2-arg, 3-arg (`origin` / `offset` / `timezone`), 4-arg (`origin` + `offset`), and `INT8` overloads, supporting both positional and PG named-argument syntax (`bucket_width =>`, `ts =>`, `origin =>`, `offset =>`, `timezone =>`).
4. **Optimizer Monotonic Range Pushdown** (`src/optimizer/rewrites/time_bucket_pushdown.{hpp,cpp}`, wired into `src/optimizer/optimizer.cpp`):
   - Derives sound implied range bounds on the underlying `ts` column from `WHERE time_bucket(...) <op> C` / `date_bin(...) <op> C` strictly **before** `PushDownPredicatesInPlan` and `PrunePartitionsInPlan` — firing static & dynamic Partition Pruning and PAX Segment/RowGroup/Mini-Block ZoneMap pruning on single-table queries, joins, `HAVING`, and future Stage 3C `UNION ALL` views with guaranteed 1-pass fixed-point convergence.
5. **Native Time-Series Aggregate Functions** (`src/function/builtins/agg_timeseries.cpp` + `SpecNeedsDynamicBytesTracking` fix in `src/function/aggregate_function.hpp`):
   - `first(val, ts)` / `last(val, ts)` (with `arg_min(val, key)` / `arg_max(val, key)` aliases), `BOUNDED_PER_GROUP` with full vectorized/parallel `Combine` & spill `Serialize`/`Deserialize`.
   - `counter_delta(val, ts)` and `rate(val, ts)` (monotonic counter increment & per-second rate with automatic counter-reset detection, deterministic parallel tie-breaking, and `const`-safe `Finalize`).
   - `lttb(ts, val, resolution)` (Largest-Triangle-Three-Buckets visual downsampling returning a `JSONB` array of `[ts, val]` pairs).
6. **Streaming `PhysicalGapfillNode` (`time_bucket_gapfill`, `locf`, `interpolate`)** (`src/binder/`, `src/optimizer/`, `src/plan/`, `src/execution/operators/gapfill.{hpp,cpp}`, `src/server/`):
   - Native TimescaleDB-compatible `time_bucket_gapfill(width, ts[, start, finish])` + post-aggregation `locf(expr[, treat_null_as_missing])` and `interpolate(expr)`.
   - Lazy O(1)-RAM synthetic bucket streaming (never buffering 1M synthetic missing rows), `ColumnBinding`-safe logical representation, exact `non_null_bindings` / `known_empty` property derivation, `OrderSpec` propagation eliminating redundant outer `Sort`, `HAVING` evaluation above gapfill, `PredicatePushdown` & `RuntimeFilter` barrier semantics, and `rocksql.max_gapfill_buckets` GUC guardrail.

### Hard Compile-Firewall & Engine Invariants

- `python3 scripts/check_layer_deps.py` MUST exit `0` with 0 SCCs, 0 firewall violations, and 0 new `>2,500`-LOC TU warnings.
- `src/common/types/time_bucket_math.{hpp,cpp}` is registered in root `CMakeLists.txt` (next to `src/common/types/timezone.cpp`) and MUST NOT include `common/types/value_internal.hpp` (restricted to `value*.cpp` by `check_layer_deps.py`).
- `src/function/builtins/table.cpp` MUST call `datetime_utils::AddIntervalToTimestamp` / `AddIntervalToTimestampTz` from `src/common/types/value.hpp` — NEVER `function/builtins/datetime_internal.hpp` (which is strictly confined to `datetime*.cpp`).
- `src/optimizer/logical_planner_gapfill.cpp` extracts `BuildGapfillStage` into its own TU so `src/optimizer/logical_planner.cpp` (currently 2,413 LOC) stays well under the 2,500-LOC TU ceiling.
- `src/function/` remains a self-contained leaf with zero `storage/`, `txn/`, `catalog/`, `columnar/`, `optimizer/`, or `execution/` includes.
- `src/plan/` remains binder-free (all physical gapfill specs use `PhysicalExpr` / POD structs, never `BoundExpr`).
- `sizeof(LogicalType)` remains 24 bytes unchanged.
- `src/execution/operators/gapfill.{hpp,cpp}` runs strictly serially (`out.must_run_serial = true`, `SupportsParallel() == false`, `IsNonExpanding() == false`), uses `OperatorMemoryPool` for any buffered observed rows during `interpolate`, checks `exec_ctx->CheckCancelled()` on every emitted chunk, and obeys `kStandardVectorSize` (`2,048` rows) chunking strictly.

---

## 2. Named Function Arguments, Temporal `generate_series`, `date_bin` & `time_bucket`

### 2.1 General Named Function Arguments & Canonical Reordering

Currently `src/parser/parse_expr.cpp:1215–1248` hard-rejects named arguments on every function except `struct_pack` and forbids mixing positional and named arguments. Stage 3A generalizes this cleanly across the frontend:

1. **Parser (`src/parser/parse_expr.cpp`)**:
   - Accept `PG_QUERY__NODE__NODE_NAMED_ARG_EXPR` (`=>` and `:=`) on any `FuncCall`.
   - Enforce PostgreSQL's syntactic rule: once any named argument is seen, any subsequent positional argument fails with `SqlState::SYNTAX_ERROR` (`42601`: `"positional argument cannot follow named argument"`).
   - Move `struct_pack`'s all-named check into `ResolveStructPack` (`src/function/builtins/struct.cpp`), preserving exact existing error behavior for `struct_pack`.
2. **Function Metadata & Opt-In Gate (`src/function/scalar_function.hpp`, `src/function/function_bind.hpp`, `src/binder/bind_functions.cpp`)**:
   - Add `bool accepts_named_args = false;` to `ScalarFunction` (opt-in `true` for `struct_pack`, `date_bin`, `time_bucket`, `time_bucket_gapfill`, `locf`).
   - In `BindAndResolveScalar` / `BindAndResolveAggregate`: if any `arg_name` is non-empty and the target function has `!accepts_named_args`, return `Status::Error(SqlState::FEATURE_NOT_SUPPORTED, "named arguments are not supported for function ...")` (`0A000`) cleanly at bind time.
   - Add `std::vector<size_t> arg_permutation;` to `FunctionBindResult` (`src/function/function_bind.hpp`):
     - Empty = identity (zero overhead for all existing functions).
     - Non-empty of size `args.size()`: `BindAndResolveScalar` applies `ApplyBoundArgActions` first, then reorders `bound_args` via `new_args[i] = std::move(old_args[arg_permutation[i]])` before constructing `BoundScalarFuncExpr`.
   - Resolvers validate unknown parameter names (`42883`) and duplicate parameter names / positional-vs-named slot collisions (`42601`).

### 2.2 Temporal `generate_series(start, stop, step)` (`src/function/builtins/table.cpp`)

#### Overload Resolution & Type Hints (`ResolveGenerateSeries`, `HintGenerateSeries`)
`generate_series` continues as a single registered `TableFunction` (`min_args = 2`, `max_args = 3`):

1. **Dedicated `HintGenerateSeries`** (replacing `.arg_hint = &HintAllInt4` in `src/function/builtins/table.cpp`):
   - `arg_idx == 0`: return `TypeId::INVALID` (prevents coercing temporal string literals or `$1` parameters to `INT4` before seeing `arg[1]`/`arg[2]`).
   - `arg_idx == 1`: if `bound_so_far[0].type.id` is `TIMESTAMP`, `TIMESTAMPTZ`, or `DATE`, return `bound_so_far[0].type` (so `generate_series('2026-01-01'::timestamptz, '2026-01-05', '1 day')` binds arg 1 seamlessly).
   - `arg_idx == 2`: if either `bound_so_far[0]` or `bound_so_far[1]` is temporal (`TIMESTAMP`/`TIMESTAMPTZ`/`DATE`), return `TypeId::INTERVAL`; otherwise return `TypeId::INVALID`.
2. **Integer family (existing, preserved)**:
   - 2 or 3 args of `{INT4, INT8, SQL_NULL}` (or untyped numeric literals when no temporal args present) -> output column `INT8` if any arg is `INT8`, else `INT4`.
   - Keep integer `step == 0` SQLSTATE at `SqlState::NUMERIC_OUT_OF_RANGE` (`22003`) to preserve backward compatibility with existing `tests/unit/agg_table_registry_test.cpp`.
3. **Temporal family (new)**:
   - Triggered when `(arg[0], arg[1])` are temporal (`TIMESTAMP`, `TIMESTAMPTZ`, `DATE`, or `SQL_NULL`, with at least one temporal arg or `arg[2].type.id == TypeId::INTERVAL`).
   - Reject 2-arg temporal `generate_series(start, stop)` with `42883` (`UNDEFINED_FUNCTION`: `"function generate_series(timestamp, timestamp) requires a step interval"`).
   - Output column type resolution:
     - If either `arg[0]` or `arg[1]` is `TIMESTAMPTZ`, resolve output type to `TIMESTAMPTZ` (casting `arg[0]` & `arg[1]` to `TIMESTAMPTZ`).
     - Else (`TIMESTAMP` / `DATE`), resolve output type to `TIMESTAMP` (casting `arg[0]` & `arg[1]` to `TIMESTAMP`).
     - `arg[2]` MUST be `INTERVAL` (or untyped string literal castable to `INTERVAL` via `BoundArgAction::Cast(TypeId::INTERVAL)`).

#### Execution Semantics (`GenerateSeriesState` & `ScanGenerateSeries`)
- Extend `GenerateSeriesState` with `enum class Mode { INT4, INT8, TIMESTAMP, TIMESTAMPTZ }`, `PgInterval step_iv`, `int step_dir` (`+1` or `-1`), `const TimeZoneSpec* tz`, `int64_t origin_start_usecs`, and `int64_t step_index = 0`.
- **Zero-step & direction validation**:
  - For temporal `step_iv`: compute probe `next_ts = AddInterval(start, step_iv)` (via `datetime_utils::AddIntervalToTimestamp` or `AddIntervalToTimestampTz`).
  - If `next_ts == start` (including `PgInterval{0, 0, 0}` or canceling mixed interval like `1 day - 24 hours` at `start`): return `Status::Error(SqlState::INVALID_PARAMETER_VALUE, "step size cannot equal zero")` (`22023`).
  - `step_dir = (next_ts > start) ? +1 : -1`.
  - If `(step_dir > 0 && start > stop) || (step_dir < 0 && start < stop)` -> `empty = true`.
- **Exact integer interval scaling (zero floating-point drift)**:
  - Do **NOT** use `datetime_utils::ScaleInterval(iv, double)` (which loses integer precision for large `step_index` / `usecs`).
  - Compute exact `PgInterval{months * k, days * k, usecs * k}` with `__builtin_mul_overflow` checks (returning `22003` on overflow before exceeding `stop`), then add to `origin_start_usecs` via `AddIntervalToTimestamp` / `AddIntervalToTimestampTz` (preventing day-31 drift: `Jan 31 + 1 month = Feb 28`, `Jan 31 + 2 months = Mar 31`).
  - Fast path for pure fixed-width intervals (`step_iv.months == 0 && (mode == TIMESTAMP || tz == nullptr || tz->is_fixed())`): direct checked `int64_t` addition `current + step_total_usecs` via `__builtin_add_overflow`.

---

### 2.3 Shared Bucketing Math (`src/common/types/time_bucket_math.{hpp,cpp}`)

Because **Stage 3A** (`src/function/builtins/datetime.cpp`, `src/optimizer/rewrites/time_bucket_pushdown.cpp`, `src/execution/operators/gapfill.cpp`) AND **Stage 3C** (`src/server/continuous_agg_manager.cpp`) all require identical bucketing and grid-alignment math without violating compile firewalls, all pure math lives in **`src/common/types/time_bucket_math.{hpp,cpp}`** inside `rocksql_common`:

```cpp
namespace rocksql::time_bucket_math {

// Default TimescaleDB Monday epoch: 2000-01-03 00:00:00 UTC (PG microseconds).
// PostgreSQL epoch is 2000-01-01 00:00:00 (Saturday), so Monday is +2 days.
inline constexpr int64_t kDefaultBucketOriginUsecs = 2LL * rocksql::kUsecsPerDay;

// Classifies a validated positive bucket stride interval.
struct BucketStride {
  bool is_calendar_months = false;  // true iff months > 0 && days == 0 && usecs == 0
  int32_t months = 0;               // > 0 when is_calendar_months == true
  int64_t fixed_usecs = 0;          // > 0 when is_calendar_months == false
};

// Complete grid specification shared across Floor, Advance, and Ceil so
// calendar-month + offset + origin + timezone arithmetic stays 100% consistent
// between scalar eval, optimizer pruning, and streaming gapfill.
struct BucketGridSpec {
  BucketStride stride;
  int64_t origin_usecs = kDefaultBucketOriginUsecs;
  int64_t offset_usecs = 0;
  const TimeZoneSpec* tz = nullptr;  // non-null only for TIMESTAMPTZ with explicit tz
};

// Validates and parses a positive bucket width interval.
// Rejects <= 0 or mixed (months != 0 && (days != 0 || usecs != 0)) with 22023.
// When `has_timezone == true`, matches TimescaleDB by rejecting sub-day fixed
// strides (`!is_calendar_months && fixed_usecs < rocksql::kUsecsPerDay`) with 22023
// to prevent DST fall-back fold non-monotonicity on hourly/minute local buckets.
[[nodiscard]] Result<BucketStride> ValidateBucketInterval(
    const PgInterval& width, bool allow_months, bool has_timezone = false);

// Validates an offset interval (rejects `months != 0` with 22023; converts
// `days * kUsecsPerDay + usecs` with overflow checking).
[[nodiscard]] Result<int64_t> ValidateBucketOffset(const PgInterval& offset);

// Exact bucket index `k` + aligned bucket start timestamp for `val` under `grid`:
//
// - Fixed stride (no non-fixed tz):
//     unoffset = val - grid.offset_usecs
//     k = floor_div(unoffset - grid.origin_usecs, grid.stride.fixed_usecs)
//     bucket_start = grid.origin_usecs + k * grid.stride.fixed_usecs + grid.offset_usecs
//
// - Calendar months (no non-fixed tz):
//     unoffset = val - grid.offset_usecs
//     Computes exact integer month index `k` relative to `grid.origin_usecs`
//     preserving `origin`'s (day, time_of_day) via PG `AddIntervalToTimestamp`:
//       anchor(k) = AddIntervalToTimestamp(grid.origin_usecs, {k * stride.months, 0, 0})
//     Starts from Euclidean month-delta estimate `k0` and adjusts at most ±1 so
//       anchor(k) <= unoffset < anchor(k + 1)
//     and returns `bucket_start = anchor(k) + grid.offset_usecs`.
//     This guarantees 100% monotonicity for arbitrary `origin` (even day 31!) and
//     arbitrary `offset` (even `'30 days'`), with zero cumulative Feb-28 drift!
//
// - Non-null `grid.tz`:
//     Converts UTC `val` -> local wall-clock via `tz->UtcToLocal`, applies the
//     exact fixed (>= 1 day) or calendar-month floor on local wall-clock, and
//     converts the bucket start back to UTC via `tz->LocalToUtc`.
struct BucketPosition {
  int64_t bucket_index = 0;
  int64_t bucket_start = 0;
};

[[nodiscard]] Result<BucketPosition> LocateBucket(int64_t val,
                                                  const BucketGridSpec& grid);

[[nodiscard]] Result<int64_t> FloorBucket(int64_t val,
                                          const BucketGridSpec& grid);

// Computes the exact start timestamp of bucket `bucket_index` directly from
// `grid.origin_usecs` (+ `grid.offset_usecs`, via `grid.tz` if set).
// Stepping `k -> k + 1` in Gapfill and Optimizer ALWAYS steps from `origin`,
// never iteratively from the previous clamped Feb-28 timestamp!
[[nodiscard]] Result<int64_t> BucketStartAtIndex(int64_t bucket_index,
                                                 const BucketGridSpec& grid);

// Convenience helper: locates `bucket_start` and returns `BucketStartAtIndex(pos.bucket_index + delta, grid)`.
[[nodiscard]] Result<int64_t> AdvanceBucket(int64_t bucket_start,
                                            const BucketGridSpec& grid,
                                            int64_t delta = 1);

// Grid-ceil helper for monotonic optimizer pushdown:
// returns `val` if `FloorBucket(val, grid) == val`, else `BucketStartAtIndex(pos.bucket_index + 1, grid)`.
[[nodiscard]] Result<int64_t> CeilToBucketGrid(int64_t val,
                                               const BucketGridSpec& grid);

// Pure integer-domain `time_bucket(width INT8, val INT8[, offset INT8])`:
// Euclidean floor division with origin = 0 and overflow checks.
[[nodiscard]] Result<int64_t> FloorIntBucket(int64_t val, int64_t stride,
                                             int64_t offset = 0);

}  // namespace rocksql::time_bucket_math
```

**Why `BucketGridSpec` + `LocateBucket` / `BucketStartAtIndex` is airtight**:
- Handles `time_bucket('1 month', ts, offset => '30 days')` cleanly: `k = 0 -> Jan 1 + 30d = Jan 31`, `k = 1 -> Feb 1 + 30d = Mar 3` — both optimizer pushdown (`ts < Mar 3`) and Gapfill produce the exact same grid with zero false pruning!
- Handles `time_bucket('1 month', ts, origin => '2026-01-31'::timestamp)` cleanly: `k = 0 -> Jan 31`, `k = 1 -> Feb 28`, `k = 2 -> Mar 31` — zero iterative Feb-28 drift!
- Restricting explicit `timezone` to strides `>= 1 day` or calendar months matches TimescaleDB and eliminates sub-day DST fall-back fold inversions.

### 2.4 Exact `date_bin` & `time_bucket` Signatures and Canonical Slot Layout

1. **`date_bin(stride INTERVAL, source TIMESTAMP[TZ], origin TIMESTAMP[TZ])`** (`accepts_named_args = true`, `FunctionVolatility::IMMUTABLE`):
   - Strictly 3 arguments; canonical parameter names: `("stride", "source", "origin")` -> `arg_permutation` reorders into `[stride, source, origin]`.
   - `allow_months = false` (rejects `months != 0` with `22023`, matching PostgreSQL 14+).
   - `source` and `origin` unify to `TIMESTAMPTZ` if either is `TIMESTAMPTZ`, else `TIMESTAMP`.
2. **`time_bucket(...)`** (`accepts_named_args = true`, `FunctionVolatility::IMMUTABLE`):
   - Supported named parameters: `bucket_width`, `ts`, `origin`, `offset`, `timezone`.
   - `ResolveTimeBucket` maps positional + named arguments into canonical slot order using `FunctionBindResult::arg_permutation` (rejecting combining `timezone` with `origin` or `offset` via `22023`, and rejecting unknown/duplicate names via `42883`/`42601`):
     - **2-arg**:
       - `[width: INTERVAL, ts: TIMESTAMP] -> TIMESTAMP`
       - `[width: INTERVAL, ts: TIMESTAMPTZ] -> TIMESTAMPTZ` (UTC origin `2000-01-03 00:00:00+00`)
       - `[width: INT8, ts: INT8] -> INT8` (casts `INT4 -> INT8`, origin `0`)
     - **3-arg**:
       - `[width: INTERVAL, ts: TIMESTAMP, origin: TIMESTAMP] -> TIMESTAMP`
       - `[width: INTERVAL, ts: TIMESTAMP, offset: INTERVAL] -> TIMESTAMP`
       - `[width: INTERVAL, ts: TIMESTAMPTZ, origin: TIMESTAMPTZ] -> TIMESTAMPTZ`
       - `[width: INTERVAL, ts: TIMESTAMPTZ, offset: INTERVAL] -> TIMESTAMPTZ`
       - `[width: INTERVAL, ts: TIMESTAMPTZ, timezone: TEXT] -> TIMESTAMPTZ`
       - `[width: INT8, ts: INT8, offset: INT8] -> INT8`
     - **4-arg**:
       - `[width: INTERVAL, ts: TIMESTAMP, origin: TIMESTAMP, offset: INTERVAL] -> TIMESTAMP`
       - `[width: INTERVAL, ts: TIMESTAMPTZ, origin: TIMESTAMPTZ, offset: INTERVAL] -> TIMESTAMPTZ`
   - **Untyped string literal disambiguation for 3rd arg of `time_bucket(INTERVAL, TIMESTAMPTZ, '...')`**:
     - `arg_name == "origin"` -> cast to `TIMESTAMPTZ`.
     - `arg_name == "offset"` -> cast to `INTERVAL`.
     - `arg_name == "timezone"` or unnamed untyped string literal (`type == TEXT && is_string_literal`) -> keep as `TEXT` (`timezone`), matching TimescaleDB (`time_bucket('1 day', ts, 'Asia/Shanghai')`).
     - Explicitly typed `TIMESTAMPTZ` or `INTERVAL` -> dispatch directly by `type.id`.
   - Note: `ResolveTimeZone(tz_name)` (`src/common/types/timezone.hpp:134`) resolves IANA/fixed timezone strings identically across scalar evaluation, optimizer pushdown, and gapfill.

---

## 3. Optimizer Monotonic Range Pushdown (`src/optimizer/`)

### 3.1 Pass Placement, Feature Gating & Fixed-Point Convergence

Create dedicated **`src/optimizer/rewrites/time_bucket_pushdown.{hpp,cpp}`**:

```cpp
namespace rocksql::optimizer_detail {

// Walks `LogicalFilter` nodes and derives sound implied range conjuncts on the
// underlying timestamp/integer column `col` from comparisons of the form:
//   `time_bucket(W, col[, origin[, offset | tz]]) <op> C`
//   `date_bin(W, col, origin) <op> C`
// (and commutative `C <op> fn(...)`).
//
// Implied bounds are conjoined alongside the original predicate (deduplicated
// via `BoundExprEquals` against existing conjuncts on the same `LogicalFilter`
// so Stage 2's fixed-point loop converges in 1 pass with zero `OPT_NON_CONVERGE`).
[[nodiscard]] std::unique_ptr<LogicalPlanNode> DeriveTimeBucketRangeConjuncts(
    std::unique_ptr<LogicalPlanNode> plan, bool* changed);

}  // namespace rocksql::optimizer_detail
```

**Exact Pipeline Placement in `src/optimizer/optimizer.cpp`**:
- Inside `RunStage2RewriteIteration` (`src/optimizer/optimizer.cpp:225–260`), run `DeriveTimeBucketRangeConjuncts` gated strictly on `if (ensure_feat().has_filter)` **BEFORE Pass 2.2 (`PushDownPredicatesInPlan`)**.
- **Why this placement solves all three constraints simultaneously**:
  1. **Single-table queries (`LogicalFilter -> LogicalGet`)**: `cur.has_filter` is `true` even when `cur.has_non_get_filter` is `false` (where `PushDownPredicatesInPlan` skips), so `DeriveTimeBucketRangeConjuncts` ALWAYS runs before Stage 3's `PrunePartitionsInPlan` and before `PhysicalOptimizer` extracts PAX ZoneMap predicates!
  2. **Joins & CAGG `UNION ALL` views**: Injecting pure, fault-free `BoundBinaryExpr(col <op> BoundConstantExpr)` conjuncts *before* `PushDownPredicatesInPlan` lets `PushDownPredicatesInPlan` push those `col` bounds right across `LogicalJoin`, `LogicalUnion`, and `LogicalProjection` (bypassing `SCALAR_FUNC`'s `kExprPropMayFaultCore` barrier!).
  3. **Guaranteed convergence**: Deduplicate every candidate implied conjunct against existing conjuncts on that `LogicalFilter` using `BoundExprEquals`; only append and set `*changed = true` when genuinely new.

### 3.2 Exact Bound Derivation Rules

Given comparison `lhs <op> rhs` (normalizing `C <op> fn(...)` by flipping `<op>`; `BETWEEN` is already lowered to `>= AND <=` before Stage 2):
1. Verify `lhs` is `BoundScalarFuncExpr` named `time_bucket` or `date_bin` (already in canonical arg order via `arg_permutation`) and `rhs` is a non-NULL `BoundConstantExpr` `C`.
2. Verify `col` (`lhs.args[1]`) is a `BoundColumnRefExpr` of type `TIMESTAMP`, `TIMESTAMPTZ`, or `INT8`.
3. Verify `width` (`lhs.args[0]`) and optional `origin`/`offset`/`timezone` (`lhs.args[2..3]`) are non-NULL `BoundConstantExpr`s (runtime `$1` parameters are skipped cleanly with zero error); construct `BucketGridSpec` via `ValidateBucketInterval` / `ValidateBucketOffset`.
4. **Case A — Fixed positive stride, integer stride, or UTC/`TIMESTAMP` calendar stride (no non-fixed-offset named timezone)**:
   - Compute `pos = LocateBucket(C, grid)`, `f = pos.bucket_start`, `f_next = BucketStartAtIndex(pos.bucket_index + 1, grid)`, and `c = (f == C) ? C : f_next`.
   - If any arithmetic helper returns an overflow/validation error -> **skip silently** (sound no-op; runtime raises exact error).
   - Emit implied conjuncts using `BinaryOp::GTE`, `BinaryOp::LT`, `Value::MakeBool`:
     - `BinaryOp::EQ (=)`:
       - If `f != C` (constant `C` is NOT aligned to the bucket grid): emit `BoundConstantExpr(Value::MakeBool(false))` (triggers immediate empty-relation pruning!).
       - Else: emit `col >= C` (`BinaryOp::GTE`) AND `col < f_next` (`BinaryOp::LT`).
     - `BinaryOp::GTE (>=)`: emit `col >= c`.
     - `BinaryOp::GT (>)`: emit `col >= f_next`.
     - `BinaryOp::LTE (<=)`: emit `col < f_next`.
     - `BinaryOp::LT (<)`: emit `col < c`.
5. **Case B — Named `timezone` (`time_bucket(W, tz_col, 'Area/City')`)**:
   - Resolve `TimeZoneSpec` via `rocksql::ResolveTimeZone(tz_name)`. If invalid -> skip silently (runtime evaluates & raises exact error).
   - If `tz->is_fixed()`: exact Case A math applies directly (including exact `= C` pruning)!
   - If DST-varying (`!tz->is_fixed()`):
     - **NEVER emit `FALSE` for `= C`** (a UTC instant may align under one DST offset even if local-round-trip differs).
     - Compute `pos = LocateBucket(C, grid)` and `f_next = BucketStartAtIndex(pos.bucket_index + 1, grid)`, then widen every emitted lower bound by `-26 hours` and every emitted upper bound by `+26 hours` (guarded with `__builtin_sub_overflow` / `__builtin_add_overflow`; if overflow, omit that bound). This guarantees zero false pruning across all half-hour/45-minute zones and DST transitions!
6. **Note on `HAVING time_bucket(...) >= C`**: Because `LogicalPlanner` places `HAVING` above `LogicalAggregate` and `time_bucket(...)` is a `GROUP BY` key, `PredicatePushdown` pushes `GROUP BY`-key `HAVING` predicates below `LogicalAggregate` onto the input scan — where the next Stage 2 iteration runs `DeriveTimeBucketRangeConjuncts` and fires Partition + PAX ZoneMap pruning automatically!

---

## 4. Native Time-Series Aggregate Functions (`src/function/builtins/agg_timeseries.cpp`)

### 4.1 Dynamic Memory Tracking Fix (`src/function/aggregate_function.hpp`)

Update `SpecNeedsDynamicBytesTracking` (`src/function/aggregate_function.hpp:230–232`):

```cpp
  if (spec.func->dynamic_growth == AggDynamicGrowthKind::BOUNDED_PER_GROUP) {
    if (TypeHasDynamicHeapBytes(spec.return_type.id)) {
      return true;
    }
    for (const LogicalType& arg_t : spec.arg_types) {
      if (TypeHasDynamicHeapBytes(arg_t.id)) {
        return true;
      }
    }
    return false;
  }
```

This guarantees `first(INT8, TEXT)` / `arg_min(INT8, TEXT)` accurately accounts `best_key`'s heap bytes in `OperatorMemoryPool` while keeping `first(FLOAT8, TIMESTAMPTZ)` at zero dynamic-bytes overhead!

### 4.2 Aggregate Specifications

Register all 7 entries (5 unique behaviors + 2 aliases) in `RegisterBuiltinAggregates()` via `RegisterTimeSeriesAggregates(FunctionRegistry&)` in new **`src/function/builtins/agg_timeseries.cpp`** (zero conflicts with existing keywords or builtins verified across `src/`):

1. **`first(val, key)` (alias `arg_min(val, key)`) & `last(val, key)` (alias `arg_max(val, key)`)**:
   - **Resolution**: 2 arguments; `arg[1]` MUST be `IsOrderable()` (or `SQL_NULL`); `arg[0]` may be ANY valid SQL type; returns `arg[0].type`.
   - **State (`FirstLastState`, `AggDynamicGrowthKind::BOUNDED_PER_GROUP`)**:
     ```cpp
     struct FirstLastState {
       bool has_value = false;
       Value best_key;   // Non-null when has_value == true
       Value best_val;   // May be SQL NULL if row with best_key had val IS NULL!
     };
     ```
   - **Update**: If `arg_vecs[1]->IsNull(row_idx)` -> skip (matching TimescaleDB `first`/`last`). Read values via `ReadNormalizedVectorValue` (`src/function/builtins/agg_internal.hpp:36`) so unparameterized `NUMERIC(0, 0)` Debug assertions always hold. Compare `k` against `best_key` via `CompareNonNullPgValues`; if `!has_value || (IsFirst ? cmp < 0 : cmp > 0)`, update `best_key = k`, `best_val = val_at_row` (preserving SQL `NULL`), `has_value = true`.
   - **Combine**: If `!src->has_value` -> no-op; if `!dst->has_value || (IsFirst ? cmp < 0 : cmp > 0)` -> copy `(best_key, best_val)` and `has_value = true`.
   - **Vectorized Batch Fast Path (`UpdateFirstLastBatch`)**: Specialized primitive batch loop for common fixed-width `(FLOAT8/INT8/INT4, TIMESTAMPTZ/TIMESTAMP/INT8)` pairs (zero `Value` boxing inside the inner loop, boxing once per winning update!) + generic fallback for arbitrary types.
   - **Serialize / Deserialize**: `[has_value: 1B]`, if 1 -> `SerializeNonNullValue(best_key)` + `[val_is_null: 1B]` + optional `SerializeNonNullValue(best_val)`.
   - **Dynamic Bytes**: `has_value ? (EstimateValueHeapBytes(best_key) + (best_val.IsNull() ? 0 : EstimateValueHeapBytes(best_val))) : 0`.

2. **`counter_delta(val, ts)` & `rate(val, ts)`**:
   - **Resolution**: 2 arguments; `arg[0]` numeric (`INT2`/`INT4`/`INT8`/`FLOAT4`/`FLOAT8`/`NUMERIC`, cast to `FLOAT8`); `arg[1]` `TIMESTAMP`/`TIMESTAMPTZ`/`INT8`; returns `FLOAT8`.
   - **State (`CounterState`, `AggDynamicGrowthKind::UNBOUNDED_PER_ROW`)**:
     ```cpp
     struct CounterPoint {
       int64_t ts = 0;
       double val = 0.0;
     };
     struct CounterState {
       std::vector<CounterPoint> points;
       bool saw_non_finite = false;
     };
     ```
   - **Update**:
     - If `val IS NULL` or `ts IS NULL` -> skip.
     - If `!std::isfinite(val)` (`NaN` or `±Inf`) -> set `st->saw_non_finite = true` and return (deterministic across parallel `Combine`!).
     - Otherwise append `{ts, val}` to `st->points`.
   - **Combine**: `dst->saw_non_finite |= src->saw_non_finite;` and append `src->points` into `dst->points`.
   - **Finalize (`const uint8_t* state` — MUST NOT mutate `state` so rolling Window frames stay sound!)**:
     - If `st->saw_non_finite` -> return `Value::MakeFloat8(std::numeric_limits<double>::quiet_NaN())`.
     - If `st->points.empty()` -> return `Value::MakeNull(LogicalType::Float8())`.
     - Copy `st->points` into a local `std::vector<CounterPoint> sorted = st->points;` and sort deterministically by `(ts ASC, val ASC)` (`std::sort` with total order ensures identical results under single-threaded and parallel `HashAgg` `Combine`!).
     - `counter_delta`:
       - If `sorted.size() == 1` -> `Value::MakeFloat8(0.0)`.
       - Sum `double total = 0.0; for (i = 1..n-1): total += (p[i].val >= p[i-1].val) ? (p[i].val - p[i-1].val) : std::max(0.0, p[i].val);` -> return `Value::MakeFloat8(total)`.
     - `rate`:
       - If `sorted.size() < 2` -> `Value::MakeNull(LogicalType::Float8())`.
       - Compute span without signed-overflow UB: `const __int128 span = static_cast<__int128>(sorted.back().ts) - static_cast<__int128>(sorted.front().ts);`.
       - If `span <= 0` -> `Value::MakeNull(LogicalType::Float8())`.
       - `const double denom = is_temporal ? (static_cast<double>(span) / 1'000'000.0) : static_cast<double>(span);`
       - Return `Value::MakeFloat8(total / denom)`.
   - **Dynamic Bytes**: `points.capacity() * sizeof(CounterPoint)`.
   - **Serialize / Deserialize**: `[saw_non_finite: 1B][count: 8B LE][ts_0, val_0, ...]`.

3. **`lttb(ts, val, resolution)`**:
   - **Resolution**: 3 arguments; `arg[0]` `TIMESTAMP`/`TIMESTAMPTZ`/`INT8`; `arg[1]` numeric cast to `FLOAT8`; `arg[2]` `INT4`/`INT8` cast to `INT4`; returns `TypeId::JSONB`.
   - **State (`LttbState`, `AggDynamicGrowthKind::UNBOUNDED_PER_ROW`)**:
     ```cpp
     struct LttbState {
       bool has_resolution = false;
       int32_t resolution = 0;
       std::vector<CounterPoint> points;
     };
     ```
   - **Update**:
     - If `ts IS NULL` or `val IS NULL` or `resolution IS NULL` -> skip row.
     - If `!std::isfinite(val)` (`NaN`/`±Inf`, invalid in RFC 8259 JSONB) -> return `Status::Error(SqlState::INVALID_PARAMETER_VALUE, "lttb does not accept NaN or Infinity values")` (`22023`).
     - Validate `resolution`: must satisfy `2 <= resolution <= 100000` (else `22023`). If `!st->has_resolution`, store it; else if `res != st->resolution`, return `22023` (`"lttb resolution must be constant within a group"`).
     - Append `{ts, val}`.
   - **Combine**:
     - If `src->has_resolution`: if `!dst->has_resolution`, copy `has_resolution`/`resolution`; else if `dst->resolution != src->resolution`, return `22023`.
     - Append `src->points` into `dst->points`.
   - **Finalize (`const uint8_t* state` — local copy, zero mutation!)**:
     - If `st->points.empty()` -> return `Value::MakeNull(LogicalType::Jsonb())`.
     - Copy `st->points` into local `sorted`, sort deterministically by `(ts ASC, val ASC)`.
     - If `sorted.size() <= static_cast<size_t>(st->resolution)` -> emit all points in `sorted`.
     - Else if `st->resolution == 2` -> emit `[sorted.front(), sorted.back()]` (no division by `resolution - 2 == 0`!).
     - Else execute exact Sveinn Steinarsson **Largest-Triangle-Three-Buckets**:
       - Always keep `sorted[0]` and `sorted[n - 1]`.
       - `bucket_size = static_cast<double>(n - 2) / static_cast<double>(resolution - 2)`.
       - For middle bucket `i = 0 .. resolution - 3`: clamp bucket index ranges to `[1, n - 1]` (last bucket's lookahead average is `sorted[n - 1]`), compute `avg_x`/`avg_y` of bucket `i + 1`, pick point in bucket `i` maximizing triangle area using normalized `x = static_cast<double>(static_cast<__int128>(ts) - static_cast<__int128>(sorted[0].ts))`.
     - Encode selected pairs as binary `JSONB` array via `src/common/types/jsonb_utils.hpp`:
       - `TIMESTAMP` -> ISO-8601 string, `TIMESTAMPTZ` -> ISO-8601 formatted using `spec.timezone` (`AggregateExecSpec::timezone`), `INT8` -> JSON integer; `val` -> JSON number.
   - **Dynamic Bytes**: `points.capacity() * sizeof(CounterPoint)`.
   - **Serialize / Deserialize**: `[has_resolution: 1B][resolution: 4B LE][count: 8B LE][ts_0, val_0, ...]`.

---

## 5. Streaming `PhysicalGapfillNode` (`time_bucket_gapfill`, `locf`, `interpolate`)

### 5.1 End-to-End Compilation Pipeline

```
SQL: SELECT time_bucket_gapfill('5 min', ts, '2026-06-01 00:00+00', '2026-06-01 01:00+00') AS b,
            device_id,
            locf(AVG(temp)) AS t_locf,
            interpolate(AVG(press)) AS p_interp,
            COALESCE(COUNT(*), 0) AS samples
     FROM sensors
     WHERE ts >= '2026-06-01 00:00+00' AND ts < '2026-06-01 01:00+00'
     GROUP BY b, device_id
     HAVING locf(AVG(temp)) > 20.0
     ORDER BY device_id, b;

  ├── [1. Binder (`src/binder/bind_select.cpp`, `bind_functions.cpp`, `bound_expr.hpp`, `bound_stmt.hpp`)]
  │     - Recognizes `time_bucket_gapfill(...)` (accepts positional & named args
  │       `bucket_width`, `ts`, `start`, `finish`, `origin`, `offset`, `timezone`).
  │       Replaces the inner grouping key with canonical `time_bucket(width, ts[, ...])`
  │       and records `GapfillSpec` on `BoundSelect` (deduplicating structurally
  │       identical `time_bucket_gapfill(...)` calls across `SELECT`/`GROUP BY`/`ORDER BY`
  │       while rejecting 2 distinct `time_bucket_gapfill` specs with `0A000`).
  │     - Recognizes `locf(expr[, treat_null_as_missing])` and `interpolate(expr)` as
  │       `BoundGapfillExpr` (new `BoundExprKind::GAPFILL_FUNC`), collecting them on
  │       `BoundSelect::gapfill_exprs` (mirroring `BoundSelect::windows`!).
  │     - **Deferred post-clause validation** (alongside `ResolveAndValidateGroupingFuncs`
  │       at `bind_select.cpp:1401`, AFTER all `SELECT`/`GROUP BY`/`HAVING`/`ORDER BY`
  │       clauses are bound so `SELECT locf(AVG(x)), time_bucket_gapfill(...)` works!):
  │         * Rejects `locf`/`interpolate` if no `time_bucket_gapfill` in this `SELECT`,
  │           or nested inside another aggregate / window / gapfill function (`0A000`).
  │         * Rejects `time_bucket_gapfill` if absent from `GROUP BY`, if `GROUP BY`
  │           is omitted, or if `!bound->grouping_sets.empty()` (`GROUPING SETS` /
  │           `ROLLUP` / `CUBE`) (`0A000`).
  │         * Validates `interpolate(expr)` input type: MUST be numeric
  │           (`INT2`, `INT4`, `INT8`, `FLOAT4`, `FLOAT8`, `NUMERIC`), else `42883`.
  │           Return type equals `expr.type` (preserving input type for exact PG/TimescaleDB
  │           compatibility: `FLOAT4`/`FLOAT8` via double linear interpolation;
  │           `INT2`/`INT4`/`INT8` via double linear interpolation + `std::llround`
  │           clamped to target integer bounds; `NUMERIC` via double linear interpolation
  │           rounded to target scale).
  │         * Validates `locf(expr[, treat_null_as_missing])`: `expr` may be any SQL type
  │           (return type = `expr.type`); optional 2nd arg (`BOOLEAN`, default `true`,
  │           supports named `treat_null_as_missing =>`).
  │
  ├── [2. LogicalPlanner (`src/optimizer/logical_planner_gapfill.cpp`, `logical_planner.cpp`)]
  │     - Builds `LogicalAggregate` normally using the normalized `time_bucket` key
  │       and all inner aggregates referenced by `SELECT`/`HAVING`/fill `input_expr`s.
  │     - Wraps `LogicalAggregate` with `LogicalGapfillNode` using `ColumnBinding`s
  │       (NEVER raw child vector indices — immune to `ColumnPruning`!):
  │         * `ColumnBinding bucket_binding` (the child's `time_bucket` output binding)
  │         * `std::vector<ColumnBinding> group_key_bindings` (all other `GROUP BY` bindings)
  │         * `GapfillGridSpec`: `width_expr`, `start_expr`, `finish_expr`,
  │           optional `origin_expr`, `offset_expr`, `timezone_expr`,
  │           plus `bool start_exclusive` (for `ts > L`) and `bool finish_inclusive` (for `ts <= U`)
  │         * `std::vector<GapfillFillSpec> fill_specs`: each entry carries
  │           `{ ColumnBinding output_binding, GapfillFuncKind (LOCF | INTERPOLATE),
  │              bool treat_null_as_missing, std::unique_ptr<BoundExpr> input_expr }`
  │           so compound post-agg expressions like `locf(AVG(a) / NULLIF(COUNT(b), 0))`
  │           AND simultaneous `AVG(x)` + `locf(AVG(x))` work seamlessly!
  │         * `bindings` of `LogicalGapfillNode` = all passthrough child bindings +
  │           all `fill_specs[i].output_binding`s.
  │     - Places `HAVING` `LogicalFilter` STRICTLY ABOVE `LogicalGapfillNode`!
  │     - Places outer `Projection` (`COALESCE(COUNT(*), 0)`, aliases), `Window`,
  │       `Distinct`, `Sort`, and `Limit` above `HAVING`.
  │
  ├── [3. Optimizer (`src/optimizer/`)]
  │     - `LogicalPropertyDeriver` (`logical_properties.cpp`):
  │         * `non_null_bindings`: ONLY `bucket_binding` plus `group_key_bindings` that
  │           were non-null in child! **MUST drop all non-key child bindings** (including
  │           `COUNT(*)`, which IS `NULL` on synthetic missing rows!) so `ConstraintRewrites`
  │           never mis-folds `COALESCE(COUNT(*), 0)` to `COUNT(*)`!
  │         * `known_empty` & `max_one_row`: MUST be `false` when `group_key_bindings.empty()`
  │           (ungrouped gapfill synthesizes `[aligned_start, finish)` rows on 0 input rows!).
  │     - `EquivalenceClass` (`equivalence_class.cpp`):
  │         * `SubtreeAlreadySatisfiesPredicate` passes through ONLY predicates strictly
  │           referencing `group_key_bindings` (never `bucket_binding` or aggregate/fill cols).
  │     - `PredicatePushdown` (`predicate_pushdown.cpp`):
  │         * Pushes ONLY predicates whose column refs are non-empty and strictly a subset
  │           of `group_key_bindings`! (Blocks pushing `bucket_binding`, gapfilled cols,
  │           aggregate cols, AND constant predicates like `HAVING FALSE` when
  │           `group_key_bindings.empty()` — constant `FALSE` stays above `LogicalGapfillNode`
  │           or folds the whole node safely.)
  │     - `ColumnPruning` (`column_pruning.cpp`):
  │         * Preserves `bucket_binding`, all `group_key_bindings`, every child binding
  │           referenced by any `fill_specs[i].input_expr`, and every binding needed above;
  │           prunes unused passthrough columns and unused `fill_specs`.
  │     - `PhysicalOptimizer` (`physical_optimizer.cpp`):
  │         * Mirrors `LogicalWindow` (`physical_optimizer.cpp:1054–1090`): aligns
  │           `group_key_bindings` order, `is_desc`, and `nulls_first` with any matching
  │           prefix of incoming `required_order` (defaulting to `is_desc = false,
  │           nulls_first = false`, matching SQL default `ASC NULLS LAST`!).
  │         * Appends `bucket_binding ASC NULLS LAST` as the trailing key of `req_order`.
  │         * Lowers child with `req_order`; inserts `PhysicalSortNode` if child does not
  │           satisfy `req_order`, OR calls `MarkSubtreePreserveOrder(input_node.get())`
  │           when reusing child order directly!
  │         * Lowers `ColumnBinding`s to physical `uint32_t` slot indices once via
  │           `BuildSlotMap` and emits `PhysicalGapfillNode` declaring
  │           `output_order = req_order` (automatically eliminating redundant outer
  │           `ORDER BY device_id, b`!).
  │
  └── [4. Execution (`src/execution/operators/gapfill.{hpp,cpp}`, `pipeline_builder_analytics.cpp`)]
        - Dispatched from `pipeline_builder.cpp` to `LowerAnalyticsNode` in
          `pipeline_builder_analytics.cpp`, which sets `out.must_run_serial = true`.
        - Streaming `PipelineOperator` (`SupportsParallel() == false`,
          `IsNonExpanding() == false`, `Execute` + `Drain` returning
          `HAVE_MORE_OUTPUT` / `NEED_MORE_INPUT` / `FINISHED`).
```

### 5.2 Complete Enum-Switch & Pass Touchpoint Checklist

Every enum switch and visitor in RockSQL MUST handle `GAPFILL` explicitly (verified via codebase audit — zero silent `default:` fallthroughs):

- **`BoundExprKind::GAPFILL_FUNC` (18 files)**: `bound_expr.hpp`, `bound_expr_visitor.hpp` (const & mut), `bound_expr_utils.cpp`, `binder.cpp`, `bind_select.cpp`, `expr_immutability.cpp`, `expr_canonicalizer.cpp`, `logical_planner.cpp`, `logical_planner_gapfill.cpp`, `physical_expr_lowering.cpp`, `inlj_selection.cpp`, `point_planner.cpp` (2 switches), `subquery_extract.cpp`, `index_selection.cpp`, `predicate_properties.cpp`, `outer_join_simplify.cpp`, `selectivity_extended.cpp`, `constant_folding.cpp`, `expr_properties.cpp`.
- **`LogicalPlanKind::GAPFILL` (19 files)**: `logical_plan.hpp`, `logical_plan_visitor.hpp` (2 switches), `logical_planner.cpp` (`CollectLogicalPlanOuterBindings`, `ShiftRemainingOuterDepthsInPlan`), `optimizer.cpp`, `predicate_pushdown.cpp` (`HasSubqueryPushdownBarrier` + pushdown handler + main dispatch), `column_pruning.cpp` (3 switches), `outer_join_simplify.cpp` (2), `constraint_rewrites.cpp`, `constraint_rewrites_joins.cpp` (2), `equivalence_class.cpp` (2), `logical_properties.cpp` (2), `correl_analysis.cpp`, `dependent_join_pushdown.cpp` (3), `cte_cost_optimizer.cpp`, `in_list_rewrite.cpp`, `join_order_dphyp.cpp`, `cost_model_logical.cpp` (2), `physical_optimizer.cpp`.
- **`PhysicalPlanKind::GAPFILL` (8 files)**: `physical_plan.hpp` (node + `ForEachPhysicalNodeExpr`), `src/plan/explain.cpp`, `cost_model_physical.cpp` (3), `runtime_filter_pushdown.cpp` (trace ONLY `group_key` slots, NEVER `bucket` or gapfilled slots!), `physical_optimizer.cpp` (`MarkSubtreePreserveOrder`), `pipeline_builder.cpp`, `pipeline_builder_analytics.cpp`, `aqe_safety_gates.cpp`.

### 5.3 Exact Bound Resolution for `time_bucket_gapfill`

1. **Explicit Arguments**:
   - `time_bucket_gapfill(width, ts, start, finish)` (or named `start => ..., finish => ...`, plus optional `origin =>`, `offset =>`, `timezone =>`).
   - `start` and `finish` may be arbitrary constant or parameter expressions (`BoundConstantExpr` / `BoundParamExpr`, evaluated once at operator initialization via `ExprEvaluator` so `PREPARE`/`EXECUTE` works cleanly!).
2. **Automatic Inference from `WHERE` (when `start` / `finish` omitted)**:
   - Walks top-level `AND` conjuncts of `WHERE` looking for `ts >= L` / `ts > L` / `L <= ts` / `L < ts` (lower bound `start_expr`, setting `start_exclusive = true` for strict `>`) and `ts < U` / `ts <= U` / `U > ts` / `U >= ts` (upper bound `finish_expr`, setting `finish_inclusive = true` for `<=`), including `BETWEEN` bounds.
   - Because `start_exclusive` and `finish_inclusive` are carried on `GapfillGridSpec` -> `LogicalGapfillNode` -> `PhysicalGapfillNode` and applied at **runtime** after evaluating `start_expr` / `finish_expr`, `WHERE ts > $1 AND ts <= $2` works identically for constants AND prepared-statement parameters!
   - Runtime boundary normalization:
     - If `start_exclusive`: increment `start` by `+1` (1 microsecond for `TIMESTAMP`/`TIMESTAMPTZ`, `+1` for `INT8`; if `start == INT64_MAX`, emit 0 rows cleanly).
     - `aligned_start_pos = LocateBucket(start, grid)`.
     - If `finish_inclusive`: `finish_limit = BucketStartAtIndex(LocateBucket(finish, grid).bucket_index + 1, grid)` so bucket `Floor(finish)` IS included!
   - If either `start` or `finish` cannot be determined -> fail at bind time with `SqlState::INVALID_PARAMETER_VALUE` (`22023`: `"time_bucket_gapfill requires explicit start/finish arguments or WHERE bounds on the time column"`).
3. **Runtime Validation (at `PhysicalGapfillOperator` init / first call)**:
   - Evaluate `start`, `finish`, `width`, `origin`, `offset`, `timezone`.
   - If `width` is `NULL` -> emit 0 rows; if `width <= 0` or invalid -> `22023`.
   - If `start` or `finish` is `NULL` or `start >= finish_limit` -> emit 0 rows cleanly.
   - Compute total bucket count `N` from `aligned_start_pos.bucket_index` to exclusive `finish_limit` (using exact bucket-index difference for both fixed and calendar strides!).
   - If `N > exec_ctx->config.max_gapfill_buckets` -> return `Status::Errorf(SqlState::PROGRAM_LIMIT_EXCEEDED, "time_bucket_gapfill exceeds rocksql.max_gapfill_buckets ({})", limit)` (`54000`).

### 5.4 O(1)-RAM Lazy Streaming Algorithm (`PhysicalGapfillOperator`)

`PhysicalGapfillOperator` runs serially (`out.must_run_serial = true`), maintaining an explicit `size_t in_cursor_ = 0` into the current `DataChunk` across `OperatorResult::HAVE_MORE_OUTPUT` resumes (since `PipelineDriver::StepChunk` re-passes the **exact same** `input` `DataChunk` whenever an operator returns `HAVE_MORE_OUTPUT`!), resetting `in_cursor_ = 0` only when returning `NEED_MORE_INPUT`.

Each group `G = (group_key_0, ..., group_key_{k-1})` is processed strictly in ascending `bucket_index` order (`int64_t next_bucket_idx` stepped via `BucketStartAtIndex(next_bucket_idx, grid)`):

1. **Fast Path (Zero `INTERPOLATE` columns — pure gapfill and/or `LOCF`)**:
   - Maintains `cur_group_keys`, `next_bucket_idx = start_bucket_idx`, and `locf_last_vals[m]`.
   - For each input row at `in_cursor_` (evaluating each `fill_spec.input_expr` on the observed input chunk):
     - If `in_group != cur_group_keys`: emit trailing gap buckets `[next_bucket_idx, end_bucket_idx)` for `cur_group_keys` (returning `HAVE_MORE_OUTPUT` as soon as `out_chunk->size() == kStandardVectorSize`, without advancing `in_cursor_`!), then reset state for `in_group`.
     - Skip any input row with `in_bucket < aligned_start` or `in_bucket >= finish_limit` (defensive guard when `WHERE` bounds are looser than explicit `start`/`finish`).
     - Emit synthetic gap buckets `[next_bucket_idx, in_bucket_idx)` using `locf_last_vals` (for `LOCF` cols) and `NULL` (for raw aggregate / `NONE` cols) — yielding `HAVE_MORE_OUTPUT` at `kStandardVectorSize` (without advancing `in_cursor_`!) and checking `exec_ctx->CheckCancelled()` on every chunk.
     - Emit the observed row at `in_bucket_idx` (updating `locf_last_vals` for non-NULL values; if an observed `LOCF` col is `NULL` and `treat_null_as_missing == true`, substitute `locf_last_vals`), advance `next_bucket_idx = in_bucket_idx + 1`, and advance `++in_cursor_`.
   - On `Drain()`:
     - If any group is open, emit trailing gap buckets `[next_bucket_idx, end_bucket_idx)` in `kStandardVectorSize` chunks (returning `HAVE_MORE_OUTPUT` until complete, then `FINISHED`).
     - If ZERO input rows ever arrived AND `group_key_slots.empty()` (global ungrouped gapfill): emit the full `[start_bucket_idx, end_bucket_idx)` empty-bucket sequence in `kStandardVectorSize` chunks!
2. **Interpolation Path (`>= 1` `INTERPOLATE` column)**:
   - **NEVER buffers synthetic missing buckets!**
   - Maintains per-group:
     - `next_bucket_idx = start_bucket_idx`
     - For each `INTERPOLATE` column `c`: `prev_anchor[c] = (t_prev, v_prev)` (optional) and `next_anchor[c] = (t_next, v_next)` (optional)
     - `std::deque<ObservedRow> pending_observed_` holding ONLY actual observed input rows awaiting a right-side non-NULL anchor (tracked under `OperatorMemoryPool` — bounded by actual input rows in the group, NOT synthetic gap count!).
   - Whenever all `INTERPOLATE` columns either have a resolved `next_anchor` ahead of `next_bucket_idx` OR have no `prev_anchor` yet (leading `NULL`s) OR the group has ended (trailing `NULL`s):
     - Lazily advance `next_bucket_idx` up to `kStandardVectorSize` rows:
       - If `!pending_observed_.empty() && next_bucket_idx == pending_observed_.front().bucket_idx`: emit the observed row (popping it, releasing `OperatorMemoryPool` bytes, updating `LOCF` & `prev_anchor` where non-NULL, and scanning `pending_observed_` for the next non-NULL `next_anchor`).
       - Else: synthesize the missing bucket row in O(1) RAM on the fly, computing linear interpolation in `double` using `static_cast<double>(static_cast<__int128>(t) - static_cast<__int128>(t_prev)) / static_cast<double>(static_cast<__int128>(t_next) - static_cast<__int128>(t_prev))` (zero signed-overflow UB!) and converting back to the column's exact SQL type (`INT2`/`INT4`/`INT8` via clamped `std::llround`, `FLOAT4`/`FLOAT8` direct, `NUMERIC` rounded to column scale).
     - Return `HAVE_MORE_OUTPUT` as soon as `out_chunk` reaches `kStandardVectorSize`!
   - **Memory guarantee**: Even a query spanning 1,000,000 missing 1-second buckets between just 2 observed points holds **only 2 `ObservedRow`s in RAM**!

### 5.5 `EXPLAIN (ANALYZE)` & Plan Formatting

In **`src/plan/explain.cpp`**:
- Format `PhysicalPlanKind::GAPFILL` cleanly as:
  ```
  Gapfill (bucket=b, width=5 minutes, groups=[device_id], locf=[t_locf], interpolate=[p_interp]) (cost=... rows=...) (actual rows=... time=...ms)
  ```
- Report `OperatorTelemetry` (`actual rows`, `time`, `memory` peak bytes from `OperatorMemoryPool`) uniformly with all other operators.

---

## 6. Configuration & GUC Surface

- **`src/common/base/config.hpp`**:
  - `kDefaultMaxGapfillBuckets = 1'000'000ULL`, `kMinMaxGapfillBuckets = 1ULL`, `kMaxMaxGapfillBuckets = 100'000'000ULL`.
  - Add `uint64_t max_gapfill_buckets = kDefaultMaxGapfillBuckets;` to `DbConfig`.
- **`src/execution/exec_context.hpp`**:
  - Add `uint64_t max_gapfill_buckets = kDefaultMaxGapfillBuckets;` to `QueryConfig`.
- **`src/server/session_config.hpp`, `src/server/guc_registry.cpp`, `src/server/session.cpp`**:
  - Register `rocksql.max_gapfill_buckets` (`SET` / `SET LOCAL` / `SHOW` / `RESET`), clamped in `Database::Open()` and propagated into `ExecContext::config` inside `Session::BuildExecContext` (`src/server/session.cpp:218`).

---

## 7. Verification & Regression Test Strategy

1. **Unit Tests (`rocksql_frontend_opt_tests`, `rocksql_execution_tests`, `rocksql_engine_unit_tests`)**:
   - `TimeBucketMathTest`: fixed strides, negative timestamps `< origin`, `INT64_MIN`/`MAX` overflow checks, calendar months with arbitrary `origin` (Jan 31 -> Feb 28 -> Mar 31, leap years) and `offset` (`'1 month'` + `'30 days'`), sub-day `timezone` `22023` rejection, DST spring-forward/fall-back & half-hour/45-minute named timezones (`Asia/Kolkata`, `America/New_York`), `LocateBucket`, `BucketStartAtIndex`, `CeilToBucketGrid`.
   - `TimeSeriesFunctionsTest`: named-arg parser & `arg_permutation` (mixed positional+named, out-of-order named, positional-after-named `42601`, unknown/duplicate name `42883`/`42601`, non-opt-in `0A000`, `struct_pack` regression), temporal `generate_series` (positive/negative/zero step `22023` while preserving integer `step == 0` `22003`, calendar months without day-31 drift, DST, `HintGenerateSeries` untyped literals), `date_bin`, all `time_bucket` 2/3/4-arg & named-arg overloads, `first`/`last`/`arg_min`/`arg_max` (NULL key skipping, NULL value preservation, `NUMERIC(0,0)` normalization, dynamic `TEXT` key memory tracking, parallel `Combine` & spill `Serialize`/`Deserialize`), `counter_delta` & `rate` (normal monotonic, multiple resets, `NaN`/`±Inf`, parallel tie-breaking, rolling window frame `const`-safety, wide-span `__int128` UBSan safety), `lttb` (triangle selection accuracy, `resolution == 2`, conflict `22023`, `NaN`/`±Inf` `22023`, `Combine`/`Serialize`/`Deserialize`, `TIMESTAMPTZ` formatting with `spec.timezone`).
   - `TimeBucketPushdownTest`: single-table `Filter(Get)`, `JOIN`, `HAVING`, unaligned `= C -> FALSE` (Case A) vs conservative non-`FALSE` ±26h padding (Case B DST), calendar month + `offset` zero false pruning, overflow safety, and 1-pass Stage 2 convergence (zero `OPT_NON_CONVERGE`).
2. **Integration Tests (`tests/integration/timeseries_stage3a_test.cpp`)**:
   - **End-to-End Partition + PAX ZoneMap Pruning**: 12-month `APPEND_ONLY USING pax` partitioned table with `columnar_order_by = 'ts, device_id'`; verify `EXPLAIN (ANALYZE)` prunes 11/12 partitions AND skips PAX Mini-Blocks when querying `WHERE time_bucket('15 minutes', ts) >= ... AND time_bucket('15 minutes', ts) < ...`.
   - **Gapfill Oracle Equivalence & Optimizer Correctness**:
     - Multi-device `time_bucket_gapfill` + `locf` (both before & after `time_bucket_gapfill` in `SELECT`, compound `locf(AVG(a) / NULLIF(COUNT(b), 0))`) + `interpolate` (`INT8`, `FLOAT8`, `NUMERIC`) + `COALESCE(COUNT(*), 0)` (explicitly verifying `COUNT(*)` is `NULL` on synthetic rows and NOT mis-folded by `ConstraintRewrites`!) + `HAVING` + `ORDER BY` (confirming redundant outer `Sort` elimination via `EXPLAIN` with nullable `device_id`!) compared row-for-row against a reference SQL `generate_series` + `LEFT JOIN` oracle.
     - Edge cases: ungrouped empty input (`known_empty == false`), single-row groups, leading/interior/trailing NULLs, `treat_null_as_missing = false`, sparse 100K-bucket gaps under tight `work_mem`, `max_gapfill_buckets` `54000` limit enforcement, `PREPARE`/`EXECUTE` with `WHERE ts > $1 AND ts <= $2`, and `GROUPING SETS` / missing-`GROUP BY` `0A000` rejection.
3. **Triple-Sanitizer & Firewall Gate**:
   - Default + ASan+UBSan (`ASAN_OPTIONS=detect_container_overflow=0`) + TSan + `python3 scripts/check_layer_deps.py` exit 0.
