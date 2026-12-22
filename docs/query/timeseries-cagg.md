# Time-Series Analytics & Continuous Aggregates

RockSQL provides an integrated, PostgreSQL- and TimescaleDB-compatible time-series stack layered directly on top of [Declarative Partitioning](../storage/partitioning.md) and [Three-Mode PAX v2 Columnar Storage](../indexes/columnar-pax.md):

1. **SQL Time-Series Primitives & Monotonic Pruning** — General PostgreSQL named arguments (`=>` / `:=`), temporal `generate_series`, shared `time_bucket_math`, `date_bin` / `time_bucket`, and pre-pushdown `DeriveTimeBucketRangeConjuncts` range derivation.
2. **Time-Ordered & Counter Aggregates** — `first` / `arg_min`, `last` / `arg_max`, `counter_delta`, `rate`, and `lttb` visual downsampling with vectorized batches, parallel `Combine`, and spill-safe serialization.
3. **O(1)-RAM Streaming `PhysicalGapfillNode`** — `time_bucket_gapfill`, `locf`, and `interpolate` bounded by `rocksql.max_gapfill_buckets` (`54000`).
4. **PAX v2 Time-Series Codecs** — Lossless bit-exact `DELTA_OF_DELTA` (`5`), `ALP` (`6`), and `CHIMP128` (`7`) encodings inside `src/columnar/` (see [PAX Columnar Storage](../indexes/columnar-pax.md)).
5. **Incremental Continuous Aggregates** — Standard PostgreSQL `CREATE MATERIALIZED VIEW ... WITH (continuous = on, ...)` backed by hidden keyless `TIERED` range-partitioned tables in `pg_rocksql_internal`, universal `cf_sys` dirty tracking across all three commit paths, `realtime = on` fusion with dead-branch folding, chunked `REPEATABLE READ` refreshes via `ContinuousAggManager`, raw-TTL clamping, and `SIGKILL` crash safety.

Related documentation:
- [Declarative Partitioning & Lifecycle](../storage/partitioning.md)
- [Native PAX Columnar Storage (`DELTA_OF_DELTA`, `ALP`, `CHIMP128`)](../indexes/columnar-pax.md)
- [Query Optimizer](./optimizer.md)
- [Vectorized Execution Engine](./execution-engine.md)
- [SQL Reference](./sql-reference.md)
- [Transactions, MVCC & Recovery](../storage/transactions.md)
- [Hands-On Example (`18_timeseries_analytics_and_cagg.sql`)](../../examples/18_timeseries_analytics_and_cagg.sql)

---

## 1. Named Arguments, Temporal `generate_series` & Bucketing Math

### 1.1 General Named Function Arguments

`src/parser/parse_expr.cpp` accepts PostgreSQL named arguments (`=>` and `:=`, allowing a positional prefix followed by named arguments; positional after named fails with `42601`). Functions opt in individually via `ScalarFunction::accepts_named_args` (including `struct_pack`, `date_bin`, `time_bucket`, `time_bucket_gapfill`, and `locf`; non-opt-in functions reject named args with `0A000`). Resolvers return `FunctionBindResult::arg_permutation` so `BindAndResolveScalar` reorders `bound_args` into canonical slot order after argument casting. Unknown names fail with `42883`, and duplicate or colliding positional/named slots fail with `42601`.

### 1.2 Temporal `generate_series` (`src/function/builtins/table.cpp`)

- **Signatures**:
  - `generate_series(start TIMESTAMP, stop TIMESTAMP, step INTERVAL) -> SETOF TIMESTAMP`
  - `generate_series(start TIMESTAMPTZ, stop TIMESTAMPTZ, step INTERVAL) -> SETOF TIMESTAMPTZ`
- **Type hinting (`HintGenerateSeries`)**: Avoids coercing untyped literal/parameter arg `0` to `INT4`; propagates temporal type from arg `0` to arg `1` and hints `INTERVAL` for arg `2`. Missing step on temporal bounds fails with `42883`.
- **Zero-step & precision invariants**:
  - Temporal steps that produce `AddInterval(start, step) == start` (including `0` or canceling mixed intervals) fail with `22023` (`INVALID_PARAMETER_VALUE`); integer `step == 0` preserves `22003` (`NUMERIC_OUT_OF_RANGE`) compatibility.
  - Scales exact integer `PgInterval{months * k, days * k, usecs * k}` from `origin_start_usecs` via `datetime_utils::AddIntervalToTimestamp{,Tz}` (`src/common/types/value.hpp`, never private `datetime_internal.hpp`) with `__builtin_mul_overflow` checks (`22003`), preventing day-31 drift (`Jan 31 + 1m = Feb 28`, `Jan 31 + 2m = Mar 31`).
  - Uses a direct checked `int64_t` addition fast path when `months == 0` and the timezone is fixed or `TIMESTAMP`.

### 1.3 Shared Bucketing Math (`src/common/types/time_bucket_math.{hpp,cpp}`)

Scalar evaluation (`datetime.cpp`), optimizer pushdown (`time_bucket_pushdown.cpp`), streaming gapfill (`gapfill.cpp`), and background CAGG refreshes (`continuous_agg_manager.cpp`) share a single pure math layer in `rocksql_common`:

- **Default Monday epoch**: `kDefaultBucketOriginUsecs = 2 * kUsecsPerDay` (`2000-01-03 00:00:00`, UTC for `TIMESTAMPTZ` so 2-arg `time_bucket` is strictly `IMMUTABLE` and CAGG-eligible); `0` for `INT8`.
- **`BucketStride` & `BucketGridSpec`**:
  - `ValidateBucketInterval(width, allow_months, has_timezone)`: Rejects `<= 0` and mixed strides (`months != 0 && (days != 0 || usecs != 0)`) with `22023`. When `has_timezone == true`, rejects sub-day fixed strides (`< 24h`) with `22023` to prevent DST fall-back fold inversions.
  - `ValidateBucketOffset(offset)`: Rejects `months != 0` (`22023`) and converts `days * kUsecsPerDay + usecs` with overflow checks.
- **Exact grid operations** (always anchored from `grid.origin_usecs`, never iteratively from a clamped Feb-28 timestamp):
  - `LocateBucket(val, grid) -> {bucket_index, bucket_start}`
  - `FloorBucket(val, grid) -> bucket_start`
  - `BucketStartAtIndex(bucket_index, grid) -> bucket_start`
  - `AdvanceBucket(bucket_start, grid, delta)`
  - `CeilToBucketGrid(val, grid) -> bucket_start`
  - `FloorIntBucket(val, stride, offset = 0)`

### 1.4 `date_bin` & `time_bucket` Signatures (`src/function/builtins/datetime.cpp`)

| Function | Signatures & Named Parameters | Notes |
| :--- | :--- | :--- |
| **`date_bin`** | `(INTERVAL, TIMESTAMP, TIMESTAMP) -> TIMESTAMP`<br>`(INTERVAL, TIMESTAMPTZ, TIMESTAMPTZ) -> TIMESTAMPTZ`<br>Names: `stride`, `source`, `origin` | `IMMUTABLE`, PG 14+ Euclidean floor division (`allow_months = false`; `months != 0` fails with `22023`). |
| **`time_bucket`** (2-arg) | `(INTERVAL, TIMESTAMP) -> TIMESTAMP`<br>`(INTERVAL, TIMESTAMPTZ) -> TIMESTAMPTZ`<br>`(INT8, INT8) -> INT8` | `IMMUTABLE`; Monday epoch (UTC for `TIMESTAMPTZ`), `0` for `INT8`. |
| **`time_bucket`** (3-arg) | `(INTERVAL, TIMESTAMP, TIMESTAMP /*origin*/)`<br>`(INTERVAL, TIMESTAMP, INTERVAL /*offset*/)`<br>`(INTERVAL, TIMESTAMPTZ, TIMESTAMPTZ /*origin*/)`<br>`(INTERVAL, TIMESTAMPTZ, INTERVAL /*offset*/)`<br>`(INTERVAL, TIMESTAMPTZ, TEXT /*timezone*/)`<br>`(INT8, INT8, INT8 /*offset*/)` | An uncast string literal as the 3rd arg of `time_bucket(INTERVAL, TIMESTAMPTZ, '...')` binds as `TEXT` (`timezone`), matching TimescaleDB; typed `TIMESTAMPTZ` / `INTERVAL` bind to `origin` / `offset`. Combining `timezone` with `origin` or `offset` fails with `22023`. |
| **`time_bucket`** (4-arg) | `(INTERVAL, TIMESTAMP, TIMESTAMP /*origin*/, INTERVAL /*offset*/)`<br>`(INTERVAL, TIMESTAMPTZ, TIMESTAMPTZ /*origin*/, INTERVAL /*offset*/)`<br>Names: `bucket_width`, `ts`, `origin`, `offset`, `timezone` | Arbitrary origin + offset; supports both fixed strides and pure calendar months (`months > 0, days == 0, usecs == 0`). |

---

## 2. Monotonic Range Pushdown (`DeriveTimeBucketRangeConjuncts`)

`src/optimizer/rewrites/time_bucket_pushdown.{hpp,cpp}` runs inside `Optimizer::Optimize` (`RunStage2RewriteIteration`) gated on `has_filter` — **strictly before** both `PushDownPredicatesInPlan` and `PrunePartitionsInPlan`:

- Single-table `Filter -> Get` queries derive fault-free `col <op> bound` conjuncts even when `PushDownPredicatesInPlan` skips (`has_non_get_filter == false`), firing both static/dynamic Partition Pruning and PAX ZoneMap pruning.
- In joins, `HAVING` (pushed below `LogicalAggregate` onto the `GROUP BY` key), and Continuous Aggregate `UNION ALL` views, the derived pure `col` bounds bypass `SCALAR_FUNC`'s `kExprPropMayFaultCore` barrier and push freely down to scans.
- Every derived conjunct is deduplicated via `BoundExprEquals` before setting `*changed = true`, guaranteeing 1-pass Stage 2 convergence with zero `OPT_NON_CONVERGE`.

Let `pos = LocateBucket(C, grid)`, `f = pos.bucket_start`, `f_next = BucketStartAtIndex(pos.bucket_index + 1, grid)`, and `c = (f == C) ? C : f_next`:

| Predicate | Fixed / Integer / UTC-Calendar / Fixed-TZ Stride | DST-Varying Named Timezone |
| :--- | :--- | :--- |
| `fn(W, col, ...) = C` | `FALSE` if `f != C`; else `col >= C AND col < f_next` | Never emits `FALSE`; pads lower bound `-26h` and upper bound `+26h` |
| `fn(W, col, ...) >= C` | `col >= c` | `col >= c - 26h` (overflow-guarded) |
| `fn(W, col, ...) > C` | `col >= f_next` | `col >= f_next - 26h` |
| `fn(W, col, ...) <= C` | `col < f_next` | `col < f_next + 26h` |
| `fn(W, col, ...) < C` | `col < c` | `col < c + 26h` |

Any `NULL`, non-constant parameter (`$1`), invalid width, or arithmetic overflow skips derivation silently so the original predicate still evaluates with exact runtime error semantics.

---

## 3. Time-Series Aggregate Functions (`src/function/builtins/agg_timeseries.cpp`)

All 5 aggregates (7 SQL names with aliases) support `FILTER (WHERE ...)`, parallel `HashAgg` `Combine`, and `SpillEngine` `Serialize`/`Deserialize`. `SpecNeedsDynamicBytesTracking` (`src/function/aggregate_function.hpp`) inspects both `return_type` and `arg_types` for `BOUNDED_PER_GROUP` so dynamic sort keys (e.g., `first(INT8, TEXT)`) are accurately tracked in `OperatorMemoryPool`.

| Aggregate (Alias) | Signature | Growth Kind | Semantics & Implementation Notes |
| :--- | :--- | :--- | :--- |
| **`first(val, ts)`** (`arg_min`) | `(ANY, ORDERABLE) -> typeof(val)` | `BOUNDED_PER_GROUP` | Skips `key IS NULL`; picks minimum `key`, preserving `val IS NULL` when attached to the winning key. Includes unboxed primitive batch fast path (`FLOAT8`/`INT8`/`INT4` × `TIMESTAMPTZ`/`TIMESTAMP`/`INT8`). |
| **`last(val, ts)`** (`arg_max`) | `(ANY, ORDERABLE) -> typeof(val)` | `BOUNDED_PER_GROUP` | Symmetric maximum-`key` selection. |
| **`counter_delta(val, ts)`** | `(numeric->FLOAT8, TIMESTAMP[TZ]\|INT8) -> FLOAT8` | `UNBOUNDED_PER_ROW` | Collects non-NULL `(ts, val)` pairs; non-finite input latches `saw_non_finite -> NaN`. `const`-safe `Finalize` sorts a local copy by `(ts ASC, val ASC)` and sums `v[i] - v[i-1]` when `>=`, or `max(0.0, v[i])` on counter reset. Returns `NULL` for `0` points and `0.0` for `1` point. |
| **`rate(val, ts)`** | `(numeric->FLOAT8, TIMESTAMP[TZ]\|INT8) -> FLOAT8` | `UNBOUNDED_PER_ROW` | `counter_delta / elapsed`, where `elapsed = (max_ts - min_ts)` computed via `Int128` (in seconds for temporal types, raw units for `INT8`). Returns `NULL` if `< 2` points or `span <= 0`. |
| **`lttb(ts, val, resolution)`** | `(TIMESTAMP[TZ]\|INT8, numeric->FLOAT8, INT4) -> JSONB` | `UNBOUNDED_PER_ROW` | Largest-Triangle-Three-Buckets downsampling preserving first/last points (`resolution` in `[2, 100000]`, must be constant per group -> `22023`; `NaN`/`±Inf` rejected with `22023`). Returns a `JSONB` array of `[ts, val]` pairs (`TIMESTAMPTZ` formatted in `spec.timezone`). |

---

## 4. Streaming `PhysicalGapfillNode` (`time_bucket_gapfill`, `locf`, `interpolate`)

### 4.1 Binding & Optimizer Contracts

- **`time_bucket_gapfill(width, ts[, start, finish])`** (positional or named `bucket_width`, `ts`, `start`, `finish`, `origin`, `offset`, `timezone`):
  - At most one distinct gapfill spec per `SELECT` block (`0A000` otherwise); must appear in `GROUP BY` and cannot combine with `GROUPING SETS`/`ROLLUP`/`CUBE` (`0A000`).
  - `[start, finish)` bounds come from explicit 3rd/4th arguments (constants or `$n` params) or top-level `WHERE` conjuncts on `ts` (`start_exclusive` for `>`, `finish_inclusive` for `<=`); missing bounds fail with `22023`.
  - Output bucket count per group is capped by session GUC **`rocksql.max_gapfill_buckets`** (`USERSET`, default `1,000,000`, range `[1, 100,000,000]`; breach returns `54000 PROGRAM_LIMIT_EXCEEDED`).
- **`locf(expr[, treat_null_as_missing BOOL])`** (`treat_null_as_missing` defaults `true`) and **`interpolate(expr)`** (numeric input, preserves exact input SQL type):
  - Valid strictly as post-aggregation wrappers in a `time_bucket_gapfill` query (`0A000` elsewhere or if nested inside aggregates/windows/gapfill).
- **Optimizer safety & order propagation**:
  - `LogicalPlanner` (`src/optimizer/logical_planner_gapfill.cpp`) places `LogicalGapfillNode` over `LogicalAggregate` using stable `ColumnBinding`s and places `HAVING` strictly **above** `LogicalGapfillNode`.
  - `LogicalPropertyDeriver`: Drops non-key child bindings (including `COUNT(*)`, which is `NULL` on synthetic gap rows!) from `non_null_bindings`, preventing `COALESCE(COUNT(*), 0)` mis-folding; sets `known_empty = max_one_row = false` when `group_key_bindings` is empty.
  - `PredicatePushdown` & `RuntimeFilter`: Only predicates/filters strictly referencing `group_key_bindings` push below `LogicalGapfillNode`.
  - `PhysicalOptimizer`: Requires child sorted by `(group_key_cols, bucket_col ASC NULLS LAST)` (aligning prefix direction/nulls with incoming `required_order`) and publishes that exact output `OrderSpec`, eliminating redundant outer `Sort`s.

### 4.2 O(1)-RAM Lazy Execution (`src/execution/operators/gapfill.{hpp,cpp}`)

`PhysicalGapfillOperator` runs serially (`must_run_serial = true`, `SupportsParallel() == false`, `IsNonExpanding() == false`), emitting `kStandardVectorSize` (`1,024`-row) chunks via `HAVE_MORE_OUTPUT` and checking `exec_ctx->CheckCancelled()` on every chunk:

- **Fast path (no `INTERPOLATE` columns)**: Holds only `cur_group_keys`, `next_bucket_idx`, and one `Value` per `LOCF` column — strictly **O(1) RAM**.
- **Interpolation path (`>= 1` `INTERPOLATE` column)**: Never buffers synthetic gap rows. Buffers strictly observed input rows awaiting a right-side non-NULL anchor inside `std::deque<ObservedRow> pending_observed_` tracked by `OperatorMemoryPool` (e.g., 1,000,000 missing 1-second buckets between 2 observations hold only 2 rows in RAM). Linear interpolation uses `Int128` timestamp spans (`(t - t_prev) / (t_next - t_prev)`) with clamped `std::llround` for integer targets and scale rounding for `NUMERIC`.
- **Global gapfill (0 group keys) on empty input**: `Drain()` emits the complete `[aligned_start, finish)` sequence with `NULL` aggregates.
- **`EXPLAIN` format**: `Gapfill (bucket=..., width=..., groups=[...], locf=[...], interpolate=[...])`.

---

## 5. PAX v2 Time-Series Codecs Pointer

RockSQL's `PAX` v2 columnar format (`kPaxFormatVersion = 2`, `src/columnar/pax_ts_codecs.{hpp,cpp}`) adds three bit-exact lossless codecs enabled globally via `GLOBAL_ADMIN` GUC `rocksql.pax_enable_ts_codecs` (default `true`, backed by `GlobalRuntimeConfig`):

- **`DELTA_OF_DELTA (5)`** — unsigned 64-bit 2nd-order deltas + ZigZag + BitPack for integer, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, and `_commit_ts` columns (17 bytes total for constant-cadence 4,096-row Mini-Blocks).
- **`ALP (6)`** — SIGMOD 2024 Adaptive Lossless Floating-Point for `FLOAT8` (up to 15% raw-bit exceptions, single shared inline `DecodeAlpDouble`).
- **`CHIMP128 (7)`** — VLDB 2022 128-slot ring-buffer XOR for high-precision/noisy `FLOAT8`.

See [Native PAX Columnar Storage — Adaptive Encodings & Time-Series Codecs](../indexes/columnar-pax.md) for wire layouts, byte-cost selection thresholds, and `pg_catalog.rocksql_pax_encoding_stats` (11 columns).

---

## 6. Continuous Aggregates (Incremental Rollup Materialized Views)

### 6.1 SQL DDL & Transaction-Block Rules (`parse_ddl_matview.cpp`, `bind_ddl_matview.cpp`)

```sql
CREATE MATERIALIZED VIEW [IF NOT EXISTS] [schema.]mv_name [(col_aliases...)]
WITH (
  continuous          = on,             -- Required in 0.2.0 (`off`/omitted -> 0A000)
  refresh_interval    = '5 minutes',    -- Fixed interval >= 0 ('0' disables bg refresh)
  refresh_lag         = '1 minute',     -- Default '1 minute' (temporal) / '0' (INT8)
  realtime            = on,             -- Fuse history + live tail (default on)
  partition_interval  = '1 day',        -- Immutable backing TIERED stride (multiple of bucket_width)
  columnar_tier_after = '7 days',       -- Optional temporal hot->cold PAX seal on backing table
  retention           = '365 days'      -- Optional temporal TTL on backing table
) AS
SELECT time_bucket('1 hour', ts) AS bucket, device_id, COUNT(*), AVG(temp_c)
FROM sensor_readings
GROUP BY 1, 2
[WITH [NO] DATA];

REFRESH MATERIALIZED VIEW [CONCURRENTLY] [schema.]mv_name [WITH [NO] DATA];
ALTER MATERIALIZED VIEW [IF EXISTS] [schema.]mv_name SET/RESET (...);
ALTER MATERIALIZED VIEW [IF EXISTS] [schema.]mv_name RENAME TO new_name;
DROP MATERIALIZED VIEW [IF EXISTS] [schema.]mv_name [CASCADE | RESTRICT];

-- Targeted manual window backfill (returns refreshed bucket count as INT8):
SELECT rocksql_refresh_continuous_aggregate(mv_name, window_start, window_end);
```

- **Transaction-block rules**: `WITH NO DATA`, `ALTER MATERIALIZED VIEW`, and `DROP MATERIALIZED VIEW` work inside `BEGIN ... COMMIT`. `CREATE ... [WITH DATA]`, `REFRESH MATERIALIZED VIEW`, and `rocksql_refresh_continuous_aggregate(...)` execute multi-chunk commits and reject explicit transactions with `25001` (`READ ONLY` with `25006`, parallel worker evaluation with `0A000`).
- **Defining query restrictions**: Single `SELECT` over one root base table (any storage mode: `NONE`, `REPLICA`, `TIERED`, `APPEND_ONLY`; child partitions rejected with `0A000`), exactly one `IMMUTABLE` `time_bucket`/`date_bin` over a `NOT NULL` `TIMESTAMP`/`TIMESTAMPTZ`/`INT8` column in `GROUP BY`, immutable `WHERE`, no `JOIN`/subqueries/`HAVING`/`DISTINCT`/`WINDOW`/`ORDER BY`/`LIMIT`/gapfill/volatile calls. All SQL aggregates are supported because refreshes recompute whole dirty buckets.
- **Dependency protection (`dep_source_col_ids`)**: Unreferenced `DROP COLUMN`/`ALTER TYPE` and `ADD COLUMN` succeed freely on `source_table`; mutating a referenced column, dropping `NOT NULL` on `ts_col`, renaming `source_table`/referenced column/schema, or `DROP TABLE ... RESTRICT` fail with `2BP01`. `DROP ... CASCADE` removes the CAGG, backing table, and `cf_sys` markers atomically.

### 6.2 Internal Backing Storage & Catalog Persistence

- **Pure POD specs**: `src/common/types/cagg_types.hpp` (`CaggBucketFuncKind`, `CaggBucketSpec`, `ContinuousAggPolicy`).
- **Catalog entry & key**: `MaterializedViewCatalogEntry` (`relkind = 'm'`, OID band `PgMatviewOid = 400_000_000 + mv_id`), persisted in `cf_meta` under `[0x03]['M'][matview_id: 4B BE]` via `src/catalog/catalog_codec_matview.cpp` and `src/catalog/catalog_ddl_matview.cpp` (IDs from `seq:next_matview_id`).
- **Hidden backing table (`pg_rocksql_internal.__cagg_<mv_id>`)**:
  - Lazily bootstrapped schema `pg_rocksql_internal` on the first `CREATE MATERIALIZED VIEW` inside its DDL transaction (hidden from user `pg_namespace`/`pg_class`; direct user access fails with `42501`).
  - Keyless (`has_hidden_rowid = true`, allowing nullable `GROUP BY` keys), `columnar_mode = 'tiered'`, `PARTITION BY RANGE (bucket)`, `columnar_order_by = 'bucket[, group_keys...]'`, `is_internal_backing = true` (inherited by auto-created child partitions).
  - `Database::GetPaxEncodingStats()` remaps backing tables back to user-facing `(mv.schema_name, mv.name)`.
- **Derived reverse index**: `CatalogSnapshot` builds `caggs_by_source_table_id` and `matview_by_backing_table_id` in memory — creating/dropping a CAGG never mutates `source_table`'s `cf_meta` row or `schema_epoch`, bumping only in-memory `table_epochs[source_table_id].cagg_epoch` (invalidating cached `DELETE` plans so `ts_col` is preserved and `pk_only_fast_path` is disabled).

### 6.3 Universal Crash-Safe Dirty Tracking (`cf_sys` & `TxnCaggDirtyTracker`)

- **Binary keys in `cf_sys`**:
  - Dirty marker (23B key + 17B LE payload): `"cagg_dirty:" + be32(cagg_id) + be64(commit_ts)` -> `[flags: 1B (0x01=full_resync)][min_ts: 8B LE][max_ts: 8B LE]`.
  - Raw-TTL watermark (22B key + 9B payload): `"ttl_dropped_upper:" + be32(parent_table_id)` -> `[type_tag: 1B][upper_bound: 8B LE]`, updated monotonically inside `PartitionLifecycleManager`'s expired-partition drop transactions.
- **Savepoint-aware `TxnCaggDirtyTracker` (`src/txn/txn_cagg_dirty_tracker.hpp`)**: Coalesces writes to at most **one** 40B `cf_sys` Put per committing transaction per `cagg_id`, unwinding cleanly on statement rollback and `ROLLBACK TO SAVEPOINT`.
- **Staged atomically in ALL 3 commit paths**:
  1. `ExecuteDmlGroupBatch` (`txn_commit_pipeline.cpp`, under savepoint before SSI validation).
  2. `ExecuteLargeTxnChunkedCommit` (`txn_commit_barrier.cpp`, strictly in `final_sys_batch`).
  3. `ExecuteBarrierDdlCommit` (`txn_commit_barrier.cpp`, plus explicit `TxnDdlJournal::sys_mutations_`).
- **Complete write-path coverage (`src/execution/operators/cagg_dirty_hook.hpp`)**: Resolves `ts_col_idx` by column name on every concrete table/partition (handling `ATTACH PARTITION` ordinal drift). Covers `PhysicalInsert` (incl. `ON CONFLICT DO UPDATE`), `AppendOnlyWriteBuffer` (`S_stage` + `DIRECT_PAX`), `PhysicalUpdate`, `PhysicalDelete`, `PhysicalPartitionUpdate`, `FkEnforcer` cascades, `ATTACH PARTITION`, and `TRUNCATE` (`full_resync` on root/standalone; bounded `[lo, hi - 1]` on a single `RANGE` child partition). Intentionally skips `DROP PARTITION` / `DETACH PARTITION` / TTL expiry so materialized rollups remain intact.

### 6.4 `realtime = on` Fusion, Dead-Branch Folding & `PlanCache`

- **Binder expansion (`src/binder/bind_from_join.cpp`)**:
  - `realtime = false`: reads `backing_table` directly (`55000` if `!is_populated`).
  - `realtime = true` & unpopulated: binds defining query live over `source_table`.
  - `realtime = true` & populated (`W = materialized_watermark`):
    ```sql
    SELECT ... FROM pg_rocksql_internal.__cagg_<mv_id> WHERE bucket < W
    UNION ALL
    <defining_query AND ts_col >= W>   -- DST zones pad ts_col >= W - 26h AND bucket >= W
    ```
- **Dead-branch elimination (`constant_folding.cpp`)**: Adds 3 algebraic rules (`Projection(Empty)`, grouped non-grouping-set `Aggregate(Empty)`, `UnionAll(Empty, Live) -> Live`) so `WHERE bucket < W` erases the raw live tail scan and `WHERE bucket >= W` erases the backing scan.
- **Targeted `PlanCacheManager` invalidation**: `PlanDependencySet` tracks `MatviewEpochDep{matview_id, schema_epoch, watermark_epoch}` alongside `source_table_id` and `backing_table_id`. `MatviewDiffersOnlyInWatermark` ensures refreshes bump **only** `mv.watermark_epoch` (leaving global `schema_ddl_epoch` and unrelated prepared plans untouched).

### 6.5 Chunked `ContinuousAggManager`, Background Scheduling & `SIGKILL` Recovery

`ContinuousAggManager` (`src/server/continuous_agg_manager.{hpp,cpp}`) implements `CaggRefreshProvider` (keeping `src/function/` decoupled from `server/`) and runs periodically as `MaintenanceTaskId::CAGG_REFRESH` on `ResourceScheduler::maint_coord_thread_` (`WorkloadTier::L2_OLAP`, governed by `GLOBAL_ADMIN` GUC **`rocksql.cagg_refresh_interval_ms`**, default `5000` ms, range `[0, 3600000]`, CLI `--cagg-refresh-interval-ms`):

- **Single-pass canonical refresh MDL** (strictly before `TxnManager::Begin()`): `SCHEMA(SHARE)` on all involved schemas, `(TABLE, mv)` in **`SHARE_UPDATE_EXCLUSIVE`** (serializes peer refreshes without blocking `SELECT`s), `source_table` + children in **`ACCESS_SHARE`** (never blocks writers), `backing_table` + children in **`ROW_EXCLUSIVE`** (compatible with autonomous auto-interval partition creation's `SHARE_UPDATE_EXCLUSIVE`).
- **Chunked atomic `REPEATABLE READ` protocol**:
  1. Snapshot `t_plan = txn_mgr->CurrentTimestamp()` and scan `cf_sys["cagg_dirty:<mv_id>:<cts>"]` strictly for `cts <= t_plan`.
  2. Compute `W_target` (background: `BucketFloor(now - lag)`; manual: uses `max(now, source_max_ts)` and advances past latest bucket when `lag == 0`).
  3. **TTL clamping**: Clip every window to `[max(lo, cutoff), min(hi, W_target))` where `cutoff = max(backing_retention_cutoff, source_ttl_cutoff)` (`ttl_dropped_upper:<source_tid>` + live `source_retention`), preventing late writes into expired raw days from overwriting preserved rollups. Markers strictly `>= W_target` remain intact for future refreshes.
  4. Partition clipped windows into chunks of at most **`kMaxBucketsPerChunk = 24`** buckets (aligned to backing `partition_interval`).
  5. Per chunk: open `REPEATABLE READ` txn (`read_ts >= t_plan`, pinned against MVCC GC), `DELETE` + `INSERT` `[c_lo, c_hi)` (on `full_resync` Chunk 0, wipe `>= cutoff` and advance watermark atomically to `c_0_hi` so readers never observe empty holes), update `materialized_watermark` (bumping only `watermark_epoch`), delete covered `cagg_dirty` markers (`cts <= t_plan` and `max_ts < W_target`) **strictly in the final covering chunk**, and commit atomically.
- **`SIGKILL` recovery**: Because each chunk's `DELETE` + `INSERT` + watermark update + covered `cagg_dirty` marker deletions commit in one atomic RocksDB `WriteBatch` (and `cagg_dirty` records are durable with source commits), a crash before refresh retains all dirty markers, a crash mid-chunk rolls back completely with zero partial/duplicate buckets, and a crash between chunks `k` and `k+1` recovers cleanly at `W = c_k_hi` and resumes remaining chunks idempotently.

### 6.6 Observability: `pg_catalog.rocksql_continuous_aggregates` (14 Columns)

Footer-only + `cf_sys` prefix-count telemetry (zero data-page I/O):

`schema_name (TEXT)`, `view_name (TEXT)`, `source_table (TEXT)`, `bucket_width (TEXT)`, `realtime (BOOL)`, `is_populated (BOOL)`, `materialized_watermark (TEXT)`, `pending_dirty_ranges (INT8)`, `refresh_interval_ms (INT8)`, `refresh_lag_ms (INT8)`, `last_refresh_commit_ts (INT8)`, `backing_partitions (INT8)`, `backing_pax_segments (INT8)`, `backing_pax_bytes (INT8)`.
