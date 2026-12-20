# Time-Series Stage 3C: Incremental Continuous Aggregates (Rollup Materialized Views) — Long-Term Architecture Design Specification

**Date:** 2026-12-20
**Status:** Builder-Checked (Ready for User Approval)
**Parent Architecture:** [2026-12-20-timeseries-stage-3-architecture-design.md](2026-12-20-timeseries-stage-3-architecture-design.md)
**Prerequisite Stages:** Stages 1A–1C (Declarative Partitioning, Pruning, Auto-Interval, TTL Retention), Stages 2A–2C (`columnar_order_by`, `PaxSegmentLedger`, `TIERED` Hot/Cold Storage, `APPEND_ONLY USING pax`), Stage 3A (`time_bucket`, `date_bin`, Monotonic Pruning Pushdown, `first`/`last`/`counter_delta`/`rate`, `PhysicalGapfillNode`), Stage 3B (`DELTA_OF_DELTA`/`ALP`/`CHIMP128` PAX Codecs)
**Target Location:** `docs/superpowers/specs/2026-12-20-timeseries-stage-3c-continuous-aggregates-design.md`

---

## 1. Intent, Context & Architectural Position

With Stages 1A–3B landed and verified, RockSQL now combines PostgreSQL declarative partitioning, three-mode columnar PAX storage (`REPLICA` / `TIERED` / `APPEND_ONLY`), native time-series SQL primitives (`time_bucket`, `first`/`last`, `PhysicalGapfillNode`), and lossless columnar time-series codecs (`DELTA_OF_DELTA`, `ALP`, `CHIMP128`).

**Stage 3C** completes the Level 1 + Level 2 + Three-Mode PAX time-series engine by introducing **Incremental Continuous Aggregates (Rollup Materialized Views)**:

- Standard PostgreSQL `CREATE MATERIALIZED VIEW ... WITH (continuous = on, ...)`, `REFRESH MATERIALIZED VIEW [CONCURRENTLY] ... [WITH [NO] DATA]`, `ALTER MATERIALIZED VIEW`, `DROP MATERIALIZED VIEW` (`pg_class.relkind = 'm'`), plus an explicit time-window backfill function `rocksql_refresh_continuous_aggregate(mv_name, window_start, window_end)`.
- Backed transparently by a hidden internal **`TIERED` range-partitioned table** inside reserved schema `pg_rocksql_internal` (`pg_rocksql_internal.__cagg_<mv_id>`), inheriting Stage 1C auto-interval partition creation, Stage 2B automatic hot-to-cold PAX sealing (`columnar_tier_after`), Stage 3B time-series codecs, and Stage 1C O(1) TTL `retention`.
- Universal, crash-safe dirty-bucket tracking (`cf_sys["cagg_dirty:*"]`) staged atomically across **all three commit paths** (`ExecuteDmlGroupBatch`, `ExecuteBarrierDdlCommit`, `ExecuteLargeTxnChunkedCommit`) and **all write paths** (Heap `INSERT`/`ON CONFLICT`/`UPDATE`/`DELETE`, `APPEND_ONLY` Direct-to-PAX & `S_stage`, partitioned cross-partition `UPDATE`, `FkEnforcer` cascades, `ATTACH PARTITION`, and `TRUNCATE`).
- Single-watermark **`realtime = on`** query fusion (`backing_table WHERE bucket < W UNION ALL source_table WHERE ts >= W`) with targeted `PlanCacheManager` `watermark_epoch` invalidation and dead-branch algebraic elimination in the optimizer.

### Goals

1. **Universal Source-Mode Compatibility**: Continuous Aggregates work identically over `NONE` (plain Heap), `REPLICA`, `TIERED`, and `APPEND_ONLY USING pax` base tables (both standalone and partitioned) with zero `ChangeStream` dependency.
2. **Exact SQL Aggregate Semantics Under Arbitrary Mutations**: Bucket-level recomputation in `REPEATABLE READ` chunks produces 100% exact results for ALL SQL aggregates (`COUNT`, `SUM`, `AVG`, `MIN`, `MAX`, `FIRST`, `LAST`, `ARG_MIN`, `ARG_MAX`, `STDDEV`, `COUNT(DISTINCT)`, `COUNTER_DELTA`, `RATE`, `FILTER`) across out-of-order late writes, `UPDATE`, `DELETE`, `ON CONFLICT DO UPDATE`, and `ATTACH PARTITION` with zero floating-point drift.
3. **Independent Raw vs. Rollup Lifecycles**: Raw data partitions can expire via Stage 1C TTL `retention` (e.g. 7 days) while historical rollups survive in `COLD` PAX for years (e.g. 365 days), protected by persisted raw-TTL upper-bound clamping (`cf_sys["ttl_dropped_upper:*"]`) against stray late writes.
4. **Zero-Stall Concurrency & `SIGKILL` Durability**: Background and manual refreshes never hold `Catalog` locks across query execution or I/O, never block OLTP `INSERT`s on the source table or `SELECT`s on the continuous aggregate, and survive `SIGKILL` at any point with zero lost dirty notifications and zero partial/duplicate buckets.

### Non-Goals (Explicitly Deferred)

- **Non-continuous static Materialized Views** (`CREATE MATERIALIZED VIEW` without `continuous = on`): Returns `0A000` (`FEATURE_NOT_SUPPORTED`) while sharing the exact `MaterializedViewCatalogEntry` (`relkind = 'm'`) catalog schema so static matviews can be layered cleanly later with zero on-disk migration.
- **Hierarchical / Stacked Continuous Aggregates** (a CAGG over another CAGG): Deferred beyond Stage 3C; Stage 3C requires a concrete or partitioned base table as the source relation.
- **Multi-table `JOIN`s, subqueries, `HAVING`, `DISTINCT`, `WINDOW`, `ORDER BY`, or `LIMIT`** inside a CAGG defining query: Rejected at bind time with `0A000`.
- **Real-time per-query dirty-hole patching (`ts < watermark`)**: Explicitly rejected in favor of strict single-watermark fusion (Decision 1 below).

### Anti-Goals (Hard Engine Invariants)

1. **Zero Compile-Firewall or TU-LOC Regressions** (`python3 scripts/check_layer_deps.py` MUST exit `0` with 0 cycles, 0 firewall violations, and 0 new `> 2,500`-LOC TU warnings):
   - `src/common/types/cagg_types.hpp` lives strictly in `common/types/` (zero loose root files in `src/common/`; `sizeof(LogicalType)` remains 24 bytes).
   - Matview parser logic splits into **`src/parser/parse_ddl_matview.cpp`** (`parse_ddl.cpp` is 2,362 LOC and stays `< 2,500`).
   - Matview protobuf codec splits into **`src/catalog/catalog_codec_matview.cpp`** (added to `PROTOBUF_CPP_ALLOWLIST` and `catalog_codec_internal.hpp` Rule 2ac regex; `catalog_codec.cpp` is not grown further).
   - Matview catalog DDL splits into **`src/catalog/catalog_ddl_matview.cpp`** (added to `catalog_store_internal.hpp` Rule 2ac regex).
   - DML dirty tracking shares ultra-thin **`src/execution/operators/cagg_dirty_hook.hpp`** (zero `rocks_engine.hpp`/`server/`/`optimizer/` includes; keeps `insert.cpp` strictly `<= 2,500` LOC — currently 2,492 LOC — by extracting any verbose helper out of `insert.cpp` if needed).
   - `src/txn/txn_cagg_dirty_tracker.hpp` stays strictly inside `src/txn/` (zero `catalog/`/`execution/`/`server/` includes). `continuous_agg_manager.hpp` forward-declares `Transaction` so `txn/txn.hpp` fan-in stays `<= 20.0%` (currently 19.0%).
   - `rocksql_refresh_continuous_aggregate` uses an abstract **`CaggRefreshProvider`** interface in `src/function/` (mirroring `GraphQueryProvider`) so `src/function/` has zero `server/`/`execution/`/`txn/` includes.
2. **Global Lock-Hierarchy DAG Integrity**:
   - Materialized views share **`MdlObjectDomain::TABLE`** (`LockResourceKind::RELATION`) with tables and views.
   - Every refresh chunk acquires **all** MDL targets (`SCHEMA`, `mv`, `source_table` + children, `backing_table` + children) in **one** canonical `AcquireClosureMdl` pass strictly BEFORE `TxnManager::Begin()`, acquiring `backing_table` in `ROW_EXCLUSIVE` (never `SHARE_UPDATE_EXCLUSIVE`, preventing self-conflict with autonomous auto-interval partition creation).
   - Background `cagg_refresh_thread_` is owned by `ResourceScheduler` (`WorkloadTier::L2_OLAP`, `RootMemoryPool`) and joined in Step 1 of `Database::~Database()` for TSan-clean shutdown.
3. **Zero `source_table` `cf_meta` Mutation on CAGG Lifecycle**:
   - `CatalogSnapshot` derives `caggs_by_source_table_id` in memory during snapshot construction (mirroring `ListDependentViewsOfTable`), so `CREATE`/`DROP MATERIALIZED VIEW` never mutates `source_table`'s `cf_meta` record or bumps `source_table.schema_epoch`. Instead, `Catalog::CommitDdlBatch` bumps an in-memory `table_epochs[source_table_id].cagg_epoch` (mirroring incoming-FK epoch bumps at `src/catalog/catalog_ddl_commit.cpp:919-1022`), cleanly invalidating cached `DELETE` plans on `source_table` so `column_pruning.cpp` preserves `ts_col` and disables `pk_only_fast_path`.

---

## 2. Architectural Approaches & Confirmed Design Decisions

### Decision 1: `realtime = on` Fusion Under Unrefreshed Historical Late Writes (`ts < watermark`)

- **Option A — Strict Single-Watermark Split (`bucket < W` UNION ALL `ts >= W`) [Selected & Confirmed]**:
  - `realtime = on` expands `SELECT ... FROM mv` into two disjoint branches split strictly at `W = mv.materialized_watermark`: materialized history `backing_table WHERE bucket < W` unioned with live tail `source_table WHERE (<defining_where>) AND ts >= W GROUP BY ...`.
  - Historical late writes (`ts < W`) immediately record dirty ranges into `cf_sys["cagg_dirty:*"]` on commit and are absorbed atomically on the next background refresh tick or explicit `REFRESH MATERIALIZED VIEW` / `rocksql_refresh_continuous_aggregate`. Pending dirty counts are exposed live in `pg_catalog.rocksql_continuous_aggregates`.
  - **Why chosen**: Matches TimescaleDB semantics, preserves high `PlanCacheManager` hit rates (invalidated strictly on `watermark_epoch` changes), eliminates per-query `cf_sys` scans, and guarantees full Partition Pruning, PAX ZoneMap pruning, and optimizer dead-branch elimination.
- **Option B — Per-Query Dirty-Hole Exclusion (`bucket NOT IN dirty_ranges` UNION `ts IN dirty_ranges`) (Rejected)**:
  - Requires scanning `cf_sys["cagg_dirty:*"]` on every `SELECT` bind, defeats `PlanCache` reuse on every late write, and degrades scan pruning under high-frequency out-of-order arrivals.

### Decision 2: `REFRESH` Syntax & Explicit Time-Window Backfill

- **Option A — Standard PG `REFRESH MATERIALIZED VIEW [CONCURRENTLY] mv [WITH [NO] DATA]` + Built-In `rocksql_refresh_continuous_aggregate(mv, start, finish)` [Selected & Confirmed]**:
  - `REFRESH MATERIALIZED VIEW [CONCURRENTLY] mv [WITH DATA]` performs an incremental dirty-bucket refresh advancing `materialized_watermark` (accepting `CONCURRENTLY` cleanly because chunked `SHARE_UPDATE_EXCLUSIVE` + `REPEATABLE READ` refreshes never block concurrent readers).
  - `REFRESH MATERIALIZED VIEW mv WITH NO DATA` truncates `backing_table`, clears `materialized_watermark` and all `cf_sys["cagg_dirty:*"]` keys, and sets `is_populated = false`; a subsequent `REFRESH MATERIALIZED VIEW mv` rebuilds from scratch.
  - `SELECT rocksql_refresh_continuous_aggregate(mv_name TEXT, window_start, window_end)` (`TIMESTAMP`, `TIMESTAMPTZ`, or `INT8`, with `NULL` indicating open-ended) synchronously recomputes all buckets overlapping `[window_start, window_end)` (clamped by raw-TTL retention cutoff) and returns the number of buckets refreshed (`INT8`).
  - **Why chosen**: 100% standard `libpg_query` DDL grammar (`RefreshMatViewStmt`) with zero parser forks, while giving operators deterministic targeted backfill control matching TimescaleDB's `refresh_continuous_aggregate()`.
- **Option B — Standard PG `REFRESH` Only (Rejected)**:
  - Lacks targeted historical window backfill without wiping the entire materialized view.

### Decision 3: Dependency Protection on Source Table `ALTER TABLE` / `DROP TABLE`

- **Option A — Column-Level Dependency Tracking (`dep_source_col_ids`) [Selected & Confirmed]**:
  - `MaterializedViewCatalogEntry` records `dep_source_col_ids` (all `col_id`s of `source_table` referenced in the defining query's `SELECT`, `WHERE`, or `GROUP BY`, including `ts_col_id`).
  - `ALTER TABLE source_table ADD COLUMN ...`, `SET (...)`, or `DROP COLUMN` / `ALTER COLUMN TYPE` on **unreferenced** columns succeed seamlessly.
  - `DROP COLUMN` / `ALTER COLUMN TYPE` on a referenced column or `DROP TABLE source_table [RESTRICT]` fails with `2BP01` (`DEPENDENT_OBJECTS_STILL_EXIST`). `DROP TABLE source_table CASCADE` (and `DROP SCHEMA ... CASCADE`) cascades cleanly to drop dependent CAGGs, their internal backing tables, and their `cf_sys["cagg_dirty:*"]` entries.
  - **Why chosen**: Mirrors PostgreSQL `VIEW` dependency ergonomics (`dep_table_cols`), allowing operational schema evolution on raw telemetry tables without blocking on unrelated columns.
- **Option B — Coarse Table-Level Lockout on All `ALTER TABLE` (Rejected)**:
  - Unnecessarily blocks benign `ADD COLUMN` / unrelated column maintenance on production telemetry tables.

### Decision 4: Backing Storage & `pg_rocksql_internal` Schema Lifecycle (Engineering Call)

- **Backing Table Design**: Every CAGG `mv` owns a hidden keyless `TIERED` range-partitioned `TableCatalogEntry` `pg_rocksql_internal.__cagg_<mv_id>` with `is_internal_backing = true` (inherited by every auto-created child partition), `has_hidden_rowid = true`, `PARTITION BY RANGE (bucket)`, `columnar_mode = 'tiered'`, and `columnar_order_by = 'bucket[, group_key_cols...]'`. Keyless `_rowid` storage allows nullable `GROUP BY` keys (which PG `PRIMARY KEY` would forbid) while `columnar_order_by` gives cold PAX segments optimal ZoneMap locality and `DELTA_OF_DELTA` / `ALP` compression.
- **Safe Lazy `pg_rocksql_internal` Bootstrap**: Existing databases on disk may already have allocated `schema_id = 2` to a user schema (`SequenceManager` starts `schema_id_counter_` at `2`), post-GC databases have `FullHistoryTsLow() > 0` (forbidding synthetic `ts = 0` UDT puts during `LoadFromDisk`), and existing catalog tests assert `pg_namespace` has 2 rows (`pg_catalog`, `public`) on a fresh DB. Therefore `pg_rocksql_internal` is created **lazily** on the first `CREATE MATERIALIZED VIEW` inside its normal `TxnManager` DDL transaction (allocating a fresh `schema_id` via `seq_mgr_->AllocateSchemaId()` with a valid `commit_ts`, rolling back cleanly on `ROLLBACK`) and is excluded from user-facing `pg_catalog.pg_namespace` (matching hiding `is_internal_backing` tables from `pg_class`/`pg_tables`). Direct user DDL/DML/`SELECT` referencing `pg_rocksql_internal` or any table with `is_internal_backing == true` is rejected with `42501` (`INSUFFICIENT_PRIVILEGE`).

---

## 3. SQL Surface, Parser & Binder Contracts

### 3.1 Supported DDL & Function Surface

```sql
CREATE MATERIALIZED VIEW [IF NOT EXISTS] [schema.]mv_name [(col_alias, ...)]
WITH (
  continuous          = on,             -- Required in Stage 3C (`off` or omitted -> 0A000)
  refresh_interval    = '5 minutes',    -- Background auto-refresh cadence ('0' disables; default '5 minutes')
  refresh_lag         = '1 minute',     -- Exclude trailing window [now - lag, now] (or [max_ts - lag, max_ts] for INT8; default '1 minute' / 0 for INT8)
  realtime            = on,             -- Fuse materialized history + live tail on SELECT (default on)
  partition_interval  = '1 day',        -- Backing TIERED partition stride (auto-derived if omitted)
  columnar_tier_after = '7 days',       -- Auto-seal historical rollup partitions to COLD PAX (optional)
  retention           = '365 days'      -- Independent rollup TTL retention (optional)
) AS
SELECT
  time_bucket('1 hour', ts) AS bucket,
  device_id,
  COUNT(*)                  AS cnt,
  AVG(cpu_pct)              AS avg_cpu,
  first(cpu_pct, ts)        AS open_cpu,
  last(cpu_pct, ts)         AS close_cpu
FROM raw_metrics
WHERE status <> 'test'
GROUP BY 1, 2
[WITH [NO] DATA];

REFRESH MATERIALIZED VIEW [CONCURRENTLY] [schema.]mv_name [WITH [NO] DATA];

ALTER MATERIALIZED VIEW [IF EXISTS] [schema.]mv_name
  SET (realtime = off, refresh_interval = '1 minute', refresh_lag = '30 seconds',
       columnar_tier_after = '3 days', retention = '90 days');

ALTER MATERIALIZED VIEW [IF EXISTS] [schema.]mv_name
  RESET (refresh_lag, columnar_tier_after, retention);

ALTER MATERIALIZED VIEW [IF EXISTS] [schema.]mv_name RENAME TO new_mv_name;

DROP MATERIALIZED VIEW [IF EXISTS] [schema.]mv_name [CASCADE | RESTRICT];

-- Explicit time-window manual refresh (returns refreshed bucket count as INT8):
SELECT rocksql_refresh_continuous_aggregate('mv_name', '2026-06-01 00:00:00+00'::timestamptz, '2026-06-02 00:00:00+00'::timestamptz);
SELECT rocksql_refresh_continuous_aggregate('schema.mv_name', '2026-06-01 00:00:00'::timestamp, '2026-06-02 00:00:00'::timestamp);
SELECT rocksql_refresh_continuous_aggregate('mv_name', 1000::bigint, 2000::bigint);
-- Passing NULL for start and/or end performs an open-ended window refresh.
```

### 3.2 Parser Decomposition (`src/parser/ast.hpp`, `src/parser/parse_ddl_matview.cpp`)

`libpg_query` natively parses all five statements without grammar changes:
- `CreateTableAsStmt` with `objtype == PG_QUERY__OBJECT_TYPE__OBJECT_MATVIEW (24)` -> `ast::CreateMaterializedViewStmt` (carrying `schema_name`, `mv_name`, `if_not_exists`, `column_aliases`, `reloptions`, `query` (`SelectStmt`), `skip_data`, and exact canonical SQL text of the defining `SELECT` reconstructed or sliced from raw SQL).
  - **Defining Query SQL Preservation**: Reuse RockSQL's existing `DeparseQueryNode` (`src/parser/parse_ddl.cpp:1749`) to serialize `CreateTableAsStmt->query` cleanly into canonical `query_sql`, and also persist resolved `source_schema_name`/`source_table_name`/`source_table_id` so `search_path` changes never affect background refresh.
- `PG_QUERY__NODE__NODE_REFRESH_MAT_VIEW_STMT (240)` -> `ast::RefreshMaterializedViewStmt` (`schema_name`, `mv_name`, `concurrent`, `skip_data`).
- `AlterTableStmt` with `objtype == OBJECT_MATVIEW` -> `ast::AlterMaterializedViewStmt` (`if_exists`, `schema_name`, `mv_name`, `set_options`, `reset_options`; unsupported sub-commands fail with `0A000`).
- `RenameStmt` with `rename_type == OBJECT_MATVIEW` -> `ast::RenameMaterializedViewStmt` (`if_exists`, `schema_name`, `mv_name`, `new_name`).
- `DropStmt` with `remove_type == OBJECT_MATVIEW` -> `ast::DropMaterializedViewStmt` (`if_exists`, `targets`, `cascade`).

Dispatch hooks in `src/parser/parse_stmt.cpp` and `src/parser/parse_ddl.cpp` are 3-line delegations into `src/parser/parse_ddl_matview.cpp`, keeping `parse_ddl.cpp` well below 2,500 LOC.

### 3.3 Reloption Validation & Defaults

| Reloption | Type / Format | Default | Validation & Semantics |
| :--- | :--- | :--- | :--- |
| `continuous` | boolean | *required* (`false` -> `0A000`) | Must be `true` in Stage 3C; immutable via `ALTER MATERIALIZED VIEW` (`0A000`). |
| `realtime` | boolean | `true` | Hot-toggleable via `ALTER MATERIALIZED VIEW SET/RESET (realtime)` (bumps `mv.schema_epoch`, invalidating cached plans for `mv`). |
| `refresh_interval` | PG interval string or `'0'` | `'5 minutes'` (300,000 ms) | Must be `>= 0` and pure fixed-width (`months == 0`, `>= 0`; `'0'` disables automatic background refresh for this CAGG). Hot-updatable via `ALTER`. |
| `refresh_lag` | PG interval string (temporal) or integer string (`INT8`) | `'1 minute'` (temporal) / `'0'` (`INT8`) | Must be `>= 0`; for temporal columns requires `months == 0`; for `INT8` requires non-negative integer. Hot-updatable via `ALTER`. |
| `partition_interval` | PG interval string (temporal) or integer string (`INT8`) | Auto-derived: `max(7 * bucket_width, 1 day)` for fixed temporal (`1 month` or `bucket_width` for calendar month/year strides); `max(1000 * bucket_width, 1000)` for `INT8` | Immutable after `CREATE` (`0A000` on `ALTER`); must be positive (`22023`) and an integer multiple of `bucket_width` (for fixed strides; for calendar strides, calendar months must be a positive multiple of `bucket_width.months`) so every bucket belongs to exactly one backing partition! |
| `columnar_tier_after` | PG interval string (temporal) | unset (disabled) | Passed directly to backing `TIERED` table's `PartitionLifecyclePolicy::tier_after`; hot-updatable via `ALTER MATERIALIZED VIEW SET/RESET` (propagated atomically to backing table's `partition_policy`!). Rejected for `INT8` bucket columns (`22023`, matching Stage 1C/2B temporal policy guard). |
| `retention` | PG interval string (temporal) | unset (disabled) | Passed directly to backing `TIERED` table's `PartitionLifecyclePolicy::retention`; hot-updatable via `ALTER MATERIALIZED VIEW SET/RESET` (propagated atomically to backing table). Rejected for `INT8` bucket columns (`22023`). |

Unknown reloptions fail immediately with `22023` (`INVALID_PARAMETER_VALUE`).

### 3.4 Transaction-Block Rules

| Statement | Allowed Inside `BEGIN ... COMMIT`? | Error / Behavior |
| :--- | :---: | :--- |
| `CREATE MATERIALIZED VIEW ... WITH NO DATA` | **Yes** | Pure catalog DDL transaction (creates `mv` + backing `TIERED` table atomically). |
| `CREATE MATERIALIZED VIEW ... [WITH DATA]` | **No** | Rejects with `25001` (`ACTIVE_SQL_TRANSACTION`) because initial population executes multi-chunk commits. Commits catalog metadata under `SHARE_ROW_EXCLUSIVE(source_table)` first; if initial population fails mid-way (e.g., `1/0`, OOM, cancel), runs a best-effort compensating `DROP MATERIALIZED VIEW` (if `SIGKILL` hits mid-population, `mv` recovers cleanly as `is_populated = false`). |
| `REFRESH MATERIALIZED VIEW [CONCURRENTLY] mv [WITH [NO] DATA]` | **No** | Rejects with `25001` (`ACTIVE_SQL_TRANSACTION`). |
| `SELECT rocksql_refresh_continuous_aggregate(...)` | **No** | Registered `VOLATILE` (preventing constant-folding during `EXPLAIN`/`PREPARE`) and excluded from `IsLockFreeExpr` (`session_txn.cpp:148`). Rejects `AccessMode::READ_ONLY` (`25006`), `in_explicit_txn || lock_mgr->OwnerHoldsAnyLock(outer_txn_id)` (`25001`), and parallel worker evaluation (`0A000`) via fields threaded through `ExecContext`/`FunctionContext`/`CaggRefreshProvider`. |
| `ALTER MATERIALIZED VIEW ...` (SET/RESET/RENAME) | **Yes** | Pure metadata DDL transaction (updates `mv` and, for `columnar_tier_after`/`retention`, updates backing table's `partition_policy` in the same DDL txn). |
| `DROP MATERIALIZED VIEW ...` | **Yes** | Drops `mv` + backing table (and all child partitions via `DeferredDropQueue`) + deletes `cf_sys["cagg_dirty:<mv_id>:*"]` atomically. |

### 3.5 Defining Query Validation Contract (Bind Time)

When binding `CreateMaterializedViewStmt::query`, the binder validates every rule strictly (failing with `0A000` or `22023` with clear diagnostics):

1. **Query Shape**: Single `SELECT` block — no `UNION`/`INTERSECT`/`EXCEPT`, no `WITH RECURSIVE`, no `JOIN`, no subqueries (scalar/`IN`/`EXISTS`/derived table), no `HAVING`, no `DISTINCT`, no `WINDOW` functions, no `ORDER BY`, no `LIMIT`/`OFFSET`, no `FOR UPDATE`/`SHARE`.
2. **Single Base Source Table**: `FROM` references exactly one concrete or partitioned base table `source_table` (any storage mode: `NONE`, `REPLICA`, `TIERED`, `APPEND_ONLY`). Rejects views, materialized views, virtual `pg_catalog` tables, and `pg_rocksql_internal` backing tables (`0A000`/`42501`).
   - If the user targets a **child partition** directly (`source_table->parent_table_id != 0`), reject with `0A000` ("continuous aggregates must target the root partitioned table, not an individual partition").
3. **Exactly One Immutable Bucket Expression**:
   - The `SELECT` list contains **exactly one** top-level `time_bucket(...)` or `date_bin(...)` call (aliased or default-named) that also appears in `GROUP BY`.
   - Its time argument MUST be a direct column reference `ts_col` of `source_table` whose type is `TIMESTAMP`, `TIMESTAMPTZ`, or `INT8`, and `ts_col` MUST be `NOT NULL` (`col.not_null == true`, else `22023` — matching Stage 1A range partition key requirement since `bucket` is the backing table's range partition key!).
   - Its stride, origin, offset, and optional timezone arguments MUST be constant literals (`IMMUTABLE` — no `now()`, `random()`, volatile functions, or column references).
   - For `time_bucket(interval, timestamptz, text /*timezone*/)`: reject non-fixed-offset named timezones (DST-shifting zones) ONLY if `partition_interval` cannot cleanly align, OR better: **allow all valid Stage 3A `time_bucket` signatures**, storing exact `(stride_months, stride_days, stride_us, origin_val, offset_us, timezone_name)` in `CaggBucketSpec`, and validate positive stride (`22023`). For named non-fixed-offset timezones, `partition_interval` alignment uses UTC day/month boundaries and chunk refresh pads the `source_table` scan predicate by `[-26h, +26h]` around `[c_lo, c_hi)` while filtering exact `time_bucket(...) >= c_lo AND time_bucket(...) < c_hi` — 100% sound even across DST transitions!
4. **Target List & `WHERE` Restrictions**:
   - Every `SELECT` item is either: (a) the bucket expression, (b) an immutable `GROUP BY` column/expression over `source_table`, or (c) an expression composed of SQL aggregate calls + `GROUP BY` columns/constants (rejecting `lttb`? Actually even `lttb`, `first`, `last`, `counter_delta`, `rate`, `COUNT(DISTINCT)`, `FILTER` work automatically because refresh recomputes whole buckets! Reject only volatile functions like `random()`/`now()` and `time_bucket_gapfill`/`locf`/`interpolate` inside the CAGG defining query!).
   - `WHERE` (if present) must contain strictly immutable expressions referencing only `source_table` columns (no volatile functions like `now()`, no subqueries).
   - Record all referenced `source_table` column IDs into `dep_source_col_ids` (sorted, deduplicated), and extract output column definitions `(name, LogicalType)` (applying explicit `column_aliases` if supplied; duplicate column names fail with `42701`).
   - Record the bucket column's 0-based ordinal (`bucket_col_idx`) and non-bucket group-key column ordinals (`group_key_col_indices`) for backing table `PARTITION BY RANGE (<bucket_col>)` and `columnar_order_by`.

---

## 4. Catalog Persistence, Reserved Schema & `pg_catalog` Integration

### 4.1 Pure POD Policy Structs (`src/common/types/cagg_types.hpp`)

Strictly inside `src/common/types/` (depends only on `common/base/` and `common/types/type.hpp`):

```cpp
enum class CaggBucketFuncKind : uint8_t {
  TIME_BUCKET = 0,
  DATE_BIN = 1,
};

struct CaggBucketSpec {
  CaggBucketFuncKind func_kind = CaggBucketFuncKind::TIME_BUCKET;
  uint32_t ts_col_id = 0;               // `ColumnDef::col_id` on `source_table`
  std::string ts_col_name;              // Resolved by name on child partitions (handles `ATTACH PARTITION` ordinal/id drift!)
  TypeId ts_type_id = TypeId::INVALID;  // TIMESTAMP, TIMESTAMPTZ, or INT8
  uint32_t bucket_col_idx = 0;          // Output column ordinal in MV & backing table

  // Temporal stride (`IntervalValue` fields) or `INT8` stride (`int_stride`).
  int32_t stride_months = 0;
  int32_t stride_days = 0;
  int64_t stride_micros = 0;
  int64_t int_stride = 0;

  // Explicit or default origin & offset (`INT8` or PG microsecond epoch).
  bool has_origin = false;
  int64_t origin_value = 0;
  bool has_offset = false;
  int64_t offset_micros = 0;            // Or `int_offset` when `ts_type_id == INT8`
  std::string timezone_name;            // Empty => UTC / fixed

  bool operator==(const CaggBucketSpec&) const = default;
};

struct ContinuousAggPolicy {
  bool continuous = true;
  bool realtime = true;
  int64_t refresh_interval_ms = 300'000;  // 5 minutes default; 0 disables bg refresh
  int64_t refresh_lag_units = 60'000'000; // Microseconds (temporal) or integer units (INT8)

  // Backing TIERED partition interval (mirrors `PartitionPolicySpec` stride).
  int32_t partition_interval_months = 0;
  int32_t partition_interval_days = 0;
  int64_t partition_interval_micros = 0;
  int64_t partition_interval_int = 0;

  // Optional hot->cold PAX seal & rollup TTL forwarded to backing TIERED table.
  bool has_columnar_tier_after = false;
  int32_t columnar_tier_after_months = 0;
  int32_t columnar_tier_after_days = 0;
  int64_t columnar_tier_after_micros = 0;

  bool has_retention = false;
  int32_t retention_months = 0;
  int32_t retention_days = 0;
  int64_t retention_micros = 0;

  bool operator==(const ContinuousAggPolicy&) const = default;
};
```

### 4.2 `MaterializedViewCatalogEntry` & Protobuf Schema

In `src/catalog/catalog_types.hpp`:

```cpp
struct MaterializedViewCatalogEntry {
  uint32_t matview_id = 0;
  uint32_t schema_id = 0;
  std::string schema_name;
  std::string name;

  // Defining query & resolved source relation.
  std::string query_sql;                  // Canonical defining SELECT SQL
  uint32_t source_table_id = 0;
  std::string source_schema_name;
  std::string source_table_name;
  std::vector<uint32_t> dep_source_col_ids;  // Referenced `col_id`s on `source_table`

  // Hidden internal backing TIERED partitioned table in `pg_rocksql_internal`.
  uint32_t backing_table_id = 0;
  std::string backing_table_name;         // "__cagg_<matview_id>"

  // Output schema & CAGG specification.
  std::vector<ColumnDef> columns;         // Same column names/types as backing table
  CaggBucketSpec bucket_spec;
  ContinuousAggPolicy policy;

  // Incremental materialization state (watermark advances bump ONLY `watermark_epoch`).
  bool is_populated = false;
  bool has_materialized_watermark = false;
  int64_t materialized_watermark = 0;     // Exclusive upper bound `W` (`bucket < W` materialized)
  uint64_t last_refresh_commit_ts = 0;
  int64_t last_refresh_wall_us = 0;

  // Epochs for targeted `PlanCacheManager` invalidation.
  uint64_t schema_epoch = 1;              // Bumped on ALTER SET(realtime) / RENAME / schema changes
  uint64_t watermark_epoch = 1;           // Bumped on every watermark advance or WITH NO DATA reset

  // Derived column-list helper for `columnar_order_by` on backing table.
  std::vector<uint32_t> group_key_col_indices;
};
```

> **Builder Note on Stored Defining Query Clauses**: Rather than fragile string surgery on arbitrary user SQL at `realtime = on` bind time, storing canonical `query_sql` (produced by `DeparseQueryNode`) and re-parsing its `ast::SelectStmt` (cached in `ParsedExprCache` keyed by `(matview_id, schema_epoch)`) lets both `Binder` (`realtime = on` fusion) and `ContinuousAggManager` (`INSERT INTO backing SELECT ... WHERE ts >= $lo AND ts < $hi`) inject the `ts` range predicate directly onto the parsed `ast::SelectStmt::where_clause` cleanly and unambiguously — zero SQL string concatenation bugs, zero identifier quoting hazards, and zero `search_path` drift because `source_schema_name`/`source_table_name` are resolved explicitly from `MaterializedViewCatalogEntry`.

### 4.3 Storage Keys, Protobuf Extensions & `CatalogSnapshot` Updates

1. **`src/storage/key_codec.hpp`**:
   - Add `static constexpr uint8_t kMetaMatviewKind = 'M';` alongside `'T'`, `'S'`, `'V'`, `'Y'`, `'Q'`, with `EncodeMetaMatviewKey(uint32_t matview_id)`.
2. **`src/catalog/proto/catalog.proto`**:
   - `TableCatalogEntryPb`: add `bool is_internal_backing = 32;` (next fresh tag after `31`).
   - `ViewCatalogEntryPb`: add `repeated uint32 dep_matview_ids = 11;` (next fresh tag after `10`).
   - Add `CaggBucketSpecPb`, `ContinuousAggPolicyPb`, and `MaterializedViewCatalogEntryPb` (decoded/encoded in new **`src/catalog/catalog_codec_matview.cpp`**).
3. **`src/catalog/sequence_manager.{hpp,cpp}`**:
   - Add `kNextMatviewIdKey = "seq:next_matview_id"` and `AllocateMatviewId()` (mirroring `AllocateViewId()`).
4. **`src/catalog/catalog_store.hpp` & `catalog_snapshot.cpp`**:
   - Add `matviews_by_id`, `matview_id_by_name` (`(schema_id, name) -> matview_id`), and derived reverse indexes:
     - `caggs_by_source_table_id` (`unordered_map<uint32_t, vector<uint32_t>>`)
     - `matview_by_backing_table_id` (`unordered_map<uint32_t, uint32_t>`)
   - Add `MatviewEpochState { uint64_t schema_epoch; uint64_t watermark_epoch; }` in `CatalogSnapshot::matview_epochs`.
   - Extend `CatalogSnapshot::ObjectDelta`, `ApplyDecodedMetaEntry`, `DecodeMetaWriteToDelta`, `LoadFromDisk`, and `catalog_ddl_commit.cpp` to handle `kMetaMatviewKind = 'M'`.
   - Add **`MatviewDiffersOnlyInWatermark(old_mv, new_mv)`** in `catalog_ddl_commit.cpp`: when only `is_populated`, `has_materialized_watermark`, `materialized_watermark`, `last_refresh_commit_ts`, `last_refresh_wall_us`, or `watermark_epoch` changed, bump **only** `mv.watermark_epoch` (preserving `mv.schema_epoch` and global `schema_ddl_epoch`).
   - Update BOTH `TableDiffersOnlyInOnlineReloptions` AND `TableDiffersOnlyInStorageGeneration` in `catalog_ddl_commit.cpp` to compare `is_internal_backing`.
   - Add `CatalogView::GetMaterializedView(schema, name)`, `GetMaterializedViewById(id)`, `GetDependentCaggsForTable(table_id, parent_table_id)`, `ListDependentMatviewsOfTable(table_id)`, and `ListMaterializedViews()`.
   - Update `CatalogView::ResolveRelation`: add `ResolvedRelationKind::MATVIEW = 5` and `std::shared_ptr<const MaterializedViewCatalogEntry> matview;`. Check name uniqueness across tables, views, sequences, AND matviews in the same schema (`42P07 DUPLICATE_TABLE`).

### 4.4 `pg_rocksql_internal` Schema, OID Allocation & `pg_catalog` Views

- **Internal Schema Bootstrap & `ListTables()` Visibility Policy**:
  - Constant `kInternalSchemaName = "pg_rocksql_internal"` in `src/catalog/catalog_types.hpp`.
  - Created **lazily** inside the first `CREATE MATERIALIZED VIEW` transaction via `Catalog::EnsureInternalSchemaInTxn(txn)` (checks `schema_id_by_name` for `"pg_rocksql_internal"` and allocates a fresh `schema_id` via `AllocateSchemaId()` if absent — zero `ts = 0` UDT writes on open, zero impact on pre-existing/post-GC DBs, and full rollback safety).
  - Block direct user SQL creating/dropping/altering `pg_rocksql_internal` or creating/dropping/altering/selecting/DML-ing any object inside `pg_rocksql_internal` or with `is_internal_backing == true` (`42501 INSUFFICIENT_PRIVILEGE`), except when `ExecContext` / `Binder` carries `allow_internal_backing_access = true` (set strictly by `ContinuousAggManager` and by `Binder` when expanding a `MATVIEW`).
  - **`ListTables()` Consumer Policy**:
    - Bare `ANALYZE;` (`session_utility.cpp:486`) and `AutoAnalyze` **include** `is_internal_backing` tables so CBO stats stay fresh for backing-table scans.
    - User-facing `pg_live_catalog_tables.cpp` (`pg_namespace`, `pg_class`, `pg_tables`, `pg_attribute`, `pg_depend`, etc.) and user-facing table telemetry views **exclude** `pg_rocksql_internal` and `is_internal_backing` tables (preserving exact existing 2-row `pg_namespace` test assertions!).
    - `Database::GetPaxEncodingStats()` (`src/server/database.cpp:1065`) remaps `is_internal_backing` tables (and their child partitions) via `CatalogSnapshot::matview_by_backing_table_id` to report user-facing `(mv.schema_name, mv.name)` in `pg_catalog.rocksql_pax_encoding_stats`.
- **OIDs & `pg_catalog` (`src/catalog/pg_catalog/`)**:
  - `pg_catalog_virtual.hpp`: add `PgMatviewOid(uint32_t mv_id) = 400'000'000LL + mv_id` (free OID band `400M..499M`).
  - `pg_live_catalog_tables.cpp`:
    - `pg_class`: emit every `MaterializedViewCatalogEntry` with `relkind = 'm'`, `oid = PgMatviewOid(mv_id)`, `relnamespace = PgSchemaOid(mv.schema_id)`, `relnatts = mv.columns.size()`.
    - `pg_attribute`: emit attribute rows for `PgMatviewOid(mv_id)` so `psql \d mv_name` and JDBC/psycopg metadata queries work natively.
  - **New Telemetry View `pg_catalog.rocksql_continuous_aggregates`** (`src/catalog/pg_catalog/rocksql_telemetry_views.cpp`, updating `tests/unit/virtual_catalog_test.cpp` count `42u -> 43u`):
    - Columns:
      - `schema_name TEXT`
      - `view_name TEXT`
      - `source_table TEXT` (`schema.table`)
      - `bucket_width TEXT` (human-readable interval or integer stride)
      - `realtime BOOL`
      - `is_populated BOOL`
      - `materialized_watermark TEXT` (ISO timestamp / integer string, or `NULL` when unpopulated)
      - `pending_dirty_ranges BIGINT` (live count of `cf_sys["cagg_dirty:<mv_id>:*"]` records)
      - `refresh_interval_ms BIGINT`
      - `refresh_lag_ms BIGINT`
      - `last_refresh_commit_ts BIGINT`
      - `backing_partitions BIGINT`
      - `backing_pax_segments BIGINT`
      - `backing_pax_bytes BIGINT`
    - Populated via `EngineTelemetryProvider::GetContinuousAggStats()` (`src/common/obs/engine_telemetry.hpp`) implemented on `Database` using one short read-only `Catalog` snapshot + `cf_sys` prefix count + `ColumnarManager` footer metadata (zero data-page I/O).

---

## 5. Universal Crash-Safe Dirty-Bucket Tracking (`cf_sys`)

### 5.1 Binary Key & Payload Format (`cf_sys`)

1. **Dirty-Range Markers**:
   - Key: `"cagg_dirty:"` (11 bytes) + `cagg_id` (4B BE) + `commit_ts` (8B BE) = **23 bytes**.
   - Payload (17 bytes fixed LE):
     - `[0]`: `uint8_t flags` (`0x01 = kCaggDirtyFullResync` set on `TRUNCATE`, `0x00` = range `[min_ts, max_ts]`).
     - `[1..8]`: `int64_t min_ts` (LE, inclusive minimum observed `ts` value in this transaction).
     - `[9..16]`: `int64_t max_ts` (LE, inclusive maximum observed `ts` value in this transaction).
   - Because `commit_ts` is 8-byte big-endian, `engine_->NewSysPrefixIterator("cagg_dirty:" + be32(cagg_id))` visits markers strictly in ascending `commit_ts` order!
2. **Raw-TTL Dropped Partition Upper Bound**:
   - Key: `"ttl_dropped_upper:"` (18 bytes) + `parent_table_id` (4B BE) = **22 bytes**.
   - Payload (9 bytes): `[type_tag: 1B (0=TIMESTAMP, 1=TIMESTAMPTZ, 2=INT8)][upper_bound: 8B LE]`.
   - Written atomically inside `PartitionLifecycleManager`'s expired-partition drop transaction (maintaining monotonic `max(existing, dropped_upper)`), so `ContinuousAggManager` always knows the exact highest raw boundary ever pruned by TTL — surviving restarts and wall-clock jumps.

### 5.2 Savepoint-Aware `TxnCaggDirtyTracker` (`src/txn/txn_cagg_dirty_tracker.hpp`)

Mirrors `TxnPaxWriteBuffer` (`src/txn/txn_pax_write_buffer.hpp`):

```cpp
struct CaggDirtyEntry {
  uint32_t cagg_id = 0;
  int64_t min_ts = 0;
  int64_t max_ts = 0;
  bool full_resync = false;
};
```

- Maintains `stmt_entries_` (active statement, coalesced per `cagg_id` in a tiny flat vector — typically 1–2 CAGGs per table!), `committed_entries_` (per-statement entries committed within the txn), and `savepoints_` (`std::vector<size_t>` watermarks into `committed_entries_`).
- Wired into `Transaction::CommitStatement()`, `RollbackStatement()`, `Savepoint()`, `RollbackToSavepoint()`, `ReleaseSavepoint()`, `~Transaction()`, `TxnManager::Abort()`, `CompleteCommittedTransaction()`, and `has_uncommitted_statement_writes()`.
- On commit, `BuildMergedEntries()` folds `committed_entries_` into at most **one** coalesced `CaggDirtyEntry` per `cagg_id` per transaction — keeping `cf_sys` write amplification to **1 tiny 40-byte Put per committing transaction** regardless of whether the transaction inserted 1 row or 1,000,000 rows!

### 5.3 All Three Commit Paths & `TxnManager::Commit` Guards

1. **`TxnManager::Commit` (`src/txn/txn_manager.cpp:536-561`)**:
   - Check `txn->cagg_dirty_tracker_.HasUncommittedStatementEntries()` in the active-statement invariant check.
   - Include `has_cagg_dirty = !txn->cagg_dirty_tracker_.Empty()` in BOTH the `READ_ONLY` defense-in-depth check AND the `ExecuteReadOnlyCommitFastPath` bypass guard so a txn with only `cagg_dirty` (e.g., `TRUNCATE` or `ATTACH PARTITION`) never skips commit staging!
2. **Path 1 — `ExecuteDmlGroupBatch` (`src/txn/txn_commit_pipeline.cpp`)**:
   - Immediately after `pax_ops` staging under the per-txn `merged_batch.SetSavePoint()` and **strictly BEFORE** `ssi_manager_->ValidateCommit()`, stage `merged_batch.PutSys(EncodeCaggDirtyKey(e.cagg_id, candidate_ts), EncodeCaggDirtyValue(e))` for every entry in `txn->cagg_dirty_tracker_.BuildMergedEntries()`. If SSI aborts the transaction, `merged_batch.RollbackToSavePoint()` rolls back the `cagg_dirty` puts automatically!
3. **Path 2 — `ExecuteLargeTxnChunkedCommit` (`src/txn/txn_commit_barrier.cpp`)**:
   - Stage `cagg_dirty` entries with `commit_ts` into `final_sys_batch` (the existing `pax_final_batch`), update the empty-write guard (`&& cagg_dirty.empty()`), and pass `&final_sys_batch` into `CommitChunkedWriteStream` whenever `!pax_ops.empty() || !cagg_dirty.empty()` so all `cagg_dirty` records commit atomically in the **final** RocksDB batch alongside `meta:last_commit_ts` (never in intermediate spill chunks!).
4. **Path 3 — `ExecuteBarrierDdlCommit` (`src/txn/txn_commit_barrier.cpp`)**:
   - Stage surviving `cagg_dirty` entries (filtering out any `cagg_id` deleted in the same DDL transaction, e.g. `DROP TABLE CASCADE`!) into `batch` right after `merged_pax_ops`. Also support explicit `PutSys`/`DeleteSys` entries staged by `ContinuousAggManager` (for deleting covered `cagg_dirty:*` keys) and `PartitionLifecycleManager` (for updating `ttl_dropped_upper:*`) atomically inside `ExecuteBarrierDdlCommit` via `TxnDdlJournal::sys_mutations_`!
   - Update the empty-commit guard on line 1233 to include `cagg_dirty.empty() && sys_mutations.empty()`.

### 5.4 Complete Write-Path Hook Inventory (`src/execution/operators/cagg_dirty_hook.hpp`)

Thin inline helper `CaggDirtyHook` constructed once per operator `Init()` (holding a small `std::vector<CaggTarget { uint32_t cagg_id; uint32_t ts_col_idx; TypeId ts_type; }>` resolved from `catalog->GetDependentCaggsForTable(table.table_id, table.parent_table_id)`). **Child-Partition Column Resolution**: because `ATTACH PARTITION` permits child partitions with different physical ordinals and `col_id`s from the parent (`src/ddl/ddl_partition_executor.cpp:13-16,75-100`), `CaggDirtyHook` ALWAYS resolves `ts_col_idx` on the target concrete table by column name (`table.FindColumnIndex(cagg.bucket_spec.ts_col_name)`), never by raw parent `col_id`! When `targets.empty()`, every call is a single predictable branch (`if (targets_.empty()) return;`) — **zero overhead on non-CAGG tables**.

| # | Write Path | Exact File & Hook Site | Recorded Timestamps |
| :-: | :--- | :--- | :--- |
| 1 | `PhysicalInsert` (batch/fast/slow + `COPY` + `PhysicalPartitionInsert`) | `src/execution/operators/insert.cpp` (lines ~1140 cross-partition `ON CONFLICT` delete, ~1485, 1733, 2098, 2432; helper kept strictly inside `cagg_dirty_hook.hpp` so `insert.cpp <= 2,500` LOC) | New row `ts`; on `ON CONFLICT DO UPDATE` (same-partition & cross-partition), **both** old `ts` and new `ts` |
| 2 | `AppendOnlyWriteBuffer` (`S_stage` + `DIRECT_PAX` bulk ingest) | `src/execution/operators/append_only_write_buffer.cpp` (`AppendValidatedRow`) | New row `ts` (covers both `BUFFERING` and `DIRECT_PAX` modes in one place!) |
| 3 | `PhysicalUpdate` (streaming, vectorized fast-path, slow-path) | `src/execution/operators/update.cpp` (lines ~584, 1023, 1728) | **Both** old `ts` and new `ts` |
| 4 | `PhysicalDelete` | `src/execution/operators/delete.cpp` (line ~322) + **`src/optimizer/rewrites/column_pruning.cpp` (lines 1061–1090)** + **`delete.cpp` (line 197)** | Old `ts`. **Critical fix**: `column_pruning.cpp` preserves every dependent CAGG's `ts_col` in `child_needed`, and `delete.cpp` disables `pk_only_fast_path` whenever dependent CAGGs exist! |
| 5 | `PhysicalPartitionUpdate` (cross-partition migration) | `src/execution/operators/partition_update.cpp` (line ~779 `BufferTableRowDelete`) | Old `ts` on cross-partition source delete (same-partition updates and cross-partition inserts already go through child `PhysicalUpdate`/`PhysicalInsert`) |
| 6 | `FkEnforcer` (cascading deletes & updates) | `src/execution/fk_enforcer.cpp` (`ApplyChildWaveDelete` ~1061, `ApplyChildWaveUpdate` ~1775) | Old `ts` on cascade delete; both old & new `ts` on cascade update |
| 7 | `ALTER TABLE ... ATTACH PARTITION` | `src/ddl/ddl_partition_executor.cpp` (lines ~1115–1160 existing `ScanConcreteTableRows`) | Piggybacks exact `[min_ts, max_ts]` (resolved by `ts_col_name` on `child`!) across all live rows of `child` in the existing single pass (zero extra table scan!) |
| 8 | `TRUNCATE TABLE` | `src/catalog/catalog_ddl_table.cpp` (line ~846) | **Root/standalone table**: emits `full_resync = true` dirty sentinel. **Single child partition (`parent_table_id != 0` with `RANGE` bound `[lo, hi)`)**: emits a **bounded dirty range** `[lo, hi - 1]` so truncating one partition never wipes TTL-preserved historical rollups! |

**Intentionally NOT hooked**: `ALTER TABLE ... DROP PARTITION`, `ALTER TABLE ... DETACH PARTITION`, and Stage 1C background TTL `retention` drops — archival partition removal MUST preserve already-materialized rollups in `backing_table` (operators wanting to recompute a detached range can invoke `rocksql_refresh_continuous_aggregate`).

### 5.5 Source-Table & Schema DDL Dependency Guards

Implemented at RockSQL's canonical DDL guard sites (`src/ddl/alter_table_executor.cpp:72,173,342`, `src/ddl/alter_table_columns.cpp:937,1334`, `src/ddl/ddl_executor.cpp:865,1417`, and `src/catalog/catalog_ddl_commit.cpp:765-807`):

- **`DROP COLUMN` / `ALTER COLUMN TYPE`** on any column in `mv.dep_source_col_ids`: rejected with `2BP01` (`DEPENDENT_OBJECTS_STILL_EXIST`). Unreferenced columns and `ADD COLUMN` succeed freely.
- **`ALTER COLUMN <ts_col> DROP NOT NULL`**: rejected with `2BP01` (preserving the backing table's `NOT NULL` range partition key invariant).
- **`ALTER TABLE source_table RENAME TO ...`**, **`ALTER TABLE source_table RENAME COLUMN <dep_col> TO ...`**, and **`ALTER SCHEMA <source_schema> RENAME TO ...`**: rejected with `2BP01` (matching regular views so stored `query_sql` and resolved source names stay valid).
- **`DROP TABLE source_table`** / **`DROP SCHEMA`**: `RESTRICT` fails with `2BP01`; `CASCADE` drops every dependent `mv`, its `backing_table` (+ child partitions via `DeferredDropQueue`), and its `cf_sys["cagg_dirty:<mv_id>:*"]` keys.

---

## 6. MDL Closure, `PlanCacheManager` & Lock-Hierarchy Safety

### 6.1 Canonical MDL Extensions (`src/server/metadata_lock_planner.cpp`)

1. **Read Closure (`ExpandViewReadClosure`)**:
   - When resolving `t` in `MdlObjectDomain::TABLE`, in addition to `cat.GetView(sch, t.name)`, check `cat.GetMaterializedView(sch, t.name)`.
   - Follow regular views' `v.dep_matview_ids` recursively too (so `CREATE VIEW v AS SELECT * FROM cagg_mv` works seamlessly!).
   - For each reached `MaterializedViewCatalogEntry`:
     - Append `(TABLE, mv.schema_name, mv.name)` in `ACCESS_SHARE` (already present if directly referenced).
     - Append `(TABLE, "pg_rocksql_internal", mv.backing_table_name)` in `ACCESS_SHARE`.
     - Append `(TABLE, mv.source_schema_name, mv.source_table_name)` in `ACCESS_SHARE`.
   - Existing `ExpandPartitionReadClosure` and `AppendSchemaShareMdlForObjects` run immediately afterward, automatically locking **all child partitions** of both `backing_table` and `source_table` plus `"pg_rocksql_internal"` in **one** canonical sorted pass before `TxnManager::Begin()`.
2. **Dependent Drop/Alter Closure (`ExpandDependentViewsClosure`)**:
   - Extend to traverse `cat.ListDependentMatviewsOfTable(tid)` (and regular views depending on those matviews via `dep_matview_ids`).
   - On `DROP TABLE ... CASCADE` / `DROP SCHEMA ... CASCADE`, lock every dependent `mv` (`EXCLUSIVE`), its `backing_table` (`EXCLUSIVE`), all child partitions of `backing_table` (`EXCLUSIVE`), and all owned resources (`AppendTableOwnedResourcesMdl`).
3. **`CREATE MATERIALIZED VIEW` MDL**:
   - Acquires `SCHEMA(USAGE)` on target schema, `source_table`'s schema, and `pg_rocksql_internal`; `(TABLE, mv_schema, mv_name)` in `EXCLUSIVE`; `(TABLE, source_schema, source_name)` + child partitions in **`SHARE_ROW_EXCLUSIVE`** (matching `CREATE INDEX`!).
   - **Why `SHARE_ROW_EXCLUSIVE` on `source_table`?** It drains all in-flight `ROW_EXCLUSIVE` DML transactions that started before `CREATE MATERIALIZED VIEW` (and therefore did not know about `mv` or emit `cagg_dirty`!), guaranteeing **zero lost writes** in the creation boundary window!
4. **`ALTER MATERIALIZED VIEW` / `DROP MATERIALIZED VIEW` MDL**:
   - Acquires `(TABLE, mv.schema, mv.name)` in `EXCLUSIVE` (plus `new_name` in `EXCLUSIVE` on `RENAME`), and on `DROP` or `ALTER` touching `columnar_tier_after`/`retention` also locks `backing_table` (+ child partitions on `DROP`) in `EXCLUSIVE` / `SHARE_UPDATE_EXCLUSIVE`.
5. **Refresh MDL (`ContinuousAggManager::AcquireRefreshMdl`)**:
   - Single canonical `AcquireClosureMdl` pass BEFORE `TxnManager::Begin()`:
     - `SCHEMA(SHARE)` on `mv.schema`, `source.schema`, and `pg_rocksql_internal`
     - `(TABLE, mv.schema, mv.name)` in **`SHARE_UPDATE_EXCLUSIVE`** (serializes concurrent refreshes of the same CAGG while allowing concurrent `SELECT`s!)
     - `(TABLE, source.schema, source.name)` + all child partitions in **`ACCESS_SHARE`** (never blocks OLTP `INSERT`/`UPDATE`/`DELETE`!)
     - `(TABLE, "pg_rocksql_internal", mv.backing_table_name)` + all child partitions in **`ROW_EXCLUSIVE`** (compatible with autonomous auto-interval partition creation's `SHARE_UPDATE_EXCLUSIVE`!)

### 6.2 Targeted `PlanCacheManager` Invalidation (`src/server/plan_cache_manager.{hpp,cpp}`)

1. **Matview Epoch Dependency**: Add to `PlanDependencySet`:
   ```cpp
   struct MatviewEpochDep {
     uint32_t matview_id = 0;
     uint64_t schema_epoch = 0;
     uint64_t watermark_epoch = 0;
   };
   std::vector<MatviewEpochDep> matviews;
   ```
2. **Source-Table `cagg_epoch` (`TableEpochDep`)**: Add `uint64_t cagg_epoch = 0` to `TableEpochDep` and `CatalogSnapshot::table_epochs`. `CREATE`/`DROP MATERIALIZED VIEW` bumps ONLY `table_epochs[source_table_id].cagg_epoch` in memory (zero `cf_meta` write to `source_table`), invalidating cached `DELETE` plans on `source_table` so `column_pruning.cpp` preserves `ts_col` and disables `pk_only_fast_path`.
3. **`AstDependencyCollector::Finish()` Full Closure Expansion (`plan_cache_manager.cpp:646-761`)**:
   - For every referenced `mv` (direct or reachable via `v.dep_matview_ids`), record `MatviewEpochDep{mv_id, schema_epoch, watermark_epoch}` into `deps.matviews` **AND** insert both `mv.source_table_id` and `mv.backing_table_id` into `deps.tables` (so auto-created partitions bumping `topology_epoch` or cold seals bumping `storage_generation_epoch` automatically invalidate cached `SELECT ... FROM mv` plans!).
4. **`ValidateDependencies`**: Verifies `snap->GetMatviewEpochs(dep.matview_id)` matches BOTH `schema_epoch` AND `watermark_epoch`, plus `cagg_epoch` on `deps.tables`. Because periodic refreshes advance **only** `mv.watermark_epoch` (via `MatviewDiffersOnlyInWatermark`, leaving global `schema_ddl_epoch` and `source_table.schema_epoch` untouched), a CAGG refresh invalidates **only** cached plans referencing that specific CAGG while guaranteeing `realtime = on` never binds a stale watermark `W`!

---

## 7. Real-Time Fusion, Optimizer Folding & Chunked Refresh Engine

### 7.1 Binder `realtime = on` Expansion (`src/binder/bind_from_join.cpp`)

When `BindCatalogOrVirtualTable` resolves `ResolvedRelationKind::MATVIEW`:

1. Record `mv->matview_id` in active `PlanDependencySet` (and in `view_state` when binding a `CREATE VIEW` body so `ViewCatalogEntry::dep_matview_ids` is populated).
2. **`mv->policy.realtime == false`**:
   - If `!mv->is_populated`: fail immediately with `55000` (`OBJECT_NOT_IN_PREREQUISITE_STATE`, `"materialized view ... has not been populated"`).
   - Otherwise bind directly to `backing_table` (with `allow_internal_backing_access = true` on the scoped `BoundBaseTableRef`).
3. **`mv->policy.realtime == true && !mv->has_materialized_watermark`**:
   - Bind directly to the parsed defining `SELECT` query over `source_table` (returning live exact results even before the first refresh!).
4. **`mv->policy.realtime == true && mv->has_materialized_watermark`**:
   - Let `W = mv->materialized_watermark` (typed literal of `mv->bucket_spec.ts_type_id`).
   - Expand into a `BoundSubqueryTableRef` representing:
     ```sql
     SELECT <col_0>, <col_1>, ..., <col_{k-1}>
     FROM pg_rocksql_internal.__cagg_<mv_id>
     WHERE <bucket_col> < <W>
     UNION ALL
     <defining_query with extra conjunct: ts_col >= <W> (or padded for DST-tz + bucket >= <W>)>
     ```
   - **DST-Timezone Precision Guard**: When `bucket_spec.timezone_name` is a non-fixed-offset DST timezone, the live tail branch adds `ts_col >= W - 26h AND time_bucket(...) >= W` (sound ZoneMap pruning + exact bucket boundary with zero double-counting or gaps at DST transitions!). For UTC / fixed-offset / `INT8` (99.9% of workloads), `ts_col >= W` is exact because `bucket(ts) >= W <=> ts >= W` whenever `W` is bucket-aligned!

### 7.2 Optimizer Empty-Branch Folding (`src/optimizer/rewrites/constant_folding.cpp`)

Stage 3A's `DeriveTimeBucketRangeConjuncts` + `PushDownPredicatesInPlan` + `ApplyEquivalenceClassesInPlan` already push outer `WHERE bucket >= X AND bucket < Y` into both branches of `LogicalUnion` and fold a contradicted branch's `LogicalFilter` into an empty `LogicalValues(rows={})`.

Add 3 minimal, exact algebraic rules inside `ConstantFoldPlan`:
1. **`LogicalProjection(empty LogicalValues)`** -> empty `LogicalValues` preserving projection's `output_bindings` and `output_types`.
2. **`LogicalAggregate(empty LogicalValues)`** -> **strictly when `!agg.group_by.empty() && agg.grouping_sets.empty()`** -> empty `LogicalValues` preserving aggregate's `output_bindings` and `output_types`! (NEVER fold ungrouped `SELECT COUNT(*)` which must emit 1 row!)
3. **`LogicalUnion(ALL)` with empty child**:
   - Both children empty -> empty `LogicalValues` preserving union's `output_bindings` and `output_types`.
   - One child empty, one child live -> replace `LogicalUnion` with `LogicalProjection` remapping the live child's output bindings to the union's `output_bindings` (elided cleanly by existing projection-merge!).

Result verified in `EXPLAIN`:
- Pure historical query (`WHERE bucket < W`): live tail `HashAgg + SeqScan` and `Union` vanish completely -> single `ColumnarScan` / `SeqScan` on `backing_table`!
- Pure real-time tail query (`WHERE bucket >= W`): `backing_table` scan and `Union` vanish completely -> direct `HashAgg` on `source_table`!

### 7.3 `ContinuousAggManager` Chunked Refresh Protocol (`src/server/continuous_agg_manager.{hpp,cpp}`)

#### Refresh Modes

1. **`RefreshIncremental(mv_id, is_manual_refresh)`** (used by background `cagg_refresh_thread_` and `REFRESH MATERIALIZED VIEW [CONCURRENTLY] mv [WITH DATA]`):
   - **Step 1 (Plan Window & Scan `cf_sys`)**:
     - Capture `t_plan = txn_mgr_->CurrentTimestamp()` and `now_us = partition_lifecycle_mgr_->NowUtcPgUsecs()` (sharing the injectable `PartitionClockFn` / `Database::SetPartitionClockForTest` so TTL, tiering, lag, and refresh tests are 100% deterministic with zero sleeps!).
     - Scan `cf_sys["cagg_dirty:<mv_id>:<cts>"]` strictly for `cts <= t_plan`. Collect `(cts, CaggDirtyEntry)` list.
     - Determine `source_max_ts` (O(1) fast path via `source_table` PAX segment ZoneMaps / partition bounds, or fast `SELECT max(ts_col) FROM source_table` if needed when `!is_populated || is_manual_refresh || ts_type == INT8`).
     - Compute target watermark `W_target`:
       - **Temporal**:
         - Background tick: `W_target = BucketFloor(now_us - lag_us)` (never moves backward: `W_target = max(old_W, W_target)`).
         - Manual `REFRESH`: `base_ts = max(now_us, source_max_ts)`; if `lag_us == 0`, `W_target = BucketNext(BucketFloor(base_ts))` (inclusive of the latest bucket so static/historical datasets materialize immediately!); else `W_target = BucketFloor(base_ts - lag_us)`. Ensure `W_target = max(old_W, W_target)`.
       - **`INT8`**:
         - If source has rows: if `lag == 0`, `W_target = BucketNext(BucketFloor(source_max_ts))`; else `W_target = BucketFloor(source_max_ts - lag)`. Ensure `W_target = max(old_W, W_target)`.
         - If source is empty: `is_populated = true` with `has_materialized_watermark = false` (so `SELECT * FROM mv` with `realtime = off` returns 0 rows cleanly rather than `55000`).
     - Build raw dirty windows `D`:
       - If `!mv.is_populated` or any scanned marker has `full_resync == true`:
         - If `full_resync == true`, mark `is_full_resync = true` (Chunk 0 wipes strictly `bucket >= cutoff` — preserving TTL-protected historical rollups — and resets `materialized_watermark` atomically to `c_0_hi`, or to `cutoff` / `unset` when `source_table` is empty after `TRUNCATE`, so concurrent `realtime = on` readers NEVER observe half-wiped empty holes between Chunk 0 and Chunk `m`!).
         - Find `source_min_ts` (via `SELECT min(ts_col) FROM source_table`); if non-empty, enqueue `[BucketFloor(source_min_ts), W_target)`.
       - Otherwise:
         - For each range marker `[min_ts, max_ts]`: enqueue `[BucketFloor(min_ts), BucketNext(BucketFloor(max_ts)))`.
         - If `W_target > old_W`: enqueue advancing window `[old_W, W_target)`.
     - **Coalesce & Clamp Against Raw-TTL + Backing-Retention**:
       - Compute `cutoff`:
         - `backing_cutoff`: if `mv.policy.has_retention`, `BucketCeil(now_us - backing_retention_us)`.
         - `source_ttl_cutoff`: read `cf_sys["ttl_dropped_upper:<source_table_id>"]` (if present -> `BucketCeil(dropped_upper)`), combined with `source_table`'s live `retention` if configured (`BucketCeil(now_us - source_retention_us)`).
         - `cutoff = max(backing_cutoff, source_ttl_cutoff)` (for temporal columns).
       - Sort & merge overlapping/adjacent intervals in `D`, then **clip** every interval `[lo, hi)` to `[max(lo, cutoff), min(hi, W_target))` (discarding empty intervals!).
         - **Critical invariant**: If a dirty marker's `[min_ts, max_ts]` lies strictly in `[W_target, +∞)` (still inside the live lag tail), it is **NOT** clipped away permanently — its `cf_sys["cagg_dirty:<mv_id>:<cts>"]` key is **retained** until a future refresh advances `W_target` past `BucketNext(BucketFloor(max_ts))`!
         - Conversely, if a dirty marker lies strictly below `cutoff` (permanently clamped by TTL), its marker IS eligible for deletion once committed so it doesn't accumulate forever in `cf_sys`.
   - **Step 2 (Chunk Partitioning)**:
     - Split each clipped window `[lo, hi)` into bounded chunks of at most `kMaxBucketsPerChunk = 24` buckets (aligned to backing `partition_interval` boundaries when smaller so each chunk touches at most 1 backing partition and holds minimal `work_mem` / undo state).
     - Track for each scanned `cf_sys` marker (`cts <= t_plan`) whether its entire `[lo, hi)` is `<= W_target` (fully covered by this refresh) and record the index of the **final chunk** that finishes covering it.
   - **Step 3 (Per-Chunk Atomic `REPEATABLE READ` Execution)**:
     - For each chunk `[c_lo, c_hi)` (or one metadata/wipe commit when `D` is empty but `is_full_resync`, `W_target > old_W`, `!is_populated`, or clamped markers can be pruned):
       1. Acquire single-pass canonical refresh MDL via `AcquireRefreshMdl(mv_id)` (`SHARE_UPDATE_EXCLUSIVE` on `mv`, `ACCESS_SHARE` on `source` + children, `ROW_EXCLUSIVE` on `backing` + children).
       2. Re-read `mv` from live `Catalog` under MDL; abort cleanly if `mv` was dropped or `schema_epoch` changed incompatibly.
       3. Open native **`REPEATABLE READ`** transaction `refresh_txn` (`read_ts >= t_plan`, automatically pinned in `ActiveTxnRegistry` against MVCC GC, seeing every source commit `<= t_plan`!).
       4. Run under `WorkloadTier::L2_OLAP` + `RootMemoryPool` + `allow_internal_backing_access = true`, wiring `ExecCallbacks::ensure_auto_partition` -> `PartitionLifecycleManager::EnsureAutoPartitionForRow` (fully compatible with `ROW_EXCLUSIVE` on `backing_table`, handling multi-partition DST chunks automatically!):
          - If `is_full_resync` on Chunk 0: if `cutoff` is absent, wipe backing partitions in O(1) via `TruncateTableInTxn` (skipping `cagg_dirty`); else `DELETE FROM pg_rocksql_internal.__cagg_<mv_id> WHERE <bucket_col> >= $cutoff;`
          - Else: `DELETE FROM pg_rocksql_internal.__cagg_<mv_id> WHERE <bucket_col> >= $c_lo AND <bucket_col> < $c_hi;` (note: if a historical late write targets a backing partition already sealed to `COLD` PAX, Stage 2B's `S_patch` tombstone + `S_delta` overlay handles `DELETE` + `INSERT` transparently with full ACID visibility!).
          - `INSERT INTO pg_rocksql_internal.__cagg_<mv_id> <defining_query filtered to [c_lo, c_hi)>;` (automatically leveraging Stage 1B Partition Pruning and Stage 2A PAX ZoneMaps on `source_table`!).
       5. Stage updated `MaterializedViewCatalogEntry` in `refresh_txn`:
          - Advance `materialized_watermark`: on normal incremental refresh, never regresses (`old_W` preserved when recomputing historical dirty buckets `< old_W`; advances chunk-by-chunk to `c_hi` when progressing `[old_W, W_target)`). On `is_full_resync` Chunk 0, resets cleanly to `c_0_hi` (or `cutoff` / unset when `source_table` is empty), then advances chunk-by-chunk to `W_target` so concurrent `realtime = on` readers never see half-wiped holes! Sets `is_populated = true`, `last_refresh_commit_ts`, `last_refresh_wall_us`, bumping **only** `watermark_epoch`.
       6. Delete in `refresh_txn`'s `sys_mutations_` ONLY those `cf_sys["cagg_dirty:<mv_id>:<cts>"]` keys (`cts <= t_plan`) whose final covering chunk is THIS chunk (and whose `max_ts` is `< W_target`!). **NEVER** delete markers with `cts > t_plan` or with unmaterialized tail `>= W_target`.
       7. Commit `refresh_txn` atomically via `TxnManager::Commit()`! Release MDL before the next chunk so concurrent DDL isn't starved.

2. **`RefreshWithNoData(mv_id)`** (`REFRESH MATERIALIZED VIEW mv WITH NO DATA`):
   - Acquires `EXCLUSIVE` MDL on `mv` + `backing_table` + children.
   - Single atomic transaction: calls O(1) `Catalog::TruncateTableInTxn` on each backing child partition (reclaiming `.pax` files in O(1) via `DeferredDropQueue` without writing per-row `S_patch` tombstones, skipping `cagg_dirty` emission), deletes all `cf_sys["cagg_dirty:<mv_id>:*"]` keys, sets `is_populated = false`, `has_materialized_watermark = false`, bumps `watermark_epoch`, commits.

3. **`RefreshWindow(mv_id, opt_start, opt_end)`** (`SELECT rocksql_refresh_continuous_aggregate(mv, start, finish)`):
   - Validates `!is_read_only_txn` (`25006`), `!in_explicit_txn && !lock_mgr->OwnerHoldsAnyLock(outer_txn_id)` (`25001`), and `!is_parallel_worker` (`0A000`).
   - Resolves `mv` (supporting both `'mv_name'` via `search_path` and `'schema.mv_name'`), validates type match against `mv.bucket_spec.ts_type_id` (`22023` on mismatch or `start >= end`).
   - Aligns `[start, end)` to `[BucketFloor(start), BucketCeil(end))` (using `min_ts` / `BucketNext(BucketFloor(max_ts))` when `start`/`end` is `NULL`).
   - **Unpopulated Prefix Guard**: If `!mv.is_populated` and `opt_start` is non-NULL and `source_table` has rows with `BucketFloor(source_min_ts) < aligned_start`, reject with `55000` (`OBJECT_NOT_IN_PREREQUISITE_STATE`, `"cannot refresh a partial window with start > min(ts) on an unpopulated continuous aggregate; pass NULL as window_start or run REFRESH MATERIALIZED VIEW first"`) so `materialized_watermark` never hides unrefreshed earlier history!
   - Clamps against raw-TTL + backing-retention `cutoff`, runs the exact same chunked `REPEATABLE READ` recomputation loop, advances `materialized_watermark` if the refreshed window extends contiguously past `old_W` (or initializes `materialized_watermark = aligned_end` when `!is_populated` and prefix-complete), deletes fully-covered `cf_sys["cagg_dirty:*"]` markers (`cts <= t_plan`), and returns the total number of buckets refreshed (`int64_t`).

### 7.4 Background Scheduling & GUC Configuration

- **GUC `rocksql.cagg_refresh_interval_ms`** (`GLOBAL_ADMIN`, integer, default `5000`, range `[0, 3600000]`, `0` disables background polling) + `DbConfig::cagg_refresh_interval_ms`:
  - Stored as `std::atomic<int64_t>` inside `ResourceScheduler` / `ContinuousAggManager` and wired into `GucRegistry` (`GLOBAL_ADMIN`, matching `rocksql.pax_enable_ts_codecs` from Stage 3B).
- **`ResourceScheduler` 6th Maintenance Slot**:
  - `cagg_refresh_thread_` wakes every `cagg_refresh_interval_ms` (interruptible via `cv`), iterates all CAGGs whose `policy.refresh_interval_ms > 0` and `(now_us - last_refresh_wall_us >= policy.refresh_interval_ms * 1000)` (or that have pending `cf_sys["cagg_dirty:*"]` markers and elapsed >= `refresh_interval_ms`), and invokes `ContinuousAggManager::RefreshIncremental(mv_id, /*is_manual=*/false)` under `WorkloadTier::L2_OLAP`.
  - Exposes `Database::RunCaggRefreshNow()` (serialized via `cagg_refresh_run_mu_`) for deterministic integration tests without sleep flakiness!
  - Joined in Step 1 of `Database::~Database()` via `resource_scheduler_->Stop()` before `CooperativeScheduler` / `TxnManager` / `ColumnarManager` teardown.

---

## 8. File Ownership, TU-LOC Budget & Compile-Firewall Matrix

| File | Action | Responsibility & Firewall / LOC Notes |
| :--- | :---: | :--- |
| `src/common/types/cagg_types.hpp` | New | Pure POD `CaggBucketFuncKind`, `CaggBucketSpec`, `ContinuousAggPolicy` (zero non-`common/base,types` includes) |
| `src/common/base/config.hpp` | Edit | Add `kDefaultCaggRefreshIntervalMs = 5000` & `DbConfig::cagg_refresh_interval_ms` |
| `src/common/obs/engine_telemetry.hpp` | Edit | Add `ContinuousAggTelemetryRow` & `EngineTelemetryProvider::GetContinuousAggStats()` |
| `src/storage/key_codec.hpp` | Edit | Add `kMetaMatviewKind = 'M'`, `EncodeMetaMatviewKey`, `EncodeCaggDirtyKey`, `EncodeTtlDroppedUpperKey` |
| `src/catalog/sequence_manager.{hpp,cpp}` | Edit | Add `kNextMatviewIdKey` & `AllocateMatviewId()` |
| `src/txn/txn_cagg_dirty_tracker.hpp` | New | Savepoint-aware `TxnCaggDirtyTracker` (zero upward includes) |
| `src/txn/txn.{hpp,cpp}`, `txn_manager.cpp`, `txn_commit_pipeline.cpp`, `txn_commit_barrier.cpp` | Edit | Wire `cagg_dirty_tracker_` + `TxnDdlJournal::sys_mutations_` across savepoints, `Commit` guards, and ALL 3 commit paths |
| `src/catalog/proto/catalog.proto` | Edit | Add `TableCatalogEntryPb.is_internal_backing = 32`, `ViewCatalogEntryPb.dep_matview_ids = 11`, `MaterializedViewCatalogEntryPb` |
| `src/catalog/catalog_types.hpp`, `catalog_store.{hpp,cpp}`, `catalog_snapshot.cpp`, `catalog_ddl_commit.cpp` | Edit | `MaterializedViewCatalogEntry`, `ResolvedRelationKind::MATVIEW`, derived `caggs_by_source_table_id` & `matview_by_backing_table_id`, `EnsureInternalSchema`, `MatviewDiffersOnlyInWatermark`, `TableDiffersOnlyIn*` |
| `src/catalog/catalog_codec_matview.cpp` | New | Protobuf encode/decode for `MaterializedViewCatalogEntry` (added to `PROTOBUF_CPP_ALLOWLIST` + `catalog_codec_internal.hpp` regex; keeps `catalog_codec.cpp` untouched in size) |
| `src/catalog/catalog_ddl_matview.cpp` | New | `CreateMaterializedView`, `AlterMaterializedView`, `DropMaterializedView`, `UpdateMaterializedViewWatermark` (added to `catalog_store_internal.hpp` regex) |
| `src/catalog/catalog_ddl_table.cpp`, `src/ddl/{alter_table_executor.cpp,alter_table_columns.cpp,ddl_executor.cpp}` | Edit | Column-level `dep_source_col_ids` + `DROP NOT NULL` + `RENAME` guards (`2BP01`), `DROP TABLE`/`DROP SCHEMA` `RESTRICT`/`CASCADE` for dependent CAGGs, `TRUNCATE` `full_resync` / child-partition bounded dirty marker |
| `src/catalog/pg_catalog/{pg_catalog_virtual.hpp,pg_live_catalog_tables.cpp,rocksql_telemetry_views.cpp}` | Edit | `PgMatviewOid` (`400M+id`), `pg_class` (`relkind='m'`), `pg_attribute`, and `pg_catalog.rocksql_continuous_aggregates` |
| `src/server/database.cpp`, `src/columnar/columnar_manager.cpp` | Edit | Remap `is_internal_backing` tables to user-facing `(mv.schema, mv.name)` in `Database::GetPaxEncodingStats` + helper to count backing PAX segments/bytes |
| `src/function/{cagg_refresh_provider.hpp,function_context.hpp,builtins/pg_catalog.cpp}` | New/Edit | Abstract `CaggRefreshProvider` interface + `rocksql_refresh_continuous_aggregate` SQL function (zero `server/`/`execution/` includes in `src/function/`) |
| `src/parser/{ast.hpp,parse_stmt.cpp,parse_ddl.cpp}` + `src/parser/parse_ddl_matview.cpp` | Edit/New | Parse `CREATE`/`REFRESH`/`ALTER`/`RENAME`/`DROP MATERIALIZED VIEW` (keeps `parse_ddl.cpp < 2,500` LOC) |
| `src/binder/{bind_ddl.cpp,bind_from_join.cpp,binder.hpp}` | Edit | Validate defining query, enforce `pg_rocksql_internal` access guard (`42501`), reject DML/`TRUNCATE` on matview (`42809`), expand `realtime = on/off` |
| `src/optimizer/rewrites/{column_pruning.cpp,constant_folding.cpp}` | Edit | Preserve dependent CAGG `ts_col` in single-table `DELETE`; add 3 empty-branch folding rules (`Projection`/`GroupedAggregate`/`Union`) |
| `src/execution/operators/cagg_dirty_hook.hpp` | New | Ultra-thin shared DML dirty-tracking hook (zero `rocks_engine.hpp`/`server/`/`optimizer/` includes) |
| `src/execution/operators/{insert.cpp,update.cpp,delete.cpp,append_only_write_buffer.cpp,partition_update.cpp}`, `src/execution/fk_enforcer.cpp`, `src/ddl/ddl_partition_executor.cpp` | Edit | Wire `CaggDirtyHook` across all write paths + disable `pk_only_fast_path` in `delete.cpp` when dependent CAGGs exist (`insert.cpp <= 2,500` LOC) |
| `src/server/continuous_agg_manager.{hpp,cpp}` | New | Chunked `REPEATABLE READ` refresh engine, `RefreshIncremental`/`RefreshWithNoData`/`RefreshWindow`, `CaggRefreshProvider` impl, TTL clamping |
| `src/server/{metadata_lock_planner.cpp,plan_cache_manager.{hpp,cpp},partition_lifecycle_manager.cpp,resource_scheduler.{hpp,cpp},database.{hpp,cpp},session.{hpp,cpp},session_txn.cpp,guc_registry.cpp}` | Edit | Canonical MDL closures, `MatviewEpochDep` PlanCache, `ttl_dropped_upper` persistence, `cagg_refresh_thread_`, `rocksql.cagg_refresh_interval_ms` GUC, `GetContinuousAggStats()` |
| `scripts/check_layer_deps.py` & `CMakeLists.txt` | Edit | Allowlist `catalog_codec_matview.cpp` & `catalog_ddl_matview.cpp`; add new sources, tests, and `bench_timeseries` |

---

## 9. Verification, Crash-Recovery, Example & Benchmark Plan

### 9.1 Unit Tests (`tests/unit/cagg_unit_test.cpp` & `tests/unit/virtual_catalog_test.cpp`)
- `TxnCaggDirtyTracker`: statement commit/rollback, nested `SAVEPOINT` / `ROLLBACK TO SAVEPOINT` / `RELEASE SAVEPOINT`, multi-row coalescing per `cagg_id`, `full_resync` flag dominance, binary key/value round-trip.
- `MaterializedViewCatalogEntry` Protobuf round-trip (`catalog_codec_matview.cpp`), `MatviewDiffersOnlyInWatermark` epoch isolation, `pg_rocksql_internal` safe bootstrap when `schema_id = 2` is already occupied by a user schema.
- `ConstantFolding` empty-branch elimination (`Projection(Empty)`, grouped `Aggregate(Empty)`, ungrouped `COUNT(*)` NOT folded, `Union(Empty, Live) -> Live`).
- `VirtualCatalogTest`: update built-in virtual table count `42u -> 43u` and verify `pg_catalog.rocksql_continuous_aggregates` column schema.

### 9.2 End-to-End Integration Tests (`tests/integration/timeseries_stage3c_test.cpp`)
1. **Full DDL, Reloption & Error Contract Matrix**:
   - `CREATE MATERIALIZED VIEW ... WITH (continuous = on, ...)` (`WITH DATA` & `WITH NO DATA`), `continuous = off` -> `0A000`, tx-block rejection (`25001`), unpopulated `realtime = off` -> `55000`, `ALTER SET/RESET/RENAME`, `DROP [CASCADE|RESTRICT]`, direct access to `pg_rocksql_internal.*` -> `42501`, DML/`TRUNCATE` on matview -> `42809`.
   - Column-level dependency enforcement (`dep_source_col_ids`): `ADD COLUMN` & `DROP COLUMN` of unreferenced column succeed; `DROP COLUMN` / `ALTER TYPE` of referenced column -> `2BP01`; `DROP TABLE ... RESTRICT` -> `2BP01`; `DROP TABLE ... CASCADE` removes CAGG + backing table + `cf_sys` markers.
2. **Universal Source-Mode & Write-Path Oracle Parity**:
   - Identical continuous aggregate verified against exact SQL oracle across ALL 4 source modes (`NONE`, `REPLICA`, `TIERED`, `APPEND_ONLY USING pax`), covering:
     - Out-of-order late writes (`ts < W`) absorbed on next refresh
     - `UPDATE` (moving rows across bucket boundaries!), `DELETE` (verifying `column_pruning` & `delete.cpp` fix!), `ON CONFLICT DO UPDATE`
     - Cross-partition `UPDATE` & `FkEnforcer` `ON DELETE CASCADE` / `ON UPDATE CASCADE`
     - `APPEND_ONLY` Direct-to-PAX bulk loads & large spilled txns (`ExecuteLargeTxnChunkedCommit`)
     - `ALTER TABLE ... ATTACH PARTITION` & `TRUNCATE TABLE` (`full_resync`)
     - Nullable `GROUP BY` keys + ALL aggregates (`COUNT`, `SUM`, `AVG`, `MIN`, `MAX`, `FIRST`, `LAST`, `COUNT(DISTINCT)`, `COUNTER_DELTA`, `RATE`, `FILTER`) + `INT8` buckets + DST timezone buckets!
3. **`realtime = on` Fusion, Dead-Branch `EXPLAIN` & `PlanCache` Invalidation**:
   - Verify `EXPLAIN` eliminates live-tail branch for `WHERE bucket < W` and eliminates backing-table branch for `WHERE bucket >= W`, and triggers both Partition Pruning and PAX ZoneMaps.
   - Prepared statement (`PREPARE` / `EXECUTE`) across watermark advances verifies targeted `watermark_epoch` invalidation without invalidating unrelated table plans.
4. **Backing `TIERED` Hot->Cold Auto-Sealing, Independent Raw TTL Clamping & `rocksql_refresh_continuous_aggregate`**:
   - Trigger Stage 1C TTL drop of an old raw partition on `source_table` (`cf_sys["ttl_dropped_upper:*"]` written), verify historical rollups remain intact, inject a stray late write into the dropped raw day, run refresh, and prove the preserved historical rollup is NOT overwritten!
   - Verify backing partitions seal to `COLD` PAX via `columnar_tier_after` and show `DELTA_OF_DELTA`/`ALP` in `pg_catalog.rocksql_pax_encoding_stats`.
   - Verify `SELECT rocksql_refresh_continuous_aggregate(...)` refreshes a targeted window and rejects execution inside `BEGIN ... COMMIT` (`25001`).
5. **Concurrent Refresh + OLTP Writers + Readers**:
   - Multi-threaded TSan stress test: concurrent `INSERT`/`UPDATE`/`DELETE` writers on `source_table`, concurrent `SELECT` readers on `mv` (`realtime = on`), and concurrent background + manual refreshes — verifying zero data races, zero deadlocks, and exact final oracle parity.

### 9.3 Real `SIGKILL` Crash-Recovery Tests (`tests/integration/sigkill_crash_recovery_test.cpp`)
- Extend RockSQL's existing `fork() + execve()` `SIGKILL` crash harness with 3 CAGG fault-injection scenarios:
  1. `SIGKILL` immediately after source commit (`cagg_dirty` durable in `cf_sys`, before refresh) -> reopen & refresh -> 100% parity.
  2. `SIGKILL` mid-refresh chunk (after `INSERT` into backing table, before chunk commit) -> reopen -> zero partial/duplicate buckets, dirty marker still present -> refresh recovers cleanly.
  3. `SIGKILL` between chunk `k` and chunk `k+1` of a multi-chunk refresh -> reopen -> `W == c_k_hi`, chunks `0..k` durably visible, remaining chunks resume idempotently.

### 9.4 Runnable Example & Full Stage 3 Micro-Benchmark
- **`examples/18_timeseries_analytics_and_cagg.sql`**: End-to-end showcase covering `APPEND_ONLY USING pax` telemetry ingest, `time_bucket` pruning, `first`/`last`/`rate`, `time_bucket_gapfill` + `locf`/`interpolate`, `pg_catalog.rocksql_pax_encoding_stats`, and `CREATE MATERIALIZED VIEW ... WITH (continuous = on, realtime = on)` + `pg_catalog.rocksql_continuous_aggregates`.
- **`benchmarks/micro/bench_timeseries.cpp`**: Google Benchmark suite comparing `time_bucket` pruning speedup, `PhysicalGapfillNode` vs SQL `LEFT JOIN`, and Continuous Aggregate `SELECT` (`realtime = on` / `off`) vs raw-table full aggregation.

### 9.5 Final Verification Gate
- `python3 scripts/check_layer_deps.py` exit `0` (0 cycles, 0 firewall violations, 0 new `> 2,500`-LOC TU warnings).
- Default build: all unit suites (`rocksql_storage_txn_tests`, `rocksql_execution_tests`, `rocksql_frontend_opt_tests`, `rocksql_engine_unit_tests`, `rocksql_server_wire_tests`), `TimeSeriesStage3C*`, `TimeSeriesStage3A*`, `TimeSeriesStage3B*`, `ColumnarStage2*`, `SigkillCrashRecovery*`, plus `bench_timeseries` smoke run.
- ASan + UBSan (`ASAN_OPTIONS=detect_container_overflow=0`): `CaggUnitTest.*`, `TimeSeriesStage3C*`.
- TSan: `CaggUnitTest.*`, `TimeSeriesStage3C*` (including multi-threaded refresh + OLTP + reader stress test).
- Whole-branch adversarial code review by a fresh `research` subagent.
