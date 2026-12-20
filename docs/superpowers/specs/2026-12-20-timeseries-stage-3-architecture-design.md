# Native Time-Series Engine (Stage 3: 3A / 3B / 3C) — Long-Term Architecture Design Specification

**Date:** 2026-12-20
**Status:** Approved (Builder Check Completed)
**Scope:** Full 3-Milestone (`3A`, `3B`, `3C`) Long-Term Architecture for Native Time-Series Analytics, Lossless Floating-Point & Delta-of-Delta PAX Codecs, and Incremental Continuous Aggregates on top of RockSQL's Declarative Partitioning & Three-Mode Columnar Engine (`Stages 1A–2C`)
**Target Location:** `docs/superpowers/specs/2026-12-20-timeseries-stage-3-architecture-design.md`

---

## 1. Intent, Context & Positioning

With **Stages 1A–1C** (Declarative `RANGE`/`LIST`/`HASH` Partitioning, Static & Dynamic Partition Pruning, Parallel Partitioned Scans, Auto-Interval Partition Creation, and Background O(1) TTL `retention`) and **Stages 2A–2C** (`columnar_order_by` Clustering Sort Key, `cf_sys` PAX Segment Ledger, `TIERED` Hot/Cold Storage with `S_patch` & `PaxPkBloomFilter`, and `APPEND_ONLY USING pax` Direct-to-PAX High-Throughput Ingest) landed and verified, RockSQL already owns the hardest 80% of a production Time-Series engine — alongside native `TIMESTAMP`/`TIMESTAMPTZ`/`INTERVAL`, `PhysicalAsOfJoinNode`, full SQL Window Frames, and vectorized `PAX` execution.

**Stage 3 (Pillar 3)** closes out RockSQL's **Level 1 + Level 2 + Three-Mode PAX** time-series roadmap, delivering a complete **PostgreSQL + TimescaleDB-class analytical time-series engine** with ClickHouse/DuckDB-grade columnar compression and single-copy direct-to-PAX ingest:

- **Stage 3A — Time-Series SQL Primitives, Monotonic Pruning Pushdown & Streaming `PhysicalGapfillNode`**:
  - Temporal `generate_series(start, stop, step)` overloads (`TIMESTAMP`/`TIMESTAMPTZ` + `INTERVAL`).
  - `date_bin` (PG 14+) and `time_bucket` (TimescaleDB-compatible arbitrary stride, origin/offset, timezone, and `INT8` overloads) with **optimizer monotonicity range pushdown** so `WHERE time_bucket(...) >= ...` automatically fires Partition Pruning and PAX Segment/RowGroup/Mini-Block ZoneMap pruning — even on single-table queries, joins, and Continuous Aggregate `UNION ALL` views.
  - Native time-ordered aggregates: `first(val, ts)` / `last(val, ts)` (with `arg_min`/`arg_max` aliases), monotonic counter `counter_delta(val, ts)` & `rate(val, ts)` (with reset detection), and `lttb(ts, val, resolution)` visual downsampling.
  - Native streaming `PhysicalGapfillNode` supporting `time_bucket_gapfill(...)`, `locf(expr)`, and `interpolate(expr)` in O(1) memory per group for synthetic gap emission without Cartesian `LEFT JOIN` blowups.
- **Stage 3B — PAX Time-Series Lossless Encodings (`DELTA_OF_DELTA`, `ALP`, `CHIMP128`)**:
  - Extends `PaxEncoding` (`src/columnar/`) backward-compatibly with three lossless, bit-exact codecs:
    - `PAX_ENCODING_DELTA_OF_DELTA (5)` for regular-cadence integer, timestamp, and `_commit_ts` columns (down to 0 payload bits per Mini-Block for constant-cadence streams).
    - `PAX_ENCODING_ALP (6)` (Adaptive Lossless floating-Point, SIGMOD 2024) for decimal-sampled `FLOAT8` metrics (3x–6x compression + SIMD-friendly vectorized decode).
    - `PAX_ENCODING_CHIMP128 (7)` (VLDB 2022 improved Gorilla XOR) for high-precision / non-decimal `FLOAT8` signals.
  - Self-contained strictly inside `src/columnar/`, automatically benefiting all three storage modes (`REPLICA`, `TIERED`, `APPEND_ONLY`) with zero on-disk migration for existing `.pax` segments.
- **Stage 3C — Incremental Continuous Aggregates (Rollup Materialized Views)**:
  - Standard PostgreSQL `CREATE MATERIALIZED VIEW ... WITH (continuous = on, ...)`, `REFRESH MATERIALIZED VIEW`, `ALTER MATERIALIZED VIEW`, and `DROP MATERIALIZED VIEW` syntax (parsed natively by `libpg_query`, `pg_class.relkind = 'm'`).
  - Backed automatically by a hidden internal **`TIERED` range-partitioned table** in reserved schema `pg_rocksql_internal` (reusing Stage 1C + Stage 2B): active/dirty buckets live in `HOT` RocksDB for ACID idempotent bucket recomputation, older buckets automatically seal to `COLD` PAX via `columnar_tier_after`, and expired rollup history drops in O(1) via `retention`.
  - Durable, crash-safe dirty-bucket range tracking (`cf_sys["cagg_dirty:*"]`) wired into ALL three commit paths (`ExecuteDmlGroupBatch`, `ExecuteBarrierDdlCommit`, `ExecuteLargeTxnChunkedCommit`) and ALL write paths (including `APPEND_ONLY` Direct-to-PAX, partition DML, `ON CONFLICT DO UPDATE`, FK cascades, and `ATTACH PARTITION`).
  - Optional **`realtime = on`** query fusion: transparently rewrites queries on the continuous aggregate into a disjoint `UNION ALL` of `[bucket < watermark from backing table]` and `[ts >= watermark live tail aggregation from source table]`, with targeted `PlanCacheManager` watermark-epoch invalidation and raw-vs-rollup retention safety.

### Goals

1. **Zero-Friction PostgreSQL & TimescaleDB Ergonomics**: Standard PG `date_bin`, `generate_series`, `CREATE/REFRESH/ALTER/DROP MATERIALIZED VIEW`, and familiar `time_bucket`, `time_bucket_gapfill`, `locf`, `interpolate`, `first`/`last`, `arg_min`/`arg_max` SQL surface.
2. **End-to-End Pruning Synergy**: `time_bucket` predicates and Continuous Aggregate queries (`realtime = on`) compose seamlessly with Stage 1B Partition Pruning and Stage 2A PAX ZoneMaps without disabling CBO pushdowns.
3. **Bit-Exact Lossless Compression**: Every `FLOAT8` bit pattern (`-0.0`, `+0.0`, subnormals, `±Inf`, arbitrary `NaN` payloads) and every `INT64_MIN..INT64_MAX` integer/timestamp round-trips bit-identically through `DELTA_OF_DELTA`, `ALP`, and `CHIMP128` with zero UBSan warnings.
4. **Universal Source-Mode Compatibility for Continuous Aggregates**: Continuous Aggregates work identically over `NONE` (plain Heap), `REPLICA`, `TIERED`, and `APPEND_ONLY USING pax` source tables (both standalone and partitioned), surviving `SIGKILL` with zero lost dirty-bucket notifications and zero partial buckets.

### Non-Goals (Explicitly Deferred)

- **PromQL-style transparent Series dictionary decomposition**: Deferred beyond Stage 3; users can model normalized `(series_id, ts, val)` + `series_meta` tables in SQL.
- **External TSDB wire ingestion protocols** (InfluxDB Line Protocol, Prometheus Remote Write, OTLP gRPC): Deferred to a separate server ingestion adapter layer; Stage 3 uses PG Wire v3 and `COPY` (CSV/JSONL/XLSX).
- **Hierarchical Continuous Aggregates** (a Continuous Aggregate built on top of another Continuous Aggregate): Deferred beyond Stage 3C; Stage 3C requires the source relation to be a concrete or partitioned base table (catalog metadata is structured so stacked CAGGs can be added later without on-disk migration).
- **Cross-window `locf` historical lookback outside `[start, finish]`**: In Stage 3A, `locf()` carries forward the last non-NULL bucket *within* the queried `[start, finish]` window (leading empty buckets remain `NULL`), keeping `PhysicalGapfillNode` strictly single-pass.
- **General-purpose non-continuous Materialized Views** (`CREATE MATERIALIZED VIEW` without `continuous = on`, arbitrary multi-table joins): Out of Stage 3C scope; `CREATE MATERIALIZED VIEW` without `continuous = on` returns `0A000` (`FEATURE_NOT_SUPPORTED`) while sharing the exact `MaterializedViewCatalogEntry` (`relkind = 'm'`) catalog foundation for future static matviews.
- **Multi-table `JOIN`s inside Continuous Aggregate defining queries**: Stage 3C defining queries target a single base table (standalone or partitioned) with optional immutable `WHERE` predicates and `GROUP BY time_bucket(...) [, group_cols...]`.

### Anti-Goals (Hard Invariants)

1. **Zero Compile-Firewall Regressions** (`python3 scripts/check_layer_deps.py` MUST exit 0 with 0 SCCs, 0 firewall violations, and 0 new >2,500-LOC TU warnings):
   - Stage 3A functions live strictly under `src/function/` (self-contained leaf, zero `storage/`/`txn/`/`catalog/`/`columnar/` includes). Temporal `generate_series` in `src/function/builtins/table.cpp` calls `datetime_utils::AddIntervalToTimestamp` / `AddIntervalToTimestampTz` in `src/common/types/value.hpp` (NEVER `datetime_internal.hpp`, which is private to `datetime*.cpp`).
   - Stage 3B codecs live strictly under `src/columnar/` (`pax_ts_codecs.{hpp,cpp}`, `pax_encoder.cpp`, `pax_decoder.cpp`, `pax_format.hpp`, `columnar.proto`). `scripts/check_layer_deps.py`'s `pax_codec_internal.hpp` allowlist regex is extended explicitly to include `pax_ts_codecs\.cpp`. Zero `rocksdb/`/`server/`/`session_config.hpp` includes in `src/columnar/`.
   - Stage 3C POD structs live in `src/common/types/cagg_types.hpp` (NEVER loose root `src/common/`, preserving the 4-tier acyclic leaf). Catalog metadata lives in `src/catalog/` (splitting matview protobuf codec into `src/catalog/catalog_codec_matview.cpp` and matview parsing into `src/parser/parse_ddl_matview.cpp` so `catalog_codec.cpp`, `parse_ddl.cpp`, and `insert.cpp` never breach TU size caps). Refresh execution lives in `src/server/` (`continuous_agg_manager.{hpp,cpp}`).
   - `sizeof(LogicalType)` remains unchanged (24 bytes).
   - Protobuf extensions (`columnar.proto`, `catalog.proto`) use strictly fresh tag numbers and remain backward-compatible with pre-existing on-disk files.
2. **Global Engine Lock Hierarchy DAG Integrity**:
   - All materialized views share **`MdlObjectDomain::TABLE`** (`LockResourceKind::RELATION`) with tables and views (matching `src/server/mdl_extractor.hpp`), preventing `TABLE <-> VIEW <-> MATVIEW` AB-BA cycles and name-collision races.
   - Background `cagg_refresh_thread_` MUST NEVER hold `Catalog` locks across query execution, disk I/O, or `TxnManager::Commit`, MUST run under `WorkloadTier::L2_OLAP` + `RootMemoryPool` accounting, and MUST acquire ALL refresh MDL targets (`SCHEMA`, `mv`, `source_table` + children, `backing_table` + children) in **one** canonical `AcquireClosureMdl` pass strictly BEFORE `TxnManager::Begin()`.
3. **Zero Silent Precision Loss or Data Corruption**:
   - `ALP` encoder and decoder invoke the **exact same** two-multiply inline `DecodeAlpValue(int_val, e, f)` formula and verify `std::isfinite(v) && std::abs(scaled) <= kMaxSafeInt` strictly *before* `FastRoundToInt64` (zero 1-ULP mismatch, zero UBSan `float-cast-overflow`).
   - `DELTA_OF_DELTA` uses unsigned modular `uint64_t` arithmetic everywhere (zero signed-overflow UB) and is decoded in BOTH `DecodePaxMiniBlockToVector` AND `DecodePaxMiniBlockCommitTs`.
   - `SIGKILL` during a Continuous Aggregate refresh leaves `backing_table`, `materialized_watermark`, and `cf_sys["cagg_dirty:*"]` atomically consistent (all-or-nothing per chunk transaction).

---

## 2. Architectural Approaches & Key Decisions

### Decision 1 (Stage 3A): Gapfill Execution — Dedicated Streaming `PhysicalGapfillNode` vs. Pure SQL `LEFT JOIN`

- **Option A — Dedicated Streaming `PhysicalGapfillNode` (`time_bucket_gapfill` + `locf` + `interpolate`) [Selected]**:
  - Recognizes `time_bucket_gapfill(width, ts[, start, finish])` in `GROUP BY` and `locf(agg_expr)` / `interpolate(agg_expr)` post-aggregation wrappers during binding and optimization.
  - Inserts a streaming `PhysicalGapfillNode` directly above `Sort(group_keys ASC NULLS FIRST, bucket ASC)` over `HashAgg`/`StreamAgg`, propagating output `OrderSpec` upward so redundant outer `Sort`s are eliminated.
  - **Why chosen**:
    1. Matches TimescaleDB SQL ergonomics verbatim without requiring users to hand-write `generate_series` cross-joins + `LEFT JOIN` + `IGNORE NULLS` window frames.
    2. Lazy synthetic bucket emission keeps memory strictly O(1) for `locf` and bounded strictly to observed-NULL anchor buffering (never buffering 1M synthetic gap rows!) for `interpolate`.
    3. Preserves full Partition Pruning and PAX ZoneMap pruning on the input scan before aggregation.
- **Option B — SQL-Only `generate_series` + `LEFT JOIN` + Window Functions (Rejected)**:
  - Verbose SQL and large intermediate hash/merge joins on sparse multi-device grids.

### Decision 2 (Stage 3B): PAX Floating-Point Compression — `ALP` Primary + `CHIMP128` Fallback vs. Gorilla/Chimp Only

- **Option A — Adaptive `ALP` (SIGMOD 2024) + `CHIMP128` (VLDB 2022) + `DELTA_OF_DELTA` [Selected]**:
  - Note on RockSQL types: RockSQL has no separate `TypeId::FLOAT4` or `TypeId::INT2` (`REAL`/`FLOAT4` maps to `TypeId::FLOAT8`; `SMALLINT` maps to `INT4`/`INT8`). All floating-point PAX codecs target `TypeId::FLOAT8` cleanly with zero dead code.
  - For `FLOAT8` Mini-Blocks: `PaxEncoder` evaluates `ALP` first via 64-row two-level sampling; if exceptions `<= 15%` and size beats alternatives, emits `PAX_ENCODING_ALP` (`FOR_BITPACK` integerized mantissas + raw-bit exception patches). For non-decimal / high-precision floats, evaluates `PAX_ENCODING_CHIMP128` (128-slot ring-buffer XOR) against `RLE`/`DICTIONARY`/`PLAIN`.
  - For `INT4`/`INT8`/`DATE`/`TIMESTAMP`/`TIMESTAMPTZ` (and system `_commit_ts`): evaluates `PAX_ENCODING_DELTA_OF_DELTA` (ZigZag + BitPack over unsigned 2nd-order deltas) alongside `RLE`, `DELTA_BITPACK`, `FOR_BITPACK`, `DICTIONARY`.
  - **Why chosen**: 3x–6x compression + 5x–10x faster vectorized decode on decimal telemetry floats via `ALP`, seamless `CHIMP128` coverage on scientific/noisy floats, and zero format-version migration (`kPaxFormatVersion = 1`).
- **Option B — Chimp128 / Gorilla XOR Only (Rejected)**:
  - Slower bit-serial decode on hot analytical aggregations and lower compression ratio on decimal telemetry metrics.

### Decision 3 (Stage 3C): Continuous Aggregate Storage, Dirty Tracking & Real-Time Fusion

- **Option A — Standard PG `CREATE MATERIALIZED VIEW WITH (continuous = on)` + Hidden `TIERED` Partitioned Backing Table + `cf_sys` Dirty-Range Tracking + Optional `realtime = on` Query Fusion [Selected]**:
  - **Backing Storage**: Hidden internal `TIERED` range-partitioned `TableCatalogEntry` in reserved schema `pg_rocksql_internal` (`__cagg_<mv_id>`, `is_internal_backing = true`), partitioned by `bucket`, keyless (using hidden `_rowid` + `columnar_order_by = 'bucket[, group_keys...]'` so nullable `GROUP BY` columns work without PG's `PRIMARY KEY` NOT NULL restriction!), auto-interval partitioned (`partition_interval`), optional `columnar_tier_after` (auto-sealing historical rollups to `COLD` PAX), and optional `retention` (independent rollup TTL).
  - **Bucket-Level Recomputation**: Each refresh chunk runs in a native `REPEATABLE READ` transaction (`read_ts >= t_plan`, automatically pinned against MVCC GC!), recomputing whole dirty buckets `[lo, hi)` from `source_table` via `DELETE + INSERT` into `backing_table` while atomically advancing `materialized_watermark` and deleting covered `cf_sys["cagg_dirty:*"]` markers (`cts <= t_plan`).
  - **Why chosen**:
    1. **100% reuse of Stages 1A–2C** (`TIERED` hot/cold storage, auto-interval partitions, TTL, `columnar_order_by`, `PaxSegmentLedger`, `DeferredDropQueue`).
    2. **Exact semantics for ALL SQL aggregates** (`COUNT`, `SUM`, `AVG`, `MIN`, `MAX`, `FIRST`, `LAST`, `COUNT(DISTINCT)`, `FILTER`, `STDDEV`) and exact handling of `UPDATE`/`DELETE` + out-of-order late writes with zero floating-point drift.
    3. **Zero `ChangeStream` dependency**: `cf_sys["cagg_dirty:<cagg_id>:<commit_ts>"]` is staged atomically inside ALL three commit paths (`ExecuteDmlGroupBatch`, `ExecuteBarrierDdlCommit`, `ExecuteLargeTxnChunkedCommit`) — working identically for `NONE`, `REPLICA`, `TIERED`, AND `APPEND_ONLY USING pax` (Direct-to-PAX) with full `SIGKILL` durability.
    4. **Disjoint `realtime = on` fusion** with targeted `MatviewEpochDep { matview_id, schema_epoch, watermark_epoch }` in `PlanCacheManager`.
- **Option B — Partial-Aggregate State Tables via `ChangeStream` Only (Rejected)**:
  - Breaks on `APPEND_ONLY USING pax`, vulnerable to 64 MiB `ChangeStream` overflow, cannot handle `UPDATE`/`DELETE` on `MIN`/`MAX`/`FIRST`/`LAST`/`COUNT(DISTINCT)` without recomputation.
- **Option C — Static Periodic Refresh Without `realtime = on` (Rejected)**:
  - Leaves the current `[watermark, now]` window invisible to real-time queries.

---

## 3. Detailed Subsystem Architecture

### 3.1 Stage 3A — Time-Series SQL Primitives, Optimizer Pushdown & `PhysicalGapfillNode`

#### 3.1.1 Temporal `generate_series` & Bucket Scalar Functions

| Function | Exact Signatures & Overload Disambiguation | Semantics & Edge Cases |
| :--- | :--- | :--- |
| `generate_series` (TVF) | `(TIMESTAMP, TIMESTAMP, INTERVAL) -> SETOF TIMESTAMP`<br>`(TIMESTAMPTZ, TIMESTAMPTZ, INTERVAL) -> SETOF TIMESTAMPTZ` | Extends `src/function/builtins/table.cpp` calling `datetime_utils::AddIntervalToTimestamp` / `AddIntervalToTimestampTz` (`src/common/types/value.hpp`). Harmonizes zero-step error to `22023` (`INVALID_PARAMETER_VALUE`, matching PG) across temporal (and integer) overloads; supports positive & negative steps; empty result when direction opposes `[start, stop]`. |
| `date_bin` | `(INTERVAL, TIMESTAMP, TIMESTAMP) -> TIMESTAMP`<br>`(INTERVAL, TIMESTAMPTZ, TIMESTAMPTZ) -> TIMESTAMPTZ` | Standard PG 14+ fixed-stride binning (`IMMUTABLE`). Rejects `stride <= 0` or `months != 0` (`22023`). Uses Euclidean floor division (`origin + floor((ts - origin) / stride) * stride`) matching PG on negative timestamps `< origin`. |
| `time_bucket` | 2-arg (`IMMUTABLE`, UTC for `TIMESTAMPTZ`):<br>`(INTERVAL, TIMESTAMP) -> TIMESTAMP`<br>`(INTERVAL, TIMESTAMPTZ) -> TIMESTAMPTZ`<br>`(INT8, INT8) -> INT8`<br>3-arg (unambiguous typed 3rd arg):<br>`(INTERVAL, TIMESTAMP, TIMESTAMP /*origin*/)`<br>`(INTERVAL, TIMESTAMP, INTERVAL /*offset*/)`<br>`(INTERVAL, TIMESTAMPTZ, TIMESTAMPTZ /*origin*/)`<br>`(INTERVAL, TIMESTAMPTZ, INTERVAL /*offset*/)`<br>`(INTERVAL, TIMESTAMPTZ, TEXT /*timezone*/)`<br>`(INT8, INT8, INT8 /*offset*/)`<br>4-arg:<br>`(INTERVAL, TIMESTAMP, TIMESTAMP /*origin*/, INTERVAL /*offset*/)`<br>`(INTERVAL, TIMESTAMPTZ, TIMESTAMPTZ /*origin*/, INTERVAL /*offset*/)` | Default origin: `2000-01-03 00:00:00` (Monday epoch; UTC for `TIMESTAMPTZ` so 2-arg `time_bucket` is strictly `IMMUTABLE` and valid in Stage 3C CAGGs!); `0` for `INT8`. Supports fixed microsecond strides AND pure calendar strides (`months != 0 && days == 0 && micros == 0`; mixed strides fail with `22023`). **Untyped string-literal disambiguation on 3-arg `(INTERVAL, TIMESTAMPTZ, <lit>)`**: resolves via named parameters (`origin =>`, `offset =>`, `timezone =>`) or explicit type casts (`::timestamptz`, `::interval`, `::text`); an uncast string literal as 3rd arg of `time_bucket(INTERVAL, TIMESTAMPTZ, '...')` resolves to `TEXT` (`timezone`) matching TimescaleDB (`time_bucket('1 day', ts, 'Asia/Shanghai')`), while typed `TIMESTAMPTZ` / `INTERVAL` expressions bind to `origin` / `offset` cleanly! |

#### 3.1.2 Optimizer Monotonic Range Pushdown for `time_bucket` & `date_bin`

- **Pass Placement & Feature Gating (Fixing Single-Table Skip & `SCALAR_FUNC` Pushdown Block)**:
  - Runs as a dedicated logical rewrite `DeriveTimeBucketRangeConjuncts` inside `Optimizer::Optimize` (`src/optimizer/optimizer.cpp`) whenever `cur.has_filter` is true — **strictly BEFORE** both `PushDownPredicatesInPlan` (so the derived fault-free `col >= ...` range conjuncts bypass `IsUnsafePushdownExpr`'s `kExprPropMayFaultCore` block on `SCALAR_FUNC` and push freely through `LogicalJoin` and CAGG `LogicalUnion`!) AND `PrunePartitionsInPlan` (so single-table `Filter -> Get` queries fire both Partition Pruning and PAX ZoneMap pruning!).
  - **Stage 2 Fixed-Point Convergence**: Before appending any derived `col <op> bound` conjunct, checks structural equivalence against conjuncts already present on the `LogicalFilter` and sets `*changed = true` **only** when a genuinely new conjunct is added (guaranteeing 1-pass convergence with zero `OPT_NON_CONVERGE` risk).
- **Sound Implied Bounds**:
  - Skips silently whenever `C.IsNull()`, `W <= 0`, or any `__builtin_add_overflow` occurs in `C + W` / `grid_floor(C) + W` (fail-safe: original predicate stays intact).
  - **Fixed positive stride `W > 0` without named timezone** (or `tz->IsFixedOffset()`):
    Let `grid_floor(C) = time_bucket(W, C, origin, offset)` and `grid_ceil(C) = (grid_floor(C) == C) ? C : grid_floor(C) + W`:
    - `= C`: if `grid_floor(C) != C` -> imply `FALSE`; else imply `col >= C AND col < C + W`.
    - `>= C`: imply `col >= grid_ceil(C)`.
    - `> C`: imply `col >= grid_floor(C) + W`.
    - `<= C`: imply `col < grid_floor(C) + W`.
    - `< C`: imply `col < grid_ceil(C)`.
  - **Pure calendar month/year stride (`months > 0`)**: computes exact calendar `month_floor(C)` and `AddCalendarMonths(month_floor(C), months)` directly in calendar `(year, month, day=1)` arithmetic (never iteratively adding months from day 31!).
  - **Named non-fixed-offset `timezone` overload** (handles half-hour/45-minute zones like `Asia/Kolkata`, `Asia/Kathmandu`, `Australia/Lord_Howe` and DST fall-back): pads derived UTC bounds conservatively by `[-26 hours, +26 hours]` so pruning is 100% sound (zero false negatives) while still eliminating 99%+ of historical partitions/segments!
  - Implied `col` predicates are **conjoined** with the original filter (never dropping the exact residual filter).

#### 3.1.3 Native Time-Series Aggregate Functions (`src/function/builtins/agg_timeseries.cpp`)

All registered in `FunctionRegistry` using `AggregateFunction` (`Init/Update/Combine/Finalize/Destroy/Serialize/Deserialize` supporting `FILTER`, parallel `HashAgg`, and `SpillEngine`). In addition, `SpecNeedsDynamicBytesTracking` (`src/function/aggregate_function.hpp:230-232`) is updated for `BOUNDED_PER_GROUP` to inspect BOTH `spec.return_type` AND `spec.arg_types` so aggregates holding a dynamic key (e.g., `first(INT8, TEXT)` / `arg_min(INT8, TEXT)`) account heap bytes accurately!

| Aggregate | Signature | Growth Kind | Exact Semantics |
| :--- | :--- | :--- | :--- |
| `first(val, ts)` / `arg_min(val, key)` | `(ANY, ORDERABLE) -> typeof(val)` | `BOUNDED_PER_GROUP` | Tracks `(best_key, best_val, has_value)`. Rows with `key IS NULL` are skipped. Updates when `!has_value \|\| key < best_key` (`Combine` picks smaller `best_key`). Preserves `val IS NULL` when its `key` is the minimum. |
| `last(val, ts)` / `arg_max(val, key)` | `(ANY, ORDERABLE) -> typeof(val)` | `BOUNDED_PER_GROUP` | Symmetric to `first`/`arg_min` using `key > best_key`. |
| `counter_delta(val, ts)` | `(FLOAT8\|INT8, TIMESTAMP[TZ]\|INT8) -> FLOAT8` | `UNBOUNDED_PER_ROW` | Collects non-NULL `(ts, val)` pairs, sorts by `ts ASC` on `Finalize`, sums `v[i] - v[i-1]` when `v[i] >= v[i-1]` and adds `max(0.0, v[i])` on counter reset (`v[i] < v[i-1]`). Returns `NULL` for 0 points and `0.0` for 1 point. |
| `rate(val, ts)` | `(FLOAT8\|INT8, TIMESTAMP[TZ]\|INT8) -> FLOAT8` | `UNBOUNDED_PER_ROW` | `counter_delta(val, ts) / elapsed_seconds(max_ts - min_ts)` (`elapsed = max_ts - min_ts` in seconds for temporal, raw units for `INT8`). Returns `NULL` if `< 2` points or `max_ts == min_ts`. |
| `lttb(ts, val, resolution)` | `(TIMESTAMP[TZ]\|INT8, FLOAT8, INT4) -> JSONB` | `UNBOUNDED_PER_ROW` | Largest-Triangle-Three-Buckets visual downsampling preserving first/last points and selecting 1 representative point per bucket maximizing triangle area (`resolution` clamped/validated `[2, 100000]`). Returns a `JSONB` array of `[ts_value, float_value]` pairs (zero new composite catalog types required; directly consumable by `JSON_TABLE` / `jsonb_array_elements` / visualization clients!). |

#### 3.1.4 Streaming `PhysicalGapfillNode` (`time_bucket_gapfill`, `locf`, `interpolate`)

- **Binder & Optimizer Contracts**:
  1. `time_bucket_gapfill(width, ts[, start, finish])` may appear at most once per `SELECT` block and MUST appear in `GROUP BY`. Bounds `[start, finish)` resolve from explicit 3rd/4th arguments or top-level `WHERE` conjuncts on `ts`; missing/inverted bounds fail with `22023`. Output bucket count per group is bounded by `rocksql.max_gapfill_buckets` (default `1,000,000`, `54000 PROGRAM_LIMIT_EXCEEDED` on breach).
  2. `locf(expr [, treat_null_as_missing BOOL])` and `interpolate(expr)` (`BoundGapfillExpr`) are allowed strictly as post-aggregation wrappers in a `time_bucket_gapfill` query (`interpolate` requires numeric input and outputs `FLOAT8`); rejected with `0A000` elsewhere.
  3. **`HAVING` & `PredicatePushdown` Barrier**: `HAVING` predicates are placed strictly **above** `LogicalGapfillNode` (so `HAVING locf(AVG(x)) > 10` works cleanly on gapfilled values!). `PredicatePushdown` treats `LogicalGapfillNode` as a pushdown barrier for predicates referencing `bucket` or gapfilled outputs (preventing filters from stripping interpolation/LOCF anchor rows), while predicates strictly on pure `group_key_cols` may push below safely.
  4. **Order Propagation**: `PhysicalGapfillNode` requires input sorted by `(group_key_cols ASC NULLS FIRST, bucket_col ASC)` and declares the exact same output `OrderSpec` in `PhysicalOptimizer` so an outer `ORDER BY device_id, b` needs **zero** redundant `PhysicalSort`!
- **O(1)-RAM Lazy Streaming Execution (`src/execution/operators/gapfill.{hpp,cpp}`)**:
  - Consumes sorted input `(group_keys, bucket, agg_vals...)` one group at a time.
  - Global gapfill (0 `group_key_cols`) on empty input emits the full `[aligned_start, finish)` sequence with `NULL` aggregates (`0` if wrapped in `COALESCE`); grouped gapfill emits dense `[aligned_start, finish)` sequences for each observed group key (matching TimescaleDB).
  - **`LOCF` state**: 1 `Value` (`last_non_null`) per LOCF column -> strictly **O(1) RAM**.
  - **`INTERPOLATE` state (Zero Synthetic-Row Buffering!)**: NEVER buffers synthetic missing buckets! Buffers **only** observed input rows whose interpolated column is `NULL` (between `prev_anchor = (t_prev, v_prev)` and the next non-NULL `next_anchor = (t_next, v_next)` — tracked by `OperatorMemoryPool`). Once `next_anchor` arrives (or group ends -> trailing `NULL`s), emits all synthetic missing buckets between `t_prev` and `t_next` lazily in chunk-sized (`2,048`-row) slices on the fly using `v(t) = v_prev + (v_next - v_prev) * ((t - t_prev) / (t_next - t_prev))`, checking `exec_ctx->CheckCancelled()` on every chunk boundary!

---

### 3.2 Stage 3B — PAX Time-Series Lossless Encodings (`src/columnar/`)

#### 3.2.1 Backward-Compatible Format & GUC Plumbing

- In `src/columnar/pax_format.hpp` and `src/columnar/proto/columnar.proto`:
  ```cpp
  enum class PaxEncoding : uint8_t {
    PLAIN = 0,
    RLE = 1,
    DICTIONARY = 2,
    FOR_BITPACK = 3,
    DELTA_BITPACK = 4,
    DELTA_OF_DELTA = 5,  // Stage 3B: ZigZag + BitPack 2nd-order integer/timestamp/_commit_ts deltas
    ALP = 6,             // Stage 3B: SIGMOD 2024 Adaptive Lossless Floating-Point (FLOAT8)
    CHIMP128 = 7,        // Stage 3B: VLDB 2022 128-slot ring-buffer XOR (FLOAT8)
  };
  ```
- `kPaxFormatVersion` remains `1`: existing `.pax` segments (`0..4`) read unchanged forever; unknown enum values `> 7` fail closed with `DATA_CORRUPTED`.
- **Firewall-Clean GUC Plumbing**: Add `bool enable_ts_codecs = true;` to `PaxWriterOptions` (`src/columnar/pax_format.hpp`), passed explicitly into `EncodePaxMiniBlock(...)`. Foreground `APPEND_ONLY` (`AppendOnlyWriteBuffer`) populates it from `QueryConfig::pax_enable_ts_codecs` (copied from `SessionConfig`); background `ColumnarManager` / `TieredStorageManager` / `AppendOnlyStorageManager` populates it from `DbConfig` / `ColumnarConfig` atomic flag — zero `server/` includes in `src/columnar/`.
- **Decoder Parity**: Add `PaxEncoding::DELTA_OF_DELTA` to **BOTH** `DecodePaxMiniBlockToVector` **AND** `DecodePaxMiniBlockCommitTs` (`src/columnar/pax_decoder.cpp:1190-1345`) so monotonic `kSystemCommitTsColId` columns decode cleanly!

#### 3.2.2 Codec Specifications & Exact Wire Layouts (`src/columnar/pax_ts_codecs.{hpp,cpp}`)

1. **`PAX_ENCODING_DELTA_OF_DELTA (5)`** (`INT4`, `INT8`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `kSystemCommitTsColId`; `n >= 3`):
   - All arithmetic performed in unsigned `uint64_t` (zero signed-overflow UB):
     - `v0 = vals[0]`, `d1_init = vals[1] - vals[0]`.
     - For `i = 2 .. n-1`: `d1 = vals[i] - vals[i-1]`, `d2 = d1 - prev_d1`, `zz[i-2] = ZigZagEncode64(static_cast<int64_t>(d2))`.
     - `bit_width = max_bit_width(zz)` (`0..64`).
   - **Wire Layout**: `[v0: 8B LE][d1_init: 8B LE][bit_width: 1B][packed_zz: ceil((n-2)*bit_width / 8) B]`.
   - Constant-cadence 4,096-row timestamp Mini-Blocks (`d2 == 0`, `bit_width = 0`) take **17 bytes total** (0.03 bits/row).
   - Supports fused `row_map` scatter in `pax_decoder.cpp` matching `DELTA_BITPACK`.

2. **`PAX_ENCODING_ALP (6)`** (`TypeId::FLOAT8`; `16 <= n <= 65535` — guards `uint16_t` positions!):
   - **Single Shared Inline Decode Helper** (eliminates 1-ULP encoder/decoder drift):
     ```cpp
     inline double DecodeAlpDouble(int64_t int_val, uint8_t e, uint8_t f) noexcept {
       return (static_cast<double>(int_val) * kPow10[f]) * kInvPow10[e];
     }
     ```
   - **UBSan-Safe Encoding Check**:
     - `constexpr double kMaxAlpScaledAbs = static_cast<double>((1LL << 51) - 1);` (exact bound for ALP's `(x + SWEET) - SWEET` rounding trick and well inside `int64_t`).
     - Check `if (std::isfinite(v))` -> compute `scaled = (v * kPow10[e]) * kInvPow10[f]` -> check `if (std::isfinite(scaled) && std::abs(scaled) <= kMaxAlpScaledAbs)` **STRICTLY BEFORE** converting to `int64_t`!
     - Then verify `std::bit_cast<uint64_t>(DecodeAlpDouble(int_val, e, f)) == std::bit_cast<uint64_t>(v)`.
     - Any value failing this check (`NaN`, `-0.0`, `±Inf`, subnormal, high-precision outlier) is placed in the exception list `(uint16_t idx, uint64_t raw_bits)` while storing `first_valid_int` in its bit-packed slot to keep `FOR` bit-width minimal.
   - Selected only when `exceptions.size() * 100 <= n * 15` (`<= 15%`).
   - **Wire Layout**: `[e: 1B][f: 1B][for_base: 8B LE][bit_width: 1B][exc_count: 2B LE][packed_offsets: ceil(n*bit_width/8) B][exc_positions: 2*exc_count B][exc_raw_bits: 8*exc_count B]`.
   - **Decode**: Unpacks `n` integers (`for_base + offset`), runs tight vectorized `DecodeAlpDouble` loop, patches `exc_count` raw `uint64_t` bit patterns via `std::bit_cast<double>`. **100% bit-exact**.

3. **`PAX_ENCODING_CHIMP128 (7)`** (`TypeId::FLOAT8`; `n >= 16`):
   - 128-entry ring buffer of raw `uint64_t` float bits + 16,384-entry 14-bit LSB hash index selecting the minimum-XOR match (`xor == 0` -> 2-bit flag + 7-bit ring index; trailing zeros `>= 6` -> flag + ring index + leading/significant bits; else reuse/update leading-zero window from `prev`).
   - **Wire Layout**: `[first_raw_bits: 8B LE][bitstream_len: 4B LE][chimp128_bitstream]`. **100% bit-exact**.

4. **Adaptive Selection & Outer Compression**:
   - Integer/temporal: compare `RLE`, `DICTIONARY`, `DELTA_BITPACK`, `DELTA_OF_DELTA`, `FOR_BITPACK`, `PLAIN` (`DELTA_OF_DELTA` chosen when `<= 95%` of `DELTA_BITPACK`).
   - `FLOAT8`: compare `RLE`, `DICTIONARY`, `ALP`, `CHIMP128`, `PLAIN` (`ALP` preferred over `CHIMP128` whenever `alp_bytes <= chimp_bytes * 1.10` for superior vectorized decode throughput).
   - Outer `ZSTD`/`LZ4` applied strictly under existing `< 95%` savings threshold.

---

### 3.3 Stage 3C — Incremental Continuous Aggregates (Rollup Materialized Views)

#### 3.3.1 Standard PostgreSQL DDL, Transaction-Block & Reloption Surface

Parsed natively via `libpg_query` in new **`src/parser/parse_ddl_matview.cpp`** (`CreateTableAsStmt` with `OBJECT_MATVIEW`, `RefreshMatViewStmt`, `AlterTableStmt` with `OBJECT_MATVIEW`, `RenameStmt` with `OBJECT_MATVIEW`, `DropStmt` with `OBJECT_MATVIEW`):

```sql
CREATE MATERIALIZED VIEW [IF NOT EXISTS] [schema.]mv_name [(col_aliases...)]
WITH (
  continuous          = on,             -- Required in Stage 3C (off -> 0A000)
  refresh_interval    = '5 minutes',    -- Background auto-refresh cadence ('0' disables)
  refresh_lag         = '1 minute',     -- Exclude trailing [now - lag, now] (or [max_ts - lag, max_ts] for INT8)
  realtime            = on,             -- Fuse materialized history + live tail on SELECT (default on)
  partition_interval  = '1 day',        -- Backing TIERED partition width (auto-derived if omitted)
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

REFRESH MATERIALIZED VIEW [schema.]mv_name [WITH [NO] DATA];
ALTER MATERIALIZED VIEW [schema.]mv_name SET (realtime = off, refresh_interval = '1 minute');
ALTER MATERIALIZED VIEW [schema.]mv_name RESET (refresh_lag);
ALTER MATERIALIZED VIEW [schema.]mv_name RENAME TO new_mv_name;
DROP MATERIALIZED VIEW [IF EXISTS] [schema.]mv_name [CASCADE | RESTRICT];
```

- **Transaction-Block Rules**:
  - `REFRESH MATERIALIZED VIEW` executes multi-chunk commits and is rejected inside explicit `BEGIN ... COMMIT` blocks with `25001` (`ACTIVE_SQL_TRANSACTION`, matching targeted `VACUUM` and `ALTER TABLE SET (columnar_tier = ...)`).
  - `CREATE MATERIALIZED VIEW ... WITH DATA` (initial population) is likewise rejected inside explicit `BEGIN ... COMMIT` with `25001` (while `CREATE MATERIALIZED VIEW ... WITH NO DATA`, `ALTER MATERIALIZED VIEW`, and `DROP MATERIALIZED VIEW` are pure metadata DDL and work transactionally!).
  - `REFRESH MATERIALIZED VIEW ... WITH NO DATA` truncates `backing_table`, clears `materialized_watermark` & all `cf_sys["cagg_dirty:*"]` keys, and sets `is_populated = false`.
  - Querying an unpopulated (`is_populated == false`) CAGG with `realtime = off` fails with `55000` (`OBJECT_NOT_IN_PREREQUISITE_STATE`, matching PostgreSQL!), whereas `realtime = on` seamlessly evaluates the live defining query over `source_table`.

#### 3.3.2 Defining Query Contract (Validated at Bind Time)

1. Single `SELECT` (no set ops, no recursive CTE, no `JOIN`, no subqueries, no `HAVING`, no `DISTINCT`, no `WINDOW`, no `ORDER BY`, no `LIMIT`).
2. `FROM` references exactly one base table `source_table` (standalone or partitioned; ANY mode: `NONE`, `REPLICA`, `TIERED`, `APPEND_ONLY USING pax`).
3. `SELECT` contains **exactly one** `IMMUTABLE` `time_bucket(W, ts_col[, origin[, offset]])` (or `date_bin`) over a `NOT NULL` `TIMESTAMP`/`TIMESTAMPTZ`/`INT8` column `ts_col` of `source_table`, present in `GROUP BY`.
4. Every non-aggregate `SELECT` item is the bucket expression or a `GROUP BY` column/immutable expression over `source_table`. `WHERE` (if present) contains only immutable expressions over `source_table`.
5. All SQL aggregate functions (`COUNT`, `SUM`, `AVG`, `MIN`, `MAX`, `FIRST`, `LAST`, `ARG_MIN`, `ARG_MAX`, `STDDEV`, `COUNT(DISTINCT)`, `COUNTER_DELTA`, `RATE`, `FILTER`) are supported cleanly because refresh recomputes whole dirty buckets.

#### 3.3.3 Catalog Persistence, Reserved Schema `pg_rocksql_internal` & Derived Reverse Index

- **`cf_meta` Key Format (`src/storage/key_codec.hpp`)**: Uses RockSQL's standard 6-byte binary metadata key `[0x03][kMetaMatviewKind='M'][matview_id: 4B BE]` (`MaterializedViewCatalogEntry` serialized in new `src/catalog/catalog_codec_matview.cpp`, registered in `scripts/check_layer_deps.py`'s `PROTOBUF_CPP_ALLOWLIST`).
- **Reserved Internal Schema `pg_rocksql_internal`**:
  - Bootstrapped automatically by `Catalog` alongside `public` / `pg_catalog`.
  - Every Continuous Aggregate owns a hidden keyless `TIERED` range-partitioned table `pg_rocksql_internal.__cagg_<mv_id>` with `TableCatalogEntry::is_internal_backing = true` (inherited by all auto-created child partitions!), `PARTITION BY RANGE (bucket)`, `columnar_mode = 'tiered'`, `columnar_order_by = 'bucket[, group_keys...]'`, auto-interval `partition_interval` (default `max(7 * bucket_width, 1 day)` for temporal, `1000 * bucket_width` for `INT8`), and inherited `columnar_tier_after` & `retention`.
  - Direct user SQL (`SELECT`/`INSERT`/`UPDATE`/`DELETE`/`DROP TABLE`/`ALTER TABLE`) against `pg_rocksql_internal.*` or any `is_internal_backing` table is rejected with `42501` (`INSUFFICIENT_PRIVILEGE`).
  - `TableDiffersOnlyInOnlineReloptions` and `TableDiffersOnlyInStorageGeneration` (`src/catalog/catalog_ddl_commit.cpp`) account for `is_internal_backing` properly.
- **Derived Reverse Index on `CatalogSnapshot` (Zero `source_table` `cf_meta` Mutation!)**:
  - `CatalogSnapshot` builds an in-memory map `caggs_by_source_table_id` (matching `ListDependentViewsOfTable`) during snapshot construction — so `CREATE`/`DROP MATERIALIZED VIEW` NEVER mutates `source_table`'s `cf_meta` record or bumps `source_table.schema_epoch`!
- **`CatalogView::ResolveRelation` & `pg_catalog`**:
  - Adds `ResolvedRelationKind::MATVIEW`; `pg_class` emits `relkind = 'm'` (excluding `pg_rocksql_internal` from `information_schema.tables`). Direct DML / `TRUNCATE` on a matview returns `42809` (`WRONG_OBJECT_TYPE`).

#### 3.3.4 Universal Crash-Safe Dirty-Bucket Tracking (`cf_sys["cagg_dirty:*"]`)

- **Complete Write-Path Coverage** (via thin shared helper `src/execution/operators/cagg_dirty_hook.hpp`, keeping `insert.cpp <= 2,500` LOC):
  - Checks `catalog_view.GetDependentCaggsForTable(target.table_id, target.parent_table_id)` (covers BOTH parent-routed DML AND direct DML targeting a child partition!). When empty: single pointer/empty check -> **zero overhead on non-CAGG tables**.
  - Wired into **ALL** write paths:
    1. `PhysicalInsert` (including `ON CONFLICT DO UPDATE` recording both old `ts` and new `ts`)
    2. `PhysicalUpdate` (recording both old `ts` and new `ts`) & `PhysicalDelete` (old `ts`)
    3. `AppendOnlyWriteBuffer` (both Direct-to-PAX and `S_stage` paths!)
    4. `PhysicalPartitionInsert`, `PhysicalPartitionUpdate`, `PhysicalPartitionDelete` (`partition_dml.cpp`, `partition_update.cpp`)
    5. `FkEnforcer` cascading `ON DELETE CASCADE` / `ON UPDATE CASCADE` / `SET NULL` mutations touching `source_table`
    6. `ALTER TABLE source_table ATTACH PARTITION child` (scans `child`'s `[min_ts, max_ts]` — O(1) via PAX ZoneMaps / stats or single scan — and records a dirty range on the `ATTACH` txn!)
    7. `TRUNCATE TABLE source_table` (emits a `full_resync` dirty sentinel in the `TRUNCATE` txn)
  - Intentionally **NOT** triggered on `DROP PARTITION` (including Stage 1C TTL `retention` drop on raw `source_table`) so expired raw partition drops NEVER delete already-materialized rollups!
- **Atomic Persistence Across ALL Three Commit Paths**:
  - `Transaction::cagg_dirty_tracker_` (`src/txn/txn_cagg_dirty_tracker.hpp`, savepoint-aware so `ROLLBACK TO SAVEPOINT` unwinds dirty ranges cleanly) accumulates `(cagg_id, min_ts, max_ts, full_resync)`.
  - Staged into `cf_sys["cagg_dirty:<cagg_id:4B BE>:<commit_ts:8B BE>"]` atomically inside the **final** RocksDB `WriteBatch` of **ALL three commit paths**:
    1. `ExecuteDmlGroupBatch` (`txn_commit_pipeline.cpp`)
    2. `ExecuteBarrierDdlCommit` (`txn_commit_barrier.cpp`)
    3. `ExecuteLargeTxnChunkedCommit` (`txn_commit_barrier.cpp` — strictly in the final commit batch, NEVER intermediate chunks!)

#### 3.3.5 Lock-Hierarchy-Safe MDL, Atomic `REPEATABLE READ` Refresh & Raw-TTL Clamping (`ContinuousAggManager`)

- **Canonical MDL Closures (`src/server/metadata_lock_planner.cpp`)**:
  1. **`SELECT` referencing `mv` (direct or via regular `VIEW`)**: `ExpandViewReadClosure` expands `MaterializedViewCatalogEntry` -> adds `ACCESS_SHARE` on `mv`, `backing_table`, `source_table`, and their schemas, followed by `ExpandPartitionReadClosure` locking all child partitions of BOTH `backing_table` and `source_table` in ONE canonical `(MdlObjectDomain::TABLE, schema, name)` pass strictly BEFORE `TxnManager::Begin()`.
  2. **`DROP TABLE` / `ALTER TABLE` / `DROP SCHEMA` on `source_table`**: `ExpandDependentViewsClosure` includes dependent `MaterializedViewCatalogEntry` entries (enforcing `RESTRICT` `2BP01` vs `CASCADE`, and locking `backing_table` + children on `CASCADE`).
  3. **`CREATE MATERIALIZED VIEW`**: acquires `SHARE_ROW_EXCLUSIVE` on `source_table` (matching `CREATE INDEX`) so no in-flight `ROW_EXCLUSIVE` `INSERT` started before `CREATE` can commit after `CREATE` without emitting `cagg_dirty`!
  4. **Refresh (`ContinuousAggManager::RefreshContinuousAggregate`)**: acquires ALL MDL targets in **ONE** canonical `AcquireClosureMdl` pass BEFORE `Begin()`:
     - `SCHEMA` (`USAGE`/`ACCESS_SHARE`) for `mv`, `source_table`, and `pg_rocksql_internal`
     - `(TABLE, mv.schema, mv.name)` in **`SHARE_UPDATE_EXCLUSIVE`** (serializes peer refreshes without blocking `SELECT`s)
     - `source_table` + all child partitions in **`ACCESS_SHARE`** (never blocks OLTP writers!)
     - `backing_table` + all child partitions in **`ROW_EXCLUSIVE`** (NOT `SHARE_UPDATE_EXCLUSIVE` — avoiding self-conflict `55000` when autonomous auto-interval partition creation acquires `SHARE_UPDATE_EXCLUSIVE` on `backing_table`!)
- **Atomic `REPEATABLE READ` Chunked Refresh Protocol**:
  1. Capture `t_plan = txn_mgr->CurrentTimestamp()` and scan `cf_sys["cagg_dirty:<cagg_id>:<cts>"]` strictly with `cts <= t_plan`. Collect dirty `[min_ts, max_ts]` ranges and coalesce into disjoint bucket-aligned windows `D = {[lo_i, hi_i)}`.
  2. Compute candidate new watermark `W_new`:
     - **Temporal (`TIMESTAMP`/`TIMESTAMPTZ`)**:
       - Background tick: `W_new = bucket_floor(now_us - refresh_lag_us)`.
       - Explicit `REFRESH MATERIALIZED VIEW`: `W_new = bucket_floor(max(now_us, source_max_ts) - refresh_lag_us)` (when `refresh_lag == 0`, advances cleanly through `bucket_floor(source_max_ts) + W` so historical/future-dated test datasets materialize immediately on explicit `REFRESH`!).
     - **Integer (`INT8`)**: `W_new = bucket_floor(source_max_ts - refresh_lag)` (or `bucket_floor(source_max_ts) + W` when `refresh_lag == 0`).
  3. **Raw-TTL & Backing-Retention Clamping (Critical Safety Guard)**:
     - Compute `cutoff = max(backing_retention_cutoff, source_retention_cutoff)` (aligned up to bucket boundary), where `source_retention_cutoff` is the upper bound of any raw partition already dropped by `source_table`'s `retention` policy (or `now - source_retention`).
     - **Clip** every dirty window `[lo_i, hi_i)` to `[max(lo_i, cutoff), min(hi_i, W_new))` and discard empty intervals! This guarantees:
       - A stray late-arriving row for an already-expired raw day NEVER overwrites a preserved historical rollup with 1 row!
       - A dirty range straddling `backing_table`'s `retention` cutoff NEVER resurrects an expired backing partition!
  4. **Chunked Execution (Bounded RAM & Lock Hold)**:
     - For each chunk `[c_lo, c_hi)` (up to e.g. 24 buckets or 1 backing partition):
       - Re-acquire single-pass canonical MDL, then open a native **`REPEATABLE READ`** transaction `refresh_txn` (`read_ts >= t_plan`, automatically pinned in `ActiveTxnRegistry` against MVCC GC, seeing every source commit `<= t_plan`!).
       - Execute `DELETE FROM <backing_table> WHERE bucket >= $c_lo AND bucket < $c_hi;`
       - Execute `INSERT INTO <backing_table> SELECT <defining_query> WHERE ts >= $c_lo AND ts < $c_hi;` (leveraging Partition Pruning + PAX ZoneMaps!).
       - Stage updated `MaterializedViewCatalogEntry` (`materialized_watermark`, `is_populated = true`, `last_refresh_commit_ts`, bumping **only** `mv.watermark_epoch`!).
       - Delete a `cf_sys["cagg_dirty:<cagg_id>:<cts>"]` key (`cts <= t_plan`) **ONLY** in the final chunk that finishes covering its `[lo, min(hi, W_new))` range — NEVER deleting keys with `cts > t_plan`!
       - Commit atomically! (`SIGKILL` mid-chunk rolls back cleanly; remaining chunks resume idempotently on restart!)

#### 3.3.6 Real-Time Query Fusion (`realtime = on`) & Targeted `PlanCache` Invalidation

- **Binder Expansion**:
  - `realtime == false`: binds directly to `backing_table` (errors with `55000` if `!is_populated`).
  - `realtime == true && !materialized_watermark.has_value()`: binds directly to the live defining query over `source_table`.
  - `realtime == true && materialized_watermark.has_value()`: binds `W = *materialized_watermark` and expands to:
    ```sql
    SELECT <cols> FROM pg_rocksql_internal.__cagg_<mv_id> WHERE bucket < W
    UNION ALL
    SELECT <defining_query_cols> FROM <source_table>
    WHERE (<defining_where>) AND ts >= W
    GROUP BY <defining_group_by>
    ```
  - Stage 3A's `DeriveTimeBucketRangeConjuncts` (running before `PushDownPredicatesInPlan`) pushes outer `WHERE bucket >= X AND bucket < Y` into BOTH branches so historical queries (`Y <= W`) prune the live tail branch to empty and real-time tail queries (`X >= W`) prune the backing table to empty!
- **Targeted `PlanCacheManager` Invalidation**:
  - Add `MatviewEpochDep { uint32_t matview_id; uint64_t schema_epoch; uint64_t watermark_epoch; }` to `PlanDependencySet` (`src/server/plan_cache_manager.hpp`).
  - Add `MatviewDiffersOnlyInWatermark` guard in `src/catalog/catalog_ddl_commit.cpp` so periodic CAGG refreshes bump ONLY `mv.watermark_epoch` (NEVER global `schema_ddl_epoch`), invalidating strictly prepared plans referencing that specific CAGG while guaranteeing `W` is never stale!

#### 3.3.7 Observability & Configuration Knobs

- **Virtual View `pg_catalog.rocksql_continuous_aggregates`**:
  `schema_name`, `view_name`, `source_table`, `bucket_width`, `realtime`, `is_populated`, `materialized_watermark`, `pending_dirty_ranges`, `refresh_interval_ms`, `refresh_lag_ms`, `last_refresh_commit_ts`, `backing_segments`, `backing_pax_bytes`.
- **New GUCs & `DbConfig` Knobs**:
  - `rocksql.max_gapfill_buckets` (default `1,000,000`, range `[1, 100,000,000]`)
  - `rocksql.cagg_refresh_interval_ms` (default `5000`, range `[0, 3600000]`; `0` disables background thread)
  - `rocksql.pax_enable_ts_codecs` (default `on`; instant A/B switch for `DELTA_OF_DELTA`/`ALP`/`CHIMP128`)

---

## 4. Module Ownership & Compile-Firewall Matrix

| Module / Layer | Stage 3A | Stage 3B | Stage 3C | Firewall Constraint |
| :--- | :--- | :--- | :--- | :--- |
| `src/common/` | — | — | `types/cagg_types.hpp` (POD policy/spec structs) | Strictly inside `common/types/`; zero loose root files; `sizeof(LogicalType) == 24` |
| `src/function/` | `builtins/table.cpp` (`generate_series` via `common/types/value.hpp`), `builtins/datetime.cpp` (`date_bin`, `time_bucket`), `builtins/agg_timeseries.cpp`, `aggregate_function.hpp` (`SpecNeedsDynamicBytesTracking`) | — | — | Zero `storage/`/`txn/`/`catalog/`/`columnar/` includes; `datetime_internal.hpp` stays private to `datetime*.cpp` |
| `src/parser/` | — | — | `ast.hpp`, `parse_ddl_matview.cpp` (`CREATE/REFRESH/ALTER/RENAME/DROP MATERIALIZED VIEW`) | `<pg_query.h>` confined to `src/parser/`; `parse_ddl.cpp` stays `< 2,500` LOC |
| `src/catalog/` | — | — | `catalog_types.hpp`, `catalog.proto`, `catalog_codec_matview.cpp`, `catalog_ddl_schema_view_type.cpp`, `catalog_ddl_commit.cpp`, `pg_catalog/rocksql_telemetry_views.cpp` | Zero upward includes; `catalog_codec_matview.cpp` added to `PROTOBUF_CPP_ALLOWLIST`; `KeyCodec::kMetaMatviewKind = 'M'` |
| `src/txn/` | — | — | `txn_cagg_dirty_tracker.hpp`, `txn_commit_pipeline.cpp`, `txn_commit_barrier.cpp` (all 3 commit paths!) | Zero `columnar/`/`execution/`/`server/` includes |
| `src/binder/` | `bind_select.cpp`, `bind_functions.cpp` (`time_bucket_gapfill`/`locf`/`interpolate`) | — | `bind_ddl.cpp`, `bind_from_join.cpp` (CAGG validation & `realtime = on` expansion) | Zero `execution/` includes |
| `src/plan/` & `src/optimizer/` | `LogicalGapfillNode`/`PhysicalGapfillNode`, `DeriveTimeBucketRangeConjuncts` (pre-pushdown & pre-pruning, fixed-point dedup) | — | Pushdown & dead-branch pruning over CAGG `UNION ALL` | `src/plan/` binder-free; `optimizer/` zero `execution/` |
| `src/columnar/` | — | `pax_format.hpp`, `columnar.proto`, `pax_ts_codecs.{hpp,cpp}`, `pax_encoder.cpp`, `pax_decoder.cpp` (incl. `DecodePaxMiniBlockCommitTs`) | — | Zero `rocksdb/`/`asio/`/`server/` includes; allowlist `pax_ts_codecs.cpp` for `pax_codec_internal.hpp` |
| `src/execution/` | `operators/gapfill.{hpp,cpp}`, `pipeline_builder.cpp`, `explain.cpp` | — | `operators/cagg_dirty_hook.hpp` wired into `insert.cpp`/`update.cpp`/`delete.cpp`/`append_only_write_buffer.cpp`/`partition_dml.cpp`/`partition_update.cpp`/`fk_enforcer.cpp` | `insert.cpp` stays `<= 2,500` LOC |
| `src/server/` | GUC `max_gapfill_buckets` | GUC `pax_enable_ts_codecs` | `continuous_agg_manager.{hpp,cpp}`, `metadata_lock_planner.cpp`, `plan_cache_manager.hpp`, `resource_scheduler.{hpp,cpp}`, `database.{hpp,cpp}`, `session.cpp` | Shared `MdlObjectDomain::TABLE`, single-pass canonical MDL, TSan-clean shutdown |

---

## 5. Phased Delivery Roadmap & Exit Criteria

Each stage receives its own focused detailed design doc + task-by-task implementation plan, grouped Conventional Commits, triple-sanitizer verification (Default + ASan+UBSan + TSan), adversarial whole-branch code review, runnable SQL example, and benchmark suite coverage:

1. **Stage 3A — Time-Series SQL Primitives, Monotonic Pruning & Streaming `PhysicalGapfillNode`**:
   - **Exit Criteria**: `EXPLAIN (ANALYZE)` proves single-table and multi-table `WHERE time_bucket('1 hour', ts) >= ...` prunes both partitions and PAX ZoneMaps with zero `OPT_NON_CONVERGE`; `PhysicalGapfillNode` matches SQL oracle across single-group, multi-group, empty-input, `HAVING`, DST, and `work_mem`-bounded lazy interpolation; triple-green sanitizers.
2. **Stage 3B — PAX Time-Series Lossless Encodings (`DELTA_OF_DELTA`, `ALP`, `CHIMP128`)**:
   - **Exit Criteria**: 100% bit-exact round-trip across adversarial IEEE-754 patterns (`-0.0`, `NaN` payloads, subnormals, `±Inf`) and `INT64_MIN`/`MAX` (including `_commit_ts` decode) under ASan+UBSan; backward-compatible read of legacy `0..4` segments; `>= 2.5x` disk reduction on decimal telemetry `FLOAT8` vs `PLAIN+ZSTD` and `>= 10x` on regular-cadence timestamps; triple-green sanitizers.
3. **Stage 3C — Incremental Continuous Aggregates (Rollup Materialized Views)**:
   - **Exit Criteria**: Out-of-order late writes, `UPDATE`/`DELETE` on `TIERED`/`REPLICA`, Direct-to-PAX bulk loads on `APPEND_ONLY`, spilled large txns (`ExecuteLargeTxnChunkedCommit`), `ATTACH PARTITION`, independent raw TTL vs rollup retention (with late-write clamping), `PlanCacheManager` targeted watermark invalidation, and real `fork() + execve()` `SIGKILL` crash recovery all pass exact oracle checks; triple-green sanitizers + `check_layer_deps.py` exit 0.

---

## 6. Verification & Benchmark Strategy

- **Correctness Oracles**: Every Stage 3A function/gapfill query and Stage 3C Continuous Aggregate (`realtime = on` & `off`) verified against an exact SQL reference query on the base table under randomized timestamps, out-of-order arrivals, NULLs, DST boundaries, and multi-device groups.
- **Bit-Exact Property & Fuzz Tests (Stage 3B)**: Randomized and adversarial bit-pattern test suites for `DELTA_OF_DELTA`, `ALP`, and `CHIMP128` under ASan+UBSan (zero UB on signed wraparound, float-to-int casts, or unaligned loads).
- **Real `SIGKILL` Crash-Recovery Harness (Stage 3C)**: Multi-stage `fork() + execve()` child tests injecting `SIGKILL` (a) after source commit with `cagg_dirty` before refresh, (b) mid-refresh before chunk commit, and (c) after partial multi-chunk refresh — verifying zero lost updates and zero duplicate/partial buckets on reopen.
- **Examples & Micro-Benchmarks**: Dedicated runnable `examples/18_timeseries_analytics_and_cagg.sql` and `benchmarks/micro/bench_timeseries.cpp` (`--suite timeseries`) measuring `time_bucket` pruning speedup, `PhysicalGapfillNode` vs `LEFT JOIN` speedup, `ALP`/`CHIMP128`/`DELTA_OF_DELTA` compression ratio + decode MB/s (`pax_enable_ts_codecs = on` vs `off`), and Continuous Aggregate rollup latency vs raw scan (`realtime = on/off`).
