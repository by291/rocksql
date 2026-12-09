# Stage 8.5 Implementation Plan: Zero-Copy Online Statistics, SST Random Sampling, True MVCC Catalog & Optimizer/AQE Cleanup

**Design Spec:** [2026-12-09-p8-5-online-stats-mvcc-catalog-optimizer-design.md](../specs/2026-12-09-p8-5-online-stats-mvcc-catalog-optimizer-design.md)  
**Roadmap Reference:** [2026-12-08-phase8-htap-dual-engine-roadmap.md](../specs/2026-12-08-phase8-htap-dual-engine-roadmap.md) (Stage 8.5)  
**Execution Strategy:** `subagent-driven-development` on `main` (fresh implementer subagent + fresh `Model: "pro"` code reviewer per task, followed by whole-branch review and multi-sanitizer + E2E verification).

---

## Global Engineering & Style Constraints (Mandatory for Every Task)

1. **Zero Parallel / Dual Components**: Upgrade and replace in-place; never keep shadow/duplicate paths for the same responsibility.
2. **Strict Acyclic Layer DAG**: Preserve the 14-library strictly acyclic CMake DAG (`0` SCCs; `src/storage/` has zero `txn/`/`catalog/` deps; `src/txn/` has zero `catalog/` deps; `<rocksdb/...>` stays private to `rocksql_storage`). Verify `python3 scripts/check_layer_deps.py` after every task.
3. **Code Style**: Generous logical blank lines separating phases/guards/blocks; thorough doc comments on new/changed types and methods; explanatory inline comments on concurrency invariants and subtle boundary logic.
4. **Clean Codebase Naming & Grouped Semantic Commits**:
   - Small, logical, grouped conventional commits directly on `main` (never accumulate mega-batches; do NOT push to remote).
   - **NEVER** include roadmap labels (`phase8`, `p8-5`, `Stage 8.5`, `wave*`, `D5`) in C++ source comments, identifiers, test names, `scripts/check_layer_deps.py`, or git commit subjects.
5. **Build & Test Discipline**:
   - Build target with `cmake --build build --target ...` (0 warnings under `-Wall -Wextra -Wpedantic`).
   - Run targeted unit/integration tests before committing every group.
   - Note: `ASAN_OPTIONS=detect_container_overflow=0` is required when executing `build-asan` binaries against vcpkg prebuilt `librocksdb.a`.

---

## Task Checklist

- [ ] **Task 1**: Zero-Copy Immutable `TableStats`, Pre-Encoded Keys, 64-Shard Persistent Mutation Counters & Online Incremental Selectivity
- [ ] **Task 2**: Shared `KeyCodec::ComputeMidpointKey`, Table-Scoped SST Sampling (`PlanTableSampleRanges`) & Unified `StatsAnalyzer` Range Sampling
- [ ] **Task 3**: True MVCC Catalog (`committed_history_`, `ApplyObjectDelta`), MDL/PlanCache Integration & `schema_history` Hygiene
- [ ] **Task 4**: Retire AQE-3 (`AdaptiveHashJoinSource`) & Harden Optimizer, Cost Model, `PartitionedTopN`, `PspDispatcher` & Subquery Memoization
- [ ] **Task 5**: Zero-Alloc `FilterChunkComposite`, End-to-End INLJ `rf_probes` (`BKA-INLJ`), Parallel Scan Skew/Cliff Fixes & `CheckCancelled()` Gaps
- [ ] **Task 6**: Final Whole-Branch Review, Multi-Sanitizer Verification (`build`/`build-asan`/`build-tsan`), E2E Gate & Spec/Plan/Roadmap Closure

---

## Task 1: Zero-Copy Immutable `TableStats`, Pre-Encoded Keys, 64-Shard Persistent Mutation Counters & Online Incremental Selectivity

### Goal
Eliminate $O(C^2)$ deep copies of `TableStats` during query compilation and `PspDispatcher` classification, persist 64-shard atomic mutation counters across restarts without WAL sync overhead, stream online incremental `net_row_delta` and leading-PK min/max watermarks on commit with linearizable `ANALYZE` handoff, and fix out-of-bounds histogram selectivity collapsing to `0.0`.

### Primary Files
- `src/catalog/catalog_types.hpp` (pre-encoded summary keys + `col_id_to_idx` + `BuildEncodedCaches()`)
- `src/catalog/catalog_codec.cpp` (call `BuildEncodedCaches()` in `DeserializeTableStatsProto()`)
- `src/catalog/stats_manager.{hpp,cpp}` (immutable `shared_ptr<const TableStats>`, 64-shard `AtomicTableMutationSlot`, `cf_sys["stats_mut:<tid>"]` non-sync flush/load/delete, `AnalyzeStatsScope` / `BeginAnalyze` / `AbortAnalyze` / `UpdateTableStats` / `RecordCommittedTableMutations` / `GetLiveTableStats`)
- `src/catalog/catalog.{hpp,cpp}`, `src/catalog/catalog_view.{hpp,cpp}` (`shared_ptr<const TableStats>` + `LiveTableStatsView`)
- `src/txn/txn_manager.{hpp,cpp}` (`TableCommitStatsDelta` with `commit_ts`, `total_modifications`, `net_row_delta`, `min_pk_prefix`, `max_pk_prefix` populated in `StageAndValidateTxnWrites()`)
- `src/server/database.cpp` (wire `TableCommitStatsDelta` callback + `FlushDirtyMutationCounters()` in background tick & `~Database()`)
- `src/optimizer/selectivity_scalar.cpp`, `src/optimizer/selectivity_internal.hpp`, `src/optimizer/cost_model_logical.cpp`, `src/optimizer/cost_model_physical.cpp`, `src/optimizer/psp_dispatcher.cpp`, `src/optimizer/join_order.cpp`, `src/execution/operators/seq_scan.cpp`, `src/execution/operators/adaptive_join.cpp`, `src/execution/stats/stats_analyzer.{hpp,cpp}`, `src/catalog/pg_catalog/live_tables.cpp` (switch to `shared_ptr<const TableStats>` / `LiveTableStatsView`, pre-encoded binary search, out-of-bounds tail selectivity, `AnalyzeStatsScope`)
- Tests: `tests/unit/stats_analyze_test.cpp`, `tests/unit/stats_cost_test.cpp`

### Key Invariants & TDD Steps
1. **Pre-Encoded Keys & Immutable `shared_ptr<const TableStats>`**:
   - Add non-persisted derived fields on `ColumnStats`: `encoded_mcv_keys`, `encoded_histogram_bounds`, `encoded_min_key`, `encoded_max_key` (excluded from `operator==`), populated via `ColumnStats::BuildEncodedCaches()` using `KeyCodec::EncodeValueAsc`.
   - Add `ankerl::unordered_dense::map<uint32_t, size_t> col_id_to_idx` on `TableStats` populated by `TableStats::BuildEncodedCaches()`, accelerating `FindColumnStats()` to O(1).
   - Call `BuildEncodedCaches()` inside `DeserializeTableStatsProto()` and `BuildTableStatsFromSample()` (and `StatsManager::UpdateTableStats()` if not already built).
   - Store and return `std::shared_ptr<const TableStats>` everywhere in `StatsManager`, `Catalog`, and `CatalogView` (no by-value `TableStats` getters).
   - Update `selectivity_scalar.cpp` and `psp_dispatcher.cpp` to compare/binary-search directly against `encoded_mcv_keys` / `encoded_histogram_bounds`.
2. **64-Shard Atomic Mutation Counters & Persistence**:
   - Replace single `mutation_mu_` with 64 cache-line-aligned shards (`table_id & 63`).
   - Implement `StatsManager::FlushDirtyMutationCounters()` writing dirty `{total_modifications, analyzed_at_modifications, live_row_delta}` (24-byte LE record) into `cf_sys["stats_mut:<tid>"]` in one `StorageWriteBatch` with `sync_wal = false`.
   - Invoke `FlushDirtyMutationCounters()` periodically from `Database`'s background maintenance loop and unconditionally in `Database::~Database()`.
   - Load `stats_mut:*` in `StatsManager::LoadFromDisk()`; delete `stats_mut:<tid>` in `StageDeleteStats()`.
3. **Online Deltas, Linearizable `ANALYZE` Handoff & Out-of-Bounds Selectivity**:
   - Populate `TableCommitStatsDelta` in `TxnManager::StageAndValidateTxnWrites()` in the existing single `0x01` pass: `!is_delete && intent == INSERT` -> `++net_row_delta`; `is_delete && latest_exists && !latest_is_tombstone` -> `--net_row_delta` (ensuring same-txn `INSERT -> DELETE` nets `0`); non-delete `0x01` keys track lexicographical min/max of `logical_key.substr(6)`. Stamp `delta.commit_ts = commit_ts` before invoking `PostCommitMutationCallback`.
   - Implement `StatsManager::BeginAnalyze(tid)` / `AbortAnalyze(tid)` (RAII `AnalyzeStatsScope` started BEFORE `txn->Begin()` in `StatsAnalyzer`), buffering `pending_analyze_deltas` while `active_analyzes > 0` (capped at 4,096 entries with aggregate fallback). On `UpdateTableStats(tid, stats, analyzed_read_ts)`: advance `last_analyzed_read_ts`, replay strictly `entry.commit_ts > analyzed_read_ts` into `live_row_delta` and `live_min/max_pk_suffix`, decrement `active_analyzes`, and clear `pending_analyze_deltas` when `active_analyzes == 0`. Inside `RecordCommittedTableMutations`, skip `net_row_delta` and bounds when `delta.commit_ts <= last_analyzed_read_ts`. On `AbortAnalyze`, decrement `active_analyzes` and clear `pending_analyze_deltas` strictly when `active_analyzes == 0`.
   - Update `EstimateSeqScanRows()`, `EstimateColumnRangeSelectivity()`, and `PhysicalSeqScan` parallel gating (`seq_scan.cpp`) to consult `LiveTableStatsView::EffectiveRowCount()` and `live_min/max_pk_key`; keep `pg_class.reltuples` exposing `base->row_count`.
   - Fix `EstimateColumnRangeSelectivity()` out-of-bounds tail probability using `delta_frac` and leading-PK live bounds interpolation, with non-zero floor when `live_row_delta <= 0` while preserving contradiction pruning (`x < 5 AND x > 10`).
4. **Tests & Grouped Commits**:
   - Add/extend unit tests in `stats_analyze_test` and `stats_cost_test` verifying:
     - Pointer identity across repeated `GetTableStats()` calls (`p1.get() == p2.get()`).
     - Pre-encoded MCV/histogram key parity & O(1) lookup.
     - 64-shard mutation counter persistence across DB close + reopen (`cf_sys["stats_mut:*"]`).
     - Same-txn `INSERT -> DELETE` net-0 row delta, concurrent commit during `ANALYZE` linearizability (no double-count / no dropped delta), delayed post-commit callback with `commit_ts <= analyzed_read_ts` ignored.
     - Fresh post-`ANALYZE` monotonic PK inserts produce non-zero out-of-bounds selectivity and avoid catastrophic INLJ plan flips.
   - Commit cleanly in 2–3 logical commits (e.g., zero-copy `TableStats` + pre-encoded keys, 64-shard persistent mutation counters + online commit deltas, out-of-bounds live selectivity + tests).

---

## Task 2: Shared `KeyCodec::ComputeMidpointKey`, Table-Scoped SST Sampling (`PlanTableSampleRanges`) & Unified `StatsAnalyzer` Range Sampling

### Goal
Place a single skew-resilient, prefix-free `ComputeMidpointKey` in `src/storage/` shared across storage and execution, add table-scoped SST + MemTable approximate range sizing and range sampling to `StorageAccess` / `RocksEngine`, and unify `StatsAnalyzer::ScanAndSampleTable` onto a single bounded-work sampling loop with exact PostgreSQL Haas-Stokes NDV extrapolation.

### Primary Files
- `src/storage/key_codec.{hpp,cpp}` (`KeyCodec::ComputeMidpointKey` — multi-byte big-endian arithmetic strictly preserving `TxnIterator`'s prefix-free invariant)
- `src/execution/range_split_utils.{hpp,cpp}` (delegate `ComputeMidpointKey` to `KeyCodec::ComputeMidpointKey` — zero duplicate logic)
- `src/storage/storage_access.hpp` (`TableSamplePlan`, `PlanTableSampleRanges`, `EstimateRangesApproximateBytes`)
- `src/storage/rocks_engine.{hpp,cpp}` (implement `EstimateRangesApproximateBytes` with UDT `rocksdb::EncodeU64Ts(kMaxUdtTs)` / `EncodeU64Ts(0)` and `INCLUDE_FILES | INCLUDE_MEMTABLES`; implement `PlanTableSampleRanges` with SST interior boundaries + L0/MemTable `first_key`/`last_key` `ComputeMidpointKey` bisection fallback)
- `src/execution/stats/stats_analyzer.{hpp,cpp}` (unified single-path `ScanAndSampleTable` across `plan.ranges`, 16 buckets, `kMinBucketScanRawBytes = 64 KiB` + `4x` hard cap, safe `sampled_approx_bytes == 0` defense + `max_reasonable_scale`, PostgreSQL Haas-Stokes NDV with count-capped-at-2 singletons for single-column and `BuildMultiColNdistinct`)
- Tests: `tests/unit/stats_analyze_test.cpp`, `tests/unit/storage_test.cpp` (or `key_codec_test.cpp` / `rocks_engine_test.cpp`)

### Key Invariants & TDD Steps
1. **Shared `KeyCodec::ComputeMidpointKey`**:
   - Strictly preserve `mid.size() <= std::min(lo.size(), hi.size())` and return `std::nullopt` for adjacent keys (`gap <= 1`).
   - When `hi[diff_idx] - lo[diff_idx] == 1` and `min_len > diff_idx + 1`, perform big-endian integer averaging over `width = std::min<size_t>(4, min_len - diff_idx)` whenever `hi_val - lo_val >= 2`, writing back big-endian bytes into `mid` (giving balanced splits on big-endian `INT4`/`INT8` keys).
   - Forward `execution/range_split_utils.cpp`'s `ComputeMidpointKey` directly to `KeyCodec::ComputeMidpointKey`.
2. **Table-Scoped `EstimateRangesApproximateBytes` & `PlanTableSampleRanges`**:
   - Format UDT boundaries explicitly: `lo + EncodeU64Ts(kMaxUdtTs)` for inclusive start; `hi + EncodeU64Ts(kMaxUdtTs)` for exclusive end (or `hi + EncodeU64Ts(0)` when `inclusive_end == true`).
   - Use `SizeApproximationFlags::INCLUDE_FILES | SizeApproximationFlags::INCLUDE_MEMTABLES`.
   - In `PlanTableSampleRanges(storage_id, target_buckets, min_bytes_for_sampling)`:
     - Compute `estimated_total_bytes` strictly on `[table_prefix, next_table_prefix)`.
     - If `< min_bytes_for_sampling` or `target_buckets <= 1`: return `{ is_sampled = false, ranges = {{table_prefix, next_table_prefix}} }`.
     - Collect interior SST boundaries strictly inside `(table_prefix, next_table_prefix)`. If `< 2` interior SST keys exist (multi-GB L0 or MemTable), probe `first_key` / `last_key` via two O(log N) seeks on `cf_data` (`kMaxUdtTs`) and recursively bisect with `KeyCodec::ComputeMidpointKey` up to `target_buckets` intervals.
     - Weight elementary intervals via one batched `EstimateRangesApproximateBytes` call, deterministically select `K = min(target_buckets, non_empty)` byte-weighted disjoint intervals (seeded by `storage_id ^ estimated_total_bytes`), and return `TableSamplePlan`.
3. **Single-Path `StatsAnalyzer::ScanAndSampleTable` & Exact Haas-Stokes NDV**:
   - Default `sampling_threshold_bytes = 4 MiB` (configurable via `DatabaseConfig` / test setter for fast deterministic tests without writing 4+ MiB every time).
   - Scan `plan.ranges` in ONE loop: small tables (`!plan.is_sampled`) scan 100% exactly; large tables (`plan.is_sampled`) cap each of the 16 buckets at `max_rows_per_bucket = max(64, kAnalyzeSampleRows / plan.ranges.size())` with `kMinBucketScanRawBytes = 64 KiB` continuation (hard ceiling `4x`) so every stopped bucket crosses multiple 16 KiB SST blocks.
   - Measure `sampled_approx_bytes` on the exact scanned sub-intervals (`[lo_i, hi_i)` exclusive or `[lo_i, last_scanned_key]` inclusive), apply safe `sampled_approx_bytes == 0` fallback (`min(estimated_total_bytes, max(1, total_raw_scanned_bytes))`) and `max_reasonable_scale` clamp, and extrapolate `row_count`.
   - Track exact value counts capped at `2` in `ColumnStatsAccumulator` and `BuildMultiColNdistinct` to compute $d$ and singleton count $f_1$, applying PostgreSQL's Haas-Stokes formula $\hat{D} = \text{clamp}(\text{round}(n \cdot d / (n - f_1 + f_1 \cdot n / N)), d, N)$ whenever `is_sampled == true`.
4. **Tests & Grouped Commits**:
   - Test `KeyCodec::ComputeMidpointKey` on `INT8`, `INT4`, adjacent keys, and `PrefixUpperBound` strings (verifying `lo < mid < hi` and prefix-free length bound).
   - Test `EstimateRangesApproximateBytes` isolation across adjacent tables in shared SSTs & unflushed MemTables.
   - Test `PlanTableSampleRanges` small-table exact path, multi-SST weighted path, and single-L0/MemTable midpoint-bisection fallback.
   - Test `StatsAnalyzer` sampled `ANALYZE` accuracy (row count, NDV for unique PK + low-cardinality + Zipfian columns, MCVs, histograms, multi-col `ndistinct`, and bounded scanned rows).
   - Commit cleanly in 2 commits (storage midpoint + table-scoped sampling primitives; unified `StatsAnalyzer` sampling + Haas-Stokes NDV).

---

## Task 3: True MVCC Catalog (`committed_history_`, `ApplyObjectDelta`), MDL/PlanCache Integration & `schema_history` Hygiene

### Goal
Replace single-snapshot full-database catalog rebuilds with a single-path versioned `CatalogSnapshot` history ring and incremental derived-index maintenance, enabling true MVCC read-only queries across concurrent DDL while strictly fencing concurrent DML writes/DDLs, maintaining deadlock-free MDL and `READ COMMITTED` freshness, eliminating `ryow_cache_` leaks on abort, and capping/optimizing `schema_history`.

### Primary Files
- `src/catalog/catalog_types.hpp` ($O(V \times C)$ `RefreshEvolutionLayouts()`, `kMaxSchemaHistoryVersions = 256`)
- `src/catalog/catalog_store.{hpp,cpp}` (`CatalogSnapshot::ApplyObjectDelta` with full cross-namespace uniqueness parity, `committed_history_` deque, `oldest_active_read_ts_fn_`, `PruneSnapshotHistory()`, `VisibleAndCommittedSnapshots()` binary-search MVCC lookup, `LatestSnapshotWithRyow()`, `IsHistoricalSnapshot()`, `ValidateStageAndCommitDdl()` optimistic epoch check, `OnTxnAborted()`)
- `src/catalog/catalog.{hpp,cpp}`, `src/catalog/catalog_view.{hpp,cpp}` (`CheckTableWriteCompatible()`, `IsHistoricalSnapshot()`, `LatestSnapshotWithRyow()`, optional `viewer_txn` on epoch getters, `TruncateTableInTxn()` clearing `schema_history`, 257th-evolution forced rewrite cap)
- `src/txn/txn_manager.{hpp,cpp}` (`SetPostAbortCallback(...)` invoked strictly when `HasMetaWrites()` was true on `Abort()` / `~Transaction()`)
- `src/server/database.cpp` (wire `oldest_active_read_ts_fn_`, `SetPostAbortCallback`, and `PruneSnapshotHistory()` inside `RunVacuumBody()`)
- `src/server/txn_statement_scope.{hpp,cpp}`, `src/server/session.cpp`, `src/server/metadata_lock_planner.{hpp,cpp}`, `src/server/plan_cache.{hpp,cpp}` (`READ COMMITTED` `LatestSnapshotWithRyow` + `pre_mdl_ddl_epoch` retry loop, historical RR/SER `RENAME` dual-lock before `CanonicalizeMdlTargets`, `PlanCacheManager` bypass when `IsHistoricalSnapshot(txn)`)
- `src/execution/operators/dml_insert.cpp`, `dml_update.cpp`, `dml_delete.cpp`, `lock_rows.cpp`, `src/execution/fk_enforcer.cpp` (call `CheckTableWriteCompatible()` on write targets & FK parent/child tables)
- Tests: `tests/unit/catalog_test.cpp`, `tests/integration/transactional_ddl_test.cpp`, `tests/integration/alter_truncate_ctas_fk_test.cpp`, `tests/integration/olap_rewrites_integration_test.cpp`, `tests/integration/constraint_rewrites_integration_test.cpp`

### Key Invariants & TDD Steps
1. **`CatalogSnapshot::ApplyObjectDelta` & `RebuildDerivedIndexes` Parity**:
   - Implement `Status CatalogSnapshot::ApplyObjectDelta(...)` updating all 14 derived maps incrementally in $O(\text{affected object's indexes + FKs})$ while running the exact same cross-namespace collision checks as `RebuildDerivedIndexes()` (`42P07` / `42P06` / `42710`).
   - Reuse `ApplyIncrementalMetaDelta()` in BOTH `ValidateStageAndCommitDdl` and `BuildRyowSnapshot()`. Retain `RebuildDerivedIndexes()` strictly for `LoadFromDisk()`.
   - Enforce optimistic concurrency in `ValidateStageAndCommitDdl`: for every `0x03` object mutated/deleted by a non-`READ_COMMITTED` DDL txn, verify its version/epoch in `latest` matches the txn's base snapshot.
2. **Versioned Snapshot Ring (`committed_history_`) & True MVCC Read/Write Separation**:
   - Store `std::deque<VersionedCatalogSnapshot> committed_history_` sorted ascending by `commit_ts`; O(1) fast path when `history.size() == 1 || read_ts >= back().commit_ts`; binary search for historical `REPEATABLE READ`/`SERIALIZABLE` snapshots.
   - Prune front entries where `committed_history_.size() > 1 && committed_history_[1].commit_ts <= safe_gc_ts` on DDL commit and in `Database::RunVacuumBody()`.
   - Add `Catalog::CheckTableWriteCompatible(table_id, txn)` comparing `latest->table_schema_epochs[tid] != visible->table_schema_epochs[tid]` (or dropped in `latest`) -> `40001 SERIALIZATION_FAILURE`, wired into `PhysicalInsert`, `PhysicalUpdate`, `PhysicalDelete`, `PhysicalLockRows`, and `FkEnforcer`.
   - Bypass shared `PlanCacheState` in `PlanCacheManager` when `catalog.IsHistoricalSnapshot(txn)` is true.
   - Fix `TxnStatementScope` + `Session::AcquireStatementMdl` (`READ COMMITTED` resolves MDL & `cached_stmt_mdl` against `LatestSnapshotWithRyow(active_txn)` with `pre_mdl_ddl_epoch` lock-and-recheck loop around `BeginStatement()`), and in `MetadataLockPlanner::CollectMdlTargets` append `(latest_schema, latest_name)` `ACCESS_SHARE` for renamed tables strictly BEFORE `CanonicalizeMdlTargets`.
3. **Hygiene (`ryow_cache_` Abort Eviction, `O(V*C)` `RefreshEvolutionLayouts`, `schema_history` Cap/Truncate)**:
   - Wire `TxnManager::SetPostAbortCallback` -> `CatalogStore::OnTxnAborted(txn_id)` strictly for transactions with `HasMetaWrites()`.
   - Optimize `TableCatalogEntry::RefreshEvolutionLayouts()` using a single `col_id_to_phys_slot` hash map per historical version.
   - Enforce `kMaxSchemaHistoryVersions = 256` (force table rewrite on 257th evolution) and clear `schema_history` in `TruncateTableInTxn()`.
4. **Tests & Grouped Commits**:
   - Add tests for incremental derived-index parity vs `RebuildDerivedIndexes()`, concurrent duplicate `CREATE TABLE`/`VIEW`/`INDEX` collision under RR, true MVCC `REPEATABLE READ` `SELECT` across `ALTER TABLE`/`DROP TABLE`/`CREATE INDEX`/`TRUNCATE`/`RENAME`, `40001` on post-DDL `REPEATABLE READ` DML & concurrent DDL, `READ COMMITTED` explicit txn seeing DDL committed between Statement 1 and Statement 2, `ryow_cache_` zero-leak on aborted DDL, `committed_history_` GC pruning, and `schema_history` clear on `TRUNCATE`.
   - Update the 3 old single-snapshot RR-SELECT integration tests (`alter_truncate_ctas_fk_test.cpp`, `olap_rewrites_integration_test.cpp`, `constraint_rewrites_integration_test.cpp` — noting subtest `(d)` asserts `42703 UNDEFINED_COLUMN` for post-snapshot column `z`).
   - Commit cleanly in 3 logical commits (`ApplyObjectDelta` + `schema_history`/`ryow_cache_` hygiene; `committed_history_` + `CheckTableWriteCompatible` + `PlanCache` bypass; MDL `READ COMMITTED` freshness + `RENAME` dual-lock + test updates).

---

## Task 4: Retire AQE-3 (`AdaptiveHashJoinSource`) & Harden Optimizer, Cost Model, `PartitionedTopN`, `PspDispatcher` & Subquery Memoization

### Goal
Remove the parallelism-blocking AQE-3 `AdaptiveHashJoinSource` completely while keeping lean AQE-1/AQE-2/AQE-4, fix cost-model & DPhyp parallel/index-width bugs, add single-operator streaming pre-sorted mode to `PhysicalPartitionedTopN`, broaden `PspDispatcher` coverage, and memoize `BoundSubqueryExpr` compilation.

### Primary Files
- `src/execution/operators/join_operators.hpp`, `src/execution/operators/adaptive_join.cpp`, `src/execution/pipeline_builder_joins.cpp`, `src/execution/aqe_safety_gates.{hpp,cpp}`, `src/execution/pipeline.{hpp,cpp}` (hard-delete AQE-3 `AdaptiveHashJoinSource` and AQE-3-only helpers; keep AQE-1/AQE-2/AQE-4)
- `src/optimizer/cost_model_physical.cpp` (`PhysicalSeqScan` `preserve_order` parallel worker fix; `EstimatePhysicalNode(PARTITIONED_TOP_N)` hash-heap vs streaming pre-sorted cost calibration; non-covering secondary index width calibration)
- `src/optimizer/cost_model_logical.cpp` (non-covering secondary index `cf_index` scan width calibration in `BuildIndexScanAccessPath`)
- `src/optimizer/join_order.cpp` (DPhyp `idx_e.parallel_eligible` aligned with `PhysicalIndexScan::SupportsParallel()`)
- `src/optimizer/physical_plan.hpp`, `src/optimizer/physical_optimizer.cpp`, `src/execution/operators/partitioned_topn.{hpp,cpp}`, `src/execution/pipeline_builder_windows.cpp` (`PhysicalPartitionedTopNNode::input_presorted`, optimizer cost comparison between hash-partitioned vs streaming pre-sorted `(partition_by, order_by)`, O(1)-RAM streaming execution in `PartitionedTopNOp`)
- `src/optimizer/psp_dispatcher.cpp` (`IN ($1, ...)` / `= ANY($1)` + trailing composite index column when prefix columns have equality predicates)
- `src/optimizer/optimizer_context.hpp`, `src/optimizer/physical_expr_lowering.cpp` (`SubqueryMemoKey { orig_subquery, outer_slot_fingerprint }` memoization before `cloned_sub` allocation)
- Tests: `tests/unit/optimizer_test.cpp`, `tests/unit/psp_plan_cache_test.cpp`, `tests/integration/aqe_psp_integration_test.cpp`, `tests/e2e/test_aqe_and_psp.py`

### Key Invariants & TDD Steps
1. **Hard Deletion of AQE-3 (`AdaptiveHashJoinSource`)**:
   - Delete `AdaptiveHashJoinSource`, AQE-3 wrapping in `pipeline_builder_joins.cpp`, and AQE-3-exclusive gates/helpers (`ShouldPreserveParallelProbe`, `IsAdaptiveHashJoinEligible`, `ExecuteSingleSide`, `PreLoweredSide`, etc.).
   - Verify `rg "AdaptiveHashJoinSource|build-probe-swap"` returns zero matches in `src/`.
   - Update `aqe_psp_integration_test.cpp` and `tests/e2e/test_aqe_and_psp.py` to assert native parallel `HashJoin` preservation and compile-time optimal build-side selection via online stats.
2. **Cost Model & DPhyp Fixes**:
   - `cost_model_physical.cpp`: `eff_workers = scan.preserve_order ? 1u : ctx.config.max_parallel_workers`.
   - `join_order.cpp`: `idx_e.parallel_eligible = (sat_mask == 0 && ctx.config.max_parallel_workers > 1 && cand_est.rows >= static_cast<double>(ctx.config.min_parallel_rows))`.
   - Non-covering secondary index path includes `cf_index` scan width alongside `cf_data` point-lookup cost.
3. **Single-Operator Streaming Pre-Sorted `PartitionedTopN`**:
   - Add `bool input_presorted = false;` on `PhysicalPartitionedTopNNode`.
   - In `PhysicalOptimizer::LowerLogicalNode(PARTITIONED_TOP_N)`, compare hash-partitioned (`input_presorted = false`, empty child properties) vs streaming pre-sorted (`input_presorted = true`, child `OrderSpec` on `(partition_by, order_by)`, preserving `(partition_by, order_by)` output order) and choose the cheaper plan.
   - Implement O(1)-RAM streaming execution in `PartitionedTopNOp` for `ROW_NUMBER`, `RANK`, and `DENSE_RANK` when `input_presorted == true` (including `NULL` equality semantics matching hash-partitioned mode!).
4. **`PspDispatcher` Extensions & Subquery Compilation Memoization**:
   - Recognize parameterized `IN` / `= ANY` predicates and trailing composite index columns when prefix columns have equality predicates.
   - Memoize `BoundSubqueryExpr` compilation inside `LowerBoundExprToPhysical` BEFORE `cloned_sub` allocation, keyed by `(orig_subquery_ptr, resolved_outer_slot_fingerprint)` (empty fingerprint for uncorrelated subqueries).
5. **Tests & Grouped Commits**:
   - Add unit tests for every fix (`preserve_order` cost, DPhyp `IndexScan` parallelism, wide secondary index crossover, `PartitionedTopN` streaming pre-sorted correctness for `ROW_NUMBER`/`RANK`/`DENSE_RANK` + `NULL` partitions + sort elimination, `PspDispatcher` `IN` & composite trailing column, `BoundSubqueryExpr` memoization hit/miss for uncorrelated & correlated subqueries with different outer layouts).
   - Commit cleanly in 3 logical commits (retire AQE-3; optimizer cost model + `PartitionedTopN` streaming mode; `PspDispatcher` + subquery memoization).

---

## Task 5: Zero-Alloc `FilterChunkComposite`, End-to-End INLJ `rf_probes` (`BKA-INLJ`), Parallel Scan Skew/Cliff Fixes & `CheckCancelled()` Gaps

### Goal
Eliminate per-chunk allocations in composite RuntimeFilter probing, wire RuntimeFilter pushdown end-to-end into `PhysicalIndexNestedLoopJoin` and `AdaptiveInljProbeOp` without breaking `BKA-INLJ`, fix `DynamicRangeQueue` work-stealing starvation and single-SST/skewed parallel scan cliffs, and close the 3 remaining cancellation gaps.

### Primary Files
- `src/execution/runtime_filter.{hpp,cpp}` (`std::array<const Vector*, 16>` + `EncodeVectorTupleKey(std::span<const Vector* const>, ...)` zero-alloc `FilterChunkComposite`)
- `src/optimizer/runtime_filter_pushdown.cpp` (handle `PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN` in `TraceProbeColumnToScans`)
- `src/execution/operators/seq_scan.{hpp,cpp}` (extract non-slicing `scan_detail::RunRuntimeFilterCascadeMask` called by `ApplyRuntimeFiltersToChunk`; Mode A `first_key`/`last_key` interior pre-split preserving `[narrowed_start, ..., narrowed_end)` + single-SST/MemTable Mode A activation when `estimated_rows >= max(min_parallel_rows, 8192)`)
- `src/execution/operators/index_scan.{hpp,cpp}`, `src/execution/operators/index_nested_loop_join.{hpp,cpp}`, `src/execution/operators/adaptive_join.cpp`, `src/execution/pipeline_builder_joins.cpp` (propagate `inner_scan_node.rf_probes` to `PhysicalIndexNestedLoopJoin` and `AdaptiveInljProbeOp` both branches; evaluate `active_rfs_` in `BatchPointLookup` via `RunRuntimeFilterCascadeMask` remapping `out_outer_to_inner_row[r] = -1` without slicing `out_inner_chunk`; keep `BKA-INLJ` enabled when `rf_probes` is non-empty)
- `src/execution/range_split_utils.{hpp,cpp}` (`DynamicRangeQueue::ClaimRange()` resetting `slots_[worker_id].splits_done.store(0, relaxed)`)
- `src/storage/rocks_engine.cpp` (byte-weighted `CollectTableSplitKeys()` via `EstimateRangesApproximateBytes`)
- `src/execution/fk_enforcer.cpp` (`CheckCancelled()` every 256 rows)
- `src/execution/operators/window_frame.{hpp,cpp}`, `src/execution/operators/window.cpp` (`CheckCancelled()` every 4,096 nodes in `WindowPageSegmentTree::Build()`)
- `src/txn/txn_iterator.{hpp,cpp}`, `src/txn/transaction.{hpp,cpp}` (optional `const SessionActivity*` / `CheckCancelled()` every 1,024 skipped versions/tombstones, preserving zero `src/txn/ -> src/execution/` deps!)
- Tests: `tests/unit/native_parallel_exec_test.cpp`, `tests/unit/window_paged_spill_test.cpp`, `tests/integration/alter_truncate_ctas_fk_test.cpp`, `tests/unit/txn_mvcc_test.cpp`, `tests/unit/optimizer_test.cpp`

### Key Invariants & TDD Steps
1. **Zero-Alloc `FilterChunkComposite` & End-to-End INLJ `rf_probes` (`BKA-INLJ`)**:
   - Replace throwaway `std::vector<Vector>` copies with `const Vector*` spans in `FilterChunkComposite`.
   - Push RuntimeFilters through `INDEX_NESTED_LOOP_JOIN` in `TraceProbeColumnToScans`, forward `rf_probes` into `PhysicalIndexNestedLoopJoin` and BOTH branches of `AdaptiveInljProbeOp`.
   - Evaluate `active_rfs_` inside `BatchPointLookup` via `RunRuntimeFilterCascadeMask` and remap rejected `out_outer_to_inner_row[r] = -1` (preserving `out_inner_chunk` indexing, `LEFT`/`ANTI` join semantics, and `BKA-INLJ` eligibility!).
2. **Parallel Scan Work Stealing & Byte-Weighted / Single-SST Mode A**:
   - Reset `slots_[worker_id].splits_done.store(0, memory_order_relaxed)` inside `DynamicRangeQueue::ClaimRange()`.
   - Weight SST intervals by `EstimateRangesApproximateBytes` in `RocksEngine::CollectTableSplitKeys()`.
   - In `PhysicalSeqScan` Mode A: probe `first_key` / `last_key` via MVCC+RYOW-aware `txn_->ScanRangeNoSsi(FORWARD/BACKWARD, kOlapScanReadOptions)` strictly to compute balanced interior pre-split keys while keeping first bound `narrowed_start` and final exclusive bound `narrowed_end`; activate Mode A on single-SST/MemTable tables when `estimated_rows >= max(min_parallel_rows, 8192)`.
3. **Cancellation Gaps**:
   - `FkEnforcer`: `exec_ctx_->CheckCancelled()` every 256 rows in parent/child scan & cascade loops.
   - `WindowPageSegmentTree::Build()`: check cancellation every 4,096 nodes.
   - `TxnIterator`: accept optional `const SessionActivity* activity = nullptr` (note: `SessionActivity` lives in `src/common/`, already accessible to `src/txn/` with zero upward dependency!) and check cancellation every 1,024 skipped versions/tombstones.
4. **Tests & Grouped Commits**:
   - Add tests verifying composite RF correctness, INLJ + BKA-INLJ + `AdaptiveInljProbeOp` `rf_probes` filtering (`INNER`/`LEFT`/`SEMI`/`ANTI`), `DynamicRangeQueue` repeated stealing after adjacent-key failure, byte-weighted SST splits + single-SST Mode A preserving last row & RYOW rows, and cancellation responsiveness in `FkEnforcer`, `WindowPageSegmentTree::Build()`, and tombstone-heavy `TxnIterator`.
   - Commit cleanly in 3 logical commits (zero-alloc composite RF + end-to-end INLJ `rf_probes`; parallel scan `DynamicRangeQueue` / byte-weighted splits / single-SST Mode A; `CheckCancelled()` gaps).

---

## Task 6: Final Whole-Branch Review, Multi-Sanitizer Verification & Status Closure

### Goal
Run an independent `Model: "pro"` whole-branch review over all Stage 8.5 commits, fix any findings, prove 0 warnings + 0 layer violations + 100% pass across `build`, `build-asan`, `build-tsan`, and E2E pytest, and mark the Stage 8.5 spec, plan, and master roadmap complete.

### Verification Gate
1. `python3 scripts/check_layer_deps.py` PASS (`0` SCCs).
2. `cmake --build build`, `cmake --build build-asan`, `cmake --build build-tsan` — **0 warnings**.
3. `ctest --test-dir build --output-on-failure -E e2e` — **100% PASS**.
4. Targeted Stage 8.5 suites on `build-asan` (`ASAN_OPTIONS=detect_container_overflow=0`) and `build-tsan` — **100% PASS, 0 leaks/races**.
5. `.venv/bin/pytest tests/e2e/ -v` — **100% PASS**.
6. Update Spec (`Status: Completed`), Plan (all `[x]`), and Roadmap Stage `8.5` (`[x] Complete`) and commit on `main`.
