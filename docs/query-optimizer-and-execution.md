# Query Optimizer, Statistics & Vectorized Execution Engine

RockSQL's SQL engine combines a **zero-pipeline OLTP fast path** with a **4-stage logical optimizer**, a **DPhyp hypergraph join enumerator**, a **unified property-enforced physical optimizer** (supporting dual-path RowStore vs. ColumnarReplica routing), and a **morsel-driven vectorized execution engine** with Adaptive Query Execution (AQE).

---

## Compilation Pipeline, Plan Cache & OLTP Fast Path

### Per-Table Versioned `PlanCacheManager`
Prepared statements (Extended Query `Parse`/`Bind`/`Execute` and SQL `PREPARE`/`EXECUTE`) are cached per session under bounded LRU caps (`max_cached_plans_per_session = 256`, `max_plan_cache_bytes_per_session = 8 MiB`):

- **Fine-grained `PlanDependencySet` invalidation**: Tracks global `validated_ddl_epoch` (single atomic fast-path check), `schema_ddl_epoch`, per-table `{table_id, schema_epoch, replica_epoch}` (`TableEpochDep`), per-view `ViewEpochDep`, and `UnqualifiedNameDep` (catching `search_path` shadowing). Unrelated DDL on other tables never invalidates cached plans.
- **PostgreSQL Generic vs. Custom Policy**: Supports `plan_cache_mode` (`auto`, `force_generic_plan`, `force_custom_plan`). In `auto` mode, evaluates custom plans during warmup before switching to a generic plan when cost-equivalent.
- **Historical Snapshot Bypass**: Transactions reading a historical catalog snapshot bypass the live plan cache so plans always match their MVCC catalog view.

### Parameter-Sensitive Plan (`PspDispatcher`)
When a prepared query filters on a skewed column (`= $1`, `IN ($1, ...)`, `= ANY($1)`, or composite trailing columns), a single generic plan can be suboptimal across hot vs. rare parameter values. `PspDispatcher` classifies bound parameter values into selectivity buckets using pre-encoded MCV/histogram keys and caches a specialized physical plan per bucket (e.g., IndexScan for rare values vs. Columnar/SeqScan for frequent values).

### Zero-Pipeline OLTP Fast Path (`PointPlanner` & `PointExecutor`)
Single-row Primary Key `SELECT` queries (and simple PK `INSERT`/`UPDATE`/`DELETE`) skip full pipeline construction:
- **`PointPlanner`** recognizes PK equality lookups (with optional residual filter, projection, and `LIMIT`/`OFFSET`) and compiles them into a compact `PointPlan` with **zero warmup delay**.
- **`PointExecutor`** (`src/execution/point_executor.cpp`) calls `Transaction::Get` and `RowCodec` directly without constructing `PipelineBuilder`, `PipelineDriver`, `QueryMemoryPool`, or `DataChunk`.
- **Fused Wire I/O**: On the PostgreSQL wire path, `PointExecutor` serializes the single result row straight into the Asio output buffer, minimizing allocations and delivering sub-millisecond OLTP latency.

---

## Statistics Engine & Cardinality Estimation

### Zero-Copy Immutable `TableStats` & Online Mutation Tracking
- `StatsManager` publishes immutable `std::shared_ptr<const TableStats>` snapshots containing pre-encoded MemComparable MCV and equi-depth histogram keys plus an O(1) `col_id_to_idx` map.
- Committed DML updates row counts and modification counters via 64-shard `AtomicTableMutationSlot`s persisted non-sync to `cf_sys["stats_mut:<tid>"]` and applies online `TableCommitStatsDelta`s so table cardinalities stay accurate between `ANALYZE` runs.
- `IsTableStatsVisibleForTxn()` isolates historical MVCC snapshots from newer stats published after a transaction's `read_ts`.

### SST Range Sampling `StatsAnalyzer` & `AUTO-ANALYZE`
- **`ANALYZE`** (and background `AUTO-ANALYZE`, triggered once modifications reach `threshold + floor(scale_factor * baseline_rows)`):
  - Small tables (`< 4 MiB` approximate storage footprint) undergo an exact scan.
  - Larger tables use `RocksEngine::PlanTableSampleRanges` (backed by `KeyCodec::ComputeMidpointKey`) to perform bounded 16-bucket random range sampling over `cf_data` SSTs + MemTables using `kOlapScanReadOptions` (`fill_cache = false`), estimating distinct counts with the **Haas-Stokes NDV estimator** and building MCV lists + equi-depth histograms.
  - Runs under `SHARE_UPDATE_EXCLUSIVE` MDL (non-blocking for concurrent `SELECT` and DML) with `AnalyzeStatsScope` linearizability.
- **Extended Multi-Column Statistics**: Supports `CREATE STATISTICS ... (ndistinct, dependencies, mcv) ON col1, col2 FROM tbl` (`pg_statistic_ext` / `pg_stats_ext`), eliminating independence-assumption underestimation on correlated predicates and `GROUP BY` keys.

---

## 4-Stage Logical Optimizer

`Optimizer::Optimize` (`src/optimizer/optimizer.cpp`) runs a feature-gated, context-aware logical optimization pipeline with zero-allocation structural feature scanning (`CollectPlanFeatures`):

1. **Stage 1 — Normalization & Decorrelation (Single Pass)**:
   - `constant_folding`: Bottom-up constant evaluation, SQL 3VL simplification, and `WHERE FALSE` pruning.
   - `subquery_decorrelate`: Neumann-Kemper general subquery and `LATERAL` unnesting into `SEMI`, `ANTI`, `MARK`, `SINGLE`, or `LEFT` joins (with memoized compilation for any residual `BoundSubqueryExpr`).
2. **Stage 2 — Bounded Dirty-Flag Fixed-Point Rewrite Loop** (up to 16 rounds until convergence):
   - `outer_join_simplification`: Demotes `FULL`/`RIGHT`/`LEFT` joins to `INNER` when null-rejecting predicates exist.
   - `predicate_pushdown`: Pushes filters across projections, joins, unions, and CTE boundaries.
   - `equivalence_class`: Derives transitive equalities (`a = b AND b = c => a = c`) and propagates constant bounds via `ValueDomain`.
   - `constraint_rewrites`: Eliminates redundant joins/distincts/predicates using `PRIMARY KEY`, `UNIQUE`, `NOT NULL`, `CHECK`, and `FOREIGN KEY` constraints.
   - `partitioned_topn`: Rewrites `ROW_NUMBER() / RANK() / DENSE_RANK() OVER (PARTITION BY ... ORDER BY ...) <= k` into a single streaming `PartitionedTopN` operator.
   - `constant_folding`: Cleans up newly exposed constant expressions.
3. **Stage 2.5 — Cost-Based Structural Rewrites**:
   - `cte_cost_optimizer`: Cost-based choice between inlining vs. materializing multi-reference CTEs (`MATERIALIZED` / `NOT MATERIALIZED` hints honored).
   - `eager_aggregation`: Pushes partial aggregation below joins when reduction is profitable.
4. **Stage 3 — Join Ordering**:
   - `in_list_rewrite`: Converts large `IN` / `NOT IN` lists into hash `SEMI` / `ANTI` joins while keeping index-absorbable `IN` lists intact for index access.
   - `join_reordering`: **DPhyp** hypergraph-based join order enumeration (`join_hypergraph.cpp`, `join_order.cpp`) supporting inner, outer, semi, anti, and non-inner join predicates with Pareto-optimal plan pruning.
5. **Stage 4 — Cleanup**:
   - `column_pruning`: Eliminates unused columns strictly before physical lowering and DPhyp cost calculation so scan width costs accurately reflect projected columns (critical for columnar vs. row-store costing).

---

## Unified Property-Enforced `PhysicalOptimizer` & Dual-Path Routing

`PhysicalOptimizer` (`src/optimizer/physical_optimizer.cpp`) lowers logical plans into binder-free `PhysicalPlanNode` trees while enforcing physical properties (sort order, distinctness, parallelism):

### Dual-Path RowStore vs. ColumnarReplica Costing
For every base table scan (`LowerGetLeaf` and DPhyp `SeedLeaves`), when a table has a `READY` columnar replica and `enable_columnar_scan = on` (and `!LowerContext::force_row_store`, e.g., not `FOR UPDATE` / DML target):
- The cost model evaluates **both** `ROW_ROCKSDB` (including PK/secondary index scans, covering index scans, `MultiIndexScan`, and reverse index scans) and **`COLUMNAR_PAX`** (costed strictly by projected column widths, ZoneMap selectivity, and compression factor).
- **Order-property distinction**: `DeriveSeqScanProperties` assigns PK sort order strictly to `ROW_ROCKSDB` scans, never to `COLUMNAR_PAX` (whose segment order is append/compaction-ordered). If a query benefits from PK order (e.g., `ORDER BY pk LIMIT 10` or `MergeJoin` / `StreamAgg`), the property enforcer compares PK-ordered RowStore vs. Columnar + Sort and picks the globally cheapest plan.

### Join & Aggregation Physical Operators
- **Join choices**: `HashJoin` (SIMD `SwissTable`, broadcast/partitioned parallel, spillable), `IndexNestedLoopJoin` (including Batched Key Access **BKA-INLJ** using `MultiGet` + `RuntimeFilter` cascade), `MergeJoin` (order-preserving), `RangeJoin` (inequality/interval joins), `AsOfJoin` (time-series nearest-match joins), `NestedLoopJoin`, and `DependentJoin`.
- **Aggregation & Top-N choices**: `HashAgg` (radix-partitioned parallel + spillable), `StreamAgg` (exploiting input sort order), `TopN` (bounded heap), and `PartitionedTopN` (supporting `input_presorted` single-operator streaming when input is already partitioned/ordered).
- **Runtime Filter Pushdown**: `runtime_filter_pushdown.cpp` attaches Bloom and Min/Max `RuntimeFilter`s from HashJoin build sides down to probe-side `SeqScan` (both RowStore and Columnar ZoneMaps) and `BKA-INLJ` probes.

---

## Vectorized Execution Engine

Execution runs on `DataChunk` batches (up to `2,048` rows) of columnar `Vector`s (`FLAT`, `CONSTANT`, `DICTIONARY` encodings) with zero-copy `SelectionVector`s and `StringHeap` arena allocation.

### Key Execution Mechanisms
- **Vectorized Expressions & Kernels**: `ExpressionExecutor` compiles `PhysicalExpr` into flat evaluation states with SIMD-friendly typed kernels (`numeric_ops`, `vector_cast`, `RE2` regex, binary `JSONB`, `ARRAY`/`STRUCT` nested operations) and zero-allocation `FilterChunkComposite`.
- **SIMD `SwissTable` HashJoin (`hash_join_*.cpp`)**: 16-way SIMD control-byte probing, compact `RowLayout` / `TupleDataCollection` tuple storage, streaming outer-join support, and transparent Grace-style hash partitioning spill via `SpillEngine` when `OperatorMemoryPool` hits `work_mem`.
- **Radix HashAgg & External Merge Sort (`hash_agg_*.cpp`, `sort.cpp`)**: Partitioned radix finalize for parallel aggregation, arena-backed fixed/compact sort keys with radix sort fast-path, and k-way external merge sort over `SortedSpillFile`.
- **Paged & Spillable Window Engine (`window.cpp`, `window_frame.cpp`)**: Supports all PostgreSQL frame modes (`ROWS`, `RANGE`, `GROUPS`), frame exclusions, and an O(log N) `WindowPageSegmentTree` backed by `SpillEngine` pin/unpin blocks.
- **Morsel-Driven Parallel Execution (`dag_scheduler.cpp`, `parallel_gather.cpp`, `range_split_utils.cpp`)**:
  - Splits table scans across `DynamicRangeQueue` morsels using byte-weighted `CollectTableSplitKeys` (including single-SST Mode A splitting) for RowStore and RowGroup morsels for Columnar scans.
  - Parallel tasks submit directly to `CooperativeScheduler` at the query's current `WorkloadTier` (capped by `max_parallel_workers_per_gather` and `olap_max_cores`).
- **Adaptive Query Execution (AQE)**:
  - `empty-build-skip`: Skips probe pipeline execution completely when a HashJoin build side produces 0 rows (for `INNER`/`SEMI`/`RIGHT` semantics).
  - `AdaptiveInljProbeOp`: Dynamically switches between BKA-INLJ and HashJoin probe strategy when runtime cardinality diverges from estimates.
  - `dop-adjusted`: Dynamically adjusts pipeline degree of parallelism based on actual build/input row counts.
- **Cooperative Cancellation**: Every tight loop (`PipelineDriver`, `TxnIterator`, `ColumnarScanSession`, `FkEnforcer`, `WindowPageSegmentTree::Build`, `Sort`, `HashJoin`, `HashAgg`) checks `CheckCancelled()` to enforce `statement_timeout` (`57014`) and `pg_cancel_backend` / `CancelRequest` (`57P01`).
