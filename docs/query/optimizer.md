# RockSQL Query Optimizer

RockSQL compiles SQL statements through a strictly layered, cost-based compilation pipeline that separates semantic analysis, logical normalization, hypergraph join enumeration, property-enforced physical lowering, and session-level plan caching. The same optimizer serves single-row OLTP lookups (via a zero-pipeline `PointPlanner` fast path and Parameter-Sensitive Plan Cache) and complex analytical star/snowflake queries over both primary RocksDB row stores (`ROW_ROCKSDB`) and native PAX columnar replicas (`COLUMNAR_PAX`).

See also: [System Architecture](../architecture/overview.md), [Execution Engine](./execution-engine.md), [Native PAX Columnar Replicas](../indexes/columnar-pax.md), [Transactional Catalog](../storage/catalog.md), [Server Lifecycle](../server/server-lifecycle.md).

---

## End-to-End Compilation Pipeline

```
  SQL text ──▶ Parser (libpg-query) ──▶ ast::Statement
                                              │
                                              ▼
               ┌────────────────────────────────────────────────────────┐
               │  Binder (src/binder/binder.cpp)                        │
               │  • CatalogView lookup, * expansion, PG type coercion   │
               │  • $1..$n inference, ParsedExprCache (DEFAULT / CHECK) │
               └──────────────────────────┬─────────────────────────────┘
                                          │ BoundStatement
                    ┌─────────────────────┴──────────────────────┐
                    │ Eligible single-table PK / unique-index    │ General SQL
                    │ SELECT or Point DML (INSERT/UPDATE/DELETE) │
                    ▼                                            ▼
     ┌────────────────────────────┐         ┌────────────────────────────────────────┐
     │ PointPlanner               │         │ LogicalPlanner (src/optimizer/)          │
     │ • PointPlan (zero-pipeline │         │ • BoundStatement -> LogicalPlanNode    │
     │   SELECT fast path)        │         └───────────────────┬────────────────────┘
     │ • Minimal PhysicalPlanNode │                             ▼
     │   tree for Point DML       │         ┌────────────────────────────────────────┐
     └──────────────┬─────────────┘         │ 4-Stage Logical Optimizer              │
                    │                       │ (src/optimizer/optimizer.cpp)          │
                    │                       │  Stage 1: Fold + Decorrelate           │
                    │                       │  Stage 2: Bounded Fixed-Point RBO Loop │
                    │                       │  Stage 2.5: CTE Cost + Eager Agg       │
                    │                       │  Stage 3: IN-List + DPhyp Join Order   │
                    │                       │  Stage 4: Column Pruning               │
                    │                       └───────────────────┬────────────────────┘
                    │                                           ▼
                    │                       ┌────────────────────────────────────────┐
                    │                       │ PhysicalOptimizer                      │
                    │                       │ (src/optimizer/physical/physical_optimizer.cpp) │
                    │                       │ • Order/Grouping/Parallelism enforcers │
                    │                       │ • RowStore vs COLUMNAR_PAX competition │
                    │                       │ • Index / MultiIndex / 5-Way Join CBO  │
                    │                       │ • RuntimeFilter Pushdown               │
                    │                       └───────────────────┬────────────────────┘
                    │                                           │
                    ▼                                           ▼
     PointExecutor / DML Operators              Binder-Free PhysicalPlanNode Tree
```

All optimizer intermediate representations respect the compile-firewall invariants in [System Architecture](../architecture/overview.md): `LogicalPlanner` and `PhysicalOptimizer` live together in `src/optimizer/` (`rocksql_frontend`, zero `execution/` dependencies) and emit a strictly binder-free `PhysicalPlanNode` / `PhysicalExpr` tree (`src/plan/` in `rocksql_core`).

---

## Semantic Binding, `ParsedExprCache`, and `LogicalPlanner`

### `Binder` (`src/binder/binder.hpp`, `src/binder/binder.cpp`)

`Binder::Bind` (Simple Query) and `Binder::BindWithParams` (Extended Query) translate an unbound `ast::Statement` against a snapshot-isolated `CatalogView` into a strongly typed `BoundStatement`:

- **Name and scope resolution**: Resolves schemas via `search_path`, expands views transitively, resolves `SELECT *` / `table.*` (excluding hidden `_rowid`), enforces alias uniqueness (`42712`), and validates `GROUP BY` / aggregate placement (`42803`).
- **Positional parameter unification**: `BindWithParams` resolves `$1..$n` from caller OID hints (`SQL_NULL` represents unspecified OID `0`) combined with contextual SQL inference and `CommonSuperType` unification, rejecting unresolved slots or numbering gaps with `42P18` (`INDETERMINATE_DATATYPE`).
- **Constraint and cascade pre-binding**: Dedicated entry points bind column `DEFAULT` expressions (`BindColumnDefaultExpr`), static sequence references (`ExtractDefaultSequenceRefs`), table `CHECK` expressions (`BindTableCheckExpr`), `ALTER COLUMN TYPE ... USING` expressions (`BindAlterColumnUsingExpr`), and transitive referencing-FK cascade graphs (`BindFkCascadeExprs`).
- **Storage option validation**: `BindTableStorageOptions` validates `columnar_mode` (`'none'|'replica'|'tiered'|'append_only'`), `columnar_compression`, `columnar_row_group_rows` (`[1024, 1048576]`), `columnar_order_by`, `columnar_hot_replica`, `columnar_tier_after`, `partition_interval`, `retention`, `toast_threshold`, and `toast_compression`, rejecting unknown or duplicate keys with `22023`.
- **Shared flattening & key extraction helpers**: `src/binder/bound_expr_utils.{hpp,cpp}` centralizes `CollectAndConjuncts`, `CollectOrDisjuncts`, and `CollectOrDisjunctsBounded` across `binder/` and `optimizer/`; `src/optimizer/physical/index_selection_internal.hpp` shares `TryExtractKeyPredicate` across `index_selection.cpp` and `inlj_selection.cpp`.

### `ParsedExprCache` (`src/binder/parsed_expr_cache.hpp`, `src/binder/parsed_expr_cache.cpp`)

Persisted catalog metadata stores `DEFAULT` and `CHECK` expressions as canonical SQL strings so `src/catalog/` (`rocksql_storage`) stays free of parser and binder dependencies. To avoid repeated `libpg-query` `Parser::ParseExpr` calls on hot DML binds, `ParsedExprCache::Instance()` maintains a process-wide, thread-safe map from `expr_sql` to `std::shared_ptr<const ast::Expr>`:

- Uses transparent `std::string_view` hashing/equality over `ankerl::unordered_dense::map` for zero-allocation cache hits.
- Hard-capped at `kMaxEntries = 4096` entries to bound resident memory.
- Internal mutex `mu_` is never held across `Parser::ParseExpr()` invocations.

### `LogicalPlanner` (`src/optimizer/logical_planner.hpp`, `src/optimizer/logical_planner.cpp`)

`LogicalPlanner::CreateLogicalPlan` lowers validated `SELECT`, `INSERT`, `UPDATE`, and `DELETE` `BoundStatement`s into a pure logical algebra (`LogicalPlanNode` with stable position-independent `ColumnBinding{table_index, col_index}` identifiers). Complex constructs—including `WITH [RECURSIVE]` (`LogicalCteAnchor`, `LogicalRecursiveUnion`, `LogicalCteScan`), `LATERAL` (`LogicalDependentJoin`), window functions (`LogicalWindow`), `GROUPING SETS`/`ROLLUP`/`CUBE`, and `FOR UPDATE`/`FOR SHARE` (`LogicalLockRows`)—are lowered cleanly before any optimization pass inspects the tree.

---

## Statistics & Cardinality Estimation Subsystem

Optimizer accuracy depends on four tightly integrated components: immutable persisted statistics (`StatsManager`), online post-commit mutation overlays (`TableCommitStatsDelta`), short-snapshot range-sampled statistics collection (`StatsAnalyzer`), and unified selectivity estimation (`SelectivityEstimator`).

### `StatsManager`: Immutable Snapshots & 64-Shard Mutation Tracking (`src/catalog/stats_manager.{hpp,cpp}`)

`StatsManager` owns all table- and column-level optimizer statistics:

- **Persisted statistics (`cf_sys["stats:<tid>"]`)**: Binary Protobuf-serialized `TableStats` containing `row_count`, per-column `ColumnStats` (`col_id`, `null_frac`, `ndv`, `min_val`, `max_val`, up to `kMaxMcvEntries = 100` MCVs, up to `kMaxHistogramBuckets = 100` equi-depth histogram buckets, `avg_width`), and multi-column `ExtendedStatData` (`ndistinct`, `dependencies`, `mcv`).
- **Zero-copy runtime lookup (`TableStats::BuildEncodedCaches`)**: On deserialization or `ANALYZE` publication, each immutable `std::shared_ptr<const TableStats>` precomputes:
  - `col_id_to_idx` (`ankerl::unordered_dense::map<uint32_t, size_t>`) for $O(1)$ `FindColumnStats(col_id)` lookups.
  - Pre-encoded canonical `KeyCodec::EncodeValueAsc` byte vectors (`encoded_mcv_keys`, `encoded_histogram_bounds`, `encoded_min_key`, `encoded_max_key`) so selectivity evaluation and PSP classification binary-search directly on MemComparable bytes with zero per-query encoding allocations.
- **64-shard mutation counters (`AtomicTableMutationSlot`)**: `mutation_shards_[64]` (`alignas(64)` per shard, indexed by `table_id & 63`) tracks per-table `total_modifications`, `analyzed_at_modifications`, `live_row_delta`, and `dirty_for_persist` atomically, plus `overlay_mu`-protected `live_min_pk_suffix`, `live_max_pk_suffix`, and `pending_analyze_deltas` (capped at `kMaxPendingAnalyzeDeltas = 4096` with overflow aggregation).
- **Lock hierarchy**: Strict total order `persist_mu_ > mu_ / mutation_shards_[i].mu > slot->overlay_mu`. Shard locks are always released before acquiring `slot->overlay_mu`, and neither `mu_` nor shard locks are ever held across RocksDB I/O.
- **Non-sync mutation persistence (`cf_sys["stats_mut:<tid>"]`)**: `FlushDirtyMutationCounters()` periodically batches dirty slots into fixed 24-byte little-endian records `{total_modifications, analyzed_at_modifications, live_row_delta}` in one `StorageWriteBatch` with `sync_wal = false` so `AUTO-ANALYZE` state and online row deltas survive clean restarts without adding OLTP fsync overhead.

### Online `TableCommitStatsDelta` & `AnalyzeStatsScope` Linearization

Every committing transaction in `TxnManager` produces a lightweight `TableCommitStatsDelta` (`src/common/base/table_stats_delta.hpp`) per mutated table—coalesced across group-commit batches via `MergeFrom()`—carrying `commit_ts`, `total_modifications`, signed `net_row_delta`, and ascending primary-key suffix watermarks (`min_pk_prefix`, `max_pk_prefix`).

To prevent lost updates or double-counting when DML commits concurrently with `ANALYZE`:

1. `AnalyzeStatsScope` (RAII) calls `StatsManager::BeginAnalyze(table_id)` **strictly before** `TxnManager::Begin()` opens the `REPEATABLE READ` snapshot.
2. While `active_analyzes > 0`, `RecordCommittedTableMutations()` buffers post-commit deltas into `slot->pending_analyze_deltas`.
3. When `UpdateTableStats(..., analyzed_read_ts)` publishes the new `TableStats`, it replays only buffered commits with `commit_ts > analyzed_read_ts` to initialize `live_row_delta` and `live_min/max_pk_suffix` cleanly, then calls `scope.Disarm()`. Any error or cancellation automatically calls `AbortAnalyze()` without corrupting live deltas.
4. Readers obtain a zero-copy `LiveTableStatsView` (`EffectiveRowCount() = clamp(base->row_count + live_row_delta, 0, UINT64_MAX)`).

### `StatsAnalyzer`: Two-Phase Collection & 16-Bucket SST Range Sampling (`src/execution/stats/stats_analyzer.{hpp,cpp}`)

Both manual `ANALYZE` and background `AUTO-ANALYZE` share `RunTableAnalyzePass()`, which splits collection into two decoupled phases so MVCC snapshots are never pinned during CPU-heavy histogram construction or synchronous WAL persistence:

- **Phase 1 — `ScanAndSampleTable`**:
  - Runs under a short `READ_ONLY` `REPEATABLE_READ` snapshot, checking cancellation and `QueryExecutionBudget::OnBatchCheckpoint()` every `kAnalyzeCancelCheckStride = 1024` rows so background `L2_OLAP` analysis yields cooperatively to `L0_OLTP` queries.
  - **Adaptive range sampling**: Calls `StorageAccess::PlanTableSampleRanges(read_sid, kAnalyzeSampleBuckets = 16, sampling_threshold_bytes)`. Tables below the byte threshold perform an exact full scan (`scale_factor = 1.0`). Larger tables sample `16` disjoint byte-weighted SST midpoint ranges; each bucket scans at least `max(64, kAnalyzeSampleRows / K)` rows and continues until crossing `kMinBucketScanRawBytes = 64 KiB` (or `4x` hard cap) so range-size estimates span multiple 16 KiB SST blocks.
  - **Bounded-memory reservoirs**: Accumulates `null_count`, `non_null_count`, `total_width_bytes`, exact `min_key`/`max_key`, a capped `XXH3_64bits` distinct map (`kMaxExactNdvSamples = 65536`, tracking `1` = singleton vs `2` = repeated), per-column deterministic Vitter Algorithm R reservoirs (`kAnalyzeSampleRows = 30000`, skipping varlens `> kMaxStatStringBytes = 1024` and `ARRAY`/`STRUCT`), and an aligned `RowReservoirEntry` reservoir when `table.extended_stats` is non-empty. All buffers reserve through `OperatorMemoryPool` with adaptive reservoir capping under memory pressure.
  - Returns a self-contained `TableAnalyzeSample` holding zero `Transaction` or RocksDB references; the caller immediately commits and destroys the snapshot.
- **Phase 2 — `BuildTableStatsFromSample`**:
  - **Haas-Stokes NDV estimator**: Computes $\hat{D} = \text{clamp}\!\left(\text{round}\!\left(\frac{n \cdot d}{n - f_1 + f_1 (n / N)}\right),\, d,\, N\right)$ from sample size $n$, sample distinct count $d$, singleton count $f_1$, and estimated non-NULL population $N$.
  - **MCV & equi-depth histograms**: Values qualify as MCVs when occurring at least twice and exceeding `1.25x` (`kMcvSkewMultiplier`) the average per-distinct-value sample frequency (or all values when `estimated_ndv <= 100` and all fit). Remaining non-MCV values populate up to `100` equi-depth histogram buckets in canonical `KeyCodec::EncodeValueAsc` order.
  - **Multi-column extended statistics (`CREATE STATISTICS`)**: Over the aligned row reservoir (`2..8` columns, `kMaxExtendedStatColumns = 8`), builds:
    - `ndistinct`: subset NDV estimates across column combinations (`|S| >= 2`).
    - `dependencies`: functional dependency strengths $A \Rightarrow B$ (up to `kMaxDependencyDeterminantCols = 4` determinant columns, `kMaxDependencyEntries = 256`, `kMinDependencyDegree = 0.01`).
    - `mcv`: up to `kMaxMultiColMcvEntries = 100` multi-column MCV tuples with observed `freq` and independence `base_freq`.

### Background `AUTO-ANALYZE`

`StatsManager::GetTablesDueForAutoAnalyze(threshold, scale_factor, is_eligible_table)` evaluates eligibility across all 64 mutation shards without nesting shard locks with `mu_`. A table is due when:

```
pending_modifications >= threshold + floor(scale_factor * baseline_row_count)
```

Background `AUTO-ANALYZE` calls `UpdateTableStats(..., force_bump_version = false)`. It bumps `stats_versions_[tid]` (triggering prepared-plan invalidation) **only** when `TableStatsChangedMaterially()` detects a real distribution shift: `row_count` crossed `0` or shifted by `>= 20%`, column/extended-stat count changed, any column `ndv` shifted by `>= 2x`, or `null_frac` / top-1 MCV frequency shifted by `>= 0.05`. Manual `ANALYZE` passes `force_bump_version = true` to refresh cached plans unconditionally.

### Selectivity Estimation (`src/optimizer/cbo/selectivity_{scalar,extended,join_index}.cpp`)

A single templated selectivity engine serves both logical (`LogicalColumnStatMap` keyed by `ColumnBinding`) and physical (`std::vector<ColumnStatSource>` slot-indexed) plans:

- **Cross-type safe coercion**: `CoerceConstantToColumnTypeForStats` safely rescales `NUMERIC` via `__int128`, snaps fractional `FLOAT8`/`NUMERIC` bounds against `INT4`/`INT8` columns (`col < 3.5` → `col <= 3`), and resolves out-of-domain comparisons (`ALWAYS_FALSE` / `ALWAYS_TRUE_NON_NULL`).
- **MCV + monotonic Equi-Depth Histogram CDF**: `HistCdf` guarantees strict monotonicity across duplicate-bound plateaus, using linear numeric interpolation for numeric/temporal types and common-prefix 8-byte big-endian interpolation for `TEXT`/`BYTEA`/`UUID`.
- **Out-of-bounds histogram tail adjustment**: `EstimateColumnRangeSelectivity` overlays `LiveColumnRangeContext` onto persisted histograms:
  - Leading primary-key columns with live post-`ANALYZE` PK watermarks (`live_min_pk_key` / `live_max_pk_key`) extending beyond `[bounds.front(), bounds.back()]` interpolate the out-of-bounds tail weighted by $\max(\text{delta\_frac}, 1 / \max(2, \text{eff\_rows}))$.
  - Non-PK columns on growing tables (`live_row_delta > 0`) allocate heuristic tail mass from `delta_frac`; unchanged tables retain a tiny non-zero floor (`min(0.001, 1 / max(100, base_rows))`) for out-of-bounds ranges while statically contradictory intervals (`x < 5 AND x > 10`) prune cleanly to `0.0`.
- **Multi-column conjunctive selectivity**: Same-column bounds merge into tight `[low, high]` intervals first; multi-column conjuncts on the same `scan_instance_id` apply a three-stage hierarchy: **Multi-column MCV** (`mcv_clauselist_selectivity`) → **Functional Dependencies** → **Exponential Backoff** ($s_1 \cdot s_2^{1/2} \cdot s_3^{1/4} \cdots$). `GROUP BY` and `DISTINCT` cardinality uses greedy `ndistinct` subset covering with Cardenas/Yao occupancy scaling.
- **Equi-join & FK/PK cardinality (`EstimateEquiJoinPairsSelectivity`)**:
  1. Checks `pinned_constant` pairs first so EC-pushed constants (`o.a = 1 AND p.a = 1`) yield `1.0` (or `0.0` on contradiction) instead of double-dividing by `NDV`.
  2. Matches MVCC-visible single or composite Foreign-Key → Primary-Key/Unique relationships (`created_commit_ts <= snapshot_read_ts`, lossless join casts only via `UnwrapLosslessJoinColRef`) to apply exact referential-integrity selectivity $1 / N_{\text{parent}}$ rather than multiplying independent per-column NDV fractions.
  3. Falls back to PostgreSQL `eqjoinsel` MCV overlap + cross-MCV + residual non-MCV matching (`matched_mcv + cross_lr + cross_rl + non_mcv_term`), and uniform `((1 - null_L)(1 - null_R)) / max(ndv_L, ndv_R)` when MCVs are absent.

---

## 4-Stage Logical Optimizer (`src/optimizer/optimizer.cpp`)

`Optimizer::Optimize(plan, ctx)` transforms a raw `LogicalPlanNode` tree into an optimized pure-logical tree ready for physical lowering. Every stage uses a shared dirty-flag structural feature summary (`CollectPlanFeatures`)—a single zero-allocation tree walk recording flags (`has_subquery_expr`, `has_dependent_join`, `has_join`, `has_outer_join`, `has_filter`, `has_non_get_filter`, `has_in_or_neq`, `has_window`, `has_aggregate`, `has_distinct`, `has_cte`) that is recomputed **only** when a preceding pass mutates the tree. Clean single-table OLTP plans run with a single feature walk.

| Stage | Pass | Source File | Gate / Trigger | Key Responsibilities |
| :--- | :--- | :--- | :--- | :--- |
| **1a** | Constant Folding | `src/optimizer/rewrites/constant_folding.cpp` | Always | Bottom-up constant eval, 3VL boolean simplification, `WHERE FALSE` pruning |
| **1b** | Subquery Decorrelation | `src/optimizer/rewrites/subquery_extract.cpp` / `src/optimizer/rewrites/dependent_join_unnest.cpp` / `src/optimizer/rewrites/dependent_join_pushdown.cpp` | `has_subquery_expr \|\| has_dependent_join` | Neumann-Kemper general unnesting for `EXISTS`, `IN`, scalar subqueries, and `LATERAL` joins |
| **2.1** | Outer Join Simplification | `src/optimizer/rewrites/outer_join_simplify.cpp` | `has_outer_join` | Null-rejecting `LEFT`/`RIGHT`/`FULL` → `INNER`/`LEFT` conversion |
| **2.1a** | `time_bucket` Range Pushdown | `src/optimizer/rewrites/time_bucket_pushdown.{hpp,cpp}` | `has_filter` | `DeriveTimeBucketRangeConjuncts` derives fault-free `col <op> bound` conjuncts (DST ±26h padding) strictly before `PushDownPredicatesInPlan` & `PrunePartitionsInPlan` |
| **2.2** | Predicate Pushdown | `src/optimizer/rewrites/predicate_pushdown.cpp` | `has_join \|\| (has_filter && has_non_get_filter)` | Push filters across joins, projections, subqueries, and CTE consumers (respects `LogicalGapfillNode` key-only pushdown barrier) |
| **2.3** | Equivalence Classes | `src/optimizer/analysis/equivalence_class.cpp` | `has_join \|\| has_filter` | Transitive closure (`a = b AND b = c`), `ValueDomain` bound propagation & contradiction folding |
| **2.4** | Constraint Rewrites | `src/optimizer/rewrites/constraint_rewrites{,_joins,_check}.cpp` | `enable_constraint_rewrites && (filter\|join\|distinct\|agg)` | Redundant outer/FK-inner join elimination, `DISTINCT` elimination, `GROUP BY` FD pruning (`any_value`), 3VL `CHECK` pruning |
| **2.5** | Partitioned Top-N | `src/optimizer/rewrites/partitioned_topn.cpp` | `enable_partitioned_topn && has_window && has_filter` | Rewrites `ROW_NUMBER`/`RANK`/`DENSE_RANK` + `rn <= K` filter into `LogicalPartitionedTopN` |
| **2.6** | Constant Folding | `src/optimizer/rewrites/constant_folding.cpp` | `iter_changed \|\| force_fold` | Collapses newly exposed constants/contradictions, incl. CAGG empty-branch folding (`Projection`/`GroupedAgg`/`UnionAll`) |
| **2.7** | Partition Pruning | `src/optimizer/rewrites/partition_pruning.cpp` | Partitioned tables | Static/dynamic `RANGE`/`LIST`/`HASH` pruning producing `LogicalPartitionAppend` / `PhysicalPartitionAppendNode` |
| **2.5a** | CTE Cost Optimizer | `src/optimizer/rewrites/cte_cost_optimizer.cpp` | `has_cte` | Symmetric post-lowering cost comparison of CTE materialization vs consumer inlining |
| **2.5b** | Eager Aggregation | `src/optimizer/rewrites/eager_aggregation.cpp` | `has_aggregate && has_join` | Pushes algebraic partial aggregation below `INNER`/`LEFT` joins onto high-fan-in inputs |
| **3.1** | Large `IN` Rewrite | `src/optimizer/rewrites/in_list_rewrite.cpp` | `has_in_or_neq` | Rewrites non-index-absorbable `IN`/`NOT IN` (`>= 64` constants) to `HashJoin(SEMI/ANTI, Values)` |
| **3.2** | Pre-DP Column Pruning | `src/optimizer/rewrites/column_pruning.cpp` | Always | Prunes unused columns & side-effect-free intermediate projection expressions before DPhyp so `COLUMNAR_PAX` leaves price exact projected widths |
| **3.3** | DPhyp Join Reordering | `src/optimizer/cbo/join_order_pricing.cpp` / `src/optimizer/cbo/join_order_dphyp.cpp` | `has_join` | Hypergraph CD-C + Pareto DPhyp join enumeration (with GOO + Linearized DP fallback) |
| **4** | Final Column Pruning | `src/optimizer/rewrites/column_pruning.cpp` | Always | Idempotent top-down dead-column & pure intermediate-projection expression elimination across the final logical plan (via `ComputeExprProperties`, preserving volatile/fault-prone/subquery/window/aggregate expressions and `LogicalSubquery` contracts) |

### Stage 2 Fixed-Point Loop & `ValueDomain`

Stage 2 iterates `RunStage2RewriteIteration()` up to `clamp(max_rewrite_iterations, 1, 16)` rounds (default `4`), stopping immediately when every gated pass reports `changed == false`.

`ValueDomain` (`src/optimizer/analysis/value_domain.{hpp,cpp}`) is the shared constant-interval and contradiction solver powering both `equivalence_class.cpp` and `constraint_rewrites_check.cpp`. Using direct `CompareNonNullPgValues` (zero `KeyCodec` allocations), it tracks:
- Lower/upper `ScalarBound`s with optional singleton pinning (`a >= 5 AND a <= 5` → `a = 5`),
- Exact equality pin (`eq_const_`), exclusion list (`<>`), and finite `IN`-set intersection (`IntersectInSet`),
- 3VL nullability (`is_known_null_`, `is_known_not_null_`),
- Domain queries `IsContradicted()`, `ImpliesComparison()`, and `RefutesComparison()` for sound 3VL `CHECK`-constraint pruning and transitive bound closure.

### Stage 2.5 Cost-Based Structural Rewrites

- **`cte_cost_optimizer`**: For non-recursive `LogicalCteAnchor`s without `AS MATERIALIZED`, clones the producer with fresh bindings (`CloneLogicalPlanWithFreshBindings`), runs Stage 2 normalization on the inlined consumers, and compares full `PhysicalOptimizer` costs; commits inlining iff `cost_inline < cost_mat * 0.95`.
- **`eager_aggregation`**: Rewrites `LogicalAggregate -> [Projection] -> LogicalJoin` into `FinalAgg -> Join(PartialAgg(F), D)` for decomposable aggregates (`SUM`, `COUNT`, `MIN`, `MAX`, `BOOL_AND`, `BOOL_OR`, `AVG` on `INT4`/`INT8`/`FLOAT8`, and pure `GROUP BY` deduplication) when `partial_rows <= 0.5 * F_rows` and `rewritten_cost < 0.95 * original_cost`. Running before Stage 3 allows DPhyp to order joins using the reduced `PartialAgg(F)` cardinality.

### Stage 3 DPhyp Hypergraph Join Ordering (`src/optimizer/cbo/join_hypergraph.{hpp,cpp}`, `src/optimizer/cbo/join_order_pricing.cpp` / `src/optimizer/cbo/join_order_dphyp.cpp`)

Join reordering operates over maximal contiguous subtrees of `{INNER, CROSS, LEFT, RIGHT, FULL, SEMI, ANTI}` joins (`RIGHT` is normalized to flipped `LEFT` with `originally_right_join` tracked for lossless reconstruction):

1. **Moerkotte–Neumann CD-C Hypergraph (`JoinHypergraph::Build`)**: Computes Syntactic Eligibility Sets (`ses`), Total Eligibility Sets (`tes`), disjoint hyperedge endpoints, and `ConflictRule`s (`from -> to`) using algebraic associativity/asscom rules and 3VL null-rejection (`RejectsNulls`). Transitive `InnerEcGroup` cliques are strictly confined to pure, conflict-free `INNER` sub-regions. Subtrees with `> 64` leaves (`kMaxHypergraphNodes = 64`) or non-hypergraph barriers are optimized recursively into opaque leaves.
2. **Connected Components**: Partitions leaves across all hyperedges (including `CROSS` and degenerate edges) and joins truly disconnected components smallest-first via `CROSS JOIN`.
3. **Interesting Order Catalog (`kMaxInterestingOrders = 16`)**: Captures top-down parent `required_order` (from `Sort`, `Aggregate`, `Distinct`, `Window`) plus composite and leading equi-join key orders. Each DP plan tracks a `uint32_t satisfied_order_mask` so a 1-column order never prunes a 2-column composite order.
4. **Dual-Path Leaf Seeding (`SeedLeaves`)**: For tables with a `READY` columnar replica and `enable_columnar_scan = true`, seeds **both** `ROW_ROCKSDB` (carrying PK `ASC NULLS LAST` order) and `COLUMNAR_PAX` (empty order, projected column width cost) into `dp[SingleBit(i)]` alongside filter-selective and order-providing `FORWARD`/`BACKWARD` `IndexScan` candidates. This enables DPhyp to choose columnar scans for unordered `HashJoin`s while keeping PK-ordered `ROW_ROCKSDB` scans for `MergeJoin` / sort elimination.
5. **Pareto DP & Fallback**: For `n <= kMaxDphypNodes (20)` and within the `max_dphyp_csg_cmp_pairs = 10000` enumeration budget, enumerates connected subgraph-complement pairs (`EmitCsgCmp`), competing `HashJoin`, `MergeJoin`, `INLJ`, and `NestedLoopJoin`. Each subset `dp[mask]` retains a Pareto frontier of at most `kMaxParetoPlansPerSubset = 6` plans: the globally cheapest plan at index `0` plus up to 5 non-dominated ordered plans pruned against `CostModel::EstimateSortCost`. Dense cliques exceeding `n > 20` or the pair budget fall back cleanly to **GOO (Greedy Operator Ordering) + Linearized DP ($O(n^3)$)** reusing the identical CD-C validator and Pareto frontier.
6. **Pure Logical Output**: Emits strictly logical `LogicalGet` / `LogicalFilter` / `LogicalJoin` trees with no physical annotations; all final physical algorithm choices belong to `PhysicalOptimizer`.

### Stage 3.2 & Stage 4: Side-Effect-Safe Column Pruning (`src/optimizer/rewrites/column_pruning.cpp`)

Column pruning executes twice in the logical pipeline: once in **Stage 3.2 (Pre-DP)** so `COLUMNAR_PAX` leaf candidates in DPhyp price exact projected column widths rather than full-table schemas, and again as an idempotent **Stage 4 (Final)** pass over the chosen join tree.

For any non-root (`!preserve_all`) `LogicalProjection` node whose `expressions`, `bindings`, and `schema` vectors are aligned, pruning evaluates each output column `i` independently rather than requiring every expression to be a plain `COLUMN_REF`:

- **Retention Rule**: Output column `i` is kept iff `needed_bindings.contains(proj.bindings[i])` **or** `!IsSafeToPruneUnusedExpr(proj.expressions[i].get())`.
- **`IsSafeToPruneUnusedExpr(const BoundExpr* expr)`**: Returns `false` if `expr == nullptr` or if `optimizer_detail::ComputeExprProperties(expr)` (`src/optimizer/analysis/expr_properties.hpp`) intersects the unsafe-drop bitmask:
  ```cpp
  kExprPropVolatile | kExprPropSubquery | kExprPropWindow |
  kExprPropAggregate | kExprPropMayFaultCore
  ```
  Unused pure expressions — including `COLUMN_REF`, `CONSTANT` (such as decorrelation's `true AS __present`), `PARAM`, and non-faulting boolean/comparison operators — are dropped, while unused volatile calls (`random()`, `nextval()`), subqueries, window/aggregate functions, and fault-capable expressions (`1 / 0`, fallible `CAST`) are strictly preserved.
- **Zero-Column Projections & `LogicalSubquery` Contract**: When all outputs of a non-root `LogicalProjection` are unused and drop-safe (e.g., `SELECT COUNT(*)` above an intermediate projection), the node compacts cleanly to `0` columns — matching `PhysicalProjectionNode`'s 0-column contract — and recurses into its child with only bindings referenced by the surviving expressions. `LogicalPlanKind::SUBQUERY` retains its separate PostgreSQL-style derived-table/view pruning contract unchanged, and root `SELECT` / DML outputs run with `preserve_all = true`.

---

## Property-Enforced `PhysicalOptimizer` (`src/optimizer/physical/physical_optimizer.{hpp,cpp}`)

`PhysicalOptimizer::Optimize` lowers a logical plan top-down into a binder-free `PhysicalPlanNode` tree while enforcing physical properties and competing all legal access paths and join/aggregation algorithms under a unified cost model.

### Physical Properties & Order Enforcement (`src/optimizer/analysis/physical_properties.{hpp,cpp}`)

`OrderSpec` represents a required or provided ordering in logical `ColumnBinding` space:
- **`strict_prefix_count`**: Leading keys `[0, strict_prefix_count)` require exact key sequence, direction (`ASC`/`DESC`), and NULL placement (`NULLS FIRST`/`NULLS LAST`, relaxed on provably non-NULL bindings). Trailing keys `[strict_prefix_count, size)` represent grouping requirements (pushed by `StreamAgg`, `SortedDistinct`, and `Window` `PARTITION BY`) satisfied by **any** permutation, direction, or NULL placement on the immediately following provided keys.
- **`PhysicalProperties`**: Tracks bottom-up `order`, `eq_classes`, `constant_bindings`, and `non_null_bindings`. `OrderSatisfies(provided, required)` skips constant columns, honors same-type equivalence classes, and ignores duplicate/EC-equivalent keys.
- **`DeriveSeqScanProperties` storage-format contract**:
  - `StorageFormat::ROW_ROCKSDB` on tables with an explicit user primary key (`!has_hidden_rowid`) emits `pk_col_indices` in `ASC NULLS LAST` order (maximal projected prefix) plus `NOT NULL` bindings.
  - `StorageFormat::COLUMNAR_PAX` emits `non_null_bindings` **only** and an empty `order`, because PAX RowGroups are flush-ordered rather than PK-sorted.
- **`LowerContext::force_row_store`**: Set to `true` when lowering children of `LogicalLockRows` (`SELECT ... FOR UPDATE/SHARE`), `LogicalUpdate`, and `LogicalDelete` so row-locking and mutating scans always read authoritative RocksDB row-store keys rather than asynchronous columnar replicas.

### Unified Leaf Access-Path Competition (`LowerGetLeaf`)

For each `LogicalGet` (with optional fused `LogicalFilter`), `LowerGetLeaf` competes up to four access paths under `(required_order, enclosing_limit_rows, zero_output_cols)` using `ComputeEffectiveOrderedCost()` (which adds `TopN` or full `Sort` cost to unordered candidates and prorates `LIMIT` early-stop cost on ordered candidates):

1. **Single-key PK point-get short-circuit**: Unconditional single-range PK equality lookups (`est_scan_rows <= 1.0`) bypass `SeqScan` construction directly.
2. **Candidate 1a vs 1b — `PhysicalSeqScanNode` (`ROW_ROCKSDB` vs `COLUMNAR_PAX`)**: When `HasReadyColumnarReplica() && enable_columnar_scan && !lctx.force_row_store`, both formats compete explicitly. For `COLUMNAR_PAX` over tables with `>= 2 * row_group_target_rows` and ZoneMap-eligible predicates, `estimated_zonemap_skip_ratio = clamp((1 - sel) * 0.35, 0, 0.85)` discounts columnar I/O cost. When `preserve_order = true` is set on `ROW_ROCKSDB`, parallel speedup is disabled to maintain PK stream order.
3. **Candidate 2a — Filter-driven `PhysicalIndexScanNode` (`src/optimizer/physical/index_selection.cpp`)**: Evaluates single-range, single-OR multi-range, and 2-OR cross-product specs across PK and MVCC-visible secondary indexes (`created_commit_ts <= snapshot_read_ts`), probing `FORWARD`/`BACKWARD` directions and single-column unique NULL-partition flags (`unique_nulls_first`) to satisfy `required_order`, and computing `spec.is_covering` (plus zero-column projection shrinking for `COUNT(*)`).
4. **Candidate 2b — `PhysicalMultiIndexScanNode`**: Evaluates `BITMAP_OR` and `BITMAP_AND` index merges (`enable_multi_index_scan`), exposing PK `ASC NULLS LAST` order via `DeriveMultiIndexScanProperties`.
5. **Candidate 3 — Order-driven `PhysicalIndexScanNode`**: When `!required_order.Empty()` and the current winner requires sorting, probes full PK and secondary index scans in `FORWARD`/`BACKWARD` direction to eliminate `Sort` or enable `LIMIT` early stop.

### 5-Way Join, Ordered Aggregation, & Presorted `PartitionedTopN`

- **5-Way Join Competition (`src/optimizer/physical/physical_join_lowering.cpp`)**:
  1. `PhysicalHashJoinNode` (width-aware build-side orientation including cost-driven `RIGHT_SEMI`/`RIGHT_ANTI` flips when building the left side avoids large-side spills, `work_mem` spill-cliff penalty, parallel DOP modeling).
  2. `PhysicalMergeJoinNode` (pushes required join-key orders to children; wraps unsorted children in `PhysicalSortNode` only if still cheaper; propagates merged order properties via `PropagateMergeJoinProperties`).
  3. `PhysicalIndexNestedLoopJoinNode` / **BKA-INLJ** (`src/optimizer/physical/inlj_selection.cpp`: correlated outer-to-inner PK or secondary-index probes for `INNER`/`LEFT`/`SEMI`/`ANTI`, preserving outer order via `PropagateInljProperties`, priced via the 3-regime LSM cost model below).
  4. `PhysicalRangeJoinNode` / `PhysicalAsOfJoinNode` (interval `p >= b_lo AND p <= b_hi` and single-inequality `p <op> b_lo` joins over ordered scalar types, avoiding $O(N \cdot M)$ NLJ).
  5. `PhysicalNestedLoopJoinNode` (universal fallback for non-equi/volatile/cross joins).
- **Ordered Aggregation & Distinct (`src/optimizer/physical/physical_ordered_agg.cpp`)**: Competes `PhysicalHashAggNode` against `PhysicalStreamAggNode` (`GroupByOrderSatisfied`, pushing `BuildGroupByRequiredOrder` top-down) and `PhysicalDistinctNode` against `PhysicalSortedDistinctNode` (`DistinctOrderSatisfied`), plus index min/max single-row rewrites.
- **Presorted `PartitionedTopN`**: `LogicalPartitionedTopN` competes its default hash-partitioned $O(N \log K)$ breaker (`input_presorted = false`) against a streaming $O(1)$-RAM presorted mode (`input_presorted = true`) by pushing `(partition_by, order_by)` down to the child.
- **Small-`LIMIT` batch cap**: `PropagateSmallLimitBatchCap` stamps `max_batch_rows = limit + offset` (for caps `<= 16`) onto unfiltered leaf scans below pass-through `{PROJECTION, LIMIT}` chains so small-`LIMIT` OLTP probes read compact batches.

#### 3-Regime LSM INLJ Cost Model & AQE-2 Parity (`src/optimizer/cbo/cost_model_logical.cpp`, `src/plan/plan_types.hpp`)

RocksDB LSM point lookups and range seeks exhibit fundamentally different I/O costs: full-key unique probes execute as sorted Batched Key Access (BKA) `MultiGet` batches accelerated by SST Bloom filters, whereas composite-PK prefix or range probes cannot use Bloom filters or `MultiGet` and instead allocate an unsorted per-outer-row `TxnIterator` seeking across overlapping LSM levels.

- **Exact BKA Point-Lookup Predicate (`CostModel::IsInljBkaPointLookup(table, spec)`)**: Provided for both `IndexScanSpec` and `PhysicalIndexScanSpec` via shared template `IsBkaPointLookupSpecT`, mirroring `PhysicalIndexScan::IsSinglePointLookupSpec()`. Returns `true` iff:
  1. `spec.ranges.size() == 1` and `spec.ranges[0].is_point_lookup == true`, **and**
  2. Full key arity is equality-matched:
     - Primary key (`!spec.index.has_value()`): `!table.pk_col_indices.empty() && eq_prefix_exprs.size() == table.pk_col_indices.size()`.
     - Secondary index (`spec.index.has_value()`): `spec.index->is_unique && !spec.index->key_columns.empty() && eq_prefix_exprs.size() == spec.index->key_columns.size()`.
- **3-Regime `CostModel::EstimateInljCost` Formulas** (with $S = \max(1, \text{inner\_range\_count})$, $R = \max(0, \text{per\_probe\_inner\_rows})$, $r_{\text{res}} = \text{has\_residual\_filter} ? \text{inlj\_residual\_row\_cost} : 0$, and $C_{\text{setup}} = \text{is\_bka\_point\_lookup} ? \text{inlj\_probe\_setup\_cost}\,(10.0) : \text{inlj\_range\_probe\_setup\_cost}\,(30.0)$):

| Regime | Condition | Physical LSM Behavior | Per-Probe Inner Row Cost (`inner_rows_cost`) |
| :--- | :--- | :--- | :--- |
| **1. Non-covering Secondary Index** | `!inner_no_extra_lookup` | Secondary seek + random PK lookup per matched row | $R \cdot (\text{random\_page\_cost} \cdot \text{WF}_{\text{table}} + r_{\text{res}})$ |
| **2. Full-Key BKA Point Lookup** | `inner_no_extra_lookup && is_bka_point_lookup` | Batched sorted `MultiGet` + SST Bloom filter | $R \cdot (\text{index\_covering\_row\_cost} \cdot \text{WF}_{\text{index}} + r_{\text{res}})$ |
| **3. Non-BKA Prefix / Range Seek** | `inner_no_extra_lookup && !is_bka_point_lookup` | Per-row `TxnIterator` seek; first row per seek pays random SST block decompression, contiguous rows scan sequentially | $R_1 \cdot (\text{random\_page\_cost} \cdot \text{WF}_{\text{index}} + r_{\text{res}}) + R_{\text{cont}} \cdot (\text{index\_covering\_row\_cost} \cdot \text{WF}_{\text{index}} + r_{\text{res}})$ where $R_1 = \min(R, S)$, $R_{\text{cont}} = \max(0, R - R_1)$ |

  Total join cost combines all terms as:

  $$C_{\text{INLJ}} = C_{\text{outer}} + N_{\text{outer}} \cdot \bigl(\text{inner\_rows\_cost} + C_{\text{setup}} \cdot S\bigr) + N_{\text{out}} \cdot \text{join\_output\_row\_cost}$$

  Both `BuildBestInljCandidate` (`src/optimizer/physical/inlj_selection.cpp`) and `PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN` (`src/optimizer/cbo/cost_model_physical.cpp`) compute `is_bka_point_lookup = CostModel::IsInljBkaPointLookup(*table, spec)` explicitly, keeping full-key OLTP/BKA point probes fast while preventing medium/large-outer composite-PK prefix joins from outbidding parallel `HashJoin + SeqScan + RuntimeFilter`.
- **Runtime AQE-2 Parity (`AdaptiveJoinCostSpec` in `src/plan/plan_types.hpp`)**: Physical lowering snapshots `CostParameters` (`default_table_rows`, `seq_page_cost`, `random_page_cost`, `index_covering_row_cost = 1.2`, `inlj_probe_setup_cost = 10.0`, `inlj_range_probe_setup_cost = 30.0`, `hash_build_row_cost = 1.5`, `hash_probe_row_cost = 1.0`, `spill_io_penalty = 3.0`) onto `PhysicalIndexNestedLoopJoinNode::adaptive_cost_spec` so `AdaptiveInljProbeOp` (`src/execution/operators/adaptive_join.cpp`) honors session cost parameters without depending on `src/optimizer/`. At runtime, `AdaptiveInljProbeOp` evaluates full key-column arity for `is_unique_point` (both PK and unique secondary indexes) and sets `no_extra_lookup = !inner_spec_.index.has_value() || inner_spec_.is_covering`, mirroring the exact 3-regime cost model when deciding mid-execution INLJ-to-HashJoin switches.

### Runtime Filter Pushdown (`src/optimizer/rewrites/runtime_filter_pushdown.cpp`)

After physical lowering, a dedicated pass traces non-null-safe equi-join probe keys from probe-filtering `PhysicalHashJoinNode`s (`INNER`, `SEMI`, Build-outer `LEFT`) strictly downward to Probe-side `PhysicalSeqScanNode`, `PhysicalIndexScanNode`, and `PhysicalMultiIndexScanNode` leaves. Traversal passes through `Filter`, `Projection`, `Sort`, `Distinct`, `SortedDistinct`, `HashAgg`, `StreamAgg`, `Window`, `PartitionedTopN`, `MergeJoin`, and transitive `INNER`/`SEMI` `HashJoin`s while strictly enforcing nullability safety, volatility/subquery side-effect barriers, and `MARK`/`SINGLE`/`FULL` join stops. Eligible leaves receive `RuntimeFilterProbeSpec` descriptors for Bloom + Min/Max pruning at execution time (see [Execution Engine](./execution-engine.md)).

### Cost Parameters & Planner Toggles (`src/optimizer/optimizer_context.hpp`)

| Cost Parameter / Toggle | Default | Role |
| :--- | :--- | :--- |
| `seq_page_cost` / `random_page_cost` | `1.0` / `4.0` | Row-store sequential vs non-covering secondary-index I/O weights |
| `index_covering_row_cost` / `point_get_cost` | `1.2` / `1.5` | PK / covering index row cost and RocksDB Bloom point-get cost |
| `columnar_scan_row_cost` / `columnar_rowgroup_overhead_cost` | `0.25` / `0.5` | `COLUMNAR_PAX` per-row and per-RowGroup scan weights |
| `inlj_probe_setup_cost` / `inlj_range_probe_setup_cost` / `inlj_residual_row_cost` | `10.0` / `30.0` / `0.5` | BKA point-probe setup, non-BKA LSM prefix/range seek setup, and residual filter cost for INLJ |
| `hash_build_row_cost` / `hash_probe_row_cost` / `spill_io_penalty` | `1.5` / `1.0` / `3.0` | HashJoin build/probe weights and `work_mem` spill cliff multiplier |
| `parallel_setup_cost` / `parallel_tuple_cost` / `parallel_efficiency` | `1000.0` / `0.1` / `0.75` | Parallel gather setup, combine per-tuple cost, and Amdahl scaling |
| `disable_cost` | `1.0e10` | Soft penalty when a `enable_*` toggle is `off` (preserves legality) |

All **14 boolean planner toggles** (`enable_seqscan`, `enable_columnar_scan`, `enable_indexscan`, `enable_hashjoin`, `enable_mergejoin`, `enable_nestloop`, `enable_inlj`, `enable_runtime_filter`, `enable_eager_aggregation`, `enable_partitioned_topn`, `enable_cost_based_cte`, `enable_multi_index_scan`, `spatial.enable_indexscan`, `spatial.enable_join`) are part of `OptimizerConfig` and participate in Plan Cache invalidation.

---

## Plan Cache, Parameter-Sensitive Plans (PSP), and `PointPlanner`

### `PlanCacheManager` (`src/server/plan_cache_manager.{hpp,cpp}`)

`PlanCacheManager` manages per-`PreparedStatement` plan reuse (`PlanCacheState`, shared via `std::shared_ptr` with open `Portal`s so closing a statement never invalidates an executing portal):

- **Fine-grained `PlanDependencySet`**:
  - `validated_ddl_epoch`: Single atomic load fast path—when `Catalog::ddl_epoch() == validated_ddl_epoch`, validation succeeds with zero per-object lookups.
  - `schema_ddl_epoch`: Bumped only on `CREATE/DROP/ALTER SCHEMA`.
  - `TableEpochDep{table_id, schema_epoch, replica_epoch, topology_epoch, storage_generation_epoch, cagg_epoch}`: Unrelated DDL in the same schema never invalidates cached plans; columnar mode/replica updates bump `replica_epoch`, auto-created partitions bump `topology_epoch`, cold seals bump `storage_generation_epoch`, and CAGG create/drop bumps in-memory `cagg_epoch` without mutating `source_table` `cf_meta`.
  - `ViewEpochDep{view_id, schema_epoch}` & `MatviewEpochDep{matview_id, schema_epoch, watermark_epoch}`: Tracks transitively expanded views and continuous aggregates (`MatviewDiffersOnlyInWatermark` ensures periodic refreshes invalidate strictly plans referencing that CAGG).
  - `UnqualifiedNameDep{rel_name, kind, resolved_schema, resolved_id}`: Immediately invalidates plans if a shadowing table/view is created in an earlier `search_path` schema.
  - `require_exact_ddl_epoch`: Conservative fallback for statements touching sequences or user-defined composite types.
  - Cached plans also fingerprint `search_path`, `timezone`, `param_types`, `table_stats_versions`, and `OptimizerConfig`.
- **Single-use parse-bind reuse**: `CachedParseBind` captures the `BoundStatement` validated during `Session::Parse()` and reuses it on execution #1 if dependencies remain valid and no uncommitted catalog writes exist.
- **Historical snapshot bypass (`max_meta_created_commit_ts`)**: Every `CachedGenericPlan` stamps the maximum commit timestamp across all indexes, constraints (`CHECK`/`FK`/`NOT NULL`), and `min_compatible_read_ts` observed during compilation. Any older `REPEATABLE READ` / `SERIALIZABLE` snapshot (`txn->read_ts() < max_meta_created_commit_ts`) bypasses the cached plan and compiles locally without mutating or poisoning the session cache.
- **`plan_cache_mode` dispatch matrix**:
  - `force_custom_plan`: Always binds fresh with substituted parameter values; still permits `PointPlanner` fast paths.
  - `force_generic_plan` (or `auto` with 0 parameters): Compiles and caches a Generic or Point plan from execution #1.
  - `auto` with parameters: Tries `PointPlanner` on execution #1 (zero warmup, `table_stats_versions` empty so point plans are immune to `AUTO-ANALYZE` invalidation). Otherwise runs `PspDispatcher` if sensitive, or collects `kCustomPlanWarmupCount = 5` custom executions before promoting to a Generic Plan when generic cost is competitive or plan shapes are uniform.
- **Bounded session LRU (`ExtendedQueryRegistry::EvictPlanCacheLruIfNeeded`)**: Tracks resident cached plan payloads across a session's prepared statements, evicting least-recently-used plan payloads when exceeding `max_cached_plans_per_session` (default `256`) or `max_plan_cache_bytes_per_session` (default `8 MiB`).

### `PspDispatcher` (`src/optimizer/psp_dispatcher.{hpp,cpp}`)

When a parameterized prepared statement's optimal plan depends on runtime parameter selectivity, `AnalyzePspSensitivity` profiles up to `kMaxTrackedParams = 3` sensitive predicates over tables with `>= 100` rows (`kMinTableRows`):

- **Supported predicate shapes**: Equality (`=`), `IN (...)` items, `= ANY($p)` array parameters (`PspSpecKind::ANY_ARRAY`), one-sided ranges (`<`, `<=`, `>`, `>=`), and paired `BETWEEN` / two-sided ranges (`PspSpecKind::RANGE_PAIR`).
- **Composite index trailing-column eligibility**: `IsIndexedColumnWithBoundPrefix` qualifies both leading key columns (`pos == 0`) and trailing composite PK/secondary-index columns (`pos > 0`) whenever every preceding prefix column `0 .. pos - 1` has an index-usable equality predicate in the same conjunction.
- **Skew & histogram criteria**: Equality predicates qualify when MCV top-1 frequency `>= 0.05` or skew ratio `>= 5.0x` over non-MCV average / min MCV; range predicates qualify when an equi-depth histogram (`>= 2` bounds) exists.
- **O(log N) zero-allocation dispatch**: `ClassifyPspBucket` classifies bound values via `CostModel::EstimateColumnParamSelectivity` / `EstimateColumnRangeSelectivity` into packed 2-bit buckets: `NULL_VAL` (`0`), `LOW` (`sel < 0.01`), `MEDIUM` (`0.01 <= sel < 0.15`), and `HIGH` (`sel >= 0.15`). `PlanCacheState::psp_variants` caches up to `kMaxPspVariants = 8` LRU physical plans per statement compiled with `OptimizerContext::psp_sample_params` (used strictly for selectivity estimation, never for constant folding or `known_empty` pruning).

### `PointPlanner` (`src/optimizer/point_planner.{hpp,cpp}`)

`PointPlanner` bypasses `LogicalPlanner`, the 4-stage `Optimizer`, and `PhysicalOptimizer` completely for single-row OLTP operations sharing one `MatchUniquePointKey()` helper (primary key or MVCC-visible unique secondary index):

- **`TryBuildPointSelectPlan`**: Lowers single-table PK or unique-index equality `SELECT` (with optional projection, residual filter, and `LIMIT`) into a compact, binder-free `PointPlan` executed directly by `PointExecutor` with zero pipeline construction (see [Execution Engine](./execution-engine.md)).
- **`TryBuildPointDmlPhysicalPlan`**: Lowers single-table `INSERT ... VALUES` and PK/unique-index equality `UPDATE`/`DELETE` (including optional `RETURNING`) directly into minimal standard `PhysicalPlanNode` trees (`PhysicalValuesNode -> PhysicalInsert` or `PhysicalIndexScanNode -> [PhysicalFilter] -> PhysicalUpdate/Delete`), reusing all standard constraint, index-maintenance, and EPQ mutation operators without duplicating DML semantics.

### Plan Cache, PSP, and Point Fast-Path Dispatch Flow

```
  PlanCacheManager::PreparePlan(stmt, txn, param_hints, plan_cache)
    │
    ├── plan_cache_mode == FORCE_CUSTOM_PLAN
    │     └── Bind fresh + substitute params ──▶ Try PointPlanner ──▶ else full Optimizer
    │
    ├── plan_cache_mode == FORCE_GENERIC_PLAN  OR  0 parameters
    │     ├── Cached generic_plan valid & read_ts >= max_meta_created_commit_ts? ──▶ Hit
    │     └── Compile generic (try PointPlanner first) ──▶ persist if non-historical
    │
    └── plan_cache_mode == AUTO  AND  N > 0 parameters
          ├── Cached zero-warmup PointPlan/PointDML (`custom_plan_count == 0`)?
          │     ├── read_ts >= max_meta_created_commit_ts ──▶ Instant Hit (immune to ANALYZE)
          │     └── Older RR/SSI snapshot ──▶ Compile locally (never poison session cache)
          │
          ├── Run #1: Bind once (reusing CachedParseBind if valid) ──▶ Try PointPlanner
          │     ├── Eligible ──▶ Cache zero-warmup PointPlan / PointDML generic entry
          │     └── Not eligible ──▶ Run AnalyzePspSensitivity()
          │           ├── Sensitive (`<= 3` params) ──▶ ClassifyPspBucket() (2-bit key)
          │           │     └── Lookup / compile in 8-slot LRU `psp_variants`
          │           └── Non-sensitive ──▶ Run 5 custom warmups (`kCustomPlanWarmupCount = 5`)
          │                 └── Promote to Generic Plan if cost competitive or uniform shape
          └── Post-step: Session::SyncPreparedPlanCacheLru() (cap: 256 plans / 8 MiB)
```

---

## Sidecar, GIN, Spatial, Partitioning, Time-Series & KV Planner Paths (`0.2.0`)

`PhysicalOptimizer` competes sidecar and inline index candidates alongside `ROW_ROCKSDB`, `COLUMNAR_PAX`, and `B-Tree` scans under one unified cost model (`AnnotateNodeCost`):

- **HNSW Vector Top-K (`physical_vector_candidates.cpp`)**: Matches `ORDER BY l2_distance|cosine_distance|neg_inner_product(emb, q) ASC LIMIT k [OFFSET o]` against MVCC-visible `USING hnsw` indexes, folding optional `WHERE` filters and direct distance emission into `PhysicalVectorIndexScanNode`.
- **BM25/BM25F Filter & Top-K (`physical_bm25_candidates.cpp`)**: Matches `@@@` / `bm25_match(...)` filter predicates (`LowerGetLeaf`) and `ORDER BY bm25_score(...) DESC LIMIT k` Top-K patterns (`LowerLimitNode`) against MVCC-visible `USING bm25` indexes.
- **Trigram Pattern & Similarity (`physical_trigram_candidates.cpp`)**: Compiles `LIKE`/`ILIKE`/`~`/`~*` predicates into lightweight `TrigramDnfQuery` (`src/text/trigram_dnf.hpp`) and matches `similarity()` filters/Top-K scans against MVCC-visible `USING trigram` indexes.
- **Inline JSONB `GIN` & `IndexStats` (`physical_gin_candidates.cpp`, `predicate_implication.cpp`)**: Matches `@>`, `<@`, `?`, `?|`, `?&`, `@?`, `@@`, `jsonb_path_exists`/`match`, and `JSON_EXISTS` using `JsonbColumnStats` collected off-snapshot by `ANALYZE`, preferring `jsonb_path_ops` for containment/path queries. Expression/partial B-Tree indexes leverage `IndexStats` and `PredicateImplies`.
- **Spatial 2D `16×16` Grid CBO & `SPATIAL_JOIN` (`physical_spatial_candidates.cpp`)**: Estimates `USING gist` STR-Tree selectivity and 2D×2D `SPATIAL_JOIN` output cardinality via `SpatialColumnStats` `16×16` grid histograms, competing `PhysicalSpatialIndexScan` (`PREDICATE_FILTER` DNF<=16 + `KNN_TOPK` `<->`) and parallel block-spill `SPATIAL_JOIN` (6 join types, typmod-safe DPhyp reordering).
- **Partition Pruning & `Gapfill` (`partition_pruning.cpp`, `logical_planner_gapfill.cpp`, `time_bucket_pushdown.cpp`)**: Prunes `RANGE`/`LIST`/`HASH` partitions statically and dynamically into `PhysicalPartitionAppendNode`; lowers `time_bucket_gapfill`/`locf`/`interpolate` into `PhysicalGapfillNode` with `OrderSpec` propagation.
- **KV Direct Fast Path (`src/server/kv_direct_planner.{hpp,cpp}`)**: Compiles single-call `SELECT rocksql_kv_*(...)` and `SELECT * FROM rocksql_kv_scan*(...)` into binder/optimizer-bypassing `KvDirectPlan` (`src/plan/kv_plan.hpp`) emitted straight as `DataChunk`s.

All physical scan candidate TUs share `BoundExprHasLocalColumnRef`, `BoundExprHasVolatileOrSubquery`, and `ResolveSingleProjRef` via `physical_optimizer_internal.hpp`.

---

## Source File Reference

| Subsystem | Source Files |
| :--- | :--- |
| **Parser & Binder** | `src/parser/{parse_stmt,parse_dml,parse_utility,parse_ddl,parse_ddl_matview,parse_json,parse_expr,ast_format}.cpp`, `src/binder/{binder,bind_select,bind_dml,bind_ddl,bind_ddl_index,bind_ddl_alter,bind_ddl_partition,bind_ddl_matview,bind_expr,bind_expr_ops,bind_from_join,bind_cte,bind_functions,bind_json,bind_json_table,bound_expr_utils,predicate_implication,parsed_expr_cache}.cpp` |
| **Logical Planner & Physical IR** | `src/optimizer/{logical_planner,logical_planner_gapfill}.{hpp,cpp}`, `src/optimizer/logical_plan.hpp`, `src/plan/{physical_plan,physical_plan_base,physical_plan_scans,physical_plan_joins,physical_plan_analytics,physical_plan_dml}.hpp`, `src/plan/physical_plan.cpp`, `src/plan/physical_expr.{hpp,cpp}`, `src/plan/{point_plan,kv_plan,inline_index_spec}.hpp`, `src/plan/explain.{hpp,cpp}` |
| **Statistics & Sampling** | `src/catalog/stats_manager.{hpp,cpp}`, `src/common/base/table_stats_delta.hpp`, `src/execution/stats/stats_analyzer.{hpp,cpp}` |
| **Selectivity & Cost Model** | `src/optimizer/cbo/selectivity_estimator.hpp`, `src/optimizer/cbo/selectivity_{scalar,extended,join_index}.cpp`, `src/optimizer/cbo/cost_model.hpp`, `src/optimizer/cbo/cost_model_{logical,physical}.cpp`, `src/optimizer/analysis/logical_properties.{hpp,cpp}`, `src/optimizer/analysis/predicate_properties.cpp` |
| **4-Stage Logical Optimizer** | `src/optimizer/optimizer.{hpp,cpp}`, `src/optimizer/rewrites/constant_folding.cpp`, `src/optimizer/rewrites/{subquery_extract,dependent_join_unnest,dependent_join_pushdown}.cpp`, `src/optimizer/rewrites/outer_join_simplify.{hpp,cpp}`, `src/optimizer/rewrites/{predicate_pushdown,partition_pruning,time_bucket_pushdown}.cpp`, `src/optimizer/analysis/{equivalence_class,value_domain,expr_properties}.{hpp,cpp}`, `src/optimizer/rewrites/constraint_rewrites{,_joins,_check}.cpp`, `src/optimizer/rewrites/{partitioned_topn,cte_cost_optimizer,eager_aggregation}.{hpp,cpp}`, `src/optimizer/rewrites/{in_list_rewrite,column_pruning}.cpp` |
| **DPhyp Hypergraph Join Order** | `src/optimizer/cbo/join_hypergraph.{hpp,cpp}`, `src/optimizer/cbo/join_order_{pricing,dphyp}.cpp` |
| **Physical Optimizer & Lowering** | `src/optimizer/physical/physical_optimizer.{hpp,cpp}`, `src/optimizer/physical/physical_{scan,gin,spatial,vector,bm25,trigram}_candidates.cpp`, `src/optimizer/analysis/physical_properties.{hpp,cpp}`, `src/optimizer/physical/{index_selection,inlj_selection,physical_join_lowering,physical_ordered_agg,physical_dml_lowering}.cpp`, `src/optimizer/rewrites/runtime_filter_pushdown.cpp`, `src/optimizer/physical/physical_expr_lowering.{hpp,cpp}` |
| **Plan Cache, PSP, Point & KV Planners** | `src/server/{plan_cache_manager,kv_direct_planner}.{hpp,cpp}`, `src/optimizer/psp_dispatcher.{hpp,cpp}`, `src/optimizer/point_planner.{hpp,cpp}` |
