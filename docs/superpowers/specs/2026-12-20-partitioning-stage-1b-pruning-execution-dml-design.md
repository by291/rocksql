# Partitioning Stage 1B: Partition Pruning, Parallel Partitioned Scans, DML Routing & Aggregated Stats — Detailed Architecture Specification

**Date:** 2026-12-20
**Status:** Approved (Builder Check Completed)
**Master Roadmap:** [2026-12-19-partitioning-and-columnar-modes-design.md](2026-12-19-partitioning-and-columnar-modes-design.md)
**Prior Stage:** [2026-12-20-partitioning-stage-1a-catalog-ddl-mdl-design.md](2026-12-20-partitioning-stage-1a-catalog-ddl-mdl-design.md) (Implemented & Verified on `main` `97424b8e..f4b21910`)
**Scope:** Stage 1B only — Static & Dynamic Partition Pruning, N-Way Streaming Parallel `PhysicalPartitionAppend`, `PointPlanner` Partition Routing, Parent `INSERT` / `COPY` / `UPDATE` (with Cross-Partition Row Movement) / `DELETE` / `SELECT ... FOR UPDATE|SHARE`, Parent Aggregated `ANALYZE` Stats, and `PlanCache` / `MDL` Partition Closure Hardening.

---

## 1. Context, Goals & Long-Term Architecture Alignment

Stage 1A established RockSQL's declarative partitioning metadata foundation: PG first-class child `TableCatalogEntry` tables (`parent_table_id`, `PartitionSpec`, `PartitionBoundSpec`), deterministic `PartitionDirectory` (`RANGE`, `LIST`, `HASH`, `DEFAULT`), 4-Epoch `TableEpochState` (`topology_epoch`, `storage_gen_epoch` isolated from `schema_epoch`), cascading parent DDL & secondary indexes (`parent_index_id`), canonical `(MdlObjectDomain, schema, name)` MDL locking, direct child bound enforcement (`23514`), and `pg_catalog` introspection (`pg_class`, `pg_inherits`, `pg_partitioned_table`, `pg_am`).

In Stage 1A, direct queries and DML against a partitioned parent were explicitly gated with `SQLSTATE 0A000` (`RejectPartitionedParentDirectAccess` and `CopyExecutor` guards). **Stage 1B removes those gates and delivers complete, production-grade partitioned query, DML, COPY, and CBO execution** while laying down the exact IR, execution, and hook boundaries required without rework by Stages 1C, 2A, 2B, and 2C:

### Stage 1B Goals
1. **Static Compile-Time Partition Pruning (RBO + CBO-Visible)**:
   - Reuses `optimizer_detail::ValueDomain` and `PartitionDirectory` to prune `RANGE` (single & multi-column lexicographic intervals, `MINVALUE`/`MAXVALUE`, `NULL` -> `DEFAULT`), `LIST` (including `NULL` buckets & `<>` exclusions), and `HASH` (equality & finite `IN`-sets) **after** Stage 2 (`predicate_pushdown`, `equivalence_classes`, `constant_folding`) and **before** Stage 3 `join_reordering` (DPhyp).
   - Keeps a partitioned parent as **one single relation** inside DPhyp join ordering (zero combinatorial explosion for $P$ partitions) while exposing **post-pruning aggregated cardinality** (sum of surviving children) so DPhyp selects optimal join orders and build/probe sides.
2. **N-Way Streaming Parallel `PhysicalPartitionAppend` + Optimal Plan Degeneration**:
   - **0 surviving children** -> empty `PhysicalValuesNode` (zero I/O, zero worker dispatch).
   - **1 surviving child** -> direct concrete child physical plan (`PhysicalSeqScan` / `PhysicalIndexScan` / `PhysicalMultiIndexScan` / sidecar index scan / `PointPlan` — **zero Append overhead**).
   - **$K > 1$ surviving children** -> a dedicated **N-way streaming `PhysicalPartitionAppendNode`** (NOT nested binary materializing `PhysicalUnionNode`s!) where **each surviving child runs full independent physical access-path selection** (so heterogeneous partitions can independently choose `COLUMNAR_PAX`, `ROW_ROCKSDB`, linked B-Tree/GIN/HNSW/BM25/Trigram/Spatial child indexes — and in Stages 2B/2C `TieredScanSession` / `AppendOnlyScanSession` with zero optimizer redesign).
   - Supports **streaming `LIMIT` early stop**, **parallel multi-partition execution** on `CooperativeScheduler` bounded by `RootMemoryPool`, and **ordered `RANGE` partition concatenation** without unnecessary `PhysicalSort`.
3. **Execution-Time Dynamic Partition Pruning (`$1..$n` Params & Join `RuntimeFilter`s)**:
   - **Init-time parameter pruning**: Generic cached `PreparedStatement` plans (`$1..$n`) evaluate `DynamicPruneClause`s against `ExecContext::config.params` at `Open()` time before touching any child `TableScanSession`.
   - **Join `RuntimeFilter` partition pruning**: `RuntimeFilterPushdown` traverses `PhysicalPartitionAppendNode`, attaching shared `rf_probes` BOTH to the append node (for whole-partition pruning once the `HashJoin` build stage completes via `IsAlwaysFalse()`, `exact_values` for `RANGE`/`LIST`/`HASH`, `min_val`/`max_val` for `RANGE`, and `MayContainValue()` for `LIST`) AND forwarding them to surviving child scans (so surviving PAX RowGroups and index scans also prune via the exact same `RuntimeFilter`, with zero duplicate Bloom builds and zero 2x cost double-counting).
4. **Sub-Millisecond OLTP `PointPlanner` Partition Direct Routing**:
   - `PointPlanner::TryBuildPointSelectPlan` and `TryBuildPointDmlPhysicalPlan` detect equality-bound `BoundConstExpr` partition keys (covering both literal queries and custom plans after `SubstituteParamsInBoundStatement`), route in $O(\log P)$ / $O(1)$ via `PartitionDirectory::RouteRow` to the unique matching child partition, and emit the exact same sub-millisecond `PointPlan` / single-child DML fast path (returning `nullptr` cleanly when any partition key depends on an unbound `BoundParamExpr` so generic `PreparedStatement` caches are never poisoned with a single child).
5. **Full Parent DML, `COPY`, `ON CONFLICT`, `RETURNING`, `FOR UPDATE/SHARE` & Cross-Partition `UPDATE`**:
   - **`INSERT INTO parent` & `COPY parent FROM`**: Evaluates parent `DEFAULT`, parent-owned `IDENTITY` sequences, and `GENERATED STORED` once per batch; routes rows in vectorized per-child sub-chunks via `PartitionDirectory::RouteRow` into lazily-initialized per-child `PhysicalInsert` sinks (mapping parent `ON CONFLICT` arbiter `index_id` -> child index via `parent_index_id`). Supports `ON CONFLICT DO NOTHING` and `ON CONFLICT DO UPDATE` including **atomic cross-partition row movement** when `DO UPDATE` mutates a partition key column (PG 12+ semantics: moves via `InsertMovedRowNoConflict`, raising `23505` on conflict in the destination partition while tracking `stmt_touched_pks_` for `21000`).
   - **`UPDATE parent` (incl. `UPDATE ... FROM` & `RETURNING`)**: Tags scanned rows with a hidden `kPartitionTableIdColIdx` (`INT4` child `table_id`); routes same-partition updates to the child's existing Halloween-safe `PhysicalUpdate`, and executes **atomic two-phase cross-partition row migration** (`DELETE(old_child)` in Phase 1 + `INSERT(new_child)` in Phase 2) inside the same transaction when the new partition key maps to `dest_child_tid != source_child_tid` — preserving Halloween safety, cross-partition row swaps without spurious `23505`, fresh `dest_child` TOAST blob re-allocation (never copying `source_child` `ExternalToastPointer`s), `READ COMMITTED` EPQ, `REPEATABLE READ`/`SERIALIZABLE` SSI, `CHECK`, PK/UNIQUE, outgoing & child-incoming FKs, and exact `RETURNING` (including `UPDATE ... FROM`).
   - **`DELETE FROM parent` (incl. `DELETE ... USING` & `RETURNING`)**: Prunes child partitions and dispatches deletions by `source_child_tid` to lazily-cached child `PhysicalDelete` sinks (preserving child-local index & incoming-FK columns in `PruneColumnsInPlan`).
   - **`SELECT ... FOR UPDATE / FOR SHARE` on parent**: Tags `source_child_tid` so `PhysicalLockRows` performs per-child snapshot/write checks, row locking, and `CheckPostLockRow` EPQ against each concrete child `TableCatalogEntry`.
   - **`COPY parent TO`**: Automatically reuses `SELECT ... FROM parent` streaming query execution.
6. **Parent Aggregated `ANALYZE` Stats + `PlanCache` & `MDL` Closure Completeness**:
   - `ANALYZE parent` analyzes every child partition (each under its own short `READ_ONLY` snapshot) and synthesizes a persisted parent-level `TableStats` stored under `parent.table_id` (cleanly skipping empty/unanalyzed children). Bare `ANALYZE;` and background `AUTO-ANALYZE` skip physical scans on `IsPartitionedParent()` and re-aggregate affected parents automatically (`AUTO-ANALYZE` under `NOWAIT` parent MDL).
   - Closes all Stage 1A-to-1B infrastructure gaps:
     - `PlanCacheManager` expands partitioned parents across `CollectBoundStatementTables` (automatically covering `BuildPlanDependencySet`, `CollectTableStatsVersions`, `AnyMetadataHiddenBySnapshot`, and `CollectTablesMaxMetaCommitTs`) and adds `PARTITION_APPEND` to `ComputePhysicalPlanShapeHash`.
     - `MetadataLockPlanner` expands `ANALYZE parent` (`SHARE_UPDATE_EXCLUSIVE` on all children), unwraps `EXPLAIN [ANALYZE] <DML>` so `ROW_EXCLUSIVE` expands to all children, and seeds child partition `table_id`s in DML FK BFS.
     - `PointPlanner` handles `IsPartitionedParent()` explicitly (zero accidental physical scan of `storage_id = 0` logical parent).

### Explicit Non-Goals & Deferred Capabilities (Stage 1C–2C)
- **Auto-interval partition creation on `INSERT`/`COPY` & TTL retention drop**: Deferred to Stage 1C. Stage 1B explicitly defines `ExecCallbacks::ensure_auto_partition` on `ExecContext` (`src/execution/exec_context.hpp`) so Stage 1C plugs in cleanly with zero `execution -> server/ddl` coupling.
- **Partition-wise Join & Partition-wise Aggregation**: Deferred beyond Stage 1B.
- **General multi-way heap Merge-Append for `LIST`/`HASH`**: Stage 1B supports **ordered partition concatenation** (zero `PhysicalSort` when strictly disjoint sorted `RANGE` partitions are scanned in matching order); general `LIST`/`HASH` ordering continues using `PhysicalSort`/`PhysicalTopN` above `PhysicalPartitionAppend`.
- **Multi-level nested subpartitioning**: Deferred beyond Stage 1C.

### Hard Architectural Invariants (Zero Regressions)
1. **Compile Firewall (`python3 scripts/check_layer_deps.py` exit 0, 0 SCCs, 0 new >2,500-LOC TUs)**:
   - `kPartitionTableIdColIdx` lives strictly in `src/plan/plan_types.hpp` (Rule 2v: `binder/` never includes `plan/`; `plan/` and `execution/` never include `binder/`).
   - All `estimated_rows` / `estimated_cost` / `estimated_startup_cost` / `estimated_row_width_bytes` annotations for `PhysicalPartitionAppendNode` and degenerated `PhysicalValuesNode` are computed **exclusively** inside `src/optimizer/cbo/cost_model_physical.cpp` (`CostModel::EstimatePhysicalNode` -> `AnnotateNodeCost`), NEVER written directly in `src/optimizer/physical/physical_optimizer.cpp` (Rule 2y!).
   - `src/catalog/partition_directory.hpp` (`rocksql_storage`) is the single shared partition bound & routing engine used across `binder/`, `optimizer/`, `plan/`, `execution/`, `ddl/`, and `server/`.
   - `src/optimizer/analysis/value_domain.hpp` remains strictly private to `src/optimizer/*` (Rule 2x).
   - Zero `dynamic_cast<...>`, zero new `thread_local`, zero `-Wall -Wextra -Wpedantic` warnings.
2. **Global Lock Hierarchy DAG**:
   - All parent + child MDL locks are acquired **strictly before** `TxnManager::Begin()` / `Binder::Bind()` in canonical `(MdlObjectDomain, schema, name)` order.
   - `ANALYZE parent` acquires `SHARE_UPDATE_EXCLUSIVE` on parent + all children via `MetadataLockPlanner` up front; `AUTO-ANALYZE` acquires `NOWAIT` `SCHEMA(ACCESS_SHARE)` + `TABLE(SHARE_UPDATE_EXCLUSIVE)` on each affected parent before re-aggregating.
3. **Child `col_id` vs Ordinal `col_idx` Safety**:
   - Every child partition has strict ordinal & type parity for active user columns `0..user_col_count-1` (`has_hidden_rowid` and `pk_col_indices` parity enforced by `ValidateAttachPartition`), **but MAY have shifted `col_id`s, different `storage_id`, different `index_id`s, different `ToastStorageOptions`, and different `schema_history`**.
   - Every per-child physical scan, PAX projection, ZoneMap filter, `RuntimeFilter`, inline index, `ON CONFLICT` arbiter, TOAST encoder/decoder, `FkEnforcer`, `CheckPostLockRow` EPQ, and `StatsManager` call MUST resolve metadata from that concrete child's `TableCatalogEntry`.

---

## 2. End-to-End Architecture & Dataflow

```mermaid
flowchart TD
    SQL["SQL Query / DML / COPY / ANALYZE"] --> MDL["MetadataLockPlanner (Pre-Bind Canonical MDL + EXPLAIN Unwrap)"]
    MDL --> PC{"PlanCacheManager (4-Epoch + Child Deps)"}
    PC -->|Hit| EXEC
    PC -->|Miss| BIND["Binder (Parent Schema + Parent IDENTITY + Arbiter)"]
    BIND --> PT{"PointPlanner (Const Partition Key Route?)"}
    PT -->|Yes: 1 Child| PP["PointPlan / Single-Child Fast DML"]
    PT -->|No| RBO["LogicalOptimizer Stage 1 & 2 (Pushdown + EquivClass + Fold)"]
    RBO --> PRUNE["Static Partition Pruning (ValueDomain + PartitionDirectory)"]
    PRUNE --> CBO["Stage 3 DPhyp Join Order (Post-Pruning Cardinality)"]
    CBO --> PHYS["PhysicalOptimizer LowerLogicalGet + CostModel"]
    PHYS -->|0 Children| EMPTY["PhysicalValues (0 rows)"]
    PHYS -->|1 Child| ONE["Direct Child Physical Scan / IndexScan / PAX"]
    PHYS -->|K > 1 Children| APPEND["PhysicalPartitionAppend (N-Way Streaming + Dynamic PruneSpec)"]
    APPEND --> RF["RuntimeFilterPushdown (Deduplicated Build + Append + Child Scans)"]
    RF --> EXEC["PipelineBuilder / DagScheduler / ParallelGather"]
    EXEC --> DML{"Parent DML / LockRows?"}
    DML -->|INSERT / COPY| PINS["PhysicalPartitionInsert (Batch Route -> Child PhysicalInsert)"]
    DML -->|UPDATE| PUPD["PhysicalPartitionUpdate (Same-Part Delegate / 2-Phase Cross-Part Move)"]
    DML -->|DELETE| PDEL["PhysicalPartitionDelete (Dispatch by source_child_tid)"]
    DML -->|FOR UPDATE/SHARE| PLCK["PhysicalLockRows (Per-Child Snapshot/Write/EPQ Dispatch)"]
```

---

## 3. Detailed Subsystem Design

### 3.1 Binder, `PlanCacheManager`, and `MetadataLockPlanner` Foundations

#### A. Removing Stage 1A Parent Access Gates (`src/binder/`, `src/server/copy/`)
1. Remove `RejectPartitionedParentDirectAccess` from:
   - `BindTableRef` (`src/binder/bind_from_join.cpp:282`) — enables `SELECT`, joins, subqueries, CTEs, views over partitioned parents.
   - `BindInsert` (`src/binder/bind_dml.cpp:663`).
   - `BindUpdate` (`src/binder/bind_dml.cpp:1023`) and `BindDelete` (`src/binder/bind_dml.cpp:1147`).
   - `BindAnalyze` (`src/binder/binder.cpp:377`).
   - `CopyInSession::Open` (`src/server/copy/copy_executor.cpp:519`) and `CopyOutSession::Open` (`src/server/copy/copy_executor.cpp:1418`).
2. **Hidden `kPartitionTableIdColIdx` (`__part_table_id`) Carrier for Parent `UPDATE` / `DELETE` / `LOCK_ROWS`**:
   - Define strictly in `src/plan/plan_types.hpp` (Rule 2v compliant — visible to `plan/`, `optimizer/`, `execution/`, never included by `binder/`):
     ```cpp
     inline constexpr uint32_t kPartitionTableIdColIdx = UINT32_MAX - 1u;
     ```
   - When `LogicalPlanBuilder` builds `LogicalUpdate`, `LogicalDelete`, or `LogicalLockRows` over a partitioned parent `LogicalGet`, it appends `kPartitionTableIdColIdx` (`TypeId::INT4`, carrying `static_cast<int32_t>(child_table_id)`) to `LogicalGet::projected_col_indices` (with `ColumnBinding{table_index, kPartitionTableIdColIdx}`) and records `std::optional<ColumnBinding> partition_id_binding` on `LogicalUpdate`, `LogicalDelete`, and `LogicalRowLockTarget`!
   - **Critical `PruneColumnsInPlan` Contract (`src/optimizer/rewrites/column_pruning.cpp:915-1056`)**:
     - Explicitly insert `partition_id_binding` into `child_needed` for `LogicalPlanKind::LOCK_ROWS`, `LogicalPlanKind::UPDATE`, and `LogicalPlanKind::DELETE` (both single-table and multi-table `UPDATE ... FROM` / `DELETE ... USING`) so `PruneColumnsInPlan` NEVER strips `__part_table_id`.
     - For `LogicalPlanKind::DELETE` when `del.table->IsPartitionedParent()`: set `preserve_all = true` (or union every child's inline-index & incoming-FK columns) so child-local indexes (`CREATE INDEX ON child(extra_col)`) and child-local incoming FKs (from `ATTACH PARTITION`) never have required columns pruned away!
   - During `PhysicalOptimizer` lowering, `ColumnBinding{table_index, kPartitionTableIdColIdx}` survives arbitrary DPhyp `Join` rewrites and resolves to exact input chunk slot `uint32_t partition_id_col_slot` (default `UINT32_MAX` when absent) on `PhysicalUpdateNode`, `PhysicalDeleteNode`, and `RowLockPlanTarget`.

#### B. `PlanCacheManager` Complete Child Partition Dependency Expansion (`src/server/plan_cache_manager.cpp`)
- Add a shared helper `ExpandPartitionChildrenIntoTableList(const CatalogView& cat, std::vector<uint32_t>* table_ids)` invoked inside `CollectBoundStatementTables` (and `BuildPlanDependencySet`):
  - Whenever `tid` resolves to a table with `tbl->IsPartitionedParent()`, append every `cid` from `cat.GetChildPartitionIds(tid)` (deduplicated).
- Because `CollectBoundStatementTables` feeds ALL four cache-correctness invariants:
  1. `BuildPlanDependencySet` (4-epoch `TableEpochDep` checks on parent + every child: `schema_epoch`, `replica_epoch`, `topology_epoch`, `storage_gen_epoch`),
  2. `CollectTableStatsVersions` (invalidates cached plans on `ANALYZE child` as well as `ANALYZE parent`),
  3. `AnyMetadataHiddenBySnapshot` (prevents serving a plan referencing a newly attached/created child invisible to an older `REPEATABLE READ` snapshot),
  4. `CollectTablesMaxMetaCommitTs` (exact snapshot visibility ceiling),
  expanding in `CollectBoundStatementTables` closes all four invalidation holes uniformly!
- Add `case PhysicalPlanKind::PARTITION_APPEND:` to `ComputePhysicalPlanShapeHash` (`plan_cache_manager.cpp:71`), hashing `parent_table->table_id`, `child_table_ids`, `preserve_order`, `dynamic_prune_clauses.size()`, and child subplan hashes.

#### C. `MetadataLockPlanner` Gap Closures (`src/server/metadata_lock_planner.cpp`)
1. **`ANALYZE parent`**:
   - Add `ExpandPartitionAnalyzeClosure(cat, &targets)`: whenever any target has `mode == RowLockMode::SHARE_UPDATE_EXCLUSIVE` (from `ANALYZE <parent>`) and resolves to a partitioned parent, expand `RowLockMode::SHARE_UPDATE_EXCLUSIVE` to all `cat.GetChildPartitionIds(parent.table_id)`.
2. **`EXPLAIN [ANALYZE] <stmt>`**:
   - In `AcquireStatementMdl`, unwrap `ast::ExplainStmt::inner` (recursively if needed) so `EXPLAIN [ANALYZE] INSERT/UPDATE/DELETE/COPY/SELECT/ANALYZE` runs the exact same partition + DML FK closure expansion as executing the inner statement directly!
3. **DML FK BFS Closure (`:1560-1603`)**:
   - When expanding `ROW_EXCLUSIVE` DML targets on a partitioned parent, seed **both** `parent.table_id` AND every child `cid` into the FK BFS queue so child-local outgoing/incoming FKs (e.g., from `ATTACH PARTITION`) are properly locked in canonical order.

---

### 3.2 Static Compile-Time Partition Pruning (`src/optimizer/rewrites/partition_pruning.{hpp,cpp}`)

#### A. Placement in `OptimizeLogicalPlan` (`src/optimizer/optimizer.cpp`)
1. Stage 1 (`constant_folding`, `subquery_decorrelation`)
2. Stage 2 fixed-point loop (`outer_join_simplification`, `predicate_pushdown`, `equivalence_classes`, `constraint_rewrites`, `partitioned_topn`, `constant_folding`)
3. **NEW Stage 2.2 — `PrunePartitionsInPlan` (`src/optimizer/rewrites/partition_pruning.cpp`)**:
   - Runs **after** Stage 2 (all `WHERE` predicates, constant-folded expressions, and transitive equi-join constants pushed onto `LogicalFilter` above `LogicalGet(parent)`) and **before** Stage 3 `join_reordering` (DPhyp).
   - Re-invoked once after Stage 3 if `in_list_rewrite` or CTE inlining introduced tighter constants above a partitioned `LogicalGet`.

#### B. Logical IR Extensions (`src/optimizer/logical_plan.hpp`)
Extend `LogicalGet` directly (no new `LogicalPlanKind` — every existing RBO/CBO/column-pruning/join-order pass continues recognizing `LogicalPlanKind::GET` transparently!):

```cpp
// Partition pruning state populated by `PrunePartitionsInPlan` on a
// `LogicalGet` targeting a partitioned parent (`table->IsPartitionedParent()`).
struct LogicalPartitionPruningInfo {
  bool static_pruning_applied = false;
  // Ordered surviving child `table_id`s after static compile-time pruning
  // (ascending range order for `RANGE`, directory order for `LIST`/`HASH`,
  // with `DEFAULT` last if surviving).
  std::vector<uint32_t> surviving_child_ids;
  // Total child partition count before static pruning (for EXPLAIN telemetry).
  uint32_t total_partition_count = 0;
  // Parameterized (`$1..$n`) conjuncts on partition key columns extracted for
  // init-time dynamic pruning in `PhysicalPartitionAppendNode`.
  std::vector<std::unique_ptr<BoundExpr>> dynamic_prune_predicates;

  [[nodiscard]] bool all_children_pruned() const noexcept {
    return static_pruning_applied && surviving_child_ids.empty();
  }
};
```

And on `LogicalGet`: `std::optional<LogicalPartitionPruningInfo> partition_pruning;` (note: `dynamic_prune_predicates` is optimizer metadata not referencing non-parent bindings, copied/cloned cleanly when cloning `LogicalGet`).

#### C. Static Pruning Algorithm (`src/optimizer/rewrites/partition_pruning.cpp`)
Given a `LogicalGet(parent)` and enclosing `LogicalFilter` conjuncts referencing `parent`'s partition key columns (`ColumnBinding{table_index, key_col_idx}`):
1. **Per-Key `ValueDomain` + Bounded DNF `OR` Support**:
   - Build an `optimizer_detail::ValueDomain` per partition key column from static constant conjuncts (`=`, `<`, `<=`, `>`, `>=`, `BETWEEN`, `IN (const...)`, `IS NULL`, `IS NOT NULL`, `<>`, `IS NOT DISTINCT FROM`).
   - Top-level `OR` disjunctions (up to 64 disjuncts): prune each disjunct independently and take the **union** of surviving `child_table_id`s; above 64 disjuncts, conservatively keep all partitions.
   - Any contradicted partition key `ValueDomain::IsContradicted()` -> **0 surviving children** (`surviving_child_ids = {}`).
   - Extract any `$1..$n` (`BoundParamExpr`) conjuncts on partition key columns (`col <op> $p`, `$p <op> col`, `col IN ($p1, ...)`) into `dynamic_prune_predicates` (residual predicates remain in `LogicalFilter` for exact row-level filtering).
2. **Strategy-Specific Pruning against `CatalogView::GetPartitionDirectory(parent.table_id)`**:
   - **`RANGE` (single & multi-column lexicographic)**:
     - Any key column `is_known_null()` -> `RANGE` routes `NULL` ONLY to `DEFAULT` (`{default_partition_id}` if non-zero, else `{}`).
     - Equality / `in_set()` -> $O(\log P)$ binary search on `dir->range_entries()`.
     - Interval `[D_lo, D_hi]` (with lexicographic prefix tightening across key columns `0..k`): eliminate range partition `[P_lo, P_hi)` iff `P_hi <= D_lo` (since `P_hi` is exclusive!) OR `D_hi < P_lo` (or `D_hi == P_lo` with strict `<`).
     - **Gap-free `DEFAULT` elimination**: `DEFAULT` is pruned ONLY when all partition key columns are `is_known_not_null()` AND the surviving non-default range partitions completely cover `[D_lo, D_hi]` (or every point in `in_set`) with zero gaps (`P_0.lower <= D_lo`, `P_i.upper == P_{i+1}.lower`, and `P_last.upper > D_hi` or `== D_hi` for strict `<`). Otherwise conservatively keep `DEFAULT` (zero false negatives).
   - **`LIST` (single-column)**:
     - `is_known_null()` -> `{null_list_partition_id}` (if non-zero), else `{default_partition_id}` (if non-zero), else `{}`.
     - `eq_const()` / `in_set()` -> $O(1)$ lookups in `dir->list_value_map()`; keep `DEFAULT` only if at least one candidate missed the map.
     - Range / `<>` bounds -> test each non-default partition's finite `list_values` against `ValueDomain::ValueSatisfies(v)` (keeping `null_list_partition_id` if `!is_known_not_null()` and `DEFAULT` if present).
   - **`HASH` (single & multi-column)**:
     - Prunes when every partition key column `0..key_arity-1` has a finite candidate set (`eq_const`, `in_set`, or `is_known_null`, Cartesian product $\le 256$ tuples): route each tuple via `PartitionDirectory::RouteRow` ($O(1)$ modulo) and collect unique matched child IDs; otherwise keep all children.
3. **CBO Cardinality Propagation (`LogicalPropertyDeriver`)**:
   - When `get.table->IsPartitionedParent()`:
     - If `static_pruning_applied`: compute `base_rows = sum_{cid in surviving_child_ids} GetLiveTableStats(cid).row_count` (falling back to proportional share of `parent`'s `TableStats` for any unanalyzed child).
     - Otherwise: read `GetLiveTableStats(parent.table_id)`.
   - DPhyp `join_reordering` thus prices the partitioned table at its **post-pruning row count** while keeping the join graph at 1 relation.

---

### 3.3 Physical IR, `PhysicalPartitionAppendNode`, Costing & `RuntimeFilterPushdown`

#### A. New `PhysicalPlanKind::PARTITION_APPEND` (`src/plan/physical_plan.hpp`)

```cpp
// Compact, planner-free predicate descriptor for execution-time dynamic
// partition pruning (`$1..$n` parameters in cached generic plans).
struct DynamicPruneClause {
  uint32_t part_key_ordinal = 0;  // 0 .. key_arity - 1
  BinaryOp op = BinaryOp::EQ;     // EQ, LT, LE, GT, GE
  bool is_null_test = false;
  bool is_in_list = false;
  // Bound physical expressions evaluated once at `Open()` (typically
  // `PhysicalParamExpr` or constant expressions over `$1..$n`).
  std::vector<std::unique_ptr<PhysicalExpr>> rhs_exprs;
};

struct PhysicalPartitionAppendNode : PhysicalPlanNode {
  std::shared_ptr<const TableCatalogEntry> parent_table;
  // Parent column ordinals projected at each output slot of `schema` (may
  // include trailing `kPartitionTableIdColIdx` for parent DML / `LOCK_ROWS`).
  // Required by `RuntimeFilterPushdown` to map output slots -> parent key cols!
  std::vector<uint32_t> projected_col_indices;
  // 1:1 aligned with `children[i]`: concrete child partition `table_id` owned
  // by branch `i`.
  std::vector<uint32_t> child_table_ids;
  // Total child partitions on `parent_table` before static pruning (for EXPLAIN).
  uint32_t total_partition_count = 0;
  uint32_t statically_pruned_count = 0;

  // Execution-time dynamic pruning metadata:
  //   1. Parameterized (`$1..$n`) clauses evaluated once in `Open()`.
  std::vector<DynamicPruneClause> dynamic_prune_clauses;
  //   2. Join Runtime Filter probes targeting `parent_table`'s partition key
  //      columns (used to skip whole child branches at runtime; child scans
  //      receive the same shared `filter_id` for PAX ZoneMap & row filtering).
  std::vector<RuntimeFilterProbeSpec> rf_probes;
  // Maps each `rf_probes[j]` to `parent_table`'s partition key ordinal (or
  // `UINT32_MAX` when composite/non-key).
  std::vector<uint32_t> rf_probe_part_key_ordinals;

  // True when upstream (`ORDER BY` elimination, `StreamAgg`, `MergeJoin`,
  // `SortedDistinct`) requires strict branch order (serial ordered concat across
  // non-overlapping sorted `RANGE` partitions).
  bool preserve_order = false;
  // Optional pushed `LIMIT + OFFSET` cap for early termination across branches.
  uint64_t row_limit_hint = 0;

  PhysicalPartitionAppendNode(std::shared_ptr<const TableCatalogEntry> parent,
                              std::vector<uint32_t> proj_cols,
                              std::vector<ColumnSchema> out_schema)
      : PhysicalPlanNode(PhysicalPlanKind::PARTITION_APPEND,
                         std::move(out_schema)),
        parent_table(std::move(parent)),
        projected_col_indices(std::move(proj_cols)) {}
};
```

Extend `OperatorTelemetry` (`src/plan/physical_plan.hpp`) with:
```cpp
uint32_t partitions_total = 0;
uint32_t partitions_pruned_static = 0;
uint32_t partitions_pruned_dynamic = 0;
```
And add `case PhysicalPlanKind::PARTITION_APPEND:` to `ForEachPhysicalNodeExpr` (visiting every `rhs_expr` in `dynamic_prune_clauses`), `physical_plan.cpp`, `explain.cpp`, `plan_cache_manager.cpp` (`ComputePhysicalPlanShapeHash`), `cost_model_physical.cpp`, `runtime_filter_pushdown.cpp`, and `pipeline_builder.cpp`!

#### B. Per-Child Heterogeneous Lowering (`src/optimizer/physical/physical_optimizer.cpp`) & Costing (`src/optimizer/cbo/cost_model_physical.cpp`)
When `LowerLogicalGet` encounters `get.table->IsPartitionedParent()`:
1. Resolve surviving child IDs from `get.partition_pruning` (or `dir->all_child_ids()`).
2. **Case 0 (`surviving.empty()`)**: emit empty `PhysicalValuesNode(get.schema, {})` and annotate via `AnnotateNodeCost` (Rule 2y!).
3. **Case 1 (`surviving.size() == 1`)**: synthesize concrete `LogicalGet` on `child_tbl` (keeping identical `table_index` and ordinal `projected_col_indices`, including `kPartitionTableIdColIdx` if present) and delegate directly to existing single-table `LowerLogicalGet` / `SelectAccessPath` — **zero Append wrapper**, full access to `PhysicalIndexScan`, `PhysicalMultiIndexScan`, `COLUMNAR_PAX`, sidecar indexes (`HNSW`/`BM25`/`TRIGRAM`/`SPATIAL`/`GRAPH`), and `preserve_order`!
4. **Case $K \ge 2$ (`surviving.size() > 1`)**:
   - For each `cid` in `surviving`, lower a concrete child scan subtree (`PhysicalSeqScan` Row/PAX, `PhysicalIndexScan`, `PhysicalMultiIndexScan`, `PhysicalFilter(scan)`, etc.) using `child_tbl`'s own indexes, `columnar_replica`, `TableStats`, and `col_id`s.
   - **Rule 2y Compliance**: `physical_optimizer.cpp` NEVER writes `estimated_rows` / `estimated_cost` directly; it delegates strictly to `AnnotateNodeCost(*append, ...)` -> `CostModel::EstimatePhysicalNode(PhysicalPartitionAppendNode)` in `src/optimizer/cbo/cost_model_physical.cpp`:
     - `estimated_rows = sum(child.estimated_rows)` (clamped if `row_limit_hint > 0`),
     - `estimated_cost = sum(child.estimated_cost)` discounted by parallel DOP when `!preserve_order` (and discounted appropriately when equality `dynamic_prune_clauses` exist on all partition keys, so generic cached plans with `$1` equality pruning compete accurately under `plan_cache_mode = auto`!).
   - **Ordered `RANGE` Partition Order Elimination**: If `strategy == PartitionStrategy::RANGE`, `DEFAULT` is absent from `surviving`, `required_order` matches the leading `RANGE` partition key column (ascending or descending), and every child branch satisfies that order (`preserve_order = true`), set `append->preserve_order = true` (reversing child order for `DESC`) and return matching `OrderSpec` so upstream `PhysicalSort` is eliminated!

#### C. `RuntimeFilterPushdown` Through `PhysicalPartitionAppendNode` (`src/optimizer/rewrites/runtime_filter_pushdown.cpp`)
To prevent the 4 subtle bugs identified in builder review:
1. **Use `PhysicalPartitionAppendNode::projected_col_indices`** to translate probe output slot `col_idx` -> parent `table_col_idx` and `rf_probe_part_key_ordinals`.
2. **Prevent 2x Cost Double-Counting in `EstimatePhysicalHashJoinRfSavings` (`:1015-1028`)**: During the costing trace, stop at `PARTITION_APPEND` (do NOT push both `PARTITION_APPEND` and its child scans into the same cost-summation list), since `append->estimated_cost` already summarizes all child scans.
3. **Deduplicate Composite `hj.rf_builds` (`:880-902`)**: Cache composite `filter_id` per distinct `build_key_indices` on each `PhysicalHashJoinNode` so a multi-column join against a 128-partition parent builds **1 shared composite Bloom filter** (NOT 129 duplicate filters!).
4. **Threshold & Registry Plumbing**:
   - In `ShouldSkipRuntimeFilterForTarget`: evaluate `kMinRfProbeRows` against `append->estimated_rows` (not individual tiny child partitions!).
   - Attach the shared `filter_id` to `append->rf_probes` AND recurse to attach it to every eligible child scan (`PhysicalSeqScan` / `PhysicalIndexScan` / `PhysicalMultiIndexScan`).
   - Add `case PhysicalPlanKind::PARTITION_APPEND:` (`!pa.rf_probes.empty()`) to `ScanPlanRegistryNeedsRec` (`src/execution/pipeline_builder.cpp:53-105`), and merge both `append.rf_probes` AND all child scans' `rf_probes` into `AddRfProbeDeps`!

---

### 3.4 Execution Engine: N-Way Streaming Parallel `PartitionAppend` & `kPartitionTableIdColIdx`

#### A. `PhysicalPartitionAppendSource` (`src/execution/operators/partition_append.{hpp,cpp}`)
1. **Recursive Serial-Safety Audit (`src/execution/pipeline_builder.cpp`)**:
   - Because `ForEachPhysicalNodeExpr` does NOT recurse into `node.children`, `LowerScanOrStreamingNode` recursively inspects every child branch `children[i]` of `PhysicalPartitionAppendNode` for `PlanNodeExprsNeedSerial` (subqueries, volatile exprs) and non-parallel child sources (sidecar scans `VECTOR`/`BM25`/`TRIGRAM`/`GIN`/`SPATIAL`, non-parallel ops).
   - If `append.preserve_order == true` OR any child branch requires serial execution, mark `out.must_run_serial = true` and `append_source->SupportsParallel() = false`.
2. **Child Branch Execution via Lightweight `PipelineDriver`**:
   - Each child branch `children[i]` is lowered via `BuildPipelineChain` into a self-contained `(PhysicalSource, std::vector<std::unique_ptr<PhysicalOperator>>, plan_node_ptrs)` (disallowing pipeline-breaker children inside `PARTITION_APPEND` in Stage 1B — all leaf scans, `Filter(Scan)`, and `Projection(Filter(Scan))` are non-breaking streaming chains!).
   - A worker claiming branch `i` executes it through a lightweight local pull-adapter over `PipelineDriver` / child `Source -> Ops` (cloning stateless child `Ops` via `CloneForWorker()` when needed), passing `exec_ctx` and per-child `OperatorTelemetry` nodes so `EXPLAIN ANALYZE` attributes exact `actual_rows` and `elapsed_ms` to each executed child branch!
3. **Exact `EXPLAIN ANALYZE` Loop Telemetry (`skip_auto_loop`)**:
   - Add `PhysicalPlanKind::PARTITION_APPEND` to `skip_auto_loop` in `RegisterPlanTelemetry` and `IncrementPlanLoops` (`src/execution/pipeline_builder.cpp:262-296`).
   - Increment `telemetry->IncrementLoops(child_branch_root)` inside `PhysicalPartitionAppendSource` **only** when branch `i` survives dynamic pruning and is actually opened -> dynamically pruned partitions accurately display `loops=0` (never executed), while `PhysicalPartitionAppend` displays `Partitions: total=N pruned_static=A pruned_dynamic=B`!
4. **Init-Time `$1..$n` & Join `RuntimeFilter` Dynamic Pruning**:
   - Runs once in `Init()` / `CreateGlobalState()` strictly **after** `DagScheduler` completes all `rf_probes` build stages:
     - Evaluates `dynamic_prune_clauses` against `exec_ctx->config.params` using `PartitionDirectory`.
     - Evaluates every partition-key `rf_probe` via `exec_ctx->state.runtime_filters->Find(rf.filter_id)`:
       - `rf->IsAlwaysFalse()` -> prune ALL branches (`0` surviving!).
       - `rf->exact_in_list_enabled` (`<= 128` exact keys, 0% FP) -> exact pruning for **`RANGE`, `LIST`, AND `HASH`** via `PartitionDirectory::RouteRow` on each exact value!
       - `rf->min_max_valid` -> `RANGE` interval pruning on leading key (`[rf->min_val, rf->max_val]`), keeping `DEFAULT` only if the range has gaps within `[min_val, max_val]`.
       - `LIST` with overflowed Bloom/Bitset -> keep child iff any of its `list_values` satisfies `rf->MayContainValue(v)` (conservatively keeping `DEFAULT` if present).
5. **Dual-Level Parallelism & Streaming `LIMIT`**:
   - **0 surviving branches**: immediate EOF (0 child opens).
   - **1 surviving branch**: if `!preserve_order` and that single branch supports intra-partition parallelism (`TableScanSession::SupportsParallel()` + cloneable child ops), delegate to that single child's morsel-level parallelism so a single large surviving partition still scales across cores!
   - **$K > 1$ surviving branches (`!preserve_order && allow_parallel`)**: `W = min(dop, K)` concurrent workers on `CooperativeScheduler` via `ParallelGatherState`, atomically stealing partition indices via `std::atomic<size_t> next_idx{0}` (zero tail-latency skew!), checking `SinkResult::FINISHED` / cancellation on every chunk for instant `LIMIT` early stop!

#### B. Centralized `kPartitionTableIdColIdx` Handling Across All Scan / Decode Paths
To prevent any out-of-bounds `table_->columns[col_idx]` access or `TypeId::INVALID` mismatch across all scan operators:
- Add a centralized inline helper in `src/execution/tuple_utils.hpp` (or `src/plan/plan_types.hpp`):
  ```cpp
  [[nodiscard]] inline LogicalType ResolveProjectedColumnType(
      const TableCatalogEntry& tbl, uint32_t col_idx) noexcept {
    if (col_idx == kPartitionTableIdColIdx) {
      return LogicalType{TypeId::INT4};
    }
    return (col_idx < tbl.columns.size()) ? tbl.columns[col_idx].type
                                          : LogicalType{TypeId::INVALID};
  }
  ```
- Audit and update **every** scan / decode consumer of `projected_col_indices` to strip `kPartitionTableIdColIdx` before storage/codec/PAX decoding and fill its output `Vector` slot with constant `Value::MakeInt4(static_cast<int32_t>(table_->table_id))`:
  1. `src/execution/scan/row_store_scan_session.cpp` (`:332` + before `ForEachTableRowCellEx`)
  2. `src/execution/scan/columnar_scan_session.cpp` (`:646, :729, :1017` — PAX & delta decode)
  3. `src/execution/operators/seq_scan.cpp` (`:1177`)
  4. `src/execution/operators/index_scan.cpp` (`:92, :115`) & `index_scan_internal.hpp` (`:372` `DecodeCoveringIndexEntryToChunk` — treat `kPartitionTableIdColIdx` as virtual/always-covered!)
  5. `src/execution/operators/multi_index_scan.cpp` (`:191`)
  6. `src/execution/operators/gin_index_scan.cpp` (`:907, :912-918, :1045`)
  7. `src/execution/operators/sidecar_scan_helper.cpp` (`:47`)
  8. `src/execution/operators/adaptive_join.cpp` (`:288` INLJ inner scan)

---

### 3.5 Sub-Millisecond OLTP `PointPlanner` Partition Routing (`src/optimizer/point_planner.cpp`)

- **Alignment with `PlanCacheManager` (`SubstituteParamsInBoundStatement`)**:
  - `OptimizerContext` does NOT carry `params`; instead, `PlanCacheManager::build_custom_plan` substitutes `$1..$n` into `BoundConstExpr` *before* calling `PointPlanner`, while `try_build_point_generic` leaves `$1..$n` as `BoundParamExpr`.
  - Therefore, `PointPlanner` routes a partitioned parent **strictly when every partition key column is equality-bound to a `BoundConstExpr`** (returning `nullptr` whenever any partition key depends on an unbound `BoundParamExpr`!).
  - Consequence:
    - Literal partition key (`WHERE part_key = 5 AND id = $1`) -> safely cached as a generic `PointPlan` targeting the exact child!
    - Parameterized partition key (`WHERE part_key = $1 AND id = $2`) -> custom plans get sub-millisecond single-child `PointPlan`, while generic plans (e.g. `plan_cache_mode = force_generic_plan`) cleanly compile to `PhysicalPartitionAppendNode` with init-time `$1` pruning without poisoning the generic cache!
- **Supported Point Operations**:
  - **`TryBuildPointSelectPlan`**: Equality on every partition key column (`BoundConstExpr`) -> `dir->RouteRow` -> if matched, remap unique/PK index match onto `child_tbl` (`parent_index_id`) and emit a standard `PointPlan` on `child_tbl`; if no child matches (no `DEFAULT`), return `nullptr` so the optimizer emits an empty `PhysicalValuesNode`.
  - **`TryBuildPointDmlPhysicalPlan`**:
    - Single-row `INSERT INTO parent VALUES (...)` (without `ON CONFLICT` / `SELECT` / volatile partition key expression): route once via `PartitionDirectory::RouteRow` -> emit single-child `PhysicalInsertNode` (keeping parent-owned `IDENTITY` evaluation intact!).
    - Single-PK `DELETE FROM parent WHERE pk = ...`: since PK MUST include all partition key columns (Stage 1A invariant), `BoundConstExpr` PK equality ALWAYS uniquely routes to 1 child -> emit direct single-child `PhysicalDeleteNode` + `PhysicalIndexScanNode`.
    - Single-PK `UPDATE parent SET ... WHERE pk = ...`: if `SET` does NOT modify any partition key column, route directly to single-child `PhysicalUpdateNode`; if `SET` modifies a partition key column, return `nullptr` to fall back to `PhysicalPartitionUpdate`.

---

### 3.6 Partitioned DML, Cross-Partition `UPDATE`, `COPY`, and `LockRows`

#### A. Shared Infrastructure Primitives (Eliminating All DML Edge-Case Hazards)
1. **Statement-Layer Write State (`src/txn/txn.{hpp,cpp}`)**:
   - Add `enum class PendingWriteKind : uint8_t { NONE, PUT, DELETE };` and `[[nodiscard]] PendingWriteKind Transaction::GetPendingStatementWriteState(std::string_view key) const noexcept` (inspecting `TxnWriteBuffer`'s statement layer without breaking `HasPendingStatementWrite`).
   - Update `PhysicalInsert::KeyExistsForInsertCheck(key)` (`src/execution/operators/insert.cpp:496-506`): a buffered `DELETE` tombstone in the current statement means the key was **vacated** (`return false` — not a duplicate!), whereas a buffered `PUT` means a key was written (`return true`)!
   - **Result**: Cross-partition row swaps (`p1 <-> p2` in one `UPDATE` statement) automatically recognize Phase-1 vacated keys in Phase-2 inserts with **zero spurious `23505`** and zero brittle cross-operator `stmt_vacated_keys_` copying!
2. **Unified `PhysicalSink::RowsAffected()` & `defer_returning_finalize`**:
   - Add `[[nodiscard]] virtual uint64_t RowsAffected() const noexcept { return 0; }` on `PhysicalSink` (`src/execution/operator.hpp`), overridden by `PhysicalInsert`, `PhysicalUpdate`, `PhysicalDelete`, and the new partitioned DML sinks so `PipelineExecutor::rows_affected()` works uniformly without raw `final` sink pointers!
   - Add `bool defer_returning_finalize = false` to `PhysicalInsert`, `PhysicalUpdate`, and `PhysicalDelete`: when `true`, child `Finalize()` skips `returning_state_->MarkFinalized(...)` so ONLY the parent partitioned DML sink seals `DmlReturningState` once with the exact aggregate `total_rows`!
3. **`ExecCallbacks` on `ExecContext` (`src/execution/exec_context.hpp`)**:
   - Add a lightweight `struct ExecCallbacks` on `ExecContext` (copied cleanly by `MakeEffectiveExecContext`):
     ```cpp
     struct ExecCallbacks {
       // Optional Stage 1C hook: creates/resolves an auto-interval child
       // partition for `(parent_table_id, key_values)` on demand. Null in Stage 1B.
       std::function<Result<uint32_t>(uint32_t, std::span<const Value>)>
           ensure_auto_partition;
     };
     ```

#### B. `PhysicalPartitionInsert` (`src/execution/operators/partition_dml.{hpp,cpp}`)
When `PhysicalInsertNode::table->IsPartitionedParent()`:
1. **Vectorized Routing**:
   - Input `DataChunk` already has `DEFAULT` and parent-owned `IDENTITY` values evaluated.
   - Extract parent partition key columns, encode via `KeyCodec::EncodeValueAsc`, and route every row via `PartitionDirectory::RouteRow`:
     - If `RouteRow` returns `std::nullopt`: invoke `exec_ctx->callbacks.ensure_auto_partition` if set; else fail with `23514` (`"no partition of relation \"{}\" found for row"`).
   - **Zero-copy fast path**: if all rows in the chunk route to the same `child_tid`, forward `chunk` directly to `GetOrCreateChildInsert(child_tid)->Consume(chunk)`. Otherwise slice compact per-child sub-chunks.
2. **Lazy Per-Child `PhysicalInsert` Compilation**:
   - Cached in `ankerl::unordered_dense::map<uint32_t, std::unique_ptr<PhysicalInsert>> child_inserts_`, constructed with `defer_returning_finalize = true` and sharing `returning_state_`.
   - Each child compiles its own `check_constraints`, `generated_cols`, `inline_indexes`, and `fk_cascade_exprs` from `child_tbl` (safe across shifted `col_id`s and child-local constraints/indexes!).
   - **`ON CONFLICT` Arbiter Mapping & Cross-Partition `DO UPDATE` (Option A)**:
     - Map parent `UNIQUE_INDEX` `arbiter_index_id` -> child `cidx.index_id` where `cidx.parent_index_id == parent_arbiter_index_id` (and `PRIMARY_KEY` directly).
     - When `DO UPDATE` modifies any partition key column, inject a `CrossPartitionMoveCallback` into child `PhysicalInsert::ConsumeRowWithOnConflict`:
       - When an updated conflicting row routes to `dest_tid != source_tid`:
         1. Run child's `21000` same-statement guard, `DO UPDATE WHERE`, `NOT NULL`, and `CHECK`;
         2. Fully detoast any external TOAST cells from `source_tid` before deleting `old_raw_row`'s external blobs (`BufferDeleteRowExternalBlobs`), delete old PK + inline indexes + `FkEnforcer::RecordParentDelete` on `source_tid`, and record EPQ conflict timestamps (`RecordRowIndexConflictTs`) on `source_tid` if EPQ refreshed;
         3. Call dedicated `GetOrCreateChildInsert(dest_tid)->InsertMovedRowNoConflict(new_user_row)` — which executes a **plain insert** (raising `23505` on conflict in `dest_tid`, matching PG 12+, NEVER re-triggering `DO UPDATE`!), re-toasts fresh under `dest_tid`'s `storage_id`/`col_id`, inserts `new_pk_key` into `dest_child->stmt_touched_pks_` (preserving `21000` for subsequent rows in the same statement!), and emits to `returning_state_`!
3. **`Finalize()`**: calls `Finalize()` on every instantiated child sink, sums `rows_inserted_`, and calls `returning_state_->MarkFinalized(rows_inserted_)` once!

#### C. `COPY parent FROM` & `COPY parent TO` (`src/server/copy/copy_executor.cpp`)
- `CopyInSession::Open`: remove `IsPartitionedParent()` gate (`:519`), evaluate parent `DEFAULT`/`IDENTITY`/`GENERATED`/`COPY ... WHERE` once per batch, and feed into `PhysicalPartitionInsert` (reusing 100% of zero-copy single-child fast path, Stage 1C `ensure_auto_partition` hook, child indexes, FKs, and `ChangeStream`).
- `CopyOutSession::Open`: remove `IsPartitionedParent()` gate (`:1418`); `BuildSelectForTableCopy` automatically streams through `SELECT ... FROM parent`.

#### D. `PhysicalPartitionUpdate` & Two-Phase Cross-Partition Row Movement (`src/execution/operators/partition_dml.{hpp,cpp}`)
When `PhysicalUpdateNode::table->IsPartitionedParent()`:
- Input pipeline emits `[target_cols..., extra_returning_cols..., source_child_tid]` (`partition_id_col_slot`).
- `bool modifies_partition_key_`: true iff any `SET` assignment (or dependent `GENERATED STORED` column) modifies any column in `parent->partition_spec->key_col_ids`.
- **CRITICAL TOAST INVARIANT**: Whenever `modifies_partition_key_ == true`, `PhysicalOptimizer` MUST leave `skip_detoast_columns` empty (full detoasting enabled). Cross-partition moves NEVER copy `PreservedToastCell` from `source_child` to `dest_child` (because `ExternalToastPointer` embeds `source_storage_id` + `source_col_id` and `BufferDeleteRowExternalBlobs` deletes `source_child`'s blobs!). Every moved row passes fully detoasted `Value`s into `dest_child` so `EncodeTableRowWithToastAndStageBlobs(dest_child, ...)` allocates fresh `cf_blob` keys under `dest_child->effective_storage_id()` and `dest_child->columns[c].col_id`!
- **Fast Case (`!modifies_partition_key_`)**:
  - Group incoming rows by `source_child_tid`; build a zero-copy `DataChunk` column view **excluding `partition_id_col_slot`** (matching `PhysicalUpdate::Consume`'s strict `total_cols` width invariant!) and forward to `GetOrCreateChildUpdate(source_child_tid)->Consume(stripped_chunk)` (`defer_returning_finalize = true`).
- **Cross-Partition Movement Case (`modifies_partition_key_ == true`)**:
  - **Halloween Safety**: RockSQL's `TxnIterator` scans at statement-start snapshot (`!include_statement`), so Phase-2 inserts into `dest_child` are never re-scanned; `seen_source_rows_` (spillable `DmlTargetPkSet` keyed by `(source_child_tid, old_pk_key)` when `has_from_clause_ == true`) prevents updating the same target row twice in `UPDATE ... FROM`.
  - **Phase 1 (`Consume()`)**: For each candidate row from `source_child_tid`:
    1. Acquire `EXCLUSIVE` row lock on `(source_child_tid, old_pk_key)` and run `CheckPostLockRow(*source_child_tbl, ...)` (`READ COMMITTED` EPQ refresh & `WHERE` re-check).
    2. Evaluate `SET` assignments + `GENERATED STORED` -> fully detoasted `new_user_row` (`[0..user_col_count-1]`, stripping trailing `_rowid` on keyless tables so `dest_child` allocates a fresh `_rowid`!).
    3. Compute `dest_child_tid = dir->RouteRow(new_key_vals)` (missing partition -> `23514`).
    4. If `dest_child_tid == source_child_tid`: route to `GetOrCreateChildUpdate(source_child_tid)` (same-partition update).
    5. If `dest_child_tid != source_child_tid`:
       - Delete old row from `source_child_tid` (PK + inline indexes + `BufferDeleteRowExternalBlobs` + `FkEnforcer::RecordParentDelete` on `source_child_tid`), AND stage `(dest_child_tid, new_user_row, extra_returning_vals)` into a spillable `CrossPartitionInsertBuffer` (governed by `txn_buffer_spill_bytes` / `RootMemoryPool`).
  - **Phase 2 (`Finalize()`)**:
    1. Finalize all `child_updates_` first (flushing any same-partition vacated keys).
    2. Drain `CrossPartitionInsertBuffer`: insert each `new_user_row` into `GetOrCreateChildInsert(dest_child_tid)` (constructed with `returning_state = nullptr` and `defer_returning_finalize = true`!). Because `GetPendingStatementWriteState` distinguishes Phase-1 `DELETE` tombstones from `PUT`s, cross-partition row swaps (`p1 <-> p2`) succeed with zero spurious `23505`!
    3. For each moved row inserted, if `returning_state_ != nullptr`, `PhysicalPartitionUpdate` appends `new_user_row + extra_returning_vals` directly to `returning_state_` (handling `UPDATE ... FROM ... RETURNING` with exact column width!).
    4. Finalize all `child_inserts_` (validating deferred `FkEnforcer` checks) and call `returning_state_->MarkFinalized(rows_updated_)` once!

#### E. `PhysicalPartitionDelete` & `PhysicalLockRows`
- **`PhysicalPartitionDelete`**:
  - Groups incoming chunks by `source_child_tid`, strips `partition_id_col_slot` via zero-copy `DataChunk` column view, and forwards to lazily-cached `child_deletes_[source_child_tid]` (`defer_returning_finalize = true`, sharing `returning_state_`), sealing `returning_state_->MarkFinalized(rows_deleted_)` once in `Finalize()`.
- **`PhysicalLockRows` (`src/execution/operators/lock_rows.cpp`)**:
  - When `target.table->IsPartitionedParent()`:
    - Read `source_child_tid` from `target.partition_id_col_slot`, resolve & cache `child_tbl = catalog->GetTableById(source_child_tid)` per operator.
    - Run `CheckTableSnapshotCompatible(*child_tbl, *txn_)` and `CheckTableWriteCompatible(child_tbl->table_id, *txn_)` once per touched child.
    - Acquire row locks on `child_tbl->effective_storage_id()` and pass **`*child_tbl`** (never `parent`!) into `CheckPostLockRow` so `TRUNCATE` detection, `HasTableWritesAfter(child_tbl->table_id)`, and `child_tbl->schema_version` decoding work accurately across schema-evolved `ATTACH`ed children!

---

### 3.7 Parent-Level Aggregated Statistics (`ANALYZE` & `AUTO-ANALYZE`)

1. **Named `ANALYZE parent` (`src/server/session_utility.cpp`, `src/execution/stats/stats_analyzer.{hpp,cpp}`)**:
   - `MetadataLockPlanner` acquires `SHARE_UPDATE_EXCLUSIVE` on `parent` + all children up front.
   - Analyze every child `cid` via existing `RunTableAnalyzePass(*catalog, *txn_mgr, *child_tbl, opts)`.
   - Call **`AggregatePartitionParentStats(*catalog, *parent, child_entries)`**:
     - Skip unanalyzed (`stats == nullptr`) and empty (`row_count == 0`) children when merging `min_val` / `max_val` / `null_frac` / MCV / histograms (preventing `Value::Null()` poisoning `min_val`/`max_val` or division by zero; when `total_rows == 0`, emit clean zero-row column stats with `null_frac = 0`, `ndv = 0`).
     - Resolve each child's column stats via `child->columns[ordinal].col_id` (safe across shifted `col_id`s).
     - `row_count = sum(child.row_count)`.
     - `null_frac = weighted_sum(child.row_count * child.null_frac) / total_rows`.
     - `min_val = min(child.min_val)`, `max_val = max(child.max_val)` via `CompareNonNullPgValues`.
     - `ndv`: sum of child `ndv`s (clamped to `total_rows`) for disjoint `RANGE`/`LIST` partition key columns; independence-blended estimate for non-key / `HASH` columns.
     - Merge top-K MCVs weighted by `child.row_count / total_rows` and merge child histograms into an equi-depth global histogram (`<= kAnalyzeHistogramBuckets`).
     - Persist via `StatsManager::UpdateTableStats(parent.table_id, parent_stats)`.
2. **Bare `ANALYZE;` (`src/server/session_utility.cpp:354-420`)**:
   - Analyze all concrete tables (`!tbl->IsPartitionedParent()`) first, then re-aggregate every partitioned parent from its children's latest `TableStats`.
3. **Background `AUTO-ANALYZE` (`src/server/database.cpp:1210-1390`)**:
   - Skip `tbl->IsPartitionedParent()` in direct scan loop.
   - Collect `affected_parent_ids` for every analyzed `tbl->IsPartitionChild()`; after the batch completes, acquire `NOWAIT` `SCHEMA(ACCESS_SHARE)` + `TABLE(SHARE_UPDATE_EXCLUSIVE)` MDL on each `pid` (re-verifying parent still exists) and call `AggregatePartitionParentStats`!

---

## 4. File-Level Decomposition & Compile-Firewall Plan

| Module | New / Modified Files | Responsibilities |
|---|---|---|
| `src/txn/` | `txn.hpp`, `txn.cpp` | Add `PendingWriteKind` (`NONE`/`PUT`/`DELETE`) and `GetPendingStatementWriteState` so Phase-2 cross-partition inserts distinguish Phase-1 `DELETE` tombstones cleanly. |
| `src/plan/` | `plan_types.hpp`, `physical_plan.hpp`, `physical_plan.cpp`, `explain.cpp` | Pin `kPartitionTableIdColIdx` in `plan_types.hpp`; add `PhysicalPlanKind::PARTITION_APPEND`, `DynamicPruneClause`, `PhysicalPartitionAppendNode` (with `projected_col_indices`), `partition_id_col_slot` on DML/`LockRows`, `OperatorTelemetry` partition counters, `ForEachPhysicalNodeExpr`, and `EXPLAIN [ANALYZE]` formatting. |
| `src/binder/` | `bind_from_join.cpp`, `bind_dml.cpp`, `binder.cpp` | Remove Stage 1A `RejectPartitionedParentDirectAccess` gates on `SELECT`/`INSERT`/`UPDATE`/`DELETE`/`ANALYZE`. |
| `src/optimizer/` | **NEW** `rewrites/partition_pruning.{hpp,cpp}`; modify `logical_plan.hpp`, `logical_plan_builder.cpp`, `optimizer.cpp`, `logical_properties.cpp`, `rewrites/column_pruning.cpp`, `point_planner.cpp`, `physical/physical_optimizer.cpp`, `physical/physical_dml_lowering.cpp`, `rewrites/runtime_filter_pushdown.cpp`, `cbo/cost_model_physical.cpp` | Static pruning (`ValueDomain` + `PartitionDirectory`), post-pruning cardinality in `LogicalPropertyDeriver`, `PruneColumnsInPlan` preservation of `partition_id_binding` + child-local DELETE cols, 0/1/K lowering + ordered `RANGE` concat, Rule 2y costing in `cost_model_physical.cpp`, deduplicated `RuntimeFilterPushdown` without 2x cost double-counting, and `PointPlanner` `BoundConstExpr` partition routing. |
| `src/execution/` | **NEW** `operators/partition_append.{hpp,cpp}`, **NEW** `operators/partition_dml.{hpp,cpp}`; modify `exec_context.hpp`, `operator.hpp`, `pipeline.hpp`, `tuple_utils.hpp`, `operators/dml_operators.hpp`, `operators/insert.cpp`, `operators/update.cpp`, `operators/delete.cpp`, `operators/lock_rows.cpp`, `operators/seq_scan.cpp`, `operators/index_scan.cpp`, `operators/index_scan_internal.hpp`, `operators/multi_index_scan.cpp`, `operators/gin_index_scan.cpp`, `operators/sidecar_scan_helper.cpp`, `operators/adaptive_join.cpp`, `scan/row_store_scan_session.cpp`, `scan/columnar_scan_session.cpp`, `pipeline_builder.cpp`, `pipeline_builder_scans.cpp`, `pipeline_builder_setops_dml.cpp`, `stats/stats_analyzer.{hpp,cpp}` | `ExecCallbacks::ensure_auto_partition`, `PhysicalSink::RowsAffected()`, `defer_returning_finalize`, `InsertMovedRowNoConflict`, `ResolveProjectedColumnType` + all scan `kPartitionTableIdColIdx` sites, N-way streaming parallel `PhysicalPartitionAppendSource` (via `PipelineDriver`, recursive serial audit, `skip_auto_loop` telemetry, init-time `$1` + `RuntimeFilter` pruning), `PhysicalPartitionInsert` / `PhysicalPartitionUpdate` (two-phase cross-partition move + fresh TOAST re-encoding) / `PhysicalPartitionDelete`, `PhysicalLockRows` per-child checks/EPQ, and `AggregatePartitionParentStats`. |
| `src/server/` | `metadata_lock_planner.cpp`, `plan_cache_manager.cpp`, `copy/copy_executor.cpp`, `session_utility.cpp`, `database.cpp` | `ANALYZE` & `EXPLAIN <DML>` MDL expansion, DML FK BFS child seeding, `CollectBoundStatementTables` child expansion + `ComputePhysicalPlanShapeHash`, `COPY parent FROM/TO`, bare `ANALYZE;` & `AUTO-ANALYZE` `NOWAIT` parent re-aggregation. |

All new TUs stay well below 1,000 LOC, keeping zero new `>2,500`-LOC warnings and zero compile-firewall violations.

---

## 5. Verification & Test Plan (Stage 1B Gates)

1. **Compile Firewall & Sanitizers**:
   - `python3 scripts/check_layer_deps.py`: 0 errors, 0 SCCs, 0 new >2,500-LOC warnings (explicitly verifying Rules 2v, 2x, 2y).
   - Zero `-Wall -Wextra -Wpedantic` warnings across all new/modified files.
   - Full Stage 1B unit + integration suites passing under **default**, **ASan+UBSan**, and **TSan**.
2. **Unit Tests (`tests/unit/partition_pruning_test.cpp`)**:
   - `RANGE` single & multi-column static pruning (`=`, `<`, `<=`, `>`, `>=`, `BETWEEN`, `IN`, `OR` disjunctions, `MINVALUE`/`MAXVALUE`, `IS NULL` -> `DEFAULT`, gap-free coverage pruning `DEFAULT`, contradiction -> 0 partitions).
   - `LIST` pruning (`=`, `IN`, `IS NULL` -> NULL bucket vs `DEFAULT`, `<>`, range filters over finite list values).
   - `HASH` pruning (single & multi-column equality / finite `IN` Cartesian routing vs non-equality keeping all).
   - Plan degeneration assertions: 0 -> empty `PhysicalValues`, 1 -> direct `PhysicalSeqScan`/`PhysicalIndexScan` (zero `PARTITION_APPEND`), K -> `PhysicalPartitionAppendNode`, ordered `RANGE` sort elimination, deduplicated composite `RuntimeFilter` build count (`== 1`).
   - `PointPlanner` partition routing (`BoundConstExpr` `SELECT` / `INSERT` / `UPDATE` / `DELETE` fast path vs `nullptr` fallback on `BoundParamExpr` or partition-key-modifying `UPDATE`).
3. **Integration Tests (`tests/integration/partition_execution_dml_test.cpp`)**:
   - **Static + Dynamic Pruning (`EXPLAIN (ANALYZE)`)**: verify `Partitions: total=... pruned_static=... pruned_dynamic=...` and pruned child `loops=0` for literals, `PREPARE`/`EXECUTE` under BOTH `plan_cache_mode = auto` and `force_generic_plan`, and `HashJoin` `RuntimeFilter` whole-partition skipping (across `RANGE`, `LIST`, `HASH` + `DEFAULT`).
   - **Heterogeneous Per-Partition Access Paths & Shifted `col_id`s**: parent with `ATTACH`ed child (shifted `col_id`s after `DROP/ADD COLUMN`), one child with `columnar_replica = on` (PAX) and one child with `ROW_ROCKSDB` + linked B-Tree/BM25/GIN index -> verify exact query results and `EXPLAIN ANALYZE`.
   - **Parallel Partitioned Scans + Streaming `LIMIT` Early Stop**: multi-partition `SELECT ... LIMIT 5`, parallel `HashAgg` / `HashJoin`, and `ORDER BY part_key` sort elimination on `RANGE` partitions.
   - **Parent DML & `COPY`**:
     - `INSERT INTO parent` (single-row, multi-row, `INSERT ... SELECT`, parent-owned `IDENTITY`, `GENERATED STORED`, `RETURNING`, `DEFAULT` routing, unroutable `23514`).
     - `INSERT INTO parent ... ON CONFLICT DO NOTHING` and `ON CONFLICT DO UPDATE` (same-partition and **cross-partition key move** verifying `23505` on destination conflict, `21000` on same-statement double-affect, TOAST preservation, and `RETURNING`).
     - `UPDATE parent` (same-partition, **cross-partition row movement**, **swapping two rows across `p1 <-> p2` in one statement** without spurious `23505`, **large >4 KiB TOAST columns moved across partitions + `DROP TABLE source_child` proving zero dangling blob pointers**, `UPDATE ... FROM ... RETURNING`, Halloween safety with `SET val = val + 1`, `READ COMMITTED` concurrent EPQ, `REPEATABLE READ` / `SERIALIZABLE` SSI conflict, outgoing FK & child-incoming FK checks, keyless `_rowid` table cross-partition move).
     - `DELETE FROM parent` (with pruning, child-local extra index & child-local incoming FK, `DELETE ... USING`, `RETURNING`).
     - `SELECT ... FOR UPDATE / FOR SHARE [SKIP LOCKED | NOWAIT]` across multiple partitions (including schema-evolved `ATTACH`ed child + `JOIN`).
     - `COPY parent FROM` & `COPY parent TO` (mixed-partition CSV/JSONL bulk load + export).
   - **`ANALYZE parent`, Bare `ANALYZE;`, `PlanCache` Invalidation, `EXPLAIN ANALYZE <DML>` MDL & Concurrency (TSan)**:
     - `ANALYZE parent` (including empty + unanalyzed children) updates parent `TableStats` and feeds CBO; child-local `ALTER TABLE child SET (columnar_replica = on)` / `CREATE INDEX ON child` / `TRUNCATE child` / `ANALYZE child` invalidates cached `PreparedStatement` on `parent`; `EXPLAIN ANALYZE INSERT/UPDATE/DELETE parent` acquires child MDL cleanly; TSan concurrent parallel partitioned scans + cross-partition `UPDATE` + sibling DDL with zero races or deadlocks.

---

## 6. What Is Left to the Stage 1B Implementation Plan
- Exact internal helper layout inside `partition_pruning.cpp`, `partition_append.cpp`, and `partition_dml.cpp`.
- Exact `EXPLAIN` line formatting details for child branch headers inside `PhysicalPartitionAppendNode`.
- Exact MCV/histogram merge bin math constants inside `AggregatePartitionParentStats`.
