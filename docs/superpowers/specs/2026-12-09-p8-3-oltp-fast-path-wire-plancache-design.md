# Phase 8 Stage 8.3 Design Spec: OLTP `PointExecutor` Fast Path, Wire Buffering & Per-Table PlanCache

- **Date**: 2026-12-09
- **Status**: Draft (Pending Review & Approval)
- **Parent Roadmap**: [2026-12-08-phase8-htap-dual-engine-roadmap.md](2026-12-08-phase8-htap-dual-engine-roadmap.md)
- **Targets**: `D3` (eliminate OLTP per-query CPU, memory-allocation, redundant `DB::Get`, plan-cache invalidation, and wire-syscall overhead without introducing duplicate DML execution paths)
- **Predecessor**: Stage 8.2 (`92c35ac`)
- **Successor**: Stage 8.4 (Pipelined Commit Engine, Async `ChangeStream`, Large-Txn Pre-Write & Lock/SSI Scaling)

---

## 1. Intent, Goals, Non-Goals & Anti-Goals

### Intent
Even with clean memory/storage isolation (Stage 8.1) and cooperative MLFQ scheduling (Stage 8.2), single-row OLTP latency and throughput in RockSQL still suffer from five structural hot-path inefficiencies:
1. **Heavyweight Analytical Pipeline & Optimizer Overhead on 1-Row OLTP**: Every single-row PK/unique-index `SELECT` and single-row DML (`INSERT VALUES`, point `UPDATE`, point `DELETE`) walks through `LogicalPlanner`, 4-stage RBO/CBO `Optimizer`, `PhysicalOptimizer` (even lowering Candidate 1 `SeqScan+Filter` before discarding it for PK lookup, and repeating `CollectPlanFeatures` walks), `PipelineBuilder`, `PipelineDriver`, `DataChunk` (allocating 2048-row vectors + `4 KiB StringHeap` per `TEXT` column), and `QueryResultSink`.
2. **2× `RocksEngine::GetAtTimestamp` on Uncontended OLTP Writes**: `CheckPostLockRow` (`src/execution/operators/lock_rows.cpp:140`) unconditionally calls `txn->GetLatestCommittedRow(logical_key)` — which always performs a `RocksEngine::GetAtTimestamp` probe before checking `visible_ts <= read_ts_` — even when `txn->VisibleTs() <= txn->read_ts()` or `!txn->HasTableWritesAfter(table.table_id)` proves no concurrent write occurred since snapshot creation.
3. **Global `ddl_epoch` Plan-Cache Avalanche, Unbounded Prepared Cache & `LIMIT $1` Misses**: `PlanCacheManager` invalidates every cached plan across every session on global `catalog->ddl_epoch()` (so OLAP temp/staging table DDL flushes all OLTP prepared plans); `Session::prepared_statements_` has no bounded LRU plan-cache eviction; `INSERT VALUES` runs 5 custom warmups and invalidates on `AUTO-ANALYZE`; `EstimateLimitCostT` falls back to 100% full scan cost for parameterized `LIMIT $1`; and `Binder` re-invokes `libpg_query` `Parser::ParseExpr` on every table `CHECK` / `DEFAULT` SQL string on every DML/SELECT bind.
4. **Unbuffered Wire Syscalls & Multi-Hop Extended Query Dispatch**: `wire_async::ReadMessage` performs 3 separate `async_read` syscalls per PG message (`1B type`, `4B len`, `body`), every backend frame (`'2'`, `'T'`, `'D'`, `'C'`, `'Z'`) issues a separate `async_write`, and pipelined `Bind + Execute + Sync` pays 3 separate `CooperativeScheduler` hops (~12 syscalls + 3 scheduler hops per 1-row OLTP query).
5. **Redundant Per-Execute MDL Extraction & View Expansion**: Every prepared OLTP execution re-runs `ExtractMdlTargets` + `ExpandViewReadClosure` + `AppendSchemaShareMdlForObjects` even when referenced tables/views have not changed schema epoch.

### Goals
1. **Zero-Pipeline Point `SELECT` + Single-Path DML Bypass (`Approach 1Y`, Zero Parallel DML Code)**:
   - Introduce binder-free `PointPlan` (`src/planner/point_plan.hpp` in `rocksql_physical_plan`) + `PointPlanner` (`src/optimizer/point_planner.{hpp,cpp}` in `rocksql_optimizer`) + thin `PointExecutor` (`src/execution/point_executor.{hpp,cpp}` in `rocksql_execution`) for single-table PK or unique-index equality `SELECT` (supporting `IS NULL`, `<>`, `CAST`, simple residual filters, `LIMIT`/`OFFSET`, direct `txn->Get()` + `RowCodec` projected decode + direct `ResultBatchSink::ConsumeSingleRow` emission with zero `PipelineBuilder`/`DataChunk`/`4 KiB StringHeap`).
   - Bypass `LogicalPlanner` + 4-stage `Optimizer` + `PhysicalOptimizer` directly into a minimal 2-node `PhysicalPlanNode` for single-table `INSERT VALUES` and PK/unique-index equality `UPDATE`/`DELETE`, executing on the **single existing** `PhysicalInsert`/`PhysicalUpdate`/`PhysicalDelete` operators (ZERO duplicate `FK`/`CHECK`/`UNIQUE`/index/EPQ/SSI DML code!).
   - Optimize existing DML & runtime paths in-place: O(1) `CheckPostLockRow` short-circuit (`visible_ts <= read_ts_ || !HasTableWritesAfter(table_id)`), adaptive `StringHeap` initial block size (`256 B` for small-capacity vectors `<= 16`), `PhysicalValues` small-batch `PreferredBatchCapacity()`, `PhysicalSeqScan::SupportsParallel()` `min_parallel_rows` gate, `LowerGetLeaf` PK short-circuit skipping Candidate 1 `SeqScan+Filter` lowering, and dirty-flag deduplication of `CollectPlanFeatures` walks.
2. **Per-Table Versioned `PlanCache`, Bounded LRU & Pre-Parsed Constraint AST Cache (`Approach 2A`)**:
   - Track per-table and per-view `uint64_t schema_epoch` in `CatalogStore`; validate cached plans & cached MDL targets in O(1) (1-atomic-load fast path when `ddl_epoch` unchanged; per-object `(id -> schema_epoch)` + unqualified-name resolution fallback when unrelated DDL occurs so OLAP staging table DDL causes **zero** OLTP plan invalidations).
   - Bound per-session cached plan payloads with LRU eviction (default `256` cached plans / `8 MiB` budget) while preserving named `PreparedStatement` metadata so `EXECUTE <name>` never fails with `26000`.
   - Fix `EstimateLimitCostT` dynamic `LIMIT $1` cost proration (`10%` default fetch fraction) so paginated OLTP adopts Generic Plans; cache `INSERT VALUES` immediately (0 custom warmups, immune to `AUTO-ANALYZE` stats bumps).
   - Add bounded thread-safe `ParsedExprCache` (`expr_sql -> std::shared_ptr<const ast::Expr>`) in `rocksql_binder` eliminating repeated `libpg_query` `Parser::ParseExpr` calls on `CHECK`/`DEFAULT` expressions without violating the `rocksql_catalog` DAG boundary.
3. **Unified `BufferedAsyncStream`, Fused `Bind + [Describe] + Execute + Sync` & Cached MDL Targets (`Approach 2A`)**:
   - Replace raw unbuffered `AsyncStream` read/write helpers in `src/server/wire/` with per-connection `BufferedAsyncStream` (`8 KiB` read buffer + `8 KiB` write buffer with PostgreSQL `pq_flush()` semantics and `TCP_NODELAY`) — single wire I/O path.
   - Fuse buffered pipelined `Bind + [Describe('P')] + Execute(max_rows=0) + Sync` into **1 single `CooperativeScheduler` hop** and **1 single `async_write` syscall**.
   - Cache canonicalized statement MDL targets per prepared statement validated via per-table `schema_epoch`.

### Non-Goals
- No second DML execution engine duplicating `PhysicalInsert`/`PhysicalUpdate`/`PhysicalDelete` (`FK`, `CHECK`, `ON CONFLICT`, Halloween, EPQ, secondary indexes).
- No `TxnManager` commit pipeline or `ChangeStream` rewrite (Stage 8.4).
- No `LockManager` fast-path weak locks or `SequenceManager` sharding (Stage 8.4).
- No `TableStats` `shared_ptr` or SST random sampling rewrite (Stage 8.5).
- No columnar PAX replica engine (Stage 8.6).

### Anti-Goals
- Duplicating `FK`/`CHECK`/secondary-index/EPQ/SSI mutation logic between `PointExecutor` and `PhysicalInsert`/`PhysicalUpdate`/`PhysicalDelete`.
- Retaining an unbuffered legacy wire read/write path alongside `BufferedAsyncStream`.
- Adding `rocksql_catalog -> rocksql_parser` or `rocksql_execution -> rocksql_binder/parser` dependencies (must stay 14-library acyclic DAG, `0` SCCs).
- Breaking `EXPLAIN` / `EXPLAIN ANALYZE` output formatting or silently dropping named prepared statements (`26000`) under LRU eviction.

---

## 2. Approaches Considered & Selected Approach

| Axis | Approach | Summary & Tradeoffs | Decision |
| :--- | :--- | :--- | :---: |
| **Point Fast Path** | **Approach 1Y — Thin `PointExecutor` for Point `SELECT` + Direct Optimizer Bypass & In-Place Slimming for Single `PhysicalDML`** | Point `SELECT` bypasses Optimizer + Pipeline + `DataChunk` (~200 lines direct `txn->Get()` -> `RowCodec` -> `ResultBatchSink::ConsumeSingleRow`). Point `INSERT`/`UPDATE`/`DELETE` bypass 4-stage OLAP Optimizer directly into a 2-node `PhysicalPlanNode` and execute on the **single** `PhysicalInsert`/`Update`/`Delete` operators slimmed via O(1) `CheckPostLockRow`, adaptive `StringHeap`, and `PreferredBatchCapacity()`. Zero duplicated DML logic; Stage 8.4/8.6 attach to one write path. | **Selected** |
| **Point Fast Path** | **Approach 1A — Full `PointExecutor` Re-Implementing DML** | Faster by ~1-2 μs on 1-row writes, but duplicates 3,000 lines of `FK`/`CHECK`/`UNIQUE`/index/EPQ/SSI DML logic in a parallel write engine. Violates zero-dual-path discipline. | Rejected |
| **Point Fast Path** | **Approach 1X — Refactor `insert`/`update`/`delete` into Shared Single-Row Primitives** | Zero duplication, but requires high-risk refactoring across 3,000 lines of `ON CONFLICT`/Halloween/`UPDATE FROM`/`DELETE USING` code for ~1-2 μs marginal gain over 1Y. | Rejected |
| **PlanCache & Wire** | **Approach 2A — Per-Table `schema_epoch` + Name-Shadow Check + `BufferedAsyncStream` + Fused `Bind+[Describe]+Execute+Sync`** | True zero-invalidation immunity against unrelated OLAP staging DDL in the same schema (`public`), plus 1 `async_read` + 1 scheduler hop + 1 `async_write` for pipelined Extended Query OLTP. Zero parallel components (replaces global `ddl_epoch` check and unbuffered I/O in-place). | **Selected** |
| **PlanCache & Wire** | **Approach 2B — Schema-Level Invalidation + Buffering Without Hop Fusion** | Simpler, but `CREATE/DROP TABLE tmp_olap` in `public` still invalidates `public.t_oltp` plans and Extended Query still pays 3 scheduler hops. | Rejected |

---

## 3. Detailed Architecture & Component Design

### 3.1 Zero-Pipeline Point `SELECT` (`PointPlan` & `PointExecutor`) & Direct Point DML Bypass

#### Binder-Free `PointPlan` IR (`src/planner/point_plan.hpp` in `rocksql_physical_plan`)
Lives in `rocksql_physical_plan` (same layer as `PhysicalPlanNode` & `PhysicalExpr`; zero `binder/` or `parser/` includes):
- `struct PointPlan`:
  - `std::shared_ptr<const TableCatalogEntry> table;`
  - `std::optional<IndexCatalogEntry> unique_index;` (`std::nullopt` = primary key lookup; set = unique secondary index lookup!)
  - `bool is_covering = false;` (true when all needed columns reside in `unique_index` key/include columns — skips base-table `txn->Get()` completely!)
  - `std::vector<std::unique_ptr<PhysicalExpr>> key_exprs;` (ordered 1:1 with PK columns or `unique_index->key_columns`, each constant or `$p` / cast-of-param/const)
  - `std::vector<uint32_t> needed_col_indices;` (deduplicated base-table column indices required by `residual_filter` + `select_exprs`, enabling minimal projected-offset `RowCodec` decode!)
  - `std::unique_ptr<PhysicalExpr> residual_filter;` (optional residual `WHERE` conjuncts beyond equality keys — supports `IS NULL`, `<>`, `CAST`, arithmetic, comparisons, etc.)
  - `std::vector<std::unique_ptr<PhysicalExpr>> select_exprs;` (output projection expressions referencing `needed_col_indices` slots `0..needed-1`)
  - `std::vector<ColumnSchema> output_schema;`
  - `std::unique_ptr<PhysicalExpr> limit_expr;` / `std::unique_ptr<PhysicalExpr> offset_expr;` (optional `LIMIT`/`OFFSET`)
  - `uint64_t estimated_cost_micros = 1;` (for `PreparedStatementStats` reporting)
  - Note: `SELECT ... FOR UPDATE / FOR SHARE` stays on the standard `PhysicalIndexScan -> PhysicalLockRows` path (already bypassed via direct point planning if desired) so row-locking + EPQ re-evaluation has only one implementation!

#### `PointPlanner` (`src/optimizer/point_planner.{hpp,cpp}` in `rocksql_optimizer`)
1. **`TryBuildPointSelectPlan(const BoundStatement& bound, const OptimizerContext& opt_ctx) -> Result<std::unique_ptr<PointPlan>>`** (returns `nullptr` if not eligible):
   - Eligibility: `BoundSelect` on a single `BASE_TABLE` (`!table->has_hidden_rowid`), no CTEs, no `SET_OP`, no `DISTINCT`, no `GROUP BY` / aggregates / windows / `HAVING`, no `FOR UPDATE`/`FOR SHARE`, no `SUBQUERY` anywhere in `WHERE`/`SELECT`/`LIMIT`/`OFFSET`, `toggles.enable_indexscan == true`.
   - Matches top-level `AND` conjuncts against either:
     - Full explicit `PRIMARY KEY` equality (`pk_col = expr` where `expr` contains no column refs, no subqueries, and is non-volatile — e.g. `CONSTANT`, `PARAM`, `CAST(PARAM)`!), OR
     - Any non-partial `UNIQUE` secondary index visible at `opt_ctx.snapshot_read_ts` (`idx.created_commit_ts <= snapshot_read_ts`) with full key-column equality (note: `NULL` key values return 0 rows cleanly since SQL `col = NULL` is UNKNOWN!).
   - Remaining `AND` conjuncts (e.g., `status <> 'deleted'`, `deleted_at IS NULL`, `amount > $2`) are lowered directly via `LowerBoundExprToPhysical` into `residual_filter`!
   - `ORDER BY` is allowed and elided (a unique point lookup returns at most 1 row, so any `ORDER BY` is trivially satisfied!).
   - Bypasses `LogicalPlanner`, 4-stage `Optimizer`, and `PhysicalOptimizer` completely!
2. **`TryBuildPointDmlPhysicalPlan(const BoundStatement& bound, const OptimizerContext& opt_ctx) -> Result<std::unique_ptr<PhysicalPlanNode>>`** (returns `nullptr` if not eligible):
   - **`INSERT ... VALUES`**: Single-table `BoundInsert` with `source_select == nullptr`, no CTEs, no `ON CONFLICT`, no subqueries in values/RETURNING. Emits `PhysicalValuesNode -> PhysicalInsertNode` (plus `PhysicalProjectionNode` if `RETURNING` present) directly — skipping `LogicalPlanner` + 4-stage `Optimizer` + `PhysicalOptimizer`!
   - **Point `UPDATE` / `DELETE`** (*Architect's Call — Unified PK & Unique-Index DML Matching*): Single-table `BoundUpdate` (no `FROM`, no CTEs, no subqueries) / `BoundDelete` (no `USING`, no CTEs, no subqueries) with full explicit `PRIMARY KEY` **or** snapshot-visible non-partial `UNIQUE` secondary index equality in `WHERE` (reusing the **exact same** `MatchUniquePointKey()` helper as `TryBuildPointSelectPlan` — zero duplicated key-matching logic!) and `toggles.enable_indexscan == true`. Emits a non-covering `PhysicalIndexScanNode` (single-key PK or unique-index point spec, outputting full table width `[0..columns.size()-1]` as required by `PhysicalUpdate`/`PhysicalDelete`) -> optional `PhysicalFilterNode (residual)` -> `PhysicalUpdateNode` / `PhysicalDeleteNode` (plus `RETURNING` projection if present) directly — skipping `LogicalPlanner` + 4-stage `Optimizer` + `PhysicalOptimizer` while executing on the **single** `PhysicalUpdate`/`PhysicalDelete` operator!
   - Note: `EXPLAIN` / `EXPLAIN ANALYZE` continues to call `session_detail::BuildPhysicalPlan()` directly so 100% of existing `EXPLAIN` plans and telemetry tests remain unchanged.

#### Thin Zero-Pipeline `PointExecutor` (`src/execution/point_executor.{hpp,cpp}` in `rocksql_execution`)
- Entry point:
  ```cpp
  Result<uint64_t> ExecutePointSelect(
      const PointPlan& plan, Transaction* txn, const ExecContext& exec_ctx,
      ResultBatchSink* sink, std::vector<std::vector<Value>>* out_rows);
  ```
- Execution steps (zero `PipelineBuilder`, zero `PipelineDriver`, zero `DataChunk`, zero `QueryMemoryPool`, zero `4 KiB StringHeap`!):
  1. Check `exec_ctx.CheckCancelled()`.
  2. Evaluate `limit_expr` / `offset_expr` (if present): reject negative values (`2201W` / `2201X` matching `PhysicalLimit`), short-circuit returning `0` rows immediately when `limit == 0 || offset >= 1` (since a unique point lookup produces `<= 1` row!).
  3. Evaluate `key_exprs` using lightweight single-row scalar evaluator (`EvalScalarExpr` — zero-allocation switch over `CONSTANT`, `PARAM`, `CAST`, `IS NULL`, `IS NOT NULL`, `BINARY`, `UNARY`, `BOOL`, `COLUMN_REF`; falls back seamlessly to a stack-local 1-row `ExpressionExecutor::Evaluate` only for complex functions/JSONB/ARRAY/STRUCT/regexes so we NEVER duplicate function kernels!). If any key evaluates to `SQL NULL`, return `0` rows immediately!
  4. **Storage Lookup + Exact MVCC/SSI Parity**:
     - If `plan.unique_index == std::nullopt` (PK lookup):
       - Encode `pk_key = KeyCodec::EncodeTableLogicalKey(table->table_id, key_vals)`.
       - Call `txn->Get(pk_key)` (automatically handles `TxnWriteBuffer` RYOW, `SsiManager` point `SIRead` recording in `SERIALIZABLE` mode, and `RocksEngine::GetAtTimestamp` with `kOltpScanReadOptions`!).
       - If absent -> return `0` rows.
       - Decode ONLY `plan.needed_col_indices` via `DecodeTableRow(*table, raw_value, needed_types, plan.needed_col_indices)` (projected-offset decode!).
     - If `plan.unique_index.has_value()` (unique secondary index lookup):
       - Encode `idx_key` using `KeyCodec::EncodeUniqueIndexLogicalKey(...)` (same exact encoding as `PhysicalIndexScan::GetDataPointLookups`!).
       - Call `txn->Get(idx_key)` (records SSI point lock on index key and reads RYOW/RocksDB!). If absent -> return `0` rows.
       - If `plan.is_covering`: decode needed columns directly from index key + index payload!
       - Else: extract PK bytes from index payload, construct `pk_key`, call `txn->Get(pk_key)` and decode ONLY `plan.needed_col_indices`!
  5. Evaluate `plan.residual_filter` (if present): if `false` or `NULL`, return `0` rows.
  6. Evaluate `plan.select_exprs` into a small stack-reserved `std::vector<Value>` (reused buffer / `out_row`).
  7. Emit the single row:
     - If `sink != nullptr`: call new `ResultBatchSink::ConsumeSingleRow(std::span<const Value> row, const TimeZoneSpec* tz)` (in `PgWireBatchSink`, encodes directly into `PacketBuffer` via `AppendDataRow(&pkt_, row, tz)` — **ZERO `DataChunk` and ZERO `4 KiB StringHeap`!**).
     - Else append to `*out_rows`.
  8. Return `1` row!
- **Session Integration (`src/server/session.cpp`, `src/server/session_streaming.cpp`, `src/server/session_extended.cpp`)**:
  - `PreparedExecutionPlan` holds `std::shared_ptr<const PointPlan> point_plan` (non-null for Point `SELECT`) OR `std::shared_ptr<const PhysicalPlanNode> physical_plan`.
  - When `plan.point_plan != nullptr`:
    - Embedded `Session::Execute` / `ExecutePlanInTxn` invokes `ExecutePointSelect(..., /*sink=*/nullptr, &res.rows)` directly!
    - Wire `Session::ExecuteSimpleQueryFirstStep` and `Session::ExecutePortalWithSink` invoke `ExecutePointSelect(..., &sink, nullptr)` directly — emitting `'D'` + `'C'` in a single step with zero `StreamingQueryState` / `PipelineExecutor` / `DataChunk` allocation!

---

### 3.2 In-Place DML, Runtime & Optimizer Hot-Path Hardening (Single Path)

1. **O(1) `CheckPostLockRow` Short-Circuit (`src/execution/operators/lock_rows.cpp`, `src/txn/txn.hpp`)**:
   - Add `[[nodiscard]] uint64_t VisibleTs() const noexcept` on `Transaction` returning `watermark_ ? watermark_->VisibleTs() : std::numeric_limits<uint64_t>::max()`.
   - In `detail::CheckPostLockRow` (immediately after `txn->HasLocalWrite(logical_key)`):
     ```cpp
     // Fast O(1) conflict-free short-circuit: the upstream scan already
     // confirmed this row was live at `txn->read_ts()`. If no transaction has
     // published any commit after `read_ts_` (or none touched `table.table_id`),
     // this row cannot have been modified concurrently since our snapshot —
     // skip the redundant `RocksEngine::GetAtTimestamp` probe completely.
     if (txn->VisibleTs() <= txn->read_ts() ||
         !txn->HasTableWritesAfter(table.table_id)) {
       return PostLockCheckResult{PostLockCheckAction::KEEP_ORIGINAL, 0, {}};
     }
     ```
   - Correctness proof:
     - `CheckPostLockRow` is called **strictly after** acquiring an `EXCLUSIVE` (or `SHARE`) row lock on `logical_key` AND only for rows already read live at `txn->read_ts()`.
     - Any concurrent transaction that modified `logical_key` and released its row lock MUST have completed `watermark_->Complete(commit_ts)` AND recorded `table_write_ts_tracker_->RecordWrite(table.table_id, commit_ts)` strictly **before** releasing its row locks in `TxnManager::Commit()`.
     - Therefore, if `txn->VisibleTs() <= txn->read_ts()` OR `!txn->HasTableWritesAfter(table.table_id)` holds *after* we acquire the row lock, it is mathematically impossible for any newer committed version of `logical_key` to exist!
     - Result: **eliminates 1 full `RocksEngine::GetAtTimestamp` on every uncontended `UPDATE`, `DELETE`, and `SELECT FOR UPDATE/SHARE`!**
   - Note: `Transaction::GetLatestCommittedRow(logical_key)` itself keeps its existing full lookup semantics for callers like `INSERT` duplicate-key checks and `FkEnforcer` (which check existence of keys that were *not* necessarily read from the upstream scan at `read_ts_`).
2. **Adaptive `StringHeap` & Small-Batch `PhysicalValues` (`src/runtime/vector.{hpp,cpp}`, `src/execution/operators/values.cpp`)**:
   - Add `size_t initial_block_size_ = kDefaultBlockSize;` to `StringHeap` (`kSmallBlockSize = 256` when `Vector` capacity `<= 16`, doubling up to `kDefaultBlockSize = 4096` if more strings arrive).
   - Override `PhysicalValues::PreferredBatchCapacity()` to return `std::clamp<size_t>(rows_.size(), 1u, kStandardVectorSize)` when `rows_.size() <= 16` so 1-row `INSERT VALUES` allocates a 1-row `DataChunk` instead of 2048-row buffers + 4 KiB arenas!
3. **Optimizer & Parallel Scan Hot-Path Cleanups**:
   - **`PhysicalSeqScan::SupportsParallel()` `min_parallel_rows` Gate (`src/execution/operators/scan_operators.hpp`, `src/execution/pipeline_builder.cpp`)**:
     - Store `double estimated_rows` and `double min_parallel_rows` (from `exec_ctx->config.min_parallel_rows`, default `4096.0`) on `PhysicalSeqScan`. When `has_table_stats` is true and `estimated_rows < min_parallel_rows`, `SupportsParallel()` returns `false` so small-table OLTP scans never enter parallel setup/dispatch (preserving parallel scan behavior on unanalyzed tables or when tests explicitly set `min_parallel_rows = 0`!).
   - **`LowerGetLeaf` PK Point-Lookup Short-Circuit (`src/optimizer/physical_optimizer.cpp`)**:
     - When `toggles.enable_indexscan && enclosing_filter != nullptr && filter_pred != nullptr`, evaluate filter index candidates FIRST; if a single-key PK point lookup wins unconditionally (and satisfies `required_order`, which any `<= 1`-row point lookup trivially does!), return it immediately WITHOUT building Candidate 1 (`PhysicalSeqScanNode` + lowering `enclosing_filter` into `PhysicalFilterNode`)!
   - **Deduplicate `CollectPlanFeatures` Walks (`src/optimizer/optimizer.cpp`)**:
     - Replace unconditional repeated `CollectPlanFeatures(plan.get())` calls across passes with dirty-flag tracking (only recompute `feat` when a preceding pass actually mutated `plan`!).

---

### 3.3 Per-Table Versioned `PlanCache`, Bounded LRU, `LIMIT $1` Cost Calibration & `ParsedExprCache`

#### Per-Table & Per-View `schema_epoch` in `CatalogStore` (`src/catalog/catalog_types.hpp`, `src/catalog/catalog_store.{hpp,cpp}`, `src/catalog/catalog.{hpp,cpp}`)
- Add `uint64_t schema_epoch = 0;` (transient in-memory monotonic counter, excluded from `operator==` / protobuf persistence) on `TableCatalogEntry` and `ViewCatalogEntry` — OR even cleaner and keeping `TableCatalogEntry` value-equality 100% untouched: store `ankerl::unordered_dense::map<uint32_t, uint64_t> table_schema_epochs` and `view_schema_epochs` inside `CatalogSnapshot` (`src/catalog/catalog_store.hpp`)!
  - **Why `CatalogSnapshot` maps are strictly superior**:
    - Zero changes to `TableCatalogEntry::operator==` / `ViewCatalogEntry::operator==` / protobuf serialization!
    - On every DDL commit (`CatalogStore::ValidateStageAndCommitDdl`), copy-on-write increment `table_schema_epochs[tid]` ONLY for tables whose definition/indexes/constraints/FKs actually changed (using `TxnDdlJournal` changed table/view IDs — `CREATE TABLE t_staging` only inserts `t_staging`, leaving `t_oltp`'s `schema_epoch` untouched!).
    - Expose O(1) accessors on `Catalog` & `CatalogView`:
      - `uint64_t GetTableSchemaEpoch(uint32_t table_id) const noexcept;` (`0` if dropped/absent)
      - `uint64_t GetViewSchemaEpoch(uint32_t view_id) const noexcept;` (`0` if dropped/absent)
      - `uint64_t schema_ddl_epoch() const noexcept;` (bumps ONLY on `CREATE/DROP/ALTER SCHEMA`, rarely changes)
- **Dependency Fingerprint (`PlanDependencySet`) on `CachedGenericPlan`, `PlanCacheState::CachedParseBind`, and Cached MDL Targets**:
  ```cpp
  struct TableEpochDep {
    uint32_t table_id = 0;
    uint64_t schema_epoch = 0;
  };
  struct ViewEpochDep {
    uint32_t view_id = 0;
    uint64_t schema_epoch = 0;
  };
  struct UnqualifiedNameDep {
    std::string rel_name;
    std::string resolved_schema;
    uint32_t resolved_id = 0;
    bool is_view = false;
  };
  struct PlanDependencySet {
    uint64_t validated_ddl_epoch = 0;  // Fast-path skip when global ddl_epoch unchanged
    uint64_t schema_ddl_epoch = 0;
    std::vector<TableEpochDep> tables;
    std::vector<ViewEpochDep> views;
    std::vector<UnqualifiedNameDep> unqualified_names;
  };
  ```
  - **Validation (`ValidateDependencies(const CatalogView& cat, PlanDependencySet* deps)`)**:
    1. **1-atomic-load fast path**: If `cat.ddl_epoch() == deps->validated_ddl_epoch`, return `true` immediately!
    2. **Per-object fallback** (when unrelated DDL bumped `ddl_epoch`, e.g. OLAP `CREATE/DROP TABLE staging_xyz`):
       - Check `cat.schema_ddl_epoch() == deps->schema_ddl_epoch`.
       - For every `TableEpochDep`: check `cat.GetTableSchemaEpoch(dep.table_id) == dep.schema_epoch && dep.schema_epoch != 0`.
       - For every `ViewEpochDep`: check `cat.GetViewSchemaEpoch(dep.view_id) == dep.schema_epoch && dep.schema_epoch != 0`.
       - For every `UnqualifiedNameDep`: call `cat.ResolveRelation("", dep.rel_name)` and verify `(schema_name, id, is_view)` still matches (catching `CREATE TABLE` shadowing an unqualified name in an earlier `search_path` schema!).
       - If all pass: update `deps->validated_ddl_epoch = cat.ddl_epoch()` and return `true` (**ZERO invalidation!**).

#### Bounded LRU Plan-Cache Eviction on `Session` (`src/server/session.hpp`, `src/server/session_extended.cpp`, `src/server/plan_cache_manager.hpp`)
- Keep `Session::prepared_statements_` metadata lightweight (`sql`, `param_oids`, `param_types`, `output_schema`, `stmt_ast`) so `EXECUTE <named_stmt>` NEVER fails with `26000 invalid_sql_statement_name`!
- Track a session-wide LRU list (`std::list<std::string> plan_cache_lru_`) of prepared statements that currently hold compiled plan payloads (`generic_plan`, `point_plan`, `psp_variants`, `cached_stmt_mdl_targets`), together with estimated cached bytes (`plan_cache_bytes_`).
- **Caps** (configurable on `DbConfig` with safe defaults):
  - `max_cached_plans_per_session = 256`
  - `max_plan_cache_bytes_per_session = 8 MiB`
- Whenever a statement populates or hits its compiled plan cache, splice it to the MRU front of `plan_cache_lru_`. When either cap is exceeded, call `PlanCacheState::EvictCachedPlans()` on the LRU back entries (freeing `generic_plan`, `point_plan`, `psp_variants`, `cached_parse_bind`, `cached_stmt_mdl_targets` and decrementing `plan_cache_bytes_`, while keeping `PreparedStatement` metadata and cumulative stats intact!).

#### `LIMIT $1` Cost Calibration, `PointPlanner` Zero-Warmup Dispatch & `FORCE_CUSTOM_PLAN` Policy
- **`EstimateLimitCostT` (`src/optimizer/cost_model_logical.cpp:185-217`)**:
  - When `limit_expr != nullptr && !const_limit.has_value()` (parameterized `LIMIT $1`): instead of returning full `child_est.cost` (`fetch_frac = 1.0`), compute `const double fetch_frac = (child_est.rows > 0.0) ? std::clamp(std::max(10.0, child_est.rows * 0.10) / child_est.rows, 0.0, 1.0) : 1.0;` (and similarly `0.0` offset frac when `offset_expr == nullptr`, or `0.05` when parameterized `OFFSET $2`), matching PostgreSQL's `0.10` parameterized-LIMIT heuristic so Generic Plans win over Custom Plans after warmup!
- **`PointPlanner` Supersedes `IsGuaranteedUniquePkPointLookup` (`PlanCacheManager::PreparePlan`, *Architect's Call*)**:
  - Because every `PointPlan` (PK or unique-index point `SELECT`) and `PointDML` (`INSERT VALUES`, PK or unique-index `UPDATE`/`DELETE`) returns `<= 1` row per key or inserts literal values, its optimal plan shape is strictly invariant to parameter values, MCV skew on residual columns, and `ANALYZE` statistics.
  - Therefore, delete the local `IsGuaranteedUniquePkPointLookup()` helper in `src/server/plan_cache_manager.cpp` (zero duplicate point-recognition logic!).
  - Under `PlanCacheMode::AUTO` and `PlanCacheMode::FORCE_GENERIC_PLAN`:
    1. On `generic_plan` cache hit (validated via `PlanDependencySet` + `txn->read_ts() >= max_meta_created_commit_ts`), return the cached `point_plan` or `physical_plan` immediately.
    2. On cache miss, after binding once, run `PointPlanner::TryBuildPointSelectPlan` / `TryBuildPointDmlPhysicalPlan` **AHEAD of `PspDispatcher` and `kCustomPlanWarmupCount`**.
    3. If `PointPlanner` succeeds: cache immediately on execution #1 (**0 custom warmups**, `psp_enabled_for_stmt = false`, empty `table_stats_versions` so `AUTO-ANALYZE` never invalidates `PointPlan`/`PointDML` entries, while propagating `unique_index->created_commit_ts` and table metadata commit timestamps into `max_meta_created_commit_ts` — skipping cache persistence only when `any_hidden_by_snapshot == true`).
    4. If `PointPlanner` returns `nullptr`, fall through untouched to `PspDispatcher` and the existing 5-run custom warmup (`psp_plan_cache_test` / `aqe_psp_integration_test` unaffected!).
  - Under `PlanCacheMode::FORCE_CUSTOM_PLAN`: still bind fresh, run `SubstituteParamsInBoundStatement`, increment `total_custom_executions`, and never write `plan_cache->generic_plan`, while allowing `PointPlanner` to compile the substituted `BoundStatement` before falling back to `session_detail::BuildPhysicalPlan()` (`EXPLAIN` calls `BuildPhysicalPlan()` directly so all `EXPLAIN` tests remain 100% unchanged).

#### Pre-Parsed `CHECK` / `DEFAULT` AST Cache (`src/binder/parsed_expr_cache.{hpp,cpp}` in `rocksql_binder`)
- Thread-safe bounded cache (`static constexpr size_t kMaxEntries = 4096`, mutex + LRU list or simple 2-generation clear when full, mapping `std::string expr_sql -> std::shared_ptr<const ast::Expr>`).
- `Result<std::shared_ptr<const ast::Expr>> GetOrParseExpr(std::string_view expr_sql)`:
  - Lookup under mutex -> return shared immutable `ast::Expr` on hit (**0 `libpg_query` calls!**).
  - On miss, call `Parser::ParseExpr(expr_sql)` **outside** the mutex, then insert and return.
- Wired into `Binder` (`src/binder/binder.cpp:238, 283` and `src/binder/bind_dml.cpp:1047, 1079`) where `Binder::BindExpr(const ast::Expr&, ...)` takes `const ast::Expr&` read-only — zero cloning, zero `rocksql_catalog -> rocksql_parser` dependency!

---

### 3.4 Wire-Protocol `BufferedAsyncStream`, Fused `Bind + [Describe] + Execute + Sync` & Cached MDL Targets

#### Unified `BufferedAsyncStream` (`src/server/wire/pg_wire_async.hpp`, `src/server/wire/pg_wire.cpp`)
- Replaces raw `AsyncStream` in `PgConnection` and all `wire_async::*` functions (single wire I/O path, zero unbuffered legacy path!).
- Class `wire_async::BufferedAsyncStream`:
  - Wraps `std::shared_ptr<AsyncStream> stream_`.
  - Inbound read buffer: `std::array<uint8_t, 8192> read_buf_`, `size_t read_pos_ = 0`, `size_t read_end_ = 0`.
  - Outbound write buffer: `wire_detail::PacketBuffer write_buf_` (pre-reserved `8192` bytes, auto-flushing via `asio::async_write` when `write_buf_.size() >= 8192`).
  - Methods:
    - `asio::awaitable<Status> ReadExact(void* dst, size_t len)`: copies from `read_buf_` first; calls `stream_->async_read_some()` ONLY when `BufferedInputBytes() == 0` (directly into `dst` if `len >= read_buf_.size()` to avoid extra copies for large payloads, else into `read_buf_` to batch small pipelined PG messages!).
    - `bool HasBufferedInput() const noexcept { return read_pos_ < read_end_; }`
    - `std::optional<Result<FrontendMessage>> TryReadBufferedMessage()`: **pure non-blocking synchronous** decoder that inspects `read_buf_[read_pos_..read_end_)`: if a complete PG v3 message (`5-byte header + body_len`) is already resident in `read_buf_`, advances `read_pos_` and returns the decoded `FrontendMessage`; otherwise returns `std::nullopt` without touching the socket!
    - `wire_detail::PacketBuffer& write_buf() noexcept` + `asio::awaitable<Status> Flush()`: writes all buffered outbound bytes in a single `asio::async_write` and clears `write_buf_`.
    - `asio::awaitable<Status> FlushIfAboveThreshold()` (auto-flushes at `>= 8 KiB`).
    - `void CancelSocket() noexcept`: cancels underlying `stream_` (used by `TerminateCallback`).
  - **PostgreSQL `pq_flush()` Flush Invariant in `PgConnection::Serve()`**:
    - Before waiting on the next frontend socket read (i.e. whenever `!buffered_stream_->HasBufferedInput()`), call `co_await buffered_stream_->Flush()`!
    - Also call `co_await buffered_stream_->Flush()` immediately on:
      - `FlushMsg` (`'H'`),
      - Any streaming batch chunk in `DrainSimpleStatement` / `Handle(ExecuteMsg)` before pulling batch `2..N` (preserving real TCP backpressure!),
      - Fatal errors / disconnect teardown / `StartupOk`!
    - Meanwhile, non-terminal Extended Query replies (`ParseComplete '1'`, `BindComplete '2'`, `ParameterDescription 't'`, `RowDescription 'T'`, `NoData 'n'`, `DataRow 'D'`, `CommandComplete 'C'`, `ReadyForQuery 'Z'`) accumulate into `write_buf_` and go out in **1 single `async_write` syscall** at the end of the pipeline!
  - **Idle-in-Transaction Timer Interaction**:
    - In `PgConnection::Serve()`, if `buffered_stream_->HasBufferedInput()` is `true` and `TryReadBufferedMessage()` yields a complete message immediately, dispatch it without arming `wake_timer` or calling `parallel_group` `operator||`! Only flush + race `ReadMessage` against `wake_timer` when waiting for network bytes!

#### Fused Pipelined `Bind + [Describe('P')] + Execute(max_rows=0) + Sync` (`src/server/wire/pg_connection.cpp`)
- When `PgConnection::Handle(const BindMsg& bind_msg)` runs (and `!in_extended_error_`), inspect the userspace read buffer via a non-consuming peek (`PeekBufferedHeader` / `TryReadBufferedMessage` lookahead queue of up to 3 messages):
  - Check if the already-buffered follow-up messages match either:
    - `[ExecuteMsg(portal == bind_msg.portal_name, max_rows == 0), SyncMsg]`, OR
    - `[DescribeMsg(target == 'P', name == bind_msg.portal_name), ExecuteMsg(portal == bind_msg.portal_name, max_rows == 0), SyncMsg]`.
  - If NOT matched (e.g. client sent `Bind` + `Flush` alone, or `max_rows > 0` cursor fetch, or pipelined across different portals): fall through to the exact normal single-message `Handle(BindMsg)` path (which still benefits from `BufferedAsyncStream` write coalescing!).
  - If matched: consume the fused messages from `read_buf_` and run **ONE single `RunOnScheduler` hop** executing:
    1. `session_->BindWithDecoder(...)` -> append `'2'` (`BindComplete`)
    2. Optional `session_->DescribePortal(...)` -> append `'T'` (`RowDescription`) or `'n'` (`NoData`)
    3. `session_->ExecutePortalBatch(portal, /*max_rows=*/0, /*is_first_batch=*/true, &rows_fetched, sink)` (using `PointExecutor` for Point `SELECT` -> writes `'D'` + `'C'` directly into `sink`, zero `DataChunk`!)
    4. If `status.finished`: call `session_->Sync()` inside the **exact same scheduler hop** -> append `'Z'` (`ReadyForQuery`)!
  - Back on `io_thread_`: append the pre-encoded wire frames into `write_buf_` and flush in **1 single `async_write` syscall**! (If `!status.finished`, i.e., a multi-batch streaming query, flush batch 1 immediately, continue pulling batches `2..N` via the existing streaming loop at `PortalWorkloadTier()` with `bypass_queue_cap = true`, and then run `session_->Sync()` + `'Z'`!)
  - Error parity: if `Bind`, `Describe`, or `Execute` fails inside the fused hop, emit `ErrorResponse` ('E'), execute `session_->Sync()` (since the fused `SyncMsg` was already consumed), emit `ReadyForQuery` ('Z'), and flush — 100% identical to PostgreSQL Extended Query skip-until-Sync semantics!
- **Same 1-Write Coalescing for Simple Query (`'Q'`)**:
  - Single-statement Simple Query (`ExecuteSimpleQueryFirstStep`) already runs in 1 scheduler hop; with `BufferedAsyncStream`, `RowDescription` + `DataRow` + `CommandComplete` + `ReadyForQuery` coalesce into **1 single `async_write` syscall**!

#### Cached Canonicalized MDL Targets (`src/server/plan_cache_manager.hpp`, `src/server/txn_statement_scope.cpp`, `src/server/session_extended.cpp`)
- Add `std::optional<CachedStmtMdl>` to `PlanCacheState`:
  - `std::vector<MdlLockTarget> targets;` (the full canonicalized `SCHEMA` + `TABLE` + expanded view closure target list captured from `AcquireStatementMdl(..., &out_locked)`)
  - `PlanDependencySet deps;` (validated via the exact same per-table/per-view `ValidateDependencies` helper!)
  - `std::vector<std::string> search_path;`
- Inside `TxnStatementScope::BeginForStatement` (for prepared statements with `plan_cache != nullptr` and `!txn->HasMetaWrites()` and `!opts.is_ddl`):
  - If `plan_cache->cached_stmt_mdl.has_value()` and `search_path` matches and `ValidateDependencies(cat_view, &cached_stmt_mdl->deps)` passes -> call `mdl_planner.AcquireMdlTargets(owner_id, cached_stmt_mdl->targets, mdl_ctx)` directly (**zero `ExtractMdlTargets`, zero view closure walk, zero `std::sort`/dedup!**).
  - On miss -> run normal `AcquireStatementMdl(owner_id, stmt, false, &locked_targets)` and populate `cached_stmt_mdl`!

---

## 4. Layer Firewall, CMake & Module Impact

- **CMake Library DAG (`CMakeLists.txt`)**: Remains strictly 14 acyclic libraries (`0` SCCs):
  - `rocksql_physical_plan`: adds `src/planner/point_plan.hpp` (header-only or `point_plan.cpp` if helper methods added).
  - `rocksql_binder`: adds `src/binder/parsed_expr_cache.{hpp,cpp}`.
  - `rocksql_optimizer`: adds `src/optimizer/point_planner.{hpp,cpp}`.
  - `rocksql_execution`: adds `src/execution/point_executor.{hpp,cpp}`.
  - `rocksql_server`: modifies `plan_cache_manager`, `session*`, `txn_statement_scope`, `metadata_lock_planner`, `wire/{pg_wire_async.hpp,pg_wire.cpp,pg_connection.{hpp,cpp}}`.
- **Compile Firewall (`scripts/check_layer_deps.py`)**:
  - `rocksql_catalog` continues to have **zero** `parser/` or `binder/` includes.
  - `rocksql_physical_plan` & `rocksql_execution` continue to have **zero** `binder/` or `parser/` includes.
  - `<asio/...>` remains strictly confined to the 5 allowlisted async wire files in `src/server/wire/`.
  - `tls_allowlist` stays at 5 files (zero new `thread_local` variables!).

---

## 5. What Is Left to the Builder

- Exact internal helper layout for `EvalScalarExpr` in `src/execution/point_executor.cpp` (which expression kinds execute inline vs delegate to 1-row `ExpressionExecutor::Evaluate`, as long as `CONSTANT`, `PARAM`, `COLUMN_REF`, `CAST`, `IS NULL`/`IS NOT NULL`, `BINARY`, `UNARY`, and `BOOL` execute zero-`DataChunk` inline).
- Exact byte-estimation formula for `PlanCacheState::EstimatedBytes()` used by per-session LRU eviction.
- Exact lookahead ring/queue helper inside `BufferedAsyncStream` for non-destructive peeking of `Bind + [Describe] + Execute + Sync` frames.
- Exact benchmark iteration counts in the OLTP latency/syscall micro-benchmark & integration gate.

---

## 6. Verification & Acceptance Criteria

1. **Build & Firewall**: `0` warnings under `-Wall -Wextra -Wpedantic` on `build`, `build-asan`, and `build-tsan`; `python3 scripts/check_layer_deps.py` passes with `0` SCCs and 5-file `tls_allowlist`.
2. **Point Fast Path & Differential Parity Tests**:
   - `PointExecutorTest`: verifies PK point `SELECT`, unique secondary index point `SELECT` (covering & non-covering), `NULL` key short-circuit, residual filters (`IS NULL`, `<>`, `CAST`, comparisons), `LIMIT 0` / `OFFSET 1` / negative `LIMIT` (`2201W`/`2201X`), `SERIALIZABLE` SSI conflict parity (`40001`), RYOW visibility, `PointExecutor` vs `PipelineExecutor` differential result parity across all scalar types, and `TryBuildPointDmlPhysicalPlan` direct bypass for `INSERT VALUES` and PK / unique-index `UPDATE` / `DELETE` (including `created_commit_ts` MVCC snapshot gating).
   - `OltpWriteFastPathTest`: verifies O(1) `CheckPostLockRow` short-circuit invokes **0** extra `RocksEngine::GetAtTimestamp` calls on uncontended `UPDATE`/`DELETE`/`SELECT FOR UPDATE`, while still detecting concurrent updates (`40001` in `RR`/`SERIALIZABLE`, exact EPQ re-check in `READ COMMITTED`) when `HasTableWritesAfter(table_id)` is true!
   - `RuntimeAndOptimizerFastPathTest`: verifies adaptive `StringHeap` (`256 B` initial block for capacity `<= 16`), `PhysicalValues::PreferredBatchCapacity()`, `PhysicalSeqScan::SupportsParallel()` `min_parallel_rows` gate, `LowerGetLeaf` PK short-circuit, and `CollectPlanFeatures` walk deduplication.
3. **Per-Table PlanCache, Bounded LRU, `LIMIT $1` & `ParsedExprCache` Tests**:
   - `PerTablePlanCacheTest`: verifies `CREATE TABLE staging_olap` / `DROP TABLE staging_olap` / `ALTER TABLE other_tbl` in `public` triggers **0** invalidations (`cache_invalidations == 0`) on prepared OLTP plans for `t_oltp`; verifies DDL on `t_oltp` itself OR name-shadowing `CREATE TABLE` in an earlier `search_path` schema DOES invalidate immediately; verifies `INSERT VALUES` caches on execution #1 (0 custom warmups) and survives `ANALYZE t_oltp`; verifies `SELECT ... ORDER BY ... LIMIT $1` adopts Generic Plan; verifies LRU plan-payload eviction respects `max_cached_plans_per_session` without breaking `EXECUTE <named_stmt>` (`0` `26000` errors); verifies `ParsedExprCache` eliminates repeat `Parser::ParseExpr` calls on `CHECK`/`DEFAULT` DML.
4. **Wire Buffering, Fused `Bind+Execute+Sync` & Cached MDL Tests**:
   - `BufferedWireAndFusionTest` (in `tests/unit/asio_server_test.cpp`): instruments socket read/write counts and scheduler task submissions to verify pipelined `Bind + Execute + Sync` and `Bind + Describe('P') + Execute + Sync` execute in **1 scheduler hop** and **1 `async_write` syscall**; verifies partial/fragmented TCP reads, `FlushMsg` (`'H'`), multi-batch streaming fallback when `Execute` exceeds 1 batch, error-mid-fusion (`ErrorResponse` + `Sync` -> `ReadyForQuery` parity), `idle_in_transaction_session_timeout` while idle on buffered stream, and cached MDL reuse across prepared executions (`0` redundant `ExtractMdlTargets` calls, immediate re-extraction on table/view DDL).
5. **OLTP Throughput/Latency Regression & Full Sanitizer/E2E Gate**:
   - Benchmarks 1-row Extended Query point `SELECT` + point `UPDATE` + `INSERT VALUES` over wire and embedded sessions (confirming `PointExecutor` hit counters, 1-hop fusion counters, and `0` `QueryCurrentBytes()` at idle).
   - `100%` non-E2E unit, integration, and SLT suites PASS; `100%` live wire `e2e_pytest` PASS; `build-asan` and `build-tsan` clean with `0` races and `0` leaks.
