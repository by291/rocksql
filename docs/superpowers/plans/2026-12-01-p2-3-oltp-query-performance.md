# Phase 2.3: OLTP Query Performance Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver OLTP query performance across four pillars: unified multi-range `IndexScanSpec::ranges` (`IN`/`OR`/`NOT BETWEEN`), prefix `LIKE` range index scans, CBO-costed streaming `Index Nested Loop Join (INLJ)`, and session `PreparedStatement` Plan Cache (Generic/Custom Plan + `plan_cache_mode` GUC).

**Architecture:** Migrate `IndexScanSpec` to a single-source-of-truth `std::vector<IndexScanRange> ranges` with byte-interval sort/coalesce and point-key dedup in `PhysicalIndexScan`; add `AnalyzeLikePrefix` in `text_utils` feeding Pass 5 and `CostModel`; add `LogicalIndexNestedLoopJoin` / `PhysicalIndexNestedLoopJoinNode` + non-blocking streaming `IndexNestedLoopProbeOp` (with `PhysicalOperator::Close()`) integrated into Pass 4 (`join_order`), Pass 5 (`index_selection`), Pass 6 (`column_pruning`), `CostModel`, and `EXPLAIN [ANALYZE]`; add atomic `Catalog::ddl_epoch()` + per-table `stats_version`, `SubstituteParamsInBoundStatement`, `plan_cache_mode` GUC, and per-`PreparedStatement` `PlanCacheState` snapshotted onto `Portal`.

**Tech Stack:** C++20 (`-Wall -Wextra -Wpedantic`), RocksDB, libpg_query, fmt, spdlog, GoogleTest, pytest + psycopg3.

**Spec:** [2026-12-01-p2-3-oltp-query-performance-design.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-12-01-p2-3-oltp-query-performance-design.md)

## Global Constraints

- C++20, zero compiler warnings under `-Wall -Wextra -Wpedantic`.
- Clear logical blank lines and detailed explanatory comments in all new/modified C++ files.
- Never `git push` without explicit user permission.
- Preserve 100% compatibility with all existing unit, integration, SLT, and E2E tests (including `EXPLAIN` `$1`/`$2` placeholders in `plan_cache_mode = auto`).
- In integration tests that reopen RocksDB, call `sess.reset()` strictly before `db_.reset()`.

## Review Focus

1. Truncated trailing UTF-8 prefix in `LIKE '\xC3%'` against `'é'` (`"\xC3\xA9"`) must retain residual `LIKE` filter (`is_exact_prefix = false`) and match `SeqScan` identically.
2. Fault-bearing statically empty `OR` branches (e.g., `(id = NULL AND 1/0 = 1) OR id = 2`) must not swallow runtime `22012` errors.
3. Early `LIMIT` exit or runtime error during `IndexNestedLoopProbeOp` must release its active `TxnIterator` via `PhysicalOperator::Close()` before `CommitStatement()`/`RollbackStatement()`.
4. `Portal` bound to an unnamed `""` or named `"s"` statement that is later overwritten or closed before `ExecutePortal` must execute strictly against its snapshotted `parsed_ast` and `PlanCacheState`.
5. `SubstituteParamsInBoundStatement` must handle 1-based `param_idx - 1`, `NUMERIC(p, s)` scale rescaling/overflow (`22003`), typed NULLs, and nested subqueries/DML clauses without leaking unsubstituted `$n`.

---

### Task 1: Multi-Range `IndexScanSpec::ranges`, `AnalyzeLikePrefix`, & `PhysicalIndexScan` Coalescing

**Files:**
- Modify: `src/common/text_utils.hpp`, `src/common/text_utils.cpp`
- Modify: `src/planner/logical_plan.hpp`, `src/planner/physical_plan.hpp`, `src/planner/physical_planner.cpp`, `src/planner/explain.cpp`
- Modify: `src/optimizer/cost_model.hpp`, `src/optimizer/cost_model.cpp`, `src/optimizer/index_selection.cpp`
- Modify: `src/execution/scan_operators.hpp`, `src/execution/operators/index_scan.cpp`
- Test: `tests/unit/p2_3_multirange_like_test.cpp` (register in `CMakeLists.txt`)

**Interfaces:**
- Produces:
  - `struct LikePrefixAnalysis { std::string literal_prefix; bool is_exact_equality; bool is_exact_prefix; bool is_indexable; };`
  - `LikePrefixAnalysis text_utils::AnalyzeLikePrefix(std::string_view pattern);`
  - `struct IndexScanRange { std::vector<std::unique_ptr<BoundExpr>> eq_prefix_exprs; std::optional<IndexKeyBound> range_low; std::optional<IndexKeyBound> range_high; bool is_point_lookup = false; IndexScanRange Clone() const; };`
  - `IndexScanSpec::ranges` (`std::vector<IndexScanRange>`) + `IndexScanSpec::AllPointLookups() const noexcept`
  - `CostModel::EstimateIndexScanCost(double est_rows, bool no_extra_lookup, size_t range_count = 1) noexcept`
  - `PhysicalIndexScan::ResetForResolvedRanges(...)` (reusable probe entrypoint consumed by Task 3 `IndexNestedLoopProbeOp`)

- [ ] **Step 1**: Implement `LikePrefixAnalysis` and `text_utils::AnalyzeLikePrefix` in `src/common/text_utils.{hpp,cpp}` honoring `MatchLike`'s `\` escape rules and forcing `is_exact_prefix = false` when `literal_prefix` ends with an incomplete UTF-8 multi-byte sequence.
- [ ] **Step 2**: Migrate `IndexScanSpec` in `src/planner/logical_plan.hpp` to `std::vector<IndexScanRange> ranges` + `AllPointLookups()`, and update `ForEachPhysicalNodeExpr` (`physical_plan.hpp`), `physical_planner.cpp`, and `explain.cpp` (preserving exact single-range formatting; multi-range ` OR ` formatting up to 4 ranges + `... (+N more)`).
- [ ] **Step 3**: Update `CostModel` (`cost_model.{hpp,cpp}`) with multi-range `EstimateIndexSpecSelectivity`, `EstimateIndexScanCost(..., range_count)`, prefix-length `LIKE` selectivity scaling, and consistent `EstimateLogicalPlan`/`EstimatePhysicalNode(INDEX_SCAN)` costing.
- [ ] **Step 4**: Upgrade `PhysicalIndexScan` (`scan_operators.hpp`, `index_scan.cpp`) to evaluate each `IndexScanRange` independently (dropping per-range NULL bounds without aborting sibling ranges), use sorted/deduped `point_keys_` `txn_->Get` fast path when all surviving ranges are point lookups, coalesce overlapping/adjacent `[start_key, end_key)` byte intervals across all ranges (preserving `ASC`/`DESC` and unique `0x00`/`0x01` partitions), and expose `ResetForResolvedRanges` for INLJ reuse.
- [ ] **Step 5**: Upgrade Pass 5 (`index_selection.cpp`) to extract prefix `LIKE` bounds (`BinaryOp::LIKE`, never `ILIKE`) and same-index `OR` / `IN` / `NOT BETWEEN` / bounded 2-`OR` cross-product multi-range specs with strict Rule A (all branches cover `K_0`), Rule B (exact vs residual retention), fault-safe static empty-branch pruning (`MayRaiseRuntimeError` guard), and compile-time constant range deduplication.
- [ ] **Step 6**: Add `tests/unit/p2_3_multirange_like_test.cpp`, register in `CMakeLists.txt`, build with 0 warnings, and verify `rocksql_unit_tests` passes 100%.
- [ ] **Step 7**: Commit Task 1.

---

### Task 2: INLJ Optimizer & Planner IR (Pass 4 DP/Greedy, Pass 5 Selection, Pass 6 Pruning, CostModel, Lowering, `EXPLAIN`)

**Files:**
- Modify: `src/planner/logical_plan.hpp`, `src/planner/physical_plan.hpp`, `src/planner/physical_planner.cpp`, `src/planner/explain.cpp`
- Modify: `src/optimizer/optimizer_internal.hpp`, `src/optimizer/cost_model.hpp`, `src/optimizer/cost_model.cpp`
- Modify: `src/optimizer/join_order.cpp`, `src/optimizer/index_selection.cpp`, `src/optimizer/column_pruning.cpp`
- Modify: `src/optimizer/constant_folding.cpp`, `src/optimizer/predicate_pushdown.cpp` (switch completeness)

**Interfaces:**
- Consumes: Task 1's `IndexScanSpec::ranges`, `IndexScanRange`, `CostModel::EstimateIndexScanCost`.
- Produces:
  - `LogicalPlanKind::INDEX_NESTED_LOOP_JOIN`, `struct LogicalIndexNestedLoopJoin`
  - `PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN`, `struct PhysicalIndexNestedLoopJoinNode`
  - `optimizer_detail::TryBuildInljCandidate(...)` shared between Pass 4 (`join_order.cpp`) and Pass 5 (`index_selection.cpp`)
  - `CostModel::EstimateInljCost(...)` + `INDEX_NESTED_LOOP_JOIN` cases in all 4 `CostModel` visitors.

- [ ] **Step 1**: Add `LogicalIndexNestedLoopJoin` (`logical_plan.hpp`) and `PhysicalIndexNestedLoopJoinNode` (`physical_plan.hpp`) + `ForEachPhysicalNodeExpr` case.
- [ ] **Step 2**: Implement `CostModel::EstimateInljCost` (`kInljProbeSetupCost = 10.0`) and `INDEX_NESTED_LOOP_JOIN` cases in `EstimateLogicalPlan`, `EstimatePhysicalNode`, `ResolveLogicalColumnStatMap`, and `ResolvePhysicalColumnSources` (`cost_model.{hpp,cpp}`).
- [ ] **Step 3**: Implement `optimizer_detail::TryBuildInljCandidate` in `index_selection.cpp` (supporting `INNER`/`LEFT`/`RIGHT`-flipped/`SEMI`/`ANTI`, mandatory outer-dependency check, `idx.created_commit_ts <= snapshot_read_ts`, `VOLATILE`/`MayRaiseRuntimeError` inner-filter unwrap guard, explicit 0-binding conjunct routing, and CBO comparison against independently optimized HashJoin/NLJ).
- [ ] **Step 4**: Wire INLJ-aware split costing + `bool* out_flip_children` orientation tracking into both Subset DP and Greedy (`n > 8`) in `src/optimizer/join_order.cpp` (removing Greedy's post-selection unconditional `est.rows` swap).
- [ ] **Step 5**: Wire `LogicalIndexNestedLoopJoin` into Pass 6 (`column_pruning.cpp`, collecting outer bindings from `inner->spec.ranges`, pruning `SEMI`/`ANTI` inner down to empty covering projection when unneeded, and recomputing `is_covering` in `FinalizeCoveringFlags`), `physical_planner.cpp` (`LowerLogicalNode`, resolving `inner->spec.ranges` against outer `SlotMap`, `inner_residual_filter` against inner `SlotMap`, `residual_condition` against `outer || inner`), and `explain.cpp` (`child_is_looped` for `loops=N`/`(never executed)`, `override_input_schema = &outer->schema`, `Join Filter` formatted against `outer || inner`).
- [ ] **Step 6**: Build `rocksql_core` (wiring stub/full dispatch in Task 3 or verifying clean compile together with Task 3).

---

### Task 3: Streaming `IndexNestedLoopProbeOp`, `PhysicalOperator::Close()`, & INLJ Unit Tests

**Files:**
- Modify: `src/execution/operator_base.hpp`, `src/execution/analytics_operators.hpp`, `src/execution/pipeline.cpp`
- Create: `src/execution/operators/index_nested_loop_join.cpp`
- Modify: `CMakeLists.txt`
- Test: `tests/unit/p2_3_inlj_test.cpp`

**Interfaces:**
- Consumes: Task 1's `PhysicalIndexScan::ResetForResolvedRanges`, Task 2's `PhysicalIndexNestedLoopJoinNode`.
- Produces:
  - `PhysicalOperator::Close() noexcept` invoked by `Pipeline::Execute()`'s RAII close guard on all exit paths.
  - `class IndexNestedLoopProbeOp : public PhysicalOperator`

- [ ] **Step 1**: Add `virtual void Close() noexcept {}` to `PhysicalOperator` (`operator_base.hpp`) and update `SourceCloseGuard` in `Pipeline::Execute()` (`pipeline.cpp`) to close all `operators_` alongside `source_`.
- [ ] **Step 2**: Declare `IndexNestedLoopProbeOp` in `analytics_operators.hpp` and implement `src/execution/operators/index_nested_loop_join.cpp` (vectorized per-chunk outer bound evaluation, reused `PhysicalIndexScan`, `Close()` iterator release, `INNER`/`LEFT`/`SEMI`/`ANTI` + `output_outer_first`, `inner_residual_filter` + `residual_condition`, `HAVE_MORE_OUTPUT` streaming batching, cancellation checks every 64 probes, and live `telemetry` `IncrementLoops` / `AddRowsAndTime` on `inner_plan_node`).
- [ ] **Step 3**: Wire `PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN` in `BuildPipelineChain`, `BuildRootComponents`, `RegisterPlanTelemetry` (`increment_loops = false` for `children[1]`), and `IncrementPlanLoops` in `pipeline.cpp`, and add `index_nested_loop_join.cpp` to `CMakeLists.txt`.
- [ ] **Step 4**: Add `tests/unit/p2_3_inlj_test.cpp` covering CBO `INLJ` vs `HashJoin` crossover, `INNER`/`LEFT`/`RIGHT`/`SEMI`/`ANTI`, 3-way INLJ join chains, composite & covering inner scans (including 0-column `SEMI`/`ANTI`), `NULL` outer keys, inner/join residual filters (including 0-binding conjuncts), `LIMIT` early exit (verifying zero leaked `TxnIterator`s on `CommitStatement`), `SELECT ... FOR UPDATE`, `UPDATE ... FROM`, `EXPLAIN [ANALYZE]` `loops=N`/`(never executed)`, and `REPEATABLE READ` `created_commit_ts` gating.
- [ ] **Step 5**: Build with 0 warnings, run `ctest --test-dir build -LE e2e`, and commit Tasks 2+3.

---

### Task 4: Catalog Epoch/Stats Versioning, `plan_cache_mode` GUC, & `SubstituteParamsInBoundStatement`

**Files:**
- Modify: `src/catalog/catalog.hpp`, `src/catalog/catalog.cpp`, `src/catalog/catalog_txn_overlay.cpp`, `src/catalog/catalog_sequence.cpp`
- Modify: `src/optimizer/optimizer.hpp`
- Create: `src/optimizer/param_substitution.cpp`
- Modify: `src/server/session.hpp`, `src/server/session_guc.cpp`
- Modify: `CMakeLists.txt`

**Interfaces:**
- Produces:
  - `uint64_t Catalog::ddl_epoch() const noexcept`
  - `uint64_t Catalog::GetTableStatsVersion(uint32_t table_id) const noexcept`
  - `Status SubstituteParamsInBoundStatement(BoundStatement* stmt, std::span<const Value> params)`
  - `enum class PlanCacheMode { AUTO, FORCE_GENERIC_PLAN, FORCE_CUSTOM_PLAN }` + `SessionGucs::plan_cache_mode`

- [ ] **Step 1**: Add atomic `ddl_epoch_` and `stats_versions_` map to `Catalog`, bumping `ddl_epoch_` in all non-overlay DDL methods (`CreateTable`, `DropTable`, `CreateIndex`, `DropIndex`, `CreateSequence`, `AlterSequence`, `DropSequence`) and in `ApplyTxnOverlayCommit` (only when overlay actually modified schema/table/index/view/sequence metadata), and bumping `stats_versions_` in `UpdateTableStats` and `ApplyTxnOverlayCommit` (`cleared_stats_table_ids`).
- [ ] **Step 2**: Implement `src/optimizer/param_substitution.cpp` (`SubstituteParamsInBoundStatement`) mirroring `EvalParam`'s 1-based `param_idx - 1`, `NUMERIC` rescaling (`CastTo`), typed NULLs, and full recursive traversal of `BoundSelect`, `BoundSubqueryExpr::subquery`, `BoundInsert`, `BoundUpdate`, `BoundDelete`, and `BoundExplain`. Add to `CMakeLists.txt`.
- [ ] **Step 3**: Add `PlanCacheMode` and `plan_cache_mode` GUC handling (`SET [SESSION|LOCAL]`, `RESET [ALL]`, `SHOW`, invalid value `22023`) to `session.hpp` and `session_guc.cpp`.
- [ ] **Step 4**: Build with 0 warnings and verify existing tests pass.

---

### Task 5: `PreparedStatement` Plan Cache & Integration Test Suite

**Files:**
- Modify: `src/server/session.hpp`, `src/server/session_internal.hpp`, `src/server/session.cpp`, `src/server/session_extended.cpp`, `src/server/session_ddl.cpp`
- Test: `tests/integration/p2_3_plan_cache_test.cpp` (register in `CMakeLists.txt`)

**Interfaces:**
- Consumes: Task 4's `Catalog::ddl_epoch()`, `Catalog::GetTableStatsVersion()`, `Catalog::HasActiveTxnOverlay()`, `SubstituteParamsInBoundStatement()`, `PlanCacheMode`.
- Produces:
  - `Session::PreparedStatementStats` & `Session::GetPreparedStatementStats(const std::string& stmt_name) const`
  - AST & `PlanCacheState` snapshotting on `PreparedStatement` & `Portal`
  - Generic/Custom Plan selection + invalidation + snapshot-safe bypass + cached `post_bind_seq_mdl_targets` acquisition.

- [ ] **Step 1**: Add `CachedGenericPlan`, `PlanCacheState`, and `PreparedStatementStats` to `session.hpp`; populate `parsed_ast` (before early-return paths) and `plan_cache` in `Session::Parse`, and snapshot both `shared_ptr`s onto `Portal` in `Session::Bind`.
- [ ] **Step 2**: Implement `CollectBoundTableIds`, `CollectPlanIndexMetadata`, `BuildPhysicalPlan` helper with optional parameter substitution, and the `PlanCacheMode` state machine (`AUTO` 0-param immediate cache + 5-custom warmup -> 6th generic adoption iff `generic_cost <= avg_custom_cost`, `FORCE_GENERIC_PLAN`, `FORCE_CUSTOM_PLAN`, `ddl_epoch` / `stats_version` / `search_path` invalidation, `HasActiveTxnOverlay` bypass, `max_index_created_commit_ts` RR snapshot bypass without poisoning, `post_bind_seq_mdl_targets` re-acquisition on cache hit).
- [ ] **Step 3**: Update `Session::ExecuteExplain` (`session_ddl.cpp`) to substitute bound parameters strictly when `plan_cache_mode == FORCE_CUSTOM_PLAN` while preserving `$1`/`$2` placeholders in `AUTO` and `FORCE_GENERIC_PLAN`.
- [ ] **Step 4**: Add `tests/integration/p2_3_plan_cache_test.cpp` covering `plan_cache_mode` GUC & savepoint rollback, 5-custom -> 6th-generic adoption, `LIKE $1` cost rejection staying custom vs PK `=` adopting generic, 0-param immediate caching, DDL/`ANALYZE` (including constant-folded branch tables)/`search_path`/overlay/RR-snapshot invalidation & bypass, `SERIAL`/`IDENTITY` cached `INSERT` sequence MDL, `NUMERIC` scale rescaling/overflow, and `CloseStatement`/unnamed-overwrite `Portal` isolation.
- [ ] **Step 5**: Build with 0 warnings, run `ctest --test-dir build -LE e2e`, and commit Tasks 4+5.

---

### Task 6: Live PG Wire E2E Suite, Whole-Branch `pro` Code Review, & Roadmap Check-Off

**Files:**
- Create: `tests/e2e/test_p2_3_oltp_perf.py`
- Modify: `docs/superpowers/specs/2026-11-29-sql-module-roadmap-and-refactoring.md` (check off Phase 2 Item 3 `[x]`)

- [ ] **Step 1**: Create `tests/e2e/test_p2_3_oltp_perf.py` testing live `psycopg` queries over TCP: multi-range `IN`/`OR`/`NOT BETWEEN` & prefix `LIKE` `EXPLAIN` + results, `IndexNestedLoopJoin` (`INNER`/`LEFT`/`RIGHT`/`SEMI`/`ANTI`, `EXPLAIN ANALYZE` `loops=`), `plan_cache_mode` GUC (`SET`/`SET LOCAL`/`RESET`/`SHOW`/savepoint/`22023`), repeated prepared statements (`prepare=True`) with `force_custom_plan` vs `force_generic_plan` `EXPLAIN` on `LIKE $1`, and live DDL/`ANALYZE`/`search_path` invalidation.
- [ ] **Step 2**: Run full `ctest --test-dir build -LE e2e` and `ctest --test-dir build -L e2e`; verify 100% pass and 0 compiler warnings. Commit E2E tests.
- [ ] **Step 3**: Dispatch a fresh `pro` research subagent (`Role: "P2.3 Whole-Branch Code Reviewer"`) to audit `d8b28cd..HEAD` for correctness, concurrency/MVCC, edge cases, and style adherence. Fix every valid finding with regression tests and re-verify full test suite.
- [ ] **Step 4**: Check off Phase 2 Item 3 (`[x]`) in `docs/superpowers/specs/2026-11-29-sql-module-roadmap-and-refactoring.md`, commit, and present final summary.
