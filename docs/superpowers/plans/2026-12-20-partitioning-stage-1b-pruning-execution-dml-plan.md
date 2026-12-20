# Partitioning Stage 1B Implementation Plan

**Spec:** [2026-12-20-partitioning-stage-1b-pruning-execution-dml-design.md](../specs/2026-12-20-partitioning-stage-1b-pruning-execution-dml-design.md)
**Execution Mode:** Native inline TDD with grouped Conventional Commits per task, compile-firewall verification (`scripts/check_layer_deps.py`), default + ASan+UBSan + TSan verification, and final whole-branch code review.

## Task Breakdown

1. **Core Foundations (`txn`, `plan`, `exec_context`, `PlanCache`, `MDL`)**
   - Add `PendingWriteKind` / `Transaction::GetPendingStatementWriteState` and update `PhysicalInsert::KeyExistsForInsertCheck`.
   - Pin `kPartitionTableIdColIdx` in `src/plan/plan_types.hpp`; add `PhysicalPlanKind::PARTITION_APPEND`, `DynamicPruneClause`, `PhysicalPartitionAppendNode`, `partition_id_col_slot`, `OperatorTelemetry` partition counters, `ForEachPhysicalNodeExpr`, and `EXPLAIN` formatting.
   - Add `ExecCallbacks::ensure_auto_partition`, `PhysicalSink::RowsAffected()`, and uniform `PipelineExecutor::rows_affected()`.
   - Expand partitioned parent children in `PlanCacheManager::CollectBoundStatementTables` and add `PARTITION_APPEND` to `ComputePhysicalPlanShapeHash`.
   - Close `MetadataLockPlanner` gaps: `ANALYZE parent` `SHARE_UPDATE_EXCLUSIVE` child expansion, `EXPLAIN [ANALYZE]` inner-statement unwrapping, and child partition seeding in DML FK BFS.
   - Verify with `mdl_partition_test` and `check_layer_deps.py`.

2. **Static Partition Pruning, Post-Pruning CBO Cardinality, `PruneColumnsInPlan` & `PointPlanner`**
   - Add `LogicalPartitionPruningInfo` on `LogicalGet` and `partition_id_binding` on `LogicalUpdate`/`LogicalDelete`/`LogicalRowLockTarget`.
   - Implement `src/optimizer/rewrites/partition_pruning.{hpp,cpp}` (`ValueDomain` + `PartitionDirectory` pruning for `RANGE`/`LIST`/`HASH`/`DEFAULT` + `$1..$n` dynamic clause extraction) and wire Stage 2.2 in `optimizer.cpp`.
   - Update `LogicalPropertyDeriver` (post-pruning surviving-child cardinality) and `PruneColumnsInPlan` (protect `partition_id_binding` and child-local `DELETE` columns).
   - Route `BoundConstExpr` partition keys in `PointPlanner::TryBuildPointSelectPlan` and `TryBuildPointDmlPhysicalPlan` to unique child partitions.
   - Add unit tests in `tests/unit/partition_pruning_test.cpp`.

3. **Physical Lowering (0/1/K + Ordered `RANGE` Concat), Rule 2y Costing & `RuntimeFilterPushdown`**
   - Emit `kPartitionTableIdColIdx` in `LogicalPlanBuilder` for parent `UPDATE`/`DELETE`/`LOCK_ROWS`.
   - Implement `PhysicalPartitionAppendNode` costing strictly in `src/optimizer/cbo/cost_model_physical.cpp` (Rule 2y).
   - Implement 0/1/K lowering + per-child heterogeneous `SelectAccessPath` + ordered `RANGE` sort elimination + `DynamicPruneClause` lowering in `physical_optimizer.cpp` & `physical_dml_lowering.cpp` (disabling `skip_detoast_columns` when `UPDATE` modifies partition key).
   - Update `RuntimeFilterPushdown` to traverse `PARTITION_APPEND`, avoid 2x cost double-counting, deduplicate composite `hj.rf_builds`, and share `filter_id` across append + child scans.
   - Extend `tests/unit/partition_pruning_test.cpp`.

4. **N-Way Streaming Parallel `PhysicalPartitionAppendSource` & `kPartitionTableIdColIdx` Scan Plumbing**
   - Add `ResolveProjectedColumnType` and update all 8 scan/decode sites (`row_store_scan_session`, `columnar_scan_session`, `seq_scan`, `index_scan`, `multi_index_scan`, `gin_index_scan`, `sidecar_scan_helper`, `adaptive_join`) to handle `kPartitionTableIdColIdx`.
   - Implement `src/execution/operators/partition_append.{hpp,cpp}` (`PipelineDriver`-based child execution, init-time `$1` + `RuntimeFilter` pruning, inter-partition work stealing + 1-child intra-partition morsel delegation, streaming `LIMIT` early stop, exact telemetry).
   - Wire `PARTITION_APPEND` in `pipeline_builder*.cpp` (`ScanPlanRegistryNeedsRec`, `AddRfProbeDeps`, recursive serial-safety audit, `skip_auto_loop`).
   - Unlock parent `SELECT` (`bind_from_join.cpp`) and `COPY parent TO` (`copy_executor.cpp`).
   - Add read/pruning/parallel/RF/`COPY TO` integration tests in `tests/integration/partition_execution_dml_test.cpp`.

5. **Partitioned `INSERT`, `COPY FROM`, `ON CONFLICT` Cross-Partition Move, `DELETE` & `LockRows`**
   - Add `defer_returning_finalize` to single-table DML sinks and `InsertMovedRowNoConflict` / `CrossPartitionMoveCallback` on `PhysicalInsert`.
   - Implement `PhysicalPartitionInsert` and `PhysicalPartitionDelete` in `src/execution/operators/partition_dml.{hpp,cpp}`.
   - Update `PhysicalLockRows` for per-child snapshot/write checks, locking, and `CheckPostLockRow` EPQ.
   - Wire `pipeline_builder_setops_dml.cpp`, unlock parent `INSERT`/`DELETE`/`COPY FROM`.
   - Add integration tests in `tests/integration/partition_execution_dml_test.cpp`.

6. **Partitioned `UPDATE` & Two-Phase Cross-Partition Row Migration**
   - Implement `PhysicalPartitionUpdate` in `src/execution/operators/partition_dml.{hpp,cpp}` (same-partition fast path stripping `partition_id_col_slot`; two-phase cross-partition move with EPQ, fresh `dest_child` TOAST re-encoding, keyless `_rowid` regeneration, spillable `CrossPartitionInsertBuffer`, `UPDATE ... FROM ... RETURNING`, cross-partition swaps, outgoing & child-incoming FKs).
   - Wire `pipeline_builder_setops_dml.cpp` and unlock parent `UPDATE`.
   - Add cross-partition `UPDATE`, swap, TOAST, Halloween, EPQ, SSI, and FK integration tests.

7. **Parent Aggregated `ANALYZE` / Bare `ANALYZE;` / `AUTO-ANALYZE` & Final Verification**
   - Implement `AggregatePartitionParentStats` in `src/execution/stats/stats_analyzer.{hpp,cpp}` (empty/unanalyzed child safe, ordinal/`col_id` safe, disjoint key NDV, weighted MCV & histogram merge).
   - Unlock `BindAnalyze`, wire named `ANALYZE parent`, bare `ANALYZE;`, and `AUTO-ANALYZE` (`NOWAIT` parent MDL re-aggregation).
   - Add `ANALYZE`, `PlanCache` invalidation, `EXPLAIN ANALYZE <DML>`, and TSan concurrency integration tests.
   - Run `check_layer_deps.py`, default full test suite, ASan+UBSan, TSan, and whole-branch code review.
