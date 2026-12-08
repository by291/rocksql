# Wave 5b Implementation Plan: Unified `CostModel`, Shared `LogicalProperties` Cardinality & Dual-Format HTAP `StorageAccessPath`

> **For agentic workers:** Execute tasks sequentially with one clean grouped commit per task (zero `phase*`/`wave*` labels in commit messages). Follow RockSQL style: logical blank lines separating distinct steps and thorough English comments. Zero compiler warnings (`-Wall -Wextra -Wpedantic`) on every task.

**Goal:** Unify logical/physical cardinality & operator cost formulas behind `LogicalProperties`, retire `EstimateLegacyRangeFraction` and all post-hoc `estimated_rows` patches, introduce a restrained `StorageFormat` + `StorageAccessPath` HTAP scan-costing abstraction (100% bit-identical for `ROW_ROCKSDB`), and enforce Rule `2y` in `scripts/check_layer_deps.py`.

**Design Spec:** [2026-12-08-p7-w5b-unified-cost-model-and-storage-access-path-design.md](../specs/2026-12-08-p7-w5b-unified-cost-model-and-storage-access-path-design.md)

---

### Task 1: Retire `EstimateLegacyRangeFraction`, `EstimateLimitRowsLocal` & Dead Physical Cost Overload
- **Files**:
  - `src/optimizer/selectivity_scalar.cpp`
  - `src/optimizer/cost_model_internal.hpp`
  - `src/optimizer/cost_model_logical.cpp`
  - `src/optimizer/cost_model.hpp`
  - `src/optimizer/cost_model_physical.cpp`
  - `src/optimizer/logical_properties.cpp`
  - `tests/unit/stats_cost_test.cpp`
- **Steps**:
  1. Delete `EstimateLegacyRangeFraction` in `selectivity_scalar.cpp`; convert `HistCdf` to take `std::span<const Value>` and extract `EstimateHistogramRangeFraction`.
  2. When `cs.histogram_bounds.size() < 2`, validate `cs.min_val`/`cs.max_val` non-null and matching `col_type`: check `enc_min > enc_max` (fallback `0.09`/`0.3`), `enc_min == enc_max` (direct exact check), `enc_min < enc_max` (zero-alloc `std::array<Value, 2>{*cs.min_val, *cs.max_val}` into `EstimateHistogramRangeFraction`).
  3. Expose `cost_detail::EstimateLimitRows(double, const BoundExpr*, const BoundExpr*)` in `cost_model_internal.hpp` and delete `EstimateLimitRowsLocal` in `logical_properties.cpp`.
  4. Delete dead 0-caller overload `CostModel::EstimatePhysicalNode(const PhysicalPlanNode&, const CatalogView&)` from `cost_model.hpp` & `cost_model_physical.cpp`.
  5. Add unit test in `tests/unit/stats_cost_test.cpp` covering `TEXT`/`BYTEA`/`UUID`/`JSONB`/`INT4`/`INT8`/`DATE` min/max-only stats, `min == max`, inverted `min > max`, and missing `min`/`max` fallback.
  6. Build (`0` warnings), run `frontend_opt|engine_unit`, commit `refactor(optimizer): retire legacy range selectivity and deduplicate limit row estimation`.

### Task 2: Dual-Format HTAP `StorageFormat` & `StorageAccessPath` Cost Abstraction
- **Files**:
  - `src/storage/storage_access.hpp`
  - `src/catalog/catalog_types.hpp`
  - `src/catalog/proto/catalog.proto`
  - `src/catalog/catalog_codec.cpp`
  - `src/planner/plan_types.hpp`
  - `src/planner/physical_plan.cpp`
  - `src/planner/explain.cpp`
  - `src/optimizer/optimizer_context.hpp`
  - `src/optimizer/cost_model.hpp`
  - `src/optimizer/cost_model_logical.cpp`
  - `src/optimizer/cost_model_physical.cpp`
  - `src/optimizer/index_selection.cpp`
  - `tests/unit/catalog_test.cpp`
  - `tests/unit/stats_cost_test.cpp`
- **Steps**:
  1. Add `StorageFormat::COLUMNAR_PAX = 1` in `storage/storage_access.hpp`.
  2. Add `StorageFormat storage_format = StorageFormat::ROW_ROCKSDB;` to `TableCatalogEntry` (updating hand-written `operator==`), tag `18` in `catalog.proto`, and encode/decode validation in `catalog_codec.cpp`.
  3. Define `AccessPathKind`, `StorageAccessPath`, and `EstimateProjectedColumnsWidthBytes` in `planner/plan_types.hpp` / `planner/physical_plan.cpp`.
  4. Update both `SEQ_SCAN` `fmt::format` branches in `planner/explain.cpp` to emit ` [columnar]` ONLY when `table->storage_format == StorageFormat::COLUMNAR_PAX`.
  5. Add `columnar_scan_row_cost` / `columnar_rowgroup_overhead_cost` to `CostParameters`, implement `BuildSeqScanAccessPath`, `BuildIndexScanAccessPath` (with `is_covering_override`), and `EstimateAccessPathCost` in `cost_model.hpp` / `cost_model_logical.cpp`, forward `EstimateSeqScanCost`/`EstimateIndexScanCost` bit-identically, and wire `cost_model_logical.cpp`, `cost_model_physical.cpp`, and `index_selection.cpp` (`FinalizeCandidateEval` passing `eval->no_extra_lookup` & `get.prefer_pk_order`).
  6. Add unit tests for Protobuf round-trip, `ROW_ROCKSDB` bit-identity, `COLUMNAR_PAX` linear projected-width scaling (`< 64B` included), `zone_map_skip_ratio`, and `[columnar]` EXPLAIN formatting.
  7. Build (`0` warnings), run `frontend_opt|engine_unit`, commit `feat(optimizer): introduce StorageFormat and StorageAccessPath cost abstraction`.

### Task 3: Unify `RangeJoin`, `PartitionedTopN`, and Physical Join Cost Formulas
- **Files**:
  - `src/optimizer/cost_model.hpp`
  - `src/optimizer/cost_model_logical.cpp`
  - `src/optimizer/cost_model_physical.cpp`
  - `src/optimizer/physical_join_lowering.cpp`
  - `tests/unit/cost_model_fk_test.cpp`
- **Steps**:
  1. Implement `CostModel::EstimateRangeJoinCost(bool build_is_outer, ..., bool* out_spilled = nullptr)` and `CostModel::EstimatePartitionedTopNCost(..., double row_width_bytes, uint64_t work_mem_bytes, ...)` in `cost_model.hpp` / `cost_model_logical.cpp`.
  2. Replace duplicated formulas in `cost_model_physical.cpp` and `physical_join_lowering.cpp` with calls to `EstimateRangeJoinCost` / `EstimatePartitionedTopNCost`.
  3. Collapse the 3 duplicated join-cardinality blocks (`HASH_JOIN`, `MERGE_JOIN`, `RANGE_JOIN`) in `cost_model_physical.cpp` into shared `EstimatePhysicalEquiKeysSelectivity` + `EstimatePhysicalJoinRowsFromSelectivity(jt, l_rows, r_rows, total_sel, semi_uses_right)`.
  4. Clamp `EstimateLogicalPlan(JOIN)` to `0.0` rows on `lp.known_empty`.
  5. Add unit tests verifying `EstimateRangeJoinCost` parity across `LEFT`/`RIGHT` + spill and `EstimatePartitionedTopNCost` parity.
  6. Build (`0` warnings), run `frontend_opt|engine_unit`, commit `refactor(optimizer): unify RangeJoin, PartitionedTopN, and physical join cost formulas`.

### Task 4: Drive Physical Node Costing from `LogicalProperties` & Eliminate All Post-Hoc Patching
- **Files**:
  - `src/optimizer/cost_model.hpp`
  - `src/optimizer/cost_model_physical.cpp`
  - `src/optimizer/physical_lowering_helpers.hpp`
  - `src/optimizer/physical_planner.cpp`
  - `src/optimizer/physical_optimizer.cpp`
  - `src/optimizer/physical_join_lowering.cpp`
  - `src/optimizer/physical_ordered_agg.cpp`
  - `tests/unit/logical_properties_test.cpp`
- **Steps**:
  1. Add `const LogicalProperties* logical_props = nullptr` to `CostModel::EstimatePhysicalNode` and `planner_detail::AnnotateNodeCost`; add `LookupLogicalProps` and `AnnotateInljInnerScanCost` (`max_parallel_workers = 1u`) in `physical_lowering_helpers.hpp` / `physical_planner.cpp`.
  2. Update `EstimatePhysicalNode` to consume `logical_props->estimated_rows` (with `AllPointLookups()` clamp on `INDEX_SCAN`, `EstimateLimitCost` + zero-row residual filter guard on `LIMIT`, and direct `out_rows` on `FILTER`, joins, aggs, distinct, `TOP_N`, `PARTITIONED_TOP_N`, `UNION`/`SET_OP`/`RECURSIVE_UNION`) BEFORE computing operator cost.
  3. Unconditionally pre-warm `lower_opt_ctx.logical_props->Derive(logical)` in `PhysicalOptimizer::Optimize`, wire exact `LookupLogicalProps` across `physical_optimizer.cpp`, `physical_join_lowering.cpp`, and `physical_ordered_agg.cpp`, eliminate double `AnnotateNodeCost` on `AGGREGATE`/`DISTINCT`, and delete ALL 5 post-hoc `estimated_rows` patch blocks + `physical_ordered_agg.cpp:691–693` + inline INLJ inner writes.
  4. Add unit tests verifying `known_empty` / unique-key `DISTINCT` / `HASH_AGG` / `LIMIT` / `TopN` cost+row alignment with zero post-hoc mutation.
  5. Build (`0` warnings), run `frontend_opt|engine_unit`, commit `refactor(optimizer): drive physical node costing from LogicalProperties without post-hoc patching`.

### Task 5: Compile-Firewall & Cost-Model Hygiene Rule `2y` (`scripts/check_layer_deps.py`)
- **Files**: `scripts/check_layer_deps.py`
- **Steps**:
  1. Implement Rule `2y` per Spec §3.4 (zero `EstimateLegacyRangeFraction`/`EstimateLimitRowsLocal` in `src/optimizer/`, zero `->estimated_(?:rows|cost|startup_cost|row_width_bytes)\s*=` in `physical_optimizer.cpp`/`physical_join_lowering.cpp`/`physical_ordered_agg.cpp`, single-definition check for `StorageFormat` and `StorageAccessPath`).
  2. Verify `python3 scripts/check_layer_deps.py` PASS (Rules `2a`–`2y`, 0 SCCs).
  3. Commit `chore(scripts): enforce cost-model hygiene and exclusive physical cost annotation in Rule 2y`.

### Task 6: Adversarial Whole-Branch Review, 4 Fresh Sequential Gates & Doc Sync
- Dispatch fresh `research` subagent ("Wave 5b Whole-Branch Reviewer") over `8dc41dd..HEAD`; fix & commit any real Critical/Important findings.
- Run all 4 fresh sequential verification gates strictly AFTER final code edit:
  1. `python3 scripts/check_layer_deps.py` (Rules `2a`–`2y`, 0 SCCs)
  2. `cmake --build --preset default -j8` (`0` warnings) + `ctest --preset default -LE e2e --output-on-failure -j4` (100% PASS) + `ctest --preset default -L e2e --output-on-failure` (100% PASS)
  3. `cmake --build --preset asan-ubsan -j8` (`0` warnings) + `ctest --preset asan-ubsan -L "frontend_opt|engine_unit" --output-on-failure -j4` (0 errors, 0 leaks)
  4. `cmake --build --preset tsan -j8` (`0` warnings) + `ctest --preset tsan -L "frontend_opt|execution" --output-on-failure -j4` (0 data races)
- Sync Wave 5b design spec (`Status: Completed` + `## 5. Verification Summary`) and `docs/superpowers/specs/2026-12-06-architecture-clean-slate-htap-roadmap.md`, commit `docs: record unified CostModel and StorageAccessPath completion`.
