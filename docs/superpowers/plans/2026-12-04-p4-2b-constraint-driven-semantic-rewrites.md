# Phase 4.2b: Constraint-Driven Semantic Rewrites Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement Phase 4.2b's five sound, MVCC-snapshot-safe constraint-driven semantic rewrites (`LEFT`/`RIGHT JOIN` elimination, `FK + NOT NULL` `INNER JOIN` elimination, redundant `DISTINCT` elimination, `GROUP BY` functional-dependency key pruning via PG-16 `any_value`, and 3VL `CHECK`-constraint contradiction pruning) integrated into Stage 2 of RockSQL's logical optimizer.

**Architecture:** Extend catalog metadata with backward-compatible `created_commit_ts`/`not_null_commit_ts` stamped on DDL commit and gated in `LogicalProperties` and `Session` Plan Cache; register PG-16's polymorphic `any_value(x)` aggregate in `FunctionRegistry`; attach bound `CHECK` constraints in `Binder` onto `LogicalGet` as optimizer-only metadata (respecting strict acyclic layering); and implement a dedicated `ApplyConstraintRewritesInPlan` pass (`src/optimizer/constraint_rewrites.{hpp,cpp}`) wired into Stage 2 between `equivalence_classes` and `constant_folding`.

**Tech Stack:** C++20, RocksDB, GoogleTest, nlohmann::json, CMake/Ninja (`-Wall -Wextra -Wpedantic`), Python `pytest` + `psycopg` (E2E).

**Spec:** [docs/superpowers/specs/2026-12-04-p4-2b-constraint-driven-semantic-rewrites-design.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-12-04-p4-2b-constraint-driven-semantic-rewrites-design.md)

## Global Constraints

- **Zero compiler warnings** under `-Wall -Wextra -Wpedantic`.
- **Zero new external dependencies** (do not modify `vcpkg.json`).
- **Strict acyclic layering**: `src/optimizer/` and `src/planner/` MUST NEVER include `parser/` or `binder/binder.hpp`.
- **Code style**: Logical blank lines separating distinct logical blocks; detailed English comments explaining soundness invariants; English-only repo code/docs/comments/commits.
- **Local feature-grouped Conventional Commits only** — NEVER run `git push`.
- **Final verification gate**: `cmake --build build -j 4` (0 warnings), `ctest --test-dir build -LE e2e -j 4 --output-on-failure` (100% pass), `ctest --test-dir build -L e2e --output-on-failure` (100% pass).

## Review Focus

1. **Historical `REPEATABLE READ` snapshot reading a table altered after snapshot start**: `UPDATE` + `ALTER TABLE ADD CHECK / ADD FOREIGN KEY / SET NOT NULL / ADD COLUMN ... CHECK` committed after `T1` began MUST NOT cause `T1` to prune historical rows, drop an `INNER JOIN`, or silently bypass `40001 SERIALIZATION_FAILURE` via a cached Generic Plan. (Pinned in Task 1 & Task 6.)
2. **`UPDATE ... FROM ... RETURNING` pre- vs post-update semantics**: `UPDATE child c SET c.pid = 2 FROM parent p WHERE c.pid = p.id RETURNING c.pid, p.id` MUST return `(2, 1)` (not `(2, 2)`) and MUST NOT crash `PhysicalPlanner` when an unreferenced `FROM` join is eliminated. (Pinned in Task 4 & Task 6.)
3. **Fault & volatility preservation under join elimination and `CHECK` pruning**: `LEFT JOIN (SELECT id, SUM(x) FROM b GROUP BY id)` overflowing `INT8` (`22003`), `INNER JOIN (SELECT id, 10/y FROM dept)` dividing by zero, and `WHERE 10 / y > 1 AND x = -5` against `CHECK (x > 0)` MUST still raise `22003`/`22012` (whereas safe-prefix `WHERE x = -5 AND 10 / y > 1` MAY fold cleanly). (Pinned in Task 4 & Task 5.)
4. **3VL `CHECK` semantics with `NULL`s and large `IN` lists**: Nullable `CHECK (x > 0)` with `WHERE x IS NULL` and `CHECK (x IN (1, NULL))` with `WHERE x = 5` MUST NOT fold to 0 rows; `WHERE x IN (c1, ..., c80)` (>32 items) contradicting `CHECK (x > 1000)` MUST fold via O(N) homogeneous `OR`-chain `in_set` extraction. (Pinned in Task 5.)
5. **`LogicalAggregate` positional-order preservation & single-key guard**: `GROUP BY` FD pruning directly below a positional boundary (`LogicalSubquery`/`LogicalUnion`/`LogicalDistinct`) MUST preserve exact column order via a passthrough `LogicalProjection`, and a 1-key `GROUP BY c` MUST NEVER be pruned to 0 keys (which would turn 0 rows on empty input into 1 row). (Pinned in Task 3.)

---

## File Map

- **Modify (Task 1 — MVCC Constraint Timestamps & Plan Cache)**:
  - `src/catalog/catalog_types.hpp` (`CheckConstraintDef::created_commit_ts`, `ForeignKeyConstraintDef::created_commit_ts`, `ColumnDef::not_null_commit_ts`, `TableOverlayMutationFlags`)
  - `src/catalog/catalog_codec.cpp` (optional backward-compatible JSON serialize/deserialize)
  - `src/catalog/catalog.hpp`, `src/catalog/catalog_txn_overlay.cpp`, `src/txn/txn_manager.cpp` (commit-time stamping via `CatalogCommitPlan`)
  - `src/server/session_alter_table.cpp` (`HandleSetOrDropNotNull`, `HandleAddCheck`, `HandleAddForeignKey`, `HandleAddColumn`)
  - `src/optimizer/logical_properties.cpp` (`PopulateBaseTableScanConstraints` gating `not_null_commit_ts <= snapshot_read_ts`)
  - `src/server/session.hpp`, `src/server/session.cpp` (`max_meta_created_commit_ts`, `AnyMetadataHiddenBySnapshot` including `min_compatible_read_ts`)
- **Modify (Task 2 — PG-16 `any_value` Aggregate)**:
  - `src/function/aggregate_functions.cpp` (`AnyValueState` + `BindAnyValueAgg` + `RegisterAggregateFunctions`)
- **Create / Modify (Task 3 — Bound `CHECK` Metadata, `ConstraintRewrites` Pass, `DISTINCT` & `GROUP BY` Pruning)**:
  - `src/binder/bound_stmt.hpp` (`BoundCheckConstraint::created_commit_ts`, `BoundBaseTableRef::check_constraints`, `BoundDeleteStmt::check_constraints`, `BoundSelect::table_check_constraints`)
  - `src/binder/binder.cpp`, `src/binder/bind_select.cpp`, `src/binder/bind_dml.cpp`, `src/binder/bound_expr_utils.cpp`
  - `src/planner/logical_plan.hpp`, `src/planner/logical_planner.cpp`, `src/optimizer/index_selection.cpp` (carry `check_constraints` on `LogicalGet` & `LogicalIndexScan`)
  - `src/optimizer/optimizer_context.hpp` (`OptimizerConfig::enable_constraint_rewrites = true`)
  - `src/optimizer/optimizer.hpp`, `src/optimizer/optimizer.cpp` (Stage 2 wiring)
  - Create: `src/optimizer/constraint_rewrites.hpp`, `src/optimizer/constraint_rewrites.cpp`
  - `CMakeLists.txt` (add `constraint_rewrites.cpp` + unit/integration test targets)
- **Modify (Task 4 — Redundant `LEFT`/`RIGHT` & `FK + NOT NULL` `INNER JOIN` Elimination)**:
  - `src/optimizer/constraint_rewrites.cpp`
- **Modify (Task 5 — 3VL `CHECK`-Constraint Contradiction Pruning)**:
  - `src/optimizer/constraint_rewrites.cpp`
- **Create / Modify (Tests & Roadmap)**:
  - Create: `tests/unit/phase4_2b_constraint_rewrites_test.cpp`
  - Create: `tests/integration/phase4_2b_integration_test.cpp`
  - Modify: `docs/superpowers/specs/2026-12-03-optimizer-v2-roadmap-and-refactoring.md`

---

### Task 1: MVCC Constraint Timestamps (`CHECK` / `FK` / `NOT NULL`) & Plan Cache Visibility

**Files:**
- Modify: `src/catalog/catalog_types.hpp:60-180`
- Modify: `src/catalog/catalog_codec.cpp:100-170, 680-760, 980-1165`
- Modify: `src/catalog/catalog.hpp:150-216, 365-380, 910-970`
- Modify: `src/catalog/catalog_txn_overlay.cpp:95-120, 1245-1305, 1610-1640, 1880-1920, 2175-2210`
- Modify: `src/txn/txn_manager.cpp:1145-1165`
- Modify: `src/server/session_alter_table.cpp:1305-1360, 1420-1435, 1585-1595, 2130-2180`
- Modify: `src/optimizer/logical_properties.cpp:615-660`
- Modify: `src/server/session.hpp:400-420`, `src/server/session.cpp:452-532, 2265-2380`
- Create: `tests/unit/phase4_2b_constraint_rewrites_test.cpp`
- Modify: `CMakeLists.txt`

**Interfaces:**
- Produces:
  - `ColumnDef::not_null_commit_ts` (`uint64_t`, default `0`)
  - `CheckConstraintDef::created_commit_ts` (`uint64_t`, default `0`)
  - `ForeignKeyConstraintDef::created_commit_ts` (`uint64_t`, default `0`)
  - `TableOverlayMutationFlags::{newly_added_check_names, newly_added_fk_ids, newly_set_not_null_col_ids, dropped_not_null_col_ids}`
  - `LogicalProperties::PopulateBaseTableScanConstraints` gating `col.not_null_commit_ts <= snapshot_read_ts`
  - `Session` Plan Cache `max_meta_created_commit_ts` + `AnyMetadataHiddenBySnapshot` covering `min_compatible_read_ts`, `indexes`, `check_constraints`, `foreign_keys`, and `not_null_commit_ts`.

- [ ] **Step 1: Register `phase4_2b_constraint_rewrites_test.cpp` in `CMakeLists.txt` and write failing MVCC visibility test**

Create `tests/unit/phase4_2b_constraint_rewrites_test.cpp` with `TEST(Phase42bConstraintRewritesTest, MvccConstraintCommitTimestampsAndSnapshotVisibility)`:
1. Create table `t(id INT PRIMARY KEY, x INT, p_id INT)` and `p(id INT PRIMARY KEY)`; insert `(1, -5, NULL)` into `t` and `(10)` into `p`.
2. Start a `REPEATABLE READ` transaction `s_old` (`BEGIN ISOLATION LEVEL REPEATABLE READ; SELECT COUNT(*) FROM t;` so its snapshot `read_ts` is pinned before DDL).
3. On a second session `s_ddl`, `UPDATE t SET x = 5, p_id = 10`, then execute:
   - `ALTER TABLE t ADD CONSTRAINT chk_pos CHECK (x > 0)`
   - `ALTER TABLE t ADD CONSTRAINT fk_p FOREIGN KEY (p_id) REFERENCES p(id)`
   - `ALTER TABLE t ALTER COLUMN x SET NOT NULL`
4. Assert on `db->catalog()->GetTable("public", "t")`:
   - `chk_pos.created_commit_ts > 0`
   - `fk_p.created_commit_ts > 0`
   - `x.not_null_commit_ts > 0`
5. Derive `LogicalProperties` on `LogicalGet(t)` with `snapshot_read_ts = chk_pos.created_commit_ts - 1` vs `UINT64_MAX`: assert `IsNonNull(x)` is `false` for the older snapshot and `true` for the current snapshot.
6. Verify JSON persistence round-trip: reopen `Database` from the same data directory and re-check that all three `created_commit_ts`/`not_null_commit_ts` timestamps persisted unchanged.

- [ ] **Step 2: Build and verify the new test fails to compile (missing fields)**

Run: `cmake --build build -j 4`
Expected: FAIL mentioning `created_commit_ts` / `not_null_commit_ts`.

- [ ] **Step 3: Implement MVCC constraint commit timestamps, JSON codec, DDL commit stamping, `LogicalProperties` guard, and `Session` Plan Cache gating**

1. Add `uint64_t not_null_commit_ts = 0` to `ColumnDef`, `uint64_t created_commit_ts = 0` to `CheckConstraintDef` and `ForeignKeyConstraintDef`, and pending stamp vectors to `TableOverlayMutationFlags` in `src/catalog/catalog_types.hpp`.
2. Update `src/catalog/catalog_codec.cpp` to emit `"not_null_commit_ts"` / `"created_commit_ts"` when non-zero (or unconditionally on checks/FKs) and parse them optionally (defaulting to `0` when absent).
3. Update `src/catalog/catalog.hpp`, `src/catalog/catalog_txn_overlay.cpp`, and `src/txn/txn_manager.cpp` so `CatalogCommitPlan` carries `created_check_keys`, `created_fk_keys`, and `set_not_null_col_keys`, and `SerializeStampedTableForCommit` + `ApplyTxnOverlayCommit` stamp `effective_commit_ts` atomically onto surviving entries (mirroring `created_index_keys` exactly).
4. Update `src/server/session_alter_table.cpp`:
   - `HandleSetOrDropNotNull`: record `col_id` in `newly_set_not_null_col_ids` on `SET NOT NULL`; reset `not_null_commit_ts = 0` and record in `dropped_not_null_col_ids` on `DROP NOT NULL`.
   - `HandleAddCheck`: record `cname` in `newly_added_check_names`.
   - `HandleAddForeignKey`: record `fk.fk_id` in `newly_added_fk_ids`.
   - `HandleAddColumn`: record any inline `CHECK`, `FOREIGN KEY`, and non-NULL `col_id` in `flags`.
5. Update `src/optimizer/logical_properties.cpp` (`PopulateBaseTableScanConstraints`): add schema `NOT NULL` to `non_null_bindings` only when `!col.nullable && col.not_null_commit_ts <= snapshot_read_ts`.
6. Update `src/server/session.hpp` & `src/server/session.cpp`: compute `max_meta_created_commit_ts` across referenced tables' `min_compatible_read_ts`, `indexes`, `check_constraints`, `foreign_keys`, and `columns[i].not_null_commit_ts`, and gate `AnyMetadataHiddenBySnapshot` on the same set.

- [ ] **Step 4: Build (0 warnings) and run MVCC + alter/catalog/session tests**

Run:
- `cmake --build build -j 4` (Expected: 0 warnings)
- `ctest --test-dir build -R "Phase42b|AlterTruncate|LogicalProperties|PlanCache|TxnConcurrency" -j 4 --output-on-failure` (Expected: 100% PASS)

- [ ] **Step 5: Commit Task 1**

```bash
git add src/catalog/ src/txn/txn_manager.cpp src/server/session*.cpp src/server/session.hpp src/optimizer/logical_properties.cpp tests/unit/phase4_2b_constraint_rewrites_test.cpp CMakeLists.txt
git commit -m "feat(catalog,optimizer): track MVCC commit timestamps for CHECK, FK, and NOT NULL constraints"
```

---

### Task 2: PG-16 Polymorphic `any_value(x)` Aggregate Function

**Files:**
- Modify: `src/function/aggregate_functions.cpp`
- Modify: `tests/unit/phase4_2b_constraint_rewrites_test.cpp`

**Interfaces:**
- Produces: Registered `"any_value"` (`explain_name = "ANY_VALUE"`) in `FunctionRegistry::Instance().LookupAggregate("any_value")` supporting every RockSQL `LogicalType`, `NULL` skipping, parallel `combine`, and HashAgg spill `serialize`/`deserialize`/`dynamic_bytes`.

- [ ] **Step 1: Write failing unit test `Phase42bConstraintRewritesTest.AnyValueAggregateAllTypesNullsParallelAndSpill`**

Test in `tests/unit/phase4_2b_constraint_rewrites_test.cpp`:
1. Table with columns of `INT4`, `INT8`, `FLOAT8`, `NUMERIC(10, 2)`, `TEXT`, `BOOLEAN`, `DATE`, `TIMESTAMP`, `INTERVAL`, `JSONB`, `INT[]`, and a composite `STRUCT` type.
2. Verify `SELECT any_value(c) ...` returns the non-NULL value per group (skipping leading `NULL` rows), returns `NULL` for an all-`NULL` group, and returns 1 row of `NULL` on an empty table.
3. Verify `SELECT g, any_value(txt), any_value(arr), any_value(js) FROM ... GROUP BY g` with low `work_mem` (`SET work_mem = '64kB'`) triggering HashAgg spill round-trip and with `max_parallel_workers_per_gather = 4` triggering parallel `Combine`.

- [ ] **Step 2: Build and run test to verify it fails**

Run: `ctest --test-dir build -R "AnyValueAggregate" --output-on-failure`
Expected: FAIL (`function any_value(...) does not exist`).

- [ ] **Step 3: Implement `AnyValueState` and register `"any_value"` in `src/function/aggregate_functions.cpp`**

1. Define `struct AnyValueState { bool has_value = false; Value val; };`.
2. Implement `BindAnyValueAgg` (accepts any `LogicalType`; handles unresolved `$N` `SQL_NULL` parameter inference matching `BindMinMaxAgg`; returns `arg->return_type`).
3. Implement `InitAnyValueState`, `UpdateAnyValueState` (immediate O(1) return if `st->has_value || arg_vecs[0]->IsNull(row_idx)`), `CombineAnyValueState` (`if (!dst->has_value && src->has_value) { dst->val = src->val; dst->has_value = true; }`), `FinalizeAnyValueState`, `DestroyAnyValueState`, `SerializeAnyValueState` / `DeserializeAnyValueState` (reusing `RowCodec::EncodeRow` / `DecodeRow` on a 1-value slice so EVERY RockSQL type including `NUMERIC`, `JSONB`, `ARRAY`, `STRUCT` round-trips bit-identically!), and `DynamicBytesAnyValueState`.
4. Register `"any_value"` in `RegisterAggregateFunctions`.

- [ ] **Step 4: Build (0 warnings) and run tests**

Run:
- `cmake --build build -j 4` (Expected: 0 warnings)
- `ctest --test-dir build -R "Phase42b|FunctionRegistry|AggJoinSpill|AggFilter" -j 4 --output-on-failure` (Expected: 100% PASS)

- [ ] **Step 5: Commit Task 2**

```bash
git add src/function/aggregate_functions.cpp tests/unit/phase4_2b_constraint_rewrites_test.cpp
git commit -m "feat(function): add PostgreSQL 16 polymorphic any_value aggregate"
```

---

### Task 3: Bound `CHECK` Metadata, `ConstraintRewrites` Scaffold, Redundant `DISTINCT` Elimination & `GROUP BY` FD Pruning

**Files:**
- Modify: `src/binder/bound_stmt.hpp:289-306, 715-820`
- Modify: `src/binder/binder.cpp:262-312`
- Modify: `src/binder/bind_select.cpp:395-405` (and `BoundSelect::table` binding if applicable)
- Modify: `src/binder/bind_dml.cpp:855-936` (`BoundDeleteStmt`)
- Modify: `src/binder/bound_expr_utils.cpp:200-210` (`CloneTableRef`)
- Modify: `src/planner/logical_plan.hpp:264-325` (`LogicalGet::check_constraints`, `LogicalIndexScan::check_constraints`)
- Modify: `src/planner/logical_planner.cpp:425-460, 1750-1765, 2035-2045, 2100-2112`
- Modify: `src/optimizer/index_selection.cpp` (preserve `check_constraints` when replacing `LogicalGet` with `LogicalIndexScan`)
- Modify: `src/optimizer/optimizer_context.hpp:97-109` (`OptimizerConfig::enable_constraint_rewrites = true`)
- Modify: `src/optimizer/optimizer.hpp`, `src/optimizer/optimizer.cpp:760-805`
- Create: `src/optimizer/constraint_rewrites.hpp`, `src/optimizer/constraint_rewrites.cpp`
- Modify: `CMakeLists.txt`
- Modify: `tests/unit/phase4_2b_constraint_rewrites_test.cpp`

**Interfaces:**
- Consumes: `LogicalPropertyDeriver`, `LogicalProperties::{HasUniqueKeySubsetOf, Determines}`, `FunctionRegistry::LookupAggregate("any_value")`.
- Produces:
  - `BoundCheckConstraint::created_commit_ts`
  - `LogicalGet::check_constraints` & `LogicalIndexScan::check_constraints` (optimizer-only metadata, NOT visited by `ForEachLogicalNodeExpr` or `PruneColumnsInPlan`)
  - `OptimizerConfig::enable_constraint_rewrites`
  - `std::unique_ptr<LogicalPlanNode> ApplyConstraintRewritesInPlan(std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx)`

- [ ] **Step 1: Write failing unit tests for `DISTINCT` elimination & `GROUP BY` FD pruning**

Add `TEST(Phase42bConstraintRewritesTest, RedundantDistinctEliminationAndGroupByFdPruning)` in `tests/unit/phase4_2b_constraint_rewrites_test.cpp`:
1. `SELECT DISTINCT id, name FROM dept` (PK `id`): optimized logical plan has **no** `LogicalDistinct`; exact result parity.
2. `SELECT DISTINCT email FROM users` where `email` is `UNIQUE` (nullable, `NULLS DISTINCT`): `LogicalDistinct` MUST be **kept**; multiple `NULL` rows collapse to 1 `NULL`.
3. `SELECT DISTINCT email FROM users WHERE email IS NOT NULL`: `LogicalDistinct` IS eliminated (strict unique promoted via `non_null_bindings`).
4. `SELECT DISTINCT a FROM (SELECT a, COUNT(*) FROM t GROUP BY a) s` and `SELECT DISTINCT x FROM (SELECT x FROM t LIMIT 1) s`: `LogicalDistinct` eliminated.
5. `SELECT d.id, d.name, COUNT(*) FROM dept d JOIN emp e ON d.id = e.dept_id GROUP BY d.id, d.name`: `LogicalAggregate::group_by.size() == 1` (`d.id` only) and `aggregates` contains `ANY_VALUE(d.name)`; exact query results match `enable_constraint_rewrites = false`.
6. Unreferenced redundant grouping key: `SELECT d.id, COUNT(*) FROM dept d GROUP BY d.id, d.name`: `group_by.size() == 1`, `aggregates.size() == 1` (`d.name` dropped cleanly, no `ANY_VALUE` added).
7. Positional-order boundary preservation (Review Focus #5): `SELECT * FROM (SELECT d.id, d.name, COUNT(*) AS cnt FROM dept d GROUP BY d.id, d.name) sub` returns exact columns `(id, name, cnt)` in original order.
8. Negative guards: `GROUP BY ROLLUP(d.id, d.name)` NOT pruned; single-key `GROUP BY c` on an empty table with `WHERE c = 1` NOT pruned to 0 keys (returns 0 rows, NOT 1 row!).

- [ ] **Step 2: Build and run test to verify it fails**

Run: `ctest --test-dir build -R "RedundantDistinctEliminationAndGroupByFdPruning" --output-on-failure`
Expected: FAIL (compile error / `LogicalDistinct` not removed / `group_by.size() == 2`).

- [ ] **Step 3: Wire bound `CHECK` metadata (`Binder -> LogicalGet`), create `constraint_rewrites.{hpp,cpp}`, wire into Stage 2, and implement Rewrites 3 & 4**

1. Propagate `created_commit_ts` into `BoundCheckConstraint` in `BindTableCheckConstraints`, attach bound checks on `BoundBaseTableRef`, `BoundDeleteStmt`, and `BoundSelect`, and clone into `LogicalGet` (`MakeFullTableGet` / `MakeUserTableGet` / `BuildFromPlan`) and `LogicalIndexScan`. Ensure `ForEachLogicalNodeExpr` and `PruneColumnsInPlan` do NOT visit `check_constraints`.
2. Add `bool enable_constraint_rewrites = true;` to `OptimizerConfig` (included in `operator==` for Plan Cache invalidation).
3. Create `src/optimizer/constraint_rewrites.hpp` and `src/optimizer/constraint_rewrites.cpp` (registered in `CMakeLists.txt`) implementing:
   - Top-down `needed_bindings` collection (handling `CTE_ANCHOR -> CTE_SCAN`, `LOCK_ROWS` PK bindings, `LogicalDependentJoin::correlated_bindings`, `LogicalUpdate`/`LogicalDelete` target & `RETURNING` bindings, and conservative `SubtreeHasSubqueryExpr` guard).
   - Rewrite 3 (Redundant `DISTINCT` elimination using `HasUniqueKeySubsetOf(out_set, /*require_strict=*/true)`).
   - Rewrite 4 (`GROUP BY` FD pruning for `grouping_sets.empty() && grouping_func_args.empty()`, greedy right-to-left keeping `>= 1` key, converting referenced pruned keys to `ANY_VALUE` while preserving `ColumnBinding`, dropping unreferenced pruned keys, wrapping passthrough `LogicalProjection` iff `parent_requires_positional_order`).
4. Wire `ApplyConstraintRewritesInPlan(std::move(plan), ctx)` into `Optimizer::Optimize` Stage 2 (guarded by `ctx.config.enable_constraint_rewrites`) right between `ApplyEquivalenceClassesInPlan` and `FoldConstantsAndSimplifyPlan`.

- [ ] **Step 4: Build (0 warnings) and run tests**

Run:
- `cmake --build build -j 4` (Expected: 0 warnings)
- `ctest --test-dir build -R "Phase42b|OptimizerTest|LogicalProperties" -j 4 --output-on-failure` (Expected: 100% PASS)

- [ ] **Step 5: Commit Task 3**

```bash
git add src/binder/ src/planner/ src/optimizer/ CMakeLists.txt tests/unit/phase4_2b_constraint_rewrites_test.cpp
git commit -m "feat(optimizer): add ConstraintRewrites pass with DISTINCT elimination, GROUP BY FD pruning, and bound CHECK metadata"
```

---

### Task 4: Redundant `LEFT` / `RIGHT JOIN` Elimination & `FK + NOT NULL` `INNER JOIN` Elimination

**Files:**
- Modify: `src/optimizer/constraint_rewrites.cpp`
- Modify: `tests/unit/phase4_2b_constraint_rewrites_test.cpp`

**Interfaces:**
- Consumes: `LogicalPropertyDeriver`, `LogicalProperties::{HasUniqueKeySubsetOf, IsNonNull, max_one_row}`, `IsExactFdType`, `optimizer_detail::{MayRaiseRuntimeError, SubstituteColumnBindings}`, `ForeignKeyConstraintDef::created_commit_ts`, `TableCatalogEntry::min_compatible_read_ts`.
- Produces: Rewrites 1 & 2 active inside `ApplyConstraintRewritesInPlan`, including safe `LogicalUpdate`/`LogicalDelete` `extra_returning_bindings` suffix compaction and `LogicalDependentJoin` / `UPDATE ... FROM ... RETURNING` substitution barriers.

- [ ] **Step 1: Write failing unit tests for Rewrites 1 & 2**

Add `TEST(Phase42bConstraintRewritesTest, RedundantLeftRightAndFkInnerJoinElimination)` in `tests/unit/phase4_2b_constraint_rewrites_test.cpp`:
1. **Rewrite 1 (`LEFT` / `RIGHT JOIN`) positive cases**:
   - `SELECT o.id, o.amt FROM orders o LEFT JOIN customers c ON o.cust_id = c.id` (PK on `c.id`) -> `LogicalJoin` eliminated!
   - Symmetric `RIGHT JOIN`: `SELECT o.id FROM customers c RIGHT JOIN orders o ON c.id = o.cust_id` -> `LogicalJoin` eliminated!
   - Nullable `UNIQUE` (`NULLS DISTINCT`) on `c.code` with SQL `=` -> `LogicalJoin` eliminated!
   - `max_one_row` RHS (`LEFT JOIN (SELECT id FROM customers LIMIT 1) sub ON TRUE`) -> `LogicalJoin` eliminated!
2. **Rewrite 1 negative guards (Review Focus #3)**:
   - Right column referenced (`SELECT o.id, c.name ...`) -> join KEPT.
   - Non-unique right column -> join KEPT.
   - Faulting `ON` (`ON o.cust_id = c.id AND 10 / o.y > 1`) -> join KEPT, raises `22012`.
   - Overflowing aggregate in RHS (`LEFT JOIN (SELECT id, SUM(big_v) FROM big_t GROUP BY id) s ON o.cust_id = s.id` where `big_t` sums past `INT8_MAX`) -> join KEPT, raises `22003`!
   - `VOLATILE` RHS (`LEFT JOIN (SELECT id, nextval('s') FROM customers) s`) -> join KEPT, sequence advances.
   - `FOR UPDATE OF c` -> join KEPT.
3. **Rewrite 2 (`FK + NOT NULL` `INNER JOIN`) positive cases**:
   - Single-column `FK` + schema `NOT NULL` (`SELECT o.id FROM orders o JOIN customers c ON o.cust_id = c.id`) -> join eliminated!
   - Parent key column substitution (`SELECT o.id, c.id AS cid FROM orders o JOIN customers c ON o.cust_id = c.id ORDER BY c.id`) -> join eliminated, `cid` alias and values preserved!
   - Nullable `FK` column made non-null by `WHERE o.cust_id IS NOT NULL` -> join eliminated!
   - Composite 2-column `FK`, self-referential `FK` (`emp e JOIN emp m ON e.mgr_id = m.id`), identical-`(p,s)` `NUMERIC(10,2)` FK substitution, and 2-hop chain (`orders -> customers -> regions` converging across Stage 2 iterations).
4. **Rewrite 2 negative guards (Review Focus #2 & #3)**:
   - Nullable `FK` without `NOT NULL` predicate (with a row having `cust_id IS NULL`) -> join KEPT, NULL-FK row filtered out!
   - Filtered parent (`WHERE c.active = TRUE`) -> join KEPT.
   - Parent non-key column referenced (`SELECT o.id, c.name`) -> join KEPT.
   - Faulting/volatile wrapper projection on parent (`JOIN (SELECT id, 10 / z FROM customers) c`) -> join KEPT, raises `22012`!
   - Mismatched `NUMERIC(10, 2)` vs `NUMERIC(10, 4)` or `FLOAT8` (`-0.0`/`+0.0`) parent key referenced -> join KEPT.
   - `UPDATE orders SET cust_id = 2 FROM customers c WHERE orders.cust_id = c.id RETURNING orders.cust_id, c.id` -> returns `(2, 1)` (pre-update `c.id = 1`, NOT `2`!).
   - `UPDATE orders SET amt = 99 FROM customers c WHERE orders.cust_id = c.id RETURNING orders.id` (unreferenced `c`) -> succeeds cleanly with zero `PhysicalPlanner` error!
   - `LATERAL` / `LogicalDependentJoin` referencing parent key via `correlated_bindings` -> join KEPT.

- [ ] **Step 2: Build and run test to verify it fails**

Run: `ctest --test-dir build -R "RedundantLeftRightAndFkInnerJoinElimination" --output-on-failure`
Expected: FAIL (joins not eliminated).

- [ ] **Step 3: Implement Rewrites 1 & 2 in `src/optimizer/constraint_rewrites.cpp`**

Implement cleanly decomposed helpers following the exact preconditions in Spec §4.4 & §4.5:
1. `SubtreeIsPureAndFaultFreeForJoinElim` (including the `LogicalAggregate` non-overflowing allow-list: `aggs.empty()` or every agg in `{min, max, bool_and, bool_or, any_value}` with pure args/filter).
2. `TryEliminateOuterJoin` (handles `LEFT` and symmetric `RIGHT`, checks `needed_bindings`, `preserve_all`, `max_one_row` / `UniqueKey` matching SQL `=` vs `IS NOT DISTINCT FROM`, pure `ON` & `N`).
3. `TraceUnfilteredParentBaseScan` (enforces unfiltered `LogicalGet`, all wrapper projection exprs pure & fault-free, direct `BoundColumnRefExpr` passthrough for parent key cols).
4. `TraceBaseColumnOrigin` (traces `c_bind[i]` directly through `BoundColumnRefExpr` passthroughs to originating `LogicalGet` + `col_id`).
5. `TryEliminateFkInnerJoin` (checks both `(left=C, right=R)` and `(left=R, right=C)`, MVCC `fk.created_commit_ts <= ctx.snapshot_read_ts` & `parent->min_compatible_read_ts <= ctx.snapshot_read_ts`, exact `k` FK equalities with `c_type == r_type` & zero casts, `C_props.IsNonNull(c_bind[i])`, `R_props.HasUniqueKeySubsetOf`, `IsExactFdType` for referenced key substitution, `UPDATE ... FROM ... RETURNING` & `LogicalDependentJoin` & `BoundSubqueryExpr` barriers, and upward `ColumnBinding` substitution unwind).
6. Compact `LogicalUpdate`/`LogicalDelete`'s `extra_returning_bindings` suffix whenever `children[0]->bindings` shrinks after eliminating an unreferenced `FROM` join.

- [ ] **Step 4: Build (0 warnings) and run tests**

Run:
- `cmake --build build -j 4` (Expected: 0 warnings)
- `ctest --test-dir build -R "Phase42b|OptimizerTest|UpsertAndJoinDml|Subquery|Lateral" -j 4 --output-on-failure` (Expected: 100% PASS)

- [ ] **Step 5: Commit Task 4**

```bash
git add src/optimizer/constraint_rewrites.cpp tests/unit/phase4_2b_constraint_rewrites_test.cpp
git commit -m "feat(optimizer): add redundant LEFT/RIGHT and FK+NOT NULL INNER JOIN elimination"
```

---

### Task 5: 3VL `CHECK`-Constraint Contradiction Pruning

**Files:**
- Modify: `src/optimizer/constraint_rewrites.cpp`
- Modify: `tests/unit/phase4_2b_constraint_rewrites_test.cpp`

**Interfaces:**
- Consumes: `LogicalGet::check_constraints` (`BoundCheckConstraint` with `created_commit_ts`), `TableCatalogEntry::min_compatible_read_ts`, `ColumnDef::not_null_commit_ts`, `optimizer_detail::MayRaiseRuntimeError`, `Value` comparison semantics.
- Produces: Rewrite 5 active inside `ApplyConstraintRewritesInPlan`, folding provably unsatisfiable `LogicalFilter(..., LogicalGet)` stacks to empty `LogicalValues` preserving exact `(schema, bindings)`.

- [ ] **Step 1: Write failing unit tests for Rewrite 5 (`CHECK` contradiction pruning)**

Add `TEST(Phase42bConstraintRewritesTest, CheckConstraintThreeValuedContradictionPruning)` in `tests/unit/phase4_2b_constraint_rewrites_test.cpp`:
1. Single-column range & equality: `CHECK (x > 0 AND x <= 100)` vs `WHERE x <= 0`, `WHERE x = 101`, `WHERE x > 200` -> folds to empty `LogicalValues` (`EXPLAIN` shows `Values`, zero `SeqScan`).
2. `SELECT COUNT(*) FROM t WHERE x <= 0` -> returns **1 row with `0`** (ungrouped aggregate over empty `LogicalValues`).
3. 3VL `NULL` safety (Review Focus #4):
   - Nullable `x` with `CHECK (x > 0)` + `WHERE x IS NULL` -> MUST NOT fold (returns NULL row!).
   - `CHECK (x IS NOT NULL AND x > 0)` + `WHERE x IS NULL` -> folds to empty `LogicalValues`!
   - Schema `NOT NULL` column `id` + `WHERE id IS NULL` -> folds to empty `LogicalValues`!
   - `CHECK (x IN (1, NULL))` + `WHERE x = 5` -> MUST NOT fold (`5 IN (1, NULL)` is `UNKNOWN`, passes `CHECK`!).
4. `CHECK` with `IN` / `OR` / `NOT` & large query `IN` > 32 items (Review Focus #4):
   - `CHECK (status IN ('open', 'closed'))` + `WHERE status = 'archived'` -> folds!
   - `CHECK (x > 1000)` + `WHERE x IN (1, 2, ..., 80)` (>32 items) -> folds via O(N) homogeneous `OR`-chain `in_set` extraction!
   - `CHECK (x > 0 OR y > 0)` + `WHERE x <= 0` -> MUST NOT fold; `WHERE x <= 0 AND y <= 0` -> folds!
   - `CHECK (NOT (x = 5))` + `WHERE x = 5` -> folds!
   - General `WHERE` `OR` disjunction: `CHECK (x > 0)` + `WHERE (x < 0 AND y = 1) OR (x = 0 AND y = 2)` -> folds!
5. Cross-column `CHECK (a < b)`:
   - `WHERE a >= 10 AND b <= 5` -> folds!
   - `WHERE a = b` -> folds!
6. Fault/volatile prefix guard (Review Focus #3):
   - `WHERE 10 / y > 1 AND x = -5` (unsafe BEFORE contradiction) -> MUST NOT fold, raises `22012`!
   - `WHERE x = -5 AND 10 / y > 1` (safe prefix contradicts `CHECK (x > 0)`) -> folds cleanly, returns 0 rows!
7. DML target scans: `UPDATE t SET y = 1 WHERE x <= 0` and `DELETE FROM t WHERE x <= 0` fold cleanly to 0 affected rows.

- [ ] **Step 2: Build and run test to verify it fails**

Run: `ctest --test-dir build -R "CheckConstraintThreeValuedContradictionPruning" --output-on-failure`
Expected: FAIL (`LogicalValues` not produced; `LogicalGet` still present).

- [ ] **Step 3: Implement `ScanFactBase` and 3VL `IsGuaranteedFalse` / `IsGuaranteedTrue` refutation in `src/optimizer/constraint_rewrites.cpp`**

1. Build `ScanFactBase` from the left-to-right **safe prefix** of a `LogicalFilter(..., LogicalGet)` stack + MVCC-visible schema `NOT NULL` columns (`!col.nullable && col.not_null_commit_ts <= ctx.snapshot_read_ts`), extracting:
   - `is_known_null`, `is_known_not_null`, `eq_const`, `neq_consts`, `(lower_bound, upper_bound)`, homogeneous `OR`-chain `in_set` (any arity, zero `NULL` literals), and column-pair relations (`=`, `!=`, `<`, `<=`).
2. Gate folding on `get.table->min_compatible_read_ts <= ctx.snapshot_read_ts`, and gate each `BoundCheckConstraint` on `chk.created_commit_ts <= ctx.snapshot_read_ts` and `!Volatile/Subquery/Param`.
3. Implement `IsGuaranteedFalse` and dual `IsGuaranteedTrue` (exact 3VL for `CONSTANT`, `AND`, `OR`, `NOT`, `IS_NULL`, `IS_NOT_NULL`, `col op const`, `col1 op col2`, refusing `NaN` and mixed types conservatively), plus bounded `m <= 32` general `OR`-branch refutation on safe prefix disjuncts.
4. Fold refuted `LogicalFilter(..., LogicalGet)` stack to `LogicalValues(top->schema, {}, top->bindings)` (preserving exact bindings for outer joins, ungrouped aggregates, and DML sinks).

- [ ] **Step 4: Build (0 warnings) and run tests**

Run:
- `cmake --build build -j 4` (Expected: 0 warnings)
- `ctest --test-dir build -R "Phase42b|Check|AlterTruncate|OptimizerTest" -j 4 --output-on-failure` (Expected: 100% PASS)

- [ ] **Step 5: Commit Task 5**

```bash
git add src/optimizer/constraint_rewrites.cpp tests/unit/phase4_2b_constraint_rewrites_test.cpp
git commit -m "feat(optimizer): add 3VL CHECK-constraint contradiction pruning"
```

---

### Task 6: Phase 4.2b Integration Suite, MVCC Plan Cache Concurrency Tests & Roadmap Ledger Sync

**Files:**
- Create: `tests/integration/phase4_2b_integration_test.cpp`
- Modify: `CMakeLists.txt`
- Modify: `docs/superpowers/specs/2026-12-03-optimizer-v2-roadmap-and-refactoring.md`

**Interfaces:**
- Consumes: Complete Phase 4.2b pipeline (Tasks 1–5).

- [ ] **Step 1: Write `tests/integration/phase4_2b_integration_test.cpp` and register in `CMakeLists.txt`**

Cover end-to-end SQL + `EXPLAIN` + `enable_constraint_rewrites` A/B parity across 3 integration tests:
1. `Phase42bIntegrationTest.CombinedConstraintRewritesViewsCtesAndConvergence`:
   - Star schema (`regions <- customers <- orders`, plus `CHECK` constraints) with views & CTEs combining redundant `LEFT JOIN` + multi-hop `FK` `INNER JOIN` + `DISTINCT` + `GROUP BY` FD pruning (`ANY_VALUE`) + `CHECK` folding; assert `stats.rewrite_converged == true`, verify `EXPLAIN`, and assert identical result sets against `enable_constraint_rewrites = false`.
2. `Phase42bIntegrationTest.DmlReturningAndCheckPruningEndToEnd`:
   - `UPDATE ... FROM ... RETURNING` (both referenced parent key returning pre-update value and unreferenced eliminated `FROM` join), `DELETE ... USING ... RETURNING`, and `UPDATE`/`DELETE` folded by `CHECK` contradiction.
3. `Phase42bIntegrationTest.MvccRepeatableReadAndPreparedPlanCacheIsolation`:
   - Concurrent `REPEATABLE READ` transaction `T_old` pinned BEFORE `T_ddl` commits:
     - `UPDATE` + `ALTER TABLE ADD CHECK (x > 0)` (verify `T_old` still sees historical `-5` row with `WHERE x < 0`, NOT pruned!).
     - `UPDATE` + `ALTER TABLE ADD FOREIGN KEY` + `SET NOT NULL` (verify `T_old` does NOT eliminate `INNER JOIN` on historical orphan/NULL rows!).
     - `ALTER TABLE ADD COLUMN z INT CHECK (z > 0)` (bumping `min_compatible_read_ts`: verify `T_old` executing a Prepared Generic Plan compiled by a newer session STILL gets `40001 SERIALIZATION_FAILURE`, NOT 0 rows from a cached folded `Values` plan!).

- [ ] **Step 2: Update Roadmap Ledger**

Mark all four Phase 4.2b checklist items `[x]` and update the Progress Ledger row for **4.2b** to `[x] Done` with links to the spec & plan in `docs/superpowers/specs/2026-12-03-optimizer-v2-roadmap-and-refactoring.md`.

- [ ] **Step 3: Build (0 warnings) and run targeted + full verification**

Run:
- `cmake --build build -j 4` (Expected: 0 warnings)
- `ctest --test-dir build -R "Phase42b" -j 4 --output-on-failure` (Expected: 100% PASS)

- [ ] **Step 4: Commit Task 6**

```bash
git add tests/integration/phase4_2b_integration_test.cpp CMakeLists.txt docs/superpowers/specs/2026-12-03-optimizer-v2-roadmap-and-refactoring.md
git commit -m "test(optimizer): add Phase 4.2b integration suite and mark roadmap 4.2b complete"
```

- [ ] **Step 5: Whole-Branch Independent `pro` Code Review & Final Full Gate**

1. Dispatch a fresh `pro` code reviewer over the entire Phase 4.2b commit range.
2. Fix any Critical/Important/Minor findings, add regression tests, commit cleanly (`fix(...)`).
3. Run the final verification gate after the very last edit:
   - `cmake --build build -j 4` (0 warnings)
   - `ctest --test-dir build -LE e2e -j 4 --output-on-failure` (100% PASS)
   - `ctest --test-dir build -L e2e --output-on-failure` (100% PASS)
