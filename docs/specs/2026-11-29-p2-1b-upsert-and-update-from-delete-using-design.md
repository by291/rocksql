# Phase 2.1b Design: `INSERT ... ON CONFLICT (UPSERT)`, `UPDATE ... FROM`, `DELETE ... USING` & `WITH ... UPDATE / DELETE`

**Date:** 2026-11-29
**Status:** Approved
**Parent Roadmap:** [2026-11-29-sql-module-roadmap-and-refactoring.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-11-29-sql-module-roadmap-and-refactoring.md) (Phase 2, Item 1 — Part B; completes Phase 2 Item 1 together with Phase 2.1a)

---

## 1. Intent & Why

Phase 2.1a delivered `INSERT ... SELECT` and `INSERT / UPDATE / DELETE ... RETURNING` (`R4` columnar DML output streaming). To complete **Phase 2 Item 1 (Production OLTP DML Completeness)** and unblock real-world OLTP applications, ORMs, and ETL/sync pipelines, RockSQL needs the remaining PostgreSQL core DML capabilities:

1. **`INSERT ... ON CONFLICT` (`UPSERT`)**: Idempotent writes (`DO NOTHING`) and atomic insert-or-update (`DO UPDATE SET ... [WHERE ...]`) targeting either the primary key or any unique secondary index, working seamlessly with `INSERT ... VALUES`, `INSERT ... SELECT`, `WITH` CTEs, `RETURNING`, and concurrent transactions.
2. **`UPDATE ... FROM` & `DELETE ... USING`**: Multi-table join-driven updates and deletions reusing RockSQL's existing relational join planner, cost-based join reorder, hash join, index selection, column pruning, and `RETURNING` (exposing both target and joined `FROM`/`USING` columns).
3. **Top-level `WITH` CTEs on `UPDATE` and `DELETE`**: Brings `UPDATE` and `DELETE` to parity with `INSERT`'s non-recursive `WITH` CTE support (commonly paired with `UPDATE ... FROM` / `DELETE ... USING`).

---

## 2. Goals, Non-Goals & Constraints

### Goals
- **Full `INSERT ... ON CONFLICT` core PostgreSQL semantics**:
  - Arbiters:
    - Omitted arbiter (`ON CONFLICT DO NOTHING`): catches conflicts on PK and all unique secondary indexes.
    - Column-list arbiter (`ON CONFLICT (c1, c2, ...)`): order-insensitive column-set match against PK or any unique secondary index; raises `42P10` (`INVALID_COLUMN_REFERENCE`) if no matching unique index/PK exists.
    - Named constraint arbiter (`ON CONFLICT ON CONSTRAINT <name>`): matches `<table>_pkey` (for keyed tables) or any unique secondary index name; raises `42704` (`UNDEFINED_OBJECT`) if absent.
  - Actions:
    - `DO NOTHING`: skips conflicting rows silently (does not write, does not increment `INSERT 0 N`, does not emit to `RETURNING`).
    - `DO UPDATE SET ... [WHERE ...]`: requires an arbiter (`42601` if omitted); exposes target table (respecting `AS alias`) and `EXCLUDED` pseudo-relation; skips row when `WHERE` evaluates to false/NULL; supports scalar expressions and correlated/uncorrelated subqueries; counts both inserted and updated rows in `INSERT 0 N` and emits final post-insert/post-update rows to `RETURNING`.
  - Intra-statement conflict rules:
    - `DO NOTHING` skips rows colliding with an earlier row in the same statement.
    - `DO UPDATE` raises `21000` (`CARDINALITY_VIOLATION`: `"ON CONFLICT DO UPDATE command cannot affect row a second time"`) if a second row in the same statement hits a row already inserted or updated by the same statement.
  - Concurrent `ON CONFLICT` handling:
    - Under `READ COMMITTED`: acquires `EXCLUSIVE` lock on the arbiter key (PK or unique index logical key) / conflicting PK key so concurrent `INSERT ... ON CONFLICT` transactions serialize cleanly; probes `GetLatestCommittedRow` after lock acquisition and retries on concurrent delete/key-change so the second transaction observes the committed row and executes `DO NOTHING` / `DO UPDATE` without spurious `23505`.
    - Under `REPEATABLE READ` / `SERIALIZABLE`: detects concurrent conflicting commits and raises `40001` (`SERIALIZATION_FAILURE`) per snapshot isolation.
- **Full `UPDATE ... FROM` & `DELETE ... USING` with optimizer integration**:
  - Arbitrary `FROM` / `USING` table expressions (base tables, aliases, explicit `JOIN`s, derived subqueries, CTEs, table functions, comma cross joins).
  - Standard join logical plan (`LogicalJoin(CROSS, MakeFullTableGet(target), BuildFromPlan(from_ref)) -> [LogicalFilter(where)]`), allowing `PredicatePushdown`, `JoinOrder`, `IndexSelection`, and `ColumnPruning` to optimize join strategy (e.g. `HashJoin` with small `FROM` table on build side, `IndexScan` on `FROM` or target, pruning unused `FROM` columns).
  - Target column slot indirection (`target_col_slots` lowered from `ColumnBinding` in `PhysicalPlanner`) so `JoinOrder` may reorder the target table to either side of a join without breaking DML execution.
  - PostgreSQL duplicate target-row deduplication: if a target row matches multiple `FROM`/`USING` rows, only the **first** join match updates/deletes that target row (subsequent matches for the same `old_pk_key` are skipped cleanly).
  - Full `RETURNING` visibility: `RETURNING` may reference both the target table (post-update or pre-delete user columns, never hidden `_rowid`) AND joined `FROM`/`USING` columns, including across `PhysicalUpdate`'s spillable PK/UNIQUE-shifting slow path.
  - Multi-table concurrency policy: `allow_single_table_epq = false` when `has_from_clause == true` (raises `40001` on concurrent modification of a matched target row, matching RockSQL's existing multi-table `SELECT ... FOR UPDATE` policy).
- **Top-level non-recursive `WITH` CTEs on `UPDATE` and `DELETE`**:
  - Consistent with `INSERT`'s `WITH` support; CTEs are visible in `FROM`/`USING`, `SET`, `WHERE`, and `RETURNING` (and walked by `MdlExtractor`).
- **Zero regressions & zero overhead on existing single-table DML**:
  - `INSERT` without `ON CONFLICT` performs zero extra row locks or `ON CONFLICT` allocations.
  - Single-table `UPDATE` / `DELETE` without `FROM` / `USING` keeps identity target slots, zero `seen_target_pks` allocation, full single-table `READ COMMITTED` EPQ, and unchanged `EXPLAIN` output.

### Non-Goals
- Partial unique index arbiters (`ON CONFLICT (col) WHERE index_pred`) — rejected with `0A000` (RockSQL does not yet have partial indexes).
- Expression index arbiters (`ON CONFLICT ((lower(email)))`) — rejected with `0A000`.
- Data-modifying CTEs (`WITH d AS (DELETE FROM t RETURNING *) ...`) and `WITH RECURSIVE` — rejected with `0A000` (deferred to Phase 3).
- Full multi-table EvalPlanQual (re-joining concurrent updates across `FROM`/`USING` tables) — follows RockSQL's existing multi-table `40001` policy.
- `SQL MERGE` statement — out of scope for Phase 2.1b.

### Constraints
- C++20 with `-Wall -Wextra -Wpedantic` (zero compiler warnings).
- Clean code style with logical blank lines and detailed explanatory comments.
- All `ColumnBinding` invariants (`R1`) and planner-time subquery pre-planning (`R6-b`) must be strictly preserved.
- All unit, integration, `sqllogictest`, and `psycopg3` E2E tests must pass 100%.

---

## 3. Approaches Considered

### 3.1 `INSERT ... ON CONFLICT` Strategy

| Approach | Summary | Trade-offs |
|---|---|---|
| **Approach A (Selected)** | Full arbiter resolution (omitted / column-list / `ON CONSTRAINT`) across PK and all UNIQUE secondary indexes; `DO NOTHING` + `DO UPDATE SET ... [WHERE ...]` with `EXCLUDED` binding; lock-assisted `READ COMMITTED` concurrent conflict detection (`GetLatestCommittedRow` + retry) and `21000` intra-statement duplicate guard. | Covers real-world OLTP / ORM `UPSERT` (both PK and unique key constraints, concurrent upserts, `RETURNING`), cleanly reuses `KeyCodec::DecodeIndexEntry`, `CheckPostLockRow`, and `DmlReturningState`. |
| **Approach B (Rejected)** | PK-only arbiter with snapshot-only conflict lookup (`txn_->Get`). | Simpler, but cannot support `ON CONFLICT (email) DO UPDATE` or concurrent `READ COMMITTED` upserts without throwing `23505`. |

### 3.2 `UPDATE ... FROM` / `DELETE ... USING` Strategy

| Approach | Summary | Trade-offs |
|---|---|---|
| **Approach A (Selected)** | Standard `LogicalJoin(CROSS, target, from_plan) -> Filter` child tree + `ColumnBinding`-based `target_col_slots` & `extra_returning_col_slots` lowered in `PhysicalPlanner`, allowing full Optimizer reuse (`PredicatePushdown`, `JoinOrder`, `IndexSelection`, `ColumnPruning`), `seen_target_pks` deduplication, and `RETURNING` access to both target and `FROM`/`USING` columns (including spilled slow-path `UPDATE`). | Optimal join plans (can build HashJoin on small `FROM` table), full PostgreSQL `RETURNING` semantics, and preserves clean `R1` `ColumnBinding` architecture. |
| **Approach B (Rejected)** | Fixed left-deep join locking target columns to `0..total_cols-1`, disabling `JoinOrder` and restricting `RETURNING` to target-only columns. | Poor performance when updating a large table from a small staging table, and incompatible with `RETURNING t.*, s.val`. |

---

## 4. Detailed Architecture & Component Design

### 4.1 Error Codes (`src/common/status.hpp`)
- Add `SqlState::INVALID_COLUMN_REFERENCE` (`"42P10"`) for `ON CONFLICT` column-list specifications that match no PK or unique index.
- Reuse existing `SqlState::CARDINALITY_VIOLATION` (`"21000"`), `SqlState::UNDEFINED_OBJECT` (`"42704"`), `SqlState::AMBIGUOUS_COLUMN` (`"42702"`), `SqlState::UNIQUE_VIOLATION` (`"23505"`), `SqlState::SERIALIZATION_FAILURE` (`"40001"`).

### 4.2 Parser & AST (`src/parser/ast.hpp`, `src/parser/parse_stmt.cpp`)

#### `INSERT ... ON CONFLICT`
- Add `ast::OnConflictAction { NONE, DO_NOTHING, DO_UPDATE }` and `ast::OnConflictClause`:
  ```cpp
  struct OnConflictClause {
    OnConflictAction action = OnConflictAction::NONE;
    std::vector<std::string> arbiter_columns;
    std::string constraint_name;
    std::vector<UpdateAssignment> assignments;
    std::unique_ptr<Expr> where_clause;
  };
  ```
- Attach `std::optional<OnConflictClause> on_conflict;` to `ast::InsertStmt`.
- In `ParseInsertStmt`, parse `stmt.on_conflict_clause` via `ParseOnConflictClause`:
  - Map `ONCONFLICT_NOTHING` -> `DO_NOTHING`, `ONCONFLICT_UPDATE` -> `DO_UPDATE`.
  - If `clause.infer != nullptr`:
    - Reject `infer->where_clause != nullptr` with `0A000` (`partial index predicate in ON CONFLICT`).
    - Extract `conname` into `constraint_name`.
    - For each `PgQuery__IndexElem` in `infer->index_elems`: reject `elem.expr != nullptr`, non-empty `collation`/`opclass`/`opclassopts`, or non-default ordering with `0A000`; push `PbStr(elem.name)` into `arbiter_columns`.
  - For `DO_UPDATE`:
    - Parse `clause.target_list` into `assignments` using the same `ResTarget` logic as `ParseUpdateStmt` (rejecting indirection with `0A000`).
    - Parse optional `clause.where_clause` into `where_clause`.
  - For `DO_NOTHING`: reject non-empty `target_list` or non-null `where_clause` with `42601`.

#### `UPDATE ... FROM`, `DELETE ... USING` & `WITH` CTEs
- Extend `ast::UpdateStmt`:
  - `std::vector<CteDef> ctes;`
  - `std::unique_ptr<TableExpr> from_expr;` (parsed from `stmt.from_clause`, folding comma-separated items left-deep as `JoinType::CROSS`, identical to `ParseSelectStmtNode`).
- Extend `ast::DeleteStmt`:
  - `std::vector<CteDef> ctes;`
  - `std::unique_ptr<TableExpr> using_expr;` (parsed from `stmt.using_clause`, folding comma-separated items left-deep as `JoinType::CROSS`).
- In `ParseUpdateStmt` and `ParseDeleteStmt`, parse `stmt.with_clause` via existing `ParseWithClause` (rejecting `WITH RECURSIVE` as already done).

### 4.3 MDL Extraction (`src/server/mdl_extractor.cpp`)
- `StmtKind::INSERT`: walk `s.on_conflict->assignments[*].value` and `s.on_conflict->where_clause` under `insert_ctes`.
- `StmtKind::UPDATE`: build sequential `update_ctes` from `s.ctes`, walk `s.from_expr` under `update_ctes`, then walk `s.assignments`, `s.where_clause`, and `s.returning` under `update_ctes`.
- `StmtKind::DELETE`: build sequential `delete_ctes` from `s.ctes`, walk `s.using_expr` under `delete_ctes`, then walk `s.where_clause` and `s.returning` under `delete_ctes`.

### 4.4 Binder (`src/binder/bound_stmt.hpp`, `src/binder/binder.cpp`)

#### `BoundOnConflict` on `BoundInsert`
```cpp
enum class OnConflictArbiterKind : uint8_t {
  ANY_UNIQUE = 0,     // `ON CONFLICT DO NOTHING` with no arbiter
  PRIMARY_KEY = 1,    // Matched table's explicit PRIMARY KEY
  UNIQUE_INDEX = 2,   // Matched a specific UNIQUE secondary index
};

struct BoundOnConflict {
  ast::OnConflictAction action = ast::OnConflictAction::NONE;
  OnConflictArbiterKind arbiter_kind = OnConflictArbiterKind::ANY_UNIQUE;
  uint32_t arbiter_index_id = 0;  // Valid when arbiter_kind == UNIQUE_INDEX
  uint64_t excluded_table_index = ColumnBinding::kInvalidTableIndex;
  std::vector<BoundUpdateAssignment> assignments;
  std::unique_ptr<BoundExpr> where_expr;
};
```
- **Arbiter validation & matching**:
  - `DO_UPDATE` with neither `arbiter_columns` nor `constraint_name` -> `42601` (`SYNTAX_ERROR`).
  - `ON CONSTRAINT <name>`:
    - If `!table->has_hidden_rowid && name == table->table_name + "_pkey"` -> `PRIMARY_KEY`.
    - Else search `table->indexes` for `idx.is_unique && idx.index_name == name` -> `UNIQUE_INDEX` (`arbiter_index_id = idx.index_id`).
    - Else -> `42704` (`UNDEFINED_OBJECT`).
  - `ON CONFLICT (c1, ...)`:
    - Resolve each column name to `0 <= col_idx < user_col_count` (`42703` if missing/`_rowid`, `42601` if duplicate column in arbiter list).
    - Compare as an unordered set against `table->pk_col_indices` (when `!table->has_hidden_rowid`), then against each unique `IndexCatalogEntry`'s `key_columns[*].col_idx`.
    - No match -> `42P10` (`INVALID_COLUMN_REFERENCE`).
- **`DO UPDATE` binding**:
  - Allocate `excluded_table_index = AllocateTableIndex()`.
  - Build `conflict_ctx` (`allow_aggregates = false`, `params`, `cte_scope = cte_scope_ptr`, `catalog = &catalog`) with:
    1. Target relation binding (`table_index = bound->table_index`, alias = `stmt.alias`).
    2. `EXCLUDED` pseudo-relation binding (`schema = ""`, `table_name = "excluded"`, `alias = "excluded"`, `columns = MakeBaseTableColumns(*table)`, `table_index = excluded_table_index`).
  - Note: If the target relation itself is named/aliased `excluded`, `AddRelationBinding` rejects with `42712` (matching PG: table name `"excluded"` specified more than once). Unqualified references to columns present on the target table fail with `42702` (`AMBIGUOUS_COLUMN`), matching PostgreSQL (users qualify with `<table>.<col>` / `<alias>.<col>` or `excluded.<col>`).
  - Bind each `SET` assignment LHS (`0 <= col_idx < user_col_count`, no duplicate target col `42601`), bind RHS in `conflict_ctx` with `expected_type = col.type`, coerce with `CoerceForAssignment`.
  - Bind optional `WHERE` via `BindBooleanPredicate(oc.where_clause.get(), conflict_ctx, "WHERE")`.
  - `RETURNING` remains bound strictly in `ret_ctx` (target table only — `EXCLUDED` is NOT in scope in `RETURNING`, matching PG).

#### `BoundUpdate` & `BoundDelete` with `FROM` / `USING` and `WITH`
- Add `std::unique_ptr<BoundTableRef> from_ref;` to `BoundUpdate` and `std::unique_ptr<BoundTableRef> using_ref;` to `BoundDelete`.
- In `BindUpdate` and `BindDelete`:
  1. Build `local_cte_scope` from `stmt.ctes` via `BuildLocalCteScope` and set `ctx.cte_scope = cte_scope_ptr` (so CTEs are visible in `FROM`/`USING`, `SET`, `WHERE`, and `RETURNING` subqueries).
  2. Add the target table binding (`target_table_index`, `stmt.target.alias`) to `ctx` FIRST.
  3. If `from_expr` / `using_expr` is present:
     - Bind it via `BindTableExpr(*from_expr, catalog, params, cte_scope_ptr, /*parent_ctx=*/nullptr, &from_ctx)`.
     - Merge every `TableBinding` from `from_ctx.tables` into `ctx` via `AddTableBinding` (rejecting duplicate effective table/alias names with `42712`, matching PostgreSQL!), and append `from_ctx.columns` directly to `ctx.columns` (preserving `JOIN ... USING` coalesced column expressions).
  4. Bind `SET` assignments (in `BindUpdate`), `WHERE`, and `RETURNING` in this combined `ctx` (`allow_aggregates = false`).
     - In `RETURNING *`, `ctx.columns` expands target table columns followed by `FROM`/`USING` columns (matching PostgreSQL's `UPDATE t ... FROM s ... RETURNING *`!). Qualified `t.*` or `s.*` expands only that relation's columns.

### 4.5 Logical Plan, Optimizer & Physical Plan

#### `LogicalInsert` / `PhysicalInsertNode`
- Add `std::optional<BoundOnConflict> on_conflict;` to `LogicalInsert` and `PhysicalInsertNode` (with `CloneOnConflict` helper).
- In `ConstantFolding`: fold expressions inside `LogicalInsert::on_conflict` (`assignments` and `where_expr`).
- In `PhysicalPlanner` (`case LogicalPlanKind::INSERT`):
  - If `ins.on_conflict.has_value() && ins.on_conflict->action == ast::OnConflictAction::DO_UPDATE`:
    - Build `SlotMap conflict_slots`:
      - For `c in [0 .. user_col_count - 1]`: `{ins.table_index, c} -> c` (existing row slot)
      - For `c in [0 .. user_col_count - 1]`: `{oc.excluded_table_index, c} -> user_col_count + c` (excluded row slot)
    - Call `ResolvePhysicalExpr` on every `assign.value` and on `where_expr` using `conflict_slots` and `lctx` (automatically pre-planning any uncorrelated or correlated subqueries inside `DO UPDATE SET / WHERE` via P1.4!).
- In `ForEachPhysicalNodeExpr` (`src/planner/physical_plan.hpp`): visit `PhysicalInsertNode::on_conflict` `assignments[*].value` and `where_expr` so `EXPLAIN [ANALYZE]` and `PipelineTelemetryTable` automatically discover and render `InitPlan`/`SubPlan` inside `DO UPDATE`!
- In `Explain` (`src/planner/explain.cpp`):
  - When `on_conflict` is absent: exact unchanged format (`Insert into tbl` or `Insert into tbl (returning=true)`).
  - When `on_conflict` is present: render `on_conflict=DO NOTHING` or `on_conflict=DO UPDATE` inside the parenthesized metadata alongside `returning=true` if set (e.g. `Insert into t (on_conflict=DO UPDATE, returning=true)`).

#### `LogicalUpdate` / `LogicalDelete` & Physical Lowering
- Add `bool has_from_clause = false;` to `LogicalUpdate` and `LogicalDelete` (and `PhysicalUpdateNode` / `PhysicalDeleteNode`).
- In `LogicalPlanner`:
  - Update `BuildUpdatePlan` and `BuildDeletePlan` to return `Result<std::unique_ptr<LogicalPlanNode>>` so `BuildFromPlan(*from_ref)` errors propagate cleanly:
    - Start with `target_get = MakeFullTableGet(table, tbl_idx)`.
    - If `from_ref != nullptr` (or `using_ref != nullptr`):
      - `from_plan = BuildFromPlan(*from_ref)`
      - `cur = LogicalJoin(CROSS, std::move(target_get), std::move(from_plan))`
      - `has_from_clause = true`
    - Else: `cur = std::move(target_get)`, `has_from_clause = false`.
    - Wrap optional `LogicalFilter(where_expr, std::move(cur))`.
    - Construct `LogicalUpdate` / `LogicalDelete`:
      - When `has_returning == false`: `schema = {}`, `bindings = {}`.
      - When `has_returning == true && !has_from_clause`: `schema` = target user columns, `bindings` = `MakeSequentialBindings(tbl_idx, user_col_count)` (unchanged from P2.1a!).
      - When `has_returning == true && has_from_clause`: `schema` = `[target user columns] || [from_plan->schema]`, `bindings` = `[MakeSequentialBindings(tbl_idx, user_col_count)] || [from_plan->bindings]`.
      - Note: `where_predicate` (the EPQ shadow copy) is set to `nullptr` when `has_from_clause == true` because multi-table DML does not run single-table EPQ.
    - Wrap with `WrapDmlReturning(std::move(dml_node), returning_list)`.
- **Optimizer Updates (`ColumnPruning` & `IndexSelection`)**:
  - **`ColumnPruning` (`src/optimizer/column_pruning.cpp`)**:
    - For `LogicalUpdate` / `LogicalDelete`:
      - When `!has_from_clause`: keep existing `PruneSubtree(child, {}, /*preserve_all=*/true)` unchanged.
      - When `has_from_clause`: collect `child_needed`:
        1. ALL target table columns `{table_index, 0 .. table->columns.size() - 1}` (including hidden `_rowid`!).
        2. Every `ColumnBinding` referenced in `assignments` (for `UPDATE`).
        3. Every `ColumnBinding` in `needed` (passed from enclosing `RETURNING` `LogicalProjection`) that belongs to `from` tables.
      - Call `PruneSubtree(child, child_needed, /*preserve_all=*/false)`!
      - If `has_returning`, synchronize the `from`-column suffix of `node->schema` / `node->bindings` to retain ONLY `from` bindings present in **both** `needed` AND `child->bindings` (avoiding copying/encoding join-only or `SET`-only `FROM` columns into `DmlReturningState` or `UpdatePlanBuffer::returning_extra_encoded`).
  - **`IndexSelection` (`src/optimizer/index_selection.cpp`)**:
    - When `has_from_clause == true`: pass `child_needed` (containing all target table bindings + assignment/returning bindings) and `preserve_all = false` into `SelectIndexesInSubtree(child, ...)`! That allows `FROM`/`USING` tables to pick selective `IndexScan`s AND target table to pick PK/secondary `IndexScan` while preserving all target table columns!
- **Physical Lowering (`src/planner/physical_planner.cpp`)**:
  - For `LogicalUpdate` and `LogicalDelete`:
    - Build `slots = BuildSlotMap(child->bindings)`.
    - Compute `target_col_slots` of length `table->columns.size()`: `target_col_slots[c] = slots[{table_index, c}]`.
    - When `has_returning && has_from_clause`: compute `extra_returning_col_slots` for each binding in `node.bindings[user_col_count .. end]` (`slots[b]`).
    - Store `has_from_clause`, `target_col_slots`, and `extra_returning_col_slots` on `PhysicalUpdateNode` / `PhysicalDeleteNode`.
    - Resolve `assignments` (and single-table `where_predicate`) against `slots`.

### 4.6 Execution Layer

#### `PhysicalInsert` with `ON CONFLICT` (`src/execution/dml_operators.hpp`, `src/execution/operators/insert.cpp`, `src/execution/pipeline.cpp`)
- Add optional `std::optional<BoundOnConflict> on_conflict_` and `const ExecContext* exec_ctx_` to `PhysicalInsert`, and wire them in **both** `PipelineBuilder::BuildPipelineChain` (`RETURNING` path) and `PipelineBuilder::BuildRootComponents` (non-`RETURNING` path).
- Track `std::unordered_set<std::string> stmt_touched_pks_;` and `std::unordered_set<std::string> stmt_vacated_keys_;` (populated ONLY when `on_conflict_` is active -> zero overhead for plain `INSERT`; `stmt_vacated_keys_` distinguishes live statement writes from keys vacated by an earlier row's `DO UPDATE` key change inside the same statement, since `TxnWriteBuffer::HasPendingStatementWrite` returns `true` for both `PUT` and `DELETE` tombstones).
- Maintain reusable 1-row `DataChunk conflict_chunk_` of width `2 * user_col_count` (initialized lazily once on first conflict).
- **Per-row algorithm when `on_conflict_` is active** (bounded retry loop, up to 16 retries for rare concurrent delete/update races under `READ COMMITTED`, returning `40001` if exhausted):
  1. Extract user column values `excluded_user_row` (`[0 .. user_col_count - 1]`) and enforce `NOT NULL` (`23502`). **Defer `_rowid` allocation** for keyless tables until Step 5 (Insert) so skipped/updated rows never consume rowids.
  2. Compute candidate arbiter keys in canonical lock order — **non-NULL unique index keys sorted by ascending `index_id` FIRST, then `pk_key` LAST** — matching `ON CONFLICT (unique_col) DO UPDATE`'s `idx_key -> conflict_pk_key` acquisition order to prevent AB-BA deadlocks across concurrent sessions:
     - `PRIMARY_KEY`: `[ (is_pk=true, pk_key, nullptr) ]`
     - `UNIQUE_INDEX`: find `idx` by `arbiter_index_id`; if the proposed row has ANY `NULL` in `idx`'s key columns, it CANNOT conflict per PostgreSQL NULL distinctness -> empty arbiter list (go directly to Step 5 Insert). Otherwise `[ (is_pk=false, idx_key, &idx) ]`.
     - `ANY_UNIQUE` (`DO NOTHING` only): all non-NULL unique index keys (sorted by `index_id`), followed by `pk_key` (when `!table_->has_hidden_rowid`).
  3. **Arbiter Lock & Authoritative Probe**:
     - Capture `row_lock_mark = txn_->CaptureLockUndoMark()` **once before** the arbiter-key loop (so any rollback releases locks from all iterations of this retry cleanly).
     - Helper `ProbeKeyForConflict(key)`:
       - First check intra-statement state: if `txn_->HasPendingStatementWrite(key)` is true:
         - If `!stmt_vacated_keys_.contains(key)`: live write in this statement (`INTRA_STMT_CONFLICT`).
         - If `stmt_vacated_keys_.contains(key)`: vacated by an earlier `DO UPDATE` in this statement -> treat as `NO_CONFLICT` (do not fall through to stale pre-statement `txn_->Get`).
       - Otherwise acquire `EXCLUSIVE` row lock on `key` (respecting `activity` and `lock_timeout_ms`).
       - Call `txn_->Get(key)` first (records `SsiManager::OnReadPoint` under `SERIALIZABLE` and observes earlier statements in the same txn).
       - Whenever `!txn_->HasLocalWrite(key)`, **also** call `txn_->GetLatestCommittedRow(key)`:
         - If `latest.exists && latest.commit_ts > txn_->read_ts()`:
           - If `txn_->isolation_level() != IsolationLevel::READ_COMMITTED`: return `40001` (`SERIALIZATION_FAILURE`).
           - If `latest.is_tombstone`: row was concurrently deleted -> `NO_CONFLICT` (`WriteIntent::INSERT` over a tombstone is valid at commit time).
           - Else (`!latest.is_tombstone`): `CONFLICT` with `latest.value` and `latest.commit_ts`.
         - Else if `txn_->Get(key)` returned a value: `CONFLICT` with that value.
         - Else: `NO_CONFLICT`.
     - Loop over the canonical arbiter keys; on first `INTRA_STMT_CONFLICT` or `CONFLICT`, jump to Step 4 (`HandleConflict`). If all arbiter keys return `NO_CONFLICT`, keep the acquired locks held through Step 5 (Insert) so concurrent upserts serialize cleanly until commit!
  4. **Step 4 — `HandleConflict`**:
     - If `DO_NOTHING`: `txn_->RollbackLocksToMark(row_lock_mark)` and skip row (`continue`).
     - If `DO_UPDATE`:
       - If `INTRA_STMT_CONFLICT`: return `21000` (`CARDINALITY_VIOLATION`, `"ON CONFLICT DO UPDATE command cannot affect row a second time"`).
       - Resolve `conflict_pk_key`:
         - If `PRIMARY_KEY`: `conflict_pk_key = pk_key` (already locked).
         - If `UNIQUE_INDEX`: decode `pk_vals` from the conflicting unique index value via `KeyCodec::DecodeIndexEntry`, compute `conflict_pk_key = KeyCodec::EncodeTableLogicalKey(table_->table_id, pk_vals)`. Acquire `EXCLUSIVE` row lock on `conflict_pk_key`.
       - Check intra-statement double-affect: if `stmt_touched_pks_.contains(conflict_pk_key)` or (`txn_->HasPendingStatementWrite(conflict_pk_key)` && `!stmt_vacated_keys_.contains(conflict_pk_key)`) -> return `21000`!
       - Run `CheckPostLockRow` on `conflict_pk_key` (`allow_single_table_epq = true`, `epq_predicate = nullptr`):
         - `SKIP_ROW` (concurrently deleted while waiting): `txn_->RollbackLocksToMark(row_lock_mark)` and retry the row loop!
         - `REFRESHED`: `existing_full_row = fresh_row`, `epq_conflict_ts = commit_ts`.
         - `KEEP_ORIGINAL`: decode `existing_full_row` from `txn_->Get(conflict_pk_key)`.
       - If `UNIQUE_INDEX`: verify `existing_full_row` still produces the same `arbiter_key` (if a concurrent `UPDATE` changed the indexed column before we locked `conflict_pk_key`, `txn_->RollbackLocksToMark(row_lock_mark)` and retry!).
       - Populate 1-row `conflict_chunk_` with `[existing_full_row[0..user_cols-1] || excluded_user_row[0..user_cols-1]]`.
       - If `where_expr != nullptr`: evaluate on `conflict_chunk_`; if false or NULL -> `txn_->RollbackLocksToMark(row_lock_mark)` and skip row!
       - Initialize `updated_full_row = existing_full_row` (preserving hidden `_rowid` on keyless tables!), evaluate all `DO UPDATE` assignments on `conflict_chunk_`, overwrite assigned user columns, and validate `NOT NULL` (`23502`).
       - Compute `new_pk_key` and updated index entries using `PhysicalUpdate`'s external uniqueness helper (`HasLocalWrite ? Get : GetLatestCommittedRow` under `READ COMMITTED`, plus `stmt_vacated_keys_` awareness):
         - If `new_pk_key != conflict_pk_key`: acquire `EXCLUSIVE` lock on `new_pk_key`, check uniqueness (`23505`), buffer `BufferDelete(conflict_pk_key)` (recording `epq_conflict_ts` on `conflict_pk_key` if set) + `BufferPut(new_pk_key, encoded_updated, WriteIntent::INSERT)`, insert `conflict_pk_key` into `stmt_vacated_keys_`, erase `new_pk_key` from `stmt_vacated_keys_`.
         - Else: buffer `BufferPut(conflict_pk_key, encoded_updated, WriteIntent::UPDATE_OR_DELETE)` (recording `epq_conflict_ts` on `conflict_pk_key` if set).
         - For every index in `table_->indexes`:
           - If `old_idx_key != new_idx_key`: if non-NULL unique, check uniqueness (`23505`); buffer `BufferDelete(old_idx_key)` (recording `epq_conflict_ts` on `old_idx_key` if set) + `BufferPut(new_idx_key, new_idx_val, WriteIntent::INSERT)`; update `stmt_vacated_keys_` (`insert(old_idx_key)`, `erase(new_idx_key)`).
           - Else if `old_idx_val != new_idx_val` (e.g. PK changed while a non-NULL unique index's columns stayed unchanged, since its value encodes `pk_vals`): buffer `BufferPut(new_idx_key, new_idx_val, WriteIntent::UPDATE_OR_DELETE)` and record `epq_conflict_ts` on `old_idx_key` if set!
       - Insert `conflict_pk_key` and `new_pk_key` into `stmt_touched_pks_`.
       - If `returning_state_ != nullptr`: append `updated_full_row[0..user_col_count-1]`.
       - Increment `rows_inserted_` (PG counts updated rows in `INSERT 0 N`).
       - Done with this row!
  5. **Step 5 — Normal Insert** (when no arbiter conflict occurred):
     - Allocate `_rowid` if `table_->has_hidden_rowid` and append to `full_row_values`; build `staged_index_puts` after `_rowid` is available.
     - Run standard PK + all unique/secondary index uniqueness checks (respecting `stmt_vacated_keys_` and `READ COMMITTED` `GetLatestCommittedRow`; any violation on a non-arbiter unique constraint raises `23505`!).
     - Buffer PK + index puts (`WriteIntent::INSERT`), erase inserted keys from `stmt_vacated_keys_`, record `pk_key` in `stmt_touched_pks_` (when `on_conflict_` is active), emit to `returning_state_`, increment `rows_inserted_`.

#### `PhysicalUpdate` & `PhysicalDelete` with `FROM` / `USING`
- Constructor additions (all defaulted for backward compatibility, wired in **both** `BuildPipelineChain` and `BuildRootComponents` in `src/execution/pipeline.cpp`):
  - `bool has_from_clause = false`
  - `std::vector<uint32_t> target_col_slots = {}` (if empty, defaults to `[0 .. table->columns.size() - 1]`)
  - `std::vector<uint32_t> extra_returning_col_slots = {}`
- **Chunk-width & slot validation**:
  - When `!has_from_clause_`: keep exact `chunk.column_count() == total_cols` check.
  - When `has_from_clause_`: validate `target_col_slots_.size() == total_cols` and check every slot in `target_col_slots_` and `extra_returning_col_slots_` is `< chunk.column_count()`.
- **Deduplication (`has_from_clause == true`)**:
  - Maintain `std::unordered_set<std::string> seen_target_pks_;` on `PhysicalUpdate` and `PhysicalDelete`.
  - Extract PK values via `chunk.data(target_col_slots_[pk_idx]).GetValue(r)` and compute `old_pk_key`.
  - Before locking/mutating row `r`: if `!seen_target_pks_.insert(old_pk_key).second`, mark row `r` skipped and continue!
  - Zero allocation and zero hash lookups when `has_from_clause == false`.
- **`PhysicalUpdate::Consume` `fast_chunk` slicing fix**:
  - When `any_skipped || any_epq_refreshed`, initialize `fast_chunk.Initialize(chunk.types(), unrefreshed_rows.size())` and slice ALL `0 .. chunk.column_count() - 1` columns (NOT `full_schema_types_` / `total_cols`!) so joined `FROM` columns and `target_col_slots_` remain intact during `EvaluateAssignmentsOverChunk`!
- **Target column extraction**:
  - Extract `old_row[c] = chunk.data(target_col_slots_[c]).GetValue(r)` for `c in [0 .. total_cols - 1]`.
  - `SET` assignments in `PhysicalUpdate::Consume` evaluate directly over `chunk` (or `fast_chunk`), which carries all joined `target` + `from` columns at their resolved physical slots!
- **EPQ flag**:
  - Pass `allow_single_table_epq = !has_from_clause_` to `CheckPostLockRow`.
- **`RETURNING` with `FROM` / `USING` columns**:
  - `PhysicalDelete`: if `returning_state_ != nullptr`, build `ret_row` = `[old_row[0..user_col_count-1]]` + `[chunk.data(slot).GetValue(r) for slot in extra_returning_col_slots_]`, append to `returning_state_`.
  - `PhysicalUpdate` fast path: build `ret_row` = `[new_row[0..user_col_count-1]]` + `[extra_returning_vals]`, append to `returning_state_`.
  - `PhysicalUpdate` slow path (`UpdatePlanBuffer`):
    - Derive `extra_returning_types_` (`returning_state_->output_types[user_col_count_ .. end]`) and `extra_returning_indices_` (`0 .. extra_returning_types_.size() - 1`) once in `PhysicalUpdate`'s constructor when `returning_state_ != nullptr && !extra_returning_col_slots_.empty()`.
    - Pass `std::span<const Value> extra_returning_vals` through `EmitOrBufferRow` -> `UpdatePlanBuffer::Append`.
    - Add optional `std::string returning_extra_encoded;` to `RowMutationPlan` (encoded with `RowCodec::EncodeLiveRow(0, extra_returning_vals)` ONLY when non-empty; serialized/deserialized in `EncodePlan`/`DecodePlan` with a 4-byte length prefix; accounted for in `ComputePlanMemBytes` — `0` bytes overhead when unused).
    - In Step C2: decode `new_encoded_row` user columns + (if non-empty) `returning_extra_encoded` via `RowCodec::DecodeRow`, concatenate into `ret_row`, and append to `returning_state_` strictly after all puts succeed!

---

## 5. Verification Plan

1. **Unit & Integration Tests (`tests/integration/p2_1b_upsert_and_join_dml_test.cpp`)**:
   - `INSERT ... ON CONFLICT DO NOTHING` (omitted arbiter, PK arbiter, unique secondary index arbiter, `ON CONSTRAINT`, NULL distinctness in unique index, intra-statement duplicates, with `INSERT ... SELECT` and `RETURNING`).
   - `INSERT ... ON CONFLICT DO UPDATE` (PK arbiter, unique secondary index arbiter, `ON CONSTRAINT`, `EXCLUDED` + target table refs, `WHERE` filter skipping rows, `RETURNING`, `42P10` unmatched arbiter, `42704` unknown constraint, `42702` ambiguous unqualified col, `21000` same-statement double-affect, `23505` non-arbiter unique conflict, PK/unique-index column modification inside `DO UPDATE`, `READ COMMITTED` concurrent upsert serialization + `REPEATABLE READ` `40001`).
   - `UPDATE ... FROM` & `DELETE ... USING` (multi-table join, `HashJoin` + `IndexScan` + column pruning in `EXPLAIN`, `JoinOrder` reordering target table with small `FROM` table, duplicate target-row join deduplication, fast-path & slow-path PK-shifting `UPDATE ... FROM ... RETURNING t.*, s.val`, `DELETE ... USING ... RETURNING t.*, s.val`, `WITH ... UPDATE / DELETE`, `42712` duplicate alias, `40001` concurrent update conflict, `MdlExtractor` canonical locking).
2. **PG Wire E2E Tests (`tests/e2e/test_m4_ecosystem.py`)**:
   - Live `psycopg3` tests covering `INSERT ... ON CONFLICT DO NOTHING/UPDATE ... RETURNING` (Simple + Extended Query `%t`), `UPDATE ... FROM ... RETURNING`, `DELETE ... USING ... RETURNING`, `WITH ... UPDATE`, authentic `INSERT 0 N` / `UPDATE N` / `DELETE N` status messages, and `42P10` / `21000` error recovery.
3. **Roadmap Completion**:
   - Once Phase 2.1b passes all non-E2E + E2E suites and whole-branch `pro` review, check off Phase 2 Item 1 in [2026-11-29-sql-module-roadmap-and-refactoring.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-11-29-sql-module-roadmap-and-refactoring.md).
