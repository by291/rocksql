# Phase 7 Wave 2a Design Spec: Session Sub-Module Extraction, `src/ddl/`, O(1) `ALTER TABLE ADD/DROP COLUMN`, Streaming Table Rewrites & `src/execution/stats/`

- **Date**: 2026-12-06
- **Status**: Completed
- **Parent Roadmap**: [2026-12-06-architecture-clean-slate-htap-roadmap.md](2026-12-06-architecture-clean-slate-htap-roadmap.md)
- **Targets**: `R2-part` (Session slimdown), `R3` (Out-of-server DDL, O(1) `ADD/DROP COLUMN`, streaming rewrites, `PlanCacheManager`, `MetadataLockPlanner`, `GucRegistry`, `src/execution/stats/`)
- **Follow-up**: Wave 2b will complete PG wire decoupling (`PacketBuffer`/binary param decode into `src/server/wire/`), single `TxnStatementScope` + `DataChunk` `StatementExecutor`, and `ResourceScheduler`.

---

## 1. Intent & Why Now

Wave 1 completed the lower-engine clean-slate reset (`RocksEngine` 4-CF UDT, `RowCodec v2` `schema_version` layout, `simdjson` Binary `JSONB`, native `DB::MultiGet`, Option B MVCC-native Protobuf `cf_meta` catalog, and the 5-library acyclic lower CMake DAG).

`src/server/` currently stands at **22.5k LOC**, with `Session` acting as a god-object owning DDL execution, `ALTER TABLE` rewrites, GUC parsing/rollback, prepared-statement plan caching, metadata lock planning, and manual `ANALYZE` statistics sampling. Meanwhile:
1. `RowCodec v2` already implements `ForEachProjectedCellWithEvolution` / `DecodeRowWithEvolution` (Wave 1a), yet **zero** call sites in `src/` use them and `TableCatalogEntry` / `catalog.proto` do not yet store historical version layouts or `missing_default_value`, forcing every `ALTER TABLE ADD/DROP COLUMN` to rewrite the entire table and rebuild all surviving indexes.
2. Nine of fourteen `ALTER TABLE` actions currently invoke `ReadAllLiveRows()`, buffering the entire table (and for rewrites, `2x` the table plus unbounded `seen_pks` / `seen_unique_idx` sets) in RAM, with no `CheckCancelled()` inside row loops or `TRUNCATE`.

**Wave 2a** cuts `Session` in half (~11k LOC extracted) and delivers production-grade O(1) metadata-only `ADD/DROP COLUMN` plus bounded, cancellable streaming for every remaining `ALTER TABLE` and `TRUNCATE` path — cleanly setting up Wave 2b to unify the query execution pipeline and decouple PG wire framing without DDL/GUC/MDL/PlanCache noise.

### Goals
1. **Schema Evolution Metadata & Full-Engine `RowCodec v2` Wiring**: Persist `schema_history` (`schema_version -> physical_col_ids`) and `ColumnDef::missing_default_value` in `TableCatalogEntry` and `catalog.proto`, and wire all 7 `cf_data` raw-row decoding choke points in `src/` to decode evolved rows with zero per-row allocations.
2. **O(1) Metadata-Only `ALTER TABLE ADD/DROP COLUMN`**: Eliminate full-table row rewrites and surviving-index rebuilds for constant/`STABLE`/`NULL`-default `ADD COLUMN` and all `DROP COLUMN` actions (with safe `uint16_t` `schema_version` overflow handling and `min_compatible_read_ts` snapshot protection).
3. **Bounded, Cancellable Streaming `ALTER TABLE` & `TRUNCATE`**: Delete `ReadAllLiveRows()` completely; convert all validation-only and row-rewriting `ALTER TABLE` actions (including PK-changing rewrites) to streaming cursor passes with `MemoryManager`-governed spill when needed, bounded `TxnWriteBuffer::HasPendingStatementWrite` duplicate checks, and periodic `CheckCancelled()` in every row/index loop (including `TRUNCATE`).
4. **Extract `src/ddl/`**: Move pure DDL execution (`ExecuteUnifiedDdlBody`) and `ALTER TABLE` (`ExecuteAlterTableTxn`) out of `src/server/` into `src/ddl/` (`DdlExecutor` + `AlterTableExecutor`) behind a narrow `DdlContext`, keeping `ExecuteAnalyze` and `ExecuteExplain` in `src/server/session_utility.cpp`.
5. **Extract `src/execution/stats/`**: Move `stats_analyzer.{hpp,cpp}` from `src/server/` to `src/execution/stats/`, lift `DefaultTypeWidthBytes` from `optimizer/cost_model.hpp` down to `src/common/type.hpp` (eliminating `execution -> optimizer` coupling), and unify manual `ANALYZE` and background `AUTO-ANALYZE` execution entry points.
6. **Extract `Session` Control-Plane Subsystems**:
   - Table-driven `GucRegistry` + `SessionConfig` (replacing procedural `session_guc.cpp` while preserving exact transactional `SET` / `SET LOCAL` / `SAVEPOINT` / `RESET ALL` semantics across all 37 GUCs).
   - `PlanCacheManager` (extracting `session_plan_cache.cpp`, migrating lookup maps to `ankerl::unordered_dense`).
   - `MetadataLockPlanner` (consolidating `mdl_extractor.cpp` + `session_mdl.cpp`, removing duplicated unqualified schema resolution, duplicated `DROP TABLE` owned-sequence locking, and the unused `#include "parser/parser.hpp"`).

### Explicit Non-Goals (Deferred to Wave 2b / Wave 3 / Wave 4)
- Removing `PacketBuffer` / wire framing from `session.cpp`, `session_extended.cpp`, `session_streaming.cpp`, or unifying the 7 query execution entry points onto a single `StatementExecutor` — **Wave 2b**.
- Consolidating `WorkerPool`, `ParallelExecutor`, `OlapAdmissionGate`, GC, and `AutoAnalyze` into `ResourceScheduler` — **Wave 2b**.
- Adding `pg_settings` virtual view or `current_setting()` / `set_config()` SQL functions (only ensuring `GucRegistry` cleanly supports them later) — **Deferred**.
- Caching pre-bound `CHECK` / `DEFAULT` expressions on `Catalog` (removing `Parser`/`Binder` from `FkEnforcer`) or eliminating ambient TLS (`ScopedCatalogTxnView`, `ScopedSearchPath`, `ScopedTimeZone`) — **Wave 3**.
- Splitting upper CMake libraries (`rocksql_ddl`, `rocksql_execution`, `rocksql_server`, etc.) — **Wave 4** (Wave 2a keeps `src/ddl/*.cpp` and `src/execution/stats/*.cpp` inside `rocksql_core` while enforcing zero `ddl -> server` and zero `execution/stats -> server` or `optimizer` includes in `scripts/check_layer_deps.py`).

### Anti-Goals
- Never break existing PostgreSQL DDL/GUC/MDL/PlanCache/MVCC/Savepoint semantics or `min_compatible_read_ts` protection for concurrent `REPEATABLE READ` / `SERIALIZABLE` snapshots.
- Never silently let `schema_version` wrap to `0` on `uint16_t` overflow.
- Never allow subsequent `ALTER TABLE ALTER COLUMN ... SET/DROP DEFAULT` to alter the materialized value observed by pre-existing historical rows written before an O(1) `ADD COLUMN`.
- Never allow a PK-changing streaming rewrite (`ADD/DROP PRIMARY KEY`, `ALTER COLUMN pk TYPE`) to lose rows via old-key tombstone vs. new-key insert collisions.

---

## 2. Approaches Considered

### Approach A (Selected): Complete Wave 2a — Full Extraction + O(1) `ADD/DROP COLUMN` + Delete `ReadAllLiveRows()` Completely
- Persist `schema_history` + `ColumnDef::missing_default_value` in `TableCatalogEntry` / `catalog.proto`, wire all 7 `cf_data` decoders to `RowCodec` evolution, implement O(1) `ADD/DROP COLUMN` (skipping `cf_data` rewrites and surviving-index rebuilds), AND delete `ReadAllLiveRows()` completely by converting every remaining `ALTER TABLE` handler (including validation scans and PK-changing rewrites) to bounded, cancellable streaming passes alongside extracting `src/ddl/`, `src/execution/stats/`, `GucRegistry`/`SessionConfig`, `PlanCacheManager`, and `MetadataLockPlanner`.
- **Trade-offs**: Modifies ~25% more lines in `alter_table` than pure extraction, but eliminates all 9 full-table RAM OOM traps and missing cancellation checks in one pass so `src/ddl/` lands clean with no follow-up rewrite.

### Approach B (Rejected): Extraction + O(1) `ADD/DROP COLUMN` Only; Defer Streaming for Other `ALTER TABLE` Actions
- Extract modules and implement O(1) `ADD/DROP COLUMN`, leaving `SET NOT NULL`, `ADD CHECK`, `ADD UNIQUE`, `ADD FK`, `ALTER TYPE`, and `ADD/DROP PK` on `ReadAllLiveRows()`.
- **Why rejected**: Leaves 7 unbounded-RAM OOM bugs and uncancellable full-table loops inside the brand-new `src/ddl/` module, guaranteeing a second disruptive pass over the same 3k-LOC file later.

---

## 3. Detailed Architecture & Component Contracts

### 3.1 Schema Evolution Metadata & Universal `cf_data` Decoding (`catalog` + `storage` + `execution`)

#### Catalog Metadata & Protobuf Schema
1. **`ColumnDef` (`src/catalog/catalog_types.hpp`) & `ColumnDefPb` (`src/catalog/proto/catalog.proto`)**:
   - Add `std::optional<Value> missing_default_value;` to `ColumnDef` (distinct from `default_expr_sql`).
   - Add fields to `ColumnDefPb`:
     ```protobuf
     bool has_missing_default = 12;
     StatValuePb missing_default_value = 13;
     ```
     Reuse existing timezone-independent `WriteStatValuePb` / `ReadStatValuePb` in `src/catalog/catalog_codec.cpp`, which already covers all 13 scalar and composite (`ARRAY`/`STRUCT`) types.
   - Semantics:
     - Populated ONLY when a column is added via O(1) metadata-only `ALTER TABLE ADD COLUMN`.
     - Untouched by subsequent `ALTER TABLE ALTER COLUMN ... SET DEFAULT` or `DROP DEFAULT` (those mutate only `default_expr_sql` and `default_seq_refs` for future `INSERT`s).
     - Cleared (`std::nullopt`) on every column whenever a full-table rewrite (`ALTER COLUMN TYPE`, `ADD/DROP PRIMARY KEY`, or `UINT16_MAX` wrap rewrite) rewrites all live rows to the new `schema_version`.

2. **`TableCatalogEntry` (`src/catalog/catalog_types.hpp`) & `TableCatalogEntryPb` (`src/catalog/proto/catalog.proto`)**:
   - Add:
     ```cpp
     struct SchemaVersionEntry {
       uint16_t schema_version = 1;
       // Ordered `ColumnDef::col_id`s at physical slots `0 .. N-1` for rows
       // written under `schema_version`.
       std::vector<uint32_t> physical_col_ids;
       bool operator==(const SchemaVersionEntry&) const = default;
     };
     ```
   - Add `std::vector<SchemaVersionEntry> schema_history;` to `TableCatalogEntry` (sorted ascending by `schema_version`), persisted in `TableCatalogEntryPb`:
     ```protobuf
     message SchemaVersionEntryPb {
       uint32 schema_version = 1;
       repeated uint32 physical_col_ids = 2;
     }
     repeated SchemaVersionEntryPb schema_history = 17;
     ```
   - **Pre-built zero-allocation evolution layouts**:
     - Store `std::vector<RowVersionLayout> evolution_layouts;` on `TableCatalogEntry` (sorted by `schema_version`, populated deterministically by `TableCatalogEntry::RefreshEvolutionLayouts()`).
     - `RefreshEvolutionLayouts()` is invoked automatically in `DeserializeTableProto`, `CatalogStore::CreateTableInTxn`, and `CatalogStore::StageTableMutationInTxn` (and ignored in `operator==` or kept deterministic by calling `RefreshEvolutionLayouts()` whenever `schema_history` is modified — comparing canonical `schema_history` + `columns` in explicit `operator==` ensures tests comparing `TableCatalogEntry` never observe spurious cache mismatches).
     - For each `SchemaVersionEntry` `h` in `schema_history`:
       - Build a `RowVersionLayout{h.schema_version, static_cast<uint16_t>(h.physical_col_ids.size()), logical_to_physical}` where for every current logical column `i` (`0 .. columns.size() - 1`):
         - If `columns[i].col_id` appears at index `p` in `h.physical_col_ids`: `EvolvedColumnBinding{p, columns[i].type, Value{}}`.
         - Otherwise: `EvolvedColumnBinding{kAbsentSlot, columns[i].type, columns[i].missing_default_value.value_or(Value::Null(columns[i].type))}`.
       - Note: Dropped columns are absent from `columns` and are automatically skipped in O(1); re-added columns with the same name always receive a fresh monotonic `col_id` (`next_col_id++`) and never alias dropped slots.
     - `TableCatalogEntry::FindEvolutionLayout(uint16_t row_ver) const noexcept -> const RowVersionLayout*`: binary search on `evolution_layouts` (O(log V), zero heap allocations).

3. **Shared `TableRowCodec` Decode Helpers (`src/catalog/table_row_codec.hpp` — header-only or tiny `.cpp` in `rocksql_catalog`)**:
   - Provide two clean helpers so none of the 7 `cf_data` readers duplicate evolution plumbing:
     - `DecodeTableRow(const TableCatalogEntry& table, std::string_view raw_val, std::span<const uint32_t> projected_col_indices) -> Result<std::vector<Value>>` (and overload decoding all columns `0..N-1`):
       - Fast path: when `table.schema_history.empty()` (common case), calls `RowCodec::DecodeRow` directly after verifying version matches `table.schema_version` (or delegates straight to `RowCodec::DecodeRowWithEvolution` which itself checks `row_ver == current_schema_version` as its first 2-byte branch!).
       - Evolved path: delegates to `RowCodec::DecodeRowWithEvolution(raw_val, table.schema_version, full_types, projected_col_indices, [&](uint16_t v) { return table.FindEvolutionLayout(v); })`.
     - `ForEachTableRowCell(const TableCatalogEntry& table, std::string_view raw_val, std::span<const LogicalType> full_schema, std::span<const uint32_t> projected_col_indices, OnCellFn&& on_cell, OnDefaultFn&& on_default) -> Status`:
       - Thin wrapper over `RowCodec::ForEachProjectedCellWithEvolution` using `table.schema_version` and `table.FindEvolutionLayout(v)`.

4. **All 7 `cf_data` Raw-Row Decoding Choke Points Wired to Evolution**:
   1. **Chunk Decoders (`src/execution/tuple_utils.{hpp,cpp}`)**: Update `DecodeLiveRowToChunk` and `DecodeLiveRowColumnsToChunk` to accept `const TableCatalogEntry& table` (instead of raw `full_schema` span), calling `ForEachTableRowCell` with `on_default` calling `dst->data(out_c).SetValue(dst_row, default_val)`. Update all call sites in `seq_scan.cpp`, `index_scan.cpp`, and `multi_index_scan.cpp` (all of which already hold `table_`).
   2. **EPQ / LockRows (`src/execution/operators/epq_helpers.hpp`, `lock_rows.cpp:172`)**: Pass `const TableCatalogEntry& table` into `detail::CheckPostLockRow` and decode via `DecodeTableRow`.
   3. **INSERT ON CONFLICT (`src/execution/operators/insert.cpp:469, 570`)**: Decode conflicting existing rows via `DecodeTableRow(*table_, ...)`.
   4. **FK Enforcer (`src/execution/fk_enforcer.cpp`, 7 sites)**: Decode parent/child rows via `DecodeTableRow(*table, ...)`.
   5. **Index Backfill (`src/catalog/catalog_store.cpp:1736`)**: Decode base-table rows in `CreateIndexInTxn` via `DecodeTableRow(*old_table_ptr, ...)`.
   6. **Stats Analyzer (`src/execution/stats/stats_analyzer.cpp`)**: Decode sampled rows via `DecodeTableRow(table, ...)`.
   7. **ALTER TABLE (`src/ddl/alter_table_executor.cpp`)**: Decode target and FK-parent/child rows via `DecodeTableRow(tbl, ...)`.
   - *(Note: `update.cpp:1150, 1158` only decodes freshly encoded in-flight `update_plan_buffer` rows at current `schema_version` and `schema_version = 0` returning-extra rows — not raw `cf_data` rows.)*

---

### 3.2 O(1) `ALTER TABLE ADD/DROP COLUMN` & Bounded Streaming Rewrites (`src/ddl/`)

#### Module Layout (`src/ddl/`)
- `src/ddl/ddl_context.hpp`: Narrow, PG-wire-free, **zero-`server/`** context and result type passed from `Session` to `src/ddl/`:
  - `struct DdlResult { std::string command_tag; uint64_t rows_affected = 0; };` (so `src/ddl/` does not include `server/session.hpp` for `QueryResult`; `Session` wraps `DdlResult` into `QueryResult`).
  - `Catalog* catalog`, `Transaction* txn`, `MemoryManager* memory_manager`, `std::string spill_dir`, `SessionActivity* activity` (for cooperative `CheckCancelled()`), `SequenceSessionState* seq_state`, `ParallelExecutor* parallel_executor`, `OlapAdmissionGate* olap_gate`.
  - Narrow execution/optimizer parameters copied from `SessionConfig` by `Session` (no `const SessionConfig*` pointer, keeping `SessionConfig` cleanly in `src/server/`): `uint64_t work_mem_bytes`, `bool enable_aqe`, `bool enable_spill_compression`, `const OptimizerConfig* optimizer_config`, `std::vector<std::string> search_path`, `TimeZoneSpec timezone`, `uint32_t conn_id`, `bool in_explicit_txn`.
  - Thin CTAS execution callback (`ExecuteCtasSelectFn` or shared `ddl::BuildDdlExecContext` + `LogicalPlanner`/`Optimizer`/`PhysicalPlanner`/`PipelineExecutor` invoked directly inside `src/ddl/`), ensuring `src/ddl/` has **zero** `#include "server/..."` dependencies.
  - Shared `CollectTransitiveDependentViewsReverseTopo(const Catalog&, ...)` moved out of `session_mdl.cpp` into `Catalog` (or `src/catalog/`), so both `MetadataLockPlanner` and `src/ddl/` share it with zero `ddl -> server` coupling.
- `src/ddl/ddl_executor.{hpp,cpp}`: Owns `ExecuteUnifiedDdlBody` (moved out of `session_ddl.cpp`), covering `CREATE/DROP TABLE`, `CREATE/DROP INDEX`, `CREATE/ALTER/DROP SCHEMA`, `CREATE/ALTER/DROP VIEW`, `CREATE/DROP TYPE`, `CREATE/ALTER/DROP SEQUENCE`, `CREATE/DROP STATISTICS`, `TRUNCATE`, `CTAS`, and dispatching `ALTER TABLE` to `AlterTableExecutor`.
- `src/ddl/alter_table_executor.{hpp,cpp}`: Owns `ExecuteAlterTableTxn` and all 14 `AlterTableActionKind` handlers (moved out of `session_alter_table.cpp`).
- `src/server/session_utility.cpp`: Retains `Session::ExecuteAnalyze` and `Session::ExecuteExplain` (non-DDL utility commands previously living at the bottom of `session_ddl.cpp`), plus thin `Session::ExecuteDdl` / `Session::ExecuteDdlInTxn` wrappers that handle MDL acquisition, implicit-txn lifecycle, and `kInternalSp` savepoints before calling `ddl::ExecuteDdlStatement(...)`.

#### O(1) Metadata-Only `ADD COLUMN` Rules
1. **Eligibility (`can_evolve_metadata_only`)**:
   - `cur.schema_version < std::numeric_limits<uint16_t>::max()`
   - `spec.identity == IdentityKind::NONE` (not `IDENTITY`, and not `SERIAL` whose default calls volatile `nextval`)
   - `!spec.is_primary_key`
   - `bound_default == nullptr || !ContainsVolatileExpr(bound_default.get())` (supports `NULL`, `IMMUTABLE`, and `STABLE` expressions like `CURRENT_TIMESTAMP` / `CURRENT_DATE` evaluated once at `ALTER TABLE` time, matching PostgreSQL 11+ fast `ADD COLUMN` semantics).
2. **Execution Steps when `can_evolve_metadata_only == true`**:
   - Evaluate `fill_val` **once** (`Value::Null(spec.type)` if no default, or `EvalSingleRowExpr(*bound_default, {}, {}, exec_ctx)`).
   - Set `new_col.missing_default_value = fill_val`.
   - Record `SchemaVersionEntry{cur.schema_version, cur_physical_col_ids}` in `updated.schema_history` (deduplicated if already present) and bump `updated.schema_version = static_cast<uint16_t>(cur.schema_version + 1u)`.
   - Shift `updated.pk_col_indices` if `has_hidden_rowid` (hidden `_rowid` moves from `N-1` to `N`; existing secondary indexes never reference `_rowid`).
   - **Constraint validation without rewriting `cf_data`**:
     - `NOT NULL` with `fill_val.IsNull()`: open 1-key `ScanPrefix` (`HasAnyLiveRow`, O(1) seek) -> if any row exists, fail immediately with `23502 NOT_NULL_VIOLATION`; if table is empty, pass in O(1).
     - Inline `REFERENCES` FKs (`!fill_val.IsNull()`): if `HasAnyLiveRow` is true, verify parent key existence **once** for `fill_val` in O(1) (no full-table scan).
     - Inline `CHECK` constraints:
       - If a `CHECK` expression references ONLY the new column (or zero columns): evaluate **once** on `fill_val`; if it evaluates to `FALSE`, check `HasAnyLiveRow` and fail `23514` if non-empty (O(1)).
       - If a `CHECK` expression references other existing columns: run a read-only streaming cursor validation scan (with `CheckCancelled()` every 256 rows; **zero `cf_data` writes**).
     - Inline `UNIQUE` constraint: allocate a fresh `index_id` for ONLY the new unique index and stream-backfill ONLY that index via `txn->HasPendingStatementWrite(rec.key)` (zero `cf_data` writes, zero existing index rebuilds).
   - Stage `updated` via `Catalog::StageTableMutationInTxn` with `row_layout_rewritten = true` (stamps `min_compatible_read_ts` so older `REPEATABLE READ` / `SERIALIZABLE` snapshots cleanly receive `40001`), `clear_stats = true`, plus any `newly_added_check_names`, `newly_added_fk_ids`, `newly_set_not_null_col_ids`, `newly_created_index_ids`, and call `txn->CommitStatement()`.

#### O(1) Metadata-Only `DROP COLUMN` Rules
- **Eligibility**: O(1) metadata-only whenever `!in_explicit_pk && cur.schema_version < std::numeric_limits<uint16_t>::max()`:
  1. Record `SchemaVersionEntry{cur.schema_version, cur_physical_col_ids}` in `updated.schema_history` and bump `updated.schema_version = static_cast<uint16_t>(cur.schema_version + 1u)`.
  2. Drop ONLY indexes that reference `drop_idx` (enqueue ONLY those dropped `index_id`s in `flags.replaced_or_dropped_index_ids` for deferred `gc_drop`).
  3. On every **surviving** index, decrement `kc.col_idx` for any key column with `kc.col_idx > drop_idx` — **zero surviving index rebuilds, zero `index_id` churn, zero `cf_data` reads or writes**.
  4. Decrement `updated.pk_col_indices` entries `> drop_idx`.
  5. Stage `updated` via `Catalog::StageTableMutationInTxn` (`row_layout_rewritten = true`, `clear_stats = true`, `replaced_or_dropped_index_ids` for dropped indexes only) and call `txn->CommitStatement()`.
- **Streaming Fallbacks**:
  - When `in_explicit_pk == true` (`DROP COLUMN <pk_col> CASCADE`, which drops the explicit PK and migrates the table to hidden `_rowid`, changing every `cf_data` key and every secondary index's embedded PK suffix): route through `StreamRewritePkChangingTable` (allocating monotonic `_rowid`s, rebuilding surviving indexes with fresh `index_id`s, and clearing `schema_history` + `missing_default_value`).
  - When `!in_explicit_pk && cur.schema_version == std::numeric_limits<uint16_t>::max()`: route through `StreamRewriteNonPkTable` (wrapping `schema_version` back to `1`, clearing `schema_history` + `missing_default_value`).

#### Bounded, Cancellable Streaming for All Remaining `ALTER TABLE` Actions & `TRUNCATE`
`ReadAllLiveRows()` and `CommitRewrittenTableAndIndexes()` (which buffered `old_rows`, `new_rows`, `seen_pks`, `seen_unique_idx` in unbounded RAM) are **deleted completely** and replaced by three bounded streaming primitives (all calling `activity->CheckCancelled()` every `kCancelCheckStride = 256` rows):

1. **Read-Only Streaming Validation (`StreamValidateTableRows`)**:
   - Used by `SET NOT NULL`, `ADD CHECK`, `ADD FOREIGN KEY`, multi-column inline `CHECK` on O(1) `ADD COLUMN`, and child-table FK re-validation during `ALTER COLUMN TYPE`.
   - Opens `txn->ScanPrefix(table_prefix)`, decodes each row via `DecodeTableRow`, runs the validator callback, checks cancellation every 256 rows — **O(1) RAM**.
2. **Single-Pass Streaming Rewrite (`StreamRewriteNonPkTable`)**:
   - Used when PK logical key bytes do **not** change (`ALTER COLUMN TYPE` on non-PK column, volatile/`IDENTITY`/`SERIAL` `ADD COLUMN`, or `UINT16_MAX` wrap rewrite without PK change).
   - Allocates fresh `index_id`s for all indexes on `new_tbl`, clears `new_tbl.schema_history` and every column's `missing_default_value`, advances `new_tbl.schema_version` (`old + 1`, wrapping `UINT16_MAX -> 1` cleanly since every live row is overwritten at `alter_commit_ts` and `min_compatible_read_ts` blocks older snapshots).
   - Streams `txn->ScanPrefix(table_prefix)` (which sees snapshot + prior committed statements, never the current statement's puts):
     - Decodes row via `DecodeTableRow`, applies row transform + `NOT NULL`/`CHECK`/`FK` checks.
     - Writes `txn->BufferPut(old_pk_key, RowCodec::EncodeLiveRow(new_tbl.schema_version, new_row), WriteIntent::UPDATE)`.
     - Writes new index entries, checking `is_unique_non_null` duplicates via bounded/spillable `txn->HasPendingStatementWrite(rec.key)` (`23505`).
   - Stages `new_tbl` and calls `txn->CommitStatement()`.
3. **Two-Stage Spill-Backed Streaming Rewrite (`StreamRewritePkChangingTable`)**:
   - Used when PK logical key bytes change (`ADD PRIMARY KEY`, `DROP PRIMARY KEY`, or `ALTER COLUMN TYPE` on a PK column), preventing any collision between an old PK tombstone and another row's new PK insert.
   - Uses a tiny RAII `SpillableRowStream` (tracks buffered `(new_pk_key, new_encoded_row)` pairs under `MemoryManager` up to `config->work_mem_bytes`, seamlessly spilling to an `O_CREAT|O_RDWR` temp file under `spill_dir` with guaranteed unlink on destruction).
   - **Stage 1**: Streams `txn->ScanPrefix(table_prefix)` with `CheckCancelled()` every 256 rows -> decodes & transforms row, validates `NOT NULL`/`CHECK`/`FK`, computes `new_pk_key` + `new_encoded_row`, appends to `SpillableRowStream`, issues `txn->BufferDelete(old_pk_key)`, then calls `txn->CommitStatement()` (commits all old-key tombstones inside the active `kInternalSp` savepoint).
   - **Stage 2**: Rewinds and streams `SpillableRowStream` with `CheckCancelled()` every 256 rows -> checks `txn->HasPendingStatementWrite(new_pk_key)` for duplicate PK (`23505`, zero `seen_pks` RAM set), issues `txn->BufferPut(new_pk_key, new_encoded_row, WriteIntent::INSERT)`, decodes/projects index keys and checks `txn->HasPendingStatementWrite(rec.key)` for unique indexes (`23505`), stages `new_tbl` (with cleared `schema_history` & `missing_default_value`), and calls `txn->CommitStatement()`.
   - Atomicity: Both Stage 1 and Stage 2 execute inside `kInternalSp` (`ExecuteDdl` implicit txn or `ExecuteDdlInTxn` savepoint), so any `23505`, constraint error, or query cancellation rolls back every tombstone, put, and catalog change atomically.
4. **`ADD UNIQUE` (`HandleAddUnique`)**:
   - Already partially migrated to `HasPendingStatementWrite` in Wave 1c; remove its remaining `ReadAllLiveRows()` call and stream directly via `txn->ScanPrefix` + `DecodeTableRow` + `CheckCancelled()`.
5. **`TRUNCATE` (`ddl_executor.cpp`)**:
   - Add `CheckCancelled()` every 256 rows in both base-table and index scan-delete loops.

---

### 3.3 `src/execution/stats/` & `DefaultTypeWidthBytes` Lowering

1. **Move `DefaultTypeWidthBytes`**:
   - Move `CostModel::DefaultTypeWidthBytes(LogicalType)` to `DefaultTypeWidthBytes(LogicalType)` in `src/common/type.hpp` (keeping a 1-line forwarding static method on `CostModel` so optimizer callers don't churn).
2. **Move `stats_analyzer.{hpp,cpp}` -> `src/execution/stats/stats_analyzer.{hpp,cpp}`**:
   - Update `ScanAndSampleTable` to decode rows via `DecodeTableRow(table, ...)` (so evolved O(1) `ADD/DROP COLUMN` tables are analyzed accurately without rewrite!).
   - Remove `#include "optimizer/cost_model.hpp"` from `stats_analyzer.cpp` (uses `common/type.hpp`'s `DefaultTypeWidthBytes`).
   - Add a shared helper `RunTableAnalyzePass(Catalog& catalog, TxnManager& txn_mgr, const TableCatalogEntry& table, const AnalyzeOptions& opts)` in `src/execution/stats/` that encapsulates the 2-phase short-snapshot pattern (`Begin(REPEATABLE_READ, READ_ONLY)` -> `ScanAndSampleTable` -> commit/release snapshot -> `BuildTableStatsFromSample` -> `catalog.UpdateTableStats`), invoked by BOTH `Session::ExecuteAnalyze` and `Database::RunAutoAnalyzeInternal` (eliminating duplicate 2-phase orchestration while keeping `Session`'s MDL acquisition and `Database`'s `auto_analyze_stop_` wiring intact).

---

### 3.4 `Session` Control-Plane Extractions (`src/server/`)

1. **Table-Driven `GucRegistry` & `SessionConfig` (`src/server/guc_registry.{hpp,cpp}`, `src/server/session_config.{hpp,cpp}`)**:
   - `SessionConfig` owns `GucFrame gucs_`, `SessionGucs reset_gucs_`, `TransactionCharacteristics session_default_txn_chars_`, `txn_saved_gucs_`, `txn_saved_session_chars_`, and `savepoint_gucs_` / `savepoint_session_chars_`, exposing clean transaction lifecycle hooks: `OnBegin()`, `OnSavepoint()`, `OnRollbackToSavepoint(size_t idx)`, `OnReleaseSavepoint(size_t idx)`, `OnCommit()`, `OnRollback()`, plus `effective()` / `session()` / `default_txn_chars()` accessors.
   - `GucRegistry` holds a `static const` descriptor table (`GucDescriptor`) for all 37 GUCs (name, aliases such as `"time zone"`, mutability class `USERSET` / `POSTMASTER_RO` / `INTERNAL_RO`, typed parse/apply/reset/show callbacks), indexed by an `ankerl::unordered_dense::map<std::string_view, const GucDescriptor*>` initialized once.
   - Eliminates the ~700-line `if/else if` chain in `session_guc.cpp` while preserving exact SQLSTATEs (`55P02`, `0A000`, `22023`, `42704`), `SET LOCAL` outside-txn no-op behavior, multi-arg `search_path`, and `application_name` sync callback.
   - Delete `src/server/session_guc.cpp`.

2. **`PlanCacheManager` (`src/server/plan_cache_manager.{hpp,cpp}`)**:
   - Extracts `PlanCacheState`, `CachedParseBind`, `CachedGenericPlan`, `PspVariantEntry`, `PreparedPlanResult`, and `PreparePlanForExecution` from `session_plan_cache.cpp` / `session.hpp`.
   - Replaces internal `std::unordered_map` / `std::unordered_set` lookups (table stats version map, statement map on `Session`) with `ankerl::unordered_dense`.
   - Takes `(Catalog*, Transaction*, const SessionConfig&, PlanCacheState*, ...)` + a narrow `MdlAcquirer` callback (or `MetadataLockPlanner*`) so it has **zero** dependency on `Session`.
   - Delete `src/server/session_plan_cache.cpp`.

3. **`MetadataLockPlanner` (`src/server/metadata_lock_planner.{hpp,cpp}`)**:
   - Consolidates `src/server/mdl_extractor.{hpp,cpp}` and `src/server/session_mdl.cpp` behind a cohesive `MetadataLockPlanner` (keeping `ExtractMdlTargets` & `CanonicalizeMdlTargets` free functions for `mdl_extractor_test.cpp` compatibility).
   - Unifies the 10+ duplicated unqualified schema-resolution blocks into one shared `ResolveObjectSchema(...)` helper.
   - Eliminates duplicated `DROP TABLE` owned-sequence locking between AST extractor and closure planner.
   - Removes the unused `#include "parser/parser.hpp"` from `session_mdl.cpp`.
   - Takes `(Catalog*, LockManager*)` plus per-call `MdlExecContext{SessionActivity*, uint32_t session_pid, int64_t lock_timeout_ms}`, removing ~1,600 LOC from `Session`.
   - Delete `src/server/session_mdl.cpp`.

4. **Compile-Firewall Additions (`scripts/check_layer_deps.py`)**:
   - Enforce **zero `#include "server/..."`** inside `src/ddl/` and `src/execution/stats/`.
   - Enforce **zero `#include "optimizer/..."`** inside `src/execution/stats/`.
   - Enforce **zero PG wire includes (`wire/pg_wire*`, `wire/wire_codec*`, `wire/pg_connection*`)** inside `src/ddl/`.

---

## 4. Verification Plan

1. **Compile-Firewall & Build**:
   - `python3 scripts/check_layer_deps.py` passes with new `src/ddl/` and `src/execution/stats/` isolation invariants.
   - Zero compiler/linker warnings across `default`, `asan-ubsan`, and `tsan` under `-Wall -Wextra -Wpedantic`.
2. **Targeted New Unit & Integration Tests**:
   - **O(1) `ADD/DROP COLUMN` & Evolution Suite**:
     - `ADD COLUMN` with NULL, immutable constant, and `STABLE` (`CURRENT_TIMESTAMP`) defaults across all types (including composite `ARRAY`/`STRUCT`), verifying **zero `cf_data` row writes** (`WriteBuffer` contains only `0x03` meta key) and verifying subsequent `ALTER COLUMN SET/DROP DEFAULT` does **not** alter pre-existing historical rows.
     - Multi-version chained evolution (`v1 -> ADD c2 -> ADD c3 -> DROP c1 -> UPDATE 1 old row -> DROP c2 -> ADD c2 TEXT -> SELECT / IndexScan / MultiIndexScan / EPQ UPDATE / INSERT ON CONFLICT / FK / CREATE INDEX / ANALYZE`) + full DB restart verifying Protobuf `schema_history` + `missing_default_value` persistence.
     - `DROP COLUMN` verifying surviving indexes keep their `index_id` with shifted `col_idx` (zero rebuilds) while dropped-column indexes are enqueued in `gc_drop`.
     - `min_compatible_read_ts` (`40001`) still blocks older `REPEATABLE READ` snapshots after O(1) `ADD/DROP COLUMN`.
     - `schema_version == UINT16_MAX` wrap-around fallback to full streaming rewrite (`schema_version -> 1`, `schema_history` cleared).
   - **Bounded Streaming Rewrite & Cancellation Suite**:
     - `ADD PRIMARY KEY` / `DROP PRIMARY KEY` / `ALTER COLUMN pk TYPE` with low `work_mem = '64KB'` verifying spill-to-disk, zero `MemoryManager` leak, zero leftover spill files, key-swap collision safety, and `23505` duplicate detection.
     - Cooperative query cancellation (`SessionActivity::RequestCancel`) mid-`ALTER TABLE` and mid-`TRUNCATE` verifying prompt `57014` abort and clean savepoint/transaction rollback.
   - **Extracted Component Tests**:
     - `GucRegistry` + `SessionConfig` savepoint/rollback/reset/alias tests, `PlanCacheManager` invalidation & `unordered_dense` parity, `MetadataLockPlanner` regression parity, and `src/execution/stats/` unified manual + auto `ANALYZE` on evolved tables.
3. **Full Regression & Sanitizer Gate**:
   - `ctest --preset default -LE e2e` (`100%` pass).
   - `ctest --preset default -L e2e` (`100%` pass).
   - `asan-ubsan` on catalog, storage, DDL, ALTER TABLE, GUC, PlanCache, MDL, Stats, and Phase 6 suites (`0` errors).
   - `tsan` on concurrency, DDL, MDL, GC, SSI, and Auto-Analyze suites (`0` races).

---

## 5. Verification Summary (`2026-12-07`)

- **Commits**: `e385d9b`, `d07695f`, `fb71568`, `accb951`, `8c8ca70`, `913d8de`, `ec34ca3`.
- **Whole-Branch Adversarial Review (`4fea9da4`)**: 0 Critical, 2 Important (`BuildDdlExecContext` txn/stmt timestamps for `STABLE` functions; volatile guard on single-column O(1) `ADD COLUMN CHECK`), 1 Minor — all fixed in `ec34ca3`.
- **Compile-Firewall (`python3 scripts/check_layer_deps.py`)**: PASS (`src/ddl/` zero `server/` or wire includes; `src/execution/stats/` zero `server/` or `optimizer/` includes; `<rocksdb/...>` `2/158 = 1.3%`, `txn/txn.hpp` `18.4%`, `txn/lock_manager.hpp` `19.6%`).
- **Builds (`-Wall -Wextra -Wpedantic`)**: `default`, `asan-ubsan`, and `tsan` all built cleanly with **0 warnings**.
- **Tests (fresh post-`ec34ca3`)**:
  - `ctest --preset default -LE e2e -j4`: **862/863** + standalone `Phase54bTest.DynamicRangeQueueSkewWorkStealingAndNoWaitMode` **1/1 PASS** (**863/863** total, including 4 new Wave 2a unit & integration tests).
  - `ctest --preset default -L e2e`: **1/1 PASS** (`e2e_pytest`, 100/100 live PostgreSQL wire tests).
  - `ctest --preset asan-ubsan`: **170/170 PASS** (0 ASan/UBSan errors).
  - `ctest --preset tsan`: **116/116 PASS** (0 data races).
