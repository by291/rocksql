# Partitioning Stage 1A Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver RockSQL's Stage 1A general-purpose PostgreSQL declarative partitioning foundation (`RANGE`/`LIST`/`HASH`/`DEFAULT`, `ATTACH`/`DETACH`, cascading parent indexes, 4-epoch invalidation, canonical closure MDL, direct child-partition bound enforcement, and `pg_catalog` introspection) while locking all 6-stage `catalog.proto` wire tags up front.

**Architecture:** Model partitioned parents (`is_partitioned = true`) and child partitions (`parent_table_id != 0`) as first-class `TableCatalogEntry` objects backed by an immutable per-snapshot `PartitionDirectory` ($O(\log P)$ `RANGE`, $O(1)$ `LIST`/`HASH`), isolated into focused sibling TUs (`catalog_codec_partition.cpp`, `partition_directory.{hpp,cpp}`, `parse_ddl_partition.cpp`, `bind_ddl_partition.cpp`, `ddl_partition_executor.cpp`) to keep every translation unit strictly under the 2,500-LOC ceiling and preserve RockSQL's 19-module acyclic compile firewall.

**Tech Stack:** C++20 (`-Wall -Wextra -Wpedantic`), RocksDB UDT, Protobuf v3, `libpg-query`, `xxHash` (`XXH3_64bits_withSeed`), `ankerl::unordered_dense`, GoogleTest, CMake/Ninja presets (`default`, `asan-ubsan`, `tsan`).

**Spec:** `docs/superpowers/specs/2026-12-20-partitioning-stage-1a-catalog-ddl-mdl-design.md` (parent roadmap: `docs/superpowers/specs/2026-12-19-partitioning-and-columnar-modes-design.md`)

## Global Constraints

- **Compile firewall:** `python3 scripts/check_layer_deps.py` MUST exit `0` with `0` SCCs and `0` new `>2,500`-LOC warnings after every task (`catalog/catalog_codec_partition.cpp` added to Rule 2g allowlist strictly inside `src/catalog/`).
- **C++20 code style:** Braced `if`/`else`/`for`/`while` everywhere, descriptive identifiers, sorted `src/`-relative `#include`s, file header banners and logical section dividers, logical blank lines, detailed comments, `[[nodiscard]]`/`noexcept`, zero `dynamic_cast<...>`, zero new `thread_local`, zero `-Wall -Wextra -Wpedantic` warnings.
- **No `phase*` identifiers or commits:** Zero `phase\d` test names/filenames and zero meaningless commit messages; use descriptive Conventional Commits per task.
- **Wire & type invariants:** `sizeof(LogicalType) == 24` unchanged; strictly fresh Protobuf tags (`CheckConstraintDefPb: 5`, `ForeignKeyConstraintDefPb: 10`, `IndexCatalogEntryPb: 20`, `ColumnarReplicaSpecPb: 6..8`, `TableCatalogEntryPb: 23..31`); legacy `columnar_replica` without `columnar_mode` normalizes to `REPLICA`.
- **Lock-order invariant:** All MDL acquisition stays strictly pre-`Begin()` / pre-`Bind()` inside `MetadataLockPlanner::AcquireClosureMdl` sorted strictly by `(MdlObjectDomain, schema, name)` and merged with `MergeLockMode`.

## Review Focus

1. **Shifted `col_id`s on `ATTACH PARTITION`:** A standalone table that previously ran `DROP COLUMN` + `ADD COLUMN` matches parent columns in ordinal `(name, type)` order but has different physical `col_id`s; `ALTER TABLE parent` propagation (`ADD/DROP/RENAME COLUMN`, `SET/DROP NOT NULL`, `ALTER TYPE`) and `CREATE INDEX ON parent` MUST resolve child columns by column name / ordinal index rather than assuming identical `col_id`s. (Pinned in Task 6 `AttachShiftedColIdAndAlterParent` test.)
2. **Existing `DEFAULT` partition conflict on new sibling:** Creating or attaching a non-default partition when a `DEFAULT` partition already holds rows matching the new bound MUST fail with `23514` (`CHECK_VIOLATION`) without mutating catalog. (Pinned in Task 6 `DefaultPartitionConflictRejectsAttachAndCreate` test.)
3. **Concurrent `REPEATABLE READ` sibling writes during partition topology DDL:** Adding, attaching, detaching, or dropping a sibling partition bumps ONLY `parent.topology_epoch` (never `parent.schema_epoch`), invalidating `PlanCacheManager` while NEVER aborting concurrent `REPEATABLE READ` / `SERIALIZABLE` writers on untouched sibling partitions with `40001`. (Pinned in Task 2 and Task 7 TSan concurrency tests.)
4. **Detached child sequence safety (`IDENTITY` vs `SERIAL`):** `GENERATED ... AS IDENTITY` stays strictly on the parent (`child` has no `identity_seq_id`), so `DETACH PARTITION` + `DROP TABLE parent` never leaves a dangling `identity_seq_id` on the detached table. (Pinned in Task 6 `IdentityDetachDropParentNoDanglingSeq` test.)
5. **Logical parent zero-storage invariant:** A partitioned parent (`is_partitioned = true`) with `columnar_replica = on` or `CREATE INDEX ON parent` MUST NEVER allocate a `replica_id`, register a `ColumnarReplica` / `ChangeStream` subscription, or write `cf_data` / `cf_index` keys for `parent.table_id`. (Pinned in Task 6 `PartitionedParentZeroPhysicalStorageAndReplica` test.)

---

### Task 1: Partitioning Enums, Protobuf Schema, Codec & Deterministic `PartitionDirectory`

**Files:**
- Modify: `src/common/base/index_enums.hpp`
- Modify: `src/catalog/proto/catalog.proto`
- Modify: `src/catalog/catalog_types.hpp`
- Modify: `src/catalog/catalog_codec.hpp`, `src/catalog/catalog_codec.cpp`
- Create: `src/catalog/catalog_codec_partition.hpp` (private internal header `catalog_codec_internal.hpp` if needed; keep `.pb.h` strictly in `.cpp`) and `src/catalog/catalog_codec_partition.cpp`
- Create: `src/catalog/partition_directory.hpp`, `src/catalog/partition_directory.cpp`
- Modify: `scripts/check_layer_deps.py` (add `catalog/catalog_codec_partition.cpp` to Rule 2g Protobuf allowlist)
- Modify: `CMakeLists.txt` (add new sources to `rocksql_storage` and new test to `rocksql_storage_txn_tests`)
- Test: `tests/unit/partition_directory_test.cpp`

**Interfaces:**
- Produces:
  - `ColumnarStorageMode`, `PartitionStorageTier`, `PartitionStrategy`, `PartitionBoundKind`, `kPgHeapTableAmOid`, `kPgPaxTableAmOid` in `src/common/base/index_enums.hpp`.
  - `PartitionBoundDatum`, `PartitionSpec`, `PartitionBoundSpec`, `PartitionIntervalValue`, `PartitionLifecyclePolicy`, plus new fields on `CheckConstraintDef`, `ForeignKeyConstraintDef`, `IndexCatalogEntry`, `ColumnarReplicaSpec`, `TableCatalogEntry` in `src/catalog/catalog_types.hpp`.
  - `PartitionHashKey(std::span<const std::string_view> encoded_asc_keys) noexcept -> uint64_t` (fixed seed `0x5253514C50415254ULL`).
  - `PartitionDirectory`: `Build(const TableCatalogEntry& parent, std::span<const TableCatalogEntry* const> children) -> Result<PartitionDirectory>`, `ValidateNewBound(const PartitionBoundSpec& bound) const -> Status`, `RouteRow(std::span<const std::optional<std::string_view>> encoded_asc_keys) const -> uint32_t`, `RowMatchesPartitionBound(PartitionStrategy strategy, const PartitionBoundSpec& bound, std::span<const std::optional<std::string_view>> encoded_asc_keys) noexcept -> bool`, `CompareRangeTuples(...)`.

- [ ] **Step 1: Add enums, Protobuf tags, and C++ catalog types**
  - Add enums and AM OID constants to `src/common/base/index_enums.hpp`.
  - Append fresh Protobuf fields to `src/catalog/proto/catalog.proto` (`CheckConstraintDefPb: 5`, `ForeignKeyConstraintDefPb: 10`, `IndexCatalogEntryPb: 20`, `ColumnarReplicaSpecPb: 6..8`, new partition/mode messages, `TableCatalogEntryPb: 23..31`).
  - Add matching C++ value structs and helpers (`IsPartitionedParent`, `IsPartitionChild`, `EffectiveColumnarMode`, `HasReadyColumnarReplica` returning `false` on `is_partitioned`) to `src/catalog/catalog_types.hpp`.
- [ ] **Step 2: Implement Protobuf serialization in `src/catalog/catalog_codec_partition.cpp` and wire into `catalog_codec.cpp`**
  - Keep `.pb.h` confined to `catalog_codec.cpp` and `catalog_codec_partition.cpp` (register in `scripts/check_layer_deps.py` Rule 2g allowlist).
  - Normalize legacy `columnar_mode == NONE && has_columnar_replica` to `ColumnarStorageMode::REPLICA` on deserialize.
- [ ] **Step 3: Implement `src/catalog/partition_directory.{hpp,cpp}`**
  - Implement exact `RANGE` multi-column comparison (`MINVALUE < VALUE < MAXVALUE`), strict `lower < upper` validation, overlap check (`L1 < U2 && L2 < U1`), $O(\log P)$ binary-search routing, `LIST` $O(1)$ map + `NULL`, `HASH` `std::gcd` overlap check + `XXH3_64bits_withSeed(..., 0x5253514C50415254ULL)` routing, `DEFAULT` uniqueness, and `RowMatchesPartitionBound`.
- [ ] **Step 4: Write unit tests in `tests/unit/partition_directory_test.cpp` and verify**
  - Test Protobuf round-trip for all new fields + legacy upgrade normalization, `RANGE` multi-col & `MINVALUE`/`MAXVALUE`/`NULL`->`DEFAULT`, `LIST` + `NULL`, `HASH` `gcd` overlap & golden hash vector, and `RowMatchesPartitionBound`.
  - Run: `cmake --build build --target rocksql_storage_txn_tests && ./build/rocksql_storage_txn_tests --gtest_filter="PartitionDirectory*:*PartitionCodec*"` and `python3 scripts/check_layer_deps.py`.
- [ ] **Step 5: Commit**
  - Commit with message: `feat(catalog): add partitioning schema, codec, and PartitionDirectory`

---

### Task 2: 4-Epoch `TableEpochState`, Derived `CatalogSnapshot` Partition Indexes & `PlanCacheManager`

**Files:**
- Modify: `src/txn/txn_ddl_journal.hpp`
- Modify: `src/catalog/catalog_store.hpp`, `src/catalog/catalog_snapshot.cpp`, `src/catalog/catalog_store.cpp`, `src/catalog/catalog_ddl_commit.cpp`, `src/catalog/catalog.hpp`, `src/catalog/catalog.cpp`
- Modify: `src/server/plan_cache_manager.hpp`, `src/server/plan_cache_manager.cpp`
- Test: `tests/unit/catalog_partition_epoch_test.cpp` (added to `rocksql_storage_txn_tests`)

**Interfaces:**
- Consumes: `PartitionDirectory` and new `TableCatalogEntry` fields from Task 1.
- Produces:
  - `TableEpochState{schema_epoch, replica_epoch, topology_epoch, storage_gen_epoch}` in `catalog_store.hpp` (plus `GetTableTopologyEpoch`, `GetTableStorageGenEpoch` on `Catalog` / `CatalogStore`).
  - `TableEpochMutation{table_id, schema_mutated, replica_mutated, topology_mutated, storage_gen_mutated}` and `RecordTableEpochMutation(tid, schema, replica, topology = false, storage_gen = false)` on `TxnDdlJournal`.
  - Derived `CatalogSnapshot::partitions_by_parent_id` and `CatalogSnapshot::partition_dirs_by_parent_id`, plus child-cached `self_partition_strategy` and `self_partition_key_col_indices` populated in `RebuildDerivedIndexes()`.
  - `Catalog::GetChildPartitionIds(parent_tid, txn)` and `Catalog::GetPartitionDirectory(parent_tid, txn)`.

- [ ] **Step 1: Upgrade `TableEpochMutation` and `TableEpochState`**
  - Extend `TxnDdlJournal::TableEpochMutation` with `topology_mutated` and `storage_gen_mutated` (default `false` so existing callers stay source-compatible).
  - Replace `TableEpochPair` with `TableEpochState` in `CatalogStore`/`CatalogSnapshot` and wire `topology_epoch` / `storage_gen_epoch` bumping in `ValidateStageAndCommitDdl` even when the parent table's own `cf_meta` key was not rewritten!
  - Ensure `CatalogStore::CheckTableWriteCompatible` continues comparing strictly `schema_epoch`.
- [ ] **Step 2: Build derived partition indexes in `CatalogSnapshot::RebuildDerivedIndexes()`**
  - Populate `partitions_by_parent_id`, `partition_dirs_by_parent_id`, and child-local `self_partition_strategy` + `self_partition_key_col_indices` (resolved by column name/ordinal against parent's `partition_spec.key_col_ids`).
  - Expose read-only accessors on `CatalogStore`, `Catalog`, and `CatalogView`.
- [ ] **Step 3: Wire `topology_epoch` and `storage_gen_epoch` into `PlanCacheManager`**
  - Update `TableEpochDep` capture and `ValidatePlanDependencies` in `src/server/plan_cache_manager.{hpp,cpp}`.
- [ ] **Step 4: Write unit tests and verify**
  - Verify `topology_epoch` bump (without `schema_epoch` bump) updates `GetTableTopologyEpoch` while leaving `CheckTableWriteCompatible` passing for concurrent `REPEATABLE READ` transactions; verify `CatalogSnapshot` rebuilds `PartitionDirectory` across commit and RYOW overlays.
  - Run: `cmake --build build --target rocksql_storage_txn_tests rocksql_server && ./build/rocksql_storage_txn_tests --gtest_filter="CatalogPartitionEpoch*"` and `python3 scripts/check_layer_deps.py`.
- [ ] **Step 5: Commit**
  - Commit with message: `feat(catalog): add 4-epoch TableEpochState and derived partition directory`

---

### Task 3: Partitioning SQL Parser (`PARTITION BY`, `PARTITION OF`, `ATTACH`/`DETACH`, `USING`)

**Files:**
- Modify: `src/parser/ast.hpp`, `src/parser/parser_internal.hpp`, `src/parser/parse_ddl.cpp`
- Create: `src/parser/parse_ddl_partition.cpp`
- Modify: `CMakeLists.txt` (add `src/parser/parse_ddl_partition.cpp` to `rocksql_frontend` and new test to `rocksql_frontend_opt_tests`)
- Test: `tests/unit/partition_parser_test.cpp`

**Interfaces:**
- Consumes: `PartitionStrategy`, `PartitionBoundKind` from Task 1.
- Produces:
  - `ast::PartitionSpecAst`, `ast::PartitionBoundDatumAst`, `ast::PartitionBoundAst`.
  - New fields on `ast::CreateTableStmt` (`access_method`, `partition_spec`, `partition_of_parent`, `partition_bound`) and `ast::AlterTableAction` (`ATTACH_PARTITION`, `DETACH_PARTITION`, `partition_target`, `partition_bound`).

- [ ] **Step 1: Extend AST definitions in `src/parser/ast.hpp` and declare helpers in `src/parser/parser_internal.hpp`**
- [ ] **Step 2: Implement `src/parser/parse_ddl_partition.cpp` and wire dispatch from `src/parser/parse_ddl.cpp`**
  - Parse `PgQuery__PartitionSpec` (reject expression keys/collations/opclasses cleanly), `PgQuery__PartitionBoundSpec` (`RANGE` with `MINVALUE`/`MAXVALUE`, `LIST`, `HASH`, `DEFAULT`), `inh_relations` strictly when `partbound != nullptr` (keep rejecting `INHERITS` otherwise), `access_method`, `AT_AttachPartition`, and `AT_DetachPartition` (reject `CONCURRENTLY`/`FINALIZE` and multi-level subpartitioning cleanly).
- [ ] **Step 3: Write unit tests in `tests/unit/partition_parser_test.cpp` and verify**
  - Test parsing all 3 strategies (`RANGE` multi-col + `MINVALUE`/`MAXVALUE`, `LIST` + `NULL`, `HASH`), `DEFAULT`, `USING pax|heap`, `ATTACH`/`DETACH`, `WITH (...)` options, and all rejection cases (`INHERITS`, subpartitioning, expression partition key, `DETACH CONCURRENTLY`).
  - Run: `cmake --build build --target rocksql_frontend_opt_tests && ./build/rocksql_frontend_opt_tests --gtest_filter="PartitionParser*"` and `python3 scripts/check_layer_deps.py`.
- [ ] **Step 4: Commit**
  - Commit with message: `feat(parser): parse declarative partitioning DDL, ATTACH/DETACH, and USING`

---

### Task 4: Partitioning Binder, Storage Mode Gates & Constraint Validation

**Files:**
- Modify: `src/binder/bound_stmt.hpp`, `src/binder/binder.hpp`, `src/binder/bind_ddl.cpp`, `src/binder/bind_ddl_alter.cpp`, `src/binder/bind_ddl_index.cpp`, `src/binder/bind_select.cpp`, `src/binder/bind_dml.cpp`
- Create: `src/binder/bind_ddl_partition.cpp`
- Modify: `CMakeLists.txt` (add `src/binder/bind_ddl_partition.cpp` to `rocksql_frontend` and test to `rocksql_frontend_opt_tests`)
- Test: `tests/unit/partition_binder_test.cpp`

**Interfaces:**
- Consumes: AST from Task 3, `PartitionDirectory` and `CatalogView` from Tasks 1–2.
- Produces:
  - Extended `CreateTableRequest` (with `is_partitioned`, `parent_table_id`, `partition_spec`, `partition_bound`, `columnar_mode`, `has_parent_identity_excluded`).
  - Extended `BoundAlterTableAction` (`ATTACH_PARTITION`, `DETACH_PARTITION`, bound `PartitionBoundSpec`, target child ref).
  - Extended `BoundTableStorageOptions` with Stage 1A validation & `0A000` runtime gates for Stage 1C/2A/2B/2C options.

- [ ] **Step 1: Extend `BoundTableStorageOptions` and add `src/binder/bind_ddl_partition.cpp`**
  - Bind & validate all new `WITH (...)` options and `USING heap|pax`, enforcing conflict `22023`, unknown AM `42704`, and Stage 1A `0A000` runtime gates (`partition_interval`, `retention`, `columnar_order_by`, `tiered`, `columnar_tier*`, `USING pax`/`append_only`).
  - Implement `BindPartitionSpec` (key column resolution, scalar type eligibility, `LIST` 1-col rule, PK/`UNIQUE` partition-key containment `0A000`, no incoming FK referencing partitioned parent `0A000`).
  - Implement `BindPartitionBound` (constant folding + cast to key column types + `KeyCodec::EncodeValueAsc` + `StatValue` + `PartitionDirectory::ValidateNewBound`).
- [ ] **Step 2: Wire `PARTITION OF`, `ATTACH`/`DETACH`, child structural guards, cascading index guards, and parent query/DML Stage 1A gate**
  - Enforce same-schema rule (`child.schema_name == parent.schema_name`, `0A000`), PG-exact `IDENTITY` parent-only rule (children clear `identity_kind`/`identity_seq_id`), strict ordinal + PK parity on `ATTACH`, `ADD/DROP PK` `0A000` on partitioned parent, child structural `ALTER` & `is_inherited` `DROP CONSTRAINT` guards, `DROP INDEX` `2BP01` on `parent_index_id != 0`, `CREATE INDEX USING <sidecar>` `25001` in explicit txn, and Stage 1A parent `SELECT`/`INSERT`/`UPDATE`/`DELETE` `0A000` gate.
- [ ] **Step 3: Write binder unit tests in `tests/unit/partition_binder_test.cpp` and verify**
  - Run: `cmake --build build --target rocksql_frontend_opt_tests && ./build/rocksql_frontend_opt_tests --gtest_filter="PartitionBinder*"` and `python3 scripts/check_layer_deps.py`.
- [ ] **Step 4: Commit**
  - Commit with message: `feat(binder): bind declarative partitioning DDL, constraints, and mode gates`

---

### Task 5: Pre-Bind Canonical Closure MDL for Partitioned Tables

**Files:**
- Modify: `src/server/mdl_extractor.cpp`
- Modify: `src/server/metadata_lock_planner.cpp`
- Modify: `CMakeLists.txt` (add unit test to `rocksql_engine_unit_tests`)
- Test: `tests/unit/mdl_partition_test.cpp`

**Interfaces:**
- Consumes: Partition AST from Task 3 and `CatalogView::GetChildPartitionIds` / `GetPartitionDirectory` from Task 2.
- Produces: Complete pre-bind canonical `(MdlObjectDomain, schema, name)` MDL closure expansion for all partition DDL, cascading index DDL, direct child DDL/DML, and outgoing FK references.

- [ ] **Step 1: Extend `ExtractMdlTargets` (`src/server/mdl_extractor.cpp`)**
  - Emit parent `SHARE_UPDATE_EXCLUSIVE` + child `ACCESS_EXCLUSIVE` for `CREATE TABLE ... PARTITION OF`, `ATTACH PARTITION`, and `DETACH PARTITION` (plus child `INDEX` targets for cloned parent indexes when resolved in closure).
- [ ] **Step 2: Extend `MetadataLockPlanner::AcquireClosureMdl` (`src/server/metadata_lock_planner.cpp`)**
  - Expand partitioned parent targets to child partitions per Spec Section 4.4 lock table (`SHARE_ROW_EXCLUSIVE` for B-Tree/GIN `CREATE INDEX ON parent`, `SHARE_UPDATE_EXCLUSIVE` for online sidecar / `CREATE PARTITION` / `ATTACH` / `DETACH` / direct `DROP TABLE child`, `ACCESS_SHARE` on existing `DEFAULT` child during `CREATE PARTITION`/`ATTACH`, `SHARE_ROW_EXCLUSIVE` on parent's outgoing FK `ref_tbl`s during `CREATE PARTITION`/`ATTACH`, and `ACCESS_SHARE` on parent during direct child DML/SELECT).
  - Verify all expanded targets pass through `CanonicalizeMdlTargets` (`(MdlObjectDomain, schema, name)` + `MergeLockMode`).
- [ ] **Step 3: Write unit tests in `tests/unit/mdl_partition_test.cpp` and verify**
  - Verify canonical sort order, exact lock modes for every row of Spec Section 4.4, and that `SHARE_UPDATE_EXCLUSIVE` serializes concurrent partition topology DDL while allowing concurrent `ROW_EXCLUSIVE` on sibling partitions.
  - Run: `cmake --build build --target rocksql_engine_unit_tests && ./build/rocksql_engine_unit_tests --gtest_filter="MdlPartition*"` and `python3 scripts/check_layer_deps.py`.
- [ ] **Step 4: Commit**
  - Commit with message: `feat(server): add canonical parent-child partition MDL closure expansion`

---

### Task 6: Transactional Partition DDL Execution, Cascading Indexes & Child Bound Enforcement

**Files:**
- Modify: `src/catalog/catalog_ddl_table.cpp`, `src/catalog/catalog_ddl_index_seq.cpp`
- Modify: `src/ddl/ddl_context.hpp`, `src/ddl/ddl_executor.cpp`, `src/ddl/alter_table_executor.cpp`
- Create: `src/ddl/ddl_partition_executor.hpp`, `src/ddl/ddl_partition_executor.cpp`
- Modify: `src/server/session_utility.cpp` (or `session.cpp` — activate `std::vector<PrebuiltSidecarBackfill>` post-commit)
- Modify: `src/execution/operators/insert.cpp`, `src/execution/operators/update.cpp`, `src/server/copy/copy_executor.cpp`
- Modify: `CMakeLists.txt` (add `src/ddl/ddl_partition_executor.cpp` to `rocksql_server` and `tests/integration/partition_ddl_test.cpp` to `rocksql_integration_tests`)
- Test: `tests/integration/partition_ddl_test.cpp`

**Interfaces:**
- Consumes: Bound statements from Task 4, MDL closure from Task 5, `PartitionDirectory` + `TableEpochState` from Tasks 1–2.
- Produces: End-to-end transactional execution of all Stage 1A DDL (`CREATE PARTITION BY`, `PARTITION OF`, `ATTACH`, `DETACH`, cascading `CREATE/DROP INDEX`, cascading `DROP/TRUNCATE/ALTER TABLE parent`, direct `DROP TABLE child`) + direct child `INSERT`/`UPDATE`/`COPY` partition-bound enforcement (`23514`).

- [ ] **Step 1: Catalog zero-storage parent invariants & `parent_index_id` support**
  - Ensure `CreateTableInTxn` skips `replica_id` allocation and `SidecarDdlOp` emission when `is_partitioned == true`.
  - Support logical parent index creation (`CreateIndexInTxn` with `is_partitioned == true` skips `cf_index`/sidecar artifact allocation) and child `parent_index_id` persistence.
  - Ensure direct `DropTableInTxn(child)` records `topology_mutated = true` on `child->parent_table_id`.
- [ ] **Step 2: Implement `src/ddl/ddl_partition_executor.{hpp,cpp}` and wire into `ddl_executor.cpp` & `alter_table_executor.cpp`**
  - Implement `CREATE TABLE child PARTITION OF parent` (RYOW overlap check, `DEFAULT` conflict scan, child creation, parent index cloning, `parent.topology_epoch` bump).
  - Implement `ATTACH PARTITION` (RYOW overlap check, `DEFAULT` conflict scan, single-pass child scan for bound + parent `CHECK` + parent outgoing `FOREIGN KEY`, index matching vs backfill with `25001` sidecar txn-block guard, multi-artifact `PrebuiltSidecarBackfill`, `is_inherited = true`, `parent.topology_epoch` bump).
  - Implement `DETACH PARTITION` (clear `parent_table_id`, `partition_bound`, `parent_index_id = 0`, `is_inherited = false`, `parent.topology_epoch` bump).
  - Implement cascading `CREATE/DROP INDEX ON parent`, cascading `DROP/TRUNCATE TABLE parent`, and cascading `ALTER TABLE parent` (resolving child columns by name so shifted `col_id`s on attached children evolve cleanly).
- [ ] **Step 3: Implement direct child-partition bound enforcement (`23514`) & parent `COPY` gate (`0A000`)**
  - Validate incoming/modified rows in `InsertOperator`, `UpdateOperator`, and `CopyExecutor` via `PartitionDirectory::RowMatchesPartitionBound` whenever `table->IsPartitionChild()`.
- [ ] **Step 4: Write comprehensive integration tests in `tests/integration/partition_ddl_test.cpp` and verify**
  - Cover all Review Focus items (#1 shifted `col_id` `ATTACH` + `ALTER parent`, #2 `DEFAULT` conflict rejection, #4 `IDENTITY` detach + drop parent, #5 parent zero physical storage/replica), plus cascading indexes (B-Tree, GIN, sidecar), `DROP`/`TRUNCATE`/`ALTER` parent, direct child bound `23514`, and stage gates `0A000`/`25001`/`2BP01`.
  - Run: `cmake --build build --target rocksql_integration_tests && ./build/rocksql_integration_tests --gtest_filter="PartitionDdl*"` and `python3 scripts/check_layer_deps.py`.
- [ ] **Step 5: Commit**
  - Commit with message: `feat(ddl): execute declarative partitioning DDL, cascading indexes, and bound checks`

---

### Task 7: Live `pg_catalog` Introspection, `SIGKILL` Recovery & TSan Concurrency Gates

**Files:**
- Modify: `src/catalog/pg_catalog/static_tables.cpp` (add `pax` AM OID `3301` to `pg_am`)
- Modify: `src/catalog/pg_catalog/empty_views.cpp` (remove empty `pg_inherits`)
- Modify: `src/catalog/pg_catalog/pg_live_catalog_tables.cpp` (`pg_class` `relkind`/`relispartition`/`relam`, live `pg_inherits`, live `pg_partitioned_table`)
- Modify: `tests/integration/partition_ddl_test.cpp` (add `pg_catalog`, `fork()+execve()` `SIGKILL` recovery, and concurrent TSan tests)

**Interfaces:**
- Consumes: All Stage 1A catalog metadata & DDL from Tasks 1–6.
- Produces: Full PostgreSQL-compatible `pg_catalog` partition introspection and verified crash/concurrency safety across `default`, `asan-ubsan`, and `tsan` presets.

- [ ] **Step 1: Implement `pg_catalog` virtual table updates**
  - `pg_am`: emit `pax` (`oid = 3301`, `amtype = 't'`).
  - `pg_class`: emit `relkind = 'p'` / `'I'`, `relispartition = true` for child partitions & linked child indexes, `relam = 0` for partitioned parents.
  - `pg_inherits`: live rows for every child partition and linked child index.
  - `pg_partitioned_table`: live rows `(partrelid, partstrat, partnatts, partdefid, partattrs)` for every partitioned parent.
- [ ] **Step 2: Add `pg_catalog`, `SIGKILL` crash-recovery, and concurrent TSan tests**
  - Verify `pg_class`, `pg_inherits`, `pg_partitioned_table`, `pg_am` across `CREATE`/`ATTACH`/`DETACH`/`DROP`.
  - Verify crash recovery across `SIGKILL` restores parent, children, bounds, `PartitionDirectory`, cascading indexes, and `pg_inherits` identically.
  - Verify concurrent `CREATE PARTITION` / `ATTACH` / `DETACH` alongside `REPEATABLE READ` `INSERT` / `SELECT` on sibling partitions produces zero deadlocks, zero TSan races, and zero spurious `40001` aborts!
- [ ] **Step 3: Commit `pg_catalog` + tests**
  - Commit with message: `feat(catalog): expose pg_inherits, pg_partitioned_table, and partition metadata`
- [ ] **Step 4: Run full Stage 1A verification suite**
  - `python3 scripts/check_layer_deps.py`
  - `ctest --preset default -LE e2e --output-on-failure`
  - Build & run partition tests under `asan-ubsan` and `tsan` presets.
