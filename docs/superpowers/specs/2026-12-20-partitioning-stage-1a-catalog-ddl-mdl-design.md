# Partitioning Stage 1A: Declarative Partitioning Catalog, DDL, Cascading Indexes & Closure MDL — Design Specification

**Date:** 2026-12-20
**Status:** Approved (Builder Check Completed)
**Parent Architecture:** `docs/superpowers/specs/2026-12-19-partitioning-and-columnar-modes-design.md` (commit `7799b36d`)
**Prerequisite Milestones:** RockSQL baseline (`main` at `7799b36d` — 5-CF UDT RocksDB, PAX columnar replicas, 5 sidecar engines, 6-mode MDL `MetadataLockPlanner`, `PlanCacheManager`)
**Target Location:** `docs/superpowers/specs/2026-12-20-partitioning-stage-1a-catalog-ddl-mdl-design.md`

---

## 1. Intent, Goals, Non-Goals & Anti-Goals

### Intent & Why
The approved 6-stage roadmap (`1A → 1B → 1C → 2A → 2B → 2C`) introduces general-purpose PostgreSQL declarative partitioning and unified three-mode columnar storage (`replica`, `tiered`, `append_only`). **Stage 1A** establishes the permanent metadata, binary wire format, DDL lifecycle, cascading index, epoch-invalidation, and deadlock-free MDL foundation so Stages `1B` through `2C` can build cleanly on top without a single Protobuf migration, Catalog refactor, or lock-order redesign.

Specifically, Stage 1A solves five long-term architectural concerns up front:
1. **Zero-rework binary & catalog wire schema**: Locks all fresh `catalog.proto` tags (`ColumnarReplicaSpecPb` tags `6..8`, `IndexCatalogEntryPb` tag `20`, `TableCatalogEntryPb` tags `23..31`) and C++ value types once in Stage 1A so later stages never mutate on-disk table/index encoding.
2. **4-Epoch separation (`TableEpochState`)**: Splits `topology_epoch` (partition add/drop/attach/detach) and `storage_gen_epoch` (background `S_stage` swaps in Stage 2C) away from `schema_epoch` right now so `PlanCacheManager` invalidates parent plans immediately without causing spurious `40001 SERIALIZATION_FAILURE` aborts on concurrent `REPEATABLE READ`/`SERIALIZABLE` writers targeting untouched sibling partitions.
3. **PG-native first-class child tables & cascading indexes**: Models every partition as a real `TableCatalogEntry` with tree-ready `parent_table_id`, deterministic `PartitionDirectory` ($O(\log P)$ `RANGE`, $O(1)$ `LIST`/`HASH`), and parent-linked secondary indexes (`parent_index_id`).
4. **Deadlock-free canonical MDL closure**: Expands parent/child partition closures inside `MetadataLockPlanner::AcquireClosureMdl` strictly using RockSQL's existing global `(MdlObjectDomain, schema_name, object_name)` ordering and 6-mode conflict lattice (`src/txn/lock_mode.hpp`).
5. **Day-1 data integrity & strict stage gates**: Enforces `child.partition_bound` on direct `INSERT`/`UPDATE`/`COPY` to any child partition (`23514`), rejects parent-table queries/DML cleanly (`0A000`) until Stage 1B lands `PhysicalPartitionAppend`/routing, and rejects unimplemented Stage 1C/2A/2B/2C DDL options cleanly (`0A000`) rather than silently accepting dead metadata.

### Goals
1. **Shared Enums & Deterministic `PartitionDirectory` (`src/common/base/index_enums.hpp`, `src/catalog/partition_directory.{hpp,cpp}`)**:
   - Define `ColumnarStorageMode`, `PartitionStorageTier`, `PartitionStrategy`, `PartitionBoundKind`.
   - Implement deterministic `PartitionHashKey` (`XXH3_64bits_withSeed` with fixed seed `0x5253514C50415254ULL` `"RSQLPART"` over canonical `KeyCodec::EncodeValueAsc` bytes) and `PartitionDirectory` (bound validation, overlap detection for `RANGE`/`LIST`/`HASH`/`DEFAULT`, single-row bound matching, and $O(\log P)$/$O(1)$ routing lookup).
2. **Complete Catalog & Protobuf Contract (`src/catalog/`)**:
   - Extend `catalog.proto`, `catalog_types.hpp`, `catalog_codec_partition.cpp` (dedicated sibling TU keeping `catalog_codec.cpp` bloat zero), and `CatalogSnapshot::RebuildDerivedIndexes()` (`partitions_by_parent_id` + `partition_dirs_by_parent_id`).
   - Upgrade `TableEpochPair` → `TableEpochState` (`schema_epoch`, `replica_epoch`, `topology_epoch`, `storage_gen_epoch`) across `TxnDdlJournal`, `CatalogStore`, `CatalogSnapshot`, and `PlanCacheManager`.
3. **Declarative Partitioning Parser & Binder (`src/parser/parse_ddl_partition.cpp`, `src/binder/bind_ddl_partition.cpp`)**:
   - Parse `PARTITION BY RANGE|LIST|HASH (...)`, `CREATE TABLE ... PARTITION OF ... FOR VALUES ... | DEFAULT`, `ALTER TABLE ... ATTACH|DETACH PARTITION`, `USING pax|heap`, and extended `WITH (...)` options cleanly via `libpg-query` in dedicated sibling TUs (keeping `parse_ddl.cpp`, `bind_ddl.cpp`, and `bind_ddl_alter.cpp` strictly `<= 2,500` LOC).
   - Validate partition key columns/types, PK/`UNIQUE` partition-key containment, non-overlapping bounds, homogeneous mode families (`NONE`/`REPLICA` active in Stage 1A; `TIERED`/`APPEND_ONLY`/`partition_interval`/`retention`/`columnar_order_by` cleanly gated `0A000` until their implementing stages).
4. **Atomic Transactional DDL & Cascading Index Lifecycle (`src/ddl/ddl_partition_executor.cpp`, `src/catalog/catalog_ddl_table.cpp`, `catalog_ddl_index_seq.cpp`)**:
   - `CREATE TABLE parent PARTITION BY ...`, `CREATE TABLE child PARTITION OF parent ...` (inheriting columns, defaults, `CHECK`, `NOT NULL`, `PK`, `UNIQUE`, `FK`, `col_id`s, parent indexes, and mode family).
   - `ALTER TABLE parent ATTACH PARTITION child` (exact schema check by column name + single-pass partition-bound & `CHECK` verification scan + parent index matching/auto-backfill + `topology_epoch` bump).
   - `ALTER TABLE parent DETACH PARTITION child` (unlinks child & child indexes into independent standalone objects + `topology_epoch` bump).
   - Cascading `CREATE INDEX ON parent` (allocates logical parent index + clones/backfills linked child indexes with `parent_index_id`), cascading `DROP INDEX parent_idx`, blocking direct `DROP INDEX` on inherited child indexes (`2BP01`).
   - Cascading `DROP TABLE parent`, `TRUNCATE TABLE parent`, and `ALTER TABLE parent` (`ADD/DROP/RENAME COLUMN`, `SET/DROP DEFAULT`, `SET/DROP NOT NULL`, `ADD/DROP CHECK`, `ALTER COLUMN TYPE`, `SET/RESET RELOPTIONS`), while rejecting direct structural `ALTER TABLE child` (`42809`/`0A000`) and permitting per-child reloptions (`columnar_replica`, `toast_*`).
5. **Pre-Bind Canonical Closure MDL (`src/server/mdl_extractor.cpp`, `src/server/metadata_lock_planner.cpp`)**:
   - Expand parent/child closures inside `AcquireClosureMdl` strictly in RockSQL's canonical `(MdlObjectDomain, schema, name)` order using the existing 6-mode lock lattice (`SHARE_UPDATE_EXCLUSIVE` on parent serializes concurrent partition topology DDL cleanly without locking untouched siblings).
6. **Child-Partition Bound Enforcement & `pg_catalog` Introspection**:
   - Enforce `child->partition_bound` on direct `INSERT`/`COPY`/`UPDATE` into any child partition (`23514`).
   - Fail fast cleanly (`0A000`) on direct `SELECT`/`INSERT`/`UPDATE`/`DELETE`/`COPY` targeting a partitioned parent until Stage 1B.
   - Expose live `pg_catalog.pg_class` (`relkind = 'p'/'I'`, `relispartition`, `relam`), `pg_catalog.pg_inherits` (promoted from `empty_views.cpp`), `pg_catalog.pg_partitioned_table`, and `pg_catalog.pg_am` (`pax` AM reserved).

### Non-Goals (Explicitly Deferred to Later Stages)
- **Parent-table query execution, Partition Pruning, `PhysicalPartitionAppend`, `INSERT` routing, cross-partition `UPDATE` migration, and parent aggregated `ANALYZE` stats**: Deferred cleanly to **Stage 1B**.
- **Automatic `RANGE` interval creation (`partition_interval`) and background TTL drop (`retention`)**: Deferred cleanly to **Stage 1C** (Protobuf/Catalog structs locked now; SQL DDL activation returns `0A000` in Stage 1A).
- **PAX `columnar_order_by` clustering & `cf_sys` PAX Segment Ledger**: Deferred cleanly to **Stage 2A**.
- **`tiered` cold sealing, `storage_id` patch overlay & thawing**: Deferred cleanly to **Stage 2B**.
- **`append_only` (`USING pax`) direct-to-PAX & micro-batch staging**: Deferred cleanly to **Stage 2C**.
- **Multi-level nested subpartitioning** (`CREATE TABLE child PARTITION OF parent ... PARTITION BY ...`): Rejected cleanly (`0A000`) in Stage 1A; `TableCatalogEntry` metadata supports arbitrary depth when enabled later.
- **Cross-schema partitions** (`CREATE TABLE s2.child PARTITION OF s1.parent` or `ATTACH PARTITION` across different schemas): Rejected cleanly (`0A000`) in Stage 1A (`child.schema_name == parent.schema_name` enforced in Binder); per-child `schema_name` in `TableCatalogEntry` leaves cross-schema support open without format changes.
- **`ALTER TABLE parent ADD/DROP PRIMARY KEY`**: Rejected cleanly (`0A000`) in Stage 1A (declare `PRIMARY KEY` at `CREATE TABLE ... PARTITION BY` time; `ADD/DROP UNIQUE` constraints ARE supported via cascading `parent_index_id`).
- **`ALTER TABLE parent DETACH PARTITION child CONCURRENTLY | FINALIZE`**: Rejected cleanly (`0A000`).
- **Incoming `FOREIGN KEY ... REFERENCES partitioned_parent(...)`**: Rejected cleanly (`0A000`); outgoing FKs from a partitioned parent are supported and inherited by child partitions.

### Anti-Goals (Hard Invariants)
- **Zero Compile-Firewall Regressions** (`python3 scripts/check_layer_deps.py` exit `0`, `0` SCCs, `0` new `>2,500`-LOC TU warnings):
  - `src/parser/parse_ddl.cpp` (currently 2,296 LOC) MUST NOT exceed 2,500 LOC -> put new partition parsing in `src/parser/parse_ddl_partition.cpp`.
  - `src/catalog/catalog_codec.cpp` (currently 2,756 LOC) MUST NOT grow meaningfully -> put new partition/mode Protobuf helpers in `src/catalog/catalog_codec_partition.cpp` and register it in Rule 2g's explicit `.pb.h` allowlist in `scripts/check_layer_deps.py` (strictly confined inside `src/catalog/`).
  - `src/binder/bind_ddl_partition.cpp` and `src/ddl/ddl_partition_executor.cpp` isolate new partition binding and DDL orchestration so `bind_ddl.cpp`, `bind_ddl_alter.cpp`, `ddl_executor.cpp`, and `alter_table_executor.cpp` stay well under 2,500 LOC.
  - Zero `dynamic_cast<...>`, zero new `thread_local`, zero `<rocksdb/...>` / `<pg_query.h>` / `.pb.h` leaks, `sizeof(LogicalType)` remains 24 bytes, `-Wall -Wextra -Wpedantic` zero warnings.
- **Zero Lock-Hierarchy or MDL Order Inversions**:
  - `MetadataLockPlanner` MUST NEVER sort MDL targets by `table_id`; all closures sort strictly by `(MdlObjectDomain, schema, name)` and merge via `MergeLockMode`.
  - Never create a `ColumnarReplica`, `ChangeStream` subscription, or `cf_data` / `cf_index` keys for a logical partitioned parent (`is_partitioned == true`).
- **100% Backward Compatibility**:
  - Existing non-partitioned tables and `WITH (columnar_replica = on)` behave identically with zero regressions across existing unit, integration, and sqllogictest suites.

---

## 2. Architectural Approaches Considered

### Approach 1 (Selected): First-Class Child `TableCatalogEntry` + Dedicated `PartitionDirectory` + `TableEpochState` + Sibling TU Decomposition
- **Design**:
  - Store parent (`is_partitioned = true`) and child (`parent_table_id != 0`) as standard `TableCatalogEntry` objects in `cf_meta`, with derived `PartitionDirectory` built once per `CatalogSnapshot` publication.
  - Isolate partition logic into focused sibling TUs (`parse_ddl_partition.cpp`, `bind_ddl_partition.cpp`, `partition_directory.{hpp,cpp}`, `catalog_codec_partition.cpp`, `ddl_partition_executor.cpp`) matching RockSQL's existing module boundaries and 2,500-LOC ceiling.
  - Upgrade `TableEpochPair` to `TableEpochState` now so Stages 1B, 1C, 2B, and 2C inherit exact epoch semantics without revisiting `CatalogStore` or `PlanCacheManager`.
  - Resolve `ATTACH PARTITION` column correspondence by column name (mapping parent columns to child columns without requiring physical `col_id` renumbering on the attached child), while `CREATE TABLE ... PARTITION OF` clones parent `col_id`s verbatim.
- **Trade-offs**:
  - Slight extra code in `ALTER TABLE parent` propagation to look up child columns by name (rather than assuming identical `col_id`s after `ATTACH`), which completely avoids rewriting existing `cf_data` rows during `ATTACH PARTITION`!

### Approach 2 (Rejected): Require Identical Physical `col_id`s on `ATTACH PARTITION` (or Force Row Rewrite on `ATTACH`)
- **Why rejected**: Any standalone table that ever ran `ALTER TABLE ... DROP COLUMN` + `ADD COLUMN` before `ATTACH PARTITION` has higher `col_id`s than a freshly created parent; forcing a full `cf_data` rewrite or rejecting `ATTACH` violates PostgreSQL's O(1)-metadata `ATTACH PARTITION` expectations. Looking up child columns by name during DDL propagation is trivial (~10 lines) and works with zero row rewrites.

### Approach 3 (Rejected): Defer `TableEpochState` (`topology_epoch`) and `parent_index_id` Until Stage 1C / 2B
- **Why rejected**: Adding `topology_epoch` and `parent_index_id` later would require retrofitting `CatalogSnapshot`, `TxnDdlJournal`, `CatalogStore::ValidateStageAndCommitDdl`, `PlanCacheManager`, and `CreateIndex`/`DropIndex`/`Attach`/`Detach` twice. Locking them in Stage 1A costs ~150 lines now and saves full rework later.

---

## 3. Data Structures, Binary Formats & Key Contracts

### 3.1 Shared Enums (`src/common/base/index_enums.hpp`)
Add pure POD enums (zero new dependencies; Tier 1 leaf header):
```cpp
// Per-table columnar storage mode (see master partitioning & 3-mode design).
enum class ColumnarStorageMode : uint8_t {
  NONE = 0,         // Pure RocksDB row store
  REPLICA = 1,      // RocksDB authoritative + async PAX replica (existing mode)
  TIERED = 2,       // Partitioned hot/cold lifecycle (Stage 2B)
  APPEND_ONLY = 3,  // Pure PAX authoritative storage (`USING pax`, Stage 2C)
};

// Lifecycle tier of a child partition belonging to a `TIERED` parent (Stage 2B).
enum class PartitionStorageTier : uint8_t {
  HOT = 0,
  SEALING = 1,
  COLD = 2,
  THAWING = 3,
};

// Declarative partitioning strategy on a partitioned parent table.
enum class PartitionStrategy : uint8_t {
  NONE = 0,
  RANGE = 1,
  LIST = 2,
  HASH = 3,
};

// Endpoint kind for one column of a `RANGE` or `LIST` partition bound.
enum class PartitionBoundKind : uint8_t {
  VALUE = 0,
  MINVALUE = 1,
  MAXVALUE = 2,
};
```
Also reserve the canonical `pg_am.oid` constant for `pax` in `src/common/base/index_enums.hpp` (or `static_tables.cpp` alongside `heap` OID `2`):
```cpp
inline constexpr int64_t kPgHeapTableAmOid = 2;
inline constexpr int64_t kPgPaxTableAmOid = 3301;
```

### 3.2 `catalog.proto` Exact Schema Additions (`src/catalog/proto/catalog.proto`)
All tags are strictly fresh and proto3-backward-compatible:

1. **`CheckConstraintDefPb`** (existing tags `1..4`; add tag `5`):
   ```protobuf
   bool is_inherited = 5;  // True when inherited from parent table (blocks child DROP CONSTRAINT; cleared on DETACH)
   ```
2. **`ForeignKeyConstraintDefPb`** (existing tags `1..9`; add tag `10`):
   ```protobuf
   bool is_inherited = 10; // True when inherited from parent table (blocks child DROP CONSTRAINT; cleared on DETACH)
   ```
3. **`IndexCatalogEntryPb`** (existing tags `1..19`; add tag `20`):
   ```protobuf
   uint32 parent_index_id = 20;  // 0 for standalone or parent-level index; >0 on linked child index
   ```
4. **`ColumnarReplicaSpecPb`** (existing tags `1..5`; add tags `6..8`):
   ```protobuf
   repeated uint32 order_by_col_ids = 6;
   repeated bool order_by_desc = 7;
   bool hot_replica = 8;
   ```
5. **New Partitioning & Storage-Mode Messages**:
   ```protobuf
   enum ColumnarStorageModePb {
     COLUMNAR_MODE_NONE = 0;
     COLUMNAR_MODE_REPLICA = 1;
     COLUMNAR_MODE_TIERED = 2;
     COLUMNAR_MODE_APPEND_ONLY = 3;
   }

   enum PartitionStorageTierPb {
     PARTITION_TIER_HOT = 0;
     PARTITION_TIER_SEALING = 1;
     PARTITION_TIER_COLD = 2;
     PARTITION_TIER_THAWING = 3;
   }

   enum PartitionStrategyPb {
     PARTITION_STRATEGY_NONE = 0;
     PARTITION_STRATEGY_RANGE = 1;
     PARTITION_STRATEGY_LIST = 2;
     PARTITION_STRATEGY_HASH = 3;
   }

   enum PartitionBoundKindPb {
     BOUND_VALUE = 0;
     BOUND_MINVALUE = 1;
     BOUND_MAXVALUE = 2;
   }

   message PartitionBoundDatumPb {
     PartitionBoundKindPb kind = 1;
     bytes encoded_asc_key = 2;   // Canonical `KeyCodec::EncodeValueAsc` bytes when `BOUND_VALUE`
     StatValuePb typed_value = 3; // Typed value for SQL rendering (`pg_get_expr`) & interval arithmetic
   }

   message PartitionSpecPb {
     PartitionStrategyPb strategy = 1;
     repeated uint32 key_col_ids = 2;
   }

   message PartitionBoundSpecPb {
     bool is_default = 1;
     repeated PartitionBoundDatumPb range_lower = 2;
     repeated PartitionBoundDatumPb range_upper = 3;
     repeated PartitionBoundDatumPb list_values = 4;
     bool list_has_null = 5;
     uint32 hash_modulus = 6;
     uint32 hash_remainder = 7;
   }

   message PartitionIntervalValuePb {
     bool is_set = 1;
     bool is_time_interval = 2;
     int32 months = 3;
     int32 days = 4;
     int64 usecs = 5;
     int64 int64_step = 6;
   }

   message PartitionLifecyclePolicyPb {
     PartitionIntervalValuePb partition_interval = 1;
     PartitionIntervalValuePb retention = 2;
     PartitionIntervalValuePb tier_after = 3;
     uint32 auto_create_lookahead = 4;
   }
   ```
6. **`TableCatalogEntryPb`** (existing tags `1..22`, reserved `18`; add tags `23..31`):
   ```protobuf
   bool is_partitioned = 23;
   uint32 parent_table_id = 24;
   PartitionSpecPb partition_spec = 25;
   PartitionBoundSpecPb partition_bound = 26;
   PartitionLifecyclePolicyPb partition_policy = 27;
   ColumnarStorageModePb columnar_mode = 28;
   PartitionStorageTierPb storage_tier = 29;
   uint64 pax_ledger_artifact_id = 30;
   bool auto_created_partition = 31;
   ```
   - **Legacy Normalization on Deserialize**: If `pb.columnar_mode() == COLUMNAR_MODE_NONE` and `pb.has_columnar_replica()`, normalize `entry.columnar_mode = ColumnarStorageMode::REPLICA` in `catalog_codec.cpp` so existing databases upgrade seamlessly with zero migration!
   - **Note on `StatValuePb` Coverage**: Verify `StatValuePb` in `catalog.proto` covers every partition-key-eligible scalar type (`BOOL`, `INT2`/`INT4`/`INT8`, `FLOAT4`/`FLOAT8`, `NUMERIC`, `TEXT`/`VARCHAR`, `BYTEA`, `UUID`, `DATE`, `TIME`, `TIMESTAMP`, `TIMESTAMPTZ`). If any scalar type (e.g., `UUID` or `TIME`) is missing from `StatValuePb`, store its canonical `Value` bytes via `encoded_asc_key` + `StatValuePb` string/bytes fallback or extend `StatValuePb` with fresh tags so `pg_get_expr(partbound)` round-trips losslessly for every supported type!

### 3.3 C++ Catalog Types (`src/catalog/catalog_types.hpp`)
- Add `bool is_inherited = false;` to `CheckConstraintDef` and `ForeignKeyConstraintDef` (include in `operator==`).
- Add `uint32_t parent_index_id = 0;` to `IndexCatalogEntry` (include in `operator==`).
- Add `std::vector<uint32_t> order_by_col_ids;`, `std::vector<bool> order_by_desc;`, `bool hot_replica = false;` to `ColumnarReplicaSpec`.
- Define C++ value structs `PartitionBoundDatum`, `PartitionSpec`, `PartitionBoundSpec`, `PartitionIntervalValue`, `PartitionLifecyclePolicy` with `operator==`.
- Add fields to `TableCatalogEntry`:
  ```cpp
  bool is_partitioned = false;
  uint32_t parent_table_id = 0;
  std::optional<PartitionSpec> partition_spec = std::nullopt;
  std::optional<PartitionBoundSpec> partition_bound = std::nullopt;
  std::optional<PartitionLifecyclePolicy> partition_policy = std::nullopt;
  ColumnarStorageMode columnar_mode = ColumnarStorageMode::NONE;
  PartitionStorageTier storage_tier = PartitionStorageTier::HOT;
  uint64_t pax_ledger_artifact_id = 0;
  bool auto_created_partition = false;
  ```
- Helper predicates on `TableCatalogEntry`:
  - `IsPartitionedParent() const noexcept { return is_partitioned; }`
  - `IsPartitionChild() const noexcept { return parent_table_id != 0; }`
  - `HasReadyColumnarReplica() const noexcept`: MUST return `false` when `is_partitioned == true` (logical parents never have a physical replica!).
  - `EffectiveColumnarMode() const noexcept`: returns `columnar_mode` (normalizing legacy `columnar_replica.has_value()` to `REPLICA` if needed).

### 3.4 4-Epoch State (`TableEpochState` & `TableEpochMutation`)
Upgrade `TableEpochPair` (`src/catalog/catalog_store.hpp:150`) to `TableEpochState` (keep `using TableEpochPair = TableEpochState;` or update all 10 call sites cleanly in Stage 1A):
```cpp
struct TableEpochState {
  uint64_t schema_epoch = 1;       // Schema/index/FK/TRUNCATE/TIERED swap -> CheckTableWriteCompatible + PlanCache
  uint64_t replica_epoch = 1;      // Online reloptions (columnar_replica/policy) -> PlanCache only
  uint64_t topology_epoch = 1;     // Parent partition list add/drop/attach/detach -> PlanCache only
  uint64_t storage_gen_epoch = 1;  // APPEND_ONLY background S_stage swap (Stage 2C) -> PlanCache only

  bool operator==(const TableEpochState&) const = default;
};
```
In `src/txn/txn_ddl_journal.hpp`:
```cpp
struct TableEpochMutation {
  uint32_t table_id = 0;
  bool schema_mutated = false;
  bool replica_mutated = false;
  bool topology_mutated = false;
  bool storage_gen_mutated = false;
};
```
In `src/server/plan_cache_manager.{hpp,cpp}`:
- Extend `TableEpochDep` with `topology_epoch` and `storage_gen_epoch`.
- `ValidatePlanDependencies` checks all 4 epochs; `CatalogStore::CheckTableWriteCompatible` continues comparing **ONLY `schema_epoch`**.
- **Defense-in-Depth Guard (`TableDiffersOnlyInOnlineReloptions` in `catalog_ddl_commit.cpp`)**:
  - Add companion guard `TableDiffersOnlyInTopologyOrReloptions(old_tbl, new_tbl)` verifying that every non-epoch structural field on the parent is unchanged when `schema_mutated == false && topology_mutated == true`. (Note: because `partitions_by_parent_id` is a *derived* index in `CatalogSnapshot` rather than a field persisted inside parent's `TableCatalogEntryPb`, adding/dropping/attaching/detaching a child does NOT even need to rewrite the parent's `cf_meta` bytes! Calling `txn->ddl_journal().RecordTableEpochMutation(parent_id, false, false, /*topology_mutated=*/true, false)` bumps parent's `topology_epoch` directly in `ValidateStageAndCommitDdl` with ZERO parent `cf_meta` write-write conflict between concurrent transactions adding different partitions — wait: `SHARE_UPDATE_EXCLUSIVE` MDL serializes them cleanly anyway, and skipping redundant parent `cf_meta` writes keeps commit batches ultra-lean!).

### 3.5 Deterministic `PartitionDirectory` (`src/catalog/partition_directory.{hpp,cpp}`)
Built deterministically inside `CatalogSnapshot::RebuildDerivedIndexes()` for every `TableCatalogEntry` with `is_partitioned == true`:

1. **Supported Partition Key Types**:
   - **`RANGE`**: Any orderable scalar type with exact MemComparable `KeyCodec::EncodeValueAsc` ordering: `BOOL`, `INT2`, `INT4`, `INT8`, `FLOAT4`, `FLOAT8`, `NUMERIC`, `TEXT`, `VARCHAR`, `BYTEA`, `UUID`, `DATE`, `TIME`, `TIMESTAMP`, `TIMESTAMPTZ`. (Reject `JSONB`, `VECTOR`, `GEOMETRY`, `ARRAY`, `STRUCT` with `42804`/`22023`.)
   - **`LIST`**: Single column (`key_col_ids.size() == 1`) of any equality-comparable scalar type above.
   - **`HASH`**: 1..N columns of any equality/hash-comparable scalar type above.
   - **Canonical Float Normalization**: `-0.0` canonicalizes to `+0.0` and `NaN` is rejected in `RANGE`/`LIST` bounds (`22023`), matching `KeyCodec::EncodeValueAsc`.
2. **Composite `RANGE` Comparison & Overlap Semantics**:
   - Each endpoint is a tuple `E = (e_0, ..., e_{K-1})` where each `e_i` is `MINVALUE` (`<` any value), `VALUE(encoded_asc_key)`, or `MAXVALUE` (`>` any value).
   - Tuple comparison is standard lexicographical PostgreSQL `RANGE` bound order (matching `KeyCodec::EncodeValueAsc` unsigned byte comparison on `VALUE` elements):
     - A valid bound MUST satisfy `lower < upper` strictly (empty or inverted range `[a, a)` or `[b, a)` rejected with `42P17`).
     - Two sibling bounds `[L1, U1)` and `[L2, U2)` overlap iff `L1 < U2 && L2 < U1`.
     - A row key tuple `K = (k_0, ..., k_{K-1})` matches `[L, U)` iff no `k_i` is `NULL` AND `L <= K < U`. (If any `k_i` is `NULL`, it matches NO `RANGE` partition and falls through to `DEFAULT` if present.)
   - `RangeEntry`s are sorted ascending by `lower`; `RouteRange(encoded_keys)` performs `std::upper_bound` in $O(\log P)$ and checks `K < entry.upper`.
3. **`LIST` Semantics**:
   - `list_values` stores distinct non-NULL `PartitionBoundDatum`s sorted ascending by `encoded_asc_key`; `list_has_null` tracks `NULL` explicitly.
   - Overlap check verifies no sibling owns the same `encoded_asc_key` or `list_has_null` (`42P17`).
   - `RouteList(is_null, encoded_key)` resolves in $O(1)$ via `null_partition_id` or `ankerl::unordered_dense::map<std::string, uint32_t>` (fallback `default_partition_id`).
4. **`HASH` Semantics**:
   - Validates `modulus > 0` and `0 <= remainder < modulus` (`42P17`).
   - **Exact PG Overlap Check**: Two sibling hash partitions `(m1, r1)` and `(m2, r2)` overlap iff `r1 % std::gcd(m1, m2) == r2 % std::gcd(m1, m2)` (`42P17`).
   - **Deterministic Hash Formula**:
     ```cpp
     // Platform- and version-stable 64-bit hash over canonical MemComparable
     // encoded partition key columns (NULL encoded as single 0x01 byte via
     // KeyCodec::EncodeValueAsc, non-NULL as 0x00 + payload).
     uint64_t PartitionHashKey(std::span<const std::string_view> encoded_asc_keys) noexcept;
     // Uses XXH3_64bits_withSeed over length-prefixed encoded_asc_keys with
     // seed = 0x5253514C50415254ULL ("RSQLPART").
     // Child match: (hash % entry.modulus) == entry.remainder.
     ```
   - `HASH` partitioning forbids a `DEFAULT` partition (`42P17`, matching PostgreSQL).
5. **`DEFAULT` Partition Semantics**:
   - At most ONE `DEFAULT` partition per `RANGE` or `LIST` parent (`42P17` on duplicate).
   - **Adding/Attaching a Non-Default Partition When a `DEFAULT` Partition Already Exists**:
     - Matching PostgreSQL, when a `DEFAULT` partition exists and a new sibling partition with bound `B` is created or attached, Stage 1A runs a verification scan over the existing `DEFAULT` partition to ensure **zero rows in `DEFAULT` match the new bound `B`** (if any row matches, fail with `23514 CHECK_VIOLATION`: `"updated partition constraint for default partition ... would be violated by some row"`). This guarantees disjoint partition invariants are never violated!

---

## 4. Detailed Subsystem Design

### 4.1 Parser (`src/parser/ast.hpp`, `src/parser/parse_ddl.cpp`, NEW `src/parser/parse_ddl_partition.cpp`)

1. **New AST Structs (`src/parser/ast.hpp`)**:
   - `struct PartitionSpecAst { PartitionStrategy strategy; std::vector<std::string> key_columns; };`
   - `struct PartitionBoundDatumAst { PartitionBoundKind kind; std::unique_ptr<Expr> value_expr; };` (for `VALUE`, holds literal/unary-minus/cast constant expression evaluated at bind time).
   - `struct PartitionBoundAst { bool is_default = false; std::vector<PartitionBoundDatumAst> range_lower; std::vector<PartitionBoundDatumAst> range_upper; std::vector<PartitionBoundDatumAst> list_values; int64_t hash_modulus = 0; int64_t hash_remainder = 0; };`
   - Extend `CreateTableStmt`:
     - `std::string access_method;` (lowercased from `stmt.access_method`, e.g., `""`, `"heap"`, `"pax"`).
     - `std::optional<PartitionSpecAst> partition_spec;`
     - `std::optional<TableRef> partition_of_parent;` (populated when `stmt.partbound != nullptr` from `stmt.inh_relations[0]`).
     - `std::optional<PartitionBoundAst> partition_bound;`
   - Extend `AlterTableActionKind`:
     - Add `ATTACH_PARTITION` and `DETACH_PARTITION`.
   - Extend `AlterTableAction`:
     - `TableRef partition_target;`
     - `std::optional<PartitionBoundAst> partition_bound;`
2. **Parser Rules (`src/parser/parse_ddl_partition.cpp`)**:
   - `ParseCreateStmt` (`parse_ddl.cpp`):
     - If `stmt.partbound != nullptr`: require `n_inh_relations == 1`, extract `partition_of_parent` and parse `stmt.partbound` via `ParsePartitionBoundSpec(...)`.
     - Else if `n_inh_relations > 0`: continue rejecting with `Unsupported("table inheritance (INHERITS)")`.
     - If `stmt.partspec != nullptr`: parse via `ParsePartitionSpec(...)` (reject expression `partParams`, opclass, collation with clear `Unsupported`). If BOTH `partbound != nullptr` and `partspec != nullptr`, reject with `Unsupported("multi-level subpartitioning")` (`0A000`).
     - If `!PbStr(stmt.access_method).empty()`: store lowercased `access_method` (validate in Binder).
   - `ParseAlterTableStmt`: handle `PG_QUERY__ALTER_TABLE_TYPE__AT_ATTACH_PARTITION` and `PG_QUERY__ALTER_TABLE_TYPE__AT_DETACH_PARTITION` (reject `CONCURRENTLY` / `FINALIZE` with `Unsupported`).
   - `ParseTableStorageOptions`: already parses arbitrary `key = value` `DefElem`s cleanly into `TableStorageOptions`! Zero parser change needed for new `WITH (...)` keys.

### 4.2 Binder (`src/binder/bound_stmt.hpp`, `src/binder/bind_ddl.cpp`, `bind_ddl_alter.cpp`, `bind_ddl_index.cpp`, NEW `src/binder/bind_ddl_partition.cpp`)

1. **Storage Options & Stage 1A Activation Gates**:
   - Extend `BoundTableStorageOptions` with parsed fields for `columnar_mode`, `columnar_order_by`, `columnar_tier_after`, `columnar_hot_replica`, `columnar_tier`, `partition_interval`, `retention`.
   - Enforce all validation rules from Parent Architecture Section 3.3 (`22023` on conflicts/invalid values, `42704` on unknown `USING` AM).
   - **Explicit Stage 1A Runtime Gates (`SQLSTATE 0A000`)**:
     - `columnar_mode = 'none' | 'replica'` (and legacy `columnar_replica = on/off`): **ENABLED** in Stage 1A.
     - `partition_interval` / `retention`: return `0A000` (`"automatic partition_interval / retention requires Stage 1C"`).
     - `columnar_order_by`: return `0A000` (`"columnar_order_by clustering requires Stage 2A"`).
     - `columnar_mode = 'tiered'` / `columnar_tier_after` / `columnar_hot_replica` / `columnar_tier`: return `0A000` (`"tiered columnar storage requires Stage 2B"`).
     - `USING pax` / `columnar_mode = 'append_only'`: return `0A000` (`"append_only (USING pax) storage requires Stage 2C"`).
2. **`BindCreateTable` (`bind_ddl.cpp` + `bind_ddl_partition.cpp`)**:
   - **Partitioned Parent (`stmt.partition_spec.has_value()`)**:
     - Resolve `key_columns` to `col_id`s, verify supported types for strategy (`LIST` requires 1 key col).
     - Verify every `PRIMARY KEY` and `UNIQUE` constraint contains ALL `key_columns` (`0A000`: `"unique/primary key constraint on partitioned table must include all partitioning columns"`).
     - Disallow `GENERATED ...` / `DEFAULT` quirks? No — all normal column defaults, `IDENTITY`, `CHECK`, `NOT NULL`, and outgoing `FOREIGN KEY`s are allowed on partitioned parents and inherited cleanly.
   - **Child Partition (`stmt.partition_of_parent.has_value()`)**:
     - Look up `parent` in `CatalogView`; require `parent->is_partitioned == true` (`42809`) and `child.schema_name == parent->schema_name` (`0A000` for cross-schema partitions in Stage 1A).
     - Inherit `parent->columns` (preserving exact `col_id`s, ordinal positions, types, `NOT NULL`, `DEFAULT`, `GENERATED STORED`), `parent->pk_col_indices`, `parent->has_hidden_rowid`, `parent->check_constraints` (marked `is_inherited = true`), `parent->foreign_keys` (marked `is_inherited = true`), and `parent->columnar_mode` / `columnar_replica` defaults (permitting child override within `{NONE, REPLICA}` family).
     - **`IDENTITY` / `SERIAL` Ownership Rule (PostgreSQL-Exact)**: `GENERATED ... AS IDENTITY` sequences belong strictly to `parent.table_id`; child partitions do **NOT** inherit `identity_kind` / `identity_seq_id` (matching PG `attidentity = ''` on partitions, so `DETACH PARTITION` + `DROP TABLE parent` can NEVER leave a dangling `identity_seq_id` on a detached child!). `SERIAL` `DEFAULT nextval(...)` expressions are inherited as ordinary column defaults (and on `DROP TABLE parent RESTRICT`, existing sequence-dependency checks reject if a detached table still references a sequence owned by `parent`, unless `CASCADE`).
     - Allow optional child-specific extra `CHECK` (`is_inherited = false`) / `NOT NULL` / `DEFAULT` refinements matching PG `CREATE TABLE child PARTITION OF parent (col WITH OPTIONS NOT NULL, CHECK (...))`, while rejecting attempts to add brand-new columns not present on `parent` (`42701`/`42P16`).
     - Const-evaluate bound expressions (`const_eval.hpp` / binder constant folding + implicit cast to each partition key column's `LogicalType`), encode `encoded_asc_key` via `KeyCodec::EncodeValueAsc`, validate against `PartitionDirectory` (bound ordering, modulus/remainder, non-overlap).
3. **`BindAlterTable` (`bind_ddl_alter.cpp` + `bind_ddl_partition.cpp`)**:
   - **`ATTACH PARTITION`**:
     - Validate `parent->is_partitioned`, `child` is standalone (`!is_partitioned && parent_table_id == 0`), `child->schema_name == parent->schema_name` (`0A000`), bound matches strategy & does not overlap siblings, and homogeneous mode family (`NONE`/`REPLICA`; attaching a `NONE` child to a `REPLICA` parent keeps the child `NONE` with zero surprise replica backfill).
     - **Strict Ordinal & PK Parity Contract**: Child's active columns MUST match `parent->columns` in **exact ordinal order, column name, and `LogicalType`** (shifted physical `col_id`s from prior `DROP`/`ADD COLUMN` ARE allowed and handled cleanly by `RowVersionLayout`, guaranteeing Stage 1B zero-copy `DataChunk` parity across parent and children without per-child column reshuffling!). Child's `PRIMARY KEY` columns and `has_hidden_rowid` state MUST match `parent` exactly (reject mismatch with `42809`/`22023`). Child MUST NOT carry `GENERATED ... AS IDENTITY` on any column (`42809`, matching PG). Child `NOT NULL` must be at least as strict as parent `NOT NULL`.
   - **`DETACH PARTITION`**: Validate `child->parent_table_id == parent->table_id`.
   - **Parent Constraint DDL Gate**: On a partitioned parent, `ADD UNIQUE` and `DROP CONSTRAINT <unique>` ARE supported (cascading via `parent_index_id`, requiring all partition key columns on `ADD UNIQUE`), while `ADD PRIMARY KEY` and `DROP CONSTRAINT <pk>` are rejected with `0A000` in Stage 1A.
   - **Child Partition Structural Guard**: If target is a child partition (`table->IsPartitionChild()`), reject `ADD_COLUMN`, `DROP_COLUMN`, `RENAME_COLUMN`, `ALTER_COLUMN_TYPE`, `ADD_PRIMARY_KEY`, `DROP_NOT_NULL` (when parent column is `NOT NULL`), and `DROP_CONSTRAINT` on any constraint where `is_inherited == true` (or `PK`) with `42809` / `0A000` (`"cannot alter inherited schema/constraint of partition ... directly; alter parent table instead"`). Permit `RENAME_TABLE`, `SET_RELOPTIONS`, `RESET_RELOPTIONS`, and child-local `CHECK`/`SET_NOT_NULL`/`INDEX`/`DROP CONSTRAINT` (where `is_inherited == false`).
4. **`BindCreateIndex` / `BindDropIndex` (`bind_ddl_index.cpp`)**:
   - On a partitioned parent (`table->IsPartitionedParent()`):
     - If `is_unique`: verify index key columns contain ALL partition key columns (`0A000`, matching PG).
     - Allow all existing access methods (`BTREE`, `GIN`, `HNSW`, `BM25`, `TRIGRAM`, `GRAPH`, `GIST`/`SPATIAL`) on `NONE`/`REPLICA` partitioned parents!
     - Matching `ExecuteOnlineSidecarCreateIndex` (`src/ddl/ddl_executor.cpp:128`), `CREATE INDEX ON parent USING <sidecar>` uniformly rejects explicit `BEGIN ... COMMIT` transaction blocks (`25001`), even when `parent` currently has 0 children.
   - On `DROP INDEX`: if target index has `parent_index_id != 0`, reject immediately with `2BP01` (`"cannot drop index ... because index ... requires it"`).
5. **Stage 1A Parent Query/DML Gate (`bind_select.cpp`, `bind_dml.cpp`, `copy_executor.cpp`)**:
   - Any `SELECT`, `INSERT`, `UPDATE`, `DELETE`, `COPY`, or `ANALYZE` targeting a table with `table->IsPartitionedParent()` returns `Status::Error(SqlState::FEATURE_NOT_SUPPORTED, "querying or modifying partitioned parent table directly is not yet implemented (Stage 1B)")`.
   - Child partitions (`table->IsPartitionChild()`) remain fully queryable and writable directly!

### 4.3 Transactional DDL Execution (`src/ddl/ddl_partition_executor.cpp`, `src/catalog/catalog_ddl_*.cpp`)

All multi-table DDL (`CREATE PARTITION`, `ATTACH`, `DETACH`, `CREATE/DROP INDEX ON parent`, `DROP/TRUNCATE/ALTER TABLE parent`) executes inside ONE `Transaction` (so any mid-way error rolls back every `cf_meta` mutation, index backfill, and `TxnDdlJournal` entry atomically!):

1. **`CREATE TABLE parent PARTITION BY ...`**:
   - Calls `Catalog::CreateTableInTxn` with `is_partitioned = true`, `storage_id = 0`.
   - **Critical Invariant**: `CatalogStore::CreateTableInTxn` MUST NOT allocate a `ColumnarReplicaSpec::replica_id` or emit a `SidecarDdlOp` for a partitioned parent (`is_partitioned == true`), even when `columnar_mode == REPLICA`! The parent's `columnar_replica` carries template parameters (`compression`, `row_group_target_rows`, `order_by_*`, `replica_id = 0`) inherited by each child partition (which allocates its own `replica_id`!).
2. **`CREATE TABLE child PARTITION OF parent ...`**:
   - Re-verify bound non-overlap against the latest RYOW `PartitionDirectory` inside `CatalogStore` (catching same-transaction sibling creations!).
   - If `parent` already has a `DEFAULT` partition and the new child is non-default: run a single-pass scan over the `DEFAULT` partition verifying zero rows match the new child's `partition_bound` (`23514` on match).
   - Call `CreateTableInTxn` for `child` (allocating `child.table_id`, `child.storage_id`, and child `replica_id` if `child.columnar_mode == REPLICA`).
   - For each parent index `p_idx` in `parent->indexes`: invoke `CreateIndexInTxn` on `child` with `parent_index_id = p_idx.index_id` (empty child -> O(1) index creation, zero backfill needed; allocates child sidecar artifact IDs cleanly).
   - Call `txn->ddl_journal().RecordTableEpochMutation(parent->table_id, /*schema=*/false, /*replica=*/false, /*topology=*/true, /*storage_gen=*/false)`.
3. **`ALTER TABLE parent ATTACH PARTITION child ...`**:
   - Verify non-overlap against RYOW `PartitionDirectory`.
   - If `parent` has a `DEFAULT` partition and the attached bound is non-default: scan `DEFAULT` partition to verify zero rows match the attached bound (`23514`).
   - Run a single-pass verification scan over `child` (`RowStoreScanSession`) checking:
     - Every live row satisfies the new `partition_bound` (`23514`).
     - Every live row satisfies any parent `CHECK` constraints not already present on `child` (`23514`).
     - Every live row satisfies any parent outgoing `FOREIGN KEY` constraints not already matched by an equivalent committed FK on `child` (`23503 FOREIGN_KEY_VIOLATION`, via existing `FkEnforcer` probe against referenced `ref_tbl` locked in MDL!).
   - Link or backfill every parent index `p_idx` on `child`:
     - Match rule: existing unlinked child index (`parent_index_id == 0`) with identical `access_method`, `is_unique`, key column names/directions/expressions, `am_spec`, and `predicate_sql` -> set `c_idx.parent_index_id = p_idx.index_id`.
     - Otherwise -> create and backfill the child index using `DdlExecutor`'s existing `CreateIndex` backfill path. **Transaction-block rule for sidecar backfill**: if an unlinked parent index is a sidecar AM (`HNSW`/`BM25`/`TRIGRAM`/`GRAPH`/`GIST`) requiring backfill on `child` and `ATTACH` is inside an explicit `BEGIN ... COMMIT` block, reject cleanly with `25001` (`ACTIVE_SQL_TRANSACTION`, matching `ExecuteOnlineSidecarCreateIndex`); in autocommit mode, run `PrebuiltSidecarBackfill` (extending `DdlResult::prebuilt_sidecar_backfills` to a `std::vector` to support multiple sidecar artifacts in one statement!).
   - Stage updated `child` (`parent_table_id = parent->table_id`, `partition_bound = bound`, inherited parent `CHECK`s and outgoing `FOREIGN KEY`s marked `is_inherited = true`) via `StageTableMutationInTxn`, and record `topology_mutated = true` on `parent`!
4. **`ALTER TABLE parent DETACH PARTITION child`**:
   - Stage updated `child` (`parent_table_id = 0`, `partition_bound = std::nullopt`, clear `parent_index_id = 0` on all `child->indexes`, clear `is_inherited = false` on all `child->check_constraints` and `child->foreign_keys` so they become independent standalone constraints) via `StageTableMutationInTxn`, and record `topology_mutated = true` on `parent`.
5. **Cascading `CREATE INDEX ON parent` / `DROP INDEX` / `DROP TABLE` / `TRUNCATE` / `ALTER TABLE`**:
   - **`CREATE INDEX idx ON parent`**:
     - Stage logical `IndexCatalogEntry` on `parent` (`index_id` allocated, `sidecar_artifact_id = 0`, zero `cf_index`/sidecar writes on parent!).
     - For each existing child partition of `parent`: generate unique child index name (`<child_name>_<parent_idx_name>`, suffixing `_1`, `_2` on collision), set `parent_index_id = parent_idx.index_id`, and execute existing `CreateIndex` (inline backfill for B-Tree/GIN; multi-artifact `std::vector<PrebuiltSidecarBackfill>` for sidecar AMs in autocommit mode).
   - **`DROP INDEX idx`**:
     - If `idx` is on a partitioned parent: drop all linked child indexes (`parent_index_id == idx.index_id`) via `DropIndexInTxn` (reusing existing `DeferredDropQueue` + `SidecarDdlOp::DROP_INDEX`), then remove logical `idx` from parent.
   - **`DROP TABLE parent`**:
     - Drop every child partition via `DropTableInTxn` (reusing deferred drops & sidecar detachments), then delete parent `cf_meta` entry.
   - **`DROP TABLE child` (direct drop of a partition)**:
     - Drops `child` via `DropTableInTxn` AND records `topology_mutated = true` on `child->parent_table_id`!
   - **`TRUNCATE TABLE parent`**:
     - Calls `TruncateTableInTxn` on every child partition atomically (if parent has 0 children, succeeds as a no-op).
   - **`ALTER TABLE parent` (`AlterTableExecutor`)**:
     - `RENAME TABLE`: mutates parent only.
     - `SET/RESET RELOPTIONS` (`columnar_replica`, `columnar_compression`, `columnar_row_group_rows`, `toast_*`): updates parent's template options AND propagates to existing children (for `columnar_replica = on`, runs existing prebuild backfill per child partition via multi-artifact prebuild vector; `ALTER TABLE parent SET (columnar_replica = on)` inside `BEGIN ... COMMIT` remains forbidden with `25001` matching standalone tables).
     - Schema-altering actions (`ADD/DROP/RENAME COLUMN`, `SET/DROP DEFAULT`, `SET/DROP NOT NULL`, `ADD/DROP CHECK`, `ADD/DROP UNIQUE`, `ALTER COLUMN TYPE`, `ADD/DROP FOREIGN KEY`): apply to parent and every child partition (matching columns on each child by column name so `ATTACH`ed children with shifted `col_id`s evolve cleanly; marking propagated `CHECK`/`FK` `is_inherited = true` on children, and cascading `DROP CONSTRAINT` on inherited constraints cleanly!). `ADD/DROP PRIMARY KEY` on a partitioned parent rejects with `0A000` in Stage 1A.

### 4.4 Canonical Pre-Bind Closure MDL (`src/server/mdl_extractor.cpp`, `src/server/metadata_lock_planner.cpp`)

All MDL acquisition continues running **strictly before `TxnManager::Begin()` / `Binder::Bind()`** inside `MetadataLockPlanner::AcquireClosureMdl`, sorted strictly by `(MdlObjectDomain, schema, name)` with `MergeLockMode`:

| SQL Statement | Parent Table MDL | Target Child MDL | Sibling Children / FK Ref MDL | Index MDL (`MdlObjectDomain::INDEX`) |
|---|---|---|---|---|
| `CREATE TABLE child PARTITION OF parent` | `SHARE_UPDATE_EXCLUSIVE` | `ACCESS_EXCLUSIVE` | `ACCESS_SHARE` on `DEFAULT` child (if exists); `SHARE_ROW_EXCLUSIVE` on parent's outgoing FK `ref_tbl`s | Parent + cloned child index names (`ACCESS_EXCLUSIVE`) |
| `ALTER TABLE parent ATTACH PARTITION child` | `SHARE_UPDATE_EXCLUSIVE` | `ACCESS_EXCLUSIVE` | `ACCESS_SHARE` on `DEFAULT` child (if exists); `SHARE_ROW_EXCLUSIVE` on parent's outgoing FK `ref_tbl`s (for FK validation + linkage) | Parent + matched/created child index names (`ACCESS_EXCLUSIVE`) |
| `ALTER TABLE parent DETACH PARTITION child` | `SHARE_UPDATE_EXCLUSIVE` | `ACCESS_EXCLUSIVE` | *(none)* | *(none)* |
| `DROP TABLE child` (direct partition drop) | `SHARE_UPDATE_EXCLUSIVE` | `ACCESS_EXCLUSIVE` | *(none)* | Child's indexes (`ACCESS_EXCLUSIVE`) |
| `DROP TABLE parent` / `TRUNCATE TABLE parent` | `ACCESS_EXCLUSIVE` | `ACCESS_EXCLUSIVE` (all children) | *(all children)* | All parent + child indexes (`ACCESS_EXCLUSIVE`) |
| `ALTER TABLE parent` (schema DDL) | `ACCESS_EXCLUSIVE` | `ACCESS_EXCLUSIVE` (all children) | *(all children; plus FK `ref_tbl`s per existing FK MDL)* | Affected indexes (`ACCESS_EXCLUSIVE`) |
| `ALTER TABLE parent SET (columnar_replica = ...)` | `SHARE_UPDATE_EXCLUSIVE` | `SHARE_UPDATE_EXCLUSIVE` (all children) | *(all children)* | *(none)* |
| `CREATE INDEX ON parent` | `SHARE_ROW_EXCLUSIVE` (B-Tree/GIN, matching `mdl_extractor.cpp:467`) or `SHARE_UPDATE_EXCLUSIVE` (online sidecar) | Same on all children | *(all children)* | Parent + child index names (`ACCESS_EXCLUSIVE`) |
| `DROP INDEX parent_idx` | `ACCESS_EXCLUSIVE` | `ACCESS_EXCLUSIVE` (all children) | *(all children)* | Parent + all linked child index names (`ACCESS_EXCLUSIVE`) |
| `SELECT` on `parent` / `child` | `ACCESS_SHARE` | `ACCESS_SHARE` (all children for parent; target child for direct child) | *(all children for parent)* | *(none)* |
| `INSERT`/`UPDATE`/`DELETE` on `parent` / `child` | `ROW_EXCLUSIVE` (on parent: `ACCESS_SHARE` when writing child directly, `ROW_EXCLUSIVE` when writing parent) | `ROW_EXCLUSIVE` | *(all children for parent)* | *(none)* |

> **Why Zero Deadlocks Are Guaranteed**:
> 1. `SHARE_UPDATE_EXCLUSIVE` conflicts with `SHARE_UPDATE_EXCLUSIVE`, `SHARE_LOCK`, `SHARE_ROW_EXCLUSIVE`, and `ACCESS_EXCLUSIVE` (`src/txn/lock_mode.hpp:40`), so concurrent `CREATE PARTITION`, `ATTACH`, `DETACH`, and `DROP TABLE child` on the same parent are strictly serialized while allowing concurrent `SELECT` (`ACCESS_SHARE`) and `INSERT`/`UPDATE`/`DELETE` (`ROW_EXCLUSIVE`) on untouched sibling partitions!
> 2. Every target in the expanded closure is deduplicated, lattice-joined via `MergeLockMode`, and sorted strictly by `(MdlObjectDomain, schema, name)` before acquisition, preserving RockSQL's global lock order with views, joins, FKs, and sequences.

### 4.5 Direct Child-Partition Bound Enforcement (`src/execution/operators/insert.cpp`, `update.cpp`, `src/server/copy/copy_executor.cpp`)
- Whenever `table->IsPartitionChild()` (`parent_table_id != 0`), `InsertOperator`, `UpdateOperator`, and `CopyExecutor` check every incoming/modified row against `PartitionDirectory::RowMatchesPartitionBound(*parent_spec, *child->partition_bound, encoded_key_cols)`:
  - Wait: to avoid looking up `parent` on every row in execution, `TableCatalogEntry` on the child (or `PartitionBoundSpec` itself!) caches `PartitionStrategy strategy` + `std::vector<uint32_t> key_col_indices` (positional indices into `child->columns`, refreshed in `CatalogSnapshot::RebuildDerivedIndexes()`) so `RowMatchesSelfPartitionBound(row)` is a self-contained O(1) check directly on `child` with zero parent catalog lookup during row execution!
  - On mismatch: return `Status::Error(SqlState::CHECK_VIOLATION, "new row for relation ... violates partition constraint")`.

### 4.6 Virtual `pg_catalog` Tables (`src/catalog/pg_catalog/`)
1. **`pg_class` (`pg_live_catalog_tables.cpp`)**:
   - `relkind`: `'p'` when `tbl.IsPartitionedParent()`, `'r'` for regular tables and child partitions; `'I'` for indexes on a partitioned parent, `'i'` for concrete indexes.
   - `relispartition`: `true` when `tbl.IsPartitionChild()` (and for child indexes with `idx.parent_index_id != 0`).
   - `relam`: `0` for logical partitioned parent (matching PostgreSQL!), `kPgHeapTableAmOid` (`2`) for `NONE`/`REPLICA`/`TIERED`, `kPgPaxTableAmOid` (`3301`) for `APPEND_ONLY`.
2. **`pg_inherits` (move from `empty_views.cpp` -> `pg_live_catalog_tables.cpp`)**:
   - Emits `(inhrelid, inhparent, inhseqno = 1, inhdetachpending = false)` for every child partition (`tbl.IsPartitionChild()`) and every linked child index (`idx.parent_index_id != 0`).
3. **`pg_partitioned_table` (new live table in `pg_live_catalog_tables.cpp`)**:
   - Columns: `partrelid` (`INT8`), `partstrat` (`TEXT`: `'r'`/`'l'`/`'h'`), `partnatts` (`INT4`), `partdefid` (`INT8`, `PgTableOid(default_partition_id)` or `0`), `partattrs` (`TEXT`, space-separated 1-based column numbers matching PG `int2vector` text representation).
4. **`pg_am` (`static_tables.cpp`)**:
   - Add row `(oid = 3301, amname = 'pax', amhandler = 0, amtype = 't')` alongside `heap` (`oid = 2`).

---

## 5. Verification & Test Plan (Stage 1A Gates)

1. **Compile Firewall & Hygiene**:
   - `python3 scripts/check_layer_deps.py` passes with **0 errors, 0 SCCs, 0 new >2,500-LOC TU warnings**.
   - Rule 2g allowlist cleanly updated to include `catalog/catalog_codec_partition.cpp` (only inside `src/catalog/`).
   - Full build under `-Wall -Wextra -Wpedantic` (0 warnings) + `asan-ubsan` + `tsan` presets.
2. **Unit Tests**:
   - `tests/unit/partition_directory_test.cpp`: `RANGE` multi-column bounds (`MINVALUE`/`MAXVALUE`, overlap edge cases, $O(\log P)$ routing, `NULL` -> `DEFAULT`), `LIST` (`NULL` handling, overlap detection), `HASH` (`gcd` overlap theorem, deterministic `PartitionHashKey` golden vector stability), `DEFAULT` uniqueness.
   - `tests/unit/catalog_partition_test.cpp`: `catalog.proto` round-trip for ALL new tags (`23..31`, `IndexCatalogEntryPb::parent_index_id`, `ColumnarReplicaSpecPb` tags `6..8`), legacy table upgrade normalization (`columnar_replica` without `columnar_mode` -> `REPLICA`), `TableEpochState` (`topology_epoch` bumps without aborting concurrent `REPEATABLE READ` `CheckTableWriteCompatible`), `PlanCacheManager` invalidation on `topology_epoch`.
   - `tests/unit/mdl_partition_test.cpp`: canonical `(domain, schema, name)` ordering verification, `SHARE_UPDATE_EXCLUSIVE` serialization of concurrent `CREATE PARTITION`/`ATTACH`/`DETACH` without blocking `ROW_EXCLUSIVE` on sibling partitions.
3. **Integration & SQL Logic Tests**:
   - `CREATE TABLE ... PARTITION BY RANGE|LIST|HASH`, `CREATE TABLE ... PARTITION OF ... FOR VALUES ... | DEFAULT`, overlap & PK-containment error SQLSTATEs.
   - `ATTACH PARTITION` (including shifted `col_id`s after prior `DROP/ADD COLUMN`, bound violation `23514`, `DEFAULT` conflict `23514`, matching vs auto-backfilling parent indexes) and `DETACH PARTITION`.
   - Cascading `CREATE INDEX ON parent` (B-Tree, GIN, and sidecar AMs), cascading `DROP INDEX`, direct `DROP INDEX` on inherited child rejected (`2BP01`).
   - Cascading `DROP TABLE parent`, `TRUNCATE TABLE parent`, `ALTER TABLE parent` (O(1) `ADD/DROP COLUMN`, `ALTER COLUMN TYPE`, `RENAME`, `SET (columnar_replica = on)`), child structural `ALTER TABLE` rejection.
   - Direct `INSERT`/`UPDATE`/`COPY` into child partition bound enforcement (`23514`), parent direct query/DML Stage 1A gate (`0A000`), unimplemented Stage 1C/2A/2B/2C option gates (`0A000`).
   - `pg_catalog.pg_class`, `pg_inherits`, `pg_partitioned_table`, `pg_am` verification.
   - Real `SIGKILL` recovery test: create parent + partitions + cascading indexes + `ATTACH`/`DETACH`, crash & reopen -> exact catalog, `PartitionDirectory`, and `pg_inherits` restored cleanly.
   - TSan concurrency test: concurrent `CREATE PARTITION` / `ATTACH` / `DETACH` alongside `REPEATABLE READ` `INSERT`/`SELECT` on sibling partitions -> zero deadlocks, zero races, zero spurious `40001` aborts!

---

## 6. What Is Left to the Stage 1A Implementation Builder

The Stage 1A implementation plan (`writing-plans`) may decide these local details without re-consulting the spec:
- Exact internal helper decomposition inside `src/parser/parse_ddl_partition.cpp`, `src/binder/bind_ddl_partition.cpp`, and `src/ddl/ddl_partition_executor.cpp`.
- Exact auto-generated child index naming suffix collision loop (e.g., `<child>_<parent_idx>`, `<child>_<parent_idx>_1`, ...).
- Exact `pg_get_expr`-style text formatting for `PartitionBoundSpec` in diagnostic error messages.
- Whether `CheckTableWriteCompatible` tests reuse `tests/unit/catalog_test.cpp` or add a dedicated `tests/unit/catalog_partition_test.cpp`.
