# Declarative Partitioning & Automated Lifecycle

RockSQL supports PostgreSQL-compatible declarative table partitioning (`RANGE`, `LIST`, `HASH`, and `DEFAULT`) natively across the catalog (`src/catalog/partition_directory.{hpp,cpp}`, `src/catalog/partition_interval_math.{hpp,cpp}`), optimizer (`PrunePartitionsInPlan`), parallel execution engine (`PhysicalPartitionAppendNode`), cross-partition DML sinks (`PhysicalPartitionInsert`/`Update`/`Delete`), transactional DDL (`src/ddl/ddl_partition_executor.{hpp,cpp}`), and automated background lifecycle management (`src/server/partition_lifecycle_manager.{hpp,cpp}`, `src/server/online_storage_ops.{hpp,cpp}`).

Related documentation:
- [RocksDB Row Store](./row-store.md)
- [Transactional Catalog](./catalog.md)
- [Concurrency Control](./concurrency-control.md)
- [Transactional DDL Engine](./ddl.md)
- [MVCC Transaction Engine](./transactions.md)
- [Native PAX Columnar Storage](../indexes/columnar-pax.md)
- [Time-Series & Continuous Aggregates](../query/timeseries-cagg.md)

---

## 1. Catalog Model, Zero-Storage Parent Invariant & `PartitionDirectory`

Declarative partitioning metadata lives in the zero-cycle leaf header `src/catalog/catalog_partition_types.hpp`, persisted inside `cf_meta` (`TableCatalogEntryPb` tags `23..33`, serialized via `src/catalog/catalog_codec_partition.cpp`).

### 1.1 Zero-Storage Parent & Child Metadata

| Field (`TableCatalogEntry`) | Partitioned Parent (`is_partitioned = true`) | Concrete Child (`parent_table_id != 0`) |
|---|---|---|
| Physical `cf_data` / `cf_index` / `cf_blob` rows | **None** (logical container only) | Owns its own `storage_id` and physical key ranges |
| `partition_spec` | `{ strategy, key_col_ids[] }` | Unset (`std::nullopt`); derived `self_partition_strategy` & `self_partition_key_col_indices` cached on load |
| `partition_bound` | Unset | `{ is_default, range_lower[], range_upper[], list_values[], list_has_null, hash_modulus, hash_remainder }` |
| `partition_policy` | `{ partition_interval, retention, tier_after, auto_create_lookahead = 2 }` | Unset (governed by parent) |
| `columnar_mode` & `columnar_options` | Parent template (`NONE`, `REPLICA`, `TIERED`, `APPEND_ONLY`) | Inherited concrete mode & options (`order_by_col_ids` remapped by column name on `ATTACH`) |
| `columnar_replica` | **Always `std::nullopt`** (zero parent sidecar storage) | Populated with non-zero `replica_id` only for concrete `REPLICA` or `TIERED` `HOT` with `hot_replica = true` |
| `indexes[]` (`sidecar_artifact_id`) | Template index definitions: `sidecar_artifact_id == 0` strictly enforced by codec | Linked concrete indexes carry `parent_index_id != 0` and non-zero `sidecar_artifact_id` for sidecar AMs |
| `check_constraints[]` / `foreign_keys[]` | Master definitions | Inherited entries set `is_inherited = true` (blocks direct `ALTER TABLE child DROP CONSTRAINT`; cleared on `DETACH`) |
| `pg_class.relkind` | `'p'` (indexes: `'I'`) | `'r'` (indexes: `'i'`) |

> **Strict Codec Ownership Invariants**: `ValidateIndexSidecarArtifactId()` in `src/catalog/catalog_codec.cpp` enforces on both serialize and deserialize that: (1) inline indexes (`BTREE`, `GIN`) have `sidecar_artifact_id == 0`; (2) logical partitioned parent sidecar template indexes have `sidecar_artifact_id == 0`; and (3) concrete sidecar indexes (`HNSW`, `BM25`, `TRIGRAM`, `GRAPH`, `GIST`) have `sidecar_artifact_id != 0`.

### 1.2 Partition Strategies & `PartitionDirectory` Bound Algebra

`PartitionDirectory` (`src/catalog/partition_directory.{hpp,cpp}`) is an immutable, snapshot-derived routing and validation index rebuilt once per partitioned parent inside `CatalogSnapshot::RebuildDerivedIndexes()` (and incrementally on partition DDL via `ApplyIncrementalMetaDelta`).

Every `PartitionBoundDatum` stores canonical ascending MemComparable bytes produced by `KeyCodec::EncodeValueAsc` alongside the optional typed `Value` (and `LogicalType` in Protobuf) so comparison and routing are locale-independent and self-contained across restarts:

| Strategy | Key Eligibility | Encoding & Routing Complexity | Overlap Validation Rule | `DEFAULT` Allowed? |
|---|---|---|---|---|
| `RANGE` | Orderable scalar types (`IsPartitionKeyTypeEligible`) | `MINVALUE < VALUE(memcmp asc) < MAXVALUE`; sorted `range_entries_`, **`O(log P)`** binary search | Exact half-open multi-column `[L1, U1) ∩ [L2, U2)` emptiness check; enforces `lower < upper` | Yes (at most 1) |
| `LIST` | Single-column hashable scalar type | `ankerl::unordered_dense::map<std::string, uint32_t>` (`list_value_map_`), **`O(1)`** lookup + dedicated `null_list_partition_id_` | Pairwise distinct non-NULL values and at most one partition with `list_has_null = true` | Yes (at most 1) |
| `HASH` | One or more scalar columns | `XXH3_64bits_withSeed` over length-prefixed `KeyCodec::EncodeValueAsc` payloads (SQL `NULL` encoded as `0x01`) with fixed seed `kPartitionHashSeed = 0x5253514C50415254ULL` (`"RSQLPART"`), **`O(P)`** modulus scan | Exact PostgreSQL rule: two entries `(m1, r1)` and `(m2, r2)` overlap iff `r1 % gcd(m1, m2) == r2 % gcd(m1, m2)` | **No** (rejected with `42P17` / invalid object definition) |
| `DEFAULT` | N/A (`is_default = true`) | Fallback when no non-default sibling matches (`RowMatchesChild` verifies zero non-default sibling matches) | At most one `DEFAULT` partition per `RANGE`/`LIST` parent | — |

### 1.3 Unified Per-Table Epoch Model (`TableEpochState`)

`CatalogSnapshot::table_epochs` tracks per-table monotonic epochs (`TableEpochState`, aliased as `TableEpochPair` in `src/catalog/catalog_store.hpp`) so non-breaking partition and storage changes invalidate cached query plans without aborting concurrent `REPEATABLE READ` / `SERIALIZABLE` writers (`40001`):

| Epoch Field | Bumped On | Aborts Concurrent RR/SI Writers (`40001`)? | Hides Table Stats? | Invalidates `PlanCacheManager`? |
|---|---|---|---|---|
| `schema_epoch` | Column/index/constraint/rename/`TRUNCATE` DDL | **Yes** (`CheckTableWriteCompatible`) | **Yes** (`IsTableStatsVisibleForTxn`) | Yes |
| `replica_epoch` | Pure `columnar_mode` / `columnar_replica` / `toast_*` reloption change | No | No | Yes |
| `topology_epoch` | Child partition `CREATE`, `ATTACH`, `DETACH`, or TTL `DROP` on parent | No | No | Yes |
| `storage_gen_epoch` | `APPEND_ONLY` staging generation swap (`S_stage_old -> S_stage_new`) | No | No | Yes |
| `cagg_epoch` | Continuous Aggregate attachment/detachment on source table (Stage 3C) | No | No | Yes |

### 1.4 Live `pg_catalog` Introspection & PG16/PG18 Helpers

RockSQL registers live partition metadata inside `src/catalog/pg_catalog/pg_live_catalog_tables.cpp` and `src/catalog/pg_catalog/pg_formatters.cpp`:

- **`pg_catalog.pg_inherits`** *(live — no longer an empty compatibility view)*: Emits `(inhrelid, inhparent, inhseqno = 1, inhdetachpending = false)` for every concrete child partition table, every explicit child PK index (`PgPkIndexOid`), and every linked secondary child index (`idx.parent_index_id != 0`). Internal CAGG backing tables (`is_internal_backing = true`) are omitted.
- **`pg_catalog.pg_partitioned_table`** *(live)*: Emits `(partrelid, partstrat, partnatts, partdefid, partattrs)` where `partstrat` is `'r'`, `'l'`, or `'h'`, `partdefid` is `PgTableOid(default_partition_id)` (or `0`), and `partattrs` is a space-separated 1-based `int2vector` string.
- **`pg_get_partkeydef(oid)`**: Formats `RANGE (col1, col2)`, `LIST (col)`, or `HASH (col1, ...)`.
- **`pg_get_partition_constraintdef(oid)`**: Formats the partition's effective bound predicate (including `NOT (<sibling_preds>)` for `DEFAULT` partitions); returns `NULL` for non-partitions.
- **`pg_partition_ancestors(oid)`**:
  - **Table-Valued Function (TVF)** (`src/function/builtins/table.cpp`): Full `FROM pg_partition_ancestors(rel_oid)` multi-row set returning ancestor OIDs.
  - **Scalar `psql` compatibility bridge** (`src/function/builtins/pg_catalog.cpp`): Supports PostgreSQL 18 `psql \d` / `\d+`, which emits `SELECT pg_catalog.pg_partition_ancestors('oid') UNION ALL VALUES (...)` without a `FROM` clause.

---

## 2. Canonical MDL Closures, Delegated WFG & `adopted_partition_epoch`

Multi-table partition DDL and autonomous partition creation share a strict total lock ordering (`SCHEMA < TABLE < INDEX < SEQUENCE`, sorted by `(domain, schema, name)` and coalesced via `MergeLockMode`) centralized in `src/server/online_storage_ops.{hpp,cpp}` (`AcquireCanonicalMdlTargets`).

### 2.1 Shared Online Storage Primitives (`src/server/online_storage_ops.hpp`)

`TieredStorageManager`, `AppendOnlyStorageManager`, and `PartitionLifecycleManager` reuse one set of lock-safe primitives:
- `BuildPhase1MdlTargets(table)`: `SCHEMA(AS)` + `TABLE(table, SUE)` for out-of-lock `.pax` segment construction.
- `BuildPhase2MdlTargets(parent_or_null, table)`: `TABLE(table, AE)` + optional `TABLE(parent, SUE)` with covering `SCHEMA(AS)` locks for atomic catalog flip.
- `BuildAutoCreateMdlTargets(catalog, parent, child_name)` (in `partition_lifecycle_manager.cpp`): `SCHEMA(AS)` + `TABLE(parent, SUE)` + `TABLE(child_name, AE)` + `TABLE(fk_ref, SRE)` for every parent FK + parent index locks.
- `BuildOldStorageDropRanges(old_storage_id)`: Generates half-open deferred-drop ranges for both `[0x01[sid], upper(0x01[sid]))` (`cf_data`) and `[0x04[sid], upper(0x04[sid]))` (`cf_blob`).
- `ReencodeTailRowForTargetStorage(...)`: Zero-overhead passthrough when `!RowCodec::HasToastMeta(raw_val)`; otherwise re-encodes external `cf_blob` TOAST pointers under `target_storage_id` so retiring `0x04[old_storage_id]` never leaves dangling pointers in the new storage generation (`WriteIntent::INSERT` for tiered transitions; `WriteIntent::UPDATE_OR_DELETE` for append-only staging flushes).
- `AppendReplacedStorageGeneration(...)`: Prunes historical `storage_history` entries below `full_history_ts_low` and appends `old_storage_id` with `pending_commit_ts_stamp = true`.
- `BuildRegisterSegmentOp(...)` & `UnlinkBuiltSegments(...)`: Builds `PaxLedgerOpKind::REGISTER_SEGMENT` ops with `uses_ledger_commit_ts = true`, and unlinks orphaned Phase-1 `.pax` files cleanly on abort/retry before WAL submission.
- `ScopedLockOwnerRelease`, `ScopedTxnAbortGuard`, `Phase1HookSlot`, and `MaybeTriggerTestCrashPoint`: Exception-safe RAII cleanup and deterministic `fork() + execve()` `SIGKILL` fault injection hooks.

### 2.2 Delegated Wait-For Graph (`delegating_owner_id`) & Atomic Lock Handoff

When `INSERT`, `COPY FROM`, `ON CONFLICT DO UPDATE`, or cross-partition `UPDATE` hits a missing `RANGE` bucket on an auto-partitioned parent, `PartitionLifecycleManager::EnsureAutoPartitionForRow()` runs an **autonomous short DDL transaction** (`auto_txn`) on behalf of `caller_txn`:

```text
  caller_txn (holds RE on parent)
       │
       │  no child for row key -> EnsureAutoPartitionForRow()
       ▼
  auto_txn (acquires canonical MDL with delegating_owner_id = caller_txn->txn_id())
       │
       ├── LockManager WFG treats virtual edge: caller_txn -> auto_txn
       │     • Detects self-conflict (caller_txn blocks auto_txn) -> 55000 / 40P01
       │     • Detects cross-owner FIFO cycles (T2 -> caller -> auto -> T2) -> 40P01
       │
       ├── Stages child table + inherited constraints/FKs/indexes/columnar_mode
       │
       ├── LockManager::DowngradeAndCoGrant(): atomically downgrades AE(child_new) ->
       │   releases parent SUE -> grants RE(child_new) to caller_txn (zero lock gap!)
       │
       ├── Commits auto_txn autonomously (retries up to kMaxAutoPartitionRetries = 6)
       │
       └── caller_txn->RecordAdoptedAutoPartition(child_new)
             -> bumps caller_txn->adopted_partition_epoch_
```

### 2.3 `adopted_partition_epoch` RYOW Overlay

Long-running `REPEATABLE READ` and `SERIALIZABLE` transactions have a frozen `read_ts_` older than the autonomous transaction's `commit_ts`. Without a special overlay, `caller_txn` would fail to see the newly created child partition it just triggered:
- `Transaction::RecordAdoptedAutoPartition()` appends `child_new` to `caller_txn`'s adopted partition list and atomically increments `adopted_partition_epoch_` (`release`).
- `CatalogStore::GetOrBuildRyowSnapshot()` includes `adopted_partition_epoch` in its `ryow_cache_` validation key alongside `(meta_mutation_epoch, base_ddl_epoch)`, ensuring `caller_txn` overlays the newly committed child partition (and its parent `PartitionDirectory` entry) seamlessly while other concurrent `REPEATABLE READ` snapshots remain strictly isolated at their own `read_ts_`.

---

## 3. Pruning, `PhysicalPartitionAppendNode` & Cross-Partition DML

### 3.1 Optimizer Pruning (`PrunePartitionsInPlan`)

`PrunePartitionsInPlan` (`src/optimizer/rewrites/partition_pruning.hpp`, invoked during both logical rewrite and physical planning in `src/optimizer/optimizer.cpp`) evaluates table scan predicates against `PartitionDirectory`:
- **Static Pruning**: Eliminates disjoint `RANGE`, `LIST`, and `HASH` partitions at plan time (including `IS NULL` pruning into `LIST` `null_list_partition_id_` or `DEFAULT`, and `IN`-list pruning).
  - `K == 0` surviving children -> folds to an empty scan.
  - `K == 1` surviving child -> unwraps directly to that child's native scan (`SeqScan`, `IndexScan`, `ColumnarScan`, etc.) with **zero `PhysicalPartitionAppendNode` overhead**.
- **Init-Time Dynamic Pruning (`DynamicPruneClause`)**: Preserves parameterized `$1..$n` predicates on `PhysicalPartitionAppendNode` for generic cached plans, evaluating them once at execution start before instantiating child branches.

### 3.2 `PhysicalPartitionAppendNode` (`src/execution/operators/partition_append.{hpp,cpp}`)

For `K >= 2` surviving children, `PhysicalPartitionAppendNode` wraps heterogeneous per-child subplans (allowing a `HOT` child to use `IndexScan` or `SeqScan` while a `COLD` child uses `ColumnarScan` with ZoneMaps):
- **Init-Time `RuntimeFilter` Pruning**: Evaluates pushed HashJoin `RuntimeFilter` probes (`IsAlwaysFalse`, `exact_in_list`, `min_max_valid` for `RANGE`, `MayContainValue` for `LIST`) before opening any child branch. Dynamically pruned children never open and report `loops = 0` in `EXPLAIN ANALYZE`.
- **Dual-Level Parallelism**:
  - `1` dynamically surviving child -> delegates intra-partition morsel parallelism directly to that child's `PhysicalSource`.
  - `K >= 2` surviving children -> lock-free inter-partition atomic work stealing (`next_active_pos_.fetch_add(1)`) when `!preserve_order && parallel_safe`; deterministic serial branch order when `preserve_order` (ordered `RANGE` concatenation) or `!parallel_safe`.
- **Streaming `LIMIT` Early Stop**: Checks atomic `rows_emitted` against `row_limit_hint` so trailing partitions are never opened once enough rows have been produced.

### 3.3 Partitioned Parent DML & Cross-Partition TOAST Re-Encoding

`src/execution/operators/partition_dml.hpp` implements three parent DML sinks:
- **`PhysicalPartitionInsert`**: Routes rows via `PartitionDirectory::RouteRow` (with a zero-copy single-child fast path and `ensure_auto_partition` hook), lazily instantiates per-child `PhysicalInsert` sinks with parent-to-child arbiter/index ID remapping, and handles `ON CONFLICT DO UPDATE` cross-partition row movement.
- **`PhysicalPartitionDelete`**: Dispatches rows tagged with virtual `kPartitionTableIdColIdx` to lazily instantiated per-child `PhysicalDelete` sinks and seals a unified `DmlReturningState`.
- **`PhysicalPartitionUpdate`**:
  - *Same-partition fast path* (`!modifies_partition_key_`): strips the virtual partition-ID column via a zero-copy `DataChunk` view and delegates directly to per-child `PhysicalUpdate` sinks.
  - *Two-phase cross-partition migration* (`modifies_partition_key_`): Phase 1 locks and EPQ-checks source rows, forwards non-moving rows to `child_updates_`, deletes moving source rows (PK + inline indexes + external `cf_blob` TOAST pointers + incoming FK checks), and stages fully **detoasted** destination rows into a spillable `CrossPartitionMoveBuffer`. Phase 2 finalizes all `child_updates_`, drains moved rows into `child_inserts_` — performing **fresh TOAST re-encoding under the destination partition's `storage_id` and `col_id`** (and assigning a fresh `_rowid` on keyless tables with `PendingWriteKind`-aware swap safety) — and seals `DmlReturningState` once.

---

## 4. `partition_interval_math`: UTC-Canonical Buckets & 63-Byte Naming

`src/catalog/partition_interval_math.{hpp,cpp}` provides pure, deterministic bucket alignment and naming inside `rocksql_storage`:

1. **UTC-Canonical Alignment**: `TIMESTAMPTZ` buckets are always aligned in UTC regardless of session `TimeZone`, preventing DST drift and overlapping bounds across concurrent clients.
2. **Strict Interval Validation (`22023`)**: `partition_interval` accepts either pure fixed durations (`months == 0`) or pure calendar months/years (`months > 0 && days == 0 && usecs == 0`), rejecting mixed intervals, non-positive values, sub-day `DATE` intervals, unsupported key types (only `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `INT4`, `INT8`), and `INT4` steps exceeding `INT32_MAX`.
3. **128-Bit Euclidean Floor Division (`__int128`)**: All fixed-step alignments (`INT4`, `INT8`, fixed `DATE`/`TIMESTAMP`) compute floor division in `Int128` arithmetic and raise SQLSTATE `22003` (`NUMERIC_VALUE_OUT_OF_RANGE`) on narrowing overflow.
4. **BCE Identifier-Safe Tags (`bcYYYY`)**: Pre-1 CE years avoid hyphens inside SQL identifiers by emitting `"bc"` + 4-digit astronomical-to-BC year `1 - year` (e.g., `1 BC` → `"bc0001"`).
5. **63-Byte PostgreSQL Cap with `XXH3` Digest**: `BuildAutoPartitionTableName(parent_name, canonical_tag, collision_suffix)` formats `<parent_name>__p_<canonical_tag>[_<collision_suffix>]`. When the full name exceeds PostgreSQL's 63-byte `NAMEDATALEN - 1` limit, it truncates `parent_name` and embeds an **8-hex-character `XXH3_64bits(parent_name)` digest** to prevent cross-parent collisions.

---

## 5. `PartitionLifecycleManager` & `columnar_mode` Inheritance

### 5.1 Unified 2-Thread `ResourceScheduler` Integration (Stage 4)

In RockSQL `0.2.0`, dedicated per-subsystem maintenance OS threads are replaced by `ResourceScheduler`'s single timer-wheel coordinator thread (`maint_coord_thread_`), which multiplexes `MaintenanceTaskId::PARTITION_MAINT` asynchronously onto `CooperativeScheduler` at `WorkloadTier::L2_OLAP` (with `std::try_to_lock` coalescing so overlapping ticks skip cleanly without starving `olap_max_cores == 1`).

Each serialized `PartitionLifecycleManager::RunMaintenancePass()` executes 3 phases:
1. **Phase 1 — Lookahead Pre-Creation**: Computes buckets `0 .. auto_create_lookahead` (default `2`) from `NowUtcPgUsecs()` via `ComputeLookaheadBucket()` and autonomously creates any missing temporal `RANGE` child partitions.
2. **Phase 2 — TTL `retention` Reclamation**: Evaluates `IsPartitionExpiredByRetention()` (`range_upper <= now - retention`; `DEFAULT` and `MAXVALUE` partitions never expire). Skips partitions locked by concurrent queries (`partitions_skipped_locked`), referenced by FKs (`partitions_skipped_fk`), or referenced by views (`partitions_skipped_views`). When dropping an expired partition, persists the dropped upper bound into `cf_sys["ttl_dropped_upper:<parent_tid:4B BE>"]` (`KeyCodec::kTtlDroppedUpperPrefix`, 22B key / 9B value) so historical-timestamp auto-creation never recreates a TTL-expired bucket.
3. **Phase 3 — `TIERED` Sealing & `S_patch` Compaction**: Delegates to `TieredStorageManager` to seal aged `HOT` partitions (`range_upper <= now - columnar_tier_after`) into immutable `COLD` `.pax` segments + `S_patch` overlays and compact fragmented `S_patch` overlays.

### 5.2 `columnar_mode` Inheritance, `ATTACH` & `DETACH`

RockSQL `0.2.0` unifies table storage under a single `columnar_mode` reloption:
`columnar_mode = 'none' | 'replica' | 'tiered' | 'append_only'` (or `CREATE TABLE ... USING pax` for `append_only`).

- **`CREATE TABLE child PARTITION OF parent`**: Inherits `parent.columnar_mode`, `columnar_options` (remapped by `col_id`/name), and initializes `storage_tier = HOT` (allocating a fresh `replica_id` via `AllocateSidecarArtifactId()` if `REPLICA` or `TIERED` with `hot_replica = true`, or `pax_ledger_artifact_id` if `APPEND_ONLY`).
- **`ALTER TABLE parent ATTACH PARTITION child FOR VALUES ...`**: Validates existing child rows in a single pass against the partition bound, parent `CHECK` constraints, and parent `FOREIGN KEY` constraints; links/backfills matching parent indexes; remaps `columnar_order_by` column IDs by column name onto the child; rejects cross-family `APPEND_ONLY` mismatches; and transitions `HOT` children into `TIERED` when attaching to a `TIERED` parent.
- **`ALTER TABLE parent DETACH PARTITION child`**: Unlinks child metadata, clears `is_inherited` on CHECK/FK constraints and `parent_index_id` on child indexes, bumps `topology_epoch` on the parent, and converts a detached `TIERED` child cleanly (`REPLICA` if `hot_replica` was live, or `NONE` if pure `HOT`).
- **Parent Reloption Guardrails**: Cross-family transitions to or from `'append_only'` (`USING pax`) are rejected; `columnar_hot_replica` is valid only when `columnar_mode = 'tiered'`; disabling `'tiered'` is blocked while any child partition remains `COLD`.

---

## 6. SQL Examples

```sql
-- Auto-interval RANGE partitioned time-series table with Tiered PAX + TTL
CREATE TABLE events (
    ts        TIMESTAMPTZ NOT NULL,
    tenant_id INT8        NOT NULL,
    payload   JSONB,
    PRIMARY KEY (ts, tenant_id)
) PARTITION BY RANGE (ts)
  WITH (
    columnar_mode         = 'tiered',
    columnar_compression  = 'zstd',
    columnar_order_by     = 'tenant_id, ts',
    columnar_hot_replica  = on,
    partition_interval    = '1 day',
    partition_precreate   = 3,
    columnar_tier_after   = '7 days',
    retention             = '90 days'
  );

-- Explicit manual partitions & DEFAULT catch-all
CREATE TABLE logs (id INT8 NOT NULL, region TEXT NOT NULL, msg TEXT)
  PARTITION BY LIST (region);
CREATE TABLE logs_us PARTITION OF logs FOR VALUES IN ('us-east', 'us-west');
CREATE TABLE logs_other PARTITION OF logs DEFAULT;

-- Deterministic HASH partitioning (XXH3_64bits, seed "RSQLPART")
CREATE TABLE sessions (sid UUID NOT NULL, data BYTEA)
  PARTITION BY HASH (sid);
CREATE TABLE sessions_p0 PARTITION OF sessions FOR VALUES WITH (MODULUS 4, REMAINDER 0);

-- Online ATTACH / DETACH and PG16 catalog introspection
ALTER TABLE logs ATTACH PARTITION logs_eu FOR VALUES IN ('eu-west');
ALTER TABLE logs DETACH PARTITION logs_eu;

SELECT partstrat, partnatts, partdefid, partattrs FROM pg_partitioned_table;
SELECT pg_get_partkeydef('public.events'::regclass);
SELECT pg_get_partition_constraintdef('public.logs_us'::regclass);
SELECT * FROM pg_partition_ancestors('public.logs_us'::regclass);
```

---

## 7. Partitioning SQLSTATE Reference

| SQLSTATE | Trigger Condition |
|---|---|
| `22003` | `Int128` bucket alignment or narrowing overflow in `partition_interval_math` |
| `22023` | Invalid `partition_interval`, `retention`, `columnar_tier_after`, mixed calendar+fixed interval, sub-day `DATE` interval, unsupported key type, or `columnar_hot_replica` on non-`tiered` table |
| `23514` | Inserted/updated row matches no partition (and no `DEFAULT` / `partition_interval`), or `ATTACH PARTITION` encounters out-of-bound row |
| `2BP01` | Direct `DROP INDEX` on an inherited child index (`parent_index_id != 0`), or `DROP` of column referenced by `columnar_order_by` |
| `40P01` | Cross-owner FIFO deadlock detected via `delegating_owner_id` during autonomous partition creation |
| `42P17` | Invalid partitioning definition (e.g., `DEFAULT` partition on `HASH`, overlapping `RANGE`/`LIST`/`HASH` bounds, empty `RANGE` where `lower >= upper`) |
| `55000` | Self-conflict detected when `caller_txn` blocks its own autonomous partition creation transaction |
