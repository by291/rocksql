# Partitioning Stage 1C: Automatic `RANGE` Interval Partitioning, TTL Retention & Unified Lifecycle Engine — Architecture Specification

**Date**: 2026-12-20
**Status**: Builder-Reviewed — Ready for User Approval
**Master Roadmap**: `docs/superpowers/specs/2026-12-19-partitioning-and-columnar-modes-design.md` (Stage 1C)
**Prerequisites (Completed & Verified on `main`)**:
- Stage 1A (`97424b8e..f4b21910`): Declarative partitioning catalog, Protobuf wire schema (`PartitionLifecyclePolicy`, `auto_created_partition`), `PartitionDirectory`, 4-epoch invalidation (`topology_epoch` / `replica_epoch`), DDL inheritance, and pre-bind MDL closure.
- Stage 1B (`672a3ec0..ee55a6ba`): Static/dynamic pruning, streaming parallel `PhysicalPartitionAppendSource`, partitioned `SELECT`/`COPY`/`INSERT`/`ON CONFLICT`/`UPDATE`/`DELETE`/`LockRows`, parent `ANALYZE`/`AUTO-ANALYZE`, and `ExecCallbacks::ensure_auto_partition` hook already wired into `PhysicalPartitionInsert` and `PhysicalPartitionUpdate`.

---

## 1. Design Goals & Long-Term Architectural Positioning

Stage 1C turns RockSQL's declarative `RANGE` partitioning into a self-managing time-series and high-ingest foundation, while locking down the reusable lifecycle engine that **Stage 2B (`TIERED` automatic hot-to-cold sealing)** and **Stage 2C (`APPEND_ONLY` / `USING pax` auto-partitioned ingestion)** will plug into directly without rewriting scheduling, locking, or bucket arithmetic.

### Core Capabilities Delivered in Stage 1C
1. **Declarative Policy Syntax & Online Reconfiguration**:
   - `CREATE TABLE ... PARTITION BY RANGE (col) WITH (partition_interval = '...', retention = '...', partition_precreate = N)`
     - **Metadata-only on `CREATE TABLE`**: `CREATE TABLE` persists `partition_policy` with 0 initial child partitions (lookahead pre-creates on the next maintenance tick / `RunPartitionMaintenanceNow()`, and writes auto-create on demand). This preserves RockSQL's pre-bind MDL invariant and enables deterministic `ClockFn` testing.
   - `ALTER TABLE parent SET (partition_interval = ..., retention = ..., partition_precreate = ...)` and `ALTER TABLE parent RESET (...)` — online parent-only metadata mutation (`replica_epoch` only, zero `schema_epoch` bump, zero query/DML disruption, permitted inside explicit `BEGIN ... COMMIT` blocks).
   - Lift Stage 1A gates on `partition_interval` and `retention` in `src/binder/bind_ddl_alter.cpp` and add `partition_precreate` (controlling `PartitionLifecyclePolicy::auto_create_lookahead`, default `2`, range `[0, 32]`).
   - Enforce mutual exclusion between `partition_interval` and a `DEFAULT` partition in both directions (`22023`).
2. **Canonical Bucket Math (`src/catalog/partition_interval_math.{hpp,cpp}`)**:
   - Pure, deterministic, UTC-normalized interval & integer bucket alignment inside `rocksql_storage` (zero upward dependencies), reusing RockSQL's public `datetime_utils` API in `src/common/types/value.hpp`.
   - Overflow-safe `__int128` / unsigned arithmetic supporting `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `INT4`, and `INT8`.
3. **Autonomous On-Demand Partition Creation (`ExecCallbacks::ensure_auto_partition`)**:
   - Triggered lazily during `INSERT`, `COPY FROM`, `ON CONFLICT DO UPDATE` cross-partition moves, and `UPDATE` cross-partition moves whenever `PartitionDirectory::RouteRow` finds no child partition visible to `caller_txn`.
   - Runs in an **independent autonomous short DDL transaction** (both under autocommit AND inside explicit `BEGIN ... COMMIT` blocks), with:
     - **Delegated WFG cycle detection** (`LockManager::Acquire(..., delegating_owner_id)`) detecting both direct self-conflicts (`LOCK TABLE parent`) AND arbitrary multi-hop cross-owner FIFO deadlocks (`Txn A -> auto -> Txn B -> Txn A`) immediately with `40P01`/`55000`;
     - **Canonical sorted MDL acquisition** across parent, child, outgoing FK targets, and cloned indexes;
     - **Atomic `LockManager::DowngradeAndCoGrant`** atomically downgrading `auto_owner_id`'s `ACCESS_EXCLUSIVE(child_new)` to `ROW_EXCLUSIVE` while co-granting `ROW_EXCLUSIVE(child_new)` to `caller_txn` right before autonomous commit (zero AB-BA deadlock even when `child_name < parent_name`, zero TOCTOU drop window, zero changes to `TxnManager::Commit()`);
     - **`Transaction::RecordAdoptedAutoPartition`** + `CatalogStore::VisibleSnapshot` overlay guaranteeing exact `REPEATABLE READ` / `SERIALIZABLE` RYOW visibility across subsequent statements in the same transaction.
4. **Unified `PartitionLifecycleWorker` (`src/server/partition_lifecycle_manager.{hpp,cpp}` + `ResourceScheduler`)**:
   - Dedicated periodic background worker managed by `ResourceScheduler` (TSan-clean shutdown strictly before `CooperativeScheduler::Stop()`), configurable via `DbConfig::partition_maintenance_interval_ms` (default `10000 ms`, `0` disables timer for deterministic testing) and read-only server GUC `partition_maintenance_interval_ms` (matching `gc_interval_ms` and `auto_analyze_interval_ms`).
   - Executes a clean **3-phase maintenance pipeline** on every tick at `WorkloadTier::L2_OLAP`:
     1. **Phase 1 — Temporal Lookahead Pre-Creation**: pre-creates the current bucket + `auto_create_lookahead` future buckets for every temporal `RANGE` parent with `partition_interval`.
     2. **Phase 2 — TTL Retention Reclamation**: drops non-`DEFAULT` partitions whose exclusive upper bound satisfies `range_upper <= now() - retention`, using canonical `NOWAIT` MDL (covering parent, child, and all child-owned indexes/sequences/extended stats) and incoming-FK + dependent-view safety guards, routing through `DropTableInTxn` -> O(1) `DeferredDropQueue` + automatic post-commit `SidecarCoordinator::OnDdlOpsCommitted`.
     3. **Phase 3 — Stage 2B Tiering Extension Slot**: structured hook/counter (`partitions_sealed`) reserved cleanly for Stage 2B `columnar_tier_after` with zero Stage 2B coupling.
   - Supports **injectable clock (`PartitionClockFn`)** on `Database` and synchronous trigger `Database::RunPartitionMaintenanceNow()`.
5. **Observability (`pg_catalog` & Structured Logging)**:
   - Expose `partition_interval`, `retention`, `partition_precreate` in `pg_class.reloptions` via `MakeTableRelOptionsArray`, plus structured audit/governance log events (`partition_auto_created`, `partition_ttl_dropped`, `partition_lifecycle_tick`).

---

## 2. Locked Architectural Decisions (User-Approved)

| Decision | Choice | Long-Term Rationale |
|---|---|---|
| Explicit `BEGIN ... COMMIT` on-demand auto-partition | **Autonomous commit + delegated WFG guard + atomic lock handoff** | Prevents elevating user DML txns into global Barrier DDLs; handles 32-way concurrent midnight rollovers cleanly; eliminates cross-owner FIFO deadlocks (`A -> auto -> B -> A`) and `child_name < parent_name` AB-BA inversions; preserves full `REPEATABLE READ` RYOW via adopted partition overlay. |
| Bucket alignment & interval grammar | **UTC-canonical; pure fixed-duration OR pure month/year calendar; integer `FloorDivI128`** | Eliminates DST/timezone drift and overlapping partition hazards across sessions; rejects ambiguous mixed intervals (`'1 month 3 days'`) with `22023`; handles negative `INT4`/`INT8` (including `INT64_MIN`) and BC dates with zero UB. |
| TTL `retention` scope & safety | **All non-`DEFAULT` range children with `range_upper <= now() - retention` + `NOWAIT` MDL + incoming-FK & dependent-view skip** | Unified governance across both auto-created and `ATTACH`ed historical partitions; zero OLTP blocking under contention; never cascades external table deletes or triggers noisy errors on dependent views. |
| Background scheduling architecture | **Dedicated `PartitionLifecycleWorker` in `ResourceScheduler`** | Clean 3-phase pipeline (`Lookahead -> TTL -> Stage 2B Tiering Hook`) decoupled from `AUTO-ANALYZE` and RocksDB GC compaction latencies; clean TSan shutdown ordering before `CooperativeScheduler::Stop()`. |

---

## 3. Detailed Subsystem Architecture

### 3.1 Storage Option Grammar, Validation Matrix & `ALTER TABLE` Evolution

#### 3.1.1 Options Supported in Stage 1C (`src/binder/bind_ddl_alter.cpp`, `src/binder/bound_stmt.hpp`)

Extend `BoundTableStorageOptions` (`src/binder/bound_stmt.hpp:97`):
```cpp
std::optional<std::string> partition_interval;
std::optional<std::string> retention;
std::optional<uint32_t> partition_precreate;  // `RESET` resets to default `2`
```
Update `BindTableStorageOptions` (`src/binder/bind_ddl_alter.cpp:1355-1378`) to accept BOTH `ValueKind::STRING` and `ValueKind::INTEGER` for `partition_interval` (so both `partition_interval = '1000'` and `partition_interval = 1000` work cleanly!) and `partition_precreate` (integer literal or base-10 integer string in `[0, 32]`).

| Option | Accepted Values | Default | Valid Target | Validation Errors (`SQLSTATE`) |
|---|---|---|---|---|
| `partition_interval` | Positive PG `INTERVAL` string (for `DATE`/`TIMESTAMP`/`TIMESTAMPTZ`) OR positive integer / base-10 integer string (for `INT4`/`INT8`) | unset | Single-column `RANGE` partitioned parent with **no `DEFAULT` partition** | Non-partitioned / child / non-`RANGE` / multi-col `RANGE` -> `22023`; unsupported key type (`TEXT`, `FLOAT8`, `NUMERIC`, `UUID`, etc.) -> `22023`; zero/negative or mixed month+day/usec interval -> `22023`; `DATE` with sub-day (`usecs != 0`) -> `22023`; `INT4` step `> INT32_MAX` -> `22023`; parent has `DEFAULT` partition -> `22023`. |
| `retention` | Positive PG `INTERVAL` string | unset | Single-column **temporal** (`DATE`/`TIMESTAMP`/`TIMESTAMPTZ`) `RANGE` partitioned parent | Non-partitioned / child / non-`RANGE` / multi-col `RANGE` / non-temporal key -> `22023`; zero/negative interval -> `22023`; `DATE` with sub-day (`usecs != 0`) -> `22023`. (`retention` IS permitted without `partition_interval` so manually partitioned time-series tables can still use automated TTL drops.) |
| `partition_precreate` | Integer in `[0, 32]` | `2` | Single-column **temporal** `RANGE` partitioned parent | `< 0` or `> 32` -> `22023`; non-partitioned / child / non-`RANGE` / non-temporal key -> `22023`. Setting `0` disables background lookahead while keeping on-demand auto-creation active. |

#### 3.1.2 `DEFAULT` Partition Mutual Exclusion (Both Directions)
1. **`CREATE TABLE child PARTITION OF parent DEFAULT`** (`src/binder/bind_ddl_partition.cpp` + `src/ddl/ddl_partition_executor.cpp`):
   - Reject with `SqlState::INVALID_PARAMETER_VALUE` (`22023`: `"cannot create DEFAULT partition on table with partition_interval enabled"`) if `parent.partition_policy.has_value() && parent.partition_policy->partition_interval.is_set`.
2. **`ALTER TABLE parent ATTACH PARTITION child DEFAULT`** (`src/binder/bind_ddl_partition.cpp` + `src/ddl/ddl_partition_executor.cpp`):
   - Same `22023` rejection when `partition_interval.is_set`.
3. **`ALTER TABLE parent SET (partition_interval = '...')`** (`src/ddl/ddl_partition_executor.cpp`):
   - Re-verify against live RYOW `cat_view.GetPartitionDirectory(parent.table_id)`: if `default_partition_id() != 0`, reject with `22023` (`"cannot enable partition_interval while table has a DEFAULT partition"`).

#### 3.1.3 Parent-Only Reloptions Filtering in `ExecuteAlterParentRelOptionsInTxn`
Inside `ExecuteAlterParentRelOptionsInTxn` (`src/ddl/ddl_partition_executor.cpp:1395-1500`):
1. Validate and apply `partition_interval`, `retention`, `partition_precreate` strictly onto `updated.partition_policy` of the **parent** (`StageTableMutationInTxn(..., flags{.replica_only = pure_reloptions_stmt})`, bumping **only `parent.replica_epoch`**).
   - Pure `partition_policy` `ALTER TABLE parent SET/RESET (...)` **IS permitted inside explicit `BEGIN ... COMMIT` transactions** (unlike `touches_columnar` which remains gated by `25001`).
   - If `RESET` clears all policy options (`!partition_interval.is_set && !retention.is_set && !tier_after.is_set && auto_create_lookahead == 2`), `updated.partition_policy.reset()`.
2. **CRITICAL Child-Propagation Filter**: Before invoking `apply_to_child`, build a filtered `ast::AlterTableAction child_act` stripping `partition_interval`, `retention`, and `partition_precreate` (case-insensitive). If `child_act.storage_options.empty()` (i.e. pure partition-policy `ALTER TABLE parent SET/RESET`), **skip `apply_to_child` completely** (zero child mutations, zero child `22023` errors!). When mixed with child-applicable options (e.g. `SET (partition_interval = '1 day', toast_threshold = 4096)`), pass the filtered `child_act` to `apply_to_child`.
3. On a concrete child partition or standalone table, `HandleSetOrResetRelOptions` (`src/ddl/alter_table_executor.cpp`) rejects `partition_interval` / `retention` / `partition_precreate` with `22023`.

---

### 3.2 Canonical Bucket Alignment & Naming (`src/catalog/partition_interval_math.{hpp,cpp}`)

Pure, zero-upward-dependency module inside `rocksql_storage`:
- **Header**: `src/catalog/partition_interval_math.hpp` (includes only `catalog/catalog_types.hpp`, `common/base/status.hpp`, `common/types/type.hpp`, `common/types/value.hpp`).
- **Implementation**: `src/catalog/partition_interval_math.cpp` (adds `common/base/hash_utils.hpp`, `storage/key_codec.hpp`; uses ONLY public `datetime_utils::{CivilFromPgDays, PgDaysFromCivil, FloorDivTimestamp, CurrentUtcPgUsecs, AddIntervalToTimestamp, NegateInterval}` from `src/common/types/value.hpp:301-342`, never touching private `value_internal.hpp`).

#### 3.2.1 Public API
```cpp
namespace rocksql {

struct ComputedPartitionBucket {
  Value lower_val;                // Inclusive lower bound (typed to `key_type`)
  Value upper_val;                // Exclusive upper bound (typed to `key_type`)
  PartitionBoundSpec bound_spec;  // Pre-encoded `KeyCodec::EncodeValueAsc` bounds
  std::string canonical_tag;      // Valid identifier-safe suffix
};

[[nodiscard]] Result<PartitionIntervalValue> ParsePartitionIntervalOption(
    std::string_view raw, LogicalType key_type);

[[nodiscard]] Result<PartitionIntervalValue> ParseTemporalPolicyIntervalOption(
    std::string_view raw, LogicalType key_type, std::string_view option_name);

[[nodiscard]] std::string FormatPartitionIntervalValue(
    const PartitionIntervalValue& iv);

[[nodiscard]] Result<ComputedPartitionBucket> ComputePartitionBucket(
    const Value& key_val, LogicalType key_type,
    const PartitionIntervalValue& interval);

[[nodiscard]] Result<ComputedPartitionBucket> ComputeLookaheadBucket(
    int64_t now_pg_usecs_utc, LogicalType key_type,
    const PartitionIntervalValue& interval, uint32_t bucket_offset);

[[nodiscard]] Result<bool> IsPartitionExpiredByRetention(
    const PartitionBoundSpec& bound, LogicalType key_type,
    const PartitionIntervalValue& retention, int64_t now_pg_usecs_utc);

[[nodiscard]] std::string BuildAutoPartitionTableName(
    std::string_view parent_name, std::string_view canonical_tag,
    uint32_t collision_suffix = 0);

}  // namespace rocksql
```

#### 3.2.2 Overflow-Safe & UBSan-Clean Arithmetic Rules
- Use `__int128` Euclidean floor division `FloorDivI128(__int128 a, __int128 step)` (`step > 0`) for ALL fixed-step alignments (`INT4`, `INT8`, `DATE` days, `TIMESTAMP`/`TIMESTAMPTZ` microseconds), checking `[INT32_MIN, INT32_MAX]` / `[INT64_MIN, INT64_MAX]` / PG timestamp range before narrowing and returning `SqlState::NUMERIC_OUT_OF_RANGE` (`22003`) on overflow!
- **Negative integer tag formatting (UBSan-clean for `INT64_MIN`)**:
  ```cpp
  if (lo < 0) {
    const uint64_t mag = uint64_t{0} - static_cast<uint64_t>(lo);
    tag = "m" + std::to_string(mag);
  } else {
    tag = std::to_string(lo);
  }
  ```
- **Temporal alignment**:
  - `TIMESTAMPTZ` is always aligned in **UTC** (independent of session `TimeZone` GUC).
  - Pure fixed-duration (`months == 0`): `step_usecs = __int128(days) * 86'400'000'000 + usecs` (`DATE` requires `usecs == 0 && days > 0`).
  - Pure calendar months/years (`months > 0 && days == 0 && usecs == 0`): decompose UTC date via `datetime_utils::CivilFromPgDays`, align `total_months = (year - 2000) * 12 + (month - 1)` via `FloorDivI128(total_months, months) * months`, reconstruct 1st-of-month via `datetime_utils::PgDaysFromCivil`.
  - BC dates (`year <= 0`): format year prefix cleanly without `-` (e.g. `bc0001...`) so every `canonical_tag` consists strictly of `[a-zA-Z0-9_]`!
- **Retention expiration (`IsPartitionExpiredByRetention`)**:
  - Returns `false` for `bound.is_default`, empty `range_upper`, or `range_upper[0].kind != VALUE` (i.e., `MAXVALUE` never expires).
  - Computes `cutoff_usecs = datetime_utils::AddIntervalToTimestamp(now_pg_usecs_utc, datetime_utils::NegateInterval(retention.time_interval))` (UTC calendar-aware, handles month-end clamping cleanly!).
  - For `DATE`: `cutoff_days = datetime_utils::FloorDivTimestamp(cutoff_usecs, kUsecsPerDay)`; expired iff `bound.range_upper[0].typed_value.GetDate() <= cutoff_days`.
  - For `TIMESTAMP`/`TIMESTAMPTZ`: expired iff `bound.range_upper[0].typed_value.GetTimestamp() <= cutoff_usecs`.
- **Naming (`BuildAutoPartitionTableName`)**:
  - Format `<parent_name>__p_<canonical_tag>` (with optional `_<collision_suffix>` when `> 0`).
  - Strictly capped at PostgreSQL's 63-byte `NAMEDATALEN - 1`: when over 63 bytes, truncate `parent_name` prefix and embed an 8-hex-char `XXH3_64bits(parent_name)` hash before `__p_<canonical_tag>`.

---

### 3.3 Autonomous On-Demand Creation, Deadlock Freedom & `REPEATABLE READ` RYOW

#### 3.3.1 `LockManager` Primitives (`src/txn/lock_manager.{hpp,cpp}`)

Two narrow, strictly-layered additions inside `src/txn/lock_manager.{hpp,cpp}`:

1. **Delegated Wait-For Cycle Detection in `Acquire`**:
   Add an optional trailing parameter `uint64_t delegating_owner_id = 0` to `LockManager::Acquire(...)` (default `0`, zero impact on existing callers):
   - When `delegating_owner_id != 0` and `Acquire` would block on `bucket`:
     - Under `wfg_mu_`, treat the synchronous C++ call edge `delegating_owner_id -> owner_id` as active: run `HasCycleLocked` checking whether any blocker in `bucket` (holders OR earlier conflicting FIFO waiters in `bucket.waiters`) can reach **either `owner_id` OR `delegating_owner_id`**!
     - **What this catches in O(depth) with zero hangs**:
       - Direct self-conflict: `BEGIN; LOCK TABLE parent IN EXCLUSIVE MODE; INSERT INTO parent ...;` -> `delegating_owner_id` itself is a holder of `parent` -> immediate cycle -> fails fast with `SqlState::OBJECT_NOT_IN_PREREQUISITE_STATE` (`55000`, or `40P01` when multi-hop)!
       - Cross-owner FIFO deadlock (even under autocommit!): `Txn A` holds `RE(parent)`, `Txn B` (`DROP/ALTER/CREATE INDEX`) waits for `AE(parent)` (`B -> A`), `Txn A` spawns `auto_owner_id` requesting `SUE(parent)` -> queued behind `Txn B` (`auto -> B -> A`) -> WFG DFS from `B` reaches `A == delegating_owner_id` -> **detected immediately with `40P01` (`DEADLOCK_DETECTED`)**, aborting `Txn A` cleanly so `Txn B` immediately proceeds!
       - Normal concurrent 32-way rollover: `Peer P` holds `SUE(parent)` and is NOT waiting on `Txn A` -> zero cycle -> `auto_owner_id` waits cleanly until `Peer P` commits, then hits double-checked `RouteRow`!
   - Also provide `OwnerHoldsConflictingMode(owner_id, resource_kind, key, requested_mode)` inspecting **both** `txn.fp_slots_` and `txn.held_locks` under `TxnShard::mu` so direct self-conflicts report the clearer `55000` diagnostic (`"cannot auto-create partition while current transaction holds a conflicting lock on parent relation"`).

2. **Atomic Lock Handoff (`LockManager::DowngradeAndCoGrant`)**:
   ```cpp
   // Atomically downgrades `from_owner_id`'s existing `ACCESS_EXCLUSIVE` lock on
   // `(resource_kind, key)` to `co_mode` (e.g. `ROW_EXCLUSIVE`) and co-grants
   // `co_mode` to `to_owner_id` inside a single lock-shard critical section.
   // Never blocks and never deadlocks (regardless of alphabetical lock order).
   [[nodiscard]] Status DowngradeAndCoGrant(
       uint64_t from_owner_id, uint64_t to_owner_id, uint32_t to_session_pid,
       uint32_t table_id, LockResourceKind resource_kind, std::string_view key,
       RowLockMode co_mode);
   ```
   - **Why `DowngradeAndCoGrant` eliminates both AB-BA deadlocks and TOCTOU windows with zero changes to `TxnManager::Commit()`**:
     - Before `auto_txn` commits, `auto_owner_id` holds `ACCESS_EXCLUSIVE(child_new)` and `child_new` does not yet exist in any committed `CatalogSnapshot` (so no peer can reference it by `table_id`, and any concurrent `CREATE TABLE <child_new>` requests `ACCESS_EXCLUSIVE(child_new)`, which conflicts with `ROW_EXCLUSIVE`).
     - Calling `DowngradeAndCoGrant(auto_owner_id, caller_txn->txn_id(), ..., RowLockMode::ROW_EXCLUSIVE)` right before `txn_mgr->Commit(auto_txn, catalog)` ensures:
       1. Both `auto_owner_id` and `caller_txn` hold `ROW_EXCLUSIVE(child_new)` across `Commit()`, blocking all conflicting DDL (`DROP`, `ALTER`, `TRUNCATE`, `CREATE INDEX`, or competing `CREATE TABLE <same_name>`).
       2. When `TxnManager::Commit` releases `auto_owner_id`'s locks, `caller_txn` continuously holds `ROW_EXCLUSIVE(child_new)` with a **zero-nanosecond gap** and **zero reverse-order lock acquisition** (even when truncated `child_name < parent_name`).
       3. If `Commit()` fails, `caller_txn->RollbackLocksToMark(caller_lock_mark)` cleanly releases the co-granted lock.

#### 3.3.2 Full Canonical MDL & Inheritance in `EnsureAutoPartitionForRow`

1. **Snapshot-Consistent Routing in Execution (`partition_dml.cpp` & `partition_update.cpp`)**:
   - **CRITICAL FIX**: Both `PhysicalPartitionInsert` (`partition_dml.cpp:194,221,242,364`) and `PhysicalPartitionUpdate` (`partition_update.cpp:541,692,717,1097`) MUST pass **`txn_`** to `catalog_->GetPartitionDirectory(parent_table_->table_id, txn_)` and `catalog_->GetTableById(child_tid, CatalogReadContext{txn_})`!
   - Why: Under `REPEATABLE READ`, any child partition created by a peer or lookahead worker *after* `txn_->read_ts()` is NOT in `txn_`'s initial pre-bind MDL closure. Passing `txn_` guarantees `RouteRow` returns `0` -> invokes `ensure_auto_partition(parent_tid, key_vals, txn_)` -> adopts the partition (`ROW_EXCLUSIVE` MDL + `RecordAdoptedAutoPartition`) before writing a single row!
2. **Canonical Peek-Sort-Lock-Verify inside `EnsureAutoPartitionForRow`**:
   - Check `OwnerHoldsConflictingMode(caller_txn->txn_id(), ...)` on parent schema/table -> fast fail `55000` on direct self-conflict.
   - Peek live `parent` from `catalog->GetTableById(parent_table_id)` (latest committed).
   - Pick candidate `child_name = PickUnusedAutoPartitionName(...)` (`<= 63` bytes).
   - Build canonical sorted `std::vector<MdlLockTarget>` matching `mdl_extractor.cpp:284-345`:
     - `SCHEMA(parent.schema_name, ACCESS_SHARE)`
     - `TABLE(parent.schema_name, parent.table_name, SHARE_UPDATE_EXCLUSIVE)`
     - `TABLE(parent.schema_name, child_name, ACCESS_EXCLUSIVE)`
     - Every outgoing FK referenced table `TABLE(ref.schema, ref.name, SHARE_ROW_EXCLUSIVE)` (plus its schema `ACCESS_SHARE`)
     - Every logical parent index `INDEX(parent.schema, pidx.index_name, ACCESS_EXCLUSIVE)` + predicted cloned child index name `INDEX(parent.schema, child_idx_name, ACCESS_EXCLUSIVE)`
   - Sort via `CanonicalizeMdlTargets` and acquire ALL targets on `auto_owner_id` with `delegating_owner_id = caller_txn->txn_id()` (`BLOCK`, `lock_timeout_ms`, `activity`)!
   - Re-verify live `parent` identity, `partition_interval.is_set`, and that outgoing FKs / parent indexes did not change (retry up to 3 times if renamed/altered concurrently).
   - **Double-Checked Idempotency**:
     - Probe `dir = catalog->GetPartitionDirectory(parent_table_id)` (latest committed) with `enc_key`:
     - If `existing_tid != 0` (already created by peer or lookahead worker!):
       - Release `auto_owner_id`, acquire `ROW_EXCLUSIVE` on `existing_child` under `caller_txn->txn_id()` (`BLOCK` with standard WFG deadlock detection; re-verify `existing_child` still attached to `parent_table_id`, retry on concurrent drop), call `caller_txn->RecordAdoptedAutoPartition(existing_tid)`, and return `existing_tid`!
   - **Build Complete `CreateTableRequest`** (exact parity with `BindCreatePartitionChildTable` in `src/binder/bind_ddl_partition.cpp:1045-1155`):
     - Copy user columns with `preserve_column_ids = true`, `initial_next_col_id = parent.next_col_id`, clearing `IDENTITY` (`identity = NONE`, `identity_seq_id = 0`).
     - Copy `pk_column_names`, `check_constraints` (`is_inherited = true`), `foreign_keys` (`is_inherited = true`), `toast_options`, `columnar_mode`, `columnar_replica` (with `replica_id = 0` so `CreateTableInTxn` allocates the child's own `replica_id`), `parent_table_id = parent.table_id`, `partition_bound = bucket.bound_spec`, `auto_created_partition = true` (requiring new `bool CreateTableRequest::auto_created_partition = false;` copied in `BuildValidatedTableEntry` at `src/catalog/catalog_ddl_table.cpp:86`).
   - Run `ddl::ExecuteCreatePartitionChildInTxn(req, ddl_ctx)` inside `auto_txn`.
   - Before `Commit`, call `lock_mgr->DowngradeAndCoGrant(auto_owner_id, caller_txn->txn_id(), conn_id, child_tid, RELATION, child_mdl_key, RowLockMode::ROW_EXCLUSIVE)` (capturing `caller_lock_mark` beforehand so if `Commit` fails, `caller_txn->RollbackLocksToMark(caller_lock_mark)` cleans up).
   - Call `txn_mgr->Commit(auto_txn.get(), catalog)` — **note**: `TxnManager::Commit` automatically bumps `parent.topology_epoch` and invokes `SidecarCoordinator::OnDdlOpsCommitted` for any child `REPLICA` or cloned sidecar indexes (NO manual `SidecarCoordinator` calls needed!).
   - Call `caller_txn->RecordAdoptedAutoPartition(created_child_tid)` and emit structured audit log `partition_auto_created` (`trigger="on_demand"`).

#### 3.3.3 `CatalogStore::VisibleSnapshot` Overlay for Adopted Auto-Partitions
1. On `Transaction` (`src/txn/txn.hpp`):
   - Add `std::vector<uint32_t> adopted_auto_partition_ids_;` + `uint64_t adopted_partition_epoch_ = 0;` (zero overhead for non-adopting txns; does **NOT** affect `HasMetaWrites()`, so pure DML txns NEVER enter the global DDL commit barrier!).
   - `void RecordAdoptedAutoPartition(uint32_t child_tid)`: deduplicated insert + `++adopted_partition_epoch_`.
2. On `CatalogStore::RyowCacheEntry` (`src/catalog/catalog_store.cpp:680-704`):
   - Add `uint64_t adopted_partition_epoch = 0;` to the cache key check so adopting a 2nd/3rd partition inside the same `REPEATABLE READ` transaction immediately rebuilds the cached overlay!
3. On `CatalogStore::VisibleAndCommittedSnapshots` (`src/catalog/catalog_store.cpp:723`):
   - Fast path checks `if (!viewer_txn->HasMetaWrites() && !viewer_txn->HasAdoptedAutoPartitions())`!
   - When `viewer_txn->HasAdoptedAutoPartitions()` is true:
     - Start from `base` (at `viewer_txn->read_ts()`).
     - For each `adopted_tid` in `viewer_txn->adopted_auto_partition_ids()`:
       - Look up `adopted_tbl` in `latest` committed snapshot (`committed_history_.back().snapshot`).
       - Skip if `adopted_tbl == nullptr` or already identical in `base`.
       - **Drop+recreate name-collision safety**: If `base` contains a different `old_tid != adopted_tid` occupying `(adopted_tbl->schema_name, adopted_tbl->table_name)` (or any of `adopted_tbl->indexes`'s names) that no longer exists in `latest`, erase that superseded `old_tid` from the cloned overlay first before inserting `adopted_tbl` (and its indexes) and rebuilding `partitions_by_parent_id` / `partition_dirs_by_parent_id` for `adopted_tbl->parent_table_id`!
     - Then apply any uncommitted `viewer_txn->ddl_journal()` deltas on top as usual!

---

### 3.4 Unified `PartitionLifecycleWorker` (`src/server/partition_lifecycle_manager.{hpp,cpp}` & `ResourceScheduler`)

#### 3.4.1 Configuration, GUC & Clock Injection
- **`DbConfig`** (`src/common/base/config.hpp`): `uint64_t partition_maintenance_interval_ms = 10000;` (`0` disables background thread).
- **`ConcurrencyPolicy`** (`src/server/concurrency_policy.hpp`): carry `uint64_t partition_maintenance_interval_ms = 10000;` alongside `gc_interval_ms` and `auto_analyze_interval_ms`.
- **`GucRegistry`** (`src/server/guc_registry.cpp`): register `POSTMASTER_RO` GUC `partition_maintenance_interval_ms` (matching unprefixed `gc_interval_ms` and `auto_analyze_interval_ms`).
- **Injectable Clock (`PartitionClockFn`) on `Database`**: defaults to `datetime_utils::CurrentUtcPgUsecs()`; `Database::SetPartitionClockForTest(PartitionClockFn fn)` protected by `std::mutex` for TSan-safe deterministic time advancement in tests.
- **Synchronous trigger**: `Database::RunPartitionMaintenanceNow()` executes one serialized pass via `ResourceScheduler::RunPartitionMaintenanceSerialized(...)` and returns `Result<PartitionMaintenanceStats>`.
- **Header fan-in hygiene**: `src/server/partition_lifecycle_manager.hpp` forward-declares `Catalog`, `Database`, `LockManager`, `Transaction`, `TxnManager` (never includes `txn/txn.hpp` or `txn/lock_manager.hpp` in the header!), keeping `txn/lock_manager.hpp` well below its 8.0% fan-in ceiling.

#### 3.4.2 `ResourceScheduler` Integration (`src/server/resource_scheduler.{hpp,cpp}`)
- Mirrors `AutoAnalyzeLoop()` / `StopAutoAnalyzeThread()` 1-to-1:
  - `StartMaintenance(gc_tick_fn, auto_analyze_tick_fn, health_tick_fn, partition_maint_tick_fn)` spawns `partition_maint_thread_` when `policy.partition_maintenance_interval_ms > 0 && partition_maint_tick_fn_`.
  - Dispatches each tick onto `CooperativeScheduler` at `WorkloadTier::L2_OLAP`.
  - `Stop()` signals `partition_maint_stop_` and joins `partition_maint_thread_` **strictly BEFORE** `scheduler_->Stop()`.
  - `ResourceSchedulerSnapshot` exposes `bool partition_maintenance_thread_running = false;`.

#### 3.4.3 3-Phase Maintenance Pass (`PartitionLifecycleManager::RunMaintenancePass`)

```cpp
struct PartitionMaintenanceStats {
  uint64_t parents_scanned = 0;
  uint64_t partitions_precreated = 0;
  uint64_t partitions_dropped_ttl = 0;
  uint64_t partitions_skipped_locked = 0;
  uint64_t partitions_skipped_fk = 0;
  uint64_t partitions_skipped_views = 0;
  uint64_t partitions_sealed = 0;  // Reserved for Stage 2B `columnar_tier_after`
  uint64_t errors = 0;
};
```

On each tick (`now_utc = clock_fn_()`):
1. Snapshot user partitioned parents (`tbl->IsPartitionedParent() && tbl->partition_policy.has_value() && tbl->schema_name != Catalog::kPgCatalogSchema`).
2. For each parent `parent_tid` (checking `stop_flag`):
   - **Phase 1 — Temporal Lookahead Pre-Creation** (when `policy.partition_interval.is_set && policy.partition_interval.is_time_interval`):
     - For `offset = 0 .. policy.auto_create_lookahead`:
       - Compute `bucket = ComputeLookaheadBucket(now_utc, key_type, policy.partition_interval, offset)`.
       - Lock-free pre-check: if latest `dir->RouteRow({enc_lo}) != 0`, skip with zero locks!
       - Otherwise acquire full canonical sorted `NOWAIT` MDL (`SCHEMA(AS)`, `TABLE(parent, SUE)`, `TABLE(child_name, AE)`, outgoing FK targets `SRE`, parent & child `INDEX(AE)`).
       - If `LOCK_NOT_AVAILABLE` -> `++stats.partitions_skipped_locked; break;`.
       - Re-verify parent identity + policy + double-check `dir->RouteRow({enc_lo}) == 0`, execute `ExecuteCreatePartitionChildInTxn` + `txn_mgr->Commit` (which automatically invokes `SidecarCoordinator::OnDdlOpsCommitted`), `++stats.partitions_precreated`, log `partition_auto_created` (`trigger="lookahead"`).
   - **Phase 2 — TTL Retention Drop** (when `policy.retention.is_set && policy.retention.is_time_interval`):
     - Scan latest `dir->range_entries()` (inherently excludes `DEFAULT`), collecting child IDs where `IsPartitionExpiredByRetention(*child->partition_bound, key_type, policy.retention, now_utc)` is `true`.
     - For each expired `child_tid` (checking `stop_flag`):
       - Peek live `parent_now` and `child_now`; verify `child_now->parent_table_id == parent_tid`.
       - **Incoming FK guard**: if `!catalog->ListReferencingForeignKeys(child_tid).empty()` -> `++stats.partitions_skipped_fk;`, log throttled warning `partition_ttl_skipped_referencing_fk`, continue.
       - **Dependent View guard**: if `!catalog->ListDependentViewsOfTable(child_tid).empty()` -> `++stats.partitions_skipped_views;`, log throttled warning `partition_ttl_skipped_dependent_view`, continue.
       - Build full canonical sorted `NOWAIT` MDL matching `AppendTableOwnedResourcesMdl`:
         - `SCHEMA(parent_now->schema_name, ACCESS_SHARE)`
         - `TABLE(parent_now->schema_name, parent_now->table_name, SHARE_UPDATE_EXCLUSIVE)`
         - `TABLE(child_now->schema_name, child_now->table_name, ACCESS_EXCLUSIVE)`
         - All `child_now->indexes` (`INDEX`, `ACCESS_EXCLUSIVE`), `ListOwnedSequences(child_tid)` (`SEQUENCE`, `EXCLUSIVE`), and `child_now->extended_stats` (`STATISTICS`, `EXCLUSIVE`).
       - Acquire all with `LockWaitPolicy::NOWAIT`: if `LOCK_NOT_AVAILABLE` -> `++stats.partitions_skipped_locked; continue;`.
       - **TOCTOU re-verify under MDL**: re-fetch `parent_ver` & `child_ver`, confirm names, `parent_table_id`, `retention` expiration, zero incoming FKs, and zero dependent views.
       - Commit short `READ_COMMITTED` txn calling `catalog->DropTableInTxn(child_ver->schema_name, child_ver->table_name, /*if_exists=*/true, txn)` (stages O(1) `DeferredDropQueue` + bumps only `parent.topology_epoch` + `TxnManager::Commit` automatically invokes `SidecarCoordinator::OnDdlOpsCommitted` to retire live child columnar replica / sidecars!).
       - `++stats.partitions_dropped_ttl;`, log `partition_ttl_dropped`.
   - **Phase 3 — Stage 2B Tiering Hook (Reserved Extension Point)**:
     - Clean no-op boundary in Stage 1C reserved for Stage 2B `columnar_tier_after` (`stats.partitions_sealed`).

---

### 3.5 `pg_catalog` Observability (`src/catalog/pg_catalog/pg_live_catalog_tables.cpp`)

Extend `MakeTableRelOptionsArray` (`src/catalog/pg_catalog/pg_live_catalog_tables.cpp:311-348`) to append:
- `partition_interval=<FormatPartitionIntervalValue(pol.partition_interval)>` (when `is_set`)
- `retention=<FormatPartitionIntervalValue(pol.retention)>` (when `is_set`)
- `partition_precreate=<pol.auto_create_lookahead>` (when `partition_policy.has_value() && (pol.partition_interval.is_set || pol.auto_create_lookahead != 2)`)

---

## 4. File-Level Decomposition & Compile-Firewall Compliance

| Layer | New / Modified Files | Responsibilities | Firewall Invariants |
|---|---|---|---|
| `src/common/` | `src/common/base/config.hpp` | Add `DbConfig::partition_maintenance_interval_ms = 10000`. | Leaf module; zero outgoing deps. |
| `src/txn/` | `src/txn/lock_manager.{hpp,cpp}`, `src/txn/txn.hpp` | Add `delegating_owner_id` to `Acquire`, `OwnerHoldsConflictingMode` (checking both `fp_slots_` and `held_locks`), and `DowngradeAndCoGrant`; add `Transaction::RecordAdoptedAutoPartition` + `adopted_partition_epoch()`. | Zero upward includes. |
| `src/catalog/` | **NEW** `src/catalog/partition_interval_math.{hpp,cpp}`; modify `src/catalog/catalog_types.hpp`, `src/catalog/catalog_ddl_table.cpp`, `src/catalog/catalog_store.cpp`, `src/catalog/pg_catalog/pg_live_catalog_tables.cpp` | Canonical UTC/calendar/integer bucket math & naming (`<= 63B`); `CreateTableRequest::auto_created_partition` plumbing; `VisibleSnapshot` adopted auto-partition overlay (with `adopted_partition_epoch` in `RyowCacheEntry` + drop/recreate collision cleanup); `pg_class.reloptions`. | Strictly inside `rocksql_storage`; zero `value_internal.hpp` or upward leaks. |
| `src/binder/` | `src/binder/bound_stmt.hpp`, `src/binder/bind_ddl_alter.cpp`, `src/binder/bind_ddl_partition.cpp` | Parse/validate `partition_interval` (`STRING` or `INTEGER`), `retention`, `partition_precreate`; lift Stage 1A `0A000` gate; enforce `DEFAULT` mutual exclusion; populate `CreateTableRequest::partition_policy`. | Zero `execution/`/`server/` includes. |
| `src/ddl/` | `src/ddl/ddl_partition_executor.cpp`, `src/ddl/alter_table_executor.cpp` | Enforce `DEFAULT` mutual exclusion at execution time; handle parent-only `ALTER TABLE parent SET/RESET (partition_interval, retention, partition_precreate)` (stripping parent-only keys before child propagation; allowed in explicit txns); reject policy options on non-parents (`22023`). | Zero `server/`/`wire/` includes. |
| `src/execution/` | `src/execution/exec_context.hpp`, `src/execution/operators/partition_dml.cpp`, `src/execution/operators/partition_update.cpp` | Pass `txn_` into `GetPartitionDirectory(..., txn_)`, `GetTableById(..., CatalogReadContext{txn_})`, and `ExecCallbacks::ensure_auto_partition(parent_tid, key_vals, txn_)`. | Preserves strict `execution -> server/ddl` compile firewall via callback injection. |
| `src/server/` | **NEW** `src/server/partition_lifecycle_manager.{hpp,cpp}`; modify `src/server/resource_scheduler.{hpp,cpp}`, `src/server/database.{hpp,cpp}`, `src/server/session.cpp`, `src/server/concurrency_policy.hpp`, `src/server/guc_registry.cpp` | Implement `PartitionLifecycleManager` (autonomous on-demand creation with canonical MDL + `DowngradeAndCoGrant` + full inheritance, plus 3-phase background worker with `NOWAIT` MDL, incoming-FK & dependent-view guards, `PartitionClockFn`, `RunPartitionMaintenanceNow()`); inject `ensure_auto_partition` in `Session::BuildExecContext`; integrate `partition_maint_thread_` into `ResourceScheduler` & `Database`. | Forward-declare `LockManager`/`Transaction` in header to stay under 8%/20% fan-in limits; zero new `>2,500`-LOC TUs. |
| `tests/` | **NEW** `tests/unit/partition_interval_math_test.cpp`; **NEW** `tests/integration/partition_lifecycle_test.cpp`; update `tests/unit/partition_binder_test.cpp` | Exhaustive unit + integration + deadlock + concurrency + restart + ASan/TSan verification. | Zero `phase*` test names; strict unit-binary header isolation. |

---

## 5. Verification & Stage 1C Exit Gates

1. **Compile Firewall & Hygiene**: `python3 scripts/check_layer_deps.py` exit `0`, 0 errors, 0 SCCs, 0 new `>2,500`-LOC warnings, 0 `dynamic_cast<...>`, 0 new `thread_local`, 0 `-Wall -Wextra -Wpedantic` warnings on touched files.
2. **Unit Tests (`tests/unit/partition_interval_math_test.cpp`, `tests/unit/partition_binder_test.cpp`, `tests/unit/lock_manager_test.cpp`)**:
   - All bucket math cases: `DATE`/`TIMESTAMP`/`TIMESTAMPTZ` (fixed hours/days/weeks + calendar months/years + leap years + pre-2000 & BC dates), `INT4`/`INT8` (positive, zero, negative, `INT64_MIN` UBSan safety, `INT32_MAX`/`INT64_MAX` `22003` overflow), 63-byte truncation + hash stability, `IsPartitionExpiredByRetention` exact boundary precision (`upper == cutoff` expires, `upper > cutoff` retained, `DEFAULT`/`MAXVALUE` never expire).
   - `LockManager` unit tests for `delegating_owner_id` cross-owner FIFO deadlock detection (`A -> auto -> B -> A`), `OwnerHoldsConflictingMode` (covering both `fp_slots_` and `held_locks`), and `DowngradeAndCoGrant`.
   - Binder validation matrix: all `22023` error cases, `DEFAULT` mutual exclusion, `STRING`/`INTEGER` option forms, `SET`/`RESET`.
3. **Integration Tests (`tests/integration/partition_lifecycle_test.cpp`)**:
   - End-to-end on-demand auto-creation via `INSERT`, `COPY FROM`, `ON CONFLICT DO UPDATE` cross-partition move, and `UPDATE` cross-partition move (temporal & integer keys, inherited B-Tree/unique/sidecar indexes, outgoing FKs, `columnar_mode = 'replica'`).
   - Explicit `BEGIN ... COMMIT` + `REPEATABLE READ` RYOW (insert -> select -> insert 2nd auto-partition -> select -> update -> commit), `ROLLBACK` cleanup, `LOCK TABLE parent` self-deadlock fast-fail (`55000`), and concurrent `DROP TABLE parent` FIFO deadlock fast-fail (`40P01`, zero hang!).
   - Long parent name (`> 55` bytes) causing `child_name < parent_name` alphabetical ordering under concurrent `INSERT` + `DROP/ALTER TABLE parent` (proving zero AB-BA deadlock!).
   - Lookahead pre-creation (`auto_create_lookahead = 2` and `0`) via injectable `PartitionClockFn` + `RunPartitionMaintenanceNow()`.
   - TTL `retention` drop: exact `range_upper <= now() - retention`, `NOWAIT` skip under active `SELECT`, drop after `SELECT` releases, incoming-FK skip, dependent-view skip, `DeferredDropQueue` physical reclamation, `PlanCache` refresh, and `pg_class.reloptions`.
   - Online `ALTER TABLE parent SET/RESET (partition_interval, retention, partition_precreate)` (both autocommit and explicit txn, with existing children, verifying zero `40001` aborts on concurrent `REPEATABLE READ` writers).
   - Multi-threaded 16-writer midnight rollover + background lookahead + TTL drop stress test under **default**, **ASan+UBSan**, and **TSan** (0 data races, 0 leaks, 0 errors).
   - Restart / persistence test verifying `partition_policy` and `auto_created_partition` survive `Database::Close()` + `Database::Open()`.
