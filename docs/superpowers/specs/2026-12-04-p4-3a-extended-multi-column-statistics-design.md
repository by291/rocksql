# Phase 4.3a: Extended Multi-Column Statistics — Design Specification

**Date:** 2026-12-04  
**Milestone:** Optimizer v2 Roadmap — Phase 4.3a (Resolves B4-b cardinality independence gap; feeds 4.3b & 4.4b)  
**Status:** Hardened (Passed Independent `pro` Builder Check — Pending User Approval)

---

## 1. Intent & Why

RockSQL's Cost-Based Optimizer currently estimates single-column selectivity accurately via per-column `ColumnStats` (exact/extrapolated `ndv`, `null_frac`, top-100 `mcv`, and 100-bucket equi-depth `histogram_bounds`). However, across **multiple columns of the same table**, the optimizer still assumes **complete statistical independence**:

1. **Correlated Filter Under-Estimation**: `WHERE city = 'Shanghai' AND province = 'Shanghai'` multiplies `sel(city) * sel(province)` (e.g., `0.01 * 0.03 = 0.0003` instead of `0.01`), causing severe cardinality under-estimates (10x–1000x), premature `NestedLoopJoin` / `INLJ` selection, and inverted `HashJoin` build/probe choices in multi-way joins.
2. **Correlated `GROUP BY` / `DISTINCT` Over-Estimation**: `GROUP BY city, province` multiplies `ndv(city) * ndv(province)` (e.g., `300 * 30 = 9,000` instead of `300`), over-estimating downstream join inputs and memory pressure.
3. **Unannotated Multi-Predicate Decay**: Even when users have not explicitly declared extended statistics, multiplying 3+ predicates independently (`0.1 * 0.1 * 0.1 * 0.1 = 0.0001`) routinely collapses row estimates to `1.0` on real-world schemas with hidden correlations.

Phase 4.3a adds **PostgreSQL-compatible Extended Multi-Column Statistics** (`CREATE/DROP STATISTICS` supporting `ndistinct`, `dependencies`, and `mcv`), **row-level Vitter Algorithm R reservoir collection** inside `ANALYZE` / `AUTO-ANALYZE`, **live `pg_statistic_ext` & `pg_stats_ext` catalog views**, and a unified **MCV → Dependencies → Exponential Backoff** selectivity and multi-column NDV estimation pipeline shared across `SelectivityEstimator`, `IndexSelection`, `CostModel`, and `LogicalProperties`.

---

## 2. Goals, Non-Goals, Anti-Goals & Constraints

### Goals
- Support PostgreSQL-compatible SQL DDL:
  - `CREATE STATISTICS [IF NOT EXISTS] [[schema.]stat_name] [(kind [, ...])] ON col1, col2 [, ...] FROM [schema.]table_name`
  - `DROP STATISTICS [IF EXISTS] [schema.]stat_name [, ...] [CASCADE | RESTRICT]`
- Support all three PostgreSQL multi-column statistic kinds: `ndistinct`, `dependencies`, and `mcv` (defaulting to all three when `(kind, ...)` is omitted).
- Support full transactional DDL semantics (RYOW via `CatalogTxnOverlay`, `ROLLBACK`, `ROLLBACK TO SAVEPOINT`, deadlock-free MDL locking, crash-safe JSON persistence, and Plan Cache invalidation).
- Collect all extended statistics in the **same single MVCC snapshot scan** inside `AnalyzeSingleTable` (used by both manual `ANALYZE` and background `AUTO-ANALYZE`) using bounded-memory row-level Vitter Algorithm R reservoir sampling (`<= 30,000` rows).
- Upgrade `pg_catalog.pg_statistic_ext` from an empty stub to a live virtual table and add `pg_catalog.pg_stats_ext` for SQL inspection of collected multi-column summaries.
- Integrate extended statistics and exponential-backoff fallback cleanly into:
  - `SelectivityEstimator` (`EstimateAndConjunctsSelectivityLogical`, `EstimateAndConjunctsSelectivityPhysical`, `EstimateSingleRangeSelectivity`)
  - `LogicalProperties` (`LogicalAggregate` `GROUP BY` / `GROUPING SETS` and `LogicalDistinct` cardinality)
- Expose `enable_extended_stats` and `enable_exponential_backoff` session GUCs inside `OptimizerConfig` (included in Plan Cache invalidation fingerprints).

### Non-Goals
- **Expression statistics** (`CREATE STATISTICS s ON lower(a), (a + b) FROM t`): explicitly deferred; parser/binder cleanly reject expression elements with `0A000 FEATURE_NOT_SUPPORTED`.
- **`ALTER STATISTICS ... SET STATISTICS / RENAME TO / SET SCHEMA`**: deferred; `ALTER STATISTICS` is rejected cleanly with `0A000 FEATURE_NOT_SUPPORTED`.
- **Multi-table join statistics** (e.g., cross-table MCVs or FK-PK join cardinality): FK-PK join cardinality is Phase 4.3b.
- **Automatic statistics creation** (auto-detecting correlated column pairs without `CREATE STATISTICS`): out of scope; exponential backoff covers unannotated tables.

### Anti-Goals
- **Zero extra I/O pass in `ANALYZE`**: extended statistics MUST NOT scan the table a second time.
- **Zero extra Catalog lock acquisitions during `SelectivityEstimator` / `LogicalProperties` evaluation**: collected `ExtendedStatData` rides inside `TableStats` already carried by `ColumnStatSource::table_stats`.
- **Zero MVCC or transactional DDL leaks**: uncommitted `CREATE/DROP STATISTICS` MUST NOT become visible to concurrent sessions; rolled-back `DROP STATISTICS` MUST NOT destroy persisted `ExtendedStatData`; `DROP TABLE`, `ALTER TABLE DROP COLUMN`, `DROP SCHEMA`, and `ALTER SCHEMA RENAME TO` MUST leave zero orphan metadata or dangling name-index entries.
- **Zero regression in single-column selectivity or existing CBO tests**: single-column predicates and already-merged same-column range bounds (`a >= 10 AND a < 20`) MUST NOT be altered by exponential backoff.

### Hard Constraints
- Zero new external dependencies (`vcpkg.json` untouched).
- Zero compiler warnings under `-Wall -Wextra -Wpedantic` (C++20).
- Acyclic module layering preserved: `catalog` does not depend on `optimizer` or `server`; `optimizer` reads `TableCatalogEntry` / `TableStats` only through `catalog`.
- Backward-compatible JSON codecs in `catalog_codec.cpp` (existing `cf_meta` records without `"extended_stats"` deserialize cleanly with empty vectors).

---

## 3. Approaches Considered

### Approach A (Selected): Table-Embedded Definitions + `TableStats`-Embedded Payloads (Column-Only Multi-Column Stats)
- **Catalog & Storage**: Store `std::vector<ExtendedStatDef>` inside `TableCatalogEntry` (`cf_meta["table:<id>"]`) backed by a schema-scoped secondary name map `Catalog::ext_stats_by_name_` (`(schema, stat_name) -> {table_id, stat_id}`) synchronized with `CatalogTxnOverlay`, and store collected `std::vector<ExtendedStatData>` inside `TableStats` (`cf_meta["stats:<table_id>"]`).
- **Pros**:
  - Automatically inherits atomic `TableStats` persistence, `GetTableStatsVersion(table_id)` Prepared Plan Cache invalidation, `ClearTableStatsInTxn`, and `ColumnStatSource::table_stats` propagation across `LogicalProperties`, `SelectivityEstimator`, `CostModel`, and `IndexSelection` with zero extra Catalog lookups during optimization.
  - Naturally synchronizes `DROP TABLE`, `ALTER TABLE DROP COLUMN`, `ALTER COLUMN TYPE`, and transactional savepoints via existing `StageTableMutationInTxn`.
- **Trade-offs**:
  - `CREATE/DROP STATISTICS` stages a table metadata mutation (acquiring `EXCLUSIVE` MDL on the target table — consistent with PostgreSQL's catalog synchronization and zero-race visibility). Because typical tables have 0–5 extended statistics objects, table metadata JSON growth is negligible.

### Approach B (Rejected): Standalone First-Class Catalog Objects (`cf_meta["stat_ext:<id>"]` + `cf_meta["stat_ext_data:<id>"]`)
- Separate RocksDB key namespaces, overlay maps, version counters, and Catalog lookup APIs for extended statistics definitions and payloads.
- **Why Rejected**: Duplicates transactional DDL overlay, savepoint undo, `DROP TABLE`/`DROP COLUMN`/`DROP SCHEMA` cascade sync, and Plan Cache version tracking infrastructure, and forces extra `Catalog` lock lookups inside hot `SelectivityEstimator` / `LogicalProperties` paths — high complexity with negligible benefit for multi-column statistics.

---

## 4. Detailed Architecture & Semantics

### 4.1 SQL Grammar, AST & Binding

#### Parser (`src/parser/ast.hpp`, `src/parser/parse_ddl.cpp`, `src/parser/parse_stmt.cpp`)
`libpg_query` already provides `PG_QUERY__NODE__CREATE_STATS_STMT` (`PgQuery__CreateStatsStmt`, `PgQuery__StatsElem`) and `PG_QUERY__OBJECT_TYPE__OBJECT_STATISTIC_EXT` inside `PgQuery__DropStmt`.

Add two AST nodes:
- `ast::StmtKind::CREATE_STATISTICS` -> `ast::CreateStatisticsStmt`:
  - `std::string schema_name` (empty if unqualified or anonymous)
  - `std::string stat_name` (empty if anonymous `CREATE STATISTICS ON a, b FROM t`)
  - `bool if_not_exists = false`
  - `std::vector<std::string> stat_types` (lowercased kind strings; empty means all three)
  - `std::vector<std::string> column_names` (simple column references from `StatsElem.name`; if any `StatsElem.expr != nullptr` or `StatsElem.name` is empty, reject with `0A000 FEATURE_NOT_SUPPORTED`: `"extended statistics on expressions are not supported"`)
  - `std::string table_schema`
  - `std::string table_name` (if `n_relations != 1`, reject with `0A000` / `42601`)
- `ast::StmtKind::DROP_STATISTICS` -> `ast::DropStatisticsStmt`:
  - `std::vector<ast::TableRef> targets` (`schema_name`, `table_name` holding `stat_name` — matching `DropViewStmt` / `DropTypeStmt`)
  - `bool if_exists = false`
  - `bool cascade = false`

#### Binder (`src/binder/bound_stmt.hpp`, `src/binder/binder.cpp`)
Add `BoundStmtKind::CREATE_STATISTICS` (`BoundCreateStatistics`) and `BoundStmtKind::DROP_STATISTICS` (`BoundDropStatistics`):

- **`BindCreateStatistics` Validation Rules**:
  1. **Target table resolution**: Resolve `(table_schema, table_name)` via `search_path`. Reject `pg_catalog` (`42501 INSUFFICIENT_PRIVILEGE`), views (`42809 WRONG_OBJECT_TYPE`), and missing relations (`42P01 UNDEFINED_TABLE`).
  2. **Statistics schema & name**:
     - If `stat_name` is explicitly given: resolve `schema_name` via `ResolveCreationSchema(schema_name)` (reject `pg_catalog` with `42501`, verify schema exists with `3F000 INVALID_SCHEMA_NAME`).
     - If `stat_name` is omitted (anonymous `CREATE STATISTICS ON c1, c2 FROM t`): place in the **target table's schema** and synthesize PostgreSQL-style base name `<table_name>_<col1>_<col2>[_...]_stat` (truncated cleanly to `<= 63` bytes before suffixing `_1`, `_2`, ... if already taken in that schema).
  3. **Statistics kinds**:
     - Empty `stat_types` -> `ExtendedStatKind::ALL` (`NDISTINCT | DEPENDENCIES | MCV`).
     - Otherwise parse each lowercased kind: `"ndistinct"` -> `NDISTINCT`, `"dependencies"` -> `DEPENDENCIES`, `"mcv"` -> `MCV`; unknown kind -> `22023 INVALID_PARAMETER_VALUE` (`unrecognized statistics kind "..."`). Duplicates are deduplicated silently (matching PostgreSQL).
  4. **Column validation**:
     - Reject `< 2` columns with `42601` / `0A000` (`"extended statistics require at least 2 columns"`).
     - Reject `> kMaxExtendedStatColumns` (`8`) columns with `54011 TOO_MANY_COLUMNS` (`"cannot have more than 8 columns in statistics"` — exact PostgreSQL limit `STATS_MAX_DIMENSIONS`).
     - Resolve each column name on the target table; reject missing columns or hidden `_rowid` with `42703 UNDEFINED_COLUMN`.
     - Reject duplicate columns (`ON a, a`) with `42701 DUPLICATE_COLUMN`.
     - Canonicalize `col_ids` by sorting `ColumnDef::col_id` ascending (`std::sort`).
- **`BindDropStatistics` Validation Rules**:
  - For each target `(schema_name, stat_name)`:
    - If `schema_name == "pg_catalog"`, reject with `42501` (or no-op under `IF EXISTS`? Match `DROP VIEW`/`DROP INDEX`: reject explicit `pg_catalog` with `42501` unless missing).
    - Resolve unqualified `stat_name` across `search_path` using `Catalog::ResolveExtendedStat(schema_name, stat_name)` (overlay-aware). If not found and `!if_exists`, return `42704 UNDEFINED_OBJECT` (`statistics object "..." does not exist`).

---

### 4.2 Catalog Data Model, Persistence, Transactional Overlay & MDL

#### Persistent Metadata (`src/catalog/catalog_types.hpp`)
```cpp
inline constexpr size_t kMaxExtendedStatColumns = 8;
inline constexpr size_t kMaxMultiColMcvEntries = 100;
inline constexpr size_t kMaxDependencyDeterminantCols = 4;
inline constexpr size_t kMaxDependencyEntries = 256;
inline constexpr double kMinDependencyDegree = 0.01;

enum ExtendedStatKind : uint8_t {
  kExtStatNone         = 0,
  kExtStatNdistinct    = 1 << 0,
  kExtStatDependencies = 1 << 1,
  kExtStatMcv          = 1 << 2,
  kExtStatAll          = kExtStatNdistinct | kExtStatDependencies | kExtStatMcv,
};

struct ExtendedStatDef {
  uint32_t stat_id = 0;                 // Global monotonic ID from `next_stat_id_`
  std::string schema_name = "public";   // Schema owning the statistics name
  std::string stat_name;                // Unique within `schema_name`
  std::vector<uint32_t> col_ids;        // Sorted ascending persistent `ColumnDef::col_id`s (2..8)
  uint8_t kinds = kExtStatAll;          // Bitmask of `ExtendedStatKind`

  bool operator==(const ExtendedStatDef&) const = default;
};
```
Attach `std::vector<ExtendedStatDef> extended_stats;` to `TableCatalogEntry`.

#### Persistent Collected Statistics (`src/catalog/catalog_types.hpp`)
```cpp
struct NdistinctEntry {
  std::vector<uint32_t> col_ids;  // Sorted ascending subset of `ExtendedStatDef::col_ids` (`|S| >= 2`)
  uint64_t ndv = 0;               // Estimated distinct non-NULL tuple count (`>= 1` when rows > 0)

  bool operator==(const NdistinctEntry&) const = default;
};

struct DependencyEntry {
  std::vector<uint32_t> det_col_ids;  // Sorted ascending determinant `col_id`s (`1 <= |A| <= 4`)
  uint32_t dep_col_id = 0;            // Dependent `col_id` (`dep_col_id` not in `det_col_ids`)
  double degree = 0.0;                // Strength in `(0.0, 1.0]`

  bool operator==(const DependencyEntry&) const = default;
};

struct MultiColMcvEntry {
  // Values aligned 1-to-1 with `ExtendedStatData::col_ids` (may contain SQL NULL).
  std::vector<Value> values;
  // Estimated fraction of ALL table rows matching this exact tuple (`(0.0, 1.0]`).
  double freq = 0.0;
  // Independent product of single-column frequencies for this tuple (`[0.0, 1.0]`).
  double base_freq = 0.0;

  bool operator==(const MultiColMcvEntry&) const = default;
};

struct ExtendedStatData {
  uint32_t stat_id = 0;
  std::vector<uint32_t> col_ids;  // Sorted ascending `col_id`s matching `ExtendedStatDef`
  std::vector<NdistinctEntry> ndistinct;
  std::vector<DependencyEntry> dependencies;
  std::vector<MultiColMcvEntry> mcv;

  bool operator==(const ExtendedStatData&) const = default;
};
```
Attach `std::vector<ExtendedStatData> extended_stats;` to `TableStats`.

#### Catalog Namespace, Transactional Overlay & Savepoint Semantics (`src/catalog/catalog.{hpp,cpp}`, `src/catalog/catalog_txn_overlay.cpp`)
- **Global Monotonic Allocator**: Add `next_stat_id_` (initialized to `1`), `persisted_next_stat_id_`, RocksDB key `cf_meta["next_stat_id"]`, and `CatalogTxnOverlay::min_next_stat_id` (mirroring `next_index_id_`). On `Catalog::Load()`, initialize `next_stat_id_` to `max(persisted_next_stat_id, max(stat_id across all loaded tables) + 1)`.
- **Secondary Name Index**: Maintain `ext_stats_by_name_` (`std::unordered_map<std::string, std::pair<uint32_t /*table_id*/, uint32_t /*stat_id*/>>` keyed by `schema_name + '\0' + stat_name`).
  - Inside `CatalogTxnOverlay`, mirror `created_ext_stats` / `dropped_ext_stats` (or derive overlay visibility directly by tracking `std::unordered_map<std::string, std::optional<std::pair<uint32_t, uint32_t>>> ext_stats_by_name` with savepoint undo stack entries, identical to `indexes_by_name`!).
  - Public overlay-aware Catalog APIs:
    - `Result<uint32_t> CreateExtendedStatInTxn(const CreateExtendedStatRequest& req, uint64_t txn_id, size_t savepoint_depth)`
    - `Status DropExtendedStatInTxn(std::string_view schema_name, std::string_view stat_name, bool if_exists, uint64_t txn_id, size_t savepoint_depth)`
    - `Result<ResolvedExtendedStat> GetExtendedStat(std::string_view schema_name, std::string_view stat_name) const` (returns `{table_id, ExtendedStatDef}`; supports `search_path` resolution when `schema_name` is empty via `ResolveExtendedStat`)
    - `std::vector<ResolvedExtendedStat> ListExtendedStats() const` (overlay-aware, deterministic order by `stat_id`, used by `pg_statistic_ext` & `pg_stats_ext`).
- **TableStats Sync on `DROP STATISTICS` & RYOW Invariant (Zero Disk I/O in `ApplyTxnOverlayCommit`)**:
  - `TxnManager::ExecuteBarrierDdlCommit` writes ONE atomic WAL `WriteBatch` and releases commit leadership strictly before `Catalog::ApplyTxnOverlayCommit` runs as pure in-memory publication. Therefore, `DropExtendedStatInTxn` MUST NOT perform disk I/O inside `ApplyTxnOverlayCommit` and MUST NOT emit a `stats:<tid>` `meta_puts` that could race with `meta_deletes(StatsMetaKey(tid))` in a combined `TRUNCATE` / `DROP COLUMN` + `DROP STATISTICS` transaction.
  - Instead:
    1. `DropExtendedStatInTxn` removes `ExtendedStatDef` from the overlay's `TableCatalogEntry` and records the dropped `stat_id` (or relies on the overlay's updated `TableCatalogEntry::extended_stats` diff).
    2. On commit, `Catalog::ApplyTxnOverlayCommit` performs pure in-memory pruning of any `ExtendedStatData` whose `stat_id` is no longer present in the committed `TableCatalogEntry::extended_stats` from `stats_by_table_id_[tid].extended_stats`, and bumps `stats_versions_[tid]` (whenever `tid` was not deleted or cleared). On crash/restart reload or the next `ANALYZE`, `ValidateAndNormalizeTableStats` (§5) lazily drops any persisted orphan `stat_id` from `cf_meta["stats:<tid>"]`.
    3. During optimization, `BuildScanColumnSources` and `EstimateSingleRangeSelectivity` filter `TableStats::extended_stats` against the visible `TableCatalogEntry::extended_stats` so uncommitted `DROP STATISTICS` takes immediate RYOW effect inside its own transaction, concurrent sessions remain unaffected, and `ROLLBACK` / `ROLLBACK TO SAVEPOINT` restores the dropped stat with its collected `ExtendedStatData` completely intact!
    4. **RYOW Fix for `Catalog::GetTableStats`**: Update `Catalog::GetTableStats(uint32_t table_id)` to also return `std::nullopt` when the active transaction's `CatalogTxnOverlay` has `cleared_stats_table_ids.contains(table_id)`. This guarantees uncommitted `TRUNCATE` or `ALTER TABLE ALTER COLUMN TYPE` immediately hides stale `TableStats` (preventing pre-alter `MultiColMcvEntry` values with mismatched column types from being observed by subsequent `SELECT` / `EXPLAIN` / `pg_stats_ext` inside the same transaction).
  - `CreateExtendedStatInTxn` does NOT set `row_layout_rewritten` and does NOT set `clear_stats` (existing single-column stats remain intact; the new extended stat simply has no `ExtendedStatData` entry yet until the next `ANALYZE`).
  - Both `CreateExtendedStatInTxn` and `DropExtendedStatInTxn` mutate the table overlay, so commit bumps `ddl_epoch_` (and `DropExtendedStatInTxn` commit also bumps `stats_versions_[tid]`), guaranteeing Prepared Generic Plan Cache invalidation.
- **Cascade & Lifecycle Matrix**:
  - `DROP TABLE t`: removes all `t->extended_stats` keys from `ext_stats_by_name_` (overlay + commit) and clears `TableStats` via existing `ClearTableStatsInTxn`.
  - `ALTER TABLE t DROP COLUMN c`: removes any `ExtendedStatDef` whose `col_ids` contains `drop_col_id` (matching PG `DEPENDENCY_AUTO` — succeeds under both `RESTRICT` and `CASCADE`), removes their keys from `ext_stats_by_name_` via `StageTableMutationInTxn` overlay diff, and clears `TableStats` (`flags.clear_stats = true`).
  - `ALTER TABLE t ALTER COLUMN c TYPE ...`: keeps `ExtendedStatDef` intact (`col_id` preserved), clears `TableStats` (`flags.clear_stats = true`) so stale typed `MultiColMcvEntry` values are discarded until next `ANALYZE`.
  - `ALTER TABLE t RENAME TO t2`: keeps `ExtendedStatDef` intact (`stat_id`, `schema_name`, `stat_name` preserved, matching PG).
  - `DROP SCHEMA s RESTRICT`: fails with `2BP01 DEPENDENT_OBJECTS_STILL_EXIST` if any table (in ANY schema) contains an `ExtendedStatDef` with `stat.schema_name == s`.
  - `DROP SCHEMA s CASCADE`: strips any `ExtendedStatDef` with `stat.schema_name == s` from external surviving tables (locking those tables via `AcquireClosureMdl`), updates `ext_stats_by_name_`, and drops tables/schema.
  - `ALTER SCHEMA old RENAME TO new`: rewrites `stat.schema_name` from `old` to `new` on every table (including cross-schema tables!) holding an extended stat in `old`, and re-keys `ext_stats_by_name_`.

#### MDL Locking (`src/server/mdl_extractor.{hpp,cpp}`, `src/server/session_mdl.cpp`)
- Extend `MdlObjectDomain` with `STATISTIC = 5` so global canonical lock order is strictly:
  `SCHEMA (0) < TABLE (1) < INDEX (2) < SEQUENCE (3) < TYPE (4) < STATISTIC (5)`.
- Add `EncodeStatisticMdlKey(schema, stat_name)` in `session_mdl.cpp`.
- **`CREATE STATISTICS` (Named & Anonymous — Zero TOCTOU, Zero MDL in `Catalog`)**:
  - **Named (`!stat_name.empty()`)**: `MdlExtractor` emits `(SCHEMA, stat_schema, SHARE)`, `(SCHEMA, tbl_schema, SHARE)`, `(TABLE, tbl_schema, tbl_name, EXCLUSIVE)`, and `(STATISTIC, stat_schema, stat_name, EXCLUSIVE)`.
  - **Anonymous (`stat_name.empty()`)**: `Session::AcquireStatementMdl` uses `AcquireClosureMdl` (mirroring `AcquireDropIndexMdl` in `session_mdl.cpp`) with a shared deterministic helper `SynthesizeAnonymousStatName(cat, tbl_schema, tbl_name, col_names)` (`<table>_<c1>_<c2>_stat`, suffixing `_1`, `_2`, ... truncated to `<= 63` bytes). Inside `AcquireClosureMdl`'s peek-lock-verify loop, it picks the first unused candidate name and locks `(SCHEMA, tbl_schema, SHARE) < (TABLE, tbl_schema, tbl_name, EXCLUSIVE) < (STATISTIC, tbl_schema, chosen_name, EXCLUSIVE)`. If a concurrent DDL grabs `chosen_name` before lock grant, the verify pass observes the collision and retries cleanly with the next suffix. `Binder::BindCreateStatistics` then resolves the exact same first-unused name deterministically under the already-held `TABLE EX` + `STATISTIC EX` locks (preserving the `Catalog`-never-acquires-MDL invariant with zero TOCTOU and zero spurious `42710` errors).
- **`DROP STATISTICS`**: use `AcquireClosureMdl` (mirroring `AcquireDropIndexMdl` in `session_mdl.cpp`) to resolve each target's `(stat_schema, stat_name)` -> owning `(tbl_schema, tbl_name)` in a loop until the lock target set stabilizes, acquiring `(SCHEMA, SHARE) < (TABLE, EXCLUSIVE) < (STATISTIC, EXCLUSIVE)` in strict canonical order with zero AB-BA deadlock risk!
- **`DROP SCHEMA` / `ALTER SCHEMA`**: extend their existing `AcquireClosureMdl` callbacks to also lock any external table holding an `ExtendedStatDef` in the dropped/renamed schema (`TABLE EXCLUSIVE`) plus `(STATISTIC, EXCLUSIVE)` so cross-schema statistics objects are race-free.
- **`DROP TABLE` / `ALTER TABLE DROP COLUMN`**: extend `AcquireDropTableMdl` / `ALTER TABLE` MDL closure to lock any `ExtendedStatDef`s on the table (`STATISTIC EXCLUSIVE` after `TABLE EXCLUSIVE`).

---

### 4.3 Live `pg_catalog` Views (`pg_statistic_ext` & `pg_stats_ext`)

1. **`pg_catalog.pg_statistic_ext`** (promoted from `empty_views.cpp` to `live_tables.cpp`):
   - `oid` (`INT8`): `PgStatisticExtOid(stat_id) = 1'500'000'000LL + stat_id`
   - `stxrelid` (`INT8`): `PgTableOid(table_id)`
   - `stxname` (`TEXT`): `stat.stat_name`
   - `stxnamespace` (`INT8`): `ResolveNamespaceOid(catalog, stat.schema_name)`
   - `stxowner` (`INT8`): `kDefaultOwnerOid` (`10`)
   - `stxstattarget` (`INT4`): `-1`
   - `stxkind` (`TEXT`): PG array text sorted alphabetically by code (`'d'` = `ndistinct`, `'f'` = `dependencies`, `'m'` = `mcv`, e.g. `"{d,f,m}"`)
   - `stxkeys` (`TEXT`): space-separated 1-based user column `attnum`s (`col_idx + 1`) sorted ascending (e.g. `"2 3"`).
2. **`pg_catalog.pg_stats_ext`** (new live view in `live_tables.cpp` for SQL inspection & E2E verification):
   - `schemaname` (`TEXT`): table's schema name
   - `tablename` (`TEXT`): table name
   - `statistics_schemaname` (`TEXT`): `stat.schema_name`
   - `statistics_name` (`TEXT`): `stat.stat_name`
   - `attnames` (`TEXT`): `{col1,col2,...}`
   - `kinds` (`TEXT`): `{ndistinct,dependencies,mcv}`
   - `n_distinct` (`TEXT`, nullable): PG JSON-like map e.g. `{"2, 3": 50}` (NULL if not yet analyzed or `ndistinct` not requested)
   - `dependencies` (`TEXT`, nullable): PG JSON-like map e.g. `{"2 => 3": 1.000000}` (NULL if not yet analyzed or `dependencies` not requested)
   - `most_common_vals` (`TEXT`, nullable): formatted tuple summary (NULL if not yet analyzed or `mcv` empty)
   - `most_common_freqs` (`TEXT`, nullable): `{0.250000,...}` (NULL if empty)
   - `most_common_base_freqs` (`TEXT`, nullable): `{0.062500,...}` (NULL if empty)

---

### 4.4 Reservoir Collection in `AnalyzeSingleTable` (`src/server/stats_analyzer.cpp`)

Collection runs in the **exact same single MVCC snapshot scan** alongside per-column statistics:

1. **Row-Level Reservoir Sampling (Zero Overhead When No Extended Stats Exist)**:
   - If `table.extended_stats.empty()`, skip row-level sampling completely (0 bytes, 0 cycles overhead).
   - Otherwise, compute the sorted union `ext_col_indices` of all user column indices referenced by any `ExtendedStatDef` on `table` (mapping each `col_id` via `table.FindColumnIndexById`).
   - Maintain a deterministic Vitter Algorithm R reservoir (`std::mt19937_64` seeded with `table.table_id ^ 0x4558545354415453ULL`) of at most `kAnalyzeSampleRows = 30,000` projected rows `RowSample { std::vector<Value> vals; std::vector<uint8_t> eligible; }` (indexed 0..`ext_col_indices.size()-1`).
   - For each live row visited during the scan (`row_count` incremented):
     - If `row_sample.size() < kAnalyzeSampleRows`, append projected values; else sample `slot = rng() % row_count` and replace `row_sample[slot]` if `slot < kAnalyzeSampleRows`.
     - For each projected column value: if `val.IsNull()`, store `Value::Null(col_type)` with `eligible = 1`; else if `IsEligibleForValueSummary(val)`, store `val` with `eligible = 1`; else store `Value::Null(col_type)` with `eligible = 0` (oversized varlen > 1024B or `ARRAY`/`STRUCT` — excluded only from stats referencing that column!).
2. **Computing `ndistinct` (`kExtStatNdistinct`)**:
   - Let `k = stat.col_ids.size()` (`2 <= k <= 8`). Enumerate all subsets `S` of `{0..k-1}` with `2 <= |S| <= k` (`<= 247` subsets).
   - For each subset `S`, scan `row_sample`: keep rows where every column in `S` is `eligible == 1` and `!val.IsNull()`. Encode the tuple by concatenating canonical `KeyCodec::EncodeValueAsc(val, &key)` (already self-delimiting and nullability-prefixed across all scalar types, so concatenation is injective and collision-free).
   - Count `n = non_null_sample_rows`, `d = distinct_tuples_in_sample`, `f1 = singleton_tuples_in_sample` (`count == 1`).
   - If `n == 0`: omit or emit `ndv = 0` (omit when `n == 0`).
   - If `row_sample.size() == row_count` (exact full-table sample): `ndv = d`.
   - Else apply PostgreSQL's Haas-Stokes / Chao estimator (`src/backend/statistics/mvdistinct.c`):
     - `N = max(1.0, round(static_cast<double>(row_count) * (static_cast<double>(n) / static_cast<double>(row_sample.size()))))`
     - `denom = N - f1 + f1 * (N / n)`
     - `est = (denom > 0.0) ? (d * N / denom) : static_cast<double>(d)`
     - `ndv = clamp(llround(est), d, llround(N))`
   - Store `NdistinctEntry{subset_col_ids, ndv}` sorted deterministically by `(subset.size(), subset_col_ids)`.
3. **Computing `dependencies` (`kExtStatDependencies`)**:
   - Enumerate all pairs `(A, b)` where `A ⊂ {0..k-1}`, `1 <= |A| <= min(k - 1, kMaxDependencyDeterminantCols)` (where `kMaxDependencyDeterminantCols = 4`), and `b ∈ {0..k-1} \ A`.
   - For each `(A, b)`:
     - Collect all sample rows where every column in `A ∪ {b}` has `eligible == 1` and `!val.IsNull()`. Let `n_valid` be the count; if `n_valid < 2`, skip.
     - Group rows by canonical encoded key of `A`. For each group `g`:
       - If `g.size() < 2`, it contributes `0` supporting rows (singletons provide zero evidence of `A -> b`, preventing spurious `degree = 1.0` between independent unique columns).
       - If `g.size() >= 2` and all rows in `g` share the exact same canonical encoded value of `b`, add `g.size()` to `n_supporting` (exact PostgreSQL `dependency_degree` algorithm).
     - `degree = static_cast<double>(n_supporting) / static_cast<double>(n_valid)`.
     - Retain entries with `degree >= kMinDependencyDegree` (`0.01`). Sort by descending `degree`, tie-broken by `(det_col_ids.size(), det_col_ids, dep_col_id)`, and cap at `kMaxDependencyEntries = 256`.
4. **Computing `mcv` (`kExtStatMcv`)**:
   - Filter `row_sample` to rows where every column in `stat.col_ids` has `eligible == 1` (preserving SQL `NULL` values!). Let `n_elig` be the count; if `n_elig == 0`, emit empty `mcv`.
   - Build canonical tuple key per row by concatenating `KeyCodec::EncodeValueAsc(val, &key)` across all `k` columns (which natively encodes the 1-byte nullability prefix `kNullMarker`/`kNonNullMarker` + self-delimiting canonical payload for every scalar type, preserving SQL `NULL` tuples cleanly).
   - Count tuple frequencies (`grouped` entries). Apply the same two-tier qualification rule as single-column `BuildMcvAndHistogram`:
     - **Case A (Low-cardinality exact discrete domain)**: if `any_duplicate && grouped.size() <= kMaxMultiColMcvEntries`: retain all entries.
     - **Case B (General skewed domain)**: retain entries with `count >= 2 && count > 1.25 * avg_count`, sorted by descending `count` then canonical key, capped at `kMaxMultiColMcvEntries = 100`.
   - For each retained tuple `t`:
     - `freq = static_cast<double>(t.count) / static_cast<double>(n_elig)`
     - `base_freq = prod_{j=0..k-1} SingleColumnTupleElemFreq(col_stats[j], col_type[j], t.values[j], row_count)` where `NULL` uses `cs.null_frac` and non-NULL uses `EstimateColumnEqualitySelectivity(cs, col_type, val, row_count)`.
   - Normalize `freq` sum cleanly so `sum(mcv.freq) <= 1.0`.

---

### 4.5 Selectivity Estimation & Exponential Backoff (`src/optimizer/selectivity_estimator.cpp`)

#### Configuration & GUCs (`src/optimizer/optimizer_context.hpp`, `src/server/session_guc.cpp`)
Add two boolean flags to `OptimizerConfig` (included in `operator==` for Plan Cache invalidation):
- `bool enable_extended_stats = true;` (session GUC `enable_extended_stats`)
- `bool enable_exponential_backoff = true;` (session GUC `enable_exponential_backoff`)

Thread a lightweight `SelectivityConfig { bool enable_extended_stats = true; bool enable_exponential_backoff = true; }` (defaulting to both `true`) from `OptimizerContext::config` into `CostModel` / `LogicalPropertyDeriver` / `SelectivityEstimator` (keeping backward-compatible default parameters on existing `CostModel` / `SelectivityEstimator` helper signatures).

#### `ColumnStatSource` Identity & Self-Join / Outer-Join Safety (`src/optimizer/cost_model.hpp`)
Add three lightweight identity fields to `ColumnStatSource` (populated by `BuildScanColumnSources` and preserved through `ProjectColumnStatSource`):
- `uint64_t scan_instance_id = 0;` — unique per table scan occurrence:
  - **Logical plans** (`LogicalGet` / `LogicalIndexScan`): set to `node.table_index` (already globally unique per scan in a query, separating `t t1 JOIN t t2` cleanly).
  - **Physical plans** (`ResolvePhysicalColumnSourcesImpl`): thread a local monotonic `uint64_t* next_scan_instance_id` counter through the recursive resolution so each `PhysicalSeqScanNode` / `PhysicalIndexScanNode` leaf receives a distinct `++(*next_scan_instance_id)`.
- `uint32_t table_id = 0;`
- `uint32_t col_id = 0;`

**Self-Join, Outer-Join & Set-Op Isolation Invariants**:
1. Both multi-column selectivity estimation (`EstimateAndConjunctsSelectivityT`) and multi-column distinct estimation (`EstimateMultiColDistinctRowsT`) partition columns strictly by `(scan_instance_id, table_id)` (skipping entries with `scan_instance_id == 0 || table_id == 0`). Thus a self-join `t t1 JOIN t t2` NEVER mixes `t1` and `t2` columns inside MCV / dependencies / backoff / `ndistinct` and NEVER collides `t1.a = 1 AND t2.a = 2`.
2. When a child flows through the **nullable side** of a `LEFT` / `RIGHT` / `FULL` outer join (in `LogicalPropertyDeriver::ComputeNode(JOIN)` and `ResolvePhysicalColumnSourcesImpl(HASH_JOIN / MERGE_JOIN / NESTED_LOOP_JOIN / INDEX_NESTED_LOOP_JOIN)`), alongside existing `ClearPinnedConstants*`, clear `scan_instance_id = 0` on nullable-side `ColumnStatSource`s. NULL-padding injects synthetic `(NULL, NULL, ...)` rows not represented in base-table `ExtendedStatData`, so clearing `scan_instance_id` safely disables single-table extended stats / backoff on NULL-padded columns while preserving single-column `col_stats`.
3. Across `UNION` / `SET_OP` / `RECURSIVE_UNION` boundaries, `scan_instance_id` is reset to `0`.
4. **RYOW Filtering of `ExtendedStatData`**: When `BuildScanColumnSources(table, projected_col_indices, catalog)` (and `EstimateSingleRangeSelectivity`) fetches `tbl_stats = catalog->GetTableStats(table.table_id)`, it immediately filters `tbl_stats->extended_stats` in-place to keep ONLY entries whose `stat_id` exists in `table.extended_stats`. Result: zero extra heap sets per column and 100% RYOW accuracy for uncommitted `DROP STATISTICS`.

#### Unified Multi-Column AND-Conjunct Pipeline (`EstimateAndConjunctsSelectivityT`)
Given AND-conjuncts `conjuncts`, `col_sources`, and `SelectivityConfig cfg`:
1. **Same-Column Range Merging (Preserved Unchanged)**:
   - First extract single-column range bounds (`<`, `<=`, `>`, `>=`) per column key `K` into `ColumnIntervalAccum` (preserving contradictory-range `0.0` short-circuit and tight `[low, high]` interval estimation).
   - Keep track of the raw range conjuncts per `(scan_instance_id, table_id, col_id)` so multi-column MCV evaluation can ALSO test range predicates (`a = 1 AND b > 10`) directly against MCV tuples!
2. **Per-Scan-Instance Partitioning & Split `IndexScan` + Residual `Filter` Conditioning**:
   - Classify each conjunct by whether all its referenced columns belong to a single `(scan_instance_id, table_id)` (`scan_instance_id != 0 && table_id != 0`).
   - Predicates referencing 0 scan instances (constants) or `>= 2` scan instances (cross-table or self-join predicates like `t1.a = t2.a`) are multiplied independently as before (never altered by single-table exponential backoff).
   - **Conditional Selectivity on Sibling `pinned_constant`s**: When an upstream single-column `IndexScan` (e.g. `INDEX(city)`) absorbed `city = 'Shanghai'` and left `province = 'Shanghai'` in a residual `Filter` above it, `ApplyIndexSpecPinnedConstants` already recorded `pinned_constant = 'Shanghai'` on `city`'s `ColumnStatSource`. For each `(scan_instance_id, table_id)` group touched by the filter, inspect `col_sources` for sibling columns sharing the exact same `(scan_instance_id, table_id)` whose `pinned_constant.has_value()` and that are NOT directly constrained in this filter (`sibling_pinned`).
     - If `sibling_pinned` is non-empty, treat `sibling_pinned` as **already-applied prior equalities** `P` when computing conditional selectivity `P(residual | P)` across Stages 1–3:
       - **Stage 1 (MCV)**: If an MCV stat covers `>= 2` columns across `(P ∪ residual)` with `>= 1` column in `P` and `>= 1` in `residual`, compute `sel_joint = mcv_sel(P_matched ∪ residual_matched)` and `sel_prior = mcv_sel(P_matched)` from the SAME MCV stat, yielding conditional `clamp(sel_joint / sel_prior, 0.0, 1.0)` (or `0.0` if `sel_prior == 0.0`) without re-multiplying `sel_prior`!
       - **Stage 2 (Dependencies)**: Include `P` columns in the `eq_determinants` set (without multiplying by their prior `s[p]`) so `city -> province` (`degree = 1.0`) yields conditional `P(province | city) = 1.0 + (1 - 1.0) * s[province] = 1.0`!
       - **Stage 3 (Exponential Backoff)**: Combine unconsumed residual column factors `R` conditioned on unconsumed prior pinned factors `P_unconsumed` via `clamp(backoff(P_unconsumed ∪ R) / backoff(P_unconsumed), 0.0, 1.0)`. This guarantees `IndexScan(city) + Filter(province)` matches `SeqScan + Filter(city AND province)` down to floating-point epsilon!
3. **Per-Scan-Instance Estimation Pipeline** (for each `(scan_instance_id, table_id)` with `>= 2` distinct `col_id`s across `residual ∪ sibling_pinned`):
   - **Stage 1 — Multi-Column MCV (`mcv`)** (when `cfg.enable_extended_stats` and table has visible `ExtendedStatData` with non-empty `mcv`):
     - Identify MCV-evaluable clauses on `(scan_instance_id, table_id)`: single-column `col op const` (`=`, `!=`, `<`, `<=`, `>`, `>=`, with `CoerceConstantToColumnTypeForStats`), `col IS NULL`, `col IS NOT NULL`, and `OR`-disjunctions (including `IN (...)`) over MCV-evaluable predicates on covered columns.
     - Pick the best `ExtendedStatData` with non-empty `mcv` covering the **largest number of distinct referenced columns `>= 2`** (tie-break: more matched clauses, then lowest `stat_id`).
     - Compute PostgreSQL's `mcv_clauselist_selectivity`:
       - `mcv_sel = sum_{t in mcv: EvalClausesOnMcvTuple(matched_clauses, t) == true} t.freq`
       - `mcv_basesel = sum_{t in mcv: EvalClausesOnMcvTuple(matched_clauses, t) == true} t.base_freq`
       - `mcv_totalsel = sum_{t in mcv} t.freq`
       - `simple_sel = independent selectivity of matched_clauses` (using merged same-column ranges where applicable)
       - `other_sel = std::clamp(simple_sel - mcv_basesel, 0.0, std::max(0.0, 1.0 - mcv_totalsel))`
       - `mcv_combined_sel = std::clamp(mcv_sel + other_sel, 0.0, 1.0)`
     - Mark all `matched_clauses` consumed; multiply `table_sel *= mcv_combined_sel` (or divide by `sel_prior` when conditioning on `sibling_pinned`).
     - Iterate greedily until no remaining unconsumed MCV stat covers `>= 2` unconsumed columns (supporting disjoint MCV stats like `(a, b)` and `(c, d)` on one table).
   - **Stage 2 — Functional Dependencies (`dependencies`)** (when `cfg.enable_extended_stats` and equality clauses `col = const` or abstract equality descriptors exist on `>= 2` columns):
     - Gather unconsumed equality descriptors `(col_id, single_sel)` (with `sibling_pinned` marked as `already_paid = true`, contributing only as determinants). If multiple constant equalities target the same column, check contradiction -> `0.0` or deduplicate.
     - Collect all applicable `DependencyEntry(A -> b, degree)` across visible `ExtendedStatData` where `A ⊆ eq_cols` and `b ∈ unpaid_eq_cols \ A`, keeping the maximum `degree` per `(A, b)`.
     - Greedily apply the highest-`degree` dependency `A -> b` whose determinant columns `A` do not transitively depend on `b` (maintaining an acyclic dependency graph; tie-breaking equal `degree` by dropping the less selective / larger `s[b]` dependent so the most selective column remains root determinant):
       - Multiply by `degree * 1.0 + (1.0 - degree) * s[b]` instead of `s[b]`.
     - Mark all unpaid equality clauses consumed by dependencies (and their root determinants, multiplying each root determinant by `s[root]`) as handled so Stage 3 exponential backoff does NOT double-dampen them.
   - **Stage 3 — Exponential Backoff Fallback** (when `cfg.enable_exponential_backoff` and `>= 2` unconsumed per-column selectivities remain on `(scan_instance_id, table_id)`):
     - Group remaining unconsumed predicates on `(scan_instance_id, table_id)` by `col_id` (same-column ranges already merged into one factor `s_c`).
     - If any unpaid factor is `0.0`, return `0.0` immediately.
     - Collect factors `< 1.0` into `s_0 <= s_1 <= ... <= s_{m-1}` (sorted ascending, most selective first).
     - Combine via:
       $$\text{sel}_{\text{backoff}} = \prod_{i=0}^{m-1} s_i^{2^{-i}} = s_0 \cdot s_1^{1/2} \cdot s_2^{1/4} \cdot s_3^{1/8} \cdots$$
       (computed stably via `std::pow(s_i, std::ldexp(1.0, -static_cast<int>(i)))`; for `m == 1`, returns `s_0`).
     - Multiply `table_sel *= sel_backoff` (or conditional `backoff(P ∪ R) / backoff(P)` when `sibling_pinned` has unconsumed priors).

#### Composite Index & Dynamic `INLJ` Selectivity Consistency (`EstimateSingleRangeSelectivity`)
In `EstimateSingleRangeSelectivity(table, key_cols, rng, tbl_stats, base_rows, cfg)`:
- First filter `tbl_stats->extended_stats` against `table.extended_stats` (RYOW safety).
- When `tbl_stats.has_value() && tbl_stats->row_count > 0` and the range constrains `>= 2` distinct key columns (`eq_prefix_exprs` + optional range bound on `key_cols[range_pos]`):
  - Construct abstract per-column descriptors `(col_id, optional_const_cmp, single_sel, is_equality)`:
    - Constant `eq_prefix_exprs` and constant range bounds participate in **Stage 1 (`mcv`)**, **Stage 2 (`dependencies`)**, and **Stage 3 (`exponential_backoff`)**.
    - Dynamic non-constant `eq_prefix_exprs` (e.g., composite `INLJ` probes `inner.city = outer.city AND inner.province = outer.province`, where `is_equality = true`, `const_cmp = std::nullopt`, `single_sel = (1 - null_frac) / ndv`) participate in **Stage 2 (`dependencies`)** and **Stage 3 (`exponential_backoff`)**, matching PostgreSQL's `Var = Var` dependency estimation!
  - Preserve the existing `rng.is_point_lookup` cap `sel = std::min(sel, 1.0 / base_rows)` so unique/PK point lookups remain exact (`1` row).
  - *Note*: `FindBestInljCandidate`'s existing heuristic for INLJ residual filters (`pow(kDefaultOtherSelectivity, residual_count)` in `index_selection.cpp`) is intentionally left untouched in Phase 4.3a and deferred to Phase 4.3b/4.4a cost-model refinement so existing INLJ costing tests do not drift unexpectedly.

#### Multi-Column `GROUP BY` & `DISTINCT` Cardinality (Both `LogicalProperties` AND `CostModel::EstimatePhysicalNode`)
Because `EXPLAIN` displays `PhysicalPlanNode::estimated_rows` computed by `CostModel::EstimatePhysicalNode` (`src/optimizer/cost_model.cpp`, which currently has independent `HASH_AGG` and `DISTINCT` row estimation separate from `LogicalPropertyDeriver`), Phase 4.3a shares **one unified helper** `EstimateMultiColDistinctRowsT` across BOTH:
1. `LogicalPropertyDeriver::DeriveImpl` (`LogicalPlanKind::AGGREGATE` and `LogicalPlanKind::DISTINCT` in `src/optimizer/logical_properties.cpp`), and
2. `CostModel::EstimatePhysicalNode` (`PhysicalPlanKind::HASH_AGG` and `PhysicalPlanKind::DISTINCT` in `src/optimizer/cost_model.cpp`, using `ResolvePhysicalColumnSourcesImpl` with `scan_instance_id` and `ctx.config.enable_extended_stats`).

Algorithm of `EstimateMultiColDistinctRowsT(keys, child_col_sources, child_rows, enable_extended_stats, fallback_per_unknown_col)`:
1. Partition the column keys by `(scan_instance_id, table_id)` using `child_col_sources`. Columns with `scan_instance_id == 0` or missing `col_stats` use single-column `col_stats->ndv` (if available) or default factor `10.0` (for `AGGREGATE`).
2. For each `(scan_instance_id, table_id)` group with `>= 2` distinct `col_id`s `Q`:
   - If `enable_extended_stats` and `table_stats` has visible `ExtendedStatData` with `ndistinct` entries:
     - Greedily match the largest `NdistinctEntry` whose `col_ids ⊆ Q_remaining` (tie-break: lowest `ndv` for conservative deduplication, then lowest `stat_id`), multiply by its `ndv`, and remove those `col_id`s from `Q_remaining` until no multi-column `ndistinct` covers `>= 2` columns of `Q_remaining`.
   - For any remaining single columns in `Q_remaining`, multiply by `max(1, col_stats.ndv)`.
   - Cap per-scan-instance combined distinct count at `max(1.0, table_stats.row_count)`.
3. Multiply across distinct scan instances (`total_raw_ndv`) and compute `total_base_rows` (product of base `table_stats.row_count` for covered scan instances, or `child_rows` if unavailable).
4. Scale smoothly for upstream filtering (`child_rows`):
   - When `total_raw_ndv > 1.0 && child_rows > 0.0 && child_rows < total_base_rows`:
     - Apply Cardenas / Yao occupancy scaling:
       `scaled = D * (-std::expm1(child_rows * std::log1p(-1.0 / D)))`
       clamped to `[1.0, std::min(child_rows, D)]`.
   - Otherwise clamp to `std::min(child_rows, total_raw_ndv)`.
5. For `DISTINCT` (both `LogicalDistinct` and `PhysicalDistinctNode`):
   - If `!max_one_row` and not already unique on all output columns:
     - When every output column has base `col_stats` (or an extended `ndistinct` entry covers `>= 2` columns), use `EstimateMultiColDistinctRowsT`!
     - Otherwise preserve the existing `child_rows * 0.7` fallback so unanalyzed tables behave identically to before.

---

## 5. JSON Serialization & Validation (`src/catalog/catalog_codec.cpp`)

1. **`TableCatalogEntry` JSON**:
   - Optional `"extended_stats"` array (omitted when empty for zero diff on existing tables):
     `[{"stat_id": 1, "schema": "public", "name": "s1", "col_ids": [1, 2], "kinds": 7}]`
   - Validation on deserialize: `stat_id > 0`, non-empty `schema` & `name`, `2 <= col_ids.size() <= 8`, strictly sorted unique `col_ids` all existing on table, `(kinds & ~kExtStatAll) == 0 && kinds != 0`.
2. **`TableStats` JSON**:
   - Optional `"extended_stats"` array (omitted when empty):
     - `stat_id`, `col_ids`, `ndistinct: [{"cols": [...], "ndv": ...}]`, `dependencies: [{"det": [...], "dep": ..., "deg": ...}]`, `mcv: [{"vals": [...], "freq": ..., "base_freq": ...}]` (reusing existing `SerializeStatValueJson` / `DeserializeStatValueJson` with `"null"` support for NULL elements in MCV tuples!).
   - `ValidateAndNormalizeTableStats`:
     - Verify every `ExtendedStatData::stat_id` exists in `table.extended_stats` and `col_ids` match (drop orphan/stale entries cleanly on load so schema evolution never fails `Catalog::Load()`!).
     - Validate all `degree`, `freq`, `base_freq` are finite and within `[0.0, 1.0]`, `mcv` `values.size() == col_ids.size()`, non-NULL element types match column types, and canonical sort order is preserved.

---

## 6. Verification & Testing Strategy

1. **Unit Tests (`tests/unit/phase4_3a_extended_stats_test.cpp`)**:
   - Parser/Binder validation matrix: all syntax forms (`ndistinct`, `dependencies`, `mcv`, omitted kinds, anonymous name, `IF NOT EXISTS`, `DROP STATISTICS IF EXISTS ...`, multi-target drop, rejection of `< 2` cols, `> 8` cols, duplicates, expressions, `_rowid`, views, `pg_catalog`, unknown kinds).
   - Catalog persistence & crash/reopen roundtrip (`TableCatalogEntry::extended_stats`, `TableStats::extended_stats`, `next_stat_id`, legacy JSON backward compatibility).
   - Transactional DDL + Savepoints: `BEGIN -> CREATE/DROP STATISTICS -> SAVEPOINT -> ROLLBACK TO SAVEPOINT -> COMMIT/ROLLBACK` verifying RYOW, rollback preservation of `ExtendedStatData`, and concurrent session isolation.
   - Cascade lifecycle: `DROP TABLE`, `ALTER TABLE DROP COLUMN`, `ALTER TABLE ALTER COLUMN TYPE`, `DROP SCHEMA RESTRICT/CASCADE` (including cross-schema statistics!), `ALTER SCHEMA RENAME TO`.
   - `AnalyzeSingleTable` accuracy on synthetic correlated datasets:
     - Exact 100% FD (`city -> province`) & partial FD (`0.8`) vs independent low-cardinality & independent unique columns (`degree == 0.0`).
     - Multi-column `ndistinct` both exact (`row_count <= 30,000`) and sampled (`row_count > 30,000`).
     - Multi-column `mcv` including NULL tuples, skewed combinations, impossible combinations (`mcv_sel = 0`), and oversized varlen safety.
   - `SelectivityEstimator` & `LogicalProperties` math:
     - MCV correlated tuple hit vs impossible tuple vs range + equality MCV combo vs cross-type constant coercion.
     - Dependency chain (`a -> b -> c`), cycle resistance (`a <-> b` keeps most selective), partial dependency blend.
     - Exponential backoff (`s_1 * s_2^(1/2) * s_3^(1/4)`), zero short-circuit, tautology skip, single-column non-interference, GUC toggle `enable_exponential_backoff = off` / `enable_extended_stats = off`.
     - Composite `IndexScan` vs `SeqScan + Filter` cardinality parity.
     - `GROUP BY` & `DISTINCT` multi-column `ndistinct` + Cardenas filtering scale-down.
2. **Integration Tests (`tests/integration/phase4_3a_integration_test.cpp`)**:
   - End-to-end SQL `CREATE STATISTICS` -> `ANALYZE` -> `EXPLAIN` plan shift (correlated filter avoids bad `NestedLoopJoin` / flips `HashJoin` build side; `GROUP BY a, b` row estimate drops from `ndv(a)*ndv(b)` to `ndistinct(a, b)`).
   - `pg_statistic_ext` & `pg_stats_ext` SQL queries (both before and after `ANALYZE`, and RYOW inside transactions).
   - `AUTO-ANALYZE` background refresh populating `ExtendedStatData`.
   - Prepared Generic Plan Cache invalidation on `CREATE/DROP STATISTICS`, `ANALYZE`, `SET enable_extended_stats`, and `SET enable_exponential_backoff`.
   - Concurrent MDL test (`CREATE/DROP STATISTICS` + `ANALYZE` + `SELECT` + `DROP SCHEMA` without deadlocks).
3. **E2E Wire Protocol Test (`tests/e2e/`)**:
   - Add wire-protocol E2E coverage via `psycopg` / `psql` testing `CREATE/DROP STATISTICS`, `ANALYZE`, `pg_statistic_ext` / `pg_stats_ext`, `EXPLAIN` row estimate improvement, and GUC toggles.
4. **Full Verification Gate**:
   - `cmake --build build -j 4` (0 warnings under `-Wall -Wextra -Wpedantic`)
   - `ctest --test-dir build -LE e2e -j 4 --output-on-failure` (100% PASS)
   - `ctest --test-dir build -L e2e --output-on-failure` (100% PASS)

---

## 7. What's Left to the Builder

- Exact file split of `selectivity_estimator.cpp` (keep clean internal helper section or small private helper file `extended_stats_estimator.{hpp,cpp}` inside `src/optimizer/` if `selectivity_estimator.cpp` grows past ~2,400 lines).
- Exact formatting details of `pg_stats_ext` text columns (matching PostgreSQL's human-readable `{...}` / JSON-map representation).
- Exact task breakdown and commit grouping in the subsequent implementation plan (`docs/superpowers/plans/2026-12-04-p4-3a-extended-multi-column-statistics.md`).
