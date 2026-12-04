# Phase 4.3a: Extended Multi-Column Statistics Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement PostgreSQL-compatible Extended Multi-Column Statistics (`CREATE/DROP STATISTICS` with `ndistinct`, `dependencies`, `mcv`), single-pass row-level reservoir collection in `ANALYZE`/`AUTO-ANALYZE`, live `pg_statistic_ext` & `pg_stats_ext` catalog views, and unified MCV -> Dependencies -> Exponential Backoff selectivity & multi-column `GROUP BY`/`DISTINCT` cardinality estimation.

**Architecture:** Follow Approach A from the hardened design spec: embed `ExtendedStatDef` inside `TableCatalogEntry` (indexed by a transactional overlay-aware secondary name map `Catalog::ext_stats_by_name_`) and embed collected `ExtendedStatData` inside `TableStats` (`cf_meta["stats:<table_id>"]`). Thread `(scan_instance_id, table_id, col_id)` through `ColumnStatSource` across both logical (`LogicalProperties`) and physical (`CostModel`) pipelines so `SelectivityEstimator`, `IndexSelection`, `LogicalProperties`, and `CostModel` share one consistent multi-column estimation engine with zero extra Catalog lock lookups during optimization.

**Tech Stack:** C++20 (`-Wall -Wextra -Wpedantic`, zero warnings), RocksDB (`cf_meta`), `libpg_query`, GoogleTest (`rocksql_unit_tests`, `rocksql_integration_tests`), pytest + `psycopg` + `psql` (`e2e_pytest`).

**Spec:** [2026-12-04-p4-3a-extended-multi-column-statistics-design.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-12-04-p4-3a-extended-multi-column-statistics-design.md)

## Global Constraints

- Zero new external dependencies (`vcpkg.json` untouched).
- Zero compiler warnings under `-Wall -Wextra -Wpedantic` (C++20).
- Acyclic module layering preserved: `catalog` never depends on `optimizer` or `server`; `Catalog` never acquires MDL locks internally; `ApplyTxnOverlayCommit` performs pure in-memory publication with zero disk I/O.
- Backward-compatible JSON codecs in `src/catalog/catalog_codec.cpp`: existing `cf_meta` records without `"extended_stats"` deserialize cleanly with empty vectors; orphan `stat_id`s in `TableStats` are silently dropped on load.
- Local feature-grouped Conventional Commits only (NEVER `git push`); clean logical blank lines and detailed English comments explaining invariants; English-only for all repository files, comments, and commit messages.

## Review Focus

1. **Uncommitted `ALTER TABLE ALTER COLUMN TYPE` / `TRUNCATE` RYOW**: Subsequent `SELECT`/`EXPLAIN`/`pg_stats_ext` inside the same transaction must NOT observe stale pre-alter `MultiColMcvEntry` values with mismatched types (`Catalog::GetTableStats` checks `cleared_stats_table_ids`) — pinned in Task 1 & Task 2 tests.
2. **Self-join and outer-join nullable-side isolation**: `t t1 JOIN t t2` must never mix `t1`/`t2` columns in MCV, dependencies, backoff, or `ndistinct` or falsely contradict `t1.a = 1 AND t2.a = 2`; `LEFT`/`RIGHT`/`FULL` nullable-side columns must clear `scan_instance_id = 0` — pinned in Task 4 & Task 5 tests.
3. **Cross-schema statistics lifecycle**: `CREATE STATISTICS s2.st ON a, b FROM s1.t` must block `DROP SCHEMA s2 RESTRICT` (`2BP01`), cleanly strip `st` from `s1.t` on `DROP SCHEMA s2 CASCADE`, and rewrite `stat.schema_name` on `ALTER SCHEMA s2 RENAME TO s3` — pinned in Task 2 tests.
4. **Split `IndexScan` + residual `Filter` parity**: When a single-column index absorbs `city = 'Shanghai'` (`pinned_constant`) and leaves `province = 'Shanghai'` in a residual filter, conditional selectivity `P(province | city)` must match `SeqScan + Filter(city AND province)` across MCV, dependencies, and exponential backoff — pinned in Task 4 tests.
5. **Independent low-cardinality and unique columns in `dependencies`**: `AnalyzeSingleTable` must report `degree == 0.0` (no spurious functional dependencies) for both independent uniform coin-flip columns and independent unique/PK columns — pinned in Task 3 tests.

---

## File Structure

| Area | Files | Responsibility |
| :--- | :--- | :--- |
| **Catalog & Persistence** | `src/catalog/catalog_types.hpp`, `src/catalog/catalog.{hpp,cpp}`, `src/catalog/catalog_codec.cpp`, `src/catalog/catalog_txn_overlay.cpp`, `src/catalog/catalog_schema_view.cpp` | `ExtendedStatDef`, `ExtendedStatData`, monotonic `next_stat_id_`, overlay-aware `ext_stats_by_name_`, savepoints, commit pruning, RYOW `GetTableStats`, JSON codecs |
| **Virtual `pg_catalog`** | `src/catalog/pg_catalog_virtual.hpp`, `src/catalog/pg_catalog/empty_views.cpp`, `src/catalog/pg_catalog/live_tables.cpp` | `PgStatisticExtOid`, live `pg_statistic_ext`, live `pg_stats_ext` |
| **Parser & Binder** | `src/parser/ast.hpp`, `src/parser/parse_ddl.cpp`, `src/parser/parse_stmt.cpp`, `src/binder/bound_stmt.hpp`, `src/binder/binder.{hpp,cpp}` | `CREATE/DROP STATISTICS` AST & bound validation, `SynthesizeAnonymousStatName` |
| **Server DDL, MDL & GUCs** | `src/server/mdl_extractor.{hpp,cpp}`, `src/server/session_mdl.cpp`, `src/server/session_ddl.cpp`, `src/server/session_alter_table.cpp`, `src/server/session.cpp`, `src/server/session_guc.cpp` | `MdlObjectDomain::STATISTIC`, closure MDL, DDL execution, cascade drops/renames, `enable_extended_stats` / `enable_exponential_backoff` GUCs |
| **Collection (`ANALYZE`)** | `src/server/stats_analyzer.cpp` | Row-level Vitter Algorithm R reservoir (`<= 30,000`), `ndistinct` (Haas-Stokes/Chao), `dependencies` (`dependency_degree`), `mcv` (`freq` + `base_freq`) |
| **Optimizer Estimation** | `src/optimizer/optimizer_context.hpp`, `src/optimizer/cost_model.{hpp,cpp}`, `src/optimizer/selectivity_estimator.{hpp,cpp}`, `src/optimizer/logical_properties.cpp`, `src/optimizer/index_selection.cpp` | `ColumnStatSource` `scan_instance_id`, MCV -> Dependencies -> Exponential Backoff pipeline, split-index conditional selectivity, composite `IndexScan`/`INLJ`, shared logical & physical `EstimateMultiColDistinctRows` |
| **Tests & Roadmap** | `tests/unit/phase4_3a_extended_stats_test.cpp`, `tests/integration/phase4_3a_integration_test.cpp`, `tests/e2e/test_extended_stats.py`, `CMakeLists.txt`, `docs/superpowers/specs/2026-12-03-optimizer-v2-roadmap-and-refactoring.md` | Unit, integration, live TCP E2E suites, and roadmap ledger sync |

---

### Task 1: Catalog Metadata, JSON Persistence, Transactional Overlay & Live `pg_catalog` Views

**Files:**
- Modify: `src/catalog/catalog_types.hpp`
- Modify: `src/catalog/catalog.hpp`
- Modify: `src/catalog/catalog.cpp`
- Modify: `src/catalog/catalog_codec.cpp`
- Modify: `src/catalog/catalog_txn_overlay.cpp`
- Modify: `src/catalog/catalog_schema_view.cpp`
- Modify: `src/catalog/pg_catalog_virtual.hpp`
- Modify: `src/catalog/pg_catalog/empty_views.cpp`
- Modify: `src/catalog/pg_catalog/live_tables.cpp`
- Modify: `CMakeLists.txt`
- Create: `tests/unit/phase4_3a_extended_stats_test.cpp`

**Interfaces:**
- Produces in `src/catalog/catalog_types.hpp`:
  - Constants: `kMaxExtendedStatColumns = 8`, `kMaxMultiColMcvEntries = 100`, `kMaxDependencyDeterminantCols = 4`, `kMaxDependencyEntries = 256`, `kMinDependencyDegree = 0.01`.
  - `enum ExtendedStatKind : uint8_t { kExtStatNone = 0, kExtStatNdistinct = 1 << 0, kExtStatDependencies = 1 << 1, kExtStatMcv = 1 << 2, kExtStatAll = 7 }`.
  - Structs: `ExtendedStatDef`, `CreateExtendedStatRequest`, `ResolvedExtendedStat`, `NdistinctEntry`, `DependencyEntry`, `MultiColMcvEntry`, `ExtendedStatData`.
  - Fields: `TableCatalogEntry::extended_stats`, `TableStats::extended_stats`.
- Produces in `src/catalog/catalog.hpp`:
  - `Result<uint32_t> CreateExtendedStatInTxn(const CreateExtendedStatRequest& req, uint64_t txn_id, size_t savepoint_depth)`
  - `Status DropExtendedStatInTxn(std::string_view schema_name, std::string_view stat_name, bool if_exists, uint64_t txn_id, size_t savepoint_depth)`
  - `Result<ResolvedExtendedStat> GetExtendedStat(std::string_view schema_name, std::string_view stat_name) const`
  - `Result<ResolvedExtendedStat> ResolveExtendedStat(std::string_view schema_name, std::string_view stat_name) const`
  - `std::vector<ResolvedExtendedStat> ListExtendedStats() const`
  - `std::vector<std::shared_ptr<const TableCatalogEntry>> ListTablesWithExtendedStatsInSchema(std::string_view schema_name) const`
  - `Catalog::GetTableStats(uint32_t table_id)` updated to return `std::nullopt` when `cleared_stats_table_ids.contains(table_id)` in active txn overlay.
- Produces in `src/catalog/pg_catalog_virtual.hpp`:
  - `constexpr int64_t PgStatisticExtOid(uint32_t stat_id) noexcept { return 1'500'000'000LL + static_cast<int64_t>(stat_id); }`

- [ ] **Step 1: Write failing unit tests in `tests/unit/phase4_3a_extended_stats_test.cpp` and wire into `CMakeLists.txt`**

Add `TEST(Phase43aExtendedStatsTest, CatalogOverlayPersistenceSavepointsAndPgCatalogViews)` covering:
1. `CreateExtendedStatInTxn` / `GetExtendedStat` / `ListExtendedStats` RYOW visibility, duplicate name rejection (`42710`), and `IF NOT EXISTS`.
2. `SAVEPOINT` -> `DROP STATISTICS` -> verify hidden inside txn -> `ROLLBACK TO SAVEPOINT` -> verify `ExtendedStatDef` AND persisted `ExtendedStatData` restored intact.
3. Commit `DROP STATISTICS` -> verify pure-in-memory pruning removes dropped `stat_id` from `GetTableStats(tid)->extended_stats` and bumps `GetTableStatsVersion(tid)`, while keeping single-column `ColumnStats` intact.
4. `ClearTableStatsInTxn` inside active txn -> verify `GetTableStats(tid)` returns `std::nullopt` immediately for RYOW (Review Focus #1).
5. Close & reopen DB -> verify `TableCatalogEntry::extended_stats`, `TableStats::extended_stats` (with NULL tuple MCV entries), `next_stat_id` monotonicity, orphan `stat_id` cleanup on load, and live `SELECT` from `pg_catalog.pg_statistic_ext` and `pg_catalog.pg_stats_ext`.

- [ ] **Step 2: Build & run targeted test to verify RED**

Run: `cmake --build build -j 4` (expected fail to compile due to missing types/APIs).

- [ ] **Step 3: Implement catalog types, JSON codecs, monotonic `next_stat_id_`, overlay/savepoint support, RYOW `GetTableStats`, and live `pg_statistic_ext` / `pg_stats_ext`**

Key implementation details:
- In `catalog_codec.cpp`: serialize/deserialize optional `"extended_stats"` on both `TableCatalogEntry` and `TableStats`; support `"null"` elements in `MultiColMcvEntry::values`; in `ValidateAndNormalizeTableStats`, silently drop orphan `ExtendedStatData` whose `stat_id` or `col_ids` no longer match `table.extended_stats`, reject non-finite or out-of-`[0, 1]` probabilities, and verify non-NULL MCV value types match column types.
- In `catalog.hpp` / `catalog.cpp` / `catalog_txn_overlay.cpp`: mirror `indexes_by_name_` + `next_index_id_` (`cf_meta["next_stat_id"]`, `CatalogTxnOverlay::min_next_stat_id`, `ext_stats_by_name` overlay + savepoint undo). Keep `ext_stats_by_name_` automatically synced in `StageTableMutationInTxn` (diffing old vs new `TableCatalogEntry::extended_stats`), `DropTableInTxn`, and `RenameSchemaInTxn`.
- In `ApplyTxnOverlayCommit`: prune any `ExtendedStatData` whose `stat_id` is absent from committed `table->extended_stats` in-memory and increment `stats_versions_[tid]` (zero disk I/O).
- In `pg_catalog/empty_views.cpp` & `pg_catalog/live_tables.cpp`: move `pg_statistic_ext` to `live_tables.cpp` and add `pg_stats_ext` (`schemaname`, `tablename`, `statistics_schemaname`, `statistics_name`, `attnames`, `kinds`, `n_distinct`, `dependencies`, `most_common_vals`, `most_common_freqs`, `most_common_base_freqs`).

- [ ] **Step 4: Build (0 warnings) & run targeted tests to verify GREEN**

Run: `cmake --build build -j 4 && ctest --test-dir build -R "Phase43aExtendedStatsTest|StatsAnalyzeTest|PgCatalog" --output-on-failure`
Expected: 100% PASS, 0 warnings.

- [ ] **Step 5: Commit Task 1**

```bash
git add src/catalog/ CMakeLists.txt tests/unit/phase4_3a_extended_stats_test.cpp
git commit -m "feat(catalog): add extended statistics metadata, overlay persistence, and live pg_catalog views"
```

---

### Task 2: Parser, Binder, MDL Closure Locking, Session DDL & Cascade Lifecycle

**Files:**
- Modify: `src/parser/ast.hpp`
- Modify: `src/parser/parse_ddl.cpp`
- Modify: `src/parser/parse_stmt.cpp`
- Modify: `src/binder/bound_stmt.hpp`
- Modify: `src/binder/binder.hpp`
- Modify: `src/binder/binder.cpp`
- Modify: `src/server/mdl_extractor.hpp`
- Modify: `src/server/mdl_extractor.cpp`
- Modify: `src/server/session_mdl.cpp`
- Modify: `src/server/session_ddl.cpp`
- Modify: `src/server/session_alter_table.cpp`
- Modify: `src/server/session.cpp`
- Modify: `tests/unit/phase4_3a_extended_stats_test.cpp`

**Interfaces:**
- Consumes: Task 1 Catalog extended statistics APIs.
- Produces:
  - `ast::StmtKind::CREATE_STATISTICS` (`ast::CreateStatisticsStmt`), `ast::StmtKind::DROP_STATISTICS` (`ast::DropStatisticsStmt`).
  - `BoundStmtKind::CREATE_STATISTICS` (`BoundCreateStatistics`), `BoundStmtKind::DROP_STATISTICS` (`BoundDropStatistics`).
  - `MdlObjectDomain::STATISTIC = 5` and `SynthesizeAnonymousStatName(const Catalog& cat, std::string_view schema, std::string_view table_name, const std::vector<std::string>& col_names)` in `src/server/mdl_extractor.hpp`.
  - SQL command tags `"CREATE STATISTICS"` and `"DROP STATISTICS"`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/phase4_3a_extended_stats_test.cpp`**

Add `TEST(Phase43aExtendedStatsTest, DdlParserBinderValidationAndCascadeLifecycle)` covering:
1. Named `CREATE STATISTICS [IF NOT EXISTS] [schema.]name [(ndistinct, dependencies, mcv)] ON c1, c2 FROM tbl`, omitted kinds default to all 3, anonymous `CREATE STATISTICS ON c1, c2 FROM tbl` (with `_1` collision suffixing), `DROP STATISTICS [IF EXISTS] s1, s2 [CASCADE|RESTRICT]`.
2. Rejection matrix: `< 2` columns, `> 8` columns (`54011`), duplicate columns (`42701`), expression elements (`0A000`), `_rowid` (`42703`), missing column (`42703`), unknown kind (`22023`), view target (`42809`), `pg_catalog` creation (`42501`), missing schema (`3F000`), duplicate name (`42710`), missing drop target (`42704`), `ALTER STATISTICS` (`0A000`).
3. Cascade lifecycle (including Review Focus #1 & #3):
   - `DROP TABLE t` removes stats and frees names.
   - `ALTER TABLE t DROP COLUMN b` auto-drops extended stats referencing `b` under both `RESTRICT` and `CASCADE`, keeping stats on untouched columns `(a, c)`.
   - `ALTER TABLE t ALTER COLUMN b TYPE BIGINT` keeps `ExtendedStatDef`, hides stale `TableStats` immediately inside the same uncommitted txn (RYOW), and persists cleared stats on commit.
   - Cross-schema `CREATE STATISTICS s2.st ON a, b FROM s1.t`: `DROP SCHEMA s2 RESTRICT` fails with `2BP01`; `ALTER SCHEMA s2 RENAME TO s3` updates `st.schema_name` to `s3`; `DROP SCHEMA s3 CASCADE` strips `st` from `s1.t` without dropping `s1.t`.

- [ ] **Step 2: Build & run targeted test to verify RED**

Run: `cmake --build build -j 4 && ctest --test-dir build -R DdlParserBinderValidationAndCascadeLifecycle --output-on-failure`
Expected: FAIL (`CREATE STATISTICS` unsupported).

- [ ] **Step 3: Implement parser, binder, MDL closure, session DDL handlers, and cascade hooks**

Key implementation details:
- `parse_ddl.cpp` / `parse_stmt.cpp`: parse `PgQuery__CreateStatsStmt` (reject non-null `StatsElem.expr` with `0A000`, reject `n_relations != 1`) and `PG_QUERY__OBJECT_TYPE__OBJECT_STATISTIC_EXT` in `ParseDropStmt`.
- `binder.cpp`: validate kinds, column count (`2..8`), uniqueness, existence, `_rowid`, table-not-view, schema; sort `col_ids` ascending; call `SynthesizeAnonymousStatName` when `stat_name.empty()`.
- `mdl_extractor.{hpp,cpp}` & `session_mdl.cpp`: add `MdlObjectDomain::STATISTIC = 5`, `EncodeStatisticMdlKey`, `AcquireCreateStatisticsMdl` (using `AcquireClosureMdl` for anonymous auto-name peek-lock-verify), `AcquireDropStatisticsMdl` (using `AcquireClosureMdl`), and update `DROP TABLE`, `ALTER TABLE`, `DROP SCHEMA`, `ALTER SCHEMA` closures to include cross-schema owning tables + `STATISTIC` targets in `SCHEMA < TABLE < ... < STATISTIC` order.
- `session_alter_table.cpp` & `session_ddl.cpp`: strip stats referencing `drop_col_id` in `HandleDropColumn`; check `ListTablesWithExtendedStatsInSchema` in `DROP SCHEMA RESTRICT/CASCADE`; rewrite `stat.schema_name` in `ALTER SCHEMA RENAME TO` (both in `catalog_schema_view.cpp` and MDL closure).

- [ ] **Step 4: Build (0 warnings) & run targeted tests to verify GREEN**

Run: `cmake --build build -j 4 && ctest --test-dir build -R "Phase43aExtendedStatsTest|AlterTruncate|SchemaView|TableMdl" --output-on-failure`
Expected: 100% PASS, 0 warnings.

- [ ] **Step 5: Commit Task 2**

```bash
git add src/parser/ src/binder/ src/server/ src/catalog/catalog_schema_view.cpp tests/unit/phase4_3a_extended_stats_test.cpp
git commit -m "feat(ddl,mdl): support CREATE/DROP STATISTICS with closure MDL and cascade lifecycle"
```

---

### Task 3: Row-Level Reservoir Collection in `AnalyzeSingleTable` (`ndistinct`, `dependencies`, `mcv`)

**Files:**
- Modify: `src/server/stats_analyzer.cpp`
- Modify: `tests/unit/phase4_3a_extended_stats_test.cpp`

**Interfaces:**
- Consumes: Task 1 `ExtendedStatDef` / `ExtendedStatData` & `KeyCodec::EncodeValueAsc`; Task 2 `CREATE STATISTICS`.
- Produces: `AnalyzeSingleTable` populates `TableStats::extended_stats` in the same single MVCC pass (automatically shared by manual `ANALYZE` and background `AUTO-ANALYZE`).

- [ ] **Step 1: Write failing unit tests in `tests/unit/phase4_3a_extended_stats_test.cpp`**

Add `TEST(Phase43aExtendedStatsTest, AnalyzeCollectsNdistinctDependenciesAndMcv)` covering:
1. Exact 100% FD (`city -> province`, 20 cities × 10 rows = 200 rows) + partial FD (`~0.8` consistency where 20% of cities span 2 provinces): verify `dependencies` reports `degree == 1.0` for `city -> province` and `~0.8` for partial FD, while `province -> city` is `0.0`.
2. Independent low-cardinality columns (`a ∈ {1..5}`, `b ∈ {0, 1}`, uniform 500 rows) AND independent unique columns (`u1 = id`, `u2 = (id * 7) % 500`, 500 rows): verify `dependencies` reports NO spurious entry (`degree == 0.0`) (Review Focus #5).
3. Multi-column `ndistinct`: exact count when `row_count <= 30,000` (e.g. `ndistinct(city, province) == 20`, `ndistinct(a, b) == 10`) AND Haas-Stokes/Chao sampled estimate on `row_count = 35,000` (> `kAnalyzeSampleRows`) with 200 distinct `(city, province)` pairs (within 15% of 200).
4. Multi-column `mcv`: correlated skewed pairs (`('Shanghai', 'Shanghai')` 40%, `('Beijing', 'Beijing')` 30%, NULL tuple `(NULL, NULL)` 10%, uniform tail 20%): verify `freq` and `base_freq` accuracy, `sum(freq) <= 1.0`, NULL tuple preservation, kind bitmask filtering (`(ndistinct)` only does not emit `mcv`/`dependencies`), and oversized `> 1024B` `TEXT` row exclusion without crashing or affecting sibling stats.

- [ ] **Step 2: Build & run targeted test to verify RED**

Run: `cmake --build build -j 4 && ctest --test-dir build -R AnalyzeCollectsNdistinctDependenciesAndMcv --output-on-failure`
Expected: FAIL (`extended_stats` empty after `ANALYZE`).

- [ ] **Step 3: Implement row-level Vitter Algorithm R reservoir & builders in `src/server/stats_analyzer.cpp`**

Key implementation details:
- When `table.extended_stats.empty()`, allocate zero row-reservoir memory.
- Otherwise build union `ext_col_indices`, collect deterministic Vitter Algorithm R `row_sample` (`<= kAnalyzeSampleRows = 30,000`, seeded by `table.table_id ^ 0x4558545354415453ULL`) in the existing scan loop, recording per-slot `eligible` bit (`IsEligibleForValueSummary` for non-NULLs, `1` for NULLs).
- Implement three clean static helpers:
  - `BuildMultiColNdistinct(...)`: enumerate subsets `S` (`2 <= |S| <= k`), canonical `KeyCodec::EncodeValueAsc` tuple key over non-NULL eligible rows, exact `d` when `sample_rows == row_count` else Haas-Stokes/Chao `d * N / (N - f1 + f1 * N / n)` clamped to `[d, N]`.
  - `BuildMultiColDependencies(...)`: enumerate `(A, b)` with `1 <= |A| <= min(k - 1, kMaxDependencyDeterminantCols)`, group non-NULL eligible rows by `A`, count `n_supporting` strictly over groups with `size >= 2` where all rows share identical `b`, keep `degree >= kMinDependencyDegree`, sort descending and cap at `kMaxDependencyEntries`.
  - `BuildMultiColMcv(...)`: encode all `k` columns via `KeyCodec::EncodeValueAsc` (preserving NULLs), two-tier qualification matching `BuildMcvAndHistogram` (`kMaxMultiColMcvEntries = 100`), compute `freq` and `base_freq` from already-computed single-column `ColumnStats`.

- [ ] **Step 4: Build (0 warnings) & run targeted tests to verify GREEN**

Run: `cmake --build build -j 4 && ctest --test-dir build -R "Phase43aExtendedStatsTest|StatsAnalyzeTest" --output-on-failure`
Expected: 100% PASS, 0 warnings.

- [ ] **Step 5: Commit Task 3**

```bash
git add src/server/stats_analyzer.cpp tests/unit/phase4_3a_extended_stats_test.cpp
git commit -m "feat(stats): collect multi-column ndistinct, dependencies, and mcv in ANALYZE"
```

---

### Task 4: `OptimizerConfig` GUCs, `scan_instance_id` Isolation & Multi-Column Selectivity Engine

**Files:**
- Modify: `src/optimizer/optimizer_context.hpp`
- Modify: `src/server/session_guc.cpp`
- Modify: `src/server/session.cpp`
- Modify: `src/optimizer/cost_model.hpp`
- Modify: `src/optimizer/selectivity_estimator.hpp`
- Modify: `src/optimizer/selectivity_estimator.cpp`
- Modify: `src/optimizer/cost_model.cpp`
- Modify: `src/optimizer/logical_properties.cpp`
- Modify: `src/optimizer/index_selection.cpp`
- Modify: `tests/unit/phase4_3a_extended_stats_test.cpp`

**Interfaces:**
- Consumes: Task 1–3 `TableStats::extended_stats` & `TableCatalogEntry::extended_stats`.
- Produces:
  - `OptimizerConfig::enable_extended_stats = true`, `OptimizerConfig::enable_exponential_backoff = true` + session GUCs (`SET`/`SHOW`/`RESET`).
  - `SelectivityConfig { bool enable_extended_stats = true; bool enable_exponential_backoff = true; }` in `src/optimizer/selectivity_estimator.hpp`.
  - `ColumnStatSource::{uint64_t scan_instance_id = 0; uint32_t table_id = 0; uint32_t col_id = 0;}` populated in `BuildScanColumnSources` (with RYOW filtering of `extended_stats` against `table.extended_stats`), preserved in `ProjectColumnStatSource`, uniquely assigned in `LogicalPropertyDeriver` (`table_index`) and `ResolvePhysicalColumnSourcesImpl` (monotonic counter), and cleared (`scan_instance_id = 0`) on outer-join nullable sides & `UNION`/`SET_OP`/`RECURSIVE_UNION` boundaries.
  - Updated `EstimateAndConjunctsSelectivityLogical/Physical` and `EstimateSingleRangeSelectivity` accepting `SelectivityConfig` (defaulting to `{true, true}`).

- [ ] **Step 1: Write failing unit tests in `tests/unit/phase4_3a_extended_stats_test.cpp`**

Add `TEST(Phase43aExtendedStatsTest, MultiColSelectivityMcvDepsBackoffSplitIndexAndSelfJoin)` covering:
1. **MCV**: correlated pair hit (`city='Shanghai' AND province='Shanghai'` returns `~0.40`, not `0.16`), impossible pair (`city='Shanghai' AND province='Beijing'` returns `~0.0`), mixed equality + range (`city='Shanghai' AND score > 50`), NULL tuple (`a IS NULL AND b IS NULL`), cross-type safe constant coercion (`INT4` col vs `INT8`/`NUMERIC` const), and disjoint MCV stats `(a, b)` + `(c, d)`.
2. **Dependencies**: `a -> b` (`degree = 1.0`), partial `degree = 0.7`, chain `a -> b -> c`, bijection cycle `a <-> b` keeps most selective root, and `enable_extended_stats = false` disables MCV/dependencies cleanly.
3. **Exponential Backoff**: 3 uncorrelated columns without extended stats (`s1=0.1, s2=0.2, s3=0.4`) produces `0.1 * 0.2^0.5 * 0.4^0.25`; `0.0` short-circuits to `0.0`; `1.0` tautology skipped; single-column merged range `a >= 10 AND a < 20` is untouched; `enable_exponential_backoff = false` reverts to `s1 * s2 * s3`.
4. **Split `IndexScan` + residual `Filter` parity (Review Focus #4)**: `city = 'Shanghai'` pinned in `ColumnStatSource::pinned_constant` + residual `Filter(province = 'Shanghai')` yields conditional `P(province | city)` matching `SeqScan + Filter(city AND province)` across MCV, dependencies, and exponential backoff!
5. **Composite `IndexScan` & dynamic `INLJ` `eq_prefix_exprs`**: composite `(city, province)` index scan matches `SeqScan + Filter`, unique/PK `is_point_lookup` stays capped at `1 / base_rows`, and dynamic `INLJ` `eq_prefix_exprs` apply `dependencies` and `exponential_backoff`.
6. **Self-join & outer-join isolation (Review Focus #2)**: `t t1 JOIN t t2` with `t1.city = 'Shanghai' AND t2.city = 'Beijing'` does NOT return `0.0` contradiction and does NOT mix `t1`/`t2` into single-table MCV/dependencies/backoff; outer-join nullable side clears `scan_instance_id = 0`.

- [ ] **Step 2: Build & run targeted test to verify RED**

Run: `cmake --build build -j 4 && ctest --test-dir build -R MultiColSelectivityMcvDepsBackoffSplitIndexAndSelfJoin --output-on-failure`
Expected: FAIL.

- [ ] **Step 3: Implement GUCs, `scan_instance_id` propagation, and unified multi-column selectivity engine**

Key implementation details:
- Thread `SelectivityConfig` from `OptimizerContext::config` in `LogicalPropertyDeriver`, `CostModel`, and `IndexSelection` (keeping default `{}` parameter on existing public overloads for source compatibility).
- In `BuildScanColumnSources` and `EstimateSingleRangeSelectivity`: filter `tbl_stats->extended_stats` to retain only entries whose `stat_id` exists in `table.extended_stats`.
- Implement clean, well-commented internal helpers in `selectivity_estimator.cpp` (or split private helper `src/optimizer/extended_stats_estimator.{hpp,cpp}` if `selectivity_estimator.cpp` grows unwieldy):
  - `EvalClauseOnMcvTuple` (reusing `CoerceConstantToColumnTypeForStats` and `CompareCanonicalAsc`)
  - `EstimateMcvGroupSelectivity` (`mcv_sel + clamp(simple_sel - mcv_basesel, 0.0, 1.0 - mcv_totalsel)`)
  - `EstimateDependenciesGroupSelectivity` (acyclic greedy max-degree, tie-break keeping most selective root)
  - `CombineExponentialBackoff` (`prod_{i} s_i^(2^-i)`)
  - `EstimateSingleScanMultiColSelectivity` (shared by `EstimateAndConjunctsSelectivityT` with sibling `pinned_constant` conditioning AND `EstimateSingleRangeSelectivity` with abstract constant/dynamic descriptors).

- [ ] **Step 4: Build (0 warnings) & run targeted + existing CBO tests to verify GREEN**

Run: `cmake --build build -j 4 && ctest --test-dir build -R "Phase43aExtendedStatsTest|StatsCostTest|OptimizerTest|Phase41|Phase42" --output-on-failure`
Expected: 100% PASS, 0 warnings.

- [ ] **Step 5: Commit Task 4**

```bash
git add src/optimizer/ src/server/session_guc.cpp src/server/session.cpp tests/unit/phase4_3a_extended_stats_test.cpp
git commit -m "feat(optimizer): add MCV, dependencies, and exponential backoff multi-column selectivity"
```

---

### Task 5: Unified Multi-Column `GROUP BY` & `DISTINCT` `ndistinct` Estimation (Logical & Physical)

**Files:**
- Modify: `src/optimizer/selectivity_estimator.hpp`
- Modify: `src/optimizer/selectivity_estimator.cpp`
- Modify: `src/optimizer/logical_properties.cpp`
- Modify: `src/optimizer/cost_model.cpp`
- Modify: `tests/unit/phase4_3a_extended_stats_test.cpp`

**Interfaces:**
- Consumes: Task 4 `ColumnStatSource::{scan_instance_id, table_id, col_id}` and `SelectivityConfig::enable_extended_stats`.
- Produces in `src/optimizer/selectivity_estimator.hpp`:
  - `double EstimateMultiColDistinctRowsLogical(const std::vector<const BoundExpr*>& exprs, const LogicalColumnStatMap& col_sources, double child_rows, bool enable_extended_stats, double unknown_col_default_ndv)`
  - `double EstimateMultiColDistinctRowsPhysical(const std::vector<const BoundExpr*>& exprs, const std::vector<ColumnStatSource>& col_sources, double child_rows, bool enable_extended_stats, double unknown_col_default_ndv)`
  - `std::optional<double> EstimateDistinctNodeRowsLogical(const std::vector<ColumnBinding>& bindings, const LogicalColumnStatMap& col_sources, double child_rows, bool enable_extended_stats)`
  - `std::optional<double> EstimateDistinctNodeRowsPhysical(const std::vector<ColumnStatSource>& col_sources, double child_rows, bool enable_extended_stats)`

- [ ] **Step 1: Write failing unit tests in `tests/unit/phase4_3a_extended_stats_test.cpp`**

Add `TEST(Phase43aExtendedStatsTest, MultiColGroupByAndDistinctNdistinctLogicalAndPhysical)` covering:
1. `GROUP BY city, province` (20 distinct pairs out of 1,000 rows, where `ndv(city) = 20, ndv(province) = 10`): both `LogicalPropertyDeriver` AND `CostModel::EstimatePhysicalNode` (`EXPLAIN` rows on `HashAgg`) drop from `200` to `20`!
2. `GROUP BY city, province, category` where `ndistinct` covers `(city, province)` (= 20) and `category` is separate (`ndv = 5`): greedy cover yields `20 * 5 = 100` (not `20 * 10 * 5 = 1000`).
3. Upstream filter `WHERE score < 10` reducing `child_rows` to `10`: Cardenas/Yao scaling produces smooth `D * (1 - (1 - 1/D)^10)` strictly in `[1, min(10, D)]`.
4. `SELECT DISTINCT city, province FROM t`: both `LogicalDistinct` AND `PhysicalDistinctNode` (`EXPLAIN`) use `ndistinct(city, province) = 20` instead of `child_rows * 0.7 = 700`; unanalyzed table still falls back to `child_rows * 0.7`.
5. Self-join `GROUP BY t1.city, t2.province` does NOT collapse using single-table `ndistinct(city, province)` (Review Focus #2).
6. `SET enable_extended_stats = off` reverts `GROUP BY` / `DISTINCT` estimates cleanly.

- [ ] **Step 2: Build & run targeted test to verify RED**

Run: `cmake --build build -j 4 && ctest --test-dir build -R MultiColGroupByAndDistinctNdistinctLogicalAndPhysical --output-on-failure`
Expected: FAIL (`EXPLAIN` still reports `200` for `GROUP BY` and `700` for `DISTINCT`).

- [ ] **Step 3: Implement shared `EstimateMultiColDistinctRowsT` and wire into `LogicalPropertyDeriver` and `CostModel::EstimatePhysicalNode`**

Key implementation details:
- Group keys by `(scan_instance_id, table_id)`, skip `scan_instance_id == 0`, greedily match largest `NdistinctEntry` subset `⊆ Q_remaining` (tie-break: lowest `ndv`, then lowest `stat_id`), multiply remaining single-column `ndv`s, cap per-scan-instance at `table_stats.row_count`, and apply Cardenas/Yao scaling `-std::expm1(child_rows * std::log1p(-1.0 / D))` when `D > 1.0 && child_rows < total_base_rows`.
- Wire into `LogicalPropertyDeriver::DeriveImpl` (`AGGREGATE` + `DISTINCT`) and `CostModel::EstimatePhysicalNode` (`HASH_AGG` + `DISTINCT`, threading `ctx.config.enable_extended_stats`).

- [ ] **Step 4: Build (0 warnings) & run targeted tests to verify GREEN**

Run: `cmake --build build -j 4 && ctest --test-dir build -R "Phase43aExtendedStatsTest|StatsCostTest|OptimizerTest|Phase41|Phase42" --output-on-failure`
Expected: 100% PASS, 0 warnings.

- [ ] **Step 5: Commit Task 5**

```bash
git add src/optimizer/ tests/unit/phase4_3a_extended_stats_test.cpp
git commit -m "feat(optimizer): use multi-column ndistinct and Cardenas scaling for GROUP BY and DISTINCT"
```

---

### Task 6: Integration Suite, Live TCP E2E Test, Roadmap Sync & Final Verification

**Files:**
- Create: `tests/integration/phase4_3a_integration_test.cpp`
- Create: `tests/e2e/test_extended_stats.py`
- Modify: `CMakeLists.txt`
- Modify: `docs/superpowers/specs/2026-12-03-optimizer-v2-roadmap-and-refactoring.md`

**Interfaces:**
- Consumes: Tasks 1–5 end-to-end.
- Produces: Comprehensive integration & E2E verification, updated Phase 4.3a ledger entry.

- [ ] **Step 1: Write integration tests (`tests/integration/phase4_3a_integration_test.cpp`) and E2E wire test (`tests/e2e/test_extended_stats.py`)**

Cover:
1. **End-to-end plan shift**: Correlated filter on `t_big (city, province)` joined to `t_mid`: before `CREATE STATISTICS`, independent multiplication under-estimates `t_big` filter rows below `t_mid` (wrong `HashJoin` build side); after `CREATE STATISTICS` + `ANALYZE`, `EXPLAIN` row estimate jumps to true cardinality and flips `HashJoin` build side + `GROUP BY city, province` `EXPLAIN` rows drop to exact `ndistinct`.
2. **`pg_statistic_ext` & `pg_stats_ext` SQL introspection**: Verify metadata before `ANALYZE`, populated `n_distinct`/`dependencies`/`most_common_vals`/`most_common_freqs`/`most_common_base_freqs` after `ANALYZE`, and RYOW inside an uncommitted transaction.
3. **`AUTO-ANALYZE` background refresh**: Trigger `Database::RunAutoAnalyzeOnce` (or background tick) after bulk `INSERT` on a table with `CREATE STATISTICS`, verifying `ExtendedStatData` is populated automatically.
4. **Prepared Generic Plan Cache invalidation**: Verify `PREPARE` / `Parse` + `Bind` + `ExecutePortal` with `plan_cache_mode = 'force_generic_plan'` invalidates and replans on `CREATE STATISTICS`, `ANALYZE`, `DROP STATISTICS`, `SET enable_extended_stats = off`, and `SET enable_exponential_backoff = off`.
5. **Concurrent MDL stress**: Multi-threaded concurrent `CREATE STATISTICS`, `DROP STATISTICS`, `ANALYZE`, and `SELECT` across sessions verifying zero deadlocks and clean serialization.
6. **Live TCP E2E (`tests/e2e/test_extended_stats.py`)**: End-to-end `psycopg` + `psql` test creating extended stats, running `ANALYZE`, querying `pg_statistic_ext` / `pg_stats_ext`, verifying `EXPLAIN` row estimates with `enable_extended_stats` and `enable_exponential_backoff` GUC toggles, and dropping stats.

- [ ] **Step 2: Register `phase4_3a_integration_test.cpp` in `CMakeLists.txt` and update roadmap ledger**

Update `docs/superpowers/specs/2026-12-03-optimizer-v2-roadmap-and-refactoring.md` Phase 4.3a row to `[x] Done` with spec/plan links.

- [ ] **Step 3: Build (0 warnings) & run full verification suite**

Run:
1. `cmake --build build -j 4` (must have **0 warnings**)
2. `ctest --test-dir build -LE e2e -j 4 --output-on-failure` (must be **100% PASS**)
3. `ctest --test-dir build -L e2e --output-on-failure` (must be **100% PASS**)

- [ ] **Step 4: Commit Task 6**

```bash
git add tests/integration/phase4_3a_integration_test.cpp tests/e2e/test_extended_stats.py CMakeLists.txt docs/superpowers/specs/2026-12-03-optimizer-v2-roadmap-and-refactoring.md
git commit -m "test(optimizer): add Phase 4.3a integration/E2E suites and mark roadmap 4.3a complete"
```

- [ ] **Step 5: Independent `pro` whole-branch code review, fix pass (if any), and final full verification gate**

Dispatch an independent `pro` whole-branch reviewer across all Phase 4.3a commits, resolve any Critical/Important findings in one TDD hardening commit with regression tests, and re-run the full verification gate (`cmake --build build -j 4`, `ctest -LE e2e`, `ctest -L e2e`) after the final edit.
