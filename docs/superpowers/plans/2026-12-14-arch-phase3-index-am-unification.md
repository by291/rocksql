# Architecture Consolidation Phase 3: Open 4-AM Index Unification (`IndexAmSpec` + `IndexAmDescriptor`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Unify RockSQL's 4 secondary index access methods (`BTREE`, `HNSW`, `BM25`, `TRIGRAM`) around an **open-ended** immutable `std::shared_ptr<const IndexAmSpec>` handle + a lifted common `uint64_t sidecar_artifact_id` field on `IndexCatalogEntry` / `CreateIndexRequest` (keeping `catalog_types.hpp` permanently closed for modification as future AMs are added), paired with a static `IndexAmDescriptor` registry (`src/catalog/index_am.{hpp,cpp}`). Eliminate duplicated 4-way AM dispatch across `pg_catalog`, `pg_formatters`, `binder`, `catalog_ddl_*`, `alter_table_*`, and `ddl_executor` while preserving 100% Protobuf wire compatibility, PG AM OIDs (`403`, `600`, `601`, `602`), and `pg_get_indexdef` / `reloptions` output.

**Architecture:** Four incremental, independently green tasks: (1) introduce `IndexAmSpec` base + lifted `sidecar_artifact_id` in `catalog_types.hpp` and `HnswIndexSpec`/`Bm25IndexSpec`/`TrigramIndexSpec` + `IndexAmDescriptor` in `src/catalog/index_am.{hpp,cpp}` with unit tests; (2) migrate all 30 call sites across `catalog/`, `vector_index/`, `text_index/`, `plan/`, `execution/`, `optimizer/`, `binder/`, `ddl/`, `server/`, and `tests/` to `sidecar_artifact_id` + `SpecAs<T>()` and remove all AM-specific struct definitions from `catalog_types.hpp`; (3) drive `pg_am`, `pg_class` (`relam` + `reloptions`), and `pg_get_indexdef` directly from `IndexAmDescriptor`; (4) drive `BindCreateIndex`, `catalog_ddl_*`, `alter_table_*`, and `ddl_executor` from `IndexAmDescriptor` + `sidecar_artifact_id`, add a permanent `catalog_types.hpp` open-closed firewall guard in `scripts/check_layer_deps.py`, and run the full green gate.

**Tech Stack:** C++20 (`std::shared_ptr<const IndexAmSpec>`, `std::span`), CMake + Ninja + vcpkg (`build/`), GoogleTest (`ctest`), Python 3 (`scripts/check_layer_deps.py`), `clang-format`.

**Spec:** [2026-12-14-architecture-consolidation-design.md](../specs/2026-12-14-architecture-consolidation-design.md) (§5.3, §6 Phase 3)

## Global Constraints

- C++20 (`CMAKE_CXX_STANDARD 20`, `CMAKE_CXX_EXTENSIONS OFF`), `-Wall -Wextra -Wpedantic`, zero `src/` compiler warnings.
- **Strictly zero `dynamic_cast<...>`** (enforced by `scripts/check_layer_deps.py` Rule 2p): `IndexCatalogEntry::SpecAs<T>()` validates `access_method == T::kAccessMethod && am_spec != nullptr && am_spec->method() == T::kAccessMethod` before `static_cast<const T*>`.
- Zero per-row virtual dispatch: `VectorIndex`, `TextIndex`, optimizer candidate generators, and physical scan operators continue holding/reading concrete typed spec values directly on hot paths.
- **100% backward compatibility**:
  - Preserve `catalog.proto` wire fields (`hnsw_spec = 11`, `bm25_spec = 12`, `trigram_spec = 13`, including each sub-message's `artifact_id` field) verbatim so existing persisted databases load with zero migration.
  - Preserve exact PG AM OIDs: `btree = 403`, `hnsw = 600`, `bm25 = 601`, `trigram = 602` (matching `src/catalog/pg_catalog_virtual.hpp`).
  - Preserve exact `pg_get_indexdef(...)` SQL formatting and `pg_class.reloptions` `TEXT[]` strings for all 4 AMs.
- Respect project code-style conventions (`clang-format` Google C++20 80-col, logical blank lines, detailed comments and file banners).
- Keep all 18-module compile firewalls and `0 SCCs` green (`src/catalog/index_am.{hpp,cpp}` lives inside `catalog/`, depending only on `common/base/`, `catalog/catalog_types.hpp`, and `fmt/format.h` — zero `text/`, `vector_index/`, `text_index/`, or upper-module includes).

## Review Focus

1. **`catalog_types.hpp` permanently closed to AM proliferation**: `src/catalog/catalog_types.hpp` must contain ONLY the abstract `IndexAmSpec` base class plus `access_method`, `sidecar_artifact_id`, `std::shared_ptr<const IndexAmSpec> am_spec`, and `SpecAs<T>()` — ZERO mentions of `HnswIndexSpec`, `Bm25IndexSpec`, or `TrigramIndexSpec`, and ZERO `std::optional<*IndexSpec>` fields. *(Pinned by Task 1–2 + Task 4 `check_layer_deps.py` guard.)*
2. **Type-safe zero-`dynamic_cast` downcasting & value equality**: `IndexCatalogEntry::SpecAs<T>()` and `CreateIndexRequest::SpecAs<T>()` must check both `access_method == T::kAccessMethod` and `am_spec->method() == T::kAccessMethod` before `static_cast`; `IndexCatalogEntry::operator==` must perform O(1) pointer fast-path plus deep `am_spec->Equals(*other.am_spec)` value equality (so Protobuf round-trip equality tests compare values, not pointers). *(Pinned by Task 1 & Task 2 unit tests + Rule 2p.)*
3. **Exact `pg_catalog` OID & SQL output parity**: `pg_am` OIDs must remain `heap=2`, `btree=403`, `hnsw=600`, `bm25=601`, `trigram=602`, and `pg_get_indexdef()` + `pg_class.reloptions` must remain byte-for-byte identical across all 4 AMs (B-Tree ASC/DESC + UNIQUE, HNSW L2/COSINE/IP + NONE/FP16/SQ8/BQ, BM25 multi-column + weights/tokenizer/k1/b, Trigram `gram_size=2/3` + `cjk_bigram=true/false`). *(Pinned by Task 1 & Task 3 unit/integration/SLT tests.)*
4. **Protobuf on-disk round-trip fidelity**: `catalog_codec.cpp` must map `idx.sidecar_artifact_id` ↔ `*_pb.artifact_id()` and `idx.am_spec` ↔ `hnsw_spec`/`bm25_spec`/`trigram_spec` (fields 11/12/13) without altering the wire format, while rejecting missing or malformed AM specs on load. *(Pinned by Task 2 catalog/storage tests & SIGKILL recovery tests.)*
5. **Catalog compile-firewall preservation & Binder SQLSTATE parity**: `src/catalog/index_am.{hpp,cpp}` must NOT pull in `text/`, `vector_index/`, `text_index/`, or `.pb.h`; `BindCreateIndex` in `bind_ddl.cpp` must preserve all `FEATURE_NOT_SUPPORTED`, `UNDEFINED_OBJECT`, `DATATYPE_MISMATCH`, and `INVALID_PARAMETER_VALUE` SQLSTATEs across all 4 AMs. *(Pinned by `check_layer_deps.py` + Task 4 DDL/integration tests.)*

---

## File Structure

- **Create:**
  - `src/catalog/index_am.hpp` — concrete `final` `HnswIndexSpec`, `Bm25IndexSpec`, `TrigramIndexSpec` deriving from `IndexAmSpec`; `IndexAmDescriptor` struct + `GetIndexAmDescriptor`, `ParseIndexAccessMethod`, `AllIndexAmDescriptors`
  - `src/catalog/index_am.cpp` — static 4-AM descriptor table + formatting callbacks (`format_key_column_suffix`, `format_with_clause`, `format_reloptions`)
  - `tests/unit/index_am_test.cpp` — unit tests for `IndexAmSpec` value equality / `SpecAs<T>()`, lifted `sidecar_artifact_id`, and `IndexAmDescriptor` registry (added to `rocksql_storage_txn_tests`)
- **Modify:**
  - `CMakeLists.txt` (`rocksql_storage` + `rocksql_storage_txn_tests`)
  - `src/catalog/catalog_types.hpp`, `src/catalog/pg_catalog_virtual.hpp`
  - `src/catalog/catalog_codec.cpp`, `src/catalog/catalog_store.cpp`, `src/catalog/catalog_ddl_index_seq.cpp`, `src/catalog/catalog_ddl_table.cpp`
  - `src/catalog/pg_catalog/static_tables.cpp`, `src/catalog/pg_catalog/live_tables.cpp`, `src/catalog/pg_catalog/pg_formatters.cpp`
  - `src/vector_index/vector_index.hpp`, `src/vector_index/vector_index.cpp`, `src/vector_index/vector_index_manager.cpp`
  - `src/text_index/text_index.hpp`, `src/text_index/text_index.cpp`, `src/text_index/text_index_manager.cpp`
  - `src/plan/explain.cpp`
  - `src/execution/operators/vector_index_scan.cpp`, `src/execution/operators/bm25_index_scan.cpp`, `src/execution/operators/trigram_index_scan.cpp`
  - `src/optimizer/cbo/cost_model_physical.cpp`, `src/optimizer/physical/physical_scan_candidates.cpp`, `src/optimizer/physical/physical_trigram_candidates.cpp`, `src/optimizer/point_planner.cpp`
  - `src/binder/bind_ddl.cpp`
  - `src/ddl/ddl_executor.cpp`, `src/ddl/alter_table_columns.cpp`, `src/ddl/alter_table_rewrite.cpp`
  - `src/server/session_utility.cpp`
  - `tests/unit/vector_optimizer_test.cpp`, `tests/unit/bm25_optimizer_test.cpp`
  - `scripts/check_layer_deps.py`

---

### Task 1: Introduce `IndexAmSpec`, Concrete AM Specs & `IndexAmDescriptor` (`src/catalog/index_am.{hpp,cpp}`) + Unit Tests

**Files:**
- Modify: `src/catalog/catalog_types.hpp` (add `struct IndexAmSpec` base class only — keeping existing fields temporarily until Task 2 migrates all callers cleanly in one atomic commit, OR wait: move `HnswIndexSpec`/`Bm25IndexSpec`/`TrigramIndexSpec` in Task 2 so Task 1 compiles cleanly with zero broken callers!)
  - Specifically in Task 1:
    - Add `struct IndexAmSpec` base class to `src/catalog/catalog_types.hpp` (no breaking changes yet).
    - Create `src/catalog/index_am.hpp` and `src/catalog/index_am.cpp` implementing `IndexAmDescriptor`, `GetIndexAmDescriptor`, `ParseIndexAccessMethod`, `AllIndexAmDescriptors`, and all formatting callbacks (initially reading the existing fields, updated seamlessly in Task 2 when `IndexCatalogEntry` switches to `am_spec`).
    - Create `tests/unit/index_am_test.cpp` and register `src/catalog/index_am.cpp` (`rocksql_storage`) + `tests/unit/index_am_test.cpp` (`rocksql_storage_txn_tests`) in `CMakeLists.txt`.

**Interfaces:**
- Produces:
  ```cpp
  struct IndexAmSpec {
    virtual ~IndexAmSpec() = default;
    [[nodiscard]] virtual IndexAccessMethod method() const noexcept = 0;
    [[nodiscard]] virtual bool Equals(
        const IndexAmSpec& other) const noexcept = 0;
  };

  struct IndexAmDescriptor {
    IndexAccessMethod method = IndexAccessMethod::BTREE;
    std::string_view sql_name;            // "btree", "hnsw", "bm25", "trigram"
    std::string_view display_name;        // "B-Tree", "HNSW", "BM25", "trigram"
    int64_t pg_am_oid = 0;                // 403, 600, 601, 602
    std::optional<SidecarKind> sidecar_kind;
    bool supports_unique = false;
    bool supports_ordering = false;
    bool supports_with_options = false;
    bool supports_opclass = false;
    uint32_t min_key_columns = 1;
    uint32_t max_key_columns = 1;
    std::string (*format_key_column_suffix)(const IndexCatalogEntry&,
                                            size_t col_pos) = nullptr;
    std::string (*format_with_clause)(const IndexCatalogEntry&) = nullptr;
    std::vector<std::string> (*format_reloptions)(
        const IndexCatalogEntry&) = nullptr;
  };

  const IndexAmDescriptor& GetIndexAmDescriptor(IndexAccessMethod am) noexcept;
  std::optional<IndexAccessMethod> ParseIndexAccessMethod(
      std::string_view raw) noexcept;
  std::span<const IndexAmDescriptor> AllIndexAmDescriptors() noexcept;
  ```

- [ ] **Step 1: Add `IndexAmSpec` base and create `src/catalog/index_am.{hpp,cpp}`**

1. Add `struct IndexAmSpec` to `src/catalog/catalog_types.hpp` with thorough doc comments explaining its immutability and zero-`dynamic_cast` contract.
2. Create `src/catalog/index_am.hpp` and `src/catalog/index_am.cpp` with detailed file banners, logical blank lines, the static 4-AM descriptor table (`403`, `600`, `601`, `602`), `ParseIndexAccessMethod`, and the formatting callbacks.
3. Add `src/catalog/index_am.cpp` to `rocksql_storage` in `CMakeLists.txt`.

- [ ] **Step 2: Write unit tests in `tests/unit/index_am_test.cpp` and verify**

1. Create `tests/unit/index_am_test.cpp` and add it to `rocksql_storage_txn_tests` in `CMakeLists.txt`.
2. Test all 4 descriptors, OID parity (`403`, `600`, `601`, `602`), `ParseIndexAccessMethod` (empty, mixed-case, unknown), `format_key_column_suffix`, `format_with_clause`, and `format_reloptions`.
3. Run:
   ```bash
   python3 scripts/check_layer_deps.py
   cmake --build build --target rocksql_storage_txn_tests -j
   ./build/rocksql_storage_txn_tests --gtest_filter="IndexAmTest.*"
   ```
   Expected: zero warnings, `check_layer_deps.py` passes (0 SCCs), all `IndexAmTest.*` pass.

- [ ] **Step 3: Commit**

```bash
git add src/catalog/catalog_types.hpp src/catalog/index_am.hpp src/catalog/index_am.cpp tests/unit/index_am_test.cpp CMakeLists.txt
git commit -m "feat(catalog): add IndexAmSpec base and IndexAmDescriptor registry for all four access methods"
```

---

### Task 2: Lift `sidecar_artifact_id` & Migrate `IndexCatalogEntry` / `CreateIndexRequest` to `std::shared_ptr<const IndexAmSpec>`

**Files:**
- Modify: `src/catalog/catalog_types.hpp`, `src/catalog/index_am.hpp`, `src/catalog/index_am.cpp`, `src/catalog/catalog_codec.cpp`, `src/catalog/catalog_store.cpp`, `src/catalog/catalog_ddl_index_seq.cpp`, `src/catalog/catalog_ddl_table.cpp`, `src/catalog/pg_catalog/live_tables.cpp`, `src/catalog/pg_catalog/pg_formatters.cpp`, `src/vector_index/vector_index.hpp`, `src/vector_index/vector_index.cpp`, `src/vector_index/vector_index_manager.cpp`, `src/text_index/text_index.hpp`, `src/text_index/text_index.cpp`, `src/text_index/text_index_manager.cpp`, `src/plan/explain.cpp`, `src/execution/operators/{vector,bm25,trigram}_index_scan.cpp`, `src/optimizer/{cbo/cost_model_physical,physical/physical_scan_candidates,physical/physical_trigram_candidates,point_planner}.cpp`, `src/binder/bind_ddl.cpp`, `src/ddl/{ddl_executor,alter_table_columns,alter_table_rewrite}.cpp`, `src/server/session_utility.cpp`, `tests/unit/{vector_optimizer_test,bm25_optimizer_test,index_am_test}.cpp`

**Interfaces:**
- Produces:
  - `src/catalog/catalog_types.hpp`: `IndexCatalogEntry` & `CreateIndexRequest` hold ONLY `access_method`, `uint64_t sidecar_artifact_id = 0`, and `std::shared_ptr<const IndexAmSpec> am_spec` (plus `SpecAs<T>()`, `IsSidecarIndex()`, `SidecarKindOpt()`, `SidecarArtifactId()`, `SetSidecarArtifactId()`, `TextArtifactId()`, and deep value `operator==`). Zero `HnswIndexSpec` / `Bm25IndexSpec` / `TrigramIndexSpec` definitions remain in `catalog_types.hpp`.
  - `src/catalog/index_am.hpp`: defines concrete `final` `HnswIndexSpec`, `Bm25IndexSpec`, and `TrigramIndexSpec` deriving from `IndexAmSpec` (with `artifact_id` removed since it is now lifted onto `IndexCatalogEntry` / `CreateIndexRequest`).

- [ ] **Step 1: Move concrete AM spec structs to `src/catalog/index_am.hpp` and finalize `IndexCatalogEntry` / `CreateIndexRequest` in `src/catalog/catalog_types.hpp`**

1. Move `HnswIndexSpec`, `Bm25IndexSpec`, and `TrigramIndexSpec` into `src/catalog/index_am.hpp` as `final` subclasses of `IndexAmSpec` (with `kAccessMethod`, `method()`, `Equals()`, and `operator== = default`, and without duplicated `artifact_id`).
2. In `src/catalog/catalog_types.hpp`, replace the 3 `std::optional<*IndexSpec>` members on `IndexCatalogEntry` and `CreateIndexRequest` with `uint64_t sidecar_artifact_id = 0;` and `std::shared_ptr<const IndexAmSpec> am_spec;`, implement `SpecAs<T>()`, `SidecarKindOpt()`, `IsSidecarIndex()`, `SidecarArtifactId()`, `SetSidecarArtifactId()`, `TextArtifactId()`, and value-based `IndexCatalogEntry::operator==`.
3. Update `IndexCatalogEntry` constructor to `(iid, tid, schema, name, unique, keys, created_ts = 0, constraint = false, am = BTREE, uint64_t artifact_id = 0, std::shared_ptr<const IndexAmSpec> spec = nullptr)`.

- [ ] **Step 2: Migrate all 30 call sites across `src/` and `tests/`**

1. Add `#include "catalog/index_am.hpp"` only in files that inspect AM-specific parameters (`SpecAs<HnswIndexSpec>()`, `SpecAs<Bm25IndexSpec>()`, `SpecAs<TrigramIndexSpec>()`) or construct concrete specs (`std::make_shared<HnswIndexSpec>(...)`, etc.).
2. Update `catalog_codec.cpp` to map `idx.sidecar_artifact_id` ↔ `*_pb.artifact_id()` and `idx.am_spec` ↔ `hnsw_spec` / `bm25_spec` / `trigram_spec` (Protobuf wire format 100% unchanged).
3. Update `vector_index/`, `text_index/`, `plan/explain.cpp`, `execution/operators/`, `optimizer/`, `binder/`, `ddl/`, `server/session_utility.cpp`, and `tests/unit/` to use `sidecar_artifact_id` and `SpecAs<T>()`.
4. Extend `tests/unit/index_am_test.cpp` to test `SpecAs<T>()` type-safety (returns `nullptr` on mismatch or `nullptr` `am_spec`), value `operator==` across distinct `shared_ptr` instances, COW refcount sharing, and `sidecar_artifact_id` / `SidecarKindOpt()` helpers.

- [ ] **Step 3: Format, verify firewall, build all targets, and run index tests**

Run:
```bash
python3 scripts/check_layer_deps.py
cmake --build build -j
cmake --build build --target format-check
./build/rocksql_storage_txn_tests --gtest_filter="IndexAmTest.*:CatalogIndexTest.*:CatalogCodecTest.*"
./build/rocksql_frontend_opt_tests --gtest_filter="*Vector*:*Bm25*:*Trigram*"
./build/rocksql_integration_tests --gtest_filter="VectorSqlTest.*:VectorSearchIntegrationTest.*:Bm25HybridIntegrationTest.*:TrigramIndexIntegrationTest.*"
```
Expected: zero `src/` warnings, `format-check` clean, `check_layer_deps.py` passes (0 SCCs, zero `dynamic_cast`), all tests PASS.

- [ ] **Step 4: Commit**

```bash
git add src/ tests/
git commit -m "refactor(catalog): lift sidecar_artifact_id and replace optional AM specs with open IndexAmSpec handle"
```

---

### Task 3: Migrate `pg_catalog` (`pg_am`, `pg_class`, `pg_get_indexdef`) to `IndexAmDescriptor`

**Files:**
- Modify: `src/catalog/pg_catalog_virtual.hpp`, `src/catalog/pg_catalog/static_tables.cpp`, `src/catalog/pg_catalog/live_tables.cpp`, `src/catalog/pg_catalog/pg_formatters.cpp`

**Interfaces:**
- Consumes: `AllIndexAmDescriptors()`, `GetIndexAmDescriptor(idx.access_method)` (`pg_am_oid`, `sql_name`, `format_key_column_suffix`, `format_with_clause`, `format_reloptions`).

- [ ] **Step 1: Drive `pg_am`, `pg_class`, and `pg_get_indexdef` from `IndexAmDescriptor`**

1. `src/catalog/pg_catalog/static_tables.cpp` (`MaterializePgAm`): emit `heap` (`kHeapAmOid`), then loop over `AllIndexAmDescriptors()` to emit all index AM rows (`pg_am_oid`, `sql_name`, `0`, `"i"`).
2. `src/catalog/pg_catalog/live_tables.cpp` (`MaterializePgClass`): replace the 50-line AM ternary + 3-branch `reloptions` builder with `GetIndexAmDescriptor(idx.access_method)` (`am_desc.pg_am_oid` + `am_desc.format_reloptions(idx)`).
3. `src/catalog/pg_catalog/pg_formatters.cpp` (`FormatPgIndexDef`): collapse the 86-line 4-branch `IsHnsw`/`IsBm25`/`IsTrigram`/B-Tree formatting logic into one unified descriptor-driven formatter using `am.sql_name`, `am.format_key_column_suffix(idx, pos)`, and `am.format_with_clause(idx)`.
4. Keep `kBtreeAmOid`/`kHnswAmOid`/`kBm25AmOid`/`kTrigramAmOid` in `src/catalog/pg_catalog_virtual.hpp` synced with `index_am.cpp` (verified by `IndexAmTest`).

- [ ] **Step 2: Format, build, and verify `pg_catalog` & SQL parity**

Run:
```bash
python3 scripts/check_layer_deps.py
cmake --build build --target rocksql_storage_txn_tests rocksql_server_wire_tests rocksql_integration_tests sqllogictest_suite -j
cmake --build build --target format-check
./build/rocksql_server_wire_tests --gtest_filter="VirtualCatalogTest.*"
./build/rocksql_integration_tests --gtest_filter="PgCatalogTest.*:VectorSqlTest.*:Bm25HybridIntegrationTest.*:TrigramIndexIntegrationTest.*"
./build/sqllogictest_suite --gtest_filter="*pg_catalog*:*transactional_ddl*"
```
Expected: zero diffs in `pg_am`, `pg_class.reloptions`, and `pg_get_indexdef` across all 4 AMs.

- [ ] **Step 3: Commit**

```bash
git add src/catalog/
git commit -m "refactor(pg_catalog): drive pg_am, pg_class reloptions, and pg_get_indexdef from IndexAmDescriptor"
```

---

### Task 4: Migrate Binder, Catalog DDL, and Alter/DDL Executor + Open-Closed Firewall Guard + Full Green Gate

**Files:**
- Modify: `src/binder/bind_ddl.cpp`, `src/catalog/catalog_ddl_index_seq.cpp`, `src/catalog/catalog_ddl_table.cpp`, `src/ddl/ddl_executor.cpp`, `src/ddl/alter_table_columns.cpp`, `src/ddl/alter_table_rewrite.cpp`, `scripts/check_layer_deps.py`

**Interfaces:**
- Consumes: `ParseIndexAccessMethod`, `GetIndexAmDescriptor`, `IndexCatalogEntry::IsSidecarIndex()`, `SidecarKindOpt()`, `sidecar_artifact_id`.
- Produces: Firewall guard in `scripts/check_layer_deps.py` ensuring `src/catalog/catalog_types.hpp` never reintroduces concrete AM spec types (`HnswIndexSpec`, `Bm25IndexSpec`, `TrigramIndexSpec`) or parallel `std::optional<*IndexSpec>` fields.

- [ ] **Step 1: Refactor `BindCreateIndex` in `src/binder/bind_ddl.cpp` to use `ParseIndexAccessMethod` and `IndexAmDescriptor`**

1. Replace the manual lowercase + 4-boolean AM dispatch with `ParseIndexAccessMethod(stmt.access_method)` → `FEATURE_NOT_SUPPORTED` when `std::nullopt`.
2. Fetch `const IndexAmDescriptor& am = GetIndexAmDescriptor(req.access_method);` and run shared capability checks uniformly before per-AM column-type and `WITH`-option parsing:
   - `stmt.is_unique && !am.supports_unique` → `FEATURE_NOT_SUPPORTED`
   - `stmt.columns.size() < am.min_key_columns || stmt.columns.size() > am.max_key_columns` → `FEATURE_NOT_SUPPORTED`
   - `col.is_desc && !am.supports_ordering` → `FEATURE_NOT_SUPPORTED`
   - `!col.opclass.empty() && !am.supports_opclass` → `UNDEFINED_OBJECT`
   - `!stmt.with_options.empty() && !am.supports_with_options` → `FEATURE_NOT_SUPPORTED`
3. Construct `req.am_spec = std::make_shared<HnswIndexSpec>(...)` / `Bm25IndexSpec` / `TrigramIndexSpec` cleanly while keeping exact SQLSTATEs and clear error messages.

- [ ] **Step 2: Simplify sidecar artifact lifecycle loops in `catalog_ddl_*`, `alter_table_*`, and `ddl_executor`**

1. `src/catalog/catalog_ddl_index_seq.cpp`: use `new_index.IsSidecarIndex()` instead of the 3-way `access_method` check, and use `cidx.SidecarKindOpt()` + `cidx.sidecar_artifact_id` on drop.
2. `src/catalog/catalog_ddl_table.cpp`: collapse 3-branch artifact rotation (`TruncateTableInTxn`) and retirement (`DropTableInTxn`, `FinalizeTableRewriteInTxn`) using `idx.IsSidecarIndex()`, `idx.SidecarKindOpt()`, and `idx.sidecar_artifact_id`.
3. `src/ddl/ddl_executor.cpp`, `src/ddl/alter_table_columns.cpp`, `src/ddl/alter_table_rewrite.cpp`: collapse 3-branch artifact rotation & retirement using `idx.IsSidecarIndex()`, `idx.SidecarKindOpt()`, `idx.sidecar_artifact_id`, and clean `IndexCatalogEntry` construction.
4. Add a concise check in `scripts/check_layer_deps.py` asserting `src/catalog/catalog_types.hpp` contains zero concrete AM spec definitions or `std::optional<*IndexSpec>` fields (enforcing the open-closed `IndexAmSpec` boundary permanently).

- [ ] **Step 3: Run Full Phase 3 Green Gate**

Run:
```bash
python3 scripts/check_layer_deps.py
cmake --build build -j
cmake --build build --target format-check
ctest --test-dir build --output-on-failure -LE e2e -j 8
```
Expected:
- `check_layer_deps.py` passes with 0 errors and **0 SCCs** (and zero `dynamic_cast`).
- Zero `src/` build warnings across all 6 libraries, server, tests, and benchmarks.
- `format-check` passes with 0 diffs.
- `ctest --test-dir build --output-on-failure -LE e2e -j 8` passes **100%** (all 1,353+ tests).

- [ ] **Step 4: Commit**

```bash
git add src/binder/ src/catalog/ src/ddl/ scripts/check_layer_deps.py
git commit -m "refactor(ddl,binder): drive index validation and artifact rotation via IndexAmDescriptor and sidecar_artifact_id"
```
