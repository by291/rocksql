# Virtual `pg_catalog` & PG Wire Cohesion Refactor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reorganize both RockSQL's virtual `pg_catalog` metadata relations and its PostgreSQL v3 wire/connection layer around self-contained, entity-cohesive modules — eliminating `VirtualTableKind` enum indirection, `cost_model.cpp`'s 20-case virtual-table switch, `FrontendMessage`'s kitchen-sink struct, and `PgServer::ServeClientLoop`'s 150-line protocol dispatch chain.

**Architecture:**
1. **Task 1 (`pg_catalog`):** Replace `VirtualTableKind` / `StaticSchema` / `VirtualTableInfo` with `VirtualTable` + `VirtualCatalogRegistry` (with release-safe atomic `TryRegisterTable`) and split `pg_catalog_virtual.cpp` into `src/catalog/pg_catalog/{registry,live_tables,static_tables,empty_views,pg_formatters}.cpp` where every relation co-locates its schema, row estimate, and row materializer.
2. **Task 2 (`pg_wire` & `pg_server`):** Replace the flat `FrontendMessage` struct with a `std::variant` of 11 typed per-message structs, extract socket framing & `PacketBuffer`/`PayloadReader` into `src/server/wire_codec.{hpp,cpp}`, and extract per-connection protocol dispatch (`std::visit`) into `src/server/pg_connection.{hpp,cpp}` so `PgServer` manages only TCP listening and thread lifecycle.

**Tech Stack:** C++20, CMake + Ninja + vcpkg (`--preset default`), GoogleTest (`GTest::gtest_main`), CTest (36 suites total including 4 live `psql` 18 E2E tests).

**Spec:** `docs/superpowers/specs/2026-11-28-virtual-catalog-and-wire-refactor-design.md`

## Global Constraints

- C++20, zero compiler warnings under `-Wall -Wextra -Wpedantic` across all targets.
- Mandatory user coding style: clean, readable code with **logical blank lines** separating conceptual blocks and **rich, thorough explanatory comments** throughout every new and modified file.
- Work directly on `main` (explicit user consent).
- Zero runtime SQL, `pg_catalog`, `EXPLAIN`, cost-estimation, or PG v3 wire behavior changes.
- Always-active (`-DNDEBUG`-safe) atomic validation in `VirtualCatalogRegistry::TryRegisterTable`; `RegisterTable` aborts on stderr if any built-in fails validation.
- No cross-TU static constructor registration magic; explicit deterministic registrar calls inside `VirtualCatalogRegistry::Instance()`.
- No raw C++ exceptions crossing engine or wire boundaries.

## Review Focus

1. **Virtual table schema-to-row alignment**: every materialized row in `live_tables.cpp` (`pg_class`, `pg_attribute`, `pg_index`) and `static_tables.cpp` (`pg_namespace`, `pg_type`, `pg_am`, `pg_collation`, `pg_roles`) must have the exact column count and types matching its adjacent `constexpr VirtualColumnDef` array.
2. **Release-safe registry invariants & null-table guards**: `TryRegisterTable` must reject empty names, empty column spans, duplicate column names, and duplicate table names atomically even in `-DNDEBUG`; `EstimateVirtualTableRows`, `MaterializeVirtualTableRows`, `Explain`, `Planner`, `PhysicalVirtualScan`, and `BoundTableRefEquals` must all safely handle `nullptr`.
3. **PG v3 pipelined Extended Query error recovery**: `PgConnection` must preserve exact skip-until-`Sync` (`'S'`) / reset-on-`SimpleQuery` (`'Q'`) semantics, emit exactly one `ErrorResponse` per pipelined failure, handle `08P01` `PROTOCOL_VIOLATION` via `session->OnProtocolError()`, and keep stream framing aligned.
4. **Protocol edge cases on `std::variant` messages**: clean EOF (`EofMsg`), `Terminate` (`TerminateMsg`), `Flush` (`FlushMsg`), `EmptyQueryResponse`, `PortalSuspended`, and `UnknownMsg` (formatting NUL/control bytes safely via `FormatWireMessageType` so `ErrorResponse` fields cannot be corrupted).
5. **Header hygiene & zero copy overhead**: `VirtualTable::columns` stores `std::span<const VirtualColumnDef>` directly (no `StaticSchema<...>` wrapper and no `BuildVirtualTableInfos()` copy); `wire_codec.hpp` stays private to `src/server/` and never leaks into public engine headers.

---

### Task 1: Vertical Cohesion Refactor of Virtual `pg_catalog` (`src/catalog/pg_catalog/`)

**Files:**
- Modify: `src/catalog/pg_catalog_virtual.hpp`
- Delete: `src/catalog/pg_catalog_virtual.cpp`
- Create: `src/catalog/pg_catalog/registry.cpp`
- Create: `src/catalog/pg_catalog/live_tables.cpp`
- Create: `src/catalog/pg_catalog/static_tables.cpp`
- Create: `src/catalog/pg_catalog/empty_views.cpp`
- Create: `src/catalog/pg_catalog/pg_formatters.cpp`
- Create: `tests/unit/virtual_catalog_test.cpp`
- Modify: `src/binder/bound_stmt.hpp:161-177`
- Modify: `src/binder/bound_expr_utils.cpp:85-92,200-208`
- Modify: `src/binder/binder.cpp:106-113`
- Modify: `src/binder/bind_select.cpp:39-49,177-235`
- Modify: `src/planner/logical_plan.hpp:140-155`
- Modify: `src/planner/physical_plan.hpp:91-105`
- Modify: `src/planner/planner.cpp:96-114,142-146,430-436`
- Modify: `src/planner/explain.cpp:498-515`
- Modify: `src/optimizer/cost_model.cpp:894-946,1165-1174`
- Modify: `src/execution/operator.hpp:172-190`
- Modify: `src/execution/pipeline.cpp:186-195`
- Modify: `src/execution/operators/virtual_scan.cpp`
- Modify: `CMakeLists.txt`

**Interfaces:**
- Produces (`src/catalog/pg_catalog_virtual.hpp`):
  - `using VirtualRowEstimateFn = double (*)(const Catalog* catalog) noexcept;`
  - `using VirtualMaterializeFn = std::vector<std::vector<Value>> (*)(const Catalog* catalog, std::span<const uint32_t> projected_col_indices);`
  - `struct VirtualTable { std::string_view name; std::span<const VirtualColumnDef> columns; VirtualRowEstimateFn estimate_rows = nullptr; VirtualMaterializeFn materialize = nullptr; };`
  - `class VirtualCatalogRegistry`: `VirtualCatalogRegistry() = default`, `static const VirtualCatalogRegistry& Instance()`, `[[nodiscard]] Status TryRegisterTable(VirtualTable table)`, `void RegisterTable(VirtualTable table)`, `[[nodiscard]] const VirtualTable* Lookup(std::string_view name) const noexcept`, `[[nodiscard]] const std::vector<std::unique_ptr<VirtualTable>>& AllTables() const noexcept`
  - `[[nodiscard]] const VirtualTable* LookupVirtualCatalogTable(std::string_view name) noexcept;`
  - `[[nodiscard]] double EstimateVirtualTableRows(const VirtualTable* table, const Catalog* catalog) noexcept;`
  - `[[nodiscard]] std::vector<std::vector<Value>> MaterializeVirtualTableRows(const VirtualTable* table, const Catalog* catalog, std::span<const uint32_t> projected_col_indices);`
  - `[[nodiscard]] std::vector<Value> ProjectVirtualRow(std::span<const Value> full_row, std::span<const uint32_t> projected_col_indices);`
  - Internal registrars in `namespace rocksql::pg_catalog_detail`: `RegisterLivePgCatalogTables`, `RegisterStaticPgCatalogTables`, `RegisterEmptyPgCatalogViews`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/virtual_catalog_test.cpp` and register `virtual_catalog_test` in `CMakeLists.txt`**

Cover:
- `VirtualCatalogTest.AllBuiltinsRegisteredAndAligned`: asserts `AllTables().size() == 20`; every entry has non-empty unique `name`, non-empty unique column names, `Lookup(entry->name) == entry.get()`, and every non-empty static table produces rows whose full column width matches `entry->columns.size()`.
- `VirtualCatalogTest.TryRegisterTableValidatesAtomically`: local `VirtualCatalogRegistry reg;` rejects empty name, empty column span, empty column name, duplicate column name, and duplicate table name without mutating `AllTables()` or `Lookup()`.
- `VirtualCatalogTest.EstimatesAndNullSafety`: verifies `EstimateVirtualTableRows` for `pg_namespace` (2.0), `pg_am` (2.0), `pg_collation` (1.0), `pg_type` (11.0), `pg_roles` (1.0), `pg_attrdef` (0.0), `pg_class` with `catalog == nullptr` (16.0), and `nullptr` table safety in both `EstimateVirtualTableRows` (0.0) and `MaterializeVirtualTableRows` (empty).

- [ ] **Step 2: Run build to confirm `virtual_catalog_test` fails before `VirtualCatalogRegistry` exists**

Run: `cmake --build --preset default --target virtual_catalog_test`
Expected: FAIL (`VirtualCatalogRegistry` / `VirtualTable` undeclared).

- [ ] **Step 3: Implement `pg_catalog_virtual.hpp` and `src/catalog/pg_catalog/{registry,live_tables,static_tables,empty_views,pg_formatters}.cpp`, delete `pg_catalog_virtual.cpp`**

Keep each relation's schema, row estimator, and materializer strictly adjacent in `live_tables.cpp` and `static_tables.cpp`, keep the 12 empty compatibility views concise in `empty_views.cpp`, and move `FormatPgTypeName`, `LookupPgTypeOidByName`, `FormatPgIndexDef`, and `IsPgRelationPublishable` into `pg_formatters.cpp`.

- [ ] **Step 4: Rewire all `VirtualTableKind` consumers to `const VirtualTable*` and update `CMakeLists.txt`**

Update `bound_stmt.hpp`, `bound_expr_utils.cpp`, `binder.cpp`, `bind_select.cpp`, `logical_plan.hpp`, `physical_plan.hpp`, `planner.cpp`, `explain.cpp`, `cost_model.cpp` (delete `EstimateVirtualScanRows` switch), `operator.hpp`, `pipeline.cpp`, and `virtual_scan.cpp`.

- [ ] **Step 5: Build and run `virtual_catalog_test` + related suites**

Run:
- `cmake --build --preset default` (expect 0 warnings under `-Wall -Wextra -Wpedantic`)
- `ctest --preset default -R '^(virtual_catalog_test|m4_pg_catalog_test|m3_optimizer_test|m2_planner_explain_test)$' --timeout 30 --output-on-failure` (expect 4/4 PASS)

- [ ] **Step 6: Commit**

```bash
git add CMakeLists.txt src/catalog/ src/binder/ src/planner/ src/optimizer/cost_model.cpp src/execution/ tests/unit/virtual_catalog_test.cpp
git commit -m "refactor(catalog): replace VirtualTableKind with cohesive VirtualTable registry and category modules"
```

---

### Task 2: Typed `std::variant` PG Wire Messages, `wire_codec`, and `PgConnection` Extraction

**Files:**
- Modify: `src/server/pg_wire.hpp`
- Create: `src/server/wire_codec.hpp`
- Create: `src/server/wire_codec.cpp`
- Modify: `src/server/pg_wire.cpp`
- Create: `src/server/pg_connection.hpp`
- Create: `src/server/pg_connection.cpp`
- Modify: `src/server/pg_server.cpp`
- Modify: `tests/unit/pg_wire_test.cpp`
- Modify: `tests/unit/m4_extended_wire_test.cpp`
- Modify: `CMakeLists.txt`

**Interfaces:**
- Produces (`src/server/pg_wire.hpp`):
  - Typed frontend message structs: `EofMsg`, `SimpleQueryMsg`, `ParseMsg`, `BindMsg`, `DescribeMsg`, `ExecuteMsg`, `CloseMsg`, `FlushMsg`, `SyncMsg`, `TerminateMsg`, `UnknownMsg`.
  - `using FrontendMessage = std::variant<EofMsg, SimpleQueryMsg, ParseMsg, BindMsg, DescribeMsg, ExecuteMsg, CloseMsg, FlushMsg, SyncMsg, TerminateMsg, UnknownMsg>;`
- Produces (`src/server/wire_codec.hpp`, private to `src/server/`):
  - `namespace rocksql::wire_detail`: `IoError`, `ReadExact`, `ReadTypeByteOrEof`, `WriteAll`, `DrainBytes`, `PacketBuffer`, `PayloadReader`.
- Produces (`src/server/pg_connection.hpp`, private to `src/server/`):
  - `class PgConnection`: `static void Serve(int client_fd, uint32_t backend_pid, Database* db, const std::atomic<bool>& stop_requested);` with private per-message `Handle(...)` methods dispatched via `std::visit`.

- [ ] **Step 1: Update `tests/unit/pg_wire_test.cpp` and `tests/unit/m4_extended_wire_test.cpp` to expect typed `std::variant` message structs**

Update all `PgWire::ReadMessage` assertions in both files to verify `std::holds_alternative<T>` and extract fields via `std::get<T>` (`SimpleQueryMsg`, `ParseMsg`, `BindMsg`, `DescribeMsg`, `ExecuteMsg`, `CloseMsg`, `FlushMsg`, `SyncMsg`, `TerminateMsg`, `EofMsg`, `UnknownMsg`).

- [ ] **Step 2: Run build to confirm wire tests fail before typed variant messages exist**

Run: `cmake --build --preset default --target pg_wire_test`
Expected: FAIL (`SimpleQueryMsg` / `UnknownMsg` / `EofMsg` undeclared).

- [ ] **Step 3: Implement `src/server/wire_codec.{hpp,cpp}`, update `src/server/pg_wire.{hpp,cpp}`, and extract `src/server/pg_connection.{hpp,cpp}`**

- Extract exact socket I/O, `PacketBuffer`, and `PayloadReader` into `src/server/wire_codec.{hpp,cpp}`.
- Update `src/server/pg_wire.hpp` and `src/server/pg_wire.cpp` to return typed `FrontendMessage` variant alternatives cleanly.
- Extract `PgConnection` into `src/server/pg_connection.{hpp,cpp}` using `std::visit` to dispatch each message type while preserving exact pipelined `in_extended_error_` recovery, `OnProtocolError()`, `FormatWireMessageType`, and `ReadyForQuery` semantics.
- Simplify `PgServer::ServeClientLoop` in `src/server/pg_server.cpp` to delegate directly to `PgConnection::Serve(client_fd, backend_pid, db_, stop_requested_)`.
- Add `src/server/wire_codec.cpp` and `src/server/pg_connection.cpp` to `CMakeLists.txt`.

- [ ] **Step 4: Build and run full 36-suite CTest verification**

Run:
- `cmake --build --preset default` (expect 0 compiler warnings under `-Wall -Wextra -Wpedantic`)
- `ctest --preset default -E 'psql_.*_test' --timeout 30 --output-on-failure` (expect 32/32 PASS)
- `ctest --preset default -R 'psql_.*_test' --timeout 30 --output-on-failure` (expect 4/4 PASS)

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/server/ tests/unit/pg_wire_test.cpp tests/unit/m4_extended_wire_test.cpp
git commit -m "refactor(server): use typed std::variant PG wire messages and extract wire_codec and PgConnection"
```
