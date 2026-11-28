# Virtual `pg_catalog` & PostgreSQL Wire Protocol Cohesion Refactor Design

## 1. Intent & Why

Two subsystems currently suffer from the same structural anti-pattern — slicing independent entities horizontally by technical phase instead of organizing vertically by entity:

1. **Virtual `pg_catalog` (`src/catalog/pg_catalog_virtual.{hpp,cpp}`):**
   - Reading or editing one relation (e.g., `pg_class`) requires jumping across 4 distant locations: static column arrays lumped together at lines 41–300, row materializers 300 lines below (lines 322–725), `kVirtualTableRegistry` with unnecessary `StaticSchema<...>` template function-pointer indirection and a duplicate `BuildVirtualTableInfos()` copy (lines 731–886), plus a separate 20-case `switch (VirtualTableKind)` in `src/optimizer/cost_model.cpp:894-929` and unrelated type/index formatters appended at lines 903–1070.
2. **PostgreSQL v3 Wire Protocol (`src/server/pg_wire.{hpp,cpp}`, `src/server/pg_server.cpp`):**
   - `FrontendMessage` (`pg_wire.hpp:65-81`) is a flat kitchen-sink struct mixing fields from 9 distinct protocol messages (`'Q'`, `'P'`, `'B'`, `'D'`, `'E'`, `'C'`, `'H'`, `'S'`, `'X'`).
   - `pg_wire.cpp` (1,023 lines) mixes low-level socket framing (`PacketBuffer` / `PayloadReader`) with message codecs, while `PgServer::ServeClientLoop` (`pg_server.cpp:418-612`) mixes TCP thread lifecycle with a 150-line chain of `if (msg.type == ...)` protocol dispatch blocks. Adding future PG v3 messages (authentication `'p'`, `COPY` `'d'/'c'/'f'`, binary format, `CancelRequest`) would compound this coupling.

This refactor reorganizes both subsystems around self-contained, entity-cohesive units with zero runtime SQL/wire behavior changes.

## 2. Scope, Non-Goals & Constraints

### Goals
- **Part 1 (`pg_catalog`):**
  - Replace `enum class VirtualTableKind`, `StaticSchema<...>`, and duplicate `VirtualTableInfo` copies with a self-contained `VirtualTable` descriptor (`name`, direct `std::span<const VirtualColumnDef> columns`, `estimate_rows`, `materialize`) managed by `VirtualCatalogRegistry`.
  - Split `src/catalog/pg_catalog_virtual.cpp` into cohesive modules under `src/catalog/pg_catalog/` where each table's schema, row estimator, and row builder live immediately adjacent to one another.
  - Eliminate the 20-case `switch (VirtualTableKind)` in `src/optimizer/cost_model.cpp`.
  - Enforce always-active (release/`-DNDEBUG`-safe) atomic registration validation via `TryRegisterTable` / `RegisterTable` (matching `FunctionRegistry`).
- **Part 2 (`pg_wire` & `pg_server`):**
  - Replace the flat `FrontendMessage` struct with a type-safe `std::variant` of per-message structs (`EofMsg`, `SimpleQueryMsg`, `ParseMsg`, `BindMsg`, `DescribeMsg`, `ExecuteMsg`, `CloseMsg`, `FlushMsg`, `SyncMsg`, `TerminateMsg`, `UnknownMsg`).
  - Separate low-level socket framing & binary codec primitives (`PacketBuffer`, `PayloadReader`, `ReadExact`, `WriteAll`, `DrainBytes`) into `src/server/wire_codec.{hpp,cpp}`.
  - Extract the per-connection PG v3 protocol loop & error-recovery state machine out of `PgServer` into `src/server/pg_connection.{hpp,cpp}` dispatching messages cleanly via `std::visit`.
- Preserve 100% of existing SQL, `pg_catalog`, `EXPLAIN`, cost-model, and PG v3 wire behavior (all existing CTest suites + live `psql` 18 E2E tests pass unchanged in behavior).
- Follow RockSQL's mandatory coding style: clean C++20, **logical blank lines** separating conceptual blocks, **rich explanatory comments**, and 0 warnings under `-Wall -Wextra -Wpedantic`.

### Non-Goals
- No new PostgreSQL wire features (no SCRAM auth, `COPY`, `CancelRequest`, or binary format code `1` yet — this refactor prepares clean extension seams for them).
- No new virtual `pg_catalog` tables or column changes.
- No changes to RocksDB storage, MVCC transactions, parser, binder expressions, or query operators beyond updating `VirtualTableKind` -> `const VirtualTable*`.

### Anti-Goals
- No cross-TU static constructor registration magic (`VirtualCatalogRegistry::Instance()` calls explicit category registrars deterministically).
- No extra heap copies when reading virtual table schemas (`std::span<const VirtualColumnDef>` points directly at `constexpr` column arrays).
- No raw C++ exceptions crossing engine or wire boundaries.

## 3. Approaches Considered

| Area | Approach | Trade-offs | Decision |
|---|---|---|---|
| **Virtual `pg_catalog`** | **A (Chosen):** Self-contained `VirtualTable` + `VirtualCatalogRegistry`, remove `VirtualTableKind` enum, split into `src/catalog/pg_catalog/{registry,live_tables,static_tables,empty_views,pg_formatters}.cpp` | Eliminates enum churn, `cost_model.cpp` 20-case switch, `StaticSchema` indirection, and schema/row separation; matches `src/function/` conventions | **Selected** |
| **Virtual `pg_catalog`** | **B:** Keep `VirtualTableKind` enum and only reorder blocks inside `pg_catalog_virtual.cpp` | Smaller diff, but still keeps central enum, `cost_model.cpp` switch, and 1,072-line mixed file | Rejected |
| **PG Wire & Server** | **A (Chosen):** `std::variant` typed `FrontendMessage` + `wire_codec.{hpp,cpp}` + `pg_connection.{hpp,cpp}` (`std::visit` dispatch) | Cleanly separates socket framing, typed message definitions, and connection state machine; requires minor test updates from `msg.field` to `std::get<T>(msg).field` | **Selected** |
| **PG Wire & Server** | **B:** Keep kitchen-sink `FrontendMessage` and only split helper functions out of `pg_server.cpp` | Avoids touching wire tests, but future protocol messages keep bloating one untyped struct | Rejected |

## 4. Detailed Architecture

### 4.1 Virtual `pg_catalog` (`src/catalog/pg_catalog_virtual.hpp` & `src/catalog/pg_catalog/`)

- **`src/catalog/pg_catalog_virtual.hpp`** (keeps existing include path):
  - Retains OID constants and inline helpers (`kPgCatalogNsOid`, `PgTableOid`, `PgPkIndexOid`, `PgIndexOid`, `EncodeNumericTypmod`, `HasExplicitPrimaryKey`, `VirtualUserColumnCount`).
  - Defines `struct VirtualColumnDef { std::string_view name; LogicalType type; };`.
  - Defines `struct VirtualTable`:
    ```cpp
    using VirtualRowEstimateFn = double (*)(const Catalog* catalog) noexcept;
    using VirtualMaterializeFn = std::vector<std::vector<Value>> (*)(
        const Catalog* catalog, std::span<const uint32_t> projected_col_indices);

    struct VirtualTable {
      std::string_view name;
      std::span<const VirtualColumnDef> columns;
      VirtualRowEstimateFn estimate_rows = nullptr;  // nullptr => 0.0 for empty views
      VirtualMaterializeFn materialize = nullptr;    // nullptr => empty compatibility view
    };
    ```
  - Defines `class VirtualCatalogRegistry`:
    - `VirtualCatalogRegistry() = default;`
    - `static const VirtualCatalogRegistry& Instance();`
    - `[[nodiscard]] Status TryRegisterTable(VirtualTable table);` (validates non-empty `name`, non-empty `columns`, non-empty unique column names, no duplicate table name — always active under `-DNDEBUG`, strictly atomic on failure).
    - `void RegisterTable(VirtualTable table);` (calls `TryRegisterTable`, prints stderr + `std::abort()` on failure).
    - `[[nodiscard]] const VirtualTable* Lookup(std::string_view name) const noexcept;`
    - `[[nodiscard]] const std::vector<std::unique_ptr<VirtualTable>>& AllTables() const noexcept;`
  - Convenience functions:
    - `[[nodiscard]] const VirtualTable* LookupVirtualCatalogTable(std::string_view name) noexcept;`
    - `[[nodiscard]] double EstimateVirtualTableRows(const VirtualTable* table, const Catalog* catalog) noexcept;`
    - `[[nodiscard]] std::vector<std::vector<Value>> MaterializeVirtualTableRows(const VirtualTable* table, const Catalog* catalog, std::span<const uint32_t> projected_col_indices);`
    - `[[nodiscard]] std::vector<Value> ProjectVirtualRow(std::span<const Value> full_row, std::span<const uint32_t> projected_col_indices);`
  - Retains `FormatPgTypeName`, `LookupPgTypeOidByName`, `FormatPgIndexDef`, `IsPgRelationPublishable` (and `namespace detail` alias).

- **Cohesive files under `src/catalog/pg_catalog/`** (deleting `src/catalog/pg_catalog_virtual.cpp`):
  - `registry.cpp`: `VirtualCatalogRegistry` implementation + `ProjectVirtualRow` + convenience wrappers. Calls `RegisterLivePgCatalogTables`, `RegisterStaticPgCatalogTables`, `RegisterEmptyPgCatalogViews` explicitly.
  - `live_tables.cpp`: `pg_class`, `pg_attribute`, `pg_index` — each table keeps its `constexpr` column array, row builder, materializer, and row-count estimator immediately adjacent.
  - `static_tables.cpp`: `pg_namespace`, `pg_type`, `pg_am`, `pg_collation`, `pg_roles` — each table keeps its schema, row-count estimate, and static rows together.
  - `empty_views.cpp`: The 12 empty compatibility views (`pg_attrdef`, `pg_constraint`, `pg_inherits`, `pg_tablespace`, `pg_statistic_ext`, `pg_publication`, `pg_publication_namespace`, `pg_publication_rel`, `pg_policy`, `pg_rewrite`, `pg_trigger`, `pg_rules`) with concise schema declarations and registration.
  - `pg_formatters.cpp`: `FormatPgTypeName`, `LookupPgTypeOidByName`, `FormatPgIndexDef`, `IsPgRelationPublishable`.

- **Downstream wiring**:
  - `BoundVirtualTableRef` (`bound_stmt.hpp`), `LogicalVirtualScan` (`logical_plan.hpp`), `PhysicalVirtualScanNode` (`physical_plan.hpp`), `PhysicalVirtualScan` (`operator.hpp`, `virtual_scan.cpp`) hold `const VirtualTable* virtual_table`.
  - `src/optimizer/cost_model.cpp`: replaces `EstimateVirtualScanRows(VirtualTableKind, ...)` 20-case switch with `EstimateVirtualTableRows(scan.virtual_table, catalog)`.
  - `src/binder/bind_select.cpp`, `src/binder/binder.cpp`, `src/planner/planner.cpp`, `src/planner/explain.cpp`, `src/execution/operators/virtual_scan.cpp`: read `table->columns` directly (with null guards).

### 4.2 PostgreSQL Wire Protocol & Connection Handler (`src/server/`)

- **`src/server/pg_wire.hpp`**:
  - Defines typed frontend message structs:
    - `EofMsg {}`
    - `SimpleQueryMsg { std::string query; }`
    - `ParseMsg { std::string stmt_name; std::string query; std::vector<uint32_t> param_oids; }`
    - `BindMsg { std::string portal_name; std::string stmt_name; std::vector<int16_t> param_formats; std::vector<std::optional<std::string>> param_values; std::vector<int16_t> result_formats; }`
    - `DescribeMsg { char target = '\0'; std::string name; }`
    - `ExecuteMsg { std::string portal_name; uint32_t max_rows = 0; }`
    - `CloseMsg { char target = '\0'; std::string name; }`
    - `FlushMsg {}`
    - `SyncMsg {}`
    - `TerminateMsg {}`
    - `UnknownMsg { char type = '\0'; }`
  - `using FrontendMessage = std::variant<EofMsg, SimpleQueryMsg, ParseMsg, BindMsg, DescribeMsg, ExecuteMsg, CloseMsg, FlushMsg, SyncMsg, TerminateMsg, UnknownMsg>;`
  - Keeps `PgWire` static codec entry points (`ReadStartup`, `SendStartupOk`, `ReadMessage`, `Send*`, `DisableSigpipe`).

- **`src/server/wire_codec.{hpp,cpp}`** (private server framing/IO layer):
  - `IoError`, `ReadExact`, `ReadTypeByteOrEof`, `WriteAll`, `DrainBytes`, `PacketBuffer`, `PayloadReader`.

- **`src/server/pg_wire.cpp`**:
  - Pure PG v3 protocol message decoding (`ReadStartup`, `ReadMessage`, per-message decoders returning typed variant alternatives) and backend frame encoding (`SendStartupOk`, `SendQueryResult`, `SendPortalExecuteResult`, `Send*`).

- **`src/server/pg_connection.{hpp,cpp}`**:
  - `class PgConnection` encapsulates one client connection's lifecycle (`Serve(int client_fd, uint32_t backend_pid, Database* db, const std::atomic<bool>& stop_requested)`), owns `std::unique_ptr<Session>` and `in_extended_error_` state, and dispatches every `FrontendMessage` cleanly via `std::visit` to dedicated per-message `Handle(...)` methods.
  - `PgServer` (`src/server/pg_server.cpp`) delegates `ServeClientLoop` directly to `PgConnection::Serve(...)`, keeping `PgServer` focused exclusively on TCP listening, `accept()` loop, worker threads, and graceful shutdown.

## 5. Verification Strategy

1. Add `tests/unit/virtual_catalog_test.cpp` (`virtual_catalog_test` CTest target) verifying:
   - All 20 built-in virtual tables are registered with non-empty unique names and columns.
   - Always-active `TryRegisterTable` rejects empty names, empty column lists, duplicate column names, and duplicate table names atomically without mutating the registry.
   - `EstimateVirtualTableRows` and `MaterializeVirtualTableRows` handle `nullptr` safely and preserve exact row-estimate semantics (`pg_namespace` -> 2.0, `pg_type` -> 11.0, empty views -> 0.0, live tables -> `max(1.0, n * 4.0)`).
2. Update `tests/unit/pg_wire_test.cpp` and `tests/unit/m4_extended_wire_test.cpp` to assert typed `std::variant` message alternatives cleanly.
3. Build all targets with 0 compiler warnings under `-Wall -Wextra -Wpedantic`.
4. Run all 36/36 CTest suites (32 non-loopback + 4 live `psql` 18 E2E) and verify 100% pass.
