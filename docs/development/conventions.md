# Engineering Conventions, Lock Hierarchy & Extension Recipes

This guide documents RockSQL's global mutex lock-ordering DAG, mandatory C++20 runtime and compile-firewall invariants, and step-by-step recipes for extending the engine cleanly across SQL functions, GUCs, virtual catalog views, physical operators, and sidecar Index AMs.

Related documentation:
- [Build System & Testing](./testing.md)
- [Compile Firewalls & Dependency Rules](../architecture/compile-firewalls.md)
- [Unified Sidecar & Index AM Framework](../architecture/sidecar-framework.md)
- [Concurrency Control](../storage/concurrency-control.md)
- [Memory Governance](../runtime/memory-governance.md)

---

## 1. Global Engine Lock Hierarchy DAG

Every mutex in RockSQL belongs to a strict global partial order (zero cycles under TSan and production concurrency). **Never invert any edge in this DAG.**

```mermaid
flowchart TD
    L_MDL["LockManager MDL/Row<br/>L0: wfg_mu -> L1: txn_shards[0..63] asc -> L2: key_shards[0..63] asc"]
    C_SNAP["CatalogStore::snapshot_stripes_[0..63] (64x alignas(128) shared_mutex)<br/>(disjoint leaves: ryow_cache_mu_, replica_id_mu_, oldest_active_read_ts_mu_)"]
    T_Q["TxnManager::commit_queue_mu_"]
    T_LEAD["[TxnManager Stage 1 Active Leader Role]"]
    T_WAL["TxnManager::wal_sync_mu_"]
    T_PUB["TxnManager::publish_mu_"]
    SSI_G["SsiManager::graph_mu (SSI-L0 shared_mutex)"]
    SSI_S["SsiManager::table_shards[0..63].mu (SSI-L1 asc)"]
    SSI_T["SsiTxn::touched_tables_mu (SSI-L2 leaf)"]
    ACT["ActiveTxnRegistry::Shard[0..63].mu (leaf)"]
    CS["ChangeStream::State::mu (leaf)"]
    WM["CommitWatermarkTracker::mu_ (leaf)"]
    SCHED["CooperativeScheduler::mu_ (strict leaf; never nests threads_mu_)"]
    MEM["OperatorMemoryPool::op_mu_ -> QueryMemoryPool::reparent_mu_ -> RootMemoryPool::oltp_reserve_mu_ / elastic_mu_ (leaves)"]

    L_MDL --> C_SNAP
    C_SNAP --> T_Q
    T_Q --> T_LEAD
    T_LEAD --> T_WAL
    T_WAL --> T_PUB
    T_PUB --> SSI_G
    T_PUB --> CS
    T_PUB --> WM
    SSI_G --> SSI_S
    SSI_S --> SSI_T
    SSI_G --> ACT
    T_Q -.-> WM
    L_MDL -.-> SCHED
    SSI_G -.-> SCHED
    T_PUB -.-> MEM
```

### Critical Cross-Subsystem Locking Rules

1. **`LockManager` internal 3-level DAG (`src/txn/lock_manager.hpp`)**:
   - Strictly `wfg_mu` (L0) -> `txn_shards[0..63].mu` (L1, ascending index) -> `key_shards[0..63].mu` (L2, ascending index).
   - Weak `RELATION` locks (`ACCESS_SHARE`, `ROW_EXCLUSIVE`) and table data-lock intents use PostgreSQL-style `FastPathStrongRelationLocks` (`1024` atomic buckets, `16` per-txn slots) under `TxnShard::mu` (L1) only with zero `KeyShard::mu` contention.
   - `strong_lock_counts_[b]` decrements and `cv.notify_all()` wakeups always run *after* releasing all `LockManager` mutexes.
2. **`SsiManager` internal 3-level DAG (`src/txn/ssi_manager.hpp`)**:
   - Strictly `graph_mu` (`std::shared_mutex`, SSI-L0) -> `table_shards[0..63].mu` (SSI-L1, sorted & deduplicated ascending) -> `SsiTxn::touched_tables_mu` (SSI-L2 leaf).
   - `RegisterTxnWithSnapshot` holds `unique_lock(graph_mu)` while sampling `ActiveTxnRegistry` (establishing `SsiManager::graph_mu -> ActiveTxnRegistry::Shard::mu`).
3. **`TxnManager` 3-stage pipelined commit DAG (`src/txn/txn_manager.hpp`)**:
   - Strictly `commit_queue_mu_` -> `[Stage 1 Leader Role]` -> `wal_sync_mu_` -> `publish_mu_` -> `{SsiManager::graph_mu, ChangeStream::State::mu, TableWriteTsTracker, CommitWatermarkTracker::mu_}`.
   - `commit_queue_mu_` is never held across MVCC validation, SSI calls, `CommitRequest::mu`, or RocksDB I/O.
   - Post-commit callbacks (`PostCommitMutationCallback`, `PostCommitSidecarDdlCallback`) execute strictly *after* `ReleaseOrHandoffLeader()`.
4. **`CatalogStore` leaf locks (`src/catalog/catalog_store.hpp`)**:
   - `snapshot_stripes_[0..63]`, `ryow_cache_mu_`, `replica_id_mu_`, and `oldest_active_read_ts_mu_` are never nested with each other (writers lock `snapshot_stripes_` in ascending `0..63` order). `oldest_active_read_ts_fn_` is copied and invoked strictly outside `oldest_active_read_ts_mu_`.
   - `pg_locks` snapshots `LockManager` and `SsiManager` independently so their mutexes are never nested with each other or with `Catalog`.
5. **Leaf schedulers, callbacks, and memory pools**:
   - `CooperativeScheduler::mu_` is a strict leaf mutex: while holding `mu_`, never run user tasks, destroy user captures, spawn/join `std::thread`, or lock `threads_mu_`. `OnExitBlocking` is strictly non-blocking so waking threads never park on `resume_cv_` while holding an external wait mutex.
   - `ScopedWaitCancelCallback` (`SessionActivity::SetWaitCancelCallback`) MUST be registered strictly outside `LockManager`/`SsiManager` mutexes, and `RequestCancel()`/`RequestTerminate()` always invoke `wait_cancel_cb_` and `on_terminate_` strictly outside `SessionActivity::mu_`.
   - `OperatorMemoryPool::op_mu_` -> `QueryMemoryPool::reparent_mu_` (`shared_lock`) -> `RootMemoryPool::oltp_reserve_mu_` / `elastic_mu_` are strict leaves.

---

## 2. Core C++20 & Runtime Engineering Invariants

1. **`OperatorMemoryPool` Member Declaration Order (CRITICAL)**:
   `OperatorMemoryPool` is non-copyable and non-movable so child containers (`TupleDataCollection`, `TrackedByteBuffer`, `TrackedReservation`, `WindowPartitionStore`, spill sets) safely retain raw `OperatorMemoryPool*` pointers. **Always declare `OperatorMemoryPool` BEFORE every container or buffer that references it** in any state struct/class so C++ reverse-order destruction releases tracked bytes while the pool is still alive.
2. **Zero-Exception Module Boundaries (`Status` / `Result<T>`)**:
   Engine modules never throw C++ exceptions across boundaries. Every fallible function returns `[[nodiscard]] Status` or `[[nodiscard]] Result<T>` carrying a standard `SqlState` (`src/common/base/status.hpp`). `Status::Error` guards against accidental `SqlState::OK`; third-party exceptions (`CLI11`, `std::bad_alloc`) are caught at narrow boundary wrappers.
3. **Zero Session/Query `thread_local` Globals**:
   All session context (`Transaction*`, `search_path`, `timezone_spec`, `ExecContext`, `CatalogView`) is passed explicitly — never via `thread_local` RAII guards — so queries migrate cleanly across `CooperativeScheduler` threads and parallel workers. `thread_local` is strictly confined by `scripts/check_layer_deps.py` to **7 mechanical files**:
   - `src/common/obs/blocking_wait_scope.cpp`
   - `src/common/obs/logging.cpp`
   - `src/common/types/geometry_geos.cpp`
   - `src/common/types/jsonb_codec.cpp`
   - `src/function/builtins/bytea_uuid.cpp`
   - `src/function/builtins/math.cpp`
   - `src/runtime/cooperative_scheduler.cpp`
4. **Zero RTTI `dynamic_cast<...>`**:
   `dynamic_cast` is forbidden across `src/`. Use explicit `kind` enum switches (`PhysicalPlanKind`, `PhysicalExprKind`, `ExtraTypeInfoKind`, `IndexAmKind`), virtual hooks, or CRTP (`ParallelSinkBase<Derived, SinkKind>`).
5. **Strict Third-Party Pimpl Isolation & Pure Logical IR**:
   - `<rocksdb/...>` is confined strictly to `storage/rocks_engine{,_io,_range}.cpp`, `storage/storage_perf.cpp`, private `storage/rocks_engine_internal.hpp`, and test-only `storage/rocks_engine_test_access.hpp` (`<= 2.5%` `.cpp` fan-in; zero `src/execution/` includes of `storage/rocks_engine.hpp`).
   - `.pb.h` / `<google/protobuf/...>` is confined strictly to `catalog/catalog_codec*.cpp`, `columnar/pax_encoder.cpp`, and `columnar/columnar_manifest.cpp`.
   - `<geos_c.h>` (`GEOS::geos_c`) is confined strictly to `common/types/geometry_geos.cpp` (GEOS C++ headers `<geos/...>` are banned).
   - `<CLI/...>` is confined strictly to `server/cli_config.cpp`; `<simdjson.h>`/`simdjson/*` to `common/types/`; `<re2/...>` to `common/base/text_utils.cpp`.
   - `<asio/...>` is confined strictly to `src/server/wire/`.
   - `<spdlog/...>` is confined strictly to `src/common/obs/logging.cpp`; `<zip.h>`/`<expat.h>`/`<zlib.h>` are confined strictly to `src/server/copy/copy_xlsx.cpp`.
   - `src/ddl/` and `src/execution/` must never invoke raw POSIX `::open`/`::lseek`/`::pread`/`::pwrite` (all spill I/O routes through `SpillEngine`).
   - All 5 sidecar engines (`columnar`, `vector_index`, `text_index`, `graph_index`, `spatial_index`) live in `rocksql_sidecars` sharing `src/sidecar/`, mutually isolated from each other and upper/RocksDB/Asio layers.
6. **ISO C++20 `-Wpedantic` 128-bit Integers**:
   Always use `rocksql::Int128` and `rocksql::UInt128` (`__extension__` typedefs in `src/common/types/type.hpp`), never bare `__int128`.
7. **Hash Containers (`ankerl::unordered_dense`)**:
   Prefer `ankerl::unordered_dense::{map,set}` with transparent hash/equality (`is_transparent`, `is_avalanching`) for hot lookup tables. Because `unordered_dense` is flat/vector-backed, store `std::unique_ptr<T>` values whenever callers require pointer stability across rehashes (as in `SsiManager::State::active_txns`).
8. **Pre-Commit Firewall Gate (`scripts/check_layer_deps.py`)**:
   Always run `python3 scripts/check_layer_deps.py` before committing. See [Compile Firewalls & Dependency Rules](../architecture/compile-firewalls.md) for the declarative 7-library / 24-module DAG, 12 third-party confinement rules, header fan-in ceilings, `*_internal.hpp` privacy, and 2,500-LOC TU-size advisory.

---

## 3. Step-by-Step Contributor Extension Recipes

### 3.1 Adding a Built-In SQL Function

RockSQL uses a **self-contained single-site registration architecture** inside `src/function/` (`rocksql_core`; `src/function/function_registry.hpp`, `src/function/builtins/`), so every built-in defines its metadata, AST-free binder (`FunctionBindInput` -> `FunctionBindResult`), and vectorized kernel (`FunctionContext`) together in one domain file with zero `parser/`, `binder/`, or `execution/` dependencies:

1. **Choose or create the domain module under `src/function/builtins/`**: Open the matching file (`math.cpp`, `string.cpp`, `bytea_uuid.cpp`, `datetime.cpp`, `datetime_construct.cpp`, `jsonb.cpp`, `array_funcs.cpp`, `array_ops.cpp`, `struct.cpp`, `vector_funcs.cpp`, `text_funcs.cpp`, `agg_numeric.cpp`, `agg_ordered.cpp`, `agg_collection.cpp`, `table.cpp`, `pg_catalog.cpp`, `sequence.cpp`).
2. **Define metadata, binder, and kernel together**: Implement the type binder (using `FunctionBindInput` / `FunctionBindResult` + `FuncArgHintFn` from `src/function/function_bind.hpp`) and vectorized evaluation kernel (using `FunctionContext` + `src/function/eval_helpers.hpp`), then register the complete descriptor in that module's `Register*Builtins(FunctionRegistry&)` entrypoint (invoked once during immutable `FunctionRegistry::Instance()` bootstrap).
3. **Verify**: `FunctionRegistry::Instance()` validates every descriptor, binder, and kernel atomically at bootstrap and locks the registry immutable. Add unit tests in `tests/unit/extended_types_functions_test.cpp` and `tests/unit/function_registry_test.cpp`, plus SQL coverage in `tests/sqllogictest/suites/`.

### 3.2 Adding a GUC Parameter

1. **State storage**: Add the field (with default) to `SessionGucs` (`src/server/session_config.hpp`) or `OptimizerToggles`/`OptimizerConfig`/`CostParameters` (`src/optimizer/optimizer_context.hpp`) for writable `USERSET` GUCs, or to `DbConfig` (`src/common/base/config.hpp`) for `POSTMASTER_RO` / CLI-seeded defaults. Update `SessionConfig::Initialize()` and `SessionGucs::operator==` (ensuring `PreparedStatement` plan-cache invalidation tracks optimizer-affecting GUCs).
2. **Descriptor registration**: Add a `GucDescriptor` entry (or use `MakeTimeoutGuc`, `MakeOptToggleBoolGuc`, `MakeOptConfigBoolGuc`, `MakeSessionBoolGuc`, `MakeCostParamGuc`) in `GucRegistry::GucRegistry()` (`src/server/guc_registry.cpp`).
3. **Optional CLI / Env / TOML flag**: Add the CLI11 option + `ROCKSQL_*` env name + range validator + `ValidateUnconsumedEnvVars` entry in `src/server/cli_config.cpp`.
4. **Verify**: Add unit/integration tests in `tests/unit/logging_cli_test.cpp` and `tests/integration/optimizer_guc_test.cpp`.

### 3.3 Adding a Virtual `pg_catalog` View

1. **Telemetry contract (if exposing live engine stats)**: Add a snapshot struct and virtual method to `EngineTelemetryProvider` (`src/common/obs/engine_telemetry.hpp`) and implement it on `Database` (`src/server/database.cpp`).
2. **Schema & Materializer**: Define `kMyViewCols[]` (`VirtualColumnDef`), `EstimateMyViewRows(...)`, and `MaterializeMyView(...)` (always projecting through `ProjectVirtualRow(full_row, projected_col_indices)`) in `src/catalog/pg_catalog/rocksql_telemetry_views.cpp` (for runtime/telemetry views, registered in `RegisterRocksqlTelemetryViews`) or `src/catalog/pg_catalog/pg_live_catalog_tables.cpp` (for schema metadata, registered in `RegisterLivePgCatalogTables`). `VirtualCatalogRegistry::TryRegisterTable()` enforces non-empty unique table and column names in all build modes.
3. **Verify**: Add coverage in `tests/unit/virtual_catalog_test.cpp` and `tests/integration/pg_catalog_test.cpp`.

### 3.4 Adding a Physical Execution Operator

1. **Physical IR & EXPLAIN (`src/plan/` in `rocksql_core`)**: Add a `PhysicalPlanKind` enumerator and `Physical*Node` struct in `src/plan/physical_plan.hpp` (keep strictly binder-free; update `ForEachPhysicalNodeExpr` if it holds `PhysicalExpr`s), and add its formatting case in `src/plan/explain.cpp`.
2. **Optimizer Cost & Lowering (`src/optimizer/` in `rocksql_frontend`)**: Add cost estimation in `src/optimizer/cbo/cost_model_physical.cpp` and lowering logic in `src/optimizer/physical/physical_optimizer.cpp` / `physical_scan_candidates.cpp` / `physical_dml_lowering.cpp` / `physical_planner.cpp` (preserving `PhysicalProperties` ordering/uniqueness propagation).
3. **Operator Implementation (`rocksql_execution`)**:
   - Create `src/execution/operators/<name>.hpp` and `.cpp` implementing `PhysicalSource`, `PhysicalOperator`, or `PhysicalSink` (`src/execution/operator_base.hpp`).
   - Declare `OperatorMemoryPool` **first** in any state struct owning tracked buffers; use `SpillEngine` for disk spilling; check `exec_ctx->CheckCancelled()` and `CooperativeScheduler` yield hooks in loops.
   - Never include `parser/`, `binder/`, `optimizer/`, `storage/rocks_engine.hpp`, or `<rocksdb/...>`.
4. **Pipeline Wiring & Build**: Wire the new `PhysicalPlanKind` in `src/execution/pipeline_builder_*.cpp` (without including umbrella `execution/operator.hpp`), add the `.cpp` to `rocksql_execution` in `CMakeLists.txt`, add unit + integration tests, and run `python3 scripts/check_layer_deps.py` + `ctest --test-dir build -LE e2e -j`.

### 3.5 Adding a New Index AM or Sidecar Engine

RockSQL's open-closed sidecar architecture (see [Unified Sidecar & Index AM Framework](../architecture/sidecar-framework.md)) keeps `catalog_types.hpp`, `Database`, `TxnManager`, and `DeferredDropQueue` free of AM-specific branching:

1. **Catalog AM Spec (`src/catalog/index_am.{hpp,cpp}`)**: Add the `IndexAmKind` enumerator, `IndexAmSpec` subclass, `IndexCatalogEntryPb::oneof am_spec` arm (lifted top-level `sidecar_artifact_id`), and `IndexAmDescriptor`. Never add concrete AM structs to `src/catalog/catalog_types.hpp`.
2. **Isolated Engine Directory (`src/<my_index>/` in `rocksql_sidecars`)**: Implement `SidecarEngine` (`src/sidecar/sidecar_engine.hpp`), inherit CRTP `SidecarIndexManagerBase<Derived, IndexT>` (`src/sidecar/sidecar_index_manager_base.hpp`) for index-keyed managers (gaining `SidecarResidencyGate`, `ArtifactIoGate`, drop-tombstone fencing, orphan sweeps, and `MinDurableAppliedTs`), use `MvccPkDeltaMap` and `SidecarBinaryFrame` v2, and embed `SidecarSyncDriver` (`src/runtime/sidecar_sync_driver.hpp`). Keep the module mutually isolated from `columnar/`, `vector_index/`, `text_index/`, `graph_index/`, and `spatial_index/`.
3. **Coordinator & Scan Wiring**: Register the engine in `SidecarEngineRegistry` via `SidecarCoordinator` (`src/server/sidecar_coordinator.hpp`) in `Database::Open()` and use `SidecarScanHelper` (`src/execution/operators/sidecar_scan_helper.hpp`) in the new physical scan operator.
4. **Firewall Registration**: Add the new module to `SIDECAR_MODS` / `MODULE_ALLOWED_DEPS` in `scripts/check_layer_deps.py` and verify `0` SCCs.
