# Phase 7 Wave 0 Design Spec: Compile Firewall, Dead-Code Purge, Non-Blocking I/O Reactor & Sanitizers

- **Date**: 2026-12-06
- **Status**: Completed
- **Parent Roadmap**: [2026-12-06-architecture-clean-slate-htap-roadmap.md](2026-12-06-architecture-clean-slate-htap-roadmap.md)
- **Targets**: `R1-part`, `R9-io`, `R10-audit`, `R15-part`, `R16-utils`, `R18-presets`

---

## 1. Intent & Why Now

Before starting the invasive Wave 1 storage/MVCC/Catalog breaking rewrite (`cf_index` + RocksDB UDT + MVCC-native `cf_meta`), Wave 0 establishes three foundational safety rails:
1. **Compile Firewall**: Slash transitive header blast radius (`txn/spill_store.hpp` currently pulled into `74.3%` of `.cpp` files; `<rocksdb/...>` pulled into `33.6%`) so subsequent waves iterate rapidly and cleanly.
2. **Dead-Code Purge & Common Utility Consolidation**: Remove zero-caller legacy code (`shared_gate.hpp`, blocking sync `PgWire`, `SpillPartitionSet`, `PipelineBuilder::Build` + `allow_m3`, unused `UnionSink` ctor & dead params) and centralize micro-utilities (`scope_exit`, `binary_codec`, `hash_utils` with `XXH3_64bits`, `sql_ident`, PG epoch clock) + declare `xxhash` and `unordered-dense` in `vcpkg.json`.
3. **Production I/O Safety & Sanitizer Nets**: Eliminate blocking calls (`AbortForTermination`, `OnIdleInTransactionTimeout`, active `~Session`, and `WorkerPool::ReapExitedThreads()` `std::thread::join()`) from the single Asio `io_thread_`, bound `WorkerPool` task queues against unbounded memory growth, and add `debug` / `asan-ubsan` / `tsan` CMake presets + automated header/SCC verification.

### Recon Correction on `ParallelExecutor` `BlockingWaitHooks`
Recon against `src/server/wire/worker_pool.cpp:249-252` verified that `WorkerPool::HandleEnterBlocking` decrements `general_running_` (`assert(general_running_ > 0)`) exclusively for `WorkerPool`'s own worker OS threads. Propagating `WorkerPool`'s `BlockingWaitHooks` onto `ParallelExecutor`'s separate worker threads (which never incremented `general_running_`) would violate that invariant and crash. Meanwhile, the coordinator thread (which IS a `WorkerPool` thread) already wraps its `RunParallel` wait in `ScopedBlockingWait`. Therefore Wave 0 explicitly documents this invariant in `parallel_executor.cpp` rather than propagating `WorkerPool` hooks.

---

## 2. Approaches Considered

- **Chosen Approach (Single Mechanical Cleanup Wave)**: Land all six orthogonal Wave 0 tracks in one tightly verified wave with atomic per-task commits. Low conflict surface, one regression/sanitizer gate, immediately pays dividends for Wave 1a–1c.
- **Rejected Alternatives**:
  - *Splitting into 5 separate waves/PRs*: Adds review and full-suite CI overhead with zero isolation benefit since tracks are mechanical and independent.
  - *Deferring until after Wave 1*: Forces Wave 1a–1c to pay 74% rebuild fan-in on every `txn/` edit and lacks `ASan`/`TSan` presets during the heaviest concurrency/storage rewrite.

---

## 3. Detailed Design by Track

### Track 1: Domain-Owned Enum Leaf Headers & Header Firewall
1. Create five zero-dependency leaf headers inside their true owning modules (keeping `src/common/` strictly domain-free):
   - `src/storage/scan_options.hpp`: `ScanDirection`, `ScanReadOptions`, `kOltpScanReadOptions`, `kOlapScanReadOptions` (moved from `txn/spill_store.hpp`)
   - `src/txn/txn_types.hpp`: `IsolationLevel`, `AccessMode`, `TxnCharacteristics` (moved from `txn/txn_write_buffer.hpp`)
   - `src/txn/lock_mode.hpp`: `RowLockMode`, `LockModeBit`, `LockConflictMask`, `LockWaitPolicy` (moved from `txn/lock_manager.hpp`)
   - `src/catalog/ddl_types.hpp`: `ForeignKeyAction` (moved from `catalog/catalog_types.hpp`)
   - `src/parser/ast_enums.hpp`: `SetOpKind`, `WindowFrameMode`, `WindowFrameBoundKind`, `WindowFrameExclude` (moved from `parser/ast.hpp` and `function/window_function.hpp`, keeping `rocksql::ast::SetOpKind` alias)
2. Update upstream headers (`parser/ast.hpp`, `binder/bound_stmt.hpp`, `planner/logical_plan.hpp`, `optimizer/selectivity_estimator.hpp`, `execution/operators/{window_setop,scan}_operators.hpp`, `server/mdl_extractor.hpp`, `execution/aqe_safety_gates.hpp`) to include only the lightweight leaf headers they actually need, and re-include them in their original owning headers for direct callers.
3. Remove `#include "execution/operator.hpp"` from `src/execution/pipeline.hpp` (keeping `operator_base.hpp` + forward declarations) and move `Session::ScopedLockOwnerGuard::~ScopedLockOwnerGuard()` out-of-line to `src/server/session_mdl.cpp`.
4. Move `ScopedRocksPerfGuard` `Enter()`/`Exit()` out-of-line into `src/execution/perf_profiler.cpp` (storing `uint8_t prev_level_ = 0` in the header instead of `rocksdb::PerfLevel`), removing `<rocksdb/perf_context.h>` and `<rocksdb/perf_level.h>` from `src/execution/perf_profiler.hpp`.

### Track 2: Common Micro-Utilities & Explicit `vcpkg.json` Declarations
1. `src/common/scope_exit.hpp`: single RAII `ScopeExit<Fn>` replacing 3 duplicate definitions in `session_extended.cpp`, `pg_connection.cpp`, `pg_server.cpp`.
2. `src/common/binary_codec.hpp`: clean LE/BE integer and length-prefixed read/write helpers (`AppendU16Le`, `AppendU32Le`, `AppendU64Le`, `ReadU16Le`, `ReadU32Le`, `ReadU64Le`, `AppendU32Be`, `AppendU64Be`, `ReadU32Be`, `ReadU64Be`, `AppendLenPrefixed`, `ReadLenPrefixed`), replacing duplicate local copies in `spill_store.cpp`, `txn_write_buffer_codec.cpp`, `txn_manager.cpp`, `tuple_data_collection.cpp`, `update_plan_buffer.cpp`, `hash_agg.cpp`, `fk_enforcer.cpp`, `jsonb_utils.cpp`, `timezone.cpp`, `session_extended.cpp`, `aggregate_functions.cpp`.
3. `src/common/hash_utils.hpp`: centralized `TransparentStringHash` (replacing 3 identical copies in `txn_manager.hpp`, `lock_manager.hpp`, `ssi_manager.hpp`) plus `HashBytes64(std::string_view, uint64_t seed = 0)` backed by `XXH3_64bits_withSeed` (`<xxh3.h>`).
4. `src/common/sql_ident.hpp`: centralized `ParseQualifiedIdentifier` (replacing duplicate copies in `binder/bind_expr.cpp` and `function/sequence_functions.cpp`).
5. Unify PG epoch constants & `CurrentUtcPgUsecs()` across `common/timezone.hpp`, `common/session_activity.hpp`, and `common/value.hpp`.
6. Declare `xxhash` and `unordered-dense` explicitly in `vcpkg.json` and wire `find_package` in `CMakeLists.txt` (linking `xxHash::xxhash` / `unordered_dense::unordered_dense` cleanly).

### Track 3: Dead-Code Purge & Legacy Test Migration
1. Delete `src/common/shared_gate.hpp`, remove its unused unit tests/includes (`lock_manager_test.cpp`, `session_activity_test.cpp`, `asio_server_test.cpp`), and clean stale `SharedGate` doc comments.
2. Delete blocking `int fd` I/O methods from `PgWire` (`ReadStartup`, `ReadStartupOrCancel`, `ReadMessage`, `SendStartupOk`, `SendQueryResult`, `SendPortalExecuteResult`, `SendParseComplete`, `SendBindComplete`, `SendCloseComplete`, `SendParameterDescription`, `SendRowDescription`, `SendNoData`, `SendDataRow`, `SendCommandComplete`, `SendPortalSuspended`, `SendEmptyQueryResponse`, `SendErrorResponse`, `SendFatalErrorResponse`, `SendReadyForQuery`) and dead `wire_async::SendPortalExecuteResult` / `wire_async::ReadStartup`, retaining `PgWire::DisableSigpipe(int fd)` and protocol constants (`kProtocolV3`, `kSslRequestCode`, `kGssEncRequestCode`, `kCancelRequestCode`, `kMaxStartupPacketLen`, `kMaxMessageLen`). Migrate `tests/unit/pg_wire_test.cpp`, `extended_wire_test.cpp`, `phase5_5a_test.cpp`, and `types_codec_test.cpp` to `wire_async`.
3. Delete the unused `SpillPartitionSet` class from `src/execution/spill_partition_set.hpp` while retaining `IsSpillCompressionEnabled`, `SpillHashSeedForDepth`, and `SpillPartitionOfHash`.
4. Delete `PipelineBuilder::Build()` and the `allow_m3` parameter throughout `src/execution/pipeline_builder.{hpp,cpp}`; migrate the 3 integration test files (`dml_index_test.cpp`, `large_txn_spill_test.cpp`, `agg_sort_limit_test.cpp`) to `PipelineBuilder::BuildPlan()`.
5. Delete dead `bool sync_wal` parameter from `MvccGc::RunOnce`, dead `bool prefer_chunks` parameter from `Session::ExecutePlanInTxn`, and unused `#include "server/wire/wire_codec.hpp"` in `src/server/session.cpp`. *(Note: `UnionSink(std::shared_ptr<UnionState>, bool)` is still used by `UnionSink::CreateWorkerSink()` and deferred to Wave 3's `TupleDataCollection` migration.)*

### Track 4: Non-Blocking Asio `io_thread_` & Bounded `WorkerPool`
1. **Offload `Session` abort/teardown off `io_thread_`**:
   - In `PgConnection` (`src/server/wire/pg_connection.cpp`), execute `AbortForTermination()`, `OnIdleInTransactionTimeout()`, and `session_.reset()` (when `session_` has an active transaction or open stream) on `WorkerPool` with `Priority::HIGH` via an async coroutine helper (`RunOnWorker`), keeping `io_thread_` strictly lock-free and non-blocking.
   - Because `PgConnection::Serve` exits on error/EOF/shutdown, perform session cleanup explicitly via `co_await` before leaving `Serve` (with a synchronous fallback only if the `WorkerPool` is already stopped during server shutdown).
2. **Move `ReapExitedThreads()` off `WorkerPool::Submit()`**:
   - Remove the synchronous `ReapExitedThreads()` (`std::thread::join()`) call from `WorkerPool::Submit()`.
   - Reap retired worker threads inside worker threads themselves (between tasks, strictly outside `mu_` and skipping self-join) and unconditionally on `WorkerPool::Stop()`.
3. **Bounded `WorkerPool` Queue Backpressure**:
   - Add `size_t max_queued_tasks = 4096` parameter to `WorkerPool` (0 = default `4096`).
   - Reject `Priority::NORMAL` submissions (`return false`) when `high_queue_.size() + normal_queue_.size() >= max_queued_tasks_` (incrementing `rejected_submissions` counter in `WorkerPoolStats`).
   - Allow `Priority::HIGH` tasks (in-transaction statements & abort/teardown cleanup) to bypass the queue cap so active transactions can always commit, rollback, or unwind without deadlocking.
   - Handle rejected `RunOnWorker` submissions cleanly in `PgConnection` by emitting `53300 too_many_connections` / server-busy error response instead of silently dropping the connection.
4. **Document `ParallelExecutor` `BlockingWaitHooks` Invariant**:
   - Add a clear comment in `src/execution/parallel_executor.cpp` explaining why `WorkerPool`'s `BlockingWaitHooks` are intentionally NOT inherited by `ParallelExecutor` worker threads.

### Track 5: Sanitizer/Debug CMake Presets & Header/SCC Verification Script
1. Extend `CMakePresets.json` with `debug`, `asan-ubsan`, and `tsan` configure/build/test presets (using distinct `build-debug`, `build-asan`, `build-tsan` directories).
2. Add `scripts/check_layer_deps.py` to measure and assert header fan-in targets (e.g., `txn/spill_store.hpp` < 15% of `.cpp` files, `<rocksdb/...>` absent from `perf_profiler.hpp` and pure compute operators, `parser/ast.hpp` free of `catalog/`/`function/`/`txn/` includes) and report module SCCs across `src/`.

---

## 4. Verification Criteria (Verified)

- `cmake --preset default && cmake --build --preset default`: `0` warnings under `-Wall -Wextra -Wpedantic`.
- `python3 scripts/check_layer_deps.py`: `txn/spill_store.hpp` `74.3% -> 34.0%` (remaining 52 TUs hold `SequentialSpillFile` operator members until Wave 3 `TempBlockManager`), `txn/txn.hpp` `71.7% -> 17.6%`, `txn/lock_manager.hpp` / `txn/ssi_manager.hpp` `73.0% -> 19.0%`, `<rocksdb/...>` `33.6% -> 16.3%`, `parser/ast.hpp` `0` txn/catalog/rocksdb includes, `perf_profiler.hpp` `0` `<rocksdb/...>` includes, `src/common/` `0` upward domain includes.
- Full default suite: `855/855` non-E2E (`574` unit + `261` integration + `20` SLT) + `e2e_pytest` (`100%` PASS).
- `asan-ubsan` preset: `83/83` Wave 0 / wire / concurrency / execution unit tests PASS (`detect_container_overflow=0` for uninstrumented vcpkg static libs).
- `tsan` preset: `59/59` concurrency unit tests (`WorkerPool`, `AsioServer`, `LockManager`, `SsiManager`, `SessionActivity`, `Phase54a` parallel) PASS with zero data races.
