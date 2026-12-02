# Phase 3.4: Large-Transaction Memory Governance & Spill-to-Disk Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Bound per-transaction resident memory via automatic sorted-run and chunked-undo spill-to-disk, enforce a configurable total transaction write ceiling (`53400`), eliminate unnecessary materialization in `PhysicalUpdate` via a streaming fast path + spillable slow path, and isolate spilled transactions in Group Commit.

**Architecture:** Introduce a self-contained POSIX `pread`/`write` spill primitive module (`src/txn/spill_store.{hpp,cpp}`) providing `SortedSpillStore` (immutable sorted runs + 64 KiB sparse index + automatic compaction at `>= 16` runs), `UndoSpillLog` (chunked LIFO undo spill with `ftruncate`), and `SequentialSpillFile`. Refactor `TxnWriteBuffer` to embed `READ COMMITTED` conflict timestamps and `ERASED` savepoint-rollback markers into `InternalCommittedEntry` with iterator-safe phase-restricted spilling (`stmt` tiers during statement execution; `committed`/`undo` tiers at statement boundaries), isolate spilled transactions as `force_solo` in `TxnManager`, and redesign `PhysicalUpdate` into an `O(1)` streaming fast path (non-PK, non-UNIQUE updates) plus a spillable slow path with early `53400` enforcement.

**Tech Stack:** C++20, RocksDB 11.8.1, POSIX `open`/`pread`/`write`/`ftruncate`/`unlink`, CLI11, spdlog, fmt, GoogleTest, pytest + psycopg 3.

**Spec:** [docs/superpowers/specs/2026-11-29-large-txn-memory-spill-design.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-11-29-large-txn-memory-spill-design.md)

## Global Constraints

- Work directly on `main` (never switch branches).
- Compile with zero warnings under `-Wall -Wextra -Wpedantic` (`C++20`).
- Follow RockSQL code style: clear logical blank lines separating phases/blocks and detailed educational comments explaining *why* invariants exist.
- Preserve the global acyclic lock hierarchy (no new mutexes in `SpillStore`, `TxnWriteBuffer`, or `PhysicalUpdate`; all spill reads use positional `pread()` so concurrent `TxnIterator`s on the same transaction are lock-free and race-free).
- Small transactions staying below `txn_buffer_spill_bytes` perform zero temp-file syscalls and run on the pure in-memory fast path.
- Default config values: `txn_buffer_spill_bytes = 16 MiB` (range `[0, 1 GiB]`), `txn_max_write_bytes = 256 MiB` (range `[0, 64 GiB]`), spill directory `<data_dir>/tmp`, hard-cap SQLSTATE `53400` (`CONFIGURATION_LIMIT_EXCEEDED`).
- All `.spill` temp files are immediately unlinked on statement rollback, savepoint stack empty, commit/abort/destruction, `PhysicalUpdate` teardown, and `Database::Open()` startup sweep.
- Verify Python E2E files with `.venv/bin/ruff check --no-cache tests/e2e && .venv/bin/ruff format --check --no-cache tests/e2e`.

## Review Focus

1. **Simultaneous scan + write spilling (`INSERT INTO t SELECT * FROM t`, `DELETE`, streaming `UPDATE`, `CREATE INDEX` backfill) with non-empty `committed_mem_`:** Must never flush `committed_mem_` or compact `committed_spill_` while any `TxnIterator` is open (`active_iterators_ > 0`), preventing iterator invalidation / closed-fd reads (pinned in Task 2 & Task 4).
2. **Single entry larger than `txn_buffer_spill_bytes` and `kIoBufferBytes` (64 KiB):** Must flush cleanly without infinite spill loops and read back intact via `pread()` without block-buffer truncation (pinned in Task 1 & Task 2).
3. **MVCC `WriteIntent` transitions (`DELETE -> INSERT => UPDATE_OR_DELETE` and `INSERT -> UPDATE => INSERT`) spanning separate spilled runs:** Must fold in oldest-to-newest run order across `stmt_spill_` and resolve against `committed_spill_` identically to in-memory execution (pinned in Task 2).
4. **Nested / shadowed `SAVEPOINT` + `ROLLBACK TO SAVEPOINT` after spilling:** `ERASED` shadowing must restore visibility of underlying RocksDB rows (not tombstone them), reset `Empty()` / `EstimatedWriteBytes()` to `0` when all keys unwind, and restore `MinWriteConflictTs()` (pinned in Task 2 & Task 4).
5. **PK-shifting (`UPDATE t SET id = id + 1`) and `UNIQUE`-shifting updates when `UpdatePlanBuffer` spills AND when exceeding `txn_max_write_bytes`:** Must permit vacated-key reuse across spilled runs, still detect real intra-statement and external `23505` collisions, fail fast in `Consume()` with `53400` before spilling unbounded `upd_*.spill` files, and unlink all temp files on both success and failure (pinned in Task 3 & Task 4).

---

### Task 1: Config, SQLSTATE `53400`, `RocksEngine::data_dir()`, Startup Cleanup & `SpillStore` Primitives

**Files:**
- Modify: `src/common/status.hpp`
- Modify: `src/common/config.hpp`
- Modify: `src/server/cli_config.cpp`
- Modify: `src/storage/rocks_engine.hpp`, `src/storage/rocks_engine.cpp`
- Create: `src/txn/spill_store.hpp`, `src/txn/spill_store.cpp`
- Modify: `CMakeLists.txt`
- Create: `tests/unit/spill_store_test.cpp`
- Modify: `tests/unit/logging_cli_test.cpp`

**Interfaces:**
- Consumes: `Status`, `Result<T>`, `DbConfig`, `RocksEngine::Open`.
- Produces:
  - `SqlState::CONFIGURATION_LIMIT_EXCEEDED` (`"53400"`) in `src/common/status.hpp`.
  - `struct TxnBufferConfig { uint64_t spill_bytes = 16ULL * 1024 * 1024; uint64_t max_write_bytes = 256ULL * 1024 * 1024; std::string spill_dir; };` and `DbConfig::{txn_buffer_spill_bytes, txn_max_write_bytes}` in `src/common/config.hpp`, plus CLI/env flags `--txn-buffer-spill-bytes` (`ROCKSQL_TXN_BUFFER_SPILL_BYTES`, `[0, 1 GiB]`) and `--txn-max-write-bytes` (`ROCKSQL_TXN_MAX_WRITE_BYTES`, `[0, 64 GiB]`) in `src/server/cli_config.cpp`.
  - `const std::string& RocksEngine::data_dir() const noexcept` in `src/storage/rocks_engine.hpp`.
  - `Result<size_t> CleanupStaleSpillFiles(const std::string& spill_dir)` in `src/txn/spill_store.hpp`.
  - `class SortedSpillStore` (`AppendSortedRun`, `FindNewest`, `Contains`, `HasRuns`, `RunCount`, `TotalDiskBytes`, `CompactRuns`, `NewRunCursor(run_idx, start_key, end_key)`, `Reset`) with `SortedSpillStore::RunCursor` (`Valid`, `Next`, `Key`, `Value`, `status`), all using `pread()`.
  - `class UndoSpillLog` (`PushChunk(std::string_view serialized_chunk, size_t record_count)`, `PopChunk(std::string* out_chunk, size_t* out_record_count)`, `ChunkCount`, `TotalRecordCount`, `TotalDiskBytes`, `Reset`).
  - `class SequentialSpillFile` (`AppendRecord(std::string_view payload)`, `Flush()`, `RecordCount`, `TotalDiskBytes`, `NewReader()` -> `Reader::{Valid, Next, Payload, status}`, `Reset`).

- [ ] **Step 1: Add `SqlState::CONFIGURATION_LIMIT_EXCEEDED`, `TxnBufferConfig`, CLI flags, and `RocksEngine::data_dir()`**
  - Add `CONFIGURATION_LIMIT_EXCEEDED` (`"53400"`) in `src/common/status.hpp`.
  - Add `TxnBufferConfig` and `DbConfig::{txn_buffer_spill_bytes, txn_max_write_bytes}` in `src/common/config.hpp`.
  - Wire `--txn-buffer-spill-bytes` / `ROCKSQL_TXN_BUFFER_SPILL_BYTES` (`[0, 1 GiB]`) and `--txn-max-write-bytes` / `ROCKSQL_TXN_MAX_WRITE_BYTES` (`[0, 64 GiB]`) in `src/server/cli_config.cpp`, including both options in `ValidateUnconsumedEnvVars(...)`.
  - Store `std::string data_dir_` in `RocksEngine` (`src/storage/rocks_engine.{hpp,cpp}`) and expose `data_dir() const noexcept`.
  - Update `ScopedClearRocksqlEnv` and add CLI parsing / range-validation tests in `tests/unit/logging_cli_test.cpp`.

- [ ] **Step 2: Write failing unit tests in `tests/unit/spill_store_test.cpp`**
  - Register `src/txn/spill_store.cpp` in `rocksql_core` and `tests/unit/spill_store_test.cpp` in `rocksql_unit_tests` in `CMakeLists.txt`.
  - Add tests covering:
    - `SpillStoreTest.SortedStoreMultiRunLookupRangeAndFencePruning`: append 3 overlapping sorted runs, verify `FindNewest()` returns newest version, missing keys return `nullopt`, `Contains()` works without copying payload, and `RunCursor` respects `[start_key, end_key)`.
    - `SpillStoreTest.OversizedRecordExceedingIoBufferAndSparseStride`: write a single 160 KiB value (> 64 KiB `kIoBufferBytes` and `kSparseIndexStrideBytes`) alongside tiny keys, verify `FindNewest()` and `RunCursor` return exact bytes.
    - `SpillStoreTest.ConcurrentRunCursorsUseIndependentPreadOffsets`: open two `RunCursor`s on the same `SortedSpillStore` and interleave `Next()` calls; assert both yield complete, uncorrupted key sequences.
    - `SpillStoreTest.AutoCompactionBoundsRunCountAndDropsMatchingEntries`: append 20 runs (`>= kMaxRunsBeforeCompaction`), invoke `CompactRuns(merge_fn, drop_fn)`, assert `RunCount() == 1`, old spill file is unlinked, dropped entries disappear, and surviving newest values remain exact.
    - `SpillStoreTest.UndoSpillLogChunkLifoAndFtruncate`: push 3 chunks, pop in LIFO order verifying exact payloads and `TotalDiskBytes()` shrinkage, then `Reset()` unlinks file.
    - `SpillStoreTest.SequentialSpillFileAppendAndMultiPassRead`: append variable-sized records (including > 64 KiB), read sequentially twice via `NewReader()`, verify `Reset()` / destructor unlinks file.
    - `SpillStoreTest.CleanupStaleSpillFilesRemovesOnlySpillSuffix`: create `.spill` and `.keep` files in a temp dir, call `CleanupStaleSpillFiles`, verify `.spill` files are removed and `.keep` survives.

- [ ] **Step 3: Implement `src/txn/spill_store.{hpp,cpp}`**
  - Implement POSIX `open(..., O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600)` helper with unique atomic filename sequence (`<prefix>_<seq>.spill`), EINTR-safe `PreadAll` / `WriteAll` helpers, `SortedSpillStore` (`kSparseIndexStrideBytes = 64 * 1024`, `kIoBufferBytes = 64 * 1024`, `kMaxRunsBeforeCompaction = 16`, little-endian `[key_len: u32][val_len: u32][key][val]`, sparse index binary search, `RunCursor` buffered `pread`, `CompactRuns` K-Way merge to fresh temp file + atomic fd swap + old unlink), `UndoSpillLog` (append chunks + `ftruncate` on pop), `SequentialSpillFile`, and `CleanupStaleSpillFiles`.

- [ ] **Step 4: Build & run Task 1 unit tests**
  - Run: `cmake --build build` (0 warnings) and `ctest --test-dir build -R "SpillStoreTest|LoggingCliTest" --output-on-failure`.
  - Expected: All tests PASS, 0 compiler warnings.

- [ ] **Step 5: Commit Task 1**
  - `git add CMakeLists.txt src/common/status.hpp src/common/config.hpp src/server/cli_config.cpp src/storage/rocks_engine.hpp src/storage/rocks_engine.cpp src/txn/spill_store.hpp src/txn/spill_store.cpp tests/unit/spill_store_test.cpp tests/unit/logging_cli_test.cpp`
  - `git commit -m "feat(txn): add spill config, SQLSTATE 53400, and SpillStore primitives"`

---

### Task 2: `TxnWriteBuffer` Spill-to-Disk, Embedded Conflict Timestamps, `TxnIterator` Error Propagation & `TxnManager` Solo Commit Isolation

**Files:**
- Modify: `src/txn/txn_write_buffer.hpp`, `src/txn/txn_write_buffer.cpp`
- Modify: `src/txn/txn_iterator.hpp`, `src/txn/txn_iterator.cpp`
- Modify: `src/txn/txn.hpp`, `src/txn/txn_manager.hpp`, `src/txn/txn_manager.cpp`
- Modify: `src/server/database.cpp`
- Modify: `src/catalog/catalog.cpp`
- Modify: `src/server/session.cpp`
- Modify: `src/execution/operators/insert.cpp`, `src/execution/operators/delete.cpp`, `src/execution/operators/update.cpp`, `src/execution/operators/lock_rows.cpp`, `src/execution/operators/epq_helpers.hpp`
- Modify: `tests/unit/txn_write_buffer_test.cpp`, `tests/unit/txn_m1_test.cpp`, plus existing unit/integration tests calling `[[nodiscard]]` `BufferPut`/`BufferDelete`/`CommitStatement`/`HasLocalWrite`

**Interfaces:**
- Consumes: `TxnBufferConfig`, `SortedSpillStore`, `UndoSpillLog`, `CleanupStaleSpillFiles`, `SqlState::CONFIGURATION_LIMIT_EXCEEDED`, `RocksEngine::data_dir()`.
- Produces:
  - `struct TxnBufferStats { size_t resident_mem_bytes; size_t spilled_disk_bytes; size_t spill_count; size_t committed_count; size_t estimated_write_bytes; bool has_spilled; };`
  - `TxnWriteBuffer(uint64_t txn_id = 0, TxnBufferConfig config = {})`
  - Fallible `[[nodiscard]]` APIs on `TxnWriteBuffer` & `Transaction`:
    - `Status BufferPut(std::string logical_key, std::string encoded_value, WriteIntent intent)`
    - `Status BufferDelete(std::string logical_key)`
    - `Status RecordReadCommittedConflictTs(std::string_view logical_key, uint64_t conflict_ts)`
    - `Result<bool> HasPendingStatementWrite(std::string_view logical_key) const`
    - `Status CommitStatement(uint64_t stmt_read_ts, IsolationLevel iso)` / `Status Transaction::CommitStatement()`
    - `Result<std::optional<WriteEntry>> FindCommitted(std::string_view logical_key) const`
    - `Result<bool> HasCommitted(std::string_view logical_key) const` / `Result<bool> Transaction::HasLocalWrite(std::string_view logical_key) const`
    - `Result<std::optional<uint64_t>> LookupWriteConflictTs(std::string_view logical_key) const`
    - `Status ForEachCommittedWrite(const std::function<bool(std::string_view, const WriteEntry&, std::optional<uint64_t>)>& fn) const` (plus 2-arg convenience overload)
    - `TxnWriteBuffer::Iterator::status() const noexcept`
    - `bool HasSpilledData() const noexcept`, `TxnBufferStats GetStats() const noexcept`, `const TxnBufferConfig& config() const noexcept`
  - On `Transaction`: `const TxnBufferConfig& spill_config() const noexcept`, `size_t write_buffer_estimated_bytes() const noexcept`, `TxnBufferStats write_buffer_stats() const noexcept`.
  - On `TxnManager`: constructor `TxnManager(RocksEngine* engine, bool sync_wal = true, GroupCommitConfig group_commit_config = {}, TxnBufferConfig txn_buffer_config = {})`; `CommitRequest::force_solo` solo-commit path for spilled DML txns; owned `std::string` keys in `in_batch_writes` (skipped when `batch.size() == 1`); immediate `txn->write_buffer_.Clear()` in `CompleteCommittedTransaction()`.
  - On `Database::Open`: calls `CleanupStaleSpillFiles(spill_dir)` after `RocksEngine::Open` and passes `TxnBufferConfig` into `TxnManager`.

- [ ] **Step 1: Refactor `TxnWriteBuffer` (`src/txn/txn_write_buffer.{hpp,cpp}`)**
  - Replace separate `committed_` + `write_conflict_ts_` maps with `CommittedMap` storing `InternalCommittedEntry { CommittedEntryKind kind; WriteIntent intent; std::optional<uint64_t> conflict_ts; std::string value; }` (`PUT`, `DELETE`, `ERASED`).
  - Add spill stores (`stmt_spill_`, `stmt_override_spill_`, `committed_spill_`, `undo_spill_`), exact counters (`live_committed_count_`, `committed_bytes_`, `stmt_payload_bytes_`, `stmt_mem_bytes_`, `stmt_override_mem_bytes_`, `committed_mem_bytes_`, `undo_mem_bytes_`, `undo_total_bytes_`, `spill_count_`), and debug `mutable std::atomic<size_t> active_iterators_{0}` tracked by `TxnWriteBuffer::Iterator` (asserted `== 0` in `CommitStatement`, `RollbackToSavepoint`, `Clear`, and `FlushCommitted`).
  - Implement **Phase-Restricted Spilling**:
    - In `BufferPut` / `BufferDelete` / `RecordReadCommittedConflictTs`: enforce `max_write_bytes` (`53400`) first; then spill ONLY statement tiers (`stmt_mem_` / `stmt_conflict_ts_overrides_`) when `stmt_mem_bytes_ + stmt_override_mem_bytes_ >= config_.spill_bytes` (never touching `committed_mem_` or `committed_spill_`).
    - In `CommitStatement`: if `stmt_spill_.HasRuns()`, K-Way merge all statement runs in **oldest-to-newest** order folding `MergeStatementEntry`; resolve prior committed entry, merge, update `live_committed_count_` + `committed_bytes_`, append `UndoRecord` when `!savepoints_.empty()` (enforcing `undo_total_bytes_ <= 2 * max_write_bytes` and unwinding back to `pre_stmt_undo_pos` atomically on any error!), and flush `{committed_mem_, undo_mem_}` while `committed_mem_bytes_ + undo_mem_bytes_ >= config_.spill_bytes`. Reset `stmt_mem_`, `stmt_spill_`, `stmt_conflict_ts_overrides_`, `stmt_override_spill_`, `stmt_payload_bytes_`.
    - In `RollbackToSavepoint`: unwind `undo_mem_` / `undo_spill_` in exact reverse LIFO order; write `CommittedEntryKind::ERASED` into `committed_mem_` when `!rec.prev_entry.has_value() && committed_spill_.HasRuns()`, else erase from `committed_mem_`; maintain exact `live_committed_count_` and `committed_bytes_`; flush `{committed_mem_}` if `committed_mem_bytes_ + undo_mem_bytes_ >= config_.spill_bytes`.
    - In `ReleaseSavepoint`: clear `undo_mem_` and `undo_spill_.Reset()` when `savepoints_.empty()`.
    - In `Iterator`: keep pure in-memory zero-allocation path when `!committed_spill_.HasRuns()`, and K-Way merge `committed_mem_` + overlapping `committed_spill_` runs (newest generation wins, skipping `ERASED`) when spilled; surface any read error via `status()`.

- [ ] **Step 2: Propagate errors through `TxnIterator`, `Transaction`, `TxnManager`, `Database`, `Catalog`, `Session`, and DML operators**
  - `src/txn/txn_iterator.{hpp,cpp}`: check `mem_iter_.status()` in constructor and after every `mem_iter_.Next()`, latching into `status_`.
  - `src/txn/txn.hpp` & `src/txn/txn_manager.{hpp,cpp}`:
    - Update `Transaction` wrappers (`BufferPut`, `BufferDelete`, `CommitStatement`, `HasPendingStatementWrite`, `HasLocalWrite`, `RecordReadCommittedConflictTs`, `Get`) to propagate `Status`/`Result<T>` and expose `spill_config()`, `write_buffer_estimated_bytes()`, `write_buffer_stats()`.
    - Add `TxnBufferConfig` to `TxnManager` constructor (defaulting `spill_dir` to `<engine->data_dir()>/tmp` when empty).
    - Implement `CommitRequest::force_solo` for spilled DML transactions (`!has_overlay && txn->write_buffer_.HasSpilledData()`), stop Follower draining before any `force_solo` request, skip `delay_us` for `force_solo` Leader, switch `in_batch_writes` to owned `std::string` keys (and skip populating/probing when `batch.size() == 1`), consume inline `conflict_ts` in `ValidateTxnMvccWrites`, and call `txn->write_buffer_.Clear()` in `CompleteCommittedTransaction()`.
  - `src/server/database.cpp`: call `CleanupStaleSpillFiles(spill_dir)` after `RocksEngine::Open` and pass `TxnBufferConfig` into `TxnManager`.
  - Propagate `Status`/`Result<T>` at all call sites in `src/catalog/catalog.cpp`, `src/server/session.cpp` (handle `CommitStatement()` failure cleanly in `ExecutePlanWithTxn` / `IN_TXN` DDL / `EXPLAIN`), `src/execution/operators/{insert,delete,update,lock_rows}.cpp`, and `src/execution/operators/epq_helpers.hpp`.
  - Update existing unit/integration tests for the new `[[nodiscard]]` return types.

- [ ] **Step 3: Add unit tests for `TxnWriteBuffer` spill, savepoints, hard cap, and `TxnManager` solo commit**
  - In `tests/unit/txn_write_buffer_test.cpp`:
    - `TxnWriteBufferTest.SmallTxnZeroSpillFastPath`: verify `spill_count == 0` and no temp dir/files created.
    - `TxnWriteBufferTest.SpillBoundsResidentMemoryAndPreservesRyowAndRangeScan`: write > 5x `spill_bytes` across multiple statements, assert `resident_mem_bytes <= spill_bytes` between statements, `spill_count >= 1`, exact `FindCommitted`, `NewCommittedIterator`, `ForEachCommittedWrite`, and zero temp files after `Clear()`.
    - `TxnWriteBufferTest.ConcurrentIteratorsSurviveStatementSpillAndMultiCursorPread`: populate `committed_mem_` near `spill_bytes`, open two `NewCommittedIterator`s simultaneously, then call `BufferPut` exceeding `spill_bytes` to trigger `stmt_spill_`; verify `committed_mem_` is NOT flushed, both iterators yield intact committed entries, and `CommitStatement()` succeeds once iterators close.
    - `TxnWriteBufferTest.OversizedSingleValueFlushesCleanlyWithoutLoop`: insert a single value > 2x `spill_bytes` and verify clean spill, readback, and commit.
    - `TxnWriteBufferTest.WriteIntentTransitionsAcrossSpilledStmtAndCommittedRuns`: force `DELETE` in run 0 and `INSERT` in run 1 (`=> UPDATE_OR_DELETE`), and `INSERT` in committed run 0 + `UPDATE_OR_DELETE` in stmt run (`=> INSERT`), asserting exact `WriteIntent` via `ForEachCommittedWrite`.
    - `TxnWriteBufferTest.SpilledSavepointRollbackRestoresRocksDbVisibilityAndWatermark`: push nested/shadowed savepoints, spill both `committed_` and `undo_log_`, roll back inner & outer savepoints, verify `ERASED` hides spilled keys from `FindCommitted` / `NewCommittedIterator` / `ForEachCommittedWrite`, `Empty() == true`, `EstimatedWriteBytes() == 0`, `MinWriteConflictTs()` restored, and `ReleaseSavepoint()` unlinks undo spill file.
    - `TxnWriteBufferTest.ReadCommittedConflictTsPreservedAcrossSpill`: verify per-key `conflict_ts` and EPQ overrides survive spilling.
    - `TxnWriteBufferTest.HardWriteCap53400PreservesPriorStatementsAndSavepoints`: verify `BufferPut` / `BufferDelete` exceeding `max_write_bytes` returns `SqlState::CONFIGURATION_LIMIT_EXCEEDED` (`53400`), `RollbackStatement()` clears `stmt_spill_`, prior committed statements survive, and `ROLLBACK TO SAVEPOINT` frees budget for subsequent writes.
  - In `tests/unit/txn_m1_test.cpp`:
    - `TxnM1Test.SpilledTxnCommitsSoloWithoutCoalescingAndUnlinksTempFiles`: verify a spilled transaction commits cleanly with `GetCommitPipelineStats()` reflecting solo commit and zero leftover `.spill` files immediately after `Commit()` (before `txn.reset()`).

- [ ] **Step 4: Build & run full non-E2E test suite**
  - Run: `cmake --build build` (0 warnings) and `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure`.
  - Expected: 100% PASS, 0 compiler warnings.

- [ ] **Step 5: Commit Task 2**
  - `git add src/ tests/`
  - `git commit -m "feat(txn): add TxnWriteBuffer spill-to-disk, 53400 hard cap, and solo commit isolation"`

---

### Task 3: `PhysicalUpdate` Two-Path Redesign (O(1) Streaming Fast Path + Spillable PK/UNIQUE Slow Path)

**Files:**
- Modify: `src/execution/operator.hpp`
- Modify: `src/execution/operators/update.cpp`

**Interfaces:**
- Consumes: `Transaction::{BufferPut, BufferDelete, spill_config, write_buffer_estimated_bytes, txn_id}`, `SequentialSpillFile`, `SortedSpillStore`, `SqlState::CONFIGURATION_LIMIT_EXCEEDED`.
- Produces:
  - `PhysicalUpdate` with static `modifies_pk_`, `modifies_unique_index_`, `affected_index_indices_` classification:
    - Fast path (`!modifies_pk_ && !modifies_unique_index_`): `Consume()` streams directly to `txn_->BufferPut` / `txn_->BufferDelete` (`O(1)` memory, skips untouched secondary indexes); `Finalize()` is a no-op returning `Status::Ok()`.
    - Slow path (`modifies_pk_ || modifies_unique_index_`): `UpdatePlanBuffer` immediately encodes compact `RowMutationPlan` (removing `PendingUpdateRow`), enforces fail-fast `53400` in `Consume()` using `txn_->write_buffer_estimated_bytes() + projected_write_bytes_ > max_write_bytes`, spills plans to `SequentialSpillFile` (`upd_<txn_id>_plans_*.spill`) and vacated/target key sets to `SortedSpillStore`s when resident bytes `>= spill_bytes`, detects intra-statement duplicates via linear K-Way merge in `Finalize()` Step B0 before locking destination PKs in Step B1, streams C1 deletes and C2 puts, and unlinks all spill files in `Finalize()` and `~PhysicalUpdate()`.

- [ ] **Step 1: Update `PhysicalUpdate` declaration in `src/execution/operator.hpp`**
  - Replace `std::vector<PendingUpdateRow> pending_updates_` with `bool modifies_pk_`, `bool modifies_unique_index_`, `std::vector<size_t> affected_index_indices_`, and a `std::unique_ptr<UpdatePlanBuffer> slow_path_buffer_` (forward-declared PIMPL struct defined in `update.cpp` so `operator.hpp` stays clean and lightweight) plus out-of-line `~PhysicalUpdate() override;` for RAII cleanup.

- [ ] **Step 2: Implement fast streaming path & spillable slow path in `src/execution/operators/update.cpp`**
  - In constructor: compute `assigned_col_mask`, `modifies_pk_`, `modifies_unique_index_`, and `affected_index_indices_`.
  - In `Consume()`:
    - Keep Phase 1 (row locking + `CheckPostLockRow` EPQ) and Phase 2 (vectorized / per-row EPQ `SET` evaluation + `NOT NULL` check) intact.
    - Dispatch each surviving `(old_row, new_row)` to either:
      - `ApplyStreamingUpdateRow(...)` (fast path: immediately emits `BufferPut` for PK + `BufferDelete`/`BufferPut` for changed `affected_index_indices_`, incrementing `rows_updated_`), or
      - `slow_path_buffer_->Append(...)` (slow path: encodes compact `RowMutationPlan`, checks projected `max_write_bytes` fail-fast `53400`, appends to `plans` / `vacated_*` / `target_*`, spilling whenever resident bytes `>= spill_bytes`).
  - In `Finalize()`:
    - Fast path returns `Status::Ok()`.
    - Slow path runs Step B0 (intra-statement duplicate PK / unique-index check via linear K-Way merge when spilled, raising `23505` before acquiring destination PK locks), Step B1 (stream plans, lock changed destination PKs with `CheckCancelled()`, check non-vacated external uniqueness), Step C1 (stream vacated `BufferDelete`s), Step C2 (stream new `BufferPut`s with exact `WriteIntent`), sets `rows_updated_`, and calls `slow_path_buffer_->Reset()`.

- [ ] **Step 3: Build & run all existing unit, integration, and SLT tests**
  - Run: `cmake --build build` (0 warnings) and `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure`.
  - Expected: All existing DML, EPQ, row-lock, PK-shift (`UPDATE t SET id = id + 1`), and unique-index tests PASS unchanged, 0 compiler warnings.

- [ ] **Step 4: Commit Task 3**
  - `git add src/execution/operator.hpp src/execution/operators/update.cpp`
  - `git commit -m "feat(exec): add streaming fast path and spillable slow path to PhysicalUpdate"`

---

### Task 4: Comprehensive Integration & Live TCP E2E Verification Tests

**Files:**
- Create: `tests/integration/large_txn_spill_test.cpp`
- Create: `tests/e2e/test_large_txn_spill.py`
- Modify: `CMakeLists.txt`

**Interfaces:**
- Consumes: `Database::Open`, `DbConfig::{txn_buffer_spill_bytes, txn_max_write_bytes}`, `Session`, `rocksql-server` CLI flags `--txn-buffer-spill-bytes` and `--txn-max-write-bytes`.
- Produces: Permanent Tier 1b integration suite (`LargeTxnSpillTest.*`) and Tier 3 live TCP wire E2E suite (`tests/e2e/test_large_txn_spill.py`).

- [ ] **Step 1: Write embedded integration tests in `tests/integration/large_txn_spill_test.cpp` and register in `CMakeLists.txt`**
  - `LargeTxnSpillTest.InsertSelectSelfAndCreateIndexBackfillAcrossSpill`: configure low `txn_buffer_spill_bytes = 8192`, bulk-insert rows, run `INSERT INTO t SELECT ... FROM t` (simultaneous scan + write spill!) and transactional `CREATE INDEX` backfill across spilled runs, verify RYOW queries before commit, commit, restart DB, verify index scans & row counts, and assert zero leftover `.spill` files in `<data_dir>/tmp`.
  - `LargeTxnSpillTest.PhysicalUpdateStreamingFastPathAndSpilledPkUniqueShift`: under `txn_buffer_spill_bytes = 4096`:
    - Verify non-PK/non-UNIQUE `UPDATE` creates zero `upd_*.spill` files and leaves exact rows + updated non-unique index entries.
    - Verify PK-shifting `UPDATE t SET id = id + 1` and `UNIQUE`-shifting `UPDATE t SET u = u + 100` spill cleanly, permit vacated-key reuse across spilled runs, reject true duplicate targets with `23505`, and persist accurately across restart.
  - `LargeTxnSpillTest.SpilledSavepointRollbackRestoresCommittedRowsAndRestart`: open explicit txn with low `txn_buffer_spill_bytes = 4096`, create `SAVEPOINT sp1`, spill large `UPDATE`/`DELETE`/`INSERT`s, execute `ROLLBACK TO SAVEPOINT sp1`, verify underlying committed rows are visible (not tombstoned), perform a small write, `COMMIT`, restart DB, and verify exact final state + zero leaked `.spill` files.
  - `LargeTxnSpillTest.HardWriteCap53400RollbackAndCrashSpillCleanup`:
    - Configure `txn_buffer_spill_bytes = 4096`, `txn_max_write_bytes = 32768`; verify bulk `INSERT`, streaming `UPDATE`, and PK-shifting `UPDATE` (early fail-fast in `Consume()`) all fail cleanly with `SqlState::CONFIGURATION_LIMIT_EXCEEDED` (`53400`), leave zero leaked `.spill` files, and allow recovery via `ROLLBACK TO SAVEPOINT` to commit earlier smaller writes.
    - Pre-plant stale `txn_999_committed_1.spill` and `upd_999_plans_1.spill` files in `<data_dir>/tmp/`, reopen `Database::Open`, and verify both stale files are cleaned up on boot.
  - `LargeTxnSpillTest.SpilledLargeTxnCommitsSoloAlongsideConcurrentSmallWriters`: run a spilled large writer concurrently with multiple small writers under Group Commit (`sync_wal = false`, `group_commit_delay_us = 2000`), verify all transactions commit with exact data integrity and zero leftover `.spill` files.

- [ ] **Step 2: Write live TCP wire E2E tests in `tests/e2e/test_large_txn_spill.py`**
  - `test_large_txn_spill_insert_update_savepoint_and_restart`: start `rocksql-server` via `server_factory("--txn-buffer-spill-bytes", "8192", "--txn-max-write-bytes", "2097152")`, execute large multi-statement `INSERT`, streaming `UPDATE`, PK-shifting `UPDATE t SET id = id + 1`, `SAVEPOINT` + large mutation + `ROLLBACK TO SAVEPOINT`, `COMMIT`, verify zero leftover `.spill` files in `<data_dir>/tmp/`, restart server, and verify durable rows & indexes.
  - `test_large_txn_max_write_bytes_53400_and_savepoint_recovery`: start `rocksql-server` with `--txn-buffer-spill-bytes 4096 --txn-max-write-bytes 32768`, verify exceeding the cap raises `psycopg` error with `sqlstate == "53400"`, verify `ROLLBACK TO SAVEPOINT` recovers the explicit transaction cleanly and commits prior small writes, and verify zero leftover `.spill` files.

- [ ] **Step 3: Build & run full 3-tier verification + ruff**
  - Run: `cmake --build build` (0 warnings)
  - Run: `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure` (100% PASS)
  - Run: `.venv/bin/ruff check --no-cache tests/e2e && .venv/bin/ruff format --check --no-cache tests/e2e` (clean)
  - Run: `ctest --test-dir build -L e2e -V --timeout 60 --output-on-failure` (100% PASS)

- [ ] **Step 4: Commit Task 4**
  - `git add CMakeLists.txt tests/integration/large_txn_spill_test.cpp tests/e2e/test_large_txn_spill.py`
  - `git commit -m "test(txn): add large-transaction spill integration and E2E verification tests"`
