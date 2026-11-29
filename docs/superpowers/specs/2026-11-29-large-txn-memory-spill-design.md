# Phase 3.4: Large-Transaction Memory Governance & Spill-to-Disk Design

**Date:** 2026-11-29  
**Status:** Ready for User Approval (Builder Check Completed)  
**Target Branch:** `main`  

---

## 1. Intent & Motivation

Today RockSQL buffers every uncommitted transaction mutation and every `UPDATE` row image entirely in heap RAM:

1. **`TxnWriteBuffer`** (`src/txn/txn_write_buffer.{hpp,cpp}`) stores four unbounded per-transaction structures in memory:
   - `stmt_write_set_` (`std::map<std::string, WriteEntry, std::less<>>`): staged writes for the active statement (preventing the Halloween Problem and enabling atomic statement rollback).
   - `committed_` (`std::map<std::string, WriteEntry, std::less<>>`): committed-statement writes visible to Read-Your-Own-Writes (RYOW) and flushed at `COMMIT`.
   - `write_conflict_ts_` (`std::map<std::string, uint64_t, std::less<>>`) and `stmt_conflict_ts_overrides_`: per-key `READ COMMITTED` First-Committer-Wins conflict timestamps.
   - `undo_log_` (`std::vector<UndoRecord>`): per-key snapshots captured whenever savepoints are active.
2. **`PhysicalUpdate`** (`src/execution/operators/update.cpp`) materializes **every** updated row's full `(old_row, new_row)` as `std::vector<Value>` inside `pending_updates_`, and then builds a second full copy inside `Finalize()` (`plans`, `vacated_pk_keys`, `vacated_unique_keys`, `vacated_idx_keys`, `seen_target_pks`, `seen_target_unique`) — even when `SET` modifies neither primary-key nor `UNIQUE`-index columns.
3. Because `std::map` nodes and `std::vector<Value>` incur ~5x–10x heap amplification over raw encoded bytes, a single large bulk `INSERT INTO ... SELECT`, `UPDATE`, `DELETE`, multi-statement batch, or transactional `CREATE INDEX` backfill can exhaust host RAM and crash the server with OOM — even when many concurrent connections are simply holding open uncommitted transactions.

Phase 3.4 bounds per-transaction resident memory via automatic spill-to-disk, protects host memory and disk with a configurable total-write hard ceiling, eliminates unnecessary materialization in `PhysicalUpdate`, and preserves 100% of RockSQL's MVCC, RYOW, `READ COMMITTED` EPQ, SSI, Savepoint, and Group Commit invariants.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Zero-overhead hot path for small transactions:** Transactions staying below `txn_buffer_spill_bytes` perform zero temp-file syscalls and run on the existing pure in-memory `std::map` fast path.
- **Bounded resident memory for large transactions:** When in-memory write-buffer state exceeds `txn_buffer_spill_bytes` (default `16 MiB`), `TxnWriteBuffer` transparently spills sorted runs (and chunked LIFO undo logs) to transaction-private files under `<data_dir>/tmp/`, keeping resident memory bounded while preserving exact point lookup (`Get`), sorted range merge (`TxnIterator`), `WriteIntent` transition rules, `READ COMMITTED` conflict timestamps, and nested/shadowed `SAVEPOINT` / `ROLLBACK TO SAVEPOINT` / `RELEASE SAVEPOINT` semantics.
- **Configurable total transaction write hard ceiling:** Enforce `txn_max_write_bytes` (default `256 MiB`; `0` disables) on total active write payload (memory + spilled) and prevent unbounded savepoint undo growth. Exceeding the limit aborts only the offending statement cleanly with PostgreSQL SQLSTATE `53400` (`configuration_limit_exceeded`), rolling back that statement's staged writes and temp files while leaving prior statements/savepoints intact (and protecting final atomic `rocksdb::WriteBatch` assembly at `COMMIT`).
- **Two-path `PhysicalUpdate`:**
  - **Streaming fast path (non-PK, non-UNIQUE updates):** `O(1)` operator memory — locks, runs EPQ, evaluates `SET`, checks `NOT NULL`, and streams directly into `txn_->BufferPut` / `txn_->BufferDelete` inside `Consume()`, skipping untouched secondary indexes.
  - **Spillable slow path (PK or UNIQUE index updates, e.g., `UPDATE t SET id = id + 1`):** Compacts staged plans immediately and spills mutation logs plus vacated/target key sets to `<data_dir>/tmp/` once resident memory exceeds `txn_buffer_spill_bytes`.
- **Safe Group Commit isolation:** Oversized/spilled transactions commit solo without coalescing with concurrent small DML transactions, and `TxnManager` never holds dangling `std::string_view` references into spilled buffer memory.
- **Guaranteed temp-file lifecycle & crash cleanup:** Temp files are unlinked immediately upon statement rollback, savepoint release (when stack empties), transaction commit/abort/destruction, and `PhysicalUpdate` teardown; `Database::Open()` sweeps any stale `.spill` files left in `<data_dir>/tmp/` after an unclean crash.

### Non-Goals
- External spill-to-disk for read-side blocking query operators (`SortSink`, `DistinctSink`, `PhysicalHashAgg`, `PhysicalHashJoin`). Those remain separate query-execution work outside Phase 3.4.
- Replacing RocksDB's atomic single-`WriteBatch` commit protocol with multi-batch 2PC / WritePrepared transactions (which is why `txn_max_write_bytes` provides an explicit upper bound on commit-time `WriteBatch` memory).
- Global cross-session memory governor / dynamic admission control across all connections simultaneously (Phase 3.4 bounds memory per transaction).

### Anti-Goals
- Polluting the main RocksDB instance with uncommitted transaction data (no shared `cf_spill` polluting BlockCache or triggering background compaction).
- Spawning per-transaction embedded `rocksdb::DB` instances (excessive MANIFEST/MemTable/fd/latency overhead).
- Introducing any new lock-order cycles or mutating disk spill state during `const` snapshot reads (`TxnIterator`).

---

## 3. Approaches Considered

| Approach | Summary | Trade-offs |
|---|---|---|
| **Approach A (Chosen)** | Self-contained lightweight sorted spill-run engine (`SortedSpillStore` + chunked LIFO `UndoSpillLog` + `SpillKeySet`) over POSIX `pread`/`pwrite` temp files under `<data_dir>/tmp/`, paired with `PhysicalUpdate` streaming fast path + spillable slow path and dual thresholds (`txn_buffer_spill_bytes` + `txn_max_write_bytes`). | **Pros:** Zero overhead on small txns; minimal fds (at most 1–4 per spilled txn); zero background threads or RocksDB overhead; `pread`-based lock-free concurrent readers; exact byte accounting.<br>**Cons:** Requires carefully implemented and thoroughly tested sorted-run binary format, sparse index, K-Way merge, and undo chunk reader. |
| **Approach B** | Spill to an ephemeral per-transaction `rocksdb::DB` or a shared temporary `cf_spill` inside the main `RocksEngine`. | **Pros:** Reuses RocksDB lookup/iteration.<br>**Cons:** Per-txn `rocksdb::DB` incurs heavy startup/teardown, MANIFEST/LOCK/MemTable overhead, and fd amplification; shared `cf_spill` pollutes main DB BlockCache, triggers extra compactions, and complicates crash recovery. |
| **Approach C** | Hard memory cap only (fail with `53200`/`53400` without spilling to disk) + `PhysicalUpdate` non-PK/UNIQUE streaming. | **Pros:** Minimal code complexity.<br>**Cons:** Prevents OOM crashes but cannot actually execute large transactions whose write set exceeds the per-txn memory budget. |

**User Decision:** **Approach A** with **Option 1** (dual-threshold protection: soft spill threshold `--txn-buffer-spill-bytes` default `16 MiB` + hard total-write ceiling `--txn-max-write-bytes` default `256 MiB`, SQLSTATE `53400`, spilled transactions commit solo).

---

## 4. Constraints & Global Invariants

1. **Global Lock Hierarchy Unchanged:** `TxnWriteBuffer` and `PhysicalUpdate` are single-transaction owned objects requiring **no new mutexes**. All spill I/O occurs strictly outside `LockManager::State::mu`, `Catalog::cache_mu_`, `SsiManager::State::mu`, `ActiveTxnRegistry::mu`, and `TxnManager::commit_queue_mu_`.
   - Note: During `TxnManager::ExecuteDmlGroupBatch()` / `ExecuteBarrierDdlCommit()`, the active Leader streams the committing transaction's `TxnWriteBuffer` via `ForEachCommittedWrite()` while holding the Active Leader Role (not holding `commit_queue_mu_`), matching the existing lock hierarchy.
2. **Concurrent `TxnIterator` Safety:** A single transaction may hold multiple concurrent `TxnIterator` instances (e.g., nested-loop joins or correlated subqueries scanning the same table). All reads against immutable spill runs MUST use positional `pread()` (never mutating the shared fd seek offset), so concurrent iterators and `FindCommitted()` calls on a `const TxnWriteBuffer` are completely race-free.
3. **Zero Compiler Warnings:** Clean under `-Wall -Wextra -Wpedantic` (C++20).
4. **Code Style:** Detailed educational comments explaining *why* invariants exist, with clear logical blank lines separating phases.

---

## 5. Configuration, Error Codes & Directory Lifecycle

### 5.1 New SQLSTATE (`src/common/status.hpp`)
Add:
```cpp
CONFIGURATION_LIMIT_EXCEEDED,  // 53400: configuration_limit_exceeded
```
Mapping in `SqlStateCode()`: returns `"53400"`. Used whenever a transaction exceeds `txn_max_write_bytes` (aligned with PostgreSQL's `temp_file_limit` SQLSTATE). Disk I/O errors during spill read/write/open return `SqlState::INTERNAL_ERROR` (`XX000`) with `errno` / `std::strerror(errno)` diagnostic text.

### 5.2 Configuration Structs & CLI Flags
In `src/common/config.hpp`:
```cpp
struct TxnBufferConfig {
  // Soft in-memory resident-byte threshold per transaction before spilling
  // write-buffer tiers / undo log / PhysicalUpdate slow-path staging to disk.
  // Set to 0 to disable automatic spilling (in-memory only).
  uint64_t spill_bytes = 16ULL * 1024ULL * 1024ULL;  // 16 MiB

  // Hard ceiling on total active write payload (memory + spilled) per
  // transaction. Exceeding this fails the current statement with SQLSTATE
  // 53400 (`configuration_limit_exceeded`). Set to 0 to disable the hard cap.
  uint64_t max_write_bytes = 256ULL * 1024ULL * 1024ULL;  // 256 MiB

  // Directory for transaction-private temporary `.spill` files. When empty,
  // `TxnManager` defaults to `<engine->data_dir()>/tmp`.
  std::string spill_dir;
};
```
Add to `DbConfig`:
- `uint64_t txn_buffer_spill_bytes = 16ULL * 1024ULL * 1024ULL;`
- `uint64_t txn_max_write_bytes = 256ULL * 1024ULL * 1024ULL;`

In `src/server/cli_config.cpp`:
- `--txn-buffer-spill-bytes` / `ROCKSQL_TXN_BUFFER_SPILL_BYTES`, range `[0, 1 GiB]` (`1024ULL * 1024ULL * 1024ULL`).
- `--txn-max-write-bytes` / `ROCKSQL_TXN_MAX_WRITE_BYTES`, range `[0, 64 GiB]` (`64ULL * 1024ULL * 1024ULL * 1024ULL`).
- Register both `CLI::Option*` in `ValidateUnconsumedEnvVars(...)`.

### 5.3 Spill Directory & Crash Recovery Cleanup
- `RocksEngine` stores `std::string data_dir_` (passed into `RocksEngine::Open(data_dir)`) and exposes `[[nodiscard]] const std::string& data_dir() const noexcept`.
- `Database::Open(config)` sets `txn_buffer_config.spill_dir = (std::filesystem::path(config.data_dir) / "tmp").string()` and calls `CleanupStaleSpillFiles(spill_dir)` **after** `RocksEngine::Open(config.data_dir)` succeeds (so RocksDB's exclusive directory `LOCK` guarantees no other server process owns `data_dir`).
- `CleanupStaleSpillFiles(spill_dir)` removes regular files ending in `.spill` inside `spill_dir` (if the directory exists), logging an `INFO` line with the count of cleaned files when `> 0` and returning an error only on unexpected filesystem failures (missing `tmp/` directory is a no-op).
- Temporary files are created **lazily** on the first spill event (`std::filesystem::create_directories(spill_dir)` on demand), so a database that never spills never even creates `<data_dir>/tmp/`.

---

## 6. Component Architecture

### 6.1 Core Spill Primitives (`src/txn/spill_store.{hpp,cpp}`)

A dedicated, self-contained module providing three reusable primitives backed by POSIX file descriptors (`open` with `O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC`, `0600`), `pread()`, `write()` (buffered), and immediate `unlink()` on cleanup/destruction:

#### A. `SortedSpillStore` (Ordered Immutable Runs + Sparse Index + K-Way Merge)
- **Purpose:** Stores ordered `(std::string key, std::string payload)` pairs across immutable sorted runs appended to a single file (`fd_`).
- **On-disk record format (per run):**
  ```
  [key_len: uint32 LE][val_len: uint32 LE][key_bytes][val_bytes]
  ```
  Run boundaries `[start_offset, end_offset)` are tracked in-memory via `RunMeta`:
  ```cpp
  struct SparseIndexEntry {
    std::string first_key;
    uint64_t file_offset = 0;
  };

  struct RunMeta {
    uint64_t start_offset = 0;
    uint64_t end_offset = 0;
    size_t entry_count = 0;
    std::string min_key;
    std::string max_key;
    std::vector<SparseIndexEntry> index;  // 1 anchor per ~64 KiB
  };
  ```
- **Constants (builder-tunable within reason):**
  - `kSparseIndexStrideBytes = 64 * 1024` (64 KiB — ~16 anchors per MiB, ~40–80 KB RAM for 100 MiB spilled).
  - `kIoBufferBytes = 64 * 1024` (64 KiB buffered writer / per-run iterator read-ahead).
  - `kMaxRunsBeforeCompaction = 16`.
- **Operations:**
  - `Status AppendSortedRun(const std::function<bool(std::string_view* key, std::string_view* val)>& next_fn)` (or templated range/iterator helper): writes records in ascending `key` order into the spill file, building `RunMeta` + sparse index in one pass, updating `total_disk_bytes_`, and opening the spill file lazily on the first run.
  - `Result<std::optional<std::string>> FindNewest(std::string_view key) const`:
    - Scans `runs_` from newest (`runs_.size() - 1`) to oldest (`0`).
    - Skips any run where `key < run.min_key || key > run.max_key` with zero disk I/O.
    - Binary-searches `run.index` (`upper_bound` - 1) to locate `[block_start, block_end)` and reads via `pread()` until `rec.key >= key`. Returns immediately on first exact match.
  - `Result<bool> Contains(std::string_view key) const`: same fence + sparse-index lookup without copying `val` (fast path for key-existence checks like `HasPendingStatementWrite` and `PhysicalUpdate` vacated-key sets).
  - `class RunCursor`: forward-only buffered `pread()` reader over a single `RunMeta` restricted to `[start_key, end_key)`. Seeks directly via `run.index` to the block containing `start_key`, skipping records `< start_key` and stopping at `>= end_key` or `run.end_offset`. Exposes `Valid()`, `Next()`, `Key()`, `Value()`, `status()`.
  - `Status CompactRuns(const std::function<std::string(std::string_view existing_val, std::string_view newer_val)>& merge_fn, const std::function<bool(std::string_view val)>& drop_fn = nullptr)`:
    - Triggered automatically during mutating flushes when `runs_.size() >= kMaxRunsBeforeCompaction`.
    - Performs a K-Way merge of all existing runs into a single new run in a fresh temp file (applying `merge_fn` across duplicate keys in oldest-to-newest order, and optionally dropping `drop_fn`-matching entries like `ERASED` markers when no older runs remain!).
    - Swaps `fd_` and `runs_`, updates `total_disk_bytes_`, and `unlink()`s the old temp file. On error, keeps existing `fd_`/`runs_` intact and unlinks the failed temp file.
  - `void Reset()` / `~SortedSpillStore()`: closes `fd_` and `unlink()`s the file path (idempotent, `noexcept`).

#### B. `UndoSpillLog` (Chunked LIFO Spill for Savepoints)
- **Purpose:** Spills `TxnWriteBuffer::UndoRecord` chunks sequentially on disk when savepoints are active and memory exceeds budget, supporting exact reverse (LIFO) unwinding during `ROLLBACK TO SAVEPOINT`.
- **Format:** Each flushed chunk is appended to `txn_<id>_undo_<seq>.spill` as a sequence of length-prefixed serialized `UndoRecord`s (storing `key`, `has_prev_entry`, `prev_entry` fields, `has_prev_conflict_ts`, `prev_conflict_ts`, `prev_min_write_conflict_ts`).
- In-memory metadata is a tiny `std::vector<UndoChunkMeta>` (`{uint64_t offset; uint64_t byte_len; size_t record_count;}`).
- `PushChunk(...)` appends a vector of `UndoRecord`s to disk and clears the vector; `PopChunk(&out_records)` `pread()`s the last chunk back into memory and pops `UndoChunkMeta` (optionally truncating the file tail via `ftruncate` to reclaim disk space immediately during partial rollbacks!).
- `Reset()` / `~UndoSpillLog()` closes and `unlink()`s the file immediately (e.g., when `ReleaseSavepoint()` empties `savepoints_`).

#### C. `SequentialSpillFile` (Append-Only Record Stream for `PhysicalUpdate` Slow Path)
- **Purpose:** Simple buffered append-only sequential record writer + sequential `pread()` reader used by `PhysicalUpdate`'s PK/UNIQUE slow path to spill serialized `RowMutationPlan` records and iterate them cleanly in `Finalize()` Phase B / C1 / C2 with `O(1)` memory. Unlinks automatically on `Reset()` / destructor.

---

### 6.2 `TxnWriteBuffer` Redesign (`src/txn/txn_write_buffer.{hpp,cpp}`)

#### A. Unified Committed Entry & Elimination of Separate `write_conflict_ts_` Map
Embed `READ COMMITTED` conflict timestamps and savepoint-rollback erasure state directly into the committed record:
```cpp
enum class CommittedEntryKind : uint8_t {
  PUT = 0,     // Live row/index mutation (`is_delete = false`)
  DELETE = 1,  // MVCC deletion tombstone (`is_delete = true`)
  ERASED = 2,  // Shadows an older spilled run after `ROLLBACK TO SAVEPOINT`
               // unwound a key that had no pre-savepoint entry; hidden from
               // all reads, iterators, and `Commit()`.
};

struct InternalCommittedEntry {
  CommittedEntryKind kind = CommittedEntryKind::PUT;
  WriteIntent intent = WriteIntent::UPDATE_OR_DELETE;
  std::optional<uint64_t> conflict_ts;  // Populated under READ_COMMITTED
  std::string value;
};
```
**Why this eliminates `write_conflict_ts_` cleanly:**
- In `TxnWriteBuffer`, a key exists in `write_conflict_ts_` **if and only if** it exists in `committed_` under `READ_COMMITTED`.
- Embedding `std::optional<uint64_t> conflict_ts` into `InternalCommittedEntry` cuts in-memory red-black tree allocations in half, automatically spills conflict timestamps alongside values in `committed_spill_`, and lets `ForEachCommittedWrite` pass `conflict_ts` directly to `TxnManager::ValidateTxnMvccWrites` with zero secondary lookups.

#### B. Four Internal Tiers & Memory Accounting
`TxnWriteBuffer` manages:
1. **`stmt_mem_` + `stmt_spill_`**: Active statement staging (`WriteEntry` values).
   - `stmt_conflict_ts_overrides_` + optional `stmt_override_spill_` (`SortedSpillStore` storing 8-byte `uint64_t` max override ts per key, spilled only if overrides alone grow large under contended `READ COMMITTED` bulk DML).
2. **`committed_mem_` + `committed_spill_`**: Committed-statement entries (`InternalCommittedEntry`).
   - **Pre-merged invariant:** Whenever `CommitStatement()` writes a key into `committed_mem_`, it first resolves the prior committed entry (from `committed_mem_` or `committed_spill_`), folds `MergeStatementEntry()` and preserves the earliest `conflict_ts`, and stores the fully-resolved `InternalCommittedEntry` into `committed_mem_`.
   - Therefore, across `committed_mem_` and `committed_spill_` runs (newest-to-oldest), **the newest entry for any key is ALWAYS authoritative** — point lookups stop at the first match and K-Way merge simply takes the newest generation (dropping `ERASED` entries).
   - During `committed_spill_` compaction (`CompactRuns`), duplicate older keys are discarded (`newer_val` wins) and `ERASED` markers are stripped completely because all runs are merged into one!
3. **`undo_mem_` + `undo_spill_`**: Active savepoint undo log (`UndoSpillLog`). Zero overhead (`undo_mem_` empty, no file) when `savepoints_.empty()`.
4. **Exact O(1) counters:**
   - `live_committed_count_`: exact count of live (`PUT` or `DELETE`, excluding `ERASED`) keys in `committed_` (memory + spilled). Guarantees `Empty() == (live_committed_count_ == 0)` even after spilling + `ROLLBACK TO SAVEPOINT`.
   - `committed_bytes_`: exact sum of `logical_key.size() + value.size() + sizeof(uint64_t)` over all live committed entries (`EstimatedWriteBytes()`), updated incrementally on every insert/overwrite/erase.
   - `stmt_payload_bytes_`: total payload bytes staged in the active statement (memory + `stmt_spill_` runs; conservative upper bound if the same key is overwritten across two `stmt_spill_` runs, reset to `0` on `CommitStatement()` / `RollbackStatement()`).
   - `resident_mem_bytes_`: tracked heap estimate across `stmt_mem_` + `stmt_conflict_ts_overrides_` + `committed_mem_` + `undo_mem_` (counting payload + fixed per-node container overhead constant `kMapNodeOverheadBytes = 64` so many tiny keys still trigger spilling before actual RSS grows large!).
   - `undo_total_bytes_`: total serialized undo bytes across `undo_mem_` + `undo_spill_` (reset to `0` when `savepoints_` empties).

#### C. Threshold Enforcement & Spill Trigger Rules
- **Hard Ceiling Check (`config_.max_write_bytes > 0`)**:
  - Before accepting a mutation in `BufferPut()` / `BufferDelete()`:
    - Compute prospective `total_active = committed_bytes_ + stmt_payload_bytes_ + delta_bytes`.
    - If `total_active > config_.max_write_bytes`: return `Status::Errorf(SqlState::CONFIGURATION_LIMIT_EXCEEDED, "transaction write buffer exceeded txn_max_write_bytes limit ({} bytes)", config_.max_write_bytes)` **without** mutating `stmt_mem_`.
  - During `CommitStatement()` (when `savepoints_` is non-empty):
    - Enforce `committed_bytes_ <= config_.max_write_bytes` (already implied unless `merge` expanded something unexpectedly) AND enforce undo disk safety cap `undo_total_bytes_ <= 2 * config_.max_write_bytes` (returning `53400` if a pathological savepoint overwrite loop exceeds `2x` the hard cap; before failing, roll back partial undo writes or check prospectively? Wait — see **Atomic `CommitStatement` Failure** below!).
  - **CRITICAL: Atomic `CommitStatement()` Failure Invariant:**
    - If `CommitStatement()` hits an I/O error or the undo cap midway through promoting `stmt_write_set_`, partial promotion into `committed_` would corrupt the transaction!
    - **Rule:** Check the undo cap prospectively BEFORE mutating `committed_` (using upper bound `undo_total_bytes_ + estimated_stmt_undo_bytes > 2 * config_.max_write_bytes` — Wait: what if `stmt` modifies keys that already have big `prev_entry` values in `committed_`? A single key's `prev_entry` is bounded by `committed_bytes_ <= max_write_bytes`, OR if `CommitStatement()` fails after starting, `Session` transitions `IN_TXN -> FAILED_TXN` (requiring `ROLLBACK` or `ROLLBACK TO SAVEPOINT`)! Wait: if `savepoints_` is active and `CommitStatement()` fails midway, rolling back to the statement's pre-commit `undo_pos` restores `committed_` **atomically** to its exact pre-statement state!).
    - **Make that an explicit invariant:** When `savepoints_` is non-empty, `CommitStatement()` snapshots `pre_stmt_undo_pos = total_undo_count_` and `pre_stmt_min_ts = min_write_conflict_ts_`. If any spill I/O error or undo cap (`2 * max_write_bytes`) occurs during promotion, `CommitStatement()` immediately unwinds `undo_log_` back to `pre_stmt_undo_pos` and clears `stmt_mem_`/`stmt_spill_`, guaranteeing **100% atomic statement rollback** even when `CommitStatement()` itself fails! And when `savepoints_` is empty, no undo cap applies (and any disk I/O failure during `committed_` spill leaves the explicit transaction in `FAILED_TXN`, where PostgreSQL mandates `ROLLBACK`).
- **Soft Spill Trigger (`config_.spill_bytes > 0`) — Phase-Restricted Spilling (Iterator-Safe):**
  - **Why phase-restricted spilling is required:** During statements such as `INSERT INTO ... SELECT`, `DELETE`, the streaming `PhysicalUpdate` fast path, and transactional `CREATE INDEX` backfill (`Catalog::CreateIndexInTxn`), an active `TxnIterator` holds `CommittedMap::const_iterator`s into `committed_mem_` and `RunCursor`s referencing `committed_spill_` file descriptors **while** the sink calls `BufferPut()`, `BufferDelete()`, and `RecordReadCommittedConflictTs()`. Flushing `committed_mem_` or compacting `committed_spill_` during those calls would invalidate live iterators.
  - **Rule 1 (Statement execution phase — `BufferPut` / `BufferDelete` / `RecordReadCommittedConflictTs`):** NEVER flush `committed_mem_` or compact `committed_spill_`. Track `stmt_resident_bytes_ = stmt_mem_bytes_ + stmt_override_mem_bytes_`. Whenever `stmt_resident_bytes_ >= config_.spill_bytes`, flush the larger non-empty statement tier (`stmt_mem_` -> `stmt_spill_` or `stmt_conflict_ts_overrides_` -> `stmt_override_spill_`) until `stmt_resident_bytes_ < config_.spill_bytes` (a single oversized entry is flushed cleanly to disk and drops `stmt_resident_bytes_` to `0`, preventing infinite loops). Using `stmt_resident_bytes_ >= spill_bytes` as an independent trigger also prevents run thrashing when `committed_mem_` from earlier statements is already near `spill_bytes`.
  - **Rule 2 (Statement boundary phase — `CommitStatement()` / `RollbackToSavepoint()`):** `Transaction::ScanRange()` mandates no active `TxnIterator`s across `CommitStatement()` / `RollbackToSavepoint()` (enforced in debug builds via an `active_iterators_` counter asserted `== 0`). Track `committed_and_undo_resident_bytes_ = committed_mem_bytes_ + undo_mem_bytes_`. Whenever `committed_and_undo_resident_bytes_ >= config_.spill_bytes`, flush the larger non-empty tier (`committed_mem_` -> `committed_spill_` or `undo_mem_` -> `undo_spill_`) until `committed_and_undo_resident_bytes_ < config_.spill_bytes`.
  - **Memory bound guarantee:**
    - Between statements (idle-in-transaction / after `CommitStatement()` / after `RollbackToSavepoint()`): `resident_mem_bytes_ <= config_.spill_bytes` (strict, modulo a single oversized entry while being inserted before its immediate flush).
    - Mid-statement during simultaneous scan + write: `resident_mem_bytes_ <= 2 * config_.spill_bytes` (`<= 1x` in `committed_mem_ + undo_mem_` plus `<= 1x` in `stmt_mem_ + stmt_conflict_ts_overrides_`).

#### D. `CommitStatement()` Semantics with Spilled `stmt_spill_`
1. **Fast path (`!stmt_spill_.HasRuns() && !committed_spill_.HasRuns() && savepoints_.empty()`)**:
   - Identical to today's pure in-memory loop over `stmt_mem_` -> `committed_mem_` (plus checking `MaybeSpill()` if `committed_mem_` crosses `spill_bytes`). Zero extra allocations, zero disk I/O!
2. **Spilled `stmt` path (`stmt_spill_.HasRuns()`)**:
   - Open a K-Way merge cursor across all `stmt_spill_` runs + `stmt_mem_` in **ascending key order, oldest-to-newest generation** (`run_0 -> run_1 -> ... -> stmt_mem_`).
   - For each distinct `key`, fold `MergeStatementEntry(&acc, next)` across all statement runs containing `key` to obtain the exact net statement mutation.
   - Look up any `stmt_conflict_ts_overrides_` (checking `stmt_conflict_ts_overrides_` mem + `stmt_override_spill_` via `max` across matching runs) for `effective_conflict_ts`.
   - Resolve the prior committed entry in `committed_` (via `FindCommittedInternal(key)` — fast path checks `committed_mem_`, then `committed_spill_.FindNewest(key)`), merge via `MergeStatementEntry`, record `UndoRecord` if `!savepoints_.empty()`, write to `committed_mem_` (spilling to `committed_spill_` whenever `resident_mem_bytes_ >= spill_bytes`), and update `live_committed_count_` + `committed_bytes_`.
   - Clear `stmt_mem_`, `stmt_conflict_ts_overrides_`, `stmt_spill_.Reset()`, `stmt_override_spill_.Reset()`, `stmt_payload_bytes_ = 0`.

#### E. Updated `TxnWriteBuffer` & `Transaction` Public API Signatures
Methods that can now fail due to spill I/O or `53400` hard cap return `Status` / `Result<T>`:
- `[[nodiscard]] Status BufferPut(std::string logical_key, std::string encoded_value, WriteIntent intent);`
- `[[nodiscard]] Status BufferDelete(std::string logical_key);`
- `[[nodiscard]] Status RecordReadCommittedConflictTs(std::string_view logical_key, uint64_t conflict_ts);`
- `[[nodiscard]] Result<bool> HasPendingStatementWrite(std::string_view logical_key) const;`
- `[[nodiscard]] Status CommitStatement(uint64_t stmt_read_ts, IsolationLevel iso);` (and `[[nodiscard]] Status Transaction::CommitStatement();`)
- `[[nodiscard]] Result<std::optional<WriteEntry>> FindCommitted(std::string_view logical_key) const;`
- `[[nodiscard]] Result<bool> HasCommitted(std::string_view logical_key) const;` (and `[[nodiscard]] Result<bool> Transaction::HasLocalWrite(std::string_view logical_key) const;`)
- `[[nodiscard]] Result<std::optional<uint64_t>> LookupWriteConflictTs(std::string_view logical_key) const;`
- `[[nodiscard]] Status ForEachCommittedWrite(const std::function<bool(std::string_view, const WriteEntry&, std::optional<uint64_t>)>& fn) const;` (plus an overload without the 3rd arg or updating the 4 internal callers in `txn_manager.cpp` + unit tests).
- `TxnWriteBuffer::Iterator`:
  - Adds `[[nodiscard]] const Status& status() const noexcept;`
  - Pure in-memory mode (when `!committed_spill_.HasRuns()`) uses a direct `CommittedMap::const_iterator` (zero heap allocation, zero K-Way heap overhead!).
  - Spilled mode uses a `std::unique_ptr<MergeState>` holding a min-heap over `committed_mem_` + overlapping `committed_spill_` `RunCursor`s, deduplicating by newest generation and skipping `CommittedEntryKind::ERASED`.
  - `TxnIterator` checks `mem_iter_.status()` in its constructor and after every `mem_iter_.Next()`, propagating any spill read error directly into `TxnIterator::status_`.
- Observability helper on `TxnWriteBuffer` & `Transaction`:
  ```cpp
  struct TxnBufferStats {
    size_t resident_mem_bytes = 0;
    size_t spilled_disk_bytes = 0;
    size_t spill_count = 0;
    size_t committed_count = 0;
    size_t estimated_write_bytes = 0;
    bool has_spilled = false;
  };
  [[nodiscard]] TxnBufferStats GetStats() const noexcept;
  ```

---

### 6.3 `TxnManager` Integration (`src/txn/txn_manager.{hpp,cpp}`)

1. **Constructor & Config:**
   - Extend `TxnManager` constructor with `TxnBufferConfig txn_buffer_config = {}` (with safe default so existing unit tests compile with minimal/zero churn; if `txn_buffer_config.spill_dir.empty()` and `engine != nullptr && !engine->data_dir().empty()`, automatically default `spill_dir` to `<engine->data_dir()>/tmp`).
   - Pass `(txn_id, txn_buffer_config_)` into `Transaction` -> `TxnWriteBuffer` on `Begin()`.
2. **Solo Commit for Spilled Transactions (`CommitRequest::force_solo`):**
   - Set `req.force_solo = (!has_overlay && txn->write_buffer_.HasSpilledData())`.
   - In `ExecuteDmlGroupBatch(leader_req)`:
     - If `leader_req->force_solo` is true, skip the `delay_us` wait and do NOT drain any Followers (`batch` has size 1).
     - When a non-solo Leader drains `commit_queue_`, stop strictly before any `candidate->is_barrier || candidate->force_solo` so the spilled transaction runs next on its own as a solo batch.
   - In `AcquireLeadershipOrWait(req)`: wake a sleeping Leader if `req->is_barrier || req->force_solo` (treating `force_solo` like a batch boundary so it doesn't sit behind `delay_us`).
3. **No Dangling `string_view` in `in_batch_writes`:**
   - Replace `std::unordered_map<std::string_view, InBatchKeyState>` with `std::unordered_map<std::string, InBatchKeyState>` (with transparent hash/equal or `std::string` lookup), AND bypass populating/probing `in_batch_writes` completely when `batch.size() == 1` (zero extra key copies on solo commits — including all spilled transactions!).
4. **Immediate Spill File Reclamation on `Commit()`:**
   - In `CompleteCommittedTransaction()`, call `txn->write_buffer_.Clear()` so any `.spill` files are closed and unlinked immediately upon commit (without waiting for `~Transaction()`).
5. **Propagating `ForEachCommittedWrite` & `HasLocalWrite` Errors:**
   - `ValidateTxnMvccWrites()` checks the `Status` returned by `ForEachCommittedWrite` and uses the inline `std::optional<uint64_t> conflict_ts` parameter directly (eliminating per-key `LookupWriteConflictTs` lookups during validation!).
   - All callers of `Transaction::BufferPut` / `BufferDelete` / `CommitStatement` / `HasPendingStatementWrite` / `HasLocalWrite` (`insert.cpp`, `delete.cpp`, `update.cpp`, `lock_rows.cpp`, `epq_helpers.hpp`, `catalog.cpp`, `session.cpp`) propagate `Status` errors cleanly and roll back statements on failure.

---

### 6.4 `PhysicalUpdate` Two-Path Redesign (`src/execution/operators/update.cpp` & `src/execution/operator.hpp`)

At `PhysicalUpdate` construction time, statically analyze `table_` and `assignments_`:
- Compute `assigned_col_mask` (set of column indices targeted by `assignments_`).
- `modifies_pk_`: true iff any `pk_idx` in `table_->pk_col_indices` is in `assigned_col_mask`.
- `modifies_unique_index_`: true iff any `idx` in `table_->indexes` with `idx.is_unique == true` has any `kc.col_idx` in `assigned_col_mask`.
- `affected_index_indices_`: subset of index positions `idx_i` in `table_->indexes` whose keys can change (`modifies_pk_` is true OR any `kc.col_idx` of `idx` is in `assigned_col_mask`). Untouched indexes are never re-encoded or rewritten!

#### Path 1: Streaming Fast Path (`!modifies_pk_ && !modifies_unique_index_`)
- **Why it is 100% safe:**
  - `old_pk_key == new_pk_key` for every row; no unique index key changes.
  - Every non-unique index key includes `pk_values` as a suffix; because `PhysicalUpdate`'s child is a single-table scan yielding distinct PKs and PK columns are immutable, no row's new non-unique index key can ever collide with another row's old or new index key.
  - `TxnIterator` scans `(RocksDB @ read_ts) MERGE committed_` and never reads `stmt_write_set_`, guaranteeing Halloween safety.
  - Any mid-statement failure (`NOT NULL`, `/ 0`, cancellation, lock timeout, or `53400` write-buffer limit) returns error from `Consume()` -> `Session` calls `txn->RollbackStatement()`, atomically discarding all staged writes and statement locks.
- **Execution:**
  - `Consume(chunk)`: runs existing Phase 1 (row lock `old_pk_key` + `CheckPostLockRow` EPQ) and Phase 2 (vectorized / per-row EPQ `SET` evaluation + `NOT NULL` check), then **immediately** emits for each surviving row:
    1. `txn_->BufferPut(old_pk_key, RowCodec::EncodeLiveRow(table_->schema_version, new_row), WriteIntent::UPDATE_OR_DELETE)`
    2. For each `idx_i` in `affected_index_indices_`: encode `old_rec` and `new_rec`; if `old_rec.key != new_rec.key`, call `txn_->BufferDelete(old_rec.key)` then `txn_->BufferPut(new_rec.key, new_rec.val, WriteIntent::INSERT)`; else if `old_rec.val != new_rec.val`, call `txn_->BufferPut(new_rec.key, new_rec.val, WriteIntent::UPDATE_OR_DELETE)`.
    3. Increment `rows_updated_`.
  - `Finalize()`: simply returns `Status::Ok()`.
  - **Operator memory:** Strictly `O(1)` (a single chunk).

#### Path 2: Spillable Slow Path (`modifies_pk_ || modifies_unique_index_`)
Needed when rows can shift PKs or unique keys (e.g., `UPDATE items SET id = id + 1`), where intra-statement vacated keys may be reused by other rows in the same statement.
- **Spill Budget & Early `txn_max_write_bytes` Enforcement:**
  - Uses `txn_->spill_config()` (`spill_bytes`, `max_write_bytes`, `spill_dir`, plus `txn_->txn_id()`).
  - **Fail-fast hard ceiling in `Consume()` (Engineer's Call):** To prevent a runaway PK/UNIQUE-shifting `UPDATE` over a table much larger than `txn_max_write_bytes` from spilling gigabytes of `upd_*.spill` files and acquiring unbounded row locks before Phase C1/C2, `UpdatePlanBuffer::Append()` accumulates `projected_write_bytes_` — the exact projected `TxnWriteBuffer` payload that Phase C1/C2 will emit (`EntryEstimatedBytes` for each vacated delete + each new PK/changed-index put). Whenever `max_write_bytes > 0 && (txn_->write_buffer_estimated_bytes() + projected_write_bytes_) > max_write_bytes`, `Consume()` fails fast immediately with SQLSTATE `53400` (`CONFIGURATION_LIMIT_EXCEEDED`), tearing down `upd_*.spill` files via `~PhysicalUpdate()` and rolling back statement locks. (This gives `53400` precedence over late-row `23505`, matching PostgreSQL `temp_file_limit` and the streaming fast path; any update fitting within `txn_max_write_bytes` runs full `Finalize()` Step B0/B1 uniqueness validation unchanged.)
- **Eliminate Double Materialization (`PendingUpdateRow` removed):**
  - Instead of storing `std::vector<Value> old_row` + `new_row` and converting to `RowMutationPlan` later, `Consume()` immediately encodes the compact `RowMutationPlan` (`old_pk_key`, `new_pk_key`, `new_encoded_row`, and only `affected_index_indices_` `old_idx`/`new_idx` pairs) into an `UpdatePlanBuffer`:
    - While in-memory bytes `< spill_bytes` (or `spill_bytes == 0`): keeps `RowMutationPlan`s in `std::vector<RowMutationPlan>`, vacated keys in `std::set<std::string>`, and target PK/unique keys in `std::set<std::string>` (checking intra-statement duplicates immediately in `Consume()` or `Finalize()`).
    - Once in-memory bytes `>= spill_bytes`: spills `RowMutationPlan`s sequentially to `SequentialSpillFile` (`upd_<txn_id>_plans_<seq>.spill`), spills `vacated_pk_keys` / `vacated_idx_keys` / `vacated_unique_keys` into `SortedSpillStore`s (empty payload), and spills `target_pk_keys` / `target_unique_keys` into `SortedSpillStore`s (storing raw key runs, checked for duplicates in `Finalize()` via a single linear K-Way merge detecting any consecutive equal keys — zero random I/O!).
- **`Finalize()` Steps (bounded memory in both in-memory and spilled modes):**
  - **Step B0 (Intra-statement uniqueness check — fail fast before blocking on destination PK locks):**
    - Check `target_pk_keys` (and each modified `UNIQUE` index's `target_unique_keys`) for duplicates (via linear K-Way merge when spilled, or already-checked `seen` set when in-memory). Raise `23505` immediately on duplicate target key.
  - **Step B1 (Lock destination PKs & validate external uniqueness):**
    - Stream `UpdatePlanBuffer` sequentially once:
      - If `plan.old_pk_key != plan.new_pk_key`: check cancellation, acquire `EXCLUSIVE` row lock on `plan.new_pk_key`, and if `!vacated_pk_keys.Contains(plan.new_pk_key)`, verify `!key_exists_for_unique_check(plan.new_pk_key)` (`23505`).
      - For each modified `UNIQUE` index `idx_i`: if `new_rec.is_unique_non_null && old_rec.key != new_rec.key && !vacated_unique_keys[idx_i].Contains(new_rec.key)`, verify `!key_exists_for_unique_check(new_rec.key)` (`23505`).
  - **Step C1 (Emit vacated tombstones):** Stream `UpdatePlanBuffer` once, calling `txn_->BufferDelete(...)` for all `old_pk_key != new_pk_key` and `old_idx.key != new_idx.key` (propagating `Status`).
  - **Step C2 (Emit new puts):** Stream `UpdatePlanBuffer` once, calling `txn_->BufferPut(...)` with exact `WriteIntent` (`UPDATE_OR_DELETE` if unchanged or contained in `vacated_pk_keys` / `vacated_idx_keys`, else `INSERT`), propagating `Status`.
  - **Teardown:** Reset & unlink all spill files at the end of `Finalize()` AND in `~PhysicalUpdate()`.

---

## 7. Verification Strategy

1. **Unit Tests (`tests/unit/spill_store_test.cpp` & `tests/unit/txn_write_buffer_test.cpp`):**
   - `SortedSpillStore`: multi-run insertion, fence-key pruning, sparse-index point lookup (first/middle/last/missing keys, values > 64 KiB), range scan `[start, end)`, automatic run compaction (`>= 16` runs), concurrent `RunCursor` reads via `pread`, and `unlink` on reset/destruct.
   - `UndoSpillLog`: multi-chunk push/pop LIFO order, partial rollback `ftruncate`, full release cleanup.
   - `TxnWriteBuffer` spill semantics:
     - Small txns trigger 0 spills and create 0 files.
     - Large txns exceeding `spill_bytes` keep `resident_mem_bytes <= spill_bytes` between statements (and `<= 2 * spill_bytes` mid-statement while scanning + writing without invalidating active iterators), preserve exact RYOW `FindCommitted` + `NewCommittedIterator` merge order, preserve `WriteIntent` (`DELETE -> INSERT => UPDATE_OR_DELETE`, `INSERT -> UPDATE => INSERT`) across spilled statement runs and spilled committed runs.
     - Nested & shadowed `SAVEPOINT` / `ROLLBACK TO SAVEPOINT` / `RELEASE SAVEPOINT` across spilled `committed_` + spilled `undo_log_` (verifying `ERASED` shadowing restores RocksDB visibility, `Empty()` / `EstimatedWriteBytes()` return to 0, and `MinWriteConflictTs()` restores accurately).
     - `READ COMMITTED` per-key `conflict_ts` + EPQ overrides preserved across spill.
     - Hard ceiling `txn_max_write_bytes` raises `53400`, rolls back active statement cleanly without corrupting earlier committed statements or savepoints, and allows subsequent smaller writes after `ROLLBACK TO SAVEPOINT`.
2. **Integration Tests (`tests/integration/large_txn_spill_test.cpp`):**
   - Bulk `INSERT`, `DELETE`, `UPDATE` (both non-PK streaming fast path AND PK-shifting `UPDATE t SET id = id + 1` / `UNIQUE` index-shifting slow path with spill), and transactional `CREATE INDEX` backfill under low `txn_buffer_spill_bytes` (e.g., `8 KiB`): verify exact row/index results before & after `COMMIT` and after DB restart, verify `PhysicalUpdate` fast path creates 0 update-spill files, verify solo commit behavior in Group Commit stats alongside concurrent small writers, verify `53400` rollback recovery, and verify `Database::Open()` cleans up pre-planted stale `.spill` files in `<data_dir>/tmp/`.
3. **End-to-End Wire Tests (`tests/e2e/test_large_txn_spill.py`):**
   - Launch `rocksql-server` with `--txn-buffer-spill-bytes 16384 --txn-max-write-bytes 262144`:
     - Verify large multi-statement `INSERT` + `UPDATE` (streaming + PK-shift) + `SAVEPOINT` / `ROLLBACK TO SAVEPOINT` + `COMMIT` + server restart durability over live PostgreSQL wire protocol, and verify zero leftover `.spill` files in `<data_dir>/tmp/`.
     - Verify exceeding `--txn-max-write-bytes` returns PostgreSQL SQLSTATE `53400` (`configuration_limit_exceeded`), keeps the connection healthy after `ROLLBACK` or `ROLLBACK TO SAVEPOINT`, and leaves zero leaked temp files.

---

## 8. Items Explicitly Left to the Builder

- Exact internal binary encoding helpers (little-endian uint32/uint64 serialization) for `InternalCommittedEntry`, `UndoRecord`, and `RowMutationPlan`.
- Choice of exact `kMapNodeOverheadBytes` constant (`48–64` bytes) and `kSparseIndexStrideBytes` / `kIoBufferBytes` (`32–64 KiB`).
- Exact helper decomposition inside `src/txn/spill_store.{hpp,cpp}` and `src/execution/operators/update.cpp`.
- Updating existing unit tests to assert `.ok()` on the newly `[[nodiscard]]` `BufferPut` / `BufferDelete` / `CommitStatement` / `HasLocalWrite` signatures.
