# RockSQL Unified Single-FD Partitioned Spill & Zero-Copy Combine Design (Iteration G / 3A)

**Date:** 2026-12-11
**Status:** Draft (Builder-Checked — Pending User Approval)
**Scope:**
- **G1 (`SpillEngine` / `SpillStream` I/O Fast-Path):** `src/common/io/spill_engine.{hpp,cpp}`
- **G2 (Single-FD `SpillBackingFile`, `SpillPartitionHandle`, & `PartitionedSpillWriter`):** `src/common/io/spill_engine.{hpp,cpp}`, `src/execution/spill_partition_set.hpp`
- **G3 (Operator Migrations — All 6 Partitioned Spill Operators, Removing `InitSpillPartitionFiles` & `Copy*SpillFileRecords`):**
  - `HashAgg`: `src/execution/operators/{hash_agg_distinct_operators.hpp,hash_agg_internal.hpp,hash_agg_state.cpp,hash_agg_sink.cpp,hash_agg_combine.cpp,hash_agg_source.cpp}`
  - `HashJoin`: `src/execution/operators/{join_operators.hpp,hash_join_internal.hpp,hash_join_build.cpp,hash_join_probe.cpp,hash_join_spill.cpp}`
  - `Distinct`: `src/execution/operators/{hash_agg_distinct_operators.hpp,distinct.cpp}`
  - `SetOp`: `src/execution/operators/{window_setop_operators.hpp,set_op.cpp}`
  - `RecursiveUnion` (`CTE`): `src/execution/operators/{cte_subquery_operators.hpp,cte.cpp}`
  - `StreamAgg`: `src/execution/operators/{stream_agg_distinct_operators.hpp,stream_agg.cpp}`
- **Tests & Docs:** `tests/unit/{spill_engine_test,spill_store_test,memory_governance_test,agg_radix_sort_test}.cpp`, `docs/execution-engine.md`

---

## 1. Intent & Why

CPU profiling of `olap/spill_hash_agg` (`52.25 ms`, `3.76 MB` spilled) exposed a systemic VFS bottleneck shared by every Grace-Hash partitioned spill operator in RockSQL: **`48.2%` of total CPU** is spent in filesystem metadata syscalls (`__open` `19.4%`, `__unlink` `18.3%`, `close` `6.5%`, `stat` `4.0%`), plus **`14.8%` in `pwrite`** and **`11.8%` in `LZ4_compress_fast_extState`**.

Root causes verified in the codebase:
1. **1 OS file per logical partition (`16` files/level via `InitSpillPartitionFiles`, `src/execution/spill_partition_set.hpp:56-72`):**
   - A single `olap/spill_hash_agg` run creates & unlinks **352–512+ `.spill` files** (up to **4,608+** at `STANDARD` scale with `W = 7`) inside one `<data_dir>/tmp` directory concurrently across threads (`16×W` worker raw files + `16×W` worker partial files + `32` coordinator files + `256` depth-1 files), serializing on macOS APFS's per-directory vnode lock and creating `EMFILE` exposure under concurrent spilled queries.
2. **Per-open `fs::create_directories(spill_dir)` (`src/common/io/spill_engine.cpp:190`):**
   - Issues `stat()` on `spill_dir` on every single `.spill` file open (100% of the `4.0%` `stat` overhead).
3. **2× write + LZ4 re-compression amplification in parallel combine:**
   - Unlike `Sort` (which zero-copy moves worker `SpillStream`s), `HashAgg` (`CopySpillFileRecords`, `hash_agg_combine.cpp:555-598`), `HashJoin` (`CopyJoinSpillFileRecords`, `hash_join_build.cpp:1069, 1553`), and `Distinct` (`distinct.cpp:365-390`) read, LZ4-decompress, **LZ4-recompress**, and re-`pwrite` 100% of every worker's spilled partition files into coordinator files, then `close + unlink` all worker files.
4. **2× `pwrite()` syscalls + per-frame `comp_buf` allocation/deallocation (`src/common/io/spill_engine.cpp:1540-1584`):**
   - `SpillStream::WriteFramedBlock` allocates/destroys a fresh `TrackedByteBuffer comp_buf` (taking `OperatorMemoryPool` locks) on every flushed frame and issues two separate `::pwrite()` syscalls (a 9-byte header `pwrite` + payload `pwrite`).
5. **All 6 partitioned spill operators share the exact same architecture:** `HashAgg`, `HashJoin`, `Distinct`, `SetOp`, `RecursiveUnion`, and `StreamAgg`.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **G1:** Eliminate steady-state `stat()` from `OpenUniqueSpillFile` (`ENOENT`-only directory creation with trailing-slash normalization), halve `pwrite()` syscalls via single-`pwrite` 9-byte-header framing, and reuse persistent `comp_buf_` (with `ShrinkToFit` after oversized frames and full release on `ReleaseWriteBuffer()` / `Reset()`) while preserving the exact 9-byte on-disk frame format and eager `SpillStream` open-on-first-append semantics.
- **G2:** Introduce three general, reusable single-fd partitioned spill primitives in `src/common/io/spill_engine.{hpp,cpp}`:
  - `SpillBackingFile` (ref-counted via `std::shared_ptr`, 1 lazy OS fd, thread-safe single-`pwrite` framed block append returning `SpillBlockExtent`, automatic `close + unlink + ReleaseDiskBytes + OnStreamFileClosed` guarded by `opened_` on last ref release),
  - `SpillPartitionHandle` (lightweight multi-segment handle `{vector<Segment>, record_count, disk_bytes, raw_bytes}` with **$O(1)$ zero-copy `Append(SpillPartitionHandle&&)`** and lock-free positional-`pread()` `Reader`),
  - `PartitionedSpillWriter` (multiplexes `P` logical partitions onto a shared `SpillBackingFile` using `16 KiB` per-partition staging buffers + bounded `comp_buf_` tracked in `OperatorMemoryPool`, per-slot idempotent delta `recorded_*` tracking, supporting both one-shot `TakePartition(p)` handoff and iterative append-flush-read for `RecursiveUnion`).
- **G3:** Migrate **all 6 partitioned spill operators** (`HashAgg`, `HashJoin`, `Distinct`, `SetOp`, `RecursiveUnion`, `StreamAgg`) onto `PartitionedSpillWriter` / `SpillPartitionHandle`, deleting `InitSpillPartitionFiles`, `CopySpillFileRecords`, and `CopyJoinSpillFileRecords` (including migrating `HashJoin`'s `null_key_build_file`) so the codebase maintains strictly **one** partitioned spill mechanism.
- **Semantics & Parity:** Preserve 100% `SpillEngine` disk quota (`53100 DISK_FULL`), write throttling, `active_stream_files == 0` cleanup, `OperatorMemoryPool` scratch tracking (`spill_scratch_pool` peak/drain invariants in `MemoryBlindSpotsUnit`), `SpillStream` unit/corrupt-frame tests, worker telemetry accounting (no lost or double-counted spill bytes), and exact SQL/OLAP parity.

### Non-Goals / Anti-Goals
- **No change to `kDefaultSpillPartitions = 16`:** Keeps existing `HashJoin` 16-way striped probe locks (`probe_part_mu`) and memory-governance test budgets intact while still slashing `olap/spill_hash_agg` OS files by **~20×–50×** (`352–512+` → `~18–23` files, and `0` combine file copies).
- **No changes to `SpillEngine` pin/unpin block store (`Window`) or `Sort` / `CTE` single-stream `SpillStream`:** `Sort` already uses 1 fd per worker and zero-copy moves; `Window` block-store consolidation is orthogonal and out of scope for this iteration.
- **No minimum-size LZ4 skip that breaks existing small-frame compression tests:** Retain LZ4 on `raw_len > 1`, relying on `CompressBlockBestEffort`'s incompressible fallback + persistent `comp_buf_` + eliminating 2× combine re-compression.

---

## 3. Architecture & Detailed Design

### G1. `SpillEngine` & `SpillStream` Fast-Path Fixes (`src/common/io/spill_engine.{hpp,cpp}`)

1. **Zero-`stat` steady-state `OpenUniqueSpillFile` (`spill_engine.cpp:181-217`):**
   - Normalize trailing `/` on a local copy (`std::string dir = spill_dir; while (dir.size() > 1 && dir.back() == '/') dir.pop_back();`) so POSIX `"//"` paths are never emitted (handling `"/"` safely).
   - Build `path` directly via `(dir == "/") ? fmt::format("/{}_{}.spill", effective_prefix, seq) : fmt::format("{}/{}_{}.spill", dir, effective_prefix, seq)`.
   - Call `::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600)` directly FIRST (retrying `EINTR`).
   - **ONLY if `fd < 0 && errno == ENOENT`**: call `fs::create_directories(dir, ec)` (returning `INTERNAL_ERROR` if `ec`; note concurrent creation returns `false` with `!ec` cleanly) and retry `::open()` once.

2. **Single-`pwrite()` Framed Block Encoding & Bounded Persistent `comp_buf_` Reuse:**
   - Define shared internal helper `EncodePreframedBlock(uint8_t* raw_with_9b_prefix, size_t raw_len, SpillCompressionCodec codec, TrackedByteBuffer* comp_buf, size_t comp_buf_normal_cap, const uint8_t** out_framed_ptr, uint32_t* out_frame_disk_bytes)`:
     - Caller places `raw_len` payload bytes starting at `raw_with_9b_prefix + kFrameHeaderBytes (9)`.
     - If compression is attempted, `comp_buf` reserves `kFrameHeaderBytes + (raw_len - 1)` bytes (`force = true`) and compresses into `comp_buf->data() + kFrameHeaderBytes`.
     - If compressed output `< raw_len`: write 9-byte header `[flag, raw_len, stored_len]` at `comp_buf->data()`, returning `*out_framed_ptr = comp_buf->data()` and `*out_frame_disk_bytes = 9 + stored_len`.
     - Otherwise (raw fallback or `NONE`): write 9-byte header `[kFrameFlagRaw, raw_len, raw_len]` at `raw_with_9b_prefix` (never touching `[9 .. 9 + raw_len)` so failed writes preserve buffered payload intact!), returning `*out_framed_ptr = raw_with_9b_prefix` and `*out_frame_disk_bytes = 9 + raw_len`.
     - Execute **ONE** `io_detail::PwriteAll(fd, framed_ptr, frame_disk_bytes, start_offset)`.
     - **Oversized `NON_SPILLABLE` guard:** After writing any frame where `comp_buf->capacity() > comp_buf_normal_cap`, call `comp_buf->ShrinkToFit(comp_buf_normal_cap)` (or `Reset()` if `comp_buf_normal_cap == 0`) so a single multi-MB record never pins huge `NON_SPILLABLE` capacity until `Finalize()`!
   - In `SpillStream`:
     - Keep eager `OpenUniqueSpillFile` on first `AppendRecord()` (required by `spill_store_test.cpp:584-587`).
     - Store `TrackedByteBuffer comp_buf_` on `SpillStream` (plumbed through move ctor/assign, `Configure`, `ReleaseWriteBuffer`, `RebindMemPool`, and `Reset`), with `comp_buf_normal_cap = kFrameHeaderBytes + kIoBufferBytes`.
     - `write_buf_` reserves `kFrameHeaderBytes + kIoBufferBytes` and keeps `write_buf_len_` counting raw payload bytes starting at offset `kFrameHeaderBytes`; oversized records allocate `kFrameHeaderBytes + rec_size` in `oversized_raw`.
     - `FlushBufferedBlock()` preserves `write_buf_len_` on failure (`53100 DISK_FULL` / I/O error) until `Reset()`.
     - `ReleaseWriteBuffer()` resets both `write_buf_` and `comp_buf_` strictly when `write_buf_len_ == 0`.

---

### G2. Unified Single-FD Partitioned Spill Primitives (`src/common/io/spill_engine.{hpp,cpp}`)

#### 3.1 `SpillBlockExtent` & `SpillBackingFile`

```cpp
struct SpillBlockExtent {
  uint64_t offset = 0;
  uint32_t disk_bytes = 0;
  uint32_t raw_bytes = 0;
};
```

- **`SpillBackingFile`** (ref-counted via `std::shared_ptr`, 1 lazy OS fd):
  - `AppendPreframedBlock(const uint8_t* framed_data, uint32_t frame_disk_bytes, uint32_t raw_bytes, OperatorMemoryPool* mem_pool, SpillBlockExtent* out_extent)`:
    1. Compression & 9-byte header framing run **before** calling `AppendPreframedBlock` (100% parallel across threads without holding `write_mu_`).
    2. Before locking `write_mu_`: if `engine_ != nullptr`, call `engine_->TryReserveDiskBytes(frame_disk_bytes)` + `engine_->ThrottleWrite(frame_disk_bytes)`.
    3. Under `write_mu_`:
       - If `!opened_`: call `io_detail::OpenUniqueSpillFile(...)`; on error, `engine_->ReleaseDiskBytes(frame_disk_bytes)` and return error. Otherwise set `fd_.store(opened_fd, std::memory_order_release)`, `opened_ = true`, and `engine_->OnStreamFileOpened()`.
       - `const uint64_t start_offset = next_offset_;`
       - Execute ONE `io_detail::PwriteAll(fd, framed_data, frame_disk_bytes, start_offset)`. On error: `FtruncateAll(fd, start_offset)` + `engine_->ReleaseDiskBytes(frame_disk_bytes)` and return error (note `opened_` stays `true` so `~SpillBackingFile` closes/unlinks `fd_` and calls `OnStreamFileClosed()` symmetrically!).
       - Advance `next_offset_ = start_offset + frame_disk_bytes;` and `total_disk_bytes_.fetch_add(frame_disk_bytes, std::memory_order_relaxed);`.
    4. After unlocking `write_mu_`: if `engine_ != nullptr`, `engine_->RecordSpillWrite(frame_disk_bytes, raw_bytes)`. If `mem_pool != nullptr && mem_pool->QueryPool() != nullptr`, `mem_pool->QueryPool()->MarkSpilled()`.
    5. Return `*out_extent = SpillBlockExtent{start_offset, frame_disk_bytes, raw_bytes}`.
  - **`~SpillBackingFile()`:**
    - `int fd = fd_.exchange(-1, std::memory_order_acq_rel); io_detail::CloseAndUnlink(&fd, &file_path_);`
    - If `engine_ != nullptr`: if `opened_`, call `engine_->OnStreamFileClosed()`; if `const uint64_t bytes = total_disk_bytes_.load(std::memory_order_relaxed); bytes > 0`, call `engine_->ReleaseDiskBytes(bytes)`.

#### 3.2 `SpillPartitionHandle` (Zero-Copy Multi-Segment Partition & Lock-Free `Reader`)

- Holds `std::vector<Segment>` (`Segment{std::shared_ptr<SpillBackingFile> file; std::vector<SpillBlockExtent> extents;}`), `record_count_`, `total_disk_bytes_`, `total_uncompressed_bytes_`.
- **`Append(SpillPartitionHandle&& other) noexcept`:**
  - Guard `if (this == &other || other.record_count_ == 0) { if (this != &other) other.Reset(); return; }`.
  - Skip empty segments; coalesce adjacent segments sharing the same `Segment::file` pointer (`segments_.back().file == seg.file`).
  - Add `other.record_count_`, `other.total_disk_bytes_`, `other.total_uncompressed_bytes_`, and reset `other` cleanly to zero/empty.
- **`SpillPartitionHandle::Reader`:**
  - Retains a copy of `std::vector<Segment>` (keeping `std::shared_ptr<SpillBackingFile>` alive independently of the handle).
  - Reads each `SpillBlockExtent` in **ONE** `io_detail::PreadAll(fd, compressed_buf_.data(), ext.disk_bytes, ext.offset)` (zero wasted sequential read-ahead across sibling partitions' extents!).
  - Full frame validation matching `SpillStream::Reader::LoadNextFrame()`: `ext.disk_bytes >= kFrameHeaderBytes`, `stored_len == ext.disk_bytes - kFrameHeaderBytes`, `raw_len == ext.raw_bytes`, `raw_len > 0 && raw_len <= SpillStream::kMaxFrameRawBytes` (note 0-byte user payload encodes as 4-byte LE `0` → `raw_len == 4`), `flags in {0, 1, 2}`, and for compressed frames `stored_len > 0 && stored_len < raw_len`.
  - For `kFrameFlagRaw`, sets `bool using_raw_buf_ = true` (zero extra copy!) and computes the active buffer base dynamically in `Advance()` (`using_raw_buf_ ? compressed_buf_.data() + kFrameHeaderBytes : frame_buf_.data()`) — never caching a raw pointer across `Reader` moves!

#### 3.3 `PartitionedSpillWriter` (Single-FD Multi-Partition Staging Writer)

- `static constexpr size_t kDefaultPartitionBufferBytes = 16 * 1024;` (`16 KiB` per partition; 16 active partitions with `write_buf_` + `comp_buf_` peak at `~512 KiB`, half of old `16 × 64 KiB` write buffers alone, while `>= 64 KiB` satisfies `MemoryBlindSpotsUnit`!).
- Each `PartitionSlot` owns its own `write_buf_`, `comp_buf_`, `write_buf_len_`, `extents_`, `record_count_`, `total_disk_bytes_` (**flushed extents only**), `total_uncompressed_bytes_` (**flushed extents only**), `recorded_disk_bytes_`, and `recorded_uncompressed_bytes_`.
- **Thread-safety (`HashJoinProbeOp`):** Concurrent `AppendRecord(p1, ...)` and `AppendRecord(p2, ...)` (`p1 != p2`) under per-partition striped locks touch disjoint `PartitionSlot`s and flush through thread-safe `SpillBackingFile::AppendPreframedBlock()`. (`TrackedByteBuffer` uses `OperatorMemoryPool::Reserve` which is mutex-protected.)
- **Idempotent delta recording (`FlushPartitionAndRecord(p, tracker)` & `FlushAllAndRecord(tracker)`):**
  - Flushes `p` (no-op if `write_buf_len_ == 0`).
  - Computes unflushed delta `delta_raw = total_uncompressed_bytes_ - recorded_uncompressed_bytes_`, `delta_disk = total_disk_bytes_ - recorded_disk_bytes_`.
  - If `delta_disk > 0 || delta_raw > 0`: calls `tracker->RecordSpill(delta_raw, delta_disk, recorded_disk_bytes_ == 0 ? 1u : 0u)` and updates `recorded_*` immediately per partition — 100% safe across multi-phase lifecycles (`SetOp`, `RecursiveUnion`, `HashJoin` pruning) and mid-loop `53100 DISK_FULL` failures!
- **`ReleaseWriteBuffers()`:** For each slot `p`, resets `write_buf_` and `comp_buf_` strictly when `write_buf_len_ == 0` (matching `SpillStream::ReleaseWriteBuffer()`, ensuring `spill_scratch_pool.UsedBytes() == 0` right after `Finalize()`).
- **`TakePartition(p)`:** Moves flushed `{file_, extents_, record_count_, total_disk_bytes_, total_uncompressed_bytes_}` into a `SpillPartitionHandle` and clears slot `p` (asserting `write_buf_len_ == 0`).
- **`NewPartitionReader(p, mem_pool)`:** Snapshots `{file_, parts_[p].extents}` by value WITHOUT consuming slot `p` (for `RecursiveUnionSource::seen_partitions_` iterative append-flush-read!).

---

### G3. Migrating All 6 Partitioned Spill Operators

1. **`src/execution/spill_partition_set.hpp`:**
   - Remove `InitSpillPartitionFiles`, `FlushSpillPartitionFiles`, `FlushAndRecordSpillPartitions`, and `ResetSpillPartitionFiles`. Keep `kDefaultSpillPartitions`, `kDefaultMaxSpillDepth`, `kSpillCancelCheckStride`, `SpillHashSeedForDepth`, `SpillPartitionOfHash`, and add thin convenience helpers for `PartitionedSpillWriter` / `std::vector<SpillPartitionHandle>`.

2. **`HashAgg` (`hash_agg_distinct_operators.hpp`, `hash_agg_internal.hpp`, `hash_agg_state.cpp`, `hash_agg_sink.cpp`, `hash_agg_combine.cpp`, `hash_agg_source.cpp`):**
   - `HashAggState`:
     - Replace `sink_partitions` and `partial_agg_partitions` with `PartitionedSpillWriter`s sharing **one `std::shared_ptr<SpillBackingFile> worker_spill_file`** per worker (1 OS fd for both raw + partial!).
     - Maintain fixed 16-slot `std::vector<SpillPartitionHandle> pending_raw_handles` + `pending_partial_handles` (or pre-indexed `pending_partitions` compacted in `Finalize()`) + 1 `SpillPartitionHandle ungrouped_partial_handle` for ungrouped global aggregates (`!has_set_id_col && num_group_cols == 0`).
     - `PendingPartition` holds `SpillPartitionHandle raw_part` and `SpillPartitionHandle partial_part`.
     - `DistinctAggTracker` (`hash_agg_state.cpp:136, 256`) uses per-tracker `PartitionedSpillWriter` (1 fd per `COUNT(DISTINCT)` per recursion level, NOT sharing `worker_spill_file`, so draining tracker `j` unlinks its disk file before tracker `j+1`).
   - **Zero-Copy Combine (`hash_agg_combine.cpp`) & `Finalize` (`hash_agg_sink.cpp`):**
     - **Delete `CopySpillFileRecords` completely!**
     - **Case 1 (ungrouped global agg):** Flush+record each spilled worker's 1-partition `partial_agg_partitions` onto `&state_->tracker`, `Append` `TakePartition(0)` into `state_->ungrouped_partial_handle`; `Finalize()` flushes+records coordinator's `partial_agg_partitions` onto `&state_->tracker`, `Append`s `TakePartition(0)`, and calls updated `ReplayUngroupedPartialFile(state_->ungrouped_partial_handle, ...)` without double-recording!
     - **Case 2a & Path A (`any_spilled == true`):**
       - In Path A Phase 1 (parallel across workers): each worker spills resident groups into its own `partial_agg_partitions` (same `worker_spill_file`), calls `sink_partitions.FlushAll()` + `partial_agg_partitions.FlushAll()` + `ReleaseWriteBuffers()` in parallel!
       - Path A Phase 2 (and Case 2a) becomes a trivial $O(16 \times W)$ coordinator loop: record each worker's partition spill deltas onto `&state_->tracker` and `Append(local->sink_partitions.TakePartition(p))` / `Append(local->partial_agg_partitions.TakePartition(p))` into fixed 16-slot coordinator handles (`pending_raw_handles[p]` / `pending_partial_handles[p]`). **No Phase 2 scheduler dispatch, 0 coordinator files, 0 LZ4 re-compression, 0 record copies!**
     - **Case 2b (`!any_spilled`):** Preserves mid-combine spill branch (leaving active `state_->groups` + overflow `state_->partial_agg_partitions`); `Finalize()` flushes+records coordinator's `sink_partitions`/`partial_agg_partitions`, `Append`s `TakePartition(p)` into slots `[0..15]`, and compacts non-empty slots into `state_->pending_partitions` (at most ONE `PendingPartition` per `p`, zero duplicates!).
   - **`HashAggSource` / `HashAggWorkerSource` (`hash_agg_source.cpp`):**
     - Remove `RebindMemPool` boilerplate; pass `&worker_state_->spill_scratch_pool` directly into `part.raw_part.NewReader(...)` / `part.partial_part.NewReader(...)` and child `PartitionedSpillWriter`s.
     - `LoadSingleHashAggPartition` creates **1 `SpillBackingFile`** shared by `child_partitions` + `child_partial_partitions` (1 OS fd instead of 32 OS fds) and drops each consumed `PendingPartition` immediately on completion.

3. **`HashJoin` (`join_operators.hpp`, `hash_join_internal.hpp`, `hash_join_build.cpp`, `hash_join_probe.cpp`, `hash_join_spill.cpp`):**
   - **Delete `CopyJoinSpillFileRecords` completely!**
   - `HashJoinState`:
     - `PartitionedSpillWriter build_partitions` + 1-partition `PartitionedSpillWriter null_key_build_writer` sharing **1 `std::shared_ptr<SpillBackingFile> build_spill_file`** per worker!
     - Fixed 16-slot `std::vector<SpillPartitionHandle> build_part_handles` (preserving all 16 slots indexed by `part_idx` for `HashJoinProbeOp::PartitionSpilledProbeBatch` until `PrepareSpilledPairs()` prunes empty pairs!) + `SpillPartitionHandle null_key_build_handle`.
     - `PartitionedSpillWriter probe_partitions` (1 shared `SpillBackingFile` across 16 partitions protected by existing 16-way striped `probe_part_mu[p]`).
     - `PendingSpillPair` holds `SpillPartitionHandle build_part` and `SpillPartitionHandle probe_part`.
   - Combine (`CombineBuildStates` & `CombineAndFinalizeTypedParallel`): spilled workers flush+record onto `&state_->tracker` and `Append` `TakePartition(p)` into `build_part_handles[p]` (and `null_key_build_writer.TakePartition(0)` into `null_key_build_handle`); unspilled workers write into coordinator's `build_partitions`; `HashJoinBuildSink::Finalize()` flushes+records coordinator's writers and `Append`s `TakePartition(p)` onto `build_part_handles[p]` (and `null_key_build_handle`)!
   - `HashJoinSpill` recursive split (`hash_join_spill.cpp:331-334`): `child_builds` and `child_probes` share **1 `SpillBackingFile`** per split (1 fd instead of 32 fds), recording spill ONLY for surviving (non-pruned) pairs via `FlushPartitionAndRecord`, removing `RebindMemPool` in `SpilledHashJoinDrainWorkerOp` and passing worker's `spill_scratch_pool` into `NewReader(...)`.

4. **`Distinct` (`hash_agg_distinct_operators.hpp`, `distinct.cpp`):**
   - `DistinctState`: `PartitionedSpillWriter sink_partitions` (1 fd per worker), fixed 16-slot `std::vector<SpillPartitionHandle> combined_part_handles`, and `std::vector<PendingDistinctPartition>` holding `SpillPartitionHandle`.
   - `DistinctSink::CombineTypedWorkers`: spilled workers flush+record onto `&state_->tracker` and `Append(local->sink_partitions.TakePartition(p))` into `combined_part_handles[p]`; unspilled workers write into `state_->sink_partitions`; `Finalize()` flushes+records `state_->sink_partitions`, `Append`s `TakePartition(p)` into `combined_part_handles[p]`, and compacts non-empty slots into `state_->pending_partitions` (zero duplicates, zero copy!).
   - `DistinctSource` / `DistinctWorkerSource`: 1 `SpillBackingFile` per recursive split; pass worker `spill_scratch_pool` to `NewReader(...)`.

5. **`SetOp` (`window_setop_operators.hpp`, `set_op.cpp`):**
   - `SetOpState`: `left_partitions` and `right_partitions` (`PartitionedSpillWriter`s sharing 1 `SpillBackingFile` at depth 0, using idempotent `FlushAllAndRecord` across `SetOpSink::Finalize` invocations), and 1 `SpillBackingFile` per recursive split (`child_left` + `child_right` in `SetOpSource`, 1 fd instead of 32 fds).

6. **`RecursiveUnion` (`cte_subquery_operators.hpp`, `cte.cpp`):**
   - `RecursiveUnionSource`:
     - `seen_partitions_` (`PartitionedSpillWriter`, **its own dedicated `SpillBackingFile`**, 1 fd!) uses `FlushPartition(p)` + `NewPartitionReader(p)` across recursive iterations, computing exact per-iteration spill deltas via flushed-only `TotalDiskBytes(p)` / `TotalUncompressedBytes(p)`.
     - `cand_partitions_` (`PartitionedSpillWriter`, **strictly a SEPARATE `SpillBackingFile`** from `seen_partitions_`!) is reset and re-initialized at the end of every `DedupSpilledIteration()` so iteration `t`'s candidate file unlinks immediately before iteration `t+1`.
     - Inside `DedupPartitionRecursive`: `sub_seen` and `sub_cand` share a local `SpillBackingFile`; call `FlushAll()`, `ReleaseWriteBuffers()`, extract `TakePartition(s)` into local `SpillPartitionHandle` vectors, and `.Reset()` both writers **before** recursing (preventing multi-depth scratch accumulation!).

7. **`StreamAgg` (`stream_agg_distinct_operators.hpp`, `stream_agg.cpp`):**
   - `DistinctAggTracker`: uses `PartitionedSpillWriter` + `SpillPartitionHandle` per recursion level (1 fd instead of 16 fds); flush+record, `TakePartition(c)`, and `child_writer.Reset()` before recursing on the worklist; RAII automatically cleans up on all error paths.

---

## 4. Verification Plan

1. **Unit Tests:**
   - `tests/unit/spill_engine_test.cpp` & `tests/unit/spill_store_test.cpp`: `OpenUniqueSpillFile` `ENOENT` dir creation & trailing-slash normalization, single-`pwrite` framing, `ShrinkToFit` on oversized `comp_buf_`, `SpillBackingFile` disk quota `53100` + error rollback + `opened_`-guarded `active_stream_files == 0`, `PartitionedSpillWriter` multi-partition & shared-backing-file 1-fd multiplexing (empty partitions open 0 fds), `FlushPartitionAndRecord` idempotent delta tracking, `SpillPartitionHandle::Append()` O(1) multi-segment merge + self-append + adjacent-file coalescing + `NewReader()` parity across raw/LZ4/ZSTD/0-byte/oversized/corrupt frames, iterative `NewPartitionReader` append-flush-read, and concurrent multi-thread `AppendRecord(p)` under TSan!
   - `tests/unit/memory_governance_test.cpp`: verify `MemoryBlindSpotsUnit` (`Sort`, `HashJoin`, `HashAgg` `spill_scratch_pool` peak `>= 64 KiB`, `UsedBytes() == 0` after `Finalize()`, `active_stream_files == 0`).
2. **Full Test Suite + Sanitizers (ASan+UBSan & TSan) + Layer Check:**
   - `rocksql_execution_tests`, `rocksql_engine_unit_tests`, `rocksql_server_wire_tests`, `rocksql_integration_tests` (`AggJoinSpillTest`, `AggRadixSortIntegrationTest`, `HashJoin*`, `SetOp*`, `Distinct*`, `Cte*`, `RecursiveCte*`, `PhysicalOptStreamAggIntegrationTest`, `MemoryGovernance*`, `WindowPagedSpill*`).
   - ASan+UBSan and TSan on `SpillEngineTest.*`, `SpillStoreTest.*`, `AggJoinSpillTest.*`, and parallel `HashAgg`/`HashJoin` spill tests.
   - `-Wall -Wextra -Wpedantic` (0 warnings), `scripts/check_layer_deps.py` (0 SCCs).
3. **`-O3` OLAP Macro Benchmarks & Profile (`opt-olap-runtime-infra` → `opt-olap-single-fd-spill`):**
   - `python3 benchmarks/bench.py run --suite macro --scale quick --filter 'olap/' --compare benchmarks/baselines/opt-olap-runtime-infra.json --save opt-olap-single-fd-spill`
   - `python3 benchmarks/bench.py profile macro 'olap/spill_hash_agg' --scale quick --duration 2`
   - Verify dramatic speedup on `olap/spill_hash_agg` (target `52.25 ms` → `~20–28 ms`) and `olap/spill_external_sort`, confirm `__open`/`__unlink`/`close`/`stat` collapse from `48.2%` to near zero, 24/24 Row vs Columnar parity, and 0 regressions.
