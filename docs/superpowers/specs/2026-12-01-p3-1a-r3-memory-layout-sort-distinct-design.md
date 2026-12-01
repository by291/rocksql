# RockSQL Phase 3.1a — R3 Core Storage Layout, MemoryManager & Spillable Sort/Distinct Design Spec

**Date**: 2026-12-01
**Roadmap Item**: Phase 3 Item 1 (Part A of 2) — `R3 内存治理与高性能存储`
**Scope**:
1. Zero-allocation `RowCodec` -> `DataChunk` direct decoding (`SeqScan` & `IndexScan` hot paths).
2. `TupleDataCollection` compact 64 KiB block-allocated row layout + `RowLayout` (with 12-byte small-string inline optimization, exact byte accounting, direct `DataChunk` gather/scatter, binary-safe spill serialization, in-place row comparison, and canonical PG hashing).
3. `LinearProbingHashTable`: vectorized cache-friendly power-of-two open-addressing hash table with 1-byte fingerprint salt.
4. `MemoryManager` + RAII `MemoryTracker` + transactional `work_mem` GUC (`SET [LOCAL]` / `SHOW` / `RESET`, default `4MB`, range `[64kB, 1GB]`) + `DbConfig::max_query_memory_bytes` + `EXPLAIN ANALYZE` memory/spill telemetry.
5. External K-Way Merge `Sort` (1 spill fd across arbitrary run counts, multi-pass merge compaction for > 32 runs, stability preservation via `(run_id, seq_in_run)` tie-breaking, lazy streaming `SortSource`).
6. Partitioned Grace-Hash `Distinct` (`P = 16` lazy partitions, upper-bit partitioning, recursive salted re-partitioning for skew/tiny `work_mem`, one-partition-at-a-time streaming `DistinctSource` with immediate partition unlink).

**Deferred to Phase 3.1b**: `HashAgg` migration + spill, `HashJoin` migration + Grace Hash Join spill, `NestedLoopJoin` `TupleDataCollection` migration.

---

## 1. Goals, Non-Goals & Anti-Goals

### Goals
- Eliminate per-row `std::vector<Value>` boxing and `std::string` allocations on `SeqScan` / `IndexScan` hot paths and inside `Sort` / `Distinct`.
- Enforce accurate per-operator `work_mem` memory limits and optional instance-wide `max_query_memory_bytes` limits so large `ORDER BY` and `DISTINCT` queries spill cleanly to `<data_dir>/tmp/*.spill` instead of OOMing.
- Guarantee **100% behavioral equivalence** between in-memory execution and spilled execution across all 13 RockSQL scalar types (`BOOLEAN`, `INT4`, `INT8`, `FLOAT8`, `TEXT`, `NUMERIC`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `INTERVAL`, `UUID`, `BYTEA`, `JSONB`), including NULL placement, `-0.0 == +0.0`, `NaN == NaN`, `INTERVAL '1 mon' == INTERVAL '30 days'`, `JSONB '1' == JSONB '1.0'`, embedded `\0` bytes, and `Sort` arrival-order stability.
- Maintain zero new external dependencies (`vcpkg.json` untouched), clean layering (no `storage -> execution` include cycle), zero compiler warnings under `-Wall -Wextra -Wpedantic`, and deterministic spill file & memory-accounting cleanup on normal completion, early `LIMIT` stop, `57014` cancellation, or error.

### Non-Goals / Anti-Goals
- Do NOT introduce `storage -> execution` header coupling when accelerating `RowCodec`.
- Do NOT open one OS file descriptor per sort run (must stay bounded to 1 fd per `Sort` spill file to prevent `EMFILE` under tiny `work_mem`).
- Do NOT break existing `EXPLAIN ANALYZE` output format expectations (`(actual rows=... time=...ms)` stays intact; memory/spill metrics append cleanly as a separate trailing block).

---

## 2. Approaches Considered

| Approach | Description | Trade-offs | Decision |
|---|---|---|---|
| **A (Chosen)** | Two-stage delivery: **3.1a** (RowCodec direct chunk decode + `TupleDataCollection` + `LinearProbingHashTable` + `MemoryManager`/`work_mem` + External `Sort` + Partitioned `Distinct`) -> **3.1b** (`HashAgg`/`HashJoin`/`NestedLoopJoin` migration & spill) | Clean reviewable diff size per milestone; lets 3.1a harden `TupleDataCollection`, `LinearProbingHashTable`, and `MemoryManager` under independent `pro` review before 3.1b builds `HashAgg`/`HashJoin` on top of them | **Selected** |
| **B** | Single monolithic PR replacing all 5 operators + RowCodec + MemoryManager at once | 30+ files touched simultaneously; high risk of subtle spill/memory bugs escaping review | Rejected |

---

## 3. Detailed Component Design

### 3.1 Zero-Allocation `RowCodec` -> `DataChunk` Decoding
- **Layering**: `src/storage/` MUST NOT include `src/execution/`.
- **`src/storage/row_codec.hpp`**:
  - Add a lightweight header-only or inline helper `RowCodec::DecodeRowHeader` + `RowCodec::ForEachProjectedCell(raw_val, schema, projected_col_indices, callback)` (validating `kLiveTag`, `col_count == schema.size()`, directory bounds, and per-column `[start_off, end_off]` invariants identically to `RowCodec::DecodeRow`).
  - For each projected output column `out_c` (`0 .. projected.size() - 1`), invokes `callback(out_c, schema[col_idx], is_null, cell_sv)` with zero heap allocations.
- **`src/execution/tuple_utils.{hpp,cpp}`**:
  - Add `Status DecodeLiveRowToChunk(std::string_view raw_val, std::span<const LogicalType> full_schema, std::span<const uint32_t> projected_col_indices, DataChunk* dst_chunk, size_t dst_row)`.
  - Writes directly into `dst_chunk->data(out_c)` via typed setters (`SetNull`, `SetBool`, `SetInt4`, `SetInt8`, `SetFloat8`, `SetNumeric`, `SetDate`, `SetTimestamp`, `SetTimestampTz`, `SetInterval`, `SetUuid`, `SetText`, `SetBytea`, `SetJsonb`), validating exact payload byte lengths (`1`, `4`, `8`, `16`) and valid boolean byte (`0x00`/`0x01`) identically to `RowCodec::DecodeRow`.
  - When `projected_col_indices` is empty (e.g., `SELECT 1 FROM t`), still validates the row header/tag/col_count and returns `Status::Ok()`.
- **Call Sites Updated**:
  - `src/execution/operators/seq_scan.cpp` (`PhysicalSeqScan::GetData`)
  - `src/execution/operators/index_scan.cpp` (all 4 non-covering base-row decode sites: PK point lookup, unique secondary point lookup, PK range scan, secondary range scan).

### 3.2 `RowLayout` & `TupleDataCollection` (`src/execution/tuple_data_collection.{hpp,cpp}`)
- **`RowLayout`**:
  - Constructed from `std::vector<LogicalType> types`.
  - Layout per fixed-width row slot (unaligned-safe via `std::memcpy`, padded to 8-byte multiple for cache efficiency):
    - `[0 .. bitmap_bytes)`: NULL bitmap (`bitmap_bytes = (col_count + 7) / 8`, bit `c` set iff col `c` is NULL).
    - Per column `c` at `col_offsets_[c]`:
      - `BOOLEAN`: 1 byte (`uint8_t`)
      - `INT4`, `DATE`: 4 bytes (`int32_t`)
      - `INT8`, `FLOAT8`, `TIMESTAMP`, `TIMESTAMPTZ`: 8 bytes (`int64_t` / `double`)
      - `NUMERIC`, `INTERVAL`, `UUID`: 16 bytes (`Int128` / `PgInterval` / `PgUuid`)
      - `TEXT`, `BYTEA`, `JSONB`: **16-byte `CompactStringSlot`**:
        - `uint32_t len` (bytes `0..3`)
        - If `len <= 12`: bytes `4 .. 4 + len` store the string **inline** (zero heap block allocation, zero pointer chasing!).
        - If `len > 12`: bytes `4..7` store first 4 bytes prefix (for fast inequality rejection without dereferencing the heap pointer!), bytes `8..15` store `const char* ptr` pointing into `TupleDataCollection`'s stable `HeapBlock` arena!
      - `SQL_NULL`: 0 bytes (always marked NULL in bitmap).
  - `row_width_` = `AlignUp(total_bytes, 8)` (minimum 8 bytes even for 0-column schemas so `rows_per_block` is well-defined).
- **Block Allocation & O(1) Addressing (`TupleDataCollection`)**:
  - `kDataBlockSize = 64 * 1024` (64 KiB); actual block byte size `block_bytes_ = std::max(kDataBlockSize, layout_.row_width())`, `rows_per_block_ = block_bytes_ / layout_.row_width()`.
  - `std::vector<std::unique_ptr<uint8_t[]>> data_blocks_`: every block holds up to `rows_per_block_` fixed rows.
  - `std::vector<HeapBlock> heap_blocks_` (64 KiB each) + `std::vector<std::unique_ptr<char[]>> large_heap_blocks_` (for values > 64 KiB): pointer-stable for the entire lifetime of `TupleDataCollection` until `Reset()`.
  - Contiguous `uint64_t row_id`: `RowPtr(row_id) = data_blocks_[row_id / rows_per_block_].get() + (row_id % rows_per_block_) * layout_.row_width()`.
  - Exact memory accounting: `ResidentBytes()` = `data_blocks_.size() * block_bytes_ + total_heap_bytes_ + data_blocks_.capacity() * sizeof(void*)`.
  - Optional `MemoryTracker*` passed into `TupleDataCollection` so every newly allocated `DataBlock` / `HeapBlock` automatically reserves bytes in `MemoryTracker` and `Reset()` / `~TupleDataCollection()` releases them!
- **Operations on `RowLayout` / `TupleDataCollection`**:
  - `AppendRow(const DataChunk& chunk, size_t chunk_row) -> uint64_t`
  - `AppendRowFromVectors(std::span<const Vector> cols, size_t row_idx) -> uint64_t` (used by `Sort` to pack `[sort_keys..., payload_cols...]` into one single `TupleDataCollection`!)
  - `AppendChunk(const DataChunk& chunk)`
  - `GatherToChunk(std::span<const uint64_t> row_ids, size_t col_offset, size_t col_count, DataChunk* out)` (reads compact rows straight into `out` columns `[0..col_count)`, zero `Value` allocation).
  - **Self-contained binary spill codec**:
    - `SerializeRow(const uint8_t* row_ptr, std::string* out)` and `SerializeChunkRow(const DataChunk& chunk, size_t row_idx, std::string* out)`:
      - Format: `[null_bitmap: bitmap_bytes][for each non-null col: fixed bytes OR (uint32 LE len + raw bytes)]`.
    - `AppendSerializedRow(std::string_view bytes) -> Result<uint64_t>`
    - `DeserializeRowToChunk(std::string_view bytes, size_t col_offset, size_t col_count, DataChunk* dst, size_t dst_row) -> Status` (allows external `Sort` merge cursor to decode spilled rows straight into output `DataChunk` without intermediate `TupleDataCollection`!).
    - `CompareSerializedRows(std::string_view lhs, std::string_view rhs, ...)` OR deserialize key prefix -> wait: for `Sort` K-Way merge, each run cursor keeps its current row in a tiny 1-row `TupleDataCollection` (or `RowView` decoded into a flat buffer of `row_width_` bytes + varlen backing string) so comparing two run heads uses the **exact same `RowLayout::CompareRows(lhs_ptr, rhs_ptr, ...)`** with zero code duplication!
  - **In-Place PG-Exact Comparison (`RowLayout::CompareColumns`)**:
    - Compares column `c` of `lhs_row` vs `rhs_row` honoring `(is_desc, nulls_first)`:
      - NULL vs non-NULL handled identically to `CompareSortValues` (`nulls_first` never flipped by `is_desc`).
      - `FLOAT8`: PG total order (`-Inf < finite < +Inf < NaN`, `-0.0 == +0.0`, `NaN == NaN`).
      - `INTERVAL`: `ComparePgInterval`.
      - `UUID`: `ComparePgUuid`.
      - `TEXT` / `BYTEA`: `std::string_view` unsigned byte comparison (using the 4-byte inline prefix fast-path when `len > 12`).
      - `JSONB`: `jsonb::CompareJsonbText`.
  - **Canonical PG Hashing & Equality (`HashChunkRow`, `HashCompactRow`, `EqualCompactRowToChunk`, `EqualCompactRows`)**:
    - SplitMix64 / FNV-1a-64 mixing with configurable `uint64_t seed` (enabling independent hash seeds for recursive re-partitioning!).
    - Canonicalization invariants before hashing (matching PG equality/distinctness 100%):
      - NULL -> fixed distinct sentinel mixed into hash.
      - `FLOAT8`: `-0.0 -> +0.0`; any `std::isnan(v) -> canonical qNaN bits`.
      - `INTERVAL`: hash `IntervalTotalUsecs(iv)` (`Int128` -> low 64 + high 64) so `INTERVAL '1 mon'` and `INTERVAL '30 days'` ALWAYS hash identically!
      - `JSONB`: encode via `jsonb::EncodeJsonbAsc(raw_jsonb)` into a reusable scratch buffer and hash those canonical bytes so `1` and `1.0` ALWAYS hash identically!
      - `NUMERIC`: hash raw `Int128` (same column has uniform `(p, s)`).
      - `BOOLEAN`, `INT4`, `INT8`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `UUID`, `TEXT`, `BYTEA`: hash raw bytes directly.

### 3.3 `LinearProbingHashTable` (`src/execution/hash_table.hpp`)
- Open-addressing power-of-two linear-probing table storing compact 16-byte slots + separate 1-byte salt array (or packed `{uint64_t hash; uint64_t value;}` + `uint8_t salt` where `salt == 0` means empty, `salt = static_cast<uint8_t>((hash >> 57) | 0x80u)` means occupied with 7-bit fingerprint!):
  - Separating `std::vector<uint8_t> salts_` (`1 byte/slot`) from `std::vector<Slot> slots_` (`16 bytes/slot`: `{uint64_t hash, uint64_t payload}`) keeps 64 salt bytes per CPU cache line so probing skips empty/mismatched slots without touching `slots_`!
  - Max load factor `0.70` (grows 2x when `(size_ + 1) * 10 > capacity_ * 7`).
  - API:
    - `template <typename EqualFn> uint64_t* Find(uint64_t hash, EqualFn&& eq)`
    - `template <typename EqualFn> std::pair<uint64_t*, bool> Emplace(uint64_t hash, uint64_t payload, EqualFn&& eq)` (inserts if not present; returns `{slot_payload_ptr, inserted}`)
    - `void Reset()` (frees storage cleanly)
    - `size_t MemoryBytes() const noexcept` (`salts_.capacity() + slots_.capacity() * sizeof(Slot)`)
  - Optional `MemoryTracker*` integration so growth/rehash updates memory tracking accurately (and callers can check `ShouldSpill()` BEFORE triggering a rehash!).

### 3.4 `MemoryManager`, `MemoryTracker`, `work_mem` GUC & Telemetry
- **`src/execution/memory_manager.{hpp,cpp}`**:
  - `class MemoryManager`:
    - Owned by `Database` (declared before `txn_manager_` / `catalog_` so it outlives all sessions/pipelines).
    - Holds `uint64_t max_query_memory_bytes_` (`0` = unlimited), `std::atomic<uint64_t> current_bytes_{0}`, `std::atomic<uint64_t> peak_bytes_{0}`.
    - `TryReserve(uint64_t bytes)` / `ForceReserve(uint64_t bytes)` / `Release(uint64_t bytes)` / `CurrentBytes()` / `PeakBytes()` / `WouldExceedLimit(uint64_t additional_bytes)`.
  - `class MemoryTracker`:
    - Per-operator RAII memory budget tracker (`work_mem_bytes`, `MemoryManager*`, `spill_dir`).
    - Tracks `used_bytes_`, `peak_bytes_`, `spilled_bytes_`, `spill_count_`.
    - `ShouldSpill(uint64_t additional_bytes = 0) const noexcept`: returns `true` iff `(work_mem_bytes_ > 0 && used_bytes_ + additional_bytes > work_mem_bytes_)` OR `(manager_ != nullptr && manager_->WouldExceedLimit(additional_bytes))`.
    - `Reserve(uint64_t bytes)` / `Release(uint64_t bytes)` / `RecordSpill(uint64_t bytes)`.
    - `~MemoryTracker()` automatically calls `manager_->Release(used_bytes_)` if `used_bytes_ > 0`!
- **`ExecContext` (`src/execution/exec_context.hpp` & `src/execution/pipeline.cpp`)**:
  - Add:
    - `MemoryManager* memory_manager = nullptr;`
    - `uint64_t work_mem_bytes = 4ULL * 1024ULL * 1024ULL;` (`4 MiB`)
    - `std::string spill_dir;`
  - Propagate ALL 3 fields inside `MakeEffectiveExecContext(...)` in `src/execution/pipeline.cpp`!
- **`DbConfig` & CLI (`src/common/config.hpp`, `src/server/cli_config.cpp`, `src/server/database.{hpp,cpp}`)**:
  - Add `uint64_t work_mem_bytes = 4ULL * 1024ULL * 1024ULL;` (`--work-mem` / `ROCKSQL_WORK_MEM`, range `[64 KiB, 1 GiB]`).
  - Add `uint64_t max_query_memory_bytes = 0;` (`--max-query-memory` / `ROCKSQL_MAX_QUERY_MEMORY`, `0` = unlimited, max `64 GiB`).
  - `Database` owns `std::unique_ptr<MemoryManager> memory_manager_` and exposes `spill_dir()` (`<data_dir>/tmp`, already cleaned on startup by `CleanupStaleSpillFiles` in `TxnManager`!).
- **Transactional `work_mem` GUC (`src/server/session.hpp`, `src/server/session_guc.cpp`, `src/server/session.cpp`)**:
  - Add `uint64_t work_mem_bytes = 4ULL * 1024ULL * 1024ULL;` to `SessionGucs` (initialized from `db_->config().work_mem_bytes`).
  - Support `SET [LOCAL] work_mem = '64kB' | '4MB' | '1GB' | 4096 | DEFAULT`, `SHOW work_mem`, `RESET work_mem`, `RESET ALL`.
  - Parser accepts bare integer (kB per PG!) or size string with case-insensitive suffix `B` / `kB` / `MB` / `GB` (rejecting `< 64 KiB` or `> 1 GiB` or malformed strings with `22023` `INVALID_PARAMETER_VALUE`).
  - Formatter emits PG-style concise units (`"64kB"`, `"4MB"`, `"1GB"`).
  - Note: `work_mem` does NOT affect query planning/result semantics, so it does NOT need to invalidate `PreparedStatement` plan cache!
- **`EXPLAIN ANALYZE` Memory & Spill Telemetry (`src/planner/physical_plan.hpp`, `src/execution/pipeline.{hpp,cpp}`, `src/planner/explain.cpp`)**:
  - Add `uint64_t peak_memory_bytes = 0; uint64_t spilled_bytes = 0; uint32_t spill_runs = 0;` to `OperatorTelemetry`.
  - Add `PipelineTelemetryTable::RecordMemoryStats(const PhysicalPlanNode* node, uint64_t peak_mem, uint64_t spilled_bytes, uint32_t spill_runs)` (taking `max` for `peak_mem`, summing `spilled_bytes`/`spill_runs`).
  - `SortSink`/`SortSource` and `DistinctSink`/`DistinctSource` report their `MemoryTracker` stats to `exec_ctx_->telemetry` on `Finalize()` / `GetData()` completion (passing the operator's `const PhysicalPlanNode*` into `SortState` / `DistinctState` from `PipelineBuilder`).
  - `explain.cpp`: appends ` (memory=...)` or ` (memory=... spill=... runs=...)` after `(actual rows=... time=...ms)` ONLY when `peak_memory_bytes > 0 || spilled_bytes > 0`.

### 3.5 External K-Way Merge `Sort` (`src/execution/operators/sort.cpp`)
- **Row Layout**: Single `TupleDataCollection` storing `[sort_key_0 .. sort_key_{k-1}, payload_0 .. payload_{m-1}]` (`num_keys = order_by.size()`, `num_payload = schema_types.size()`).
  - Storing keys inline ahead of payload columns means every sort comparison reads contiguous fixed bytes in a single row slot!
- **Run Spilling (`MultiRunSpillFile` built on `SequentialSpillFile` / positional `pread`)**:
  - Extend `SequentialSpillFile` (in `src/txn/spill_store.{hpp,cpp}`) with a tiny, non-breaking `Reader NewRangeReader(uint64_t start_offset, uint64_t end_offset)` method + `uint64_t CurrentWriteOffset() const noexcept` (`flushed_disk_bytes_ + write_buf_.size()`).
  - That lets `Sort` append **arbitrarily many sorted runs** into ONE single `SequentialSpillFile` (`1 fd` total!), recording `struct SortRun { uint64_t start_offset; uint64_t end_offset; uint64_t row_count; uint32_t run_id; }` per run!
- **Consume Phase (`SortSink::Consume`)**:
  1. Evaluate `order_by_` expressions into `key_vecs`.
  2. Append `[key_vecs..., chunk cols...]` rows into `in_mem_tuples_` (charging `MemoryTracker`).
  3. After appending each chunk (or mid-chunk if a single chunk has huge varlen strings), if `tracker_.ShouldSpill()` AND `in_mem_tuples_.RowCount() > 0` AND `!spill_dir_.empty()`:
     - Flush current `in_mem_tuples_` as a sorted run (`FlushInMemoryRun()`):
       - Sort `perm = [0..n-1]` via `std::stable_sort` using `RowLayout::CompareRows` on columns `[0..num_keys)`.
       - Record `start_offset = spill_file_.CurrentWriteOffset()`.
       - Serialize each `perm[i]` row into `spill_file_.AppendRecord(...)` and `Flush()`.
       - Record `SortRun{start_offset, end_offset, n, next_run_id++}` and call `tracker_.RecordSpill(end_offset - start_offset)`.
       - Call `in_mem_tuples_.Reset()` (releasing memory immediately!).
- **Finalize Phase (`SortSink::Finalize`)**:
  - **In-memory path** (`runs_.empty()`):
    - Compute `sorted_perm_` via `std::stable_sort` over `[0..n-1]` using `RowLayout::CompareRows` on `[0..num_keys)`. No row copy needed — `SortSource` gathers straight from `in_mem_tuples_` via `sorted_perm_`!
  - **External merge path** (`!runs_.empty()`):
    - If `in_mem_tuples_.RowCount() > 0`, call `FlushInMemoryRun()` so all rows reside in `runs_` and RAM is freed.
    - **Multi-pass fan-in bound (`kMaxMergeFanIn = 32`)**: while `runs_.size() > kMaxMergeFanIn`:
      - Merge the first `kMaxMergeFanIn` runs into a fresh replacement `SequentialSpillFile` using the K-way min-heap (preserving `(run_id, seq_in_run)` stability!), keeping remaining runs or compacting all runs in rounds of `<= 32`, swapping the backing `SequentialSpillFile` cleanly so old temp files are unlinked immediately!
    - Open one `SequentialSpillFile::Reader` per final run (`<= 32` readers, `<= 2 MiB` total read-ahead buffers) and seed the streaming **K-Way min-heap** inside `SortState`.
    - Each active run slot holds a single decoded compact row (`RowBuffer`: `std::vector<uint8_t>` fixed slot + `std::string` varlen backing) so min-heap comparisons invoke `RowLayout::CompareRows` directly with zero `Value` allocation!
    - Equal-key tie-breaker: `(run_id, row_seq_in_run)` ascending -> guarantees exact `std::stable_sort` arrival-order stability even across multi-pass external merges!
- **Source Phase (`SortSource::GetData`)**:
  - In-memory path: slices `sorted_perm_[cursor_ .. cursor_ + batch]` and calls `in_mem_tuples_.GatherToChunk(slice, num_keys, num_payload, chunk)`.
  - External merge path: pops up to `kStandardVectorSize` rows from the K-way min-heap, writes payload columns `[num_keys .. num_keys + num_payload)` directly into `chunk`, advances the popped run's reader, and re-sifts the heap! On exhaustion, closes readers and unlinks the spill file immediately!
  - Periodically checks `exec_ctx_->CheckCancelled()` during `FlushInMemoryRun`, compaction, and merge so `statement_timeout` / `pg_cancel_backend` interrupts large external sorts promptly!

### 3.6 Partitioned Grace-Hash `Distinct` (`src/execution/operators/distinct.cpp`)
- **In-Memory Fast Path**:
  - `DistinctState` holds `TupleDataCollection tuples_` + `LinearProbingHashTable ht_` + `MemoryTracker tracker_`.
  - For each incoming row `r` in `chunk`:
    - Compute 64-bit canonical PG hash `h = layout_.HashChunkRow(chunk, r, /*seed=*/0)`.
    - Probe `ht_.Find(h, [&](uint64_t existing_id) { return layout_.EqualCompactRowToChunk(tuples_.RowPtr(existing_id), chunk, r); })`.
    - If already present -> skip!
    - If new -> append row to `tuples_` and insert `(h, row_id)` into `ht_`.
    - Check `tracker_.ShouldSpill()` after each chunk (or before rehash if `ht_` would exceed `work_mem_bytes`).
- **Spill Transition (Partitioned Grace Hash)**:
  - Upon first `ShouldSpill()` (when `!spill_dir_.empty()` and `tuples_.RowCount() > 0`):
    1. Enter `spilled_ = true` mode with `kNumPartitions = 16` lazy `SequentialSpillFile`s (`depth = 0`).
    2. Partition function at recursion `depth`: `PartitionOf(hash, depth) = (hash >> 32) % kNumPartitions` (with hash computed using `HashSeed(depth) = 0x9e3779b97f4a7c15ULL * depth` so each recursion level produces statistically independent partitions!).
    3. Migrate every existing unique row in `tuples_` to its partition file via `layout_.SerializeRow(row_ptr, &buf)` + `partitions_[p].AppendRecord(buf)`.
    4. Call `ht_.Reset()` and `tuples_.Reset()` — releasing all in-memory rows and hash table slots immediately!
  - All subsequent incoming chunks in `spilled_` mode bypass the hash table completely: compute `h = layout_.HashChunkRow(chunk, r, seed0)`, serialize row, and append to `partitions_[PartitionOf(h)].AppendRecord(buf)`!
- **Finalize & Streaming Source (`DistinctSource::GetData`)**:
  - In-memory path: `Finalize()` calls `ht_.Reset()` (releasing hash table RAM immediately) and `DistinctSource` scans `tuples_` in batches of `kStandardVectorSize`.
  - Spilled path: `Finalize()` flushes all non-empty partition files and pushes them onto a work stack `pending_partitions_` (`struct PendingPartition { SequentialSpillFile file; uint32_t depth; }`).
  - `DistinctSource::GetData`:
    - If `active_tuples_` has unread rows (`active_cursor_ < active_tuples_.RowCount()`), emit next `kStandardVectorSize` batch directly via `GatherToChunk` and return `HAVE_MORE_OUTPUT`.
    - Otherwise, reset `active_tuples_` & `active_ht_`, pop the next `PendingPartition` from `pending_partitions_`, and stream-deduplicate it using `seed = HashSeed(depth + 1)`:
      - While reading records from `part.file`: deserialize into scratch `TupleDataCollection` / probe `active_ht_`.
      - **Recursive Skew Guard**: if `active_tuples_` + `active_ht_` exceeds `work_mem_bytes` AND `part.depth < kMaxPartitionDepth` (`4`):
        - Split `active_tuples_` AND the remaining unread records of `part.file` into `kNumPartitions` child `PendingPartition`s at `depth + 1` (using `HashSeed(depth + 1)`), unlink `part.file`, push non-empty children onto `pending_partitions_`, and continue!
      - Once `part.file` finishes fitting in memory: destroy `active_ht_` and unlink `part.file` immediately, set `active_cursor_ = 0`, and emit batches!
    - Checks `exec_ctx_->CheckCancelled()` between partitions and every 1024 records!

---

## 4. Verification & Testing Plan

1. **Unit Tests (`tests/unit/p3_1a_r3_memory_sort_distinct_test.cpp`)**:
   - `DecodeLiveRowToChunk`: exact round-trip across all 13 `TypeId`s + NULLs + empty projection + corrupt payload rejection.
   - `TupleDataCollection` & `RowLayout`: inline `<= 12B` vs heap `> 12B` vs large `> 64 KiB` strings/BYTEA/JSONB (with embedded `\0`), multi-block random access, `SerializeRow`/`AppendSerializedRow` round-trip, canonical hashing (`-0.0 == +0.0`, `NaN == NaN`, `INTERVAL '1 mon' == '30 days'`, `JSONB '1' == '1.0'`), `MemoryTracker` exact reserve/release zero-leak check.
   - `LinearProbingHashTable`: high load factor, collisions, 2x rehash, 100K insert/find/dedup accuracy.
   - `MemoryManager`: concurrent multi-thread reserve/release atomic peak tracking and `max_query_memory_bytes` threshold detection.
   - `SequentialSpillFile::NewRangeReader`: multi-run single-fd append and independent concurrent range reads.
2. **Integration Tests (`tests/integration/p3_1a_r3_sort_distinct_spill_test.cpp`)**:
   - `SET [LOCAL] work_mem` / `SHOW work_mem` / `RESET work_mem` (transactional `BEGIN`/`SAVEPOINT`/`ROLLBACK`, PG unit parsing, invalid values -> `22023`).
   - External `Sort` correctness under `SET work_mem = '64kB'` vs `SET work_mem = '64MB'`: 100% identical row-for-row output (including `ASC`/`DESC`, `NULLS FIRST`/`LAST`, multi-key stability, wide `TEXT`/`BYTEA`/`JSONB`, `INTERVAL`, `TIMESTAMPTZ`, and multi-pass compaction with > 32 runs!), plus `EXPLAIN ANALYZE` verifying `spill=` appears under `64kB` and zero `.spill` files remain in `<data_dir>/tmp` after query completion AND after early `LIMIT 10` termination!
   - Partitioned `Distinct` correctness under `SET work_mem = '64kB'` vs `64MB`: 100% identical deduplicated sets (including NULLs, `-0.0`/`+0.0`/`NaN`, `INTERVAL '1 mon'` vs `'30 days'`, `JSONB '1'` vs `'1.0'`, wide strings triggering recursive partitioning), plus `EXPLAIN ANALYZE` spill telemetry & zero leaked `.spill` files.
   - Cancellation (`statement_timeout`) during spilled `Sort`/`Distinct` leaves zero leaked `.spill` files and `MemoryManager::CurrentBytes() == 0`!
3. **E2E Tests (`tests/e2e/test_p3_1a_work_mem_spill.py`)**:
   - Live TCP `psycopg3` test setting `work_mem = '64kB'`, running spilled `ORDER BY` and `SELECT DISTINCT`, verifying exact sorted/deduped results, `SHOW work_mem`, and `EXPLAIN ANALYZE` reporting `memory=` and `spill=`.

---

## 5. Builder Design Review Resolutions (Incorporated Before Implementation)

All verified findings from the independent `pro` Builder Design Reviewer (`c8edfecd-84e3-4715-aa49-90d69b125df8`) are adopted directly into the implementation:

1. **`RowBuffer` SSO UAF Prevention**: Back `Sort` merge-cursor `RowBuffer` varlen storage with `std::vector<char>` (never `std::string` SSO), pre-sized once before copying/patching `const char*` pointers; make `RowBuffer` non-copyable/non-movable and store fixed slot indices in the min-heap.
2. **Unaligned & Aliasing Safety**: Read/write every multi-byte slot inside `RowLayout` via `std::memcpy`, zero-fill inline `CompactStringSlot` tail bytes `[4 + len .. 15]`, and read all `DataChunk`/`Vector` inputs exclusively through `Vector::IsNull(r)` and logical `Vector::Get*(r)` getters (safe for `CONSTANT` and `DICTIONARY` vectors).
3. **PG Hash / Equality / Prefix Invariants**:
   - Restrict `CompactStringSlot` length/4-byte prefix fast-paths to `TEXT`/`BYTEA` only (compare prefixes with `std::memcmp`, NEVER little-endian `uint32_t`). Never short-circuit `JSONB` on length or prefix.
   - Use `ComparePgInterval(a, b) == 0` for `INTERVAL`, `(isnan(a) && isnan(b)) || a == b` for `FLOAT8`, normalized `0x00`/`0x01` for `BOOLEAN`, and full SplitMix64 avalanche finalization on 64-bit hashes after mixing `seed`.
4. **External `Sort` Multi-Pass Compaction & Early Cleanup**:
   - When `runs_.size() > kMaxMergeFanIn` (`32`), compact **all** runs in contiguous groups `[i, min(i + 32, runs_.size()))` into `replacement_file` (with monotonic `new_run_id`), close all readers on the old `spill_file_`, and only then swap `spill_file_ = std::move(replacement_file)`.
   - Check `tracker_.ShouldSpill()` per row (not only per 1024-row chunk) so wide-row chunks spill promptly.
   - Implement `SortSource::Close()` and `DistinctSource::Close()` (plus `~SortState` / `~DistinctState` teardown) to immediately close readers, unlink `.spill` files, release `MemoryTracker` bytes, and flush telemetry on early `LIMIT`, error, or cancellation.
   - `SequentialSpillFile::NewRangeReader(start, end)` calls `Flush()` first, returns a clean exhausted `!Valid()` `Reader` for `start == end`, and rejects invalid ranges with `INTERNAL_ERROR`.
5. **`Distinct` Recursive Skew Guard & Tracker Integration**:
   - Wire `DistinctSource`'s `active_tuples_` and `active_ht_` to `MemoryTracker`, and only trigger recursive splits when `active_tuples_.RowCount() > 1 && part.depth < kMaxPartitionDepth`.
6. **Memory Accounting, Telemetry, `ExecContext` & Legacy Test Updates**:
   - Declare `MemoryTracker tracker_` *before* `TupleDataCollection`/`LinearProbingHashTable` inside `SortState`/`DistinctState`; reserve exact matching byte counts and check `ShouldSpill(next_rehash_bytes)` before 2x hash-table growth.
   - Report only unreported telemetry deltas (idempotent across `Finalize()`, `GetData()` exhaustion, and `Close()`), and omit `(memory=...)` on `(never executed)` subplans.
   - Thread `memory_manager`, `work_mem_bytes`, and `spill_dir` through `Database`, `session_detail::BuildEffectiveExecContext`, `PipelineBuilder::MakeEffectiveExecContext`, AND `expr_detail::EvalSubquery` (alongside `txn_start_pg_usecs`/`stmt_start_pg_usecs`).
   - Initialize `reset_gucs_.work_mem_bytes = db_->config().work_mem_bytes` in `Session::Session`.
   - Update legacy unrecognized-GUC assertions in `tests/sqllogictest/suites/session_timeouts_activity.test`, `tests/integration/session_timeouts_activity_test.cpp`, and env cleanup in `tests/unit/logging_cli_test.cpp`.

