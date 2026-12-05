# Phase 5.1b Design: MVCC `MultiGet`, Batched Index Lookup (`BKA-INLJ`), Two-Stage Scan Late Materialization & PK-Prefix RF Range Narrowing

**Date**: 2026-12-05
**Status**: Hardened by Independent `pro` Design Builder Check (10/10 Findings Resolved) — Ready for User Approval
**Parent Roadmap**: [Executor v2 Roadmap & Refactoring](2026-12-05-executor-v2-roadmap-and-refactoring.md) (Phase 5.1b — Milestone 2/10)
**Resolves**: Bottleneck `E4` (Row-at-a-time storage boundary, per-row `DBIter` allocation, eager wide-column decoding before filtering, and unnarrowed PK-prefix RF sequential scans)
**Depends On**: Phases 1–4 (All Complete); independent of Phase 5.1a

---

## 1. Goals, Non-Goals & Guardrails

### Goals
Phase 5.1b eliminates the primary storage-execution boundary bottlenecks across four coordinated pillars (user selected **Approach A + 1**):

1. **MVCC/RYOW/SSI-Safe `Transaction::MultiGet` + `cf_data` MVCC Prefix Bloom Filter**:
   - Define `KeyCodec::kMvccTimestampBytes = 8` and register a read-compatible `MvccLogicalKeyPrefixTransform` (stripping the trailing 8-byte `~commit_ts` suffix) with a 10-bits/key BlockBasedTable Prefix Bloom Filter (`whole_key_filtering = false`) on `cf_data` in `RocksEngine::Open()`.
   - Provide `RocksEngine::NewPointDataIterator()` (`total_order_seek = false`, `prefix_same_as_start = true`) for MVCC point lookups (dropping incompatible `iterate_upper_bound` on `Get()`, `GetIncludingStatement()`, `GetLatestCommittedRow()`, and `MultiGet()`), while keeping `RocksEngine::NewDataIterator()` unconditionally `total_order_seek = true; prefix_same_as_start = false;` so all range scans, backward `SeekToLast()` scans, catalog overlays, and legacy SSTs stay 100% safe and backward-compatible.
   - Implement `Transaction::MultiGet(std::span<const std::string_view> logical_keys)`: records SSI point locks (`SERIALIZABLE`), resolves RYOW local writes from `write_buffer_` (in-memory & spilled `SortedSpillStore`), deduplicates and sorts remaining RocksDB keys in ascending byte order, and executes all lookups over **one** shared `NewPointDataIterator()` (1 `SuperVersion` acquisition + RocksDB `BlockBasedTableIterator::Seek` same-block fast path + Prefix Bloom SST skipping).

2. **Batched Base-Table Lookup in `PhysicalIndexScan` & `PhysicalMultiIndexScan`**:
   - Upgrade `PhysicalIndexScan::GetDataPointLookup()` (PK `IN (...)` / unique index point lists), `PhysicalIndexScan::GetDataRangeScan()` (non-covering secondary index range scans), and `PhysicalMultiIndexScan::GetData()` (`BITMAP_OR` / `BITMAP_AND` merged PK fetches) to batch base-table (and unique index) lookups via `Transaction::MultiGet()`, preserving exact index scan order (`ASC` / `DESC`) for sort elimination (`ORDER BY`, `StreamAgg`, `MergeJoin`, `SortedDistinct`).

3. **Chunk-Level Batched Key Access (`BKA`) in `IndexNestedLoopProbeOp`**:
   - For single-range full-key point-lookup `INLJ` probes (PK without hidden rowid or unique secondary index without range bounds), evaluate probe keys across the entire outer `DataChunk` (`<= 1024` rows), deduplicate non-NULL probe keys, fetch all matching inner rows via `PhysicalIndexScan::BatchPointLookup()` -> `Transaction::MultiGet()` (1 call for PK or covering unique index; 2 batched calls for non-covering unique index: index entries -> PKs -> base rows), evaluate `inner_residual_filter_` vectorized once across the fetched inner batch, and emit joined output rows in exact outer-chunk order for `INNER`, `LEFT`, `SEMI`, and `ANTI` (preserving `output_outer_first`, `residual_condition`, `HAVE_MORE_OUTPUT` re-entry, cancellation, and exact `EXPLAIN ANALYZE` `loops` & `actual_rows` semantics).
   - Non-unique, prefix, range, or multi-range `INLJ` probes stay on the existing per-outer-row `PhysicalIndexScan` path (which automatically gains batched non-covering base-table fetches via Pillar 2).

4. **Two-Stage Scan Late Materialization & PK-Prefix Min/Max RF Range Narrowing in `PhysicalSeqScan`**:
   - **PK-Prefix RF Range Narrowing**: When an active Runtime Filter has `min_max_valid == true` and targets the leading Primary Key column (`rf.table_col_idx == table_->pk_col_indices[0]`), tighten the `PhysicalSeqScan` RocksDB `[start_key, end_key)` bounds to `[max(table_prefix, Encode(min_val)), min(table_end, PrefixUpperBound(Encode(max_val))))`, short-circuiting with 0 seeks in BOTH sequential `GetData()` and parallel `CreateGlobalState()` if intersecting bounds invert, and clipping parallel Mode A SST `split_keys` strictly within `(narrowed_start, narrowed_end)`.
   - **Two-Stage Late Materialization (RF + Fused Pure `PhysicalFilter`)**:
     - When `PipelineBuilder` lowers `PhysicalFilter(PhysicalSeqScan)` where the predicate is pure (no subqueries, no `VOLATILE` functions) and leaves at least one projected column unreferenced (`late_cols` non-empty), attach `(predicate, filter_plan_node)` directly to `PhysicalSeqScan` without changing the `PhysicalPlanNode` tree or `EXPLAIN` output.
     - In both sequential `PhysicalSeqScan::GetData()` and parallel `SeqScanWorkerSource::GetData()` (Mode A and Mode B), build the `(early_targets, late_targets)` plan **after** Runtime Filter resolution:
       - **Two-stage path** (`(!active_rfs_.empty() || pushed_filter_ != nullptr) && !late_targets_.empty()`):
         - **Stage 1**: Buffer the batch's raw live row payloads (`<= 1024` rows), decode **only** `early_targets` (supporting empty `early_targets` for 0-column predicates like `WHERE 1 = 0` or `$1 > 0` by validating the row header), run `active_rfs_` and unconditionally slice `early_targets` + track `surviving_raw_idx`, then evaluate `pushed_filter_` (if present) and compose `final_raw_idx`.
         - **Stage 2**: Decode `late_targets` (`TEXT`/`BYTEA`/`JSONB`/`ARRAY`/`STRUCT` and non-filter payload columns) **strictly for surviving rows only**.
       - **Single-stage fallback** (e.g. if `active_rfs_` + `pushed_filter_` together cover 100% of projected columns so `late_targets_.empty()` at runtime): decode all projected columns via `DecodeLiveRowToChunk`, run `active_rfs_`, and **always evaluate `pushed_filter_` when non-null** so the `WHERE` predicate is never dropped.
     - Preserve exact, disjoint `EXPLAIN ANALYZE` attribution (`actual_rows`, `elapsed_ms`, `rf_filtered_rows`, `workers_used`) on BOTH `SeqScan` and `Filter` plan nodes with zero double-counting.

### Non-Goals & Anti-Goals
- **Non-Goal**: Do NOT migrate `cf_data` on-disk MVCC keys to RocksDB User-Defined Timestamps (UDT) — existing databases on disk must open and read transparently with zero migration.
- **Non-Goal**: Do NOT rewrite `ExpressionExecutor` into stateful `ExpressionState` (Phase 5.2a) or replace `PhysicalSeqScan` parallel `dynamic_cast` interfaces (Phase 5.4a).
- **Non-Goal**: Do NOT alter `EXPLAIN` / `EXPLAIN ANALYZE` plan tree structure or break any existing `EXPLAIN` plan-shape assertions.
- **Anti-Goal**: Never allow `MvccLogicalKeyPrefixTransform` (`prefix_extractor`) to corrupt full-table/range/backward `TxnIterator` scans, `Catalog` overlay scans, or `TxnManager` commit scans. Never leave `iterate_upper_bound` on prefix-mode iterators. Never drop MVCC RYOW visibility, tombstone shadowing, `SERIALIZABLE` SSI conflict detection, or `ORDER BY` sort-elimination order.

### Guardrails
- Zero compiler warnings under `-Wall -Wextra -Wpedantic`.
- Immutable `PhysicalPlanNode` invariant preserved (safe for `PlanCache` / PSP reuse).
- Zero leaked bytes in `MemoryManager` and zero leaked `TxnIterator`s on early `LIMIT`, early `ClosePortal`, cancellation (`57014`), or runtime error (`22012`).

---

## 2. Approaches Considered

### 2.1 `Transaction::MultiGet` Strategy
- **Approach A (Selected by User): Sorted Batched Single-Iterator MVCC Seek + `cf_data` `MvccLogicalKeyPrefixTransform` Prefix Bloom Filter**
  - Uses a single `rocksdb::Iterator` per batch over sorted, deduplicated logical keys AND adds a 10-bits/key prefix Bloom filter keyed on the MVCC logical key (`key[0 .. size - 8)`).
  - Separates `RocksEngine::NewDataIterator()` (`total_order_seek = true; prefix_same_as_start = false;` enforced unconditionally) from `RocksEngine::NewPointDataIterator()` (`total_order_seek = false; prefix_same_as_start = true;`) so range scans can never accidentally engage prefix-restricted iteration.
  - **Trade-off**: Slightly more storage-layer setup (`SliceTransform` + `BlockBasedTableOptions` on `cf_data`), in exchange for amortized iterator setup, same-block seek locality, AND O(1) SST Bloom-filter skipping on point lookups and BKA probes — with 100% backward compatibility on pre-existing filterless SSTs.
- **Approach B (Not selected)**: Sorted single-iterator `MultiGet` without `cf_data` prefix Bloom filter.
- **Approach C (Rejected)**: RocksDB native exact-key `DB::MultiGet` via User-Defined Timestamps (breaking on-disk format migration).

### 2.2 `PhysicalSeqScan` Two-Stage Late Materialization Scope
- **Approach 1 (Selected by User): RF + Fused Pure `PhysicalFilter` Two-Stage Late Materialization (EXPLAIN-Preserving)**
  - Fuses pure, non-subquery, non-volatile `PhysicalFilter` directly above `PhysicalSeqScan` inside `PipelineBuilder` (when `late_cols` is non-empty), keeping `PhysicalFilterNode` intact in the plan tree and reporting exact, disjoint scan and filter telemetry separately.
- **Approach 2 (Not selected)**: Late materialization only for `active_rfs_`.

---

## 3. Pillar 1: `cf_data` MVCC Prefix Bloom Filter & `Transaction::MultiGet`

### 3.1 `MvccLogicalKeyPrefixTransform` & Iterator Contracts (`src/storage/key_codec.hpp`, `src/storage/rocks_engine.{hpp,cpp}`, `src/txn/txn.cpp`)
1. **`KeyCodec::kMvccTimestampBytes`**:
   - Define `static constexpr size_t kMvccTimestampBytes = 8;` on `KeyCodec` (`src/storage/key_codec.hpp`).
2. **Prefix Transform (`src/storage/rocks_engine.cpp`)**:
   - Define `MvccLogicalKeyPrefixTransform final : public rocksdb::SliceTransform` implementing the exact RocksDB `11.8.1` `SliceTransform` virtual interface (`rocksdb/slice_transform.h`):
     - `const char* Name() const override`: `"rocksql.MvccLogicalKeyPrefix.v1"`
     - `bool InDomain(const rocksdb::Slice& src) const override`: returns `src.size() > KeyCodec::kMvccTimestampBytes` (strictly `> 8`, guaranteeing a non-empty logical key prefix).
     - `rocksdb::Slice Transform(const rocksdb::Slice& src) const override`: returns `rocksdb::Slice(src.data(), src.size() - KeyCodec::kMvccTimestampBytes)`.
     - `bool SameResultWhenAppended(const rocksdb::Slice& /*prefix*/) const override`: returns `false`.
     - *(Note: `rocksdb::SliceTransform` in RocksDB `11.8.1` does NOT have an `InRange` virtual method.)*
3. **`cf_data` Options in `RocksEngine::Open()`**:
   - Attach `cf_data_options.prefix_extractor = CreateMvccLogicalKeyPrefixTransform()`.
   - Configure `rocksdb::BlockBasedTableOptions table_opts`:
     - `table_opts.filter_policy.reset(rocksdb::NewBloomFilterPolicy(10, false));`
     - `table_opts.whole_key_filtering = false;` (MVCC keys carry unique `~commit_ts` suffixes, so prefix blooms on `logical_key` handle all point filtering while skipping whole-key bloom overhead; filterless legacy SSTs remain 100% readable via RocksDB fallback).
     - `cf_data_options.table_factory.reset(rocksdb::NewBlockBasedTableFactory(table_opts));`
   - Leave `default` and `cf_meta` unchanged.
4. **Strict Iterator Separation (`RocksEngine::NewDataIterator` vs `NewPointDataIterator`)**:
   - `RocksEngine::NewDataIterator(const rocksdb::ReadOptions& opts = {}) const`:
     - Copies `opts` and **unconditionally forces `effective_opts.total_order_seek = true; effective_opts.prefix_same_as_start = false;`**.
     - Guarantees every existing range scan (`TxnIterator` forward & backward, `CatalogTxnOverlay`, `TxnManager::ValidateTxnMvccWrites` / `Vacuum`) works identically regardless of `prefix_extractor`.
   - `RocksEngine::NewPointDataIterator(const rocksdb::ReadOptions& opts = {}) const`:
     - Copies `opts` and sets `effective_opts.total_order_seek = false; effective_opts.prefix_same_as_start = true; effective_opts.iterate_upper_bound = nullptr;`.
     - **Critical RocksDB Invariant**: When `total_order_seek = false` and `auto_prefix_mode = false`, setting an `iterate_upper_bound` whose prefix differs from the seek key is undefined behavior in RocksDB (`rocksdb/options.h`). Therefore `NewPointDataIterator` never uses `iterate_upper_bound`, relying on `prefix_same_as_start = true` (which bounds iteration to the target `logical_key` prefix) + explicit `decoded_lk == logical_key` verification.
   - Update `Transaction::Get()`, `Transaction::GetIncludingStatement()`, and `Transaction::GetLatestCommittedRow()` in `src/txn/txn.cpp` to drop `upper_bound` / `read_opts.iterate_upper_bound` and call `engine_->NewPointDataIterator()` so single point lookups also benefit from the Prefix Bloom Filter safely.

### 3.2 `Transaction::MultiGet` (`src/txn/txn.{hpp,cpp}`)
- Signature on `Transaction`:
  ```cpp
  // Batched point-read of `logical_keys` from `(RocksDB @ read_ts_) MERGE
  // write_buffer_`. Returns a vector aligned 1-to-1 with `logical_keys`
  // (`out[i]` is `std::nullopt` when `logical_keys[i]` is absent or shadowed
  // by a tombstone). Preserves identical MVCC, RYOW, and `SERIALIZABLE` SSI
  // semantics to calling `Get(logical_keys[i])` for every element.
  [[nodiscard]] Result<std::vector<std::optional<std::string>>> MultiGet(
      std::span<const std::string_view> logical_keys) const;
  ```
- Execution algorithm:
  1. Validate `engine_ != nullptr`. If `logical_keys.empty()`, return an empty vector immediately.
  2. Prepare `std::vector<std::optional<std::string>> results(logical_keys.size())`.
  3. **SSI & RYOW pass** (for `i = 0 .. logical_keys.size() - 1`):
     - If `isolation_level_ == IsolationLevel::SERIALIZABLE && !safe_snapshot_exempt_ && ssi_manager_`:
       call `ssi_manager_->OnReadPoint(txn_id_, logical_keys[i])` (returns `40001` on conflict, identical to `Get()`).
     - Check `write_buffer_.FindCommitted(logical_keys[i])`:
       - On error, propagate immediately.
       - If found and `is_delete`: `results[i] = std::nullopt` (resolved).
       - If found and live: `results[i] = std::move(value)` (resolved).
       - If not found in `write_buffer_`: append `PendingLookup{logical_keys[i], i}` to `pending`.
  4. If `pending.empty()`, return `results` (zero RocksDB calls).
  5. **Sort & Deduplicate RocksDB lookups**:
     - Sort `pending` by `(key, orig_idx)` ascending.
     - Open **ONE** `auto db_iter = engine_->NewPointDataIterator();` — return `SqlState::INTERNAL_ERROR` if `!db_iter`.
     - Reusable `std::string seek_key;` buffer.
     - Iterate over unique `logical_key` groups `[g_start .. g_end)` in `pending`:
       - Encode `seek_key = KeyCodec::EncodeMvccKey(lk, read_ts_)`.
       - `db_iter->Seek(seek_key);`
       - Check `!db_iter->status().ok()` -> return `SqlState::INTERNAL_ERROR`.
       - Resolve `std::optional<std::string> resolved_val`:
         - If `db_iter->Valid()`:
           - Decode `(decoded_lk, commit_ts)` via `KeyCodec::DecodeMvccKey`; if `DecodeMvccKey` returns `false`, return `SqlState::INTERNAL_ERROR` (matching `Transaction::Get()`).
           - If `decoded_lk == lk && commit_ts <= read_ts_` and `!RowCodec::IsTombstone(val_view)`, capture `std::string(val_view)`.
       - Assign `resolved_val` to `results[pending[p].orig_idx]` for all `p in [g_start, g_end)` (move on the last slot to avoid an extra copy when unique).
  6. Return `results`.

---

## 4. Pillar 2: Batched Lookup in `PhysicalIndexScan` & `PhysicalMultiIndexScan`

### 4.1 `PhysicalIndexScan::GetDataPointLookup` (`src/execution/operators/index_scan.cpp`)
- Replace per-row `txn_->Get()` with batched `txn_->MultiGet()` processing up to `batch_cap - row_count` keys per loop iteration (checking cooperative cancellation between iterations):
  1. **PK point lookup (`!spec_.index.has_value()`)**:
     - Call `txn_->MultiGet(key_batch)` once for the slice; iterate results in exact `key_batch` order (preserving `ASC` or `BACKWARD` `DESC` order) and call `DecodeLiveRowToChunk(...)` for each live hit.
  2. **Unique secondary index point lookup (`spec_.index.has_value()`)**:
     - Call `txn_->MultiGet(key_batch)` to fetch index entries in one batch.
     - If `spec_.is_covering`: decode directly into `chunk` (or count hits when `projected_col_indices_.empty()`).
     - If non-covering: decode `pk_vals` for all hit index entries in exact order, build `pk_keys`, issue **ONE** `txn_->MultiGet(pk_views)` call for the base table rows, enforce the missing-row `SqlState::INTERNAL_ERROR` check, and decode into `chunk` in exact index order.

### 4.2 `PhysicalIndexScan::GetDataRangeScan` (`src/execution/operators/index_scan.cpp`)
- PK range scans and covering secondary index range scans stream directly from `iter_` unchanged.
- For **non-covering secondary index range scans** (`spec_.index.has_value() && !spec_.is_covering`):
  1. Advance `iter_` up to `batch_cap` entries (crossing coalesced `scan_ranges_` cleanly via `AdvanceToNextValidRange()`), decoding each index entry's `pk_vals` and appending `KeyCodec::EncodeTableLogicalKey(table_->table_id, pk_vals)` into a reusable `batch_pk_keys_` vector.
  2. Issue **ONE** `txn_->MultiGet(pk_views)` call for all collected PKs.
  3. Enforce the missing-row `SqlState::INTERNAL_ERROR` check on every entry and decode into `chunk` in exact index order (100% preserving `ASC`/`DESC` sort elimination).

### 4.3 `PhysicalMultiIndexScan::GetData` (`src/execution/operators/multi_index_scan.cpp`)
- When `!zero_col_fast`: slice `[pk_cursor_, min(pk_cursor_ + kStandardVectorSize, merged_pk_keys_.size()))` into `pk_views`, call `txn_->MultiGet(pk_views)` once, enforce the missing-row `INTERNAL_ERROR` check, and decode all rows into `chunk` in monotonic ascending PK order.

---

## 5. Pillar 3: Chunk-Level Batched Key Access (`BKA`) in `IndexNestedLoopProbeOp`

### 5.1 `PhysicalIndexScan::BatchPointLookup` (`src/execution/operators/scan_operators.hpp` & `index_scan.cpp`)
- Expose two cohesive methods on `PhysicalIndexScan` so all index encoding, covering-slot decoding, and integrity checks stay in one place:
  ```cpp
  static constexpr uint32_t kNoMatch = UINT32_MAX;

  // Returns true iff `spec_` is a single-range full-key point lookup (PK
  // without hidden rowid or unique secondary index without range bounds) and
  // carries no Runtime Filter probes (`rf_probes_.empty()`), making it
  // eligible for chunk-level BKA `Transaction::MultiGet` probing.
  [[nodiscard]] bool IsSinglePointLookupSpec() const noexcept;

  // Executes a chunk-level BKA batched point lookup for `eq_key_vecs`
  // (`outer_count` rows). Populates:
  //   - `out_inner_chunk`: deduplicated surviving inner rows (`<= outer_count`)
  //   - `out_outer_to_inner_row`: size `outer_count` mapping each outer row
  //     `r` to its matched row index in `out_inner_chunk`, or `kNoMatch`.
  //   - `out_total_hits`: optional total matched outer-row count (before
  //     deduplication) for exact `EXPLAIN ANALYZE` `actual_rows` parity.
  [[nodiscard]] Status BatchPointLookup(
      std::span<const Vector> eq_key_vecs, size_t outer_count,
      DataChunk* out_inner_chunk,
      std::vector<uint32_t>* out_outer_to_inner_row,
      uint64_t* out_total_hits = nullptr);
  ```
- **Preconditions enforced inside `IsSinglePointLookupSpec()`**:
  - `table_ != nullptr && rf_probes_.empty()`
  - `spec_.ranges.size() == 1`
  - `const IndexScanRange& rng = spec_.ranges[0];`
  - `rng.is_point_lookup && !rng.range_low.has_value() && !rng.range_high.has_value() && !rng.eq_prefix_exprs.empty()`
  - If `!spec_.index.has_value()`: `!table_->has_hidden_rowid && rng.eq_prefix_exprs.size() == table_->pk_col_indices.size()`
  - Else: `spec_.index->is_unique && rng.eq_prefix_exprs.size() == spec_.index->key_columns.size()`
- **Validation & Execution inside `BatchPointLookup()`**:
  1. Enforce all `GetData()` preconditions: non-null `table_`, `txn_`, `out_inner_chunk`, `out_outer_to_inner_row`; `Catalog::CheckTableSnapshotCompatible(*table_, *txn_)`; `projected_col_indices_` bounds; `out_inner_chunk->column_count() == output_types_.size()`; `spec_.is_covering` -> `spec_.index.has_value() && covering_slots_valid_`; `eq_key_vecs.size() == spec_.ranges[0].eq_prefix_exprs.size()`; `outer_count <= out_inner_chunk->capacity()`.
  2. Call `out_inner_chunk->Reset()`, assign `out_outer_to_inner_row->assign(outer_count, kNoMatch)`, and zero `*out_total_hits` if non-null.
  3. Encode logical keys for all non-NULL outer rows `r in [0 .. outer_count)`, deduplicating identical keys via a lightweight hash map (`std::unordered_map<std::string, uint32_t>`) into `unique_keys` + `outer_to_unique[r]`.
  4. Issue **ONE** `txn_->MultiGet(unique_key_views)` call (and for non-covering unique secondary indexes, decode PKs of hits, issue **ONE** second `txn_->MultiGet(hit_pk_views)` call, and return `SqlState::INTERNAL_ERROR` if any indexed PK row is missing).
  5. Decode each unique hit into `out_inner_chunk` (handling PK rows, zero-col covering existence probes, covering unique index rows, and non-covering unique index base rows), build `unique_to_inner_row[u]`, populate `(*out_outer_to_inner_row)[r]`, and count `*out_total_hits` across all outer rows `r` whose `(*out_outer_to_inner_row)[r] != kNoMatch`.

### 5.2 `IndexNestedLoopProbeOp` BKA Path (`src/execution/operators/join_operators.hpp`, `index_nested_loop_join.cpp`, `pipeline.{hpp,cpp}`)
- Extend `PipelineTelemetryTable::IncrementLoops(const PhysicalPlanNode* node, uint64_t delta = 1)` so BKA records `loops += input.size()` under a single lock.
- Inside `IndexNestedLoopProbeOp::Execute(const DataChunk& input, DataChunk* output)`:
  - When `inner_scan_.IsSinglePointLookupSpec()` is true:
    - On `!has_active_input_`:
      1. Evaluate `chunk_range_vecs_` via `EvaluateChunkRanges(input)`.
      2. Check cooperative cancellation via `exec_ctx_->CheckCancelled()`.
      3. Run `inner_scan_.BatchPointLookup(chunk_range_vecs_[0].eq_vecs, input.size(), &inner_chunk_, &bka_outer_to_inner_, &total_hits)` (timed once onto `inner_plan_node_` with `actual_rows += total_hits` and `IncrementLoops(inner_plan_node_, input.size())` — preserving exact `EXPLAIN ANALYZE` `actual rows` and `loops` parity even under duplicate outer keys!).
      4. Evaluate `inner_residual_filter_` vectorized once across `inner_chunk_` (`EvaluateInnerFilter()`).
      5. Set `has_active_input_ = true; outer_cursor_ = 0;`.
    - Loop `const size_t out_cap = std::min(output->capacity(), kStandardVectorSize);` while `outer_cursor_ < input.size() && out_count < out_cap`:
      - Check `matched`: `ir != kNoMatch && inner_filter_passed_[ir] != 0 && (residual_condition_ == nullptr || EvaluateJoinResidual(input, outer_cursor_, ir))`.
      - Emit according to `join_type_` (`INNER`, `LEFT`, `SEMI`, `ANTI`), respecting `output_outer_first_`.
      - Advance `++outer_cursor_`.
    - Set `output->SetCardinality(out_count)`.
    - If `outer_cursor_ < input.size()`, return `OperatorResult::HAVE_MORE_OUTPUT` (preserving `has_active_input_ = true` for safe re-entry even when `output->capacity() < input.size()`).
    - Otherwise set `has_active_input_ = false;` and return `OperatorResult::NEED_MORE_INPUT`.
  - Non-point / range / multi-range INLJ probes run the existing per-outer-row `PhysicalIndexScan` loop unchanged.
- `AdaptiveInljProbeOp` automatically inherits BKA via its embedded `IndexNestedLoopProbeOp`.

---

## 6. Pillar 4: Two-Stage Scan Late Materialization & PK-Prefix RF Range Narrowing (`PhysicalSeqScan`)

### 6.1 PK-Prefix Min/Max RF Range Narrowing (`src/execution/operators/scan_operators.hpp` & `seq_scan.cpp`)
- Add `uint32_t table_col_idx = 0;` to `PhysicalSeqScan::ActiveRuntimeFilter` and propagate `spec.table_col_idx` in both `ResolveRuntimeFilters()` and `CreateGlobalState()`.
- Verified Type-Order Equivalence: All 12 types where `RuntimeFilterState::SupportsMinMax(type)` returns `true` (`BOOLEAN`, `INT4`, `INT8`, `FLOAT8` non-NaN with `-0.0` canonicalized, `TEXT`, `NUMERIC` same-scale, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `INTERVAL`, `UUID`, `BYTEA`) have `KeyCodec::EncodeValueAsc` byte order strictly matching `CompareNonNullPgValues` (and `PrefixUpperBound` handles carry safely with `kNonNullMarker = 0x00`).
- Helper `ComputeNarrowedTableRange(const TableCatalogEntry& table, std::span<const ActiveRuntimeFilter> active_rfs, std::string* out_start, std::string* out_end, bool* out_empty)`:
  1. Initialize `*out_start = KeyCodec::EncodeTablePrefix(table.table_id)`, `*out_end = KeyCodec::PrefixUpperBound(*out_start)`, `*out_empty = false`.
  2. If `table.has_hidden_rowid || table.pk_col_indices.empty() || active_rfs.empty()`: return immediately.
  3. Intersect `min_val` / `max_val` across every active RF targeting `table.pk_col_indices[0]` with `rf.state->min_max_valid == true`.
  4. If `tight_min.has_value() && tight_max.has_value() && CompareNonNullPgValues(*tight_min, *tight_max) > 0`: set `*out_empty = true; return;`.
  5. Otherwise encode:
     - `lo = table_prefix + EncodeValueAsc(*tight_min)` -> tighten `*out_start = max(*out_start, lo)`.
     - `hi = PrefixUpperBound(table_prefix + EncodeValueAsc(*tight_max))` -> tighten `*out_end = min(*out_end, hi)` (includes all composite PK suffixes sharing `pk0 == *tight_max`).
- **Sequential path (`PhysicalSeqScan::GetData`)**:
  - If `empty == true`: set `rf_short_circuited_ = true` and return `FINISHED` with 0 seeks.
  - Otherwise open `iter_ = txn_->ScanRange(narrowed_start, narrowed_end)`.
- **Parallel path (`PhysicalSeqScan::CreateGlobalState`)**:
  - If `empty == true`: immediately set `global->short_circuited = true; return global;` (0 SSI locks, 0 split-key queries, 0 worker scans).
  - Otherwise call `txn_->RecordSsiReadRange(narrowed_start, narrowed_end)`.
  - In Mode A: filter `CollectTableSplitKeys(...)` to retain ONLY keys strictly inside `(narrowed_start, narrowed_end)`, then construct `[narrowed_start, sk0), ..., [sk_last, narrowed_end)` (falling back cleanly to Mode B over `[narrowed_start, narrowed_end)` if fewer than `num_workers` ranges remain).
  - In Mode B: open `global->shared_iter = txn_->ScanRangeNoSsi(narrowed_start, narrowed_end)`.

### 6.2 Two-Stage Late Materialization (RF + Fused Pure `PhysicalFilter`)
1. **Column-Subset Decoding Helper (`src/execution/tuple_utils.{hpp,cpp}`)**:
   ```cpp
   struct ProjectedColumnTarget {
     uint32_t table_col_idx = 0;
     uint32_t out_col_idx = 0;
   };

   // Decodes only the columns listed in `targets` from `raw_val` into `dst` at
   // row `dst_row`. Validates the `RowCodec` header even when `targets.empty()`
   // (supporting zero-column pure filters such as `WHERE 1 = 0` or `$1 > 0`).
   [[nodiscard]] Status DecodeLiveRowColumnsToChunk(
       std::string_view raw_val,
       std::span<const LogicalType> full_schema,
       std::span<const ProjectedColumnTarget> targets,
       DataChunk* dst, size_t dst_row);
   ```
   - Extracts the shared cell-decoding switch into a single internal helper reused by both `DecodeLiveRowToChunk` and `DecodeLiveRowColumnsToChunk` (zero code duplication).

2. **EXPLAIN-Preserving Pure `PhysicalFilter` Fusion (`src/execution/pipeline_builder.cpp`)**:
   - Helper `IsFilterSafeForSeqScanFusion(const BoundExpr& pred, size_t projected_col_count)`:
     - Walks `pred` via `VisitBoundExpr`: rejects any `SUBQUERY` or `VOLATILE` scalar function; collects distinct `BoundColumnRefExpr::col_idx` (validating `< projected_col_count`); returns `true` iff safe AND `referenced_cols.size() < projected_col_count` (strictly leaves `>= 1` deferred late column).
   - In `case PhysicalPlanKind::FILTER:`:
     - If `filter.children[0]->kind == PhysicalPlanKind::SEQ_SCAN` AND `IsFilterSafeForSeqScanFusion(*filter.predicate, scan.projected_col_indices.size())`:
       - Construct `PhysicalSeqScan` with `pushed_filter = filter.predicate->Clone()`, `filter_plan_node = &node`, `preserve_order = scan.preserve_order`.
       - **Clean Disjoint Telemetry Ownership**: Set `*out_source_plan = nullptr;` so `Pipeline` does NOT double-time the combined scan+filter call onto `PhysicalFilterNode`. Instead, `PhysicalSeqScan` (sequential) and `SeqScanWorkerSource` (parallel) measure `scan_ms` (RocksDB iteration + raw copy + Stage 1/2 decode + RF) vs `filter_eval_ms` (`ExpressionExecutor::Select(*pushed_filter_, ...)`) separately into lock-free local counters and flush **both** `(scan_plan_node_, pre_filter_rows, scan_ms)` and `(filter_plan_node_, post_filter_rows, filter_eval_ms)` in a single `telemetry_->AddStatsBatch(...)` call inside `Close()` (unconditionally even on 0-row non-short-circuited empty tables!).
       - Do NOT push a separate `PhysicalFilter` into `out_operators`.
       - `Pipeline::CanParallelizePipeline()` checks `seq_scan->preserve_order()` directly, and `Pipeline::ExecuteParallel()` records `effective_workers` on BOTH `seq_scan->scan_plan_node()` and `seq_scan->pushed_filter_plan_node()` so `EXPLAIN ANALYZE` output is 100% identical to unfused execution!

3. **Late-Materialization Plan Construction & Two-Stage Execution (`src/execution/operators/seq_scan.cpp`)**:
   - Build `(early_targets, late_targets, use_two_stage)` **after** Runtime Filter resolution:
     - In sequential `PhysicalSeqScan::GetData()`: right after `ResolveRuntimeFilters()`.
     - In parallel `PhysicalSeqScan::CreateGlobalState()`: right after populating `global->active_rfs`, storing `early_targets`, `late_targets`, `use_two_stage`, `pushed_filter`, and `filter_plan_node` on `SeqScanGlobalState` (workers clone `pushed_filter` or share immutable `const BoundExpr*` — `ExpressionExecutor::Select` is completely `const` and thread-safe!).
   - **`use_two_stage = (!active_rfs.empty() || pushed_filter != nullptr) && !late_targets.empty()`**:
     - **Path A (`use_two_stage == true`)**:
       1. Pull up to `kStandardVectorSize` live rows into reusable `raw_batch_` (in Mode B, `raw_batch_` already holds the batch — zero extra copies!).
       2. **Stage 1**: For `r = 0 .. row_count - 1`, call `DecodeLiveRowColumnsToChunk(raw_batch_[r], full_schema_types, early_targets, chunk, r)` (validates row header even if `early_targets.empty()`), then `chunk->SetCardinality(row_count)`.
       3. **Runtime Filters (if non-empty)**: Run `active_rfs` -> `cur_sel`, `cur_count`; accumulate `rf_filtered += (row_count - cur_count)` and `scan_rows += cur_count` (post-RF, pre-filter). If `cur_count == 0`, `continue` (0 late columns decoded!).
          - **Unconditional Early-Column Compaction**: If `cur_count < row_count`, slice **only** `early_targets` vectors (`chunk->data(t.out_col_idx).Slice(*cur_sel, cur_count)`), set `chunk->SetCardinality(cur_count)`, and record `surviving_raw_idx[i] = cur_sel->indices[i]`. (If `cur_count == row_count`, `surviving_raw_idx` is identity `0 .. row_count - 1`.)
       4. **Fused Filter (if `pushed_filter != nullptr`)**: Time `ExpressionExecutor::Select(*pushed_filter, *chunk, &filter_sel, exec_ctx)` into `local_filter_ms_`; accumulate `filter_rows += final_count`. If `final_count == 0`, `continue` (0 late columns decoded!).
          - If `final_count < cur_count`: slice **only** `early_targets` vectors by `filter_sel`, set `chunk->SetCardinality(final_count)`, and compose `final_raw_idx[i] = surviving_raw_idx[filter_sel.indices[i]]`.
       5. **Stage 2**: For `i = 0 .. final_count - 1`, call `DecodeLiveRowColumnsToChunk(raw_batch_[final_raw_idx[i]], full_schema_types, late_targets, chunk, i)`. Return `SourceResult::HAVE_MORE_OUTPUT`.
     - **Path B (`use_two_stage == false`, including when `active_rfs` + `pushed_filter` together cover 100% of projected columns)**:
       1. Decode all `projected_col_indices` via `DecodeLiveRowToChunk`.
       2. Run `active_rfs` (if non-empty), slice `chunk`, record `rf_filtered` & `scan_rows`. If `cur_count == 0`, `continue`.
       3. **Always evaluate `pushed_filter` if non-null**: time `ExpressionExecutor::Select(*pushed_filter, *chunk, &filter_sel, exec_ctx)` into `local_filter_ms_`, record `filter_rows += final_count`; if `final_count == 0`, `continue`; if `final_count < cur_count`, `chunk->Slice(filter_sel, final_count)`.
       4. Return `SourceResult::HAVE_MORE_OUTPUT`.
   - `Close()` (both `PhysicalSeqScan::Close()` and `SeqScanWorkerSource::Close()`) releases `raw_batch_` memory (`std::vector<std::string>{}.swap(raw_batch_)`) and idempotently flushes local scan/filter telemetry via `AddStatsBatch()`.

---

## 7. Verification Plan

1. **Unit Tests (`tests/unit/phase5_1b_storage_exec_test.cpp`)**:
   - `RocksEngine` `MvccLogicalKeyPrefixTransform` + `NewPointDataIterator` vs `NewDataIterator` (`total_order_seek = true` forward & backward scans across flushed multi-SST levels + reopen compatibility).
   - `Transaction::MultiGet`: empty batch, duplicate keys, missing keys, MVCC snapshot visibility (`commit_ts <= read_ts`), RYOW Put/Delete tombstone shadowing (in-memory & spilled `write_buffer_`), savepoint rollback visibility, and `SERIALIZABLE` SSI conflict detection (`40001`) parity against `Transaction::Get()`.
   - `DecodeLiveRowColumnsToChunk`: two-stage early/late column subset decoding across all 13 `TypeId`s (including `NULL`s, `TEXT`, `BYTEA`, `JSONB`, `ARRAY`, `STRUCT`) + empty `targets` header validation.
   - `PhysicalSeqScan` PK-prefix Min/Max RF range narrowing (single RF, disjoint multi-RF empty short-circuit in both sequential & parallel `CreateGlobalState`, composite PK upper-bound preservation, parallel Mode A split-key clipping) + two-stage late materialization (RF-only, fused `WHERE`, RF + `WHERE` covering 100% of cols fallback, zero-column filter `WHERE 1 = 0`).
   - `IndexNestedLoopProbeOp` BKA unit tests across `INNER`, `LEFT`, `SEMI`, `ANTI`, duplicate outer keys (verifying `EXPLAIN ANALYZE` `actual_rows` & `loops`), NULL outer keys, `output_outer_first = false`, `inner_residual_filter`, `residual_condition`, small `output->capacity()` `HAVE_MORE_OUTPUT` re-entry, PK + covering unique + non-covering unique indexes.

2. **Integration Tests (`tests/integration/phase5_1b_integration_test.cpp`)**:
   - Batched `PhysicalIndexScan` (PK `IN (...)` multi-point, non-covering secondary range `ASC`/`DESC` with `ORDER BY` sort elimination), `PhysicalMultiIndexScan` (`BITMAP_OR` / `BITMAP_AND`), and `BKA-INLJ` (`INNER`/`LEFT`/`SEMI`/`ANTI` + `AdaptiveInljProbeOp`) verifying exact parity, RYOW visibility, SSI `40001` detection, and zero `MemoryManager` leaks.
   - `PhysicalSeqScan` two-stage late materialization on wide `TEXT`/`JSONB`/`BYTEA` tables (both fused `WHERE` and HashJoin RF, sequential & parallel `max_parallel_workers_per_gather = 4`, streaming portal `ExecutePortal` with early close, and exact `EXPLAIN ANALYZE` row/time/worker/rf_filtered parity).
   - PK-prefix Min/Max RF range narrowing end-to-end across flushed multi-SST tables (sequential + parallel Mode A & Mode B) verifying exact parity with `enable_runtime_filter = off`.

3. **Live Wire E2E (`tests/e2e/test_phase5_1b_storage_exec.py`)**:
   - End-to-end `psycopg` verification of BKA-INLJ, batched secondary/multi-index lookups, wide-table `WHERE` + Join RF late materialization, PK-prefix RF range narrowing, and `EXPLAIN ANALYZE` parity.

4. **Full Regression Gate**:
   - `cmake --build build -j 4` (**0 warnings** under `-Wall -Wextra -Wpedantic`)
   - `ctest --test-dir build -LE e2e -j 4 --output-on-failure` (**100% PASS**)
   - `ctest --test-dir build -L e2e --output-on-failure` (**100% PASS**)
