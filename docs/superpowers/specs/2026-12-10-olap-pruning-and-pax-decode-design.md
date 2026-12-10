# RockSQL OLAP Projection Pruning & Zero-Churn PAX Decode Design (Iterations A + B)

**Date:** 2026-12-10
**Status:** Draft (Pending User Approval)
**Scope:** `src/optimizer/column_pruning.cpp`, `src/runtime/vector.{hpp,cpp}`, `src/columnar/{pax_codec,pax_segment_reader,segment_delete_map,columnar_scan_session}.{hpp,cpp}`, `benchmarks/micro/bench_columnar_exec.cpp`, `tests/unit/`

---

## 1. Intent & Why

Profiling RockSQL's OLAP Macro and Columnar Micro suites against the `opt-auto-workmem` baseline exposed two major, orthogonal inefficiencies on the analytical read path:

1. **Broken column pruning across non-trivial `LogicalProjection` nodes (`olap/tpch_q17/columnar`):**
   - `SubqueryDecorrelate` wraps correlated subquery `lineitem l2` in an intermediate `LogicalProjection` (`inner_marked`) forwarding all 16 columns plus a constant `true AS __present`.
   - `PruneProjectionOrFilterNode` (`src/optimizer/column_pruning.cpp:412-417`) refuses to prune ANY column from a `LogicalProjection` unless *every* output expression is `BoundExprKind::COLUMN_REF`. Because `true` is `CONSTANT`, column pruning skips the entire projection and forces `ColumnarScan on lineitem` to read and ZSTD-decompress all 16 columns (`2.20 MB` PAX, `5.50 ms` out of `7.02 ms`).
2. **Avoidable memory churn, redundant I/O, and per-row copy overhead in PAX decoding & `ColumnarScanSession`:**
   - **Stateless `ZSTD_decompress` per Mini-Block (`pax_codec.cpp:955`):** Allocates and destroys a ~130 KiB `ZSTD_DCtx` on every compressed Mini-Block read.
   - **`DICTIONARY` varlen decode copies strings per row (`pax_codec.cpp:2397-2423`) + `StringHeap` 4 KiB block churn (`vector.cpp:47-79`):** Interns `dict_size` (e.g. 16) strings 4,096 times instead of once, and `StringHeap` caps blocks at 4 KiB while `Reset()` frees all overflow blocks on every batch (14–57 `new[]`/`delete[]` cycles per 4K-row TEXT Mini-Block). `PLAIN` varlen decode also calls `AddString` / `DetachForWrite()` 4,096 times instead of a single contiguous copy.
   - **`ColumnarScanSession` double-decode & CoW churn (`columnar_scan_session.cpp:720-827`):** Stage 2 re-reads and re-decodes projected filter columns already decoded in Stage 1; `w->rf_chunk.data(slot) = filter_vec` retains an extra `shared_ptr<VectorBuffer>` ref across Mini-Blocks, forcing `VectorBuffer::Reset()` (12.9% of Q17 CPU!) to allocate fresh buffers on every Mini-Block; and Step 1 unconditionally decodes `_commit_ts` and runs `FilterVisibleMiniBlockRows` (7.8% of Q17 CPU!) even when `footer.max_commit_ts <= read_ts` and `delete_map->Empty()`.
   - **`bench_columnar_exec.cpp` omits `PaxDecodeScratch*`:** Micro benchmarks pass `scratch = nullptr`, measuring cold scratch reallocation rather than steady-state engine decode.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **General side-effect-free `LogicalProjection` column pruning:** Drop any unused output column from non-root (`!preserve_all`) `LogicalProjection` nodes whenever its expression is pure, non-volatile, fault-free (`!kExprPropMayFaultCore`), and free of subqueries/windows/aggregates — fixing `tpch_q17` and all intermediate/decorrelated projections (while leaving `LogicalSubquery`'s existing PostgreSQL-style derived-table/view pruning contract untouched).
2. **Reusable `ZSTD_DCtx` in `PaxDecodeScratch`:** Reuse one lazily-allocated `ZSTD_DCtx` across Mini-Blocks without leaking `<zstd.h>` into `pax_codec.hpp`.
3. **Growable reusable `StringHeap` & zero-redundant-copy varlen PAX decoding:**
   - Grow `StringHeap` blocks geometrically up to `64 KiB` and retain up to `256 KiB` across `Reset()` using a block cursor.
   - Add contiguous bulk allocation (`ReserveBytes(size_t)`) on `StringHeap` / `Vector`.
   - Intern `DICTIONARY` varlen entries once per dictionary entry (instead of per row); bulk-copy `PLAIN` varlen `flat_bytes` on the identity fast path; use `LoadU32Le` in varlen offset parsing.
4. **Zero-redundant-work `ColumnarScanSession`:**
   - Skip `_commit_ts` decode and `FilterVisibleMiniBlockRows` in O(1) when `footer.max_commit_ts <= read_ts_` and `delete_map` is null/empty (and allow `commit_ts == nullptr` in `FilterVisibleMiniBlockRows` when deletes exist but `max_commit_ts <= read_ts_`).
   - Hand off Stage-1 decoded filter columns directly to Stage-2 output slots (eliminating duplicate disk reads & decodes for both single-group and multi-group Stage 1).
   - Eliminate `rf_chunk` `VectorBuffer` CoW refcount retention via swap-in / swap-out around `rf.eval_fn(...)`.
5. **Update Columnar Micro benchmarks (`bench_columnar_exec.cpp`)** to pass a reusable `PaxDecodeScratch` (and hoist `SelectionVector` out of the `LateMaterialize` Mini-Block loop) so micro benchmarks reflect real steady-state engine behavior.

### Non-Goals
- Changing `.pax` on-disk binary format or Protobuf footer schema (100% backwards-compatible with existing `.pax` segments).
- Changing `INLJ` cost model, `HashAgg` `ANY_VALUE` vectorization, or `CooperativeScheduler` spin-wait (tracked as separate follow-up iterations C and D).
- Sparse partial bit-unpacking inside `BitUnpackU64` (may be evaluated later; `DICTIONARY` interning + `ZSTD_DCtx` reuse + Stage-1 handoff deliver the dominant gains cleanly).

### Anti-Goals
- Hardcoding a special case for `__present` in `column_pruning.cpp`.
- Dropping volatile expressions (`nextval()`, `random()`), subqueries, or potentially faulting expressions (`1 / 0`, `CAST(col AS INT)` on arbitrary text) when pruning a projection.
- Leaking `<zstd.h>` into public headers (`pax_codec.hpp`), violating the 15-library acyclic CMake DAG (`scripts/check_layer_deps.py`), or holding unbounded RAM in `StringHeap` across batches.

---

## 3. Architectural Constraints & Invariants

- **15-library acyclic CMake DAG:** `python3 scripts/check_layer_deps.py` must pass with 0 SCCs (`rocksql_columnar` depends only on `rocksql_runtime` / `rocksql_catalog` / `rocksql_common`, zero `rocksdb`/`asio`/`execution` includes; `optimizer/expr_properties.hpp` stays private inside `src/optimizer/`).
- **No `<zstd.h>` in `pax_codec.hpp`:** `PaxDecodeScratch` holds `std::unique_ptr<void, ZstdDCtxDeleter>` with `ZstdDCtxDeleter::operator()(void*)` defined in `pax_codec.cpp`.
- **Zero-column projection safety:** Both `LogicalSubquery` (`column_pruning.cpp:458-501`) and `PhysicalProjectionNode` already support 0-column projections cleanly (e.g., `SELECT COUNT(*)` over a projection); `LogicalPlanKind::PROJECTION` matches that exact contract when all output columns are unused and safe to prune.
- **Memory safety & sanitizers:** Zero `thread_local`, zero `dynamic_cast`, zero `-Wall -Wextra -Wpedantic` warnings, ASan/UBSan and TSan clean (especially `StringHeap` pointer lifetimes across `Vector::Reset` and `Stage-1 → Stage-2` vector handoff).

---

## 4. Approaches Considered

### Iteration A — Projection Pruning Rule
1. **Option A1 — Per-expression drop-safety using `optimizer_detail::ComputeExprProperties` (Selected):**
   - For any non-root (`!preserve_all`) `LogicalProjection` where `expressions.size() == bindings.size() == schema.size()`: keep column `i` iff `needed_bindings.contains(bindings[i])` OR `!IsSafeToPruneUnusedExpr(expressions[i].get())`, where `IsSafeToPruneUnusedExpr` checks `expr != nullptr && !HasAnyExprProp(ComputeExprProperties(expr), kExprPropVolatile | kExprPropSubquery | kExprPropWindow | kExprPropAggregate | kExprPropMayFaultCore)`.
   - *Trade-offs:* Reuses the optimizer's single canonical property classifier (`expr_properties.hpp`), preserves all volatile/faulting/subquery/window semantics, and prunes unused `COLUMN_REF`, `CONSTANT`, `PARAM`, safe comparisons/boolean ops, etc., across every intermediate projection.
2. **Option A2 — Allow only `COLUMN_REF` and `CONSTANT` in `all_pure_col_refs`:**
   - *Rejected:* Too narrow — still fails on simple intermediate expressions like `a IS NOT NULL` or `COALESCE`-free boolean expressions and still disables pruning for the entire projection if one unrelated column is computed.

### Iteration B — Stage-1 to Stage-2 Projected Filter Column Reuse
1. **Option B1 — Maintain per-group local index mapping (`stage1_sel_maps`) and compact/move into `mb_chunk` at Stage 2 (Selected):**
   - Each `Stage1ColGroup` with `grp.output_slot != kNoSlot` already decodes `w->stage1_vecs[g]` aligned to the Mini-Block selection active when group `g` ran.
   - Maintain a lightweight `stage1_out_map[g]` (`std::vector<uint32_t>`, empty = identity `0..local_count-1`) for each prior `p <= g` with `output_slot != kNoSlot`. Whenever any group `g` narrows rows via `local_sel`, compose `stage1_out_map[p]` through `local_sel` in `O(local_count)` (at most 4,096 integers, L1-resident).
   - At Stage 2: for any `out_slot` already covered by Stage-1 group `g`:
     - If `stage1_out_map[g].empty()` (100% pass-through after `g` decoded): swap/move `w->stage1_vecs[g]` directly into `w->mb_chunk.data(out_slot)` (zero copy; swap back on next Mini-Block or let `stage1_vecs[g]` receive the old buffer from `mb_chunk` so both keep reusing allocated `VectorBuffer`s!).
     - Else: copy the `mb_sel_count` selected elements from `w->stage1_vecs[g]` via `stage1_out_map[g]` into `w->mb_chunk.data(out_slot)` using a typed flat-vector gather helper (zero disk I/O, zero ZSTD, zero PAX decode).
   - *Trade-offs:* Works uniformly for 1 or N Stage-1 filter groups, handles all SQL types (fixed, varlen, `ARRAY`, `STRUCT`), and keeps `mb_chunk` output strictly `VectorType::FLAT` (matching all downstream operator expectations).
2. **Option B2 — Only reuse Stage-1 vectors when `stage1_groups_.size() == 1`:**
   - *Rejected:* Misses multi-predicate queries (like `tpch_q06`: `l_shipdate`, `l_discount`, `l_quantity` all filtered and projected!).

---

## 5. Detailed Design

### 5.1 General Side-Effect-Free `LogicalProjection` Pruning (`src/optimizer/column_pruning.cpp`)

- Include `"optimizer/expr_properties.hpp"` in `src/optimizer/column_pruning.cpp`.
- Add helper:
  ```cpp
  bool IsSafeToPruneUnusedExpr(const BoundExpr* expr) noexcept {
    if (expr == nullptr) {
      return false;
    }
    const uint32_t props = optimizer_detail::ComputeExprProperties(expr);
    constexpr uint32_t kUnsafePruneMask =
        optimizer_detail::kExprPropVolatile |
        optimizer_detail::kExprPropSubquery |
        optimizer_detail::kExprPropWindow |
        optimizer_detail::kExprPropAggregate |
        optimizer_detail::kExprPropMayFaultCore;
    return !optimizer_detail::HasAnyExprProp(props, kUnsafePruneMask);
  }
  ```
- In `LogicalPlanKind::PROJECTION` (`column_pruning.cpp:399-449`):
  - When `!preserve_all && proj.expressions.size() == proj.bindings.size() && proj.schema.size() == proj.bindings.size() && !proj.expressions.empty()`:
    - Compute `keep[i] = needed_bindings.contains(proj.bindings[i]) || !IsSafeToPruneUnusedExpr(proj.expressions[i].get())`.
    - Compact `proj.expressions`, `proj.schema`, and `proj.bindings` whenever any `keep[i] == false` (allowing 0 surviving columns identically to `LogicalSubquery` at `column_pruning.cpp:458-501`, which `PhysicalProjectionNode` already supports).
  - Leave `LogicalPlanKind::SUBQUERY` (`column_pruning.cpp:451-510`) unchanged to preserve existing PostgreSQL-style derived-table/view pruning semantics verified by `tests/unit/constraint_rewrites_test.cpp:821-832`.
  - Then collect `child_needed` from the **surviving** `proj.expressions` and recurse into `proj.children[0]`.

### 5.2 Reusable `ZSTD_DCtx` in `PaxDecodeScratch` (`src/columnar/pax_codec.{hpp,cpp}`)

- In `src/columnar/pax_codec.hpp`:
  - Define:
    ```cpp
    struct ZstdDCtxDeleter {
      void operator()(void* ptr) const noexcept;
    };
    ```
  - Add `std::unique_ptr<void, ZstdDCtxDeleter> zstd_dctx;` and `std::vector<std::string_view> dict_views_buf;` to `PaxDecodeScratch`.
  - Keep `PaxDecodeScratch` default-constructible and move-constructible/move-assignable (non-copyable due to `unique_ptr`, verify no code copies `PaxDecodeScratch`).
- In `src/columnar/pax_codec.cpp`:
  - Implement `ZstdDCtxDeleter::operator()(void* ptr)` calling `ZSTD_freeDCtx(static_cast<ZSTD_DCtx*>(ptr))`.
  - In `VerifyAndDecompressMiniBlock`: lazily initialize `scratch->zstd_dctx` via `ZSTD_createDCtx()` on first ZSTD Mini-Block and call `ZSTD_decompressDCtx(dctx, dst, dst_cap, src, src_len)` (falling back to one-shot `ZSTD_decompress` only if `ZSTD_createDCtx()` returns null).

### 5.3 Growable Reusable `StringHeap` & Zero-Redundant-Copy Varlen PAX Decode (`src/runtime/vector.{hpp,cpp}`, `src/columnar/pax_codec.cpp`)

- **`StringHeap` (`src/runtime/vector.{hpp,cpp}`):**
  - Keep `kSmallBlockSize = 256` and `kDefaultBlockSize = 4096`; add `kMaxBlockSize = 65536` (64 KiB) and `kMaxRetainedBlockBytes = 256 * 1024` (256 KiB).
  - Track `size_t active_block_idx_ = 0;` alongside `blocks_` and `large_blocks_`.
  - Add `[[nodiscard]] char* AllocateBytes(size_t len)`:
    - If `len == 0`: return `nullptr`.
    - If `len > kMaxBlockSize`: allocate a dedicated `std::unique_ptr<char[]>(len)` in `large_blocks_` and return its pointer.
    - Advance `active_block_idx_` through any already-allocated retained blocks that can fit `len` (skipping full blocks cleanly) before allocating a new block sized `std::min(kMaxBlockSize, std::max(len, prev_cap * 2))`.
    - Increment `blocks_[active_block_idx_].used += len` and return pointer.
  - Implement `AddString(std::string_view sv)` on top of `AllocateBytes(sv.size())` + `std::memcpy`.
  - Update `Reset() noexcept`:
    - `large_blocks_.clear();`
    - Retain a prefix of `blocks_` whose cumulative capacity is `<= kMaxRetainedBlockBytes` (always keeping at least `blocks_[0]` if non-empty), reset `.used = 0` on all retained blocks, and set `active_block_idx_ = 0`.
  - Add `[[nodiscard]] StringHeap& GetStringHeapMutable()` on `Vector` (precondition: caller already obtained writable data via `GetData<std::string_view>()` or `DetachForWrite()`, avoiding per-row `DetachForWrite()` inside tight loops).
- **`PaxCodec` varlen decode (`src/columnar/pax_codec.cpp`):**
  - Replace byte-shift `binary_codec::DecodeU32Le` in `ParseVarlenPlain` and `ParsedVarlenPlain::At` with `LoadU32Le`.
  - **`DICTIONARY` varlen (`TEXT`/`BYTEA`/`JSONB`):**
    - Before the row scatter loop, obtain `StringHeap& heap = out_vec->GetStringHeapMutable();` (after `GetData<std::string_view>()` has detached `out_vec`), resize `ws->dict_views_buf` to `dict_size`, and intern each dictionary entry **once**: `ws->dict_views_buf[d] = heap.AddString(parsed_dict.At(d))`.
    - In the row scatter loop (both identity and non-identity), assign `str_dst[k] = ws->dict_views_buf[code]` directly — zero `AddString` calls and zero `DetachForWrite()` calls per row!
    - *(Note: `ARRAY` / `STRUCT` composite dictionary entries continue using `DecodeCompositeCell` into `out_vec`.)*
  - **`PLAIN` varlen (`TEXT`/`BYTEA`/`JSONB`):**
    - On identity fast path (`row_map.is_identity && all_valid` or general identity with validity bitmap): allocate **one** contiguous buffer via `char* bulk = heap.AllocateBytes(parsed.total_bytes)` (if `parsed.total_bytes > 0`), `std::memcpy(bulk, parsed.flat_bytes, parsed.total_bytes)`, then populate `str_dst[k] = std::string_view(bulk + off0, off1 - off0)` using `LoadU32Le` — zero per-row `DetachForWrite()` and zero 4 KiB block churn!
    - On non-identity (`optional_sel != nullptr`): copy each selected cell directly via `heap.AddString(parsed.At(dense_idx))` without per-row `DetachForWrite()`.

### 5.4 Zero-Redundant-Work `ColumnarScanSession` (`src/columnar/segment_delete_map.{hpp,cpp}`, `src/columnar/columnar_scan_session.{hpp,cpp}`)

1. **Fast-path `_commit_ts` skip & `SegmentDeleteMap` null-`commit_ts` support:**
   - In `SegmentDeleteMap::FilterVisibleMiniBlockRows(..., const uint64_t* commit_ts, ...)`: document and handle `commit_ts == nullptr` as "all rows already proven `commit_ts <= read_ts`".
   - In `ColumnarScanSession::AdvanceRowGroupMiniBlock`:
     - Check `const bool all_inserts_visible = (reader.footer().max_commit_ts <= read_ts_);`
     - Check `const bool has_deletes = (seg->delete_map != nullptr && !seg->delete_map->Empty());`
     - If `all_inserts_visible && !has_deletes`:
       - Skip `DecodeMiniBlockCommitTs()` and `FilterVisibleMiniBlockRows()` completely! Set `w->mb_sel.indices.clear(); mb_sel_count = mb_rows;` (O(1)).
     - Else if `all_inserts_visible && has_deletes`:
       - Skip `DecodeMiniBlockCommitTs()`, call `seg->delete_map->FilterVisibleMiniBlockRows(mb_base_row_id, mb_rows, /*commit_ts=*/nullptr, read_ts_, &w->mb_sel, &mb_sel_count)` (preserving identity clear when `mb_sel_count == mb_rows`).
     - Else (`!all_inserts_visible`): keep existing `DecodeMiniBlockCommitTs()` + visibility filtering path.
2. **Eliminate `rf_chunk` `VectorBuffer` CoW churn:**
   - Around `rf.eval_fn(*rf_eval_chunk, &local_sel, &local_count)` (`columnar_scan_session.cpp:751-780`):
     - Use `std::swap(rf_slot_vec, filter_vec)` before the `rf_indices` loop and restore via `ScopeExit` `std::swap(rf_slot_vec, filter_vec)` immediately after!
     - `filter_vec` keeps `buffer_.use_count() == 1` across Mini-Blocks, so `DecodeMiniBlockColumn` reuses its `VectorBuffer` in-place with zero CoW reallocation.
3. **Stage-1 → Stage-2 projected filter column handoff:**
   - In `WorkerState`, store `std::vector<SelectionVector> stage1_out_maps` (sized to `stage1_groups_.size()`), and precompute `std::vector<int32_t> out_slot_to_stage1_group_` (sized to `projected_col_indices_.size()`, `-1` if not decoded in Stage 1).
   - As each Stage-1 group `g` executes:
     - Reset `w->stage1_out_maps[g].indices.clear()` (identity relative to `w->stage1_vecs[g]`).
     - When `local_sel` narrows rows (`!local_sel.empty()`): for every already-decoded group `p <= g` with `stage1_groups_[p].output_slot != kNoSlot`, compose `w->stage1_out_maps[p]` through `local_sel` (`map[k] = map.empty() ? local_sel[k] : map[local_sel[k]]`).
   - In Stage 2 (`for out_slot in 0..projected_col_indices_.size()`):
     - If `const int32_t g = out_slot_to_stage1_group_[out_slot]; g >= 0`:
       - If `w->stage1_out_maps[g].empty()` (100% pass-through after `g` decoded): `std::swap(w->mb_chunk.data(out_slot), w->stage1_vecs[g])` (O(1) zero-copy handoff; next Mini-Block resets `stage1_vecs[g]` in-place).
       - Else: compact `mb_sel_count` selected rows from `w->stage1_vecs[g]` via `w->stage1_out_maps[g]` into `w->mb_chunk.data(out_slot)` using a clean flat-vector gather helper (supporting all types including `TEXT`/`BYTEA`/`JSONB`/`ARRAY`/`STRUCT`), skipping `DecodeMiniBlockColumn` completely!
     - Else: call `reader.DecodeMiniBlockColumn(...)` as before.

### 5.5 Steady-State `PaxDecodeScratch` in Micro Benchmarks (`benchmarks/micro/bench_columnar_exec.cpp`)

- Allocate a persistent `PaxDecodeScratch scratch;` outside `for (auto _ : state)` in `BM_PaxCodec_Decode` and `BM_PaxSegment_{FullScan,ZoneMapPruned,LateMaterialize}`, passing `&scratch` to decode calls, and hoist `SelectionVector sel` outside the Mini-Block loop in `BM_PaxSegment_LateMaterialize` so micro benchmarks accurately reflect steady-state `ColumnarScanSession` performance.

---

## 6. Verification & Testing Strategy

- **Unit tests (`tests/unit/`):**
  - `optimizer_test` / `column_pruning`: verify pruning drops unused `COLUMN_REF`, `CONSTANT`, `PARAM`, and pure comparison/boolean (`IS NULL`, `=`, `AND`) columns from intermediate `LogicalProjection`s while preserving `VOLATILE` (`random()`/`nextval()`), `SUBQUERY`, `WINDOW`, and `kExprPropMayFaultCore` (`1 / 0`, overflow-capable arithmetic) expressions; verify `tpch_q17`-shaped decorrelated subquery prunes inner `lineitem l2` to 2 columns (`[l_partkey, l_quantity]`) instead of all 16.
  - `vector_test` (`StringHeap`): verify geometric growth up to `64 KiB`, `Reset()` retention up to `256 KiB` with zero reallocations on repeat batches, oversized `> 64 KiB` `large_blocks_` cleanup, and `AllocateBytes()` pointer stability.
  - `pax_codec_test`: verify `ZSTD_DCtx` reuse across multiple ZSTD Mini-Blocks (including error recovery / corrupted checksum followed by valid ZSTD decode), `DICTIONARY` varlen interning (including NULLs, empty strings, embedded `\0`, and `optional_sel`), and `PLAIN` varlen bulk copy (identity and non-identity).
  - `columnar_scan_session_test`: verify (a) `_commit_ts` skip when `max_commit_ts <= read_ts` (both empty and non-empty `delete_map`), and strict fallback when `max_commit_ts > read_ts` (historical MVCC snapshot!), (b) Stage-1 → Stage-2 handoff for 1 and 2+ filter columns (both projected and non-projected, fixed & `TEXT`/`ARRAY`/`STRUCT`), and `pax_bytes_read` strictly drops for projected filter columns.
- **Sanitizers & static checks:**
  - `python3 scripts/check_layer_deps.py` (0 SCCs, no `<zstd.h>` leak).
  - `ctest --preset asan-ubsan` and `ctest --preset tsan` on columnar, runtime, and optimizer unit tests.
  - Full `olap/tpch_q17` and all OLAP Row vs. Columnar parity checks in `rocksql_bench_macro`.
- **Before/After Benchmarks:**
  - `python3 benchmarks/bench.py run --suite micro --filter 'PaxCodec|PaxSegment' --scale quick --compare opt-auto-workmem`
  - `python3 benchmarks/bench.py run --suite macro --filter 'olap/' --scale quick --compare opt-auto-workmem --save opt-olap-pax`

---

## 7. Left to the Builder

- Exact helper names and anonymous-namespace layout inside `column_pruning.cpp`, `pax_codec.cpp`, and `columnar_scan_session.cpp`.
- Granular conventional commit boundaries (no `phase` commit messages).
