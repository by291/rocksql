# RockSQL OLAP Projection Pruning & Zero-Churn PAX Decode Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate Q17's 16-column `ColumnarScan` via general side-effect-free `LogicalProjection` column pruning, and remove ZSTD context churn, `StringHeap` block churn, per-row varlen copies, `rf_chunk` CoW reallocations, redundant `_commit_ts` decodes, and Stage-1/Stage-2 duplicate filter decodes in the PAX columnar read path.

**Architecture:** Replace `column_pruning.cpp`'s all-`COLUMN_REF` gate with per-column `optimizer_detail::ComputeExprProperties` safety checks; upgrade `StringHeap` to a geometrically growing (`<= 64 KiB` block, `<= 256 KiB` retained) reusable arena with contiguous `AllocateBytes()`; embed a lazy RAII `ZSTD_DCtx` and `dict_views_buf` inside `PaxDecodeScratch` (keeping `<zstd.h>` private to `pax_codec.cpp`); and optimize `ColumnarScanSession` with segment-level `max_commit_ts <= read_ts` fast paths, swap-based `rf_chunk` handoff, and Stage-1 → Stage-2 projected filter column reuse.

**Tech Stack:** C++20, Zstandard (`ZSTD_DCtx`), GoogleTest, Google Benchmark, `rocksql_bench_macro`, `scripts/check_layer_deps.py`.

**Spec:** [2026-12-10-olap-pruning-and-pax-decode-design.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-12-10-olap-pruning-and-pax-decode-design.md)

## Global Constraints

- **15-library acyclic CMake DAG:** `python3 scripts/check_layer_deps.py` must pass with 0 SCCs.
- **Header isolation:** Zero `<zstd.h>` in `src/columnar/pax_codec.hpp`; `src/optimizer/expr_properties.hpp` stays private to `src/optimizer/`; zero `<rocksdb/...>` or `<asio/...>` in `src/columnar/` or `src/runtime/`.
- **On-disk compatibility:** Zero `.pax` binary format or Protobuf schema changes.
- **Codebase style & safety bans:** Logical blank lines, detailed comments, zero `thread_local` outside the 5-file allowlist, zero `dynamic_cast`, zero `-Wall -Wextra -Wpedantic` warnings, ASan/UBSan and TSan clean.
- **Commit discipline:** Granular logical conventional commits per task; never use vague `phase` commit messages; never push to `origin`.

## Review Focus

1. **`StringHeap` pointer stability across geometric block growth and `Reset()` retention trimming:** Every `std::string_view` returned before `Reset()` must stay valid even as blocks grow up to `64 KiB` or spill into `large_blocks_`, and `Reset()` must zero `.used` across all retained blocks (`<= 256 KiB`) while clearing `large_blocks_` and freeing excess blocks (pinned in Task 2).
2. **`ZSTD_DCtx` error recovery after a corrupt Mini-Block:** Reusing a `ZSTD_DCtx*` in `PaxDecodeScratch` after an error (truncated/corrupt ZSTD stream or checksum mismatch) must succeed cleanly on the next valid ZSTD Mini-Block (pinned in Task 3).
3. **`DICTIONARY` / `PLAIN` varlen edge cases:** NULLs, empty strings (`""`), embedded NUL bytes (`'\0'`), and sparse `optional_sel` must decode identically to before without stale `string_view` pointers or out-of-bounds reads (pinned in Task 3).
4. **Historical MVCC snapshot (`read_ts < footer.max_commit_ts`) vs. deleted rows (`delete_map` non-empty):** `ColumnarScanSession` must ONLY skip `_commit_ts` decode when `footer.max_commit_ts <= read_ts_`, must still filter `delete_map` rows via `commit_ts == nullptr` when `delete_map` is non-empty, and must decode `_commit_ts` normally for historical snapshots where `read_ts_ < footer.max_commit_ts` (pinned in Task 4).
5. **Multi-predicate Stage-1 → Stage-2 handoff with narrowing selections & composite types:** When 2+ Stage-1 filter groups both narrow `mb_sel` and are projected (including `TEXT` and `ARRAY`/`STRUCT` columns), `stage1_out_maps` composition must align every projected filter column with the final surviving rows without aliasing buffers across Mini-Blocks (pinned in Task 4).

---

### Task 1: General Side-Effect-Free `LogicalProjection` Column Pruning

**Files:**
- Modify: `src/optimizer/column_pruning.cpp`
- Test: `tests/unit/column_binding_test.cpp`

**Interfaces:**
- Consumes: `optimizer_detail::ComputeExprProperties`, `optimizer_detail::HasAnyExprProp`, and `ExprPropertyBits` from `src/optimizer/expr_properties.hpp`.
- Produces: Generalized per-expression column pruning in `LogicalPlanKind::PROJECTION` (unchanged `PruneColumnsInPlan` public signature; `LogicalPlanKind::SUBQUERY` unchanged).

- [ ] **Step 1: Write failing unit tests in `tests/unit/column_binding_test.cpp`**

Add `TEST(ColumnBindingTest, ProjectionPruningDropsPureUnusedExprsAndKeepsUnsafe)`:
1. Build or optimize a TPC-H Q17-shaped correlated subquery (`SELECT SUM(l.l_extendedprice) / 7.0 FROM lineitem l JOIN part p ON p.p_partkey = l.l_partkey WHERE p.p_brand = 'Brand#23' AND p.p_container = 'MED BOX' AND l.l_quantity < (SELECT 0.2 * AVG(l2.l_quantity) FROM lineitem l2 WHERE l2.l_partkey = p.p_partkey)` on a 16-column `lineitem` table): walk all `PhysicalSeqScanNode`s on `lineitem` in the optimized plan and assert **every** `lineitem` scan projects `<= 3` columns (specifically inner `l2` projects only 2 columns `[l_partkey, l_quantity]`, NOT 16!).
2. Construct an intermediate `LogicalProjection` (wrapped below a root `LogicalProjection` that needs only 1 column) containing:
   - needed `COLUMN_REF`
   - unused `COLUMN_REF` (must be pruned)
   - unused `CONSTANT` (`true`, must be pruned)
   - unused `PARAM` (`$1`, must be pruned)
   - unused pure comparison/boolean (`col IS NULL`, `col = 1 AND true`, must be pruned)
   - unused `VOLATILE` (`random()`), unused `kExprPropMayFaultCore` (`1 / 0`, `a + 1`) (all must be KEPT!)
   Run `PruneColumnsInPlan` and verify exact surviving expressions and underlying `LogicalGet::projected_col_indices`.
3. Verify an intermediate `LogicalProjection` whose columns are all unused and safe-to-prune compacts cleanly to 0 columns without crashing physical lowering (`COUNT(*)` over a projection).

- [ ] **Step 2: Run unit test to verify failure**

Run: `cmake --build build --target rocksql_frontend_opt_tests -j && ctest --test-dir build -R "^ColumnBindingTest\." --output-on-failure`
Expected: FAIL (Q17 inner `lineitem` scan still has 16 projected columns; projection with `CONSTANT` is not pruned).

- [ ] **Step 3: Implement `IsSafeToPruneUnusedExpr` in `src/optimizer/column_pruning.cpp`**

- Include `"optimizer/expr_properties.hpp"`.
- Define file-local `IsSafeToPruneUnusedExpr(const BoundExpr* expr) noexcept` checking `expr != nullptr && !HasAnyExprProp(ComputeExprProperties(expr), kExprPropVolatile | kExprPropSubquery | kExprPropWindow | kExprPropAggregate | kExprPropMayFaultCore)`.
- In `case LogicalPlanKind::PROJECTION:` (`column_pruning.cpp:399-449`), replace the `all_pure_col_refs` gate with per-column retention: keep `i` iff `needed_bindings.contains(proj.bindings[i]) || !IsSafeToPruneUnusedExpr(proj.expressions[i].get())`. Compact `expressions`, `schema`, and `bindings` whenever any column is dropped, then collect `child_needed` from surviving expressions and recurse. Leave `LogicalPlanKind::SUBQUERY` untouched.

- [ ] **Step 4: Build and verify unit tests & layer deps**

Run: `cmake --build build --target rocksql_frontend_opt_tests -j && ctest --test-dir build -R "^(ColumnBindingTest|PlannerExplainTest|ConstraintRewritesTest|SubqueryDecorrelateTest)\." --output-on-failure && python3 scripts/check_layer_deps.py`
Expected: PASS (0 warnings, 0 SCCs).

- [ ] **Step 5: Commit**

```bash
git add src/optimizer/column_pruning.cpp tests/unit/column_binding_test.cpp
git commit -m "perf(optimizer): prune unused side-effect-free expressions in intermediate projections"
```

---

### Task 2: Growable Reusable `StringHeap` Arena & Contiguous `AllocateBytes`

**Files:**
- Modify: `src/runtime/vector.hpp`
- Modify: `src/runtime/vector.cpp`
- Test: `tests/unit/vector_exec_test.cpp`

**Interfaces:**
- Produces in `src/runtime/vector.hpp`:
  - `StringHeap::kMaxBlockSize = 65536` (64 KiB)
  - `StringHeap::kMaxRetainedBlockBytes = 256 * 1024` (256 KiB)
  - `[[nodiscard]] char* StringHeap::AllocateBytes(size_t len)`
  - `[[nodiscard]] StringHeap& Vector::GetStringHeapMutable()` (precondition: caller has already detached the vector for writing via `GetData<T>()` / `DetachForWrite()`).

- [ ] **Step 1: Write failing unit tests in `tests/unit/vector_exec_test.cpp`**

Add `TEST(VectorExecTest, StringHeapGeometricGrowthRetentionAndBulkAllocate)` covering Review Focus #1:
- Verify `StringHeap::kMaxBlockSize == 65536` and `StringHeap::kMaxRetainedBlockBytes == 256 * 1024`.
- Insert 4,096 × 32B strings (`128 KiB`), verify pointer stability of all 4,096 `std::string_view`s, record `AllocatedBlockBytes()` (must be `>= 128 KiB` and `<= 256 KiB` with `<= 8` blocks rather than 32 × 4 KiB blocks).
- Call `Reset()` and assert `AllocatedBlockBytes()` is retained (not shrunk back to 4 KiB!), then insert another 4,096 × 32B strings and assert `AllocatedBlockBytes()` did NOT increase (zero new block allocations on steady-state reuse!).
- Insert > 512 KiB of standard strings + a `100 KiB` large string (`> kMaxBlockSize`), call `Reset()`, and assert `AllocatedBlockBytes() <= kMaxRetainedBlockBytes` and `large_blocks_` were freed.
- Test `AllocateBytes(0)` returns `nullptr`, `AllocateBytes(len)` writes binary bytes including embedded `'\0'` cleanly, and `Vector::GetStringHeapMutable()` works after `GetData<std::string_view>()`.

- [ ] **Step 2: Run test to verify failure**

Run: `cmake --build build --target rocksql_execution_unit_tests -j`
Expected: FAIL (compile error: `kMaxBlockSize`, `kMaxRetainedBlockBytes`, `AllocateBytes`, `GetStringHeapMutable` not defined).

- [ ] **Step 3: Implement upgraded `StringHeap` and `Vector::GetStringHeapMutable()`**

- In `src/runtime/vector.hpp` / `src/runtime/vector.cpp`:
  - Add `kMaxBlockSize = 65536`, `kMaxRetainedBlockBytes = 256 * 1024`, and `size_t active_block_idx_ = 0;` to `StringHeap`.
  - Implement `AllocateBytes(size_t len)`: return `nullptr` if `len == 0`; allocate in `large_blocks_` if `len > kMaxBlockSize`; otherwise scan from `active_block_idx_` across retained blocks until one has `capacity - used >= len` (if none, allocate a new block of size `std::min(kMaxBlockSize, std::max(len, blocks_.empty() ? initial_block_size_ : blocks_.back().capacity * 2u))`, clamping initial size to `[kSmallBlockSize, kDefaultBlockSize]` so existing `OltpFastPathTest.AdaptiveStringHeapAndSmallBatchValues` stays 100% intact).
  - Implement `AddString(sv)` using `AllocateBytes(sv.size())` + `std::memcpy`.
  - Update `Reset() noexcept`: clear `large_blocks_`, keep prefix of `blocks_` with cumulative capacity `<= kMaxRetainedBlockBytes` (always keeping `blocks_[0]` if non-empty), zero `used = 0` on retained blocks, set `active_block_idx_ = 0`.
  - Add `[[nodiscard]] StringHeap& GetStringHeapMutable()` on `Vector` (`assert(!HasSharedBuffer()); return buffer_->string_heap;`).

- [ ] **Step 4: Build and verify unit tests**

Run: `cmake --build build --target rocksql_execution_unit_tests rocksql_frontend_opt_tests -j && ctest --test-dir build -R "^(VectorExecTest|VectorKernelsTest|OltpFastPathTest\.AdaptiveStringHeap)" --output-on-failure`
Expected: PASS (0 warnings, all tests including `AdaptiveStringHeapAndSmallBatchValues` pass).

- [ ] **Step 5: Commit**

```bash
git add src/runtime/vector.hpp src/runtime/vector.cpp tests/unit/vector_exec_test.cpp
git commit -m "perf(runtime): add growable reusable StringHeap arena and contiguous AllocateBytes"
```

---

### Task 3: Reusable `ZSTD_DCtx` & Zero-Redundant-Copy Varlen PAX Decode

**Files:**
- Modify: `src/columnar/pax_codec.hpp`
- Modify: `src/columnar/pax_codec.cpp`
- Modify: `benchmarks/micro/bench_columnar_exec.cpp`
- Test: `tests/unit/columnar_pax_test.cpp`

**Interfaces:**
- Consumes: Task 2 (`StringHeap::AllocateBytes`, `Vector::GetStringHeapMutable`).
- Produces in `src/columnar/pax_codec.hpp`:
  - `struct ZstdDCtxDeleter { void operator()(void* ptr) const noexcept; };`
  - `PaxDecodeScratch::zstd_dctx` (`std::unique_ptr<void, ZstdDCtxDeleter>`) and `PaxDecodeScratch::dict_views_buf` (`std::vector<std::string_view>`).
  - Zero `<zstd.h>` in `pax_codec.hpp`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/columnar_pax_test.cpp`**

Add tests covering Review Focus #2 and #3:
- `ColumnarPaxTest.ZstdDCtxReuseAndErrorRecovery`:
  - Encode two ZSTD-compressed Mini-Blocks (`INT8` and `TEXT`), decode the first with a shared `PaxDecodeScratch`, assert `scratch.zstd_dctx != nullptr` and capture raw pointer `void* dctx1 = scratch.zstd_dctx.get()`.
  - Feed a corrupted ZSTD payload (valid checksum over garbage ZSTD bytes, or corrupted byte causing checksum/decompress error) into `DecodePaxMiniBlockToVector(..., &scratch)`, assert `!st.ok()`.
  - Decode the second valid ZSTD Mini-Block with the SAME `scratch`, assert `st.ok()`, `scratch.zstd_dctx.get() == dctx1` (reused without re-creation), and all decoded values match.
- `ColumnarPaxTest.DictionaryAndPlainVarlenZeroCopyDecodeEdgeCases`:
  - Encode `DICTIONARY` and `PLAIN` `TEXT`/`BYTEA` Mini-Blocks containing NULLs, empty strings `""`, embedded `'\0'` bytes (`std::string("a\0b", 3)`), and repeated values across 4,096 rows.
  - Decode both full (`optional_sel = nullptr`) and sparse (`optional_sel` picking 7 indices including NULL, empty, embedded-NUL, first, last) using a shared `PaxDecodeScratch`.
  - Verify exact byte-for-byte equality AND verify for `DICTIONARY` full decode that `out_vec.StringHeapAllocatedBytes()` stays bounded by dictionary size (not duplicating 4,096 × string length — e.g. `<= StringHeap::kDefaultBlockSize` for 16 × 15B dictionary entries across 4,096 rows!).

- [ ] **Step 2: Run test to verify failure**

Run: `cmake --build build --target rocksql_columnar_tests -j` (or matching columnar unit target)
Expected: FAIL (compile error: `scratch.zstd_dctx` not defined; `DICTIONARY` currently copies 61 KiB into `StringHeap`).

- [ ] **Step 3: Implement `ZSTD_DCtx` reuse, varlen `DICTIONARY`/`PLAIN` optimizations, and update `bench_columnar_exec.cpp`**

- In `src/columnar/pax_codec.hpp`: add `ZstdDCtxDeleter`, `std::unique_ptr<void, ZstdDCtxDeleter> zstd_dctx;`, and `std::vector<std::string_view> dict_views_buf;` to `PaxDecodeScratch`.
- In `src/columnar/pax_codec.cpp`:
  - Define `ZstdDCtxDeleter::operator()(void* ptr) const noexcept`.
  - In `VerifyAndDecompressMiniBlock`: reuse `scratch->zstd_dctx` via `ZSTD_decompressDCtx` (lazily allocating via `ZSTD_createDCtx()`).
  - Replace `binary_codec::DecodeU32Le` in `ParseVarlenPlain` / `ParsedVarlenPlain::At` with `LoadU32Le`.
  - In `DICTIONARY` varlen (`TEXT`/`BYTEA`/`JSONB`) decode: obtain `StringHeap& heap = out_vec->GetStringHeapMutable()`, intern `dict_size` dictionary entries once into `ws->dict_views_buf`, and scatter `str_dst[k] = ws->dict_views_buf[code]` in both identity and non-identity loops.
  - In `PLAIN` varlen (`TEXT`/`BYTEA`/`JSONB`) decode: on identity fast path, bulk-allocate `parsed.total_bytes` once via `heap.AllocateBytes(parsed.total_bytes)`, `std::memcpy`, and populate `str_dst[k]` directly via `LoadU32Le` (zero per-row `DetachForWrite()`); on non-identity, copy selected cells via `heap.AddString(parsed.At(dense_idx))`.
- In `benchmarks/micro/bench_columnar_exec.cpp`: allocate a persistent `PaxDecodeScratch scratch;` outside `for (auto _ : state)` in `BM_PaxCodec_Decode` and `BM_PaxSegment_{FullScan,ZoneMapPruned,LateMaterialize}`, pass `&scratch`, and hoist `SelectionVector sel` out of the Mini-Block loop in `BM_PaxSegment_LateMaterialize`.

- [ ] **Step 4: Build and verify tests & layer deps**

Run: `cmake --build build --target rocksql_storage_txn_tests rocksql_bench_columnar_exec -j && ctest --test-dir build -R "^ColumnarPaxTest\." --output-on-failure && python3 scripts/check_layer_deps.py`
Expected: PASS (0 warnings, 0 SCCs, zero `<zstd.h>` header leak).

- [ ] **Step 5: Commit**

```bash
git add src/columnar/pax_codec.hpp src/columnar/pax_codec.cpp benchmarks/micro/bench_columnar_exec.cpp tests/unit/columnar_pax_test.cpp
git commit -m "perf(columnar): reuse ZSTD_DCtx in PaxDecodeScratch and optimize varlen DICTIONARY/PLAIN decode"
```

---

### Task 4: Zero-Redundant-Work `ColumnarScanSession` (`_commit_ts` Skip, `rf_chunk` Swap, Stage-1→Stage-2 Handoff)

**Files:**
- Modify: `src/columnar/segment_delete_map.hpp`
- Modify: `src/columnar/segment_delete_map.cpp`
- Modify: `src/columnar/columnar_scan_session.hpp`
- Modify: `src/columnar/columnar_scan_session.cpp`
- Test: `tests/unit/columnar_manager_test.cpp`

**Interfaces:**
- Consumes: Task 2 (`StringHeap`), Task 3 (`PaxDecodeScratch`).
- Produces:
  - `SegmentDeleteMap::FilterVisibleMiniBlockRows(..., const uint64_t* commit_ts, ...)` accepting `commit_ts == nullptr` when all inserts are already proven `<= read_ts`.
  - `ColumnarScanSession` O(1) `_commit_ts` skip, swap-based `rf_chunk` evaluation, and multi-group Stage-1 → Stage-2 projected filter handoff.

- [ ] **Step 1: Write failing unit tests in `tests/unit/columnar_manager_test.cpp`**

Add tests covering Review Focus #4 and #5:
- `ColumnarManagerTest.ScanSessionSkipsCommitTsAndRespectsHistoricalSnapshotsAndDeletes`:
  - Flush a segment with rows inserted at `ts = 10` and `ts = 20` (so `max_commit_ts = 20`).
  - Scan at `read_ts = 25` (no deletes): verify all rows returned AND `telemetry.pax_bytes_read` is strictly smaller than scanning with `read_ts = 15` (proving `_commit_ts` Mini-Block I/O was skipped at `read_ts = 25`, while historical snapshot `read_ts = 15` still decodes `_commit_ts` and hides `ts = 20` rows!).
  - Soft-delete a subset of rows at `delete_ts = 30`, scan at `read_ts = 25` (deleted rows still visible) and `read_ts = 35` (deleted rows hidden via `commit_ts == nullptr` path) — verify exact row sets and skipped `_commit_ts` I/O.
- `ColumnarManagerTest.ScanSessionMultiPredicateStage1ToStage2Handoff`:
  - Create a table with `INT8` (`id`), `INT4` (`k1`), `TEXT` (`k2`), `TEXT` (`payload`), flush PAX replica.
  - Scan projecting `{id, k1, k2, payload}` with pushed predicates on BOTH `k1` and `k2` (2 Stage-1 filter groups, both narrowing rows and both projected!) plus a pushed Runtime Filter on `k1`.
  - Verify exact row values (including `TEXT` `k2` and `payload` across multiple Mini-Blocks, verifying no buffer aliasing or stale `string_view`s) AND verify `telemetry.pax_bytes_read` is strictly less than decoding `k1` + `k2` twice.

- [ ] **Step 2: Run test to verify failure**

Run: `cmake --build build --target rocksql_storage_txn_tests -j && ctest --test-dir build -R "^ColumnarManagerTest\.ScanSession(SkipsCommitTs|MultiPredicateStage1)" --output-on-failure`
Expected: FAIL (`_commit_ts` not skipped, `pax_bytes_read` still double-reads projected filter columns).

- [ ] **Step 3: Implement `_commit_ts` skip, `rf_chunk` swap, and Stage-1→Stage-2 handoff**

- In `src/columnar/segment_delete_map.{hpp,cpp}`: allow `commit_ts == nullptr` in `FilterVisibleMiniBlockRows` (skip `commit_ts[r] > read_ts` check when `commit_ts == nullptr`; if `deleted_count_ == 0 && commit_ts == nullptr`, return identity `out_sel->indices.clear(); *out_count = row_count;`).
- In `src/columnar/columnar_scan_session.{hpp,cpp}`:
  - In `Step 1`: check `all_inserts_visible = (reader.footer().max_commit_ts <= read_ts_)` and `has_deletes = (seg->delete_map != nullptr && !seg->delete_map->Empty())`:
    - `all_inserts_visible && !has_deletes` → skip `DecodeMiniBlockCommitTs`, clear `w->mb_sel`, set `mb_sel_count = mb_rows`.
    - `all_inserts_visible && has_deletes` → skip `DecodeMiniBlockCommitTs`, call `FilterVisibleMiniBlockRows(..., /*commit_ts=*/nullptr, ...)` (clearing `w->mb_sel` if `mb_sel_count == mb_rows`).
    - Otherwise → existing `DecodeMiniBlockCommitTs` path.
  - In `Step 3` (Stage 1):
    - Replace `w->rf_chunk.data(slot) = filter_vec` / `single_chunk.data(0) = filter_vec` with `std::swap(rf_slot, filter_vec)` + `ScopeExit` `std::swap(rf_slot, filter_vec)` so `filter_vec` keeps `use_count() == 1` across Mini-Blocks.
    - Track `w->stage1_out_maps[g]` (`SelectionVector`) for every group `g` with `output_slot != kNoSlot`, composing prior groups' `stage1_out_maps[p]` (`p <= g`) through `local_sel` whenever `local_sel` narrows rows.
  - In `Step 4` (Stage 2):
    - Precompute `out_slot_to_stage1_group_` at session init.
    - For `out_slot` backed by Stage-1 group `g >= 0`: if `w->stage1_out_maps[g].empty()`, `std::swap(w->mb_chunk.data(out_slot), w->stage1_vecs[g])`; else compact `mb_sel_count` rows from `w->stage1_vecs[g]` via `w->stage1_out_maps[g]` into `w->mb_chunk.data(out_slot)` using a typed flat-vector gather helper (handling all types including fixed, `TEXT`/`BYTEA`/`JSONB`, `ARRAY`, `STRUCT`) and skip `DecodeMiniBlockColumn`.

- [ ] **Step 4: Build and verify unit tests**

Run: `cmake --build build --target rocksql_storage_txn_tests -j && ctest --test-dir build -R "^(ColumnarManagerTest|ColumnarPaxTest)\." --output-on-failure && python3 scripts/check_layer_deps.py`
Expected: PASS (0 warnings, 0 SCCs).

- [ ] **Step 5: Commit**

```bash
git add src/columnar/segment_delete_map.hpp src/columnar/segment_delete_map.cpp src/columnar/columnar_scan_session.hpp src/columnar/columnar_scan_session.cpp tests/unit/columnar_manager_test.cpp
git commit -m "perf(columnar): eliminate _commit_ts decode, rf_chunk CoW churn, and duplicate Stage-2 filter decode"
```

---

### Task 5: Whole-Branch Final Review, Sanitizers, Before/After Benchmarks & Docs Sync

**Files:**
- Modify (docs sync only, after benchmarks pass): `docs/columnar-engine.md`, `docs/query-optimizer.md`, `docs/superpowers/specs/2026-12-10-olap-pruning-and-pax-decode-design.md`

- [ ] **Step 1: Static checks, full targeted unit tests, ASan+UBSan, and TSan**

Run:
- `python3 scripts/check_layer_deps.py`
- `cmake --build build --target rocksql_frontend_opt_tests rocksql_execution_unit_tests rocksql_storage_txn_tests -j`
- `ctest --test-dir build -R "^(ColumnBindingTest|PlannerExplainTest|ConstraintRewritesTest|SubqueryDecorrelateTest|VectorExecTest|VectorKernelsTest|OltpFastPathTest|ColumnarPaxTest|ColumnarManagerTest)\." --output-on-failure`
- `cmake --build build-asan --target rocksql_frontend_opt_tests rocksql_execution_unit_tests rocksql_storage_txn_tests -j && ctest --preset asan-ubsan -R "^(ColumnBindingTest|VectorExecTest|ColumnarPaxTest|ColumnarManagerTest)\."`
- `cmake --build build-tsan --target rocksql_storage_txn_tests -j && ctest --preset tsan -R "^(ColumnarPaxTest|ColumnarManagerTest)\."`

- [ ] **Step 2: Rebuild `-O3` (`build-bench`) and measure Before/After Micro & Macro OLAP Benchmarks + Q17 Profile**

Run:
- `cmake --build build-bench --target rocksql_benchmarks -j`
- `python3 benchmarks/bench.py run --suite micro --filter 'PaxCodec|PaxSegment' --scale quick --compare opt-auto-workmem`
- `python3 benchmarks/bench.py run --suite macro --filter 'olap/' --scale quick --compare opt-auto-workmem --save opt-olap-pax`
- `python3 benchmarks/bench.py profile macro 'olap/tpch_q17/columnar' --scale quick --duration 3`
Expected:
- `olap/tpch_q17/columnar` drops dramatically (from `5.38 ms` / `2.2 MB PAX` to ~`1 ms` / ~`150–250 KB PAX`), Row vs. Columnar parity passes 100% across all OLAP queries, `PaxCodec/Decode/{DICTIONARY,PLAIN}` and `PaxSegment/LateMaterialize` drop sharply, and zero regressions!

- [ ] **Step 3: Sync documentation and mark spec `Implemented`**

Update `docs/columnar-engine.md`, `docs/query-optimizer.md`, and mark spec `Status: Implemented (2026-12-10)`, then commit cleanly.
