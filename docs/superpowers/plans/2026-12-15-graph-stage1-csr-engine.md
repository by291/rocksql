# Native Graph CSR & Algorithm Engine (`src/graph_index/`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the standalone, compile-firewalled `src/graph_index/` module — bidirectional `INT64`/`UUID`/`TEXT` node dictionaries, immutable CSR/CSC segments, versioned checksummed binary persistence, multi-version delta + RYOW overlays, lock-free `GraphReadView`, and all 10 memory-governed cooperative graph algorithms — ready for Stage 2 (`GraphIndexManager`) and Stages 3–4 (SQL functions) to wire directly on top without touching core storage or algorithms.

**Architecture:** `src/graph_index/` is designed as a pure, storage-agnostic, layered graph engine inside `rocksql_execution` with a strict compile firewall (Rule 3j). Three architectural seams ensure long-term extensibility (including future ISO SQL/PGQ `MATCH` pattern matching, edge properties, or parallel analytics):
1. **Canonical Two-Layer Key Representation**: Reuses RockSQL's existing `PgUuid` and `Value` directly; `GraphSegmentBuilder` assigns dense `uint32_t vid` in canonical ascending external-key order (`CompareGraphNodeKeys`), making clean CSR slices naturally sorted by SQL `node_id` for O(1) degree and zero-allocation two-pointer set intersection.
2. **Lock-Free Snapshot + Single Read Seam (`GraphReadView`)**: Immutable `GraphSegment`, `GraphTombstoneMap`, cached `GraphDeltaSnapshot`, and transaction-scoped `GraphRyowOverlay` are unified behind `GraphReadView` with pre-resolved integer `GraphLabelFilter` and layer-tagged label IDs (`0` string work in traversal hot loops). Every algorithm talks exclusively to `GraphReadView`.
3. **Memory-Governed, Cooperative Execution (`GraphExecContext`)**: All algorithm scratch buffers reserve memory through Stage 0's `OperatorMemoryPool` (`53200 OUT_OF_MEMORY`), obey `max_hops` / `max_visited_nodes` / `materialize_path` column pruning, poll `cancel_flag` (`57014`), and yield cooperatively via `QueryExecutionBudget::OnBatchCheckpoint`.

**Tech Stack:** C++20, `ankerl::unordered_dense`, `xxhash` (`XXH3_64bits`), `atomic_file` (`WriteFileAtomically`, `ReadEntireFile`), `OperatorMemoryPool` / `TrackedReservation`, `QueryExecutionBudget`, GoogleTest (`rocksql_execution_tests`).

**Spec:** [docs/superpowers/specs/2026-12-15-native-graph-csr-index-design.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-12-15-native-graph-csr-index-design.md)

## Global Constraints

- **Compile-firewall Rule 3j (`scripts/check_layer_deps.py`)**: `src/graph_index/` is the 19th logical module inside `rocksql_execution` (`0` SCC cycles). Allowed deps in Stage 1: `common/`, `runtime/`. Allowed deps overall: `common/`, `runtime/`, `storage/{storage_access,key_codec}.hpp`, `txn/{change_stream,txn_manager}.hpp`, `catalog/`. Forbidden deps: `columnar/`, `vector_index/`, `text_index/`, `execution/`, `optimizer/`, `parser/`, `binder/`, `ddl/`, `server/`, `storage/rocks_engine.hpp`, `<rocksdb/...>`, `<asio/...>`, `<google/protobuf/...>`, `*.pb.h`. Equally, `columnar/`, `vector_index/`, `text_index/`, `parser/`, `binder/`, `rocksql_storage_txn_tests`, and `sidecar_scan_helper` must have zero `graph_index/` includes.
- **Zero parallel redundant types/utilities**: Reuse `PgUuid` (`common/types/type.hpp`), `Value` (`common/types/value.hpp`), `atomic_file` (`common/base/atomic_file.hpp`), `OperatorMemoryPool` / `TrackedReservation` (`runtime/memory_pool.hpp`), and `QueryExecutionBudget` (`runtime/workload_budget.hpp`). Never introduce Protobuf or raw POSIX file I/O in `src/graph_index/`.
- **Zero unbounded heap allocations**: Graph traversals and algorithms must track scratch buffers via `TrackedReservation` on `GraphExecContext::memory_pool`, returning `SqlState::OUT_OF_MEMORY` (`53200`) on breach and releasing 100% of bytes on return/error.
- **Code style & hygiene**: Google C++20 (`cmake --build build --target format-check` clean), logical blank lines, detailed comments on invariants and binary layouts, `< 2,500` LOC per `.cpp` TU, no `dynamic_cast`, no phase/stage numbers in commit messages or test names.

## Review Focus

1. **Corrupted, truncated, or count-tampered `.graph` / `manifest.bin` files**: Header counts claiming gigabytes on a small file or any single bit flip in header/payload/trailer must return `SqlState::INTERNAL_ERROR` before allocating section buffers (pinned in Task 3).
2. **Multi-version `UPDATE` + checkpoint compaction + RYOW on the same `logical_pk`**: Older `REPEATABLE READ` snapshots (`read_ts < update_ts`) must observe the pre-update edge, newer snapshots (`read_ts >= update_ts`) must observe the post-update edge, and an uncommitted RYOW `DELETE`/`UPDATE` must suppress only the visible version without corrupting historical snapshots (pinned in Task 4 & Task 5).
3. **Self-loops `(u, u)` and parallel edges `(u, v)` across directed (`OUT`/`IN`/`BOTH`) and undirected graphs**: Self-loops must be emitted/counted once (never doubled in undirected CSR or directed `BOTH`), parallel edges must be preserved in `GraphNeighbors`, take minimum weight (then lexicographically smallest label) in `GraphBfs`/`GraphShortestPath`, and deduplicate to distinct sets in `GraphCommonNeighbors`/`GraphJaccard` so `Jaccard ∈ [0.0, 1.0]` (pinned in Task 2, Task 5, & Task 6).
4. **Pointer stability under `TEXT` dictionary growth & orphan vertex elimination**: Appending thousands of `TEXT` nodes to a mutable `GraphNodeDict` must never invalidate `std::string_view` map keys, and deleting all edges of a vertex followed by compaction (or live query) must exclude orphaned vertices from `GraphPageRank` and `GraphWcc` (pinned in Task 1, Task 4, & Task 6).
5. **Resource governance, invalid weights, and cancellation**: Exceeding `work_mem` or `max_visited_nodes` must return `SqlState::OUT_OF_MEMORY` (`53200`) with zero leaked pool bytes; negative edge weight in `GraphDijkstra` or non-positive weight (`<= 0.0`) in weighted `GraphPageRank` or out-of-range parameters must return `SqlState::INVALID_PARAMETER_VALUE` (`22023`); setting `cancel_flag = true` must abort with `SqlState::QUERY_CANCELED` (`57014`) (pinned in Task 6).

---

## File Map

| File | Responsibility |
| :--- | :--- |
| `src/common/base/index_enums.hpp` (Modify) | `GraphNodeKeyKind`, `GraphDirection`, constexpr name & case-insensitive parse helpers |
| `src/graph_index/graph_types.hpp` (Create) | Core IDs (`GraphVid`, `GraphEdgeId`, `GraphLabelId`), `GraphNodeKeyView`/`GraphNodeKey`, canonical comparator, `Value` bridge, `GraphSchemaConfig`, `GraphEdgeInput`, `GraphTraversalCounters`, `GraphExecContext` |
| `src/graph_index/graph_node_dict.{hpp,cpp}` (Create) | Unified bidirectional `GraphNodeDict` (`INT64`/`UUID`/`TEXT`, immutable contiguous arena + pointer-stable appendable mode) & `GraphLabelDict` (`0 = NULL`) |
| `src/graph_index/graph_segment.{hpp,cpp}` (Create) | Immutable CSR/CSC `GraphSegment`, `GraphSegmentBuilder`, and `CompactGraphSegment` |
| `src/graph_index/graph_format.{hpp,cpp}` (Create) | Little-endian `seg_<gen>.graph` (104B header + 5 offset-indexed sections + 8B XXH3-64) and `manifest.bin` (96B + XXH3-64) via `atomic_file` |
| `src/graph_index/graph_delta_store.{hpp,cpp}` (Create) | Multi-version `GraphDeltaStore`, `GraphTombstoneMap`, lock-free cached `GraphDeltaSnapshot`, and `GraphRyowOverlay` |
| `src/graph_index/graph_read_view.{hpp,cpp}` (Create) | Lock-free unified `GraphReadView` merging base segment, tombstones, delta snapshot, and RYOW overlay with integer `GraphLabelFilter` and clean-CSR fast paths |
| `src/graph_index/graph_algorithms.hpp` (Create) | Public result structs & declarations for all 10 graph operations |
| `src/graph_index/graph_traversal.cpp` (Create) | `GraphDegree`, `GraphNeighbors`, `GraphBfs`, `GraphShortestPath`, `GraphDijkstra`, `GraphReachable` |
| `src/graph_index/graph_analytics.cpp` (Create) | `GraphPageRank`, `GraphWcc`, `GraphCommonNeighbors`, `GraphJaccard` |
| `CMakeLists.txt` (Modify) | Register `src/graph_index/*.cpp` in `rocksql_execution` and unit test files in `rocksql_execution_tests` |
| `scripts/check_layer_deps.py` (Modify) | Register `"graph_index"` module and enforce compile-firewall Rule 3j |
| `tests/unit/graph_csr_test.cpp` (Create) | Unit tests for dictionaries, CSR/CSC segments, binary persistence, delta/RYOW/compaction, and `GraphReadView` |
| `tests/unit/graph_algorithms_test.cpp` (Create) | Unit tests for all 10 graph algorithms, MVCC/RYOW parity, memory caps, cancellation, and edge cases |

---

### Task 1: Graph Core Types, Bidirectional Dictionaries & Compile-Firewall Rule 3j

**Files:**
- Modify: `src/common/base/index_enums.hpp:230-250`
- Create: `src/graph_index/graph_types.hpp`
- Create: `src/graph_index/graph_node_dict.hpp`
- Create: `src/graph_index/graph_node_dict.cpp`
- Modify: `CMakeLists.txt:345-350, 660-666`
- Modify: `scripts/check_layer_deps.py:24-45, 110-160, 2415-2428, 2509-2595, 2765-2780, 2955-2965`
- Test: `tests/unit/graph_csr_test.cpp`

**Interfaces:**
- Consumes: `PgUuid` / `ComparePgUuid` (`common/types/type.hpp`), `Value` (`common/types/value.hpp`), `Status` / `Result` (`common/base/status.hpp`), `OperatorMemoryPool` (`runtime/memory_pool.hpp`), `QueryExecutionBudget` (`runtime/workload_budget.hpp`).
- Produces:
  - In `src/common/base/index_enums.hpp`:
    - `enum class GraphNodeKeyKind : uint8_t { INT64 = 0, UUID = 1, TEXT = 2 };`
    - `GraphNodeKeyKindName(GraphNodeKeyKind) noexcept -> std::string_view`
    - `enum class GraphDirection : uint8_t { OUT = 0, IN = 1, BOTH = 2 };`
    - `GraphDirectionName(GraphDirection) noexcept -> std::string_view`
    - `ParseGraphDirection(std::string_view, GraphDirection* out) noexcept -> bool` (case-insensitive `"out"`, `"in"`, `"both"`)
  - In `src/graph_index/graph_types.hpp`:
    - `using GraphVid = uint32_t; inline constexpr GraphVid kInvalidGraphVid = std::numeric_limits<uint32_t>::max();`
    - `using GraphEdgeId = uint32_t; using GraphLabelId = uint32_t; inline constexpr GraphLabelId kNullGraphLabelId = 0;`
    - `struct GraphNodeKeyView` (`std::variant<int64_t, PgUuid, std::string_view>` + `kind()` + `operator==`) and `struct GraphNodeKey` (`std::variant<int64_t, PgUuid, std::string>` + `AsView()` + `kind()` + `operator==`)
    - `CompareGraphNodeKeys(GraphNodeKeyView a, GraphNodeKeyView b) noexcept -> int`
    - `GraphNodeKeyToSqlValue(GraphNodeKeyView) -> Value`, `GraphNodeKeyFromSqlValue(const Value&, GraphNodeKeyKind) -> Result<GraphNodeKey>`
    - `struct GraphSchemaConfig { GraphNodeKeyKind key_kind = GraphNodeKeyKind::INT64; bool directed = true; bool has_weights = false; bool has_labels = false; bool operator==(const GraphSchemaConfig&) const = default; };`
    - `struct GraphEdgeInput { std::string logical_pk; GraphNodeKey src; GraphNodeKey dst; double weight = 1.0; std::optional<std::string> label; uint64_t create_ts = 0; uint64_t delete_ts = std::numeric_limits<uint64_t>::max(); };`
    - `struct GraphTraversalCounters { uint64_t visited_nodes = 0; uint64_t expanded_edges = 0; uint64_t csr_hits = 0; uint64_t delta_hits = 0; uint64_t ryow_edges = 0; };`
    - `struct GraphExecContext { OperatorMemoryPool* memory_pool = nullptr; QueryExecutionBudget* budget = nullptr; const std::atomic<bool>* cancel_flag = nullptr; uint32_t max_hops_limit = 32; uint64_t max_visited_nodes = 1'000'000; bool materialize_path = true; GraphTraversalCounters* counters = nullptr; };`
  - In `src/graph_index/graph_node_dict.hpp`:
    - `class GraphNodeDict`:
      - `explicit GraphNodeDict(GraphNodeKeyKind kind, GraphVid base_vid_offset = 0)`
      - `static GraphNodeDict BuildImmutableSorted(GraphNodeKeyKind kind, std::vector<GraphNodeKey> keys)` (deduplicates, sorts by `CompareGraphNodeKeys`, builds contiguous arena + forward map)
      - `static Result<GraphNodeDict> FromImmutableArrays(...)` (for binary segment deserialization)
      - `Result<GraphVid> GetOrInsert(GraphNodeKeyView key)` (pointer-stable appendable mode; rejects `UINT32_MAX` overflow with `INTERNAL_ERROR`)
      - `std::optional<GraphVid> Find(GraphNodeKeyView key) const noexcept`
      - `GraphNodeKeyView Resolve(GraphVid vid) const noexcept`
      - `uint32_t size() const noexcept`, `GraphVid base_vid_offset() const noexcept`, `GraphNodeKeyKind key_kind() const noexcept`, `bool is_immutable() const noexcept`, `uint64_t EstimatedMemoryBytes() const noexcept`
      - Raw contiguous accessors for `graph_format`: `int64_keys()`, `uuid_keys()`, `text_offsets()`, `text_arena()`
    - `class GraphLabelDict`:
      - `0 = kNullGraphLabelId`; `1 .. size()` are non-NULL UTF-8 labels
      - `Result<GraphLabelId> GetOrInsert(std::string_view label)`
      - `std::optional<GraphLabelId> Find(std::string_view label) const noexcept`
      - `std::optional<std::string_view> LabelOf(GraphLabelId id) const noexcept`
      - `static GraphLabelDict BuildImmutableSorted(std::vector<std::string> labels)`
      - `uint32_t size() const noexcept`, `uint64_t EstimatedMemoryBytes() const noexcept`, `text_offsets()`, `text_arena()`

- [ ] **Step 1: Write failing unit tests in `tests/unit/graph_csr_test.cpp`**

Add tests:
- `GraphCsrTest.EnumsAndNodeKeyCanonicalOrdering`: verifies `ParseGraphDirection` (`"OUT"`, `"in"`, `"Both"`, rejects `"invalid"`), `CompareGraphNodeKeys` across `INT64` (including `INT64_MIN`/`INT64_MAX`), `UUID` (unsigned big-endian `PgUuid`), and `TEXT`, plus `GraphNodeKeyFromSqlValue` widening `INT4` -> `INT64` and rejecting `NULL` or mismatched `TypeId` (`0A000` / `22023`).
- `GraphCsrTest.NodeDictImmutableAndMutableTextPointerStability`: builds sorted immutable `GraphNodeDict` for `INT64`, `UUID`, and `TEXT`, verifying `Find`/`Resolve` round-trip and ascending `vid` order; then inserts 10,000 distinct long `TEXT` keys into a mutable `GraphNodeDict` with `base_vid_offset = 100`, asserting every prior key remains resolvable by `Find` and `Resolve` with zero pointer invalidation and `EstimatedMemoryBytes() > 0`.
- `GraphCsrTest.LabelDictNullSentinelAndRoundTrip`: verifies `LabelOf(kNullGraphLabelId) == std::nullopt`, `GetOrInsert` assigns `1..N`, deduplicates repeats, and `BuildImmutableSorted` preserves lookup parity.

- [ ] **Step 2: Register files in `CMakeLists.txt` and compile-firewall Rule 3j in `scripts/check_layer_deps.py`, then verify RED**

Add `src/graph_index/graph_node_dict.cpp` to `rocksql_execution`, `tests/unit/graph_csr_test.cpp` to `rocksql_execution_tests`, and add `"graph_index"` + Rule 3j (`check_graph_index_firewall`) to `scripts/check_layer_deps.py`.
Run: `cmake --build build --target rocksql_execution_tests -j`
Expected: FAIL (missing `graph_types.hpp` / `graph_node_dict.hpp`).

- [ ] **Step 3: Implement `index_enums.hpp` additions, `graph_types.hpp`, and `graph_node_dict.{hpp,cpp}`**

Implementation notes:
- Use `std::deque<std::string>` for mutable `TEXT` storage in `GraphNodeDict` and `GraphLabelDict` (pointer-stable `std::string_view` keys across arbitrary growth).
- Use `ankerl::unordered_dense::map` with transparent `XXH3_64bits` hashers (`TransparentStrHash`, `PgUuidHash`) so lookups never allocate `std::string`.
- Enforce `base_vid_offset_ + size() < kInvalidGraphVid` on insertion.

- [ ] **Step 4: Build, run tests, and check firewall**

Run:
- `cmake --build build --target rocksql_execution_tests -j`
- `./build/rocksql_execution_tests --gtest_filter="GraphCsrTest.*"`
- `python3 scripts/check_layer_deps.py`
Expected: All 3 `GraphCsrTest.*` PASS; `check_layer_deps.py` prints `[OK] Graph index engine firewall (Rule 3j) enforced` and `0` SCC cycles.

- [ ] **Step 5: Commit**

```bash
git add src/common/base/index_enums.hpp src/graph_index/graph_types.hpp \
        src/graph_index/graph_node_dict.hpp src/graph_index/graph_node_dict.cpp \
        CMakeLists.txt scripts/check_layer_deps.py tests/unit/graph_csr_test.cpp
git commit -m "feat(graph_index): add graph core types, node/label dicts, and firewall rule"
```

---

### Task 2: Immutable CSR/CSC `GraphSegment` & `GraphSegmentBuilder`

**Files:**
- Create: `src/graph_index/graph_segment.hpp`
- Create: `src/graph_index/graph_segment.cpp`
- Modify: `CMakeLists.txt` (add `src/graph_index/graph_segment.cpp`)
- Test: `tests/unit/graph_csr_test.cpp`

**Interfaces:**
- Consumes: `graph_types.hpp`, `graph_node_dict.hpp`.
- Produces:
  - `class GraphSegment`:
    - Metadata: `const GraphSchemaConfig& schema() const noexcept`, `uint32_t num_nodes() const noexcept`, `uint32_t num_edges() const noexcept`, `uint64_t num_fwd_entries() const noexcept`, `uint32_t num_labels() const noexcept`, `uint64_t live_edge_count() const noexcept`, `uint64_t deleted_edge_count() const noexcept`, `bool all_edges_always_live() const noexcept`, `uint64_t max_create_ts() const noexcept`, `uint64_t EstimatedMemoryBytes() const noexcept`.
    - Dictionaries: `const GraphNodeDict& node_dict() const noexcept`, `const GraphLabelDict& label_dict() const noexcept`.
    - CSR / CSC contiguous slices: `out_offsets()`, `out_dst_vids()`, `out_edge_ids()`, `out_weights()`, `out_label_ids()`, `in_offsets()`, `in_src_vids()`, `in_edge_ids()`, `in_weights()`, `in_label_ids()` (all returning `std::span<const T>`).
    - Logical edge MVCC & PK: `edge_create_ts()`, `edge_delete_ts()`, `pk_offsets()`, `pk_arena()`, `LogicalPkOf(GraphEdgeId) const noexcept -> std::string_view`, `FindLiveEdgeByPk(std::string_view pk) const noexcept -> std::optional<GraphEdgeId>`, `ForEachEdgeByPk(std::string_view pk, Fn&& fn) const` (visits both `live_pk_to_edge_id_` and sparse `historical_pk_to_edge_ids_`).
    - Builder factory / deserialization factory: `static Result<GraphSegment> FromRawParts(...)` (validates monotonic offsets, bounds, and rebuilds PK lookup maps).
  - `class GraphSegmentBuilder`:
    - `explicit GraphSegmentBuilder(GraphSchemaConfig schema)`
    - `Status AddEdge(GraphEdgeInput edge)` (validates `src`/`dst` match `schema.key_kind`; normalizes `std::isnan(weight)` -> `1.0`; if `!schema.has_weights`, stores implicit `1.0`; if `!schema.has_labels`, ignores label)
    - `Result<GraphSegment> Build()` (assigns canonical ascending `vid`, builds CSR + optional CSC sorted by `(neighbor_vid, edge_id)`, emits 1 entry for undirected self-loop `(u, u)` and 2 symmetric entries for undirected `u != v`, computes `live_edge_count`, `deleted_edge_count`, `max_create_ts`, and `EstimatedMemoryBytes()`).

- [ ] **Step 1: Write failing unit tests in `tests/unit/graph_csr_test.cpp`**

Add tests:
- `GraphCsrTest.SegmentBuilderDirectedCsrCscParallelAndMultiVersionPk`: builds a directed weighted labeled `INT64` segment with parallel edges `(10 -> 20)` having distinct PKs (`e1` weight `2.5` label `"A"`, `e2` weight `NaN` -> normalized `1.0` label `NULL`), a historical updated version of `e1` (`delete_ts = 50`), and verifies canonical sorted `vid`s, CSR `out_*` and CSC `in_*` slice sorting by `(neighbor_vid, edge_id)`, `FindLiveEdgeByPk`, `ForEachEdgeByPk` returning both versions of `e1`, and `EstimatedMemoryBytes() > 0`.
- `GraphCsrTest.SegmentBuilderUndirectedSymmetryAndSingleSelfLoop`: builds an undirected `TEXT` segment with `("b", "a")` and self-loop `("a", "a")`, verifying `in_offsets().empty()`, `num_edges() == 2`, `num_fwd_entries() == 3` (`a->a`, `a->b`, `b->a`), and self-loop appears strictly once in `a`'s CSR slice.

- [ ] **Step 2: Run build to verify RED**

Run: `cmake --build build --target rocksql_execution_tests -j`
Expected: FAIL (missing `graph_segment.hpp`).

- [ ] **Step 3: Implement `src/graph_index/graph_segment.{hpp,cpp}`**

Implementation notes:
- Keep `live_pk_to_edge_id_` (`ankerl::unordered_dense::map<std::string_view, GraphEdgeId>`) for live edges (`delete_ts == UINT64_MAX`) and a sparse `historical_pk_to_edge_ids_` map (empty when zero deleted versions exist) so `ForEachEdgeByPk` is O(1) and zero-overhead in the common case.
- Compute `out_offsets` / `in_offsets` via prefix sums + two-pass scatter, then sort each vertex's slice `[start, end)` in-place by `(neighbor_vid, edge_id)` (preserving parallel arrays `dst_vids`, `edge_ids`, `weights`, `label_ids` via a small index permutation or tuple sort).

- [ ] **Step 4: Build & run tests**

Run:
- `cmake --build build --target rocksql_execution_tests -j`
- `./build/rocksql_execution_tests --gtest_filter="GraphCsrTest.*"`
- `python3 scripts/check_layer_deps.py`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/graph_index/graph_segment.hpp src/graph_index/graph_segment.cpp \
        CMakeLists.txt tests/unit/graph_csr_test.cpp
git commit -m "feat(graph_index): add immutable CSR/CSC GraphSegment and builder"
```

---

### Task 3: Versioned Binary Codec & Manifest Persistence (`graph_format.{hpp,cpp}`)

**Files:**
- Create: `src/graph_index/graph_format.hpp`
- Create: `src/graph_index/graph_format.cpp`
- Modify: `CMakeLists.txt` (add `src/graph_index/graph_format.cpp`)
- Test: `tests/unit/graph_csr_test.cpp`

**Interfaces:**
- Consumes: `atomic_file.hpp` (`WriteFileAtomically`, `ReadEntireFile`), `graph_segment.hpp`, `<xxhash.h>`.
- Produces:
  - `struct GraphIndexManifest`:
    - `uint64_t artifact_id = 0`, `uint64_t active_gen = 0`, `uint64_t applied_ts = 0`, `uint64_t durable_applied_ts = 0`, `uint64_t min_visible_snapshot_ts = 0`, `uint64_t node_count = 0`, `uint64_t live_edge_count = 0`, `uint64_t deleted_edge_count = 0`, `GraphSchemaConfig schema{};`, `operator==`.
  - `struct LoadedGraphSnapshot { GraphSegment segment; uint64_t artifact_id = 0; uint64_t applied_ts = 0; };`
  - `namespace graph_format`:
    - `kSegmentHeaderBytes = 104`, `kSegmentFooterBytes = 8`, `kManifestBytes = 96`, `kSegmentFormatVersion = 1`, `kManifestFormatVersion = 1`.
    - `SegmentFilePath(artifact_dir, gen) -> fs::path` (`<artifact_dir>/seg_<gen>.graph`)
    - `ManifestFilePath(artifact_dir) -> fs::path` (`<artifact_dir>/manifest.bin`)
    - `SaveSegmentToFile(dest_path, segment, artifact_id, applied_ts) -> Status`
    - `LoadSegmentFromFile(path) -> Result<LoadedGraphSnapshot>`
    - `SaveManifest(artifact_dir, manifest) -> Status`
    - `LoadManifest(artifact_dir) -> Result<GraphIndexManifest>`

- [ ] **Step 1: Write failing unit tests in `tests/unit/graph_csr_test.cpp`**

Add tests:
- `GraphCsrTest.FormatRoundTripAllKeyKindsAndManifest`: saves and reloads `.graph` segments for all 3 key kinds (`INT64` directed weighted+labeled, `UUID` undirected unweighted+unlabeled, `TEXT` directed unweighted+labeled + empty 0-node/0-edge segment), verifying bit-exact preservation of schema, CSR/CSC slices, weights, labels, MVCC timestamps, and logical PKs, plus `SaveManifest`/`LoadManifest` round-trip.
- `GraphCsrTest.FormatRejectsCorruptionTruncationAndTamperedCounts`: takes a valid `.graph` and `manifest.bin`, tests (a) single bit-flip in payload, (b) single bit-flip in XXH3-64 trailer, (c) truncated file, (d) bad magic/version, and (e) tampered `num_nodes = 0xFFFFFFFF` with recomputed checksum — asserting EVERY case returns `SqlState::INTERNAL_ERROR` cleanly without OOM or crash.

- [ ] **Step 2: Run build to verify RED**

Run: `cmake --build build --target rocksql_execution_tests -j`
Expected: FAIL (missing `graph_format.hpp`).

- [ ] **Step 3: Implement `src/graph_index/graph_format.{hpp,cpp}`**

Implementation notes:
- Explicit little-endian encode/decode helpers (`WriteU32LE`, `WriteU64LE`, `WriteF64LE`, `ReadU32LE`, ...) with zero unaligned UB (via `std::memcpy`).
- On `LoadSegmentFromFile`:
  1. Read full file via `atomic_file::ReadEntireFile`.
  2. Check `bytes.size() >= kSegmentHeaderBytes + kSegmentFooterBytes`.
  3. Verify XXH3-64 trailer over `[0 .. size - 8)` **first**.
  4. Parse header magic `"RSQLGRPH"`, version `== 1`, reserved flags `== 0`, valid `key_kind`, and `section_offsets[0..4]` monotonically within `[kSegmentHeaderBytes .. payload_end]`.
  5. Validate every section's exact required byte length against `[section_offsets[i], next_offset)` using overflow-safe arithmetic **before** allocating any vector!
  6. Construct via `GraphSegment::FromRawParts(...)`.

- [ ] **Step 4: Build & run tests**

Run:
- `cmake --build build --target rocksql_execution_tests -j`
- `./build/rocksql_execution_tests --gtest_filter="GraphCsrTest.*"`
- `python3 scripts/check_layer_deps.py`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/graph_index/graph_format.hpp src/graph_index/graph_format.cpp \
        CMakeLists.txt tests/unit/graph_csr_test.cpp
git commit -m "feat(graph_index): add checksummed binary .graph segment and manifest codec"
```

---

### Task 4: Multi-Version `GraphDeltaStore`, `GraphRyowOverlay`, & Compaction

**Files:**
- Create: `src/graph_index/graph_delta_store.hpp`
- Create: `src/graph_index/graph_delta_store.cpp`
- Modify: `src/graph_index/graph_segment.hpp` & `.cpp` (add `CompactGraphSegment`)
- Modify: `CMakeLists.txt` (add `src/graph_index/graph_delta_store.cpp`)
- Test: `tests/unit/graph_csr_test.cpp`

**Interfaces:**
- Consumes: `graph_types.hpp`, `graph_node_dict.hpp`, `graph_segment.hpp`.
- Produces:
  - `struct GraphDeltaAdjEntry { GraphVid neighbor = kInvalidGraphVid; uint32_t delta_edge_idx = 0; double weight = 1.0; GraphLabelId label_id = kNullGraphLabelId; uint64_t create_ts = 0; uint64_t delete_ts = std::numeric_limits<uint64_t>::max(); };`
  - `using GraphTombstoneMap = ankerl::unordered_dense::map<GraphEdgeId, uint64_t>;` (maps base segment `GraphEdgeId` -> post-checkpoint `delete_ts`)
  - `struct GraphDeltaSnapshot` (immutable, lock-free shared snapshot):
    - `GraphNodeDict extra_nodes` (base offset = `base_node_count`)
    - `GraphLabelDict extra_labels`
    - `std::vector<GraphDeltaEdgeMeta> edges` (`logical_pk`, `src_vid`, `dst_vid`, `weight`, `label_id`, `create_ts`, `delete_ts`)
    - `ankerl::unordered_dense::map<GraphVid, std::vector<GraphDeltaAdjEntry>> out_adj`
    - `ankerl::unordered_dense::map<GraphVid, std::vector<GraphDeltaAdjEntry>> in_adj` (populated only when `directed == true`)
    - `uint64_t version = 0`, `bool empty() const noexcept`, `uint64_t EstimatedMemoryBytes() const noexcept`
  - `class GraphDeltaStore`:
    - `explicit GraphDeltaStore(GraphSchemaConfig schema, const GraphSegment* base_segment)`
    - `Status ApplyPut(std::string_view logical_pk, uint64_t commit_ts, GraphNodeKeyView src, GraphNodeKeyView dst, double weight, std::optional<std::string_view> label)` (updates previous live version's `delete_ts = commit_ts` in base tombstones or delta chain; deduplicates identical `commit_ts` idempotently; appends new edge)
    - `Status ApplyDelete(std::string_view logical_pk, uint64_t commit_ts)` (marks base segment tombstone or delta chain `delete_ts = commit_ts` idempotently)
    - `std::shared_ptr<const GraphDeltaSnapshot> BuildSnapshot() const` (cached while `version_` unchanged)
    - `std::shared_ptr<const GraphTombstoneMap> BuildTombstoneSnapshot() const` (cached while `tombstone_version_` unchanged)
    - `void PruneAtOrBelow(uint64_t compact_ts, const GraphSegment* new_base_segment)` (re-anchors remaining `commit_ts > compact_ts` delta mutations onto `new_base_segment`)
    - `size_t MutationCount() const noexcept`, `size_t TombstoneCount() const noexcept`, `uint64_t EstimatedMemoryBytes() const noexcept`
  - `class GraphRyowOverlay` (query/txn-scoped uncommitted overlay):
    - `explicit GraphRyowOverlay(GraphSchemaConfig schema, const GraphSegment* base_segment, const GraphDeltaSnapshot* delta_snapshot)`
    - `void SuppressPk(std::string_view logical_pk)` (records uncommitted `DELETE` or `UPDATE` pre-image)
    - `Status AddUncommittedEdge(std::string_view logical_pk, GraphNodeKeyView src, GraphNodeKeyView dst, double weight, std::optional<std::string_view> label)`
    - `bool IsBaseEdgeSuppressed(GraphEdgeId edge_id) const noexcept`, `bool IsDeltaEdgeSuppressed(uint32_t delta_edge_idx) const noexcept`, `bool IsPkSuppressed(std::string_view pk) const noexcept`
    - Accessors for `extra_nodes()`, `extra_labels()`, `out_adj()`, `in_adj()`, `empty()`, `EstimatedMemoryBytes()`
  - In `graph_segment.hpp`:
    - `Result<GraphSegment> CompactGraphSegment(const GraphSegment& base, const GraphTombstoneMap* base_tombstones, const GraphDeltaStore* delta, uint64_t compact_ts, uint64_t safe_gc_ts)`

- [ ] **Step 1: Write failing unit tests in `tests/unit/graph_csr_test.cpp`**

Add tests:
- `GraphCsrTest.DeltaStoreMultiVersionPutUpdateDeleteAndIdempotency`: starts from a base segment with edge `e1=(1->2)` at `ts=10`; applies `UPDATE` on `e1` to `(1->3)` at `ts=20`, retries `ts=20` idempotently, inserts `e2=(3->4)` (new node `4`) at `ts=30`, and deletes `e2` at `ts=40`. Verifies cached `BuildSnapshot()` pointer reuse when unmodified, tombstone map records `e1 -> delete_ts=20`, and delta edge entries carry exact `[create_ts, delete_ts)` intervals.
- `GraphCsrTest.CompactionPreservesActiveSnapshotHistoryAndPurgesOrphans`: compacts the above state twice: (a) with `compact_ts = 40, safe_gc_ts = 15` (retains `e1` old version `[10, 20)` and `e2` `[30, 40)` for active `RR` snapshot at `ts=15`), and (b) with `compact_ts = 40, safe_gc_ts = 40` (purges old `e1`, `e2`, and orphaned vertex `2` and `4` completely — `new_seg.num_nodes() == 2`, `live_edge_count() == 1`, `deleted_edge_count() == 0`).

- [ ] **Step 2: Run build to verify RED**

Run: `cmake --build build --target rocksql_execution_tests -j`
Expected: FAIL (missing `graph_delta_store.hpp`).

- [ ] **Step 3: Implement `src/graph_index/graph_delta_store.{hpp,cpp}` and `CompactGraphSegment`**

Implementation notes:
- `GraphDeltaStore` stores canonical `DeltaMutationRecord` entries keyed by `logical_pk` (with `create_ts`, `delete_ts`, external `GraphNodeKey` `src`/`dst`, `weight`, `label`) so `CompactGraphSegment` and `PruneAtOrBelow(..., new_base_segment)` can cleanly re-index surviving delta mutations against a newly compacted `GraphSegment`'s new `vid` numbering without losing a single mutation!
- `BuildSnapshot()` maps `src`/`dst` first against `base_segment_->node_dict()` (reusing existing base `vid`s) and allocates new `vid >= base_node_count` in `snapshot->extra_nodes` only for genuinely new nodes.
- `GraphRyowOverlay` resolves `SuppressPk(pk)` eagerly against both `base_segment` (via `ForEachEdgeByPk`) and `delta_snapshot` into compact suppressed edge-ID sets so inner-loop RYOW suppression checks are pure integer lookups!

- [ ] **Step 4: Build & run tests**

Run:
- `cmake --build build --target rocksql_execution_tests -j`
- `./build/rocksql_execution_tests --gtest_filter="GraphCsrTest.*"`
- `python3 scripts/check_layer_deps.py`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/graph_index/graph_delta_store.hpp src/graph_index/graph_delta_store.cpp \
        src/graph_index/graph_segment.hpp src/graph_index/graph_segment.cpp \
        CMakeLists.txt tests/unit/graph_csr_test.cpp
git commit -m "feat(graph_index): add multi-version GraphDeltaStore, RYOW overlay, and compaction"
```

---

### Task 5: Lock-Free Unified `GraphReadView`

**Files:**
- Create: `src/graph_index/graph_read_view.hpp`
- Create: `src/graph_index/graph_read_view.cpp`
- Modify: `CMakeLists.txt` (add `src/graph_index/graph_read_view.cpp`)
- Test: `tests/unit/graph_csr_test.cpp`

**Interfaces:**
- Consumes: `graph_types.hpp`, `graph_segment.hpp`, `graph_delta_store.hpp`.
- Produces:
  - `struct GraphLabelFilter`:
    - `bool active = false`
    - `std::optional<GraphLabelId> base_id`, `delta_id`, `ryow_id`
    - `bool matches_nothing() const noexcept` (`active && !base_id && !delta_id && !ryow_id`)
  - `struct GraphNeighborEdge { GraphVid neighbor = kInvalidGraphVid; double weight = 1.0; uint32_t raw_label_tag = 0; };`
    - Top 2 bits of `raw_label_tag` encode layer (`0 = base`, `1 = delta`, `2 = ryow`); lower 30 bits encode `GraphLabelId` (`0 = NULL`).
  - `class GraphReadView`:
    - Constructor pinning `std::shared_ptr<const GraphSegment> base_segment`, `std::shared_ptr<const GraphTombstoneMap> base_tombstones`, `std::shared_ptr<const GraphDeltaSnapshot> delta_snapshot`, `std::shared_ptr<const GraphRyowOverlay> ryow_overlay`, `uint64_t read_ts`.
    - `const GraphSchemaConfig& schema() const noexcept`
    - `uint64_t read_ts() const noexcept`
    - `uint32_t MaxVidExclusive() const noexcept` (`base_nodes + delta_nodes + ryow_nodes`)
    - `bool IsCleanDenseSegment() const noexcept` (`tombstones empty && delta empty && ryow empty && base_segment->all_edges_always_live() && base_segment->max_create_ts() <= read_ts_`)
    - `std::optional<GraphVid> LookupNode(GraphNodeKeyView key) const noexcept`
    - `GraphNodeKeyView ResolveNode(GraphVid vid) const noexcept`
    - `GraphLabelFilter PrepareLabelFilter(std::optional<std::string_view> label) const noexcept`
    - `std::optional<std::string_view> ResolveEdgeLabel(uint32_t raw_label_tag) const noexcept`
    - `std::span<const GraphVid> TryGetCleanCsrSlice(GraphVid u, GraphDirection dir) const noexcept` (valid only when `IsCleanDenseSegment() && (dir != GraphDirection::BOTH || !schema().directed)`)
    - `uint64_t Degree(GraphVid u, GraphDirection dir, const GraphLabelFilter& filter, GraphTraversalCounters* counters = nullptr) const noexcept`
    - `template <typename Fn> bool ForEachNeighbor(GraphVid u, GraphDirection dir, const GraphLabelFilter& filter, Fn&& fn, GraphTraversalCounters* counters = nullptr) const`
      - Invariants:
        - Undirected (`!schema().directed`): `OUT`, `IN`, `BOTH` all scan `out` once (zero double-counting).
        - Directed (`schema().directed`): `OUT` scans `out`; `IN` scans `in`; `BOTH` scans `out` then `in` while **skipping `in` self-loops (`neighbor == u`)** so self-loops are emitted strictly once.
        - Checks MVCC `[create_ts <= read_ts_ && read_ts_ < effective_delete_ts]` and RYOW suppression on every base/delta edge.
    - `template <typename Fn> bool ForEachLiveDirectedEdge(Fn&& fn, GraphTraversalCounters* counters = nullptr) const` (iterates every MVCC-visible, non-suppressed edge `(src_vid, dst_vid, weight, raw_label_tag)` across base + delta + ryow for global algorithms `PageRank` and `WCC`).

- [ ] **Step 1: Write failing unit tests in `tests/unit/graph_csr_test.cpp`**

Add tests:
- `GraphCsrTest.ReadViewMvccAndRyowVisibilityParity`: constructs base segment (`ts=10`), post-checkpoint `UPDATE`/`DELETE`/`INSERT` delta (`ts=20..30`), and RYOW overlay (uncommitted `DELETE` of a base edge + uncommitted `UPDATE` of a delta edge + uncommitted `INSERT` introducing a brand-new `TEXT` node). Asserts `GraphReadView` at `ts=15`, `ts=25`, `ts=35` (no RYOW), and `ts=35` (with RYOW) returns exact expected neighbor sets, weights, and labels, and `PrepareLabelFilter("NONEXISTENT").matches_nothing() == true`.
- `GraphCsrTest.ReadViewDirectedBothSelfLoopDeduplicationAndCleanFastPath`: verifies (a) on a clean dense segment `IsCleanDenseSegment() == true`, `TryGetCleanCsrSlice` returns exact sorted `GraphVid` span, and `Degree` is O(1); (b) on a directed graph with self-loop `(1, 1)` + edge `(1, 2)` + edge `(2, 1)`, `Degree(1, OUT) == 2`, `Degree(1, IN) == 2`, and `Degree(1, BOTH) == 3` (self-loop counted once!).

- [ ] **Step 2: Run build to verify RED**

Run: `cmake --build build --target rocksql_execution_tests -j`
Expected: FAIL (missing `graph_read_view.hpp`).

- [ ] **Step 3: Implement `src/graph_index/graph_read_view.{hpp,cpp}`**

Implementation notes:
- Keep `ForEachNeighbor` as an inline header template calling small private helpers so hot loops in `graph_traversal.cpp` and `graph_analytics.cpp` compile with zero indirect callback overhead.
- Account `csr_hits`, `delta_hits`, and `ryow_edges` when `counters != nullptr`.

- [ ] **Step 4: Build & run tests**

Run:
- `cmake --build build --target rocksql_execution_tests -j`
- `./build/rocksql_execution_tests --gtest_filter="GraphCsrTest.*"`
- `python3 scripts/check_layer_deps.py`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/graph_index/graph_read_view.hpp src/graph_index/graph_read_view.cpp \
        CMakeLists.txt tests/unit/graph_csr_test.cpp
git commit -m "feat(graph_index): add lock-free MVCC and RYOW GraphReadView"
```

---

### Task 6: Memory-Governed & Cooperative Graph Algorithms (All 10 Operations)

**Files:**
- Create: `src/graph_index/graph_algorithms.hpp`
- Create: `src/graph_index/graph_traversal.cpp`
- Create: `src/graph_index/graph_analytics.cpp`
- Modify: `CMakeLists.txt` (add `graph_traversal.cpp`, `graph_analytics.cpp` to `rocksql_execution`; add `tests/unit/graph_algorithms_test.cpp` to `rocksql_execution_tests`)
- Test: `tests/unit/graph_algorithms_test.cpp`

**Interfaces:**
- Consumes: `graph_read_view.hpp`, `OperatorMemoryPool` / `TrackedReservation` (`runtime/memory_pool.hpp`), `QueryExecutionBudget` (`runtime/workload_budget.hpp`).
- Produces in `src/graph_index/graph_algorithms.hpp`:
  - Result structs:
    - `GraphNeighborRow { GraphNodeKey node_id; std::optional<std::string> label; double weight = 1.0; }`
    - `GraphBfsRow { GraphNodeKey node_id; int32_t hop = 0; std::optional<GraphNodeKey> parent_id; std::vector<GraphNodeKey> path; double path_weight = 0.0; }` (`path` left empty when `ctx.materialize_path == false`)
    - `GraphPathStepRow { int32_t step = 0; GraphNodeKey node_id; std::optional<std::string> label; double weight = 0.0; }`
    - `GraphDijkstraStepRow { int32_t step = 0; GraphNodeKey node_id; std::optional<std::string> label; double edge_weight = 0.0; double cum_weight = 0.0; }`
    - `GraphPageRankRow { GraphNodeKey node_id; double score = 0.0; }`
    - `GraphWccRow { GraphNodeKey node_id; GraphNodeKey component_id; }`
  - Functions (all validating non-NULL `label` against `!view.schema().has_labels` -> `22023`):
    1. `Result<int64_t> GraphDegree(const GraphReadView& view, GraphNodeKeyView node_key, GraphDirection dir, std::optional<std::string_view> label, const GraphExecContext& ctx)`
    2. `Result<std::vector<GraphNeighborRow>> GraphNeighbors(const GraphReadView& view, GraphNodeKeyView node_key, GraphDirection dir, std::optional<std::string_view> label, const GraphExecContext& ctx)`
    3. `Result<std::vector<GraphBfsRow>> GraphBfs(const GraphReadView& view, GraphNodeKeyView start_key, int32_t max_hops, GraphDirection dir, std::optional<std::string_view> label, const GraphExecContext& ctx)`
    4. `Result<std::vector<GraphPathStepRow>> GraphShortestPath(const GraphReadView& view, GraphNodeKeyView src_key, GraphNodeKeyView dst_key, int32_t max_hops, GraphDirection dir, std::optional<std::string_view> label, const GraphExecContext& ctx)`
    5. `Result<std::vector<GraphDijkstraStepRow>> GraphDijkstra(const GraphReadView& view, GraphNodeKeyView src_key, GraphNodeKeyView dst_key, std::optional<double> max_weight, GraphDirection dir, std::optional<std::string_view> label, const GraphExecContext& ctx)`
    6. `Result<bool> GraphReachable(const GraphReadView& view, GraphNodeKeyView src_key, GraphNodeKeyView dst_key, int32_t max_hops, GraphDirection dir, std::optional<std::string_view> label, const GraphExecContext& ctx)`
    7. `Result<std::vector<GraphPageRankRow>> GraphPageRank(const GraphReadView& view, double damping, int32_t max_iters, double tolerance, bool weighted, const GraphExecContext& ctx)`
    8. `Result<std::vector<GraphWccRow>> GraphWcc(const GraphReadView& view, const GraphExecContext& ctx)`
    9. `Result<std::vector<GraphNodeKey>> GraphCommonNeighbors(const GraphReadView& view, GraphNodeKeyView key_a, GraphNodeKeyView key_b, GraphDirection dir, std::optional<std::string_view> label, const GraphExecContext& ctx)`
    10. `Result<double> GraphJaccard(const GraphReadView& view, GraphNodeKeyView key_a, GraphNodeKeyView key_b, GraphDirection dir, std::optional<std::string_view> label, const GraphExecContext& ctx)`

- [ ] **Step 1: Write failing unit tests in `tests/unit/graph_algorithms_test.cpp`**

Add tests:
- `GraphAlgorithmsTest.DegreeAndNeighborsDeterminismAndLabelValidation`: tests `GraphDegree` and `GraphNeighbors` across `OUT`/`IN`/`BOTH`, parallel edge preservation sorted by `(node_id, label, weight)`, unknown node (`0` / empty), and non-NULL `label` on unlabeled index -> `SqlState::INVALID_PARAMETER_VALUE`.
- `GraphAlgorithmsTest.BfsDeterministicTieBreakingAndPathPruning`: builds a diamond graph `1 -> {2, 3} -> 4` with parallel edges `(1->2)` weights `5.0` and `1.5`, asserts `(hop, node_id)` output order, `4`'s `parent_id == 2` (smallest canonical parent), `path_weight` uses min parallel edge `1.5`, `ctx.materialize_path = false` leaves `row.path.empty()`, unknown start returns 1 row `(start, 0, nullopt, {start}, 0.0)`, and `max_hops < 0` or `> ctx.max_hops_limit` -> `22023`.
- `GraphAlgorithmsTest.ShortestPathBidirectionalAndReachable`: tests directed `OUT`/`IN`/`BOTH` shortest path with parallel edges picking min weight then smallest label, `src == dst` (even for unknown node) returning 1 step `(0, src, nullopt, 0.0)` and `GraphReachable == true`, unreachable returning empty / `false`, and `max_hops` cutoff.
- `GraphAlgorithmsTest.DijkstraWeightsCutoffAndNegativeRejection`: tests shortest weighted path (`1->2->4` weight `3.0` beats `1->3->4` weight `5.0`), `max_weight` cutoff pruning, `max_weight < 0.0` -> `22023`, and negative edge weight encountered during traversal -> `22023`.
- `GraphAlgorithmsTest.PageRankUnweightedWeightedDanglingAndOrphanExclusion`: verifies (a) unweighted PageRank sums to `1.0` with dangling sink redistribution, (b) `weighted = true` shifts mass proportionally (`w / sum_out_w`) and rejects `w <= 0.0` with `22023`, (c) deleted/orphaned vertex with 0 live edges is excluded, (d) invalid `damping`/`max_iters`/`tolerance` -> `22023`.
- `GraphAlgorithmsTest.WccCommonNeighborsAndJaccard`: tests `GraphWcc` over directed edges treated undirected with canonical minimum external `UUID` / `TEXT` `component_id` (invariant to compaction), and `GraphCommonNeighbors` + `GraphJaccard` on both clean dense CSR fast path and delta+RYOW path with parallel edges deduplicated (`Jaccard ∈ [0.0, 1.0]`, unknown nodes -> `0.0`).
- `GraphAlgorithmsTest.MemoryCapMaxVisitedAndCancellationEnforcement`: constructs a 2,000-node grid graph and verifies (a) `OperatorMemoryPool` with tiny `work_mem = 4 KiB` triggers `SqlState::OUT_OF_MEMORY` with `root.QueryCurrentBytes() == 0` afterward, (b) `ctx.max_visited_nodes = 50` triggers `SqlState::OUT_OF_MEMORY`, and (c) `cancel_flag = true` triggers `SqlState::QUERY_CANCELED`.

- [ ] **Step 2: Run build to verify RED**

Run: `cmake --build build --target rocksql_execution_tests -j`
Expected: FAIL (missing `graph_algorithms.hpp`).

- [ ] **Step 3: Implement `graph_algorithms.hpp`, `graph_traversal.cpp`, and `graph_analytics.cpp`**

Implementation notes:
- Define a small internal helper in `graph_traversal.cpp` & `graph_analytics.cpp` for amortized cooperative checkpointing every `4096` edge expansions (`cancel_flag->load(relaxed)` -> `SqlState::QUERY_CANCELED`; `budget->OnBatchCheckpoint(...)`).
- Use `TrackedReservation res(ctx.memory_pool)` for all scratch vectors (`visited`, `dist`, `parent`, `queue`, `heap`, `rank`, `next_rank`, `dsu`, output buffers) via `ReserveOrOom(&res, bytes)` returning `SqlState::OUT_OF_MEMORY` before vector growth.
- For `GraphShortestPath` bidirectional BFS: expand from the smaller frontier (`fwd` along `dir`, `bwd` along `ReverseDir(dir)` where `OUT <-> IN`, `BOTH <-> BOTH`); upon intersection at level `d_fwd + d_bwd`, finish scanning the current smaller frontier level so we deterministically select the meeting vertex + minimum-weight/minimum-label connecting edges rather than an arbitrary first-hit edge.

- [ ] **Step 4: Format, build full project, and run full verification suite**

Run:
- `cmake --build build --target format && cmake --build build -j && cmake --build build --target format-check`
- `./build/rocksql_execution_tests --gtest_filter="GraphCsrTest.*:GraphAlgorithmsTest.*"`
- `python3 scripts/check_layer_deps.py`
- `ctest --test-dir build --output-on-failure -LE e2e -j`
Expected: 100% PASS across all unit/integration tests, `format-check`, and `check_layer_deps.py` (`0` SCCs, `0` violations).

- [ ] **Step 5: Commit**

```bash
git add src/graph_index/graph_algorithms.hpp src/graph_index/graph_traversal.cpp \
        src/graph_index/graph_analytics.cpp CMakeLists.txt \
        tests/unit/graph_algorithms_test.cpp
git commit -m "feat(graph_index): add memory-governed cooperative graph traversal and analytics algorithms"
```
