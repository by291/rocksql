# RockSQL Stage 2 Part 2B — Inline `USING gin` Inverted Index & JSONB Structural CBO Design Specification

- **Date:** 2026-12-16
- **Status:** Revised After Independent Builder Review (Ready for User Approval)
- **Parent Architecture Spec:** [2026-12-16-document-indexing-design.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-12-16-document-indexing-design.md)
- **Prerequisite Delivered:** Part 2A (`GENERATED ALWAYS AS STORED`, Expression & Partial B-Tree indexes, unified inline DML/DDL pipeline, `IndexStats`) at `018eff05`.

---

## 1. Goals, Non-Goals & Long-Term Extensibility

### 1.1 Goals
1. **Inline Transactional `USING gin` Indexes (`cf_index`)**:
   - Full MVCC snapshot isolation, Read-Your-Own-Writes (RYOW), `SAVEPOINT` / `ROLLBACK TO`, `SERIALIZABLE` SSI `SIRead` range-lock correctness, and atomic transactional `CREATE INDEX ... USING gin` / `ALTER TABLE` — zero asynchronous sidecar lag, zero catchup timeout, zero out-of-band crash recovery.
   - Plugs directly into Part 2A's unified `CompiledInlineIndex` + `src/execution/inline_index_eval.{hpp,cpp}` + `src/ddl/index_backfill.{hpp,cpp}` pipeline with zero duplicate DML/DDL orchestration.
   - Supports plain `JSONB` columns, **expression GIN indexes** (e.g., `CREATE INDEX ON docs USING gin ((doc->'tags'))`), and **partial GIN indexes** (e.g., `CREATE INDEX ON docs USING gin (doc) WHERE active = true`).
2. **PostgreSQL-Compatible Operator Classes (`GinOpClass`)**:
   - `jsonb_ops` (default): accelerates `@>`, `<@` (flipped), `?`, `?|`, and `?&`.
   - `jsonb_path_ops`: compact fixed-width 9-byte leaf-path hashes accelerating `@>` and `<@` (flipped) with ~3–5× smaller index footprint and sharper selectivity.
3. **Zero-Buffering Streaming Zig-Zag `Seek()` Execution**:
   - Adds monotonic forward-only `Seek(std::string_view)` across `SortedSpillFile::RunCursor` → `SpillMergeCursor` → `TxnWriteBuffer::Iterator` → `TxnIterator`.
   - Streams `AND` intersections via Leapfrog/Zig-Zag `Seek()` and `OR` unions via deduplicated min-heap merge in $O(M)$ memory (where $M$ is query term count, independent of posting-list cardinality), with batched `MultiGet` base-row fetches and mandatory vectorized `residual_filter` exact recheck.
   - Full prepared-statement (`$1`) support including transparent runtime fallback to streaming table scan when a parameter evaluates to a non-prunable value (e.g., `$1 = '{}'::jsonb` or `$1 = ARRAY[]::text[]` on `?&`).
4. **Compact JSONB Structural CBO Statistics (`JsonbColumnStats`)**:
   - Extends `ColumnStats` with a compact (`<= ~6 KiB`) per-column JSONB summary collected off-snapshot during `ANALYZE` / `AUTO-ANALYZE`, powering accurate selectivity estimates for `@>`, `<@`, `?`, `?|`, `?&`, and even **unindexed** `doc->>'k' = 'v'` / `doc['k'] = '"v"'` predicates, plus cost-based `GinIndexScan` vs `SeqScan` / `ColumnarScan` / B-Tree selection.

### 1.2 Explicit Non-Goals (Part 2B)
- `USING gin` on non-`JSONB` types (e.g., `T[]` `array_ops`, `tsvector`) — rejected cleanly with `SQLSTATE 42704`, while reserving `GinOpClassKind::ARRAY_OPS = 2` and keeping `GinQueryNode` + `PhysicalGinIndexScan` completely type-agnostic so future opclasses plug in with zero storage/execution rework.
- `CREATE INDEX ... USING gin` with `UNIQUE` (`0A000`), `DESC` (`0A000`), multi-column GIN (`(doc1, doc2)` — `0A000` in 2B; `max_key_columns = 1` per `IndexAmDescriptor`), `WITH (fastupdate = ...)` (`0A000`, since RocksDB LSM MemTable already provides native write buffering).
- SQL/JSON Path (`@?`, `@@`, `jsonb_path_query*`) — deferred to Stage 3; Stage 3 will compile `jsonpath` filter atoms directly into `GinQueryNode` without changing `cf_index` keys or `PhysicalGinIndexScan`.
- Parallel multi-worker `PhysicalGinIndexScan` — single-stream Zig-Zag `Seek()` + batched `MultiGet` is the Part 2B execution path (parallel sharding can layer cleanly onto PK-range split boundaries later if needed).

---

## 2. Catalog Metadata, `IndexAmDescriptor` & `pg_catalog`

### 2.1 Shared Enums (`src/common/base/index_enums.hpp`)
- Extend `IndexAccessMethod`:
  ```cpp
  enum class IndexAccessMethod : uint8_t {
    BTREE = 0,
    HNSW = 1,
    BM25 = 2,
    TRIGRAM = 3,
    GRAPH = 4,
    GIN = 5,
  };
  ```
- Add `GinOpClassKind`:
  ```cpp
  enum class GinOpClassKind : uint8_t {
    JSONB_OPS = 0,       // Default: @>, <@ (flipped), ?, ?|, ?&
    JSONB_PATH_OPS = 1,  // Compact leaf-path hashes: @>, <@ (flipped)
    // Reserved: ARRAY_OPS = 2
  };
  ```
- Update `IndexCatalogEntry` (`src/catalog/catalog_types.hpp`):
  - Add `[[nodiscard]] bool IsGin() const noexcept { return access_method == IndexAccessMethod::GIN; }` alongside `IsHnsw()` / `IsBm25()` / `IsTrigram()` / `IsGraph()`.
  - `IsInlineIndex()` returns `access_method == IndexAccessMethod::BTREE || access_method == IndexAccessMethod::GIN` (all inline `cf_index` transactional indexes).
  - `IsPlainBtree()` remains strictly `access_method == IndexAccessMethod::BTREE && !HasExpressions() && !HasPredicate()` — **every** legacy `IsPlainBtree()` guard audited in Part 2A (`UniqueKey`, `PointPlan`, `INLJ`, `OrderedAgg`, `FK` parent unique lookup, `PSP`, `InListRewrite`, `AdaptiveJoin`, `AqeSafetyGates`, and `can_use_unboxed_fast_path`) automatically excludes `GIN` with zero regression!

### 2.2 Open-Closed `GinIndexSpec` & Descriptor (`src/catalog/index_am.{hpp,cpp}`)
Strictly compliant with Rule 3f (zero concrete AM specs in `catalog_types.hpp`):
- `inline constexpr int64_t kIndexAmOidGin = 2742;` (canonical PostgreSQL `pg_am.oid = 2742`, cross-checked via `static_assert` against `kGinAmOid = 2742` in `src/catalog/pg_catalog_virtual.hpp` and `src/catalog/pg_catalog/static_tables.cpp`).
- Concrete `final` spec class in `src/catalog/index_am.hpp`:
  ```cpp
  struct GinIndexSpec final : public IndexAmSpec {
    static constexpr IndexAccessMethod kAccessMethod = IndexAccessMethod::GIN;

    GinOpClassKind opclass = GinOpClassKind::JSONB_OPS;

    GinIndexSpec() = default;
    explicit GinIndexSpec(GinOpClassKind op) noexcept : opclass(op) {}

    [[nodiscard]] IndexAccessMethod method() const noexcept override {
      return kAccessMethod;
    }

    [[nodiscard]] bool Equals(const IndexAmSpec& other) const noexcept override {
      if (other.method() != kAccessMethod) {
        return false;
      }
      return *this == static_cast<const GinIndexSpec&>(other);
    }

    [[nodiscard]] bool operator==(const GinIndexSpec& other) const noexcept {
      return opclass == other.opclass;
    }
  };
  ```
- Append 6th entry to `kIndexAmDescriptors` (`std::array<IndexAmDescriptor, 6>`):
  - `method = IndexAccessMethod::GIN`
  - `sql_name = "gin"`, `display_name = "GIN"`, `pg_am_oid = kIndexAmOidGin` (`2742`)
  - `sidecar_kind = std::nullopt` (`IsSidecarIndex() == false`)
  - `supports_unique = false`, `supports_ordering = false`, `supports_with_options = false`, `supports_opclass = true`
  - `min_key_columns = 1`, `max_key_columns = 1`
  - `format_key_column_suffix`: returns `"jsonb_path_ops"` when `opclass == JSONB_PATH_OPS`, `""` when default `JSONB_OPS` (exact PostgreSQL `pg_get_indexdef` output, e.g., `CREATE INDEX idx ON public.docs USING gin (doc jsonb_path_ops) WHERE (active = true)`).
  - `format_with_clause` / `format_reloptions`: empty.
- Note on `AllIndexAmDescriptors()` ordering: `kIndexAmDescriptors` is indexed directly by `static_cast<size_t>(am)` (`0..5`, OIDs `403, 600, 601, 602, 603, 2742`, still strictly ascending in `pg_am.oid` order!).

### 2.3 Backward-Compatible Protobuf (`src/catalog/proto/catalog.proto` & `src/catalog/catalog_codec.cpp`)
- `IndexAccessMethodPb`: add `INDEX_AM_GIN = 5;`.
- New message `GinIndexSpecPb`:
  ```protobuf
  message GinIndexSpecPb {
    uint32 opclass = 1;  // 0 = JSONB_OPS, 1 = JSONB_PATH_OPS
  }
  ```
- Attach `GinIndexSpecPb gin_spec = 15;` to `IndexCatalogEntryPb` (tag `15` was explicitly reserved in Part 2A; tags `16–18` are already used by `predicate_sql` / `predicate_ref_col_ids`).
- Validation on decode: reject unknown `opclass > 1` or missing `gin_spec` on `INDEX_AM_GIN` cleanly with `Status::Error(SqlState::INTERNAL_ERROR, ...)`.

### 2.4 Parser & Binder Validation (`src/parser/parse_ddl.cpp`, `src/binder/bind_ddl_index.cpp`)
- `src/parser/parse_ddl.cpp`:
  - Permit `"gin"` in the `ParseIndexStmt` access-method allowlist (`lines 1998-2008`), propagate `"gin"` into `out->access_method` (`lines 2064-2070`), and allow custom operator classes when `is_hnsw || is_gin` (`line 2137`), plus optional expression key and partial `WHERE` predicate.
- `src/binder/bind_ddl_index.cpp`:
  - Validate via `IndexAmDescriptor` flags (automatically rejects `UNIQUE`, `DESC`, `WITH (...)`, and `key_columns.size() != 1` with `0A000`).
  - Allow expression key and partial `WHERE` predicate on `GIN` (reusing Part 2A's `ValidateImmutableTableExpr` with `INDEX_KEY_EXPR` / `INDEX_PREDICATE`, enforcing `42P17` on volatile/stable/timezone-sensitive expressions!).
  - Verify key type `kc.KeyType(table).id == TypeId::JSONB`; reject any non-`JSONB` type with `SQLSTATE 42704` (`UNDEFINED_OBJECT`: *"data type ... has no default operator class for access method \"gin\""*).
  - Map opclass case-insensitively: `""` or `"jsonb_ops"` → `GinOpClassKind::JSONB_OPS`; `"jsonb_path_ops"` → `GinOpClassKind::JSONB_PATH_OPS`; anything else → `SQLSTATE 42704`.
  - Construct `req.am_spec = std::make_shared<GinIndexSpec>(opclass)`.
- `src/ddl/alter_table_columns.cpp`:
  - `ALTER COLUMN c TYPE new_type`: validate **both** plain-column and expression-key `GIN` indexes referencing `c` (currently `line 1427` skips `!kc.is_expression`!) — if the key column/expression no longer resolves to `TypeId::JSONB` after the type change, reject with `SQLSTATE 42704` / `42804` cleanly before rewriting.
- `src/catalog/catalog_ddl_table.cpp`:
  - Update `AppendTableAndIndexDeleteRanges` (`line 42`) from `if (!idx.IsBtree())` to `if (!idx.IsInlineIndex())` so `DROP TABLE` and `TRUNCATE` enqueue GIN `cf_index` ranges into `DeferredDropQueue` cleanly with zero leaked keys!

---

## 3. Extensible `GinOpClass` & Prefix-Free `cf_index` Key Wire Format

### 3.1 Module Placement (`src/common/types/jsonb_gin.{hpp,cpp}`)
Lives strictly inside `src/common/types/` (zero dependencies outside `common/base` + `common/types`, Rule 2c compliant; accessible from `storage/`, `execution/`, `execution/stats/`, `optimizer/`, `ddl/`, and unit-testable in `rocksql_storage_txn_tests`).

Also add `HashRawBytes128` / `HashBytes128` (`XXH3_128bits_withSeed` returning `std::pair<uint64_t, uint64_t>` — `high64`, `low64`) in `src/common/base/hash_utils.hpp` (which already includes `<xxh3.h>`), and expose `EncodeJsonbNumberCanonical(const detail::BinaryNumberView&, std::string* out)` + `EncodeBytesChunked(std::string_view, std::string* out)` inside `src/common/types/jsonb_internal.hpp` (sharing the exact existing implementation from `jsonb_key_codec.cpp`, zero code duplication!).

### 3.2 `cf_index` Physical Key Layout & Prefix-Freedom Proof
Every GIN posting entry in RocksDB UDT `cf_index` has the layout:
```text
Key: [0x02][storage_id: 4B BE][index_id: 4B BE][gin_key (prefix-free)][pk_cols (ASC)]
Val: "" (0 bytes)
```

**Prefix-Freedom Invariant**: No valid `gin_key` is ever a byte-prefix of another valid `gin_key` within the same index.
- Every key starts with a 1-byte **tag** (`0x01..0x07` for `jsonb_ops`; `0x10` for `jsonb_path_ops`), partitioning key namespaces disjointly.
- Fixed-length tags (`0x02`, `0x04`: 1+16 = 17B; `0x05`: 1B; `0x06`: 2B; `0x10`: 1+8 = 9B) have identical length within each tag.
- Variable-length tags (`0x01`, `0x03`, `0x07`) terminate with TiDB 8-byte chunking (`EncodeBytesChunked`, whose final 9-byte group has marker `< 0xFF` while every preceding group has marker `== 0xFF`), which is mathematically prefix-free.
- Consequently:
  1. Prefix range `[term_prefix, KeyCodec::PrefixUpperBound(term_prefix))` (where `term_prefix = [0x02][sid:4B][iid:4B][gin_key]`) matches **exclusively** posting entries for `gin_key`.
  2. Extracting the ascending encoded PK bytes from any `TxnIterator::LogicalKey()` is O(1) zero-copy slicing: `entry_key.substr(term_prefix.size())`!
  3. Building the `cf_data` lookup key is O(1): `[0x01][effective_storage_id:4B BE][0x00][encoded_pk]` (via `KeyCodec::BuildTableLogicalKeyFromGinEntry`).

### 3.3 `jsonb_ops` Key Encoding & Containment Soundness
Walks Binary JSONB directly via `detail::BinaryObjectView` / `detail::BinaryArrayView` (zero DOM!) and emits sorted, deduplicated keys (`kMaxGinStringKeyBytes = 1024`):

| JSONB Element | Tag | Payload | Exact Semantics |
| :--- | :---: | :--- | :--- |
| Object key, Array string element, or Root scalar string (`<= 1024B`) | `0x01` | `EncodeBytesChunked(utf8)` | Matches PG `JGINFLAG_KEY`: serves `?`, `?|`, `?&`, AND `@>` for object keys, array strings, and root string. |
| Same as `0x01`, length `> 1024B` | `0x02` | `XXH3_128bits(utf8)` (16B BE) | Lossy hashed fallback; exact `residual_filter` resolves collisions. |
| Direct Object-property string value (`<= 1024B`) | `0x03` | `EncodeBytesChunked(utf8)` | Serves `@>` for object property values without polluting `?` key lookups. |
| Direct Object-property string value (`> 1024B`) | `0x04` | `XXH3_128bits(utf8)` (16B BE) | Lossy hashed fallback. |
| Scalar `null` (any position) | `0x05` | *(0 bytes)* | Fixed 1B key. |
| Scalar `bool` (any position) | `0x06` | `0x00` (`false`) / `0x01` (`true`) | Fixed 2B key. |
| Scalar `number` (any position) | `0x07` | Canonical `EncodeJsonbNumberCanonical` | Guarantees `1`, `1.0`, `1e0` and `0`, `-0.0` emit identical bytes! |

**Soundness Proof under RockSQL `BinaryContains` (`src/common/types/jsonb_ops.cpp:50-140`)**:
- `BinaryContainsImpl` distinguishes `top_level == true` (`'[1, "a"]' @> '"a"'` is `TRUE`) vs `top_level == false` (`'{"a": ["hello"]}' @> '{"a": "hello"}'` is `FALSE` because inside objects an array does NOT contain a bare scalar).
- At `top_level == true`: array string element `"a"` emits `0x01("a")`, AND root scalar string `"a"` in query RHS ALSO emits `0x01("a")` → **identical key**.
- At `top_level == false`: object property value `"hello"` in `{"a": "hello"}` can ONLY be matched by an object property value `"hello"` in `lhs` (never by an array element or object key) → both emit `0x03("hello")` → **identical key**.
- Therefore, for EVERY `(lhs, rhs)` with `BinaryContains(lhs, rhs) == true`, `Keys(jsonb_ops, rhs) ⊆ Keys(jsonb_ops, lhs)` holds unconditionally (zero false negatives!).

### 3.4 `jsonb_path_ops` Key Encoding & Containment Soundness
Walks Binary JSONB directly maintaining a rolling 64-bit path hash `h`:
- Root: `h = kGinPathSeed` (`0x9E3779B97F4A7C15ULL`).
- Entering object property `key`: `h_child = MixPathStep(h, key)` (`HashBytes64(key, h ^ kPathKeyDomain)`).
- Entering array element: `h_child = h` (array index intentionally ignored so `@>` matches at any index, AND top-level array `'[1, "a"]' @> '"a"'` hashes `"a"` under `kGinPathSeed` identically to root scalar `'"a"'`!).
- At every scalar leaf (`null`, `bool`, canonical `number`, `string`):
  - `leaf_hash = MixLeafValue(h, leaf_kind_byte, canonical_leaf_bytes)` (using canonical `EncodeJsonbNumberCanonical` for numbers, raw UTF-8 for strings regardless of length — no 1024B truncation needed!).
  - Emit fixed 9-byte key: `[0x10][leaf_hash: 8B BE]`.
- Empty containers (`{}`, `[]`, `{"a": {}}`) emit zero scalar leaves; a containment query RHS producing zero leaves returns `FULL_SCAN_REQUIRED`.
- **Soundness Proof**: Every scalar leaf in `rhs` must appear at the exact same object-key path (modulo array nesting at any index, including top-level array containing scalar) inside `lhs` → `Keys(jsonb_path_ops, rhs) ⊆ Keys(jsonb_path_ops, lhs)` unconditionally!

### 3.5 Unified `GinQueryNode` Tree & Operator Matrix
```cpp
enum class GinQueryNodeKind : uint8_t {
  TERM = 0,                // Single prefix-free encoded gin_key
  AND = 1,                 // Intersection of >= 2 children
  OR = 2,                  // Union of >= 2 children
  EMPTY_MATCH = 3,         // Guaranteed 0 rows
  FULL_SCAN_REQUIRED = 4,  // Cannot prune via GIN; fallback to full table scan
};

struct GinQueryNode {
  GinQueryNodeKind kind = GinQueryNodeKind::FULL_SCAN_REQUIRED;
  std::string key;                     // Populated iff kind == TERM
  std::vector<GinQueryNode> children;  // Populated iff kind == AND / OR
};
```

**Operator Extraction Matrix (matching `src/execution/expr/expr_scalar_helpers.cpp:253-273, 400-443` bit-for-bit)**:

| Predicate | `JSONB_OPS` | `JSONB_PATH_OPS` |
| :--- | :--- | :--- |
| `doc @> rhs_jsonb` / `rhs_jsonb <@ doc` | `NULL` rhs → `EMPTY_MATCH`; 0 keys (`'{}'`, `'[]'`) → `FULL_SCAN_REQUIRED`; else `AND` of extracted keys. | `NULL` rhs → `EMPTY_MATCH`; 0 scalar leaves → `FULL_SCAN_REQUIRED`; else `AND` of 9B leaf-path keys. |
| `doc ? rhs_text` | `NULL` rhs → `EMPTY_MATCH`; else `TERM(EncodeKeyOrElemString(rhs_text))`. | `FULL_SCAN_REQUIRED` (not supported). |
| `doc ?\| rhs_arr_or_text` | Supports **both** `ARRAY<TEXT>` (incl. unfolded `__make_array(...)`) and legacy PG `TEXT` array literals (`'{a,b}'` via `ExtractPgTextArrayStrings`; malformed literal degrades to `FULL_SCAN_REQUIRED` so `residual_filter` raises `22P02`). `NULL` rhs or 0 non-NULL elems (`ARRAY[]`, `ARRAY[NULL]`) → `EMPTY_MATCH`; else `OR` of `TERM(EncodeKeyOrElemString(e))`. | `FULL_SCAN_REQUIRED`. |
| `doc ?& rhs_arr_or_text` | Supports **both** `ARRAY<TEXT>` and `TEXT` array literals (malformed → `FULL_SCAN_REQUIRED`). `NULL` rhs or any `NULL` element (`ARRAY['a', NULL]`) → `EMPTY_MATCH`; empty `ARRAY[]` → `FULL_SCAN_REQUIRED`; else `AND` of `TERM(EncodeKeyOrElemString(e))`. | `FULL_SCAN_REQUIRED`. |
| *(Stage 3)* `doc @? path` / `doc @@ path` | Compiles `jsonpath` filter atoms into `GinQueryNode` | Compiles `jsonpath` leaf equality atoms into 9B `GinQueryNode` |

**Tree Simplification (`SimplifyGinQueryNode`)**:
1. Flatten nested `AND(AND(...))` and `OR(OR(...))`.
2. Deduplicate identical `TERM` keys within each `AND` / `OR` (sorting `TERM`s deterministically).
3. Inside `AND`: if any child is `EMPTY_MATCH` → `EMPTY_MATCH`; drop any `FULL_SCAN_REQUIRED` children (keeping remaining selective children; if 0 remain → `FULL_SCAN_REQUIRED`; if 1 remains → unwrap).
4. Inside `OR`: if any child is `FULL_SCAN_REQUIRED` → `FULL_SCAN_REQUIRED`; drop any `EMPTY_MATCH` children (if 0 remain → `EMPTY_MATCH`; if 1 remains → unwrap).
5. **Sound Term Fan-Out Cap (`kMaxGinQueryTerms = 64`)**:
   - **`AND` nodes**: if an `AND` node has `> 64` children, retain the 64 most selective children (preferring `0x10` path hashes, `0x03`/`0x04` object values, and longer strings over tiny booleans/nulls) — 100% sound because dropping an `AND` conjunct only widens the candidate superset rechecked by `residual_filter`.
   - **`OR` nodes**: NEVER truncate an `OR` node (dropping any union arm would cause silent missing rows!). If an `OR` node exceeds `kMaxGinQueryTerms` (or the simplified tree exceeds the total open-cursor budget of `64` `TermCursor`s), degrade that `OR` node (or root) cleanly to `FULL_SCAN_REQUIRED`.

---

## 4. Storage & Forward-Only Monotonic `Seek()` Stack

To execute Leapfrog/Zig-Zag `AND` intersections in $O(\log N)$ skips without buffering posting lists — even inside large transactions with spilled `TxnWriteBuffer`s — we add a clean **forward-only monotonic `Seek(std::string_view target_key)`** method down the iterator stack:

1. **`SortedSpillFile::RunCursor::Seek(std::string_view target_key)`** (`src/runtime/sorted_spill_file.{hpp,cpp}`):
   - Precondition: `dir_ == ScanDirection::FORWARD` (uses `fwd_run_` / `fwd_fd_`).
   - If `!Valid()` or `target_key <= cur_key_`, return immediately (monotonic no-op).
   - If `!end_key_.empty() && target_key >= end_key_`, mark `valid_ = false` and return.
   - If `target_key > fwd_run_->max_key`, mark `valid_ = false` and return ($O(1)$ fence skip!).
   - Otherwise, binary-search `fwd_run_->index` (`std::vector<BlockAnchor>`, 64 KiB block anchors) for the last anchor with `anchor.first_key <= target_key`. Compute the current stream offset `stream_pos = fwd_buf_.file_offset - (fwd_buf_.valid - fwd_buf_.pos)`:
     - If `anchor.file_offset > stream_pos`: re-initialize `fwd_buf_` via `io_detail::PreadBufInit(&fwd_buf_, fwd_fd_, anchor.file_offset)` and read the first entry at the block start (or if `anchor.file_offset` already falls inside `[stream_pos, fwd_buf_.file_offset)`, advance `fwd_buf_.pos` directly in RAM without a syscall!).
     - Then scan forward within that single 64 KiB block until `cur_key_ >= target_key` (or EOF / `>= end_key_`).
2. **`SpillMergeCursor::Seek(std::string_view target_key)`** (`src/runtime/sorted_spill_file.{hpp,cpp}`):
   - Precondition: `dir_ == ScanDirection::FORWARD`.
   - If `!Valid()` or `target_key <= Key()`, return immediately.
   - If `!end_key_.empty() && target_key >= end_key_`, exhaust and return.
   - Extend `SpillMergeCursor::MemorySource` with a `virtual void Seek(std::string_view target_key) = 0;` method (implemented on `CommittedMemSource` via `it_ = map_->lower_bound(target_key)` bounded by `end_key_`!).
   - Seek every underlying `RunCursor` (via `RunCursor::Seek(target_key)`) and `mem_source_->Seek(target_key)`, rebuild the small K-way min-heap, and advance to the winning deduplicated entry (`NEWEST_FIRST` / `OLDEST_FIRST`).
3. **`TxnWriteBuffer::Iterator::Seek(std::string_view target_key)`** (`src/txn/txn_write_buffer.{hpp,cpp}`):
   - In-memory fast path (`!merge_`): if `!valid_` or `target_key <= Key()`, return; if `!end_key_.empty() && target_key >= end_key_`, mark `valid_ = false`; else `cur_ = owner_->committed_mem_.lower_bound(target_key); AdvanceMemoryPastErased();` ($O(\log K)$, zero allocations).
   - Spilled path (`merge_`): **critical invariant** — `AdvanceMerge()` eagerly consumes `merge_->cursor` ahead to the next key while caching the current key in `merge_->cur_key`. Therefore `Seek(target_key)` MUST:
     1. Check `!valid_` or `target_key <= merge_->cur_key` → return immediately (monotonic no-op).
     2. Check `!end_key_.empty() && target_key >= end_key_` → mark `valid_ = false` and return.
     3. Call `merge_->cursor.Seek(target_key)` (note: if `merge_->cursor` was already past `target_key`, `SpillMergeCursor::Seek` is a no-op and leaves `merge_->cursor` positioned at the next key `>= target_key`).
     4. **Unconditionally invoke `AdvanceMerge()`** so `merge_->cur_key` / `cur_val` / `cur_op` are refreshed and any `ERASED` tombstones are skipped!
4. **`TxnIterator::Seek(std::string_view target_key)`** (`src/txn/txn_iterator.{hpp,cpp}`):
   - Precondition: `dir_ == ScanDirection::FORWARD`.
   - If `!status_.ok() || !Valid()` or `target_key <= LogicalKey()`, return immediately.
   - If `!end_key_.empty() && target_key >= end_key_`, set `active_source_ = Source::NONE` and return.
   - If `mem_iter_.Valid() && mem_iter_.Key() < target_key`, call `mem_iter_.Seek(target_key)`.
   - If `db_iter_ != nullptr && db_iter_->Valid() && db_iter_->Key() < target_key`, call `db_iter_->Seek(target_key)` (already implemented on `StorageIterator`!) and check `db_iter_->status()`.
   - Call `PositionToNextLiveEntry()` to resolve RYOW precedence and write-buffer tombstones cleanly!

**SSI (`SERIALIZABLE`) Guarantee**:
- Each `TermCursor::Open()` opens its `TxnIterator` via `txn->ScanRange(term_prefix, term_upper, ScanDirection::FORWARD, ...)`, which acquires the SSI `SIRead` range lock on `[term_prefix, term_upper)` for the entire term posting list.
- Subsequent `TxnIterator::Seek(seek_key)` jumps strictly inside `[term_prefix, term_upper)`, so every skipped and visited posting entry remains 100% covered by the term's `SIRead` range lock — including empty posting lists (`doc ? 'missing'`)!

---

## 5. Unified Inline DML, DDL Backfill & `UpdatePlanBuffer` Maintenance

### 5.1 Extending `BoundInlineIndex`, `CompiledInlineIndex` & `inline_index_eval.{hpp,cpp}`
- In `src/binder/bound_stmt.hpp`: add `GinOpClassKind gin_opclass = GinOpClassKind::JSONB_OPS;` to `BoundInlineIndex` (populated in `src/binder/binder_dml.cpp` from `idx.SpecAs<GinIndexSpec>()->opclass`).
- In `src/plan/physical_expr.hpp`: add `GinOpClassKind gin_opclass = GinOpClassKind::JSONB_OPS;` to `CompiledInlineIndex` (copied from `BoundInlineIndex` in `LowerInlineIndexes`, and directly from `idx.SpecAs<GinIndexSpec>()->opclass` in `LowerSimpleInlineIndex` for DDL/COPY/FK/EPQ).
- In `src/execution/inline_index_eval.{hpp,cpp}`:
  - `Result<std::vector<std::string>> EvalGinIndexKeys(const CompiledInlineIndex& idx, std::span<const LogicalType> user_schema_types, std::span<const Value> row, const ExecContext* exec_ctx, DataChunk* reusable_row_chunk = nullptr)`:
    1. Evaluate optional `idx.predicate` first (`FALSE` or `NULL` → return empty vector immediately).
    2. Extract the single `JSONB` key value (from `row[k.col_idx]` for plain column, or `ExpressionExecutor::Evaluate(*k.expr, ...)` for expression key). If `NULL` → return empty vector.
    3. Call `jsonb::ExtractGinKeys(idx.gin_opclass, val.GetJsonb(), &keys)` → returns sorted, deduplicated prefix-free `gin_key`s.
  - `Status EmitGinIndexDiff(const CompiledInlineIndex& idx, uint32_t write_storage_id, std::span<const Value> old_pk_vals, std::span<const Value> new_pk_vals, std::span<const std::string> old_keys, std::span<const std::string> new_keys, Transaction* txn)`:
    - If `old_pk_vals == new_pk_vals` (PK unchanged): two-pointer sorted merge over `old_keys` vs `new_keys`:
      - `old_keys[i] < new_keys[j]` → `txn->BufferDelete(EncodeGinIndexKey(sid, iid, old_keys[i], old_pk_vals))`
      - `old_keys[i] > new_keys[j]` → `txn->BufferPut(EncodeGinIndexKey(sid, iid, new_keys[j], new_pk_vals), "", WriteIntent::INSERT)`
      - `old_keys[i] == new_keys[j]` → **zero writes**!
    - If `old_pk_vals != new_pk_vals` (PK changed): delete all `(old_keys, old_pk_vals)` and put all `(new_keys, new_pk_vals)`.
  - **`WriteIntent` Contract (CRITICAL)**: Every newly written GIN `cf_index` posting entry MUST use **`WriteIntent::INSERT`** (matching `insert.cpp:740`, `update.cpp:1143`, `copy_executor.cpp:367`, and `index_backfill.cpp:139` for non-unique B-Tree `cf_index` puts!). Never use `WriteIntent::UPDATE_OR_DELETE` for a newly created posting key: `txn_commit_pipeline.cpp` checks `WriteIntent::UPDATE_OR_DELETE` against `notfound_indices` and rejects newly created keys with a spurious `40001` under `READ COMMITTED` EPQ or `REPEATABLE READ` insert-after-delete! Because GIN keys always include `pk_vals`, a live key already present in the DB can only collide when the same PK is concurrently updated, which `WriteIntent::INSERT` handles via RockSQL's standard conflict-check pipeline.

### 5.2 All 8 Write & Maintenance Paths
1. **`PhysicalInsert` (`insert.cpp`) & `CopyInSession` (`copy_executor.cpp`)**:
   - Loop over `idx.IsInlineIndex()`: dispatch `BTREE` → `EvalBtreeIndexRecord`; `GIN` → `EvalGinIndexKeys` + `BufferPut(..., WriteIntent::INSERT)` for each key.
   - `ON CONFLICT DO UPDATE` uses `EmitGinIndexDiff` between old conflicting row and updated row!
2. **`PhysicalDelete` (`delete.cpp:323`)**:
   - Already retains `idx.AllReferencedColumnIds(*del.table)` in `ColumnPruning` and disables `pk_only_fast_path` whenever any inline index exists!
   - Dispatch `GIN` → `EvalGinIndexKeys` + `BufferDelete` for each key.
3. **`PhysicalUpdate` Streaming Fast Path (`update.cpp`)**:
   - Dispatch `GIN` → `EvalGinIndexKeys(old_row)` & `EvalGinIndexKeys(new_row)` → `EmitGinIndexDiff` (skips untouched GIN indexes completely via `affected_index_indices_`!).
4. **`PhysicalUpdate` PK/UNIQUE-Shifting Slow Path (`update_plan_buffer.{hpp,cpp}` + `update.cpp`)**:
   - **Compact Spill Design**: `RowMutationPlan` adds an optional `std::string old_encoded_row` populated ONLY when `has_affected_gin_indexes_ == true` (zero overhead for tables without GIN indexes!). Update `ComputePlanMemBytes`, `EncodePlan`, and `DecodePlan` in `src/execution/operators/update_plan_buffer.cpp` to serialize/account for `old_encoded_row` cleanly, and skip `EvalBtreeIndexRecord` for `GIN` indexes inside `UpdatePlanBuffer::Append`.
   - GIN keys are NEVER staged in `vacated_keys` / `target_keys` (since GIN is non-unique and never triggers Step B0 duplicate detection), avoiding 10–100× spill file bloat on wide JSONB documents!
   - **Two-Phase PK-Swap Safety in `FinalizeSlowPath()`**:
     - If `!modifies_pk_`: single pass decoding `old_encoded_row` + `new_encoded_row` and emitting `EmitGinIndexDiff` per affected GIN index.
     - If `modifies_pk_` (e.g. `UPDATE t SET id = 3 - id` swapping PKs 1 ↔ 2 on two rows sharing the same GIN term): **MUST split into two phases across the buffered plans**:
       - **Step C1 (all GIN deletes)**: iterate plans, decode `old_encoded_row`, delete every `(old_gin_key, old_pk_vals)` across all affected GIN indexes.
       - **Step C2 (all GIN puts)**: iterate plans, decode `new_encoded_row`, put every `(new_gin_key, new_pk_vals)` with `WriteIntent::INSERT` across all affected GIN indexes!
     - Splitting Step C1 before Step C2 guarantees row 2's delete of `(term, pk=2)` can NEVER clobber row 1's newly inserted `(term, pk=2)`!
5. **`RecordRowIndexConflictTs` (`lock_rows.cpp:108`) & `FkEnforcer` (`fk_enforcer.cpp`)**:
   - For `idx.access_method == IndexAccessMethod::GIN`, `RecordRowIndexConflictTs` evaluates `EvalGinIndexKeys` and calls `txn->RecordReadCommittedConflictTs(gin_entry_key, conflict_ts)` for every posting key of the EPQ-refreshed row.
   - `FkEnforcer` `ON DELETE CASCADE` deletes GIN keys; `FkEnforcer::ApplyChildWaveUpdate` uses the same two-phase delete-then-put split when child PKs shift (or `EmitGinIndexDiff` when child PKs are unchanged) and already passes `child_inline_idxs` into `RecordRowIndexConflictTs`!
6. **`CREATE INDEX ... USING gin` Backfill (`src/ddl/index_backfill.cpp`, `src/ddl/ddl_executor.cpp:533`, `src/catalog/catalog_store.cpp`)**:
   - `ddl_executor.cpp:533` routes `req.access_method == IndexAccessMethod::GIN` through the exact same `AllocateIndexIdForBackfill` → `ddl::BackfillInlineIndexInTxn` → `CommitIndexMetadataInTxn` atomic transaction sequence (guarding `CatalogStore::CreateIndexInTxn` so GIN never runs through the legacy metadata-only path).
   - `BackfillInlineIndexInTxn` dispatches `GIN` → `EvalGinIndexKeys` + `BufferPut(..., WriteIntent::INSERT)` (checking `CheckCancelled` every row batch).
7. **`ALTER TABLE` (`alter_table_columns.cpp:1427`, `alter_table_executor.cpp`, `alter_table_rewrite.cpp:488, 725`)**:
   - `DROP COLUMN`: already checks `idx.AllReferencedColumnIds(cur)` (`RESTRICT` → `2BP01`, `CASCADE` → `DeferredDropQueue`).
   - `RENAME COLUMN` / `RENAME TABLE`: already rewrites `kc.expr_sql` and `idx.predicate_sql`.
   - `ALTER COLUMN TYPE`: validates GIN key (plain or expression) still resolves to `TypeId::JSONB` and rebuilds GIN entries in `StreamRewriteNonPkTable` (`alter_table_rewrite.cpp:488`) and `StreamRewritePkChangingTable` (`alter_table_rewrite.cpp:725`) via `EvalGinIndexKeys` + `BufferPut(..., WriteIntent::INSERT)`.
8. **`DROP INDEX` / `DROP TABLE` / `TRUNCATE` (`src/catalog/catalog_ddl_table.cpp:42`)**:
   - Update `AppendTableAndIndexDeleteRanges` (`catalog_ddl_table.cpp:42`) from `if (!idx.IsBtree()) continue;` to `if (!idx.IsInlineIndex()) continue;` so `DROP TABLE` and `TRUNCATE` reclaim all GIN `cf_index` `[0x02][sid:4B][iid:4B]` ranges via `DeferredDropQueue` with zero leaked keys!

---

## 6. Physical Plan & Streaming Zig-Zag `PhysicalGinIndexScan`

### 6.1 Binder-Free Physical Plan Node (`src/plan/physical_plan.hpp`)
Add `PhysicalPlanKind::GIN_INDEX_SCAN` and `PhysicalGinIndexScanNode`:
```cpp
enum class GinScanExprKind : uint8_t {
  PREDICATE = 0,  // Leaf JSONB predicate: (op, rhs_expr)
  AND = 1,        // Conjunction of >= 2 children
  OR = 2,         // Disjunction of >= 2 children
};

struct GinScanExpr {
  GinScanExprKind kind = GinScanExprKind::PREDICATE;
  BinaryOp op = BinaryOp::JSON_CONTAINS;  // Normalized: JSON_CONTAINS (incl. flipped <@),
                                          // JSON_EXISTS, JSON_EXISTS_ANY, JSON_EXISTS_ALL
  std::unique_ptr<PhysicalExpr> rhs_expr; // Scan-invariant RHS (const, $1 param, scalar expr)
  std::vector<GinScanExpr> children;      // For AND / OR

  [[nodiscard]] GinScanExpr Clone() const;
};

struct PhysicalGinIndexScanNode : public PhysicalPlanNode {
  std::shared_ptr<const TableCatalogEntry> table;
  IndexCatalogEntry index;
  GinScanExpr gin_expr;
  std::vector<uint32_t> projected_col_indices;
  std::vector<uint32_t> fetch_col_indices;
  std::unique_ptr<PhysicalExpr> residual_filter;  // Mandatory exact recheck + extra filters
  double estimated_gin_selectivity = 0.05;        // Populated by optimizer for cost/EXPLAIN
  uint32_t estimated_term_count = 1;
};
```

Register `PhysicalPlanKind::GIN_INDEX_SCAN` across all exhaustive switches:
- `src/plan/physical_plan.hpp` (`Clone`, `ForEachChild`, `ForEachPhysicalNodeExpr` — walking every `rhs_expr` inside `gin_expr` + `residual_filter` so parameter/correl-ref walkers see them, plus GIN counters on `OperatorTelemetry`)
- `src/plan/explain.cpp` (lines 1851–1960: `GinIndexScan on <table> using <idx_name> (opclass=..., terms=...)` + `Recheck Cond: ...` + `EXPLAIN ANALYZE` telemetry: `gin_seeks`, `gin_postings`, `gin_candidates`, `gin_recheck_filtered`)
- `src/execution/pipeline.hpp` (`PipelineTelemetryTable::AddGinIndexStats`) & `src/execution/telemetry.cpp` (merge + dump)
- `src/execution/pipeline_builder.cpp` & `src/execution/pipeline_builder_scans.cpp`
- `src/execution/aqe_safety_gates.cpp` (`IsSubtreeSafeForEmptyBuildSkip`: enforce `min_compatible_read_ts` / `created_commit_ts` check and `PhysicalExprIsPureAndFaultFree` on `residual_filter` + all `gin_expr` leaf `rhs_expr`s!)
- `src/server/plan_cache_manager.cpp` — **ALL THREE switches**:
  1. `CollectPlanTableDependencies`: record `gin.table->table_id` (invalidates on `DROP INDEX` / `ALTER TABLE`).
  2. `CollectPlanMaxIndexCreatedCommitTs` (lines 226–250): **CRITICAL for `REPEATABLE READ` / `SERIALIZABLE` MVCC snapshot safety** — record `max_ts = std::max(max_ts, gin.index.created_commit_ts)` so an older snapshot never reuses a cached plan referencing a newer GIN index!
  3. `ComputePhysicalPlanShapeHash`: hash `GIN_INDEX_SCAN`, `table_id`, `index_id`, and `estimated_term_count`.
- `src/optimizer/physical/physical_optimizer.cpp` (line 163) & `src/optimizer/cbo/cost_model_physical.cpp` (lines 399, 968, 2059)

### 6.2 Streaming `GinPkCursor` Tree (`src/execution/operators/gin_index_scan.{hpp,cpp}`)
```cpp
class GinPkCursor {
 public:
  virtual ~GinPkCursor() = default;
  virtual Status Open() = 0;
  virtual Status Next() = 0;
  virtual Status Seek(std::string_view target_pk) = 0;
  [[nodiscard]] virtual bool Valid() const noexcept = 0;
  [[nodiscard]] virtual std::string_view CurrentPk() const noexcept = 0;
};
```
- **`TermCursor`**:
  - Computes `term_prefix = KeyCodec::EncodeGinTermPrefix(read_sid, index_id, gin_key)` and `term_upper = KeyCodec::PrefixUpperBound(term_prefix)`.
  - `Open()` opens `iter_ = txn->ScanRange(term_prefix, term_upper, ScanDirection::FORWARD, kOltpScanReadOptions, activity)`.
  - `CurrentPk()` returns `iter_->LogicalKey().substr(term_prefix_.size())` (zero-copy!).
  - `Seek(target_pk)` reuses a scratch `seek_buf_ = term_prefix_ + target_pk` and calls `iter_->Seek(seek_buf_)` — $O(\log N)$ LSM + `TxnWriteBuffer` jump!
- **`AndCursor` (Leapfrog / Zig-Zag Intersection)**:
  - Holds `2..M` child `GinPkCursor`s.
  - `AdvanceToIntersection()`:
    1. Find `max_pk` across all children (if any child is `!Valid()`, mark exhausted and return).
    2. Loop until all children share `CurrentPk() == max_pk`: for each child with `CurrentPk() < max_pk`, call `child->Seek(max_pk)` (checking cooperative cancellation every 1,024 seeks); if `!child->Valid()`, mark exhausted; if `child->CurrentPk() > max_pk`, update `max_pk = child->CurrentPk()` and continue.
  - `Next()` calls `children_[0]->Next()` then `AdvanceToIntersection()`.
  - `Seek(target_pk)` seeks all children to `target_pk` then `AdvanceToIntersection()`.
- **`OrCursor` (Deduplicated Min-Heap Union)**:
  - Holds `2..M` child `GinPkCursor`s, storing current `min_pk_` copy (safe across child advances).
  - `Next()` advances every child currently at `min_pk_`, then selects the new smallest `CurrentPk()` across valid children (using a binary min-heap when `M > 8`, linear scan when `M <= 8` for L1-cache speed!).
  - `Seek(target_pk)` seeks every child to `target_pk` and recomputes `min_pk_`.

### 6.3 Runtime Parameter Evaluation, Fallback & Batched Fetch
In `PhysicalGinIndexScan::Init()`:
1. Resolve `read_sid = table_->effective_storage_id_for_read_ts(txn_->read_ts())` and record storage-table mapping.
2. Evaluate `gin_expr_` recursively once against `exec_ctx->params` (1-row empty `DataChunk`):
   - For each leaf `PREDICATE`: evaluate `rhs_expr` -> call `jsonb::ExtractGinQueryPlan(opclass, op, rhs_val)`.
   - Simplify the resulting `GinQueryNode` via `SimplifyGinQueryNode`.
3. Dispatch by root `GinQueryNodeKind`:
   - `EMPTY_MATCH`: set `exhausted_ = true` immediately (0 rows).
   - `FULL_SCAN_REQUIRED`: open `fallback_iter_ = txn_->ScanRange(table_prefix, table_prefix_end, ScanDirection::FORWARD, ...)` — streams `cf_data` directly through `residual_filter`, guaranteeing 100% correctness when a prepared statement passes `$1 = '{}'::jsonb`!
   - `TERM` / `AND` / `OR`: instantiate the `GinPkCursor` tree and call `root_cursor_->Open()`.
4. `NextChunk(DataChunk* out)`:
   - In normal cursor mode: pull up to `kGinBatchSize = 1024` ascending encoded PKs from `root_cursor_`, build `cf_data` lookup keys `[0x01][read_sid:4B][0x00][encoded_pk]`, execute one batched `txn_->MultiGet(cf_data_keys)`, decode `fetch_col_indices` into a batch `DataChunk`, evaluate vectorized `residual_filter` (exact JSONB recheck + any non-GIN filter predicates), compact matching rows, and project `projected_col_indices` into `out`!
   - Loop until `out->size() > 0` or cursor exhausts (so empty-after-recheck batches never leak 0-row chunks).

---

## 7. Optimizer GIN Discovery, `JsonbColumnStats` & Unified CBO Costing

### 7.1 Compact `JsonbColumnStats` (`src/catalog/catalog_types.hpp`, `catalog.proto`, `catalog_codec.cpp`)
Attach `std::optional<JsonbColumnStats> jsonb_stats;` to `ColumnStats` (Protobuf tag `9` in `ColumnStatsPb`):
```cpp
struct JsonbKeyFreq {
  std::string key;  // Top-level object key / array string elem / root string (<= 256B)
  double freq = 0.0;
  bool operator==(const JsonbKeyFreq&) const = default;
};

struct JsonbPathValFreq {
  uint64_t path_hash = 0;  // Exact jsonb_path_ops 64-bit leaf hash
  double freq = 0.0;
  bool operator==(const JsonbPathValFreq&) const = default;
};

struct JsonbColumnStats {
  uint64_t sampled_docs = 0;
  double avg_keys_per_doc = 0.0;
  double default_unseen_key_freq = 0.01;
  double default_unseen_path_val_freq = 0.005;
  std::vector<JsonbKeyFreq> top_keys;          // Up to 128, sorted by `key`
  std::vector<JsonbPathValFreq> top_path_vals; // Up to 128, sorted by `path_hash`
  bool operator==(const JsonbColumnStats&) const = default;
};
```

### 7.2 Two-Phase Off-Snapshot Collection (`src/execution/stats/stats_analyzer.{hpp,cpp}`)
- **Phase 1 (`ScanAndSampleTable`)**:
  - For every `TypeId::JSONB` user column, maintain a dedicated bounded Vitter Algorithm R reservoir (`JsonbDocReservoir`) independent of `IsEligibleForValueSummary`'s `1 KiB` scalar cap:
    - `kJsonbAnalyzeSampleDocs = 4096`
    - `kMaxJsonbStatDocBytes = 64 * 1024` (64 KiB max per doc; larger docs skipped cleanly)
    - Per-column soft memory budget `<= 16 MiB` (tracked via `out.reservation` against `OperatorMemoryPool`).
- **Phase 2 (`BuildTableStatsFromSample`, strictly off-snapshot)**:
  - Walks each sampled JSONB binary slice via `src/common/types/jsonb_gin.hpp`:
    1. **Top-level `BinaryExists` keys** (`<= 256B`, strictly top-level object keys, top-level array string elements, or root scalar string — matching `BinaryExists` exact semantics so nested keys never inflate `doc ? 'k'` frequency!): deduplicate per document, accumulate document frequency, retain top 128 sorted by `key`.
    2. **All-depth `jsonb_path_ops` 64-bit leaf hashes**: deduplicate per document, accumulate document frequency, retain top 128 sorted by `path_hash`.
    3. Accumulate total `jsonb_ops` key count → `avg_keys_per_doc`.
  - Set `default_unseen_key_freq = std::clamp(0.5 / sampled_docs, 1e-4, min_top_key_freq * 0.5)` and analogously for `default_unseen_path_val_freq`.
  - Release reservoir buffers immediately after building each column's `JsonbColumnStats`.
  - **Partial GIN `IndexStats::indexed_frac` Collection**: Extend `CompileAnalyzeIndexSpecs` (`src/execution/stats/stats_analyzer.cpp`) to also compile partial GIN indexes (`idx.IsGin() && idx.HasPredicate()` with `expr_keys = {}`), so `ANALYZE` populates `IndexStats::indexed_frac` (and `indexed_rows`) for partial GIN indexes just like partial B-Tree indexes!

### 7.3 JSONB Selectivity Estimation (`src/optimizer/cbo/selectivity_extended.cpp`)
Templatized over `Traits` so it works identically on BOTH `BoundExpr` and `PhysicalExpr` (`EstimateSingleComparisonSelectivityT`, supporting dynamic `$1`, `__make_array(...)`, and legacy `TEXT` array literals `'{a,b}'`):
1. **`doc ? 'k'`** (`JSON_EXISTS`): binary-search `jsonb_stats->top_keys`; fallback `default_unseen_key_freq` (or `0.10` if unanalyzed); scale by `(1 - null_frac)`.
2. **`doc ?| ARRAY[k1..km]`** (`JSON_EXISTS_ANY`): `0.0` if 0 non-NULL elements; else `1.0 - Π(1.0 - freq(ki))`, scaled by `(1 - null_frac)`.
3. **`doc ?& ARRAY[k1..km]`** (`JSON_EXISTS_ALL`): `0.0` if any element NULL; `(1 - null_frac)` if empty; else sort `freq(ki)` ascending and apply exponential backoff `f_0 * f_1^0.5 * f_2^0.25 * ...`, scaled by `(1 - null_frac)`.
4. **`doc @> rhs_jsonb` / `rhs_jsonb <@ doc`** (`JSON_CONTAINS` / `JSON_CONTAINED_BY` on `JSONB` operands):
   - Empty container `'{}'` or `'[]'` → `(1 - null_frac)`.
   - Extract `jsonb_path_ops` 64-bit leaf hashes from `rhs_jsonb`; look up each in `top_path_vals` (fallback `default_unseen_path_val_freq`, or `0.02` if unanalyzed). If 0 scalar leaves (e.g., `'{"a": {}}'`), fall back to top-level object keys via `top_keys`.
   - Combine frequencies via sorted exponential backoff `f_0 * f_1^0.5 * f_2^0.25 * ...`, scaled by `(1 - null_frac)`.
5. **Unindexed `doc->>'k' = 'v'` / `doc['k'] = '"v"'` fallback** (strictly AFTER Part 2A's Expression Index `IndexStats` check returns `std::nullopt`):
   - If `expr_side` is a simple path extraction `doc->>'k'` / `doc->'k1'->'k2'` / `doc['k1']['k2']` over a `JSONB` column with `jsonb_stats` and `op == EQ` with a non-NULL constant:
     - For `JSONB` RHS (`doc['k'] = '"v"'` / `doc->'k' = '42'::jsonb`): extract the exact `jsonb_path_ops` 64-bit leaf hash for `(path, jsonb_val)` and look up `top_path_vals`.
     - For `TEXT` RHS (`doc->>'k' = 'v'`): because `->>` stringifies numbers and booleans, probe the `STRING` leaf hash AND — if `'v'` parses via `ParseJsonbNumber` (or equals `"true"` / `"false"`) — also probe the canonical `NUMBER` / `BOOL` leaf hash in `top_path_vals`, summing any matched MCV frequencies (falling back to `default_unseen_path_val_freq` only if neither matches)!
6. **Runtime `$1` / non-constant RHS**: conservative selective heuristic (`0.05` for `@>`/`<@`, `0.10` for `?`/`?&`, `0.20` for `?|`) scaled by `(1 - null_frac)` so prepared queries pick GIN on large tables without blindly choosing GIN on tiny tables.

### 7.4 GIN Candidate Builder & Cost Model (`src/optimizer/physical/physical_gin_candidates.{hpp,cpp}`, `cost_model*.cpp`)
Invoked inside `LowerGetLeaf` (`physical_scan_candidates.cpp`) alongside SeqScan, ColumnarScan, B-Tree, MultiIndex, BM25, and Trigram candidates (gated by `ctx.config.toggles.enable_indexscan`):
1. Iterate MVCC-visible GIN indexes (`idx.access_method == IndexAccessMethod::GIN && idx.created_commit_ts <= ctx.snapshot_read_ts`).
2. If `idx.HasPredicate()`, verify `PredicateImplies(canon_filter_conjuncts, canon_pred)`; skip if not implied.
3. Resolve canonical target `T = CanonicalizeExprForIndexMatch(bound_idx_key_expr)`.
4. Walk the filter expression tree (`AND` / `OR` / leaf comparisons) to extract a matching `BoundGinScanExpr`:
   - Leaf matches iff:
     - `op == JSON_CONTAINS` with `lhs: JSONB, rhs: JSONB`, `BoundExprEquals(Canon(lhs), T)`, and `IsScanInvariantIndexBound(rhs)`.
     - OR `op == JSON_CONTAINED_BY` with `lhs: JSONB, rhs: JSONB`, `BoundExprEquals(Canon(rhs), T)`, and `IsScanInvariantIndexBound(lhs)` (normalized to `JSON_CONTAINS` with `rhs_expr = lhs`!).
     - OR `opclass == JSONB_OPS` and `op ∈ {JSON_EXISTS, JSON_EXISTS_ANY, JSON_EXISTS_ALL}` with `BoundExprEquals(Canon(lhs), T)` and `IsScanInvariantIndexBound(rhs)`.
   - Inside `AND`: extract all matching conjuncts (non-matching conjuncts stay in `residual_filter`).
   - Inside `OR`: **every** disjunct must produce a valid non-`FULL_SCAN_REQUIRED` GIN sub-expression; otherwise reject the `OR` branch cleanly (soundness!).
   - For compile-time constant RHS leaves, verify via `jsonb::ExtractGinQueryPlan` that the overall tree does NOT simplify to `FULL_SCAN_REQUIRED` (skip candidate if it does; if it simplifies to `EMPTY_MATCH`, emit with near-zero cost!).
5. Compute `fetch_col_indices = union(projected_col_indices, cols referenced by filter_predicate)` and lower `gin_expr` + `residual_filter` (the FULL original `filter_predicate`) into `PhysicalGinIndexScanNode`.
6. **Unified Cost Model (`CostModel::EstimateGinIndexScanCost`)**:
   - **Candidate row formula (no double-counting!)**:
     - `gin_matched_sel`: estimated selectivity of the matched `gin_expr` predicates alone (for plain-column GIN, uses `JsonbColumnStats`; for expression GIN such as `USING gin ((doc->'tags'))`, falls back cleanly to heuristic selectivity `0.05` / `0.10` / `0.20` since `ColumnStats` is on `doc`, not `doc->'tags'`).
     - `indexed_frac`: from partial GIN's `IndexStats::indexed_frac` (or `1.0` for non-partial GIN).
     - `cand_docs = std::clamp(base_rows * gin_matched_sel * indexed_frac, 0.0, base_rows * indexed_frac)` — note that `cand_docs` models **only** the GIN posting candidates fetched from `cf_data`, while `est_out_rows` comes directly from `LogicalProperties` (preventing double-counting of partial predicates!).
   - Accounts for:
     - `term_count * kGinTermOpenCost` (2.5 per `TermCursor` seek)
     - Posting-list traversal / Leapfrog seek work scaled by `cand_docs` and `indexed_frac`
     - Batched base-table `MultiGet` lookup cost (`cand_docs * random_page_cost * WidthFactor(table_width)`)
     - Vectorized JSONB `residual_filter` recheck cost (`cand_docs * kJsonbRecheckCost`)
   - Competes head-to-head in `LowerGetLeaf`:
     - Selective queries (`doc @> '{"tag":"rare"}'`, `doc ? 'rare_key'`) decisively beat `SeqScan` / `ColumnarScan`.
     - High-frequency queries (`doc ? 'common_key'` hitting 85% of docs) cleanly choose `SeqScan` (or `ColumnarScan` if PAX replica exists).
     - Compact partial GIN (`WHERE active = true`, `indexed_frac = 0.10`) cleanly beats full GIN (`indexed_frac = 1.0`).
     - `jsonb_path_ops` (1 term per leaf, smaller index width) cleanly beats `jsonb_ops` (2+ terms per key+val) for `@>` queries when both indexes exist!

---

## 8. Compile-Firewall Map & Verification Plan

### 8.1 Compile-Firewall Invariants (Zero Violations under `check_layer_deps.py`)
- `src/common/base/{index_enums.hpp,hash_utils.hpp}`: zero outgoing deps (Rule 2c).
- `src/common/types/jsonb_gin.{hpp,cpp}`: depends only on `common/base` + `common/types` (Rule 2c, 2ab). Add `src/common/types/jsonb_gin.cpp` to the `jsonb_internal.hpp` private-header allowlist in `scripts/check_layer_deps.py` if it uses internal container readers.
- `src/catalog/index_am.{hpp,cpp}`: owns `GinIndexSpec` + `kIndexAmOidGin = 2742`; `catalog_types.hpp` stays free of concrete AM specs (Rule 3f); Protobuf confined to `catalog_codec.cpp` (Rule 2g).
- `src/runtime/sorted_spill_file.{hpp,cpp}` & `src/txn/{txn_write_buffer,txn_iterator}.{hpp,cpp}`: zero `<rocksdb/...>` leaks in headers (Rule 2d).
- `src/plan/physical_plan.hpp`: pure binder-free IR (`GinScanExpr`, `PhysicalGinIndexScanNode`) (Rule 2v).
- `src/optimizer/physical/physical_gin_candidates.{hpp,cpp}`: zero `execution/` includes (Rule 2u). Register `src/optimizer/physical/physical_gin_candidates.cpp` in `CORE_PRIVATE_HEADER_RULES` and `phys_lowering_tus` inside `scripts/check_layer_deps.py` (matching `physical_scan_candidates.cpp` / `physical_index_candidates.cpp`).
- `src/execution/operators/gin_index_scan.{hpp,cpp}` & `src/execution/stats/stats_analyzer.{hpp,cpp}`: zero `parser/`, `binder/`, `optimizer/`, `server/` includes (Rules 2v/2w).

### 8.2 Verification Matrix
1. **Unit Tests & Existing `pg_am` Registry Updates**:
   - Update the 4 existing tests that assert the exact `pg_am` AM count / list to include `gin` (`oid = 2742`): `tests/unit/index_am_test.cpp`, `tests/unit/virtual_catalog_test.cpp`, `tests/integration/pg_catalog_test.cpp`, and `tests/sqllogictest/suites/pg_catalog.test`.
   - `tests/unit/jsonb_gin_test.cpp` (`rocksql_storage_txn_tests`): `jsonb_ops` & `jsonb_path_ops` extraction, canonical number equivalence (`1 == 1.0 == 1e0`, `0 == -0.0`), top-level array vs nested object string containment soundness, `> 1024B` `XXH3_128bits` hashed fallback, prefix-freedom property test across random strings/numbers, `GinQueryNode` simplification (`EMPTY_MATCH`, `FULL_SCAN_REQUIRED`, `?&` with `NULL` element, 64-term cap), `GinIndexSpec` + `JsonbColumnStats` Protobuf round-trip.
   - `tests/unit/txn_iterator_seek_test.cpp` (`rocksql_storage_txn_tests`): monotonic `TxnIterator::Seek()` across pure RocksDB, in-memory `TxnWriteBuffer` RYOW puts/tombstones, **spilled** `SortedSpillFile` runs (with 64 KiB sparse index jumps & `ROLLBACK TO SAVEPOINT` `ERASED` shadowing), and `[start, end)` bounds.
2. **Integration Tests**:
   - `tests/integration/jsonb_gin_index_test.cpp` (`rocksql_integration_tests`):
     - `USING gin (doc)`, `USING gin (doc jsonb_path_ops)`, expression GIN `USING gin ((doc->'tags'))`, partial GIN `USING gin (doc) WHERE active = true`.
     - Randomized differential parity test (`GinIndexScan` vs forced `SeqScan` across `@>`, `<@`, `?`, `?|`, `?&`, nested `AND`/`OR`, empty `{}`/`[]`, NULLs, `> 1024B` strings, numeric scale equivalence).
     - Full DML/DDL/MVCC/SSI lifecycle: `INSERT`, symmetric-diff `UPDATE` (PK-unchanged & PK-changed, plus low-`work_mem` `UpdatePlanBuffer` spill), `ON CONFLICT DO UPDATE`, `DELETE` with `ColumnPruning`, `COPY FROM`, `FkEnforcer` cascades, `CREATE INDEX` in explicit `BEGIN`/`ROLLBACK`/`COMMIT`, `SAVEPOINT`, `REPEATABLE READ` snapshot gating, `SERIALIZABLE` SSI rw-antidependency (`40001`), `ALTER TABLE` (`ADD`/`DROP`/`RENAME`/`TYPE`), `DROP INDEX` plan-cache invalidation, and prepared `$1` runtime `FULL_SCAN_REQUIRED` (`$1 = '{}'`) + `EMPTY_MATCH` (`$1 = NULL`) fallbacks.
   - `tests/integration/jsonb_gin_cbo_test.cpp` (`rocksql_integration_tests`):
     - `ANALYZE` populating `ColumnStats::jsonb_stats` (including multi-KiB > 1 KiB docs, persistence across DB reopen, top-level-only `top_keys` accuracy).
     - Selective `@>` / `?` / `?|`, `?&` choosing `GinIndexScan` vs high-frequency `doc ? 'common'` choosing `SeqScan`, `jsonb_path_ops` beating `jsonb_ops` on `@>`, partial GIN beating full GIN, and unindexed `doc->>'k' = 'v'` selectivity accuracy.
3. **Live Wire E2E (`tests/e2e/test_document_indexing.py`)**:
   - Expand with `test_jsonb_gin_indexes_e2e` covering `USING gin`, `jsonb_path_ops`, expression/partial GIN, prepared `$1` (`prepare=True`, including `Jsonb({})` fallback), `ANALYZE`, `EXPLAIN`, `pg_am` (`oid = 2742`), and `pg_get_indexdef`.
4. **Sanitizers & Firewall**:
   - Full CTest + Live Wire E2E + ASan+UBSan (`build-asan/`) + `python3 scripts/check_layer_deps.py` (0 errors, 0 SCCs, 0 oversized TUs, 0 `src/` warnings).
