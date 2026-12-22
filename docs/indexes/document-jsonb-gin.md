# Document Database Stack (`JSONB`, Inline `GIN`, `JSONPath`, `SQL/JSON` & `TOAST`)

RockSQL provides a complete, PostgreSQL 16/17-compatible **SQL Document Database** stack built directly on its transactional MVCC row store (`cf_data`, `cf_index`, `cf_blob`) with zero external document-store silos and full compatibility with relational joins, `SERIALIZABLE` SSI, PAX columnar storage, spatial HTAP, HNSW vector search, BM25 full-text search, and trigram/graph indexes in a single ACID snapshot.

Related documentation:
- [RocksDB Row Store & `cf_blob` TOAST Storage](../storage/row-store.md)
- [SQL Dialect, Types & Error Reference](../query/sql-reference.md)
- [Query Optimizer, Statistics & Plan Cache](../query/optimizer.md)
- [Vectorized Execution Engine](../query/execution-engine.md)
- [Benchmarking Architecture](../development/benchmarking.md)
- [Hands-On Document DB Example (`15_document_db_jsonb_gin_sqljson_toast.sql`)](../../examples/15_document_db_jsonb_gin_sqljson_toast.sql)

---

## Architecture Overview

RockSQL's document stack spans five cohesive layers over RocksDB's 7-descriptor layout (6 active CFs: `cf_meta`, `cf_data`, `cf_index`, `cf_sys`, `cf_blob`, `cf_kv`, plus the unused `default` sentinel):

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ SQL Surface: JSONB operators & functions · jsonpath (@?, @@, jsonb_path_*)   │
│              SQL/JSON (JSON_OBJECT/ARRAY/OBJECTAGG/ARRAYAGG/EXISTS/VALUE/    │
│                        QUERY) · JSON_TABLE · GENERATED ALWAYS AS (...) STORED│
├──────────────────────────────────────────────────────────────────────────────┤
│ Optimizer & Stats: ANALYZE JsonbColumnStats (top_keys / top_path_vals)       │
│                    Expression & partial index stats (`IndexStats`) +         │
│                    sound `PredicateImplies` · GIN CBO costing                │
│                    (`jsonb_ops` vs `jsonb_path_ops` vs SeqScan)              │
│                    `JSONPath` / `JSON_EXISTS` -> GIN pushdown                │
├──────────────────────────────────────────────────────────────────────────────┤
│ Execution Engine: Zero-DOM Binary JSONB & `jsonb_patch` mutators             │
│   • Streaming `PhysicalGinIndexScan` (`BloomProbingAndCursor`: 1 driver +    │
│     14-bit Bloom MultiGet + adaptive Leapfrog valve + `TermCursor::Seek()`)  │
│   • Streaming `PhysicalJsonTableSource` (recursive `PlanCursor`, LATERAL)    │
│   • `OrderedAggTracker` for ordered `JSON_ARRAYAGG` / `JSON_OBJECTAGG`       │
│   • Batched `MultiGetBlobs` detoasting + skip-detoast zero-amp `UPDATE`      │
├──────────────────────────────────────────────────────────────────────────────┤
│ Storage (6 active RocksDB CFs + `default` sentinel = 7 CF descriptors):      │
│   • cf_data  (UDT): inline JSONB + 6B INLINE_COMPRESSED / 28B EXTERNAL_PTR   │
│   • cf_index (UDT): inline transactional GIN postings (14-bit Whole-Key BF)  │
│   • cf_blob  (Non-UDT Integrated BlobDB): `min_blob_size = 1024`, 9B prefix, │
│                     4 KiB index blocks, all-level LZ4, uncompressed blob file│
│   • cf_sys   (Non-UDT): atomic MVCC-deferred `blob_gc:<retire_ts_BE><key>`   │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 1. Native Binary `JSONB` & Zero-DOM `jsonb_patch` (`src/common/types/jsonb*`)

RockSQL stores `JSONB` (`pg_type.oid = 3802`, `_jsonb = 3807`) in a self-contained, zero-DOM canonical binary format (`jsonb_codec.cpp`, `jsonb_ops.cpp`, `jsonb_key_codec.cpp`, `jsonb_patch.cpp`):

### 1.1 Zero-DOM Binary Layout & Random Access

- **Objects**: Deduplicated keys sorted in PostgreSQL `(key.size(), memcmp(key))` order (`PgJsonbKeyLess`), enabling $O(\log K)$ binary search (`FindObjectSlot`) per `->` / `->>` / `#>` / `#>>` lookup without parsing the document.
- **Arrays**: Fixed-width element offsets supporting $O(1)$ indexing including PostgreSQL negative indices (`doc->-1`).
- **Numbers**: Exact canonical decimal representation preserving `NUMERIC` / `INT8` / `FLOAT8` parity and exact `=` / `<` ordering.
- **Recursion Cap**: `kMaxNestingDepth = 256` across parse, traversal, and mutation.

### 1.2 Zero-DOM Mutation Kernel (`src/common/types/jsonb_patch.cpp`)

All document mutation operators and functions operate directly on serialized binary slices without decoding untouched sibling subtrees into DOM trees:

- **Zero-Copy Container Inspection**: `BinaryArrayCount`, `BinaryArrayElementAt`, `BinaryObjectCount`, `BinaryObjectEntryAt`.
- **Single-Path Mutators**: `BinaryJsonbSet`, `BinaryJsonbSetLax`, `BinaryJsonbInsert`, `BinaryJsonbConcat`, `BinaryJsonbDeleteKey`, `BinaryJsonbDeleteKeys`, `BinaryJsonbDeleteIndex`, `BinaryJsonbDeletePath`. Unchanged sibling keys/elements are copied verbatim as raw binary slices while only the spine along the edited path is rebuilt.
- **Batched PG 14+ Subscript Assignment (`BinaryJsonbSubscriptAssignBatch`)**: Preserves strict left-to-right semantics while coalescing sibling edits so each modified container is rebuilt at most once.
- **Typed Conversions**: `ValueToJsonbBinary`, `ConvertJsonbSliceToValue`, and `PopulateStructFromJsonb` convert directly between binary JSONB slices and RockSQL `Value`s (`SCALAR`, `JSONB`, `ARRAY`, `STRUCT`, `VECTOR`, `GEOMETRY`).
- **Supported Operators & Functions**:
  - Extraction & navigation: `->`, `->>`, `#>`, `#>>`.
  - Containment & key existence: `@>`, `<@`, `?`, `?|`, `?&`.
  - Mutation & deletion: `||`, `-` (key, array index, `TEXT[]`), `#-`, `jsonb_set`, `jsonb_set_lax`, `jsonb_insert`, `jsonb_delete_path`, `jsonb_strip_nulls`, `jsonb_object`.
  - Inspection & construction: `jsonb_typeof`, `jsonb_array_length`, `jsonb_pretty`, `jsonb_build_object`, `jsonb_build_array`, `to_jsonb`, `row_to_json`, `array_to_json`.
  - Table-valued expansion (incl. `WITH ORDINALITY`): `jsonb_each`, `jsonb_each_text`, `jsonb_object_keys`, `jsonb_array_elements`, `jsonb_array_elements_text`, `jsonb_to_record`, `jsonb_to_recordset`, `jsonb_populate_record`, `jsonb_populate_recordset`.
  - Aggregates: `jsonb_agg`, `jsonb_object_agg` (with `ORDER BY`, `FILTER`, `DISTINCT`, and spillable hash/sort support).

### 1.3 Strict PG16 Bind-Time Array-Literal Coercion (`0.2.0` Breaking Change)

In `0.2.0`, all JSONB path/key-array operators and functions (`#>`, `#>>`, `#-`, `?&`, `?|`, `jsonb_set`, `jsonb_set_lax`, `jsonb_insert`, `jsonb_delete_path`, `jsonb_object`) enforce strict PostgreSQL 16 unknown-literal coercion (`src/binder/bind_expr_ops.cpp`, `src/function/builtins/jsonb.cpp`):

- **Allowed**: Native `TEXT[]` (`ARRAY<TEXT>`) values and **untyped bare string literals** (e.g., `'{a,b}'`), which cast to `ARRAY<TEXT>` at **bind time**. Because `BoundCastExpr` carries `kExprPropMayFaultCore`, malformed array literals still raise `22P02` even under `FALSE AND (...)`.
- **Rejected at bind time**: Non-literal `TEXT` columns, computed `TEXT` expressions, and `TEXT`-typed `$n` parameters (must use `TEXT[]` or an explicit `::text[]` cast). Legacy runtime `TEXT`-array parsing branches were removed in `0.2.0`.

---

## 2. `GENERATED ALWAYS AS (...) STORED`, Expression & Partial Indexes

Document tables frequently index derived JSON fields or hot subsets using three orthogonal catalog features (`src/catalog/proto/catalog.proto`, `src/binder/predicate_implication.{hpp,cpp}`):

- **Stored Generated Columns (`GeneratedKind::STORED`)**:
  ```sql
  CREATE TABLE events (
    id      BIGINT PRIMARY KEY,
    payload JSONB NOT NULL,
    tenant  TEXT GENERATED ALWAYS AS (payload ->> 'tenant') STORED
  );
  ```
  Persisted on `ColumnDefPb` (`generated_kind` tag `14`, `generated_expr_sql` tag `15`, `generated_ref_col_ids` tag `16`). `GeneratedKind::VIRTUAL` is reserved in the enum for future zero-migration support. Generated columns materialize on write and work seamlessly with B-Tree, `USING gin`, and sidecar indexes.
- **Expression & Partial B-Tree / GIN Indexes**:
  ```sql
  CREATE INDEX idx_tenant_expr ON events ((payload ->> 'tenant'));
  CREATE INDEX idx_active_vip  ON events USING gin (payload jsonb_path_ops)
    WHERE (payload ->> 'status') = 'active';
  ```
  Persisted on `IndexColumnDefPb` (`is_expression`, `expr_sql`, `expr_type`, `referenced_col_ids`) and `IndexCatalogEntryPb` (`has_predicate` tag `18`, `predicate_sql` tag `19`, `predicate_ref_col_ids` tag `20`). Allowed strictly on inline RocksDB index AMs (`BTREE`, `GIN`).
- **Sound `PredicateImplies(query_conjuncts, index_predicate)` (`src/binder/predicate_implication.{hpp,cpp}`)**: Proves `Q => P` under PostgreSQL three-valued logic with zero false positives (conservative `false` on unrecognized shapes). Shared across `INSERT ... ON CONFLICT (...) WHERE` arbiter matching (`bind_dml.cpp`), partial B-Tree / GIN index eligibility (`index_selection.cpp`, `physical_gin_candidates.cpp`), and partial `IndexStats` gating (`selectivity_extended.cpp`).
- **Per-Index Optimizer Statistics (`TableStatsPb::index_stats`, `catalog.proto` tag `5`, message `IndexStatsPb`)**: Stores `indexed_row_count`, `indexed_frac`, and `expr_key_stats[]` (`col_id` = 0-based `key_pos` in `key_columns`) for expression and partial indexes so subset distributions never contaminate unrelated queries.
- **Shared Immutability & Dependency Validator (`src/binder/expr_immutability.{hpp,cpp}`)**: Validates `GENERATED ALWAYS AS (...) STORED` expressions, expression index keys, and partial index predicates uniformly — rejecting subqueries, aggregates, window functions, `GROUPING(...)`, outer column refs, `$n` params, non-`IMMUTABLE` functions, timezone-dependent `TIMESTAMPTZ` casts, hidden `_rowid`, and generated-column chaining — while collecting sorted deduplicated base `col_id`s for `UPDATE` dirty propagation and `ALTER TABLE DROP/RENAME/ALTER TYPE` tracking.

---

## 3. Inline Transactional `GIN` Indexes (`USING gin`)

Unlike RockSQL's 5 asynchronous sidecar engines (`COLUMNAR_REPLICA`, `VECTOR_INDEX`, `TEXT_INDEX`, `GRAPH_INDEX`, `SPATIAL_INDEX`), **`USING gin` is an inline synchronous RocksDB index stored in `cf_index`** alongside B-Tree secondary indexes (`src/catalog/index_am.hpp`, `pg_am.oid = 2742`, `GinIndexSpec`). Every `INSERT` / `UPDATE` / `DELETE` maintains GIN postings atomically inside the same MVCC transaction — delivering immediate RYOW visibility, zero replication lag, full `SAVEPOINT` rollback, and native `SERIALIZABLE` SSI protection.

### 3.1 DDL & Prefix-Free Wire Key Tags (`src/common/types/jsonb_gin.{hpp,cpp}`)

```sql
-- Default opclass (`jsonb_ops`): accelerates @>, <@, ?, ?|, ?&, @?, @@, JSON_EXISTS
CREATE INDEX idx_orders_gin ON orders USING gin (doc);

-- Compact opclass (`jsonb_path_ops`): 9-byte 64-bit path+leaf hashes; faster for @> / @@ / @?
CREATE INDEX idx_orders_path ON orders USING gin (doc jsonb_path_ops);

-- Expression & partial GIN indexes
CREATE INDEX idx_tags_gin ON orders USING gin ((doc -> 'tags'));
CREATE INDEX idx_vip_gin  ON orders USING gin (doc jsonb_path_ops) WHERE status = 'active';
```

Every `cf_index` suffix key `[gin_key][pk_cols]` starts with a disjoint 1-byte tag and is strictly prefix-free within an index:

| Opclass | Tag Byte | Meaning / Payload | Supported Predicates |
| :--- | :---: | :--- | :--- |
| **`jsonb_ops`** (default) | `0x01` | Object key, array string element, or root scalar string (`<= 1024 B`, chunked) | `@>`, `<@`, `?`, `?|`, `?&`, `@?`, `@@`, `jsonb_path_exists[_tz]`, `jsonb_path_match[_tz]`, `JSON_EXISTS` |
| **`jsonb_ops`** | `0x02` | Same as `0x01` when `> 1024 B` (16B BE `XXH3_128bits` lossy hash) | Same (verified by residual recheck) |
| **`jsonb_ops`** | `0x03` | Direct object-property string value (`<= 1024 B`, chunked) | Same |
| **`jsonb_ops`** | `0x04` | Same as `0x03` when `> 1024 B` (16B BE `XXH3_128bits` lossy hash) | Same |
| **`jsonb_ops`** | `0x05` | Scalar JSON `null` (1B) | Same |
| **`jsonb_ops`** | `0x06` | Scalar JSON `bool` (2B: `0x00` false, `0x01` true) | Same |
| **`jsonb_ops`** | `0x07` | Scalar JSON number (canonical MemComparable prefix-free encoding) | Same |
| **`jsonb_path_ops`** | `0x10` | Fixed **9-byte** `[0x10][8B BE XXH3_64bits rolling path+leaf hash]` | `@>`, `<@`, `@?`, `@@`, `jsonb_path_exists[_tz]`, `jsonb_path_match[_tz]`, `JSON_EXISTS` |

`kMaxGinQueryTerms = 64`: wide `AND` trees retain the 64 most selective terms (sound because residual recheck verifies the superset); wide `OR` trees or over-budget trees degrade to `FULL_SCAN_REQUIRED`.

### 3.2 `JsonbColumnStats` (`ANALYZE`) & Cost-Based Optimizer

- `StatsAnalyzer` populates `ColumnStatsPb::jsonb_stats` (`JsonbColumnStatsPb`): `sampled_docs`, `avg_keys_per_doc`, `top_keys` (sorted frequent object keys + `default_unseen_key_freq`), and `top_path_vals` (sorted frequent 64-bit `jsonb_path_ops` hashes + `default_unseen_path_val_freq`).
- `PhysicalOptimizer` (`physical_gin_candidates.cpp`, `selectivity_jsonb.cpp`) competes `jsonb_path_ops`, `jsonb_ops`, B-Tree, PAX Columnar, and RowStore `SeqScan` plans, supporting generic prepared-statement caching (`PlanCacheManager`) with runtime fallback (`EMPTY_MATCH` / `FULL_SCAN_REQUIRED` for `'{}'` or `NULL` parameters).

### 3.3 Streaming `PhysicalGinIndexScan` & `TermCursor::Seek()` Stack (`src/execution/operators/gin_index_scan.cpp`)

1. **Selectivity-Ranked `BloomProbingAndCursor` (Pure-`TERM` Multi-Term `AND`)**:
   - Ranks `AND` terms rarest-first via live `JsonbColumnStats` and tag-selectivity priors (`0x10` hashes and `0x03`/`0x04`/`0x07` scalars before `0x06` bools and `0x01` keys).
   - Opens **only 1** RocksDB `TxnIterator` on the rarest driver term, pulling PKs in ramping `128 → 256` batches, and probes remaining terms rarest-first via sorted `txn_->MultiGet` using a zero-allocation `probe_arena_` filtered by `cf_index`'s **14-bit Whole-Key Full Bloom Filter**.
   - **SSI Parity**: Under `SERIALIZABLE`, registers `txn_->RecordSsiReadRange` across every probe term's posting range so phantom writes trigger `40001`.
   - **Adaptive Leapfrog Safety Valve**: If the driver scans `>= 256` postings with `< 10%` survival while postings remain, transitions strictly past `last_checked_pk + '\0'` to an adaptive Leapfrog `AndCursor` (zero duplicates, zero skipped rows).
2. **Adaptive Leapfrog `AndCursor` & `TermCursor::Seek()`**:
   - Used for compound `AND` trees containing nested `OR`s and as the safety-valve target.
   - `TermCursor::Seek()` probes up to 4 adjacent postings via `Next()` before issuing a full RocksDB `Seek()`.
   - `AndCursor` seeds its driver from the largest initial PK and dynamically promotes whichever cursor wins the most jumps (`jump_wins_`).
3. **Recheck & Telemetry**: Fetches candidate PKs via batched `txn_->MultiGet` (with batched `MultiGetBlobs` detoasting when needed), verifies the exact residual predicate, and reports `(gin: seeks=N postings=M candidates=K recheck_filtered=R)` in `EXPLAIN (ANALYZE, BUFFERS)`.

---

## 4. `TypeId::JSONPATH` Engine (`src/common/types/jsonpath*`)

RockSQL implements PostgreSQL 16/17 **`JSONPATH`** (`pg_type.oid = 4072`, `_jsonpath = 4073`). `JSONPATH` (and any `ARRAY`/`STRUCT` containing it) reports `IsOrderable() == false` and `IsHashable() == false` — matching PostgreSQL's lack of ordering/equality/hash opclasses.

- **Compiled IR & Cache (`jsonpath.hpp`)**: `CompiledJsonPath` compiles path programs once into an immutable arena with precompiled RE2 `like_regex` matchers and `.datetime(template)` parsers (`kMaxJsonPathNestingDepth = 256`, `kDefaultMaxJsonPathResultItems = 1 << 20`). `JsonPathCompileCache` embeds a zero-lock 1-slot cache on `ExpressionState` and `TableFuncState`.
- **`lax` / `strict` Modes & 3VL Semantics**:
  - `JsonPathOutcome::{FOUND, EMPTY, ERROR}` distinguishes non-empty matches, empty results, and structural/conversion errors cleanly for `ON EMPTY` / `ON ERROR` handling.
  - `JsonPathBool::{FALSE_VAL, TRUE_VAL, UNKNOWN}` implements SQL/JSON three-valued predicate logic (`jsonb_path_match` / `@@` maps `UNKNOWN` — or suppressed `22038` errors when `silent = true` — to SQL `NULL`; `jsonb_path_exists` / `@?` returns `true` iff `>= 1` item is produced, including boolean `false`, and `false` on empty or suppressed errors).
  - Supports `$`, `@`, `$vars`, `.key`, `.*`, `[0, 2 to last]`, `[*]`, `.**{m to n}`, filter predicates (`&&`, `||`, `!`, comparisons, `like_regex`, `starts with`, `exists(...)`, `is unknown`), arithmetic, and item methods (`.type()`, `.size()`, `.double()`, `.ceiling()`, `.floor()`, `.abs()`, `.bigint()`, `.integer()`, `.number()`, `.string()`, `.boolean()`, `.datetime([template])`, `.keyvalue()`).
- **Operators & Functions**: `@?`, `@@`, `jsonb_path_exists[_tz]`, `jsonb_path_match[_tz]`, `jsonb_path_query[_tz]`, `jsonb_path_query_array[_tz]`, `jsonb_path_query_first[_tz]`.
- **`jsonpath → GIN` Pushdown (`jsonpath_gin.cpp`)**:
  - Compiles conjunctive/disjunctive path equality and existence predicates (from `@?`, `@@`, `jsonb_path_exists[_tz]`, `jsonb_path_match[_tz]`, and `JSON_EXISTS`) into sound `GinQueryNode` plans for both `jsonb_ops` and `jsonb_path_ops`.
  - **Error-Parity Gate**: When `silent == false`, any error-capable path (`strict` mode, non-predicate root for `is_match`, or throwing top-level step) returns `FULL_SCAN_REQUIRED` so exact evaluation surfaces the proper SQLSTATE; when `silent == true`, both `lax` and `strict` push down safely.

---

## 5. `SQL/JSON` Constructors, Query Functions, Aggregates & `JSON_TABLE`

### 5.1 Constructors, Predicates & Query Functions

- **Constructors & Predicates**:
  - `JSON_OBJECT(k1: v1, ... [NULL | ABSENT ON NULL] [WITH | WITHOUT UNIQUE KEYS] [RETURNING JSONB])`
  - `JSON_ARRAY(v1, v2, ... [NULL | ABSENT ON NULL] [RETURNING JSONB])` and `JSON_ARRAY(SELECT ...)`
  - `JSON_SCALAR(expr)`, `JSON_SERIALIZE(expr [RETURNING TEXT|BYTEA])`
  - `IS [NOT] JSON [VALUE | ARRAY | OBJECT | SCALAR] [WITH | WITHOUT UNIQUE KEYS]`
- **Query Expressions**:
  - `JSON_EXISTS(doc, path [PASSING ...] [{TRUE | FALSE | UNKNOWN | ERROR} ON ERROR])` (GIN-indexable when scan-invariant)
  - `JSON_VALUE(doc, path [PASSING ...] [RETURNING type] [{NULL | ERROR | DEFAULT expr} ON EMPTY] [{NULL | ERROR | DEFAULT expr} ON ERROR])`
  - `JSON_QUERY(doc, path [PASSING ...] [RETURNING type] [{WITHOUT | WITH [CONDITIONAL | UNCONDITIONAL]} [ARRAY] WRAPPER] [{KEEP | OMIT} QUOTES [ON SCALAR STRING]] [{ERROR | NULL | EMPTY [ARRAY] | EMPTY OBJECT | DEFAULT expr} ON EMPTY/ERROR])`
- **Ordered SQL/JSON Aggregates (`src/function/builtins/agg_sql_json.cpp`)**:
  - `JSON_ARRAYAGG(val [ORDER BY ...] [NULL | ABSENT ON NULL] [RETURNING jsonb|text|bytea])` (`__sql_json_arrayagg`)
  - `JSON_OBJECTAGG(key : val [ORDER BY ...] [NULL | ABSENT ON NULL] [WITH | WITHOUT UNIQUE KEYS] [RETURNING jsonb|text|bytea])` (`__sql_json_objectagg`)
  - Both support parallel `Combine`, spillable `Serialize`/`Deserialize`, and **`OrderedAggTracker`** (`src/execution/operators/ordered_agg_tracker.cpp`) for exact `ORDER BY` aggregation inside `HashAgg` / `SortAgg`.

### 5.2 Streaming `JSON_TABLE` (`PhysicalJsonTableSource`, `src/execution/operators/json_table_operator.hpp`)

`FROM [LATERAL] JSON_TABLE(...)` streams nested semi-structured documents directly into relational rows in $O(\text{depth})$ memory:

- **Recursive `PlanCursor` Tree**: Mirrors `PhysicalJsonTablePlanNode` levels directly (no full output materialization), implementing PostgreSQL 17/18 parent `LEFT OUTER` + sibling `NESTED [PATH]` `UNION` semantics (up to depth 64).
- **Column Kinds & Features**: `FOR ORDINALITY` (`INT4` 1-based per parent scope), regular scalar columns, `FORMAT JSON` (`WRAPPER` / `QUOTES` / `EMPTY ARRAY` / `EMPTY OBJECT`), `EXISTS` boolean columns, isolated top-level vs column-level `ON EMPTY` / `ON ERROR`, lazy `DEFAULT <expr>` evaluation, per-parent-item caching for non-volatile columns, implicit `LATERAL` correlation, `CREATE VIEW` round-trip serialization, fault-preserving `projected_columns` pruning, `OperatorMemoryPool` tracking, and cooperative cancellation.

---

## 6. `TOAST` & `cf_blob` Integrated BlobDB (`src/storage/toast_codec.{hpp,cpp}`)

Large variable-length `JSONB`, `TEXT`, `BYTEA`, and `GEOMETRY` payloads (`IsToastEligibleType()`) are transparently compressed and externalized out-of-line so `cf_data` stays compact and narrow scans stay fast.

### 6.1 Inline & External Wire Format + Table Reloptions

```sql
CREATE TABLE documents (
  id   BIGINT PRIMARY KEY,
  meta JSONB NOT NULL,
  body JSONB NOT NULL
) WITH (
  toast_threshold   = 4096,    -- 0 disables externalization; else 256..16777216 B (default: 4096)
  toast_compression = 'lz4'    -- 'lz4' (default) | 'zstd' | 'none'
);
```

Every column with its `toast_bitmap` bit set starts with a 1-byte `ToastCellTag` (rows with zero toasted cells omit `toast_bitmap` completely via `RowCodec` bit-15 compact encoding):

1. **`INLINE_COMPRESSED` (`tag = 0x01`, `6 + N` bytes)**:
   `[tag=0x01: 1B][codec: 1B][raw_size: 4B LE][compressed_bytes: N B]`
   Applied starting at `inline_compress_min = 1024` bytes (clamped to `toast_threshold` when `0 < toast_threshold < 1024`). Self-contained inside `cf_data` — decompresses with zero `cf_blob` I/O.
2. **`EXTERNAL_POINTER` (`tag = 0x02`, fixed `28` bytes)**:
   `[tag=0x02: 1B][codec: 1B][reserved=0: 2B][raw_size: 4B LE][stored_size: 4B LE][storage_id: 4B LE][col_id: 4B LE][blob_id: 8B LE]`
   Points to the exact **17-byte `cf_blob` key**: `[0x04][storage_id: 4B BE][col_id: 4B BE][blob_id: 8B BE]`. Max decompressed cap: `256 MiB` (`kMaxDecompressedBytes`).

### 6.2 Non-UDT `cf_blob` Configuration (`src/storage/rocks_engine.cpp`)

- **Integrated BlobDB**: `cf_blob` uses plain non-UDT `BytewiseComparator()` with `enable_blob_files = true`, **`min_blob_size = 1024`**, `blob_file_size = 256 MiB` (configurable down to `64 KiB` for tests), **`blob_compression_type = kNoCompression`** (prevents double-compression since `ToastCodec` already applies LZ4/ZSTD), and `blob_cache = nullptr` (keeps hot `cf_data` blocks in the shared LRU cache).
- **SST & Prefix Tuning**: **9-byte fixed prefix extractor** (`[0x04][storage_id: 4B][col_id: 4B]`), **10-bit Whole-Key Full Bloom Filter**, **4 KiB** index SST blocks, and all-level LZ4.
- **Blob GC Tuning**: `enable_blob_garbage_collection = true`, `blob_garbage_collection_age_cutoff = 0.25`, `blob_garbage_collection_force_threshold = 0.50`, `enable_blob_direct_write = false`.
- **Why Non-UDT**: Every `blob_id` is globally monotonic and immutable (never overwritten). Keeping `cf_blob` non-UDT prevents RocksDB Integrated BlobDB's bottommost UDT timestamp-zeroing hazard (`Key mismatch when reading blob`). MVCC snapshot retention for replaced/deleted blobs is enforced atomically via `cf_sys["blob_gc:<retire_ts_BE><blob_key>"]`, reclaimed strictly after `retire_ts <= safe_gc_ts` (`SIGKILL`-safe). O(1) `TRUNCATE`, `DROP TABLE`, and `DROP COLUMN` retire `[0x04][storage_id]` prefixes through `DeferredDropQueue`.

### 6.3 Zero-Amplification DML, Batched Detoasting & Sidecar Interop

- **Skip-Detoast `UPDATE` / Scans**: Queries ignoring a toasted column never touch `cf_blob`. `UPDATE` statements leaving a toasted column untouched copy its 28-byte `EXTERNAL_POINTER` (or `INLINE_COMPRESSED` cell) verbatim via `PreservedToastCell` with zero `cf_blob` read/write amplification.
- **Batched `MultiGetBlobs`**: Vectorized batch decoders collect all needed `EXTERNAL_POINTER`s and resolve them in one sorted `Transaction::MultiGetBlobs` call, surfacing `toast_fetches=N toast_bytes=M` in `EXPLAIN (ANALYZE, BUFFERS)`.
- **Sidecar Coexistence**: PAX columnar writers/compactors, `USING gin`, `USING bm25`, `USING trigram`, and `USING gist` transparently detoast referenced columns via `SnapshotToastResolver` (sidecar replay paths treat `ToastCodec::IsMissingBlobError` as a GC-induced rebuild trigger).

---

## 7. Verified Benchmark Highlights (`rocksql_bench_document_db`)

Measured on Apple Silicon (`-O2`, 10,000 × ~1 KB e-commerce JSONB docs; 2,000 × 24 KB docs for TOAST) via `python3 benchmarks/bench.py --suite document`:

| Workload | Latency | Throughput / Speedup |
| :--- | ---: | :--- |
| `JSONB` binary parse (1 KB) | `2.7 µs` | `370 MB/s` |
| `JSONB` `->` nested path lookup | `37 ns` | `27M ops/s` |
| `JSONB` `@>` binary containment | `460 ns` | `2.17M ops/s` |
| `GIN jsonb_path_ops @>` (Prepared / Simple) | `170 µs` / `183 µs` | `5.88k` / `5.46k QPS` (**17.4×–18.7× vs SeqScan**) |
| `GIN jsonb_ops @>` (Prepared / Simple) | `351 µs` / `366 µs` | `2.85k` / `2.73k QPS` (**8.7×–9.1× vs SeqScan**) |
| `GIN jsonb_ops ?` key exists (Prepared / Simple) | `89.7 µs` / `111 µs` | `11.15k` / `8.98k QPS` (**27.9×–34.6× vs SeqScan**) |
| `JSONPath @@` with GIN pushdown | `209 µs` | `4.79k QPS` (**18.9× vs SeqScan**) |
| `TOAST` narrow scan skipping 24 KB blob vs. inline | `0.87 ms` vs. `4.95 ms` | **5.7× faster** (`0` blob fetches) |
| `TOAST` zero-amp `UPDATE` on non-blob column | `41 µs` vs. `122 µs` | **3.0× faster** |
