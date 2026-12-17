# Document Database Stack (`JSONB`, Inline `GIN`, `JSONPath`, `SQL/JSON` & `TOAST`)

RockSQL provides a complete, PostgreSQL 16/17-compatible **SQL Document Database** stack built directly on its transactional MVCC row store (`cf_data`, `cf_index`, `cf_blob`) with zero external document-store silos and full compatibility with relational joins, `SERIALIZABLE` SSI, PAX columnar replicas, HNSW vector search, BM25 full-text search, and trigram/graph indexes in a single ACID snapshot.

Related documentation:
- [RocksDB Row Store & `cf_blob` TOAST Storage](../storage/row-store.md)
- [SQL Dialect, Types & Error Reference](../query/sql-reference.md)
- [Query Optimizer, Statistics & Plan Cache](../query/optimizer.md)
- [Vectorized Execution Engine](../query/execution-engine.md)
- [Benchmarking Architecture](../development/benchmarking.md)
- [Hands-On Document DB Example (`15_document_db_jsonb_gin_sqljson_toast.sql`)](../../examples/15_document_db_jsonb_gin_sqljson_toast.sql)

---

## Architecture Overview

RockSQL's document stack spans five cohesive layers:

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ SQL Surface: JSONB operators & functions · jsonpath (@?, @@, jsonb_path_*)   │
│              SQL/JSON (JSON_OBJECT/ARRAY/EXISTS/VALUE/QUERY) · JSON_TABLE    │
├──────────────────────────────────────────────────────────────────────────────┤
│ Optimizer & Stats: ANALYZE JsonbColumnStats (top_keys / top_path_vals)       │
│                    GIN CBO costing (jsonb_ops vs jsonb_path_ops vs SeqScan)  │
│                    JSONPath -> GIN pushdown · JSON_TABLE column pruning      │
├──────────────────────────────────────────────────────────────────────────────┤
│ Execution Engine: Zero-DOM Binary JSONB · Streaming PhysicalGinIndexScan     │
│   • BloomProbingAndCursor (1 driver + 14-bit Bloom MultiGet + Leapfrog valve)│
│   • Streaming JsonTableScan (recursive NESTED PATH, LATERAL, lazy DEFAULT)   │
│   • Batched MultiGetBlobs detoasting + UPDATE skip-detoast (zero-amp DML)    │
├──────────────────────────────────────────────────────────────────────────────┤
│ Storage (RocksDB 5-CF):                                                      │
│   • cf_data  (UDT): inline JSONB + 25-byte TOAST_POINTERs                    │
│   • cf_index (UDT): inline transactional GIN postings (14-bit Whole-Key BF)  │
│   • cf_blob  (Non-UDT Integrated BlobDB): LZ4/ZSTD compressed large payloads │
│   • cf_sys   (Non-UDT): atomic MVCC-deferred `blob_gc:<retire_ts_BE><key>`   │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 1. Native Binary `JSONB` Engine (`src/common/types/jsonb*`)

RockSQL stores `JSONB` (`pg_type.oid = 3802`) in a self-contained, zero-DOM canonical binary format (`src/common/types/jsonb_codec.cpp`, `jsonb_ops.cpp`):

- **Zero-DOM Random Access**:
  - Objects store deduplicated, length-first-then-lexicographically sorted key offsets (`O(log K)` binary search per `->` / `->>` / `#>` / `#>>` lookup without parsing the document).
  - Arrays store fixed-width element offsets (`O(1)` indexing with PostgreSQL negative-index support, e.g. `doc->-1`).
  - Numbers preserve exact decimal precision (arbitrary-precision canonical decimal representation supporting `NUMERIC` / `INT8` / `FLOAT8` parity and exact `=` / `<` ordering).
- **Operators & Functions**:
  - Extraction & navigation: `->`, `->>`, `#>`, `#>>`.
  - Containment & key existence: `@>`, `<@`, `?`, `?|`, `?&`.
  - Mutation & deletion: `||`, `-` (key, array index, `TEXT[]`), `#-`, `jsonb_set`, `jsonb_set_lax`, `jsonb_insert`, `jsonb_strip_nulls`.
  - Inspection & construction: `jsonb_typeof`, `jsonb_array_length`, `jsonb_pretty`, `jsonb_build_object`, `jsonb_build_array`, `to_jsonb`, `row_to_json`, `array_to_json`.
  - Table-valued expansion (including `WITH ORDINALITY`): `jsonb_each`, `jsonb_each_text`, `jsonb_object_keys`, `jsonb_array_elements`, `jsonb_array_elements_text`, `jsonb_to_record`, `jsonb_to_recordset`, `jsonb_populate_record`, `jsonb_populate_recordset`.
  - Aggregates: `jsonb_agg`, `jsonb_object_agg` (with `ORDER BY`, `FILTER`, `DISTINCT`, and spillable hash/sort support).

---

## 2. Inline Transactional `GIN` Indexes (`USING gin`)

Unlike RockSQL's asynchronous sidecar indexes (`HNSW`, `BM25`, `TRIGRAM`, `GRAPH`), **`USING gin` is an inline synchronous RocksDB index stored in `cf_index`** alongside B-Tree secondary indexes (`src/catalog/index_am.hpp`, `pg_am.oid = 2742`). Every `INSERT` / `UPDATE` / `DELETE` maintains GIN postings atomically inside the same MVCC transaction—delivering immediate RYOW visibility, zero replication lag, full `SAVEPOINT` rollback, and native `SERIALIZABLE` SSI protection.

### 2.1 DDL & Operator Classes

```sql
-- Default opclass (`jsonb_ops`): accelerates @>, <@, ?, ?|, ?&, @?, @@, JSON_EXISTS
CREATE INDEX idx_orders_gin ON orders USING gin (doc);

-- Compact opclass (`jsonb_path_ops`): 9-byte 64-bit path+leaf hashes; smaller & faster for @> / @@ / @?
CREATE INDEX idx_orders_path ON orders USING gin (doc jsonb_path_ops);

-- Expression & partial GIN indexes
CREATE INDEX idx_tags_gin ON orders USING gin ((doc -> 'tags'));
CREATE INDEX idx_vip_gin ON orders USING gin (doc jsonb_path_ops) WHERE status = 'active';
```

| Operator Class | Key Format (`src/common/types/jsonb_gin.cpp`) | Supported Predicates | Trade-off |
| :--- | :--- | :--- | :--- |
| **`jsonb_ops`** (default) | Typed prefix-free tags (`0x01`/`0x02` key/elem, `0x03`/`0x04` obj string val, `0x05` null, `0x06` bool, `0x07` canonical number) | `@>`, `<@`, `?`, `?|`, `?&`, `@?`, `@@`, `jsonb_path_exists[_tz]`, `jsonb_path_match[_tz]`, `JSON_EXISTS` | Supports key-existence (`?`/`?|`/`?&`); larger posting volume for deeply nested docs |
| **`jsonb_path_ops`** | Fixed 9-byte `[0x10][8B BE XXH3 rolling path+leaf hash]` | `@>`, `<@`, `@?`, `@@`, `jsonb_path_exists[_tz]`, `jsonb_path_match[_tz]`, `JSON_EXISTS` | ~2–4× fewer postings & faster multi-predicate `@>` intersection; does not accelerate `?` |

### 2.2 Statistics (`ANALYZE`) & Cost-Based Optimizer

- `StatsAnalyzer` (`src/execution/stats/stats_analyzer.cpp`) samples `JSONB` columns during `ANALYZE` and populates `ColumnStats::jsonb_stats` (`JsonbColumnStats`):
  - `top_keys`: sorted frequent object key frequencies (`[0.0, 1.0]`) + `default_unseen_key_freq`.
  - `top_path_vals`: sorted frequent 64-bit `jsonb_path_ops` hashes + `default_unseen_path_val_freq`.
- The `PhysicalOptimizer` (`src/optimizer/physical_optimizer.cpp`) enumerates candidate GIN plans alongside B-Tree, PAX Columnar, and RowStore `SeqScan` plans, automatically preferring `jsonb_path_ops` over `jsonb_ops` for selective containment and `jsonpath` predicates, and supporting generic prepared-statement plan caching (`PlanCacheManager`) with runtime fallback (`EMPTY_MATCH` / `FULL_SCAN_REQUIRED` for `'{}'` or `NULL` parameters).

### 2.3 Streaming Execution & Bloom-Probing Intersection (`src/execution/operators/gin_index_scan.cpp`)

`PhysicalGinIndexScan` evaluates query trees (`TERM`, `AND`, `OR`) directly over `cf_index` with zero full-posting-list buffering:

1. **Selectivity-Ranked `BloomProbingAndCursor` (Pure-`TERM` Multi-Term `AND`)**:
   - Ranks `AND` terms rarest-first using live `JsonbColumnStats` (`GetLiveTableStats`) and tag-selectivity priors (`0x10` hashes and `0x03`/`0x04`/`0x07` scalar values before `0x06` bools and ubiquitous `0x01` keys).
   - Opens **only 1** RocksDB `TxnIterator` on the rarest driving term and pulls PKs in ramping `128 → 256` batches.
   - Cascades remaining probe terms rarest-first via sorted `txn_->MultiGet` using a flat zero-allocation `probe_arena_`, rejecting non-matching PKs in `O(1)` inside `cf_index`'s **14-bit Whole-Key Full Bloom Filter** and short-circuiting as soon as a batch empties.
   - **SSI Parity**: Under `SERIALIZABLE`, registers `txn_->RecordSsiReadRange` across every probe term's posting range so phantom writes to any secondary term trigger `SQLSTATE 40001`.
   - **Adaptive Leapfrog Safety Valve**: If the initial driver scans `>= 256` postings with `< 10%` survival while postings remain, seamlessly transitions strictly after `last_checked_pk + '\0'` to an adaptive Leapfrog `AndCursor` (zero duplicates, zero skipped rows).
2. **Adaptive Leapfrog `AndCursor` & `TermCursor::Seek()`**:
   - Used for compound `AND` trees (containing nested `OR`s) and as the safety-valve target.
   - `TermCursor::Seek()` probes up to 4 adjacent postings via `Next()` before issuing a full RocksDB `Seek()`.
   - `AndCursor` seeds its driver from the largest initial PK and dynamically promotes the cursor winning the most jumps (`jump_wins_`).
3. **Recheck & Telemetry**:
   - Candidate PKs are fetched in batches via `txn_->MultiGet`, decoded (with batched `MultiGetBlobs` detoasting when needed), and verified against the exact residual predicate.
   - `EXPLAIN (ANALYZE, BUFFERS)` reports `(gin: seeks=N postings=M candidates=K recheck_filtered=R)` (plus `toast_fetches=F toast_bytes=B` inside `(storage: ...)` when external blobs are read).

---

## 3. `SQL/JSON` `jsonpath` Engine (`src/common/types/jsonpath*`)

RockSQL implements the PostgreSQL 16/17 **`JSONPATH`** data type (`pg_type.oid = 4072`) and execution VM (`src/common/types/jsonpath_parser.cpp`, `jsonpath_eval.cpp`, `jsonpath_gin.cpp`):

- **Modes & Expressions**: `strict` and `lax` modes, root `$`, current `@`, named `$vars`, member access (`.key`, `.*`), array indexing/ranges (`[0, 2 to last]`, `[*]`), recursive descent (`.**`, `.**{m to n}`), filter expressions (`? (...)` with `&&`, `||`, `!`, `==`, `!=`, `<`, `<=`, `>`, `>=`, `like_regex`, `starts with`, `exists(...)`, `is unknown`), arithmetic, and item methods (`.type()`, `.size()`, `.double()`, `.ceiling()`, `.floor()`, `.abs()`, `.bigint()`, `.integer()`, `.number()`, `.string()`, `.boolean()`, `.datetime([template])`, `.keyvalue()`).
- **Operators & Built-in Functions**:
  - `@?` (`jsonb_path_exists`) and `@@` (`jsonb_path_match`).
  - `jsonb_path_exists`, `jsonb_path_match`, `jsonb_path_query`, `jsonb_path_query_array`, `jsonb_path_query_first` (plus `*_tz` timezone-aware variants).
- **`jsonpath → GIN` Pushdown**:
  - Compiles conjunctive/disjunctive path equality and existence predicates (e.g., `$.items[*] ? (@.tag == "flash" && @.sku == "SKU-0020")`, `$.region == "ap-east" && $.tier == "vip"`) into sound `GinQueryNode` plans targeting both `jsonb_ops` and `jsonb_path_ops`, with exact VM recheck on fetched candidates.

---

## 4. `SQL/JSON` Constructors, Query Functions & `JSON_TABLE`

### 4.1 Scalar Constructors & Query Expressions

- **Constructors**:
  - `JSON_OBJECT(k1: v1, ... [NULL | ABSENT ON NULL] [WITH | WITHOUT UNIQUE KEYS] [RETURNING JSONB])`
  - `JSON_ARRAY(v1, v2, ... [NULL | ABSENT ON NULL] [RETURNING JSONB])` and `JSON_ARRAY(SELECT ...)`
  - `JSON_OBJECTAGG(key : val [NULL | ABSENT ON NULL] [WITH | WITHOUT UNIQUE KEYS])`
  - `JSON_ARRAYAGG(val [ORDER BY ...] [NULL | ABSENT ON NULL])`
  - `JSON_SCALAR(expr)`, `JSON_SERIALIZE(expr [RETURNING TEXT|BYTEA])`, `IS [NOT] JSON [VALUE | ARRAY | OBJECT | SCALAR] [WITH | WITHOUT UNIQUE KEYS]`
- **Query Expressions**:
  - `JSON_EXISTS(doc, path [PASSING ...] [{TRUE | FALSE | UNKNOWN | ERROR} ON ERROR])` (GIN-indexable when scan-invariant)
  - `JSON_VALUE(doc, path [PASSING ...] [RETURNING type] [{NULL | ERROR | DEFAULT expr} ON EMPTY] [{NULL | ERROR | DEFAULT expr} ON ERROR])`
  - `JSON_QUERY(doc, path [PASSING ...] [RETURNING type] [{WITHOUT | WITH [CONDITIONAL | UNCONDITIONAL]} [ARRAY] WRAPPER] [{KEEP | OMIT} QUOTES [ON SCALAR STRING]] [{ERROR | NULL | EMPTY [ARRAY] | EMPTY OBJECT | DEFAULT expr} ON EMPTY/ERROR])`

### 4.2 Streaming `JSON_TABLE` (`PhysicalJsonTableScan`)

`FROM [LATERAL] JSON_TABLE(...)` projects nested semi-structured JSON documents directly into relational rows (`src/execution/operators/json_table_scan.cpp`):

- Supports `FOR ORDINALITY` (`INT4` 1-based counter per parent scope), regular scalar columns, `FORMAT JSON` columns (`WRAPPER` / `QUOTES` / `EMPTY ARRAY` / `EMPTY OBJECT`), `EXISTS` boolean columns, recursive `NESTED [PATH]` hierarchies (parent `LEFT OUTER` + sibling `UNION`, depth up to 64), lazy `DEFAULT` expressions, implicit `LATERAL` correlation with upstream tables, `CREATE VIEW` round-trip serialization, and fault-preserving column pruning.

---

## 5. `TOAST` & `cf_blob` Integrated BlobDB (`src/storage/toast_codec.*`)

Large variable-length `JSONB`, `TEXT`, and `BYTEA` payloads are transparently compressed and externalized out-of-line so `cf_data` stays compact and narrow-column scans remain fast.

### 5.1 Storage Layout & Table Reloptions

```sql
CREATE TABLE documents (
  id   BIGINT PRIMARY KEY,
  meta JSONB NOT NULL,
  body JSONB NOT NULL
) WITH (
  toast_threshold   = 2048,    -- 0 disables TOAST; else 256..16777216 B (default: 4096)
  toast_compression = 'lz4'    -- 'lz4' (default) | 'zstd' | 'none'
);
```

- **25-Byte Inline `TOAST_POINTER`**: Stored inside `cf_data` row payloads whenever a column exceeds `toast_threshold`:
  `[0xFE tag (1B)][flags/codec (1B)][raw_len (4B)][stored_len (4B)][storage_id (4B)][blob_id (8B)][col_id (3B)]` (pointing to `[0x04][storage_id:4B][blob_id:8B]` in `cf_blob`).
- **Non-UDT `cf_blob` + Atomic MVCC-Deferred GC**:
  - `cf_blob` uses plain `BytewiseComparator` with RocksDB **Integrated BlobDB** (`enable_blob_files = true`, `min_blob_size = 2048`, `enable_blob_garbage_collection = true`), keeping immutable `.blob` files free of UDT timestamp-stripping hazards during bottommost compaction.
  - Because every `blob_id` is monotonically unique (`AllocateToastBlobIds`), old MVCC row versions remain safely readable until `MvccGc` advances `full_history_ts_low`.
  - When a row is `UPDATE`d (replacing a blob) or `DELETE`d, the transaction atomically writes a retirement marker `cf_sys["blob_gc:<retire_ts_BE><blob_key>"]` in the same commit batch. Once `retire_ts < safe_gc_ts`, `MvccGc::ReclaimRetiredBlobs()` deletes the obsolete `cf_blob` entries and their `cf_sys` markers idempotently (`SIGKILL`-safe).
  - O(1) `TRUNCATE`, `DROP TABLE`, and `DROP COLUMN` retire entire `[0x04][storage_id]` prefixes through `DeferredDropQueue` without scanning individual blobs.

### 5.2 Zero-Amplification DML & Batched Detoasting

- **Skip-Detoast `UPDATE` / `SeqScan` / `IndexScan` / `GinIndexScan`**:
  - Queries that do not read a toasted column never touch `cf_blob`.
  - `UPDATE` statements that leave a toasted column untouched (`UPDATE docs SET meta = ... WHERE id = 42`) copy the 25-byte `TOAST_POINTER` directly without reading or rewriting the multi-KB blob (**zero read/write amplification**).
- **Batched `MultiGetBlobs`**:
  - `DecodeLiveRowBatchColumnsToChunk` collects every needed `TOAST_POINTER` across a vectorized batch and resolves them in a single sorted `Transaction::MultiGetBlobs` call against `cf_blob`, surfacing `toast_fetches=N toast_bytes=M` in `EXPLAIN (ANALYZE, BUFFERS)`.
- **Full HTAP & Multi-Modal Coexistence**:
  - PAX columnar replicas, `USING gin`, `USING bm25`, and `USING trigram` backfills/sync paths transparently detoast referenced columns while preserving strict single-snapshot MVCC visibility.

---

## 6. Verified Benchmark Highlights (`rocksql_bench_document_db`)

Measured on Apple Silicon (`-O2`, 10,000 × ~1 KB e-commerce JSONB docs for Stages 1–4; 2,000 × 24 KB docs for Stage 5 TOAST) via `python3 benchmarks/bench.py --suite document`:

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
