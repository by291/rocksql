# SQL Reference

RockSQL embeds PostgreSQL 16's C SQL parser (`libpg-query`) behind a protocol-agnostic internal AST (`src/parser/`) and speaks the PostgreSQL v3 wire protocol (`server_version = "16.0 (RockSQL 0.2.0)"`, `version() = "PostgreSQL 16.0 (RockSQL 0.2.0)"`). This reference specifies every supported data type, implicit coercion rule, DDL and DML statement, analytical SQL construct, built-in function, `EXPLAIN` annotation, and PostgreSQL `SQLSTATE` error code implemented in `0.2.0`.

Related documentation:
- [Architecture Overview](../architecture/overview.md)
- [Transactional DDL](../storage/ddl.md)
- [Declarative Partitioning](../storage/partitioning.md)
- [Low-Latency KV Engine (`cf_kv`)](../storage/kv-engine.md)
- [Query Optimizer](./optimizer.md)
- [Execution Engine](./execution-engine.md)
- [Time-Series Analytics & Continuous Aggregates](./timeseries-cagg.md)
- [Native PAX Columnar Storage](../indexes/columnar-pax.md)
- [Spatial HTAP (`GEOMETRY` & `USING gist`)](../indexes/spatial-htap.md)
- [Document DB (`JSONB`, `GIN`, `JSONPath`, `SQL/JSON`, `TOAST`)](../indexes/document-jsonb-gin.md)
- [Native HNSW Vector Index](../indexes/vector-hnsw.md)
- [Native BM25 Full-Text Index](../indexes/fulltext-bm25.md)
- [Native Trigram Inverted Index](../indexes/trigram-index.md)
- [Native CSR/CSC Graph Index](../indexes/graph-csr.md)
- [MVCC Transaction Engine](../storage/transactions.md)
- [PostgreSQL v3 Wire Protocol](../server/wire-protocol.md)
- [Observability](../operations/observability.md)

---

## 1. Data Types & Type System

All **18 concrete SQL types** (`20` `TypeId` enums in `src/common/types/type.hpp` including internal sentinels `INVALID` and `SQL_NULL`) are supported end-to-end across RocksDB row storage (`RowCodec`), MemComparable index keys (`KeyCodec`), native PAX v2 columnar storage, vectorized execution (`DataChunk`), disk spilling (`SpillEngine`), and PostgreSQL v3 text wire encoding.

### 1.1 Supported Types, Physical Layouts & PostgreSQL OIDs

| SQL Type & Aliases | `TypeId` | Scalar PG OID | Array PG OID | Default Width | Physical Representation & Semantic Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `BOOLEAN`, `BOOL` | `BOOLEAN` | `16` | `1000` (`_bool`) | 1 B | 1-byte boolean (`true` / `false`). |
| `INT4`, `INT`, `INTEGER`, `INT2`, `SMALLINT` | `INT4` | `23` | `1007` (`_int4`) | 4 B | Signed 32-bit integer (`int32_t`). `SMALLINT`/`INT2` map to `INT4`. |
| `INT8`, `BIGINT`, `OID`, `REGCLASS`, `REGTYPE`, `REGNAMESPACE`, `REGPROC`, `REGROLE`, etc. | `INT8` | `20` | `1016` (`_int8`) | 8 B | Signed 64-bit integer (`int64_t`). Catalog `reg*` casts resolve names to `INT8` OIDs in the Binder. |
| `FLOAT8`, `DOUBLE PRECISION`, `FLOAT`, `FLOAT4`, `REAL` | `FLOAT8` | `701` | `1022` (`_float8`) | 8 B | IEEE-754 64-bit double (`double`). `REAL`/`FLOAT4` map to `FLOAT8`. |
| `NUMERIC[(p[, s])]`, `DECIMAL[(p[, s])]` | `NUMERIC` | `1700` | `1231` (`_numeric`) | 16 B | Fixed-point signed 128-bit integer (`Int128`). Valid bounds: `1 <= p <= 38`, `0 <= s <= p` (`2^127 - 1 ≈ 1.70e38`). Bare `NUMERIC` defaults to `NUMERIC(18, 6)`. |
| `TEXT`, `VARCHAR[(n)]`, `CHAR[(n)]`, `NAME` | `TEXT` | `25` | `1009` (`_text`) | 32 B | UTF-8 variable-length string backed by `VectorBuffer`'s `StringHeap`. |
| `BYTEA` | `BYTEA` | `17` | `1001` (`_bytea`) | 32 B | Arbitrary byte sequence; PostgreSQL `\x...` hex wire format. |
| `DATE` | `DATE` | `1082` | `1182` (`_date`) | 4 B | Signed 32-bit days since PostgreSQL epoch `2000-01-01`. |
| `TIMESTAMP [WITHOUT TIME ZONE]` | `TIMESTAMP` | `1114` | `1115` (`_timestamp`) | 8 B | Signed 64-bit microseconds since `2000-01-01 00:00:00`. |
| `TIMESTAMPTZ`, `TIMESTAMP WITH TIME ZONE` | `TIMESTAMPTZ` | `1184` | `1185` (`_timestamptz`) | 8 B | Signed 64-bit UTC microseconds since `2000-01-01 00:00:00+00`; formatted and cast using session `timezone`. |
| `INTERVAL` | `INTERVAL` | `1186` | `1187` (`_interval`) | 16 B | 16-byte `PgInterval{int32_t months; int32_t days; int64_t usecs;}` (DST-aware `days` on `TIMESTAMPTZ` addition). |
| `UUID` | `UUID` | `2950` | `2951` (`_uuid`) | 16 B | 16-byte `PgUuid` in canonical big-endian RFC 4122 byte order; unsigned lexicographical compare matches `uuid_cmp`. |
| `JSONB` | `JSONB` | `3802` | `3807` (`_jsonb`) | 32 B | Canonical binary JSON parsed via `simdjson`; rejects `\u0000` with `22P05`. |
| `JSONPATH` | `JSONPATH` | `4072` | `4073` (`_jsonpath`) | 32 B | Validated canonical PostgreSQL 16/17 SQL/JSON Path expression; non-orderable and non-hashable (`ORDER BY`, `GROUP BY`, `DISTINCT`, `=`, `<`, `PK`/`UNIQUE`/B-Tree rejected recursively across `jsonpath`, `jsonpath[]`, and structs containing `jsonpath`). |
| `VECTOR(d)` | `VECTOR` | `6000` | `6001` (`_vector`) | 32 B | Fixed-dimension float32 embedding (`1 <= d <= 16000`); accelerated by `USING hnsw`. |
| `GEOMETRY[(Subtype[, srid])]` | `GEOMETRY` | `6010` | `6011` (`_geometry`) | 32 B | Canonical 40B-header `RSG1` binary geometry with optional subtype (`Point`/`LineString`/`Polygon`/Multi/Collection) & SRID typmod (e.g., `GEOMETRY(Point, 4326)`); powered by GEOS 3.15 C-API and accelerated by `USING gist` STR-Tree sidecar + PAX v2 `SpatialZoneMapPb`. |
| `T[]`, `T ARRAY` (recursive) | `ARRAY` | *(see Array OID)* | *(innermost elem OID; `2277` `anyarray` fallback)* | 64 B | First-class recursive `ARRAY<T>` backed by `ArrayTypeInfo`. Nested `T[][]` reports the innermost element's PG array OID (`int[][]` -> `1007`). |
| Named `CREATE TYPE ... AS (...)` / anonymous `ROW(...)`, `struct_pack(...)` | `STRUCT` | Named `type_id` (`>= 20000`) or `2249` (`record`) | `2287` (`_record`) | 64 B | First-class recursive `STRUCT<f1: T1, ...>` backed by `StructTypeInfo`. |

Two internal sentinel tags also exist in `TypeId`: `INVALID` (PG OID `0`, unresolved/incompatible expression) and `SQL_NULL` (PG OID `705` `UNKNOWNOID`, untyped `NULL` literal prior to contextual binding).

#### Key Type-System Invariants
- **Composite nesting limit**: `LogicalType::kMaxNestingDepth = 16` (`0` for scalars, `1` for 1D arrays or flat structs, `1 + max(child)` recursively).
- **128-bit `INTERVAL` comparison**: Structural `PgInterval::operator==` checks field-by-field identity, whereas SQL equality, ordering, `GROUP BY`, and `KeyCodec` compare via `IntervalTotalUsecs(iv) = Int128(months) * 30 * 86_400_000_000 + Int128(days) * 86_400_000_000 + Int128(usecs)` (`1 day = 24 hours`, `1 month = 30 days`), preventing 64-bit overflow across extreme ranges.
- **Storage-class distinction**:
  - `LogicalType::IsVarLenBytes()` is strictly `TEXT | BYTEA | JSONB | VECTOR | JSONPATH | GEOMETRY` (stored in `VectorBuffer`'s `StringHeap`).
  - `LogicalType::UsesCompactSlot()` is `IsVarLenBytes() || ARRAY || STRUCT` (stored in 16-byte `CompactStringSlot` entries inside `RowLayout` / `TupleDataCollection`).
- **Timezone-sensitivity guard**: `LogicalType::TypeContains(TypeId::TIMESTAMPTZ)` recursively checks scalar, array, and struct members so the optimizer never folds timezone-sensitive expressions into cached generic plans.

### 1.2 Implicit Coercion Lattices (`CommonSuperType`)

`CommonSuperType(LogicalType a, LogicalType b)` (`src/common/types/type.cpp`) is strictly commutative and governs binary operators, `CASE`, `COALESCE`, `UNION`/`INTERSECT`/`EXCEPT`, `ARRAY[...]` constructors, and foreign-key type compatibility:

1. **Null identity**: `SQL_NULL + T -> T`.
2. **Numeric lattice**: `INT4 -> INT8 -> NUMERIC(p, s) -> FLOAT8`.
   - When combining `NUMERIC` with `INT4` (treated as `(10, 0)`), `INT8` (treated as `(19, 0)`), or another `NUMERIC(p2, s2)`: `out_s = max(s1, s2)` and `out_p = min(max(p1 - s1, p2 - s2) + out_s, 38)`.
   - Any numeric paired with `FLOAT8` promotes to `FLOAT8`.
3. **Temporal lattice**: `DATE -> TIMESTAMP -> TIMESTAMPTZ`.
4. **Recursive `ARRAY` unification**: `ARRAY<A> + ARRAY<B> -> ARRAY<CommonSuperType(A, B)>`.
5. **Equal-arity `STRUCT` unification**:
   - Two distinct non-zero catalog OIDs -> `INVALID` (explicit cast required).
   - Identical non-zero OID -> that named type.
   - One named + one anonymous -> adopts the named type if every field unifies into the named field's exact type; otherwise emits an anonymous widened `STRUCT` with canonical field names `"f1".."fk"`.
   - Two anonymous structs -> preserves field names if all match identically; otherwise assigns canonical `"f1".."fk"`.
6. **All other cross-category pairs** -> `INVALID` (explicit `CAST(x AS T)` or `x::T` required).

---

## 2. Data Definition Language (DDL)

All DDL in RockSQL executes **transactionally** inside `TxnWriteBuffer` + `TxnDdlJournal` (UDT `cf_meta` `0x03` keys) and supports multi-statement `BEGIN ... CREATE/ALTER/DROP ... SAVEPOINT ... ROLLBACK`, with specific multi-phase/online operations that must run outside explicit transaction blocks (`SQLSTATE 25001`): online `ALTER TABLE ... SET/RESET (columnar_mode = ...)`, `ALTER TABLE ... SET (columnar_tier = 'cold' | 'hot')`, targeted `VACUUM <table>;`, `CREATE MATERIALIZED VIEW ... [WITH DATA]`, `REFRESH MATERIALIZED VIEW`, and `rocksql_refresh_continuous_aggregate(...)`. See [Transactional DDL](../storage/ddl.md) and [Declarative Partitioning](../storage/partitioning.md).

### 2.1 Tables, Partitioning, Constraints & Three-Mode Columnar Storage Options

```sql
CREATE TABLE [IF NOT EXISTS] [schema.]table_name (
    col_name type
        [NOT NULL | NULL]
        [DEFAULT expr]
        [GENERATED {ALWAYS | BY DEFAULT} AS IDENTITY [(sequence_options)]]
        [GENERATED ALWAYS AS (immutable_expr) STORED]
        [PRIMARY KEY]
        [UNIQUE]
        [CHECK (bool_expr)]
        [REFERENCES [ref_schema.]ref_table [(ref_col)]
            [ON DELETE fk_action] [ON UPDATE fk_action]],
    ...
    [, [CONSTRAINT name] PRIMARY KEY (col1, ...)]
    [, [CONSTRAINT name] UNIQUE (col1, ...)]
    [, [CONSTRAINT name] CHECK (bool_expr)]
    [, [CONSTRAINT name] FOREIGN KEY (c1, ...)
        REFERENCES [ref_schema.]ref_table [(r1, ...)]
        [ON DELETE fk_action] [ON UPDATE fk_action]]
)
[PARTITION BY {RANGE | LIST | HASH} (col_or_expr, ...)]
[USING {heap | pax}]
[WITH (
    columnar_mode = 'none' | 'replica' | 'tiered' | 'append_only',
    columnar_compression = 'zstd' | 'lz4' | 'none',
    columnar_row_group_rows = 1024..1048576,  -- default 65536
    columnar_order_by = 'col1 [ASC|DESC], ...', -- up to 32 1D MemComparable cols
    columnar_hot_replica = true | false,        -- TIERED only
    columnar_tier_after = '<interval>',         -- TIERED RANGE-partitioned only
    partition_interval = '<interval>' | '<int>',-- auto-interval RANGE partitioning
    retention = '<interval>',                   -- O(1) background TTL expiry
    toast_threshold = 0 | 256..16777216,        -- default 4096 (0 disables externalization)
    toast_compression = 'lz4' | 'zstd' | 'none' -- default 'lz4'
)];

-- Partition child management (RANGE / LIST / HASH / DEFAULT)
CREATE TABLE child_part PARTITION OF parent_tbl
    {FOR VALUES FROM (...) TO (...) | FOR VALUES IN (...) | FOR VALUES WITH (MODULUS m, REMAINDER r) | DEFAULT};
ALTER TABLE parent_tbl ATTACH PARTITION child_tbl FOR VALUES ...;
ALTER TABLE parent_tbl DETACH PARTITION child_tbl;
```

- **Keyless tables**: Tables without an explicit `PRIMARY KEY` automatically receive a hidden trailing `_rowid INT8 NOT NULL` primary key allocated from a durable 1,024-step sequence lease (user columns cannot be named `_rowid`).
- **`SERIAL` pseudo-types**: `SMALLSERIAL`/`SERIAL2`/`SERIAL`/`SERIAL4` expand to `INT4 NOT NULL DEFAULT nextval(...)` backed by an owned sequence; `BIGSERIAL`/`SERIAL8` expand to `INT8 NOT NULL DEFAULT nextval(...)`.
- **`IDENTITY` columns**: Supported on `INT4` and `INT8`. `GENERATED ALWAYS` rejects explicit user values with `428C9` unless `OVERRIDING SYSTEM VALUE` is specified.
- **Generated `STORED` columns**: `GENERATED ALWAYS AS (expr) STORED` materializes immutable single-row expressions into the base row across `INSERT`, `UPDATE`, `ON CONFLICT DO UPDATE`, `COPY FROM`, FK cascades, and `ALTER TABLE`. Expressions must be `IMMUTABLE`, free of subqueries/aggregates/window functions, and cannot reference other generated columns or `_rowid`. Explicit non-`DEFAULT` writes return `428C9`. (`GENERATED ... VIRTUAL` returns `0A000`.)
- **Foreign key actions**: `NO ACTION` (default), `RESTRICT`, `CASCADE`, `SET NULL`, and `SET DEFAULT` for both `ON DELETE` and `ON UPDATE` (`MATCH SIMPLE`; self-referencing FKs are supported). Referenced columns must match a `PRIMARY KEY` or `UNIQUE` constraint on the parent table, and each `(child, parent)` column pair must share a valid `CommonSuperType`.
- **Three-Mode Columnar & TOAST options (`0.2.0`)**: `columnar_mode` is the single authoritative columnar storage option (`'none' | 'replica' | 'tiered' | 'append_only'`; `pg_class.reloptions` always emits `columnar_mode=...`; see `CHANGELOG.md` for removed `0.1.0` options). `USING pax` (`pg_am.oid = 3301`) is PostgreSQL Table AM sugar for `columnar_mode = 'append_only'`. Note clause order on partitioned PAX tables: `PARTITION BY RANGE (...) USING pax WITH (...)`. Per-column TOAST (`JSONB`, `TEXT`, `BYTEA`, `GEOMETRY`) is configured via `toast_threshold` (`0` disables externalization to `cf_blob`; otherwise `256..16777216` bytes, default `4096`) and `toast_compression` (`'lz4'` default, `'zstd'`, or `'none'`). Unrecognized options or duplicate keys return `22023`. See [Columnar Engine](../indexes/columnar-pax.md) and [Declarative Partitioning](../storage/partitioning.md).
- **Explicitly unsupported `CREATE TABLE` clauses (`0A000`)**: `INHERITS`, `OF type`, `TABLESPACE`, `ON COMMIT`, `GENERATED ... VIRTUAL`, `DEFERRABLE` constraints, `NOT VALID` constraints, `UNIQUE NULLS NOT DISTINCT`, and `MATCH FULL`/`PARTIAL`. (`PARTITION BY` and `USING pax` are fully supported in `0.2.0`.)

### 2.2 `ALTER TABLE` — O(1) Metadata vs. Streaming Rewrite Matrix

`ALTER TABLE [IF EXISTS] [schema.]table_name action [, action ...]` supports multi-action chaining inside a single transaction. All streaming scans and rewrites check `ExecContext::CheckCancelled()` every 256 rows and honor `work_mem` / `RootMemoryPool` spilling.

| Action | Execution Path | Notes & Failure Codes |
| :--- | :--- | :--- |
| `RENAME TO new_name` | **O(1) metadata** | Freezes existing explicit PK name (`<table>_pkey`) into `pk_constraint_name`. |
| `RENAME [COLUMN] old TO new` | **O(1) metadata** | Automatically rewrites column references inside stored `CHECK`, `GENERATED STORED`, expression index, and partial index SQL strings. |
| `ALTER COLUMN c SET DEFAULT expr` / `DROP DEFAULT` | **O(1) metadata** | Never alters historical `missing_default_value` captured by earlier O(1) `ADD COLUMN`. |
| `ALTER COLUMN c DROP EXPRESSION [IF EXISTS]` | **O(1) metadata** | Converts a `GENERATED ALWAYS AS (...) STORED` column into a normal stored column while retaining existing values. |
| `ALTER COLUMN c DROP NOT NULL` | **O(1) metadata** | Rejected on primary key columns. |
| `ALTER COLUMN c SET NOT NULL` | **O(1)-RAM streaming validation** | Scans existing rows; fails with `23502` if any `NULL` is found. Stamps `not_null_commit_ts`. |
| `ADD COLUMN c type [NULL \| const/STABLE DEFAULT]` (non-PK) | **O(1) metadata** (`schema_version < 65535`, `schema_history.size() < 256`) | Persists `SchemaVersionEntry` and `missing_default_value` with zero `cf_data` writes; `RowCodec` v2 and `ColumnarScan` materialize missing columns transparently. |
| `DROP COLUMN c [CASCADE \| RESTRICT]` (non-PK) | **O(1) metadata** (`schema_version < 65535`, `schema_history.size() < 256`) | Enqueues only dropped-column indexes into `DeferredDropQueue`; adjusts `col_idx` on surviving indexes without rebuild. |
| `ADD CONSTRAINT ... CHECK (expr)` | **O(1)-RAM streaming validation** | Fails with `23514` on any violating row; stamps `created_commit_ts`. |
| `ADD CONSTRAINT ... UNIQUE (cols)` | **Streaming index backfill** | Backfills unique index in `cf_index`; fails with `23505` on duplicates. |
| `ADD CONSTRAINT ... FOREIGN KEY (...)` | **O(1)-RAM streaming validation** | Probes parent index/table; fails with `23503` on orphan child rows. |
| `DROP CONSTRAINT [IF EXISTS] name [CASCADE \| RESTRICT]` | **O(1) metadata** (CHECK/FK/UNIQUE) / **2-stage PK rewrite** (PK) | Dropping PK synthesizes `_rowid` and rewrites via `StreamRewritePkChangingTable`. |
| `ADD COLUMN ...` (volatile default, `GENERATED STORED`, `SERIAL`, `IDENTITY`, or 257th schema evolution) | **1-pass streaming rewrite** (`StreamRewriteNonPkTable`) | Rewrites rows in place without `ReadAllLiveRows`; resets `schema_history`. |
| `ALTER COLUMN c [SET DATA] TYPE new_type [USING expr]` (non-PK) | **1-pass streaming rewrite** | Validates cast/expression, rewrites rows and affected secondary indexes. |
| `ADD PRIMARY KEY`, `DROP PRIMARY KEY`, `DROP COLUMN <pk> CASCADE`, `ADD COLUMN ... PRIMARY KEY`, `ALTER COLUMN <pk> TYPE` | **2-stage spill-backed PK rewrite** (`StreamRewritePkChangingTable`) | Stages new rows in `RootMemoryPool`-tracked `SpillableRowStream`, checks `23505` duplicates, rebuilds all indexes. |
| `SET (columnar_mode = ..., ...)` / `RESET (...)` | **Online non-blocking backfill / metadata flip** | Must run outside explicit `BEGIN` (`25001`). Pre-builds `.pax` segments at snapshot `T` while concurrent OLTP runs, then commits atomically bumping only `replica_epoch` (not `schema_epoch`, so concurrent `REPEATABLE READ` writers do not abort with `40001`). Child tier flips use `SET (columnar_tier = 'cold' \| 'hot')`. |
| `SET (toast_threshold = ..., toast_compression = ...)` / `RESET (...)` | **O(1) metadata flip** | Supported both inside and outside explicit `BEGIN` blocks. Applies to future writes without rewriting existing rows and does not bump `schema_epoch`. |

### 2.3 `DROP TABLE`, `TRUNCATE`, `CTAS` & Other DDL Objects

- **`DROP TABLE [IF EXISTS] t1 [, t2 ...] [RESTRICT | CASCADE]`**: Transactional; enqueues physical `cf_data`, `cf_index`, and retired columnar (`columnar/`), HNSW vector (`vector_index/`), BM25/Trigram text (`text_index/`), CSR/CSC graph (`graph_index/`), and STR-Tree spatial (`spatial_index/`) sidecar directories into `DeferredDropQueue` for safe post-snapshot GC.
- **`TRUNCATE [TABLE] t1 [, t2 ...] [RESTART IDENTITY | CONTINUE IDENTITY] [RESTRICT | CASCADE]`**: **O(1)** physical `storage_id` swap. Appends the prior generation to `TableCatalogEntry::storage_history` so in-flight `REPEATABLE READ`/`SERIALIZABLE` readers continue seeing pre-truncate rows while new snapshots see an empty table.
- **`CREATE TABLE [IF NOT EXISTS] [schema.]t [(c1, ...)] AS <SELECT> [WITH [NO] DATA]`**: Creates table with inferred column types and populates atomically inside the same transaction (unless `WITH NO DATA`). `SELECT ... INTO` and `WITH (...)` options on CTAS return `0A000`.
- **Indexes**:
  ```sql
  CREATE [UNIQUE] INDEX [IF NOT EXISTS] idx_name
      ON [schema.]table_name [USING {btree | hnsw | bm25 | trigram | graph | gin | gist}]
      ({col_name | (immutable_expr)} [opclass] [ASC | DESC], ...)
      [WITH (option = value, ...)]
      [WHERE (immutable_predicate)];
  DROP INDEX [IF EXISTS] [schema.]idx_name [CASCADE | RESTRICT];
  ```
  - Explicit index names are required. **Seven index access methods** are supported (`pg_am` has 9 rows total: table AMs `heap`, `pax` + 7 index AMs): default `btree` (exact ordered/unique B-Tree in `cf_index`, supporting **expression keys** and **partial `WHERE` predicates**), inline transactional `gin` (`jsonb_ops` / `jsonb_path_ops` in `cf_index`), plus 5 sidecar index AMs — `hnsw` (vector ANN), `bm25` (full-text BM25/BM25F), `trigram` (substring/regex/similarity), `graph` (CSR/CSC traversal), and `gist` (STR-Tree spatial index; legacy `USING rtree` alias removed in `0.2.0`) — see [§8](#8-multi-modal-search-vectorhnsw-bm25jieba-trigram-graph-gin-spatial-kv-copy--listennotify).
  - Expression B-Tree indexes support canonical matching across equivalent spellings (`doc['a']['b']` <-> `doc->'a'->'b'`, `COALESCE`, `CAST`, commutative `AND`/`OR`), composite plain+expression keys, multi-range `IN` scans, and localized single-table `ORDER BY <expr> [ASC|DESC] [LIMIT k]` sort elision. Partial B-Tree indexes are matched automatically whenever the query's `WHERE` conjuncts provably imply the index predicate (and redundant implied filter conjuncts are eliminated).
  - Covering index-only scans are selected automatically by the optimizer whenever all referenced columns appear in a B-Tree index's non-expression key columns plus primary key columns (including composite expression and partial B-Tree indexes when their partial predicate is implied).
  - Explicitly rejected with `0A000`: `INCLUDE (...)`, explicit `NULLS FIRST`/`LAST`, `CONCURRENTLY`, `NULLS NOT DISTINCT`, `WITH (...)` on `btree` indexes, partial/expression clauses on sidecar indexes (`hnsw`/`bm25`/`trigram`/`graph`/`gist`), and unsupported methods (`hash`, `brin`, `spgist`). (`USING gin` and `USING gist` are fully supported in `0.2.0`.)
- **Schemas**: `CREATE SCHEMA [IF NOT EXISTS] name`, `ALTER SCHEMA old RENAME TO new`, `DROP SCHEMA [IF EXISTS] s1 [, s2 ...] [RESTRICT | CASCADE]`. Schema names starting with `pg_` are rejected with `42939`.
- **Views**: `CREATE [OR REPLACE] VIEW [schema.]v [(c1, ...)] AS <SELECT>`, `ALTER VIEW [IF EXISTS] v RENAME TO new_name`, `DROP VIEW [IF EXISTS] v1 [, v2 ...] [RESTRICT | CASCADE]`. Views capture `created_search_path` and are expanded at bind time.
- **Sequences**:
  ```sql
  CREATE SEQUENCE [IF NOT EXISTS] [schema.]seq
      [AS {INTEGER | BIGINT}] [INCREMENT [BY] n]
      [MINVALUE n | NO MINVALUE] [MAXVALUE n | NO MAXVALUE]
      [START [WITH] n] [CACHE n] [[NO] CYCLE]
      [OWNED BY {table.col | NONE}];
  ALTER SEQUENCE [IF EXISTS] [schema.]seq [... | RESTART [WITH n]];
  DROP SEQUENCE [IF EXISTS] [schema.]seq;
  ```
  Backed by 256-step durable sequence leases in `cf_sys` (`kMinSeqChunkSteps = 256`) so `nextval()` remains non-transactional and strictly monotonic across crashes.
- **Composite Types**: `CREATE TYPE [schema.]name AS (f1 t1, f2 t2, ...)` and `DROP TYPE [IF EXISTS] t1 [, t2 ...] [RESTRICT | CASCADE]`.
- **Extended Multi-Column Statistics**:
  ```sql
  CREATE STATISTICS [IF NOT EXISTS] [[schema.]stat_name]
      [(ndistinct, dependencies, mcv)]
      ON col1, col2 [, ... col8]
      FROM [schema.]table_name;
  DROP STATISTICS [IF EXISTS] [schema.]stat_name [, ...] [RESTRICT | CASCADE];
  ```
  Supports 2 to 8 table columns (`kMaxExtendedStatColumns = 8`). Omitting `(kinds)` collects all three (`ndistinct`, `dependencies`, `mcv`). Anonymous `CREATE STATISTICS ON c1, c2 FROM t` synthesizes a unique name automatically. Expressions are rejected with `0A000`.
- **Statistics & Maintenance**:
  - `ANALYZE [schema.table]`: Analyzes one table or all tables. Collects row count, `null_frac`, `ndv`, `min`/`max`, `avg_width`, up to `100` MCVs, up to `100`-bucket equi-depth histograms (reservoir size `30,000` rows), per-index expression-key and partial-index statistics (`IndexStats`: `indexed_row_count`, `indexed_frac`, and expression-key MCV/histogram/NDV summaries), and all attached extended statistics. Automatically switches from exact full scan to bounded multi-bucket range sampling when approximate table footprint exceeds `4 MiB`.
  - `VACUUM [schema.table];`: Bare `VACUUM` runs an immediate synchronous MVCC GC pass (`full_history_ts_low` advancement), reclaims eligible `DeferredDropQueue` physical key ranges and retired sidecar directories, and flushes/compacts all 5 sidecars via `SidecarCoordinator`. Targeted `VACUUM <table>;` compacts `APPEND_ONLY` (`USING pax`) staging/fragmented segments and `TIERED` cold `S_patch` overlays for that table (must run outside explicit `BEGIN` -> `25001`; `>1` tables, column lists, and options like `FULL`/`FREEZE`/`ANALYZE` return `0A000`).
- **Continuous Aggregate Materialized Views (`0.2.0`)**: `CREATE MATERIALIZED VIEW [IF NOT EXISTS] mv WITH (continuous = on, ...) AS <SELECT> [WITH [NO] DATA]`, `REFRESH MATERIALIZED VIEW [CONCURRENTLY] mv [WITH [NO] DATA]`, `ALTER MATERIALIZED VIEW ... SET/RESET/RENAME`, `DROP MATERIALIZED VIEW [CASCADE | RESTRICT]` (non-continuous matviews without `continuous = on` fail with `0A000`). See [Time-Series Analytics & Continuous Aggregates](./timeseries-cagg.md).

---

## 3. Data Manipulation (DML), Row Locking & Transactions

### 3.1 `INSERT`, `UPDATE`, `DELETE`

```sql
-- INSERT with optional CTEs, OVERRIDING, ON CONFLICT upsert, and RETURNING
[WITH [RECURSIVE] cte AS (...)]
INSERT INTO [schema.]table [AS alias] [(col1, ...)]
    [OVERRIDING {SYSTEM | USER} VALUE]
    {VALUES (expr, ...), ... | DEFAULT VALUES | <SELECT>}
    [ON CONFLICT [({col | (expr)}, ...) [WHERE predicate] | ON CONSTRAINT constraint_name]
        {DO NOTHING | DO UPDATE SET col = expr, ... [WHERE predicate]}]
    [RETURNING expr [AS alias], ...];

-- UPDATE with optional CTEs, FROM join, WHERE, and RETURNING
[WITH [RECURSIVE] cte AS (...)]
UPDATE [schema.]table [AS alias]
    SET col1 = expr1 [, col2 = expr2 ...]
    [FROM table_expr [, ...]]
    [WHERE predicate]
    [RETURNING expr [AS alias], ...];

-- DELETE with optional CTEs, USING join, WHERE, and RETURNING
[WITH [RECURSIVE] cte AS (...)]
DELETE FROM [schema.]table [AS alias]
    [USING table_expr [, ...]]
    [WHERE predicate]
    [RETURNING expr [AS alias], ...];
```

- **`ON CONFLICT` semantics**:
  - `ON CONFLICT DO NOTHING` (no arbiter) catches conflicts on the primary key or any unique index (`OnConflictArbiterKind::ANY_UNIQUE`).
  - `ON CONFLICT (elems) [WHERE predicate]` / `ON CONFLICT ON CONSTRAINT name` matches the table's explicit primary key or a unique index (including expression and partial unique indexes via canonical expression equality and predicate implication; `42P10` if no matching arbiter exists).
  - `DO UPDATE SET ...` exposes `EXCLUDED.<col>` referencing the proposed row and supports an optional `WHERE` filter (rows failing `WHERE` are left unmodified and omitted from `RETURNING`).
- **Halloween protection & row locking**: `UPDATE` and `DELETE` acquire pessimistic `EXCLUSIVE` row locks, evaluate PostgreSQL EvalPlanQual (EPQ) re-checks under `READ COMMITTED`, and enforce first-committer-wins (`40001`) under `REPEATABLE READ`/`SERIALIZABLE`. Subscripted or composite field assignment targets (`SET arr[1] = ...`) return `0A000`.

### 3.2 Pessimistic Row Locking (`SELECT ... FOR UPDATE / SHARE`)

```sql
SELECT ... FROM t1 [JOIN t2 ...] [WHERE ...]
    FOR {UPDATE | NO KEY UPDATE | SHARE | KEY SHARE}
    [OF table_or_alias [, ...]]
    [NOWAIT | SKIP LOCKED];
```

- `FOR UPDATE` and `FOR NO KEY UPDATE` acquire `RowLockMode::EXCLUSIVE`; `FOR SHARE` and `FOR KEY SHARE` acquire `RowLockMode::SHARE`.
- `NOWAIT` fails immediately with `55P03` (`lock_not_available`) if a conflicting lock is held; `SKIP LOCKED` skips contended rows instead of blocking; default blocks up to `lock_timeout` with automatic cross-layer Wait-For-Graph deadlock detection (`40P01`).

### 3.3 Transaction Control

```sql
BEGIN | START TRANSACTION
    [ISOLATION LEVEL {READ COMMITTED | REPEATABLE READ | SERIALIZABLE}]
    [READ ONLY | READ WRITE]
    [[NOT] DEFERRABLE];

SET TRANSACTION <characteristics>;
SET SESSION CHARACTERISTICS AS TRANSACTION <characteristics>;

SAVEPOINT sp_name;
ROLLBACK [WORK | TRANSACTION] TO [SAVEPOINT] sp_name;
RELEASE [SAVEPOINT] sp_name;

COMMIT [WORK | TRANSACTION] [AND [NO] CHAIN];
ROLLBACK [WORK | TRANSACTION] [AND [NO] CHAIN];
```

- Default session isolation level is `REPEATABLE READ` (snapshot isolation); `READ COMMITTED` refreshes the snapshot at every statement boundary; `SERIALIZABLE` enforces full PostgreSQL-compatible Serializable Snapshot Isolation (SSI) including `READ ONLY DEFERRABLE` safe snapshots and automatic `RO_SAFE` promotion. See [MVCC Transaction Engine](../storage/transactions.md).
- `SET TRANSACTION` must execute before any snapshot-consuming query and outside active savepoints (`25001` otherwise).

---

## 4. Analytical SQL Reference

### 4.1 Joins, `LATERAL`, `RangeJoin` & `ASOF` Join Patterns

- **Join types**: `INNER`, `LEFT [OUTER]`, `RIGHT [OUTER]`, `FULL [OUTER]`, `CROSS`, comma-joins, `ON <cond>`, and `USING (c1, ...)`. `NATURAL JOIN` is rejected with `0A000`.
- **`LATERAL`**: Supported on derived tables (`LATERAL (SELECT ...) AS alias`) and table-valued functions (`LATERAL unnest(...)`, `LATERAL generate_series(...)`). Correlated subqueries (`EXISTS`, `IN`, `NOT IN`, `= ANY`, `= ALL`, scalar `(SELECT ...)`, `ARRAY(SELECT ...)`) are unnested via Neumann-Kemper decorrelation whenever possible, falling back to `DependentJoin` otherwise.
- **`RangeJoin`**: Automatically selected by the physical optimizer for non-equi inequality or band/interval joins (optionally combined with equality keys):
  ```sql
  -- Band / interval RangeJoin: O((N + M) log M) via sorted Max-Hi interval index
  SELECT e.id, w.window_id
  FROM events e
  JOIN windows w
    ON e.tenant_id = w.tenant_id
   AND e.ts >= w.start_ts AND e.ts < w.end_ts;
  ```
- **Canonical `ASOF` Join Pattern**: Express nearest-timestamp lookups using PostgreSQL's `LEFT JOIN LATERAL ... ORDER BY ... LIMIT 1` idiom. The optimizer recognizes this pattern and lowers it directly to streaming O(1)-RAM `PhysicalAsOfJoinNode` instead of nested loops or quadratic decorrelation:
  ```sql
  -- Lowers to streaming AsOfJoin [LEFT] (equi=[t.sym = q.sym], asof=(q.ts <= t.ts))
  SELECT t.trade_id, t.ts, q.bid_price
  FROM trades t
  LEFT JOIN LATERAL (
      SELECT q.bid_price
      FROM quotes q
      WHERE q.sym = t.sym AND q.ts <= t.ts
      ORDER BY q.ts DESC
      LIMIT 1
  ) q ON true;
  ```

### 4.2 Common Table Expressions (`WITH` & `WITH RECURSIVE`)

```sql
WITH [RECURSIVE]
    cte1 [(c1, c2)] AS [[NOT] MATERIALIZED] (SELECT ...),
    cte2 AS (SELECT ... FROM cte1)
SELECT ... FROM cte2;
```

- `MATERIALIZED` forces a shared `CTEAnchor` + `CTEScan` DAG node; `NOT MATERIALIZED` forces inlining; omitting both enables cost-based CTE inlining (`enable_cost_based_cte = on`).
- `WITH RECURSIVE` supports both `UNION` (deduplicated fixpoint) and `UNION ALL` via `RecursiveUnion` + `WorkTableScan`. Violations of SQL recursive CTE rules (e.g., non-linear recursion or recursive reference inside `OUTER JOIN` nullable side / `GROUP BY`) return `42P19`.

### 4.3 Aggregation, `GROUPING SETS`, `FILTER` & `DISTINCT`

- **Multi-dimensional grouping**: `GROUP BY GROUPING SETS ((...), (...))`, `GROUP BY ROLLUP (a, b, c)`, `GROUP BY CUBE (a, b)`, and `GROUPING(a, b)` bitmask expression.
- **Filtered & distinct aggregates**: `SUM(amount) FILTER (WHERE status = 'paid')`, `COUNT(DISTINCT user_id)`, and `STRING_AGG(DISTINCT tag, ',')`.
- **Distinctness & Pagination**: `SELECT DISTINCT ...`, `ORDER BY expr [ASC | DESC] [NULLS FIRST | NULLS LAST]`, `LIMIT n`, `OFFSET m`, and `FETCH FIRST n ROWS ONLY`.
- **`DISTINCT ON` alternative**: `SELECT DISTINCT ON (...)` returns `0A000`. Use `ROW_NUMBER() OVER (PARTITION BY ... ORDER BY ...) = 1`, which the optimizer automatically rewrites into the O(k)-heap `PartitionedTopN` operator (`enable_partitioned_topn = on`).

### 4.4 Window Functions & Sliding Frames

RockSQL implements all **11 dedicated window functions** (`src/function/window_function.hpp`) plus **all 10 aggregate functions** over `OVER (...)`, backed by a paged spillable `WindowPartitionStore` and an O(log N) iterative `WindowPageSegmentTree`:

- **Ranking functions** (partition-level): `ROW_NUMBER()`, `RANK()`, `DENSE_RANK()`, `NTILE(n)` (`2201G` if `n <= 0`), `PERCENT_RANK()`, `CUME_DIST()`.
- **Navigation functions**: `LAG(expr [, offset [, default]])`, `LEAD(expr [, offset [, default]])` (partition-level); `FIRST_VALUE(expr)`, `LAST_VALUE(expr)`, `NTH_VALUE(expr, n)` (`22014` if `n <= 0`, frame-sensitive).
- **Window aggregates**: `COUNT`, `SUM`, `AVG`, `MIN`, `MAX`, `STRING_AGG`, `BOOL_AND`/`EVERY`, `BOOL_OR`, `ARRAY_AGG`, `ANY_VALUE` — including `FILTER (WHERE ...)`.
- **Frame specification**:
  ```sql
  OVER (
      [PARTITION BY expr, ...]
      [ORDER BY expr [ASC|DESC] [NULLS FIRST|LAST], ...]
      [{ROWS | RANGE | GROUPS}
          {frame_start | BETWEEN frame_start AND frame_end}
          [EXCLUDE {CURRENT ROW | GROUP | TIES | NO OTHERS}]]
  )
  ```
  - All 5 frame bounds: `UNBOUNDED PRECEDING`, `<offset> PRECEDING`, `CURRENT ROW`, `<offset> FOLLOWING`, `UNBOUNDED FOLLOWING` (`22013` on negative/NULL offset).
  - `RANGE` offsets support all 5 ordered type families (`INT4`/`INT8`, `FLOAT8`, `NUMERIC`, `DATE` + integer/interval, `TIMESTAMP`/`TIMESTAMPTZ` + `INTERVAL`).
  - Named `WINDOW w AS (...)` clauses are supported.

### 4.5 Set Operations

`UNION`, `UNION ALL`, `INTERSECT`, `INTERSECT ALL`, `EXCEPT`, `EXCEPT ALL` with full parenthesized nesting, `CommonSuperType` column unification, and final `ORDER BY`/`LIMIT`/`OFFSET`.

---

## 5. Operators & Built-In Function Catalog

RockSQL registers **283 built-in descriptors** in `src/function/builtins/` (`RegisterScalar`: 239 incl. 19 `.is_internal = true` descriptors, `RegisterAggregate`: 20 incl. 2 internal, `RegisterTable`: 24), including strict PG16 **bind-time JSONB array-literal coercion**: operators/functions expecting `TEXT[]` (`#>`, `#>>`, `#-`, `?&`, `?|`, `jsonb_set`, `jsonb_set_lax`, `jsonb_insert`, `jsonb_delete_path`, `jsonb_object`) accept untyped string literals (`'{a,b}'`) at bind time only; non-literal `TEXT` columns, computed `TEXT` expressions, and `TEXT`-typed parameters require `TEXT[]` or explicit `::text[]` (legacy `TEXT`-string overloads on `array_upper`/`array_to_string` were also removed in `0.2.0`). Named function arguments (`=>` / `:=`, positional prefix allowed) are supported on opt-in functions (`struct_pack`, `date_bin`, `time_bucket`, `time_bucket_gapfill`, `locf`).

### 5.1 Built-In Operators

| Category | Operators |
| :--- | :--- |
| Arithmetic | Unary `+`, `-`; binary `+`, `-`, `*`, `/`, `%` |
| Comparison & Nulls | `=`, `<>` / `!=`, `<`, `<=`, `>`, `>=`, `IS [NOT] DISTINCT FROM`, `IS [NOT] NULL`, `[NOT] BETWEEN`, `[NOT] IN (...)`, `op ANY/ALL (array \| subquery)` |
| Boolean & Conditional | `AND`, `OR`, `NOT`, `CASE [arg] WHEN ... THEN ... [ELSE ...] END`, `COALESCE(...)`, `NULLIF(a, b)` |
| String & Pattern | `\|\|` (concat), `[NOT] LIKE`, `[NOT] ILIKE`, `~` (regex match), `!~`, `~*` (case-insensitive regex), `!~*` (powered by Google `RE2`; invalid regex returns `2201B`) |
| Date/Time | `DATE +/- INT4`, `DATE - DATE`, `TIMESTAMP +/- INTERVAL`, `TIMESTAMP - TIMESTAMP`, `TIMESTAMPTZ +/- INTERVAL`, `TIMESTAMPTZ - TIMESTAMPTZ`, `INTERVAL +/- INTERVAL`, `INTERVAL * num`, `ts AT TIME ZONE zone` |
| JSONB | `->` (get object field/array elem as `jsonb`), `->>` (as `text`), `#>` (path as `jsonb`), `#>>` (path as `text`), `@>` (contains), `<@` (contained by), `?` (key exists), `?\|` (any key exists), `?&` (all keys exist), `@?` (JSONPath exists, `silent = true`), `@@` (JSONPath match, `silent = true`), `#-` (delete path), `\|\|` (concat/merge), `-` (delete key/index/`text[]`), `doc['k'][i]` (chained subscript read & batched `UPDATE` / `ON CONFLICT DO UPDATE` path assignment), `IS [NOT] JSON [VALUE \| ARRAY \| OBJECT \| SCALAR] [WITH \| WITHOUT UNIQUE KEYS]` |
| Array & Composite | `ARRAY[...]`, `arr[i]` (1-based), `arr[lo:hi]` (slice), `arr1 \|\| arr2` / `elem \|\| arr` / `arr \|\| elem`, `arr1 @> arr2`, `arr1 <@ arr2`, `arr1 && arr2`, `ROW(...)`, `(struct_expr).field`, `(struct_expr).*` |

### 5.2 Scalar Functions (220 Public / 239 Registered)

*(Core SQL scalar groups are itemized below; specialized vector, full-text/trigram, graph, spatial, time-series, and KV scalar families are summarized in §5.3 and §8. Nineteen additional `is_internal = true` scalar descriptors power SQL syntax desugaring and internal rewrites across `array_ops.cpp`, `struct.cpp`, `fulltext.cpp`, `jsonb.cpp`, and `sql_json.cpp`.)*

Volatility classes control constant folding: `I` = `IMMUTABLE`, `S` = `STABLE`, `V` = `VOLATILE`, `C` = `CATALOG_DEPENDENT`.

#### Math (16 functions)
| Function (Aliases) | Args | Vol | Description |
| :--- | :---: | :---: | :--- |
| `abs(x)` | 1 | I | Absolute value (`INT4`, `INT8`, `NUMERIC`, `FLOAT8`). |
| `round(x [, s])` | 1–2 | I | Round to nearest integer or `s` decimal places (`NUMERIC`/`FLOAT8`). |
| `trunc(x [, s])` | 1–2 | I | Truncate toward zero to integer or `s` decimal places. |
| `ceil(x)` (`ceiling`) | 1 | I | Smallest integer `>= x`. |
| `floor(x)` | 1 | I | Largest integer `<= x`. |
| `sign(x)` | 1 | I | Sign of `x` (`-1`, `0`, `1`). |
| `mod(y, x)` | 2 | I | Remainder of `y / x` (`22012` on `x = 0`). |
| `power(a, b)` (`pow`) | 2 | I | `a` raised to power `b` (`2201F` on invalid domain). |
| `sqrt(x)` | 1 | I | Square root (`2201F` on negative input). |
| `exp(x)` | 1 | I | Exponential `e^x`. |
| `ln(x)` | 1 | I | Natural logarithm (`2201E` if `x <= 0`). |
| `log10(x)` | 1 | I | Base-10 logarithm (`2201E` if `x <= 0`). |
| `log([b,] x)` | 1–2 | I | Base-10 (`1` arg) or base-`b` (`2` args) logarithm (`2201E` on invalid domain). |
| `greatest(v1, ...)` | 1+ | I | Largest non-NULL argument (ignores NULLs, PG semantics). |
| `least(v1, ...)` | 1+ | I | Smallest non-NULL argument (ignores NULLs, PG semantics). |
| `random()` | 0 | V | Pseudorandom `FLOAT8` in `[0.0, 1.0)`. |

#### String, Binary & UUID (27 functions)
| Function (Aliases) | Args | Vol | Description |
| :--- | :---: | :---: | :--- |
| `lower(s)`, `upper(s)`, `initcap(s)` | 1 | I | Case conversion (ASCII/UTF-8). |
| `length(s)` (`char_length`, `character_length`) | 1 | I | UTF-8 character count (`TEXT`) or byte count (`BYTEA`). |
| `octet_length(s)` | 1 | I | Byte length of `TEXT` or `BYTEA`. |
| `substr(s, start [, count])`, `substring(s, start [, count])` | 2–3 | I | 1-based substring extraction (`22011` on negative length). |
| `btrim(s [, chars])` (`trim`), `ltrim(s [, chars])`, `rtrim(s [, chars])` | 1–2 | I | Trim matching characters from both/left/right ends (default space). |
| `replace(s, from, to)` | 3 | I | Replace all occurrences of `from` with `to`. |
| `split_part(s, delim, field)` | 3 | I | Split `s` on `delim` and return 1-based (or negative from end) field. |
| `left(s, n)`, `right(s, n)` | 2 | I | First/last `n` characters (negative `n` drops `\|n\|` chars from opposite end). |
| `lpad(s, len [, fill])`, `rpad(s, len [, fill])` | 2–3 | I | Pad or truncate `s` to length `len` using `fill` (default `' '`). |
| `repeat(s, n)` | 2 | I | Repeat `s` `n` times. |
| `reverse(s)` | 1 | I | Reverse UTF-8 codepoints in `s`. |
| `strpos(s, sub)` (`position`) | 2 | I | 1-based position of `sub` in `s` (`0` if not found). |
| `concat(v1, ...)` | 0+ | S | Concatenate text representations of all arguments, skipping `NULL`s. |
| `concat_ws(sep, v1, ...)` | 1+ | S | Concatenate non-NULL arguments separated by `sep` (`NULL` if `sep` is NULL). |
| `regexp_replace(s, pat, repl [, flags])` | 3–4 | I | `RE2` regex substitution (`flags`: `g` global, `i` case-insensitive). |
| `get_byte(b, offset)`, `set_byte(b, offset, val)` | 2 / 3 | I | 0-based byte read/write on `BYTEA` (`2202E` out of bounds). |
| `encode(b, fmt)`, `decode(s, fmt)` | 2 | I | Binary-to-text encoding/decoding (`hex`, `base64`, `escape`). |
| `gen_random_uuid()` | 0 | V | Generate cryptographically random RFC 4122 v4 `UUID`. |

#### Date & Time (14 functions)
| Function (Aliases) | Args | Vol | Description |
| :--- | :---: | :---: | :--- |
| `now([prec])` (`transaction_timestamp`, `current_timestamp`) | 0–1 | S | Transaction start `TIMESTAMPTZ` (frozen across the transaction). |
| `statement_timestamp()` | 0 | S | Current statement start `TIMESTAMPTZ`. |
| `clock_timestamp()` | 0 | V | Live wall-clock `TIMESTAMPTZ` (advances within a statement). |
| `current_date` | 0 | S | Current `DATE` in the session `timezone`. |
| `localtimestamp([prec])` | 0–1 | S | Transaction start `TIMESTAMP` without time zone in session `timezone`. |
| `timezone(zone, ts)` | 2 | I | Underlying function for `ts AT TIME ZONE zone` (converts `TIMESTAMP <-> TIMESTAMPTZ`). |
| `extract(field, src)` (`date_part`) | 2 | S | Extract temporal subfield (`year`, `quarter`, `month`, `week`, `day`, `dow`, `isodow`, `doy`, `hour`, `minute`, `second`, `millisecond`, `microsecond`, `epoch`, `century`, `decade`, `millennium`). |
| `date_trunc(field, src [, tz])` | 2–3 | S | Truncate `TIMESTAMP`, `TIMESTAMPTZ`, or `INTERVAL` to specified precision (optional IANA/offset `tz`). |
| `age(ts1 [, ts2])` | 1–2 | S | Symbolic calendar `INTERVAL` difference (`ts1 - ts2`, or `current_date - ts1`). |
| `make_date(y, m, d)` | 3 | I | Construct `DATE` (`22008` on invalid calendar date). |
| `make_timestamp(y, m, d, h, min, sec)` | 6 | I | Construct `TIMESTAMP`. |
| `make_timestamptz(y, m, d, h, min, sec [, tz])` | 6–7 | S | Construct `TIMESTAMPTZ` using `tz` or session `timezone`. |
| `make_interval([years, months, weeks, days, hours, mins, secs])` | 0–7 | I | Construct `INTERVAL` from positional/named components. |
| `to_char(val, fmt)` | 2 | S | Format `DATE`/`TIMESTAMP`/`TIMESTAMPTZ`/`INTERVAL` or numbers using PostgreSQL template patterns. |

#### JSONB (17 functions)
| Function | Args | Vol | Description |
| :--- | :---: | :---: | :--- |
| `jsonb_typeof(j)` | 1 | I | Returns `'object'`, `'array'`, `'string'`, `'number'`, `'boolean'`, or `'null'`. |
| `jsonb_array_length(j)` | 1 | I | Element count of top-level JSONB array (`22023` on non-array). |
| `jsonb_build_object([k1, v1, ...])` | 0+ (even) | S | Build JSONB object from alternating key/value arguments. |
| `jsonb_build_array([v1, ...])` | 0+ | S | Build JSONB array from variadic arguments. |
| `to_jsonb(val)` | 1 | S | Convert any RockSQL SQL value (including arrays/structs) to `JSONB`. |
| `jsonb_pretty(j)` | 1 | I | Indented multi-line JSON text formatting. |
| `jsonb_extract_path(j, p1, ...)` | 1+ | I | Traverse nested path returning `JSONB` (functional form of `#>`). |
| `jsonb_extract_path_text(j, p1, ...)` | 1+ | I | Traverse nested path returning `TEXT` (functional form of `#>>`). |
| `jsonb_set(target, path, new_val [, create_missing])` | 3–4 | I | Zero-DOM replace or insert `new_val` at `TEXT[]` `path` (`create_missing` defaults `true`). |
| `jsonb_set_lax(target, path, new_val [, create_missing [, null_treatment]])` | 3–5 | I | Non-strict `jsonb_set` with `use_json_null`, `raise_exception` (`22004`), `return_target`, or `delete_key`. |
| `jsonb_insert(target, path, new_val [, insert_after])` | 3–4 | I | Zero-DOM insert into object (without overwriting existing key) or array before/after index. |
| `jsonb_concat(a, b)` | 2 | I | Functional form of `\|\|` (zero-DOM merge/concat). |
| `jsonb_delete(j, key \| idx \| keys[])` | 2 | I | Functional form of `-` (`TEXT`, `INT4`, or `TEXT[]`). |
| `jsonb_delete_path(j, path[])` | 2 | I | Functional form of `#-`. |
| `jsonb_object(arr [, vals])` | 1–2 | I | Build JSONB object from even-length `TEXT[]` or paired `(keys TEXT[], vals TEXT[])`. |
| `jsonb_populate_record(base, j)` | 2 | S | Populate a `STRUCT` composite value from JSONB object `j` (also usable as a `FROM` table function). |
| `jsonb_strip_nulls(j)` | 1 | I | Recursively remove object fields whose value is JSON `null`. |
| `jsonb_path_exists(j, p [, vars [, silent]])` / `*_tz` | 2–4 | I / S | Return `BOOLEAN` indicating whether SQL/JSON Path `p` emits any item (`_tz` enables session timezone in `.datetime()`). |
| `jsonb_path_match(j, p [, vars [, silent]])` / `*_tz` | 2–4 | I / S | Return 3VL `BOOLEAN` (`true`/`false`/`NULL`) of a SQL/JSON Path predicate expression. |
| `jsonb_path_query_array(j, p [, vars [, silent]])` / `*_tz` | 2–4 | I / S | Collect all SQL/JSON Path result items into a `JSONB` array (`[]` when empty). |
| `jsonb_path_query_first(j, p [, vars [, silent]])` / `*_tz` | 2–4 | I / S | Return the first SQL/JSON Path result item as `JSONB` (or SQL `NULL` when empty). |

#### Standard SQL/JSON Query Functions & Constructors (PG 17/18)
| Expression | Description |
| :--- | :--- |
| `JSON_EXISTS(ctx [FORMAT JSON], path [PASSING v AS name, ...] [{TRUE \| FALSE \| UNKNOWN \| ERROR} ON ERROR])` | Evaluates a SQL/JSON Path existence predicate with `PASSING` variables, session `TimeZone` in `.datetime()`, and native GIN pushdown + CBO selectivity (when `ON ERROR` is default/`FALSE`). |
| `JSON_VALUE(ctx [FORMAT JSON], path [PASSING ...] [RETURNING scalar_type] [{NULL \| ERROR \| DEFAULT expr} ON EMPTY] [{NULL \| ERROR \| DEFAULT expr} ON ERROR])` | Extracts a single SQL/JSON scalar (JSON `null` -> SQL `NULL`), enforcing singleton (`22034`) and scalar (`2203F`) rules with lazy `DEFAULT` evaluation. |
| `JSON_QUERY(ctx [FORMAT JSON], path [PASSING ...] [RETURNING type] [{WITHOUT \| WITH [CONDITIONAL \| UNCONDITIONAL]} [ARRAY] WRAPPER] [{KEEP \| OMIT} QUOTES] [{NULL \| ERROR \| EMPTY [ARRAY \| OBJECT] \| DEFAULT expr} ON EMPTY \| ON ERROR])` | Extracts JSONB, `TEXT`, `BYTEA`, scalar, `ARRAY`, or `STRUCT` values with wrapper/quotes control and lazy `DEFAULT` evaluation. |
| `JSON_OBJECT([k : v [FORMAT JSON], ...] [NULL \| ABSENT ON NULL] [WITH \| WITHOUT UNIQUE KEYS] [RETURNING jsonb \| text \| bytea])` | Constructs a JSON object with optional NULL omission and `22030` duplicate-key enforcement (`RETURNING json` rejected with `0A000`). |
| `JSON_ARRAY([v [FORMAT JSON], ...] [ABSENT \| NULL ON NULL] [RETURNING ...])` / `JSON_ARRAY(SELECT ... [FORMAT JSON] [RETURNING ...])` | Constructs a JSON array from explicit elements or a single-column scalar/correlated subquery. |
| `JSON(expr [FORMAT JSON] [WITH \| WITHOUT UNIQUE KEYS])` / `JSON_SCALAR(expr)` / `JSON_SERIALIZE(expr [FORMAT JSON] [RETURNING text \| bytea])` | Parses JSON text/UTF-8 `BYTEA` to `JSONB` (with recursive `WITH UNIQUE KEYS`), converts SQL scalars to `JSONB`, or serializes `JSONB` to `TEXT` / `BYTEA`. |
| `expr IS [NOT] JSON [VALUE \| ARRAY \| OBJECT \| SCALAR] [WITH \| WITHOUT UNIQUE KEYS]` | Validates `JSONB`, `TEXT`, or UTF-8 `BYTEA` inputs (recursive duplicate-key checking across nested objects); supported in `CHECK`, `GENERATED`, and `VIEW` DDL. |
| `FROM [LATERAL] JSON_TABLE(ctx [FORMAT JSON], path [AS name] [PASSING ...] COLUMNS (col_def, ...) [{EMPTY [ARRAY] \| ERROR} ON ERROR]) [AS alias [(c1, ...)]]` | Streaming SQL/JSON relational table projection (`JsonTableScan`) supporting `FOR ORDINALITY` (`INT4`), regular scalar columns, `FORMAT JSON` columns (`WRAPPER`/`QUOTES`/`EMPTY ARRAY`/`EMPTY OBJECT`), `EXISTS` columns (boolean-castable types), recursive `NESTED [PATH]` trees (parent `LEFT OUTER` + sibling `UNION`, max depth 64), lazy `DEFAULT` evaluation, implicit `LATERAL` joins, `CREATE VIEW` persistence, and sound fault-preserving column pruning. |

#### Array & Struct (21 public functions)
| Function | Args | Vol | Description |
| :--- | :---: | :---: | :--- |
| `struct_pack(v1 [AS f1], ...)` | 1+ | I | Construct an anonymous `STRUCT` with named or positional fields. |
| `array_length(arr, dim)` | 2 | I | Length along 1-based dimension `dim` (`NULL` if out of range). |
| `array_upper(arr, dim)`, `array_lower(arr, dim)` | 2 | I | Upper/lower 1-based bound along dimension `dim`. |
| `cardinality(arr)` | 1 | I | Total element count across all dimensions (`0` for empty array). |
| `array_ndims(arr)` | 1 | I | Number of dimensions (`NULL` for empty array). |
| `array_dims(arr)` | 1 | I | Text dimension descriptor (e.g. `'[1:3][1:2]'`). |
| `array_to_string(arr, delim [, null_str])` | 2–3 | I | Join elements as `TEXT` (skips NULLs unless `null_str` is supplied). |
| `string_to_array(s, delim [, null_str])` | 2–3 | I | Split `TEXT` into `TEXT[]`. |
| `array_append(arr, elem)`, `array_prepend(elem, arr)` | 2 | I | Append/prepend scalar element to 1D array. |
| `array_cat(a, b)` | 2 | I | Concatenate two compatible arrays. |
| `array_position(arr, elem [, start])` | 2–3 | I | 1-based index of first occurrence of `elem` (handles `NULL` via `IS NOT DISTINCT FROM`). |
| `array_positions(arr, elem)` | 2 | I | `INT4[]` of all 1-based positions matching `elem`. |
| `array_remove(arr, elem)` | 2 | I | Remove all elements equal to `elem`. |
| `array_replace(arr, from, to)` | 3 | I | Replace all occurrences of `from` with `to`. |
| `array_fill(val, dims)` | 2 | I | Create array filled with `val` shaped by `INT4[]` `dims`. |
| `trim_array(arr, n)` | 2 | I | Remove last `n` elements (`2202E` if `n < 0` or `n > len`). |
| `array_contains(a, b)`, `array_contained_by(a, b)`, `array_overlap(a, b)` | 2 | I | Functional equivalents of `@>`, `<@`, and `&&`. |

*(9 of the 19 internal scalar `is_internal = true` descriptors power array/struct SQL syntax desugaring: `__make_array`, `__row_expr`, `__make_struct`, `__struct_field_by_name`, `__struct_field`, `__array_subscript`, `__array_slice`, `__array_op_any`, `__array_op_all`.)*

#### Sequences (5 functions)
| Function | Args | Vol | Description |
| :--- | :---: | :---: | :--- |
| `nextval(seq_name)` | 1 | V | Advance sequence and return next `INT8` value (non-transactional; survives `ROLLBACK`). |
| `currval(seq_name)` | 1 | V | Last value returned by `nextval` for this sequence in the current session (`55000` if not yet called). |
| `setval(seq_name, val [, is_called])` | 2–3 | V | Set sequence current value (`is_called` defaults `true`). |
| `lastval()` | 0 | V | Most recent `nextval` result from any sequence in the current session (`55000` if none). |
| `pg_get_serial_sequence(tbl, col)` | 2 | C | Return schema-qualified name of the sequence owned by `tbl.col`, or `NULL`. |

#### System & `pg_catalog` Introspection (20 functions)
| Function | Args | Vol | Description |
| :--- | :---: | :---: | :--- |
| `version()` | 0 | I | Returns PostgreSQL-compatible RockSQL server version string. |
| `current_database()` | 0 | I | Returns active database name (`'rocksql'`). |
| `current_schema()` | 0 | C | First existing schema on `search_path`, or `NULL` if empty. |
| `current_schemas(include_implicit)` | 1 | C | `TEXT[]` of active schemas on `search_path` (prepends `pg_catalog` when `true`). |
| `pg_get_userbyid(oid)` | 1 | I | Role name for OID (`'rocksql'` for OID `10`). |
| `pg_table_is_visible(rel_oid)` | 1 | C | `BOOLEAN` indicating whether `rel_oid` is resolved unqualified via `search_path`. |
| `format_type(type_oid, typmod)` | 2 | C | Formatted PostgreSQL type name (e.g. `numeric(10,2)`, `integer[]`). |
| `pg_get_expr(expr_text, rel_oid [, pretty])` | 2–3 | I | Returns stored expression text (used by `psql \d`). |
| `pg_get_constraintdef(con_oid [, pretty])` | 1–2 | C | Reconstructs `PRIMARY KEY (...)`, `UNIQUE (...)`, `CHECK (...)`, `FOREIGN KEY (...)` definition. |
| `pg_get_viewdef(view_oid_or_name [, pretty])` | 1–2 | C | Returns canonical deparsed `SELECT` definition of a view. |
| `pg_get_indexdef(idx_oid [, col_no, pretty])` | 1–3 | C | Reconstructs `CREATE [UNIQUE] INDEX ...` definition. |
| `pg_partition_ancestors(rel_oid)` | 1 | C | Scalar bridge for `psql \d` subqueries returning parent partition OID (or `rel_oid`); full multi-row TVF lives in `table.cpp`. |
| `pg_get_partkeydef(rel_oid)` | 1 | C | Reconstructs `RANGE (...)` / `LIST (...)` / `HASH (...)` partition key definition from live catalog, or `NULL`. |
| `pg_get_partition_constraintdef(rel_oid)` | 1 | C | Reconstructs partition bound constraint expression from live catalog, or `NULL`. |
| `pg_get_statisticsobjdef_columns(stx_oid)` | 1 | I | Column list string for extended statistics objects. |
| `pg_relation_is_publishable(rel_oid)` | 1 | C | Compatibility helper for `psql \d`. |
| `pg_backend_pid()` | 0 | V | Current session backend PID (`INT4`). |
| `pg_cancel_backend(pid)` | 1 | V | Requests cooperative cancellation (`57014`) of the active query on `pid`. |
| `pg_terminate_backend(pid)` | 1 | V | Requests connection termination (`57P01`) on `pid`. |
| `pg_sleep(seconds)` | 1 | V | Zero-polling interruptible sleep honoring `statement_timeout`, `pg_cancel_backend`, and `ScopedBlockingWait`. |

### 5.3 Aggregate Functions (20) & Table-Valued Functions (24)

- **Aggregates (20)**: `count`, `sum`, `avg`, `min`, `max`, `string_agg`, `bool_and`/`every`, `bool_or`, `array_agg`, `any_value`, `jsonb_agg`, `jsonb_object_agg`, `JSON_ARRAYAGG`, `JSON_OBJECTAGG`, `ST_Extent` (spatial bbox aggregate), and time-series `first`/`arg_min`, `last`/`arg_max`, `counter_delta`, `rate`, `lttb`. All built-in aggregates support `FILTER (WHERE ...)`, `DISTINCT` (except `COUNT(*)`), general per-aggregate `ORDER BY` (with `work_mem`-bounded external merge spill via `OrderedAggTracker`, including combined `DISTINCT` + `ORDER BY`), spillable parallel partial/final combine (`HashAgg`), streaming ordered aggregation (`StreamAgg`), session `TimeZone` (for JSONB/SQL-JSON/LTTB aggregates), and window `OVER (...)` evaluation (window calls reject per-aggregate `ORDER BY` with `0A000`).
- **Core Table-Valued Functions (4)** (valid in `FROM` including `LATERAL` and generic `WITH ORDINALITY`):
  - `generate_series(start, stop [, step])`: Supports `INT4`, `INT8`, `NUMERIC`, and `TIMESTAMP`/`TIMESTAMPTZ` (with `INTERVAL` step).
  - `unnest(arr1 [, arr2, ...])`: Expands one or more arrays into rows (multi-argument `unnest` zips arrays in parallel, padding shorter arrays with `NULL`, matching PostgreSQL).
  - `pg_listening_channels()` and `pg_partition_ancestors(rel_oid)` (see `src/function/builtins/table.cpp`).
- **JSONB Table-Valued Functions (11)** (`table_jsonb.cpp` + `jsonpath.cpp`; valid in `FROM`, `LATERAL`, and `WITH ORDINALITY`):
  - `jsonb_array_elements(j)` / `jsonb_array_elements_text(j)`: Stream JSONB array elements as `JSONB` or `TEXT`.
  - `jsonb_each(j)` / `jsonb_each_text(j)` / `jsonb_object_keys(j)`: Stream JSONB object entries or keys in canonical PG order.
  - `jsonb_to_record(j)` / `jsonb_to_recordset(j)`: Expand JSONB object or array of objects into typed rows defined by `AS alias(c1 t1, ...)` (`coldeflist`).
  - `jsonb_populate_record(base, j)` / `jsonb_populate_recordset(base, j)`: Expand JSONB object or array of objects using a `STRUCT` composite base value for column schema and defaults.
  - `jsonb_path_query(j, p [, vars [, silent]])` / `jsonb_path_query_tz(...)`: Stream all matched SQL/JSON Path items as `SETOF JSONB` with full `lax`/`strict` semantics, `$var` bindings, RE2 `like_regex` flags (`i/m/s/q/x`), `starts with`, `.**{m to n}`, and all PostgreSQL 16/17 item methods (`.type()`, `.size()`, `.double()`, `.ceiling()`, `.floor()`, `.abs()`, `.keyvalue()`, `.datetime([tmpl])`, `.bigint()`, `.boolean()`, `.date()`, `.decimal([p,s])`, `.integer()`, `.number()`, `.string()`, `.time*()`, `.timestamp*()`).
- **Graph Table-Valued Functions (7)** (`graph.cpp`; valid in `FROM` and `LATERAL`, backed by `USING graph` CSR/CSC indexes; see §8.4 and [Native CSR/CSC Graph Indexes](../indexes/graph-csr.md)):
  - `graph_neighbors`, `graph_bfs`, `graph_shortest_path`, `graph_dijkstra`, `graph_pagerank`, `graph_wcc`, `graph_common_neighbors`.
- **KV Scan Table-Valued Functions (2)** (`kv.cpp`; backed by `cf_kv`, see [Low-Latency KV Engine](../storage/kv-engine.md)):
  - `rocksql_kv_scan(ns, prefix, limit)` and `rocksql_kv_scan_bytes(ns, prefix, limit)` (+ 17 scalar `rocksql_kv_*` functions).
- **Time-Series & Spatial Functions**:
  - Time-Series (`datetime.cpp`, `agg_timeseries.cpp`): `date_bin`, `time_bucket`, `time_bucket_gapfill` + `locf`/`interpolate`, `first`/`arg_min`, `last`/`arg_max`, `counter_delta`, `rate`, `lttb` (see [Time-Series & CAGGs](./timeseries-cagg.md)).
  - Spatial (`geometry.cpp`, `geometry_ops.cpp`, `agg_geometry.cpp`): 43 scalar/operator functions (`ST_GeomFromText`, `ST_GeomFromEWKT`, `ST_GeomFromGeoJSON`, `ST_MakePoint`, `ST_Intersects`, `ST_Contains`, `ST_Within`, `ST_DWithin`, `ST_DWithinSphere`, `ST_Distance`, `ST_DistanceSphere`, `ST_Buffer`, `ST_Intersection`, `ST_Union`, `ST_Centroid`, `ST_Area`, `ST_Length`, `&&`, `<->`, etc.) + `ST_Extent` aggregate (see [Spatial HTAP](../indexes/spatial-htap.md)).

---

## 6. `EXPLAIN` & `EXPLAIN (ANALYZE, BUFFERS)` Guide

RockSQL supports `EXPLAIN`, `EXPLAIN ANALYZE`, and `EXPLAIN (ANALYZE, BUFFERS)` on `SELECT`, `INSERT`, `UPDATE`, and `DELETE` (`src/plan/explain.cpp`). Specifying `BUFFERS` without `ANALYZE` or passing unsupported options (`VERBOSE`, `FORMAT JSON`) returns `0A000`.

### 6.1 Reading `EXPLAIN` Output

Every operator line emits its physical operator name, key parameters, and estimated `(cost=C rows=R)`. Under `ANALYZE`, executed operators append telemetry strictly in this deterministic order:

```text
<Operator> (cost=C rows=R)
  (actual rows=A time=Tms [loops=L])
  [(memory=M [spill=S runs=N [raw=U]]) [(ratio=X.Xx)]]
  [(workers=W)]
  [(rf_filtered=F)]
  [(aqe=[empty-build-skip, inlj-to-hashjoin, dop-adjusted])]
  [(cpu=C1ms io=I1ms lock=L1ms)]
  [(storage: cache_hit=H cache_miss=M read=R [multiget=Calls/Keys])]
  [(columnar: row_groups=Total/PrunedZM/PrunedRF mini_blocks_skipped=K pax_bytes=B delta_rows=D [fallback=row_store])]
```

#### Annotated Example: PAX Columnar Scan vs. RowStore Scan

```sql
EXPLAIN (ANALYZE, BUFFERS)
SELECT grp, COUNT(*), SUM(val)
FROM wide_htap
WHERE grp BETWEEN 8 AND 15
GROUP BY grp
ORDER BY grp;
```

```text
Sort (keys=[grp ASC NULLS LAST]) (cost=...) (actual rows=8 time=0.05ms) (memory=2.1kB)
  -> HashAgg (group_by=[grp], aggs=[COUNT(*), SUM(val)]) (cost=...) (actual rows=8 time=0.42ms) (memory=64.0kB) (workers=2)
    -> Filter (cond=grp >= 8 AND grp <= 15) (cost=...) (actual rows=4096 time=0.11ms)
      -> ColumnarScan on wide_htap [columnar_replica] (cols=[grp, val]) (cost=...) (actual rows=4096 time=0.29ms) (workers=2) (cpu=0.25ms io=0.04ms lock=0.00ms) (columnar: row_groups=5/4/0 mini_blocks_skipped=0 pax_bytes=4210 delta_rows=0)
Execution Time: 0.92 ms
```

| Annotation Token | Meaning |
| :--- | :--- |
| `ColumnarScan on <t> [columnar_replica]` vs. `SeqScan on <t>` | Identifies whether the scan routed to the native PAX columnar replica or RocksDB row store (`cf_data`). |
| `columnar: row_groups=T/Z/R` | `T` = total PAX RowGroups in manifest, `Z` = RowGroups skipped by min/max ZoneMaps, `R` = RowGroups skipped by pushed HashJoin Runtime Filters. |
| `mini_blocks_skipped=K` | Non-filter payload mini-blocks skipped by late materialization when filter predicates rejected all 1,024 rows in a mini-block. |
| `pax_bytes=B`, `delta_rows=D` | Compressed `.pax` bytes read across projected columns only, and recent rows merged from the in-memory `DeltaStore`. |
| `fallback=row_store` | Appended if the columnar replica was unavailable, lagging beyond catch-up timeout, or had uncommitted RYOW mutations, causing a transparent fallback to `RowStoreScanSession`. |
| `storage: cache_hit=H cache_miss=M read=R [multiget=C/K]` | RocksDB shared block cache hits/misses, logical bytes read, and batched `DB::MultiGet` call/key counts (shown under `BUFFERS` or whenever storage stats are non-zero). |
| `memory=... spill=... runs=... raw=... (ratio=X.Xx)` | Peak `OperatorMemoryPool` resident bytes, compressed spill bytes written to disk, spill run/partition count, uncompressed spill bytes, and compression ratio (`LZ4`/`ZSTD`). |
| `workers=W`, `rf_filtered=F` | Effective parallel morsel workers used (`> 1`) and rows eliminated at scan time by pushed Runtime Filters (`rf#N(col)`). |
| `aqe=[...]` | Adaptive Query Execution runtime actions: `empty-build-skip` (probe bypassed on 0-row build), `inlj-to-hashjoin` (AQE-2 fallback when outer cardinality spikes), `dop-adjusted` (AQE-3 dynamic parallelism scaling). |
| `InitPlan N` / `SubPlan N` | Uncorrelated vs. correlated expression subplans; unexecuted branches print `(never executed)`. |

---

## 7. Common `SQLSTATE` Error Codes

RockSQL propagates standard 5-character PostgreSQL `SQLSTATE` codes (`src/common/base/status.hpp`) across embedded C++ `Status`/`Result<T>` APIs and PostgreSQL v3 `ErrorResponse ('E')` packets:

| `SQLSTATE` | Enum (`SqlState`) | Typical Cause in RockSQL |
| :--- | :--- | :--- |
| `08P01` | `PROTOCOL_VIOLATION` | Malformed PG v3 wire frame or unexpected message order. |
| `0A000` | `FEATURE_NOT_SUPPORTED` | Unsupported SQL clause (e.g., `NATURAL JOIN`, `DISTINCT ON`, `CREATE INDEX ... INCLUDE`, `GENERATED ... VIRTUAL`, binary wire parameters, `SET` on `INTERNAL_RO` GUC). |
| `21000` | `CARDINALITY_VIOLATION` | Scalar subquery returned more than one row. |
| `22003` | `NUMERIC_OUT_OF_RANGE` | Integer or `NUMERIC(p, s)` arithmetic/cast overflow. |
| `22007` / `22008` | `INVALID_DATETIME_FORMAT` / `DATETIME_FIELD_OVERFLOW` | Malformed date/timestamp/interval text or out-of-range calendar date. |
| `2200H` | `SEQUENCE_GENERATOR_LIMIT_EXCEEDED` | Non-cycling sequence reached `MAXVALUE` or `MINVALUE`. |
| `22012` | `DIVISION_BY_ZERO` | Division or modulo by zero. |
| `22013` / `22014` / `2201G` | Window argument errors | Negative/NULL window frame offset, `NTH_VALUE(..., <=0)`, or `NTILE(<=0)`. |
| `2201B` | `INVALID_REGULAR_EXPRESSION` | Invalid `RE2` regex pattern in `~` / `regexp_replace`. |
| `22023` | `INVALID_PARAMETER_VALUE` | Out-of-range GUC value, invalid table storage option, or invalid JSONB function arg. |
| `2202E` | `ARRAY_SUBSCRIPT_ERROR` | Invalid array slice/trim or `get_byte`/`set_byte` out-of-range offset. |
| `22P02` / `22P05` | `INVALID_TEXT_REPRESENTATION` / `UNTRANSLATABLE_CHARACTER` | Malformed cast literal (`UUID`, `JSONB`, `ARRAY`, numeric) or `\u0000` in `JSONB`. |
| `23502` | `NOT_NULL_VIOLATION` | `NULL` inserted/updated into `NOT NULL` column or found during `SET NOT NULL`. |
| `23503` | `FOREIGN_KEY_VIOLATION` | Missing parent key or referenced parent delete/update under `RESTRICT`/`NO ACTION`. |
| `23505` | `UNIQUE_VIOLATION` | Duplicate `PRIMARY KEY` or `UNIQUE` index key. |
| `23514` | `CHECK_VIOLATION` | `CHECK (...)` constraint evaluated to `false`. |
| `25001` | `ACTIVE_SQL_TRANSACTION` | `SET TRANSACTION` after first query/savepoint, or online `ALTER TABLE SET (columnar_mode = ...)` / `columnar_tier` / targeted `VACUUM <table>` / `REFRESH MATERIALIZED VIEW` / `rocksql_refresh_continuous_aggregate(...)` inside `BEGIN`. |
| `25006` | `READ_ONLY_SQL_TRANSACTION` | Write or DDL attempted inside a `READ ONLY` transaction. |
| `25P01` / `25P02` / `25P03` | Txn state errors | `SAVEPOINT`/`COMMIT` outside txn (`25P01`), query in aborted txn block (`25P02`), or `idle_in_transaction_session_timeout` expiration (`25P03`). |
| `2BP01` | `DEPENDENT_OBJECTS_STILL_EXIST` | `DROP` without `CASCADE` on a table/view/type/schema with dependents, or `DROP INDEX` on a constraint-backed unique index. |
| `3B001` | `INVALID_SAVEPOINT_SPECIFICATION` | `ROLLBACK TO` / `RELEASE` naming an unknown savepoint. |
| `3F000` | `INVALID_SCHEMA_NAME` | Missing schema or empty `search_path` on unqualified `CREATE`. |
| `40001` | `SERIALIZATION_FAILURE` | MVCC first-committer-wins conflict, SSI dangerous rw-antidependency structure, or concurrent schema DDL conflict under `REPEATABLE READ`/`SERIALIZABLE`. |
| `40P01` | `DEADLOCK_DETECTED` | Wait-For-Graph cycle across row locks and/or table MDL locks. |
| `42601` | `SYNTAX_ERROR` | SQL grammar error from `libpg-query` or structural AST error. |
| `42701`–`42725`, `42803`–`428C9`, `42P01`–`42P20` | Binder / schema errors | Undefined/duplicate tables, columns, functions, aliases, grouping/windowing errors, datatype mismatches, `GENERATED ALWAYS` violation (`428C9`), invalid recursion (`42P19`). |
| `53100` | `DISK_FULL` | Cumulative spill files exceeded `--temp-file-limit`. |
| `53200` | `OUT_OF_MEMORY` | Non-spillable operator or query exceeded `RootMemoryPool` ceiling. |
| `53300` | `TOO_MANY_CONNECTIONS` | Active connections exceeded `--max-connections` or scheduler queue full. |
| `53400` | `CONFIGURATION_LIMIT_EXCEEDED` | Transaction payload exceeded `--txn-max-write-bytes`. |
| `54001` | `STATEMENT_TOO_COMPLEX` | Foreign-key cascade depth limit exceeded. |
| `55000` / `55P02` / `55P03` | State / lock errors | `currval`/`lastval` before `nextval` (`55000`), `SET` on `POSTMASTER_RO` GUC (`55P02`), or `NOWAIT`/`lock_timeout` expired (`55P03`). |
| `57014` / `57P01` | `QUERY_CANCELED` / `ADMIN_SHUTDOWN` | User cancel (`CancelRequest` / `pg_cancel_backend`), `statement_timeout`, or `pg_terminate_backend` / server shutdown. |
| `XX000` | `INTERNAL_ERROR` | Unexpected internal invariant or storage I/O failure. |

---

## 8. Multi-Modal Search (`VECTOR`/`HNSW`, `BM25`/`Jieba`, `Trigram`, `Graph`, `GIN`, `Spatial`), `KV`, `COPY` & `LISTEN`/`NOTIFY`

### 8.1 Vector Type & HNSW ANN Search
- **Type**: `VECTOR(d)` (fixed-dimension float32 vectors, `1 <= d <= 16000`).
- **Distance operators & functions**: `<->` (`l2_distance`), `<=>` (`cosine_distance`), `<#>` (`neg_inner_product`).
- **Index DDL**:
  ```sql
  CREATE INDEX idx_emb ON docs USING hnsw (emb vector_cosine_ops)
  WITH (m = 16, ef_construction = 64, quantization = 'fp16');  -- opclasses: vector_l2_ops, vector_cosine_ops, vector_ip_ops; quantization: none|fp16|sq8|bq
  ```
- **Top-K Query**: `SELECT id, emb <=> '[0.1, 0.2, ...]'::vector(3) AS dist FROM docs ORDER BY dist ASC LIMIT 10;` (tuned via `SET hnsw.ef_search`, `hnsw.iterative_scan`, `hnsw.max_scan_tuples`, `hnsw.rerank_factor`, `hnsw.catchup_timeout_ms`).

### 8.2 BM25 / BM25F Full-Text Search & Jieba Chinese Tokenization
- **Index DDL**:
  ```sql
  CREATE INDEX idx_fts ON articles USING bm25 (title, body)
  WITH (tokenizer = 'jieba', k1 = 1.2, b = 0.75, weights = '2.0,1.0');  -- tokenizer: standard | english | simple | jieba
  ```
- **Operators & Functions**: `col @@@ 'query'`, `bm25_match(c1 [, ...], 'query')`, `bm25_score(c1 [, ...], 'query')` (supports boolean `AND`/`OR`/`NOT`, `"phrase"`, and multi-column BM25F scoring; tuned via `SET bm25.catchup_timeout_ms`).

### 8.3 Trigram Inverted Indexes
- **Index DDL**:
  ```sql
  CREATE INDEX idx_trgm ON logs USING trigram (msg)
  WITH (gram_size = 3, cjk_bigram = true);  -- gram_size: 2 | 3
  ```
- **Accelerated Predicates & Functions**: `LIKE`, `ILIKE`, `~`, `~*`, and exact Jaccard `similarity(col, 'query')` filters / `ORDER BY similarity(...) DESC LIMIT k` (tuned via `SET trigram.catchup_timeout_ms`).

### 8.4 Native CSR/CSC Graph Indexes (`USING graph`)
- **Index DDL**:
  ```sql
  CREATE INDEX idx_edges_g ON entity_edges USING graph (src_id, dst_id)
  WITH (directed = true, weight_col = 'weight', label_col = 'rel');  -- key types: INT4/INT8, UUID, TEXT/VARCHAR
  ```
- **7 Table-Valued Functions** (support `LATERAL` & single-snapshot GraphRAG):
  - `graph_neighbors(idx, node_id [, dir [, label]])` -> `(node_id, label, weight)`
  - `graph_bfs(idx, start_id, max_hops [, dir [, label]])` -> `(node_id, hop, parent_id, path, path_weight)`
  - `graph_shortest_path(idx, src_id, dst_id [, max_hops [, dir [, label]]])` -> `(step, node_id, label, weight)`
  - `graph_dijkstra(idx, src_id, dst_id [, max_weight [, dir [, label]]])` -> `(step, node_id, label, edge_weight, cum_weight)`
  - `graph_pagerank(idx [, damping [, max_iters [, tolerance [, weighted]]]])` -> `(node_id, score)`
  - `graph_wcc(idx)` -> `(node_id, component_id)`
  - `graph_common_neighbors(idx, node_a, node_b [, dir [, label]])` -> `(node_id)`
- **3 Vectorized Scalar Functions** (`STABLE`, non-strict): `graph_degree(...) -> BIGINT`, `graph_reachable(...) -> BOOLEAN`, `graph_jaccard(...) -> FLOAT8` (tuned via `SET graph.sync_wait_timeout_ms`, `graph.max_hops`, `graph.max_visited_nodes`; see [Native CSR/CSC Graph Indexes](../indexes/graph-csr.md)).

### 8.5 Inline Transactional JSONB GIN Indexes (`USING gin`)
- **Index DDL**:
  ```sql
  CREATE INDEX idx_doc_gin ON docs USING gin (doc);                    -- default opclass: jsonb_ops
  CREATE INDEX idx_doc_path ON docs USING gin (doc jsonb_path_ops);    -- compact 64-bit path+leaf hashes for @> / <@
  CREATE INDEX idx_tags_gin ON docs USING gin ((doc->'tags'));         -- expression GIN
  CREATE INDEX idx_active_gin ON docs USING gin (doc) WHERE active;    -- partial GIN
  ```
- **Storage & ACID Semantics**: Stored inline in `cf_index` (not a sidecar) with full MVCC snapshot visibility, RYOW, `SAVEPOINT`/`ROLLBACK TO SAVEPOINT`, SSI predicate locking, and transactional `CREATE/DROP INDEX` inside `BEGIN ... COMMIT`.
- **Operator Coverage**:
  - `jsonb_ops` (default): accelerates `@>`, `<@`, `?`, `?|`, `?&`, `@?`, `@@`, `jsonb_path_exists[_tz]`, `jsonb_path_match[_tz]`, and `JSON_EXISTS` (including `lax` array auto-unwrap and `$1` `path`/`vars`/`PASSING`).
  - `jsonb_path_ops`: accelerates `@>`, `<@`, `@?`, `@@`, `jsonb_path_exists[_tz]`, `jsonb_path_match[_tz]`, and `JSON_EXISTS` with smaller fixed-width inverted keys and fewer posting scans; preferred by the CBO over `jsonb_ops` for containment and path-equality queries.
- **Execution & JSONB CBO**: Executed by `PhysicalGinIndexScan` via streaming Leapfrog/Zig-Zag `Seek()` intersection + batched `MultiGet` + exact vectorized recheck (with safe runtime fallback to full scan for empty-container `@> '{}'`, error-capable `silent = false` `strict` SQL/JSON Path queries, `JSON_EXISTS` with non-`FALSE` `ON ERROR` or `.datetime()`, or malformed parameters). `ANALYZE` collects off-snapshot `JsonbColumnStats` (top-key and path-value frequencies via a dedicated bounded JSONB reservoir independent of the 1 KiB scalar cap) to drive GIN vs. `SeqScan` costing for `@>`, `?`, `@?`, `@@`, `jsonb_path_exists`/`match`, `JSON_EXISTS`, and unindexed `doc->>'k' = 'v'` selectivity estimation.

### 8.6 Spatial HTAP (`GEOMETRY` & `USING gist`)
- **Type & Indexes**: `GEOMETRY[(Subtype[, srid])]` (`RSG1` 40B binary envelope, OID `6010`) with online sidecar `CREATE INDEX idx_geo ON places USING gist (geom);` (legacy `USING rtree` removed in `0.2.0`), index-free PAX v2 `SpatialZoneMapPb`, and parallel block-spill `SPATIAL_JOIN`.
- **Predicates & KNN**: `&&` (bbox overlap), `<->` (exact Best-First filtered KNN), `ST_Intersects`, `ST_Contains`, `ST_Within`, `ST_DWithin`, `ST_DWithinSphere`, `ST_Extent`. Tuned via `spatial.enable_indexscan`, `spatial.enable_join`, `spatial.catchup_timeout_ms`, `spatial.knn_batch_size`. See [Spatial HTAP](../indexes/spatial-htap.md).

### 8.7 Low-Latency KV Engine (`cf_kv`)
- Non-MVCC direct RocksDB key-value API sharing `rocksql-server` over TCP/UDS (`KvDirectPlan` pure-`DataChunk` fast path): 17 scalar (`rocksql_kv_{get,put,del,del_prefix,exists,ttl,expire,incr,cas,mget,mput,compact}[_bytes]`) + 2 scan TVFs (`rocksql_kv_scan[_bytes]`), tuned via `SET rocksql.kv_sync_wal`. See [Low-Latency KV Engine](../storage/kv-engine.md).

### 8.8 Extended `COPY` (`TEXT`, `CSV`, `JSONL`, `XLSX`)
```sql
COPY table_name [(col1, col2)] FROM { STDIN | '/sandbox/path.csv' }
  WITH (FORMAT csv, HEADER true, DELIMITER ',', ON_ERROR 'ignore') WHERE cond;

COPY { table_name [(col1, col2)] | (SELECT ...) } TO { STDOUT | '/sandbox/out.xlsx' }
  WITH (FORMAT xlsx, HEADER true);
```
Supports `FORMAT text | csv | jsonl | xlsx`, wire streaming (`STDIN`/`STDOUT`), sandboxed server-side file paths (`--copy-dir` / `ROCKSQL_COPY_DIR`), `WHERE` filtering on `COPY FROM`, and `ON_ERROR 'stop' | 'ignore'`.

### 8.9 Transactional `LISTEN` / `UNLISTEN` / `NOTIFY`
```sql
LISTEN orders_channel;
NOTIFY orders_channel, '{"order_id": 42}';
SELECT pg_notify('orders_channel', 'hello');
UNLISTEN orders_channel;   -- or UNLISTEN *;
```
Notifications buffer transactionally until `COMMIT` (discarded on `ROLLBACK` or `ROLLBACK TO SAVEPOINT`) and deliver asynchronously over PostgreSQL v3 `NotificationResponse` (`'A'`) frames.

---

## 9. Wire Protocol Compatibility Notes

- **Wire format**: RockSQL implements PostgreSQL v3 **text format (`format = 0`)** for parameters and result columns. With `psycopg` (psycopg3), use `%t` (`PyFormat.TEXT`) instead of `%s` (`PyFormat.AUTO`, which sends binary format for `int`/`bool`/`float` and is rejected with `0A000`):
  ```python
  cur.execute("SELECT id, name FROM users WHERE id = %t", (42,))
  ```
- **`psql` support**: Interactive meta-commands (`\dt`, `\d <table>`, `\di`, `\dv`, `\ds`, `\dn`, `\df`, `\bind`) work out of the box via the live `pg_catalog` virtual tables described in [Observability](../operations/observability.md).
- For full wire state-machine details (extended query pipelining, `PortalSuspended` streaming backpressure, `CancelRequest`, and Asio coroutine I/O), see [PostgreSQL v3 Wire Protocol](../server/wire-protocol.md).
