# RockSQL Architecture & Design Specification

**Date:** 2026-11-26  
**Status:** Approved  
**Repository:** `/Users/by291/devel/cpp/rocksql`

---

## 1. Intent & Why

RockSQL is a **single-node, PostgreSQL-compatible SQL database built on top of RocksDB** in modern C++20.

Its primary purpose is **learning the design and implementation of modern database internals end-to-end**: from wire protocol and real SQL parsing, through semantic binding, logical/physical query optimization, push-based vectorized execution, and custom MVCC concurrency control, down to order-preserving key-value encoding over an LSM-Tree storage engine.

Because RocksDB handles the low-level LSM-Tree persistence mechanics (WAL, MemTable, SSTable, Compaction, Block Cache), RockSQL focuses engineering and learning effort on the complete SQL database layers above KV storage without cutting architectural corners.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **PostgreSQL Compatibility**: Parse real PostgreSQL SQL syntax via `libpg-query` and accept live client connections over the PostgreSQL v3 wire protocol (verified directly with `psql`).
- **Modern Layered Architecture**: Maintain clean, textbook-grade separation across Frontend (Parser/Binder/Catalog) → Optimizer (Logical Plan / RBO / Lightweight CBO / Physical Plan) → Push-Based Vectorized Execution Engine → Custom Timestamp MVCC Transaction Layer → Order-Preserving KV Codec → RocksDB.
- **ACID Single-Node Transactions**: Support explicit transactions (`BEGIN`/`COMMIT`/`ROLLBACK`) and auto-commit statements with MVCC Snapshot Isolation, write-write conflict detection, atomic crash recovery, and background version garbage collection.
- **Incremental Verifiability**: Deliver in four vertical milestones (M1–M4) where every milestone compiles cleanly, passes automated unit/integration tests, and can be exercised interactively via `psql`.
- **Readable, Idiomatic C++20**: Prioritize clarity, clean abstractions, and explicit invariants suitable for study and iterative extension.

### Non-Goals
- Distributed consensus, replication, Raft, or sharding.
- Stored procedures / PL/pgSQL, triggers, event listeners (`LISTEN`/`NOTIFY`), rules.
- Full-text search, PostGIS/geometric types, JSONB indexing, arrays (unless added later as an optional extension).
- Production security/auth (SCRAM-SHA-256, TLS, roles, `GRANT`/`REVOKE` ACLs).
- LLVM / JIT query compilation.
- External spill-to-disk for hash tables and sorts (M1–M3 execute blocking operators in memory).
- Locale-aware ICU collations (all `TEXT` comparisons use UTF-8 binary / `C` collation order).

### Anti-Goals
- **Not a thin SQL-to-KV script**: Do not bypass Binder, Logical/Physical planning, or MVCC just to execute basic queries faster.
- **Not unreadable template/macro gymnastics**: Avoid micro-optimizations that obscure database algorithms and hurt maintainability.

---

## 3. Constraints & Build Environment

- **Language**: C++20 (verified locally with Apple Clang 21 on macOS arm64; must stay portable to standard Linux Clang/GCC).
- **Build System**: CMake + Ninja, with `CMakePresets.json` wired to `$env{VCPKG_ROOT}/scripts/buildsystems/vcpkg.cmake`.
- **Dependency Management (User Decision)**: **vcpkg manifest mode (`vcpkg.json`)** exclusively. Planned ports:
  - `rocksdb` — LSM-Tree KV storage engine
  - `libpg-query` — PostgreSQL C parser (`#include <pg_query.h>`, returns JSON parse tree via `pg_query_parse`)
  - `nlohmann-json` — Parse `libpg-query` JSON AST output and serialize catalog/stats metadata
  - `spdlog` — Structured logging
  - `gtest` — Unit & integration testing
- **Networking**: POSIX TCP sockets + per-connection session threads (`std::thread` / `std::jthread`) — zero heavy async framework dependencies; easy to debug concurrent `psql` sessions.
- **Default Server Address (Design Call)**: `127.0.0.1:15432` (configurable via `--host` / `--port`) to avoid colliding with a local PostgreSQL server on port `5432`.

---

## 4. Architectural Approaches Considered

Before selecting the design, three coherent core-engine approaches were evaluated:

| Approach | Storage & Transactions | Execution Engine | Optimizer | Trade-offs |
|---|---|---|---|---|
| **A. Modern Full-Stack Core (Selected)** | Custom timestamp MVCC + order-preserving KV codec on raw RocksDB | Push-based Vectorized Pipeline (`DataChunk` + `SelectionVector`) | Logical/Physical split; RBO + lightweight stats-based CBO (Cascades-ready IR) | Covers all three pillars of modern DB internals (MVCC on KV, vectorized pipelines, layered optimizer). Slightly higher upfront setup for `Vector`/`DataChunk` and row-to-column decoding. |
| **B. Classic Clean Full-Stack** | Custom timestamp MVCC on raw RocksDB | Classic pull-based Volcano (`Init`/`Next` tuple-at-a-time) | RBO + lightweight CBO | Fastest path to end-to-end SQL and natural match with row-oriented RocksDB, but omits modern vectorized & pipeline execution. |
| **C. Managed Txn + Deep Optimizer** | Delegate ACID/locks/snapshots to RocksDB `TransactionDB` | Push-based Vectorized Pipeline | Full Cascades / Memo CBO from day one | Avoids MVCC edge cases and goes deep into optimizer search, but skips hands-on MVCC & concurrency control implementation. |

**Decision**: **Approach A** (User selected). It directly serves the learning objective across all modern database layers while keeping optimizer complexity phased (RBO + lightweight CBO first, Cascades-compatible plan IR for future upgrade).

---

## 5. High-Level Architecture

```text
                psql / libpq / PG Clients
                           │  PG v3 Wire Protocol (TCP, thread-per-connection)
                           ▼
┌──────────────────────────────────────────────────────────┐
│  Server & Session Layer (src/server)                     │
│  PG v3 Framer/Codec │ Session State │ Embedded DB API    │
└──────────────────────────┬───────────────────────────────┘
                           ▼
┌──────────────────────────────────────────────────────────┐
│  SQL Frontend (src/parser, src/binder, src/catalog)      │
│  libpg-query (JSON) ─▶ Internal AST ─▶ Binder ─▶ BoundIR │
│                                          ▲               │
│                                    CatalogCache          │
└──────────────────────────┬───────────────────────────────┘
                           ▼
┌──────────────────────────────────────────────────────────┐
│  Planner & Optimizer (src/planner, src/optimizer)        │
│  Logical Plan ─▶ RBO Passes ─▶ Stats & CBO ─▶ Phys Plan  │
└──────────────────────────┬───────────────────────────────┘
                           ▼
┌──────────────────────────────────────────────────────────┐
│  Vectorized Execution Engine (src/execution)             │
│  PipelineBuilder ─▶ Push Pipelines (Source─▶Op*─▶Sink)   │
│  DataChunk (1024 rows) │ Vector │ SelectionVector        │
└──────────────────────────┬───────────────────────────────┘
                           ▼
┌──────────────────────────────────────────────────────────┐
│  MVCC Transaction Layer (src/txn)                        │
│  TxnManager │ Snapshot Read │ WriteBuffer │ ConflictChk  │
│  Statement-Level Snapshot │ Atomic Commit │ Async GC     │
└──────────────────────────┬───────────────────────────────┘
                           ▼
┌──────────────────────────────────────────────────────────┐
│  Storage & Codec Layer (src/storage)                     │
│  MemComparable Key Codec │ Row/Index Codec │ RocksDB CFs │
│  cf_meta (Catalog/Seq/TS/Stats) │ cf_data (MVCC Rows/Idx)│
└──────────────────────────────────────────────────────────┘
```

### Proposed Directory Layout (Design Call)
```text
rocksql/
├── CMakeLists.txt
├── CMakePresets.json
├── vcpkg.json
├── src/
│   ├── common/       # Status/Result<T>, Type/Value, config, logging
│   ├── storage/      # RocksDB wrapper, ColumnFamilies, MemComparable key/row codec
│   ├── txn/          # TxnManager, Transaction, MergedIterator, ConflictChecker, GC
│   ├── catalog/      # Table/Column/Index/Stats metadata, persistent store, CatalogCache
│   ├── parser/       # libpg-query wrapper, JSON->AST converter, internal AST nodes
│   ├── binder/       # Name resolution, type checking/coercion, BoundStatement/BoundExpr
│   ├── planner/      # LogicalPlan, PhysicalPlan, EXPLAIN formatter
│   ├── optimizer/    # RBO rules, statistics estimator, DP join ordering, index selector
│   ├── execution/    # Vector, DataChunk, ExpressionExecutor, Pipelines, Physical Operators
│   ├── server/       # PG v3 wire protocol, TCP listener, Session, embedded Database API
│   └── main.cpp      # rocksql-server CLI entry point
└── tests/
    ├── unit/         # GoogleTest suites per module
    ├── integration/  # End-to-end SQL + concurrency + crash recovery + psql tests
    └── sqllogictest/ # sqllogictest runner and .test suites (M3)
```

---

## 6. Type System & Vectorized Data Representation

### 6.1 Logical SQL Types
| Milestone | SQL Type | PG Aliases | Physical Representation | Notes |
|---|---|---|---|---|
| **M1** | `BOOLEAN` | `BOOL` | `uint8_t` (0/1) | Three-valued logic with NULL |
| **M1** | `INT4` | `INT`, `INTEGER` | `int32_t` | Signed 32-bit; overflow returns PG `22003` |
| **M1** | `INT8` | `BIGINT` | `int64_t` | Signed 64-bit; overflow returns PG `22003` |
| **M1** | `FLOAT8` | `DOUBLE PRECISION`, `FLOAT` | `double` (IEEE-754) | `-0.0` canonicalized to `+0.0` in keys |
| **M1** | `TEXT` | `VARCHAR`, `CHAR` (length checked if specified) | `std::string` / string view | UTF-8 binary (`C`) collation |
| **M1** | `NULL` | Untyped literal `NULL` | Resolved during binding | Coerces to target column/expression type |
| **M3** | `NUMERIC(p,s)` | `DECIMAL(p,s)` | `__int128` scaled integer (`p <= 38`, `s <= p`) | Exact decimal arithmetic |
| **M3** | `DATE` | `DATE` | `int32_t` (days since `2000-01-01` or Unix epoch, formatted ISO `YYYY-MM-DD`) | PG-compatible text I/O |
| **M3** | `TIMESTAMP` | `TIMESTAMP WITHOUT TIME ZONE` | `int64_t` (microseconds since epoch) | PG-compatible text I/O |

### 6.2 Type Coercion & Null Semantics (PG-Aligned)
- Implicit widening promotions: `INT4 -> INT8 -> NUMERIC -> FLOAT8` (when mixing numeric operands in binary ops).
- String literals (`'123'`) coerce to target column type in `INSERT`/`UPDATE` or comparison against typed columns, matching PostgreSQL's `unknown` literal coercion.
- Explicit casts: both `CAST(expr AS type)` and PostgreSQL `expr::type`.
- SQL Three-Valued Logic: `AND`, `OR`, `NOT` follow standard SQL truth tables; comparisons with `NULL` yield `NULL` (except `IS NULL`, `IS NOT NULL`, `IS DISTINCT FROM`, `IS NOT DISTINCT FROM`).

### 6.3 Columnar Vectorized Representation (Design Call)
- `STANDARD_VECTOR_SIZE = 1024`.
- **`ValidityMask`**: compact bitset (1 bit per row; fast-path `all_valid_` flag skips per-row bit checks when no NULLs are present).
- **`Vector`**:
  - `VectorType`: `FLAT` (contiguous array of `count` elements), `CONSTANT` (single broadcast value), or `DICTIONARY` (indexed via `SelectionVector` into a child vector).
  - Fixed-width data buffer (`std::vector<uint8_t>`) + string arena (`StringHeap`) owning variable-length `std::string_view` payloads for the batch lifetime.
- **`SelectionVector`**: array of `uint32_t` row indices enabling zero-copy lazy filtering across operators.
- **`DataChunk`**: ordered list of `Vector`s matching a `Schema`, plus logical row count `size_`.

---

## 7. Storage Layout & Order-Preserving KV Codec

### 7.1 RocksDB Column Families (Design Call)
A single RocksDB database directory (`--data-dir`, default `./rocksql_data`) uses two Column Families:
1. **`cf_meta`**: Non-MVCC system state (Catalog definitions, ID sequences, table statistics, `last_commit_ts`). Mutated atomically via `WriteBatch`.
2. **`cf_data`**: All MVCC-versioned user table rows and secondary index entries.

### 7.2 MemComparable (Order-Preserving) Key Encoding
Keys are encoded so that RocksDB's default bytewise comparator matches SQL sort order (`ASC` / `DESC`) for single and composite keys, enabling direct prefix scans and range scans.

#### Key Prefixes & Structure
- **Table Row Key** (`cf_data`):
  ```text
  [0x01][table_id: uint32 BE][0x00][encoded_pk_col_1 ... encoded_pk_col_k][~commit_ts: uint64 BE]
  ```
  - If a table is defined without an explicit `PRIMARY KEY`, RockSQL automatically creates a hidden `_rowid` (`INT8`) column populated from a persistent monotonic counter in `cf_meta` and uses it as the table's PK.
- **Secondary Index Key (Non-Unique)** (`cf_data`):
  ```text
  [0x02][table_id: uint32 BE][index_id: uint32 BE][encoded_idx_cols...][encoded_pk_cols...][~commit_ts: uint64 BE]
  ```
- **Unique Secondary Index Key** (`cf_data`):
  - **PostgreSQL `NULL` Semantics**: In PostgreSQL, multiple `NULL` values in a `UNIQUE` index are considered distinct (allowed).
  - If **all** indexed columns are non-NULL:
    ```text
    [0x02][table_id: uint32 BE][index_id: uint32 BE][0x01][encoded_idx_cols...][~commit_ts: uint64 BE]
    ```
    (Primary key is stored in the Value so exact-key lookup detects uniqueness violations directly.)
  - If **any** indexed column is NULL:
    ```text
    [0x02][table_id: uint32 BE][index_id: uint32 BE][0x00][encoded_idx_cols...][encoded_pk_cols...][~commit_ts: uint64 BE]
    ```
    (Appending PK ensures multiple NULL-containing rows have distinct keys and do not conflict.)

#### Per-Type Column Key Encoding (`ASC`)
Every nullable index key column starts with a 1-byte nullability prefix (`0x00` = non-`NULL`, `0x01` = `NULL`, matching PostgreSQL's default `ASC NULLS LAST`; for `DESC` indexes, invert all bytes of the encoded column so `DESC NULLS FIRST` also matches PostgreSQL's default cleanly):
- **`BOOLEAN`**: `0x00` (false), `0x01` (true).
- **`INT4` / `INT8` / `DATE` / `TIMESTAMP`**: XOR the sign bit (`val ^ (1ULL << (bits - 1))`) and write big-endian.
- **`FLOAT8`**: Canonicalize `-0.0 -> +0.0`; treat `NaN` as greater than `+Inf` (PostgreSQL ordering). For finite/Inf IEEE-754 bits `u`: if sign bit is 1 (negative), `~u`; else `u ^ (1ULL << 63)`; write big-endian.
- **`NUMERIC(p,s)`**: Fixed-width signed 128-bit scaled integer (normalized to the column's declared scale `s`), sign-bit flipped, big-endian.
- **`TEXT`**: MemComparable escape encoding (TiDB-style 8-byte chunk encoding or `0x00`→`0x00 0xFF` terminated by `0x00 0x00`). Using **8-byte chunk encoding** (each group of 8 bytes followed by a marker byte `0xFF` if full or `0xFF - pad_count` for final padded group) guarantees lexicographical order and zero delimiter ambiguity in composite keys.

#### MVCC Timestamp Suffix
- Logical keys (everything before the trailing 8 bytes) are suffixed with `~commit_ts` (bitwise NOT of `uint64_t commit_ts`, big-endian).
- Result: for any logical key `K`, versions in RocksDB appear **newest-first**: `(K, ~100)`, `(K, ~80)`, `(K, ~50)`.
- Seeking to `(K, ~read_ts)` lands directly on the newest version with `commit_ts <= read_ts` (if the logical key still matches `K`).

### 7.3 Row & Index Value Encoding
- **Tombstone (deleted version)**: single byte `[0x00]`.
- **Live Table Row**:
  ```text
  [0x01][schema_version: uint16 LE][col_count: uint16 LE]
  [null_bitmap: ceil(col_count/8) bytes]
  [col_offsets: col_count * uint32 LE]
  [raw column payload bytes ...]
  ```
  - Stores all non-null column payloads contiguously with O(1) offset lookup per column, so `SeqScan` only decodes the columns retained by projection pruning directly into `DataChunk` vectors.
- **Secondary Index Value**:
  - Non-unique (or NULL-bearing unique): `[0x01]` (PK is already in the key; `IndexScan` decodes PK from key to point-lookup the table row, or skips table lookup entirely if the index covers all requested columns).
  - Non-NULL unique index: `[0x01][encoded_pk_bytes]` (stores PK for table lookup).

---

## 8. Transaction & MVCC Engine

### 8.1 Concurrency & Isolation Model (Design Call)
- **Logical Timestamp Oracle**: Monotonic `std::atomic<uint64_t> global_ts_` in `TxnManager` (starts at `1`; `0` reserved).
- **Supported Isolation Levels**:
  - **`REPEATABLE READ` (Default — Snapshot Isolation)**: `read_ts` is acquired once at `BEGIN` (or start of first statement after `BEGIN`) and held for the entire transaction.
  - **`READ COMMITTED`**: `read_ts` is refreshed at the start of every statement within the transaction, while preserving Read-Your-Own-Writes.
- **Auto-Commit**: Statements outside explicit `BEGIN` wrap themselves in a single-statement transaction that commits on success and aborts on error.

### 8.2 Write Buffering & Halloween Problem Prevention
- Each transaction maintains an ordered in-memory write buffer:
  `std::map<std::string, WriteEntry> txn_write_set_` (keyed by logical key without timestamp suffix; `WriteEntry` = Put(bytes) or Delete, plus constraint metadata such as `must_not_exist` for `INSERT`/unique keys).
- **Statement-Level Buffer (Design Call)**:
  - Each DML statement (`INSERT`, `UPDATE`, `DELETE`) buffers its mutations into a temporary `stmt_write_set_` while reading from the consistent view `(RocksDB @ read_ts) MERGE (txn_write_set_ as of statement start)`.
  - Only when the statement finishes without error does `stmt_write_set_` merge into `txn_write_set_`.
  - **Two critical benefits**:
    1. **Eliminates the Halloween Problem**: e.g. `UPDATE t SET id = id + 1` never sees its own in-flight writes during its scan.
    2. **Atomic Statement Rollback**: a constraint violation halfway through a multi-row `INSERT`/`UPDATE` leaves `txn_write_set_` untouched.
- **Merged Snapshot Iterator (`TxnIterator`)**:
  - Implements a two-way merge between `txn_write_set_` (in-memory `std::map` iterator) and a `RocksDB` iterator over `cf_data` filtering by `commit_ts <= read_ts` (skipping older versions of the same logical key and suppressing tombstones).
  - `txn_write_set_` takes precedence over RocksDB for matching logical keys (Read-Your-Own-Writes).

### 8.3 Commit Protocol (Optimistic First-Committer-Wins + PG Uniqueness)
- Each `WriteEntry` records its write intent (`INSERT` with `must_not_exist = true` vs `UPDATE_OR_DELETE`) alongside the encoded value/tombstone (Design Call).
- **Statement-time fast-fail**: During `INSERT` / `UPDATE`, the executor checks `txn_write_set_` and the current snapshot for duplicate PK or unique-index keys immediately, failing fast with `23505` and discarding `stmt_write_set_` without corrupting earlier statements in the transaction.
1. **Read-only fast path**: If `txn_write_set_.empty()`, mark committed, unregister from `active_txns_`, and return immediately (no commit lock, no WAL write).
2. **Read-write commit**:
   - Acquire `TxnManager::commit_mutex_` (serializes conflict check + timestamp assignment + atomic `WriteBatch` commit; deadlock-free).
   - **Validation**: For every logical key `K` in `txn_write_set_`:
     - Seek `cf_data` to `(K, ~UINT64_MAX)` (the latest committed version of `K`).
     - If the entry has `must_not_exist` (pure `INSERT` of a PK or non-NULL `UNIQUE` index key): if the latest committed version is a Live value (and was not deleted earlier by this same transaction), **ABORT** with PostgreSQL SQLSTATE `23505` (`duplicate key value violates unique constraint`) — checked *before* timestamp conflict so concurrent duplicate inserts match PostgreSQL semantics rather than returning `40001`.
     - Otherwise (for `UPDATE`/`DELETE` keys, or when an `UPDATE` modifies an existing unique-index key): if a committed version exists with `latest_commit_ts > conflict_ts` (where `conflict_ts = txn.read_ts` under SI, or the per-key statement `read_ts` under `READ COMMITTED`), **ABORT** with PostgreSQL SQLSTATE `40001` (`could not serialize access due to concurrent update`).
   - **Commit**:
     - `commit_ts = ++global_ts_`.
     - Build single `rocksdb::WriteBatch`:
       - For each `(K, entry)` in `txn_write_set_`: `batch.Put(cf_data, K || ~commit_ts, entry.encoded_value_or_tombstone)`.
       - `batch.Put(cf_meta, "meta:last_commit_ts", encode_u64(commit_ts))`.
     - Execute `db->Write(WriteOptions{.sync = config.sync_wal, .disableWAL = false}, &batch)` (configurable `--sync-wal` flag; default `sync = true` for strict durability, overridable to `false` in benchmarks/tests).
   - Release `commit_mutex_` and unregister transaction from `active_txns_`.

### 8.4 Crash Recovery
- Because uncommitted writes reside solely in memory (`txn_write_set_`) and committed writes + `meta:last_commit_ts` land atomically in one RocksDB `WriteBatch` with WAL enabled:
  - On restart, RocksDB replays its WAL cleanly.
  - `TxnManager` reads `cf_meta["meta:last_commit_ts"]` to initialize `global_ts_`.
  - No undo/redo recovery pass or orphan write-intent cleanup is needed.

### 8.5 MVCC Garbage Collection (GC)
- `TxnManager` tracks all active transactions' `read_ts` and computes `gc_safe_ts = min(all active read_ts, global_ts_)`.
- A background GC worker runs periodically (configurable interval, default 30s; plus an explicit trigger hook for deterministic unit testing and `VACUUM` command):
  - Scans `cf_data` grouped by logical key `K`.
  - Keeps all versions with `commit_ts > gc_safe_ts`.
  - Keeps **at most one** newest version with `commit_ts <= gc_safe_ts` (the version visible at `gc_safe_ts`) — unless that version is a Tombstone, in which case all versions `<= gc_safe_ts` including the tombstone can be deleted!
  - Issues RocksDB `Delete` batches for reclaimed keys.

### 8.6 DDL & Catalog Concurrency (Design Call)
- `Catalog` holds a **transaction-scoped** `std::shared_mutex schema_lock_`:
  - Every DML/`SELECT` transaction acquires a **shared** lock on `schema_lock_` for the **entire lifetime of the transaction** (from `BEGIN`—or auto-commit statement start—until `COMMIT`/`ROLLBACK`).
  - DDL (`CREATE/DROP TABLE`, `CREATE/DROP INDEX`) is disallowed inside explicit `BEGIN...COMMIT` blocks in M1–M3 (returns `0A000`) and executes as an auto-committed atomic operation holding an **exclusive** lock on `schema_lock_` (waiting for all active transactions to finish before proceeding).
- Because holding the exclusive `schema_lock_` guarantees **zero concurrent active transactions**:
  - **`CREATE INDEX`** safely scans all live committed rows at the latest timestamp, verifies uniqueness (if `UNIQUE`), and writes all backfilled index entries + index metadata in one atomic `WriteBatch` at a newly allocated `commit_ts`—with no risk of missing uncommitted `txn_write_set_` rows or breaking older active SI snapshots.
  - **`DROP TABLE` / `DROP INDEX`** safely purges the table/index key range in `cf_data` synchronously via RocksDB `DeleteRange` and removes catalog/stats/sequence entries from `cf_meta` in one atomic `WriteBatch`, preventing orphaned writes and removing the need for GC-deferred dropped-OID tombstones.

---

## 9. Catalog & System Metadata

Stored in `cf_meta` (serialized as JSON via `nlohmann-json` for inspectability and easy schema evolution) and cached in an in-memory `CatalogCache` protected by `std::shared_mutex`:

- **Schemas**: default schema `public` (and virtual `pg_catalog` in M4).
- **TableCatalogEntry**: `table_id` (`uint32_t`), `schema_name`, `table_name`, `schema_version`, ordered `columns` (`col_id`, `name`, `type`, `nullable`, `default_expr_sql`), `primary_key_col_ids` (or hidden `_rowid` flag), `indexes`.
- **IndexCatalogEntry**: `index_id` (`uint32_t`), `table_id`, `name`, `is_unique`, `is_primary`, ordered `key_columns` (`col_id`, `is_desc`).
- **TableStats**: `row_count`, per-column `ColumnStats` (`null_frac`, `ndv`, `min_val`, `max_val`), updated by `ANALYZE`.
- **Sequences**: `seq:next_table_id`, `seq:next_index_id`, `seq:rowid:<table_id>` (allocated in batches or persisted atomically).

---

## 10. SQL Frontend: Parser (`libpg-query`) & Binder

### 10.1 Parser Layer (`src/parser`)
1. Call `pg_query_parse(sql.c_str())`.
2. On syntax error: return `Status::Error(SqlState::SYNTAX_ERROR /* 42601 */, err->message)` with cursor position.
3. Parse `result.parse_tree` JSON via `nlohmann::json` and convert supported PG AST nodes (`SelectStmt`, `InsertStmt`, `UpdateStmt`, `DeleteStmt`, `CreateStmt`, `IndexStmt`, `DropStmt`, `ExplainStmt`, `VacuumStmt` / `AnalyzeStmt`, `TransactionStmt`, `A_Expr`, `ColumnRef`, `FuncCall`, `TypeCast`, `BoolExpr`, `NullTest`, `CaseExpr`, `SubLink`, etc.) into strongly-typed internal C++20 AST nodes.
4. Any valid PostgreSQL syntax not yet supported returns `SqlState::FEATURE_NOT_SUPPORTED` (`0A000`) with a clear diagnostic naming the unsupported construct.

### 10.2 Binder Layer (`src/binder`)
- Takes `(AST, CatalogSnapshot)` and produces a `BoundStatement` where:
  - Every table reference resolves to a concrete `table_id` + alias scope.
  - Every column reference resolves to a concrete `(binding_index, col_index, LogicalType)` (no string lookups past Binder!).
  - `SELECT *` and `table.*` expand into explicit bound column lists.
  - Ambiguous column names, unknown tables/columns, duplicate aliases, invalid `GROUP BY` non-aggregated columns, and type mismatches fail cleanly with PG-matching SQLSTATE codes (`42P01` undefined_table, `42703` undefined_column, `42883` undefined_function, `42803` grouping_error, etc.).
  - Implicit type casts are inserted explicitly as `BoundCastExpr`.
  - Standard PG functions/operators mapped to typed built-in function bindings (`+`, `-`, `*`, `/`, `%`, `=`, `<>`, `<`, `<=`, `>`, `>=`, `||`, `LIKE`/`ILIKE`, `ABS`, `LOWER`, `UPPER`, `LENGTH`, `COALESCE`, `NULLIF`, `COUNT`, `SUM`, `AVG`, `MIN`, `MAX`).

---

## 11. Planner & Optimizer

### 11.1 Logical Plan IR (`src/planner`)
Trees of immutable-friendly `LogicalOperator` nodes (designed with uniform child lists and logical properties so a future Cascades/Memo engine can plug in cleanly):
- `LogicalGet` (table_id, projected_col_ids, pushed_filters, optional selected index & key bounds)
- `LogicalValues` (inline constant rows for `INSERT ... VALUES` or `SELECT 1+1`)
- `LogicalFilter`
- `LogicalProjection`
- `LogicalJoin` (`INNER`, `LEFT`, `RIGHT`, `FULL`, `CROSS`, join conditions)
- `LogicalAggregate` (group_by exprs, aggregate calls)
- `LogicalSort` (order_by keys + ASC/DESC + NULLS FIRST/LAST)
- `LogicalLimit` (limit, offset)
- `LogicalDistinct`
- `LogicalInsert`, `LogicalUpdate`, `LogicalDelete`
- `LogicalExplain` (format + analyze flag)

### 11.2 Optimizer Passes (`src/optimizer`)
1. **RBO (Rule-Based Optimization — M1/M2/M3)**:
   - **Constant Folding & Expression Simplification**: evaluate constant subtrees at plan time; simplify boolean tautologies/contradictions (`WHERE FALSE` short-circuits to empty scan).
   - **Predicate Pushdown**: split conjunctive `AND` predicates, push filters down through `Projection` and `Join` (respecting outer-join null-rejection rules) down into `LogicalGet`.
   - **Projection / Column Pruning**: propagate required column sets top-down so `LogicalGet` decodes only columns actually needed by the query.
   - **Index Selection & Range Extraction (M2)**: inspect predicates pushed onto `LogicalGet`; match leading prefix columns of PK or secondary indexes for equality (`=`), `IN`, and range (`<`, `<=`, `>`, `>=`, `BETWEEN`) bounds to form `[low_key, high_key]` scan ranges. Detect **covering indexes** (when all projected columns are present in the index key) to skip table row point lookups!
2. **Statistics & Lightweight CBO (M3)**:
   - `ANALYZE [table_name]` collects and persists `TableStats` (`row_count`, `ndv`, `null_frac`, `min`, `max`).
   - Selectivity estimator: equality `1 / NDV`, range linear interpolation using `[min, max]` (with sensible fallback defaults when stats are absent, e.g., `0.1` for equality, `0.3` for range).
   - **Access Path Costing**: choose between `PrimaryKeyScan`, `SecondaryIndexScan` (covering vs table-fetch), and `SeqScan` using estimated fetched rows + random-lookup penalty factor.
   - **Join Ordering & Build-Side Selection**: dynamic programming (Selinger / DPccp) over join graphs up to 8 relations (greedy fallback above 8) to pick join tree minimizing estimated intermediate cardinality; automatically orient `HashJoin` so the smaller input is the Build side.
3. **Physical Plan Mapping**: lowers optimized `LogicalPlan` to `PhysicalPlan` operators and formats readable trees for `EXPLAIN` / `EXPLAIN ANALYZE`.

---

## 12. Push-Based Vectorized Execution Engine

Inspired by DuckDB / Umbra, execution cleanly separates **streaming pipelines** from **pipeline breakers**:

### 12.1 Operator Roles
- **`PhysicalSource`**: produces `DataChunk`s (up to `1024` rows):
  - `PhysicalSeqScan` (prefix-scans table in `TxnIterator`, decodes pruned columns into `DataChunk`)
  - `PhysicalIndexScan` (range-scans PK or secondary index, optionally point-looks up table rows, populates `DataChunk`)
  - `PhysicalValues`
  - Result readers of materialized sinks (`HashAggSource`, `SortSource`, `DistinctSource`)
- **`PhysicalOperator`** (streaming 1-to-1 / N-to-M transform):
  - `PhysicalFilter` (evaluates boolean predicate vector, builds `SelectionVector`, slices chunk lazily)
  - `PhysicalProjection` (evaluates vectorized expression list)
  - `PhysicalHashJoinProbe` (probes build-side hash table in batch)
  - `PhysicalLimit` (tracks remaining offset/limit; signals early pipeline termination!)
- **`PhysicalSink`** (pipeline breaker / consumer):
  - `PhysicalHashJoinBuild` (builds chained/open-addressed hash table from build-side chunks)
  - `PhysicalHashAgg` (partitioned/hash-table grouped aggregation states for `COUNT/SUM/AVG/MIN/MAX`)
  - `PhysicalSort` (collects chunks and sorts via radix/std::sort with PG NULL ordering)
  - `PhysicalDistinct`
  - `PhysicalInsert`, `PhysicalUpdate`, `PhysicalDelete` (validates NOT NULL / PK / UNIQUE constraints, encodes row & index KV mutations into `stmt_write_set_`, returns affected row count)
  - `QueryResultSink` (collects or streams result chunks to PG wire protocol / C++ result object)

### 12.2 Pipeline Builder & Scheduler
- `PipelineBuilder` traverses the `PhysicalPlan` tree and produces a DAG of `Pipeline`s (`Source -> [Operator...] -> Sink`).
- Child build pipelines (e.g., `HashJoinBuild`) are registered as dependencies of their parent probe pipelines and execute to completion first.
- Each pipeline runs a tight vectorized push loop:
  ```cpp
  while (source.GetData(chunk) != SourceResult::FINISHED) {
      for (auto* op : operators) {
          if (op->Execute(chunk, out_chunk) == OperatorResult::FINISHED) goto done;
          chunk = std::move(out_chunk);
      }
      if (sink.Consume(chunk) == SinkResult::FINISHED) break;
  }
  sink.Finalize();
  ```
- Execution stays single-threaded per query in M1–M3 (multi-connection concurrency comes from session threads), while the Pipeline/Sink abstraction cleanly supports future Morsel-driven intra-query parallelism.

---

## 13. PostgreSQL v3 Wire Protocol & Session Layer

### 13.1 Embedded API & Server Separation
- Core engine exposes a clean C++ API (`Database::Open(config)` -> `Session` -> `Execute(sql) -> QueryResult`).
- The TCP server (`rocksql-server`) is a thin protocol adapter over `Session`, so unit/integration tests and `sqllogictest` run in-process at maximum speed while `psql` integration tests exercise the full wire protocol.

### 13.2 PG v3 Wire Protocol Details
- **Startup Handshake**:
  - Detect `SSLRequest` (`len=8, code=80877103`) -> reply `'N'` (reject SSL cleanly so `psql` retries plaintext).
  - Read `StartupMessage` (`protocol=196608 / 3.0`), extract `user` & `database`.
  - Send `AuthenticationOk ('R', 0)`, standard `ParameterStatus ('S')` pairs (`server_version=16.0 (RockSQL)`, `client_encoding=UTF8`, `server_encoding=UTF8`, `DateStyle=ISO, MDY`, `TimeZone=UTC`, `standard_conforming_strings=on`), `BackendKeyData ('K')`, and `ReadyForQuery ('Z', 'I')`.
- **Simple Query Protocol (`'Q'`) — M1**:
  - Supports multi-statement query strings separated by `;` (as `libpg-query` returns a list of statements).
  - Streams `RowDescription ('T')` (with accurate PG type OIDs: `BOOL=16`, `INT8=20`, `INT4=23`, `TEXT=25`, `FLOAT8=701`, `DATE=1082`, `TIMESTAMP=1114`, `NUMERIC=1700`), `DataRow ('D')` (PG text format, `-1` length for NULL), `CommandComplete ('C')` (`SELECT N`, `INSERT 0 N`, `UPDATE N`, `DELETE N`, `CREATE TABLE`, `BEGIN`, `COMMIT`, `ROLLBACK`, etc.), or `EmptyQueryResponse ('I')`.
  - On error: send `ErrorResponse ('E')` with `S` (ERROR), `C` (PG 5-char `SQLSTATE`), `M` (message). If inside an explicit transaction, transition session state to `FAILED_TXN` (`ReadyForQuery('E')`) and reject subsequent commands until `ROLLBACK` (matching real PostgreSQL).
- **Extended Query Protocol (`'P'`, `'B'`, `'D'`, `'E'`, `'S'`, `'C'`) — M4**:
  - Prepared statements (`$1, $2` parameter binding) and portals so standard drivers (`libpq` parameterized queries, `psycopg`, JDBC, `pgx`) work seamlessly.
- **Session Cleanup**: `Terminate ('X')` or unexpected socket disconnect cleanly rolls back any open transaction and releases resources.

---

## 14. Phased Milestones & Exit Criteria

### Milestone 1 — Vertical End-to-End MVP
- **Scope**:
  - CMake + vcpkg manifest build (`rocksdb`, `libpg-query`, `nlohmann-json`, `spdlog`, `gtest`).
  - `cf_meta` + `cf_data`, MemComparable key codec (`BOOL`, `INT4`, `INT8`, `FLOAT8`, `TEXT`, `NULL`), row value codec.
  - Persistent Catalog (`CREATE TABLE`, `DROP TABLE`, primary key & hidden `_rowid`).
  - `libpg-query` parser adapter + Binder + basic Logical/Physical planner.
  - Vectorized `DataChunk` / `Vector` / `SelectionVector` + `ExpressionExecutor` + `SeqScan`, `Filter`, `Projection`, `Values`, `Insert`.
  - Single-statement auto-commit transactions on RocksDB.
  - PG v3 Simple Query server (`rocksql-server`).
- **Exit Criteria**: Start `rocksql-server`, connect via local `psql -h 127.0.0.1 -p 15432`, run `CREATE TABLE`, `INSERT`, `SELECT ... WHERE ...`, restart server, and read persisted rows back; all M1 unit & `psql` integration tests pass.

### Milestone 2 — Transactions, MVCC, Indexes & Full DML
- **Scope**:
  - Explicit `BEGIN [ISOLATION LEVEL REPEATABLE READ | READ COMMITTED]`, `COMMIT`, `ROLLBACK`.
  - Full MVCC Snapshot Isolation (`TxnIterator` with Read-Your-Own-Writes, statement-level buffer preventing Halloween problem, First-Committer-Wins conflict detection returning `40001`, UNIQUE/PK enforcement returning `23505`).
  - Background MVCC version GC + `VACUUM` trigger; synchronous `DeleteRange` cleanup on `DROP TABLE`/`DROP INDEX` under transaction-scoped exclusive `schema_lock_`.
  - Primary key point/range scans (`PhysicalIndexScan`) + secondary & unique indexes (`CREATE [UNIQUE] INDEX`, `DROP INDEX`, index backfill, covering-index detection).
  - `UPDATE` (including PK and indexed-column updates), `DELETE`, `EXPLAIN`.
- **Exit Criteria**: Concurrent multi-session tests verify Snapshot Isolation (no dirty reads, repeatable reads, concurrent write-write conflict abort, unique violation abort), crash-recovery test passes, `EXPLAIN` shows index scan vs seq scan, GC reclaims obsolete versions without breaking active snapshots.

### Milestone 3 — Modern Query Execution, Optimizer & Verification
- **Scope**:
  - Full Push-based Pipeline DAG execution (`PipelineBuilder`).
  - Blocking & relational operators: `HashJoin` (Inner/Left/Right/Full), `NestedLoopJoin` (non-equi / cross), `HashAgg` (`GROUP BY`, `HAVING`, `COUNT/SUM/AVG/MIN/MAX`), `Sort` (`ORDER BY ... ASC/DESC NULLS FIRST/LAST`), `Limit`/`Offset`, `Distinct`.
  - Full RBO suite (constant folding, predicate pushdown across joins, projection pruning) + `ANALYZE` statistics collection + lightweight CBO (access path costing, DP join ordering, build-side selection) + `EXPLAIN ANALYZE`.
  - Additional PG types: `NUMERIC(p,s)`, `DATE`, `TIMESTAMP`, `LIKE`/`ILIKE`, `CASE WHEN`, `COALESCE`.
  - Embedded `sqllogictest` runner executing newly authored (and selectively adapted) `.test` suites scoped strictly to M1–M3 SQL features (Design Call). Features outside M1–M3 such as `UNION`/`INTERSECT`/`EXCEPT`, `COUNT(DISTINCT ...)`, `DEFAULT`/`CHECK`/`FOREIGN KEY` constraints, and extra PG type aliases (`SMALLINT`/`REAL`) are deferred to M4+ rather than pulled in implicitly by an upstream corpus.
- **Exit Criteria**: Complex multi-table analytical/OLTP queries (joins + group by + having + order by + limit) produce results matching PostgreSQL 18 on identical datasets; `EXPLAIN ANALYZE` reports accurate row counts; `sqllogictest` suite passes 100%.

### Milestone 4 — Extended PG Ecosystem Compatibility (Follow-up)
- **Scope**:
  - PG v3 Extended Query Protocol (`Parse`/`Bind`/`Describe`/`Execute`/`Sync`, `$1..$n` parameters).
  - Subqueries (scalar, `IN`, `EXISTS`, derived tables) and non-recursive CTEs (`WITH`).
  - Virtual `pg_catalog` tables (`pg_class`, `pg_namespace`, `pg_attribute`, `pg_type`) supporting `psql` meta-commands (`\dt`, `\d <table>`).
  - Optional future tracks: Window functions (`OVER (PARTITION BY ... ORDER BY ...)`), Cascades/Memo optimizer upgrade, Morsel-driven parallel pipelines.

---

## 15. Verification & Testing Strategy

1. **Module Unit Tests (`tests/unit/`)**:
   - **Codec**: Roundtrip & property tests verifying `encode(a) < encode(b) <=> a < b` across edge values (`INT_MIN`, `-1`, `0`, `INT_MAX`, `-Inf`, `-0.0`, `+0.0`, `+Inf`, `NaN`, strings with embedded `\0`, composite keys, `DESC`, `NULL`).
   - **MVCC**: Deterministic multi-transaction interleaving tests covering Snapshot Isolation, `READ COMMITTED`, Read-Your-Own-Writes, Halloween problem (`UPDATE t SET k = k + 1`), write-write conflicts (`40001`), unique index NULL rules, and GC safety with pinned snapshots.
   - **Frontend & Optimizer**: Binder error SQLSTATE tests, type coercion matrix, RBO rewrite assertions, join order costing tests.
   - **Execution**: Vectorized operator tests with `FLAT`/`CONSTANT`/`DICTIONARY` vectors, `SelectionVector`s, NULL propagation, and empty batches.
2. **Crash Recovery Tests**: Spawn/close/reopen RocksDB data directory across committed and uncommitted transactions; verify durability and monotonic `global_ts_` resumption.
3. **Live `psql` Integration Tests**: Launch `rocksql-server` on an ephemeral port and execute real `psql` scripts verifying wire protocol handshake, multi-connection concurrency, error reporting, and result formatting.
4. **Differential & `sqllogictest` Suites (M3)**: Compare query outputs against reference expected outputs (and optionally local `postgresql@18`) to catch subtle SQL semantics bugs.

---

## 16. Summary of Design Calls & What Is Left to the Builder

### Calls Made in This Spec (User-Overridable)
- Optimistic First-Committer-Wins Snapshot Isolation with in-memory transaction & statement write buffers (rather than pessimistic row locks), returning PostgreSQL `23505` for concurrent duplicate `INSERT`s and `40001` for concurrent `UPDATE`/`DELETE` write-write conflicts.
- Transaction-scoped `schema_lock_` (shared lock for transaction duration; exclusive lock for auto-committed DDL, disallowing DDL inside `BEGIN...COMMIT` in M1–M3) so `CREATE INDEX` backfill and synchronous `DROP` `DeleteRange` cleanup are race-free without schema-version MVCC.
- Single RocksDB instance with two Column Families (`cf_meta`, `cf_data`).
- Background GC worker with `VACUUM` trigger (rather than a custom RocksDB `CompactionFilter`).
- Thread-per-connection POSIX TCP server defaulting to `127.0.0.1:15432`.
- `nlohmann-json` for both `libpg-query` AST ingestion and `cf_meta` serialization.
- `STANDARD_VECTOR_SIZE = 1024`; in-memory blocking operators for M1–M3; UTF-8 `C` collation.
- M3 `sqllogictest` runner runs newly authored / selectively adapted `.test` suites scoped to M1–M3 SQL features (not an entire upstream SQLite/DuckDB corpus).

### Explicitly Left to the Builder
- Exact CMake target granularity (monolithic static lib vs per-module libs) and internal header/source file splitting within `src/<module>/`.
- Hash table internals for `HashJoin` / `HashAgg` (linear probing vs Robin Hood vs chaining) and string arena chunk sizing.
- CLI flag parsing library or hand-rolled parser for `rocksql-server`.
- Exact formatting details of `EXPLAIN` output and `spdlog` log patterns.
- Whether `sqllogictest` parser is implemented directly (~200 LOC in C++) or adapted from an existing header.
