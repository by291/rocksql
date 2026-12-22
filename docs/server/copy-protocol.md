# Extended COPY Protocol

RockSQL implements the native PostgreSQL v3 `COPY` wire streaming sub-protocol (`STDIN` / `STDOUT`) and secure-by-default sandboxed server-side file I/O (`--copy-dir`) across **four native data formats**: **`TEXT`**, **`CSV`**, **`JSONL` / `NDJSON`**, and **Excel `.xlsx` (ECMA-376 OOXML)**. All `COPY` import and export operations run transactionally over RockSQL's standard MVCC write (`PhysicalInsert`) and streaming read (`QueryStreamRunner`) pipelines.

Related documentation:
- [Server Lifecycle](./server-lifecycle.md)
- [PostgreSQL v3 Wire Protocol](./wire-protocol.md)
- [SQL Reference](../query/sql-reference.md)
- [Server Configuration](../operations/configuration.md)
- [Observability](../operations/observability.md)

---

## 1. Module Architecture & Compile Firewalls (`src/server/copy/`)

All `COPY` implementation lives in `src/server/copy/` (compiled into `rocksql_server`, linking `PRIVATE libzip::zip expat::expat ZLIB::ZLIB`):

| File | Responsibility |
|---|---|
| `copy_options.{hpp,cpp}` | `CopyFormat`, `CopyOnError`, `CopyOptions` parsing/validation, file-extension format inference, `ResolveAndValidateCopyPath()` sandbox guard, and `CopyRowReader` / `CopyRowWriter` interfaces. |
| `copy_text_csv.{hpp,cpp}` | Stateful streaming `TEXT` & RFC 4180 `CSV` parsers (safe across arbitrary 1-byte chunk splits, multiline quoted CSV, `\r\n`, UTF-8 BOM, `\.`) and encoders. |
| `copy_jsonl.{hpp,cpp}` | Streaming `JSONL`/`NDJSON` reader & writer delegating JSON parsing/formatting to `common/types/jsonb_utils.hpp` (zero `<simdjson.h>` leak). |
| `copy_xlsx.{hpp,cpp}` | Native OOXML `.xlsx` reader & writer using `libzip` (pure `zlib`-only, `default-features: false`) + `expat` SAX XML streaming. |
| `copy_executor.{hpp,cpp}` | `CopyInSession` (binds target table/defaults/`IDENTITY`/`CHECK`/`WHERE`/`PhysicalInsert`, feeds `1,024`-row `DataChunk`s, enforces `ON_ERROR 'ignore'`) and `CopyOutSession` (drives streaming scans + `PointPlan` fast path into bounded 64 KiB chunks or atomic file output). |
| `session_copy_coordinator.{hpp,cpp}` | Session collaborator owning active `CopyInSession` / `CopyOutSession` lifecycles and portal COPY status. |

**Enforced Firewall Rules (`scripts/check_layer_deps.py`)**:
- **Third-party confinement**: `<zip.h>`, `<expat.h>`, and `<zlib.h>` are confined strictly to `src/server/copy/copy_xlsx.cpp`.
- **Session & transaction isolation**: Inside `src/server/copy/`, only `copy_executor.cpp` may include `txn/txn.hpp` or `server/session_internal.hpp`; `session_copy_coordinator.hpp` stays free of `txn/txn.hpp`, `session_internal.hpp`, and `server/wire/*`.

---

## 2. SQL Syntax & Option Matrix

```sql
COPY table_name [ ( column_name [, ...] ) ]
  FROM { 'filename' | STDIN }
  [ [ WITH ] ( option [, ...] ) ]
  [ WHERE condition ];

COPY { table_name [ ( column_name [, ...] ) ] | ( query ) }
  TO { 'filename' | STDOUT }
  [ [ WITH ] ( option [, ...] ) ];
```

Both modern `WITH (...)` syntax and legacy PostgreSQL pre-9.0 option lists (`CSV HEADER`, `DELIMITER ','`) are supported. `COPY ... PROGRAM` is permanently rejected (`0A000`) for security.

| Option | Values | Default | Applicability & Validation |
|---|---|---|---|
| `FORMAT` | `text`, `csv`, `jsonl` (`ndjson`), `xlsx` (`excel`) | Inferred from file extension if `filename` set (`.csv`, `.tsv`/`.txt`, `.jsonl`/`.ndjson`, `.xlsx`); else `text` | Explicit `FORMAT` overrides extension inference; unknown format -> `22023`. |
| `HEADER` | `true`, `false`, `'match'` | `false` (`TEXT`/`CSV`), `true` (`XLSX`) | `'match'` on `FROM` (`CSV`/`XLSX`) verifies exact header column names, count, and order (`22P04` on mismatch). |
| `DELIMITER` | Single 1-byte ASCII char (not `\r`, `\n`, `"`) | `'\t'` (`TEXT`), `','` (`CSV`) | `TEXT`/`CSV` only (`0A000` on `JSONL`/`XLSX`). |
| `NULL` | Any string without `\r`/`\n` | `"\N"` (`TEXT`), `""` (`CSV`) | `TEXT`/`CSV` only. |
| `QUOTE` / `ESCAPE` | Single 1-byte char | `'"'` / same as `QUOTE` | `CSV` only. |
| `FORCE_QUOTE` | `*` or `(col1, ...)` | None | `CSV` `TO` only. |
| `FORCE_NOT_NULL` / `FORCE_NULL` | `*` or `(col1, ...)` | None | `CSV` `FROM` only. |
| `SHEET` | Sheet name string or 1-based positive integer | Import: sheet `1`; Export: `"Sheet1"` | `XLSX` only. Export name validated (`1..31` chars, no `[]:*?/\\`). |
| `ON_ERROR` | `'stop'`, `'ignore'` | `'stop'` | `FROM` only (PostgreSQL 17 semantics): `'ignore'` skips malformed/unparseable rows and increments `total_rows_skipped`; constraint violations (`PK`/`UNIQUE`/`FK`/`CHECK`/`NOT NULL`) still abort. |
| `ENCODING` | `'UTF8'` / `'UTF-8'` | `'UTF8'` | Non-UTF-8 rejected with `0A000`. |

---

## 3. Format Semantics

### 3.1 `TEXT`
- Tab-delimited (`DELIMITER`), `\n` or `\r\n` line endings on input, recognizes standalone `\.` end-of-data marker, decodes/encodes PostgreSQL backslash escapes (`\b`, `\f`, `\n`, `\r`, `\t`, `\v`, `\\`, `\ooo`, `\xhh`, `\<delim>`), distinguishes unescaped `\N` (SQL `NULL`) from escaped `\\N` (literal `"\N"`), and parses/formats all **18 concrete SQL types** (including `JSONPATH` and `GEOMETRY` WKT/EWKT/EWKB) via `Value::ParseFromText` / `Value::ToString`.

### 3.2 `CSV`
- RFC 4180 stateful streaming scanner supporting multiline quoted fields, doubled quotes (`""`) or custom `ESCAPE`, `\r\n`/`\n`, and UTF-8 BOM stripping.
- Unquoted match against `NULL` yields SQL `NULL` (unless in `FORCE_NOT_NULL`); quoted match yields literal text (unless in `FORCE_NULL`). Export quotes fields containing `DELIMITER`, `QUOTE`, `\r`, `\n`, matching `NULL`, or listed in `FORCE_QUOTE`.

### 3.3 `JSONL` / `NDJSON`
- Strips UTF-8 BOM and skips blank lines.
- **Import**: Parses each line via `simdjson`-backed `jsonb::ParseTextToBinary` + `DecodeBinaryToNode` (top-level must be a JSON object -> `22P02`). Maps keys by column name (missing keys apply column `DEFAULT` or `NULL`; extra keys ignored). Numbers parse from exact decimal raw text (`NUMERIC` lossless); arrays/objects convert recursively for `JSONB`, `VECTOR`, `ARRAY`, and `STRUCT`.
- **Export**: Emits one compact RFC 8259 JSON object per line in exact projection column order via `jsonb::AppendCompactJsonValue`.

### 3.4 `XLSX` (Excel OOXML)
- **Binary Wire Framing**: `CopyInResponse ('G')` / `CopyOutResponse ('H')` advertise `overall_format = 1` (binary) so `psql \copy` and `psycopg3` stream raw ZIP bytes untouched.
- **Bounded Staging**: Because ZIP's Central Directory is at EOF, wire `STDIN`/`STDOUT` `.xlsx` streams through RAII temporary files under `<data_dir>/tmp/copy_{in,out}_*.xlsx` capped by `--copy-max-xlsx-bytes` (default `128 MiB`, range `[1 MiB, 4 GiB]`, unlinked unconditionally on completion/abort/destructor). Server-side file `COPY FROM` opens directly via `zip_open()` with zero copy; file `COPY TO` writes a sibling temp file and atomically `rename()`s on success.
- **Import (`libzip` + `expat` SAX)**:
  - Parses `xl/workbook.xml` (`date1904` + sheet list), `xl/_rels/workbook.xml.rels` (rejecting `..` zip-slip paths), `xl/styles.xml` (built-in date/time format IDs `14..22`, `45..47` plus custom date format strings), and `xl/sharedStrings.xml` (rich-text `<r><t>` concatenation, zip-bomb bounded by `copy_max_xlsx_bytes`).
  - Streams `xl/worksheets/sheetN.xml` in `64 KiB` `zip_fread()` chunks, placing sparse cell coordinates (`A1`, `AB12`) accurately, converting 1900 (Lotus leap-year adjusted) and 1904 Excel serial dates/timestamps to microsecond precision, and routing Excel error cells (`#REF!`, `#DIV/0!`, `#N/A`) through `ON_ERROR`.
- **Export (`libzip` + streaming XML)**: Generates a valid ECMA-376 workbook with 4 styles (General, Bold Header, `yyyy-mm-dd`, `yyyy-mm-dd hh:mm:ss`) and streams rows in `O(1)` RAM using `inlineStr` (`<is><t>`) for strings and typed `<c t="n">`/`<c t="b">` cells for numbers, booleans, and Excel serial dates/timestamps.

---

## 4. Path Sandbox Security Policy (`--copy-dir`)

Server-side file `COPY` (`FROM/TO '<path>'`) is **disabled by default** (`42501 INSUFFICIENT_PRIVILEGE`, directing users to `STDIN`/`STDOUT` / `psql \copy` or `--copy-dir`). When `--copy-dir <path>` (`ROCKSQL_COPY_DIR`) is configured, `ResolveAndValidateCopyPath()`:
1. Rejects `PROGRAM` (`0A000`), empty paths, and embedded NUL bytes (`22023`).
2. Canonicalizes `copy_allowed_dir` (`fs::canonical`; must exist and be a directory).
3. For `FROM`: canonicalizes the target, verifies it is a regular file, and enforces strict path-component prefix containment inside `canon_root` (blocking `../` traversal and symlink escapes).
4. For `TO`: canonicalizes the parent directory inside `canon_root`, rejects `"."`/`".."` leaf names, and verifies any pre-existing target is neither a directory nor a symlink pointing outside `canon_root`.

---

## 5. Transactional Execution, Wire State Machine & Telemetry

### 5.1 Transactional Pipeline Reuse
- **MDL**: `COPY FROM` acquires `ROW_EXCLUSIVE` on the target table, `ACCESS_SHARE` on FK parent tables, and post-bind `SHARE` on `DEFAULT`/`IDENTITY` sequences. `COPY TO` acquires `ACCESS_SHARE` on target/query relations.
- **`COPY FROM`**: Binds column defaults (`Binder::BindTableColumnDefault`), `CHECK` constraints, and optional `WHERE` (`Binder::BindCopyWhereExpr`), then feeds `1,024`-row `DataChunk` batches into `PhysicalInsert::Consume()` (or `PhysicalPartitionInsert` on partitioned tables and `AppendOnlyWriteBuffer` on `USING pax` / `APPEND_ONLY` tables) inside `TxnStatementScope` — enforcing all constraints, FK cascades, B-Tree/`GIN` indexes, `cf_blob` `TOAST` externalization (`min_blob_size = 1024`), `cagg_dirty` tracking, savepoints, SSI, and all 5 sidecar `ChangeStream` engines (Columnar, HNSW, BM25/Trigram, Graph, Spatial) automatically.
- **`COPY TO`**: Rejects `COPY view_name TO` (`0A000`) and non-`RETURNING` DML queries (`0A000`), handles both `PointPlan` fast paths and streaming pipeline `DataChunk`s, and streams `<= 64 KiB` frames with TCP backpressure.

### 5.2 PostgreSQL v3 Wire Loops (`src/server/wire/pg_connection_copy_notify.cpp`)
- Frontend frames `'d'` (`CopyData`), `'c'` (`CopyDone`), and `'f'` (`CopyFail`) decode in **both** standard `DecodeFrontendFrame()` and `ReadOversizedMessageBody()` (`> 8 KiB`, supporting `psycopg3`'s `32 KiB`–`128 KiB` `CopyData` frames).
- **`RunCopyInLoop`**: Emits and immediately flushes `CopyInResponse ('G')`. On mid-stream `FeedCopyInChunk` error, records `copy_error` and continues draining incoming `CopyData` frames until `CopyDone` / `CopyFail` so TCP framing stays 100% synchronized. Supports both Simple Query (`psql \copy`) and Extended Query (`Parse`/`Bind`/`Execute` — skipping `ExecuteFusedBindExecuteSync` for `COPY` portals).
- **`RunCopyOutLoop`**: Emits `CopyOutResponse ('H')`, streams `<= 64 KiB` `CopyData ('d')` frames with `FlushIfAboveThreshold()` backpressure, and terminates with `CopyDone ('c')` + `CommandComplete("COPY N")` (omitting `'c'` on mid-stream error per PG v3 spec).
- Pending async `'A'` notifications remain buffered during COPY IN/OUT until the session returns to `IDLE` `ReadyForQuery ('I')`.

### 5.3 Live Observability (`pg_catalog.rocksql_copy_stats`)

Lock-free 1-row telemetry view (`src/catalog/pg_catalog/rocksql_telemetry_views.cpp`, backed by atomic counters on `Database`) reporting:
`active_copy_sessions`, `total_copy_in`, `total_copy_out`, `total_rows_imported`, `total_rows_exported`, `total_rows_skipped`, `total_bytes_in`, `total_bytes_out`, paired with structured `RSQL_LOG(AUDIT, INFO, "copy_complete", ...)` audit events.
