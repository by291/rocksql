# Extended `COPY` Protocol (TEXT / CSV / JSONL / Excel `.xlsx`) Design Specification

**Date:** 2026-12-14  
**Scope:** Roadmap Item 3B — Native PostgreSQL v3 `COPY` wire protocol (`STDIN`/`STDOUT` streaming + sandboxed server-side file I/O) with 4 native data formats (`TEXT`, `CSV`, `JSONL`, `XLSX`), extension-based format inference, `ON_ERROR 'stop' | 'ignore'`, full transactional MVCC/constraint/index reuse, and live observability.

---

## 1. Goals & Non-Goals

### Goals
1. **Full PostgreSQL v3 `COPY` Wire Sub-Protocol (`STDIN` / `STDOUT`)**:
   - Supports `CopyInResponse` (`'G'`), `CopyOutResponse` (`'H'`), `CopyData` (`'d'`), `CopyDone` (`'c'`), and `CopyFail` (`'f'`) across both **Simple Query** (`psql \copy`, `psycopg3 cur.copy()`) and **Extended Query** (`Parse`/`Bind`/`Describe`/`Execute`/`Sync`).
   - Allows any remote or local client to import/export local `.txt`/`.tsv`/`.csv`/`.jsonl`/`.xlsx` files over the wire with **zero server filesystem exposure**.
2. **Secure-by-Default Server-Side File `COPY`**:
   - Server-side file `COPY ... FROM/TO '<path>'` is **disabled by default** (`42501 INSUFFICIENT_PRIVILEGE` with actionable hint to use `STDIN`/`STDOUT` / `psql \copy` or `--copy-dir <dir>`).
   - When `DbConfig::copy_allowed_dir` (`--copy-dir <dir>` / `ROCKSQL_COPY_DIR`) is configured, server-side file paths are strictly confined inside the canonicalized directory (blocking `../` traversal, symlink escapes, and special files).
   - `COPY ... FROM/TO PROGRAM` is unconditionally rejected (`0A000 FEATURE_NOT_SUPPORTED`).
3. **Four Native Formats with Zero Hand-Written XML/ZIP/JSON Parsers**:
   - **`TEXT`**: PostgreSQL default tab-delimited format (`\N` NULL, backslash escapes, `\.` terminator).
   - **`CSV`**: RFC 4180 + PostgreSQL options (`HEADER [true|false|match]`, `DELIMITER`, `QUOTE`, `ESCAPE`, `NULL`, `FORCE_QUOTE`, `FORCE_NOT_NULL`, `FORCE_NULL`, UTF-8 BOM strip).
   - **`JSONL` / `NDJSON`**: One UTF-8 JSON object per line, reusing RockSQL's existing `simdjson`-backed `jsonb` codec (`common/types/jsonb_codec.cpp`) with exact column-name mapping and lossless `NUMERIC` ingestion.
   - **`XLSX` (Excel 2007+ OOXML)**: Powered by `libzip` (with `default-features: false`, pure `zlib`-only, zero OpenSSL/bzip2/lzma) + `expat` streaming SAX XML parser + `zlib` (already installed in `vcpkg_installed`). Supports `SHEET '<name|1-based-index>'`, `HEADER`, Excel serial dates/timestamps (1900 & 1904 systems), `sharedStrings` + `inlineStr` + rich text runs, sparse cell coordinates, typed numeric/boolean/date export, and streaming `O(1)`-RAM worksheet emission via `inlineStr`.
4. **Ergonomic Extensions**:
   - Automatic format inference from file extension when `FORMAT` is omitted on file paths (`.csv` → `CSV`, `.tsv`/`.txt` → `TEXT`, `.jsonl`/`.ndjson` → `JSONL`, `.xlsx` → `XLSX`).
   - `ON_ERROR 'stop' | 'ignore'` (PostgreSQL 17 semantics: skips malformed/unparseable input rows during `COPY FROM` and records skipped row count).
   - `COPY tbl FROM ... WHERE <predicate>` row filtering prior to insertion.
5. **100% Reuse of Transactional MVCC Write & Streaming Read Pipelines**:
   - `COPY FROM` feeds `1,024`-row `DataChunk` batches directly into `PhysicalInsert::Consume()` inside `TxnStatementScope`, automatically enforcing PK, `UNIQUE`, `NOT NULL`, `CHECK`, foreign keys, column `DEFAULT`s, secondary indexes, SSI, savepoints, and Columnar / HNSW / BM25 delta propagation.
   - `COPY TO` (both `COPY tbl [(cols)] TO` and `COPY (SELECT ... / DML RETURNING ...) TO`) streams via `OpenStreamingQuery` + `ResultBatchSink` with bounded RAM and TCP backpressure.

### Non-Goals
- PostgreSQL internal `BINARY` (`PGCOPY\n\377\r\n\0` OID wire format) — deferred to a later iteration if needed.
- Legacy Excel `.xls` (BIFF8 OLE2 binary format) — only standard `.xlsx` (ECMA-376 OOXML) is supported.
- Formula evaluation inside `.xlsx` — reads cached `<v>` formula results stored by Excel/LibreOffice/openpyxl.
- `COPY ... PROGRAM` shell execution — permanently disallowed for security.

---

## 2. Module Placement, Dependencies & Compile Firewall

### Dependencies (`vcpkg.json` & `CMakeLists.txt`)
Add three tiny pure-C libraries (zero OpenSSL, zero heavy transitive deps):
```json
"zlib",
"expat",
{
  "name": "libzip",
  "default-features": false
}
```
- `CMakeLists.txt`:
  - `find_package(ZLIB REQUIRED)` → `ZLIB::ZLIB`
  - `find_package(expat CONFIG REQUIRED)` → `expat::expat` (verified against installed `expat-config.cmake`; fallback `EXPAT::EXPAT` if aliased)
  - `find_package(libzip CONFIG REQUIRED)` → `libzip::zip`
  - Link `PRIVATE libzip::zip expat::expat ZLIB::ZLIB` strictly into `rocksql_server`.
- No new CMake static library is added; RockSQL's 6-library acyclic build DAG (`rocksql_common` → `rocksql_storage` → `rocksql_core` → `{rocksql_execution, rocksql_frontend}` → `rocksql_server`) remains unchanged with 0 cycles.

### New Files & Compile-Firewall Boundaries
All `COPY` implementation lives in a dedicated subdirectory `src/server/copy/` compiled into `rocksql_server`:

| File | Responsibility |
|---|---|
| `src/server/copy/copy_options.hpp`, `.cpp` | `CopyFormat`, `CopyOnError`, `CopyOptions` option parsing/validation, extension format inference, `ResolveAndValidateCopyPath()` sandbox guard, and abstract `CopyRowReader` / `CopyRowWriter` interfaces. |
| `src/server/copy/copy_text_csv.hpp`, `.cpp` | Streaming incremental `TEXT` & `CSV` parsers (safe across arbitrary chunk splits, multiline quoted CSV, `\r\n`, UTF-8 BOM, `\.`) and encoders (`FORCE_QUOTE`, PG escapes). |
| `src/server/copy/copy_jsonl.hpp`, `.cpp` | Streaming `JSONL`/`NDJSON` reader & writer delegating JSON parsing/conversion to `common/types/jsonb_utils.hpp` (zero `<simdjson.h>` leak). |
| `src/server/copy/copy_xlsx.hpp`, `.cpp` | Native OOXML `.xlsx` reader & writer using `libzip` + `expat` SAX streaming (`workbook.xml`, `workbook.xml.rels`, `styles.xml`, `sharedStrings.xml`, `sheetN.xml`). |
| `src/server/copy/copy_executor.hpp`, `.cpp` | `CopyInSession` (binds target table/cols/defaults/`IDENTITY`/`CHECK`/`WHERE`/`PhysicalInsert`, feeds `1,024`-row `DataChunk`s, handles `ON_ERROR 'ignore'`) and `CopyOutSession` (drives streaming scan/query + `PointPlan` fast path via `ResultBatchSink` into bounded 64 KiB output chunks or atomic file output). |

**Compile-Firewall Rules (`scripts/check_layer_deps.py`)**:
- **Rule 2ab**: `<zip.h>`, `<expat.h>`, and `<zlib.h>` are strictly confined to `src/server/copy/copy_xlsx.cpp`; `<simdjson.h>` stays strictly confined to `src/common/types/jsonb_codec.cpp`; every `#include "..."` uses canonical `src/`-relative paths.
- **Header Fan-In Ceiling (`txn/lock_manager.hpp` & `txn/ssi_manager.hpp` ≤ 20.0%)**: `server/session_internal.hpp` and `txn/txn.hpp` MUST be included **only** in `src/server/copy/copy_executor.cpp` (never in any `src/server/copy/*.hpp` or codec `.cpp` TU), keeping fan-in at `52/269 (19.3% ≤ 20.0%)`.
- `src/server/copy/` NEVER includes `<asio/...>` or `server/wire/*`; wire framing stays strictly inside `src/server/wire/`.
- `tests/unit/copy_codecs_test.cpp` links into `rocksql_engine_unit_tests` (Rule 2w unit-binary isolation).

---

## 3. SQL Syntax, Options & Format Semantics

### Supported SQL Forms (parsed via `libpg_query` `PgQuery__CopyStmt`)
```sql
COPY table_name [ ( column_name [, ...] ) ]
  FROM { 'filename' | STDIN }
  [ [ WITH ] ( option [, ...] ) ]
  [ WHERE condition ];

COPY { table_name [ ( column_name [, ...] ) ] | ( query ) }
  TO { 'filename' | STDOUT }
  [ [ WITH ] ( option [, ...] ) ];
```
Legacy PostgreSQL pre-9.0 option forms parsed by `libpg_query` (`DELIMITER ','`, `NULL '\N'`, `CSV HEADER`, etc.) arrive as the exact same `DefElem` list in `PgQuery__CopyStmt::options` and work automatically.

**`libpg_query` 18.0.0 `DefElem->arg` & Proto3 Mapping Rules (`src/parser/parse_stmt.cpp`)**:
- `WITH (HEADER true/false)` parses via PG's `opt_boolean_or_string` into `NODE_STRING` (`"true"`/`"false"`), legacy `CSV HEADER` produces `NODE_BOOLEAN`, and bare `WITH (HEADER)` produces `arg == nullptr` (`ValueKind::NONE` → `true`). Boolean option parsing (`ParseCopyBoolOption`) therefore accepts `NONE` (→ `true`), `BOOL`, `INT` (`0`/`1`), and case-insensitive `STRING` (`true`/`false`/`on`/`off`/`1`/`0`), matching PG `defGetBoolean()`.
- `SHEET 1` produces `NODE_INTEGER`; `SHEET 'Orders'` produces `NODE_STRING`.
- `FORCE_QUOTE *` produces `NODE_A_STAR`; `FORCE_QUOTE (a, b)` produces `NODE_LIST` of `NODE_STRING`.
- `PgQuery__CopyStmt::filename` is a proto3 string without `has_filename`: empty string maps to `std::nullopt` (`STDIN`/`STDOUT`). Programmatic callers passing `std::optional<std::string>("")` to `ResolveAndValidateCopyPath` are rejected with `22023`.
- Also add `StmtKind::COPY` handling to `src/parser/ast_format.cpp`, `src/binder/binder.cpp` (`BindStatement` direct-exec arm), `src/server/session_extended.cpp` (`Session::Parse` direct-exec arm), and `src/server/session.cpp` (`CheckReadOnlyReject`: reject `COPY FROM`, recurse `CheckReadOnlyReject(*copy.query, mode)` for `COPY (query) TO` with `25006`).

### `ast::CopyStmt` (`src/parser/ast.hpp`)
```cpp
struct CopyOption {
  std::string name;  // lowercased option key
  enum class ValueKind : uint8_t {
    NONE,
    BOOL,
    INT,
    STRING,
    STAR,
    IDENT_LIST,
  };
  ValueKind kind = ValueKind::NONE;
  bool bool_val = false;
  int64_t int_val = 0;
  std::string str_val;
  std::vector<std::string> ident_list;
};

struct CopyStmt final : Statement {
  bool is_from = true;
  bool is_program = false;
  std::string table_schema;
  std::string table_name;
  std::vector<std::string> column_names;
  std::unique_ptr<Statement> query;       // non-null for `COPY (query) TO`
  std::optional<std::string> filename;    // nullopt => STDIN / STDOUT
  std::vector<CopyOption> options;
  std::unique_ptr<Expr> where_clause;     // optional for `COPY FROM ... WHERE`
};
```

### Option Matrix & Defaults

| Option | Values | Default | Applicability & Validation |
|---|---|---|---|
| `FORMAT` | `text`, `csv`, `jsonl` (`ndjson`), `xlsx` (`excel`) | Inferred from file extension if `filename` set; else `text` | Explicit `FORMAT` overrides suffix inference. Unknown format → `22023`. |
| `HEADER` | `true`, `false`, `'match'` | `false` for `TEXT`/`CSV`; `true` for `XLSX` (import & export); ignored/error for `JSONL` | `'match'` allowed on `FROM` (`CSV`/`XLSX`): validates header column names match target columns (case-insensitive for unquoted names, exact count & order; mismatch → `22P04`). |
| `DELIMITER` | Single 1-byte ASCII char (not `\r`, `\n`, `"`) | `'\t'` (`TEXT`), `','` (`CSV`) | `TEXT`/`CSV` only (`0A000` on `JSONL`/`XLSX`). |
| `NULL` | Any string without `\r`/`\n` | `"\N"` (`TEXT`), `""` (`CSV`) | `TEXT`/`CSV` only. |
| `QUOTE` | Single 1-byte char (not `\r`, `\n`, equal to `DELIMITER`) | `'"'` | `CSV` only. |
| `ESCAPE` | Single 1-byte char | Same as `QUOTE` | `CSV` only. |
| `FORCE_QUOTE` | `*` or `(col1, ...)` | None | `CSV` `TO` only. |
| `FORCE_NOT_NULL` | `*` or `(col1, ...)` | None | `CSV` `FROM` only. |
| `FORCE_NULL` | `*` or `(col1, ...)` | None | `CSV` `FROM` only. |
| `SHEET` | Sheet name string OR 1-based positive integer | Import: sheet `1`; Export: `"Sheet1"` | `XLSX` only. Export name validated (`1..31` chars, no `[]:*?/\\`). |
| `ON_ERROR` | `'stop'`, `'ignore'` | `'stop'` | `FROM` only. `'ignore'` skips rows failing format/column-count/type parsing and increments `total_rows_skipped`; constraint violations (`PK`/`UNIQUE`/`FK`/`CHECK`/`NOT NULL`) still abort per PG 17. |
| `ENCODING` | `'UTF8'` / `'UTF-8'` | `'UTF8'` | Non-UTF-8 rejected with `0A000`. |

### Format-Specific Semantics

#### 1. `TEXT` Format
- Field separator: `DELIMITER` (default `\t`). Line terminator: `\n` or `\r\n` on input; `\n` on output.
- Input recognizes `\.` on a line by itself as end-of-data (PostgreSQL `psql` / `pg_dump` parity).
- Backslash escapes decoded on input (`\b`, `\f`, `\n`, `\r`, `\t`, `\v`, `\\`, `\ooo`, `\xhh`, `\<delim>`) and encoded on output.
- Unescaped match against `NULL` string (default `\N`) yields SQL `NULL`; escaped `\\N` yields literal `"\N"`.
- Every non-NULL field parses via `Value::ParseFromText(col.type, field, tz)` and formats via `Value::ToString(tz)` (all 16 RockSQL types supported uniformly).

#### 2. `CSV` Format
- RFC 4180 stateful streaming scanner supporting multiline quoted fields, doubled quotes (`""`) or custom `ESCAPE`, `\r\n` / `\n` line endings, and leading UTF-8 BOM (`\xEF\xBB\xBF`) auto-stripping.
- Unquoted field matching `NULL` string (default `""`) → SQL `NULL` (unless column is in `FORCE_NOT_NULL`).
- Quoted field matching `NULL` string → literal string (unless column is in `FORCE_NULL`, which forces it to SQL `NULL`).
- Export quotes any field containing `DELIMITER`, `QUOTE`, `\r`, `\n`, matching `NULL` (so non-null `""` exports as `""`), or listed in `FORCE_QUOTE`.

#### 3. `JSONL` / `NDJSON` Format
- Leading UTF-8 BOM stripped; blank/whitespace-only lines skipped.
- **Import**: Each line is parsed via `jsonb::ParseTextToBinary` + `jsonb::DecodeBinaryToNode` (reusing `simdjson` inside `jsonb_codec.cpp`). Top-level value MUST be a JSON object (`22P02` otherwise).
  - Each target column looks up its column name in the JSON object. Missing key → column `DEFAULT` expression (if defined) or `NULL`. Extra unknown JSON keys are ignored.
  - Typed conversion from `JsonbNode` to target `LogicalType`:
    - `NULL_VAL` → SQL `NULL`.
    - `BOOL` → `BOOLEAN` (or string `"true"`/`"false"` for `TEXT`, or JSONB `true`/`false`).
    - `NUMBER` → parses `num_val.raw` directly via `Value::ParseFromText` (exact decimal precision for `NUMERIC`, exact `INT4`/`INT8`/`FLOAT8` range checks!).
    - `STRING` → `Value::ParseFromText(col.type, str_val, tz)` (for `JSONB`, encodes JSON string; for `TEXT`, verbatim).
    - `ARRAY` / `OBJECT` → if target is `JSONB`, encodes directly via `jsonb::EncodeNodeToBinary`; if target is `VECTOR` / `ARRAY` / `STRUCT`, converts recursively from JSON elements/fields into typed RockSQL `Value` (or formats to text for `TEXT`).
- **Export**: Emits one compact RFC 8259 JSON object per line in exact projection column order (not PG JSONB key-length order!) using a helper `jsonb::AppendCompactJsonValue(const Value&, const TimeZoneSpec*, std::string* out)` in `jsonb_codec.cpp`, ensuring `INT4`/`INT8`/`FLOAT8`/`NUMERIC` emit JSON numbers, `BOOLEAN` emits `true`/`false`, `NULL` emits `null`, `JSONB` embeds raw JSON, `ARRAY`/`VECTOR` emits JSON arrays, `STRUCT` emits JSON objects, and temporal/UUID/BYTEA/TEXT emit properly escaped JSON strings.

#### 4. `XLSX` (Excel OOXML) Format
- **Wire framing**: `CopyInResponse ('G')` / `CopyOutResponse ('H')` advertise `overall_format = 1` (binary) so `psql \copy` and `psycopg3` stream raw ZIP bytes untouched without UTF-8 recoding or line splitting.
- **Bounded Staging for `STDIN` / `STDOUT`**:
  - Because ZIP's Central Directory is at EOF, `COPY FROM STDIN (FORMAT xlsx)` streams incoming `CopyData` chunks into a temporary RAII file `<data_dir>/tmp/copy_in_<conn_id>_<seq>.xlsx` (capped by `DbConfig::copy_max_xlsx_bytes`, default `128 MiB`, unlinked unconditionally on finish/abort/destructor) and opens it via `libzip` `zip_open()`.
  - `COPY FROM '<file>' (FORMAT xlsx)` opens `<file>` directly via `zip_open()` with zero copy!
  - `COPY TO '<file>' (FORMAT xlsx)` writes into a sibling temp file `<target>.rocksql_copy_tmp.<conn_id>` and atomically `rename()`s on success (unlinks on error).
  - `COPY TO STDOUT (FORMAT xlsx)` writes into `<data_dir>/tmp/copy_out_<conn_id>_<seq>.xlsx`, seals the ZIP archive, then streams it back in `64 KiB` `CopyData ('d')` chunks and unlinks the temp file on completion/abort.
- **Import Parsing (`libzip` + `expat` SAX)**:
  1. Parse `xl/workbook.xml` (`date1904` attribute + `<sheet name="..." sheetId="..." r:id="..."/>`) and `xl/_rels/workbook.xml.rels` (`Id` → `Target` path, normalized safely rejecting `..` zip-slip paths). Resolve `SHEET` option by exact name (or 1-based index; missing sheet → `22023`).
  2. Parse `xl/styles.xml` (`<numFmts>` + `<cellXfs><xf numFmtId="..."/>`) to build a `std::vector<bool> xf_is_date_time` table (built-in IDs `14..22`, `45..47` plus custom format strings containing unquoted `y`/`m`/`d`/`h`/`s`).
  3. If `xl/sharedStrings.xml` exists, parse `<si>` entries via `expat` (concatenating `<t>` child text across `<r>` rich-text runs, preserving `xml:space="preserve"`), capped by `copy_max_xlsx_bytes` to prevent zip-bomb OOM (`53200`).
  4. Stream target `xl/worksheets/sheetN.xml` via `expat` in `64 KiB` `zip_fread()` chunks:
     - Tracks `<row>` and `<c r="AB12" t="..." s="...">`. Parses Excel column letters (`A`→0, `B`→1, ..., `AA`→26) to place sparse cells accurately into row slots and fill omitted intermediate cells with `NULL`.
     - Decodes cell types:
       - `t="s"`: shared string index lookup.
       - `t="inlineStr"`: concatenated `<is><t>` / `<is><r><t>`.
       - `t="str"`: string formula result `<v>`.
       - `t="b"`: `"1"` → `true`, `"0"` → `false`.
       - `t="e"`: Excel error cell (`#REF!`, `#DIV/0!`, `#N/A`, etc.) → conversion error (skipped under `ON_ERROR 'ignore'`).
       - `t="n"` or omitted: numeric `<v>`. If target column is `DATE`/`TIMESTAMP`/`TIMESTAMPTZ` (or `xf_is_date_time[s]` is true when target is temporal/text), converts Excel serial number (adjusting for the 1900 Lotus leap-year bug `serial > 59` or `1904-01-01` epoch) into exact microsecond `DATE`/`TIMESTAMP`/`TIMESTAMPTZ`! Otherwise parses directly into `INT4`/`INT8`/`FLOAT8`/`NUMERIC`/`TEXT` (rounding/checking integer exactness for `INT4`/`INT8`, avoiding `"42.0"` glitches when Excel stores integers as floats).
     - `HEADER true` (default): skips row 1; `HEADER 'match'`: validates row 1 headers against target columns.
     - Trailing completely empty rows in worksheet XML are skipped cleanly.
- **Export Writing (`libzip` + streaming XML writer)**:
  - Generates minimal valid ECMA-376 OOXML workbook: `[Content_Types].xml`, `_rels/.rels`, `xl/workbook.xml`, `xl/_rels/workbook.xml.rels`, `xl/styles.xml` (4 styles: `0` General, `1` Bold Header, `2` `yyyy-mm-dd`, `3` `yyyy-mm-dd hh:mm:ss`), and `xl/worksheets/sheet1.xml`.
  - Streams worksheet XML directly using `inlineStr` (`<c r="A2" t="inlineStr"><is><t>...</t></is></c>`) with XML 1.0 escaping (`&`, `<`, `>`, invalid control chars stripped/escaped) so RAM stays `O(1)` regardless of row count.
  - Typed cell mapping:
    - `NULL` → omitted cell.
    - `INT4` / `INT8` / `FLOAT8` (finite) / `NUMERIC` → `<c r="..." t="n"><v>...</v></c>` (NaN/Inf emitted as `inlineStr`).
    - `BOOLEAN` → `<c r="..." t="b"><v>1|0</v></c>`.
    - `DATE` → Excel serial day number with style `s="2"`.
    - `TIMESTAMP` / `TIMESTAMPTZ` → Excel serial day + fractional time (in session `TimeZone` for `TIMESTAMPTZ`) with style `s="3"`.
    - All other types (`TEXT`, `UUID`, `BYTEA`, `JSONB`, `VECTOR`, `ARRAY`, `STRUCT`, `INTERVAL`) → `inlineStr` formatted via `Value::ToString(tz)`.

---

## 4. Security Policy & Path Sandbox (`--copy-dir`)

1. **`DbConfig` additions (`src/common/base/config.hpp`)**:
   - `std::string copy_allowed_dir;` (default `""` → server-side file `COPY` **disabled**).
   - `uint64_t copy_max_xlsx_bytes = 128u * 1024u * 1024u;` (128 MiB cap on staged `.xlsx` / `sharedStrings.xml` / zip-bomb uncompressed read guard).
2. **CLI & Env (`src/server/cli_config.cpp`)**:
   - `--copy-dir <path>` / `ROCKSQL_COPY_DIR`
   - `--copy-max-xlsx-bytes <size>` / `ROCKSQL_COPY_MAX_XLSX_BYTES`
3. **Path Validation (`ResolveAndValidateCopyPath`)**:
   - Rejects `is_program == true` → `0A000 FEATURE_NOT_SUPPORTED`.
   - If `copy_allowed_dir.empty()` → `42501 INSUFFICIENT_PRIVILEGE` (`"server-side COPY to/from file is disabled; use COPY ... FROM STDIN / TO STDOUT (e.g. psql \\copy) or configure --copy-dir"`).
   - Rejects empty filename or embedded NUL byte → `22023`.
   - Canonicalizes `copy_allowed_dir` (`fs::canonical`; must exist and be a directory).
   - Resolves relative `filename` against `canon_root`; absolute `filename` used as-is.
   - For `FROM`: canonicalizes full target (`fs::canonical`), verifies regular file (`fs::is_regular_file`), and checks strict path-component prefix containment inside `canon_root`.
   - For `TO`: canonicalizes parent directory (`fs::canonical(target.parent_path())`), verifies parent is strictly inside `canon_root`, checks final component is not `"."`/`".."`, and if target already exists verifies it is NOT a directory and NOT a symlink pointing outside `canon_root` (via `fs::symlink_status` + `fs::canonical`).

---

## 5. Transactional Execution & Wire Protocol Integration

### MDL, Binder Reuse & Transaction Lifecycle
- **`src/server/mdl_extractor.cpp` & `src/server/metadata_lock_planner.cpp`**:
  - `COPY tbl FROM ...`: extracts `RowLockMode::ROW_EXCLUSIVE` on `tbl` (matching `INSERT`, conflicting cleanly with `CREATE INDEX` and DDL) + walks `where_clause` for sequence refs. In `MetadataLockPlanner`, include `COPY FROM` in the DML FK-closure block (acquiring `ACCESS_SHARE` on FK parent tables + `SHARE` on their schemas) and acquire post-bind `DEFAULT`/`IDENTITY` sequence `SHARE` MDLs after resolving `tbl` (via an overload on `TableCatalogEntry`).
  - `COPY tbl TO ...`: extracts `RowLockMode::ACCESS_SHARE` on `tbl` and includes `COPY TO` in `MetadataLockPlanner::AcquireClosureMdl` (locking `search_path`-resolved tables/views atomically).
  - `COPY (query) TO ...`: recursively calls `WalkStatement(*s.query)` and includes it in `AcquireClosureMdl`.
- **Binder & Expression Reuse (`src/binder/`, `src/optimizer/physical/physical_expr_lowering.hpp`)**:
  - Expose `Binder::BindTableColumnDefault(const ColumnDef&, const CatalogView&)` delegating to `BindColumnDefaultExprInternal` so both `DEFAULT expr` AND `GENERATED ALWAYS / BY DEFAULT AS IDENTITY` columns compile cleanly without leaking `binder_internal.hpp`.
  - Expose `Binder::BindCopyWhereExpr(const TableCatalogEntry&, const ast::Expr&, const CatalogView&)` sharing `BindTableCheckExpr`'s column-binding/validation logic with `"COPY WHERE"` error diagnostics.
  - Compile column defaults, table `CHECK` constraints (`BindTableCheckExpr`), and `COPY ... WHERE` via `LowerSimpleBoundExprToPhysical(*bound)` (`optimizer/physical/physical_expr_lowering.hpp`).
  - `COPY FROM` instantiates `PhysicalInsert(table, txn, catalog, /*returning=*/nullptr, /*on_conflict=*/std::nullopt, &exec_ctx, check_constraints, /*fk_cascade_exprs=*/nullptr)` (`FkEnforcer` is constructed automatically for outgoing FKs) and feeds full-width `user_col_count` `1,024`-row `DataChunk` batches **after** applying column defaults and evaluating `COPY ... WHERE`.
- **`COPY TO` Edge-Case Guards**:
  - Validate before execution that `COPY (query) TO` is either `SELECT`, or `INSERT`/`UPDATE`/`DELETE` with `!returning.empty()`; reject non-`RETURNING` DML upfront with `0A000` (`COPY query must have a RETURNING clause`).
  - Reject `COPY view_name TO` with `0A000` (`cannot copy from view "..."; use COPY (SELECT ...) TO`).
  - Handle `OpenStreamingQuery`'s `PointPlan` fast path (`state->is_point_result == true` with `state->point_row` and `state->executor == nullptr`) inside `CopyOutSession` before calling `PullStreamingBatch()`.
  - Reject `COPY ... FROM STDIN` / `TO STDOUT` when invoked via embedded `Session::Execute()` cleanly with `0A000` (while supporting file-based `COPY` in both embedded `Session::Execute()` and wire paths).
- **Transaction Scope & Teardown**:
  - `COPY` executes inside `TxnStatementScope`:
    - In `IDLE` (autocommit): starts implicit txn, commits on `FinishCopyIn` / `FinishCopyOut` (and publishes any staged `NOTIFY`s if `COPY (SELECT pg_notify(...)) TO`), aborts on error or `CopyFail`.
    - In `IN_TXN`: participates in the active explicit transaction (supports `ROLLBACK`, `SAVEPOINT` + `ROLLBACK TO SAVEPOINT`, `SERIALIZABLE` SSI, `READ ONLY` rejection on `COPY FROM`). Any failure transitions `txn_state_` to `FAILED_TXN` (`25P02`) cleanly.
  - `Session::~Session()`, `Session::AbortForTermination()`, and `Session::OnIdleInTransactionTimeout()` unconditionally abort/reset any active `CopyInSession` / `CopyOutSession`, whose RAII destructors unlink staged `.xlsx` temp files and decrement `active_copy_sessions`.

### PostgreSQL v3 Wire State Machine (`src/server/wire/`)
1. **New `FrontendMessage` variants (`pg_wire.hpp` / `pg_wire.cpp`)**:
   - `'d'` → `CopyDataMsg { std::string data; }`
   - `'c'` → `CopyDoneMsg {}`
   - `'f'` → `CopyFailMsg { std::string error_message; }`
   - **CRITICAL**: Decode `'d'`, `'c'`, and `'f'` in **BOTH** `DecodeFrontendFrame()` AND `ReadOversizedMessageBody()` (`> 8 KiB`), because `psycopg3` defaults to `32 KiB`–`128 KiB` `CopyData` frames!
   - If `'d'`/`'c'`/`'f'` arrives outside an active COPY IN state, return `08P01 PROTOCOL_VIOLATION` cleanly.
2. **New Backend Frame Appenders (`pg_wire_async.hpp` / `pg_wire.cpp`)**:
   - `AppendCopyInResponse(stream, uint8_t overall_format, uint16_t num_cols)` (`'G'`: writes `overall_format`, `num_cols`, and `num_cols` per-column `int16` format codes ALL set to `static_cast<int16_t>(overall_format)` — `0` for `TEXT`/`CSV`/`JSONL`, `1` for `XLSX`, verified compatible with `psql` 18.7 `\copy` and `psycopg3` `BinaryFormatter`).
   - `AppendCopyOutResponse(stream, uint8_t overall_format, uint16_t num_cols)` (`'H'`, same per-column format codes).
   - `AppendCopyData(stream, std::string_view data)` (`'d'`)
   - `AppendCopyDone(stream)` (`'c'`)
3. **`PgConnection::ReadNextMessage()` & Interactive `COPY IN` Loop**:
   - Add `ReadNextMessage()` on `PgConnection` that drains `lookahead_` first before calling `wire_async::ReadMessage(*stream_)` (critical for pipelined Extended Query `Parse+Bind+Execute+Flush` and pipelined `CopyData+CopyDone`).
   - `RunCopyInLoop(bool is_extended, const std::atomic<bool>& stop_requested)`:
     - Appends `CopyInResponse ('G')` and **flushes immediately** (`stream_->Flush()`, ensuring any preceding buffered frames like `CommandComplete("BEGIN")` in a multi-statement Simple Query arrive before `'G'`).
     - Loops checking `stop_requested` / `IsTerminated()` and calling `ReadNextMessage()`:
       - `FlushMsg ('H')`: flushes outbound buffer and continues (standard PG Extended Query `Parse+Bind+Execute+Flush` behavior).
       - `SyncMsg ('S')`: ignored while inside COPY IN per PG `copyfromparse.c`.
       - `CopyDataMsg ('d')`: if no prior deferred error, offloads `session_->FeedCopyInChunk(msg.data)` onto `scheduler_` (`bypass_queue_cap = true`). If `FeedCopyInChunk` fails, records `copy_error` and **continues draining** remaining `CopyData` frames until `CopyDone` / `CopyFail` so TCP framing stays 100% synchronized.
       - `CopyDoneMsg ('c')`: if `copy_error` is set, offloads `session_->AbortCopyIn(...)` and returns the error; else offloads `session_->FinishCopyIn()`, appends `CommandComplete("COPY N")`, and returns `OK`.
       - `CopyFailMsg ('f')`: offloads `session_->AbortCopyIn(msg.error_message)` and returns `Status::Error(SqlState::QUERY_CANCELED, "COPY from stdin failed: ...")`.
       - `EofMsg` / `TerminateMsg` / `stop_requested` / `IsTerminated()` / I/O error: offloads `session_->AbortCopyIn("disconnect")` at `L0_TXN_CONTROL` and disconnects cleanly.
     - **`ReadyForQuery` ownership**: `RunCopyInLoop` NEVER emits `'Z'` directly!
       - In Simple Query (`DrainSimpleStatement`): on success returns `SimpleStmtOutcome::OK` so multi-statement scripts (`"BEGIN; COPY t FROM STDIN; SELECT 1;"`) continue and emit a single trailing `'Z'`; on error aborts `simple_stream_`, calls `EmitSimpleErrorAndReady(err)`, and returns `SimpleStmtOutcome::HANDLED_ERROR`.
       - In Extended Query (`Handle(ExecuteMsg)`): on success emits only `CommandComplete("COPY N")`; on error calls `EmitExtendedError(err)` (`in_extended_error_ = true`, no `'Z'`), letting the client's `SyncMsg` emit `'Z'`.
   - `waiting_for_notify` is strictly `false` during COPY IN/OUT; pending `'A'` notifications remain buffered until returning to `IDLE` `ReadyForQuery ('I')`.
4. **`PgConnection` Streaming `COPY OUT` Loop (`RunCopyOutLoop`)**:
   - Appends `CopyOutResponse ('H')`.
   - Loops checking `stop_requested` / `IsTerminated()` and offloading `session_->PullCopyOutChunk(&chunk_bytes, &finished)` onto `scheduler_` (`bypass_queue_cap = true`):
     - Splits `!chunk_bytes.empty()` into `<= 64 KiB` `CopyData ('d')` frames and flushes via `FlushIfAboveThreshold()` (real TCP backpressure).
     - On `finished == true`: appends `CopyDone ('c')` + `CommandComplete("COPY N")` and returns `OK` (same `ReadyForQuery` ownership rule as `RunCopyInLoop`: caller handles `'Z'`!).
     - On mid-stream error: offloads `session_->AbortCopyOut()`, emits NO `CopyDone` (per PG v3 spec), and lets caller emit `EmitSimpleErrorAndReady(err)` or `EmitExtendedError(err)`.
5. **Extended Query (`Parse`/`Bind`/`Describe`/`Execute`)**:
   - `Session::Parse` recognizes `StmtKind::COPY` as a direct-execution utility statement (`DescribeStatement`/`DescribePortal` returns `returns_rows = false` → `NoData`).
   - `PgConnection::Handle(BindMsg)` checks `session_->IsPreparedStatementCopy(msg.stmt_name)` and skips `ExecuteFusedBindExecuteSync` for `COPY` portals so `Handle(ExecuteMsg)` runs `RunCopyInLoop()` / `RunCopyOutLoop()` cleanly.

---

## 6. Live Observability (`pg_catalog.rocksql_copy_stats`)

- `CopyStatsSnapshot` in `src/common/engine_telemetry.hpp` + `EngineTelemetryProvider::GetCopyStats()`.
- Atomic counters on `Database` updated by `CopyExecutor`:
  - `active_copy_sessions` (INT8)
  - `total_copy_in` (INT8)
  - `total_copy_out` (INT8)
  - `total_rows_imported` (INT8)
  - `total_rows_exported` (INT8)
  - `total_rows_skipped` (INT8)
  - `total_bytes_in` (INT8)
  - `total_bytes_out` (INT8)
- Exposed as virtual table `pg_catalog.rocksql_copy_stats` in `src/catalog/pg_catalog/live_tables.cpp` (registered as a lock-free admin table ref in `IsLockFreeTableRef` in `src/server/session.cpp`; update `tests/unit/virtual_catalog_test.cpp` count `36u → 37u`), plus structured `RSQL_LOG(AUDIT, INFO, "copy_complete", ...)` logs.

---

## 7. Verification & Demo Plan

1. **Unit Tests (`tests/unit/copy_codecs_test.cpp`)**:
   - `TEXT` escapes, `\N`, `\.`, chunk-boundary splitting (1-byte chunks!).
   - `CSV` RFC 4180 multiline quotes, custom delimiter/quote/escape, `HEADER` / `HEADER MATCH`, `FORCE_QUOTE` / `FORCE_NOT_NULL` / `FORCE_NULL`, UTF-8 BOM.
   - `JSONL` all 16 types round-trip, missing keys → `DEFAULT`/`NULL`, lossless `NUMERIC`, malformed JSON error & `ON_ERROR 'ignore'`.
   - `XLSX` round-trip (`libzip` + `expat`), multi-sheet `SHEET` selection by name/index, Excel serial date/timestamp (1900 & 1904), `sharedStrings` + rich text + `inlineStr` + sparse cells, zip-slip rejection, zip-bomb cap enforcement.
   - Path sandbox security tests (`../` traversal, symlink escape, disabled-by-default `42501`, `COPY ... PROGRAM` `0A000`).
2. **Integration Tests (`tests/integration/copy_integration_test.cpp`)**:
   - Transactional `COPY FROM` commit/rollback/nested `SAVEPOINT`, `READ ONLY` rejection, `PK`/`UNIQUE`/`CHECK`/`FK`/`NOT NULL` enforcement, secondary index + HNSW + BM25 + Columnar visibility immediately after `COPY FROM`.
   - `COPY FROM ... WHERE`, `ON_ERROR 'ignore'`, auto-format extension inference, `COPY (SELECT ... JOIN ... ORDER BY ...) TO` across all 4 formats, atomic temp-file cleanup on mid-export error, and `pg_catalog.rocksql_copy_stats`.
3. **Wire & E2E Tests (`tests/unit/asio_server_test.cpp` & `tests/e2e/test_pg_ecosystem.py`)**:
   - Socketpair tests: `COPY IN` streaming, `CopyFail` (`'f'`) rollback, mid-stream parse error draining without TCP desync, `COPY OUT` backpressure & mid-stream error, binary `XLSX` over `STDIN`/`STDOUT`.
   - Live `psql \copy` (`TEXT`, `CSV`, `JSONL`, `XLSX`) + `psycopg3` `cur.copy()` + real `openpyxl` / Python `zipfile` interop verifying exported `.xlsx` files open cleanly in standard Excel tools AND `.xlsx` files generated externally import seamlessly into RockSQL!
4. **Hands-On Example (`examples/12_copy_csv_jsonl_excel.py` + `examples/README.md`)**:
   - Self-contained interactive showcase demonstrating `COPY` over wire `STDIN`/`STDOUT` with CSV, JSONL, and real Excel `.xlsx` workbooks (`SHEET`, dates, `ON_ERROR 'ignore'`, and `pg_catalog.rocksql_copy_stats`).
