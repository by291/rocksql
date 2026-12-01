# Phase 2.4b Design Spec: First-Class PostgreSQL Types (`TIMESTAMPTZ`, `INTERVAL`, `UUID`, `BYTEA`, `JSONB`) & High-Frequency Built-In Functions

- **Date:** 2026-12-01
- **Roadmap Ref:** `docs/superpowers/specs/2026-11-29-sql-module-roadmap-and-refactoring.md` — Phase 2 Item 4 (`流式结果与类型函数补齐`, Part B)
- **Dependency Constraint:** **ZERO new third-party dependencies** (`vcpkg.json` unchanged). Reuses already-linked `nlohmann-json` for RFC 8259 JSON tokenization/parsing and implements a custom thread-safe offset + RFC 8536 system `tzfile` IANA timezone engine.

---

## 1. Goals & Scope

Extend RockSQL's type system, storage/index codecs, parser, binder, optimizer, vectorized execution engine, `pg_catalog`, and wire protocol with:

1. **Five first-class PostgreSQL scalar types** (full table storage, primary/secondary/unique B-tree indexing, `ORDER BY`, `GROUP BY`, `DISTINCT`, `HashJoin`, `IndexScan`, `ALTER TABLE`, `pg_type`, wire text I/O, and typed casts):
   - `TIMESTAMPTZ` (`TIMESTAMP WITH TIME ZONE`, PG OID `1184`) + session `TimeZone` GUC + `AT TIME ZONE`
   - `INTERVAL` (PG OID `1186`) + temporal arithmetic (`DATE`/`TIMESTAMP`/`TIMESTAMPTZ`/`INTERVAL`)
   - `UUID` (PG OID `2950`) + `gen_random_uuid()`
   - `BYTEA` (PG OID `17`) + `\x` hex & escape I/O + `||` + binary functions
   - `JSONB` (PG OID `3802`) + PG canonicalization + operators (`->`, `->>`, `#>`, `#>>`, `@>`, `<@`, `?`, `?|`, `?&`, `||`, `-`, `#-`) + JSONB functions
2. **High-frequency PostgreSQL scalar functions**:
   - **Date/Time:** `now`, `transaction_timestamp`, `statement_timestamp`, `current_timestamp`, `current_date`, `localtimestamp`, `clock_timestamp`, `timezone` (`AT TIME ZONE`), `extract`, `date_part`, `date_trunc`, `age`, `make_date`, `make_timestamp`, `make_timestamptz`, `make_interval`, `to_char`
   - **String & Bytea:** `substr`, `substring`, `trim`/`btrim`, `ltrim`, `rtrim`, `replace`, `split_part`, `left`, `right`, `lpad`, `rpad`, `repeat`, `reverse`, `strpos`, `position`, `concat`, `concat_ws`, `octet_length`, `initcap`, `regexp_replace`, `get_byte`, `set_byte`, `encode`, `decode`
   - **Math:** `round`, `ceil`/`ceiling`, `floor`, `trunc`, `power`/`pow`, `sqrt`, `mod`, `sign`, `ln`, `log`, `log10`, `exp`, `greatest`, `least`, `random`

---

## 2. Core Type System & Physical Storage Architecture

### 2.1 `TypeId`, POD Structs & `LogicalType` (`src/common/type.hpp`)

Add two 16-byte POD structs in `rocksql`:

```cpp
// PostgreSQL 16-byte INTERVAL representation: calendar months, calendar days,
// and exact microsecond time-of-day offset (can independently be positive/negative).
struct PgInterval {
  int32_t months = 0;
  int32_t days = 0;
  int64_t usecs = 0;

  constexpr bool operator==(const PgInterval&) const noexcept = default;
};

// PostgreSQL 16-byte RFC 4122 UUID in canonical network (big-endian) byte order.
struct PgUuid {
  std::array<uint8_t, 16> bytes{};

  constexpr bool operator==(const PgUuid&) const noexcept = default;
};
```

Extend `enum class TypeId : uint8_t`:

| `TypeId` | PG OID (`PgOid()`) | `typlen` | `typcategory` | `Value::Variant` Arm | `VectorBuffer` Storage |
| --- | --- | --- | --- | --- | --- |
| `TIMESTAMPTZ` | `1184` | `8` | `D` (`preferred=true`) | `int64_t` (UTC usecs since `2000-01-01 00:00:00Z`) | `std::vector<int64_t>` |
| `INTERVAL` | `1186` | `16` | `T` (`preferred=true`) | `PgInterval` | `std::vector<PgInterval>` |
| `UUID` | `2950` | `16` | `U` | `PgUuid` | `std::vector<PgUuid>` |
| `BYTEA` | `17` | `-1` | `U` | `std::string` (raw binary bytes) | `std::vector<std::string_view>` + `StringHeap` |
| `JSONB` | `3802` | `-1` | `U` | `std::string` (canonical PG-sorted UTF-8 JSONB text) | `std::vector<std::string_view>` + `StringHeap` |

Note on `LogicalType::FromPgOid(uint32_t)`:
- `17` -> `BYTEA`
- `1184` -> `TIMESTAMPTZ`
- `1186` -> `INTERVAL`
- `2950` -> `UUID`
- `3802` (and `114` `json` parameter hint) -> `JSONB`

Note on `CommonSuperType(LogicalType a, LogicalType b)`:
- Temporal widening lattice:
  - `DATE + TIMESTAMP -> TIMESTAMP`
  - `DATE + TIMESTAMPTZ -> TIMESTAMPTZ`
  - `TIMESTAMP + TIMESTAMPTZ -> TIMESTAMPTZ`
- `INTERVAL`, `UUID`, `BYTEA`, `JSONB` only unify with themselves or `SQL_NULL` (implicit text literal coercion happens in Binder when binding string literals / params against a known target type, matching PostgreSQL's `unknown` literal resolution).

### 2.2 `RowCodec` (`src/storage/row_codec.cpp`)

- `TIMESTAMPTZ`: 8-byte little-endian `int64_t` (identical to `TIMESTAMP`).
- `INTERVAL`: 16-byte fixed layout `[months: int32 LE][days: int32 LE][usecs: int64 LE]`.
- `UUID`: 16 raw bytes (`PgUuid::bytes`).
- `BYTEA`: raw binary payload bytes (`col_offsets` gives exact byte length; zero escaping overhead, preserves embedded `\0`).
- `JSONB`: raw canonical UTF-8 JSONB string bytes (`col_offsets` gives exact byte length).

### 2.3 MemComparable `KeyCodec` (`src/storage/key_codec.cpp`) & Total Ordering (`src/execution/tuple_utils.cpp`)

**Invariant:** For EVERY type, `memcmp(EncodeValueAsc(a), EncodeValueAsc(b))` MUST agree identically with `CompareNonNullPgValues(a, b)` and SQL `=` / `<` / `<=` / `>` / `>=` so `PRIMARY KEY`, `UNIQUE`, `IndexScan`, `ORDER BY`, `GROUP BY`, `DISTINCT`, and `HashJoin` are 100% consistent.

1. **`TIMESTAMPTZ`**:
   - Ascending payload: 8-byte sign-bit XOR'd big-endian `int64_t` (UTC instant).
   - Ordering: UTC instant `<`, independent of session `TimeZone`.
2. **`INTERVAL`**:
   - PostgreSQL `interval_cmp_internal`: compares total microseconds in exact 128-bit arithmetic:
     `total_usecs = Int128(months) * (30 * 86400 * 1'000'000) + Int128(days) * (86400 * 1'000'000) + Int128(usecs)`.
   - Thus `INTERVAL '1 day' = INTERVAL '24 hours'` and `INTERVAL '1 mon' = INTERVAL '30 days'`.
   - Ascending payload: 16-byte sign-bit XOR'd big-endian `Int128` (`total_usecs`).
   - `DecodeValueAsc`: decodes `total_usecs` into `{months = 0, days = static_cast<int32_t>(total / kUsecsPerDay), usecs = static_cast<int64_t>(total % kUsecsPerDay)}` (semantically `=` to original; table rows retain exact `{months, days, usecs}` from `RowCodec`).
   - **Critical consequence:** Because `KeyCodec` encodes `total_usecs`, `UNIQUE` indexes, `GROUP BY`, `DISTINCT`, `HashJoin`, and `IndexScan` point lookups (`WHERE iv = INTERVAL '24 hours'` matching `'1 day'`) all match PostgreSQL semantics!
3. **`UUID`**:
   - Ascending payload: 16 raw bytes (`PgUuid::bytes`), naturally unsigned big-endian MemComparable.
   - `DecodeValueAsc`: consumes 16 bytes directly into `PgUuid`.
4. **`BYTEA`**:
   - Ascending payload: identical TiDB-style 8-byte chunk encoding as `TEXT` (`[8 bytes][0xFF]` full chunks + zero-padded final chunk `[0xFF - pad_count]`), binary-safe for all `0x00..0xFF` bytes and matching unsigned byte lexicographical order (`byteacmp`).
   - `DecodeValueAsc`: decodes chunks back into `Value::MakeBytea(...)`.
5. **`JSONB`**:
   - PostgreSQL `compareJsonbContainers` total order:
     `null (0x01) < string (0x02) < number (0x03) < boolean (0x04: false < true) < array (0x05) < object (0x06)`
     - Within `string`: UTF-8 unsigned byte order (8-byte chunk encoded).
     - Within `number`: exact numeric value order (`1 == 1.0 == 1.00 == 1e0`), encoded using a canonical prefix-free MemComparable decimal encoding (sign byte `0x01` negative / `0x02` zero / `0x03` positive, sign-adjusted big-endian `int32_t` decimal exponent, and 8-byte chunk-encoded normalized mantissa digits — inverted for negative numbers so `-10 < -2 < -1.5 < 0 < 1 == 1.0 < 1.5 < 2 < 10` holds strictly!).
     - Within `array`: `[uint32_t len BE][elem_0 ... elem_{len-1}]` (compares array length first, then elements lexicographically, matching PostgreSQL `compareJsonbContainers`).
     - Within `object`: `[uint32_t pair_count BE]` followed by pairs in PG canonical key order `(key.size(), memcmp(key))`, each encoded as `[uint32_t key_len BE][raw key_bytes][encoded_value]`.
   - This encoding is **strictly prefix-free**, **order-preserving**, **bijective on canonical JSONB** (`DecodeValueAsc` reconstructs canonical `Value::MakeJsonb(...)` cleanly!), and **unifies `1` and `1.0` to identical bytes**!

### 2.4 Catalog Persistence & `pg_catalog`

- `src/catalog/catalog_codec.cpp`: serialize/deserialize `"TIMESTAMPTZ"`, `"INTERVAL"`, `"UUID"`, `"BYTEA"`, `"JSONB"` in `LogicalType` JSON metadata.
- `src/catalog/pg_catalog/static_tables.cpp`: add all 5 rows to `pg_type` (`17 bytea`, `1184 timestamptz`, `1186 interval`, `2950 uuid`, `3802 jsonb`) and update `EstimateFixedRows<16>`.
- `src/catalog/pg_catalog/pg_formatters.cpp`: add `format_type` mappings (`bytea`, `timestamp with time zone`, `interval`, `uuid`, `jsonb`).
- `src/catalog/pg_catalog/live_tables.cpp`: update `TypeId` switches (`typlen`, `typmod`, etc.).

---

## 3. Custom Thread-Safe Timezone Engine (`src/common/timezone.{hpp,cpp}`)

Zero external dependencies. Supports:

1. **Fixed UTC Offsets & Standard Abbreviations**:
   - `"UTC"`, `"GMT"`, `"Z"`, `"Etc/UTC"`, `"Etc/GMT"` -> `0`
   - ISO numeric offsets: `"+08"`, `"+08:00"`, `"-05:30"`, `"+05:45:15"`, `"-0400"`, `"UTC+8"`, `"GMT-5"` (validated within `[-15:59:59, +15:59:59]` per PG)
   - Numeric hours from `SET TIME ZONE 8` / `SET TIME ZONE -5` (PostgreSQL accepts integer/float hours in `SET TIME ZONE`!)
   - Common PG timezone abbreviations: `PST (-8h)`, `PDT (-7h)`, `MST (-7h)`, `MDT (-6h)`, `CST (-6h)`, `CDT (-5h)`, `EST (-5h)`, `EDT (-4h)`, `CET (+1h)`, `CEST (+2h)`, `JST (+9h)`, `IST (+5:30)`, `AEST (+10h)`, `AEDT (+11h)`
2. **Full IANA `TZif` Binary Parser (RFC 8536 v1/v2/v3)**:
   - Searches `$TZDIR` (if non-empty), `/var/db/timezone/zoneinfo` (macOS), `/usr/share/zoneinfo` (Linux).
   - Rejects unsafe zone names (`..`, leading `/`, NUL bytes, empty) before filesystem lookup -> `22023` (`INVALID_PARAMETER_VALUE`).
   - Parses v2/v3 64-bit transition timestamps (`int64_t` BE), `ttinfo` table (`int32_t utoff`, `uint8_t isdst`, `uint8_t desigidx`), and trailing POSIX TZ footer string (e.g., `EST5EDT,M3.2.0,M11.1.0`, `CET-1CEST,M3.5.0,M10.5.0/3`, `CST-8`) for future years beyond the last explicit transition!
   - Process-wide thread-safe cache (`std::shared_mutex` + `std::unordered_map<std::string, std::shared_ptr<const TimeZoneSpec>>`).
3. **Conversion Semantics**:
   - `UtcToLocal(int64_t pg_utc_usecs) -> {int64_t local_usecs, int32_t offset_sec, std::string_view abbr}`: O(log N) binary search in `transitions`.
   - `LocalToUtc(int64_t local_usecs) -> int64_t pg_utc_usecs`:
     - Uses candidate offsets around `local_unix_sec` to resolve exact UTC instant.
     - On DST spring-forward nonexistent wall times (e.g., `2026-03-08 02:30:00` in `America/New_York`), advances by the pre-transition offset matching PostgreSQL (`2026-03-08 03:30:00-04`).
     - On DST fall-back ambiguous wall times (e.g., `2026-11-01 01:30:00` in `America/New_York`), selects standard (post-transition) offset matching PostgreSQL.
4. **Session `TimeZone` GUC & `ScopedTimeZone`**:
   - Add `std::string timezone = "UTC";` and `std::shared_ptr<const TimeZoneSpec> timezone_spec` to `SessionGucs`.
   - Supports `SET [SESSION | LOCAL] TIME ZONE '...'`, `SET [SESSION | LOCAL] timezone = '...'`, `SET TIME ZONE DEFAULT | LOCAL`, `RESET timezone`, `SHOW timezone` (all case-insensitive for `timezone` / `time zone`).
   - Savepoint rollback (`savepoint_gucs_`) and `RESET ALL` automatically restore `timezone` & `timezone_spec`.
   - `ScopedTimeZone` RAII thread-local guard installed alongside `ScopedSearchPath` at EVERY `Session` entry point (`Execute`, `Parse`, `Bind`, `StartNextSimpleStatement`, `FetchNextSimpleWireBatch`, `ExecutePortal`, `FetchPortalWireBatch`, `MaterializePortalStream`, etc.) and `PgConnection` wire encoding so `Value::ToPgText()`, `Value::ParseFromText()`, `Value::CastTo()`, and `AppendDataChunkRows()` always honor the active session's `TimeZone` while standalone unit tests default cleanly to `"UTC"`.
   - **Plan Cache & Constant Folding Safety**:
     - Include `timezone` name in `CachedGenericPlan` & `PlanCacheState` invalidation fingerprints (alongside `search_path`).
     - Add `FunctionVolatility::STABLE` (not constant-folded in stateless RBO!) for timezone/txn-dependent functions (`now`, `current_timestamp`, `statement_timestamp`, `current_date`, `localtimestamp`, `age(1-arg)`, `extract`/`date_part`/`date_trunc`/`to_char` on `TIMESTAMPTZ`, `timezone`).
     - In `ConstantFolding`, do NOT fold `BoundCastExpr` when converting between `TIMESTAMPTZ` and (`TEXT`, `DATE`, `TIMESTAMP`) because the result depends on session `TimeZone`!
   - **Transaction & Statement Timestamps (`ExecContext`)**:
     - Add `int64_t txn_start_pg_usecs = 0;` and `int64_t stmt_start_pg_usecs = 0;` to `ExecContext` (populated by `Session`: `txn_start_pg_usecs` captured once at `BEGIN` / autocommit statement start; `stmt_start_pg_usecs` captured at each statement start; `0` sentinel falls back to current system clock in standalone unit tests).
     - `now()` / `current_timestamp` / `transaction_timestamp()` return `txn_start_pg_usecs` (constant within an explicit transaction, matching PostgreSQL!).
     - `statement_timestamp()` returns `stmt_start_pg_usecs`.
     - `clock_timestamp()` (`VOLATILE`) reads live wall clock on every call.

---

## 4. `JSONB` Architecture (`src/common/jsonb_utils.{hpp,cpp}`)

Reuses `nlohmann/json.hpp` (`nlohmann::json::sax_parse`) as a strict RFC 8259 lexer/parser into a compact in-memory `JsonbNode` tree:

- **Canonical Decimal Number (`JsonbNumber`)**:
  - Stores exact sign (`bool neg`), normalized decimal mantissa digits (no leading/trailing zeros), and `int32_t exp10` (so `0`, `0.0`, `-0.0` all normalize to canonical `0`, and `1`, `1.0`, `1.00`, `1e0` all normalize to identical `{neg=false, digits="1", exp10=0}`!).
  - Exact total ordering (`CompareJsonbNumber`) and exact MemComparable encoding (`EncodeJsonbNumberAsc`) with zero floating-point rounding drift!
  - Formatting preserves clean canonical JSON number syntax (`0`, `1`, `-42`, `3.14`, `1e20`).
- **Validation**:
  - Rejects invalid JSON syntax -> `22P02` (`INVALID_TEXT_REPRESENTATION`).
  - Rejects `\u0000` NUL code points in keys or string values -> `22P05` (`UNTRANSLATABLE_CHARACTER`).
  - Enforces maximum nesting depth (e.g., 256) to prevent stack overflow -> `54000` (`PROGRAM_LIMIT_EXCEEDED`).
- **PG Object Key Ordering & Deduplication**:
  - Duplicate keys in the same JSON object: **last value wins** (PG `jsonb` semantics).
  - Keys sorted by `(a.size() != b.size()) ? (a.size() < b.size()) : (a < b)` (exact PG `jsonb` order).
- **Canonical Serialization (`SerializeJsonb`)**:
  - Single-line PG `jsonb_out` format (`{"a": 1, "b": [2, 3]}` — space after `:` and `,`).
  - `FormatJsonbPretty` for `jsonb_pretty()` (2-space indented).
- **Operators**:
  - Added to `ast::BinaryOp` (and `BoundBinaryOpExpr` + `ast_format.cpp` + `explain.cpp`):
    - `JSON_GET` (`->`): `jsonb -> text` -> `jsonb`, `jsonb -> int4` -> `jsonb`
    - `JSON_GET_TEXT` (`->>`): `jsonb ->> text` -> `text`, `jsonb ->> int4` -> `text` (JSON `null` -> SQL `NULL`; JSON string unquoted; numbers/bools/containers rendered as JSON text)
    - `JSON_PATH` (`#>`): `jsonb #> text` (PG text array) -> `jsonb`
    - `JSON_PATH_TEXT` (`#>>`): `jsonb #>> text` -> `text`
    - `JSON_CONTAINS` (`@>`): `jsonb @> jsonb` -> `boolean`
    - `JSON_CONTAINED_BY` (`<@`): `jsonb <@ jsonb` -> `boolean`
    - `JSON_EXISTS` (`?`): `jsonb ? text` -> `boolean`
    - `JSON_EXISTS_ANY` (`?|`): `jsonb ?| text` (PG text array) -> `boolean`
    - `JSON_EXISTS_ALL` (`?&`): `jsonb ?& text` (PG text array) -> `boolean`
    - `JSON_DELETE_PATH` (`#-`): `jsonb #- text` (PG text array) -> `jsonb`
  - Existing `BinaryOp::CONCAT` (`||`) extended for `JSONB || JSONB -> JSONB` and `BYTEA || BYTEA -> BYTEA`.
  - Existing `BinaryOp::SUB` (`-`) extended for `JSONB - TEXT -> JSONB` and `JSONB - INT4 -> JSONB`.
  - **Parser support for `ARRAY[...]` (`NODE_A_ARRAY_EXPR`)**: lowers `ARRAY[e1, e2, ...]` to internal scalar function `__make_pg_array(e1, e2, ...)` returning PG array-formatted `TEXT` (`{e1,e2,...}`) so `doc #> ARRAY['a', '0']` and `doc ?| ARRAY['k1', 'k2']` work naturally!
- **Functions (`src/function/jsonb_functions.cpp`)**:
  - `jsonb_typeof(jsonb) -> text`
  - `jsonb_array_length(jsonb) -> int4`
  - `jsonb_build_object([k, v, ...]) -> jsonb`
  - `jsonb_build_array([v, ...]) -> jsonb`
  - `to_jsonb(any) -> jsonb`
  - `jsonb_pretty(jsonb) -> text`
  - `jsonb_extract_path(jsonb, text, ...) -> jsonb`
  - `jsonb_extract_path_text(jsonb, text, ...) -> text`
  - `jsonb_set(jsonb, text, jsonb [, bool]) -> jsonb`
  - `jsonb_strip_nulls(jsonb) -> jsonb`

---

## 5. Parser, Binder & High-Frequency Built-In Functions

### 5.1 Parser Additions (`src/parser/parse_expr.cpp`, `src/parser/parse_stmt.cpp`)

- **Type Names (`ParseTypeName`)**:
  - `timestamptz`, `timestamp with time zone` (and `timestamp(p)` / `timestamptz(p)` accepting optional precision typmod `0..6`, validating range `22023`!)
  - `interval` (accepting optional PG interval field mask / precision typmods cleanly)
  - `uuid`
  - `bytea`
  - `jsonb` (and `json` mapped to `JSONB`? Wait: keep `json` rejected or map? Better: keep `jsonb` first-class; if someone writes `::jsonb` it maps to `TypeId::JSONB`.)
- **Operators (`GetBinaryOpTable`)**: add `->`, `->>`, `#>`, `#>>`, `@>`, `<@`, `?`, `?|`, `?&`, `#-`.
- **`NODE_SQLVALUE_FUNCTION`**:
  - `SVFOP_CURRENT_DATE` -> `FuncCallExpr("current_date", {})`
  - `SVFOP_CURRENT_TIMESTAMP` / `SVFOP_CURRENT_TIMESTAMP_N` -> `FuncCallExpr("current_timestamp", {})`
  - `SVFOP_LOCALTIMESTAMP` / `SVFOP_LOCALTIMESTAMP_N` -> `FuncCallExpr("localtimestamp", {})`
- **`NODE_MIN_MAX_EXPR`**:
  - `IS_GREATEST` -> `FuncCallExpr("greatest", args)`
  - `IS_LEAST` -> `FuncCallExpr("least", args)`
- **`NODE_A_ARRAY_EXPR`**:
  - Lowers `ARRAY[e1, e2, ...]` -> `FuncCallExpr("__make_pg_array", args)` (empty `ARRAY[]` -> `LiteralExpr(Value::MakeText("{}"))`).
- **`SET TIME ZONE`**:
  - `ParseVariableSetStmt`: recognize `name == "timezone"` (`SET TIME ZONE ...` emits `VariableSetStmt` with `name = "timezone"` in `libpg-query`). Also allow `ExtractGucValueText` to unwrap `TypeCast(A_Const(...), interval)` for `SET TIME ZONE INTERVAL '+08:00'` and unary `-`/`+` numeric offsets (`SET TIME ZONE -5`)!
- **Note on `libpg-query` `FuncCall` Desugarings**:
  - `EXTRACT(field FROM src)` -> `pg_catalog.extract(field_str, src)` (verified in PG 17 grammar)
  - `TRIM(LEADING|TRAILING|BOTH [chars] FROM str)` -> `pg_catalog.ltrim` / `rtrim` / `btrim` (NOTE: PG's `gram.y` puts `str` FIRST, optional `chars` SECOND! Wait — we MUST verify exact arg order of `TRIM(BOTH 'x' FROM 'xxax')` and `POSITION('b' IN 'abc')` in our parser unit test!)
  - `SUBSTRING(str FROM pos [FOR len])` -> `pg_catalog.substring(str, pos [, len])`
  - `ts AT TIME ZONE tz` -> `pg_catalog.timezone(tz, ts)` (zone FIRST, ts SECOND!)

### 5.2 Temporal & Extended Arithmetic in Binder & Execution

- **Unary ops**: `+INTERVAL -> INTERVAL`, `-INTERVAL -> INTERVAL` (checking `INT32_MIN` / `INT64_MIN` overflow -> `22003`).
- **Binary ops**:
  - `DATE + INT4/INT8 -> DATE`, `INT4/INT8 + DATE -> DATE`, `DATE - INT4/INT8 -> DATE`, `DATE - DATE -> INT4`
  - `DATE +/- INTERVAL -> TIMESTAMP`, `INTERVAL + DATE -> TIMESTAMP`
  - `TIMESTAMP +/- INTERVAL -> TIMESTAMP`, `INTERVAL + TIMESTAMP -> TIMESTAMP`, `TIMESTAMP - TIMESTAMP -> INTERVAL`
  - `TIMESTAMPTZ +/- INTERVAL -> TIMESTAMPTZ`, `INTERVAL + TIMESTAMPTZ -> TIMESTAMPTZ`, `TIMESTAMPTZ - TIMESTAMPTZ -> INTERVAL`
  - `INTERVAL +/- INTERVAL -> INTERVAL`
  - `INTERVAL * numeric -> INTERVAL`, `numeric * INTERVAL -> INTERVAL`, `INTERVAL / numeric -> INTERVAL` (floating-point scale with overflow/NaN/Inf/div-by-zero checks -> `22012`/`22003`)
  - `BYTEA || BYTEA -> BYTEA`, `JSONB || JSONB -> JSONB`
  - `JSONB - TEXT -> JSONB`, `JSONB - INT4 -> JSONB`
  - All 10 dedicated JSONB operators (`->`, `->>`, `#>`, `#>>`, `@>`, `<@`, `?`, `?|`, `?&`, `#-`).
- **Note on `TEXT` implicit literal coercion for new types**:
  - Just like `DATE` and `TIMESTAMP` today, in `Binder::BindBinaryOp` and `INSERT`/`UPDATE`/function binding, a bare `TEXT` literal (e.g., `'2026-06-01 12:00:00+08'`, `'1 day'`, `'a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11'`, `'\xdeadbeef'`, `'{"a":1}'`) compared against or assigned to a column of type `TIMESTAMPTZ`/`INTERVAL`/`UUID`/`BYTEA`/`JSONB` implicitly casts to the target type!
  - Let's verify how `Binder` currently handles `DATE` / `TIMESTAMP` string literal coercion (`BindExpr` / `CoerceToTargetType`) and extend the exact same clean rule to all 5 new types!

### 5.3 High-Frequency Scalar Function Suites

1. **`src/function/datetime_functions.cpp`** (`RegisterDateTimeFunctions`):
   - `now` (`aliases: {"transaction_timestamp", "current_timestamp"}`, `STABLE`, 0..1 args — optional precision ignored/clamped 0..6)
   - `statement_timestamp` (`STABLE`, 0 args)
   - `clock_timestamp` (`VOLATILE`, 0 args)
   - `current_date` (`STABLE`, 0 args)
   - `localtimestamp` (`STABLE`, 0..1 args)
   - `timezone` (`IMMUTABLE` if arg2 is `TIMESTAMP`? Wait: `timezone(zone, ts)` takes an explicit zone string so it does NOT depend on session `TimeZone`! It is `IMMUTABLE` — wait: what if `zone` is an invalid string? Still deterministic for fixed args!)
   - `extract` / `date_part` (2 args: `field text`, `date | timestamp | timestamptz | interval` -> `FLOAT8`; `STABLE` when arg2 is `TIMESTAMPTZ` because calendar fields depend on session `TimeZone`!)
   - `date_trunc` (2 args: `field text`, `timestamp | timestamptz | interval` -> same type; optional 3rd arg `timezone text` for `timestamptz` matching PG 12+!)
   - `age` (1 or 2 args: `timestamp` / `timestamptz` -> `INTERVAL`)
   - `make_date(int, int, int) -> DATE`
   - `make_timestamp(int, int, int, int, int, float8) -> TIMESTAMP`
   - `make_timestamptz(int, int, int, int, int, float8 [, text]) -> TIMESTAMPTZ`
   - `make_interval(int [, ... up to 7]) -> INTERVAL`
   - `to_char(date | timestamp | timestamptz | interval, text) -> TEXT`

2. **`src/function/string_functions.cpp`** (`RegisterStringFunctions`):
   - Keep `lower`, `upper`, `length` (extend `length` to also accept `BYTEA` -> byte count!)
   - Add: `substr`, `substring`, `btrim` (`aliases: {"trim"}`), `ltrim`, `rtrim`, `replace`, `split_part`, `left`, `right`, `lpad`, `rpad`, `repeat`, `reverse`, `strpos`, `position`, `concat`, `concat_ws`, `octet_length`, `initcap`, `regexp_replace`, `get_byte`, `set_byte`, `encode`, `decode`, `gen_random_uuid` (or register `gen_random_uuid` in `uuid_functions` / `string_functions` — putting `gen_random_uuid` in `datetime_functions` or a tiny section of `pg_catalog_functions`/`string_functions` is clean; let's check where it fits best: `src/function/string_functions.cpp` or `src/function/jsonb_functions.cpp` — actually `src/function/pg_catalog_functions.cpp` or `src/function/datetime_functions.cpp`, let's register `gen_random_uuid` in `pg_catalog_functions.cpp` or its own `RegisterUuidFunctions`? No need for a 1-function file; putting `gen_random_uuid` in `src/function/string_functions.cpp` or `pg_catalog_functions.cpp` is crisp and clean!).

3. **`src/function/math_functions.cpp`** (`RegisterMathFunctions`):
   - Keep `abs`.
   - Add: `round` (1 or 2 args), `ceil` (`aliases: {"ceiling"}`), `floor`, `trunc` (1 or 2 args), `power` (`aliases: {"pow"}`), `sqrt`, `mod`, `sign`, `ln`, `log` (1 or 2 args), `log10`, `exp`, `greatest` (1..N variadic), `least` (1..N variadic), `random` (0 args, `VOLATILE`).

4. **`src/function/jsonb_functions.cpp`** (`RegisterJsonbFunctions`):
   - `jsonb_typeof`, `jsonb_array_length`, `jsonb_build_object`, `jsonb_build_array`, `to_jsonb`, `jsonb_pretty`, `jsonb_extract_path`, `jsonb_extract_path_text`, `jsonb_set`, `jsonb_strip_nulls`, plus internal `__make_pg_array` (registered in `array_functions.cpp`).

5. **Aggregate Compatibility (`src/function/aggregate_functions.cpp`)**:
   - Ensure `COUNT`, `MIN`, `MAX` work across all 5 new types (`TIMESTAMPTZ`, `INTERVAL`, `UUID`, `BYTEA`, `JSONB`), and `SUM` / `AVG` support `INTERVAL`!

---

## 6. Optimizer & Planner Interaction

- **Index Selection (`src/optimizer/index_selection.cpp`)**:
  - Point/range predicates (`=`, `<`, `<=`, `>`, `>=`, `BETWEEN`, `IN`) on `TIMESTAMPTZ`, `INTERVAL`, `UUID`, `BYTEA`, `JSONB` columns automatically use PK and secondary B-tree indexes via `KeyCodec`!
- **Constant Folding (`src/optimizer/constant_folding.cpp`)**:
  - Handles all 5 new types in constant evaluation & comparison folding.
  - NEVER folds `STABLE` / `VOLATILE` / `CATALOG_DEPENDENT` functions, and NEVER folds `TimeZone`-dependent casts (`TIMESTAMPTZ <-> TEXT/DATE/TIMESTAMP`) or `TIMESTAMPTZ +/- INTERVAL` (when `months != 0 || days != 0`, since DST depends on session `TimeZone`).
- **Wire Protocol (`src/server/pg_wire.cpp`)**:
  - `RowDescription` emits exact PG OIDs (`17`, `1184`, `1186`, `2950`, `3802`) and `typlen` (`-1`, `8`, `16`, `16`, `-1`).
  - `AppendDataChunkRows` handles all 5 new types (fast zero-copy path for `JSONB` via `vec.GetJsonb(r)`, `ToPgText()` for `TIMESTAMPTZ`, `INTERVAL`, `UUID`, `BYTEA`).

---

## 7. Verification Plan

1. **Unit Tests (`tests/unit/p2_4b_types_and_functions_test.cpp`)**:
   - `TimeZoneSpec` parsing (fixed offsets, POSIX, IANA `America/New_York` DST transitions, `Asia/Shanghai`, `Europe/London`, spring-forward gap & fall-back fold, path-traversal rejection).
   - `Value` parsing/formatting/casting + `RowCodec` + `KeyCodec` ASC/DESC round-trip & strict MemComparable ordering for `TIMESTAMPTZ`, `INTERVAL` (including `1 day == 24 hours`, `1 mon == 30 days`), `UUID`, `BYTEA` (hex + escape + embedded `\0`), `JSONB` (PG key sort, duplicate last-wins, `\u0000` rejection, `1 == 1.0`, PG type hierarchy ordering).
   - Every Date/Time, String/Bytea, Math, and JSONB function + edge/error SQLSTATEs (`22003`, `22007`, `22012`, `2201B`, `2201E`, `2201F`, `22023`, `2202E`, `22P02`, `22P05`).
2. **Integration Tests (`tests/integration/p2_4b_types_and_functions_test.cpp`)**:
   - Full SQL DDL/DML/Indexing/Restart persistence for all 5 types (`CREATE TABLE`, `PRIMARY KEY`, `UNIQUE`, secondary index scans, `ORDER BY`, `GROUP BY`, `DISTINCT`, `HashJoin`, `MIN`/`MAX`/`SUM(INTERVAL)`).
   - `SET [LOCAL] TIME ZONE`, `SAVEPOINT` rollback of `TimeZone`, `PreparedStatement` Generic Plan cache invalidation across `SET TIME ZONE`, `AT TIME ZONE`, `now()` transaction constancy vs `clock_timestamp()` progression.
   - JSONB operators (`->`, `->>`, `#>`, `#>>`, `@>`, `<@`, `?`, `?|`, `?&`, `||`, `-`, `#-`) + `ARRAY[...]` + `CREATE VIEW` round-trip.
   - `pg_type` & `format_type` catalog queries.
3. **Live Wire E2E Tests (`tests/e2e/test_p2_4b_types_and_functions.py`)**:
   - Real `psycopg` (psycopg3) & `psql` round-trip of `TIMESTAMPTZ` (Python `datetime` with tzinfo!), `INTERVAL` (`timedelta`!), `UUID` (`uuid.UUID`!), `BYTEA` (`bytes` with `\x00\xff`!), and `JSONB` (`dict`/`list`!) over live PG v3 TCP wire!
   - `SET TIME ZONE` live session switching, `AT TIME ZONE`, JSONB operators, and Date/String/Math function queries via `psycopg` + `psql`.

---

## 8. Builder Design Review Resolutions (Incorporated)

All findings from the independent `P2.4b Builder Design Reviewer` audit are incorporated into the implementation:

1. **Covering Index Disqualification & Overflow-Safe `INTERVAL` `KeyCodec` Decoding**:
   - `AreColumnsCoveredBySecondaryIndex` (`src/optimizer/index_selection.cpp`) disqualifies `TypeId::INTERVAL` and `TypeId::JSONB` so queries projecting them always fetch exact `RowCodec` values (preserving `'1 mon'` vs `'30 days'` and JSONB display scale `'1.0'` vs `'1'`).
   - `KeyCodec::DecodeValueAsc` for `INTERVAL` decomposes `total_days = total / kUsecsPerDay` into `(months = total_days / 30, days = total_days % 30)` with overflow clamping instead of blindly casting `total_days` to `int32_t`.
2. **`KeyCodec::DecodeValueDesc` for All 5 Types & Negative `JSONB` Number Double-Inversion**:
   - Adds fixed inverted lengths for `TIMESTAMPTZ` (`1 + 8`), `INTERVAL` (`1 + 16`), `UUID` (`1 + 16`), chunk scan for `BYTEA`, and recursive `ScanInvertedJsonbSpan` that handles both inverted chunks (strings & positive numbers `~sign == 0x03`) and double-inverted/un-inverted chunks (negative numbers `~sign == 0x01`).
3. **Custom Strict RFC 8259 JSONB Parser (No `strtod` Overflow Limits)**:
   - Implements a compact, strict RFC 8259 recursive-descent parser directly in `src/common/jsonb_utils.cpp` (full UTF-8 & UTF-16 surrogate pairs, `\u0000` -> `22P05`, nesting depth cap 256 -> `54000`, duplicate-key last-wins, PG `(len, lex)` key sort, unbounded decimal exponents such as `1e500` cleanly handled or range-checked to `22003`, canonical `-0.0 == 0`, preserving display scale for `jsonb_out` while normalizing for comparison and MemComparable `KeyCodec`).
4. **`VectorBuffer::Reset` Safety**:
   - Clears `std::vector<std::string_view>` slots for `TEXT || BYTEA || JSONB` before `string_heap.Reset()` in `src/execution/vector.cpp`.
5. **Semantic Equality Across `CompareNonNullPgValues`, `CompareNonNullSqlValues`, `EvalDistinctRow`**:
   - Uses `IntervalTotalUsecs` for `INTERVAL` and `CompareJsonb` for `JSONB` everywhere (`=`, `<>`, `<`, `IS [NOT] DISTINCT FROM`, `TightenLowerBound`/`TightenUpperBound`, `AreBoundExprsEquivalentForIndex`).
6. **Async-Safe `TimeZone` Wire Formatting & `ParameterStatus`**:
   - Adds `Value::ToPgText(const TimeZoneSpec* tz)` (defaulting `nullptr` -> `CurrentTimeZone()`), passes `session.EffectiveTimeZone()` into `SendQueryResult` / `AppendDataRow` so Asio `io_context` threads never rely on `thread_local ScopedTimeZone` across `co_await`.
   - Installs `ScopedTimeZone` in `Session::Bind`, top of `FetchPortalWireBatch` (covering both live & materialized fallback), `ExecuteStatement`, `OpenStreamingQuery`, `StartNextSimpleStatement`, `FetchNextSimpleWireBatch`, `MaterializePortalStream`, and `ExecutePortal`.
   - Honors `TimeZone` in `StartupPacket::parameters` and emits `ParameterStatus('TimeZone', ...)` on startup and whenever effective `TimeZone` changes (`SET`/`RESET`/txn rollback/savepoint rollback).
   - Tracks `timezone` in both `CachedGenericPlan` and `PlanCacheState::tracked_timezone`.
   - Records `start_pg_usecs_` directly on `Transaction` at `TxnManager::Begin` and propagates `txn_start_pg_usecs` + `stmt_start_pg_usecs` via `BuildEffectiveExecContext`.
7. **`FunctionVolatility::STABLE` & Constant Folding Guards**:
   - Adds `FunctionVolatility::STABLE` (excluded from `IsConstantFoldable`) for `now`/`current_timestamp`/`transaction_timestamp`, `statement_timestamp`, `current_date`, `localtimestamp`, `extract`/`date_part`, `date_trunc`, `age`, `to_char`.
   - Disables constant folding for `BoundCastExpr` between `TIMESTAMPTZ` and (`TEXT`, `DATE`, `TIMESTAMP`) and for `TIMESTAMPTZ +/- INTERVAL` when `months != 0 || days != 0`.
8. **`libpg-query` 18.4, `ast_format.cpp`, Binder & Catalog Completeness**:
   - `POSITION(needle IN haystack)` -> `pg_catalog.position(haystack, needle)` (haystack first, needle second).
   - `SUBSTRING(str, arg1)` dispatches on `INT` (positional) vs `TEXT` (regex), plus `BYTEA` positional slicing.
   - Removes `"timestamp"` from `GetSimpleTypeTable()` to support `TIMESTAMP(p)` / `TIMESTAMPTZ(p)` (`0..6`), and allows `INTERVAL` typmod `[mask]` or `[mask, precision]`.
   - Deparses all 5 types, 10 JSONB ops, and `__make_pg_array(...) -> ARRAY[...]` in `src/parser/ast_format.cpp`.
   - Supports unary `+/- INTERVAL`, variadic `max_args = SIZE_MAX`, `length`/`octet_length`/`substr` on both `TEXT` & `BYTEA`, PG-exact `to_jsonb(NULL)` (SQL `NULL`) vs `jsonb_build_array(NULL)` (`[null]`) vs `jsonb_build_object('a', NULL)` (`{"a": null}`) vs `jsonb_build_object(NULL, 1)` (`22004`) vs `jsonb_set(..., NULL)` (SQL `NULL`), and PG top-level array-contains-scalar `@>` semantics (`'[1,"a"]' @> '1'` true; `'{"a":[1]}' @> '{"a":1}'` and `'[[1]]' @> '1'` false).
   - Updates `IsValidColumnStorageType`, `LookupPgTypeOidByName`, `FormatPgTypeName`, `pg_type` (`typbyval=false` for 16-byte `INTERVAL`/`UUID`), `BuildPgAttributeMeta`, `explain.cpp`, `cost_model.cpp`, `pg_wire.cpp` (`PgTypeSize`), and `catalog_codec.cpp` (`TIMESTAMPTZ` `ToPgText()` always includes numeric UTC offset `+00`).

