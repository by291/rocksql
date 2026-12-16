# Stage 4 (Part 4A) Design: PostgreSQL 17/18 Standard SQL/JSON Query Functions, Constructors, and Aggregates

**Date**: 2026-12-16
**Status**: Ready for Approval (Builder Check Passed)
**Scope**: Stage 4, Part 4A of RockSQL's 5-Stage SQL Document Database Roadmap (`JSON_EXISTS`, `JSON_VALUE`, `JSON_QUERY`, `JSON_OBJECT`, `JSON_ARRAY` [values & subquery], `JSON(...)`, `JSON_SCALAR`, `JSON_SERIALIZE`, `IS JSON` hardening, `JSON_OBJECTAGG`, `JSON_ARRAYAGG`, and general per-aggregate `ORDER BY`)

---

## 1. Intent & Context

RockSQL's 5-stage SQL document database roadmap builds complete PostgreSQL-compatible document capabilities on top of its MVCC/SSI storage engine, vectorized execution engine, and 19-module acyclic C++20 architecture:

1. **Stage 1 (Complete)**: JSONB language foundation & Zero-DOM binary mutation kernel (`jsonb_patch.cpp`, `TableFunction` `WITH ORDINALITY` & `coldeflist`, JSONB subscripting & batched DML assignment, spillable `jsonb_agg`/`jsonb_object_agg`, `IS JSON`).
2. **Stage 2 (Complete)**: Document indexing & CBO (Part 2A: `GENERATED ALWAYS AS ... STORED`, expression & partial B-Tree indexes, expression/partial `ANALYZE` stats; Part 2B: inline transactional `USING gin` with `jsonb_ops`/`jsonb_path_ops`, streaming `PhysicalGinIndexScan`, `JsonbColumnStats` CBO).
3. **Stage 3 (Complete)**: SQL/JSON Path engine — first-class non-orderable `TypeId::JSONPATH` (OID `4072`/`4073`), zero-DOM `CompiledJsonPath` IR + evaluator + Stage-4-ready `JsonPathOutcome` (`FOUND`/`EMPTY`/`ERROR`) protocol, `@?`/`@@`, all 10 `jsonb_path_*[_tz]` functions, lock-free compiled-path caches, and native GIN pushdown + CBO.
4. **Stage 4 (Split into 4A + 4B for Clean Long-Term Delivery)**:
   - **Part 4A (This Design)**: Standard SQL/JSON Query Functions (`JSON_EXISTS`, `JSON_VALUE`, `JSON_QUERY`), Constructors (`JSON_OBJECT`, `JSON_ARRAY`, `JSON_ARRAY(SELECT ...)`, `JSON(...)`, `JSON_SCALAR`, `JSON_SERIALIZE`), `IS JSON` `BYTEA` & DDL round-trip hardening, and Aggregates (`JSON_OBJECTAGG`, `JSON_ARRAYAGG`) backed by general per-aggregate `ORDER BY` and timezone-aware `AggregateExecSpec`.
   - **Part 4B (Next)**: `JSON_TABLE` (`LogicalJsonTable` / `PhysicalJsonTableNode` / `PhysicalJsonTableSource` with multi-level `NESTED PATH` parent `LEFT OUTER` + sibling `UNION`, lazy per-column `DEFAULT <expr>`, implicit/explicit `LATERAL`, and column pruning) directly reusing Part 4A's shared enums, parser helpers, `PASSING` binder, and `JSON_VALUE`/`JSON_QUERY` conversion kernel.
5. **Stage 5 (Planned)**: Large-document out-of-line storage separation (BlobDB / TOAST-style storage).

### Why Part 4A Uses First-Class IR Instead of Lowering Everything to Built-in Functions?

Reconnaissance of RockSQL (`libpg_query` **PG 18.4** is already compiled in, with every PG 17/18 SQL/JSON protobuf AST struct available) revealed three architectural invariants that dictate Part 4A's design:

1. **Lazy `ON EMPTY` / `ON ERROR` `DEFAULT <expr>` Semantics**: SQL:2023 and PostgreSQL 17 require that `DEFAULT (1/0) ON EMPTY` in `JSON_VALUE(doc, '$.a' DEFAULT (1/0) ON EMPTY)` is **never evaluated** unless `$.a` produces `EMPTY`. RockSQL's `PhysicalScalarFuncExpr` evaluates all argument vectors eagerly before invoking `ScalarFunction::eval`, so lowering `JSON_VALUE`/`JSON_QUERY`/`JSON_EXISTS` to internal scalar functions would break SQL/JSON short-circuit fault semantics.
2. **Lossless DDL & Index Persistence (`ast::FormatExpr`)**: `CREATE VIEW` uses `pg_query_deparse_protobuf` and already round-trips PG 17/18 SQL/JSON syntax automatically, whereas `DEFAULT`, `CHECK`, `GENERATED ALWAYS AS (...) STORED`, and expression/partial `CREATE INDEX` serialize via `src/parser/ast_format.cpp` and re-parse via `Parser::ParseExpr`. Lowering syntax to internal `__*` functions broke `CHECK (x IS JSON)` on re-bind because `ast_format.cpp` emitted `__is_json(...)`. First-class AST nodes with canonical PostgreSQL deparse eliminate this entire class of bugs and simultaneously fix `IS JSON` persistence.
3. **General Per-Aggregate `ORDER BY` & Timezone Support**: `JSON_ARRAYAGG(v ORDER BY k)` requires ordered aggregation. Adding clean, general `ORDER BY` support to `BoundAggExpr`, `PhysicalAggSpec`, `HashAgg`, and `StreamAgg` (plus `const TimeZoneSpec*` on `AggregateExecSpec`) solves `JSON_ARRAYAGG` / `JSON_OBJECTAGG` cleanly while immediately unlocking `ORDER BY` for `array_agg`, `string_agg`, `jsonb_agg`, and `jsonb_object_agg` across the whole engine.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals

1. **First-Class SQL/JSON Query Functions (`JSON_EXISTS`, `JSON_VALUE`, `JSON_QUERY`)**:
   - Dedicated `ast::JsonQueryExpr` -> `BoundJsonExpr` (`BoundExprKind::JSON_EXPR`) -> `PhysicalJsonExpr` (`PhysicalExprKind::JSON_EXPR`).
   - Full PG 17/18 clauses: `context_item [FORMAT JSON [ENCODING UTF8]]`, `path_expression`, `PASSING expr [FORMAT JSON] AS var, ...`, `RETURNING type [FORMAT JSON [ENCODING UTF8]]`, `WITHOUT | WITH [CONDITIONAL | UNCONDITIONAL] [ARRAY] WRAPPER`, `KEEP | OMIT QUOTES [ON SCALAR STRING]`, `ON EMPTY` (`NULL`, `ERROR`, `EMPTY [ARRAY|OBJECT]`, `DEFAULT expr`), `ON ERROR` (`NULL`, `ERROR`, `TRUE`, `FALSE`, `UNKNOWN`, `EMPTY [ARRAY|OBJECT]`, `DEFAULT expr`).
   - Lazy evaluation of `on_empty_expr` / `on_error_expr` (matching `CASE`/`COALESCE`), cross-chunk compiled JSONPath caching via `ExpressionState::jsonpath_cache`, lossless `ast::FormatExpr` round-trip (enabling `GENERATED STORED`, `CHECK`, `DEFAULT`, expression/partial B-Tree indexes), immutability checking in `expr_immutability.cpp`, and native GIN pushdown + CBO selectivity for `JSON_EXISTS` (`jsonb_ops` and `jsonb_path_ops`, including `PASSING`).
2. **Complete SQL/JSON Constructors & `IS JSON` Hardening**:
   - `JSON_OBJECT([k : v | k VALUE v ...] [NULL | ABSENT ON NULL] [WITH | WITHOUT UNIQUE [KEYS]] [RETURNING ...])`.
   - `JSON_ARRAY([v1, v2, ...] [ABSENT | NULL ON NULL] [RETURNING ...])`.
   - `JSON_ARRAY(SELECT ... [FORMAT JSON] [ABSENT | NULL ON NULL] [RETURNING ...])` via `SubqueryKind::JSON_ARRAY` (supporting both uncorrelated `InitPlan` and correlated `SubPlan`).
   - `JSON(expr [FORMAT JSON] [WITH | WITHOUT UNIQUE [KEYS]])` (`PgQuery__JsonParseExpr`).
   - `JSON_SCALAR(expr)` (`PgQuery__JsonScalarExpr`).
   - `JSON_SERIALIZE(expr [FORMAT JSON] [RETURNING text | bytea])` (`PgQuery__JsonSerializeExpr`).
   - `IS [NOT] JSON` hardening: add UTF-8 `BYTEA` input support and fix `ast::FormatExpr` round-trip so `CHECK (doc IS JSON ...)` and `CREATE INDEX ... WHERE (doc IS JSON ...)` persist and re-bind cleanly.
   - `FORMAT JSON [ENCODING UTF8]` support on `TEXT` / `BYTEA` / `JSONB` inputs across all SQL/JSON constructs (validating UTF-8 JSON text and embedding raw JSON values rather than escaping them as JSON strings).
3. **SQL/JSON Aggregates (`JSON_OBJECTAGG`, `JSON_ARRAYAGG`) & General Per-Aggregate `ORDER BY`**:
   - Full PG 17/18 `JSON_ARRAYAGG(val [FORMAT JSON] [ORDER BY ...] [ABSENT | NULL ON NULL] [RETURNING ...])` and `JSON_OBJECTAGG(k : v [FORMAT JSON] [ORDER BY ...] [NULL | ABSENT ON NULL] [WITH | WITHOUT UNIQUE [KEYS]] [RETURNING ...])`, including `FILTER (WHERE ...)`.
   - Clean, spill-safe general per-aggregate `ORDER BY` in `BoundAggExpr`, `PhysicalAggSpec`, `HashAgg`, and `StreamAgg` (automatically enforcing `IsOrderable()` on sort keys and supporting `ORDER BY` inside `JSON_ARRAYAGG`, `JSON_OBJECTAGG`, `array_agg`, `string_agg`, `jsonb_agg`, `jsonb_object_agg`, etc.).
   - Thread `const TimeZoneSpec* timezone` into `AggregateExecSpec` so `TIMESTAMPTZ` conversions inside JSON aggregates respect the session `TimeZone`.
4. **Shared Part 4B (`JSON_TABLE`) Foundation**:
   - Place shared SQL/JSON enums in `src/common/base/expr_enums.hpp`, shared Zero-DOM binary conversion helpers in `src/common/types/sql_json_convert.{hpp,cpp}`, and modular parser/binder helpers in `src/parser/parse_json.cpp` and `src/binder/bind_json.cpp` so Part 4B (`JSON_TABLE`) layers directly on top with zero refactoring.

### Non-Goals

- **`JSON_TABLE` (`FROM JSON_TABLE(...)`)**: Deferred cleanly to **Part 4B** (immediately following Part 4A).
- **No `TypeId::JSON` (OID `114`)**: Consistent with Stage 1's decision, RockSQL keeps `JSONB` as its sole native JSON type. Omitted `RETURNING` on JSON-producing constructs defaults to `JSONB` (`JSON_VALUE` and `JSON_SERIALIZE` default to `TEXT`). Explicit `RETURNING json` is rejected cleanly with `0A000` (`FEATURE_NOT_SUPPORTED`) directing users to `RETURNING jsonb`.
- **No `OVER (...)` Window Clause on `JSON_ARRAYAGG` / `JSON_OBJECTAGG`**: Matches PostgreSQL 17 (rejected cleanly with `0A000` `FEATURE_NOT_SUPPORTED`).
- **No non-UTF8 `ENCODING` (`UTF16` / `UTF32`)**: Rejected cleanly with `0A000` (`FEATURE_NOT_SUPPORTED`), matching PostgreSQL 17 and RockSQL's existing `IS JSON` parser rule.

### Anti-Goals

- **Zero new third-party dependencies** in `vcpkg.json`.
- **Zero compile-firewall violations**: `python3 scripts/check_layer_deps.py` must pass with 0 errors, 0 cycles, 0 new `thread_local`, 0 `dynamic_cast`, and every new or touched `.cpp` TU `<= 2,500` LOC (do NOT bloat `parse_expr.cpp` [2324 LOC], `jsonb_patch.cpp` [2095 LOC], or `logical_planner.cpp` [2276 LOC] — isolate Stage 4 logic into dedicated TUs).
- **Zero eager evaluation of untaken `DEFAULT <expr>`**: `JSON_VALUE('{"a": 1}'::jsonb, '$.a' DEFAULT (1/0) ON EMPTY)` and `JSON_QUERY('{"a": [1]}'::jsonb, '$.a' DEFAULT (1/0) ON ERROR)` must NEVER throw `22012`.
- **Zero speculative constant-folding traps**: Constant folding must not evaluate an error-capable `JSON_VALUE`/`JSON_QUERY`/`JSON(...)` inside an untaken `CASE WHEN false THEN ...` or `false AND ...` branch.
- **Zero silent `ast::FormatExpr` corruption**: Every Part 4A expression accepted in `DEFAULT`, `CHECK`, `GENERATED STORED`, or `CREATE INDEX` must round-trip losslessly through `ast::FormatExpr` -> `Parser::ParseExpr` -> `Binder`.

---

## 3. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
|---|---|---|---|
| **1. First-Class `JsonExpr` IR + Modular Constructors/Aggregates + General Agg `ORDER BY` (Split into 4A + 4B)** | Dedicated `ast::JsonQueryExpr` / `BoundJsonExpr` / `PhysicalJsonExpr` with lazy `DEFAULT <expr>` evaluation, canonical `ast::FormatExpr` deparse, direct `JSON_EXISTS` GIN pushdown & CBO, dedicated `SubqueryKind::JSON_ARRAY`, spillable `JSON_OBJECTAGG`/`JSON_ARRAYAGG`, and general per-aggregate `ORDER BY` in `HashAgg`/`StreamAgg`. Split cleanly into 4A (this doc) and 4B (`JSON_TABLE`). | Cleanest long-term architecture; 100% aligned with PG 17/18 lazy fault semantics and RockSQL's 19-module firewall; manageable diff & thorough independent review per part. | **Selected** |
| **2. Lower All SQL/JSON Constructs into Existing `ScalarFunction` + `TableFunction`** | Lower `JSON_EXISTS`/`JSON_VALUE`/`JSON_QUERY` to internal `__json_*` scalar functions and `JSON_TABLE` to `__json_table` TVF. | Breaks lazy `DEFAULT <expr>` semantics (eager arg evaluation), violates Rule 2u (`src/function/` cannot hold `PhysicalExpr` for `JSON_TABLE` column defaults), and forces fragile `__*` deparse hacks in `ast_format.cpp` and `EXPLAIN`. | Rejected |
| **3. Single Monolithic Stage 4 (4A + 4B Combined)** | Same long-term architecture as Approach 1, delivered in one single design/plan/implementation pass. | Too wide a blast radius simultaneously (new expr IR + aggregate `ORDER BY` + new `LogicalJsonTable`/`PhysicalJsonTable` operator + `LATERAL` + `NESTED PATH`); splitting 4A/4B yields tighter design review and verification. | Rejected |

---

## 4. Constraints & Codebase Invariants

1. **PostgreSQL 18.4 `libpg_query` Protobuf**:
   - Strictly confined to `src/parser/` (`Rule 2ab` / `Rule 2u`). All new `PgQuery__Json*` translation lives in a new TU `src/parser/parse_json.cpp` declared in `src/parser/parser_internal.hpp`.
2. **4-Tier `src/common/` Leaf DAG**:
   - Tier 1 (`src/common/base/expr_enums.hpp`): depends ONLY on `<cstdint>`. All shared SQL/JSON enums live here so `parser`, `binder`, `plan`, `optimizer`, `function`, and `execution` share one single source of truth with zero upward dependencies.
   - Tier 2 (`src/common/types/sql_json_convert.{hpp,cpp}`): depends only on `common/base/` and `common/types/` (`jsonb_utils.hpp`, `jsonb_internal.hpp`, `jsonpath.hpp`, `value.hpp`, `type.hpp`, `timezone.hpp`). Extend `scripts/check_layer_deps.py` Rule 2ac allowlist for `jsonb_internal.hpp` cleanly to include `sql_json_convert.cpp`.
3. **Type System & `JSON` Rejection**:
   - `TypeId::JSON` does not exist; `parse_expr.cpp:1839` rejects `json` in `ParseTypeName`.
   - `RETURNING` type resolution policy:
     - `JSON_OBJECT`, `JSON_ARRAY` (value & subquery), `JSON(...)`, `JSON_SCALAR`, `JSON_QUERY`, `JSON_OBJECTAGG`, `JSON_ARRAYAGG`: default `RETURNING` type is **`JSONB`** when omitted.
     - `JSON_VALUE`, `JSON_SERIALIZE`: default `RETURNING` type is **`TEXT`** when omitted.
     - Explicit `RETURNING json`: rejected with `SqlState::FEATURE_NOT_SUPPORTED` (`0A000`): `"type json is not supported; use RETURNING jsonb"`.
     - Explicit `RETURNING` on `JSON_EXISTS`: only `BOOLEAN` (and implicit `INT4`/`INT8`/`TEXT`? Wait: per PG 17, `JSON_EXISTS` has **no** `RETURNING` clause in SQL grammar — PG's grammar does not even accept `RETURNING` on `JSON_EXISTS`, and `JSON_EXISTS` always returns `BOOLEAN`).
     - Explicit `RETURNING` on `JSON_OBJECT`, `JSON_ARRAY`, `JSON(...)`, `JSON_OBJECTAGG`, `JSON_ARRAYAGG`: accepts `JSONB`, `TEXT`, or `BYTEA` (rejecting unsupported target types like `INT4` with `SqlState::DATATYPE_MISMATCH` `42804`, matching PG 17's `JSON_OBJECT(... RETURNING ...)` bytea/text/jsonb restriction; `JSON_SERIALIZE` accepts `TEXT` or `BYTEA` only; `JSON_SCALAR` has no `RETURNING` clause in PG 17 grammar and returns `JSONB`).
4. **Module Firewall & TU Size Budget**:
   - Keep `parse_expr.cpp` (`<= 2400` LOC), `jsonb_patch.cpp` (`<= 2200` LOC), and every new TU `<= 1,500` LOC:
     - New TUs: `src/common/types/sql_json_convert.{hpp,cpp}`, `src/parser/parse_json.cpp`, `src/binder/bind_json.cpp`, `src/function/builtins/sql_json.cpp`, `src/function/builtins/agg_sql_json.cpp`, `src/execution/expr/expr_eval_json.cpp`.
   - `src/function/` remains 100% free of `parser/`, `binder/`, `plan/`, `optimizer/`, and `execution/`.
   - `src/plan/` remains 100% free of `parser/`, `binder/`, `optimizer/`, and `execution/`.

---

## 5. Detailed Technical Design

### 5.1 Pillar 1: Shared Enums & Zero-DOM SQL/JSON Conversion Kernel (`src/common/`)

#### 5.1.1 Shared Enums (`src/common/base/expr_enums.hpp`)

Add the following `uint8_t`-backed enums (shared by both Part 4A and Part 4B `JSON_TABLE`):

```cpp
// SQL/JSON query function kind (`JSON_EXISTS`, `JSON_VALUE`, `JSON_QUERY`).
enum class JsonQueryOp : uint8_t {
  EXISTS = 0,
  VALUE = 1,
  QUERY = 2,
};

// SQL/JSON `ON EMPTY` / `ON ERROR` behavior action.
enum class JsonBehaviorKind : uint8_t {
  UNSPEC = 0,       // Resolved to op-specific default during binding
  NULL_VAL = 1,     // NULL ON EMPTY / ON ERROR
  ERROR_VAL = 2,    // ERROR ON EMPTY / ON ERROR
  EMPTY_ARRAY = 3,  // EMPTY [ARRAY] ON EMPTY / ON ERROR (`JSON_QUERY` only)
  EMPTY_OBJECT = 4, // EMPTY OBJECT ON EMPTY / ON ERROR (`JSON_QUERY` only)
  TRUE_VAL = 5,     // TRUE ON ERROR (`JSON_EXISTS` only)
  FALSE_VAL = 6,    // FALSE ON ERROR (`JSON_EXISTS` only)
  UNKNOWN_VAL = 7,  // UNKNOWN ON ERROR (`JSON_EXISTS` only -> SQL NULL)
  DEFAULT_EXPR = 8, // DEFAULT <expr> ON EMPTY / ON ERROR
};

// SQL/JSON `WRAPPER` clause for `JSON_QUERY` (and `JSON_TABLE` formatted cols).
enum class JsonWrapperKind : uint8_t {
  UNSPEC = 0,        // Equivalent to NONE (`WITHOUT ARRAY WRAPPER`)
  NONE = 1,          // WITHOUT [ARRAY] WRAPPER
  CONDITIONAL = 2,   // WITH CONDITIONAL [ARRAY] WRAPPER
  UNCONDITIONAL = 3, // WITH [UNCONDITIONAL] [ARRAY] WRAPPER
};

// SQL/JSON `QUOTES` clause for `JSON_QUERY` (and `JSON_TABLE` formatted cols).
enum class JsonQuotesKind : uint8_t {
  UNSPEC = 0, // Equivalent to KEEP
  KEEP = 1,   // KEEP QUOTES [ON SCALAR STRING]
  OMIT = 2,   // OMIT QUOTES [ON SCALAR STRING]
};

// SQL/JSON `FORMAT JSON` input/output annotation.
enum class JsonFormatKind : uint8_t {
  DEFAULT = 0, // No explicit FORMAT JSON clause
  JSON = 1,    // Explicit FORMAT JSON [ENCODING UTF8]
};
```

Extend `enum class SubqueryKind`:
```cpp
enum class SubqueryKind {
  EXISTS,
  IN_SUBQUERY,
  SCALAR,
  ARRAY,
  JSON_ARRAY,   // New: `JSON_ARRAY(SELECT ... [FORMAT JSON] [ABSENT|NULL ON NULL] [RETURNING ...])`
  ANY_SUBQUERY,
  ALL_SUBQUERY,
};
```

#### 5.1.2 Unique-Key Parsing & Zero-DOM Binary Builders (`src/common/types/jsonb_utils.hpp`, `jsonb_codec.cpp`)

1. **`ParseTextToBinary(std::string_view text, bool check_unique_keys)`**:
   - Existing 1-arg `ParseTextToBinary(text)` delegates to `ParseTextToBinary(text, /*check_unique_keys=*/false)` (preserving last-wins JSONB behavior for `::jsonb`).
   - When `check_unique_keys == true`: validates with `ValidateJsonText(text, JsonItemType::kValue, /*unique_keys=*/true)` first (or during ingestion), returning `SqlState::DUPLICATE_JSON_OBJECT_KEY_VALUE` (`22030`) on duplicate object keys and `SqlState::INVALID_JSON_TEXT` (`22032`) on malformed JSON (and `22P05` on `\u0000`).
2. **`ValidateUtf8Bytes(std::string_view bytes)`**:
   - For `BYTEA` inputs to `FORMAT JSON`, `JSON(bytea)`, `IS JSON`, and `JSON_SERIALIZE(bytea FORMAT JSON)`: verifies valid UTF-8 and rejects embedded NUL bytes (`0x00`) with `SqlState::UNTRANSLATABLE_CHARACTER` (`22P05`) / `SqlState::CHARACTER_NOT_IN_REPERTOIRE` (`22021`) before parsing as JSON text.
3. **`BuildBinaryJsonbObject(std::span<const std::pair<std::string_view, std::string_view>> entries, bool check_unique_keys)`** and **`BuildBinaryJsonbArray(std::span<const std::string_view> elems)`**:
   - Zero-DOM binary packers writing sorted `PgJsonbKeyLess` objects and flat arrays directly into a single output buffer without decoding child value slices into a DOM.
   - `BuildBinaryJsonbObject`: sorts entry indices by `PgJsonbKeyLess` (stable sort so last-wins is deterministic when `check_unique_keys == false`); when `check_unique_keys == true`, any adjacent equal key returns `SqlState::DUPLICATE_JSON_OBJECT_KEY_VALUE` (`22030`); enforces `kMaxNestingDepth = 256` (`54000`).
   - Used by `JSON_OBJECT`, `JSON_OBJECTAGG`, `PASSING` vars assembly, and `JSON_ARRAY` / `JSON_ARRAYAGG` / `JSON_QUERY` `WRAPPER`.
4. **Input Normalization Helper (`CoerceJsonInputToBinary(const Value& val, JsonFormatKind format, bool check_unique_keys, const TimeZoneSpec* tz)`)**:
   - Handles `FORMAT JSON` vs non-`FORMAT JSON` consistently across all SQL/JSON constructs:
     - For **context items** (`JSON_EXISTS`, `JSON_VALUE`, `JSON_QUERY`, `JSON(...)`, `JSON_SERIALIZE`):
       - `TypeId::JSONB`: if `check_unique_keys` is true, already deduplicated (`JSONB` keys are inherently unique), returns `val.GetJsonb()`.
       - `TypeId::TEXT` / `TypeId::BYTEA`: validates UTF-8 (for `BYTEA`) and parses via `ParseTextToBinary(bytes, check_unique_keys)` (note: PG 17 allows `TEXT` / `BYTEA` as `context_item` when `FORMAT JSON` is specified, and for `JSON(...)` / `JSON_SERIALIZE(...)` accepts `TEXT` / `BYTEA` directly!).
     - For **constructor values** (`JSON_OBJECT` values, `JSON_ARRAY` elements, `JSON_ARRAY(SELECT ...)`, `JSON_OBJECTAGG` values, `JSON_ARRAYAGG` values):
       - When `format == JsonFormatKind::JSON` and input is `TEXT` or `BYTEA`: parses text/UTF-8 bytes as JSON via `ParseTextToBinary(..., false)` and embeds the resulting JSON value (NOT a JSON string!). If input is `JSONB`, embeds directly.
       - When `format == JsonFormatKind::DEFAULT`: converts any SQL value via `ValueToJsonbBinary(val, tz)` (so `TEXT` `'{"a":1}'` becomes JSON string `"{\"a\":1}"`, `JSONB` embeds directly, `INT`/`NUMERIC`/`BOOL`/`DATE`/`TIMESTAMP`/`TIMESTAMPTZ`/`ARRAY`/`STRUCT` convert using existing PostgreSQL-compatible `ValueToJsonbBinary`).
5. **Output Serialization Helper (`ConvertBinaryJsonbToReturning(std::string_view bin, const LogicalType& target)`)**:
   - For `JSON_OBJECT`, `JSON_ARRAY`, `JSON(...)`, `JSON_OBJECTAGG`, `JSON_ARRAYAGG`, `JSON_SERIALIZE`:
     - `TypeId::JSONB` -> `Value::MakeJsonb(std::string(bin))`.
     - `TypeId::TEXT` -> `Value::MakeText(FormatBinaryToText(bin))`.
     - `TypeId::BYTEA` -> `Value::MakeBytea(FormatBinaryToText(bin))` (UTF-8 bytes).

#### 5.1.3 Dedicated `JSON_VALUE` & `JSON_QUERY` Conversion Kernel (`src/common/types/sql_json_convert.{hpp,cpp}`)

Separated cleanly from `jsonb_patch.cpp` (`2095` LOC) to keep every TU well below `2,500` LOC and avoid conflating `jsonb_populate_record` semantics with SQL:2023 `JSON_VALUE`/`JSON_QUERY`:

1. **`ConvertJsonValueResult(const jsonpath::JsonPathQueryResult& qres, const LogicalType& target_type, const TimeZoneSpec* tz)` -> `struct SqlJsonEvalStep { Outcome { VALUE, EMPTY, ERROR }; Value value; Status error; }`**:
   - If `qres.outcome == JsonPathOutcome::ERROR`: return `{ERROR, qres.error_status}`.
   - If `qres.outcome == JsonPathOutcome::EMPTY` or `qres.items_jsonb.empty()`: return `{EMPTY}`.
   - If `qres.items_jsonb.size() > 1u`: return `{ERROR, Status::Error(SqlState::MORE_THAN_ONE_SQL_JSON_ITEM, "JSON path expression in JSON_VALUE should return singleton scalar item")}` (`22034`).
   - Inspect single item `bin = qres.items_jsonb[0]`:
     - `BinaryTag::kObject` or `BinaryTag::kArray`: return `{ERROR, Status::Error(SqlState::SQL_JSON_SCALAR_REQUIRED, "JSON path expression in JSON_VALUE should return singleton scalar item")}` (`2203F`).
     - `BinaryTag::kNull`: return `{VALUE, Value::Null(target_type)}` (per SQL:2023 & PG 17, JSON `null` produces SQL `NULL` and does **not** invoke `ON EMPTY` or `ON ERROR`, even when `RETURNING jsonb`!).
     - Scalar (`kString`, `kNumber`, `kBoolTrue`, `kBoolFalse`):
       - `TypeId::TEXT`: unquoted text via `BinaryToText(bin)` (`"abc"` -> `abc`, `42` -> `42`, `true` -> `true`).
       - `TypeId::JSONB`: `Value::MakeJsonb(std::string(bin))`.
       - `TypeId::BOOLEAN`, `INT4`, `INT8`, `FLOAT8`, `NUMERIC`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `INTERVAL`, `UUID`, `BYTEA`, `JSONPATH`: convert via typed scalar conversion (reusing `ConvertJsonbSliceToValue` for scalars, ensuring non-coercible types like JSON `true` -> `INT4` return `ERROR` so `ON ERROR` catches them!).
       - Composite/Array target types in `JSON_VALUE`: rejected at bind time (`42804` — PG 17 restricts `JSON_VALUE` `RETURNING` to scalar types, whereas `JSON_QUERY` supports composite/array/JSONB/TEXT/BYTEA).

2. **`ConvertJsonQueryResult(const jsonpath::JsonPathQueryResult& qres, const LogicalType& target_type, JsonWrapperKind wrapper, JsonQuotesKind quotes, const TimeZoneSpec* tz)` -> `SqlJsonEvalStep`**:
   - If `qres.outcome == JsonPathOutcome::ERROR`: return `{ERROR, qres.error_status}`.
   - Apply `WRAPPER` **before** checking `EMPTY` / multiplicity:
     - `UNCONDITIONAL`: pack `qres.items_jsonb` (even if 0 items -> `[]`!) into a single Binary JSONB array via `BuildBinaryJsonbArray`.
     - `CONDITIONAL`:
       - 0 items -> return `{EMPTY}`.
       - 1 item -> if tag is `kArray` or `kObject`, keep `items_jsonb[0]`; otherwise (scalar or JSON `null`), wrap into 1-element Binary JSONB array `[items_jsonb[0]]`.
       - >1 items -> pack all items into a Binary JSONB array.
     - `UNSPEC` / `NONE`:
       - 0 items -> return `{EMPTY}`.
       - >1 items -> return `{ERROR, Status::Error(SqlState::MORE_THAN_ONE_SQL_JSON_ITEM, "JSON path expression in JSON_QUERY should return singleton item without wrapper")}` (`22034`).
       - 1 item -> keep `items_jsonb[0]`.
   - Convert the resulting single Binary JSONB item `bin` to `target_type`:
     - `TypeId::JSONB`: **always** return `Value::MakeJsonb(std::string(bin))` — notably JSON `null` (`0x01`) stays `'null'::jsonb`, **NOT** SQL `NULL`!
     - `TypeId::TEXT` / `TypeId::BYTEA`:
       - If `quotes == JsonQuotesKind::OMIT` and `tag == BinaryTag::kString`: extract unquoted UTF-8 string bytes (`ReadBinaryStringView`) and return `Value::MakeText` / `Value::MakeBytea`.
       - Otherwise (`KEEP` / `UNSPEC` or non-string): return `FormatBinaryToText(bin)` as `TEXT` / `BYTEA`.
     - Other SQL target types (`ARRAY`, `STRUCT`, or scalar types like `INT4`, `NUMERIC`, `BOOLEAN`, `DATE`, etc. — matching PG 17's `JSON_QUERY(doc, '$.nums' RETURNING int[])`):
       - Convert via `ConvertJsonbSliceToValue(bin, target_type, tz)`. Any conversion error returns `{ERROR, status}` so `ON ERROR` handles it cleanly!

---

### 5.2 Pillar 2: First-Class `JSON_EXISTS` / `JSON_VALUE` / `JSON_QUERY` (`JsonExpr` Pipeline)

#### 5.2.1 Parser & AST (`src/parser/ast.hpp`, `src/parser/parse_json.cpp`, `src/parser/ast_format.cpp`)

1. **New AST Nodes (`src/parser/ast.hpp`)**:
   - `ast::JsonPassingArg`: `{ std::string name; std::unique_ptr<Expr> expr; JsonFormatKind format = JsonFormatKind::DEFAULT; }`
   - `ast::JsonBehaviorClause`: `{ JsonBehaviorKind kind = JsonBehaviorKind::UNSPEC; std::unique_ptr<Expr> default_expr; }`
   - `ast::JsonQueryExpr` (`ExprKind::JSON_QUERY`):
     - `JsonQueryOp op` (`EXISTS`, `VALUE`, `QUERY`)
     - `std::unique_ptr<Expr> context_expr` + `JsonFormatKind context_format`
     - `std::unique_ptr<Expr> path_expr` (accepts string literals, `$n` prepared parameters, and `JSONPATH` / `TEXT`-castable expressions — intentional PG 17 superset decided with user)
     - `std::vector<JsonPassingArg> passing`
     - `std::optional<TypeName> returning_type` + `JsonFormatKind returning_format`
     - `JsonWrapperKind wrapper`
     - `JsonQuotesKind quotes`
     - `JsonBehaviorClause on_empty`
     - `JsonBehaviorClause on_error`
   - `ast::JsonObjectExpr` (`ExprKind::JSON_OBJECT`):
     - `std::vector<JsonKeyValueItem> pairs` (`key_expr`, `val_expr`, `val_format`), `bool absent_on_null`, `bool unique_keys`, `std::optional<TypeName> returning_type`, `JsonFormatKind returning_format`.
   - `ast::JsonArrayExpr` (`ExprKind::JSON_ARRAY`):
     - `std::vector<JsonArrayElem> elems` (`expr`, `format`), `bool absent_on_null`, `std::optional<TypeName> returning_type`, `JsonFormatKind returning_format`.
   - `ast::JsonParseExpr` (`ExprKind::JSON_PARSE`): `expr`, `format`, `bool unique_keys`, `std::optional<TypeName> returning_type`.
   - `ast::JsonScalarExpr` (`ExprKind::JSON_SCALAR`): `expr`.
   - `ast::JsonSerializeExpr` (`ExprKind::JSON_SERIALIZE`): `expr`, `format`, `std::optional<TypeName> returning_type`.
   - `ast::JsonIsPredicateExpr` (`ExprKind::JSON_IS_PREDICATE`): `expr`, `JsonFormatKind format`, `int32_t item_type`, `bool unique_keys`, `bool is_not` (replaces the `__is_json` parser lowering so `ast::FormatExpr` emits exact `((expr) IS [NOT] JSON [VALUE|OBJECT|ARRAY|SCALAR] [WITH UNIQUE KEYS])`!).
   - `ast::SubqueryExpr` extended for `SubqueryKind::JSON_ARRAY` with `bool json_absent_on_null = true`, `JsonFormatKind json_elem_format = DEFAULT`, `std::optional<TypeName> json_returning_type`.
   - `ast::FuncCallExpr` extended with `std::vector<OrderByItem> agg_order` (for general aggregate `ORDER BY`), plus `ast::JsonObjectAggExpr` / `ast::JsonArrayAggExpr` (or `FuncCallExpr` metadata — see §5.4).

2. **Parser Validation (`src/parser/parse_json.cpp`)**:
   - Reject non-UTF8 `JsonEncoding` (`UTF16`, `UTF32`) with `0A000`.
   - Reject `RETURNING json` with `0A000` (`"type json is not supported; use RETURNING jsonb"`).
   - Reject `JSON_OBJECTAGG` / `JSON_ARRAYAGG` with `OVER (...)` (`0A000`).
   - Enforce PG 17 SQL/JSON clause validation:
     - `JSON_EXISTS`: reject `ON EMPTY`, `WRAPPER`, `QUOTES`, `RETURNING`; allow `ON ERROR` in `{FALSE_VAL, TRUE_VAL, UNKNOWN_VAL, ERROR_VAL}` (default `FALSE_VAL`).
     - `JSON_VALUE`: reject `WRAPPER`, `QUOTES`, `TRUE`/`FALSE`/`UNKNOWN`/`EMPTY_ARRAY`/`EMPTY_OBJECT` behaviors; allow `ON EMPTY` and `ON ERROR` in `{NULL_VAL, ERROR_VAL, DEFAULT_EXPR}` (both default `NULL_VAL`).
     - `JSON_QUERY`: reject `TRUE`/`FALSE`/`UNKNOWN` behaviors; reject `QUOTES` (`KEEP` or `OMIT`) combined with `WITH [CONDITIONAL|UNCONDITIONAL] WRAPPER` (`42601`, matching PG 17!); allow `ON EMPTY` and `ON ERROR` in `{NULL_VAL, ERROR_VAL, EMPTY_ARRAY, EMPTY_OBJECT, DEFAULT_EXPR}` (both default `NULL_VAL`).
     - Reject duplicate `PASSING` variable names (`42601` / `42701`, matching PG 17: `"duplicate JSON_EXISTS/VALUE/QUERY PASSING variable name"`).

3. **Canonical Deparser (`src/parser/ast_format.cpp`)**:
   - Implement exact PostgreSQL syntax deparsing for `JSON_QUERY` (`JSON_EXISTS` / `JSON_VALUE` / `JSON_QUERY`), `JSON_OBJECT`, `JSON_ARRAY`, `JSON_PARSE`, `JSON_SCALAR`, `JSON_SERIALIZE`, `JSON_IS_PREDICATE`, and `FuncCallExpr::agg_order`.
   - Guarantees lossless round-trip for `DEFAULT`, `CHECK`, `GENERATED ALWAYS AS (...) STORED`, and expression/partial `CREATE INDEX`.

#### 5.2.2 Binder (`src/binder/bound_expr.hpp`, `src/binder/bind_json.cpp`)

Add `BoundExprKind::JSON_EXPR` and `BoundJsonExpr`:

```cpp
struct BoundJsonPassingArg {
  std::string name;
  std::unique_ptr<BoundExpr> expr;
  JsonFormatKind format = JsonFormatKind::DEFAULT;
};

struct BoundJsonExpr : BoundExpr {
  JsonQueryOp op = JsonQueryOp::VALUE;
  std::unique_ptr<BoundExpr> context_expr;
  JsonFormatKind context_format = JsonFormatKind::DEFAULT;
  std::unique_ptr<BoundExpr> path_expr;  // Always TypeId::JSONPATH
  std::vector<BoundJsonPassingArg> passing;
  JsonWrapperKind wrapper = JsonWrapperKind::NONE;
  JsonQuotesKind quotes = JsonQuotesKind::KEEP;
  JsonBehaviorKind on_empty = JsonBehaviorKind::NULL_VAL;
  std::unique_ptr<BoundExpr> on_empty_expr;  // Non-null iff on_empty == DEFAULT_EXPR
  JsonBehaviorKind on_error = JsonBehaviorKind::NULL_VAL;
  std::unique_ptr<BoundExpr> on_error_expr;  // Non-null iff on_error == DEFAULT_EXPR
};
```

**Binding rules (`src/binder/bind_json.cpp`)**:
- **`context_expr`**:
  - Accepts `JSONB`, or `TEXT` / `BYTEA` when `context_format == JsonFormatKind::JSON` (and bare string literal / `SQL_NULL` coerces to `JSONB`, matching PG's `'{"a":1}'` literal ergonomics!). Non-JSONB types without `FORMAT JSON` fail with `42804` (`DATATYPE_MISMATCH`).
- **`path_expr`** (PG 17-compatible superset — accepts string literals, `$n` params, and `JSONPATH`/`TEXT` expressions):
  - Binds with `expected_type = LogicalType{TypeId::JSONPATH}`:
    - Bare string literals (`'$.a'`) parse, canonicalize, and validate as `JSONPATH` at bind time, raising `42601` / `2201B` / `22023` / `22P05` immediately (100% compatible with every valid PG 17 query).
    - Prepared parameters (`$1`) are inferred as `TypeId::JSONPATH` (OID `4072`) and validated at bind/execution time via `Value::ParseFromText`.
    - `JSONPATH` columns/expressions pass through directly; general `TEXT` expressions are coerced via explicit `BoundCastExpr(..., LogicalType{TypeId::JSONPATH})` so runtime syntax validation runs before `EvalJsonExpr` (invalid runtime path text raises `42601` / `2201B` / `22023` rather than being swallowed by `ON ERROR`).
    - Non-`JSONPATH`, non-`TEXT`, non-`SQL_NULL` types fail at bind time with `SqlState::DATATYPE_MISMATCH` (`42804`).
- **`passing`**:
  - Each `PASSING` arg binds cleanly; if `format == JsonFormatKind::JSON`, accepts `JSONB`/`TEXT`/`BYTEA`; otherwise accepts any SQL type supported by `ValueToJsonbBinary` (rejecting `JSONPATH` with `0A000`/`42804`).
- **`returning_type` & `DEFAULT <expr>` coercion**:
  - `EXISTS`: `return_type = BOOLEAN`.
  - `VALUE`: default `TEXT`; accepts scalar SQL types (`BOOLEAN`, `INT4`, `INT8`, `FLOAT8`, `NUMERIC`, `TEXT`, `BYTEA`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `INTERVAL`, `UUID`, `JSONB`, `JSONPATH`); rejects `ARRAY`/`STRUCT` (`42804`).
  - `QUERY`: default `JSONB`; accepts `JSONB`, `TEXT`, `BYTEA`, and SQL scalar/array/struct types. If `on_empty`/`on_error` is `EMPTY_ARRAY` or `EMPTY_OBJECT`, validates target type can accept `[]`/`{}` (`JSONB`, `TEXT`, `BYTEA`, or `ARRAY` for `EMPTY_ARRAY`, or `STRUCT` for `EMPTY_OBJECT`; otherwise `42804`).
  - `OMIT QUOTES` on `JSON_QUERY`: PG 17 rejects `OMIT QUOTES` when `returning_type` is `JSONB` (only valid on character/bytea outputs or wait — in PG 17, `QUOTES` is only allowed when returning a character string type or `bytea`? Actually PG 17 throws `"cannot specify QUOTES behavior for RETURNING jsonb"` with `42601`! Enforce that exact check!).
  - `on_empty_expr` and `on_error_expr`: bound with `expected_type = return_type` and explicitly coerced via `EnsureCast(..., return_type)` (rejecting uncoercible default expressions at bind time with `42804`!).
- **Visitor / Utilities Coverage**:
  - Register `BoundExprKind::JSON_EXPR` across `bound_expr_visitor.hpp` (`ForEachChildExpr` / `TransformChildExpr`), `bound_expr_utils.cpp` (`BoundExprEquals`, `HashBoundExpr`), `constant_folding.cpp`, `expr_properties.cpp`, `expr_immutability.cpp`, `predicate_implication.cpp`, `physical_expr_lowering.cpp`, and `plan/explain.cpp`.

#### 5.2.3 Immutability, Constant Folding, GIN Pushdown & CBO

1. **Immutability (`src/binder/expr_immutability.cpp`)**:
   - `JSON_EXISTS` / `JSON_VALUE` / `JSON_QUERY` are **IMMUTABLE** (allowed in `GENERATED ALWAYS AS (...) STORED`, expression B-Tree indexes, and partial indexes!) **except** when timezone-dependent:
     - `return_type` is `TIMESTAMPTZ` (or composite/array containing `TIMESTAMPTZ`), OR
     - any `PASSING` arg has `TIMESTAMPTZ` (or composite/array containing `TIMESTAMPTZ`), OR
     - `path_expr` is a constant `JSONPATH` containing `.datetime()` (or non-constant path expression that could invoke `.datetime()` -> conservatively require constant path without `.datetime()` for immutability, matching PostgreSQL 17's `jsonpath` immutability checks!).
   - `JSON_OBJECT`, `JSON_ARRAY`, `JSON_SCALAR`, `JSON_SERIALIZE`, `JSON(...)`: IMMUTABLE unless an input argument is `TIMESTAMPTZ` (or contains `TIMESTAMPTZ`) converted to JSONB text (checked directly in `expr_immutability.cpp`!).
2. **Constant Folding (`src/optimizer/rewrites/constant_folding.cpp` & `expr_properties.cpp`)**:
   - `MayRaiseRuntimeError` returns `true` for `BoundJsonExpr` whenever:
     - `on_error == JsonBehaviorKind::ERROR_VAL` or `on_empty == JsonBehaviorKind::ERROR_VAL`, OR
     - `context_expr->return_type.id != TypeId::JSONB` (text/bytea JSON parse can throw `22032`), OR
     - `path_expr` is non-constant or any child (`context_expr`, `passing`, `on_empty_expr`, `on_error_expr`) may raise a runtime error.
   - `FoldConstantExpr` folds `BoundJsonExpr` via `TryFoldViaExecutor` only when all children are constant and the expression is timezone-independent (`IMMUTABLE`), preserving fault safety inside `CASE` / `AND` / `OR`.
3. **Native GIN Pushdown & CBO for `JSON_EXISTS` (`physical_gin_candidates.cpp`, `selectivity_jsonb.cpp`, `predicate_implication.cpp`)**:
   - When a `WHERE` conjunct is `BoundJsonExpr(op = EXISTS)` targeting an indexed `JSONB` column/expression:
     - **Soundness conditions**:
       1. `context_expr` matches the GIN index's canonical key (with `context_expr->return_type.id == TypeId::JSONB`).
       2. `path_expr` is scan-invariant (constant or `$n` param).
       3. Every `PASSING` arg expression is scan-invariant (no local column ref, no volatile/subquery).
       4. `on_error` is `FALSE_VAL` (the default!) or `UNKNOWN_VAL` (in a `WHERE` filter, both `FALSE` and `NULL` reject the row — whereas `TRUE_VAL` on error MUST NOT prune rows, and `ERROR_VAL` requires `silent = false` error-parity fallback!).
     - Lower into `GinScanExpr` (`op = BinaryOp::JSON_PATH_EXISTS`, `default_silent = (on_error != ERROR_VAL)`)!
       - When `passing` is non-empty, synthesize a scan-invariant `PhysicalExpr` (using `__sql_json_object` / `BuildBinaryJsonbObject`) for `GinScanExpr::vars_expr` so `EvalGinScanExpr` builds `vars_jsonb` once per scan and feeds Stage 3's `ExtractJsonPathGinQueryPlan` identically to `jsonb_path_exists(doc, path, vars, silent)`!
     - `selectivity_jsonb.cpp`: extract `ExtractJsonPathCboProbes` for `BoundJsonExpr(op = EXISTS)` using the exact same `EstimateJsonPathSelectivity` routine as `@?` / `jsonb_path_exists`.
     - `predicate_implication.cpp`: `JSON_EXISTS(col, ...)` (when `col` is `JSONB`, strict NULL propagation) implies `col IS NOT NULL`.

#### 5.2.4 Execution (`src/plan/physical_expr.hpp`, `src/execution/expr/expr_eval_json.cpp`)

1. **`PhysicalJsonExpr`** mirrors `BoundJsonExpr` with `PhysicalExpr` children.
2. **`ExpressionState` Child Slot Layout** (`expr_state.cpp`):
   - Pre-allocates child `ExpressionState` slots in fixed order: `[0] context_expr`, `[1] path_expr`, `[2..2+P-1] passing[0..P-1]`, `[2+P] on_empty_expr` (nullable), `[2+P+1] on_error_expr` (nullable).
   - Reuses existing `ExpressionState::jsonpath_cache` (1-slot lock-free `JsonPathCompileCache`).
3. **Vectorized + Lazy Evaluation (`EvalJsonExpr` in `expr_eval_json.cpp`)**:
   - Step 1: Evaluate `context_expr`, `path_expr`, and `passing[0..P-1]` once for the chunk.
   - Step 2: For each row `r in [0, count)`:
     - If `context` or `path` is SQL `NULL`: set `out` row `r` to SQL `NULL`; continue (neither `on_empty_expr` nor `on_error_expr` triggers!).
     - Normalize `context` to Binary JSONB slice; if `context` is malformed JSON (`TEXT`/`BYTEA`), record outcome = `ERROR` (Wait: per PG 17, does malformed `TEXT FORMAT JSON` context trigger `ON ERROR` or abort? In PG 17, `context_item` parsing happens *before* `JsonExpr` path evaluation as a cast/parse — malformed `TEXT` context raises `22032` unconditionally, NOT caught by `ON ERROR`! Match PG 17!).
     - Compile/lookup `CompiledJsonPath` via `state->jsonpath_cache` (which keys on canonical `JSONPATH` text and handles `$n` parameter changes or row-varying `JSONPATH` columns seamlessly across chunks/rows).
     - Build `vars_jsonb` from `passing[0..P-1]` row `r` (when `passing` is non-empty; cache once per chunk when all `passing` vectors are `CONSTANT`!).
     - Execute Stage 3 evaluator with `JsonPathEvalOptions{vars_jsonb, silent = false, use_tz = true, tz = ctx->TimeZone(), is_cancelled, cancel_ctx}`:
       - **`EXISTS`**: call `EvalJsonPathExists` (with `silent = false` so errors surface explicitly to `on_error`!):
         - If OK: write `BOOL(res.value())`.
         - If error: if `IsHardError` (`QUERY_CANCELED`, `ADMIN_SHUTDOWN`), propagate immediately; otherwise apply `on_error`: `FALSE_VAL` -> `false`, `TRUE_VAL` -> `true`, `UNKNOWN_VAL` -> SQL `NULL`, `ERROR_VAL` -> return error status!
       - **`VALUE`**: call `EvalJsonPathQueryCore`, then `ConvertJsonValueResult`:
         - `VALUE` -> store value in `out[r]`.
         - `EMPTY` -> mark `r` in `empty_rows` (if `DEFAULT_EXPR`) or handle `NULL_VAL` / `ERROR_VAL` (`22035` `NO_SQL_JSON_ITEM`).
         - `ERROR` -> propagate cancellation immediately; otherwise mark `r` in `error_rows` (if `DEFAULT_EXPR`) or handle `NULL_VAL` / `ERROR_VAL` (rethrow original SQLSTATE!).
       - **`QUERY`**: call `EvalJsonPathQueryCore`, then `ConvertJsonQueryResult`:
         - `VALUE` -> store value in `out[r]`.
         - `EMPTY` -> handle `NULL_VAL`, `EMPTY_ARRAY` (`[]`), `EMPTY_OBJECT` (`{}`), `ERROR_VAL` (`22035`), or mark `r` in `empty_rows` for `DEFAULT_EXPR`.
         - `ERROR` -> propagate cancellation immediately; otherwise handle `NULL_VAL`, `EMPTY_ARRAY`, `EMPTY_OBJECT`, `ERROR_VAL`, or mark `r` in `error_rows` for `DEFAULT_EXPR`.
   - Step 3 (**Lazy `DEFAULT <expr>` evaluation**):
     - If `!empty_rows.empty()` and `on_empty == DEFAULT_EXPR`: slice `chunk` to `empty_rows` (using a compact `SelectionVector` / filtered sub-chunk, identical to `EvalCase`!), evaluate `on_empty_expr` **ONLY** on those rows, and scatter results into `out[empty_rows[i]]`!
     - If `!error_rows.empty()` and `on_error == DEFAULT_EXPR`: slice `chunk` to `error_rows`, evaluate `on_error_expr` **ONLY** on those rows, and scatter results into `out[error_rows[i]]`!

---

### 5.3 Pillar 3: SQL/JSON Constructors & `IS JSON` Hardening

#### 5.3.1 Constructors Architecture (`src/function/builtins/sql_json.cpp`)

Because constructors (`JSON_OBJECT`, `JSON_ARRAY`, `JSON(...)`, `JSON_SCALAR`, `JSON_SERIALIZE`) evaluate all their arguments eagerly (no lazy `DEFAULT` branches), their parser AST nodes (`ast::JsonObjectExpr`, `ast::JsonArrayExpr`, `ast::JsonParseExpr`, `ast::JsonScalarExpr`, `ast::JsonSerializeExpr`) preserve exact SQL syntax for `ast::FormatExpr` DDL/index persistence, and during Binding (`src/binder/bind_json.cpp`) lower cleanly to dedicated internal `ScalarFunction` descriptors in `src/function/builtins/sql_json.cpp` (`is_internal = true`), keeping `BoundExprKind` minimal:

| SQL Construct | Defaults | Key PG 17/18 Semantic Rules | Internal Builtin (`sql_json.cpp`) |
|---|---|---|---|
| `JSON_OBJECT(k1: v1, ...)` | `NULL ON NULL`, `WITHOUT UNIQUE KEYS`, `RETURNING JSONB` | - SQL `NULL` key raises `22004` (`NULL_VALUE_NOT_ALLOWED`).<br>- `ABSENT ON NULL` omits pairs where `val IS NULL`; `NULL ON NULL` emits `"k": null`.<br>- `WITH UNIQUE KEYS` rejects duplicate keys with `22030` (`DUPLICATE_JSON_OBJECT_KEY_VALUE`); `WITHOUT UNIQUE KEYS` uses last-wins.<br>- Empty `JSON_OBJECT()` returns `{}`.<br>- `FORMAT JSON` on `TEXT`/`BYTEA` values parses and embeds JSON instead of quoting.<br>- Keys are cast to `TEXT` (matching PG `key::text`). | `__sql_json_object` (takes packed metadata flags + alternating `k_i, v_i`; `is_strict = false` because `NULL` values are valid!) |
| `JSON_ARRAY(v1, v2, ...)` | **`ABSENT ON NULL`**, `RETURNING JSONB` | - **PG 17/SQL:2023 default is `ABSENT ON NULL`** (SQL `NULL` elements are omitted unless `NULL ON NULL` is written!).<br>- Empty `JSON_ARRAY()` returns `[]`.<br>- `FORMAT JSON` on `TEXT`/`BYTEA` elements parses and embeds raw JSON. | `__sql_json_array` (`is_strict = false`) |
| `JSON_ARRAY(SELECT ...)` | **`ABSENT ON NULL`**, `RETURNING JSONB` | - Subquery must return exactly 1 column (otherwise `42601` `SUBQUERY_RETURNS_TOO_MANY_COLUMNS`).<br>- Empty subquery returns `[]` (NOT SQL `NULL`, matching PG 17!).<br>- Reuses `SubqueryKind::JSON_ARRAY` in `bind_expr.cpp`, `subquery_extract.cpp`, `subquery_executor.cpp`, `explain.cpp` — supports both uncorrelated `InitPlan` and correlated `SubPlan`!<br>- `FORMAT JSON` parses `TEXT`/`BYTEA` rows as JSON; `RETURNING text|bytea` wraps the subquery in `BoundCastExpr` or serializes directly. | `SubqueryKind::JSON_ARRAY` |
| `JSON(expr [WITH UNIQUE KEYS])` | `WITHOUT UNIQUE KEYS`, `RETURNING JSONB` | - Strict on SQL `NULL` -> returns SQL `NULL`.<br>- Accepts `TEXT`, `BYTEA` (UTF-8 validated), or `JSONB`.<br>- `WITH UNIQUE KEYS` rejects duplicate object keys recursively with `22030`.<br>- Malformed JSON raises `22032` (`INVALID_JSON_TEXT`). | `__sql_json_parse` (`is_strict = true`) |
| `JSON_SCALAR(expr)` | `RETURNING JSONB` | - Strict on SQL `NULL` -> returns SQL `NULL` (NOT `'null'::jsonb`, matching PG 17!).<br>- Converts any supported SQL value via `ValueToJsonbBinary(val, tz)` (identical to `to_jsonb`, except `JSONB` input passes through and `JSONPATH` is rejected with `0A000`/`42804`). | `__sql_json_scalar` (`is_strict = true`) |
| `JSON_SERIALIZE(expr [FORMAT JSON] [RETURNING text\|bytea])` | `RETURNING TEXT` | - Strict on SQL `NULL` -> returns SQL `NULL`.<br>- Accepts `JSONB`, `TEXT`, or `BYTEA` (validating JSON text/UTF-8 bytes when `TEXT`/`BYTEA`), and outputs canonical JSON `TEXT` or UTF-8 `BYTEA`. | `__sql_json_serialize` (`is_strict = true`) |

*Note on `TIMESTAMPTZ` Immutability*: `FunctionVolatility` for `__sql_json_object`, `__sql_json_array`, `__sql_json_scalar` is `IMMUTABLE` on the descriptor, AND `expr_immutability.cpp` explicitly checks whether any value argument to `__sql_json_object` / `__sql_json_array` / `__sql_json_scalar` has `TIMESTAMPTZ` (recursively inside `ARRAY`/`STRUCT`) — rejecting TZ-dependent constructor expressions in `GENERATED STORED` / `CREATE INDEX` with `42P17` / `INVALID_OBJECT_DEFINITION`, while allowing non-TZ constructors like `JSON_OBJECT('id': id, 'name': name)` in generated columns and expression indexes!

*Note on `MayRaiseRuntimeError`*: `__sql_json_object`, `__sql_json_array`, `__sql_json_parse`, `__sql_json_serialize` can raise runtime errors (`22004` null key, `22030` duplicate key, `22032` invalid JSON text), so `MayRaiseRuntimeError` in `expr_properties.cpp` must conservatively return `true` for them (which it already does for `SCALAR_FUNC` except known-safe functions — verify during implementation!).

#### 5.3.2 `IS [NOT] JSON` Hardening

1. Replace the raw `FuncCallExpr("__is_json")` parser lowering in `parse_expr.cpp:2141` with `ast::JsonIsPredicateExpr` (`ExprKind::JSON_IS_PREDICATE`).
2. `ast::FormatExpr` deparses `ast::JsonIsPredicateExpr` to exact PostgreSQL SQL: `((<expr>) IS [NOT] JSON [VALUE|OBJECT|ARRAY|SCALAR] [WITH UNIQUE KEYS])`.
3. `Binder` binds `ast::JsonIsPredicateExpr` to `__is_json` (wrapping in `BoundBoolExpr(NOT)` when `is_not == true`).
4. Extend `ResolveIsJson` / `EvalIsJsonRow` (`src/function/builtins/jsonb.cpp`) to accept `TypeId::BYTEA` (validating UTF-8 + `ValidateJsonText`, returning `false` on invalid UTF-8 or invalid JSON — matching PG 17 where `'\\xff'::bytea IS JSON` returns `false`, not an error!).

---

### 5.4 Pillar 4: SQL/JSON Aggregates (`JSON_OBJECTAGG`, `JSON_ARRAYAGG`) & General Per-Aggregate `ORDER BY`

#### 5.4.1 General Per-Aggregate `ORDER BY` Across Parser, Binder, Optimizer, and Execution

This is a clean, permanent architectural upgrade to RockSQL's aggregation engine:

1. **Parser (`src/parser/ast.hpp`, `parse_expr.cpp`, `ast_format.cpp`)**:
   - Add `std::vector<OrderByItem> agg_order;` to `ast::FuncCallExpr`.
   - Remove the `agg_order` rejection at `parse_expr.cpp:1116` and parse `fc.agg_order` using existing `ParseSortByList` (supporting `ASC`/`DESC`/`NULLS FIRST`/`NULLS LAST`).
   - Update `ast_format.cpp` to emit `ORDER BY ...` inside `FuncCallExpr` arguments.
2. **Binder (`src/binder/bound_expr.hpp`, `bind_agg.cpp`)**:
   - Add `std::vector<BoundOrderByItem> order_by;` to `BoundAggExpr` (updating `CloneAgg`, `bound_expr_visitor.hpp`, `bound_expr_utils.cpp`, `CollectReferencedBindings`).
   - Bind each `OrderByItem` in the aggregate's input scope and enforce `item.expr->return_type.IsOrderable()` (automatically rejecting `ORDER BY jsonpath_col` with `SqlState::UNDEFINED_FUNCTION` `42883`!).
   - Reject `agg_order` on window functions (`OVER (...)`) cleanly with `0A000` (matching PostgreSQL's `aggregate ORDER BY is not supported with OVER` or wait: PG rejects `ORDER BY` inside window aggregate calls with `0A000`: `"aggregate ORDER BY is not implemented for window functions"`).
3. **Optimizer & Physical Plan (`src/plan/physical_expr.hpp`, `src/optimizer/`)**:
   - Add `std::vector<PhysicalOrderByItem> order_by;` to `PhysicalAggSpec` (updating `Clone`, `ForEachPhysicalNodeExpr` in `physical_expr_visitor.hpp`, `physical_expr_lowering.cpp`, `explain.cpp`).
   - Treat `!agg.order_by.empty()` identically to `agg.is_distinct` in parallel/pushdown eligibility checks:
     - `eager_aggregation.cpp`: skip pushdown when `agg_expr->is_distinct || !agg_expr->order_by.empty()`.
     - `cost_model_logical.cpp` / `cost_model_physical.cpp`: generalize `AggListHasDistinct` -> `AggListHasDistinctOrOrdered` so parallel partial-agg combining is disabled when any aggregate has `DISTINCT` or `ORDER BY`.
     - `physical_ordered_agg.cpp`: StreamAgg remains eligible when input is ordered by `GROUP BY` keys (StreamAgg handles per-aggregate `ORDER BY` locally per group!).
4. **Execution (`src/execution/operators/ordered_agg_tracker.{hpp,cpp}`, `hash_agg*.cpp`, `stream_agg.cpp`)**:
   - Add `const TimeZoneSpec* timezone = nullptr;` and `bool has_order_by = false;` to `AggregateExecSpec` (`src/function/aggregate_function.hpp`). Populate `spec.timezone = (exec_ctx_ != nullptr) ? exec_ctx_->TimeZone() : nullptr;` in both `HashAgg` and `StreamAgg`.
   - Update `HashAggSink::SupportsParallel()` (`hash_agg_distinct_operators.hpp`) to return `false` when `has_distinct_or_ordered_agg` is true (matching existing `is_distinct` behavior).
   - **Full `work_mem`-Bounded External Sort-Merge (`OrderedAggTracker`)**:
     - Introduce a dedicated `OrderedAggTracker` helper (`src/execution/operators/ordered_agg_tracker.{hpp,cpp}`, symmetric with `DistinctAggTracker` / `StreamAggDistinctTracker`) that bounds RAM under `work_mem` across **all three** execution shapes: ungrouped global aggregates (`num_group_cols == 0`), resident/skewed groups in grouped `HashAgg`, and single large groups in `PhysicalStreamAgg`.
     - **Compact Row Layout**: `[group_id: INT8, sort_key_0..S-1, seq_no: INT8, arg_0..A-1]` stored inside a `TupleDataCollection` tracked by the operator's `OperatorMemoryPool`. `seq_no` is a monotonic sequence counter per appended row, guaranteeing deterministic stable ordering on equal sort keys across both in-memory sorts and external K-way merges.
     - **Single-FD Multi-Run Spill**: Each `OrderedAggTracker` owns at most **one** shared `SpillStream` backing file (reusing `SortState`'s `SortRun{start_offset, end_offset, row_count}` + bounded-fan-in `kMaxMergeFanIn = 32` K-way merge pattern, zero per-group FD exhaustion!). Whenever `tracker.ShouldSpill()` triggers during `Consume` (ungrouped, grouped, or `StreamAgg`), `OrderedAggTracker` sorts `in_mem_tuples` by `(group_id ASC, sort_key_0..S-1 [ASC|DESC NULLS FIRST|LAST], seq_no ASC)`, writes one sorted run to the shared `SpillStream`, and resets `in_mem_tuples`.
     - **During `Consume` (`HashAggSink` / `StreamAgg`)**:
       - Evaluate `filter_expr` (if present); skip non-passing rows.
       - Evaluate `agg.args` and `agg.order_by` expressions; append `(group_id, sort_keys, seq_no++, args)` into slot `j`'s `OrderedAggTracker` (do **not** call `spec.func->update` yet).
       - In grouped `HashAgg`, when raw-tuple `sink_partitions` opens for new groups, each pending partition creates a fresh partition-local `OrderedAggTracker` during `LoadSingleHashAggPartition` while already-resident groups stay `work_mem`-bounded via the active `OrderedAggTracker`'s own spill runs!
     - **During Finalization (`HashAggSource` partition finalize / `StreamAgg` group boundary)**:
       - If no runs were spilled (fast in-memory path): sort `in_mem_tuples` once by `(group_id, sort_keys..., seq_no)` and stream rows in ascending `group_id` order into `spec.func->update(state[group_id])`.
       - If runs were spilled: flush any remaining `in_mem_tuples` as a final run and perform bounded-fan-in K-way merge over `(group_id, sort_keys..., seq_no)`, streaming directly into `spec.func->update(state[group_id])`.
       - If `spec.is_distinct` is ALSO set on the same aggregate (e.g., `array_agg(DISTINCT x ORDER BY x DESC)`), deduplicate consecutive merged rows with equal `(group_id, arg_0..A-1)` in O(1) memory (Binder enforces PostgreSQL's rule that `ORDER BY` sort expressions must appear in the `DISTINCT` argument list!).
       - Call `spec.func->finalize` per group and release/unlink the tracker's buffer and spill file immediately.
     - **Zero overhead for unordered aggregates**: When `order_by.empty()`, `HashAgg` and `StreamAgg` execute their existing fast vectorized `update_batch` and parallel `Combine` paths completely untouched!

#### 5.4.2 `JSON_ARRAYAGG` & `JSON_OBJECTAGG` (`src/function/builtins/agg_sql_json.cpp`)

1. **Parser & AST**:
   - `PgQuery__JsonArrayAgg` (`NODE_JSON_ARRAY_AGG`) -> `ast::JsonArrayAggExpr` (storing `arg_expr`, `arg_format`, `bool absent_on_null`, `std::vector<OrderByItem> agg_order`, `std::unique_ptr<Expr> agg_filter`, `std::optional<TypeName> returning_type`, `JsonFormatKind returning_format`). Reject `over != nullptr` with `0A000`.
   - `PgQuery__JsonObjectAgg` (`NODE_JSON_OBJECT_AGG`) -> `ast::JsonObjectAggExpr` (storing `key_expr`, `val_expr`, `val_format`, `bool absent_on_null`, `bool unique_keys`, `std::vector<OrderByItem> agg_order`, `std::unique_ptr<Expr> agg_filter`, `std::optional<TypeName> returning_type`, `JsonFormatKind returning_format`). Reject `over != nullptr` with `0A000`.
   - Deparse both cleanly in `ast::FormatExpr` (for `HAVING` / diagnostic formatting).
2. **Binder (`src/binder/bind_json.cpp`)**:
   - Bind `JSON_ARRAYAGG` to internal aggregate descriptors (`__sql_json_arrayagg` with flags encoded cleanly via `AggregateExecSpec` or 2-arg / 4-variant descriptors — specifically, encoding the 2 boolean options `absent_on_null` / `format_json` and `returning_type` directly via `AggregateExecSpec` or clean internal `AggregateFunction` variants avoids allocating hidden dummy columns!).
   - **Recommended clean design**: Add a small `uint32_t agg_flags = 0;` field on `BoundAggExpr`, `PhysicalAggSpec`, and `AggregateExecSpec` (bit 0 = `absent_on_null`, bit 1 = `unique_keys`, bit 2 = `val_format_json`), and register two clean internal aggregate descriptors in `src/function/builtins/agg_sql_json.cpp`:
     - `__sql_json_arrayagg` (`min_args = 1, max_args = 1`, `return_type` in `{JSONB, TEXT, BYTEA}`, `AggDynamicGrowthKind::UNBOUNDED_PER_ROW`)
     - `__sql_json_objectagg` (`min_args = 2, max_args = 2`, `return_type` in `{JSONB, TEXT, BYTEA}`, `AggDynamicGrowthKind::UNBOUNDED_PER_ROW`)
   - **Why `agg_flags` is superior**: Zero extra hidden argument expressions in `HashAgg`/`StreamAgg`, full spill serialization support (`Serialize`/`Deserialize` already receive `const AggregateExecSpec& spec`), exact `return_type` (`JSONB` / `TEXT` / `BYTEA`) already lives on `AggregateExecSpec::return_type`, and `EXPLAIN` renders clean `JSON_ARRAYAGG` / `JSON_OBJECTAGG` names!
3. **Exact PG 17 Semantics (`src/function/builtins/agg_sql_json.cpp`)**:
   - **`JSON_ARRAYAGG`**:
     - Default `absent_on_null = true` (matches PG 17: SQL `NULL` values are skipped unless `NULL ON NULL` is written!).
     - Empty group (0 input rows, or all rows skipped by `FILTER` or `ABSENT ON NULL`?):
       - **Exact PG 17 rule**:
         - 0 non-filtered rows -> returns SQL `NULL`!
         - If rows entered the aggregate, and `ABSENT ON NULL` skipped all of them -> wait: in PostgreSQL 17, `SELECT JSON_ARRAYAGG(x ABSENT ON NULL) FROM (VALUES (NULL::int)) t(x)` returns **`NULL`** (SQL `NULL`!), whereas `SELECT JSON_ARRAYAGG(x NULL ON NULL) FROM (VALUES (NULL::int)) t(x)` returns `[null]`! Because PG 17's `jsonb_agg_strict_transfn` is strict on NULL input, so the transition state stays uninitialized (`NULL`) if every input row was NULL! Tracking `bool has_any = false;` (set `true` only when an element is actually appended) matches PG 17 identically!
     - `val_format_json`: parses `TEXT`/`BYTEA` as JSON via `ParseTextToBinary(..., false)` and embeds raw JSON; `JSONB` embeds directly.
     - `Finalize`: returns SQL `NULL` if `!has_any`; otherwise packs Binary JSONB array and converts via `ConvertBinaryJsonbToReturning(bin, spec.return_type)`.
   - **`JSON_OBJECTAGG`**:
     - Default `absent_on_null = false` (`NULL ON NULL`), `unique_keys = false` (`WITHOUT UNIQUE KEYS`).
     - SQL `NULL` key -> always raises `SqlState::NULL_VALUE_NOT_ALLOWED` (`22004`) (even when `ABSENT ON NULL` is set AND value is NULL! Check PG 17: in PG 17 `JSON_OBJECTAGG(NULL : NULL ABSENT ON NULL)` STILL rejects NULL key with `22004`! Validate key non-null BEFORE skipping NULL value!).
     - When `absent_on_null == true` and value is SQL `NULL`: skip entry (leave `has_any` unchanged).
     - When `unique_keys == true`: reject duplicate keys with `SqlState::DUPLICATE_JSON_OBJECT_KEY_VALUE` (`22030`) in `Finalize` (and `Combine` / `Update` using a sorted/hashed check so parallel combine across workers also catches cross-worker duplicates!).
     - Empty group (no entries appended): returns SQL `NULL` (matches PG 17!).
     - `Finalize`: packs via `BuildBinaryJsonbObject(entries, unique_keys)` and converts via `ConvertBinaryJsonbToReturning(bin, spec.return_type)`.

---

### 5.5 Verification & Test Strategy

1. **Unit Tests (`tests/unit/sql_json_test.cpp`, `tests/unit/jsonpath_test.cpp`)**:
   - `sql_json_convert`: exhaustive matrix for `JSON_VALUE` (singleton scalar, `null` -> SQL `NULL`, empty, multi-item `22034`, container `2203F`, cast error `ON ERROR`) and `JSON_QUERY` (`NONE` / `CONDITIONAL` / `UNCONDITIONAL` wrapper × 0/1/N items × scalar/object/array/`null` × `KEEP`/`OMIT QUOTES` × `JSONB`/`TEXT`/`BYTEA`/`INT4[]`).
   - `ParseTextToBinary(..., unique_keys=true)` & `BuildBinaryJsonbObject(..., unique_keys=true)` duplicate key (`22030`) and malformed UTF-8 `BYTEA` (`22P05`/`22021`).
   - `ast::FormatExpr` lossless round-trip for ALL Part 4A AST nodes (`JSON_EXISTS`, `JSON_VALUE`, `JSON_QUERY`, `JSON_OBJECT`, `JSON_ARRAY`, `JSON(...)`, `JSON_SCALAR`, `JSON_SERIALIZE`, `IS [NOT] JSON`, and aggregate `ORDER BY`).
   - Update `tests/unit/function_registry_test.cpp` expected counts for the new internal scalar/aggregate descriptors.
2. **SQL Integration Tests (`tests/integration/sql_json_test.cpp`)**:
   - `JSON_EXISTS`, `JSON_VALUE`, `JSON_QUERY` full PG 17 matrix: `PASSING` (constants, columns, `$1` params, `FORMAT JSON`), `RETURNING` all scalar/composite/array types, `WRAPPER`, `QUOTES`, all `ON EMPTY` / `ON ERROR` behaviors.
   - **Lazy `DEFAULT <expr>` verification**: `DEFAULT (1/0) ON EMPTY` and `DEFAULT (1/0) ON ERROR` must NOT throw when untaken, and MUST throw `22012` when taken; mixed chunks where half the rows trigger `DEFAULT` and half do not!
   - **DDL / Index / Immutability / Views**: `CREATE TABLE` with `GENERATED ALWAYS AS (JSON_VALUE(...)) STORED`, `CHECK (doc IS JSON WITH UNIQUE KEYS)`, `CHECK (JSON_EXISTS(doc, '$.id'))`, `DEFAULT JSON_OBJECT('v': 1)`, expression B-Tree index on `JSON_VALUE`, partial index with `IS JSON`, rejection (`42P17`) of `TIMESTAMPTZ` / `.datetime()` in generated/index expressions, and `CREATE VIEW` round-trip over all Part 4A constructs.
   - **Constructors**: `JSON_OBJECT`, `JSON_ARRAY` (value & correlated/uncorrelated `SELECT` subquery), `JSON(...)`, `JSON_SCALAR`, `JSON_SERIALIZE`, `FORMAT JSON`, `IS JSON` on `TEXT`/`JSONB`/`BYTEA`.
   - **Aggregates & General `ORDER BY`**: `JSON_ARRAYAGG` & `JSON_OBJECTAGG` with `ORDER BY` (ASC/DESC/NULLS FIRST/LAST), `FILTER (WHERE ...)`, `ABSENT/NULL ON NULL`, `WITH/WITHOUT UNIQUE KEYS` (`22030`), `NULL` key (`22004`), empty groups (`NULL`), `GROUP BY` spill (`work_mem` constrained), `StreamAgg` (index-ordered groups), `TIMESTAMPTZ` under `SET TimeZone`, `ORDER BY` on `array_agg`/`string_agg`/`jsonb_agg`, and rejection of `ORDER BY jsonpath` (`42883`) and `OVER (...)` (`0A000`).
   - **GIN Pushdown & CBO**: `WHERE JSON_EXISTS(doc, ...)` (with and without `PASSING`, on both `jsonb_ops` and `jsonb_path_ops`), `EXPLAIN` verifying `GinIndexScan` on rare paths vs `SeqScan` on common paths, and `ERROR ON ERROR` / `TRUE ON ERROR` safe fallback parity!
3. **Live Wire E2E (`tests/e2e/test_sql_json.py`)**:
   - End-to-end `psycopg3` tests over PG v3 wire protocol: prepared statements with `$1` `PASSING` & `JSONPATH` params, `JSON_VALUE`/`JSON_QUERY`/`JSON_EXISTS`, constructors, `JSON_ARRAYAGG(... ORDER BY ...)`, `JSON_OBJECTAGG(... WITH UNIQUE KEYS)` SQLSTATE `22030`, `CHECK (doc IS JSON)` / `GENERATED STORED` / GIN index queries.
4. **Sanitizers & Firewall**:
   - Full Release build (`0` `src/` warnings), full CTest + `AsioServerTest`, ASan+UBSan (`build-asan/`), and `python3 scripts/check_layer_deps.py` (`0` errors, `0` cycles, all new/touched TUs `<= 2,500` LOC).

---

## 6. What Is Left to the Builder

- Exact bit positions of `agg_flags` and internal argument layout of `__sql_json_object` / `__sql_json_array` (e.g., passing a bitmask constant as arg 0 or per-element format bitset for `FORMAT JSON` elements).
- Internal merge-pass batching size inside `OrderedAggTracker` (`src/execution/operators/ordered_agg_tracker.{hpp,cpp}`), provided single-FD multi-run spilling, `work_mem` accounting via `OperatorMemoryPool`, and deterministic `(group_id, sort_keys..., seq_no)` ordering are preserved across ungrouped `HashAgg`, grouped `HashAgg`, and `StreamAgg`.
- Exact file/test helper organization within the specified TU boundaries (`<= 2,500` LOC per `.cpp`).
