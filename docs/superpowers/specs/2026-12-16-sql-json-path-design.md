# Stage 3 Design: PostgreSQL-Compatible SQL/JSON Path Engine, First-Class `jsonpath` Type, and GIN Pushdown

**Date**: 2026-12-16
**Status**: Ready for Approval (Builder Check Passed)
**Scope**: Stage 3 of RockSQL's 5-Stage SQL Document Database Roadmap

---

## 1. Intent & Context

RockSQL is building full PostgreSQL-compatible SQL document database capabilities on top of its existing MVCC/SSI row store, vectorized execution engine, and 19-module acyclic C++20 architecture:

1. **Stage 1 (Complete)**: JSONB language foundation & Zero-DOM binary mutation kernel (`jsonb_patch.cpp`, `TableFunction` `WITH ORDINALITY` & `coldeflist`, JSONB subscripting & batched DML assignment, spillable `jsonb_agg`/`jsonb_object_agg`, `IS JSON`).
2. **Stage 2 (Complete)**: Document indexing & CBO (Part 2A: `GENERATED ALWAYS AS ... STORED`, expression & partial B-Tree indexes, expression/partial `ANALYZE` stats; Part 2B: inline transactional `USING gin` with `jsonb_ops`/`jsonb_path_ops`, streaming Leapfrog/Zig-Zag `Seek()` via `PhysicalGinIndexScan`, off-snapshot `JsonbColumnStats` CBO).
3. **Stage 3 (This Design)**: **SQL/JSON Path Engine** — first-class `TypeId::JSONPATH` (OID `4072`), full PostgreSQL 16/17 `lax`/`strict` JSONPath parser + zero-DOM evaluator + compiled path caching, `@?` / `@@` operators, all 10 `jsonb_path_*` / `jsonb_path_*_tz` functions, native GIN pushdown (`jsonb_ops` + `jsonb_path_ops`) & JSONB CBO selectivity, and a Stage-4-ready result protocol.
4. **Stage 4 (Next)**: PostgreSQL 17/18 Standard SQL/JSON (`JSON_TABLE`, `JSON_VALUE`, `JSON_QUERY`, `JSON_EXISTS`, `JSON_OBJECT`, `JSON_ARRAY`, `JSON_SCALAR`, `JSON_SERIALIZE`) built directly on Stage 3's compiled JSONPath engine.
5. **Stage 5 (Planned)**: Large-document out-of-line storage separation (BlobDB / TOAST-style storage).

### Why Design Stage 3 as a Self-Contained, Stage-4-Ready Engine?

- **No third-party C++ JSONPath library matches ISO SQL/JSON**: External C++ JSONPath libraries (e.g., `jsoncons`) target RFC 9535 / Goessner JSONPath rather than ISO SQL/JSON (`lax`/`strict` modes, SQL 3VL predicates, `.**{m to n}`, `last`, `$var`, 14+ PG item methods, exact `2203*` SQLSTATEs), require decoding into a third-party DOM (violating RockSQL's Zero-DOM architecture and `nlohmann-json` firewall), and cannot expose an inspectable IR for GIN term extraction. `libpg-query` parses SQL statements only and does not export PostgreSQL's internal `jsonpath_scan`/`jsonpath_gram`.
- **Zero new external dependencies**: Stage 3 adds **zero** entries to `vcpkg.json`. It reuses `re2` through RockSQL's existing `CompiledPosixRegex` Pimpl (`src/common/base/text_utils.cpp`), RockSQL's existing `Decimal`/`Numeric` and `Date`/`Timestamp`/`Timestamptz`/`TimeZoneSpec` primitives (`src/common/types/`), RockSQL's Zero-DOM Binary JSONB views (`src/common/types/jsonb_utils.hpp`), and Stage 2B's `GinQueryNode` + `PhysicalGinIndexScan` + `JsonbColumnStats`.
- **Clean foundation for Stage 4**: Designing Stage 3's evaluator to distinguish `FOUND` / `EMPTY` / `STRUCTURAL_ERROR` (with structured `JsonPathItem` slices and SQLSTATE payloads) allows Stage 4's `JSON_VALUE`, `JSON_QUERY`, `JSON_EXISTS`, and `JSON_TABLE` (`ON EMPTY`, `ON ERROR`, `WRAPPER`, `NESTED PATH`) to invoke Stage 3's evaluator directly with zero rework.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals

1. **First-Class Non-Orderable `TypeId::JSONPATH` (PG OID `4072` / `_jsonpath` `4073`)**:
   - Store validated canonical PG JSONPath text in `Value`, `Vector`, `RowCodec`, `pg_type`, `COPY`, and PG v3 wire text format, while enforcing PostgreSQL's non-orderable/non-hashable semantics via recursive `LogicalType::IsOrderable()` and `LogicalType::IsHashable()` across Binder, DDL, Aggregates, `StatsAnalyzer`, and Columnar ZoneMaps.
   - Fix the two latent varlen tuple-packing bugs discovered during recon (`src/runtime/row_layout_codec.cpp:371-375` and `src/execution/operators/merge_join.cpp:66-71`) to use generic `ReadVectorVarLen`.
2. **Complete PostgreSQL 16/17 SQL/JSON Path Language (Zero-DOM Compiled IR + Evaluator)**:
   - Hand-written pure C++20 Lexer + Recursive-Descent/Pratt Parser producing an immutable, compact arena-backed `CompiledJsonPath` IR and canonical PG text formatting (`jsonpath_out`).
   - Full `lax` (default) and `strict` mode semantics, `$`, `@`, `$var`, `.key` / `."quoted"`, `.*`, `[*]` / `[expr, expr to expr, ...]`, `last`, `.**` / `.**{m}` / `.**{m to n}` / `.**{m to last}`, filter `? (...)`, SQL 3VL (`&&`, `||`, `!`, `==`, `!=`/`<>`, `<`, `<=`, `>`, `>=`, `exists(...)`, `starts with`, `like_regex ... [flag "..."]`, `is unknown`), arithmetic (`+`, `-`, `*`, `/`, `%`, unary `+`/`-`), and all PG 16/17 item methods (`.type()`, `.size()`, `.double()`, `.ceiling()`, `.floor()`, `.abs()`, `.keyvalue()`, `.datetime([template])`, `.string()`, `.bigint()`, `.integer()`, `.number()`, `.boolean()`, `.decimal([p, s])`).
   - Direct Zero-DOM evaluation over Binary JSONB slices with bounded intermediate memory/item caps, Stage-4-ready result protocol (`FOUND` / `EMPTY` / `ERROR`), and exact PostgreSQL `2203*` SQLSTATEs.
3. **Full Operator & Function Surface + Cross-Chunk Compiled Path Caching**:
   - Operators `jsonb @? jsonpath -> boolean` (`BinaryOp::JSON_PATH_EXISTS`) and `jsonb @@ jsonpath -> boolean` (`BinaryOp::JSON_PATH_MATCH`).
   - All 10 functions: `jsonb_path_exists[_tz]`, `jsonb_path_match[_tz]`, `jsonb_path_query[_tz]` (`TableFunction` with implicit `LATERAL` + `WITH ORDINALITY`), `jsonb_path_query_array[_tz]`, `jsonb_path_query_first[_tz]`.
   - Zero-lock, zero-`thread_local`, per-expression `ExpressionState` compiled-path caching across chunks for both `@?`/`@@` and all `jsonb_path_*` scalar functions, plus per-state caching for `TableFunction` (`LATERAL`).
4. **Native GIN Pushdown (`jsonb_ops` + `jsonb_path_ops`) & JSONB CBO Integration**:
   - Extract sound (zero-false-negative) `GinQueryNode` term trees from `@?`, `@@`, `jsonb_path_exists`, and `jsonb_path_match` (supporting 2–4 args including scan-invariant `$1` `path` and `vars`, and both `jsonb_ops` and `jsonb_path_ops`).
   - Extend `selectivity_jsonb.cpp` + `selectivity_extended.cpp` (`SCALAR_FUNC` selectivity hook) to estimate `@?`/`@@`/`jsonb_path_exists`/`jsonb_path_match` selectivity using Stage 2B's `ColumnStats::jsonb_stats`.

### Non-Goals

- **No Stage 4 SQL/JSON syntax**: `JSON_TABLE`, `JSON_VALUE`, `JSON_QUERY`, `JSON_EXISTS`, `JSON_OBJECT`, `JSON_ARRAY`, `JSON_SCALAR`, `JSON_SERIALIZE`, `JSON_OBJECTAGG`, `JSON_ARRAYAGG` remain in Stage 4 (Stage 3 provides their underlying compiled path engine and result protocol).
- **No `TypeId::JSON` (OID 114)** or `json_path_*` functions (consistent with Stage 1's decision to keep `JSONB` as RockSQL's sole native document type).
- **No PostgreSQL `TIME` / `TIMETZ` SQL types**: RockSQL has `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, and `INTERVAL` (no standalone `TIME`/`TIMETZ` `TypeId`). Inside `.datetime()`, standalone ISO time strings or time-only templates (e.g. `HH24:MI:SS` without date fields) are handled internally as a private `JsonPathTime` / `JsonPathTimeTz` comparison/datetime item kind (or rejected cleanly with `0A000` only if converted to a nonexistent SQL type) — exact handling specified in §5.3.4.
- **No `jsonpath` B-Tree/Hash/GIN operator classes**: Matches PostgreSQL (`jsonpath` has no default `=`, `<`, `ORDER BY`, `GROUP BY`, `DISTINCT`, PK, or `UNIQUE` support).
- **No `to_timestamp` / `to_date` SQL builtin exposure** unless desired later: Stage 3 places the shared PG datetime template parser in `src/common/types/datetime_format.{hpp,cpp}` so `.datetime(template)` works natively and future `to_timestamp`/`to_date` builtins can reuse it directly.

### Anti-Goals

- **Zero new third-party dependencies** in `vcpkg.json` and zero `<re2/...>` leaks outside `src/common/base/text_utils.cpp` (Rule 2ab).
- **Zero full-document DOM decoding**: Evaluating `doc @? '$.a.b ? (@ > 10)'` on a 50 KiB JSONB document must inspect only the traversed slices via `BinaryObjectView` / `BinaryArrayView`, never calling `DecodeBinaryToNode` on the full document.
- **Zero false negatives in GIN pushdown**: Any path construct that could match via type coercion, arithmetic, negation, `lax` missing-key auto-false vs `strict` error, unknown variable, or dynamic index must conservatively omit that branch from `AND` or degrade `OR` to `FULL_SCAN_REQUIRED`, while **always** retaining the full original predicate in `residual_filter`.
- **Zero compile-firewall regressions**: `python3 scripts/check_layer_deps.py` must pass with 0 errors, 0 cycles, 0 new `thread_local`, 0 `dynamic_cast`, and every newly created `.cpp` TU `<= 2,500` LOC (recommended `<= 1,500` LOC per file).
- **Zero unbounded memory or CPU traps**: `.**` recursive descent, large Cartesian filter cross-products, and pathological regexes must be bounded by deterministic depth/item/RE2 DFA limits and cooperative cancellation checks.

---

## 3. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
|---|---|---|---|
| **1. First-Class `TypeId::JSONPATH` + Self-Contained Zero-DOM Compiled IR + Stage-4 Protocol + Native GIN Pushdown & CBO** | Add `TypeId::JSONPATH` (OID `4072`) with recursive `IsOrderable()`/`IsHashable()`, pure C++20 Lexer/Parser/IR/Zero-DOM Evaluator reusing `CompiledPosixRegex` (RE2) and `common/types` datetime/numeric primitives, `ExpressionState` compiled-path caching, full 10 functions + `@?`/`@@`, and `jsonb_ops`+`jsonb_path_ops` GIN pushdown + CBO. | Touches ~7 modules cleanly with zero new third-party deps; delivers exact PG 16/17 semantics, fast GIN-accelerated JSONPath queries, and a direct Stage 4 foundation with zero rework. | **Selected** |
| **2. `TEXT`-Aliased `jsonpath` + Direct AST Tree-Walk (No GIN Pushdown)** | Fold `::jsonpath` to validated `TEXT`, skip `TypeId::JSONPATH`, evaluate AST per row with no GIN pushdown. | Smaller initial diff; breaks `pg_typeof`/table column typing/`jsonb @? text` strictness, leaves JSONPath queries unindexed, and forces rework before Stage 4. | Rejected |
| **3. Merge Stage 3 (JSONPath) + Stage 4 (`JSON_TABLE`/`JSON_VALUE`/`JSON_QUERY`/`JSON_EXISTS`) into One Stage** | Design and implement both the JSONPath engine and all PG 17/18 SQL/JSON syntax constructs in one pass. | Excessive blast radius (20+ new parser/binder/execution nodes + new `JSON_TABLE` operator simultaneously); harder verification and review. | Rejected |

---

## 4. Constraints & Codebase Invariants

1. **Binary JSONB Format (`src/common/types/jsonb_utils.hpp`, `jsonb_internal.hpp`)**:
   - Self-contained slices with leading tag byte (`0x01` `kNull`, `0x02` `kString`, `0x03` `kNumber`, `0x04` `kBoolFalse`, `0x05` `kBoolTrue`, `0x06` `kArray`, `0x07` `kObject`) and container-relative `uint32_t` LE end offsets.
   - Object keys deduplicated and sorted by `PgJsonbKeyLess` (`(len, memcmp)`), allowing $O(\log K)$ binary search on every `.key` step via `BinaryGetField`.
   - `kMaxNestingDepth = 256`; embedded NUL `\u0000` forbidden (`22P05`).
2. **4-Tier `src/common/` Leaf DAG (`scripts/check_layer_deps.py`)**:
   - `common/base -> common/types -> common/obs -> common/vector`; zero outgoing dependencies from `common/` to `runtime/`, `storage/`, `function/`, `parser/`, etc.
   - `<re2/...>` strictly confined to `common/base/text_utils.cpp` (Rule 2ab).
   - `<simdjson.h>` strictly confined to `common/types/jsonb_codec.cpp` (Rule 2ab).
   - `common/types/jsonb_internal.hpp` is private to Rule 2ac's allowlist (`common/types/jsonb_(?:codec|gin|key_codec|ops|patch)\.cpp`) — we will extend that regex cleanly to include `jsonpath_(?:eval|gin)\.cpp` (or expose read-only `BinaryObjectView` / `BinaryArrayView` iteration helpers in `jsonb_utils.hpp`; see §5.2).
3. **`sizeof(LogicalType) == 24`**: Enforced by `tests/unit/vector_type_test.cpp:29`; adding `TypeId::JSONPATH = 18` preserves the exact 24-byte layout.
4. **Canonical `TypeId::JSONPATH` Storage Format**: `Value` / `Vector` / `RowCodec` store **validated canonical PostgreSQL JSONPath text** (NOT versioned binary opcodes). This guarantees permanent on-disk compatibility in `cf_data` across future Stage 4/5 IR extensions and zero-copy PG wire text output, while `CompiledJsonPath` is materialized once per expression via `ExpressionState` (or `TableFunc` state).

---

## 5. Detailed Technical Design

### 5.1 Pillar 1: First-Class Non-Orderable `TypeId::JSONPATH` (OID `4072`) & Recursive Orderability

#### 5.1.1 Type Metadata (`src/common/types/type.{hpp,cpp}`)
- Add `TypeId::JSONPATH` (`= 18`) to `enum class TypeId : uint8_t`.
- Update `LogicalType::IsVarLenBytes()` to include `TypeId::JSONPATH` (`TEXT | BYTEA | JSONB | VECTOR | JSONPATH`).
- Add `kJsonpathPgOid = 4072` (`"jsonpath"`) and `kJsonpathArrayPgOid = 4073` (`"_jsonpath"`), `DefaultTypeWidthBytes` -> `32`, `Name()` -> `"JSONPATH"`.
- Add two recursive capability methods on `LogicalType` (single source of truth across Binder, DDL, Aggregates, Stats, and Columnar):
  ```cpp
  // True iff values of this type support total ordering (`<`, `ORDER BY`,
  // B-Tree indexes, `MIN`/`MAX`, ZoneMaps). Recurses into `ARRAY` and `STRUCT`.
  [[nodiscard]] bool IsOrderable() const noexcept;

  // True iff values of this type support equality & hashing (`=`, `GROUP BY`,
  // `DISTINCT`, `UNION`/`INTERSECT`/`EXCEPT`, `IN`, HashJoin).
  [[nodiscard]] bool IsHashable() const noexcept;
  ```
  - For `TypeId::JSONPATH`: both return `false`.
  - For `TypeId::ARRAY`: delegates to `ArrayElemType().IsOrderable()` / `IsHashable()`.
  - For `TypeId::STRUCT`: returns `true` iff every field satisfies `IsOrderable()` / `IsHashable()`.
  - For all other concrete types (including `JSONB` and `VECTOR`, which already have MemComparable B-Tree/comparison support in RockSQL): returns `true`.
- `CommonSuperType`: `JSONPATH` unifies only with `JSONPATH` or `SQL_NULL` (never silently with `TEXT`).
- `IsAssignmentCoercible`: `JSONPATH -> TEXT` is allowed (`dst.id == TypeId::TEXT`); `TEXT -> JSONPATH` requires explicit cast (`'$.a'::jsonpath` or `CAST(col AS jsonpath)`), while bare string literals (`BoundConstantExpr` of `SQL_NULL` or untyped `TEXT` literal from `A_Const`) coerce in contextual positions such as `@?`/`@@`/`jsonb_path_*` parameters just like PostgreSQL's `unknown` literal resolution!

#### 5.1.2 Value, Vector, Codec & Latent Varlen Fixes
- **`Value` (`src/common/types/value.{hpp,cpp}`)**:
  - Uses existing `std::string` variant arm; add `Value::MakeJsonpath(std::string canonical_text)` and `Value::GetJsonpath() const`.
  - `Value::ParseFromText(LogicalType{TypeId::JSONPATH}, raw, tz)`: invokes `jsonpath::ParseAndCanonicalize(raw)`, rejecting malformed syntax with `SqlState::SYNTAX_ERROR` (`42601`) and embedded `\u0000` with `SqlState::UNTRANSLATABLE_CHARACTER` (`22P05`), and storing canonical PG JSONPath text.
  - `Value::ToPgText`: returns stored canonical text verbatim.
  - `Value::CastTo`: allows `TEXT <-> JSONPATH` only (`JSONPATH` to/from other types fails with `FEATURE_NOT_SUPPORTED` / `CANNOT_COERCE`).
  - `ValueToJsonbNode` (`jsonb_ops.cpp`): encodes `JSONPATH` as a JSON string (`JsonbNode::MakeString(val.GetJsonpath())`), matching PostgreSQL's `to_jsonb('$.a'::jsonpath) -> "$.a"`.
  - `ConvertJsonbSliceToValue` (`jsonb_patch.cpp`): converts JSON string slices to `JSONPATH` via `ParseFromText`; rejects non-string JSON slices with `2203G` (`SQL_JSON_ITEM_CANNOT_BE_CAST_TO_TARGET_TYPE`).
- **`Vector` & `TypeTraits` (`src/common/vector/`)**:
  - Add `TypeTraits<TypeId::JSONPATH>` (mirroring `JSONB`: `kIsVarLenBytes = true`, `VectorStorageType = std::string_view`, `ValueType = std::string`) and `VisitType` case.
  - Add `Vector::GetJsonpath(size_t)` and `Vector::SetJsonpath(size_t, std::string_view)`.
- **Latent Varlen Bug Fixes**:
  - Fix `PackVectorTupleToBuffer` Pass 1 (`src/runtime/row_layout_codec.cpp:371-375`) and `EstimateRightRowBytes` (`src/execution/operators/merge_join.cpp:66-71`) to use `ReadVectorVarLen` / generic `IsVarLenBytes()` instead of cascading `TEXT ? ... : BYTEA ? ... : GetJsonb(...)`.
- **Storage, Row/Key Codecs, Catalog, Wire, Columnar, & ANALYZE**:
  - `composite_codec.cpp`: add `TypeId::JSONPATH` to `AppendCellPayload` / `DecodeCellPayload` (same length-prefixed varlen encoding as `JSONB`).
  - `tuple_utils.cpp`: add `case TypeId::JSONPATH: vec->SetJsonpath(dst_row, cell);` in `DecodeRowCellToVector`.
  - `execution/operators/update.cpp`: add `case TypeId::JSONPATH:` to `AppendRawBytes`.
  - `key_codec.cpp`: explicitly reject `TypeId::JSONPATH` (unreachable via Binder/DDL guards; defensive `INTERNAL_ERROR` if ever reached).
  - `catalog_codec.cpp`: add `TypeId::JSONPATH` to `IsValidPersistedTypeId` (`WriteStatValuePb`/`ReadStatValuePb` unreachable since `ANALYZE` skips value summaries, handled defensively).
  - `pg_catalog/pg_live_catalog_tables.cpp` & `pg_formatters.cpp`: add `4072 jsonpath` and `4073 _jsonpath`, `BuildPgAttributeMeta` (`attlen=-1, attalign="i", attstorage="x"`), `FormatPgTypeName`, `LookupPgTypeOidByName`, and update the 2 hardcoded `pg_type` tests (`virtual_catalog_test.cpp` row count `33 -> 35`, `pg_catalog.test` sorted OID list).
  - `server/wire/pg_wire.cpp` (`PgTypeSize -> -1`, `AppendDataChunkRows -> GetJsonpath`) & `copy_jsonl.cpp` (emit JSON string).
  - `columnar/`: add `TypeId::JSONPATH` to `IsVarLenPaxType` / `IsValidPaxTypeId` / `IsVarLenColumn`, and gate `pax_segment_writer.cpp:116` ZoneMap creation on `type.IsOrderable() && type.id != TypeId::VECTOR` so ZoneMaps never call `KeyCodec::EncodeValueAsc` on `JSONPATH`.
  - `stats_analyzer.cpp`: gate `IsEligibleForValueSummary`, `KeyCodec::EncodeValueAsc`, and `min_val`/`max_val` in `AccumulateSingleColumnValue` on `val.Type().IsOrderable()`, while still tracking `null_count`, `non_null_count`, and `total_width_bytes` (`avg_width`) cleanly!

#### 5.1.3 Centralized Binder & DDL Non-Orderable / Non-Hashable Guards
All non-orderable/non-hashable rejections use `LogicalType::IsOrderable()` / `IsHashable()`:
- **Comparison operators** (`bind_expr_ops.cpp`): reject `=`, `<>`, `<`, `<=`, `>`, `>=` when `!common_type.IsOrderable()` with `UNDEFINED_FUNCTION` (`42883`, `"operator does not exist: ..."`), and reject `IS [NOT] DISTINCT FROM`, `IN`, `BETWEEN`, `JOIN ... USING` when `!t.IsHashable()` / `!t.IsOrderable()` with `42883` (`"could not identify an equality/ordering operator for type ..."`).
- **Query clauses** (`bind_select.cpp`, `bind_functions.cpp`): reject `!expr->return_type.IsOrderable()` in `ORDER BY` (query & window) with `42883`; reject `!expr->return_type.IsHashable()` in `GROUP BY`, `SELECT DISTINCT`, `UNION` (non-`ALL`), `INTERSECT`, `EXCEPT`, and window `PARTITION BY` with `42883`. (`UNION ALL`, `IS [NOT] NULL`, `COUNT`, `ANY_VALUE`, `COALESCE`, `CASE`, `SELECT` projection, `INSERT`/`UPDATE`/`DELETE`/`COPY` all remain fully supported!)
- **Ordered aggregates** (`agg_ordered.cpp`): `ResolveMinMaxAgg` rejects `!arg_type.IsOrderable()` with `42883`.
- **DDL constraints & indexes** (`bind_ddl.cpp`, `bind_ddl_index.cpp`, `alter_table_columns.cpp`, `alter_table_executor.cpp`): reject `!col.type.IsOrderable()` for `PRIMARY KEY`, `UNIQUE`, and `USING btree` (both plain columns and expression keys) with `UNDEFINED_OBJECT` (`42704`, `"data type jsonpath has no default operator class for access method \"btree\""`).

---

### 5.2 Pillar 2: SQL/JSON Path Lexer, Parser & Compact Arena-Backed IR

#### 5.2.1 Module Placement & Compile-Firewall Layout
To keep every translation unit focused (`<= 1,500` LOC each) and strictly within Tier 2 (`src/common/types/`):

| File | Responsibility |
|---|---|
| `src/common/types/jsonpath.hpp` | Public API: `CompiledJsonPath`, `JsonPathEvalOptions`, `JsonPathEvalResult` (Stage-4 protocol), `ParseJsonPath`, `ParseAndCanonicalizeJsonPath`, `EvalJsonPathExists`, `EvalJsonPathMatch`, `EvalJsonPathQuery`, `ExtractJsonPathGinQueryPlan`. |
| `src/common/types/jsonpath_internal.hpp` | Private IR definitions (arena `std::vector<JsonPathNode>`, `JsonPathOp`, `JsonPathSubscript`, `JsonPathRegexSpec`) confined to `common/types/jsonpath_*.cpp` via Rule 2ac. |
| `src/common/types/jsonpath_parser.cpp` | Lexer + Recursive-Descent / Pratt Parser + canonical PG `FormatCanonicalJsonPath` + compile-time syntax/structural validation (e.g., `@` outside filter, `last` outside array subscript, invalid regex flags, nesting depth limit). |
| `src/common/types/jsonpath_eval.cpp` | Zero-DOM evaluator over Binary JSONB slices, `lax`/`strict` semantics, 3VL filter evaluation, arithmetic, all 14+ PG 16/17 item methods, bounded memory/item guards, and Stage-4-ready result emission. |
| `src/common/types/jsonpath_gin.cpp` | Sound GIN `GinQueryNode` extractor (`jsonb_ops` + `jsonb_path_ops`) and CBO path-predicate probe extractor (`ExtractJsonPathCboProbes`) from `CompiledJsonPath` + optional `vars`. |
| `src/common/types/datetime_format.{hpp,cpp}` | Shared PG datetime template parser (`YYYY`, `YY`, `MM`, `MON`/`MONTH`, `DD`, `DDD`, `HH24`/`HH12`/`HH`, `MI`, `SS`, `MS`, `US`, `AM`/`PM`, `TZH`, `TZM`, `OF`, `FM`, `"literal"`, `\`) used by `.datetime(template)`. |

Update `scripts/check_layer_deps.py` Rule 2ac:
- Add `("common/types/jsonpath_internal.hpp", re.compile(r"common/types/jsonpath_(?:parser|eval|gin)\.cpp"))`.
- Extend `common/types/jsonb_internal.hpp` allowlist regex to `r"common/types/(?:jsonb_(?:codec|gin|key_codec|ops|patch)|jsonpath_(?:eval|gin))\.cpp"` so `jsonpath_eval.cpp` and `jsonpath_gin.cpp` use zero-alloc `BinaryObjectView` / `BinaryArrayView` / `ReadBinaryStringView` / `EncodeJsonbNumberCanonical` directly without exposing binary internals publicly.

#### 5.2.2 Supported SQL/JSON Path Grammar (PG 16/17 Full Coverage)
- **Header**: `[lax | strict]` (default `lax`).
- **Boolean / Predicate Precedence** (Pratt parser, lowest to highest):
  1. `||` (logical OR, 3VL)
  2. `&&` (logical AND, 3VL)
  3. `!` (logical NOT, 3VL)
  4. `is unknown` (postfix unary: maps `UNKNOWN -> TRUE`, `TRUE/FALSE -> FALSE`; wraps `(...)`)
  5. Comparisons: `==`, `!=`, `<>`, `<`, `<=`, `>`, `>=`, `starts with`, `like_regex "pattern" [flag "imsxq"]`, `exists ( expr )`
- **Arithmetic Precedence**:
  1. Binary `+`, `-`
  2. Binary `*`, `/`, `%`
  3. Unary `+`, `-`
- **Primary & Accessor Chains**:
  - Primaries: `$` (root), `@` (current filter item — syntax error outside `? (...)`), `$ident` / `$"quoted"` (named variable), `last` (array index upper bound — syntax error outside `[...]`), literals (`null`, `true`, `false`, JSON numbers incl. decimal/scientific/hex/octal/binary/underscore PG 16 numeric literals, `"double-quoted string"` with JSON + `\xHH` / `\uXXXX` / `\u{X...}` / surrogate pair escapes), `( expr )`.
  - Accessors (left-associative chain):
    - `.key` / `."quoted key"` (member access)
    - `.*` (wildcard member access)
    - `.**` (arbitrary-depth recursive descent, levels `0..inf`)
    - `.**{level}` / `.**{from to to}` / `.**{from to last}` (bounded-level recursive descent)
    - `[*]` (wildcard array elements)
    - `[subscript, subscript, ...]` where each subscript is `expr` or `expr to expr`
    - `? ( predicate )` (filter expression — pushes current item `@` onto filter stack)
    - Item methods:
      - `.type()` -> `"null" | "string" | "number" | "boolean" | "array" | "object"`
      - `.size()` -> array length (in `lax`: `1` for non-array items; in `strict`: error `22039` on non-array)
      - `.double()` -> IEEE-754 finite double (accepts number or numeric string; rejects `NaN`/`Infinity` with `22003`)
      - `.ceiling()`, `.floor()`, `.abs()` -> numeric operations preserving exact decimal precision
      - `.keyvalue()` -> sequence of `{"key": k, "value": v, "id": obj_id}` objects (`id` uniquely identifies each source object within a single evaluation, matching PostgreSQL's `id` semantics!)
      - `.datetime()` / `.datetime("template")` -> parses ISO or templated date/time/timestamp/timestamptz item for comparison/formatting
      - PG 17 type-conversion methods: `.string()`, `.bigint()`, `.integer()`, `.number()`, `.boolean()`, `.decimal()` / `.decimal(precision [, scale])`
- **Arena-Backed Immutable IR (`CompiledJsonPath`)**:
  - Flat `std::vector<JsonPathNode>` (nodes reference children by `uint32_t` index; zero per-node heap allocations, trivial cache locality, fast copy/share via `std::shared_ptr<const CompiledJsonPath>`).
  - Pre-compiles every static `like_regex` node at parse time via `text_utils::CompiledPosixRegex::CompileJsonPathRegex(pattern, flags_mask)` and stores it in `CompiledJsonPath::regexes`! Invalid regex syntax or invalid flags fail immediately at `::jsonpath` parse/cast time (matching PostgreSQL's `2201B` / `22023` behavior!) and runtime matching executes zero regex compilation!
  - Pre-parses every `.datetime("template")` template at parse time into `CompiledJsonPath::datetime_templates` so invalid templates fail early and runtime execution does zero template re-parsing!
  - `bool is_predicate_root`: records whether the top-level expression is a boolean predicate (`==`, `&&`, `||`, `!`, `exists(...)`, `like_regex`, `starts with`, `is unknown`), which is needed by `@@` / `jsonb_path_match` vs `@?` / `jsonb_path_exists` and GIN pushdown.

#### 5.2.3 SQLSTATE Additions (`src/common/base/status.hpp`)
Add exact PostgreSQL Appendix A SQL/JSON codes:
- `22030` `DUPLICATE_JSON_OBJECT_KEY_VALUE`
- `22031` `INVALID_ARGUMENT_FOR_SQL_JSON_DATETIME_FUNCTION`
- `22032` `INVALID_JSON_TEXT`
- `22033` `INVALID_SQL_JSON_SUBSCRIPT`
- `22034` `MORE_THAN_ONE_SQL_JSON_ITEM`
- `22035` `NO_SQL_JSON_ITEM`
- `22036` `NON_NUMERIC_SQL_JSON_ITEM`
- `22037` `NON_UNIQUE_KEYS_IN_A_JSON_OBJECT`
- `22038` `SINGLETON_SQL_JSON_ITEM_REQUIRED`
- `22039` `SQL_JSON_ARRAY_NOT_FOUND`
- `2203A` `SQL_JSON_MEMBER_NOT_FOUND`
- `2203B` `SQL_JSON_NUMBER_NOT_FOUND`
- `2203C` `SQL_JSON_OBJECT_NOT_FOUND`
- `2203D` `TOO_MANY_JSON_ARRAY_ELEMENTS`
- `2203E` `TOO_MANY_JSON_OBJECT_MEMBERS`
- `2203F` `SQL_JSON_SCALAR_REQUIRED`
- `2203G` `SQL_JSON_ITEM_CANNOT_BE_CAST_TO_TARGET_TYPE`

---

### 5.3 Pillar 3: Zero-DOM Evaluator & Stage-4-Ready Result Protocol

#### 5.3.1 Lightweight `JsonPathItem` & Stage-4 Protocol
To avoid DOM allocations during path traversal while still supporting computed values (arithmetic results, `.keyvalue()` synthesized objects, `.datetime()` typed temporal items, `.string()`/`.boolean()` results):

```cpp
enum class JsonPathItemKind : uint8_t {
  BINARY_SLICE,   // Zero-copy view into root JSONB or `vars` JSONB (`std::string_view`)
  OWNED_BINARY,   // Newly synthesized Binary JSONB (e.g., `.keyvalue()`, computed string/number)
  DATETIME_DATE,        // int32_t pg_days (from `.datetime()`)
  DATETIME_TIME,        // int64_t usec_of_day (0 .. 86400*10^6)
  DATETIME_TIMETZ,      // int64_t usec_of_day + int32_t tz_offset_sec
  DATETIME_TIMESTAMP,   // int64_t pg_usecs (no tz)
  DATETIME_TIMESTAMPTZ, // int64_t pg_usecs (UTC)
};
```
- **Zero-copy fast path**: Traversal of `$.a.b[*].c` produces `BINARY_SLICE` items (`16`-byte `string_view` pointing directly into the input JSONB buffer — zero heap allocations per matched item!).
- **Stage-4-ready result envelope**:
  ```cpp
  enum class JsonPathOutcome : uint8_t {
    FOUND = 0,  // >= 1 item produced (or predicate evaluated to TRUE/FALSE/UNKNOWN)
    EMPTY = 1,  // 0 items produced with no error (triggers Stage 4 `ON EMPTY`)
    ERROR = 2,  // Runtime structural/conversion error (triggers Stage 4 `ON ERROR` or propagates when `!silent`)
  };

  struct JsonPathEvalOptions {
    std::string_view vars_jsonb;        // Empty => `{}`
    bool silent = false;                // Suppress structural errors per PG `silent` flag
    bool use_tz = false;                // True ONLY for `*_tz` functions (and Stage 4 STABLE paths)
    const TimeZoneSpec* tz = nullptr;   // Required when `use_tz == true`
    const SessionActivity* activity = nullptr;  // Cooperative query cancellation
    uint32_t max_result_items = 1u << 20;       // 1M item safety guardrail (`54000`)
    bool stop_after_first = false;      // Early-exit optimization for `exists` / `query_first`!
  };
  ```
- **Early-exit optimization**: `jsonb_path_exists` / `@?` and `jsonb_path_query_first` pass `stop_after_first = true` (when safe — i.e., in `lax` or `silent = true` for `exists`, or when no subsequent structural error can override the first item in `query_first`), allowing `$.items[*] ? (@.id == 42)` to terminate immediately on the first match without scanning the rest of a 10,000-element array! (Note: in `strict` mode with `silent = false`, `jsonb_path_query_first` still stops after the first item matching PostgreSQL's `executeItemOptUnwrapTarget` short-circuit behavior, while `jsonb_path_exists` stops immediately upon finding the first item matching PG's `jspExists` short-circuit.)

#### 5.3.2 `lax` vs `strict` Semantics (Exact PostgreSQL Parity)
- **Auto-unwrapping in `lax` mode**:
  - Before `.key`, `.*`, `.type()` (NO — `.type()` does NOT unwrap arrays in PG!), `.size()` (NO — `.size()` inspects the array itself!), arithmetic, comparisons, `.datetime()`, `.double()`, `.ceiling()`, `.floor()`, `.abs()`, `.keyvalue()`, `.string()`, `.bigint()`, `.integer()`, `.number()`, `.boolean()`, `.decimal()`:
    - In `lax` mode, an array operand is automatically unwrapped one level (nested arrays recursively in accessors like `.key` / `.*`, matching PostgreSQL's `executeItemUnwrapTargetArray`), and missing object keys / non-object `.key` / out-of-bounds `[i]` / non-array `[i]` silently produce an empty sequence (zero items) instead of an error.
  - **Auto-wrapping in `lax` mode**: `[0]` on a non-array item wraps it as a 1-element array `[item]` (so `lax $[0]` on `42` yields `42`, and `lax $[1]` yields empty).
  - **In `strict` mode**: zero auto-unwrap/auto-wrap; missing member -> `2203A`, non-object `.key`/`.*`/`.keyvalue()` -> `2203C`, non-array `[i]`/`[*]`/`.size()` -> `22039`, negative/out-of-bounds/non-integer `[i]` -> `22033`.
- **SQL 3VL Filter Semantics (`? (...)` and `@@` / `jsonb_path_match`)**:
  - Every filter comparison (`==`, `!=`, `<`, `<=`, `>`, `>=`, `starts with`, `like_regex`) evaluates over **existential quantification** across LHS and RHS sequences (`ANY l in LHS, ANY r in RHS` — e.g., `$.tags == "gin"` is `true` if ANY element of `$.tags` equals `"gin"`!).
  - **Exact PostgreSQL `compareItems` 3VL Comparison Matrix**:
    - **`null` vs `null`**: `==` -> `TRUE`, `!=`/`<>` -> `FALSE`, `<`/`<=`/`>`/`>=` -> `UNKNOWN`.
    - **`null` vs any non-`null` JSON item** (number, string, boolean, array, object): `==` -> **`FALSE`**, `!=`/`<>` -> **`TRUE`**, `<`/`<=`/`>`/`>=` -> `UNKNOWN`.
    - **Cross-type non-`null` items** (e.g., `"1" == 1`, `"1" != 1`, `"abc" < 10`, `true == 1`, `[1] == 1`): ALL operators (`==`, `!=`, `<`, `<=`, `>`, `>=`) -> **`UNKNOWN`** (NOT an error).
    - **Same-type containers** (`array` vs `array`, `object` vs `object`): ALL operators -> **`UNKNOWN`** (SQL/JSON compares scalars and `null` only).
    - **Same-type scalars**: `string`, `number` (exact `jsonb::CompareBinary`, `1 == 1.0 == 1e0`), and compatible `datetime` support `==`, `!=`, `<`, `<=`, `>`, `>=`; `boolean` supports `==`/`!=` (`<`/`<=`/`>`/`>=` -> `UNKNOWN`).
    - Any structural error caught inside a predicate yields `UNKNOWN` (in `lax` or `silent`), which can be tested with `is unknown`, combined via 3VL (`TRUE || UNKNOWN == TRUE`, `FALSE && UNKNOWN == FALSE`, `!UNKNOWN == UNKNOWN`), and filters out the candidate item in `? (...)` (only `TRUE` keeps the item).
  - **`@@` vs `jsonb_path_match`**:
    - Both evaluate the root expression expecting a **single boolean result** (`true` / `false` / `null` when `UNKNOWN` in `jsonb_path_match` with predicate root!).
    - Specifically matching PostgreSQL:
      - `jsonb_path_match(doc, '$.a > 1')`: returns `true`, `false`, or SQL `NULL` (when predicate evaluates to `UNKNOWN`). If root expression is NOT a predicate and produces a single JSON boolean, returns that boolean; if it produces empty, non-boolean, or >1 item -> returns `SQLSTATE 22038` (`SINGLETON_SQL_JSON_ITEM_REQUIRED`, or SQL `NULL` if `silent = true` — note `@@` runs with `silent = true`!).
      - `doc @? path`: equivalent to `jsonb_path_exists(doc, path, '{}', true)` (`silent = true`!).
      - `doc @@ path`: equivalent to `jsonb_path_match(doc, path, '{}', true)` (`silent = true`!).
- **Exact Numeric Arithmetic**:
  - JSON numbers in RockSQL Binary JSONB are stored as normalized decimal text (exact arbitrary-precision decimal strings, never lossy IEEE-754 floats!).
  - JSONPath comparisons (`==`, `<`, etc.) use RockSQL's exact `jsonb::CompareBinary` (`1 == 1.0 == 1e0`).
  - JSONPath arithmetic (`+`, `-`, `*`, `/`, `%`), `.ceiling()`, `.floor()`, `.abs()`, and `.decimal(p, s)` operate on exact `Decimal128` / `Numeric` (via `value_numeric_cast.cpp`), rejecting division by zero (`22012`), `NaN`/`Infinity` (`22003`), and non-numeric items (`22036`) with exact PG SQLSTATEs!

#### 5.3.3 `like_regex` via `CompiledPosixRegex::CompileJsonPathRegex`
Extend `src/common/base/text_utils.{hpp,cpp}` (keeping `<re2/...>` strictly inside `text_utils.cpp`):
```cpp
enum JsonPathRegexFlag : uint32_t {
  kJsonPathRegexNone = 0,
  kJsonPathRegexI = 1u << 0,  // case-insensitive (`case_sensitive = false`)
  kJsonPathRegexM = 1u << 1,  // multiline `^`/`$` (`one_line = false`)
  kJsonPathRegexS = 1u << 2,  // dot matches `\n` (`dot_nl = true`)
  kJsonPathRegexQ = 1u << 3,  // quote / literal substring (`literal = true`)
  kJsonPathRegexX = 1u << 4,  // free-spacing (strip unescaped whitespace & `#...\n` outside `[...]`)
};

[[nodiscard]] static Result<CompiledPosixRegex> CompileJsonPathRegex(
    std::string_view pattern, uint32_t flags_mask);
```
- Uses `opts.set_posix_syntax(false)` (supporting ECMA/XQuery `\d`, `\s`, `\w`, `(?:...)`), `opts.set_dot_nl((flags_mask & kJsonPathRegexS) != 0)`, `opts.set_one_line((flags_mask & kJsonPathRegexM) == 0)`, `opts.set_case_sensitive((flags_mask & kJsonPathRegexI) == 0)`, `opts.set_literal((flags_mask & kJsonPathRegexQ) != 0)`, `opts.set_log_errors(false)`.
- When `kJsonPathRegexX` is set and `kJsonPathRegexQ` is NOT set, preprocesses the pattern to strip unescaped whitespace and `#...\n` comments outside `[...]` character classes before passing to `re2::RE2`.
- Rejects unknown flag characters at parse time with `SqlState::INVALID_PARAMETER_VALUE` (`22023`, matching PG: `"unrecognized flag character \"...\" in LIKE_REGEX predicate"`).

#### 5.3.4 `.datetime([template])` & Shared Template Parser (`common/types/datetime_format.{hpp,cpp}`)
- **Without template (`.datetime()`)**: attempts ISO-8601 recognition in PostgreSQL's exact priority order:
  1. `DATE` (`YYYY-MM-DD`) -> `DATETIME_DATE`
  2. `TIMESTAMPTZ` (date + time + `Z` or `±HH[:MM[:SS]]`) -> `DATETIME_TIMESTAMPTZ`
  3. `TIMESTAMP` (date + `T`/` ` + time without offset) -> `DATETIME_TIMESTAMP`
  4. `TIMETZ` (time + `Z` or `±HH[:MM]`) -> `DATETIME_TIMETZ`
  5. `TIME` (`HH:MM:SS[.ffffff]`) -> `DATETIME_TIME`
  - Failure -> `22007` (`INVALID_DATETIME_FORMAT`) / `22031` (`INVALID_ARGUMENT_FOR_SQL_JSON_DATETIME_FUNCTION`).
- **With template (`.datetime("YYYY-MM-DD HH24:MI:SS TZH:TZM")`)**:
  - Pre-parses template at `CompiledJsonPath` parse time into a compact token array (`YYYY`, `YY`, `MM`, `MON`/`MONTH`, `DD`, `DDD`, `HH24`, `HH12`, `HH`, `MI`, `SS`, `MS`, `US`, `AM`/`PM`, `TZH`, `TZM`, `OF`, `FM`, literal separators).
  - Determines target datetime kind from the template's field presence (date-only -> `DATETIME_DATE`, date+time+tz -> `DATETIME_TIMESTAMPTZ`, date+time -> `DATETIME_TIMESTAMP`, time+tz -> `DATETIME_TIMETZ`, time-only -> `DATETIME_TIME`), matching PostgreSQL `to_datetime` rules.
- **Timezone Enforcement (`use_tz` flag)**:
  - Comparing two datetime items of the **same** kind (`DATE` vs `DATE`, `TIMESTAMP` vs `TIMESTAMP`, `TIMESTAMPTZ` vs `TIMESTAMPTZ`, `TIME` vs `TIME`, `TIMETZ` vs `TIMETZ`) or `DATE` vs `TIMESTAMP` is TZ-independent and succeeds in both `IMMUTABLE` and `*_tz` (`STABLE`) functions.
  - Comparing a TZ-naive item (`DATE`, `TIMESTAMP`, `TIME`) against a TZ-aware item (`TIMESTAMPTZ`, `TIMETZ`):
    - When `use_tz == false` (`@?`, `@@`, `jsonb_path_*`): raises `SqlState::INVALID_PARAMETER_VALUE` (`22023`, `"cannot convert value from ... to ... without time zone usage"`) — matching PG's exact immutability guarantee!
    - When `use_tz == true` (`jsonb_path_*_tz`): converts via `opts.tz` (`TimeZoneSpec`)!
- **Serializing a datetime item back to JSONB** (if a `.datetime()` item is returned directly by `jsonb_path_query`): formats back to ISO-8601 JSON string (matching PG's `jbvDatetime` -> JSON string output).

#### 5.3.5 Safety Guardrails
- Parser nesting depth cap: `kMaxJsonPathNestingDepth = 256` (`54000`).
- Evaluator recursion depth cap: `kMaxJsonPathEvalDepth = 256` (`54000`).
- Result sequence cap: `max_result_items` (default `1,048,576`, `54000`) preventing OOM on pathological `.**` / Cartesian cross-products.
- Cooperative cancellation: checks `opts.activity->IsCancelled()` every 1,024 steps during `.**` traversal and filter loops.

---

### 5.4 Pillar 4: Operators, Builtin Functions & Zero-Lock `ExpressionState` Caching

#### 5.4.1 Parser & Binder
- **Parser (`src/parser/ast.hpp`, `parse_expr.cpp`, `ast_format.cpp`)**:
  - Add `{"@?", ast::BinaryOp::JSON_PATH_EXISTS}` and `{"@@", ast::BinaryOp::JSON_PATH_MATCH}` to `GetBinaryOpTable()`.
  - Add `JSON_PATH_EXISTS` and `JSON_PATH_MATCH` to `rocksql::BinaryOp` (`common/base/expr_enums.hpp`), `FormatBinaryOp` (`ast_format.cpp`), `explain.cpp`, `BinaryOpMayFault` (`expr_properties.cpp`), `PhysicalExprIsPureAndFaultFree` (`aqe_safety_gates.cpp`), and `IsStrictBinaryPredicateOp` (`predicate_implication.cpp`).
- **Binder (`src/binder/bind_expr_ops.cpp`)**:
  - In `BindJsonbBinaryOp`: for `JSON_PATH_EXISTS` (`@?`) and `JSON_PATH_MATCH` (`@@`):
    - LHS: propagate `JSONB` for `SQL_NULL`/`PARAM`; allow bare string literal coercion to `JSONB` (matching existing `@>` behavior); require `JSONB`.
    - RHS: propagate `JSONPATH` for `SQL_NULL`/`PARAM`; allow bare string literal (`A_Const` -> `BoundConstantExpr(TEXT)`) implicit coercion via `BoundCastExpr(..., JSONPATH)` (matching PostgreSQL's `unknown -> jsonpath` resolution so `doc @? '$.a'` works without `::jsonpath`!); reject non-literal `TEXT` column expressions with `42883` (`"operator does not exist: jsonb @? text"`) just like PostgreSQL!
    - Return type: `BOOLEAN`.

#### 5.4.2 Builtin Functions (`src/function/builtins/jsonpath.cpp`)
Register all 10 functions in `builtin_registration.hpp` + `function_registry.cpp`:

| Function | Signature | Kind | Volatility |
|---|---|---|---|
| `jsonb_path_exists` | `(jsonb, jsonpath [, jsonb [, boolean]]) -> boolean` | Scalar | `IMMUTABLE` |
| `jsonb_path_exists_tz` | `(jsonb, jsonpath [, jsonb [, boolean]]) -> boolean` | Scalar | `STABLE` |
| `jsonb_path_match` | `(jsonb, jsonpath [, jsonb [, boolean]]) -> boolean` | Scalar | `IMMUTABLE` |
| `jsonb_path_match_tz` | `(jsonb, jsonpath [, jsonb [, boolean]]) -> boolean` | Scalar | `STABLE` |
| `jsonb_path_query_array` | `(jsonb, jsonpath [, jsonb [, boolean]]) -> jsonb` | Scalar | `IMMUTABLE` |
| `jsonb_path_query_array_tz` | `(jsonb, jsonpath [, jsonb [, boolean]]) -> jsonb` | Scalar | `STABLE` |
| `jsonb_path_query_first` | `(jsonb, jsonpath [, jsonb [, boolean]]) -> jsonb` | Scalar | `IMMUTABLE` |
| `jsonb_path_query_first_tz` | `(jsonb, jsonpath [, jsonb [, boolean]]) -> jsonb` | Scalar | `STABLE` |
| `jsonb_path_query` | `(jsonb, jsonpath [, jsonb [, boolean]]) -> SETOF jsonb` (col `"jsonb_path_query"`) | TableFunc | `IMMUTABLE` |
| `jsonb_path_query_tz` | `(jsonb, jsonpath [, jsonb [, boolean]]) -> SETOF jsonb` (col `"jsonb_path_query_tz"`) | TableFunc | `STABLE` |

- **Strictness & Defaults**: All 10 functions are strict on all provided arguments (`NULL` in `target`, `path`, `vars`, or `silent` returns `NULL` for scalars / 0 rows for `jsonb_path_query[_tz]`, matching PG `PROISSTRICT = true`!). Default `vars = '{}'`, default `silent = false`.
- **Argument Coercion Hints**: In `FunctionBindCallback` (for scalars) and `TableFunction::resolve` (for `jsonb_path_query[_tz]`): hint `(JSONB, JSONPATH, JSONB, BOOLEAN)` so `jsonb_path_exists(doc, '$.a')` and `$1`/`$2` parameters infer exact types without requiring explicit casts on string literals!
- **Non-object `vars` validation**: If `vars` is not a JSON object (`BinaryTag::kObject`), fail with `SqlState::INVALID_PARAMETER_VALUE` (`22023`, `"vars argument is not an object"`).

#### 5.4.3 Zero-Lock Per-Expression Compiled Path Caching
- Define a tiny self-contained cache struct in `src/common/types/jsonpath.hpp`:
  ```cpp
  struct JsonPathCompileCache {
    std::string cached_src;
    std::shared_ptr<const CompiledJsonPath> compiled;

    [[nodiscard]] Result<std::shared_ptr<const CompiledJsonPath>> GetOrCompile(
        std::string_view canonical_path);
  };
  ```
- **Binary `@?` / `@@`**: `ExpressionState` (`src/execution/expr/expr_internal.hpp`) owns `JsonPathCompileCache jsonpath_cache` (alongside `compiled_like` and `compiled_regex`). `EvalJsonPathBinary` in `expr_eval_nodes.cpp` reuses `state.jsonpath_cache.GetOrCompile(rhs_sv)` across all chunks — zero locks, zero global state, zero `thread_local`, works seamlessly for both constant paths and `$1` parameters!
- **Scalar `jsonb_path_*`**: Add an optional non-owning `jsonpath::JsonPathCompileCache* jsonpath_cache = nullptr` field on `FunctionContext` (`src/function/function_context.hpp`), populated directly from `&state.jsonpath_cache` in `expr_eval_nodes.cpp:1033` when constructing `FunctionContext`! Every `jsonb_path_*` scalar builtin gets identical cross-chunk compiled-path reuse without changing `ScalarFuncEvalFn`'s signature for any other builtin!
- **TableFunc `jsonb_path_query[_tz]`**: Store a `JsonPathCompileCache` on the `TableFuncState` (or `TableFuncBindData` when `path` is constant), so correlated `LATERAL` invocations across 100,000 outer rows compile the path once!

---

### 5.5 Pillar 5: Native GIN Pushdown (`jsonb_ops` + `jsonb_path_ops`)

#### 5.5.1 Plan & Operator Plumbing
- **Extend `GinScanExpr` (`src/plan/physical_plan.hpp:502`)**:
  - Add `std::unique_ptr<PhysicalExpr> vars_expr;` (nullable; 3rd arg of `jsonb_path_exists`/`jsonb_path_match`), `std::unique_ptr<PhysicalExpr> silent_expr;` (nullable; 4th arg), and `bool default_silent = false;` (`true` for `@?`/`@@`, `false` for 2–3 arg `jsonb_path_*`). All child expressions are cloned in `Clone()`, visited in `ForEachPhysicalNodeExpr`, and checked in `aqe_safety_gates.cpp`.
  - `GinScanExpr::op` now accepts `JSON_PATH_EXISTS` (`@?` / `jsonb_path_exists`) and `JSON_PATH_MATCH` (`@@` / `jsonb_path_match`) alongside Stage 2B's 4 ops.
- **Optimizer Candidate Matching (`src/optimizer/physical/physical_gin_candidates.cpp`)**:
  - Extend `MatchGinLeaf` to match:
    1. `BoundBinaryExpr`: `JSON_PATH_EXISTS` (`@?`) and `JSON_PATH_MATCH` (`@@`) on both `JSONB_OPS` and `JSONB_PATH_OPS` indexes when RHS is scan-invariant (`IsGinRhsScanInvariant`), setting `default_silent = true`.
    2. `BoundScalarFuncExpr`: `"jsonb_path_exists"` and `"jsonb_path_match"` (2, 3, or 4 args; non-`_tz` only — `_tz` is `STABLE` and may depend on session timezone) when `arg[0]` matches the index target (`doc` or expression GIN key) and `arg[1..n]` are scan-invariant, setting `default_silent = false` and lowering optional `arg[2]` -> `vars_expr` and `arg[3]` -> `silent_expr`.
  - Extend `IsStrictBinaryPredicateOp` & `SingleAtomImplies` (`src/binder/predicate_implication.cpp`) so `doc @? ...`, `doc @@ ...`, `jsonb_path_exists(doc, ...)`, and `jsonb_path_match(doc, ...)` imply `doc IS NOT NULL` for partial GIN indexes (`WHERE doc IS NOT NULL`).
  - **Runtime & Static Error-Parity Contract**: `PhysicalGinIndexScan::EvalGinScanExpr` evaluates `rhs_expr`, optional `vars_expr`, and optional `silent_expr` once in `InitializeOnce()`, then calls `jsonpath::ExtractJsonPathGinQueryPlan(opclass, is_match, path_sv, vars_ptr, effective_silent)`:
    - If `path`, `vars_expr` (when present), or `silent_expr` (when present) evaluates to SQL `NULL` -> **`EMPTY_MATCH`** (matching strict function returning `NULL` -> 0 rows).
    - If `vars` is non-object or path syntax fails -> **`FULL_SCAN_REQUIRED`** so `residual_filter` surfaces the exact `22023`/`42601` error.
    - **Error-Parity Guard for `effective_silent == false`**: Because rows pruned by `cf_index` term cursors never reach `residual_filter`, whenever `effective_silent == false`, `ExtractJsonPathGinQueryPlan` MUST return `FULL_SCAN_REQUIRED` if the path could raise a runtime error on any valid JSONB document — specifically:
      1. Any `strict` mode path (`2203A`/`2203C`/`22039`/`22033`),
      2. Any non-predicate root in `jsonb_path_match` (`22038` on empty/non-boolean),
      3. Any path containing an error-capable step outside a filter predicate (arithmetic, `.double()`, `.ceiling()`, `.floor()`, `.abs()`, `.datetime()`, `.string()`, `.bigint()`, `.integer()`, `.number()`, `.boolean()`, `.decimal()`, or an undefined `$var`).
      Conversely, pure `lax` navigation + 3VL filter/predicate paths (e.g., `jsonb_path_exists(doc, '$.items[*] ? (@.sku == "ABC")')` or `jsonb_path_match(doc, '$.tier == "vip" && $.active == true')`) can NEVER raise a runtime error on any valid JSONB document, so they get full GIN pushdown even with `silent = false`! When `effective_silent == true` (`@?`, `@@`, or explicit `silent => true`), BOTH `lax` and `strict` paths (and non-predicate `@@`) get full GIN pushdown cleanly because errors are suppressed on pruned rows.

#### 5.5.2 Sound Extraction Rules (`src/common/types/jsonpath_gin.cpp`)
Every extracted `GinQueryNode` MUST satisfy the **Zero-False-Negative Invariant**: for any JSONB document `D`, if `Eval(D, path, vars)` yields `TRUE`, then `D` MUST match the extracted `GinQueryNode` against `ExtractGinKeys(opclass, D)`. (False positives are fine because `PhysicalGinIndexScan` ALWAYS runs full `residual_filter` exact recheck on every fetched row!)

1. **Deterministic Key-Path Tracking**:
   - Walk the `CompiledJsonPath` root chain maintaining `current_path: vector<string_view>` and `path_exact: bool` (starts `true` at `$`).
   - `.key` (object member access): appends `key` to `current_path`.
     - Under `jsonb_ops`: emits `TERM(EncodeOpsKey(key))` (every matching document MUST contain object key `key` somewhere — true in both `lax` and `strict` modes!).
     - Under `jsonb_path_ops`: records `key` in `current_path` (no leaf hash yet until a scalar equality is reached).
   - `[*]` or `[const_idx]`: in `lax` or `strict`, array traversal does NOT alter `jsonb_path_ops` `current_path` because `jsonb_gin.cpp:233` hashes array elements under the parent object's `path_h`! So `$.items[*].tag == "gin"` and `$.items[0].tag == "gin"` BOTH preserve `path_exact == true` with `current_path = ["items", "tag"]`!
   - `.*` or `.**`: sets `path_exact = false` (cannot emit `jsonb_path_ops` path hashes past a wildcard key, though `jsonb_ops` can still emit any required literal `.key` or equality scalar terms that MUST appear inside a matching document!).
2. **Filter Predicates `? (pred)` & Root Predicates (`@@` / `jsonb_path_match`)**:
   - **`A && B`**: `AND(Extract(A), Extract(B))` — if one arm yields `FULL_SCAN_REQUIRED`, keep the other arm!
   - **`A || B`**: `OR(Extract(A), Extract(B))` — if EITHER arm yields `FULL_SCAN_REQUIRED`, degrade the `OR` to `FULL_SCAN_REQUIRED`!
   - **`!P` / `P is unknown`**: conservatively `FULL_SCAN_REQUIRED` (negation cannot be intersected soundly on inverted postings).
   - **`exists(subpath)`**: recursively extract required key/filter terms from `subpath` anchored at current `@` path!
   - **Equality `lhs == rhs`** (where one side is a path rooted at `@` or `$` and the other side is a **constant literal or resolved `$var` scalar** — string, canonical number, boolean, or JSON null):
     - **Important PG JSONB/JSONPath soundness check**:
       - `string`, `boolean`, `null`, `number`: exact match in JSONPath (`1 == 1.0 == 1e0` matches `EncodeJsonbNumberCanonical`!).
       - Under **`jsonb_path_ops`**: if `path_exact == true` (deterministic key chain `[k_1, ..., k_m]` from `$` through `@` to the equality target, with zero `.*`/`.**`/item-method steps in between), emit the exact 9-byte fixed key `TERM(EncodePathOpsHash(ComputeJsonbPathLeafHash(full_path, tag, val)))`!
       - Under **`jsonb_ops`**:
         - Always emit any traversed `.key` terms along the subpath (`TERM(EncodeOpsKey(k))`).
         - Emit the scalar value term ONLY when the value tag is unambiguous in `jsonb_ops`:
           - `kNumber` -> `0x07 + canonical_number` (ALWAYS emitted identically whether inside object value, array element, or root!)
           - `kBoolTrue`/`kBoolFalse` -> `0x06 + 0x01/0x00` (ALWAYS identical!)
           - `kNull` -> `0x05` (ALWAYS identical!)
           - `kString` -> NOTE! In `jsonb_ops`, a string directly as an object property value emits `0x03`/`0x04` (`kValString`), whereas a string inside an array (or at root) emits `0x01`/`0x02` (`kKeyOrElemString`)! Because `lax` mode auto-unwraps `{"a": ["x"]}` on `$.a == "x"`, a direct object property `$.a == "x"` can match EITHER `{"a": "x"}` (`kValString`) OR `{"a": ["x"]}` (`kKeyOrElemString`)! Therefore:
             - In `strict` mode after `.key` (with no `[*]`): emit `TERM(kValString("x"))`.
             - In `lax` mode (or when array unwrapping is possible): emit `OR(TERM(kValString("x")), TERM(kKeyOrElemString("x")))`! This tiny 2-term `OR` is 100% sound (zero false negatives on BOTH `{"a": "x"}` AND `{"a": ["x"]}`!) and uses only 2 term cursors!
   - **Non-equality comparisons (`!=`, `<`, `<=`, `>`, `>=`, `like_regex`, `starts with`)**:
     - Cannot index the RHS value range, BUT the LHS path MUST still exist for the comparison to evaluate to `TRUE` (in both `lax` and `strict` modes!). So under `jsonb_ops`, extract any deterministic `.key` terms along the LHS path (e.g., `$.metrics.latency > 500` still extracts `AND(TERM(key:"metrics"), TERM(key:"latency"))` on `jsonb_ops`, pruning all documents lacking those keys!), and return `FULL_SCAN_REQUIRED` on `jsonb_path_ops`.
   - **Unsupported / Unsafe Steps**:
     - Arithmetic (`+`, `-`, `*`, `/`, `%`), item methods (`.size()`, `.double()`, `.datetime()`, `.keyvalue()`, etc.), unresolvable dynamic `$var` (not in `vars` or `vars` is dynamic `$1` at plan time -> note runtime `EvalGinScanExpr` HAS the bound `vars` value so dynamic `$vars` STILL gets full GIN acceleration at execution time!), or `$` alone -> `FULL_SCAN_REQUIRED` for that sub-expression.
3. **Examples of Pushdown in Action**:
   - `doc @? '$.user.role ? (@ == "admin")'` -> `jsonb_path_ops`: single 9-byte term `hash(["user", "role"], "admin")`!
   - `doc @@ '$.tier == "vip" && $.active == true'` -> `jsonb_path_ops`: `AND(hash(["tier"], "vip"), hash(["active"], true))` (Leapfrog Zig-Zag intersection)!
   - `doc @? '$.items[*] ? (@.sku == "ABC" && @.qty > 0)'` -> `jsonb_path_ops`: `hash(["items", "sku"], "ABC")`; `jsonb_ops`: `AND(key:"items", key:"sku", key:"qty", OR(val:"ABC", elem:"ABC"))`!
   - `doc @? '$.tags[*] ? (@ == "gin" || @ == "fts")'` -> `jsonb_path_ops`: `OR(hash(["tags"], "gin"), hash(["tags"], "fts"))`!

---

### 5.6 Pillar 6: JSONPath Structural CBO Selectivity

- **Add `ExtractJsonPathCboProbes`** in `src/common/types/jsonpath_gin.cpp`:
  - Mirrors the GIN extractor's `AND`/`OR` tree structure, producing compact CBO probe nodes referencing:
    - `PATH_LEAF_HASH(uint64_t hash)` -> probed directly in `JsonbColumnStats::top_path_vals` (fallback `default_unseen_path_val_freq`)!
    - `TOP_KEY(std::string key)` -> probed directly in `JsonbColumnStats::top_keys` (fallback `default_unseen_key_freq`)!
    - `RANGE_OR_PRED` (e.g., `<`, `>`, `like_regex`, `starts with` over an existing path) -> multiplies path-presence probability by conservative range/regex factor (`0.25` for range, `0.10` for `like_regex`/`starts with`).
  - Combines `AND` branches via `CombineWithExponentialBackoff` and `OR` branches via inclusion-exclusion `1 - prod(1 - f_i)` (exact same formulas already used in `src/optimizer/cbo/selectivity_jsonb.cpp`!).
  - For dynamic `$1` paths without sample params, falls back cleanly to `non_null * 0.05` (`@?` / `@@` / `jsonb_path_exists` / `jsonb_path_match`).
- **Wire Both Operator & Function Syntax**:
  - Add `JSON_PATH_EXISTS` (`@?`) and `JSON_PATH_MATCH` (`@@`) into `TryEstimateJsonbOpSelectivity` (`src/optimizer/cbo/selectivity_jsonb.cpp`).
  - Add `case ET::Kind::SCALAR_FUNC:` in `EstimateSelectivityT` (`src/optimizer/cbo/selectivity_extended.cpp`) delegating `"jsonb_path_exists[_tz]"` and `"jsonb_path_match[_tz]"` to `TryEstimateJsonbFuncSelectivity` in `selectivity_jsonb.cpp` — so `WHERE jsonb_path_exists(doc, '$.tier ? (@ == "vip")')` gets the exact same accurate cardinality estimate and GIN vs `SeqScan` cost crossover as `WHERE doc @? '$.tier ? (@ == "vip")'`!

---

## 6. Verification & Testing Strategy

1. **Unit Tests**:
   - `tests/unit/jsonpath_test.cpp` (in `rocksql_storage_txn_tests` or `rocksql_execution_tests`):
     - Lexer/parser golden tests + canonical `jsonpath_out` round-trip + malformed syntax (`42601`, `22P05`, `22023`, `2201B`).
     - Complete `lax` vs `strict` semantics matrix: auto-unwrap, auto-wrap, missing keys (`2203A`), type errors (`22039`, `2203C`, `22033`, `22036`, `2203F`, `2203G`), `.**{m to n}`, `last`, `$var`, 3VL (`is unknown`, `&&`, `||`, `!`), `like_regex` (`i`, `m`, `s`, `q`, `x`), `starts with`, all 14+ item methods including `.keyvalue()` object `id`s and `.datetime([template])` TZ vs non-TZ errors.
     - GIN extraction soundness matrix (`jsonb_ops` & `jsonb_path_ops`): fuzz/enumerate documents including `{"a": "x"}`, `{"a": ["x"]}`, `{"a": [{"b": 1.0}]}`, nested arrays, `null`, `bool`, `1 == 1.0 == 1e0`, verifying **zero false negatives** (`Eval == true => GinPlanMatches(ExtractGinKeys(D))`) across 100+ queries!
   - Update `tests/unit/virtual_catalog_test.cpp` (`pg_type` count `33 -> 35`) and `tests/sqllogictest/suites/pg_catalog.test` (`4072 jsonpath`, `4073 _jsonpath`).
2. **Integration Tests**:
   - `tests/integration/jsonpath_sql_test.cpp`: `TypeId::JSONPATH` columns (`CREATE TABLE`, `INSERT`, `UPDATE`, `COPY`, `CAST`, `to_jsonb`, `pg_typeof`), all non-orderable/non-hashable rejections (`=`, `<`, `ORDER BY`, `GROUP BY`, `DISTINCT`, `UNION`, `MIN`/`MAX`, `PRIMARY KEY`, `UNIQUE`, `CREATE INDEX USING btree`), `@?`/`@@`, all 10 `jsonb_path_*` & `jsonb_path_*_tz` functions, `LATERAL jsonb_path_query(...) WITH ORDINALITY`, prepared `$1` compiled-path caching, and `ANALYZE` + Columnar PAX on tables containing `JSONPATH` columns (verifying zero ZoneMap/KeyCodec crashes).
   - `tests/integration/jsonpath_gin_cbo_test.cpp`: differential parity (`GinIndexScan` vs `SeqScan` with `enable_indexscan = off`) across `jsonb_ops`, `jsonb_path_ops`, expression GIN `(doc->'items')`, partial GIN `WHERE active = true`, `@?`/`@@`/`jsonb_path_exists`/`jsonb_path_match` (incl. 3-arg `vars` and prepared `$1` params), CBO rare (`GinIndexScan`) vs frequent (`SeqScan`) crossover, `REPEATABLE READ` snapshot gating, and `SERIALIZABLE` SSI.
3. **Live Wire E2E (`tests/e2e/test_jsonpath.py`)**:
   - End-to-end PostgreSQL v3 wire verification via `psycopg3`: `jsonpath` column round-trip, `pg_type` OID `4072`, `@?` / `@@`, `LATERAL jsonb_path_query(...) WITH ORDINALITY`, `EXPLAIN` GIN pushdown vs CBO `SeqScan` fallback, prepared `$1` queries, and exact SQLSTATE codes (`42601`, `2203A`, `22038`, `42883`).
4. **Sanitizers & Compile Firewalls**:
   - Full `ctest`, `ASan + UBSan` (`build-asan/`), and `python3 scripts/check_layer_deps.py` (0 errors, 0 cycles, all new TUs `<= 2,500` LOC).

---

## 7. Decisions Left to the Builder

- Exact internal bit-packing layout of `JsonPathNode` in `jsonpath_internal.hpp` (tagged union vs `std::variant` + flat index spans).
- Exact internal grouping of helper functions across `jsonpath_parser.cpp` / `jsonpath_eval.cpp` / `jsonpath_gin.cpp` as long as each TU stays cleanly under 2,500 LOC and respects the compile-firewall rules.
- Choice of implementing `EvalCastVectorized` fast path vs delegating `TEXT <-> JSONPATH` casts through `EvalCastFallbackRowLoop` (`Value::CastTo`).
- Exact numeric formatting normalization for synthesized JSONPath decimal numbers (must match `jsonb_codec.cpp`'s canonical JSONB number grammar).
