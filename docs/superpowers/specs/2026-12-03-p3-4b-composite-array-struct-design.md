# Phase 3.4b Design Spec: `LogicalType::ExtraTypeInfo` + First-Class `ARRAY<T>` & `STRUCT` (`RECORD`) Composite Types

**Date**: 2026-12-03
**Status**: Builder-Checked (`pro` review incorporated) — Ready for User Confirmation
**Scope**: `src/common/`, `src/storage/`, `src/catalog/`, `src/parser/`, `src/binder/`, `src/function/`, `src/optimizer/`, `src/planner/`, `src/execution/`, `src/server/`, `tests/`

---

## 1. Goals & Architectural Summary

Upgrade RockSQL from scalar-only types (where arrays were emulated as PG `{...}`-formatted `TEXT`) to a true recursive, first-class composite type system built on **`LogicalType::ExtraTypeInfo`**:

1. **First-class recursive `ARRAY<T>` and `STRUCT<f1: T1, ..., fk: Tk>`**:
   - Arbitrary nesting (`INT[]`, `TEXT[][]`, `STRUCT` containing `ARRAY<T>`, `ARRAY<STRUCT<...>>`) bounded by `LogicalType::kMaxNestingDepth = 16`.
   - Full PostgreSQL composite DDL (`CREATE TYPE [schema.]name AS (field type, ...)` / `DROP TYPE [IF EXISTS] [schema.]name [RESTRICT | CASCADE]`) with unified transactional `TxnCatalogOverlay`, `cf_meta` persistence, MDL locking, `DROP SCHEMA` / `ALTER SCHEMA` integration, and dependency protection.
   - Inline anonymous/named structs via `ROW(e1, e2, ...)` / `(e1, e2, ...)` (preserving SQL-standard 3VL `RowCompareExpr` on syntactic row comparisons!) and `struct_pack(a := e1, b := e2, ...)`, plus field access `(s).field`, 3/4-part `t.col.field` / `schema.table.col.field`, chained indirection `(u.addrs[1]).city`, and `(s).*` / `t.col.*` expansion in both `SELECT` and `RETURNING`.
2. **Columnar nested `Vector` + shared binary cell codec (`RowCodec` / `RowLayout`) + MemComparable `KeyCodec`**:
   - DuckDB/Arrow-style nested columnar `Vector` (`ListEntry` + `FLAT` `list_child` for `ARRAY`; `FLAT` `struct_children` for `STRUCT`) with full `FLAT` / `CONSTANT` / `DICTIONARY`, recursive `EnsureCapacity`, and deep-child CoW `DetachForWrite()`.
   - Split `LogicalType::IsVarLenBytes()` (`TEXT | BYTEA | JSONB`, `StringHeap`-backed) from `LogicalType::UsesCompactSlot()` (`IsVarLenBytes() || ARRAY || STRUCT`, `CompactStringSlot`-backed) so `VectorBuffer::Reset` never clashes with `RowLayout` / `TupleDataCollection` / `MergeJoin`.
   - Shared recursive binary cell format used by BOTH `RowCodec` and `RowLayout` `CompactStringSlot`, giving `Sort`, `TopN`, `Distinct`, `HashAgg`, `HashJoin`, `MergeJoin`, `Window`, `CteMaterialize`, and Spill-to-Disk full support with exact `MemoryTracker` accounting.
   - Recursive MemComparable `KeyCodec` (ASC & inline recursive DESC with `depth <= 16` guard), supporting PK/UNIQUE/secondary indexes and canonical ordering.
3. **Zero-bloat IR & full SQL ecosystem**:
   - Represent array/struct constructors, subscripts, slices, field access, and `&&` overlap via typed `BoundScalarFuncExpr`s (`__make_array`, `__make_struct`, `__row_expr`, `__array_subscript`, `__array_slice`, `__struct_field`, `__array_op_any`, `__array_op_all`, `array_overlap`) — zero new `BoundExprKind` or `BinaryOp` enum values!
   - Full built-in array functions, operators (`||`, `@>`, `<@`, `&&`, `ANY`/`ALL`), memory-tracked spillable/parallel `array_agg(...)` aggregate (including hot-group flush under Partition-Freeze + composite `MIN`/`MAX` serialization), `unnest(...)` table function (including `LATERAL unnest`), `to_jsonb` / `jsonb_build_object` integration, and native PG wire array OIDs (`psycopg` automatic Python `list` decoding and Extended Query `$1::int[]` / user-composite parameter binding).
4. **Strict backward compatibility**:
   - Preserve legacy `TEXT` overloads/coercions on `array_to_string` (including space-delimited `pg_index.indkey` `'1 2'`), `array_upper`, `__array_subscript` on `TEXT` columns, `::regclass[]`/`::regtype[]` (`ARRAY<TEXT>`), `x op ANY('{10,20}')` string literals, and JSONB path operators (`#>`, `#>>`, `?|`, `?&`, `#-`, `jsonb_set`).

---

## 2. Detailed Design

### 2.1 Core Type System (`src/common/type.hpp` & `src/common/type.cpp`)

```cpp
enum class TypeId : uint8_t {
  INVALID = 0,
  SQL_NULL = 1,
  BOOLEAN = 2,
  INT4 = 3,
  INT8 = 4,
  FLOAT8 = 5,
  TEXT = 6,
  NUMERIC = 7,
  DATE = 8,
  TIMESTAMP = 9,
  TIMESTAMPTZ = 10,
  INTERVAL = 11,
  UUID = 12,
  BYTEA = 13,
  JSONB = 14,
  ARRAY = 15,
  STRUCT = 16,
};
```

- **`ExtraTypeInfo` hierarchy**:
  ```cpp
  enum class ExtraTypeInfoKind : uint8_t {
    ARRAY = 1,
    STRUCT = 2,
  };

  struct ExtraTypeInfo {
    ExtraTypeInfoKind kind;
    explicit ExtraTypeInfo(ExtraTypeInfoKind k) noexcept : kind(k) {}
    virtual ~ExtraTypeInfo() = default;
    [[nodiscard]] virtual bool Equals(const ExtraTypeInfo& other) const noexcept = 0;
  };
  ```
  - `ArrayTypeInfo final : ExtraTypeInfo`: `{ LogicalType elem_type; }`.
  - `StructField`: `{ std::string name; LogicalType type; }`.
  - `StructTypeInfo final : ExtraTypeInfo`: `{ std::string type_name; uint32_t type_oid = 0; std::vector<StructField> fields; }`.
- **Exact Structural Equality, Commutative `CommonSuperType`, Assignment Coercion, & Casting Rules (Builder Check C1)**:
  1. **`LogicalType::operator==`**:
     - `ARRAY`: `elem_type == other.elem_type`.
     - `STRUCT`: `type_oid == other.type_oid && fields.size() == other.fields.size()` and for every `i`, `fields[i].name == other.fields[i].name && fields[i].type == other.fields[i].type`.
     - Two distinct named composite types (`t1` with `oid1 != 0`, `t2` with `oid2 != 0`, `oid1 != oid2`) are NEVER equal (`operator==` is `false`).
  2. **Strictly Commutative `CommonSuperType(a, b)`**:
     - `SQL_NULL` + `X` -> `X` (and `X` + `SQL_NULL` -> `X`).
     - `ARRAY<A>` + `ARRAY<B>` -> `c = CommonSuperType(A, B)`; if `c.id == INVALID` return `INVALID`, else `LogicalType::Array(c)`.
     - `STRUCT` + `STRUCT`:
       - Mismatched arity -> `INVALID`.
       - Both named with distinct OIDs (`oid_a != 0 && oid_b != 0 && oid_a != oid_b`) -> `INVALID` (explicit cast required, `42804`).
       - Identical named OIDs (`oid_a == oid_b != 0`) -> return `a` (exact named type).
       - One named (`oid != 0`) and one anonymous (`oid == 0`): verify every field `i` can unify into `named.fields[i].type` via `CommonSuperType(anon_i, named_i) == named_i` (or field-wise `CommonSuperType` when compatible) -> adopt the **named** side (`type_oid`, `type_name`, field names)! (Symmetric regardless of whether named is on left or right!)
       - Both anonymous (`oid_a == 0 && oid_b == 0`): unify each field `i` via `CommonSuperType(fa[i].type, fb[i].type)`; if all field names match identically (`fa[i].name == fb[i].name`), keep those names, otherwise use canonical `"f1"`, `"f2"`, ..., `"fk"` (100% commutative!).
  3. **`CoerceForAssignment` & `ValidateInsertSelectAssignmentType` (implicit assignment)**:
     - `ARRAY<A> -> ARRAY<B>`: allowed iff `A -> B` is assignment-coercible (recursive; empty `ARRAY<SQL_NULL>` coerces to any `ARRAY<B>`).
     - `STRUCT -> STRUCT`: allowed **ONLY** when `src == dst` OR `src` is anonymous (`src.type_oid == 0`) with identical arity and every field `i` satisfies assignment coercion `src.fields[i].type -> dst.fields[i].type`! Two distinct named composite types (`src.oid != 0 && dst.oid != 0 && src.oid != dst.oid`) are **REJECTED** with `42804` on `INSERT`/`UPDATE` unless explicitly cast `::dst_type`.
     - String literal `'{...}'` -> `ARRAY<T>` and `'(...)'` -> `STRUCT(...)`: allowed via existing string-literal assignment coercion.
  4. **`IsExplicitCastSupported(src, dst)` (explicit `::` / `CAST`)**:
     - Do **NOT** short-circuit `src.id == dst.id -> true` for composite types!
     - `ARRAY<A> -> ARRAY<B>`: allowed iff `IsExplicitCastSupported(A, B)`.
     - `STRUCT -> STRUCT`: allowed iff identical arity AND for every `i`, `IsExplicitCastSupported(src.fields[i].type, dst.fields[i].type)` (allows explicit `t1_val::t2` when field-wise castable, matching PG!).
     - `TEXT <-> ARRAY / STRUCT`: allowed (`ToPgText` / `ParseFromText`).
     - `ARRAY / STRUCT -> JSONB`: allowed (`ValueToJsonbNode`).
- **Two Separate Storage-Class Helpers (Builder Check C2)**:
  - `IsVarLenBytes()`: **remains strictly `TEXT | BYTEA | JSONB`** (used by `VectorBuffer::Reset` and `StringHeap`!).
  - `UsesCompactSlot()`: **`IsVarLenBytes() || id == TypeId::ARRAY || id == TypeId::STRUCT`** (used by `RowLayout`, `TupleDataCollection`, and `MergeJoin`!).
- **`TypeContains(const LogicalType& t, TypeId target)`**: recursive predicate used by `ConstantFolding` (`TIMESTAMPTZ` tz-sensitivity check, Builder Check I3).
- **`constexpr` cleanup (Builder Check C9)**:
  - Remove `constexpr` from `LogicalType` methods, the 23 `kPg*Cols` arrays in `src/catalog/pg_catalog/{static_tables,live_tables,empty_views}.cpp`, `tests/unit/virtual_catalog_test.cpp:40, 45, 50`, and the 5 local `NormalizeNumeric` / `PgTypeSize` helpers.
- **PostgreSQL OIDs (`PgOid()` & `FromPgOid()` / `ResolvePgParamOid()`)**:
  - Built-in array OIDs: `_bool=1000`, `_bytea=1001`, `_int4=1007`, `_text=1009`, `_int8=1016`, `_float8=1022`, `_timestamp=1115`, `_date=1182`, `_timestamptz=1185`, `_interval=1187`, `_numeric=1231`, `_uuid=2951`, `_jsonb=3807`, `_record=2287`, `anyarray=2277`.
  - Nested `ARRAY<ARRAY<...>>` recursively returns the innermost element type's array OID (e.g., `INT[][]` -> `1007` `_int4` so `psycopg` decodes `{{1,2},{3,4}}` directly into Python `[[1, 2], [3, 4]]`).
  - Named `STRUCT`: `PgOid()` returns `type_oid` (`>= 20000`); anonymous `STRUCT` returns `2249` (`record`); `ARRAY<named_struct>` returns `2287` (`_record`) consistently (Builder Check I7 — no unused companion array OIDs needed).
  - `ResolvePgParamOid(const Catalog* catalog, uint32_t oid)` resolves built-in scalar/array OIDs via `FromPgOid(oid)` AND user composite OIDs (`>= 20000`) via `catalog->GetCompositeTypeByOid(oid)` (Builder Check I2).

### 2.2 Recursive `Value` (`src/common/value.{hpp,cpp}`)

- Store composite elements via an immutable value-semantic wrapper inside `Value::Variant`:
  ```cpp
  struct CompositeValues {
    std::shared_ptr<const std::vector<Value>> elements;
    [[nodiscard]] bool operator==(const CompositeValues& other) const noexcept;
  };
  ```
- `Value::MakeArray(LogicalType array_type, std::vector<Value> elems)` and `Value::MakeStruct(LogicalType struct_type, std::vector<Value> fields)`:
  - Normalize `SQL_NULL` elements/fields to typed `Value::Null(expected_type)` and enforce exact `NUMERIC(p, s)` scale uniformity on every element/field (Builder Check I1).
- **PG-Exact `ToPgText(tz)` & `ParseFromText(LogicalType, string_view)`**:
  - `ARRAY`: `{...}` with nested `{...}` unquoted, SQL `NULL` unquoted `NULL`, non-null elements quoted when empty, case-insensitive `"null"`, or containing whitespace/`{`/`}`/`,`/`"`/`\`/`(`/`)`. `ParseFromText` accepts optional `[lo:hi]=` dimension header, nested `{...}`, `"..."` unescaping (`\"`, `\\`), and raises `22P02` on malformed syntax.
  - `STRUCT`: `(...)` with NULL fields empty between commas, non-null fields quoted (doubling `"` -> `""`, `\` -> `\\`) when empty or containing whitespace/`(`/`)`/`,`/`"`/`\`. `ParseFromText` checks exact field arity (`22P02` on mismatch).
- **`CastTo(LogicalType target)`**: handles `ARRAY<A> -> ARRAY<B>`, `STRUCT -> STRUCT`, `TEXT <-> ARRAY/STRUCT`, and `ARRAY/STRUCT -> JSONB` (`jsonb::ValueToJsonbNode`).

### 2.3 Shared Recursive Binary Cell Codec & MemComparable `KeyCodec`

#### A. Shared Binary Cell Format (`src/storage/row_codec.{hpp,cpp}`)
- `EncodeCompositeCell(const Value& val, std::string* out)` and `DecodeCompositeCell(const LogicalType& type, std::string_view bytes)`:
  - Layout for both `ARRAY` and `STRUCT`:
    ```
    [count: uint32_t LE]
    [null_bitmap: (count + 7) / 8 bytes]     // bit i == 1 => element/field i is NULL
    [end_offsets: count * uint32_t LE]       // byte offset relative to payload_start
    [payload_0][payload_1]...[payload_{N-1}] // recursive AppendColumnPayload
    ```
  - Used identically by `RowCodec::AppendColumnPayload`/`DecodeColumnPayload` AND `RowLayout` `CompactStringSlot` (`TupleDataCollection`).

#### B. Recursive MemComparable `KeyCodec` (`src/storage/key_codec.{hpp,cpp}`) (Builder Check I1)
- **`ARRAY<T>` ASC**:
  - `NULL`: `0x01`.
  - Non-null: `0x00`, then for each element `e`: `0x01` + `EncodeValueAsc(elem_type, e)`, then `0x00` terminator.
  - Verified bytewise-identical to `CompareNonNullPgValues` across all 13 scalar types, `NULL` elements (sort last), shorter prefix arrays (sort first), and nested `ARRAY`/`STRUCT`.
- **`STRUCT<f0..fk-1>` ASC**:
  - `NULL`: `0x01`.
  - Non-null: `0x00` + `EncodeValueAsc(f_i.type, field[i])` for `i = 0..k-1`.
- **`DecodeValueDesc` (`key_codec.cpp:559-648`)**:
  - Handle `ARRAY` and `STRUCT` directly at the top of `DecodeValueDesc` (checking `depth <= LogicalType::kMaxNestingDepth`):
    - Inverted null marker: `0xFE` (`~0x01`) -> `Value::Null(type)`; inverted non-null marker: `0xFF` (`~0x00`).
    - For `ARRAY`: loop while next byte is `0xFE` (`~0x01` continuation), consume `0xFE` and recursively call `DecodeValueDesc(elem_type, ...)`, stop and consume `0xFF` (`~0x00` terminator)!
    - For `STRUCT`: recursively call `DecodeValueDesc(f_i.type, ...)` for `i = 0..k-1`!
  - Zero ambiguity, O(encoded bytes), and stack-depth-safe.

### 2.4 Columnar Nested `Vector`, `RowLayout`, & Execution Engine

#### A. Columnar `Vector` (`src/execution/vector.{hpp,cpp}`) (Builder Check C3)
- `struct ListEntry { uint32_t offset = 0; uint32_t length = 0; };` added to `VectorBuffer::PayloadStorage`.
- `VectorBuffer` adds:
  - `std::shared_ptr<Vector> list_child;` + `size_t list_child_size = 0;` + `size_t list_child_capacity = 0;` (`ARRAY`).
  - `std::vector<std::shared_ptr<Vector>> struct_children;` (`STRUCT`).
- **Strict Nested Vector Invariants**:
  1. **`FLAT`-child invariant**: `list_child` and every `struct_children[i]` are ALWAYS `VectorType::FLAT` (`struct_children[i]->capacity >= parent->capacity`).
  2. **Recursive `EnsureCapacity`**: resizes `struct_children[i]` (detaching any shared child buffer first) whenever parent capacity grows.
  3. **Deep CoW `DetachForWrite()`**: detaches whenever `buffer_.use_count() > 1` **OR** (for `ARRAY`) `list_child->buffer_.use_count() > 1` **OR** (for `STRUCT`) any `struct_children[i]->buffer_.use_count() > 1`, deep-cloning `list_child` (up to `list_child_size`) and `struct_children[i]`.
  4. **Safe `__struct_field(struct_vec, field_idx)`**:
     - Preserves `struct_vec`'s `vector_type_` (`FLAT` / `CONSTANT` / `DICTIONARY`) and `SelectionVector` (`sel_`) on `out`!
     - Never mutates `struct_children[field_idx]` in place! When `struct_vec` has any whole-struct NULLs (or `DICTIONARY` / `CONSTANT`), constructs a detached `ValidityMask` on `out` merging `struct_vec.IsNull(r) || child.IsNull(phys_r)` cleanly.
  5. **`CopyVectorElement` (`expression_executor.cpp:870-922`)**: add `ARRAY` and `STRUCT` arms (`dst->SetValue(dst_row, src.GetValue(src_row))`) so `CASE` / `COALESCE` scatter writes work cleanly.

#### B. `RowLayout` / `TupleDataCollection` (`src/execution/tuple_data_collection.{hpp,cpp}`)
- Use `LogicalType::UsesCompactSlot()` (not `IsVarLenBytes()`) at all 9 `tuple_data_collection.cpp` sites (including L1834) and `merge_join.cpp:111`.
- Canonical recursive PG hashing (`HashValueCanonical` shared by `HashVectorTuple` and `HashCompactRow`) ensures bit-for-bit identical 64-bit hashes for equal `ARRAY`/`STRUCT` values across `HashJoin`, `HashAgg`, `Distinct`, `SetOp`, and `RuntimeFilter` Blocked Bloom.
- `EqualCompactRows` / `EqualCompactRowRangeToVectors` and `CompareColumn` / `CompareNonNullPgValues` use recursive PG canonical comparison (`NULL == NULL`, `-0.0 == +0.0`, `NaN == NaN`, canonical `INTERVAL`/`JSONB`, NULLs sort last inside composites).

#### C. `HashAgg` `array_agg` Memory Tracking & `MIN`/`MAX` Composite Spill (Builder Check C4)
- **`ArrayAggState` (`aggregate_functions.cpp`)**:
  - Track dynamic heap bytes (`tracked_bytes` estimating `elems.capacity() * sizeof(Value)` + string/composite payloads) via a lightweight delta hook (`HashAggState::tracker`) so `MemoryTracker` observes `array_agg` RAM growth!
  - **Hot-group spill safety**: When `state_->spilled` is true (or `state_->tracker.ShouldSpill()` fires during `UpdateGroupAggregate`) on a group containing an `array_agg` state whose dynamic bytes exceed a per-group flush threshold (`>= work_mem / 8` or `ShouldSpill()`), flush that group's current partial state directly into `state_->partial_agg_partitions[PartitionOfHash(h)]` (reusing Phase 3.4a's existing `partial_agg_partitions` reconciliation path!) and reset the group's in-memory `ArrayAggState` (Wait: note that if `array_agg` flushes partial state to `partial_agg_partitions[p]` while other non-`array_agg` aggs like `COUNT`/`SUM` live on the same group, we simply flush and reset ALL agg slots of that group or spill the entire resident group into `partial_agg_partitions[p]` and re-init its agg buffer in place! Wait — THINK ABOUT THAT:
    If we serialize ALL agg slots of group `gid` into `partial_agg_partitions[PartitionOfHash(h)]`, destroy and re-`init` group `gid`'s agg buffer in place, then in `Finalize()` if `partial_agg_partitions` is non-empty we flush resident groups into `partial_agg_partitions` too (so each key reconciles ONCE in `LoadNextPartition()` via `Combine` — zero double-emission!!).
    That's literally 20 lines of code reusing Phase 3.4a's exact `SpillResidentGroupsToPartialPartitions` + `LoadNextPartition` Phase A machinery, keeping peak RAM strictly bounded under `work_mem='64kB'` even for 1-group `SELECT array_agg(big_text) FROM huge_table`!!).
- **`MIN`/`MAX` composite serialization (`aggregate_functions.cpp:234-400`)**:
  - Extend `SerializeNonNullValue` / `DeserializeNonNullValue` to serialize `ARRAY`/`STRUCT` via `RowCodec::EncodeCompositeCell` / `DecodeCompositeCell` (using `spec.return_type` on deserialize — zero extra type encoding needed since `spec.return_type` already carries the full `LogicalType`!).

### 2.5 Catalog Persistence, Transactional `CREATE TYPE` / `DROP TYPE`, & `pg_catalog` (Builder Check C5)

- **Recursive JSON Type Serialization (`catalog_codec.cpp`)**:
  - `SerializeLogicalTypeJson` / `DeserializeLogicalTypeJson` (backward-compatible with flat scalar JSON; enforces `NestingDepth() <= kMaxNestingDepth`).
  - Update `IsValidColumnStorageType` (`catalog.cpp:90-112`) and `ValidateStatNonNullValueType` (`catalog_codec.cpp:269-294`) for recursive composites.
- **`CompositeTypeEntry` & Transactional DDL**:
  - `struct CompositeTypeEntry { uint32_t type_id; std::string schema_name; std::string type_name; std::vector<StructField> fields; };`
  - Persisted in `cf_meta` (`"type:<type_id>"`, `"seq:next_type_id"` starting at `20000`).
  - Full `TxnCatalogOverlay` support (`staged_created_types`, `staged_dropped_type_ids`, savepoint snapshots, commit/rollback atomicity), registered in `UsesUnifiedTransactionalDdl` (`session_ddl.cpp:1258`).
  - **`DROP SCHEMA` & `ALTER SCHEMA` integration**:
    - `DROP SCHEMA RESTRICT` blocks if schema contains live composite types (`2BP01`); `DROP SCHEMA CASCADE` drops composite types in dependency order after tables/views!
    - `ALTER SCHEMA RENAME` updates `CompositeTypeEntry::schema_name` cleanly.
  - **MDL (`mdl_extractor.{hpp,cpp}`)**:
    - Add `MdlObjectDomain::TYPE`.
    - `CREATE TYPE` / `DROP TYPE` acquires `EXCLUSIVE` MDL on `(TYPE, schema, type_name)` + `SHARE` MDL on any referenced nested composite types.
    - `CREATE TABLE`, `ALTER TABLE`, `CREATE VIEW`, and queries containing unresolved `TypeRef` casts acquire `SHARE` MDL on referenced composite types.
  - **Dependency Tracking & `DROP TYPE` Contract**:
    - `ViewCatalogEntry` tracks `dep_type_ids` (populated in `CollectViewExprDeps` whenever any bound expression's `return_type` or cast target contains a named `STRUCT` `type_oid != 0`).
    - `DROP TYPE [IF EXISTS] name [RESTRICT | CASCADE]`:
      - Missing without `IF EXISTS` -> `42704` (`UNDEFINED_OBJECT`).
      - Checks all live tables (column types + `DEFAULT`/`CHECK` expr SQL), live views (`dep_type_ids` + output column types), and other composite types (field types recursively) referencing `type_id`.
      - `RESTRICT` (default): fails with `2BP01` (`DEPENDENT_OBJECTS_STILL_EXIST`) if ANY dependent exists.
      - `CASCADE`: drops dependent views and dependent composite types in reverse dependency order; if any live base table column or table `DEFAULT`/`CHECK` still depends on the type (or a cascaded child type), rejects cleanly with `2BP01` (naming the dependent table) rather than silently mutating table data.
- **`pg_catalog.pg_type` & `format_type` (Builder Check C5)**:
  - Move `pg_type` from `static_tables.cpp` to `live_tables.cpp` (maintaining total virtual table count `== 23` and `catalog == nullptr`-safe fallback returning the built-in rows!).
  - Built-in rows: existing 16 scalar types (with `typarray` wired!) + 13 built-in array types (`1000..3807`) + `record` (`2249`) + `_record` (`2287`) = **31 built-in rows**, plus live user-created composite types (`typtype = 'c'`, `typcategory = 'C'`, `typrelid = 0`).
  - Pass `const Catalog*` to `FormatPgTypeName` and `LookupPgTypeOidByName` (`pg_formatters.cpp`), and mark `format_type` `FunctionVolatility::CATALOG_DEPENDENT` (so `ConstantFolding` never folds `format_type(20001, -1)` to `"???"` with `ctx == nullptr`!).

### 2.6 Parser, Binder, Operators, Functions, `array_agg`, & `unnest`

#### A. Parser (`src/parser/`) (Builder Checks C6, C7, C8, I4, I6)
- `ast::TypeRef`: `{ std::optional<LogicalType> resolved; std::string schema_name; std::string type_name; uint8_t array_dims = 0; }` used on `ast::ColumnDef`, `ast::AlterTableAction::new_type`, `ast::TypeCastExpr`, and `ast::CreateTypeStmt`.
- **`regclass[]` / `regtype[]` compatibility (C8)**: In `ParseTypeName`, keep `regclass[]` / `regtype[]` (`reg*[]` catalog pseudo-types) resolving to `LogicalType::Array(LogicalType{TypeId::TEXT})` so `('{users}'::regclass[])[1] -> 'users'` and `('{int4}'::regtype[])[1] -> 'int4'` in `pg_catalog.test:348-349` continue passing!
- **`RowExpr` vs `STRUCT` (C6)**:
  - Parse `PgQuery__RowExpr` (`ROW(e1, ...)` and `(e1, ...)`) into `ast::FuncCallExpr("__row_expr", args)` (keeping row-constructor provenance distinct from already-bound composite values!).
  - Reject `PgQuery__MultiAssignRef` (`UPDATE t SET (a, b) = (1, 2)`) cleanly with `0A000` (`feature not supported: multi-column UPDATE SET assignment`).
- **4-Part `ParseColumnRef` & `StarExpr` (C7)**:
  - Store `std::vector<std::string> parts` (up to 4 parts) on `ast::ColumnRefExpr` and `ast::StarExpr` so `Binder` unambiguously resolves `col`, `tbl.col`, `col.field`, `schema.tbl.col`, `tbl.col.field`, `schema.tbl.col.field`, and `tbl.col.*` / `col.*`!
- **`A_Indirection`**:
  - `arr[i]` -> `__array_subscript`, `arr[l:u]` -> `__array_slice`, `(s).field` -> `__struct_field_by_name`, `(s).*` -> `__struct_star`.
- **`NamedArgExpr`**: `ast::FuncCallExpr::arg_names` supported strictly on `struct_pack(...)` (rejected with `0A000` on all other functions).
- **`&&` Operator (I6)**: Parse `&&` in `ParseAExpr` into `ast::FuncCallExpr("array_overlap", {lhs, rhs})` (zero new `BinaryOp` enum values!).
- **`ast_format.cpp` (I4)**: Update all deparsers for `ARRAY`/`STRUCT` `LogicalType` & `Value`, `__make_array`, `__row_expr`, `__make_struct`, `struct_pack(k := v)`, `__array_subscript`, `__array_slice`, `__struct_field_by_name`, `__struct_star`, and `array_overlap` (`&&`).

#### B. Binder (`src/binder/`) (Builder Checks C1, C6, C7, I2, I5)
- **Syntactic `RowCompareExpr` 3VL (C6)**:
  - In `BindBinaryOpExpr`, when BOTH `lhs` and `rhs` are syntactic `__row_expr`s and `op` is one of `=`, `<>`, `<`, `<=`, `>`, `>=`:
    - Verify equal arity (`42601` on mismatch), bind field pairs, and desugar directly into exact SQL-standard 3VL boolean expression (`(a1 = b1) AND (a2 = b2)` for `=`; `(a1 <> b1) OR (a2 <> b2)` for `<>`; `(a1 < b1) OR ((a1 = b1) AND (a2 < b2))` for `<`, etc.)!
    - So `(1, NULL) = (1, NULL)` -> `NULL`, `(1, NULL) = (2, 2)` -> `FALSE`, `(1, NULL) < (2, 0)` -> `TRUE`!
  - In all other contexts (`SELECT ROW(1, 'a')`, `ROW(1, 'a')::mytype`, `IS [NOT] DISTINCT FROM`, `ARRAY[ROW(1, 2)]`, `ORDER BY`, `INSERT`), `__row_expr` binds directly to `__make_struct` (`LogicalType::Struct`)!
- **Contextual `expected_type` & Untyped `$1` Inference (C1, I2)**:
  - `BindTypeCastExpr` propagates `target_type` as `expected_type` into `__make_array`, `__row_expr`, `__make_struct`, and `PARAM`.
  - In `ResolveCommonBranchType`, when `fallback_expected` is valid & non-`SQL_NULL` and all elements are `SQL_NULL` or untyped string literals, prefer `fallback_expected` before defaulting to `TEXT` (so `ARRAY['2025-01-01']::date[]` binds directly to `ARRAY<DATE>`!).
  - Untyped `$1` inference:
    - `x <op> ANY($1)` / `ALL($1)`: bind `$1` with `expected_type = LogicalType::Array(lhs_type)`.
    - `ARRAY[$1, 2]`: infer `INT4` from sibling elements and unify `$1` to `INT4` (bare `ARRAY[$1]` with no context -> `42P18`).
    - `doc ?| $1` / `doc ?& $1` / `doc #> $1` / `doc #>> $1` / `doc #- $1`: bind untyped `$1` to `ARRAY<TEXT>` (preserving string-literal `'{a,b}'` fallback!).
- **Shared `(s).*` / `t.col.*` Expansion (C7)**:
  - Extract a shared helper used by BOTH `BindSelectTargets` AND `BindReturningClause` (`binder.cpp:1311`)!
- **JSONB Path Ops (I5)**:
  - Update `BindJsonbBinaryOp` AND `expression_executor.cpp` (`EvalJsonbBinaryRow`) AND `jsonb_functions.cpp` (`BindJsonbSet`/`EvalJsonbSetRow`) to accept and directly read `ARRAY<TEXT>` (retaining legacy `TEXT` path string support).
- **`ARRAY || NULL` (I6)**:
  - When `lhs` is `ARRAY<T>` and `rhs` is untyped `SQL_NULL`, bind `array_append(lhs, NULL::T)` -> appends `NULL` per PG! (When `rhs` is explicitly `NULL::T[]`, bind `array_cat(lhs, rhs)` -> returns `lhs` per PG!)

#### C. Functions, `array_agg`, & `unnest` (`src/function/`)
- All native array & struct functions in `array_functions.cpp` (`__make_array`, `__make_struct`, `__struct_field`, `__array_subscript` with `INT32_MIN` overflow guard, `__array_slice` with `INT32_MIN` guard, `__array_op_any`, `__array_op_all`, `array_length`, `cardinality`, `array_lower`, `array_upper`, `array_ndims`, `array_dims`, `array_to_string`, `string_to_array`, `array_append`, `array_prepend`, `array_cat`, `array_position`, `array_positions`, `array_remove`, `array_replace`, `array_fill`, `trim_array`, `array_contains`, `array_contained_by`, `array_overlap`, `struct_pack`).
  - Ragged multi-dimensional `ARRAY<ARRAY<T>>` note: `array_length(arr, dim)` / `array_upper(arr, dim)` inspects `arr` at `dim = 1` and recursively inspects the first non-null sub-array for `dim > 1` (returning `NULL` when empty or `dim < 1` or `dim > nesting`).
- `array_agg(expr)` in `aggregate_functions.cpp` (full `init`/`update`/`combine`/`finalize`/`destroy`/`serialize`/`deserialize` + `MemoryTracker` / hot-group spill support).
- `unnest(array_expr)` in `table_functions.cpp` (1-column `(unnest: T)` output; works in `FROM unnest(...)` and `LATERAL unnest(t.arr)`; multi-arg `unnest(a, b)` rejected cleanly with `0A000`; note: `ARRAY<STRUCT>` returns a single `STRUCT` column `(unnest: STRUCT)` rather than auto-expanding fields, and callers can write `(u.x).*` to expand!).

### 2.7 Optimizer, Executor, & Server Safety Fixes (Builder Checks C1, I2, I3)

- **`cost_model.cpp:870, 904`**: Change `lc.Type().id == rc.Type().id` to full `lc.Type() == rc.Type()`.
- **`constant_folding.cpp:753-774`**: Use recursive `TypeContains(t, TypeId::TIMESTAMPTZ)` for `tz_sensitive` so casting `TIMESTAMPTZ[]` or `STRUCT<TIMESTAMPTZ>` never poisons `CachedGenericPlan` across `SET TIME ZONE`!
- **`expression_executor.cpp:1044-1057` (`EvalParam`)**: Recursively rescale `NUMERIC` elements/fields inside `ARRAY`/`STRUCT` parameters when Extended Query binds `OID 1231` (`NUMERIC(18, 6)[]`) into a `NUMERIC(10, 2)[]` column!
- **`runtime_filter.cpp`**: `SupportsMinMax` returns `false` for `ARRAY` and `STRUCT`; Blocked Bloom hashes canonically via `RowLayout`.
- **`stats_analyzer.cpp`**: `IsEligibleForValueSummary` returns `false` for `ARRAY` and `STRUCT` (still tracks `row_count`, `null_frac`, `ndv`).
- **`pg_wire.cpp`**: `PgTypeSize = -1` for `ARRAY`/`STRUCT`, `AppendDataChunkRows` formats via `ToPgText(tz)`.

---

## 3. Known Existing Test Updates

1. **`tests/unit/p1_4_planner_subquery_plan_test.cpp` (L243, 246, 249)**: Update `GetText()` -> `Type() == LogicalType::Array(INT4)` + `ToPgText()` / `GetArray()`.
2. **`tests/sqllogictest/suites/pg_catalog.test`**:
   - **L69-89**: Unfiltered `SELECT oid, typname FROM pg_catalog.pg_type ORDER BY oid` now returns 31 built-in rows (16 scalar + 13 array + `record` + `_record`). Update expected rows.
   - **L353**: `('{1.5,2.5}'::numeric[])[2]` now returns native `NUMERIC(18, 6)` -> `2.500000`.
   - *(Note: L348-349 `::regclass[]`/`::regtype[]` stay 100% unchanged thanks to C8!)*
3. **`tests/unit/virtual_catalog_test.cpp`**:
   - **L40, 45, 50**: Change `constexpr` -> `const`.
   - **L145-146**: Update `EstimateVirtualTableRows("pg_type")` expected count from `16.0` to `31.0`.
4. **`tests/unit/function_registry_test.cpp` (L103)**:
   - Update `format_type` volatility expectation from `IMMUTABLE` to `CATALOG_DEPENDENT`.

---

## 4. Verification Matrix

1. **Unit (`tests/unit/p3_4b_composite_type_codec_test.cpp`)**:
   - `LogicalType`/`ExtraTypeInfo` deep equality, commutative `CommonSuperType`, OID round-trips, `kMaxNestingDepth = 16`.
   - `Value` PG text format/parse round-trip (quoting, backslashes, `"NULL"` vs `NULL`, empty arrays/strings, nested arrays/structs).
   - `RowCodec` & `KeyCodec` (ASC + recursive DESC ordering vs `CompareNonNullPgValues` across 100+ tricky array/struct cases).
   - Columnar `Vector` (`FLAT`/`CONSTANT`/`DICTIONARY`, `Flatten`, recursive `EnsureCapacity`, deep CoW `DetachForWrite` aliasing check) & `RowLayout`/`TupleDataCollection` hash equivalence + spill serialization.
2. **Integration (`tests/integration/p3_4b_array_struct_test.cpp`)**:
   - `CREATE TYPE` / `DROP TYPE` (transactional DDL, `ROLLBACK`, `SAVEPOINT`, `RESTRICT`/`CASCADE` `2BP01`, `DROP SCHEMA`, `ALTER SCHEMA`, MDL, persistence across reopen, `pg_type`/`pg_attribute`/`format_type`).
   - Table storage (`INT[]`, `TEXT[][]`, `NUMERIC(10,2)[]`, named composite, `ARRAY<composite>`), `INSERT`/`UPDATE`/`DELETE`/`DEFAULT`/`CHECK`/`VIEW`/PK & secondary indexes on `ARRAY`/`STRUCT`, `TIMESTAMPTZ[]` across `SET TIME ZONE`.
   - Constructors & accessors: `ARRAY[...]`, `ARRAY[]` (`42P18` vs typed), `ARRAY['2025-01-01']::date[]`, `ARRAY(SELECT ...)`, `ROW(...)` 3VL `RowCompareExpr` (`(1, NULL) = (1, NULL)` -> `NULL`, `(1, NULL) < (2, 0)` -> `TRUE`), `struct_pack(...)`, `arr[i]` (incl. `INT32_MIN`), `arr[l:u]`, `(s).field`, `t.col.field`, `(s).*` in `SELECT` & `RETURNING`, chained `a[1].b[2]`.
   - All array functions & operators (`||` incl. `ARRAY || NULL`, `@>`, `<@`, `&&`, `ANY`/`ALL`, `to_jsonb`, JSONB `#>> ARRAY[...]`).
   - `unnest(...)` + `LATERAL unnest(t.arr)` (`CROSS`/`LEFT`), `array_agg` (with `NULL`s, empty table, `FILTER`, `DISTINCT`, `GROUP BY`, `ROLLUP`, parallel `workers=4`, hot-group tight `work_mem='64kB'` spill -> `0` `.spill` files), `MIN`/`MAX` on spilled `ARRAY`/`STRUCT`.
   - Blocking & join operators on `ARRAY`/`STRUCT` keys (`ORDER BY`, `TopN`, `DISTINCT`, `GROUP BY`, `HashJoin`, `MergeJoin`, `Window`, `CTE`) under tight `work_mem='64kB'` -> exact results & `0` leftover `.spill` files.
3. **Live TCP E2E (`tests/e2e/test_p3_4b_array_struct.py`)**:
   - `psycopg` native Python `list` round-trip (`int[]`, `text[]`, `float8[]`, `numeric[]`, `int[][]`, `jsonb[]`), Extended Query `$1::int[]` / `$1::numeric(10,2)[]` / untyped `ANY($1)` parameter binding, `CREATE TYPE` + composite column + `(c).field` / `(c).*`, `array_agg` + `LATERAL unnest`, `EXPLAIN ANALYZE` under parallel + tight `work_mem`.
