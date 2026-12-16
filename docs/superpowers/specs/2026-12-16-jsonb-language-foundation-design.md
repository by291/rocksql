# Stage 1 Design: PostgreSQL-Compatible JSONB Language Foundation & Zero-DOM Mutation Kernel

**Date**: 2026-12-16
**Status**: Ready for Approval (Builder Check Passed)
**Scope**: Stage 1 of RockSQL's 5-Stage SQL Document Database Roadmap

---

## 1. Intent & Context

RockSQL is expanding into a full PostgreSQL-compatible SQL document database built directly on top of its existing MVCC/SSI row store, vectorized execution engine, and 19-module acyclic C++20 architecture. The overall roadmap spans 5 independent stages:

1. **Stage 1 (This Design)**: JSONB language completeness + reusable engine foundations (Zero-DOM binary mutation kernel, `TableFunction` `WITH ORDINALITY` & `coldeflist`, type-dispatched subscript read & DML assignment, spillable JSONB aggregates, `IS JSON` predicate).
2. **Stage 2**: Document indexing & optimizer integration (`USING gin` with `jsonb_ops`/`jsonb_path_ops`, expression & partial B-Tree indexes, `GENERATED ALWAYS AS` columns, `ANALYZE` statistics & CBO selectivity).
3. **Stage 3**: SQL/JSON Path engine (`@?`, `@@`, `jsonb_path_*` + GIN pushdown).
4. **Stage 4**: PostgreSQL 17/18 Standard SQL/JSON (`JSON_TABLE`, `JSON_VALUE`, `JSON_QUERY`, `JSON_EXISTS`).
5. **Stage 5**: Large-document out-of-line storage separation (BlobDB / TOAST-style storage) building on Stage 1's Zero-DOM mutation kernel.

### Why Build Reusable Foundations in Stage 1?

RockSQL already has canonical self-contained Binary `JSONB` (`src/common/types/jsonb_utils.hpp`), zero-DOM read operators (`->`, `->>`, `#>`, `#>>`, `@>`, `<@`, `?`, `?|`, `?&`), MemComparable B-Tree encoding, implicit `LATERAL` table functions, and spillable `AggregateFunction` execution. However:

- Mutating operators (`jsonb_set`, `||`, `-`, `#-`) currently decode the entire binary document into a heap-allocated `JsonbNode` DOM tree and re-encode it—creating unnecessary CPU/memory overhead and conflicting with Stage 5's large-document low-write-amplification goal.
- `RangeFunction` rejects `WITH ORDINALITY` and `coldeflist` (`AS alias(c1 t1, ...)`), blocking both standard JSONB expansion/record functions and Stage 4's `JSON_TABLE` patterns.
- `UPDATE` / `ON CONFLICT DO UPDATE` reject `ResTarget.indirection`, blocking PG 14+ `SET doc['a']['b'] = ...`.
- Essential document query primitives (`jsonb_each(_text)`, `jsonb_array_elements(_text)`, `jsonb_object_keys`, `jsonb_to_record(set)`, `jsonb_populate_record(set)`, `jsonb_agg`, `jsonb_object_agg`, `jsonb_insert`, `jsonb_set_lax`, `IS JSON`) are missing.

Stage 1 installs these four engine-level foundations cleanly once, avoiding rework across Stages 2–5.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals

1. **Zero-DOM Binary JSONB Mutation Kernel**: Implement a container-slice binary patcher (`src/common/types/jsonb_patch.cpp`) that reconstructs only containers along the modified root-to-target path(s) (`O(depth)`) and bulk-`memcpy`s all untouched sibling subtrees without constructing `JsonbNode` DOM trees. Support both single-path operations and **batched multi-path assignment** (for `UPDATE ... SET doc['a'] = ..., doc['b'] = ...`). Migrate existing `jsonb_set`, `||`, `-`, `#-` onto this zero-DOM kernel alongside new `jsonb_set_lax`, `jsonb_insert`, and subscript assignment.
2. **First-Class `TableFunction` Infrastructure**: Add generic `WITH ORDINALITY` (appending a 1-based `INT8` `"ordinality"` column uniformly in `PhysicalTableFuncSource`) and `coldeflist` (`AS alias(col type, ...)`) propagation through `Parser` → `Binder` → `LogicalPlan` → `PhysicalPlan` → `Execution`. Deliver `jsonb_each`, `jsonb_each_text`, `jsonb_array_elements`, `jsonb_array_elements_text`, `jsonb_object_keys`, `jsonb_to_record`, `jsonb_to_recordset`, `jsonb_populate_record`, and `jsonb_populate_recordset`.
3. **Type-Dispatched Subscripting & DML Path Assignment**: Extend expression subscripting to support chained `JSONB` reads (`doc['a'][0]['b']`) alongside existing `ARRAY` subscripting, and enable `JSONB` subscript targets in `UPDATE` and `INSERT ... ON CONFLICT DO UPDATE` lowered in `Binder` to a single batched zero-DOM assignment expression per target column.
4. **Spillable JSONB Aggregates & `IS JSON` Predicate**: Implement `jsonb_agg` and `jsonb_object_agg` using `AggDynamicGrowthKind::UNBOUNDED_PER_ROW` with spill serialization, and implement PG 16+ `expr IS [NOT] JSON [VALUE | ARRAY | OBJECT | SCALAR] [WITH | WITHOUT UNIQUE KEYS]`.

### Non-Goals

- **No `TypeId::JSON` (OID 114)** and no text-JSON `json_*` / `to_json` / `row_to_json` functions (explicit decision: keep `JSONB` as RockSQL's sole native document type; avoid legacy aliases or widening every `TypeId` switch).
- **No MongoDB protocol or collection API**.
- **No general aggregate `ORDER BY`** (`jsonb_agg(x ORDER BY y)`): aggregate-level `ORDER BY` is currently unsupported engine-wide (`src/parser/parse_expr.cpp:1114`) and belongs to a separate `HashAgg`/`StreamAgg` feature.
- **No `ROWS FROM (...)`** multi-function `RangeFunction` syntax.
- **No `ARRAY` or `STRUCT` target indirection in `UPDATE` / `ON CONFLICT DO UPDATE`**: `ResTarget.indirection` on non-`JSONB` columns continues to fail with `SQLSTATE 0A000`.
- **No JSONB indexes, JSONPath, `JSON_TABLE`, or BlobDB/TOAST storage** (Stages 2–5).

### Anti-Goals

- **Zero intrusion into `PhysicalUpdate` and `PointExecutor`**: `UPDATE t SET doc['k'] = $1 WHERE id = $2` MUST continue routing through the zero-pipeline `PointExecutor` OLTP fast path without adding custom patch opcodes to `PhysicalUpdate` or `RowCodec`.
- **Zero untouched-subtree DOM decoding**: Updating one key in a 10,000-key JSONB object must not allocate `JsonbNode` objects for the other 9,999 keys.
- **Zero compile-firewall regressions**: Must pass `python3 scripts/check_layer_deps.py` with `0` SCCs, `0` warnings, `simdjson` confined to `src/common/types/jsonb_codec.cpp` (Rule 2ab), `<pg_query.h>` confined to `src/parser/` (Rule 2u), `0` `dynamic_cast`, `0` new `thread_local`, and all human-authored TUs `<= 2,500` LOC.
- **Zero untracked memory growth**: `jsonb_agg` / `jsonb_object_agg` must accurately report dynamic heap bytes and spill cleanly under tight `work_mem`.

---

## 3. Constraints & Codebase Invariants

- **Binary JSONB Layout (`src/common/types/jsonb_utils.hpp`)**: Every root and nested value is self-contained with container-relative `uint32_t` little-endian end offsets:
  - Tags: `0x01` `kNull`, `0x02` `kString`, `0x03` `kNumber`, `0x04` `kBoolFalse`, `0x05` `kBoolTrue`, `0x06` `kArray`, `0x07` `kObject`.
  - Object keys are deduplicated (last-wins) and sorted strictly in PostgreSQL `(key.size(), memcmp(key))` order (`PgJsonbKeyLess`).
  - Depth ceiling: `kMaxNestingDepth = 256` (`SQLSTATE 54000`); embedded NUL `\u0000` rejected with `22P05`; malformed JSON rejected with `22P02`.
- **Parser (`libpg-query` 18.4)**: Already parses `PgQuery__JsonIsPredicate`, `RangeFunction.ordinality`, `RangeFunction.coldeflist`, `ResTarget.indirection`, and `A_Indirection`.
- **Private Header Allowlist (`scripts/check_layer_deps.py` Rule 2ac)**: `common/types/jsonb_internal.hpp` is private to `common/types/jsonb_*.cpp`; adding `src/common/types/jsonb_patch.cpp` requires adding it to Rule 2ac's allowlist (or matching the sibling `jsonb_*.cpp` pattern).
- **LATERAL TVF Execution**: `src/binder/bind_from_join.cpp:618` already treats `FROM` table functions as implicitly `LATERAL`, lowering correlated calls to `LogicalDependentJoin` → `PhysicalDependentJoinNode`, which instantiates a fresh `PhysicalTableFuncSource` per outer row.

---

## 4. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
|---|---|---|---|
| **1. Reusable Engine Foundations + Batched Zero-DOM Kernel** | Build `jsonb_patch.cpp` (single + batched multi-path zero-DOM), native `WITH ORDINALITY` + `coldeflist` across the `TableFunc` pipeline, type-dispatched subscripting with Binder-level DML path batching, and spillable JSONB aggregates + `IS JSON`. | Touches 6 modules (~18 files), larger initial test surface; leaves zero technical debt for Stages 2–5, preserves `PointExecutor` fast path, and avoids $N\times$ document copies on multi-field `UPDATE`. | **Selected** |
| **2. Thin JSONB-Only Incremental Layer** | Single-path zero-DOM only, defer `WITH ORDINALITY`/`coldeflist` to Stage 4, reject multi-subscript `UPDATE` on the same column. | Smaller immediate diff; causes $N\times$ document copies on multi-key updates and forces revisiting the entire `TableFunc` pipeline in Stage 4. | Rejected |
| **3. Physical `UpdatePatch` Operator in `PhysicalUpdate` / `RowCodec`** | Push JSONB patches down into `PhysicalUpdate`, `PointExecutor`, and `RowCodec`. | Over-engineered: `CHECK` constraints, secondary/GIN indexes, `ChangeStream`, and `RETURNING` all require the materialized post-update `JSONB` slice anyway, doubling DML complexity for negligible gain. | Rejected |

---

## 5. Detailed Technical Design

### 5.1 Pillar 1: Zero-DOM Binary JSONB Mutation Kernel (`src/common/types/jsonb_patch.cpp`)

#### 5.1.1 Public API Additions (`src/common/types/jsonb_utils.hpp`)

Keep `JsonbNode` and existing `DecodeBinaryToNode` / `EncodeNodeToBinary` intact for `ValueToJsonbNode` and `jsonb_strip_nulls` (or optionally migrate `jsonb_strip_nulls` too—left to builder), and add pure binary-slice mutation entry points:

```cpp
enum class JsonbNullTreatment : uint8_t {
  kUseJsonNull = 0,     // 'use_json_null' (default for jsonb_set_lax)
  kRaiseException = 1,  // 'raise_exception' -> SQLSTATE 22004
  kReturnTarget = 2,    // 'return_target'
  kDeleteKey = 3,       // 'delete_key'
};

struct JsonbPathStep {
  std::string key;
  // True when originated from an integer-typed subscript (INT4/INT8);
  // distinguishes container auto-creation (`[]` vs `{}`) on NULL/missing nodes.
  bool is_int_typed = false;
  int64_t int_val = 0;
};

struct JsonbSubscriptPatch {
  // Non-empty subscript path; `has_null_step == true` marks a SQL NULL
  // subscript key (PG 14+ no-op for that patch).
  std::vector<JsonbPathStep> path;
  bool has_null_step = false;
  // Replacement binary JSONB slice. When `val_is_sql_null == true`, PG 14+
  // subscript assignment stores JSON `null` (`[0x01]`).
  std::string_view new_val_bin;
  bool val_is_sql_null = false;
};

Result<std::string> BinaryJsonbSet(std::string_view target_bin,
                                   std::span<const std::string> path,
                                   std::string_view new_val_bin,
                                   bool create_if_missing);

Result<std::string> BinaryJsonbSetLax(std::string_view target_bin,
                                      std::span<const std::string> path,
                                      std::optional<std::string_view> new_val_bin,
                                      bool create_if_missing,
                                      JsonbNullTreatment null_treatment);

Result<std::string> BinaryJsonbInsert(std::string_view target_bin,
                                      std::span<const std::string> path,
                                      std::string_view new_val_bin,
                                      bool insert_after);

Result<std::string> BinaryJsonbConcat(std::string_view lhs_bin,
                                      std::string_view rhs_bin);

Result<std::string> BinaryJsonbDeleteKey(std::string_view target_bin,
                                         std::string_view key);

Result<std::string> BinaryJsonbDeleteKeys(std::string_view target_bin,
                                          std::span<const std::string_view> keys);

Result<std::string> BinaryJsonbDeleteIndex(std::string_view target_bin,
                                           int64_t idx);

Result<std::string> BinaryJsonbDeletePath(std::string_view target_bin,
                                          std::span<const std::string> path);

// Returns `std::nullopt` iff `target_bin` is SQL NULL AND every patch has
// `has_null_step == true` (so the NULL column remains SQL NULL).
Result<std::optional<std::string>> BinaryJsonbSubscriptAssignBatch(
    std::optional<std::string_view> target_bin,
    std::span<const JsonbSubscriptPatch> patches);
```

#### 5.1.2 Zero-DOM Container Reconstruction Primitives

All mutation functions share low-level zero-DOM emitters over `detail::BinaryObjectView` and `detail::BinaryArrayView`:

- **Object Slice Rebuilder**: Given an existing `BinaryObjectView` and a sorted list of edits `(op: REPLACE | INSERT | DELETE, key, new_val_slice)` in PG `(len, lex)` order:
  1. Compute `new_count`, total key bytes, and total value bytes in one pass.
  2. Reserve the exact final byte size once (`1 + 4 + new_count * 8 + total_key_bytes + total_val_bytes`).
  3. Write header + `key_end_offsets` + `val_end_offsets`.
  4. Copy contiguous untouched key runs and untouched value runs via bulk `std::memcpy`, interleaving only the newly constructed child slices.
  5. Enforce `kMaxNestingDepth = 256` (returning `SQLSTATE 54000` if any mutation creates depth `> 256`, including checking the depth of spliced `new_val_bin` relative to insertion depth).
- **Array Slice Rebuilder**: Given `BinaryArrayView` and sorted index edits (`REPLACE`, `INSERT_BEFORE`, `INSERT_AFTER`, `DELETE`, `EXTEND_WITH_NULLS`):
  1. Compute exact final count and total byte length.
  2. Reserve once, emit `count` + `end_offsets`, bulk-`memcpy` untouched element spans, splice modified/inserted slices and `0x01` (`kNull`) padding bytes.
- **Zero-DOM `BinaryJsonbConcat` (`||`)**:
  - `kObject || kObject`: Two-pointer merge over `BinaryObjectView` LHS and RHS in `PgJsonbKeyLess` order (RHS wins on duplicate keys), copying raw key and value slices with zero DOM nodes.
  - `kArray || kArray`: Emit `kArray` with `lhs.count + rhs.count`, rewrite RHS end offsets by `+ lhs_payload_bytes`, bulk-`memcpy` LHS payload + RHS payload (2 `memcpy`s total).
  - `kArray || non-array`, `non-array || kArray`, `scalar || scalar`: Emit 2-or-`(N+1)` element `kArray` directly from raw slices.
  - Enforce `kMaxNestingDepth` when nesting increases.
- **Missing Operator `jsonb - text[]` (`BinaryJsonbDeleteKeys`)**:
  - PostgreSQL supports `jsonb - text[]` (delete all listed keys from object / matching strings from array). Wire this in `bind_expr_ops.cpp` alongside existing `jsonb - text` and `jsonb - int4` using `BinaryJsonbDeleteKeys`.

#### 5.1.3 Exact PostgreSQL Semantics for New/Migrated Mutators

- **`jsonb_set(target, path, new_val [, create_if_missing])`**:
  - STRICT: returns SQL `NULL` if any argument is SQL `NULL`.
  - Empty `path` (`'{}'`): returns `target` unchanged (PG parity).
  - Intermediate path elements must already exist (no auto-vivification of missing parents). Missing leaf key inserts iff `create_if_missing == true`.
  - Array bounds: `0 <= idx < len` replaces; `idx >= len` appends iff `create_if_missing`; `idx < -len` prepends iff `create_if_missing`; `-len <= idx < 0` resolves to `len + idx`.
- **`jsonb_set_lax(target, path, new_val [, create_if_missing [, null_value_treatment]])`**:
  - Non-STRICT on `new_val` only! If `target`, `path`, `create_if_missing`, or `null_value_treatment` is SQL `NULL`, returns SQL `NULL`.
  - Valid `null_value_treatment` strings (case-sensitive per PG): `'use_json_null'` (default), `'raise_exception'` (raises `22004`), `'return_target'`, `'delete_key'`. Any other string raises `22023`.
  - When `new_val` is non-NULL, delegates identically to `BinaryJsonbSet`.
  - When `new_val` is SQL `NULL`:
    - `'use_json_null'`: calls `BinaryJsonbSet` with `[0x01]` (`kNull`).
    - `'raise_exception'`: raises `SQLSTATE 22004` (`null value not allowed`).
    - `'return_target'`: returns `target` unchanged.
    - `'delete_key'`: delegates to `BinaryJsonbDeletePath(target, path)`.
- **`jsonb_insert(target, path, new_val [, insert_after])`**:
  - STRICT; `insert_after` defaults to `false`.
  - Empty `path` (`'{}'`): returns `target` unchanged.
  - On object leaf: inserts key **only if the key does not already exist** (never overwrites an existing key; returns unchanged if key exists — `insert_after` is ignored for objects).
  - On array leaf: resolves signed index (`-len..len-1`; `idx < -len` clamps to `0`; `idx >= len` appends at `len`). Inserts before resolved index when `insert_after == false`, or after (`resolved + 1`) when `insert_after == true` (for negative index `-1` with `insert_after == true`, appends at end of array!).
- **Batched Subscript Assignment (`BinaryJsonbSubscriptAssignBatch`)**:
  - Evaluates patches strictly in **left-to-right order** via an in-memory **Patch Trie**:
    - Each node in the trie represents a pending mutation at a path (`kReplaceWith(slice)` or `kRecurseChildren(child_edits)`).
    - If a later patch overwrites an ancestor of an earlier patch, the earlier subtree edits are discarded and replaced by the later value.
    - If a later patch descends into a node already marked `kReplaceWith(new_slice)`, the child patch is applied onto `new_slice` (producing an updated `kReplaceWith` slice).
    - Sibling patches under the same container merge into one sorted edit list so the original container is rebuilt **strictly once**!
  - **PG 14+ Edge Cases (Design Calls Explicitly Specified)**:
    1. *SQL `NULL` subscript key (`has_null_step == true`)*: PG 14+ no-op for that patch (target left unchanged; if target was SQL `NULL`, remains SQL `NULL`).
    2. *SQL `NULL` RHS value (`val_is_sql_null == true`)*: Stores JSON `null` (`[0x01]`) at the target path (PG 14+ `jsonb_subscript_assign` parity — does NOT wipe the column).
    3. *SQL `NULL` base column*: Auto-initializes root container as `kArray` if step 0 has `is_int_typed == true`, or `kObject` otherwise *(Design Call: using static integer vs text subscript type avoids ambiguity between `doc[0]` and `doc['0']` on `NULL` while matching all PG docs examples)*.
    4. *Missing intermediate containers*: Auto-creates `{}` if the *next* step is text-typed, or `[]` if the *next* step is integer-typed.
    5. *Blocking scalar/JSON-null ancestor*: Attempting to traverse into a JSON scalar (`kString`/`kNumber`/`kBool*`/`kNull`) raises `SQLSTATE 22023` (`cannot set path in scalar` / `jsonb subscript target is not a container`).
    6. *Array index assignment*: Negative index `-len <= i < 0` maps to `len + i`; `i < -len` prepends at index `0`; `i >= len` pads `[len .. i-1]` with JSON `null` (`[0x01]`). **Safety cap**: Reject out-of-bounds positive expansion exceeding `kMaxSubscriptArrayExpand = 1'000'000` elements with `SQLSTATE 54000` (prevents OOM DoS from `SET doc[999999999] = '1'`). Non-integer text key into an existing array raises `SQLSTATE 22023`.

---

### 5.2 Pillar 2: First-Class `TableFunction` Extensions & JSONB Expansion/Record Functions

#### 5.2.1 Generic `WITH ORDINALITY` & `coldeflist` Across the TVF Pipeline

Extend the existing table-function pipeline cleanly without duplicating logic per function:

| Layer / File | Change |
|---|---|
| `src/parser/ast.hpp` & `src/parser/parse_stmt.cpp` | Add `bool with_ordinality = false;` and `std::vector<ast::TableFuncColDef> col_defs;` (`{std::string name; ast::TypeRef type;}`) to `ast::TableFuncRef` (replacing the `Unsupported(...)` guards at `parse_stmt.cpp:89-95`). Parse `rf.coldeflist` (`PG_QUERY__NODE__NODE_COLUMN_DEF`) using existing `ParseTypeRef`. Reject `coldeflist` combined with non-empty `alias.colnames` per PG `42601`. |
| `src/function/function_bind.hpp` & `table_function.hpp` | Add `std::vector<TableFuncColumn> col_defs;` to `FunctionBindInput` and `bool accepts_coldeflist = false;` to `TableFunction`. Functions with `accepts_coldeflist == false` are rejected centrally in `Binder` with `SQLSTATE 42601` (`a column definition list is only allowed for functions returning "record"`) if `coldeflist` is provided; functions requiring `coldeflist` (like `jsonb_to_record(set)`) validate `!input.col_defs.empty()` and return `42601` (`a column definition list is required for functions returning "record"`) if omitted. |
| `src/binder/bind_from_join.cpp` & `bound_stmt.hpp` | Resolve `ast::TableFuncColDef::type` via `ResolveTypeRef` (supporting all scalar, `ARRAY`, and `STRUCT` catalog types) into `FunctionBindInput::col_defs`. After `func->resolve(...)` returns base `columns`, if `with_ordinality == true`, append `TableFuncColumn{"ordinality", LogicalType{TypeId::INT8}}` BEFORE applying `col_aliases` overrides (so `AS t(k, v, ord)` renames all 3 columns, matching PG!). Store `bool with_ordinality` on `BoundTableFuncRef`. |
| `src/optimizer/logical_plan.hpp`, `logical_planner.cpp`, `rewrites/column_pruning.cpp`, `rewrites/cte_cost_optimizer.cpp`, `physical/physical_optimizer.cpp` | Thread `bool with_ordinality = false;` from `BoundTableFuncRef` → `LogicalTableFunc` → `PhysicalTableFuncNode` (and clone/equality/EXPLAIN helpers). `projected_columns` mask covers all `N + (with_ordinality ? 1 : 0)` output columns; when passing `fctx.projected_columns` into `func->init`, pass the prefix slice `[0 .. N)`. |
| `src/plan/physical_plan.hpp` & `explain.cpp` | Store `bool with_ordinality = false;` on `PhysicalTableFuncNode`; render `WITH ORDINALITY` in `EXPLAIN` when true. |
| `src/execution/operators/scan_operators.hpp` & `union_table_func.cpp` | In `PhysicalTableFuncSource`: store `bool with_ordinality_` and `int64_t next_ordinality_ = 1`. When `with_ordinality_ == false`, zero overhead (identical to today). When `with_ordinality_ == true`, initialize an `N`-column `inner_chunk_` (`base_output_types`), invoke `func_->init` with `base_output_types` and `func_->scan` into `inner_chunk_`, move/copy the `N` column vectors into `chunk->Column(0..N-1)` (or swap vector storage in O(1)), and fill `chunk->Column(N)` with `next_ordinality_++` (`INT8`) for `row_count` rows. Because `PhysicalDependentJoinNode` creates a new `PhysicalTableFuncSource` per outer row, `LATERAL` ordinality automatically resets to `1` per outer row. |

*(Bonus: `unnest(...) WITH ORDINALITY` and `generate_series(...) WITH ORDINALITY` work automatically with zero function-specific code.)*

#### 5.2.2 New JSONB Table-Valued Functions (`src/function/builtins/table_jsonb.cpp`)

Create a dedicated, self-contained TU `src/function/builtins/table_jsonb.cpp` (registered via `RegisterJsonbTableFunctions` in `builtin_registration.hpp`, keeping `table.cpp` small and modular):

| Function | Arguments | Output Columns | PG Semantics & Error Rules |
|---|---|---|---|
| `jsonb_array_elements(j)` | `(JSONB)` | `(value JSONB)` | Streams elements `0..count-1` directly from `BinaryArrayView` (zero DOM!). SQL `NULL` input → 0 rows. Non-array input → `SQLSTATE 22023` (`cannot extract elements from a scalar` / `object`). |
| `jsonb_array_elements_text(j)` | `(JSONB)` | `(value TEXT)` | Same streaming scan, converting each element via `BinaryToText` (JSON `null` element → SQL `NULL`). |
| `jsonb_each(j)` | `(JSONB)` | `(key TEXT, value JSONB)` | Streams `(key, val)` pairs directly from `BinaryObjectView` in canonical PG `(len, lex)` key order (zero DOM!). SQL `NULL` input → 0 rows. Non-object input → `SQLSTATE 22023` (`cannot deconstruct a scalar` / `array`). |
| `jsonb_each_text(j)` | `(JSONB)` | `(key TEXT, value TEXT)` | Same streaming scan, converting each value via `BinaryToText` (JSON `null` value → SQL `NULL`). |
| `jsonb_object_keys(j)` | `(JSONB)` | `(jsonb_object_keys TEXT)` | Streams keys directly from `BinaryObjectView` (zero DOM!). SQL `NULL` input → 0 rows. Non-object input → `SQLSTATE 22023`. |
| `jsonb_to_record(j)` | `(JSONB)` + required `coldeflist` | Columns defined by `AS alias(c1 t1, ...)` | Emits 1 row (all `NULL` if `j` is SQL `NULL` or JSON `null`). Non-object input → `SQLSTATE 22023`. Looks up each column name `c_i` in `BinaryObjectView` (`O(log K)`); missing key or JSON `null` → SQL `NULL`; present value converted to target `LogicalType t_i` via shared `ConvertJsonbSliceToValue` (below). |
| `jsonb_to_recordset(j)` | `(JSONB)` + required `coldeflist` | Columns defined by `AS alias(c1 t1, ...)` | SQL `NULL` input → 0 rows. Non-array input → `SQLSTATE 22023`. For each array element: JSON `null` element → 1 all-NULL row; non-object element → `SQLSTATE 22023`; object element → extracts columns per `coldeflist`. |
| `jsonb_populate_record(base, j)` | `(STRUCT, JSONB)` | One column per field of `base`'s `STRUCT` type (`name`, `type`) | **Single-row TVF** (and optionally also usable as a scalar returning `STRUCT`? See Design Call below!). Starts from `base`'s field values (all `NULL` if `base` is `NULL::my_type`), overrides any field whose name exists as a key in object `j` (if `j` is SQL `NULL`, returns `base` fields unchanged; if `j` is non-object, `22023`). |
| `jsonb_populate_recordset(base, j)` | `(STRUCT, JSONB)` | One column per field of `base`'s `STRUCT` type | SQL `NULL` `j` → 0 rows; non-array `j` → `22023`. Streams one populated row per element of `j` using `base` as defaults. |

**Design Call on `jsonb_populate_record` (Scalar vs. TVF)**:
In PostgreSQL, `jsonb_populate_record(base anyelement, from_json jsonb)` returns a composite (`STRUCT`) value, so it works BOTH in `SELECT jsonb_populate_record(NULL::my_type, doc)` (scalar expression) AND in `FROM jsonb_populate_record(NULL::my_type, doc)` (table function returning the struct's fields as columns). RockSQL's `FunctionRegistry` supports registering both a `ScalarFunction` and a `TableFunction` under the same name (looked up in separate namespaces by `bind_functions.cpp` vs `bind_from_join.cpp`!). Registering **both** (sharing the exact same `PopulateStructFromJsonb` helper) gives 100% PG compatibility in both `SELECT` and `FROM`!

**Shared JSONB-to-SQL Typed Converter (`ConvertJsonbSliceToValue(std::string_view bin, const LogicalType& target, const TimeZoneSpec* tz)`)** in `src/common/types/`:
- Handles every RockSQL `LogicalType`:
  - `JSONB`: pass raw slice through directly (zero copy/parse).
  - `TEXT`: `BinaryToText` (unquoted string for `kString`, canonical JSON text for objects/arrays/numbers/bools, SQL `NULL` for `kNull`).
  - `BOOLEAN`: `kBoolTrue`/`kBoolFalse`, or PG-compatible string parse (`"true"`, `"false"`, `"t"`, `"f"`, etc.) for `kString`; otherwise `22P02`.
  - `INT4` / `INT8` / `FLOAT8` / `NUMERIC`: direct parse from `kNumber` raw digits or `kString` text via existing `Value::CastTo` (raising `22P02` / `22003` on invalid/overflow).
  - `DATE` / `TIMESTAMP` / `TIMESTAMPTZ` / `INTERVAL` / `UUID` / `BYTEA`: from `kString` text via existing `Value::CastTo` (respecting session `tz`).
  - `ARRAY<T>`: from `kArray` (recursively converting each element to `T`) or PG array text literal from `kString`.
  - `STRUCT<...>`: from `kObject` (matching field names recursively, missing fields → `NULL`) or `kNull` → SQL `NULL`.
  - `VECTOR(d)`: from `kArray` of numbers (checking dimension `d`) or `kString` vector literal.
- This converter is ALSO directly reusable by Stage 4's `JSON_VALUE(... RETURNING T)` and `JSON_TABLE(... COLUMNS (...))`!

---

### 5.3 Pillar 3: Type-Dispatched Subscript Read & Batched DML Path Assignment

#### 5.3.1 Subscript Read (`doc['a'][0]['b']`)

- In `src/parser/parse_expr.cpp:1560`, `A_Indirection` with `A_Indices` (non-slice) continues emitting `MakeInternalFuncCall("__array_subscript", {base, idx})` (or renamed `__subscript`—keeping `__array_subscript` or aliasing avoids churn in `ast_format.cpp` and `bind_expr_ops.cpp`; **recommended**: keep or rename cleanly to `__subscript` across the 4 touchpoints, left to builder).
- In `ResolveArraySubscript` (`src/function/builtins/array_ops.cpp`) — or split into a dispatcher redirecting `JSONB` base to `__jsonb_subscript`:
  - If `arg[0].type.id == TypeId::ARRAY`: existing array subscript behavior (unchanged).
  - If `arg[0].type.id == TypeId::JSONB`:
    - Accept `arg[1]` of type `TEXT` (including bare string literals), `INT4`, `INT8`, or `SQL_NULL` (or unresolved `$n` parameter, propagated to `TEXT` unless integer context). Reject other index types (e.g., `BOOLEAN`, `FLOAT8`, `DATE`) with `SQLSTATE 42883` / `42804`.
    - Return type is `LogicalType{TypeId::JSONB}`.
    - Redirect via `FunctionBindResult::redirect_scalar` to `__jsonb_subscript` (implemented in `src/function/builtins/jsonb.cpp`!):
      - Zero-DOM evaluation: if `doc` is `kObject`, look up key (stringifying integer `idx` if integer-typed); if `doc` is `kArray`, resolve signed integer index (parsing `TEXT` key as strict integer; non-integer text returns SQL `NULL`); otherwise returns SQL `NULL`.
    - Slice syntax `doc[1:3]` on `JSONB` continues to fail cleanly with `SQLSTATE 0A000` (`jsonb subscripting does not support slices`, matching PG).
  - Because `ParseIndirection` already chains left-to-right (`((doc['a'])[0])['b']`), arbitrary chaining works out of the box!

#### 5.3.2 DML Subscript Assignment (`UPDATE` & `ON CONFLICT DO UPDATE`)

- **AST Extension (`src/parser/ast.hpp`)**:
  ```cpp
  struct UpdateAssignment {
    std::string col_name;
    // Empty for plain `SET col = val`. Non-empty for subscript targets like
    // `SET col['a'][0] = val` (each element is one subscript expression).
    std::vector<std::unique_ptr<Expr>> subscripts;
    std::unique_ptr<Expr> value;
  };
  ```
- **Parser (`src/parser/parse_dml.cpp`)**:
  - In both `ParseUpdateStmt` and `ParseOnConflictClause` (`DO UPDATE`):
    - Iterate `rt.indirection`: accept `PG_QUERY__NODE__NODE_A_INDICES` with `is_slice == 0` and `uidx != nullptr`, parsing each `uidx` into `assign.subscripts`.
    - Reject field indirection (`A_Star`, `String` composite field `(s).f = ...`) and slices (`is_slice != 0`) with `SQLSTATE 0A000`.
- **Binder (`src/binder/bind_dml.cpp`)**:
  - Group assignments targeting the same table column `col_idx` (preserving exact left-to-right appearance order):
    - **Plain + Plain** (`SET a = 1, a = 2`) or **Plain + Subscript** (`SET doc = '{}', doc['a'] = '1'`): reject with `SQLSTATE 42601` (`multiple assignments to same column "<col>"`), matching PostgreSQL.
    - **Subscript target on non-`JSONB` column**: reject with `SQLSTATE 0A000` (`subscripted target in UPDATE is only supported for JSONB columns`).
    - **One or more Subscript assignments on a `JSONB` column** (`SET doc[k1][k2] = v1, doc[k3] = v2`):
      - Bind every subscript key expression (`TEXT`, `INT4`, `INT8`, `SQL_NULL`; unresolved `$n` propagated to `TEXT`) and every RHS expression (expecting `JSONB`; bare string literals coerced to `JSONB` just like `SET doc = '{"a":1}'`; unresolved `$n` propagated to `JSONB`).
      - Lower the entire group for `col_idx` into **one single standard `BoundUpdateAssignment{col_idx, rhs_expr}`** where `rhs_expr` is an internal scalar function call:
        `__jsonb_subscript_assign_batch(col_ref(col_idx), path_len_1, k1_1, k1_2, v1, path_len_2, k2_1, v2, ...)`
        (where `path_len_i` are `INT4` constants and each `k_ij` retains its bound type `INT4`/`INT8` vs `TEXT` so `BinaryJsonbSubscriptAssignBatch` knows `is_int_typed`!).
      - For `ON CONFLICT DO UPDATE`, `col_ref(col_idx)` references the **existing target table row** (not `EXCLUDED`), while RHS and subscript expressions can freely reference both the target table and `EXCLUDED.*` — matching PostgreSQL 100%!
- **Why this lowering is architecturally huge**:
  - `BoundUpdate`, `LogicalUpdate`, `PhysicalUpdate`, `PointExecutor`, `UpdatePlanBuffer`, `CHECK` enforcement, secondary index maintenance, `ChangeStream`, and `RETURNING` see a **normal single-column `JSONB` assignment**!
  - `UPDATE docs SET payload['views'] = to_jsonb((payload->>'views')::int + 1), payload['updated_at'] = to_jsonb(now()) WHERE id = $1` executes on the **zero-pipeline `PointExecutor` fast path** with a **single zero-DOM binary rewrite**!

---

### 5.4 Pillar 4: Spillable JSONB Aggregates & `IS JSON` Predicate

#### 5.4.1 `jsonb_agg(val)` & `jsonb_object_agg(key, val)` (`src/function/builtins/agg_jsonb.cpp`)

Implemented in a dedicated TU `src/function/builtins/agg_jsonb.cpp` (registered via `RegisterJsonbAggregates`) using `AggregateFunction` with `AggDynamicGrowthKind::UNBOUNDED_PER_ROW`:

- **`jsonb_agg(anyelement) -> JSONB`**:
  - Accepts any RockSQL type (including `SQL_NULL`, `JSONB`, scalars, `ARRAY`, `STRUCT`, `VECTOR`).
  - **PostgreSQL `NULL` Semantics**: Unlike `SUM`/`AVG`, `jsonb_agg` **includes SQL `NULL` input rows as JSON `null`** (`[0x01]`), and returns **SQL `NULL`** (NOT `[]`) when 0 rows enter the group!
  - **Accumulator State (`JsonbAggState`)**:
    - `bool has_rows = false;`
    - `std::vector<uint32_t> end_offsets;` (relative end offsets of appended binary JSONB elements)
    - `std::string payload;` (contiguous raw Binary JSONB element bytes — **zero `JsonbNode` DOM trees in memory!**)
    - For `JSONB` input: appends raw binary slice directly (`O(slice.size())` copy).
    - For non-`JSONB` input: converts via `ValueToJsonbBinary` (or `EncodeNodeToBinary(ValueToJsonbNode(...))`) directly into `payload`.
    - `Finalize`: if `!has_rows`, returns `Value::Null(JSONB)`; else emits `[0x06][count][end_offsets][payload]` in one contiguous allocation!
    - `Combine`: appends `src.payload` to `dst.payload` and shifts `src.end_offsets` by `dst_base_offset`.
    - `Serialize` / `Deserialize`: length-prefixed raw dump of `has_rows`, `end_offsets`, `payload` (fast, spill-safe).
    - `DynamicBytes`: `end_offsets.capacity() * 4 + payload.capacity()`.
  - Supports `FILTER (WHERE ...)` and `DISTINCT` automatically via RockSQL's existing `HashAgg` framework!

- **`jsonb_object_agg(key, val) -> JSONB`**:
  - Arity: 2 arguments. `key` may be any SQL type cast/formatted to `TEXT` (matching PG `jsonb_object_agg("any", "any")` where keys convert via text output, e.g. `INT4` key `1` becomes `"1"`); **SQL `NULL` key raises `SQLSTATE 22004`** (`field name must not be null`).
  - `val`: any SQL type; SQL `NULL` value becomes JSON `null` (`[0x01]`).
  - Empty group (0 input rows): returns **SQL `NULL`** (matching PG).
  - Duplicate keys within a group: **last-wins** (matching PG `jsonb_object_agg`).
  - **Accumulator State (`JsonbObjectAggState`)**:
    - Stores `bool has_rows = false`, `std::vector<std::pair<std::string, std::string>> entries` (or compact flat buffers + insertion order) to preserve last-wins across `Update` and `Combine`!
    - `Finalize`: stable-deduplicates by key (last-wins) and sorts by `PgJsonbKeyLess`, then emits canonical `kObject` binary directly from raw value slices.
    - `Serialize` / `Deserialize` & `DynamicBytes`: fully tracked for spillable parallel `HashAgg`.
  - *(Design Call on `TIMESTAMPTZ` in JSONB aggregates)*: `AggregateExecSpec` and `AggregateFunction::Update` do not currently carry session `TimeZoneSpec*`. Stage 1 formats `TIMESTAMPTZ` values inside `jsonb_agg` / `jsonb_object_agg` in UTC (`ValueToJsonbNode(val, nullptr)`), avoiding widening `AggregateExecSpec` across `HashAgg`/`StreamAgg` for an orthogonal timezone-in-aggregates concern.

#### 5.4.2 `IS [NOT] JSON` Predicate

PostgreSQL 16/17/18 syntax:
```sql
expr IS [NOT] JSON [VALUE | ARRAY | OBJECT | SCALAR] [WITH | WITHOUT UNIQUE KEYS]
```

- **Parser (`src/parser/ast.hpp`, `src/parser/parse_expr.cpp`)**:
  - Handle `PG_QUERY__NODE__NODE_JSON_IS_PREDICATE`:
    - Inspect `PgQuery__JsonIsPredicate`:
      - `item_type`: `JS_TYPE_ANY` / `UNDEFINED` → `VALUE`, `JS_TYPE_OBJECT` → `OBJECT`, `JS_TYPE_ARRAY` → `ARRAY`, `JS_TYPE_SCALAR` → `SCALAR`.
      - `unique_keys`: boolean (`WITH UNIQUE KEYS` vs default `WITHOUT UNIQUE KEYS`).
      - `format`: if non-null and specifies unsupported encoding/format (e.g. non-UTF8), reject with `0A000`.
    - Lower to internal scalar call `__is_json(expr, item_type_i32, unique_keys_bool)` (note: `IS NOT JSON` is already wrapped by `libpg-query` in `BoolExpr(NOT_EXPR)`—verify in parser tests!).
- **Binder & Evaluator (`src/function/builtins/jsonb.cpp` + `src/common/types/jsonb_codec.cpp`)**:
  - Accepts `expr` of type `TEXT` (including bare string literals), `JSONB`, or `SQL_NULL` (other types rejected with `42883` / `42804`).
  - Returns `BOOLEAN`.
  - **SQL `NULL` input → returns SQL `NULL`** (NOT `false`! Matches PostgreSQL standard `IS JSON`: `NULL IS JSON` is `NULL`, `NULL IS NOT JSON` is `NULL`).
  - **For `JSONB` input**:
    - Always valid JSON and already key-deduplicated (`WITH UNIQUE KEYS` is always `true` for `JSONB`, matching PG 16+).
    - Checks leading `BinaryTag` in `O(1)`:
      - `VALUE`: always `true`.
      - `OBJECT`: `tag == kObject`.
      - `ARRAY`: `tag == kArray`.
      - `SCALAR`: `tag != kObject && tag != kArray`.
  - **For `TEXT` input** (implemented inside `src/common/types/jsonb_codec.cpp` to strictly uphold Rule 2ab `simdjson` confinement!):
    - Uses `simdjson` On-Demand to validate RFC 8259 syntax + UTF-8 + nesting depth `<= kMaxNestingDepth` + zero `\u0000`?
      - **Subtle PG parity check**: In PostgreSQL, `'"\u0000"' IS JSON` is `true` for `TEXT` (PG's `json` text parser allows `\u0000` in escaped form while `jsonb` rejects it—or rejects raw NUL bytes). Checking RFC 8259 validity + root type match (`VALUE`/`OBJECT`/`ARRAY`/`SCALAR`) + recursive per-object `ankerl::unordered_dense::set<std::string>` duplicate key check when `unique_keys == true` gives exact PG semantics without throwing an error on invalid JSON (returns `false` instead of raising `22P02`!).

#### 5.4.3 Additional Convenience Scalar Functions (Completing Stage 1 Inventory)

To round out the PG JSONB scalar toolkit cleanly using the new zero-DOM / binary helpers in `src/function/builtins/jsonb.cpp`:

- `jsonb_set_lax(target, path, new_val [, create_if_missing [, null_value_treatment]])`
- `jsonb_insert(target, path, new_val [, insert_after])`
- `jsonb_object(text[])` (1D even-length array `'{a,1,b,2}'` or 2D `{{a,1},{b,2}}`) and `jsonb_object(keys text[], vals text[])` (2-arg form; NULL key → `22004`, mismatched lengths → `2202E`, NULL value → JSON `null`)
- `jsonb_concat(a, b)` (functional alias for `||`)
- `jsonb_delete(j, key)` / `jsonb_delete(j, idx)` / `jsonb_delete(j, keys[])` / `jsonb_delete_path(j, path[])` (functional forms of `-` and `#-`)
- `jsonb_populate_record(base, j)` (both scalar returning `STRUCT` and TVF returning columns)

---

## 6. Module Touchpoint & Compile-Firewall Map

Every change respects RockSQL's 19-module acyclic DAG and `scripts/check_layer_deps.py`:

| Module | Files Added / Modified | Firewall Notes |
|---|---|---|
| `src/common/types/` | Add `jsonb_patch.cpp`; update `jsonb_utils.hpp`, `jsonb_internal.hpp`, `jsonb_codec.cpp` (`ValidateJsonText` for `IS JSON`), `jsonb_ops.cpp` | `simdjson` stays strictly in `jsonb_codec.cpp` (Rule 2ab). Add `common/types/jsonb_patch.cpp` to `jsonb_internal.hpp` allowlist in `scripts/check_layer_deps.py` (Rule 2ac). Zero new `thread_local` (Rule 2n). |
| `src/function/` | Add `builtins/table_jsonb.cpp`, `builtins/agg_jsonb.cpp`; update `function_bind.hpp`, `table_function.hpp`, `builtins/builtin_registration.hpp`, `builtins/jsonb.cpp`, `builtins/array_ops.cpp`, `function_registry.cpp` | Pure `rocksql_core`; zero `parser/`/`binder/`/`execution/` includes (Rule 2m). |
| `src/plan/` | Update `physical_plan.hpp` (`PhysicalTableFuncNode::with_ordinality`), `explain.cpp` | Pure binder-free IR (Rule 2v). |
| `src/parser/` | Update `ast.hpp`, `ast_format.cpp`, `parse_stmt.cpp`, `parse_expr.cpp`, `parse_dml.cpp` | `<pg_query.h>` strictly confined to `src/parser/` (Rule 2u). |
| `src/binder/` | Update `bound_stmt.hpp`, `bound_expr_utils.cpp`, `bind_from_join.cpp`, `bind_dml.cpp`, `bind_expr_ops.cpp` | Zero upward/sidecar includes (Rule 2m). |
| `src/optimizer/` | Update `logical_plan.hpp`, `logical_planner.cpp`, `rewrites/column_pruning.cpp`, `rewrites/cte_cost_optimizer.cpp`, `physical/physical_optimizer.cpp` | Zero `execution/` includes (Rule 2v). |
| `src/execution/` | Update `operators/scan_operators.hpp`, `operators/union_table_func.cpp`, `pipeline_builder_scans.cpp` | Zero `rocks_engine.hpp`, `parser/`, `binder/`, `optimizer/` includes. |
| `CMakeLists.txt` & `scripts/` | Register `jsonb_patch.cpp`, `table_jsonb.cpp`, `agg_jsonb.cpp`; update `check_layer_deps.py` Rule 2ac | Verify `python3 scripts/check_layer_deps.py` passes with 0 errors and 0 TU-size warnings. |

---

## 7. Verification & Testing Strategy

1. **Unit Tests (`tests/unit/`)**:
   - `jsonb_patch_test.cpp`: exhaustive zero-DOM tests for `BinaryJsonbSet`, `BinaryJsonbSetLax` (all 4 `null_value_treatment` modes), `BinaryJsonbInsert` (object existing/missing, array positive/negative/OOB with `insert_after` false/true), `BinaryJsonbConcat`, `BinaryJsonbDelete*`, `BinaryJsonbSubscriptAssignBatch` (sibling merge, ancestor overwrite, descending into newly assigned object, `NULL` base, `NULL` RHS, `NULL` subscript, array `null`-padding, safety cap `54000`, depth limit `54000`, byte-for-byte equivalence against DOM reference on randomized trees!).
   - `jsonb_language_test.cpp`: unit/SQL tests for `IS JSON` (`TEXT` & `JSONB`, all 4 item types, `WITH/WITHOUT UNIQUE KEYS`, `NULL` input, `IS NOT JSON`), subscript reads, `jsonb_object`, `jsonb_agg` & `jsonb_object_agg` (incl. spill under low `work_mem`, parallel combine, empty groups, `NULL` keys/values, `FILTER`, `DISTINCT`).
2. **Integration & SQL Logic Tests (`tests/integration/`, `tests/slt/`)**:
   - `LATERAL` joins with `jsonb_array_elements(_text)`, `jsonb_each(_text)`, `jsonb_object_keys`, `jsonb_to_record(set)`, `jsonb_populate_record(set)` with and without `WITH ORDINALITY` (verifying ordinality resets to 1 per outer row, works with `LEFT JOIN ... ON TRUE` when array is empty/`NULL`, and works with column pruning).
   - `UPDATE` & `INSERT ... ON CONFLICT DO UPDATE` with single and multi-path JSONB subscript assignments, `RETURNING`, `CHECK` constraints, `EXPLAIN` confirming `PointExecutor` fast-path routing on PK `UPDATE`.
   - `WITH ORDINALITY` regression tests for existing `unnest` and `generate_series`.
3. **E2E Wire Tests (`tests/e2e/`)**:
   - Live `psycopg3` TCP/UDS tests exercising parameterized `$1` subscript assignment, `LATERAL` JSONB expansion with `WITH ORDINALITY`, `jsonb_to_recordset`, `jsonb_agg`, and `IS JSON`.
4. **Quality Gates**:
   - `ctest --test-dir build --output-on-failure -LE e2e -j`
   - `python3 scripts/check_layer_deps.py`
   - `build-asan` (`ASan + UBSan`) and `build-tsan` (`TSan`) clean runs on all new tests.

---

## 8. Explicit Decisions & What Is Left to the Builder

### Decisions Settled in Design
- `JSONB` is the sole native document type; no `TypeId::JSON` (OID 114).
- Zero-DOM binary mutation kernel lands in Stage 1 with single-path and batched multi-path support; `PhysicalUpdate` and `PointExecutor` stay un-modified.
- `WITH ORDINALITY` and `coldeflist` are implemented generically across the `TableFunction` pipeline.
- Aggregate `ORDER BY` (`jsonb_agg(x ORDER BY y)`) is deferred out of Stage 1.
- `UPDATE` subscript indirection is restricted to `JSONB` columns (`ARRAY`/`STRUCT` indirection stays `0A000`).
- `jsonb_populate_record` is registered as both a `ScalarFunction` (returning `STRUCT`) and a `TableFunction` (expanding columns).

### Left to the Builder
- Whether to also migrate `jsonb_strip_nulls` to a zero-DOM recursive rebuilder or keep its current `JsonbNode` implementation (it inherently inspects the full tree anyway).
- Exact internal function naming (`__array_subscript` dispatch vs renaming to `__subscript`) and exact binary encoding of `JsonbObjectAggState` serialization.
- Exact `kMaxSubscriptArrayExpand` constant value (suggested `1'000'000` elements, or governed by a memory cap).
- Exact file/test target organization in `CMakeLists.txt`.
