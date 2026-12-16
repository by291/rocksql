# Document Indexing (Stage 2) — Long-Term Architecture Design Specification

**Date:** 2026-12-16
**Status:** Ready for User Approval (Builder Check Completed)
**Scope:** Stage 2 of RockSQL's 5-Stage PostgreSQL-Compatible SQL Document Database Roadmap
**Prerequisite:** Stage 1 — JSONB Language Foundation (`24c5aeb6`..`99b201e6`, completed)

---

## 1. Intent, Context & Roadmap Alignment

Stage 1 delivered RockSQL's JSONB language foundation (zero-DOM binary mutation kernel, generic TVF `WITH ORDINALITY`/`coldeflist`, JSONB expansion & record conversion functions, JSONB subscript read + batched DML assignment, spillable JSONB aggregates, and `IS JSON`). However, every query filtering on JSONB documents (`doc @> ...`, `doc ? ...`, `doc->>'email' = ...`, `CAST(doc->>'age' AS INT) > 30`) still executes a full table scan, and the CBO assigns `CostModel::kDefaultOtherSelectivity = 0.5` to all JSONB predicates.

Stage 2 establishes RockSQL's **production document indexing & optimizer foundation**, designed around long-term architectural reuse:
- **General relational + document pillars (Part 2A)**: `GENERATED ALWAYS AS (expr) STORED` columns, Expression B-Tree indexes, Partial B-Tree indexes (`WHERE`), unified inline index maintenance, and expression/partial CBO statistics.
- **Native inverted document indexing (Part 2B)**: Transactional inline `USING gin` indexes over RocksDB `cf_index` with an extensible `GinOpClass` abstraction (`jsonb_ops` default + `jsonb_path_ops`), streaming Zig-Zag `Seek()` execution, and JSONB structural CBO statistics.
- **Forward compatibility**: Stage 2's `GinOpClass` query-plan tree (`GinQueryNode`) directly supports **Stage 3** SQL/JSON Path (`@?`, `@@`) index pushdown and future `array_ops` (`ARRAY` `@>`, `<@`, `&&`) with zero storage-format or execution-operator rework.

### Goals
1. Support `GENERATED ALWAYS AS (expr) STORED` columns across `CREATE TABLE`, `ALTER TABLE`, `INSERT`, `UPSERT`, `UPDATE`, `COPY`, `FK` cascades, `PAX` columnar replicas, `ANALYZE`, all index AMs, and `pg_catalog`.
2. Support Expression Indexes and Partial Indexes (`WHERE`) across all inline index AMs (`BTREE` in 2A, `GIN` in 2B), including mixed column/expression keys, `ASC`/`DESC`, `UNIQUE` partial/expression B-Tree indexes, `ON CONFLICT` arbiter resolution, and full `ALTER TABLE` dependency maintenance.
3. Support inline transactional `USING gin` indexes (`jsonb_ops` and `jsonb_path_ops`, including expression GIN and partial GIN) with exact MVCC/RYOW/SSI semantics, diff-based `UPDATE` maintenance, and streaming Zig-Zag `Seek()` intersection / min-heap union execution.
4. Close the CBO blind spot: collect per-expression index statistics and compact JSONB structural statistics during `ANALYZE`, and integrate them with the optimizer's `SelectivityEstimator` and `CostModel` so `SeqScan` vs `IndexScan` vs `GinIndexScan` choices reflect real data distributions.

### Non-Goals (Explicitly Deferred)
- `GENERATED ALWAYS AS (expr) VIRTUAL` (PG 18): deferred; `GeneratedKind::VIRTUAL` enum slot is reserved in Catalog/Protobuf for zero-migration future support.
- `ARRAY` GIN (`array_ops`): deferred; `GinOpClassKind::ARRAY_OPS` and the `GinOpClass` interface are designed to plug it in cleanly later.
- `GIN` `fastupdate` / pending-list deferred merge buffer: deferred; can be layered onto `cf_index` later without changing catalog metadata, query execution contracts, or consistency guarantees.
- `CREATE INDEX CONCURRENTLY`, `INCLUDE (...)` covering columns, and multi-column GIN (`max_key_columns = 1` in 2B; key layout reserves a 1-byte key-slot/opclass prefix for clean future expansion).
- `ALTER TABLE ... ALTER COLUMN ... SET EXPRESSION`: deferred (`DROP EXPRESSION [IF EXISTS]` is included in 2A).
- Expression/partial indexes on asynchronous Sidecar AMs (`HNSW`, `BM25`, `TRIGRAM`, `GRAPH`): remain base-column indexes (users combine `GENERATED STORED` columns with Sidecar AMs).
- `information_schema` virtual views (RockSQL does not implement virtual `information_schema`).

### Anti-Goals (Hard Invariants)
- **Zero compile-firewall violations** (`python3 scripts/check_layer_deps.py` must pass with 0 errors and 0 SCCs):
  - `src/catalog/` MUST keep zero upward includes (`parser/`, `binder/`, `function/`, `plan/`, `optimizer/`, `execution/`, `ddl/`).
  - `src/catalog/catalog_types.hpp` MUST NOT declare concrete `*IndexSpec` types (`GinIndexSpec` lives strictly in `src/catalog/index_am.hpp`, Rule 3f).
  - `src/execution/stats/` MUST keep zero `parser/` or `binder/` includes (Rule 2v/2w).
  - Zero `dynamic_cast<...>`, zero `nlohmann-json`, zero `phase*` test filenames.
- **Zero silent wrong results from legacy `IsBtree()` assumptions**: partial, expression, and GIN indexes MUST NEVER leak into plain-column `UniqueKey` deduction, PK-only delete pruning, FK parent probes, or non-verified point plans.
- **Zero breaking on-disk catalog or row/index format migrations**: all new Protobuf fields use strictly new tag numbers with backward-compatible defaults; existing B-Tree `cf_index` keys remain byte-for-byte identical.

---

## 2. Architectural Approaches & Key Decisions

### Decision 1: GIN Storage & Consistency Engine — Inline RocksDB `cf_index` vs. Async Sidecar
- **Option A — Inline Transactional RocksDB `cf_index` (Selected)**:
  - Stores GIN posting entries in UDT `cf_index` as `[0x02][sid:4B][iid:4B][gin_key][pk_cols] -> ""`.
  - **Why chosen**:
    1. **Expression GIN & Partial GIN work natively**: Because maintenance runs in `execution/` and `ddl/` alongside expression/partial B-Tree, `CREATE INDEX ON events USING gin ((doc->'tags')) WHERE archived = false` reuses the exact same inline expression evaluator without violating RockSQL's Sidecar compile firewall (Rules 3d/3e/3j forbid sidecars from including `function/` or `execution/`).
    2. **Exact OLTP MVCC/RYOW/SSI & Out-of-Core Scale**: Document containment queries (`WHERE doc @> '{"tenant_id": 42, "status": "open"}'`) are core OLTP paths that should not suffer async `catchup_timeout` fallbacks to full table scans or RAM-bound residency limits. Explicit-transaction `CREATE INDEX USING gin` works natively.
    3. **Data-structure fit**: Unlike `HNSW` (proximity graph), `GRAPH` (CSR arrays), `PAX` (columnar), or `BM25` (corpus IDF + Block-Max WAND Top-K), GIN is fundamentally a sorted `(key, pk)` B-Tree. RocksDB `cf_index` already provides prefix compression and ordered `Seek()` for streaming Zig-Zag posting intersection.
  - **Trade-off accepted**: Synchronous write amplification on bulk `INSERT`/`COPY` of wide documents (mitigated on `UPDATE` via sorted old-vs-new key symmetric diffing; future `fastupdate` pending list can be added on `cf_index` if needed).
- **Option B — Dedicated Async Sidecar (`SidecarKind::GIN_INDEX`) (Rejected)**:
  - Lower OLTP commit-path write amplification and compressed Roaring/Varint segments, but conflicts with compile-firewall isolation for expression/partial GIN, introduces async catch-up/fallback latency and explicit-txn restrictions (`25001`), and adds a fifth independent segment/manifest/compaction/recovery engine.

### Decision 2: `GENERATED` Columns — `STORED` First with Forward-Compatible Enum
- **Selected**: Ship `GENERATED ALWAYS AS (expr) STORED` in Part 2A while storing a `GeneratedKind` enum (`NONE = 0, STORED = 1, VIRTUAL = 2`) in `ColumnDef` / `ColumnDefPb`.
- **Why**: `STORED` columns materialize into `RowCodec`, automatically flowing into `PAX` columnar replicas, `ANALYZE`, and every index AM (including Sidecar AMs `HNSW`/`BM25`/`TRIGRAM`/`GRAPH`). Unstored query indexing is already directly covered by Part 2A's Expression Indexes, avoiding `VIRTUAL` column rewrite complexity in `UPDATE`/`CHECK`/`RETURNING`/`ALTER` until needed.

### Decision 3: `GinOpClass` Scope — Generic Interface, JSONB First
- **Selected**: Define a clean `GinOpClass` abstraction (`ExtractIndexKeys` + `ExtractQueryPlan`), shipping `jsonb_ops` (default) and `jsonb_path_ops` in Part 2B. `array_ops` and Stage 3 `jsonpath` (`@?`/`@@`) plug into the same interface without altering `KeyCodec`, `InlineIndexEvaluator`, or `PhysicalGinIndexScan`.

### Decision 4: Unified Architecture, Two-Phase Delivery (2A → 2B)
- This single design specification locks down the shared Catalog, DDL, Inline Index Evaluator, Optimizer, and CBO interfaces across both halves so Part 2A needs zero rework when Part 2B lands.
- Implementation and verification proceed in two clean delivery halves:
  - **Part 2A**: `GENERATED STORED` + Expression/Partial B-Tree + Unified Inline Index Maintenance + Expression/Partial CBO.
  - **Part 2B**: Inline `USING gin` (`jsonb_ops` + `jsonb_path_ops`) + Zig-Zag `Seek()` Execution + GIN Optimizer Planner + JSONB Structural CBO.

---

## 3. Part 2A — Generated Columns, Expression & Partial B-Tree Indexes, and Expression/Partial CBO

### 3.1 Shared Expression Immutability & Dependency Validator (`src/binder/expr_immutability.{hpp,cpp}`)

Generated columns, expression index keys, and partial index `WHERE` predicates share strict deterministic evaluation rules. A single reusable validator in `src/binder/` inspects a bound `BoundExpr` tree and extracts referenced base column IDs:

```cpp
enum class ExprConstraintContext : uint8_t {
  GENERATED_STORED,
  INDEX_KEY_EXPR,
  INDEX_PREDICATE,
};

struct ValidatedColumnExpr {
  std::vector<uint32_t> referenced_col_ids;  // Sorted, deduplicated base col_ids
};

Result<ValidatedColumnExpr> ValidateImmutableTableExpr(
    const BoundExpr& expr,
    const TableCatalogEntry& table,
    ExprConstraintContext ctx);
```

**Validation Rules (PostgreSQL-aligned SQLSTATEs):**
1. **Forbidden expression kinds**:
   - Subqueries (`SUBQUERY`, `EXISTS`, `IN_SUBQUERY`), aggregates, window functions, set-returning functions (`SRF`), `PARAM` (`$1`) -> reject with `SQLSTATE 0A000` (or `42P17` for `PARAM` in DDL).
2. **Strict `IMMUTABLE` volatility**:
   - `BoundScalarFuncExpr`: MUST satisfy `func->volatility == FunctionVolatility::IMMUTABLE`. Reject `STABLE`, `VOLATILE`, and `CATALOG_DEPENDENT` with `SQLSTATE 42P17` (`INVALID_OBJECT_DEFINITION`, message: *"generation expression is not immutable"* / *"functions in index expression must be marked IMMUTABLE"* / *"functions in index predicate must be marked IMMUTABLE"*).
   - `BoundCastExpr`: reject timezone-sensitive casts as non-immutable (`42P17`):
     - Any cast between `TIMESTAMPTZ` and `{TEXT, VARCHAR, TIMESTAMP, DATE}` (depends on session `TimeZone`).
     - Any cast between `JSONB` and `TIMESTAMPTZ` (depends on session `TimeZone`).
     - Pure deterministic casts (`TEXT <-> INT/BIGINT/DOUBLE/NUMERIC/BOOL/UUID/JSONB/DATE/TIMESTAMP`, numeric widening/narrowing, `JSONB <-> TEXT/BOOL/NUMERIC`, etc.) are `IMMUTABLE`.
   - `BoundBinaryExpr` / `BoundUnaryExpr`: all Stage 1 JSONB operators (`->`, `->>`, `#>`, `#>>`, `@>`, `<@`, `?`, `?|`, `?&`, `||`, `-`, `#-`) and arithmetic/comparison/logical operators on non-timezone-dependent types are `IMMUTABLE`.
   - `BoundColumnRefExpr`:
     - Must reference a real user column of the target table (reject hidden `_rowid` with `0A000`).
     - When `ctx == GENERATED_STORED`: reject referencing another `GENERATED` column or the column itself (`SQLSTATE 42P17`: *"cannot use generated column in column generation expression"* — matching PostgreSQL's non-chaining rule, which guarantees a single non-recursive evaluation pass!).
     - Record `table.columns[col_idx].col_id` into `referenced_col_ids`.
   - Note: `GENERATED_STORED` columns MAY be referenced freely by `INDEX_KEY_EXPR`, `INDEX_PREDICATE`, `CHECK` constraints, and `PRIMARY KEY` / `UNIQUE` / `FOREIGN KEY` constraints.

### 3.2 `GENERATED ALWAYS AS (expr) STORED` Columns

#### Parser & AST (`src/parser/ast.hpp`, `src/parser/parse_ddl.cpp`)
- Add `enum class GeneratedKind : uint8_t { NONE = 0, STORED = 1, VIRTUAL = 2 };` in `src/common/base/index_enums.hpp` (or `src/common/base/table_enums.hpp`, keeping `parser/ast.hpp` free of `catalog/` includes).
- Extend `ast::ColumnSpec`:
  - `GeneratedKind generated_kind = GeneratedKind::NONE;`
  - `std::unique_ptr<ast::Expr> generated_expr;`
  - `std::string generated_expr_sql;` (canonicalized via `ast::FormatExpr(*generated_expr)` — identical to `default_expr_sql` and `check_constraints`).
- In `ParseColumnDef` / `ApplyColumnConstraint` (`parse_ddl.cpp:572, 733`):
  - Recognize `PG_QUERY__CONSTR_TYPE__CONSTR_GENERATED` (`constr->generated_when == 'a'`).
  - Inspect `constr->raw_expr` and storage kind (`col_def->generated` / PG 18 `constr->generated_when` + `constr->is_no_inherit` / `generated` storage flag — verify exact `PgQuery__Constraint` fields in `libpg-query 18.4` during implementation):
    - `GENERATED ALWAYS AS (expr) STORED` -> `GeneratedKind::STORED`.
    - `GENERATED ALWAYS AS (expr) VIRTUAL` or omitted storage keyword (which defaults to `VIRTUAL` in PG 18) -> reject with `SQLSTATE 0A000` (*"GENERATED ALWAYS AS (...) VIRTUAL is not supported; specify STORED"*).
  - Reject combining `GENERATED STORED` with `DEFAULT` or `GENERATED ... AS IDENTITY` (`SQLSTATE 42601`).
- Also parse `ALTER TABLE t ALTER COLUMN c DROP EXPRESSION [IF EXISTS]` (`PG_QUERY__ALTER_TABLE_TYPE__AT_DropExpression`) into `ast::AlterTableActionKind::DROP_EXPRESSION`.

#### Catalog & Protobuf (`src/catalog/catalog_types.hpp`, `src/catalog/proto/catalog.proto`, `catalog_codec.cpp`)
- `ColumnDef` additions:
  - `GeneratedKind generated_kind = GeneratedKind::NONE;`
  - `std::optional<std::string> generated_expr_sql;`
  - `std::vector<uint32_t> generated_ref_col_ids;` (sorted, deduplicated base column `col_id`s).
  - Helpers: `bool IsGenerated() const noexcept`, `bool IsGeneratedStored() const noexcept`.
- `ColumnDefPb` (`catalog.proto`, next free tag = **14**):
  ```protobuf
  uint32 generated_kind = 14;               // 0=NONE, 1=STORED, 2=VIRTUAL(reserved)
  string generated_expr_sql = 15;           // canonical SQL when generated_kind != 0
  repeated uint32 generated_ref_col_ids = 16;
  ```
- In `BindCreateTable` (`src/binder/bind_ddl.cpp`):
  - First pass: construct provisional table columns (names, types, `col_id`s, `generated_kind`).
  - Second pass: for each `GENERATED STORED` column, bind `generated_expr` against the provisional table, coerce/cast to the column's declared `LogicalType` (implicit assignment cast, matching PG), run `ValidateImmutableTableExpr(..., GENERATED_STORED)`, and persist canonical `generated_expr_sql` + `generated_ref_col_ids`.

#### DML Execution Semantics (`INSERT`, `UPSERT`, `UPDATE`, `COPY`, `FkEnforcer`)
- **Explicit assignment prohibition (Binder)**:
  - `INSERT INTO t (gen_col) VALUES (expr)`: allowed ONLY if `expr` is `ast::DefaultExpr` (`DEFAULT`); any other expression raises `SQLSTATE 428C9` (*"cannot insert a non-DEFAULT value into column \"...\""*).
  - `INSERT INTO t VALUES (...)` (unlisted columns): if a positional value targets a `GENERATED STORED` column, allowed ONLY if `DEFAULT`; otherwise `428C9`.
  - `UPDATE t SET gen_col = expr` and `INSERT ... ON CONFLICT DO UPDATE SET gen_col = expr`: allowed ONLY if `expr` is `DEFAULT`; otherwise `428C9`.
  - `COPY t (gen_col) FROM ...`: reject with `428C9`. `COPY t FROM ...` (omitted column list): skip `GENERATED STORED` columns when mapping input CSV/TEXT fields (exact PG behavior!), then evaluate `GENERATED STORED` columns before `COPY ... WHERE` and `PhysicalInsert`.
- **Single-Pass Evaluation Order (All Write Paths)**:
  1. Populate explicitly supplied base columns + `DEFAULT` / `IDENTITY` values (or merge `existing_row` + `SET` assignments in `UPDATE` / `ON CONFLICT DO UPDATE` / `FkEnforcer`).
  2. Evaluate every affected `GENERATED STORED` column (`PhysicalExpr` compiled once per DML plan / `CopyInSession` / `FkEnforcer`) from the updated base column slots and write into the generated column slot.
     - In `UPDATE`: a generated column `g` is marked affected iff `g` was explicitly set to `DEFAULT` OR any `col_id ∈ g.generated_ref_col_ids` is in the `UPDATE` target column set. Marking `g` affected also propagates `g` into `assigned_col_mask` so `modifies_pk_`, `modifies_unique_index_`, `affected_index_indices_`, `NOT NULL`, `CHECK`, and `FK` checks automatically see the new generated value!
  3. Enforce `NOT NULL` and `CHECK` constraints.
  4. Encode PK + update all inline indexes (`InlineIndexEvaluator`) + enforce FKs.
  5. Project `RETURNING` (sees computed generated values!).
- **Column Pruning (`src/optimizer/rewrites/column_pruning.cpp`)**:
  - For `UPDATE` / `ON CONFLICT DO UPDATE`, preserve all base columns referenced by any affected `GENERATED STORED` column so the recomputation expression always has valid input slots!

#### DDL & `pg_catalog`
- `ALTER TABLE ADD COLUMN ... GENERATED ALWAYS AS (expr) STORED`:
  - Explicitly excluded from the O(1) `missing_default_value` fast path (`alter_table_columns.cpp:342`); triggers `StreamRewriteNonPkTable` to evaluate and materialize the generated value on every existing row (identical to PG).
- `ALTER TABLE DROP COLUMN c`:
  - Check all other columns' `generated_ref_col_ids`. Under `RESTRICT`, reject with `SQLSTATE 2BP01` (*"cannot drop column ... because generated column ... depends on it"*). Under `CASCADE`, drop the dependent generated column (and recursively any indexes/constraints depending on it).
- `ALTER TABLE RENAME COLUMN` / `RENAME TABLE`:
  - Rewrite every `generated_expr_sql` via existing `RenameColumnInExpr` / `RenameTableInExpr` (`alter_table_helpers.cpp:261`).
- `ALTER TABLE ALTER COLUMN c DROP EXPRESSION [IF EXISTS]`:
  - If `c` is `GENERATED STORED`, clears `generated_kind = NONE`, `generated_expr_sql.reset()`, `generated_ref_col_ids.clear()`, turning it into an ordinary stored column (O(1) metadata-only change!). If not generated: no-op with `IF EXISTS`, else `SQLSTATE 42809`.
- `ALTER TABLE ALTER COLUMN c SET/DROP DEFAULT`: reject on generated column (`42809`).
- `ALTER TABLE ALTER COLUMN c TYPE ...`: reject if `c` is generated (`0A000`) or referenced by any generated column (`0A000`, consistent with PG).
- `pg_catalog`:
  - `pg_attribute` (`pg_live_catalog_tables.cpp:612, 638`): emit `attgenerated = "s"` and `atthasdef = true` for `GENERATED STORED` columns.
  - `pg_attrdef` (`pg_live_catalog_tables.cpp:812`): emit row with `adbin = *col.generated_expr_sql` for `GENERATED STORED` columns.

---

### 3.3 Expression Indexes & Partial Indexes (`WHERE`)

#### Parser & AST (`src/parser/ast.hpp`, `src/parser/parse_ddl.cpp`)
- Extend `ast::IndexColumnSpec`:
  ```cpp
  struct IndexColumnSpec {
    std::string col_name;               // Non-empty iff plain column
    std::unique_ptr<ast::Expr> expr;    // Non-null iff expression key
    bool is_desc = false;
    std::string opclass;
  };
  ```
- Extend `ast::CreateIndexStmt`:
  - `std::unique_ptr<ast::Expr> where_clause;` (nullable; populated from `stmt.where_clause` in `ParseIndexStmt`).
- In `ParseIndexStmt` (`parse_ddl.cpp:1973, 2072`):
  - Remove rejections of `stmt.where_clause` and `elem.expr`.
  - If `elem.expr` is a bare `ast::ColumnRefExpr` (e.g. `((col))`), normalize it to a plain column ref or keep as plain column when `col_name` matches a column without wrapping operations (matching PG, where `(col)` is stored as plain column `col`!).
  - Parse `where_clause` via `ParseExpr`.

#### Catalog & Protobuf (`src/catalog/catalog_types.hpp`, `src/catalog/proto/catalog.proto`, `catalog_codec.cpp`)
- Extend `IndexColumnDef`:
  ```cpp
  struct IndexColumnDef {
    uint32_t col_idx = 0;                       // Valid iff !is_expression
    bool is_desc = false;
    bool is_expression = false;
    std::string expr_sql;                       // Canonical SQL when is_expression == true
    LogicalType expr_type = LogicalType::Null();// Resolved output type when is_expression == true
    std::vector<uint32_t> referenced_col_ids;   // Sorted base col_ids when is_expression == true

    [[nodiscard]] bool IsPlainColumn() const noexcept { return !is_expression; }
    [[nodiscard]] bool IsExpression() const noexcept { return is_expression; }
    [[nodiscard]] const LogicalType& KeyType(const TableCatalogEntry& tbl) const noexcept;
    bool operator==(const IndexColumnDef&) const = default;
  };
  ```
- Extend `IndexCatalogEntry` & `CreateIndexRequest`:
  - `std::optional<std::string> predicate_sql;` (canonical SQL of `WHERE` clause).
  - `std::vector<uint32_t> predicate_ref_col_ids;` (sorted base column `col_id`s).
  - Helpers on `IndexCatalogEntry`:
    - `bool IsInlineIndex() const noexcept { return !IsSidecarIndex(); }` (true for `BTREE` and `GIN`).
    - `bool HasExpressions() const noexcept;`
    - `bool HasPredicate() const noexcept { return predicate_sql.has_value(); }`
    - `bool IsPlainBtree() const noexcept { return IsBtree() && !HasExpressions() && !HasPredicate(); }`
    - `std::vector<uint32_t> AllReferencedColumnIds(const TableCatalogEntry& tbl) const;` (union of plain key `col_id`s, expression key `referenced_col_ids`, and `predicate_ref_col_ids`).
- Protobuf extensions (`src/catalog/proto/catalog.proto`):
  - `IndexColumnDefPb` (next free tag = **3**):
    ```protobuf
    bool is_expression = 3;
    string expr_sql = 4;
    LogicalTypePb expr_type = 5;
    repeated uint32 referenced_col_ids = 6;
    ```
  - `IndexCatalogEntryPb` (next free tag = **15**):
    ```protobuf
    GinIndexSpecPb gin_spec = 15;              // Part 2B
    bool has_predicate = 16;
    string predicate_sql = 17;
    repeated uint32 predicate_ref_col_ids = 18;
    ```

#### Binding (`src/binder/bind_ddl_index.cpp`)
- Reject `HasExpressions()` or `HasPredicate()` on Sidecar AMs (`HNSW`, `BM25`, `TRIGRAM`, `GRAPH`) with `SQLSTATE 0A000` (*"expression and partial indexes are only supported for B-Tree and GIN indexes"*).
- For each `IndexColumnSpec`:
  - Plain column: resolve `col_idx` (existing behavior).
  - Expression: bind `expr` against target table, check `ValidateImmutableTableExpr(..., INDEX_KEY_EXPR)`, reject non-orderable/non-indexable types for B-Tree (e.g. `VECTOR` cannot be B-Tree key -> `42804`), canonicalize via `ast::FormatExpr` and store `expr_sql`, `expr_type`, `referenced_col_ids`.
- For `where_clause`:
  - Bind against target table, verify boolean type (or implicit bool cast), check `ValidateImmutableTableExpr(..., INDEX_PREDICATE)`, canonicalize and store `predicate_sql` + `predicate_ref_col_ids`.

#### Unified Inline Index Evaluator & Maintenance Pipeline (`src/plan/inline_index_spec.hpp`, `src/execution/inline_index_eval.{hpp,cpp}`)
To eliminate duplicated inline-index encoding logic across `PhysicalInsert`, `PhysicalUpdate`, `PhysicalDelete`, `PhysicalLockRows`, `FkEnforcer`, `CopyInSession`, `ddl/index_backfill.cpp`, and `ddl/alter_table_rewrite.cpp`, introduce a unified execution-layer abstraction (with the binder-free data structures `CompiledIndexKey`, `CompiledInlineIndex`, `CompiledGeneratedCol`, and `CompiledAnalyzeIndexSpec` living in `src/plan/inline_index_spec.hpp` so `plan/`, `optimizer/`, `execution/`, `execution/stats/`, `ddl/`, and `server/` all share them cleanly under Rule 2v):

```cpp
struct CompiledIndexKey {
  bool is_expression = false;
  uint32_t col_idx = 0;
  bool is_desc = false;
  LogicalType key_type;
  std::unique_ptr<PhysicalExpr> expr;  // Non-null iff is_expression
};

struct CompiledInlineIndex {
  size_t index_pos = 0;                // Position in table->indexes
  const IndexCatalogEntry* entry = nullptr;
  std::unique_ptr<PhysicalExpr> predicate;  // Non-null iff entry->HasPredicate()
  std::vector<CompiledIndexKey> keys;
  std::vector<uint32_t> referenced_col_indices;  // Resolved from col_ids for dirty/pruning checks
};

// Evaluates a single row against a CompiledInlineIndex:
// - B-Tree: returns std::nullopt if partial predicate is FALSE/NULL; otherwise EncodedIndexRecord.
// - GIN (Part 2B): returns empty vector if partial predicate is FALSE/NULL or key is NULL;
//   otherwise sorted, deduplicated encoded GIN keys (without [0x02][sid][iid] or [pk_cols]).
```

**Where compilation happens (strictly respecting layer firewalls):**
- A single helper `CompileTableInlineIndexes(const TableCatalogEntry&, const Catalog&, ...)` lives in `src/optimizer/physical/` (or `src/binder/` + `src/optimizer/physical/expr_lowering.hpp`) so `Parser → Binder → PhysicalExpr` lowering is NEVER called from `src/catalog/` or `src/execution/`.
- **`PhysicalOptimizer`** (`physical_dml_lowering.cpp`): compiles `std::vector<CompiledInlineIndex>` and `std::vector<CompiledGeneratedCol>` and attaches them to `PhysicalInsertNode`, `PhysicalUpdateNode`, `PhysicalDeleteNode`, and `PhysicalLockRowsNode` (or passes them to `FkEnforcer` for child tables with cascades).
- **`CopyInSession`** (`src/server/copy/copy_executor.cpp`): calls the exact same compiler helper once at `COPY` start and passes both generated-column evaluators and compiled inline indexes into `PhysicalInsert`.
- **`CREATE INDEX` Backfill (`src/ddl/index_backfill.{hpp,cpp}`)**:
  - `src/catalog/catalog_ddl_index_seq.cpp` keeps plain-column non-partial B-Tree backfill untouched (so low-level `rocksql_storage_txn_tests` calling `CatalogStore::CreateIndexInTxn` directly remain unaffected), AND adds `CatalogStore::AllocateIndexIdForBackfill(...)` + `CatalogStore::CommitIndexMetadataInTxn(req, allocated_index_id, txn)` (checking name collision, stamping `pending_commit_ts_stamp = true`, and persisting `TableCatalogEntryPb` strictly **after** backfill and unique validation succeed so failed backfills never leave staged catalog metadata).
  - In `src/ddl/ddl_executor.cpp`: when `req.access_method == GIN || req.HasExpressions() || req.HasPredicate()`, `ExecuteCreateIndex` reserves `index_id`, compiles `CompiledInlineIndex`, runs `ddl::BackfillInlineIndexInTxn(...)`, and only then calls `CommitIndexMetadataInTxn`:
    - Scans `cf_data` prefix via `txn->ScanPrefix(table_prefix)`.
    - For B-Tree: evaluates predicate & keys -> skips non-matching rows -> enforces `UNIQUE` via existing `SortedSpillFile` + `SpillMergeCursor` (bounded RAM) -> buffers `cf_index` entries via `txn->BufferPut`.
    - For GIN (Part 2B): evaluates predicate & extracts sorted keys -> buffers `[0x02][sid][iid][gin_key][pk_cols]` entries via `txn->BufferPut`.
    - Atomic with the enclosing transaction (supports explicit `BEGIN; CREATE INDEX ...; ROLLBACK/COMMIT`!).
- **`ALTER TABLE` Rewrite (`src/ddl/alter_table_rewrite.cpp`)**:
  - Compiles `CompiledInlineIndex` for all inline indexes on the rewritten table and emits `cf_index` entries during `StreamRewriteNonPkTable` / `StreamRewritePkChangingTable` (both B-Tree and GIN!).
- **`ALTER TABLE` Metadata Operations (`alter_table_columns.cpp`, `alter_table_executor.cpp`)**:
  - `DROP COLUMN`: checks `idx.AllReferencedColumnIds(cur)`. Under `RESTRICT`, rejects if referenced by any expression/partial/GIN index (`2BP01`); under `CASCADE`, drops the index cleanly (enqueuing its `cf_index` range into `DeferredDropQueue`).
  - `RENAME COLUMN` / `RENAME TABLE`: rewrites `kc.expr_sql` and `idx.predicate_sql` via `RenameColumnInExpr` / `RenameTableInExpr`.
  - `ALTER COLUMN TYPE`: if column is referenced by an expression/partial/GIN index, re-binds and validates the index expression/predicate against the new column type (updating `kc.expr_type`!) and rebuilds the index during the table rewrite.
- **`UpdatePlanBuffer` (`src/execution/operators/update_plan_buffer.cpp`)**:
  - Extend `RowMutationPlan` to hold:
    - `std::vector<BtreeIndexDelta>` where each entry has `std::optional<EncodedIndexRecord> old_rec` and `std::optional<EncodedIndexRecord> new_rec` (handling partial-index enter/leave/stay transitions seamlessly: if `old_rec == new_rec`, skip!).
    - `std::vector<GinIndexDelta>` (Part 2B) holding `std::vector<std::string> keys_to_delete` and `std::vector<std::string> keys_to_put` (already diffed against `old_keys` vs `new_keys`!).
- **`ON CONFLICT` Arbiter Matching (`src/binder/bind_dml.cpp`, `src/execution/operators/insert.cpp`)**:
  - Support `ON CONFLICT (col_or_expr [, ...]) [WHERE arbiter_pred]` matching unique B-Tree indexes (plain, expression, or partial):
    - Non-partial unique index matches when key list matches (ignoring order for plain columns, or matching normalized expressions).
    - Partial unique index matches ONLY if `ON CONFLICT ... WHERE arbiter_pred` is provided AND `PredicateImplies(arbiter_pred, index.predicate)` holds (exact PG semantics!).
    - In `PhysicalInsert::ConsumeRowWithOnConflict`, if an arbiter or non-arbiter partial unique index's predicate evaluates to `FALSE`/`NULL` for the incoming row, skip locking/probing that index!

#### Optimizer Support for Expression & Partial Indexes

1. **Canonical Expression Normalization (`src/binder/expr_canonicalizer.{hpp,cpp}`)**:
   - Placed in `src/binder/` (alongside `BoundExprEquals` in `bound_expr_utils.cpp`) so both `bind_dml.cpp` (`ON CONFLICT ... WHERE` arbiter matching) and `src/optimizer/` reuse it cleanly without circular dependencies.
   - Produces a canonical clone of a `BoundExpr` for structural equivalence matching via existing `BoundExprEquals`:
     - Normalizes JSONB subscript read `BoundScalarFuncExpr("__jsonb_subscript", {doc, key})` → `BoundBinaryExpr(BinaryOp::JSON_GET, doc, key)` so `doc['a']['b']` and `doc->'a'->'b'` match identically!
     - Normalizes commutative comparison orientation (`const <op> expr` → `expr <flipped_op> const`, already partially done in `index_selection.cpp`).
     - Strips no-op identity casts (`CAST(x AS T)` when `x.type == T`).
   - Reused by: Expression B-Tree matching (2A), Partial predicate implication (2A), Expression `IndexStats` lookup (2A), and GIN target expression matching (2B).

2. **Expression B-Tree Index Matching (`src/optimizer/physical/index_selection.cpp`)**:
   - Parse & bind each candidate `idx`'s expression keys and predicate once per `LogicalGet` optimization pass (caching bound expressions per `IndexCatalogEntry` for that optimization pass).
   - Generalize `TryExtractColPredicate` to `TryExtractKeyPredicate`:
     - For plain column key `kc`: matches `BoundColumnRefExpr(kc.col_idx)` (fast path).
     - For expression key `kc`: matches any scan-dependent LHS whose canonical form satisfies `BoundExprEquals(Canon(lhs), Canon(kc_bound_expr))` against a scan-invariant RHS (`=`, `<`, `<=`, `>`, `>=`, `IN`, prefix `LIKE`).
   - **Expression `ORDER BY` sort elision (design call)**: Keep core `OrderKey` / `PhysicalProperties` strictly `ColumnBinding`-only (preserving trivial value semantics & hashability across joins, windows, and aggregates; `GENERATED STORED` columns already participate in full `OrderKey` propagation!). For expression B-Tree indexes, perform localized single-table sort elision in `LowerSortNode` / `LowerLimitNode` over `LogicalSort([LogicalProjection]([LogicalFilter](LogicalGet)))` (plus optional enclosing `LogicalLimit`), matching `ORDER BY (doc->>'created_at') DESC` against `CREATE INDEX ON t ((doc->>'created_at') DESC)` (checking partial predicate implication if partial).
   - `AreColumnsCoveredBySecondaryIndex`: returns `false` when `idx.HasExpressions()` and any base column (outside PK) is projected (forces clean base-table `MultiGet`); zero-column `COUNT(*)` remains covering when `residual_filter` is empty!
   - `index_scan_bounds.cpp` & `multi_index_scan.cpp`: replace `table->columns[kc.col_idx].type` with `kc.KeyType(*table)` so search bound encoding and `KeyCodec::BuildTableLogicalKeyFromIndexEntry` work uniformly for expression keys!

3. **Partial Index Predicate Implication (`src/binder/predicate_implication.{hpp,cpp}`)**:
   - Placed in `src/binder/` so both `bind_dml.cpp` (`ON CONFLICT ... WHERE`) and `src/optimizer/` share the exact same prover.
   - Function: `bool PredicateImplies(std::span<const BoundExpr* const> query_conjuncts, const BoundExpr& index_predicate)`.
   - Decomposes `index_predicate` into CNF conjuncts `P_1 ∧ ... ∧ P_m`; returns `true` iff EVERY `P_j` is implied by `query_conjuncts`:
     - **Rule 1 (Exact Normalized Match)**: `∃ q ∈ query_conjuncts` such that `BoundExprEquals(Canon(q), Canon(P_j))`.
     - **Rule 2 (Constant Domain / Range Implication on Same Canonical Target `E`)**:
       - `E = c1` implies: `E > c2` (if `c1 > c2`), `E >= c2` (if `c1 >= c2`), `E < c2` (if `c1 < c2`), `E <= c2` (if `c1 <= c2`), `E <> c2` (if `c1 != c2`), `E IN (...)` (if `c1` in list), `E IS NOT NULL`.
       - `E > c1` implies: `E > c2` (if `c1 >= c2`), `E >= c2` (if `c1 >= c2`), `E <> c2` (if `c1 >= c2`), `E IS NOT NULL`.
       - `E >= c1` implies: `E > c2` (if `c1 > c2`), `E >= c2` (if `c1 >= c2`), `E <> c2` (if `c1 > c2`), `E IS NOT NULL`.
       - Symmetric rules for `<` / `<=`.
       - `E IN (c1, ..., ck)` (all non-NULL) implies `E IS NOT NULL`, and implies `E <op> c` if every `ci` satisfies `ci <op> c`.
       - `E @> c1` (JSONB) implies `E IS NOT NULL` (and `E ? k` for every top-level key `k` of object `c1`!).
     - **Rule 3 (Strict Operator Nullability)**: any strict binary predicate on `E` (including `=`, `<`, `<=`, `>`, `>=`, `<>`, `LIKE`, `@>`, `?`, `?|`, `?&`) implies `E IS NOT NULL`.
     - **Rule 4 (Disjunctions)**:
       - `Q => (P_a OR P_b)` if `Q => P_a` or `Q => P_b`.
       - `(Q_a OR Q_b) => P` if `Q_a => P` AND `Q_b => P`.
   - **Soundness**: strictly conservative — any unrecognized predicate returns `false`, guaranteeing zero wrong results.
   - Note on residual filter: when `PredicateImplies` succeeds, the query's own `WHERE` predicate STILL stays in `residual_filter` (unless fully subsumed by B-Tree bounds), guaranteeing exact correctness even for non-exact implications (e.g. `x = 5` using `WHERE x > 0`).

4. **Mandatory Legacy `IsBtree()` Audit Checklist**:
   All existing sites that assume `idx.IsBtree()` implies a full-table plain-column B-Tree MUST be updated to check `idx.IsPlainBtree()` (or explicitly handle partial/expression indexes):
   - `src/optimizer/analysis/predicate_properties.cpp` (`UniqueKey` derivation -> `idx.IsPlainBtree()` ONLY!)
   - `src/optimizer/point_planner.cpp` (require `idx.IsPlainBtree()` unless predicate implied & expression matched)
   - `src/optimizer/physical/inlj_selection.cpp` (`idx.IsPlainBtree()`)
   - `src/optimizer/physical/physical_ordered_agg.cpp` (`idx.IsPlainBtree()`, or verify predicate implication)
   - `src/execution/fk_enforcer.cpp` (`ProbeParentKey` / `FindBestChildIndex` -> `idx.IsPlainBtree()` ONLY; `ON DELETE`/`ON UPDATE` cascades -> ALL `idx.IsInlineIndex()` via `CompiledInlineIndex`!)
   - `src/optimizer/rewrites/column_pruning.cpp` (preserve `idx.AllReferencedColumnIds(table)` for `LogicalDelete` and `LogicalUpdate`, plus `col.generated_ref_col_ids` for affected generated columns!)
   - `src/optimizer/psp_dispatcher.cpp`, `in_list_rewrite.cpp`, `runtime_filter_pushdown.cpp`, `join_order_pricing.cpp`, `selectivity_join_index.cpp`, `cost_model_logical.cpp`, `aqe_safety_gates.cpp`, `adaptive_join.cpp` -> guard on `idx.IsPlainBtree()` where plain `kc.col_idx` or full-table coverage is assumed.

#### `pg_catalog` Updates (2A)
- `FormatPgIndexDef` (`src/catalog/pg_catalog/pg_formatters.cpp`):
  - Wrap expression keys in `(<expr_sql>)` (with `DESC` if `kc.is_desc`).
  - Append ` WHERE (<predicate_sql>)` if `idx.HasPredicate()`.
  - When `colno > 0`, return `kc.expr_sql` for expression key positions.
- `pg_index` (`src/catalog/pg_catalog/pg_live_catalog_tables.cpp`):
  - Output `0` in `indkey` for every expression key position (`kc.IsExpression()`).
  - Populate `indexprs` with canonical serialized expression list when `idx.HasExpressions()`, and `indpred` with `*idx.predicate_sql` when `idx.HasPredicate()`.

### 3.4 Expression & Partial Index CBO Statistics (`ANALYZE` & Selectivity)

#### Catalog Stats Representation (`src/catalog/catalog_types.hpp`, `src/catalog/proto/catalog.proto`)
- Add `IndexStats` to `TableStats`:
  ```cpp
  struct IndexStats {
    uint32_t index_id = 0;
    uint64_t indexed_row_count = 0;     // Estimated rows satisfying partial predicate (or full table)
    double indexed_frac = 1.0;          // Fraction in [0.0, 1.0] of table rows included in index
    // One ColumnStats per expression key position; col_id stores key_pos (0-based in index.key_columns).
    std::vector<ColumnStats> expr_key_stats;
  };
  ```
- `TableStatsPb` (next free tag = **5**):
  ```protobuf
  message IndexStatsPb {
    uint32 index_id = 1;
    uint64 indexed_row_count = 2;
    double indexed_frac = 3;
    repeated ColumnStatsPb expr_key_stats = 4;
  }
  // In TableStatsPb:
  repeated IndexStatsPb index_stats = 5;
  ```
- `TableStats::BuildEncodedCaches()` builds encoded MCV/histogram/min/max caches for every `ColumnStats` inside `index_stats[i].expr_key_stats` as well.

#### Layer-Clean `ANALYZE` Execution (`src/execution/stats/stats_analyzer.{hpp,cpp}`)
- Because `src/execution/stats/` cannot include `parser/` or `binder/` (Rule 2v/2w), extend `AnalyzeRunOptions`:
  ```cpp
  struct CompiledAnalyzeIndexSpec {
    uint32_t index_id = 0;
    std::unique_ptr<PhysicalExpr> predicate;  // Optional partial predicate
    struct ExprKey {
      uint32_t key_pos = 0;
      LogicalType type;
      std::unique_ptr<PhysicalExpr> expr;
    };
    std::vector<ExprKey> expr_keys;
  };
  ```
- `Session::ExecuteAnalyze` and `Database::RunAutoAnalyzeInternal` (both in `src/server/`) compile `CompiledAnalyzeIndexSpec` for every table index where `idx.HasExpressions() || idx.HasPredicate()` and pass them in `AnalyzeRunOptions`.
- Inside `ScanAndSampleTable`:
  - For each scanned/sampled row, evaluate `spec.predicate` (if present) to count matching rows -> `indexed_frac` and `indexed_row_count`.
  - For matching rows, evaluate each `ExprKey::expr` and feed the resulting `Value` directly into the **existing `ColumnStatsAccumulator` + `BuildColumnStatsFromSample`** pipeline (exact same Haas-Stokes NDV, top-100 MCV, 100-bucket equi-depth histogram, `null_frac`, `avg_width`!).
  - Cost overhead: zero when a table has no expression/partial indexes; evaluated strictly over the existing sampled rows otherwise.

#### Optimizer Selectivity & Cost Integration (`src/optimizer/cbo/`)
- **Clean `BoundExpr` / `PhysicalExpr` split (design call)**:
  1. **Range costing (`EstimateSingleRangeSelectivityT`, both `BoundExpr` & `PhysicalExpr`)**: generalize from `std::vector<uint32_t> key_cols` to accept `const IndexCatalogEntry* index` (nullable for PK scans). For each key position `pos`, look up `table_stats->FindColumnStats(col_id)` for plain columns OR `table_stats->FindIndexExprKeyStats(index->index_id, pos)` for expression keys! This gives exact expression-index range cardinality in BOTH candidate costing and `AnnotateNodeCost` without duplicating canonicalization onto `PhysicalExpr`.
  2. **Filter expression lookup (`BoundExpr` path in `EstimateSelectivityLogical` / candidate costing)**: when `EstimateSingleComparisonSelectivityT` sees a non-column `BoundExpr` LHS, check `table_stats->index_stats` (passing `TableCatalogEntry*` + enclosing filter conjuncts via an optional pointer on `SelectivityConfig`) for a matching `Canon(lhs)` expression key whose partial predicate (if any) is implied by the enclosing conjuncts. If matched, run the exact existing `ColumnStats` MCV + histogram + NDV selectivity formula; `LogicalProperties` carries the resulting cardinality cleanly into `AnnotateNodeCost`.
  3. **Partial index scan costing (`CostModel::BuildIndexScanAccessPath` / `EstimateIndexScanCost`)**: cap estimated index-entry rows by `effective_table_rows * idx_stats.indexed_frac` (or `Selectivity(predicate)` if `ANALYZE` hasn't run yet) and use `indexed_row_count` for B-Tree height/LSM probe cost, so the optimizer accurately favors compact partial indexes over full scans and full-table indexes!

---

## 4. Part 2B — Inline `USING gin` Inverted Index Engine & JSONB Structural CBO

### 4.1 Catalog, `IndexAccessMethod::GIN`, and `GinIndexSpec`

- **`src/common/base/index_enums.hpp`**:
  - Add `GIN = 5` to `IndexAccessMethod`.
  - Add `enum class GinOpClassKind : uint8_t { JSONB_OPS = 0, JSONB_PATH_OPS = 1 };` (reserving `2` for future `ARRAY_OPS`).
- **`src/catalog/index_am.hpp` & `src/catalog/index_am.cpp`** (Rule 3f compliant — zero concrete spec in `catalog_types.hpp`!):
  - Constant: `inline constexpr uint32_t kIndexAmOidGin = 2742;` (matching PostgreSQL `pg_am.oid = 2742`, cross-pinned in `pg_catalog_virtual.hpp` and `static_tables.cpp`).
  - Concrete `final` spec class `GinIndexSpec : public IndexAmSpec`:
    - `static constexpr IndexAccessMethod kAccessMethod = IndexAccessMethod::GIN;`
    - `GinOpClassKind opclass = GinOpClassKind::JSONB_OPS;`
    - Implements `method()`, `Equals(...)`, `ReferencesExtraColumnId(...)` (`false`), `WithRenamedColumn(...)` (`nullptr`).
  - `IndexAmDescriptor` entry in `kIndexAmDescriptors[5]`:
    - `sql_name = "gin"`, `display_name = "GIN"`, `pg_am_oid = 2742`, `sidecar_kind = std::nullopt` (`IsSidecarIndex() == false`, `IsInlineIndex() == true`!).
    - `supports_unique = false`, `supports_ordering = false`, `supports_with_options = false`, `supports_opclass = true`, `min_key_columns = 1`, `max_key_columns = 1`.
    - `format_key_column_suffix`: prints `" jsonb_path_ops"` when `opclass == JSONB_PATH_OPS` (omits default `jsonb_ops`, matching PG `pg_get_indexdef`).
- **`src/catalog/proto/catalog.proto`**:
  - `IndexAccessMethodPb`: add `INDEX_AM_GIN = 5;`.
  - `GinIndexSpecPb`: `uint32 opclass = 1;` attached at `IndexCatalogEntryPb` field `15`.
- **Parser & Binder (`parse_ddl.cpp`, `bind_ddl_index.cpp`)**:
  - Allow `"gin"` in `ParseIndexStmt` allowlist and allow opclasses on `"gin"`.
  - In `BindCreateIndex`:
    - Verify the single key column or expression resolves to `TypeId::JSONB` (reject other types with `SQLSTATE 42704`: *"data type ... has no default operator class for access method \"gin\""*).
    - Map `opclass`: `""` or `"jsonb_ops"` -> `JSONB_OPS`; `"jsonb_path_ops"` -> `JSONB_PATH_OPS`; anything else -> `42704`.
    - Reject `DESC` ordering (`0A000`) and `UNIQUE` (`0A000`) via existing `IndexAmDescriptor` capability flags.

### 4.2 Extensible `GinOpClass` Key & Query Extraction (`src/common/types/jsonb_gin.{hpp,cpp}`)

Placing the pure Binary-JSONB GIN key extractor & query planner in `src/common/types/` keeps it zero-DOM, zero-dependency, unit-testable in `rocksql_storage_txn_tests`, and accessible from `execution/`, `optimizer/`, `ddl/`, and `execution/stats/` without any firewall issues.

#### Prefix-Free GIN Key Wire Format
Every GIN posting entry in UDT `cf_index` has the layout:
```text
Key: [0x02][storage_id: 4B BE][index_id: 4B BE][gin_key (prefix-free)][pk_cols (ASC)]
Val: "" (0 bytes)
```
**Critical Invariant — Prefix-Freedom**: Every `gin_key` MUST be self-delimiting so no valid `gin_key` is a byte-prefix of another valid `gin_key`. This guarantees:
1. Prefix range `[prefix || gin_key, prefix || IncrementPrefix(gin_key))` matches **exclusively** posting entries for `gin_key` (never leaking `"ab"` into `"a"`).
2. Extracting encoded PK bytes from an iterator key is O(1) zero-copy slicing: `entry_key.substr(9 + gin_key.size())`.

To enforce prefix-freedom and prevent oversized LSM keys:
- **`kMaxGinStringKeyBytes = 1024`**: any string key or value `<= 1024` bytes is encoded with TiDB 8-byte chunking (`EncodeBytesChunked`, self-delimiting and already in `jsonb_key_codec.cpp`); any string `> 1024` bytes is hashed with 128-bit `XXH3_128bits` into a fixed 17-byte key under a dedicated hashed tag so wide documents NEVER fail `INSERT` and remain 100% exact via mandatory residual recheck!

#### OpClass 1: `jsonb_ops` (Default — Supports `@>`, `?`, `?|`, `?&`, plus Stage 3 `@?`/`@@`)
Walks the Binary JSONB slice directly (zero DOM!) and emits sorted, deduplicated keys:

| JSONB Element | Tag Byte | Payload (Prefix-Free) | Notes |
| :--- | :---: | :--- | :--- |
| Object key, Array string element, or Root scalar string (`<= 1024B`) | `0x01` | `EncodeBytesChunked(utf8)` | Mirrors PG `JGINFLAG_KEY`: allows `doc ? 'a'` to match `{"a": ...}`, `["a"]`, and `'"a"'` without falsely matching `{"k": "a"}`! |
| Same as `0x01`, length `> 1024B` | `0x02` | `XXH3_128bits(utf8)` (16B) | Lossy hashed fallback; exact recheck resolves collisions. |
| Direct Object-Property String value (`<= 1024B`) | `0x03` | `EncodeBytesChunked(utf8)` | Distinguishes `{"k": "v"}` from `{"v": 1}` and `["v"]`. |
| Direct Object-Property String value (`> 1024B`) | `0x04` | `XXH3_128bits(utf8)` (16B) | Lossy hashed fallback. |
| Scalar `null` (any position) | `0x05` | *(0 bytes)* | Fixed 1-byte key. |
| Scalar `bool` (any position) | `0x06` | `0x00` (`false`) / `0x01` (`true`) | Fixed 2-byte key. |
| Scalar `number` (any position) | `0x07` | Canonical `EncodeJsonbNumber` (`jsonb_key_codec.cpp`) | Self-delimiting (`sign_tag + exp10 + chunked sig_digits`); guarantees `1`, `1.0`, `1e0` and `0`, `-0.0` emit identical keys! |

*Edge case — deeply nested or empty containers*: Empty objects `{}` and empty arrays `[]` emit no keys of their own (their parent object key, if any, is already emitted via `0x01`).

#### OpClass 2: `jsonb_path_ops` (Compact — Supports `@>`, plus Stage 3 `@?`/`@@`)
Walks the Binary JSONB slice maintaining a rolling 64-bit path hash `h`:
- Start at root with `h = kPathSeed` (`0x9E3779B97F4A7C15ULL`).
- Entering object property `key`: `h_child = MixPathHash(h, key)` (`XXH3_64bits` over `[h_le:8B][key_bytes]`).
- Entering array element: `h_child = h` (array positions are intentionally ignored so `@>` matches elements at any array index!).
- At every scalar leaf (`null`, `bool`, canonical `number`, `string`):
  - `leaf_hash = MixLeafHash(h, leaf_tag, canonical_leaf_bytes)` (using canonical `EncodeJsonbNumber` for numbers so `1 == 1.0`).
  - Emit fixed 9-byte key: `[tag = 0x10][leaf_hash: 8B BE]`.
- Empty-container leaf rule: if a containment query RHS contains zero scalar leaves (e.g. `@> '{}'`, `@> '[]'`, `@> '{"a": {}}'`), `jsonb_path_ops` produces zero required keys and returns `FULL_SCAN_REQUIRED`.

#### Unified `GinQueryNode` Tree (Shared Across OpClasses & Ready for Stage 3 `jsonpath`)
```cpp
enum class GinQueryNodeKind : uint8_t {
  TERM,                // Single prefix-free encoded gin_key
  AND,                 // Intersection of 2+ children
  OR,                  // Union of 2+ children
  EMPTY_MATCH,         // Guaranteed 0 rows (e.g., doc ?| ARRAY[]::text[])
  FULL_SCAN_REQUIRED,  // Cannot prune via GIN (e.g., doc @> '{}', doc ?& ARRAY[]::text[])
};

struct GinQueryNode {
  GinQueryNodeKind kind = GinQueryNodeKind::FULL_SCAN_REQUIRED;
  std::string key;                       // Used when kind == TERM
  std::vector<GinQueryNode> children;    // Used when kind == AND / OR
};
```

**Operator-to-Query-Plan Mapping:**

| SQL Operator | `jsonb_ops` Plan | `jsonb_path_ops` Plan |
| :--- | :--- | :--- |
| `doc @> rhs_jsonb` | `AND` of all keys extracted from `rhs_jsonb` (or `FULL_SCAN_REQUIRED` if 0 keys, e.g. `'{}'`/`'[]'`). | `AND` of all 9-byte leaf path hashes extracted from `rhs_jsonb` (or `FULL_SCAN_REQUIRED` if 0 scalar leaves). |
| `doc ? rhs_text` | `TERM(KeyOrElemStr(rhs_text))`. | Not supported (`FULL_SCAN_REQUIRED`). |
| `doc ?\| rhs_text_arr` | `EMPTY_MATCH` if array has 0 non-NULL elements; else `OR` of `TERM(KeyOrElemStr(e))` for non-NULL elements. | Not supported (`FULL_SCAN_REQUIRED`). |
| `doc ?& rhs_text_arr` | `FULL_SCAN_REQUIRED` if array has 0 elements; `EMPTY_MATCH` if any element is SQL `NULL` (Wait: verify Stage 1/PG `?&` NULL behavior! In PG, `doc ?& ARRAY['a', NULL]` returns `FALSE` because NULL key never exists -> `EMPTY_MATCH`!); else `AND` of `TERM(KeyOrElemStr(e))`. | Not supported (`FULL_SCAN_REQUIRED`). |
| *(Stage 3 Future)* `doc @? path` / `doc @@ path` | Compiles `jsonpath` filter atoms into `AND`/`OR` of `TERM(...)` | Compiles equality/filter path atoms into `AND`/`OR` of 9B `TERM(...)` |

**Tree Simplification**: flatten nested `AND`/`OR`, deduplicate identical `TERM` keys, short-circuit `AND(..., EMPTY_MATCH)` -> `EMPTY_MATCH`, drop `FULL_SCAN_REQUIRED` inside `AND` (keep surviving selective terms!), and propagate `FULL_SCAN_REQUIRED` out of `OR`.

### 4.3 `KeyCodec` Extensions & Symmetric-Diff `UPDATE` Maintenance

- **`src/storage/key_codec.hpp`**:
  - `EncodeGinIndexKey(uint32_t storage_id, uint32_t index_id, std::string_view gin_key, std::span<const Value> pk_vals, std::span<const LogicalType> pk_types)` -> `[0x02][sid:4B][iid:4B][gin_key][pk_cols]`.
  - `EncodeGinTermPrefix(uint32_t storage_id, uint32_t index_id, std::string_view gin_key)` -> `[0x02][sid:4B][iid:4B][gin_key]`, plus `EncodePrefixUpperBound(prefix)` (`IncrementPrefix`, already in `key_codec.hpp`!).
  - `BuildTableLogicalKeyFromGinEntry(uint32_t table_id, std::string_view entry_key, size_t gin_key_len)` -> O(1) emits `[0x01][table_id:4B][0x00][entry_key.substr(9 + gin_key_len)]`.
- **DML Write Paths (via `CompiledInlineIndex`)**:
  - `INSERT` / `COPY`: evaluate partial predicate (if any) & key expression -> extract sorted deduped `new_keys` -> buffer `cf_index` `Put` for each key.
  - `DELETE`: evaluate partial predicate & key expression on old row -> extract `old_keys` -> buffer `cf_index` `Delete` for each key.
  - `UPDATE` / `ON CONFLICT DO UPDATE` / `FkEnforcer`:
    - If neither PK nor any column in `idx.AllReferencedColumnIds(table)` changed: **zero work**.
    - If PK changed: delete all `old_keys` under `old_pk`, put all `new_keys` under `new_pk`.
    - If PK unchanged (the 99% case, e.g., `UPDATE t SET doc['status'] = '"shipped"'`): two-pointer symmetric diff over sorted `old_keys` vs `new_keys`:
      - Emit `Delete` ONLY for `k ∈ old_keys \ new_keys`.
      - Emit `Put` ONLY for `k ∈ new_keys \ old_keys`.
      - Unchanged keys generate **zero RocksDB writes**.

### 4.4 Physical Plan & Streaming Zig-Zag `Seek()` Execution (`PhysicalGinIndexScan`)

#### Physical Plan Node (`src/plan/physical_plan.hpp`)
Add `PhysicalNodeKind::GIN_INDEX_SCAN` and `PhysicalGinIndexScanNode`:
- `std::shared_ptr<const TableCatalogEntry> table;`
- `IndexCatalogEntry index;` (includes `index_id`, `GinIndexSpec` via `am_spec`)
- **Runtime-bound predicate templates** (`GinScanPlanExpr`):
  - Represents the boolean `AND`/`OR` tree of matched GIN predicates (`op` ∈ `{JSON_CONTAINS, JSON_EXISTS, JSON_EXISTS_ANY, JSON_EXISTS_ALL}`, `std::unique_ptr<PhysicalExpr> rhs_expr`).
  - **Why store `rhs_expr` rather than only pre-baked constant keys?** So prepared statements with `$1` parameters (`WHERE doc @> $1`) AND expressions like `WHERE doc ? ('prefix_' || $1)` work seamlessly! At `PhysicalGinIndexScan::Init()`, each scan-invariant `rhs_expr` is evaluated once against `ParamValues` to materialize the concrete `GinQueryNode` tree (handling SQL `NULL` RHS by returning `EMPTY_MATCH`, since strict operators with `NULL` never match!).
- `std::vector<uint32_t> projected_col_indices;` (output columns).
- `std::vector<uint32_t> fetch_col_indices;` (union of `projected_col_indices` + columns required by `residual_filter`).
- `std::unique_ptr<PhysicalExpr> residual_filter;` (**mandatory** exact recheck of all pushed JSONB predicates + any additional table filters).
- `std::vector<RuntimeFilterProbe> rf_probes;` (optional runtime filters).

#### Streaming `GinPkCursor` Tree (`src/execution/operators/gin_index_scan.cpp`)
Because every `TERM` prefix in `cf_index` stores `[prefix || gin_key][pk_cols]` sorted in ascending `pk_cols` order and `TxnIterator` natively merges RocksDB UDT MVCC + uncommitted `TxnWriteBuffer` RYOW writes:

```cpp
class GinPkCursor {
 public:
  virtual ~GinPkCursor() = default;
  virtual Status Open() = 0;                          // Positions at first PK or EOF
  virtual Status Next() = 0;                          // Advances strictly past CurrentPk()
  virtual Status Seek(std::string_view target_pk) = 0;// Positions at first PK >= target_pk
  [[nodiscard]] virtual bool Valid() const noexcept = 0;
  [[nodiscard]] virtual std::string_view CurrentPk() const noexcept = 0;
};
```

- **`TermCursor`**: wraps `txn->ScanRange(term_prefix, term_upper)`.
  - Requires adding a `Status Seek(std::string_view key)` method on `TxnIterator` and `TxnWriteBuffer::Iterator` (merging RocksDB iterator `Seek(key)` + `TxnWriteBuffer::Iterator::Seek(key)` with exact MVCC/tombstone precedence, respecting `[lower, upper)` bounds).
  - `Seek(target_pk)` builds `seek_key = term_prefix || target_pk` and calls `TxnIterator::Seek(seek_key)` directly — skipping millions of non-matching posting entries in $O(\log N)$ LSM seeks!
  - Acquires SSI `SIRead` prefix lock `[term_prefix, term_upper)` under `SERIALIZABLE`.
- **`AndCursor` (Leapfrog / Zig-Zag Intersection)**:
  - Holds `2..M` child `GinPkCursor`s.
  - Loop: find `max_pk` across children; if all children equal `max_pk`, yield `max_pk`; otherwise call `child->Seek(max_pk)` on every lagging child (short-circuiting to EOF as soon as any child becomes invalid!).
  - Zero posting-list buffering — $O(M)$ memory regardless of posting list size!
- **`OrCursor` (Deduplicated Min-Heap Union)**:
  - Holds `2..M` child `GinPkCursor`s in a min-heap ordered by `CurrentPk()`.
  - Yields `min_pk`, then advances all children currently positioned at `min_pk` (deduplicating automatically).
  - `Seek(target_pk)` seeks all children to `target_pk` and rebuilds the small heap (so `AND(TERM, OR(TERM, TERM))` streams end-to-end with zero materialization!).
- **Safety Cap & Fallback**:
  - If `Init()` evaluates a runtime `$1` parameter into `EMPTY_MATCH`, emit 0 rows immediately.
  - If `Init()` evaluates a runtime `$1` parameter into `FULL_SCAN_REQUIRED` (e.g., user passes `$1 = '{}'::jsonb` to a prepared `WHERE doc @> $1` statement!), **transparently fall back** inside `PhysicalGinIndexScan` to a streaming `cf_data` prefix scan + `residual_filter` evaluation! This guarantees prepared statements NEVER return wrong results on empty-container parameters!
- **Batched Base-Row Fetch & Exact Recheck**:
  - Pull up to `1024` ascending encoded PKs from the root `GinPkCursor`.
  - Build `cf_data` keys `[0x01][effective_storage_id:4B][0x00][encoded_pk]` -> single batched `txn->MultiGet` -> decode `fetch_col_indices` into a `DataChunk` -> evaluate vectorized `residual_filter` -> project `projected_col_indices` -> emit!
  - Cooperative cancellation checked every batch.

### 4.5 Optimizer: GIN Candidate Discovery & Cost Model

#### Candidate Builder (`src/optimizer/physical/physical_gin_candidates.{hpp,cpp}`)
Invoked inside `LowerGetLeaf` (`physical_scan_candidates.cpp`) alongside `PhysicalSeqScanNode`, `PhysicalIndexScanNode`, `PhysicalMultiIndexScanNode`, `BM25`, and `TRIGRAM`:
1. Collect all MVCC-visible GIN indexes on `table` (`idx.access_method == IndexAccessMethod::GIN && idx.created_commit_ts <= snapshot_read_ts`).
2. For each candidate GIN index `idx`:
   - If `idx.HasPredicate()`, verify `PredicateImplies(filter_conjuncts, *bound_idx_predicate)`; skip if not implied.
   - Extract the canonical target expression `T = Canon(idx.key_columns[0])`.
   - Recursively match `filter_conjuncts` (including nested `AND` and `OR` subtrees!) against `(T, op, scan_invariant_rhs)` where:
     - `op == BinaryOp::JSON_CONTAINS` AND `lhs->type.id == TypeId::JSONB && rhs->type.id == TypeId::JSONB` (strictly excluding `ARRAY @> ARRAY` until `array_ops` is added!).
     - `op ∈ {JSON_EXISTS, JSON_EXISTS_ANY, JSON_EXISTS_ALL}` (only when `opclass == JSONB_OPS`).
   - For compile-time constant RHS, validate via `ExtractQueryPlan` that the resulting `GinQueryNode` is NOT `FULL_SCAN_REQUIRED` (if `EMPTY_MATCH`, `GIN_INDEX_SCAN` costs ~0 and wins immediately!).
   - For scan-invariant runtime RHS (e.g. `$1`), keep as a runtime template (skipping `FULL_SCAN_REQUIRED` only if the opclass doesn't support the operator at all).
   - Construct `PhysicalGinIndexScanNode` with the FULL original `filter_expr` as `residual_filter` (since GIN is always lossy and must recheck exact JSONB semantics + any extra non-GIN conjuncts).
3. Compete the resulting `PhysicalGinIndexScanNode` against all other `LowerGetLeaf` candidates using the unified `CostModel`.

#### GIN Cost Formula (`src/optimizer/cbo/cost_model.hpp` & `cost_model.cpp`)
```text
gin_term_seeks   = number of distinct TERM leaves in GinQueryNode (estimated as 2 for $1 params)
avg_posting_rows = effective_table_rows * min_term_selectivity   // Driven by JsonbColumnStats!
est_cand_rows    = effective_table_rows * gin_query_selectivity  // Bounded by partial indexed_frac
gin_cost = gin_term_seeks * kGinTermOpenCost (2.5)
         + (avg_posting_rows * gin_term_seeks * 0.25) * kGinPostingStepCost (0.2)
         + est_cand_rows * kIndexBaseLookupCost (4.0)
         + est_cand_rows * kJsonbRecheckCost (0.5)
```
Because `est_cand_rows` comes from `JsonbColumnStats` (below), selective queries (`est_cand_rows << table_rows`) cleanly beat `SeqScan` (`table_rows * seq_cost`), whereas low-selectivity queries (`doc ? 'id'` matching 95% of rows) cleanly pick `SeqScan` (or `PAX`).

### 4.6 JSONB Structural CBO Statistics (`ANALYZE` & Selectivity)

#### Compact Catalog Stats Format (`src/catalog/catalog_types.hpp`, `src/catalog/proto/catalog.proto`)
Extend `ColumnStats` (and `ColumnStatsPb` at next free tag **9**) with an optional `JsonbColumnStats`:

```cpp
struct JsonbKeyFreq {
  std::string key;       // Top-level object key or array string element (<= 256B)
  double freq = 0.0;     // Fraction of non-NULL docs matching `doc ? key`, in (0, 1]
};

struct JsonbPathValFreq {
  uint64_t path_hash = 0; // Exact jsonb_path_ops 64-bit leaf hash!
  double freq = 0.0;      // Fraction of non-NULL docs containing this (path, scalar), in (0, 1]
};

struct JsonbColumnStats {
  uint64_t sampled_docs = 0;
  double avg_keys_per_doc = 0.0;
  double default_unseen_key_freq = 0.01;
  double default_unseen_path_val_freq = 0.005;
  std::vector<JsonbKeyFreq> top_keys;          // Up to K = 128, sorted by key for binary search
  std::vector<JsonbPathValFreq> top_path_vals; // Up to K = 128, sorted by path_hash for binary search
};
```
```protobuf
message JsonbKeyFreqPb {
  string key = 1;
  double freq = 2;
}
message JsonbPathValFreqPb {
  uint64 path_hash = 1;
  double freq = 2;
}
message JsonbColumnStatsPb {
  uint64 sampled_docs = 1;
  double avg_keys_per_doc = 2;
  double default_unseen_key_freq = 3;
  double default_unseen_path_val_freq = 4;
  repeated JsonbKeyFreqPb top_keys = 5;
  repeated JsonbPathValFreqPb top_path_vals = 6;
}
// In ColumnStatsPb:
JsonbColumnStatsPb jsonb_stats = 9;
```
**Storage footprint**: <= ~6 KB per `JSONB` column in `cf_sys` (`stats:<tid>`), zero per-path string bloat at deep nesting!

#### Collection inside `stats_analyzer.cpp` (Two-Phase Short-Snapshot Preserved, Multi-KiB Safe)
- **Important codebase constraint**: `IsEligibleForValueSummary` (`stats_analyzer.cpp:116`) drops any scalar value `> kMaxStatStringBytes` (`1,024` bytes) from the general MCV/histogram reservoir. Because real JSONB documents are frequently multi-KiB, `JsonbColumnStats` MUST NOT rely on the `<= 1 KiB` scalar reservoir.
- **Dedicated bounded JSONB reservoir in `TableAnalyzeSample` (design call)**:
  - During **Phase 1 (`ScanAndSampleTable`)**, for each `JSONB` column, maintain a dedicated Vitter reservoir of up to `kJsonbAnalyzeSampleDocs = 4,096` non-NULL JSONB binary slices, accepting documents up to `kMaxJsonbStatDocBytes = 64 KiB` and enforcing a total per-column soft memory budget of `16 MiB` (tracked against `OperatorMemoryPool` / reservoir cap; documents `> 64 KiB` are skipped cleanly without stalling Phase 1).
  - During **Phase 2 (`BuildTableStatsFromSample`, off-snapshot!)**, walk the sampled JSONB binary slices via `src/common/types/jsonb_gin.hpp` (zero parser/binder dependency!):
    - Count distinct top-level object keys / array string elements (`<= 256B`) into a bounded frequency map -> retain top 128 as `top_keys` (sorted by `key`).
    - Extract `jsonb_path_ops` 64-bit leaf hashes -> count distinct docs containing each hash into a bounded frequency map -> retain top 128 as `top_path_vals` (sorted by `path_hash`).
    - Accumulate total `jsonb_ops` key count -> `avg_keys_per_doc`.
  - Compute `default_unseen_key_freq = clamp(0.5 / sampled_docs, 1e-4, min_top_key_freq * 0.5)` (and analogously for `default_unseen_path_val_freq`).
- Because `JsonbColumnStats` selectivity rules (`@>`, `?`, `?|`, `?&`, and unindexed `doc->>'k' = 'v'`) depend solely on `BinaryOp` + `ColumnRef` + `ColumnStats::jsonb_stats`, they execute identically in BOTH `BoundExpr` and `PhysicalExpr` (`AnnotateNodeCost`) paths!

#### Selectivity Estimation Rules (`src/optimizer/cbo/selectivity_extended.cpp`)
Hook JSONB predicates cleanly into `EstimateSelectivityT` (replacing the `0.5` fallthrough):
1. **`doc ? 'k'`** (`BinaryOp::JSON_EXISTS`):
   - Binary-search `jsonb_stats.top_keys` for `'k'`; fallback to `default_unseen_key_freq` (or `0.10` if unanalyzed). Scale by `(1 - null_frac)`.
2. **`doc ?| ARRAY[k1, ..., km]`** (`BinaryOp::JSON_EXISTS_ANY`):
   - `0.0` if empty; else `1.0 - Π(1.0 - freq(ki))`, scaled by `(1 - null_frac)`.
3. **`doc ?& ARRAY[k1, ..., km]`** (`BinaryOp::JSON_EXISTS_ALL`):
   - `1.0` if empty (non-NULL doc); `0.0` if any element NULL; else sort `freq(ki)` ascending and apply dampened product `f_0 * f_1^0.5 * f_2^0.25 * ...` (matching RockSQL's existing correlated-conjunct exponential backoff in `selectivity_extended.cpp`).
4. **`doc @> rhs_jsonb`** (`BinaryOp::JSON_CONTAINS`, `JSONB` operands):
   - Extract `jsonb_path_ops` leaf hashes from `rhs_jsonb` (or `top_keys` for key-only empty-container checks like `'{"a": {}}'`).
   - Look up each hash in `jsonb_stats.top_path_vals` (fallback `default_unseen_path_val_freq`, or `0.02` if unanalyzed).
   - Combine leaf frequencies via sorted dampened product `f_0 * f_1^0.5 * f_2^0.25 * ...`, scaled by `(1 - null_frac)`.
   - If `rhs_jsonb` is `'{}'` or `'[]'` -> `(1 - null_frac)`.
5. **Unindexed `doc->>'k' = 'v'` / `doc['k'] = '"v"'` fallback**:
   - First check Part 2A's Expression Index `IndexStats` (exact MCV/histogram).
   - If no expression index exists on `doc->>'k'`, synthesize the `jsonb_path_ops` hash for path `["k"]` + string leaf `"v"` and look up `jsonb_stats.top_path_vals`! Even queries without an expression index immediately gain accurate cardinality estimates for join ordering and filter pushdown!
6. **Runtime parameter `$1` RHS**:
   - Use conservative selective heuristic (`0.05` for `@>`, `0.10` for `?`/`?&`, `0.20` for `?|`), scaled by `(1 - null_frac)` so prepared queries can still choose GIN over `SeqScan` on large tables without blindly over-selecting GIN on tiny tables.

---

## 5. Module Placement & Compile-Firewall Map

| Component | Target Module / Files | Firewall Rules Verified |
| :--- | :--- | :--- |
| `GeneratedKind`, `IndexAccessMethod::GIN`, `GinOpClassKind` | `src/common/base/index_enums.hpp` | Rule 2c (`common/base` zero outgoing deps) |
| Pure JSONB GIN key & query extraction (`jsonb_ops`, `jsonb_path_ops`, `GinQueryNode`) | `src/common/types/jsonb_gin.{hpp,cpp}` | Rule 2c (`common/types` depends only on `common/base` + `common/types`), Rule 2ab (`simdjson` untouched) |
| `ColumnDef`, `IndexColumnDef`, `IndexCatalogEntry`, `IndexStats`, `JsonbColumnStats` | `src/catalog/catalog_types.hpp`, `src/catalog/proto/catalog.proto`, `src/catalog/catalog_codec.cpp` | Rule 2f (`catalog/` zero upward deps), Rule 2g (proto confined to `catalog_codec.cpp`), Rule 3f (`GinIndexSpec` NOT in `catalog_types.hpp`) |
| `GinIndexSpec`, `kIndexAmOidGin = 2742`, `kIndexAmDescriptors[5]` | `src/catalog/index_am.{hpp,cpp}` | Rule 3f |
| `EncodeGinIndexKey`, `EncodeGinTermPrefix`, `BuildTableLogicalKeyFromGinEntry` | `src/storage/key_codec.hpp` | Rule 2e (`storage/` zero upward deps) |
| AST & parsing (`GENERATED STORED`, `DROP EXPRESSION`, expr/partial `CREATE INDEX`, `USING gin`) | `src/parser/ast.hpp`, `src/parser/parse_ddl.cpp` | Rule 2u (`<pg_query.h>` confined to `parser/`) |
| Immutability validator, canonical expr matcher, partial implication prover, `GENERATED` & expr/partial/GIN binding, `ON CONFLICT` arbiter | `src/binder/expr_immutability.{hpp,cpp}`, `src/binder/expr_canonicalizer.{hpp,cpp}`, `src/binder/predicate_implication.{hpp,cpp}`, `bind_ddl.cpp`, `bind_ddl_index.cpp`, `bind_dml.cpp` | Rule 2u |
| GIN candidate builder, expression/partial B-Tree matching, localized expression `ORDER BY` elision, expression/JSONB selectivity | `src/optimizer/physical/physical_gin_candidates.{hpp,cpp}`, `index_selection.cpp`, `physical_scan_candidates.cpp`, `src/optimizer/cbo/selectivity_extended.cpp`, `cost_model.cpp` | Rule 2u (`optimizer/` zero `execution/` includes) |
| `PhysicalGinIndexScanNode`, binder-free `CompiledInlineIndex`/`CompiledGeneratedCol`/`CompiledAnalyzeIndexSpec`, `PhysicalGinIndexScan`, `UpdatePlanBuffer` deltas, `TxnIterator::Seek` | `src/plan/inline_index_spec.hpp`, `src/plan/physical_plan.hpp`, `src/txn/txn_iterator.*`, `src/execution/inline_index_eval.{hpp,cpp}`, `src/execution/operators/gin_index_scan.cpp`, `insert.cpp`, `update.cpp`, `update_plan_buffer.cpp`, `delete.cpp`, `fk_enforcer.cpp`, `pipeline_builder_scans.cpp` | Rule 2v (`plan/` pure binder-free IR; `execution/` zero `parser/binder/optimizer` includes) |
| `ANALYZE` expression/partial & JSONB structural stats | `src/execution/stats/stats_analyzer.{hpp,cpp}`, `src/server/session_ddl.cpp` / `database.cpp` | Rule 2v/2w (`execution/stats/` receives pre-compiled `PhysicalExpr`s from `server/`) |
| Inline expr/partial/GIN `CREATE INDEX` backfill & `ALTER TABLE` rewrite/deps | `src/ddl/index_backfill.{hpp,cpp}`, `ddl_executor.cpp`, `alter_table_*.cpp` | Rule 2f/2i (`ddl/` owns expression backfill; `catalog/` stays pure) |
| `COPY FROM` generated cols & inline index wiring | `src/server/copy/copy_executor.cpp` | Rule 3i |
| `pg_get_indexdef`, `pg_index`, `pg_attribute`, `pg_attrdef`, `pg_am` | `src/catalog/pg_catalog/pg_formatters.cpp`, `pg_live_catalog_tables.cpp`, `static_tables.cpp` | Rule 2f |

---

## 6. Verification Strategy

Every test target adheres to RockSQL's test hygiene rules (`scripts/check_layer_deps.py` Rule 2w: zero `phase*` filenames, strict unit binary isolation):

1. **Part 2A Verification**:
   - Unit tests: `tests/unit/expr_immutability_test.cpp` (volatility & cast checks), `tests/unit/predicate_implication_test.cpp` (soundness matrix, no false positives), `tests/unit/catalog_codec_test.cpp` (backward-compatible proto round-trip for `ColumnDefPb`, `IndexColumnDefPb`, `IndexCatalogEntryPb`, `IndexStatsPb`).
   - Integration tests (`tests/integration/generated_and_expr_index_test.cpp`):
     - `GENERATED STORED`: `INSERT`, `UPDATE` (cascading base-col change -> generated col -> index/PK/CHECK/RETURNING), `ON CONFLICT DO UPDATE`, `COPY FROM`, `FK ON UPDATE CASCADE`, `ALTER TABLE ADD/DROP/RENAME/DROP EXPRESSION`, `PAX` columnar replica sync, `428C9`/`42P17`/`2BP01` error paths.
     - Expression & Partial B-Tree: `CREATE INDEX` backfill + `UNIQUE` duplicate rejection (incl. partial unique ignoring non-matching rows), `UPDATE` partial enter/leave/stay transitions, `DELETE` column pruning safety, `ON CONFLICT ... WHERE` arbiter matching, `doc['k']` ↔ `doc->'k'` canonical matching, `ORDER BY` sort elision, `EXPLAIN` plan verification, `ANALYZE` expression/partial stats verification, `pg_get_indexdef` / `pg_index` / `pg_attribute`.
2. **Part 2B Verification**:
   - Unit tests (`tests/unit/jsonb_gin_test.cpp` in `rocksql_storage_txn_tests`): `jsonb_ops` & `jsonb_path_ops` extraction, canonical number equivalence (`1 == 1.0 == 1e0`), array vs object string tagging, >1024B oversized string hashing, empty-container `FULL_SCAN_REQUIRED`, prefix-freedom property test.
   - Integration tests (`tests/integration/jsonb_gin_index_test.cpp`):
     - `USING gin (doc)`, `USING gin (doc jsonb_path_ops)`, expression GIN `USING gin ((doc->'tags'))`, partial GIN `USING gin (doc) WHERE active = true`.
     - All operators (`@>`, `?`, `?|`, `?&`) + nested `AND`/`OR` Zig-Zag `Seek()` intersection & union, verifying 100% result equivalence against forced `SeqScan` across randomized documents, updates (diffing), deletes, MVCC snapshots, RYOW uncommitted inserts/updates/deletes, `SERIALIZABLE` SSI, `ROLLBACK`/`SAVEPOINT`, `COPY`, `ALTER TABLE`, and prepared `$1` parameters (including runtime `'$1 = {}'` fallback!).
     - `ANALYZE` + `EXPLAIN`: verify selective JSONB queries choose `GIN_INDEX_SCAN` and non-selective queries (`doc ? 'common_key'` hitting 90% of rows) choose `SEQ_SCAN`.
3. **Live Wire E2E (`tests/e2e/test_document_indexing.py`)**:
   - Real `rocksql-server` + `psycopg3` covering `GENERATED STORED`, expression/partial B-Tree, `USING gin` (`jsonb_ops` & `jsonb_path_ops`), `$1` prepared parameters, `ANALYZE`, `EXPLAIN`, and `pg_catalog` introspection.
4. **Static & Sanitizer Gates**:
   - 0 `src/` compiler warnings, ASan + UBSan clean across all new unit/integration suites, `python3 scripts/check_layer_deps.py` 0 errors / 0 SCCs.

---

## 7. Left to the Builder

- Exact internal helper names and file decomposition within `src/ddl/index_backfill.cpp`, `src/execution/inline_index_eval.cpp`, and `src/execution/operators/gin_index_scan.cpp` (keeping all TUs under the 2,500-line advisory).
- Exact tuning of `kGinTermOpenCost`, `kGinPostingStepCost`, `kJsonbRecheckCost`, and `ANALYZE` JSONB sample cap (`4,096` docs) subject to verifying selective vs non-selective plan choices in tests.
- Exact `PgQuery__Constraint` / `PgQuery__ColumnDef` struct field extraction for PG 18 `GENERATED ALWAYS AS (...) STORED` vs `VIRTUAL` after inspecting the vendored `pg_query.pb-c.h`.
- Whether `ExprCanonicalizer` caches per-query bound index expressions on a stack-local map inside `LowerGetLeaf` or on `PhysicalOptimizerContext`.
