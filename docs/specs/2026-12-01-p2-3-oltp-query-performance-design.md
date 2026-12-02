# Phase 2.3: OLTP Query Performance — Design Specification

- **Date**: 2026-12-01
- **Status**: Reviewed (Ready for User Approval)
- **Baseline**: `main` @ `d8b28cd` (Phase 2.2c complete)
- **Roadmap Reference**: [2026-11-29-sql-module-roadmap-and-refactoring.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-11-29-sql-module-roadmap-and-refactoring.md) — Phase 2 Item 3 (*OLTP 查询性能提升：Index Nested Loop Join、`IN`/`OR` 多范围索引扫描、前缀 `LIKE` 范围索引、PreparedStatement Plan Cache*)

---

## 1. Goals & Scope

Phase 2.3 eliminates the four primary OLTP query performance bottlenecks in RockSQL so point-lookup, multi-key batch, prefix-search, selective FK/PK join, and repeated prepared-statement workloads achieve true indexed, streaming, low-latency execution without unnecessary full-table scans or repeated query compilation.

### Four Delivery Pillars (Unified Delivery — All-A)

1. **Pillar 1 — Unified Multi-Range `IndexScanSpec::ranges` (`IN`, `OR`, `NOT BETWEEN`)**:
   - Upgrade `IndexScanSpec` from a single `(eq_prefix, range_low, range_high)` to `std::vector<IndexScanRange> ranges`.
   - Extract same-index disjunctions in Pass 5 (`index_selection.cpp`): `col IN (const...)`, `col IN ($1, $2, ...)`, `col NOT BETWEEN a AND b`, general same-index `OR` branches (including composite `(a = 1 AND b > 10) OR (a = 2 AND b < 5)` and bounded cross-products `a IN (1, 2) AND b IN (10, 20)`), and `OR`-combined prefix `LIKE` expressions.
   - Evaluate range bounds once at scan startup in `PhysicalIndexScan`, drop individual `NULL`-bound or empty ranges cleanly, sort/coalesce overlapping & adjacent byte intervals `[start_key, end_key)` (or deduplicate exact point keys on the `txn_->Get` fast path) so overlapping `OR` / duplicate `IN` values never emit duplicate rows or redundant base-table `Get` lookups. Full support for `ASC`/`DESC` key columns, composite unique `0x00`/`0x01` partitions, and covering secondary indexes.

2. **Pillar 2 — Prefix `LIKE` Range Index Scan**:
   - Extract index bounds from case-sensitive `col LIKE <const_pattern>` predicates (honoring RockSQL's `\` escape semantics in `text_utils::MatchLike`).
   - Exact equality consumption when no unescaped wildcards exist (`LIKE 'abc'`, `LIKE 'a\%b'`, `LIKE ''`).
   - Exact half-open bytewise range consumption `[prefix, KeyCodec::PrefixUpperBound(prefix))` (or `[prefix, +inf)` when `PrefixUpperBound(prefix)` is empty, i.e., all-`0xFF` bytes) when trailing wildcards are `%`-only (`LIKE 'abc%'`, `LIKE 'abc%%'`).
   - Sound superset range + residual `LIKE` filter retention when `_` or post-`%` characters follow the literal prefix (`LIKE 'abc_d'`, `LIKE 'abc%xyz'`).
   - Composes seamlessly with Pillar 1 (`col LIKE 'foo%' OR col LIKE 'bar%'`, composite `tenant_id = 1 AND name LIKE 'ab%'`) and Pillar 4 (Custom Plan substitutes `$1 = 'abc%'` before optimization so `col LIKE $1` gets prefix index scans).

3. **Pillar 3 — CBO-Costed `Index Nested Loop Join (INLJ)`**:
   - Introduce `LogicalIndexNestedLoopJoin` (selected in Pass 5 `index_selection.cpp`) and `PhysicalIndexNestedLoopJoinNode` + streaming `IndexNestedLoopProbeOp` (non-blocking pipeline operator — zero inner materialization, early termination under `LIMIT`).
   - Integrate INLJ-aware split costing into Pass 4 (`join_order.cpp`) so multi-way DP/greedy join ordering naturally chooses INLJ-friendly driving orders (selective anchor -> indexed FK/PK chain).
   - Support **`INNER`**, **`LEFT`**, **`RIGHT`** (flipped to `LEFT` with `output_outer_first = false`), **`SEMI`** (short-circuit on first match), and **`ANTI`** (short-circuit on first match, emit unmatched outer rows).
   - Support composite inner indexes (mixing outer-dependent columns and local inner constants/ranges), covering inner secondary indexes (including 0-column covering `SEMI`/`ANTI` probes with zero base-table `Get`s!), and inner residual / join residual filters.
   - Strictly enforce MVCC index visibility (`idx.created_commit_ts <= snapshot_read_ts`) and emit `IndexNestedLoopJoin` + inner `IndexScan` (with live `loops` telemetry) in `EXPLAIN [ANALYZE]`.

4. **Pillar 4 — Session `PreparedStatement` Plan Cache (Generic / Custom Plan) + `plan_cache_mode` GUC**:
   - Add PostgreSQL-compatible `plan_cache_mode` GUC (`auto` | `force_generic_plan` | `force_custom_plan`, default `auto`) with `SET [SESSION|LOCAL]`, `RESET [ALL]`, `SHOW`, and transactional/savepoint unwinding.
   - Cache parsed `std::shared_ptr<const ast::Statement>` on `PreparedStatement` & `Portal` to eliminate repeated `libpg-query` parsing.
   - Implement PostgreSQL-style Generic/Custom Plan selection:
     - `auto`: 0-parameter statements immediately cache & reuse Generic Plan; parameterized statements execute 5 Custom Plans (substituting bound `$n` values as `BoundConstantExpr` prior to optimization so constant folding, prefix `LIKE $1`, range interpolation, and `IN ($1, $2)` apply) while tracking `avg_custom_cost`; starting on execution 6, build & cache the Generic Plan and adopt it whenever `generic_cost <= avg_custom_cost`.
     - `force_generic_plan`: always build/reuse Generic Plan.
     - `force_custom_plan`: always build/execute Custom Plan (and allow `EXPLAIN` via Extended Query with `force_custom_plan` to display parameter-substituted plans while preserving `$1` placeholders in `auto` and `force_generic_plan`).
   - Bulletproof invalidation & MVCC/DDL safety: atomic `Catalog::ddl_epoch()`, per-table `Catalog::GetTableStatsVersion(table_id)` (bumped on `ANALYZE`/stats clear), effective `search_path`, `param_types`, `Catalog::HasTxnOverlay(txn_id)` bypass, `max_index_created_commit_ts <= txn->read_ts()` snapshot safety, non-poisoning cache writes for snapshot-restricted plans, and cached `post_bind_seq_mdl_targets` re-acquisition on cache hits.

### Explicit Non-Goals (Out of Scope for Phase 2.3)

- Cross-index `BitmapOr` / `BitmapAnd` / `BitmapHeapScan` (combining predicates across two *different* indexes).
- Case-insensitive `ILIKE` or POSIX regex (`~`, `~*`) index range extraction.
- `FULL OUTER JOIN` INLJ (requires emitting unmatched inner rows; stays `HashJoin` / `NestedLoopJoin`).
- SQL-level `PREPARE` / `EXECUTE` / `DEALLOCATE` DDL syntax (Phase 2.3 covers PG v3 Extended Query `Parse`/`Bind`/`Describe`/`Execute`, which `libpq`/`psycopg` use directly).
- Cross-session / global shared plan cache (plan cache is per-`Session`, avoiding cross-connection contention and lifetime hazards).
- Most-Common-Values (MCV) / histogram statistics (uses existing `TableStats` / `ColumnStats` `row_count`, `ndv`, `null_frac`, `min_val`, `max_val`).

---

## 2. Approaches Considered & Key Architectural Decisions

| Topic | Selected Approach (All-A) | Alternative Rejected | Rationale |
|---|---|---|---|
| **Multi-Range IR** | Migrate `IndexScanSpec` directly to `std::vector<IndexScanRange> ranges` (single source of truth) | Keep legacy single-range fields alongside `ranges` | Avoids dual-path drift bugs across optimizer, cost model, physical planner, `EXPLAIN`, and `PhysicalIndexScan`. Only ~6 source files touch `IndexScanSpec`. |
| **Multi-Range Dedup** | Sort & coalesce bytewise `[start_key, end_key)` intervals (and sort+unique point keys for all-point fast path) | Runtime hash-set of emitted PKs | Zero memory blowup, zero duplicate base-table `Get` lookups, naturally preserves `ASC`/`DESC` and unique-index `0x00`/`0x01` partitions because `KeyCodec` is canonical MemComparable. |
| **INLJ Placement** | `LogicalIndexNestedLoopJoin` selected in Pass 5 (`index_selection.cpp`) + INLJ-aware split costing in Pass 4 (`join_order.cpp`), pruned in Pass 6 (`column_pruning.cpp`) | Late-only selection in `CreatePhysicalPlan` | Selecting in Pass 5 sees full unconsumed inner `LogicalFilter` predicates before Pass 5 collapses them into a suboptimal inner index scan, lets Pass 6 prune inner columns and compute exact `is_covering` (including 0-col `SEMI`/`ANTI`), and keeps Pass 4 DP order aligned with INLJ costs. |
| **INLJ Execution** | Non-blocking streaming `IndexNestedLoopProbeOp` (`PhysicalOperator`) | Materializing inner or breaking pipeline | Zero memory overhead, streams directly into `LIMIT`, naturally supports `INNER`/`LEFT`/`SEMI`/`ANTI` and live `loops` telemetry on `children[1]`. |
| **Plan Cache Invalidation** | Atomic `Catalog::ddl_epoch()` + per-table `stats_version` + `search_path` + `HasTxnOverlay` bypass + `max_index_created_commit_ts <= read_ts` | Per-table `schema_version` only | `ddl_epoch()` closes subtle `search_path` shadowing holes (e.g., `CREATE TABLE s1.t` shadowing `public.t` without touching `public.t`'s `schema_version`) and newly-created indexes in O(1) with a single atomic load. |

---

## 3. Detailed Design

### 3.1 Pillar 1: Unified Multi-Range `IndexScanSpec::ranges`

#### 3.1.1 IR Changes (`src/planner/logical_plan.hpp`)

```cpp
// One contiguous key-space interval on an index (leading equality prefix plus
// optional SQL-space range bounds on the immediately following key column).
struct IndexScanRange {
  std::vector<std::unique_ptr<BoundExpr>> eq_prefix_exprs;
  std::optional<IndexKeyBound> range_low;
  std::optional<IndexKeyBound> range_high;
  bool is_point_lookup = false;

  IndexScanRange() = default;
  IndexScanRange(const IndexScanRange&) = delete;
  IndexScanRange& operator=(const IndexScanRange&) = delete;
  IndexScanRange(IndexScanRange&&) noexcept = default;
  IndexScanRange& operator=(IndexScanRange&&) noexcept = default;

  [[nodiscard]] IndexScanRange Clone() const;
};

struct IndexScanSpec {
  std::optional<IndexCatalogEntry> index;
  std::vector<IndexScanRange> ranges;
  bool is_covering = false;

  IndexScanSpec() = default;
  IndexScanSpec(const IndexScanSpec&) = delete;
  IndexScanSpec& operator=(const IndexScanSpec&) = delete;
  IndexScanSpec(IndexScanSpec&&) noexcept = default;
  IndexScanSpec& operator=(IndexScanSpec&&) noexcept = default;

  [[nodiscard]] bool AllPointLookups() const noexcept {
    if (ranges.empty()) {
      return false;
    }
    return std::all_of(ranges.begin(), ranges.end(),
                       [](const IndexScanRange& r) { return r.is_point_lookup; });
  }

  [[nodiscard]] IndexScanSpec Clone() const;
};
```

All expression-walking utilities (`ForEachPhysicalNodeExpr` in `src/planner/physical_plan.hpp`, `ResolvePhysicalExpr` in `src/planner/physical_planner.cpp`, `RegisterPlanTelemetry` in `src/execution/pipeline.cpp`, `SubstituteParamsInLogicalPlan`) iterate over every `IndexScanRange` in `spec.ranges` and visit every expression in `eq_prefix_exprs`, `range_low->expr`, and `range_high->expr`.

#### 3.1.2 Optimizer Multi-Range Extraction (`src/optimizer/index_selection.cpp`)

Because `src/parser/parse_expr.cpp` already desugars:
- `col IN (e1, e2, ..., ek)` -> `BoundBoolExpr(OR, [col = e1, ..., col = ek])`
- `col NOT BETWEEN a AND b` -> `BoundBoolExpr(OR, [col < a, col > b])`

general same-index `OR` extraction unifies `IN`, `OR`, `NOT BETWEEN`, and `OR`-combined `LIKE` in one algorithm:

1. **Conjunct Partitioning**:
   Flatten top-level `AND` conjuncts into:
   - `base_conjuncts`: non-`OR` conjuncts (equality, `<`/`<=`/`>`/`>=`, prefix `LIKE`).
   - `or_conjuncts`: `BoundBoolExpr(BoolOp::OR, args)`.

2. **Per-Candidate-Index Evaluation**:
   For each eligible candidate index `I` (Primary Key or secondary/unique index with `created_commit_ts <= snapshot_read_ts`):
   - **Baseline Single Range**: extract one `IndexScanRange` from `base_conjuncts`.
   - **Disjunctive Multi-Range Expansion**:
     - Flatten nested `BoolOp::OR` inside each `or_conjunct` `D_i` into flat branch list `[b_1, ..., b_m]`.
     - Ignore any `D_i` with `m == 0` or `m > kMaxIndexOrBranches` (`1024`).
     - Test single-`OR` expansion for each `D_i` (combining `base_conjuncts` with each branch `b_j`), AND bounded 2-`OR` cross-product expansion for pairs `(D_i, D_k)` with `|D_i| * |D_k| <= kMaxIndexCrossProductBranches` (`64`) to handle `a IN (1, 2) AND b IN (10, 20)` on composite `(a, b)`.
     - **Per-Branch Extraction**:
       - Flatten branch `b_j` by `AND` into `branch_conjuncts`.
       - Merge `combined = base_conjuncts ∪ branch_conjuncts`.
       - **Static unsatisfiability pruning (fault-safe)**: if any predicate in `branch_conjuncts` is a compile-time `FALSE` constant OR a comparison/equality against a compile-time `NULL` constant (e.g., `id IN (1, NULL, 2)` -> `id = NULL` branch), AND neither the branch nor any unconsumed `base_conjuncts` satisfies `optimizer_detail::MayRaiseRuntimeError`, that branch can never match any row and cannot raise a mandatory runtime error (`22012`/`22P02`): mark it statically empty (`skipped`), without aborting the remaining branches. If *any* conjunct in a statically empty branch satisfies `MayRaiseRuntimeError` (e.g. `(id = NULL AND 1/0 = 1)`), do **not** drop that branch or consume `D` (keep `D` in the residual `LogicalFilter`, and never fold `LogicalFilter(LogicalGet)` to empty `LogicalValues` when any dropped conjunct satisfies `MayRaiseRuntimeError`).
       - Extract the best `IndexScanRange` for index `I` from `combined`.
       - **Soundness Rule A (Leading Key Coverage)**: Every non-empty branch `b_j` MUST match at least leading key column `K_0` of index `I` (`!range.eq_prefix_exprs.empty() || range.range_low.has_value() || range.range_high.has_value()`). If *any* branch fails to constrain `K_0` (e.g., `a = 1 OR unindexed_col = 2`), then `D` cannot be answered soundly by index `I` — reject `D` for candidate `I`.
       - **Soundness Rule B (Exact vs Superset Residual Handling)**:
         - Track whether every `branch_conjunct` in every branch `b_j` was **100% exactly consumed** by that branch's `IndexScanRange` (i.e., no unconsumed non-indexed column predicates, no inexact `LIKE 'abc_d'`, no extra trailing range columns beyond `m`).
         - If ALL branches are 100% consumed -> mark `D` **consumed** (drop `D` from the residual `LogicalFilter`!).
         - If ANY branch has an unconsumed predicate (e.g., `(a = 1 AND x = 9) OR (a = 2 AND y = 8)` or `(name LIKE 'ab_c') OR (name LIKE 'de%')`) -> keep `D` in the residual `LogicalFilter` while still using the multi-range `IndexScan` as a sound superset!
       - **Base Conjunct Consumption**: A `base_conjunct` is marked consumed iff it was consumed in *every* surviving branch (equivalently, consumed by the common prefix/range structure of all branches).
   - **Compile-Time Constant Deduplication**:
     - If two extracted `IndexScanRange`s have identical constant `eq_prefix_exprs` and identical constant `range_low`/`range_high` (e.g. `id IN (1, 1, 2)`), deduplicate them at compile time so `EXPLAIN` and selectivity estimates reflect the distinct constant count. (Dynamic `$1, $2` duplicates are deduplicated at runtime in `PhysicalIndexScan`.)

3. **Multi-Range Selectivity & Costing (`src/optimizer/cost_model.cpp`)**:
   - In `EstimateIndexSpecSelectivity(table, spec, catalog)`:
     - Compute per-range selectivity `sel_r` for each `r` in `spec.ranges` (using existing NDV / `null_frac` / `[min_val, max_val]` linear interpolation; for exact point lookup on PK/unique index, `sel_r = min(sel_r, 1.0 / max(1.0, base_rows))`).
     - Combine disjoint/overlapping branches via inclusion-exclusion independence:
       `total_sel = clamp(1.0 - prod_r (1.0 - sel_r), 0.0, 1.0)`.
     - For `AllPointLookups()`, cap `est_rows <= static_cast<double>(spec.ranges.size())`.
   - Update `CostModel::EstimateIndexScanCost(double est_rows, bool no_extra_lookup, size_t range_count = 1)`:
     - `cost = clamped_rows * (no_extra_lookup ? 1.2 : 4.0) + 2.0 * static_cast<double>(std::max<size_t>(1, range_count))`
     - Both `CostModel::EstimateLogicalPlan(INDEX_SCAN)` and `CostModel::EstimatePhysicalNode(INDEX_SCAN)` pass `scan.spec.ranges.size()` and cap `AllPointLookups()` at `static_cast<double>(scan.spec.ranges.size())` so logical CBO selection and physical `EXPLAIN` costs stay 100% consistent.
     - Accounting for per-range seek overhead (`2.0 * range_count`) ensures CBO automatically falls back to `SeqScan` when a huge `IN (...)` list or overly broad `OR` spans too many ranges/rows relative to table size!

#### 3.1.3 Runtime Execution (`src/execution/operators/index_scan.cpp`)

`PhysicalIndexScan::EnsureBoundsEvaluated()` evaluates every `IndexScanRange` in `spec_.ranges` independently:

1. **Per-Range Evaluation & NULL Dropping**:
   - For each `IndexScanRange& rng`:
     - Evaluate all `eq_prefix_exprs`, `range_low`, `range_high` against a 1-row empty `DataChunk` with `exec_ctx_`.
     - If ANY bound in `rng` evaluates to `NULL` -> **drop only `rng`**, continue evaluating remaining ranges! (Critical for `id IN ($1, $2)` when `$1 = NULL, $2 = 5`: row 5 is still returned!)
     - Otherwise append to `resolved_ranges_`.
   - If `resolved_ranges_.empty()`, mark scan finished (`SourceResult::FINISHED`, 0 rows).

2. **Fast Path vs Interval-Coalesced Range Path**:
   - **Case A — All surviving `resolved_ranges_` are point lookups (`AllPointLookups()`)**:
     - Encode each point key:
       - PK: `KeyCodec::EncodeTableLogicalKey(table_->table_id, eq_vals)`
       - Unique secondary index: `KeyCodec::EncodeIndexSearchPrefix(table_->table_id, idx.index_id, true, eq_vals, idx_is_desc_)`
     - `std::sort(point_keys_.begin(), point_keys_.end())` + `point_keys_.erase(std::unique(...), end)`.
     - `GetDataPointLookup(chunk)` loops over `point_keys_[point_cursor_++]` up to `kStandardVectorSize`, issuing `txn_->Get(key)` (with covering decode fast path for unique secondary indexes). Zero `TxnIterator` overhead, zero duplicate rows, zero redundant base-table `Get`s!
   - **Case B — At least one surviving range is non-point (or non-unique secondary index)**:
     - For every `ResolvedRange` in `resolved_ranges_`:
       - Build half-open byte interval(s) `[start_key, end_key)` via `BuildRangeForBasePrefix` (emitting both `0x00` and `0x01` partitions for unique composite indexes when `matched_prefix < key_col_count`, just like today).
       - Note for a point `ResolvedRange` mixed with open ranges (e.g., `id = 5 OR (id >= 1 AND id <= 10)` on PK or unique index): `BuildRangeForBasePrefix` with `range_low = nullopt, range_high = nullopt` yields `[exact_key, PrefixUpperBound(exact_key))`, which contains ONLY `exact_key` (because `KeyCodec` encodings are self-delimiting) and merges cleanly with `[Encode(1), PrefixUpperBound(Encode(10)))`!
       - Drop any empty/inverted interval where `!end_key.empty() && start_key >= end_key`.
     - **Sort & Coalesce `scan_ranges_`**:
       - Sort by `start_key` ascending (tie-break by `end_key` ascending, treating empty `end_key` as `+infinity`).
       - Linear coalesce pass: if `cur.end_key.empty()` or `next.start_key <= cur.end_key`, extend `cur.end_key` to `max(cur.end_key, next.end_key)` (where empty `""` is `+infinity`).
     - Iterate coalesced `scan_ranges_` sequentially via `AdvanceToNextValidRange()` and `TxnIterator`.
     - **Exactness Guarantee**: Because every `KeyCodec::EncodeValueAsc` / `EncodeValueDesc` mapping is canonical, injective, and order-preserving (including `-0.0 -> +0.0`, canonical `NaN`, and `0x00`/`0x01` vs `0xFE`/`0xFF` NULL isolation), `[start_key, end_key)` from `BuildRangeForBasePrefix` is byte-exact for every SQL type (`BOOLEAN`, `INT4`, `INT8`, `FLOAT8`, `NUMERIC`, `DATE`, `TIMESTAMP`, `TEXT`), both `ASC` and `DESC`. Thus post-merge scanning visits every matching entry **exactly once** with zero per-range `MatchesRangeBounds` coupling needed!

#### 3.1.4 `EXPLAIN` Formatting (`src/planner/explain.cpp`)

- Single range (`spec.ranges.size() == 1`): preserve exact existing formatting (`cond=[id = $1]`, `cond=[a >= 10, a < 20]`) so zero existing `EXPLAIN` tests break.
- Multi-range (`spec.ranges.size() > 1`): format up to 4 ranges concisely separated by ` OR ` (with `... (+N more)` suffix if > 4 ranges), e.g.:
  `IndexScan on t using t_pkey (cond=[id = 1 OR id = 3 OR id = 5])`
  `IndexScan on t using idx_ab (cond=[(a = 1, b > 10) OR (a = 2, b < 5)])`

---

### 3.2 Pillar 2: Prefix `LIKE` Range Index Scan

#### 3.2.1 Literal Prefix Parser (`src/common/text_utils.hpp`, `src/common/text_utils.cpp`)

Add a shared helper matching `text_utils::MatchLike`'s exact escape rules (`\` escapes the following character; a trailing lone `\` is a literal `\`):

```cpp
struct LikePrefixAnalysis {
  // Decoded literal prefix before the first unescaped '%' or '_'.
  std::string literal_prefix;
  // True iff the pattern contained no unescaped '%' or '_' wildcards at all
  // (exact equality: `col = literal_prefix`).
  bool is_exact_equality = false;
  // True iff every character after `literal_prefix` is an unescaped '%'
  // (so `[literal_prefix, PrefixUpperBound(literal_prefix))` is 100% exact).
  bool is_exact_prefix = false;
  // True iff `literal_prefix` is non-empty (usable as an index range bound)
  // or `is_exact_equality` is true (even for `LIKE ''`).
  bool is_indexable = false;
};

[[nodiscard]] LikePrefixAnalysis AnalyzeLikePrefix(std::string_view pattern);
```

Trace examples:
- `'abc'` -> `literal="abc"`, `is_exact_equality=true`, `is_indexable=true` -> `col = 'abc'` (consumed)
- `''` -> `literal=""`, `is_exact_equality=true`, `is_indexable=true` -> `col = ''` (consumed)
- `'a\%b\_c'` -> `literal="a%b_c"`, `is_exact_equality=true`, `is_indexable=true` -> `col = 'a%b_c'` (consumed)
- `'abc%'` / `'abc%%'` -> `literal="abc"`, `is_exact_prefix=true`, `is_indexable=true` -> `col >= 'abc' AND col < 'abd'` (consumed!)
- `'a\_b%'` -> `literal="a_b"`, `is_exact_prefix=true`, `is_indexable=true` -> `col >= 'a_b' AND col < 'a_c'` (consumed!)
- `'abc_def'` / `'abc%xyz'` -> `literal="abc"`, `is_exact_prefix=false`, `is_indexable=true` -> `col >= 'abc' AND col < 'abd'` (**superset** — original `LIKE` retained in residual filter!)
- `"\xC3%"` (truncated/incomplete trailing UTF-8 multi-byte sequence before `%`): `MatchLike` compares UTF-8 codepoint lengths (`Utf8CharLen` returns `1` for truncated lead `\xC3` vs `2` for valid `'é'` `"\xC3\xA9"`), so byte range `["\xC3", "\xC4")` is a strict superset of `MatchLike`. Therefore whenever `literal_prefix` ends with an incomplete UTF-8 multi-byte sequence (trailing 1–3 bytes of a valid 2/3/4-byte lead), `AnalyzeLikePrefix` MUST force `is_exact_prefix = false` so the residual `LIKE` filter is retained while still utilizing the index range as a sound superset!
- `'%abc'` / `'_abc'` / `'%'` -> `literal=""`, `is_indexable=false` (not indexable)
- `"\xFF\xFF%"` -> `literal="\xFF\xFF"`, `PrefixUpperBound` returns `""` -> `col >= "\xFF\xFF"` (`range_high = std::nullopt`), `is_exact_prefix=true` (consumed; `BuildRangeForBasePrefix` excludes NULLs in both `ASC` and `DESC`!)

#### 3.2.2 Optimizer & Selectivity Integration

- **`index_selection.cpp`**:
  - Recognize `BoundBinaryExpr(BinaryOp::LIKE, BoundColumnRefExpr(col), BoundConstantExpr(TEXT))` (only when `col.type == TEXT` and constant is non-NULL; never `ILIKE`).
  - Call `AnalyzeLikePrefix(pattern)`:
    - If `is_exact_equality`: emit synthetic `EQ` constraint `col = literal_prefix` (consumed).
    - Else if `is_indexable`: emit synthetic range bounds `range_low = {literal_prefix, inclusive=true}` and (if `upper = KeyCodec::PrefixUpperBound(literal_prefix)` is non-empty) `range_high = {upper, inclusive=false}`. Mark original `LIKE` conjunct consumed iff `is_exact_prefix == true` AND this column is actually matched by the chosen index range; otherwise retain in residual filter.
  - Because this plugs into the same predicate extractor used by Pillar 1, `name LIKE 'foo%' OR name LIKE 'bar%'` and `tenant_id = 1 AND name LIKE 'abc%'` work automatically!
  - Works seamlessly on `DESC` text indexes because `IndexKeyBound` lives in SQL value space and `BuildRangeForBasePrefix` handles `ASC`/`DESC` inversion and NULL exclusion automatically.

- **`cost_model.cpp`**:
  - Upgrade `LIKE` selectivity estimation for constant patterns using `AnalyzeLikePrefix`:
    - `is_exact_equality`: same as `EstimateEqualitySelectivity` (`(1 - null_frac) / ndv`).
    - `is_indexable` (prefix length `L >= 1`): scale selectivity downward with prefix length rather than a flat `0.33` so CBO strongly prefers prefix `LIKE` index scans over `SeqScan`:
      `prefix_sel = non_null * std::max(1.0 / ndv, 0.25 * std::pow(0.5, std::min<size_t>(L, 6)))`
      (e.g., `L=1 -> 0.125`, `L=2 -> 0.0625`, `L=3 -> 0.03125`, `L>=6 -> ~0.004`, clamped to `[1/ndv, non_null]`).
    - Also reflect this in `EstimateIndexSpecSelectivity` when `range_low`/`range_high` are `TEXT` constants (`[P, PrefixUpperBound(P))` computes shared prefix length `L` and applies the same `prefix_sel` formula!).

---

### 3.3 Pillar 3: CBO-Costed `Index Nested Loop Join (INLJ)`

#### 3.3.1 Logical & Physical Plan IR

**Logical IR (`src/planner/logical_plan.hpp`)**:
Add `LogicalPlanKind::INDEX_NESTED_LOOP_JOIN` and:

```cpp
// Cost-based Index Nested Loop Join: streams outer rows (`children[0]`),
// probing inner index (`children[1]`, always a `LogicalIndexScan` whose
// `spec.ranges` reference outer `ColumnBinding`s and/or scan-invariant exprs).
//
// Invariants:
//   - `join_type` is one of `INNER`, `LEFT`, `SEMI`, `ANTI` (`RIGHT` joins
//     eligible for INLJ are flipped to `LEFT` with `output_outer_first = false`).
//   - When `join_type` is `SEMI`/`ANTI`, `output_outer_first` is `true` and
//     `schema`/`bindings` equal `children[0]` ONLY.
//   - Otherwise, `schema`/`bindings` are `outer || inner` when
//     `output_outer_first == true`, or `inner || outer` when `false`
//     (preserving original logical `left || right` column order).
//   - `inner_residual_filter` (optional) references ONLY `children[1]->bindings`
//     and is evaluated on probed inner rows before join matching / NULL-padding.
//   - `residual_condition` (optional) references `outer ∪ inner` bindings and
//     is evaluated after `inner_residual_filter` before join matching.
struct LogicalIndexNestedLoopJoin : LogicalPlanNode {
  JoinType join_type;
  bool output_outer_first = true;
  std::unique_ptr<BoundExpr> inner_residual_filter;
  std::unique_ptr<BoundExpr> residual_condition;

  LogicalIndexNestedLoopJoin(
      JoinType jt, bool outer_first,
      std::unique_ptr<BoundExpr> inner_filter,
      std::unique_ptr<BoundExpr> residual_cond,
      std::unique_ptr<LogicalPlanNode> outer,
      std::unique_ptr<LogicalIndexScan> inner);
};
```

**Physical IR (`src/planner/physical_plan.hpp`)**:
Add `PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN` and:

```cpp
// Streaming Index Nested Loop Join physical operator:
//   - `children[0]`: outer driver plan (streamed without materialization).
//   - `children[1]`: inner `PhysicalIndexScanNode` whose `spec.ranges`
//     expressions are resolved against `children[0]->schema` (outer slots!).
//   - `inner_residual_filter`: resolved against `children[1]->schema` (inner slots).
//   - `residual_condition`: resolved against `children[0]->schema || children[1]->schema`
//     (`outer || inner`, uniformly across `INNER`/`LEFT`/`SEMI`/`ANTI` regardless
//     of `output_outer_first`).
struct PhysicalIndexNestedLoopJoinNode : PhysicalPlanNode {
  JoinType join_type;
  bool output_outer_first = true;
  std::unique_ptr<BoundExpr> inner_residual_filter;
  std::unique_ptr<BoundExpr> residual_condition;

  PhysicalIndexNestedLoopJoinNode(
      JoinType jt, bool outer_first,
      std::unique_ptr<BoundExpr> inner_filter,
      std::unique_ptr<BoundExpr> residual_cond,
      std::vector<ColumnSchema> out_schema,
      std::unique_ptr<PhysicalPlanNode> outer,
      std::unique_ptr<PhysicalIndexScanNode> inner);
};
```

#### 3.3.2 Shared INLJ Candidate Finder & Cost Model (`src/optimizer/cost_model.hpp`, `src/optimizer/index_selection.cpp`)

Provide a shared helper `TryBuildInljCandidate(...)` callable from BOTH Pass 4 (`join_order.cpp`, cost-only preview) and Pass 5 (`index_selection.cpp`, plan rewrite):

1. **Eligible Join Types & Orientations**:
   - `INNER`: evaluate both `(left=outer, right=inner, output_outer_first=true)` and `(right=outer, left=inner, output_outer_first=false)`.
   - `LEFT`, `SEMI`, `ANTI`: evaluate `(left=outer, right=inner, output_outer_first=true)` only.
   - `RIGHT`: evaluate `(right=outer, left=inner, flipped_jt=LEFT, output_outer_first=false)` only.
   - `FULL`, `CROSS`: ineligible.

2. **Eligible Inner Subtree**:
   - Inner subtree MUST be `LogicalGet(inner_tbl)` or `LogicalFilter(pred, LogicalGet(inner_tbl))` (unwrapping chained `LogicalFilter`s if any).
   - **Volatility / Fault Guard on Inner `LogicalFilter`**: Do **not** unwrap a `LogicalFilter(pred, LogicalGet)` into INLJ when `pred` contains any `FunctionVolatility::VOLATILE` scalar function or satisfies `optimizer_detail::MayRaiseRuntimeError` (because probing per outer row changes evaluation multiplicity from 1 inner scan to `0` on empty/NULL outer keys or `N` on repeated outer rows).
   - Combine `join_conjuncts` (AND-flattened `join.condition`) + `inner_local_conjuncts` (AND-flattened inner `LogicalFilter` predicates).
   - A conjunct `inner_col <op> expr` (`=`, `<`, `<=`, `>`, `>=`, or constant `LIKE`) is eligible as an INLJ index bound iff:
     - `inner_col` is a bare `BoundColumnRefExpr` belonging to `inner_get.table_index` (no narrowing/unsafe cast on `inner_col`).
     - `expr->return_type == inner_col.type`.
     - `expr` contains NO `inner_get.table_index` column references, NO `AGGREGATE`, NO `VOLATILE` scalar functions, and NO `SUBQUERY` nodes (only `outer->bindings` `BoundColumnRefExpr`s, constants, `$n` params, `OUTER_COLUMN_REF`s, and non-volatile scalar expressions).
   - **Mandatory Outer-Dependency Check**: At least ONE matched key column in the resulting `IndexScanSpec` MUST reference at least one `ColumnBinding` from `outer->bindings`. (Static-only inner predicates belong to a standalone `LogicalIndexScan` + `HashJoin` so inner is scanned once rather than `outer_rows` times.)
   - **MVCC Visibility Check**: Every candidate secondary/unique index MUST satisfy `idx.created_commit_ts <= snapshot_read_ts` (Primary Key is always eligible).
   - **Predicate Partitioning of Unconsumed Conjuncts (including 0-binding conjuncts)**:
     - Track origin (`from_inner_local` vs `from_join_cond`) for every conjunct:
       - Unconsumed conjuncts with non-empty bindings referencing ONLY `inner_get.table_index`, OR zero-binding conjuncts with `from_inner_local == true` -> `inner_residual_filter`.
       - All other unconsumed conjuncts (referencing `outer->bindings`, referencing both `outer` and `inner`, OR zero-binding conjuncts with `from_join_cond == true` such as `$1 = 1` or uncorrelated subqueries) -> `residual_condition`.
     - Note: for `LEFT` (and flipped `RIGHT`), `SEMI`, and `ANTI`, EVERY conjunct from `join.condition` AND from inner `LogicalFilter` evaluates BEFORE match determination / NULL-padding, which is 100% semantically equivalent to evaluating `inner_residual_filter` on inner rows and `residual_condition` on `(outer, inner)` pairs!
     - Verify `LEFT JOIN` with an inner `LogicalFilter`: in `SELECT * FROM u LEFT JOIN (SELECT * FROM o WHERE o.status = 'open') o ON o.user_id = u.id`, `o.status = 'open'` was inside the inner side of the `LEFT JOIN` (NOT in outer `WHERE`). Evaluating `inner_residual_filter` (`o.status = 'open'`) on probed inner rows BEFORE deciding whether `u` matched preserves exact `LEFT JOIN` NULL-padding! (And if `o.status = 'open'` was in the outer `WHERE`, Pass 3 `predicate_pushdown` already either kept it above the `LEFT JOIN` or simplified `LEFT` -> `INNER`!)

3. **INLJ Cost Model (`CostModel::EstimateInljCost`) & Full CostModel Integration**:
   ```cpp
   // Per-probe RocksDB seek + index traversal cost.
   // `kInljProbeSetupCost = 10.0` reflects random RocksDB Get/Seek overhead vs
   // sequential scanning, giving a ~15-20% outer/inner crossover point where
   // selective OLTP joins choose INLJ and broad analytical joins choose HashJoin.
   constexpr double kInljProbeSetupCost = 10.0;

   double per_probe_rows = base_inner_rows * per_probe_sel;
   if (spec.AllPointLookups()) {
     per_probe_rows = std::min(per_probe_rows,
                               static_cast<double>(spec.ranges.size()));
   }
   const double per_probe_cost =
       per_probe_rows * (no_extra_lookup ? 1.2 : 4.0) +
       kInljProbeSetupCost * static_cast<double>(std::max<size_t>(1, spec.ranges.size()));
   const double inlj_cost =
       outer_est.cost + outer_est.rows * per_probe_cost + out_rows * 0.2;
   ```
   - Implement explicit `INDEX_NESTED_LOOP_JOIN` cases in all four `CostModel` methods (`EstimateLogicalPlan`, `EstimatePhysicalNode`, `ResolveLogicalColumnStatMap`, `ResolvePhysicalColumnSources`), respecting `output_outer_first` (returning `inner || outer` when `!output_outer_first` and `outer` only for `SEMI`/`ANTI`) so operators stacked above INLJ receive exact column stats and costs.
   - Pass 5 compares `best_inlj_cost < best_hash_or_nlj_cost` (where `best_hash_or_nlj_cost` is computed AFTER independently running Pass 5 index selection on a cloned/candidate inner side, or using the independently optimized inner estimate so we never unfairly compare INLJ against an un-indexed `SeqScan` when inner actually has a better standalone index!).
   - Pass 4 (`join_order.cpp`): in `EvaluateJoinSplit(left, right, ..., bool* out_flip_children)`, when `right` is a single leaf (`right.is_leaf`) whose node is a `LogicalGet` or `LogicalFilter(LogicalGet)` (and symmetrically if `left` is a single base-table leaf), compute `inlj_est` alongside `hash_or_nlj_est` and take `std::min` cost, setting `*out_flip_children = true` when INLJ chooses `right` as driver and `left` as indexed inner. Both Subset DP and Greedy (`n > 8`) track `best_flip` alongside `(best_left, best_right)` and orient `combined.{left_idx, right_idx}` using `best_flip` (removing Greedy's post-selection unconditional `est.rows` swap so INLJ orientation is never clobbered). This ensures multi-way join DP (`u ⋈ o ⋈ oi`) chooses the optimal indexed-lookup chain automatically!

4. **Pass 6 Column Pruning & Covering Finalization (`src/optimizer/column_pruning.cpp`)**:
   - On `LogicalIndexNestedLoopJoin`:
     - `outer_needed` = `(needed_bindings ∩ outer_avail)` ∪ `(residual_condition refs ∩ outer_avail)` ∪ `(all spec.ranges expr refs ∩ outer_avail)`.
     - `inner_needed` = `(is_semi_anti ? {} : (needed_bindings ∩ inner_avail))` ∪ `(inner_residual_filter refs ∩ inner_avail)` ∪ `(residual_condition refs ∩ inner_avail)`.
     - Prune `children[0]` with `(outer_needed, preserve_all)` and `children[1]` with `(inner_needed, is_semi_anti ? false : preserve_all)`.
     - Refresh `schema` and `bindings` respecting `output_outer_first` and `SEMI`/`ANTI`.
     - `FinalizeCoveringFlags` recurses into `children[1]` (`LogicalIndexScan`) and updates `spec.is_covering` using the final pruned `projected_col_indices` (note: for `SEMI`/`ANTI` with 0 needed inner columns, `projected_col_indices` is empty and `is_covering` becomes `true`, avoiding ALL base-table `Get`s!).

#### 3.3.3 Streaming Execution (`src/execution/operators/index_nested_loop_join.cpp`)

`IndexNestedLoopProbeOp` is a non-blocking `PhysicalOperator` attached directly to `children[0]`'s pipeline in `PipelineBuilder::BuildPipelineChain`:

- **Zero Materialization**: Never materializes outer or inner relations. Streams `DataChunk`s from outer directly to downstream operators (`Projection`, `Limit`, `LockRows`, `HashAgg`, another chained `IndexNestedLoopProbeOp`!).
- **Execution Loop (`Execute(input, output)`)**:
  - Maintains cursor `(cur_outer_row_, active_probe_state_, outer_matched_)` across `HAVE_MORE_OUTPUT` yields when 1 input chunk produces > `kStandardVectorSize` rows.
  - On receiving a new `input` chunk:
    - Vectorized pre-evaluation: evaluate every bound expression in `inner_spec_.ranges` ONCE across the entire `input` chunk (fast vectorized path!) into per-range `Vector` arrays.
  - For each outer row `r` from `cur_outer_row_` to `input.size() - 1`:
    - Check `CheckStatementCancelled(exec_ctx_)` periodically (every 64 probes) so `statement_timeout` / `pg_cancel_backend` cancels promptly.
    - Extract row `r`'s resolved bound `Value`s for each `IndexScanRange`; drop any range containing a `NULL` bound.
    - Record `telemetry->IncrementLoops(inner_plan_node_)` and start per-probe timer when telemetry is enabled.
    - If surviving resolved ranges are non-empty:
      - Run `PhysicalIndexScan::ResetAndProbeResolvedRanges(...)` (reusing a single pre-allocated `PhysicalIndexScan` instance owned by `IndexNestedLoopProbeOp` so schema/codec metadata vectors are initialized ONCE per pipeline, not per row!).
      - For each inner chunk produced:
        - Evaluate `inner_residual_filter` (if present) on inner chunk.
        - For each surviving inner row, evaluate `residual_condition` (if present) on `[outer_row || inner_row]` (batched into a small scratch chunk for efficiency).
        - **Emit semantics**:
          - `INNER` / `LEFT`: append `[outer, inner]` (or `[inner, outer]` if `!output_outer_first`) to `output`; set `outer_matched_ = true`. If `output` reaches `kStandardVectorSize`, yield `OperatorResult::HAVE_MORE_OUTPUT` preserving `cur_outer_row_` and active inner scan iterator!
          - `SEMI`: on first matching inner row, append `outer_row` to `output`, close inner probe immediately (short-circuit!), advance `cur_outer_row_`.
          - `ANTI`: on first matching inner row, set `outer_matched_ = true`, close inner probe immediately (short-circuit!), advance `cur_outer_row_`.
      - Record `telemetry->AddRowsAndTime(inner_plan_node_, probe_rows, probe_ms)`.
    - When inner probe for row `r` finishes with `!outer_matched_`:
      - `LEFT`: append `[outer_row, NULL...]` (or `[NULL..., outer_row]` if `!output_outer_first`) to `output`.
      - `ANTI`: append `outer_row` to `output`.
      - Advance `cur_outer_row_`.
  - When all rows of `input` are consumed, return `OperatorResult::NEED_MORE_INPUT` (or `HAVE_MORE_OUTPUT` if `output` filled on the final row, returning `NEED_MORE_INPUT` on the next call).
- **Operator Lifecycle & Iterator Cleanup (`PhysicalOperator::Close`)**:
  - Add `virtual void Close() noexcept {}` to `PhysicalOperator` (`src/execution/operator_base.hpp`).
  - Override `Close()` in `IndexNestedLoopProbeOp` to close its owned `PhysicalIndexScan` (releasing any active `TxnIterator` immediately).
  - Extend `SourceCloseGuard` in `Pipeline::Execute()` (`src/execution/pipeline.cpp`) to close every operator in `operators_` alongside `source_->Close()` on EVERY exit path (normal completion, downstream `PhysicalLimit` returning `OperatorResult::FINISHED`, or runtime error), guaranteeing `active_iterators_ == 0` strictly BEFORE `txn->CommitStatement()` / `txn->RollbackStatement()`!
  - Wire `PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN` cleanly into `BuildPipelineChain`, `BuildRootComponents` (gated on `allow_m3`), and `ForEachPhysicalNodeExpr` (`src/planner/physical_plan.hpp`).
- **Telemetry Registration & `EXPLAIN [ANALYZE]` Formatting (`src/execution/pipeline.cpp`, `src/planner/explain.cpp`)**:
  - In `RegisterPlanTelemetry` and `IncrementPlanLoops`: for `PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN`, register `children[0]` with `increment_loops` as normal, and register `children[1]` with `increment_loops = false` (starting at `loops = 0`).
  - In `AppendPlanLines` (`src/planner/explain.cpp`): pass `child_is_looped = is_subplan || (node.kind == PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN && child_idx == 1)` so INLJ's inner `IndexScan` renders `(never executed)` when `loops == 0` and `(actual rows=... time=...ms loops=N)` when `loops >= 1`!
  - Header: `IndexNestedLoopJoin (<JOIN_TYPE>) (cost=... rows=...)`
  - Optional metadata lines:
    - `Inner Filter: ...` formatted against `&inlj.children[1]->schema`.
    - `Join Filter: ...` formatted against `CombineSchemasForExplain(&inlj.children[0]->schema, &inlj.children[1]->schema)` (`outer || inner`, regardless of `output_outer_first`!).
  - Children:
    - `children[0]` (outer) formatted normally.
    - `children[1]` (inner `PhysicalIndexScanNode`) formatted with `override_input_schema = &inlj.children[0]->schema` so outer column references inside `spec.ranges` display exact column names (e.g., `IndexScan on orders using idx_orders_user_id (cond=[user_id = id]) [covering]`).

---

### 3.4 Pillar 4: `PreparedStatement` Plan Cache & `plan_cache_mode` GUC

#### 3.4.1 `plan_cache_mode` GUC (`src/server/session.hpp`, `src/server/session_guc.cpp`)

```cpp
enum class PlanCacheMode : uint8_t {
  AUTO = 0,
  FORCE_GENERIC_PLAN = 1,
  FORCE_CUSTOM_PLAN = 2,
};
```

- Add `PlanCacheMode plan_cache_mode = PlanCacheMode::AUTO;` to `Session::SessionGucs`.
- Support `SET [SESSION | LOCAL] plan_cache_mode = auto | force_generic_plan | force_custom_plan | DEFAULT` (case-insensitive string matching; invalid values return `SqlState::INVALID_PARAMETER_VALUE` `22023`), `RESET plan_cache_mode`, `RESET ALL`, and `SHOW plan_cache_mode`.
- Automatically inherits full transactional (`BEGIN` / `COMMIT` / `ROLLBACK`) and savepoint (`SAVEPOINT` / `ROLLBACK TO`) rollback via `GucFrame`.

#### 3.4.2 Catalog Invalidation Hooks (`src/catalog/catalog.hpp`, `src/catalog/catalog.cpp`, `src/catalog/catalog_txn_overlay.cpp`)

1. **Atomic DDL Epoch**:
   - Add `std::atomic<uint64_t> ddl_epoch_{1};` to `Catalog`.
   - Expose `uint64_t ddl_epoch() const noexcept { return ddl_epoch_.load(std::memory_order_acquire); }`.
   - Increment `ddl_epoch_.fetch_add(1, std::memory_order_release)` under `cache_mu_` on EVERY committed DDL mutation:
     - Non-overlay DDL methods: `CreateTable`, `DropTable`, `CreateIndex`, `DropIndex`, `CreateSequence`, `AlterSequence`, `DropSequence`.
     - Transactional overlay commit (`Catalog::ApplyTxnOverlayCommit` in `src/catalog/catalog_txn_overlay.cpp`, which commits all transactional schema/table/index/view/sequence DDLs): increment `ddl_epoch_` whenever the committed overlay contained any schema, table, index, view, or sequence change (NOT on read-only/empty cleanup calls).
2. **Per-Table Stats Version**:
   - Add `std::unordered_map<uint32_t, uint64_t> stats_versions_;` and `uint64_t next_stats_version_ = 1;` protected by `cache_mu_`.
   - Bump `stats_versions_[table_id] = next_stats_version_++` in `UpdateTableStats`, in `ApplyTxnOverlayCommit` for every `table_id` in `cleared_stats_table_ids`, and erase on `DropTable` (including dropped tables committed in `ApplyTxnOverlayCommit`).
   - Expose `uint64_t GetTableStatsVersion(uint32_t table_id) const noexcept`.
3. **Txn Overlay Presence Check**:
   - Reuse existing `Catalog::HasActiveTxnOverlay(uint64_t txn_id) const` to bypass persistent cache writes/reads while inside a transaction with uncommitted catalog overlay entries.

#### 3.4.3 Parameter Substitution for Custom Plans (`src/optimizer/optimizer.hpp`, `src/optimizer/param_substitution.cpp`)

```cpp
// Replaces every `BoundParamExpr` in `bound_stmt` with a `BoundConstantExpr`
// carrying `params[param_idx - 1]` (note: `BoundParamExpr::param_idx` is
// 1-based, matching `EvalParam` in `expression_executor.cpp`).
Status SubstituteParamsInBoundStatement(BoundStatement* stmt,
                                        std::span<const Value> params);
```

- **Exact `EvalParam` Semantics**:
  - Validates `1 <= param_idx <= params.size()` (returning `SqlState::PROTOCOL_VIOLATION` on out-of-range, matching `EvalParam`).
  - Typed NULL preservation: if `val.IsNull()`, substitutes `Value::MakeNull(param.return_type)` with `return_type = param.return_type`.
  - Non-NULL type & `NUMERIC` scale rescaling: mirrors `EvalParam` (`src/execution/expression_executor.cpp:613-625`) — if `val.Type() != param.return_type`, rescales `NUMERIC` via `val.CastTo(param.return_type)` (propagating `22003` overflow errors cleanly) and rejects unexpected type mismatches with `SqlState::DATATYPE_MISMATCH`.
- **Complete Recursive IR Traversal**:
  - Walks every expression and nested `BoundSelect` slot across ALL bound statement kinds (since `VisitBoundSelectExprsMut` intentionally stops at `BoundSubqueryExpr::subquery`):
    - `BoundSelect`: CTEs, `from_ref` (joins, derived subqueries, TVF args), `where_expr`, `group_by`, `having_expr`, `select_list`, `order_by`, `limit_expr`, `offset_expr`, `set_op` branches, AND recursively every `BoundSubqueryExpr::subquery`.
    - `BoundInsert`: `rows`, `source_query`, `select_col_exprs`, `on_conflict->{assignments, where_expr}`, `returning_list`.
    - `BoundUpdate`: `from_ref`, `assignments`, `where_expr`, `returning_list`.
    - `BoundDelete`: `using_ref`, `where_expr`, `returning_list`.
    - `BoundExplain`: `inner`.
- Runs strictly AFTER `Binder::BindWithParams` and BEFORE `Planner::CreateLogicalPlan` -> `OptimizeLogicalPlan`, enabling Pass 1 (`constant_folding`), Pass 3 (`predicate_pushdown`), Pass 4 (`join_order`), Pass 5 (`index_selection` — including Pillar 1 `IN ($1, $2)` constant dedup & Pillar 2 `LIKE $1` prefix extraction!), and `CostModel` range interpolation (`col >= $1`) to optimize with full knowledge of the bound parameter values.

#### 3.4.4 `PreparedStatement` Plan Cache Architecture (`src/server/session.hpp`, `src/server/session_extended.cpp`, `src/server/session.cpp`)

1. **Parsed AST & PlanCacheState Snapshotting onto `Portal` (Zero Aliasing)**:
   - `PreparedStatement` owns:
     - `std::shared_ptr<const ast::Statement> parsed_ast;` (populated in `Session::Parse` **immediately after parsing `stmts[0]`**, strictly BEFORE the early-return path for `SET_GUC`, `SHOW_GUC`, `ALTER_TABLE`, and `CREATE_TABLE_AS` so every non-empty `PreparedStatement` has a non-null `parsed_ast`).
     - `std::shared_ptr<PlanCacheState> plan_cache;` (allocated fresh on every `Session::Parse`).
   - `Session::Bind` snapshots BOTH `parsed_ast` and `plan_cache` (`shared_ptr` copies) directly onto `Portal`!
   - Therefore, even if the client overwrites the unnamed statement `""` or runs `CloseStatement("s")` + `Parse("s", "<different SQL>")` between `Bind` and `ExecutePortal`, `Portal` executes strictly against its own immutable `parsed_ast` and its own `plan_cache` — zero aliasing, zero re-parsing! (`ExecutePortal` still guards `portal.is_empty` before dereferencing `portal.parsed_ast`.)

2. **Cache Entry & Fingerprint**:
   ```cpp
   struct CachedGenericPlan {
     std::shared_ptr<const PhysicalPlanNode> physical_plan;
     BoundStmtKind bound_kind = BoundStmtKind::SELECT;
     std::vector<ColumnSchema> output_schema;
     std::vector<MdlLockTarget> post_bind_seq_mdl_targets;
     double estimated_cost = 0.0;

     uint64_t ddl_epoch = 0;
     std::vector<std::string> search_path;
     std::vector<LogicalType> param_types;
     std::vector<std::pair<uint32_t, uint64_t>> table_stats_versions;
     uint64_t max_index_created_commit_ts = 0;
   };

   struct PlanCacheState {
     static constexpr uint64_t kCustomPlanWarmupCount = 5;

     std::optional<CachedGenericPlan> generic_plan;
     // Warmup-window invalidation tracking (so DDL/ANALYZE/search_path during
     // runs 1..5 also resets `custom_plan_count` & `total_custom_cost`):
     bool warmup_tracked = false;
     uint64_t tracked_ddl_epoch = 0;
     std::vector<std::string> tracked_search_path;
     std::vector<std::pair<uint32_t, uint64_t>> tracked_stats_versions;
     uint64_t custom_plan_count = 0;
     double total_custom_cost = 0.0;

     // Cumulative observability counters for `GetPreparedStatementStats`:
     uint64_t total_custom_executions = 0;
     uint64_t total_generic_executions = 0;
     uint64_t total_invalidations = 0;
   };
   ```

   **Metadata Extraction Helper (`CollectPlanCacheDependencies`)**:
   - **Referenced `table_id`s for `table_stats_versions`**: Collected from the **`BoundStatement`** (all bound base tables across `from_ref`, CTEs, nested `BoundSubqueryExpr`s, and DML targets — sorted & deduplicated), NOT solely from surviving `PhysicalPlanNode`s! This ensures that even when constant folding eliminates a branch (`WHERE ($1 = 1 AND x = 5)` with `$1 = 0`, or `WHERE FALSE`) during warmup, a subsequent `ANALYZE t` still invalidates the warmup stats/cache fingerprint cleanly.
   - **Index MVCC metadata**: Walks the compiled `PhysicalPlanNode` tree (including nested `BoundSubqueryExpr::compiled_plan` subplans and INLJ inner scans) plus bound `TableCatalogEntry`s:
     - `max_index_created_commit_ts`: max `spec.index->created_commit_ts` across all `PhysicalIndexScanNode`s in the compiled plan.
     - `any_index_hidden_by_snapshot`: true if any referenced `TableCatalogEntry` has an index with `idx.created_commit_ts > snapshot_read_ts`. (If true, the newly built Generic Plan is NOT persisted into `cache.generic_plan` so an older `REPEATABLE READ` snapshot can never poison the cache with a degraded `SeqScan` plan; if its cost still beats `avg_custom_cost` for the current execution, it is executed directly without compiling a second Custom Plan!)

3. **Exact Execution Flow in `Session::ExecutePlanInTxn` (with optional `PlanCacheState* plan_cache`)**:
   - **Preconditions already satisfied BEFORE reaching `ExecutePlanInTxn`**:
     - `CheckReadOnlyReject` passed.
     - `EnsureSafeSnapshot` passed (for `DEFERRABLE`).
     - `AcquireStatementMdl` holds canonical `SHARE` MDL on all target tables/views/indexes (using the cached AST).
     - `ScopedSearchPath` and `ScopedCatalogTxnView` are active.
     - `txn->read_ts()` is established (fresh for `IDLE` / `READ COMMITTED`, snapshot-pinned for `REPEATABLE READ` / `SERIALIZABLE`).
   - **Eligibility Check**:
     - Eligible iff `plan_cache != nullptr`, `stmt.kind` is `SELECT`/`INSERT`/`UPDATE`/`DELETE`, and `!catalog->HasActiveTxnOverlay(txn->txn_id())`.
     - If ineligible: run standard uncached bind -> optimize -> physical plan -> execute.
   - **Cache Validation**:
     - Check whether `plan_cache` fingerprint matches `(catalog->ddl_epoch(), gucs_.effective.search_path, param_types, table_stats_versions)`.
     - On mismatch: reset `generic_plan`, `warmup_tracked`, `custom_plan_count`, `total_custom_cost`, and increment `total_invalidations`.
   - **Decision Matrix**:
     - `FORCE_CUSTOM_PLAN`: build Custom Plan (with `SubstituteParamsInBoundStatement`) -> execute -> `++total_custom_executions`.
     - `FORCE_GENERIC_PLAN`:
       - If valid `generic_plan` exists and `txn->read_ts() >= generic_plan->max_index_created_commit_ts`: **HIT** -> acquire `post_bind_seq_mdl_targets` -> execute `generic_plan->physical_plan` -> `++total_generic_executions`.
       - Else: build Generic Plan (no param substitution), cache if `!any_index_hidden_by_snapshot` -> execute -> `++total_generic_executions`.
     - `AUTO`:
       - If `param_types` is empty (0-parameter prepared statement): same fast-path as `FORCE_GENERIC_PLAN` (caches on execution #1!).
       - Else if `custom_plan_count < 5`: build Custom Plan -> record warmup stats & fingerprint -> execute -> `++total_custom_executions`.
       - Else (`custom_plan_count >= 5`):
         - Obtain candidate Generic Plan: reuse `cache.generic_plan` if present and snapshot-safe (`txn->read_ts() >= max_index_created_commit_ts`); otherwise build `local_generic` once (persisting into `cache.generic_plan` iff `!any_index_hidden_by_snapshot`).
         - Let `avg_custom_cost = total_custom_cost / static_cast<double>(custom_plan_count)`.
         - If candidate Generic Plan satisfies `estimated_cost <= avg_custom_cost + 1e-9`:
           **HIT / ADOPT** -> acquire `post_bind_seq_mdl_targets` -> execute candidate Generic Plan -> `++total_generic_executions`.
         - Else:
           build & execute Custom Plan (updating `custom_plan_count`, `total_custom_cost`, `++total_custom_executions`).

4. **`EXPLAIN` Interaction**:
   - In `Session::ExecuteExplain`:
     - When `gucs_.effective.plan_cache_mode == PlanCacheMode::FORCE_CUSTOM_PLAN` AND `exec_ctx != nullptr && exec_ctx->params != nullptr && !exec_ctx->params->empty()`, run `SubstituteParamsInBoundStatement` before planning so `EXPLAIN` over Extended Query shows the exact Custom Plan (e.g., `IndexScan` for `LIKE $1`).
     - In `AUTO` and `FORCE_GENERIC_PLAN`, `EXPLAIN` preserves `$1`/`$2` placeholders (maintaining 100% compatibility with existing `test_m4_ecosystem.py` and `p1_2_expr_bounds_limit_test.cpp`).

5. **Public C++ Observability API (`src/server/session.hpp`)**:
   ```cpp
   struct PreparedStatementStats {
     uint64_t custom_plan_executions = 0;
     uint64_t generic_plan_executions = 0;
     uint64_t cache_invalidations = 0;
     bool has_cached_generic_plan = false;
     double avg_custom_cost = 0.0;
     double cached_generic_cost = 0.0;
   };

   [[nodiscard]] std::optional<PreparedStatementStats> GetPreparedStatementStats(
       const std::string& stmt_name) const;
   ```

---

## 4. Critical Edge Cases & Safety Guarantees

1. **NULL Inside Multi-Range `IN ($1, $2)`**:
   - `WHERE id IN (1, NULL, 2)` (static) and `WHERE id IN ($1, $2)` with `$1 = NULL, $2 = 5` (dynamic) MUST drop only the NULL branch and still return matching non-NULL rows (`1, 2` and `5`).
   - `WHERE id IN ($1, $2)` with both NULL yields 0 rows cleanly.
2. **Overlapping & Duplicate `OR` / `IN` Ranges**:
   - `WHERE id IN (3, 1, 3, 2, 1)` -> sorted/deduped point keys `{1, 2, 3}`, zero duplicate rows.
   - `WHERE (a >= 1 AND a <= 10) OR (a >= 5 AND a <= 15) OR a = 7` -> coalesced into single `[1, 15]` interval, zero duplicate rows.
   - `WHERE a < 10 OR a > 5` -> coalesced into full non-NULL range (excluding `NULL`!), zero duplicate rows.
   - `WHERE a = 1 OR b = 2` (different columns, index on `a` only) -> NOT converted to multi-range index scan (Rule A rejects partial `OR` coverage).
3. **Unique Composite Index `0x00`/`0x01` Partitions + `DESC` Columns**:
   - Multi-range scans on unique composite index `(a, b)` where ranges match only `a` emit both `0x00` and `0x01` intervals; sort+coalesce keeps partitions separate and never misses `(a=1, b=NULL)` rows.
   - `DESC` index range scans (including `LIKE 'abc%'` on `TEXT DESC`) invert SQL bounds into byte intervals via `BuildRangeForBasePrefix` and exclude `0xFE` NULLs at seek time.
4. **INLJ Semantic Equivalence & Safety**:
   - `LEFT JOIN` with non-matching outer row or outer key = `NULL` -> emits `[outer, NULL...]` exactly once (never drops outer row on NULL lookup key!).
   - `RIGHT JOIN` flipped to `LEFT` INLJ -> preserves exact `left || right` output column order (`output_outer_first = false`).
   - `SEMI` / `ANTI` -> outer row emitted at most once; short-circuits on first match; `ANTI` with NULL outer key emits the outer row (SQL `NOT EXISTS` / `ANTI` semantics when inner probe yields 0 matches).
   - `INLJ` under `LIMIT` -> streaming early stop without scanning remaining outer rows.
   - `INLJ` with `SELECT ... FOR UPDATE` or `UPDATE ... FROM` -> Pass 6 preserves target PK / full columns through `LogicalIndexNestedLoopJoin`.
   - Concurrent `CREATE INDEX` during `REPEATABLE READ` -> INLJ strictly checks `idx.created_commit_ts <= snapshot_read_ts`, never probing post-snapshot indexes.
5. **Plan Cache Correctness & Concurrency**:
   - `CloseStatement("s")` or overwriting unnamed `""` while a `Portal` bound to `"s"`/`""` is still open -> `Portal` holds snapshotted `shared_ptr`s to both `parsed_ast` and its original `PlanCacheState`, so it executes strictly against its own statement without aliasing or re-parsing.
   - Concurrent DDL (`ALTER TABLE`, `DROP TABLE`, `CREATE INDEX`, `DROP INDEX`, `CREATE OR REPLACE VIEW`, shadowing `CREATE TABLE s1.t`) -> `AcquireStatementMdl` runs first; `ddl_epoch_` mismatch invalidates cached plan immediately and forces rebind/replan.
   - `ANALYZE t` -> bumps `stats_version` for `t`, invalidating cached plans (and warmup stats, even for constant-folded branches!) referencing `t`, while leaving plans on unrelated tables untouched.
   - `SET [LOCAL] search_path` -> fingerprint mismatch invalidates & rebinds under new `search_path`.
   - Uncommitted DDL inside `BEGIN ... CREATE INDEX ... SELECT ...` -> `Catalog::HasActiveTxnOverlay(txn_id)` bypasses persistent cache cleanly (RYOW sees uncommitted index, and `ROLLBACK` never leaves a poisoned plan in cache).
   - `INSERT`/`UPDATE` on `SERIAL`/`IDENTITY` table via cached Generic Plan -> `post_bind_seq_mdl_targets` acquired in canonical `TABLE < SEQUENCE` lock order on every cache hit.
   - `REPEATABLE READ` transaction started before `CREATE INDEX` -> `txn->read_ts() < cached.max_index_created_commit_ts` triggers safe snapshot bypass without destroying the cached plan for newer transactions.

---

## 5. Verification Plan

| Layer | Test File | Coverage |
|---|---|---|
| **Unit** | `tests/unit/p2_3_multirange_like_test.cpp` | `AnalyzeLikePrefix` (escapes, trailing `\`, `%`, `_`, `""`, `0xFF`), multi-range `IN`/`OR`/`NOT BETWEEN`/composite cross-product/unconsumed residual/NULL branches, interval coalescing & point dedup, `ASC`/`DESC`, unique composite `0x00`/`0x01`, covering scans, CBO cost cutoff. |
| **Unit** | `tests/unit/p2_3_inlj_test.cpp` | CBO selection (`INLJ` vs `HashJoin` crossover), `INNER`/`LEFT`/`RIGHT`-flipped/`SEMI`/`ANTI`, multi-way 3-table INLJ chain (`join_order.cpp` DP), composite & covering inner indexes (including 0-col `SEMI`/`ANTI`), inner/join residual filters, `NULL` join keys, `LIMIT` streaming, `EXPLAIN [ANALYZE]` `loops=N`, MVCC `created_commit_ts` gating. |
| **Integration** | `tests/integration/p2_3_plan_cache_test.cpp` | `plan_cache_mode` GUC (`SET`/`SET LOCAL`/`RESET`/`SHOW`/savepoint rollback/invalid `22023`), 5-custom -> 6th-generic adoption, cost rejection (`LIKE $1` staying custom vs PK `=` adopting generic), 0-param immediate caching, DDL/`ANALYZE`/`search_path`/overlay/RR-snapshot invalidation & bypass, `SERIAL`/`IDENTITY` cached `INSERT` MDL safety, `CloseStatement`-before-`ExecutePortal`. |
| **E2E (Live PG Wire)** | `tests/e2e/test_p2_3_oltp_perf.py` | End-to-end `psycopg` tests over TCP: `IN`/`OR`/prefix `LIKE` `EXPLAIN` & results, `IndexNestedLoopJoin` `EXPLAIN ANALYZE` (`INNER`/`LEFT`/`RIGHT`/`SEMI`/`ANTI`), `plan_cache_mode` GUC, repeated prepared statements (`prepare=True`) with `force_custom_plan` vs `force_generic_plan` `EXPLAIN` on `LIKE $1`, live DDL/`ANALYZE`/`search_path` invalidation. |
| **Regression** | Full `ctest --test-dir build -LE e2e` + `ctest --test-dir build -L e2e` | 0 compiler warnings (`-Wall -Wextra -Wpedantic`), 100% pass across all existing + new unit, integration, and E2E tests. |
