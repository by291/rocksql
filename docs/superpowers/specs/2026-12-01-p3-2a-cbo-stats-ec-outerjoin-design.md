# Phase 3.2a Design Spec — Equi-Depth Histograms, MCV, `AUTO-ANALYZE`, Outer Join Simplification & Equivalence Classes

## 1. Intent, Goals & Delivery Scope

Phase 3.2 (`CBO 与物理属性`) is split into two independently shippable, reviewed stages (**Approach A**, approved by the user):
- **Phase 3.2a (this spec)**: Statistics quality (`MCV` + Equi-Depth Histograms + `CostModel` integration), autonomous statistics maintenance (`AUTO-ANALYZE` + committed DML mutation tracking), and logical query-rewrite foundations (`Null-Rejection` analysis, `Outer Join Simplification`, and `Equivalence Classes` transitive closure + EC-aware join ordering).
- **Phase 3.2b (next spec)**: MVCC reverse iteration + `Backward Index Scan`, `PhysicalProperties` (`OrderSpec` / Interesting Orders & Sort elimination), `PhysicalTopN` heap sort, and streaming `PhysicalMergeJoin`.

### Constraints
- **Zero new external dependencies** (`vcpkg.json` untouched).
- **Zero compiler warnings** under `-Wall -Wextra -Wpedantic`.
- **Backward compatibility**: Existing persisted `cf_meta["stats:<table_id>"]` JSON payloads (without `mcv` or `histogram_bounds`) MUST deserialize cleanly and continue working via legacy `[min_val, max_val]` fallback formulas.
- **Zero startup bricking**: Corrupt/stale persisted stats (e.g., dropped `col_id`, altered `NUMERIC(p,s)`, or out-of-range `DATE`) MUST log a warning and skip cleanly during `Catalog::Load` rather than failing `Database::Open`.
- **Code style**: Clean logical blank lines and detailed explanatory comments in all C++ files.

---

## 2. Component 1: MCV + Equi-Depth Histograms & `CostModel` Integration

### 2.1 Data Model (`src/catalog/catalog_types.hpp`)
Extend `ColumnStats` with optional MCV and equi-depth histogram metadata:

```cpp
// Most-Common-Value entry stored in `ColumnStats::mcv`.
// `freq` is the estimated fraction of ALL table rows (including NULLs) equal
// to `value`, so `0.0 < freq <= 1.0` and `sum(mcv.freq) <= 1.0 - null_frac`.
struct McvEntry {
  Value value;
  double freq = 0.0;

  bool operator==(const McvEntry&) const = default;
};

struct ColumnStats {
  uint32_t col_id = 0;
  double null_frac = 0.0;
  uint64_t ndv = 0;
  std::optional<Value> min_val;
  std::optional<Value> max_val;

  // Sorted by descending `freq`, tie-broken by canonical ascending
  // `KeyCodec::EncodeValueAsc` byte order. Capped at `kMaxMcvEntries` (100).
  std::vector<McvEntry> mcv;

  // Equi-depth quantile boundaries over non-NULL, non-MCV values in canonical
  // ascending `KeyCodec::EncodeValueAsc` byte order (`B + 1` bounds for `B`
  // buckets, `2 <= size <= kMaxHistogramBuckets + 1`, or empty when all
  // distinct values are captured by `mcv` or fewer than 2 non-MCV values exist).
  std::vector<Value> histogram_bounds;

  bool operator==(const ColumnStats&) const = default;
};
```

Constants:
- `constexpr size_t kAnalyzeSampleRows = 30000;` (Vitter's Algorithm R reservoir sample cap per column)
- `constexpr size_t kMaxMcvEntries = 100;`
- `constexpr size_t kMaxHistogramBuckets = 100;`
- `constexpr size_t kMaxStatStringBytes = 1024;` (cap overly huge `TEXT`/`BYTEA`/`JSONB` values from bloating `cf_meta` stats JSON; rows whose varlen value exceeds `kMaxStatStringBytes` are still counted in `row_count`/`null_frac`/`ndv`/`min_val`/`max_val`, while MCV/histogram sampling excludes oversized blobs cleanly or keeps prefix-safe bounds — excluding `> 1024`-byte blobs from MCV/histogram sampling guarantees `cf_meta` JSON stays compact).

### 2.2 Backward-Compatible & Binary-Safe JSON Persistence (`src/catalog/catalog_codec.cpp`, `src/catalog/catalog.cpp`)
1. **Binary/UTF-8 Safe Value Encoding**:
   - `Value::ToPgText()` for `TEXT` may contain non-UTF-8 bytes or embedded `\0`, which causes `nlohmann::json::dump()` to throw `json::type_error.316`.
   - Implement `SerializeStatValue(const Value& val)` and `DeserializeStatValue(const nlohmann::json& j, const ColumnDef& col)`:
     - For `TEXT` containing invalid UTF-8 or embedded `\0`: serialize as JSON object `{"hex": "<lowercase hex>"}`; for valid UTF-8 `TEXT` and all other types (`INT4`, `INT8`, `FLOAT8`, `NUMERIC`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `INTERVAL`, `UUID`, `BYTEA`, `JSONB`, `BOOLEAN`), serialize as JSON string `val.ToPgText()` (identical to legacy format!).
     - On deserialize: accept either JSON string (parsed via `Value::ParseFromText(col.type, s)`) or `{"hex": "..."}` (hex-decoded directly into `Value::MakeText` for `TypeId::TEXT`), maintaining 100% compatibility with legacy `min_val`/`max_val` JSON!
2. **Optional Fields**:
   - Emit `"mcv": [{"v": ..., "f": ...}, ...]` only when `!cs.mcv.empty()` and `"histogram_bounds": [...]` only when `!cs.histogram_bounds.empty()`.
   - Missing or JSON `null` fields deserialize cleanly to empty vectors.
3. **Strict Validation & Graceful `Catalog::Load` Degradation**:
   - `ValidateAndNormalizeTableStats` enforces:
     - Exact `Type().id == col.type.id` AND for `TypeId::NUMERIC`, exact `(precision, scale)` match on `min_val`, `max_val`, `mcv`, and `histogram_bounds`.
     - `mcv.size() <= kMaxMcvEntries`, finite `0.0 < freq <= 1.0`, unique values under `KeyCodec::EncodeValueAsc`, `sum(mcv.freq) <= (1.0 - null_frac) + 1e-6` (clamped if needed so `sum(mcv.freq) <= 1.0 - null_frac`).
     - `histogram_bounds.empty()` or `2 <= histogram_bounds.size() <= kMaxHistogramBuckets + 1`, non-NULL, monotonically non-decreasing in canonical `KeyCodec::EncodeValueAsc` order.
   - In `Catalog::Load` (`src/catalog/catalog.cpp`), if `DeserializeTableStatsJson` fails for a table (e.g. after `ALTER TABLE DROP COLUMN` / type rewrite / out-of-range `DATE` `10000-01-01`), log a structured `WARN` and skip that table's stale stats rather than aborting `Database::Open`! (Direct `DeserializeTableStatsJson` unit tests still receive the exact error `Status`.)

### 2.3 Shared Stats Collector & Sampling (`src/server/stats_analyzer.{hpp,cpp}`)
Extract `AnalyzeSingleTable` from `src/server/session_ddl.cpp` into `src/server/stats_analyzer.{hpp,cpp}`:

```cpp
Result<TableStats> AnalyzeSingleTable(
    const Transaction& txn, const TableCatalogEntry& table,
    const ExecContext* exec_ctx = nullptr,
    const std::atomic<bool>* stop_flag = nullptr);
```

1. **Exact Full-Scan Aggregates** (100% backward compatible with `M3StatsAnalyzeTest`):
   - Scans live committed rows under the pinned `READ_ONLY` `REPEATABLE_READ` snapshot, decoding all user columns (excluding hidden `_rowid`).
   - Maintains exact `row_count`, `null_count`, `non_null_count`, exact `min_val`/`max_val` via `KeyCodec::EncodeValueAsc`, and exact/extrapolated `ndv` (`kMaxExactNdvSamples = 65536`).
   - Checks `exec_ctx->CheckCancelled()` and `stop_flag->load(relaxed)` every `1024` rows so both user cancellation and `~Database()` shutdown exit promptly.
2. **Per-Column Reservoir Sampling (Vitter's Algorithm R)**:
   - Deterministic `std::mt19937_64` seeded with `0x9e3779b97f4a7c15ULL ^ table.table_id`.
   - Reservoir cap `kAnalyzeSampleRows = 30000` non-NULL values per column (skipping varlen blobs `> kMaxStatStringBytes` from sample insertion while tracking `sampled_seen` independently).
3. **MCV & Equi-Depth Histogram Builder**:
   - Let `S = sample.size()`, `non_null_frac = clamp(1.0 - null_frac, 0.0, 1.0)`. If `S == 0` (e.g. 100% NULL column or empty table), `mcv` and `histogram_bounds` remain empty.
   - Group sample values by `enc = KeyCodec::EncodeValueAsc(val)` into `(enc, val, count)` (`D_sample` distinct keys).
   - **Case A — Low-cardinality exact discrete capture** (`cs.ndv <= kMaxMcvEntries && D_sample <= kMaxMcvEntries && S > 0`):
     - Require `count >= 2 || cs.ndv <= 32`? Even simpler and exact: if `cs.ndv <= kMaxMcvEntries && D_sample <= kMaxMcvEntries`, capture all distinct values whose `count >= 2` (or all values when `row_count > cs.ndv` OR `cs.ndv <= 16`, so unique PK columns with `count == 1` on every row do **NOT** emit pointless MCV entries when `ndv > 16`, while tiny tables / `BOOLEAN` / status enums get exact MCVs!). Specifically:
       - If every key in the sample has `count == 1` (e.g. unique PK column!): emit **0 MCVs** and build an equi-depth histogram over all `S` values (if `S >= 2`)!
       - Else if `cs.ndv <= kMaxMcvEntries && D_sample <= kMaxMcvEntries`: emit all `D_sample` values in `mcv` (sorted by `count DESC, enc ASC`, `freq = (count / S) * non_null_frac`) and leave `histogram_bounds` empty!
   - **Case B — General column**:
     - `avg_count = static_cast<double>(S) / static_cast<double>(std::max<size_t>(1, D_sample))`.
     - Qualifying MCVs: `count >= 2 && static_cast<double>(count) > 1.25 * avg_count`. Sort by `(count DESC, enc ASC)`, keep top `kMaxMcvEntries`, set `freq = (count / S) * non_null_frac`. Normalize so `sum(mcv.freq) <= non_null_frac`.
     - Collect remaining non-MCV entries `R` (repeating each non-MCV value `count` times, sorted ascending by `enc`).
     - If `R.size() >= 2` and distinct values in `R` `>= 2`:
       - `B = std::min<size_t>({kMaxHistogramBuckets, distinct_rem, R.size() - 1})`.
       - Emit `B + 1` bounds: `bounds[i] = R[(i * (R.size() - 1)) / B]` for `i = 0 .. B`.

### 2.4 `CostModel` Integration (`src/optimizer/cost_model.{hpp,cpp}`)
Unify all selectivity helpers so **physical**, **logical**, AND **`EstimateSingleRangeSelectivity`** (`IndexSelection` / `INLJ`) share the exact same MCV + Histogram math:

1. **Cross-Type Safe Constant Coercion (`CoerceConstantToColumnTypeForStats`)**:
   - Because `UnwrapCastColumnRef` unwraps `BoundCastExpr` (e.g. `INT4 col = 5000000000::INT8`, `INT4 col = 3.5::NUMERIC`, `NUMERIC(10,2) = NUMERIC(18,6)`), NEVER call `KeyCodec::EncodeValueAsc` directly on mismatched types or mismatched `NUMERIC` scales!
   - `CoerceConstantToColumnTypeForStats(const Value& constant, LogicalType col_type, BinaryOp op)` returns either:
     - `{ Status::EXACT, coerced_val, adjusted_op }` (exact same `TypeId` and `NUMERIC` scale, or lossless integer/numeric conversion; e.g., `INT4 < 3.5` -> `INT4 <= 3`, `INT4 > 3.5` -> `INT4 >= 4`),
     - `{ Status::ALWAYS_FALSE }` (e.g. `INT4 = 5000000000`, `INT4 = 3.5`, `INT4 > INT32_MAX`),
     - `{ Status::ALWAYS_TRUE_NON_NULL }` (e.g. `INT4 < 5000000000`),
     - `{ Status::UNCOERCIBLE }` (e.g. `TIMESTAMPTZ <-> DATE/TIMESTAMP` which is timezone-dependent -> fall back to `CostModel` default selectivity).
2. **Equality Selectivity `EstimateColumnEqualitySelectivity(cs, col_type, constant, table_rows)`**:
   - NULL constant → `0.0`.
   - Coerce constant via `CoerceConstantToColumnTypeForStats`: handle `ALWAYS_FALSE` → `0.0`, `UNCOERCIBLE` → `non_null / max(1, ndv)`.
   - Search `cs.mcv` by `KeyCodec::EncodeValueAsc`:
     - **Hit**: return `clamp(entry.freq, 0.0, 1.0)`.
     - **Miss**:
       - `rem_mass = max(0.0, (1.0 - cs.null_frac) - sum_mcv)`.
       - If `rem_mass <= 1e-12`: return `0.0` (all distinct values are in `mcv` and `constant` is absent).
       - `rem_ndv = max(1.0, static_cast<double>(cs.ndv) - static_cast<double>(cs.mcv.size()))`.
       - `sel = rem_mass / rem_ndv`.
       - Cap by minimum MCV frequency: if `!cs.mcv.empty()`, `sel = min(sel, cs.mcv.back().freq)`.
       - If `min_val`/`max_val` present and `constant` falls outside `[min_val, max_val]`, scale down to `min(sel, 0.5 / max(1.0, table_rows))`.
3. **Strictly Monotonic Equi-Depth `HistCdf(bounds, val, inclusive)`** (fixes P0-1):
   - Let `B = bounds.size() - 1` (`B >= 1`), `enc_v = EncodeValueAsc(val)`.
   - Compute `lo_idx` = first index with `EncodeValueAsc(bounds[i]) >= enc_v`, `hi_idx` = first index with `EncodeValueAsc(bounds[i]) > enc_v`.
   - Exact cases (guaranteed `HistCdf(x1, inc1) <= HistCdf(x2, inc2)` for all `(x1, inc1) <= (x2, inc2)`!):
     - If `lo_idx == 0 && hi_idx == 0` (`val < bounds[0]`): return `0.0`.
     - If `lo_idx == bounds.size()` (`val > bounds[B]`): return `1.0`.
     - If `lo_idx < hi_idx` (`val` equals `bounds[lo_idx .. hi_idx - 1]`):
       - If `hi_idx == bounds.size()` and `inclusive`: return `1.0`.
       - If `inclusive`: return `static_cast<double>(hi_idx - 1) / static_cast<double>(B)`.
       - If `!inclusive`: return `static_cast<double>(lo_idx) / static_cast<double>(B)`.
     - Else (`val` falls strictly inside bucket `k = lo_idx - 1`, where `bounds[k] < val < bounds[k + 1]`):
       - Compute intra-bucket interpolation `t in [0.0, 1.0]`:
         - If `NumericLikeToDouble` succeeds on `bounds[k]`, `bounds[k+1]`, `val`, AND `std::isfinite(lo_d) && std::isfinite(hi_d) && std::isfinite(val_d) && std::isfinite(hi_d - lo_d) && hi_d > lo_d`:
           `t = std::clamp((val_d - lo_d) / (hi_d - lo_d), 0.0, 1.0)`.
         - Else for `TEXT` / `BYTEA` / `UUID`: strip common byte prefix of `enc(bounds[k])`, `enc(bounds[k+1])`, `enc(val)`, decode up to 8 big-endian bytes into `uint64_t` and interpolate `t = (v_u64 - lo_u64) / (hi_u64 - lo_u64)` (when `hi_u64 > lo_u64`).
         - Else `t = 0.5`.
       - Return `(static_cast<double>(k) + t) / static_cast<double>(B)`.
   - **Never add `point_frac` inside `HistCdf`!**
4. **Interval Range Selectivity `EstimateColumnRangeSelectivity(cs, col_type, low, low_inc, high, high_inc, table_rows)`**:
   - Upgrade `ColumnIntervalAccum` from `double` to `std::optional<Value>` (coerced to `col_type`), unlocking accurate range selectivity for **ALL 13 types** (including `TEXT`, `UUID`, `BYTEA`, `NUMERIC`, `TIMESTAMPTZ`, `INTERVAL`).
   - Contradictory interval (`low > high`, or `low == high && (!low_inc || !high_inc)`) → `0.0`.
   - Single-point closed interval (`low == high && low_inc && high_inc`) → delegate directly to `EstimateColumnEqualitySelectivity(...)`!
   - General interval:
     - `mcv_sel = sum(e.freq for e in cs.mcv satisfying [low, high])`.
     - `rem_mass = max(0.0, (1.0 - cs.null_frac) - sum_mcv)`.
     - If `rem_mass > 1e-12 && cs.histogram_bounds.size() >= 2`:
       - `cdf_lo = low.has_value() ? HistCdf(bounds, *low, !low_inc) : 0.0`.
       - `cdf_hi = high.has_value() ? HistCdf(bounds, *high, high_inc) : 1.0`.
       - `double hist_frac = std::clamp(cdf_hi - cdf_lo, 0.0, 1.0);`
       - Apply closed-endpoint floor **outside** `HistCdf` ONLY when `hist_frac == 0.0` AND an inclusive endpoint lies inside `[bounds.front(), bounds.back()]`: `hist_frac = min(1.0, 1.0 / rem_ndv)` (so `col <= min_bound` or `col >= max_bound` never falsely collapses to `0.0`).
       - `hist_sel = rem_mass * hist_frac`.
     - Else if `rem_mass > 1e-12`: fall back to legacy `[min_val, max_val]` linear `EstimateRangeFraction` scaled by `rem_mass / max(1e-12, 1.0 - cs.null_frac)`.
     - Return `std::clamp(mcv_sel + hist_sel, 0.0, 1.0 - cs.null_frac)`.
5. **`EstimateSingleRangeSelectivity` Integration** (fixes P0-2):
   - Update `EstimateSingleRangeSelectivity` (`cost_model.cpp:440–520`) so index `eq_prefix_exprs` call `EstimateColumnEqualitySelectivity` and index `range_low`/`range_high` call `EstimateColumnRangeSelectivity`. This ensures `IndexSelection` and `INLJ` cost skewed predicates accurately (e.g. `SeqScan` for 90%-MCV `'hot'`, `IndexScan` for rare `'cold_42'`).
6. **Equi-Join Selectivity (`EstimateEquiJoinPairSelectivity`, PG `eqjoinsel`)**:
   - Check `ColumnStatSource::pinned_constant` first: if BOTH sides carry `pinned_constant`:
     - Compare coerced canonical values: return `1.0` if equal, `0.0` if unequal! (Fixes P0-6: avoids both selectivity double-counting when EC pushed `C` to both sides AND bogus `1.0` on mismatched constants!)
   - When both `l_cs` and `r_cs` exist and at least one has non-empty `mcv`:
     - Only match MCVs when column types match (or can be losslessly cast to a common supertype via `Value::CastTo`; otherwise fall back to uniform `((1 - l_nf) * (1 - r_nf)) / max_ndv`).
     - Compute `matched_mcv_sel + cross_lr + cross_rl + non_mcv_term` with safe guards when `rem_mass <= 1e-12` or `rem_ndv == 0`.
7. **Startup vs Total Cost & `Limit` Discounting (`CostEstimate`)**:
   - Add `double startup_cost = 0.0;` to `CostEstimate` (keeping `cost` as total cost so `EXPLAIN` output format `(cost=X rows=Y)` stays unchanged!).
   - Set `startup_cost` consistently across ALL operators (both logical & physical):
     - `SeqScan`, `Values`, `VirtualScan`, `TableFunc`: `startup_cost = 0.0`.
     - `IndexScan`: `startup_cost = 2.0 * seeks`.
     - `Filter`, `Projection`, `LockRows`: `startup_cost = child.startup_cost`.
     - `Sort`, `HashAgg`, `Distinct`: `startup_cost = total_cost` (full pipeline blockers!).
     - `HashJoin`: `startup_cost = build.cost + build_rows * 1.5 + probe.startup_cost` (build phase blocks before first output row; `build_outer` `LEFT`/`FULL` blocks all probe rows too so `startup_cost = total_cost`).
     - `NestedLoopJoin`: `startup_cost = right.cost + left.startup_cost` (`right_outer` `RIGHT`/`FULL` blocks all rows so `startup_cost = total_cost`).
     - `IndexNestedLoopJoin`: `startup_cost = outer.startup_cost`.
     - `Limit(limit, offset)` with constant `limit >= 0` (and absent or constant `offset >= 0`):
       - `fetch = min(child.rows, static_cast<double>(offset + limit))`, `frac = (child.rows > 0.0) ? clamp(fetch / child.rows, 0.0, 1.0) : 0.0`.
       - `startup_cost = child.startup_cost + (child.cost - child.startup_cost) * ((child.rows > 0.0) ? clamp(static_cast<double>(offset) / child.rows, 0.0, 1.0) : 0.0)`.
       - `cost = child.startup_cost + (child.cost - child.startup_cost) * frac`.

---

## 3. Component 2: `AUTO-ANALYZE` & Committed Mutation Tracking

### 3.1 Configuration & CLI (`src/common/config.hpp`, `src/server/cli_config.cpp`, `src/server/database.cpp`)
Add three knobs to `DbConfig`:
- `uint64_t auto_analyze_interval_ms = 0;` — **Library/embedded default is `0` (disabled)** so existing embedded unit/integration tests (e.g. `P23PlanCacheTest` asserting `cache_invalidations == 0` after 50 inserts) remain 100% deterministic! In **`ParseServerConfig` (`src/server/cli_config.cpp`)**, the live `rocksql-server` CLI default is **`5000` ms** (`--auto-analyze-interval-ms`, range `[0, 3600000]`, env `ROCKSQL_AUTO_ANALYZE_INTERVAL_MS`).
- `uint64_t auto_analyze_threshold = 50;` (`--auto-analyze-threshold`, range `[1, 100000000]`).
- `double auto_analyze_scale_factor = 0.1;` (`--auto-analyze-scale-factor`, range `[0.0, 10.0]`).

### 3.2 Committed Table Mutation Tracking (`src/catalog/catalog.{hpp,cpp}`, `src/txn/txn_manager.{hpp,cpp}`)
1. Inside `Catalog`, guarded by a dedicated leaf mutex `mutation_mu_` (NEVER held simultaneously with `cache_mu_` or any `TxnManager` lock):
   - `struct TableMutationCounter { uint64_t total_modifications = 0; uint64_t analyzed_at_modifications = 0; };`
   - `Catalog::RecordCommittedTableMutations(const std::unordered_map<uint32_t, uint64_t>& counts)` — increments `total_modifications`.
   - `Catalog::SnapshotTableModificationCount(uint32_t table_id) -> uint64_t` — captured right BEFORE `AnalyzeSingleTable` starts so commits landing concurrently during `ANALYZE` are never lost.
   - `Catalog::UpdateTableStats(const TableStats& stats, std::optional<uint64_t> analyzed_at_mods = std::nullopt)` — updates `cf_meta`, `stats_by_table_id_`, bumps `stats_versions_[tid]`, and advances `analyzed_at_modifications` to `max(analyzed_at_modifications, observed)`.
   - `Catalog::ResetTableMutations(uint32_t table_id)` — resets both counters to `0` on `TRUNCATE` (`cleared_stats_table_ids`) so truncating a table does NOT trigger a pointless background `ANALYZE` on 0 rows!
   - `Catalog::EraseTableMutations(uint32_t table_id)` — erases dropped table entries on `DROP TABLE` (`dropped_table_ids`).
   - `Catalog::GetTablesDueForAutoAnalyze(uint64_t threshold, double scale_factor) -> std::vector<uint32_t>` — copies pending `(table_id, changes)` under `mutation_mu_`, releases `mutation_mu_`, then checks `tables_by_id_` & `stats_by_table_id_` under shared `cache_mu_`. A table is due iff `changes > 0 && changes >= threshold + floor(scale_factor * baseline_rows)`.
2. Hook into `TxnManager` (`src/txn/txn_manager.{hpp,cpp}`):
   - Add `using PostCommitMutationCallback = std::function<void(const std::unordered_map<uint32_t, uint64_t>&)>;` registered by `Database::Open`.
   - Inside **both** `ExecuteDmlGroupBatch` (`txn_manager.cpp:646–957`, including spilled `force_solo` buffers via `write_buffer_.ForEachCommittedWrite`) and `ExecuteBarrierDdlCommit` (`txn_manager.cpp:959–1238`, covering `CTAS` and `ALTER TABLE` rewrites):
     - Count ONLY table row logical keys: `key.size() >= 6 && static_cast<uint8_t>(key[0]) == KeyCodec::kTablePrefix && key[5] == '\0'` (strictly excluding `KeyCodec::kIndexPrefix (0x02)` so secondary indexes never inflate counts!).
     - In `ExecuteBarrierDdlCommit`: skip counting tables in `plan.cleared_stats_table_ids` (`TRUNCATE`) or `plan.dropped_table_ids` (`DROP TABLE`); `Catalog::ApplyTxnOverlayCommit` calls `ResetTableMutations` / `EraseTableMutations` for those!
     - Invoke `post_commit_mutation_cb_` strictly **after** `WriteBatch` succeeds, `watermark_->Complete()`, `ApplyTxnOverlayCommit()` (for barrier commits), and `ReleaseOrHandoffLeader()` so group-commit latency is untouched and `mutation_mu_` is never nested under `commit_queue_mu_`!

### 3.3 Background Auto-Analyze Worker (`src/server/database.{hpp,cpp}`)
- Members declared AFTER `catalog_` and `gc_thread_`, stopped & joined in `~Database()` BEFORE `StopGcThread()` and subsystem teardown:
  - `std::mutex auto_analyze_cv_mu_;`, `std::condition_variable auto_analyze_cv_;`, `std::atomic<bool> auto_analyze_stop_{false};`
  - `std::mutex auto_analyze_run_mu_;` (serializes `RunAutoAnalyzeOnce()` with background loop)
  - `std::thread auto_analyze_thread_;`
- Public synchronous API for deterministic testing:
  - `struct AutoAnalyzeStats { uint32_t tables_checked = 0; uint32_t tables_analyzed = 0; uint32_t tables_skipped_locked = 0; };`
  - `Result<AutoAnalyzeStats> Database::RunAutoAnalyzeOnce();`
- Per-table execution steps (strictly respecting `catalog.hpp:39–46` lock order):
  1. Look up `table = catalog_->GetTableById(table_id)` (shared `cache_mu_` acquired and released). Skip if dropped or virtual/`pg_catalog`.
  2. Allocate a fresh lock owner via `txn_manager_->AllocateLockOwnerId()` wrapped in an RAII lock-owner release guard (`lock_manager->ReleaseAll(owner_id)` on scope exit).
  3. Acquire `RowLockMode::SHARE` with `LockWaitPolicy::NOWAIT` in canonical order (`LockManager::EncodeSchemaMdlKey(table->schema_name)` with `LockResourceKind::OBJECT`, THEN `LockManager::EncodeTableMdlKey(table->schema_name, table->table_name)` with `LockResourceKind::RELATION`) — NEVER holding `Catalog::cache_mu_`!
     - If either returns `SqlState::LOCK_NOT_AVAILABLE` (`55P03`), increment `tables_skipped_locked` and skip immediately (zero blocking of user DDL!).
  4. Re-verify `table = catalog_->GetTableById(table_id)` under MDL (handles concurrent `DROP TABLE` / `ALTER TABLE` before MDL acquisition).
  5. Open `READ_ONLY` `REPEATABLE_READ` `Transaction` (`txn_manager_->Begin(IsolationLevel::REPEATABLE_READ, AccessMode::READ_ONLY, /*deferrable=*/false, /*session_pid=*/0, owner_id)`).
  6. Snapshot `observed_mods = catalog_->SnapshotTableModificationCount(table_id)`.
  7. Run `AnalyzeSingleTable(*txn, *table, /*exec_ctx=*/nullptr, &auto_analyze_stop_)`.
  8. On success, call `catalog_->UpdateTableStats(stats, observed_mods)` (bumping `stats_versions_[table_id]` to invalidate prepared Plan Caches).
  9. Abort/commit the read-only `txn` and release MDL.

---

## 4. Component 3: Null-Rejection Analysis, Outer Join Simplification & Equivalence Classes

### 4.1 Upgraded 8-Pass Logical Optimizer Pipeline (`src/optimizer/optimizer.cpp`)
```
1. constant_folding          — fold literals, 3VL simplification, WHERE FALSE pruning
2. subquery_decorrelation    — lower IN / EXISTS / NOT EXISTS into SEMI / ANTI joins
3. outer_join_simplification — [NEW] sound 3VL null-rejection downgrading FULL/LEFT/RIGHT joins
4. predicate_pushdown        — push WHERE/ON conjuncts through projections, subqueries, joins
5. equivalence_classes       — [NEW] scope-isolated Union-Find EC closure: derive constant filters
                               & safe outer/semi/anti one-way constants, push derived filters
6. join_reordering           — Selinger DP / greedy with EC-deduplicated canonical join edges
7. index_selection           — PK / unique / secondary multi-range & INLJ (MCV + histogram costed)
8. column_pruning            — top-down binding pruning & covering-index finalization
```

### 4.2 Sound 3VL Null-Rejection & Outer Join Simplification (`src/optimizer/outer_join_simplify.{hpp,cpp}`)

1. **Strictness Metadata on `ScalarFunction` (`src/function/scalar_function.hpp`)**:
   - Add `bool is_strict = false;` to `ScalarFunction` (**default `false` — allowlist only!**).
   - Mark provably NULL-propagating pure SQL built-ins `is_strict = true` (e.g. `abs`, `ceil`, `floor`, `round`, `length`, `char_length`, `octet_length`, `lower`, `upper`, `btrim`, `ltrim`, `rtrim`, `substr`, `substring`, `replace`, `strpos`, `left`, `right`, `reverse`, `md5`, `date_part`, `extract`, `date_trunc`, `jsonb_typeof`, `jsonb_array_length`, etc.).
   - Explicitly keep `is_strict = false` on ALL non-strict functions (`__array_op_all`, `__array_op_any`, `concat`, `concat_ws`, `coalesce`, `nullif`, `greatest`, `least`, `format_type`, `jsonb_build_object`, `jsonb_build_array`, etc.)!

2. **Two Exact Recursive 3VL Predicates Over Actual `BoundExprKind` AST**:
   - **`IsGuaranteedNullWhenNull(const BoundExpr& expr, const std::unordered_set<ColumnBinding>& target_bindings)`** — returns `true` ONLY when setting every column in `target_bindings` to `SQL NULL` forces `expr` to evaluate strictly to `SQL NULL` (never `TRUE` and never `FALSE`):
     - `BoundExprKind::COLUMN_REF`: `target_bindings.contains(col.binding)`.
     - `BoundExprKind::CAST`: `IsGuaranteedNullWhenNull(*cast.child)`.
     - `BoundExprKind::UNARY`: `IsGuaranteedNullWhenNull(*unary.operand)`.
     - `BoundExprKind::BINARY`: `bin.op != BinaryOp::IS_DISTINCT_FROM && bin.op != BinaryOp::IS_NOT_DISTINCT_FROM && (IsGuaranteedNullWhenNull(*bin.left) || IsGuaranteedNullWhenNull(*bin.right))`.
     - `BoundExprKind::SCALAR_FUNC`: `func.func != nullptr && func.func->is_strict` AND at least one argument satisfies `IsGuaranteedNullWhenNull(*arg)`.
     - All other kinds (`CONSTANT`, `PARAM`, `OUTER_COLUMN_REF`, `BOOL`, `NULL_TEST`, `CASE`, `COALESCE`, `AGGREGATE`, `SUBQUERY`): `false`!
   - **`RejectsNulls(const BoundExpr& expr, const std::unordered_set<ColumnBinding>& target_bindings)`** — returns `true` ONLY when setting every column in `target_bindings` to `SQL NULL` guarantees `expr` evaluates to `SQL NULL` or `FALSE` (NEVER `TRUE`):
     - `BoundExprKind::BOOL`:
       - `BoolOp::AND`: `any_of(args, RejectsNulls)`.
       - `BoolOp::OR`: `!args.empty() && all_of(args, RejectsNulls)`.
       - `BoolOp::NOT`: `IsGuaranteedNullWhenNull(*args[0])` OR (`args[0]->kind == BoundExprKind::NULL_TEST` with `op == NullTestOp::IS_NULL` and `IsGuaranteedNullWhenNull(*nt.child)` — handles `NOT (b.x IS NULL)`!).
     - `BoundExprKind::NULL_TEST`: `op == NullTestOp::IS_NOT_NULL && IsGuaranteedNullWhenNull(*child)` (for `IS_NULL`, strictly `false`).
     - All other kinds: `IsGuaranteedNullWhenNull(expr, target_bindings)`.
     *(Note: Because RockSQL's parser desugars `BETWEEN` -> `AND`, `NOT BETWEEN` -> `OR`, `IN` -> `OR` of `EQ`, `NOT IN` -> `AND` of `NEQ`, and `NULLIF` -> `CASE`, this compact 2-function formulation automatically handles every single SQL construct with 100% 3VL soundness — e.g. `b.x IN (1, 2)` -> `b.x = 1 OR b.x = 2` rejects NULLs; `1 IN (b.x, 1)` -> `1 = b.x OR 1 = 1` does NOT reject NULLs; `NOT (5 BETWEEN b.x AND 3)` -> `5 < b.x OR 5 > 3` does NOT reject NULLs; `(b.x = 1) IS DISTINCT FROM TRUE` does NOT reject NULLs!)*

3. **Top-Down Cascading Simplification Walk**:
   - Maintain a **read-only** vector of cloned null-rejection context predicates `above_preds` (NEVER attached as physical filters onto children!).
   - At `LogicalFilter`: append flattened AND conjuncts of `filter->predicate` to `above_preds`.
   - At `LogicalProjection`: build full `proj_map` (`proj_binding -> proj_expr`, matching `predicate_pushdown.cpp:217–246`) and rewrite `above_preds` via `SubstituteColumnBindings(pred->Clone(), proj_map)` (dropping any predicate referencing a non-deterministic/volatile or aggregate/subquery expression) so BOTH `b.x + 1 > 0` (`true`) and `COALESCE(b.x, 0) > 0` (`false`) are analyzed accurately!
   - At `LogicalSubquery`: map through subquery output bindings when free of `LIMIT`/`AGGREGATE`/`DISTINCT`/`UNION`/`LOCK_ROWS`.
   - At `LogicalJoin`:
     - Check `rejects_left` / `rejects_right` against `above_preds`.
     - Downgrade: `LEFT + rejects_right -> INNER`; `RIGHT + rejects_left -> INNER`; `FULL + both -> INNER`; `FULL + rejects_right -> LEFT`; `FULL + rejects_left -> RIGHT`.
     - Propagate read-only null-rejection context downward for cascading:
       - Resulting `INNER`/`CROSS`: pass `above_preds + on_conjuncts` to both children.
       - Resulting `LEFT`: pass `left`-only `above_preds` to `children[0]`; pass `on_conjuncts` as read-only null-rejection context to `children[1]` (an inner outer join inside `R` whose NULL-padded rows fail the outer `LEFT JOIN`'s `ON` clause contributes zero matches and can safely simplify!).
       - Resulting `RIGHT`: symmetric mirror (`right`-only `above_preds` to `children[1]`; `on_conjuncts` to `children[0]`).
       - Resulting `SEMI`/`ANTI`: pass `left`-only `above_preds` to `children[0]`; pass `on_conjuncts` to `children[1]`.
       - Resulting `FULL`: pass empty context to both children.

### 4.3 Equivalence Classes (`src/optimizer/equivalence_class.{hpp,cpp}`) & EC-Aware Join Ordering (`src/optimizer/join_order.cpp`)

1. **Reusable `EquivalenceClassSet` (`src/optimizer/equivalence_class.hpp`)**:
   - Union-Find over `ColumnBinding` nodes, tracking exact `LogicalType member_type`, `std::vector<ColumnBinding> members`, `std::vector<Value> constants` (deduplicated via `KeyCodec::EncodeValueAsc`), and `bool has_contradiction`.
   - **Strict Type-Identity Rule**:
     - Only merge direct `BoundColumnRefExpr == BoundColumnRefExpr` where **`a.return_type == b.return_type`** (exact `id`, `precision`, `scale` — NEVER strip `BoundCastExpr` across mismatched types so `LowerJoinNode`'s HashJoin `return_type == return_type` invariant is preserved and timezone-dependent `TIMESTAMPTZ` casts are never conflated!).
     - Only attach direct `BoundColumnRefExpr == BoundConstantExpr` (or flipped) where `!const.value.IsNull()` AND `col.return_type == const.return_type`.
     - Never rewrite `SELECT` projection target lists (preserving `'-0'::float8::text` vs `'0'`).
2. **Scope Isolation & Contradiction Safety**:
   - Maximal contiguous `Filter` + `INNER`/`CROSS` `LogicalJoin` regions form one EC scope.
   - **Root `INNER`/`WHERE` scope contradiction** (`a.x = 1 AND a.x = b.x AND b.x = 2`): replace the contradicting subtree with an empty `LogicalValues(schema, {}, AllocateTableIndex(), bindings)` (verified safe beneath `LogicalAggregate`, `LogicalLockRows`, `LogicalUnion`, `LogicalSubquery`, and outer-join children).
   - **Derived constant filters**: for every class with constant `C`, attach `col = C` to every member column's owning leaf relation that does not already have an equivalent `col = C` filter, then run `PushDownPredicatesInPlan` on the scope so derived filters land right above `LogicalGet` for `IndexSelection`.
   - **Safe One-Way Outer / Semi / Anti Constant Propagation**:
     - At `LEFT JOIN (L, R) ON cond`, `SEMI JOIN (L, R) ON cond`, or `ANTI JOIN (L, R) ON cond`:
       - Build a read-only local view of constants guaranteed on `L` (from outer `WHERE`/preserved-side filters OR from `cond` itself ONLY for matching rows) and equalities `l_col = r_col` (same type) in `cond`.
       - Derive `r_col = C` and push into `R` (never push `ON` constants back into `L`!).
       - Symmetric mirror for `RIGHT JOIN (L, R) ON cond` (push derived `l_col = C` into `L`).
       - **Contradiction inside `ON` of `LEFT` / `RIGHT` / `ANTI` / `SEMI`**: NEVER replace the join itself with empty `LogicalValues`! Replace only `join->condition` with `BoundConstantExpr(false)` (preserving all unmatched preserved-side rows for `LEFT`/`RIGHT`/`ANTI`!).
3. **EC-Aware Join Ordering (`src/optimizer/join_order.cpp`)**:
   - Build an `EquivalenceClassSet` over the region's `INNER` direct-column equi-join edges (`col_a = col_b`, exact same `LogicalType`), keeping all non-EC edges (`a.x + 1 = b.y`, `CAST(a.x AS INT8) = b.y`, residuals) in a separate `non_ec_edges` list verbatim!
   - When DP (`n <= 8`) or greedy (`n > 8`) evaluates a split `(left_mask, right_mask)`:
     - Collect all `non_ec_edges` newly spanned by `(left_mask, right_mask)`.
     - For each EC that has `>= 1` member in `left_mask` AND `>= 1` member in `right_mask`, select **exactly ONE** canonical `col_l = col_r` edge (preferring an original edge if one already connects `left_mask` and `right_mask`, or synthesizing one cleanly if derived transitively, e.g. `a.k = c.k` from `a.k = b.k AND b.k = c.k`!).
     - Zero selectivity squaring in `CostModel` and zero redundant hash-join key columns at runtime!
4. **Constant-Pinned Column Tracking in `CostModel`**:
   - Add `std::optional<Value> pinned_constant;` to `ColumnStatSource`.
   - Populate `pinned_constant` when a `LogicalFilter` / `PhysicalFilter` / `IndexScan` pins a column via `col = <non-null constant>`.
   - In `EstimateEquiJoinPairSelectivity`, if both `l_col` and `r_col` carry `pinned_constant`, return `1.0` when equal and `0.0` when unequal!

---

## 5. Builder Design Review Invariants Checklist (All P0/P1/P2 Addressed)

1. **P0-1**: `HistCdf` is strictly monotonic (no `point_frac` inside `HistCdf`); `[x, x]` delegates to equality selectivity; closed-endpoint floor applies outside `HistCdf`.
2. **P0-2**: `EstimateSingleRangeSelectivity` calls the unified MCV + Histogram equality/range estimators so `IndexSelection` & `INLJ` cost skewed predicates identically to `LogicalFilter`.
3. **P0-3**: `CoerceConstantToColumnTypeForStats` prevents cross-type / cross-scale `KeyCodec::EncodeValueAsc` corruption; EC merges strictly identical `LogicalType` direct `BoundColumnRefExpr`s to preserve `HashJoin` eligibility.
4. **P0-4**: Binary-safe `{"hex": ...}` JSON encoding for non-UTF-8/NUL `TEXT`, `NUMERIC(p,s)` validation, and graceful warn-and-skip degradation in `Catalog::Load`.
5. **P0-5**: Null-rejection targets real `BoundExprKind` AST (`BoundBoolExpr`, `BoundNullTestExpr`, `BoundCaseExpr`, `BoundCoalesceExpr`), uses default-`false` `ScalarFunction::is_strict` allowlist, separates `IsGuaranteedNullWhenNull` vs `RejectsNulls`, substitutes full `proj_map` through `LogicalProjection`, and keeps `above_preds` strictly read-only.
6. **P0-6**: `ColumnStatSource::pinned_constant` stores `std::optional<Value>` (not `bool`); `ON`-clause contradictions on `LEFT`/`RIGHT`/`ANTI`/`SEMI` emit `ON FALSE` (never empty `LogicalValues`); `join_order.cpp` emits exactly one canonical EC edge per split while preserving non-EC edges verbatim.
7. **P0-7**: `DbConfig::auto_analyze_interval_ms` defaults to `0` (keeping embedded tests deterministic) while `rocksql-server` CLI (`src/server/cli_config.cpp`) defaults to `5000` ms.
8. **P1-1..P1-5**: Exact `TxnManager` hooks (`ExecuteDmlGroupBatch`, `ExecuteBarrierDdlCommit`, `ForEachCommittedWrite`, `KeyCodec::kTablePrefix` only, post-leader-handoff & post-overlay-apply, `TRUNCATE`/`DROP` reset/erase), exact `LockManager` `NOWAIT` `SHARE` MDL (`SCHEMA` then `TABLE`, outside `Catalog::cache_mu_`), `std::isfinite` guards on `HistCdf` float subtraction, full per-operator `startup_cost` split, and zero-MCV behavior on all-unique columns.

---

## 6. Verification Plan

1. **Unit Tests (`tests/unit/p3_2a_cbo_stats_ec_test.cpp` + `tests/unit/logging_cli_test.cpp`)**:
   - `ColumnStats` JSON round-trip with `mcv` + `histogram_bounds` across all 13 `TypeId`s + non-UTF-8/NUL `TEXT` + legacy JSON compatibility + graceful `Catalog::Load` recovery on stale/corrupt stats.
   - `CostModel` MCV equality, cross-type `INT4 = 5000000000` / `INT4 < 3.5` coercion, strictly monotonic `HistCdf` (including duplicate plateau bounds, `TEXT` byte-prefix interpolation, `FLOAT8` `Inf`/`NaN`), skewed `eqjoinsel`, `EstimateSingleRangeSelectivity`, `pinned_constant` equal vs unequal, and `Limit` startup/total cost discounting.
   - `IsGuaranteedNullWhenNull` & `RejectsNulls` exhaustive 3VL truth-table (`=`, `<>`, `IS NOT NULL`, `IS NULL`, `NOT (x IS NULL)`, `IS DISTINCT FROM`, `AND`, `OR`, `BETWEEN`, `NOT BETWEEN`, `IN`, `NOT IN`, `= ALL(ARRAY[])`, `COALESCE`, `NULLIF`, `CONCAT`, `CONCAT_WS`, `GREATEST`, `CASE`, strict built-ins).
   - `EquivalenceClassSet` union-find, constant propagation, type/scale isolation, and contradiction detection.
   - CLI parsing tests in `logging_cli_test.cpp` for `--auto-analyze-interval-ms` (default 5000), `--auto-analyze-threshold`, `--auto-analyze-scale-factor`.
2. **Integration Tests (`tests/integration/p3_2a_cbo_auto_analyze_test.cpp`)**:
   - Skewed table MCV/Histogram plan flip (`WHERE status = 'hot'` -> `SeqScan`, `WHERE status = 'cold_42'` -> `IndexScan`), skewed `TEXT` range selectivity, skewed join build/probe flip, and restart durability of persisted MCV + histograms.
   - `AUTO-ANALYZE`: threshold + scale factor math via `Database::RunAutoAnalyzeOnce()`, rollback/savepoint non-counting, `TRUNCATE` reset, `DROP TABLE` cleanup, `NOWAIT` `SHARE` MDL skipping locked tables without blocking DDL, live background thread auto-populating stats + invalidating prepared Plan Cache, clean `~Database()` shutdown.
   - Outer Join simplification (`LEFT`/`RIGHT`/`FULL` -> `INNER`/`LEFT`/`RIGHT`, stacked cascading, view/`Projection` pass-through, plus all negative 3VL non-simplification cases).
   - Equivalence Classes: transitive constant pushdown across 3-table join (all 3 using `IndexScan` + non-squaring cardinality), chain join `A-B-C` DP reordering via derived `a.k = c.k`, one-way `LEFT`/`RIGHT`/`SEMI`/`ANTI` constant propagation into inner side, `ON`-clause contradiction preserving unmatched `LEFT`/`ANTI` rows, and `WHERE`-scope contradiction returning 0 rows (and `COUNT(*) = 0` for ungrouped aggregate).
3. **Live TCP E2E Test (`tests/e2e/test_p3_2a_cbo_auto_analyze.py`)**:
   - Live `rocksql-server` with `--auto-analyze-interval-ms 100 --auto-analyze-threshold 50`: insert skewed rows, verify background `AUTO-ANALYZE` updates `pg_class.reltuples` and flips `EXPLAIN` plan (`SeqScan` vs `IndexScan`), and verify Outer Join simplification + EC transitive index scan over live `psycopg`.
