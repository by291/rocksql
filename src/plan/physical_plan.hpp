#pragma once

// =============================================================================
// plan/physical_plan.hpp — Physical Execution Plan Tree & Telemetry
// =============================================================================
//
// Lowered 1:1 from an optimized `LogicalPlanNode` tree by
// `Planner::CreatePhysicalPlan`. Consumed by `PipelineBuilder` / `Session` to
// construct push-based vectorized execution pipelines and by `Planner::FormatExplain`.
// =============================================================================

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "catalog/pg_catalog_virtual.hpp"
#include "common/base/expr_enums.hpp"
#include "common/base/index_enums.hpp"
#include "function/table_function.hpp"
#include "plan/physical_expr.hpp"
#include "plan/plan_types.hpp"
#include "text/trigram_dnf.hpp"

namespace rocksql {

namespace jsonpath {
class CompiledJsonPath;
}  // namespace jsonpath

struct PhysicalPlanNode;

// Per-operator runtime execution telemetry collected by `PipelineExecutor`
// when `collect_telemetry == true` (`EXPLAIN ANALYZE`) and formatted by
// `Planner::FormatExplain`.
//
// `loops` counts how many times the operator's owning plan tree was invoked
// (`1` for top-level operators, `0` for unexecuted/short-circuited subplans,
// `N` for correlated subplans executed across `N` outer rows).
// Bitmask of Stage-Boundary AQE adaptive actions recorded on an
// operator during `EXPLAIN ANALYZE` execution.
enum class AqeActionFlags : uint8_t {
  NONE = 0,
  EMPTY_BUILD_SKIP = 1u << 0,
  INLJ_TO_HASHJOIN = 1u << 1,
  DOP_ADJUSTED = 1u << 2,
};

struct OperatorTelemetry {
  const PhysicalPlanNode* plan_node = nullptr;
  uint64_t actual_rows = 0;
  double elapsed_ms = 0.0;
  uint64_t loops = 0;
  uint64_t peak_memory_bytes = 0;
  uint64_t spilled_bytes = 0;
  uint64_t spilled_uncompressed_bytes = 0;
  uint32_t spill_runs = 0;
  uint32_t workers_used = 0;
  uint64_t rf_filtered_rows = 0;
  uint8_t aqe_flags = 0;

  // Fine-grained execution profiling (`EXPLAIN (ANALYZE, BUFFERS)`).
  double io_wait_ms = 0.0;          // RocksDB block read I/O wall time (ms)
  double lock_wait_ms = 0.0;        // Row-lock acquisition wait time (ms)
  uint64_t multiget_calls = 0;      // Transaction::MultiGet batch calls
  uint64_t multiget_keys = 0;       // Total keys fetched via MultiGet
  uint64_t block_cache_hits = 0;    // RocksDB PerfContext block_cache_hit_count
  uint64_t block_cache_misses = 0;  // RocksDB PerfContext block_read_count
  uint64_t storage_bytes_read = 0;  // Logical KV bytes (get + multiget + iter)
  uint64_t toast_fetches = 0;       // External cf_blob values fetched
  uint64_t toast_bytes_read = 0;    // Stored cf_blob payload bytes read

  // Native PAX columnar scan telemetry (`EXPLAIN (ANALYZE, BUFFERS)`).
  uint64_t segments_pruned = 0;
  uint64_t row_groups_total = 0;
  uint64_t row_groups_pruned_zonemap = 0;
  uint64_t row_groups_pruned_rf = 0;
  uint64_t mini_blocks_skipped_late_mat = 0;
  uint64_t delta_rows_merged = 0;
  uint64_t patch_rows_merged = 0;
  uint64_t stage_rows_scanned = 0;
  uint64_t cold_tombstones_applied = 0;
  uint64_t pax_bytes_read = 0;
  bool fell_back_to_row_store = false;

  // Native HNSW vector index scan telemetry (`EXPLAIN (ANALYZE, BUFFERS)`).
  uint64_t vector_hnsw_visited = 0;
  uint64_t vector_delta_scanned = 0;
  uint64_t vector_mvcc_filtered = 0;
  uint64_t vector_filter_rejected = 0;
  bool vector_fallback_exact = false;

  // Native BM25 full-text index scan telemetry (`EXPLAIN (ANALYZE, BUFFERS)`).
  uint64_t bm25_blocks_visited = 0;
  uint64_t bm25_blocks_skipped = 0;
  uint64_t bm25_docs_scored = 0;
  uint64_t bm25_delta_scanned = 0;
  uint64_t bm25_mvcc_filtered = 0;
  uint64_t bm25_filter_rejected = 0;
  bool bm25_fallback_exact = false;

  // Inline transactional GIN inverted index scan telemetry (`EXPLAIN ANALYZE`).
  uint64_t gin_seeks = 0;
  uint64_t gin_postings = 0;
  uint64_t gin_candidates = 0;
  uint64_t gin_recheck_filtered = 0;
  bool gin_fallback_exact = false;

  // Native STR-Tree spatial index scan & `SPATIAL_JOIN` telemetry
  // (`EXPLAIN (ANALYZE, BUFFERS)`).
  uint64_t spatial_rtree_nodes_visited = 0;
  uint64_t spatial_bbox_candidates = 0;
  uint64_t spatial_delta_scanned = 0;
  uint64_t spatial_mvcc_filtered = 0;
  uint64_t spatial_refine_rejected = 0;
  uint64_t spatial_prepared_hits = 0;
  bool spatial_fallback_exact = false;

  // Declarative partition pruning telemetry (`PhysicalPartitionAppendNode`).
  uint32_t partitions_total = 0;
  uint32_t partitions_pruned_static = 0;
  uint32_t partitions_pruned_dynamic = 0;

  // Generic operator-specific note emitted in `EXPLAIN (ANALYZE, BUFFERS)`
  // (e.g., table-valued function counters via `TableFuncState::FormatTelemetry`).
  std::string custom_note;
};

// Discriminator for physical plan nodes.
enum class PhysicalPlanKind {
  SEQ_SCAN,
  VIRTUAL_SCAN,
  INDEX_SCAN,
  MULTI_INDEX_SCAN,
  VECTOR_INDEX_SCAN,
  BM25_INDEX_SCAN,
  TRIGRAM_INDEX_SCAN,
  GIN_INDEX_SCAN,
  SPATIAL_INDEX_SCAN,
  TABLE_FUNC,
  JSON_TABLE,
  VALUES,
  UNION,
  PARTITION_APPEND,
  SET_OP,
  CTE_ANCHOR,
  CTE_SCAN,
  RECURSIVE_UNION,
  WORK_TABLE_SCAN,
  FILTER,
  PROJECTION,
  HASH_JOIN,
  MERGE_JOIN,
  RANGE_JOIN,
  SPATIAL_JOIN,
  ASOF_JOIN,
  NESTED_LOOP_JOIN,
  INDEX_NESTED_LOOP_JOIN,
  DEPENDENT_JOIN,
  HASH_AGG,
  STREAM_AGG,
  GAPFILL,
  WINDOW,
  PARTITIONED_TOP_N,
  SORT,
  TOP_N,
  LIMIT,
  DISTINCT,
  SORTED_DISTINCT,
  LOCK_ROWS,
  INSERT,
  UPDATE,
  DELETE
};

// Base class for all physical plan nodes. Each node carries its output
// `schema`, ordered child physical plans, and CBO estimates (`estimated_rows`,
// `estimated_cost`).
struct PhysicalPlanNode {
  PhysicalPlanKind kind;
  std::vector<ColumnSchema> schema;
  std::vector<std::unique_ptr<PhysicalPlanNode>> children;
  double estimated_rows = 0.0;
  double estimated_cost = 0.0;
  double estimated_startup_cost = 0.0;
  // Cached bottom-up output row width in bytes populated by `AnnotateNodeCost`
  // (`0.0` when unset) so parent operators avoid `O(N^2)` subtree re-walks.
  double estimated_row_width_bytes = 0.0;

  PhysicalPlanNode(PhysicalPlanKind k, std::vector<ColumnSchema> out_schema)
      : kind(k), schema(std::move(out_schema)) {}
  virtual ~PhysicalPlanNode() = default;

  PhysicalPlanNode(const PhysicalPlanNode&) = delete;
  PhysicalPlanNode& operator=(const PhysicalPlanNode&) = delete;
  PhysicalPlanNode(PhysicalPlanNode&&) = delete;
  PhysicalPlanNode& operator=(PhysicalPlanNode&&) = delete;
};

// Static immutable descriptor attached to a `PhysicalHashJoinNode` instructing
// `HashJoinBuildSink` to populate a Runtime Filter (Exact IN-list / Dense
// Bitset / Blocked Bloom + Min/Max, or multi-column Composite Exact/Bloom)
// under `filter_id`.
struct RuntimeFilterBuildSpec {
  uint32_t filter_id = 0;
  size_t build_key_idx = 0;
  // Non-empty iff this is a multi-column composite RF (`>= 2` build key
  // indices, which may be non-contiguous in `PhysicalHashJoinNode::build_keys`).
  std::vector<size_t> build_key_indices;

  RuntimeFilterBuildSpec() = default;
  RuntimeFilterBuildSpec(uint32_t fid, size_t b_idx,
                         std::vector<size_t> b_indices = {})
      : filter_id(fid),
        build_key_idx(b_idx),
        build_key_indices(std::move(b_indices)) {}

  [[nodiscard]] bool IsComposite() const noexcept {
    return build_key_indices.size() >= 2;
  }
};

// Static immutable descriptor attached to a Probe-side `PhysicalSeqScanNode`,
// `PhysicalIndexScanNode`, or `PhysicalMultiIndexScanNode` instructing it to
// prune rows/ranges using `filter_id`.
struct RuntimeFilterProbeSpec {
  uint32_t filter_id = 0;
  uint32_t probe_col_idx = 0;
  uint32_t table_col_idx = 0;
  // Non-empty iff this is a multi-column composite RF (`>= 2` output/table
  // column indices aligned 1:1 with `RuntimeFilterBuildSpec::build_key_indices`).
  std::vector<uint32_t> probe_col_indices;
  std::vector<uint32_t> table_col_indices;

  RuntimeFilterProbeSpec() = default;
  RuntimeFilterProbeSpec(uint32_t fid, uint32_t p_col, uint32_t t_col,
                         std::vector<uint32_t> p_cols = {},
                         std::vector<uint32_t> t_cols = {})
      : filter_id(fid),
        probe_col_idx(p_col),
        table_col_idx(t_col),
        probe_col_indices(std::move(p_cols)),
        table_col_indices(std::move(t_cols)) {}

  [[nodiscard]] bool IsComposite() const noexcept {
    return probe_col_indices.size() >= 2;
  }
};

// Sequential table scan decoding only `projected_col_indices` from either the
// authoritative transactional RocksDB row store (`ROW_ROCKSDB`) or a per-table
// native PAX columnar replica (`COLUMNAR_PAX`) via `TableScanSession`.
struct PhysicalSeqScanNode : PhysicalPlanNode {
  std::shared_ptr<const TableCatalogEntry> table;
  std::vector<uint32_t> projected_col_indices;
  std::vector<RuntimeFilterProbeSpec> rf_probes;
  // Selected scan storage format (`ROW_ROCKSDB` vs `COLUMNAR_PAX`).
  StorageFormat scan_format = StorageFormat::ROW_ROCKSDB;
  // Optimizer-estimated fraction `[0.0, 1.0]` of columnar RowGroups pruned by
  // ZoneMaps for `COLUMNAR_PAX` scans.
  double estimated_zonemap_skip_ratio = 0.0;
  // True when an upstream consumer (`ORDER BY` sort-elimination, `StreamAgg`,
  // `MergeJoin`, `SortedDistinct`) relies on this scan's native PK ascending
  // order, preventing parallel morsel workers from scrambling row order.
  bool preserve_order = false;
  // Optional per-batch row cap (`0` = default `kStandardVectorSize`). Stamped
  // by `PhysicalOptimizer` when a small bounded `LIMIT`/`OFFSET` (`<= 16`)
  // sits directly over an unfiltered `SeqScan` with no `rf_probes`.
  size_t max_batch_rows = 0;
  // Optional per-table-column mask (`size() == table->columns.size()`) stamped
  // by `PhysicalDmlLowering` on `UPDATE` target scans: when
  // `skip_detoast_columns[c] != 0`, toasted cells in column `c` are skipped
  // with zero `cf_blob` I/O because `PhysicalUpdate` preserves their raw bytes
  // directly from `old_raw_row`.
  std::vector<uint8_t> skip_detoast_columns;

  PhysicalSeqScanNode(std::shared_ptr<const TableCatalogEntry> tbl,
                      std::vector<uint32_t> col_indices,
                      std::vector<ColumnSchema> out_schema,
                      StorageFormat format = StorageFormat::ROW_ROCKSDB)
      : PhysicalPlanNode(PhysicalPlanKind::SEQ_SCAN, std::move(out_schema)),
        table(std::move(tbl)),
        projected_col_indices(std::move(col_indices)),
        scan_format(format) {}
};

// Virtual `pg_catalog` metadata scan materializing only `projected_col_indices`.
struct PhysicalVirtualScanNode : PhysicalPlanNode {
  const VirtualTable* virtual_table = nullptr;
  std::string table_name;
  std::vector<uint32_t> projected_col_indices;

  PhysicalVirtualScanNode(const VirtualTable* vt, std::string tbl_name,
                          std::vector<uint32_t> col_indices,
                          std::vector<ColumnSchema> out_schema)
      : PhysicalPlanNode(PhysicalPlanKind::VIRTUAL_SCAN, std::move(out_schema)),
        virtual_table(vt),
        table_name(std::move(tbl_name)),
        projected_col_indices(std::move(col_indices)) {}
};

// Index-backed point lookup (`txn->Get`) or range scan (`txn->ScanRange`).
// When `spec.is_covering` is true on a secondary index scan, all projected
// columns are decoded directly from index `(key, val)` without base-row Get.
struct PhysicalIndexScanNode : PhysicalPlanNode {
  std::shared_ptr<const TableCatalogEntry> table;
  PhysicalIndexScanSpec spec;
  std::vector<uint32_t> projected_col_indices;
  std::vector<RuntimeFilterProbeSpec> rf_probes;
  // Optional per-batch row cap (`0` = default `kStandardVectorSize`). Set to
  // `1` by `Index-Only MIN/MAX` when no residual filter sits above the scan so
  // `PhysicalIndexScan` performs a true single-key seek + at most 1 row read.
  size_t max_batch_rows = 0;
  // True when a parent operator (`Sort` elision, `StreamAgg`, `SortedDistinct`,
  // `MergeJoin`, `Window`, or `Index-Only MIN/MAX`) relies on this scan's
  // native key order, disabling unordered multi-worker parallelization.
  bool preserve_order = false;
  // Optional per-table-column skip-detoast mask for zero-amplification
  // `UPDATE` target scans (see `PhysicalSeqScanNode::skip_detoast_columns`).
  std::vector<uint8_t> skip_detoast_columns;

  PhysicalIndexScanNode(std::shared_ptr<const TableCatalogEntry> tbl,
                        PhysicalIndexScanSpec scan_spec,
                        std::vector<uint32_t> col_indices,
                        std::vector<ColumnSchema> out_schema,
                        size_t batch_rows_hint = 0)
      : PhysicalPlanNode(PhysicalPlanKind::INDEX_SCAN, std::move(out_schema)),
        table(std::move(tbl)),
        spec(std::move(scan_spec)),
        projected_col_indices(std::move(col_indices)),
        max_batch_rows(batch_rows_hint) {}
};

// Multi-index PK-RID merge scan combining `2..8` index branches via sorted
// deduplicated PK union (`BITMAP_OR`) or intersection (`BITMAP_AND`), with
// `OperatorMemoryPool` `work_mem` fallback to full-width-filtered `SeqScan`.
struct PhysicalMultiIndexScanNode : PhysicalPlanNode {
  std::shared_ptr<const TableCatalogEntry> table;
  MultiIndexCombineOp combine_op = MultiIndexCombineOp::BITMAP_OR;
  std::vector<PhysicalIndexScanSpec> branches;
  std::vector<uint32_t> projected_col_indices;
  // Resolved against full base-table column slots `[0 .. table->columns - 1]`
  // (NOT `projected_col_indices`), used strictly on `work_mem` fallback.
  std::unique_ptr<PhysicalExpr> fallback_predicate;
  std::vector<RuntimeFilterProbeSpec> rf_probes;
  // Optional per-table-column skip-detoast mask for zero-amplification
  // `UPDATE` target scans (see `PhysicalSeqScanNode::skip_detoast_columns`).
  std::vector<uint8_t> skip_detoast_columns;

  PhysicalMultiIndexScanNode(
      std::shared_ptr<const TableCatalogEntry> tbl, MultiIndexCombineOp op,
      std::vector<PhysicalIndexScanSpec> scan_branches,
      std::vector<uint32_t> col_indices, std::vector<ColumnSchema> out_schema,
      std::unique_ptr<PhysicalExpr> fallback_pred = nullptr)
      : PhysicalPlanNode(PhysicalPlanKind::MULTI_INDEX_SCAN,
                         std::move(out_schema)),
        table(std::move(tbl)),
        combine_op(op),
        branches(std::move(scan_branches)),
        projected_col_indices(std::move(col_indices)),
        fallback_predicate(std::move(fallback_pred)) {}
};

// Top-K nearest-neighbor scan backed by a persistent multi-version HNSW vector
// index (`USING hnsw`), with bounded `ChangeStream` visibility catch-up,
// transactional RYOW overlay, iterative filtered graph expansion, exact SIMD
// reranking, and transparent exact-scan fallback on timeout/eviction or
// nullable-column exhaustion.
struct PhysicalVectorIndexScanNode : PhysicalPlanNode {
  std::shared_ptr<const TableCatalogEntry> table;
  IndexCatalogEntry index;
  uint32_t indexed_col_idx = 0;
  VectorDistanceMetric metric = VectorDistanceMetric::L2;
  uint16_t dim = 0;
  std::unique_ptr<PhysicalExpr> query_vec_expr;
  uint64_t limit = 0;
  uint64_t offset = 0;
  std::vector<uint32_t> projected_col_indices;
  // When true, the final column in `schema` is the exact `FLOAT8` distance
  // (`<->` / `<=>` / `<#>`) computed during verification/rerank so an
  // enclosing `Projection` can read it directly without redundant SIMD work.
  bool emit_distance_col = false;
  // Optional residual `WHERE` predicate resolved against full base-table
  // column slots `[0 .. table->columns.size() - 1]`.
  std::unique_ptr<PhysicalExpr> residual_filter;
  // True when `indexed_col_idx` is provably non-NULL for every matching row
  // (schema `NOT NULL` or null-rejecting `residual_filter`). When `false` and
  // HNSW finds fewer than `limit + offset` non-NULL rows, execution falls back
  // to exact scan so `NULL`-vector rows are preserved (`NULLS LAST`).
  bool col_is_not_null = false;
  // Estimated selectivity of `residual_filter` in `(0, 1]`.
  double filter_selectivity = 1.0;

  PhysicalVectorIndexScanNode(
      std::shared_ptr<const TableCatalogEntry> tbl, IndexCatalogEntry idx,
      uint32_t col_idx, VectorDistanceMetric dist_metric, uint16_t vec_dim,
      std::unique_ptr<PhysicalExpr> query_expr, uint64_t lim, uint64_t off,
      std::vector<uint32_t> col_indices, bool emit_dist,
      std::vector<ColumnSchema> out_schema,
      std::unique_ptr<PhysicalExpr> res_filter = nullptr, bool not_null = false,
      double filt_sel = 1.0)
      : PhysicalPlanNode(PhysicalPlanKind::VECTOR_INDEX_SCAN,
                         std::move(out_schema)),
        table(std::move(tbl)),
        index(std::move(idx)),
        indexed_col_idx(col_idx),
        metric(dist_metric),
        dim(vec_dim),
        query_vec_expr(std::move(query_expr)),
        limit(lim),
        offset(off),
        projected_col_indices(std::move(col_indices)),
        emit_distance_col(emit_dist),
        residual_filter(std::move(res_filter)),
        col_is_not_null(not_null),
        filter_selectivity(filt_sel) {}
};

// Native multi-version BM25/BM25F full-text inverted index scan (supporting
// both Top-K Block-Max WAND ranked queries and unordered `@@@` / `bm25_match`
// filter scans, with automatic exact fallback when evicted/resyncing or when
// `!require_match` requires zero-score padding).
struct PhysicalBm25IndexScanNode : PhysicalPlanNode {
  std::shared_ptr<const TableCatalogEntry> table;
  IndexCatalogEntry index;
  std::vector<uint32_t> indexed_col_indices;
  std::unique_ptr<PhysicalExpr> query_expr;
  bool ordered_by_score = true;
  // True iff non-matching rows are excluded (`!ordered_by_score` or an
  // equivalent `@@@`/`bm25_match` predicate was absorbed from `WHERE`).
  // When `false` (`ORDER BY bm25_score(...) DESC LIMIT K` without `WHERE`
  // match), fewer than `limit + offset` matching rows triggers exact fallback
  // so non-matching rows are padded with `0.0` / `NULL` identically to
  // `SeqScan + TopN`.
  bool require_match = true;
  uint64_t limit = 0;
  uint64_t offset = 0;
  std::vector<uint32_t> projected_col_indices;
  bool emit_score_col = false;
  std::unique_ptr<PhysicalExpr> residual_filter;
  double text_selectivity = 0.05;
  double filter_selectivity = 1.0;

  PhysicalBm25IndexScanNode(std::shared_ptr<const TableCatalogEntry> tbl,
                            IndexCatalogEntry idx,
                            std::vector<uint32_t> idx_cols,
                            std::unique_ptr<PhysicalExpr> q_expr, bool ordered,
                            bool req_match, uint64_t lim, uint64_t off,
                            std::vector<uint32_t> col_indices, bool emit_score,
                            std::vector<ColumnSchema> out_schema,
                            std::unique_ptr<PhysicalExpr> res_filter = nullptr,
                            double txt_sel = 0.05, double filt_sel = 1.0)
      : PhysicalPlanNode(PhysicalPlanKind::BM25_INDEX_SCAN,
                         std::move(out_schema)),
        table(std::move(tbl)),
        index(std::move(idx)),
        indexed_col_indices(std::move(idx_cols)),
        query_expr(std::move(q_expr)),
        ordered_by_score(ordered),
        require_match(req_match),
        limit(lim),
        offset(off),
        projected_col_indices(std::move(col_indices)),
        emit_score_col(emit_score),
        residual_filter(std::move(res_filter)),
        text_selectivity(txt_sel),
        filter_selectivity(filt_sel) {}
};

// Execution mode for `PhysicalTrigramIndexScanNode`.
enum class TrigramScanMode : uint8_t {
  PATTERN_FILTER = 0,     // LIKE / ILIKE / ~ / ~* (AND/OR on one TEXT column)
  SIMILARITY_FILTER = 1,  // WHERE similarity(col, q) >= / > thresh (unordered)
  SIMILARITY_TOPK = 2,  // ORDER BY similarity(col, q) DESC [NULLS LAST] LIMIT K
};

// Single pattern predicate atom inside a trigram DNF branch.
struct TrigramPatternAtom {
  BinaryOp op = BinaryOp::LIKE;  // LIKE, ILIKE, REGEX_MATCH, REGEX_IMATCH
  std::unique_ptr<PhysicalExpr> pattern_expr;
  std::optional<trigram_query::TrigramDnfQuery> static_dnf;
};

// Native multi-version Trigram/N-gram inverted index scan (`USING trigram`)
// accelerating `LIKE`, `ILIKE`, POSIX ERE regex (`~`, `~*`), and `similarity()`
// filter / Top-K queries with lossless-recall exact verification and transparent
// exact fallback.
struct PhysicalTrigramIndexScanNode : PhysicalPlanNode {
  std::shared_ptr<const TableCatalogEntry> table;
  IndexCatalogEntry index;
  uint32_t indexed_col_idx = 0;
  TrigramScanMode mode = TrigramScanMode::PATTERN_FILTER;

  // For `PATTERN_FILTER`: logical OR of AND-groups of pattern predicates on
  // `indexed_col_idx`.
  std::vector<std::vector<TrigramPatternAtom>> pattern_dnf;

  // For `SIMILARITY_FILTER` and `SIMILARITY_TOPK`:
  std::unique_ptr<PhysicalExpr> query_expr;
  std::unique_ptr<PhysicalExpr> threshold_expr;
  bool threshold_inclusive = true;
  bool require_match = true;
  uint64_t limit = 0;
  uint64_t offset = 0;
  bool emit_similarity_col = false;

  std::vector<uint32_t> projected_col_indices;
  std::unique_ptr<PhysicalExpr> residual_filter;
  double trigram_selectivity = 0.05;
  double filter_selectivity = 1.0;
  size_t estimated_grams = 3;

  PhysicalTrigramIndexScanNode(
      std::shared_ptr<const TableCatalogEntry> tbl, IndexCatalogEntry idx,
      uint32_t col_idx, TrigramScanMode scan_mode,
      std::vector<uint32_t> col_indices, std::vector<ColumnSchema> out_schema,
      std::unique_ptr<PhysicalExpr> res_filter = nullptr,
      double trigram_sel = 0.05, double filt_sel = 1.0, size_t est_grams = 3)
      : PhysicalPlanNode(PhysicalPlanKind::TRIGRAM_INDEX_SCAN,
                         std::move(out_schema)),
        table(std::move(tbl)),
        index(std::move(idx)),
        indexed_col_idx(col_idx),
        mode(scan_mode),
        projected_col_indices(std::move(col_indices)),
        residual_filter(std::move(res_filter)),
        trigram_selectivity(trigram_sel),
        filter_selectivity(filt_sel),
        estimated_grams(est_grams) {}
};

// Binder-free recursive expression tree describing the GIN-accelerated boolean
// structure compiled into `PhysicalGinIndexScanNode`. Each leaf evaluates a
// scan-invariant RHS (`const`, `$1` param, scalar expr) once at scan `Init()`.
enum class GinScanExprKind : uint8_t {
  PREDICATE = 0,  // Leaf JSONB predicate: (`op`, `rhs_expr`)
  AND = 1,        // Conjunction of >= 2 children
  OR = 2,         // Disjunction of >= 2 children
};

struct GinScanExpr {
  GinScanExprKind kind = GinScanExprKind::PREDICATE;
  // Normalized operator: `JSON_CONTAINS` (including flipped `<@`),
  // `JSON_EXISTS`, `JSON_EXISTS_ANY`, `JSON_EXISTS_ALL`,
  // `JSON_PATH_EXISTS` (`@?` / `jsonb_path_exists`), or
  // `JSON_PATH_MATCH` (`@@` / `jsonb_path_match`).
  BinaryOp op = BinaryOp::JSON_CONTAINS;
  std::unique_ptr<PhysicalExpr> rhs_expr;
  // Optional scan-invariant `vars` (`JSONB`) and `silent` (`BOOLEAN`)
  // expressions for 3-arg / 4-arg `jsonb_path_exists` / `jsonb_path_match`.
  std::unique_ptr<PhysicalExpr> vars_expr;
  std::unique_ptr<PhysicalExpr> silent_expr;
  // Effective default `silent` flag when `silent_expr == nullptr`:
  // `true` for `@?` / `@@`, `false` for `jsonb_path_exists` / `jsonb_path_match`.
  bool default_silent = true;
  std::vector<GinScanExpr> children;

  [[nodiscard]] GinScanExpr Clone() const {
    GinScanExpr out;
    out.kind = kind;
    out.op = op;
    if (rhs_expr != nullptr) {
      out.rhs_expr = rhs_expr->Clone();
    }
    if (vars_expr != nullptr) {
      out.vars_expr = vars_expr->Clone();
    }
    if (silent_expr != nullptr) {
      out.silent_expr = silent_expr->Clone();
    }
    out.default_silent = default_silent;
    out.children.reserve(children.size());
    for (const GinScanExpr& child : children) {
      out.children.push_back(child.Clone());
    }
    return out;
  }
};

// Inline transactional `USING gin` inverted index scan (`cf_index`) with
// zero-buffering streaming Zig-Zag `Seek()` intersections, deduplicated min-
// heap `OR` unions, batched `MultiGet` base-table lookups, mandatory vectorized
// exact `residual_filter` recheck, and transparent `cf_data` fallback when
// runtime `$1` parameters evaluate to non-prunable values (e.g. `'{}'`).
struct PhysicalGinIndexScanNode : PhysicalPlanNode {
  std::shared_ptr<const TableCatalogEntry> table;
  IndexCatalogEntry index;
  GinScanExpr gin_expr;
  std::vector<uint32_t> projected_col_indices;
  std::vector<uint32_t> fetch_col_indices;
  // Mandatory full original filter predicate lowered against base-table slots
  // `[0 .. table->columns.size() - 1]` for exact JSONB recheck + residual ops.
  std::unique_ptr<PhysicalExpr> residual_filter;
  // Optimizer-estimated selectivity of the GIN-matched predicates alone
  // (excluding partial-index `indexed_frac` to avoid double-counting).
  double estimated_gin_selectivity = 0.05;
  double indexed_frac = 1.0;
  uint32_t estimated_term_count = 1;
  // Optional per-table-column skip-detoast mask for zero-amplification
  // `UPDATE` target scans (see `PhysicalSeqScanNode::skip_detoast_columns`).
  std::vector<uint8_t> skip_detoast_columns;

  PhysicalGinIndexScanNode(std::shared_ptr<const TableCatalogEntry> tbl,
                           IndexCatalogEntry idx, GinScanExpr expr,
                           std::vector<uint32_t> proj_cols,
                           std::vector<uint32_t> fetch_cols,
                           std::vector<ColumnSchema> out_schema,
                           std::unique_ptr<PhysicalExpr> res_filter = nullptr,
                           double gin_sel = 0.05, double idx_frac = 1.0,
                           uint32_t est_terms = 1)
      : PhysicalPlanNode(PhysicalPlanKind::GIN_INDEX_SCAN,
                         std::move(out_schema)),
        table(std::move(tbl)),
        index(std::move(idx)),
        gin_expr(std::move(expr)),
        projected_col_indices(std::move(proj_cols)),
        fetch_col_indices(std::move(fetch_cols)),
        residual_filter(std::move(res_filter)),
        estimated_gin_selectivity(gin_sel),
        indexed_frac(idx_frac),
        estimated_term_count(est_terms) {}
};

// Execution mode for `PhysicalSpatialIndexScanNode`.
enum class SpatialScanMode : uint8_t {
  PREDICATE_FILTER = 0,  // Unordered BBox/topological/DWithin DNF scan
  KNN_TOPK = 1,          // Best-First iterative exact KNN (`<->` / ST_Distance / ST_DistanceSphere)
};

// Distance metric for Best-First `KNN_TOPK` spatial index scans.
enum class SpatialKnnMetric : uint8_t {
  EUCLIDEAN = 0,  // geom <-> q / st_distance(geom, q)
  SPHERICAL = 1,  // st_distancesphere(geom, q)
};

// Maximum OR-of-AND DNF branches compiled into one `PhysicalSpatialIndexScanNode`.
inline constexpr size_t kMaxSpatialDnfBranches = 16;

// Single pushed spatial predicate atom on `indexed_col_idx`.
// Directional predicates (`st_contains(q, col)` -> `WITHIN`, `st_within(q, col)`
// -> `CONTAINS`, `st_covers(q, col)` -> `COVERED_BY`, `st_coveredby(q, col)` ->
// `COVERS`) are normalized at optimization time so `col` is always the LHS.
struct SpatialPredicateAtom {
  SpatialPredKind kind = SpatialPredKind::BBOX_OVERLAPS;
  std::unique_ptr<PhysicalExpr> query_geom_expr;  // Evaluated once -> GEOMETRY
  std::unique_ptr<PhysicalExpr> radius_expr;      // Non-null only for DWITHIN / DWITHIN_SPHERE

  [[nodiscard]] SpatialPredicateAtom Clone() const;
};

// Native multi-version STR-Tree spatial index scan (`USING gist` / `USING
// rtree`) accelerating 2D bounding-box, topological, distance-within DNF
// predicate scans (`PREDICATE_FILTER`) and Best-First Euclidean/Spherical
// nearest-neighbor queries (`KNN_TOPK`) with MVCC/RYOW/SSI parity and
// transparent full-table exact fallback.
struct PhysicalSpatialIndexScanNode : PhysicalPlanNode {
  std::shared_ptr<const TableCatalogEntry> table;
  IndexCatalogEntry index;
  uint32_t indexed_col_idx = 0;
  SpatialScanMode mode = SpatialScanMode::PREDICATE_FILTER;

  // For `PREDICATE_FILTER` mode: logical OR of AND-conjunction branches
  // (`<= kMaxSpatialDnfBranches`), each containing >= 1 atom on `indexed_col_idx`.
  std::vector<std::vector<SpatialPredicateAtom>> predicate_dnf;
  // True iff every `WHERE` conjunct is a pure `BBOX_OVERLAPS` (`&&`) atom in
  // `predicate_dnf` with no residual predicates, enabling `residual_filter` skip
  // and zero-column `COUNT(*)` existence fast path after the SRID parity gate.
  bool index_path_exact_bbox_only = false;

  // For `KNN_TOPK` mode:
  SpatialKnnMetric knn_metric = SpatialKnnMetric::EUCLIDEAN;
  std::unique_ptr<PhysicalExpr> knn_query_expr;
  std::vector<SpatialPredicateAtom> knn_window_atoms;
  uint64_t limit = 0;
  uint64_t offset = 0;
  bool emit_distance_col = false;
  bool col_is_not_null = false;
  // True iff `WHERE` includes a conjunctive spatial predicate on
  // `indexed_col_idx` that provably returns `FALSE` on `EMPTY` rows, avoiding
  // unnecessary `NULLS LAST` fallback when fewer than `limit + offset` match.
  bool filter_excludes_empty = false;

  // Shared fields:
  std::vector<uint32_t> projected_col_indices;
  // Complete exact `WHERE` predicate against base-table column slots so fallback
  // scans and exact GEOS Refine remain 100% lossless.
  std::unique_ptr<PhysicalExpr> residual_filter;
  double spatial_selectivity = 0.05;
  double filter_selectivity = 1.0;

  PhysicalSpatialIndexScanNode(
      std::shared_ptr<const TableCatalogEntry> tbl, IndexCatalogEntry idx,
      uint32_t col_idx, SpatialScanMode scan_mode,
      std::vector<uint32_t> col_indices, std::vector<ColumnSchema> out_schema,
      std::unique_ptr<PhysicalExpr> res_filter = nullptr,
      double spatial_sel = 0.05, double filt_sel = 1.0)
      : PhysicalPlanNode(PhysicalPlanKind::SPATIAL_INDEX_SCAN,
                         std::move(out_schema)),
        table(std::move(tbl)),
        index(std::move(idx)),
        indexed_col_idx(col_idx),
        mode(scan_mode),
        projected_col_indices(std::move(col_indices)),
        residual_filter(std::move(res_filter)),
        spatial_selectivity(spatial_sel),
        filter_selectivity(filt_sel) {}
};

// Inline scalar row source for `INSERT VALUES`, standalone `VALUES`, and
// table-less `SELECT`.
struct PhysicalValuesNode : PhysicalPlanNode {
  std::vector<std::vector<std::unique_ptr<PhysicalExpr>>> rows;

  PhysicalValuesNode(std::vector<ColumnSchema> out_schema,
                     std::vector<std::vector<std::unique_ptr<PhysicalExpr>>> r)
      : PhysicalPlanNode(PhysicalPlanKind::VALUES, std::move(out_schema)),
        rows(std::move(r)) {}
};

// Table-valued function row source driven by `func->init` / `func->scan`
// (e.g., `generate_series` or any registered multi-column TVF).
struct PhysicalTableFuncNode : PhysicalPlanNode {
  const TableFunction* func = nullptr;
  std::vector<std::unique_ptr<PhysicalExpr>> args;
  std::shared_ptr<const TableFuncBindData> bind_data;
  // Optional 0/1 output column projection mask (`empty()` = all columns).
  std::vector<uint8_t> projected_columns;
  bool with_ordinality = false;

  PhysicalTableFuncNode(const TableFunction* fn,
                        std::vector<std::unique_ptr<PhysicalExpr>> fn_args,
                        std::shared_ptr<const TableFuncBindData> bdata,
                        std::vector<ColumnSchema> out_schema,
                        std::vector<uint8_t> proj_cols = {},
                        bool ordinality = false)
      : PhysicalPlanNode(PhysicalPlanKind::TABLE_FUNC, std::move(out_schema)),
        func(fn),
        args(std::move(fn_args)),
        bind_data(std::move(bdata)),
        projected_columns(std::move(proj_cols)),
        with_ordinality(ordinality) {}
};

// Lowered leaf column specification for `PhysicalJsonTableNode`, carrying a
// precompiled `CompiledJsonPath` handle (null only for `ORDINALITY`) and
// volatility flags computed during physical lowering so parent scan levels can
// safely cache non-volatile columns across child `NESTED` rows.
struct PhysicalJsonTableColumn {
  JsonTableColKind kind = JsonTableColKind::REGULAR;
  std::string name;
  LogicalType type{TypeId::INVALID};
  size_t output_col_idx = 0;
  std::shared_ptr<const jsonpath::CompiledJsonPath> compiled_path;
  JsonFormatKind format = JsonFormatKind::DEFAULT;
  JsonWrapperKind wrapper = JsonWrapperKind::NONE;
  JsonQuotesKind quotes = JsonQuotesKind::KEEP;
  JsonBehaviorKind on_empty = JsonBehaviorKind::UNSPEC;
  std::unique_ptr<PhysicalExpr> on_empty_expr;
  JsonBehaviorKind on_error = JsonBehaviorKind::UNSPEC;
  std::unique_ptr<PhysicalExpr> on_error_expr;
  bool on_empty_volatile = false;
  bool on_error_volatile = false;
};

// Recursive precompiled scan-level plan tree for `PhysicalJsonTableNode`.
struct PhysicalJsonTablePlanNode {
  std::shared_ptr<const jsonpath::CompiledJsonPath> compiled_path;
  std::string path_name;
  std::vector<PhysicalJsonTableColumn> columns;
  std::vector<std::unique_ptr<PhysicalJsonTablePlanNode>> nested_children;
};

// Streaming physical row source for SQL/JSON `FROM [LATERAL] JSON_TABLE(...)`.
struct PhysicalJsonTableNode : PhysicalPlanNode {
  std::unique_ptr<PhysicalExpr> context_expr;
  JsonFormatKind context_format = JsonFormatKind::DEFAULT;
  std::vector<PhysicalJsonPassingArg> passing;
  std::unique_ptr<PhysicalJsonTablePlanNode> root_plan;
  JsonBehaviorKind on_error = JsonBehaviorKind::EMPTY_ARRAY;
  std::string alias;
  // Optional 0/1 output column projection mask (`empty()` = all columns).
  std::vector<uint8_t> projected_columns;

  PhysicalJsonTableNode(std::unique_ptr<PhysicalExpr> ctx_expr,
                        JsonFormatKind ctx_format,
                        std::vector<PhysicalJsonPassingArg> pass_args,
                        std::unique_ptr<PhysicalJsonTablePlanNode> plan,
                        JsonBehaviorKind top_on_error, std::string tbl_alias,
                        std::vector<ColumnSchema> out_schema,
                        std::vector<uint8_t> proj_cols = {})
      : PhysicalPlanNode(PhysicalPlanKind::JSON_TABLE, std::move(out_schema)),
        context_expr(std::move(ctx_expr)),
        context_format(ctx_format),
        passing(std::move(pass_args)),
        root_plan(std::move(plan)),
        on_error(top_on_error),
        alias(std::move(tbl_alias)),
        projected_columns(std::move(proj_cols)) {}
};

// Bag-union physical breaker concatenating `children[0]` and `children[1]`.
struct PhysicalUnionNode : PhysicalPlanNode {
  PhysicalUnionNode(std::vector<ColumnSchema> out_schema,
                    std::unique_ptr<PhysicalPlanNode> left,
                    std::unique_ptr<PhysicalPlanNode> right)
      : PhysicalPlanNode(PhysicalPlanKind::UNION, std::move(out_schema)) {
    children.push_back(std::move(left));
    children.push_back(std::move(right));
  }
};

// Compact, binder-free predicate descriptor evaluated once at `Open()` time
// inside `PhysicalPartitionAppendSource` for execution-time dynamic partition
// pruning on parameterized (`$1..$n`) generic cached plans.
struct DynamicPruneClause {
  uint32_t part_key_ordinal = 0;  // 0 .. key_arity - 1
  BinaryOp op = BinaryOp::EQ;     // EQ, LT, LE, GT, GE
  bool is_null_test = false;
  bool is_in_list = false;
  std::vector<std::unique_ptr<PhysicalExpr>> rhs_exprs;
};

// N-way streaming parallel partition append operator over `K >= 2` surviving
// child partition subplans of `parent_table`.
//
// Each child `children[i]` retains its own independent physical access path
// (`ROW_ROCKSDB`, `COLUMNAR_PAX`, child B-Tree/GIN/sidecar index scan, or
// future Stage 2B/2C `TieredScanSession`/`AppendOnlyScanSession`), while
// `PhysicalPartitionAppendNode` carries init-time `$1..$n` dynamic pruning
// clauses and `HashJoin` `RuntimeFilterProbeSpec`s so non-matching child
// branches are skipped completely before opening.
struct PhysicalPartitionAppendNode : PhysicalPlanNode {
  std::shared_ptr<const TableCatalogEntry> parent_table;
  // Parent column ordinals projected at each output slot of `schema` (may
  // include `kPartitionTableIdColIdx` for parent `UPDATE`/`DELETE`/`LOCK_ROWS`).
  std::vector<uint32_t> projected_col_indices;
  // 1:1 aligned with `children[i]`: concrete child partition `table_id`.
  std::vector<uint32_t> child_table_ids;
  // Partition counts before/after static compile-time pruning (for EXPLAIN).
  uint32_t total_partition_count = 0;
  uint32_t statically_pruned_count = 0;

  // Execution-time dynamic pruning metadata:
  //   1. Parameterized (`$1..$n`) clauses evaluated once at `Open()`.
  std::vector<DynamicPruneClause> dynamic_prune_clauses;
  //   2. Join Runtime Filter probes targeting `parent_table`'s partition keys
  //      (shared `filter_id` also pushed down onto eligible child scans).
  std::vector<RuntimeFilterProbeSpec> rf_probes;
  // Maps `rf_probes[j]` -> `parent_table`'s partition key ordinal (or
  // `UINT32_MAX` when composite/non-key).
  std::vector<uint32_t> rf_probe_part_key_ordinals;

  // True when upstream requires strict branch order (serial ordered concat
  // across strictly disjoint sorted `RANGE` partitions).
  bool preserve_order = false;
  // Optional pushed `LIMIT + OFFSET` cap for early termination across branches.
  uint64_t row_limit_hint = 0;

  PhysicalPartitionAppendNode(std::shared_ptr<const TableCatalogEntry> parent,
                              std::vector<uint32_t> proj_cols,
                              std::vector<ColumnSchema> out_schema)
      : PhysicalPlanNode(PhysicalPlanKind::PARTITION_APPEND,
                         std::move(out_schema)),
        parent_table(std::move(parent)),
        projected_col_indices(std::move(proj_cols)) {}
};

// Spillable hash-based binary set operation (`INTERSECT`, `INTERSECT ALL`,
// `EXCEPT`, `EXCEPT ALL`) over `children[0]` (left) and `children[1]` (right).
struct PhysicalSetOpNode : PhysicalPlanNode {
  SetOpKind op = SetOpKind::INTERSECT;

  PhysicalSetOpNode(SetOpKind set_op, std::vector<ColumnSchema> out_schema,
                    std::unique_ptr<PhysicalPlanNode> left,
                    std::unique_ptr<PhysicalPlanNode> right)
      : PhysicalPlanNode(PhysicalPlanKind::SET_OP, std::move(out_schema)),
        op(set_op) {
    children.push_back(std::move(left));
    children.push_back(std::move(right));
  }
};

// Vectorized selection filter using `predicate` (three-valued TRUE-only pass).
struct PhysicalFilterNode : PhysicalPlanNode {
  std::unique_ptr<PhysicalExpr> predicate;

  PhysicalFilterNode(std::unique_ptr<PhysicalExpr> pred,
                     std::vector<ColumnSchema> out_schema,
                     std::unique_ptr<PhysicalPlanNode> child)
      : PhysicalPlanNode(PhysicalPlanKind::FILTER, std::move(out_schema)),
        predicate(std::move(pred)) {
    children.push_back(std::move(child));
  }
};

// Vectorized expression evaluator projecting `expressions` into `schema`.
struct PhysicalProjectionNode : PhysicalPlanNode {
  std::vector<std::unique_ptr<PhysicalExpr>> expressions;

  PhysicalProjectionNode(std::vector<std::unique_ptr<PhysicalExpr>> exprs,
                         std::vector<ColumnSchema> out_schema,
                         std::unique_ptr<PhysicalPlanNode> child)
      : PhysicalPlanNode(PhysicalPlanKind::PROJECTION, std::move(out_schema)),
        expressions(std::move(exprs)) {
    children.push_back(std::move(child));
  }
};

// Hash join physical operator with explicit Build/Probe orientation:
//   - `children[0]` is ALWAYS the Build side (materialized into the hash
//     table, chosen by CBO as the cheaper input for `INNER`/`OUTER` and
//     `SEMI`/`ANTI`, or pinned to right for `MARK`/`SINGLE`).
//   - `children[1]` is ALWAYS the Probe side (streamed against the hash table).
//   - `build_keys` evaluate against `children[0]->schema`; `probe_keys`
//     evaluate against `children[1]->schema` (aligned 1:1 with matching types).
//   - `join_type` follows `(children[0], children[1])` semantics: `LEFT` means
//     `children[0]` (Build) is outer-preserved, `RIGHT` means `children[1]`
//     (Probe) is outer-preserved, `FULL` preserves both, `INNER` neither.
//     When logical right was chosen as Build, `Planner` flips `LEFT <-> RIGHT`
//     and sets `output_build_first = false`.
//   - For `SEMI` and `ANTI`:
//     - When `output_build_first == false` (right/subquery Build): `schema` is
//       `children[1]->schema` (`probe`) ONLY and `residual_condition` evaluates
//       against `[probe_cols..., build_cols...]` (logical `left || right`).
//     - When `output_build_first == true` (`RIGHT_SEMI` / `RIGHT_ANTI`,
//       outer/left Build): `schema` is `children[0]->schema` (`build`) ONLY,
//       `residual_condition` evaluates against `[build_cols..., probe_cols...]`,
//       and Probe marks `build_matched` while `Drain()` emits outer rows.
//   - For `MARK` and `SINGLE`, `output_build_first` is ALWAYS `false` and
//     `residual_condition` evaluates against `[probe_cols..., build_cols...]`.
//   - For other join types, when `output_build_first == true`, `schema` is
//     `build || probe`; when `false`, `schema` is `probe || build` (preserving
//     logical `left || right`) and `residual_condition` evaluates against
//     `PhysicalHashJoinNode::schema`.
struct PhysicalHashJoinNode : PhysicalPlanNode {
  JoinType join_type;
  std::vector<std::unique_ptr<PhysicalExpr>> build_keys;
  std::vector<std::unique_ptr<PhysicalExpr>> probe_keys;
  std::unique_ptr<PhysicalExpr> residual_condition;
  bool output_build_first = true;
  // Per-key null-safe equality flag (`true` for `IS NOT DISTINCT FROM`,
  // `false` for standard SQL `=`). Aligned 1:1 with `build_keys`/`probe_keys`.
  std::vector<bool> null_safe_keys;
  // Optional 3VL test expression and flags used exclusively for `JoinType::MARK`.
  std::unique_ptr<PhysicalExpr> mark_test_expr;
  bool mark_null_aware = false;
  bool mark_uncorrelated_equi = false;
  std::vector<RuntimeFilterBuildSpec> rf_builds;

  PhysicalHashJoinNode(JoinType jt,
                       std::vector<std::unique_ptr<PhysicalExpr>> b_keys,
                       std::vector<std::unique_ptr<PhysicalExpr>> p_keys,
                       std::unique_ptr<PhysicalExpr> residual, bool build_first,
                       std::vector<ColumnSchema> out_schema,
                       std::unique_ptr<PhysicalPlanNode> build_child,
                       std::unique_ptr<PhysicalPlanNode> probe_child,
                       std::vector<bool> null_safe = {},
                       std::unique_ptr<PhysicalExpr> m_test = nullptr,
                       bool m_null_aware = false, bool m_uncorr_equi = false)
      : PhysicalPlanNode(PhysicalPlanKind::HASH_JOIN, std::move(out_schema)),
        join_type(jt),
        build_keys(std::move(b_keys)),
        probe_keys(std::move(p_keys)),
        residual_condition(std::move(residual)),
        output_build_first(build_first),
        null_safe_keys(std::move(null_safe)),
        mark_test_expr(std::move(m_test)),
        mark_null_aware(m_null_aware),
        mark_uncorrelated_equi(m_uncorr_equi) {
    if (null_safe_keys.size() < build_keys.size()) {
      null_safe_keys.resize(build_keys.size(), false);
    }
    children.push_back(std::move(build_child));
    children.push_back(std::move(probe_child));
  }
};

// Per-key ordering direction & NULL placement shared by `PhysicalMergeJoinNode`
// and `MergeJoinSource` (both children MUST deliver their join keys in this
// exact order).
struct MergeKeyOrder {
  bool is_desc = false;
  bool nulls_first = false;
};

// Streaming sort-merge join physical source (`children[0]` = left,
// `children[1]` = right). Supports all 6 join types (`INNER`, `LEFT`, `RIGHT`,
// `FULL`, `SEMI`, `ANTI`) with optional `residual_condition` evaluated over
// `left || right`. Output schema is `left || right` (or `left` only for
// `SEMI`/`ANTI`).
struct PhysicalMergeJoinNode : PhysicalPlanNode {
  JoinType join_type;
  std::vector<std::unique_ptr<PhysicalExpr>> left_keys;
  std::vector<std::unique_ptr<PhysicalExpr>> right_keys;
  std::vector<MergeKeyOrder> key_order_specs;
  std::unique_ptr<PhysicalExpr> residual_condition;

  PhysicalMergeJoinNode(JoinType jt,
                        std::vector<std::unique_ptr<PhysicalExpr>> l_keys,
                        std::vector<std::unique_ptr<PhysicalExpr>> r_keys,
                        std::vector<MergeKeyOrder> order_specs,
                        std::unique_ptr<PhysicalExpr> residual,
                        std::vector<ColumnSchema> out_schema,
                        std::unique_ptr<PhysicalPlanNode> left_child,
                        std::unique_ptr<PhysicalPlanNode> right_child)
      : PhysicalPlanNode(PhysicalPlanKind::MERGE_JOIN, std::move(out_schema)),
        join_type(jt),
        left_keys(std::move(l_keys)),
        right_keys(std::move(r_keys)),
        key_order_specs(std::move(order_specs)),
        residual_condition(std::move(residual)) {
    children.push_back(std::move(left_child));
    children.push_back(std::move(right_child));
  }
};

// Range comparison shape for `PhysicalRangeJoinNode`:
//   - `SINGLE_INEQ`: `probe_range_key <lo_op> build_lo_key` (`<, <=, >, >=`).
//   - `INTERVAL`:    `probe_range_key <lo_op> build_lo_key` AND
//                    `probe_range_key <hi_op> build_hi_key`
//                    (`lo_op` in `{GTE, GT}`, `hi_op` in `{LTE, LT}`).
enum class RangeJoinMode : uint8_t {
  SINGLE_INEQ = 0,
  INTERVAL = 1,
};

// Sorted / interval-tree range & band join physical operator:
//   - `children[0]` is ALWAYS the Build side (materialized, sorted by
//     `(build_equi_keys..., build_lo_key)`, and augmented with a flat
//     array-backed Max-Hi Segment Tree in `INTERVAL` mode).
//   - `children[1]` is ALWAYS the Probe side (streamed against the sorted
//     index in `O(log M + K)` per row; supports parallel probe when in-memory
//     and bounded block-spill when exceeding `work_mem`).
//   - `join_type` follows `(children[0], children[1])` orientation, mirroring
//     `PhysicalHashJoinNode`: `LEFT` preserves unmatched Build rows via
//     `Drain()`, `RIGHT` preserves unmatched Probe rows, `FULL` preserves both,
//     and `SEMI`/`ANTI` ALWAYS pin logical right as Build (`output_build_first
//     = false`) and emit `children[1]->schema` only.
//   - `residual_condition` ALWAYS evaluates against logical `left || right`
//     (`build || probe` when `output_build_first`, else `probe || build`).
struct PhysicalRangeJoinNode : PhysicalPlanNode {
  JoinType join_type;
  RangeJoinMode mode = RangeJoinMode::SINGLE_INEQ;
  std::vector<std::unique_ptr<PhysicalExpr>> build_equi_keys;
  std::vector<std::unique_ptr<PhysicalExpr>> probe_equi_keys;
  std::unique_ptr<PhysicalExpr> probe_range_key;
  std::unique_ptr<PhysicalExpr> build_lo_key;
  std::unique_ptr<PhysicalExpr> build_hi_key;
  BinaryOp lo_op = BinaryOp::LT;
  BinaryOp hi_op = BinaryOp::LTE;
  std::unique_ptr<PhysicalExpr> residual_condition;
  bool output_build_first = true;

  PhysicalRangeJoinNode(JoinType jt, RangeJoinMode m,
                        std::vector<std::unique_ptr<PhysicalExpr>> b_equi_keys,
                        std::vector<std::unique_ptr<PhysicalExpr>> p_equi_keys,
                        std::unique_ptr<PhysicalExpr> p_range_key,
                        std::unique_ptr<PhysicalExpr> b_lo_key,
                        std::unique_ptr<PhysicalExpr> b_hi_key, BinaryOp l_op,
                        BinaryOp h_op, std::unique_ptr<PhysicalExpr> residual,
                        bool build_first, std::vector<ColumnSchema> out_schema,
                        std::unique_ptr<PhysicalPlanNode> build_child,
                        std::unique_ptr<PhysicalPlanNode> probe_child)
      : PhysicalPlanNode(PhysicalPlanKind::RANGE_JOIN, std::move(out_schema)),
        join_type(jt),
        mode(m),
        build_equi_keys(std::move(b_equi_keys)),
        probe_equi_keys(std::move(p_equi_keys)),
        probe_range_key(std::move(p_range_key)),
        build_lo_key(std::move(b_lo_key)),
        build_hi_key(std::move(b_hi_key)),
        lo_op(l_op),
        hi_op(h_op),
        residual_condition(std::move(residual)),
        output_build_first(build_first) {
    children.push_back(std::move(build_child));
    children.push_back(std::move(probe_child));
  }
};

// Native in-memory / block-spillable STR-Tree spatial join physical operator.
//
// Structural invariants (mirroring `PhysicalRangeJoinNode` and
// `PhysicalHashJoinNode`):
//   - `children[0]` is ALWAYS the Build input; `children[1]` is ALWAYS the
//     Probe input.
//   - `join_type` stores the flipped physical `JoinType` whenever logical right
//     is placed on `children[0]` (`output_build_first == false`), applying
//     `FlipOuterJoinType` (`LEFT <-> RIGHT`). Consequently:
//       * `build_outer = (join_type == JoinType::LEFT || join_type == JoinType::FULL)`
//       * `probe_outer = (join_type == JoinType::RIGHT || join_type == JoinType::FULL)`
//   - `pred_kind` is canonically oriented as `pred_kind(build_geom, probe_geom)`:
//     e.g., logical `ST_Within(probe, build)` normalizes to
//     `CONTAINS(build, probe)` so `build_geom_expr` is always argument 0 and
//     `probe_geom_expr` is always argument 1.
//   - `probe_radius_expr` is non-null strictly when `pred_kind` is `DWITHIN` or
//     `DWITHIN_SPHERE` and evaluates strictly against `children[1]->schema`
//     (Probe).
//   - `SEMI` and `ANTI` pin logical right as Build (`output_build_first == false`,
//     `build_outer == false`, `probe_outer == false`) and emit
//     `children[1]->schema` only.
//   - `residual_condition` (optional) ALWAYS evaluates against logical
//     `left || right` (`build || probe` when `output_build_first`, else
//     `probe || build`).
struct PhysicalSpatialJoinNode : PhysicalPlanNode {
  JoinType join_type = JoinType::INNER;
  SpatialPredKind pred_kind = SpatialPredKind::INTERSECTS;
  std::unique_ptr<PhysicalExpr> build_geom_expr;
  std::unique_ptr<PhysicalExpr> probe_geom_expr;
  std::unique_ptr<PhysicalExpr> probe_radius_expr;
  std::unique_ptr<PhysicalExpr> residual_condition;
  bool output_build_first = true;

  PhysicalSpatialJoinNode(JoinType jt, SpatialPredKind pred,
                          std::unique_ptr<PhysicalExpr> build_geom,
                          std::unique_ptr<PhysicalExpr> probe_geom,
                          std::unique_ptr<PhysicalExpr> probe_radius,
                          std::unique_ptr<PhysicalExpr> residual,
                          bool build_first,
                          std::vector<ColumnSchema> out_schema,
                          std::unique_ptr<PhysicalPlanNode> build_child,
                          std::unique_ptr<PhysicalPlanNode> probe_child)
      : PhysicalPlanNode(PhysicalPlanKind::SPATIAL_JOIN, std::move(out_schema)),
        join_type(jt),
        pred_kind(pred),
        build_geom_expr(std::move(build_geom)),
        probe_geom_expr(std::move(probe_geom)),
        probe_radius_expr(std::move(probe_radius)),
        residual_condition(std::move(residual)),
        output_build_first(build_first) {
    children.push_back(std::move(build_child));
    children.push_back(std::move(probe_child));
  }
};

// Streaming two-pointer As-Of join physical source (`children[0]` = left,
// `children[1]` = right) lowered automatically from canonical PostgreSQL
// `INNER` / `LEFT JOIN LATERAL (... WHERE [equi] AND r.ts <=|<|>=|> l.ts
// ORDER BY r.ts DESC|ASC [, tie_breakers...] LIMIT 1) ON true` patterns.
struct PhysicalAsOfJoinNode : PhysicalPlanNode {
  JoinType join_type = JoinType::LEFT;
  BinaryOp asof_op = BinaryOp::LTE;
  std::vector<std::unique_ptr<PhysicalExpr>> left_equi_keys;
  std::vector<std::unique_ptr<PhysicalExpr>> right_equi_keys;
  std::unique_ptr<PhysicalExpr> left_asof_key;
  std::unique_ptr<PhysicalExpr> right_asof_key;

  PhysicalAsOfJoinNode(JoinType jt, BinaryOp op,
                       std::vector<std::unique_ptr<PhysicalExpr>> l_equi,
                       std::vector<std::unique_ptr<PhysicalExpr>> r_equi,
                       std::unique_ptr<PhysicalExpr> l_asof,
                       std::unique_ptr<PhysicalExpr> r_asof,
                       std::vector<ColumnSchema> out_schema,
                       std::unique_ptr<PhysicalPlanNode> left_child,
                       std::unique_ptr<PhysicalPlanNode> right_child)
      : PhysicalPlanNode(PhysicalPlanKind::ASOF_JOIN, std::move(out_schema)),
        join_type(jt),
        asof_op(op),
        left_equi_keys(std::move(l_equi)),
        right_equi_keys(std::move(r_equi)),
        left_asof_key(std::move(l_asof)),
        right_asof_key(std::move(r_asof)) {
    children.push_back(std::move(left_child));
    children.push_back(std::move(right_child));
  }
};

// Nested-loop join physical operator for `CROSS` and non-equi joins.
// `children[0]` is `left_probe`, `children[1]` is `right_build`; `schema` is
// `left` ONLY for `SEMI` / `ANTI`, `left || mark:BOOLEAN` for `MARK`, and
// `left || right` otherwise, while `condition` / `mark_test_expr` ALWAYS
// evaluate against `left || right` (`nullptr` for unconditional `CROSS JOIN`).
struct PhysicalNestedLoopJoinNode : PhysicalPlanNode {
  JoinType join_type;
  std::unique_ptr<PhysicalExpr> condition;
  std::unique_ptr<PhysicalExpr> mark_test_expr;
  bool mark_null_aware = false;

  PhysicalNestedLoopJoinNode(JoinType jt, std::unique_ptr<PhysicalExpr> cond,
                             std::unique_ptr<PhysicalPlanNode> left_probe,
                             std::unique_ptr<PhysicalPlanNode> right_build,
                             std::vector<ColumnSchema> out_schema = {},
                             std::unique_ptr<PhysicalExpr> m_test = nullptr,
                             bool m_null_aware = false)
      : PhysicalPlanNode(
            PhysicalPlanKind::NESTED_LOOP_JOIN,
            out_schema.empty()
                ? JoinOutputSchema(jt, left_probe->schema, right_build->schema)
                : std::move(out_schema)),
        join_type(jt),
        condition(std::move(cond)),
        mark_test_expr(std::move(m_test)),
        mark_null_aware(m_null_aware) {
    children.push_back(std::move(left_probe));
    children.push_back(std::move(right_build));
  }
};

// Streaming correlated Dependent Join (Apply) physical operator executing
// `children[1]` per outer row from `children[0]` with `ExecContext::outer_rows`
// pushed for `outer_depth == 1`. Supports `INNER`, `LEFT`, `SEMI`, `ANTI`,
// `SINGLE` (`21000`), and `MARK` (`mark_test_expr`, `mark_null_aware`).
struct PhysicalDependentJoinNode : PhysicalPlanNode {
  JoinType join_type;
  std::unique_ptr<PhysicalExpr> condition;
  std::unique_ptr<PhysicalExpr> mark_test_expr;
  bool mark_null_aware = false;

  PhysicalDependentJoinNode(JoinType jt, std::unique_ptr<PhysicalExpr> cond,
                            std::vector<ColumnSchema> out_schema,
                            std::unique_ptr<PhysicalPlanNode> left_outer,
                            std::unique_ptr<PhysicalPlanNode> right_inner,
                            std::unique_ptr<PhysicalExpr> m_test = nullptr,
                            bool m_null_aware = false)
      : PhysicalPlanNode(PhysicalPlanKind::DEPENDENT_JOIN,
                         std::move(out_schema)),
        join_type(jt),
        condition(std::move(cond)),
        mark_test_expr(std::move(m_test)),
        mark_null_aware(m_null_aware) {
    children.push_back(std::move(left_outer));
    children.push_back(std::move(right_inner));
  }
};

// Streaming Index Nested Loop Join physical operator:
//   - `children[0]`: outer driver plan (streamed directly into
//     `IndexNestedLoopProbeOp` or AQE-2 `AdaptiveInljProbeOp`).
//   - `children[1]`: inner `PhysicalIndexScanNode` whose `spec.ranges`
//     expressions are resolved against `children[0]->schema` (outer slots!).
//   - `inner_residual_filter`: resolved against `children[1]->schema`.
//   - `residual_condition`: resolved against `children[0]->schema ||
//     children[1]->schema` (`outer || inner`, uniformly across `INNER`, `LEFT`,
//     `SEMI`, `ANTI` regardless of `output_outer_first`).
//   - `cost_spec`: session cost parameters snapshotted during physical lowering
//     so AQE-2 (`AdaptiveInljProbeOp`) honors custom cost GUCs without
//     depending on `src/optimizer/`.
struct PhysicalIndexNestedLoopJoinNode : PhysicalPlanNode {
  JoinType join_type;
  bool output_outer_first = true;
  std::unique_ptr<PhysicalExpr> inner_residual_filter;
  std::unique_ptr<PhysicalExpr> residual_condition;
  AdaptiveJoinCostSpec cost_spec;

  PhysicalIndexNestedLoopJoinNode(JoinType jt, bool outer_first,
                                  std::unique_ptr<PhysicalExpr> inner_filter,
                                  std::unique_ptr<PhysicalExpr> residual_cond,
                                  std::vector<ColumnSchema> out_schema,
                                  std::unique_ptr<PhysicalPlanNode> outer,
                                  std::unique_ptr<PhysicalIndexScanNode> inner,
                                  AdaptiveJoinCostSpec adaptive_cost_spec = {})
      : PhysicalPlanNode(PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN,
                         std::move(out_schema)),
        join_type(jt),
        output_outer_first(outer_first),
        inner_residual_filter(std::move(inner_filter)),
        residual_condition(std::move(residual_cond)),
        cost_spec(adaptive_cost_spec) {
    children.push_back(std::move(outer));
    children.push_back(std::move(inner));
  }
};

// Hash-based grouping & aggregation physical breaker (`group_by` and
// `aggregates` evaluate against `children[0]->schema`).
// Emits `[group_by..., aggregates..., grouping_funcs...]`.
struct PhysicalHashAggNode : PhysicalPlanNode {
  std::vector<std::unique_ptr<PhysicalExpr>> group_by;
  std::vector<PhysicalAggSpec> aggregates;
  std::vector<std::vector<size_t>> grouping_sets;
  std::vector<std::vector<size_t>> grouping_func_args;

  PhysicalHashAggNode(std::vector<std::unique_ptr<PhysicalExpr>> gb,
                      std::vector<PhysicalAggSpec> aggs,
                      std::vector<ColumnSchema> out_schema,
                      std::unique_ptr<PhysicalPlanNode> child,
                      std::vector<std::vector<size_t>> gsets = {},
                      std::vector<std::vector<size_t>> gfuncs = {})
      : PhysicalPlanNode(PhysicalPlanKind::HASH_AGG, std::move(out_schema)),
        group_by(std::move(gb)),
        aggregates(std::move(aggs)),
        grouping_sets(std::move(gsets)),
        grouping_func_args(std::move(gfuncs)) {
    children.push_back(std::move(child));
  }
};

// Streaming ordered grouping & aggregation physical operator (zero pipeline
// breaker, O(1) memory per group). Expects `children[0]` to deliver input rows
// ordered by a permutation of `group_by` (`key_order_perm` / `key_order_specs`)
// and emits `[group_by..., aggregates...]` on-the-fly at each group boundary
// plus the final open group in `Drain()`.
struct PhysicalStreamAggNode : PhysicalPlanNode {
  std::vector<std::unique_ptr<PhysicalExpr>> group_by;
  std::vector<PhysicalAggSpec> aggregates;
  std::vector<size_t> key_order_perm;
  std::vector<MergeKeyOrder> key_order_specs;

  PhysicalStreamAggNode(std::vector<std::unique_ptr<PhysicalExpr>> gb,
                        std::vector<PhysicalAggSpec> aggs,
                        std::vector<ColumnSchema> out_schema,
                        std::unique_ptr<PhysicalPlanNode> child,
                        std::vector<size_t> order_perm = {},
                        std::vector<MergeKeyOrder> order_specs = {})
      : PhysicalPlanNode(PhysicalPlanKind::STREAM_AGG, std::move(out_schema)),
        group_by(std::move(gb)),
        aggregates(std::move(aggs)),
        key_order_perm(std::move(order_perm)),
        key_order_specs(std::move(order_specs)) {
    children.push_back(std::move(child));
  }
};

// Blocking sort physical breaker (`order_by` keys evaluate against
// `children[0]->schema`).
struct PhysicalSortNode : PhysicalPlanNode {
  std::vector<PhysicalOrderByItem> order_by;

  PhysicalSortNode(std::vector<PhysicalOrderByItem> items,
                   std::unique_ptr<PhysicalPlanNode> child)
      : PhysicalPlanNode(PhysicalPlanKind::SORT, child->schema),
        order_by(std::move(items)) {
    children.push_back(std::move(child));
  }
};

// Bounded heap sort fusing `LIMIT` (+ optional `OFFSET`) with `SORT` so at most
// `offset + limit` rows are retained in memory (falling back to external
// `SortState` when `work_mem` is exceeded or `offset + limit` is unbounded).
struct PhysicalTopNNode : PhysicalPlanNode {
  std::vector<PhysicalOrderByItem> order_by;
  std::unique_ptr<PhysicalExpr> limit;
  std::unique_ptr<PhysicalExpr> offset;

  PhysicalTopNNode(std::vector<PhysicalOrderByItem> items,
                   std::unique_ptr<PhysicalExpr> lim,
                   std::unique_ptr<PhysicalExpr> off,
                   std::unique_ptr<PhysicalPlanNode> child)
      : PhysicalPlanNode(PhysicalPlanKind::TOP_N, child->schema),
        order_by(std::move(items)),
        limit(std::move(lim)),
        offset(std::move(off)) {
    children.push_back(std::move(child));
  }
};

// Streaming LIMIT / OFFSET slicing operator carrying optional `INT8`-coerced
// scalar expressions evaluated once at pipeline startup.
struct PhysicalLimitNode : PhysicalPlanNode {
  std::unique_ptr<PhysicalExpr> limit;
  std::unique_ptr<PhysicalExpr> offset;

  PhysicalLimitNode(std::unique_ptr<PhysicalExpr> lim,
                    std::unique_ptr<PhysicalExpr> off,
                    std::unique_ptr<PhysicalPlanNode> child)
      : PhysicalPlanNode(PhysicalPlanKind::LIMIT, child->schema),
        limit(std::move(lim)),
        offset(std::move(off)) {
    children.push_back(std::move(child));
  }
};

// Streaming partition-by-partition window function physical operator.
// Expects its input child stream to be grouped by `partition_by` and ordered
// by `order_by` (guaranteed by either upstream index/sort order or an inserted
// `PhysicalSortNode`), appending `windows[0..m-1]` after all pass-through
// child columns.
struct PhysicalWindowNode : PhysicalPlanNode {
  std::vector<std::unique_ptr<PhysicalExpr>> partition_by;
  std::vector<PhysicalOrderByItem> order_by;
  std::vector<PhysicalWindowSpec> windows;

  PhysicalWindowNode(std::vector<std::unique_ptr<PhysicalExpr>> part_by,
                     std::vector<PhysicalOrderByItem> ord_by,
                     std::vector<PhysicalWindowSpec> win_specs,
                     std::vector<ColumnSchema> out_schema,
                     std::unique_ptr<PhysicalPlanNode> child)
      : PhysicalPlanNode(PhysicalPlanKind::WINDOW, std::move(out_schema)),
        partition_by(std::move(part_by)),
        order_by(std::move(ord_by)),
        windows(std::move(win_specs)) {
    children.push_back(std::move(child));
  }
};

// Binder-free fill strategy enum for `PhysicalGapfillNode`.
enum class PhysicalGapfillFuncKind : uint8_t {
  LOCF = 0,
  INTERPOLATE = 1,
};

// One post-aggregation fill output column evaluated by `PhysicalGapfillNode`.
struct PhysicalGapfillFillSpec {
  PhysicalGapfillFuncKind func_kind = PhysicalGapfillFuncKind::LOCF;
  bool treat_null_as_missing = true;
  std::unique_ptr<PhysicalExpr> input_expr;
  LogicalType return_type{TypeId::INVALID};
  std::string col_name;
};

// Streaming time-series gapfill operator (`time_bucket_gapfill` + `locf` /
// `interpolate`). Expects input ordered by `(group_key_col_indices,
// bucket_col_idx ASC)` and lazily emits synthetic missing buckets in O(1) RAM.
struct PhysicalGapfillNode : PhysicalPlanNode {
  uint32_t bucket_col_idx = 0;
  std::vector<uint32_t> group_key_col_indices;

  std::unique_ptr<PhysicalExpr> width_expr;
  std::unique_ptr<PhysicalExpr> start_expr;
  std::unique_ptr<PhysicalExpr> finish_expr;
  std::unique_ptr<PhysicalExpr> origin_expr;
  std::unique_ptr<PhysicalExpr> offset_expr;
  std::unique_ptr<PhysicalExpr> timezone_expr;
  bool start_exclusive = false;
  bool finish_inclusive = false;

  std::vector<PhysicalGapfillFillSpec> fill_specs;
  uint32_t num_passthrough_cols = 0;

  PhysicalGapfillNode(uint32_t bucket_col,
                      std::vector<uint32_t> group_key_cols,
                      std::unique_ptr<PhysicalExpr> width,
                      std::unique_ptr<PhysicalExpr> start,
                      std::unique_ptr<PhysicalExpr> finish,
                      std::unique_ptr<PhysicalExpr> origin,
                      std::unique_ptr<PhysicalExpr> offset,
                      std::unique_ptr<PhysicalExpr> timezone, bool start_excl,
                      bool finish_incl,
                      std::vector<PhysicalGapfillFillSpec> fills,
                      std::vector<ColumnSchema> out_schema,
                      std::unique_ptr<PhysicalPlanNode> child)
      : PhysicalPlanNode(PhysicalPlanKind::GAPFILL, std::move(out_schema)),
        bucket_col_idx(bucket_col),
        group_key_col_indices(std::move(group_key_cols)),
        width_expr(std::move(width)),
        start_expr(std::move(start)),
        finish_expr(std::move(finish)),
        origin_expr(std::move(origin)),
        offset_expr(std::move(offset)),
        timezone_expr(std::move(timezone)),
        start_exclusive(start_excl),
        finish_inclusive(finish_incl),
        fill_specs(std::move(fills)),
        num_passthrough_cols(
            child != nullptr ? static_cast<uint32_t>(child->schema.size())
                             : 0u) {
    children.push_back(std::move(child));
  }
};

// Hash-partitioned O(N log K) Top-N ranking physical breaker (`ROW_NUMBER`,
// `RANK`, `DENSE_RANK` with `rank <= K`), eliminating the global `PhysicalSort`
// and spilling seamlessly via `SortRun 0` when `work_mem` is exceeded.
struct PhysicalPartitionedTopNNode : PhysicalPlanNode {
  PartitionedTopNFunc func_kind = PartitionedTopNFunc::ROW_NUMBER;
  int64_t limit_k = 1;
  std::vector<std::unique_ptr<PhysicalExpr>> partition_by;
  std::vector<PhysicalOrderByItem> order_by;

  // When true, `children[0]` already delivers rows ordered by
  // `(partition_by, order_by)` so execution runs in O(1)-RAM streaming mode
  // (zero pipeline breaker, zero hash-partition map, preserving input order).
  bool input_presorted = false;

  PhysicalPartitionedTopNNode(
      PartitionedTopNFunc fk, int64_t k,
      std::vector<std::unique_ptr<PhysicalExpr>> part_by,
      std::vector<PhysicalOrderByItem> ord_by,
      std::vector<ColumnSchema> out_schema,
      std::unique_ptr<PhysicalPlanNode> child, bool input_presorted_in = false)
      : PhysicalPlanNode(PhysicalPlanKind::PARTITIONED_TOP_N,
                         std::move(out_schema)),
        func_kind(fk),
        limit_k(k),
        partition_by(std::move(part_by)),
        order_by(std::move(ord_by)),
        input_presorted(input_presorted_in) {
    children.push_back(std::move(child));
  }
};

// Hash-based duplicate elimination physical breaker across `children[0]->schema`.
struct PhysicalDistinctNode : PhysicalPlanNode {
  explicit PhysicalDistinctNode(std::unique_ptr<PhysicalPlanNode> child)
      : PhysicalPlanNode(PhysicalPlanKind::DISTINCT, child->schema) {
    children.push_back(std::move(child));
  }
};

// Streaming ordered duplicate elimination physical operator (zero pipeline
// breaker, O(1) memory). Expects `children[0]` to deliver rows ordered by a
// permutation of all output columns and emits the first row of each distinct
// run zero-copy while preserving input ordering.
struct PhysicalSortedDistinctNode : PhysicalPlanNode {
  explicit PhysicalSortedDistinctNode(std::unique_ptr<PhysicalPlanNode> child)
      : PhysicalPlanNode(PhysicalPlanKind::SORTED_DISTINCT, child->schema) {
    children.push_back(std::move(child));
  }
};

// Materialized CTE anchor storing `children[0]` (producer) and `children[1]`
// (consumer) in `PhysicalPlanNode::children` so telemetry, index-ts checks,
// expression visitors, and EXPLAIN traverse both subplans uniformly.
struct PhysicalCteAnchorNode : PhysicalPlanNode {
  uint64_t cte_id = 0;
  std::string cte_name;
  bool is_recursive = false;

  PhysicalCteAnchorNode(uint64_t id, std::string name, bool recursive,
                        std::unique_ptr<PhysicalPlanNode> producer,
                        std::unique_ptr<PhysicalPlanNode> consumer)
      : PhysicalPlanNode(PhysicalPlanKind::CTE_ANCHOR, consumer->schema),
        cte_id(id),
        cte_name(std::move(name)),
        is_recursive(recursive) {
    children.push_back(std::move(producer));
    children.push_back(std::move(consumer));
  }
};

// Leaf scan streaming rows from `ExecContext::cte_registry->at(cte_id)`.
struct PhysicalCteScanNode : PhysicalPlanNode {
  uint64_t cte_id = 0;
  std::string cte_name;
  std::string alias;

  PhysicalCteScanNode(uint64_t id, std::string name, std::string scan_alias,
                      std::vector<ColumnSchema> out_schema)
      : PhysicalPlanNode(PhysicalPlanKind::CTE_SCAN, std::move(out_schema)),
        cte_id(id),
        cte_name(std::move(name)),
        alias(std::move(scan_alias)) {}
};

// Lazy streaming semi-naive fixpoint operator storing `children[0]` (anchor)
// and `children[1]` (recursive term) in `PhysicalPlanNode::children`.
struct PhysicalRecursiveUnionNode : PhysicalPlanNode {
  uint64_t cte_id = 0;
  std::string cte_name;
  bool union_all = true;

  PhysicalRecursiveUnionNode(uint64_t id, std::string name, bool is_union_all,
                             std::vector<ColumnSchema> out_schema,
                             std::unique_ptr<PhysicalPlanNode> anchor,
                             std::unique_ptr<PhysicalPlanNode> recursive)
      : PhysicalPlanNode(PhysicalPlanKind::RECURSIVE_UNION,
                         std::move(out_schema)),
        cte_id(id),
        cte_name(std::move(name)),
        union_all(is_union_all) {
    children.push_back(std::move(anchor));
    children.push_back(std::move(recursive));
  }
};

// Leaf scan reading the active iteration working table from
// `ExecContext::work_table_registry->at(cte_id)`.
struct PhysicalWorkTableScanNode : PhysicalPlanNode {
  uint64_t cte_id = 0;
  std::string cte_name;
  std::string alias;

  PhysicalWorkTableScanNode(uint64_t id, std::string name,
                            std::string scan_alias,
                            std::vector<ColumnSchema> out_schema)
      : PhysicalPlanNode(PhysicalPlanKind::WORK_TABLE_SCAN,
                         std::move(out_schema)),
        cte_id(id),
        cte_name(std::move(name)),
        alias(std::move(scan_alias)) {}
};

// Row-level locking physical operator (`SELECT ... FOR UPDATE / FOR SHARE`)
// with single-base-table `READ COMMITTED` EPQ refresh metadata and 1-row-per-push
// streaming mode under `LIMIT`.
struct PhysicalLockRowsNode : PhysicalPlanNode {
  std::vector<RowLockPlanTarget> targets;
  bool single_base_table_epq = false;
  std::vector<std::pair<uint32_t, uint32_t>> epq_base_col_map;
  std::unique_ptr<PhysicalExpr> epq_filter_predicate;
  bool single_row_streaming = false;

  PhysicalLockRowsNode(std::vector<RowLockPlanTarget> lock_targets,
                       bool single_epq,
                       std::vector<std::pair<uint32_t, uint32_t>> epq_cols,
                       std::unique_ptr<PhysicalExpr> epq_pred,
                       bool streaming_for_limit,
                       std::unique_ptr<PhysicalPlanNode> child)
      : PhysicalPlanNode(PhysicalPlanKind::LOCK_ROWS, child->schema),
        targets(std::move(lock_targets)),
        single_base_table_epq(single_epq),
        epq_base_col_map(std::move(epq_cols)),
        epq_filter_predicate(std::move(epq_pred)),
        single_row_streaming(streaming_for_limit) {
    children.push_back(std::move(child));
  }
};

// Table insertion sink enforcing NOT NULL / PK / unique constraints and
// buffering writes + secondary index entries into the active `Transaction`.
struct PhysicalInsertNode : PhysicalPlanNode {
  std::shared_ptr<const TableCatalogEntry> table;
  std::vector<uint32_t> column_indices;

  bool has_returning = false;
  std::optional<PhysicalOnConflict> on_conflict;
  std::vector<PhysicalCheckConstraint> check_constraints;
  std::vector<CompiledGeneratedCol> generated_cols;
  std::vector<CompiledInlineIndex> inline_indexes;
  std::shared_ptr<const PhysicalFkCascadeExprMap> fk_cascade_exprs;

  PhysicalInsertNode(
      std::shared_ptr<const TableCatalogEntry> tbl,
      std::vector<uint32_t> col_indices,
      std::unique_ptr<PhysicalPlanNode> child, bool returning_flag = false,
      std::vector<ColumnSchema> out_schema = {},
      std::optional<PhysicalOnConflict> conflict_clause = std::nullopt,
      std::vector<PhysicalCheckConstraint> checks = {},
      std::shared_ptr<const PhysicalFkCascadeExprMap> fk_cascades = nullptr,
      std::vector<CompiledGeneratedCol> gen_cols = {},
      std::vector<CompiledInlineIndex> inline_idxs = {})
      : PhysicalPlanNode(PhysicalPlanKind::INSERT, std::move(out_schema)),
        table(std::move(tbl)),
        column_indices(std::move(col_indices)),
        has_returning(returning_flag),
        on_conflict(std::move(conflict_clause)),
        check_constraints(std::move(checks)),
        generated_cols(std::move(gen_cols)),
        inline_indexes(std::move(inline_idxs)),
        fk_cascade_exprs(std::move(fk_cascades)) {
    children.push_back(std::move(child));
  }
};

// Table update sink evaluating `assignments` over target (and optional `FROM`)
// child rows and atomically maintaining PK + secondary/unique index entries.
// When `has_returning == true`, acts as a pipeline breaker emitting updated
// target user-visible columns (plus any joined `FROM` columns listed in
// `extra_returning_col_slots`) to an enclosing `PhysicalProjectionNode`.
struct PhysicalUpdateNode : PhysicalPlanNode {
  std::shared_ptr<const TableCatalogEntry> table;
  std::vector<PhysicalUpdateAssignment> assignments;
  std::unique_ptr<PhysicalExpr> where_predicate;
  bool has_returning = false;
  bool has_from_clause = false;
  std::vector<uint32_t> target_col_slots;
  std::vector<uint32_t> extra_returning_col_slots;
  std::vector<PhysicalCheckConstraint> check_constraints;
  std::vector<CompiledGeneratedCol> generated_cols;
  std::vector<CompiledInlineIndex> inline_indexes;
  std::shared_ptr<const PhysicalFkCascadeExprMap> fk_cascade_exprs;
  // Per-table-column skip-detoast mask matching the mask stamped on the target
  // table scan (`size() == table->columns.size()` or empty). When non-zero for
  // an unmodified column `c`, `PhysicalUpdate` preserves `old_raw_row`'s cell
  // verbatim and validates `NOT NULL` against `old_raw_row` instead of the
  // scan's placeholder `NULL`.
  std::vector<uint8_t> skip_detoast_columns;
  // Physical slot in the input `DataChunk` carrying the concrete child
  // partition's `table_id` (`INT4`) when `table->IsPartitionedParent()`, or
  // `UINT32_MAX` for non-partitioned / single-child tables.
  uint32_t partition_id_col_slot = UINT32_MAX;

  PhysicalUpdateNode(
      std::shared_ptr<const TableCatalogEntry> tbl,
      std::vector<PhysicalUpdateAssignment> assigns,
      std::unique_ptr<PhysicalPlanNode> child,
      std::unique_ptr<PhysicalExpr> where_pred = nullptr,
      bool returning_flag = false, std::vector<ColumnSchema> out_schema = {},
      bool from_clause_flag = false, std::vector<uint32_t> target_slots = {},
      std::vector<uint32_t> extra_ret_slots = {},
      std::vector<PhysicalCheckConstraint> checks = {},
      std::shared_ptr<const PhysicalFkCascadeExprMap> fk_cascades = nullptr,
      std::vector<CompiledGeneratedCol> gen_cols = {},
      std::vector<CompiledInlineIndex> inline_idxs = {})
      : PhysicalPlanNode(PhysicalPlanKind::UPDATE, std::move(out_schema)),
        table(std::move(tbl)),
        assignments(std::move(assigns)),
        where_predicate(std::move(where_pred)),
        has_returning(returning_flag),
        has_from_clause(from_clause_flag),
        target_col_slots(std::move(target_slots)),
        extra_returning_col_slots(std::move(extra_ret_slots)),
        check_constraints(std::move(checks)),
        generated_cols(std::move(gen_cols)),
        inline_indexes(std::move(inline_idxs)),
        fk_cascade_exprs(std::move(fk_cascades)) {
    children.push_back(std::move(child));
  }
};

// Table deletion sink removing PK + all secondary/unique index entries for
// every target row emitted upstream (with optional `USING` join).
// When `has_returning == true`, acts as a pipeline breaker emitting deleted
// target user-visible columns (plus any joined `USING` columns listed in
// `extra_returning_col_slots`) to an enclosing `PhysicalProjectionNode`.
struct PhysicalDeleteNode : PhysicalPlanNode {
  std::shared_ptr<const TableCatalogEntry> table;
  std::unique_ptr<PhysicalExpr> where_predicate;
  bool has_returning = false;
  bool has_from_clause = false;
  std::vector<uint32_t> target_col_slots;
  std::vector<uint32_t> extra_returning_col_slots;
  std::vector<CompiledInlineIndex> inline_indexes;
  std::shared_ptr<const PhysicalFkCascadeExprMap> fk_cascade_exprs;
  // Physical slot in the input `DataChunk` carrying the concrete child
  // partition's `table_id` (`INT4`) when `table->IsPartitionedParent()`, or
  // `UINT32_MAX` for non-partitioned / single-child tables.
  uint32_t partition_id_col_slot = UINT32_MAX;

  PhysicalDeleteNode(
      std::shared_ptr<const TableCatalogEntry> tbl,
      std::unique_ptr<PhysicalPlanNode> child,
      std::unique_ptr<PhysicalExpr> where_pred = nullptr,
      bool returning_flag = false, std::vector<ColumnSchema> out_schema = {},
      bool from_clause_flag = false, std::vector<uint32_t> target_slots = {},
      std::vector<uint32_t> extra_ret_slots = {},
      std::shared_ptr<const PhysicalFkCascadeExprMap> fk_cascades = nullptr,
      std::vector<CompiledInlineIndex> inline_idxs = {})
      : PhysicalPlanNode(PhysicalPlanKind::DELETE, std::move(out_schema)),
        table(std::move(tbl)),
        where_predicate(std::move(where_pred)),
        has_returning(returning_flag),
        has_from_clause(from_clause_flag),
        target_col_slots(std::move(target_slots)),
        extra_returning_col_slots(std::move(extra_ret_slots)),
        inline_indexes(std::move(inline_idxs)),
        fk_cascade_exprs(std::move(fk_cascades)) {
    children.push_back(std::move(child));
  }
};

// Exhaustively visits every top-level `PhysicalExpr` attached to `node` (all 34
// `PhysicalPlanKind` variants, with no `default:` so `-Wswitch` catches new
// operator kinds at compile time).
//
// Critical Invariant for Standalone Specs:
//   `PhysicalAggSpec` and `PhysicalWindowSpec` do NOT inherit from
//   `PhysicalExpr`; therefore `HASH_AGG`, `STREAM_AGG`, and `WINDOW` explicitly
//   visit every `agg.{args, filter_expr}` and
//   `win.{args, filter_expr, frame.start.offset, frame.end.offset}` so EXPLAIN,
//   telemetry, plan-cache MVCC checks, and parallel safety discover nested
//   subqueries and volatile expressions everywhere.
//
// When `include_epq_predicates == false` (used by `FormatExplainTree`), hidden
// READ COMMITTED EPQ re-evaluation copies (`LockRows::epq_filter_predicate`,
// `Update::where_predicate`, `Delete::where_predicate`) are skipped because
// their visible counterparts already live on the child `PhysicalFilterNode`.
// When `include_epq_predicates == true` (used by `PipelineTelemetryTable`),
// EPQ shadow subplans are registered as well.
template <typename Fn>
void ForEachPhysicalNodeExpr(const PhysicalPlanNode& node, Fn&& fn,
                             bool include_epq_predicates = false) {
  auto visit = [&](const PhysicalExpr* expr) {
    if (expr != nullptr) {
      fn(*expr);
    }
  };

  switch (node.kind) {
    case PhysicalPlanKind::SEQ_SCAN:
    case PhysicalPlanKind::VIRTUAL_SCAN:
    case PhysicalPlanKind::UNION:
    case PhysicalPlanKind::SET_OP:
    case PhysicalPlanKind::CTE_ANCHOR:
    case PhysicalPlanKind::CTE_SCAN:
    case PhysicalPlanKind::RECURSIVE_UNION:
    case PhysicalPlanKind::WORK_TABLE_SCAN:
    case PhysicalPlanKind::DISTINCT:
    case PhysicalPlanKind::SORTED_DISTINCT:
      return;

    case PhysicalPlanKind::PARTITION_APPEND: {
      const auto& pa = static_cast<const PhysicalPartitionAppendNode&>(node);
      for (const DynamicPruneClause& clause : pa.dynamic_prune_clauses) {
        for (const auto& rhs : clause.rhs_exprs) {
          visit(rhs.get());
        }
      }
      return;
    }

    case PhysicalPlanKind::INSERT: {
      const auto& ins = static_cast<const PhysicalInsertNode&>(node);
      if (ins.on_conflict.has_value()) {
        for (const PhysicalUpdateAssignment& a : ins.on_conflict->assignments) {
          visit(a.value.get());
        }
        visit(ins.on_conflict->where_expr.get());
      }
      for (const PhysicalCheckConstraint& chk : ins.check_constraints) {
        visit(chk.expr.get());
      }
      return;
    }

    case PhysicalPlanKind::INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalIndexScanNode&>(node);
      for (const PhysicalIndexScanRange& rng : scan.spec.ranges) {
        for (const auto& e : rng.eq_prefix_exprs) {
          visit(e.get());
        }
        if (rng.range_low.has_value()) {
          visit(rng.range_low->expr.get());
        }
        if (rng.range_high.has_value()) {
          visit(rng.range_high->expr.get());
        }
      }
      return;
    }

    case PhysicalPlanKind::MULTI_INDEX_SCAN: {
      const auto& ms = static_cast<const PhysicalMultiIndexScanNode&>(node);
      for (const PhysicalIndexScanSpec& br : ms.branches) {
        for (const PhysicalIndexScanRange& rng : br.ranges) {
          for (const auto& e : rng.eq_prefix_exprs) {
            visit(e.get());
          }
          if (rng.range_low.has_value()) {
            visit(rng.range_low->expr.get());
          }
          if (rng.range_high.has_value()) {
            visit(rng.range_high->expr.get());
          }
        }
      }
      if (include_epq_predicates) {
        visit(ms.fallback_predicate.get());
      }
      return;
    }

    case PhysicalPlanKind::VECTOR_INDEX_SCAN: {
      const auto& vs = static_cast<const PhysicalVectorIndexScanNode&>(node);
      visit(vs.query_vec_expr.get());
      visit(vs.residual_filter.get());
      return;
    }

    case PhysicalPlanKind::BM25_INDEX_SCAN: {
      const auto& bs = static_cast<const PhysicalBm25IndexScanNode&>(node);
      visit(bs.query_expr.get());
      visit(bs.residual_filter.get());
      return;
    }

    case PhysicalPlanKind::TRIGRAM_INDEX_SCAN: {
      const auto& ts = static_cast<const PhysicalTrigramIndexScanNode&>(node);
      for (const auto& branch : ts.pattern_dnf) {
        for (const TrigramPatternAtom& atom : branch) {
          visit(atom.pattern_expr.get());
        }
      }
      visit(ts.query_expr.get());
      visit(ts.threshold_expr.get());
      visit(ts.residual_filter.get());
      return;
    }

    case PhysicalPlanKind::GIN_INDEX_SCAN: {
      const auto& gs = static_cast<const PhysicalGinIndexScanNode&>(node);
      auto visit_gin = [&](auto& self, const GinScanExpr& ge) -> void {
        if (ge.kind == GinScanExprKind::PREDICATE) {
          visit(ge.rhs_expr.get());
          visit(ge.vars_expr.get());
          visit(ge.silent_expr.get());
          return;
        }
        for (const GinScanExpr& child : ge.children) {
          self(self, child);
        }
      };
      visit_gin(visit_gin, gs.gin_expr);
      visit(gs.residual_filter.get());
      return;
    }

    case PhysicalPlanKind::SPATIAL_INDEX_SCAN: {
      const auto& ss = static_cast<const PhysicalSpatialIndexScanNode&>(node);
      for (const auto& branch : ss.predicate_dnf) {
        for (const SpatialPredicateAtom& atom : branch) {
          visit(atom.query_geom_expr.get());
          visit(atom.radius_expr.get());
        }
      }
      visit(ss.knn_query_expr.get());
      for (const SpatialPredicateAtom& atom : ss.knn_window_atoms) {
        visit(atom.query_geom_expr.get());
        visit(atom.radius_expr.get());
      }
      visit(ss.residual_filter.get());
      return;
    }

    case PhysicalPlanKind::TABLE_FUNC: {
      const auto& tf = static_cast<const PhysicalTableFuncNode&>(node);
      for (const auto& arg : tf.args) {
        visit(arg.get());
      }
      return;
    }

    case PhysicalPlanKind::JSON_TABLE: {
      const auto& jt = static_cast<const PhysicalJsonTableNode&>(node);
      visit(jt.context_expr.get());
      for (const PhysicalJsonPassingArg& p : jt.passing) {
        visit(p.expr.get());
      }
      auto walk_plan = [&](auto& self,
                           const PhysicalJsonTablePlanNode* plan) -> void {
        if (plan == nullptr) {
          return;
        }
        for (const PhysicalJsonTableColumn& col : plan->columns) {
          visit(col.on_empty_expr.get());
          visit(col.on_error_expr.get());
        }
        for (const auto& child : plan->nested_children) {
          self(self, child.get());
        }
      };
      walk_plan(walk_plan, jt.root_plan.get());
      return;
    }

    case PhysicalPlanKind::VALUES: {
      const auto& vals = static_cast<const PhysicalValuesNode&>(node);
      for (const auto& row : vals.rows) {
        for (const auto& cell : row) {
          visit(cell.get());
        }
      }
      return;
    }

    case PhysicalPlanKind::FILTER: {
      const auto& f = static_cast<const PhysicalFilterNode&>(node);
      visit(f.predicate.get());
      return;
    }

    case PhysicalPlanKind::PROJECTION: {
      const auto& p = static_cast<const PhysicalProjectionNode&>(node);
      for (const auto& e : p.expressions) {
        visit(e.get());
      }
      return;
    }

    case PhysicalPlanKind::HASH_JOIN: {
      const auto& hj = static_cast<const PhysicalHashJoinNode&>(node);
      const size_t pair_count =
          std::min(hj.build_keys.size(), hj.probe_keys.size());
      for (size_t i = 0; i < pair_count; ++i) {
        visit(hj.build_keys[i].get());
        visit(hj.probe_keys[i].get());
      }
      for (size_t i = pair_count; i < hj.build_keys.size(); ++i) {
        visit(hj.build_keys[i].get());
      }
      for (size_t i = pair_count; i < hj.probe_keys.size(); ++i) {
        visit(hj.probe_keys[i].get());
      }
      visit(hj.residual_condition.get());
      visit(hj.mark_test_expr.get());
      return;
    }

    case PhysicalPlanKind::MERGE_JOIN: {
      const auto& mj = static_cast<const PhysicalMergeJoinNode&>(node);
      const size_t pair_count =
          std::min(mj.left_keys.size(), mj.right_keys.size());
      for (size_t i = 0; i < pair_count; ++i) {
        visit(mj.left_keys[i].get());
        visit(mj.right_keys[i].get());
      }
      for (size_t i = pair_count; i < mj.left_keys.size(); ++i) {
        visit(mj.left_keys[i].get());
      }
      for (size_t i = pair_count; i < mj.right_keys.size(); ++i) {
        visit(mj.right_keys[i].get());
      }
      visit(mj.residual_condition.get());
      return;
    }

    case PhysicalPlanKind::RANGE_JOIN: {
      const auto& rj = static_cast<const PhysicalRangeJoinNode&>(node);
      const size_t pair_count =
          std::min(rj.build_equi_keys.size(), rj.probe_equi_keys.size());
      for (size_t i = 0; i < pair_count; ++i) {
        visit(rj.build_equi_keys[i].get());
        visit(rj.probe_equi_keys[i].get());
      }
      for (size_t i = pair_count; i < rj.build_equi_keys.size(); ++i) {
        visit(rj.build_equi_keys[i].get());
      }
      for (size_t i = pair_count; i < rj.probe_equi_keys.size(); ++i) {
        visit(rj.probe_equi_keys[i].get());
      }
      visit(rj.probe_range_key.get());
      visit(rj.build_lo_key.get());
      visit(rj.build_hi_key.get());
      visit(rj.residual_condition.get());
      return;
    }

    case PhysicalPlanKind::SPATIAL_JOIN: {
      const auto& sj = static_cast<const PhysicalSpatialJoinNode&>(node);
      visit(sj.build_geom_expr.get());
      visit(sj.probe_geom_expr.get());
      visit(sj.probe_radius_expr.get());
      visit(sj.residual_condition.get());
      return;
    }

    case PhysicalPlanKind::ASOF_JOIN: {
      const auto& aj = static_cast<const PhysicalAsOfJoinNode&>(node);
      const size_t pair_count =
          std::min(aj.left_equi_keys.size(), aj.right_equi_keys.size());
      for (size_t i = 0; i < pair_count; ++i) {
        visit(aj.left_equi_keys[i].get());
        visit(aj.right_equi_keys[i].get());
      }
      for (size_t i = pair_count; i < aj.left_equi_keys.size(); ++i) {
        visit(aj.left_equi_keys[i].get());
      }
      for (size_t i = pair_count; i < aj.right_equi_keys.size(); ++i) {
        visit(aj.right_equi_keys[i].get());
      }
      visit(aj.left_asof_key.get());
      visit(aj.right_asof_key.get());
      return;
    }

    case PhysicalPlanKind::NESTED_LOOP_JOIN: {
      const auto& nlj = static_cast<const PhysicalNestedLoopJoinNode&>(node);
      visit(nlj.condition.get());
      visit(nlj.mark_test_expr.get());
      return;
    }

    case PhysicalPlanKind::DEPENDENT_JOIN: {
      const auto& dj = static_cast<const PhysicalDependentJoinNode&>(node);
      visit(dj.condition.get());
      visit(dj.mark_test_expr.get());
      return;
    }

    case PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
      const auto& inlj =
          static_cast<const PhysicalIndexNestedLoopJoinNode&>(node);
      visit(inlj.inner_residual_filter.get());
      visit(inlj.residual_condition.get());
      return;
    }

    case PhysicalPlanKind::HASH_AGG: {
      const auto& agg = static_cast<const PhysicalHashAggNode&>(node);
      for (const auto& g : agg.group_by) {
        visit(g.get());
      }
      for (const PhysicalAggSpec& a : agg.aggregates) {
        for (const auto& arg : a.args) {
          visit(arg.get());
        }
        for (const PhysicalOrderByItem& ob : a.order_by) {
          visit(ob.expr.get());
        }
        visit(a.filter_expr.get());
      }
      return;
    }

    case PhysicalPlanKind::STREAM_AGG: {
      const auto& agg = static_cast<const PhysicalStreamAggNode&>(node);
      for (const auto& g : agg.group_by) {
        visit(g.get());
      }
      for (const PhysicalAggSpec& a : agg.aggregates) {
        for (const auto& arg : a.args) {
          visit(arg.get());
        }
        for (const PhysicalOrderByItem& ob : a.order_by) {
          visit(ob.expr.get());
        }
        visit(a.filter_expr.get());
      }
      return;
    }

    case PhysicalPlanKind::GAPFILL: {
      const auto& gf = static_cast<const PhysicalGapfillNode&>(node);
      visit(gf.width_expr.get());
      visit(gf.start_expr.get());
      visit(gf.finish_expr.get());
      visit(gf.origin_expr.get());
      visit(gf.offset_expr.get());
      visit(gf.timezone_expr.get());
      for (const PhysicalGapfillFillSpec& fs : gf.fill_specs) {
        visit(fs.input_expr.get());
      }
      return;
    }

    case PhysicalPlanKind::WINDOW: {
      const auto& win = static_cast<const PhysicalWindowNode&>(node);
      for (const auto& p : win.partition_by) {
        visit(p.get());
      }
      for (const PhysicalOrderByItem& ob : win.order_by) {
        visit(ob.expr.get());
      }
      for (const PhysicalWindowSpec& w : win.windows) {
        for (const auto& arg : w.args) {
          visit(arg.get());
        }
        visit(w.filter_expr.get());
        visit(w.frame.start.offset.get());
        visit(w.frame.end.offset.get());
      }
      return;
    }

    case PhysicalPlanKind::PARTITIONED_TOP_N: {
      const auto& ptn = static_cast<const PhysicalPartitionedTopNNode&>(node);
      for (const auto& p : ptn.partition_by) {
        visit(p.get());
      }
      for (const PhysicalOrderByItem& ob : ptn.order_by) {
        visit(ob.expr.get());
      }
      return;
    }

    case PhysicalPlanKind::SORT: {
      const auto& s = static_cast<const PhysicalSortNode&>(node);
      for (const PhysicalOrderByItem& ob : s.order_by) {
        visit(ob.expr.get());
      }
      return;
    }

    case PhysicalPlanKind::TOP_N: {
      const auto& t = static_cast<const PhysicalTopNNode&>(node);
      for (const PhysicalOrderByItem& ob : t.order_by) {
        visit(ob.expr.get());
      }
      visit(t.limit.get());
      visit(t.offset.get());
      return;
    }

    case PhysicalPlanKind::LIMIT: {
      const auto& lim = static_cast<const PhysicalLimitNode&>(node);
      visit(lim.limit.get());
      visit(lim.offset.get());
      return;
    }

    case PhysicalPlanKind::LOCK_ROWS: {
      if (include_epq_predicates) {
        const auto& lr = static_cast<const PhysicalLockRowsNode&>(node);
        visit(lr.epq_filter_predicate.get());
      }
      return;
    }

    case PhysicalPlanKind::UPDATE: {
      const auto& upd = static_cast<const PhysicalUpdateNode&>(node);
      for (const PhysicalUpdateAssignment& a : upd.assignments) {
        visit(a.value.get());
      }
      for (const PhysicalCheckConstraint& chk : upd.check_constraints) {
        visit(chk.expr.get());
      }
      if (include_epq_predicates) {
        visit(upd.where_predicate.get());
      }
      return;
    }

    case PhysicalPlanKind::DELETE: {
      if (include_epq_predicates) {
        const auto& del = static_cast<const PhysicalDeleteNode&>(node);
        visit(del.where_predicate.get());
      }
      return;
    }
  }
}

}  // namespace rocksql
