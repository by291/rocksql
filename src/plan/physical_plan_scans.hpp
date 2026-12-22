#pragma once

// =============================================================================
// plan/physical_plan_scans.hpp — Physical Scan, Source, SetOp & Filter Nodes
// =============================================================================
//
// Declares all table/index/sidecar scan, row source, partition append, set
// operation, filter, and projection physical plan nodes. This is the sole
// `physical_plan_*.hpp` sub-header depending on `pg_catalog_virtual.hpp`,
// `table_function.hpp`, `trigram_dnf.hpp`, and `jsonpath::CompiledJsonPath`.
// =============================================================================

#include <cstddef>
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
#include "plan/physical_plan_base.hpp"
#include "plan/plan_types.hpp"
#include "text/trigram_dnf.hpp"

namespace rocksql {

namespace jsonpath {
class CompiledJsonPath;
}  // namespace jsonpath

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
  KNN_TOPK =
      1,  // Best-First iterative exact KNN (`<->` / ST_Distance / ST_DistanceSphere)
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
  std::unique_ptr<PhysicalExpr>
      radius_expr;  // Non-null only for DWITHIN / DWITHIN_SPHERE

  [[nodiscard]] SpatialPredicateAtom Clone() const;
};

// Native multi-version STR-Tree spatial index scan (`USING gist`) accelerating
// 2D bounding-box, topological, distance-within DNF predicate scans
// (`PREDICATE_FILTER`) and Best-First Euclidean/Spherical nearest-neighbor
// queries (`KNN_TOPK`) with MVCC/RYOW/SSI parity and transparent full-table
// exact fallback.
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

}  // namespace rocksql
