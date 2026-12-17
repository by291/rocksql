#pragma once

// =============================================================================
// execution/operators/spatial_index_scan.hpp — MVCC STR-Tree Spatial Index Scan
// =============================================================================
//
// Declares `PhysicalSpatialIndexScan`, the vectorized leaf `PhysicalSource`
// executing `PhysicalSpatialIndexScanNode` (`USING gist` / `USING rtree`):
//   - `PREDICATE_FILTER`: evaluates constant or parameterized (`$1`) 2D BBox,
//     topological, `ST_DWithin`, and `ST_DWithinSphere` DNF predicates via
//     `SpatialSegment` (`StrTree::QueryBBox` + leaf `BBoxContains`/`BBoxEquals`
//     tightness filters) + `SpatialDeltaStore` + O(W) RYOW overlay, followed
//     by batched `Transaction::MultiGet` MVCC verification and `PreparedGeometry`
//     Refine (or zero-column `COUNT(*)` existence fast path for pure `&&`).
//   - `KNN_TOPK`: executes exact Best-First iterative filtered nearest-neighbor
//     search for both Euclidean (`<->` / `ST_Distance`) and WGS84 spherical
//     (`ST_DistanceSphere`) metrics using `StrTreeKnnCursor` merged with
//     `SpatialDeltaStore` + RYOW, optional `knn_window_atoms` clipping +
//     `max_dist_cap` early stop, `PreparedGeometryHandle` query caching, and
//     `NULLS LAST` / `EMPTY` plan-invariance fallback.
//   - Enforces 100% `SeqScan` semantic & `SQLSTATE 22023` parity (no-eager-fault
//     `NaN`/out-of-range coordinate handling, `NULL`-radius strictness,
//     `ST_Equals` on `EMPTY`, and mixed-SRID/bounds table parity gate),
//     `SERIALIZABLE` SSI prefix locking, and transparent exact fallback on
//     historical `TRUNCATE` generations, timeout, eviction, or resync.
//
// Compile-Firewall Invariant:
//   Zero includes of `sidecar_scan_helper.hpp`, `spatial_index/*`, `txn/txn.hpp`,
//   `execution/perf_profiler.hpp`, or `<geos_c.h>`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/expression_executor.hpp"
#include "execution/operator_base.hpp"
#include "plan/physical_expr.hpp"
#include "plan/physical_plan.hpp"

namespace rocksql {

class Transaction;

namespace detail {
struct PipelineTelemetryTable;
}  // namespace detail

class PhysicalSpatialIndexScan final : public PhysicalSource {
 public:
  PhysicalSpatialIndexScan(
      std::shared_ptr<const TableCatalogEntry> table, IndexCatalogEntry index,
      uint32_t indexed_col_idx, SpatialScanMode mode,
      std::vector<std::vector<SpatialPredicateAtom>> predicate_dnf,
      bool index_path_exact_bbox_only, SpatialKnnMetric knn_metric,
      std::unique_ptr<PhysicalExpr> knn_query_expr,
      std::vector<SpatialPredicateAtom> knn_window_atoms, uint64_t limit,
      uint64_t offset, bool emit_distance_col, bool col_is_not_null,
      bool filter_excludes_empty, std::vector<uint32_t> projected_col_indices,
      std::unique_ptr<PhysicalExpr> residual_filter, const Transaction* txn,
      const ExecContext* exec_ctx,
      detail::PipelineTelemetryTable* telemetry = nullptr,
      const PhysicalPlanNode* plan_node = nullptr);

  ~PhysicalSpatialIndexScan() noexcept override = default;

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] size_t PreferredBatchCapacity() const noexcept override;

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;

  void Close() noexcept override;

  struct ResultRow {
    std::vector<Value> projected_vals;
    bool metric_is_null = false;
    double metric = 0.0;
    std::string logical_pk;
  };

 private:
  friend struct SpatialScanExecutionAccess;

  // Strict weak ordering matching PostgreSQL `ORDER BY dist ASC NULLS LAST`
  // (`finite < NaN < NULL`, deterministic ascending `logical_pk` tie-breaker).
  [[nodiscard]] static bool ResultRowLess(const ResultRow& a,
                                          const ResultRow& b) noexcept;

  [[nodiscard]] Status ExecuteSearch();

  // Scans the table prefix via `RunFullTableFallbackScan`, applies
  // `residual_filter_`, and executes exact Mode 1 filtering or Mode 2 bounded
  // Top-K distance evaluation.
  [[nodiscard]] Status ExecuteExactFallback(bool query_is_null,
                                            std::string_view query_rsg1);

  void FlushTelemetry() noexcept;

  std::shared_ptr<const TableCatalogEntry> table_;
  IndexCatalogEntry index_;
  uint32_t indexed_col_idx_ = 0;
  SpatialScanMode mode_ = SpatialScanMode::PREDICATE_FILTER;

  std::vector<std::vector<SpatialPredicateAtom>> predicate_dnf_;
  bool index_path_exact_bbox_only_ = false;

  SpatialKnnMetric knn_metric_ = SpatialKnnMetric::EUCLIDEAN;
  std::unique_ptr<PhysicalExpr> knn_query_expr_;
  std::vector<SpatialPredicateAtom> knn_window_atoms_;
  uint64_t limit_ = 0;
  uint64_t offset_ = 0;
  bool emit_distance_col_ = false;
  bool col_is_not_null_ = false;
  bool filter_excludes_empty_ = false;

  std::vector<uint32_t> projected_col_indices_;
  // Declared BEFORE `filter_exec_` so `filter_exec_` destructs first.
  std::unique_ptr<PhysicalExpr> residual_filter_;

  const Transaction* txn_ = nullptr;
  const ExecContext* exec_ctx_ = nullptr;
  detail::PipelineTelemetryTable* telemetry_ = nullptr;
  const PhysicalPlanNode* plan_node_ = nullptr;

  std::vector<LogicalType> full_schema_types_;
  std::vector<uint32_t> all_col_indices_;
  std::vector<LogicalType> output_types_;
  std::unique_ptr<ExpressionExecutor> filter_exec_;

  bool executed_ = false;
  bool telemetry_flushed_ = false;
  std::vector<ResultRow> results_;
  size_t emit_pos_ = 0;

  // Per-execution spatial telemetry counters reported to `EXPLAIN (ANALYZE, BUFFERS)`.
  uint64_t rtree_nodes_visited_ = 0;
  uint64_t bbox_candidates_ = 0;
  uint64_t delta_scanned_ = 0;
  uint64_t mvcc_filtered_ = 0;
  uint64_t refine_rejected_ = 0;
  bool fallback_exact_ = false;

  // Storage I/O profile counters accumulated under `ScopedRocksPerfGuard`.
  double perf_io_wait_ms_ = 0.0;
  uint64_t perf_multiget_calls_ = 0;
  uint64_t perf_multiget_keys_ = 0;
  uint64_t perf_block_cache_hits_ = 0;
  uint64_t perf_block_cache_misses_ = 0;
  uint64_t perf_storage_bytes_read_ = 0;
};

}  // namespace rocksql
