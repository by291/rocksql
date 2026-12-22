// =============================================================================
// optimizer/cbo/cost_model_logical.cpp — Logical Plan & Shared Operator Cost Model
// =============================================================================
//
// Implements shared operator cost primitives (SeqScan, IndexScan, MultiIndex,
// INLJ, HashJoin, MergeJoin, HashAgg, StreamAgg, Sort, TopN, Limit, row-width
// estimation) and position-independent logical plan cost/cardinality estimation.
// =============================================================================

#include "optimizer/cbo/cost_model.hpp"
#include "optimizer/cbo/cost_model_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr_utils.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "common/obs/logging.hpp"
#include "function/scalar_function.hpp"
#include "optimizer/analysis/expr_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/cbo/selectivity_estimator.hpp"
#include "optimizer/optimizer.hpp"
#include "plan/physical_expr_visitor.hpp"

namespace rocksql {

namespace cost_detail {

// Returns `true` iff `expr` contains a nested subquery or a `VOLATILE` scalar
// function, matching `Pipeline::CanParallelizePipeline()`'s safety barrier.
bool HasUnsafeParallelExpr(const BoundExpr* expr) {
  return optimizer_detail::ExprHasVolatileOrSubquery(expr);
}

bool HasUnsafeParallelExpr(const PhysicalExpr* expr) {
  return optimizer_detail::ExprHasVolatileOrSubquery(expr);
}

// Mirrors `ForEachPhysicalNodeExpr` for `LogicalAggregate` / `PhysicalHashAgg`.
bool HasUnsafeAggExpr(
    const std::vector<std::unique_ptr<BoundExpr>>& group_by,
    const std::vector<std::unique_ptr<BoundAggExpr>>& aggregates) {
  for (const auto& g : group_by) {
    if (HasUnsafeParallelExpr(g.get())) {
      return true;
    }
  }
  for (const auto& a : aggregates) {
    if (HasUnsafeParallelExpr(a.get())) {
      return true;
    }
  }
  return false;
}

bool HasUnsafeAggExpr(
    const std::vector<std::unique_ptr<PhysicalExpr>>& group_by,
    const std::vector<PhysicalAggSpec>& aggregates) {
  for (const auto& g : group_by) {
    if (HasUnsafeParallelExpr(g.get())) {
      return true;
    }
  }
  for (const PhysicalAggSpec& a : aggregates) {
    for (const auto& arg : a.args) {
      if (HasUnsafeParallelExpr(arg.get())) {
        return true;
      }
    }
    if (HasUnsafeParallelExpr(a.filter_expr.get())) {
      return true;
    }
    for (const auto& ob : a.order_by) {
      if (HasUnsafeParallelExpr(ob.expr.get())) {
        return true;
      }
    }
  }
  return false;
}

// Mirrors `ForEachPhysicalNodeExpr` for `SORT` and `TOP_N` nodes.
bool HasUnsafeOrderExpr(const std::vector<BoundOrderByItem>& order_by,
                        const BoundExpr* limit_expr,
                        const BoundExpr* offset_expr) {
  for (const BoundOrderByItem& item : order_by) {
    if (HasUnsafeParallelExpr(item.expr.get())) {
      return true;
    }
  }
  return HasUnsafeParallelExpr(limit_expr) ||
         HasUnsafeParallelExpr(offset_expr);
}

bool HasUnsafeOrderExpr(const std::vector<PhysicalOrderByItem>& order_by,
                        const PhysicalExpr* limit_expr,
                        const PhysicalExpr* offset_expr) {
  for (const PhysicalOrderByItem& item : order_by) {
    if (HasUnsafeParallelExpr(item.expr.get())) {
      return true;
    }
  }
  return HasUnsafeParallelExpr(limit_expr) ||
         HasUnsafeParallelExpr(offset_expr);
}

// Computes effective parallel worker degree (DOP) for an operator processing
// `work_rows` under `max_parallel_workers`, matching the `min_parallel_rows`
// threshold before parallel speedup engages.
uint32_t EffectiveParallelDop(double work_rows, uint32_t max_parallel_workers,
                              const CostParameters& params) noexcept {
  if (max_parallel_workers <= 1u || work_rows < params.min_parallel_rows) {
    return 1u;
  }
  const double min_rows = std::max(1.0, params.min_parallel_rows);
  const double raw_dop = 1.0 + std::floor(work_rows / min_rows);
  const uint32_t clamped = static_cast<uint32_t>(
      std::min(raw_dop, static_cast<double>(max_parallel_workers)));
  return std::max<uint32_t>(2u, clamped);
}

// Amdahl speedup factor for `dop` parallel workers (`1.0` for `dop <= 1`).
double AmdahlSpeedup(uint32_t dop, const CostParameters& params) noexcept {
  if (dop <= 1u) {
    return 1.0;
  }
  const double eff = std::clamp(params.parallel_efficiency, 0.05, 1.0);
  return 1.0 + static_cast<double>(dop - 1u) * eff;
}

// Returns `true` iff any aggregate expression in `aggs` uses `DISTINCT` or
// per-aggregate `ORDER BY` (disabling parallel partial-agg combining).
bool AggListHasDistinct(
    const std::vector<std::unique_ptr<BoundAggExpr>>& aggs) noexcept {
  for (const auto& a : aggs) {
    if (a != nullptr && (a->is_distinct || !a->order_by.empty())) {
      return true;
    }
  }
  return false;
}

bool AggListHasDistinct(const std::vector<PhysicalAggSpec>& aggs) noexcept {
  for (const PhysicalAggSpec& a : aggs) {
    if (a.is_distinct || !a.order_by.empty()) {
      return true;
    }
  }
  return false;
}

// Fetches persisted `TableStats` for `table` when `catalog` is non-null.
std::shared_ptr<const TableStats> LookupTableStats(
    const TableCatalogEntry* table, const CatalogView& catalog) {
  if (table == nullptr || !catalog) {
    return nullptr;
  }
  return catalog.GetTableStats(table->table_id);
}

namespace {

template <typename ExprT>
double EstimateLimitRowsT(double child_rows, const ExprT* limit_expr,
                          const ExprT* offset_expr) noexcept {
  const double offset_rows = static_cast<double>(
      CostModel::ExtractConstLimitValue(offset_expr).value_or(0));
  double rem = std::max(0.0, child_rows - offset_rows);

  if (limit_expr != nullptr) {
    if (const auto const_limit = CostModel::ExtractConstLimitValue(limit_expr);
        const_limit.has_value()) {
      rem = std::min(rem, static_cast<double>(*const_limit));
    } else {
      constexpr double kDefaultDynamicLimitRows = 10.0;
      rem = std::min(rem, kDefaultDynamicLimitRows);
    }
  }

  return rem;
}

template <typename ExprT>
CostEstimate EstimateLimitCostT(const CostEstimate& child_est,
                                const ExprT* limit_expr,
                                const ExprT* offset_expr) noexcept {
  const double rem =
      EstimateLimitRowsT(child_est.rows, limit_expr, offset_expr);
  const double child_startup =
      std::clamp(child_est.startup_cost, 0.0, std::max(0.0, child_est.cost));
  const double run_cost = std::max(0.0, child_est.cost - child_startup);

  const std::optional<int64_t> const_limit =
      CostModel::ExtractConstLimitValue(limit_expr);
  const std::optional<int64_t> const_offset =
      (offset_expr == nullptr) ? std::optional<int64_t>{0}
                               : CostModel::ExtractConstLimitValue(offset_expr);

  // Offset proration: exact fraction when constant (`0.0` if absent), or
  // PostgreSQL's `5%` heuristic for parameterized `OFFSET $n`.
  constexpr double kDefaultParamOffsetFraction = 0.05;
  double offset_rows = 0.0;
  double offset_frac = 0.0;
  if (offset_expr != nullptr) {
    if (const_offset.has_value()) {
      offset_rows = static_cast<double>(*const_offset);
      offset_frac = (child_est.rows > 0.0)
                        ? std::clamp(offset_rows / child_est.rows, 0.0, 1.0)
                        : 0.0;
    } else {
      offset_frac = kDefaultParamOffsetFraction;
      offset_rows = std::max(0.0, child_est.rows) * kDefaultParamOffsetFraction;
    }
  }

  // Without a `LIMIT` clause, all remaining child rows must still be scanned.
  if (limit_expr == nullptr) {
    return CostEstimate{rem, child_est.cost,
                        child_startup + run_cost * offset_frac};
  }

  // Fetch proration: exact `(offset + limit) / child_rows` when constant, or
  // PostgreSQL's `10%` default fetch fraction (`max(10, child_rows * 0.10)`)
  // for parameterized `LIMIT $n` so paginated Generic Plans win over Custom
  // Plans instead of pricing a full scan. Both branches yield `0.0` when
  // `child_est.rows <= 0.0`.
  double fetch_frac = 0.0;
  if (const_limit.has_value()) {
    const double fetch_d =
        std::min(std::max(0.0, child_est.rows),
                 offset_rows + static_cast<double>(*const_limit));
    fetch_frac = (child_est.rows > 0.0)
                     ? std::clamp(fetch_d / child_est.rows, 0.0, 1.0)
                     : 0.0;
  } else if (child_est.rows > 0.0) {
    constexpr double kDefaultParamLimitFraction = 0.10;
    constexpr double kMinDynamicLimitRows = 10.0;
    const double est_limit_rows = std::max(
        kMinDynamicLimitRows, child_est.rows * kDefaultParamLimitFraction);
    fetch_frac =
        std::clamp((offset_rows + est_limit_rows) / child_est.rows, 0.0, 1.0);
  }

  return CostEstimate{rem, child_startup + run_cost * fetch_frac,
                      child_startup + run_cost * offset_frac};
}

}  // namespace

double EstimateLimitRows(double child_rows, const BoundExpr* limit_expr,
                         const BoundExpr* offset_expr) noexcept {
  return EstimateLimitRowsT(child_rows, limit_expr, offset_expr);
}

double EstimateLimitRows(double child_rows, const PhysicalExpr* limit_expr,
                         const PhysicalExpr* offset_expr) noexcept {
  return EstimateLimitRowsT(child_rows, limit_expr, offset_expr);
}

CostEstimate EstimateLimitCost(const CostEstimate& child_est,
                               const BoundExpr* limit_expr,
                               const BoundExpr* offset_expr) noexcept {
  return EstimateLimitCostT(child_est, limit_expr, offset_expr);
}

CostEstimate EstimateLimitCost(const CostEstimate& child_est,
                               const PhysicalExpr* limit_expr,
                               const PhysicalExpr* offset_expr) noexcept {
  return EstimateLimitCostT(child_est, limit_expr, offset_expr);
}

}  // namespace cost_detail

namespace {

using namespace cost_detail;
using namespace optimizer_detail;

// Mirrors `ForEachPhysicalNodeExpr` for `LogicalJoin`.
bool HasUnsafeLogicalJoinExpr(const LogicalJoin& join) {
  return HasUnsafeParallelExpr(join.condition.get()) ||
         HasUnsafeParallelExpr(join.mark_test_expr.get());
}

// Returns `true` iff `join` has at least one equi-join key spanning its left
// and right inputs (and thus lowers to `HashJoin` rather than sequential NLJ).
bool LogicalJoinHasEquiKey(const LogicalJoin& join) {
  if (join.children.size() < 2 || join.children[0] == nullptr ||
      join.children[1] == nullptr) {
    return false;
  }

  const ankerl::unordered_dense::set<ColumnBinding> left_bindings(
      join.children[0]->bindings.begin(), join.children[0]->bindings.end());
  const ankerl::unordered_dense::set<ColumnBinding> right_bindings(
      join.children[1]->bindings.begin(), join.children[1]->bindings.end());

  if (join.join_type != JoinType::CROSS && join.condition != nullptr) {
    std::vector<const BoundExpr*> conjuncts;
    CollectAndConjuncts(join.condition.get(), &conjuncts);
    for (const BoundExpr* c : conjuncts) {
      if (c == nullptr || c->kind != BoundExprKind::BINARY) {
        continue;
      }
      const auto& bin = static_cast<const BoundBinaryExpr&>(*c);
      if (bin.op != BinaryOp::EQ && bin.op != BinaryOp::IS_NOT_DISTINCT_FROM) {
        continue;
      }
      ankerl::unordered_dense::set<ColumnBinding> lset;
      ankerl::unordered_dense::set<ColumnBinding> rset;
      CollectReferencedBindings(bin.left.get(), &lset);
      CollectReferencedBindings(bin.right.get(), &rset);

      auto all_in =
          [](const ankerl::unordered_dense::set<ColumnBinding>& refs,
             const ankerl::unordered_dense::set<ColumnBinding>& side) {
            return !refs.empty() && std::all_of(refs.begin(), refs.end(),
                                                [&](const ColumnBinding& b) {
                                                  return side.contains(b);
                                                });
          };
      if ((all_in(lset, left_bindings) && all_in(rset, right_bindings)) ||
          (all_in(lset, right_bindings) && all_in(rset, left_bindings))) {
        return true;
      }
    }
  }

  if (join.join_type == JoinType::MARK && join.condition == nullptr &&
      join.mark_null_aware && join.mark_test_expr != nullptr &&
      join.mark_test_expr->kind == BoundExprKind::BINARY) {
    const auto& bin = static_cast<const BoundBinaryExpr&>(*join.mark_test_expr);
    if (bin.op == BinaryOp::EQ) {
      return true;
    }
  }
  return false;
}

// Estimates the logical row width of `node` using its output schema, bindings,
// and derived `LogicalColumnStatMap`.
double EstimateLogicalOutputWidth(const LogicalPlanNode& node,
                                  LogicalPropertyDeriver& deriver) {
  const LogicalProperties& props = deriver.Derive(node);
  return CostModel::EstimateSchemaRowWidthBytes(node.schema, node.bindings,
                                                props.column_stats);
}

}  // namespace

using namespace cost_detail;
using namespace optimizer_detail;

double CostModel::EstimateSelectivity(
    const BoundExpr* predicate,
    const std::vector<ColumnStatSource>& col_sources,
    SelectivityConfig sel_cfg) {
  return optimizer_detail::EstimateSelectivityPhysical(predicate, col_sources,
                                                       sel_cfg);
}

double CostModel::EstimateSelectivity(
    const PhysicalExpr* predicate,
    const std::vector<ColumnStatSource>& col_sources,
    SelectivityConfig sel_cfg) {
  return optimizer_detail::EstimateSelectivityPhysical(predicate, col_sources,
                                                       sel_cfg);
}

double CostModel::EstimateAndConjunctsSelectivity(
    const std::vector<const BoundExpr*>& conjuncts,
    const std::vector<ColumnStatSource>& col_sources,
    SelectivityConfig sel_cfg) {
  return optimizer_detail::EstimateAndConjunctsSelectivityPhysical(
      conjuncts, col_sources, sel_cfg);
}

double CostModel::EstimateAndConjunctsSelectivity(
    const std::vector<const PhysicalExpr*>& conjuncts,
    const std::vector<ColumnStatSource>& col_sources,
    SelectivityConfig sel_cfg) {
  return optimizer_detail::EstimateAndConjunctsSelectivityPhysical(
      conjuncts, col_sources, sel_cfg);
}

double CostModel::EstimateSeqScanRows(const TableCatalogEntry& table,
                                      const CatalogView& catalog) {
  if (catalog) {
    if (const LiveTableStatsView live =
            catalog.GetLiveTableStats(table.table_id);
        live.base != nullptr) {
      return static_cast<double>(live.EffectiveRowCount());
    }
  }

  RSQL_LOG(OPTIMIZER, DEBUG, "cost_model_missing_stats_fallback",
           KV("context", "seq_scan"), KV("table_id", table.table_id),
           KV("table", table.table_name),
           KV("default_rows", kDefaultTableRows));
  return kDefaultTableRows;
}

double CostModel::WidthFactor(double row_width_bytes,
                              const CostParameters& params) noexcept {
  const double base = std::max(1.0, params.baseline_row_width_bytes);
  const double excess = std::max(0.0, (row_width_bytes - base) / base);
  return 1.0 + std::max(0.0, params.row_width_cost_weight) * excess;
}

namespace {

template <typename ExprT>
StorageAccessPath BuildIndexScanAccessPathImpl(
    const TableCatalogEntry& table, const IndexScanSpecT<ExprT>& spec,
    double scan_rows, const std::shared_ptr<const TableStats>& tbl_stats,
    bool preserve_order, std::optional<bool> is_covering_override) {
  const bool is_pk = !spec.index.has_value();
  const bool all_points = spec.AllPointLookups();
  const bool is_covering = is_covering_override.value_or(spec.is_covering);

  StorageAccessPath path;
  path.format = StorageFormat::ROW_ROCKSDB;
  path.estimated_scan_rows = std::max(0.0, scan_rows);
  path.range_count = spec.ranges.size();
  path.table_row_width_bytes =
      CostModel::EstimateTableRowWidthBytes(table, tbl_stats);
  path.preserves_order = preserve_order;
  path.supports_parallel =
      !preserve_order &&
      !(all_points && spec.ranges.size() < kMinParallelIndexPointKeys);

  if (is_pk && all_points) {
    path.kind = AccessPathKind::PK_POINT_GET;
    path.access_width_bytes = path.table_row_width_bytes;
  } else if (is_pk) {
    path.kind = AccessPathKind::PK_RANGE_SCAN;
    path.access_width_bytes = path.table_row_width_bytes;
  } else if (is_covering) {
    path.kind = AccessPathKind::SECONDARY_INDEX_COVERING;
    path.access_width_bytes =
        CostModel::EstimateIndexKeyWidthBytes(table, spec, tbl_stats);
  } else {
    path.kind = AccessPathKind::SECONDARY_INDEX_LOOKUP;
    path.access_width_bytes =
        CostModel::EstimateIndexKeyWidthBytes(table, spec, tbl_stats);
  }

  // Record partial-index compactness (`IndexStats::indexed_frac`, or a
  // conservative `0.25` pre-`ANALYZE` heuristic) so compact partial indexes
  // incur lower B-Tree seek overhead than equivalent full indexes.
  if (!is_pk && spec.index->HasPredicate()) {
    const IndexStats* is = (tbl_stats != nullptr)
                               ? tbl_stats->FindIndexStats(spec.index->index_id)
                               : nullptr;
    path.index_size_frac =
        (is != nullptr) ? std::clamp(is->indexed_frac, 0.001, 1.0) : 0.25;
  }

  return path;
}

}  // namespace

StorageAccessPath CostModel::BuildSeqScanAccessPath(
    const TableCatalogEntry& table,
    const std::vector<uint32_t>& projected_col_indices, double scan_rows,
    const std::shared_ptr<const TableStats>& tbl_stats, bool supports_parallel,
    double zone_map_skip_ratio, StorageFormat scan_format) {
  StorageAccessPath path;
  path.format = scan_format;
  path.estimated_scan_rows = std::max(0.0, scan_rows);
  path.range_count = 1;
  path.table_row_width_bytes = EstimateTableRowWidthBytes(table, tbl_stats);
  path.zone_map_skip_ratio = std::clamp(zone_map_skip_ratio, 0.0, 1.0);
  path.preserves_order = false;
  path.supports_parallel = supports_parallel;

  if (scan_format == StorageFormat::COLUMNAR_PAX) {
    path.kind = AccessPathKind::COLUMNAR_SCAN;
    path.access_width_bytes = EstimateProjectedColumnsWidthBytes(
        table, projected_col_indices, tbl_stats);
  } else {
    path.kind = AccessPathKind::ROW_SEQ_SCAN;
    path.access_width_bytes = path.table_row_width_bytes;
  }

  return path;
}

StorageAccessPath CostModel::BuildIndexScanAccessPath(
    const TableCatalogEntry& table, const IndexScanSpec& spec, double scan_rows,
    const std::shared_ptr<const TableStats>& tbl_stats, bool preserve_order,
    std::optional<bool> is_covering_override) {
  return BuildIndexScanAccessPathImpl(table, spec, scan_rows, tbl_stats,
                                      preserve_order, is_covering_override);
}

StorageAccessPath CostModel::BuildIndexScanAccessPath(
    const TableCatalogEntry& table, const PhysicalIndexScanSpec& spec,
    double scan_rows, const std::shared_ptr<const TableStats>& tbl_stats,
    bool preserve_order, std::optional<bool> is_covering_override) {
  return BuildIndexScanAccessPathImpl(table, spec, scan_rows, tbl_stats,
                                      preserve_order, is_covering_override);
}

CostEstimate CostModel::EstimateAccessPathCost(
    const StorageAccessPath& path, const CostParameters& params,
    uint32_t max_parallel_workers) noexcept {
  const double clamped = std::max(0.0, path.estimated_scan_rows);

  switch (path.kind) {
    case AccessPathKind::ROW_SEQ_SCAN: {
      const double seq_cost = clamped * params.seq_page_cost *
                              WidthFactor(path.table_row_width_bytes, params);

      // Charge `parallel_setup_cost` once at the parallel pipeline source while
      // keeping `startup_cost == 0.0` so `LIMIT K` never pays false startup
      // distortion. Never price parallel slower than sequential execution.
      if (!path.supports_parallel) {
        return CostEstimate{clamped, seq_cost, 0.0};
      }
      const uint32_t dop =
          EffectiveParallelDop(clamped, max_parallel_workers, params);
      if (dop <= 1u) {
        return CostEstimate{clamped, seq_cost, 0.0};
      }
      const double par_cost =
          params.parallel_setup_cost + seq_cost / AmdahlSpeedup(dop, params);
      return CostEstimate{clamped, std::min(seq_cost, par_cost), 0.0};
    }

    case AccessPathKind::PK_POINT_GET: {
      // Primary-key point lookups use RocksDB Bloom-filtered `DB::Get`
      // directly against the base row (no parallel speedup applied).
      const double seeks =
          static_cast<double>(std::max<size_t>(1, path.range_count));
      const double total_cost =
          seeks * params.point_get_cost +
          clamped * params.index_covering_row_cost *
              WidthFactor(path.table_row_width_bytes, params);
      const double startup_cost =
          std::min(seeks * params.point_get_cost, total_cost);
      return CostEstimate{clamped, total_cost, startup_cost};
    }

    case AccessPathKind::PK_RANGE_SCAN:
    case AccessPathKind::SECONDARY_INDEX_COVERING:
    case AccessPathKind::SECONDARY_INDEX_LOOKUP: {
      // Clustered RocksDB PK range scans read `cf_data` sequentially using
      // `table_row_width_bytes`. Covering secondary indexes scan compact
      // `cf_index` entries (`access_width_bytes`), while non-covering lookups
      // perform a random base-row lookup per matched row
      // (`table_row_width_bytes`).
      const double seeks =
          static_cast<double>(std::max<size_t>(1, path.range_count));
      double row_cost = 0.0;
      if (path.kind == AccessPathKind::PK_RANGE_SCAN) {
        row_cost = params.seq_page_cost *
                   WidthFactor(path.table_row_width_bytes, params);
      } else if (path.kind == AccessPathKind::SECONDARY_INDEX_COVERING) {
        row_cost = params.index_covering_row_cost *
                   WidthFactor(path.access_width_bytes, params);
      } else {
        // Non-covering secondary index scans read BOTH the secondary index
        // key+PK entry in `cf_index` (`access_width_bytes`) AND perform a
        // random primary-table point lookup in `cf_data`
        // (`table_row_width_bytes`). Accounting for both prevents
        // underestimating wide secondary indexes relative to `SeqScan`.
        const double cf_index_scan_cost =
            params.index_covering_row_cost *
            WidthFactor(path.access_width_bytes, params);
        const double cf_data_lookup_cost =
            params.random_page_cost *
            WidthFactor(path.table_row_width_bytes, params);
        row_cost = cf_index_scan_cost + cf_data_lookup_cost;
      }

      // Scale secondary-index seek overhead gently by `index_size_frac` for
      // partial indexes (`1.0` for all full indexes so existing costs remain
      // bit-identical), breaking ties cleanly in favor of compact partial
      // indexes over wider full indexes.
      const double seek_scale =
          (path.kind != AccessPathKind::PK_RANGE_SCAN &&
           path.index_size_frac < 1.0)
              ? (0.5 + 0.5 * std::clamp(path.index_size_frac, 0.0, 1.0))
              : 1.0;
      const double eff_seek_cost = params.index_seek_cost * seeks * seek_scale;
      const double scan_cost = clamped * row_cost + eff_seek_cost;
      double total_cost = scan_cost;

      // Apply the same Amdahl parallel speedup as `ROW_SEQ_SCAN` for eligible
      // multi-worker range scans.
      if (path.supports_parallel) {
        const uint32_t dop =
            EffectiveParallelDop(clamped, max_parallel_workers, params);
        if (dop > 1u) {
          const double par_cost = params.parallel_setup_cost +
                                  scan_cost / AmdahlSpeedup(dop, params);
          total_cost = std::min(scan_cost, par_cost);
        }
      }

      const double startup_cost = std::min(eff_seek_cost, total_cost);
      return CostEstimate{clamped, total_cost, startup_cost};
    }

    case AccessPathKind::COLUMNAR_SCAN: {
      // Columnar/PAX scans scale linearly with projected column width (without
      // `WidthFactor`'s 64B floor cliff) and discount row groups skipped by
      // min/max zone maps.
      const double effective_rows =
          clamped * std::clamp(1.0 - path.zone_map_skip_ratio, 0.0, 1.0);
      const double width_ratio = std::max(4.0, path.access_width_bytes) /
                                 std::max(1.0, params.baseline_row_width_bytes);
      double scan_cost =
          effective_rows * params.columnar_scan_row_cost * width_ratio;

      if (path.supports_parallel) {
        const uint32_t dop =
            EffectiveParallelDop(effective_rows, max_parallel_workers, params);
        if (dop > 1u) {
          const double par_cost = params.parallel_setup_cost +
                                  scan_cost / AmdahlSpeedup(dop, params);
          scan_cost = std::min(scan_cost, par_cost);
        }
      }

      const double total_cost =
          scan_cost + params.columnar_rowgroup_overhead_cost;
      const double startup_cost =
          std::min(params.columnar_rowgroup_overhead_cost, total_cost);
      return CostEstimate{clamped, total_cost, startup_cost};
    }
  }

  return CostEstimate{clamped, 0.0, 0.0};
}

double CostModel::EstimateSeqScanCost(double table_rows,
                                      const CostParameters& params,
                                      double row_width_bytes,
                                      uint32_t max_parallel_workers) noexcept {
  StorageAccessPath path;
  path.format = StorageFormat::ROW_ROCKSDB;
  path.kind = AccessPathKind::ROW_SEQ_SCAN;
  path.estimated_scan_rows = table_rows;
  path.table_row_width_bytes = row_width_bytes;
  path.access_width_bytes = row_width_bytes;
  path.supports_parallel = true;
  return EstimateAccessPathCost(path, params, max_parallel_workers).cost;
}

double CostModel::EstimateIndexScanCost(
    double est_rows, bool no_extra_lookup, size_t range_count,
    const CostParameters& params, bool is_pk_point_get,
    double table_width_bytes, double index_width_bytes, bool is_pk_range,
    uint32_t max_parallel_workers) noexcept {
  StorageAccessPath path;
  path.format = StorageFormat::ROW_ROCKSDB;
  path.estimated_scan_rows = est_rows;
  path.range_count = range_count;
  path.table_row_width_bytes = table_width_bytes;
  path.supports_parallel = true;

  if (is_pk_point_get) {
    path.kind = AccessPathKind::PK_POINT_GET;
    path.access_width_bytes = table_width_bytes;
  } else if (is_pk_range) {
    path.kind = AccessPathKind::PK_RANGE_SCAN;
    path.access_width_bytes = table_width_bytes;
  } else if (no_extra_lookup) {
    path.kind = AccessPathKind::SECONDARY_INDEX_COVERING;
    path.access_width_bytes = index_width_bytes;
  } else {
    path.kind = AccessPathKind::SECONDARY_INDEX_LOOKUP;
    path.access_width_bytes = index_width_bytes;
  }

  return EstimateAccessPathCost(path, params, max_parallel_workers).cost;
}

double CostModel::EstimateMultiIndexScanCost(
    MultiIndexCombineOp combine_op, const std::vector<double>& branch_rows,
    const std::vector<size_t>& branch_range_counts, double combined_rows,
    bool zero_col_projection, const CostParameters& params,
    double table_width_bytes) noexcept {
  double collect_cost = 0.0;
  double sum_rows = 0.0;
  for (size_t i = 0; i < branch_rows.size(); ++i) {
    const double br = std::max(0.0, branch_rows[i]);
    const size_t rc = (i < branch_range_counts.size())
                          ? std::max<size_t>(1, branch_range_counts[i])
                          : 1;
    collect_cost += params.index_seek_cost * static_cast<double>(rc) +
                    br * params.index_covering_row_cost;
    sum_rows += br;
  }

  const double combine_cost =
      (combine_op == MultiIndexCombineOp::BITMAP_OR)
          ? (sum_rows * std::log2(std::max(2.0, sum_rows)) * 0.1)
          : (sum_rows * 0.15);

  const double fetch_cost =
      zero_col_projection
          ? 0.0
          : (std::max(0.0, combined_rows) * (params.random_page_cost * 0.75) *
             WidthFactor(table_width_bytes, params));

  return collect_cost + combine_cost + fetch_cost;
}

namespace {

template <typename ExprT>
double EstimateIndexSpecSelectivityT(const TableCatalogEntry& table,
                                     const IndexScanSpecT<ExprT>& spec,
                                     const CatalogView& catalog,
                                     SelectivityConfig sel_cfg) {
  if (spec.ranges.empty()) {
    return 0.0;
  }

  LiveTableStatsView live_stats;
  if (catalog) {
    live_stats = catalog.GetLiveTableStats(table.table_id);
  }
  const uint64_t eff_rows = live_stats.EffectiveRowCount();
  const bool has_valid_stats = (live_stats.base != nullptr && eff_rows > 0);
  if (!has_valid_stats) {
    RSQL_LOG(OPTIMIZER, DEBUG, "cost_model_missing_stats_fallback",
             KV("context", "index_scan"), KV("table_id", table.table_id),
             KV("table", table.table_name),
             KV("default_rows", CostModel::kDefaultTableRows));
  }
  const double base_rows = has_valid_stats ? static_cast<double>(eff_rows)
                                           : CostModel::kDefaultTableRows;

  std::vector<uint32_t> key_cols;
  if (spec.index.has_value()) {
    key_cols.reserve(spec.index->key_columns.size());
    for (const IndexColumnDef& kc : spec.index->key_columns) {
      key_cols.push_back(kc.is_expression ? UINT32_MAX : kc.col_idx);
    }
  } else {
    key_cols = table.pk_col_indices;
  }

  const IndexCatalogEntry* idx_ptr =
      spec.index.has_value() ? &(*spec.index) : nullptr;
  double fail_prob = 1.0;
  for (const IndexScanRangeT<ExprT>& rng : spec.ranges) {
    const double rng_sel = optimizer_detail::EstimateSingleRangeSelectivity(
        table, key_cols, rng, live_stats.base, base_rows, sel_cfg,
        live_stats.base != nullptr ? &live_stats : nullptr, idx_ptr);
    fail_prob *= (1.0 - rng_sel);
  }
  double combined_sel = std::clamp(1.0 - fail_prob, 0.0, 1.0);

  // Scale partial-index range selectivity by `IndexStats::indexed_frac` (or a
  // conservative `0.25` pre-`ANALYZE` heuristic). For expression keys inside a
  // partial index, `EstimateSingleRangeSelectivity` computes the conditional
  // probability `P(key in range | pred)` over `indexed_row_count`, so
  // multiplying by `indexed_frac = P(pred)` yields exact table-level
  // selectivity `P(pred AND key in range)` without double-counting.
  if (idx_ptr != nullptr && idx_ptr->HasPredicate()) {
    const IndexStats* is =
        (live_stats.base != nullptr)
            ? live_stats.base->FindIndexStats(idx_ptr->index_id)
            : nullptr;
    const double part_frac =
        (is != nullptr) ? std::clamp(is->indexed_frac, 0.0, 1.0) : 0.25;
    combined_sel = std::clamp(combined_sel * part_frac, 0.0, 1.0);
  }
  return combined_sel;
}

template <typename ExprT>
double EstimateInljPerProbeRowsT(const TableCatalogEntry& table,
                                 const IndexScanSpecT<ExprT>& spec,
                                 const CatalogView& catalog,
                                 SelectivityConfig sel_cfg) {
  if (spec.ranges.empty()) {
    return 0.0;
  }

  const double base_rows = CostModel::EstimateSeqScanRows(table, catalog);
  const bool has_stats = (static_cast<bool>(catalog) &&
                          catalog.GetTableStats(table.table_id) != nullptr);

  double sel = 0.0;
  if (has_stats) {
    sel =
        CostModel::EstimateIndexSpecSelectivity(table, spec, catalog, sel_cfg);
  } else {
    double fail_prob = 1.0;
    for (const IndexScanRangeT<ExprT>& rng : spec.ranges) {
      double r_sel = 1.0;
      if (rng.is_point_lookup) {
        r_sel = 1.0 / std::max(1.0, base_rows);
      } else {
        for (size_t i = 0; i < rng.eq_prefix_exprs.size(); ++i) {
          r_sel *= CostModel::kDefaultEqSelectivity;
        }
        if (rng.range_low.has_value() || rng.range_high.has_value()) {
          r_sel *= CostModel::kDefaultRangeSelectivity;
        }
      }
      fail_prob *= (1.0 - std::clamp(r_sel, 0.0, 1.0));
    }
    sel = std::clamp(1.0 - fail_prob, 0.0, 1.0);
  }

  double per_probe = base_rows * sel;
  if (spec.AllPointLookups()) {
    per_probe = std::min(per_probe, static_cast<double>(spec.ranges.size()));
  }
  return std::max(0.0, per_probe);
}

template <typename ExprT>
[[nodiscard]] bool IsBkaPointLookupSpecT(
    const TableCatalogEntry& table,
    const IndexScanSpecT<ExprT>& spec) noexcept {
  if (spec.ranges.size() != 1u) {
    return false;
  }
  const IndexScanRangeT<ExprT>& rng = spec.ranges[0];
  if (!rng.is_point_lookup || rng.range_low.has_value() ||
      rng.range_high.has_value() || rng.eq_prefix_exprs.empty()) {
    return false;
  }
  if (!spec.index.has_value()) {
    return !table.has_hidden_rowid && !table.pk_col_indices.empty() &&
           rng.eq_prefix_exprs.size() == table.pk_col_indices.size();
  }
  return spec.index->IsPlainBtree() && spec.index->is_unique &&
         !spec.index->key_columns.empty() &&
         rng.eq_prefix_exprs.size() == spec.index->key_columns.size();
}

}  // namespace

double CostModel::EstimateIndexSpecSelectivity(const TableCatalogEntry& table,
                                               const IndexScanSpec& spec,
                                               const CatalogView& catalog,
                                               SelectivityConfig sel_cfg) {
  return EstimateIndexSpecSelectivityT<BoundExpr>(table, spec, catalog,
                                                  sel_cfg);
}

double CostModel::EstimateIndexSpecSelectivity(
    const TableCatalogEntry& table, const PhysicalIndexScanSpec& spec,
    const CatalogView& catalog, SelectivityConfig sel_cfg) {
  return EstimateIndexSpecSelectivityT<PhysicalExpr>(table, spec, catalog,
                                                     sel_cfg);
}

double CostModel::EstimateInljPerProbeRows(const TableCatalogEntry& table,
                                           const IndexScanSpec& spec,
                                           const CatalogView& catalog,
                                           SelectivityConfig sel_cfg) {
  return EstimateInljPerProbeRowsT<BoundExpr>(table, spec, catalog, sel_cfg);
}

double CostModel::EstimateInljPerProbeRows(const TableCatalogEntry& table,
                                           const PhysicalIndexScanSpec& spec,
                                           const CatalogView& catalog,
                                           SelectivityConfig sel_cfg) {
  return EstimateInljPerProbeRowsT<PhysicalExpr>(table, spec, catalog, sel_cfg);
}

bool CostModel::IsInljBkaPointLookup(const TableCatalogEntry& table,
                                     const IndexScanSpec& spec) noexcept {
  return IsBkaPointLookupSpecT<BoundExpr>(table, spec);
}

bool CostModel::IsInljBkaPointLookup(
    const TableCatalogEntry& table,
    const PhysicalIndexScanSpec& spec) noexcept {
  return IsBkaPointLookupSpecT<PhysicalExpr>(table, spec);
}

double CostModel::EstimateInljCost(
    const CostEstimate& outer_est, double per_probe_inner_rows,
    bool inner_no_extra_lookup, size_t inner_range_count, double out_rows,
    bool has_residual_filter, const CostParameters& params,
    double inner_table_width_bytes, double inner_index_width_bytes,
    bool is_bka_point_lookup) noexcept {
  const double outer_rows = std::max(0.0, outer_est.rows);
  const double clamped_inner = std::max(0.0, per_probe_inner_rows);
  const double seeks =
      static_cast<double>(std::max<size_t>(1, inner_range_count));
  const double residual_extra =
      has_residual_filter ? params.inlj_residual_row_cost : 0.0;

  double inner_rows_cost = 0.0;
  if (!inner_no_extra_lookup) {
    // Non-covering secondary index lookup: random PK lookup per matched row.
    const double row_factor =
        params.random_page_cost * WidthFactor(inner_table_width_bytes, params) +
        residual_extra;
    inner_rows_cost = clamped_inner * row_factor;
  } else if (is_bka_point_lookup) {
    // Full-key BKA point lookup (PK or covering unique secondary index):
    // batched sorted MultiGet + Bloom filter — unchanged from baseline.
    const double row_factor = params.index_covering_row_cost *
                                  WidthFactor(inner_index_width_bytes, params) +
                              residual_extra;
    inner_rows_cost = clamped_inner * row_factor;
  } else {
    // Non-BKA clustered-PK prefix or covering secondary-index range seek:
    // the first matched row per seek pays random SST block read/decompression
    // (`random_page_cost * WidthFactor`), while subsequent contiguous rows
    // within the same seek pay `index_covering_row_cost * WidthFactor`.
    const double wf = WidthFactor(inner_index_width_bytes, params);
    const double first_rows = std::min(clamped_inner, seeks);
    const double cont_rows = std::max(0.0, clamped_inner - first_rows);
    inner_rows_cost =
        first_rows * (params.random_page_cost * wf + residual_extra) +
        cont_rows * (params.index_covering_row_cost * wf + residual_extra);
  }

  const double setup_per_seek = is_bka_point_lookup
                                    ? params.inlj_probe_setup_cost
                                    : params.inlj_range_probe_setup_cost;
  const double per_probe_cost = inner_rows_cost + setup_per_seek * seeks;
  return outer_est.cost + outer_rows * per_probe_cost +
         std::max(0.0, out_rows) * params.join_output_row_cost;
}

CostEstimate CostModel::EstimateJoinStep(
    JoinType join_type, const CostEstimate& left_est,
    const CostEstimate& right_est, const BoundExpr* condition,
    const std::vector<ColumnStatSource>& combined_sources, bool is_hash_join,
    const CostParameters& params, SelectivityConfig sel_cfg,
    const JoinCostContext* join_ctx) {
  return optimizer_detail::EstimateJoinStepPhysical(
      join_type, left_est, right_est, condition, combined_sources, is_hash_join,
      params, sel_cfg, join_ctx);
}

CostEstimate CostModel::EstimateJoinStep(
    JoinType join_type, const CostEstimate& left_est,
    const CostEstimate& right_est, const PhysicalExpr* condition,
    const std::vector<ColumnStatSource>& combined_sources, bool is_hash_join,
    const CostParameters& params, SelectivityConfig sel_cfg,
    const JoinCostContext* join_ctx) {
  return optimizer_detail::EstimateJoinStepPhysical(
      join_type, left_est, right_est, condition, combined_sources, is_hash_join,
      params, sel_cfg, join_ctx);
}

CostEstimate CostModel::EstimateLogicalPlan(const LogicalPlanNode& node,
                                            const CatalogView& catalog) {
  OptimizerContext default_ctx;
  default_ctx.catalog = catalog;
  return EstimateLogicalPlan(node, default_ctx);
}

CostEstimate CostModel::EstimateLogicalPlan(const LogicalPlanNode& node,
                                            const OptimizerContext& ctx) {
  if (ctx.logical_props == nullptr) {
    // Eagerly pre-warm a single scoped O(N) `LogicalPropertyDeriver` so all
    // `CTE_ANCHOR` / `RECURSIVE_UNION` scopes and descendant `column_stats`
    // are cached once across the entire recursive cost walk.
    LogicalPropertyDeriver local_deriver(ctx.catalog, ctx.snapshot_read_ts,
                                         ctx.cte_props,
                                         SelectivityConfigFrom(ctx));
    (void)local_deriver.Derive(node);
    OptimizerContext cached_ctx = ctx;
    cached_ctx.logical_props = &local_deriver;
    return EstimateLogicalPlan(node, cached_ctx);
  }

  const CatalogView& catalog = ctx.catalog;
  const CostParameters& params = ctx.config.cost;
  LogicalPropertyDeriver& deriver = *ctx.logical_props;

  switch (node.kind) {
    case LogicalPlanKind::GET: {
      const auto& get = static_cast<const LogicalGet&>(node);
      const LogicalProperties& props = deriver.Derive(node);
      CostEstimate est;
      if (get.table != nullptr) {
        const auto tbl_stats = LookupTableStats(get.table.get(), catalog);
        if (get.table->IsAuthoritativePax()) {
          const StorageAccessPath col_path = BuildSeqScanAccessPath(
              *get.table, get.projected_col_indices, props.estimated_rows,
              tbl_stats, /*supports_parallel=*/true,
              /*zone_map_skip_ratio=*/0.0, StorageFormat::COLUMNAR_PAX);
          est = EstimateAccessPathCost(col_path, params,
                                       ctx.config.max_parallel_workers);
        } else {
          const StorageAccessPath row_path = BuildSeqScanAccessPath(
              *get.table, get.projected_col_indices, props.estimated_rows,
              tbl_stats, /*supports_parallel=*/true,
              /*zone_map_skip_ratio=*/0.0, StorageFormat::ROW_ROCKSDB);
          est = EstimateAccessPathCost(row_path, params,
                                       ctx.config.max_parallel_workers);

          if (get.table->HasReadyColumnarReplica() &&
              ctx.config.toggles.enable_columnar_scan) {
            const StorageAccessPath col_path = BuildSeqScanAccessPath(
                *get.table, get.projected_col_indices, props.estimated_rows,
                tbl_stats, /*supports_parallel=*/true,
                /*zone_map_skip_ratio=*/0.0, StorageFormat::COLUMNAR_PAX);
            const CostEstimate col_est = EstimateAccessPathCost(
                col_path, params, ctx.config.max_parallel_workers);
            if (col_est.cost < est.cost) {
              est = col_est;
            }
          }
        }
      } else {
        est =
            CostEstimate{props.estimated_rows,
                         EstimateSeqScanCost(props.estimated_rows, params, 64.0,
                                             ctx.config.max_parallel_workers),
                         0.0};
      }
      if (!ctx.config.toggles.enable_seqscan) {
        est.cost += params.disable_cost;
      }
      return est;
    }

    case LogicalPlanKind::VIRTUAL_SCAN: {
      const LogicalProperties& props = deriver.Derive(node);
      return CostEstimate{props.estimated_rows,
                          EstimateSeqScanCost(props.estimated_rows, params)};
    }

    case LogicalPlanKind::VALUES: {
      const LogicalProperties& props = deriver.Derive(node);
      return CostEstimate{props.estimated_rows, props.estimated_rows * 0.5,
                          0.0};
    }

    case LogicalPlanKind::TABLE_FUNC:
    case LogicalPlanKind::JSON_TABLE: {
      const LogicalProperties& props = deriver.Derive(node);
      return CostEstimate{props.estimated_rows, props.estimated_rows * 0.5,
                          0.0};
    }

    case LogicalPlanKind::CTE_SCAN:
    case LogicalPlanKind::WORK_TABLE_SCAN: {
      const LogicalProperties& props = deriver.Derive(node);
      return CostEstimate{props.estimated_rows, props.estimated_rows * 0.1,
                          0.0};
    }

    case LogicalPlanKind::CTE_ANCHOR: {
      const auto& anc = static_cast<const LogicalCteAnchor&>(node);
      if (anc.children.size() < 2 || anc.children[0] == nullptr ||
          anc.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const CostEstimate pe = EstimateLogicalPlan(*anc.children[0], ctx);
      CteLogicalPropertiesMap scoped_ctes;
      if (ctx.cte_props != nullptr) {
        scoped_ctes = *ctx.cte_props;
      }
      scoped_ctes.cte_producers[anc.cte_id] = CteProducerProperties{
          deriver.Derive(*anc.children[0]), anc.children[0]->bindings};
      OptimizerContext cons_ctx = ctx;
      cons_ctx.cte_props = &scoped_ctes;
      const CostEstimate ce = EstimateLogicalPlan(*anc.children[1], cons_ctx);
      return CostEstimate{ce.rows, pe.cost + ce.cost,
                          pe.cost + ce.startup_cost};
    }

    case LogicalPlanKind::RECURSIVE_UNION: {
      const auto& ru = static_cast<const LogicalRecursiveUnion&>(node);
      if (ru.children.size() < 2 || ru.children[0] == nullptr ||
          ru.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const CostEstimate ae = EstimateLogicalPlan(*ru.children[0], ctx);
      LogicalProperties wt_props;
      const LogicalProperties& anc_props = deriver.Derive(*ru.children[0]);
      wt_props.estimated_rows = anc_props.estimated_rows;
      wt_props.known_empty = anc_props.known_empty;
      wt_props.column_stats = anc_props.column_stats;
      ClearPinnedConstantsLogical(&wt_props.column_stats);

      CteLogicalPropertiesMap scoped_ctes;
      if (ctx.cte_props != nullptr) {
        scoped_ctes = *ctx.cte_props;
      }
      scoped_ctes.work_table_producers[ru.cte_id] =
          CteProducerProperties{std::move(wt_props), ru.children[0]->bindings};
      OptimizerContext rec_ctx = ctx;
      rec_ctx.cte_props = &scoped_ctes;
      const CostEstimate re = EstimateLogicalPlan(*ru.children[1], rec_ctx);
      const LogicalProperties& self_props = deriver.Derive(node);
      return CostEstimate{self_props.estimated_rows, ae.cost + re.cost * 10.0,
                          ae.startup_cost};
    }

    case LogicalPlanKind::GAPFILL: {
      const auto& gf = static_cast<const LogicalGapfill&>(node);
      if (gf.children.empty() || gf.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const CostEstimate ce = EstimateLogicalPlan(*gf.children[0], ctx);
      const double gf_cpu =
          std::max(ce.rows, 1.0) * 1.1 *
          static_cast<double>(std::max<size_t>(1, gf.fill_specs.size()));
      return CostEstimate{std::max(ce.rows, 1.0), ce.cost + gf_cpu,
                          ce.startup_cost};
    }

    case LogicalPlanKind::WINDOW: {
      const auto& win = static_cast<const LogicalWindow&>(node);
      if (win.children.empty() || win.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const CostEstimate ce = EstimateLogicalPlan(*win.children[0], ctx);
      const double win_cpu =
          ce.rows * 1.2 *
          static_cast<double>(std::max<size_t>(1, win.windows.size()));
      return CostEstimate{ce.rows, ce.cost + win_cpu, ce.startup_cost};
    }

    case LogicalPlanKind::PARTITIONED_TOP_N: {
      const auto& ptn = static_cast<const LogicalPartitionedTopN&>(node);
      if (ptn.children.empty() || ptn.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const CostEstimate ce = EstimateLogicalPlan(*ptn.children[0], ctx);
      const LogicalProperties& self_props = deriver.Derive(node);
      const double row_width =
          EstimateLogicalOutputWidth(*ptn.children[0], deriver);
      return EstimatePartitionedTopNCost(
          ce, self_props.estimated_rows, ptn.limit_k, row_width,
          ctx.config.work_mem_bytes, params,
          /*input_presorted=*/false, !ptn.partition_by.empty());
    }

    case LogicalPlanKind::SET_OP: {
      const auto& s = static_cast<const LogicalSetOp&>(node);
      if (s.children.size() < 2 || s.children[0] == nullptr ||
          s.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const CostEstimate le = EstimateLogicalPlan(*s.children[0], ctx);
      const CostEstimate re = EstimateLogicalPlan(*s.children[1], ctx);
      const LogicalProperties& self_props = deriver.Derive(node);
      const double total = le.cost + re.cost + (le.rows + re.rows) * 1.5;
      return CostEstimate{self_props.estimated_rows, total, total};
    }

    case LogicalPlanKind::UNION: {
      double total_rows = 0.0;
      double total_cost = 0.0;
      double first_startup = 0.0;
      bool saw_child = false;
      for (const auto& ch : node.children) {
        if (ch != nullptr) {
          const CostEstimate ce = EstimateLogicalPlan(*ch, ctx);
          if (!saw_child) {
            first_startup = ce.startup_cost;
            saw_child = true;
          }
          total_rows += ce.rows;
          total_cost += ce.cost;
        }
      }
      return CostEstimate{total_rows, total_cost + total_rows * 0.05,
                          first_startup};
    }

    case LogicalPlanKind::FILTER: {
      const auto& filter = static_cast<const LogicalFilter&>(node);
      if (filter.children.empty() || filter.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const CostEstimate child_est =
          EstimateLogicalPlan(*filter.children[0], ctx);
      const LogicalProperties& self_props = deriver.Derive(node);
      return CostEstimate{self_props.estimated_rows,
                          child_est.cost + child_est.rows * 0.1,
                          child_est.startup_cost};
    }

    case LogicalPlanKind::PROJECTION: {
      const auto& proj = static_cast<const LogicalProjection&>(node);
      if (proj.children.empty() || proj.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const CostEstimate child_est =
          EstimateLogicalPlan(*proj.children[0], ctx);
      return CostEstimate{child_est.rows,
                          child_est.cost + child_est.rows * 0.05,
                          child_est.startup_cost};
    }

    case LogicalPlanKind::SUBQUERY: {
      if (node.children.empty() || node.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0};
      }
      return EstimateLogicalPlan(*node.children[0], ctx);
    }

    case LogicalPlanKind::JOIN: {
      const auto& join = static_cast<const LogicalJoin&>(node);
      if (join.children.size() < 2 || join.children[0] == nullptr ||
          join.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0};
      }
      const CostEstimate l_est = EstimateLogicalPlan(*join.children[0], ctx);
      const CostEstimate r_est = EstimateLogicalPlan(*join.children[1], ctx);
      LogicalColumnStatMap combined_stats =
          deriver.Derive(*join.children[0]).column_stats;
      const LogicalColumnStatMap& r_stats =
          deriver.Derive(*join.children[1]).column_stats;
      for (const auto& [b, src] : r_stats) {
        combined_stats.emplace(b, src);
      }

      const bool has_equi = LogicalJoinHasEquiKey(join);
      const bool unsafe_join_expr = HasUnsafeLogicalJoinExpr(join);
      JoinCostContext join_ctx;
      join_ctx.catalog = catalog;
      join_ctx.snapshot_read_ts = ctx.snapshot_read_ts;
      join_ctx.work_mem_bytes = ctx.config.work_mem_bytes;
      join_ctx.max_parallel_workers = ctx.config.max_parallel_workers;
      join_ctx.left_width_bytes =
          EstimateLogicalOutputWidth(*join.children[0], deriver);
      join_ctx.right_width_bytes =
          EstimateLogicalOutputWidth(*join.children[1], deriver);
      join_ctx.left_parallel_eligible =
          !unsafe_join_expr &&
          LogicalSubtreeHasParallelSource(*join.children[0], &ctx);
      join_ctx.right_parallel_eligible =
          !unsafe_join_expr &&
          LogicalSubtreeHasParallelSource(*join.children[1], &ctx);
      CostEstimate est = EstimateLogicalJoinStep(
          join.join_type, l_est, r_est, join.condition.get(), combined_stats,
          has_equi, params, SelectivityConfigFrom(ctx), &join_ctx);
      if (deriver.Derive(node).known_empty) {
        est.rows = 0.0;
      }
      return est;
    }

    case LogicalPlanKind::DEPENDENT_JOIN: {
      const auto& dj = static_cast<const LogicalDependentJoin&>(node);
      if (dj.children.size() < 2 || dj.children[0] == nullptr ||
          dj.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0};
      }
      const CostEstimate l_est = EstimateLogicalPlan(*dj.children[0], ctx);
      const CostEstimate r_est = EstimateLogicalPlan(*dj.children[1], ctx);
      const LogicalProperties& self_props = deriver.Derive(node);
      const double cost = l_est.cost + l_est.rows * std::max(1.0, r_est.cost);
      return CostEstimate{self_props.estimated_rows, cost};
    }

    case LogicalPlanKind::AGGREGATE: {
      const auto& agg = static_cast<const LogicalAggregate&>(node);
      if (agg.children.empty() || agg.children[0] == nullptr) {
        return CostEstimate{1.0, 1.0, 1.0};
      }
      const CostEstimate child_est = EstimateLogicalPlan(*agg.children[0], ctx);
      const size_t set_count =
          agg.grouping_sets.empty() ? 1 : agg.grouping_sets.size();
      const LogicalProperties& self_props = deriver.Derive(node);
      const bool has_distinct_agg = AggListHasDistinct(agg.aggregates);
      const double out_width = EstimateLogicalOutputWidth(agg, deriver);
      const double child_width =
          EstimateLogicalOutputWidth(*agg.children[0], deriver);
      const bool child_par =
          !HasUnsafeAggExpr(agg.group_by, agg.aggregates) &&
          LogicalSubtreeHasParallelSource(*agg.children[0], &ctx);
      return EstimateHashAggCost(
          child_est, self_props.estimated_rows, set_count, has_distinct_agg,
          out_width, child_width, ctx.config.work_mem_bytes,
          ctx.config.max_parallel_workers, child_par, params);
    }

    case LogicalPlanKind::SORT: {
      const auto& sort = static_cast<const LogicalSort&>(node);
      if (sort.children.empty() || sort.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const CostEstimate child_est =
          EstimateLogicalPlan(*sort.children[0], ctx);
      const double sort_width =
          EstimateLogicalOutputWidth(*sort.children[0], deriver);
      const bool child_par =
          !HasUnsafeOrderExpr(sort.order_by, nullptr, nullptr) &&
          LogicalSubtreeHasParallelSource(*sort.children[0], &ctx);
      return EstimateSortCost(child_est, params, sort_width,
                              ctx.config.work_mem_bytes,
                              ctx.config.max_parallel_workers, child_par);
    }

    case LogicalPlanKind::LIMIT: {
      const auto& lim = static_cast<const LogicalLimit&>(node);
      if (lim.children.empty() || lim.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }

      // Maintain parity with `LowerLogicalNode(LIMIT)` -> `PhysicalTopNNode`:
      // recognize BOTH Pattern 1 `LogicalLimit(LogicalSort(X))` and Pattern 2
      // `LogicalLimit(StripProjection(LogicalSort(X)))` where `StripProjection`
      // projects pure `BoundColumnRefExpr`s over `sort->bindings`.
      const LogicalSort* fused_sort = nullptr;
      bool has_strip_proj = false;
      if (lim.children[0]->kind == LogicalPlanKind::SORT) {
        fused_sort = static_cast<const LogicalSort*>(lim.children[0].get());
      } else if (lim.children[0]->kind == LogicalPlanKind::PROJECTION) {
        const auto* proj =
            static_cast<const LogicalProjection*>(lim.children[0].get());
        if (proj->children.size() == 1 && proj->children[0] != nullptr &&
            proj->children[0]->kind == LogicalPlanKind::SORT) {
          const auto* inner_sort =
              static_cast<const LogicalSort*>(proj->children[0].get());
          ankerl::unordered_dense::set<ColumnBinding> sort_binding_set(
              inner_sort->bindings.begin(), inner_sort->bindings.end());
          bool all_strip_refs = true;
          for (const auto& e : proj->expressions) {
            if (e == nullptr || e->kind != BoundExprKind::COLUMN_REF) {
              all_strip_refs = false;
              break;
            }
            const auto& ref = static_cast<const BoundColumnRefExpr&>(*e);
            if (!ref.binding.IsValid() ||
                !sort_binding_set.contains(ref.binding)) {
              all_strip_refs = false;
              break;
            }
          }
          if (all_strip_refs) {
            fused_sort = inner_sort;
            has_strip_proj = true;
          }
        }
      }

      if (fused_sort != nullptr && !fused_sort->children.empty() &&
          fused_sort->children[0] != nullptr) {
        const auto const_limit = ExtractConstLimitValue(lim.limit.get());
        const auto const_offset =
            (lim.offset == nullptr) ? std::optional<int64_t>{0}
                                    : ExtractConstLimitValue(lim.offset.get());
        if (const_limit.has_value() && const_offset.has_value()) {
          if (*const_limit == 0) {
            return CostEstimate{0.0, 0.0, 0.0};
          }
          const LogicalPlanNode& sort_input = *fused_sort->children[0];
          const CostEstimate input_est = EstimateLogicalPlan(sort_input, ctx);
          const double fetch_k = static_cast<double>(*const_offset) +
                                 static_cast<double>(*const_limit);
          const double topn_width =
              EstimateLogicalOutputWidth(sort_input, deriver);
          const bool child_par =
              !HasUnsafeOrderExpr(fused_sort->order_by, lim.limit.get(),
                                  lim.offset.get()) &&
              LogicalSubtreeHasParallelSource(sort_input, &ctx);
          CostEstimate heap_est = EstimateTopNHeapCost(
              input_est, fetch_k, params, topn_width, ctx.config.work_mem_bytes,
              ctx.config.max_parallel_workers, child_par);
          const LogicalProperties& self_props = deriver.Derive(node);
          heap_est.rows = self_props.estimated_rows;
          if (has_strip_proj) {
            heap_est.cost += heap_est.rows * 0.05;
          }
          return heap_est;
        }
      }

      const CostEstimate child_est = EstimateLogicalPlan(*lim.children[0], ctx);
      CostEstimate est =
          EstimateLimitCost(child_est, lim.limit.get(), lim.offset.get());
      const LogicalProperties& self_props = deriver.Derive(node);
      est.rows = self_props.estimated_rows;
      return est;
    }

    case LogicalPlanKind::DISTINCT: {
      const auto& dist = static_cast<const LogicalDistinct&>(node);
      if (dist.children.empty() || dist.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const CostEstimate child_est =
          EstimateLogicalPlan(*dist.children[0], ctx);
      const LogicalProperties& self_props = deriver.Derive(node);
      const double dist_width =
          EstimateLogicalOutputWidth(*dist.children[0], deriver);
      const bool child_par =
          LogicalSubtreeHasParallelSource(*dist.children[0], &ctx);
      return EstimateDistinctCost(child_est, self_props.estimated_rows,
                                  dist_width, ctx.config.work_mem_bytes,
                                  ctx.config.max_parallel_workers, child_par,
                                  params);
    }

    case LogicalPlanKind::LOCK_ROWS: {
      if (node.children.empty() || node.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const CostEstimate child_est =
          EstimateLogicalPlan(*node.children[0], ctx);
      return CostEstimate{child_est.rows,
                          child_est.cost + child_est.rows * 0.25,
                          child_est.startup_cost};
    }

    case LogicalPlanKind::INSERT:
    case LogicalPlanKind::UPDATE:
    case LogicalPlanKind::DELETE: {
      if (node.children.empty() || node.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0};
      }
      const CostEstimate child_est =
          EstimateLogicalPlan(*node.children[0], ctx);
      return CostEstimate{child_est.rows,
                          child_est.cost + child_est.rows * 2.0};
    }
  }

  return CostEstimate{1.0, 1.0};
}

// -----------------------------------------------------------------------------
// Position-Independent Logical Column-Binding Cost Estimation
// -----------------------------------------------------------------------------

double CostModel::EstimateLogicalSelectivity(
    const BoundExpr* predicate, const LogicalColumnStatMap& col_sources,
    SelectivityConfig sel_cfg) {
  return optimizer_detail::EstimateSelectivityLogical(predicate, col_sources,
                                                      sel_cfg);
}

double CostModel::EstimateLogicalAndConjunctsSelectivity(
    const std::vector<const BoundExpr*>& conjuncts,
    const LogicalColumnStatMap& col_sources, SelectivityConfig sel_cfg) {
  return optimizer_detail::EstimateAndConjunctsSelectivityLogical(
      conjuncts, col_sources, sel_cfg);
}

LogicalColumnStatMap CostModel::ResolveLogicalColumnStatMap(
    const LogicalPlanNode& node, const OptimizerContext& ctx) {
  if (ctx.logical_props != nullptr) {
    return ctx.logical_props->Derive(node).column_stats;
  }
  LogicalPropertyDeriver deriver(ctx.catalog, ctx.snapshot_read_ts,
                                 ctx.cte_props, SelectivityConfigFrom(ctx));
  return deriver.Derive(node).column_stats;
}

LogicalColumnStatMap CostModel::ResolveLogicalColumnStatMap(
    const LogicalPlanNode& node, const CatalogView& catalog) {
  OptimizerContext default_ctx;
  default_ctx.catalog = catalog;
  return ResolveLogicalColumnStatMap(node, default_ctx);
}

CostEstimate CostModel::EstimateLogicalJoinStep(
    JoinType join_type, const CostEstimate& left_est,
    const CostEstimate& right_est, const BoundExpr* condition,
    const LogicalColumnStatMap& combined_sources, bool is_hash_join,
    const CostParameters& params, SelectivityConfig sel_cfg,
    const JoinCostContext* join_ctx) {
  return optimizer_detail::EstimateJoinStepLogical(
      join_type, left_est, right_est, condition, combined_sources, is_hash_join,
      params, sel_cfg, join_ctx);
}

CostEstimate CostModel::EstimateLogicalJoinBaseline(
    JoinType join_type, const CostEstimate& left_est,
    const CostEstimate& right_est, const BoundExpr* condition,
    const LogicalColumnStatMap& combined_sources, bool has_equi,
    const OptimizerConfig& cfg, bool has_null_safe_equi,
    const JoinCostContext* join_ctx,
    std::optional<SelectivityConfig> sel_cfg_override) {
  const CostParameters& params = cfg.cost;
  const SelectivityConfig sel_cfg = sel_cfg_override.has_value()
                                        ? *sel_cfg_override
                                        : SelectivityConfigFrom(cfg);
  if (!has_equi) {
    CostEstimate nlj_est = EstimateLogicalJoinStep(
        join_type, left_est, right_est, condition, combined_sources,
        /*is_hash_join=*/false, params, sel_cfg, join_ctx);
    if (!cfg.toggles.enable_nestloop) {
      nlj_est.cost += params.disable_cost;
    }
    return nlj_est;
  }

  CostEstimate hash_est = EstimateLogicalJoinStep(
      join_type, left_est, right_est, condition, combined_sources,
      /*is_hash_join=*/true, params, sel_cfg, join_ctx);
  if (cfg.toggles.enable_hashjoin) {
    return hash_est;
  }

  // HashJoin is disabled: price the cheapest enabled alternative (`MergeJoin`
  // or `NestedLoopJoin`) against penalized `HashJoin` so DP join ordering and
  // INLJ selection compare against the real fallback operator rather than a
  // disabled unpenalized `HashJoin`.
  CostEstimate best = hash_est;
  best.cost += params.disable_cost;

  CostEstimate nlj_est = EstimateLogicalJoinStep(
      join_type, left_est, right_est, condition, combined_sources,
      /*is_hash_join=*/false, params, sel_cfg, join_ctx);
  const double nlj_penalized =
      nlj_est.cost + (cfg.toggles.enable_nestloop ? 0.0 : params.disable_cost);
  if (nlj_penalized < best.cost) {
    best = nlj_est;
    best.cost = nlj_penalized;
  }

  const bool merge_allowed_kind =
      !has_null_safe_equi &&
      (join_type != JoinType::MARK && join_type != JoinType::SINGLE);
  if (merge_allowed_kind) {
    const double l_width =
        (join_ctx != nullptr) ? join_ctx->left_width_bytes : 64.0;
    const double r_width =
        (join_ctx != nullptr) ? join_ctx->right_width_bytes : 64.0;
    const uint64_t wm = (join_ctx != nullptr) ? join_ctx->work_mem_bytes : 0;
    const uint32_t max_par =
        (join_ctx != nullptr) ? join_ctx->max_parallel_workers : 1u;
    const bool l_par =
        (join_ctx != nullptr) && join_ctx->left_parallel_eligible;
    const bool r_par =
        (join_ctx != nullptr) && join_ctx->right_parallel_eligible;
    const CostEstimate l_sorted =
        EstimateSortCost(left_est, params, l_width, wm, max_par, l_par);
    const CostEstimate r_sorted =
        EstimateSortCost(right_est, params, r_width, wm, max_par, r_par);
    CostEstimate mj_est =
        EstimateMergeJoinCost(l_sorted, r_sorted, hash_est.rows, params);
    const double mj_penalized =
        mj_est.cost +
        (cfg.toggles.enable_mergejoin ? 0.0 : params.disable_cost);
    if (mj_penalized < best.cost) {
      best = mj_est;
      best.cost = mj_penalized;
    }
  }

  return best;
}

std::optional<int64_t> CostModel::ExtractConstLimitValue(
    const BoundExpr* expr) noexcept {
  if (expr == nullptr || expr->kind != BoundExprKind::CONSTANT) {
    return std::nullopt;
  }

  const Value& v = static_cast<const BoundConstantExpr&>(*expr).value;
  if (v.IsNull()) {
    return std::nullopt;
  }

  if (v.Type().id == TypeId::INT8) {
    return std::max<int64_t>(0, v.GetInt8());
  }
  if (v.Type().id == TypeId::INT4) {
    return std::max<int64_t>(0, static_cast<int64_t>(v.GetInt4()));
  }
  return std::nullopt;
}

std::optional<int64_t> CostModel::ExtractConstLimitValue(
    const PhysicalExpr* expr) noexcept {
  if (expr == nullptr || expr->kind != PhysicalExprKind::CONSTANT) {
    return std::nullopt;
  }

  const Value& v = static_cast<const PhysicalConstantExpr&>(*expr).value;
  if (v.IsNull()) {
    return std::nullopt;
  }

  if (v.Type().id == TypeId::INT8) {
    return std::max<int64_t>(0, v.GetInt8());
  }
  if (v.Type().id == TypeId::INT4) {
    return std::max<int64_t>(0, static_cast<int64_t>(v.GetInt4()));
  }
  return std::nullopt;
}

CostEstimate CostModel::EstimateSortCost(
    const CostEstimate& child_est, const CostParameters& params,
    double row_width_bytes, uint64_t work_mem_bytes,
    uint32_t max_parallel_workers, bool child_parallel_eligible) noexcept {
  const double rows = std::max(0.0, child_est.rows);
  const double base_sort_cpu =
      rows * std::log2(std::max(2.0, rows)) * params.sort_comparison_cost;

  double sort_cpu = base_sort_cpu;
  if (child_parallel_eligible) {
    const uint32_t dop =
        EffectiveParallelDop(rows, max_parallel_workers, params);
    if (dop > 1u) {
      const double par_cpu =
          base_sort_cpu / AmdahlSpeedup(dop, params) +
          rows * std::log2(std::max(2.0, static_cast<double>(dop))) *
              params.parallel_tuple_cost;
      sort_cpu = std::min(base_sort_cpu, par_cpu);
    }
  }

  double spill_cost = 0.0;
  if (work_mem_bytes > 0 && rows > 0.0) {
    constexpr double kSortRowOverheadBytes = 24.0;
    const double mem_bytes =
        rows * (std::max(0.0, row_width_bytes) + kSortRowOverheadBytes);
    const double limit_bytes = static_cast<double>(work_mem_bytes);
    if (mem_bytes > limit_bytes) {
      const double ratio = mem_bytes / limit_bytes;
      const double merge_passes =
          std::max(1.0, std::ceil(std::log(ratio) / std::log(16.0)));
      spill_cost = rows * WidthFactor(row_width_bytes, params) *
                   params.spill_io_penalty * (1.0 + merge_passes);
    }
  }

  const double total = child_est.cost + sort_cpu + spill_cost;
  return CostEstimate{rows, total, total};
}

CostEstimate CostModel::EstimateTopNHeapCost(
    const CostEstimate& child_est, double fetch_rows,
    const CostParameters& params, double row_width_bytes,
    uint64_t work_mem_bytes, uint32_t max_parallel_workers,
    bool child_parallel_eligible) noexcept {
  const double rows = std::max(0.0, child_est.rows);
  const double k = std::max(1.0, fetch_rows);
  const double out_rows = std::min(rows, std::max(0.0, fetch_rows));

  // Match `TopNSink::FALLBACK_SORT`: switch unconditionally to external Sort
  // whenever `fetch_rows > kMaxTopNHeapRows` (`100000`, matching
  // `TopNState::kMaxTopNHeapRows`) OR the bounded heap exceeds `work_mem_bytes`.
  if (fetch_rows > kMaxTopNHeapRows) {
    const CostEstimate sort_est =
        EstimateSortCost(child_est, params, row_width_bytes, work_mem_bytes,
                         max_parallel_workers, child_parallel_eligible);
    return CostEstimate{out_rows, sort_est.cost, sort_est.startup_cost};
  }
  if (work_mem_bytes > 0 && rows > 0.0) {
    constexpr double kTopNRowOverheadBytes = 24.0;
    const double heap_mem =
        out_rows * (std::max(0.0, row_width_bytes) + kTopNRowOverheadBytes);
    if (heap_mem > static_cast<double>(work_mem_bytes)) {
      const CostEstimate sort_est =
          EstimateSortCost(child_est, params, row_width_bytes, work_mem_bytes,
                           max_parallel_workers, child_parallel_eligible);
      return CostEstimate{out_rows, sort_est.cost, sort_est.startup_cost};
    }
  }

  if (k < rows) {
    const double base_heap_cpu =
        rows * std::log2(std::max(2.0, k)) * params.topn_heap_comparison_cost;
    double heap_cpu = base_heap_cpu;
    if (child_parallel_eligible) {
      const uint32_t dop =
          EffectiveParallelDop(rows, max_parallel_workers, params);
      if (dop > 1u) {
        const double par_cpu =
            base_heap_cpu / AmdahlSpeedup(dop, params) +
            out_rows * std::log2(std::max(2.0, static_cast<double>(dop))) *
                params.parallel_tuple_cost;
        heap_cpu = std::min(base_heap_cpu, par_cpu);
      }
    }
    const double total = child_est.cost + heap_cpu;
    return CostEstimate{out_rows, total, total};
  }

  // When `K >= child_est.rows`, a bounded heap inspects every row and provides
  // no asymptotic reduction over a full sort.
  const CostEstimate sort_est =
      EstimateSortCost(child_est, params, row_width_bytes, work_mem_bytes,
                       max_parallel_workers, child_parallel_eligible);
  return CostEstimate{out_rows, sort_est.cost, sort_est.startup_cost};
}

CostEstimate CostModel::EstimatePartitionedTopNCost(
    const CostEstimate& child_est, double out_rows, int64_t limit_per_partition,
    double row_width_bytes, uint64_t work_mem_bytes,
    const CostParameters& params, bool input_presorted,
    bool has_partition_keys) noexcept {
  const double clamped_out = std::max(0.0, out_rows);
  const double child_rows = std::max(0.0, child_est.rows);

  // Streaming pre-sorted mode: O(1)-RAM per-partition comparison with zero
  // hash-partition map, zero K-heap maintenance, zero spill risk, and zero
  // pipeline-breaker startup latency.
  if (input_presorted) {
    const double cpu = child_rows * params.topn_heap_comparison_cost;
    return CostEstimate{clamped_out, child_est.cost + cpu,
                        child_est.startup_cost};
  }

  const double mem_bytes =
      clamped_out * (std::max(0.0, row_width_bytes) + 64.0);
  if (work_mem_bytes > 0 && mem_bytes > static_cast<double>(work_mem_bytes)) {
    const CostEstimate sort_est = EstimateSortCost(
        child_est, params, row_width_bytes, work_mem_bytes,
        /*max_parallel_workers=*/1, /*child_parallel_eligible=*/false);
    return CostEstimate{clamped_out, sort_est.cost, sort_est.cost};
  }

  // Hash-partitioned mode: per-row hash-partition lookup overhead (when
  // partitioned) plus per-partition K-heap maintenance
  // `N * (hash_cost + log2(max(2, K)) * cpu_cmp_cost)`.
  const double hash_cost =
      has_partition_keys ? params.hash_probe_row_cost : 0.0;
  const double log_k = std::log2(std::max(
      2.0, static_cast<double>(std::max<int64_t>(1, limit_per_partition))));
  const double cpu =
      child_rows * (hash_cost + log_k * params.topn_heap_comparison_cost);
  const double total = child_est.cost + cpu;
  return CostEstimate{clamped_out, total, total};
}

CostEstimate CostModel::EstimateRangeJoinCost(
    bool build_is_outer, RangeJoinMode mode, const CostEstimate& build_est,
    const CostEstimate& probe_est, double out_rows, double equi_sel,
    const CostParameters& params, double build_width_bytes,
    double probe_width_bytes, uint64_t work_mem_bytes,
    uint32_t max_parallel_workers, bool probe_parallel_eligible,
    bool* out_spilled) noexcept {
  const double build_rows = std::max(0.0, build_est.rows);
  const double probe_rows = std::max(0.0, probe_est.rows);
  const double clamped_out = std::max(0.0, out_rows);

  const double log_m = std::log2(std::max(2.0, build_rows));
  const double group_rows =
      std::max(2.0, build_rows * std::clamp(equi_sel, 0.0, 1.0));
  const double log_group = std::log2(group_rows);

  const double build_index_overhead =
      (mode == RangeJoinMode::INTERVAL) ? 24.0 : 8.0;
  const double build_mem =
      build_rows * (std::max(0.0, build_width_bytes) + build_index_overhead);
  const double spill_limit =
      (work_mem_bytes > 0)
          ? std::max(1.0, static_cast<double>(work_mem_bytes) * 0.5)
          : 0.0;
  const bool spilled = (spill_limit > 0.0 && build_mem > spill_limit);
  if (out_spilled != nullptr) {
    *out_spilled = spilled;
  }

  const double num_blocks =
      spilled ? std::max(2.0, std::ceil(build_mem / (spill_limit * 0.5))) : 1.0;

  // Build sort + Max-Hi segment tree cost.
  const double build_cpu =
      build_rows * (params.hash_build_row_cost +
                    (log_m + (mode == RangeJoinMode::INTERVAL ? 2.0 : 1.0)) *
                        params.sort_comparison_cost);
  double probe_cpu =
      probe_rows * (params.hash_probe_row_cost +
                    (log_group * num_blocks) * params.sort_comparison_cost) +
      clamped_out * params.join_output_row_cost;

  double spill_io = 0.0;
  if (spilled) {
    spill_io = (build_rows * WidthFactor(build_width_bytes, params) * 2.0 +
                probe_rows * WidthFactor(probe_width_bytes, params) *
                    num_blocks * 0.1) *
               params.spill_io_penalty;
  }

  if (probe_parallel_eligible && !build_is_outer && !spilled &&
      max_parallel_workers > 1u) {
    const uint32_t dop =
        EffectiveParallelDop(probe_rows, max_parallel_workers, params);
    if (dop > 1u) {
      const double par_probe = probe_cpu / AmdahlSpeedup(dop, params) +
                               clamped_out * params.parallel_tuple_cost;
      probe_cpu = std::min(probe_cpu, par_probe);
    }
  }

  const double startup_cost =
      build_est.cost + build_cpu + probe_est.startup_cost;
  const double total_cost =
      build_est.cost + probe_est.cost + build_cpu + probe_cpu + spill_io;
  return CostEstimate{clamped_out, total_cost, startup_cost};
}

namespace {

// Matches `SpatialTopologicalFactor` in `selectivity_spatial.cpp` for
// converting expected match count into BBox candidate fan-out.
[[nodiscard]] double SpatialJoinTopoFactor(SpatialPredKind kind) noexcept {
  switch (kind) {
    case SpatialPredKind::EQUALS:
      return 0.25;

    case SpatialPredKind::TOUCHES:
    case SpatialPredKind::CROSSES:
      return 0.50;

    case SpatialPredKind::CONTAINS:
    case SpatialPredKind::WITHIN:
    case SpatialPredKind::COVERS:
    case SpatialPredKind::COVERED_BY:
      return 0.75;

    case SpatialPredKind::BBOX_OVERLAPS:
    case SpatialPredKind::INTERSECTS:
    case SpatialPredKind::OVERLAPS:
    case SpatialPredKind::DWITHIN:
    case SpatialPredKind::DWITHIN_SPHERE:
      return 1.0;
  }
  return 1.0;
}

}  // namespace

CostEstimate CostModel::EstimateSpatialJoinCost(
    bool build_outer, SpatialPredKind pred_kind, const CostEstimate& build_est,
    const CostEstimate& probe_est, double out_rows,
    const CostParameters& params, double build_row_width,
    double probe_row_width, uint64_t work_mem_bytes,
    uint32_t max_parallel_workers, bool probe_parallel_eligible,
    bool* out_spilled) noexcept {
  constexpr double kSpatialJoinBuildOverheadBytes = 96.0;
  const double build_rows = std::max(0.0, build_est.rows);
  const double probe_rows = std::max(0.0, probe_est.rows);
  const double clamped_out = std::max(0.0, out_rows);

  const double est_build_bytes = build_rows * (std::max(0.0, build_row_width) +
                                               kSpatialJoinBuildOverheadBytes);
  const double eff_wm = (work_mem_bytes > 0)
                            ? static_cast<double>(std::max<uint64_t>(
                                  kMinWorkMemBytes, work_mem_bytes))
                            : 0.0;
  const double block_budget =
      (eff_wm > 0.0)
          ? std::max<double>(static_cast<double>(kMinWorkMemBytes / 4),
                             eff_wm / 4.0)
          : 0.0;
  const bool spilled =
      (block_budget > 0.0 && est_build_bytes > block_budget * 1.5);
  if (out_spilled != nullptr) {
    *out_spilled = spilled;
  }

  const double est_blocks =
      spilled ? std::max(2.0, std::ceil(est_build_bytes / block_budget)) : 1.0;
  const double log_block = std::log2(std::max(2.0, build_rows / est_blocks));

  // Calibrated in RockSQL's per-row `CostParameters` units (matching
  // `EstimateRangeJoinCost` and `EstimateSpatialIndexScanCost`, where
  // `seq_page_cost * 0.10` represents one node-visit / lightweight operator
  // step rather than PostgreSQL's 8KB page-based `cpu_operator_cost`).
  const double op_cost = params.seq_page_cost * 0.10;
  const double build_cpu =
      build_rows * (params.hash_build_row_cost + 1.5 * log_block * op_cost);

  const double avg_cands =
      (build_rows <= 0.0)
          ? 0.0
          : std::clamp((clamped_out / std::max(1.0, probe_rows)) /
                           std::max(0.15, SpatialJoinTopoFactor(pred_kind)),
                       1.0, std::max(1.0, build_rows));
  const double refine_mult =
      (pred_kind == SpatialPredKind::BBOX_OVERLAPS)
          ? 1.5
          : ((pred_kind == SpatialPredKind::DWITHIN_SPHERE) ? 10.0 : 6.0);
  const double refine_op_cost = refine_mult * op_cost;

  double probe_cpu =
      probe_rows * (params.hash_probe_row_cost +
                    est_blocks * (log_block * 2.0 * op_cost +
                                  (avg_cands / est_blocks) * refine_op_cost)) +
      clamped_out * params.join_output_row_cost;
  if (build_outer) {
    probe_cpu += build_rows * params.join_output_row_cost;
  }

  double build_spill_io = 0.0;
  double probe_spill_io = 0.0;
  if (spilled) {
    build_spill_io = build_rows * WidthFactor(build_row_width, params) * 2.0 *
                     params.spill_io_penalty;
    probe_spill_io = probe_rows * WidthFactor(probe_row_width, params) *
                     est_blocks * 0.1 * params.spill_io_penalty;
  }

  if (!build_outer && !spilled && probe_parallel_eligible &&
      max_parallel_workers > 1u) {
    const uint32_t dop =
        EffectiveParallelDop(probe_rows, max_parallel_workers, params);
    if (dop > 1u) {
      const double par_probe = probe_cpu / AmdahlSpeedup(dop, params) +
                               clamped_out * params.parallel_tuple_cost;
      probe_cpu = std::min(probe_cpu, par_probe);
    }
  }

  const double startup_cost =
      build_est.cost + probe_est.startup_cost + build_cpu + build_spill_io;
  const double total_cost = build_est.cost + probe_est.cost + build_cpu +
                            probe_cpu + build_spill_io + probe_spill_io;
  return CostEstimate{clamped_out, total_cost, startup_cost};
}

CostEstimate CostModel::EstimateHashJoinStepCost(
    JoinType join_type, const CostEstimate& left_est,
    const CostEstimate& right_est, double out_rows,
    const CostParameters& params, const JoinCostContext* join_ctx,
    std::optional<bool> forced_left_is_build, bool* out_left_is_build,
    bool* out_spilled) noexcept {
  const double clamped_out = std::max(0.0, out_rows);

  struct EvalResult {
    CostEstimate est;
    bool left_is_build = true;
    bool spilled = false;
  };

  auto eval_orientation = [&](bool left_is_build) -> EvalResult {
    const CostEstimate& build_est = left_is_build ? left_est : right_est;
    const CostEstimate& probe_est = left_is_build ? right_est : left_est;
    const double build_rows = std::max(0.0, build_est.rows);
    const double probe_rows = std::max(0.0, probe_est.rows);
    const double build_width =
        (join_ctx != nullptr) ? (left_is_build ? join_ctx->left_width_bytes
                                               : join_ctx->right_width_bytes)
                              : 64.0;
    const double probe_width =
        (join_ctx != nullptr) ? (left_is_build ? join_ctx->right_width_bytes
                                               : join_ctx->left_width_bytes)
                              : 64.0;
    const bool build_par_ok =
        (join_ctx != nullptr) &&
        (left_is_build ? join_ctx->left_parallel_eligible
                       : join_ctx->right_parallel_eligible);
    const bool probe_par_ok =
        (join_ctx != nullptr) &&
        (left_is_build ? join_ctx->right_parallel_eligible
                       : join_ctx->left_parallel_eligible);
    const uint64_t work_mem_bytes =
        (join_ctx != nullptr) ? join_ctx->work_mem_bytes : 0;
    const uint32_t max_par =
        (join_ctx != nullptr) ? join_ctx->max_parallel_workers : 1u;

    // Base-16 Grace-Hash spill cliff (matching `kNumPartitions = 16` in
    // `src/execution/operators/join_operators.hpp`).
    bool spilled = false;
    double spill_cost = 0.0;
    if (work_mem_bytes > 0 && build_rows > 0.0) {
      constexpr double kHashJoinBuildOverheadBytes = 48.0;
      const double build_mem = build_rows * (std::max(0.0, build_width) +
                                             kHashJoinBuildOverheadBytes);
      const double limit_bytes = static_cast<double>(work_mem_bytes);
      if (build_mem > limit_bytes) {
        spilled = true;
        const double ratio = build_mem / limit_bytes;
        const double passes =
            std::max(1.0, std::ceil(std::log(ratio) / std::log(16.0)));
        spill_cost = (build_rows * WidthFactor(build_width, params) +
                      probe_rows * WidthFactor(probe_width, params)) *
                     params.spill_io_penalty * passes;
      }
    }

    // Build CPU (+ parallel worker speedup & `CombineWorkerSinks` when eligible).
    const double base_build_cpu = build_rows * params.hash_build_row_cost;
    double build_cpu = base_build_cpu;
    if (build_par_ok) {
      const uint32_t dop = EffectiveParallelDop(build_rows, max_par, params);
      if (dop > 1u) {
        const double par_build = base_build_cpu / AmdahlSpeedup(dop, params) +
                                 build_rows * params.parallel_tuple_cost;
        build_cpu = std::min(base_build_cpu, par_build);
      }
    }

    // Probe CPU (both in-memory probing and spilled 16-way probe partitioning
    // / concurrent partition-pair drain execute in parallel when probe is
    // eligible).
    const double base_probe_cpu = probe_rows * params.hash_probe_row_cost +
                                  clamped_out * params.join_output_row_cost;
    double probe_cpu = base_probe_cpu;
    if (probe_par_ok) {
      const uint32_t dop = EffectiveParallelDop(probe_rows, max_par, params);
      if (dop > 1u) {
        const double par_probe = base_probe_cpu / AmdahlSpeedup(dop, params) +
                                 clamped_out * params.parallel_tuple_cost;
        probe_cpu = std::min(base_probe_cpu, par_probe);
      }
    }

    const bool build_is_outer_semi_anti =
        (join_type == JoinType::SEMI || join_type == JoinType::ANTI) &&
        ((join_ctx != nullptr &&
          join_ctx->forced_semi_anti_build_is_outer.has_value())
             ? *join_ctx->forced_semi_anti_build_is_outer
             : left_is_build);
    const double flipped_semi_drain_cpu =
        build_is_outer_semi_anti
            ? (build_rows * params.hash_probe_row_cost * 0.25)
            : 0.0;

    const double total_cost = left_est.cost + right_est.cost + build_cpu +
                              probe_cpu + flipped_semi_drain_cpu + spill_cost;

    const bool build_outer = (join_type == JoinType::FULL) ||
                             (join_type == JoinType::LEFT && left_is_build) ||
                             (join_type == JoinType::RIGHT && !left_is_build);
    const double startup_cost =
        (build_outer || build_is_outer_semi_anti)
            ? total_cost
            : (build_est.cost + build_cpu + (spilled ? spill_cost : 0.0) +
               probe_est.startup_cost);

    return EvalResult{CostEstimate{clamped_out, total_cost,
                                   std::min(startup_cost, total_cost)},
                      left_is_build, spilled};
  };

  EvalResult chosen;
  if (forced_left_is_build.has_value()) {
    chosen = eval_orientation(*forced_left_is_build);
  } else {
    const bool is_right_pinned =
        (join_type == JoinType::MARK || join_type == JoinType::SINGLE);
    if (is_right_pinned) {
      chosen = eval_orientation(/*left_is_build=*/false);
    } else {
      const EvalResult left_build = eval_orientation(/*left_is_build=*/true);
      const EvalResult right_build = eval_orientation(/*left_is_build=*/false);
      // Pick the cheaper orientation; tie-break exact equal costs by preferring
      // streaming right-build for `SEMI`/`ANTI` (no post-probe drain barrier),
      // and `left_est.rows <= right_est.rows` for other joins.
      if (left_build.est.cost < right_build.est.cost) {
        chosen = left_build;
      } else if (right_build.est.cost < left_build.est.cost) {
        chosen = right_build;
      } else if (join_type == JoinType::SEMI || join_type == JoinType::ANTI) {
        chosen = right_build;
      } else {
        chosen = (left_est.rows <= right_est.rows) ? left_build : right_build;
      }
    }
  }

  if (out_left_is_build != nullptr) {
    *out_left_is_build = chosen.left_is_build;
  }
  if (out_spilled != nullptr) {
    *out_spilled = chosen.spilled;
  }
  return chosen.est;
}

CostEstimate CostModel::EstimateHashAggCost(
    const CostEstimate& child_est, double out_rows, size_t set_count,
    bool has_distinct_agg, double out_width_bytes, double child_width_bytes,
    uint64_t work_mem_bytes, uint32_t max_parallel_workers,
    bool child_parallel_eligible, const CostParameters& params) noexcept {
  const double child_rows = std::max(0.0, child_est.rows);
  const double clamped_out = std::max(0.0, out_rows);
  const double sets = static_cast<double>(std::max<size_t>(1, set_count));
  const double base_agg_cpu = child_rows * (1.5 * sets);

  double agg_cpu = base_agg_cpu;
  if (child_parallel_eligible && !has_distinct_agg) {
    const uint32_t dop =
        EffectiveParallelDop(child_rows, max_parallel_workers, params);
    if (dop > 1u) {
      const double par_cpu = base_agg_cpu / AmdahlSpeedup(dop, params) +
                             clamped_out * static_cast<double>(dop - 1u) *
                                 params.parallel_tuple_cost;
      agg_cpu = std::min(base_agg_cpu, par_cpu);
    }
  }

  // `HashAgg` resident memory scales with distinct group count (`out_rows`),
  // NOT input `child_rows`, so low-cardinality aggregates over huge scans
  // never trigger false spill cliffs.
  double spill_cost = 0.0;
  if (work_mem_bytes > 0 && clamped_out > 0.0 && child_rows > 0.0) {
    constexpr double kHashAggRowOverheadBytes = 64.0;
    const double mem_bytes = clamped_out * (std::max(0.0, out_width_bytes) +
                                            kHashAggRowOverheadBytes);
    const double limit_bytes = static_cast<double>(work_mem_bytes);
    if (mem_bytes > limit_bytes) {
      const double ratio = mem_bytes / limit_bytes;
      const double passes =
          std::max(1.0, std::ceil(std::log(ratio) / std::log(16.0)));
      spill_cost = child_rows * WidthFactor(child_width_bytes, params) *
                   params.spill_io_penalty * passes;
    }
  }

  const double total = child_est.cost + agg_cpu + spill_cost;
  return CostEstimate{clamped_out, total, total};
}

CostEstimate CostModel::EstimateDistinctCost(
    const CostEstimate& child_est, double out_rows, double row_width_bytes,
    uint64_t work_mem_bytes, uint32_t max_parallel_workers,
    bool child_parallel_eligible, const CostParameters& params) noexcept {
  const double child_rows = std::max(0.0, child_est.rows);
  const double clamped_out = std::max(0.0, out_rows);
  const double base_dist_cpu = child_rows * 1.2;

  double dist_cpu = base_dist_cpu;
  if (child_parallel_eligible) {
    const uint32_t dop =
        EffectiveParallelDop(child_rows, max_parallel_workers, params);
    if (dop > 1u) {
      const double par_cpu =
          base_dist_cpu / AmdahlSpeedup(dop, params) +
          clamped_out * std::log2(std::max(2.0, static_cast<double>(dop))) *
              params.parallel_tuple_cost;
      dist_cpu = std::min(base_dist_cpu, par_cpu);
    }
  }

  double spill_cost = 0.0;
  if (work_mem_bytes > 0 && clamped_out > 0.0 && child_rows > 0.0) {
    constexpr double kDistinctRowOverheadBytes = 40.0;
    const double mem_bytes = clamped_out * (std::max(0.0, row_width_bytes) +
                                            kDistinctRowOverheadBytes);
    const double limit_bytes = static_cast<double>(work_mem_bytes);
    if (mem_bytes > limit_bytes) {
      const double ratio = mem_bytes / limit_bytes;
      const double passes =
          std::max(1.0, std::ceil(std::log(ratio) / std::log(16.0)));
      spill_cost = child_rows * WidthFactor(row_width_bytes, params) *
                   params.spill_io_penalty * passes;
    }
  }

  const double total = child_est.cost + dist_cpu + spill_cost;
  return CostEstimate{clamped_out, total, total};
}

CostEstimate CostModel::EstimateStreamAggCost(
    const CostEstimate& child_est, double out_rows,
    const CostParameters& params) noexcept {
  const double child_rows = std::max(0.0, child_est.rows);
  const double clamped_out = std::max(0.0, out_rows);
  const double stream_cpu = child_rows * params.stream_agg_row_cost;
  const double child_startup =
      std::clamp(child_est.startup_cost, 0.0, std::max(0.0, child_est.cost));
  const double child_run = std::max(0.0, child_est.cost - child_startup);
  const double first_group_frac =
      (clamped_out > 0.0) ? std::clamp(1.0 / clamped_out, 0.0, 1.0) : 1.0;
  const double startup =
      child_startup + (child_run + stream_cpu) * first_group_frac;
  const double total = child_est.cost + stream_cpu;
  return CostEstimate{clamped_out, total, startup};
}

CostEstimate CostModel::EstimateSortedDistinctCost(
    const CostEstimate& child_est, double out_rows,
    const CostParameters& params) noexcept {
  const double child_rows = std::max(0.0, child_est.rows);
  const double clamped_out = std::max(0.0, out_rows);
  const double total =
      child_est.cost + child_rows * params.sorted_distinct_row_cost;
  return CostEstimate{clamped_out, total, child_est.startup_cost};
}

bool CostModel::ExprHasUnsafeParallel(const BoundExpr* expr) {
  return HasUnsafeParallelExpr(expr);
}

bool CostModel::ExprHasUnsafeParallel(const PhysicalExpr* expr) {
  return HasUnsafeParallelExpr(expr);
}

bool CostModel::LogicalSubtreeHasParallelSource(const LogicalPlanNode& node,
                                                const OptimizerContext* ctx) {
  switch (node.kind) {
    case LogicalPlanKind::GET:
    case LogicalPlanKind::CTE_SCAN:
      return true;

    case LogicalPlanKind::CTE_ANCHOR: {
      // `PipelineBuilder` compiles `children[0]` into an upstream pipeline and
      // tail-recurses into `children[1]`, placing the consumer directly in the
      // current pipeline.
      if (node.children.size() < 2 || node.children[1] == nullptr) {
        return false;
      }
      return LogicalSubtreeHasParallelSource(*node.children[1], ctx);
    }

    case LogicalPlanKind::FILTER: {
      const auto& f = static_cast<const LogicalFilter&>(node);
      if (HasUnsafeParallelExpr(f.predicate.get()) || f.children.empty() ||
          f.children[0] == nullptr) {
        return false;
      }
      return LogicalSubtreeHasParallelSource(*f.children[0], ctx);
    }

    case LogicalPlanKind::PROJECTION: {
      const auto& p = static_cast<const LogicalProjection&>(node);
      if (p.children.empty() || p.children[0] == nullptr) {
        return false;
      }
      for (const auto& e : p.expressions) {
        if (HasUnsafeParallelExpr(e.get())) {
          return false;
        }
      }
      return LogicalSubtreeHasParallelSource(*p.children[0], ctx);
    }

    case LogicalPlanKind::SUBQUERY: {
      if (node.children.empty() || node.children[0] == nullptr) {
        return false;
      }
      return LogicalSubtreeHasParallelSource(*node.children[0], ctx);
    }

    case LogicalPlanKind::JOIN: {
      const auto& j = static_cast<const LogicalJoin&>(node);
      if (j.children.size() < 2 || j.children[0] == nullptr ||
          j.children[1] == nullptr || j.join_type == JoinType::CROSS ||
          j.join_type == JoinType::FULL || HasUnsafeLogicalJoinExpr(j) ||
          !LogicalJoinHasEquiKey(j)) {
        return false;
      }
      // Without context or when `HashJoin` is disabled, we cannot guarantee
      // in-memory `HashJoin` lowering.
      if (ctx == nullptr || ctx->logical_props == nullptr ||
          !ctx->config.toggles.enable_hashjoin) {
        return false;
      }
      const LogicalProperties& l_props =
          ctx->logical_props->Derive(*j.children[0]);
      const LogicalProperties& r_props =
          ctx->logical_props->Derive(*j.children[1]);
      const double l_w = EstimateSchemaRowWidthBytes(
          j.children[0]->schema, j.children[0]->bindings, l_props.column_stats);
      const double r_w = EstimateSchemaRowWidthBytes(
          j.children[1]->schema, j.children[1]->bindings, r_props.column_stats);
      const bool left_par =
          LogicalSubtreeHasParallelSource(*j.children[0], ctx);
      const bool right_par =
          LogicalSubtreeHasParallelSource(*j.children[1], ctx);
      JoinCostContext jc;
      jc.work_mem_bytes = ctx->config.work_mem_bytes;
      jc.max_parallel_workers = ctx->config.max_parallel_workers;
      jc.left_width_bytes = l_w;
      jc.right_width_bytes = r_w;
      jc.left_parallel_eligible = left_par;
      jc.right_parallel_eligible = right_par;
      bool left_is_build = true;
      bool spilled = false;
      (void)EstimateHashJoinStepCost(
          j.join_type, CostEstimate{l_props.estimated_rows, 0.0, 0.0},
          CostEstimate{r_props.estimated_rows, 0.0, 0.0},
          std::max(l_props.estimated_rows, r_props.estimated_rows),
          ctx->config.cost, &jc, std::nullopt, &left_is_build, &spilled);
      const bool build_outer =
          (j.join_type == JoinType::LEFT && left_is_build) ||
          (j.join_type == JoinType::RIGHT && !left_is_build) ||
          ((j.join_type == JoinType::SEMI || j.join_type == JoinType::ANTI) &&
           left_is_build);
      if (build_outer || spilled) {
        return false;
      }
      return left_is_build ? right_par : left_par;
    }

    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::VALUES:
    case LogicalPlanKind::TABLE_FUNC:
    case LogicalPlanKind::JSON_TABLE:
    case LogicalPlanKind::WORK_TABLE_SCAN:
    case LogicalPlanKind::RECURSIVE_UNION:
    case LogicalPlanKind::GAPFILL:
    case LogicalPlanKind::WINDOW:
    case LogicalPlanKind::PARTITIONED_TOP_N:
    case LogicalPlanKind::SET_OP:
    case LogicalPlanKind::UNION:
    case LogicalPlanKind::DEPENDENT_JOIN:
    case LogicalPlanKind::AGGREGATE:
    case LogicalPlanKind::SORT:
    case LogicalPlanKind::LIMIT:
    case LogicalPlanKind::DISTINCT:
    case LogicalPlanKind::LOCK_ROWS:
    case LogicalPlanKind::INSERT:
    case LogicalPlanKind::UPDATE:
    case LogicalPlanKind::DELETE:
      return false;
  }
  return false;
}

CostEstimate CostModel::EstimateBoundedLimitCost(const CostEstimate& child_est,
                                                 double fetch_rows) noexcept {
  const double rows = std::max(0.0, child_est.rows);
  const double child_startup =
      std::clamp(child_est.startup_cost, 0.0, std::max(0.0, child_est.cost));
  const double run_cost = std::max(0.0, child_est.cost - child_startup);
  const double clamped_fetch = std::min(rows, std::max(0.0, fetch_rows));
  const double fetch_frac =
      (rows > 0.0) ? std::clamp(clamped_fetch / rows, 0.0, 1.0) : 0.0;

  return CostEstimate{clamped_fetch, child_startup + run_cost * fetch_frac,
                      child_startup};
}

CostEstimate CostModel::EstimateMergeJoinCost(
    const CostEstimate& left_est, const CostEstimate& right_est,
    double out_rows, const CostParameters& params) noexcept {
  const double l_rows = std::max(0.0, left_est.rows);
  const double r_rows = std::max(0.0, right_est.rows);
  const double clamped_out = std::max(0.0, out_rows);

  const double total_cost =
      left_est.cost + right_est.cost +
      (l_rows + r_rows) * params.merge_join_input_row_cost +
      clamped_out * params.merge_join_output_row_cost;
  const double startup_cost = std::max(0.0, left_est.startup_cost) +
                              std::max(0.0, right_est.startup_cost);
  return CostEstimate{clamped_out, total_cost,
                      std::min(startup_cost, total_cost)};
}

// -----------------------------------------------------------------------------
// Row-Width & Index-Key-Width Estimation
// -----------------------------------------------------------------------------

double CostModel::EstimateTableRowWidthBytes(
    const TableCatalogEntry& table,
    const std::shared_ptr<const TableStats>& tbl_stats) noexcept {
  return ::rocksql::EstimateTableRowWidthBytes(table, tbl_stats);
}

namespace {

double EstimateIndexEntryWidthBytes(
    const TableCatalogEntry& table,
    const std::optional<IndexCatalogEntry>& index_opt,
    const std::shared_ptr<const TableStats>& tbl_stats) noexcept {
  if (!index_opt.has_value()) {
    return ::rocksql::EstimateTableRowWidthBytes(table, tbl_stats);
  }

  // Secondary RocksDB index entries store `(index key columns, distinct PK
  // columns)` without wide non-indexed payload columns.
  double expr_width = 0.0;
  std::vector<uint32_t> entry_cols;
  entry_cols.reserve(index_opt->key_columns.size() +
                     table.pk_col_indices.size());
  for (const IndexColumnDef& kc : index_opt->key_columns) {
    if (kc.is_expression) {
      expr_width += static_cast<double>(DefaultTypeWidthBytes(kc.expr_type));
      continue;
    }
    if (std::find(entry_cols.begin(), entry_cols.end(), kc.col_idx) ==
        entry_cols.end()) {
      entry_cols.push_back(kc.col_idx);
    }
  }
  for (uint32_t pk_idx : table.pk_col_indices) {
    if (std::find(entry_cols.begin(), entry_cols.end(), pk_idx) ==
        entry_cols.end()) {
      entry_cols.push_back(pk_idx);
    }
  }

  double width = CostModel::kTupleHeaderOverheadBytes + expr_width;
  for (uint32_t col_idx : entry_cols) {
    if (col_idx >= table.columns.size()) {
      width += 8.0;
      continue;
    }
    const ColumnDef& col = table.columns[col_idx];
    double col_w = static_cast<double>(DefaultTypeWidthBytes(col.type));
    double null_frac = 0.0;
    if (tbl_stats != nullptr) {
      if (const ColumnStats* cs = FindColumnStats(*tbl_stats, col.col_id);
          cs != nullptr) {
        if (cs->avg_width > 0) {
          col_w = static_cast<double>(cs->avg_width);
        }
        null_frac = std::clamp(cs->null_frac, 0.0, 1.0);
      }
    }
    width += std::max(1.0, (1.0 - null_frac) * col_w);
  }
  return width;
}

}  // namespace

double CostModel::EstimateIndexKeyWidthBytes(
    const TableCatalogEntry& table, const IndexScanSpec& spec,
    const std::shared_ptr<const TableStats>& tbl_stats) noexcept {
  return EstimateIndexEntryWidthBytes(table, spec.index, tbl_stats);
}

double CostModel::EstimateIndexKeyWidthBytes(
    const TableCatalogEntry& table, const PhysicalIndexScanSpec& spec,
    const std::shared_ptr<const TableStats>& tbl_stats) noexcept {
  return EstimateIndexEntryWidthBytes(table, spec.index, tbl_stats);
}

double CostModel::EstimateSchemaRowWidthBytes(
    const std::vector<ColumnSchema>& schema,
    const std::vector<ColumnStatSource>& col_sources) noexcept {
  double width = kTupleHeaderOverheadBytes;
  for (size_t i = 0; i < schema.size(); ++i) {
    double col_w = static_cast<double>(DefaultTypeWidthBytes(schema[i].type));
    double null_frac = 0.0;
    if (i < col_sources.size() && col_sources[i].col_stats != nullptr) {
      const ColumnStats& cs = *col_sources[i].col_stats;
      if (cs.avg_width > 0) {
        col_w = static_cast<double>(cs.avg_width);
      }
      null_frac = std::clamp(cs.null_frac, 0.0, 1.0);
    }
    width += std::max(1.0, (1.0 - null_frac) * col_w);
  }
  return width;
}

double CostModel::EstimateSchemaRowWidthBytes(
    const std::vector<ColumnSchema>& schema,
    const std::vector<ColumnBinding>& bindings,
    const LogicalColumnStatMap& col_sources) noexcept {
  double width = kTupleHeaderOverheadBytes;
  for (size_t i = 0; i < schema.size(); ++i) {
    double col_w = static_cast<double>(DefaultTypeWidthBytes(schema[i].type));
    double null_frac = 0.0;
    if (i < bindings.size()) {
      if (const auto it = col_sources.find(bindings[i]);
          it != col_sources.end() && it->second.col_stats != nullptr) {
        const ColumnStats& cs = *it->second.col_stats;
        if (cs.avg_width > 0) {
          col_w = static_cast<double>(cs.avg_width);
        }
        null_frac = std::clamp(cs.null_frac, 0.0, 1.0);
      }
    }
    width += std::max(1.0, (1.0 - null_frac) * col_w);
  }
  return width;
}

}  // namespace rocksql
