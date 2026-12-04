// =============================================================================
// optimizer/cost_model.cpp — Plan Cardinality & Operator Cost Model
// =============================================================================
//
// Implements logical and physical plan-tree cardinality/cost estimation and
// column-statistic propagation (`ResolvePhysicalColumnSources`,
// `ResolveLogicalColumnStatMap`, `EstimateLogicalPlan`, `EstimatePhysicalNode`,
// `EstimateSeqScan*`, `EstimateIndexScan*`, `EstimateSort/TopN/Limit/MergeJoin`).
//
// Core MCV / Equi-Depth Histogram selectivity formulas and unified
// physical/logical predicate & join-step estimation live in
// `optimizer/selectivity_estimator.{hpp,cpp}`.
// =============================================================================

#include "optimizer/cost_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "function/scalar_function.hpp"
#include "optimizer/logical_properties.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/selectivity_estimator.hpp"

namespace rocksql {
namespace {

using namespace optimizer_detail;

// Returns `true` iff `expr` contains a nested subquery or a `VOLATILE` scalar
// function, matching `Pipeline::CanParallelizePipeline()`'s safety barrier.
bool HasUnsafeParallelExpr(const BoundExpr* expr) {
  if (expr == nullptr) {
    return false;
  }
  return AnyBoundExpr(*expr, [](const BoundExpr& e) -> bool {
    if (e.kind == BoundExprKind::SUBQUERY) {
      return true;
    }
    if (e.kind == BoundExprKind::SCALAR_FUNC) {
      const auto& sf = static_cast<const BoundScalarFuncExpr&>(e);
      return sf.func != nullptr &&
             sf.func->volatility == FunctionVolatility::VOLATILE;
    }
    return false;
  });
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

// Mirrors `ForEachPhysicalNodeExpr` for `LogicalJoin`.
bool HasUnsafeLogicalJoinExpr(const LogicalJoin& join) {
  return HasUnsafeParallelExpr(join.condition.get()) ||
         HasUnsafeParallelExpr(join.mark_test_expr.get());
}

// Mirrors `ForEachPhysicalNodeExpr` for `PhysicalHashJoinNode`.
bool HasUnsafePhysicalHashJoinExpr(const PhysicalHashJoinNode& hj) {
  for (const auto& k : hj.build_keys) {
    if (HasUnsafeParallelExpr(k.get())) {
      return true;
    }
  }
  for (const auto& k : hj.probe_keys) {
    if (HasUnsafeParallelExpr(k.get())) {
      return true;
    }
  }
  return HasUnsafeParallelExpr(hj.residual_condition.get()) ||
         HasUnsafeParallelExpr(hj.mark_test_expr.get());
}

// Returns `true` iff `join` has at least one equi-join key spanning its left
// and right inputs (and thus lowers to `HashJoin` rather than sequential NLJ).
bool LogicalJoinHasEquiKey(const LogicalJoin& join) {
  if (join.children.size() < 2 || join.children[0] == nullptr ||
      join.children[1] == nullptr) {
    return false;
  }

  const std::unordered_set<ColumnBinding> left_bindings(
      join.children[0]->bindings.begin(), join.children[0]->bindings.end());
  const std::unordered_set<ColumnBinding> right_bindings(
      join.children[1]->bindings.begin(), join.children[1]->bindings.end());

  if (join.join_type != JoinType::CROSS && join.condition != nullptr) {
    std::vector<const BoundExpr*> conjuncts;
    CollectAndConjunctViews(join.condition.get(), &conjuncts);
    for (const BoundExpr* c : conjuncts) {
      if (c == nullptr || c->kind != BoundExprKind::BINARY) {
        continue;
      }
      const auto& bin = static_cast<const BoundBinaryExpr&>(*c);
      if (bin.op != BinaryOp::EQ &&
          bin.op != BinaryOp::IS_NOT_DISTINCT_FROM) {
        continue;
      }
      std::unordered_set<ColumnBinding> lset;
      std::unordered_set<ColumnBinding> rset;
      CollectReferencedBindings(bin.left.get(), &lset);
      CollectReferencedBindings(bin.right.get(), &rset);

      auto all_in = [](const std::unordered_set<ColumnBinding>& refs,
                       const std::unordered_set<ColumnBinding>& side) {
        return !refs.empty() &&
               std::all_of(refs.begin(), refs.end(),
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

// Projects `PhysicalHashAggNode` output column stat sources from already
// resolved `child_srcs` (shared between `ResolvePhysicalColumnSourcesImpl` and
// `EstimatePhysicalNode(HASH_AGG)` to eliminate redundant subtree re-walks).
std::vector<ColumnStatSource> ProjectHashAggColumnSources(
    const PhysicalHashAggNode& agg,
    const std::vector<ColumnStatSource>& child_srcs) {
  std::unordered_set<size_t> common_gb_indices;
  if (agg.grouping_sets.empty()) {
    for (size_t i = 0; i < agg.group_by.size(); ++i) {
      common_gb_indices.insert(i);
    }
  } else {
    common_gb_indices.insert(agg.grouping_sets[0].begin(),
                             agg.grouping_sets[0].end());
    for (size_t s = 1; s < agg.grouping_sets.size(); ++s) {
      std::unordered_set<size_t> cur(agg.grouping_sets[s].begin(),
                                     agg.grouping_sets[s].end());
      for (auto it = common_gb_indices.begin();
           it != common_gb_indices.end();) {
        if (!cur.contains(*it)) {
          it = common_gb_indices.erase(it);
        } else {
          ++it;
        }
      }
    }
  }

  std::vector<ColumnStatSource> out(agg.schema.size());
  for (size_t i = 0; i < agg.group_by.size() && i < out.size(); ++i) {
    if (!common_gb_indices.contains(i)) {
      continue;
    }
    if (const auto* ref = UnwrapCastColumnRef(agg.group_by[i].get())) {
      if (ref->col_idx < child_srcs.size()) {
        out[i] = ProjectColumnStatSource(agg.group_by[i].get(),
                                         child_srcs[ref->col_idx]);
      }
    }
  }
  return out;
}

// Projects `PhysicalStreamAggNode` output column stat sources from already
// resolved `child_srcs` (every `group_by` slot projects directly).
std::vector<ColumnStatSource> ProjectStreamAggColumnSources(
    const PhysicalStreamAggNode& agg,
    const std::vector<ColumnStatSource>& child_srcs) {
  std::vector<ColumnStatSource> out(agg.schema.size());
  for (size_t i = 0; i < agg.group_by.size() && i < out.size(); ++i) {
    if (const auto* ref = UnwrapCastColumnRef(agg.group_by[i].get())) {
      if (ref->col_idx < child_srcs.size()) {
        out[i] = ProjectColumnStatSource(agg.group_by[i].get(),
                                         child_srcs[ref->col_idx]);
      }
    }
  }
  return out;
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

// Returns `true` iff any aggregate expression in `aggs` uses `DISTINCT`
// (matching `HashAggSink::HasDistinctAgg()` which disables parallel execution).
bool AggListHasDistinct(
    const std::vector<std::unique_ptr<BoundAggExpr>>& aggs) noexcept {
  for (const auto& a : aggs) {
    if (a != nullptr && a->is_distinct) {
      return true;
    }
  }
  return false;
}

// Fetches persisted `TableStats` for `table` when `catalog` is non-null.
std::optional<TableStats> LookupTableStats(const TableCatalogEntry* table,
                                           const Catalog* catalog) {
  if (table == nullptr || catalog == nullptr) {
    return std::nullopt;
  }
  return catalog->GetTableStats(table->table_id);
}

// Estimates the physical row width of `node`, using its O(1) bottom-up cached
// `estimated_row_width_bytes` when populated by `AnnotateNodeCost` to avoid
// `O(N^2)` subtree re-walks on deep physical join spines.
double EstimatePhysicalOutputWidth(const PhysicalPlanNode& node,
                                   const OptimizerContext& ctx) {
  if (node.estimated_row_width_bytes > 0.0) {
    return node.estimated_row_width_bytes;
  }
  const auto srcs = CostModel::ResolvePhysicalColumnSources(node, ctx);
  return CostModel::EstimateSchemaRowWidthBytes(node.schema, srcs);
}

// Estimates the logical row width of `node` using its output schema, bindings,
// and derived `LogicalColumnStatMap`.
double EstimateLogicalOutputWidth(const LogicalPlanNode& node,
                                  LogicalPropertyDeriver& deriver) {
  const LogicalProperties& props = deriver.Derive(node);
  return CostModel::EstimateSchemaRowWidthBytes(node.schema, node.bindings,
                                                props.column_stats);
}

std::vector<ColumnStatSource> ResolvePhysicalColumnSourcesImpl(
    const PhysicalPlanNode& node, const Catalog* catalog,
    const PhysicalCteStatsMap* cte_stats, uint64_t* next_scan_id) {
  switch (node.kind) {
    case PhysicalPlanKind::SEQ_SCAN: {
      const auto& scan = static_cast<const PhysicalSeqScanNode&>(node);
      if (scan.table == nullptr) {
        return {};
      }
      auto srcs = BuildScanColumnSources(*scan.table, scan.projected_col_indices,
                                         catalog);
      const uint64_t scan_id = ++(*next_scan_id);
      for (ColumnStatSource& s : srcs) {
        s.scan_instance_id = scan_id;
      }
      return srcs;
    }

    case PhysicalPlanKind::INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalIndexScanNode&>(node);
      if (scan.table == nullptr) {
        return {};
      }
      auto srcs =
          BuildScanColumnSources(*scan.table, scan.projected_col_indices,
                                 catalog);
      const uint64_t scan_id = ++(*next_scan_id);
      for (ColumnStatSource& s : srcs) {
        s.scan_instance_id = scan_id;
      }
      ApplyIndexSpecPinnedConstants(*scan.table, scan.spec,
                                    scan.projected_col_indices, &srcs);
      return srcs;
    }

    case PhysicalPlanKind::MULTI_INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalMultiIndexScanNode&>(node);
      if (scan.table == nullptr) {
        return {};
      }
      auto srcs =
          BuildScanColumnSources(*scan.table, scan.projected_col_indices,
                                 catalog);
      const uint64_t scan_id = ++(*next_scan_id);
      for (ColumnStatSource& s : srcs) {
        s.scan_instance_id = scan_id;
      }
      if (scan.combine_op == MultiIndexCombineOp::BITMAP_AND) {
        for (const IndexScanSpec& br : scan.branches) {
          ApplyIndexSpecPinnedConstants(*scan.table, br,
                                        scan.projected_col_indices, &srcs);
        }
      }
      return srcs;
    }

    case PhysicalPlanKind::VALUES:
    case PhysicalPlanKind::VIRTUAL_SCAN:
    case PhysicalPlanKind::UNION:
      return std::vector<ColumnStatSource>(node.schema.size());

    case PhysicalPlanKind::TABLE_FUNC: {
      const auto& tf = static_cast<const PhysicalTableFuncNode&>(node);
      return EstimateTableFuncProperties(tf.func, tf.args, tf.schema)
          .col_sources;
    }

    case PhysicalPlanKind::SET_OP: {
      if (!node.children.empty() && node.children[0] != nullptr) {
        auto srcs = ResolvePhysicalColumnSourcesImpl(*node.children[0], catalog,
                                                     cte_stats, next_scan_id);
        for (ColumnStatSource& s : srcs) {
          s.scan_instance_id = 0;
        }
        srcs.resize(node.schema.size());
        return srcs;
      }
      return std::vector<ColumnStatSource>(node.schema.size());
    }

    case PhysicalPlanKind::CTE_SCAN: {
      const auto& cs = static_cast<const PhysicalCteScanNode&>(node);
      if (cte_stats != nullptr) {
        if (const auto it = cte_stats->cte_producers.find(cs.cte_id);
            it != cte_stats->cte_producers.end()) {
          auto srcs = it->second.col_sources;
          std::unordered_map<uint64_t, uint64_t> id_remap;
          for (ColumnStatSource& s : srcs) {
            if (s.scan_instance_id == 0) {
              continue;
            }
            auto [rit, inserted] = id_remap.try_emplace(s.scan_instance_id, 0u);
            if (inserted) {
              rit->second = ++(*next_scan_id);
            }
            s.scan_instance_id = rit->second;
          }
          srcs.resize(node.schema.size());
          return srcs;
        }
      }
      return std::vector<ColumnStatSource>(node.schema.size());
    }

    case PhysicalPlanKind::WORK_TABLE_SCAN: {
      const auto& wts = static_cast<const PhysicalWorkTableScanNode&>(node);
      if (cte_stats != nullptr) {
        if (const auto it = cte_stats->work_table_producers.find(wts.cte_id);
            it != cte_stats->work_table_producers.end()) {
          auto srcs = it->second.col_sources;
          srcs.resize(node.schema.size());
          return srcs;
        }
      }
      return std::vector<ColumnStatSource>(node.schema.size());
    }

    case PhysicalPlanKind::RECURSIVE_UNION: {
      if (!node.children.empty() && node.children[0] != nullptr) {
        auto srcs = ResolvePhysicalColumnSourcesImpl(*node.children[0], catalog,
                                                     cte_stats, next_scan_id);
        ClearPinnedConstantsPhysical(&srcs);
        srcs.resize(node.schema.size());
        return srcs;
      }
      return std::vector<ColumnStatSource>(node.schema.size());
    }

    case PhysicalPlanKind::CTE_ANCHOR: {
      const auto& anc = static_cast<const PhysicalCteAnchorNode&>(node);
      if (anc.children.size() >= 2 && anc.children[0] != nullptr &&
          anc.children[1] != nullptr) {
        auto prod_srcs = ResolvePhysicalColumnSourcesImpl(
            *anc.children[0], catalog, cte_stats, next_scan_id);
        PhysicalCteStatsMap extended;
        if (cte_stats != nullptr) {
          extended = *cte_stats;
        }
        extended.cte_producers[anc.cte_id] = PhysicalCteStats{
            anc.children[0]->estimated_rows, std::move(prod_srcs)};
        return ResolvePhysicalColumnSourcesImpl(*anc.children[1], catalog,
                                                &extended, next_scan_id);
      }
      return std::vector<ColumnStatSource>(node.schema.size());
    }

    case PhysicalPlanKind::FILTER: {
      const auto& filter = static_cast<const PhysicalFilterNode&>(node);
      if (!filter.children.empty() && filter.children[0] != nullptr) {
        auto srcs = ResolvePhysicalColumnSourcesImpl(
            *filter.children[0], catalog, cte_stats, next_scan_id);
        ApplyFilterPinnedConstantsPhysical(filter.predicate.get(), &srcs);
        return srcs;
      }
      return std::vector<ColumnStatSource>(node.schema.size());
    }

    case PhysicalPlanKind::SORT:
    case PhysicalPlanKind::TOP_N:
    case PhysicalPlanKind::LIMIT:
    case PhysicalPlanKind::DISTINCT:
    case PhysicalPlanKind::SORTED_DISTINCT:
    case PhysicalPlanKind::LOCK_ROWS:
      if (!node.children.empty() && node.children[0] != nullptr) {
        return ResolvePhysicalColumnSourcesImpl(*node.children[0], catalog,
                                                cte_stats, next_scan_id);
      }
      return std::vector<ColumnStatSource>(node.schema.size());

    case PhysicalPlanKind::WINDOW:
    case PhysicalPlanKind::PARTITIONED_TOP_N: {
      std::vector<ColumnStatSource> srcs;
      if (!node.children.empty() && node.children[0] != nullptr) {
        srcs = ResolvePhysicalColumnSourcesImpl(*node.children[0], catalog,
                                                cte_stats, next_scan_id);
      }
      srcs.resize(node.schema.size());
      return srcs;
    }

    case PhysicalPlanKind::PROJECTION: {
      const auto& proj = static_cast<const PhysicalProjectionNode&>(node);
      std::vector<ColumnStatSource> child_srcs;
      if (!proj.children.empty() && proj.children[0] != nullptr) {
        child_srcs = ResolvePhysicalColumnSourcesImpl(
            *proj.children[0], catalog, cte_stats, next_scan_id);
      }
      std::vector<ColumnStatSource> out(proj.expressions.size());
      for (size_t i = 0; i < proj.expressions.size(); ++i) {
        if (const auto* ref = UnwrapCastColumnRef(proj.expressions[i].get())) {
          if (ref->col_idx < child_srcs.size()) {
            out[i] = ProjectColumnStatSource(proj.expressions[i].get(),
                                             child_srcs[ref->col_idx]);
          }
        }
      }
      return out;
    }

    case PhysicalPlanKind::HASH_AGG: {
      const auto& agg = static_cast<const PhysicalHashAggNode&>(node);
      std::vector<ColumnStatSource> child_srcs;
      if (!agg.children.empty() && agg.children[0] != nullptr) {
        child_srcs = ResolvePhysicalColumnSourcesImpl(
            *agg.children[0], catalog, cte_stats, next_scan_id);
      }
      return ProjectHashAggColumnSources(agg, child_srcs);
    }

    case PhysicalPlanKind::STREAM_AGG: {
      const auto& agg = static_cast<const PhysicalStreamAggNode&>(node);
      std::vector<ColumnStatSource> child_srcs;
      if (!agg.children.empty() && agg.children[0] != nullptr) {
        child_srcs = ResolvePhysicalColumnSourcesImpl(
            *agg.children[0], catalog, cte_stats, next_scan_id);
      }
      return ProjectStreamAggColumnSources(agg, child_srcs);
    }

    case PhysicalPlanKind::HASH_JOIN: {
      const auto& hj = static_cast<const PhysicalHashJoinNode&>(node);
      if (hj.children.size() < 2 || hj.children[0] == nullptr ||
          hj.children[1] == nullptr) {
        return std::vector<ColumnStatSource>(hj.schema.size());
      }
      auto build_srcs = ResolvePhysicalColumnSourcesImpl(
          *hj.children[0], catalog, cte_stats, next_scan_id);
      auto probe_srcs = ResolvePhysicalColumnSourcesImpl(
          *hj.children[1], catalog, cte_stats, next_scan_id);
      if (hj.join_type == JoinType::SEMI || hj.join_type == JoinType::ANTI) {
        return probe_srcs;
      }
      if (hj.join_type == JoinType::MARK) {
        probe_srcs.emplace_back();
        return probe_srcs;
      }
      if (hj.join_type == JoinType::LEFT || hj.join_type == JoinType::FULL) {
        ClearPinnedConstantsPhysical(&probe_srcs);
      }
      if (hj.join_type == JoinType::RIGHT || hj.join_type == JoinType::FULL ||
          hj.join_type == JoinType::SINGLE) {
        ClearPinnedConstantsPhysical(&build_srcs);
      }
      std::vector<ColumnStatSource> out;
      out.reserve(build_srcs.size() + probe_srcs.size());
      if (hj.output_build_first) {
        out.insert(out.end(), build_srcs.begin(), build_srcs.end());
        out.insert(out.end(), probe_srcs.begin(), probe_srcs.end());
      } else {
        out.insert(out.end(), probe_srcs.begin(), probe_srcs.end());
        out.insert(out.end(), build_srcs.begin(), build_srcs.end());
      }
      return out;
    }

    case PhysicalPlanKind::MERGE_JOIN: {
      const auto& mj = static_cast<const PhysicalMergeJoinNode&>(node);
      if (mj.children.size() < 2 || mj.children[0] == nullptr ||
          mj.children[1] == nullptr) {
        return std::vector<ColumnStatSource>(mj.schema.size());
      }
      auto l_srcs = ResolvePhysicalColumnSourcesImpl(*mj.children[0], catalog,
                                                     cte_stats, next_scan_id);
      if (mj.join_type == JoinType::SEMI || mj.join_type == JoinType::ANTI) {
        return l_srcs;
      }
      auto r_srcs = ResolvePhysicalColumnSourcesImpl(*mj.children[1], catalog,
                                                     cte_stats, next_scan_id);
      if (mj.join_type == JoinType::LEFT || mj.join_type == JoinType::FULL) {
        ClearPinnedConstantsPhysical(&r_srcs);
      }
      if (mj.join_type == JoinType::RIGHT || mj.join_type == JoinType::FULL) {
        ClearPinnedConstantsPhysical(&l_srcs);
      }
      l_srcs.insert(l_srcs.end(), r_srcs.begin(), r_srcs.end());
      return l_srcs;
    }

    case PhysicalPlanKind::NESTED_LOOP_JOIN: {
      const auto& nlj = static_cast<const PhysicalNestedLoopJoinNode&>(node);
      if (nlj.children.size() < 2 || nlj.children[0] == nullptr ||
          nlj.children[1] == nullptr) {
        return std::vector<ColumnStatSource>(nlj.schema.size());
      }
      auto l_srcs = ResolvePhysicalColumnSourcesImpl(*nlj.children[0], catalog,
                                                     cte_stats, next_scan_id);
      if (nlj.join_type == JoinType::SEMI || nlj.join_type == JoinType::ANTI) {
        return l_srcs;
      }
      if (nlj.join_type == JoinType::MARK) {
        l_srcs.emplace_back();
        return l_srcs;
      }
      auto r_srcs = ResolvePhysicalColumnSourcesImpl(*nlj.children[1], catalog,
                                                     cte_stats, next_scan_id);
      if (nlj.join_type == JoinType::LEFT || nlj.join_type == JoinType::FULL ||
          nlj.join_type == JoinType::SINGLE) {
        ClearPinnedConstantsPhysical(&r_srcs);
      }
      if (nlj.join_type == JoinType::RIGHT || nlj.join_type == JoinType::FULL) {
        ClearPinnedConstantsPhysical(&l_srcs);
      }
      l_srcs.insert(l_srcs.end(), r_srcs.begin(), r_srcs.end());
      return l_srcs;
    }

    case PhysicalPlanKind::DEPENDENT_JOIN: {
      const auto& dj = static_cast<const PhysicalDependentJoinNode&>(node);
      if (dj.children.size() < 2 || dj.children[0] == nullptr ||
          dj.children[1] == nullptr) {
        return std::vector<ColumnStatSource>(dj.schema.size());
      }
      auto l_srcs = ResolvePhysicalColumnSourcesImpl(*dj.children[0], catalog,
                                                     cte_stats, next_scan_id);
      if (dj.join_type == JoinType::SEMI || dj.join_type == JoinType::ANTI) {
        return l_srcs;
      }
      if (dj.join_type == JoinType::MARK) {
        l_srcs.emplace_back();
        return l_srcs;
      }
      auto r_srcs = ResolvePhysicalColumnSourcesImpl(*dj.children[1], catalog,
                                                     cte_stats, next_scan_id);
      if (dj.join_type == JoinType::LEFT || dj.join_type == JoinType::SINGLE) {
        ClearPinnedConstantsPhysical(&r_srcs);
      }
      l_srcs.insert(l_srcs.end(), r_srcs.begin(), r_srcs.end());
      return l_srcs;
    }

    case PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
      const auto& inlj =
          static_cast<const PhysicalIndexNestedLoopJoinNode&>(node);
      if (inlj.children.size() < 2 || inlj.children[0] == nullptr ||
          inlj.children[1] == nullptr) {
        return std::vector<ColumnStatSource>(inlj.schema.size());
      }
      auto outer_srcs = ResolvePhysicalColumnSourcesImpl(
          *inlj.children[0], catalog, cte_stats, next_scan_id);
      if (inlj.join_type == JoinType::SEMI ||
          inlj.join_type == JoinType::ANTI) {
        return outer_srcs;
      }
      auto inner_srcs = ResolvePhysicalColumnSourcesImpl(
          *inlj.children[1], catalog, cte_stats, next_scan_id);
      if (inlj.join_type == JoinType::LEFT || inlj.join_type == JoinType::FULL) {
        ClearPinnedConstantsPhysical(&inner_srcs);
      }
      std::vector<ColumnStatSource> out;
      out.reserve(outer_srcs.size() + inner_srcs.size());
      if (inlj.output_outer_first) {
        out.insert(out.end(), outer_srcs.begin(), outer_srcs.end());
        out.insert(out.end(), inner_srcs.begin(), inner_srcs.end());
      } else {
        out.insert(out.end(), inner_srcs.begin(), inner_srcs.end());
        out.insert(out.end(), outer_srcs.begin(), outer_srcs.end());
      }
      return out;
    }

    case PhysicalPlanKind::INSERT:
    case PhysicalPlanKind::UPDATE:
    case PhysicalPlanKind::DELETE:
      return std::vector<ColumnStatSource>(node.schema.size());
  }

  return {};
}

std::vector<ColumnStatSource> ResolvePhysicalColumnSourcesRoot(
    const PhysicalPlanNode& node, const Catalog* catalog,
    const PhysicalCteStatsMap* cte_stats) {
  uint64_t next_scan_id = 0;
  return ResolvePhysicalColumnSourcesImpl(node, catalog, cte_stats,
                                          &next_scan_id);
}

// Extracts a non-negative compile-time constant integer from a `LIMIT` or
// `OFFSET` `BoundExpr`, returning `std::nullopt` for dynamic expressions
// (parameters, scalar functions, or subqueries) or `NULL`.
std::optional<int64_t> ExtractConstLimitValue(const BoundExpr* expr) noexcept {
  return CostModel::ExtractConstLimitValue(expr);
}

// Estimates post-LIMIT/OFFSET row cardinality. Constant expressions use exact
// arithmetic; non-constant dynamic `LIMIT` expressions fall back to a
// conservative cap so upstream operators remain reasonably priced.
double EstimateLimitRows(double child_rows, const BoundExpr* limit_expr,
                         const BoundExpr* offset_expr) noexcept {
  const double offset_rows =
      static_cast<double>(ExtractConstLimitValue(offset_expr).value_or(0));
  double rem = std::max(0.0, child_rows - offset_rows);

  if (limit_expr != nullptr) {
    if (const auto const_limit = ExtractConstLimitValue(limit_expr);
        const_limit.has_value()) {
      rem = std::min(rem, static_cast<double>(*const_limit));
    } else {
      constexpr double kDefaultDynamicLimitRows = 10.0;
      rem = std::min(rem, kDefaultDynamicLimitRows);
    }
  }

  return rem;
}

// Estimates post-LIMIT/OFFSET `(rows, total_cost, startup_cost)` using the
// child's `startup_cost` vs streaming run cost (`child.cost - child.startup_cost`).
// When a static constant `LIMIT` stops a streaming subtree early (e.g.
// `Limit(IndexScan)`), only the fetched fraction of streaming cost is charged,
// whereas full pipeline blockers (`Sort`, `HashAgg`, `Distinct`) still pay
// their full `startup_cost`.
CostEstimate EstimateLimitCost(const CostEstimate& child_est,
                               const BoundExpr* limit_expr,
                               const BoundExpr* offset_expr) noexcept {
  const double rem = EstimateLimitRows(child_est.rows, limit_expr, offset_expr);
  const double child_startup = std::clamp(child_est.startup_cost, 0.0,
                                          std::max(0.0, child_est.cost));
  const double run_cost = std::max(0.0, child_est.cost - child_startup);

  const std::optional<int64_t> const_limit = ExtractConstLimitValue(limit_expr);
  const std::optional<int64_t> const_offset =
      (offset_expr == nullptr) ? std::optional<int64_t>{0}
                               : ExtractConstLimitValue(offset_expr);

  if (!const_limit.has_value() || !const_offset.has_value()) {
    return CostEstimate{rem, child_est.cost, child_startup};
  }

  const double offset_d = static_cast<double>(*const_offset);
  const double fetch_d =
      std::min(std::max(0.0, child_est.rows),
               offset_d + static_cast<double>(*const_limit));
  const double fetch_frac =
      (child_est.rows > 0.0) ? std::clamp(fetch_d / child_est.rows, 0.0, 1.0)
                             : 0.0;
  const double offset_frac =
      (child_est.rows > 0.0) ? std::clamp(offset_d / child_est.rows, 0.0, 1.0)
                             : 0.0;

  return CostEstimate{rem, child_startup + run_cost * fetch_frac,
                      child_startup + run_cost * offset_frac};
}

}  // namespace

double CostModel::EstimateSelectivity(
    const BoundExpr* predicate,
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

double CostModel::EstimateSeqScanRows(const TableCatalogEntry& table,
                                      const Catalog* catalog) {
  if (catalog != nullptr) {
    if (auto stats = catalog->GetTableStats(table.table_id); stats.has_value()) {
      return static_cast<double>(stats->row_count);
    }
  }
  return kDefaultTableRows;
}

double CostModel::WidthFactor(double row_width_bytes,
                              const CostParameters& params) noexcept {
  const double base = std::max(1.0, params.baseline_row_width_bytes);
  const double excess = std::max(0.0, (row_width_bytes - base) / base);
  return 1.0 + std::max(0.0, params.row_width_cost_weight) * excess;
}

double CostModel::EstimateSeqScanCost(double table_rows,
                                      const CostParameters& params,
                                      double row_width_bytes,
                                      uint32_t max_parallel_workers) noexcept {
  const double clamped = std::max(0.0, table_rows);
  const double seq_cost =
      clamped * params.seq_page_cost * WidthFactor(row_width_bytes, params);

  // Charge `parallel_setup_cost` once at the parallel pipeline source while
  // keeping `startup_cost == 0.0` so `LIMIT K` never pays false startup
  // distortion. Never price parallel slower than sequential execution.
  const uint32_t dop =
      EffectiveParallelDop(clamped, max_parallel_workers, params);
  if (dop <= 1u) {
    return seq_cost;
  }
  const double par_cost =
      params.parallel_setup_cost + seq_cost / AmdahlSpeedup(dop, params);
  return std::min(seq_cost, par_cost);
}

double CostModel::EstimateIndexScanCost(double est_rows, bool no_extra_lookup,
                                        size_t range_count,
                                        const CostParameters& params,
                                        bool is_pk_point_get,
                                        double table_width_bytes,
                                        double index_width_bytes) noexcept {
  const double clamped = std::max(0.0, est_rows);
  const double seeks = static_cast<double>(std::max<size_t>(1, range_count));

  // Primary-key point lookups use RocksDB Bloom-filtered `DB::Get`
  // (`point_get_cost`) directly against the base row.
  if (is_pk_point_get) {
    return seeks * params.point_get_cost +
           clamped * params.index_covering_row_cost *
               WidthFactor(table_width_bytes, params);
  }

  // Covering secondary indexes scan compact index entries (`index_width_bytes`)
  // without touching wide base-table payloads; non-covering lookups perform a
  // random RocksDB point-Get per matched row scaled by `table_width_bytes`.
  const double row_cost =
      no_extra_lookup
          ? (params.index_covering_row_cost *
             WidthFactor(index_width_bytes, params))
          : (params.random_page_cost *
             WidthFactor(table_width_bytes, params));
  return clamped * row_cost + params.index_seek_cost * seeks;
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
    const size_t rc =
        (i < branch_range_counts.size()) ? std::max<size_t>(1, branch_range_counts[i]) : 1;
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

double CostModel::EstimateIndexSpecSelectivity(const TableCatalogEntry& table,
                                               const IndexScanSpec& spec,
                                               const Catalog* catalog,
                                               SelectivityConfig sel_cfg) {
  if (spec.ranges.empty()) {
    return 0.0;
  }

  std::optional<TableStats> tbl_stats;
  if (catalog != nullptr) {
    tbl_stats = catalog->GetTableStats(table.table_id);
  }
  const double base_rows =
      (tbl_stats.has_value() && tbl_stats->row_count > 0)
          ? static_cast<double>(tbl_stats->row_count)
          : kDefaultTableRows;

  std::vector<uint32_t> key_cols;
  if (spec.index.has_value()) {
    key_cols.reserve(spec.index->key_columns.size());
    for (const IndexColumnDef& kc : spec.index->key_columns) {
      key_cols.push_back(kc.col_idx);
    }
  } else {
    key_cols = table.pk_col_indices;
  }

  // Combine per-range selectivities using inclusion-exclusion independence so
  // overlapping multi-range OR/IN scans remain bounded cleanly in `[0, 1]`.
  double fail_prob = 1.0;
  for (const IndexScanRange& rng : spec.ranges) {
    const double rng_sel = EstimateSingleRangeSelectivity(
        table, key_cols, rng, tbl_stats, base_rows, sel_cfg);
    fail_prob *= (1.0 - rng_sel);
  }
  return std::clamp(1.0 - fail_prob, 0.0, 1.0);
}

double CostModel::EstimateInljPerProbeRows(const TableCatalogEntry& table,
                                           const IndexScanSpec& spec,
                                           const Catalog* catalog,
                                           SelectivityConfig sel_cfg) {
  if (spec.ranges.empty()) {
    return 0.0;
  }

  const double base_rows = EstimateSeqScanRows(table, catalog);
  const bool has_stats =
      (catalog != nullptr && catalog->GetTableStats(table.table_id).has_value());

  double sel = 0.0;
  if (has_stats) {
    sel = EstimateIndexSpecSelectivity(table, spec, catalog, sel_cfg);
  } else {
    // Without table statistics, apply per-prefix equality selectivity (`0.1^m`)
    // so selective FK/PK equality probes accurately beat full-table HashJoin
    // while unfiltered large outer tables still prefer HashJoin.
    double fail_prob = 1.0;
    for (const IndexScanRange& rng : spec.ranges) {
      double r_sel = 1.0;
      if (rng.is_point_lookup) {
        r_sel = 1.0 / std::max(1.0, base_rows);
      } else {
        for (size_t i = 0; i < rng.eq_prefix_exprs.size(); ++i) {
          r_sel *= kDefaultEqSelectivity;
        }
        if (rng.range_low.has_value() || rng.range_high.has_value()) {
          r_sel *= kDefaultRangeSelectivity;
        }
      }
      fail_prob *= (1.0 - std::clamp(r_sel, 0.0, 1.0));
    }
    sel = std::clamp(1.0 - fail_prob, 0.0, 1.0);
  }

  double per_probe = base_rows * sel;
  if (spec.AllPointLookups()) {
    per_probe =
        std::min(per_probe, static_cast<double>(spec.ranges.size()));
  }
  return std::max(0.0, per_probe);
}

double CostModel::EstimateInljCost(
    const CostEstimate& outer_est, double per_probe_inner_rows,
    bool inner_no_extra_lookup, size_t inner_range_count, double out_rows,
    bool has_residual_filter, const CostParameters& params,
    double inner_table_width_bytes, double inner_index_width_bytes) noexcept {
  const double outer_rows = std::max(0.0, outer_est.rows);
  const double clamped_inner = std::max(0.0, per_probe_inner_rows);
  const double seeks =
      static_cast<double>(std::max<size_t>(1, inner_range_count));
  const double row_factor =
      (inner_no_extra_lookup
           ? (params.index_covering_row_cost *
              WidthFactor(inner_index_width_bytes, params))
           : (params.random_page_cost *
              WidthFactor(inner_table_width_bytes, params))) +
      (has_residual_filter ? params.inlj_residual_row_cost : 0.0);
  const double per_probe_cost =
      clamped_inner * row_factor + params.inlj_probe_setup_cost * seeks;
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

CostEstimate CostModel::EstimateLogicalPlan(const LogicalPlanNode& node,
                                            const Catalog* catalog) {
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

  const Catalog* catalog = ctx.catalog;
  const CostParameters& params = ctx.config.cost;
  LogicalPropertyDeriver& deriver = *ctx.logical_props;

  switch (node.kind) {
    case LogicalPlanKind::GET: {
      const auto& get = static_cast<const LogicalGet&>(node);
      const LogicalProperties& props = deriver.Derive(node);
      double row_width = 64.0;
      if (get.table != nullptr) {
        const auto tbl_stats = LookupTableStats(get.table.get(), catalog);
        row_width = EstimateTableRowWidthBytes(*get.table, tbl_stats);
      }
      double cost = EstimateSeqScanCost(props.estimated_rows, params, row_width,
                                        ctx.config.max_parallel_workers);
      if (!ctx.config.toggles.enable_seqscan) {
        cost += params.disable_cost;
      }
      return CostEstimate{props.estimated_rows, cost, 0.0};
    }

    case LogicalPlanKind::VIRTUAL_SCAN: {
      const LogicalProperties& props = deriver.Derive(node);
      return CostEstimate{props.estimated_rows,
                          EstimateSeqScanCost(props.estimated_rows, params)};
    }

    case LogicalPlanKind::INDEX_SCAN: {
      const auto& scan = static_cast<const LogicalIndexScan&>(node);
      if (scan.table == nullptr) {
        return CostEstimate{1.0, params.index_seek_cost};
      }
      const LogicalProperties& props = deriver.Derive(node);
      const bool no_extra =
          !scan.spec.index.has_value() || scan.spec.is_covering;
      const bool is_pk_point_get =
          !scan.spec.index.has_value() && scan.spec.AllPointLookups();
      const auto tbl_stats = LookupTableStats(scan.table.get(), catalog);
      const double table_width =
          EstimateTableRowWidthBytes(*scan.table, tbl_stats);
      const double index_width =
          EstimateIndexKeyWidthBytes(*scan.table, scan.spec, tbl_stats);
      const double total_cost = EstimateIndexScanCost(
          props.estimated_rows, no_extra, scan.spec.ranges.size(), params,
          is_pk_point_get, table_width, index_width);
      const double seek_unit =
          is_pk_point_get ? params.point_get_cost : params.index_seek_cost;
      const double startup =
          seek_unit *
          static_cast<double>(std::max<size_t>(1, scan.spec.ranges.size()));
      return CostEstimate{props.estimated_rows, total_cost,
                          std::min(startup, total_cost)};
    }

    case LogicalPlanKind::MULTI_INDEX_SCAN: {
      const auto& scan = static_cast<const LogicalMultiIndexScan&>(node);
      if (scan.table == nullptr) {
        return CostEstimate{1.0, params.index_seek_cost};
      }
      const LogicalProperties& props = deriver.Derive(node);
      const double base_rows = EstimateSeqScanRows(*scan.table, catalog);
      std::vector<double> branch_rows;
      std::vector<size_t> branch_range_counts;
      branch_rows.reserve(scan.branches.size());
      branch_range_counts.reserve(scan.branches.size());
      for (const IndexScanSpec& br : scan.branches) {
        const double bsel = EstimateIndexSpecSelectivity(
            *scan.table, br, catalog, SelectivityConfigFrom(ctx));
        double brows = base_rows * bsel;
        if (br.AllPointLookups()) {
          brows = std::min(brows, static_cast<double>(br.ranges.size()));
        }
        branch_rows.push_back(brows);
        branch_range_counts.push_back(br.ranges.size());
      }
      const auto tbl_stats = LookupTableStats(scan.table.get(), catalog);
      const double table_width =
          EstimateTableRowWidthBytes(*scan.table, tbl_stats);
      const double total_cost = EstimateMultiIndexScanCost(
          scan.combine_op, branch_rows, branch_range_counts,
          props.estimated_rows, scan.projected_col_indices.empty(), params,
          table_width);
      // PK collection + sort/merge completes before first row is emitted.
      const double startup = total_cost * 0.5;
      return CostEstimate{props.estimated_rows, total_cost, startup};
    }

    case LogicalPlanKind::VALUES: {
      const LogicalProperties& props = deriver.Derive(node);
      return CostEstimate{props.estimated_rows, props.estimated_rows * 0.5, 0.0};
    }

    case LogicalPlanKind::TABLE_FUNC: {
      const LogicalProperties& props = deriver.Derive(node);
      return CostEstimate{props.estimated_rows, props.estimated_rows * 0.5,
                          0.0};
    }

    case LogicalPlanKind::CTE_SCAN:
    case LogicalPlanKind::WORK_TABLE_SCAN: {
      const LogicalProperties& props = deriver.Derive(node);
      return CostEstimate{props.estimated_rows, props.estimated_rows * 0.1, 0.0};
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
      scoped_ctes.work_table_producers[ru.cte_id] = CteProducerProperties{
          std::move(wt_props), ru.children[0]->bindings};
      OptimizerContext rec_ctx = ctx;
      rec_ctx.cte_props = &scoped_ctes;
      const CostEstimate re = EstimateLogicalPlan(*ru.children[1], rec_ctx);
      const LogicalProperties& self_props = deriver.Derive(node);
      return CostEstimate{self_props.estimated_rows,
                          ae.cost + re.cost * 10.0, ae.startup_cost};
    }

    case LogicalPlanKind::WINDOW: {
      const auto& win = static_cast<const LogicalWindow&>(node);
      if (win.children.empty() || win.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const CostEstimate ce = EstimateLogicalPlan(*win.children[0], ctx);
      const double win_cpu =
          ce.rows * 1.2 * static_cast<double>(std::max<size_t>(1, win.windows.size()));
      return CostEstimate{ce.rows, ce.cost + win_cpu, ce.startup_cost};
    }

    case LogicalPlanKind::PARTITIONED_TOP_N: {
      const auto& ptn = static_cast<const LogicalPartitionedTopN&>(node);
      if (ptn.children.empty() || ptn.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const CostEstimate ce = EstimateLogicalPlan(*ptn.children[0], ctx);
      const LogicalProperties& self_props = deriver.Derive(node);
      const double out_rows = self_props.estimated_rows;
      const double row_width = EstimateLogicalOutputWidth(*ptn.children[0], deriver);
      const double mem_bytes = out_rows * (row_width + 64.0);
      if (ctx.config.work_mem_bytes > 0 &&
          mem_bytes > static_cast<double>(ctx.config.work_mem_bytes)) {
        CostEstimate sort_est = EstimateSortCost(
            ce, params, row_width, ctx.config.work_mem_bytes,
            /*max_parallel_workers=*/1, /*child_parallel_eligible=*/false);
        return CostEstimate{out_rows, sort_est.cost, sort_est.cost};
      }
      const double log_k = std::log2(
          std::max(2.0, static_cast<double>(std::max<int64_t>(1, ptn.limit_k))));
      const double cpu = ce.rows * log_k * params.topn_heap_comparison_cost;
      const double total = ce.cost + cpu;
      return CostEstimate{out_rows, total, total};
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
      const double total =
          le.cost + re.cost + (le.rows + re.rows) * 1.5;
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
      return EstimateLogicalJoinStep(join.join_type, l_est, r_est,
                                     join.condition.get(), combined_stats,
                                     has_equi, params,
                                     SelectivityConfigFrom(ctx),
                                     &join_ctx);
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

    case LogicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
      const auto& inlj = static_cast<const LogicalIndexNestedLoopJoin&>(node);
      if (inlj.children.size() < 2 || inlj.children[0] == nullptr ||
          inlj.children[1] == nullptr ||
          inlj.children[1]->kind != LogicalPlanKind::INDEX_SCAN) {
        return CostEstimate{0.0, 0.0};
      }

      const CostEstimate outer_est =
          EstimateLogicalPlan(*inlj.children[0], ctx);
      const auto& inner_scan =
          static_cast<const LogicalIndexScan&>(*inlj.children[1]);
      if (inner_scan.table == nullptr) {
        return outer_est;
      }

      const double per_probe_rows = EstimateInljPerProbeRows(
          *inner_scan.table, inner_scan.spec, catalog,
          SelectivityConfigFrom(ctx));
      const LogicalProperties& self_props = deriver.Derive(node);
      const bool no_extra =
          !inner_scan.spec.index.has_value() || inner_scan.spec.is_covering;
      const bool has_residual = inlj.inner_residual_filter != nullptr ||
                                inlj.residual_condition != nullptr;
      const auto inner_tbl_stats =
          LookupTableStats(inner_scan.table.get(), catalog);
      const double inner_table_width =
          EstimateTableRowWidthBytes(*inner_scan.table, inner_tbl_stats);
      const double inner_index_width = EstimateIndexKeyWidthBytes(
          *inner_scan.table, inner_scan.spec, inner_tbl_stats);
      const double cost = EstimateInljCost(
          outer_est, per_probe_rows, no_extra, inner_scan.spec.ranges.size(),
          self_props.estimated_rows, has_residual, params, inner_table_width,
          inner_index_width);
      return CostEstimate{self_props.estimated_rows, cost,
                          outer_est.startup_cost};
    }

    case LogicalPlanKind::AGGREGATE: {
      const auto& agg = static_cast<const LogicalAggregate&>(node);
      if (agg.children.empty() || agg.children[0] == nullptr) {
        return CostEstimate{1.0, 1.0, 1.0};
      }
      const CostEstimate child_est =
          EstimateLogicalPlan(*agg.children[0], ctx);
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
      return EstimateHashAggCost(child_est, self_props.estimated_rows,
                                 set_count, has_distinct_agg, out_width,
                                 child_width, ctx.config.work_mem_bytes,
                                 ctx.config.max_parallel_workers, child_par,
                                 params);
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
          std::unordered_set<ColumnBinding> sort_binding_set(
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

      const CostEstimate child_est =
          EstimateLogicalPlan(*lim.children[0], ctx);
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

CostEstimate CostModel::EstimatePhysicalNode(const PhysicalPlanNode& node,
                                             const Catalog* catalog) {
  OptimizerContext default_ctx;
  default_ctx.catalog = catalog;
  return EstimatePhysicalNode(node, default_ctx);
}

CostEstimate CostModel::EstimatePhysicalNode(const PhysicalPlanNode& node,
                                             const OptimizerContext& ctx) {
  const Catalog* catalog = ctx.catalog;
  const CostParameters& params = ctx.config.cost;
  const SelectivityConfig sel_cfg = SelectivityConfigFrom(ctx);

  switch (node.kind) {
    case PhysicalPlanKind::SEQ_SCAN: {
      const auto& scan = static_cast<const PhysicalSeqScanNode&>(node);
      const double rows =
          scan.table ? EstimateSeqScanRows(*scan.table, catalog)
                     : kDefaultTableRows;
      double row_width = 64.0;
      if (scan.table != nullptr) {
        const auto tbl_stats = LookupTableStats(scan.table.get(), catalog);
        row_width = EstimateTableRowWidthBytes(*scan.table, tbl_stats);
      }
      return CostEstimate{
          rows,
          EstimateSeqScanCost(rows, params, row_width,
                              ctx.config.max_parallel_workers),
          0.0};
    }

    case PhysicalPlanKind::VIRTUAL_SCAN: {
      const auto& vs = static_cast<const PhysicalVirtualScanNode&>(node);
      const double rows = EstimateVirtualTableRows(vs.virtual_table, catalog);
      return CostEstimate{rows, EstimateSeqScanCost(rows, params)};
    }

    case PhysicalPlanKind::INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalIndexScanNode&>(node);
      if (scan.table == nullptr) {
        return CostEstimate{1.0, params.index_seek_cost};
      }
      const double base_rows = EstimateSeqScanRows(*scan.table, catalog);
      const double sel = EstimateIndexSpecSelectivity(*scan.table, scan.spec,
                                                      catalog, sel_cfg);
      double est_rows = base_rows * sel;
      if (scan.spec.AllPointLookups()) {
        est_rows = std::min(est_rows,
                            static_cast<double>(scan.spec.ranges.size()));
      }
      const bool no_extra =
          !scan.spec.index.has_value() || scan.spec.is_covering;
      const bool is_pk_point_get =
          !scan.spec.index.has_value() && scan.spec.AllPointLookups();
      const auto tbl_stats = LookupTableStats(scan.table.get(), catalog);
      const double table_width =
          EstimateTableRowWidthBytes(*scan.table, tbl_stats);
      const double index_width =
          EstimateIndexKeyWidthBytes(*scan.table, scan.spec, tbl_stats);
      const double total_cost = EstimateIndexScanCost(
          est_rows, no_extra, scan.spec.ranges.size(), params, is_pk_point_get,
          table_width, index_width);
      const double seek_unit =
          is_pk_point_get ? params.point_get_cost : params.index_seek_cost;
      const double startup =
          seek_unit *
          static_cast<double>(std::max<size_t>(1, scan.spec.ranges.size()));
      return CostEstimate{est_rows, total_cost, std::min(startup, total_cost)};
    }

    case PhysicalPlanKind::MULTI_INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalMultiIndexScanNode&>(node);
      if (scan.table == nullptr) {
        return CostEstimate{1.0, params.index_seek_cost};
      }
      const double base_rows = EstimateSeqScanRows(*scan.table, catalog);
      std::vector<double> branch_rows;
      std::vector<size_t> branch_range_counts;
      branch_rows.reserve(scan.branches.size());
      branch_range_counts.reserve(scan.branches.size());
      double combined_sel =
          (scan.combine_op == MultiIndexCombineOp::BITMAP_OR) ? 0.0 : 1.0;
      double prod_miss = 1.0;
      for (const IndexScanSpec& br : scan.branches) {
        const double bsel = EstimateIndexSpecSelectivity(
            *scan.table, br, catalog, SelectivityConfigFrom(ctx));
        double brows = base_rows * bsel;
        if (br.AllPointLookups()) {
          brows = std::min(brows, static_cast<double>(br.ranges.size()));
        }
        branch_rows.push_back(brows);
        branch_range_counts.push_back(br.ranges.size());
        if (scan.combine_op == MultiIndexCombineOp::BITMAP_OR) {
          prod_miss *= (1.0 - std::clamp(bsel, 0.0, 1.0));
        } else {
          combined_sel *= std::clamp(bsel, 0.0, 1.0);
        }
      }
      if (scan.combine_op == MultiIndexCombineOp::BITMAP_OR) {
        combined_sel = 1.0 - prod_miss;
      }
      double est_rows = std::max(1.0, base_rows * combined_sel);
      if (scan.fallback_predicate != nullptr) {
        std::vector<uint32_t> full_cols(scan.table->columns.size());
        for (uint32_t c = 0; c < static_cast<uint32_t>(full_cols.size()); ++c) {
          full_cols[c] = c;
        }
        auto full_srcs =
            BuildScanColumnSources(*scan.table, full_cols, catalog);
        for (ColumnStatSource& s : full_srcs) {
          s.scan_instance_id = 1;
        }
        const double pred_sel =
            EstimateSelectivity(scan.fallback_predicate.get(), full_srcs,
                                sel_cfg);
        est_rows = std::max(1.0, base_rows * pred_sel);
      }
      const auto tbl_stats = LookupTableStats(scan.table.get(), catalog);
      const double table_width =
          EstimateTableRowWidthBytes(*scan.table, tbl_stats);
      const double total_cost = EstimateMultiIndexScanCost(
          scan.combine_op, branch_rows, branch_range_counts, est_rows,
          scan.projected_col_indices.empty(), params, table_width);
      return CostEstimate{est_rows, total_cost, total_cost * 0.5};
    }

    case PhysicalPlanKind::VALUES: {
      const auto& vals = static_cast<const PhysicalValuesNode&>(node);
      const double rows = static_cast<double>(vals.rows.size());
      return CostEstimate{rows, rows * 0.5, 0.0};
    }

    case PhysicalPlanKind::TABLE_FUNC: {
      const auto& tf = static_cast<const PhysicalTableFuncNode&>(node);
      const TableFuncEstimate est =
          EstimateTableFuncProperties(tf.func, tf.args, tf.schema);
      return CostEstimate{est.estimated_rows, est.estimated_rows * 0.5, 0.0};
    }

    case PhysicalPlanKind::CTE_SCAN: {
      const auto& cs = static_cast<const PhysicalCteScanNode&>(node);
      if (ctx.physical_cte_stats != nullptr) {
        if (const auto it = ctx.physical_cte_stats->cte_producers.find(cs.cte_id);
            it != ctx.physical_cte_stats->cte_producers.end()) {
          const double rows = std::max(0.0, it->second.estimated_rows);
          return CostEstimate{rows, rows * 0.1, 0.0};
        }
      }
      return CostEstimate{100.0, 10.0, 0.0};
    }

    case PhysicalPlanKind::WORK_TABLE_SCAN: {
      const auto& wts = static_cast<const PhysicalWorkTableScanNode&>(node);
      if (ctx.physical_cte_stats != nullptr) {
        if (const auto it =
                ctx.physical_cte_stats->work_table_producers.find(wts.cte_id);
            it != ctx.physical_cte_stats->work_table_producers.end()) {
          const double rows = std::max(0.0, it->second.estimated_rows);
          return CostEstimate{rows, rows * 0.1, 0.0};
        }
      }
      return CostEstimate{100.0, 10.0, 0.0};
    }

    case PhysicalPlanKind::CTE_ANCHOR: {
      if (node.children.size() < 2 || node.children[0] == nullptr ||
          node.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& prod = *node.children[0];
      const PhysicalPlanNode& cons = *node.children[1];
      return CostEstimate{cons.estimated_rows,
                          prod.estimated_cost + cons.estimated_cost,
                          prod.estimated_cost + cons.estimated_startup_cost};
    }

    case PhysicalPlanKind::RECURSIVE_UNION: {
      if (node.children.size() < 2 || node.children[0] == nullptr ||
          node.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& anc = *node.children[0];
      const PhysicalPlanNode& rec = *node.children[1];
      const double est_rows = std::max(1.0, anc.estimated_rows * 10.0);
      return CostEstimate{est_rows, anc.estimated_cost + rec.estimated_cost * 10.0,
                          anc.estimated_startup_cost};
    }

    case PhysicalPlanKind::WINDOW: {
      const auto& win = static_cast<const PhysicalWindowNode&>(node);
      if (win.children.empty() || win.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const double rows = win.children[0]->estimated_rows;
      const double win_cpu =
          rows * 1.2 * static_cast<double>(std::max<size_t>(1, win.windows.size()));
      return CostEstimate{rows, win.children[0]->estimated_cost + win_cpu,
                          win.children[0]->estimated_startup_cost};
    }

    case PhysicalPlanKind::PARTITIONED_TOP_N: {
      const auto& ptn = static_cast<const PhysicalPartitionedTopNNode&>(node);
      if (ptn.children.empty() || ptn.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& child = *ptn.children[0];
      const CostEstimate ce{child.estimated_rows, child.estimated_cost,
                            child.estimated_startup_cost};
      double part_ndv = 1.0;
      if (!ptn.partition_by.empty()) {
        const auto child_srcs = ResolvePhysicalColumnSourcesRoot(
            child, catalog, ctx.physical_cte_stats);
        std::vector<const BoundExpr*> part_exprs;
        part_exprs.reserve(ptn.partition_by.size());
        for (const auto& p : ptn.partition_by) {
          part_exprs.push_back(p.get());
        }
        part_ndv = EstimateMultiColDistinctRowsPhysical(
            part_exprs, child_srcs, child.estimated_rows,
            sel_cfg.enable_extended_stats, /*unknown_col_default_ndv=*/10.0);
      }
      const double out_rows = std::min(
          child.estimated_rows,
          std::max(1.0,
                   part_ndv *
                       static_cast<double>(std::max<int64_t>(1, ptn.limit_k))));
      const double row_width = EstimatePhysicalOutputWidth(child, ctx);
      const double mem_bytes = out_rows * (row_width + 64.0);
      if (ctx.config.work_mem_bytes > 0 &&
          mem_bytes > static_cast<double>(ctx.config.work_mem_bytes)) {
        CostEstimate sort_est = EstimateSortCost(
            ce, params, row_width, ctx.config.work_mem_bytes,
            /*max_parallel_workers=*/1, /*child_parallel_eligible=*/false);
        return CostEstimate{out_rows, sort_est.cost, sort_est.cost};
      }
      const double log_k = std::log2(
          std::max(2.0, static_cast<double>(std::max<int64_t>(1, ptn.limit_k))));
      const double cpu = child.estimated_rows * log_k *
                         params.topn_heap_comparison_cost;
      const double total = child.estimated_cost + cpu;
      return CostEstimate{out_rows, total, total};
    }

    case PhysicalPlanKind::SET_OP: {
      const auto& s = static_cast<const PhysicalSetOpNode&>(node);
      if (s.children.size() < 2 || s.children[0] == nullptr ||
          s.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const double lr = s.children[0]->estimated_rows;
      const double rr = s.children[1]->estimated_rows;
      const auto l_src_vec = ResolvePhysicalColumnSourcesRoot(
          *s.children[0], catalog, ctx.physical_cte_stats);
      const auto r_src_vec = ResolvePhysicalColumnSourcesRoot(
          *s.children[1], catalog, ctx.physical_cte_stats);
      std::vector<const ColumnStatSource*> l_ptrs;
      l_ptrs.reserve(l_src_vec.size());
      for (const ColumnStatSource& src : l_src_vec) {
        l_ptrs.push_back(&src);
      }
      std::vector<const ColumnStatSource*> r_ptrs;
      r_ptrs.reserve(r_src_vec.size());
      for (const ColumnStatSource& src : r_src_vec) {
        r_ptrs.push_back(&src);
      }
      const double est_rows = EstimateSetOpRows(
          s.op, lr, rr, l_ptrs, r_ptrs, sel_cfg.enable_extended_stats);
      const double total = s.children[0]->estimated_cost +
                           s.children[1]->estimated_cost + (lr + rr) * 1.5;
      return CostEstimate{est_rows, total, total};
    }

    case PhysicalPlanKind::UNION: {
      double total_rows = 0.0;
      double total_cost = 0.0;
      double first_startup = 0.0;
      bool saw_child = false;
      for (const auto& ch : node.children) {
        if (ch != nullptr) {
          if (!saw_child) {
            first_startup = ch->estimated_startup_cost;
            saw_child = true;
          }
          total_rows += ch->estimated_rows;
          total_cost += ch->estimated_cost;
        }
      }
      return CostEstimate{total_rows, total_cost + total_rows * 0.05,
                          first_startup};
    }

    case PhysicalPlanKind::FILTER: {
      const auto& filter = static_cast<const PhysicalFilterNode&>(node);
      if (filter.children.empty() || filter.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& ch = *filter.children[0];
      const auto col_srcs = ResolvePhysicalColumnSourcesRoot(
          ch, catalog, ctx.physical_cte_stats);
      const double sel =
          EstimateSelectivity(filter.predicate.get(), col_srcs, sel_cfg);
      return CostEstimate{ch.estimated_rows * sel,
                          ch.estimated_cost + ch.estimated_rows * 0.1,
                          ch.estimated_startup_cost};
    }

    case PhysicalPlanKind::PROJECTION: {
      if (node.children.empty() || node.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& ch = *node.children[0];
      return CostEstimate{ch.estimated_rows,
                          ch.estimated_cost + ch.estimated_rows * 0.05,
                          ch.estimated_startup_cost};
    }

    case PhysicalPlanKind::HASH_JOIN: {
      const auto& hj = static_cast<const PhysicalHashJoinNode&>(node);
      if (hj.children.size() < 2 || hj.children[0] == nullptr ||
          hj.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& build = *hj.children[0];
      const PhysicalPlanNode& probe = *hj.children[1];
      const CostEstimate b_est{build.estimated_rows, build.estimated_cost,
                               build.estimated_startup_cost};
      const CostEstimate p_est{probe.estimated_rows, probe.estimated_cost,
                               probe.estimated_startup_cost};

      // Reconstruct equi-pair selectivity over build_keys & probe_keys plus
      // optional residual condition over `hj.schema`. Share one monotonic
      // `next_scan_id` counter across both children so self-joins remain
      // strictly isolated.
      uint64_t next_scan_id = 0;
      auto build_srcs = ResolvePhysicalColumnSourcesImpl(
          build, catalog, ctx.physical_cte_stats, &next_scan_id);
      auto probe_srcs = ResolvePhysicalColumnSourcesImpl(
          probe, catalog, ctx.physical_cte_stats, &next_scan_id);

      double total_sel = 1.0;
      const size_t n_keys = std::min(hj.build_keys.size(), hj.probe_keys.size());
      std::vector<EquiJoinPairSpec> equi_pairs;
      equi_pairs.reserve(n_keys);
      for (size_t i = 0; i < n_keys; ++i) {
        const auto* b_ref = UnwrapCastColumnRef(hj.build_keys[i].get());
        const auto* p_ref = UnwrapCastColumnRef(hj.probe_keys[i].get());
        const ColumnStatSource* b_src =
            (b_ref != nullptr && b_ref->col_idx < build_srcs.size())
                ? &build_srcs[b_ref->col_idx]
                : nullptr;
        const ColumnStatSource* p_src =
            (p_ref != nullptr && p_ref->col_idx < probe_srcs.size())
                ? &probe_srcs[p_ref->col_idx]
                : nullptr;
        const bool null_safe =
            (i < hj.null_safe_keys.size() && hj.null_safe_keys[i]);
        const bool fk_cast_safe =
            (UnwrapLosslessJoinColRef(hj.build_keys[i].get()) != nullptr &&
             UnwrapLosslessJoinColRef(hj.probe_keys[i].get()) != nullptr);
        equi_pairs.push_back(
            EquiJoinPairSpec{b_src, p_src, null_safe, fk_cast_safe});
      }
      if (!equi_pairs.empty()) {
        total_sel *= EstimateEquiJoinPairsSelectivity(
            equi_pairs, b_est.rows, p_est.rows, catalog, ctx.snapshot_read_ts);
      }

      if (hj.residual_condition != nullptr) {
        // Evaluate `residual_condition` against pre-null-padding `build_srcs`
        // and `probe_srcs` (which share `next_scan_id` for self-join isolation)
        // because `ON` residuals are tested BEFORE outer-join NULL-padding.
        std::vector<ColumnStatSource> cond_srcs;
        cond_srcs.reserve(build_srcs.size() + probe_srcs.size());
        if (hj.join_type == JoinType::SEMI || hj.join_type == JoinType::ANTI ||
            hj.join_type == JoinType::MARK || !hj.output_build_first) {
          cond_srcs.insert(cond_srcs.end(), probe_srcs.begin(),
                           probe_srcs.end());
          cond_srcs.insert(cond_srcs.end(), build_srcs.begin(),
                           build_srcs.end());
        } else {
          cond_srcs.insert(cond_srcs.end(), build_srcs.begin(),
                           build_srcs.end());
          cond_srcs.insert(cond_srcs.end(), probe_srcs.begin(),
                           probe_srcs.end());
        }
        total_sel *= EstimateSelectivity(hj.residual_condition.get(), cond_srcs,
                                         sel_cfg);
      }

      const double inner_rows = b_est.rows * p_est.rows * total_sel;
      double out_rows = inner_rows;
      if (hj.join_type == JoinType::LEFT) {
        out_rows = std::max(b_est.rows, inner_rows);
      } else if (hj.join_type == JoinType::RIGHT) {
        out_rows = std::max(p_est.rows, inner_rows);
      } else if (hj.join_type == JoinType::FULL) {
        out_rows = std::max(std::max(b_est.rows, p_est.rows), inner_rows);
      } else if (hj.join_type == JoinType::SEMI) {
        out_rows = std::min(p_est.rows, std::max(0.0, inner_rows));
      } else if (hj.join_type == JoinType::ANTI) {
        out_rows = std::max(
            0.0, p_est.rows - std::min(p_est.rows, std::max(0.0, inner_rows)));
      } else if (hj.join_type == JoinType::MARK ||
                 hj.join_type == JoinType::SINGLE) {
        out_rows = p_est.rows;
      }

      JoinCostContext join_ctx;
      join_ctx.catalog = catalog;
      join_ctx.snapshot_read_ts = ctx.snapshot_read_ts;
      join_ctx.work_mem_bytes = ctx.config.work_mem_bytes;
      join_ctx.max_parallel_workers = ctx.config.max_parallel_workers;
      join_ctx.left_width_bytes =
          (build.estimated_row_width_bytes > 0.0)
              ? build.estimated_row_width_bytes
              : EstimateSchemaRowWidthBytes(build.schema, build_srcs);
      join_ctx.right_width_bytes =
          (probe.estimated_row_width_bytes > 0.0)
              ? probe.estimated_row_width_bytes
              : EstimateSchemaRowWidthBytes(probe.schema, probe_srcs);
      const bool unsafe_hj_expr = HasUnsafePhysicalHashJoinExpr(hj);
      join_ctx.left_parallel_eligible =
          !unsafe_hj_expr && PhysicalSubtreeHasParallelSource(build, &ctx);
      join_ctx.right_parallel_eligible =
          !unsafe_hj_expr && PhysicalSubtreeHasParallelSource(probe, &ctx);
      return EstimateHashJoinStepCost(hj.join_type, b_est, p_est, out_rows,
                                      params, &join_ctx,
                                      /*forced_left_is_build=*/true);
    }

    case PhysicalPlanKind::MERGE_JOIN: {
      const auto& mj = static_cast<const PhysicalMergeJoinNode&>(node);
      if (mj.children.size() < 2 || mj.children[0] == nullptr ||
          mj.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& left = *mj.children[0];
      const PhysicalPlanNode& right = *mj.children[1];
      const CostEstimate l_est{left.estimated_rows, left.estimated_cost,
                               left.estimated_startup_cost};
      const CostEstimate r_est{right.estimated_rows, right.estimated_cost,
                               right.estimated_startup_cost};

      uint64_t next_scan_id = 0;
      auto left_srcs = ResolvePhysicalColumnSourcesImpl(
          left, catalog, ctx.physical_cte_stats, &next_scan_id);
      auto right_srcs = ResolvePhysicalColumnSourcesImpl(
          right, catalog, ctx.physical_cte_stats, &next_scan_id);

      double total_sel = 1.0;
      const size_t n_keys = std::min(mj.left_keys.size(), mj.right_keys.size());
      std::vector<EquiJoinPairSpec> equi_pairs;
      equi_pairs.reserve(n_keys);
      for (size_t i = 0; i < n_keys; ++i) {
        const auto* l_ref = UnwrapCastColumnRef(mj.left_keys[i].get());
        const auto* r_ref = UnwrapCastColumnRef(mj.right_keys[i].get());
        const ColumnStatSource* l_src =
            (l_ref != nullptr && l_ref->col_idx < left_srcs.size())
                ? &left_srcs[l_ref->col_idx]
                : nullptr;
        const ColumnStatSource* r_src =
            (r_ref != nullptr && r_ref->col_idx < right_srcs.size())
                ? &right_srcs[r_ref->col_idx]
                : nullptr;
        const bool fk_cast_safe =
            (UnwrapLosslessJoinColRef(mj.left_keys[i].get()) != nullptr &&
             UnwrapLosslessJoinColRef(mj.right_keys[i].get()) != nullptr);
        equi_pairs.push_back(
            EquiJoinPairSpec{l_src, r_src, /*null_safe=*/false, fk_cast_safe});
      }
      if (!equi_pairs.empty()) {
        total_sel *= EstimateEquiJoinPairsSelectivity(
            equi_pairs, l_est.rows, r_est.rows, catalog, ctx.snapshot_read_ts);
      }

      if (mj.residual_condition != nullptr) {
        std::vector<ColumnStatSource> cond_srcs;
        cond_srcs.reserve(left_srcs.size() + right_srcs.size());
        cond_srcs.insert(cond_srcs.end(), left_srcs.begin(), left_srcs.end());
        cond_srcs.insert(cond_srcs.end(), right_srcs.begin(), right_srcs.end());
        total_sel *= EstimateSelectivity(mj.residual_condition.get(), cond_srcs,
                                         sel_cfg);
      }

      const double inner_rows = l_est.rows * r_est.rows * total_sel;
      double out_rows = inner_rows;
      if (mj.join_type == JoinType::LEFT) {
        out_rows = std::max(l_est.rows, inner_rows);
      } else if (mj.join_type == JoinType::RIGHT) {
        out_rows = std::max(r_est.rows, inner_rows);
      } else if (mj.join_type == JoinType::FULL) {
        out_rows = std::max(std::max(l_est.rows, r_est.rows), inner_rows);
      } else if (mj.join_type == JoinType::SEMI) {
        out_rows = std::min(l_est.rows, std::max(0.0, inner_rows));
      } else if (mj.join_type == JoinType::ANTI) {
        out_rows = std::max(
            0.0, l_est.rows - std::min(l_est.rows, std::max(0.0, inner_rows)));
      }

      return EstimateMergeJoinCost(l_est, r_est, out_rows, params);
    }

    case PhysicalPlanKind::NESTED_LOOP_JOIN: {
      const auto& nlj = static_cast<const PhysicalNestedLoopJoinNode&>(node);
      if (nlj.children.size() < 2 || nlj.children[0] == nullptr ||
          nlj.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const CostEstimate l_est{nlj.children[0]->estimated_rows,
                               nlj.children[0]->estimated_cost,
                               nlj.children[0]->estimated_startup_cost};
      const CostEstimate r_est{nlj.children[1]->estimated_rows,
                               nlj.children[1]->estimated_cost,
                               nlj.children[1]->estimated_startup_cost};
      uint64_t next_scan_id = 0;
      auto combined = ResolvePhysicalColumnSourcesImpl(
          *nlj.children[0], catalog, ctx.physical_cte_stats, &next_scan_id);
      auto r_srcs = ResolvePhysicalColumnSourcesImpl(
          *nlj.children[1], catalog, ctx.physical_cte_stats, &next_scan_id);
      combined.insert(combined.end(), r_srcs.begin(), r_srcs.end());
      JoinCostContext join_ctx;
      join_ctx.catalog = catalog;
      join_ctx.snapshot_read_ts = ctx.snapshot_read_ts;
      join_ctx.work_mem_bytes = ctx.config.work_mem_bytes;
      join_ctx.max_parallel_workers = ctx.config.max_parallel_workers;
      return EstimateJoinStep(nlj.join_type, l_est, r_est, nlj.condition.get(),
                              combined, /*is_hash_join=*/false, params,
                              sel_cfg, &join_ctx);
    }

    case PhysicalPlanKind::DEPENDENT_JOIN: {
      const auto& dj = static_cast<const PhysicalDependentJoinNode&>(node);
      if (dj.children.size() < 2 || dj.children[0] == nullptr ||
          dj.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const double l_rows = std::max(0.0, dj.children[0]->estimated_rows);
      const double r_rows = std::max(0.0, dj.children[1]->estimated_rows);
      double out_rows = l_rows;
      if (dj.join_type == JoinType::INNER) {
        out_rows = l_rows * std::max(1.0, r_rows);
      } else if (dj.join_type == JoinType::LEFT) {
        out_rows = std::max(l_rows, l_rows * r_rows);
      } else if (dj.join_type == JoinType::SEMI ||
                 dj.join_type == JoinType::ANTI) {
        out_rows = l_rows * 0.5;
      }
      const double cost = dj.children[0]->estimated_cost +
                          l_rows * std::max(1.0, dj.children[1]->estimated_cost);
      return CostEstimate{out_rows, cost,
                          dj.children[0]->estimated_startup_cost};
    }

    case PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
      const auto& inlj =
          static_cast<const PhysicalIndexNestedLoopJoinNode&>(node);
      if (inlj.children.size() < 2 || inlj.children[0] == nullptr ||
          inlj.children[1] == nullptr ||
          inlj.children[1]->kind != PhysicalPlanKind::INDEX_SCAN) {
        return CostEstimate{0.0, 0.0, 0.0};
      }

      const CostEstimate outer_est{inlj.children[0]->estimated_rows,
                                   inlj.children[0]->estimated_cost,
                                   inlj.children[0]->estimated_startup_cost};
      const auto& inner_scan =
          static_cast<const PhysicalIndexScanNode&>(*inlj.children[1]);
      if (inner_scan.table == nullptr) {
        return outer_est;
      }

      const double per_probe_rows = EstimateInljPerProbeRows(
          *inner_scan.table, inner_scan.spec, catalog, sel_cfg);
      double residual_sel = 1.0;
      if (inlj.inner_residual_filter != nullptr) {
        const auto inner_srcs = ResolvePhysicalColumnSourcesRoot(
            inner_scan, catalog, ctx.physical_cte_stats);
        residual_sel *= EstimateSelectivity(inlj.inner_residual_filter.get(),
                                            inner_srcs, sel_cfg);
      }
      if (inlj.residual_condition != nullptr) {
        uint64_t next_scan_id = 0;
        auto combined = ResolvePhysicalColumnSourcesImpl(
            *inlj.children[0], catalog, ctx.physical_cte_stats, &next_scan_id);
        auto inner_srcs = ResolvePhysicalColumnSourcesImpl(
            inner_scan, catalog, ctx.physical_cte_stats, &next_scan_id);
        combined.insert(combined.end(), inner_srcs.begin(), inner_srcs.end());
        residual_sel *= EstimateSelectivity(inlj.residual_condition.get(),
                                            combined, sel_cfg);
      }

      const double matched_rows =
          outer_est.rows * per_probe_rows * std::clamp(residual_sel, 0.0, 1.0);
      double out_rows = matched_rows;
      if (inlj.join_type == JoinType::LEFT) {
        out_rows = std::max(outer_est.rows, matched_rows);
      } else if (inlj.join_type == JoinType::SEMI) {
        out_rows = std::min(outer_est.rows, std::max(0.0, matched_rows));
      } else if (inlj.join_type == JoinType::ANTI) {
        out_rows = std::max(
            0.0,
            outer_est.rows - std::min(outer_est.rows, std::max(0.0, matched_rows)));
      }

      const bool no_extra =
          !inner_scan.spec.index.has_value() || inner_scan.spec.is_covering;
      const bool has_residual = inlj.inner_residual_filter != nullptr ||
                                inlj.residual_condition != nullptr;
      const auto inner_tbl_stats =
          LookupTableStats(inner_scan.table.get(), catalog);
      const double inner_table_width =
          EstimateTableRowWidthBytes(*inner_scan.table, inner_tbl_stats);
      const double inner_index_width = EstimateIndexKeyWidthBytes(
          *inner_scan.table, inner_scan.spec, inner_tbl_stats);
      const double cost = EstimateInljCost(
          outer_est, per_probe_rows, no_extra, inner_scan.spec.ranges.size(),
          out_rows, has_residual, params, inner_table_width, inner_index_width);
      return CostEstimate{out_rows, cost, outer_est.startup_cost};
    }

    case PhysicalPlanKind::HASH_AGG: {
      const auto& agg = static_cast<const PhysicalHashAggNode&>(node);
      if (agg.children.empty() || agg.children[0] == nullptr) {
        return CostEstimate{1.0, 1.0, 1.0};
      }
      const PhysicalPlanNode& ch = *agg.children[0];
      const CostEstimate ch_est{ch.estimated_rows, ch.estimated_cost,
                                ch.estimated_startup_cost};
      const size_t set_count =
          agg.grouping_sets.empty() ? 1 : agg.grouping_sets.size();
      const auto ch_srcs = ResolvePhysicalColumnSourcesRoot(
          ch, catalog, ctx.physical_cte_stats);
      const double child_width =
          (ch.estimated_row_width_bytes > 0.0)
              ? ch.estimated_row_width_bytes
              : EstimateSchemaRowWidthBytes(ch.schema, ch_srcs);
      const auto agg_srcs = ProjectHashAggColumnSources(agg, ch_srcs);
      const double out_width = EstimateSchemaRowWidthBytes(agg.schema, agg_srcs);
      const bool has_distinct_agg = AggListHasDistinct(agg.aggregates);
      const bool child_par =
          !HasUnsafeAggExpr(agg.group_by, agg.aggregates) &&
          PhysicalSubtreeHasParallelSource(ch, &ctx);

      if (agg.group_by.empty()) {
        return EstimateHashAggCost(
            ch_est, static_cast<double>(set_count), set_count, has_distinct_agg,
            out_width, child_width, ctx.config.work_mem_bytes,
            ctx.config.max_parallel_workers, child_par, params);
      }

      auto estimate_set_ndv = [&](const std::vector<size_t>& indices) {
        std::vector<const BoundExpr*> active_exprs;
        active_exprs.reserve(indices.size());
        for (size_t idx : indices) {
          if (idx < agg.group_by.size()) {
            active_exprs.push_back(agg.group_by[idx].get());
          } else {
            active_exprs.push_back(nullptr);
          }
        }
        return EstimateMultiColDistinctRowsPhysical(
            active_exprs, ch_srcs, ch.estimated_rows,
            sel_cfg.enable_extended_stats, /*unknown_col_default_ndv=*/10.0);
      };

      double out_rows = 0.0;
      if (agg.grouping_sets.empty()) {
        std::vector<size_t> all_idx(agg.group_by.size());
        for (size_t i = 0; i < agg.group_by.size(); ++i) {
          all_idx[i] = i;
        }
        out_rows = estimate_set_ndv(all_idx);
      } else {
        for (const auto& gs : agg.grouping_sets) {
          out_rows += gs.empty() ? 1.0 : estimate_set_ndv(gs);
        }
      }
      return EstimateHashAggCost(
          ch_est, std::max(1.0, out_rows), set_count, has_distinct_agg,
          out_width, child_width, ctx.config.work_mem_bytes,
          ctx.config.max_parallel_workers, child_par, params);
    }

    case PhysicalPlanKind::STREAM_AGG: {
      const auto& agg = static_cast<const PhysicalStreamAggNode&>(node);
      if (agg.children.empty() || agg.children[0] == nullptr) {
        return CostEstimate{1.0, 1.0, 0.0};
      }
      const PhysicalPlanNode& ch = *agg.children[0];
      const CostEstimate ch_est{ch.estimated_rows, ch.estimated_cost,
                                ch.estimated_startup_cost};
      if (agg.group_by.empty()) {
        return EstimateStreamAggCost(ch_est, 1.0, params);
      }

      const auto ch_srcs = ResolvePhysicalColumnSourcesRoot(
          ch, catalog, ctx.physical_cte_stats);
      std::vector<const BoundExpr*> active_exprs;
      active_exprs.reserve(agg.group_by.size());
      for (const auto& gb : agg.group_by) {
        active_exprs.push_back(gb.get());
      }
      const double out_rows = EstimateMultiColDistinctRowsPhysical(
          active_exprs, ch_srcs, ch.estimated_rows,
          sel_cfg.enable_extended_stats, /*unknown_col_default_ndv=*/10.0);
      return EstimateStreamAggCost(ch_est, std::max(1.0, out_rows), params);
    }

    case PhysicalPlanKind::SORT: {
      const auto& sort = static_cast<const PhysicalSortNode&>(node);
      if (sort.children.empty() || sort.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& ch = *sort.children[0];
      const double sort_width = EstimatePhysicalOutputWidth(ch, ctx);
      const bool child_par =
          !HasUnsafeOrderExpr(sort.order_by, nullptr, nullptr) &&
          PhysicalSubtreeHasParallelSource(ch, &ctx);
      return EstimateSortCost(
          CostEstimate{ch.estimated_rows, ch.estimated_cost,
                       ch.estimated_startup_cost},
          params, sort_width, ctx.config.work_mem_bytes,
          ctx.config.max_parallel_workers, child_par);
    }

    case PhysicalPlanKind::TOP_N: {
      const auto& topn = static_cast<const PhysicalTopNNode&>(node);
      if (topn.children.empty() || topn.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& ch = *topn.children[0];
      const CostEstimate ch_est{ch.estimated_rows, ch.estimated_cost,
                                ch.estimated_startup_cost};
      const double topn_width = EstimatePhysicalOutputWidth(ch, ctx);
      const bool child_par =
          !HasUnsafeOrderExpr(topn.order_by, topn.limit.get(),
                              topn.offset.get()) &&
          PhysicalSubtreeHasParallelSource(ch, &ctx);

      const auto const_limit = ExtractConstLimitValue(topn.limit.get());
      const auto const_offset =
          (topn.offset == nullptr) ? std::optional<int64_t>{0}
                                   : ExtractConstLimitValue(topn.offset.get());

      if (const_limit.has_value() && const_offset.has_value()) {
        if (*const_limit == 0) {
          return CostEstimate{0.0, 0.0, 0.0};
        }
        const double fetch_k = static_cast<double>(*const_offset) +
                               static_cast<double>(*const_limit);
        const CostEstimate heap_est = EstimateTopNHeapCost(
            ch_est, fetch_k, params, topn_width, ctx.config.work_mem_bytes,
            ctx.config.max_parallel_workers, child_par);
        const double out_rows = std::min(
            static_cast<double>(*const_limit),
            std::max(0.0, ch_est.rows - static_cast<double>(*const_offset)));
        return CostEstimate{out_rows, heap_est.cost, heap_est.startup_cost};
      }

      // Dynamic `LIMIT` / `OFFSET`: conservatively price as full Sort with
      // clamped row estimate.
      const CostEstimate sort_est = EstimateSortCost(
          ch_est, params, topn_width, ctx.config.work_mem_bytes,
          ctx.config.max_parallel_workers, child_par);
      const double out_rows = EstimateLimitRows(ch_est.rows, topn.limit.get(),
                                                topn.offset.get());
      return CostEstimate{out_rows, sort_est.cost, sort_est.startup_cost};
    }

    case PhysicalPlanKind::LIMIT: {
      const auto& lim = static_cast<const PhysicalLimitNode&>(node);
      if (lim.children.empty() || lim.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& ch = *lim.children[0];
      const CostEstimate ch_est{ch.estimated_rows, ch.estimated_cost,
                                ch.estimated_startup_cost};
      return EstimateLimitCost(ch_est, lim.limit.get(), lim.offset.get());
    }

    case PhysicalPlanKind::DISTINCT: {
      if (node.children.empty() || node.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& ch = *node.children[0];
      const CostEstimate ch_est{ch.estimated_rows, ch.estimated_cost,
                                ch.estimated_startup_cost};
      const auto ch_srcs = ResolvePhysicalColumnSourcesRoot(
          ch, catalog, ctx.physical_cte_stats);
      const double dist_width = EstimateSchemaRowWidthBytes(ch.schema, ch_srcs);
      const bool child_par = PhysicalSubtreeHasParallelSource(ch, &ctx);
      double out_rows = ch.estimated_rows * 0.7;
      if (sel_cfg.enable_extended_stats && ch.estimated_rows > 0.0) {
        if (const auto ext_rows = EstimateDistinctNodeRowsPhysical(
                ch_srcs, ch.estimated_rows, sel_cfg.enable_extended_stats);
            ext_rows.has_value()) {
          out_rows = *ext_rows;
        }
      }
      return EstimateDistinctCost(ch_est, out_rows, dist_width,
                                  ctx.config.work_mem_bytes,
                                  ctx.config.max_parallel_workers, child_par,
                                  params);
    }

    case PhysicalPlanKind::SORTED_DISTINCT: {
      if (node.children.empty() || node.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& ch = *node.children[0];
      const CostEstimate ch_est{ch.estimated_rows, ch.estimated_cost,
                                ch.estimated_startup_cost};
      const auto ch_srcs = ResolvePhysicalColumnSourcesRoot(
          ch, catalog, ctx.physical_cte_stats);
      double out_rows = ch.estimated_rows * 0.7;
      if (sel_cfg.enable_extended_stats && ch.estimated_rows > 0.0) {
        if (const auto ext_rows = EstimateDistinctNodeRowsPhysical(
                ch_srcs, ch.estimated_rows, sel_cfg.enable_extended_stats);
            ext_rows.has_value()) {
          out_rows = *ext_rows;
        }
      }
      return EstimateSortedDistinctCost(ch_est, out_rows, params);
    }

    case PhysicalPlanKind::LOCK_ROWS: {
      if (node.children.empty() || node.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& ch = *node.children[0];
      return CostEstimate{ch.estimated_rows,
                          ch.estimated_cost + ch.estimated_rows * 0.25,
                          ch.estimated_startup_cost};
    }

    case PhysicalPlanKind::INSERT:
    case PhysicalPlanKind::UPDATE:
    case PhysicalPlanKind::DELETE: {
      if (node.children.empty() || node.children[0] == nullptr) {
        return CostEstimate{0.0, 0.0};
      }
      const PhysicalPlanNode& ch = *node.children[0];
      return CostEstimate{ch.estimated_rows,
                          ch.estimated_cost + ch.estimated_rows * 2.0};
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
                                 ctx.cte_props,
                                 SelectivityConfigFrom(ctx));
  return deriver.Derive(node).column_stats;
}

LogicalColumnStatMap CostModel::ResolveLogicalColumnStatMap(
    const LogicalPlanNode& node, const Catalog* catalog) {
  OptimizerContext default_ctx;
  default_ctx.catalog = catalog;
  return ResolveLogicalColumnStatMap(node, default_ctx);
}

std::vector<ColumnStatSource> CostModel::ResolvePhysicalColumnSources(
    const PhysicalPlanNode& node, const OptimizerContext& ctx) {
  return ResolvePhysicalColumnSourcesRoot(node, ctx.catalog,
                                          ctx.physical_cte_stats);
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
        mj_est.cost + (cfg.toggles.enable_mergejoin ? 0.0 : params.disable_cost);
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
    const CostEstimate sort_est = EstimateSortCost(
        child_est, params, row_width_bytes, work_mem_bytes,
        max_parallel_workers, child_parallel_eligible);
    return CostEstimate{out_rows, sort_est.cost, sort_est.startup_cost};
  }
  if (work_mem_bytes > 0 && rows > 0.0) {
    constexpr double kTopNRowOverheadBytes = 24.0;
    const double heap_mem =
        out_rows * (std::max(0.0, row_width_bytes) + kTopNRowOverheadBytes);
    if (heap_mem > static_cast<double>(work_mem_bytes)) {
      const CostEstimate sort_est = EstimateSortCost(
          child_est, params, row_width_bytes, work_mem_bytes,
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
  const CostEstimate sort_est = EstimateSortCost(
      child_est, params, row_width_bytes, work_mem_bytes, max_parallel_workers,
      child_parallel_eligible);
  return CostEstimate{out_rows, sort_est.cost, sort_est.startup_cost};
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
        (join_ctx != nullptr)
            ? (left_is_build ? join_ctx->left_width_bytes
                             : join_ctx->right_width_bytes)
            : 64.0;
    const double probe_width =
        (join_ctx != nullptr)
            ? (left_is_build ? join_ctx->right_width_bytes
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
      const double build_mem =
          build_rows * (std::max(0.0, build_width) + kHashJoinBuildOverheadBytes);
      const double limit_bytes = static_cast<double>(work_mem_bytes);
      if (build_mem > limit_bytes) {
        spilled = true;
        const double ratio = build_mem / limit_bytes;
        const double passes =
            std::max(1.0, std::ceil(std::log(ratio) / std::log(16.0)));
        spill_cost =
            (build_rows * WidthFactor(build_width, params) +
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
        const double par_build =
            base_build_cpu / AmdahlSpeedup(dop, params) +
            build_rows * params.parallel_tuple_cost;
        build_cpu = std::min(base_build_cpu, par_build);
      }
    }

    // Probe CPU (+ parallel probe ONLY when `!spilled`, matching
    // `Pipeline::CanParallelizePipeline()`).
    const double base_probe_cpu =
        probe_rows * params.hash_probe_row_cost +
        clamped_out * params.join_output_row_cost;
    double probe_cpu = base_probe_cpu;
    if (!spilled && probe_par_ok) {
      const uint32_t dop = EffectiveParallelDop(probe_rows, max_par, params);
      if (dop > 1u) {
        const double par_probe =
            base_probe_cpu / AmdahlSpeedup(dop, params) +
            clamped_out * params.parallel_tuple_cost;
        probe_cpu = std::min(base_probe_cpu, par_probe);
      }
    }

    const double total_cost =
        left_est.cost + right_est.cost + build_cpu + probe_cpu + spill_cost;

    const bool build_outer =
        (join_type == JoinType::FULL) ||
        (join_type == JoinType::LEFT && left_is_build) ||
        (join_type == JoinType::RIGHT && !left_is_build);
    const double startup_cost =
        build_outer ? total_cost
                    : (build_est.cost + build_cpu +
                       (spilled ? spill_cost : 0.0) + probe_est.startup_cost);

    return EvalResult{
        CostEstimate{clamped_out, total_cost,
                     std::min(startup_cost, total_cost)},
        left_is_build, spilled};
  };

  EvalResult chosen;
  if (forced_left_is_build.has_value()) {
    chosen = eval_orientation(*forced_left_is_build);
  } else {
    const bool is_right_pinned =
        (join_type == JoinType::SEMI || join_type == JoinType::ANTI ||
         join_type == JoinType::MARK || join_type == JoinType::SINGLE);
    if (is_right_pinned) {
      chosen = eval_orientation(/*left_is_build=*/false);
    } else {
      const EvalResult left_build = eval_orientation(/*left_is_build=*/true);
      const EvalResult right_build = eval_orientation(/*left_is_build=*/false);
      // Pick the cheaper orientation; tie-break exact equal costs by
      // `left_est.rows <= right_est.rows` so narrow in-memory plans stay
      // deterministic and bit-identical to baseline row-count selection.
      if (left_build.est.cost < right_build.est.cost) {
        chosen = left_build;
      } else if (right_build.est.cost < left_build.est.cost) {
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
      const double par_cpu =
          base_agg_cpu / AmdahlSpeedup(dop, params) +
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
    const double mem_bytes =
        clamped_out * (std::max(0.0, out_width_bytes) + kHashAggRowOverheadBytes);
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
    const double mem_bytes =
        clamped_out * (std::max(0.0, row_width_bytes) + kDistinctRowOverheadBytes);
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
          (j.join_type == JoinType::RIGHT && !left_is_build);
      if (build_outer || spilled) {
        return false;
      }
      return left_is_build ? right_par : left_par;
    }

    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::INDEX_SCAN:
    case LogicalPlanKind::MULTI_INDEX_SCAN:
    case LogicalPlanKind::VALUES:
    case LogicalPlanKind::TABLE_FUNC:
    case LogicalPlanKind::WORK_TABLE_SCAN:
    case LogicalPlanKind::RECURSIVE_UNION:
    case LogicalPlanKind::WINDOW:
    case LogicalPlanKind::PARTITIONED_TOP_N:
    case LogicalPlanKind::SET_OP:
    case LogicalPlanKind::UNION:
    case LogicalPlanKind::DEPENDENT_JOIN:
    case LogicalPlanKind::INDEX_NESTED_LOOP_JOIN:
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

bool CostModel::PhysicalSubtreeHasParallelSource(const PhysicalPlanNode& node,
                                                 const OptimizerContext* ctx) {
  switch (node.kind) {
    case PhysicalPlanKind::SEQ_SCAN:
      return !static_cast<const PhysicalSeqScanNode&>(node).preserve_order;
    case PhysicalPlanKind::CTE_SCAN:
      return true;

    case PhysicalPlanKind::CTE_ANCHOR: {
      if (node.children.size() < 2 || node.children[1] == nullptr) {
        return false;
      }
      return PhysicalSubtreeHasParallelSource(*node.children[1], ctx);
    }

    case PhysicalPlanKind::FILTER: {
      const auto& f = static_cast<const PhysicalFilterNode&>(node);
      if (HasUnsafeParallelExpr(f.predicate.get()) || f.children.empty() ||
          f.children[0] == nullptr) {
        return false;
      }
      return PhysicalSubtreeHasParallelSource(*f.children[0], ctx);
    }

    case PhysicalPlanKind::PROJECTION: {
      const auto& p = static_cast<const PhysicalProjectionNode&>(node);
      if (p.children.empty() || p.children[0] == nullptr) {
        return false;
      }
      for (const auto& e : p.expressions) {
        if (HasUnsafeParallelExpr(e.get())) {
          return false;
        }
      }
      return PhysicalSubtreeHasParallelSource(*p.children[0], ctx);
    }

    case PhysicalPlanKind::HASH_JOIN: {
      const auto& hj = static_cast<const PhysicalHashJoinNode&>(node);
      if (hj.children.size() < 2 || hj.children[0] == nullptr ||
          hj.children[1] == nullptr) {
        return false;
      }
      const bool build_outer =
          (hj.join_type == JoinType::LEFT || hj.join_type == JoinType::FULL);
      if (build_outer || HasUnsafePhysicalHashJoinExpr(hj)) {
        return false;
      }
      if (ctx != nullptr && ctx->config.work_mem_bytes > 0) {
        constexpr double kHashJoinBuildOverheadBytes = 48.0;
        const double build_w = EstimatePhysicalOutputWidth(*hj.children[0], *ctx);
        const double build_mem = std::max(0.0, hj.children[0]->estimated_rows) *
                                 (build_w + kHashJoinBuildOverheadBytes);
        if (build_mem > static_cast<double>(ctx->config.work_mem_bytes)) {
          return false;
        }
      }
      return PhysicalSubtreeHasParallelSource(*hj.children[1], ctx);
    }

    case PhysicalPlanKind::VIRTUAL_SCAN:
    case PhysicalPlanKind::INDEX_SCAN:
    case PhysicalPlanKind::MULTI_INDEX_SCAN:
    case PhysicalPlanKind::VALUES:
    case PhysicalPlanKind::TABLE_FUNC:
    case PhysicalPlanKind::WORK_TABLE_SCAN:
    case PhysicalPlanKind::RECURSIVE_UNION:
    case PhysicalPlanKind::WINDOW:
    case PhysicalPlanKind::PARTITIONED_TOP_N:
    case PhysicalPlanKind::SET_OP:
    case PhysicalPlanKind::UNION:
    case PhysicalPlanKind::MERGE_JOIN:
    case PhysicalPlanKind::NESTED_LOOP_JOIN:
    case PhysicalPlanKind::DEPENDENT_JOIN:
    case PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN:
    case PhysicalPlanKind::HASH_AGG:
    case PhysicalPlanKind::STREAM_AGG:
    case PhysicalPlanKind::SORT:
    case PhysicalPlanKind::TOP_N:
    case PhysicalPlanKind::LIMIT:
    case PhysicalPlanKind::DISTINCT:
    case PhysicalPlanKind::SORTED_DISTINCT:
    case PhysicalPlanKind::LOCK_ROWS:
    case PhysicalPlanKind::INSERT:
    case PhysicalPlanKind::UPDATE:
    case PhysicalPlanKind::DELETE:
      return false;
  }
  return false;
}

CostEstimate CostModel::EstimateBoundedLimitCost(
    const CostEstimate& child_est, double fetch_rows) noexcept {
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
  const double startup_cost =
      std::max(0.0, left_est.startup_cost) +
      std::max(0.0, right_est.startup_cost);
  return CostEstimate{clamped_out, total_cost,
                      std::min(startup_cost, total_cost)};
}

// -----------------------------------------------------------------------------
// Row-Width & Index-Key-Width Estimation (Phase 4.3b)
// -----------------------------------------------------------------------------

int32_t CostModel::DefaultTypeWidthBytes(const LogicalType& type) noexcept {
  switch (type.id) {
    case TypeId::BOOLEAN:
      return 1;
    case TypeId::INT4:
    case TypeId::DATE:
      return 4;
    case TypeId::INT8:
    case TypeId::FLOAT8:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
      return 8;
    case TypeId::UUID:
    case TypeId::INTERVAL:
    case TypeId::NUMERIC:
      return 16;
    case TypeId::TEXT:
    case TypeId::BYTEA:
    case TypeId::JSONB:
      return 32;
    case TypeId::ARRAY:
    case TypeId::STRUCT:
      return 64;
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return 8;
  }
  return 8;
}

double CostModel::EstimateTableRowWidthBytes(
    const TableCatalogEntry& table,
    const std::optional<TableStats>& tbl_stats) noexcept {
  double width = kTupleHeaderOverheadBytes;
  for (const ColumnDef& col : table.columns) {
    if (table.has_hidden_rowid && col.name == "_rowid") {
      width += 8.0;
      continue;
    }
    double col_w = static_cast<double>(DefaultTypeWidthBytes(col.type));
    double null_frac = 0.0;
    if (tbl_stats.has_value()) {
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

double CostModel::EstimateIndexKeyWidthBytes(
    const TableCatalogEntry& table, const IndexScanSpec& spec,
    const std::optional<TableStats>& tbl_stats) noexcept {
  if (!spec.index.has_value()) {
    return EstimateTableRowWidthBytes(table, tbl_stats);
  }

  // Secondary RocksDB index entries store `(index key columns, distinct PK
  // columns)` without wide non-indexed payload columns.
  std::vector<uint32_t> entry_cols;
  entry_cols.reserve(spec.index->key_columns.size() +
                     table.pk_col_indices.size());
  for (const IndexColumnDef& kc : spec.index->key_columns) {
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

  double width = kTupleHeaderOverheadBytes;
  for (uint32_t col_idx : entry_cols) {
    if (col_idx >= table.columns.size()) {
      width += 8.0;
      continue;
    }
    const ColumnDef& col = table.columns[col_idx];
    double col_w = static_cast<double>(DefaultTypeWidthBytes(col.type));
    double null_frac = 0.0;
    if (tbl_stats.has_value()) {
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

double CostModel::EstimateSchemaRowWidthBytes(
    const std::vector<ColumnSchema>& schema,
    const std::vector<ColumnStatSource>& col_sources) noexcept {
  double width = kTupleHeaderOverheadBytes;
  for (size_t i = 0; i < schema.size(); ++i) {
    double col_w = static_cast<double>(DefaultTypeWidthBytes(schema[i].type));
    double null_frac = 0.0;
    if (i < col_sources.size() && col_sources[i].col_stats.has_value()) {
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
          it != col_sources.end() && it->second.col_stats.has_value()) {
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
