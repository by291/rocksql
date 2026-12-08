// =============================================================================
// optimizer/cost_model_physical.cpp — Physical Plan Cost & Stat Resolution
// =============================================================================
//
// Implements bottom-up physical column-statistic resolution
// (`ResolvePhysicalColumnSources`), `CostModel::EstimatePhysicalNode`, and
// `CostModel::PhysicalSubtreeHasParallelSource`.
// =============================================================================

#include "optimizer/cost_model.hpp"
#include "optimizer/cost_model_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "optimizer/optimizer.hpp"
#include "optimizer/selectivity_estimator.hpp"

namespace rocksql {
namespace {

using namespace cost_detail;
using namespace optimizer_detail;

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

// Mirrors `ForEachPhysicalNodeExpr` for `PhysicalRangeJoinNode`.
bool HasUnsafePhysicalRangeJoinExpr(const PhysicalRangeJoinNode& rj) {
  for (const auto& k : rj.build_equi_keys) {
    if (HasUnsafeParallelExpr(k.get())) {
      return true;
    }
  }
  for (const auto& k : rj.probe_equi_keys) {
    if (HasUnsafeParallelExpr(k.get())) {
      return true;
    }
  }
  return HasUnsafeParallelExpr(rj.probe_range_key.get()) ||
         HasUnsafeParallelExpr(rj.build_lo_key.get()) ||
         HasUnsafeParallelExpr(rj.build_hi_key.get()) ||
         HasUnsafeParallelExpr(rj.residual_condition.get());
}

// resolved `child_srcs` (shared between `ResolvePhysicalColumnSourcesImpl` and
// `EstimatePhysicalNode(HASH_AGG)` to eliminate redundant subtree re-walks).
std::vector<ColumnStatSource> ProjectHashAggColumnSources(
    const PhysicalHashAggNode& agg,
    const std::vector<ColumnStatSource>& child_srcs) {
  ankerl::unordered_dense::set<size_t> common_gb_indices;
  if (agg.grouping_sets.empty()) {
    for (size_t i = 0; i < agg.group_by.size(); ++i) {
      common_gb_indices.insert(i);
    }
  } else {
    common_gb_indices.insert(agg.grouping_sets[0].begin(),
                             agg.grouping_sets[0].end());
    for (size_t s = 1; s < agg.grouping_sets.size(); ++s) {
      ankerl::unordered_dense::set<size_t> cur(agg.grouping_sets[s].begin(),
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

std::vector<ColumnStatSource> ResolvePhysicalColumnSourcesImpl(
    const PhysicalPlanNode& node, const CatalogView& catalog,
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
        for (const PhysicalIndexScanSpec& br : scan.branches) {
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
          ankerl::unordered_dense::map<uint64_t, uint64_t> id_remap;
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

    case PhysicalPlanKind::RANGE_JOIN: {
      const auto& rj = static_cast<const PhysicalRangeJoinNode&>(node);
      if (rj.children.size() < 2 || rj.children[0] == nullptr ||
          rj.children[1] == nullptr) {
        return std::vector<ColumnStatSource>(rj.schema.size());
      }
      auto build_srcs = ResolvePhysicalColumnSourcesImpl(
          *rj.children[0], catalog, cte_stats, next_scan_id);
      auto probe_srcs = ResolvePhysicalColumnSourcesImpl(
          *rj.children[1], catalog, cte_stats, next_scan_id);
      if (rj.join_type == JoinType::SEMI || rj.join_type == JoinType::ANTI) {
        return probe_srcs;
      }
      if (rj.join_type == JoinType::LEFT || rj.join_type == JoinType::FULL) {
        ClearPinnedConstantsPhysical(&probe_srcs);
      }
      if (rj.join_type == JoinType::RIGHT || rj.join_type == JoinType::FULL) {
        ClearPinnedConstantsPhysical(&build_srcs);
      }
      std::vector<ColumnStatSource> out;
      out.reserve(build_srcs.size() + probe_srcs.size());
      if (rj.output_build_first) {
        out.insert(out.end(), build_srcs.begin(), build_srcs.end());
        out.insert(out.end(), probe_srcs.begin(), probe_srcs.end());
      } else {
        out.insert(out.end(), probe_srcs.begin(), probe_srcs.end());
        out.insert(out.end(), build_srcs.begin(), build_srcs.end());
      }
      return out;
    }

    case PhysicalPlanKind::ASOF_JOIN: {
      const auto& aj = static_cast<const PhysicalAsOfJoinNode&>(node);
      if (aj.children.size() < 2 || aj.children[0] == nullptr ||
          aj.children[1] == nullptr) {
        return std::vector<ColumnStatSource>(aj.schema.size());
      }
      auto l_srcs = ResolvePhysicalColumnSourcesImpl(*aj.children[0], catalog,
                                                     cte_stats, next_scan_id);
      auto r_srcs = ResolvePhysicalColumnSourcesImpl(*aj.children[1], catalog,
                                                     cte_stats, next_scan_id);
      if (aj.join_type == JoinType::LEFT) {
        ClearPinnedConstantsPhysical(&r_srcs);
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
    const PhysicalPlanNode& node, const CatalogView& catalog,
    const PhysicalCteStatsMap* cte_stats) {
  uint64_t next_scan_id = 0;
  return ResolvePhysicalColumnSourcesImpl(node, catalog, cte_stats,
                                          &next_scan_id);
}

}  // namespace

using namespace cost_detail;
using namespace optimizer_detail;

CostEstimate CostModel::EstimatePhysicalNode(const PhysicalPlanNode& node,
                                             const CatalogView& catalog) {
  OptimizerContext default_ctx;
  default_ctx.catalog = catalog;
  return EstimatePhysicalNode(node, default_ctx);
}

CostEstimate CostModel::EstimatePhysicalNode(const PhysicalPlanNode& node,
                                             const OptimizerContext& ctx) {
  const CatalogView& catalog = ctx.catalog;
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
      const bool is_pk_range =
          !scan.spec.index.has_value() && !is_pk_point_get;
      const bool parallel_eligible =
          !scan.preserve_order &&
          !(scan.spec.AllPointLookups() &&
            scan.spec.ranges.size() < kMinParallelIndexPointKeys);
      const uint32_t par_workers =
          parallel_eligible ? ctx.config.max_parallel_workers : 1u;
      const auto tbl_stats = LookupTableStats(scan.table.get(), catalog);
      const double table_width =
          EstimateTableRowWidthBytes(*scan.table, tbl_stats);
      const double index_width =
          EstimateIndexKeyWidthBytes(*scan.table, scan.spec, tbl_stats);
      const double total_cost = EstimateIndexScanCost(
          est_rows, no_extra, scan.spec.ranges.size(), params, is_pk_point_get,
          table_width, index_width, is_pk_range, par_workers);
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
      for (const PhysicalIndexScanSpec& br : scan.branches) {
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
        std::vector<const PhysicalExpr*> part_exprs;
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

    case PhysicalPlanKind::RANGE_JOIN: {
      const auto& rj = static_cast<const PhysicalRangeJoinNode&>(node);
      if (rj.children.size() < 2 || rj.children[0] == nullptr ||
          rj.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const PhysicalPlanNode& build = *rj.children[0];
      const PhysicalPlanNode& probe = *rj.children[1];
      const CostEstimate b_est{build.estimated_rows, build.estimated_cost,
                               build.estimated_startup_cost};
      const CostEstimate p_est{probe.estimated_rows, probe.estimated_cost,
                               probe.estimated_startup_cost};

      uint64_t next_scan_id = 0;
      auto build_srcs = ResolvePhysicalColumnSourcesImpl(
          build, catalog, ctx.physical_cte_stats, &next_scan_id);
      auto probe_srcs = ResolvePhysicalColumnSourcesImpl(
          probe, catalog, ctx.physical_cte_stats, &next_scan_id);

      // Compute equi-key selectivity (if present) alongside range & residual
      // selectivities to estimate both output rows and per-group binary-search
      // fan-in.
      double equi_sel = 1.0;
      const size_t n_equi =
          std::min(rj.build_equi_keys.size(), rj.probe_equi_keys.size());
      if (n_equi > 0) {
        std::vector<EquiJoinPairSpec> equi_pairs;
        equi_pairs.reserve(n_equi);
        for (size_t i = 0; i < n_equi; ++i) {
          const auto* b_ref = UnwrapCastColumnRef(rj.build_equi_keys[i].get());
          const auto* p_ref = UnwrapCastColumnRef(rj.probe_equi_keys[i].get());
          const ColumnStatSource* b_src =
              (b_ref != nullptr && b_ref->col_idx < build_srcs.size())
                  ? &build_srcs[b_ref->col_idx]
                  : nullptr;
          const ColumnStatSource* p_src =
              (p_ref != nullptr && p_ref->col_idx < probe_srcs.size())
                  ? &probe_srcs[p_ref->col_idx]
                  : nullptr;
          const bool fk_cast_safe =
              (UnwrapLosslessJoinColRef(rj.build_equi_keys[i].get()) !=
                   nullptr &&
               UnwrapLosslessJoinColRef(rj.probe_equi_keys[i].get()) !=
                   nullptr);
          equi_pairs.push_back(
              EquiJoinPairSpec{b_src, p_src, /*null_safe=*/false, fk_cast_safe});
        }
        equi_sel = EstimateEquiJoinPairsSelectivity(
            equi_pairs, b_est.rows, p_est.rows, catalog, ctx.snapshot_read_ts);
      }

      const double range_sel =
          (rj.mode == RangeJoinMode::INTERVAL) ? 0.09 : 0.33;
      double total_sel = equi_sel * range_sel;

      if (rj.residual_condition != nullptr) {
        std::vector<ColumnStatSource> cond_srcs;
        cond_srcs.reserve(build_srcs.size() + probe_srcs.size());
        if (rj.output_build_first) {
          cond_srcs.insert(cond_srcs.end(), build_srcs.begin(),
                           build_srcs.end());
          cond_srcs.insert(cond_srcs.end(), probe_srcs.begin(),
                           probe_srcs.end());
        } else {
          cond_srcs.insert(cond_srcs.end(), probe_srcs.begin(),
                           probe_srcs.end());
          cond_srcs.insert(cond_srcs.end(), build_srcs.begin(),
                           build_srcs.end());
        }
        total_sel *= EstimateSelectivity(rj.residual_condition.get(), cond_srcs,
                                         sel_cfg);
      }

      const double build_rows = std::max(0.0, b_est.rows);
      const double probe_rows = std::max(0.0, p_est.rows);
      const double inner_rows = build_rows * probe_rows * total_sel;
      double out_rows = inner_rows;
      if (rj.join_type == JoinType::LEFT) {
        out_rows = std::max(build_rows, inner_rows);
      } else if (rj.join_type == JoinType::RIGHT) {
        out_rows = std::max(probe_rows, inner_rows);
      } else if (rj.join_type == JoinType::FULL) {
        out_rows = std::max(std::max(build_rows, probe_rows), inner_rows);
      } else if (rj.join_type == JoinType::SEMI) {
        out_rows = std::min(probe_rows, std::max(0.0, inner_rows));
      } else if (rj.join_type == JoinType::ANTI) {
        out_rows = std::max(
            0.0, probe_rows - std::min(probe_rows, std::max(0.0, inner_rows)));
      }

      // Build sort + Max-Hi segment tree cost plus block-spill penalty when
      // the build side exceeds half of `work_mem`.
      const double build_w =
          (build.estimated_row_width_bytes > 0.0)
              ? build.estimated_row_width_bytes
              : EstimateSchemaRowWidthBytes(build.schema, build_srcs);
      const double probe_w =
          (probe.estimated_row_width_bytes > 0.0)
              ? probe.estimated_row_width_bytes
              : EstimateSchemaRowWidthBytes(probe.schema, probe_srcs);
      const double log_m = std::log2(std::max(2.0, build_rows));
      const double group_rows =
          std::max(2.0, build_rows * std::clamp(equi_sel, 0.0, 1.0));
      const double log_group = std::log2(group_rows);

      const double build_index_overhead =
          (rj.mode == RangeJoinMode::INTERVAL) ? 24.0 : 8.0;
      const double build_mem =
          build_rows * (std::max(0.0, build_w) + build_index_overhead);
      const uint64_t wm_bytes = ctx.config.work_mem_bytes;
      const double spill_limit =
          (wm_bytes > 0) ? std::max(1.0, static_cast<double>(wm_bytes) * 0.5)
                         : 0.0;
      const bool spilled = (spill_limit > 0.0 && build_mem > spill_limit);
      const double num_blocks =
          spilled ? std::max(2.0, std::ceil(build_mem / (spill_limit * 0.5)))
                  : 1.0;

      const double build_cpu =
          build_rows * (params.hash_build_row_cost +
                        (log_m + (rj.mode == RangeJoinMode::INTERVAL ? 2.0 : 1.0)) *
                            params.sort_comparison_cost);
      double probe_cpu =
          probe_rows * (params.hash_probe_row_cost +
                        (log_group * num_blocks) * params.sort_comparison_cost) +
          out_rows * params.join_output_row_cost;
      double spill_io = 0.0;
      if (spilled) {
        spill_io = (build_rows * WidthFactor(build_w, params) * 2.0 +
                    probe_rows * WidthFactor(probe_w, params) * num_blocks * 0.1) *
                   params.spill_io_penalty;
      }

      const bool build_outer =
          (rj.join_type == JoinType::LEFT || rj.join_type == JoinType::FULL);
      const bool probe_par =
          !build_outer && !spilled && !HasUnsafePhysicalRangeJoinExpr(rj) &&
          PhysicalSubtreeHasParallelSource(probe, &ctx);
      if (probe_par && ctx.config.max_parallel_workers > 1u) {
        const uint32_t dop = EffectiveParallelDop(
            probe_rows, ctx.config.max_parallel_workers, params);
        if (dop > 1u) {
          const double par_probe =
              probe_cpu / AmdahlSpeedup(dop, params) +
              out_rows * params.parallel_tuple_cost;
          probe_cpu = std::min(probe_cpu, par_probe);
        }
      }

      const double startup_cost =
          b_est.cost + build_cpu + p_est.startup_cost;
      const double total_cost =
          b_est.cost + p_est.cost + build_cpu + probe_cpu + spill_io;
      return CostEstimate{out_rows, total_cost, startup_cost};
    }

    case PhysicalPlanKind::ASOF_JOIN: {
      const auto& aj = static_cast<const PhysicalAsOfJoinNode&>(node);
      if (aj.children.size() < 2 || aj.children[0] == nullptr ||
          aj.children[1] == nullptr) {
        return CostEstimate{0.0, 0.0, 0.0};
      }
      const CostEstimate l_est{aj.children[0]->estimated_rows,
                               aj.children[0]->estimated_cost,
                               aj.children[0]->estimated_startup_cost};
      const CostEstimate r_est{aj.children[1]->estimated_rows,
                               aj.children[1]->estimated_cost,
                               aj.children[1]->estimated_startup_cost};
      // Each left row emits at most 1 output row (`LEFT` emits exactly `l_rows`,
      // `INNER` emits at most `l_rows` when `r_rows > 0`).
      const double out_rows =
          (aj.join_type == JoinType::LEFT)
              ? std::max(0.0, l_est.rows)
              : ((r_est.rows > 0.0) ? std::max(0.0, l_est.rows) : 0.0);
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
        std::vector<const PhysicalExpr*> active_exprs;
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
      std::vector<const PhysicalExpr*> active_exprs;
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

std::vector<ColumnStatSource> CostModel::ResolvePhysicalColumnSources(
    const PhysicalPlanNode& node, const OptimizerContext& ctx) {
  return ResolvePhysicalColumnSourcesRoot(node, ctx.catalog,
                                          ctx.physical_cte_stats);
}

bool CostModel::PhysicalSubtreeHasParallelSource(const PhysicalPlanNode& node,
                                                 const OptimizerContext* ctx) {
  switch (node.kind) {
    case PhysicalPlanKind::SEQ_SCAN: {
      const auto& scan = static_cast<const PhysicalSeqScanNode&>(node);
      if (scan.preserve_order) {
        return false;
      }
      if (scan.max_batch_rows > 0 && scan.max_batch_rows <= 16 &&
          scan.rf_probes.empty()) {
        return false;
      }
      return true;
    }
    case PhysicalPlanKind::INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalIndexScanNode&>(node);
      return !scan.preserve_order && scan.max_batch_rows == 0 &&
             !(scan.spec.AllPointLookups() &&
               scan.spec.ranges.size() < kMinParallelIndexPointKeys);
    }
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

    case PhysicalPlanKind::RANGE_JOIN: {
      const auto& rj = static_cast<const PhysicalRangeJoinNode&>(node);
      if (rj.children.size() < 2 || rj.children[0] == nullptr ||
          rj.children[1] == nullptr) {
        return false;
      }
      const bool build_outer =
          (rj.join_type == JoinType::LEFT || rj.join_type == JoinType::FULL);
      if (build_outer || HasUnsafePhysicalRangeJoinExpr(rj)) {
        return false;
      }
      if (ctx != nullptr && ctx->config.work_mem_bytes > 0) {
        const double overhead =
            (rj.mode == RangeJoinMode::INTERVAL) ? 24.0 : 8.0;
        const double build_w = EstimatePhysicalOutputWidth(*rj.children[0], *ctx);
        const double build_mem = std::max(0.0, rj.children[0]->estimated_rows) *
                                 (build_w + overhead);
        if (build_mem > static_cast<double>(ctx->config.work_mem_bytes) * 0.5) {
          return false;
        }
      }
      return PhysicalSubtreeHasParallelSource(*rj.children[1], ctx);
    }

    case PhysicalPlanKind::VIRTUAL_SCAN:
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
    case PhysicalPlanKind::ASOF_JOIN:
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

}  // namespace rocksql
