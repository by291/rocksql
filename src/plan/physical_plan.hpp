#pragma once

// =============================================================================
// plan/physical_plan.hpp — Physical Execution Plan Tree Umbrella & Visitor
// =============================================================================
//
// Lowered 1:1 from an optimized `LogicalPlanNode` tree by
// `Planner::CreatePhysicalPlan`. Consumed by `PipelineBuilder` / `Session` to
// construct push-based vectorized execution pipelines and by
// `Planner::FormatExplain`.
//
// Acyclic Category Sub-Headers:
//   - `physical_plan_base.hpp`      (base node, kind enum, telemetry, RF specs)
//   - `physical_plan_scans.hpp`     (scans, sources, partition append, filters)
//   - `physical_plan_joins.hpp`     (join nodes; one-way -> scans -> base)
//   - `physical_plan_analytics.hpp` (agg, sort, topn, window, gapfill, CTEs)
//   - `physical_plan_dml.hpp`       (LOCK_ROWS, INSERT, UPDATE, DELETE)
//
// This umbrella re-exports all 5 sub-headers plus the exhaustive
// `ForEachPhysicalNodeExpr` visitor so existing includers remain unchanged.
// =============================================================================

#include <algorithm>

#include "plan/physical_plan_analytics.hpp"
#include "plan/physical_plan_base.hpp"
#include "plan/physical_plan_dml.hpp"
#include "plan/physical_plan_joins.hpp"
#include "plan/physical_plan_scans.hpp"

namespace rocksql {

// Exhaustively visits every top-level `PhysicalExpr` attached to `node` (all 43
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
