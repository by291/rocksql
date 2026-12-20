// =============================================================================
// execution/aqe_safety_gates.cpp — Stage-Boundary AQE Safety & Eligibility Gates
// =============================================================================
//
// Implements the pure/fault-free, MVCC/SSI, and adaptive-join eligibility
// gates used by `PipelineBuilder`.
// =============================================================================

#include "execution/aqe_safety_gates.hpp"

#include <cstddef>
#include <cstdint>

#include "plan/physical_expr_visitor.hpp"
#include "txn/txn.hpp"

namespace rocksql::aqe_detail {

bool PhysicalExprIsPureAndFaultFree(const PhysicalExpr* expr) noexcept {
  if (expr == nullptr) {
    return true;
  }
  return !AnyPhysicalExpr(*expr, [](const PhysicalExpr& node) {
    if (node.kind == PhysicalExprKind::SUBQUERY ||
        node.kind == PhysicalExprKind::CAST ||
        node.kind == PhysicalExprKind::SCALAR_FUNC ||
        node.kind == PhysicalExprKind::JSON_EXPR) {
      return true;
    }
    if (node.kind == PhysicalExprKind::UNARY) {
      return static_cast<const PhysicalUnaryExpr&>(node).op == UnaryOp::MINUS;
    }
    if (node.kind == PhysicalExprKind::BINARY) {
      const BinaryOp op = static_cast<const PhysicalBinaryExpr&>(node).op;
      return op == BinaryOp::ADD || op == BinaryOp::SUB ||
             op == BinaryOp::MUL || op == BinaryOp::DIV ||
             op == BinaryOp::MOD || op == BinaryOp::REGEX_MATCH ||
             op == BinaryOp::REGEX_NOT_MATCH || op == BinaryOp::REGEX_IMATCH ||
             op == BinaryOp::REGEX_NOT_IMATCH || op == BinaryOp::JSON_PATH ||
             op == BinaryOp::JSON_PATH_TEXT ||
             op == BinaryOp::JSON_EXISTS_ANY ||
             op == BinaryOp::JSON_EXISTS_ALL ||
             op == BinaryOp::JSON_DELETE_PATH ||
             op == BinaryOp::JSON_PATH_EXISTS ||
             op == BinaryOp::JSON_PATH_MATCH;
    }
    return false;
  });
}

bool IndexSpecIsSafeForEmptyBuildSkip(const PhysicalIndexScanSpec& spec,
                                      const Transaction* txn) noexcept {
  if (spec.index.has_value() && txn != nullptr &&
      spec.index->created_commit_ts > txn->read_ts()) {
    return false;
  }
  for (const PhysicalIndexScanRange& rng : spec.ranges) {
    for (const auto& eq : rng.eq_prefix_exprs) {
      if (!PhysicalExprIsPureAndFaultFree(eq.get())) {
        return false;
      }
    }
    if (rng.range_low.has_value() &&
        !PhysicalExprIsPureAndFaultFree(rng.range_low->expr.get())) {
      return false;
    }
    if (rng.range_high.has_value() &&
        !PhysicalExprIsPureAndFaultFree(rng.range_high->expr.get())) {
      return false;
    }
  }
  return true;
}

bool IsSubtreeSafeForEmptyBuildSkip(const PhysicalPlanNode& node,
                                    const Transaction* txn) noexcept {
  // Under `SERIALIZABLE` SSI, skipping a probe-side base scan would omit
  // `SIRead` predicate locks required for write-skew detection.
  if (txn != nullptr &&
      txn->isolation_level() == IsolationLevel::SERIALIZABLE) {
    return false;
  }

  switch (node.kind) {
    case PhysicalPlanKind::INSERT:
    case PhysicalPlanKind::UPDATE:
    case PhysicalPlanKind::DELETE:
    case PhysicalPlanKind::LOCK_ROWS:
    case PhysicalPlanKind::TABLE_FUNC:
    case PhysicalPlanKind::JSON_TABLE:
    case PhysicalPlanKind::DEPENDENT_JOIN:
    case PhysicalPlanKind::RECURSIVE_UNION:
      return false;

    case PhysicalPlanKind::SEQ_SCAN: {
      const auto& s = static_cast<const PhysicalSeqScanNode&>(node);
      if (s.table == nullptr) {
        return false;
      }
      if (txn != nullptr && s.table->min_compatible_read_ts > 0 &&
          txn->read_ts() < s.table->min_compatible_read_ts) {
        return false;
      }
      return true;
    }

    case PhysicalPlanKind::INDEX_SCAN: {
      const auto& s = static_cast<const PhysicalIndexScanNode&>(node);
      if (s.table == nullptr) {
        return false;
      }
      if (txn != nullptr && s.table->min_compatible_read_ts > 0 &&
          txn->read_ts() < s.table->min_compatible_read_ts) {
        return false;
      }
      return IndexSpecIsSafeForEmptyBuildSkip(s.spec, txn);
    }

    case PhysicalPlanKind::MULTI_INDEX_SCAN: {
      const auto& s = static_cast<const PhysicalMultiIndexScanNode&>(node);
      if (s.table == nullptr) {
        return false;
      }
      if (txn != nullptr && s.table->min_compatible_read_ts > 0 &&
          txn->read_ts() < s.table->min_compatible_read_ts) {
        return false;
      }
      if (!PhysicalExprIsPureAndFaultFree(s.fallback_predicate.get())) {
        return false;
      }
      for (const PhysicalIndexScanSpec& br : s.branches) {
        if (!IndexSpecIsSafeForEmptyBuildSkip(br, txn)) {
          return false;
        }
      }
      return true;
    }

    case PhysicalPlanKind::VECTOR_INDEX_SCAN: {
      const auto& s = static_cast<const PhysicalVectorIndexScanNode&>(node);
      if (s.table == nullptr) {
        return false;
      }
      if (txn != nullptr && s.table->min_compatible_read_ts > 0 &&
          txn->read_ts() < s.table->min_compatible_read_ts) {
        return false;
      }
      return PhysicalExprIsPureAndFaultFree(s.query_vec_expr.get()) &&
             PhysicalExprIsPureAndFaultFree(s.residual_filter.get());
    }

    case PhysicalPlanKind::BM25_INDEX_SCAN: {
      const auto& s = static_cast<const PhysicalBm25IndexScanNode&>(node);
      if (s.table == nullptr) {
        return false;
      }
      if (txn != nullptr && s.table->min_compatible_read_ts > 0 &&
          txn->read_ts() < s.table->min_compatible_read_ts) {
        return false;
      }
      return PhysicalExprIsPureAndFaultFree(s.query_expr.get()) &&
             PhysicalExprIsPureAndFaultFree(s.residual_filter.get());
    }

    case PhysicalPlanKind::TRIGRAM_INDEX_SCAN: {
      const auto& s = static_cast<const PhysicalTrigramIndexScanNode&>(node);
      if (s.table == nullptr) {
        return false;
      }
      if (txn != nullptr && s.table->min_compatible_read_ts > 0 &&
          txn->read_ts() < s.table->min_compatible_read_ts) {
        return false;
      }
      for (const auto& branch : s.pattern_dnf) {
        for (const TrigramPatternAtom& atom : branch) {
          if (!PhysicalExprIsPureAndFaultFree(atom.pattern_expr.get())) {
            return false;
          }
        }
      }
      return PhysicalExprIsPureAndFaultFree(s.query_expr.get()) &&
             PhysicalExprIsPureAndFaultFree(s.threshold_expr.get()) &&
             PhysicalExprIsPureAndFaultFree(s.residual_filter.get());
    }

    case PhysicalPlanKind::GIN_INDEX_SCAN: {
      const auto& s = static_cast<const PhysicalGinIndexScanNode&>(node);
      if (s.table == nullptr) {
        return false;
      }
      if (txn != nullptr && s.table->min_compatible_read_ts > 0 &&
          txn->read_ts() < s.table->min_compatible_read_ts) {
        return false;
      }
      if (txn != nullptr && s.index.created_commit_ts > txn->read_ts()) {
        return false;
      }
      auto gin_pure = [](auto& self, const GinScanExpr& ge) -> bool {
        if (ge.kind == GinScanExprKind::PREDICATE) {
          return PhysicalExprIsPureAndFaultFree(ge.rhs_expr.get()) &&
                 PhysicalExprIsPureAndFaultFree(ge.vars_expr.get()) &&
                 PhysicalExprIsPureAndFaultFree(ge.silent_expr.get());
        }
        for (const GinScanExpr& child : ge.children) {
          if (!self(self, child)) {
            return false;
          }
        }
        return true;
      };
      return gin_pure(gin_pure, s.gin_expr) &&
             PhysicalExprIsPureAndFaultFree(s.residual_filter.get());
    }

    case PhysicalPlanKind::SPATIAL_INDEX_SCAN: {
      const auto& s = static_cast<const PhysicalSpatialIndexScanNode&>(node);
      if (s.table == nullptr) {
        return false;
      }
      if (txn != nullptr && s.table->min_compatible_read_ts > 0 &&
          txn->read_ts() < s.table->min_compatible_read_ts) {
        return false;
      }
      if (txn != nullptr && s.index.created_commit_ts > txn->read_ts()) {
        return false;
      }
      for (const auto& branch : s.predicate_dnf) {
        for (const SpatialPredicateAtom& atom : branch) {
          if (!PhysicalExprIsPureAndFaultFree(atom.query_geom_expr.get()) ||
              !PhysicalExprIsPureAndFaultFree(atom.radius_expr.get())) {
            return false;
          }
        }
      }
      for (const SpatialPredicateAtom& atom : s.knn_window_atoms) {
        if (!PhysicalExprIsPureAndFaultFree(atom.query_geom_expr.get()) ||
            !PhysicalExprIsPureAndFaultFree(atom.radius_expr.get())) {
          return false;
        }
      }
      return PhysicalExprIsPureAndFaultFree(s.knn_query_expr.get()) &&
             PhysicalExprIsPureAndFaultFree(s.residual_filter.get());
    }

    case PhysicalPlanKind::FILTER: {
      const auto& f = static_cast<const PhysicalFilterNode&>(node);
      if (!PhysicalExprIsPureAndFaultFree(f.predicate.get())) {
        return false;
      }
      break;
    }

    case PhysicalPlanKind::PROJECTION: {
      const auto& p = static_cast<const PhysicalProjectionNode&>(node);
      for (const auto& e : p.expressions) {
        if (!PhysicalExprIsPureAndFaultFree(e.get())) {
          return false;
        }
      }
      break;
    }

    case PhysicalPlanKind::VALUES: {
      const auto& v = static_cast<const PhysicalValuesNode&>(node);
      for (const auto& row : v.rows) {
        for (const auto& e : row) {
          if (!PhysicalExprIsPureAndFaultFree(e.get())) {
            return false;
          }
        }
      }
      break;
    }

    case PhysicalPlanKind::HASH_JOIN: {
      const auto& hj = static_cast<const PhysicalHashJoinNode&>(node);
      for (const auto& e : hj.build_keys) {
        if (!PhysicalExprIsPureAndFaultFree(e.get())) {
          return false;
        }
      }
      for (const auto& e : hj.probe_keys) {
        if (!PhysicalExprIsPureAndFaultFree(e.get())) {
          return false;
        }
      }
      if (!PhysicalExprIsPureAndFaultFree(hj.residual_condition.get()) ||
          !PhysicalExprIsPureAndFaultFree(hj.mark_test_expr.get())) {
        return false;
      }
      break;
    }

    case PhysicalPlanKind::MERGE_JOIN: {
      const auto& mj = static_cast<const PhysicalMergeJoinNode&>(node);
      for (const auto& e : mj.left_keys) {
        if (!PhysicalExprIsPureAndFaultFree(e.get())) {
          return false;
        }
      }
      for (const auto& e : mj.right_keys) {
        if (!PhysicalExprIsPureAndFaultFree(e.get())) {
          return false;
        }
      }
      if (!PhysicalExprIsPureAndFaultFree(mj.residual_condition.get())) {
        return false;
      }
      break;
    }

    case PhysicalPlanKind::RANGE_JOIN: {
      const auto& rj = static_cast<const PhysicalRangeJoinNode&>(node);
      for (const auto& e : rj.build_equi_keys) {
        if (!PhysicalExprIsPureAndFaultFree(e.get())) {
          return false;
        }
      }
      for (const auto& e : rj.probe_equi_keys) {
        if (!PhysicalExprIsPureAndFaultFree(e.get())) {
          return false;
        }
      }
      if (!PhysicalExprIsPureAndFaultFree(rj.probe_range_key.get()) ||
          !PhysicalExprIsPureAndFaultFree(rj.build_lo_key.get()) ||
          !PhysicalExprIsPureAndFaultFree(rj.build_hi_key.get()) ||
          !PhysicalExprIsPureAndFaultFree(rj.residual_condition.get())) {
        return false;
      }
      break;
    }

    case PhysicalPlanKind::SPATIAL_JOIN: {
      const auto& sj = static_cast<const PhysicalSpatialJoinNode&>(node);
      if (!PhysicalExprIsPureAndFaultFree(sj.build_geom_expr.get()) ||
          !PhysicalExprIsPureAndFaultFree(sj.probe_geom_expr.get()) ||
          !PhysicalExprIsPureAndFaultFree(sj.probe_radius_expr.get()) ||
          !PhysicalExprIsPureAndFaultFree(sj.residual_condition.get())) {
        return false;
      }
      break;
    }

    case PhysicalPlanKind::ASOF_JOIN: {
      const auto& aj = static_cast<const PhysicalAsOfJoinNode&>(node);
      for (const auto& e : aj.left_equi_keys) {
        if (!PhysicalExprIsPureAndFaultFree(e.get())) {
          return false;
        }
      }
      for (const auto& e : aj.right_equi_keys) {
        if (!PhysicalExprIsPureAndFaultFree(e.get())) {
          return false;
        }
      }
      if (!PhysicalExprIsPureAndFaultFree(aj.left_asof_key.get()) ||
          !PhysicalExprIsPureAndFaultFree(aj.right_asof_key.get())) {
        return false;
      }
      break;
    }

    case PhysicalPlanKind::NESTED_LOOP_JOIN: {
      const auto& nlj = static_cast<const PhysicalNestedLoopJoinNode&>(node);
      if (!PhysicalExprIsPureAndFaultFree(nlj.condition.get()) ||
          !PhysicalExprIsPureAndFaultFree(nlj.mark_test_expr.get())) {
        return false;
      }
      break;
    }

    case PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
      const auto& inlj =
          static_cast<const PhysicalIndexNestedLoopJoinNode&>(node);
      if (!PhysicalExprIsPureAndFaultFree(inlj.inner_residual_filter.get()) ||
          !PhysicalExprIsPureAndFaultFree(inlj.residual_condition.get())) {
        return false;
      }
      break;
    }

    case PhysicalPlanKind::HASH_AGG: {
      const auto& a = static_cast<const PhysicalHashAggNode&>(node);
      for (const auto& g : a.group_by) {
        if (!PhysicalExprIsPureAndFaultFree(g.get())) {
          return false;
        }
      }
      for (const auto& ag : a.aggregates) {
        if (!PhysicalExprIsPureAndFaultFree(ag.filter_expr.get())) {
          return false;
        }
        for (const auto& arg : ag.args) {
          if (!PhysicalExprIsPureAndFaultFree(arg.get())) {
            return false;
          }
        }
        for (const auto& ob : ag.order_by) {
          if (!PhysicalExprIsPureAndFaultFree(ob.expr.get())) {
            return false;
          }
        }
      }
      break;
    }

    case PhysicalPlanKind::STREAM_AGG: {
      const auto& a = static_cast<const PhysicalStreamAggNode&>(node);
      for (const auto& g : a.group_by) {
        if (!PhysicalExprIsPureAndFaultFree(g.get())) {
          return false;
        }
      }
      for (const auto& ag : a.aggregates) {
        if (!PhysicalExprIsPureAndFaultFree(ag.filter_expr.get())) {
          return false;
        }
        for (const auto& arg : ag.args) {
          if (!PhysicalExprIsPureAndFaultFree(arg.get())) {
            return false;
          }
        }
        for (const auto& ob : ag.order_by) {
          if (!PhysicalExprIsPureAndFaultFree(ob.expr.get())) {
            return false;
          }
        }
      }
      break;
    }

    case PhysicalPlanKind::SORT: {
      const auto& s = static_cast<const PhysicalSortNode&>(node);
      for (const auto& ob : s.order_by) {
        if (!PhysicalExprIsPureAndFaultFree(ob.expr.get())) {
          return false;
        }
      }
      break;
    }

    case PhysicalPlanKind::TOP_N: {
      const auto& t = static_cast<const PhysicalTopNNode&>(node);
      for (const auto& ob : t.order_by) {
        if (!PhysicalExprIsPureAndFaultFree(ob.expr.get())) {
          return false;
        }
      }
      if (!PhysicalExprIsPureAndFaultFree(t.limit.get()) ||
          !PhysicalExprIsPureAndFaultFree(t.offset.get())) {
        return false;
      }
      break;
    }

    case PhysicalPlanKind::LIMIT: {
      const auto& l = static_cast<const PhysicalLimitNode&>(node);
      if (!PhysicalExprIsPureAndFaultFree(l.limit.get()) ||
          !PhysicalExprIsPureAndFaultFree(l.offset.get())) {
        return false;
      }
      break;
    }

    case PhysicalPlanKind::GAPFILL: {
      const auto& gf = static_cast<const PhysicalGapfillNode&>(node);
      if (!PhysicalExprIsPureAndFaultFree(gf.width_expr.get()) ||
          !PhysicalExprIsPureAndFaultFree(gf.start_expr.get()) ||
          !PhysicalExprIsPureAndFaultFree(gf.finish_expr.get()) ||
          !PhysicalExprIsPureAndFaultFree(gf.origin_expr.get()) ||
          !PhysicalExprIsPureAndFaultFree(gf.offset_expr.get()) ||
          !PhysicalExprIsPureAndFaultFree(gf.timezone_expr.get())) {
        return false;
      }
      for (const PhysicalGapfillFillSpec& fs : gf.fill_specs) {
        if (!PhysicalExprIsPureAndFaultFree(fs.input_expr.get())) {
          return false;
        }
      }
      break;
    }

    case PhysicalPlanKind::WINDOW: {
      const auto& w = static_cast<const PhysicalWindowNode&>(node);
      for (const auto& p : w.partition_by) {
        if (!PhysicalExprIsPureAndFaultFree(p.get())) {
          return false;
        }
      }
      for (const auto& ob : w.order_by) {
        if (!PhysicalExprIsPureAndFaultFree(ob.expr.get())) {
          return false;
        }
      }
      for (const auto& wf : w.windows) {
        if (!PhysicalExprIsPureAndFaultFree(wf.filter_expr.get()) ||
            !PhysicalExprIsPureAndFaultFree(wf.frame.start.offset.get()) ||
            !PhysicalExprIsPureAndFaultFree(wf.frame.end.offset.get())) {
          return false;
        }
        for (const auto& arg : wf.args) {
          if (!PhysicalExprIsPureAndFaultFree(arg.get())) {
            return false;
          }
        }
      }
      break;
    }

    case PhysicalPlanKind::PARTITIONED_TOP_N: {
      const auto& p = static_cast<const PhysicalPartitionedTopNNode&>(node);
      for (const auto& pb : p.partition_by) {
        if (!PhysicalExprIsPureAndFaultFree(pb.get())) {
          return false;
        }
      }
      for (const auto& ob : p.order_by) {
        if (!PhysicalExprIsPureAndFaultFree(ob.expr.get())) {
          return false;
        }
      }
      break;
    }

    case PhysicalPlanKind::PARTITION_APPEND: {
      const auto& pa = static_cast<const PhysicalPartitionAppendNode&>(node);
      for (const DynamicPruneClause& clause : pa.dynamic_prune_clauses) {
        for (const auto& rhs : clause.rhs_exprs) {
          if (!PhysicalExprIsPureAndFaultFree(rhs.get())) {
            return false;
          }
        }
      }
      break;
    }

    case PhysicalPlanKind::VIRTUAL_SCAN:
    case PhysicalPlanKind::UNION:
    case PhysicalPlanKind::SET_OP:
    case PhysicalPlanKind::CTE_ANCHOR:
    case PhysicalPlanKind::CTE_SCAN:
    case PhysicalPlanKind::WORK_TABLE_SCAN:
    case PhysicalPlanKind::DISTINCT:
    case PhysicalPlanKind::SORTED_DISTINCT:
      break;
  }

  for (const auto& ch : node.children) {
    if (ch != nullptr && !IsSubtreeSafeForEmptyBuildSkip(*ch, txn)) {
      return false;
    }
  }
  return true;
}

// Returns true iff `node` is a materialized pipeline-breaker chain (optionally
// wrapped by 1:1 row-preserving `PROJECTION` / `CTE_ANCHOR`) whose exact output
// row count is readable via `ActualOutputRows()` once its upstream pipeline
// finishes.
// Returns true iff `inlj` + `inner_scan_node` can safely switch at the stage
// boundary from `IndexNestedLoopProbeOp` to an in-place inner-build HashJoin.
bool IsAdaptiveInljEligible(const PhysicalIndexNestedLoopJoinNode& inlj,
                            const PhysicalIndexScanNode& inner_scan_node,
                            const ExecContext* exec_ctx) noexcept {
  if (exec_ctx != nullptr &&
      (!exec_ctx->config.enable_aqe || !exec_ctx->config.enable_hashjoin ||
       !exec_ctx->config.enable_seqscan)) {
    return false;
  }
  if (inlj.join_type != JoinType::INNER && inlj.join_type != JoinType::LEFT &&
      inlj.join_type != JoinType::SEMI && inlj.join_type != JoinType::ANTI) {
    return false;
  }
  if (inner_scan_node.table == nullptr) {
    return false;
  }
  if (inlj.inner_residual_filter != nullptr &&
      !PhysicalExprIsPureAndFaultFree(inlj.inner_residual_filter.get())) {
    return false;
  }
  if (inner_scan_node.spec.ranges.size() != 1) {
    return false;
  }
  const PhysicalIndexScanRange& rng = inner_scan_node.spec.ranges[0];
  if (rng.eq_prefix_exprs.empty() || rng.range_low.has_value() ||
      rng.range_high.has_value()) {
    return false;
  }
  const size_t num_keys = rng.eq_prefix_exprs.size();
  const auto& table = *inner_scan_node.table;
  if (inner_scan_node.spec.index.has_value()) {
    if (!inner_scan_node.spec.index->IsPlainBtree()) {
      return false;
    }
    const auto& key_cols = inner_scan_node.spec.index->key_columns;
    if (num_keys > key_cols.size()) {
      return false;
    }
    for (size_t i = 0; i < num_keys; ++i) {
      const uint32_t col_idx = key_cols[i].col_idx;
      if (rng.eq_prefix_exprs[i] == nullptr ||
          col_idx >= table.columns.size() ||
          rng.eq_prefix_exprs[i]->return_type != table.columns[col_idx].type) {
        return false;
      }
    }
  } else {
    if (table.has_hidden_rowid || num_keys > table.pk_col_indices.size()) {
      return false;
    }
    for (size_t i = 0; i < num_keys; ++i) {
      const uint32_t col_idx = table.pk_col_indices[i];
      if (rng.eq_prefix_exprs[i] == nullptr ||
          col_idx >= table.columns.size() ||
          rng.eq_prefix_exprs[i]->return_type != table.columns[col_idx].type) {
        return false;
      }
    }
  }
  return true;
}

}  // namespace rocksql::aqe_detail
