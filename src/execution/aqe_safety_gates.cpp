// =============================================================================
// execution/aqe_safety_gates.cpp — Stage-Boundary AQE Safety & Eligibility Gates
// =============================================================================
//
// Implements the pure/fault-free, MVCC/SSI, parallelism-preservation, and
// adaptive-join eligibility gates used by `PipelineBuilder`.
// =============================================================================

#include "execution/aqe_safety_gates.hpp"

#include <cstddef>
#include <cstdint>

#include "planner/physical_expr_visitor.hpp"
#include "txn/txn.hpp"

namespace rocksql::aqe_detail {

bool PhysicalExprIsPureAndFaultFree(const PhysicalExpr* expr) noexcept {
  if (expr == nullptr) {
    return true;
  }
  return !AnyPhysicalExpr(*expr, [](const PhysicalExpr& node) {
    if (node.kind == PhysicalExprKind::SUBQUERY ||
        node.kind == PhysicalExprKind::CAST ||
        node.kind == PhysicalExprKind::SCALAR_FUNC) {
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
             op == BinaryOp::REGEX_NOT_MATCH ||
             op == BinaryOp::REGEX_IMATCH ||
             op == BinaryOp::REGEX_NOT_IMATCH ||
             op == BinaryOp::JSON_PATH || op == BinaryOp::JSON_PATH_TEXT ||
             op == BinaryOp::JSON_EXISTS_ANY ||
             op == BinaryOp::JSON_EXISTS_ALL ||
             op == BinaryOp::JSON_DELETE_PATH;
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
bool IsMaterializedBreakerChain(const PhysicalPlanNode& node) noexcept {
  const PhysicalPlanNode* cur = &node;
  while (cur != nullptr) {
    switch (cur->kind) {
      case PhysicalPlanKind::HASH_AGG:
      case PhysicalPlanKind::SORT:
      case PhysicalPlanKind::TOP_N:
      case PhysicalPlanKind::PARTITIONED_TOP_N:
      case PhysicalPlanKind::DISTINCT:
      case PhysicalPlanKind::CTE_SCAN:
      case PhysicalPlanKind::UNION:
      case PhysicalPlanKind::SET_OP:
        return true;
      case PhysicalPlanKind::PROJECTION:
        cur = cur->children.empty() ? nullptr : cur->children[0].get();
        break;
      case PhysicalPlanKind::CTE_ANCHOR:
        cur = (cur->children.size() >= 2) ? cur->children[1].get() : nullptr;
        break;
      default:
        return false;
    }
  }
  return false;
}

// Returns true iff `node` contains DML, row-locking, dependent-join, or
// recursive-union operators that must not be deferred or reordered onto the
// hash-build side by `AdaptiveHashJoinSource`.
bool SubtreeHasForbiddenAdaptiveChild(const PhysicalPlanNode& node) noexcept {
  switch (node.kind) {
    case PhysicalPlanKind::INSERT:
    case PhysicalPlanKind::UPDATE:
    case PhysicalPlanKind::DELETE:
    case PhysicalPlanKind::LOCK_ROWS:
    case PhysicalPlanKind::DEPENDENT_JOIN:
    case PhysicalPlanKind::RECURSIVE_UNION:
      return true;
    default:
      break;
  }
  for (const auto& ch : node.children) {
    if (ch != nullptr && SubtreeHasForbiddenAdaptiveChild(*ch)) {
      return true;
    }
  }
  return false;
}

// Returns true iff `node`'s streaming head is a parallelizable source
// (`SEQ_SCAN`/`INDEX_SCAN` without `preserve_order`, `CTE_SCAN`, `UNION`,
// `HASH_AGG`, `DISTINCT`, `SORT`, or partitioned `WINDOW`), matching
// `Pipeline::ExecuteParallel` eligibility.
bool IsParallelSeqScanSubtree(const PhysicalPlanNode& node) noexcept {
  const PhysicalPlanNode* cur = &node;
  while (cur != nullptr) {
    switch (cur->kind) {
      case PhysicalPlanKind::SEQ_SCAN: {
        const auto* scan = static_cast<const PhysicalSeqScanNode*>(cur);
        if (scan->preserve_order) {
          return false;
        }
        if (scan->max_batch_rows > 0 && scan->max_batch_rows <= 16 &&
            scan->rf_probes.empty()) {
          return false;
        }
        return true;
      }
      case PhysicalPlanKind::INDEX_SCAN: {
        const auto* scan = static_cast<const PhysicalIndexScanNode*>(cur);
        return !scan->preserve_order && scan->max_batch_rows == 0 &&
               !(scan->spec.AllPointLookups() &&
                 scan->spec.ranges.size() < kMinParallelIndexPointKeys);
      }
      case PhysicalPlanKind::CTE_SCAN:
      case PhysicalPlanKind::UNION:
      case PhysicalPlanKind::HASH_AGG:
      case PhysicalPlanKind::DISTINCT:
      case PhysicalPlanKind::SORT:
        return true;
      case PhysicalPlanKind::WINDOW: {
        const auto& win = static_cast<const PhysicalWindowNode&>(*cur);
        if (win.partition_by.empty() || win.children.empty() ||
            win.children[0] == nullptr ||
            win.children[0]->kind != PhysicalPlanKind::SORT) {
          return false;
        }
        return true;
      }
      case PhysicalPlanKind::FILTER:
      case PhysicalPlanKind::PROJECTION:
        cur = cur->children.empty() ? nullptr : cur->children[0].get();
        break;
      case PhysicalPlanKind::CTE_ANCHOR:
        cur = (cur->children.size() >= 2) ? cur->children[1].get() : nullptr;
        break;
      case PhysicalPlanKind::HASH_JOIN: {
        // Streaming `HashJoinProbeOp` handles ALL join types (`INNER`, `LEFT`,
        // `RIGHT`, `FULL`, `SEMI`, `ANTI`, `MARK`, `SINGLE`) inside parallel
        // pipelines (with coordinator post-probe `Drain()` for `build_outer`),
        // so walking down the probe child (`children[1]`) preserves parallelism
        // uniformly across chained joins of any type.
        if (cur->children.size() < 2) {
          return false;
        }
        cur = cur->children[1].get();
        break;
      }
      default:
        return false;
    }
  }
  return false;
}

// Parallelism preservation gate (AQE-3): skip `AdaptiveHashJoinSource` when a
// multi-worker query has a large parallelizable probe subtree so the native
// `Pipeline::ExecuteParallel` path is preserved without serializing probes.
bool ShouldPreserveParallelProbe(const PhysicalHashJoinNode& hj,
                                 const ExecContext* exec_ctx) noexcept {
  if (exec_ctx == nullptr || exec_ctx->config.max_parallel_workers <= 1) {
    return false;
  }
  if (hj.children.size() < 2 || hj.children[1] == nullptr) {
    return false;
  }
  return IsParallelSeqScanSubtree(*hj.children[1]) &&
         hj.children[1]->estimated_rows >=
             static_cast<double>(exec_ctx->config.min_parallel_rows);
}

// Returns true iff `inlj` + `inner_scan_node` can safely switch at the stage
// boundary from `IndexNestedLoopProbeOp` to an in-place inner-build HashJoin.
bool IsAdaptiveInljEligible(
    const PhysicalIndexNestedLoopJoinNode& inlj,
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
