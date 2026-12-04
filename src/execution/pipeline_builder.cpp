// =============================================================================
// execution/pipeline_builder.cpp — PhysicalPlan to PipelineExecutor DAG Builder
// =============================================================================
//
// Lowers `PhysicalPlanNode` trees into topologically ordered `Pipeline` /
// `PipelineExecutor` DAGs, including:
//   - `MakeEffectiveExecContext` statement-scoped context propagation
//   - Dynamic `LIMIT`/`OFFSET` startup evaluation (`22003`)
//   - Recursive telemetry pre-registration (`RegisterPlanTelemetry`)
//   - Pipeline-breaker splitting (Sort, TopN, Distinct, HashAgg, HashJoin,
//     NestedLoopJoin, SetOp, CTE Anchor, RecursiveUnion) and streaming operator
//     assembly (SeqScan, IndexScan, Filter, Projection, Limit, Window, INLJ,
//     MergeJoin, DependentJoin, DML with/without `RETURNING`)
// =============================================================================

#include "execution/pipeline.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "execution/expression_executor.hpp"
#include "execution/runtime_filter.hpp"
#include "execution/tuple_utils.hpp"

namespace rocksql {

namespace {

// Materializes a shared effective `ExecContext` carrying `txn`, `catalog`,
// inherited `params` / `outer_rows`, and a statement-scoped `SubqueryExecCache`.
// Reuses the caller's `subquery_cache` when already present so nested
// subqueries share one uncorrelated-result cache.
std::shared_ptr<ExecContext> MakeEffectiveExecContext(
    Transaction* txn, Catalog* catalog, const ExecContext* caller_ctx) {
  auto effective = std::make_shared<ExecContext>();
  if (caller_ctx != nullptr) {
    effective->params = caller_ctx->params;
    effective->outer_rows = caller_ctx->outer_rows;
    effective->subquery_cache = caller_ctx->subquery_cache;
    // Propagate session cancellation, registry, and `lock_timeout` settings
    // into every pipeline stage and operator (preserved across nested
    // subqueries too).
    effective->activity = caller_ctx->activity;
    effective->session_registry = caller_ctx->session_registry;
    effective->lock_timeout_ms = caller_ctx->lock_timeout_ms;
    effective->telemetry = caller_ctx->telemetry;
    effective->seq_state = caller_ctx->seq_state;
    effective->txn_start_pg_usecs = caller_ctx->txn_start_pg_usecs;
    effective->stmt_start_pg_usecs = caller_ctx->stmt_start_pg_usecs;
    effective->memory_manager = caller_ctx->memory_manager;
    effective->work_mem_bytes = caller_ctx->work_mem_bytes;
    effective->spill_dir = caller_ctx->spill_dir;
    effective->cte_registry = caller_ctx->cte_registry;
    effective->work_table_registry = caller_ctx->work_table_registry;
    effective->parallel_executor = caller_ctx->parallel_executor;
    effective->max_parallel_workers = caller_ctx->max_parallel_workers;
    effective->enable_runtime_filter = caller_ctx->enable_runtime_filter;
    effective->enable_aqe = caller_ctx->enable_aqe;
    effective->min_parallel_rows = caller_ctx->min_parallel_rows;
    effective->enable_hashjoin = caller_ctx->enable_hashjoin;
    effective->enable_seqscan = caller_ctx->enable_seqscan;
    // Never inherit `caller_ctx->runtime_filters`: each plan execution gets its
    // own isolated `RuntimeFilterRegistry` so nested
    // `InitPlan`/`SubPlan`/`DependentJoin`/`RecursiveUnion` invocations never
    // collide on `filter_id = 0, 1, ...`.
  }

  effective->txn =
      (txn != nullptr) ? txn : (caller_ctx != nullptr ? caller_ctx->txn : nullptr);
  effective->catalog =
      (catalog != nullptr)
          ? catalog
          : (caller_ctx != nullptr ? caller_ctx->catalog : nullptr);

  if (effective->subquery_cache == nullptr) {
    effective->subquery_cache = std::make_shared<SubqueryExecCache>();
  }
  if (effective->cte_registry == nullptr) {
    effective->cte_registry = std::make_shared<CteExecRegistry>();
  }
  if (effective->work_table_registry == nullptr) {
    effective->work_table_registry = std::make_shared<WorkTableRegistry>();
  }
  // Always allocate a fresh `RuntimeFilterRegistry` per plan execution so
  // nested `InitPlan`/`SubPlan`/`DependentJoin`/`RecursiveUnion` invocations
  // never collide on `filter_id = 0, 1, ...`.
  effective->runtime_filters = std::make_shared<RuntimeFilterRegistry>();
  return effective;
}

// Evaluates an optional `LIMIT` or `OFFSET` expression once against a 1-row,
// 0-column synthetic `DataChunk` before constructing `PhysicalLimit`.
//
// Evaluating at pipeline startup guarantees that dynamic negative values
// (`LIMIT $1` / `OFFSET $1` with `$1 = -1`) always fail with SQLSTATE `22003`
// (`NUMERIC_OUT_OF_RANGE`) even when the input relation is empty and
// `PhysicalLimit::Execute()` would never be reached.
Result<std::optional<int64_t>> EvaluateLimitOrOffsetExpr(
    const BoundExpr* expr, std::string_view clause_name,
    const ExecContext* exec_ctx) {
  if (expr == nullptr) {
    return std::optional<int64_t>{std::nullopt};
  }

  DataChunk single_row;
  single_row.Initialize(std::vector<LogicalType>{}, 1);
  single_row.SetCardinality(1);

  Vector out(expr->return_type, 1);
  if (Status st =
          ExpressionExecutor::Evaluate(*expr, single_row, &out, exec_ctx);
      !st.ok()) {
    return st;
  }

  const Value val = out.GetValue(0);
  if (val.IsNull()) {
    return std::optional<int64_t>{std::nullopt};
  }

  int64_t count = 0;
  if (val.Type().id == TypeId::INT8) {
    count = val.GetInt8();
  } else if (val.Type().id == TypeId::INT4) {
    count = static_cast<int64_t>(val.GetInt4());
  } else {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "argument of " + std::string(clause_name) +
            " must be type bigint, not type " + val.Type().Name());
  }

  if (count < 0) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         std::string(clause_name) + " must not be negative");
  }

  return std::optional<int64_t>{count};
}

std::vector<LogicalType> ExtractSchemaTypes(
    std::span<const ColumnSchema> schema) {
  std::vector<LogicalType> types;
  types.reserve(schema.size());
  for (const ColumnSchema& col : schema) {
    types.push_back(col.type);
  }
  return types;
}

std::vector<std::unique_ptr<BoundExpr>> CloneBoundExprs(
    const std::vector<std::unique_ptr<BoundExpr>>& exprs) {
  std::vector<std::unique_ptr<BoundExpr>> cloned;
  cloned.reserve(exprs.size());
  for (const auto& e : exprs) {
    cloned.push_back(e ? e->Clone() : nullptr);
  }
  return cloned;
}

std::vector<std::vector<std::unique_ptr<BoundExpr>>> CloneBoundRows(
    const std::vector<std::vector<std::unique_ptr<BoundExpr>>>& rows) {
  std::vector<std::vector<std::unique_ptr<BoundExpr>>> cloned;
  cloned.reserve(rows.size());
  for (const auto& row : rows) {
    cloned.push_back(CloneBoundExprs(row));
  }
  return cloned;
}

std::vector<std::unique_ptr<BoundAggExpr>> CloneBoundAggs(
    const std::vector<std::unique_ptr<BoundAggExpr>>& aggs) {
  std::vector<std::unique_ptr<BoundAggExpr>> cloned;
  cloned.reserve(aggs.size());
  for (const auto& a : aggs) {
    cloned.push_back(a ? a->CloneAgg() : nullptr);
  }
  return cloned;
}

std::vector<BoundOrderByItem> CloneOrderBy(
    const std::vector<BoundOrderByItem>& items) {
  std::vector<BoundOrderByItem> cloned;
  cloned.reserve(items.size());
  for (const BoundOrderByItem& ob : items) {
    cloned.push_back(BoundOrderByItem{
        ob.expr ? ob.expr->Clone() : nullptr,
        ob.is_desc,
        ob.nulls_first,
    });
  }
  return cloned;
}

// Pre-registers every node in `plan` (and recursively every precompiled nested
// `InitPlan` / `SubPlan` tree attached to any expression in `plan`) in top-down
// pre-order when telemetry is enabled:
//   - Top-level root plan nodes start with `loops = 1` so zero-row stages
//     (`empty table`, `LIMIT 0`) still report `(actual rows=0 time=0.00ms)`.
//   - Nested subplan nodes start with `loops = 0` and increment by 1 each time
//     `SubqueryExecutor` executes their enclosing subplan, so unexecuted or
//     short-circuited subplans report `(never executed)`.
void RegisterPlanTelemetry(const PhysicalPlanNode& node,
                           detail::PipelineTelemetryTable* telemetry,
                           bool increment_loops) {
  if (telemetry == nullptr) {
    return;
  }

  telemetry->Register(&node);
  if (increment_loops) {
    telemetry->IncrementLoops(&node);
  }

  // Register every precompiled nested subplan reachable from this operator's
  // expressions with `loops = 0` (including hidden EPQ shadow predicates).
  ForEachPhysicalNodeExpr(
      node,
      [telemetry](const BoundExpr& expr) {
        VisitBoundExpr(expr, [telemetry](const BoundExpr& e) {
          if (e.kind == BoundExprKind::SUBQUERY) {
            const auto& sub = static_cast<const BoundSubqueryExpr&>(e);
            if (sub.compiled_plan != nullptr) {
              RegisterPlanTelemetry(*sub.compiled_plan, telemetry,
                                    /*increment_loops=*/false);
            }
          }
        });
      },
      /*include_epq_predicates=*/true);

  for (size_t ci = 0; ci < node.children.size(); ++ci) {
    const auto& child = node.children[ci];
    if (child != nullptr) {
      // For `INDEX_NESTED_LOOP_JOIN`, `children[1]` is the inner probed
      // `IndexScan` executed once per outer row (`loops` starts at 0 and
      // increments per outer row inside `IndexNestedLoopProbeOp`).
      // For `RECURSIVE_UNION`, `children[0]` (anchor) and `children[1]`
      // (recursive term) are invoked dynamically by `RecursiveUnionSource`,
      // which calls `PipelineBuilder::BuildExecutor` per execution so `anchor`
      // gets `loops=1` and `recursive` gets exact `loops=K` (or 0 when
      // anchor yields 0 rows).
      const bool skip_auto_loop =
          (node.kind == PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN && ci == 1) ||
          (node.kind == PhysicalPlanKind::DEPENDENT_JOIN && ci == 1) ||
          (node.kind == PhysicalPlanKind::RECURSIVE_UNION);
      const bool child_inc = increment_loops && !skip_auto_loop;
      RegisterPlanTelemetry(*child, telemetry, child_inc);
    }
  }
}

// Increments `loops` by 1 for every operator in `node`'s direct plan tree
// (stopping before nested subplans, INLJ inner probes, and `RECURSIVE_UNION`
// sub-branches, which increment only when they themselves are invoked).
void IncrementPlanLoops(const PhysicalPlanNode& node,
                        detail::PipelineTelemetryTable* telemetry) {
  if (telemetry == nullptr) {
    return;
  }

  telemetry->IncrementLoops(&node);
  for (size_t ci = 0; ci < node.children.size(); ++ci) {
    const auto& child = node.children[ci];
    const bool skip_auto_loop =
        (node.kind == PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN && ci == 1) ||
        (node.kind == PhysicalPlanKind::DEPENDENT_JOIN && ci == 1) ||
        (node.kind == PhysicalPlanKind::RECURSIVE_UNION);
    if (child != nullptr && !skip_auto_loop) {
      IncrementPlanLoops(*child, telemetry);
    }
  }
}

// =============================================================================
// Stage-Boundary AQE-1 Safety Gate (Pure, Fault-Free, MVCC & SSI Safe)
// =============================================================================

bool PhysicalExprIsPureAndFaultFree(const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return true;
  }
  return !AnyBoundExpr(*expr, [](const BoundExpr& node) {
    if (node.kind == BoundExprKind::SUBQUERY ||
        node.kind == BoundExprKind::CAST ||
        node.kind == BoundExprKind::SCALAR_FUNC) {
      return true;
    }
    if (node.kind == BoundExprKind::UNARY) {
      return static_cast<const BoundUnaryExpr&>(node).op == UnaryOp::MINUS;
    }
    if (node.kind == BoundExprKind::BINARY) {
      const BinaryOp op = static_cast<const BoundBinaryExpr&>(node).op;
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

bool IndexSpecIsSafeForEmptyBuildSkip(const IndexScanSpec& spec,
                                      const Transaction* txn) noexcept {
  if (spec.index.has_value() && txn != nullptr &&
      spec.index->created_commit_ts > txn->read_ts()) {
    return false;
  }
  for (const IndexScanRange& rng : spec.ranges) {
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
      for (const IndexScanSpec& br : s.branches) {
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
        if (ag == nullptr) {
          return false;
        }
        if (!PhysicalExprIsPureAndFaultFree(ag->filter_expr.get())) {
          return false;
        }
        for (const auto& arg : ag->args) {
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
        if (ag == nullptr) {
          return false;
        }
        if (!PhysicalExprIsPureAndFaultFree(ag->filter_expr.get())) {
          return false;
        }
        for (const auto& arg : ag->args) {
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
        if (wf == nullptr) {
          return false;
        }
        if (!PhysicalExprIsPureAndFaultFree(wf->filter_expr.get())) {
          return false;
        }
        for (const auto& arg : wf->args) {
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

// Returns true iff `node`'s streaming head is a parallelizable `SEQ_SCAN` or
// `CTE_SCAN` (matching `Pipeline::ExecuteParallel` eligibility).
bool IsParallelSeqScanSubtree(const PhysicalPlanNode& node) noexcept {
  const PhysicalPlanNode* cur = &node;
  while (cur != nullptr) {
    switch (cur->kind) {
      case PhysicalPlanKind::SEQ_SCAN:
      case PhysicalPlanKind::CTE_SCAN:
        return true;
      case PhysicalPlanKind::FILTER:
      case PhysicalPlanKind::PROJECTION:
        cur = cur->children.empty() ? nullptr : cur->children[0].get();
        break;
      case PhysicalPlanKind::CTE_ANCHOR:
        cur = (cur->children.size() >= 2) ? cur->children[1].get() : nullptr;
        break;
      case PhysicalPlanKind::HASH_JOIN: {
        const auto& child_hj = static_cast<const PhysicalHashJoinNode&>(*cur);
        const bool child_build_outer =
            (child_hj.join_type == JoinType::LEFT ||
             child_hj.join_type == JoinType::FULL);
        if (child_build_outer || cur->children.size() < 2) {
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
  if (exec_ctx == nullptr || exec_ctx->max_parallel_workers <= 1) {
    return false;
  }
  const bool hj_build_outer =
      (hj.join_type == JoinType::LEFT || hj.join_type == JoinType::FULL);
  if (hj_build_outer || hj.children.size() < 2 || hj.children[1] == nullptr) {
    return false;
  }
  return IsParallelSeqScanSubtree(*hj.children[1]) &&
         hj.children[1]->estimated_rows >=
             static_cast<double>(exec_ctx->min_parallel_rows);
}

// Returns true iff `inlj` + `inner_scan_node` can safely switch at the stage
// boundary from `IndexNestedLoopProbeOp` to an in-place inner-build HashJoin.
bool IsAdaptiveInljEligible(
    const PhysicalIndexNestedLoopJoinNode& inlj,
    const PhysicalIndexScanNode& inner_scan_node,
    const ExecContext* exec_ctx) noexcept {
  if (exec_ctx != nullptr &&
      (!exec_ctx->enable_aqe || !exec_ctx->enable_hashjoin ||
       !exec_ctx->enable_seqscan)) {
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
  const IndexScanRange& rng = inner_scan_node.spec.ranges[0];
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

// Unified recursive plan-to-pipeline lowering helper:
//   - When `allow_m3 == false` (single-pipeline `PipelineBuilder::Build`),
//     any multi-pipeline operator returns `FEATURE_NOT_SUPPORTED` (`0A000`).
//   - When `allow_m3 == true` (`PipelineBuilder::BuildExecutor`), pipeline
//     breakers (`HASH_AGG`, `SORT`, `DISTINCT`) build and append their child
//     producer pipeline (ending in `*Sink` tagged with `&node`) into
//     `*pipelines` BEFORE returning the matching `*Source` (also tagged with
//     `&node`) to the downstream consumer pipeline. Post-order emission
//     guarantees topological execution order across arbitrarily nested DAGs.
Status BuildPipelineChain(
    const PhysicalPlanNode& node, Transaction* txn, bool allow_m3,
    const ExecContext* exec_ctx, detail::PipelineTelemetryTable* telemetry,
    std::vector<std::unique_ptr<Pipeline>>* pipelines,
    std::unique_ptr<PhysicalSource>* out_source,
    const PhysicalPlanNode** out_source_plan,
    std::vector<std::unique_ptr<PhysicalOperator>>* out_operators,
    std::vector<const PhysicalPlanNode*>* out_op_plans,
    std::shared_ptr<DmlReturningState>* out_dml_returning_state = nullptr,
    std::vector<Pipeline::EmptyBuildGuard>* out_guards = nullptr,
    MaterializedRowCountFn* out_row_count_fn = nullptr) {
  auto record_source_plan = [&](const PhysicalPlanNode* p) {
    if (out_source_plan != nullptr) {
      *out_source_plan = p;
    }
  };
  auto record_op_plan = [&](const PhysicalPlanNode* p) {
    if (out_op_plans != nullptr) {
      out_op_plans->push_back(p);
    }
  };

  // Helper lowering a single-child pipeline breaker (`HashAgg`, `Sort`,
  // `Distinct`): builds its child pipeline ending in `sink` first, pushes that
  // dependency pipeline onto `*pipelines`, and binds `source` as this
  // downstream pipeline's head.
  auto emit_breaker =
      [&](std::unique_ptr<PhysicalSink> sink,
          std::unique_ptr<PhysicalSource> source,
          std::unique_ptr<PhysicalSource> child_src,
          const PhysicalPlanNode* child_src_plan,
          std::vector<std::unique_ptr<PhysicalOperator>> c_ops,
          std::vector<const PhysicalPlanNode*> c_op_plans,
          std::vector<Pipeline::EmptyBuildGuard> c_guards = {}) {
        auto p = std::make_unique<Pipeline>(
            std::move(child_src), std::move(c_ops), std::move(sink),
            child_src_plan, std::move(c_op_plans), &node, telemetry, exec_ctx);
        for (auto& g : c_guards) {
          p->AddEmptyBuildGuard(std::move(g.state), g.plan_node);
        }
        pipelines->push_back(std::move(p));
        *out_source = std::move(source);
        record_source_plan(&node);
      };

  switch (node.kind) {
    case PhysicalPlanKind::SEQ_SCAN: {
      const auto& scan = static_cast<const PhysicalSeqScanNode&>(node);
      *out_source = std::make_unique<PhysicalSeqScan>(
          scan.table, scan.projected_col_indices, txn, scan.rf_probes, exec_ctx,
          telemetry, &node);
      record_source_plan(&node);
      return Status::Ok();
    }

    case PhysicalPlanKind::VIRTUAL_SCAN: {
      const auto& scan = static_cast<const PhysicalVirtualScanNode&>(node);
      *out_source = std::make_unique<PhysicalVirtualScan>(
          scan.virtual_table, scan.projected_col_indices,
          exec_ctx != nullptr ? exec_ctx->catalog : nullptr);
      record_source_plan(&node);
      return Status::Ok();
    }

    case PhysicalPlanKind::INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalIndexScanNode&>(node);
      *out_source = std::make_unique<PhysicalIndexScan>(
          scan.table, scan.spec.Clone(), scan.projected_col_indices, txn,
          exec_ctx, scan.rf_probes, telemetry, &node, scan.max_batch_rows);
      record_source_plan(&node);
      return Status::Ok();
    }

    case PhysicalPlanKind::MULTI_INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalMultiIndexScanNode&>(node);
      std::vector<IndexScanSpec> cloned_branches;
      cloned_branches.reserve(scan.branches.size());
      for (const IndexScanSpec& br : scan.branches) {
        cloned_branches.push_back(br.Clone());
      }
      *out_source = std::make_unique<PhysicalMultiIndexScan>(
          scan.table, scan.combine_op, std::move(cloned_branches),
          scan.projected_col_indices,
          scan.fallback_predicate ? scan.fallback_predicate->Clone() : nullptr,
          txn, exec_ctx, scan.rf_probes, telemetry, &node);
      record_source_plan(&node);
      return Status::Ok();
    }

    case PhysicalPlanKind::VALUES: {
      const auto& vals = static_cast<const PhysicalValuesNode&>(node);
      *out_source = std::make_unique<PhysicalValues>(
          ExtractSchemaTypes(vals.schema), CloneBoundRows(vals.rows), exec_ctx);
      record_source_plan(&node);
      return Status::Ok();
    }

    case PhysicalPlanKind::TABLE_FUNC: {
      const auto& tf = static_cast<const PhysicalTableFuncNode&>(node);
      *out_source = std::make_unique<PhysicalTableFuncSource>(
          tf.func, CloneBoundExprs(tf.args), tf.bind_data,
          ExtractSchemaTypes(tf.schema), exec_ctx);
      record_source_plan(&node);
      return Status::Ok();
    }

    case PhysicalPlanKind::UNION: {
      if (!allow_m3) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "feature not supported: UNION execution requires multi-pipeline "
            "executor");
      }
      if (node.children.size() != 2 || node.children[0] == nullptr ||
          node.children[1] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalUnionNode expected 2 children");
      }

      std::vector<LogicalType> out_types = ExtractSchemaTypes(node.schema);
      auto state = std::make_shared<UnionState>();
      state->output_types = out_types;

      // Materialize left then right child into shared `UnionState` pipelines
      // so `UnionSource` streams all combined rows once the second branch ends.
      for (size_t branch = 0; branch < 2; ++branch) {
        std::unique_ptr<PhysicalSource> c_src;
        const PhysicalPlanNode* c_src_plan = nullptr;
        std::vector<std::unique_ptr<PhysicalOperator>> c_ops;
        std::vector<const PhysicalPlanNode*> c_op_plans;
        if (Status st = BuildPipelineChain(
                *node.children[branch], txn, allow_m3, exec_ctx, telemetry,
                pipelines, &c_src, &c_src_plan, &c_ops, &c_op_plans);
            !st.ok()) {
          return st;
        }
        pipelines->push_back(std::make_unique<Pipeline>(
            std::move(c_src), std::move(c_ops),
            std::make_unique<UnionSink>(state, /*mark_finalized=*/branch == 1),
            c_src_plan, std::move(c_op_plans), &node, telemetry, exec_ctx));
      }

      if (out_row_count_fn != nullptr) {
        *out_row_count_fn = [s = state]() { return s->ActualOutputRows(); };
      }
      *out_source =
          std::make_unique<UnionSource>(std::move(state), std::move(out_types));
      record_source_plan(&node);
      return Status::Ok();
    }

    case PhysicalPlanKind::SET_OP: {
      if (!allow_m3) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "feature not supported: INTERSECT/EXCEPT execution requires "
            "multi-pipeline executor");
      }
      if (node.children.size() != 2 || node.children[0] == nullptr ||
          node.children[1] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalSetOpNode expected 2 children");
      }

      const auto& set_op = static_cast<const PhysicalSetOpNode&>(node);
      std::vector<LogicalType> out_types = ExtractSchemaTypes(node.schema);
      auto state = std::make_shared<SetOpState>(set_op.op, out_types, exec_ctx,
                                                telemetry, &node);

      // Materialize left (`is_right = false`) then probe/partition right
      // (`is_right = true`) into shared `SetOpState` before streaming matches.
      for (size_t branch = 0; branch < 2; ++branch) {
        std::unique_ptr<PhysicalSource> c_src;
        const PhysicalPlanNode* c_src_plan = nullptr;
        std::vector<std::unique_ptr<PhysicalOperator>> c_ops;
        std::vector<const PhysicalPlanNode*> c_op_plans;
        if (Status st = BuildPipelineChain(
                *node.children[branch], txn, allow_m3, exec_ctx, telemetry,
                pipelines, &c_src, &c_src_plan, &c_ops, &c_op_plans);
            !st.ok()) {
          return st;
        }
        pipelines->push_back(std::make_unique<Pipeline>(
            std::move(c_src), std::move(c_ops),
            std::make_unique<SetOpSink>(state, /*is_right=*/branch == 1,
                                        exec_ctx),
            c_src_plan, std::move(c_op_plans), &node, telemetry, exec_ctx));
      }

      if (out_row_count_fn != nullptr) {
        *out_row_count_fn = [s = state]() { return s->ActualOutputRows(); };
      }
      *out_source =
          std::make_unique<SetOpSource>(std::move(state), std::move(out_types));
      record_source_plan(&node);
      return Status::Ok();
    }

    case PhysicalPlanKind::CTE_ANCHOR: {
      if (!allow_m3) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "feature not supported: materialized CTE requires multi-pipeline "
            "executor");
      }
      if (node.children.size() != 2 || node.children[0] == nullptr ||
          node.children[1] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalCteAnchorNode expected 2 children");
      }
      if (exec_ctx == nullptr || exec_ctx->cte_registry == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: CTE_ANCHOR missing ExecContext cte_registry");
      }

      const auto& anc = static_cast<const PhysicalCteAnchorNode&>(node);
      std::vector<LogicalType> prod_types =
          ExtractSchemaTypes(anc.children[0]->schema);
      auto state = std::make_shared<CteMaterializeState>(
          std::move(prod_types), exec_ctx, telemetry, &node);

      std::unique_ptr<PhysicalSource> p_src;
      const PhysicalPlanNode* p_src_plan = nullptr;
      std::vector<std::unique_ptr<PhysicalOperator>> p_ops;
      std::vector<const PhysicalPlanNode*> p_op_plans;
      if (Status st = BuildPipelineChain(
              *anc.children[0], txn, allow_m3, exec_ctx, telemetry, pipelines,
              &p_src, &p_src_plan, &p_ops, &p_op_plans);
          !st.ok()) {
        return st;
      }
      pipelines->push_back(std::make_unique<Pipeline>(
          std::move(p_src), std::move(p_ops),
          std::make_unique<CteMaterializeSink>(state, exec_ctx), p_src_plan,
          std::move(p_op_plans), &node, telemetry, exec_ctx));

      // Always overwrite (never `try_emplace`) so repeated executions inside
      // correlated subqueries or recursive terms never observe stale buffers.
      (*exec_ctx->cte_registry)[anc.cte_id] = std::move(state);

      return BuildPipelineChain(*anc.children[1], txn, allow_m3, exec_ctx,
                                telemetry, pipelines, out_source,
                                out_source_plan, out_operators, out_op_plans,
                                out_dml_returning_state, out_guards,
                                out_row_count_fn);
    }

    case PhysicalPlanKind::CTE_SCAN: {
      const auto& cs = static_cast<const PhysicalCteScanNode&>(node);
      if (out_row_count_fn != nullptr && exec_ctx != nullptr &&
          exec_ctx->cte_registry != nullptr) {
        auto it = exec_ctx->cte_registry->find(cs.cte_id);
        if (it != exec_ctx->cte_registry->end() && it->second != nullptr) {
          std::shared_ptr<CteMaterializeState> cte_state = it->second;
          *out_row_count_fn = [s = std::move(cte_state)]() {
            return s->ActualOutputRows();
          };
        }
      }
      *out_source = std::make_unique<CteScanSource>(
          cs.cte_id, ExtractSchemaTypes(cs.schema), exec_ctx);
      record_source_plan(&node);
      return Status::Ok();
    }

    case PhysicalPlanKind::RECURSIVE_UNION: {
      if (!allow_m3) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "feature not supported: WITH RECURSIVE requires multi-pipeline "
            "executor");
      }
      if (node.children.size() != 2 || node.children[0] == nullptr ||
          node.children[1] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalRecursiveUnionNode expected 2 children");
      }

      const auto& ru = static_cast<const PhysicalRecursiveUnionNode&>(node);
      Catalog* cat = (exec_ctx != nullptr) ? exec_ctx->catalog : nullptr;
      *out_source = std::make_unique<RecursiveUnionSource>(
          ru.cte_id, ru.union_all, ExtractSchemaTypes(ru.schema),
          ru.children[0].get(), ru.children[1].get(), &node, txn, cat,
          telemetry, exec_ctx);
      record_source_plan(&node);
      return Status::Ok();
    }

    case PhysicalPlanKind::WORK_TABLE_SCAN: {
      const auto& wt = static_cast<const PhysicalWorkTableScanNode&>(node);
      *out_source = std::make_unique<WorkTableScanSource>(
          wt.cte_id, ExtractSchemaTypes(wt.schema), exec_ctx);
      record_source_plan(&node);
      return Status::Ok();
    }

    case PhysicalPlanKind::FILTER: {
      const auto& filter = static_cast<const PhysicalFilterNode&>(node);
      if (filter.children.size() != 1 || filter.children[0] == nullptr ||
          filter.predicate == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalFilterNode missing child or predicate");
      }
      if (Status st = BuildPipelineChain(
              *filter.children[0], txn, allow_m3, exec_ctx, telemetry,
              pipelines, out_source, out_source_plan, out_operators,
              out_op_plans, nullptr, out_guards);
          !st.ok()) {
        return st;
      }
      out_operators->push_back(std::make_unique<PhysicalFilter>(
          filter.predicate->Clone(), ExtractSchemaTypes(filter.schema),
          exec_ctx));
      record_op_plan(&node);
      return Status::Ok();
    }

    case PhysicalPlanKind::PROJECTION: {
      const auto& proj = static_cast<const PhysicalProjectionNode&>(node);
      if (proj.children.size() != 1 || proj.children[0] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalProjectionNode expected 1 child");
      }
      if (Status st = BuildPipelineChain(
              *proj.children[0], txn, allow_m3, exec_ctx, telemetry, pipelines,
              out_source, out_source_plan, out_operators, out_op_plans,
              out_dml_returning_state, out_guards, out_row_count_fn);
          !st.ok()) {
        return st;
      }
      out_operators->push_back(std::make_unique<PhysicalProjection>(
          CloneBoundExprs(proj.expressions), ExtractSchemaTypes(proj.schema),
          exec_ctx));
      record_op_plan(&node);
      return Status::Ok();
    }

    case PhysicalPlanKind::WINDOW: {
      if (!allow_m3) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "feature not supported: multi-pipeline physical operator requires "
            "PipelineBuilder::BuildExecutor");
      }
      const auto& win = static_cast<const PhysicalWindowNode&>(node);
      if (win.children.size() != 1 || win.children[0] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalWindowNode expected 1 child");
      }
      if (Status st = BuildPipelineChain(
              *win.children[0], txn, allow_m3, exec_ctx, telemetry, pipelines,
              out_source, out_source_plan, out_operators, out_op_plans,
              nullptr, out_guards);
          !st.ok()) {
        return st;
      }

      std::vector<std::unique_ptr<BoundWindowExpr>> cloned_wins;
      cloned_wins.reserve(win.windows.size());
      for (const auto& w : win.windows) {
        cloned_wins.push_back(w->CloneWindow());
      }

      out_operators->push_back(std::make_unique<PhysicalWindowOperator>(
          CloneBoundExprs(win.partition_by), CloneOrderBy(win.order_by),
          std::move(cloned_wins), ExtractSchemaTypes(win.children[0]->schema),
          ExtractSchemaTypes(win.schema), exec_ctx, telemetry, &node));
      record_op_plan(&node);
      return Status::Ok();
    }

    case PhysicalPlanKind::STREAM_AGG: {
      if (!allow_m3) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "feature not supported: multi-pipeline physical operator requires "
            "PipelineBuilder::BuildExecutor");
      }
      const auto& agg = static_cast<const PhysicalStreamAggNode&>(node);
      if (agg.children.size() != 1 || agg.children[0] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalStreamAggNode expected 1 child");
      }
      if (Status st = BuildPipelineChain(
              *agg.children[0], txn, allow_m3, exec_ctx, telemetry, pipelines,
              out_source, out_source_plan, out_operators, out_op_plans,
              nullptr, out_guards);
          !st.ok()) {
        return st;
      }

      // `PhysicalStreamAgg` is a zero-breaker streaming operator: append it
      // directly onto the current pipeline rather than materializing a sink.
      out_operators->push_back(std::make_unique<PhysicalStreamAgg>(
          CloneBoundExprs(agg.group_by), CloneBoundAggs(agg.aggregates),
          ExtractSchemaTypes(agg.schema), exec_ctx, telemetry, &node));
      record_op_plan(&node);
      return Status::Ok();
    }

    case PhysicalPlanKind::SORTED_DISTINCT: {
      if (!allow_m3) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "feature not supported: multi-pipeline physical operator requires "
            "PipelineBuilder::BuildExecutor");
      }
      const auto& sd = static_cast<const PhysicalSortedDistinctNode&>(node);
      if (sd.children.size() != 1 || sd.children[0] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalSortedDistinctNode expected 1 child");
      }
      if (Status st = BuildPipelineChain(
              *sd.children[0], txn, allow_m3, exec_ctx, telemetry, pipelines,
              out_source, out_source_plan, out_operators, out_op_plans,
              nullptr, out_guards);
          !st.ok()) {
        return st;
      }

      // `PhysicalSortedDistinct` is a zero-breaker streaming operator that
      // slices unique rows in place without a blocking sink.
      out_operators->push_back(std::make_unique<PhysicalSortedDistinct>(
          ExtractSchemaTypes(sd.schema), exec_ctx));
      record_op_plan(&node);
      return Status::Ok();
    }

    case PhysicalPlanKind::LIMIT: {
      if (!allow_m3) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "feature not supported: multi-pipeline physical operator requires "
            "PipelineBuilder::BuildExecutor");
      }
      const auto& lim = static_cast<const PhysicalLimitNode&>(node);
      if (lim.children.size() != 1 || lim.children[0] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalLimitNode expected 1 child");
      }

      // Resolve dynamic `LIMIT` / `OFFSET` expressions once at startup so
      // negative bounds fail immediately even on empty input tables.
      auto limit_val =
          EvaluateLimitOrOffsetExpr(lim.limit.get(), "LIMIT", exec_ctx);
      if (!limit_val.ok()) {
        return limit_val.status();
      }
      auto offset_val =
          EvaluateLimitOrOffsetExpr(lim.offset.get(), "OFFSET", exec_ctx);
      if (!offset_val.ok()) {
        return offset_val.status();
      }

      if (Status st = BuildPipelineChain(
              *lim.children[0], txn, allow_m3, exec_ctx, telemetry, pipelines,
              out_source, out_source_plan, out_operators, out_op_plans,
              nullptr, out_guards);
          !st.ok()) {
        return st;
      }

      out_operators->push_back(std::make_unique<PhysicalLimit>(
          limit_val.value(), offset_val.value(),
          ExtractSchemaTypes(lim.schema)));
      record_op_plan(&node);
      return Status::Ok();
    }

    case PhysicalPlanKind::HASH_AGG:
    case PhysicalPlanKind::SORT:
    case PhysicalPlanKind::TOP_N:
    case PhysicalPlanKind::PARTITIONED_TOP_N:
    case PhysicalPlanKind::DISTINCT: {
      if (!allow_m3) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "feature not supported: multi-pipeline physical operator requires "
            "PipelineBuilder::BuildExecutor");
      }
      if (node.children.size() != 1 || node.children[0] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: breaker node expected 1 child");
      }

      // For `TOP_N`, evaluate dynamic `LIMIT` / `OFFSET` expressions upfront
      // before running the child pipeline so negative bounds fail fast with
      // SQLSTATE `22003` (`NUMERIC_OUT_OF_RANGE`) even on empty inputs.
      std::optional<int64_t> topn_limit_val;
      std::optional<int64_t> topn_offset_val;
      if (node.kind == PhysicalPlanKind::TOP_N) {
        const auto& topn = static_cast<const PhysicalTopNNode&>(node);
        auto lim_res =
            EvaluateLimitOrOffsetExpr(topn.limit.get(), "LIMIT", exec_ctx);
        if (!lim_res.ok()) {
          return lim_res.status();
        }
        auto off_res =
            EvaluateLimitOrOffsetExpr(topn.offset.get(), "OFFSET", exec_ctx);
        if (!off_res.ok()) {
          return off_res.status();
        }
        topn_limit_val = lim_res.value();
        topn_offset_val = off_res.value();
      }

      std::unique_ptr<PhysicalSource> child_src;
      const PhysicalPlanNode* child_src_plan = nullptr;
      std::vector<std::unique_ptr<PhysicalOperator>> child_ops;
      std::vector<const PhysicalPlanNode*> child_op_plans;
      std::vector<Pipeline::EmptyBuildGuard> child_guards;
      if (Status st = BuildPipelineChain(
              *node.children[0], txn, allow_m3, exec_ctx, telemetry, pipelines,
              &child_src, &child_src_plan, &child_ops, &child_op_plans,
              nullptr, &child_guards);
          !st.ok()) {
        return st;
      }

      std::vector<LogicalType> out_types = ExtractSchemaTypes(node.schema);
      if (node.kind == PhysicalPlanKind::HASH_AGG) {
        const auto& agg = static_cast<const PhysicalHashAggNode&>(node);
        auto state = std::make_shared<HashAggState>(exec_ctx, telemetry, &node);
        state->output_types = out_types;
        if (out_row_count_fn != nullptr) {
          *out_row_count_fn = [s = state]() { return s->ActualOutputRows(); };
        }
        emit_breaker(
            std::make_unique<HashAggSink>(
                state, CloneBoundExprs(agg.group_by),
                CloneBoundAggs(agg.aggregates), exec_ctx, agg.grouping_sets,
                agg.grouping_func_args),
            std::make_unique<HashAggSource>(std::move(state),
                                            std::move(out_types)),
            std::move(child_src), child_src_plan, std::move(child_ops),
            std::move(child_op_plans), std::move(child_guards));
      } else if (node.kind == PhysicalPlanKind::SORT) {
        const auto& sort = static_cast<const PhysicalSortNode&>(node);
        auto state = std::make_shared<SortState>(exec_ctx, telemetry, &node);
        if (out_row_count_fn != nullptr) {
          *out_row_count_fn = [s = state]() { return s->ActualOutputRows(); };
        }
        emit_breaker(
            std::make_unique<SortSink>(state, CloneOrderBy(sort.order_by),
                                       out_types, exec_ctx),
            std::make_unique<SortSource>(std::move(state),
                                         std::move(out_types)),
            std::move(child_src), child_src_plan, std::move(child_ops),
            std::move(child_op_plans), std::move(child_guards));
      } else if (node.kind == PhysicalPlanKind::TOP_N) {
        const auto& topn = static_cast<const PhysicalTopNNode&>(node);
        auto state = std::make_shared<TopNState>(
            topn_limit_val, topn_offset_val, exec_ctx, telemetry, &node);
        if (out_row_count_fn != nullptr) {
          *out_row_count_fn = [s = state]() { return s->ActualOutputRows(); };
        }
        emit_breaker(
            std::make_unique<TopNSink>(state, CloneOrderBy(topn.order_by),
                                       out_types, exec_ctx),
            std::make_unique<TopNSource>(std::move(state),
                                         std::move(out_types)),
            std::move(child_src), child_src_plan, std::move(child_ops),
            std::move(child_op_plans), std::move(child_guards));
      } else if (node.kind == PhysicalPlanKind::PARTITIONED_TOP_N) {
        const auto& ptn =
            static_cast<const PhysicalPartitionedTopNNode&>(node);
        auto state = std::make_shared<PartitionedTopNState>(
            ptn.func_kind, ptn.limit_k, exec_ctx, telemetry, &node);
        if (out_row_count_fn != nullptr) {
          *out_row_count_fn = [s = state]() { return s->ActualOutputRows(); };
        }
        std::vector<LogicalType> child_types =
            ExtractSchemaTypes(ptn.children[0]->schema);
        emit_breaker(
            std::make_unique<PartitionedTopNSink>(
                state, CloneBoundExprs(ptn.partition_by),
                CloneOrderBy(ptn.order_by), std::move(child_types), exec_ctx),
            std::make_unique<PartitionedTopNSource>(std::move(state),
                                                    std::move(out_types)),
            std::move(child_src), child_src_plan, std::move(child_ops),
            std::move(child_op_plans), std::move(child_guards));
      } else {
        auto state =
            std::make_shared<DistinctState>(exec_ctx, telemetry, &node);
        if (out_row_count_fn != nullptr) {
          *out_row_count_fn = [s = state]() { return s->ActualOutputRows(); };
        }
        emit_breaker(
            std::make_unique<DistinctSink>(state, out_types, exec_ctx),
            std::make_unique<DistinctSource>(std::move(state),
                                             std::move(out_types)),
            std::move(child_src), child_src_plan, std::move(child_ops),
            std::move(child_op_plans), std::move(child_guards));
      }
      return Status::Ok();
    }

    case PhysicalPlanKind::HASH_JOIN: {
      if (!allow_m3) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "feature not supported: multi-pipeline physical operator requires "
            "PipelineBuilder::BuildExecutor");
      }
      const auto& hj = static_cast<const PhysicalHashJoinNode&>(node);
      if (hj.children.size() != 2 || hj.children[0] == nullptr ||
          hj.children[1] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalHashJoinNode expected 2 children");
      }
      if (hj.build_keys.empty() ||
          hj.build_keys.size() != hj.probe_keys.size()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalHashJoinNode requires non-empty matching "
            "build/probe keys");
      }
      for (size_t i = 0; i < hj.build_keys.size(); ++i) {
        if (hj.build_keys[i] == nullptr || hj.probe_keys[i] == nullptr ||
            hj.build_keys[i]->return_type != hj.probe_keys[i]->return_type) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "PipelineBuilder: PhysicalHashJoinNode key type mismatch");
        }
      }

      // Stage-boundary AQE-3 eligibility: when the planned Build side
      // (`children[0]`) is already materialized by an upstream breaker stage,
      // wrap the HashJoin in `AdaptiveHashJoinSource` so Build/Probe
      // orientation can flip before hashing if actual build rows exploded
      // relative to probe rows. Preserve native multi-worker probe parallelism
      // on large parallel scans (`ShouldPreserveParallelProbe`).
      const bool aqe3_join_kind_ok =
          (hj.join_type == JoinType::INNER || hj.join_type == JoinType::LEFT ||
           hj.join_type == JoinType::RIGHT || hj.join_type == JoinType::FULL);
      const bool aqe3_eligible =
          allow_m3 && (exec_ctx == nullptr || exec_ctx->enable_aqe) &&
          aqe3_join_kind_ok && IsMaterializedBreakerChain(*hj.children[0]) &&
          !SubtreeHasForbiddenAdaptiveChild(*hj.children[1]) &&
          !ShouldPreserveParallelProbe(hj, exec_ctx);

      if (aqe3_eligible) {
        AdaptiveHashJoinSource::PreLoweredSide left_side;
        std::vector<Pipeline::EmptyBuildGuard> left_guards;
        if (Status st = BuildPipelineChain(
                *hj.children[0], txn, allow_m3, exec_ctx, telemetry, pipelines,
                &left_side.source, &left_side.source_plan, &left_side.ops,
                &left_side.op_plans, nullptr, &left_guards,
                &left_side.row_count_fn);
            !st.ok()) {
          return st;
        }
        if (left_side.row_count_fn && left_guards.empty()) {
          std::optional<AdaptiveHashJoinSource::PreLoweredSide> right_side;
          if (IsMaterializedBreakerChain(*hj.children[1]) &&
              hj.rf_builds.empty()) {
            AdaptiveHashJoinSource::PreLoweredSide rs;
            std::vector<Pipeline::EmptyBuildGuard> right_guards;
            if (Status st = BuildPipelineChain(
                    *hj.children[1], txn, allow_m3, exec_ctx, telemetry,
                    pipelines, &rs.source, &rs.source_plan, &rs.ops,
                    &rs.op_plans, nullptr, &right_guards, &rs.row_count_fn);
                !st.ok()) {
              return st;
            }
            if (right_guards.empty()) {
              right_side = std::move(rs);
            } else {
              // Fall back to lazy lowering inside `AdaptiveHashJoinSource`
              // when `right_guards` is non-empty (should not occur for
              // breaker chains, whose guards attach to their producer stage).
              if (rs.source != nullptr) {
                rs.source->Close();
              }
            }
          }
          const bool empty_build_skip_safe =
              (hj.join_type == JoinType::INNER) &&
              IsSubtreeSafeForEmptyBuildSkip(*hj.children[1], txn);
          *out_source = std::make_unique<AdaptiveHashJoinSource>(
              &hj, std::move(left_side), std::move(right_side),
              empty_build_skip_safe, txn, exec_ctx, telemetry);
          record_source_plan(&node);
          return Status::Ok();
        }
        // Fallback: if `left_side.row_count_fn` was empty (e.g. unbound CTE
        // scan), finish lowering via the standard HashJoin path using the
        // already-lowered `left_side`.
        auto state =
            std::make_shared<HashJoinState>(exec_ctx, telemetry, &node);
        state->join_type = hj.join_type;
        state->build_outer =
            (hj.join_type == JoinType::LEFT || hj.join_type == JoinType::FULL);
        state->probe_outer =
            (hj.join_type == JoinType::RIGHT || hj.join_type == JoinType::FULL);
        state->output_build_first = hj.output_build_first;
        state->null_safe_keys = hj.null_safe_keys;
        state->mark_test_expr =
            hj.mark_test_expr ? hj.mark_test_expr->Clone() : nullptr;
        state->mark_null_aware = hj.mark_null_aware;
        state->mark_uncorrelated_equi = hj.mark_uncorrelated_equi;
        state->build_types = ExtractSchemaTypes(hj.children[0]->schema);
        state->probe_types = ExtractSchemaTypes(hj.children[1]->schema);
        state->output_types = ExtractSchemaTypes(hj.schema);
        state->rf_builds = hj.rf_builds;

        {
          auto build_pipe = std::make_unique<Pipeline>(
              std::move(left_side.source), std::move(left_side.ops),
              std::make_unique<HashJoinBuildSink>(
                  state, CloneBoundExprs(hj.build_keys), exec_ctx),
              left_side.source_plan, std::move(left_side.op_plans), &node,
              telemetry, exec_ctx);
          for (auto& g : left_guards) {
            build_pipe->AddEmptyBuildGuard(std::move(g.state), g.plan_node);
          }
          pipelines->push_back(std::move(build_pipe));
        }

        std::unique_ptr<BoundExpr> residual =
            hj.residual_condition ? hj.residual_condition->Clone() : nullptr;
        const bool probe_skip_eligible =
            (exec_ctx == nullptr || exec_ctx->enable_aqe) &&
            (hj.join_type == JoinType::INNER ||
             hj.join_type == JoinType::SEMI) &&
            IsSubtreeSafeForEmptyBuildSkip(*hj.children[1], txn);
        const size_t probe_dep_start =
            (pipelines != nullptr) ? pipelines->size() : 0;
        if (!state->build_outer) {
          if (Status st = BuildPipelineChain(*hj.children[1], txn, allow_m3,
                                             exec_ctx, telemetry, pipelines,
                                             out_source, out_source_plan,
                                             out_operators, out_op_plans,
                                             nullptr, out_guards);
              !st.ok()) {
            return st;
          }
          if (probe_skip_eligible && pipelines != nullptr) {
            for (size_t pi = probe_dep_start; pi < pipelines->size(); ++pi) {
              (*pipelines)[pi]->AddEmptyBuildGuard(state, &node);
            }
          }
          if (probe_skip_eligible && out_guards != nullptr) {
            out_guards->push_back(Pipeline::EmptyBuildGuard{state, &node});
          }
          out_operators->push_back(std::make_unique<HashJoinProbeOp>(
              std::move(state), CloneBoundExprs(hj.probe_keys),
              std::move(residual), exec_ctx));
          record_op_plan(&node);
          return Status::Ok();
        }
        std::unique_ptr<PhysicalSource> probe_src;
        const PhysicalPlanNode* probe_src_plan = nullptr;
        std::vector<std::unique_ptr<PhysicalOperator>> probe_ops;
        std::vector<const PhysicalPlanNode*> probe_op_plans;
        std::vector<Pipeline::EmptyBuildGuard> probe_guards;
        if (Status st = BuildPipelineChain(*hj.children[1], txn, allow_m3,
                                           exec_ctx, telemetry, pipelines,
                                           &probe_src, &probe_src_plan,
                                           &probe_ops, &probe_op_plans,
                                           nullptr, &probe_guards);
            !st.ok()) {
          return st;
        }
        emit_breaker(
            std::make_unique<HashJoinProbeSink>(
                state, CloneBoundExprs(hj.probe_keys), std::move(residual),
                exec_ctx),
            std::make_unique<HashJoinUnmatchedSource>(state,
                                                      state->output_types),
            std::move(probe_src), probe_src_plan, std::move(probe_ops),
            std::move(probe_op_plans), std::move(probe_guards));
        return Status::Ok();
      }

      auto state = std::make_shared<HashJoinState>(exec_ctx, telemetry, &node);
      state->join_type = hj.join_type;
      state->build_outer =
          (hj.join_type == JoinType::LEFT || hj.join_type == JoinType::FULL);
      state->probe_outer =
          (hj.join_type == JoinType::RIGHT || hj.join_type == JoinType::FULL);
      state->output_build_first = hj.output_build_first;
      state->null_safe_keys = hj.null_safe_keys;
      state->mark_test_expr =
          hj.mark_test_expr ? hj.mark_test_expr->Clone() : nullptr;
      state->mark_null_aware = hj.mark_null_aware;
      state->mark_uncorrelated_equi = hj.mark_uncorrelated_equi;
      state->build_types = ExtractSchemaTypes(hj.children[0]->schema);
      state->probe_types = ExtractSchemaTypes(hj.children[1]->schema);
      state->output_types = ExtractSchemaTypes(hj.schema);
      state->rf_builds = hj.rf_builds;

      // 1. Lower `children[0]` (Build) completely first so its hash-table
      //    pipeline finishes executing before any probe stage starts.
      std::unique_ptr<PhysicalSource> build_src;
      const PhysicalPlanNode* build_src_plan = nullptr;
      std::vector<std::unique_ptr<PhysicalOperator>> build_ops;
      std::vector<const PhysicalPlanNode*> build_op_plans;
      std::vector<Pipeline::EmptyBuildGuard> build_guards;
      if (Status st = BuildPipelineChain(*hj.children[0], txn, allow_m3,
                                         exec_ctx, telemetry, pipelines,
                                         &build_src, &build_src_plan,
                                         &build_ops, &build_op_plans,
                                         nullptr, &build_guards);
          !st.ok()) {
        return st;
      }

      {
        auto build_pipe = std::make_unique<Pipeline>(
            std::move(build_src), std::move(build_ops),
            std::make_unique<HashJoinBuildSink>(
                state, CloneBoundExprs(hj.build_keys), exec_ctx),
            build_src_plan, std::move(build_op_plans), &node, telemetry,
            exec_ctx);
        for (auto& g : build_guards) {
          build_pipe->AddEmptyBuildGuard(std::move(g.state), g.plan_node);
        }
        pipelines->push_back(std::move(build_pipe));
      }

      std::unique_ptr<BoundExpr> residual =
          hj.residual_condition ? hj.residual_condition->Clone() : nullptr;

      // Stage-boundary AQE-1 eligibility: `INNER` / `SEMI` joins whose entire
      // probe subtree is pure, fault-free, MVCC snapshot-compatible, and
      // non-`SERIALIZABLE` can skip probe dependency pipelines and the probe
      // pipeline whenever the build hash table finalizes empty.
      const bool probe_skip_eligible =
          (exec_ctx == nullptr || exec_ctx->enable_aqe) &&
          (hj.join_type == JoinType::INNER || hj.join_type == JoinType::SEMI) &&
          IsSubtreeSafeForEmptyBuildSkip(*hj.children[1], txn);

      // 2. Lower `children[1]` (Probe):
      //    - When `!build_outer`, stream probe chunks directly through
      //      `HashJoinProbeOp` into downstream operators on the same pipeline.
      //    - When `build_outer`, terminate the probe pipeline in
      //      `HashJoinProbeSink` and return `HashJoinUnmatchedSource` as the
      //      downstream pipeline head so matched probe tuples AND unmatched
      //      build tuples flow uniformly to all parent operators.
      const size_t probe_dep_start =
          (pipelines != nullptr) ? pipelines->size() : 0;
      if (!state->build_outer) {
        if (Status st = BuildPipelineChain(*hj.children[1], txn, allow_m3,
                                           exec_ctx, telemetry, pipelines,
                                           out_source, out_source_plan,
                                           out_operators, out_op_plans,
                                           nullptr, out_guards);
            !st.ok()) {
          return st;
        }
        if (probe_skip_eligible && pipelines != nullptr) {
          for (size_t pi = probe_dep_start; pi < pipelines->size(); ++pi) {
            (*pipelines)[pi]->AddEmptyBuildGuard(state, &node);
          }
        }
        if (probe_skip_eligible && out_guards != nullptr) {
          out_guards->push_back(Pipeline::EmptyBuildGuard{state, &node});
        }
        out_operators->push_back(std::make_unique<HashJoinProbeOp>(
            std::move(state), CloneBoundExprs(hj.probe_keys),
            std::move(residual), exec_ctx));
        record_op_plan(&node);
        return Status::Ok();
      }

      std::unique_ptr<PhysicalSource> probe_src;
      const PhysicalPlanNode* probe_src_plan = nullptr;
      std::vector<std::unique_ptr<PhysicalOperator>> probe_ops;
      std::vector<const PhysicalPlanNode*> probe_op_plans;
      std::vector<Pipeline::EmptyBuildGuard> probe_guards;
      if (Status st = BuildPipelineChain(*hj.children[1], txn, allow_m3,
                                         exec_ctx, telemetry, pipelines,
                                         &probe_src, &probe_src_plan,
                                         &probe_ops, &probe_op_plans,
                                         nullptr, &probe_guards);
          !st.ok()) {
        return st;
      }

      emit_breaker(
          std::make_unique<HashJoinProbeSink>(
              state, CloneBoundExprs(hj.probe_keys), std::move(residual),
              exec_ctx),
          std::make_unique<HashJoinUnmatchedSource>(state, state->output_types),
          std::move(probe_src), probe_src_plan, std::move(probe_ops),
          std::move(probe_op_plans), std::move(probe_guards));
      return Status::Ok();
    }

    case PhysicalPlanKind::MERGE_JOIN: {
      if (!allow_m3) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "feature not supported: multi-pipeline physical operator requires "
            "PipelineBuilder::BuildExecutor");
      }
      const auto& mj = static_cast<const PhysicalMergeJoinNode&>(node);
      if (mj.children.size() != 2 || mj.children[0] == nullptr ||
          mj.children[1] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalMergeJoinNode expected 2 children");
      }

      // Build left & right child pipelines (any upstream blocking stages such
      // as `Sort` / `HashAgg` are appended to `pipelines` BEFORE the root
      // pipeline so they execute to completion first).
      std::unique_ptr<PhysicalSource> left_src;
      const PhysicalPlanNode* left_src_plan = nullptr;
      std::vector<std::unique_ptr<PhysicalOperator>> left_ops;
      std::vector<const PhysicalPlanNode*> left_op_plans;
      if (Status st = BuildPipelineChain(*mj.children[0], txn, allow_m3,
                                         exec_ctx, telemetry, pipelines,
                                         &left_src, &left_src_plan, &left_ops,
                                         &left_op_plans);
          !st.ok()) {
        return st;
      }

      std::unique_ptr<PhysicalSource> right_src;
      const PhysicalPlanNode* right_src_plan = nullptr;
      std::vector<std::unique_ptr<PhysicalOperator>> right_ops;
      std::vector<const PhysicalPlanNode*> right_op_plans;
      if (Status st = BuildPipelineChain(*mj.children[1], txn, allow_m3,
                                         exec_ctx, telemetry, pipelines,
                                         &right_src, &right_src_plan,
                                         &right_ops, &right_op_plans);
          !st.ok()) {
        return st;
      }

      auto left_pipe = std::make_unique<Pipeline>(
          std::move(left_src), std::move(left_ops), /*sink=*/nullptr,
          left_src_plan, std::move(left_op_plans), /*sink_plan_node=*/nullptr,
          telemetry, exec_ctx);
      auto right_pipe = std::make_unique<Pipeline>(
          std::move(right_src), std::move(right_ops), /*sink=*/nullptr,
          right_src_plan, std::move(right_op_plans), /*sink_plan_node=*/nullptr,
          telemetry, exec_ctx);

      std::vector<SortOrderSpec> order_specs;
      order_specs.reserve(mj.key_order_specs.size());
      for (const MergeKeyOrder& ko : mj.key_order_specs) {
        order_specs.push_back(SortOrderSpec{ko.is_desc, ko.nulls_first});
      }

      *out_source = std::make_unique<MergeJoinSource>(
          mj.join_type, std::move(left_pipe), std::move(right_pipe),
          ExtractSchemaTypes(mj.children[0]->schema),
          ExtractSchemaTypes(mj.children[1]->schema),
          ExtractSchemaTypes(mj.schema), CloneBoundExprs(mj.left_keys),
          CloneBoundExprs(mj.right_keys), std::move(order_specs),
          mj.residual_condition ? mj.residual_condition->Clone() : nullptr,
          exec_ctx, telemetry, &node);
      *out_source_plan = &node;
      return Status::Ok();
    }

    case PhysicalPlanKind::NESTED_LOOP_JOIN: {
      if (!allow_m3) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "feature not supported: multi-pipeline physical operator requires "
            "PipelineBuilder::BuildExecutor");
      }
      const auto& nlj = static_cast<const PhysicalNestedLoopJoinNode&>(node);
      if (nlj.children.size() != 2 || nlj.children[0] == nullptr ||
          nlj.children[1] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalNestedLoopJoinNode expected 2 children");
      }

      auto state =
          std::make_shared<NestedLoopJoinState>(exec_ctx, telemetry, &node);
      state->join_type = nlj.join_type;
      state->left_outer =
          (nlj.join_type == JoinType::LEFT || nlj.join_type == JoinType::FULL);
      state->right_outer =
          (nlj.join_type == JoinType::RIGHT || nlj.join_type == JoinType::FULL);
      state->left_types = ExtractSchemaTypes(nlj.children[0]->schema);
      state->right_types = ExtractSchemaTypes(nlj.children[1]->schema);
      state->output_types = ExtractSchemaTypes(nlj.schema);

      // 1. Materialize `children[1]` (right_build) in a prior pipeline.
      std::unique_ptr<PhysicalSource> right_src;
      const PhysicalPlanNode* right_src_plan = nullptr;
      std::vector<std::unique_ptr<PhysicalOperator>> right_ops;
      std::vector<const PhysicalPlanNode*> right_op_plans;
      if (Status st = BuildPipelineChain(*nlj.children[1], txn, allow_m3,
                                         exec_ctx, telemetry, pipelines,
                                         &right_src, &right_src_plan,
                                         &right_ops, &right_op_plans);
          !st.ok()) {
        return st;
      }

      pipelines->push_back(std::make_unique<Pipeline>(
          std::move(right_src), std::move(right_ops),
          std::make_unique<NestedLoopBuildSink>(state, exec_ctx),
          right_src_plan, std::move(right_op_plans), &node, telemetry,
          exec_ctx));

      std::unique_ptr<BoundExpr> cond =
          nlj.condition ? nlj.condition->Clone() : nullptr;

      // 2. Lower `children[0]` (left_probe), streaming inline when
      //    `!right_outer` or breaking into `NestedLoopUnmatchedSource` when
      //    `right_outer` is enabled.
      if (!state->right_outer) {
        if (Status st = BuildPipelineChain(*nlj.children[0], txn, allow_m3,
                                           exec_ctx, telemetry, pipelines,
                                           out_source, out_source_plan,
                                           out_operators, out_op_plans);
            !st.ok()) {
          return st;
        }
        std::unique_ptr<BoundExpr> mark_test =
            nlj.mark_test_expr ? nlj.mark_test_expr->Clone() : nullptr;
        out_operators->push_back(std::make_unique<NestedLoopProbeOp>(
            std::move(state), std::move(cond), exec_ctx, std::move(mark_test),
            nlj.mark_null_aware));
        record_op_plan(&node);
        return Status::Ok();
      }

      std::unique_ptr<PhysicalSource> left_src;
      const PhysicalPlanNode* left_src_plan = nullptr;
      std::vector<std::unique_ptr<PhysicalOperator>> left_ops;
      std::vector<const PhysicalPlanNode*> left_op_plans;
      if (Status st = BuildPipelineChain(*nlj.children[0], txn, allow_m3,
                                         exec_ctx, telemetry, pipelines,
                                         &left_src, &left_src_plan, &left_ops,
                                         &left_op_plans);
          !st.ok()) {
        return st;
      }

      emit_breaker(
          std::make_unique<NestedLoopProbeSink>(state, std::move(cond),
                                                exec_ctx),
          std::make_unique<NestedLoopUnmatchedSource>(state,
                                                      state->output_types),
          std::move(left_src), left_src_plan, std::move(left_ops),
          std::move(left_op_plans));
      return Status::Ok();
    }

    case PhysicalPlanKind::DEPENDENT_JOIN: {
      if (!allow_m3) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "feature not supported: multi-pipeline physical operator requires "
            "PipelineBuilder::BuildExecutor");
      }
      const auto& dj = static_cast<const PhysicalDependentJoinNode&>(node);
      if (dj.children.size() != 2 || dj.children[0] == nullptr ||
          dj.children[1] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalDependentJoinNode expected 2 children");
      }

      if (Status st = BuildPipelineChain(*dj.children[0], txn, allow_m3,
                                         exec_ctx, telemetry, pipelines,
                                         out_source, out_source_plan,
                                         out_operators, out_op_plans);
          !st.ok()) {
        return st;
      }

      Catalog* catalog = (exec_ctx != nullptr) ? exec_ctx->catalog : nullptr;
      out_operators->push_back(std::make_unique<DependentJoinOp>(
          dj.join_type, dj.children[1].get(),
          dj.condition ? dj.condition->Clone() : nullptr,
          dj.mark_test_expr ? dj.mark_test_expr->Clone() : nullptr,
          dj.mark_null_aware, ExtractSchemaTypes(dj.children[0]->schema),
          ExtractSchemaTypes(dj.children[1]->schema),
          ExtractSchemaTypes(dj.schema), txn, catalog,
          /*collect_telemetry=*/(telemetry != nullptr), exec_ctx));
      record_op_plan(&node);
      return Status::Ok();
    }

    case PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
      if (!allow_m3) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "feature not supported: multi-pipeline physical operator requires "
            "PipelineBuilder::BuildExecutor");
      }
      const auto& inlj =
          static_cast<const PhysicalIndexNestedLoopJoinNode&>(node);
      if (inlj.children.size() != 2 || inlj.children[0] == nullptr ||
          inlj.children[1] == nullptr ||
          inlj.children[1]->kind != PhysicalPlanKind::INDEX_SCAN) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalIndexNestedLoopJoinNode requires outer "
            "and PhysicalIndexScanNode inner children");
      }

      // Stream outer chunks (`children[0]`) directly into
      // `AdaptiveInljProbeOp` (AQE-2, when outer is a materialized breaker
      // chain and the inner index lookup is a safe pure equi-prefix) or
      // `IndexNestedLoopProbeOp` with zero pipeline break and zero inner
      // materialization.
      MaterializedRowCountFn outer_row_count_fn;
      if (Status st = BuildPipelineChain(
              *inlj.children[0], txn, allow_m3, exec_ctx, telemetry, pipelines,
              out_source, out_source_plan, out_operators, out_op_plans, nullptr,
              out_guards, &outer_row_count_fn);
          !st.ok()) {
        return st;
      }

      const auto& inner_scan_node =
          static_cast<const PhysicalIndexScanNode&>(*inlj.children[1]);
      if (outer_row_count_fn &&
          IsAdaptiveInljEligible(inlj, inner_scan_node, exec_ctx)) {
        out_operators->push_back(std::make_unique<AdaptiveInljProbeOp>(
            inlj.join_type, inlj.output_outer_first,
            ExtractSchemaTypes(inlj.children[0]->schema),
            ExtractSchemaTypes(inner_scan_node.schema),
            ExtractSchemaTypes(inlj.schema), inner_scan_node.table,
            inner_scan_node.spec.Clone(), inner_scan_node.projected_col_indices,
            inlj.inner_residual_filter ? inlj.inner_residual_filter->Clone()
                                       : nullptr,
            inlj.residual_condition ? inlj.residual_condition->Clone()
                                    : nullptr,
            inlj.children[0]->estimated_rows, std::move(outer_row_count_fn),
            txn, exec_ctx, telemetry, &node, inlj.children[1].get()));
      } else {
        out_operators->push_back(std::make_unique<IndexNestedLoopProbeOp>(
            inlj.join_type, inlj.output_outer_first,
            ExtractSchemaTypes(inlj.children[0]->schema),
            ExtractSchemaTypes(inner_scan_node.schema),
            ExtractSchemaTypes(inlj.schema), inner_scan_node.table,
            inner_scan_node.spec.Clone(), inner_scan_node.projected_col_indices,
            inlj.inner_residual_filter ? inlj.inner_residual_filter->Clone()
                                       : nullptr,
            inlj.residual_condition ? inlj.residual_condition->Clone()
                                    : nullptr,
            txn, exec_ctx, telemetry, inlj.children[1].get()));
      }
      record_op_plan(&node);
      return Status::Ok();
    }

    case PhysicalPlanKind::LOCK_ROWS: {
      const auto& lr = static_cast<const PhysicalLockRowsNode&>(node);
      if (lr.children.size() != 1 || lr.children[0] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalLockRowsNode expected 1 child");
      }
      if (Status st = BuildPipelineChain(
              *lr.children[0], txn, allow_m3, exec_ctx, telemetry, pipelines,
              out_source, out_source_plan, out_operators, out_op_plans);
          !st.ok()) {
        return st;
      }
      out_operators->push_back(std::make_unique<PhysicalLockRows>(
          lr.targets, lr.single_base_table_epq, lr.epq_base_col_map,
          lr.epq_filter_predicate ? lr.epq_filter_predicate->Clone() : nullptr,
          lr.single_row_streaming, ExtractSchemaTypes(lr.schema), txn,
          exec_ctx));
      record_op_plan(&node);
      return Status::Ok();
    }

    case PhysicalPlanKind::INSERT:
    case PhysicalPlanKind::UPDATE:
    case PhysicalPlanKind::DELETE: {
      // DML operators appear inside an upstream pipeline chain ONLY when
      // `has_returning == true` (`Projection(returning) -> Insert/Update/Delete`).
      // Lower them as a standard multi-pipeline breaker: the child producer
      // pipeline terminates in the DML sink writing into a shared columnar
      // `DmlReturningState`, and the downstream pipeline begins at
      // `DmlReturningSource` feeding `PhysicalProjection -> QueryResultSink`.
      const bool has_returning =
          (node.kind == PhysicalPlanKind::INSERT &&
           static_cast<const PhysicalInsertNode&>(node).has_returning) ||
          (node.kind == PhysicalPlanKind::UPDATE &&
           static_cast<const PhysicalUpdateNode&>(node).has_returning) ||
          (node.kind == PhysicalPlanKind::DELETE &&
           static_cast<const PhysicalDeleteNode&>(node).has_returning);
      if (!has_returning) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: non-RETURNING DML sink cannot appear inside "
            "upstream chain");
      }
      if (!allow_m3 || pipelines == nullptr) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "feature not supported: DML RETURNING requires multi-pipeline "
            "executor");
      }
      if (node.children.size() != 1 || node.children[0] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: RETURNING DML node expected 1 child");
      }

      std::unique_ptr<PhysicalSource> child_src;
      const PhysicalPlanNode* child_src_plan = nullptr;
      std::vector<std::unique_ptr<PhysicalOperator>> child_ops;
      std::vector<const PhysicalPlanNode*> child_op_plans;
      std::vector<Pipeline::EmptyBuildGuard> child_guards;
      if (Status st = BuildPipelineChain(
              *node.children[0], txn, allow_m3, exec_ctx, telemetry, pipelines,
              &child_src, &child_src_plan, &child_ops, &child_op_plans,
              nullptr, &child_guards);
          !st.ok()) {
        return st;
      }

      auto ret_state = std::make_shared<DmlReturningState>();
      ret_state->output_types = ExtractSchemaTypes(node.schema);

      std::unique_ptr<PhysicalSink> dml_sink;
      if (node.kind == PhysicalPlanKind::INSERT) {
        const auto& ins = static_cast<const PhysicalInsertNode&>(node);
        Catalog* catalog = (exec_ctx != nullptr) ? exec_ctx->catalog : nullptr;
        std::optional<BoundOnConflict> oc;
        if (ins.on_conflict.has_value()) {
          oc = ins.on_conflict->Clone();
        }
        std::vector<BoundCheckConstraint> checks;
        checks.reserve(ins.check_constraints.size());
        for (const BoundCheckConstraint& chk : ins.check_constraints) {
          checks.push_back(chk.Clone());
        }
        dml_sink = std::make_unique<PhysicalInsert>(
            ins.table, txn, catalog, ret_state, std::move(oc), exec_ctx,
            std::move(checks));
      } else if (node.kind == PhysicalPlanKind::UPDATE) {
        const auto& upd = static_cast<const PhysicalUpdateNode&>(node);
        std::vector<BoundUpdateAssignment> assigns;
        assigns.reserve(upd.assignments.size());
        for (const BoundUpdateAssignment& a : upd.assignments) {
          assigns.push_back(BoundUpdateAssignment{
              a.col_idx, a.value ? a.value->Clone() : nullptr});
        }
        std::vector<BoundCheckConstraint> checks;
        checks.reserve(upd.check_constraints.size());
        for (const BoundCheckConstraint& chk : upd.check_constraints) {
          checks.push_back(chk.Clone());
        }
        dml_sink = std::make_unique<PhysicalUpdate>(
            upd.table, std::move(assigns), txn,
            upd.where_predicate ? upd.where_predicate->Clone() : nullptr,
            exec_ctx, ret_state, upd.has_from_clause, upd.target_col_slots,
            upd.extra_returning_col_slots, std::move(checks),
            (exec_ctx != nullptr) ? exec_ctx->catalog : nullptr);
      } else {
        const auto& del = static_cast<const PhysicalDeleteNode&>(node);
        dml_sink = std::make_unique<PhysicalDelete>(
            del.table, txn,
            del.where_predicate ? del.where_predicate->Clone() : nullptr,
            exec_ctx, ret_state, del.has_from_clause, del.target_col_slots,
            del.extra_returning_col_slots,
            (exec_ctx != nullptr) ? exec_ctx->catalog : nullptr);
      }

      if (out_dml_returning_state != nullptr) {
        *out_dml_returning_state = ret_state;
      }

      emit_breaker(std::move(dml_sink),
                   std::make_unique<DmlReturningSource>(std::move(ret_state)),
                   std::move(child_src), child_src_plan, std::move(child_ops),
                   std::move(child_op_plans), std::move(child_guards));
      return Status::Ok();
    }
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "PipelineBuilder: unknown PhysicalPlanKind");
}

struct RootPipelineComponents {
  std::unique_ptr<PhysicalSource> source;
  const PhysicalPlanNode* source_plan = nullptr;
  std::vector<std::unique_ptr<PhysicalOperator>> ops;
  std::vector<const PhysicalPlanNode*> op_plans;
  std::unique_ptr<PhysicalSink> sink;
  const PhysicalPlanNode* sink_plan = nullptr;
  QueryResultSink* result_sink = nullptr;
  PhysicalInsert* insert_sink = nullptr;
  PhysicalUpdate* update_sink = nullptr;
  PhysicalDelete* delete_sink = nullptr;
  std::shared_ptr<DmlReturningState> dml_returning_state;
  std::vector<Pipeline::EmptyBuildGuard> empty_build_guards;
};

Status BuildRootComponents(const PhysicalPlanNode& plan, Transaction* txn,
                           Catalog* catalog, bool allow_m3,
                           const ExecContext* exec_ctx,
                           detail::PipelineTelemetryTable* telemetry,
                           std::vector<std::unique_ptr<Pipeline>>* pipelines,
                           RootPipelineComponents* out) {
  switch (plan.kind) {
    case PhysicalPlanKind::INSERT: {
      const auto& ins = static_cast<const PhysicalInsertNode&>(plan);
      if (ins.children.size() != 1 || ins.children[0] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalInsertNode expected 1 child");
      }
      if (Status st = BuildPipelineChain(
              *ins.children[0], txn, allow_m3, exec_ctx, telemetry, pipelines,
              &out->source, &out->source_plan, &out->ops, &out->op_plans,
              nullptr, &out->empty_build_guards);
          !st.ok()) {
        return st;
      }
      std::optional<BoundOnConflict> oc;
      if (ins.on_conflict.has_value()) {
        oc = ins.on_conflict->Clone();
      }
      std::vector<BoundCheckConstraint> checks;
      checks.reserve(ins.check_constraints.size());
      for (const BoundCheckConstraint& chk : ins.check_constraints) {
        checks.push_back(chk.Clone());
      }
      auto s = std::make_unique<PhysicalInsert>(
          ins.table, txn, catalog, /*returning_state=*/nullptr, std::move(oc),
          exec_ctx, std::move(checks));
      out->insert_sink = s.get();
      out->sink = std::move(s);
      out->sink_plan = &plan;
      return Status::Ok();
    }

    case PhysicalPlanKind::UPDATE: {
      const auto& upd = static_cast<const PhysicalUpdateNode&>(plan);
      if (upd.children.size() != 1 || upd.children[0] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalUpdateNode expected 1 child");
      }
      if (Status st = BuildPipelineChain(
              *upd.children[0], txn, allow_m3, exec_ctx, telemetry, pipelines,
              &out->source, &out->source_plan, &out->ops, &out->op_plans,
              nullptr, &out->empty_build_guards);
          !st.ok()) {
        return st;
      }
      std::vector<BoundUpdateAssignment> assigns;
      assigns.reserve(upd.assignments.size());
      for (const BoundUpdateAssignment& a : upd.assignments) {
        assigns.push_back(BoundUpdateAssignment{
            a.col_idx, a.value ? a.value->Clone() : nullptr});
      }
      std::vector<BoundCheckConstraint> checks;
      checks.reserve(upd.check_constraints.size());
      for (const BoundCheckConstraint& chk : upd.check_constraints) {
        checks.push_back(chk.Clone());
      }
      auto s = std::make_unique<PhysicalUpdate>(
          upd.table, std::move(assigns), txn,
          upd.where_predicate ? upd.where_predicate->Clone() : nullptr,
          exec_ctx, /*returning_state=*/nullptr, upd.has_from_clause,
          upd.target_col_slots, upd.extra_returning_col_slots,
          std::move(checks),
          (exec_ctx != nullptr) ? exec_ctx->catalog : nullptr);
      out->update_sink = s.get();
      out->sink = std::move(s);
      out->sink_plan = &plan;
      return Status::Ok();
    }

    case PhysicalPlanKind::DELETE: {
      const auto& del = static_cast<const PhysicalDeleteNode&>(plan);
      if (del.children.size() != 1 || del.children[0] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalDeleteNode expected 1 child");
      }
      if (Status st = BuildPipelineChain(
              *del.children[0], txn, allow_m3, exec_ctx, telemetry, pipelines,
              &out->source, &out->source_plan, &out->ops, &out->op_plans,
              nullptr, &out->empty_build_guards);
          !st.ok()) {
        return st;
      }
      auto s = std::make_unique<PhysicalDelete>(
          del.table, txn,
          del.where_predicate ? del.where_predicate->Clone() : nullptr,
          exec_ctx, /*returning_state=*/nullptr, del.has_from_clause,
          del.target_col_slots, del.extra_returning_col_slots,
          (exec_ctx != nullptr) ? exec_ctx->catalog : nullptr);
      out->delete_sink = s.get();
      out->sink = std::move(s);
      out->sink_plan = &plan;
      return Status::Ok();
    }

    case PhysicalPlanKind::CTE_ANCHOR: {
      if (!allow_m3) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "feature not supported: materialized CTE requires multi-pipeline "
            "executor");
      }
      if (plan.children.size() != 2 || plan.children[0] == nullptr ||
          plan.children[1] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalCteAnchorNode expected 2 children");
      }
      if (exec_ctx == nullptr || exec_ctx->cte_registry == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: CTE_ANCHOR missing ExecContext cte_registry");
      }

      const auto& anc = static_cast<const PhysicalCteAnchorNode&>(plan);
      std::vector<LogicalType> prod_types =
          ExtractSchemaTypes(anc.children[0]->schema);
      auto state = std::make_shared<CteMaterializeState>(
          std::move(prod_types), exec_ctx, telemetry, &plan);

      std::unique_ptr<PhysicalSource> p_src;
      const PhysicalPlanNode* p_src_plan = nullptr;
      std::vector<std::unique_ptr<PhysicalOperator>> p_ops;
      std::vector<const PhysicalPlanNode*> p_op_plans;
      if (Status st = BuildPipelineChain(
              *anc.children[0], txn, allow_m3, exec_ctx, telemetry, pipelines,
              &p_src, &p_src_plan, &p_ops, &p_op_plans);
          !st.ok()) {
        return st;
      }
      pipelines->push_back(std::make_unique<Pipeline>(
          std::move(p_src), std::move(p_ops),
          std::make_unique<CteMaterializeSink>(state, exec_ctx), p_src_plan,
          std::move(p_op_plans), &plan, telemetry, exec_ctx));

      // Overwrite existing entry for re-entrant / correlated executions.
      (*exec_ctx->cte_registry)[anc.cte_id] = std::move(state);

      // Recurse into `BuildRootComponents` so consumer plans rooted at
      // non-`RETURNING` DML (`INSERT` / `UPDATE` / `DELETE`) wire their DML
      // sinks cleanly without falling through `BuildPipelineChain`.
      return BuildRootComponents(*anc.children[1], txn, catalog, allow_m3,
                                 exec_ctx, telemetry, pipelines, out);
    }

    case PhysicalPlanKind::SEQ_SCAN:
    case PhysicalPlanKind::VIRTUAL_SCAN:
    case PhysicalPlanKind::INDEX_SCAN:
    case PhysicalPlanKind::MULTI_INDEX_SCAN:
    case PhysicalPlanKind::TABLE_FUNC:
    case PhysicalPlanKind::VALUES:
    case PhysicalPlanKind::UNION:
    case PhysicalPlanKind::SET_OP:
    case PhysicalPlanKind::CTE_SCAN:
    case PhysicalPlanKind::RECURSIVE_UNION:
    case PhysicalPlanKind::WORK_TABLE_SCAN:
    case PhysicalPlanKind::FILTER:
    case PhysicalPlanKind::PROJECTION:
    case PhysicalPlanKind::HASH_AGG:
    case PhysicalPlanKind::STREAM_AGG:
    case PhysicalPlanKind::WINDOW:
    case PhysicalPlanKind::PARTITIONED_TOP_N:
    case PhysicalPlanKind::SORT:
    case PhysicalPlanKind::TOP_N:
    case PhysicalPlanKind::LIMIT:
    case PhysicalPlanKind::DISTINCT:
    case PhysicalPlanKind::SORTED_DISTINCT:
    case PhysicalPlanKind::LOCK_ROWS:
    case PhysicalPlanKind::HASH_JOIN:
    case PhysicalPlanKind::MERGE_JOIN:
    case PhysicalPlanKind::NESTED_LOOP_JOIN:
    case PhysicalPlanKind::DEPENDENT_JOIN:
    case PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
      if (Status st = BuildPipelineChain(
              plan, txn, allow_m3, exec_ctx, telemetry, pipelines, &out->source,
              &out->source_plan, &out->ops, &out->op_plans,
              &out->dml_returning_state, &out->empty_build_guards);
          !st.ok()) {
        return st;
      }
      auto s = std::make_unique<QueryResultSink>();
      out->result_sink = s.get();
      out->sink = std::move(s);
      out->sink_plan = nullptr;
      return Status::Ok();
    }
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "PipelineBuilder: unknown PhysicalPlanKind");
}

}  // namespace

// =============================================================================
// PipelineBuilder
// =============================================================================

Result<std::unique_ptr<Pipeline>> PipelineBuilder::Build(
    const PhysicalPlanNode& plan, Transaction* txn, Catalog* catalog,
    const ExecContext* exec_ctx) {
  std::shared_ptr<ExecContext> effective_ctx =
      MakeEffectiveExecContext(txn, catalog, exec_ctx);
  // Standalone `PipelineBuilder::Build` does not collect telemetry; clear any
  // inherited telemetry pointer so nested subqueries or dynamic LIMIT startup
  // evaluation never mutate a caller's telemetry table unexpectedly.
  effective_ctx->telemetry = nullptr;

  RootPipelineComponents root;
  if (Status st = BuildRootComponents(plan, txn, catalog, /*allow_m3=*/false,
                                      effective_ctx.get(), /*telemetry=*/nullptr,
                                      /*pipelines=*/nullptr, &root);
      !st.ok()) {
    return st;
  }

  auto pipeline = std::make_unique<Pipeline>(
      std::move(root.source), std::move(root.ops), std::move(root.sink));
  pipeline->SetOwnedExecContext(std::move(effective_ctx));
  return pipeline;
}

Result<std::unique_ptr<PipelineExecutor>> PipelineBuilder::BuildExecutor(
    const PhysicalPlanNode& plan, Transaction* txn, Catalog* catalog,
    bool collect_telemetry, const ExecContext* exec_ctx) {
  // Declare `owned_telemetry` BEFORE `effective_ctx` so any early error return
  // destroys `effective_ctx` (and `cte_registry` / `CteMaterializeState`
  // destructors calling `ReportTelemetry()`) strictly before `owned_telemetry`
  // is freed, matching `PipelineExecutor`'s member destruction order.
  std::unique_ptr<detail::PipelineTelemetryTable> owned_telemetry;
  detail::PipelineTelemetryTable* active_telemetry = nullptr;

  std::shared_ptr<ExecContext> effective_ctx =
      MakeEffectiveExecContext(txn, catalog, exec_ctx);

  // Three telemetry modes:
  //   1. Borrowed (`collect_telemetry && exec_ctx->telemetry != nullptr`):
  //      nested `InitPlan` or `SubPlan` execution under an enclosing
  //      `EXPLAIN ANALYZE`; accumulate rows, timing, and `loops += 1` directly
  //      into the root telemetry table.
  //   2. Owned (`collect_telemetry` at top level): allocate a fresh
  //      `PipelineTelemetryTable`, pre-register root nodes (`loops = 1`) and
  //      nested subplan nodes (`loops = 0`), and publish it on `effective_ctx`.
  //   3. Disabled (`!collect_telemetry`): explicitly clear `telemetry` on
  //      `effective_ctx` so callers opting out never mutate an inherited table.
  if (collect_telemetry && exec_ctx != nullptr &&
      exec_ctx->telemetry != nullptr) {
    active_telemetry = exec_ctx->telemetry;
    IncrementPlanLoops(plan, active_telemetry);
  } else if (collect_telemetry) {
    owned_telemetry = std::make_unique<detail::PipelineTelemetryTable>();
    active_telemetry = owned_telemetry.get();
    effective_ctx->telemetry = active_telemetry;
    RegisterPlanTelemetry(plan, active_telemetry, /*increment_loops=*/true);
  } else {
    effective_ctx->telemetry = nullptr;
  }

  std::vector<std::unique_ptr<Pipeline>> pipelines;
  RootPipelineComponents root;
  if (Status st = BuildRootComponents(plan, txn, catalog, /*allow_m3=*/true,
                                      effective_ctx.get(), active_telemetry,
                                      &pipelines, &root);
      !st.ok()) {
    return st;
  }

  {
    auto root_pipe = std::make_unique<Pipeline>(
        std::move(root.source), std::move(root.ops), std::move(root.sink),
        root.source_plan, std::move(root.op_plans), root.sink_plan,
        active_telemetry, effective_ctx.get());
    for (auto& g : root.empty_build_guards) {
      root_pipe->AddEmptyBuildGuard(std::move(g.state), g.plan_node);
    }
    pipelines.push_back(std::move(root_pipe));
  }

  // Unwrap any leading `PhysicalCteAnchorNode`s so `PipelineExecutor::Execute`
  // recognizes non-`RETURNING` DML roots (`INSERT` / `UPDATE` / `DELETE`) and
  // attributes `rows_affected()` telemetry to the actual DML operator node.
  const PhysicalPlanNode* effective_root = &plan;
  while (effective_root->kind == PhysicalPlanKind::CTE_ANCHOR &&
         effective_root->children.size() >= 2 &&
         effective_root->children[1] != nullptr) {
    effective_root = effective_root->children[1].get();
  }

  return std::make_unique<PipelineExecutor>(
      std::move(pipelines), std::move(owned_telemetry), active_telemetry,
      std::move(effective_ctx), effective_root->kind, effective_root,
      root.result_sink, root.insert_sink, root.update_sink, root.delete_sink,
      std::move(root.dml_returning_state));
}

Status PipelineBuilder::BuildSubplanChain(
    const PhysicalPlanNode& node, Transaction* txn,
    const ExecContext* exec_ctx, detail::PipelineTelemetryTable* telemetry,
    std::vector<std::unique_ptr<Pipeline>>* dep_pipelines,
    std::unique_ptr<PhysicalSource>* out_source,
    const PhysicalPlanNode** out_source_plan,
    std::vector<std::unique_ptr<PhysicalOperator>>* out_operators,
    std::vector<const PhysicalPlanNode*>* out_op_plans,
    std::vector<Pipeline::EmptyBuildGuard>* out_guards) {
  return BuildPipelineChain(node, txn, /*allow_m3=*/true, exec_ctx, telemetry,
                            dep_pipelines, out_source, out_source_plan,
                            out_operators, out_op_plans,
                            /*out_dml_returning_state=*/nullptr, out_guards,
                            /*out_row_count_fn=*/nullptr);
}

}  // namespace rocksql
