// =============================================================================
// execution/pipeline.cpp — Multi-Pipeline DAG Execution, Telemetry & Builders
// =============================================================================
//
// Implements the push-based vectorized pipeline engine:
//   - `PipelineTelemetryTable`: per-node `EXPLAIN ANALYZE` timing/row tracking
//   - `QueryResultSink`: terminal row materializer
//   - `Pipeline` & `PipelineExecutor`: linear stage and topological DAG runners
//   - `PipelineBuilder`: lowers `PhysicalPlanNode` trees into executable DAGs
//
// Tuple key encoding, value ordering, and chunk/row transfer helpers live in
// `execution/tuple_utils.{hpp,cpp}`.
// =============================================================================

#include "execution/pipeline.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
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
#include "execution/parallel_executor.hpp"
#include "execution/runtime_filter.hpp"
#include "execution/tuple_utils.hpp"

namespace rocksql {

SubqueryExecCache::SubqueryExecCache() = default;
SubqueryExecCache::~SubqueryExecCache() = default;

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
    // Never inherit `caller_ctx->runtime_filters`: each plan execution gets its
    // own isolated `RuntimeFilterRegistry` (populated in Pillar 2) so nested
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
  // never collide on `filter_id = 0, 1, ...` (C5).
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

// Unified recursive plan-to-pipeline lowering helper:
//   - When `allow_m3 == false` (single-pipeline M1/M2 `PipelineBuilder::Build`),
//     any M3 operator returns `FEATURE_NOT_SUPPORTED` (`0A000`).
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
    std::shared_ptr<DmlReturningState>* out_dml_returning_state = nullptr) {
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
  auto emit_breaker = [&](std::unique_ptr<PhysicalSink> sink,
                          std::unique_ptr<PhysicalSource> source,
                          std::unique_ptr<PhysicalSource> child_src,
                          const PhysicalPlanNode* child_src_plan,
                          std::vector<std::unique_ptr<PhysicalOperator>> c_ops,
                          std::vector<const PhysicalPlanNode*> c_op_plans) {
    pipelines->push_back(std::make_unique<Pipeline>(
        std::move(child_src), std::move(c_ops), std::move(sink),
        child_src_plan, std::move(c_op_plans), &node, telemetry, exec_ctx));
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
          exec_ctx, scan.rf_probes, telemetry, &node);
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
                                out_dml_returning_state);
    }

    case PhysicalPlanKind::CTE_SCAN: {
      const auto& cs = static_cast<const PhysicalCteScanNode&>(node);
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
              out_op_plans);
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
              out_dml_returning_state);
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
            "feature not supported: M3 physical operator execution not yet "
            "implemented");
      }
      const auto& win = static_cast<const PhysicalWindowNode&>(node);
      if (win.children.size() != 1 || win.children[0] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalWindowNode expected 1 child");
      }
      if (Status st = BuildPipelineChain(
              *win.children[0], txn, allow_m3, exec_ctx, telemetry, pipelines,
              out_source, out_source_plan, out_operators, out_op_plans);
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

    case PhysicalPlanKind::LIMIT: {
      if (!allow_m3) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "feature not supported: M3 physical operator execution not yet "
            "implemented");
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
              out_source, out_source_plan, out_operators, out_op_plans);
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
    case PhysicalPlanKind::DISTINCT: {
      if (!allow_m3) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "feature not supported: M3 physical operator execution not yet "
            "implemented");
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
      if (Status st = BuildPipelineChain(
              *node.children[0], txn, allow_m3, exec_ctx, telemetry, pipelines,
              &child_src, &child_src_plan, &child_ops, &child_op_plans);
          !st.ok()) {
        return st;
      }

      std::vector<LogicalType> out_types = ExtractSchemaTypes(node.schema);
      if (node.kind == PhysicalPlanKind::HASH_AGG) {
        const auto& agg = static_cast<const PhysicalHashAggNode&>(node);
        auto state = std::make_shared<HashAggState>(exec_ctx, telemetry, &node);
        state->output_types = out_types;
        emit_breaker(
            std::make_unique<HashAggSink>(
                state, CloneBoundExprs(agg.group_by),
                CloneBoundAggs(agg.aggregates), exec_ctx, agg.grouping_sets,
                agg.grouping_func_args),
            std::make_unique<HashAggSource>(std::move(state),
                                            std::move(out_types)),
            std::move(child_src), child_src_plan, std::move(child_ops),
            std::move(child_op_plans));
      } else if (node.kind == PhysicalPlanKind::SORT) {
        const auto& sort = static_cast<const PhysicalSortNode&>(node);
        auto state = std::make_shared<SortState>(exec_ctx, telemetry, &node);
        emit_breaker(
            std::make_unique<SortSink>(state, CloneOrderBy(sort.order_by),
                                       out_types, exec_ctx),
            std::make_unique<SortSource>(std::move(state),
                                         std::move(out_types)),
            std::move(child_src), child_src_plan, std::move(child_ops),
            std::move(child_op_plans));
      } else if (node.kind == PhysicalPlanKind::TOP_N) {
        const auto& topn = static_cast<const PhysicalTopNNode&>(node);
        auto state = std::make_shared<TopNState>(
            topn_limit_val, topn_offset_val, exec_ctx, telemetry, &node);
        emit_breaker(
            std::make_unique<TopNSink>(state, CloneOrderBy(topn.order_by),
                                       out_types, exec_ctx),
            std::make_unique<TopNSource>(std::move(state),
                                         std::move(out_types)),
            std::move(child_src), child_src_plan, std::move(child_ops),
            std::move(child_op_plans));
      } else {
        auto state =
            std::make_shared<DistinctState>(exec_ctx, telemetry, &node);
        emit_breaker(
            std::make_unique<DistinctSink>(state, out_types, exec_ctx),
            std::make_unique<DistinctSource>(std::move(state),
                                             std::move(out_types)),
            std::move(child_src), child_src_plan, std::move(child_ops),
            std::move(child_op_plans));
      }
      return Status::Ok();
    }

    case PhysicalPlanKind::HASH_JOIN: {
      if (!allow_m3) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "feature not supported: M3 physical operator execution not yet "
            "implemented");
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
      if (Status st = BuildPipelineChain(*hj.children[0], txn, allow_m3,
                                         exec_ctx, telemetry, pipelines,
                                         &build_src, &build_src_plan,
                                         &build_ops, &build_op_plans);
          !st.ok()) {
        return st;
      }

      pipelines->push_back(std::make_unique<Pipeline>(
          std::move(build_src), std::move(build_ops),
          std::make_unique<HashJoinBuildSink>(state,
                                              CloneBoundExprs(hj.build_keys),
                                              exec_ctx),
          build_src_plan, std::move(build_op_plans), &node, telemetry,
          exec_ctx));

      std::unique_ptr<BoundExpr> residual =
          hj.residual_condition ? hj.residual_condition->Clone() : nullptr;

      // 2. Lower `children[1]` (Probe):
      //    - When `!build_outer`, stream probe chunks directly through
      //      `HashJoinProbeOp` into downstream operators on the same pipeline.
      //    - When `build_outer`, terminate the probe pipeline in
      //      `HashJoinProbeSink` and return `HashJoinUnmatchedSource` as the
      //      downstream pipeline head so matched probe tuples AND unmatched
      //      build tuples flow uniformly to all parent operators.
      if (!state->build_outer) {
        if (Status st = BuildPipelineChain(*hj.children[1], txn, allow_m3,
                                           exec_ctx, telemetry, pipelines,
                                           out_source, out_source_plan,
                                           out_operators, out_op_plans);
            !st.ok()) {
          return st;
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
      if (Status st = BuildPipelineChain(*hj.children[1], txn, allow_m3,
                                         exec_ctx, telemetry, pipelines,
                                         &probe_src, &probe_src_plan,
                                         &probe_ops, &probe_op_plans);
          !st.ok()) {
        return st;
      }

      emit_breaker(
          std::make_unique<HashJoinProbeSink>(
              state, CloneBoundExprs(hj.probe_keys), std::move(residual),
              exec_ctx),
          std::make_unique<HashJoinUnmatchedSource>(state, state->output_types),
          std::move(probe_src), probe_src_plan, std::move(probe_ops),
          std::move(probe_op_plans));
      return Status::Ok();
    }

    case PhysicalPlanKind::MERGE_JOIN: {
      if (!allow_m3) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "feature not supported: M3 physical operator execution not yet "
            "implemented");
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
            "feature not supported: M3 physical operator execution not yet "
            "implemented");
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
            "feature not supported: M3 physical operator execution not yet "
            "implemented");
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
            "feature not supported: M3 physical operator execution not yet "
            "implemented");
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
      // `IndexNestedLoopProbeOp` with zero pipeline break and zero inner
      // materialization.
      if (Status st = BuildPipelineChain(
              *inlj.children[0], txn, allow_m3, exec_ctx, telemetry, pipelines,
              out_source, out_source_plan, out_operators, out_op_plans);
          !st.ok()) {
        return st;
      }

      const auto& inner_scan_node =
          static_cast<const PhysicalIndexScanNode&>(*inlj.children[1]);
      out_operators->push_back(std::make_unique<IndexNestedLoopProbeOp>(
          inlj.join_type, inlj.output_outer_first,
          ExtractSchemaTypes(inlj.children[0]->schema),
          ExtractSchemaTypes(inner_scan_node.schema),
          ExtractSchemaTypes(inlj.schema), inner_scan_node.table,
          inner_scan_node.spec.Clone(), inner_scan_node.projected_col_indices,
          inlj.inner_residual_filter ? inlj.inner_residual_filter->Clone()
                                     : nullptr,
          inlj.residual_condition ? inlj.residual_condition->Clone() : nullptr,
          txn, exec_ctx, telemetry, inlj.children[1].get()));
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
      if (Status st = BuildPipelineChain(
              *node.children[0], txn, allow_m3, exec_ctx, telemetry, pipelines,
              &child_src, &child_src_plan, &child_ops, &child_op_plans);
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
                   std::move(child_op_plans));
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
              &out->source, &out->source_plan, &out->ops, &out->op_plans);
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
              &out->source, &out->source_plan, &out->ops, &out->op_plans);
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
              &out->source, &out->source_plan, &out->ops, &out->op_plans);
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
    case PhysicalPlanKind::WINDOW:
    case PhysicalPlanKind::SORT:
    case PhysicalPlanKind::TOP_N:
    case PhysicalPlanKind::LIMIT:
    case PhysicalPlanKind::DISTINCT:
    case PhysicalPlanKind::LOCK_ROWS:
    case PhysicalPlanKind::HASH_JOIN:
    case PhysicalPlanKind::MERGE_JOIN:
    case PhysicalPlanKind::NESTED_LOOP_JOIN:
    case PhysicalPlanKind::DEPENDENT_JOIN:
    case PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
      if (Status st = BuildPipelineChain(
              plan, txn, allow_m3, exec_ctx, telemetry, pipelines, &out->source,
              &out->source_plan, &out->ops, &out->op_plans,
              &out->dml_returning_state);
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
// PipelineTelemetryTable
// =============================================================================

namespace detail {

size_t PipelineTelemetryTable::RegisterLocked(const PhysicalPlanNode* node) {
  assert(node != nullptr);
  auto [it, inserted] = index_by_node.emplace(node, records.size());
  if (inserted) {
    OperatorTelemetry tel;
    tel.plan_node = node;
    records.push_back(tel);
  }
  return it->second;
}

size_t PipelineTelemetryTable::Register(const PhysicalPlanNode* node) {
  std::lock_guard<std::mutex> lk(mu);
  return RegisterLocked(node);
}

void PipelineTelemetryTable::IncrementLoops(const PhysicalPlanNode* node) {
  if (node == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lk(mu);
  const size_t idx = RegisterLocked(node);
  ++records[idx].loops;
}

void PipelineTelemetryTable::AddStats(const PhysicalPlanNode* node, uint64_t rows,
                                      double elapsed_ms) {
  if (node == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lk(mu);
  const size_t idx = RegisterLocked(node);
  records[idx].actual_rows += rows;
  records[idx].elapsed_ms += elapsed_ms;
}

void PipelineTelemetryTable::RecordMemoryStats(const PhysicalPlanNode* node,
                                               uint64_t peak_memory_bytes,
                                               uint64_t spilled_bytes_delta,
                                               uint32_t spill_runs_delta) {
  if (node == nullptr) {
    return;
  }

  std::lock_guard<std::mutex> lk(mu);
  const size_t idx = RegisterLocked(node);
  records[idx].peak_memory_bytes =
      std::max(records[idx].peak_memory_bytes, peak_memory_bytes);
  records[idx].spilled_bytes += spilled_bytes_delta;
  records[idx].spill_runs += spill_runs_delta;
}

void PipelineTelemetryTable::RecordWorkersUsed(const PhysicalPlanNode* node,
                                               uint32_t workers) {
  if (node == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lk(mu);
  const size_t idx = RegisterLocked(node);
  records[idx].workers_used = std::max(records[idx].workers_used, workers);
}

void PipelineTelemetryTable::AddRfFilteredRows(const PhysicalPlanNode* node,
                                               uint64_t rows) {
  if (node == nullptr || rows == 0) {
    return;
  }
  std::lock_guard<std::mutex> lk(mu);
  const size_t idx = RegisterLocked(node);
  records[idx].rf_filtered_rows += rows;
}

}  // namespace detail

// =============================================================================
// QueryResultSink
// =============================================================================

Result<SinkResult> QueryResultSink::Consume(const DataChunk& chunk) {
  const size_t row_count = chunk.size();
  rows_.reserve(rows_.size() + row_count);
  for (size_t r = 0; r < row_count; ++r) {
    rows_.push_back(ExtractChunkRow(chunk, r, {}));
  }
  return SinkResult::NEED_MORE_INPUT;
}

Status QueryResultSink::Finalize() { return Status::Ok(); }

std::unique_ptr<QueryResultSink> QueryResultSink::CreateWorkerSink() const {
  return std::make_unique<QueryResultSink>();
}

Status QueryResultSink::CombineWorkerSinks(
    std::vector<std::unique_ptr<PhysicalSink>>* worker_sinks) {
  if (worker_sinks == nullptr) {
    return Status::Ok();
  }
  size_t total_extra = 0;
  for (const auto& s : *worker_sinks) {
    if (const auto* q = dynamic_cast<const QueryResultSink*>(s.get())) {
      total_extra += q->rows_.size();
    }
  }
  rows_.reserve(rows_.size() + total_extra);
  for (auto& s : *worker_sinks) {
    if (auto* q = dynamic_cast<QueryResultSink*>(s.get())) {
      for (auto& row : q->rows_) {
        rows_.push_back(std::move(row));
      }
      q->rows_.clear();
    }
  }
  return Status::Ok();
}

// =============================================================================
// Pipeline
// =============================================================================

Pipeline::Pipeline(std::unique_ptr<PhysicalSource> source,
                   std::vector<std::unique_ptr<PhysicalOperator>> operators,
                   std::unique_ptr<PhysicalSink> sink)
    : source_(std::move(source)),
      operators_(std::move(operators)),
      sink_(std::move(sink)) {}

Pipeline::Pipeline(std::unique_ptr<PhysicalSource> source,
                   std::vector<std::unique_ptr<PhysicalOperator>> operators,
                   std::unique_ptr<PhysicalSink> sink,
                   const PhysicalPlanNode* source_plan_node,
                   std::vector<const PhysicalPlanNode*> op_plan_nodes,
                   const PhysicalPlanNode* sink_plan_node,
                   detail::PipelineTelemetryTable* telemetry,
                   const ExecContext* exec_ctx)
    : exec_ctx_(exec_ctx),
      source_(std::move(source)),
      operators_(std::move(operators)),
      sink_(std::move(sink)),
      source_plan_node_(source_plan_node),
      op_plan_nodes_(std::move(op_plan_nodes)),
      sink_plan_node_(sink_plan_node),
      telemetry_(telemetry) {}

Pipeline::Pipeline(Pipeline&& other) noexcept
    : owned_exec_ctx_(std::move(other.owned_exec_ctx_)),
      exec_ctx_(other.exec_ctx_),
      source_(std::move(other.source_)),
      operators_(std::move(other.operators_)),
      sink_(std::move(other.sink_)),
      source_plan_node_(other.source_plan_node_),
      op_plan_nodes_(std::move(other.op_plan_nodes_)),
      sink_plan_node_(other.sink_plan_node_),
      telemetry_(other.telemetry_),
      execute_called_(other.execute_called_),
      stream_(std::move(other.stream_)) {
  other.exec_ctx_ = nullptr;
  other.stream_.closed = true;
  other.stream_.finished = true;
}

Pipeline& Pipeline::operator=(Pipeline&& other) noexcept {
  if (this == &other) {
    return *this;
  }

  CloseStream();

  owned_exec_ctx_ = std::move(other.owned_exec_ctx_);
  exec_ctx_ = other.exec_ctx_;
  source_ = std::move(other.source_);
  operators_ = std::move(other.operators_);
  sink_ = std::move(other.sink_);
  source_plan_node_ = other.source_plan_node_;
  op_plan_nodes_ = std::move(other.op_plan_nodes_);
  sink_plan_node_ = other.sink_plan_node_;
  telemetry_ = other.telemetry_;
  execute_called_ = other.execute_called_;
  stream_ = std::move(other.stream_);

  other.exec_ctx_ = nullptr;
  other.stream_.closed = true;
  other.stream_.finished = true;
  return *this;
}

Pipeline::~Pipeline() noexcept { CloseStream(); }

void Pipeline::CloseStream() noexcept {
  if (stream_.closed) {
    stream_.finished = true;
    return;
  }

  // Close streaming operators before the source so operators holding inner probe
  // iterators (such as `IndexNestedLoopProbeOp`) release them deterministically
  // alongside the driving scan iterator.
  for (auto& op : operators_) {
    if (op != nullptr) {
      op->Close();
    }
  }
  if (source_ != nullptr) {
    source_->Close();
  }

  stream_.source_chunk.Clear();
  for (DataChunk& chunk : stream_.op_chunks) {
    chunk.Clear();
  }
  stream_.op_has_more.clear();
  stream_.op_finished.clear();

  // Always mark both `closed` and `finished` so a closed or errored pipeline
  // can never re-enter `source_->GetData()` on a reset iterator.
  stream_.closed = true;
  stream_.finished = true;
}

Status Pipeline::PushThroughOperators(size_t op_idx, const DataChunk& input,
                                      std::vector<DataChunk>* op_chunks,
                                      size_t* finished_cutoff) {
  if (op_idx == operators_.size()) {
    if (input.size() == 0) {
      return Status::Ok();
    }

    Result<SinkResult> sink_res = SinkResult::NEED_MORE_INPUT;
    if (telemetry_ != nullptr && sink_plan_node_ != nullptr) {
      const auto t0 = std::chrono::steady_clock::now();
      sink_res = sink_->Consume(input);
      const auto t1 = std::chrono::steady_clock::now();
      const double ms =
          std::chrono::duration<double, std::milli>(t1 - t0).count();
      // Breaker sinks record `actual_rows` when their downstream Source emits;
      // DML sinks record `rows_affected()` upon completion in PipelineExecutor.
      telemetry_->AddStats(sink_plan_node_, /*rows=*/0, ms);
    } else {
      sink_res = sink_->Consume(input);
    }

    if (!sink_res.ok()) {
      return sink_res.status();
    }
    if (sink_res.value() == SinkResult::FINISHED) {
      // Sink completed early: skip draining all operators upstream of sink.
      *finished_cutoff = std::max(*finished_cutoff, operators_.size() + 1);
    }
    return Status::Ok();
  }

  while (true) {
    // Check cooperative cancellation / statement deadline on every
    // `HAVE_MORE_OUTPUT` fan-out batch so high-fanout operators (such as
    // nested-loop or hash joins) abort without waiting for the entire input
    // chunk to drain.
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    // Reset `op_chunks[op_idx]` and all downstream chunks in reverse order so
    // any shared `VectorBuffer` references held downstream via `Reference()` /
    // `ReferenceAndSlice()` are dropped BEFORE `op_chunks[op_idx]` is reused.
    // `input` (`source_chunk` or `op_chunks[op_idx - 1]`) stays untouched so
    // `HAVE_MORE_OUTPUT` loops can re-read the exact same input batch safely.
    for (size_t j = op_chunks->size(); j-- > op_idx;) {
      (*op_chunks)[j].Reset();
    }

    DataChunk& out_chunk = (*op_chunks)[op_idx];
    const PhysicalPlanNode* op_node =
        (op_idx < op_plan_nodes_.size()) ? op_plan_nodes_[op_idx] : nullptr;

    Result<OperatorResult> op_res = OperatorResult::NEED_MORE_INPUT;
    if (telemetry_ != nullptr && op_node != nullptr) {
      const auto t0 = std::chrono::steady_clock::now();
      op_res = operators_[op_idx]->Execute(input, &out_chunk);
      const auto t1 = std::chrono::steady_clock::now();
      const double ms =
          std::chrono::duration<double, std::milli>(t1 - t0).count();
      const uint64_t rows =
          op_res.ok() ? static_cast<uint64_t>(out_chunk.size()) : 0;
      telemetry_->AddStats(op_node, rows, ms);
    } else {
      op_res = operators_[op_idx]->Execute(input, &out_chunk);
    }

    if (!op_res.ok()) {
      return op_res.status();
    }

    const OperatorResult status_tag = op_res.value();
    if (status_tag == OperatorResult::FINISHED) {
      // Stop pulling upstream once this final batch finishes flowing down,
      // while allowing downstream operators `> op_idx` to drain normally!
      *finished_cutoff = std::max(*finished_cutoff, op_idx + 1);
    }

    // Track downstream early termination separately from this operator's own
    // `FINISHED` signal: an upstream `FINISHED` (e.g., `PhysicalLimit` reaching
    // limit 0 after emitting its last slice) must NOT abort `HAVE_MORE_OUTPUT`
    // fan-out loops in downstream operators while draining that final batch.
    size_t downstream_cutoff = 0;

    // Critical Multi-Batch Invariant (Review Focus #4):
    // A selective operator (`PhysicalFilter`) or `LIMIT 0` can return with
    // `out_chunk.size() == 0`. Skip downstream operators and `sink_->Consume()`
    // for empty chunks.
    if (out_chunk.size() > 0) {
      if (Status st = PushThroughOperators(op_idx + 1, out_chunk, op_chunks,
                                           &downstream_cutoff);
          !st.ok()) {
        return st;
      }
    }

    if (downstream_cutoff > 0) {
      *finished_cutoff = std::max(*finished_cutoff, downstream_cutoff);
    }

    // Continue calling `Execute(same_input, &out_chunk)` ONLY while this
    // operator returned `HAVE_MORE_OUTPUT` and no downstream stage triggered
    // early termination (`downstream_cutoff == 0`).
    if (status_tag != OperatorResult::HAVE_MORE_OUTPUT ||
        downstream_cutoff > 0) {
      break;
    }
  }

  return Status::Ok();
}

namespace {

// Returns true iff any expression directly attached to `node` contains a
// nested `BoundSubqueryExpr` or a `VOLATILE` scalar function (`nextval`,
// `random`, `gen_random_uuid`, etc.), making the stage ineligible for
// multi-worker morsel parallelization.
bool PlanNodeHasUnsafeParallelExpr(const PhysicalPlanNode* node) noexcept {
  if (node == nullptr) {
    return false;
  }
  bool unsafe = false;
  ForEachPhysicalNodeExpr(
      *node,
      [&unsafe](const BoundExpr& expr) {
        if (unsafe) {
          return;
        }
        VisitBoundExpr(expr, [&unsafe](const BoundExpr& e) {
          if (unsafe) {
            return;
          }
          if (e.kind == BoundExprKind::SUBQUERY) {
            unsafe = true;
            return;
          }
          if (e.kind == BoundExprKind::SCALAR_FUNC) {
            const auto& sf = static_cast<const BoundScalarFuncExpr&>(e);
            if (sf.func != nullptr &&
                sf.func->volatility == FunctionVolatility::VOLATILE) {
              unsafe = true;
            }
          }
        });
      },
      /*include_epq_predicates=*/false);
  return unsafe;
}

// Clones an allow-listed streaming operator for worker-local execution.
std::unique_ptr<PhysicalOperator> CloneOperatorForWorker(
    const PhysicalOperator* op) {
  if (const auto* filter = dynamic_cast<const PhysicalFilter*>(op)) {
    return filter->CloneForWorker();
  }
  if (const auto* proj = dynamic_cast<const PhysicalProjection*>(op)) {
    return proj->CloneForWorker();
  }
  if (const auto* probe = dynamic_cast<const HashJoinProbeOp*>(op)) {
    return probe->CloneForWorker(/*local_build_matched=*/nullptr);
  }
  return nullptr;
}

// Creates a worker-local sink for an allow-listed blocking/result sink.
std::unique_ptr<PhysicalSink> CreateWorkerSinkFor(const PhysicalSink* sink) {
  if (const auto* agg = dynamic_cast<const HashAggSink*>(sink)) {
    return agg->CreateWorkerSink();
  }
  if (const auto* sort = dynamic_cast<const SortSink*>(sink)) {
    return sort->CreateWorkerSink();
  }
  if (const auto* topn = dynamic_cast<const TopNSink*>(sink)) {
    return topn->CreateWorkerSink();
  }
  if (const auto* dist = dynamic_cast<const DistinctSink*>(sink)) {
    return dist->CreateWorkerSink();
  }
  if (const auto* hjb = dynamic_cast<const HashJoinBuildSink*>(sink)) {
    return hjb->CreateWorkerSink();
  }
  if (const auto* hjp = dynamic_cast<const HashJoinProbeSink*>(sink)) {
    return hjp->CreateWorkerSink();
  }
  if (const auto* qrs = dynamic_cast<const QueryResultSink*>(sink)) {
    return qrs->CreateWorkerSink();
  }
  return nullptr;
}

// Combines worker-local sinks into the coordinator's global `sink`.
Status CombineWorkerSinksInto(
    PhysicalSink* sink,
    std::vector<std::unique_ptr<PhysicalSink>>* worker_sinks) {
  if (auto* agg = dynamic_cast<HashAggSink*>(sink)) {
    return agg->CombineWorkerSinks(worker_sinks);
  }
  if (auto* sort = dynamic_cast<SortSink*>(sink)) {
    return sort->CombineWorkerSinks(worker_sinks);
  }
  if (auto* topn = dynamic_cast<TopNSink*>(sink)) {
    return topn->CombineWorkerSinks(worker_sinks);
  }
  if (auto* dist = dynamic_cast<DistinctSink*>(sink)) {
    return dist->CombineWorkerSinks(worker_sinks);
  }
  if (auto* hjb = dynamic_cast<HashJoinBuildSink*>(sink)) {
    return hjb->CombineWorkerSinks(worker_sinks);
  }
  if (auto* hjp = dynamic_cast<HashJoinProbeSink*>(sink)) {
    return hjp->CombineWorkerSinks(worker_sinks);
  }
  if (auto* qrs = dynamic_cast<QueryResultSink*>(sink)) {
    return qrs->CombineWorkerSinks(worker_sinks);
  }
  return Status::Error(
      SqlState::INTERNAL_ERROR,
      "Pipeline::ExecuteParallel: unsupported sink in CombineWorkerSinksInto");
}

}  // namespace

bool Pipeline::CanParallelizePipeline() const noexcept {
  if (exec_ctx_ == nullptr || exec_ctx_->parallel_executor == nullptr ||
      exec_ctx_->max_parallel_workers <= 1) {
    return false;
  }
  if (ParallelExecutor::InParallelWorker()) {
    return false;
  }
  if (exec_ctx_->parallel_executor->max_concurrency() <= 1) {
    return false;
  }

  // Strict source allow-list: `PhysicalSeqScan` or materialized `CteScanSource`.
  const bool valid_source =
      (dynamic_cast<const PhysicalSeqScan*>(source_.get()) != nullptr) ||
      (dynamic_cast<const CteScanSource*>(source_.get()) != nullptr);
  if (!valid_source) {
    return false;
  }

  // Strict operator allow-list: `PhysicalFilter`, `PhysicalProjection`, and
  // in-memory `HashJoinProbeOp` (spilled Grace-Hash probe falls back cleanly to
  // sequential execution).
  for (const auto& op : operators_) {
    if (op == nullptr) {
      return false;
    }
    if (dynamic_cast<const PhysicalFilter*>(op.get()) != nullptr) {
      continue;
    }
    if (dynamic_cast<const PhysicalProjection*>(op.get()) != nullptr) {
      continue;
    }
    if (const auto* probe = dynamic_cast<const HashJoinProbeOp*>(op.get())) {
      if (probe->IsSpilled()) {
        return false;
      }
      continue;
    }
    return false;
  }

  // Strict sink allow-list: `HashAggSink` (without `DISTINCT` aggs),
  // `SortSink`, `TopNSink` (non-zero limit), `DistinctSink`,
  // `HashJoinBuildSink`, in-memory `HashJoinProbeSink`, or `QueryResultSink`.
  bool valid_sink = false;
  if (const auto* agg = dynamic_cast<const HashAggSink*>(sink_.get())) {
    valid_sink = !agg->HasDistinctAgg();
  } else if (dynamic_cast<const SortSink*>(sink_.get()) != nullptr) {
    valid_sink = true;
  } else if (const auto* topn = dynamic_cast<const TopNSink*>(sink_.get())) {
    valid_sink = !topn->IsZeroLimit();
  } else if (dynamic_cast<const DistinctSink*>(sink_.get()) != nullptr) {
    valid_sink = true;
  } else if (dynamic_cast<const HashJoinBuildSink*>(sink_.get()) != nullptr) {
    valid_sink = true;
  } else if (const auto* hjp =
                 dynamic_cast<const HashJoinProbeSink*>(sink_.get())) {
    valid_sink = !hjp->IsSpilled();
  } else if (dynamic_cast<const QueryResultSink*>(sink_.get()) != nullptr) {
    valid_sink = true;
  }
  if (!valid_sink) {
    return false;
  }

  // Reject any stage whose expressions contain nested subqueries or `VOLATILE`
  // functions so side effects, sequence increments, and outer-context accesses
  // execute strictly sequentially.
  if (PlanNodeHasUnsafeParallelExpr(source_plan_node_) ||
      PlanNodeHasUnsafeParallelExpr(sink_plan_node_)) {
    return false;
  }
  for (const PhysicalPlanNode* op_node : op_plan_nodes_) {
    if (PlanNodeHasUnsafeParallelExpr(op_node)) {
      return false;
    }
  }

  return true;
}

Status Pipeline::ExecuteParallel(uint32_t num_workers) {
  auto* seq_scan = dynamic_cast<PhysicalSeqScan*>(source_.get());
  auto* cte_scan = dynamic_cast<CteScanSource*>(source_.get());

  std::shared_ptr<SeqScanGlobalState> seq_global;
  std::shared_ptr<CteScanGlobalState> cte_global;

  // Always close shared global scan resources (`shared_iter` / `spill_reader`)
  // deterministically before `CombineWorkerSinks()` / `Finalize()` or on error.
  struct GlobalScanCloseGuard {
    std::shared_ptr<SeqScanGlobalState>* seq;
    std::shared_ptr<CteScanGlobalState>* cte;
    ~GlobalScanCloseGuard() noexcept {
      if (seq != nullptr && *seq != nullptr) {
        (*seq)->Close();
      }
      if (cte != nullptr && *cte != nullptr) {
        (*cte)->Close();
      }
    }
  } global_close_guard{&seq_global, &cte_global};

  uint32_t effective_workers = num_workers;

  if (seq_scan != nullptr) {
    auto gs_res = seq_scan->CreateGlobalState(num_workers);
    if (!gs_res.ok()) {
      return gs_res.status();
    }
    seq_global = std::move(gs_res.value());

    // Instant Runtime Filter empty/all-NULL short-circuit: skip spawning worker
    // pipelines and go straight to `Finalize()` so empty-table aggregates
    // (`COUNT(*) -> 0`) still produce their required default row.
    if (seq_global->short_circuited) {
      seq_global->Close();
      for (auto& op : operators_) {
        if (op != nullptr) {
          op->Close();
        }
      }
      source_->Close();
      if (telemetry_ != nullptr && sink_plan_node_ != nullptr) {
        const auto t0 = std::chrono::steady_clock::now();
        Status fin_st = sink_->Finalize();
        const auto t1 = std::chrono::steady_clock::now();
        const double ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        telemetry_->AddStats(sink_plan_node_, /*rows=*/0, ms);
        return fin_st;
      }
      return sink_->Finalize();
    }

    if (seq_global->use_range_morsels && !seq_global->key_ranges.empty()) {
      effective_workers = std::min<uint32_t>(
          effective_workers,
          static_cast<uint32_t>(seq_global->key_ranges.size()));
    }
  } else if (cte_scan != nullptr) {
    auto gs_res = cte_scan->CreateGlobalState();
    if (!gs_res.ok()) {
      return gs_res.status();
    }
    cte_global = std::move(gs_res.value());
  } else {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Pipeline::ExecuteParallel: unsupported parallel source");
  }

  effective_workers = std::max<uint32_t>(1, effective_workers);

  struct WorkerStage {
    std::unique_ptr<PhysicalSource> source;
    std::vector<std::unique_ptr<PhysicalOperator>> ops;
  };

  std::vector<WorkerStage> worker_stages(effective_workers);
  std::vector<std::unique_ptr<PhysicalSink>> worker_sinks(effective_workers);

  for (uint32_t wid = 0; wid < effective_workers; ++wid) {
    if (seq_scan != nullptr) {
      worker_stages[wid].source = seq_scan->CreateWorkerSource(seq_global);
    } else {
      worker_stages[wid].source = cte_scan->CreateWorkerSource(cte_global);
    }
    worker_stages[wid].ops.reserve(operators_.size());
    for (const auto& op : operators_) {
      auto cloned = CloneOperatorForWorker(op.get());
      if (cloned == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Pipeline::ExecuteParallel: failed to clone worker operator");
      }
      worker_stages[wid].ops.push_back(std::move(cloned));
    }
    worker_sinks[wid] = CreateWorkerSinkFor(sink_.get());
    if (worker_sinks[wid] == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Pipeline::ExecuteParallel: failed to create worker sink");
    }
  }

  const bool track_telemetry = (telemetry_ != nullptr);
  const ExecContext* ctx = exec_ctx_;

  auto worker_fn = [&](uint32_t wid) -> Status {
    WorkerStage& stage = worker_stages[wid];
    PhysicalSink* local_sink = worker_sinks[wid].get();

    uint64_t local_src_rows = 0;
    double local_src_ms = 0.0;
    std::vector<uint64_t> local_op_rows(stage.ops.size(), 0);
    std::vector<double> local_op_ms(stage.ops.size(), 0.0);
    double local_sink_ms = 0.0;

    // Close worker operators/source and flush worker-local telemetry ONCE on
    // exit (eliminating per-batch mutex contention across worker threads).
    struct WorkerCleanupGuard {
      WorkerStage* stg;
      bool record_tel;
      detail::PipelineTelemetryTable* tel;
      const PhysicalPlanNode* src_node;
      const std::vector<const PhysicalPlanNode*>* op_nodes;
      const PhysicalPlanNode* sink_node;
      uint64_t* src_rows;
      double* src_ms;
      std::vector<uint64_t>* op_rows;
      std::vector<double>* op_ms;
      double* sink_ms;

      ~WorkerCleanupGuard() noexcept {
        for (auto& op : stg->ops) {
          if (op != nullptr) {
            op->Close();
          }
        }
        if (stg->source != nullptr) {
          stg->source->Close();
        }
        if (record_tel && tel != nullptr) {
          if (src_node != nullptr && (*src_rows > 0 || *src_ms > 0.0)) {
            tel->AddStats(src_node, *src_rows, *src_ms);
          }
          for (size_t i = 0; i < op_rows->size(); ++i) {
            const PhysicalPlanNode* on =
                (i < op_nodes->size()) ? (*op_nodes)[i] : nullptr;
            if (on != nullptr && ((*op_rows)[i] > 0 || (*op_ms)[i] > 0.0)) {
              tel->AddStats(on, (*op_rows)[i], (*op_ms)[i]);
            }
          }
          if (sink_node != nullptr && *sink_ms > 0.0) {
            tel->AddStats(sink_node, /*rows=*/0, *sink_ms);
          }
        }
      }
    } worker_guard{&stage,        track_telemetry, telemetry_,
                   source_plan_node_, &op_plan_nodes_, sink_plan_node_,
                   &local_src_rows, &local_src_ms, &local_op_rows,
                   &local_op_ms,  &local_sink_ms};

    DataChunk source_chunk;
    source_chunk.Initialize(stage.source->OutputTypes(), kStandardVectorSize);

    std::vector<DataChunk> op_chunks(stage.ops.size());
    for (size_t i = 0; i < stage.ops.size(); ++i) {
      op_chunks[i].Initialize(stage.ops[i]->OutputTypes(), kStandardVectorSize);
    }

    auto push_ops = [&](auto&& self, size_t op_idx, const DataChunk& input,
                        size_t* finished_cutoff) -> Status {
      if (op_idx == stage.ops.size()) {
        if (input.size() == 0) {
          return Status::Ok();
        }
        Result<SinkResult> sink_res = SinkResult::NEED_MORE_INPUT;
        if (track_telemetry && sink_plan_node_ != nullptr) {
          const auto t0 = std::chrono::steady_clock::now();
          sink_res = local_sink->Consume(input);
          const auto t1 = std::chrono::steady_clock::now();
          local_sink_ms +=
              std::chrono::duration<double, std::milli>(t1 - t0).count();
        } else {
          sink_res = local_sink->Consume(input);
        }
        if (!sink_res.ok()) {
          return sink_res.status();
        }
        if (sink_res.value() == SinkResult::FINISHED) {
          *finished_cutoff = std::max(*finished_cutoff, stage.ops.size() + 1);
        }
        return Status::Ok();
      }

      while (true) {
        if (ctx != nullptr) {
          if (Status st = ctx->CheckCancelled(); !st.ok()) {
            return st;
          }
        }

        for (size_t j = op_chunks.size(); j-- > op_idx;) {
          op_chunks[j].Reset();
        }

        DataChunk& out_chunk = op_chunks[op_idx];
        Result<OperatorResult> op_res = OperatorResult::NEED_MORE_INPUT;
        if (track_telemetry && op_idx < op_plan_nodes_.size() &&
            op_plan_nodes_[op_idx] != nullptr) {
          const auto t0 = std::chrono::steady_clock::now();
          op_res = stage.ops[op_idx]->Execute(input, &out_chunk);
          const auto t1 = std::chrono::steady_clock::now();
          local_op_ms[op_idx] +=
              std::chrono::duration<double, std::milli>(t1 - t0).count();
          if (op_res.ok()) {
            local_op_rows[op_idx] += static_cast<uint64_t>(out_chunk.size());
          }
        } else {
          op_res = stage.ops[op_idx]->Execute(input, &out_chunk);
        }

        if (!op_res.ok()) {
          return op_res.status();
        }

        const OperatorResult status_tag = op_res.value();
        if (status_tag == OperatorResult::FINISHED) {
          *finished_cutoff = std::max(*finished_cutoff, op_idx + 1);
        }

        size_t downstream_cutoff = 0;
        if (out_chunk.size() > 0) {
          if (Status st =
                  self(self, op_idx + 1, out_chunk, &downstream_cutoff);
              !st.ok()) {
            return st;
          }
        }

        if (downstream_cutoff > 0) {
          *finished_cutoff = std::max(*finished_cutoff, downstream_cutoff);
        }

        if (status_tag != OperatorResult::HAVE_MORE_OUTPUT ||
            downstream_cutoff > 0) {
          break;
        }
      }

      return Status::Ok();
    };

    while (true) {
      if (ctx != nullptr) {
        if (Status st = ctx->CheckCancelled(); !st.ok()) {
          return st;
        }
      }

      for (size_t i = op_chunks.size(); i-- > 0;) {
        op_chunks[i].Reset();
      }
      source_chunk.Reset();

      Result<SourceResult> src_res = SourceResult::FINISHED;
      if (track_telemetry && source_plan_node_ != nullptr) {
        const auto t0 = std::chrono::steady_clock::now();
        src_res = stage.source->GetData(&source_chunk);
        const auto t1 = std::chrono::steady_clock::now();
        local_src_ms +=
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (src_res.ok()) {
          local_src_rows += static_cast<uint64_t>(source_chunk.size());
        }
      } else {
        src_res = stage.source->GetData(&source_chunk);
      }

      if (!src_res.ok()) {
        return src_res.status();
      }

      const bool source_finished = (src_res.value() == SourceResult::FINISHED);
      if (source_chunk.size() == 0) {
        if (source_finished) {
          break;
        }
        continue;
      }

      size_t finished_cutoff = 0;
      if (Status st = push_ops(push_ops, 0, source_chunk, &finished_cutoff);
          !st.ok()) {
        return st;
      }

      if (finished_cutoff > 0 || source_finished) {
        break;
      }
    }

    return Status::Ok();
  };

  Status par_st = exec_ctx_->parallel_executor->RunParallel(
      effective_workers, exec_ctx_, worker_fn);

  // Release shared scan iterators/readers and original pipeline operators
  // (`HashJoinProbeOp` with `owns_shared_cleanup_ == true`) NOW, strictly after
  // all workers have unwound and BEFORE `CombineWorkerSinks` / `Finalize` (C4).
  if (seq_global != nullptr) {
    seq_global->Close();
  }
  if (cte_global != nullptr) {
    cte_global->Close();
  }
  worker_stages.clear();
  for (auto& op : operators_) {
    if (op != nullptr) {
      op->Close();
    }
  }
  if (source_ != nullptr) {
    source_->Close();
  }

  if (!par_st.ok()) {
    // Destroying `worker_sinks` invokes every worker state destructor/Cleanup
    // and unlinks all worker `.spill` files cleanly.
    worker_sinks.clear();
    return par_st;
  }

  // Record parallelism telemetry on all participating plan nodes.
  if (telemetry_ != nullptr) {
    telemetry_->RecordWorkersUsed(source_plan_node_, effective_workers);
    for (const PhysicalPlanNode* op_node : op_plan_nodes_) {
      telemetry_->RecordWorkersUsed(op_node, effective_workers);
    }
    telemetry_->RecordWorkersUsed(sink_plan_node_, effective_workers);
  }

  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      worker_sinks.clear();
      return st;
    }
  }

  // Merge all worker-local sinks into the global coordinator sink, release
  // worker memory eagerly, then finalize the global sink once.
  if (telemetry_ != nullptr && sink_plan_node_ != nullptr) {
    const auto t0 = std::chrono::steady_clock::now();
    Status comb_st = CombineWorkerSinksInto(sink_.get(), &worker_sinks);
    worker_sinks.clear();
    if (!comb_st.ok()) {
      const auto t1 = std::chrono::steady_clock::now();
      telemetry_->AddStats(
          sink_plan_node_, /*rows=*/0,
          std::chrono::duration<double, std::milli>(t1 - t0).count());
      return comb_st;
    }
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    Status fin_st = sink_->Finalize();
    const auto t1 = std::chrono::steady_clock::now();
    telemetry_->AddStats(
        sink_plan_node_, /*rows=*/0,
        std::chrono::duration<double, std::milli>(t1 - t0).count());
    return fin_st;
  }

  if (Status comb_st = CombineWorkerSinksInto(sink_.get(), &worker_sinks);
      !comb_st.ok()) {
    worker_sinks.clear();
    return comb_st;
  }
  worker_sinks.clear();

  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      return st;
    }
  }

  return sink_->Finalize();
}

Status Pipeline::Execute() {
  if (stream_.initialized) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Pipeline::Execute cannot be called after PullNextChunk()");
  }
  if (execute_called_) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Pipeline::Execute called more than once");
  }
  execute_called_ = true;

  if (source_ == nullptr || sink_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Pipeline::Execute called with null source or sink");
  }

  // Always release any active source AND streaming-operator `TxnIterator`s
  // (e.g., `IndexNestedLoopProbeOp`) before returning — whether on normal
  // exhaustion, early `LIMIT` termination, or runtime error — so no iterator
  // outlives the pipeline into `Transaction::CommitStatement()`.
  struct PipelineCloseGuard {
    PhysicalSource* src;
    std::vector<std::unique_ptr<PhysicalOperator>>* ops;
    ~PipelineCloseGuard() noexcept {
      if (ops != nullptr) {
        for (auto& op : *ops) {
          if (op != nullptr) {
            op->Close();
          }
        }
      }
      if (src != nullptr) {
        src->Close();
      }
    }
  } pipeline_close_guard{source_.get(), &operators_};

  // Morsel-driven parallel execution fast path when enabled by session GUC and
  // all stages satisfy the strict allow-list + expression safety checks.
  if (CanParallelizePipeline()) {
    const uint32_t num_workers = std::min<uint32_t>(
        exec_ctx_->max_parallel_workers,
        exec_ctx_->parallel_executor->max_concurrency());
    if (num_workers > 1) {
      return ExecuteParallel(num_workers);
    }
  }

  // Allocate one reusable DataChunk for the source and one per streaming
  // operator, matching each stage's exact OutputTypes() schema so downstream
  // type changes (e.g., Filter -> Projection) never corrupt `source_chunk`.
  DataChunk source_chunk;
  source_chunk.Initialize(source_->OutputTypes(), kStandardVectorSize);

  std::vector<DataChunk> op_chunks(operators_.size());
  for (size_t i = 0; i < operators_.size(); ++i) {
    if (operators_[i] == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Pipeline::Execute encountered null operator");
    }
    op_chunks[i].Initialize(operators_[i]->OutputTypes(), kStandardVectorSize);
  }

  size_t drain_start_idx = 0;

  while (true) {
    // Check cooperative cancellation / statement deadline once per source batch
    // before resetting buffers and pulling up to 1024 rows from `source_`.
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    // Drop downstream shared references in reverse order before resetting
    // `source_chunk` to keep `buffer_.use_count() == 1` and avoid CoW clones.
    for (size_t i = op_chunks.size(); i-- > 0;) {
      op_chunks[i].Reset();
    }
    source_chunk.Reset();

    Result<SourceResult> src_res = SourceResult::FINISHED;
    if (telemetry_ != nullptr && source_plan_node_ != nullptr) {
      const auto t0 = std::chrono::steady_clock::now();
      src_res = source_->GetData(&source_chunk);
      const auto t1 = std::chrono::steady_clock::now();
      const double ms =
          std::chrono::duration<double, std::milli>(t1 - t0).count();
      const uint64_t rows =
          src_res.ok() ? static_cast<uint64_t>(source_chunk.size()) : 0;
      telemetry_->AddStats(source_plan_node_, rows, ms);
    } else {
      src_res = source_->GetData(&source_chunk);
    }

    if (!src_res.ok()) {
      return src_res.status();
    }

    const bool source_finished = (src_res.value() == SourceResult::FINISHED);
    if (source_chunk.size() == 0) {
      if (source_finished) {
        break;
      }
      continue;
    }

    size_t finished_cutoff = 0;
    if (Status st = PushThroughOperators(/*op_idx=*/0, source_chunk, &op_chunks,
                                         &finished_cutoff);
        !st.ok()) {
      return st;
    }

    if (finished_cutoff > 0) {
      drain_start_idx = std::max(drain_start_idx, finished_cutoff);
      break;
    }

    if (source_finished) {
      break;
    }
  }

  // Drain any post-EOF buffered operators (e.g., spilled Grace Hash Joins)
  // downstream of the early-termination cutoff `drain_start_idx`. Operators
  // before `drain_start_idx` (e.g., upstream of a satisfied `PhysicalLimit`)
  // are skipped cleanly, while operators downstream of `PhysicalLimit` still
  // emit all rows they buffered from the limited stream.
  for (size_t op_idx = drain_start_idx; op_idx < operators_.size(); ++op_idx) {
    while (true) {
      if (exec_ctx_ != nullptr) {
        if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
          return st;
        }
      }

      // Reset downstream chunks in reverse order before reusing
      // `op_chunks[op_idx]` so zero-copy `Reference` handles drop refcounts
      // back to 1 (avoiding CoW clones in `Drain`).
      for (size_t j = op_chunks.size(); j-- > op_idx;) {
        op_chunks[j].Reset();
      }

      DataChunk& out_chunk = op_chunks[op_idx];
      const PhysicalPlanNode* op_node =
          (op_idx < op_plan_nodes_.size()) ? op_plan_nodes_[op_idx] : nullptr;

      Result<OperatorResult> drain_res = OperatorResult::FINISHED;
      if (telemetry_ != nullptr && op_node != nullptr) {
        const auto t0 = std::chrono::steady_clock::now();
        drain_res = operators_[op_idx]->Drain(&out_chunk);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        const uint64_t rows =
            drain_res.ok() ? static_cast<uint64_t>(out_chunk.size()) : 0;
        telemetry_->AddStats(op_node, rows, ms);
      } else {
        drain_res = operators_[op_idx]->Drain(&out_chunk);
      }

      if (!drain_res.ok()) {
        return drain_res.status();
      }

      const OperatorResult status_tag = drain_res.value();
      size_t downstream_cutoff = 0;
      if (out_chunk.size() > 0) {
        if (Status st = PushThroughOperators(op_idx + 1, out_chunk, &op_chunks,
                                             &downstream_cutoff);
            !st.ok()) {
          return st;
        }
      }

      if (downstream_cutoff > 0) {
        drain_start_idx = std::max(drain_start_idx, downstream_cutoff);
        if (drain_start_idx > op_idx) {
          break;
        }
      }

      if (status_tag != OperatorResult::HAVE_MORE_OUTPUT) {
        break;
      }
    }

    if (drain_start_idx > op_idx + 1) {
      op_idx = drain_start_idx - 1;
    }
  }

  // Check cooperative cancellation before blocking sink finalization (e.g.
  // `SortSink::Finalize` / `HashAggSink::Finalize` / `PhysicalUpdate::Finalize`).
  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      return st;
    }
  }

  if (telemetry_ != nullptr && sink_plan_node_ != nullptr) {
    const auto t0 = std::chrono::steady_clock::now();
    Status fin_st = sink_->Finalize();
    const auto t1 = std::chrono::steady_clock::now();
    const double ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    telemetry_->AddStats(sink_plan_node_, /*rows=*/0, ms);
    return fin_st;
  }

  return sink_->Finalize();
}

Result<SourceResult> Pipeline::PullNextChunk(DataChunk* out_chunk) {
  if (out_chunk == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Pipeline::PullNextChunk called with null out_chunk");
  }

  // Drop any caller-held zero-copy references immediately without triggering
  // throwaway CoW `VectorBuffer` reallocations in `Vector::Reset()`.
  out_chunk->Clear();

  if (execute_called_) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Pipeline::PullNextChunk cannot be called after Execute()");
  }

  if (stream_.finished) {
    CloseStream();
    return SourceResult::FINISHED;
  }

  if (!stream_.initialized) {
    if (source_ == nullptr) {
      CloseStream();
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Pipeline::PullNextChunk called with null source");
    }

    stream_.source_chunk.Initialize(source_->OutputTypes(),
                                    kStandardVectorSize);
    stream_.op_chunks.resize(operators_.size());
    for (size_t i = 0; i < operators_.size(); ++i) {
      if (operators_[i] == nullptr) {
        CloseStream();
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Pipeline::PullNextChunk encountered null operator");
      }
      stream_.op_chunks[i].Initialize(operators_[i]->OutputTypes(),
                                      kStandardVectorSize);
    }

    stream_.op_has_more.assign(operators_.size(), 0);
    stream_.op_finished.assign(operators_.size(), 0);
    stream_.initialized = true;
  }

  while (true) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        CloseStream();
        return st;
      }
    }

    // Resume from the deepest operator that still holds pending
    // `HAVE_MORE_OUTPUT` fan-out rows for its current input chunk.
    std::optional<size_t> resume_idx;
    for (size_t i = operators_.size(); i-- > 0;) {
      if (stream_.op_has_more[i] != 0) {
        resume_idx = i;
        break;
      }
    }

    size_t start_op = 0;
    if (resume_idx.has_value()) {
      start_op = *resume_idx;
    } else {
      bool any_op_finished = false;
      for (uint8_t flag : stream_.op_finished) {
        if (flag != 0) {
          any_op_finished = true;
          break;
        }
      }
      if (stream_.source_exhausted || any_op_finished) {
        // Upstream source exhausted or an upstream operator finished early
        // (e.g., `PhysicalLimit`): drain any post-EOF operators strictly at or
        // after `stream_.drain_op_idx`.
        if (stream_.drain_op_idx >= operators_.size()) {
          CloseStream();
          return SourceResult::FINISHED;
        }

        const size_t cur_drain = stream_.drain_op_idx;
        for (size_t m = stream_.op_chunks.size(); m-- > cur_drain;) {
          stream_.op_chunks[m].Reset();
        }

        DataChunk& drain_out = stream_.op_chunks[cur_drain];
        const PhysicalPlanNode* op_node =
            (cur_drain < op_plan_nodes_.size()) ? op_plan_nodes_[cur_drain]
                                                : nullptr;

        Result<OperatorResult> drain_res = OperatorResult::FINISHED;
        if (telemetry_ != nullptr && op_node != nullptr) {
          const auto t0 = std::chrono::steady_clock::now();
          drain_res = operators_[cur_drain]->Drain(&drain_out);
          const auto t1 = std::chrono::steady_clock::now();
          const double ms =
              std::chrono::duration<double, std::milli>(t1 - t0).count();
          const uint64_t rows =
              drain_res.ok() ? static_cast<uint64_t>(drain_out.size()) : 0;
          telemetry_->AddStats(op_node, rows, ms);
        } else {
          drain_res = operators_[cur_drain]->Drain(&drain_out);
        }

        if (!drain_res.ok()) {
          CloseStream();
          return drain_res.status();
        }

        if (drain_res.value() != OperatorResult::HAVE_MORE_OUTPUT) {
          ++stream_.drain_op_idx;
        }

        if (drain_out.size() == 0) {
          continue;
        }

        // If the draining operator is itself the terminal operator in this
        // pipeline, emit its chunk directly without entering the forwarding loop.
        if (cur_drain + 1 == operators_.size()) {
          out_chunk->Reference(drain_out);
          return SourceResult::HAVE_MORE_OUTPUT;
        }

        start_op = cur_drain + 1;
      } else {
        // Drop downstream shared references in reverse order before resetting
        // `source_chunk` to keep `buffer_.use_count() == 1` and avoid CoW clones.
        for (size_t i = stream_.op_chunks.size(); i-- > 0;) {
          stream_.op_chunks[i].Reset();
        }
        stream_.source_chunk.Reset();

        Result<SourceResult> src_res = SourceResult::FINISHED;
        if (telemetry_ != nullptr && source_plan_node_ != nullptr) {
          const auto t0 = std::chrono::steady_clock::now();
          src_res = source_->GetData(&stream_.source_chunk);
          const auto t1 = std::chrono::steady_clock::now();
          const double ms =
              std::chrono::duration<double, std::milli>(t1 - t0).count();
          const uint64_t rows =
              src_res.ok() ? static_cast<uint64_t>(stream_.source_chunk.size())
                           : 0;
          telemetry_->AddStats(source_plan_node_, rows, ms);
        } else {
          src_res = source_->GetData(&stream_.source_chunk);
        }

        if (!src_res.ok()) {
          CloseStream();
          return src_res.status();
        }

        if (src_res.value() == SourceResult::FINISHED) {
          stream_.source_exhausted = true;
        }

        if (stream_.source_chunk.size() == 0) {
          // On `source_exhausted` with 0 rows, loop around into the drain phase
          // so post-EOF operators (e.g., spilled Grace Hash Join) emit cleanly.
          continue;
        }

        if (operators_.empty()) {
          out_chunk->Reference(stream_.source_chunk);
          return SourceResult::HAVE_MORE_OUTPUT;
        }

        start_op = 0;
      }
    }

    // Push the active batch forward through `operators_[start_op .. k - 1]`.
    for (size_t j = start_op; j < operators_.size(); ++j) {
      if (exec_ctx_ != nullptr) {
        if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
          CloseStream();
          return st;
        }
      }

      for (size_t m = stream_.op_chunks.size(); m-- > j;) {
        stream_.op_chunks[m].Reset();
      }

      const DataChunk& input =
          (j == 0) ? stream_.source_chunk : stream_.op_chunks[j - 1];
      DataChunk& stage_out = stream_.op_chunks[j];
      const PhysicalPlanNode* op_node =
          (j < op_plan_nodes_.size()) ? op_plan_nodes_[j] : nullptr;

      Result<OperatorResult> op_res = OperatorResult::NEED_MORE_INPUT;
      if (telemetry_ != nullptr && op_node != nullptr) {
        const auto t0 = std::chrono::steady_clock::now();
        op_res = operators_[j]->Execute(input, &stage_out);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        const uint64_t rows =
            op_res.ok() ? static_cast<uint64_t>(stage_out.size()) : 0;
        telemetry_->AddStats(op_node, rows, ms);
      } else {
        op_res = operators_[j]->Execute(input, &stage_out);
      }

      if (!op_res.ok()) {
        CloseStream();
        return op_res.status();
      }

      const OperatorResult tag = op_res.value();
      stream_.op_has_more[j] =
          (tag == OperatorResult::HAVE_MORE_OUTPUT) ? 1u : 0u;

      if (tag == OperatorResult::FINISHED) {
        stream_.op_finished[j] = 1u;
        // Stop pulling or draining upstream stages once a downstream operator
        // (e.g., `PhysicalLimit`) signals completion, while still allowing
        // downstream stages `m > j` to process emitted rows and drain.
        for (size_t m = 0; m < j; ++m) {
          stream_.op_has_more[m] = 0u;
        }
        stream_.drain_op_idx = std::max(stream_.drain_op_idx, j + 1);
      }

      // Skip downstream stages when an operator filters out 100% of a batch.
      if (stage_out.size() == 0) {
        break;
      }

      if (j + 1 == operators_.size()) {
        out_chunk->Reference(stage_out);
        return SourceResult::HAVE_MORE_OUTPUT;
      }
    }
  }
}

// =============================================================================
// PipelineExecutor
// =============================================================================

PipelineExecutor::PipelineExecutor(
    std::vector<std::unique_ptr<Pipeline>> pipelines,
    std::unique_ptr<detail::PipelineTelemetryTable> owned_telemetry,
    detail::PipelineTelemetryTable* active_telemetry,
    std::shared_ptr<ExecContext> exec_ctx, PhysicalPlanKind root_kind,
    const PhysicalPlanNode* root_plan_node, QueryResultSink* result_sink,
    PhysicalInsert* insert_sink, PhysicalUpdate* update_sink,
    PhysicalDelete* delete_sink,
    std::shared_ptr<DmlReturningState> dml_returning_state)
    : telemetry_(std::move(owned_telemetry)),
      active_telemetry_(active_telemetry),
      exec_ctx_(std::move(exec_ctx)),
      pipelines_(std::move(pipelines)),
      root_kind_(root_kind),
      root_plan_node_(root_plan_node),
      result_sink_(result_sink),
      insert_sink_(insert_sink),
      update_sink_(update_sink),
      delete_sink_(delete_sink),
      dml_returning_state_(std::move(dml_returning_state)) {}

Status PipelineExecutor::Execute() {
  if (executed_ || dependencies_executed_) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PipelineExecutor::Execute called more than once or "
                         "after streaming began");
  }
  executed_ = true;

  for (const auto& pipeline : pipelines_) {
    if (pipeline == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "PipelineExecutor encountered null pipeline");
    }
    // Check cooperative cancellation between topological pipeline stages so
    // an already-cancelled query never starts the next dependency or root stage.
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    if (Status st = pipeline->Execute(); !st.ok()) {
      return st;
    }
  }

  if (active_telemetry_ != nullptr && root_plan_node_ != nullptr &&
      (root_kind_ == PhysicalPlanKind::INSERT ||
       root_kind_ == PhysicalPlanKind::UPDATE ||
       root_kind_ == PhysicalPlanKind::DELETE)) {
    active_telemetry_->AddStats(root_plan_node_, rows_affected(), 0.0);
  }

  return Status::Ok();
}

Status PipelineExecutor::ExecuteDependencies() {
  if (executed_) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PipelineExecutor::ExecuteDependencies called after Execute()");
  }
  if (!IsStreamable()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PipelineExecutor::ExecuteDependencies called on non-streamable plan");
  }
  if (dependencies_executed_) {
    return Status::Ok();
  }

  const size_t dep_count = pipelines_.size() - 1;
  for (size_t i = 0; i < dep_count; ++i) {
    if (pipelines_[i] == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PipelineExecutor encountered null dependency pipeline");
    }
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    if (Status st = pipelines_[i]->Execute(); !st.ok()) {
      return st;
    }
  }

  dependencies_executed_ = true;
  return Status::Ok();
}

Result<SourceResult> PipelineExecutor::PullNextChunk(DataChunk* out_chunk) {
  if (executed_) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PipelineExecutor::PullNextChunk called after Execute()");
  }
  if (!IsStreamable()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PipelineExecutor::PullNextChunk called on non-streamable plan");
  }
  if (!dependencies_executed_) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PipelineExecutor::PullNextChunk called before ExecuteDependencies()");
  }

  Pipeline* root = pipelines_.back().get();
  if (root == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PipelineExecutor encountered null root pipeline");
  }
  return root->PullNextChunk(out_chunk);
}

void PipelineExecutor::CloseStream() noexcept {
  if (!pipelines_.empty() && pipelines_.back() != nullptr) {
    pipelines_.back()->CloseStream();
  }
}

std::vector<std::vector<Value>> PipelineExecutor::TakeResultRows() {
  if (result_sink_ == nullptr) {
    return {};
  }
  return result_sink_->TakeRows();
}

const std::vector<std::vector<Value>>& PipelineExecutor::result_rows()
    const noexcept {
  static const std::vector<std::vector<Value>> kEmptyRows;
  if (result_sink_ == nullptr) {
    return kEmptyRows;
  }
  return result_sink_->rows();
}

uint64_t PipelineExecutor::rows_affected() const noexcept {
  if (insert_sink_ != nullptr) {
    return insert_sink_->rows_inserted();
  }
  if (update_sink_ != nullptr) {
    return update_sink_->rows_updated();
  }
  if (delete_sink_ != nullptr) {
    return delete_sink_->rows_deleted();
  }
  if (dml_returning_state_ != nullptr) {
    return dml_returning_state_->rows_affected;
  }
  return 0;
}

const std::vector<OperatorTelemetry>& PipelineExecutor::telemetry()
    const noexcept {
  static const std::vector<OperatorTelemetry> kEmptyTelemetry;
  if (active_telemetry_ == nullptr) {
    return kEmptyTelemetry;
  }
  return active_telemetry_->records;
}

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

  pipelines.push_back(std::make_unique<Pipeline>(
      std::move(root.source), std::move(root.ops), std::move(root.sink),
      root.source_plan, std::move(root.op_plans), root.sink_plan,
      active_telemetry, effective_ctx.get()));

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

}  // namespace rocksql
