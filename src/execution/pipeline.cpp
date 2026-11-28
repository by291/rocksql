// =============================================================================
// execution/pipeline.cpp — Multi-Pipeline DAG Execution, Telemetry & Builders
// =============================================================================

#include "execution/pipeline.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "storage/key_codec.hpp"

namespace rocksql {

SubqueryExecCache::SubqueryExecCache() = default;
SubqueryExecCache::~SubqueryExecCache() = default;

namespace {

// Materializes a shared effective `ExecContext` carrying `txn`, `catalog`,
// inherited `params` / `outer_rows`, and a statement-scoped `SubqueryExecCache`.
// Reuses the caller's `subquery_cache` when already present so nested
// correlated subqueries share one compiled-plan and uncorrelated-result cache.
std::shared_ptr<ExecContext> MakeEffectiveExecContext(
    Transaction* txn, Catalog* catalog, const ExecContext* caller_ctx) {
  auto effective = std::make_shared<ExecContext>();
  if (caller_ctx != nullptr) {
    effective->params = caller_ctx->params;
    effective->outer_rows = caller_ctx->outer_rows;
    effective->subquery_cache = caller_ctx->subquery_cache;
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
  return effective;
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

// Pre-registers every node in `plan` in top-down pre-order when telemetry is
// enabled so even zero-row short-circuited stages (`empty table`, `LIMIT 0`)
// receive an explicit `(actual rows=0 time=0.00ms)` entry in `EXPLAIN ANALYZE`.
void RegisterPlanTelemetry(const PhysicalPlanNode& node,
                           detail::PipelineTelemetryTable* telemetry) {
  if (telemetry == nullptr) {
    return;
  }
  telemetry->Register(&node);
  for (const auto& child : node.children) {
    if (child != nullptr) {
      RegisterPlanTelemetry(*child, telemetry);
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
    const PhysicalPlanNode& node, const Transaction* txn, bool allow_m3,
    const ExecContext* exec_ctx, detail::PipelineTelemetryTable* telemetry,
    std::vector<std::unique_ptr<Pipeline>>* pipelines,
    std::unique_ptr<PhysicalSource>* out_source,
    const PhysicalPlanNode** out_source_plan,
    std::vector<std::unique_ptr<PhysicalOperator>>* out_operators,
    std::vector<const PhysicalPlanNode*>* out_op_plans) {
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
        child_src_plan, std::move(c_op_plans), &node, telemetry));
    *out_source = std::move(source);
    record_source_plan(&node);
  };

  switch (node.kind) {
    case PhysicalPlanKind::SEQ_SCAN: {
      const auto& scan = static_cast<const PhysicalSeqScanNode&>(node);
      *out_source = std::make_unique<PhysicalSeqScan>(
          scan.table, scan.projected_col_indices, txn);
      record_source_plan(&node);
      return Status::Ok();
    }

    case PhysicalPlanKind::VIRTUAL_SCAN: {
      const auto& scan = static_cast<const PhysicalVirtualScanNode&>(node);
      *out_source = std::make_unique<PhysicalVirtualScan>(
          scan.virtual_kind, scan.projected_col_indices,
          exec_ctx != nullptr ? exec_ctx->catalog : nullptr);
      record_source_plan(&node);
      return Status::Ok();
    }

    case PhysicalPlanKind::INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalIndexScanNode&>(node);
      *out_source = std::make_unique<PhysicalIndexScan>(
          scan.table, scan.spec, scan.projected_col_indices, txn);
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
          tf.func_name, CloneBoundExprs(tf.args), ExtractSchemaTypes(tf.schema),
          exec_ctx);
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
            c_src_plan, std::move(c_op_plans), &node, telemetry));
      }

      *out_source =
          std::make_unique<UnionSource>(std::move(state), std::move(out_types));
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
              out_source, out_source_plan, out_operators, out_op_plans);
          !st.ok()) {
        return st;
      }
      out_operators->push_back(std::make_unique<PhysicalProjection>(
          CloneBoundExprs(proj.expressions), ExtractSchemaTypes(proj.schema),
          exec_ctx));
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
      if (Status st = BuildPipelineChain(
              *lim.children[0], txn, allow_m3, exec_ctx, telemetry, pipelines,
              out_source, out_source_plan, out_operators, out_op_plans);
          !st.ok()) {
        return st;
      }
      out_operators->push_back(std::make_unique<PhysicalLimit>(
          lim.limit, lim.offset, ExtractSchemaTypes(lim.schema)));
      record_op_plan(&node);
      return Status::Ok();
    }

    case PhysicalPlanKind::HASH_AGG:
    case PhysicalPlanKind::SORT:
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
        auto state = std::make_shared<HashAggState>();
        state->output_types = out_types;
        emit_breaker(
            std::make_unique<HashAggSink>(state, CloneBoundExprs(agg.group_by),
                                          CloneBoundAggs(agg.aggregates),
                                          exec_ctx),
            std::make_unique<HashAggSource>(std::move(state),
                                            std::move(out_types)),
            std::move(child_src), child_src_plan, std::move(child_ops),
            std::move(child_op_plans));
      } else if (node.kind == PhysicalPlanKind::SORT) {
        const auto& sort = static_cast<const PhysicalSortNode&>(node);
        auto state = std::make_shared<SortState>();
        emit_breaker(
            std::make_unique<SortSink>(state, CloneOrderBy(sort.order_by),
                                       out_types, exec_ctx),
            std::make_unique<SortSource>(std::move(state),
                                         std::move(out_types)),
            std::move(child_src), child_src_plan, std::move(child_ops),
            std::move(child_op_plans));
      } else {
        auto state = std::make_shared<DistinctState>();
        emit_breaker(
            std::make_unique<DistinctSink>(state, out_types),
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

      auto state = std::make_shared<HashJoinState>();
      state->join_type = hj.join_type;
      state->build_outer =
          (hj.join_type == JoinType::LEFT || hj.join_type == JoinType::FULL);
      state->probe_outer =
          (hj.join_type == JoinType::RIGHT || hj.join_type == JoinType::FULL);
      state->output_build_first = hj.output_build_first;
      state->build_types = ExtractSchemaTypes(hj.children[0]->schema);
      state->probe_types = ExtractSchemaTypes(hj.children[1]->schema);
      state->output_types = ExtractSchemaTypes(hj.schema);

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
          build_src_plan, std::move(build_op_plans), &node, telemetry));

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

      auto state = std::make_shared<NestedLoopJoinState>();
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
          std::make_unique<NestedLoopBuildSink>(state), right_src_plan,
          std::move(right_op_plans), &node, telemetry));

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
        out_operators->push_back(
            std::make_unique<NestedLoopProbeOp>(std::move(state),
                                                std::move(cond), exec_ctx));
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

    case PhysicalPlanKind::INSERT:
    case PhysicalPlanKind::UPDATE:
    case PhysicalPlanKind::DELETE:
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PipelineBuilder: DML sink cannot appear inside upstream chain");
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
      auto s = std::make_unique<PhysicalInsert>(ins.table, txn, catalog);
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
      auto s = std::make_unique<PhysicalUpdate>(upd.table, std::move(assigns),
                                                txn, exec_ctx);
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
      auto s = std::make_unique<PhysicalDelete>(del.table, txn);
      out->delete_sink = s.get();
      out->sink = std::move(s);
      out->sink_plan = &plan;
      return Status::Ok();
    }

    case PhysicalPlanKind::SEQ_SCAN:
    case PhysicalPlanKind::VIRTUAL_SCAN:
    case PhysicalPlanKind::INDEX_SCAN:
    case PhysicalPlanKind::TABLE_FUNC:
    case PhysicalPlanKind::VALUES:
    case PhysicalPlanKind::UNION:
    case PhysicalPlanKind::FILTER:
    case PhysicalPlanKind::PROJECTION:
    case PhysicalPlanKind::HASH_AGG:
    case PhysicalPlanKind::SORT:
    case PhysicalPlanKind::LIMIT:
    case PhysicalPlanKind::DISTINCT:
    case PhysicalPlanKind::HASH_JOIN:
    case PhysicalPlanKind::NESTED_LOOP_JOIN: {
      if (Status st = BuildPipelineChain(
              plan, txn, allow_m3, exec_ctx, telemetry, pipelines, &out->source,
              &out->source_plan, &out->ops, &out->op_plans);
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
// PostgreSQL Tuple Key Encoding, Value Ordering & Materialized Batch Helpers
// =============================================================================

int CompareNonNullPgValues(const Value& a, const Value& b) noexcept {
  assert(!a.IsNull() && !b.IsNull() && a.Type().id == b.Type().id);

  switch (a.Type().id) {
    case TypeId::BOOLEAN: {
      const int ba = a.GetBool() ? 1 : 0;
      const int bb = b.GetBool() ? 1 : 0;
      return (ba < bb) ? -1 : ((ba > bb) ? 1 : 0);
    }

    case TypeId::INT4: {
      const int32_t ia = a.GetInt4();
      const int32_t ib = b.GetInt4();
      return (ia < ib) ? -1 : ((ia > ib) ? 1 : 0);
    }

    case TypeId::INT8: {
      const int64_t ia = a.GetInt8();
      const int64_t ib = b.GetInt8();
      return (ia < ib) ? -1 : ((ia > ib) ? 1 : 0);
    }

    case TypeId::FLOAT8: {
      // PostgreSQL total order: -Inf < finite < +Inf < NaN, with
      // -0.0 == +0.0 and NaN == NaN.
      const double da = a.GetFloat8();
      const double db = b.GetFloat8();
      const bool a_nan = std::isnan(da);
      const bool b_nan = std::isnan(db);
      if (a_nan && b_nan) {
        return 0;
      }
      if (a_nan) {
        return 1;
      }
      if (b_nan) {
        return -1;
      }
      if (da < db) {
        return -1;
      }
      if (da > db) {
        return 1;
      }
      return 0;
    }

    case TypeId::TEXT: {
      const std::string& sa = a.GetText();
      const std::string& sb = b.GetText();
      return (sa < sb) ? -1 : ((sa > sb) ? 1 : 0);
    }

    case TypeId::NUMERIC: {
      assert(a.Type().scale == b.Type().scale);
      const Int128 na = a.GetNumeric();
      const Int128 nb = b.GetNumeric();
      return (na < nb) ? -1 : ((na > nb) ? 1 : 0);
    }

    case TypeId::DATE: {
      const int32_t da = a.GetDate();
      const int32_t db = b.GetDate();
      return (da < db) ? -1 : ((da > db) ? 1 : 0);
    }

    case TypeId::TIMESTAMP: {
      const int64_t ta = a.GetTimestamp();
      const int64_t tb = b.GetTimestamp();
      return (ta < tb) ? -1 : ((ta > tb) ? 1 : 0);
    }

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return 0;
  }

  return 0;
}

int CompareSortValues(const Value& a, const Value& b, bool is_desc,
                      bool nulls_first) noexcept {
  const bool a_null = a.IsNull();
  const bool b_null = b.IsNull();

  if (a_null && b_null) {
    return 0;
  }
  if (a_null != b_null) {
    // NULL placement obeys `nulls_first` strictly and is NOT flipped by
    // `is_desc` (`ASC NULLS LAST` -> NULL after; `DESC NULLS FIRST` -> before).
    if (nulls_first) {
      return a_null ? -1 : 1;
    }
    return a_null ? 1 : -1;
  }

  const int cmp = CompareNonNullPgValues(a, b);
  return is_desc ? -cmp : cmp;
}

void AppendCanonicalKey(const Value& val, std::string* out) {
  KeyCodec::EncodeValueAsc(val, out);
}

void AppendCanonicalVectorKey(const Vector& vec, size_t row_idx,
                              std::string* out) {
  if (vec.IsNull(row_idx)) {
    out->push_back(static_cast<char>(KeyCodec::kNullMarker));
    return;
  }
  KeyCodec::EncodeValueAsc(vec.GetValue(row_idx), out);
}

void EncodeTupleKey(const DataChunk& chunk, size_t row_idx, std::string* out) {
  out->clear();
  const size_t col_count = chunk.column_count();
  for (size_t c = 0; c < col_count; ++c) {
    AppendCanonicalVectorKey(chunk.data(c), row_idx, out);
  }
}

void EncodeVectorTupleKey(std::span<const Vector> cols, size_t row_idx,
                          std::string* out) {
  out->clear();
  for (const Vector& col : cols) {
    AppendCanonicalVectorKey(col, row_idx, out);
  }
}

std::vector<Value> ExtractChunkRow(const DataChunk& chunk, size_t row_idx,
                                   std::span<const LogicalType> schema_types) {
  const size_t col_count = chunk.column_count();
  std::vector<Value> row;
  row.reserve(col_count);
  for (size_t c = 0; c < col_count; ++c) {
    Value v = chunk.data(c).GetValue(row_idx);
    if (v.IsNull() && v.Type().id == TypeId::SQL_NULL &&
        c < schema_types.size()) {
      v = Value::Null(schema_types[c]);
    }
    row.push_back(std::move(v));
  }
  return row;
}

Result<SourceResult> EmitMaterializedRows(
    const std::vector<std::vector<Value>>& rows, size_t col_count,
    size_t* cursor, DataChunk* chunk) {
  if (chunk == nullptr || cursor == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "EmitMaterializedRows called with null pointer");
  }

  if (chunk->column_count() != col_count) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "EmitMaterializedRows: chunk column count mismatch");
  }

  chunk->Reset();

  const size_t total = rows.size();
  if (*cursor >= total) {
    return SourceResult::FINISHED;
  }

  const size_t batch = std::min(kStandardVectorSize, total - *cursor);
  for (size_t i = 0; i < batch; ++i) {
    const std::vector<Value>& row = rows[*cursor + i];
    for (size_t c = 0; c < col_count; ++c) {
      chunk->data(c).SetValue(i, row[c]);
    }
  }

  *cursor += batch;
  chunk->SetCardinality(batch);
  return SourceResult::HAVE_MORE_OUTPUT;
}

void WriteRowValuesToChunk(std::span<const Value> row, DataChunk* dst,
                           size_t dst_row, size_t dst_col_offset) {
  assert(dst != nullptr);
  const size_t col_count = row.size();
  for (size_t c = 0; c < col_count; ++c) {
    if (row[c].IsNull()) {
      dst->data(dst_col_offset + c).SetNull(dst_row);
    } else {
      dst->data(dst_col_offset + c).SetValue(dst_row, row[c]);
    }
  }
}

void CopyChunkRowToChunk(const DataChunk& src, size_t src_row, DataChunk* dst,
                         size_t dst_row, size_t dst_col_offset) {
  assert(dst != nullptr);
  const size_t col_count = src.column_count();
  for (size_t c = 0; c < col_count; ++c) {
    const Vector& src_col = src.data(c);
    if (src_col.IsNull(src_row)) {
      dst->data(dst_col_offset + c).SetNull(dst_row);
    } else {
      dst->data(dst_col_offset + c).SetValue(dst_row, src_col.GetValue(src_row));
    }
  }
}

void NullPadChunkCols(DataChunk* dst, size_t dst_row, size_t dst_col_offset,
                      size_t col_count) {
  assert(dst != nullptr);
  for (size_t c = 0; c < col_count; ++c) {
    dst->data(dst_col_offset + c).SetNull(dst_row);
  }
}

Status CollectProbeOperatorChunks(PhysicalOperator* probe_op,
                                  const DataChunk& input,
                                  std::span<const LogicalType> output_types,
                                  std::vector<DataChunk>* out_chunks) {
  if (probe_op == nullptr || out_chunks == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CollectProbeOperatorChunks called with null pointer");
  }

  DataChunk out_chunk;
  out_chunk.Initialize(output_types, kStandardVectorSize);

  while (true) {
    auto res = probe_op->Execute(input, &out_chunk);
    if (!res.ok()) {
      return res.status();
    }

    if (out_chunk.size() > 0) {
      out_chunks->push_back(std::move(out_chunk));
      if (res.value() == OperatorResult::HAVE_MORE_OUTPUT) {
        out_chunk.Initialize(output_types, kStandardVectorSize);
      }
    }

    if (res.value() != OperatorResult::HAVE_MORE_OUTPUT) {
      break;
    }
  }

  return Status::Ok();
}

bool DrainBufferedDataChunk(std::vector<DataChunk>* chunks, size_t* cursor,
                            DataChunk* dst) {
  assert(chunks != nullptr && cursor != nullptr && dst != nullptr);
  if (*cursor >= chunks->size()) {
    return false;
  }

  DataChunk& src = (*chunks)[(*cursor)++];
  for (size_t c = 0; c < dst->column_count(); ++c) {
    dst->data(c).Reference(src.data(c));
  }
  dst->SetCardinality(src.size());
  src = DataChunk{};
  return true;
}

// =============================================================================
// PipelineTelemetryTable
// =============================================================================

namespace detail {

size_t PipelineTelemetryTable::Register(const PhysicalPlanNode* node) {
  assert(node != nullptr);
  auto [it, inserted] = index_by_node.emplace(node, records.size());
  if (inserted) {
    records.push_back(OperatorTelemetry{node, 0, 0.0});
  }
  return it->second;
}

void PipelineTelemetryTable::AddStats(const PhysicalPlanNode* node, uint64_t rows,
                                      double elapsed_ms) {
  if (node == nullptr) {
    return;
  }
  const size_t idx = Register(node);
  records[idx].actual_rows += rows;
  records[idx].elapsed_ms += elapsed_ms;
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
                   detail::PipelineTelemetryTable* telemetry)
    : source_(std::move(source)),
      operators_(std::move(operators)),
      sink_(std::move(sink)),
      source_plan_node_(source_plan_node),
      op_plan_nodes_(std::move(op_plan_nodes)),
      sink_plan_node_(sink_plan_node),
      telemetry_(telemetry) {}

Status Pipeline::PushThroughOperators(size_t op_idx, const DataChunk& input,
                                      std::vector<DataChunk>* op_chunks,
                                      bool* pipeline_finished) {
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
      *pipeline_finished = true;
    }
    return Status::Ok();
  }

  while (true) {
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
      // while still pushing any non-empty emitted rows downstream first.
      *pipeline_finished = true;
    }

    // Track downstream early termination separately from this operator's own
    // `FINISHED` signal: an upstream `FINISHED` (e.g., `PhysicalLimit` reaching
    // limit 0 after emitting its last slice) must NOT abort `HAVE_MORE_OUTPUT`
    // fan-out loops in downstream operators while draining that final batch.
    bool downstream_finished = false;

    // Critical Multi-Batch Invariant (Review Focus #4):
    // A selective operator (`PhysicalFilter`) or `LIMIT 0` can return with
    // `out_chunk.size() == 0`. Skip downstream operators and `sink_->Consume()`
    // for empty chunks.
    if (out_chunk.size() > 0) {
      if (Status st = PushThroughOperators(op_idx + 1, out_chunk, op_chunks,
                                           &downstream_finished);
          !st.ok()) {
        return st;
      }
    }

    if (downstream_finished) {
      *pipeline_finished = true;
    }

    // Continue calling `Execute(same_input, &out_chunk)` ONLY while this
    // operator returned `HAVE_MORE_OUTPUT` and no downstream stage triggered
    // early termination (`downstream_finished`).
    if (status_tag != OperatorResult::HAVE_MORE_OUTPUT || downstream_finished) {
      break;
    }
  }

  return Status::Ok();
}

Status Pipeline::Execute() {
  if (source_ == nullptr || sink_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Pipeline::Execute called with null source or sink");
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

  while (true) {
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

    bool pipeline_finished = false;
    if (Status st = PushThroughOperators(/*op_idx=*/0, source_chunk, &op_chunks,
                                         &pipeline_finished);
        !st.ok()) {
      return st;
    }

    if (source_finished || pipeline_finished) {
      break;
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

// =============================================================================
// PipelineExecutor
// =============================================================================

PipelineExecutor::PipelineExecutor(
    std::vector<std::unique_ptr<Pipeline>> pipelines,
    std::unique_ptr<detail::PipelineTelemetryTable> telemetry,
    std::shared_ptr<ExecContext> exec_ctx, PhysicalPlanKind root_kind,
    const PhysicalPlanNode* root_plan_node, QueryResultSink* result_sink,
    PhysicalInsert* insert_sink, PhysicalUpdate* update_sink,
    PhysicalDelete* delete_sink)
    : exec_ctx_(std::move(exec_ctx)),
      pipelines_(std::move(pipelines)),
      telemetry_(std::move(telemetry)),
      root_kind_(root_kind),
      root_plan_node_(root_plan_node),
      result_sink_(result_sink),
      insert_sink_(insert_sink),
      update_sink_(update_sink),
      delete_sink_(delete_sink) {}

Status PipelineExecutor::Execute() {
  if (executed_) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PipelineExecutor::Execute called more than once");
  }
  executed_ = true;

  for (const auto& pipeline : pipelines_) {
    if (pipeline == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "PipelineExecutor encountered null pipeline");
    }
    if (Status st = pipeline->Execute(); !st.ok()) {
      return st;
    }
  }

  if (telemetry_ != nullptr && root_plan_node_ != nullptr &&
      (root_kind_ == PhysicalPlanKind::INSERT ||
       root_kind_ == PhysicalPlanKind::UPDATE ||
       root_kind_ == PhysicalPlanKind::DELETE)) {
    telemetry_->AddStats(root_plan_node_, rows_affected(), 0.0);
  }

  return Status::Ok();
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
  return 0;
}

const std::vector<OperatorTelemetry>& PipelineExecutor::telemetry()
    const noexcept {
  static const std::vector<OperatorTelemetry> kEmptyTelemetry;
  if (telemetry_ == nullptr) {
    return kEmptyTelemetry;
  }
  return telemetry_->records;
}

// =============================================================================
// PipelineBuilder
// =============================================================================

Result<std::unique_ptr<Pipeline>> PipelineBuilder::Build(
    const PhysicalPlanNode& plan, Transaction* txn, Catalog* catalog,
    const ExecContext* exec_ctx) {
  std::shared_ptr<ExecContext> effective_ctx =
      MakeEffectiveExecContext(txn, catalog, exec_ctx);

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
  std::shared_ptr<ExecContext> effective_ctx =
      MakeEffectiveExecContext(txn, catalog, exec_ctx);

  std::unique_ptr<detail::PipelineTelemetryTable> telemetry;
  if (collect_telemetry) {
    telemetry = std::make_unique<detail::PipelineTelemetryTable>();
    RegisterPlanTelemetry(plan, telemetry.get());
  }

  std::vector<std::unique_ptr<Pipeline>> pipelines;
  RootPipelineComponents root;
  if (Status st = BuildRootComponents(plan, txn, catalog, /*allow_m3=*/true,
                                      effective_ctx.get(), telemetry.get(),
                                      &pipelines, &root);
      !st.ok()) {
    return st;
  }

  pipelines.push_back(std::make_unique<Pipeline>(
      std::move(root.source), std::move(root.ops), std::move(root.sink),
      root.source_plan, std::move(root.op_plans), root.sink_plan,
      telemetry.get()));

  return std::make_unique<PipelineExecutor>(
      std::move(pipelines), std::move(telemetry), std::move(effective_ctx),
      plan.kind, &plan, root.result_sink, root.insert_sink, root.update_sink,
      root.delete_sink);
}

}  // namespace rocksql
