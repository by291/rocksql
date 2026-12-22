// =============================================================================
// execution/pipeline_builder_joins.cpp — Join Operator Lowering (incl. AQE-1/2)
// =============================================================================
//
// Lowers all physical join operators:
//   - `HASH_JOIN` (standard `HashJoinBuildSink` + streaming `HashJoinProbeOp`,
//     AQE-1 `EmptyBuildGuard` scoping, and Runtime Filter DAG edges)
//   - `RANGE_JOIN`, `ASOF_JOIN`, `MERGE_JOIN`, `NESTED_LOOP_JOIN`,
//     `DEPENDENT_JOIN`, `INDEX_NESTED_LOOP_JOIN` (AQE-2 `AdaptiveInljProbeOp`)
// =============================================================================

#include "execution/pipeline_builder_internal.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "execution/aqe_safety_gates.hpp"
#include "execution/operators/cte_subquery_operators.hpp"
#include "execution/operators/join_operators.hpp"
#include "execution/operators/spatial_join.hpp"
#include "execution/tuple_utils.hpp"

namespace rocksql::pipeline_builder_detail {

namespace {

using aqe_detail::IsAdaptiveInljEligible;
using aqe_detail::IsSubtreeSafeForEmptyBuildSkip;

[[nodiscard]] uint64_t SanitizeEstimatedRows(double est) noexcept {
  if (!(est > 0.0) || !std::isfinite(est)) {
    return 0;
  }
  constexpr double kMaxEst = 1e15;
  if (est >= kMaxEst) {
    return static_cast<uint64_t>(kMaxEst);
  }
  return static_cast<uint64_t>(std::ceil(est));
}

// Attaches AQE-1 `EmptyBuildGuard` to non-`HashJoinBuild` probe-side breaker
// stages (`!is_hash_join_build`, adding DAG edge `build_stage_idx -> pi` so
// `HashJoinState` inspection is strictly race-free) while leaving sibling
// star-join dimension builds disjoint so they execute concurrently.
void AttachAqe1EmptyBuildGuards(const PhysicalPlanNode* join_node,
                                const std::shared_ptr<HashJoinState>& state,
                                size_t build_stage_idx, size_t probe_dep_start,
                                LowerChainContext& ctx,
                                LoweredChain* probe_chain) {
  if (ctx.pipelines != nullptr) {
    for (size_t pi = probe_dep_start; pi < ctx.pipelines->size(); ++pi) {
      const bool is_hj_build =
          (ctx.dag != nullptr && ctx.dag->stage_meta != nullptr &&
           pi < ctx.dag->stage_meta->size() &&
           (*ctx.dag->stage_meta)[pi].is_hash_join_build);
      if (!is_hj_build) {
        (*ctx.pipelines)[pi]->AddEmptyBuildGuard(state, join_node);
        if (ctx.dag != nullptr && ctx.dag->stage_meta != nullptr &&
            pi < ctx.dag->stage_meta->size()) {
          AddUniqueDep(&(*ctx.dag->stage_meta)[pi].deps, build_stage_idx);
        }
      }
    }
  }

  probe_chain->guards.push_back(Pipeline::EmptyBuildGuard{
      state, join_node, /*guarded_op_idx=*/probe_chain->ops.size()});
}

// Finishes standard `HASH_JOIN` lowering given an already-lowered build chain
// (`children[0]`): emits the `HashJoinBuildSink` stage, wires RF producer DAG
// edges, lowers the streaming probe side (`children[1]`), attaches AQE-1
// guards when eligible, and appends `HashJoinProbeOp`.
Result<LoweredChain> FinishStandardHashJoin(const PhysicalHashJoinNode& hj,
                                            const PhysicalPlanNode& node,
                                            LoweredChain build_chain,
                                            LowerChainContext& ctx) {
  auto state =
      std::make_shared<HashJoinState>(ctx.exec_ctx, ctx.telemetry, &node);
  state->join_type = hj.join_type;
  state->build_outer =
      (hj.join_type == JoinType::LEFT || hj.join_type == JoinType::FULL);
  state->probe_outer =
      (hj.join_type == JoinType::RIGHT || hj.join_type == JoinType::FULL);
  state->output_build_first = hj.output_build_first;
  state->has_residual_condition = (hj.residual_condition != nullptr);
  state->null_safe_keys = hj.null_safe_keys;
  state->mark_test_expr =
      hj.mark_test_expr ? hj.mark_test_expr->Clone() : nullptr;
  state->mark_null_aware = hj.mark_null_aware;
  state->mark_uncorrelated_equi = hj.mark_uncorrelated_equi;
  state->build_types = ExtractSchemaTypes(hj.children[0]->schema);
  state->probe_types = ExtractSchemaTypes(hj.children[1]->schema);
  state->output_types = ExtractSchemaTypes(hj.schema);
  state->rf_builds = hj.rf_builds;

  size_t build_stage_idx = 0;
  {
    auto build_pipe = std::make_unique<Pipeline>(
        std::move(build_chain.source), std::move(build_chain.ops),
        std::make_unique<HashJoinBuildSink>(
            state, ClonePhysicalExprs(hj.build_keys), ctx.exec_ctx,
            SanitizeEstimatedRows(hj.children[0]->estimated_rows)),
        build_chain.source_plan, std::move(build_chain.op_plans), &node,
        ctx.telemetry, ctx.exec_ctx);
    for (auto& g : build_chain.guards) {
      build_pipe->AddEmptyBuildGuard(std::move(g.state), g.plan_node,
                                     g.guarded_op_idx);
    }

    build_stage_idx = AppendPipelineStage(
        ctx, std::move(build_pipe), build_chain.direct_deps,
        build_chain.must_run_serial || PlanNodeExprsNeedSerial(&node),
        /*is_hash_join_build=*/true);

    if (ctx.dag != nullptr) {
      for (const RuntimeFilterBuildSpec& rf : hj.rf_builds) {
        ctx.dag->rf_producer_stage[rf.filter_id] = build_stage_idx;
      }
    }
  }

  std::unique_ptr<PhysicalExpr> residual =
      hj.residual_condition ? hj.residual_condition->Clone() : nullptr;

  // Stage-boundary AQE-1 eligibility: `INNER` / `SEMI` joins whose entire
  // probe subtree is pure, fault-free, MVCC snapshot-compatible, and
  // non-`SERIALIZABLE` can skip probe stages when the build table is empty.
  const bool probe_skip_eligible =
      (ctx.exec_ctx == nullptr || ctx.exec_ctx->config.enable_aqe) &&
      (hj.join_type == JoinType::INNER || hj.join_type == JoinType::SEMI) &&
      IsSubtreeSafeForEmptyBuildSkip(*hj.children[1], ctx.txn);

  const size_t probe_dep_start =
      (ctx.pipelines != nullptr) ? ctx.pipelines->size() : 0;

  // Lower `children[1]` (Probe) uniformly for ALL join types (including
  // `LEFT`/`FULL`, which emit unmatched build rows via
  // `HashJoinProbeOp::Drain()` without a probe pipeline breaker).
  auto probe_res = BuildPipelineChain(*hj.children[1], ctx);
  if (!probe_res.ok()) {
    return probe_res.status();
  }
  LoweredChain out = std::move(probe_res).value();
  out.dml_returning_state.reset();
  out.row_count_fn = nullptr;

  AddUniqueDep(&out.direct_deps, build_stage_idx);
  if (PlanNodeExprsNeedSerial(&node)) {
    out.must_run_serial = true;
  }
  if (probe_skip_eligible) {
    AttachAqe1EmptyBuildGuards(&node, state, build_stage_idx, probe_dep_start,
                               ctx, &out);
  }

  out.ops.push_back(std::make_unique<HashJoinProbeOp>(
      std::move(state), ClonePhysicalExprs(hj.probe_keys), std::move(residual),
      ctx.exec_ctx));
  out.op_plans.push_back(&node);
  return out;
}

}  // namespace

Result<LoweredChain> LowerJoinNode(const PhysicalPlanNode& node,
                                   LowerChainContext& ctx) {
  switch (node.kind) {
    case PhysicalPlanKind::HASH_JOIN: {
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

      // Lower `children[0]` (Build) and wire the native parallel-capable
      // `HashJoinBuildSink` + streaming `HashJoinProbeOp` pipeline stages.
      auto left_res = BuildPipelineChain(*hj.children[0], ctx);
      if (!left_res.ok()) {
        return left_res.status();
      }
      return FinishStandardHashJoin(hj, node, std::move(left_res).value(), ctx);
    }

    case PhysicalPlanKind::SPATIAL_JOIN: {
      const auto& sj = static_cast<const PhysicalSpatialJoinNode&>(node);
      if (sj.children.size() != 2 || sj.children[0] == nullptr ||
          sj.children[1] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalSpatialJoinNode expected 2 children");
      }
      if (sj.build_geom_expr == nullptr || sj.probe_geom_expr == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalSpatialJoinNode requires non-null "
            "build/probe geometry expressions");
      }
      const bool needs_radius =
          (sj.pred_kind == SpatialPredKind::DWITHIN ||
           sj.pred_kind == SpatialPredKind::DWITHIN_SPHERE);
      if (needs_radius != (sj.probe_radius_expr != nullptr)) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalSpatialJoinNode radius expression "
            "mismatch for predicate kind");
      }

      auto state = std::make_shared<SpatialJoinState>(ctx.exec_ctx,
                                                      ctx.telemetry, &node);
      state->join_type = sj.join_type;
      state->pred_kind = sj.pred_kind;
      state->has_radius = needs_radius;
      state->build_outer =
          (sj.join_type == JoinType::LEFT || sj.join_type == JoinType::FULL);
      state->probe_outer =
          (sj.join_type == JoinType::RIGHT || sj.join_type == JoinType::FULL);
      state->output_build_first = sj.output_build_first;
      state->build_types = ExtractSchemaTypes(sj.children[0]->schema);
      state->probe_types = ExtractSchemaTypes(sj.children[1]->schema);
      state->output_types = ExtractSchemaTypes(sj.schema);

      // 1. Build pipeline: materialize `children[0]` into `SpatialJoinState`.
      size_t build_stage_idx = 0;
      {
        auto build_res = BuildPipelineChain(*sj.children[0], ctx);
        if (!build_res.ok()) {
          return build_res.status();
        }
        LoweredChain bc = std::move(build_res).value();

        auto build_pipe = std::make_unique<Pipeline>(
            std::move(bc.source), std::move(bc.ops),
            std::make_unique<SpatialJoinBuildSink>(
                state, sj.build_geom_expr->Clone(), ctx.exec_ctx),
            bc.source_plan, std::move(bc.op_plans), &node, ctx.telemetry,
            ctx.exec_ctx);
        for (auto& g : bc.guards) {
          build_pipe->AddEmptyBuildGuard(std::move(g.state), g.plan_node,
                                         g.guarded_op_idx);
        }
        build_stage_idx = AppendPipelineStage(
            ctx, std::move(build_pipe), bc.direct_deps,
            bc.must_run_serial || PlanNodeExprsNeedSerial(&node),
            /*is_hash_join_build=*/false);
      }

      // 2. Probe pipeline: stream `children[1]` through `SpatialJoinProbeOp`.
      auto probe_res = BuildPipelineChain(*sj.children[1], ctx);
      if (!probe_res.ok()) {
        return probe_res.status();
      }
      LoweredChain out = std::move(probe_res).value();
      out.dml_returning_state.reset();
      out.row_count_fn = nullptr;

      AddUniqueDep(&out.direct_deps, build_stage_idx);
      if (PlanNodeExprsNeedSerial(&node)) {
        out.must_run_serial = true;
      }

      out.ops.push_back(std::make_unique<SpatialJoinProbeOp>(
          std::move(state), sj.probe_geom_expr->Clone(),
          sj.probe_radius_expr ? sj.probe_radius_expr->Clone() : nullptr,
          sj.residual_condition ? sj.residual_condition->Clone() : nullptr,
          ctx.exec_ctx));
      out.op_plans.push_back(&node);
      return out;
    }

    case PhysicalPlanKind::RANGE_JOIN: {
      const auto& rj = static_cast<const PhysicalRangeJoinNode&>(node);
      if (rj.children.size() != 2 || rj.children[0] == nullptr ||
          rj.children[1] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalRangeJoinNode expected 2 children");
      }

      auto state =
          std::make_shared<RangeJoinState>(ctx.exec_ctx, ctx.telemetry, &node);
      state->join_type = rj.join_type;
      state->mode = rj.mode;
      state->lo_op = rj.lo_op;
      state->hi_op = rj.hi_op;
      state->build_outer =
          (rj.join_type == JoinType::LEFT || rj.join_type == JoinType::FULL);
      state->probe_outer =
          (rj.join_type == JoinType::RIGHT || rj.join_type == JoinType::FULL);
      state->output_build_first = rj.output_build_first;
      state->build_types = ExtractSchemaTypes(rj.children[0]->schema);
      state->probe_types = ExtractSchemaTypes(rj.children[1]->schema);
      state->output_types = ExtractSchemaTypes(rj.schema);
      for (const auto& eq_key : rj.build_equi_keys) {
        state->equi_types.push_back(eq_key ? eq_key->return_type
                                           : LogicalType{TypeId::INT4});
      }
      if (rj.build_lo_key != nullptr) {
        state->range_type = rj.build_lo_key->return_type;
      }

      // 1. Build pipeline: materialize `children[0]` into `RangeJoinState`.
      size_t build_stage_idx = 0;
      {
        auto build_res = BuildPipelineChain(*rj.children[0], ctx);
        if (!build_res.ok()) {
          return build_res.status();
        }
        LoweredChain bc = std::move(build_res).value();

        auto build_pipe = std::make_unique<Pipeline>(
            std::move(bc.source), std::move(bc.ops),
            std::make_unique<RangeJoinBuildSink>(
                state, ClonePhysicalExprs(rj.build_equi_keys),
                rj.build_lo_key ? rj.build_lo_key->Clone() : nullptr,
                rj.build_hi_key ? rj.build_hi_key->Clone() : nullptr,
                ctx.exec_ctx),
            bc.source_plan, std::move(bc.op_plans), &node, ctx.telemetry,
            ctx.exec_ctx);
        for (auto& g : bc.guards) {
          build_pipe->AddEmptyBuildGuard(std::move(g.state), g.plan_node,
                                         g.guarded_op_idx);
        }
        build_stage_idx = AppendPipelineStage(
            ctx, std::move(build_pipe), bc.direct_deps,
            bc.must_run_serial || PlanNodeExprsNeedSerial(&node),
            /*is_hash_join_build=*/false);
      }

      // 2. Probe pipeline: stream `children[1]` through `RangeJoinProbeOp`.
      auto probe_res = BuildPipelineChain(*rj.children[1], ctx);
      if (!probe_res.ok()) {
        return probe_res.status();
      }
      LoweredChain out = std::move(probe_res).value();
      out.dml_returning_state.reset();
      out.row_count_fn = nullptr;

      AddUniqueDep(&out.direct_deps, build_stage_idx);
      if (PlanNodeExprsNeedSerial(&node)) {
        out.must_run_serial = true;
      }

      out.ops.push_back(std::make_unique<RangeJoinProbeOp>(
          std::move(state), ClonePhysicalExprs(rj.probe_equi_keys),
          rj.probe_range_key ? rj.probe_range_key->Clone() : nullptr,
          rj.residual_condition ? rj.residual_condition->Clone() : nullptr,
          ctx.exec_ctx));
      out.op_plans.push_back(&node);
      return out;
    }

    case PhysicalPlanKind::ASOF_JOIN: {
      const auto& aj = static_cast<const PhysicalAsOfJoinNode&>(node);
      if (aj.children.size() != 2 || aj.children[0] == nullptr ||
          aj.children[1] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalAsOfJoinNode expected 2 children");
      }

      auto left_res = BuildPipelineChain(*aj.children[0], ctx);
      if (!left_res.ok()) {
        return left_res.status();
      }
      LoweredChain left = std::move(left_res).value();

      auto right_res = BuildPipelineChain(*aj.children[1], ctx);
      if (!right_res.ok()) {
        return right_res.status();
      }
      LoweredChain right = std::move(right_res).value();

      auto left_pipe = std::make_unique<Pipeline>(
          std::move(left.source), std::move(left.ops), /*sink=*/nullptr,
          left.source_plan, std::move(left.op_plans),
          /*sink_plan_node=*/nullptr, ctx.telemetry, ctx.exec_ctx);
      for (auto& g : left.guards) {
        left_pipe->AddEmptyBuildGuard(std::move(g.state), g.plan_node,
                                      g.guarded_op_idx);
      }

      auto right_pipe = std::make_unique<Pipeline>(
          std::move(right.source), std::move(right.ops), /*sink=*/nullptr,
          right.source_plan, std::move(right.op_plans),
          /*sink_plan_node=*/nullptr, ctx.telemetry, ctx.exec_ctx);
      for (auto& g : right.guards) {
        right_pipe->AddEmptyBuildGuard(std::move(g.state), g.plan_node,
                                       g.guarded_op_idx);
      }

      LoweredChain out;
      MergeUniqueDeps(&out.direct_deps, left.direct_deps);
      MergeUniqueDeps(&out.direct_deps, right.direct_deps);
      out.must_run_serial = left.must_run_serial || right.must_run_serial ||
                            PlanNodeExprsNeedSerial(&node);
      out.source = std::make_unique<PhysicalAsOfJoinSource>(
          aj.join_type, aj.asof_op, std::move(left_pipe), std::move(right_pipe),
          ClonePhysicalExprs(aj.left_equi_keys),
          ClonePhysicalExprs(aj.right_equi_keys),
          aj.left_asof_key ? aj.left_asof_key->Clone() : nullptr,
          aj.right_asof_key ? aj.right_asof_key->Clone() : nullptr,
          ExtractSchemaTypes(aj.children[0]->schema),
          ExtractSchemaTypes(aj.children[1]->schema),
          ExtractSchemaTypes(aj.schema), ctx.exec_ctx);
      out.source_plan = &node;
      return out;
    }

    case PhysicalPlanKind::MERGE_JOIN: {
      const auto& mj = static_cast<const PhysicalMergeJoinNode&>(node);
      if (mj.children.size() != 2 || mj.children[0] == nullptr ||
          mj.children[1] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalMergeJoinNode expected 2 children");
      }

      auto left_res = BuildPipelineChain(*mj.children[0], ctx);
      if (!left_res.ok()) {
        return left_res.status();
      }
      LoweredChain left = std::move(left_res).value();

      auto right_res = BuildPipelineChain(*mj.children[1], ctx);
      if (!right_res.ok()) {
        return right_res.status();
      }
      LoweredChain right = std::move(right_res).value();

      auto left_pipe = std::make_unique<Pipeline>(
          std::move(left.source), std::move(left.ops), /*sink=*/nullptr,
          left.source_plan, std::move(left.op_plans),
          /*sink_plan_node=*/nullptr, ctx.telemetry, ctx.exec_ctx);
      auto right_pipe = std::make_unique<Pipeline>(
          std::move(right.source), std::move(right.ops), /*sink=*/nullptr,
          right.source_plan, std::move(right.op_plans),
          /*sink_plan_node=*/nullptr, ctx.telemetry, ctx.exec_ctx);

      std::vector<SortOrderSpec> order_specs;
      order_specs.reserve(mj.key_order_specs.size());
      for (const MergeKeyOrder& ko : mj.key_order_specs) {
        order_specs.push_back(SortOrderSpec{ko.is_desc, ko.nulls_first});
      }

      LoweredChain out;
      MergeUniqueDeps(&out.direct_deps, left.direct_deps);
      MergeUniqueDeps(&out.direct_deps, right.direct_deps);
      out.must_run_serial = left.must_run_serial || right.must_run_serial ||
                            PlanNodeExprsNeedSerial(&node);
      out.source = std::make_unique<MergeJoinSource>(
          mj.join_type, std::move(left_pipe), std::move(right_pipe),
          ExtractSchemaTypes(mj.children[0]->schema),
          ExtractSchemaTypes(mj.children[1]->schema),
          ExtractSchemaTypes(mj.schema), ClonePhysicalExprs(mj.left_keys),
          ClonePhysicalExprs(mj.right_keys), std::move(order_specs),
          mj.residual_condition ? mj.residual_condition->Clone() : nullptr,
          ctx.exec_ctx, ctx.telemetry, &node);
      out.source_plan = &node;
      return out;
    }

    case PhysicalPlanKind::NESTED_LOOP_JOIN: {
      const auto& nlj = static_cast<const PhysicalNestedLoopJoinNode&>(node);
      if (nlj.children.size() != 2 || nlj.children[0] == nullptr ||
          nlj.children[1] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalNestedLoopJoinNode expected 2 children");
      }

      auto state = std::make_shared<NestedLoopJoinState>(ctx.exec_ctx,
                                                         ctx.telemetry, &node);
      state->join_type = nlj.join_type;
      state->left_outer =
          (nlj.join_type == JoinType::LEFT || nlj.join_type == JoinType::FULL);
      state->right_outer =
          (nlj.join_type == JoinType::RIGHT || nlj.join_type == JoinType::FULL);
      state->left_types = ExtractSchemaTypes(nlj.children[0]->schema);
      state->right_types = ExtractSchemaTypes(nlj.children[1]->schema);
      state->output_types = ExtractSchemaTypes(nlj.schema);

      // 1. Materialize `children[1]` (right_build) in a prior pipeline.
      auto right_res = BuildPipelineChain(*nlj.children[1], ctx);
      if (!right_res.ok()) {
        return right_res.status();
      }
      LoweredChain rc = std::move(right_res).value();

      auto build_pipe = std::make_unique<Pipeline>(
          std::move(rc.source), std::move(rc.ops),
          std::make_unique<NestedLoopBuildSink>(state, ctx.exec_ctx),
          rc.source_plan, std::move(rc.op_plans), &node, ctx.telemetry,
          ctx.exec_ctx);
      for (auto& g : rc.guards) {
        build_pipe->AddEmptyBuildGuard(std::move(g.state), g.plan_node,
                                       g.guarded_op_idx);
      }
      const size_t build_idx =
          AppendPipelineStage(ctx, std::move(build_pipe), rc.direct_deps,
                              rc.must_run_serial, /*is_hash_join_build=*/false);

      std::unique_ptr<PhysicalExpr> cond =
          nlj.condition ? nlj.condition->Clone() : nullptr;

      // 2. Lower `children[0]` (left_probe): stream inline when `!right_outer`
      //    or break into `NestedLoopUnmatchedSource` when `right_outer` is set.
      auto left_res = BuildPipelineChain(*nlj.children[0], ctx);
      if (!left_res.ok()) {
        return left_res.status();
      }
      LoweredChain lc = std::move(left_res).value();
      lc.dml_returning_state.reset();
      lc.row_count_fn = nullptr;
      AddUniqueDep(&lc.direct_deps, build_idx);
      if (PlanNodeExprsNeedSerial(&node)) {
        lc.must_run_serial = true;
      }

      if (!state->right_outer) {
        std::unique_ptr<PhysicalExpr> mark_test =
            nlj.mark_test_expr ? nlj.mark_test_expr->Clone() : nullptr;
        lc.ops.push_back(std::make_unique<NestedLoopProbeOp>(
            std::move(state), std::move(cond), ctx.exec_ctx,
            std::move(mark_test), nlj.mark_null_aware));
        lc.op_plans.push_back(&node);
        return lc;
      }

      return EmitBreaker(ctx, std::move(lc),
                         std::make_unique<NestedLoopProbeSink>(
                             state, std::move(cond), ctx.exec_ctx),
                         std::make_unique<NestedLoopUnmatchedSource>(
                             state, state->output_types),
                         &node);
    }

    case PhysicalPlanKind::DEPENDENT_JOIN: {
      const auto& dj = static_cast<const PhysicalDependentJoinNode&>(node);
      if (dj.children.size() != 2 || dj.children[0] == nullptr ||
          dj.children[1] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalDependentJoinNode expected 2 children");
      }

      auto outer_res = BuildPipelineChain(*dj.children[0], ctx);
      if (!outer_res.ok()) {
        return outer_res.status();
      }
      LoweredChain out = std::move(outer_res).value();
      out.dml_returning_state.reset();
      out.row_count_fn = nullptr;
      out.must_run_serial = true;

      Catalog* catalog = (ctx.exec_ctx != nullptr)
                             ? ctx.exec_ctx->services.catalog
                             : ctx.catalog;
      out.ops.push_back(std::make_unique<DependentJoinOp>(
          dj.join_type, dj.children[1].get(),
          dj.condition ? dj.condition->Clone() : nullptr,
          dj.mark_test_expr ? dj.mark_test_expr->Clone() : nullptr,
          dj.mark_null_aware, ExtractSchemaTypes(dj.children[0]->schema),
          ExtractSchemaTypes(dj.children[1]->schema),
          ExtractSchemaTypes(dj.schema), ctx.txn, catalog,
          /*collect_telemetry=*/(ctx.telemetry != nullptr), ctx.exec_ctx));
      out.op_plans.push_back(&node);
      return out;
    }

    case PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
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

      auto outer_res = BuildPipelineChain(*inlj.children[0], ctx);
      if (!outer_res.ok()) {
        return outer_res.status();
      }
      LoweredChain out = std::move(outer_res).value();
      RowCountCallback outer_row_count_fn = std::move(out.row_count_fn);
      out.dml_returning_state.reset();
      out.row_count_fn = nullptr;

      const auto& inner_scan_node =
          static_cast<const PhysicalIndexScanNode&>(*inlj.children[1]);
      AddRfProbeDeps(inner_scan_node.rf_probes, ctx.dag, &out.direct_deps);
      if (PlanNodeExprsNeedSerial(&node) ||
          PlanNodeExprsNeedSerial(&inner_scan_node)) {
        out.must_run_serial = true;
      }

      if (outer_row_count_fn &&
          IsAdaptiveInljEligible(inlj, inner_scan_node, ctx.exec_ctx)) {
        out.ops.push_back(std::make_unique<AdaptiveInljProbeOp>(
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
            ctx.txn, ctx.exec_ctx, ctx.telemetry, &node, inlj.children[1].get(),
            inlj.cost_spec, inner_scan_node.rf_probes));
      } else {
        const bool cold_inner_read =
            inlj.estimated_rows >= scan_detail::kColdScanCacheBypassRows ||
            inlj.children[0]->estimated_rows >=
                scan_detail::kColdScanCacheBypassRows ||
            inner_scan_node.estimated_rows >=
                scan_detail::kColdScanCacheBypassRows;
        out.ops.push_back(std::make_unique<IndexNestedLoopProbeOp>(
            inlj.join_type, inlj.output_outer_first,
            ExtractSchemaTypes(inlj.children[0]->schema),
            ExtractSchemaTypes(inner_scan_node.schema),
            ExtractSchemaTypes(inlj.schema), inner_scan_node.table,
            inner_scan_node.spec.Clone(), inner_scan_node.projected_col_indices,
            inlj.inner_residual_filter ? inlj.inner_residual_filter->Clone()
                                       : nullptr,
            inlj.residual_condition ? inlj.residual_condition->Clone()
                                    : nullptr,
            ctx.txn, ctx.exec_ctx, ctx.telemetry, inlj.children[1].get(),
            cold_inner_read
                ? std::optional<ScanReadOptions>(kOlapScanReadOptions)
                : std::nullopt,
            inner_scan_node.rf_probes));
      }
      out.op_plans.push_back(&node);
      return out;
    }

    default:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "LowerJoinNode: unexpected PhysicalPlanKind");
  }
}

}  // namespace rocksql::pipeline_builder_detail
