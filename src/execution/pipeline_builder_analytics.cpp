// =============================================================================
// execution/pipeline_builder_analytics.cpp — Analytical & Breaker Lowering
// =============================================================================
//
// Lowers streaming and blocking analytical operators:
//   - Streaming: `WINDOW` (including partition-boundary alignment hint on
//     `SortSource` via `PhysicalSource::SetWindowPartitionKeyCount`),
//     `STREAM_AGG`, `SORTED_DISTINCT`
//   - Breakers: `HASH_AGG`, `SORT`, `TOP_N`, `PARTITIONED_TOP_N`, `DISTINCT`
// =============================================================================

#include "execution/pipeline_builder_internal.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "execution/operators/gapfill.hpp"
#include "execution/operators/hash_agg_distinct_operators.hpp"
#include "execution/operators/sort_topn_operators.hpp"
#include "execution/operators/stream_agg_distinct_operators.hpp"
#include "execution/operators/window_setop_operators.hpp"
#include "execution/tuple_utils.hpp"

namespace rocksql::pipeline_builder_detail {

namespace {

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

}  // namespace

Result<LoweredChain> LowerAnalyticsNode(const PhysicalPlanNode& node,
                                        LowerChainContext& ctx) {
  switch (node.kind) {
    case PhysicalPlanKind::GAPFILL: {
      const auto& gf = static_cast<const PhysicalGapfillNode&>(node);
      if (gf.children.size() != 1 || gf.children[0] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalGapfillNode expected 1 child");
      }

      auto child_res = BuildPipelineChain(*gf.children[0], ctx);
      if (!child_res.ok()) {
        return child_res.status();
      }

      LoweredChain out = std::move(child_res).value();
      out.dml_returning_state.reset();
      out.row_count_fn = nullptr;
      // Streaming stateful globally-ordered operator MUST run serially so a
      // device/entity group is never split across parallel workers.
      out.must_run_serial = true;

      std::vector<LogicalType> child_types =
          ExtractSchemaTypes(gf.children[0]->schema);
      std::vector<LogicalType> out_types = ExtractSchemaTypes(gf.schema);

      std::vector<PhysicalGapfillFillSpec> cloned_fills;
      cloned_fills.reserve(gf.fill_specs.size());
      for (const PhysicalGapfillFillSpec& fs : gf.fill_specs) {
        cloned_fills.push_back(PhysicalGapfillFillSpec{
            .func_kind = fs.func_kind,
            .treat_null_as_missing = fs.treat_null_as_missing,
            .input_expr = fs.input_expr ? fs.input_expr->Clone() : nullptr,
            .return_type = fs.return_type,
            .col_name = fs.col_name,
        });
      }

      out.ops.push_back(std::make_unique<PhysicalGapfillOperator>(
          gf.bucket_col_idx, gf.group_key_col_indices,
          gf.width_expr ? gf.width_expr->Clone() : nullptr,
          gf.start_expr ? gf.start_expr->Clone() : nullptr,
          gf.finish_expr ? gf.finish_expr->Clone() : nullptr,
          gf.origin_expr ? gf.origin_expr->Clone() : nullptr,
          gf.offset_expr ? gf.offset_expr->Clone() : nullptr,
          gf.timezone_expr ? gf.timezone_expr->Clone() : nullptr,
          gf.start_exclusive, gf.finish_inclusive, std::move(cloned_fills),
          std::move(child_types), std::move(out_types), ctx.exec_ctx));
      out.op_plans.push_back(&node);
      return out;
    }

    case PhysicalPlanKind::WINDOW: {
      const auto& win = static_cast<const PhysicalWindowNode&>(node);
      if (win.children.size() != 1 || win.children[0] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalWindowNode expected 1 child");
      }

      auto child_res = BuildPipelineChain(*win.children[0], ctx);
      if (!child_res.ok()) {
        return child_res.status();
      }
      LoweredChain out = std::move(child_res).value();
      out.dml_returning_state.reset();
      out.row_count_fn = nullptr;

      if (PlanNodeExprsNeedSerial(&node)) {
        out.must_run_serial = true;
      }

      // Enable partition-boundary-aligned parallel `SortSource -> Window` ONLY
      // when `win` sits directly over `PhysicalSortNode` (`out.ops` is empty)
      // AND the leading `k = win.partition_by.size()` sort keys are a
      // structural permutation of `win.partition_by`.
      if (!win.partition_by.empty() && out.ops.empty() &&
          win.children[0]->kind == PhysicalPlanKind::SORT) {
        const auto& sort_node =
            static_cast<const PhysicalSortNode&>(*win.children[0]);
        const size_t k = win.partition_by.size();
        if (sort_node.order_by.size() >= k) {
          std::vector<bool> matched_pby(k, false);
          bool is_perm = true;
          for (size_t i = 0; i < k; ++i) {
            const PhysicalExpr* sort_expr = sort_node.order_by[i].expr.get();
            bool found = false;
            for (size_t j = 0; j < k; ++j) {
              if (!matched_pby[j] && sort_expr != nullptr &&
                  win.partition_by[j] != nullptr &&
                  PhysicalExprEquals(*sort_expr, *win.partition_by[j])) {
                matched_pby[j] = true;
                found = true;
                break;
              }
            }
            if (!found) {
              is_perm = false;
              break;
            }
          }
          if (is_perm && out.source != nullptr) {
            out.source->SetWindowPartitionKeyCount(k);
          }
        }
      }

      std::vector<PhysicalWindowSpec> cloned_wins;
      cloned_wins.reserve(win.windows.size());
      for (const auto& w : win.windows) {
        cloned_wins.push_back(w.Clone());
      }

      out.ops.push_back(std::make_unique<PhysicalWindowOperator>(
          ClonePhysicalExprs(win.partition_by), CloneOrderBy(win.order_by),
          std::move(cloned_wins), ExtractSchemaTypes(win.children[0]->schema),
          ExtractSchemaTypes(win.schema), ctx.exec_ctx, ctx.telemetry, &node));
      out.op_plans.push_back(&node);
      return out;
    }

    case PhysicalPlanKind::STREAM_AGG: {
      const auto& agg = static_cast<const PhysicalStreamAggNode&>(node);
      if (agg.children.size() != 1 || agg.children[0] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalStreamAggNode expected 1 child");
      }

      auto child_res = BuildPipelineChain(*agg.children[0], ctx);
      if (!child_res.ok()) {
        return child_res.status();
      }
      LoweredChain out = std::move(child_res).value();
      out.dml_returning_state.reset();
      out.row_count_fn = nullptr;

      if (PlanNodeExprsNeedSerial(&node)) {
        out.must_run_serial = true;
      }

      // `PhysicalStreamAgg` is a zero-breaker streaming operator: append it
      // directly onto the active pipeline.
      out.ops.push_back(std::make_unique<PhysicalStreamAgg>(
          ClonePhysicalExprs(agg.group_by), ClonePhysicalAggs(agg.aggregates),
          ExtractSchemaTypes(agg.schema), ctx.exec_ctx, ctx.telemetry, &node));
      out.op_plans.push_back(&node);
      return out;
    }

    case PhysicalPlanKind::SORTED_DISTINCT: {
      const auto& sd = static_cast<const PhysicalSortedDistinctNode&>(node);
      if (sd.children.size() != 1 || sd.children[0] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalSortedDistinctNode expected 1 child");
      }

      auto child_res = BuildPipelineChain(*sd.children[0], ctx);
      if (!child_res.ok()) {
        return child_res.status();
      }
      LoweredChain out = std::move(child_res).value();
      out.dml_returning_state.reset();
      out.row_count_fn = nullptr;

      out.ops.push_back(std::make_unique<PhysicalSortedDistinct>(
          ExtractSchemaTypes(sd.schema), ctx.exec_ctx));
      out.op_plans.push_back(&node);
      return out;
    }

    case PhysicalPlanKind::HASH_AGG:
    case PhysicalPlanKind::SORT:
    case PhysicalPlanKind::TOP_N:
    case PhysicalPlanKind::PARTITIONED_TOP_N:
    case PhysicalPlanKind::DISTINCT: {
      if (node.children.size() != 1 || node.children[0] == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "PipelineBuilder: breaker node expected 1 child");
      }

      // For `TOP_N`, evaluate dynamic `LIMIT` / `OFFSET` expressions upfront
      // so negative bounds fail fast with SQLSTATE `22003` even on empty input.
      std::optional<int64_t> topn_limit_val;
      std::optional<int64_t> topn_offset_val;
      if (node.kind == PhysicalPlanKind::TOP_N) {
        const auto& topn = static_cast<const PhysicalTopNNode&>(node);
        auto lim_res =
            EvaluateLimitOrOffsetExpr(topn.limit.get(), "LIMIT", ctx.exec_ctx);
        if (!lim_res.ok()) {
          return lim_res.status();
        }
        auto off_res = EvaluateLimitOrOffsetExpr(topn.offset.get(), "OFFSET",
                                                 ctx.exec_ctx);
        if (!off_res.ok()) {
          return off_res.status();
        }
        topn_limit_val = lim_res.value();
        topn_offset_val = off_res.value();
      }

      auto child_res = BuildPipelineChain(*node.children[0], ctx);
      if (!child_res.ok()) {
        return child_res.status();
      }
      LoweredChain child = std::move(child_res).value();
      const bool extra_serial = PlanNodeExprsNeedSerial(&node);

      std::vector<LogicalType> out_types = ExtractSchemaTypes(node.schema);
      LoweredChain out;

      if (node.kind == PhysicalPlanKind::HASH_AGG) {
        const auto& agg = static_cast<const PhysicalHashAggNode&>(node);
        auto state =
            std::make_shared<HashAggState>(ctx.exec_ctx, ctx.telemetry, &node);
        state->output_types = out_types;
        RowCountCallback rcb = [s = state]() {
          return s->ActualOutputRows();
        };
        out = EmitBreaker(ctx, std::move(child),
                          std::make_unique<HashAggSink>(
                              state, ClonePhysicalExprs(agg.group_by),
                              ClonePhysicalAggs(agg.aggregates), ctx.exec_ctx,
                              agg.grouping_sets, agg.grouping_func_args,
                              SanitizeEstimatedRows(node.estimated_rows)),
                          std::make_unique<HashAggSource>(std::move(state),
                                                          std::move(out_types)),
                          &node, extra_serial);
        out.row_count_fn = std::move(rcb);
      } else if (node.kind == PhysicalPlanKind::SORT) {
        const auto& sort = static_cast<const PhysicalSortNode&>(node);
        auto state =
            std::make_shared<SortState>(ctx.exec_ctx, ctx.telemetry, &node);
        RowCountCallback rcb = [s = state]() {
          return s->ActualOutputRows();
        };
        out = EmitBreaker(
            ctx, std::move(child),
            std::make_unique<SortSink>(state, CloneOrderBy(sort.order_by),
                                       out_types, ctx.exec_ctx),
            std::make_unique<SortSource>(std::move(state),
                                         std::move(out_types)),
            &node, extra_serial);
        out.row_count_fn = std::move(rcb);
      } else if (node.kind == PhysicalPlanKind::TOP_N) {
        const auto& topn = static_cast<const PhysicalTopNNode&>(node);
        auto state =
            std::make_shared<TopNState>(topn_limit_val, topn_offset_val,
                                        ctx.exec_ctx, ctx.telemetry, &node);
        RowCountCallback rcb = [s = state]() {
          return s->ActualOutputRows();
        };
        out = EmitBreaker(
            ctx, std::move(child),
            std::make_unique<TopNSink>(state, CloneOrderBy(topn.order_by),
                                       out_types, ctx.exec_ctx),
            std::make_unique<TopNSource>(std::move(state),
                                         std::move(out_types)),
            &node, extra_serial);
        out.row_count_fn = std::move(rcb);
      } else if (node.kind == PhysicalPlanKind::PARTITIONED_TOP_N) {
        const auto& ptn = static_cast<const PhysicalPartitionedTopNNode&>(node);
        std::vector<LogicalType> child_types =
            ExtractSchemaTypes(ptn.children[0]->schema);
        if (ptn.input_presorted) {
          // Single-operator O(1)-RAM streaming pre-sorted mode: append
          // directly onto the active pipeline with zero breaker stage.
          out = std::move(child);
          out.dml_returning_state.reset();
          out.row_count_fn = nullptr;
          out.must_run_serial = true;
          out.ops.push_back(std::make_unique<StreamingPartitionedTopNOp>(
              ptn.func_kind, ptn.limit_k, ClonePhysicalExprs(ptn.partition_by),
              CloneOrderBy(ptn.order_by), std::move(child_types),
              std::move(out_types), ctx.exec_ctx));
          out.op_plans.push_back(&node);
          return out;
        }

        auto state = std::make_shared<PartitionedTopNState>(
            ptn.func_kind, ptn.limit_k, ctx.exec_ctx, ctx.telemetry, &node);
        RowCountCallback rcb = [s = state]() {
          return s->ActualOutputRows();
        };
        out = EmitBreaker(ctx, std::move(child),
                          std::make_unique<PartitionedTopNSink>(
                              state, ClonePhysicalExprs(ptn.partition_by),
                              CloneOrderBy(ptn.order_by),
                              std::move(child_types), ctx.exec_ctx),
                          std::make_unique<PartitionedTopNSource>(
                              std::move(state), std::move(out_types)),
                          &node, extra_serial);
        out.row_count_fn = std::move(rcb);
      } else {
        auto state =
            std::make_shared<DistinctState>(ctx.exec_ctx, ctx.telemetry, &node);
        RowCountCallback rcb = [s = state]() {
          return s->ActualOutputRows();
        };
        out = EmitBreaker(
            ctx, std::move(child),
            std::make_unique<DistinctSink>(state, out_types, ctx.exec_ctx),
            std::make_unique<DistinctSource>(std::move(state),
                                             std::move(out_types)),
            &node, extra_serial);
        out.row_count_fn = std::move(rcb);
      }
      return out;
    }

    default:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "LowerAnalyticsNode: unexpected PhysicalPlanKind");
  }
}

}  // namespace rocksql::pipeline_builder_detail
