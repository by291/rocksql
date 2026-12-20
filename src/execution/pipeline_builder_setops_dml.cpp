// =============================================================================
// execution/pipeline_builder_setops_dml.cpp — SetOps, CTEs & DML Lowering
// =============================================================================
//
// Lowers:
//   - Set operations: `UNION` (lock-free parallel branch DAG), `SET_OP`
//   - CTEs & recursion: `CTE_ANCHOR` (shared `MaterializeCteAnchorProducer`),
//     `CTE_SCAN`, `RECURSIVE_UNION`, `WORK_TABLE_SCAN`
//   - DML sinks: unified `BuildDmlSink()` serving both root non-`RETURNING`
//     DML and interior `INSERT`/`UPDATE`/`DELETE ... RETURNING` breakers
// =============================================================================

#include "execution/pipeline_builder_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "execution/operators/cte_subquery_operators.hpp"
#include "execution/operators/dml_operators.hpp"
#include "execution/operators/partition_dml.hpp"
#include "execution/operators/scan_operators.hpp"
#include "execution/operators/window_setop_operators.hpp"
#include "execution/tuple_utils.hpp"

namespace rocksql::pipeline_builder_detail {

Result<DmlSinkBuildResult> BuildDmlSink(const PhysicalPlanNode& dml_node,
                                        bool with_returning,
                                        LowerChainContext& ctx) {
  DmlSinkBuildResult res;

  std::shared_ptr<DmlReturningState> ret_state;
  if (with_returning) {
    ret_state = std::make_shared<DmlReturningState>(
        ExtractSchemaTypes(dml_node.schema), ctx.exec_ctx, ctx.telemetry,
        &dml_node);
    res.returning_state = ret_state;
  }

  Catalog* effective_catalog =
      (ctx.catalog != nullptr)
          ? ctx.catalog
          : (ctx.exec_ctx != nullptr ? ctx.exec_ctx->services.catalog
                                     : nullptr);

  if (dml_node.kind == PhysicalPlanKind::INSERT) {
    const auto& ins = static_cast<const PhysicalInsertNode&>(dml_node);
    std::optional<PhysicalOnConflict> oc;
    if (ins.on_conflict.has_value()) {
      oc = ins.on_conflict->Clone();
    }
    std::vector<PhysicalCheckConstraint> checks;
    checks.reserve(ins.check_constraints.size());
    for (const PhysicalCheckConstraint& chk : ins.check_constraints) {
      checks.push_back(chk.Clone());
    }
    std::vector<CompiledGeneratedCol> gen_cols;
    gen_cols.reserve(ins.generated_cols.size());
    for (const CompiledGeneratedCol& gc : ins.generated_cols) {
      gen_cols.push_back(gc.Clone());
    }
    std::vector<CompiledInlineIndex> inline_idxs;
    inline_idxs.reserve(ins.inline_indexes.size());
    for (const CompiledInlineIndex& idx : ins.inline_indexes) {
      inline_idxs.push_back(idx.Clone());
    }

    std::unique_ptr<PhysicalSink> s;
    if (ins.table != nullptr && ins.table->IsPartitionedParent()) {
      s = std::make_unique<PhysicalPartitionInsert>(
          ins.table, ctx.txn, effective_catalog, ret_state, std::move(oc),
          ctx.exec_ctx, std::move(checks), ins.fk_cascade_exprs,
          std::move(gen_cols), std::move(inline_idxs));
    } else {
      s = std::make_unique<PhysicalInsert>(
          ins.table, ctx.txn, effective_catalog, ret_state, std::move(oc),
          ctx.exec_ctx, std::move(checks), ins.fk_cascade_exprs,
          std::move(gen_cols), std::move(inline_idxs));
    }
    if (!with_returning) {
      res.insert_sink = s.get();
    }
    res.sink = std::move(s);
    return res;
  }

  if (dml_node.kind == PhysicalPlanKind::UPDATE) {
    const auto& upd = static_cast<const PhysicalUpdateNode&>(dml_node);
    std::vector<PhysicalUpdateAssignment> assigns;
    assigns.reserve(upd.assignments.size());
    for (const PhysicalUpdateAssignment& a : upd.assignments) {
      assigns.push_back(PhysicalUpdateAssignment{
          a.col_idx, a.value ? a.value->Clone() : nullptr});
    }
    std::vector<PhysicalCheckConstraint> checks;
    checks.reserve(upd.check_constraints.size());
    for (const PhysicalCheckConstraint& chk : upd.check_constraints) {
      checks.push_back(chk.Clone());
    }
    std::vector<CompiledGeneratedCol> gen_cols;
    gen_cols.reserve(upd.generated_cols.size());
    for (const CompiledGeneratedCol& gc : upd.generated_cols) {
      gen_cols.push_back(gc.Clone());
    }
    std::vector<CompiledInlineIndex> inline_idxs;
    inline_idxs.reserve(upd.inline_indexes.size());
    for (const CompiledInlineIndex& idx : upd.inline_indexes) {
      inline_idxs.push_back(idx.Clone());
    }

    std::unique_ptr<PhysicalSink> s;
    if (upd.table != nullptr && upd.table->IsPartitionedParent()) {
      s = std::make_unique<PhysicalPartitionUpdate>(
          upd.table, upd.partition_id_col_slot, std::move(assigns), ctx.txn,
          upd.where_predicate ? upd.where_predicate->Clone() : nullptr,
          ctx.exec_ctx, ret_state, upd.has_from_clause, upd.target_col_slots,
          upd.extra_returning_col_slots, std::move(checks), effective_catalog,
          upd.fk_cascade_exprs, std::move(gen_cols), std::move(inline_idxs));
    } else {
      s = std::make_unique<PhysicalUpdate>(
          upd.table, std::move(assigns), ctx.txn,
          upd.where_predicate ? upd.where_predicate->Clone() : nullptr,
          ctx.exec_ctx, ret_state, upd.has_from_clause, upd.target_col_slots,
          upd.extra_returning_col_slots, std::move(checks), effective_catalog,
          upd.fk_cascade_exprs, std::move(gen_cols), std::move(inline_idxs),
          upd.skip_detoast_columns);
    }
    if (!with_returning) {
      res.update_sink = s.get();
    }
    res.sink = std::move(s);
    return res;
  }

  if (dml_node.kind == PhysicalPlanKind::DELETE) {
    const auto& del = static_cast<const PhysicalDeleteNode&>(dml_node);
    std::vector<CompiledInlineIndex> inline_idxs;
    inline_idxs.reserve(del.inline_indexes.size());
    for (const CompiledInlineIndex& idx : del.inline_indexes) {
      inline_idxs.push_back(idx.Clone());
    }
    std::unique_ptr<PhysicalSink> s;
    if (del.table != nullptr && del.table->IsPartitionedParent()) {
      s = std::make_unique<PhysicalPartitionDelete>(
          del.table, del.partition_id_col_slot, ctx.txn,
          del.where_predicate ? del.where_predicate->Clone() : nullptr,
          ctx.exec_ctx, ret_state, del.has_from_clause, del.target_col_slots,
          del.extra_returning_col_slots, effective_catalog,
          del.fk_cascade_exprs, std::move(inline_idxs));
    } else {
      s = std::make_unique<PhysicalDelete>(
          del.table, ctx.txn,
          del.where_predicate ? del.where_predicate->Clone() : nullptr,
          ctx.exec_ctx, ret_state, del.has_from_clause, del.target_col_slots,
          del.extra_returning_col_slots, effective_catalog,
          del.fk_cascade_exprs, std::move(inline_idxs));
    }
    if (!with_returning) {
      res.delete_sink = s.get();
    }
    res.sink = std::move(s);
    return res;
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "BuildDmlSink: unexpected PhysicalPlanKind");
}

Status MaterializeCteAnchorProducer(const PhysicalCteAnchorNode& anchor,
                                    LowerChainContext& ctx) {
  if (anchor.children.size() != 2 || anchor.children[0] == nullptr ||
      anchor.children[1] == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PipelineBuilder: PhysicalCteAnchorNode expected 2 children");
  }
  if (ctx.exec_ctx == nullptr || ctx.exec_ctx->state.cte_registry == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PipelineBuilder: CTE_ANCHOR missing ExecContext cte_registry");
  }

  std::vector<LogicalType> prod_types =
      ExtractSchemaTypes(anchor.children[0]->schema);
  auto state = std::make_shared<CteMaterializeState>(
      std::move(prod_types), ctx.exec_ctx, ctx.telemetry, &anchor);

  auto prod_res = BuildPipelineChain(*anchor.children[0], ctx);
  if (!prod_res.ok()) {
    return prod_res.status();
  }
  LoweredChain pc = std::move(prod_res).value();

  auto prod_pipe = std::make_unique<Pipeline>(
      std::move(pc.source), std::move(pc.ops),
      std::make_unique<CteMaterializeSink>(state, ctx.exec_ctx), pc.source_plan,
      std::move(pc.op_plans), &anchor, ctx.telemetry, ctx.exec_ctx);
  for (auto& g : pc.guards) {
    prod_pipe->AddEmptyBuildGuard(std::move(g.state), g.plan_node,
                                  g.guarded_op_idx);
  }

  const size_t prod_idx = AppendPipelineStage(
      ctx, std::move(prod_pipe), pc.direct_deps, pc.must_run_serial,
      /*is_hash_join_build=*/false);
  if (ctx.dag != nullptr) {
    ctx.dag->cte_producer_stage[anchor.cte_id] = prod_idx;
  }

  // Always overwrite (never `try_emplace`) so repeated executions inside
  // correlated subqueries or recursive terms never observe stale buffers.
  (*ctx.exec_ctx->state.cte_registry)[anchor.cte_id] = std::move(state);
  return Status::Ok();
}

Result<LoweredChain> LowerSetOpOrCteOrDmlNode(const PhysicalPlanNode& node,
                                              LowerChainContext& ctx) {
  switch (node.kind) {
    case PhysicalPlanKind::UNION: {
      if (node.children.size() != 2 || node.children[0] == nullptr ||
          node.children[1] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalUnionNode expected 2 children");
      }

      std::vector<LogicalType> out_types = ExtractSchemaTypes(node.schema);
      auto state = std::make_shared<UnionState>(out_types, ctx.exec_ctx,
                                                ctx.telemetry, &node);
      state->InitBranches(static_cast<uint32_t>(node.children.size()));

      LoweredChain out;

      // Materialize each branch lock-free into its own `BranchBuffer` slot so
      // sibling UNION branches have disjoint DAG deps and execute concurrently
      // while `UnionSource` preserves deterministic `0 .. B-1` branch order.
      for (size_t branch = 0; branch < node.children.size(); ++branch) {
        auto br_res = BuildPipelineChain(*node.children[branch], ctx);
        if (!br_res.ok()) {
          return br_res.status();
        }
        LoweredChain bc = std::move(br_res).value();

        auto branch_pipe = std::make_unique<Pipeline>(
            std::move(bc.source), std::move(bc.ops),
            std::make_unique<UnionSink>(
                state, static_cast<uint32_t>(branch),
                static_cast<uint32_t>(node.children.size())),
            bc.source_plan, std::move(bc.op_plans), &node, ctx.telemetry,
            ctx.exec_ctx);
        for (auto& g : bc.guards) {
          branch_pipe->AddEmptyBuildGuard(std::move(g.state), g.plan_node,
                                          g.guarded_op_idx);
        }
        const size_t b_idx = AppendPipelineStage(
            ctx, std::move(branch_pipe), bc.direct_deps, bc.must_run_serial,
            /*is_hash_join_build=*/false);
        AddUniqueDep(&out.direct_deps, b_idx);
      }

      out.row_count_fn = [s = state]() {
        return s->ActualOutputRows();
      };
      out.source =
          std::make_unique<UnionSource>(std::move(state), std::move(out_types));
      out.source_plan = &node;
      return out;
    }

    case PhysicalPlanKind::SET_OP: {
      if (node.children.size() != 2 || node.children[0] == nullptr ||
          node.children[1] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalSetOpNode expected 2 children");
      }

      const auto& set_op = static_cast<const PhysicalSetOpNode&>(node);
      std::vector<LogicalType> out_types = ExtractSchemaTypes(node.schema);
      auto state = std::make_shared<SetOpState>(
          set_op.op, out_types, ctx.exec_ctx, ctx.telemetry, &node);

      LoweredChain out;

      // Materialize left (`is_right = false`) then probe/partition right
      // (`is_right = true`) into shared `SetOpState` before streaming matches.
      // Right branch strictly depends on left branch stage index.
      size_t left_stage_idx = 0;
      for (size_t branch = 0; branch < 2; ++branch) {
        auto br_res = BuildPipelineChain(*node.children[branch], ctx);
        if (!br_res.ok()) {
          return br_res.status();
        }
        LoweredChain bc = std::move(br_res).value();
        if (branch == 1) {
          AddUniqueDep(&bc.direct_deps, left_stage_idx);
        }

        auto branch_pipe = std::make_unique<Pipeline>(
            std::move(bc.source), std::move(bc.ops),
            std::make_unique<SetOpSink>(state, /*is_right=*/branch == 1,
                                        ctx.exec_ctx),
            bc.source_plan, std::move(bc.op_plans), &node, ctx.telemetry,
            ctx.exec_ctx);
        for (auto& g : bc.guards) {
          branch_pipe->AddEmptyBuildGuard(std::move(g.state), g.plan_node,
                                          g.guarded_op_idx);
        }
        const size_t b_idx = AppendPipelineStage(
            ctx, std::move(branch_pipe), bc.direct_deps, bc.must_run_serial,
            /*is_hash_join_build=*/false);
        if (branch == 0) {
          left_stage_idx = b_idx;
        } else {
          AddUniqueDep(&out.direct_deps, b_idx);
        }
      }

      out.row_count_fn = [s = state]() {
        return s->ActualOutputRows();
      };
      out.source =
          std::make_unique<SetOpSource>(std::move(state), std::move(out_types));
      out.source_plan = &node;
      return out;
    }

    case PhysicalPlanKind::CTE_ANCHOR: {
      const auto& anc = static_cast<const PhysicalCteAnchorNode&>(node);
      if (Status st = MaterializeCteAnchorProducer(anc, ctx); !st.ok()) {
        return st;
      }
      return BuildPipelineChain(*anc.children[1], ctx);
    }

    case PhysicalPlanKind::CTE_SCAN: {
      const auto& cs = static_cast<const PhysicalCteScanNode&>(node);
      LoweredChain out;

      if (ctx.dag != nullptr) {
        auto it = ctx.dag->cte_producer_stage.find(cs.cte_id);
        if (it != ctx.dag->cte_producer_stage.end()) {
          AddUniqueDep(&out.direct_deps, it->second);
        }
      }

      if (ctx.exec_ctx != nullptr &&
          ctx.exec_ctx->state.cte_registry != nullptr) {
        auto it = ctx.exec_ctx->state.cte_registry->find(cs.cte_id);
        if (it != ctx.exec_ctx->state.cte_registry->end() &&
            it->second != nullptr) {
          std::shared_ptr<CteMaterializeState> cte_state = it->second;
          out.row_count_fn = [s = std::move(cte_state)]() {
            return s->ActualOutputRows();
          };
        }
      }

      out.source = std::make_unique<CteScanSource>(
          cs.cte_id, ExtractSchemaTypes(cs.schema), ctx.exec_ctx);
      out.source_plan = &node;
      return out;
    }

    case PhysicalPlanKind::RECURSIVE_UNION: {
      if (node.children.size() != 2 || node.children[0] == nullptr ||
          node.children[1] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalRecursiveUnionNode expected 2 children");
      }

      const auto& ru = static_cast<const PhysicalRecursiveUnionNode&>(node);
      Catalog* cat = (ctx.exec_ctx != nullptr) ? ctx.exec_ctx->services.catalog
                                               : ctx.catalog;
      LoweredChain out;
      out.must_run_serial = true;
      out.source = std::make_unique<RecursiveUnionSource>(
          ru.cte_id, ru.union_all, ExtractSchemaTypes(ru.schema),
          ru.children[0].get(), ru.children[1].get(), &node, ctx.txn, cat,
          ctx.telemetry, ctx.exec_ctx);
      out.source_plan = &node;
      return out;
    }

    case PhysicalPlanKind::WORK_TABLE_SCAN: {
      const auto& wt = static_cast<const PhysicalWorkTableScanNode&>(node);
      LoweredChain out;
      out.must_run_serial = true;
      out.source = std::make_unique<WorkTableScanSource>(
          wt.cte_id, ExtractSchemaTypes(wt.schema), ctx.exec_ctx);
      out.source_plan = &node;
      return out;
    }

    case PhysicalPlanKind::INSERT:
    case PhysicalPlanKind::UPDATE:
    case PhysicalPlanKind::DELETE: {
      // Interior DML nodes appear ONLY when `has_returning == true`
      // (`Projection(returning) -> Insert/Update/Delete`). Lower as a breaker
      // feeding `DmlReturningState -> DmlReturningSource`.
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
      if (ctx.pipelines == nullptr) {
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

      auto child_res = BuildPipelineChain(*node.children[0], ctx);
      if (!child_res.ok()) {
        return child_res.status();
      }
      LoweredChain child = std::move(child_res).value();

      auto dml_res = BuildDmlSink(node, /*with_returning=*/true, ctx);
      if (!dml_res.ok()) {
        return dml_res.status();
      }
      DmlSinkBuildResult dml = std::move(dml_res).value();

      std::shared_ptr<DmlReturningState> ret_state = dml.returning_state;
      // DML write stage MUST run serially (`extra_must_serial = true`).
      LoweredChain out =
          EmitBreaker(ctx, std::move(child), std::move(dml.sink),
                      std::make_unique<DmlReturningSource>(ret_state), &node,
                      /*extra_must_serial=*/true);
      out.dml_returning_state = std::move(ret_state);
      return out;
    }

    default:
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "LowerSetOpOrCteOrDmlNode: unexpected PhysicalPlanKind");
  }
}

}  // namespace rocksql::pipeline_builder_detail
