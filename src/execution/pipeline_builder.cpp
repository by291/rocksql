// =============================================================================
// execution/pipeline_builder.cpp — PipelineBuilder Orchestrator & Shared Helpers
// =============================================================================
//
// Thin physical-plan-to-`PipelineExecutor` orchestrator coordinating:
//   - `MakeEffectiveExecContext`: statement-scoped context & lazy registries
//   - `RegisterPlanTelemetry` / `IncrementPlanLoops`: EXPLAIN ANALYZE wiring
//   - `BuildPipelineChain`: domain dispatcher across scans, joins, analytics,
//     and set-ops/CTEs/DML
//   - `PipelineBuilder::BuildExecutor` & `PipelineBuilder::BuildSubplanChain`
//
// Concrete operator construction lives in four domain-specific TUs
// (`pipeline_builder_{scans,joins,analytics,setops_dml}.cpp`); this file
// intentionally includes zero `execution/operator.hpp` or concrete operator
// headers.
// =============================================================================

#include "execution/pipeline.hpp"
#include "execution/pipeline_builder_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "planner/physical_expr_visitor.hpp"
#include "execution/expression_executor.hpp"
#include "execution/runtime_filter.hpp"
#include "txn/txn.hpp"

namespace rocksql {

namespace {

// Bitmask of optional statement-scoped `ExecContext` registries actually
// referenced by a compiled `PhysicalPlanNode` tree. Simple OLTP plans leave
// all four flags false, keeping `MakeEffectiveExecContext` down to 1 heap
// allocation instead of 5.
struct PlanRegistryNeeds {
  bool subquery_cache = false;
  bool cte_registry = false;
  bool work_table_registry = false;
  bool runtime_filters = false;
};

void ScanPlanRegistryNeedsRec(const PhysicalPlanNode* node,
                              PlanRegistryNeeds* needs) {
  if (node == nullptr) {
    return;
  }

  switch (node->kind) {
    case PhysicalPlanKind::CTE_ANCHOR:
    case PhysicalPlanKind::CTE_SCAN:
      needs->cte_registry = true;
      break;
    case PhysicalPlanKind::RECURSIVE_UNION:
    case PhysicalPlanKind::WORK_TABLE_SCAN:
      needs->work_table_registry = true;
      break;
    case PhysicalPlanKind::HASH_JOIN: {
      const auto& hj = static_cast<const PhysicalHashJoinNode&>(*node);
      if (!hj.rf_builds.empty()) {
        needs->runtime_filters = true;
      }
      break;
    }
    case PhysicalPlanKind::SEQ_SCAN: {
      const auto& sc = static_cast<const PhysicalSeqScanNode&>(*node);
      if (!sc.rf_probes.empty()) {
        needs->runtime_filters = true;
      }
      break;
    }
    case PhysicalPlanKind::INDEX_SCAN: {
      const auto& isc = static_cast<const PhysicalIndexScanNode&>(*node);
      if (!isc.rf_probes.empty()) {
        needs->runtime_filters = true;
      }
      break;
    }
    case PhysicalPlanKind::MULTI_INDEX_SCAN: {
      const auto& msc = static_cast<const PhysicalMultiIndexScanNode&>(*node);
      if (!msc.rf_probes.empty()) {
        needs->runtime_filters = true;
      }
      break;
    }
    default:
      break;
  }

  if (!needs->subquery_cache) {
    ForEachPhysicalNodeExpr(
        *node,
        [&](const PhysicalExpr& root_expr) {
          if (needs->subquery_cache) {
            return;
          }
          VisitPhysicalExpr(root_expr, [&](const PhysicalExpr& expr) {
            if (expr.kind == PhysicalExprKind::SUBQUERY) {
              needs->subquery_cache = true;
            }
          });
        },
        /*include_epq_predicates=*/true);
  }

  for (const auto& child : node->children) {
    ScanPlanRegistryNeedsRec(child.get(), needs);
  }
}

// Materializes a shared effective `ExecContext` carrying `txn`, `catalog`,
// inherited `params` / `outer_rows`, runtime `QueryExecutionBudget` &
// `QueryMemoryPool` (starting at `L0_OLTP` / `OLTP_SHIELDED` unless inherited
// from an enclosing parent query), and ONLY the statement-scoped registries
// actually referenced by `plan`. Always isolates `runtime_filters` per plan
// execution so nested subplans never collide on `filter_id = 0, 1, ...`.
std::shared_ptr<ExecContext> MakeEffectiveExecContext(
    Transaction* txn, Catalog* catalog, const ExecContext* caller_ctx,
    const PhysicalPlanNode* plan) {
  auto effective = std::make_shared<ExecContext>();
  if (caller_ctx != nullptr) {
    *effective = *caller_ctx;
    effective->state.runtime_filters.reset();
  }

  effective->config.txn =
      (txn != nullptr)
          ? txn
          : (caller_ctx != nullptr ? caller_ctx->config.txn : nullptr);
  effective->services.catalog =
      (catalog != nullptr)
          ? catalog
          : (caller_ctx != nullptr ? caller_ctx->services.catalog : nullptr);

  // Every top-level query enters at `WorkloadTier::L0_OLTP` with
  // `MemoryClass::OLTP_SHIELDED` and demotes dynamically at runtime once
  // scanned rows, CPU time, or spill hooks cross MLFQ thresholds. Nested
  // subqueries, CTEs, and recursive iterations inherit the enclosing parent's
  // `query_memory_pool` and `workload_budget` directly via `*effective = *caller_ctx`.
  const MemoryClass init_mem_class =
      (effective->state.workload_budget != nullptr &&
       effective->state.workload_budget->IsDemoted())
          ? MemoryClass::STANDARD
          : MemoryClass::OLTP_SHIELDED;

  if (effective->services.memory_pool != nullptr &&
      (effective->state.query_memory_pool == nullptr ||
       effective->state.query_memory_pool->root() !=
           effective->services.memory_pool)) {
    effective->state.query_memory_pool = std::make_shared<QueryMemoryPool>(
        effective->services.memory_pool, init_mem_class);
  }

  if (effective->state.workload_budget == nullptr) {
    effective->state.workload_budget = std::make_shared<QueryExecutionBudget>(
        effective->services.scheduler, effective->state.query_memory_pool,
        effective->services.activity, WorkloadTier::L0_OLTP,
        /*cancel_flag=*/nullptr);
  }

  const MemoryClass query_mem_class = effective->MemoryClassForQuery();

  PlanRegistryNeeds needs;
  if (plan != nullptr) {
    ScanPlanRegistryNeedsRec(plan, &needs);
  } else {
    needs.subquery_cache = true;
    needs.cte_registry = true;
    needs.work_table_registry = true;
    needs.runtime_filters = true;
  }

  if (needs.subquery_cache && effective->state.subquery_cache == nullptr) {
    effective->state.subquery_cache =
        (effective->state.query_memory_pool != nullptr)
            ? std::make_shared<SubqueryExecCache>(
                  effective->state.query_memory_pool)
            : std::make_shared<SubqueryExecCache>(
                  effective->services.memory_pool, query_mem_class);
  }
  if (needs.cte_registry && effective->state.cte_registry == nullptr) {
    effective->state.cte_registry = std::make_shared<CteExecRegistry>();
  }
  if (needs.work_table_registry &&
      effective->state.work_table_registry == nullptr) {
    effective->state.work_table_registry =
        std::make_shared<WorkTableRegistry>();
  }
  if (needs.runtime_filters) {
    effective->state.runtime_filters =
        std::make_shared<RuntimeFilterRegistry>();
  }

  return effective;
}

// Pre-registers every node in `plan` (and recursively every precompiled nested
// `InitPlan` / `SubPlan` tree attached to any expression in `plan`) in top-down
// pre-order when telemetry is enabled.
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
      [telemetry](const PhysicalExpr& expr) {
        VisitPhysicalExpr(expr, [telemetry](const PhysicalExpr& e) {
          if (e.kind == PhysicalExprKind::SUBQUERY) {
            const auto& sub = static_cast<const PhysicalSubqueryExpr&>(e);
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
      // INLJ inner probe, DependentJoin inner branch, and RecursiveUnion terms
      // increment their own loop counts dynamically per invocation.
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
// (stopping before nested subplans, INLJ/DependentJoin inner probes, and
// `RECURSIVE_UNION` terms).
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
  std::vector<size_t> root_deps;
  bool root_must_serial = false;
};

Status BuildRootComponents(const PhysicalPlanNode& plan,
                           pipeline_builder_detail::LowerChainContext& ctx,
                           RootPipelineComponents* out, bool discard_results) {
  switch (plan.kind) {
    case PhysicalPlanKind::INSERT:
    case PhysicalPlanKind::UPDATE:
    case PhysicalPlanKind::DELETE: {
      if (plan.children.size() != 1 || plan.children[0] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: root DML node expected 1 child");
      }

      auto child_res =
          pipeline_builder_detail::BuildPipelineChain(*plan.children[0], ctx);
      if (!child_res.ok()) {
        return child_res.status();
      }
      pipeline_builder_detail::LoweredChain child =
          std::move(child_res).value();

      auto dml_res = pipeline_builder_detail::BuildDmlSink(
          plan, /*with_returning=*/false, ctx);
      if (!dml_res.ok()) {
        return dml_res.status();
      }
      pipeline_builder_detail::DmlSinkBuildResult dml =
          std::move(dml_res).value();

      out->source = std::move(child.source);
      out->source_plan = child.source_plan;
      out->ops = std::move(child.ops);
      out->op_plans = std::move(child.op_plans);
      out->empty_build_guards = std::move(child.guards);
      out->root_deps = std::move(child.direct_deps);
      out->root_must_serial = true;
      out->insert_sink = dml.insert_sink;
      out->update_sink = dml.update_sink;
      out->delete_sink = dml.delete_sink;
      out->sink = std::move(dml.sink);
      out->sink_plan = &plan;
      return Status::Ok();
    }

    case PhysicalPlanKind::CTE_ANCHOR: {
      const auto& anc = static_cast<const PhysicalCteAnchorNode&>(plan);
      if (Status st =
              pipeline_builder_detail::MaterializeCteAnchorProducer(anc, ctx);
          !st.ok()) {
        return st;
      }

      // Recurse into `BuildRootComponents` so consumer plans rooted at
      // non-`RETURNING` DML (`INSERT` / `UPDATE` / `DELETE`) wire their DML
      // sinks cleanly without falling through `BuildPipelineChain`.
      return BuildRootComponents(*anc.children[1], ctx, out, discard_results);
    }

    default: {
      auto chain_res = pipeline_builder_detail::BuildPipelineChain(plan, ctx);
      if (!chain_res.ok()) {
        return chain_res.status();
      }
      pipeline_builder_detail::LoweredChain chain =
          std::move(chain_res).value();

      out->source = std::move(chain.source);
      out->source_plan = chain.source_plan;
      out->ops = std::move(chain.ops);
      out->op_plans = std::move(chain.op_plans);
      out->dml_returning_state = std::move(chain.dml_returning_state);
      out->empty_build_guards = std::move(chain.guards);
      out->root_deps = std::move(chain.direct_deps);
      out->root_must_serial = chain.must_run_serial;

      auto s = std::make_unique<QueryResultSink>(ctx.exec_ctx, discard_results);
      out->result_sink = s.get();
      out->sink = std::move(s);
      out->sink_plan = nullptr;
      return Status::Ok();
    }
  }
}

}  // namespace

// =============================================================================
// Shared Lowering Helpers (`rocksql::pipeline_builder_detail`)
// =============================================================================

namespace pipeline_builder_detail {

void AddUniqueDep(std::vector<size_t>* deps, size_t stage_idx) {
  if (deps == nullptr) {
    return;
  }
  if (std::find(deps->begin(), deps->end(), stage_idx) == deps->end()) {
    deps->push_back(stage_idx);
  }
}

void MergeUniqueDeps(std::vector<size_t>* dst, const std::vector<size_t>& src) {
  if (dst == nullptr) {
    return;
  }
  for (size_t idx : src) {
    AddUniqueDep(dst, idx);
  }
}

void AddRfProbeDeps(const std::vector<RuntimeFilterProbeSpec>& rf_probes,
                    const DagBuildContext* dag, std::vector<size_t>* out_deps) {
  if (dag == nullptr || out_deps == nullptr) {
    return;
  }
  for (const RuntimeFilterProbeSpec& probe : rf_probes) {
    auto it = dag->rf_producer_stage.find(probe.filter_id);
    if (it != dag->rf_producer_stage.end()) {
      AddUniqueDep(out_deps, it->second);
    }
  }
}

void CollectSubtreeLazyDeps(const PhysicalPlanNode& root,
                            const DagBuildContext* dag,
                            std::vector<size_t>* out_deps) {
  if (dag == nullptr || out_deps == nullptr) {
    return;
  }

  switch (root.kind) {
    case PhysicalPlanKind::SEQ_SCAN:
      AddRfProbeDeps(static_cast<const PhysicalSeqScanNode&>(root).rf_probes,
                     dag, out_deps);
      break;
    case PhysicalPlanKind::INDEX_SCAN:
      AddRfProbeDeps(static_cast<const PhysicalIndexScanNode&>(root).rf_probes,
                     dag, out_deps);
      break;
    case PhysicalPlanKind::MULTI_INDEX_SCAN:
      AddRfProbeDeps(
          static_cast<const PhysicalMultiIndexScanNode&>(root).rf_probes, dag,
          out_deps);
      break;
    case PhysicalPlanKind::CTE_SCAN: {
      const auto& cs = static_cast<const PhysicalCteScanNode&>(root);
      auto it = dag->cte_producer_stage.find(cs.cte_id);
      if (it != dag->cte_producer_stage.end()) {
        AddUniqueDep(out_deps, it->second);
      }
      break;
    }
    default:
      break;
  }

  for (const auto& child : root.children) {
    if (child != nullptr) {
      CollectSubtreeLazyDeps(*child, dag, out_deps);
    }
  }
}

size_t AppendPipelineStage(LowerChainContext& ctx,
                           std::unique_ptr<Pipeline> pipe,
                           std::vector<size_t> deps, bool must_run_serial,
                           bool is_hash_join_build) {
  const size_t stage_idx = ctx.pipelines->size();
  ctx.pipelines->push_back(std::move(pipe));

  if (ctx.dag != nullptr && ctx.dag->stage_meta != nullptr) {
    std::vector<size_t> clean_deps;
    clean_deps.reserve(deps.size());
    for (size_t d : deps) {
      if (d < stage_idx) {
        AddUniqueDep(&clean_deps, d);
      }
    }
    ctx.dag->stage_meta->push_back(PipelineExecutor::StageMeta{
        std::move(clean_deps), must_run_serial || ctx.dag->txn_forces_serial,
        is_hash_join_build});
  }
  return stage_idx;
}

LoweredChain EmitBreaker(LowerChainContext& ctx, LoweredChain child,
                         std::unique_ptr<PhysicalSink> sink,
                         std::unique_ptr<PhysicalSource> downstream_source,
                         const PhysicalPlanNode* breaker_plan,
                         bool extra_must_serial, bool is_hash_join_build) {
  auto p = std::make_unique<Pipeline>(
      std::move(child.source), std::move(child.ops), std::move(sink),
      child.source_plan, std::move(child.op_plans), breaker_plan, ctx.telemetry,
      ctx.exec_ctx);
  for (auto& g : child.guards) {
    p->AddEmptyBuildGuard(std::move(g.state), g.plan_node, g.guarded_op_idx);
  }

  const size_t stage_idx = AppendPipelineStage(
      ctx, std::move(p), std::move(child.direct_deps),
      child.must_run_serial || extra_must_serial, is_hash_join_build);

  LoweredChain out;
  out.source = std::move(downstream_source);
  out.source_plan = breaker_plan;
  AddUniqueDep(&out.direct_deps, stage_idx);
  return out;
}

std::vector<std::unique_ptr<PhysicalExpr>> ClonePhysicalExprs(
    const std::vector<std::unique_ptr<PhysicalExpr>>& exprs) {
  std::vector<std::unique_ptr<PhysicalExpr>> cloned;
  cloned.reserve(exprs.size());
  for (const auto& e : exprs) {
    cloned.push_back(e ? e->Clone() : nullptr);
  }
  return cloned;
}

std::vector<PhysicalAggSpec> ClonePhysicalAggs(
    const std::vector<PhysicalAggSpec>& aggs) {
  std::vector<PhysicalAggSpec> cloned;
  cloned.reserve(aggs.size());
  for (const auto& a : aggs) {
    cloned.push_back(a.Clone());
  }
  return cloned;
}

std::vector<PhysicalOrderByItem> CloneOrderBy(
    const std::vector<PhysicalOrderByItem>& items) {
  std::vector<PhysicalOrderByItem> cloned;
  cloned.reserve(items.size());
  for (const PhysicalOrderByItem& ob : items) {
    cloned.push_back(PhysicalOrderByItem{
        ob.expr ? ob.expr->Clone() : nullptr,
        ob.is_desc,
        ob.nulls_first,
    });
  }
  return cloned;
}

Result<std::optional<int64_t>> EvaluateLimitOrOffsetExpr(
    const PhysicalExpr* expr, std::string_view clause_name,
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
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "argument of " + std::string(clause_name) +
                             " must be type bigint, not type " +
                             val.Type().Name());
  }

  if (count < 0) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         std::string(clause_name) + " must not be negative");
  }

  return std::optional<int64_t>{count};
}

bool PlanNodeExprsNeedSerial(const PhysicalPlanNode* node) noexcept {
  if (node == nullptr) {
    return false;
  }

  bool serial = false;
  ForEachPhysicalNodeExpr(
      *node,
      [&serial](const PhysicalExpr& expr) {
        if (serial) {
          return;
        }
        VisitPhysicalExpr(expr, [&serial](const PhysicalExpr& e) {
          if (serial) {
            return;
          }
          if (e.kind == PhysicalExprKind::SUBQUERY) {
            serial = true;
            return;
          }
          if (e.kind == PhysicalExprKind::SCALAR_FUNC) {
            const auto& sf = static_cast<const PhysicalScalarFuncExpr&>(e);
            if (sf.func != nullptr &&
                sf.func->volatility == FunctionVolatility::VOLATILE) {
              serial = true;
            }
          }
        });
      },
      /*include_epq_predicates=*/false);
  return serial;
}

Result<LoweredChain> BuildPipelineChain(const PhysicalPlanNode& node,
                                        LowerChainContext& ctx) {
  switch (node.kind) {
    case PhysicalPlanKind::SEQ_SCAN:
    case PhysicalPlanKind::VIRTUAL_SCAN:
    case PhysicalPlanKind::INDEX_SCAN:
    case PhysicalPlanKind::MULTI_INDEX_SCAN:
    case PhysicalPlanKind::VALUES:
    case PhysicalPlanKind::TABLE_FUNC:
    case PhysicalPlanKind::FILTER:
    case PhysicalPlanKind::PROJECTION:
    case PhysicalPlanKind::LIMIT:
    case PhysicalPlanKind::LOCK_ROWS:
      return LowerScanOrStreamingNode(node, ctx);

    case PhysicalPlanKind::HASH_JOIN:
    case PhysicalPlanKind::RANGE_JOIN:
    case PhysicalPlanKind::ASOF_JOIN:
    case PhysicalPlanKind::MERGE_JOIN:
    case PhysicalPlanKind::NESTED_LOOP_JOIN:
    case PhysicalPlanKind::DEPENDENT_JOIN:
    case PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN:
      return LowerJoinNode(node, ctx);

    case PhysicalPlanKind::WINDOW:
    case PhysicalPlanKind::STREAM_AGG:
    case PhysicalPlanKind::SORTED_DISTINCT:
    case PhysicalPlanKind::HASH_AGG:
    case PhysicalPlanKind::SORT:
    case PhysicalPlanKind::TOP_N:
    case PhysicalPlanKind::PARTITIONED_TOP_N:
    case PhysicalPlanKind::DISTINCT:
      return LowerAnalyticsNode(node, ctx);

    case PhysicalPlanKind::UNION:
    case PhysicalPlanKind::SET_OP:
    case PhysicalPlanKind::CTE_ANCHOR:
    case PhysicalPlanKind::CTE_SCAN:
    case PhysicalPlanKind::RECURSIVE_UNION:
    case PhysicalPlanKind::WORK_TABLE_SCAN:
    case PhysicalPlanKind::INSERT:
    case PhysicalPlanKind::UPDATE:
    case PhysicalPlanKind::DELETE:
      return LowerSetOpOrCteOrDmlNode(node, ctx);
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "PipelineBuilder: unknown PhysicalPlanKind");
}

}  // namespace pipeline_builder_detail

// =============================================================================
// PipelineBuilder Public Entrypoints
// =============================================================================

Result<std::unique_ptr<PipelineExecutor>> PipelineBuilder::BuildExecutor(
    const PhysicalPlanNode& plan, Transaction* txn, Catalog* catalog,
    bool collect_telemetry, const ExecContext* exec_ctx, bool discard_results) {
  // Declare `owned_telemetry` BEFORE `effective_ctx` so any early error return
  // destroys `effective_ctx` (and `cte_registry` / `CteMaterializeState`
  // destructors calling `ReportTelemetry()`) strictly before `owned_telemetry`
  // is freed, matching `PipelineExecutor`'s member destruction order.
  std::unique_ptr<detail::PipelineTelemetryTable> owned_telemetry;
  detail::PipelineTelemetryTable* active_telemetry = nullptr;

  std::shared_ptr<ExecContext> effective_ctx =
      MakeEffectiveExecContext(txn, catalog, exec_ctx, &plan);

  // Three telemetry modes: borrowed (nested subplan), owned (top-level EXPLAIN
  // ANALYZE), or disabled (explicitly null out inherited pointer).
  if (collect_telemetry && exec_ctx != nullptr &&
      exec_ctx->state.telemetry != nullptr) {
    active_telemetry = exec_ctx->state.telemetry;
    IncrementPlanLoops(plan, active_telemetry);
  } else if (collect_telemetry) {
    owned_telemetry = std::make_unique<detail::PipelineTelemetryTable>();
    active_telemetry = owned_telemetry.get();
    effective_ctx->state.telemetry = active_telemetry;
    RegisterPlanTelemetry(plan, active_telemetry, /*increment_loops=*/true);
  } else {
    effective_ctx->state.telemetry = nullptr;
  }

  std::vector<std::unique_ptr<Pipeline>> pipelines;
  std::vector<PipelineExecutor::StageMeta> stage_meta;
  pipeline_builder_detail::DagBuildContext dag;
  dag.stage_meta = &stage_meta;
  dag.txn_forces_serial =
      (txn != nullptr && txn->has_uncommitted_statement_writes()) ||
      (effective_ctx->config.max_parallel_workers <= 1);

  pipeline_builder_detail::LowerChainContext lctx;
  lctx.txn = txn;
  lctx.catalog = catalog;
  lctx.exec_ctx = effective_ctx.get();
  lctx.telemetry = active_telemetry;
  lctx.pipelines = &pipelines;
  lctx.dag = &dag;

  RootPipelineComponents root;
  if (Status st = BuildRootComponents(plan, lctx, &root, discard_results);
      !st.ok()) {
    return st;
  }

  {
    auto root_pipe = std::make_unique<Pipeline>(
        std::move(root.source), std::move(root.ops), std::move(root.sink),
        root.source_plan, std::move(root.op_plans), root.sink_plan,
        active_telemetry, effective_ctx.get());
    for (auto& g : root.empty_build_guards) {
      root_pipe->AddEmptyBuildGuard(std::move(g.state), g.plan_node,
                                    g.guarded_op_idx);
    }
    pipeline_builder_detail::AppendPipelineStage(
        lctx, std::move(root_pipe), std::move(root.root_deps),
        root.root_must_serial, /*is_hash_join_build=*/false);
  }

  std::vector<PipelineExecutor::PipelineStage> stages;
  stages.reserve(pipelines.size());
  for (size_t i = 0; i < pipelines.size(); ++i) {
    stages.push_back(PipelineExecutor::PipelineStage{
        std::move(pipelines[i]), std::move(stage_meta[i].deps),
        stage_meta[i].must_run_serial, stage_meta[i].is_hash_join_build});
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
      std::move(stages), std::move(owned_telemetry), active_telemetry,
      std::move(effective_ctx), effective_root->kind, effective_root,
      root.result_sink, root.insert_sink, root.update_sink, root.delete_sink,
      std::move(root.dml_returning_state));
}

Status PipelineBuilder::BuildSubplanChain(
    const PhysicalPlanNode& node, Transaction* txn, const ExecContext* exec_ctx,
    detail::PipelineTelemetryTable* telemetry,
    std::vector<std::unique_ptr<Pipeline>>* dep_pipelines,
    std::unique_ptr<PhysicalSource>* out_source,
    const PhysicalPlanNode** out_source_plan,
    std::vector<std::unique_ptr<PhysicalOperator>>* out_operators,
    std::vector<const PhysicalPlanNode*>* out_op_plans,
    std::vector<Pipeline::EmptyBuildGuard>* out_guards) {
  pipeline_builder_detail::LowerChainContext lctx;
  lctx.txn = txn;
  lctx.catalog = (exec_ctx != nullptr) ? exec_ctx->services.catalog : nullptr;
  lctx.exec_ctx = exec_ctx;
  lctx.telemetry = telemetry;
  lctx.pipelines = dep_pipelines;
  lctx.dag = nullptr;

  auto chain_res = pipeline_builder_detail::BuildPipelineChain(node, lctx);
  if (!chain_res.ok()) {
    return chain_res.status();
  }
  pipeline_builder_detail::LoweredChain chain = std::move(chain_res).value();

  if (out_source != nullptr) {
    *out_source = std::move(chain.source);
  }
  if (out_source_plan != nullptr) {
    *out_source_plan = chain.source_plan;
  }
  if (out_operators != nullptr) {
    *out_operators = std::move(chain.ops);
  }
  if (out_op_plans != nullptr) {
    *out_op_plans = std::move(chain.op_plans);
  }
  if (out_guards != nullptr) {
    *out_guards = std::move(chain.guards);
  }
  return Status::Ok();
}

}  // namespace rocksql
