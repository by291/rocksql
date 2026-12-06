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
#include "execution/operator.hpp"
#include "txn/txn.hpp"

#include "execution/olap_admission_gate.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "execution/aqe_safety_gates.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "execution/expression_executor.hpp"
#include "execution/runtime_filter.hpp"
#include "execution/tuple_utils.hpp"

namespace rocksql {

namespace {

// Bitmask of optional statement-scoped `ExecContext` registries actually
// referenced by a compiled `PhysicalPlanNode` tree (Phase 6.2 H6.3). Simple
// OLTP plans (point lookup, single-table DML, small LIMIT) leave all four flags
// false, dropping `MakeEffectiveExecContext` from 5 `std::make_shared` heap
// allocations down to 1.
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
        [&](const BoundExpr& root_expr) {
          if (needs->subquery_cache) {
            return;
          }
          VisitBoundExpr(root_expr, [&](const BoundExpr& expr) {
            if (expr.kind == BoundExprKind::SUBQUERY) {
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
// inherited `params` / `outer_rows`, early OLAP/OLTP memory-class tagging, and
// ONLY the statement-scoped registries actually referenced by `plan`
// (Phase 6.2 H6.3 / Phase 6.3 H7.2). Reuses the caller's `subquery_cache` /
// `cte_registry` / `work_table_registry` when already present, and always
// isolates `runtime_filters` per plan execution.
std::shared_ptr<ExecContext> MakeEffectiveExecContext(
    Transaction* txn, Catalog* catalog, const ExecContext* caller_ctx,
    const PhysicalPlanNode* plan, bool* out_is_heavy_olap = nullptr) {
  auto effective = std::make_shared<ExecContext>();
  if (caller_ctx != nullptr) {
    // Copy `*caller_ctx` in full so cancellation, registries, `olap_gate`,
    // `olap_slot_acquired`, `inside_olap_query`, and all session GUCs propagate
    // cleanly into every pipeline stage and nested subplan.
    *effective = *caller_ctx;
    // Never inherit `caller_ctx->runtime_filters`: each plan execution gets its
    // own isolated `RuntimeFilterRegistry` (when needed) so nested
    // `InitPlan`/`SubPlan`/`DependentJoin`/`RecursiveUnion` invocations never
    // collide on `filter_id = 0, 1, ...`.
    effective->runtime_filters.reset();
  }

  effective->txn =
      (txn != nullptr) ? txn : (caller_ctx != nullptr ? caller_ctx->txn : nullptr);
  effective->catalog =
      (catalog != nullptr)
          ? catalog
          : (caller_ctx != nullptr ? caller_ctx->catalog : nullptr);

  // Classify Heavy OLAP vs OLTP-shielded memory class strictly BEFORE
  // `BuildRootComponents` constructs any operator or `MemoryTracker`, and
  // propagate `inside_olap_query` monotonically so nested subqueries inside an
  // analytical root never claim `OLTP_SHIELDED` headroom.
  const bool heavy_olap =
      (plan != nullptr) &&
      IsHeavyOlapPlan(*plan, effective->min_parallel_rows);
  if (out_is_heavy_olap != nullptr) {
    *out_is_heavy_olap = heavy_olap;
  }
  effective->inside_olap_query =
      (caller_ctx != nullptr && caller_ctx->inside_olap_query) || heavy_olap;
  effective->is_oltp_shielded =
      !effective->inside_olap_query && !effective->olap_slot_acquired;

  PlanRegistryNeeds needs;
  if (plan != nullptr) {
    ScanPlanRegistryNeedsRec(plan, &needs);
  } else {
    needs.subquery_cache = true;
    needs.cte_registry = true;
    needs.work_table_registry = true;
    needs.runtime_filters = true;
  }

  if (needs.subquery_cache && effective->subquery_cache == nullptr) {
    effective->subquery_cache = std::make_shared<SubqueryExecCache>(
        effective->memory_manager, ExecMemoryClass(effective.get()));
  }
  if (needs.cte_registry && effective->cte_registry == nullptr) {
    effective->cte_registry = std::make_shared<CteExecRegistry>();
  }
  if (needs.work_table_registry && effective->work_table_registry == nullptr) {
    effective->work_table_registry = std::make_shared<WorkTableRegistry>();
  }
  if (needs.runtime_filters) {
    effective->runtime_filters = std::make_shared<RuntimeFilterRegistry>();
  }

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

using aqe_detail::IsAdaptiveInljEligible;
using aqe_detail::IsMaterializedBreakerChain;
using aqe_detail::IsSubtreeSafeForEmptyBuildSkip;
using aqe_detail::PhysicalExprIsPureAndFaultFree;
using aqe_detail::ShouldPreserveParallelProbe;
using aqe_detail::SubtreeHasForbiddenAdaptiveChild;

// Returns true iff `pred` can be fused into a directly-underlying
// `PhysicalSeqScan` for EXPLAIN-preserving two-stage late materialization:
//   - Rejects any `SUBQUERY` or `VOLATILE` scalar function so side effects,
//     sequence increments, and nested subplan lifecycles stay strictly in
//     `PhysicalFilter`.
//   - Verifies every referenced `BoundColumnRefExpr::col_idx` is in-bounds
//     (`< projected_col_count`) and that the distinct referenced column count
//     is strictly less than `projected_col_count` (guaranteeing >= 1 deferred
//     late column).
[[nodiscard]] bool IsFilterSafeForSeqScanFusion(const BoundExpr& pred,
                                                size_t projected_col_count) {
  if (projected_col_count == 0) {
    return false;
  }

  bool safe = true;
  std::vector<uint8_t> referenced(projected_col_count, 0u);
  size_t distinct_cols = 0;

  VisitBoundExpr(pred, [&](const BoundExpr& e) {
    if (!safe) {
      return;
    }
    if (e.kind == BoundExprKind::SUBQUERY) {
      safe = false;
      return;
    }
    if (e.kind == BoundExprKind::SCALAR_FUNC) {
      const auto& sf = static_cast<const BoundScalarFuncExpr&>(e);
      if (sf.func != nullptr &&
          sf.func->volatility == FunctionVolatility::VOLATILE) {
        safe = false;
        return;
      }
    }
    if (e.kind == BoundExprKind::COLUMN_REF) {
      const auto& col = static_cast<const BoundColumnRefExpr&>(e);
      if (col.col_idx >= projected_col_count) {
        safe = false;
        return;
      }
      if (referenced[col.col_idx] == 0u) {
        referenced[col.col_idx] = 1u;
        ++distinct_cols;
      }
    }
  });

  return safe && distinct_cols < projected_col_count;
}

// Builder-local DAG lowering state threading explicit stage dependencies,
// CTE producer stage indices, and Runtime Filter producer stage indices across
// recursive `BuildPipelineChain` / `BuildRootComponents` calls.
struct DagBuildContext {
  std::vector<PipelineExecutor::StageMeta>* stage_meta = nullptr;
  std::unordered_map<uint64_t, size_t> cte_producer_stage;
  std::unordered_map<uint32_t, size_t> rf_producer_stage;
  bool txn_forces_serial = false;
};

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
                    const DagBuildContext* dag,
                    std::vector<size_t>* out_deps) {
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

// Walks `root` to wire outer-DAG dependencies for every ancestor RF probed and
// every materialized `CTE_SCAN` read inside a lazily-lowered subtree (e.g.
// `AdaptiveHashJoinSource`'s unprelowered probe side). This guarantees any
// upstream `HashJoinBuildSink` or `CteMaterializeSink` completes strictly
// before the adaptive stage executes.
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

// Returns true iff any expression on `node` contains a nested `SUBQUERY`
// (`InitPlan`/`SubPlan`) or a `VOLATILE` scalar function, forcing the stage to
// execute serially (`must_run_serial = true`) in the DAG scheduler.
[[nodiscard]] bool PlanNodeExprsNeedSerial(
    const PhysicalPlanNode* node) noexcept {
  if (node == nullptr) {
    return false;
  }
  bool serial = false;
  ForEachPhysicalNodeExpr(
      *node,
      [&serial](const BoundExpr& expr) {
        if (serial) {
          return;
        }
        VisitBoundExpr(expr, [&serial](const BoundExpr& e) {
          if (serial) {
            return;
          }
          if (e.kind == BoundExprKind::SUBQUERY) {
            serial = true;
            return;
          }
          if (e.kind == BoundExprKind::SCALAR_FUNC) {
            const auto& sf = static_cast<const BoundScalarFuncExpr&>(e);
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

size_t AppendPipelineStage(std::vector<std::unique_ptr<Pipeline>>* pipelines,
                           DagBuildContext* dag,
                           std::unique_ptr<Pipeline> pipe,
                           std::vector<size_t> deps, bool must_run_serial,
                           bool is_hash_join_build) {
  const size_t stage_idx = pipelines->size();
  pipelines->push_back(std::move(pipe));
  if (dag != nullptr && dag->stage_meta != nullptr) {
    std::vector<size_t> clean_deps;
    clean_deps.reserve(deps.size());
    for (size_t d : deps) {
      if (d < stage_idx) {
        AddUniqueDep(&clean_deps, d);
      }
    }
    dag->stage_meta->push_back(PipelineExecutor::StageMeta{
        std::move(clean_deps),
        must_run_serial || dag->txn_forces_serial,
        is_hash_join_build});
  }
  return stage_idx;
}

// Unified recursive plan-to-pipeline lowering helper:
//   - When `allow_m3 == false` (single-pipeline `PipelineBuilder::Build`),
//     any multi-pipeline operator returns `FEATURE_NOT_SUPPORTED` (`0A000`).
//   - When `allow_m3 == true` (`PipelineBuilder::BuildExecutor`), pipeline
//     breakers (`HASH_AGG`, `SORT`, `DISTINCT`) build and append their child
//     producer pipeline (ending in `*Sink` tagged with `&node`) into
//     `*pipelines` BEFORE returning the matching `*Source` (also tagged with
//     `&node`) to the downstream consumer pipeline. Post-order emission
//     guarantees topological execution order across arbitrarily nested DAGs,
//     while `dag` + `out_direct_deps` record exact dependency edges so
//     independent sibling branches execute concurrently in `PipelineExecutor`.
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
    MaterializedRowCountFn* out_row_count_fn = nullptr,
    DagBuildContext* dag = nullptr,
    std::vector<size_t>* out_direct_deps = nullptr,
    bool* out_chain_must_serial = nullptr) {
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
  auto mark_serial = [&]() {
    if (out_chain_must_serial != nullptr) {
      *out_chain_must_serial = true;
    }
  };

  // Helper lowering a single-child pipeline breaker (`HashAgg`, `Sort`,
  // `Distinct`): builds its child pipeline ending in `sink` first, pushes that
  // dependency pipeline onto `*pipelines`, records its DAG stage index in
  // `out_direct_deps`, and binds `source` as this downstream pipeline's head.
  auto emit_breaker =
      [&](std::unique_ptr<PhysicalSink> sink,
          std::unique_ptr<PhysicalSource> source,
          std::unique_ptr<PhysicalSource> child_src,
          const PhysicalPlanNode* child_src_plan,
          std::vector<std::unique_ptr<PhysicalOperator>> c_ops,
          std::vector<const PhysicalPlanNode*> c_op_plans,
          std::vector<Pipeline::EmptyBuildGuard> c_guards = {},
          std::vector<size_t> c_deps = {},
          bool c_must_serial = false) {
        auto p = std::make_unique<Pipeline>(
            std::move(child_src), std::move(c_ops), std::move(sink),
            child_src_plan, std::move(c_op_plans), &node, telemetry, exec_ctx);
        for (auto& g : c_guards) {
          p->AddEmptyBuildGuard(std::move(g.state), g.plan_node,
                                g.guarded_op_idx);
        }
        const size_t stage_idx = AppendPipelineStage(
            pipelines, dag, std::move(p), std::move(c_deps), c_must_serial,
            /*is_hash_join_build=*/false);
        AddUniqueDep(out_direct_deps, stage_idx);
        *out_source = std::move(source);
        record_source_plan(&node);
      };

  switch (node.kind) {
    case PhysicalPlanKind::SEQ_SCAN: {
      const auto& scan = static_cast<const PhysicalSeqScanNode&>(node);
      AddRfProbeDeps(scan.rf_probes, dag, out_direct_deps);
      *out_source = std::make_unique<PhysicalSeqScan>(
          scan.table, scan.projected_col_indices, txn, scan.rf_probes, exec_ctx,
          telemetry, &node, /*pushed_filter=*/nullptr,
          /*filter_plan_node=*/nullptr, scan.preserve_order,
          scan.max_batch_rows);
      record_source_plan(&node);
      return Status::Ok();
    }

    case PhysicalPlanKind::VIRTUAL_SCAN: {
      const auto& scan = static_cast<const PhysicalVirtualScanNode&>(node);
      mark_serial();
      *out_source = std::make_unique<PhysicalVirtualScan>(
          scan.virtual_table, scan.projected_col_indices,
          exec_ctx != nullptr ? exec_ctx->catalog : nullptr);
      record_source_plan(&node);
      return Status::Ok();
    }

    case PhysicalPlanKind::INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalIndexScanNode&>(node);
      AddRfProbeDeps(scan.rf_probes, dag, out_direct_deps);
      if (PlanNodeExprsNeedSerial(&node)) {
        mark_serial();
      }
      *out_source = std::make_unique<PhysicalIndexScan>(
          scan.table, scan.spec.Clone(), scan.projected_col_indices, txn,
          exec_ctx, scan.rf_probes, telemetry, &node, scan.max_batch_rows,
          scan.preserve_order);
      record_source_plan(&node);
      return Status::Ok();
    }

    case PhysicalPlanKind::MULTI_INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalMultiIndexScanNode&>(node);
      AddRfProbeDeps(scan.rf_probes, dag, out_direct_deps);
      if (PlanNodeExprsNeedSerial(&node)) {
        mark_serial();
      }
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
      if (PlanNodeExprsNeedSerial(&node)) {
        mark_serial();
      }
      *out_source = std::make_unique<PhysicalValues>(
          ExtractSchemaTypes(vals.schema), CloneBoundRows(vals.rows), exec_ctx);
      record_source_plan(&node);
      return Status::Ok();
    }

    case PhysicalPlanKind::TABLE_FUNC: {
      const auto& tf = static_cast<const PhysicalTableFuncNode&>(node);
      if (PlanNodeExprsNeedSerial(&node)) {
        mark_serial();
      }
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
      state->InitBranches(static_cast<uint32_t>(node.children.size()));

      // Materialize each branch lock-free into its own `branch_rows[branch]`
      // slot so sibling UNION branches have disjoint DAG deps and execute
      // concurrently while `UnionSource` preserves deterministic `0 .. B-1`
      // branch order.
      for (size_t branch = 0; branch < node.children.size(); ++branch) {
        std::unique_ptr<PhysicalSource> c_src;
        const PhysicalPlanNode* c_src_plan = nullptr;
        std::vector<std::unique_ptr<PhysicalOperator>> c_ops;
        std::vector<const PhysicalPlanNode*> c_op_plans;
        std::vector<Pipeline::EmptyBuildGuard> c_guards;
        std::vector<size_t> branch_deps;
        bool branch_serial = false;
        if (Status st = BuildPipelineChain(
                *node.children[branch], txn, allow_m3, exec_ctx, telemetry,
                pipelines, &c_src, &c_src_plan, &c_ops, &c_op_plans, nullptr,
                &c_guards, nullptr, dag, &branch_deps, &branch_serial);
            !st.ok()) {
          return st;
        }
        auto branch_pipe = std::make_unique<Pipeline>(
            std::move(c_src), std::move(c_ops),
            std::make_unique<UnionSink>(
                state, static_cast<uint32_t>(branch),
                static_cast<uint32_t>(node.children.size())),
            c_src_plan, std::move(c_op_plans), &node, telemetry, exec_ctx);
        for (auto& g : c_guards) {
          branch_pipe->AddEmptyBuildGuard(std::move(g.state), g.plan_node,
                                          g.guarded_op_idx);
        }
        const size_t b_idx = AppendPipelineStage(
            pipelines, dag, std::move(branch_pipe), std::move(branch_deps),
            branch_serial, /*is_hash_join_build=*/false);
        AddUniqueDep(out_direct_deps, b_idx);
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
      // Right branch strictly depends on left branch stage index.
      size_t left_stage_idx = 0;
      for (size_t branch = 0; branch < 2; ++branch) {
        std::unique_ptr<PhysicalSource> c_src;
        const PhysicalPlanNode* c_src_plan = nullptr;
        std::vector<std::unique_ptr<PhysicalOperator>> c_ops;
        std::vector<const PhysicalPlanNode*> c_op_plans;
        std::vector<Pipeline::EmptyBuildGuard> c_guards;
        std::vector<size_t> branch_deps;
        bool branch_serial = false;
        if (Status st = BuildPipelineChain(
                *node.children[branch], txn, allow_m3, exec_ctx, telemetry,
                pipelines, &c_src, &c_src_plan, &c_ops, &c_op_plans, nullptr,
                &c_guards, nullptr, dag, &branch_deps, &branch_serial);
            !st.ok()) {
          return st;
        }
        if (branch == 1) {
          AddUniqueDep(&branch_deps, left_stage_idx);
        }
        auto branch_pipe = std::make_unique<Pipeline>(
            std::move(c_src), std::move(c_ops),
            std::make_unique<SetOpSink>(state, /*is_right=*/branch == 1,
                                        exec_ctx),
            c_src_plan, std::move(c_op_plans), &node, telemetry, exec_ctx);
        for (auto& g : c_guards) {
          branch_pipe->AddEmptyBuildGuard(std::move(g.state), g.plan_node,
                                          g.guarded_op_idx);
        }
        const size_t b_idx = AppendPipelineStage(
            pipelines, dag, std::move(branch_pipe), std::move(branch_deps),
            branch_serial, /*is_hash_join_build=*/false);
        if (branch == 0) {
          left_stage_idx = b_idx;
        } else {
          AddUniqueDep(out_direct_deps, b_idx);
        }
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
      std::vector<Pipeline::EmptyBuildGuard> p_guards;
      std::vector<size_t> prod_deps;
      bool prod_serial = false;
      if (Status st = BuildPipelineChain(
              *anc.children[0], txn, allow_m3, exec_ctx, telemetry, pipelines,
              &p_src, &p_src_plan, &p_ops, &p_op_plans, nullptr, &p_guards,
              nullptr, dag, &prod_deps, &prod_serial);
          !st.ok()) {
        return st;
      }
      auto prod_pipe = std::make_unique<Pipeline>(
          std::move(p_src), std::move(p_ops),
          std::make_unique<CteMaterializeSink>(state, exec_ctx), p_src_plan,
          std::move(p_op_plans), &node, telemetry, exec_ctx);
      for (auto& g : p_guards) {
        prod_pipe->AddEmptyBuildGuard(std::move(g.state), g.plan_node,
                                      g.guarded_op_idx);
      }
      const size_t prod_idx = AppendPipelineStage(
          pipelines, dag, std::move(prod_pipe), std::move(prod_deps),
          prod_serial, /*is_hash_join_build=*/false);
      if (dag != nullptr) {
        dag->cte_producer_stage[anc.cte_id] = prod_idx;
      }

      // Always overwrite (never `try_emplace`) so repeated executions inside
      // correlated subqueries or recursive terms never observe stale buffers.
      (*exec_ctx->cte_registry)[anc.cte_id] = std::move(state);

      return BuildPipelineChain(*anc.children[1], txn, allow_m3, exec_ctx,
                                telemetry, pipelines, out_source,
                                out_source_plan, out_operators, out_op_plans,
                                out_dml_returning_state, out_guards,
                                out_row_count_fn, dag, out_direct_deps,
                                out_chain_must_serial);
    }

    case PhysicalPlanKind::CTE_SCAN: {
      const auto& cs = static_cast<const PhysicalCteScanNode&>(node);
      if (dag != nullptr) {
        auto it = dag->cte_producer_stage.find(cs.cte_id);
        if (it != dag->cte_producer_stage.end()) {
          AddUniqueDep(out_direct_deps, it->second);
        }
      }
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

      mark_serial();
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
      mark_serial();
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

      // EXPLAIN-preserving pure `PhysicalFilter(PhysicalSeqScan)` fusion for
      // two-stage late materialization: fuse `filter.predicate` directly into
      // `PhysicalSeqScan` when it leaves >= 1 deferred late column. Set
      // `*out_source_plan = nullptr` so `Pipeline` never double-times the
      // combined scan+filter call; `PhysicalSeqScan` / `SeqScanWorkerSource`
      // flush disjoint `(scan_node, pre_filter_rows, scan_ms)` and
      // `(filter_node, post_filter_rows, filter_eval_ms)` stats in `Close()`.
      if (filter.children[0]->kind == PhysicalPlanKind::SEQ_SCAN) {
        const auto& scan =
            static_cast<const PhysicalSeqScanNode&>(*filter.children[0]);
        if (IsFilterSafeForSeqScanFusion(*filter.predicate,
                                         scan.projected_col_indices.size())) {
          AddRfProbeDeps(scan.rf_probes, dag, out_direct_deps);
          *out_source = std::make_unique<PhysicalSeqScan>(
              scan.table, scan.projected_col_indices, txn, scan.rf_probes,
              exec_ctx, telemetry, filter.children[0].get(),
              filter.predicate->Clone(), &node, scan.preserve_order);
          record_source_plan(nullptr);
          return Status::Ok();
        }
      }

      if (Status st = BuildPipelineChain(
              *filter.children[0], txn, allow_m3, exec_ctx, telemetry,
              pipelines, out_source, out_source_plan, out_operators,
              out_op_plans, nullptr, out_guards, nullptr, dag, out_direct_deps,
              out_chain_must_serial);
          !st.ok()) {
        return st;
      }
      if (PlanNodeExprsNeedSerial(&node)) {
        mark_serial();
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
              out_dml_returning_state, out_guards, out_row_count_fn, dag,
              out_direct_deps, out_chain_must_serial);
          !st.ok()) {
        return st;
      }
      if (PlanNodeExprsNeedSerial(&node)) {
        mark_serial();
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
              nullptr, out_guards, nullptr, dag, out_direct_deps,
              out_chain_must_serial);
          !st.ok()) {
        return st;
      }
      if (PlanNodeExprsNeedSerial(&node)) {
        mark_serial();
      }

      // Enable partition-boundary-aligned parallel `SortSource -> Window` ONLY
      // when `win` sits directly over `PhysicalSortNode` (`out_operators` is
      // empty) AND the leading `k = win.partition_by.size()` sort keys are a
      // structural permutation of `win.partition_by` (`BoundExprEquals`).
      if (!win.partition_by.empty() && out_operators->empty() &&
          win.children[0]->kind == PhysicalPlanKind::SORT) {
        const auto& sort_node =
            static_cast<const PhysicalSortNode&>(*win.children[0]);
        const size_t k = win.partition_by.size();
        if (sort_node.order_by.size() >= k) {
          std::vector<bool> matched_pby(k, false);
          bool is_perm = true;
          for (size_t i = 0; i < k; ++i) {
            const BoundExpr* sort_expr = sort_node.order_by[i].expr.get();
            bool found = false;
            for (size_t j = 0; j < k; ++j) {
              if (!matched_pby[j] && sort_expr != nullptr &&
                  win.partition_by[j] != nullptr &&
                  BoundExprEquals(*sort_expr, *win.partition_by[j])) {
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
          if (is_perm) {
            if (auto* sort_src = dynamic_cast<SortSource*>(out_source->get())) {
              sort_src->SetWindowPartitionKeyCount(k);
            }
          }
        }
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
              nullptr, out_guards, nullptr, dag, out_direct_deps,
              out_chain_must_serial);
          !st.ok()) {
        return st;
      }
      if (PlanNodeExprsNeedSerial(&node)) {
        mark_serial();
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
              nullptr, out_guards, nullptr, dag, out_direct_deps,
              out_chain_must_serial);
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
              nullptr, out_guards, nullptr, dag, out_direct_deps,
              out_chain_must_serial);
          !st.ok()) {
        return st;
      }

      // When a small bounded `LIMIT` sits directly over a pure pass-through
      // chain (strictly `PROJECTION` / `LIMIT` operators, NO filters, joins,
      // aggregates, or distincts that could scan an unbounded cold table to
      // produce `N` matches), allow `PhysicalSeqScan` to keep RocksDB Block
      // Cache fills enabled (`SELECT ... LIMIT 5` probe).
      constexpr int64_t kSmallLimitCachedScanCeiling = 1000;
      if (limit_val.value().has_value() && *out_source != nullptr) {
        const int64_t off =
            std::max<int64_t>(0, offset_val.value().value_or(0));
        const int64_t lim_n = std::max<int64_t>(0, *limit_val.value());
        bool pure_passthrough_below = true;
        for (const PhysicalPlanNode* op_plan : *out_op_plans) {
          if (op_plan != nullptr &&
              op_plan->kind != PhysicalPlanKind::PROJECTION &&
              op_plan->kind != PhysicalPlanKind::LIMIT) {
            pure_passthrough_below = false;
            break;
          }
        }
        if (pure_passthrough_below && off < kSmallLimitCachedScanCeiling &&
            lim_n < kSmallLimitCachedScanCeiling - off) {
          (*out_source)->PreferCachedReads();
        }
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
      std::vector<size_t> child_deps;
      bool child_serial = false;
      if (Status st = BuildPipelineChain(
              *node.children[0], txn, allow_m3, exec_ctx, telemetry, pipelines,
              &child_src, &child_src_plan, &child_ops, &child_op_plans,
              nullptr, &child_guards, nullptr, dag, &child_deps, &child_serial);
          !st.ok()) {
        return st;
      }
      if (PlanNodeExprsNeedSerial(&node)) {
        child_serial = true;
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
            std::move(child_op_plans), std::move(child_guards),
            std::move(child_deps), child_serial);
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
            std::move(child_op_plans), std::move(child_guards),
            std::move(child_deps), child_serial);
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
            std::move(child_op_plans), std::move(child_guards),
            std::move(child_deps), child_serial);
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
            std::move(child_op_plans), std::move(child_guards),
            std::move(child_deps), child_serial);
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
            std::move(child_op_plans), std::move(child_guards),
            std::move(child_deps), child_serial);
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

      // Helper applying AQE-1 `EmptyBuildGuard` scoping: attach `state` to
      // `out_guards` and to any non-`HashJoin`-build probe-side breaker stages
      // (`!is_hash_join_build`, adding DAG edge `b_idx -> pi` so `HashJoinState`
      // inspection is strictly race-free), while omitting `EmptyBuildGuard` from
      // sibling `is_hash_join_build` stages so star-join dimension builds stay
      // disjoint and execute concurrently under default `enable_aqe = on`.
      auto attach_aqe1_guards = [&](const std::shared_ptr<HashJoinState>& st,
                                    size_t b_idx, size_t probe_dep_start) {
        if (pipelines != nullptr) {
          for (size_t pi = probe_dep_start; pi < pipelines->size(); ++pi) {
            const bool is_hj_build =
                (dag != nullptr && dag->stage_meta != nullptr &&
                 pi < dag->stage_meta->size() &&
                 (*dag->stage_meta)[pi].is_hash_join_build);
            if (!is_hj_build) {
              (*pipelines)[pi]->AddEmptyBuildGuard(st, &node);
              if (dag != nullptr && dag->stage_meta != nullptr &&
                  pi < dag->stage_meta->size()) {
                AddUniqueDep(&(*dag->stage_meta)[pi].deps, b_idx);
              }
            }
          }
        }
        if (out_guards != nullptr) {
          out_guards->push_back(Pipeline::EmptyBuildGuard{
              st, &node, /*guarded_op_idx=*/out_operators->size()});
        }
      };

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
          aqe3_join_kind_ok &&
          IsMaterializedBreakerChain(*hj.children[0]) &&
          !SubtreeHasForbiddenAdaptiveChild(*hj.children[1]) &&
          !ShouldPreserveParallelProbe(hj, exec_ctx);

      if (aqe3_eligible) {
        AdaptiveHashJoinSource::PreLoweredSide left_side;
        std::vector<Pipeline::EmptyBuildGuard> left_guards;
        std::vector<size_t> left_deps;
        bool left_serial = false;
        if (Status st = BuildPipelineChain(
                *hj.children[0], txn, allow_m3, exec_ctx, telemetry, pipelines,
                &left_side.source, &left_side.source_plan, &left_side.ops,
                &left_side.op_plans, nullptr, &left_guards,
                &left_side.row_count_fn, dag, &left_deps, &left_serial);
            !st.ok()) {
          return st;
        }
        if (left_side.row_count_fn && left_guards.empty()) {
          std::optional<AdaptiveHashJoinSource::PreLoweredSide> right_side;
          std::vector<size_t> right_deps;
          bool right_serial = false;
          if (IsMaterializedBreakerChain(*hj.children[1]) &&
              hj.rf_builds.empty()) {
            AdaptiveHashJoinSource::PreLoweredSide rs;
            std::vector<Pipeline::EmptyBuildGuard> right_guards;
            if (Status st = BuildPipelineChain(
                    *hj.children[1], txn, allow_m3, exec_ctx, telemetry,
                    pipelines, &rs.source, &rs.source_plan, &rs.ops,
                    &rs.op_plans, nullptr, &right_guards, &rs.row_count_fn, dag,
                    &right_deps, &right_serial);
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
          MergeUniqueDeps(out_direct_deps, left_deps);
          MergeUniqueDeps(out_direct_deps, right_deps);
          if (!right_side.has_value()) {
            // Phase 5.5b: `children[1]` will be lowered lazily inside
            // `AdaptiveHashJoinSource::EnsureInitialized()`. Propagate any
            // outer-DAG producer stages for ancestor RFs and materialized CTEs
            // referenced inside `children[1]` so they finalize strictly before
            // this adaptive stage starts.
            CollectSubtreeLazyDeps(*hj.children[1], dag, out_direct_deps);
          }
          // `AdaptiveHashJoinSource` may lazily lower and execute sub-pipelines
          // and publish Runtime Filters inside `Init()`; serialize its stage.
          mark_serial();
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

        size_t b_idx = 0;
        {
          auto build_pipe = std::make_unique<Pipeline>(
              std::move(left_side.source), std::move(left_side.ops),
              std::make_unique<HashJoinBuildSink>(
                  state, CloneBoundExprs(hj.build_keys), exec_ctx),
              left_side.source_plan, std::move(left_side.op_plans), &node,
              telemetry, exec_ctx);
          for (auto& g : left_guards) {
            build_pipe->AddEmptyBuildGuard(std::move(g.state), g.plan_node,
                                           g.guarded_op_idx);
          }
          b_idx = AppendPipelineStage(
              pipelines, dag, std::move(build_pipe), std::move(left_deps),
              left_serial || PlanNodeExprsNeedSerial(&node),
              /*is_hash_join_build=*/true);
          if (dag != nullptr) {
            for (const RuntimeFilterBuildSpec& rf : hj.rf_builds) {
              dag->rf_producer_stage[rf.filter_id] = b_idx;
            }
          }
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

        // Unified streaming probe lowering for ALL join types (including
        // `LEFT`/`FULL`, which emit unmatched build rows via
        // `HashJoinProbeOp::Drain()` without any probe pipeline breaker).
        if (Status st = BuildPipelineChain(*hj.children[1], txn, allow_m3,
                                           exec_ctx, telemetry, pipelines,
                                           out_source, out_source_plan,
                                           out_operators, out_op_plans,
                                           nullptr, out_guards, nullptr, dag,
                                           out_direct_deps,
                                           out_chain_must_serial);
            !st.ok()) {
          return st;
        }

        AddUniqueDep(out_direct_deps, b_idx);
        if (PlanNodeExprsNeedSerial(&node)) {
          mark_serial();
        }
        if (probe_skip_eligible) {
          attach_aqe1_guards(state, b_idx, probe_dep_start);
        }

        out_operators->push_back(std::make_unique<HashJoinProbeOp>(
            std::move(state), CloneBoundExprs(hj.probe_keys),
            std::move(residual), exec_ctx));
        record_op_plan(&node);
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
      std::vector<size_t> build_deps;
      bool build_serial = false;
      if (Status st = BuildPipelineChain(*hj.children[0], txn, allow_m3,
                                         exec_ctx, telemetry, pipelines,
                                         &build_src, &build_src_plan,
                                         &build_ops, &build_op_plans,
                                         nullptr, &build_guards, nullptr, dag,
                                         &build_deps, &build_serial);
          !st.ok()) {
        return st;
      }

      size_t b_idx = 0;
      {
        auto build_pipe = std::make_unique<Pipeline>(
            std::move(build_src), std::move(build_ops),
            std::make_unique<HashJoinBuildSink>(
                state, CloneBoundExprs(hj.build_keys), exec_ctx),
            build_src_plan, std::move(build_op_plans), &node, telemetry,
            exec_ctx);
        for (auto& g : build_guards) {
          build_pipe->AddEmptyBuildGuard(std::move(g.state), g.plan_node,
                                         g.guarded_op_idx);
        }
        b_idx = AppendPipelineStage(
            pipelines, dag, std::move(build_pipe), std::move(build_deps),
            build_serial || PlanNodeExprsNeedSerial(&node),
            /*is_hash_join_build=*/true);
        if (dag != nullptr) {
          for (const RuntimeFilterBuildSpec& rf : hj.rf_builds) {
            dag->rf_producer_stage[rf.filter_id] = b_idx;
          }
        }
      }

      std::unique_ptr<BoundExpr> residual =
          hj.residual_condition ? hj.residual_condition->Clone() : nullptr;

      // Stage-boundary AQE-1 eligibility: `INNER` / `SEMI` joins whose entire
      // probe subtree is pure, fault-free, MVCC snapshot-compatible, and
      // non-`SERIALIZABLE` can skip probe dependency pipelines and the probe
      // prefix up to this operator whenever the build hash table finalizes
      // empty (while still draining any downstream `LEFT`/`FULL` joins).
      const bool probe_skip_eligible =
          (exec_ctx == nullptr || exec_ctx->enable_aqe) &&
          (hj.join_type == JoinType::INNER || hj.join_type == JoinType::SEMI) &&
          IsSubtreeSafeForEmptyBuildSkip(*hj.children[1], txn);

      // 2. Lower `children[1]` (Probe) uniformly for ALL join types: stream
      //    probe chunks directly through `HashJoinProbeOp` into downstream
      //    operators on the same pipeline, draining any unmatched `LEFT`/`FULL`
      //    build rows or spilled Grace-Hash pairs via `HashJoinProbeOp::Drain`.
      const size_t probe_dep_start =
          (pipelines != nullptr) ? pipelines->size() : 0;
      if (Status st = BuildPipelineChain(*hj.children[1], txn, allow_m3,
                                         exec_ctx, telemetry, pipelines,
                                         out_source, out_source_plan,
                                         out_operators, out_op_plans, nullptr,
                                         out_guards, nullptr, dag,
                                         out_direct_deps,
                                         out_chain_must_serial);
          !st.ok()) {
        return st;
      }

      AddUniqueDep(out_direct_deps, b_idx);
      if (PlanNodeExprsNeedSerial(&node)) {
        mark_serial();
      }
      if (probe_skip_eligible) {
        attach_aqe1_guards(state, b_idx, probe_dep_start);
      }

      out_operators->push_back(std::make_unique<HashJoinProbeOp>(
          std::move(state), CloneBoundExprs(hj.probe_keys), std::move(residual),
          exec_ctx));
      record_op_plan(&node);
      return Status::Ok();
    }

    case PhysicalPlanKind::RANGE_JOIN: {
      if (!allow_m3) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "feature not supported: multi-pipeline physical operator requires "
            "PipelineBuilder::BuildExecutor");
      }
      const auto& rj = static_cast<const PhysicalRangeJoinNode&>(node);
      if (rj.children.size() != 2 || rj.children[0] == nullptr ||
          rj.children[1] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalRangeJoinNode expected 2 children");
      }

      auto state = std::make_shared<RangeJoinState>(exec_ctx, telemetry, &node);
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

      // 1. Build pipeline: materialize `children[0]` (Build) into
      //    `RangeJoinState` and construct sorted index / Max-Hi Segment Tree
      //    (or spill bounded blocks when exceeding `work_mem`).
      size_t b_idx = 0;
      {
        std::unique_ptr<PhysicalSource> build_src;
        const PhysicalPlanNode* build_src_plan = nullptr;
        std::vector<std::unique_ptr<PhysicalOperator>> build_ops;
        std::vector<const PhysicalPlanNode*> build_op_plans;
        std::vector<Pipeline::EmptyBuildGuard> build_guards;
        std::vector<size_t> build_deps;
        bool build_serial = false;
        if (Status st = BuildPipelineChain(
                *rj.children[0], txn, allow_m3, exec_ctx, telemetry, pipelines,
                &build_src, &build_src_plan, &build_ops, &build_op_plans,
                nullptr, &build_guards, nullptr, dag, &build_deps,
                &build_serial);
            !st.ok()) {
          return st;
        }

        auto build_pipe = std::make_unique<Pipeline>(
            std::move(build_src), std::move(build_ops),
            std::make_unique<RangeJoinBuildSink>(
                state, CloneBoundExprs(rj.build_equi_keys),
                rj.build_lo_key ? rj.build_lo_key->Clone() : nullptr,
                rj.build_hi_key ? rj.build_hi_key->Clone() : nullptr, exec_ctx),
            build_src_plan, std::move(build_op_plans), &node, telemetry,
            exec_ctx);
        for (auto& g : build_guards) {
          build_pipe->AddEmptyBuildGuard(std::move(g.state), g.plan_node,
                                         g.guarded_op_idx);
        }
        b_idx = AppendPipelineStage(
            pipelines, dag, std::move(build_pipe), std::move(build_deps),
            build_serial || PlanNodeExprsNeedSerial(&node),
            /*is_hash_join_build=*/false);
      }

      // 2. Probe pipeline: stream `children[1]` (Probe) through
      //    `RangeJoinProbeOp` (running parallel when in-memory, or bounded
      //    block-spill when spilled) and drain unmatched `LEFT`/`FULL` build
      //    rows via `RangeJoinProbeOp::Drain()`.
      if (Status st = BuildPipelineChain(*rj.children[1], txn, allow_m3,
                                         exec_ctx, telemetry, pipelines,
                                         out_source, out_source_plan,
                                         out_operators, out_op_plans, nullptr,
                                         out_guards, nullptr, dag,
                                         out_direct_deps,
                                         out_chain_must_serial);
          !st.ok()) {
        return st;
      }

      AddUniqueDep(out_direct_deps, b_idx);
      if (PlanNodeExprsNeedSerial(&node)) {
        mark_serial();
      }

      out_operators->push_back(std::make_unique<RangeJoinProbeOp>(
          std::move(state), CloneBoundExprs(rj.probe_equi_keys),
          rj.probe_range_key ? rj.probe_range_key->Clone() : nullptr,
          rj.residual_condition ? rj.residual_condition->Clone() : nullptr,
          exec_ctx));
      record_op_plan(&node);
      return Status::Ok();
    }

    case PhysicalPlanKind::ASOF_JOIN: {
      if (!allow_m3) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "feature not supported: multi-pipeline physical operator requires "
            "PipelineBuilder::BuildExecutor");
      }
      const auto& aj = static_cast<const PhysicalAsOfJoinNode&>(node);
      if (aj.children.size() != 2 || aj.children[0] == nullptr ||
          aj.children[1] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalAsOfJoinNode expected 2 children");
      }

      std::unique_ptr<PhysicalSource> left_src;
      const PhysicalPlanNode* left_src_plan = nullptr;
      std::vector<std::unique_ptr<PhysicalOperator>> left_ops;
      std::vector<const PhysicalPlanNode*> left_op_plans;
      std::vector<Pipeline::EmptyBuildGuard> left_guards;
      std::vector<size_t> left_deps;
      bool left_serial = false;
      if (Status st = BuildPipelineChain(*aj.children[0], txn, allow_m3,
                                         exec_ctx, telemetry, pipelines,
                                         &left_src, &left_src_plan, &left_ops,
                                         &left_op_plans, nullptr, &left_guards,
                                         nullptr, dag, &left_deps,
                                         &left_serial);
          !st.ok()) {
        return st;
      }

      std::unique_ptr<PhysicalSource> right_src;
      const PhysicalPlanNode* right_src_plan = nullptr;
      std::vector<std::unique_ptr<PhysicalOperator>> right_ops;
      std::vector<const PhysicalPlanNode*> right_op_plans;
      std::vector<Pipeline::EmptyBuildGuard> right_guards;
      std::vector<size_t> right_deps;
      bool right_serial = false;
      if (Status st = BuildPipelineChain(
              *aj.children[1], txn, allow_m3, exec_ctx, telemetry, pipelines,
              &right_src, &right_src_plan, &right_ops, &right_op_plans, nullptr,
              &right_guards, nullptr, dag, &right_deps, &right_serial);
          !st.ok()) {
        return st;
      }

      MergeUniqueDeps(out_direct_deps, left_deps);
      MergeUniqueDeps(out_direct_deps, right_deps);
      if (left_serial || right_serial || PlanNodeExprsNeedSerial(&node)) {
        mark_serial();
      }

      auto left_pipe = std::make_unique<Pipeline>(
          std::move(left_src), std::move(left_ops), /*sink=*/nullptr,
          left_src_plan, std::move(left_op_plans), /*sink_plan_node=*/nullptr,
          telemetry, exec_ctx);
      for (auto& g : left_guards) {
        left_pipe->AddEmptyBuildGuard(std::move(g.state), g.plan_node,
                                      g.guarded_op_idx);
      }

      auto right_pipe = std::make_unique<Pipeline>(
          std::move(right_src), std::move(right_ops), /*sink=*/nullptr,
          right_src_plan, std::move(right_op_plans), /*sink_plan_node=*/nullptr,
          telemetry, exec_ctx);
      for (auto& g : right_guards) {
        right_pipe->AddEmptyBuildGuard(std::move(g.state), g.plan_node,
                                       g.guarded_op_idx);
      }

      *out_source = std::make_unique<PhysicalAsOfJoinSource>(
          aj.join_type, aj.asof_op, std::move(left_pipe), std::move(right_pipe),
          CloneBoundExprs(aj.left_equi_keys),
          CloneBoundExprs(aj.right_equi_keys),
          aj.left_asof_key ? aj.left_asof_key->Clone() : nullptr,
          aj.right_asof_key ? aj.right_asof_key->Clone() : nullptr,
          ExtractSchemaTypes(aj.children[0]->schema),
          ExtractSchemaTypes(aj.children[1]->schema),
          ExtractSchemaTypes(aj.schema), exec_ctx);
      record_source_plan(&node);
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
      std::vector<size_t> left_deps;
      bool left_serial = false;
      if (Status st = BuildPipelineChain(*mj.children[0], txn, allow_m3,
                                         exec_ctx, telemetry, pipelines,
                                         &left_src, &left_src_plan, &left_ops,
                                         &left_op_plans, nullptr, nullptr,
                                         nullptr, dag, &left_deps,
                                         &left_serial);
          !st.ok()) {
        return st;
      }

      std::unique_ptr<PhysicalSource> right_src;
      const PhysicalPlanNode* right_src_plan = nullptr;
      std::vector<std::unique_ptr<PhysicalOperator>> right_ops;
      std::vector<const PhysicalPlanNode*> right_op_plans;
      std::vector<size_t> right_deps;
      bool right_serial = false;
      if (Status st = BuildPipelineChain(*mj.children[1], txn, allow_m3,
                                         exec_ctx, telemetry, pipelines,
                                         &right_src, &right_src_plan,
                                         &right_ops, &right_op_plans, nullptr,
                                         nullptr, nullptr, dag, &right_deps,
                                         &right_serial);
          !st.ok()) {
        return st;
      }

      MergeUniqueDeps(out_direct_deps, left_deps);
      MergeUniqueDeps(out_direct_deps, right_deps);
      if (left_serial || right_serial || PlanNodeExprsNeedSerial(&node)) {
        mark_serial();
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
      std::vector<Pipeline::EmptyBuildGuard> right_guards;
      std::vector<size_t> right_deps;
      bool right_serial = false;
      if (Status st = BuildPipelineChain(*nlj.children[1], txn, allow_m3,
                                         exec_ctx, telemetry, pipelines,
                                         &right_src, &right_src_plan,
                                         &right_ops, &right_op_plans, nullptr,
                                         &right_guards, nullptr, dag,
                                         &right_deps, &right_serial);
          !st.ok()) {
        return st;
      }

      auto build_pipe = std::make_unique<Pipeline>(
          std::move(right_src), std::move(right_ops),
          std::make_unique<NestedLoopBuildSink>(state, exec_ctx),
          right_src_plan, std::move(right_op_plans), &node, telemetry,
          exec_ctx);
      for (auto& g : right_guards) {
        build_pipe->AddEmptyBuildGuard(std::move(g.state), g.plan_node,
                                       g.guarded_op_idx);
      }
      const size_t build_idx = AppendPipelineStage(
          pipelines, dag, std::move(build_pipe), std::move(right_deps),
          right_serial, /*is_hash_join_build=*/false);

      std::unique_ptr<BoundExpr> cond =
          nlj.condition ? nlj.condition->Clone() : nullptr;

      // 2. Lower `children[0]` (left_probe), streaming inline when
      //    `!right_outer` or breaking into `NestedLoopUnmatchedSource` when
      //    `right_outer` is enabled.
      if (!state->right_outer) {
        if (Status st = BuildPipelineChain(*nlj.children[0], txn, allow_m3,
                                           exec_ctx, telemetry, pipelines,
                                           out_source, out_source_plan,
                                           out_operators, out_op_plans, nullptr,
                                           out_guards, nullptr, dag,
                                           out_direct_deps,
                                           out_chain_must_serial);
            !st.ok()) {
          return st;
        }
        AddUniqueDep(out_direct_deps, build_idx);
        if (PlanNodeExprsNeedSerial(&node)) {
          mark_serial();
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
      std::vector<Pipeline::EmptyBuildGuard> left_guards;
      std::vector<size_t> left_deps;
      bool left_serial = false;
      if (Status st = BuildPipelineChain(*nlj.children[0], txn, allow_m3,
                                         exec_ctx, telemetry, pipelines,
                                         &left_src, &left_src_plan, &left_ops,
                                         &left_op_plans, nullptr, &left_guards,
                                         nullptr, dag, &left_deps,
                                         &left_serial);
          !st.ok()) {
        return st;
      }
      AddUniqueDep(&left_deps, build_idx);
      if (PlanNodeExprsNeedSerial(&node)) {
        left_serial = true;
      }

      emit_breaker(
          std::make_unique<NestedLoopProbeSink>(state, std::move(cond),
                                                exec_ctx),
          std::make_unique<NestedLoopUnmatchedSource>(state,
                                                      state->output_types),
          std::move(left_src), left_src_plan, std::move(left_ops),
          std::move(left_op_plans), std::move(left_guards),
          std::move(left_deps), left_serial);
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
                                         out_operators, out_op_plans, nullptr,
                                         out_guards, nullptr, dag,
                                         out_direct_deps,
                                         out_chain_must_serial);
          !st.ok()) {
        return st;
      }
      mark_serial();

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
              out_guards, &outer_row_count_fn, dag, out_direct_deps,
              out_chain_must_serial);
          !st.ok()) {
        return st;
      }

      const auto& inner_scan_node =
          static_cast<const PhysicalIndexScanNode&>(*inlj.children[1]);
      AddRfProbeDeps(inner_scan_node.rf_probes, dag, out_direct_deps);
      if (PlanNodeExprsNeedSerial(&node) ||
          PlanNodeExprsNeedSerial(&inner_scan_node)) {
        mark_serial();
      }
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
              out_source, out_source_plan, out_operators, out_op_plans, nullptr,
              out_guards, nullptr, dag, out_direct_deps,
              out_chain_must_serial);
          !st.ok()) {
        return st;
      }
      mark_serial();
      out_operators->push_back(std::make_unique<PhysicalLockRows>(
          lr.targets, lr.single_base_table_epq, lr.epq_base_col_map,
          lr.epq_filter_predicate ? lr.epq_filter_predicate->Clone() : nullptr,
          lr.single_row_streaming, ExtractSchemaTypes(lr.schema), txn, exec_ctx,
          telemetry, &node));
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
      std::vector<size_t> child_deps;
      bool child_serial = false;
      if (Status st = BuildPipelineChain(
              *node.children[0], txn, allow_m3, exec_ctx, telemetry, pipelines,
              &child_src, &child_src_plan, &child_ops, &child_op_plans,
              nullptr, &child_guards, nullptr, dag, &child_deps, &child_serial);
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

      // DML write stage MUST run serially (`must_run_serial = true`).
      emit_breaker(std::move(dml_sink),
                   std::make_unique<DmlReturningSource>(std::move(ret_state)),
                   std::move(child_src), child_src_plan, std::move(child_ops),
                   std::move(child_op_plans), std::move(child_guards),
                   std::move(child_deps), /*c_must_serial=*/true);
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
  std::vector<size_t> root_deps;
  bool root_must_serial = false;
};

Status BuildRootComponents(const PhysicalPlanNode& plan, Transaction* txn,
                           Catalog* catalog, bool allow_m3,
                           const ExecContext* exec_ctx,
                           detail::PipelineTelemetryTable* telemetry,
                           std::vector<std::unique_ptr<Pipeline>>* pipelines,
                           RootPipelineComponents* out,
                           DagBuildContext* dag = nullptr,
                           bool discard_results = false) {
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
              nullptr, &out->empty_build_guards, nullptr, dag, &out->root_deps,
              &out->root_must_serial);
          !st.ok()) {
        return st;
      }
      out->root_must_serial = true;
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
              nullptr, &out->empty_build_guards, nullptr, dag, &out->root_deps,
              &out->root_must_serial);
          !st.ok()) {
        return st;
      }
      out->root_must_serial = true;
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
              nullptr, &out->empty_build_guards, nullptr, dag, &out->root_deps,
              &out->root_must_serial);
          !st.ok()) {
        return st;
      }
      out->root_must_serial = true;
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
      std::vector<Pipeline::EmptyBuildGuard> p_guards;
      std::vector<size_t> prod_deps;
      bool prod_serial = false;
      if (Status st = BuildPipelineChain(
              *anc.children[0], txn, allow_m3, exec_ctx, telemetry, pipelines,
              &p_src, &p_src_plan, &p_ops, &p_op_plans, nullptr, &p_guards,
              nullptr, dag, &prod_deps, &prod_serial);
          !st.ok()) {
        return st;
      }
      auto prod_pipe = std::make_unique<Pipeline>(
          std::move(p_src), std::move(p_ops),
          std::make_unique<CteMaterializeSink>(state, exec_ctx), p_src_plan,
          std::move(p_op_plans), &plan, telemetry, exec_ctx);
      for (auto& g : p_guards) {
        prod_pipe->AddEmptyBuildGuard(std::move(g.state), g.plan_node,
                                      g.guarded_op_idx);
      }
      const size_t prod_idx = AppendPipelineStage(
          pipelines, dag, std::move(prod_pipe), std::move(prod_deps),
          prod_serial, /*is_hash_join_build=*/false);
      if (dag != nullptr) {
        dag->cte_producer_stage[anc.cte_id] = prod_idx;
      }

      // Overwrite existing entry for re-entrant / correlated executions.
      (*exec_ctx->cte_registry)[anc.cte_id] = std::move(state);

      // Recurse into `BuildRootComponents` so consumer plans rooted at
      // non-`RETURNING` DML (`INSERT` / `UPDATE` / `DELETE`) wire their DML
      // sinks cleanly without falling through `BuildPipelineChain`.
      return BuildRootComponents(*anc.children[1], txn, catalog, allow_m3,
                                 exec_ctx, telemetry, pipelines, out, dag,
                                 discard_results);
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
    case PhysicalPlanKind::RANGE_JOIN:
    case PhysicalPlanKind::ASOF_JOIN:
    case PhysicalPlanKind::NESTED_LOOP_JOIN:
    case PhysicalPlanKind::DEPENDENT_JOIN:
    case PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
      if (Status st = BuildPipelineChain(
              plan, txn, allow_m3, exec_ctx, telemetry, pipelines, &out->source,
              &out->source_plan, &out->ops, &out->op_plans,
              &out->dml_returning_state, &out->empty_build_guards, nullptr, dag,
              &out->root_deps, &out->root_must_serial);
          !st.ok()) {
        return st;
      }
      auto s = std::make_unique<QueryResultSink>(exec_ctx, discard_results);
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
  bool is_heavy_olap = false;
  std::shared_ptr<ExecContext> effective_ctx =
      MakeEffectiveExecContext(txn, catalog, exec_ctx, &plan, &is_heavy_olap);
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
    bool collect_telemetry, const ExecContext* exec_ctx,
    bool discard_results) {
  // Declare `owned_telemetry` BEFORE `effective_ctx` so any early error return
  // destroys `effective_ctx` (and `cte_registry` / `CteMaterializeState`
  // destructors calling `ReportTelemetry()`) strictly before `owned_telemetry`
  // is freed, matching `PipelineExecutor`'s member destruction order.
  std::unique_ptr<detail::PipelineTelemetryTable> owned_telemetry;
  detail::PipelineTelemetryTable* active_telemetry = nullptr;

  bool is_heavy_olap = false;
  std::shared_ptr<ExecContext> effective_ctx =
      MakeEffectiveExecContext(txn, catalog, exec_ctx, &plan, &is_heavy_olap);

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
  std::vector<PipelineExecutor::StageMeta> stage_meta;
  DagBuildContext dag;
  dag.stage_meta = &stage_meta;
  dag.txn_forces_serial =
      (txn != nullptr && txn->has_uncommitted_statement_writes()) ||
      (effective_ctx->max_parallel_workers <= 1);

  RootPipelineComponents root;
  if (Status st = BuildRootComponents(plan, txn, catalog, /*allow_m3=*/true,
                                      effective_ctx.get(), active_telemetry,
                                      &pipelines, &root, &dag,
                                      discard_results);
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
    AppendPipelineStage(&pipelines, &dag, std::move(root_pipe),
                        std::move(root.root_deps), root.root_must_serial,
                        /*is_hash_join_build=*/false);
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
      std::move(root.dml_returning_state), is_heavy_olap);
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
