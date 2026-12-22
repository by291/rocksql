// =============================================================================
// execution/pipeline_builder_scans.cpp — Scan & Streaming Operator Lowering
// =============================================================================
//
// Lowers leaf scan sources and zero-breaker streaming operators:
//   - `SEQ_SCAN`, `VIRTUAL_SCAN`, `INDEX_SCAN`, `MULTI_INDEX_SCAN`,
//     `VALUES`, `TABLE_FUNC`
//   - `FILTER` (including EXPLAIN-preserving `Filter(SeqScan)` two-stage late
//     materialization fusion), `PROJECTION`, `LIMIT` (with small-LIMIT RocksDB
//     Block Cache hint), `LOCK_ROWS`
// =============================================================================

#include "execution/pipeline_builder_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "execution/operators/bm25_index_scan.hpp"
#include "execution/operators/gin_index_scan.hpp"
#include "execution/operators/json_table_operator.hpp"
#include "execution/operators/partition_append.hpp"
#include "execution/operators/scan_operators.hpp"
#include "execution/operators/spatial_index_scan.hpp"
#include "execution/operators/trigram_index_scan.hpp"
#include "execution/operators/vector_index_scan.hpp"
#include "execution/tuple_utils.hpp"
#include "plan/physical_expr_visitor.hpp"

namespace rocksql::pipeline_builder_detail {

namespace {

// Returns true iff `pred` can be fused into a directly-underlying
// `PhysicalSeqScan`:
//   - Rejects any `SUBQUERY` or `VOLATILE` scalar function so side effects,
//     sequence increments, and nested subplan lifecycles stay strictly in
//     `PhysicalFilter`.
//   - Verifies every referenced `PhysicalColumnRefExpr::col_idx` is in-bounds
//     (`< projected_col_count`).
//   - For `ROW_ROCKSDB`, requires `distinct_cols < projected_col_count` so
//     two-stage late materialization has >= 1 deferred late column.
//   - For `COLUMNAR_PAX`, relaxes that guard so single-column and zero-column
//     analytical queries (`SELECT a FROM t WHERE a = 5`, `SELECT COUNT(*) FROM
//     t WHERE a = 5`) still fuse pushable predicates for RowGroup ZoneMap and
//     4K Mini-Block Late Materialization pruning.
[[nodiscard]] bool IsFilterSafeForSeqScanFusion(const PhysicalExpr& pred,
                                                size_t projected_col_count,
                                                StorageFormat scan_format) {
  if (projected_col_count == 0 && scan_format != StorageFormat::COLUMNAR_PAX) {
    return false;
  }

  bool safe = true;
  std::vector<uint8_t> referenced(projected_col_count, 0u);
  size_t distinct_cols = 0;

  VisitPhysicalExpr(pred, [&](const PhysicalExpr& e) {
    if (!safe) {
      return;
    }
    if (e.kind == PhysicalExprKind::SUBQUERY) {
      safe = false;
      return;
    }
    if (e.kind == PhysicalExprKind::SCALAR_FUNC) {
      const auto& sf = static_cast<const PhysicalScalarFuncExpr&>(e);
      if (sf.func != nullptr &&
          sf.func->volatility == FunctionVolatility::VOLATILE) {
        safe = false;
        return;
      }
    }
    if (e.kind == PhysicalExprKind::COLUMN_REF) {
      const auto& col = static_cast<const PhysicalColumnRefExpr&>(e);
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

  if (scan_format == StorageFormat::COLUMNAR_PAX) {
    return safe;
  }
  return safe && distinct_cols < projected_col_count;
}

// Recursively collects all Runtime Filter producer stage dependencies across a
// child branch beneath `PhysicalPartitionAppendNode`.
void CollectPartitionBranchRfDeps(const PhysicalPlanNode* node,
                                  const DagBuildContext* dag,
                                  std::vector<size_t>* out_deps) {
  if (node == nullptr) {
    return;
  }
  switch (node->kind) {
    case PhysicalPlanKind::SEQ_SCAN:
      AddRfProbeDeps(static_cast<const PhysicalSeqScanNode&>(*node).rf_probes,
                     dag, out_deps);
      break;
    case PhysicalPlanKind::INDEX_SCAN:
      AddRfProbeDeps(static_cast<const PhysicalIndexScanNode&>(*node).rf_probes,
                     dag, out_deps);
      break;
    case PhysicalPlanKind::MULTI_INDEX_SCAN:
      AddRfProbeDeps(
          static_cast<const PhysicalMultiIndexScanNode&>(*node).rf_probes, dag,
          out_deps);
      break;
    case PhysicalPlanKind::PARTITION_APPEND:
      AddRfProbeDeps(
          static_cast<const PhysicalPartitionAppendNode&>(*node).rf_probes, dag,
          out_deps);
      break;
    default:
      break;
  }
  for (const auto& ch : node->children) {
    CollectPartitionBranchRfDeps(ch.get(), dag, out_deps);
  }
}

// Recursively verifies whether any node or expression inside a child partition
// branch requires serial execution (e.g., VOLATILE functions, subqueries, or
// serial-only virtual scans).
[[nodiscard]] bool PartitionBranchNeedsSerial(
    const PhysicalPlanNode* node) noexcept {
  if (node == nullptr) {
    return false;
  }
  if (PlanNodeExprsNeedSerial(node)) {
    return true;
  }
  if (node->kind == PhysicalPlanKind::VIRTUAL_SCAN ||
      node->kind == PhysicalPlanKind::TABLE_FUNC ||
      node->kind == PhysicalPlanKind::JSON_TABLE ||
      node->kind == PhysicalPlanKind::VECTOR_INDEX_SCAN ||
      node->kind == PhysicalPlanKind::BM25_INDEX_SCAN ||
      node->kind == PhysicalPlanKind::TRIGRAM_INDEX_SCAN ||
      node->kind == PhysicalPlanKind::GIN_INDEX_SCAN ||
      node->kind == PhysicalPlanKind::SPATIAL_INDEX_SCAN) {
    return true;
  }
  for (const auto& ch : node->children) {
    if (PartitionBranchNeedsSerial(ch.get())) {
      return true;
    }
  }
  return false;
}

}  // namespace

Result<LoweredChain> LowerScanOrStreamingNode(const PhysicalPlanNode& node,
                                              LowerChainContext& ctx) {
  switch (node.kind) {
    case PhysicalPlanKind::SEQ_SCAN: {
      const auto& scan = static_cast<const PhysicalSeqScanNode&>(node);
      LoweredChain out;
      AddRfProbeDeps(scan.rf_probes, ctx.dag, &out.direct_deps);
      out.source = std::make_unique<PhysicalSeqScan>(
          scan.table, scan.projected_col_indices, ctx.txn, scan.rf_probes,
          ctx.exec_ctx, ctx.telemetry, &node, /*pushed_filter=*/nullptr,
          /*filter_plan_node=*/nullptr, scan.preserve_order,
          scan.max_batch_rows, /*read_opts_override=*/std::nullopt,
          scan.scan_format, scan.skip_detoast_columns);
      out.source_plan = &node;
      return out;
    }

    case PhysicalPlanKind::PARTITION_APPEND: {
      const auto& append =
          static_cast<const PhysicalPartitionAppendNode&>(node);
      LoweredChain out;
      AddRfProbeDeps(append.rf_probes, ctx.dag, &out.direct_deps);

      bool branch_needs_serial =
          append.preserve_order || PlanNodeExprsNeedSerial(&node);
      for (const auto& ch : append.children) {
        CollectPartitionBranchRfDeps(ch.get(), ctx.dag, &out.direct_deps);
        if (!branch_needs_serial && PartitionBranchNeedsSerial(ch.get())) {
          branch_needs_serial = true;
        }
      }
      if (branch_needs_serial) {
        out.must_run_serial = true;
      }

      const bool parallel_safe = !branch_needs_serial;
      Transaction* txn = ctx.txn;
      Catalog* catalog = ctx.catalog;
      const ExecContext* exec_ctx = ctx.exec_ctx;
      detail::PipelineTelemetryTable* telemetry = ctx.telemetry;

      PartitionBranchFactory factory = [txn, catalog, exec_ctx, telemetry](
                                           const PhysicalPlanNode& child_plan)
          -> Result<BuiltPartitionBranch> {
        LowerChainContext local_ctx{
            .txn = txn,
            .catalog = catalog,
            .exec_ctx = exec_ctx,
            .telemetry = telemetry,
            .pipelines = nullptr,
            .dag = nullptr,
        };
        auto chain_res = LowerScanOrStreamingNode(child_plan, local_ctx);
        if (!chain_res.ok()) {
          return chain_res.status();
        }
        BuiltPartitionBranch built;
        built.source = std::move(chain_res.value().source);
        built.source_plan = chain_res.value().source_plan;
        built.ops = std::move(chain_res.value().ops);
        built.op_plans = std::move(chain_res.value().op_plans);
        return built;
      };

      out.source = std::make_unique<PhysicalPartitionAppendSource>(
          &append, std::move(factory), ctx.exec_ctx, ctx.telemetry,
          parallel_safe);
      out.source_plan = &node;
      return out;
    }

    case PhysicalPlanKind::VIRTUAL_SCAN: {
      const auto& scan = static_cast<const PhysicalVirtualScanNode&>(node);
      LoweredChain out;
      out.must_run_serial = true;
      Catalog* cat = (ctx.exec_ctx != nullptr) ? ctx.exec_ctx->services.catalog
                                               : ctx.catalog;
      out.source = std::make_unique<PhysicalVirtualScan>(
          scan.virtual_table, scan.projected_col_indices, cat, ctx.exec_ctx);
      out.source_plan = &node;
      return out;
    }

    case PhysicalPlanKind::INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalIndexScanNode&>(node);
      LoweredChain out;
      AddRfProbeDeps(scan.rf_probes, ctx.dag, &out.direct_deps);
      if (PlanNodeExprsNeedSerial(&node)) {
        out.must_run_serial = true;
      }
      out.source = std::make_unique<PhysicalIndexScan>(
          scan.table, scan.spec.Clone(), scan.projected_col_indices, ctx.txn,
          ctx.exec_ctx, scan.rf_probes, ctx.telemetry, &node,
          scan.max_batch_rows, scan.preserve_order,
          /*read_opts_override=*/std::nullopt, scan.skip_detoast_columns);
      out.source_plan = &node;
      return out;
    }

    case PhysicalPlanKind::MULTI_INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalMultiIndexScanNode&>(node);
      LoweredChain out;
      AddRfProbeDeps(scan.rf_probes, ctx.dag, &out.direct_deps);
      if (PlanNodeExprsNeedSerial(&node)) {
        out.must_run_serial = true;
      }

      std::vector<PhysicalIndexScanSpec> cloned_branches;
      cloned_branches.reserve(scan.branches.size());
      for (const PhysicalIndexScanSpec& br : scan.branches) {
        cloned_branches.push_back(br.Clone());
      }

      out.source = std::make_unique<PhysicalMultiIndexScan>(
          scan.table, scan.combine_op, std::move(cloned_branches),
          scan.projected_col_indices,
          scan.fallback_predicate ? scan.fallback_predicate->Clone() : nullptr,
          ctx.txn, ctx.exec_ctx, scan.rf_probes, ctx.telemetry, &node,
          scan.skip_detoast_columns);
      out.source_plan = &node;
      return out;
    }

    case PhysicalPlanKind::VECTOR_INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalVectorIndexScanNode&>(node);
      LoweredChain out;
      out.must_run_serial = true;
      out.source = std::make_unique<PhysicalVectorIndexScan>(
          scan.table, scan.index, scan.indexed_col_idx, scan.metric, scan.dim,
          scan.query_vec_expr ? scan.query_vec_expr->Clone() : nullptr,
          scan.limit, scan.offset, scan.projected_col_indices,
          scan.emit_distance_col,
          scan.residual_filter ? scan.residual_filter->Clone() : nullptr,
          scan.col_is_not_null, ctx.txn, ctx.exec_ctx, ctx.telemetry, &node);
      out.source_plan = &node;
      return out;
    }

    case PhysicalPlanKind::BM25_INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalBm25IndexScanNode&>(node);
      LoweredChain out;
      out.must_run_serial = true;
      out.source = std::make_unique<PhysicalBm25IndexScan>(
          scan.table, scan.index, scan.indexed_col_indices,
          scan.query_expr ? scan.query_expr->Clone() : nullptr,
          scan.ordered_by_score, scan.require_match, scan.limit, scan.offset,
          scan.projected_col_indices, scan.emit_score_col,
          scan.residual_filter ? scan.residual_filter->Clone() : nullptr,
          ctx.txn, ctx.exec_ctx, ctx.telemetry, &node);
      out.source_plan = &node;
      return out;
    }

    case PhysicalPlanKind::TRIGRAM_INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalTrigramIndexScanNode&>(node);
      LoweredChain out;
      out.must_run_serial = true;
      std::vector<std::vector<TrigramPatternAtom>> cloned_dnf;
      cloned_dnf.reserve(scan.pattern_dnf.size());
      for (const auto& branch : scan.pattern_dnf) {
        std::vector<TrigramPatternAtom> cloned_branch;
        cloned_branch.reserve(branch.size());
        for (const TrigramPatternAtom& atom : branch) {
          cloned_branch.push_back(TrigramPatternAtom{
              .op = atom.op,
              .pattern_expr =
                  atom.pattern_expr ? atom.pattern_expr->Clone() : nullptr,
              .static_dnf = atom.static_dnf,
          });
        }
        cloned_dnf.push_back(std::move(cloned_branch));
      }
      out.source = std::make_unique<PhysicalTrigramIndexScan>(
          scan.table, scan.index, scan.indexed_col_idx, scan.mode,
          std::move(cloned_dnf),
          scan.query_expr ? scan.query_expr->Clone() : nullptr,
          scan.threshold_expr ? scan.threshold_expr->Clone() : nullptr,
          scan.threshold_inclusive, scan.require_match, scan.limit, scan.offset,
          scan.projected_col_indices, scan.emit_similarity_col,
          scan.residual_filter ? scan.residual_filter->Clone() : nullptr,
          ctx.txn, ctx.exec_ctx, ctx.telemetry, &node);
      out.source_plan = &node;
      return out;
    }

    case PhysicalPlanKind::GIN_INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalGinIndexScanNode&>(node);
      LoweredChain out;
      out.must_run_serial = true;
      out.source = std::make_unique<PhysicalGinIndexScan>(
          scan.table, scan.index, scan.gin_expr.Clone(),
          scan.projected_col_indices, scan.fetch_col_indices,
          scan.residual_filter ? scan.residual_filter->Clone() : nullptr,
          ctx.txn, ctx.exec_ctx, ctx.telemetry, &node,
          scan.skip_detoast_columns);
      out.source_plan = &node;
      return out;
    }

    case PhysicalPlanKind::SPATIAL_INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalSpatialIndexScanNode&>(node);
      LoweredChain out;
      out.must_run_serial = true;
      std::vector<std::vector<SpatialPredicateAtom>> cloned_dnf;
      cloned_dnf.reserve(scan.predicate_dnf.size());
      for (const auto& branch : scan.predicate_dnf) {
        std::vector<SpatialPredicateAtom> cloned_branch;
        cloned_branch.reserve(branch.size());
        for (const SpatialPredicateAtom& atom : branch) {
          cloned_branch.push_back(atom.Clone());
        }
        cloned_dnf.push_back(std::move(cloned_branch));
      }
      std::vector<SpatialPredicateAtom> cloned_window_atoms;
      cloned_window_atoms.reserve(scan.knn_window_atoms.size());
      for (const SpatialPredicateAtom& atom : scan.knn_window_atoms) {
        cloned_window_atoms.push_back(atom.Clone());
      }
      out.source = std::make_unique<PhysicalSpatialIndexScan>(
          scan.table, scan.index, scan.indexed_col_idx, scan.mode,
          std::move(cloned_dnf), scan.index_path_exact_bbox_only,
          scan.knn_metric,
          scan.knn_query_expr ? scan.knn_query_expr->Clone() : nullptr,
          std::move(cloned_window_atoms), scan.limit, scan.offset,
          scan.emit_distance_col, scan.col_is_not_null,
          scan.filter_excludes_empty, scan.projected_col_indices,
          scan.residual_filter ? scan.residual_filter->Clone() : nullptr,
          ctx.txn, ctx.exec_ctx, ctx.telemetry, &node);
      out.source_plan = &node;
      return out;
    }

    case PhysicalPlanKind::VALUES: {
      const auto& vals = static_cast<const PhysicalValuesNode&>(node);
      LoweredChain out;
      if (PlanNodeExprsNeedSerial(&node)) {
        out.must_run_serial = true;
      }
      // Borrow `vals.rows` directly without deep-cloning the bound AST grid;
      // the compiled `PhysicalPlanNode` tree outlives pipeline execution.
      out.source = std::make_unique<PhysicalValues>(
          ExtractSchemaTypes(vals.schema), &vals.rows, ctx.exec_ctx);
      out.source_plan = &node;
      return out;
    }

    case PhysicalPlanKind::TABLE_FUNC: {
      const auto& tf = static_cast<const PhysicalTableFuncNode&>(node);
      LoweredChain out;
      if (PlanNodeExprsNeedSerial(&node)) {
        out.must_run_serial = true;
      }
      out.source = std::make_unique<PhysicalTableFuncSource>(
          tf.func, ClonePhysicalExprs(tf.args), tf.bind_data,
          ExtractSchemaTypes(tf.schema), ctx.exec_ctx, tf.projected_columns,
          ctx.telemetry, &node, tf.with_ordinality);
      out.source_plan = &node;
      return out;
    }

    case PhysicalPlanKind::JSON_TABLE: {
      const auto& jt = static_cast<const PhysicalJsonTableNode&>(node);
      LoweredChain out;
      if (PlanNodeExprsNeedSerial(&node)) {
        out.must_run_serial = true;
      }
      out.source = std::make_unique<PhysicalJsonTableSource>(
          &jt, ExtractSchemaTypes(jt.schema), ctx.exec_ctx, ctx.telemetry);
      out.source_plan = &node;
      return out;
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
      // `PhysicalSeqScan` when it leaves >= 1 deferred late column. Leave
      // `source_plan = nullptr` so `Pipeline` never double-times the combined
      // scan+filter call; `PhysicalSeqScan` / `SeqScanWorkerSource` flush
      // disjoint `(scan_node, pre_filter_rows, scan_ms)` and
      // `(filter_node, post_filter_rows, filter_eval_ms)` stats in `Close()`.
      if (filter.children[0]->kind == PhysicalPlanKind::SEQ_SCAN) {
        const auto& scan =
            static_cast<const PhysicalSeqScanNode&>(*filter.children[0]);
        if (IsFilterSafeForSeqScanFusion(*filter.predicate,
                                         scan.projected_col_indices.size(),
                                         scan.scan_format)) {
          LoweredChain out;
          AddRfProbeDeps(scan.rf_probes, ctx.dag, &out.direct_deps);
          out.source = std::make_unique<PhysicalSeqScan>(
              scan.table, scan.projected_col_indices, ctx.txn, scan.rf_probes,
              ctx.exec_ctx, ctx.telemetry, filter.children[0].get(),
              filter.predicate->Clone(), &node, scan.preserve_order,
              scan.max_batch_rows, /*read_opts_override=*/std::nullopt,
              scan.scan_format, scan.skip_detoast_columns);
          out.source_plan = nullptr;
          return out;
        }
      }

      auto child_res = BuildPipelineChain(*filter.children[0], ctx);
      if (!child_res.ok()) {
        return child_res.status();
      }
      LoweredChain out = std::move(child_res).value();
      out.dml_returning_state.reset();
      out.row_count_fn = nullptr;

      if (PlanNodeExprsNeedSerial(&node)) {
        out.must_run_serial = true;
      }
      out.ops.push_back(std::make_unique<PhysicalFilter>(
          filter.predicate->Clone(), ExtractSchemaTypes(filter.schema),
          ctx.exec_ctx));
      out.op_plans.push_back(&node);
      return out;
    }

    case PhysicalPlanKind::PROJECTION: {
      const auto& proj = static_cast<const PhysicalProjectionNode&>(node);
      if (proj.children.size() != 1 || proj.children[0] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalProjectionNode expected 1 child");
      }

      // Preserve both `dml_returning_state` and `row_count_fn` across
      // pass-through `PROJECTION` so `RETURNING` projections and AQE-2/3
      // breaker chains propagate cleanly.
      auto child_res = BuildPipelineChain(*proj.children[0], ctx);
      if (!child_res.ok()) {
        return child_res.status();
      }
      LoweredChain out = std::move(child_res).value();

      if (PlanNodeExprsNeedSerial(&node)) {
        out.must_run_serial = true;
      }
      out.ops.push_back(std::make_unique<PhysicalProjection>(
          ClonePhysicalExprs(proj.expressions), ExtractSchemaTypes(proj.schema),
          ctx.exec_ctx));
      out.op_plans.push_back(&node);
      return out;
    }

    case PhysicalPlanKind::LIMIT: {
      const auto& lim = static_cast<const PhysicalLimitNode&>(node);
      if (lim.children.size() != 1 || lim.children[0] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalLimitNode expected 1 child");
      }

      // Resolve dynamic `LIMIT` / `OFFSET` expressions once at startup so
      // negative bounds fail immediately even on empty input tables.
      auto limit_val =
          EvaluateLimitOrOffsetExpr(lim.limit.get(), "LIMIT", ctx.exec_ctx);
      if (!limit_val.ok()) {
        return limit_val.status();
      }
      auto offset_val =
          EvaluateLimitOrOffsetExpr(lim.offset.get(), "OFFSET", ctx.exec_ctx);
      if (!offset_val.ok()) {
        return offset_val.status();
      }

      auto child_res = BuildPipelineChain(*lim.children[0], ctx);
      if (!child_res.ok()) {
        return child_res.status();
      }
      LoweredChain out = std::move(child_res).value();
      out.dml_returning_state.reset();
      out.row_count_fn = nullptr;

      // When a small bounded `LIMIT` sits directly over a pure pass-through
      // chain (strictly `PROJECTION` / `LIMIT` operators), allow
      // `PhysicalSeqScan` to keep RocksDB Block Cache fills enabled.
      constexpr int64_t kSmallLimitCachedScanCeiling = 1000;
      if (limit_val.value().has_value() && out.source != nullptr) {
        const int64_t off =
            std::max<int64_t>(0, offset_val.value().value_or(0));
        const int64_t lim_n = std::max<int64_t>(0, *limit_val.value());
        bool pure_passthrough_below = true;
        for (const PhysicalPlanNode* op_plan : out.op_plans) {
          if (op_plan != nullptr &&
              op_plan->kind != PhysicalPlanKind::PROJECTION &&
              op_plan->kind != PhysicalPlanKind::LIMIT) {
            pure_passthrough_below = false;
            break;
          }
        }
        if (pure_passthrough_below && off < kSmallLimitCachedScanCeiling &&
            lim_n < kSmallLimitCachedScanCeiling - off) {
          out.source->PreferCachedReads();
        }
      }

      out.ops.push_back(
          std::make_unique<PhysicalLimit>(limit_val.value(), offset_val.value(),
                                          ExtractSchemaTypes(lim.schema)));
      out.op_plans.push_back(&node);
      return out;
    }

    case PhysicalPlanKind::LOCK_ROWS: {
      const auto& lr = static_cast<const PhysicalLockRowsNode&>(node);
      if (lr.children.size() != 1 || lr.children[0] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalLockRowsNode expected 1 child");
      }

      auto child_res = BuildPipelineChain(*lr.children[0], ctx);
      if (!child_res.ok()) {
        return child_res.status();
      }
      LoweredChain out = std::move(child_res).value();
      out.dml_returning_state.reset();
      out.row_count_fn = nullptr;
      out.must_run_serial = true;

      const Catalog* const eff_catalog =
          (ctx.catalog != nullptr)
              ? ctx.catalog
              : ((ctx.exec_ctx != nullptr) ? ctx.exec_ctx->services.catalog
                                           : nullptr);
      if (eff_catalog != nullptr && ctx.txn != nullptr) {
        for (const RowLockPlanTarget& target : lr.targets) {
          if (target.table != nullptr) {
            if (Status st = eff_catalog->CheckTableWriteCompatible(
                    target.table->table_id, *ctx.txn);
                !st.ok()) {
              return st;
            }
          }
        }
      }

      out.ops.push_back(std::make_unique<PhysicalLockRows>(
          lr.targets, lr.single_base_table_epq, lr.epq_base_col_map,
          lr.epq_filter_predicate ? lr.epq_filter_predicate->Clone() : nullptr,
          lr.single_row_streaming, ExtractSchemaTypes(lr.schema), ctx.txn,
          ctx.exec_ctx, ctx.telemetry, &node, eff_catalog));
      out.op_plans.push_back(&node);
      return out;
    }

    default:
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "LowerScanOrStreamingNode: unexpected PhysicalPlanKind");
  }
}

}  // namespace rocksql::pipeline_builder_detail
