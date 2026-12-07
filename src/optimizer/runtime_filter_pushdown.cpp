// =============================================================================
// optimizer/runtime_filter_pushdown.cpp — HashJoin Runtime Filter Pushdown
// =============================================================================
//
// Post-lowering pass that traces HashJoin equi-join probe keys down to
// eligible SeqScan / IndexScan / MultiIndexScan probe leaves and attaches
// Runtime Bloom & Min/Max Filter producers/probes.
// =============================================================================

#include "optimizer/physical_optimizer_internal.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include "planner/physical_expr.hpp"
#include "planner/physical_expr_visitor.hpp"
#include "planner/physical_plan.hpp"

namespace rocksql::physical_opt_detail {
namespace {

// Traces non-null-safe equi-join probe keys from probe-filtering `HashJoin`s
// (`INNER`, `SEMI`, Build-outer `LEFT`) down to Probe-side `SeqScan` /
// `IndexScan` / `MultiIndexScan` leaves (through `Filter`, `Projection`,
// `Sort`, `Distinct`, `SortedDistinct`, `HashAgg`, `StreamAgg`, `Window`,
// `PartitionedTopN`, `MergeJoin`, and `HashJoin`, with downward-only transitive
// cross-side propagation on `INNER` / `SEMI` equi-joins).
//
// Enforces strict C6 nullability, volatility/subquery side-effect safety, and
// `MARK`/`SINGLE`/`FULL` barriers.
struct RfTargetScan {
  PhysicalPlanNode* scan_node = nullptr;
  uint32_t probe_col_idx = 0;
  uint32_t table_col_idx = 0;

  bool operator==(const RfTargetScan& o) const noexcept {
    return scan_node == o.scan_node && probe_col_idx == o.probe_col_idx &&
           table_col_idx == o.table_col_idx;
  }
};

bool ExprIsVolatileOrHasSubquery(const PhysicalExpr* expr) noexcept {
  if (expr == nullptr) {
    return false;
  }
  return AnyPhysicalExpr(*expr, [](const PhysicalExpr& e) {
    if (e.kind == PhysicalExprKind::SUBQUERY) {
      return true;
    }
    if (e.kind == PhysicalExprKind::SCALAR_FUNC) {
      const auto& sf = static_cast<const PhysicalScalarFuncExpr&>(e);
      return sf.func != nullptr &&
             sf.func->volatility == FunctionVolatility::VOLATILE;
    }
    return false;
  });
}

bool AggListHasVolatileOrSubquery(
    const std::vector<PhysicalAggSpec>& aggs) noexcept {
  for (const auto& a : aggs) {
    if (ExprIsVolatileOrHasSubquery(a.filter_expr.get())) {
      return true;
    }
    for (const auto& arg : a.args) {
      if (ExprIsVolatileOrHasSubquery(arg.get())) {
        return true;
      }
    }
  }
  return false;
}

bool WindowSpecHasVolatileOrSubquery(const PhysicalWindowSpec& w) noexcept {
  for (const auto& arg : w.args) {
    if (ExprIsVolatileOrHasSubquery(arg.get())) {
      return true;
    }
  }
  if (ExprIsVolatileOrHasSubquery(w.filter_expr.get())) {
    return true;
  }
  if (ExprIsVolatileOrHasSubquery(w.frame.start.offset.get()) ||
      ExprIsVolatileOrHasSubquery(w.frame.end.offset.get())) {
    return true;
  }
  return false;
}

void AppendUniqueTarget(std::vector<RfTargetScan>* out,
                        const RfTargetScan& target) {
  for (const RfTargetScan& existing : *out) {
    if (existing == target) {
      return;
    }
  }
  out->push_back(target);
}

void AttachProbeSpecToScan(PhysicalPlanNode* scan_node,
                           const RuntimeFilterProbeSpec& probe_spec) {
  if (scan_node == nullptr) {
    return;
  }
  if (scan_node->kind == PhysicalPlanKind::SEQ_SCAN) {
    static_cast<PhysicalSeqScanNode*>(scan_node)->rf_probes.push_back(
        probe_spec);
  } else if (scan_node->kind == PhysicalPlanKind::INDEX_SCAN) {
    static_cast<PhysicalIndexScanNode*>(scan_node)->rf_probes.push_back(
        probe_spec);
  } else if (scan_node->kind == PhysicalPlanKind::MULTI_INDEX_SCAN) {
    static_cast<PhysicalMultiIndexScanNode*>(scan_node)->rf_probes.push_back(
        probe_spec);
  }
}

// Multi-target downward-only tracer: strictly descends child pointers, so
// termination is guaranteed with zero cycles.
void TraceProbeColumnToScans(PhysicalPlanNode* node, uint32_t col_idx,
                             const LogicalType& expected_type,
                             std::vector<RfTargetScan>* out) {
  if (node == nullptr) {
    return;
  }

  switch (node->kind) {
    case PhysicalPlanKind::SEQ_SCAN: {
      auto& scan = static_cast<PhysicalSeqScanNode&>(*node);
      if (col_idx < scan.schema.size() &&
          col_idx < scan.projected_col_indices.size() &&
          scan.schema[col_idx].type == expected_type) {
        AppendUniqueTarget(
            out, RfTargetScan{node, col_idx, scan.projected_col_indices[col_idx]});
      }
      return;
    }

    case PhysicalPlanKind::INDEX_SCAN: {
      auto& scan = static_cast<PhysicalIndexScanNode&>(*node);
      if (col_idx < scan.schema.size() &&
          col_idx < scan.projected_col_indices.size() &&
          scan.schema[col_idx].type == expected_type) {
        AppendUniqueTarget(
            out, RfTargetScan{node, col_idx, scan.projected_col_indices[col_idx]});
      }
      return;
    }

    case PhysicalPlanKind::MULTI_INDEX_SCAN: {
      auto& scan = static_cast<PhysicalMultiIndexScanNode&>(*node);
      if (col_idx < scan.schema.size() &&
          col_idx < scan.projected_col_indices.size() &&
          scan.schema[col_idx].type == expected_type) {
        AppendUniqueTarget(
            out, RfTargetScan{node, col_idx, scan.projected_col_indices[col_idx]});
      }
      return;
    }

    case PhysicalPlanKind::FILTER: {
      const auto& filt = static_cast<const PhysicalFilterNode&>(*node);
      if (filt.children.size() != 1 ||
          ExprIsVolatileOrHasSubquery(filt.predicate.get())) {
        return;
      }
      TraceProbeColumnToScans(filt.children[0].get(), col_idx, expected_type,
                              out);
      return;
    }

    case PhysicalPlanKind::PROJECTION: {
      auto& proj = static_cast<PhysicalProjectionNode&>(*node);
      if (proj.children.size() != 1 || col_idx >= proj.expressions.size() ||
          proj.expressions[col_idx] == nullptr ||
          proj.expressions[col_idx]->kind != PhysicalExprKind::COLUMN_REF) {
        return;
      }
      for (const auto& expr : proj.expressions) {
        if (ExprIsVolatileOrHasSubquery(expr.get())) {
          return;
        }
      }
      const uint32_t child_col =
          static_cast<const PhysicalColumnRefExpr&>(*proj.expressions[col_idx])
              .col_idx;
      TraceProbeColumnToScans(proj.children[0].get(), child_col, expected_type,
                              out);
      return;
    }

    case PhysicalPlanKind::SORT: {
      const auto& s = static_cast<const PhysicalSortNode&>(*node);
      if (s.children.size() != 1 || s.children[0] == nullptr ||
          col_idx >= s.children[0]->schema.size()) {
        return;
      }
      for (const PhysicalOrderByItem& ob : s.order_by) {
        if (ExprIsVolatileOrHasSubquery(ob.expr.get())) {
          return;
        }
      }
      TraceProbeColumnToScans(s.children[0].get(), col_idx, expected_type, out);
      return;
    }

    case PhysicalPlanKind::DISTINCT:
    case PhysicalPlanKind::SORTED_DISTINCT: {
      if (node->children.size() != 1 || node->children[0] == nullptr ||
          col_idx >= node->children[0]->schema.size()) {
        return;
      }
      TraceProbeColumnToScans(node->children[0].get(), col_idx, expected_type,
                              out);
      return;
    }

    case PhysicalPlanKind::HASH_AGG: {
      const auto& agg = static_cast<const PhysicalHashAggNode&>(*node);
      if (agg.children.size() != 1 || agg.children[0] == nullptr ||
          !agg.grouping_sets.empty() || agg.group_by.empty() ||
          col_idx >= agg.group_by.size() || agg.group_by[col_idx] == nullptr ||
          agg.group_by[col_idx]->kind != PhysicalExprKind::COLUMN_REF) {
        return;
      }
      for (const auto& g : agg.group_by) {
        if (ExprIsVolatileOrHasSubquery(g.get())) {
          return;
        }
      }
      if (AggListHasVolatileOrSubquery(agg.aggregates)) {
        return;
      }
      const uint32_t child_col =
          static_cast<const PhysicalColumnRefExpr&>(*agg.group_by[col_idx])
              .col_idx;
      TraceProbeColumnToScans(agg.children[0].get(), child_col, expected_type,
                              out);
      return;
    }

    case PhysicalPlanKind::STREAM_AGG: {
      const auto& agg = static_cast<const PhysicalStreamAggNode&>(*node);
      if (agg.children.size() != 1 || agg.children[0] == nullptr ||
          agg.group_by.empty() || col_idx >= agg.group_by.size() ||
          agg.group_by[col_idx] == nullptr ||
          agg.group_by[col_idx]->kind != PhysicalExprKind::COLUMN_REF) {
        return;
      }
      for (const auto& g : agg.group_by) {
        if (ExprIsVolatileOrHasSubquery(g.get())) {
          return;
        }
      }
      if (AggListHasVolatileOrSubquery(agg.aggregates)) {
        return;
      }
      const uint32_t child_col =
          static_cast<const PhysicalColumnRefExpr&>(*agg.group_by[col_idx])
              .col_idx;
      TraceProbeColumnToScans(agg.children[0].get(), child_col, expected_type,
                              out);
      return;
    }

    case PhysicalPlanKind::WINDOW: {
      const auto& win = static_cast<const PhysicalWindowNode&>(*node);
      if (win.children.size() != 1 || win.children[0] == nullptr ||
          col_idx >= win.children[0]->schema.size()) {
        return;
      }
      // Filtering input rows before a Window is sound strictly when `col_idx`
      // is a pure `PARTITION BY` column (pruning whole partitions cleanly) and
      // no expression in `partition_by` / `order_by` / `windows` has side
      // effects or subqueries.
      bool matches_partition_by = false;
      for (const auto& p : win.partition_by) {
        if (ExprIsVolatileOrHasSubquery(p.get())) {
          return;
        }
        if (p != nullptr && p->kind == PhysicalExprKind::COLUMN_REF &&
            static_cast<const PhysicalColumnRefExpr&>(*p).col_idx == col_idx) {
          matches_partition_by = true;
        }
      }
      if (!matches_partition_by) {
        return;
      }
      for (const PhysicalOrderByItem& ob : win.order_by) {
        if (ExprIsVolatileOrHasSubquery(ob.expr.get())) {
          return;
        }
      }
      for (const auto& w : win.windows) {
        if (WindowSpecHasVolatileOrSubquery(w)) {
          return;
        }
      }
      TraceProbeColumnToScans(win.children[0].get(), col_idx, expected_type,
                              out);
      return;
    }

    case PhysicalPlanKind::PARTITIONED_TOP_N: {
      const auto& ptn = static_cast<const PhysicalPartitionedTopNNode&>(*node);
      if (ptn.children.size() != 1 || ptn.children[0] == nullptr ||
          col_idx >= ptn.children[0]->schema.size()) {
        return;
      }
      bool matches_partition_by = false;
      for (const auto& p : ptn.partition_by) {
        if (ExprIsVolatileOrHasSubquery(p.get())) {
          return;
        }
        if (p != nullptr && p->kind == PhysicalExprKind::COLUMN_REF &&
            static_cast<const PhysicalColumnRefExpr&>(*p).col_idx == col_idx) {
          matches_partition_by = true;
        }
      }
      if (!matches_partition_by) {
        return;
      }
      for (const PhysicalOrderByItem& ob : ptn.order_by) {
        if (ExprIsVolatileOrHasSubquery(ob.expr.get())) {
          return;
        }
      }
      TraceProbeColumnToScans(ptn.children[0].get(), col_idx, expected_type,
                              out);
      return;
    }

    case PhysicalPlanKind::HASH_JOIN: {
      auto& hj = static_cast<PhysicalHashJoinNode&>(*node);
      if (hj.children.size() != 2 || hj.children[0] == nullptr ||
          hj.children[1] == nullptr) {
        return;
      }

      const size_t build_cols = hj.children[0]->schema.size();
      const size_t probe_cols = hj.children[1]->schema.size();

      bool trace_build = false;
      uint32_t child_col = 0;

      if (hj.join_type == JoinType::SEMI || hj.join_type == JoinType::ANTI) {
        if (col_idx >= probe_cols) {
          return;
        }
        trace_build = false;
        child_col = col_idx;
      } else if (hj.join_type == JoinType::MARK ||
                 hj.join_type == JoinType::SINGLE ||
                 hj.join_type == JoinType::FULL) {
        // Never push through MARK / SINGLE (preserves 3VL & `21000` errors)
        // or FULL outer joins.
        return;
      } else {
        if (hj.output_build_first) {
          if (col_idx < build_cols) {
            trace_build = true;
            child_col = col_idx;
          } else if (col_idx < build_cols + probe_cols) {
            trace_build = false;
            child_col = static_cast<uint32_t>(col_idx - build_cols);
          } else {
            return;
          }
        } else {
          if (col_idx < probe_cols) {
            trace_build = false;
            child_col = col_idx;
          } else if (col_idx < probe_cols + build_cols) {
            trace_build = true;
            child_col = static_cast<uint32_t>(col_idx - probe_cols);
          } else {
            return;
          }
        }
      }

      // Strict C6 safety check:
      //   - Into Build (`children[0]`): ONLY `INNER` / `LEFT`.
      //   - Into Probe (`children[1]`): ONLY `INNER` / `RIGHT` / `SEMI` /
      //     `ANTI`.
      if (trace_build) {
        if (hj.join_type != JoinType::INNER && hj.join_type != JoinType::LEFT) {
          return;
        }
        TraceProbeColumnToScans(hj.children[0].get(), child_col, expected_type,
                                out);
      } else {
        if (hj.join_type != JoinType::INNER &&
            hj.join_type != JoinType::RIGHT &&
            hj.join_type != JoinType::SEMI && hj.join_type != JoinType::ANTI) {
          return;
        }
        TraceProbeColumnToScans(hj.children[1].get(), child_col, expected_type,
                                out);
      }

      // Downward-only transitive cross-side propagation:
      //   - `INNER`: propagate across any matching non-null-safe equi-key into
      //     the sibling child (both Build <-> Probe).
      //   - `SEMI`: propagate from Probe (`children[1]`) into Build
      //     (`children[0]`) across a matching non-null-safe equi-key.
      //   - NEVER propagate into `ANTI` build, `LEFT` probe, `RIGHT` build,
      //     `FULL`, `MARK`, or `SINGLE`.
      const bool allow_cross =
          (hj.join_type == JoinType::INNER) ||
          (!trace_build && hj.join_type == JoinType::SEMI);
      if (allow_cross) {
        const size_t n_keys =
            std::min(hj.build_keys.size(), hj.probe_keys.size());
        for (size_t k = 0; k < n_keys; ++k) {
          if (k < hj.null_safe_keys.size() && hj.null_safe_keys[k]) {
            continue;
          }
          const PhysicalExpr* bk = hj.build_keys[k].get();
          const PhysicalExpr* pk = hj.probe_keys[k].get();
          if (bk == nullptr || pk == nullptr ||
              bk->kind != PhysicalExprKind::COLUMN_REF ||
              pk->kind != PhysicalExprKind::COLUMN_REF ||
              bk->return_type != expected_type ||
              pk->return_type != expected_type) {
            continue;
          }
          const uint32_t bcol =
              static_cast<const PhysicalColumnRefExpr&>(*bk).col_idx;
          const uint32_t pcol =
              static_cast<const PhysicalColumnRefExpr&>(*pk).col_idx;
          if (trace_build && bcol == child_col) {
            TraceProbeColumnToScans(hj.children[1].get(), pcol, expected_type,
                                    out);
          } else if (!trace_build && pcol == child_col) {
            TraceProbeColumnToScans(hj.children[0].get(), bcol, expected_type,
                                    out);
          }
        }
      }
      return;
    }

    case PhysicalPlanKind::MERGE_JOIN: {
      auto& mj = static_cast<PhysicalMergeJoinNode&>(*node);
      if (mj.children.size() != 2 || mj.children[0] == nullptr ||
          mj.children[1] == nullptr) {
        return;
      }
      if (mj.join_type == JoinType::FULL || mj.join_type == JoinType::MARK ||
          mj.join_type == JoinType::SINGLE) {
        return;
      }

      const size_t left_cols = mj.children[0]->schema.size();
      const size_t right_cols = mj.children[1]->schema.size();

      bool trace_left = false;
      uint32_t child_col = 0;
      if (mj.join_type == JoinType::SEMI || mj.join_type == JoinType::ANTI) {
        if (col_idx >= left_cols) {
          return;
        }
        trace_left = true;
        child_col = col_idx;
      } else if (col_idx < left_cols) {
        trace_left = true;
        child_col = col_idx;
      } else if (col_idx < left_cols + right_cols) {
        trace_left = false;
        child_col = static_cast<uint32_t>(col_idx - left_cols);
      } else {
        return;
      }

      if (trace_left) {
        if (mj.join_type != JoinType::INNER && mj.join_type != JoinType::LEFT &&
            mj.join_type != JoinType::SEMI && mj.join_type != JoinType::ANTI) {
          return;
        }
        TraceProbeColumnToScans(mj.children[0].get(), child_col, expected_type,
                                out);
      } else {
        if (mj.join_type != JoinType::INNER &&
            mj.join_type != JoinType::RIGHT) {
          return;
        }
        TraceProbeColumnToScans(mj.children[1].get(), child_col, expected_type,
                                out);
      }

      const bool allow_cross =
          (mj.join_type == JoinType::INNER) ||
          (trace_left && mj.join_type == JoinType::SEMI);
      if (allow_cross) {
        const size_t n_keys =
            std::min(mj.left_keys.size(), mj.right_keys.size());
        for (size_t k = 0; k < n_keys; ++k) {
          const PhysicalExpr* lk = mj.left_keys[k].get();
          const PhysicalExpr* rk = mj.right_keys[k].get();
          if (lk == nullptr || rk == nullptr ||
              lk->kind != PhysicalExprKind::COLUMN_REF ||
              rk->kind != PhysicalExprKind::COLUMN_REF ||
              lk->return_type != expected_type ||
              rk->return_type != expected_type) {
            continue;
          }
          const uint32_t lcol =
              static_cast<const PhysicalColumnRefExpr&>(*lk).col_idx;
          const uint32_t rcol =
              static_cast<const PhysicalColumnRefExpr&>(*rk).col_idx;
          if (trace_left && lcol == child_col) {
            TraceProbeColumnToScans(mj.children[1].get(), rcol, expected_type,
                                    out);
          } else if (!trace_left && rcol == child_col) {
            TraceProbeColumnToScans(mj.children[0].get(), lcol, expected_type,
                                    out);
          }
        }
      }
      return;
    }

    default:
      return;
  }
}

namespace {

// Minimum estimated probe-side scan rows before attaching a Runtime Filter
// (Phase 6.2 H5.3). Small OLTP probe scans (`< 256` rows) and `< 256`-key
// point lookups never recoup RF build/publish/probe overhead, except when the
// build side is estimated empty (`< 1.0` row) where RF enables `IsAlwaysFalse()`
// zero-I/O short-circuiting.
inline constexpr double kMinRfProbeRows = 256.0;

[[nodiscard]] bool ShouldSkipRuntimeFilterForTarget(
    const PhysicalPlanNode* scan_node, double build_est_rows) noexcept {
  if (scan_node == nullptr) {
    return true;
  }

  // Single-key and small multi-key point lookups never benefit from a runtime
  // Bloom/bitset filter.
  if (scan_node->kind == PhysicalPlanKind::INDEX_SCAN) {
    const auto& idx_scan = static_cast<const PhysicalIndexScanNode&>(*scan_node);
    if (idx_scan.spec.AllPointLookups() &&
        idx_scan.spec.ranges.size() < kMinParallelIndexPointKeys) {
      return true;
    }
  }

  // Preserve empty-build `IsAlwaysFalse()` short-circuiting even on small
  // analyzed probe tables; otherwise skip RF below `kMinRfProbeRows`.
  if (build_est_rows >= 1.0 && scan_node->estimated_rows < kMinRfProbeRows) {
    return true;
  }

  return false;
}

}  // namespace

void AttachRuntimeFiltersRec(PhysicalPlanNode* node, uint32_t* next_filter_id) {
  if (node == nullptr) {
    return;
  }

  if (node->kind == PhysicalPlanKind::HASH_JOIN) {
    auto& hj = static_cast<PhysicalHashJoinNode&>(*node);
    const bool eligible_join =
        (hj.join_type == JoinType::INNER || hj.join_type == JoinType::SEMI ||
         hj.join_type == JoinType::LEFT);
    if (eligible_join && hj.children.size() == 2 && hj.children[1] != nullptr) {
      const double build_est_rows =
          (hj.children[0] != nullptr) ? hj.children[0]->estimated_rows : 0.0;
      struct ScanCompositeEntry {
        size_t build_key_idx = 0;
        uint32_t probe_col_idx = 0;
        uint32_t table_col_idx = 0;
      };
      // Deterministic scan order for composite RF emission.
      std::vector<PhysicalPlanNode*> scan_order;
      std::unordered_map<PhysicalPlanNode*, std::vector<ScanCompositeEntry>>
          scan_keys;

      const size_t n_keys =
          std::min(hj.build_keys.size(), hj.probe_keys.size());
      for (size_t k = 0; k < n_keys; ++k) {
        if (k < hj.null_safe_keys.size() && hj.null_safe_keys[k]) {
          continue;
        }
        const PhysicalExpr* b_key = hj.build_keys[k].get();
        const PhysicalExpr* p_key = hj.probe_keys[k].get();
        if (b_key == nullptr || p_key == nullptr ||
            p_key->kind != PhysicalExprKind::COLUMN_REF) {
          continue;
        }
        if (b_key->return_type.id == TypeId::SQL_NULL ||
            b_key->return_type.id == TypeId::INVALID ||
            b_key->return_type != p_key->return_type) {
          continue;
        }
        if (ExprIsVolatileOrHasSubquery(b_key) ||
            ExprIsVolatileOrHasSubquery(p_key)) {
          continue;
        }

        const uint32_t probe_col =
            static_cast<const PhysicalColumnRefExpr&>(*p_key).col_idx;
        std::vector<RfTargetScan> traced_targets;
        TraceProbeColumnToScans(hj.children[1].get(), probe_col,
                                b_key->return_type, &traced_targets);

        std::vector<RfTargetScan> targets;
        targets.reserve(traced_targets.size());
        for (const RfTargetScan& t : traced_targets) {
          if (!ShouldSkipRuntimeFilterForTarget(t.scan_node, build_est_rows)) {
            targets.push_back(t);
          }
        }
        if (targets.empty()) {
          continue;
        }

        // Attach ONE single-column RF producer on `hj` shared across all
        // traced target scans (enabling PK prefix range narrowing and
        // IndexScan exact IN-list / Min-Max tightening on every leaf).
        const uint32_t fid = (*next_filter_id)++;
        hj.rf_builds.push_back(RuntimeFilterBuildSpec{fid, k});
        for (const RfTargetScan& target : targets) {
          AttachProbeSpecToScan(
              target.scan_node,
              RuntimeFilterProbeSpec{fid, target.probe_col_idx,
                                     target.table_col_idx});

          auto [it, inserted] = scan_keys.try_emplace(target.scan_node);
          if (inserted) {
            scan_order.push_back(target.scan_node);
          }
          // Deduplicate by `build_key_idx` / `probe_col_idx` per scan leaf.
          bool dup = false;
          for (const auto& entry : it->second) {
            if (entry.build_key_idx == k ||
                entry.probe_col_idx == target.probe_col_idx) {
              dup = true;
              break;
            }
          }
          if (!dup) {
            it->second.push_back(ScanCompositeEntry{k, target.probe_col_idx,
                                                    target.table_col_idx});
          }
        }
      }

      // Multi-column composite RF emission (Phase 5.5b): whenever `>= 2`
      // distinct non-null-safe equi keys trace to the SAME probe scan leaf,
      // attach one additional composite RF eliminating cross-pair false
      // positives right inside the scan!
      for (PhysicalPlanNode* scan_node : scan_order) {
        const auto& entries = scan_keys[scan_node];
        if (entries.size() < 2) {
          continue;
        }
        std::vector<size_t> b_indices;
        std::vector<uint32_t> p_cols;
        std::vector<uint32_t> t_cols;
        b_indices.reserve(entries.size());
        p_cols.reserve(entries.size());
        t_cols.reserve(entries.size());
        for (const ScanCompositeEntry& e : entries) {
          b_indices.push_back(e.build_key_idx);
          p_cols.push_back(e.probe_col_idx);
          t_cols.push_back(e.table_col_idx);
        }
        const uint32_t comp_fid = (*next_filter_id)++;
        hj.rf_builds.push_back(RuntimeFilterBuildSpec{
            comp_fid, b_indices[0], std::move(b_indices)});
        AttachProbeSpecToScan(
            scan_node,
            RuntimeFilterProbeSpec{comp_fid, p_cols[0], t_cols[0],
                                   std::move(p_cols), std::move(t_cols)});
      }
    }
  }

  for (auto& child : node->children) {
    AttachRuntimeFiltersRec(child.get(), next_filter_id);
  }
}

}  // namespace

void AttachRuntimeFilters(PhysicalPlanNode* root) {
  uint32_t next_filter_id = 0;
  AttachRuntimeFiltersRec(root, &next_filter_id);
}

}  // namespace rocksql::physical_opt_detail
