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
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "optimizer/expr_properties.hpp"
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
template <typename NodeT>
struct RfTargetScanT {
  NodeT* scan_node = nullptr;
  uint32_t probe_col_idx = 0;
  uint32_t table_col_idx = 0;

  bool operator==(const RfTargetScanT& o) const noexcept {
    return scan_node == o.scan_node && probe_col_idx == o.probe_col_idx &&
           table_col_idx == o.table_col_idx;
  }
};

using RfTargetScan = RfTargetScanT<PhysicalPlanNode>;
using ConstRfTargetScan = RfTargetScanT<const PhysicalPlanNode>;

bool ExprIsVolatileOrHasSubquery(const PhysicalExpr* expr) noexcept {
  return optimizer_detail::ExprHasVolatileOrSubquery(expr);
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

template <typename NodeT>
void AppendUniqueTarget(std::vector<RfTargetScanT<NodeT>>* out,
                        const RfTargetScanT<NodeT>& target) {
  for (const RfTargetScanT<NodeT>& existing : *out) {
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
// termination is guaranteed with zero cycles. Templated over `NodeT`
// (`PhysicalPlanNode` or `const PhysicalPlanNode`) so both mutation-time RF
// attachment and read-only `LowerJoinNode` RF cost estimation share one tracer.
template <typename NodeT>
void TraceProbeColumnToScans(NodeT* node, uint32_t col_idx,
                             const LogicalType& expected_type,
                             std::vector<RfTargetScanT<NodeT>>* out) {
  if (node == nullptr) {
    return;
  }

  switch (node->kind) {
    case PhysicalPlanKind::SEQ_SCAN: {
      const auto& scan = static_cast<const PhysicalSeqScanNode&>(*node);
      if (col_idx < scan.schema.size() &&
          col_idx < scan.projected_col_indices.size() &&
          scan.schema[col_idx].type == expected_type) {
        AppendUniqueTarget(
            out, RfTargetScanT<NodeT>{node, col_idx,
                                      scan.projected_col_indices[col_idx]});
      }
      return;
    }

    case PhysicalPlanKind::INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalIndexScanNode&>(*node);
      if (col_idx < scan.schema.size() &&
          col_idx < scan.projected_col_indices.size() &&
          scan.schema[col_idx].type == expected_type) {
        AppendUniqueTarget(
            out, RfTargetScanT<NodeT>{node, col_idx,
                                      scan.projected_col_indices[col_idx]});
      }
      return;
    }

    case PhysicalPlanKind::MULTI_INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalMultiIndexScanNode&>(*node);
      if (col_idx < scan.schema.size() &&
          col_idx < scan.projected_col_indices.size() &&
          scan.schema[col_idx].type == expected_type) {
        AppendUniqueTarget(
            out, RfTargetScanT<NodeT>{node, col_idx,
                                      scan.projected_col_indices[col_idx]});
      }
      return;
    }

    case PhysicalPlanKind::FILTER: {
      const auto& filt = static_cast<const PhysicalFilterNode&>(*node);
      if (filt.children.size() != 1 ||
          ExprIsVolatileOrHasSubquery(filt.predicate.get())) {
        return;
      }
      TraceProbeColumnToScans<NodeT>(filt.children[0].get(), col_idx,
                                     expected_type, out);
      return;
    }

    case PhysicalPlanKind::PROJECTION: {
      const auto& proj = static_cast<const PhysicalProjectionNode&>(*node);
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
      TraceProbeColumnToScans<NodeT>(proj.children[0].get(), child_col,
                                     expected_type, out);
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
      TraceProbeColumnToScans<NodeT>(s.children[0].get(), col_idx,
                                     expected_type, out);
      return;
    }

    case PhysicalPlanKind::DISTINCT:
    case PhysicalPlanKind::SORTED_DISTINCT: {
      if (node->children.size() != 1 || node->children[0] == nullptr ||
          col_idx >= node->children[0]->schema.size()) {
        return;
      }
      TraceProbeColumnToScans<NodeT>(node->children[0].get(), col_idx,
                                     expected_type, out);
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
      TraceProbeColumnToScans<NodeT>(agg.children[0].get(), child_col,
                                     expected_type, out);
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
      TraceProbeColumnToScans<NodeT>(agg.children[0].get(), child_col,
                                     expected_type, out);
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
      TraceProbeColumnToScans<NodeT>(win.children[0].get(), col_idx,
                                     expected_type, out);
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
      TraceProbeColumnToScans<NodeT>(ptn.children[0].get(), col_idx,
                                     expected_type, out);
      return;
    }

    case PhysicalPlanKind::HASH_JOIN: {
      const auto& hj = static_cast<const PhysicalHashJoinNode&>(*node);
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
        TraceProbeColumnToScans<NodeT>(hj.children[0].get(), child_col,
                                       expected_type, out);
      } else {
        if (hj.join_type != JoinType::INNER &&
            hj.join_type != JoinType::RIGHT &&
            hj.join_type != JoinType::SEMI && hj.join_type != JoinType::ANTI) {
          return;
        }
        TraceProbeColumnToScans<NodeT>(hj.children[1].get(), child_col,
                                       expected_type, out);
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
            TraceProbeColumnToScans<NodeT>(hj.children[1].get(), pcol,
                                           expected_type, out);
          } else if (!trace_build && pcol == child_col) {
            TraceProbeColumnToScans<NodeT>(hj.children[0].get(), bcol,
                                           expected_type, out);
          }
        }
      }
      return;
    }

    case PhysicalPlanKind::MERGE_JOIN: {
      const auto& mj = static_cast<const PhysicalMergeJoinNode&>(*node);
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
        TraceProbeColumnToScans<NodeT>(mj.children[0].get(), child_col,
                                       expected_type, out);
      } else {
        if (mj.join_type != JoinType::INNER &&
            mj.join_type != JoinType::RIGHT) {
          return;
        }
        TraceProbeColumnToScans<NodeT>(mj.children[1].get(), child_col,
                                       expected_type, out);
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
            TraceProbeColumnToScans<NodeT>(mj.children[1].get(), rcol,
                                           expected_type, out);
          } else if (!trace_left && rcol == child_col) {
            TraceProbeColumnToScans<NodeT>(mj.children[0].get(), lcol,
                                           expected_type, out);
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
      ankerl::unordered_dense::map<PhysicalPlanNode*, std::vector<ScanCompositeEntry>>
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
        TraceProbeColumnToScans<PhysicalPlanNode>(
            hj.children[1].get(), probe_col, b_key->return_type,
            &traced_targets);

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

double EstimatePhysicalHashJoinRfSavings(
    JoinType phys_join_type, bool spilled, const PhysicalPlanNode& build_node,
    const PhysicalPlanNode& probe_node,
    const std::vector<std::unique_ptr<BoundExpr>>& build_keys,
    const std::vector<std::unique_ptr<BoundExpr>>& probe_keys,
    const planner_detail::SlotMap& probe_slots,
    const std::vector<bool>& null_safe_keys,
    const LogicalColumnStatMap& build_stats,
    const LogicalColumnStatMap& probe_stats, const OptimizerContext& ctx) {
  constexpr double kRfSavingsWeight = 0.5;
  constexpr double kRfMinSelectivity = 0.05;
  constexpr double kRfMaxBeneficialSelectivity = 0.85;

  if (!ctx.config.toggles.enable_runtime_filter ||
      !ctx.config.toggles.enable_hashjoin || spilled) {
    return 0.0;
  }

  // Strictly match `AttachRuntimeFiltersRec`: only `INNER`, `SEMI`, and
  // build-outer `LEFT` physical HashJoins publish Runtime Filters.
  const bool eligible_join = (phys_join_type == JoinType::INNER ||
                              phys_join_type == JoinType::SEMI ||
                              phys_join_type == JoinType::LEFT);
  if (!eligible_join) {
    return 0.0;
  }

  const double build_rows = build_node.estimated_rows;
  const double probe_rows = probe_node.estimated_rows;
  if (build_rows <= 0.0 || probe_rows < kMinRfProbeRows) {
    return 0.0;
  }

  // Bloom non-saturation gate matching `runtime_filter.cpp` (`max_bloom_bits /
  // 2 = max_bloom_bytes * 4`).
  const size_t max_bloom_bytes = std::min<size_t>(
      2ULL * 1024ULL * 1024ULL,
      std::max<size_t>(64ULL * 1024ULL,
                       static_cast<size_t>(ctx.config.work_mem_bytes / 4ULL)));
  if (build_rows > static_cast<double>(max_bloom_bytes) * 4.0) {
    return 0.0;
  }

  auto estimate_key_ndv = [](const BoundExpr* expr, double side_rows,
                             const LogicalColumnStatMap& stats) noexcept {
    const double clamped_rows = std::max(1.0, side_rows);
    if (expr != nullptr && expr->kind == BoundExprKind::COLUMN_REF) {
      const auto& cref = static_cast<const BoundColumnRefExpr&>(*expr);
      const auto it = stats.find(cref.binding);
      if (it != stats.end() && it->second.col_stats.has_value() &&
          it->second.col_stats->ndv > 0) {
        return std::min(clamped_rows,
                        static_cast<double>(it->second.col_stats->ndv));
      }
    }
    return clamped_rows;
  };

  double best_savings = 0.0;
  const size_t n_keys = std::min(build_keys.size(), probe_keys.size());
  for (size_t k = 0; k < n_keys; ++k) {
    if (k < null_safe_keys.size() && null_safe_keys[k]) {
      continue;
    }

    const BoundExpr* b_key = build_keys[k].get();
    const BoundExpr* p_key = probe_keys[k].get();
    if (b_key == nullptr || p_key == nullptr ||
        p_key->kind != BoundExprKind::COLUMN_REF) {
      continue;
    }
    if (b_key->return_type.id == TypeId::SQL_NULL ||
        b_key->return_type.id == TypeId::INVALID ||
        b_key->return_type != p_key->return_type) {
      continue;
    }
    if (optimizer_detail::ExprHasVolatileOrSubquery(b_key) ||
        optimizer_detail::ExprHasVolatileOrSubquery(p_key)) {
      continue;
    }

    const auto& p_col = static_cast<const BoundColumnRefExpr&>(*p_key);
    const auto slot_it = probe_slots.find(p_col.binding);
    if (slot_it == probe_slots.end()) {
      continue;
    }

    std::vector<ConstRfTargetScan> traced_targets;
    TraceProbeColumnToScans<const PhysicalPlanNode>(
        &probe_node, slot_it->second, b_key->return_type, &traced_targets);

    // Filter traced targets through the exact same `ShouldSkipRuntimeFilterForTarget`
    // predicate used by `AttachRuntimeFiltersRec` so small OLTP point-lookup
    // scans never receive unearned RF savings.
    double target_scan_cost = 0.0;
    ankerl::unordered_dense::set<const PhysicalPlanNode*> seen_scans;
    for (const ConstRfTargetScan& t : traced_targets) {
      if (ShouldSkipRuntimeFilterForTarget(t.scan_node, build_rows)) {
        continue;
      }
      if (seen_scans.insert(t.scan_node).second) {
        target_scan_cost += std::max(0.0, t.scan_node->estimated_cost);
      }
    }
    if (target_scan_cost <= 0.0) {
      continue;
    }

    const double build_ndv = estimate_key_ndv(b_key, build_rows, build_stats);
    const double probe_ndv = estimate_key_ndv(p_key, probe_rows, probe_stats);
    const double rf_sel = std::clamp(build_ndv / std::max(1.0, probe_ndv),
                                     kRfMinSelectivity, 1.0);
    if (rf_sel >= kRfMaxBeneficialSelectivity) {
      continue;
    }

    const double reducible_cost =
        target_scan_cost + probe_rows * ctx.config.cost.hash_probe_row_cost;
    const double cand_savings =
        reducible_cost * (1.0 - rf_sel) * kRfSavingsWeight;
    if (cand_savings > best_savings) {
      best_savings = cand_savings;
    }
  }

  return best_savings;
}

}  // namespace rocksql::physical_opt_detail
