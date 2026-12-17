#pragma once

// =============================================================================
// optimizer/physical/physical_lowering_helpers.hpp — Shared Physical Slot-Resolution Utils
// =============================================================================
//
// Declares the pure logical-to-physical lowering utilities (`SlotMap`,
// `LowerContext`, `BuildSlotMap`, `AnnotateNodeCost`,
// `CompileSubqueryPhysicalPlan`) implemented in
// `src/optimizer/physical_planner.cpp` and consumed by
// `src/optimizer/physical_optimizer.cpp`.
// =============================================================================

#include <bit>
#include <cstdint>
#include <functional>
#include <memory>
#include <string_view>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr.hpp"
#include "common/base/status.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/physical_properties.hpp"
#include "optimizer/logical_plan.hpp"
#include "optimizer/optimizer_context.hpp"
#include "optimizer/physical/physical_optimizer.hpp"
#include "plan/physical_plan.hpp"

namespace rocksql::planner_detail {

using SlotMap = ankerl::unordered_dense::map<ColumnBinding, uint32_t>;

// Memoization key for ordered child probes that failed to satisfy
// `required_order` under `limit_sentinel` (`enclosing_limit_rows.value_or(-1.0)`).
// Including `strict_prefix_count` and `limit_sentinel` guarantees a failed probe
// under one strictness or LIMIT context never masks a valid probe under another.
struct OrderProbeKey {
  const LogicalPlanNode* node = nullptr;
  OrderSpec required_order;
  double limit_sentinel = -1.0;

  bool operator==(const OrderProbeKey& other) const noexcept {
    if (node != other.node ||
        required_order.strict_prefix_count !=
            other.required_order.strict_prefix_count ||
        required_order.keys.size() != other.required_order.keys.size() ||
        std::bit_cast<uint64_t>(limit_sentinel) !=
            std::bit_cast<uint64_t>(other.limit_sentinel)) {
      return false;
    }
    for (size_t i = 0; i < required_order.keys.size(); ++i) {
      const OrderKey& a = required_order.keys[i];
      const OrderKey& b = other.required_order.keys[i];
      if (a.binding != b.binding || a.is_desc != b.is_desc ||
          a.nulls_first != b.nulls_first) {
        return false;
      }
    }
    return true;
  }
};

struct OrderProbeKeyHash {
  size_t operator()(const OrderProbeKey& key) const noexcept {
    size_t h = std::hash<const LogicalPlanNode*>{}(key.node);
    auto mix = [&](size_t v) noexcept {
      h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    mix(std::hash<size_t>{}(key.required_order.strict_prefix_count));
    mix(std::hash<uint64_t>{}(std::bit_cast<uint64_t>(key.limit_sentinel)));
    for (const OrderKey& k : key.required_order.keys) {
      mix(std::hash<uint64_t>{}(k.binding.table_index));
      mix(std::hash<uint32_t>{}(k.binding.column_index));
      mix(static_cast<size_t>((k.is_desc ? 2u : 0u) |
                              (k.nulls_first ? 1u : 0u)));
    }
    return h;
  }
};

using FailedOrderProbeCache =
    ankerl::unordered_dense::set<OrderProbeKey, OrderProbeKeyHash>;

// Resolved outer column binding `(table_index, col_idx) -> physical_slot`
// stored losslessly (full 64-bit `table_index`) in `SubqueryMemoKey`.
struct OuterSlotBindingEntry {
  uint64_t table_index = 0;
  uint32_t col_idx = 0;
  uint32_t slot = 0;

  bool operator==(const OuterSlotBindingEntry&) const noexcept = default;
  auto operator<=>(const OuterSlotBindingEntry&) const noexcept = default;
};

// Per-compile memoization key for `BoundSubqueryExpr` physical compilation.
//   - `orig_subquery` points to the immutable original `BoundSelect` inside the
//     `LogicalPlanNode` (never to a temporary `cloned_sub`).
//   - `outer_slot_fingerprint` is empty for uncorrelated subqueries
//     (`!sub.is_correlated`), and holds sorted unique
//     `{table_index, col_idx, slot}` entries for correlated subqueries so
//     competing optimizer candidates with identical outer-slot bindings reuse
//     the compiled physical plan in O(1), while differing outer layouts miss
//     cleanly and compile with exact slot bindings.
struct SubqueryMemoKey {
  const BoundSelect* orig_subquery = nullptr;
  std::vector<OuterSlotBindingEntry> outer_slot_fingerprint;

  bool operator==(const SubqueryMemoKey& other) const noexcept = default;
};

struct SubqueryMemoKeyHash {
  size_t operator()(const SubqueryMemoKey& key) const noexcept {
    size_t h = std::hash<const BoundSelect*>{}(key.orig_subquery);
    auto mix = [&](size_t v) noexcept {
      h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    mix(key.outer_slot_fingerprint.size());
    for (const OuterSlotBindingEntry& entry : key.outer_slot_fingerprint) {
      mix(std::hash<uint64_t>{}(entry.table_index));
      mix(std::hash<uint32_t>{}(entry.col_idx));
      mix(std::hash<uint32_t>{}(entry.slot));
    }
    return h;
  }
};

struct SubqueryCompileMemo {
  ankerl::unordered_dense::map<SubqueryMemoKey,
                               std::shared_ptr<const PhysicalPlanNode>,
                               SubqueryMemoKeyHash>
      cache;
  uint64_t hits = 0;
  uint64_t misses = 0;
};

// Immutable lowering environment threaded recursively through physical
// optimization and expression slot resolution so nested `BoundSubqueryExpr`
// pre-planning observes the exact same `OptimizerContext` as the enclosing
// query.
struct LowerContext {
  OptimizerContext opt_ctx;

  // Caps secondary ordered child re-explorations inside nested join / aggregate
  // trees so deep 10-way joins stay strictly linear-time while smaller trees
  // receive full ordered access-path exploration.
  int* merge_explore_budget = nullptr;

  // Per-`PhysicalOptimizer::Optimize` call cache of `(node, required_order,
  // limit_sentinel)` probes known not to satisfy `required_order`, avoiding
  // redundant ordered retries across sibling join/aggregate candidates.
  FailedOrderProbeCache* failed_order_probes = nullptr;

  // Stack of enclosing `LogicalDependentJoin` left-side `SlotMap`s ordered
  // from outermost (`index 0`) to immediate enclosing outer relation
  // (`back()`).
  std::vector<const SlotMap*> outer_slot_stack;

  // Injected subquery compilation callback supplied by
  // `Planner::CreatePhysicalPlan`.
  PhysicalOptimizer::SubqueryCompileFn compile_subquery = nullptr;

  // Set strictly when lowering target child scans of `LOCK_ROWS`, `UPDATE`,
  // and `DELETE` so DML and pessimistic row-locking scans ALWAYS execute on
  // the authoritative `ROW_ROCKSDB` store rather than a columnar replica.
  bool force_row_store = false;
};

// Maps each `ColumnBinding` in `bindings` to its 0-based physical slot index.
[[nodiscard]] Result<SlotMap> BuildSlotMap(
    const std::vector<ColumnBinding>& bindings, std::string_view context_label);

// Default subquery physical compiler used when `LowerContext::compile_subquery`
// is null (e.g. direct `PhysicalOptimizer::Optimize` unit tests).
[[nodiscard]] Result<std::shared_ptr<const PhysicalPlanNode>>
CompileSubqueryPhysicalPlan(const BoundSelect& subquery,
                            const OptimizerContext& parent_ctx);

// Annotates a freshly constructed `PhysicalPlanNode` with `CostModel`
// `(rows, cost, startup_cost)` and O(1) bottom-up `estimated_row_width_bytes`.
// When `logical_props != nullptr`, consumes `logical_props->estimated_rows`
// directly before operator cost calculation so rows and cost never diverge.
void AnnotateNodeCost(PhysicalPlanNode* node, const LowerContext& lctx,
                      const LogicalProperties* logical_props = nullptr);

// Annotates an INLJ inner `PhysicalIndexScanNode` with its per-probe row count
// and single-threaded seek cost (`max_parallel_workers = 1`), keeping
// `physical_planner.cpp` the sole writer of `PhysicalPlanNode::estimated_*`.
void AnnotateInljInnerScanCost(PhysicalIndexScanNode* inner_scan,
                               double per_probe_rows, const LowerContext& lctx);

// Returns the cached `LogicalProperties` for `logical` when a pre-warmed
// `LogicalPropertyDeriver` is attached to `lctx.opt_ctx`, or `nullptr`.
[[nodiscard]] inline const LogicalProperties* LookupLogicalProps(
    const LogicalPlanNode& logical, const LowerContext& lctx) {
  return (lctx.opt_ctx.logical_props != nullptr)
             ? &lctx.opt_ctx.logical_props->Derive(logical)
             : nullptr;
}

// Computes the per-table-column `skip_detoast_columns` mask for a single-table
// non-`RETURNING` `PhysicalUpdateNode` and stamps it onto both `update_node`
// and its underlying target table scan (`SeqScan` / `IndexScan` /
// `MultiIndexScan` / `GinIndexScan`), enabling zero-amplification updates on
// unmodified or overwritten unreferenced TOAST columns.
void StampUpdateSkipDetoastColumns(PhysicalUpdateNode* update_node);

}  // namespace rocksql::planner_detail
