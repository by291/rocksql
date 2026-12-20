// =============================================================================
// optimizer/physical/physical_scan_candidates.cpp — Leaf Scan, Sort & Limit Lowering
// =============================================================================
//
// Implements unified leaf storage access-path search (`LowerGetLeaf`, competing
// `ROW_ROCKSDB` vs `COLUMNAR_PAX` SeqScan, filter-driven single/multi-index
// B-Tree candidates, order-driven index candidates, and BM25/Trigram filter
// candidates) along with sort-elimination (`LowerSortNode`) and Top-N/limit
// fusion (`LowerLimitNode`, competing HNSW, BM25, and Trigram Top-K scans).
// =============================================================================

#include "optimizer/physical/physical_optimizer_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/binder.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "binder/expr_canonicalizer.hpp"
#include "binder/predicate_implication.hpp"
#include "catalog/partition_directory.hpp"
#include "function/scalar_function.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/physical_properties.hpp"
#include "optimizer/cbo/cost_model.hpp"
#include "optimizer/cbo/selectivity_estimator.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_internal.hpp"
#include "optimizer/physical/index_selection_internal.hpp"
#include "optimizer/physical/physical_expr_lowering.hpp"
#include "optimizer/physical/physical_lowering_helpers.hpp"
#include "plan/physical_expr.hpp"

namespace rocksql::physical_opt_detail {
namespace {

using planner_detail::AnnotateNodeCost;
using planner_detail::BuildSlotMap;
using planner_detail::LookupLogicalProps;
using planner_detail::LowerContext;
using planner_detail::SlotMap;

// Maximum `limit + offset` threshold for propagating a small per-batch row cap
// onto an unfiltered leaf `PhysicalSeqScanNode` or `PhysicalIndexScanNode`.
// Keeps small-LIMIT OLTP probes on compact `<= 16`-row `DataChunk`s without
// fragmenting larger OLAP scans.
constexpr size_t kMaxSmallLimitBatchCap = 16;

// Walks strictly through pass-through `{PROJECTION, LIMIT}` nodes below a
// bounded `PhysicalLimitNode` and stamps `max_batch_rows` onto an unfiltered
// leaf `PhysicalSeqScanNode` or `PhysicalIndexScanNode` (with empty
// `rf_probes`). Stops immediately on any `FILTER`, `LOCK_ROWS`, `SORT`, `JOIN`,
// `AGG`, etc. so selective operators never starve on tiny batches.
void PropagateSmallLimitBatchCap(PhysicalPlanNode* node, size_t cap) noexcept {
  if (cap == 0 || cap > kMaxSmallLimitBatchCap) {
    return;
  }

  PhysicalPlanNode* cur = node;
  while (cur != nullptr) {
    switch (cur->kind) {
      case PhysicalPlanKind::PROJECTION:
      case PhysicalPlanKind::LIMIT:
        if (cur->children.size() != 1) {
          return;
        }
        cur = cur->children[0].get();
        break;

      case PhysicalPlanKind::SEQ_SCAN: {
        auto* scan = static_cast<PhysicalSeqScanNode*>(cur);
        if (scan->rf_probes.empty()) {
          scan->max_batch_rows = (scan->max_batch_rows == 0)
                                     ? cap
                                     : std::min(scan->max_batch_rows, cap);
        }
        return;
      }

      case PhysicalPlanKind::INDEX_SCAN: {
        auto* idx = static_cast<PhysicalIndexScanNode*>(cur);
        if (idx->rf_probes.empty()) {
          idx->max_batch_rows = (idx->max_batch_rows == 0)
                                    ? cap
                                    : std::min(idx->max_batch_rows, cap);
        }
        return;
      }

      case PhysicalPlanKind::PARTITION_APPEND: {
        auto* app = static_cast<PhysicalPartitionAppendNode*>(cur);
        if (app->rf_probes.empty()) {
          for (auto& ch : app->children) {
            PropagateSmallLimitBatchCap(ch.get(), cap);
          }
        }
        return;
      }

      default:
        return;
    }
  }
}

// Walks strictly through pass-through `{PROJECTION, LIMIT}` nodes below a
// bounded `PhysicalLimitNode` and stamps `row_limit_hint` onto an unfiltered
// `PhysicalPartitionAppendNode` so streaming `LIMIT` stops opening trailing
// child partitions as soon as the limit is satisfied.
void PropagatePartitionAppendLimitHint(PhysicalPlanNode* node,
                                       uint64_t limit_plus_offset) noexcept {
  if (limit_plus_offset == 0) {
    return;
  }

  PhysicalPlanNode* cur = node;
  while (cur != nullptr) {
    switch (cur->kind) {
      case PhysicalPlanKind::PROJECTION:
      case PhysicalPlanKind::LIMIT:
        if (cur->children.size() != 1) {
          return;
        }
        cur = cur->children[0].get();
        break;

      case PhysicalPlanKind::PARTITION_APPEND: {
        auto* app = static_cast<PhysicalPartitionAppendNode*>(cur);
        app->row_limit_hint = (app->row_limit_hint == 0)
                                  ? limit_plus_offset
                                  : std::min(app->row_limit_hint,
                                             limit_plus_offset);
        return;
      }

      default:
        return;
    }
  }
}

// Reverses a scalar binary comparison operator when the partition key column
// appears on the right-hand side (`$1 < k` -> `k > $1`).
[[nodiscard]] std::optional<BinaryOp> FlipDynamicPruneOp(BinaryOp op) noexcept {
  switch (op) {
    case BinaryOp::EQ:
      return BinaryOp::EQ;
    case BinaryOp::LT:
      return BinaryOp::GT;
    case BinaryOp::LTE:
      return BinaryOp::GTE;
    case BinaryOp::GT:
      return BinaryOp::LT;
    case BinaryOp::GTE:
      return BinaryOp::LTE;
    default:
      return std::nullopt;
  }
}

[[nodiscard]] std::optional<uint32_t> MatchPartitionKeyOrdinal(
    const BoundExpr* expr, uint64_t table_index,
    const std::vector<uint32_t>& key_col_indices) noexcept {
  if (expr == nullptr || expr->kind != BoundExprKind::COLUMN_REF) {
    return std::nullopt;
  }
  const auto& cref = static_cast<const BoundColumnRefExpr&>(*expr);
  if (cref.binding.table_index != table_index) {
    return std::nullopt;
  }
  for (uint32_t ord = 0; ord < static_cast<uint32_t>(key_col_indices.size());
       ++ord) {
    if (key_col_indices[ord] == cref.binding.column_index) {
      return ord;
    }
  }
  return std::nullopt;
}

void CollectOrDisjunctsFlat(const BoundExpr* expr,
                            std::vector<const BoundExpr*>* out) {
  if (expr == nullptr) {
    return;
  }
  if (expr->kind == BoundExprKind::BOOL &&
      static_cast<const BoundBoolExpr&>(*expr).op == BoolOp::OR) {
    const auto& b = static_cast<const BoundBoolExpr&>(*expr);
    for (const auto& arg : b.args) {
      CollectOrDisjunctsFlat(arg.get(), out);
    }
    return;
  }
  out->push_back(expr);
}

// Lowers extracted `$1..$n` dynamic pruning bound predicates from
// `LogicalPartitionPruningInfo` into compact binder-free `DynamicPruneClause`s.
Result<std::vector<DynamicPruneClause>> LowerDynamicPruneClauses(
    const std::vector<std::unique_ptr<BoundExpr>>& bound_preds,
    uint64_t table_index, const std::vector<uint32_t>& key_col_indices,
    const LowerContext& lctx) {
  std::vector<DynamicPruneClause> clauses;
  clauses.reserve(bound_preds.size());

  for (const std::unique_ptr<BoundExpr>& pred : bound_preds) {
    if (pred == nullptr) {
      continue;
    }

    if (pred->kind == BoundExprKind::BINARY) {
      const auto& bin = static_cast<const BoundBinaryExpr&>(*pred);
      BinaryOp op = bin.op;
      auto ord = MatchPartitionKeyOrdinal(bin.left.get(), table_index,
                                          key_col_indices);
      const BoundExpr* rhs = bin.right.get();
      if (!ord.has_value()) {
        auto flipped = FlipDynamicPruneOp(op);
        if (!flipped.has_value()) {
          continue;
        }
        ord = MatchPartitionKeyOrdinal(bin.right.get(), table_index,
                                       key_col_indices);
        if (!ord.has_value()) {
          continue;
        }
        op = *flipped;
        rhs = bin.left.get();
      }

      auto rhs_res = LowerBoundExprToPhysical(rhs, SlotMap{}, lctx);
      if (!rhs_res.ok()) {
        return rhs_res.status();
      }
      DynamicPruneClause clause;
      clause.part_key_ordinal = *ord;
      clause.op = op;
      clause.rhs_exprs.push_back(std::move(rhs_res).value());
      clauses.push_back(std::move(clause));
      continue;
    }

    if (pred->kind == BoundExprKind::BOOL &&
        static_cast<const BoundBoolExpr&>(*pred).op == BoolOp::OR) {
      std::vector<const BoundExpr*> disjuncts;
      CollectOrDisjunctsFlat(pred.get(), &disjuncts);
      if (disjuncts.size() < 2) {
        continue;
      }

      std::optional<uint32_t> ord;
      std::vector<std::unique_ptr<PhysicalExpr>> rhs_list;
      rhs_list.reserve(disjuncts.size());
      bool ok = true;
      for (const BoundExpr* d : disjuncts) {
        if (d == nullptr || d->kind != BoundExprKind::BINARY) {
          ok = false;
          break;
        }
        const auto& bin = static_cast<const BoundBinaryExpr&>(*d);
        if (bin.op != BinaryOp::EQ) {
          ok = false;
          break;
        }
        auto d_ord = MatchPartitionKeyOrdinal(bin.left.get(), table_index,
                                              key_col_indices);
        const BoundExpr* rhs = bin.right.get();
        if (!d_ord.has_value()) {
          d_ord = MatchPartitionKeyOrdinal(bin.right.get(), table_index,
                                           key_col_indices);
          rhs = bin.left.get();
        }
        if (!d_ord.has_value() || (ord.has_value() && *ord != *d_ord)) {
          ok = false;
          break;
        }
        ord = *d_ord;
        auto rhs_res = LowerBoundExprToPhysical(rhs, SlotMap{}, lctx);
        if (!rhs_res.ok()) {
          return rhs_res.status();
        }
        rhs_list.push_back(std::move(rhs_res).value());
      }

      if (ok && ord.has_value() && !rhs_list.empty()) {
        DynamicPruneClause clause;
        clause.part_key_ordinal = *ord;
        clause.op = BinaryOp::EQ;
        clause.is_in_list = true;
        clause.rhs_exprs = std::move(rhs_list);
        clauses.push_back(std::move(clause));
      }
    }
  }

  return clauses;
}

// Determines whether a `RANGE`-partitioned `PhysicalPartitionAppendNode` with
// no surviving `DEFAULT` partition can natively deliver `required_order` via
// monotonic branch concatenation (eliminating an enclosing `PhysicalSort`).
// Returns `+1` for ascending range-entry order, `-1` for descending order, or
// `0` when ordered concatenation cannot satisfy `required_order`.
[[nodiscard]] int CheckOrderedRangeConcatDirection(
    const PartitionDirectory& dir, uint64_t table_index,
    const std::vector<uint32_t>& key_col_indices,
    const std::vector<uint32_t>& surviving_ids,
    const OrderSpec& required_order) noexcept {
  if (required_order.Empty() || dir.strategy() != PartitionStrategy::RANGE ||
      key_col_indices.empty()) {
    return 0;
  }

  // `DEFAULT` may hold rows from arbitrary gaps or SQL NULLs, breaking
  // monotonic inter-partition ordering.
  const uint32_t def_id = dir.default_partition_id();
  if (def_id != 0) {
    for (uint32_t cid : surviving_ids) {
      if (cid == def_id) {
        return 0;
      }
    }
  }

  // Check leading `OrderKey` against partition key 0.
  const OrderKey& k0 = required_order.keys[0];
  if (k0.binding != ColumnBinding{table_index, key_col_indices[0]}) {
    return 0;
  }

  // Pure grouping-order requirements (`strict_prefix_count == 0`, e.g. from
  // `StreamAgg` / `SortedDistinct`) accept either direction; choose ascending.
  const bool want_desc =
      (required_order.strict_prefix_count > 0) ? k0.is_desc : false;

  const size_t arity = key_col_indices.size();
  const size_t strict_n =
      std::min(required_order.Size(), required_order.strict_prefix_count);

  if (arity == 1) {
    // Single-column `RANGE` partitions are strictly disjoint in `key_col_indices[0]`,
    // so ANY trailing `ORDER BY` tie-breaker columns after `key_0` are satisfied
    // automatically whenever every child delivers `required_order`!
    return want_desc ? -1 : 1;
  }

  // Multi-column `RANGE (k_0, k_1, ...)`: adjacent partitions may share the
  // same `k_0` boundary, so EVERY leading `OrderKey` up to `min(Size, arity)`
  // — including pure grouping orders (`strict_prefix_count == 0`, e.g.
  // `StreamAgg` / `SortedDistinct`) — must match `key_col_indices[j]`, and any
  // strict position (`j < strict_n`) must match `want_desc`.
  const size_t check_prefix = std::min(required_order.Size(), arity);
  for (size_t j = 1; j < check_prefix; ++j) {
    const OrderKey& kj = required_order.keys[j];
    if (kj.binding != ColumnBinding{table_index, key_col_indices[j]}) {
      return 0;
    }
    if (j < strict_n && kj.is_desc != want_desc) {
      return 0;
    }
  }
  // If more keys follow beyond `arity`, every `key_col_indices[0..arity-1]`
  // matched, so full-key tuples are strictly disjoint across partitions and
  // trailing tie-breakers are satisfied per child (provided all children are
  // pinned to the same `want_desc` direction on `[0..check_prefix-1]`).
  return want_desc ? -1 : 1;
}

// Lowers a partitioned parent `LogicalGet` using 0/1/K degeneration:
//   - 0 surviving children -> empty `PhysicalValuesNode`
//   - 1 surviving child    -> direct concrete child `LowerGetLeaf` (no append)
//   - K >= 2 children      -> heterogeneous `PhysicalPartitionAppendNode`
Result<LoweredPlan> LowerPartitionedGetLeaf(
    const LogicalGet& get, const LogicalFilter* enclosing_filter,
    const OrderSpec& required_order, std::optional<double> enclosing_limit_rows,
    const LowerContext& lctx, bool zero_output_cols) {
  const TableCatalogEntry& parent = *get.table;
  std::shared_ptr<const PartitionDirectory> dir =
      lctx.opt_ctx.catalog
          ? lctx.opt_ctx.catalog.GetPartitionDirectory(parent.table_id)
          : nullptr;

  std::vector<uint32_t> surviving_ids;
  uint32_t total_partitions = 0;
  uint32_t pruned_static = 0;
  const std::vector<std::unique_ptr<BoundExpr>>* dynamic_preds = nullptr;

  if (get.partition_pruning.has_value() &&
      get.partition_pruning->static_pruning_applied) {
    surviving_ids = get.partition_pruning->surviving_child_ids;
    total_partitions = get.partition_pruning->total_partition_count;
    pruned_static = (total_partitions >= surviving_ids.size())
                        ? static_cast<uint32_t>(total_partitions -
                                                surviving_ids.size())
                        : 0u;
    dynamic_preds = &get.partition_pruning->dynamic_prune_predicates;
  } else if (dir != nullptr) {
    if (dir->strategy() == PartitionStrategy::RANGE) {
      for (const PartitionDirectory::RangeEntry& re : dir->range_entries()) {
        surviving_ids.push_back(re.table_id);
      }
      if (dir->default_partition_id() != 0) {
        surviving_ids.push_back(dir->default_partition_id());
      }
    } else {
      surviving_ids = dir->all_child_ids();
    }
    total_partitions = static_cast<uint32_t>(surviving_ids.size());
  }

  // Resolve surviving concrete child `TableCatalogEntry` objects.
  std::vector<std::shared_ptr<const TableCatalogEntry>> children_entries;
  children_entries.reserve(surviving_ids.size());
  if (lctx.opt_ctx.catalog) {
    for (uint32_t cid : surviving_ids) {
      auto c_res = lctx.opt_ctx.catalog.GetTableById(cid);
      if (c_res.ok() && c_res.value() != nullptr) {
        children_entries.push_back(std::move(c_res).value());
      }
    }
  }

  // Case 0: All partitions pruned (or parent has 0 attached partitions) ->
  // zero-cost empty `PhysicalValuesNode`.
  if (children_entries.empty()) {
    auto empty_vals = std::make_unique<PhysicalValuesNode>(
        get.schema,
        std::vector<std::vector<std::unique_ptr<PhysicalExpr>>>{});
    AnnotateNodeCost(empty_vals.get(), lctx, LookupLogicalProps(get, lctx));
    return LoweredPlan{std::move(empty_vals), PhysicalProperties{}};
  }

  // Case 1: Exactly 1 surviving child -> degenerate directly to that concrete
  // child scan with zero `PhysicalPartitionAppendNode` wrapper overhead.
  if (children_entries.size() == 1) {
    LogicalGet child_get(children_entries[0], get.projected_col_indices,
                         get.schema, get.table_index);
    return LowerGetLeaf(child_get, enclosing_filter, required_order,
                        enclosing_limit_rows, lctx, zero_output_cols);
  }

  // Case K >= 2: Build heterogeneous `PhysicalPartitionAppendNode`.
  std::vector<uint32_t> key_col_indices;
  if (parent.partition_spec.has_value()) {
    key_col_indices.reserve(parent.partition_spec->key_col_ids.size());
    for (uint32_t cid : parent.partition_spec->key_col_ids) {
      if (auto idx = parent.FindColumnIndexById(cid); idx.has_value()) {
        key_col_indices.push_back(*idx);
      }
    }
  }

  // Check whether ordered `RANGE` concatenation can natively satisfy
  // `required_order` and eliminate an enclosing `PhysicalSort`.
  int range_order_dir = 0;
  if (dir != nullptr && !key_col_indices.empty()) {
    range_order_dir = CheckOrderedRangeConcatDirection(
        *dir, get.table_index, key_col_indices, surviving_ids, required_order);
  }

  if (range_order_dir < 0) {
    std::reverse(children_entries.begin(), children_entries.end());
  }

  // Pin every child's required order to a consistent monotonic direction across
  // `[0 .. min(required_order.Size(), arity) - 1]` so pure grouping orders
  // (`strict_prefix_count == 0`) cannot scan `p1` descending and `p2` ascending
  // and split shared boundary values across adjacent multi-column partitions.
  OrderSpec child_req_order;
  if (range_order_dir != 0) {
    child_req_order = required_order;
    const size_t pin_prefix =
        std::min(child_req_order.Size(), key_col_indices.size());
    const bool pin_desc = (range_order_dir < 0);
    for (size_t j = 0; j < pin_prefix; ++j) {
      child_req_order.keys[j].is_desc = pin_desc;
    }
    child_req_order.strict_prefix_count =
        std::max(child_req_order.strict_prefix_count, pin_prefix);
  }

  auto append = std::make_unique<PhysicalPartitionAppendNode>(
      get.table, get.projected_col_indices, get.schema);
  append->total_partition_count = total_partitions;
  append->statically_pruned_count = pruned_static;
  append->children.reserve(children_entries.size());
  append->child_table_ids.reserve(children_entries.size());

  // Lower each surviving child independently so each partition selects its own
  // optimal access path (`COLUMNAR_PAX`, child B-Tree/GIN/sidecar index, or
  // `ROW_ROCKSDB` `SeqScan`). Pass `zero_output_cols = false` so every child
  // branch emits an identical output schema matching `get.schema`.
  bool all_children_satisfy_order = (range_order_dir != 0);
  for (const auto& child_tbl : children_entries) {
    LogicalGet child_get(child_tbl, get.projected_col_indices, get.schema,
                         get.table_index);
    auto child_plan_res = LowerGetLeaf(child_get, enclosing_filter,
                                       child_req_order, enclosing_limit_rows,
                                       lctx, /*zero_output_cols=*/false);
    if (!child_plan_res.ok()) {
      return child_plan_res.status();
    }
    if (all_children_satisfy_order &&
        !OrderSatisfies(child_plan_res.value().props, child_req_order)) {
      all_children_satisfy_order = false;
    }
    append->child_table_ids.push_back(child_tbl->table_id);
    append->children.push_back(std::move(child_plan_res.value().node));
  }

  if (dynamic_preds != nullptr && !dynamic_preds->empty() &&
      !key_col_indices.empty()) {
    auto clauses_res = LowerDynamicPruneClauses(
        *dynamic_preds, get.table_index, key_col_indices, lctx);
    if (!clauses_res.ok()) {
      return clauses_res.status();
    }
    append->dynamic_prune_clauses = std::move(clauses_res).value();
  }

  PhysicalProperties out_props;
  if (all_children_satisfy_order) {
    append->preserve_order = true;
    out_props.order = required_order;
    for (uint32_t kcol : key_col_indices) {
      out_props.non_null_bindings.insert(ColumnBinding{get.table_index, kcol});
    }
    if (enclosing_filter != nullptr && enclosing_filter->predicate != nullptr) {
      out_props =
          PropagateFilterProperties(out_props, enclosing_filter->predicate.get());
    }
  }

  // Rule 2y: Delegate `estimated_rows`, `estimated_cost`, `estimated_startup_cost`,
  // and `estimated_row_width_bytes` exclusively to `CostModel` via `AnnotateNodeCost`.
  AnnotateNodeCost(append.get(), lctx, LookupLogicalProps(get, lctx));
  return LoweredPlan{std::move(append), std::move(out_props)};
}

}  // namespace

// -----------------------------------------------------------------------------
// Shared Sidecar Candidate Inspection Helpers
// -----------------------------------------------------------------------------

// Returns true iff `expr` references any local table `BoundColumnRefExpr`.
[[nodiscard]] bool BoundExprHasLocalColumnRef(const BoundExpr& expr) noexcept {
  bool found = false;
  VisitBoundExpr(expr, [&](const BoundExpr& e) {
    if (e.kind == BoundExprKind::COLUMN_REF) {
      found = true;
    }
  });
  return found;
}

// Returns true iff `expr` contains a `VOLATILE` scalar function call or
// subquery (unsafe to relocate above/below a `LIMIT` boundary).
[[nodiscard]] bool BoundExprHasVolatileOrSubquery(
    const BoundExpr& expr) noexcept {
  bool unsafe = false;
  VisitBoundExpr(expr, [&](const BoundExpr& e) {
    if (e.kind == BoundExprKind::SUBQUERY) {
      unsafe = true;
    } else if (e.kind == BoundExprKind::SCALAR_FUNC) {
      const auto& fn = static_cast<const BoundScalarFuncExpr&>(e);
      if (fn.func != nullptr &&
          fn.func->volatility == FunctionVolatility::VOLATILE) {
        unsafe = true;
      }
    }
  });
  return unsafe;
}

// Resolves a `BoundExpr` through an optional single-layer `LogicalProjection`
// if `expr` is a direct `BoundColumnRefExpr` pointing to one of `proj`'s output
// bindings; returns `expr` unchanged otherwise.
[[nodiscard]] const BoundExpr* ResolveSingleProjRef(
    const BoundExpr* expr, const LogicalProjection* proj) noexcept {
  if (expr == nullptr || proj == nullptr ||
      expr->kind != BoundExprKind::COLUMN_REF) {
    return expr;
  }
  const auto& ref = static_cast<const BoundColumnRefExpr&>(*expr);
  for (size_t i = 0; i < proj->bindings.size() && i < proj->expressions.size();
       ++i) {
    if (proj->bindings[i] == ref.binding) {
      return proj->expressions[i].get();
    }
  }
  return expr;
}

// Unified leaf access-path search for `LogicalGet` (optionally wrapped by an
// enclosing `LogicalFilter`). Competes up to four physical access paths under
// one `(required_order, enclosing_limit_rows, zero_output_cols)` cost model:
//   - Candidate 1: `PhysicalSeqScanNode` (row-store or `COLUMNAR_PAX`) +
//     optional `PhysicalFilterNode`.
//   - Candidate 2a: Filter-driven single-index `PhysicalIndexScanNode`
//     (single-range, single-OR multi-range, or 2-OR cross-product) with
//     direction / single-column unique NULL-partition probing.
//   - Candidate 2b: Filter-driven `PhysicalMultiIndexScanNode` (`BITMAP_OR` /
//     `BITMAP_AND`, including zero-column `COUNT(*)` projection shrinking when
//     `zero_output_cols && required_order.Empty() && residual == nullptr`).
//   - Candidate 3: Order-driven `PhysicalIndexScanNode` across PK and
//     MVCC-visible secondary indexes when `!required_order.Empty()` and the
//     current winner does not yet satisfy `required_order` (or `enable_seqscan`
//     is OFF).
Result<LoweredPlan> LowerGetLeaf(const LogicalGet& get,
                                 const LogicalFilter* enclosing_filter,
                                 const OrderSpec& required_order,
                                 std::optional<double> enclosing_limit_rows,
                                 const LowerContext& lctx,
                                 bool zero_output_cols) {
  if (get.table != nullptr && get.table->IsPartitionedParent()) {
    return LowerPartitionedGetLeaf(get, enclosing_filter, required_order,
                                   enclosing_limit_rows, lctx,
                                   zero_output_cols);
  }

  const OptimizerToggles& toggles = lctx.opt_ctx.config.toggles;
  const CostParameters& cost_params = lctx.opt_ctx.config.cost;
  const BoundExpr* raw_filter_pred = (enclosing_filter != nullptr)
                                         ? enclosing_filter->predicate.get()
                                         : nullptr;

  // Tokenizer plan invariance: rewrite any `bm25_match(cols..., q)` matching
  // an MVCC-visible non-`STANDARD` BM25 index on `get.table` into internal
  // `__bm25_match_tok(cols..., q, tok_id)` so `SeqScan`, `B-Tree + Filter`,
  // and `MultiIndexScan` evaluate identical tokenization to `Bm25IndexScan`.
  std::unique_ptr<BoundExpr> rewritten_filter_pred;
  if (raw_filter_pred != nullptr && get.table != nullptr &&
      get.bindings.size() == get.projected_col_indices.size()) {
    ankerl::unordered_dense::map<ColumnBinding, uint32_t> get_b2c;
    get_b2c.reserve(get.bindings.size());
    for (size_t i = 0; i < get.bindings.size(); ++i) {
      get_b2c.emplace(get.bindings[i], get.projected_col_indices[i]);
    }
    rewritten_filter_pred = RewriteBm25MatchForTableTokenizers(
        raw_filter_pred, *get.table, get_b2c, lctx.opt_ctx.snapshot_read_ts);
  }
  const BoundExpr* filter_pred =
      rewritten_filter_pred ? rewritten_filter_pred.get() : raw_filter_pred;

  std::optional<SlotMap> get_slots;
  auto ensure_get_slots = [&]() -> Result<const SlotMap*> {
    if (!get_slots.has_value()) {
      auto slots_res = BuildSlotMap(get.bindings, "LogicalFilter");
      if (!slots_res.ok()) {
        return slots_res.status();
      }
      get_slots = std::move(slots_res).value();
    }
    return &(*get_slots);
  };

  struct LoweredSingleIndex {
    LoweredPlan plan;
    bool satisfies_order = false;
    bool always_prefer_pk = false;
  };

  auto lower_single_index_candidate =
      [&](index_selection_detail::FilterSingleIndexCandidate& single)
      -> Result<LoweredSingleIndex> {
    const bool shrink_zero_cols = zero_output_cols && required_order.Empty() &&
                                  single.residual_predicate == nullptr;
    const std::vector<uint32_t> empty_cols;
    const std::vector<ColumnSchema> empty_schema;
    const std::vector<ColumnBinding> empty_bindings;
    const auto& scan_proj_cols =
        shrink_zero_cols ? empty_cols : get.projected_col_indices;
    const auto& scan_schema = shrink_zero_cols ? empty_schema : get.schema;
    const auto& scan_bindings =
        shrink_zero_cols ? empty_bindings : get.bindings;

    IndexScanSpec tuned_spec = std::move(single.spec);
    PhysicalProperties cand_props = DeriveIndexScanProperties(
        *get.table, tuned_spec, scan_proj_cols, scan_bindings);
    cand_props = PropagateFilterProperties(cand_props, filter_pred);
    bool cand_satisfies = OrderSatisfies(cand_props, required_order);

    // Probe direction / single-column unique NULL-partition flips on BOTH
    // single-range and multi-range filter index scans when `required_order`
    // is not yet satisfied.
    if (!required_order.Empty() && !cand_satisfies) {
      const bool is_single_col_unique =
          tuned_spec.index.has_value() && tuned_spec.index->is_unique &&
          tuned_spec.index->key_columns.size() == 1;

      std::vector<std::pair<ScanDirection, std::optional<bool>>> variants;
      if (is_single_col_unique) {
        variants.emplace_back(ScanDirection::BACKWARD, false);
        variants.emplace_back(ScanDirection::FORWARD, false);
        variants.emplace_back(ScanDirection::BACKWARD, true);
        variants.emplace_back(ScanDirection::FORWARD, true);
      } else {
        variants.emplace_back(ScanDirection::BACKWARD, std::nullopt);
        variants.emplace_back(ScanDirection::FORWARD, std::nullopt);
      }

      const ScanDirection orig_dir = tuned_spec.scan_direction;
      const std::optional<bool> orig_unf = tuned_spec.unique_nulls_first;
      for (const auto& [dir, unf] : variants) {
        tuned_spec.scan_direction = dir;
        tuned_spec.unique_nulls_first = unf;
        PhysicalProperties probe_props = DeriveIndexScanProperties(
            *get.table, tuned_spec, scan_proj_cols, scan_bindings);
        probe_props = PropagateFilterProperties(probe_props, filter_pred);
        if (OrderSatisfies(probe_props, required_order)) {
          cand_props = std::move(probe_props);
          cand_satisfies = true;
          break;
        }
      }
      if (!cand_satisfies) {
        tuned_spec.scan_direction = orig_dir;
        tuned_spec.unique_nulls_first = orig_unf;
      }
    }

    tuned_spec.is_covering = optimizer_detail::ComputeIsCovering(
        *get.table, tuned_spec, scan_proj_cols);

    auto phys_spec_res = LowerIndexScanSpec(tuned_spec, SlotMap{}, lctx);
    if (!phys_spec_res.ok()) {
      return phys_spec_res.status();
    }

    const bool always_prefer_pk =
        single.is_pk_point && !tuned_spec.index.has_value() &&
        tuned_spec.ranges.size() == 1 && tuned_spec.ranges[0].is_point_lookup &&
        single.est_scan_rows <= 1.0;

    auto cand_scan = std::make_unique<PhysicalIndexScanNode>(
        get.table, std::move(phys_spec_res).value(), scan_proj_cols,
        scan_schema);
    // Set `preserve_order` BEFORE `AnnotateNodeCost` so `CostModel` disables
    // parallel index-scan speedup accurately when order is required.
    cand_scan->preserve_order = (!required_order.Empty() && cand_satisfies);
    std::unique_ptr<PhysicalPlanNode> cand_node = std::move(cand_scan);

    const LogicalProperties* scan_lp =
        (single.residual_predicate == nullptr)
            ? LookupLogicalProps(*enclosing_filter, lctx)
            : nullptr;
    AnnotateNodeCost(cand_node.get(), lctx, scan_lp);

    if (single.residual_predicate != nullptr) {
      auto slots_res = ensure_get_slots();
      if (!slots_res.ok()) {
        return slots_res.status();
      }
      auto res_pred_res = LowerBoundExprToPhysical(
          single.residual_predicate.get(), *slots_res.value(), lctx);
      if (!res_pred_res.ok()) {
        return res_pred_res.status();
      }
      auto res_filter = std::make_unique<PhysicalFilterNode>(
          std::move(res_pred_res).value(), enclosing_filter->schema,
          std::move(cand_node));
      AnnotateNodeCost(res_filter.get(), lctx,
                       LookupLogicalProps(*enclosing_filter, lctx));
      cand_node = std::move(res_filter);
    }

    return LoweredSingleIndex{
        LoweredPlan{std::move(cand_node), std::move(cand_props)},
        cand_satisfies, always_prefer_pk};
  };

  // ---------------------------------------------------------------------------
  // Pre-Evaluate Filter Index Candidates & Short-Circuit Single-Key PK Point
  // ---------------------------------------------------------------------------
  // Evaluate filter index candidates BEFORE constructing Candidate 1
  // (`PhysicalSeqScanNode` + `PhysicalFilterNode`) so unconditional single-key
  // PK point lookups skip SeqScan + full-predicate lowering completely while
  // still honoring `enable_indexscan`, `enable_seqscan`, and `required_order`.
  std::optional<index_selection_detail::FilterIndexEvalResult> filter_eval;
  if (toggles.enable_indexscan && get.table != nullptr &&
      enclosing_filter != nullptr && filter_pred != nullptr) {
    filter_eval = index_selection_detail::EvaluateFilterIndexCandidates(
        get, *filter_pred, zero_output_cols && required_order.Empty(),
        lctx.opt_ctx);

    if (filter_eval->best_single.has_value()) {
      auto& single = *filter_eval->best_single;
      const bool unconditional_pk_point =
          single.is_pk_point && !single.spec.index.has_value() &&
          single.spec.ranges.size() == 1 &&
          single.spec.ranges[0].is_point_lookup && single.est_scan_rows <= 1.0;
      if (unconditional_pk_point) {
        auto lowered_pk = lower_single_index_candidate(single);
        if (!lowered_pk.ok()) {
          return lowered_pk.status();
        }
        return std::move(lowered_pk).value().plan;
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Candidate 1a vs 1b: `PhysicalSeqScanNode` (`ROW_ROCKSDB` vs `COLUMNAR_PAX`)
  // ---------------------------------------------------------------------------
  // Evaluate BOTH sequential scan formats strictly BEFORE the index fast-exit
  // so tables with a ready columnar replica always compete via
  // `ComputeEffectiveOrderedCost(...)` (accounting for PK order satisfaction
  // vs extra `Sort`/`TopN` cost) while respecting `enable_columnar_scan`,
  // `enable_seqscan` disable penalties, and `lctx.force_row_store` for DML /
  // row-locking scans.
  const bool seq_shrink_zero_cols =
      zero_output_cols && required_order.Empty() && enclosing_filter == nullptr;
  const std::vector<uint32_t> empty_seq_cols;
  const std::vector<ColumnSchema> empty_seq_schema;

  std::unique_ptr<PhysicalExpr> lowered_enclosing_pred;
  if (enclosing_filter != nullptr) {
    auto slots_res = ensure_get_slots();
    if (!slots_res.ok()) {
      return slots_res.status();
    }

    auto pred_res =
        LowerBoundExprToPhysical(filter_pred, *slots_res.value(), lctx);
    if (!pred_res.ok()) {
      return pred_res.status();
    }
    lowered_enclosing_pred = std::move(pred_res).value();
  }

  auto has_simple_zonemap_predicate =
      [](const auto& self, const BoundExpr* expr) noexcept -> bool {
    if (expr == nullptr) {
      return false;
    }
    if (expr->kind == BoundExprKind::BOOL) {
      const auto& b = static_cast<const BoundBoolExpr&>(*expr);
      if (b.op == BoolOp::AND) {
        for (const auto& arg : b.args) {
          if (self(self, arg.get())) {
            return true;
          }
        }
        return false;
      }
      if (b.op == BoolOp::OR && b.args.size() >= 2) {
        for (const auto& arm : b.args) {
          if (arm == nullptr || arm->kind != BoundExprKind::BINARY) {
            return false;
          }
          const auto& bin = static_cast<const BoundBinaryExpr&>(*arm);
          if (bin.op != BinaryOp::EQ || bin.left == nullptr ||
              bin.right == nullptr) {
            return false;
          }
          const bool l_col = (bin.left->kind == BoundExprKind::COLUMN_REF);
          const bool r_col = (bin.right->kind == BoundExprKind::COLUMN_REF);
          const bool l_lit = (bin.left->kind == BoundExprKind::CONSTANT ||
                              bin.left->kind == BoundExprKind::PARAM);
          const bool r_lit = (bin.right->kind == BoundExprKind::CONSTANT ||
                              bin.right->kind == BoundExprKind::PARAM);
          if (!((l_col && r_lit) || (r_col && l_lit))) {
            return false;
          }
        }
        return true;
      }
      return false;
    }
    if (expr->kind == BoundExprKind::NULL_TEST) {
      const auto& nt = static_cast<const BoundNullTestExpr&>(*expr);
      return nt.arg != nullptr && nt.arg->kind == BoundExprKind::COLUMN_REF;
    }
    if (IsPushableSpatialZoneMapPredicate(expr)) {
      return true;
    }
    if (expr->kind == BoundExprKind::BINARY) {
      const auto& bin = static_cast<const BoundBinaryExpr&>(*expr);
      if (bin.op != BinaryOp::EQ && bin.op != BinaryOp::NEQ &&
          bin.op != BinaryOp::LT && bin.op != BinaryOp::LTE &&
          bin.op != BinaryOp::GT && bin.op != BinaryOp::GTE) {
        return false;
      }
      if (bin.left == nullptr || bin.right == nullptr) {
        return false;
      }
      const bool l_col = (bin.left->kind == BoundExprKind::COLUMN_REF);
      const bool r_col = (bin.right->kind == BoundExprKind::COLUMN_REF);
      const bool l_lit = (bin.left->kind == BoundExprKind::CONSTANT ||
                          bin.left->kind == BoundExprKind::PARAM);
      const bool r_lit = (bin.right->kind == BoundExprKind::CONSTANT ||
                          bin.right->kind == BoundExprKind::PARAM);
      return (l_col && r_lit) || (r_col && l_lit);
    }
    return false;
  };

  auto build_seq_candidate = [&](StorageFormat format,
                                 std::unique_ptr<PhysicalExpr> filter_expr)
      -> std::tuple<std::unique_ptr<PhysicalPlanNode>, PhysicalProperties, bool,
                    double> {
    PhysicalProperties props = seq_shrink_zero_cols
                                   ? PhysicalProperties{}
                                   : DeriveSeqScanProperties(get, format);
    if (filter_pred != nullptr) {
      props = PropagateFilterProperties(props, filter_pred);
    }
    const bool satisfies_order = OrderSatisfies(props, required_order);

    auto seq_node = std::make_unique<PhysicalSeqScanNode>(
        get.table,
        seq_shrink_zero_cols ? empty_seq_cols : get.projected_col_indices,
        seq_shrink_zero_cols ? empty_seq_schema : get.schema, format);
    if (format == StorageFormat::ROW_ROCKSDB && !required_order.Empty() &&
        satisfies_order) {
      seq_node->preserve_order = true;
    }
    const LogicalProperties* get_lp = LookupLogicalProps(get, lctx);
    if (format == StorageFormat::COLUMNAR_PAX && enclosing_filter != nullptr &&
        filter_pred != nullptr && get.table != nullptr &&
        (get.table->HasReadyColumnarReplica() ||
         get.table->IsAuthoritativePax())) {
      const LogicalProperties* flt_lp =
          LookupLogicalProps(*enclosing_filter, lctx);
      const double base_rows =
          (get_lp != nullptr) ? get_lp->estimated_rows : 0.0;
      const uint32_t spec_rg_rows =
          get.table->columnar_replica.has_value()
              ? get.table->columnar_replica->row_group_target_rows
              : 65536u;
      const double rg_target =
          static_cast<double>(std::max<uint32_t>(1024u, spec_rg_rows));
      if (flt_lp != nullptr && base_rows >= 2.0 * rg_target &&
          has_simple_zonemap_predicate(has_simple_zonemap_predicate,
                                       filter_pred)) {
        const double est_sel = std::clamp(
            flt_lp->estimated_rows / std::max(1.0, base_rows), 0.0, 1.0);
        seq_node->estimated_zonemap_skip_ratio =
            std::clamp((1.0 - est_sel) * 0.35, 0.0, 0.85);
      }
    }
    AnnotateNodeCost(seq_node.get(), lctx, get_lp);

    std::unique_ptr<PhysicalPlanNode> node = std::move(seq_node);
    if (enclosing_filter != nullptr) {
      auto filter_node = std::make_unique<PhysicalFilterNode>(
          std::move(filter_expr), enclosing_filter->schema, std::move(node));
      AnnotateNodeCost(filter_node.get(), lctx,
                       LookupLogicalProps(*enclosing_filter, lctx));
      node = std::move(filter_node);
    }

    const double eff_cost =
        ComputeEffectiveOrderedCost(*node, satisfies_order,
                                    enclosing_limit_rows, lctx) +
        (toggles.enable_seqscan ? 0.0 : cost_params.disable_cost);
    return {std::move(node), std::move(props), satisfies_order, eff_cost};
  };

  // Authoritative PAX tables (Stage 2B `TIERED` `COLD` partitions and
  // `APPEND_ONLY` tables) MUST scan through `StorageFormat::COLUMNAR_PAX`
  // unconditionally (ignoring `enable_columnar_scan` and `force_row_store`,
  // and disabling `ROW_ROCKSDB` / `IndexScan(PK)` / `MultiIndexScan`).
  if (get.table != nullptr && get.table->IsAuthoritativePax()) {
    auto [col_node, col_props, _sat, _cost] = build_seq_candidate(
        StorageFormat::COLUMNAR_PAX, std::move(lowered_enclosing_pred));
    return LoweredPlan{std::move(col_node), std::move(col_props)};
  }

  // Candidate 1a: Authoritative `ROW_ROCKSDB` sequential scan (PK-ordered).
  const bool consider_columnar =
      get.table != nullptr && get.table->HasReadyColumnarReplica() &&
      toggles.enable_columnar_scan && !lctx.force_row_store;

  std::unique_ptr<PhysicalExpr> col_filter_expr =
      (consider_columnar && lowered_enclosing_pred != nullptr)
          ? lowered_enclosing_pred->Clone()
          : nullptr;

  auto [base_node, base_props, base_satisfies_order, seq_eff_cost] =
      build_seq_candidate(StorageFormat::ROW_ROCKSDB,
                          std::move(lowered_enclosing_pred));

  // Candidate 1b: Native PAX `COLUMNAR_PAX` replica scan (empty `OrderSpec`).
  if (consider_columnar) {
    auto [col_node, col_props, col_satisfies_order, col_eff_cost] =
        build_seq_candidate(StorageFormat::COLUMNAR_PAX,
                            std::move(col_filter_expr));
    if (col_eff_cost < seq_eff_cost) {
      base_node = std::move(col_node);
      base_props = std::move(col_props);
      base_satisfies_order = col_satisfies_order;
      seq_eff_cost = col_eff_cost;
    }
  }

  // Fast exit when index scans are disabled, table metadata is absent, or
  // neither a filter predicate nor an ordering requirement exists.
  if (!toggles.enable_indexscan || get.table == nullptr ||
      (filter_pred == nullptr && required_order.Empty())) {
    return LoweredPlan{std::move(base_node), std::move(base_props)};
  }

  double best_cost = seq_eff_cost;
  bool best_satisfies = base_satisfies_order;
  bool winner_is_always_prefer_pk = false;
  LoweredPlan best_plan{std::move(base_node), std::move(base_props)};

  // ---------------------------------------------------------------------------
  // Candidate 2: Filter-Driven `IndexScan` (2a) & `MultiIndexScan` (2b)
  // ---------------------------------------------------------------------------
  if (filter_eval.has_value()) {
    auto& eval = *filter_eval;

    // Candidate 2a: Best single-index scan (single-range or multi-range).
    if (eval.best_single.has_value()) {
      auto lowered_res = lower_single_index_candidate(*eval.best_single);
      if (!lowered_res.ok()) {
        return lowered_res.status();
      }
      LoweredSingleIndex lowered = std::move(lowered_res).value();

      const double cand_cost = ComputeEffectiveOrderedCost(
          *lowered.plan.node, lowered.satisfies_order, enclosing_limit_rows,
          lctx);

      const bool un_analyzed_prefer =
          !eval.has_stats && (required_order.Empty() ||
                              lowered.satisfies_order || !best_satisfies);

      if (lowered.always_prefer_pk || un_analyzed_prefer ||
          cand_cost <= best_cost) {
        best_cost = cand_cost;
        best_satisfies = lowered.satisfies_order;
        winner_is_always_prefer_pk = lowered.always_prefer_pk;
        best_plan = std::move(lowered.plan);
      }
    }

    // Candidate 2b: Best multi-index scan (`BITMAP_OR` / `BITMAP_AND`),
    // competing strictly against `min(best_cost, seq_eff_cost)` and skipped
    // when a single-row PK point lookup already won.
    if (eval.best_multi.has_value() && !winner_is_always_prefer_pk) {
      auto& multi = *eval.best_multi;
      const bool shrink_zero_cols = zero_output_cols &&
                                    required_order.Empty() &&
                                    multi.residual_predicate == nullptr;
      const std::vector<uint32_t> empty_cols;
      const std::vector<ColumnSchema> empty_schema;
      const std::vector<ColumnBinding> empty_bindings;
      const auto& scan_proj_cols =
          shrink_zero_cols ? empty_cols : get.projected_col_indices;
      const auto& scan_schema = shrink_zero_cols ? empty_schema : get.schema;
      const auto& scan_bindings =
          shrink_zero_cols ? empty_bindings : get.bindings;

      const SlotMap empty_slots;
      std::vector<PhysicalIndexScanSpec> phys_branches;
      phys_branches.reserve(multi.branches.size());
      for (const IndexScanSpec& br : multi.branches) {
        auto br_res = LowerIndexScanSpec(br, empty_slots, lctx);
        if (!br_res.ok()) {
          return br_res.status();
        }
        phys_branches.push_back(std::move(br_res).value());
      }

      // Lower `fallback_predicate` against FULL base-table column slots
      // `{get.table_index, col_idx} -> col_idx`, NOT `scan_proj_cols`, so
      // `work_mem` SeqScan fallback works even on zero-column `COUNT(*)`.
      std::unique_ptr<PhysicalExpr> phys_fallback;
      if (multi.fallback_predicate != nullptr) {
        SlotMap full_table_slots;
        full_table_slots.reserve(get.table->columns.size());
        for (uint32_t c = 0;
             c < static_cast<uint32_t>(get.table->columns.size()); ++c) {
          full_table_slots.emplace(ColumnBinding{get.table_index, c}, c);
        }
        auto fb_res = LowerBoundExprToPhysical(multi.fallback_predicate.get(),
                                               full_table_slots, lctx);
        if (!fb_res.ok()) {
          return fb_res.status();
        }
        phys_fallback = std::move(fb_res).value();
      }

      PhysicalProperties cand_props = DeriveMultiIndexScanProperties(
          *get.table, scan_proj_cols, scan_bindings);
      cand_props = PropagateFilterProperties(cand_props, filter_pred);
      const bool cand_satisfies = OrderSatisfies(cand_props, required_order);

      auto multi_scan = std::make_unique<PhysicalMultiIndexScanNode>(
          get.table, multi.combine_op, std::move(phys_branches), scan_proj_cols,
          scan_schema, std::move(phys_fallback));
      std::unique_ptr<PhysicalPlanNode> cand_node = std::move(multi_scan);

      const LogicalProperties* scan_lp =
          (multi.residual_predicate == nullptr)
              ? LookupLogicalProps(*enclosing_filter, lctx)
              : nullptr;
      AnnotateNodeCost(cand_node.get(), lctx, scan_lp);

      if (multi.residual_predicate != nullptr) {
        auto res_pred_res = LowerBoundExprToPhysical(
            multi.residual_predicate.get(), *get_slots, lctx);
        if (!res_pred_res.ok()) {
          return res_pred_res.status();
        }
        auto res_filter = std::make_unique<PhysicalFilterNode>(
            std::move(res_pred_res).value(), enclosing_filter->schema,
            std::move(cand_node));
        AnnotateNodeCost(res_filter.get(), lctx,
                         LookupLogicalProps(*enclosing_filter, lctx));
        cand_node = std::move(res_filter);
      }

      const double cand_cost = ComputeEffectiveOrderedCost(
          *cand_node, cand_satisfies, enclosing_limit_rows, lctx);
      if (cand_cost < std::min(best_cost, seq_eff_cost)) {
        best_cost = cand_cost;
        best_satisfies = cand_satisfies;
        best_plan = LoweredPlan{std::move(cand_node), std::move(cand_props)};
      }
    }
  }

  // Candidate 2c: Unordered BM25 full-text filter scan (`@@@` / `bm25_match`).
  if (toggles.enable_indexscan && enclosing_filter != nullptr &&
      !winner_is_always_prefer_pk) {
    auto bm25_filt_res = TryBuildBm25FilterCandidate(
        get, *enclosing_filter, required_order, lctx, zero_output_cols);
    if (!bm25_filt_res.ok()) {
      return bm25_filt_res.status();
    }
    if (bm25_filt_res.value().has_value()) {
      LoweredPlan bm25_plan = std::move(*bm25_filt_res.value());
      const bool cand_satisfies =
          OrderSatisfies(bm25_plan.props, required_order);
      const double cand_cost = ComputeEffectiveOrderedCost(
          *bm25_plan.node, cand_satisfies, enclosing_limit_rows, lctx);
      if (cand_cost < best_cost) {
        best_cost = cand_cost;
        best_satisfies = cand_satisfies;
        best_plan = std::move(bm25_plan);
      }
    }
  }

  // Candidate 2d: Native Trigram inverted index scan (`LIKE` / `ILIKE` / `~` /
  // `~*` or `similarity(col, q) >= / > thresh`).
  if (toggles.enable_indexscan && enclosing_filter != nullptr &&
      !winner_is_always_prefer_pk) {
    auto trigram_filt_res = TryBuildTrigramFilterCandidate(
        get, *enclosing_filter, required_order, lctx, zero_output_cols);
    if (!trigram_filt_res.ok()) {
      return trigram_filt_res.status();
    }
    if (trigram_filt_res.value().has_value()) {
      LoweredPlan trigram_plan = std::move(*trigram_filt_res.value());
      const bool cand_satisfies =
          OrderSatisfies(trigram_plan.props, required_order);
      const double cand_cost = ComputeEffectiveOrderedCost(
          *trigram_plan.node, cand_satisfies, enclosing_limit_rows, lctx);
      if (cand_cost < best_cost) {
        best_cost = cand_cost;
        best_satisfies = cand_satisfies;
        best_plan = std::move(trigram_plan);
      }
    }
  }

  // Candidate 2e: Inline transactional GIN inverted index scan (`USING gin` on
  // JSONB `@>`, `<@`, `?`, `?|`, `?&` — plain, expression, or partial).
  if (toggles.enable_indexscan && enclosing_filter != nullptr &&
      !winner_is_always_prefer_pk) {
    auto gin_filt_res = TryBuildGinFilterCandidate(
        get, *enclosing_filter, required_order, lctx, zero_output_cols);
    if (!gin_filt_res.ok()) {
      return gin_filt_res.status();
    }
    if (gin_filt_res.value().has_value()) {
      LoweredPlan gin_plan = std::move(*gin_filt_res.value());
      const bool cand_satisfies =
          OrderSatisfies(gin_plan.props, required_order);
      const double cand_cost = ComputeEffectiveOrderedCost(
          *gin_plan.node, cand_satisfies, enclosing_limit_rows, lctx);
      if (cand_cost < best_cost) {
        best_cost = cand_cost;
        best_satisfies = cand_satisfies;
        best_plan = std::move(gin_plan);
      }
    }
  }

  // Candidate 2f: Native Spatial STR-Tree (`USING gist` / `USING rtree`) filter
  // DNF scan across 2D bounding-box, topological, and proximity predicates.
  if (toggles.enable_indexscan && toggles.enable_spatial_indexscan &&
      enclosing_filter != nullptr && !winner_is_always_prefer_pk) {
    auto spatial_filt_res = TryBuildSpatialFilterCandidate(
        get, *enclosing_filter, required_order, lctx, zero_output_cols);
    if (!spatial_filt_res.ok()) {
      return spatial_filt_res.status();
    }
    if (spatial_filt_res.value().has_value()) {
      LoweredPlan spatial_plan = std::move(*spatial_filt_res.value());
      const bool cand_satisfies =
          OrderSatisfies(spatial_plan.props, required_order);
      const double cand_cost = ComputeEffectiveOrderedCost(
          *spatial_plan.node, cand_satisfies, enclosing_limit_rows, lctx);
      if (cand_cost < best_cost) {
        best_cost = cand_cost;
        best_satisfies = cand_satisfies;
        best_plan = std::move(spatial_plan);
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Candidate 3: Order-Driven `PhysicalIndexScanNode`
  // ---------------------------------------------------------------------------
  // Skip when a single-row PK point lookup already won, no order is requested,
  // or the current winner already satisfies `required_order` while
  // `enable_seqscan` is ON.
  if (winner_is_always_prefer_pk || required_order.Empty() ||
      (best_satisfies && toggles.enable_seqscan)) {
    return best_plan;
  }

  // Collect candidate access paths: explicit Primary Key + snapshot-visible
  // secondary indexes (`created_commit_ts <= snapshot_read_ts`).
  std::vector<std::optional<IndexCatalogEntry>> candidates;
  if (!get.table->has_hidden_rowid && !get.table->pk_col_indices.empty()) {
    candidates.emplace_back(std::nullopt);
  }
  for (const IndexCatalogEntry& idx : get.table->indexes) {
    if (!idx.IsBtree() ||
        idx.created_commit_ts > lctx.opt_ctx.snapshot_read_ts) {
      continue;
    }
    candidates.emplace_back(idx);
  }

  for (const std::optional<IndexCatalogEntry>& idx_opt : candidates) {
    auto base_cand = BuildIndexCandidateForOrder(
        get, filter_pred, idx_opt, ScanDirection::FORWARD, std::nullopt,
        lctx.opt_ctx.catalog, cost_params, SelectivityConfigFrom(lctx.opt_ctx));
    if (!base_cand.has_value()) {
      continue;
    }

    const bool is_single_col_unique = idx_opt.has_value() &&
                                      idx_opt->is_unique &&
                                      idx_opt->key_columns.size() == 1;

    std::vector<std::pair<ScanDirection, std::optional<bool>>> variants;
    if (is_single_col_unique) {
      // Prefer `unique_nulls_first = false` (`0x01` non-NULL partition first)
      // so null-rejecting filters (`WHERE u IS NOT NULL LIMIT 5`) never scan
      // the `0x00` NULL partition before reaching non-NULL rows.
      variants.emplace_back(ScanDirection::FORWARD, false);
      variants.emplace_back(ScanDirection::BACKWARD, false);
      variants.emplace_back(ScanDirection::FORWARD, true);
      variants.emplace_back(ScanDirection::BACKWARD, true);
    } else {
      variants.emplace_back(ScanDirection::FORWARD, std::nullopt);
      variants.emplace_back(ScanDirection::BACKWARD, std::nullopt);
    }

    for (const auto& [dir, unf] : variants) {
      base_cand->spec.scan_direction = dir;
      base_cand->spec.unique_nulls_first = unf;

      PhysicalProperties cand_props = DeriveIndexScanProperties(
          *get.table, base_cand->spec, get.projected_col_indices, get.bindings);
      if (filter_pred != nullptr) {
        cand_props = PropagateFilterProperties(cand_props, filter_pred);
      }

      if (!OrderSatisfies(cand_props, required_order)) {
        continue;
      }

      // Satisfies `required_order`: materialize and cost the physical subtree.
      auto phys_spec_res = LowerIndexScanSpec(base_cand->spec, SlotMap{}, lctx);
      if (!phys_spec_res.ok()) {
        return phys_spec_res.status();
      }

      auto cand_scan = std::make_unique<PhysicalIndexScanNode>(
          get.table, std::move(phys_spec_res).value(),
          get.projected_col_indices, get.schema);
      cand_scan->preserve_order = true;
      std::unique_ptr<PhysicalPlanNode> cand_node = std::move(cand_scan);
      // When a residual filter remains above `cand_node`, the pre-residual
      // index scan produces a superset of the enclosing filter's output rows,
      // so leave `logical_props = nullptr` for the scan and pass the enclosing
      // filter's `LogicalProperties` to `res_filter` below.
      const LogicalProperties* cand_props_lp =
          (enclosing_filter == nullptr)
              ? LookupLogicalProps(get, lctx)
              : (base_cand->residual_predicate == nullptr
                     ? LookupLogicalProps(*enclosing_filter, lctx)
                     : nullptr);
      AnnotateNodeCost(cand_node.get(), lctx, cand_props_lp);

      if (base_cand->residual_predicate != nullptr) {
        if (!get_slots.has_value()) {
          auto slots_res = BuildSlotMap(get.bindings, "LogicalFilter");
          if (!slots_res.ok()) {
            return slots_res.status();
          }
          get_slots = std::move(slots_res).value();
        }
        auto res_pred_res = LowerBoundExprToPhysical(
            base_cand->residual_predicate.get(), *get_slots, lctx);
        if (!res_pred_res.ok()) {
          return res_pred_res.status();
        }
        auto res_filter = std::make_unique<PhysicalFilterNode>(
            std::move(res_pred_res).value(), enclosing_filter->schema,
            std::move(cand_node));
        AnnotateNodeCost(res_filter.get(), lctx,
                         LookupLogicalProps(*enclosing_filter, lctx));
        cand_node = std::move(res_filter);
      }

      const double cand_cost = ComputeEffectiveOrderedCost(
          *cand_node, /*satisfies_order=*/true, enclosing_limit_rows, lctx);
      if (cand_cost < best_cost) {
        best_cost = cand_cost;
        best_plan = LoweredPlan{std::move(cand_node), std::move(cand_props)};
      }

      // Cost of a single index is invariant across direction / NULL-partition
      // variants, so the first satisfying variant is optimal for this index.
      break;
    }
  }

  return best_plan;
}

// Localized expression `ORDER BY` sort-elision candidate builder for
// single-table `LogicalSort([LogicalProjection]([LogicalFilter](LogicalGet)))`.
// Matches canonicalized sort-key expressions against snapshot-visible
// expression B-Tree indexes (including partial indexes whose predicate is
// implied by the leaf filter), keeping core `OrderKey` strictly
// `ColumnBinding`-only.
Result<std::optional<LoweredPlan>> TryBuildExprOrderIndexScanPlan(
    const LogicalSort& sort, std::optional<double> enclosing_limit_rows,
    const LowerContext& lctx) {
  if (!lctx.opt_ctx.config.toggles.enable_indexscan ||
      sort.order_by.empty() || sort.children.size() != 1 ||
      sort.children[0] == nullptr || !lctx.opt_ctx.catalog) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  const LogicalPlanNode* cur = sort.children[0].get();
  const LogicalProjection* inner_proj = nullptr;
  const LogicalFilter* leaf_filter = nullptr;
  const LogicalGet* get = nullptr;

  if (cur->kind == LogicalPlanKind::PROJECTION) {
    inner_proj = static_cast<const LogicalProjection*>(cur);
    if (inner_proj->children.size() != 1 || inner_proj->children[0] == nullptr) {
      return std::optional<LoweredPlan>{std::nullopt};
    }
    cur = inner_proj->children[0].get();
  }
  if (cur->kind == LogicalPlanKind::FILTER) {
    leaf_filter = static_cast<const LogicalFilter*>(cur);
    if (leaf_filter->children.size() != 1 ||
        leaf_filter->children[0] == nullptr) {
      return std::optional<LoweredPlan>{std::nullopt};
    }
    cur = leaf_filter->children[0].get();
  }
  if (cur->kind != LogicalPlanKind::GET) {
    return std::optional<LoweredPlan>{std::nullopt};
  }
  get = static_cast<const LogicalGet*>(cur);
  if (get->table == nullptr) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  // Resolve each `ORDER BY` item through `inner_proj` (if any) back to a
  // base-table `BoundExpr` on `get`. Require at least one non-column
  // expression key (plain-column sorts already use standard `OrderSpec`).
  struct ResolvedSortItem {
    const BoundExpr* raw_expr = nullptr;
    std::unique_ptr<BoundExpr> canonical_expr;
    bool is_plain_col = false;
    uint32_t plain_col_idx = 0;
    bool is_desc = false;
    bool nulls_first = false;
  };
  std::vector<ResolvedSortItem> sort_items;
  sort_items.reserve(sort.order_by.size());
  bool any_expr_key = false;

  for (const BoundOrderByItem& ob : sort.order_by) {
    if (ob.expr == nullptr) {
      return std::optional<LoweredPlan>{std::nullopt};
    }
    const BoundExpr* resolved = ob.expr.get();
    if (inner_proj != nullptr && resolved->kind == BoundExprKind::COLUMN_REF) {
      const auto& ref = static_cast<const BoundColumnRefExpr&>(*resolved);
      bool mapped = false;
      for (size_t p = 0;
           p < inner_proj->bindings.size() && p < inner_proj->expressions.size();
           ++p) {
        if (inner_proj->bindings[p] == ref.binding &&
            inner_proj->expressions[p] != nullptr) {
          resolved = inner_proj->expressions[p].get();
          mapped = true;
          break;
        }
      }
      if (!mapped) {
        return std::optional<LoweredPlan>{std::nullopt};
      }
    }

    ResolvedSortItem item;
    item.raw_expr = resolved;
    item.is_desc = ob.is_desc;
    item.nulls_first = ob.nulls_first;
    if (resolved->kind == BoundExprKind::COLUMN_REF) {
      const auto& cref = static_cast<const BoundColumnRefExpr&>(*resolved);
      if (!cref.binding.IsValid() ||
          cref.binding.table_index != get->table_index) {
        return std::optional<LoweredPlan>{std::nullopt};
      }
      item.is_plain_col = true;
      item.plain_col_idx = cref.binding.column_index;
    } else {
      any_expr_key = true;
      item.canonical_expr = CanonicalizeExprForIndexMatch(*resolved);
    }
    sort_items.push_back(std::move(item));
  }

  if (!any_expr_key) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  const BoundExpr* filter_pred =
      (leaf_filter != nullptr) ? leaf_filter->predicate.get() : nullptr;

  std::optional<LoweredPlan> best_plan;
  double best_cost = std::numeric_limits<double>::infinity();
  std::optional<SlotMap> get_slots;

  for (const IndexCatalogEntry& idx : get->table->indexes) {
    if (!idx.IsBtree() || !idx.HasExpressions() ||
        idx.created_commit_ts > lctx.opt_ctx.snapshot_read_ts) {
      continue;
    }

    // `BuildIndexCandidateForOrder` validates partial-index predicate
    // implication and extracts any tight filter bounds for `idx`.
    auto base_cand = BuildIndexCandidateForOrder(
        *get, filter_pred, idx, ScanDirection::FORWARD, std::nullopt,
        lctx.opt_ctx.catalog, lctx.opt_ctx.config.cost,
        SelectivityConfigFrom(lctx.opt_ctx));
    if (!base_cand.has_value() || base_cand->spec.ranges.size() != 1) {
      continue;
    }

    const size_t eq_prefix_len =
        base_cand->spec.ranges[0].eq_prefix_exprs.size();
    if (eq_prefix_len + sort_items.size() > idx.key_columns.size()) {
      continue;
    }

    // Multi-column unique indexes split NULL-containing entries into `0x00`
    // and non-NULL entries into `0x01`, which can interleave leading keys
    // unless all keys are constrained. Conservatively skip multi-col unique
    // expression indexes for sort elision unless full prefix is matched.
    if (idx.is_unique && idx.key_columns.size() > 1) {
      continue;
    }

    // Pre-bind and canonicalize the candidate index's expression keys at
    // `[eq_prefix_len .. eq_prefix_len + sort_items.size() - 1]`.
    bool key_match = true;
    for (size_t k = 0; k < sort_items.size(); ++k) {
      const IndexColumnDef& kc = idx.key_columns[eq_prefix_len + k];
      const ResolvedSortItem& si = sort_items[k];
      if (!kc.is_expression) {
        if (!si.is_plain_col || si.plain_col_idx != kc.col_idx) {
          key_match = false;
          break;
        }
      } else {
        if (si.is_plain_col || si.canonical_expr == nullptr) {
          key_match = false;
          break;
        }
        auto idx_key_res = Binder::BindTableIndexExprSql(
            *get->table, get->table_index, kc.expr_sql, lctx.opt_ctx.catalog,
            /*require_boolean=*/false);
        if (!idx_key_res.ok()) {
          key_match = false;
          break;
        }
        std::unique_ptr<BoundExpr> canon_idx_key =
            CanonicalizeExprForIndexMatch(*idx_key_res.value());
        if (!BoundExprEquals(*si.canonical_expr, *canon_idx_key)) {
          key_match = false;
          break;
        }
      }
    }
    if (!key_match) {
      continue;
    }

    const bool is_single_col_unique =
        idx.is_unique && idx.key_columns.size() == 1;
    std::vector<std::pair<ScanDirection, std::optional<bool>>> variants;
    if (is_single_col_unique) {
      variants.emplace_back(ScanDirection::FORWARD, false);
      variants.emplace_back(ScanDirection::BACKWARD, false);
      variants.emplace_back(ScanDirection::FORWARD, true);
      variants.emplace_back(ScanDirection::BACKWARD, true);
    } else {
      variants.emplace_back(ScanDirection::FORWARD, std::nullopt);
      variants.emplace_back(ScanDirection::BACKWARD, std::nullopt);
    }

    for (const auto& [dir, unf] : variants) {
      const bool is_backward = (dir == ScanDirection::BACKWARD);
      bool dir_ok = true;
      for (size_t k = 0; k < sort_items.size(); ++k) {
        const IndexColumnDef& kc = idx.key_columns[eq_prefix_len + k];
        const ResolvedSortItem& si = sort_items[k];
        const bool eff_is_desc = kc.is_desc ^ is_backward;
        bool eff_nulls_first = eff_is_desc;
        if (is_single_col_unique && eq_prefix_len + k == 0 && unf.has_value()) {
          eff_nulls_first = *unf;
        }
        if (eff_is_desc != si.is_desc || eff_nulls_first != si.nulls_first) {
          dir_ok = false;
          break;
        }
      }
      if (!dir_ok) {
        continue;
      }

      base_cand->spec.scan_direction = dir;
      base_cand->spec.unique_nulls_first = unf;

      auto phys_spec_res = LowerIndexScanSpec(base_cand->spec, SlotMap{}, lctx);
      if (!phys_spec_res.ok()) {
        return phys_spec_res.status();
      }

      auto cand_scan = std::make_unique<PhysicalIndexScanNode>(
          get->table, std::move(phys_spec_res).value(),
          get->projected_col_indices, get->schema);
      cand_scan->preserve_order = true;
      std::unique_ptr<PhysicalPlanNode> cand_node = std::move(cand_scan);
      PhysicalProperties cand_props = DeriveIndexScanProperties(
          *get->table, base_cand->spec, get->projected_col_indices,
          get->bindings);
      if (filter_pred != nullptr) {
        cand_props = PropagateFilterProperties(cand_props, filter_pred);
      }

      const LogicalProperties* scan_lp =
          (leaf_filter == nullptr)
              ? LookupLogicalProps(*get, lctx)
              : (base_cand->residual_predicate == nullptr
                     ? LookupLogicalProps(*leaf_filter, lctx)
                     : nullptr);
      AnnotateNodeCost(cand_node.get(), lctx, scan_lp);

      if (base_cand->residual_predicate != nullptr) {
        if (!get_slots.has_value()) {
          auto slots_res = BuildSlotMap(get->bindings, "LogicalFilter");
          if (!slots_res.ok()) {
            return slots_res.status();
          }
          get_slots = std::move(slots_res).value();
        }
        auto res_pred_res = LowerBoundExprToPhysical(
            base_cand->residual_predicate.get(), *get_slots, lctx);
        if (!res_pred_res.ok()) {
          return res_pred_res.status();
        }
        auto res_filter = std::make_unique<PhysicalFilterNode>(
            std::move(res_pred_res).value(), leaf_filter->schema,
            std::move(cand_node));
        AnnotateNodeCost(res_filter.get(), lctx,
                         LookupLogicalProps(*leaf_filter, lctx));
        cand_node = std::move(res_filter);
      }

      if (inner_proj != nullptr) {
        auto proj_slots_res =
            BuildSlotMap(inner_proj->children[0]->bindings, "LogicalProjection");
        if (!proj_slots_res.ok()) {
          return proj_slots_res.status();
        }
        auto exprs_res = LowerBoundExprListToPhysical(
            inner_proj->expressions, proj_slots_res.value(), lctx);
        if (!exprs_res.ok()) {
          return exprs_res.status();
        }
        cand_props = PropagateProjectionProperties(cand_props, *inner_proj);
        auto proj_node = std::make_unique<PhysicalProjectionNode>(
            std::move(exprs_res).value(), inner_proj->schema,
            std::move(cand_node));
        AnnotateNodeCost(proj_node.get(), lctx,
                         LookupLogicalProps(*inner_proj, lctx));
        cand_node = std::move(proj_node);
      }

      const double cand_cost = ComputeEffectiveOrderedCost(
          *cand_node, /*satisfies_order=*/true, enclosing_limit_rows, lctx);
      if (cand_cost < best_cost) {
        best_cost = cand_cost;
        best_plan = LoweredPlan{std::move(cand_node), std::move(cand_props)};
      }
      break;
    }
  }

  return best_plan;
}

Result<LoweredPlan> LowerSortNode(const LogicalSort& sort,
                                  std::optional<double> enclosing_limit_rows,
                                  const LowerContext& lctx) {
  std::unique_ptr<PhysicalPlanNode> phys;
  PhysicalProperties out_props;
  const std::optional<OrderSpec> sort_order_opt =
      OrderSpecFromOrderByItems(sort.order_by);
  const OrderSpec child_req =
      sort_order_opt.has_value() ? *sort_order_opt : OrderSpec{};

  auto child = LowerSingleChild(sort, "LogicalSort", child_req,
                                enclosing_limit_rows, lctx);
  if (!child.ok()) {
    return child.status();
  }

  // Sort elimination: when the child subtree already guarantees the
  // required ordering (e.g. PK `SeqScan`, `FORWARD`/`BACKWARD` `IndexScan`,
  // or an already-sorted upstream operator), elide `PhysicalSortNode`!
  if (sort_order_opt.has_value() &&
      OrderSatisfies(child.value().props, *sort_order_opt)) {
    return child;
  }

  auto slots_res = BuildSlotMap(sort.children[0]->bindings, "LogicalSort");
  if (!slots_res.ok()) {
    return slots_res.status();
  }

  out_props = DeriveSortProperties(child.value().props, sort.order_by);

  std::vector<BoundOrderByItem> rewritten_order_by;
  bool any_order_rewritten = false;
  for (const BoundOrderByItem& item : sort.order_by) {
    if (RewriteBm25CallsOverLogicalChild(
            item.expr.get(), sort.children[0].get(),
            lctx.opt_ctx.snapshot_read_ts) != nullptr) {
      any_order_rewritten = true;
      break;
    }
  }
  const std::vector<BoundOrderByItem>* effective_order_by = &sort.order_by;
  if (any_order_rewritten) {
    rewritten_order_by.reserve(sort.order_by.size());
    for (const BoundOrderByItem& item : sort.order_by) {
      auto rw = RewriteBm25CallsOverLogicalChild(item.expr.get(),
                                                 sort.children[0].get(),
                                                 lctx.opt_ctx.snapshot_read_ts);
      rewritten_order_by.push_back(BoundOrderByItem{
          .expr = (rw != nullptr) ? std::move(rw) : item.expr->Clone(),
          .is_desc = item.is_desc,
          .nulls_first = item.nulls_first,
      });
    }
    effective_order_by = &rewritten_order_by;
  }

  auto order_by_res =
      LowerOrderByItems(*effective_order_by, slots_res.value(), lctx);
  if (!order_by_res.ok()) {
    return order_by_res.status();
  }

  phys = std::make_unique<PhysicalSortNode>(std::move(order_by_res).value(),
                                            std::move(child.value().node));
  AnnotateNodeCost(phys.get(), lctx, LookupLogicalProps(sort, lctx));
  LoweredPlan sort_plan{std::move(phys), std::move(out_props)};

  // Compete localized expression `ORDER BY` sort-elided `IndexScan` against
  // the standard `Sort` plan using unified CBO pricing.
  auto expr_ord_res =
      TryBuildExprOrderIndexScanPlan(sort, enclosing_limit_rows, lctx);
  if (!expr_ord_res.ok()) {
    return expr_ord_res.status();
  }
  if (expr_ord_res.value().has_value() && expr_ord_res.value()->node != nullptr &&
      sort_plan.node != nullptr) {
    const double elided_cost = ComputeEffectiveOrderedCost(
        *expr_ord_res.value()->node, /*satisfies_order=*/true,
        enclosing_limit_rows, lctx);
    if (elided_cost < sort_plan.node->estimated_cost) {
      return std::move(*expr_ord_res.value());
    }
  }
  return sort_plan;
}

Result<LoweredPlan> LowerLimitNode(const LogicalLimit& lim,
                                   const OrderSpec& required_order,
                                   std::optional<double> enclosing_limit_rows,
                                   const LowerContext& lctx,
                                   bool zero_output_cols) {
  std::unique_ptr<PhysicalPlanNode> phys;
  PhysicalProperties out_props;
  if (lim.children.size() != 1 || lim.children[0] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Planner: LogicalLimit expected 1 child");
  }

  // Compute combined static `offset + limit` fetch bound so downstream
  // ordered index scans and joins price streaming early-stop accurately.
  std::optional<double> child_limit_rows = enclosing_limit_rows;
  const auto const_limit = CostModel::ExtractConstLimitValue(lim.limit.get());
  const auto const_offset =
      (lim.offset == nullptr)
          ? std::optional<int64_t>{0}
          : CostModel::ExtractConstLimitValue(lim.offset.get());
  if (const_limit.has_value() && const_offset.has_value()) {
    // Under an enclosing `LIMIT K`, an inner `OFFSET N LIMIT M` must still
    // skip all `N` rows before delivering `min(K, M)` rows!
    const double eff_limit =
        enclosing_limit_rows.has_value()
            ? std::min(*enclosing_limit_rows, static_cast<double>(*const_limit))
            : static_cast<double>(*const_limit);
    child_limit_rows = static_cast<double>(*const_offset) + eff_limit;
  } else if (!const_limit.has_value() && const_offset.has_value() &&
             enclosing_limit_rows.has_value()) {
    child_limit_rows =
        static_cast<double>(*const_offset) + *enclosing_limit_rows;
  }

  // Compute small bounded `limit + offset` batch cap (`1..16`)
  // adaptive `DataChunk` sizing on unfiltered pass-through leaf scans.
  size_t small_batch_cap = 0;
  if (const_limit.has_value() && const_offset.has_value() &&
      *const_limit >= 0 && *const_offset >= 0 &&
      *const_limit <= static_cast<int64_t>(kMaxSmallLimitBatchCap) &&
      *const_offset <=
          static_cast<int64_t>(kMaxSmallLimitBatchCap) - *const_limit) {
    const size_t total = static_cast<size_t>(*const_limit + *const_offset);
    if (total >= 1 && total <= kMaxSmallLimitBatchCap) {
      small_batch_cap = total;
    }
  }

  // Lower `LIMIT` / `OFFSET` expressions against an empty `SlotMap{}`:
  // parameters and uncorrelated scalar subqueries pass cleanly (and get
  // eagerly pre-planned) while any illegal local `BoundColumnRefExpr`
  // fails fast at physical planning.
  const SlotMap empty_slots;
  auto limit_expr_res =
      LowerBoundExprToPhysical(lim.limit.get(), empty_slots, lctx);
  if (!limit_expr_res.ok()) {
    return limit_expr_res.status();
  }
  auto offset_expr_res =
      LowerBoundExprToPhysical(lim.offset.get(), empty_slots, lctx);
  if (!offset_expr_res.ok()) {
    return offset_expr_res.status();
  }
  auto limit_expr = std::move(limit_expr_res).value();
  auto offset_expr = std::move(offset_expr_res).value();

  // TopN Fusion (`PhysicalTopNNode`):
  // Eligible ONLY when `lim.limit != nullptr` (never pure `OFFSET`) and
  // the child matches:
  //   - Pattern 1: `LogicalLimit(LogicalSort(X))`
  //   - Pattern 2: `LogicalLimit(StripProjection(LogicalSort(X)))` where
  //     every projection expression is a pure `BoundColumnRefExpr` over
  //     `sort->bindings` (allowing `StripProjection` to pull ABOVE `TopN`
  //     so it runs on `<= limit` rows instead of all `N` rows).
  // Precedence: if `X` already satisfies `sort->order_by` (e.g. via
  // Forward/Backward IndexScan or PK SeqScan), emit `PhysicalLimitNode`
  // directly with `Sort` completely eliminated!
  if (lim.limit != nullptr) {
    const LogicalSort* fused_sort = nullptr;
    const LogicalProjection* strip_proj = nullptr;

    if (lim.children[0]->kind == LogicalPlanKind::SORT) {
      fused_sort = static_cast<const LogicalSort*>(lim.children[0].get());
    } else if (lim.children[0]->kind == LogicalPlanKind::PROJECTION) {
      const auto* proj =
          static_cast<const LogicalProjection*>(lim.children[0].get());
      if (proj->children.size() == 1 && proj->children[0] != nullptr &&
          proj->children[0]->kind == LogicalPlanKind::SORT) {
        const auto* inner_sort =
            static_cast<const LogicalSort*>(proj->children[0].get());
        ankerl::unordered_dense::set<ColumnBinding> sort_binding_set(
            inner_sort->bindings.begin(), inner_sort->bindings.end());
        bool all_strip_refs = true;
        for (const auto& e : proj->expressions) {
          if (e == nullptr || e->kind != BoundExprKind::COLUMN_REF) {
            all_strip_refs = false;
            break;
          }
          const auto& ref = static_cast<const BoundColumnRefExpr&>(*e);
          if (!ref.binding.IsValid() ||
              !sort_binding_set.contains(ref.binding)) {
            all_strip_refs = false;
            break;
          }
        }
        if (all_strip_refs) {
          strip_proj = proj;
          fused_sort = inner_sort;
        }
      }
    }

    if (fused_sort != nullptr && fused_sort->children.size() == 1 &&
        fused_sort->children[0] != nullptr) {
      const std::optional<OrderSpec> sort_order_opt =
          OrderSpecFromOrderByItems(fused_sort->order_by);
      const OrderSpec child_req =
          sort_order_opt.has_value() ? *sort_order_opt : OrderSpec{};

      auto sort_child_res = LowerLogicalNode(*fused_sort->children[0],
                                             child_req, child_limit_rows, lctx,
                                             /*zero_output_cols=*/false);
      if (!sort_child_res.ok()) {
        return sort_child_res.status();
      }

      LoweredPlan sort_child = std::move(sort_child_res).value();

      // Precedence: if child ALREADY satisfies `sort_order_opt`, eliminate
      // `Sort` completely and emit streaming `PhysicalLimitNode`!
      if (sort_order_opt.has_value() &&
          OrderSatisfies(sort_child.props, *sort_order_opt)) {
        std::unique_ptr<PhysicalPlanNode> lim_child =
            std::move(sort_child.node);
        PhysicalProperties lim_props = std::move(sort_child.props);

        if (strip_proj != nullptr) {
          auto slots_res =
              BuildSlotMap(fused_sort->bindings, "LogicalProjection");
          if (!slots_res.ok()) {
            return slots_res.status();
          }
          auto exprs_res = LowerBoundExprListToPhysical(
              strip_proj->expressions, slots_res.value(), lctx);
          if (!exprs_res.ok()) {
            return exprs_res.status();
          }
          lim_props = PropagateProjectionProperties(lim_props, *strip_proj);
          auto proj_node = std::make_unique<PhysicalProjectionNode>(
              std::move(exprs_res).value(), strip_proj->schema,
              std::move(lim_child));
          AnnotateNodeCost(proj_node.get(), lctx,
                           LookupLogicalProps(*strip_proj, lctx));
          lim_child = std::move(proj_node);
        }

        auto lim_node = std::make_unique<PhysicalLimitNode>(
            std::move(limit_expr), std::move(offset_expr),
            std::move(lim_child));
        if (small_batch_cap > 0 && !lim_node->children.empty()) {
          PropagateSmallLimitBatchCap(lim_node->children[0].get(),
                                      small_batch_cap);
        }
        if (child_limit_rows.has_value() && *child_limit_rows > 0.0 &&
            !lim_node->children.empty()) {
          PropagatePartitionAppendLimitHint(
              lim_node->children[0].get(),
              static_cast<uint64_t>(*child_limit_rows));
        }
        AnnotateNodeCost(lim_node.get(), lctx, LookupLogicalProps(lim, lctx));
        return LoweredPlan{std::move(lim_node), std::move(lim_props)};
      }

      // Otherwise compete localized expression `ORDER BY` sort-elided streaming
      // `PhysicalLimitNode` against `PhysicalTopNNode` below.
      auto expr_ord_res =
          TryBuildExprOrderIndexScanPlan(*fused_sort, child_limit_rows, lctx);
      if (!expr_ord_res.ok()) {
        return expr_ord_res.status();
      }
      std::optional<LoweredPlan> expr_elided_limit_plan;
      if (expr_ord_res.value().has_value() &&
          expr_ord_res.value()->node != nullptr) {
        std::unique_ptr<PhysicalPlanNode> elided_child =
            std::move(expr_ord_res.value()->node);
        PhysicalProperties elided_props =
            std::move(expr_ord_res.value()->props);
        if (strip_proj != nullptr) {
          auto slots_res =
              BuildSlotMap(fused_sort->bindings, "LogicalProjection");
          if (!slots_res.ok()) {
            return slots_res.status();
          }
          auto exprs_res = LowerBoundExprListToPhysical(
              strip_proj->expressions, slots_res.value(), lctx);
          if (!exprs_res.ok()) {
            return exprs_res.status();
          }
          elided_props =
              PropagateProjectionProperties(elided_props, *strip_proj);
          auto proj_node = std::make_unique<PhysicalProjectionNode>(
              std::move(exprs_res).value(), strip_proj->schema,
              std::move(elided_child));
          AnnotateNodeCost(proj_node.get(), lctx,
                           LookupLogicalProps(*strip_proj, lctx));
          elided_child = std::move(proj_node);
        }
        auto lim_node = std::make_unique<PhysicalLimitNode>(
            limit_expr ? limit_expr->Clone() : nullptr,
            offset_expr ? offset_expr->Clone() : nullptr,
            std::move(elided_child));
        if (small_batch_cap > 0 && !lim_node->children.empty()) {
          PropagateSmallLimitBatchCap(lim_node->children[0].get(),
                                      small_batch_cap);
        }
        AnnotateNodeCost(lim_node.get(), lctx, LookupLogicalProps(lim, lctx));
        expr_elided_limit_plan =
            LoweredPlan{std::move(lim_node), std::move(elided_props)};
      }

      // Otherwise fuse `Limit + Sort` into bounded `PhysicalTopNNode`,
      // pulling any hidden-sort-column `StripProjection` above `TopN`!
      auto sort_slots_res =
          BuildSlotMap(fused_sort->children[0]->bindings, "LogicalSort");
      if (!sort_slots_res.ok()) {
        return sort_slots_res.status();
      }

      PhysicalProperties topn_props =
          DeriveSortProperties(sort_child.props, fused_sort->order_by);

      std::vector<BoundOrderByItem> rewritten_topn_order;
      bool any_topn_rewritten = false;
      for (const BoundOrderByItem& item : fused_sort->order_by) {
        if (RewriteBm25CallsOverLogicalChild(
                item.expr.get(), fused_sort->children[0].get(),
                lctx.opt_ctx.snapshot_read_ts) != nullptr) {
          any_topn_rewritten = true;
          break;
        }
      }
      const std::vector<BoundOrderByItem>* eff_topn_order =
          &fused_sort->order_by;
      if (any_topn_rewritten) {
        rewritten_topn_order.reserve(fused_sort->order_by.size());
        for (const BoundOrderByItem& item : fused_sort->order_by) {
          auto rw = RewriteBm25CallsOverLogicalChild(
              item.expr.get(), fused_sort->children[0].get(),
              lctx.opt_ctx.snapshot_read_ts);
          rewritten_topn_order.push_back(BoundOrderByItem{
              .expr = (rw != nullptr) ? std::move(rw) : item.expr->Clone(),
              .is_desc = item.is_desc,
              .nulls_first = item.nulls_first,
          });
        }
        eff_topn_order = &rewritten_topn_order;
      }

      auto order_by_res =
          LowerOrderByItems(*eff_topn_order, sort_slots_res.value(), lctx);
      if (!order_by_res.ok()) {
        return order_by_res.status();
      }

      auto topn_node = std::make_unique<PhysicalTopNNode>(
          std::move(order_by_res).value(), std::move(limit_expr),
          std::move(offset_expr), std::move(sort_child.node));
      AnnotateNodeCost(topn_node.get(), lctx, LookupLogicalProps(lim, lctx));

      LoweredPlan standard_plan{std::move(topn_node), std::move(topn_props)};

      if (strip_proj != nullptr) {
        auto proj_slots_res =
            BuildSlotMap(fused_sort->bindings, "LogicalProjection");
        if (!proj_slots_res.ok()) {
          return proj_slots_res.status();
        }
        auto exprs_res = LowerBoundExprListToPhysical(
            strip_proj->expressions, proj_slots_res.value(), lctx);
        if (!exprs_res.ok()) {
          return exprs_res.status();
        }
        PhysicalProperties proj_props =
            PropagateProjectionProperties(standard_plan.props, *strip_proj);
        auto proj_node = std::make_unique<PhysicalProjectionNode>(
            std::move(exprs_res).value(), strip_proj->schema,
            std::move(standard_plan.node));
        AnnotateNodeCost(proj_node.get(), lctx, LookupLogicalProps(lim, lctx));
        standard_plan =
            LoweredPlan{std::move(proj_node), std::move(proj_props)};
      }

      if (expr_elided_limit_plan.has_value() &&
          expr_elided_limit_plan->node != nullptr &&
          standard_plan.node != nullptr &&
          expr_elided_limit_plan->node->estimated_cost <
              standard_plan.node->estimated_cost) {
        standard_plan = std::move(*expr_elided_limit_plan);
      }

      // 3-way CBO hybrid competition: compete `PhysicalVectorIndexScanNode`
      // and `PhysicalBm25IndexScanNode` against the best standard TopN plan
      // (`B-Tree IndexScan + TopN` or `PAX/RowStore SeqScan + TopN`) using
      // unified `CostModel` pricing.
      auto vec_cand_res = TryBuildVectorIndexCandidate(
          lim, *fused_sort, strip_proj, const_limit, const_offset, lctx);
      if (!vec_cand_res.ok()) {
        return vec_cand_res.status();
      }
      if (vec_cand_res.value().has_value()) {
        LoweredPlan vec_plan = std::move(*vec_cand_res.value());
        if (vec_plan.node != nullptr && standard_plan.node != nullptr &&
            vec_plan.node->estimated_cost <
                standard_plan.node->estimated_cost) {
          return vec_plan;
        }
      }

      auto bm25_cand_res = TryBuildBm25TopKCandidate(
          lim, *fused_sort, strip_proj, const_limit, const_offset, lctx);
      if (!bm25_cand_res.ok()) {
        return bm25_cand_res.status();
      }
      if (bm25_cand_res.value().has_value()) {
        LoweredPlan bm25_plan = std::move(*bm25_cand_res.value());
        if (bm25_plan.node != nullptr && standard_plan.node != nullptr &&
            bm25_plan.node->estimated_cost <
                standard_plan.node->estimated_cost) {
          return bm25_plan;
        }
      }

      if (const_limit.has_value() && const_offset.has_value() &&
          *const_limit > 0 && *const_offset >= 0) {
        auto trigram_cand_res = TryBuildTrigramTopKCandidate(
            lim, *fused_sort, strip_proj, static_cast<uint64_t>(*const_limit),
            static_cast<uint64_t>(*const_offset), lctx);
        if (!trigram_cand_res.ok()) {
          return trigram_cand_res.status();
        }
        if (trigram_cand_res.value().has_value()) {
          LoweredPlan trigram_plan = std::move(*trigram_cand_res.value());
          if (trigram_plan.node != nullptr && standard_plan.node != nullptr &&
              trigram_plan.node->estimated_cost <
                  standard_plan.node->estimated_cost) {
            return trigram_plan;
          }
        }
      }

      if (lctx.opt_ctx.config.toggles.enable_indexscan &&
          lctx.opt_ctx.config.toggles.enable_spatial_indexscan) {
        auto spatial_cand_res = TryBuildSpatialKnnCandidate(
            lim, *fused_sort, strip_proj, const_limit, const_offset, lctx);
        if (!spatial_cand_res.ok()) {
          return spatial_cand_res.status();
        }
        if (spatial_cand_res.value().has_value()) {
          LoweredPlan spatial_plan = std::move(*spatial_cand_res.value());
          if (spatial_plan.node != nullptr && standard_plan.node != nullptr &&
              spatial_plan.node->estimated_cost <
                  standard_plan.node->estimated_cost) {
            return spatial_plan;
          }
        }
      }

      return standard_plan;
    }
  }

  auto child = LowerSingleChild(lim, "LogicalLimit", required_order,
                                child_limit_rows, lctx, zero_output_cols);
  if (!child.ok()) {
    return child.status();
  }

  out_props = std::move(child.value().props);
  phys = std::make_unique<PhysicalLimitNode>(std::move(limit_expr),
                                             std::move(offset_expr),
                                             std::move(child.value().node));
  if (small_batch_cap > 0 && !phys->children.empty()) {
    PropagateSmallLimitBatchCap(phys->children[0].get(), small_batch_cap);
  }
  if (child_limit_rows.has_value() && *child_limit_rows > 0.0 &&
      !phys->children.empty()) {
    PropagatePartitionAppendLimitHint(phys->children[0].get(),
                                      static_cast<uint64_t>(*child_limit_rows));
  }
  AnnotateNodeCost(phys.get(), lctx, LookupLogicalProps(lim, lctx));
  return LoweredPlan{std::move(phys), std::move(out_props)};
}

}  // namespace rocksql::physical_opt_detail
