// =============================================================================
// optimizer/in_list_rewrite.cpp — Large `IN` / `NOT IN` -> Hash Semi/Anti Join
// =============================================================================
//
// Stage 3 pre-join-order rewrite (`RewriteLargeInListsInPlan`) running
// directly BEFORE `ReorderJoinsInPlan` and `SelectIndexesInPlan`:
//
//   1. Positive `IN` (`lhs = c1 OR lhs = c2 OR ... OR lhs = cN`):
//      When NOT absorbable by a PK or visible secondary index multi-range scan
//      (`CanIndexAbsorbInList` returns `false`, e.g., unindexed column or raw
//      disjunct count `> kMaxIndexOrBranches = 1024`) and deduplicated constant
//      count `>= large_in_hash_join_threshold`, rewrites into:
//        `LogicalJoin(JoinType::SEMI, lhs = __in_val, child, LogicalValues)`
//      ignoring SQL `NULL` constants inside the `OR` list (exact SQL 3VL in
//      `WHERE` context).
//
//   2. Negative `NOT IN` (`lhs <> c1 AND lhs <> c2 AND ... AND lhs <> cN`):
//      - If ANY constant is SQL `NULL` and all sibling conjuncts in the filter
//        are fault-safe, non-volatile, and subquery-free: folds the filter to
//        an empty `LogicalValues` preserving schema and bindings.
//      - If NO constant is SQL `NULL` and deduplicated constant count
//        `>= large_in_hash_join_threshold`: rewrites into:
//        `LogicalJoin(JoinType::ANTI, lhs = __in_val,
//                     LogicalFilter(lhs IS NOT NULL, child), LogicalValues)`
//        strictly preserving SQL 3VL rejection of `lhs IS NULL` rows.
//
// Safety & Ordering Invariants:
//   - Respects `ctx.config.toggles.enable_hashjoin`: no-op when disabled so we
//     never force an `O(rows * N)` NestedLoopJoin over `Values`.
//   - Preserves sort elimination: skips rewriting a `LogicalFilter` whose
//     direct scan child (`LogicalIndexScan` or PK/indexed `LogicalGet`) already
//     satisfies an enclosing `OrderSpec` (`ORDER BY ... [LIMIT]`).
//   - Preserves indexability & join-graph contiguity: flushes ALL safe
//     non-rewritten conjuncts preceding the first unsafe conjunct BELOW all
//     inserted `SEMI`/`ANTI` joins (so `WHERE u IN (1..100) AND id = 5` keeps
//     `id = 5` directly on `LogicalGet` for `SelectIndexesInPlan`), and keeps
//     unsafe + trailing conjuncts ABOVE.
// =============================================================================

#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr_visitor.hpp"
#include "optimizer/expr_properties.hpp"
#include "optimizer/physical_properties.hpp"
#include "storage/key_codec.hpp"

namespace rocksql {
namespace {

using optimizer_detail::CollectOrDisjunctViews;

bool IsUnsafeConjunct(const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return false;
  }

  const uint32_t props = optimizer_detail::ComputeExprProperties(expr);
  return optimizer_detail::HasAnyExprProp(
      props, optimizer_detail::kExprPropVolatile |
                 optimizer_detail::kExprPropSubquery |
                 optimizer_detail::kExprPropMayFaultCore |
                 optimizer_detail::kExprPropParam);
}

// Returns true iff `lhs` can safely serve as the probe-side join key of a
// `LogicalJoin(SEMI/ANTI, lhs = __in_val, child, LogicalValues)`:
//   - Valid non-NULL SQL type
//   - Pure, subquery-free, and fault-free (`!MayRaiseRuntimeError(lhs)`)
//   - References >= 1 binding in `child_bindings` and 0 outside bindings
bool IsEligibleLhs(
    const BoundExpr* lhs,
    const ankerl::unordered_dense::set<ColumnBinding>& child_bindings) noexcept {
  if (lhs == nullptr || lhs->return_type.id == TypeId::INVALID ||
      lhs->return_type.id == TypeId::SQL_NULL) {
    return false;
  }

  if (IsUnsafeConjunct(lhs)) {
    return false;
  }

  ankerl::unordered_dense::set<ColumnBinding> refs;
  CollectReferencedBindings(lhs, &refs);
  if (refs.empty()) {
    return false;
  }
  for (const ColumnBinding& b : refs) {
    if (!child_bindings.contains(b)) {
      return false;
    }
  }
  return true;
}

// Returns true iff `scan_node` (wrapped by optional `filter_pred`) can already
// deliver `required_order` via forward/backward PK or secondary index scan,
// meaning wrapping it in `PhysicalHashJoinNode(SEMI/ANTI)` would destroy
// `OrderSpec` and break sort elimination (`ORDER BY ... LIMIT`).
bool LeafScanCanSatisfyRequiredOrder(const LogicalPlanNode* scan_node,
                                     const BoundExpr* filter_pred,
                                     const OrderSpec& required_order,
                                     const OptimizerContext& ctx) {
  if (scan_node == nullptr || required_order.Empty()) {
    return false;
  }

  // Unwrap passthrough `LogicalProjection`, `LogicalSubquery`, and
  // `LogicalFilter` wrappers above an ordered leaf scan (e.g., a filter kept
  // above a volatile projection over a PK-ordered `LogicalGet`).
  OrderSpec cur_req = required_order;
  const LogicalPlanNode* cur = scan_node;
  bool unwrapped = false;
  while (cur != nullptr && !cur_req.Empty()) {
    if (cur->kind == LogicalPlanKind::PROJECTION && !cur->children.empty() &&
        cur->children[0] != nullptr) {
      cur_req = MapRequiredOrderThroughProjection(
          static_cast<const LogicalProjection&>(*cur), cur_req);
      cur = cur->children[0].get();
      unwrapped = true;
    } else if (cur->kind == LogicalPlanKind::SUBQUERY &&
               !cur->children.empty() && cur->children[0] != nullptr) {
      cur_req = MapRequiredOrderThroughSubquery(
          static_cast<const LogicalSubquery&>(*cur), cur_req);
      cur = cur->children[0].get();
      unwrapped = true;
    } else if (cur->kind == LogicalPlanKind::FILTER && !cur->children.empty() &&
               cur->children[0] != nullptr) {
      cur = cur->children[0].get();
      unwrapped = true;
    } else {
      break;
    }
  }
  if (cur == nullptr || cur_req.Empty()) {
    return false;
  }
  const BoundExpr* leaf_pred = unwrapped ? nullptr : filter_pred;
  scan_node = cur;

  if (scan_node->kind == LogicalPlanKind::INDEX_SCAN) {
    const auto& iscan = static_cast<const LogicalIndexScan&>(*scan_node);
    if (iscan.table == nullptr) {
      return false;
    }

    // Check forward and backward scan directions (mirroring `LowerIndexScanLeaf`).
    for (ScanDirection dir :
         {ScanDirection::FORWARD, ScanDirection::BACKWARD}) {
      for (bool nulls_first : {false, true}) {
        IndexScanSpec probe_spec = iscan.spec.Clone();
        probe_spec.scan_direction = dir;
        probe_spec.unique_nulls_first = nulls_first;
        PhysicalProperties props = DeriveIndexScanProperties(
            *iscan.table, probe_spec, iscan.projected_col_indices,
            iscan.bindings);
        if (leaf_pred != nullptr) {
          props = PropagateFilterProperties(props, leaf_pred);
        }
        if (OrderSatisfies(props, cur_req)) {
          return true;
        }
      }
    }
    return false;
  }

  if (scan_node->kind == LogicalPlanKind::GET) {
    const auto& get = static_cast<const LogicalGet&>(*scan_node);
    if (get.table == nullptr) {
      return false;
    }

    // 1. Natural PK-ordered `SeqScan` (forward).
    {
      PhysicalProperties props = DeriveSeqScanProperties(get);
      if (leaf_pred != nullptr) {
        props = PropagateFilterProperties(props, leaf_pred);
      }
      if (OrderSatisfies(props, cur_req)) {
        return true;
      }
    }

    // 2. Order-driven PK or secondary `IndexScan` that `PhysicalPlanner` may
    //    synthesize during `LowerLeafScan` when `enable_indexscan == true`.
    if (!ctx.config.toggles.enable_indexscan) {
      return false;
    }

    auto check_full_index = [&](const std::optional<IndexCatalogEntry>& idx) {
      for (ScanDirection dir :
           {ScanDirection::FORWARD, ScanDirection::BACKWARD}) {
        for (bool nulls_first : {false, true}) {
          IndexScanSpec spec;
          spec.index = idx;
          spec.scan_direction = dir;
          spec.unique_nulls_first = nulls_first;
          spec.ranges.emplace_back();
          PhysicalProperties props = DeriveIndexScanProperties(
              *get.table, spec, get.projected_col_indices, get.bindings);
          if (leaf_pred != nullptr) {
            props = PropagateFilterProperties(props, leaf_pred);
          }
          if (OrderSatisfies(props, cur_req)) {
            return true;
          }
        }
      }
      return false;
    };

    if (!get.table->has_hidden_rowid && !get.table->pk_col_indices.empty()) {
      if (check_full_index(std::nullopt)) {
        return true;
      }
    }
    for (const IndexCatalogEntry& idx : get.table->indexes) {
      if (idx.created_commit_ts > ctx.snapshot_read_ts) {
        continue;
      }
      if (check_full_index(idx)) {
        return true;
      }
    }
  }

  return false;
}

// Extracts `(lhs, rhs_const)` from `lhs op const` or `const op lhs` for
// symmetric equality/inequality (`BinaryOp::EQ` or `BinaryOp::NEQ`).
bool MatchColOpConst(const BoundExpr* expr, BinaryOp target_op,
                     const BoundExpr** out_lhs,
                     const BoundConstantExpr** out_const) noexcept {
  if (expr == nullptr || expr->kind != BoundExprKind::BINARY) {
    return false;
  }
  const auto& bin = static_cast<const BoundBinaryExpr&>(*expr);
  if (bin.op != target_op || bin.left == nullptr || bin.right == nullptr) {
    return false;
  }

  if (bin.right->kind == BoundExprKind::CONSTANT) {
    *out_lhs = bin.left.get();
    *out_const = static_cast<const BoundConstantExpr*>(bin.right.get());
    return true;
  }
  if (bin.left->kind == BoundExprKind::CONSTANT) {
    *out_lhs = bin.right.get();
    *out_const = static_cast<const BoundConstantExpr*>(bin.left.get());
    return true;
  }
  return false;
}

// Builds a single-column `LogicalValues` containing `vals` as constant rows.
std::unique_ptr<LogicalValues> MakeConstantValuesNode(
    LogicalType col_type, const std::vector<Value>& vals) {
  std::vector<std::vector<std::unique_ptr<BoundExpr>>> rows;
  rows.reserve(vals.size());
  for (const Value& v : vals) {
    std::vector<std::unique_ptr<BoundExpr>> row;
    row.reserve(1);
    row.push_back(std::make_unique<BoundConstantExpr>(v));
    rows.push_back(std::move(row));
  }
  return std::make_unique<LogicalValues>(
      std::vector<ColumnSchema>{ColumnSchema{"__in_val", col_type}},
      std::move(rows), AllocateTableIndex());
}

// Attempts to match a homogeneous `OR` chain `lhs = c1 OR ... OR lhs = cN`
// (allowing SQL `NULL` constants) and deduplicates non-NULL values in O(N).
struct MatchedInOr {
  const BoundExpr* lhs = nullptr;
  size_t raw_disjunct_count = 0;
  std::vector<Value> dedup_values;
};

// Resolves `binding` in `get.bindings` to its physical table column index, or
// `std::nullopt` if not found or if it refers to the synthetic hidden `_rowid`.
std::optional<uint32_t> ResolveIndexableTableCol(
    const LogicalGet& get, ColumnBinding binding) noexcept {
  if (get.table == nullptr) {
    return std::nullopt;
  }
  for (size_t i = 0; i < get.bindings.size() &&
                     i < get.projected_col_indices.size();
       ++i) {
    if (get.bindings[i] == binding) {
      const uint32_t col_idx = get.projected_col_indices[i];
      if (optimizer_detail::IsHiddenRowIdColumn(*get.table, col_idx)) {
        return std::nullopt;
      }
      return col_idx;
    }
  }
  return std::nullopt;
}

// Collects all non-`_rowid` table columns pinned by a non-NULL equality
// conjunct (`col = const|param`) across the safe prefix `conjuncts[0..limit)`
// BEFORE any conjuncts are moved out during `RewriteFilterNode`.
ankerl::unordered_dense::set<uint32_t> CollectSafeEqualityPrefixCols(
    const LogicalPlanNode* child,
    const std::vector<std::unique_ptr<BoundExpr>>& conjuncts, size_t limit) {
  ankerl::unordered_dense::set<uint32_t> eq_cols;
  if (child == nullptr || child->kind != LogicalPlanKind::GET) {
    return eq_cols;
  }

  const auto& get = static_cast<const LogicalGet&>(*child);
  if (get.table == nullptr) {
    return eq_cols;
  }

  auto is_non_null_scalar = [](const BoundExpr* e) noexcept {
    if (e == nullptr) {
      return false;
    }
    if (e->kind == BoundExprKind::PARAM) {
      return true;
    }
    if (e->kind == BoundExprKind::CONSTANT) {
      return !static_cast<const BoundConstantExpr&>(*e).value.IsNull();
    }
    return false;
  };

  for (size_t k = 0; k < limit && k < conjuncts.size(); ++k) {
    const auto& conj = conjuncts[k];
    if (conj == nullptr || conj->kind != BoundExprKind::BINARY) {
      continue;
    }
    const auto& bin = static_cast<const BoundBinaryExpr&>(*conj);
    if (bin.op != BinaryOp::EQ || bin.left == nullptr || bin.right == nullptr) {
      continue;
    }

    const BoundColumnRefExpr* col_ref = nullptr;
    if (bin.left->kind == BoundExprKind::COLUMN_REF &&
        is_non_null_scalar(bin.right.get())) {
      col_ref = static_cast<const BoundColumnRefExpr*>(bin.left.get());
    } else if (bin.right->kind == BoundExprKind::COLUMN_REF &&
               is_non_null_scalar(bin.left.get())) {
      col_ref = static_cast<const BoundColumnRefExpr*>(bin.right.get());
    }
    if (col_ref == nullptr) {
      continue;
    }

    if (const auto eq_col = ResolveIndexableTableCol(get, col_ref->binding);
        eq_col.has_value()) {
      eq_cols.insert(*eq_col);
    }
  }
  return eq_cols;
}

// Returns true iff `SelectIndexesInPlan` can absorb a positive `IN` (`OR`
// chain) on `lhs` with `raw_disjunct_count` branches into a multi-range
// `IndexScan` on `child` (`LogicalGet`):
//   1. `enable_indexscan` is enabled.
//   2. `raw_disjunct_count <= optimizer_detail::kMaxIndexOrBranches` (matching
//      `index_selection.cpp`'s raw disjunct cutoff before deduplication).
//   3. `child` is a `LogicalGet` with a non-null table catalog entry.
//   4. `lhs` is a direct `BoundColumnRefExpr` targeting a non-`_rowid` column
//      of `child` that appears in the PK or a visible secondary index whose
//      strictly preceding prefix key columns all appear in `safe_eq_cols`
//      (precomputed from the immutable safe prefix before moving conjuncts).
bool CanIndexAbsorbInList(
    const LogicalPlanNode* child, const BoundExpr* lhs,
    size_t raw_disjunct_count,
    const ankerl::unordered_dense::set<uint32_t>& safe_eq_cols,
    const OptimizerContext& ctx) {
  if (!ctx.config.toggles.enable_indexscan ||
      raw_disjunct_count > optimizer_detail::kMaxIndexOrBranches ||
      child == nullptr || child->kind != LogicalPlanKind::GET ||
      lhs == nullptr || lhs->kind != BoundExprKind::COLUMN_REF) {
    return false;
  }

  const auto& get = static_cast<const LogicalGet&>(*child);
  if (get.table == nullptr) {
    return false;
  }

  const auto target_col_opt = ResolveIndexableTableCol(
      get, static_cast<const BoundColumnRefExpr&>(*lhs).binding);
  if (!target_col_opt.has_value()) {
    return false;
  }
  const uint32_t target_col = *target_col_opt;

  auto index_can_absorb = [&](const std::vector<uint32_t>& key_cols) noexcept {
    for (size_t k = 0; k < key_cols.size(); ++k) {
      if (key_cols[k] == target_col) {
        for (size_t p = 0; p < k; ++p) {
          if (!safe_eq_cols.contains(key_cols[p])) {
            return false;
          }
        }
        return true;
      }
    }
    return false;
  };

  // Check clustered primary key (excluding synthetic hidden `_rowid` tables).
  if (!get.table->has_hidden_rowid && !get.table->pk_col_indices.empty() &&
      index_can_absorb(get.table->pk_col_indices)) {
    return true;
  }

  // Check every snapshot-visible secondary index.
  for (const IndexCatalogEntry& idx : get.table->indexes) {
    if (idx.created_commit_ts > ctx.snapshot_read_ts ||
        idx.key_columns.empty()) {
      continue;
    }
    std::vector<uint32_t> key_cols;
    key_cols.reserve(idx.key_columns.size());
    for (const IndexColumnDef& kc : idx.key_columns) {
      key_cols.push_back(kc.col_idx);
    }
    if (index_can_absorb(key_cols)) {
      return true;
    }
  }

  return false;
}

std::optional<MatchedInOr> TryMatchLargeInOr(
    const BoundExpr* conj,
    const ankerl::unordered_dense::set<ColumnBinding>& child_bindings,
    size_t threshold) {
  if (conj == nullptr || conj->kind != BoundExprKind::BOOL ||
      static_cast<const BoundBoolExpr&>(*conj).op != BoolOp::OR) {
    return std::nullopt;
  }

  std::vector<const BoundExpr*> disjuncts;
  CollectOrDisjunctViews(conj, &disjuncts);
  if (disjuncts.size() < threshold) {
    return std::nullopt;
  }

  const BoundExpr* common_lhs = nullptr;
  ankerl::unordered_dense::set<std::string> seen_encoded;
  seen_encoded.reserve(disjuncts.size());
  std::vector<Value> dedup_vals;
  dedup_vals.reserve(disjuncts.size());

  for (const BoundExpr* d : disjuncts) {
    if (d == nullptr) {
      return std::nullopt;
    }

    // Bare folded SQL `NULL` constant in `WHERE`-clause `OR` contributes no
    // matches and can be ignored safely under SQL 3VL.
    if (d->kind == BoundExprKind::CONSTANT) {
      const Value& v = static_cast<const BoundConstantExpr&>(*d).value;
      if (v.IsNull()) {
        continue;
      }
      return std::nullopt;
    }

    const BoundExpr* lhs = nullptr;
    const BoundConstantExpr* cst = nullptr;
    if (!MatchColOpConst(d, BinaryOp::EQ, &lhs, &cst)) {
      return std::nullopt;
    }

    if (common_lhs == nullptr) {
      if (!IsEligibleLhs(lhs, child_bindings)) {
        return std::nullopt;
      }
      common_lhs = lhs;
    } else if (!BoundExprEquals(*common_lhs, *lhs)) {
      return std::nullopt;
    }

    if (cst->value.IsNull()) {
      continue;
    }
    if (cst->value.Type() != common_lhs->return_type) {
      return std::nullopt;
    }

    std::string enc;
    KeyCodec::EncodeValueAsc(cst->value, &enc);
    if (seen_encoded.insert(std::move(enc)).second) {
      dedup_vals.push_back(cst->value);
    }
  }

  if (common_lhs == nullptr || dedup_vals.size() < threshold) {
    return std::nullopt;
  }
  return MatchedInOr{common_lhs, disjuncts.size(), std::move(dedup_vals)};
}

std::unique_ptr<LogicalPlanNode> FlushPendingFilter(
    std::unique_ptr<LogicalPlanNode> child,
    std::vector<std::unique_ptr<BoundExpr>>* pending) {
  if (pending == nullptr || pending->empty()) {
    return child;
  }
  auto combined = CombineAndConjuncts(std::move(*pending));
  pending->clear();
  if (combined == nullptr) {
    return child;
  }
  return std::make_unique<LogicalFilter>(std::move(combined), std::move(child));
}

// Rewrites eligible large `IN` (`OR`) and `NOT IN` (`AND` of `NEQ`) conjuncts
// on a single `LogicalFilter`, preserving left-to-right guard ordering and
// exact SQL 3VL `NULL` semantics.
std::unique_ptr<LogicalPlanNode> RewriteFilterNode(
    std::unique_ptr<LogicalFilter> filter, const OrderSpec& required_order,
    const OptimizerContext& ctx) {
  if (filter == nullptr || filter->predicate == nullptr ||
      filter->children.empty() || filter->children[0] == nullptr) {
    return filter;
  }

  // Sort-elimination guard: if the direct scan child already satisfies an
  // enclosing `OrderSpec`, do NOT wrap it in `LogicalJoin(SEMI/ANTI)` because
  // `PhysicalHashJoinNode` discards input `OrderSpec`.
  if (LeafScanCanSatisfyRequiredOrder(filter->children[0].get(),
                                      filter->predicate.get(), required_order,
                                      ctx)) {
    return filter;
  }

  const size_t threshold = ctx.config.large_in_hash_join_threshold;
  std::vector<std::unique_ptr<BoundExpr>> conjuncts;
  FlattenAndConjuncts(std::move(filter->predicate), &conjuncts);

  const ankerl::unordered_dense::set<ColumnBinding> child_bindings(
      filter->children[0]->bindings.begin(),
      filter->children[0]->bindings.end());

  // First pass: detect any pure `NOT IN (..., NULL)` group (`lhs <> c1 AND ...
  // AND lhs <> NULL`). Only fold the whole filter to empty `LogicalValues` when
  // EVERY sibling conjunct in `conjuncts` is fault-safe, non-volatile, and
  // subquery-free (preventing suppression of `22012` in `x NOT IN (1, NULL)
  // AND 10 / y > 1` when `x = 2, y = 0`).
  bool all_conjuncts_safe = true;
  for (const auto& c : conjuncts) {
    if (IsUnsafeConjunct(c.get())) {
      all_conjuncts_safe = false;
      break;
    }
  }

  if (all_conjuncts_safe) {
    for (size_t i = 0; i < conjuncts.size(); ++i) {
      const BoundExpr* lhs = nullptr;
      const BoundConstantExpr* cst = nullptr;
      if (MatchColOpConst(conjuncts[i].get(), BinaryOp::NEQ, &lhs, &cst) &&
          IsEligibleLhs(lhs, child_bindings) && cst->value.IsNull()) {
        // Any `lhs <> NULL` conjunct in a pure, fault-free `WHERE` filter
        // guarantees 0 surviving rows under SQL 3VL!
        return std::make_unique<LogicalValues>(
            filter->children[0]->schema,
            std::vector<std::vector<std::unique_ptr<BoundExpr>>>{},
            AllocateTableIndex(), filter->children[0]->bindings);
      }
    }
  }

  // Second pass: split `conjuncts` at the first unsafe conjunct
  // (`MayRaiseRuntimeError`, `VOLATILE`, `SUBQUERY`, or `PARAM`):
  //   - Prefix `[0, first_unsafe)`: safe conjuncts. Rewritten `IN`/`NOT IN`
  //     groups are queued as contiguous `SEMI`/`ANTI` joins, while ALL
  //     non-rewritten safe conjuncts (even those written after a rewritten `IN`
  //     conjunct, e.g., `WHERE u IN (1..100) AND id = 5`) flush BELOW the
  //     inserted joins onto `LogicalGet` so `SelectIndexesInPlan` still sees
  //     index predicates directly on the base scan and `HypergraphBuilder`
  //     receives a contiguous join stack.
  //   - Suffix `[first_unsafe, N)`: NEVER rewritten and kept ABOVE all
  //     inserted joins so runtime filters (`AttachRuntimeFilters`) never
  //     bypass a preceding faulting/volatile guard like `10 / x > 1 AND u IN`.
  struct PendingJoin {
    JoinType join_type = JoinType::SEMI;
    std::unique_ptr<BoundExpr> lhs;
    std::vector<Value> dedup_values;
  };

  size_t first_unsafe = conjuncts.size();
  for (size_t k = 0; k < conjuncts.size(); ++k) {
    if (IsUnsafeConjunct(conjuncts[k].get())) {
      first_unsafe = k;
      break;
    }
  }

  const LogicalPlanNode* base_child = filter->children[0].get();
  // Snapshot equality-pinned columns strictly over the safe prefix
  // `conjuncts[0..first_unsafe)` BEFORE the loop moves elements into
  // `below_preds`, so natural-order `WHERE a = 1 AND b IN (...)` composite
  // indexes are preserved and post-unsafe equalities are never consulted.
  const ankerl::unordered_dense::set<uint32_t> safe_eq_cols =
      CollectSafeEqualityPrefixCols(base_child, conjuncts, first_unsafe);

  std::vector<std::unique_ptr<BoundExpr>> below_preds;
  std::vector<std::unique_ptr<BoundExpr>> above_preds;
  std::vector<PendingJoin> joins_to_insert;

  size_t i = 0;
  while (i < first_unsafe) {
    // Pattern A: positive `IN` (`OR` of `lhs = const`), skipped when a PK or
    // visible secondary index can absorb it as a multi-range `IndexScan`.
    if (auto matched =
            TryMatchLargeInOr(conjuncts[i].get(), child_bindings, threshold)) {
      if (!CanIndexAbsorbInList(base_child, matched->lhs,
                                matched->raw_disjunct_count, safe_eq_cols,
                                ctx)) {
        joins_to_insert.push_back(PendingJoin{
            JoinType::SEMI, matched->lhs->Clone(),
            std::move(matched->dedup_values)});
        ++i;
        continue;
      }
    }

    // Pattern B: contiguous negative `NOT IN` run (`lhs <> c1 AND lhs <> c2`).
    const BoundExpr* first_lhs = nullptr;
    const BoundConstantExpr* first_cst = nullptr;
    if (MatchColOpConst(conjuncts[i].get(), BinaryOp::NEQ, &first_lhs,
                        &first_cst) &&
        IsEligibleLhs(first_lhs, child_bindings) &&
        (first_cst->value.IsNull() ||
         first_cst->value.Type() == first_lhs->return_type)) {
      size_t run_end = i;
      bool saw_null = false;
      ankerl::unordered_dense::set<std::string> seen_encoded;
      std::vector<Value> dedup_vals;

      while (run_end < first_unsafe) {
        const BoundExpr* cur_lhs = nullptr;
        const BoundConstantExpr* cur_cst = nullptr;
        if (!MatchColOpConst(conjuncts[run_end].get(), BinaryOp::NEQ, &cur_lhs,
                             &cur_cst) ||
            !BoundExprEquals(*first_lhs, *cur_lhs)) {
          break;
        }
        if (cur_cst->value.IsNull()) {
          saw_null = true;
        } else if (cur_cst->value.Type() != first_lhs->return_type) {
          break;
        } else {
          std::string enc;
          KeyCodec::EncodeValueAsc(cur_cst->value, &enc);
          if (seen_encoded.insert(std::move(enc)).second) {
            dedup_vals.push_back(cur_cst->value);
          }
        }
        ++run_end;
      }

      if (!saw_null && dedup_vals.size() >= threshold) {
        // Queue SQL 3VL `lhs IS NOT NULL` guard below the `ANTI` join so rows
        // with `lhs IS NULL` are strictly rejected.
        below_preds.push_back(std::make_unique<BoundNullTestExpr>(
            NullTestOp::IS_NOT_NULL, first_lhs->Clone()));
        joins_to_insert.push_back(PendingJoin{
            JoinType::ANTI, first_lhs->Clone(), std::move(dedup_vals)});
        i = run_end;
        continue;
      }

      // Below threshold or contains NULL with unsafe sibling: preserve verbatim.
      for (size_t k = i; k < run_end; ++k) {
        below_preds.push_back(std::move(conjuncts[k]));
      }
      i = run_end;
      continue;
    }

    below_preds.push_back(std::move(conjuncts[i]));
    ++i;
  }

  for (size_t k = first_unsafe; k < conjuncts.size(); ++k) {
    above_preds.push_back(std::move(conjuncts[k]));
  }

  if (joins_to_insert.empty()) {
    // No rewrite occurred: restore original conjunct list intact.
    for (auto& p : above_preds) {
      below_preds.push_back(std::move(p));
    }
    filter->predicate = CombineAndConjuncts(std::move(below_preds));
    return filter;
  }

  // Materialize:
  //   `above_preds` -> contiguous `SEMI`/`ANTI` joins -> `below_preds` -> child
  std::unique_ptr<LogicalPlanNode> cur_child = std::move(filter->children[0]);
  cur_child = FlushPendingFilter(std::move(cur_child), &below_preds);

  for (PendingJoin& pj : joins_to_insert) {
    auto values_node =
        MakeConstantValuesNode(pj.lhs->return_type, pj.dedup_values);
    auto join_cond = std::make_unique<BoundBinaryExpr>(
        BinaryOp::EQ, LogicalType{TypeId::BOOLEAN}, std::move(pj.lhs),
        std::make_unique<BoundColumnRefExpr>(
            values_node->bindings[0], values_node->schema[0].type, "__in_val"));
    cur_child = std::make_unique<LogicalJoin>(
        pj.join_type, std::move(join_cond), std::move(cur_child),
        std::move(values_node));
  }

  return FlushPendingFilter(std::move(cur_child), &above_preds);
}

std::unique_ptr<LogicalPlanNode> RewriteRecursive(
    std::unique_ptr<LogicalPlanNode> node, const OrderSpec& required_order,
    const OptimizerContext& ctx) {
  if (node == nullptr) {
    return nullptr;
  }

  switch (node->kind) {
    case LogicalPlanKind::SORT: {
      auto& sort = static_cast<LogicalSort&>(*node);
      if (!sort.children.empty() && sort.children[0] != nullptr) {
        const std::optional<OrderSpec> sort_req =
            OrderSpecFromOrderByItems(sort.order_by);
        const OrderSpec child_req =
            sort_req.has_value() ? *sort_req : OrderSpec{};
        sort.children[0] =
            RewriteRecursive(std::move(sort.children[0]), child_req, ctx);
      }
      return node;
    }

    case LogicalPlanKind::LIMIT:
    case LogicalPlanKind::LOCK_ROWS: {
      if (!node->children.empty() && node->children[0] != nullptr) {
        node->children[0] = RewriteRecursive(std::move(node->children[0]),
                                             required_order, ctx);
      }
      return node;
    }

    case LogicalPlanKind::PROJECTION: {
      auto& proj = static_cast<LogicalProjection&>(*node);
      if (!proj.children.empty() && proj.children[0] != nullptr) {
        const OrderSpec child_req =
            MapRequiredOrderThroughProjection(proj, required_order);
        proj.children[0] =
            RewriteRecursive(std::move(proj.children[0]), child_req, ctx);
      }
      return node;
    }

    case LogicalPlanKind::SUBQUERY: {
      auto& sub = static_cast<LogicalSubquery&>(*node);
      if (!sub.children.empty() && sub.children[0] != nullptr) {
        const OrderSpec child_req =
            MapRequiredOrderThroughSubquery(sub, required_order);
        sub.children[0] =
            RewriteRecursive(std::move(sub.children[0]), child_req, ctx);
      }
      return node;
    }

    case LogicalPlanKind::WINDOW: {
      auto& win = static_cast<LogicalWindow&>(*node);
      if (!win.children.empty() && win.children[0] != nullptr) {
        const OrderSpec child_req = BuildWindowRequiredOrder(
            win.table_index, win.partition_by, win.order_by, required_order);
        win.children[0] =
            RewriteRecursive(std::move(win.children[0]), child_req, ctx);
      }
      return node;
    }

    case LogicalPlanKind::PARTITIONED_TOP_N: {
      auto& ptn = static_cast<LogicalPartitionedTopN&>(*node);
      if (!ptn.children.empty() && ptn.children[0] != nullptr) {
        ptn.children[0] =
            RewriteRecursive(std::move(ptn.children[0]), OrderSpec{}, ctx);
      }
      return node;
    }

    case LogicalPlanKind::FILTER: {
      auto filter = std::unique_ptr<LogicalFilter>(
          static_cast<LogicalFilter*>(node.release()));
      if (!filter->children.empty() && filter->children[0] != nullptr) {
        filter->children[0] = RewriteRecursive(std::move(filter->children[0]),
                                               required_order, ctx);
      }
      return RewriteFilterNode(std::move(filter), required_order, ctx);
    }

    case LogicalPlanKind::CTE_ANCHOR: {
      if (node->children.size() >= 2) {
        if (node->children[0] != nullptr) {
          node->children[0] =
              RewriteRecursive(std::move(node->children[0]), OrderSpec{}, ctx);
        }
        if (node->children[1] != nullptr) {
          node->children[1] = RewriteRecursive(std::move(node->children[1]),
                                               required_order, ctx);
        }
      }
      return node;
    }

    case LogicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
      auto& inlj = static_cast<LogicalIndexNestedLoopJoin&>(*node);
      if (inlj.children.size() >= 2) {
        const OrderSpec outer_req =
            MapRequiredOrderThroughInljOuter(inlj, required_order);
        if (inlj.children[0] != nullptr) {
          inlj.children[0] =
              RewriteRecursive(std::move(inlj.children[0]), outer_req, ctx);
        }
        if (inlj.children[1] != nullptr) {
          inlj.children[1] =
              RewriteRecursive(std::move(inlj.children[1]), OrderSpec{}, ctx);
        }
      }
      return node;
    }

    default: {
      for (auto& ch : node->children) {
        if (ch != nullptr) {
          ch = RewriteRecursive(std::move(ch), OrderSpec{}, ctx);
        }
      }
      return node;
    }
  }
}

}  // namespace

std::unique_ptr<LogicalPlanNode> RewriteLargeInListsInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx) {
  if (plan == nullptr || !ctx.config.toggles.enable_hashjoin ||
      ctx.config.large_in_hash_join_threshold < 2) {
    return plan;
  }

  return RewriteRecursive(std::move(plan), OrderSpec{}, ctx);
}

}  // namespace rocksql
