#pragma once

// =============================================================================
// optimizer/physical/index_selection_internal.hpp — Internal Index/INLJ Declarations
// =============================================================================
//
// Private to `src/optimizer/index_selection.cpp` and
// `src/optimizer/inlj_selection.cpp`. Shares predicate extraction helpers and
// INLJ candidate snapshot / CBO selection entry points across the two TUs.
// =============================================================================

#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr.hpp"
#include "catalog/catalog.hpp"
#include "optimizer/cbo/cost_model.hpp"
#include "optimizer/logical_plan.hpp"
#include "optimizer/optimizer.hpp"

namespace rocksql::index_selection_detail {

[[nodiscard]] inline bool IsRangeOrEqOp(BinaryOp op) noexcept {
  return op == BinaryOp::EQ || op == BinaryOp::LT || op == BinaryOp::LTE ||
         op == BinaryOp::GT || op == BinaryOp::GTE;
}

struct ExtractedPredicate {
  // Plain base-table column index (`UINT32_MAX` when `canonical_lhs != nullptr`
  // represents an expression-key predicate).
  uint32_t table_col_idx = UINT32_MAX;
  std::unique_ptr<BoundExpr> canonical_lhs;
  bool is_prefix_like = false;
  BinaryOp op = BinaryOp::EQ;
  std::unique_ptr<BoundExpr> bound_expr;
  std::optional<std::unique_ptr<BoundExpr>> like_upper_expr;
  bool exact_consumable = true;

  [[nodiscard]] ExtractedPredicate Clone() const {
    ExtractedPredicate copy;
    copy.table_col_idx = table_col_idx;
    if (canonical_lhs != nullptr) {
      copy.canonical_lhs = canonical_lhs->Clone();
    }
    copy.is_prefix_like = is_prefix_like;
    copy.op = op;
    if (bound_expr != nullptr) {
      copy.bound_expr = bound_expr->Clone();
    }
    if (like_upper_expr.has_value() && *like_upper_expr != nullptr) {
      copy.like_upper_expr = (*like_upper_expr)->Clone();
    }
    copy.exact_consumable = exact_consumable;
    return copy;
  }
};

// Extracts a plain-column predicate (`col <op> invariant_bound` or `col LIKE
// 'prefix%'`) for legacy plain-B-Tree callers (`inlj_selection.cpp`).
[[nodiscard]] std::optional<ExtractedPredicate> TryExtractColPredicate(
    const BoundExpr& expr, const LogicalGet& get);

// Generalized extractor matching both plain column refs AND deterministic
// single-table expressions (`CanonicalizeExprForIndexMatch(lhs) <op> bound`).
[[nodiscard]] std::optional<ExtractedPredicate> TryExtractKeyPredicate(
    const BoundExpr& expr, const LogicalGet& get);

struct SingleRangeExtraction {
  IndexScanRange range;
  std::vector<bool> consumed;
  size_t matched_prefix = 0;
  size_t eq_prefix_len = 0;
};

[[nodiscard]] SingleRangeExtraction ExtractSingleRangeForKeyCols(
    const std::vector<uint32_t>& key_cols, bool unique_candidate,
    const std::vector<std::optional<ExtractedPredicate>>& extracted);

// Best single-index candidate (single-range, single-OR multi-range, or 2-OR
// cross-product) discovered for a `Filter(Get)` leaf without mutating the
// logical IR.
struct FilterSingleIndexCandidate {
  IndexScanSpec spec;
  std::unique_ptr<BoundExpr> residual_predicate;
  double est_scan_rows = 0.0;
  double est_cost = 0.0;
  bool is_pk = false;
  bool is_pk_point = false;
};

// Best multi-index (`BITMAP_OR` / `BITMAP_AND`) candidate discovered for a
// `Filter(Get)` leaf without mutating the logical IR.
struct FilterMultiIndexCandidate {
  MultiIndexCombineOp combine_op = MultiIndexCombineOp::BITMAP_OR;
  std::vector<IndexScanSpec> branches;
  std::unique_ptr<BoundExpr> residual_predicate;
  std::unique_ptr<BoundExpr> fallback_predicate;
  double est_cost = 0.0;
};

// Combined read-only candidate evaluation for a `Filter(Get)` leaf consumed by
// `PhysicalOptimizer::LowerGetLeaf`.
struct FilterIndexEvalResult {
  std::optional<FilterSingleIndexCandidate> best_single;
  std::optional<FilterMultiIndexCandidate> best_multi;
  bool has_stats = false;
};

// Pure read-only evaluator that inspects all MVCC-visible indexes on `get`
// against `filter_predicate` and returns the cheapest single-index and
// multi-index candidates without constructing any physical logical nodes.
// When `zero_output_cols` is true (e.g. `COUNT(*)`), parent-needed columns are
// treated as empty so covering-index and zero-column `MultiIndexScan` costing
// match post-pruning execution.
[[nodiscard]] FilterIndexEvalResult EvaluateFilterIndexCandidates(
    const LogicalGet& get, const BoundExpr& filter_predicate,
    bool zero_output_cols, const OptimizerContext& ctx);

// Lightweight snapshot of an eligible inner base-table subtree (`LogicalGet`
// wrapped by zero or more non-volatile, fault-free `LogicalFilter`s).
struct InljInnerSnapshot {
  std::shared_ptr<const TableCatalogEntry> table;
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;
  std::vector<uint32_t> projected_col_indices;
  std::vector<ColumnSchema> schema;
  std::vector<std::unique_ptr<BoundExpr>> local_conjuncts;
};

[[nodiscard]] std::optional<InljInnerSnapshot> TrySnapshotInljInner(
    const LogicalPlanNode& node);

// Read-only candidate output produced by `BuildBestInljCandidate` for a single
// `(outer, inner)` orientation.
struct InljCandidateResult {
  JoinType effective_join_type = JoinType::INNER;
  bool output_outer_first = true;
  IndexScanSpec inner_spec;
  std::unique_ptr<BoundExpr> inner_residual_filter;
  std::unique_ptr<BoundExpr> residual_condition;
  double per_probe_rows = 0.0;
  double estimated_out_rows = 0.0;
  double estimated_cost = 0.0;
};

// Evaluates all MVCC-visible indexes on `inner` against `join_condition` and
// `inner.local_conjuncts` for one `(outer, inner)` orientation, returning the
// cheapest valid INLJ candidate (or `std::nullopt` if no index matches at
// least one outer-dependent key predicate).
[[nodiscard]] std::optional<InljCandidateResult> BuildBestInljCandidate(
    JoinType effective_jt, bool output_outer_first,
    const CostEstimate& outer_est,
    const ankerl::unordered_dense::set<ColumnBinding>& outer_bindings,
    const InljInnerSnapshot& inner, const BoundExpr* join_condition,
    const std::set<uint32_t>& parent_needed_inner_cols,
    const OptimizerContext& ctx,
    std::optional<double> override_out_rows = std::nullopt);

}  // namespace rocksql::index_selection_detail
