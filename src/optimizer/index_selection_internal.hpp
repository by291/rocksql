#pragma once

// =============================================================================
// optimizer/index_selection_internal.hpp — Internal Index/INLJ Declarations
// =============================================================================
//
// Private to `src/optimizer/index_selection.cpp` and
// `src/optimizer/inlj_selection.cpp`. Shares predicate extraction helpers and
// INLJ candidate snapshot / CBO selection entry points across the two TUs.
// =============================================================================

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr.hpp"
#include "catalog/catalog.hpp"
#include "optimizer/optimizer.hpp"
#include "planner/logical_plan.hpp"

namespace rocksql::index_selection_detail {

[[nodiscard]] inline bool IsRangeOrEqOp(BinaryOp op) noexcept {
  return op == BinaryOp::EQ || op == BinaryOp::LT || op == BinaryOp::LTE ||
         op == BinaryOp::GT || op == BinaryOp::GTE;
}

struct ExtractedPredicate {
  uint32_t table_col_idx = 0;
  bool is_prefix_like = false;
  BinaryOp op = BinaryOp::EQ;
  std::unique_ptr<BoundExpr> bound_expr;
  std::optional<std::unique_ptr<BoundExpr>> like_upper_expr;
  bool exact_consumable = true;
};

[[nodiscard]] std::optional<ExtractedPredicate> TryExtractColPredicate(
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

// Lightweight snapshot of an eligible inner base-table subtree (`LogicalGet`
// wrapped by zero or more non-volatile, fault-free `LogicalFilter`s) captured
// BEFORE Pass 5 transforms the inner side into a standalone `LogicalIndexScan`.
struct InljInnerSnapshot {
  std::shared_ptr<const TableCatalogEntry> table;
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;
  std::vector<uint32_t> projected_col_indices;
  std::vector<ColumnSchema> schema;
  std::vector<std::unique_ptr<BoundExpr>> local_conjuncts;
};

[[nodiscard]] std::optional<InljInnerSnapshot> TrySnapshotInljInner(
    const LogicalPlanNode& node);

// Compares the CBO cost of `join_owner` (already index-selected on both sides)
// against eligible INLJ orientations using pre-Pass-5 inner snapshots, and
// returns a `LogicalIndexNestedLoopJoin` when INLJ wins (or `nullptr` if the
// baseline join should be kept).
[[nodiscard]] std::unique_ptr<LogicalPlanNode> TrySelectInljForJoin(
    LogicalJoin& join_owner, const std::optional<InljInnerSnapshot>& left_snap,
    const std::optional<InljInnerSnapshot>& right_snap,
    const ankerl::unordered_dense::set<ColumnBinding>* parent_needed_bindings,
    bool preserve_all_columns, bool is_semi_anti_mark,
    const OptimizerContext& ctx);

}  // namespace rocksql::index_selection_detail
