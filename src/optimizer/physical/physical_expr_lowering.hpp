#pragma once

// =============================================================================
// optimizer/physical/physical_expr_lowering.hpp — BoundExpr -> PhysicalExpr Lowering
// =============================================================================
//
// Single authoritative lowering boundary translating logical `BoundExpr` trees
// and bound operator specifications (`BoundAggExpr`, `BoundWindowExpr`,
// `BoundOrderByItem`, `BoundCheckConstraint`, `BoundUpdateAssignment`,
// `BoundOnConflict`, `IndexScanSpec`, `FkCascadeExprMap`) into binder-free,
// slot-indexed `PhysicalExpr` / `Physical*Spec` instances.
//
// Immutability & Subquery Safety Invariant:
//   - All lowering entry points accept `const BoundExpr&` / `const Bound*` and
//     NEVER mutate input `LogicalPlanNode` or `BoundSelect` trees in place.
//   - For correlated `BoundSubqueryExpr`, `LowerBoundExprToPhysical` deep-clones
//     `sub.subquery` locally, stamps depth-matched outer slots via
//     `ResolveSubqueryOuterSlots`, compiles it into an immutable
//     `PhysicalPlanNode`, assigns a fresh `PhysicalSubqueryExpr::subquery_id`,
//     and immediately discards the cloned `BoundSelect`.
// =============================================================================

#include <memory>
#include <optional>
#include <vector>

#include "binder/bound_expr.hpp"
#include "binder/bound_stmt.hpp"
#include "common/base/status.hpp"
#include "optimizer/logical_plan.hpp"
#include "optimizer/physical/physical_lowering_helpers.hpp"
#include "plan/physical_expr.hpp"

namespace rocksql {

// Lowers a standalone subquery-free, outer-ref-free `BoundExpr` whose column
// references (if any) already carry resolved physical `col_idx` slots.
// Rejects `SUBQUERY`, `OUTER_COLUMN_REF`, `AGGREGATE`, `GROUPING_FUNC`, and
// `WINDOW` with `Status::Error`.
// Used by `optimizer/constant_folding.cpp`, `ddl/alter_table_executor.cpp`,
// and `LowerFkCascadeExprMap`.
[[nodiscard]] Result<std::unique_ptr<PhysicalExpr>>
LowerSimpleBoundExprToPhysical(const BoundExpr& expr);

// Lowers an arbitrary executable `BoundExpr` using `input_slots` for local
// `ColumnBinding -> col_idx` resolution and `lctx` for enclosing
// `outer_slot_stack` frames and eager subquery compilation.
// Returns `nullptr` (with `Status::Ok`) when `expr == nullptr`.
[[nodiscard]] Result<std::unique_ptr<PhysicalExpr>> LowerBoundExprToPhysical(
    const BoundExpr* expr, const planner_detail::SlotMap& input_slots,
    const planner_detail::LowerContext& lctx);

// Lowers a list of `BoundExpr` trees using `input_slots` and `lctx`.
[[nodiscard]] Result<std::vector<std::unique_ptr<PhysicalExpr>>>
LowerBoundExprListToPhysical(const std::vector<std::unique_ptr<BoundExpr>>& src,
                             const planner_detail::SlotMap& input_slots,
                             const planner_detail::LowerContext& lctx);

// Lowers a single `BoundAggExpr` into a standalone `PhysicalAggSpec`.
[[nodiscard]] Result<PhysicalAggSpec> LowerAggSpec(
    const BoundAggExpr& agg, const planner_detail::SlotMap& input_slots,
    const planner_detail::LowerContext& lctx);

// Lowers a list of `BoundAggExpr` nodes into `std::vector<PhysicalAggSpec>`.
[[nodiscard]] Result<std::vector<PhysicalAggSpec>> LowerAggSpecList(
    const std::vector<std::unique_ptr<BoundAggExpr>>& src,
    const planner_detail::SlotMap& input_slots,
    const planner_detail::LowerContext& lctx);

// Lowers a single `BoundWindowExpr` into a standalone `PhysicalWindowSpec`,
// intentionally dropping redundant per-window `partition_by` and `order_by`
// (which live solely on `PhysicalWindowNode`).
[[nodiscard]] Result<PhysicalWindowSpec> LowerWindowSpec(
    const BoundWindowExpr& win, const planner_detail::SlotMap& input_slots,
    const planner_detail::LowerContext& lctx);

// Lowers a list of `BoundWindowExpr` nodes into
// `std::vector<PhysicalWindowSpec>`.
[[nodiscard]] Result<std::vector<PhysicalWindowSpec>> LowerWindowSpecList(
    const std::vector<std::unique_ptr<BoundWindowExpr>>& src,
    const planner_detail::SlotMap& input_slots,
    const planner_detail::LowerContext& lctx);

// Lowers a list of `BoundOrderByItem` entries into `PhysicalOrderByItem`s.
[[nodiscard]] Result<std::vector<PhysicalOrderByItem>> LowerOrderByItems(
    const std::vector<BoundOrderByItem>& src,
    const planner_detail::SlotMap& input_slots,
    const planner_detail::LowerContext& lctx);

// Lowers a list of table `BoundCheckConstraint` entries against `input_slots`.
[[nodiscard]] Result<std::vector<PhysicalCheckConstraint>>
LowerCheckConstraints(const std::vector<BoundCheckConstraint>& src,
                      const planner_detail::SlotMap& input_slots,
                      const planner_detail::LowerContext& lctx);

[[nodiscard]] Result<std::vector<CompiledGeneratedCol>> LowerGeneratedCols(
    const std::vector<BoundGeneratedCol>& src,
    const planner_detail::SlotMap& input_slots,
    const planner_detail::LowerContext& lctx);

// Lowers a single `BoundInlineIndex` whose column references already hold
// resolved physical `col_idx` slots (`0..user_cols-1`).
[[nodiscard]] Result<CompiledInlineIndex> LowerSimpleInlineIndex(
    const BoundInlineIndex& src);

// Lowers a list of `BoundInlineIndex` entries using `LowerSimpleInlineIndex`.
[[nodiscard]] Result<std::vector<CompiledInlineIndex>> LowerSimpleInlineIndexes(
    const std::vector<BoundInlineIndex>& src);

// Lowers a list of `BoundInlineIndex` entries using `input_slots` and `lctx`.
[[nodiscard]] Result<std::vector<CompiledInlineIndex>> LowerInlineIndexes(
    const std::vector<BoundInlineIndex>& src,
    const planner_detail::SlotMap& input_slots,
    const planner_detail::LowerContext& lctx);

// Lowers a list of `BoundUpdateAssignment` entries using `input_slots`.
[[nodiscard]] Result<std::vector<PhysicalUpdateAssignment>>
LowerUpdateAssignments(const std::vector<BoundUpdateAssignment>& src,
                       const planner_detail::SlotMap& input_slots,
                       const planner_detail::LowerContext& lctx);

// Lowers an optional `BoundOnConflict` clause using `combined_slots`
// (`[0 .. user_cols - 1]` for existing row + `[user_cols .. 2*user_cols - 1]`
// for `EXCLUDED`).
[[nodiscard]] Result<std::optional<PhysicalOnConflict>> LowerOnConflict(
    const std::optional<BoundOnConflict>& src,
    const planner_detail::SlotMap& combined_slots,
    const planner_detail::LowerContext& lctx);

// Lowers a logical `IndexScanSpec` (`BoundExpr` bounds) into a
// `PhysicalIndexScanSpec` (`PhysicalExpr` bounds) using `input_slots`
// (empty for standalone index scans; outer-side `SlotMap` for INLJ).
[[nodiscard]] Result<PhysicalIndexScanSpec> LowerIndexScanSpec(
    const IndexScanSpec& spec, const planner_detail::SlotMap& input_slots,
    const planner_detail::LowerContext& lctx);

// Lowers pre-bound child-table FK referential-action expressions
// (`FkCascadeExprMap`) into binder-free `PhysicalFkCascadeExprMap` consumed by
// `FkEnforcer`.
[[nodiscard]] Result<PhysicalFkCascadeExprMap> LowerFkCascadeExprMap(
    const FkCascadeExprMap& src);

}  // namespace rocksql
