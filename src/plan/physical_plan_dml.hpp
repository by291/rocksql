#pragma once

// =============================================================================
// plan/physical_plan_dml.hpp — Physical DML & Row-Locking Plan Nodes
// =============================================================================
//
// Declares write-side and row-locking physical plan nodes:
//   - `PhysicalLockRowsNode` (`SELECT ... FOR UPDATE / FOR SHARE`)
//   - `PhysicalInsertNode` (including `ON CONFLICT`)
//   - `PhysicalUpdateNode`
//   - `PhysicalDeleteNode`
//
// Depends strictly on `catalog_types.hpp`, `physical_expr.hpp`,
// `physical_plan_base.hpp`, and `plan_types.hpp`.
// =============================================================================

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "plan/physical_expr.hpp"
#include "plan/physical_plan_base.hpp"
#include "plan/plan_types.hpp"

namespace rocksql {

// Row-level locking physical operator (`SELECT ... FOR UPDATE / FOR SHARE`)
// with single-base-table `READ COMMITTED` EPQ refresh metadata and 1-row-per-push
// streaming mode under `LIMIT`.
struct PhysicalLockRowsNode : PhysicalPlanNode {
  std::vector<RowLockPlanTarget> targets;
  bool single_base_table_epq = false;
  std::vector<std::pair<uint32_t, uint32_t>> epq_base_col_map;
  std::unique_ptr<PhysicalExpr> epq_filter_predicate;
  bool single_row_streaming = false;

  PhysicalLockRowsNode(std::vector<RowLockPlanTarget> lock_targets,
                       bool single_epq,
                       std::vector<std::pair<uint32_t, uint32_t>> epq_cols,
                       std::unique_ptr<PhysicalExpr> epq_pred,
                       bool streaming_for_limit,
                       std::unique_ptr<PhysicalPlanNode> child)
      : PhysicalPlanNode(PhysicalPlanKind::LOCK_ROWS, child->schema),
        targets(std::move(lock_targets)),
        single_base_table_epq(single_epq),
        epq_base_col_map(std::move(epq_cols)),
        epq_filter_predicate(std::move(epq_pred)),
        single_row_streaming(streaming_for_limit) {
    children.push_back(std::move(child));
  }
};

// Table insertion sink enforcing NOT NULL / PK / unique constraints and
// buffering writes + secondary index entries into the active `Transaction`.
struct PhysicalInsertNode : PhysicalPlanNode {
  std::shared_ptr<const TableCatalogEntry> table;
  std::vector<uint32_t> column_indices;

  bool has_returning = false;
  std::optional<PhysicalOnConflict> on_conflict;
  std::vector<PhysicalCheckConstraint> check_constraints;
  std::vector<CompiledGeneratedCol> generated_cols;
  std::vector<CompiledInlineIndex> inline_indexes;
  std::shared_ptr<const PhysicalFkCascadeExprMap> fk_cascade_exprs;

  PhysicalInsertNode(
      std::shared_ptr<const TableCatalogEntry> tbl,
      std::vector<uint32_t> col_indices,
      std::unique_ptr<PhysicalPlanNode> child, bool returning_flag = false,
      std::vector<ColumnSchema> out_schema = {},
      std::optional<PhysicalOnConflict> conflict_clause = std::nullopt,
      std::vector<PhysicalCheckConstraint> checks = {},
      std::shared_ptr<const PhysicalFkCascadeExprMap> fk_cascades = nullptr,
      std::vector<CompiledGeneratedCol> gen_cols = {},
      std::vector<CompiledInlineIndex> inline_idxs = {})
      : PhysicalPlanNode(PhysicalPlanKind::INSERT, std::move(out_schema)),
        table(std::move(tbl)),
        column_indices(std::move(col_indices)),
        has_returning(returning_flag),
        on_conflict(std::move(conflict_clause)),
        check_constraints(std::move(checks)),
        generated_cols(std::move(gen_cols)),
        inline_indexes(std::move(inline_idxs)),
        fk_cascade_exprs(std::move(fk_cascades)) {
    children.push_back(std::move(child));
  }
};

// Table update sink evaluating `assignments` over target (and optional `FROM`)
// child rows and atomically maintaining PK + secondary/unique index entries.
// When `has_returning == true`, acts as a pipeline breaker emitting updated
// target user-visible columns (plus any joined `FROM` columns listed in
// `extra_returning_col_slots`) to an enclosing `PhysicalProjectionNode`.
struct PhysicalUpdateNode : PhysicalPlanNode {
  std::shared_ptr<const TableCatalogEntry> table;
  std::vector<PhysicalUpdateAssignment> assignments;
  std::unique_ptr<PhysicalExpr> where_predicate;
  bool has_returning = false;
  bool has_from_clause = false;
  std::vector<uint32_t> target_col_slots;
  std::vector<uint32_t> extra_returning_col_slots;
  std::vector<PhysicalCheckConstraint> check_constraints;
  std::vector<CompiledGeneratedCol> generated_cols;
  std::vector<CompiledInlineIndex> inline_indexes;
  std::shared_ptr<const PhysicalFkCascadeExprMap> fk_cascade_exprs;
  // Per-table-column skip-detoast mask matching the mask stamped on the target
  // table scan (`size() == table->columns.size()` or empty). When non-zero for
  // an unmodified column `c`, `PhysicalUpdate` preserves `old_raw_row`'s cell
  // verbatim and validates `NOT NULL` against `old_raw_row` instead of the
  // scan's placeholder `NULL`.
  std::vector<uint8_t> skip_detoast_columns;
  // Physical slot in the input `DataChunk` carrying the concrete child
  // partition's `table_id` (`INT4`) when `table->IsPartitionedParent()`, or
  // `UINT32_MAX` for non-partitioned / single-child tables.
  uint32_t partition_id_col_slot = UINT32_MAX;

  PhysicalUpdateNode(
      std::shared_ptr<const TableCatalogEntry> tbl,
      std::vector<PhysicalUpdateAssignment> assigns,
      std::unique_ptr<PhysicalPlanNode> child,
      std::unique_ptr<PhysicalExpr> where_pred = nullptr,
      bool returning_flag = false, std::vector<ColumnSchema> out_schema = {},
      bool from_clause_flag = false, std::vector<uint32_t> target_slots = {},
      std::vector<uint32_t> extra_ret_slots = {},
      std::vector<PhysicalCheckConstraint> checks = {},
      std::shared_ptr<const PhysicalFkCascadeExprMap> fk_cascades = nullptr,
      std::vector<CompiledGeneratedCol> gen_cols = {},
      std::vector<CompiledInlineIndex> inline_idxs = {})
      : PhysicalPlanNode(PhysicalPlanKind::UPDATE, std::move(out_schema)),
        table(std::move(tbl)),
        assignments(std::move(assigns)),
        where_predicate(std::move(where_pred)),
        has_returning(returning_flag),
        has_from_clause(from_clause_flag),
        target_col_slots(std::move(target_slots)),
        extra_returning_col_slots(std::move(extra_ret_slots)),
        check_constraints(std::move(checks)),
        generated_cols(std::move(gen_cols)),
        inline_indexes(std::move(inline_idxs)),
        fk_cascade_exprs(std::move(fk_cascades)) {
    children.push_back(std::move(child));
  }
};

// Table deletion sink removing PK + all secondary/unique index entries for
// every target row emitted upstream (with optional `USING` join).
// When `has_returning == true`, acts as a pipeline breaker emitting deleted
// target user-visible columns (plus any joined `USING` columns listed in
// `extra_returning_col_slots`) to an enclosing `PhysicalProjectionNode`.
struct PhysicalDeleteNode : PhysicalPlanNode {
  std::shared_ptr<const TableCatalogEntry> table;
  std::unique_ptr<PhysicalExpr> where_predicate;
  bool has_returning = false;
  bool has_from_clause = false;
  std::vector<uint32_t> target_col_slots;
  std::vector<uint32_t> extra_returning_col_slots;
  std::vector<CompiledInlineIndex> inline_indexes;
  std::shared_ptr<const PhysicalFkCascadeExprMap> fk_cascade_exprs;
  // Physical slot in the input `DataChunk` carrying the concrete child
  // partition's `table_id` (`INT4`) when `table->IsPartitionedParent()`, or
  // `UINT32_MAX` for non-partitioned / single-child tables.
  uint32_t partition_id_col_slot = UINT32_MAX;

  PhysicalDeleteNode(
      std::shared_ptr<const TableCatalogEntry> tbl,
      std::unique_ptr<PhysicalPlanNode> child,
      std::unique_ptr<PhysicalExpr> where_pred = nullptr,
      bool returning_flag = false, std::vector<ColumnSchema> out_schema = {},
      bool from_clause_flag = false, std::vector<uint32_t> target_slots = {},
      std::vector<uint32_t> extra_ret_slots = {},
      std::shared_ptr<const PhysicalFkCascadeExprMap> fk_cascades = nullptr,
      std::vector<CompiledInlineIndex> inline_idxs = {})
      : PhysicalPlanNode(PhysicalPlanKind::DELETE, std::move(out_schema)),
        table(std::move(tbl)),
        where_predicate(std::move(where_pred)),
        has_returning(returning_flag),
        has_from_clause(from_clause_flag),
        target_col_slots(std::move(target_slots)),
        extra_returning_col_slots(std::move(extra_ret_slots)),
        inline_indexes(std::move(inline_idxs)),
        fk_cascade_exprs(std::move(fk_cascades)) {
    children.push_back(std::move(child));
  }
};

}  // namespace rocksql
