// =============================================================================
// optimizer/physical/physical_dml_lowering.cpp — Row Locking & DML Lowering
// =============================================================================
//
// Lowers `LogicalLockRows` (with EPQ column maps and base-row predicates),
// `LogicalInsert`, `LogicalUpdate`, and `LogicalDelete` (including RETURNING
// projection slots and pre-lowered FK check expressions) into physical plans.
// =============================================================================

#include "optimizer/physical/physical_optimizer_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/physical_properties.hpp"
#include "optimizer/physical/physical_expr_lowering.hpp"
#include "optimizer/physical/physical_lowering_helpers.hpp"
#include "optimizer/planner_internal.hpp"
#include "plan/physical_expr.hpp"

namespace rocksql::physical_opt_detail {

using planner_detail::AnnotateNodeCost;
using planner_detail::BuildSlotMap;
using planner_detail::LookupLogicalProps;
using planner_detail::LowerContext;
using planner_detail::SlotMap;

Result<LoweredPlan> LowerLockRowsNode(
    const LogicalLockRows& lr, const OrderSpec& required_order,
    std::optional<double> enclosing_limit_rows, const LowerContext& lctx) {
  std::unique_ptr<PhysicalPlanNode> phys;
  PhysicalProperties out_props;
  LowerContext lock_child_lctx = lctx;
  lock_child_lctx.force_row_store = true;
  auto child = LowerSingleChild(lr, "LogicalLockRows", required_order,
                                enclosing_limit_rows, lock_child_lctx);
  if (!child.ok()) {
    return child.status();
  }

  const auto& child_bindings = lr.children[0]->bindings;
  auto child_slots_res = BuildSlotMap(child_bindings, "LogicalLockRows");
  if (!child_slots_res.ok()) {
    return child_slots_res.status();
  }
  const SlotMap& child_slots = child_slots_res.value();

  // Resolve each target table's PK / `_rowid` bindings into physical
  // positions inside the child's output chunk.
  std::vector<RowLockPlanTarget> phys_targets;
  phys_targets.reserve(lr.logical_targets.size());
  for (const LogicalRowLockTarget& lt : lr.logical_targets) {
    RowLockPlanTarget pt;
    pt.table = lt.table;
    pt.mode = lt.mode;
    pt.wait_policy = lt.wait_policy;
    pt.pk_col_positions.reserve(lt.pk_col_bindings.size());
    for (const ColumnBinding& pk_b : lt.pk_col_bindings) {
      const auto it = child_slots.find(pk_b);
      if (it == child_slots.end()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Planner::CreatePhysicalPlan: unresolved LockRows PK "
            "ColumnBinding (" +
                std::to_string(pk_b.table_index) + ", " +
                std::to_string(pk_b.column_index) + ")");
      }
      pt.pk_col_positions.push_back(it->second);
    }
    phys_targets.push_back(std::move(pt));
  }

  // Derive `epq_base_col_map` directly from surviving child bindings
  // belonging to `lr.epq_base_table_index`, mapping each surviving child
  // slot back to its full base-table column index.
  std::vector<std::pair<uint32_t, uint32_t>> epq_base_col_map;
  if (lr.single_base_table_epq &&
      lr.epq_base_table_index != ColumnBinding::kInvalidTableIndex) {
    for (uint32_t i = 0; i < static_cast<uint32_t>(child_bindings.size());
         ++i) {
      if (child_bindings[i].table_index == lr.epq_base_table_index) {
        epq_base_col_map.emplace_back(i, child_bindings[i].column_index);
      }
    }
  }

  // Lower `epq_filter_predicate` against the full base-table layout
  // (`{epq_base_table_index, c} -> c`) because EPQ re-evaluates the filter
  // on a complete re-fetched base-table row.
  std::unique_ptr<PhysicalExpr> epq_pred;
  if (lr.epq_filter_predicate != nullptr) {
    SlotMap full_table_slots;
    if (lr.epq_base_table_index != ColumnBinding::kInvalidTableIndex &&
        !lr.logical_targets.empty() && lr.logical_targets[0].table != nullptr) {
      const size_t ncols = lr.logical_targets[0].table->columns.size();
      full_table_slots.reserve(ncols);
      for (uint32_t c = 0; c < static_cast<uint32_t>(ncols); ++c) {
        full_table_slots.emplace(ColumnBinding{lr.epq_base_table_index, c}, c);
      }
    }
    auto epq_res = LowerBoundExprToPhysical(lr.epq_filter_predicate.get(),
                                            full_table_slots, lctx);
    if (!epq_res.ok()) {
      return epq_res.status();
    }
    epq_pred = std::move(epq_res).value();
  }

  out_props = std::move(child.value().props);
  phys = std::make_unique<PhysicalLockRowsNode>(
      std::move(phys_targets), lr.single_base_table_epq,
      std::move(epq_base_col_map), std::move(epq_pred), lr.single_row_streaming,
      std::move(child.value().node));
  AnnotateNodeCost(phys.get(), lctx, LookupLogicalProps(lr, lctx));
  return LoweredPlan{std::move(phys), std::move(out_props)};
}

Result<LoweredPlan> LowerInsertNode(const LogicalInsert& ins,
                                    const LowerContext& lctx) {
  std::unique_ptr<PhysicalPlanNode> phys;
  PhysicalProperties out_props;
  auto child =
      LowerSingleChild(ins, "LogicalInsert", OrderSpec{}, std::nullopt, lctx);
  if (!child.ok()) {
    return child.status();
  }

  SlotMap conflict_slots;
  if (ins.on_conflict.has_value() &&
      ins.on_conflict->action == OnConflictAction::DO_UPDATE &&
      ins.table != nullptr) {
    // Lower `DO UPDATE SET` and `WHERE` expressions against a combined
    // `2 * user_col_count` slot layout:
    //   - `[0 .. user_cols - 1]`: existing target row (`ins.table_index`)
    //   - `[user_cols .. 2 * user_cols - 1]`: proposed `EXCLUDED` row
    const size_t total = ins.table->columns.size();
    const uint32_t user_cols = (ins.table->has_hidden_rowid && total > 0)
                                   ? static_cast<uint32_t>(total - 1)
                                   : static_cast<uint32_t>(total);

    conflict_slots.reserve(static_cast<size_t>(user_cols) * 2);
    for (uint32_t c = 0; c < user_cols; ++c) {
      conflict_slots.emplace(ColumnBinding{ins.table_index, c}, c);
      conflict_slots.emplace(
          ColumnBinding{ins.on_conflict->excluded_table_index, c},
          user_cols + c);
    }
  }
  auto phys_conflict_res =
      LowerOnConflict(ins.on_conflict, conflict_slots, lctx);
  if (!phys_conflict_res.ok()) {
    return phys_conflict_res.status();
  }

  std::vector<PhysicalCheckConstraint> phys_checks;
  std::vector<CompiledGeneratedCol> phys_gen_cols;
  std::vector<CompiledInlineIndex> phys_inline_idxs;
  if ((!ins.check_constraints.empty() || !ins.generated_cols.empty() ||
       !ins.inline_indexes.empty()) &&
      ins.table != nullptr) {
    const size_t total = ins.table->columns.size();
    const uint32_t user_cols = static_cast<uint32_t>(
        (ins.table->has_hidden_rowid && total > 0) ? (total - 1) : total);
    SlotMap row_slots;
    row_slots.reserve(user_cols);
    for (uint32_t c = 0; c < user_cols; ++c) {
      row_slots.emplace(ColumnBinding{ins.table_index, c}, c);
    }
    if (!ins.check_constraints.empty()) {
      auto checks_res =
          LowerCheckConstraints(ins.check_constraints, row_slots, lctx);
      if (!checks_res.ok()) {
        return checks_res.status();
      }
      phys_checks = std::move(checks_res).value();
    }
    if (!ins.generated_cols.empty()) {
      auto gen_res = LowerGeneratedCols(ins.generated_cols, row_slots, lctx);
      if (!gen_res.ok()) {
        return gen_res.status();
      }
      phys_gen_cols = std::move(gen_res).value();
    }
    if (!ins.inline_indexes.empty()) {
      auto idx_res = LowerInlineIndexes(ins.inline_indexes, row_slots, lctx);
      if (!idx_res.ok()) {
        return idx_res.status();
      }
      phys_inline_idxs = std::move(idx_res).value();
    }
  }

  std::shared_ptr<const PhysicalFkCascadeExprMap> phys_fk_exprs;
  if (ins.fk_cascade_exprs != nullptr) {
    auto fk_res = LowerFkCascadeExprMap(*ins.fk_cascade_exprs);
    if (!fk_res.ok()) {
      return fk_res.status();
    }
    phys_fk_exprs = std::make_shared<const PhysicalFkCascadeExprMap>(
        std::move(fk_res).value());
  }

  phys = std::make_unique<PhysicalInsertNode>(
      ins.table, ins.column_indices, std::move(child.value().node),
      ins.has_returning, ins.schema, std::move(phys_conflict_res).value(),
      std::move(phys_checks), std::move(phys_fk_exprs),
      std::move(phys_gen_cols), std::move(phys_inline_idxs));
  AnnotateNodeCost(phys.get(), lctx, LookupLogicalProps(ins, lctx));
  return LoweredPlan{std::move(phys), std::move(out_props)};
}

Result<LoweredPlan> LowerUpdateNode(const LogicalUpdate& upd,
                                    const LowerContext& lctx) {
  std::unique_ptr<PhysicalPlanNode> phys;
  PhysicalProperties out_props;
  LowerContext dml_child_lctx = lctx;
  dml_child_lctx.force_row_store = true;
  auto child = LowerSingleChild(upd, "LogicalUpdate", OrderSpec{}, std::nullopt,
                                dml_child_lctx);
  if (!child.ok()) {
    return child.status();
  }

  auto slots_res = BuildSlotMap(upd.children[0]->bindings, "LogicalUpdate");
  if (!slots_res.ok()) {
    return slots_res.status();
  }
  const SlotMap& slots = slots_res.value();

  // Resolve every target table column's physical slot in `child` so
  // `JoinOrder` may reorder `target` to either side of a `FROM` join.
  std::vector<uint32_t> target_col_slots;
  std::vector<uint32_t> extra_returning_col_slots;
  if (upd.has_from_clause && upd.table != nullptr) {
    const size_t total = upd.table->columns.size();
    target_col_slots.reserve(total);
    for (uint32_t c = 0; c < static_cast<uint32_t>(total); ++c) {
      const auto it = slots.find(ColumnBinding{upd.table_index, c});
      if (it == slots.end()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Planner: LogicalUpdate missing target column binding in "
            "FROM child");
      }
      target_col_slots.push_back(it->second);
    }

    if (upd.has_returning) {
      const size_t user_cols =
          (upd.table->has_hidden_rowid && total > 0) ? (total - 1) : total;
      for (size_t i = user_cols; i < upd.bindings.size(); ++i) {
        const auto it = slots.find(upd.bindings[i]);
        if (it == slots.end()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Planner: LogicalUpdate missing FROM RETURNING binding in "
              "child");
        }
        extra_returning_col_slots.push_back(it->second);
      }
    }
  }

  auto assigns_res = LowerUpdateAssignments(upd.assignments, slots, lctx);
  if (!assigns_res.ok()) {
    return assigns_res.status();
  }

  auto where_pred_res =
      LowerBoundExprToPhysical(upd.where_predicate.get(), slots, lctx);
  if (!where_pred_res.ok()) {
    return where_pred_res.status();
  }

  std::vector<PhysicalCheckConstraint> phys_checks;
  std::vector<CompiledGeneratedCol> phys_gen_cols;
  std::vector<CompiledInlineIndex> phys_inline_idxs;
  if ((!upd.check_constraints.empty() || !upd.generated_cols.empty() ||
       !upd.inline_indexes.empty()) &&
      upd.table != nullptr) {
    const size_t total = upd.table->columns.size();
    const uint32_t user_cols = static_cast<uint32_t>(
        (upd.table->has_hidden_rowid && total > 0) ? (total - 1) : total);
    SlotMap row_slots;
    row_slots.reserve(user_cols);
    for (uint32_t c = 0; c < user_cols; ++c) {
      row_slots.emplace(ColumnBinding{upd.table_index, c}, c);
    }
    if (!upd.check_constraints.empty()) {
      auto checks_res =
          LowerCheckConstraints(upd.check_constraints, row_slots, lctx);
      if (!checks_res.ok()) {
        return checks_res.status();
      }
      phys_checks = std::move(checks_res).value();
    }
    if (!upd.generated_cols.empty()) {
      auto gen_res = LowerGeneratedCols(upd.generated_cols, row_slots, lctx);
      if (!gen_res.ok()) {
        return gen_res.status();
      }
      phys_gen_cols = std::move(gen_res).value();
    }
    if (!upd.inline_indexes.empty()) {
      auto idx_res = LowerInlineIndexes(upd.inline_indexes, row_slots, lctx);
      if (!idx_res.ok()) {
        return idx_res.status();
      }
      phys_inline_idxs = std::move(idx_res).value();
    }
  }

  std::shared_ptr<const PhysicalFkCascadeExprMap> phys_fk_exprs;
  if (upd.fk_cascade_exprs != nullptr) {
    auto fk_res = LowerFkCascadeExprMap(*upd.fk_cascade_exprs);
    if (!fk_res.ok()) {
      return fk_res.status();
    }
    phys_fk_exprs = std::make_shared<const PhysicalFkCascadeExprMap>(
        std::move(fk_res).value());
  }

  phys = std::make_unique<PhysicalUpdateNode>(
      upd.table, std::move(assigns_res).value(), std::move(child.value().node),
      std::move(where_pred_res).value(), upd.has_returning, upd.schema,
      upd.has_from_clause, std::move(target_col_slots),
      std::move(extra_returning_col_slots), std::move(phys_checks),
      std::move(phys_fk_exprs), std::move(phys_gen_cols),
      std::move(phys_inline_idxs));
  AnnotateNodeCost(phys.get(), lctx, LookupLogicalProps(upd, lctx));
  return LoweredPlan{std::move(phys), std::move(out_props)};
}

Result<LoweredPlan> LowerDeleteNode(const LogicalDelete& del,
                                    const LowerContext& lctx) {
  std::unique_ptr<PhysicalPlanNode> phys;
  PhysicalProperties out_props;
  LowerContext dml_child_lctx = lctx;
  dml_child_lctx.force_row_store = true;
  auto child = LowerSingleChild(del, "LogicalDelete", OrderSpec{}, std::nullopt,
                                dml_child_lctx);
  if (!child.ok()) {
    return child.status();
  }

  auto slots_res = BuildSlotMap(del.children[0]->bindings, "LogicalDelete");
  if (!slots_res.ok()) {
    return slots_res.status();
  }
  const SlotMap& slots = slots_res.value();

  std::vector<uint32_t> target_col_slots;
  std::vector<uint32_t> extra_returning_col_slots;
  if (del.has_from_clause && del.table != nullptr) {
    const size_t total = del.table->columns.size();
    target_col_slots.reserve(total);
    for (uint32_t c = 0; c < static_cast<uint32_t>(total); ++c) {
      const auto it = slots.find(ColumnBinding{del.table_index, c});
      if (it == slots.end()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Planner: LogicalDelete missing target column binding in "
            "USING child");
      }
      target_col_slots.push_back(it->second);
    }

    if (del.has_returning) {
      const size_t user_cols =
          (del.table->has_hidden_rowid && total > 0) ? (total - 1) : total;
      for (size_t i = user_cols; i < del.bindings.size(); ++i) {
        const auto it = slots.find(del.bindings[i]);
        if (it == slots.end()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Planner: LogicalDelete missing USING RETURNING binding in "
              "child");
        }
        extra_returning_col_slots.push_back(it->second);
      }
    }
  } else if (!del.has_from_clause && del.table != nullptr) {
    // Single-table `DELETE` may receive a column-pruned
    // child chunk. Map each table column `c` to its physical slot in
    // `child`, or `UINT32_MAX` when pruned out by `PruneColumnsInPlan`.
    const size_t total = del.table->columns.size();
    target_col_slots.reserve(total);
    for (uint32_t c = 0; c < static_cast<uint32_t>(total); ++c) {
      const auto it = slots.find(ColumnBinding{del.table_index, c});
      target_col_slots.push_back(it != slots.end() ? it->second : UINT32_MAX);
    }
  }

  // Critical EPQ Invariant: `PhysicalDelete`'s `where_predicate_` is ONLY
  // evaluated by `CheckPostLockRow()` against a fresh FULL-TABLE-WIDTH row
  // decoded from RocksDB (`[0 .. total - 1]`). Lower against full table
  // slots when `!has_from_clause` so pruned `DELETE` scans still re-check
  // arbitrary `WHERE` columns accurately under `READ COMMITTED` EPQ.
  std::unique_ptr<PhysicalExpr> where_pred;
  if (del.where_predicate != nullptr) {
    if (!del.has_from_clause && del.table != nullptr) {
      SlotMap full_table_slots;
      const size_t total = del.table->columns.size();
      full_table_slots.reserve(total);
      for (uint32_t c = 0; c < static_cast<uint32_t>(total); ++c) {
        full_table_slots.emplace(ColumnBinding{del.table_index, c}, c);
      }
      auto wp_res = LowerBoundExprToPhysical(del.where_predicate.get(),
                                             full_table_slots, lctx);
      if (!wp_res.ok()) {
        return wp_res.status();
      }
      where_pred = std::move(wp_res).value();
    } else {
      auto wp_res =
          LowerBoundExprToPhysical(del.where_predicate.get(), slots, lctx);
      if (!wp_res.ok()) {
        return wp_res.status();
      }
      where_pred = std::move(wp_res).value();
    }
  }

  std::vector<CompiledInlineIndex> phys_inline_idxs;
  if (!del.inline_indexes.empty() && del.table != nullptr) {
    const size_t total = del.table->columns.size();
    const uint32_t user_cols = static_cast<uint32_t>(
        (del.table->has_hidden_rowid && total > 0) ? (total - 1) : total);
    SlotMap row_slots;
    row_slots.reserve(user_cols);
    for (uint32_t c = 0; c < user_cols; ++c) {
      row_slots.emplace(ColumnBinding{del.table_index, c}, c);
    }
    auto idx_res = LowerInlineIndexes(del.inline_indexes, row_slots, lctx);
    if (!idx_res.ok()) {
      return idx_res.status();
    }
    phys_inline_idxs = std::move(idx_res).value();
  }

  std::shared_ptr<const PhysicalFkCascadeExprMap> phys_fk_exprs;
  if (del.fk_cascade_exprs != nullptr) {
    auto fk_res = LowerFkCascadeExprMap(*del.fk_cascade_exprs);
    if (!fk_res.ok()) {
      return fk_res.status();
    }
    phys_fk_exprs = std::make_shared<const PhysicalFkCascadeExprMap>(
        std::move(fk_res).value());
  }

  phys = std::make_unique<PhysicalDeleteNode>(
      del.table, std::move(child.value().node), std::move(where_pred),
      del.has_returning, del.schema, del.has_from_clause,
      std::move(target_col_slots), std::move(extra_returning_col_slots),
      std::move(phys_fk_exprs), std::move(phys_inline_idxs));
  AnnotateNodeCost(phys.get(), lctx, LookupLogicalProps(del, lctx));
  return LoweredPlan{std::move(phys), std::move(out_props)};
}

}  // namespace rocksql::physical_opt_detail
