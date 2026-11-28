// =============================================================================
// planner/logical_planner.cpp — BoundStatement to LogicalPlanNode Builder
// =============================================================================
//
// Implements `Planner::CreateLogicalPlan`, translating validated bound DML and
// query IR (`BoundInsert`, `BoundUpdate`, `BoundDelete`, `BoundSelect`) into an
// initial unoptimized `LogicalPlanNode` tree before RBO/CBO optimization.
//
// Reading Order:
//   1. Leaf relation builders (`MakeFullTableGet`, `MakeUserTableGet`,
//      `MakeVirtualTableScan`, `BuildFromPlan`).
//   2. Aggregate / `ORDER BY` expression-rebinding helpers
//      (`RewriteAggOutputRefs`, `RewriteExprOnProjection`).
//   3. Focused statement & `SELECT` sub-builders (`BuildUnionPlan`,
//      `BuildValuesPlan`, `BuildAggregateAndHaving`,
//      `ResolveOrderByOnProjection`, `BuildSelectPlan`, `BuildInsertPlan`,
//      `BuildUpdatePlan`, `BuildDeletePlan`).
//   4. Public `Planner::CreateLogicalPlan` dispatch entry point.
// =============================================================================

#include "planner/planner.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "optimizer/optimizer.hpp"
#include "planner/planner_internal.hpp"

namespace rocksql {
namespace {

using planner_detail::CloneAggList;
using planner_detail::CloneOrderByItems;
using planner_detail::CloneUpdateAssignments;

// -----------------------------------------------------------------------------
// 1. Leaf Relation & FROM-Tree Builders
// -----------------------------------------------------------------------------

uint32_t UserColumnCount(const TableCatalogEntry& table) noexcept {
  const size_t total = table.columns.size();
  if (table.has_hidden_rowid && total > 0) {
    return static_cast<uint32_t>(total - 1);
  }
  return static_cast<uint32_t>(total);
}

// Builds an unpruned `LogicalGet` emitting ALL `table->columns.size()` columns
// (including hidden `_rowid` when `table->has_hidden_rowid` is true) for
// `UPDATE` / `DELETE` pipelines.
std::unique_ptr<LogicalGet> MakeFullTableGet(
    const std::shared_ptr<const TableCatalogEntry>& table) {
  const uint32_t total_cols = static_cast<uint32_t>(table->columns.size());
  std::vector<uint32_t> col_indices;
  std::vector<ColumnSchema> scan_schema;
  col_indices.reserve(total_cols);
  scan_schema.reserve(total_cols);

  for (uint32_t i = 0; i < total_cols; ++i) {
    const ColumnDef& col = table->columns[i];
    col_indices.push_back(i);
    scan_schema.push_back(ColumnSchema{col.name, col.type});
  }

  return std::make_unique<LogicalGet>(table, std::move(col_indices),
                                      std::move(scan_schema));
}

// Builds an unpruned `LogicalGet` emitting all user-visible columns `[0 ..
// UserColumnCount - 1]` (matching `Binder` flat `col_offset` assignments).
std::unique_ptr<LogicalGet> MakeUserTableGet(
    const std::shared_ptr<const TableCatalogEntry>& table) {
  const uint32_t user_col_count = UserColumnCount(*table);
  std::vector<uint32_t> col_indices;
  std::vector<ColumnSchema> scan_schema;
  col_indices.reserve(user_col_count);
  scan_schema.reserve(user_col_count);

  for (uint32_t i = 0; i < user_col_count; ++i) {
    const ColumnDef& col = table->columns[i];
    col_indices.push_back(i);
    scan_schema.push_back(ColumnSchema{col.name, col.type});
  }

  return std::make_unique<LogicalGet>(table, std::move(col_indices),
                                      std::move(scan_schema));
}

std::unique_ptr<LogicalVirtualScan> MakeVirtualTableScan(
    const VirtualTable* table) {
  std::vector<uint32_t> col_indices;
  std::vector<ColumnSchema> scan_schema;
  if (table == nullptr) {
    return std::make_unique<LogicalVirtualScan>(
        nullptr, std::string{}, std::move(col_indices), std::move(scan_schema));
  }

  col_indices.reserve(table->columns.size());
  scan_schema.reserve(table->columns.size());

  for (uint32_t i = 0; i < static_cast<uint32_t>(table->columns.size()); ++i) {
    col_indices.push_back(i);
    scan_schema.push_back(ColumnSchema{std::string(table->columns[i].name),
                                       table->columns[i].type});
  }

  return std::make_unique<LogicalVirtualScan>(
      table, std::string(table->name), std::move(col_indices),
      std::move(scan_schema));
}

// Walks the leftmost spine of a `BoundTableRef` tree to recover its base column
// offset in root-FROM coordinates (used to localize right-nested `JOIN ON`
// predicates).
uint32_t MinBaseColOffset(const BoundTableRef& ref) noexcept {
  const BoundTableRef* cur = &ref;
  while (cur != nullptr && cur->kind == BoundTableRefKind::JOIN) {
    cur = static_cast<const BoundJoinRef*>(cur)->left.get();
  }
  if (cur != nullptr && cur->kind == BoundTableRefKind::BASE_TABLE) {
    return static_cast<const BoundBaseTableRef*>(cur)->col_offset;
  }
  if (cur != nullptr && cur->kind == BoundTableRefKind::VIRTUAL_TABLE) {
    return static_cast<const BoundVirtualTableRef*>(cur)->col_offset;
  }
  if (cur != nullptr && cur->kind == BoundTableRefKind::SUBQUERY) {
    return static_cast<const BoundSubqueryTableRef*>(cur)->col_offset;
  }
  if (cur != nullptr && cur->kind == BoundTableRefKind::TABLE_FUNC) {
    return static_cast<const BoundTableFuncRef*>(cur)->col_offset;
  }
  return 0;
}

Result<std::unique_ptr<LogicalPlanNode>> BuildFromPlan(
    const BoundTableRef& ref) {
  if (ref.kind == BoundTableRefKind::BASE_TABLE) {
    const auto& bref = static_cast<const BoundBaseTableRef&>(ref);
    return MakeUserTableGet(bref.table);
  }

  if (ref.kind == BoundTableRefKind::VIRTUAL_TABLE) {
    const auto& vref = static_cast<const BoundVirtualTableRef&>(ref);
    return MakeVirtualTableScan(vref.virtual_table);
  }

  if (ref.kind == BoundTableRefKind::SUBQUERY) {
    const auto& sref = static_cast<const BoundSubqueryTableRef&>(ref);
    if (sref.subquery == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Planner: BoundSubqueryTableRef missing subquery");
    }

    auto child_res = Planner::CreateLogicalPlan(*sref.subquery);
    if (!child_res.ok()) {
      return child_res.status();
    }

    std::unique_ptr<LogicalPlanNode> child = std::move(child_res.value());
    std::vector<ColumnSchema> out_schema = child->schema;
    for (size_t i = 0; i < out_schema.size() && i < sref.col_names.size();
         ++i) {
      out_schema[i].name = sref.col_names[i];
    }

    return std::make_unique<LogicalSubquery>(sref.alias, std::move(out_schema),
                                             std::move(child));
  }

  if (ref.kind == BoundTableRefKind::TABLE_FUNC) {
    const auto& tf = static_cast<const BoundTableFuncRef&>(ref);
    std::vector<ColumnSchema> out_schema{
        ColumnSchema{tf.col_name, tf.col_type},
    };
    return std::make_unique<LogicalTableFunc>(
        tf.func_name, CloneExprList(tf.args), std::move(out_schema));
  }

  // Binary join node: recurse on both children and localize `ON` predicates.
  const auto& jref = static_cast<const BoundJoinRef&>(ref);
  auto left_res = BuildFromPlan(*jref.left);
  if (!left_res.ok()) {
    return left_res.status();
  }
  auto right_res = BuildFromPlan(*jref.right);
  if (!right_res.ok()) {
    return right_res.status();
  }

  std::unique_ptr<BoundExpr> cond =
      jref.condition ? jref.condition->Clone() : nullptr;

  // Binder binds `JOIN ON` column indices in root-FROM coordinates, so any
  // right-nested join subtree (`base_offset > 0`) must normalize its `ON`
  // condition into subtree-local `[0 .. left_w + right_w - 1]` coordinates.
  const uint32_t base_offset = MinBaseColOffset(jref);
  if (cond != nullptr && base_offset > 0) {
    ShiftColumnIndices(cond.get(), -static_cast<int32_t>(base_offset));
  }

  return std::make_unique<LogicalJoin>(jref.join_type, std::move(cond),
                                       std::move(left_res.value()),
                                       std::move(right_res.value()));
}

// -----------------------------------------------------------------------------
// 2. Aggregate & Projection Expression Rebinding Helpers
// -----------------------------------------------------------------------------

std::string InferAggLabel(const BoundAggExpr& agg,
                          const std::vector<ColumnSchema>& child_schema) {
  auto prefix = [&]() -> const char* {
    switch (agg.func) {
      case AggFuncKind::COUNT_STAR:
      case AggFuncKind::COUNT:
        return "COUNT";
      case AggFuncKind::SUM:
        return "SUM";
      case AggFuncKind::AVG:
        return "AVG";
      case AggFuncKind::MIN:
        return "MIN";
      case AggFuncKind::MAX:
        return "MAX";
      case AggFuncKind::STRING_AGG:
        return "STRING_AGG";
    }
    return "AGG";
  };

  if (agg.func == AggFuncKind::COUNT_STAR) {
    return "COUNT(*)";
  }
  if (agg.arg != nullptr && agg.arg->kind == BoundExprKind::COLUMN_REF) {
    const auto& ref = static_cast<const BoundColumnRefExpr&>(*agg.arg);
    std::string col = ref.col_name;
    if (col.empty() && ref.col_idx < child_schema.size()) {
      col = child_schema[ref.col_idx].name;
    }
    return std::string(prefix()) + "(" + col + ")";
  }
  return std::string(prefix()) + "(expr)";
}

void RewriteAggSubquerySelect(
    BoundSelect* sel, uint32_t target_depth,
    const std::vector<std::unique_ptr<BoundExpr>>& group_by,
    const std::vector<ColumnSchema>& agg_schema);

// Rewrites correlated outer references inside subqueries located above a
// `LogicalAggregate` (`SELECT` / `HAVING` / `ORDER BY`) so outer refs targeting
// the grouped scope map onto `group_by[i]` slots in `agg_schema`.
void RewriteAggSubqueryExprInPlace(
    std::unique_ptr<BoundExpr>& slot, uint32_t target_depth,
    const std::vector<std::unique_ptr<BoundExpr>>& group_by,
    const std::vector<ColumnSchema>& agg_schema) {
  TransformBoundExpr(slot, [&](std::unique_ptr<BoundExpr>& node) {
    if (node->kind == BoundExprKind::OUTER_COLUMN_REF) {
      const auto& oref = static_cast<const BoundOuterColRefExpr&>(*node);
      if (oref.outer_depth == target_depth) {
        const BoundColumnRefExpr as_local(oref.outer_col_idx, oref.return_type,
                                          oref.col_name);
        for (size_t i = 0; i < group_by.size(); ++i) {
          if (group_by[i] != nullptr &&
              BoundExprEquals(as_local, *group_by[i])) {
            const uint32_t idx = static_cast<uint32_t>(i);
            node = std::make_unique<BoundOuterColRefExpr>(
                target_depth, idx, agg_schema[idx].type, agg_schema[idx].name);
            break;
          }
        }
      }
      return VisitControl::SKIP_CHILDREN;
    }

    if (node->kind == BoundExprKind::SUBQUERY) {
      auto& sub = static_cast<BoundSubqueryExpr&>(*node);
      if (sub.is_correlated && sub.subquery != nullptr) {
        RewriteAggSubquerySelect(sub.subquery.get(), target_depth + 1, group_by,
                                 agg_schema);
        RefreshSubqueryOuterRefs(&sub);
        sub.ReassignSubqueryId();
      }
    }

    return VisitControl::CONTINUE;
  });
}

void RewriteAggSubquerySelect(
    BoundSelect* sel, uint32_t target_depth,
    const std::vector<std::unique_ptr<BoundExpr>>& group_by,
    const std::vector<ColumnSchema>& agg_schema) {
  if (sel == nullptr) {
    return;
  }

  VisitBoundSelectExprsMut(*sel, [&](std::unique_ptr<BoundExpr>& expr) {
    RewriteAggSubqueryExprInPlace(expr, target_depth, group_by, agg_schema);
  });
}

// Rewrites expressions above `LogicalAggregate` (`SELECT`, `HAVING`,
// `ORDER BY`) so every `BoundAggExpr` becomes `BoundColumnRefExpr(g + j)` and
// every non-constant subtree structurally matching `group_by[i]` becomes
// `BoundColumnRefExpr(i)`. Consequently, NO `BoundAggExpr` ever survives into
// `LogicalFilter`, `LogicalProjection`, or `LogicalSort`.
std::unique_ptr<BoundExpr> RewriteAggOutputRefs(
    const BoundExpr& expr,
    const std::vector<std::unique_ptr<BoundExpr>>& group_by,
    const std::vector<std::unique_ptr<BoundAggExpr>>& aggregates,
    const std::vector<ColumnSchema>& agg_schema) {
  std::unique_ptr<BoundExpr> copy = expr.Clone();
  TransformBoundExpr(copy, [&](std::unique_ptr<BoundExpr>& node) {
    if (node->kind == BoundExprKind::AGGREGATE) {
      const size_t g = group_by.size();
      for (size_t j = 0; j < aggregates.size(); ++j) {
        if (aggregates[j] != nullptr &&
            BoundExprEquals(*node, *aggregates[j])) {
          const uint32_t slot = static_cast<uint32_t>(g + j);
          node = std::make_unique<BoundColumnRefExpr>(
              slot, agg_schema[slot].type, agg_schema[slot].name);
          return VisitControl::SKIP_CHILDREN;
        }
      }
      return VisitControl::SKIP_CHILDREN;
    }

    if (node->kind != BoundExprKind::CONSTANT &&
        node->kind != BoundExprKind::PARAM) {
      for (size_t i = 0; i < group_by.size(); ++i) {
        if (group_by[i] != nullptr && BoundExprEquals(*node, *group_by[i])) {
          const uint32_t slot = static_cast<uint32_t>(i);
          node = std::make_unique<BoundColumnRefExpr>(
              slot, agg_schema[slot].type, agg_schema[slot].name);
          return VisitControl::SKIP_CHILDREN;
        }
      }
    }

    if (node->kind == BoundExprKind::SUBQUERY) {
      auto& sub = static_cast<BoundSubqueryExpr&>(*node);
      if (sub.is_correlated && sub.subquery != nullptr) {
        RewriteAggSubquerySelect(sub.subquery.get(), /*target_depth=*/1,
                                 group_by, agg_schema);
        RefreshSubqueryOuterRefs(&sub);
        sub.ReassignSubqueryId();
      }
    }

    return VisitControl::CONTINUE;
  });
  return copy;
}

// Rewrites an `ORDER BY` expression into `LogicalProjection`'s output schema
// `[0 .. select_count - 1]` whenever all referenced sub-expressions appear in
// `proj_exprs`. Sets `*all_resolved = false` if any column reference cannot be
// satisfied by `proj_exprs` (e.g. `SELECT a FROM t ORDER BY b`).
std::unique_ptr<BoundExpr> RewriteExprOnProjection(
    const BoundExpr& expr,
    const std::vector<std::unique_ptr<BoundExpr>>& proj_exprs,
    const std::vector<ColumnSchema>& proj_schema, size_t select_count,
    bool* all_resolved) {
  std::unique_ptr<BoundExpr> copy = expr.Clone();
  TransformBoundExpr(copy, [&](std::unique_ptr<BoundExpr>& node) {
    if (node->kind != BoundExprKind::CONSTANT &&
        node->kind != BoundExprKind::PARAM) {
      for (size_t k = 0; k < select_count; ++k) {
        if (proj_exprs[k] != nullptr &&
            BoundExprEquals(*node, *proj_exprs[k])) {
          node = std::make_unique<BoundColumnRefExpr>(
              static_cast<uint32_t>(k), proj_schema[k].type,
              proj_schema[k].name);
          return VisitControl::SKIP_CHILDREN;
        }
      }
    }

    if (node->kind == BoundExprKind::COLUMN_REF ||
        node->kind == BoundExprKind::AGGREGATE) {
      *all_resolved = false;
      return VisitControl::SKIP_CHILDREN;
    }

    if (node->kind == BoundExprKind::SUBQUERY) {
      const auto& sub = static_cast<const BoundSubqueryExpr&>(*node);
      if (sub.is_correlated || !sub.outer_col_indices.empty()) {
        *all_resolved = false;
      }
    }

    return VisitControl::CONTINUE;
  });
  return copy;
}

// -----------------------------------------------------------------------------
// 3. Focused Statement & SELECT Stage Builders
// -----------------------------------------------------------------------------

// Builds `UNION` / `UNION ALL` logical plans, inserting branch-level
// `LogicalProjection` casts whenever a branch's column type differs from the
// coerced `union_schema`.
Result<std::unique_ptr<LogicalPlanNode>> BuildUnionPlan(
    const BoundSelect& sel) {
  if (sel.set_left == nullptr || sel.set_right == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Planner::CreateLogicalPlan: UNION missing left or right");
  }

  auto left_res = Planner::CreateLogicalPlan(*sel.set_left);
  if (!left_res.ok()) {
    return left_res.status();
  }
  auto right_res = Planner::CreateLogicalPlan(*sel.set_right);
  if (!right_res.ok()) {
    return right_res.status();
  }

  std::vector<ColumnSchema> union_schema;
  union_schema.reserve(sel.select_list.size());
  for (const BoundSelectItem& item : sel.select_list) {
    union_schema.push_back(ColumnSchema{item.name, item.expr->return_type});
  }

  auto align_branch =
      [&](std::unique_ptr<LogicalPlanNode> branch)
          -> std::unique_ptr<LogicalPlanNode> {
    if (branch->schema.size() != union_schema.size()) {
      return branch;
    }

    bool needs_cast = false;
    for (size_t i = 0; i < union_schema.size(); ++i) {
      if (branch->schema[i].type != union_schema[i].type) {
        needs_cast = true;
        break;
      }
    }
    if (!needs_cast) {
      return branch;
    }

    std::vector<std::unique_ptr<BoundExpr>> cast_exprs;
    cast_exprs.reserve(union_schema.size());
    for (size_t i = 0; i < union_schema.size(); ++i) {
      auto ref = std::make_unique<BoundColumnRefExpr>(
          static_cast<uint32_t>(i), branch->schema[i].type,
          branch->schema[i].name);
      if (branch->schema[i].type != union_schema[i].type) {
        cast_exprs.push_back(std::make_unique<BoundCastExpr>(
            std::move(ref), union_schema[i].type));
      } else {
        cast_exprs.push_back(std::move(ref));
      }
    }
    return std::make_unique<LogicalProjection>(
        std::move(cast_exprs), union_schema, std::move(branch));
  };

  std::unique_ptr<LogicalPlanNode> cur = std::make_unique<LogicalUnion>(
      union_schema, align_branch(std::move(left_res.value())),
      align_branch(std::move(right_res.value())));

  if (sel.set_op == ast::SetOpKind::UNION) {
    cur = std::make_unique<LogicalDistinct>(std::move(cur));
  }
  if (!sel.order_by.empty()) {
    cur = std::make_unique<LogicalSort>(CloneOrderByItems(sel.order_by),
                                        std::move(cur));
  }
  if (sel.limit.has_value() || sel.offset.has_value()) {
    cur = std::make_unique<LogicalLimit>(sel.limit, sel.offset, std::move(cur));
  }
  return cur;
}

// Builds standalone `VALUES (...), (...) [ORDER BY ...] [LIMIT ...]` plans.
std::unique_ptr<LogicalPlanNode> BuildValuesPlan(const BoundSelect& sel) {
  std::vector<ColumnSchema> values_schema;
  values_schema.reserve(sel.select_list.size());
  for (const BoundSelectItem& item : sel.select_list) {
    values_schema.push_back(ColumnSchema{item.name, item.expr->return_type});
  }

  std::vector<std::vector<std::unique_ptr<BoundExpr>>> cloned_rows;
  cloned_rows.reserve(sel.values_rows.size());
  for (const auto& row : sel.values_rows) {
    cloned_rows.push_back(CloneExprList(row));
  }

  std::unique_ptr<LogicalPlanNode> cur = std::make_unique<LogicalValues>(
      std::move(values_schema), std::move(cloned_rows));
  if (!sel.order_by.empty()) {
    cur = std::make_unique<LogicalSort>(CloneOrderByItems(sel.order_by),
                                        std::move(cur));
  }
  if (sel.limit.has_value() || sel.offset.has_value()) {
    cur = std::make_unique<LogicalLimit>(sel.limit, sel.offset, std::move(cur));
  }
  return cur;
}

// Intermediate projection/sort expressions produced after the optional
// `GROUP BY` / `Aggregate` / `HAVING` stage of `BuildSelectPlan`.
struct PostAggStageResult {
  std::unique_ptr<LogicalPlanNode> plan;
  std::vector<std::unique_ptr<BoundExpr>> proj_exprs;
  std::vector<ColumnSchema> proj_schema;
  std::vector<BoundOrderByItem> order_items;
};

// Wraps `cur` with `LogicalAggregate` (and optional `HAVING` `LogicalFilter`)
// when `sel` is an aggregate query, rebinding `SELECT` and `ORDER BY`
// expressions onto the flat `[group_by..., aggregates...]` aggregate output.
PostAggStageResult BuildAggregateAndHaving(
    const BoundSelect& sel, std::unique_ptr<LogicalPlanNode> cur) {
  PostAggStageResult stage;
  stage.proj_exprs.reserve(sel.select_list.size());
  stage.proj_schema.reserve(sel.select_list.size());
  stage.order_items.reserve(sel.order_by.size());

  const bool is_agg_query = !sel.group_by.empty() || !sel.aggregates.empty() ||
                            sel.having_expr != nullptr;
  if (!is_agg_query) {
    for (const BoundSelectItem& item : sel.select_list) {
      stage.proj_schema.push_back(
          ColumnSchema{item.name, item.expr->return_type});
      stage.proj_exprs.push_back(item.expr->Clone());
    }
    stage.order_items = CloneOrderByItems(sel.order_by);
    stage.plan = std::move(cur);
    return stage;
  }

  // Construct flat aggregate output schema: `[group_by[0..g-1], agg[0..a-1]]`.
  std::vector<ColumnSchema> agg_schema;
  agg_schema.reserve(sel.group_by.size() + sel.aggregates.size());

  for (size_t i = 0; i < sel.group_by.size(); ++i) {
    std::string name = "group_" + std::to_string(i);
    if (sel.group_by[i] != nullptr &&
        sel.group_by[i]->kind == BoundExprKind::COLUMN_REF) {
      const auto& ref =
          static_cast<const BoundColumnRefExpr&>(*sel.group_by[i]);
      if (!ref.col_name.empty()) {
        name = ref.col_name;
      } else if (ref.col_idx < cur->schema.size()) {
        name = cur->schema[ref.col_idx].name;
      }
    }
    agg_schema.push_back(ColumnSchema{name, sel.group_by[i]->return_type});
  }

  for (size_t j = 0; j < sel.aggregates.size(); ++j) {
    agg_schema.push_back(ColumnSchema{
        InferAggLabel(*sel.aggregates[j], cur->schema),
        sel.aggregates[j]->return_type,
    });
  }

  // Rebind downstream `SELECT`, `HAVING`, and `ORDER BY` expressions onto
  // `agg_schema` slots so no `BoundAggExpr` escapes above `LogicalAggregate`.
  for (const BoundSelectItem& item : sel.select_list) {
    stage.proj_schema.push_back(
        ColumnSchema{item.name, item.expr->return_type});
    stage.proj_exprs.push_back(RewriteAggOutputRefs(
        *item.expr, sel.group_by, sel.aggregates, agg_schema));
  }

  std::unique_ptr<BoundExpr> rewritten_having;
  if (sel.having_expr != nullptr) {
    rewritten_having = RewriteAggOutputRefs(*sel.having_expr, sel.group_by,
                                            sel.aggregates, agg_schema);
  }

  for (const BoundOrderByItem& ob : sel.order_by) {
    stage.order_items.push_back(BoundOrderByItem{
        RewriteAggOutputRefs(*ob.expr, sel.group_by, sel.aggregates,
                             agg_schema),
        ob.is_desc,
        ob.nulls_first,
    });
  }

  cur = std::make_unique<LogicalAggregate>(
      CloneExprList(sel.group_by), CloneAggList(sel.aggregates),
      std::move(agg_schema), std::move(cur));

  if (rewritten_having != nullptr) {
    cur = std::make_unique<LogicalFilter>(std::move(rewritten_having),
                                          std::move(cur));
  }

  stage.plan = std::move(cur);
  return stage;
}

// Rewrites `ORDER BY` items onto `proj_exprs` `[0 .. select_count - 1]`. For
// non-`DISTINCT` queries ordering by expressions outside `select_list`, appends
// hidden trailing `__sort_k` columns to `proj_exprs`/`proj_schema` and reports
// how many hidden columns must be stripped after `LogicalSort`.
Result<std::vector<BoundOrderByItem>> ResolveOrderByOnProjection(
    bool is_distinct, size_t select_count,
    std::vector<BoundOrderByItem>& order_items,
    std::vector<std::unique_ptr<BoundExpr>>* proj_exprs,
    std::vector<ColumnSchema>* proj_schema, size_t* out_hidden_sort_cols) {
  std::vector<BoundOrderByItem> final_order_by;
  final_order_by.reserve(order_items.size());
  size_t hidden_sort_cols = 0;

  for (BoundOrderByItem& ob : order_items) {
    bool all_resolved = true;
    auto rewritten_ob = RewriteExprOnProjection(
        *ob.expr, *proj_exprs, *proj_schema, select_count, &all_resolved);
    if (all_resolved) {
      final_order_by.push_back(BoundOrderByItem{
          std::move(rewritten_ob),
          ob.is_desc,
          ob.nulls_first,
      });
      continue;
    }

    if (is_distinct) {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "for SELECT DISTINCT, ORDER BY expressions must appear in select "
          "list");
    }

    const uint32_t hidden_slot = static_cast<uint32_t>(proj_exprs->size());
    const std::string hidden_name =
        "__sort_" + std::to_string(hidden_sort_cols++);
    const LogicalType ob_type = ob.expr->return_type;

    proj_schema->push_back(ColumnSchema{hidden_name, ob_type});
    proj_exprs->push_back(std::move(ob.expr));
    final_order_by.push_back(BoundOrderByItem{
        std::make_unique<BoundColumnRefExpr>(hidden_slot, ob_type, hidden_name),
        ob.is_desc,
        ob.nulls_first,
    });
  }

  *out_hidden_sort_cols = hidden_sort_cols;
  return final_order_by;
}

Result<std::unique_ptr<LogicalPlanNode>> BuildSelectPlan(
    const BoundSelect& sel) {
  if (sel.set_op != ast::SetOpKind::NONE) {
    return BuildUnionPlan(sel);
  }
  if (!sel.values_rows.empty()) {
    return BuildValuesPlan(sel);
  }

  // 1. Build `FROM` tree (table scan, virtual scan, subquery, join tree, or
  //    table-less 1-row empty `LogicalValues`).
  std::unique_ptr<LogicalPlanNode> cur;
  if (sel.from_ref != nullptr) {
    auto from_res = BuildFromPlan(*sel.from_ref);
    if (!from_res.ok()) {
      return from_res.status();
    }
    cur = std::move(from_res.value());
  } else if (sel.table != nullptr) {
    cur = MakeUserTableGet(sel.table);
  } else {
    std::vector<std::vector<std::unique_ptr<BoundExpr>>> one_empty_row(1);
    cur = std::make_unique<LogicalValues>(std::vector<ColumnSchema>{},
                                          std::move(one_empty_row));
  }

  // 2. Apply `WHERE` filter.
  if (sel.where_expr != nullptr) {
    cur = std::make_unique<LogicalFilter>(sel.where_expr->Clone(),
                                          std::move(cur));
  }

  // 3. Apply optional `GROUP BY` / `Aggregate` + `HAVING` stage.
  PostAggStageResult stage = BuildAggregateAndHaving(sel, std::move(cur));
  cur = std::move(stage.plan);

  // 4. Resolve `ORDER BY` onto projection output (appending hidden sort
  //    columns when needed for non-`DISTINCT` queries).
  const size_t select_count = stage.proj_exprs.size();
  size_t hidden_sort_cols = 0;
  auto order_res = ResolveOrderByOnProjection(
      sel.is_distinct, select_count, stage.order_items, &stage.proj_exprs,
      &stage.proj_schema, &hidden_sort_cols);
  if (!order_res.ok()) {
    return order_res.status();
  }
  std::vector<BoundOrderByItem> final_order_by = std::move(order_res.value());

  // 5. Stack `Projection -> [Distinct] -> [Sort] -> [Strip Projection] -> [Limit]`.
  cur = std::make_unique<LogicalProjection>(
      std::move(stage.proj_exprs), stage.proj_schema, std::move(cur));

  if (sel.is_distinct) {
    cur = std::make_unique<LogicalDistinct>(std::move(cur));
  }

  if (!final_order_by.empty()) {
    cur = std::make_unique<LogicalSort>(std::move(final_order_by),
                                        std::move(cur));
  }

  if (hidden_sort_cols > 0) {
    std::vector<std::unique_ptr<BoundExpr>> strip_exprs;
    std::vector<ColumnSchema> strip_schema;
    strip_exprs.reserve(select_count);
    strip_schema.reserve(select_count);
    for (size_t i = 0; i < select_count; ++i) {
      strip_schema.push_back(stage.proj_schema[i]);
      strip_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
          static_cast<uint32_t>(i), stage.proj_schema[i].type,
          stage.proj_schema[i].name));
    }
    cur = std::make_unique<LogicalProjection>(
        std::move(strip_exprs), std::move(strip_schema), std::move(cur));
  }

  if (sel.limit.has_value() || sel.offset.has_value()) {
    cur = std::make_unique<LogicalLimit>(sel.limit, sel.offset, std::move(cur));
  }

  return cur;
}

std::unique_ptr<LogicalPlanNode> BuildInsertPlan(const BoundInsert& ins) {
  const uint32_t user_col_count = UserColumnCount(*ins.table);

  std::vector<ColumnSchema> values_schema;
  values_schema.reserve(user_col_count);
  for (uint32_t i = 0; i < user_col_count; ++i) {
    const ColumnDef& col = ins.table->columns[i];
    values_schema.push_back(ColumnSchema{col.name, col.type});
  }

  std::vector<std::vector<std::unique_ptr<BoundExpr>>> values_rows;
  values_rows.reserve(ins.rows.size());
  for (const auto& row : ins.rows) {
    values_rows.push_back(CloneExprList(row));
  }

  auto values_node = std::make_unique<LogicalValues>(std::move(values_schema),
                                                     std::move(values_rows));
  return std::make_unique<LogicalInsert>(ins.table, ins.column_indices,
                                         std::move(values_node));
}

std::unique_ptr<LogicalPlanNode> BuildUpdatePlan(const BoundUpdate& upd) {
  std::unique_ptr<LogicalPlanNode> cur = MakeFullTableGet(upd.table);

  if (upd.where_expr != nullptr) {
    cur = std::make_unique<LogicalFilter>(upd.where_expr->Clone(),
                                          std::move(cur));
  }

  return std::make_unique<LogicalUpdate>(
      upd.table, CloneUpdateAssignments(upd.assignments), std::move(cur));
}

std::unique_ptr<LogicalPlanNode> BuildDeletePlan(const BoundDelete& del) {
  std::unique_ptr<LogicalPlanNode> cur = MakeFullTableGet(del.table);

  if (del.where_expr != nullptr) {
    cur = std::make_unique<LogicalFilter>(del.where_expr->Clone(),
                                          std::move(cur));
  }

  return std::make_unique<LogicalDelete>(del.table, std::move(cur));
}

}  // namespace

// -----------------------------------------------------------------------------
// 4. Public Logical Plan Builder Entry Point
// -----------------------------------------------------------------------------

Result<std::unique_ptr<LogicalPlanNode>> Planner::CreateLogicalPlan(
    const BoundStatement& stmt) {
  switch (stmt.kind) {
    case BoundStmtKind::CREATE_TABLE:
    case BoundStmtKind::DROP_TABLE:
    case BoundStmtKind::CREATE_INDEX:
    case BoundStmtKind::DROP_INDEX:
    case BoundStmtKind::BEGIN:
    case BoundStmtKind::COMMIT:
    case BoundStmtKind::ROLLBACK:
    case BoundStmtKind::SAVEPOINT:
    case BoundStmtKind::ROLLBACK_TO_SAVEPOINT:
    case BoundStmtKind::RELEASE_SAVEPOINT:
    case BoundStmtKind::SET_TRANSACTION:
    case BoundStmtKind::SET_SESSION_CHARACTERISTICS:
    case BoundStmtKind::EXPLAIN:
    case BoundStmtKind::VACUUM:
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Planner::CreateLogicalPlan: DDL/control statements have no query "
          "plan");

    case BoundStmtKind::ANALYZE:
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "feature not supported: ANALYZE executes directly in Session");

    case BoundStmtKind::INSERT:
      return BuildInsertPlan(static_cast<const BoundInsert&>(stmt));

    case BoundStmtKind::UPDATE:
      return BuildUpdatePlan(static_cast<const BoundUpdate&>(stmt));

    case BoundStmtKind::DELETE:
      return BuildDeletePlan(static_cast<const BoundDelete&>(stmt));

    case BoundStmtKind::SELECT:
      return BuildSelectPlan(static_cast<const BoundSelect&>(stmt));
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "Planner::CreateLogicalPlan: unknown BoundStmtKind");
}

}  // namespace rocksql
