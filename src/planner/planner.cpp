// =============================================================================
// planner/planner.cpp — Logical Plan Builder & Physical Plan Lowering
// =============================================================================

#include "planner/planner.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "optimizer/cost_model.hpp"
#include "optimizer/optimizer.hpp"

namespace rocksql {
namespace {

uint32_t UserColumnCount(const TableCatalogEntry& table) noexcept {
  const size_t total = table.columns.size();
  if (table.has_hidden_rowid && total > 0) {
    return static_cast<uint32_t>(total - 1);
  }
  return static_cast<uint32_t>(total);
}

std::vector<BoundUpdateAssignment> CloneUpdateAssignments(
    const std::vector<BoundUpdateAssignment>& src) {
  std::vector<BoundUpdateAssignment> out;
  out.reserve(src.size());
  for (const BoundUpdateAssignment& a : src) {
    out.push_back(
        BoundUpdateAssignment{a.col_idx, a.value ? a.value->Clone() : nullptr});
  }
  return out;
}

std::vector<BoundOrderByItem> CloneOrderByItems(
    const std::vector<BoundOrderByItem>& src) {
  std::vector<BoundOrderByItem> out;
  out.reserve(src.size());
  for (const BoundOrderByItem& ob : src) {
    out.push_back(BoundOrderByItem{
        ob.expr ? ob.expr->Clone() : nullptr,
        ob.is_desc,
        ob.nulls_first,
    });
  }
  return out;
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
    VirtualTableKind kind) {
  const VirtualTableInfo& info = GetVirtualTableInfo(kind);
  std::vector<uint32_t> col_indices;
  std::vector<ColumnSchema> scan_schema;
  col_indices.reserve(info.columns.size());
  scan_schema.reserve(info.columns.size());

  for (uint32_t i = 0; i < static_cast<uint32_t>(info.columns.size()); ++i) {
    col_indices.push_back(i);
    scan_schema.push_back(
        ColumnSchema{std::string(info.columns[i].name), info.columns[i].type});
  }

  return std::make_unique<LogicalVirtualScan>(
      kind, std::string(info.name), std::move(col_indices),
      std::move(scan_schema));
}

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
    return MakeVirtualTableScan(vref.virtual_kind);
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

  const auto& jref = static_cast<const BoundJoinRef&>(ref);
  auto left_res = BuildFromPlan(*jref.left);
  if (!left_res.ok()) return left_res.status();
  auto right_res = BuildFromPlan(*jref.right);
  if (!right_res.ok()) return right_res.status();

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

// Rewrites expressions above `LogicalAggregate` (`SELECT`, `HAVING`,
// `ORDER BY`) so every `BoundAggExpr` becomes `BoundColumnRefExpr(g + j)` and
// every non-constant subtree structurally matching `group_by[i]` becomes
// `BoundColumnRefExpr(i)`. Consequently, NO `BoundAggExpr` ever survives into
// `LogicalFilter`, `LogicalProjection`, or `LogicalSort`.
// For `BoundSubqueryExpr`s in `SELECT` / `HAVING` / `ORDER BY`, any
// `BoundOuterColRefExpr` at `target_depth == 1` referencing a grouped outer
// column is rewritten to that `group_by[i]` slot in `agg_schema`.
std::unique_ptr<BoundExpr> RewriteAggSubqueryExpr(
    const BoundExpr& expr, uint32_t target_depth,
    const std::vector<std::unique_ptr<BoundExpr>>& group_by,
    const std::vector<ColumnSchema>& agg_schema);

void RewriteAggSubquerySelect(
    BoundSelect* sel, uint32_t target_depth,
    const std::vector<std::unique_ptr<BoundExpr>>& group_by,
    const std::vector<ColumnSchema>& agg_schema);

void RewriteAggSubqueryTableRef(
    BoundTableRef* ref, uint32_t target_depth,
    const std::vector<std::unique_ptr<BoundExpr>>& group_by,
    const std::vector<ColumnSchema>& agg_schema) {
  if (ref == nullptr) {
    return;
  }
  switch (ref->kind) {
    case BoundTableRefKind::BASE_TABLE:
    case BoundTableRefKind::VIRTUAL_TABLE:
      return;
    case BoundTableRefKind::SUBQUERY: {
      auto& s = static_cast<BoundSubqueryTableRef&>(*ref);
      RewriteAggSubquerySelect(s.subquery.get(), target_depth, group_by,
                               agg_schema);
      return;
    }
    case BoundTableRefKind::JOIN: {
      auto& j = static_cast<BoundJoinRef&>(*ref);
      RewriteAggSubqueryTableRef(j.left.get(), target_depth, group_by,
                                 agg_schema);
      RewriteAggSubqueryTableRef(j.right.get(), target_depth, group_by,
                                 agg_schema);
      if (j.condition != nullptr) {
        j.condition = RewriteAggSubqueryExpr(*j.condition, target_depth,
                                             group_by, agg_schema);
      }
      return;
    }
    case BoundTableRefKind::TABLE_FUNC: {
      auto& tf = static_cast<BoundTableFuncRef&>(*ref);
      for (auto& a : tf.args) {
        if (a != nullptr) {
          a = RewriteAggSubqueryExpr(*a, target_depth, group_by, agg_schema);
        }
      }
      return;
    }
  }
}

void RewriteAggSubquerySelect(
    BoundSelect* sel, uint32_t target_depth,
    const std::vector<std::unique_ptr<BoundExpr>>& group_by,
    const std::vector<ColumnSchema>& agg_schema) {
  if (sel == nullptr) {
    return;
  }
  RewriteAggSubquerySelect(sel->set_left.get(), target_depth, group_by,
                           agg_schema);
  RewriteAggSubquerySelect(sel->set_right.get(), target_depth, group_by,
                           agg_schema);
  for (auto& row : sel->values_rows) {
    for (auto& cell : row) {
      if (cell != nullptr) {
        cell = RewriteAggSubqueryExpr(*cell, target_depth, group_by, agg_schema);
      }
    }
  }
  RewriteAggSubqueryTableRef(sel->from_ref.get(), target_depth, group_by,
                             agg_schema);
  if (sel->where_expr != nullptr) {
    sel->where_expr = RewriteAggSubqueryExpr(*sel->where_expr, target_depth,
                                             group_by, agg_schema);
  }
  for (BoundSelectItem& item : sel->select_list) {
    if (item.expr != nullptr) {
      item.expr = RewriteAggSubqueryExpr(*item.expr, target_depth, group_by,
                                         agg_schema);
    }
  }
  for (auto& gb : sel->group_by) {
    if (gb != nullptr) {
      gb = RewriteAggSubqueryExpr(*gb, target_depth, group_by, agg_schema);
    }
  }
  for (auto& agg : sel->aggregates) {
    if (agg != nullptr) {
      if (agg->arg != nullptr) {
        agg->arg = RewriteAggSubqueryExpr(*agg->arg, target_depth, group_by,
                                          agg_schema);
      }
      if (agg->delim != nullptr) {
        agg->delim = RewriteAggSubqueryExpr(*agg->delim, target_depth, group_by,
                                            agg_schema);
      }
    }
  }
  if (sel->having_expr != nullptr) {
    sel->having_expr = RewriteAggSubqueryExpr(*sel->having_expr, target_depth,
                                              group_by, agg_schema);
  }
  for (BoundOrderByItem& ob : sel->order_by) {
    if (ob.expr != nullptr) {
      ob.expr = RewriteAggSubqueryExpr(*ob.expr, target_depth, group_by,
                                       agg_schema);
    }
  }
}

std::unique_ptr<BoundExpr> RewriteAggSubqueryExpr(
    const BoundExpr& expr, uint32_t target_depth,
    const std::vector<std::unique_ptr<BoundExpr>>& group_by,
    const std::vector<ColumnSchema>& agg_schema) {
  switch (expr.kind) {
    case BoundExprKind::CONSTANT:
    case BoundExprKind::PARAM:
    case BoundExprKind::COLUMN_REF:
      return expr.Clone();

    case BoundExprKind::OUTER_COLUMN_REF: {
      const auto& oref = static_cast<const BoundOuterColRefExpr&>(expr);
      if (oref.outer_depth == target_depth) {
        const BoundColumnRefExpr as_local(oref.outer_col_idx, oref.return_type,
                                          oref.col_name);
        for (size_t i = 0; i < group_by.size(); ++i) {
          if (group_by[i] != nullptr &&
              BoundExprStructEquals(as_local, *group_by[i])) {
            const uint32_t slot = static_cast<uint32_t>(i);
            return std::make_unique<BoundOuterColRefExpr>(
                target_depth, slot, agg_schema[slot].type,
                agg_schema[slot].name);
          }
        }
      }
      return expr.Clone();
    }

    case BoundExprKind::UNARY: {
      const auto& u = static_cast<const BoundUnaryExpr&>(expr);
      return std::make_unique<BoundUnaryExpr>(
          u.op, u.return_type,
          u.arg ? RewriteAggSubqueryExpr(*u.arg, target_depth, group_by,
                                         agg_schema)
                : nullptr);
    }

    case BoundExprKind::BINARY: {
      const auto& b = static_cast<const BoundBinaryExpr&>(expr);
      return std::make_unique<BoundBinaryExpr>(
          b.op, b.return_type,
          b.left ? RewriteAggSubqueryExpr(*b.left, target_depth, group_by,
                                          agg_schema)
                 : nullptr,
          b.right ? RewriteAggSubqueryExpr(*b.right, target_depth, group_by,
                                           agg_schema)
                  : nullptr);
    }

    case BoundExprKind::BOOL: {
      const auto& b = static_cast<const BoundBoolExpr&>(expr);
      std::vector<std::unique_ptr<BoundExpr>> args;
      args.reserve(b.args.size());
      for (const auto& a : b.args) {
        args.push_back(a ? RewriteAggSubqueryExpr(*a, target_depth, group_by,
                                                  agg_schema)
                         : nullptr);
      }
      return std::make_unique<BoundBoolExpr>(b.op, std::move(args));
    }

    case BoundExprKind::NULL_TEST: {
      const auto& nt = static_cast<const BoundNullTestExpr&>(expr);
      return std::make_unique<BoundNullTestExpr>(
          nt.op, nt.arg ? RewriteAggSubqueryExpr(*nt.arg, target_depth,
                                                 group_by, agg_schema)
                        : nullptr);
    }

    case BoundExprKind::CAST: {
      const auto& c = static_cast<const BoundCastExpr&>(expr);
      return std::make_unique<BoundCastExpr>(
          c.arg ? RewriteAggSubqueryExpr(*c.arg, target_depth, group_by,
                                         agg_schema)
                : nullptr,
          c.return_type);
    }

    case BoundExprKind::CASE: {
      const auto& cs = static_cast<const BoundCaseExpr&>(expr);
      std::vector<BoundCaseWhen> whens;
      whens.reserve(cs.whens.size());
      for (const auto& w : cs.whens) {
        whens.push_back(BoundCaseWhen{
            w.cond ? RewriteAggSubqueryExpr(*w.cond, target_depth, group_by,
                                            agg_schema)
                   : nullptr,
            w.result ? RewriteAggSubqueryExpr(*w.result, target_depth, group_by,
                                              agg_schema)
                     : nullptr,
        });
      }
      return std::make_unique<BoundCaseExpr>(
          cs.return_type, std::move(whens),
          cs.else_expr ? RewriteAggSubqueryExpr(*cs.else_expr, target_depth,
                                                group_by, agg_schema)
                       : nullptr);
    }

    case BoundExprKind::COALESCE: {
      const auto& co = static_cast<const BoundCoalesceExpr&>(expr);
      std::vector<std::unique_ptr<BoundExpr>> args;
      args.reserve(co.args.size());
      for (const auto& a : co.args) {
        args.push_back(a ? RewriteAggSubqueryExpr(*a, target_depth, group_by,
                                                  agg_schema)
                         : nullptr);
      }
      return std::make_unique<BoundCoalesceExpr>(co.return_type,
                                                 std::move(args));
    }

    case BoundExprKind::SCALAR_FUNC: {
      const auto& sf = static_cast<const BoundScalarFuncExpr&>(expr);
      std::vector<std::unique_ptr<BoundExpr>> args;
      args.reserve(sf.args.size());
      for (const auto& a : sf.args) {
        args.push_back(a ? RewriteAggSubqueryExpr(*a, target_depth, group_by,
                                                  agg_schema)
                         : nullptr);
      }
      return std::make_unique<BoundScalarFuncExpr>(sf.func, sf.return_type,
                                                   std::move(args));
    }

    case BoundExprKind::AGGREGATE: {
      const auto& agg = static_cast<const BoundAggExpr&>(expr);
      return std::make_unique<BoundAggExpr>(
          agg.func, agg.return_type,
          agg.arg ? RewriteAggSubqueryExpr(*agg.arg, target_depth, group_by,
                                           agg_schema)
                  : nullptr,
          agg.delim ? RewriteAggSubqueryExpr(*agg.delim, target_depth, group_by,
                                             agg_schema)
                    : nullptr);
    }

    case BoundExprKind::SUBQUERY: {
      auto cloned = expr.Clone();
      auto& sub = static_cast<BoundSubqueryExpr&>(*cloned);
      if (sub.test_expr != nullptr) {
        sub.test_expr = RewriteAggSubqueryExpr(*sub.test_expr, target_depth,
                                               group_by, agg_schema);
      }
      if (sub.is_correlated && sub.subquery != nullptr) {
        RewriteAggSubquerySelect(sub.subquery.get(), target_depth + 1, group_by,
                                 agg_schema);
        RefreshSubqueryOuterRefs(&sub);
        sub.ReassignSubqueryId();
      }
      return cloned;
    }
  }
  return expr.Clone();
}

std::unique_ptr<BoundExpr> RewriteAggOutputRefs(
    const BoundExpr& expr,
    const std::vector<std::unique_ptr<BoundExpr>>& group_by,
    const std::vector<std::unique_ptr<BoundAggExpr>>& aggregates,
    const std::vector<ColumnSchema>& agg_schema) {
  if (expr.kind == BoundExprKind::AGGREGATE) {
    const size_t g = group_by.size();
    for (size_t j = 0; j < aggregates.size(); ++j) {
      if (aggregates[j] != nullptr &&
          BoundExprStructEquals(expr, *aggregates[j])) {
        const uint32_t slot = static_cast<uint32_t>(g + j);
        return std::make_unique<BoundColumnRefExpr>(
            slot, agg_schema[slot].type, agg_schema[slot].name);
      }
    }
  }

  if (expr.kind != BoundExprKind::CONSTANT &&
      expr.kind != BoundExprKind::PARAM) {
    for (size_t i = 0; i < group_by.size(); ++i) {
      if (group_by[i] != nullptr && BoundExprStructEquals(expr, *group_by[i])) {
        const uint32_t slot = static_cast<uint32_t>(i);
        return std::make_unique<BoundColumnRefExpr>(
            slot, agg_schema[slot].type, agg_schema[slot].name);
      }
    }
  }

  switch (expr.kind) {
    case BoundExprKind::CONSTANT:
    case BoundExprKind::PARAM:
    case BoundExprKind::COLUMN_REF:
    case BoundExprKind::OUTER_COLUMN_REF:
    case BoundExprKind::AGGREGATE:
      return expr.Clone();

    case BoundExprKind::UNARY: {
      const auto& u = static_cast<const BoundUnaryExpr&>(expr);
      return std::make_unique<BoundUnaryExpr>(
          u.op, u.return_type,
          u.arg ? RewriteAggOutputRefs(*u.arg, group_by, aggregates, agg_schema)
                : nullptr);
    }

    case BoundExprKind::BINARY: {
      const auto& b = static_cast<const BoundBinaryExpr&>(expr);
      return std::make_unique<BoundBinaryExpr>(
          b.op, b.return_type,
          b.left
              ? RewriteAggOutputRefs(*b.left, group_by, aggregates, agg_schema)
              : nullptr,
          b.right
              ? RewriteAggOutputRefs(*b.right, group_by, aggregates, agg_schema)
              : nullptr);
    }

    case BoundExprKind::BOOL: {
      const auto& b = static_cast<const BoundBoolExpr&>(expr);
      std::vector<std::unique_ptr<BoundExpr>> args;
      args.reserve(b.args.size());
      for (const auto& a : b.args) {
        args.push_back(a ? RewriteAggOutputRefs(*a, group_by, aggregates,
                                                agg_schema)
                         : nullptr);
      }
      return std::make_unique<BoundBoolExpr>(b.op, std::move(args));
    }

    case BoundExprKind::NULL_TEST: {
      const auto& nt = static_cast<const BoundNullTestExpr&>(expr);
      return std::make_unique<BoundNullTestExpr>(
          nt.op,
          nt.arg ? RewriteAggOutputRefs(*nt.arg, group_by, aggregates,
                                        agg_schema)
                 : nullptr);
    }

    case BoundExprKind::CAST: {
      const auto& c = static_cast<const BoundCastExpr&>(expr);
      return std::make_unique<BoundCastExpr>(
          c.arg ? RewriteAggOutputRefs(*c.arg, group_by, aggregates, agg_schema)
                : nullptr,
          c.return_type);
    }

    case BoundExprKind::CASE: {
      const auto& cs = static_cast<const BoundCaseExpr&>(expr);
      std::vector<BoundCaseWhen> whens;
      whens.reserve(cs.whens.size());
      for (const auto& w : cs.whens) {
        whens.push_back(BoundCaseWhen{
            w.cond ? RewriteAggOutputRefs(*w.cond, group_by, aggregates,
                                          agg_schema)
                   : nullptr,
            w.result ? RewriteAggOutputRefs(*w.result, group_by, aggregates,
                                            agg_schema)
                     : nullptr,
        });
      }
      return std::make_unique<BoundCaseExpr>(
          cs.return_type, std::move(whens),
          cs.else_expr ? RewriteAggOutputRefs(*cs.else_expr, group_by,
                                              aggregates, agg_schema)
                       : nullptr);
    }

    case BoundExprKind::COALESCE: {
      const auto& co = static_cast<const BoundCoalesceExpr&>(expr);
      std::vector<std::unique_ptr<BoundExpr>> args;
      args.reserve(co.args.size());
      for (const auto& a : co.args) {
        args.push_back(a ? RewriteAggOutputRefs(*a, group_by, aggregates,
                                                agg_schema)
                         : nullptr);
      }
      return std::make_unique<BoundCoalesceExpr>(co.return_type,
                                                 std::move(args));
    }

    case BoundExprKind::SCALAR_FUNC: {
      const auto& sf = static_cast<const BoundScalarFuncExpr&>(expr);
      std::vector<std::unique_ptr<BoundExpr>> args;
      args.reserve(sf.args.size());
      for (const auto& a : sf.args) {
        args.push_back(a ? RewriteAggOutputRefs(*a, group_by, aggregates,
                                                agg_schema)
                         : nullptr);
      }
      return std::make_unique<BoundScalarFuncExpr>(sf.func, sf.return_type,
                                                   std::move(args));
    }

    case BoundExprKind::SUBQUERY: {
      auto cloned = expr.Clone();
      auto& sub = static_cast<BoundSubqueryExpr&>(*cloned);
      if (sub.test_expr != nullptr) {
        sub.test_expr = RewriteAggOutputRefs(*sub.test_expr, group_by,
                                             aggregates, agg_schema);
      }
      if (sub.is_correlated && sub.subquery != nullptr) {
        RewriteAggSubquerySelect(sub.subquery.get(), /*target_depth=*/1,
                                 group_by, agg_schema);
        RefreshSubqueryOuterRefs(&sub);
        sub.ReassignSubqueryId();
      }
      return cloned;
    }
  }

  return expr.Clone();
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
  if (expr.kind != BoundExprKind::CONSTANT &&
      expr.kind != BoundExprKind::PARAM) {
    for (size_t k = 0; k < select_count; ++k) {
      if (proj_exprs[k] != nullptr &&
          BoundExprStructEquals(expr, *proj_exprs[k])) {
        return std::make_unique<BoundColumnRefExpr>(
            static_cast<uint32_t>(k), proj_schema[k].type,
            proj_schema[k].name);
      }
    }
  }

  switch (expr.kind) {
    case BoundExprKind::CONSTANT:
    case BoundExprKind::PARAM:
    case BoundExprKind::OUTER_COLUMN_REF:
      return expr.Clone();

    case BoundExprKind::COLUMN_REF:
      *all_resolved = false;
      return expr.Clone();

    case BoundExprKind::UNARY: {
      const auto& u = static_cast<const BoundUnaryExpr&>(expr);
      return std::make_unique<BoundUnaryExpr>(
          u.op, u.return_type,
          u.arg ? RewriteExprOnProjection(*u.arg, proj_exprs, proj_schema,
                                          select_count, all_resolved)
                : nullptr);
    }

    case BoundExprKind::BINARY: {
      const auto& b = static_cast<const BoundBinaryExpr&>(expr);
      return std::make_unique<BoundBinaryExpr>(
          b.op, b.return_type,
          b.left ? RewriteExprOnProjection(*b.left, proj_exprs, proj_schema,
                                           select_count, all_resolved)
                 : nullptr,
          b.right ? RewriteExprOnProjection(*b.right, proj_exprs, proj_schema,
                                            select_count, all_resolved)
                  : nullptr);
    }

    case BoundExprKind::BOOL: {
      const auto& b = static_cast<const BoundBoolExpr&>(expr);
      std::vector<std::unique_ptr<BoundExpr>> args;
      args.reserve(b.args.size());
      for (const auto& a : b.args) {
        args.push_back(a ? RewriteExprOnProjection(*a, proj_exprs, proj_schema,
                                                 select_count, all_resolved)
                         : nullptr);
      }
      return std::make_unique<BoundBoolExpr>(b.op, std::move(args));
    }

    case BoundExprKind::NULL_TEST: {
      const auto& nt = static_cast<const BoundNullTestExpr&>(expr);
      return std::make_unique<BoundNullTestExpr>(
          nt.op, nt.arg ? RewriteExprOnProjection(*nt.arg, proj_exprs,
                                                  proj_schema, select_count,
                                                  all_resolved)
                        : nullptr);
    }

    case BoundExprKind::CAST: {
      const auto& c = static_cast<const BoundCastExpr&>(expr);
      return std::make_unique<BoundCastExpr>(
          c.arg ? RewriteExprOnProjection(*c.arg, proj_exprs, proj_schema,
                                          select_count, all_resolved)
                : nullptr,
          c.return_type);
    }

    case BoundExprKind::CASE: {
      const auto& cs = static_cast<const BoundCaseExpr&>(expr);
      std::vector<BoundCaseWhen> whens;
      whens.reserve(cs.whens.size());
      for (const auto& w : cs.whens) {
        whens.push_back(BoundCaseWhen{
            w.cond ? RewriteExprOnProjection(*w.cond, proj_exprs, proj_schema,
                                             select_count, all_resolved)
                   : nullptr,
            w.result ? RewriteExprOnProjection(*w.result, proj_exprs,
                                               proj_schema, select_count,
                                               all_resolved)
                     : nullptr,
        });
      }
      return std::make_unique<BoundCaseExpr>(
          cs.return_type, std::move(whens),
          cs.else_expr ? RewriteExprOnProjection(*cs.else_expr, proj_exprs,
                                                 proj_schema, select_count,
                                                 all_resolved)
                       : nullptr);
    }

    case BoundExprKind::COALESCE: {
      const auto& co = static_cast<const BoundCoalesceExpr&>(expr);
      std::vector<std::unique_ptr<BoundExpr>> args;
      args.reserve(co.args.size());
      for (const auto& a : co.args) {
        args.push_back(a ? RewriteExprOnProjection(*a, proj_exprs, proj_schema,
                                                 select_count, all_resolved)
                         : nullptr);
      }
      return std::make_unique<BoundCoalesceExpr>(co.return_type,
                                                 std::move(args));
    }

    case BoundExprKind::SCALAR_FUNC: {
      const auto& sf = static_cast<const BoundScalarFuncExpr&>(expr);
      std::vector<std::unique_ptr<BoundExpr>> args;
      args.reserve(sf.args.size());
      for (const auto& a : sf.args) {
        args.push_back(a ? RewriteExprOnProjection(*a, proj_exprs, proj_schema,
                                                 select_count, all_resolved)
                         : nullptr);
      }
      return std::make_unique<BoundScalarFuncExpr>(sf.func, sf.return_type,
                                                   std::move(args));
    }

    case BoundExprKind::AGGREGATE:
      *all_resolved = false;
      return expr.Clone();

    case BoundExprKind::SUBQUERY: {
      auto cloned = expr.Clone();
      auto& sub = static_cast<BoundSubqueryExpr&>(*cloned);
      if (sub.test_expr != nullptr) {
        sub.test_expr = RewriteExprOnProjection(
            *sub.test_expr, proj_exprs, proj_schema, select_count, all_resolved);
      }
      if (sub.is_correlated || !sub.outer_col_indices.empty()) {
        *all_resolved = false;
      }
      return cloned;
    }
  }

  return expr.Clone();
}

JoinType FlipOuterJoinType(JoinType jt) noexcept {
  switch (jt) {
    case JoinType::LEFT:
      return JoinType::RIGHT;
    case JoinType::RIGHT:
      return JoinType::LEFT;
    case JoinType::INNER:
    case JoinType::FULL:
    case JoinType::CROSS:
    case JoinType::SEMI:
    case JoinType::ANTI:
      return jt;
  }
  return jt;
}

bool ExprUsesOnlySide(const BoundExpr* expr, size_t left_cols, bool want_left) {
  std::set<uint32_t> refs;
  CollectReferencedColumns(expr, &refs);
  if (refs.empty()) {
    return false;
  }
  for (uint32_t c : refs) {
    if (want_left && c >= left_cols) return false;
    if (!want_left && c < left_cols) return false;
  }
  return true;
}

Result<std::unique_ptr<PhysicalPlanNode>> LowerLogicalNode(
    const LogicalPlanNode& logical, const Catalog* catalog) {
  std::unique_ptr<PhysicalPlanNode> phys;

  switch (logical.kind) {
    case LogicalPlanKind::GET: {
      const auto& get = static_cast<const LogicalGet&>(logical);
      phys = std::make_unique<PhysicalSeqScanNode>(
          get.table, get.projected_col_indices, get.schema);
      break;
    }

    case LogicalPlanKind::VIRTUAL_SCAN: {
      const auto& vs = static_cast<const LogicalVirtualScan&>(logical);
      phys = std::make_unique<PhysicalVirtualScanNode>(
          vs.virtual_kind, vs.table_name, vs.projected_col_indices, vs.schema);
      break;
    }

    case LogicalPlanKind::INDEX_SCAN: {
      const auto& scan = static_cast<const LogicalIndexScan&>(logical);
      phys = std::make_unique<PhysicalIndexScanNode>(
          scan.table, scan.spec, scan.projected_col_indices, scan.schema);
      break;
    }

    case LogicalPlanKind::VALUES: {
      const auto& vals = static_cast<const LogicalValues&>(logical);
      std::vector<std::vector<std::unique_ptr<BoundExpr>>> cloned_rows;
      cloned_rows.reserve(vals.rows.size());
      for (const auto& row : vals.rows) {
        cloned_rows.push_back(CloneExprList(row));
      }
      phys = std::make_unique<PhysicalValuesNode>(vals.schema,
                                                  std::move(cloned_rows));
      break;
    }

    case LogicalPlanKind::TABLE_FUNC: {
      const auto& tf = static_cast<const LogicalTableFunc&>(logical);
      phys = std::make_unique<PhysicalTableFuncNode>(
          tf.func_name, CloneExprList(tf.args), tf.schema);
      break;
    }

    case LogicalPlanKind::UNION: {
      const auto& u = static_cast<const LogicalUnion&>(logical);
      if (u.children.size() < 2 || u.children[0] == nullptr ||
          u.children[1] == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Planner: LogicalUnion expected 2 children");
      }
      auto left_res = LowerLogicalNode(*u.children[0], catalog);
      if (!left_res.ok()) return left_res.status();
      auto right_res = LowerLogicalNode(*u.children[1], catalog);
      if (!right_res.ok()) return right_res.status();
      phys = std::make_unique<PhysicalUnionNode>(
          u.schema, std::move(left_res.value()), std::move(right_res.value()));
      break;
    }

    case LogicalPlanKind::FILTER: {
      const auto& filter = static_cast<const LogicalFilter&>(logical);
      if (filter.children.size() != 1 || filter.children[0] == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Planner: LogicalFilter expected 1 child");
      }
      auto child = LowerLogicalNode(*filter.children[0], catalog);
      if (!child.ok()) return child.status();
      phys = std::make_unique<PhysicalFilterNode>(
          filter.predicate ? filter.predicate->Clone() : nullptr, filter.schema,
          std::move(child.value()));
      break;
    }

    case LogicalPlanKind::PROJECTION: {
      const auto& proj = static_cast<const LogicalProjection&>(logical);
      if (proj.children.size() != 1 || proj.children[0] == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Planner: LogicalProjection expected 1 child");
      }
      auto child = LowerLogicalNode(*proj.children[0], catalog);
      if (!child.ok()) return child.status();
      phys = std::make_unique<PhysicalProjectionNode>(
          CloneExprList(proj.expressions), proj.schema,
          std::move(child.value()));
      break;
    }

    case LogicalPlanKind::SUBQUERY: {
      const auto& sub = static_cast<const LogicalSubquery&>(logical);
      if (sub.children.size() != 1 || sub.children[0] == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Planner: LogicalSubquery expected 1 child");
      }

      // Lower transparently to the child's physical plan while updating the
      // top operator's schema column names to match derived-table/CTE aliases.
      auto child = LowerLogicalNode(*sub.children[0], catalog);
      if (!child.ok()) return child.status();

      phys = std::move(child.value());
      for (size_t i = 0; i < phys->schema.size() && i < sub.schema.size();
           ++i) {
        phys->schema[i].name = sub.schema[i].name;
      }
      return phys;
    }

    case LogicalPlanKind::JOIN: {
      const auto& join = static_cast<const LogicalJoin&>(logical);
      if (join.children.size() < 2 || join.children[0] == nullptr ||
          join.children[1] == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Planner: LogicalJoin expected 2 children");
      }

      auto left_res = LowerLogicalNode(*join.children[0], catalog);
      if (!left_res.ok()) return left_res.status();
      auto right_res = LowerLogicalNode(*join.children[1], catalog);
      if (!right_res.ok()) return right_res.status();

      auto left_phys = std::move(left_res.value());
      auto right_phys = std::move(right_res.value());
      const size_t left_cols = left_phys->schema.size();

      std::vector<std::unique_ptr<BoundExpr>> left_keys;
      std::vector<std::unique_ptr<BoundExpr>> right_keys;
      std::vector<std::unique_ptr<BoundExpr>> residual;

      if (join.join_type != JoinType::CROSS && join.condition != nullptr) {
        std::vector<const BoundExpr*> conjuncts;
        CollectAndConjunctViews(join.condition.get(), &conjuncts);

        for (const BoundExpr* c : conjuncts) {
          if (c == nullptr) continue;
          if (c->kind == BoundExprKind::BINARY) {
            const auto& bin = static_cast<const BoundBinaryExpr&>(*c);
            if (bin.op == BinaryOp::EQ &&
                bin.left != nullptr && bin.right != nullptr &&
                bin.left->return_type == bin.right->return_type) {
              if (ExprUsesOnlySide(bin.left.get(), left_cols, true) &&
                  ExprUsesOnlySide(bin.right.get(), left_cols, false)) {
                auto lk = bin.left->Clone();
                auto rk = bin.right->Clone();
                ShiftColumnIndices(rk.get(), -static_cast<int32_t>(left_cols));
                left_keys.push_back(std::move(lk));
                right_keys.push_back(std::move(rk));
                continue;
              }
              if (ExprUsesOnlySide(bin.left.get(), left_cols, false) &&
                  ExprUsesOnlySide(bin.right.get(), left_cols, true)) {
                auto lk = bin.right->Clone();
                auto rk = bin.left->Clone();
                ShiftColumnIndices(rk.get(), -static_cast<int32_t>(left_cols));
                left_keys.push_back(std::move(lk));
                right_keys.push_back(std::move(rk));
                continue;
              }
            }
          }
          residual.push_back(c->Clone());
        }
      }

      if (left_keys.empty()) {
        // Non-equi or CROSS join lowers to PhysicalNestedLoopJoinNode.
        phys = std::make_unique<PhysicalNestedLoopJoinNode>(
            join.join_type,
            join.condition ? join.condition->Clone() : nullptr,
            std::move(left_phys), std::move(right_phys));
      } else {
        const bool is_semi_anti =
            (join.join_type == JoinType::SEMI ||
             join.join_type == JoinType::ANTI);

        // For `SEMI` / `ANTI`, `children[0]` is ALWAYS Build (subquery / logical
        // right), `children[1]` is ALWAYS Probe (outer / logical left),
        // `output_build_first = false`, and `schema` is `probe->schema` ONLY.
        // For `INNER` / `OUTER`, choose the smaller estimated input as Build.
        const bool build_is_left =
            is_semi_anti
                ? false
                : (left_phys->estimated_rows <= right_phys->estimated_rows);

        JoinType phys_jt = join.join_type;
        bool output_build_first = true;
        std::unique_ptr<PhysicalPlanNode> build_child;
        std::unique_ptr<PhysicalPlanNode> probe_child;
        std::vector<std::unique_ptr<BoundExpr>> build_keys;
        std::vector<std::unique_ptr<BoundExpr>> probe_keys;

        if (build_is_left) {
          build_child = std::move(left_phys);
          probe_child = std::move(right_phys);
          build_keys = std::move(left_keys);
          probe_keys = std::move(right_keys);
          output_build_first = true;
        } else {
          build_child = std::move(right_phys);
          probe_child = std::move(left_phys);
          build_keys = std::move(right_keys);
          probe_keys = std::move(left_keys);
          phys_jt = is_semi_anti ? join.join_type
                                 : FlipOuterJoinType(join.join_type);
          output_build_first = false;
        }

        phys = std::make_unique<PhysicalHashJoinNode>(
            phys_jt, std::move(build_keys), std::move(probe_keys),
            CombineAndConjuncts(std::move(residual)), output_build_first,
            join.schema, std::move(build_child), std::move(probe_child));
      }
      break;
    }

    case LogicalPlanKind::AGGREGATE: {
      const auto& agg = static_cast<const LogicalAggregate&>(logical);
      if (agg.children.size() != 1 || agg.children[0] == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Planner: LogicalAggregate expected 1 child");
      }
      auto child = LowerLogicalNode(*agg.children[0], catalog);
      if (!child.ok()) return child.status();

      std::vector<std::unique_ptr<BoundAggExpr>> aggs_cloned;
      aggs_cloned.reserve(agg.aggregates.size());
      for (const auto& a : agg.aggregates) {
        aggs_cloned.push_back(a ? a->CloneAgg() : nullptr);
      }

      phys = std::make_unique<PhysicalHashAggNode>(
          CloneExprList(agg.group_by), std::move(aggs_cloned), agg.schema,
          std::move(child.value()));
      break;
    }

    case LogicalPlanKind::SORT: {
      const auto& sort = static_cast<const LogicalSort&>(logical);
      if (sort.children.size() != 1 || sort.children[0] == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Planner: LogicalSort expected 1 child");
      }
      auto child = LowerLogicalNode(*sort.children[0], catalog);
      if (!child.ok()) return child.status();
      phys = std::make_unique<PhysicalSortNode>(
          CloneOrderByItems(sort.order_by), std::move(child.value()));
      break;
    }

    case LogicalPlanKind::LIMIT: {
      const auto& lim = static_cast<const LogicalLimit&>(logical);
      if (lim.children.size() != 1 || lim.children[0] == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Planner: LogicalLimit expected 1 child");
      }
      auto child = LowerLogicalNode(*lim.children[0], catalog);
      if (!child.ok()) return child.status();
      phys = std::make_unique<PhysicalLimitNode>(
          lim.limit, lim.offset, std::move(child.value()));
      break;
    }

    case LogicalPlanKind::DISTINCT: {
      const auto& dist = static_cast<const LogicalDistinct&>(logical);
      if (dist.children.size() != 1 || dist.children[0] == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Planner: LogicalDistinct expected 1 child");
      }
      auto child = LowerLogicalNode(*dist.children[0], catalog);
      if (!child.ok()) return child.status();
      phys = std::make_unique<PhysicalDistinctNode>(std::move(child.value()));
      break;
    }

    case LogicalPlanKind::INSERT: {
      const auto& ins = static_cast<const LogicalInsert&>(logical);
      if (ins.children.size() != 1 || ins.children[0] == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Planner: LogicalInsert expected 1 child");
      }
      auto child = LowerLogicalNode(*ins.children[0], catalog);
      if (!child.ok()) return child.status();
      phys = std::make_unique<PhysicalInsertNode>(
          ins.table, ins.column_indices, std::move(child.value()));
      break;
    }

    case LogicalPlanKind::UPDATE: {
      const auto& upd = static_cast<const LogicalUpdate&>(logical);
      if (upd.children.size() != 1 || upd.children[0] == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Planner: LogicalUpdate expected 1 child");
      }
      auto child = LowerLogicalNode(*upd.children[0], catalog);
      if (!child.ok()) return child.status();
      phys = std::make_unique<PhysicalUpdateNode>(
          upd.table, CloneUpdateAssignments(upd.assignments),
          std::move(child.value()));
      break;
    }

    case LogicalPlanKind::DELETE: {
      const auto& del = static_cast<const LogicalDelete&>(logical);
      if (del.children.size() != 1 || del.children[0] == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Planner: LogicalDelete expected 1 child");
      }
      auto child = LowerLogicalNode(*del.children[0], catalog);
      if (!child.ok()) return child.status();
      phys = std::make_unique<PhysicalDeleteNode>(del.table,
                                                  std::move(child.value()));
      break;
    }
  }

  if (phys == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Planner::CreatePhysicalPlan: unknown LogicalPlanKind");
  }

  const CostEstimate est = CostModel::EstimatePhysicalNode(*phys, catalog);
  phys->estimated_rows = est.rows;
  phys->estimated_cost = est.cost;
  return phys;
}

}  // namespace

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
    case BoundStmtKind::EXPLAIN:
    case BoundStmtKind::VACUUM:
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Planner::CreateLogicalPlan: DDL/control statements have no query plan");

    case BoundStmtKind::ANALYZE:
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "feature not supported: ANALYZE executes directly in Session");

    case BoundStmtKind::INSERT: {
      const auto& ins = static_cast<const BoundInsert&>(stmt);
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

      auto values_node = std::make_unique<LogicalValues>(
          std::move(values_schema), std::move(values_rows));
      return std::make_unique<LogicalInsert>(
          ins.table, ins.column_indices, std::move(values_node));
    }

    case BoundStmtKind::UPDATE: {
      const auto& upd = static_cast<const BoundUpdate&>(stmt);
      std::unique_ptr<LogicalPlanNode> cur = MakeFullTableGet(upd.table);

      if (upd.where_expr != nullptr) {
        cur = std::make_unique<LogicalFilter>(upd.where_expr->Clone(),
                                              std::move(cur));
      }

      return std::make_unique<LogicalUpdate>(
          upd.table, CloneUpdateAssignments(upd.assignments), std::move(cur));
    }

    case BoundStmtKind::DELETE: {
      const auto& del = static_cast<const BoundDelete&>(stmt);
      std::unique_ptr<LogicalPlanNode> cur = MakeFullTableGet(del.table);

      if (del.where_expr != nullptr) {
        cur = std::make_unique<LogicalFilter>(del.where_expr->Clone(),
                                              std::move(cur));
      }

      return std::make_unique<LogicalDelete>(del.table, std::move(cur));
    }

    case BoundStmtKind::SELECT: {
      const auto& sel = static_cast<const BoundSelect&>(stmt);

      if (sel.set_op != ast::SetOpKind::NONE) {
        if (sel.set_left == nullptr || sel.set_right == nullptr) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Planner::CreateLogicalPlan: UNION missing left or right");
        }
        auto left_res = Planner::CreateLogicalPlan(*sel.set_left);
        if (!left_res.ok()) return left_res.status();
        auto right_res = Planner::CreateLogicalPlan(*sel.set_right);
        if (!right_res.ok()) return right_res.status();

        std::vector<ColumnSchema> union_schema;
        union_schema.reserve(sel.select_list.size());
        for (const BoundSelectItem& item : sel.select_list) {
          union_schema.push_back(
              ColumnSchema{item.name, item.expr->return_type});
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
          cur = std::make_unique<LogicalLimit>(sel.limit, sel.offset,
                                               std::move(cur));
        }
        return cur;
      }

      if (!sel.values_rows.empty()) {
        std::vector<ColumnSchema> values_schema;
        values_schema.reserve(sel.select_list.size());
        for (const BoundSelectItem& item : sel.select_list) {
          values_schema.push_back(
              ColumnSchema{item.name, item.expr->return_type});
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
          cur = std::make_unique<LogicalLimit>(sel.limit, sel.offset,
                                               std::move(cur));
        }
        return cur;
      }

      // 1. Build `FROM` tree (single scan, subquery, join tree, or 1-row empty Values).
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
        cur = std::make_unique<LogicalValues>(
            std::vector<ColumnSchema>{}, std::move(one_empty_row));
      }

      // 2. Apply `WHERE` filter.
      if (sel.where_expr != nullptr) {
        cur = std::make_unique<LogicalFilter>(sel.where_expr->Clone(),
                                              std::move(cur));
      }

      // 3. Apply `GROUP BY` / `Aggregate` and `HAVING`, rewriting downstream
      //    `SELECT` / `HAVING` / `ORDER BY` expressions onto flat `Aggregate`
      //    output column references.
      const bool is_agg_query = !sel.group_by.empty() ||
                                !sel.aggregates.empty() ||
                                sel.having_expr != nullptr;

      std::vector<std::unique_ptr<BoundExpr>> proj_exprs;
      std::vector<ColumnSchema> proj_schema;
      proj_exprs.reserve(sel.select_list.size());
      proj_schema.reserve(sel.select_list.size());

      std::vector<BoundOrderByItem> order_items;
      order_items.reserve(sel.order_by.size());

      if (is_agg_query) {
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

        for (const BoundSelectItem& item : sel.select_list) {
          proj_schema.push_back(
              ColumnSchema{item.name, item.expr->return_type});
          proj_exprs.push_back(RewriteAggOutputRefs(
              *item.expr, sel.group_by, sel.aggregates, agg_schema));
        }

        std::unique_ptr<BoundExpr> rewritten_having;
        if (sel.having_expr != nullptr) {
          rewritten_having = RewriteAggOutputRefs(
              *sel.having_expr, sel.group_by, sel.aggregates, agg_schema);
        }

        for (const BoundOrderByItem& ob : sel.order_by) {
          order_items.push_back(BoundOrderByItem{
              RewriteAggOutputRefs(*ob.expr, sel.group_by, sel.aggregates,
                                   agg_schema),
              ob.is_desc,
              ob.nulls_first,
          });
        }

        std::vector<std::unique_ptr<BoundAggExpr>> aggs_cloned;
        aggs_cloned.reserve(sel.aggregates.size());
        for (const auto& a : sel.aggregates) {
          aggs_cloned.push_back(a ? a->CloneAgg() : nullptr);
        }

        cur = std::make_unique<LogicalAggregate>(
            CloneExprList(sel.group_by), std::move(aggs_cloned),
            std::move(agg_schema), std::move(cur));

        if (rewritten_having != nullptr) {
          cur = std::make_unique<LogicalFilter>(std::move(rewritten_having),
                                                std::move(cur));
        }
      } else {
        for (const BoundSelectItem& item : sel.select_list) {
          proj_schema.push_back(
              ColumnSchema{item.name, item.expr->return_type});
          proj_exprs.push_back(item.expr->Clone());
        }
        order_items = CloneOrderByItems(sel.order_by);
      }

      // 4. Resolve `ORDER BY` items onto `LogicalProjection` output schema,
      //    appending hidden sort columns (stripped after `LogicalSort`) when a
      //    non-DISTINCT query orders by expressions outside `select_list`.
      const size_t select_count = proj_exprs.size();
      std::vector<BoundOrderByItem> final_order_by;
      final_order_by.reserve(order_items.size());
      size_t hidden_sort_cols = 0;

      for (BoundOrderByItem& ob : order_items) {
        bool all_resolved = true;
        auto rewritten_ob = RewriteExprOnProjection(
            *ob.expr, proj_exprs, proj_schema, select_count, &all_resolved);
        if (all_resolved) {
          final_order_by.push_back(BoundOrderByItem{
              std::move(rewritten_ob),
              ob.is_desc,
              ob.nulls_first,
          });
          continue;
        }

        if (sel.is_distinct) {
          return Status::Error(
              SqlState::FEATURE_NOT_SUPPORTED,
              "for SELECT DISTINCT, ORDER BY expressions must appear in select "
              "list");
        }

        const uint32_t hidden_slot =
            static_cast<uint32_t>(proj_exprs.size());
        const std::string hidden_name =
            "__sort_" + std::to_string(hidden_sort_cols++);
        const LogicalType ob_type = ob.expr->return_type;
        proj_schema.push_back(ColumnSchema{hidden_name, ob_type});
        proj_exprs.push_back(std::move(ob.expr));
        final_order_by.push_back(BoundOrderByItem{
            std::make_unique<BoundColumnRefExpr>(hidden_slot, ob_type,
                                                 hidden_name),
            ob.is_desc,
            ob.nulls_first,
        });
      }

      // 5. Build `Projection -> [Distinct] -> [Sort] -> [Top Projection] -> [Limit]`.
      cur = std::make_unique<LogicalProjection>(
          std::move(proj_exprs), proj_schema, std::move(cur));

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
          strip_schema.push_back(proj_schema[i]);
          strip_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
              static_cast<uint32_t>(i), proj_schema[i].type,
              proj_schema[i].name));
        }
        cur = std::make_unique<LogicalProjection>(
            std::move(strip_exprs), std::move(strip_schema), std::move(cur));
      }

      if (sel.limit.has_value() || sel.offset.has_value()) {
        cur = std::make_unique<LogicalLimit>(sel.limit, sel.offset,
                                             std::move(cur));
      }

      return cur;
    }
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "Planner::CreateLogicalPlan: unknown BoundStmtKind");
}

std::unique_ptr<LogicalPlanNode> Planner::OptimizeLogicalPlan(
    std::unique_ptr<LogicalPlanNode> plan, const Catalog* catalog) {
  return Optimizer::Optimize(std::move(plan), catalog);
}

Result<std::unique_ptr<PhysicalPlanNode>> Planner::CreatePhysicalPlan(
    const LogicalPlanNode& logical, const Catalog* catalog) {
  return LowerLogicalNode(logical, catalog);
}

}  // namespace rocksql
