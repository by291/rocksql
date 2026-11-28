// =============================================================================
// optimizer/rbo.cpp — Shared Expression Utilities, RBO Passes & Costed Index Selection
// =============================================================================

#include "optimizer/optimizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <set>
#include <unordered_set>
#include <utility>
#include <vector>

#include "execution/data_chunk.hpp"
#include "execution/expression_executor.hpp"
#include "execution/vector.hpp"
#include "optimizer/cost_model.hpp"

namespace rocksql {

// =============================================================================
// Shared BoundExpr Utilities
// =============================================================================

int CompareFloat8Pg(double a, double b) noexcept {
  const bool a_nan = std::isnan(a);
  const bool b_nan = std::isnan(b);
  if (a_nan && b_nan) {
    return 0;
  }
  if (a_nan) {
    return 1;
  }
  if (b_nan) {
    return -1;
  }
  if (a < b) {
    return -1;
  }
  if (a > b) {
    return 1;
  }
  return 0;
}

int CompareNonNullSqlValues(const Value& a, const Value& b) noexcept {
  switch (a.Type().id) {
    case TypeId::BOOLEAN: {
      const int ba = a.GetBool() ? 1 : 0;
      const int bb = b.GetBool() ? 1 : 0;
      return (ba < bb) ? -1 : ((ba > bb) ? 1 : 0);
    }
    case TypeId::INT4: {
      const int32_t ia = a.GetInt4();
      const int32_t ib = b.GetInt4();
      return (ia < ib) ? -1 : ((ia > ib) ? 1 : 0);
    }
    case TypeId::INT8: {
      const int64_t ia = a.GetInt8();
      const int64_t ib = b.GetInt8();
      return (ia < ib) ? -1 : ((ia > ib) ? 1 : 0);
    }
    case TypeId::FLOAT8:
      return CompareFloat8Pg(a.GetFloat8(), b.GetFloat8());
    case TypeId::TEXT: {
      const std::string& sa = a.GetText();
      const std::string& sb = b.GetText();
      return (sa < sb) ? -1 : ((sa > sb) ? 1 : 0);
    }
    case TypeId::NUMERIC: {
      const Int128 na = a.GetNumeric();
      const Int128 nb = b.GetNumeric();
      return (na < nb) ? -1 : ((na > nb) ? 1 : 0);
    }
    case TypeId::DATE: {
      const int32_t da = a.GetDate();
      const int32_t db = b.GetDate();
      return (da < db) ? -1 : ((da > db) ? 1 : 0);
    }
    case TypeId::TIMESTAMP: {
      const int64_t ta = a.GetTimestamp();
      const int64_t tb = b.GetTimestamp();
      return (ta < tb) ? -1 : ((ta > tb) ? 1 : 0);
    }
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return 0;
  }
  return 0;
}

namespace {

bool NullableStructEquals(const BoundExpr* a, const BoundExpr* b) noexcept {
  if (a == nullptr || b == nullptr) {
    return a == b;
  }
  return BoundExprStructEquals(*a, *b);
}

bool BoundSelectStructEquals(const BoundSelect& a,
                             const BoundSelect& b) noexcept;

bool BoundTableRefStructEquals(const BoundTableRef* a,
                               const BoundTableRef* b) noexcept {
  if (a == nullptr || b == nullptr) {
    return a == b;
  }
  if (a->kind != b->kind) {
    return false;
  }
  switch (a->kind) {
    case BoundTableRefKind::BASE_TABLE: {
      const auto& ba = static_cast<const BoundBaseTableRef&>(*a);
      const auto& bb = static_cast<const BoundBaseTableRef&>(*b);
      return ba.table == bb.table && ba.alias == bb.alias &&
             ba.col_offset == bb.col_offset;
    }
    case BoundTableRefKind::VIRTUAL_TABLE: {
      const auto& va = static_cast<const BoundVirtualTableRef&>(*a);
      const auto& vb = static_cast<const BoundVirtualTableRef&>(*b);
      return va.virtual_kind == vb.virtual_kind &&
             va.table_name == vb.table_name && va.alias == vb.alias &&
             va.col_offset == vb.col_offset;
    }
    case BoundTableRefKind::SUBQUERY: {
      const auto& sa = static_cast<const BoundSubqueryTableRef&>(*a);
      const auto& sb = static_cast<const BoundSubqueryTableRef&>(*b);
      if (sa.alias != sb.alias || sa.col_offset != sb.col_offset ||
          sa.col_names != sb.col_names) {
        return false;
      }
      if (sa.subquery == nullptr || sb.subquery == nullptr) {
        return sa.subquery == sb.subquery;
      }
      return BoundSelectStructEquals(*sa.subquery, *sb.subquery);
    }
    case BoundTableRefKind::JOIN: {
      const auto& ja = static_cast<const BoundJoinRef&>(*a);
      const auto& jb = static_cast<const BoundJoinRef&>(*b);
      return ja.join_type == jb.join_type &&
             BoundTableRefStructEquals(ja.left.get(), jb.left.get()) &&
             BoundTableRefStructEquals(ja.right.get(), jb.right.get()) &&
             NullableStructEquals(ja.condition.get(), jb.condition.get());
    }
    case BoundTableRefKind::TABLE_FUNC: {
      const auto& ta = static_cast<const BoundTableFuncRef&>(*a);
      const auto& tb = static_cast<const BoundTableFuncRef&>(*b);
      if (ta.func_name != tb.func_name || ta.alias != tb.alias ||
          ta.col_name != tb.col_name || ta.col_type != tb.col_type ||
          ta.col_offset != tb.col_offset ||
          ta.args.size() != tb.args.size()) {
        return false;
      }
      for (size_t i = 0; i < ta.args.size(); ++i) {
        if (!NullableStructEquals(ta.args[i].get(), tb.args[i].get())) {
          return false;
        }
      }
      return true;
    }
  }
  return false;
}

bool BoundSelectStructEquals(const BoundSelect& a,
                             const BoundSelect& b) noexcept {
  if (a.set_op != b.set_op || a.table != b.table ||
      a.is_distinct != b.is_distinct ||
      a.limit != b.limit || a.offset != b.offset ||
      a.values_rows.size() != b.values_rows.size() ||
      a.select_list.size() != b.select_list.size() ||
      a.group_by.size() != b.group_by.size() ||
      a.aggregates.size() != b.aggregates.size() ||
      a.order_by.size() != b.order_by.size()) {
    return false;
  }
  if ((a.set_left == nullptr) != (b.set_left == nullptr) ||
      (a.set_left != nullptr &&
       !BoundSelectStructEquals(*a.set_left, *b.set_left)) ||
      (a.set_right == nullptr) != (b.set_right == nullptr) ||
      (a.set_right != nullptr &&
       !BoundSelectStructEquals(*a.set_right, *b.set_right))) {
    return false;
  }
  for (size_t r = 0; r < a.values_rows.size(); ++r) {
    if (a.values_rows[r].size() != b.values_rows[r].size()) {
      return false;
    }
    for (size_t c = 0; c < a.values_rows[r].size(); ++c) {
      if (!NullableStructEquals(a.values_rows[r][c].get(),
                                b.values_rows[r][c].get())) {
        return false;
      }
    }
  }
  if (!BoundTableRefStructEquals(a.from_ref.get(), b.from_ref.get()) ||
      !NullableStructEquals(a.where_expr.get(), b.where_expr.get()) ||
      !NullableStructEquals(a.having_expr.get(), b.having_expr.get())) {
    return false;
  }
  for (size_t i = 0; i < a.select_list.size(); ++i) {
    if (a.select_list[i].name != b.select_list[i].name ||
        !NullableStructEquals(a.select_list[i].expr.get(),
                              b.select_list[i].expr.get())) {
      return false;
    }
  }
  for (size_t i = 0; i < a.group_by.size(); ++i) {
    if (!NullableStructEquals(a.group_by[i].get(), b.group_by[i].get())) {
      return false;
    }
  }
  for (size_t i = 0; i < a.aggregates.size(); ++i) {
    if (!NullableStructEquals(a.aggregates[i].get(), b.aggregates[i].get())) {
      return false;
    }
  }
  for (size_t i = 0; i < a.order_by.size(); ++i) {
    if (a.order_by[i].is_desc != b.order_by[i].is_desc ||
        a.order_by[i].nulls_first != b.order_by[i].nulls_first ||
        !NullableStructEquals(a.order_by[i].expr.get(),
                              b.order_by[i].expr.get())) {
      return false;
    }
  }
  return true;
}

void CollectSubqueryOuterRefsRecursive(const BoundSelect& sel,
                                       uint32_t target_depth,
                                       std::set<uint32_t>* out_cols,
                                       bool* out_any_outer_ref);

void CollectExprOuterRefs(const BoundExpr* expr, uint32_t target_depth,
                          std::set<uint32_t>* out_cols,
                          bool* out_any_outer_ref) {
  if (expr == nullptr) {
    return;
  }
  switch (expr->kind) {
    case BoundExprKind::CONSTANT:
    case BoundExprKind::PARAM:
    case BoundExprKind::COLUMN_REF:
      return;
    case BoundExprKind::OUTER_COLUMN_REF: {
      const auto& oref = static_cast<const BoundOuterColRefExpr&>(*expr);
      if (oref.outer_depth == target_depth) {
        out_cols->insert(oref.outer_col_idx);
        *out_any_outer_ref = true;
      } else if (oref.outer_depth > target_depth) {
        *out_any_outer_ref = true;
      }
      return;
    }
    case BoundExprKind::UNARY:
      CollectExprOuterRefs(static_cast<const BoundUnaryExpr&>(*expr).arg.get(),
                           target_depth, out_cols, out_any_outer_ref);
      return;
    case BoundExprKind::BINARY: {
      const auto& b = static_cast<const BoundBinaryExpr&>(*expr);
      CollectExprOuterRefs(b.left.get(), target_depth, out_cols,
                           out_any_outer_ref);
      CollectExprOuterRefs(b.right.get(), target_depth, out_cols,
                           out_any_outer_ref);
      return;
    }
    case BoundExprKind::BOOL:
      for (const auto& a : static_cast<const BoundBoolExpr&>(*expr).args) {
        CollectExprOuterRefs(a.get(), target_depth, out_cols, out_any_outer_ref);
      }
      return;
    case BoundExprKind::NULL_TEST:
      CollectExprOuterRefs(
          static_cast<const BoundNullTestExpr&>(*expr).arg.get(), target_depth,
          out_cols, out_any_outer_ref);
      return;
    case BoundExprKind::CAST:
      CollectExprOuterRefs(static_cast<const BoundCastExpr&>(*expr).arg.get(),
                           target_depth, out_cols, out_any_outer_ref);
      return;
    case BoundExprKind::CASE: {
      const auto& cs = static_cast<const BoundCaseExpr&>(*expr);
      for (const auto& w : cs.whens) {
        CollectExprOuterRefs(w.cond.get(), target_depth, out_cols,
                             out_any_outer_ref);
        CollectExprOuterRefs(w.result.get(), target_depth, out_cols,
                             out_any_outer_ref);
      }
      CollectExprOuterRefs(cs.else_expr.get(), target_depth, out_cols,
                           out_any_outer_ref);
      return;
    }
    case BoundExprKind::COALESCE:
      for (const auto& a :
           static_cast<const BoundCoalesceExpr&>(*expr).args) {
        CollectExprOuterRefs(a.get(), target_depth, out_cols, out_any_outer_ref);
      }
      return;
    case BoundExprKind::SCALAR_FUNC:
      for (const auto& a :
           static_cast<const BoundScalarFuncExpr&>(*expr).args) {
        CollectExprOuterRefs(a.get(), target_depth, out_cols, out_any_outer_ref);
      }
      return;
    case BoundExprKind::AGGREGATE: {
      const auto& agg = static_cast<const BoundAggExpr&>(*expr);
      CollectExprOuterRefs(agg.arg.get(), target_depth, out_cols,
                           out_any_outer_ref);
      CollectExprOuterRefs(agg.delim.get(), target_depth, out_cols,
                           out_any_outer_ref);
      return;
    }
    case BoundExprKind::SUBQUERY: {
      const auto& sub = static_cast<const BoundSubqueryExpr&>(*expr);
      CollectExprOuterRefs(sub.test_expr.get(), target_depth, out_cols,
                           out_any_outer_ref);
      if (sub.subquery != nullptr) {
        CollectSubqueryOuterRefsRecursive(*sub.subquery, target_depth + 1,
                                          out_cols, out_any_outer_ref);
      }
      return;
    }
  }
}

void CollectTableRefOuterRefs(const BoundTableRef* ref, uint32_t target_depth,
                              std::set<uint32_t>* out_cols,
                              bool* out_any_outer_ref) {
  if (ref == nullptr) {
    return;
  }
  switch (ref->kind) {
    case BoundTableRefKind::BASE_TABLE:
    case BoundTableRefKind::VIRTUAL_TABLE:
      return;
    case BoundTableRefKind::SUBQUERY: {
      const auto& s = static_cast<const BoundSubqueryTableRef&>(*ref);
      if (s.subquery != nullptr) {
        CollectSubqueryOuterRefsRecursive(*s.subquery, target_depth, out_cols,
                                          out_any_outer_ref);
      }
      return;
    }
    case BoundTableRefKind::JOIN: {
      const auto& j = static_cast<const BoundJoinRef&>(*ref);
      CollectTableRefOuterRefs(j.left.get(), target_depth, out_cols,
                               out_any_outer_ref);
      CollectTableRefOuterRefs(j.right.get(), target_depth, out_cols,
                               out_any_outer_ref);
      CollectExprOuterRefs(j.condition.get(), target_depth, out_cols,
                           out_any_outer_ref);
      return;
    }
    case BoundTableRefKind::TABLE_FUNC: {
      const auto& tf = static_cast<const BoundTableFuncRef&>(*ref);
      for (const auto& a : tf.args) {
        CollectExprOuterRefs(a.get(), target_depth, out_cols,
                             out_any_outer_ref);
      }
      return;
    }
  }
}

void CollectSubqueryOuterRefsRecursive(const BoundSelect& sel,
                                       uint32_t target_depth,
                                       std::set<uint32_t>* out_cols,
                                       bool* out_any_outer_ref) {
  if (sel.set_left != nullptr) {
    CollectSubqueryOuterRefsRecursive(*sel.set_left, target_depth, out_cols,
                                      out_any_outer_ref);
  }
  if (sel.set_right != nullptr) {
    CollectSubqueryOuterRefsRecursive(*sel.set_right, target_depth, out_cols,
                                      out_any_outer_ref);
  }
  for (const auto& row : sel.values_rows) {
    for (const auto& cell : row) {
      CollectExprOuterRefs(cell.get(), target_depth, out_cols,
                           out_any_outer_ref);
    }
  }
  CollectTableRefOuterRefs(sel.from_ref.get(), target_depth, out_cols,
                           out_any_outer_ref);
  CollectExprOuterRefs(sel.where_expr.get(), target_depth, out_cols,
                       out_any_outer_ref);
  for (const BoundSelectItem& item : sel.select_list) {
    CollectExprOuterRefs(item.expr.get(), target_depth, out_cols,
                         out_any_outer_ref);
  }
  for (const auto& gb : sel.group_by) {
    CollectExprOuterRefs(gb.get(), target_depth, out_cols, out_any_outer_ref);
  }
  for (const auto& agg : sel.aggregates) {
    CollectExprOuterRefs(agg.get(), target_depth, out_cols, out_any_outer_ref);
  }
  CollectExprOuterRefs(sel.having_expr.get(), target_depth, out_cols,
                       out_any_outer_ref);
  for (const BoundOrderByItem& ob : sel.order_by) {
    CollectExprOuterRefs(ob.expr.get(), target_depth, out_cols,
                         out_any_outer_ref);
  }
}

void RewriteExprOuterColRefs(BoundExpr* expr, uint32_t target_depth,
                             const std::function<uint32_t(uint32_t)>& map_fn) {
  if (expr == nullptr) {
    return;
  }
  switch (expr->kind) {
    case BoundExprKind::CONSTANT:
    case BoundExprKind::PARAM:
    case BoundExprKind::COLUMN_REF:
      return;
    case BoundExprKind::OUTER_COLUMN_REF: {
      auto& oref = static_cast<BoundOuterColRefExpr&>(*expr);
      if (oref.outer_depth == target_depth) {
        oref.outer_col_idx = map_fn(oref.outer_col_idx);
      }
      return;
    }
    case BoundExprKind::UNARY:
      RewriteExprOuterColRefs(static_cast<BoundUnaryExpr&>(*expr).arg.get(),
                              target_depth, map_fn);
      return;
    case BoundExprKind::BINARY: {
      auto& b = static_cast<BoundBinaryExpr&>(*expr);
      RewriteExprOuterColRefs(b.left.get(), target_depth, map_fn);
      RewriteExprOuterColRefs(b.right.get(), target_depth, map_fn);
      return;
    }
    case BoundExprKind::BOOL:
      for (auto& a : static_cast<BoundBoolExpr&>(*expr).args) {
        RewriteExprOuterColRefs(a.get(), target_depth, map_fn);
      }
      return;
    case BoundExprKind::NULL_TEST:
      RewriteExprOuterColRefs(static_cast<BoundNullTestExpr&>(*expr).arg.get(),
                              target_depth, map_fn);
      return;
    case BoundExprKind::CAST:
      RewriteExprOuterColRefs(static_cast<BoundCastExpr&>(*expr).arg.get(),
                              target_depth, map_fn);
      return;
    case BoundExprKind::CASE: {
      auto& cs = static_cast<BoundCaseExpr&>(*expr);
      for (auto& w : cs.whens) {
        RewriteExprOuterColRefs(w.cond.get(), target_depth, map_fn);
        RewriteExprOuterColRefs(w.result.get(), target_depth, map_fn);
      }
      RewriteExprOuterColRefs(cs.else_expr.get(), target_depth, map_fn);
      return;
    }
    case BoundExprKind::COALESCE:
      for (auto& a : static_cast<BoundCoalesceExpr&>(*expr).args) {
        RewriteExprOuterColRefs(a.get(), target_depth, map_fn);
      }
      return;
    case BoundExprKind::SCALAR_FUNC:
      for (auto& a : static_cast<BoundScalarFuncExpr&>(*expr).args) {
        RewriteExprOuterColRefs(a.get(), target_depth, map_fn);
      }
      return;
    case BoundExprKind::AGGREGATE: {
      auto& agg = static_cast<BoundAggExpr&>(*expr);
      RewriteExprOuterColRefs(agg.arg.get(), target_depth, map_fn);
      RewriteExprOuterColRefs(agg.delim.get(), target_depth, map_fn);
      return;
    }
    case BoundExprKind::SUBQUERY: {
      auto& sub = static_cast<BoundSubqueryExpr&>(*expr);
      RewriteExprOuterColRefs(sub.test_expr.get(), target_depth, map_fn);
      if (sub.subquery != nullptr) {
        RewriteSelectOuterColRefs(sub.subquery.get(), target_depth + 1, map_fn);
      }
      return;
    }
  }
}

void RewriteTableRefOuterColRefs(
    BoundTableRef* ref, uint32_t target_depth,
    const std::function<uint32_t(uint32_t)>& map_fn) {
  if (ref == nullptr) {
    return;
  }
  switch (ref->kind) {
    case BoundTableRefKind::BASE_TABLE:
    case BoundTableRefKind::VIRTUAL_TABLE:
      return;
    case BoundTableRefKind::SUBQUERY: {
      auto& s = static_cast<BoundSubqueryTableRef&>(*ref);
      if (s.subquery != nullptr) {
        RewriteSelectOuterColRefs(s.subquery.get(), target_depth, map_fn);
      }
      return;
    }
    case BoundTableRefKind::JOIN: {
      auto& j = static_cast<BoundJoinRef&>(*ref);
      RewriteTableRefOuterColRefs(j.left.get(), target_depth, map_fn);
      RewriteTableRefOuterColRefs(j.right.get(), target_depth, map_fn);
      RewriteExprOuterColRefs(j.condition.get(), target_depth, map_fn);
      return;
    }
    case BoundTableRefKind::TABLE_FUNC: {
      auto& tf = static_cast<BoundTableFuncRef&>(*ref);
      for (auto& a : tf.args) {
        RewriteExprOuterColRefs(a.get(), target_depth, map_fn);
      }
      return;
    }
  }
}

}  // namespace

void RefreshSubqueryOuterRefs(BoundSubqueryExpr* sub) {
  if (sub == nullptr) {
    return;
  }
  std::set<uint32_t> outer_cols;
  bool any_outer_ref = false;
  if (sub->subquery != nullptr) {
    CollectSubqueryOuterRefsRecursive(*sub->subquery, /*target_depth=*/1,
                                      &outer_cols, &any_outer_ref);
  }
  sub->outer_col_indices.assign(outer_cols.begin(), outer_cols.end());
  sub->is_correlated = any_outer_ref;
}

void RewriteSelectOuterColRefs(
    BoundSelect* sel, uint32_t target_depth,
    const std::function<uint32_t(uint32_t)>& map_fn) {
  if (sel == nullptr) {
    return;
  }
  RewriteSelectOuterColRefs(sel->set_left.get(), target_depth, map_fn);
  RewriteSelectOuterColRefs(sel->set_right.get(), target_depth, map_fn);
  for (auto& row : sel->values_rows) {
    for (auto& cell : row) {
      RewriteExprOuterColRefs(cell.get(), target_depth, map_fn);
    }
  }
  RewriteTableRefOuterColRefs(sel->from_ref.get(), target_depth, map_fn);
  RewriteExprOuterColRefs(sel->where_expr.get(), target_depth, map_fn);
  for (BoundSelectItem& item : sel->select_list) {
    RewriteExprOuterColRefs(item.expr.get(), target_depth, map_fn);
  }
  for (auto& gb : sel->group_by) {
    RewriteExprOuterColRefs(gb.get(), target_depth, map_fn);
  }
  for (auto& agg : sel->aggregates) {
    RewriteExprOuterColRefs(agg.get(), target_depth, map_fn);
  }
  RewriteExprOuterColRefs(sel->having_expr.get(), target_depth, map_fn);
  for (BoundOrderByItem& ob : sel->order_by) {
    RewriteExprOuterColRefs(ob.expr.get(), target_depth, map_fn);
  }
}

bool BoundExprStructEquals(const BoundExpr& a, const BoundExpr& b) noexcept {
  if (a.kind != b.kind || a.return_type != b.return_type) {
    return false;
  }

  switch (a.kind) {
    case BoundExprKind::CONSTANT: {
      const Value& va = static_cast<const BoundConstantExpr&>(a).value;
      const Value& vb = static_cast<const BoundConstantExpr&>(b).value;
      if (va.IsNull() && vb.IsNull()) {
        return true;
      }
      if (va.IsNull() != vb.IsNull()) {
        return false;
      }
      if (va.Type().id == TypeId::FLOAT8 && vb.Type().id == TypeId::FLOAT8 &&
          std::isnan(va.GetFloat8()) && std::isnan(vb.GetFloat8())) {
        return true;
      }
      return va == vb;
    }

    case BoundExprKind::COLUMN_REF:
      return static_cast<const BoundColumnRefExpr&>(a).col_idx ==
             static_cast<const BoundColumnRefExpr&>(b).col_idx;

    case BoundExprKind::OUTER_COLUMN_REF: {
      const auto& oa = static_cast<const BoundOuterColRefExpr&>(a);
      const auto& ob = static_cast<const BoundOuterColRefExpr&>(b);
      return oa.outer_depth == ob.outer_depth &&
             oa.outer_col_idx == ob.outer_col_idx;
    }

    case BoundExprKind::PARAM:
      return static_cast<const BoundParamExpr&>(a).param_idx ==
             static_cast<const BoundParamExpr&>(b).param_idx;

    case BoundExprKind::UNARY: {
      const auto& ua = static_cast<const BoundUnaryExpr&>(a);
      const auto& ub = static_cast<const BoundUnaryExpr&>(b);
      return ua.op == ub.op &&
             NullableStructEquals(ua.arg.get(), ub.arg.get());
    }

    case BoundExprKind::BINARY: {
      const auto& ba = static_cast<const BoundBinaryExpr&>(a);
      const auto& bb = static_cast<const BoundBinaryExpr&>(b);
      return ba.op == bb.op &&
             NullableStructEquals(ba.left.get(), bb.left.get()) &&
             NullableStructEquals(ba.right.get(), bb.right.get());
    }

    case BoundExprKind::BOOL: {
      const auto& ba = static_cast<const BoundBoolExpr&>(a);
      const auto& bb = static_cast<const BoundBoolExpr&>(b);
      if (ba.op != bb.op || ba.args.size() != bb.args.size()) {
        return false;
      }
      for (size_t i = 0; i < ba.args.size(); ++i) {
        if (!NullableStructEquals(ba.args[i].get(), bb.args[i].get())) {
          return false;
        }
      }
      return true;
    }

    case BoundExprKind::NULL_TEST: {
      const auto& na = static_cast<const BoundNullTestExpr&>(a);
      const auto& nb = static_cast<const BoundNullTestExpr&>(b);
      return na.op == nb.op &&
             NullableStructEquals(na.arg.get(), nb.arg.get());
    }

    case BoundExprKind::CAST:
      return NullableStructEquals(
          static_cast<const BoundCastExpr&>(a).arg.get(),
          static_cast<const BoundCastExpr&>(b).arg.get());

    case BoundExprKind::CASE: {
      const auto& ca = static_cast<const BoundCaseExpr&>(a);
      const auto& cb = static_cast<const BoundCaseExpr&>(b);
      if (ca.whens.size() != cb.whens.size() ||
          !NullableStructEquals(ca.else_expr.get(), cb.else_expr.get())) {
        return false;
      }
      for (size_t i = 0; i < ca.whens.size(); ++i) {
        if (!NullableStructEquals(ca.whens[i].cond.get(),
                                  cb.whens[i].cond.get()) ||
            !NullableStructEquals(ca.whens[i].result.get(),
                                  cb.whens[i].result.get())) {
          return false;
        }
      }
      return true;
    }

    case BoundExprKind::COALESCE: {
      const auto& ca = static_cast<const BoundCoalesceExpr&>(a);
      const auto& cb = static_cast<const BoundCoalesceExpr&>(b);
      if (ca.args.size() != cb.args.size()) {
        return false;
      }
      for (size_t i = 0; i < ca.args.size(); ++i) {
        if (!NullableStructEquals(ca.args[i].get(), cb.args[i].get())) {
          return false;
        }
      }
      return true;
    }

    case BoundExprKind::SCALAR_FUNC: {
      const auto& sa = static_cast<const BoundScalarFuncExpr&>(a);
      const auto& sb = static_cast<const BoundScalarFuncExpr&>(b);
      if (sa.func != sb.func || sa.args.size() != sb.args.size()) {
        return false;
      }
      for (size_t i = 0; i < sa.args.size(); ++i) {
        if (!NullableStructEquals(sa.args[i].get(), sb.args[i].get())) {
          return false;
        }
      }
      return true;
    }

    case BoundExprKind::AGGREGATE: {
      const auto& aa = static_cast<const BoundAggExpr&>(a);
      const auto& ab = static_cast<const BoundAggExpr&>(b);
      return aa.func == ab.func &&
             NullableStructEquals(aa.arg.get(), ab.arg.get()) &&
             NullableStructEquals(aa.delim.get(), ab.delim.get());
    }

    case BoundExprKind::SUBQUERY: {
      const auto& sa = static_cast<const BoundSubqueryExpr&>(a);
      const auto& sb = static_cast<const BoundSubqueryExpr&>(b);
      if (sa.sub_kind != sb.sub_kind ||
          !NullableStructEquals(sa.test_expr.get(), sb.test_expr.get())) {
        return false;
      }
      if (sa.subquery == nullptr || sb.subquery == nullptr) {
        return sa.subquery == sb.subquery;
      }
      return BoundSelectStructEquals(*sa.subquery, *sb.subquery);
    }
  }

  return false;
}

void CollectReferencedColumns(const BoundExpr* expr,
                              std::set<uint32_t>* out_cols) {
  if (expr == nullptr) {
    return;
  }

  switch (expr->kind) {
    case BoundExprKind::CONSTANT:
    case BoundExprKind::PARAM:
    case BoundExprKind::OUTER_COLUMN_REF:
      return;

    case BoundExprKind::COLUMN_REF:
      out_cols->insert(static_cast<const BoundColumnRefExpr&>(*expr).col_idx);
      return;

    case BoundExprKind::UNARY:
      CollectReferencedColumns(
          static_cast<const BoundUnaryExpr&>(*expr).arg.get(), out_cols);
      return;

    case BoundExprKind::BINARY: {
      const auto& b = static_cast<const BoundBinaryExpr&>(*expr);
      CollectReferencedColumns(b.left.get(), out_cols);
      CollectReferencedColumns(b.right.get(), out_cols);
      return;
    }

    case BoundExprKind::BOOL:
      for (const auto& arg : static_cast<const BoundBoolExpr&>(*expr).args) {
        CollectReferencedColumns(arg.get(), out_cols);
      }
      return;

    case BoundExprKind::NULL_TEST:
      CollectReferencedColumns(
          static_cast<const BoundNullTestExpr&>(*expr).arg.get(), out_cols);
      return;

    case BoundExprKind::CAST:
      CollectReferencedColumns(
          static_cast<const BoundCastExpr&>(*expr).arg.get(), out_cols);
      return;

    case BoundExprKind::CASE: {
      const auto& cs = static_cast<const BoundCaseExpr&>(*expr);
      for (const auto& w : cs.whens) {
        CollectReferencedColumns(w.cond.get(), out_cols);
        CollectReferencedColumns(w.result.get(), out_cols);
      }
      CollectReferencedColumns(cs.else_expr.get(), out_cols);
      return;
    }

    case BoundExprKind::COALESCE:
      for (const auto& arg :
           static_cast<const BoundCoalesceExpr&>(*expr).args) {
        CollectReferencedColumns(arg.get(), out_cols);
      }
      return;

    case BoundExprKind::SCALAR_FUNC:
      for (const auto& arg :
           static_cast<const BoundScalarFuncExpr&>(*expr).args) {
        CollectReferencedColumns(arg.get(), out_cols);
      }
      return;

    case BoundExprKind::AGGREGATE: {
      const auto& agg = static_cast<const BoundAggExpr&>(*expr);
      CollectReferencedColumns(agg.arg.get(), out_cols);
      CollectReferencedColumns(agg.delim.get(), out_cols);
      return;
    }

    case BoundExprKind::SUBQUERY: {
      const auto& sub = static_cast<const BoundSubqueryExpr&>(*expr);
      CollectReferencedColumns(sub.test_expr.get(), out_cols);
      for (uint32_t c : sub.outer_col_indices) {
        out_cols->insert(c);
      }
      return;
    }
  }
}

void RemapColumnIndices(BoundExpr* expr,
                        const std::vector<uint32_t>& old_to_new) {
  if (expr == nullptr) {
    return;
  }

  switch (expr->kind) {
    case BoundExprKind::CONSTANT:
    case BoundExprKind::PARAM:
    case BoundExprKind::OUTER_COLUMN_REF:
      return;

    case BoundExprKind::COLUMN_REF: {
      auto& ref = static_cast<BoundColumnRefExpr&>(*expr);
      if (ref.col_idx < old_to_new.size()) {
        ref.col_idx = old_to_new[ref.col_idx];
      }
      return;
    }

    case BoundExprKind::UNARY:
      RemapColumnIndices(static_cast<BoundUnaryExpr&>(*expr).arg.get(),
                         old_to_new);
      return;

    case BoundExprKind::BINARY: {
      auto& b = static_cast<BoundBinaryExpr&>(*expr);
      RemapColumnIndices(b.left.get(), old_to_new);
      RemapColumnIndices(b.right.get(), old_to_new);
      return;
    }

    case BoundExprKind::BOOL:
      for (auto& arg : static_cast<BoundBoolExpr&>(*expr).args) {
        RemapColumnIndices(arg.get(), old_to_new);
      }
      return;

    case BoundExprKind::NULL_TEST:
      RemapColumnIndices(static_cast<BoundNullTestExpr&>(*expr).arg.get(),
                         old_to_new);
      return;

    case BoundExprKind::CAST:
      RemapColumnIndices(static_cast<BoundCastExpr&>(*expr).arg.get(),
                         old_to_new);
      return;

    case BoundExprKind::CASE: {
      auto& cs = static_cast<BoundCaseExpr&>(*expr);
      for (auto& w : cs.whens) {
        RemapColumnIndices(w.cond.get(), old_to_new);
        RemapColumnIndices(w.result.get(), old_to_new);
      }
      RemapColumnIndices(cs.else_expr.get(), old_to_new);
      return;
    }

    case BoundExprKind::COALESCE:
      for (auto& arg : static_cast<BoundCoalesceExpr&>(*expr).args) {
        RemapColumnIndices(arg.get(), old_to_new);
      }
      return;

    case BoundExprKind::SCALAR_FUNC:
      for (auto& arg : static_cast<BoundScalarFuncExpr&>(*expr).args) {
        RemapColumnIndices(arg.get(), old_to_new);
      }
      return;

    case BoundExprKind::AGGREGATE: {
      auto& agg = static_cast<BoundAggExpr&>(*expr);
      RemapColumnIndices(agg.arg.get(), old_to_new);
      RemapColumnIndices(agg.delim.get(), old_to_new);
      return;
    }

    case BoundExprKind::SUBQUERY: {
      auto& sub = static_cast<BoundSubqueryExpr&>(*expr);
      RemapColumnIndices(sub.test_expr.get(), old_to_new);
      if (sub.is_correlated && sub.subquery != nullptr) {
        RewriteSelectOuterColRefs(
            sub.subquery.get(), /*target_depth=*/1,
            [&old_to_new](uint32_t old_idx) -> uint32_t {
              return (old_idx < old_to_new.size()) ? old_to_new[old_idx]
                                                   : old_idx;
            });
        RefreshSubqueryOuterRefs(&sub);
        sub.ReassignSubqueryId();
      }
      return;
    }
  }
}

void ShiftColumnIndices(BoundExpr* expr, int32_t delta) {
  if (expr == nullptr || delta == 0) {
    return;
  }

  switch (expr->kind) {
    case BoundExprKind::CONSTANT:
    case BoundExprKind::PARAM:
    case BoundExprKind::OUTER_COLUMN_REF:
      return;

    case BoundExprKind::COLUMN_REF: {
      auto& ref = static_cast<BoundColumnRefExpr&>(*expr);
      ref.col_idx =
          static_cast<uint32_t>(static_cast<int32_t>(ref.col_idx) + delta);
      return;
    }

    case BoundExprKind::UNARY:
      ShiftColumnIndices(static_cast<BoundUnaryExpr&>(*expr).arg.get(), delta);
      return;

    case BoundExprKind::BINARY: {
      auto& b = static_cast<BoundBinaryExpr&>(*expr);
      ShiftColumnIndices(b.left.get(), delta);
      ShiftColumnIndices(b.right.get(), delta);
      return;
    }

    case BoundExprKind::BOOL:
      for (auto& arg : static_cast<BoundBoolExpr&>(*expr).args) {
        ShiftColumnIndices(arg.get(), delta);
      }
      return;

    case BoundExprKind::NULL_TEST:
      ShiftColumnIndices(static_cast<BoundNullTestExpr&>(*expr).arg.get(),
                         delta);
      return;

    case BoundExprKind::CAST:
      ShiftColumnIndices(static_cast<BoundCastExpr&>(*expr).arg.get(), delta);
      return;

    case BoundExprKind::CASE: {
      auto& cs = static_cast<BoundCaseExpr&>(*expr);
      for (auto& w : cs.whens) {
        ShiftColumnIndices(w.cond.get(), delta);
        ShiftColumnIndices(w.result.get(), delta);
      }
      ShiftColumnIndices(cs.else_expr.get(), delta);
      return;
    }

    case BoundExprKind::COALESCE:
      for (auto& arg : static_cast<BoundCoalesceExpr&>(*expr).args) {
        ShiftColumnIndices(arg.get(), delta);
      }
      return;

    case BoundExprKind::SCALAR_FUNC:
      for (auto& arg : static_cast<BoundScalarFuncExpr&>(*expr).args) {
        ShiftColumnIndices(arg.get(), delta);
      }
      return;

    case BoundExprKind::AGGREGATE: {
      auto& agg = static_cast<BoundAggExpr&>(*expr);
      ShiftColumnIndices(agg.arg.get(), delta);
      ShiftColumnIndices(agg.delim.get(), delta);
      return;
    }

    case BoundExprKind::SUBQUERY: {
      auto& sub = static_cast<BoundSubqueryExpr&>(*expr);
      ShiftColumnIndices(sub.test_expr.get(), delta);
      if (sub.is_correlated && sub.subquery != nullptr) {
        RewriteSelectOuterColRefs(
            sub.subquery.get(), /*target_depth=*/1,
            [delta](uint32_t old_idx) -> uint32_t {
              return static_cast<uint32_t>(static_cast<int32_t>(old_idx) +
                                           delta);
            });
        RefreshSubqueryOuterRefs(&sub);
        sub.ReassignSubqueryId();
      }
      return;
    }
  }
}

void FlattenAndConjuncts(std::unique_ptr<BoundExpr> expr,
                         std::vector<std::unique_ptr<BoundExpr>>* out) {
  if (expr == nullptr) {
    return;
  }
  if (expr->kind == BoundExprKind::BOOL) {
    auto& b = static_cast<BoundBoolExpr&>(*expr);
    if (b.op == BoolOp::AND) {
      for (auto& arg : b.args) {
        FlattenAndConjuncts(std::move(arg), out);
      }
      return;
    }
  }
  out->push_back(std::move(expr));
}

void CollectAndConjunctViews(const BoundExpr* expr,
                             std::vector<const BoundExpr*>* out) {
  if (expr == nullptr) {
    return;
  }
  if (expr->kind == BoundExprKind::BOOL) {
    const auto& b = static_cast<const BoundBoolExpr&>(*expr);
    if (b.op == BoolOp::AND) {
      for (const auto& arg : b.args) {
        CollectAndConjunctViews(arg.get(), out);
      }
      return;
    }
  }
  out->push_back(expr);
}

std::unique_ptr<BoundExpr> CombineAndConjuncts(
    std::vector<std::unique_ptr<BoundExpr>> conjuncts) {
  if (conjuncts.empty()) {
    return nullptr;
  }
  if (conjuncts.size() == 1) {
    return std::move(conjuncts[0]);
  }
  return std::make_unique<BoundBoolExpr>(BoolOp::AND, std::move(conjuncts));
}

std::vector<std::unique_ptr<BoundExpr>> CloneExprList(
    const std::vector<std::unique_ptr<BoundExpr>>& src) {
  std::vector<std::unique_ptr<BoundExpr>> out;
  out.reserve(src.size());
  for (const auto& e : src) {
    out.push_back(e ? e->Clone() : nullptr);
  }
  return out;
}

const BoundColumnRefExpr* UnwrapCastColumnRef(const BoundExpr* expr) noexcept {
  while (expr != nullptr && expr->kind == BoundExprKind::CAST) {
    expr = static_cast<const BoundCastExpr&>(*expr).arg.get();
  }
  if (expr != nullptr && expr->kind == BoundExprKind::COLUMN_REF) {
    return static_cast<const BoundColumnRefExpr*>(expr);
  }
  return nullptr;
}

// =============================================================================
// Pass 1: Constant Folding & Boolean Simplification
// =============================================================================

namespace {

template <typename T>
bool ApplyComparison(BinaryOp op, const T& lhs, const T& rhs) {
  switch (op) {
    case BinaryOp::EQ:
      return lhs == rhs;
    case BinaryOp::NEQ:
      return lhs != rhs;
    case BinaryOp::LT:
      return lhs < rhs;
    case BinaryOp::LTE:
      return lhs <= rhs;
    case BinaryOp::GT:
      return lhs > rhs;
    case BinaryOp::GTE:
      return lhs >= rhs;
    default:
      return false;
  }
}

bool ApplyFloat8Comparison(BinaryOp op, double lhs, double rhs) noexcept {
  const int cmp = CompareFloat8Pg(lhs, rhs);
  switch (op) {
    case BinaryOp::EQ:
      return cmp == 0;
    case BinaryOp::NEQ:
      return cmp != 0;
    case BinaryOp::LT:
      return cmp < 0;
    case BinaryOp::LTE:
      return cmp <= 0;
    case BinaryOp::GT:
      return cmp > 0;
    case BinaryOp::GTE:
      return cmp >= 0;
    default:
      return false;
  }
}

// Returns true if evaluating `expr` could raise a runtime SQL error (22003,
// 22012, 22P02), so `FALSE AND expr` / `TRUE OR expr` stays careful not to
// discard an expression that might fault at runtime.
bool MayRaiseRuntimeError(const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return false;
  }
  switch (expr->kind) {
    case BoundExprKind::CONSTANT:
    case BoundExprKind::COLUMN_REF:
    case BoundExprKind::OUTER_COLUMN_REF:
      return false;
    case BoundExprKind::PARAM:
    case BoundExprKind::SUBQUERY:
      return true;
    case BoundExprKind::UNARY: {
      const auto& u = static_cast<const BoundUnaryExpr&>(*expr);
      return u.op == UnaryOp::MINUS || MayRaiseRuntimeError(u.arg.get());
    }
    case BoundExprKind::BINARY: {
      const auto& b = static_cast<const BoundBinaryExpr&>(*expr);
      if (b.op == BinaryOp::ADD || b.op == BinaryOp::SUB ||
          b.op == BinaryOp::MUL || b.op == BinaryOp::DIV ||
          b.op == BinaryOp::MOD || b.op == BinaryOp::REGEX_MATCH ||
          b.op == BinaryOp::REGEX_NOT_MATCH || b.op == BinaryOp::REGEX_IMATCH ||
          b.op == BinaryOp::REGEX_NOT_IMATCH) {
        return true;
      }
      return MayRaiseRuntimeError(b.left.get()) ||
             MayRaiseRuntimeError(b.right.get());
    }
    case BoundExprKind::BOOL:
      for (const auto& a : static_cast<const BoundBoolExpr&>(*expr).args) {
        if (MayRaiseRuntimeError(a.get())) return true;
      }
      return false;
    case BoundExprKind::NULL_TEST:
      return MayRaiseRuntimeError(
          static_cast<const BoundNullTestExpr&>(*expr).arg.get());
    case BoundExprKind::CAST:
      return true;
    case BoundExprKind::CASE: {
      const auto& cs = static_cast<const BoundCaseExpr&>(*expr);
      for (const auto& w : cs.whens) {
        if (MayRaiseRuntimeError(w.cond.get()) ||
            MayRaiseRuntimeError(w.result.get())) {
          return true;
        }
      }
      return MayRaiseRuntimeError(cs.else_expr.get());
    }
    case BoundExprKind::COALESCE:
      for (const auto& a :
           static_cast<const BoundCoalesceExpr&>(*expr).args) {
        if (MayRaiseRuntimeError(a.get())) return true;
      }
      return false;
    case BoundExprKind::SCALAR_FUNC:
      return true;
    case BoundExprKind::AGGREGATE: {
      const auto& agg = static_cast<const BoundAggExpr&>(*expr);
      return MayRaiseRuntimeError(agg.arg.get()) ||
             MayRaiseRuntimeError(agg.delim.get());
    }
  }
  return false;
}

std::unique_ptr<BoundExpr> TryFoldViaExecutor(const BoundExpr& expr) {
  DataChunk one_row;
  one_row.Initialize(std::vector<LogicalType>{}, 1);
  one_row.SetCardinality(1);

  Vector out(expr.return_type, 1);
  if (!ExpressionExecutor::Evaluate(expr, one_row, &out).ok()) {
    return nullptr;
  }
  return std::make_unique<BoundConstantExpr>(out.GetValue(0));
}

std::unique_ptr<BoundExpr> TryFoldUnary(const BoundUnaryExpr& unary) {
  if (unary.arg == nullptr || unary.arg->kind != BoundExprKind::CONSTANT) {
    return nullptr;
  }

  const Value& val = static_cast<const BoundConstantExpr&>(*unary.arg).value;
  if (val.IsNull()) {
    return std::make_unique<BoundConstantExpr>(Value::Null(unary.return_type));
  }
  if (unary.op == UnaryOp::PLUS) {
    return std::make_unique<BoundConstantExpr>(val);
  }

  switch (unary.return_type.id) {
    case TypeId::INT4: {
      const int32_t v = val.GetInt4();
      if (v == std::numeric_limits<int32_t>::min()) {
        return nullptr;
      }
      return std::make_unique<BoundConstantExpr>(Value::MakeInt4(-v));
    }
    case TypeId::INT8: {
      const int64_t v = val.GetInt8();
      if (v == std::numeric_limits<int64_t>::min()) {
        return nullptr;
      }
      return std::make_unique<BoundConstantExpr>(Value::MakeInt8(-v));
    }
    case TypeId::FLOAT8:
      return std::make_unique<BoundConstantExpr>(
          Value::MakeFloat8(-val.GetFloat8()));
    case TypeId::NUMERIC: {
      constexpr Int128 kMinInt128 = static_cast<Int128>(UInt128{1} << 127);
      const Int128 v = val.GetNumeric();
      if (v == kMinInt128) {
        return nullptr;
      }
      const LogicalType t = val.Type();
      return std::make_unique<BoundConstantExpr>(
          Value::MakeNumeric(-v, t.precision, t.scale));
    }
    default:
      return nullptr;
  }
}

template <typename IntT>
std::unique_ptr<BoundExpr> TryFoldIntBinary(BinaryOp op, IntT l, IntT r) {
  auto make_int = [](IntT v) {
    if constexpr (std::is_same_v<IntT, int32_t>) {
      return Value::MakeInt4(v);
    } else {
      return Value::MakeInt8(v);
    }
  };

  switch (op) {
    case BinaryOp::ADD: {
      IntT out = 0;
      if (__builtin_add_overflow(l, r, &out)) return nullptr;
      return std::make_unique<BoundConstantExpr>(make_int(out));
    }
    case BinaryOp::SUB: {
      IntT out = 0;
      if (__builtin_sub_overflow(l, r, &out)) return nullptr;
      return std::make_unique<BoundConstantExpr>(make_int(out));
    }
    case BinaryOp::MUL: {
      IntT out = 0;
      if (__builtin_mul_overflow(l, r, &out)) return nullptr;
      return std::make_unique<BoundConstantExpr>(make_int(out));
    }
    case BinaryOp::DIV:
      if (r == 0 || (l == std::numeric_limits<IntT>::min() && r == -1)) {
        return nullptr;
      }
      return std::make_unique<BoundConstantExpr>(make_int(l / r));
    case BinaryOp::MOD:
      if (r == 0) return nullptr;
      if (l == std::numeric_limits<IntT>::min() && r == -1) {
        return std::make_unique<BoundConstantExpr>(make_int(0));
      }
      return std::make_unique<BoundConstantExpr>(make_int(l % r));
    case BinaryOp::EQ:
    case BinaryOp::NEQ:
    case BinaryOp::LT:
    case BinaryOp::LTE:
    case BinaryOp::GT:
    case BinaryOp::GTE:
      return std::make_unique<BoundConstantExpr>(
          Value::MakeBool(ApplyComparison(op, l, r)));
    default:
      return nullptr;
  }
}

std::unique_ptr<BoundExpr> TryFoldBinary(const BoundBinaryExpr& bin) {
  if (bin.left == nullptr || bin.right == nullptr ||
      bin.left->kind != BoundExprKind::CONSTANT ||
      bin.right->kind != BoundExprKind::CONSTANT) {
    return nullptr;
  }

  if (bin.op == BinaryOp::IS_DISTINCT_FROM ||
      bin.op == BinaryOp::IS_NOT_DISTINCT_FROM) {
    return TryFoldViaExecutor(bin);
  }

  const Value& lval = static_cast<const BoundConstantExpr&>(*bin.left).value;
  const Value& rval = static_cast<const BoundConstantExpr&>(*bin.right).value;

  if (lval.IsNull() || rval.IsNull()) {
    return std::make_unique<BoundConstantExpr>(Value::Null(bin.return_type));
  }

  if (bin.op == BinaryOp::CONCAT || bin.op == BinaryOp::LIKE ||
      bin.op == BinaryOp::ILIKE || bin.op == BinaryOp::REGEX_MATCH ||
      bin.op == BinaryOp::REGEX_NOT_MATCH || bin.op == BinaryOp::REGEX_IMATCH ||
      bin.op == BinaryOp::REGEX_NOT_IMATCH || lval.Type().id == TypeId::NUMERIC ||
      lval.Type().id == TypeId::DATE || rval.Type().id == TypeId::DATE) {
    return TryFoldViaExecutor(bin);
  }

  switch (lval.Type().id) {
    case TypeId::INT4:
      return TryFoldIntBinary<int32_t>(bin.op, lval.GetInt4(), rval.GetInt4());
    case TypeId::INT8:
      return TryFoldIntBinary<int64_t>(bin.op, lval.GetInt8(), rval.GetInt8());
    case TypeId::FLOAT8: {
      const double l = lval.GetFloat8();
      const double r = rval.GetFloat8();
      switch (bin.op) {
        case BinaryOp::ADD: {
          const double res = l + r;
          if (std::isfinite(l) && std::isfinite(r) && !std::isfinite(res)) {
            return nullptr;
          }
          return std::make_unique<BoundConstantExpr>(Value::MakeFloat8(res));
        }
        case BinaryOp::SUB: {
          const double res = l - r;
          if (std::isfinite(l) && std::isfinite(r) && !std::isfinite(res)) {
            return nullptr;
          }
          return std::make_unique<BoundConstantExpr>(Value::MakeFloat8(res));
        }
        case BinaryOp::MUL: {
          const double res = l * r;
          if (std::isfinite(l) && std::isfinite(r) && !std::isfinite(res)) {
            return nullptr;
          }
          return std::make_unique<BoundConstantExpr>(Value::MakeFloat8(res));
        }
        case BinaryOp::DIV: {
          if (r == 0.0) return nullptr;
          const double res = l / r;
          if (std::isfinite(l) && std::isfinite(r) && !std::isfinite(res)) {
            return nullptr;
          }
          return std::make_unique<BoundConstantExpr>(Value::MakeFloat8(res));
        }
        case BinaryOp::EQ:
        case BinaryOp::NEQ:
        case BinaryOp::LT:
        case BinaryOp::LTE:
        case BinaryOp::GT:
        case BinaryOp::GTE:
          return std::make_unique<BoundConstantExpr>(
              Value::MakeBool(ApplyFloat8Comparison(bin.op, l, r)));
        default:
          return nullptr;
      }
    }
    case TypeId::BOOLEAN:
      return std::make_unique<BoundConstantExpr>(Value::MakeBool(
          ApplyComparison(bin.op, lval.GetBool(), rval.GetBool())));
    case TypeId::TEXT:
      return std::make_unique<BoundConstantExpr>(Value::MakeBool(
          ApplyComparison(bin.op, lval.GetText(), rval.GetText())));
    case TypeId::NUMERIC:
    case TypeId::DATE:
      return TryFoldViaExecutor(bin);
    case TypeId::TIMESTAMP:
      if (bin.op == BinaryOp::EQ || bin.op == BinaryOp::NEQ ||
          bin.op == BinaryOp::LT || bin.op == BinaryOp::LTE ||
          bin.op == BinaryOp::GT || bin.op == BinaryOp::GTE) {
        return std::make_unique<BoundConstantExpr>(Value::MakeBool(
            ApplyComparison(bin.op, lval.GetTimestamp(), rval.GetTimestamp())));
      }
      return nullptr;
    default:
      return nullptr;
  }
}

// Simplifies `BoundBoolExpr` under SQL three-valued logic:
//   - Constant folding when all operands are constant (`FALSE AND NULL -> FALSE`)
//   - Associative flattening of nested `AND` / `OR`
//   - Algebraic identities (`x AND TRUE -> x`, `x OR FALSE -> x`)
//   - Short-circuiting (`x AND FALSE -> FALSE`, `x OR TRUE -> TRUE` when peer
//     subtrees cannot fault at runtime)
//   - Double negation (`NOT (NOT x) -> x`)
std::unique_ptr<BoundExpr> SimplifyBoolExpr(std::unique_ptr<BoundBoolExpr> b) {
  if (b->op == BoolOp::NOT) {
    if (b->args.empty() || b->args[0] == nullptr) {
      return b;
    }
    if (b->args[0]->kind == BoundExprKind::CONSTANT) {
      const Value& v =
          static_cast<const BoundConstantExpr&>(*b->args[0]).value;
      if (v.IsNull()) {
        return std::make_unique<BoundConstantExpr>(
            Value::Null(TypeId::BOOLEAN));
      }
      return std::make_unique<BoundConstantExpr>(Value::MakeBool(!v.GetBool()));
    }
    if (b->args[0]->kind == BoundExprKind::BOOL) {
      auto& inner = static_cast<BoundBoolExpr&>(*b->args[0]);
      if (inner.op == BoolOp::NOT && !inner.args.empty()) {
        return std::move(inner.args[0]);
      }
    }
    return b;
  }

  // Flatten nested same-kind connectives (`(a AND b) AND c -> AND(a, b, c)`).
  std::vector<std::unique_ptr<BoundExpr>> flat;
  for (auto& arg : b->args) {
    if (arg != nullptr && arg->kind == BoundExprKind::BOOL &&
        static_cast<const BoundBoolExpr&>(*arg).op == b->op) {
      auto& nested = static_cast<BoundBoolExpr&>(*arg);
      for (auto& na : nested.args) {
        flat.push_back(std::move(na));
      }
    } else {
      flat.push_back(std::move(arg));
    }
  }

  if (b->op == BoolOp::AND) {
    bool saw_false = false;
    bool saw_null = false;
    bool any_unsafe = false;
    std::vector<std::unique_ptr<BoundExpr>> kept;

    for (auto& arg : flat) {
      if (arg == nullptr) continue;
      if (arg->kind == BoundExprKind::CONSTANT) {
        const Value& v = static_cast<const BoundConstantExpr&>(*arg).value;
        if (v.IsNull()) {
          saw_null = true;
          kept.push_back(std::move(arg));
        } else if (!v.GetBool()) {
          saw_false = true;
        }
        // Constant TRUE is dropped (`x AND TRUE -> x`).
      } else {
        if (MayRaiseRuntimeError(arg.get())) {
          any_unsafe = true;
        }
        kept.push_back(std::move(arg));
      }
    }

    if (saw_false && (!any_unsafe || kept.empty())) {
      return std::make_unique<BoundConstantExpr>(Value::MakeBool(false));
    }
    if (saw_false) {
      kept.push_back(
          std::make_unique<BoundConstantExpr>(Value::MakeBool(false)));
    }
    if (kept.empty()) {
      return std::make_unique<BoundConstantExpr>(
          saw_null ? Value::Null(TypeId::BOOLEAN) : Value::MakeBool(true));
    }
    if (kept.size() == 1) {
      return std::move(kept[0]);
    }
    b->args = std::move(kept);
    return b;
  }

  // BoolOp::OR
  bool saw_true = false;
  bool saw_null = false;
  bool any_unsafe = false;
  std::vector<std::unique_ptr<BoundExpr>> kept;

  for (auto& arg : flat) {
    if (arg == nullptr) continue;
    if (arg->kind == BoundExprKind::CONSTANT) {
      const Value& v = static_cast<const BoundConstantExpr&>(*arg).value;
      if (v.IsNull()) {
        saw_null = true;
        kept.push_back(std::move(arg));
      } else if (v.GetBool()) {
        saw_true = true;
      }
      // Constant FALSE is dropped (`x OR FALSE -> x`).
    } else {
      if (MayRaiseRuntimeError(arg.get())) {
        any_unsafe = true;
      }
      kept.push_back(std::move(arg));
    }
  }

  if (saw_true && (!any_unsafe || kept.empty())) {
    return std::make_unique<BoundConstantExpr>(Value::MakeBool(true));
  }
  if (saw_true) {
    kept.push_back(
        std::make_unique<BoundConstantExpr>(Value::MakeBool(true)));
  }
  if (kept.empty()) {
    return std::make_unique<BoundConstantExpr>(
        saw_null ? Value::Null(TypeId::BOOLEAN) : Value::MakeBool(false));
  }
  if (kept.size() == 1) {
    return std::move(kept[0]);
  }
  b->args = std::move(kept);
  return b;
}

}  // namespace

std::unique_ptr<BoundExpr> FoldConstantExpr(std::unique_ptr<BoundExpr> expr) {
  if (expr == nullptr) {
    return nullptr;
  }

  switch (expr->kind) {
    case BoundExprKind::CONSTANT:
    case BoundExprKind::PARAM:
    case BoundExprKind::COLUMN_REF:
    case BoundExprKind::OUTER_COLUMN_REF:
      return expr;

    case BoundExprKind::UNARY: {
      auto& u = static_cast<BoundUnaryExpr&>(*expr);
      u.arg = FoldConstantExpr(std::move(u.arg));
      if (auto folded = TryFoldUnary(u)) {
        return folded;
      }
      return expr;
    }

    case BoundExprKind::BINARY: {
      auto& b = static_cast<BoundBinaryExpr&>(*expr);
      b.left = FoldConstantExpr(std::move(b.left));
      b.right = FoldConstantExpr(std::move(b.right));
      if (auto folded = TryFoldBinary(b)) {
        return folded;
      }
      return expr;
    }

    case BoundExprKind::BOOL: {
      auto bool_owner =
          std::unique_ptr<BoundBoolExpr>(static_cast<BoundBoolExpr*>(expr.release()));
      for (auto& arg : bool_owner->args) {
        arg = FoldConstantExpr(std::move(arg));
      }
      return SimplifyBoolExpr(std::move(bool_owner));
    }

    case BoundExprKind::NULL_TEST: {
      auto& nt = static_cast<BoundNullTestExpr&>(*expr);
      nt.arg = FoldConstantExpr(std::move(nt.arg));
      if (nt.arg != nullptr && nt.arg->kind == BoundExprKind::CONSTANT) {
        const bool is_null =
            static_cast<const BoundConstantExpr&>(*nt.arg).value.IsNull();
        const bool res =
            (nt.op == NullTestOp::IS_NULL) ? is_null : !is_null;
        return std::make_unique<BoundConstantExpr>(Value::MakeBool(res));
      }
      return expr;
    }

    case BoundExprKind::CAST: {
      auto& c = static_cast<BoundCastExpr&>(*expr);
      c.arg = FoldConstantExpr(std::move(c.arg));
      if (c.arg != nullptr && c.arg->kind == BoundExprKind::CONSTANT) {
        const Value& src =
            static_cast<const BoundConstantExpr&>(*c.arg).value;
        auto cast_res = src.CastTo(c.return_type);
        if (cast_res.ok()) {
          return std::make_unique<BoundConstantExpr>(
              std::move(cast_res.value()));
        }
      }
      return expr;
    }

    case BoundExprKind::CASE: {
      auto& cs = static_cast<BoundCaseExpr&>(*expr);
      for (auto& w : cs.whens) {
        w.cond = FoldConstantExpr(std::move(w.cond));
        w.result = FoldConstantExpr(std::move(w.result));
      }
      if (cs.else_expr != nullptr) {
        cs.else_expr = FoldConstantExpr(std::move(cs.else_expr));
      }

      bool all_false_or_null = true;
      for (auto& w : cs.whens) {
        if (w.cond == nullptr || w.cond->kind != BoundExprKind::CONSTANT) {
          all_false_or_null = false;
          break;
        }
        const Value& cond_val =
            static_cast<const BoundConstantExpr&>(*w.cond).value;
        if (!cond_val.IsNull() && cond_val.GetBool()) {
          if (w.result != nullptr && w.result->kind == BoundExprKind::CONSTANT) {
            return std::move(w.result);
          }
          all_false_or_null = false;
          break;
        }
      }

      if (all_false_or_null) {
        if (cs.else_expr == nullptr) {
          return std::make_unique<BoundConstantExpr>(
              Value::Null(cs.return_type));
        }
        if (cs.else_expr->kind == BoundExprKind::CONSTANT) {
          return std::move(cs.else_expr);
        }
      }
      return expr;
    }

    case BoundExprKind::COALESCE: {
      auto& co = static_cast<BoundCoalesceExpr&>(*expr);
      for (auto& arg : co.args) {
        arg = FoldConstantExpr(std::move(arg));
      }

      bool all_null = true;
      for (auto& arg : co.args) {
        if (arg == nullptr || arg->kind != BoundExprKind::CONSTANT) {
          all_null = false;
          break;
        }
        const Value& v = static_cast<const BoundConstantExpr&>(*arg).value;
        if (!v.IsNull()) {
          return std::move(arg);
        }
      }

      if (all_null) {
        return std::make_unique<BoundConstantExpr>(Value::Null(co.return_type));
      }
      return expr;
    }

    case BoundExprKind::SCALAR_FUNC: {
      auto& sf = static_cast<BoundScalarFuncExpr&>(*expr);
      bool all_const = true;
      for (auto& arg : sf.args) {
        arg = FoldConstantExpr(std::move(arg));
        if (arg == nullptr || arg->kind != BoundExprKind::CONSTANT) {
          all_const = false;
        }
      }
      // `pg_get_indexdef` and `pg_relation_is_publishable` require `Catalog*`
      // via `ExecContext`, which is unavailable during stateless RBO constant
      // folding.
      if (all_const && sf.func != ScalarFuncKind::PG_GET_INDEXDEF &&
          sf.func != ScalarFuncKind::PG_RELATION_IS_PUBLISHABLE) {
        if (auto folded = TryFoldViaExecutor(sf)) {
          return folded;
        }
      }
      return expr;
    }

    case BoundExprKind::AGGREGATE: {
      auto& agg = static_cast<BoundAggExpr&>(*expr);
      if (agg.arg != nullptr) {
        agg.arg = FoldConstantExpr(std::move(agg.arg));
      }
      if (agg.delim != nullptr) {
        agg.delim = FoldConstantExpr(std::move(agg.delim));
      }
      return expr;
    }

    case BoundExprKind::SUBQUERY: {
      auto& sub = static_cast<BoundSubqueryExpr&>(*expr);
      if (sub.test_expr != nullptr) {
        sub.test_expr = FoldConstantExpr(std::move(sub.test_expr));
      }
      return expr;
    }
  }

  return expr;
}

std::unique_ptr<LogicalPlanNode> FoldConstantsAndSimplifyPlan(
    std::unique_ptr<LogicalPlanNode> node) {
  if (node == nullptr) {
    return nullptr;
  }

  for (auto& child : node->children) {
    child = FoldConstantsAndSimplifyPlan(std::move(child));
  }

  switch (node->kind) {
    case LogicalPlanKind::GET:
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::INDEX_SCAN:
    case LogicalPlanKind::UNION:
    case LogicalPlanKind::SUBQUERY:
    case LogicalPlanKind::LIMIT:
    case LogicalPlanKind::DISTINCT:
    case LogicalPlanKind::INSERT:
    case LogicalPlanKind::DELETE:
      return node;

    case LogicalPlanKind::TABLE_FUNC: {
      auto& tf = static_cast<LogicalTableFunc&>(*node);
      for (auto& a : tf.args) {
        a = FoldConstantExpr(std::move(a));
      }
      return node;
    }

    case LogicalPlanKind::VALUES: {
      auto& vals = static_cast<LogicalValues&>(*node);
      for (auto& row : vals.rows) {
        for (auto& cell : row) {
          cell = FoldConstantExpr(std::move(cell));
        }
      }
      return node;
    }

    case LogicalPlanKind::FILTER: {
      auto filter = std::unique_ptr<LogicalFilter>(
          static_cast<LogicalFilter*>(node.release()));
      filter->predicate = FoldConstantExpr(std::move(filter->predicate));

      if (filter->predicate != nullptr &&
          filter->predicate->kind == BoundExprKind::CONSTANT &&
          !filter->children.empty() && filter->children[0] != nullptr) {
        const Value& v =
            static_cast<const BoundConstantExpr&>(*filter->predicate).value;
        // `WHERE FALSE` short-circuits immediately to an empty 0-row
        // LogicalValues preserving the child's exact output schema.
        if (!v.IsNull() && v.Type().id == TypeId::BOOLEAN && !v.GetBool()) {
          return std::make_unique<LogicalValues>(
              filter->children[0]->schema,
              std::vector<std::vector<std::unique_ptr<BoundExpr>>>{});
        }
        // Eliminate redundant `Filter(TRUE)` over scans/joins/etc. (keeping
        // `Filter(TRUE)` directly over `LogicalValues` so existing table-less
        // `SELECT ... WHERE TRUE` tests remain unchanged).
        if (!v.IsNull() && v.Type().id == TypeId::BOOLEAN && v.GetBool() &&
            filter->children[0]->kind != LogicalPlanKind::VALUES) {
          return std::move(filter->children[0]);
        }
      }
      return filter;
    }

    case LogicalPlanKind::PROJECTION: {
      auto& proj = static_cast<LogicalProjection&>(*node);
      for (auto& expr : proj.expressions) {
        expr = FoldConstantExpr(std::move(expr));
      }
      return node;
    }

    case LogicalPlanKind::JOIN: {
      auto& join = static_cast<LogicalJoin&>(*node);
      if (join.condition != nullptr) {
        join.condition = FoldConstantExpr(std::move(join.condition));
      }
      return node;
    }

    case LogicalPlanKind::AGGREGATE: {
      auto& agg = static_cast<LogicalAggregate&>(*node);
      for (auto& gb : agg.group_by) {
        gb = FoldConstantExpr(std::move(gb));
      }
      for (auto& a : agg.aggregates) {
        if (a != nullptr) {
          if (a->arg != nullptr) {
            a->arg = FoldConstantExpr(std::move(a->arg));
          }
          if (a->delim != nullptr) {
            a->delim = FoldConstantExpr(std::move(a->delim));
          }
        }
      }
      return node;
    }

    case LogicalPlanKind::SORT: {
      auto& sort = static_cast<LogicalSort&>(*node);
      for (auto& ob : sort.order_by) {
        ob.expr = FoldConstantExpr(std::move(ob.expr));
      }
      return node;
    }

    case LogicalPlanKind::UPDATE: {
      auto& upd = static_cast<LogicalUpdate&>(*node);
      for (BoundUpdateAssignment& assign : upd.assignments) {
        assign.value = FoldConstantExpr(std::move(assign.value));
      }
      return node;
    }
  }

  return node;
}

// =============================================================================
// Pass 2: Predicate Pushdown across Projections & Joins
// =============================================================================
//
// Outer-Join Pushdown Safety Invariants:
//   - `INNER` / `CROSS`: both `WHERE` conjuncts and `ON` conjuncts commute
//     freely. Left-only -> push to left child; right-only -> shift col_idx by
//     `-= left_cols` and push to right child; cross-side -> attach to
//     `LogicalJoin::condition`, upgrading `CROSS` -> `INNER`!
//   - `LEFT`:
//       * `WHERE` left-only -> push to left child.
//       * `WHERE` right-only (e.g. `WHERE right.id IS NULL`) or cross-side ->
//         MUST STAY ABOVE the `LEFT JOIN`, because pushing into `right` filters
//         before NULL-padding and changes unmatched left rows!
//       * `ON` right-only -> safe to push into `right` (nullable side).
//       * `ON` left-only / cross-side -> MUST STAY in `ON`!
//   - `RIGHT`: symmetric mirror of `LEFT` (`WHERE` right-only -> push to right;
//     `WHERE` left-only / cross-side -> stay above; `ON` left-only -> push to
//     left; `ON` right-only / cross-side -> stay in `ON`).
//   - `FULL`: ALL `WHERE` conjuncts MUST stay above; ALL `ON` conjuncts stay in
//     `ON`!

namespace {

void ShiftOuterDepthsInSelect(BoundSelect* sel, uint32_t min_depth,
                              uint32_t depth_delta);

void ShiftOuterDepthsInExpr(BoundExpr* expr, uint32_t min_depth,
                            uint32_t depth_delta) {
  if (expr == nullptr) {
    return;
  }
  switch (expr->kind) {
    case BoundExprKind::CONSTANT:
    case BoundExprKind::PARAM:
    case BoundExprKind::COLUMN_REF:
      return;
    case BoundExprKind::OUTER_COLUMN_REF: {
      auto& oref = static_cast<BoundOuterColRefExpr&>(*expr);
      if (oref.outer_depth >= min_depth) {
        oref.outer_depth += depth_delta;
      }
      return;
    }
    case BoundExprKind::UNARY:
      ShiftOuterDepthsInExpr(static_cast<BoundUnaryExpr&>(*expr).arg.get(),
                             min_depth, depth_delta);
      return;
    case BoundExprKind::BINARY: {
      auto& b = static_cast<BoundBinaryExpr&>(*expr);
      ShiftOuterDepthsInExpr(b.left.get(), min_depth, depth_delta);
      ShiftOuterDepthsInExpr(b.right.get(), min_depth, depth_delta);
      return;
    }
    case BoundExprKind::BOOL:
      for (auto& a : static_cast<BoundBoolExpr&>(*expr).args) {
        ShiftOuterDepthsInExpr(a.get(), min_depth, depth_delta);
      }
      return;
    case BoundExprKind::NULL_TEST:
      ShiftOuterDepthsInExpr(static_cast<BoundNullTestExpr&>(*expr).arg.get(),
                             min_depth, depth_delta);
      return;
    case BoundExprKind::CAST:
      ShiftOuterDepthsInExpr(static_cast<BoundCastExpr&>(*expr).arg.get(),
                             min_depth, depth_delta);
      return;
    case BoundExprKind::CASE: {
      auto& cs = static_cast<BoundCaseExpr&>(*expr);
      for (auto& w : cs.whens) {
        ShiftOuterDepthsInExpr(w.cond.get(), min_depth, depth_delta);
        ShiftOuterDepthsInExpr(w.result.get(), min_depth, depth_delta);
      }
      ShiftOuterDepthsInExpr(cs.else_expr.get(), min_depth, depth_delta);
      return;
    }
    case BoundExprKind::COALESCE:
      for (auto& a : static_cast<BoundCoalesceExpr&>(*expr).args) {
        ShiftOuterDepthsInExpr(a.get(), min_depth, depth_delta);
      }
      return;
    case BoundExprKind::SCALAR_FUNC:
      for (auto& a : static_cast<BoundScalarFuncExpr&>(*expr).args) {
        ShiftOuterDepthsInExpr(a.get(), min_depth, depth_delta);
      }
      return;
    case BoundExprKind::AGGREGATE: {
      const auto& agg = static_cast<const BoundAggExpr&>(*expr);
      ShiftOuterDepthsInExpr(agg.arg.get(), min_depth, depth_delta);
      ShiftOuterDepthsInExpr(agg.delim.get(), min_depth, depth_delta);
      return;
    }
    case BoundExprKind::SUBQUERY: {
      auto& sub = static_cast<BoundSubqueryExpr&>(*expr);
      ShiftOuterDepthsInExpr(sub.test_expr.get(), min_depth, depth_delta);
      if (sub.subquery != nullptr) {
        ShiftOuterDepthsInSelect(sub.subquery.get(), min_depth + 1,
                                 depth_delta);
      }
      return;
    }
  }
}

void ShiftOuterDepthsInTableRef(BoundTableRef* ref, uint32_t min_depth,
                                uint32_t depth_delta) {
  if (ref == nullptr) {
    return;
  }
  switch (ref->kind) {
    case BoundTableRefKind::BASE_TABLE:
    case BoundTableRefKind::VIRTUAL_TABLE:
      return;
    case BoundTableRefKind::SUBQUERY: {
      auto& s = static_cast<BoundSubqueryTableRef&>(*ref);
      if (s.subquery != nullptr) {
        ShiftOuterDepthsInSelect(s.subquery.get(), min_depth, depth_delta);
      }
      return;
    }
    case BoundTableRefKind::JOIN: {
      auto& j = static_cast<BoundJoinRef&>(*ref);
      ShiftOuterDepthsInTableRef(j.left.get(), min_depth, depth_delta);
      ShiftOuterDepthsInTableRef(j.right.get(), min_depth, depth_delta);
      ShiftOuterDepthsInExpr(j.condition.get(), min_depth, depth_delta);
      return;
    }
    case BoundTableRefKind::TABLE_FUNC: {
      auto& tf = static_cast<BoundTableFuncRef&>(*ref);
      for (auto& a : tf.args) {
        ShiftOuterDepthsInExpr(a.get(), min_depth, depth_delta);
      }
      return;
    }
  }
}

void ShiftOuterDepthsInSelect(BoundSelect* sel, uint32_t min_depth,
                              uint32_t depth_delta) {
  if (sel == nullptr) {
    return;
  }
  ShiftOuterDepthsInSelect(sel->set_left.get(), min_depth, depth_delta);
  ShiftOuterDepthsInSelect(sel->set_right.get(), min_depth, depth_delta);
  for (auto& row : sel->values_rows) {
    for (auto& cell : row) {
      ShiftOuterDepthsInExpr(cell.get(), min_depth, depth_delta);
    }
  }
  ShiftOuterDepthsInTableRef(sel->from_ref.get(), min_depth, depth_delta);
  ShiftOuterDepthsInExpr(sel->where_expr.get(), min_depth, depth_delta);
  for (BoundSelectItem& item : sel->select_list) {
    ShiftOuterDepthsInExpr(item.expr.get(), min_depth, depth_delta);
  }
  for (auto& gb : sel->group_by) {
    ShiftOuterDepthsInExpr(gb.get(), min_depth, depth_delta);
  }
  for (auto& agg : sel->aggregates) {
    ShiftOuterDepthsInExpr(agg.get(), min_depth, depth_delta);
  }
  ShiftOuterDepthsInExpr(sel->having_expr.get(), min_depth, depth_delta);
  for (BoundOrderByItem& ob : sel->order_by) {
    ShiftOuterDepthsInExpr(ob.expr.get(), min_depth, depth_delta);
  }
}

std::unique_ptr<BoundExpr> LiftExprForOuterDepth(const BoundExpr& expr,
                                                 uint32_t target_depth) {
  switch (expr.kind) {
    case BoundExprKind::CONSTANT:
    case BoundExprKind::PARAM:
      return expr.Clone();
    case BoundExprKind::COLUMN_REF: {
      const auto& ref = static_cast<const BoundColumnRefExpr&>(expr);
      return std::make_unique<BoundOuterColRefExpr>(
          target_depth, ref.col_idx, ref.return_type, ref.col_name);
    }
    case BoundExprKind::OUTER_COLUMN_REF: {
      const auto& oref = static_cast<const BoundOuterColRefExpr&>(expr);
      return std::make_unique<BoundOuterColRefExpr>(
          oref.outer_depth + target_depth, oref.outer_col_idx, oref.return_type,
          oref.col_name);
    }
    case BoundExprKind::UNARY: {
      const auto& u = static_cast<const BoundUnaryExpr&>(expr);
      return std::make_unique<BoundUnaryExpr>(
          u.op, u.return_type,
          u.arg ? LiftExprForOuterDepth(*u.arg, target_depth) : nullptr);
    }
    case BoundExprKind::BINARY: {
      const auto& b = static_cast<const BoundBinaryExpr&>(expr);
      return std::make_unique<BoundBinaryExpr>(
          b.op, b.return_type,
          b.left ? LiftExprForOuterDepth(*b.left, target_depth) : nullptr,
          b.right ? LiftExprForOuterDepth(*b.right, target_depth) : nullptr);
    }
    case BoundExprKind::BOOL: {
      const auto& b = static_cast<const BoundBoolExpr&>(expr);
      std::vector<std::unique_ptr<BoundExpr>> args;
      args.reserve(b.args.size());
      for (const auto& a : b.args) {
        args.push_back(a ? LiftExprForOuterDepth(*a, target_depth) : nullptr);
      }
      return std::make_unique<BoundBoolExpr>(b.op, std::move(args));
    }
    case BoundExprKind::NULL_TEST: {
      const auto& nt = static_cast<const BoundNullTestExpr&>(expr);
      return std::make_unique<BoundNullTestExpr>(
          nt.op,
          nt.arg ? LiftExprForOuterDepth(*nt.arg, target_depth) : nullptr);
    }
    case BoundExprKind::CAST: {
      const auto& c = static_cast<const BoundCastExpr&>(expr);
      return std::make_unique<BoundCastExpr>(
          c.arg ? LiftExprForOuterDepth(*c.arg, target_depth) : nullptr,
          c.return_type);
    }
    case BoundExprKind::CASE: {
      const auto& cs = static_cast<const BoundCaseExpr&>(expr);
      std::vector<BoundCaseWhen> whens;
      whens.reserve(cs.whens.size());
      for (const auto& w : cs.whens) {
        whens.push_back(BoundCaseWhen{
            w.cond ? LiftExprForOuterDepth(*w.cond, target_depth) : nullptr,
            w.result ? LiftExprForOuterDepth(*w.result, target_depth) : nullptr,
        });
      }
      return std::make_unique<BoundCaseExpr>(
          cs.return_type, std::move(whens),
          cs.else_expr ? LiftExprForOuterDepth(*cs.else_expr, target_depth)
                       : nullptr);
    }
    case BoundExprKind::COALESCE: {
      const auto& co = static_cast<const BoundCoalesceExpr&>(expr);
      std::vector<std::unique_ptr<BoundExpr>> args;
      args.reserve(co.args.size());
      for (const auto& a : co.args) {
        args.push_back(a ? LiftExprForOuterDepth(*a, target_depth) : nullptr);
      }
      return std::make_unique<BoundCoalesceExpr>(co.return_type,
                                                 std::move(args));
    }
    case BoundExprKind::SCALAR_FUNC: {
      const auto& sf = static_cast<const BoundScalarFuncExpr&>(expr);
      std::vector<std::unique_ptr<BoundExpr>> args;
      args.reserve(sf.args.size());
      for (const auto& a : sf.args) {
        args.push_back(a ? LiftExprForOuterDepth(*a, target_depth) : nullptr);
      }
      return std::make_unique<BoundScalarFuncExpr>(sf.func, sf.return_type,
                                                   std::move(args));
    }
    case BoundExprKind::AGGREGATE: {
      const auto& agg = static_cast<const BoundAggExpr&>(expr);
      return std::make_unique<BoundAggExpr>(
          agg.func, agg.return_type,
          agg.arg ? LiftExprForOuterDepth(*agg.arg, target_depth) : nullptr,
          agg.delim ? LiftExprForOuterDepth(*agg.delim, target_depth) : nullptr);
    }
    case BoundExprKind::SUBQUERY: {
      auto cloned = expr.Clone();
      auto& sub = static_cast<BoundSubqueryExpr&>(*cloned);
      if (sub.test_expr != nullptr) {
        sub.test_expr = LiftExprForOuterDepth(*sub.test_expr, target_depth);
      }
      if (sub.subquery != nullptr) {
        ShiftOuterDepthsInSelect(sub.subquery.get(), /*min_depth=*/1,
                                 target_depth);
      }
      RefreshSubqueryOuterRefs(&sub);
      sub.ReassignSubqueryId();
      return cloned;
    }
  }
  return expr.Clone();
}

std::unique_ptr<BoundExpr> SubstituteSubqueryOuterRefs(
    std::unique_ptr<BoundExpr> expr, uint32_t target_depth,
    const std::vector<std::unique_ptr<BoundExpr>>& mapping);

void SubstituteSelectOuterRefs(
    BoundSelect* sel, uint32_t target_depth,
    const std::vector<std::unique_ptr<BoundExpr>>& mapping);

void SubstituteTableRefOuterRefs(
    BoundTableRef* ref, uint32_t target_depth,
    const std::vector<std::unique_ptr<BoundExpr>>& mapping) {
  if (ref == nullptr) {
    return;
  }
  switch (ref->kind) {
    case BoundTableRefKind::BASE_TABLE:
    case BoundTableRefKind::VIRTUAL_TABLE:
      return;
    case BoundTableRefKind::SUBQUERY: {
      auto& s = static_cast<BoundSubqueryTableRef&>(*ref);
      SubstituteSelectOuterRefs(s.subquery.get(), target_depth, mapping);
      return;
    }
    case BoundTableRefKind::JOIN: {
      auto& j = static_cast<BoundJoinRef&>(*ref);
      SubstituteTableRefOuterRefs(j.left.get(), target_depth, mapping);
      SubstituteTableRefOuterRefs(j.right.get(), target_depth, mapping);
      j.condition = SubstituteSubqueryOuterRefs(std::move(j.condition),
                                                target_depth, mapping);
      return;
    }
    case BoundTableRefKind::TABLE_FUNC: {
      auto& tf = static_cast<BoundTableFuncRef&>(*ref);
      for (auto& a : tf.args) {
        a = SubstituteSubqueryOuterRefs(std::move(a), target_depth, mapping);
      }
      return;
    }
  }
}

void SubstituteSelectOuterRefs(
    BoundSelect* sel, uint32_t target_depth,
    const std::vector<std::unique_ptr<BoundExpr>>& mapping) {
  if (sel == nullptr) {
    return;
  }
  SubstituteSelectOuterRefs(sel->set_left.get(), target_depth, mapping);
  SubstituteSelectOuterRefs(sel->set_right.get(), target_depth, mapping);
  for (auto& row : sel->values_rows) {
    for (auto& cell : row) {
      cell = SubstituteSubqueryOuterRefs(std::move(cell), target_depth,
                                         mapping);
    }
  }
  SubstituteTableRefOuterRefs(sel->from_ref.get(), target_depth, mapping);
  sel->where_expr = SubstituteSubqueryOuterRefs(std::move(sel->where_expr),
                                                target_depth, mapping);
  for (BoundSelectItem& item : sel->select_list) {
    item.expr = SubstituteSubqueryOuterRefs(std::move(item.expr), target_depth,
                                            mapping);
  }
  for (auto& gb : sel->group_by) {
    gb = SubstituteSubqueryOuterRefs(std::move(gb), target_depth, mapping);
  }
  for (auto& agg : sel->aggregates) {
    if (agg != nullptr) {
      if (agg->arg != nullptr) {
        agg->arg = SubstituteSubqueryOuterRefs(std::move(agg->arg),
                                               target_depth, mapping);
      }
      if (agg->delim != nullptr) {
        agg->delim = SubstituteSubqueryOuterRefs(std::move(agg->delim),
                                                 target_depth, mapping);
      }
    }
  }
  sel->having_expr = SubstituteSubqueryOuterRefs(std::move(sel->having_expr),
                                                 target_depth, mapping);
  for (BoundOrderByItem& ob : sel->order_by) {
    ob.expr = SubstituteSubqueryOuterRefs(std::move(ob.expr), target_depth,
                                          mapping);
  }
}

std::unique_ptr<BoundExpr> SubstituteSubqueryOuterRefs(
    std::unique_ptr<BoundExpr> expr, uint32_t target_depth,
    const std::vector<std::unique_ptr<BoundExpr>>& mapping) {
  if (expr == nullptr) {
    return nullptr;
  }
  switch (expr->kind) {
    case BoundExprKind::CONSTANT:
    case BoundExprKind::PARAM:
    case BoundExprKind::COLUMN_REF:
      return expr;
    case BoundExprKind::OUTER_COLUMN_REF: {
      const auto& oref = static_cast<const BoundOuterColRefExpr&>(*expr);
      if (oref.outer_depth == target_depth &&
          oref.outer_col_idx < mapping.size() &&
          mapping[oref.outer_col_idx] != nullptr) {
        return LiftExprForOuterDepth(*mapping[oref.outer_col_idx],
                                     target_depth);
      }
      return expr;
    }
    case BoundExprKind::UNARY: {
      auto& u = static_cast<BoundUnaryExpr&>(*expr);
      u.arg =
          SubstituteSubqueryOuterRefs(std::move(u.arg), target_depth, mapping);
      return expr;
    }
    case BoundExprKind::BINARY: {
      auto& b = static_cast<BoundBinaryExpr&>(*expr);
      b.left =
          SubstituteSubqueryOuterRefs(std::move(b.left), target_depth, mapping);
      b.right = SubstituteSubqueryOuterRefs(std::move(b.right), target_depth,
                                            mapping);
      return expr;
    }
    case BoundExprKind::BOOL: {
      auto& b = static_cast<BoundBoolExpr&>(*expr);
      for (auto& a : b.args) {
        a = SubstituteSubqueryOuterRefs(std::move(a), target_depth, mapping);
      }
      return expr;
    }
    case BoundExprKind::NULL_TEST: {
      auto& nt = static_cast<BoundNullTestExpr&>(*expr);
      nt.arg = SubstituteSubqueryOuterRefs(std::move(nt.arg), target_depth,
                                           mapping);
      return expr;
    }
    case BoundExprKind::CAST: {
      auto& c = static_cast<BoundCastExpr&>(*expr);
      c.arg =
          SubstituteSubqueryOuterRefs(std::move(c.arg), target_depth, mapping);
      return expr;
    }
    case BoundExprKind::CASE: {
      auto& cs = static_cast<BoundCaseExpr&>(*expr);
      for (auto& w : cs.whens) {
        w.cond = SubstituteSubqueryOuterRefs(std::move(w.cond), target_depth,
                                             mapping);
        w.result = SubstituteSubqueryOuterRefs(std::move(w.result),
                                               target_depth, mapping);
      }
      cs.else_expr = SubstituteSubqueryOuterRefs(std::move(cs.else_expr),
                                                 target_depth, mapping);
      return expr;
    }
    case BoundExprKind::COALESCE: {
      auto& co = static_cast<BoundCoalesceExpr&>(*expr);
      for (auto& a : co.args) {
        a = SubstituteSubqueryOuterRefs(std::move(a), target_depth, mapping);
      }
      return expr;
    }
    case BoundExprKind::SCALAR_FUNC: {
      auto& sf = static_cast<BoundScalarFuncExpr&>(*expr);
      for (auto& a : sf.args) {
        a = SubstituteSubqueryOuterRefs(std::move(a), target_depth, mapping);
      }
      return expr;
    }
    case BoundExprKind::AGGREGATE: {
      auto& agg = static_cast<BoundAggExpr&>(*expr);
      agg.arg = SubstituteSubqueryOuterRefs(std::move(agg.arg), target_depth,
                                            mapping);
      agg.delim = SubstituteSubqueryOuterRefs(std::move(agg.delim),
                                              target_depth, mapping);
      return expr;
    }
    case BoundExprKind::SUBQUERY: {
      auto& sub = static_cast<BoundSubqueryExpr&>(*expr);
      sub.test_expr = SubstituteSubqueryOuterRefs(std::move(sub.test_expr),
                                                  target_depth, mapping);
      if (sub.is_correlated && sub.subquery != nullptr) {
        SubstituteSelectOuterRefs(sub.subquery.get(), target_depth + 1,
                                  mapping);
        RefreshSubqueryOuterRefs(&sub);
        sub.ReassignSubqueryId();
      }
      return expr;
    }
  }
  return expr;
}

std::unique_ptr<BoundExpr> SubstituteColumnRefs(
    std::unique_ptr<BoundExpr> expr,
    const std::vector<std::unique_ptr<BoundExpr>>& mapping) {
  if (expr == nullptr) {
    return nullptr;
  }

  switch (expr->kind) {
    case BoundExprKind::CONSTANT:
    case BoundExprKind::PARAM:
    case BoundExprKind::OUTER_COLUMN_REF:
      return expr;

    case BoundExprKind::COLUMN_REF: {
      const auto& ref = static_cast<const BoundColumnRefExpr&>(*expr);
      if (ref.col_idx < mapping.size() && mapping[ref.col_idx] != nullptr) {
        return mapping[ref.col_idx]->Clone();
      }
      return expr;
    }

    case BoundExprKind::UNARY: {
      auto& u = static_cast<BoundUnaryExpr&>(*expr);
      u.arg = SubstituteColumnRefs(std::move(u.arg), mapping);
      return expr;
    }

    case BoundExprKind::BINARY: {
      auto& b = static_cast<BoundBinaryExpr&>(*expr);
      b.left = SubstituteColumnRefs(std::move(b.left), mapping);
      b.right = SubstituteColumnRefs(std::move(b.right), mapping);
      return expr;
    }

    case BoundExprKind::BOOL: {
      auto& b = static_cast<BoundBoolExpr&>(*expr);
      for (auto& a : b.args) {
        a = SubstituteColumnRefs(std::move(a), mapping);
      }
      return expr;
    }

    case BoundExprKind::NULL_TEST: {
      auto& nt = static_cast<BoundNullTestExpr&>(*expr);
      nt.arg = SubstituteColumnRefs(std::move(nt.arg), mapping);
      return expr;
    }

    case BoundExprKind::CAST: {
      auto& c = static_cast<BoundCastExpr&>(*expr);
      c.arg = SubstituteColumnRefs(std::move(c.arg), mapping);
      return expr;
    }

    case BoundExprKind::CASE: {
      auto& cs = static_cast<BoundCaseExpr&>(*expr);
      for (auto& w : cs.whens) {
        w.cond = SubstituteColumnRefs(std::move(w.cond), mapping);
        w.result = SubstituteColumnRefs(std::move(w.result), mapping);
      }
      cs.else_expr = SubstituteColumnRefs(std::move(cs.else_expr), mapping);
      return expr;
    }

    case BoundExprKind::COALESCE: {
      auto& co = static_cast<BoundCoalesceExpr&>(*expr);
      for (auto& a : co.args) {
        a = SubstituteColumnRefs(std::move(a), mapping);
      }
      return expr;
    }

    case BoundExprKind::SCALAR_FUNC: {
      auto& sf = static_cast<BoundScalarFuncExpr&>(*expr);
      for (auto& a : sf.args) {
        a = SubstituteColumnRefs(std::move(a), mapping);
      }
      return expr;
    }

    case BoundExprKind::AGGREGATE: {
      auto& agg = static_cast<BoundAggExpr&>(*expr);
      agg.arg = SubstituteColumnRefs(std::move(agg.arg), mapping);
      agg.delim = SubstituteColumnRefs(std::move(agg.delim), mapping);
      return expr;
    }

    case BoundExprKind::SUBQUERY: {
      auto& sub = static_cast<BoundSubqueryExpr&>(*expr);
      sub.test_expr = SubstituteColumnRefs(std::move(sub.test_expr), mapping);
      if (sub.is_correlated && sub.subquery != nullptr) {
        SubstituteSelectOuterRefs(sub.subquery.get(), /*target_depth=*/1,
                                  mapping);
        RefreshSubqueryOuterRefs(&sub);
        sub.ReassignSubqueryId();
      }
      return expr;
    }
  }

  return expr;
}

std::pair<bool, bool> ClassifySides(const BoundExpr* expr, size_t left_cols) {
  std::set<uint32_t> refs;
  CollectReferencedColumns(expr, &refs);
  bool uses_left = false;
  bool uses_right = false;
  for (uint32_t c : refs) {
    if (c < left_cols) {
      uses_left = true;
    } else {
      uses_right = true;
    }
  }
  return {uses_left, uses_right};
}

bool HasSubqueryPushdownBarrier(const LogicalPlanNode* node) noexcept {
  if (node == nullptr) {
    return true;
  }
  switch (node->kind) {
    case LogicalPlanKind::LIMIT:
    case LogicalPlanKind::DISTINCT:
    case LogicalPlanKind::AGGREGATE:
    case LogicalPlanKind::UNION:
      return true;

    case LogicalPlanKind::SUBQUERY:
      // Stop inspecting at nested subquery boundaries; each LogicalSubquery
      // decides independently when `PushDownRecursive` reaches it.
      return false;

    default:
      for (const auto& child : node->children) {
        if (HasSubqueryPushdownBarrier(child.get())) {
          return true;
        }
      }
      return false;
  }
}

std::unique_ptr<LogicalPlanNode> WrapWithFilterIfNonEmpty(
    std::unique_ptr<LogicalPlanNode> node,
    std::vector<std::unique_ptr<BoundExpr>> preds) {
  if (preds.empty() || node == nullptr) {
    return node;
  }
  return std::make_unique<LogicalFilter>(CombineAndConjuncts(std::move(preds)),
                                         std::move(node));
}

std::unique_ptr<LogicalPlanNode> PushDownRecursive(
    std::unique_ptr<LogicalPlanNode> node,
    std::vector<std::unique_ptr<BoundExpr>> incoming_preds) {
  if (node == nullptr) {
    return nullptr;
  }

  switch (node->kind) {
    case LogicalPlanKind::FILTER: {
      auto filter = std::unique_ptr<LogicalFilter>(
          static_cast<LogicalFilter*>(node.release()));
      if (filter->children.empty() || filter->children[0] == nullptr) {
        return filter;
      }

      // Preserve `Filter(TRUE, Values)` for table-less `SELECT ... WHERE TRUE`
      // tests when there are no additional incoming predicates.
      if (filter->children[0]->kind == LogicalPlanKind::VALUES &&
          incoming_preds.empty() && filter->predicate != nullptr &&
          filter->predicate->kind == BoundExprKind::CONSTANT) {
        return filter;
      }

      std::vector<std::unique_ptr<BoundExpr>> merged;
      FlattenAndConjuncts(std::move(filter->predicate), &merged);
      for (auto& p : incoming_preds) {
        merged.push_back(std::move(p));
      }
      return PushDownRecursive(std::move(filter->children[0]),
                               std::move(merged));
    }

    case LogicalPlanKind::PROJECTION: {
      auto& proj = static_cast<LogicalProjection&>(*node);
      if (!proj.children.empty() && proj.children[0] != nullptr) {
        std::vector<std::unique_ptr<BoundExpr>> pushed;
        pushed.reserve(incoming_preds.size());
        for (auto& p : incoming_preds) {
          auto sub =
              FoldConstantExpr(SubstituteColumnRefs(std::move(p), proj.expressions));
          pushed.push_back(std::move(sub));
        }
        proj.children[0] = PushDownRecursive(std::move(proj.children[0]),
                                             std::move(pushed));
      }
      return node;
    }

    case LogicalPlanKind::SUBQUERY: {
      auto sub = std::unique_ptr<LogicalSubquery>(
          static_cast<LogicalSubquery*>(node.release()));
      if (sub->children.empty() || sub->children[0] == nullptr) {
        return WrapWithFilterIfNonEmpty(std::move(sub),
                                         std::move(incoming_preds));
      }

      // Push outer predicates into the subquery ONLY when no blocking operator
      // (`LIMIT`, `DISTINCT`, `AGGREGATE`) lies inside its top SPJ pipeline.
      if (incoming_preds.empty() ||
          HasSubqueryPushdownBarrier(sub->children[0].get())) {
        sub->children[0] =
            PushDownRecursive(std::move(sub->children[0]), {});
        return WrapWithFilterIfNonEmpty(std::move(sub),
                                         std::move(incoming_preds));
      }

      sub->children[0] = PushDownRecursive(std::move(sub->children[0]),
                                           std::move(incoming_preds));
      return sub;
    }

    case LogicalPlanKind::SORT:
    case LogicalPlanKind::DISTINCT: {
      if (!node->children.empty() && node->children[0] != nullptr) {
        node->children[0] = PushDownRecursive(std::move(node->children[0]),
                                              std::move(incoming_preds));
      }
      return node;
    }

    case LogicalPlanKind::AGGREGATE:
    case LogicalPlanKind::LIMIT: {
      // Aggregate and Limit act as predicate pushdown barriers.
      if (!node->children.empty() && node->children[0] != nullptr) {
        node->children[0] = PushDownRecursive(std::move(node->children[0]), {});
      }
      return WrapWithFilterIfNonEmpty(std::move(node),
                                       std::move(incoming_preds));
    }

    case LogicalPlanKind::JOIN: {
      auto join = std::unique_ptr<LogicalJoin>(
          static_cast<LogicalJoin*>(node.release()));
      if (join->children.size() < 2 || join->children[0] == nullptr ||
          join->children[1] == nullptr) {
        return WrapWithFilterIfNonEmpty(std::move(join),
                                         std::move(incoming_preds));
      }

      const size_t left_cols = join->children[0]->schema.size();
      const bool had_on_cond = (join->condition != nullptr);

      std::vector<std::unique_ptr<BoundExpr>> on_preds;
      FlattenAndConjuncts(std::move(join->condition), &on_preds);

      std::vector<std::unique_ptr<BoundExpr>> left_push;
      std::vector<std::unique_ptr<BoundExpr>> right_push;
      std::vector<std::unique_ptr<BoundExpr>> new_on_preds;
      std::vector<std::unique_ptr<BoundExpr>> stay_above;

      if (join->join_type == JoinType::INNER ||
          join->join_type == JoinType::CROSS) {
        // Combine WHERE and ON conjuncts freely for INNER/CROSS joins.
        std::vector<std::unique_ptr<BoundExpr>> all_preds;
        all_preds.reserve(incoming_preds.size() + on_preds.size());
        for (auto& p : incoming_preds) all_preds.push_back(std::move(p));
        for (auto& p : on_preds) all_preds.push_back(std::move(p));

        for (auto& p : all_preds) {
          const auto [uses_left, uses_right] =
              ClassifySides(p.get(), left_cols);
          if (uses_left && !uses_right) {
            left_push.push_back(std::move(p));
          } else if (!uses_left && uses_right) {
            ShiftColumnIndices(p.get(), -static_cast<int32_t>(left_cols));
            right_push.push_back(std::move(p));
          } else if (uses_left && uses_right) {
            new_on_preds.push_back(std::move(p));
          } else {
            stay_above.push_back(std::move(p));
          }
        }

        if (!new_on_preds.empty()) {
          join->join_type = JoinType::INNER;
        }
      } else if (join->join_type == JoinType::LEFT) {
        // WHERE predicates: ONLY left-only may push down; right-only or
        // cross-side MUST stay above the LEFT join.
        for (auto& p : incoming_preds) {
          const auto [uses_left, uses_right] =
              ClassifySides(p.get(), left_cols);
          if (uses_left && !uses_right) {
            left_push.push_back(std::move(p));
          } else {
            stay_above.push_back(std::move(p));
          }
        }
        // ON predicates: right-only (nullable side) may push into right;
        // left-only, cross-side, or constant stay in ON.
        for (auto& p : on_preds) {
          const auto [uses_left, uses_right] =
              ClassifySides(p.get(), left_cols);
          if (!uses_left && uses_right) {
            ShiftColumnIndices(p.get(), -static_cast<int32_t>(left_cols));
            right_push.push_back(std::move(p));
          } else {
            new_on_preds.push_back(std::move(p));
          }
        }
      } else if (join->join_type == JoinType::RIGHT) {
        // Symmetric mirror of LEFT: WHERE right-only pushes into right;
        // WHERE left-only/cross-side/constant stays above.
        for (auto& p : incoming_preds) {
          const auto [uses_left, uses_right] =
              ClassifySides(p.get(), left_cols);
          if (!uses_left && uses_right) {
            ShiftColumnIndices(p.get(), -static_cast<int32_t>(left_cols));
            right_push.push_back(std::move(p));
          } else {
            stay_above.push_back(std::move(p));
          }
        }
        // ON predicates: left-only (nullable side) may push into left;
        // right-only, cross-side, or constant stay in ON.
        for (auto& p : on_preds) {
          const auto [uses_left, uses_right] =
              ClassifySides(p.get(), left_cols);
          if (uses_left && !uses_right) {
            left_push.push_back(std::move(p));
          } else {
            new_on_preds.push_back(std::move(p));
          }
        }
      } else if (join->join_type == JoinType::SEMI ||
                 join->join_type == JoinType::ANTI) {
        // SEMI / ANTI schema contains left columns ONLY:
        //   - WHERE left-only predicates push safely into `left` (NEVER right).
        //   - ON right-only predicates push safely into `right` (reducing the
        //     hash build input before matching); left-only and cross-side ON
        //     predicates MUST stay in `join->condition`.
        for (auto& p : incoming_preds) {
          const auto [uses_left, uses_right] =
              ClassifySides(p.get(), left_cols);
          if (uses_left && !uses_right) {
            left_push.push_back(std::move(p));
          } else {
            stay_above.push_back(std::move(p));
          }
        }
        for (auto& p : on_preds) {
          const auto [uses_left, uses_right] =
              ClassifySides(p.get(), left_cols);
          if (!uses_left && uses_right) {
            ShiftColumnIndices(p.get(), -static_cast<int32_t>(left_cols));
            right_push.push_back(std::move(p));
          } else {
            new_on_preds.push_back(std::move(p));
          }
        }
      } else {
        // JoinType::FULL: neither WHERE nor ON predicates may drop rows
        // before the outer join runs.
        for (auto& p : incoming_preds) {
          stay_above.push_back(std::move(p));
        }
        for (auto& p : on_preds) {
          new_on_preds.push_back(std::move(p));
        }
      }

      join->children[0] = PushDownRecursive(std::move(join->children[0]),
                                            std::move(left_push));
      join->children[1] = PushDownRecursive(std::move(join->children[1]),
                                            std::move(right_push));
      join->schema = LogicalJoin::JoinOutputSchema(
          join->join_type, join->children[0]->schema,
          join->children[1]->schema);

      join->condition = CombineAndConjuncts(std::move(new_on_preds));
      if (join->condition == nullptr && had_on_cond &&
          join->join_type != JoinType::CROSS) {
        // Preserve non-null ON condition on outer joins when all ON predicates
        // pushed into the nullable side (`LEFT JOIN ... ON TRUE`).
        join->condition =
            std::make_unique<BoundConstantExpr>(Value::MakeBool(true));
      }

      return WrapWithFilterIfNonEmpty(std::move(join), std::move(stay_above));
    }

    case LogicalPlanKind::GET:
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::INDEX_SCAN:
    case LogicalPlanKind::TABLE_FUNC:
    case LogicalPlanKind::VALUES:
      return WrapWithFilterIfNonEmpty(std::move(node),
                                       std::move(incoming_preds));

    case LogicalPlanKind::UNION: {
      for (auto& ch : node->children) {
        if (ch != nullptr) {
          ch = PushDownRecursive(std::move(ch), {});
        }
      }
      return WrapWithFilterIfNonEmpty(std::move(node),
                                       std::move(incoming_preds));
    }

    case LogicalPlanKind::INSERT:
    case LogicalPlanKind::UPDATE:
    case LogicalPlanKind::DELETE:
      if (!node->children.empty() && node->children[0] != nullptr) {
        node->children[0] = PushDownRecursive(std::move(node->children[0]), {});
      }
      return node;
  }

  return node;
}

}  // namespace

std::unique_ptr<LogicalPlanNode> PushDownPredicatesInPlan(
    std::unique_ptr<LogicalPlanNode> plan) {
  return PushDownRecursive(std::move(plan), {});
}

// =============================================================================
// Pass 4: Stats-Aware Access-Path Costing & Index Selection
// =============================================================================

namespace {

bool AreColumnsCoveredBySecondaryIndex(
    const TableCatalogEntry& table, const IndexCatalogEntry& index,
    const std::vector<uint32_t>& table_col_indices) {
  std::unordered_set<uint32_t> covered_cols;
  covered_cols.reserve(index.key_columns.size() + table.pk_col_indices.size());

  for (const IndexColumnDef& kc : index.key_columns) {
    covered_cols.insert(kc.col_idx);
  }
  for (uint32_t pk_col : table.pk_col_indices) {
    covered_cols.insert(pk_col);
  }

  for (uint32_t col_idx : table_col_indices) {
    if (!covered_cols.contains(col_idx)) {
      return false;
    }
  }
  return true;
}

bool ComputeIsCovering(const TableCatalogEntry& table, const IndexScanSpec& spec,
                       const std::vector<uint32_t>& projected_col_indices) {
  if (!spec.index.has_value()) {
    return false;
  }
  return AreColumnsCoveredBySecondaryIndex(table, *spec.index,
                                           projected_col_indices);
}

bool IsHiddenRowIdColumn(const TableCatalogEntry& table,
                         uint32_t col_idx) noexcept {
  return table.has_hidden_rowid && !table.columns.empty() &&
         col_idx == static_cast<uint32_t>(table.columns.size() - 1);
}

BinaryOp FlipComparison(BinaryOp op) noexcept {
  switch (op) {
    case BinaryOp::LT:
      return BinaryOp::GT;
    case BinaryOp::LTE:
      return BinaryOp::GTE;
    case BinaryOp::GT:
      return BinaryOp::LT;
    case BinaryOp::GTE:
      return BinaryOp::LTE;
    default:
      return op;
  }
}

bool IsRangeOrEqOp(BinaryOp op) noexcept {
  return op == BinaryOp::EQ || op == BinaryOp::LT || op == BinaryOp::LTE ||
         op == BinaryOp::GT || op == BinaryOp::GTE;
}

struct ExtractedComparison {
  uint32_t table_col_idx = 0;
  BinaryOp op = BinaryOp::EQ;
  Value value;
};

std::optional<ExtractedComparison> TryExtractColComparison(
    const BoundExpr& expr, const LogicalGet& get) {
  if (expr.kind != BoundExprKind::BINARY || get.table == nullptr) {
    return std::nullopt;
  }

  const auto& bin = static_cast<const BoundBinaryExpr&>(expr);
  if (!IsRangeOrEqOp(bin.op) || bin.left == nullptr || bin.right == nullptr) {
    return std::nullopt;
  }

  const BoundColumnRefExpr* col_ref = nullptr;
  const BoundConstantExpr* const_expr = nullptr;
  BinaryOp norm_op = bin.op;

  if (bin.left->kind == BoundExprKind::COLUMN_REF &&
      bin.right->kind == BoundExprKind::CONSTANT) {
    col_ref = static_cast<const BoundColumnRefExpr*>(bin.left.get());
    const_expr = static_cast<const BoundConstantExpr*>(bin.right.get());
  } else if (bin.left->kind == BoundExprKind::CONSTANT &&
             bin.right->kind == BoundExprKind::COLUMN_REF) {
    const_expr = static_cast<const BoundConstantExpr*>(bin.left.get());
    col_ref = static_cast<const BoundColumnRefExpr*>(bin.right.get());
    norm_op = FlipComparison(bin.op);
  } else {
    return std::nullopt;
  }

  if (const_expr->value.IsNull() ||
      const_expr->value.Type().id == TypeId::SQL_NULL ||
      const_expr->value.Type().id == TypeId::INVALID) {
    return std::nullopt;
  }

  if (col_ref->return_type != const_expr->value.Type()) {
    return std::nullopt;
  }

  if (col_ref->col_idx >= get.projected_col_indices.size()) {
    return std::nullopt;
  }

  const uint32_t table_col_idx = get.projected_col_indices[col_ref->col_idx];
  if (table_col_idx >= get.table->columns.size() ||
      IsHiddenRowIdColumn(*get.table, table_col_idx)) {
    return std::nullopt;
  }

  if (get.table->columns[table_col_idx].type != col_ref->return_type) {
    return std::nullopt;
  }

  return ExtractedComparison{table_col_idx, norm_op, const_expr->value};
}

void TightenLowerBound(std::optional<IndexKeyBound>* low, const Value& val,
                       bool inclusive) {
  if (!low->has_value()) {
    *low = IndexKeyBound{val, inclusive};
    return;
  }

  const int cmp = CompareNonNullSqlValues(val, (*low)->value);
  if (cmp > 0 || (cmp == 0 && !inclusive && (*low)->inclusive)) {
    *low = IndexKeyBound{val, inclusive};
  }
}

void TightenUpperBound(std::optional<IndexKeyBound>* high, const Value& val,
                       bool inclusive) {
  if (!high->has_value()) {
    *high = IndexKeyBound{val, inclusive};
    return;
  }

  const int cmp = CompareNonNullSqlValues(val, (*high)->value);
  if (cmp < 0 || (cmp == 0 && !inclusive && (*high)->inclusive)) {
    *high = IndexKeyBound{val, inclusive};
  }
}

struct IndexCandidateEval {
  IndexScanSpec spec;
  std::vector<bool> consumed;
  size_t matched_prefix = 0;
  bool is_pk = false;
  bool is_pk_point = false;
  bool is_unique_point = false;
  bool no_extra_lookup = false;
  uint32_t tie_index_id = 0;
  double est_scan_rows = 0.0;
  double est_cost = 0.0;
};

std::optional<IndexCandidateEval> EvaluateIndexCandidate(
    const TableCatalogEntry& table,
    const std::optional<IndexCatalogEntry>& index,
    const std::vector<std::unique_ptr<BoundExpr>>& conjuncts,
    const std::vector<std::optional<ExtractedComparison>>& extracted,
    const LogicalGet& get,
    const std::set<uint32_t>& parent_needed_table_cols,
    const std::vector<ColumnStatSource>& get_col_sources,
    const std::optional<TableStats>& tbl_stats) {
  std::vector<uint32_t> key_cols;
  if (!index.has_value()) {
    if (table.has_hidden_rowid || table.pk_col_indices.empty()) {
      return std::nullopt;
    }
    key_cols = table.pk_col_indices;
  } else {
    if (index->key_columns.empty()) {
      return std::nullopt;
    }
    key_cols.reserve(index->key_columns.size());
    for (const IndexColumnDef& kc : index->key_columns) {
      key_cols.push_back(kc.col_idx);
    }
  }

  IndexCandidateEval eval;
  eval.spec.index = index;
  eval.consumed.assign(conjuncts.size(), false);
  eval.is_pk = !index.has_value();
  eval.tie_index_id = eval.is_pk ? 0u : index->index_id;

  for (uint32_t key_col : key_cols) {
    std::optional<Value> eq_val;
    for (size_t i = 0; i < extracted.size(); ++i) {
      if (!extracted[i].has_value() || extracted[i]->table_col_idx != key_col ||
          extracted[i]->op != BinaryOp::EQ) {
        continue;
      }

      if (!eq_val.has_value()) {
        eq_val = extracted[i]->value;
        eval.spec.eq_prefix_values.push_back(*eq_val);
        eval.consumed[i] = true;
      } else if (CompareNonNullSqlValues(extracted[i]->value, *eq_val) == 0) {
        eval.consumed[i] = true;
      }
    }

    if (eq_val.has_value()) {
      continue;
    }

    for (size_t i = 0; i < extracted.size(); ++i) {
      if (!extracted[i].has_value() || extracted[i]->table_col_idx != key_col) {
        continue;
      }

      const BinaryOp op = extracted[i]->op;
      if (op == BinaryOp::GT || op == BinaryOp::GTE) {
        TightenLowerBound(&eval.spec.range_low, extracted[i]->value,
                          op == BinaryOp::GTE);
        eval.consumed[i] = true;
      } else if (op == BinaryOp::LT || op == BinaryOp::LTE) {
        TightenUpperBound(&eval.spec.range_high, extracted[i]->value,
                          op == BinaryOp::LTE);
        eval.consumed[i] = true;
      }
    }

    break;
  }

  const bool has_range =
      eval.spec.range_low.has_value() || eval.spec.range_high.has_value();
  eval.matched_prefix =
      eval.spec.eq_prefix_values.size() + (has_range ? 1u : 0u);
  if (eval.matched_prefix == 0) {
    return std::nullopt;
  }

  const bool unique_candidate = eval.is_pk || index->is_unique;
  eval.spec.is_point_lookup =
      !has_range &&
      eval.spec.eq_prefix_values.size() == key_cols.size() &&
      unique_candidate;

  eval.is_pk_point = eval.is_pk && eval.spec.is_point_lookup;
  eval.is_unique_point =
      !eval.is_pk && index->is_unique && eval.spec.is_point_lookup;

  if (eval.is_pk) {
    eval.no_extra_lookup = true;
  } else {
    std::set<uint32_t> needed_cols = parent_needed_table_cols;
    std::set<uint32_t> residual_positions;
    for (size_t i = 0; i < conjuncts.size(); ++i) {
      if (!eval.consumed[i]) {
        CollectReferencedColumns(conjuncts[i].get(), &residual_positions);
      }
    }
    for (uint32_t pos : residual_positions) {
      if (pos < get.projected_col_indices.size()) {
        needed_cols.insert(get.projected_col_indices[pos]);
      }
    }
    std::vector<uint32_t> needed_vec(needed_cols.begin(), needed_cols.end());
    eval.no_extra_lookup =
        AreColumnsCoveredBySecondaryIndex(table, *index, needed_vec);
  }

  // Stats-aware cost calculation over the conjuncts enforced by this index.
  if (tbl_stats.has_value()) {
    std::vector<const BoundExpr*> consumed_exprs;
    for (size_t i = 0; i < conjuncts.size(); ++i) {
      if (eval.consumed[i]) {
        consumed_exprs.push_back(conjuncts[i].get());
      }
    }
    const double sel = CostModel::EstimateAndConjunctsSelectivity(
        consumed_exprs, get_col_sources);
    double est_rows = static_cast<double>(tbl_stats->row_count) * sel;
    if (eval.spec.is_point_lookup) {
      est_rows = std::min(est_rows, 1.0);
    }
    eval.est_scan_rows = est_rows;
    eval.est_cost =
        CostModel::EstimateIndexScanCost(est_rows, eval.no_extra_lookup);
  }

  return eval;
}

bool IsBetterM2RboCandidate(const IndexCandidateEval& a,
                            const IndexCandidateEval& b) noexcept {
  if (a.is_pk_point != b.is_pk_point) return a.is_pk_point;
  if (a.is_unique_point != b.is_unique_point) return a.is_unique_point;
  if (a.matched_prefix != b.matched_prefix) {
    return a.matched_prefix > b.matched_prefix;
  }
  if (a.no_extra_lookup != b.no_extra_lookup) return a.no_extra_lookup;
  const size_t a_eq = a.spec.eq_prefix_values.size();
  const size_t b_eq = b.spec.eq_prefix_values.size();
  if (a_eq != b_eq) return a_eq > b_eq;
  if (a.is_pk != b.is_pk) return a.is_pk;
  return a.tie_index_id < b.tie_index_id;
}

bool IsBetterCostedCandidate(const IndexCandidateEval& a,
                             const IndexCandidateEval& b,
                             bool has_stats) noexcept {
  if (!has_stats) {
    return IsBetterM2RboCandidate(a, b);
  }
  const bool a_pk1 = a.is_pk_point && a.est_scan_rows <= 1.0;
  const bool b_pk1 = b.is_pk_point && b.est_scan_rows <= 1.0;
  if (a_pk1 != b_pk1) {
    return a_pk1;
  }
  if (std::abs(a.est_cost - b.est_cost) > 1e-6) {
    return a.est_cost < b.est_cost;
  }
  return IsBetterM2RboCandidate(a, b);
}

std::set<uint32_t> MapPositionsToTableCols(
    const std::set<uint32_t>& positions, const LogicalGet& get) {
  std::set<uint32_t> out;
  for (uint32_t pos : positions) {
    if (pos < get.projected_col_indices.size()) {
      out.insert(get.projected_col_indices[pos]);
    }
  }
  return out;
}

std::unique_ptr<LogicalPlanNode> SelectIndexesInSubtree(
    std::unique_ptr<LogicalPlanNode> node,
    const std::set<uint32_t>* parent_needed_positions,
    bool preserve_all_columns, const Catalog* catalog) {
  if (node == nullptr) {
    return nullptr;
  }

  switch (node->kind) {
    case LogicalPlanKind::PROJECTION: {
      auto& proj = static_cast<LogicalProjection&>(*node);
      std::set<uint32_t> needed;
      for (const auto& expr : proj.expressions) {
        CollectReferencedColumns(expr.get(), &needed);
      }
      if (!proj.children.empty()) {
        proj.children[0] = SelectIndexesInSubtree(
            std::move(proj.children[0]), &needed, false, catalog);
      }
      return node;
    }

    case LogicalPlanKind::SUBQUERY: {
      auto& sub = static_cast<LogicalSubquery&>(*node);
      if (!sub.children.empty() && sub.children[0] != nullptr) {
        sub.children[0] = SelectIndexesInSubtree(
            std::move(sub.children[0]), parent_needed_positions,
            preserve_all_columns, catalog);
      }
      return node;
    }

    case LogicalPlanKind::AGGREGATE: {
      auto& agg = static_cast<LogicalAggregate&>(*node);
      std::set<uint32_t> needed;
      for (const auto& gb : agg.group_by) {
        CollectReferencedColumns(gb.get(), &needed);
      }
      for (const auto& a : agg.aggregates) {
        CollectReferencedColumns(a.get(), &needed);
      }
      if (!agg.children.empty()) {
        agg.children[0] = SelectIndexesInSubtree(
            std::move(agg.children[0]), &needed, false, catalog);
      }
      return node;
    }

    case LogicalPlanKind::SORT: {
      auto& sort = static_cast<LogicalSort&>(*node);
      std::set<uint32_t> needed;
      if (parent_needed_positions != nullptr) {
        needed = *parent_needed_positions;
      }
      for (const auto& ob : sort.order_by) {
        CollectReferencedColumns(ob.expr.get(), &needed);
      }
      if (!sort.children.empty()) {
        sort.children[0] = SelectIndexesInSubtree(
            std::move(sort.children[0]), &needed, preserve_all_columns, catalog);
      }
      return node;
    }

    case LogicalPlanKind::LIMIT: {
      if (!node->children.empty()) {
        node->children[0] = SelectIndexesInSubtree(
            std::move(node->children[0]), parent_needed_positions,
            preserve_all_columns, catalog);
      }
      return node;
    }

    case LogicalPlanKind::DISTINCT: {
      if (!node->children.empty() && node->children[0] != nullptr) {
        std::set<uint32_t> all_cols;
        for (uint32_t i = 0;
             i < static_cast<uint32_t>(node->children[0]->schema.size()); ++i) {
          all_cols.insert(i);
        }
        node->children[0] = SelectIndexesInSubtree(
            std::move(node->children[0]), &all_cols, preserve_all_columns,
            catalog);
      }
      return node;
    }

    case LogicalPlanKind::JOIN: {
      auto& join = static_cast<LogicalJoin&>(*node);
      if (join.children.size() < 2 || join.children[0] == nullptr ||
          join.children[1] == nullptr) {
        return node;
      }
      const size_t left_w = join.children[0]->schema.size();
      const bool is_semi_anti =
          (join.join_type == JoinType::SEMI ||
           join.join_type == JoinType::ANTI);
      std::set<uint32_t> left_needed;
      std::set<uint32_t> right_needed;

      auto split_refs = [&](const std::set<uint32_t>& refs) {
        for (uint32_t pos : refs) {
          if (pos < left_w) {
            left_needed.insert(pos);
          } else {
            right_needed.insert(pos - static_cast<uint32_t>(left_w));
          }
        }
      };

      if (parent_needed_positions != nullptr) {
        split_refs(*parent_needed_positions);
      }
      std::set<uint32_t> cond_refs;
      CollectReferencedColumns(join.condition.get(), &cond_refs);
      split_refs(cond_refs);

      const bool left_preserve_all = is_semi_anti && preserve_all_columns;
      join.children[0] = SelectIndexesInSubtree(
          std::move(join.children[0]),
          left_preserve_all && parent_needed_positions == nullptr
              ? nullptr
              : &left_needed,
          left_preserve_all, catalog);
      join.children[1] = SelectIndexesInSubtree(
          std::move(join.children[1]), &right_needed, false, catalog);
      return node;
    }

    case LogicalPlanKind::UPDATE:
    case LogicalPlanKind::DELETE: {
      if (!node->children.empty()) {
        node->children[0] = SelectIndexesInSubtree(
            std::move(node->children[0]), nullptr, /*preserve_all=*/true,
            catalog);
      }
      return node;
    }

    case LogicalPlanKind::FILTER: {
      auto filter_owner = std::unique_ptr<LogicalFilter>(
          static_cast<LogicalFilter*>(node.release()));
      if (filter_owner->children.empty() ||
          filter_owner->children[0] == nullptr) {
        return filter_owner;
      }

      if (filter_owner->children[0]->kind != LogicalPlanKind::GET) {
        std::set<uint32_t> child_needed;
        if (parent_needed_positions != nullptr) {
          child_needed = *parent_needed_positions;
        }
        CollectReferencedColumns(filter_owner->predicate.get(), &child_needed);
        filter_owner->children[0] = SelectIndexesInSubtree(
            std::move(filter_owner->children[0]),
            parent_needed_positions != nullptr ? &child_needed : nullptr,
            preserve_all_columns, catalog);
        return filter_owner;
      }

      auto& get = static_cast<LogicalGet&>(*filter_owner->children[0]);
      if (get.table == nullptr || filter_owner->predicate == nullptr) {
        return filter_owner;
      }

      std::set<uint32_t> parent_needed_table_cols;
      if (preserve_all_columns) {
        for (uint32_t col_idx : get.projected_col_indices) {
          parent_needed_table_cols.insert(col_idx);
        }
      } else if (parent_needed_positions != nullptr) {
        parent_needed_table_cols =
            MapPositionsToTableCols(*parent_needed_positions, get);
      } else {
        for (uint32_t col_idx : get.projected_col_indices) {
          parent_needed_table_cols.insert(col_idx);
        }
      }

      std::vector<std::unique_ptr<BoundExpr>> conjuncts;
      FlattenAndConjuncts(filter_owner->predicate->Clone(), &conjuncts);

      std::vector<std::optional<ExtractedComparison>> extracted;
      extracted.reserve(conjuncts.size());
      for (const auto& c : conjuncts) {
        extracted.push_back(TryExtractColComparison(*c, get));
      }

      std::optional<TableStats> tbl_stats;
      if (catalog != nullptr) {
        tbl_stats = catalog->GetTableStats(get.table->table_id);
      }
      const bool has_stats = tbl_stats.has_value();
      const auto get_col_sources =
          CostModel::ResolveLogicalColumnSources(get, catalog);

      std::optional<IndexCandidateEval> best;
      auto consider = [&](const std::optional<IndexCatalogEntry>& idx_opt) {
        auto cand = EvaluateIndexCandidate(
            *get.table, idx_opt, conjuncts, extracted, get,
            parent_needed_table_cols, get_col_sources, tbl_stats);
        if (cand.has_value() &&
            (!best.has_value() ||
             IsBetterCostedCandidate(*cand, *best, has_stats))) {
          best = std::move(cand);
        }
      };

      consider(std::nullopt);
      for (const IndexCatalogEntry& idx : get.table->indexes) {
        consider(idx);
      }

      if (!best.has_value()) {
        return filter_owner;
      }

      // Cost-based SeqScan vs IndexScan cutoff when TableStats is available:
      // compare `SeqScan (N * 1.0)` vs `IndexScan (est_rows * factor + 2.0)`,
      // while always keeping PK point lookups (`est_rows <= 1`).
      if (has_stats) {
        const double seq_cost =
            CostModel::EstimateSeqScanCost(static_cast<double>(tbl_stats->row_count));
        const bool always_prefer_pk =
            best->is_pk_point && best->est_scan_rows <= 1.0;
        if (!always_prefer_pk && best->est_cost > seq_cost) {
          return filter_owner;
        }
      }

      auto index_scan = std::make_unique<LogicalIndexScan>(
          get.table, std::move(best->spec), get.projected_col_indices,
          get.schema);

      std::vector<std::unique_ptr<BoundExpr>> residual;
      for (size_t i = 0; i < conjuncts.size(); ++i) {
        if (!best->consumed[i]) {
          residual.push_back(std::move(conjuncts[i]));
        }
      }

      if (residual.empty()) {
        return index_scan;
      }

      filter_owner->predicate = CombineAndConjuncts(std::move(residual));
      filter_owner->children[0] = std::move(index_scan);
      return filter_owner;
    }

    case LogicalPlanKind::GET:
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::INDEX_SCAN:
    case LogicalPlanKind::TABLE_FUNC:
    case LogicalPlanKind::VALUES:
    case LogicalPlanKind::INSERT:
      return node;

    case LogicalPlanKind::UNION: {
      for (auto& ch : node->children) {
        if (ch != nullptr) {
          std::set<uint32_t> all_cols;
          for (uint32_t i = 0; i < static_cast<uint32_t>(ch->schema.size());
               ++i) {
            all_cols.insert(i);
          }
          ch = SelectIndexesInSubtree(std::move(ch), &all_cols, false, catalog);
        }
      }
      return node;
    }
  }

  return node;
}

}  // namespace

std::unique_ptr<LogicalPlanNode> SelectIndexesInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const Catalog* catalog) {
  return SelectIndexesInSubtree(std::move(plan), nullptr, false, catalog);
}

// =============================================================================
// Pass 5: Top-Down Multi-Table Column Pruning & Covering Recomputation
// =============================================================================

namespace {

std::vector<uint32_t> IdentityRemap(size_t width) {
  std::vector<uint32_t> map(width);
  for (size_t i = 0; i < width; ++i) {
    map[i] = static_cast<uint32_t>(i);
  }
  return map;
}

std::vector<uint32_t> PruneSubtree(LogicalPlanNode* node,
                                   const std::set<uint32_t>& needed_positions,
                                   bool preserve_all) {
  if (node == nullptr) {
    return {};
  }

  switch (node->kind) {
    case LogicalPlanKind::GET:
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::INDEX_SCAN: {
      std::vector<uint32_t>* projected_cols = nullptr;
      std::vector<ColumnSchema>* scan_schema = nullptr;
      if (node->kind == LogicalPlanKind::GET) {
        auto& get = static_cast<LogicalGet&>(*node);
        projected_cols = &get.projected_col_indices;
        scan_schema = &get.schema;
      } else if (node->kind == LogicalPlanKind::VIRTUAL_SCAN) {
        auto& vs = static_cast<LogicalVirtualScan&>(*node);
        projected_cols = &vs.projected_col_indices;
        scan_schema = &vs.schema;
      } else {
        auto& idx_scan = static_cast<LogicalIndexScan&>(*node);
        projected_cols = &idx_scan.projected_col_indices;
        scan_schema = &idx_scan.schema;
      }

      const size_t prev_width = projected_cols->size();
      if (preserve_all) {
        return IdentityRemap(prev_width);
      }

      std::vector<uint32_t> old_to_new(prev_width, 0);
      std::vector<uint32_t> new_projected_cols;
      std::vector<ColumnSchema> new_scan_schema;
      new_projected_cols.reserve(needed_positions.size());
      new_scan_schema.reserve(needed_positions.size());

      uint32_t next_slot = 0;
      for (uint32_t old_pos : needed_positions) {
        if (old_pos >= prev_width) {
          continue;
        }
        old_to_new[old_pos] = next_slot++;
        new_projected_cols.push_back((*projected_cols)[old_pos]);
        new_scan_schema.push_back((*scan_schema)[old_pos]);
      }

      *projected_cols = std::move(new_projected_cols);
      *scan_schema = std::move(new_scan_schema);
      return old_to_new;
    }

    case LogicalPlanKind::TABLE_FUNC:
    case LogicalPlanKind::VALUES:
      return IdentityRemap(node->schema.size());

    case LogicalPlanKind::UNION: {
      for (auto& ch : node->children) {
        if (ch != nullptr) {
          std::set<uint32_t> all_cols;
          for (uint32_t i = 0; i < static_cast<uint32_t>(ch->schema.size());
               ++i) {
            all_cols.insert(i);
          }
          PruneSubtree(ch.get(), all_cols, /*preserve_all=*/false);
        }
      }
      return IdentityRemap(node->schema.size());
    }

    case LogicalPlanKind::FILTER: {
      auto& filter = static_cast<LogicalFilter&>(*node);
      if (filter.children.empty() || filter.children[0] == nullptr) {
        return IdentityRemap(filter.schema.size());
      }
      if (preserve_all) {
        return PruneSubtree(filter.children[0].get(), {}, true);
      }
      std::set<uint32_t> child_needed = needed_positions;
      CollectReferencedColumns(filter.predicate.get(), &child_needed);
      auto child_remap =
          PruneSubtree(filter.children[0].get(), child_needed, false);
      filter.schema = filter.children[0]->schema;
      RemapColumnIndices(filter.predicate.get(), child_remap);
      return child_remap;
    }

    case LogicalPlanKind::JOIN: {
      auto& join = static_cast<LogicalJoin&>(*node);
      if (join.children.size() < 2 || join.children[0] == nullptr ||
          join.children[1] == nullptr) {
        return IdentityRemap(join.schema.size());
      }
      const size_t old_left_w = join.children[0]->schema.size();
      const size_t old_right_w = join.children[1]->schema.size();
      const bool is_semi_anti =
          (join.join_type == JoinType::SEMI ||
           join.join_type == JoinType::ANTI);

      std::set<uint32_t> left_needed;
      std::set<uint32_t> right_needed;

      auto add_cols = [&](const std::set<uint32_t>& cols) {
        for (uint32_t c : cols) {
          if (c < old_left_w) {
            left_needed.insert(c);
          } else if (c < old_left_w + old_right_w) {
            right_needed.insert(c - static_cast<uint32_t>(old_left_w));
          }
        }
      };

      if (preserve_all) {
        for (uint32_t i = 0; i < old_left_w; ++i) left_needed.insert(i);
        if (!is_semi_anti) {
          for (uint32_t j = 0; j < old_right_w; ++j) right_needed.insert(j);
        }
      } else {
        add_cols(needed_positions);
      }
      std::set<uint32_t> cond_cols;
      CollectReferencedColumns(join.condition.get(), &cond_cols);
      add_cols(cond_cols);

      auto left_remap =
          PruneSubtree(join.children[0].get(), left_needed, preserve_all);
      // Right child of SEMI/ANTI only supplies columns referenced by
      // `join.condition`, even under `UPDATE`/`DELETE` `preserve_all`.
      auto right_remap = PruneSubtree(
          join.children[1].get(), right_needed,
          is_semi_anti ? false : preserve_all);

      const uint32_t new_left_w =
          static_cast<uint32_t>(join.children[0]->schema.size());
      std::vector<uint32_t> cond_remap(old_left_w + old_right_w, 0);
      for (size_t i = 0; i < old_left_w && i < left_remap.size(); ++i) {
        cond_remap[i] = left_remap[i];
      }
      for (size_t j = 0; j < old_right_w && j < right_remap.size(); ++j) {
        cond_remap[old_left_w + j] = new_left_w + right_remap[j];
      }

      join.schema = LogicalJoin::JoinOutputSchema(
          join.join_type, join.children[0]->schema, join.children[1]->schema);
      RemapColumnIndices(join.condition.get(), cond_remap);
      if (is_semi_anti) {
        return left_remap;
      }
      return cond_remap;
    }

    case LogicalPlanKind::PROJECTION: {
      auto& proj = static_cast<LogicalProjection&>(*node);
      if (proj.children.empty() || proj.children[0] == nullptr) {
        return IdentityRemap(proj.schema.size());
      }
      std::set<uint32_t> child_needed;
      for (const auto& expr : proj.expressions) {
        CollectReferencedColumns(expr.get(), &child_needed);
      }
      auto child_remap =
          PruneSubtree(proj.children[0].get(), child_needed, false);
      for (auto& expr : proj.expressions) {
        RemapColumnIndices(expr.get(), child_remap);
      }
      return IdentityRemap(proj.schema.size());
    }

    case LogicalPlanKind::SUBQUERY: {
      auto& sub = static_cast<LogicalSubquery&>(*node);
      if (sub.children.empty() || sub.children[0] == nullptr) {
        return IdentityRemap(sub.schema.size());
      }

      const size_t prev_width = sub.schema.size();
      if (!preserve_all &&
          sub.children[0]->kind == LogicalPlanKind::PROJECTION) {
        auto& proj = static_cast<LogicalProjection&>(*sub.children[0]);
        if (proj.schema.size() == prev_width &&
            proj.expressions.size() == prev_width) {
          std::vector<uint32_t> old_to_new(prev_width, 0);
          std::vector<std::unique_ptr<BoundExpr>> new_exprs;
          std::vector<ColumnSchema> new_proj_schema;
          std::vector<ColumnSchema> new_sub_schema;
          new_exprs.reserve(needed_positions.size());
          new_proj_schema.reserve(needed_positions.size());
          new_sub_schema.reserve(needed_positions.size());

          std::set<uint32_t> child_needed;
          uint32_t next_slot = 0;
          for (uint32_t old_pos : needed_positions) {
            if (old_pos >= prev_width) {
              continue;
            }
            old_to_new[old_pos] = next_slot++;
            CollectReferencedColumns(proj.expressions[old_pos].get(),
                                     &child_needed);
            new_exprs.push_back(std::move(proj.expressions[old_pos]));
            new_proj_schema.push_back(std::move(proj.schema[old_pos]));
            new_sub_schema.push_back(std::move(sub.schema[old_pos]));
          }

          proj.expressions = std::move(new_exprs);
          proj.schema = std::move(new_proj_schema);
          sub.schema = std::move(new_sub_schema);

          if (!proj.children.empty() && proj.children[0] != nullptr) {
            auto child_remap =
                PruneSubtree(proj.children[0].get(), child_needed, false);
            for (auto& expr : proj.expressions) {
              RemapColumnIndices(expr.get(), child_remap);
            }
          }
          return old_to_new;
        }
      }

      // Blocking/non-projection boundary (`DISTINCT`, `LIMIT`, `AGGREGATE`,
      // `SORT`, etc.): preserve all subquery output columns while still
      // pruning unused underlying table columns inside the subquery tree.
      std::set<uint32_t> all_cols;
      for (uint32_t i = 0;
           i < static_cast<uint32_t>(sub.children[0]->schema.size()); ++i) {
        all_cols.insert(i);
      }
      auto child_remap =
          PruneSubtree(sub.children[0].get(), all_cols, preserve_all);
      if (child_remap.size() == prev_width &&
          sub.children[0]->schema.size() == prev_width) {
        std::vector<ColumnSchema> new_schema(prev_width);
        for (size_t i = 0; i < prev_width; ++i) {
          new_schema[child_remap[i]] = std::move(sub.schema[i]);
        }
        sub.schema = std::move(new_schema);
        return child_remap;
      }
      return IdentityRemap(prev_width);
    }

    case LogicalPlanKind::AGGREGATE: {
      auto& agg = static_cast<LogicalAggregate&>(*node);
      if (agg.children.empty() || agg.children[0] == nullptr) {
        return IdentityRemap(agg.schema.size());
      }
      std::set<uint32_t> child_needed;
      for (const auto& gb : agg.group_by) {
        CollectReferencedColumns(gb.get(), &child_needed);
      }
      for (const auto& a : agg.aggregates) {
        CollectReferencedColumns(a.get(), &child_needed);
      }
      auto child_remap =
          PruneSubtree(agg.children[0].get(), child_needed, false);
      for (auto& gb : agg.group_by) {
        RemapColumnIndices(gb.get(), child_remap);
      }
      for (auto& a : agg.aggregates) {
        RemapColumnIndices(a.get(), child_remap);
      }
      return IdentityRemap(agg.schema.size());
    }

    case LogicalPlanKind::SORT: {
      auto& sort = static_cast<LogicalSort&>(*node);
      if (sort.children.empty() || sort.children[0] == nullptr) {
        return IdentityRemap(sort.schema.size());
      }
      std::set<uint32_t> child_needed = needed_positions;
      for (const auto& ob : sort.order_by) {
        CollectReferencedColumns(ob.expr.get(), &child_needed);
      }
      auto child_remap =
          PruneSubtree(sort.children[0].get(), child_needed, preserve_all);
      sort.schema = sort.children[0]->schema;
      for (auto& ob : sort.order_by) {
        RemapColumnIndices(ob.expr.get(), child_remap);
      }
      return child_remap;
    }

    case LogicalPlanKind::LIMIT: {
      if (node->children.empty() || node->children[0] == nullptr) {
        return IdentityRemap(node->schema.size());
      }
      auto child_remap =
          PruneSubtree(node->children[0].get(), needed_positions, preserve_all);
      node->schema = node->children[0]->schema;
      return child_remap;
    }

    case LogicalPlanKind::DISTINCT: {
      if (node->children.empty() || node->children[0] == nullptr) {
        return IdentityRemap(node->schema.size());
      }
      // Distinct deduplicates across ALL columns of its child schema.
      std::set<uint32_t> all_cols;
      for (uint32_t i = 0;
           i < static_cast<uint32_t>(node->children[0]->schema.size()); ++i) {
        all_cols.insert(i);
      }
      auto child_remap =
          PruneSubtree(node->children[0].get(), all_cols, preserve_all);
      node->schema = node->children[0]->schema;
      return child_remap;
    }

    case LogicalPlanKind::INSERT:
    case LogicalPlanKind::UPDATE:
    case LogicalPlanKind::DELETE: {
      if (!node->children.empty() && node->children[0] != nullptr) {
        PruneSubtree(node->children[0].get(), {}, /*preserve_all=*/true);
      }
      return {};
    }
  }

  return {};
}

}  // namespace

void PruneColumnsInPlan(LogicalPlanNode* root) {
  if (root == nullptr) {
    return;
  }
  std::set<uint32_t> root_needed;
  for (uint32_t i = 0; i < static_cast<uint32_t>(root->schema.size()); ++i) {
    root_needed.insert(i);
  }
  PruneSubtree(root, root_needed, /*preserve_all=*/false);
}

void FinalizeCoveringFlags(LogicalPlanNode* node) {
  if (node == nullptr) {
    return;
  }

  for (auto& child : node->children) {
    FinalizeCoveringFlags(child.get());
  }

  if (node->kind == LogicalPlanKind::INDEX_SCAN) {
    auto& scan = static_cast<LogicalIndexScan&>(*node);
    if (scan.table != nullptr) {
      scan.spec.is_covering = ComputeIsCovering(*scan.table, scan.spec,
                                                scan.projected_col_indices);
    }
  }
}

// =============================================================================
// Full 5-Pass Optimizer Pipeline
// =============================================================================

std::unique_ptr<LogicalPlanNode> Optimizer::Optimize(
    std::unique_ptr<LogicalPlanNode> plan, const Catalog* catalog) {
  if (plan == nullptr) {
    return nullptr;
  }

  // Pass 1: Constant folding & boolean simplification.
  plan = FoldConstantsAndSimplifyPlan(std::move(plan));

  // Pass 2: Subquery decorrelation (uncorrelated IN / correlated EXISTS /
  // NOT EXISTS -> SEMI / ANTI joins) before pushdown and join ordering.
  plan = DecorrelateSubqueries(std::move(plan));

  // Pass 3: Predicate pushdown across Projections and Joins.
  plan = PushDownPredicatesInPlan(std::move(plan));

  // Pass 4: Subset DP / greedy join ordering for INNER/CROSS subtrees.
  plan = ReorderJoinsInPlan(std::move(plan), catalog);

  // Pass 5: Stats-aware access-path selection (`SeqScan` vs `IndexScan`).
  plan = SelectIndexesInPlan(std::move(plan), catalog);

  // Pass 6: Top-down multi-table column pruning & exact covering computation.
  PruneColumnsInPlan(plan.get());
  FinalizeCoveringFlags(plan.get());

  return plan;
}

}  // namespace rocksql
