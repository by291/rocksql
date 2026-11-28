// =============================================================================
// binder/bound_expr_utils.cpp — Canonical Bound IR Cloning, Equality & Subquery IDs
// =============================================================================
//
// Houses the single authoritative implementation of `BoundSubqueryExpr`
// lifecycle methods, `CloneBoundTableRef`, `CloneBoundSelect`, structural
// equality (`BoundExprEquals`, `BoundTableRefEquals`, `BoundSelectEquals`),
// and `CollectSelectOuterRefs` shared by `Binder`, `Planner`, and `Optimizer`.
// =============================================================================

#include "binder/bound_expr_visitor.hpp"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <set>
#include <utility>
#include <vector>

#include "common/type.hpp"
#include "common/value.hpp"

namespace rocksql {
namespace {

uint64_t NextBoundSubqueryId() noexcept {
  static std::atomic<uint64_t> next_id{1};
  return next_id.fetch_add(1, std::memory_order_relaxed);
}

bool NullableBoundExprEquals(const BoundExpr* a,
                             const BoundExpr* b) noexcept {
  if (a == nullptr || b == nullptr) {
    return a == b;
  }
  return BoundExprEquals(*a, *b);
}

}  // namespace

// -----------------------------------------------------------------------------
// BoundSubqueryExpr Out-of-Line Lifecycle & Cloning
// -----------------------------------------------------------------------------

BoundSubqueryExpr::BoundSubqueryExpr(SubqueryKind kind_in, LogicalType ret_type,
                                     std::unique_ptr<BoundExpr> test,
                                     std::unique_ptr<BoundSelect> sub,
                                     std::vector<uint32_t> outer_cols,
                                     bool correlated, uint64_t id)
    : BoundExpr(BoundExprKind::SUBQUERY, ret_type),
      sub_kind(kind_in),
      test_expr(std::move(test)),
      subquery(std::move(sub)),
      outer_col_indices(std::move(outer_cols)),
      is_correlated(correlated),
      subquery_id(id != 0 ? id : NextBoundSubqueryId()) {}

BoundSubqueryExpr::~BoundSubqueryExpr() = default;

void BoundSubqueryExpr::ReassignSubqueryId() noexcept {
  subquery_id = NextBoundSubqueryId();
}

std::unique_ptr<BoundExpr> BoundSubqueryExpr::Clone() const {
  return std::make_unique<BoundSubqueryExpr>(
      sub_kind, return_type, test_expr ? test_expr->Clone() : nullptr,
      subquery ? CloneBoundSelect(*subquery) : nullptr, outer_col_indices,
      is_correlated, subquery_id);
}

// -----------------------------------------------------------------------------
// Deep Cloning for BoundTableRef & BoundSelect
// -----------------------------------------------------------------------------

std::unique_ptr<BoundTableRef> CloneBoundTableRef(const BoundTableRef& ref) {
  switch (ref.kind) {
    case BoundTableRefKind::BASE_TABLE: {
      const auto& b = static_cast<const BoundBaseTableRef&>(ref);
      return std::make_unique<BoundBaseTableRef>(b.table, b.alias,
                                                 b.col_offset);
    }

    case BoundTableRefKind::VIRTUAL_TABLE: {
      const auto& v = static_cast<const BoundVirtualTableRef&>(ref);
      return std::make_unique<BoundVirtualTableRef>(v.virtual_table,
                                                    v.table_name, v.alias,
                                                    v.col_offset);
    }

    case BoundTableRefKind::SUBQUERY: {
      const auto& s = static_cast<const BoundSubqueryTableRef&>(ref);
      return std::make_unique<BoundSubqueryTableRef>(
          s.subquery ? CloneBoundSelect(*s.subquery) : nullptr, s.alias,
          s.col_names, s.col_offset);
    }

    case BoundTableRefKind::JOIN: {
      const auto& j = static_cast<const BoundJoinRef&>(ref);
      return std::make_unique<BoundJoinRef>(
          j.join_type, j.left ? CloneBoundTableRef(*j.left) : nullptr,
          j.right ? CloneBoundTableRef(*j.right) : nullptr,
          j.condition ? j.condition->Clone() : nullptr);
    }

    case BoundTableRefKind::TABLE_FUNC: {
      const auto& tf = static_cast<const BoundTableFuncRef&>(ref);
      std::vector<std::unique_ptr<BoundExpr>> cloned_args;
      cloned_args.reserve(tf.args.size());
      for (const auto& a : tf.args) {
        cloned_args.push_back(a ? a->Clone() : nullptr);
      }
      return std::make_unique<BoundTableFuncRef>(
          tf.func_name, std::move(cloned_args), tf.alias, tf.col_name,
          tf.col_type, tf.col_offset);
    }
  }

  return nullptr;
}

std::unique_ptr<BoundSelect> CloneBoundSelect(const BoundSelect& src) {
  auto copy = std::make_unique<BoundSelect>();
  copy->set_op = src.set_op;
  copy->set_left = src.set_left ? CloneBoundSelect(*src.set_left) : nullptr;
  copy->set_right = src.set_right ? CloneBoundSelect(*src.set_right) : nullptr;

  copy->values_rows.reserve(src.values_rows.size());
  for (const auto& row : src.values_rows) {
    std::vector<std::unique_ptr<BoundExpr>> cloned_row;
    cloned_row.reserve(row.size());
    for (const auto& cell : row) {
      cloned_row.push_back(cell ? cell->Clone() : nullptr);
    }
    copy->values_rows.push_back(std::move(cloned_row));
  }

  copy->table = src.table;
  copy->from_ref = src.from_ref ? CloneBoundTableRef(*src.from_ref) : nullptr;

  copy->select_list.reserve(src.select_list.size());
  for (const BoundSelectItem& item : src.select_list) {
    copy->select_list.push_back(BoundSelectItem{
        item.name,
        item.expr ? item.expr->Clone() : nullptr,
    });
  }

  copy->where_expr = src.where_expr ? src.where_expr->Clone() : nullptr;
  copy->is_distinct = src.is_distinct;

  copy->group_by.reserve(src.group_by.size());
  for (const auto& gb : src.group_by) {
    copy->group_by.push_back(gb ? gb->Clone() : nullptr);
  }

  copy->aggregates.reserve(src.aggregates.size());
  for (const auto& agg : src.aggregates) {
    copy->aggregates.push_back(agg ? agg->CloneAgg() : nullptr);
  }

  copy->having_expr = src.having_expr ? src.having_expr->Clone() : nullptr;

  copy->order_by.reserve(src.order_by.size());
  for (const BoundOrderByItem& ob : src.order_by) {
    copy->order_by.push_back(BoundOrderByItem{
        ob.expr ? ob.expr->Clone() : nullptr,
        ob.is_desc,
        ob.nulls_first,
    });
  }

  copy->limit = src.limit;
  copy->offset = src.offset;
  copy->row_locks = src.row_locks;
  return copy;
}

// -----------------------------------------------------------------------------
// Canonical Structural Equality
// -----------------------------------------------------------------------------

bool BoundTableRefEquals(const BoundTableRef* a,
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
      const bool same_table =
          (va.virtual_table == vb.virtual_table) ||
          (va.virtual_table != nullptr && vb.virtual_table != nullptr &&
           va.virtual_table->name == vb.virtual_table->name);
      return same_table && va.table_name == vb.table_name &&
             va.alias == vb.alias && va.col_offset == vb.col_offset;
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
      return BoundSelectEquals(*sa.subquery, *sb.subquery);
    }

    case BoundTableRefKind::JOIN: {
      const auto& ja = static_cast<const BoundJoinRef&>(*a);
      const auto& jb = static_cast<const BoundJoinRef&>(*b);
      return ja.join_type == jb.join_type &&
             BoundTableRefEquals(ja.left.get(), jb.left.get()) &&
             BoundTableRefEquals(ja.right.get(), jb.right.get()) &&
             NullableBoundExprEquals(ja.condition.get(), jb.condition.get());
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
        if (!NullableBoundExprEquals(ta.args[i].get(), tb.args[i].get())) {
          return false;
        }
      }
      return true;
    }
  }

  return false;
}

bool BoundSelectEquals(const BoundSelect& a, const BoundSelect& b) noexcept {
  if (a.set_op != b.set_op || a.table != b.table ||
      a.is_distinct != b.is_distinct || a.limit != b.limit ||
      a.offset != b.offset ||
      a.values_rows.size() != b.values_rows.size() ||
      a.select_list.size() != b.select_list.size() ||
      a.group_by.size() != b.group_by.size() ||
      a.aggregates.size() != b.aggregates.size() ||
      a.order_by.size() != b.order_by.size() ||
      a.row_locks.size() != b.row_locks.size()) {
    return false;
  }

  for (size_t i = 0; i < a.row_locks.size(); ++i) {
    if (a.row_locks[i].table != b.row_locks[i].table ||
        a.row_locks[i].col_offset != b.row_locks[i].col_offset ||
        a.row_locks[i].mode != b.row_locks[i].mode ||
        a.row_locks[i].wait_policy != b.row_locks[i].wait_policy) {
      return false;
    }
  }

  if ((a.set_left == nullptr) != (b.set_left == nullptr) ||
      (a.set_left != nullptr &&
       !BoundSelectEquals(*a.set_left, *b.set_left)) ||
      (a.set_right == nullptr) != (b.set_right == nullptr) ||
      (a.set_right != nullptr &&
       !BoundSelectEquals(*a.set_right, *b.set_right))) {
    return false;
  }

  for (size_t r = 0; r < a.values_rows.size(); ++r) {
    if (a.values_rows[r].size() != b.values_rows[r].size()) {
      return false;
    }
    for (size_t c = 0; c < a.values_rows[r].size(); ++c) {
      if (!NullableBoundExprEquals(a.values_rows[r][c].get(),
                                   b.values_rows[r][c].get())) {
        return false;
      }
    }
  }

  if (!BoundTableRefEquals(a.from_ref.get(), b.from_ref.get()) ||
      !NullableBoundExprEquals(a.where_expr.get(), b.where_expr.get()) ||
      !NullableBoundExprEquals(a.having_expr.get(), b.having_expr.get())) {
    return false;
  }

  for (size_t i = 0; i < a.select_list.size(); ++i) {
    if (a.select_list[i].name != b.select_list[i].name ||
        !NullableBoundExprEquals(a.select_list[i].expr.get(),
                                 b.select_list[i].expr.get())) {
      return false;
    }
  }

  for (size_t i = 0; i < a.group_by.size(); ++i) {
    if (!NullableBoundExprEquals(a.group_by[i].get(), b.group_by[i].get())) {
      return false;
    }
  }

  for (size_t i = 0; i < a.aggregates.size(); ++i) {
    if (!NullableBoundExprEquals(a.aggregates[i].get(),
                                 b.aggregates[i].get())) {
      return false;
    }
  }

  for (size_t i = 0; i < a.order_by.size(); ++i) {
    if (a.order_by[i].is_desc != b.order_by[i].is_desc ||
        a.order_by[i].nulls_first != b.order_by[i].nulls_first ||
        !NullableBoundExprEquals(a.order_by[i].expr.get(),
                                 b.order_by[i].expr.get())) {
      return false;
    }
  }

  return true;
}

bool BoundExprEquals(const BoundExpr& a, const BoundExpr& b) noexcept {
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
      // IEEE NaN equals NaN structurally here (matching PostgreSQL expression
      // grouping and constant deduplication rules); `-0.0 == +0.0` holds in
      // `Value::operator==`.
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
             NullableBoundExprEquals(ua.arg.get(), ub.arg.get());
    }

    case BoundExprKind::BINARY: {
      const auto& ba = static_cast<const BoundBinaryExpr&>(a);
      const auto& bb = static_cast<const BoundBinaryExpr&>(b);
      return ba.op == bb.op &&
             NullableBoundExprEquals(ba.left.get(), bb.left.get()) &&
             NullableBoundExprEquals(ba.right.get(), bb.right.get());
    }

    case BoundExprKind::BOOL: {
      const auto& ba = static_cast<const BoundBoolExpr&>(a);
      const auto& bb = static_cast<const BoundBoolExpr&>(b);
      if (ba.op != bb.op || ba.args.size() != bb.args.size()) {
        return false;
      }
      for (size_t i = 0; i < ba.args.size(); ++i) {
        if (!NullableBoundExprEquals(ba.args[i].get(), bb.args[i].get())) {
          return false;
        }
      }
      return true;
    }

    case BoundExprKind::NULL_TEST: {
      const auto& na = static_cast<const BoundNullTestExpr&>(a);
      const auto& nb = static_cast<const BoundNullTestExpr&>(b);
      return na.op == nb.op &&
             NullableBoundExprEquals(na.arg.get(), nb.arg.get());
    }

    case BoundExprKind::CAST:
      return NullableBoundExprEquals(
          static_cast<const BoundCastExpr&>(a).arg.get(),
          static_cast<const BoundCastExpr&>(b).arg.get());

    case BoundExprKind::CASE: {
      const auto& ca = static_cast<const BoundCaseExpr&>(a);
      const auto& cb = static_cast<const BoundCaseExpr&>(b);
      if (ca.whens.size() != cb.whens.size() ||
          !NullableBoundExprEquals(ca.else_expr.get(), cb.else_expr.get())) {
        return false;
      }
      for (size_t i = 0; i < ca.whens.size(); ++i) {
        if (!NullableBoundExprEquals(ca.whens[i].cond.get(),
                                     cb.whens[i].cond.get()) ||
            !NullableBoundExprEquals(ca.whens[i].result.get(),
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
        if (!NullableBoundExprEquals(ca.args[i].get(), cb.args[i].get())) {
          return false;
        }
      }
      return true;
    }

    case BoundExprKind::SCALAR_FUNC: {
      const auto& sa = static_cast<const BoundScalarFuncExpr&>(a);
      const auto& sb = static_cast<const BoundScalarFuncExpr&>(b);
      const bool same_func =
          (sa.func == sb.func) ||
          (sa.func != nullptr && sb.func != nullptr &&
           sa.func->name == sb.func->name);
      if (!same_func || sa.args.size() != sb.args.size()) {
        return false;
      }
      for (size_t i = 0; i < sa.args.size(); ++i) {
        if (!NullableBoundExprEquals(sa.args[i].get(), sb.args[i].get())) {
          return false;
        }
      }
      return true;
    }

    case BoundExprKind::AGGREGATE: {
      const auto& aa = static_cast<const BoundAggExpr&>(a);
      const auto& ab = static_cast<const BoundAggExpr&>(b);
      return aa.func == ab.func &&
             NullableBoundExprEquals(aa.arg.get(), ab.arg.get()) &&
             NullableBoundExprEquals(aa.delim.get(), ab.delim.get());
    }

    case BoundExprKind::SUBQUERY: {
      const auto& sa = static_cast<const BoundSubqueryExpr&>(a);
      const auto& sb = static_cast<const BoundSubqueryExpr&>(b);
      if (sa.sub_kind != sb.sub_kind ||
          !NullableBoundExprEquals(sa.test_expr.get(), sb.test_expr.get())) {
        return false;
      }
      if (sa.subquery == nullptr || sb.subquery == nullptr) {
        return sa.subquery == sb.subquery;
      }
      return BoundSelectEquals(*sa.subquery, *sb.subquery);
    }
  }

  return false;
}

// -----------------------------------------------------------------------------
// Shared Outer-Column Reference Collector
// -----------------------------------------------------------------------------

void CollectSelectOuterRefs(const BoundSelect& sel, uint32_t target_depth,
                            std::set<uint32_t>* out_cols,
                            bool* out_any_outer_ref) {
  if (out_cols == nullptr || out_any_outer_ref == nullptr) {
    return;
  }

  VisitBoundSelectExprs(sel, [&](const BoundExpr& expr) {
    VisitBoundExpr(expr, [&](const BoundExpr& node) {
      if (node.kind == BoundExprKind::OUTER_COLUMN_REF) {
        const auto& oref = static_cast<const BoundOuterColRefExpr&>(node);
        if (oref.outer_depth == target_depth) {
          out_cols->insert(oref.outer_col_idx);
          *out_any_outer_ref = true;
        } else if (oref.outer_depth > target_depth) {
          *out_any_outer_ref = true;
        }
      } else if (node.kind == BoundExprKind::SUBQUERY) {
        const auto& sub = static_cast<const BoundSubqueryExpr&>(node);
        if (sub.subquery != nullptr) {
          CollectSelectOuterRefs(*sub.subquery, target_depth + 1, out_cols,
                                 out_any_outer_ref);
        }
      }
    });
  });
}

}  // namespace rocksql
