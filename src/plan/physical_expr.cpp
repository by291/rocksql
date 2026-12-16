// =============================================================================
// plan/physical_expr.cpp — PhysicalExpr Lifecycle, Cloning & Equality
// =============================================================================
//
// Implements `AllocatePhysicalSubqueryId`, `PhysicalSubqueryExpr` lifecycle
// methods, deep-cloning helpers for physical specs, and structural equality
// (`PhysicalExprEquals`) inside `rocksql_plan`.
// =============================================================================

#include "plan/physical_expr.hpp"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace rocksql {

uint64_t AllocatePhysicalSubqueryId() noexcept {
  static std::atomic<uint64_t> next_id{1};
  return next_id.fetch_add(1, std::memory_order_relaxed);
}

// -----------------------------------------------------------------------------
// PhysicalSubqueryExpr Lifecycle
// -----------------------------------------------------------------------------

PhysicalSubqueryExpr::PhysicalSubqueryExpr(
    SubqueryKind kind_in, LogicalType ret_type,
    std::unique_ptr<PhysicalExpr> test, bool correlated, uint64_t id,
    std::shared_ptr<const PhysicalPlanNode> plan, BinaryOp cmp_op)
    : PhysicalExpr(PhysicalExprKind::SUBQUERY, std::move(ret_type)),
      sub_kind(kind_in),
      test_expr(std::move(test)),
      is_correlated(correlated),
      subquery_id(id != 0 ? id : AllocatePhysicalSubqueryId()),
      compiled_plan(std::move(plan)),
      compare_op(cmp_op) {}

PhysicalSubqueryExpr::~PhysicalSubqueryExpr() = default;

std::unique_ptr<PhysicalExpr> PhysicalSubqueryExpr::Clone() const {
  // Preserve `subquery_id` and share the immutable `compiled_plan` in O(1).
  auto out = std::make_unique<PhysicalSubqueryExpr>(
      sub_kind, return_type, test_expr ? test_expr->Clone() : nullptr,
      is_correlated, subquery_id, compiled_plan, compare_op);
  out->json_absent_on_null = json_absent_on_null;
  out->json_elem_format = json_elem_format;
  return out;
}

// -----------------------------------------------------------------------------
// Physical Spec Cloning Helpers
// -----------------------------------------------------------------------------

std::vector<std::unique_ptr<PhysicalExpr>> ClonePhysicalExprList(
    const std::vector<std::unique_ptr<PhysicalExpr>>& src) {
  std::vector<std::unique_ptr<PhysicalExpr>> out;
  out.reserve(src.size());
  for (const auto& e : src) {
    out.push_back(e ? e->Clone() : nullptr);
  }
  return out;
}

std::unique_ptr<PhysicalExpr> CombinePhysicalAndConjuncts(
    std::vector<std::unique_ptr<PhysicalExpr>> conjuncts) {
  std::vector<std::unique_ptr<PhysicalExpr>> non_null;
  non_null.reserve(conjuncts.size());
  for (auto& c : conjuncts) {
    if (c != nullptr) {
      non_null.push_back(std::move(c));
    }
  }
  if (non_null.empty()) {
    return nullptr;
  }
  if (non_null.size() == 1) {
    return std::move(non_null[0]);
  }
  return std::make_unique<PhysicalBoolExpr>(BoolOp::AND, std::move(non_null));
}

std::vector<PhysicalOrderByItem> ClonePhysicalOrderByItems(
    const std::vector<PhysicalOrderByItem>& src) {
  std::vector<PhysicalOrderByItem> out;
  out.reserve(src.size());
  for (const PhysicalOrderByItem& ob : src) {
    out.push_back(ob.Clone());
  }
  return out;
}

std::vector<PhysicalAggSpec> ClonePhysicalAggSpecs(
    const std::vector<PhysicalAggSpec>& src) {
  std::vector<PhysicalAggSpec> out;
  out.reserve(src.size());
  for (const PhysicalAggSpec& agg : src) {
    out.push_back(agg.Clone());
  }
  return out;
}

std::vector<PhysicalWindowSpec> ClonePhysicalWindowSpecs(
    const std::vector<PhysicalWindowSpec>& src) {
  std::vector<PhysicalWindowSpec> out;
  out.reserve(src.size());
  for (const PhysicalWindowSpec& win : src) {
    out.push_back(win.Clone());
  }
  return out;
}

std::vector<PhysicalCheckConstraint> ClonePhysicalCheckConstraints(
    const std::vector<PhysicalCheckConstraint>& src) {
  std::vector<PhysicalCheckConstraint> out;
  out.reserve(src.size());
  for (const PhysicalCheckConstraint& chk : src) {
    out.push_back(chk.Clone());
  }
  return out;
}

std::vector<PhysicalUpdateAssignment> ClonePhysicalUpdateAssignments(
    const std::vector<PhysicalUpdateAssignment>& src) {
  std::vector<PhysicalUpdateAssignment> out;
  out.reserve(src.size());
  for (const PhysicalUpdateAssignment& a : src) {
    out.push_back(a.Clone());
  }
  return out;
}

PhysicalFkCascadeExprMap ClonePhysicalFkCascadeExprMap(
    const PhysicalFkCascadeExprMap& src) {
  PhysicalFkCascadeExprMap out;
  out.reserve(src.size());
  for (const auto& [tbl_id, entry] : src) {
    out.emplace(tbl_id, entry.Clone());
  }
  return out;
}

// -----------------------------------------------------------------------------
// Structural Equality Over PhysicalExpr Trees
// -----------------------------------------------------------------------------

namespace {

bool NullablePhysicalExprEquals(const PhysicalExpr* a,
                                const PhysicalExpr* b) noexcept {
  if (a == nullptr && b == nullptr) {
    return true;
  }
  if (a == nullptr || b == nullptr) {
    return false;
  }
  return PhysicalExprEquals(*a, *b);
}

bool PhysicalExprListEquals(
    const std::vector<std::unique_ptr<PhysicalExpr>>& a,
    const std::vector<std::unique_ptr<PhysicalExpr>>& b) noexcept {
  if (a.size() != b.size()) {
    return false;
  }
  for (size_t i = 0; i < a.size(); ++i) {
    if (!NullablePhysicalExprEquals(a[i].get(), b[i].get())) {
      return false;
    }
  }
  return true;
}

}  // namespace

bool PhysicalExprEquals(const PhysicalExpr& a, const PhysicalExpr& b) noexcept {
  if (a.kind != b.kind || a.return_type != b.return_type) {
    return false;
  }

  switch (a.kind) {
    case PhysicalExprKind::CONSTANT: {
      const Value& va = static_cast<const PhysicalConstantExpr&>(a).value;
      const Value& vb = static_cast<const PhysicalConstantExpr&>(b).value;
      if (va.IsNull() && vb.IsNull()) {
        return true;
      }
      if (va.IsNull() != vb.IsNull()) {
        return false;
      }
      // Match `BoundExprEquals` NaN handling so structural comparisons remain
      // reflexive across IEEE NaN constants.
      if (va.Type().id == TypeId::FLOAT8 && vb.Type().id == TypeId::FLOAT8 &&
          std::isnan(va.GetFloat8()) && std::isnan(vb.GetFloat8())) {
        return true;
      }
      return va == vb;
    }

    case PhysicalExprKind::PARAM: {
      const auto& pa = static_cast<const PhysicalParamExpr&>(a);
      const auto& pb = static_cast<const PhysicalParamExpr&>(b);
      return pa.param_idx == pb.param_idx;
    }

    case PhysicalExprKind::COLUMN_REF: {
      const auto& ca = static_cast<const PhysicalColumnRefExpr&>(a);
      const auto& cb = static_cast<const PhysicalColumnRefExpr&>(b);
      return ca.col_idx == cb.col_idx;
    }

    case PhysicalExprKind::OUTER_COLUMN_REF: {
      const auto& oa = static_cast<const PhysicalOuterColRefExpr&>(a);
      const auto& ob = static_cast<const PhysicalOuterColRefExpr&>(b);
      return oa.outer_depth == ob.outer_depth &&
             oa.outer_col_idx == ob.outer_col_idx;
    }

    case PhysicalExprKind::UNARY: {
      const auto& ua = static_cast<const PhysicalUnaryExpr&>(a);
      const auto& ub = static_cast<const PhysicalUnaryExpr&>(b);
      return ua.op == ub.op &&
             NullablePhysicalExprEquals(ua.arg.get(), ub.arg.get());
    }

    case PhysicalExprKind::BINARY: {
      const auto& ba = static_cast<const PhysicalBinaryExpr&>(a);
      const auto& bb = static_cast<const PhysicalBinaryExpr&>(b);
      return ba.op == bb.op &&
             NullablePhysicalExprEquals(ba.left.get(), bb.left.get()) &&
             NullablePhysicalExprEquals(ba.right.get(), bb.right.get());
    }

    case PhysicalExprKind::BOOL: {
      const auto& ba = static_cast<const PhysicalBoolExpr&>(a);
      const auto& bb = static_cast<const PhysicalBoolExpr&>(b);
      return ba.op == bb.op && PhysicalExprListEquals(ba.args, bb.args);
    }

    case PhysicalExprKind::NULL_TEST: {
      const auto& na = static_cast<const PhysicalNullTestExpr&>(a);
      const auto& nb = static_cast<const PhysicalNullTestExpr&>(b);
      return na.op == nb.op &&
             NullablePhysicalExprEquals(na.arg.get(), nb.arg.get());
    }

    case PhysicalExprKind::CAST: {
      const auto& ca = static_cast<const PhysicalCastExpr&>(a);
      const auto& cb = static_cast<const PhysicalCastExpr&>(b);
      return NullablePhysicalExprEquals(ca.arg.get(), cb.arg.get());
    }

    case PhysicalExprKind::CASE: {
      const auto& ca = static_cast<const PhysicalCaseExpr&>(a);
      const auto& cb = static_cast<const PhysicalCaseExpr&>(b);
      if (ca.whens.size() != cb.whens.size()) {
        return false;
      }
      for (size_t i = 0; i < ca.whens.size(); ++i) {
        if (!NullablePhysicalExprEquals(ca.whens[i].cond.get(),
                                        cb.whens[i].cond.get()) ||
            !NullablePhysicalExprEquals(ca.whens[i].result.get(),
                                        cb.whens[i].result.get())) {
          return false;
        }
      }
      return NullablePhysicalExprEquals(ca.else_expr.get(), cb.else_expr.get());
    }

    case PhysicalExprKind::COALESCE: {
      const auto& ca = static_cast<const PhysicalCoalesceExpr&>(a);
      const auto& cb = static_cast<const PhysicalCoalesceExpr&>(b);
      return PhysicalExprListEquals(ca.args, cb.args);
    }

    case PhysicalExprKind::SCALAR_FUNC: {
      const auto& sa = static_cast<const PhysicalScalarFuncExpr&>(a);
      const auto& sb = static_cast<const PhysicalScalarFuncExpr&>(b);
      return sa.func == sb.func && PhysicalExprListEquals(sa.args, sb.args);
    }

    case PhysicalExprKind::SUBQUERY: {
      const auto& sa = static_cast<const PhysicalSubqueryExpr&>(a);
      const auto& sb = static_cast<const PhysicalSubqueryExpr&>(b);
      return sa.sub_kind == sb.sub_kind &&
             sa.is_correlated == sb.is_correlated &&
             sa.subquery_id == sb.subquery_id &&
             sa.compiled_plan.get() == sb.compiled_plan.get() &&
             sa.compare_op == sb.compare_op &&
             sa.json_absent_on_null == sb.json_absent_on_null &&
             sa.json_elem_format == sb.json_elem_format &&
             NullablePhysicalExprEquals(sa.test_expr.get(), sb.test_expr.get());
    }

    case PhysicalExprKind::JSON_EXPR: {
      const auto& ja = static_cast<const PhysicalJsonExpr&>(a);
      const auto& jb = static_cast<const PhysicalJsonExpr&>(b);
      if (ja.op != jb.op || ja.context_format != jb.context_format ||
          ja.wrapper != jb.wrapper || ja.quotes != jb.quotes ||
          ja.on_empty != jb.on_empty || ja.on_error != jb.on_error ||
          ja.passing.size() != jb.passing.size() ||
          !NullablePhysicalExprEquals(ja.context_expr.get(),
                                      jb.context_expr.get()) ||
          !NullablePhysicalExprEquals(ja.path_expr.get(), jb.path_expr.get()) ||
          !NullablePhysicalExprEquals(ja.on_empty_expr.get(),
                                      jb.on_empty_expr.get()) ||
          !NullablePhysicalExprEquals(ja.on_error_expr.get(),
                                      jb.on_error_expr.get())) {
        return false;
      }
      for (size_t i = 0; i < ja.passing.size(); ++i) {
        if (ja.passing[i].name != jb.passing[i].name ||
            ja.passing[i].format != jb.passing[i].format ||
            !NullablePhysicalExprEquals(ja.passing[i].expr.get(),
                                        jb.passing[i].expr.get())) {
          return false;
        }
      }
      return true;
    }
  }

  return false;
}

}  // namespace rocksql
