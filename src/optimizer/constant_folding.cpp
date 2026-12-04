// =============================================================================
// optimizer/constant_folding.cpp — Shared Expr Helpers & Constant Folding Pass
// =============================================================================
//
// Houses two closely related responsibilities:
//   1. Shared `BoundExpr` / `Value` utilities declared in `optimizer.hpp`
//      (PostgreSQL total float8/SQL value ordering, column index collection
//      and remapping, outer-ref scope refreshing, list cloning, cast unwrap).
//   2. Pass 1 (`FoldConstantExpr`, `FoldConstantsAndSimplifyPlan`):
//      Bottom-up constant folding within the current query scope and SQL
//      three-valued boolean simplification (`AND`/`OR`/`NOT`), including:
//        - Overflow-checked `INT4` / `INT8` / `FLOAT8` / `NUMERIC` folding
//        - Fault-preserving boolean short-circuiting via `MayRaiseRuntimeError`
//        - `Filter(FALSE)` -> empty `LogicalValues` preserving schema
//        - Redundant `Filter(TRUE)` elimination (keeping `Filter(TRUE, Values)`)
// =============================================================================

#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <set>
#include <type_traits>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "execution/data_chunk.hpp"
#include "common/jsonb_utils.hpp"
#include "execution/expression_executor.hpp"
#include "execution/vector.hpp"

namespace rocksql {

// =============================================================================
// Shared BoundExpr & Value Utilities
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

    case TypeId::TIMESTAMPTZ: {
      const int64_t ta = a.GetTimestampTz();
      const int64_t tb = b.GetTimestampTz();
      return (ta < tb) ? -1 : ((ta > tb) ? 1 : 0);
    }

    case TypeId::INTERVAL:
      return ComparePgInterval(a.GetInterval(), b.GetInterval());

    case TypeId::UUID:
      return ComparePgUuid(a.GetUuid(), b.GetUuid());

    case TypeId::BYTEA: {
      const std::string& ba = a.GetBytea();
      const std::string& bb = b.GetBytea();
      return (ba < bb) ? -1 : ((ba > bb) ? 1 : 0);
    }

    case TypeId::JSONB:
      return jsonb::CompareJsonbText(a.GetJsonb(), b.GetJsonb());

    case TypeId::ARRAY: {
      const auto& la = a.GetArray();
      const auto& lb = b.GetArray();
      const size_t n = std::min(la.size(), lb.size());
      for (size_t i = 0; i < n; ++i) {
        if (la[i].IsNull() && lb[i].IsNull()) continue;
        if (la[i].IsNull()) return 1;
        if (lb[i].IsNull()) return -1;
        const int cmp = CompareNonNullSqlValues(la[i], lb[i]);
        if (cmp != 0) return cmp;
      }
      return (la.size() < lb.size()) ? -1 : ((la.size() > lb.size()) ? 1 : 0);
    }

    case TypeId::STRUCT: {
      const auto& fa = a.GetStruct();
      const auto& fb = b.GetStruct();
      const size_t n = std::min(fa.size(), fb.size());
      for (size_t i = 0; i < n; ++i) {
        if (fa[i].IsNull() && fb[i].IsNull()) continue;
        if (fa[i].IsNull()) return 1;
        if (fb[i].IsNull()) return -1;
        const int cmp = CompareNonNullSqlValues(fa[i], fb[i]);
        if (cmp != 0) return cmp;
      }
      return (fa.size() < fb.size()) ? -1 : ((fa.size() > fb.size()) ? 1 : 0);
    }

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return 0;
  }
  return 0;
}

void RefreshSubqueryOuterRefs(BoundSubqueryExpr* sub) {
  if (sub == nullptr) {
    return;
  }

  std::set<ColumnBinding> outer_bindings;
  bool any_outer_binding = false;
  if (sub->subquery != nullptr) {
    CollectSelectOuterBindings(*sub->subquery, /*target_depth=*/1,
                               &outer_bindings, &any_outer_binding);
  }
  sub->outer_col_bindings.assign(outer_bindings.begin(), outer_bindings.end());
  sub->is_correlated = any_outer_binding;
}

void CollectReferencedBindings(const BoundExpr* expr,
                               std::unordered_set<ColumnBinding>* out_bindings) {
  if (expr == nullptr || out_bindings == nullptr) {
    return;
  }

  VisitBoundExpr(*expr, [out_bindings](const BoundExpr& node) {
    if (node.kind == BoundExprKind::COLUMN_REF) {
      const auto& ref = static_cast<const BoundColumnRefExpr&>(node);
      if (ref.binding.IsValid()) {
        out_bindings->insert(ref.binding);
      }
    } else if (node.kind == BoundExprKind::SUBQUERY) {
      // `VisitBoundExpr` descends into `sub.test_expr` and stops at
      // `sub.subquery`; incorporate cached immediate outer-scope bindings.
      const auto& sub = static_cast<const BoundSubqueryExpr&>(node);
      for (const ColumnBinding& b : sub.outer_col_bindings) {
        if (b.IsValid()) {
          out_bindings->insert(b);
        }
      }
    }
  });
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
// Internal Safety Predicate
// =============================================================================

namespace optimizer_detail {

bool MayRaiseRuntimeError(const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return false;
  }

  return AnyBoundExpr(*expr, [](const BoundExpr& node) {
    if (node.kind == BoundExprKind::PARAM ||
        node.kind == BoundExprKind::SUBQUERY ||
        node.kind == BoundExprKind::CAST ||
        node.kind == BoundExprKind::SCALAR_FUNC) {
      return true;
    }
    if (node.kind == BoundExprKind::UNARY) {
      return static_cast<const BoundUnaryExpr&>(node).op == UnaryOp::MINUS;
    }
    if (node.kind == BoundExprKind::BINARY) {
      const BinaryOp op = static_cast<const BoundBinaryExpr&>(node).op;
      return op == BinaryOp::ADD || op == BinaryOp::SUB ||
             op == BinaryOp::MUL || op == BinaryOp::DIV ||
             op == BinaryOp::MOD || op == BinaryOp::REGEX_MATCH ||
             op == BinaryOp::REGEX_NOT_MATCH ||
             op == BinaryOp::REGEX_IMATCH || op == BinaryOp::REGEX_NOT_IMATCH ||
             op == BinaryOp::JSON_PATH || op == BinaryOp::JSON_PATH_TEXT ||
             op == BinaryOp::JSON_EXISTS_ANY ||
             op == BinaryOp::JSON_EXISTS_ALL ||
             op == BinaryOp::JSON_DELETE_PATH;
    }
    return false;
  });
}

bool ExprHasVolatileOrSubquery(const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return false;
  }

  return AnyBoundExpr(*expr, [](const BoundExpr& node) {
    if (node.kind == BoundExprKind::SCALAR_FUNC) {
      const auto& sf = static_cast<const BoundScalarFuncExpr&>(node);
      return sf.func == nullptr ||
             sf.func->volatility == FunctionVolatility::VOLATILE;
    }
    return node.kind == BoundExprKind::SUBQUERY;
  });
}

}  // namespace optimizer_detail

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

// Evaluates constant expressions via `ExpressionExecutor` over a single dummy
// row (used for complex operators such as `LIKE`, regex, `NUMERIC`, `DATE`, and
// stateless scalar functions). Leaves the node unfolded if evaluation fails.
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
      bin.op == BinaryOp::REGEX_NOT_IMATCH ||
      lval.Type().id != rval.Type().id || lval.Type().id == TypeId::NUMERIC ||
      lval.Type().id == TypeId::DATE || rval.Type().id == TypeId::DATE ||
      lval.Type().id == TypeId::INTERVAL ||
      rval.Type().id == TypeId::INTERVAL) {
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
    case TypeId::TIMESTAMPTZ:
    case TypeId::INTERVAL:
    case TypeId::UUID:
    case TypeId::BYTEA:
    case TypeId::JSONB: {
      if (bin.op == BinaryOp::EQ || bin.op == BinaryOp::NEQ ||
          bin.op == BinaryOp::LT || bin.op == BinaryOp::LTE ||
          bin.op == BinaryOp::GT || bin.op == BinaryOp::GTE) {
        const int cmp = CompareNonNullSqlValues(lval, rval);
        bool res = false;
        switch (bin.op) {
          case BinaryOp::EQ:
            res = (cmp == 0);
            break;
          case BinaryOp::NEQ:
            res = (cmp != 0);
            break;
          case BinaryOp::LT:
            res = (cmp < 0);
            break;
          case BinaryOp::LTE:
            res = (cmp <= 0);
            break;
          case BinaryOp::GT:
            res = (cmp > 0);
            break;
          case BinaryOp::GTE:
            res = (cmp >= 0);
            break;
          default:
            break;
        }
        return std::make_unique<BoundConstantExpr>(Value::MakeBool(res));
      }

      // Guard DST/TimeZone-dependent `TIMESTAMPTZ +/- INTERVAL` when calendar
      // `months` or `days` are non-zero: must execute under active session TZ.
      if ((lval.Type().id == TypeId::TIMESTAMPTZ &&
           rval.Type().id == TypeId::INTERVAL &&
           (rval.GetInterval().months != 0 || rval.GetInterval().days != 0)) ||
          (rval.Type().id == TypeId::TIMESTAMPTZ &&
           lval.Type().id == TypeId::INTERVAL &&
           (lval.GetInterval().months != 0 || lval.GetInterval().days != 0))) {
        return nullptr;
      }

      return TryFoldViaExecutor(bin);
    }

    default:
      return nullptr;
  }
}

// Returns true iff `expr` is deterministic, subquery-free, and cannot raise a
// runtime SQL error (division by zero, overflow, invalid cast, etc.), making it
// safe to hoist ahead of sibling predicates or absorb in boolean factoring.
bool IsSafeToHoistBoolConjunct(const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return false;
  }

  if (optimizer_detail::MayRaiseRuntimeError(expr)) {
    return false;
  }

  return !AnyBoundExpr(*expr, [](const BoundExpr& node) {
    if (node.kind == BoundExprKind::SUBQUERY) {
      return true;
    }
    if (node.kind == BoundExprKind::SCALAR_FUNC) {
      const auto& sf = static_cast<const BoundScalarFuncExpr&>(node);
      return sf.func != nullptr &&
             sf.func->volatility == FunctionVolatility::VOLATILE;
    }
    return false;
  });
}

// Forward declaration for recursive simplification after CNF factoring.
std::unique_ptr<BoundExpr> SimplifyBoolExpr(std::unique_ptr<BoundBoolExpr> b);

// Extracts structurally identical, pure, fault-safe conjuncts common to ALL
// disjuncts of a `BoolOp::OR` expression:
//   - `(A AND B) OR (A AND C)  ->  A AND (B OR C)`
//   - `(A AND B) OR A          ->  A`  (safe absorption when `B` is safe)
//
// Soundness Invariants (SQL 3VL + Runtime Fault Short-Circuiting):
//   1. Exact 3VL equivalence holds across all 27 `(TRUE, FALSE, NULL)^3`
//      truth-table combinations for both factoring and absorption.
//   2. Fault/volatility prefix barrier: a factor `f` may only be hoisted if
//      it appears BEFORE the first unsafe (`MayRaiseRuntimeError`, `VOLATILE`,
//      or `SUBQUERY`) conjunct in EVERY disjunct. This prevents hoisting `a = 1`
//      ahead of `10 / x > 1` in `(10 / x > 1 AND a = 1) OR (a = 1 AND b = 2)`.
//   3. Absorption short-circuit guard: if stripping common factors empties a
//      disjunct (making it `TRUE`) while any sibling residual disjunct is
//      unsafe (e.g., `x <> 0 OR (x <> 0 AND 10 / y > 1)`), abort factoring
//      completely so `SimplifyBoolExpr` cannot reorder `TRUE` after the fault.
std::unique_ptr<BoundExpr> TryExtractOrCommonFactors(
    std::unique_ptr<BoundBoolExpr> or_expr) {
  constexpr size_t kMaxCnfDisjuncts = 64;
  constexpr size_t kMaxCnfConjunctsPerDisjunct = 64;

  const size_t k = or_expr->args.size();
  if (k < 2 || k > kMaxCnfDisjuncts) {
    return or_expr;
  }

  // Flatten each disjunct into its top-level `AND` conjunct views and record
  // the safe prefix length before any faulting/volatile/subquery conjunct.
  std::vector<std::vector<const BoundExpr*>> disj_conjs(k);
  std::vector<size_t> safe_prefix_lens(k, 0);

  for (size_t i = 0; i < k; ++i) {
    CollectAndConjunctViews(or_expr->args[i].get(), &disj_conjs[i]);
    if (disj_conjs[i].empty() ||
        disj_conjs[i].size() > kMaxCnfConjunctsPerDisjunct) {
      return or_expr;
    }

    size_t prefix = 0;
    while (prefix < disj_conjs[i].size() &&
           IsSafeToHoistBoolConjunct(disj_conjs[i][prefix])) {
      ++prefix;
    }
    if (prefix == 0) {
      return or_expr;
    }
    safe_prefix_lens[i] = prefix;
  }

  // Fast-reject by intersecting safe prefixes of the first two disjuncts.
  // For flat `IN (...)` chains (`x = 1 OR x = 2 ...`), this exits in O(1).
  std::vector<const BoundExpr*> common;
  for (size_t j = 0; j < safe_prefix_lens[0]; ++j) {
    const BoundExpr* cand = disj_conjs[0][j];

    bool already_chosen = false;
    for (const BoundExpr* prev : common) {
      if (BoundExprEquals(*prev, *cand)) {
        already_chosen = true;
        break;
      }
    }
    if (already_chosen) {
      continue;
    }

    bool in_second = false;
    for (size_t m = 0; m < safe_prefix_lens[1]; ++m) {
      if (BoundExprEquals(*disj_conjs[1][m], *cand)) {
        in_second = true;
        break;
      }
    }
    if (in_second) {
      common.push_back(cand);
    }
  }

  if (common.empty()) {
    return or_expr;
  }

  // Narrow `common` to factors present in the safe prefix of EVERY remaining
  // disjunct (`2 .. k - 1`).
  for (size_t i = 2; i < k && !common.empty(); ++i) {
    std::vector<const BoundExpr*> next_common;
    next_common.reserve(common.size());
    for (const BoundExpr* cand : common) {
      bool found = false;
      for (size_t m = 0; m < safe_prefix_lens[i]; ++m) {
        if (BoundExprEquals(*disj_conjs[i][m], *cand)) {
          found = true;
          break;
        }
      }
      if (found) {
        next_common.push_back(cand);
      }
    }
    common = std::move(next_common);
  }

  if (common.empty()) {
    return or_expr;
  }

  // Compute remaining conjuncts per disjunct after stripping extracted common
  // factors, and check whether any disjunct became empty (absorption).
  std::vector<std::vector<const BoundExpr*>> residual_views(k);
  bool any_disjunct_empty = false;

  for (size_t i = 0; i < k; ++i) {
    for (const BoundExpr* c : disj_conjs[i]) {
      bool is_common = false;
      for (const BoundExpr* f : common) {
        if (BoundExprEquals(*f, *c)) {
          is_common = true;
          break;
        }
      }
      if (!is_common) {
        residual_views[i].push_back(c);
      }
    }
    if (residual_views[i].empty()) {
      any_disjunct_empty = true;
    }
  }

  // Absorption guard: abort factoring if stripping common factors emptied a
  // disjunct while ANY sibling residual disjunct contains an unsafe expression.
  if (any_disjunct_empty) {
    for (size_t i = 0; i < k; ++i) {
      for (const BoundExpr* c : residual_views[i]) {
        if (!IsSafeToHoistBoolConjunct(c)) {
          return or_expr;
        }
      }
    }
  }

  // Materialize hoisted common factors preserving original left-to-right order.
  std::vector<std::unique_ptr<BoundExpr>> out_and_args;
  out_and_args.reserve(common.size() + (any_disjunct_empty ? 0u : 1u));
  for (const BoundExpr* f : common) {
    out_and_args.push_back(f->Clone());
  }

  if (!any_disjunct_empty) {
    std::vector<std::unique_ptr<BoundExpr>> residual_disjuncts;
    residual_disjuncts.reserve(k);

    for (size_t i = 0; i < k; ++i) {
      std::vector<std::unique_ptr<BoundExpr>> rem_conjs;
      rem_conjs.reserve(residual_views[i].size());
      for (const BoundExpr* c : residual_views[i]) {
        rem_conjs.push_back(c->Clone());
      }
      residual_disjuncts.push_back(CombineAndConjuncts(std::move(rem_conjs)));
    }

    auto residual_or = SimplifyBoolExpr(std::make_unique<BoundBoolExpr>(
        BoolOp::OR, std::move(residual_disjuncts)));
    out_and_args.push_back(std::move(residual_or));
  }

  if (out_and_args.size() == 1) {
    return std::move(out_and_args[0]);
  }
  return SimplifyBoolExpr(
      std::make_unique<BoundBoolExpr>(BoolOp::AND, std::move(out_and_args)));
}

// Simplifies `BoundBoolExpr` under SQL three-valued logic:
//   - Constant folding when all operands are constant (`FALSE AND NULL -> FALSE`)
//   - Associative flattening of nested `AND` / `OR`
//   - Algebraic identities (`x AND TRUE -> x`, `x OR FALSE -> x`)
//   - Short-circuiting (`x AND FALSE -> FALSE`, `x OR TRUE -> TRUE` when peer
//     subtrees cannot fault at runtime)
//   - Double negation (`NOT (NOT x) -> x`)
//   - Fault-safe `OR` CNF common-factor extraction & absorption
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
        if (optimizer_detail::MayRaiseRuntimeError(arg.get())) {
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
      if (optimizer_detail::MayRaiseRuntimeError(arg.get())) {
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
  return TryExtractOrCommonFactors(std::move(b));
}

}  // namespace

std::unique_ptr<BoundExpr> FoldConstantExpr(std::unique_ptr<BoundExpr> expr) {
  if (expr == nullptr) {
    return nullptr;
  }

  // Fold all immediate children bottom-up within the current query scope
  // (intentionally stopping at `BoundSubqueryExpr::subquery`).
  ForEachChildExprMut(*expr, [](std::unique_ptr<BoundExpr>& child) {
    child = FoldConstantExpr(std::move(child));
  });

  switch (expr->kind) {
    case BoundExprKind::CONSTANT:
    case BoundExprKind::PARAM:
    case BoundExprKind::COLUMN_REF:
    case BoundExprKind::OUTER_COLUMN_REF:
    case BoundExprKind::AGGREGATE:
    case BoundExprKind::GROUPING_FUNC:
    case BoundExprKind::WINDOW:
    case BoundExprKind::SUBQUERY:
      return expr;

    case BoundExprKind::UNARY: {
      if (auto folded = TryFoldUnary(static_cast<const BoundUnaryExpr&>(*expr))) {
        return folded;
      }
      return expr;
    }

    case BoundExprKind::BINARY: {
      if (auto folded =
              TryFoldBinary(static_cast<const BoundBinaryExpr&>(*expr))) {
        return folded;
      }
      return expr;
    }

    case BoundExprKind::BOOL: {
      auto bool_owner = std::unique_ptr<BoundBoolExpr>(
          static_cast<BoundBoolExpr*>(expr.release()));
      return SimplifyBoolExpr(std::move(bool_owner));
    }

    case BoundExprKind::NULL_TEST: {
      const auto& nt = static_cast<const BoundNullTestExpr&>(*expr);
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
      const auto& c = static_cast<const BoundCastExpr&>(*expr);
      if (c.arg != nullptr && c.arg->kind == BoundExprKind::CONSTANT) {
        const Value& src =
            static_cast<const BoundConstantExpr&>(*c.arg).value;
        // Do NOT constant-fold casts involving `TIMESTAMPTZ` anywhere in the
        // source or target type (including `TIMESTAMPTZ[]` or composite fields)
        // because parsing/formatting/zone conversion depends on `TimeZone`.
        const bool src_has_tz = src.Type().TypeContains(TypeId::TIMESTAMPTZ);
        const bool dst_has_tz = c.return_type.TypeContains(TypeId::TIMESTAMPTZ);
        const bool tz_sensitive =
            !src.IsNull() &&
            ((src_has_tz && c.return_type != src.Type()) ||
             (dst_has_tz && src.Type() != c.return_type));
        if (tz_sensitive) {
          return expr;
        }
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
      const auto& sf = static_cast<const BoundScalarFuncExpr&>(*expr);
      bool all_const = true;
      for (const auto& arg : sf.args) {
        if (arg == nullptr || arg->kind != BoundExprKind::CONSTANT) {
          all_const = false;
          break;
        }
      }
      // Fold only immutable functions; catalog-dependent (`CATALOG_DEPENDENT`)
      // and volatile (`VOLATILE`) functions must wait until execution time.
      if (all_const && sf.func != nullptr &&
          IsConstantFoldable(sf.func->volatility)) {
        if (auto folded = TryFoldViaExecutor(sf)) {
          return folded;
        }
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

  ForEachLogicalNodeExprMut(*node, [](std::unique_ptr<BoundExpr>& slot) {
    slot = FoldConstantExpr(std::move(slot));
  });

  if (node->kind == LogicalPlanKind::LIMIT) {
    auto& lim = static_cast<LogicalLimit&>(*node);
    // Normalize a folded constant `NULL` to `nullptr` (unlimited / zero offset).
    auto normalize_null_limit = [](std::unique_ptr<BoundExpr>& slot) {
      if (slot != nullptr && slot->kind == BoundExprKind::CONSTANT &&
          static_cast<const BoundConstantExpr&>(*slot).value.IsNull()) {
        slot.reset();
      }
    };
    normalize_null_limit(lim.limit);
    normalize_null_limit(lim.offset);

    // Eliminate vacuous `LogicalLimit(nullptr, nullptr)` when compound constant
    // expressions fold away both clauses, avoiding empty `Limit ()` in EXPLAIN.
    if (lim.limit == nullptr && lim.offset == nullptr &&
        !lim.children.empty() && lim.children[0] != nullptr) {
      return std::move(lim.children[0]);
    }
    return node;
  }

  if (node->kind == LogicalPlanKind::FILTER) {
    auto filter = std::unique_ptr<LogicalFilter>(
        static_cast<LogicalFilter*>(node.release()));
    if (filter->predicate != nullptr &&
        filter->predicate->kind == BoundExprKind::CONSTANT &&
        !filter->children.empty() && filter->children[0] != nullptr) {
      const Value& v =
          static_cast<const BoundConstantExpr&>(*filter->predicate).value;
      // `WHERE FALSE` short-circuits immediately to an empty 0-row
      // LogicalValues preserving the child's exact output schema AND
      // `ColumnBinding` vector so upstream projections, joins, and aggregates
      // still resolve every column binding during physical lowering.
      if (!v.IsNull() && v.Type().id == TypeId::BOOLEAN && !v.GetBool()) {
        return std::make_unique<LogicalValues>(
            filter->children[0]->schema,
            std::vector<std::vector<std::unique_ptr<BoundExpr>>>{},
            AllocateTableIndex(), filter->children[0]->bindings);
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

  return node;
}

}  // namespace rocksql
