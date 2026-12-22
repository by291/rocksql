// =============================================================================
// optimizer/rewrites/constant_folding.cpp — Shared Expr Helpers & Constant Folding Pass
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

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr_utils.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "common/obs/logging.hpp"
#include "common/types/jsonb_utils.hpp"
#include "common/types/jsonpath.hpp"
#include "optimizer/analysis/expr_properties.hpp"
#include "optimizer/physical/physical_expr_lowering.hpp"
#include "plan/const_eval.hpp"
#include "plan/physical_expr_visitor.hpp"

namespace rocksql {

// =============================================================================
// Shared BoundExpr Utilities
// =============================================================================

void CollectReferencedBindings(
    const BoundExpr* expr,
    ankerl::unordered_dense::set<ColumnBinding>* out_bindings) {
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

const PhysicalColumnRefExpr* UnwrapCastColumnRef(
    const PhysicalExpr* expr) noexcept {
  while (expr != nullptr && expr->kind == PhysicalExprKind::CAST) {
    expr = static_cast<const PhysicalCastExpr&>(*expr).arg.get();
  }
  if (expr != nullptr && expr->kind == PhysicalExprKind::COLUMN_REF) {
    return static_cast<const PhysicalColumnRefExpr*>(expr);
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

// Evaluates constant expressions via the registered `ConstEvalFn` callback
// (used for complex operators such as `LIKE`, regex, `NUMERIC`, `DATE`, and
// stateless scalar functions). Gracefully leaves the node unfolded if no
// callback is installed or if evaluation returns a runtime error.
std::unique_ptr<BoundExpr> TryFoldViaExecutor(const BoundExpr& expr) {
  const ConstEvalFn eval_fn = DefaultConstEvalFn();
  if (eval_fn == nullptr) {
    // Emit once per process so miswired binaries without a registered constant
    // evaluator surface immediately instead of silently skipping folding.
    RSQL_LOG_ONCE(OPTIMIZER, WARN, "const_fold_evaluator_unset");
    return nullptr;
  }

  auto phys_res = LowerSimpleBoundExprToPhysical(expr);
  if (!phys_res.ok() || phys_res.value() == nullptr) {
    return nullptr;
  }

  auto res = eval_fn(*phys_res.value(), /*params=*/nullptr, /*tz=*/nullptr);
  if (!res.ok()) {
    return nullptr;
  }
  return std::make_unique<BoundConstantExpr>(std::move(res).value());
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
      if (__builtin_add_overflow(l, r, &out))
        return nullptr;
      return std::make_unique<BoundConstantExpr>(make_int(out));
    }

    case BinaryOp::SUB: {
      IntT out = 0;
      if (__builtin_sub_overflow(l, r, &out))
        return nullptr;
      return std::make_unique<BoundConstantExpr>(make_int(out));
    }

    case BinaryOp::MUL: {
      IntT out = 0;
      if (__builtin_mul_overflow(l, r, &out))
        return nullptr;
      return std::make_unique<BoundConstantExpr>(make_int(out));
    }

    case BinaryOp::DIV:
      if (r == 0 || (l == std::numeric_limits<IntT>::min() && r == -1)) {
        return nullptr;
      }
      return std::make_unique<BoundConstantExpr>(make_int(l / r));

    case BinaryOp::MOD:
      if (r == 0)
        return nullptr;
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
          if (r == 0.0)
            return nullptr;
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
    case TypeId::JSONB:
    case TypeId::VECTOR:
    case TypeId::GEOMETRY: {
      if (bin.op == BinaryOp::EQ || bin.op == BinaryOp::NEQ ||
          bin.op == BinaryOp::LT || bin.op == BinaryOp::LTE ||
          bin.op == BinaryOp::GT || bin.op == BinaryOp::GTE) {
        const int cmp = CompareNonNullPgValues(lval, rval);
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

  const uint32_t props = optimizer_detail::ComputeExprProperties(expr);
  return !optimizer_detail::HasAnyExprProp(
      props, optimizer_detail::kExprPropVolatile |
                 optimizer_detail::kExprPropSubquery |
                 optimizer_detail::kExprPropMayFaultCore |
                 optimizer_detail::kExprPropParam);
}

// Forward declaration for recursive simplification after CNF factoring.
std::unique_ptr<BoundExpr> SimplifyBoolExpr(std::unique_ptr<BoundBoolExpr> b,
                                            bool* changed);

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
    std::unique_ptr<BoundBoolExpr> or_expr, bool* changed) {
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
    CollectAndConjuncts(or_expr->args[i].get(), &disj_conjs[i]);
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

  if (changed != nullptr) {
    *changed = true;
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

    auto residual_or =
        SimplifyBoolExpr(std::make_unique<BoundBoolExpr>(
                             BoolOp::OR, std::move(residual_disjuncts)),
                         changed);
    out_and_args.push_back(std::move(residual_or));
  }

  if (out_and_args.size() == 1) {
    return std::move(out_and_args[0]);
  }
  return SimplifyBoolExpr(
      std::make_unique<BoundBoolExpr>(BoolOp::AND, std::move(out_and_args)),
      changed);
}

// Simplifies `BoundBoolExpr` under SQL three-valued logic:
//   - Constant folding when all operands are constant (`FALSE AND NULL -> FALSE`)
//   - Associative flattening of nested `AND` / `OR`
//   - Algebraic identities (`x AND TRUE -> x`, `x OR FALSE -> x`)
//   - Short-circuiting (`x AND FALSE -> FALSE`, `x OR TRUE -> TRUE` when peer
//     subtrees cannot fault at runtime)
//   - Double negation (`NOT (NOT x) -> x`)
//   - Fault-safe `OR` CNF common-factor extraction & absorption
std::unique_ptr<BoundExpr> SimplifyBoolExpr(std::unique_ptr<BoundBoolExpr> b,
                                            bool* changed) {
  auto mark_changed = [changed]() noexcept {
    if (changed != nullptr) {
      *changed = true;
    }
  };

  if (b->op == BoolOp::NOT) {
    if (b->args.empty() || b->args[0] == nullptr) {
      return b;
    }
    if (b->args[0]->kind == BoundExprKind::CONSTANT) {
      mark_changed();
      const Value& v = static_cast<const BoundConstantExpr&>(*b->args[0]).value;
      if (v.IsNull()) {
        return std::make_unique<BoundConstantExpr>(
            Value::Null(TypeId::BOOLEAN));
      }
      return std::make_unique<BoundConstantExpr>(Value::MakeBool(!v.GetBool()));
    }
    if (b->args[0]->kind == BoundExprKind::BOOL) {
      auto& inner = static_cast<BoundBoolExpr&>(*b->args[0]);
      if (inner.op == BoolOp::NOT && !inner.args.empty()) {
        mark_changed();
        return std::move(inner.args[0]);
      }
    }
    return b;
  }

  // Flatten nested same-kind connectives (`(a AND b) AND c -> AND(a, b, c)`).
  bool flattened_nested = false;
  std::vector<std::unique_ptr<BoundExpr>> flat;
  for (auto& arg : b->args) {
    if (arg != nullptr && arg->kind == BoundExprKind::BOOL &&
        static_cast<const BoundBoolExpr&>(*arg).op == b->op) {
      flattened_nested = true;
      auto& nested = static_cast<BoundBoolExpr&>(*arg);
      for (auto& na : nested.args) {
        flat.push_back(std::move(na));
      }
    } else {
      flat.push_back(std::move(arg));
    }
  }
  if (flattened_nested) {
    mark_changed();
  }

  if (b->op == BoolOp::AND) {
    bool saw_false = false;
    bool saw_null = false;
    bool any_unsafe = false;
    size_t false_count = 0;
    bool dropped_true = false;
    std::vector<std::unique_ptr<BoundExpr>> kept;

    for (auto& arg : flat) {
      if (arg == nullptr)
        continue;
      if (arg->kind == BoundExprKind::CONSTANT) {
        const Value& v = static_cast<const BoundConstantExpr&>(*arg).value;
        if (v.IsNull()) {
          saw_null = true;
          kept.push_back(std::move(arg));
        } else if (!v.GetBool()) {
          saw_false = true;
          ++false_count;
        } else {
          // Constant TRUE is dropped (`x AND TRUE -> x`).
          dropped_true = true;
        }
      } else {
        if (optimizer_detail::MayRaiseRuntimeError(arg.get())) {
          any_unsafe = true;
        }
        kept.push_back(std::move(arg));
      }
    }

    if (saw_false && (!any_unsafe || kept.empty())) {
      mark_changed();
      return std::make_unique<BoundConstantExpr>(Value::MakeBool(false));
    }
    if (saw_false) {
      if (false_count > 1) {
        mark_changed();
      }
      kept.push_back(
          std::make_unique<BoundConstantExpr>(Value::MakeBool(false)));
    }
    if (dropped_true) {
      mark_changed();
    }
    if (kept.empty()) {
      mark_changed();
      return std::make_unique<BoundConstantExpr>(
          saw_null ? Value::Null(TypeId::BOOLEAN) : Value::MakeBool(true));
    }
    if (kept.size() == 1) {
      mark_changed();
      return std::move(kept[0]);
    }
    b->args = std::move(kept);
    return b;
  }

  // BoolOp::OR
  bool saw_true = false;
  bool saw_null = false;
  bool any_unsafe = false;
  size_t true_count = 0;
  bool dropped_false = false;
  std::vector<std::unique_ptr<BoundExpr>> kept;

  for (auto& arg : flat) {
    if (arg == nullptr)
      continue;
    if (arg->kind == BoundExprKind::CONSTANT) {
      const Value& v = static_cast<const BoundConstantExpr&>(*arg).value;
      if (v.IsNull()) {
        saw_null = true;
        kept.push_back(std::move(arg));
      } else if (v.GetBool()) {
        saw_true = true;
        ++true_count;
      } else {
        // Constant FALSE is dropped (`x OR FALSE -> x`).
        dropped_false = true;
      }
    } else {
      if (optimizer_detail::MayRaiseRuntimeError(arg.get())) {
        any_unsafe = true;
      }
      kept.push_back(std::move(arg));
    }
  }

  if (saw_true && (!any_unsafe || kept.empty())) {
    mark_changed();
    return std::make_unique<BoundConstantExpr>(Value::MakeBool(true));
  }
  if (saw_true) {
    if (true_count > 1) {
      mark_changed();
    }
    kept.push_back(std::make_unique<BoundConstantExpr>(Value::MakeBool(true)));
  }
  if (dropped_false) {
    mark_changed();
  }
  if (kept.empty()) {
    mark_changed();
    return std::make_unique<BoundConstantExpr>(
        saw_null ? Value::Null(TypeId::BOOLEAN) : Value::MakeBool(false));
  }
  if (kept.size() == 1) {
    mark_changed();
    return std::move(kept[0]);
  }

  b->args = std::move(kept);
  return TryExtractOrCommonFactors(std::move(b), changed);
}

std::unique_ptr<BoundExpr> FoldConstantExprInternal(
    std::unique_ptr<BoundExpr> expr, bool* changed) {
  if (expr == nullptr) {
    return nullptr;
  }

  auto mark_changed = [changed]() noexcept {
    if (changed != nullptr) {
      *changed = true;
    }
  };

  // Fold all immediate children bottom-up within the current query scope
  // (intentionally stopping at `BoundSubqueryExpr::subquery`).
  ForEachChildExprMut(*expr, [changed](std::unique_ptr<BoundExpr>& child) {
    child = FoldConstantExprInternal(std::move(child), changed);
  });

  switch (expr->kind) {
    case BoundExprKind::CONSTANT:
    case BoundExprKind::PARAM:
    case BoundExprKind::COLUMN_REF:
    case BoundExprKind::OUTER_COLUMN_REF:
    case BoundExprKind::AGGREGATE:
    case BoundExprKind::GROUPING_FUNC:
    case BoundExprKind::GAPFILL_FUNC:
    case BoundExprKind::WINDOW:
    case BoundExprKind::SUBQUERY:
      return expr;

    case BoundExprKind::JSON_EXPR: {
      // Fold strictly timezone-independent constant SQL/JSON query expressions
      // (`JSON_EXISTS` / `JSON_VALUE` / `JSON_QUERY`): all children must be
      // constants, no `TIMESTAMPTZ` anywhere in `return_type` or `PASSING`,
      // and any non-null constant `JSONPATH` must not invoke `.datetime()`.
      const auto& je = static_cast<const BoundJsonExpr&>(*expr);
      if (je.context_expr == nullptr ||
          je.context_expr->kind != BoundExprKind::CONSTANT ||
          je.path_expr == nullptr ||
          je.path_expr->kind != BoundExprKind::CONSTANT) {
        return expr;
      }
      if (je.on_empty_expr != nullptr &&
          je.on_empty_expr->kind != BoundExprKind::CONSTANT) {
        return expr;
      }
      if (je.on_error_expr != nullptr &&
          je.on_error_expr->kind != BoundExprKind::CONSTANT) {
        return expr;
      }
      if (je.return_type.TypeContains(TypeId::TIMESTAMPTZ)) {
        return expr;
      }
      for (const BoundJsonPassingArg& p : je.passing) {
        if (p.expr == nullptr || p.expr->kind != BoundExprKind::CONSTANT ||
            p.expr->return_type.TypeContains(TypeId::TIMESTAMPTZ)) {
          return expr;
        }
      }
      const Value& path_val =
          static_cast<const BoundConstantExpr&>(*je.path_expr).value;
      if (!path_val.IsNull()) {
        if (path_val.Type().id != TypeId::JSONPATH) {
          return expr;
        }
        auto compiled = jsonpath::ParseJsonPath(path_val.GetJsonpath());
        if (!compiled.ok() || compiled.value() == nullptr ||
            compiled.value()->uses_datetime()) {
          return expr;
        }
      }
      if (auto folded = TryFoldViaExecutor(je)) {
        mark_changed();
        return folded;
      }
      return expr;
    }

    case BoundExprKind::UNARY: {
      if (auto folded =
              TryFoldUnary(static_cast<const BoundUnaryExpr&>(*expr))) {
        mark_changed();
        return folded;
      }
      return expr;
    }

    case BoundExprKind::BINARY: {
      if (auto folded =
              TryFoldBinary(static_cast<const BoundBinaryExpr&>(*expr))) {
        mark_changed();
        return folded;
      }
      return expr;
    }

    case BoundExprKind::BOOL: {
      auto bool_owner = std::unique_ptr<BoundBoolExpr>(
          static_cast<BoundBoolExpr*>(expr.release()));
      return SimplifyBoolExpr(std::move(bool_owner), changed);
    }

    case BoundExprKind::NULL_TEST: {
      const auto& nt = static_cast<const BoundNullTestExpr&>(*expr);
      if (nt.arg != nullptr && nt.arg->kind == BoundExprKind::CONSTANT) {
        const bool is_null =
            static_cast<const BoundConstantExpr&>(*nt.arg).value.IsNull();
        const bool res = (nt.op == NullTestOp::IS_NULL) ? is_null : !is_null;
        mark_changed();
        return std::make_unique<BoundConstantExpr>(Value::MakeBool(res));
      }
      return expr;
    }

    case BoundExprKind::CAST: {
      const auto& c = static_cast<const BoundCastExpr&>(*expr);
      if (c.arg != nullptr && c.arg->kind == BoundExprKind::CONSTANT) {
        const Value& src = static_cast<const BoundConstantExpr&>(*c.arg).value;
        // Do NOT constant-fold casts involving `TIMESTAMPTZ` anywhere in the
        // source or target type (including `TIMESTAMPTZ[]` or composite fields)
        // because parsing/formatting/zone conversion depends on `TimeZone`.
        const bool src_has_tz = src.Type().TypeContains(TypeId::TIMESTAMPTZ);
        const bool dst_has_tz = c.return_type.TypeContains(TypeId::TIMESTAMPTZ);
        const bool tz_sensitive =
            !src.IsNull() && ((src_has_tz && c.return_type != src.Type()) ||
                              (dst_has_tz && src.Type() != c.return_type));
        if (tz_sensitive) {
          return expr;
        }
        auto cast_res = src.CastTo(c.return_type);
        if (cast_res.ok()) {
          mark_changed();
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
          if (w.result != nullptr &&
              w.result->kind == BoundExprKind::CONSTANT) {
            mark_changed();
            return std::move(w.result);
          }
          all_false_or_null = false;
          break;
        }
      }

      if (all_false_or_null) {
        if (cs.else_expr == nullptr) {
          mark_changed();
          return std::make_unique<BoundConstantExpr>(
              Value::Null(cs.return_type));
        }
        if (cs.else_expr->kind == BoundExprKind::CONSTANT) {
          mark_changed();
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
          mark_changed();
          return std::move(arg);
        }
      }

      if (all_null) {
        mark_changed();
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
      // SQL/JSON constructors format `TIMESTAMPTZ` (including nested values)
      // using the session `TimeZone`, so defer folding when any argument
      // contains `TIMESTAMPTZ`.
      if (all_const && sf.func != nullptr &&
          IsConstantFoldable(sf.func->volatility)) {
        const std::string_view fn_name = sf.func->name;
        const bool is_sql_json_ctor =
            (fn_name == "__sql_json_object" || fn_name == "__sql_json_array" ||
             fn_name == "__sql_json_scalar");
        bool tz_sensitive = false;
        if (is_sql_json_ctor) {
          for (const auto& arg : sf.args) {
            if (arg->return_type.TypeContains(TypeId::TIMESTAMPTZ)) {
              tz_sensitive = true;
              break;
            }
          }
        }
        if (!tz_sensitive) {
          if (auto folded = TryFoldViaExecutor(sf)) {
            mark_changed();
            return folded;
          }
        }
      }
      return expr;
    }
  }

  return expr;
}

}  // namespace

std::unique_ptr<BoundExpr> FoldConstantExpr(std::unique_ptr<BoundExpr> expr) {
  return FoldConstantExprInternal(std::move(expr), nullptr);
}

std::unique_ptr<LogicalPlanNode> FoldConstantsAndSimplifyPlan(
    std::unique_ptr<LogicalPlanNode> node) {
  return FoldConstantsAndSimplifyPlan(std::move(node), nullptr);
}

std::unique_ptr<LogicalPlanNode> FoldConstantsAndSimplifyPlan(
    std::unique_ptr<LogicalPlanNode> node, bool* changed) {
  if (node == nullptr) {
    return nullptr;
  }

  for (auto& child : node->children) {
    child = FoldConstantsAndSimplifyPlan(std::move(child), changed);
  }

  ForEachLogicalNodeExprMut(*node, [changed](std::unique_ptr<BoundExpr>& slot) {
    slot = FoldConstantExprInternal(std::move(slot), changed);
  });

  if (node->kind == LogicalPlanKind::LIMIT) {
    auto& lim = static_cast<LogicalLimit&>(*node);
    // Normalize a folded constant `NULL` to `nullptr` (unlimited / zero offset).
    auto normalize_null_limit = [changed](std::unique_ptr<BoundExpr>& slot) {
      if (slot != nullptr && slot->kind == BoundExprKind::CONSTANT &&
          static_cast<const BoundConstantExpr&>(*slot).value.IsNull()) {
        slot.reset();
        if (changed != nullptr) {
          *changed = true;
        }
      }
    };
    normalize_null_limit(lim.limit);
    normalize_null_limit(lim.offset);

    // Eliminate vacuous `LogicalLimit(nullptr, nullptr)` when compound constant
    // expressions fold away both clauses, avoiding empty `Limit ()` in EXPLAIN.
    if (lim.limit == nullptr && lim.offset == nullptr &&
        !lim.children.empty() && lim.children[0] != nullptr) {
      if (changed != nullptr) {
        *changed = true;
      }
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
        if (changed != nullptr) {
          *changed = true;
        }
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
        if (changed != nullptr) {
          *changed = true;
        }
        return std::move(filter->children[0]);
      }
    }
    return filter;
  }

  // Algebraic empty-branch folding (essential for Continuous Aggregate
  // `realtime = on` single-watermark fusion where outer `WHERE bucket < W` or
  // `WHERE bucket >= W` collapses one branch of `LogicalUnion` to an empty
  // `LogicalValues`):
  //   1. `LogicalProjection(empty LogicalValues)` -> empty `LogicalValues`
  //   2. `LogicalAggregate(empty LogicalValues)` (strictly grouped:
  //      `!group_by.empty() && grouping_sets.empty()`) -> empty `LogicalValues`
  //   3. `LogicalUnion(ALL)` with 1 or 2 empty `LogicalValues` children ->
  //      either empty `LogicalValues` or a binding-remapping `LogicalProjection`
  //      over the surviving live branch.
  auto is_empty_values = [](const LogicalPlanNode* child) noexcept {
    return child != nullptr && child->kind == LogicalPlanKind::VALUES &&
           static_cast<const LogicalValues*>(child)->rows.empty();
  };

  if (node->kind == LogicalPlanKind::PROJECTION && !node->children.empty() &&
      is_empty_values(node->children[0].get())) {
    auto proj = std::unique_ptr<LogicalProjection>(
        static_cast<LogicalProjection*>(node.release()));
    if (changed != nullptr) {
      *changed = true;
    }
    return std::make_unique<LogicalValues>(
        std::move(proj->schema),
        std::vector<std::vector<std::unique_ptr<BoundExpr>>>{},
        proj->table_index, std::move(proj->bindings));
  }

  if (node->kind == LogicalPlanKind::AGGREGATE && !node->children.empty() &&
      is_empty_values(node->children[0].get())) {
    auto& agg = static_cast<LogicalAggregate&>(*node);
    // NEVER fold ungrouped aggregates (`SELECT COUNT(*)`) or `GROUPING SETS`
    // (which may contain an empty grouping set `()` emitting 1 global row).
    if (!agg.group_by.empty() && agg.grouping_sets.empty()) {
      auto agg_owner = std::unique_ptr<LogicalAggregate>(
          static_cast<LogicalAggregate*>(node.release()));
      if (changed != nullptr) {
        *changed = true;
      }
      return std::make_unique<LogicalValues>(
          std::move(agg_owner->schema),
          std::vector<std::vector<std::unique_ptr<BoundExpr>>>{},
          agg_owner->table_index, std::move(agg_owner->bindings));
    }
    return node;
  }

  if (node->kind == LogicalPlanKind::UNION && node->children.size() == 2) {
    const bool left_empty = is_empty_values(node->children[0].get());
    const bool right_empty = is_empty_values(node->children[1].get());
    if (left_empty && right_empty) {
      auto uni = std::unique_ptr<LogicalUnion>(
          static_cast<LogicalUnion*>(node.release()));
      if (changed != nullptr) {
        *changed = true;
      }
      return std::make_unique<LogicalValues>(
          std::move(uni->schema),
          std::vector<std::vector<std::unique_ptr<BoundExpr>>>{},
          uni->table_index, std::move(uni->bindings));
    }
    if (left_empty || right_empty) {
      auto uni = std::unique_ptr<LogicalUnion>(
          static_cast<LogicalUnion*>(node.release()));
      std::unique_ptr<LogicalPlanNode> live = left_empty
                                                  ? std::move(uni->children[1])
                                                  : std::move(uni->children[0]);
      if (live != nullptr && live->bindings.size() == uni->bindings.size() &&
          live->schema.size() == uni->schema.size()) {
        std::vector<std::unique_ptr<BoundExpr>> remap;
        remap.reserve(uni->schema.size());
        for (size_t i = 0; i < uni->schema.size(); ++i) {
          std::unique_ptr<BoundExpr> col_ref =
              std::make_unique<BoundColumnRefExpr>(live->bindings[i],
                                                   live->schema[i].type,
                                                   live->schema[i].name);
          if (live->schema[i].type != uni->schema[i].type) {
            col_ref = std::make_unique<BoundCastExpr>(std::move(col_ref),
                                                      uni->schema[i].type);
          }
          remap.push_back(std::move(col_ref));
        }
        if (changed != nullptr) {
          *changed = true;
        }
        return std::make_unique<LogicalProjection>(
            std::move(remap), std::move(uni->schema), std::move(live),
            uni->table_index, std::move(uni->bindings));
      }
      return uni;
    }
  }

  return node;
}

}  // namespace rocksql
