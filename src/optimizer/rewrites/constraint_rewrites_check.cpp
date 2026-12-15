// =============================================================================
// optimizer/rewrites/constraint_rewrites_check.cpp — 3VL CHECK Contradiction Pruning
// =============================================================================
//
// Implements Rewrite 5: 3VL `CHECK`-constraint contradiction pruning over
// `LogicalFilter -> LogicalGet`, folding unsatisfiable base-table scans to
// empty `LogicalValues` while respecting MVCC visibility, `min_compatible_read_ts`,
// and left-to-right safe-prefix error/volatility barriers.
// =============================================================================

#include "optimizer/rewrites/constraint_rewrites_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr_visitor.hpp"
#include "optimizer/analysis/expr_properties.hpp"
#include "optimizer/analysis/value_domain.hpp"
#include "optimizer/optimizer_internal.hpp"

namespace rocksql::constraint_rewrites_detail {
namespace {

using optimizer_detail::CollectOrDisjunctViews;
using optimizer_detail::ExprHasParam;
using optimizer_detail::ExprHasSubquery;
using optimizer_detail::ExprHasVolatile;
using optimizer_detail::FlipComparisonOp;

// -----------------------------------------------------------------------------
// Rewrite 5: 3VL `CHECK`-Constraint Contradiction Pruning
// -----------------------------------------------------------------------------
//
// In SQL 3VL, a row satisfies `CHECK (E)` iff `E` evaluates to `TRUE` OR
// `UNKNOWN` (`NULL`); a row is rejected ONLY when `E` evaluates to `FALSE`.
// Consequently, a base-table scan `LogicalFilter(..., LogicalGet(tbl))` may be
// folded to empty `LogicalValues` ONLY when:
//   1. `tbl->min_compatible_read_ts <= ctx.snapshot_read_ts` (so older
//      `REPEATABLE READ` snapshots still hit `PhysicalSeqScan` and raise
//      `40001 SERIALIZATION_FAILURE` on row-layout-rewritten tables).
//   2. Only conjuncts in the left-to-right **safe prefix** (before any
//      `MayRaiseRuntimeError`, `VOLATILE`, or `SUBQUERY` conjunct) are used,
//      preserving exact runtime error and volatile side-effect semantics.
//   3. Either the safe prefix contradicts MVCC-visible schema `NOT NULL`
//      constraints, OR some MVCC-visible (`created_commit_ts <=
//      snapshot_read_ts`), pure, param-free `CHECK` constraint is provably
//      `FALSE` (never `TRUE` and never `UNKNOWN`) under the safe prefix.

constexpr size_t kMaxGeneralOrBranchesForCheckPruning = 32;

using optimizer_detail::IsFloatNanValue;
using optimizer_detail::ValueDomain;

bool IsComparisonBinaryOp(BinaryOp op) noexcept {
  return op == BinaryOp::EQ || op == BinaryOp::NEQ || op == BinaryOp::LT ||
         op == BinaryOp::LTE || op == BinaryOp::GT || op == BinaryOp::GTE;
}

struct PairColRel {
  ColumnBinding lhs;
  ColumnBinding rhs;
  BinaryOp op;
};

// Recognizes a homogeneous `OR` chain `[col = c1, col = c2, ...]` (the exact
// AST produced by RockSQL's parser for `col IN (c1, ..., ck)`) of arbitrary
// length with zero NULL/NaN literals.
bool TryExtractHomogeneousInOr(const BoundExpr* expr, ColumnBinding* out_col,
                               std::vector<Value>* out_vals) {
  std::vector<const BoundExpr*> branches;
  CollectOrDisjunctViews(expr, &branches);
  if (branches.size() < 2) {
    return false;
  }

  ColumnBinding common_col;
  LogicalType common_type{TypeId::INVALID};
  std::vector<Value> vals;
  vals.reserve(branches.size());

  for (const BoundExpr* br : branches) {
    if (br == nullptr || br->kind != BoundExprKind::BINARY) {
      return false;
    }
    const auto& bin = static_cast<const BoundBinaryExpr&>(*br);
    if (bin.op != BinaryOp::EQ || bin.left == nullptr || bin.right == nullptr) {
      return false;
    }

    const BoundColumnRefExpr* col_ref = nullptr;
    const BoundConstantExpr* c_expr = nullptr;
    if (bin.left->kind == BoundExprKind::COLUMN_REF &&
        bin.right->kind == BoundExprKind::CONSTANT) {
      col_ref = static_cast<const BoundColumnRefExpr*>(bin.left.get());
      c_expr = static_cast<const BoundConstantExpr*>(bin.right.get());
    } else if (bin.right->kind == BoundExprKind::COLUMN_REF &&
               bin.left->kind == BoundExprKind::CONSTANT) {
      col_ref = static_cast<const BoundColumnRefExpr*>(bin.right.get());
      c_expr = static_cast<const BoundConstantExpr*>(bin.left.get());
    } else {
      return false;
    }

    if (!col_ref->binding.IsValid() || c_expr->value.IsNull() ||
        IsFloatNanValue(c_expr->value) ||
        col_ref->return_type != c_expr->value.Type()) {
      return false;
    }

    if (!common_col.IsValid()) {
      common_col = col_ref->binding;
      common_type = col_ref->return_type;
    } else if (col_ref->binding != common_col ||
               col_ref->return_type != common_type) {
      return false;
    }

    vals.push_back(c_expr->value);
  }

  *out_col = common_col;
  *out_vals = std::move(vals);
  return true;
}

struct ScanFactBase {
  ankerl::unordered_dense::map<ColumnBinding, ValueDomain> cols;
  std::vector<PairColRel> pair_rels;
  std::vector<const BoundExpr*> general_or_conjuncts;

  void IngestExpr(const BoundExpr* expr, bool record_general_or) {
    if (expr == nullptr) {
      return;
    }

    if (expr->kind == BoundExprKind::BOOL) {
      const auto& b = static_cast<const BoundBoolExpr&>(*expr);
      if (b.op == BoolOp::AND) {
        for (const auto& arg : b.args) {
          IngestExpr(arg.get(), record_general_or);
        }
        return;
      }
      if (b.op == BoolOp::OR) {
        ColumnBinding in_col;
        std::vector<Value> in_vals;
        if (TryExtractHomogeneousInOr(expr, &in_col, &in_vals)) {
          ValueDomain& dom = cols[in_col];
          dom.MarkKnownNotNull();
          dom.IntersectInSet(in_vals);
        } else if (record_general_or) {
          general_or_conjuncts.push_back(expr);
        }
        return;
      }
      if (b.op == BoolOp::NOT && b.args.size() == 1 && b.args[0] != nullptr) {
        // Normalize simple negated null tests (`NOT (x IS NULL)` -> `IS NOT NULL`).
        const BoundExpr* inner = b.args[0].get();
        if (inner->kind == BoundExprKind::NULL_TEST) {
          const auto& nt = static_cast<const BoundNullTestExpr&>(*inner);
          if (nt.arg != nullptr && nt.arg->kind == BoundExprKind::COLUMN_REF) {
            const auto& ref = static_cast<const BoundColumnRefExpr&>(*nt.arg);
            if (ref.binding.IsValid()) {
              if (nt.op == NullTestOp::IS_NULL) {
                cols[ref.binding].MarkKnownNotNull();
              } else {
                cols[ref.binding].MarkKnownNull();
              }
            }
          }
        }
        return;
      }
      return;
    }

    if (expr->kind == BoundExprKind::NULL_TEST) {
      const auto& nt = static_cast<const BoundNullTestExpr&>(*expr);
      if (nt.arg != nullptr && nt.arg->kind == BoundExprKind::COLUMN_REF) {
        const auto& ref = static_cast<const BoundColumnRefExpr&>(*nt.arg);
        if (ref.binding.IsValid()) {
          if (nt.op == NullTestOp::IS_NULL) {
            cols[ref.binding].MarkKnownNull();
          } else {
            cols[ref.binding].MarkKnownNotNull();
          }
        }
      }
      return;
    }

    if (expr->kind == BoundExprKind::BINARY) {
      const auto& bin = static_cast<const BoundBinaryExpr&>(*expr);
      if (!IsComparisonBinaryOp(bin.op) || bin.left == nullptr ||
          bin.right == nullptr) {
        return;
      }

      // Column vs Constant (or Constant vs Column).
      const BoundColumnRefExpr* col_ref = nullptr;
      const BoundConstantExpr* c_expr = nullptr;
      BinaryOp norm_op = bin.op;

      if (bin.left->kind == BoundExprKind::COLUMN_REF &&
          bin.right->kind == BoundExprKind::CONSTANT) {
        col_ref = static_cast<const BoundColumnRefExpr*>(bin.left.get());
        c_expr = static_cast<const BoundConstantExpr*>(bin.right.get());
      } else if (bin.right->kind == BoundExprKind::COLUMN_REF &&
                 bin.left->kind == BoundExprKind::CONSTANT) {
        col_ref = static_cast<const BoundColumnRefExpr*>(bin.right.get());
        c_expr = static_cast<const BoundConstantExpr*>(bin.left.get());
        norm_op = FlipComparisonOp(bin.op);
      }

      if (col_ref != nullptr && c_expr != nullptr) {
        if (!col_ref->binding.IsValid() || c_expr->value.IsNull() ||
            IsFloatNanValue(c_expr->value) ||
            col_ref->return_type != c_expr->value.Type()) {
          return;
        }
        ValueDomain& dom = cols[col_ref->binding];
        dom.MarkKnownNotNull();
        switch (norm_op) {
          case BinaryOp::EQ:
            dom.AddEqual(c_expr->value, /*tighten_bounds=*/true);
            break;
          case BinaryOp::NEQ:
            dom.AddNotEqual(c_expr->value);
            break;
          case BinaryOp::GT:
            dom.TightenLower(c_expr->value, /*inclusive=*/false);
            break;
          case BinaryOp::GTE:
            dom.TightenLower(c_expr->value, /*inclusive=*/true);
            break;
          case BinaryOp::LT:
            dom.TightenUpper(c_expr->value, /*inclusive=*/false);
            break;
          case BinaryOp::LTE:
            dom.TightenUpper(c_expr->value, /*inclusive=*/true);
            break;
          default:
            break;
        }
        return;
      }

      // Column vs Column (exact same type).
      if (bin.left->kind == BoundExprKind::COLUMN_REF &&
          bin.right->kind == BoundExprKind::COLUMN_REF) {
        const auto& lref = static_cast<const BoundColumnRefExpr&>(*bin.left);
        const auto& rref = static_cast<const BoundColumnRefExpr&>(*bin.right);
        if (lref.binding.IsValid() && rref.binding.IsValid() &&
            lref.return_type == rref.return_type) {
          cols[lref.binding].MarkKnownNotNull();
          cols[rref.binding].MarkKnownNotNull();
          pair_rels.push_back(PairColRel{lref.binding, rref.binding, bin.op});
          pair_rels.push_back(
              PairColRel{rref.binding, lref.binding, FlipComparisonOp(bin.op)});
        }
        return;
      }

      // Any other strict comparison on a direct column ref (e.g. `col = $1`)
      // still guarantees the column is non-NULL for rows passing the filter.
      if (bin.left->kind == BoundExprKind::COLUMN_REF) {
        const auto& ref = static_cast<const BoundColumnRefExpr&>(*bin.left);
        if (ref.binding.IsValid()) {
          cols[ref.binding].MarkKnownNotNull();
        }
      }
      if (bin.right->kind == BoundExprKind::COLUMN_REF) {
        const auto& ref = static_cast<const BoundColumnRefExpr&>(*bin.right);
        if (ref.binding.IsValid()) {
          cols[ref.binding].MarkKnownNotNull();
        }
      }
    }
  }

  [[nodiscard]] const ValueDomain* FindCol(ColumnBinding b) const noexcept {
    const auto it = cols.find(b);
    return (it == cols.end()) ? nullptr : &it->second;
  }

  [[nodiscard]] bool IsContradicted() const noexcept {
    for (const auto& [b, dom] : cols) {
      if (dom.IsContradicted()) {
        return true;
      }
    }
    return false;
  }
};

// Forward declarations for mutually recursive 3VL refutation predicates.
bool IsGuaranteedTrue(const BoundExpr& expr,
                      const ScanFactBase& facts) noexcept;
bool IsGuaranteedFalse(const BoundExpr& expr,
                       const ScanFactBase& facts) noexcept;

// Checks whether a direct relation `fact_op` (`a fact_op b`) proves `chk_op`
// (`a chk_op b`) is strictly FALSE (both operands non-NULL).
bool PairRelRefutes(BinaryOp fact_op, BinaryOp chk_op) noexcept {
  switch (chk_op) {
    case BinaryOp::LT:
      return fact_op == BinaryOp::EQ || fact_op == BinaryOp::GT ||
             fact_op == BinaryOp::GTE;
    case BinaryOp::LTE:
      return fact_op == BinaryOp::GT;
    case BinaryOp::GT:
      return fact_op == BinaryOp::EQ || fact_op == BinaryOp::LT ||
             fact_op == BinaryOp::LTE;
    case BinaryOp::GTE:
      return fact_op == BinaryOp::LT;
    case BinaryOp::EQ:
      return fact_op == BinaryOp::NEQ || fact_op == BinaryOp::LT ||
             fact_op == BinaryOp::GT;
    case BinaryOp::NEQ:
      return fact_op == BinaryOp::EQ;
    default:
      return false;
  }
}

bool PairRelImplies(BinaryOp fact_op, BinaryOp chk_op) noexcept {
  switch (chk_op) {
    case BinaryOp::EQ:
      return fact_op == BinaryOp::EQ;
    case BinaryOp::NEQ:
      return fact_op == BinaryOp::NEQ || fact_op == BinaryOp::LT ||
             fact_op == BinaryOp::GT;
    case BinaryOp::LT:
      return fact_op == BinaryOp::LT;
    case BinaryOp::LTE:
      return fact_op == BinaryOp::LT || fact_op == BinaryOp::LTE ||
             fact_op == BinaryOp::EQ;
    case BinaryOp::GT:
      return fact_op == BinaryOp::GT;
    case BinaryOp::GTE:
      return fact_op == BinaryOp::GT || fact_op == BinaryOp::GTE ||
             fact_op == BinaryOp::EQ;
    default:
      return false;
  }
}

bool IsGuaranteedFalse(const BoundExpr& expr,
                       const ScanFactBase& facts) noexcept {
  switch (expr.kind) {
    case BoundExprKind::CONSTANT: {
      const auto& c = static_cast<const BoundConstantExpr&>(expr);
      return !c.value.IsNull() && c.value.Type().id == TypeId::BOOLEAN &&
             !c.value.GetBool();
    }

    case BoundExprKind::BOOL: {
      const auto& b = static_cast<const BoundBoolExpr&>(expr);
      if (b.op == BoolOp::AND) {
        // SQL 3VL: `FALSE AND anything == FALSE`.
        for (const auto& arg : b.args) {
          if (arg != nullptr && IsGuaranteedFalse(*arg, facts)) {
            return true;
          }
        }
        return false;
      }
      if (b.op == BoolOp::OR) {
        // SQL 3VL: `OR` is `FALSE` iff EVERY disjunct is provably `FALSE`.
        if (b.args.empty()) {
          return false;
        }
        for (const auto& arg : b.args) {
          if (arg == nullptr || !IsGuaranteedFalse(*arg, facts)) {
            return false;
          }
        }
        return true;
      }
      if (b.op == BoolOp::NOT) {
        return b.args.size() == 1 && b.args[0] != nullptr &&
               IsGuaranteedTrue(*b.args[0], facts);
      }
      return false;
    }

    case BoundExprKind::NULL_TEST: {
      const auto& nt = static_cast<const BoundNullTestExpr&>(expr);
      if (nt.arg == nullptr || nt.arg->kind != BoundExprKind::COLUMN_REF) {
        return false;
      }
      const ValueDomain* cf = facts.FindCol(
          static_cast<const BoundColumnRefExpr&>(*nt.arg).binding);
      if (cf == nullptr) {
        return false;
      }
      return (nt.op == NullTestOp::IS_NOT_NULL) ? cf->is_known_null()
                                                : cf->is_known_not_null();
    }

    case BoundExprKind::BINARY: {
      const auto& bin = static_cast<const BoundBinaryExpr&>(expr);
      if (!IsComparisonBinaryOp(bin.op) || bin.left == nullptr ||
          bin.right == nullptr) {
        return false;
      }

      // Column op Constant (or flipped).
      const BoundColumnRefExpr* col_ref = nullptr;
      const BoundConstantExpr* c_expr = nullptr;
      BinaryOp norm_op = bin.op;

      if (bin.left->kind == BoundExprKind::COLUMN_REF &&
          bin.right->kind == BoundExprKind::CONSTANT) {
        col_ref = static_cast<const BoundColumnRefExpr*>(bin.left.get());
        c_expr = static_cast<const BoundConstantExpr*>(bin.right.get());
      } else if (bin.right->kind == BoundExprKind::COLUMN_REF &&
                 bin.left->kind == BoundExprKind::CONSTANT) {
        col_ref = static_cast<const BoundColumnRefExpr*>(bin.right.get());
        c_expr = static_cast<const BoundConstantExpr*>(bin.left.get());
        norm_op = FlipComparisonOp(bin.op);
      }

      if (col_ref != nullptr && c_expr != nullptr) {
        if (c_expr->value.IsNull() || IsFloatNanValue(c_expr->value) ||
            col_ref->return_type != c_expr->value.Type()) {
          return false;
        }
        const ValueDomain* cf = facts.FindCol(col_ref->binding);
        if (cf == nullptr || !cf->is_known_not_null()) {
          // Nullable column could evaluate to `UNKNOWN`, which passes CHECK!
          return false;
        }
        return cf->RefutesComparison(norm_op, c_expr->value);
      }

      // Cross-column comparison (`a < b`, `a <= b`, `a = b`, `a != b`, ...).
      if (bin.left->kind == BoundExprKind::COLUMN_REF &&
          bin.right->kind == BoundExprKind::COLUMN_REF) {
        const auto& lref = static_cast<const BoundColumnRefExpr&>(*bin.left);
        const auto& rref = static_cast<const BoundColumnRefExpr&>(*bin.right);
        if (lref.return_type != rref.return_type) {
          return false;
        }
        const ValueDomain* lf = facts.FindCol(lref.binding);
        const ValueDomain* rf = facts.FindCol(rref.binding);
        if (lf == nullptr || rf == nullptr || !lf->is_known_not_null() ||
            !rf->is_known_not_null()) {
          return false;
        }

        // Direct pair facts.
        for (const PairColRel& pr : facts.pair_rels) {
          if (pr.lhs == lref.binding && pr.rhs == rref.binding &&
              PairRelRefutes(pr.op, bin.op)) {
            return true;
          }
        }

        // Cross-column interval bounds (e.g. `a >= 10` and `b <= 5` refutes
        // `a < b`, `a <= b`, and `a = b`).
        if (lf->lower().has_value() && rf->upper().has_value()) {
          const int cmp =
              CompareNonNullPgValues(lf->lower()->value, rf->upper()->value);
          const bool strict_gt =
              cmp > 0 || (cmp == 0 &&
                          (!lf->lower()->inclusive || !rf->upper()->inclusive));
          if (bin.op == BinaryOp::LT && cmp >= 0) {
            return true;
          }
          if ((bin.op == BinaryOp::LTE || bin.op == BinaryOp::EQ) &&
              strict_gt) {
            return true;
          }
        }
        if (lf->upper().has_value() && rf->lower().has_value()) {
          const int cmp =
              CompareNonNullPgValues(lf->upper()->value, rf->lower()->value);
          const bool strict_lt =
              cmp < 0 || (cmp == 0 &&
                          (!lf->upper()->inclusive || !rf->lower()->inclusive));
          if (bin.op == BinaryOp::GT && cmp <= 0) {
            return true;
          }
          if ((bin.op == BinaryOp::GTE || bin.op == BinaryOp::EQ) &&
              strict_lt) {
            return true;
          }
        }
      }
      return false;
    }

    default:
      return false;
  }
}

bool IsGuaranteedTrue(const BoundExpr& expr,
                      const ScanFactBase& facts) noexcept {
  switch (expr.kind) {
    case BoundExprKind::CONSTANT: {
      const auto& c = static_cast<const BoundConstantExpr&>(expr);
      return !c.value.IsNull() && c.value.Type().id == TypeId::BOOLEAN &&
             c.value.GetBool();
    }

    case BoundExprKind::BOOL: {
      const auto& b = static_cast<const BoundBoolExpr&>(expr);
      if (b.op == BoolOp::AND) {
        if (b.args.empty()) {
          return false;
        }
        for (const auto& arg : b.args) {
          if (arg == nullptr || !IsGuaranteedTrue(*arg, facts)) {
            return false;
          }
        }
        return true;
      }
      if (b.op == BoolOp::OR) {
        for (const auto& arg : b.args) {
          if (arg != nullptr && IsGuaranteedTrue(*arg, facts)) {
            return true;
          }
        }
        return false;
      }
      if (b.op == BoolOp::NOT) {
        return b.args.size() == 1 && b.args[0] != nullptr &&
               IsGuaranteedFalse(*b.args[0], facts);
      }
      return false;
    }

    case BoundExprKind::NULL_TEST: {
      const auto& nt = static_cast<const BoundNullTestExpr&>(expr);
      if (nt.arg == nullptr || nt.arg->kind != BoundExprKind::COLUMN_REF) {
        return false;
      }
      const ValueDomain* cf = facts.FindCol(
          static_cast<const BoundColumnRefExpr&>(*nt.arg).binding);
      if (cf == nullptr) {
        return false;
      }
      return (nt.op == NullTestOp::IS_NULL) ? cf->is_known_null()
                                            : cf->is_known_not_null();
    }

    case BoundExprKind::BINARY: {
      const auto& bin = static_cast<const BoundBinaryExpr&>(expr);
      if (!IsComparisonBinaryOp(bin.op) || bin.left == nullptr ||
          bin.right == nullptr) {
        return false;
      }

      const BoundColumnRefExpr* col_ref = nullptr;
      const BoundConstantExpr* c_expr = nullptr;
      BinaryOp norm_op = bin.op;

      if (bin.left->kind == BoundExprKind::COLUMN_REF &&
          bin.right->kind == BoundExprKind::CONSTANT) {
        col_ref = static_cast<const BoundColumnRefExpr*>(bin.left.get());
        c_expr = static_cast<const BoundConstantExpr*>(bin.right.get());
      } else if (bin.right->kind == BoundExprKind::COLUMN_REF &&
                 bin.left->kind == BoundExprKind::CONSTANT) {
        col_ref = static_cast<const BoundColumnRefExpr*>(bin.right.get());
        c_expr = static_cast<const BoundConstantExpr*>(bin.left.get());
        norm_op = FlipComparisonOp(bin.op);
      }

      if (col_ref != nullptr && c_expr != nullptr) {
        if (c_expr->value.IsNull() || IsFloatNanValue(c_expr->value) ||
            col_ref->return_type != c_expr->value.Type()) {
          return false;
        }
        const ValueDomain* cf = facts.FindCol(col_ref->binding);
        if (cf == nullptr || !cf->is_known_not_null()) {
          return false;
        }
        return cf->ImpliesComparison(norm_op, c_expr->value);
      }

      if (bin.left->kind == BoundExprKind::COLUMN_REF &&
          bin.right->kind == BoundExprKind::COLUMN_REF) {
        const auto& lref = static_cast<const BoundColumnRefExpr&>(*bin.left);
        const auto& rref = static_cast<const BoundColumnRefExpr&>(*bin.right);
        if (lref.return_type != rref.return_type) {
          return false;
        }
        const ValueDomain* lf = facts.FindCol(lref.binding);
        const ValueDomain* rf = facts.FindCol(rref.binding);
        if (lf == nullptr || rf == nullptr || !lf->is_known_not_null() ||
            !rf->is_known_not_null()) {
          return false;
        }
        for (const PairColRel& pr : facts.pair_rels) {
          if (pr.lhs == lref.binding && pr.rhs == rref.binding &&
              PairRelImplies(pr.op, bin.op)) {
            return true;
          }
        }
      }
      return false;
    }

    default:
      return false;
  }
}

bool FactsContradictAnyCheck(
    const ScanFactBase& facts,
    const std::vector<const BoundExpr*>& eligible_checks) noexcept {
  if (facts.IsContradicted()) {
    return true;
  }
  for (const BoundExpr* chk_expr : eligible_checks) {
    if (chk_expr != nullptr && IsGuaranteedFalse(*chk_expr, facts)) {
      return true;
    }
  }
  return false;
}

}  // namespace

// -----------------------------------------------------------------------------
// Rewrite 5 Entry Point: `TryPruneFilterOverGetByCheckConstraints`
// -----------------------------------------------------------------------------

std::unique_ptr<LogicalPlanNode> TryPruneFilterOverGetByCheckConstraints(
    std::unique_ptr<LogicalPlanNode> node, const OptimizerContext& ctx) {
  if (node == nullptr || node->kind != LogicalPlanKind::FILTER) {
    return node;
  }

  // Walk down consecutive `LogicalFilter` nodes to locate a direct leaf
  // `LogicalGet`, collecting predicates in execution order (innermost first,
  // outermost last).
  std::vector<const LogicalFilter*> filter_chain;
  const LogicalPlanNode* cur = node.get();
  while (cur != nullptr && cur->kind == LogicalPlanKind::FILTER) {
    const auto* f = static_cast<const LogicalFilter*>(cur);
    filter_chain.push_back(f);
    cur = f->children.empty() ? nullptr : f->children[0].get();
  }
  if (cur == nullptr || cur->kind != LogicalPlanKind::GET) {
    return node;
  }

  const auto& get = static_cast<const LogicalGet&>(*cur);
  if (get.table == nullptr ||
      get.table->min_compatible_read_ts > ctx.snapshot_read_ts) {
    return node;
  }

  // Collect MVCC-visible, pure, subquery-free, param-free CHECK expressions.
  std::vector<const BoundExpr*> eligible_checks;
  eligible_checks.reserve(get.check_constraints.size());
  for (const BoundCheckConstraint& chk : get.check_constraints) {
    if (chk.created_commit_ts <= ctx.snapshot_read_ts && chk.expr != nullptr &&
        !ExprHasVolatile(chk.expr.get()) && !ExprHasSubquery(chk.expr.get()) &&
        !ExprHasParam(chk.expr.get())) {
      eligible_checks.push_back(chk.expr.get());
    }
  }

  // Seed `ScanFactBase` with MVCC-visible schema `NOT NULL` columns.
  ScanFactBase facts;
  for (uint32_t col_idx : get.projected_col_indices) {
    if (col_idx < get.table->columns.size()) {
      const ColumnDef& col = get.table->columns[col_idx];
      if (!col.nullable && col.not_null_commit_ts <= ctx.snapshot_read_ts) {
        facts.cols[ColumnBinding{get.table_index, col_idx}].MarkKnownNotNull();
      }
    }
  }

  // Ingest ONLY the left-to-right **safe prefix** of filter conjuncts (in
  // execution order, innermost filter first) until the FIRST potentially
  // faulting, volatile, or subquery conjunct.
  bool stop_at_unsafe = false;
  for (auto it = filter_chain.rbegin();
       it != filter_chain.rend() && !stop_at_unsafe; ++it) {
    std::vector<const BoundExpr*> conjs;
    CollectAndConjunctViews((*it)->predicate.get(), &conjs);
    for (const BoundExpr* conj : conjs) {
      if (conj == nullptr) {
        continue;
      }
      if (!ExprIsPureAndFaultFree(conj)) {
        stop_at_unsafe = true;
        break;
      }
      facts.IngestExpr(conj, /*record_general_or=*/true);
    }
  }

  bool refuted = FactsContradictAnyCheck(facts, eligible_checks);

  // If the conjunction alone did not refute, test general `OR` disjuncts in
  // the safe prefix (`m <= 32`): if EVERY disjunct is refuted, the scan is
  // provably empty!
  if (!refuted) {
    for (const BoundExpr* or_expr : facts.general_or_conjuncts) {
      std::vector<const BoundExpr*> branches;
      CollectOrDisjunctViews(or_expr, &branches);
      if (branches.empty() ||
          branches.size() > kMaxGeneralOrBranchesForCheckPruning) {
        continue;
      }

      bool all_branches_refuted = true;
      for (const BoundExpr* br : branches) {
        ScanFactBase branch_facts = facts;
        branch_facts.general_or_conjuncts.clear();
        branch_facts.IngestExpr(br, /*record_general_or=*/false);
        if (!FactsContradictAnyCheck(branch_facts, eligible_checks)) {
          all_branches_refuted = false;
          break;
        }
      }
      if (all_branches_refuted) {
        refuted = true;
        break;
      }
    }
  }

  if (!refuted) {
    return node;
  }

  // Fold the provably unsatisfiable scan to an empty `LogicalValues` preserving
  // exact `(schema, bindings)` for parent joins, aggregates, and DML sinks.
  return std::make_unique<LogicalValues>(
      node->schema, std::vector<std::vector<std::unique_ptr<BoundExpr>>>{},
      AllocateTableIndex(), node->bindings);
}

}  // namespace rocksql::constraint_rewrites_detail
