// =============================================================================
// optimizer/physical/index_selection.cpp — Stats-Aware Access-Path Costing & Selection
// =============================================================================
//
// Implements read-only filter & ordered index candidate evaluation
// (`EvaluateFilterIndexCandidates`, `BuildIndexCandidateForOrder`) consumed by
// `PhysicalOptimizer` and `join_order.cpp`, plus covering-index helpers
// (`AreColumnsCoveredBySecondaryIndex`, `ComputeIsCovering`):
//
//   - Extracts single-column `=`, `<`, `<=`, `>`, `>=` predicates against
//     non-NULL typed constants over `LogicalGet` outputs (`col <op> const` or
//     flipped `const <op> col`).
//   - Evaluates Primary Key and every secondary/unique index candidate by
//     greedily matching leading equality key columns (`eq_prefix_values`), then
//     tightening optional `[range_low, range_high]` bounds on the next key
//     column.
//   - When `TableStats` are present in `Catalog`, compares candidates (and
//     `SeqScan` cutoff) using `CostModel::EstimateAndConjunctsSelectivity` and
//     `CostModel::EstimateIndexScanCost`, while always preferring single-row
//     PK point lookups (`est_rows <= 1`). Without stats, falls back
//     deterministically to RBO priority rules.
//   - Tracks `parent_needed_positions` top-down so covering-index detection
//     (`no_extra_lookup`) sees only columns actually needed above the scan plus
//     any unconsumed residual filter columns.
// =============================================================================

#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_internal.hpp"
#include "optimizer/physical/index_selection_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/binder.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "binder/expr_canonicalizer.hpp"
#include "binder/predicate_implication.hpp"
#include "common/base/text_utils.hpp"
#include "function/scalar_function.hpp"
#include "optimizer/analysis/expr_properties.hpp"
#include "optimizer/analysis/value_domain.hpp"
#include "optimizer/cbo/cost_model.hpp"
#include "optimizer/cbo/selectivity_estimator.hpp"
#include "storage/key_codec.hpp"

namespace rocksql {

// =============================================================================
// Shared Secondary-Index Covering Helpers
// =============================================================================

namespace optimizer_detail {

bool AreColumnsCoveredBySecondaryIndex(
    const TableCatalogEntry& table, const IndexCatalogEntry& index,
    const std::vector<uint32_t>& table_col_indices) {
  ankerl::unordered_dense::set<uint32_t> covered_cols;
  covered_cols.reserve(index.key_columns.size() + table.pk_col_indices.size());

  for (const IndexColumnDef& kc : index.key_columns) {
    if (!kc.is_expression) {
      covered_cols.insert(kc.col_idx);
    }
  }
  for (uint32_t pk_col : table.pk_col_indices) {
    covered_cols.insert(pk_col);
  }

  for (uint32_t col_idx : table_col_indices) {
    // Virtual `__part_table_id` column is synthesized directly from
    // `table.table_id` without touching row storage, so it never disqualifies
    // a covering index scan.
    if (col_idx == kPartitionTableIdColIdx) {
      continue;
    }
    if (!covered_cols.contains(col_idx)) {
      return false;
    }
    // `KeyCodec` collapses semantically equivalent `INTERVAL` (`1 mon` vs
    // `30 days`) and `JSONB` numeric display scale (`1.0` vs `1`) to canonical
    // MemComparable sort keys, so queries projecting those columns must always
    // fetch exact `RowCodec` values from the base table.
    if (col_idx < table.columns.size()) {
      const TypeId tid = table.columns[col_idx].type.id;
      if (tid == TypeId::INTERVAL || tid == TypeId::JSONB) {
        return false;
      }
    }
  }
  return true;
}

bool ComputeIsCovering(const TableCatalogEntry& table,
                       const IndexScanSpec& spec,
                       const std::vector<uint32_t>& projected_col_indices) {
  if (!spec.index.has_value()) {
    return false;
  }
  return AreColumnsCoveredBySecondaryIndex(table, *spec.index,
                                           projected_col_indices);
}

}  // namespace optimizer_detail

// =============================================================================
// Predicate Extraction, Candidate Scoring & Access-Path Evaluation
// =============================================================================

namespace {

using index_selection_detail::ExtractedPredicate;
using index_selection_detail::TryExtractColPredicate;
using index_selection_detail::TryExtractKeyPredicate;
using optimizer_detail::FlipComparisonOp;
using optimizer_detail::IsHiddenRowIdColumn;

// Resolved key-element target for one position in an index definition: either a
// plain base-table column index or a canonicalized bound expression key.
struct IndexKeyTarget {
  bool is_expression = false;
  uint32_t col_idx = 0;
  std::unique_ptr<BoundExpr> canonical_expr;
};

// Returns true iff `expr` is a deterministic, single-table expression
// referencing at least one non-`_rowid` user column of `get` (and zero outer,
// volatile, subquery, aggregate, or window constructs).
bool IsIndexableSingleTableKeyExpr(const BoundExpr& expr,
                                   const LogicalGet& get) noexcept {
  if (get.table == nullptr || expr.return_type.id == TypeId::SQL_NULL ||
      expr.return_type.id == TypeId::INVALID) {
    return false;
  }
  const uint32_t props = optimizer_detail::ComputeExprProperties(&expr);
  if (optimizer_detail::HasAnyExprProp(
          props, optimizer_detail::kExprPropVolatile |
                     optimizer_detail::kExprPropSubquery |
                     optimizer_detail::kExprPropOuterRef |
                     optimizer_detail::kExprPropAggregate |
                     optimizer_detail::kExprPropWindow)) {
    return false;
  }
  bool saw_col = false;
  bool valid = true;
  VisitBoundExpr(expr, [&](const BoundExpr& node) -> VisitControl {
    if (node.kind == BoundExprKind::COLUMN_REF) {
      const auto& ref = static_cast<const BoundColumnRefExpr&>(node);
      if (!ref.binding.IsValid() ||
          ref.binding.table_index != get.table_index ||
          ref.binding.column_index >= get.table->columns.size() ||
          IsHiddenRowIdColumn(*get.table, ref.binding.column_index)) {
        valid = false;
        return VisitControl::STOP;
      }
      saw_col = true;
    } else if (node.kind == BoundExprKind::PARAM) {
      valid = false;
      return VisitControl::STOP;
    }
    return VisitControl::CONTINUE;
  });
  return valid && saw_col;
}

// Binds and canonicalizes an index's key targets and (when `idx.HasPredicate()`
// is true) verifies `PredicateImplies(canon_conjuncts, idx_pred)`. Returns
// `std::nullopt` when the partial predicate is NOT implied or binding fails.
// When `out_canon_pred != nullptr`, receives the canonicalized partial
// predicate so callers can eliminate query conjuncts implied by the index.
std::optional<std::vector<IndexKeyTarget>> PrepareSecondaryIndexTargets(
    const TableCatalogEntry& table, uint64_t table_index,
    const IndexCatalogEntry& idx,
    std::span<const BoundExpr* const> canon_filter_conjuncts,
    const CatalogView& catalog,
    std::unique_ptr<BoundExpr>* out_canon_pred = nullptr) {
  if (idx.key_columns.empty()) {
    return std::nullopt;
  }
  std::unique_ptr<BoundExpr> canon_pred;
  if (idx.HasPredicate()) {
    if (canon_filter_conjuncts.empty() || !catalog) {
      return std::nullopt;
    }
    auto pred_res = Binder::BindTableIndexExprSql(
        table, table_index, *idx.predicate_sql, catalog,
        /*require_boolean=*/true);
    if (!pred_res.ok()) {
      return std::nullopt;
    }
    canon_pred = CanonicalizeExprForIndexMatch(*pred_res.value());
    if (!PredicateImplies(canon_filter_conjuncts, *canon_pred)) {
      return std::nullopt;
    }
  }

  std::vector<IndexKeyTarget> targets;
  targets.reserve(idx.key_columns.size());
  for (const IndexColumnDef& kc : idx.key_columns) {
    if (!kc.is_expression) {
      targets.push_back(IndexKeyTarget{false, kc.col_idx, nullptr});
      continue;
    }
    if (!catalog) {
      return std::nullopt;
    }
    auto key_res = Binder::BindTableIndexExprSql(
        table, table_index, kc.expr_sql, catalog, /*require_boolean=*/false);
    if (!key_res.ok()) {
      return std::nullopt;
    }
    std::unique_ptr<BoundExpr> canon_key =
        CanonicalizeExprForIndexMatch(*key_res.value());
    targets.push_back(IndexKeyTarget{true, 0, std::move(canon_key)});
  }
  if (out_canon_pred != nullptr) {
    *out_canon_pred = std::move(canon_pred);
  }
  return targets;
}

// Marks top-level filter conjuncts that are redundant given a partial index's
// guaranteed `WHERE` predicate (`idx_pred => conjunct_i`) as consumed, provided
// the conjunct cannot raise a runtime error when omitted.
void ConsumeConjunctsImpliedByPartialIndex(
    const BoundExpr* canon_index_pred,
    const std::vector<std::unique_ptr<BoundExpr>>& conjuncts,
    const std::vector<const BoundExpr*>& canon_conjunct_ptrs,
    std::vector<bool>* consumed) {
  if (canon_index_pred == nullptr || consumed == nullptr) {
    return;
  }
  const BoundExpr* pred_arr[1] = {canon_index_pred};
  const std::span<const BoundExpr* const> pred_span(pred_arr, 1);
  const size_t n =
      std::min({conjuncts.size(), canon_conjunct_ptrs.size(), consumed->size()});
  for (size_t i = 0; i < n; ++i) {
    if ((*consumed)[i] || conjuncts[i] == nullptr ||
        canon_conjunct_ptrs[i] == nullptr) {
      continue;
    }
    if (optimizer_detail::MayRaiseRuntimeError(conjuncts[i].get())) {
      continue;
    }
    if (PredicateImplies(pred_span, *canon_conjunct_ptrs[i])) {
      (*consumed)[i] = true;
    }
  }
}

std::vector<IndexKeyTarget> MakePlainKeyTargets(
    const std::vector<uint32_t>& key_cols) {
  std::vector<IndexKeyTarget> out;
  out.reserve(key_cols.size());
  for (uint32_t c : key_cols) {
    out.push_back(IndexKeyTarget{false, c, nullptr});
  }
  return out;
}

bool ExtractedPredicateMatchesTarget(const ExtractedPredicate& pred,
                                     const IndexKeyTarget& target) noexcept {
  if (!target.is_expression) {
    return pred.canonical_lhs == nullptr &&
           pred.table_col_idx == target.col_idx;
  }
  return pred.canonical_lhs != nullptr && target.canonical_expr != nullptr &&
         BoundExprEquals(*pred.canonical_lhs, *target.canonical_expr);
}

// Returns true iff `expr` is invariant across every row of the scanned table
// and can therefore be evaluated once at `PhysicalIndexScan` startup:
//   - Rejects local `COLUMN_REF` (row-dependent on the scanned relation).
//   - Rejects `AGGREGATE` (illegal in scan predicates).
//   - Rejects `VOLATILE` scalar functions (e.g. `pg_backend_pid()`, future
//     `random()`), which must be evaluated per row in a residual filter.
//   - Rejects correlated or non-scalar `SUBQUERY` nodes (`EXISTS`/`IN`/`ARRAY`,
//     or subqueries depending on local/outer columns that are not cached once).
//   - Accepts constants, parameters (`$n`), `OUTER_COLUMN_REF` (invariant
//     within each correlated inner invocation), immutable/catalog-dependent
//     scalar expressions, and uncorrelated scalar subqueries.
bool IsScanInvariantIndexBound(const BoundExpr& expr) noexcept {
  bool invariant = true;
  VisitBoundExpr(expr, [&invariant](const BoundExpr& node) -> VisitControl {
    switch (node.kind) {
      case BoundExprKind::COLUMN_REF:
      case BoundExprKind::AGGREGATE:
      case BoundExprKind::GROUPING_FUNC:
      case BoundExprKind::GAPFILL_FUNC:
      case BoundExprKind::WINDOW:
        invariant = false;
        return VisitControl::STOP;

      case BoundExprKind::SCALAR_FUNC: {
        const auto& sf = static_cast<const BoundScalarFuncExpr&>(node);
        if (sf.func == nullptr ||
            sf.func->volatility == FunctionVolatility::VOLATILE) {
          invariant = false;
          return VisitControl::STOP;
        }
        return VisitControl::CONTINUE;
      }

      case BoundExprKind::SUBQUERY: {
        const auto& sub = static_cast<const BoundSubqueryExpr&>(node);
        if (sub.sub_kind != SubqueryKind::SCALAR || sub.is_correlated ||
            !sub.outer_col_bindings.empty()) {
          invariant = false;
          return VisitControl::STOP;
        }
        return VisitControl::SKIP_CHILDREN;
      }

      case BoundExprKind::CONSTANT:
      case BoundExprKind::PARAM:
      case BoundExprKind::OUTER_COLUMN_REF:
      case BoundExprKind::UNARY:
      case BoundExprKind::BINARY:
      case BoundExprKind::BOOL:
      case BoundExprKind::NULL_TEST:
      case BoundExprKind::CAST:
      case BoundExprKind::CASE:
      case BoundExprKind::COALESCE:
      case BoundExprKind::JSON_EXPR:
        return VisitControl::CONTINUE;
    }

    invariant = false;
    return VisitControl::STOP;
  });
  return invariant;
}

bool AreBoundExprsEquivalentForIndex(const BoundExpr& a,
                                     const BoundExpr& b) noexcept {
  if (a.kind == BoundExprKind::CONSTANT && b.kind == BoundExprKind::CONSTANT) {
    const Value& va = static_cast<const BoundConstantExpr&>(a).value;
    const Value& vb = static_cast<const BoundConstantExpr&>(b).value;
    if (va.IsNull() || vb.IsNull() || va.Type() != vb.Type()) {
      return false;
    }
    return CompareNonNullPgValues(va, vb) == 0;
  }
  return BoundExprEquals(a, b);
}

// Safety caps on compile-time `OR` / `IN` multi-range expansion so massive
// lists fall back gracefully to `SeqScan` rather than blowing up plan size.
using optimizer_detail::kMaxIndexOrBranches;
constexpr size_t kMaxIndexCrossProductBranches = 64;

// Normalized indexable constraint extracted from one conjunct over `LogicalGet`:
//   - Standard comparison (`is_prefix_like == false`): `col <op> bound_expr`
//     where `op` is one of `=`, `<`, `<=`, `>`, `>=` (also produced for
//     wildcard-free `col LIKE 'abc'` exact equalities).
//   - Prefix `LIKE` range (`is_prefix_like == true`): `col >= bound_expr`
//     (inclusive) and optional `col < like_upper_expr` (exclusive). When
//     `exact_consumable == false` (e.g. `LIKE 'abc_d'`, `LIKE 'abc%xyz'`, or
//     truncated trailing UTF-8), the range serves as a sound superset while
//     retaining the original `LIKE` conjunct in the residual `LogicalFilter`.

}  // namespace

namespace index_selection_detail {

std::optional<ExtractedPredicate> TryExtractColPredicate(
    const BoundExpr& expr, const LogicalGet& get) {
  if (expr.kind != BoundExprKind::BINARY || get.table == nullptr) {
    return std::nullopt;
  }

  const auto& bin = static_cast<const BoundBinaryExpr&>(expr);
  if (bin.left == nullptr || bin.right == nullptr) {
    return std::nullopt;
  }

  // Case 1: Case-sensitive constant prefix `LIKE` (`col LIKE 'abc%'`).
  // Never extract `ILIKE` (case-insensitive cannot map to binary UTF-8 range).
  if (bin.op == BinaryOp::LIKE) {
    if (bin.left->kind != BoundExprKind::COLUMN_REF ||
        bin.right->kind != BoundExprKind::CONSTANT) {
      return std::nullopt;
    }

    const auto& col_ref = static_cast<const BoundColumnRefExpr&>(*bin.left);
    const auto& pat_const = static_cast<const BoundConstantExpr&>(*bin.right);
    if (pat_const.value.IsNull() || col_ref.return_type.id != TypeId::TEXT ||
        pat_const.value.Type().id != TypeId::TEXT) {
      return std::nullopt;
    }

    if (!col_ref.binding.IsValid() ||
        col_ref.binding.table_index != get.table_index) {
      return std::nullopt;
    }

    const uint32_t table_col_idx = col_ref.binding.column_index;
    if (table_col_idx >= get.table->columns.size() ||
        IsHiddenRowIdColumn(*get.table, table_col_idx) ||
        get.table->columns[table_col_idx].type.id != TypeId::TEXT) {
      return std::nullopt;
    }

    const text_utils::LikePrefixAnalysis analysis =
        text_utils::AnalyzeLikePrefix(pat_const.value.GetText());
    if (!analysis.is_indexable) {
      return std::nullopt;
    }

    ExtractedPredicate pred;
    pred.table_col_idx = table_col_idx;
    if (analysis.is_exact_equality) {
      pred.is_prefix_like = false;
      pred.op = BinaryOp::EQ;
      pred.bound_expr = std::make_unique<BoundConstantExpr>(
          Value::MakeText(analysis.literal_prefix));
      pred.exact_consumable = true;
      return pred;
    }

    pred.is_prefix_like = true;
    pred.bound_expr = std::make_unique<BoundConstantExpr>(
        Value::MakeText(analysis.literal_prefix));
    const std::string upper =
        KeyCodec::PrefixUpperBound(analysis.literal_prefix);
    if (!upper.empty()) {
      pred.like_upper_expr =
          std::make_unique<BoundConstantExpr>(Value::MakeText(upper));
    }
    pred.exact_consumable = analysis.is_exact_prefix;
    return pred;
  }

  // Case 2: Standard equality or range comparison (`=`, `<`, `<=`, `>`, `>=`).
  if (!IsRangeOrEqOp(bin.op)) {
    return std::nullopt;
  }

  const BoundColumnRefExpr* col_ref = nullptr;
  const BoundExpr* bound_expr = nullptr;
  BinaryOp norm_op = bin.op;

  if (bin.left->kind == BoundExprKind::COLUMN_REF &&
      IsScanInvariantIndexBound(*bin.right)) {
    col_ref = static_cast<const BoundColumnRefExpr*>(bin.left.get());
    bound_expr = bin.right.get();
  } else if (bin.right->kind == BoundExprKind::COLUMN_REF &&
             IsScanInvariantIndexBound(*bin.left)) {
    col_ref = static_cast<const BoundColumnRefExpr*>(bin.right.get());
    bound_expr = bin.left.get();
    norm_op = FlipComparisonOp(bin.op);
  } else {
    return std::nullopt;
  }

  if (bound_expr->return_type.id == TypeId::SQL_NULL ||
      bound_expr->return_type.id == TypeId::INVALID) {
    return std::nullopt;
  }

  // Compile-time NULL constant comparisons (`col = NULL`, `col < NULL`) never
  // match and must remain in the residual filter (or be handled by fault-safe
  // OR branch pruning) rather than creating a KeyCodec bound.
  if (bound_expr->kind == BoundExprKind::CONSTANT &&
      static_cast<const BoundConstantExpr&>(*bound_expr).value.IsNull()) {
    return std::nullopt;
  }

  if (col_ref->return_type != bound_expr->return_type) {
    return std::nullopt;
  }

  if (!col_ref->binding.IsValid() ||
      col_ref->binding.table_index != get.table_index) {
    return std::nullopt;
  }

  const uint32_t table_col_idx = col_ref->binding.column_index;
  if (table_col_idx >= get.table->columns.size() ||
      IsHiddenRowIdColumn(*get.table, table_col_idx)) {
    return std::nullopt;
  }

  if (get.table->columns[table_col_idx].type != col_ref->return_type) {
    return std::nullopt;
  }

  ExtractedPredicate pred;
  pred.table_col_idx = table_col_idx;
  pred.is_prefix_like = false;
  pred.op = norm_op;
  pred.bound_expr = bound_expr->Clone();
  pred.exact_consumable = true;
  return pred;
}

std::optional<ExtractedPredicate> TryExtractKeyPredicate(
    const BoundExpr& expr, const LogicalGet& get) {
  if (auto plain = TryExtractColPredicate(expr, get); plain.has_value()) {
    return plain;
  }

  if (expr.kind != BoundExprKind::BINARY || get.table == nullptr) {
    return std::nullopt;
  }
  const auto& bin = static_cast<const BoundBinaryExpr&>(expr);
  if (bin.left == nullptr || bin.right == nullptr) {
    return std::nullopt;
  }

  // Expression prefix `LIKE` (`lower(name) LIKE 'abc%'`).
  if (bin.op == BinaryOp::LIKE) {
    if (bin.right->kind != BoundExprKind::CONSTANT ||
        bin.left->return_type.id != TypeId::TEXT ||
        !IsIndexableSingleTableKeyExpr(*bin.left, get)) {
      return std::nullopt;
    }
    const auto& pat_const = static_cast<const BoundConstantExpr&>(*bin.right);
    if (pat_const.value.IsNull() ||
        pat_const.value.Type().id != TypeId::TEXT) {
      return std::nullopt;
    }
    const text_utils::LikePrefixAnalysis analysis =
        text_utils::AnalyzeLikePrefix(pat_const.value.GetText());
    if (!analysis.is_indexable) {
      return std::nullopt;
    }

    ExtractedPredicate pred;
    pred.table_col_idx = UINT32_MAX;
    pred.canonical_lhs = CanonicalizeExprForIndexMatch(*bin.left);
    if (analysis.is_exact_equality) {
      pred.is_prefix_like = false;
      pred.op = BinaryOp::EQ;
      pred.bound_expr = std::make_unique<BoundConstantExpr>(
          Value::MakeText(analysis.literal_prefix));
      pred.exact_consumable = true;
      return pred;
    }
    pred.is_prefix_like = true;
    pred.bound_expr = std::make_unique<BoundConstantExpr>(
        Value::MakeText(analysis.literal_prefix));
    const std::string upper =
        KeyCodec::PrefixUpperBound(analysis.literal_prefix);
    if (!upper.empty()) {
      pred.like_upper_expr =
          std::make_unique<BoundConstantExpr>(Value::MakeText(upper));
    }
    pred.exact_consumable = analysis.is_exact_prefix;
    return pred;
  }

  if (!IsRangeOrEqOp(bin.op)) {
    return std::nullopt;
  }

  const BoundExpr* lhs_expr = nullptr;
  const BoundExpr* bound_expr = nullptr;
  BinaryOp norm_op = bin.op;

  if (IsScanInvariantIndexBound(*bin.right) &&
      IsIndexableSingleTableKeyExpr(*bin.left, get)) {
    lhs_expr = bin.left.get();
    bound_expr = bin.right.get();
  } else if (IsScanInvariantIndexBound(*bin.left) &&
             IsIndexableSingleTableKeyExpr(*bin.right, get)) {
    lhs_expr = bin.right.get();
    bound_expr = bin.left.get();
    norm_op = FlipComparisonOp(bin.op);
  } else {
    return std::nullopt;
  }

  if (bound_expr->return_type.id == TypeId::SQL_NULL ||
      bound_expr->return_type.id == TypeId::INVALID) {
    return std::nullopt;
  }
  if (bound_expr->kind == BoundExprKind::CONSTANT &&
      static_cast<const BoundConstantExpr&>(*bound_expr).value.IsNull()) {
    return std::nullopt;
  }
  if (lhs_expr->return_type != bound_expr->return_type) {
    return std::nullopt;
  }

  ExtractedPredicate pred;
  pred.table_col_idx = UINT32_MAX;
  pred.canonical_lhs = CanonicalizeExprForIndexMatch(*lhs_expr);
  pred.is_prefix_like = false;
  pred.op = norm_op;
  pred.bound_expr = bound_expr->Clone();
  pred.exact_consumable = true;
  return pred;
}

}  // namespace index_selection_detail

namespace {

using index_selection_detail::ExtractedPredicate;
using index_selection_detail::TryExtractColPredicate;
using optimizer_detail::CollectOrDisjunctViews;

// Returns true iff `c` statically evaluates to FALSE or NULL for every row
// (e.g. `FALSE`, `NULL`, `col = NULL`, `col < NULL`, `col LIKE NULL`).
bool IsStaticallyUnsatisfiableConjunct(const BoundExpr* c) noexcept {
  if (c == nullptr) {
    return false;
  }
  if (c->kind == BoundExprKind::CONSTANT) {
    const Value& v = static_cast<const BoundConstantExpr&>(*c).value;
    if (v.IsNull()) {
      return true;
    }
    return v.Type().id == TypeId::BOOLEAN && !v.GetBool();
  }
  if (c->kind == BoundExprKind::BINARY) {
    const auto& bin = static_cast<const BoundBinaryExpr&>(*c);
    if (bin.op == BinaryOp::EQ || bin.op == BinaryOp::NEQ ||
        bin.op == BinaryOp::LT || bin.op == BinaryOp::LTE ||
        bin.op == BinaryOp::GT || bin.op == BinaryOp::GTE ||
        bin.op == BinaryOp::LIKE || bin.op == BinaryOp::ILIKE) {
      const bool left_null =
          bin.left != nullptr && bin.left->kind == BoundExprKind::CONSTANT &&
          static_cast<const BoundConstantExpr&>(*bin.left).value.IsNull();
      const bool right_null =
          bin.right != nullptr && bin.right->kind == BoundExprKind::CONSTANT &&
          static_cast<const BoundConstantExpr&>(*bin.right).value.IsNull();
      return left_null || right_null;
    }
  }
  return false;
}

// Returns true iff a branch conjunct list is provably unsatisfiable AND none
// of its conjuncts can raise a runtime error (`22012` / `22P02` / `22003`), so
// omitting this branch from a multi-range scan preserves exact error semantics.
bool IsSafelySkippableEmptyBranch(
    const std::vector<const BoundExpr*>& branch_conjuncts) noexcept {
  bool any_unsat = false;
  for (const BoundExpr* c : branch_conjuncts) {
    if (optimizer_detail::MayRaiseRuntimeError(c)) {
      return false;
    }
    if (IsStaticallyUnsatisfiableConjunct(c)) {
      any_unsat = true;
    }
  }
  return any_unsat;
}

// Returns true iff two `IndexScanRange` specs represent the exact same compile-
// time key interval (used to deduplicate constant duplicates like `IN (1, 1)`).
bool AreIndexScanRangesIdentical(const IndexScanRange& a,
                                 const IndexScanRange& b) noexcept {
  if (a.is_point_lookup != b.is_point_lookup ||
      a.exclude_range_col_nulls != b.exclude_range_col_nulls ||
      a.eq_prefix_exprs.size() != b.eq_prefix_exprs.size() ||
      a.range_low.has_value() != b.range_low.has_value() ||
      a.range_high.has_value() != b.range_high.has_value()) {
    return false;
  }

  for (size_t i = 0; i < a.eq_prefix_exprs.size(); ++i) {
    if (a.eq_prefix_exprs[i] == nullptr || b.eq_prefix_exprs[i] == nullptr ||
        !AreBoundExprsEquivalentForIndex(*a.eq_prefix_exprs[i],
                                         *b.eq_prefix_exprs[i])) {
      return false;
    }
  }

  if (a.range_low.has_value()) {
    if (a.range_low->inclusive != b.range_low->inclusive ||
        a.range_low->expr == nullptr || b.range_low->expr == nullptr ||
        !AreBoundExprsEquivalentForIndex(*a.range_low->expr,
                                         *b.range_low->expr)) {
      return false;
    }
  }

  if (a.range_high.has_value()) {
    if (a.range_high->inclusive != b.range_high->inclusive ||
        a.range_high->expr == nullptr || b.range_high->expr == nullptr ||
        !AreBoundExprsEquivalentForIndex(*a.range_high->expr,
                                         *b.range_high->expr)) {
      return false;
    }
  }

  return true;
}

// Attempts to merge a lower bound (`col > expr` / `col >= expr`) into `*low`.
// Returns `true` iff this conjunct is completely represented by `*low` and can
// be dropped from the residual filter; returns `false` when `*low` and `expr`
// cannot be ordered at plan time (e.g. `k >= $1 AND k >= $2`), preserving the
// extra conjunct in the residual `LogicalFilter` for soundness.
bool TightenLowerBound(std::optional<IndexKeyBound>* low, const BoundExpr& expr,
                       bool inclusive) {
  if (!low->has_value()) {
    *low = IndexKeyBound{expr.Clone(), inclusive};
    return true;
  }

  const BoundExpr& cur_expr = *(*low)->expr;
  if (expr.kind == BoundExprKind::CONSTANT &&
      cur_expr.kind == BoundExprKind::CONSTANT) {
    const Value& new_val = static_cast<const BoundConstantExpr&>(expr).value;
    const Value& cur_val =
        static_cast<const BoundConstantExpr&>(cur_expr).value;
    optimizer_detail::ValueDomain dom;
    dom.TightenLower(cur_val, (*low)->inclusive);
    if (dom.TightenLower(new_val, inclusive)) {
      *low = IndexKeyBound{expr.Clone(), inclusive};
    }
    return true;
  }

  if (AreBoundExprsEquivalentForIndex(expr, cur_expr)) {
    if (!inclusive && (*low)->inclusive) {
      (*low)->inclusive = false;
    }
    return true;
  }

  return false;
}

// Attempts to merge an upper bound (`col < expr` / `col <= expr`) into `*high`.
// Returns `true` iff completely absorbed, or `false` to preserve the extra
// conjunct in the residual `LogicalFilter`.
bool TightenUpperBound(std::optional<IndexKeyBound>* high,
                       const BoundExpr& expr, bool inclusive) {
  if (!high->has_value()) {
    *high = IndexKeyBound{expr.Clone(), inclusive};
    return true;
  }

  const BoundExpr& cur_expr = *(*high)->expr;
  if (expr.kind == BoundExprKind::CONSTANT &&
      cur_expr.kind == BoundExprKind::CONSTANT) {
    const Value& new_val = static_cast<const BoundConstantExpr&>(expr).value;
    const Value& cur_val =
        static_cast<const BoundConstantExpr&>(cur_expr).value;
    optimizer_detail::ValueDomain dom;
    dom.TightenUpper(cur_val, (*high)->inclusive);
    if (dom.TightenUpper(new_val, inclusive)) {
      *high = IndexKeyBound{expr.Clone(), inclusive};
    }
    return true;
  }

  if (AreBoundExprsEquivalentForIndex(expr, cur_expr)) {
    if (!inclusive && (*high)->inclusive) {
      (*high)->inclusive = false;
    }
    return true;
  }

  return false;
}

}  // namespace

namespace index_selection_detail {

// Greedily extracts one `IndexScanRange` for `key_targets` (plain columns
// and/or canonicalized expression keys) from `extracted`, marking each consumed
// conjunct in `out.consumed`.
SingleRangeExtraction ExtractSingleRangeForKeyTargets(
    const std::vector<IndexKeyTarget>& key_targets, bool unique_candidate,
    const std::vector<std::optional<ExtractedPredicate>>& extracted) {
  SingleRangeExtraction out;
  out.consumed.assign(extracted.size(), false);

  for (const IndexKeyTarget& target : key_targets) {
    const BoundExpr* eq_expr = nullptr;
    for (size_t i = 0; i < extracted.size(); ++i) {
      if (!extracted[i].has_value() || extracted[i]->is_prefix_like ||
          !ExtractedPredicateMatchesTarget(*extracted[i], target) ||
          extracted[i]->op != BinaryOp::EQ) {
        continue;
      }

      if (eq_expr == nullptr) {
        eq_expr = extracted[i]->bound_expr.get();
        out.range.eq_prefix_exprs.push_back(eq_expr->Clone());
        out.consumed[i] = extracted[i]->exact_consumable;
      } else if (AreBoundExprsEquivalentForIndex(*extracted[i]->bound_expr,
                                                 *eq_expr)) {
        out.consumed[i] = extracted[i]->exact_consumable;
      }
      // Conflicting constants (`id = 1 AND id = 2`) or distinct dynamic
      // expressions (`id = $1 AND id = $2`) remain unconsumed in the residual
      // `LogicalFilter`.
    }

    if (eq_expr != nullptr) {
      continue;
    }

    // Once the equality prefix ends, consume range / prefix-LIKE bounds on
    // this key position and stop matching deeper index key positions.
    for (size_t i = 0; i < extracted.size(); ++i) {
      if (!extracted[i].has_value() ||
          !ExtractedPredicateMatchesTarget(*extracted[i], target)) {
        continue;
      }

      if (extracted[i]->is_prefix_like) {
        const bool lo_ok =
            TightenLowerBound(&out.range.range_low, *extracted[i]->bound_expr,
                              /*inclusive=*/true);
        bool hi_ok = true;
        if (extracted[i]->like_upper_expr.has_value()) {
          hi_ok = TightenUpperBound(&out.range.range_high,
                                    *(*extracted[i]->like_upper_expr),
                                    /*inclusive=*/false);
        }
        if (lo_ok && hi_ok && extracted[i]->exact_consumable) {
          out.consumed[i] = true;
        }
        continue;
      }

      const BinaryOp op = extracted[i]->op;
      if (op == BinaryOp::GT || op == BinaryOp::GTE) {
        if (TightenLowerBound(&out.range.range_low, *extracted[i]->bound_expr,
                              op == BinaryOp::GTE)) {
          out.consumed[i] = extracted[i]->exact_consumable;
        }
      } else if (op == BinaryOp::LT || op == BinaryOp::LTE) {
        if (TightenUpperBound(&out.range.range_high, *extracted[i]->bound_expr,
                              op == BinaryOp::LTE)) {
          out.consumed[i] = extracted[i]->exact_consumable;
        }
      }
    }

    break;
  }

  const bool has_range =
      out.range.range_low.has_value() || out.range.range_high.has_value();
  out.eq_prefix_len = out.range.eq_prefix_exprs.size();
  out.matched_prefix = out.eq_prefix_len + (has_range ? 1u : 0u);
  out.range.is_point_lookup =
      !has_range && out.eq_prefix_len == key_targets.size() && unique_candidate;
  return out;
}

SingleRangeExtraction ExtractSingleRangeForKeyCols(
    const std::vector<uint32_t>& key_cols, bool unique_candidate,
    const std::vector<std::optional<ExtractedPredicate>>& extracted) {
  return ExtractSingleRangeForKeyTargets(MakePlainKeyTargets(key_cols),
                                         unique_candidate, extracted);
}

}  // namespace index_selection_detail

namespace {

using index_selection_detail::ExtractSingleRangeForKeyCols;
using index_selection_detail::ExtractSingleRangeForKeyTargets;
using index_selection_detail::SingleRangeExtraction;

struct IndexCandidateEval {
  IndexScanSpec spec;
  std::vector<bool> consumed;
  size_t matched_prefix = 0;
  size_t min_eq_prefix = 0;
  size_t consumed_count = 0;
  bool is_pk = false;
  bool is_pk_point = false;
  bool is_unique_point = false;
  bool no_extra_lookup = false;
  uint32_t tie_index_id = 0;
  double est_scan_rows = 0.0;
  double est_cost = 0.0;
};

// Populates covering, point-lookup flags, consumed count, and stats-aware cost
// estimates for a completed `IndexCandidateEval`.
void FinalizeCandidateEval(
    IndexCandidateEval* eval, const TableCatalogEntry& table,
    const std::optional<IndexCatalogEntry>& index,
    const std::vector<std::unique_ptr<BoundExpr>>& conjuncts,
    const LogicalGet& get, const std::set<uint32_t>& parent_needed_table_cols,
    const std::shared_ptr<const TableStats>& tbl_stats,
    const CatalogView& catalog, const CostParameters& cost_params,
    SelectivityConfig sel_cfg = {}, uint32_t max_parallel_workers = 1) {
  const bool all_points = eval->spec.AllPointLookups();
  eval->is_pk_point = eval->is_pk && all_points;
  eval->is_unique_point =
      !eval->is_pk && index.has_value() && index->is_unique && all_points;

  eval->consumed_count = 0;
  for (bool c : eval->consumed) {
    if (c) {
      ++eval->consumed_count;
    }
  }

  if (eval->is_pk) {
    eval->no_extra_lookup = true;
  } else {
    std::set<uint32_t> needed_cols = parent_needed_table_cols;
    ankerl::unordered_dense::set<ColumnBinding> residual_bindings;
    for (size_t i = 0; i < conjuncts.size(); ++i) {
      if (!eval->consumed[i]) {
        CollectReferencedBindings(conjuncts[i].get(), &residual_bindings);
      }
    }
    for (const ColumnBinding& b : residual_bindings) {
      if (b.table_index == get.table_index) {
        needed_cols.insert(b.column_index);
      }
    }
    std::vector<uint32_t> needed_vec(needed_cols.begin(), needed_cols.end());
    eval->no_extra_lookup = optimizer_detail::AreColumnsCoveredBySecondaryIndex(
        table, *index, needed_vec);
  }

  const double est_table_rows =
      (tbl_stats != nullptr)
          ? std::max(1.0, CostModel::EstimateSeqScanRows(table, catalog))
          : CostModel::kDefaultTableRows;
  const double sel = CostModel::EstimateIndexSpecSelectivity(table, eval->spec,
                                                             catalog, sel_cfg);
  double est_rows = est_table_rows * sel;
  if (all_points) {
    est_rows =
        std::min(est_rows, static_cast<double>(eval->spec.ranges.size()));
  }
  eval->est_scan_rows = est_rows;
  const StorageAccessPath path = CostModel::BuildIndexScanAccessPath(
      table, eval->spec, est_rows, tbl_stats, /*preserve_order=*/false,
      eval->no_extra_lookup);
  eval->est_cost =
      CostModel::EstimateAccessPathCost(path, cost_params, max_parallel_workers)
          .cost;
}

// Evaluates a single-range index candidate from top-level non-OR `conjuncts`.
std::optional<IndexCandidateEval> EvaluateSingleRangeCandidate(
    const TableCatalogEntry& table,
    const std::optional<IndexCatalogEntry>& index,
    const std::vector<IndexKeyTarget>& key_targets,
    const std::vector<std::unique_ptr<BoundExpr>>& conjuncts,
    const std::vector<const BoundExpr*>& canon_conjunct_ptrs,
    const BoundExpr* canon_index_pred,
    const std::vector<std::optional<ExtractedPredicate>>& extracted,
    const LogicalGet& get, const std::set<uint32_t>& parent_needed_table_cols,
    const std::shared_ptr<const TableStats>& tbl_stats,
    const CatalogView& catalog, const CostParameters& cost_params,
    SelectivityConfig sel_cfg = {}, uint32_t max_parallel_workers = 1) {
  const bool unique_candidate = !index.has_value() || index->is_unique;
  SingleRangeExtraction ext =
      ExtractSingleRangeForKeyTargets(key_targets, unique_candidate, extracted);
  if (ext.matched_prefix == 0) {
    return std::nullopt;
  }

  IndexCandidateEval eval;
  eval.spec.index = index;
  eval.spec.ranges.push_back(std::move(ext.range));
  eval.consumed = std::move(ext.consumed);
  ConsumeConjunctsImpliedByPartialIndex(canon_index_pred, conjuncts,
                                        canon_conjunct_ptrs, &eval.consumed);
  eval.matched_prefix = ext.matched_prefix;
  eval.min_eq_prefix = ext.eq_prefix_len;
  eval.is_pk = !index.has_value();
  eval.tie_index_id = eval.is_pk ? 0u : index->index_id;

  FinalizeCandidateEval(&eval, table, index, conjuncts, get,
                        parent_needed_table_cols, tbl_stats, catalog,
                        cost_params, sel_cfg, max_parallel_workers);
  return eval;
}

// Evaluates a multi-range candidate combining top-level non-OR conjuncts with
// one `OR` conjunct (or a bounded 2-`OR` cross-product) over candidate `index`.
//
// Soundness invariants:
//   - Rule A: Every non-skippable branch MUST constrain at least `key_cols[0]`.
//   - Rule B: Each `OR` conjunct in `or_conjunct_indices` is marked consumed
//     only if every branch conjunct was 100% consumed; otherwise the `OR` stays
//     in the residual `LogicalFilter` while the multi-range scan serves as a
//     sound superset.
//   - Fault safety: A statically unsatisfiable branch (`col = NULL`, `FALSE`)
//     is skipped ONLY if no conjunct in that branch `MayRaiseRuntimeError`. If
//     all branches are statically empty, the candidate is emitted only if no
//     top-level conjunct `MayRaiseRuntimeError`.
std::optional<IndexCandidateEval> EvaluateMultiRangeCandidate(
    const TableCatalogEntry& table,
    const std::optional<IndexCatalogEntry>& index,
    const std::vector<IndexKeyTarget>& key_targets,
    const std::vector<std::unique_ptr<BoundExpr>>& conjuncts,
    const std::vector<const BoundExpr*>& canon_conjunct_ptrs,
    const BoundExpr* canon_index_pred,
    const std::vector<std::optional<ExtractedPredicate>>& top_extracted,
    const std::vector<size_t>& or_conjunct_indices,
    const std::vector<std::vector<const BoundExpr*>>& branch_combos,
    const LogicalGet& get, const std::set<uint32_t>& parent_needed_table_cols,
    const std::shared_ptr<const TableStats>& tbl_stats,
    const CatalogView& catalog, const CostParameters& cost_params,
    SelectivityConfig sel_cfg = {}, uint32_t max_parallel_workers = 1) {
  if (branch_combos.empty()) {
    return std::nullopt;
  }

  ankerl::unordered_dense::set<size_t> active_or_set(
      or_conjunct_indices.begin(), or_conjunct_indices.end());

  // Collect base (non-expanded) conjunct indices for merging into every branch.
  std::vector<size_t> base_indices;
  base_indices.reserve(conjuncts.size());
  bool any_top_may_fault = false;
  for (size_t i = 0; i < conjuncts.size(); ++i) {
    if (optimizer_detail::MayRaiseRuntimeError(conjuncts[i].get())) {
      any_top_may_fault = true;
    }
    if (!active_or_set.contains(i)) {
      base_indices.push_back(i);
    }
  }

  const bool unique_candidate = !index.has_value() || index->is_unique;
  IndexCandidateEval eval;
  eval.spec.index = index;
  eval.consumed.assign(conjuncts.size(), false);
  eval.is_pk = !index.has_value();
  eval.tie_index_id = eval.is_pk ? 0u : index->index_id;

  // Base conjuncts are consumed only if consumed across EVERY surviving branch.
  std::vector<bool> base_consumed_all(base_indices.size(), true);
  bool all_or_branches_exact = true;
  size_t min_matched_prefix = std::numeric_limits<size_t>::max();
  size_t min_eq_prefix = std::numeric_limits<size_t>::max();

  for (const std::vector<const BoundExpr*>& combo_disjuncts : branch_combos) {
    std::vector<const BoundExpr*> branch_conjuncts;
    for (const BoundExpr* d : combo_disjuncts) {
      CollectAndConjunctViews(d, &branch_conjuncts);
    }

    if (IsSafelySkippableEmptyBranch(branch_conjuncts)) {
      continue;
    }

    // Build merged predicate list: `[base_conjuncts..., branch_conjuncts...]`.
    std::vector<std::optional<ExtractedPredicate>> merged_preds;
    merged_preds.reserve(base_indices.size() + branch_conjuncts.size());
    for (size_t bi : base_indices) {
      if (top_extracted[bi].has_value()) {
        merged_preds.emplace_back(top_extracted[bi]->Clone());
      } else {
        merged_preds.emplace_back(std::nullopt);
      }
    }
    for (const BoundExpr* bc : branch_conjuncts) {
      merged_preds.push_back(bc ? TryExtractKeyPredicate(*bc, get)
                                : std::nullopt);
    }

    SingleRangeExtraction ext = ExtractSingleRangeForKeyTargets(
        key_targets, unique_candidate, merged_preds);

    // Soundness Rule A: every non-empty branch MUST match `key_cols[0]`.
    if (ext.matched_prefix == 0) {
      return std::nullopt;
    }

    min_matched_prefix = std::min(min_matched_prefix, ext.matched_prefix);
    min_eq_prefix = std::min(min_eq_prefix, ext.eq_prefix_len);

    for (size_t k = 0; k < base_indices.size(); ++k) {
      if (!ext.consumed[k]) {
        base_consumed_all[k] = false;
      }
    }
    for (size_t k = base_indices.size(); k < merged_preds.size(); ++k) {
      if (!ext.consumed[k]) {
        all_or_branches_exact = false;
      }
    }

    // Compile-time deduplication for identical constant ranges (`IN (1, 1, 2)`).
    bool duplicate = false;
    for (const IndexScanRange& existing : eval.spec.ranges) {
      if (AreIndexScanRangesIdentical(existing, ext.range)) {
        duplicate = true;
        break;
      }
    }
    if (!duplicate) {
      eval.spec.ranges.push_back(std::move(ext.range));
    }
  }

  // If every branch was statically unsatisfiable (e.g. `id IN (NULL, NULL)`),
  // only emit an empty 0-range index scan when no top-level conjunct can raise
  // a runtime fault (preserving mandatory error evaluation like `1/0 = 1`).
  if (eval.spec.ranges.empty()) {
    if (any_top_may_fault) {
      return std::nullopt;
    }
    eval.matched_prefix = 1;
    eval.min_eq_prefix = 0;
    for (size_t or_idx : or_conjunct_indices) {
      eval.consumed[or_idx] = true;
    }
    FinalizeCandidateEval(&eval, table, index, conjuncts, get,
                          parent_needed_table_cols, tbl_stats, catalog,
                          cost_params, sel_cfg, max_parallel_workers);
    return eval;
  }

  for (size_t k = 0; k < base_indices.size(); ++k) {
    if (base_consumed_all[k]) {
      eval.consumed[base_indices[k]] = true;
    }
  }
  if (all_or_branches_exact) {
    for (size_t or_idx : or_conjunct_indices) {
      eval.consumed[or_idx] = true;
    }
  }
  ConsumeConjunctsImpliedByPartialIndex(canon_index_pred, conjuncts,
                                        canon_conjunct_ptrs, &eval.consumed);

  eval.matched_prefix =
      (min_matched_prefix == std::numeric_limits<size_t>::max())
          ? 0
          : min_matched_prefix;
  eval.min_eq_prefix =
      (min_eq_prefix == std::numeric_limits<size_t>::max()) ? 0 : min_eq_prefix;

  FinalizeCandidateEval(&eval, table, index, conjuncts, get,
                        parent_needed_table_cols, tbl_stats, catalog,
                        cost_params, sel_cfg, max_parallel_workers);
  return eval;
}

bool IsBetterM2RboCandidate(const IndexCandidateEval& a,
                            const IndexCandidateEval& b) noexcept {
  // Single-row PK point lookup always beats multi-range/non-unique scans.
  const bool a_single_pk = a.is_pk_point && a.spec.ranges.size() == 1;
  const bool b_single_pk = b.is_pk_point && b.spec.ranges.size() == 1;
  if (a_single_pk != b_single_pk)
    return a_single_pk;
  if (a.is_pk_point != b.is_pk_point)
    return a.is_pk_point;
  if (a.is_unique_point != b.is_unique_point)
    return a.is_unique_point;
  if (a.matched_prefix != b.matched_prefix) {
    return a.matched_prefix > b.matched_prefix;
  }
  if (a.no_extra_lookup != b.no_extra_lookup)
    return a.no_extra_lookup;
  if (a.min_eq_prefix != b.min_eq_prefix) {
    return a.min_eq_prefix > b.min_eq_prefix;
  }
  if (a.consumed_count != b.consumed_count) {
    return a.consumed_count > b.consumed_count;
  }
  if (a.spec.ranges.size() != b.spec.ranges.size()) {
    return a.spec.ranges.size() < b.spec.ranges.size();
  }
  if (a.is_pk != b.is_pk)
    return a.is_pk;
  return a.tie_index_id < b.tie_index_id;
}

bool IsBetterCostedCandidate(const IndexCandidateEval& a,
                             const IndexCandidateEval& b,
                             bool has_stats) noexcept {
  if (!has_stats) {
    return IsBetterM2RboCandidate(a, b);
  }
  const bool a_pk1 =
      a.is_pk_point && a.spec.ranges.size() == 1 && a.est_scan_rows <= 1.0;
  const bool b_pk1 =
      b.is_pk_point && b.spec.ranges.size() == 1 && b.est_scan_rows <= 1.0;
  if (a_pk1 != b_pk1) {
    return a_pk1;
  }
  if (std::abs(a.est_cost - b.est_cost) > 1e-6) {
    return a.est_cost < b.est_cost;
  }
  return IsBetterM2RboCandidate(a, b);
}

struct MultiIndexCandidateEval {
  MultiIndexCombineOp combine_op = MultiIndexCombineOp::BITMAP_OR;
  std::vector<IndexScanSpec> branches;
  std::vector<bool> consumed;
  std::unique_ptr<BoundExpr> fallback_predicate;
  double est_cost = 0.0;
};

struct CoreFilterIndexEval {
  std::optional<IndexCandidateEval> best_single;
  std::optional<MultiIndexCandidateEval> best_multi;
  std::vector<std::unique_ptr<BoundExpr>> conjuncts;
  std::shared_ptr<const TableStats> tbl_stats;
  bool has_stats = false;
  double table_rows = CostModel::kDefaultTableRows;
};

// Evaluates all MVCC-visible single-index (single-range, single-OR multi-range,
// bounded 2-OR cross-product) and multi-index (`BITMAP_OR` / `BITMAP_AND`)
// candidates for `get` + `filter_predicate` without mutating the logical plan.
CoreFilterIndexEval EvaluateFilterIndexCore(
    const LogicalGet& get, const BoundExpr& filter_predicate,
    const std::set<uint32_t>& parent_needed_table_cols, bool allow_multi_index,
    const OptimizerContext& ctx) {
  CoreFilterIndexEval core;
  if (!ctx.config.toggles.enable_indexscan || get.table == nullptr) {
    return core;
  }

  const CatalogView& catalog = ctx.catalog;
  const uint64_t snapshot_read_ts = ctx.snapshot_read_ts;
  const CostParameters& cost_params = ctx.config.cost;

  FlattenAndConjuncts(filter_predicate.Clone(), &core.conjuncts);
  const auto& conjuncts = core.conjuncts;

  std::vector<std::optional<ExtractedPredicate>> extracted;
  extracted.reserve(conjuncts.size());

  // Identify top-level `OR` conjuncts eligible for multi-range expansion.
  struct TopOrInfo {
    size_t conjunct_idx = 0;
    std::vector<const BoundExpr*> disjuncts;
  };
  std::vector<TopOrInfo> top_ors;

  std::vector<std::unique_ptr<BoundExpr>> canon_conjuncts;
  std::vector<const BoundExpr*> canon_conjunct_ptrs;
  canon_conjuncts.reserve(conjuncts.size());
  canon_conjunct_ptrs.reserve(conjuncts.size());

  for (size_t i = 0; i < conjuncts.size(); ++i) {
    const BoundExpr* c = conjuncts[i].get();
    extracted.push_back(c ? TryExtractKeyPredicate(*c, get) : std::nullopt);
    if (c != nullptr) {
      canon_conjuncts.push_back(CanonicalizeExprForIndexMatch(*c));
      canon_conjunct_ptrs.push_back(canon_conjuncts.back().get());
    }

    if (c != nullptr && c->kind == BoundExprKind::BOOL &&
        static_cast<const BoundBoolExpr&>(*c).op == BoolOp::OR) {
      std::vector<const BoundExpr*> disjuncts;
      CollectOrDisjunctViews(c, &disjuncts);
      if (!disjuncts.empty() && disjuncts.size() <= kMaxIndexOrBranches) {
        top_ors.push_back(TopOrInfo{i, std::move(disjuncts)});
      }
    }
  }

  if (catalog) {
    core.tbl_stats = catalog.GetTableStats(get.table->table_id);
  }
  const auto& tbl_stats = core.tbl_stats;
  core.has_stats = (tbl_stats != nullptr);
  const bool has_stats = core.has_stats;

  auto& best = core.best_single;
  auto accept_if_better = [&](std::optional<IndexCandidateEval> cand) {
    if (cand.has_value() &&
        (!best.has_value() ||
         IsBetterCostedCandidate(*cand, *best, has_stats))) {
      best = std::move(cand);
    }
  };

  struct PreparedIndex {
    std::optional<IndexCatalogEntry> index;
    std::vector<IndexKeyTarget> key_targets;
  };
  std::vector<PreparedIndex> visible_indexes;
  std::vector<IndexCandidateEval> distinct_single_range_cands;

  const SelectivityConfig sel_cfg = SelectivityConfigFrom(ctx);

  auto consider_index = [&](const std::optional<IndexCatalogEntry>& idx_opt,
                            std::vector<IndexKeyTarget> key_targets,
                            const BoundExpr* canon_index_pred) {
    if (key_targets.empty()) {
      return;
    }

    // 1. Baseline single-range candidate from top-level non-OR predicates.
    auto single_cand = EvaluateSingleRangeCandidate(
        *get.table, idx_opt, key_targets, conjuncts, canon_conjunct_ptrs,
        canon_index_pred, extracted, get, parent_needed_table_cols, tbl_stats,
        catalog, cost_params, sel_cfg, ctx.config.max_parallel_workers);
    if (single_cand.has_value()) {
      if (allow_multi_index) {
        // Save a lightweight clone for `BITMAP_AND` intersection evaluation.
        IndexCandidateEval copy;
        copy.spec = single_cand->spec.Clone();
        copy.consumed = single_cand->consumed;
        copy.consumed_count = single_cand->consumed_count;
        copy.est_scan_rows = single_cand->est_scan_rows;
        copy.est_cost = single_cand->est_cost;
        copy.is_pk = single_cand->is_pk;
        copy.is_pk_point = single_cand->is_pk_point;
        distinct_single_range_cands.push_back(std::move(copy));
      }
      accept_if_better(std::move(single_cand));
    }

    // 2. Single-OR multi-range candidates (`IN`, `NOT BETWEEN`, same-index `OR`).
    for (const TopOrInfo& info : top_ors) {
      std::vector<std::vector<const BoundExpr*>> combos;
      combos.reserve(info.disjuncts.size());
      for (const BoundExpr* d : info.disjuncts) {
        combos.push_back({d});
      }
      accept_if_better(EvaluateMultiRangeCandidate(
          *get.table, idx_opt, key_targets, conjuncts, canon_conjunct_ptrs,
          canon_index_pred, extracted, {info.conjunct_idx}, combos, get,
          parent_needed_table_cols, tbl_stats, catalog, cost_params, sel_cfg,
          ctx.config.max_parallel_workers));
    }

    // 3. Bounded 2-OR cross-product candidates (`a IN (1, 2) AND b IN (10, 20)`
    //    on composite index `(a, b)` when `|D1| * |D2| <= 64`).
    if (key_targets.size() >= 2 && top_ors.size() >= 2) {
      for (size_t i = 0; i < top_ors.size(); ++i) {
        for (size_t j = i + 1; j < top_ors.size(); ++j) {
          const size_t prod =
              top_ors[i].disjuncts.size() * top_ors[j].disjuncts.size();
          if (prod == 0 || prod > kMaxIndexCrossProductBranches) {
            continue;
          }
          std::vector<std::vector<const BoundExpr*>> combos;
          combos.reserve(prod);
          for (const BoundExpr* d1 : top_ors[i].disjuncts) {
            for (const BoundExpr* d2 : top_ors[j].disjuncts) {
              combos.push_back({d1, d2});
            }
          }
          accept_if_better(EvaluateMultiRangeCandidate(
              *get.table, idx_opt, key_targets, conjuncts, canon_conjunct_ptrs,
              canon_index_pred, extracted,
              {top_ors[i].conjunct_idx, top_ors[j].conjunct_idx}, combos, get,
              parent_needed_table_cols, tbl_stats, catalog, cost_params,
              sel_cfg, ctx.config.max_parallel_workers));
        }
      }
    }

    visible_indexes.push_back(PreparedIndex{idx_opt, std::move(key_targets)});
  };

  if (!get.table->has_hidden_rowid && !get.table->pk_col_indices.empty()) {
    consider_index(std::nullopt, MakePlainKeyTargets(get.table->pk_col_indices),
                   nullptr);
  }
  for (const IndexCatalogEntry& idx : get.table->indexes) {
    // MVCC index snapshot safety (`created_commit_ts`): skip any secondary
    // index backfilled strictly after the caller's snapshot
    // (`idx.created_commit_ts > snapshot_read_ts`), falling back to `SeqScan`
    // (or older indexes). Uncommitted indexes in the creating transaction's
    // own overlay carry `created_commit_ts == 0` so RYOW scans succeed.
    if (!idx.IsBtree() || idx.created_commit_ts > snapshot_read_ts) {
      continue;
    }
    std::unique_ptr<BoundExpr> canon_pred;
    auto targets_opt = PrepareSecondaryIndexTargets(
        *get.table, get.table_index, idx, canon_conjunct_ptrs, catalog,
        &canon_pred);
    if (!targets_opt.has_value()) {
      continue;
    }
    consider_index(idx, std::move(*targets_opt), canon_pred.get());
  }

  // ---------------------------------------------------------------------------
  // Multi-Index Access Paths (`BITMAP_OR` & `BITMAP_AND`)
  // ---------------------------------------------------------------------------
  auto& best_multi = core.best_multi;

  core.table_rows =
      has_stats
          ? std::max(1.0, CostModel::EstimateSeqScanRows(*get.table, catalog))
          : CostModel::kDefaultTableRows;
  const double table_rows = core.table_rows;
  const double table_width =
      CostModel::EstimateTableRowWidthBytes(*get.table, tbl_stats);

  if (allow_multi_index && visible_indexes.size() >= 2) {
    constexpr size_t kMaxMultiIndexBranches = 8;

    // Fault & volatility short-circuit boundary: permit bare `$n` parameters so
    // prepared-statement `MultiIndexScan` stays eligible, while any faulting
    // arithmetic/cast/regex/scalar-func or `VOLATILE`/subquery expression
    // blocks eager branch evaluation and blocks consuming later conjuncts past
    // an earlier unsafe top-level conjunct.
    auto expr_may_fault_or_volatile = [](const BoundExpr* expr) noexcept {
      if (expr == nullptr) {
        return false;
      }

      const uint32_t props = optimizer_detail::ComputeExprProperties(expr);
      return optimizer_detail::HasAnyExprProp(
          props, optimizer_detail::kExprPropVolatile |
                     optimizer_detail::kExprPropSubquery |
                     optimizer_detail::kExprPropMayFaultCore);
    };

    size_t first_unsafe_conjunct_idx = conjuncts.size();
    for (size_t ci = 0; ci < conjuncts.size(); ++ci) {
      if (expr_may_fault_or_volatile(conjuncts[ci].get())) {
        first_unsafe_conjunct_idx = ci;
        break;
      }
    }

    auto has_zero_col_projection = [&](const std::vector<bool>& consumed) {
      if (!parent_needed_table_cols.empty()) {
        return false;
      }
      ankerl::unordered_dense::set<ColumnBinding> residual_bindings;
      for (size_t ci = 0; ci < conjuncts.size(); ++ci) {
        if (ci >= consumed.size() || !consumed[ci]) {
          CollectReferencedBindings(conjuncts[ci].get(), &residual_bindings);
        }
      }
      for (const ColumnBinding& b : residual_bindings) {
        if (b.table_index == get.table_index) {
          return false;
        }
      }
      return true;
    };

    // Build full base-table `LogicalColumnStatMap` so `EstimateLogicalSelectivity`
    // and `EstimateLogicalAndConjunctsSelectivity` leverage extended
    // stats (`mcv`, `dependencies`) and online incremental deltas/bounds.
    const LiveTableStatsView live_stats =
        catalog ? catalog.GetLiveTableStats(get.table->table_id)
                : LiveTableStatsView{};
    const std::optional<uint32_t> leading_pk_col_idx =
        (!get.table->has_hidden_rowid && !get.table->pk_col_indices.empty())
            ? std::optional<uint32_t>{get.table->pk_col_indices[0]}
            : std::nullopt;
    LogicalColumnStatMap full_logical_stats;
    full_logical_stats.reserve(get.table->columns.size());
    for (uint32_t c = 0; c < static_cast<uint32_t>(get.table->columns.size());
         ++c) {
      ColumnStatSource src;
      src.col_type = get.table->columns[c].type;
      src.table_stats = tbl_stats;
      src.live_row_delta = live_stats.live_row_delta;
      if (leading_pk_col_idx.has_value() && c == *leading_pk_col_idx) {
        src.live_min_pk_key = live_stats.live_min_pk_key;
        src.live_max_pk_key = live_stats.live_max_pk_key;
      }
      if (tbl_stats != nullptr) {
        if (const ColumnStats* cs =
                tbl_stats->FindColumnStats(get.table->columns[c].col_id);
            cs != nullptr) {
          src.col_stats = std::shared_ptr<const ColumnStats>(tbl_stats, cs);
        }
      }
      src.scan_instance_id = 1;
      src.table_id = get.table->table_id;
      src.col_id = get.table->columns[c].col_id;
      full_logical_stats.emplace(ColumnBinding{get.table_index, c},
                                 std::move(src));
    }

    auto accept_multi = [&](MultiIndexCandidateEval cand) {
      if (!best_multi.has_value() || cand.est_cost < best_multi->est_cost) {
        best_multi = std::move(cand);
      }
    };

    // 1. `BITMAP_OR`: Cross-index disjunction (`2..8` disjuncts, EVERY
    //    sub-conjunct of EVERY disjunct 100% exact-consumed, >= 2 distinct
    //    indexes).
    for (const TopOrInfo& info : top_ors) {
      if (info.conjunct_idx >= first_unsafe_conjunct_idx) {
        continue;
      }
      if (info.disjuncts.size() < 2 ||
          info.disjuncts.size() > kMaxMultiIndexBranches) {
        continue;
      }

      struct DisjBranch {
        uint64_t idx_key = 0;  // 0 = PK, else index_id
        IndexScanSpec spec;
        double est_rows = 0.0;
      };
      std::vector<DisjBranch> chosen;
      chosen.reserve(info.disjuncts.size());
      bool all_exact = true;

      for (const BoundExpr* d : info.disjuncts) {
        std::vector<std::unique_ptr<BoundExpr>> sub_conjs;
        FlattenAndConjuncts(d->Clone(), &sub_conjs);
        if (sub_conjs.empty()) {
          all_exact = false;
          break;
        }
        std::vector<std::optional<ExtractedPredicate>> sub_ext;
        sub_ext.reserve(sub_conjs.size());
        for (const auto& sc : sub_conjs) {
          sub_ext.push_back(sc ? TryExtractKeyPredicate(*sc, get)
                               : std::nullopt);
        }

        std::optional<IndexCandidateEval> best_d;
        const std::vector<const BoundExpr*> no_canon_conjs;
        for (const PreparedIndex& prep : visible_indexes) {
          auto cand = EvaluateSingleRangeCandidate(
              *get.table, prep.index, prep.key_targets, sub_conjs,
              no_canon_conjs, nullptr, sub_ext, get, parent_needed_table_cols,
              tbl_stats, catalog, cost_params, sel_cfg);
          if (!cand.has_value()) {
            continue;
          }
          // Mandatory exactness gate: every sub-conjunct of disjunct `d` MUST
          // be exact-consumed (blocks `LIKE 'a%b'` where `exact_consumable ==
          // false`!).
          bool exact_all = true;
          for (size_t s = 0; s < sub_conjs.size(); ++s) {
            if (s >= cand->consumed.size() || !cand->consumed[s]) {
              exact_all = false;
              break;
            }
          }
          if (!exact_all) {
            continue;
          }
          if (!best_d.has_value() || cand->est_cost < best_d->est_cost) {
            best_d = std::move(cand);
          }
        }

        if (!best_d.has_value()) {
          all_exact = false;
          break;
        }
        const uint64_t ikey =
            best_d->spec.index.has_value()
                ? static_cast<uint64_t>(best_d->spec.index->index_id)
                : 0ULL;
        chosen.push_back(
            DisjBranch{ikey, std::move(best_d->spec), best_d->est_scan_rows});
      }

      if (!all_exact) {
        continue;
      }

      // Coalesce disjuncts that picked the same index into one branch spec.
      std::vector<uint64_t> branch_keys;
      std::vector<IndexScanSpec> branches;
      std::vector<double> branch_rows;
      std::vector<size_t> branch_range_counts;
      for (auto& db : chosen) {
        size_t pos = branch_keys.size();
        for (size_t k = 0; k < branch_keys.size(); ++k) {
          if (branch_keys[k] == db.idx_key) {
            pos = k;
            break;
          }
        }
        if (pos == branch_keys.size()) {
          branch_keys.push_back(db.idx_key);
          db.spec.is_covering = false;
          branches.push_back(std::move(db.spec));
          branch_rows.push_back(std::min(table_rows, db.est_rows));
          branch_range_counts.push_back(branches.back().ranges.size());
        } else {
          for (auto& rng : db.spec.ranges) {
            branches[pos].ranges.push_back(std::move(rng));
          }
          branch_rows[pos] =
              std::min(table_rows, branch_rows[pos] + db.est_rows);
          branch_range_counts[pos] = branches[pos].ranges.size();
        }
      }

      // Require >= 2 distinct indexes (single-index OR is handled by
      // `EvaluateMultiRangeCandidate`).
      if (branches.size() < 2) {
        continue;
      }

      std::vector<bool> cons(conjuncts.size(), false);
      cons[info.conjunct_idx] = true;

      const double or_sel = CostModel::EstimateLogicalSelectivity(
          conjuncts[info.conjunct_idx].get(), full_logical_stats, sel_cfg);
      const double combined_rows =
          std::max(1.0, std::min(table_rows, table_rows * or_sel));
      double est_cost = CostModel::EstimateMultiIndexScanCost(
          MultiIndexCombineOp::BITMAP_OR, branch_rows, branch_range_counts,
          combined_rows, has_zero_col_projection(cons), cost_params,
          table_width);
      if (conjuncts.size() > 1) {
        est_cost += combined_rows * 0.1;
      }

      accept_multi(MultiIndexCandidateEval{
          MultiIndexCombineOp::BITMAP_OR, std::move(branches), std::move(cons),
          conjuncts[info.conjunct_idx]->Clone(), est_cost});
    }

    // 2. `BITMAP_AND`: Multi-index intersection (distinct selective single-range
    //    candidates with `sel < 0.50`, top-2 / top-3 whose combined `AND`
    //    selectivity beats `best_single_sel * 0.50`).
    std::vector<size_t> and_pool;
    for (size_t idx = 0; idx < distinct_single_range_cands.size(); ++idx) {
      const auto& c = distinct_single_range_cands[idx];
      bool all_consumed_safe = true;
      for (size_t ci = 0; ci < c.consumed.size(); ++ci) {
        if (c.consumed[ci] && ci >= first_unsafe_conjunct_idx) {
          all_consumed_safe = false;
          break;
        }
      }
      if (!all_consumed_safe) {
        continue;
      }
      const double sel = c.est_scan_rows / table_rows;
      if (c.consumed_count >= 1 && sel < 0.50) {
        and_pool.push_back(idx);
      }
    }
    if (and_pool.size() >= 2) {
      std::sort(and_pool.begin(), and_pool.end(), [&](size_t a, size_t b) {
        const double ra = distinct_single_range_cands[a].est_scan_rows;
        const double rb = distinct_single_range_cands[b].est_scan_rows;
        return ra != rb ? (ra < rb) : (a < b);
      });
      if (and_pool.size() > 6) {
        and_pool.resize(6);
      }

      auto eval_and_tuple = [&](const std::vector<size_t>& idxs) {
        std::vector<bool> combined_cons(conjuncts.size(), false);
        double best_single_sel = 1.0;
        for (size_t pi : idxs) {
          const IndexCandidateEval& c =
              distinct_single_range_cands[and_pool[pi]];
          bool adds_new = false;
          for (size_t j = 0; j < conjuncts.size(); ++j) {
            if (j < c.consumed.size() && c.consumed[j] && !combined_cons[j]) {
              adds_new = true;
            }
          }
          if (!adds_new) {
            return;
          }
          for (size_t j = 0; j < conjuncts.size(); ++j) {
            if (j < c.consumed.size() && c.consumed[j]) {
              combined_cons[j] = true;
            }
          }
          best_single_sel =
              std::min(best_single_sel, c.est_scan_rows / table_rows);
        }

        std::vector<const BoundExpr*> cons_views;
        std::vector<std::unique_ptr<BoundExpr>> fallback_conjs;
        bool has_residual = false;
        for (size_t j = 0; j < conjuncts.size(); ++j) {
          if (combined_cons[j]) {
            cons_views.push_back(conjuncts[j].get());
            fallback_conjs.push_back(conjuncts[j]->Clone());
          } else {
            has_residual = true;
          }
        }
        if (cons_views.size() < 2) {
          return;
        }

        // Strict dominance gate: if a single composite index (`best`) already
        // consumes a superset of `combined_cons`, intersecting multiple
        // narrower indexes is strictly dominated (same or more index scans for
        // the exact same row set) and must never override the composite index.
        if (best.has_value()) {
          bool dominated_by_single = true;
          for (size_t j = 0; j < conjuncts.size(); ++j) {
            if (combined_cons[j] &&
                (j >= best->consumed.size() || !best->consumed[j])) {
              dominated_by_single = false;
              break;
            }
          }
          if (dominated_by_single) {
            return;
          }
        }

        const double combined_sel =
            CostModel::EstimateLogicalAndConjunctsSelectivity(
                cons_views, full_logical_stats, sel_cfg);
        if (combined_sel >= best_single_sel * 0.50) {
          return;
        }

        const double combined_rows =
            std::max(1.0, std::min(table_rows, table_rows * combined_sel));
        std::vector<IndexScanSpec> branches;
        std::vector<double> branch_rows;
        std::vector<size_t> branch_range_counts;
        branches.reserve(idxs.size());
        branch_rows.reserve(idxs.size());
        branch_range_counts.reserve(idxs.size());
        for (size_t pi : idxs) {
          const IndexCandidateEval& cand =
              distinct_single_range_cands[and_pool[pi]];
          IndexScanSpec sp = cand.spec.Clone();
          sp.is_covering = false;
          branch_range_counts.push_back(sp.ranges.size());
          branches.push_back(std::move(sp));
          branch_rows.push_back(cand.est_scan_rows);
        }

        double est_cost = CostModel::EstimateMultiIndexScanCost(
            MultiIndexCombineOp::BITMAP_AND, branch_rows, branch_range_counts,
            combined_rows, has_zero_col_projection(combined_cons), cost_params,
            table_width);
        if (has_residual) {
          est_cost += combined_rows * 0.1;
        }

        accept_multi(MultiIndexCandidateEval{
            MultiIndexCombineOp::BITMAP_AND, std::move(branches),
            std::move(combined_cons),
            CombineAndConjuncts(std::move(fallback_conjs)), est_cost});
      };

      for (size_t i = 0; i < and_pool.size(); ++i) {
        for (size_t j = i + 1; j < and_pool.size(); ++j) {
          eval_and_tuple({i, j});
          for (size_t k = j + 1; k < and_pool.size(); ++k) {
            eval_and_tuple({i, j, k});
          }
        }
      }
    }
  }

  return core;
}

}  // namespace

namespace index_selection_detail {

FilterIndexEvalResult EvaluateFilterIndexCandidates(
    const LogicalGet& get, const BoundExpr& filter_predicate,
    bool zero_output_cols, const OptimizerContext& ctx) {
  FilterIndexEvalResult out;
  if (!ctx.config.toggles.enable_indexscan || get.table == nullptr) {
    return out;
  }

  // When the parent consumes zero columns (e.g. `COUNT(*)`), pass an empty
  // parent-needed set so secondary index covering and zero-column
  // `MultiIndexScan` cost calculations match post-pruning execution.
  std::set<uint32_t> parent_needed_table_cols;
  if (!zero_output_cols) {
    for (uint32_t col_idx : get.projected_col_indices) {
      parent_needed_table_cols.insert(col_idx);
    }
  }

  CoreFilterIndexEval core =
      EvaluateFilterIndexCore(get, filter_predicate, parent_needed_table_cols,
                              ctx.config.toggles.enable_multi_index_scan, ctx);
  out.has_stats = core.has_stats;

  // Clone unconsumed conjuncts into each candidate's residual predicate so
  // `best_single` and `best_multi` can both be returned independently to
  // `PhysicalOptimizer::LowerGetLeaf`.
  auto build_residual = [&](const std::vector<bool>& consumed) {
    std::vector<std::unique_ptr<BoundExpr>> residual;
    for (size_t i = 0; i < core.conjuncts.size(); ++i) {
      if (i >= consumed.size() || !consumed[i]) {
        if (core.conjuncts[i] != nullptr) {
          residual.push_back(core.conjuncts[i]->Clone());
        }
      }
    }
    return CombineAndConjuncts(std::move(residual));
  };

  if (core.best_single.has_value()) {
    FilterSingleIndexCandidate single;
    single.spec = std::move(core.best_single->spec);
    single.spec.is_covering =
        core.best_single->is_pk ? false : core.best_single->no_extra_lookup;
    single.residual_predicate = build_residual(core.best_single->consumed);
    single.est_scan_rows = core.best_single->est_scan_rows;
    single.est_cost = core.best_single->est_cost;
    single.is_pk = core.best_single->is_pk;
    single.is_pk_point = core.best_single->is_pk_point;
    out.best_single = std::move(single);
  }

  if (core.best_multi.has_value()) {
    FilterMultiIndexCandidate multi;
    multi.combine_op = core.best_multi->combine_op;
    multi.branches = std::move(core.best_multi->branches);
    multi.residual_predicate = build_residual(core.best_multi->consumed);
    multi.fallback_predicate = std::move(core.best_multi->fallback_predicate);
    multi.est_cost = core.best_multi->est_cost;
    out.best_multi = std::move(multi);
  }

  return out;
}

}  // namespace index_selection_detail

std::optional<OrderedIndexCandidate> BuildIndexCandidateForOrder(
    const LogicalGet& get, const BoundExpr* filter_predicate,
    const std::optional<IndexCatalogEntry>& index, ScanDirection scan_direction,
    std::optional<bool> unique_nulls_first, const CatalogView& catalog,
    const CostParameters& cost_params, SelectivityConfig sel_cfg) {
  if (get.table == nullptr) {
    return std::nullopt;
  }

  // Attempt to consume eligible predicates from `filter_predicate` into tight
  // single-range or multi-range index bounds before falling back to a full
  // index scan over `[prefix, PrefixUpperBound(prefix))`.
  std::optional<IndexCandidateEval> best;
  std::vector<std::unique_ptr<BoundExpr>> conjuncts;
  std::vector<std::unique_ptr<BoundExpr>> canon_conjuncts;
  std::vector<const BoundExpr*> canon_conjunct_ptrs;

  if (filter_predicate != nullptr) {
    FlattenAndConjuncts(filter_predicate->Clone(), &conjuncts);
    canon_conjuncts.reserve(conjuncts.size());
    canon_conjunct_ptrs.reserve(conjuncts.size());
    for (const auto& c : conjuncts) {
      if (c != nullptr) {
        canon_conjuncts.push_back(CanonicalizeExprForIndexMatch(*c));
        canon_conjunct_ptrs.push_back(canon_conjuncts.back().get());
      }
    }
  }

  std::vector<IndexKeyTarget> key_targets;
  std::unique_ptr<BoundExpr> canon_pred;
  if (!index.has_value()) {
    if (get.table->has_hidden_rowid || get.table->pk_col_indices.empty()) {
      return std::nullopt;
    }
    key_targets = MakePlainKeyTargets(get.table->pk_col_indices);
  } else {
    auto targets_opt = PrepareSecondaryIndexTargets(
        *get.table, get.table_index, *index, canon_conjunct_ptrs, catalog,
        &canon_pred);
    if (!targets_opt.has_value()) {
      return std::nullopt;
    }
    key_targets = std::move(*targets_opt);
  }

  if (filter_predicate != nullptr) {
    std::set<uint32_t> needed_table_cols(get.projected_col_indices.begin(),
                                         get.projected_col_indices.end());

    std::vector<std::optional<ExtractedPredicate>> extracted;
    extracted.reserve(conjuncts.size());

    struct TopOrInfo {
      size_t conjunct_idx = 0;
      std::vector<const BoundExpr*> disjuncts;
    };
    std::vector<TopOrInfo> top_ors;

    for (size_t i = 0; i < conjuncts.size(); ++i) {
      const BoundExpr* c = conjuncts[i].get();
      extracted.push_back(c ? TryExtractKeyPredicate(*c, get) : std::nullopt);

      if (c != nullptr && c->kind == BoundExprKind::BOOL &&
          static_cast<const BoundBoolExpr&>(*c).op == BoolOp::OR) {
        std::vector<const BoundExpr*> disjuncts;
        CollectOrDisjunctViews(c, &disjuncts);
        if (!disjuncts.empty() && disjuncts.size() <= kMaxIndexOrBranches) {
          top_ors.push_back(TopOrInfo{i, std::move(disjuncts)});
        }
      }
    }

    std::shared_ptr<const TableStats> tbl_stats;
    if (catalog) {
      tbl_stats = catalog.GetTableStats(get.table->table_id);
    }
    const bool has_stats = (tbl_stats != nullptr);

    auto accept_if_better = [&](std::optional<IndexCandidateEval> cand) {
      if (cand.has_value() &&
          (!best.has_value() ||
           IsBetterCostedCandidate(*cand, *best, has_stats))) {
        best = std::move(cand);
      }
    };

    accept_if_better(EvaluateSingleRangeCandidate(
        *get.table, index, key_targets, conjuncts, canon_conjunct_ptrs,
        canon_pred.get(), extracted, get, needed_table_cols, tbl_stats, catalog,
        cost_params, sel_cfg));

    for (const TopOrInfo& info : top_ors) {
      std::vector<std::vector<const BoundExpr*>> combos;
      combos.reserve(info.disjuncts.size());
      for (const BoundExpr* d : info.disjuncts) {
        combos.push_back({d});
      }
      accept_if_better(EvaluateMultiRangeCandidate(
          *get.table, index, key_targets, conjuncts, canon_conjunct_ptrs,
          canon_pred.get(), extracted, {info.conjunct_idx}, combos, get,
          needed_table_cols, tbl_stats, catalog, cost_params, sel_cfg));
    }
  }

  OrderedIndexCandidate result;
  if (best.has_value()) {
    result.spec = std::move(best->spec);

    std::vector<std::unique_ptr<BoundExpr>> residual;
    for (size_t i = 0; i < conjuncts.size(); ++i) {
      if (!best->consumed[i]) {
        residual.push_back(std::move(conjuncts[i]));
      }
    }
    result.residual_predicate = CombineAndConjuncts(std::move(residual));
  } else {
    // Full-index scan: one unconstrained `IndexScanRange{}` preserving any
    // non-redundant filter conjuncts above the scan (still eliminating
    // conjuncts provably implied by a partial index's `WHERE` predicate).
    result.spec.index = index;
    result.spec.ranges.emplace_back();
    if (filter_predicate != nullptr) {
      if (canon_pred != nullptr && !conjuncts.empty()) {
        std::vector<bool> full_consumed(conjuncts.size(), false);
        ConsumeConjunctsImpliedByPartialIndex(
            canon_pred.get(), conjuncts, canon_conjunct_ptrs, &full_consumed);
        std::vector<std::unique_ptr<BoundExpr>> residual;
        for (size_t i = 0; i < conjuncts.size(); ++i) {
          if (!full_consumed[i]) {
            residual.push_back(std::move(conjuncts[i]));
          }
        }
        result.residual_predicate = CombineAndConjuncts(std::move(residual));
      } else {
        result.residual_predicate = filter_predicate->Clone();
      }
    }
  }

  result.spec.scan_direction = scan_direction;
  result.spec.unique_nulls_first = unique_nulls_first;
  result.spec.is_covering = optimizer_detail::ComputeIsCovering(
      *get.table, result.spec, get.projected_col_indices);

  return result;
}

}  // namespace rocksql
