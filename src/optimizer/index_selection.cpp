// =============================================================================
// optimizer/index_selection.cpp — Stats-Aware Access-Path Costing & Selection
// =============================================================================
//
// Implements Pass 5 (`SelectIndexesInPlan` / `SelectIndexesInSubtree`) plus the
// covering-index detection helpers (`AreColumnsCoveredBySecondaryIndex`,
// `ComputeIsCovering`) shared with Pass 6 (`column_pruning.cpp`):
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

#include "binder/bound_expr_visitor.hpp"
#include "common/text_utils.hpp"
#include "function/scalar_function.hpp"
#include "optimizer/cost_model.hpp"
#include "optimizer/logical_properties.hpp"
#include "optimizer/selectivity_estimator.hpp"
#include "storage/key_codec.hpp"

namespace rocksql {

// =============================================================================
// Shared Secondary-Index Covering Helpers
// =============================================================================

namespace optimizer_detail {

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

bool ComputeIsCovering(const TableCatalogEntry& table, const IndexScanSpec& spec,
                       const std::vector<uint32_t>& projected_col_indices) {
  if (!spec.index.has_value()) {
    return false;
  }
  return AreColumnsCoveredBySecondaryIndex(table, *spec.index,
                                           projected_col_indices);
}

}  // namespace optimizer_detail

// =============================================================================
// Pass 5: Predicate Extraction, Candidate Scoring & Access-Path Rewriting
// =============================================================================

namespace {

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
    return CompareNonNullSqlValues(va, vb) == 0;
  }
  return BoundExprEquals(a, b);
}

// Safety caps on compile-time `OR` / `IN` multi-range expansion so massive
// lists fall back gracefully to `SeqScan` rather than blowing up plan size.
constexpr size_t kMaxIndexOrBranches = 1024;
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
struct ExtractedPredicate {
  uint32_t table_col_idx = 0;
  bool is_prefix_like = false;
  BinaryOp op = BinaryOp::EQ;
  std::unique_ptr<BoundExpr> bound_expr;
  std::optional<std::unique_ptr<BoundExpr>> like_upper_expr;
  bool exact_consumable = true;
};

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
    if (pat_const.value.IsNull() ||
        col_ref.return_type.id != TypeId::TEXT ||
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
    const std::string upper = KeyCodec::PrefixUpperBound(analysis.literal_prefix);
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
    norm_op = FlipComparison(bin.op);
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

// Flattens nested `BoolOp::OR` expressions into a flat list of disjunct views.
void CollectOrDisjunctViews(const BoundExpr* expr,
                            std::vector<const BoundExpr*>* out) {
  if (expr == nullptr) {
    return;
  }
  if (expr->kind == BoundExprKind::BOOL) {
    const auto& b = static_cast<const BoundBoolExpr&>(*expr);
    if (b.op == BoolOp::OR) {
      for (const auto& arg : b.args) {
        CollectOrDisjunctViews(arg.get(), out);
      }
      return;
    }
  }
  out->push_back(expr);
}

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
bool TightenLowerBound(std::optional<IndexKeyBound>* low,
                       const BoundExpr& expr, bool inclusive) {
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
    const int cmp = CompareNonNullSqlValues(new_val, cur_val);
    if (cmp > 0 || (cmp == 0 && !inclusive && (*low)->inclusive)) {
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
    const int cmp = CompareNonNullSqlValues(new_val, cur_val);
    if (cmp < 0 || (cmp == 0 && !inclusive && (*high)->inclusive)) {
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

struct SingleRangeExtraction {
  IndexScanRange range;
  std::vector<bool> consumed;
  size_t matched_prefix = 0;
  size_t eq_prefix_len = 0;
};

// Greedily extracts one `IndexScanRange` for `key_cols` from a flat list of
// normalized predicates (`extracted`), marking each consumed conjunct in
// `out.consumed`.
SingleRangeExtraction ExtractSingleRangeForKeyCols(
    const std::vector<uint32_t>& key_cols, bool unique_candidate,
    const std::vector<std::optional<ExtractedPredicate>>& extracted) {
  SingleRangeExtraction out;
  out.consumed.assign(extracted.size(), false);

  for (uint32_t key_col : key_cols) {
    const BoundExpr* eq_expr = nullptr;
    for (size_t i = 0; i < extracted.size(); ++i) {
      if (!extracted[i].has_value() || extracted[i]->is_prefix_like ||
          extracted[i]->table_col_idx != key_col ||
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
    // this column and stop matching deeper index key columns.
    for (size_t i = 0; i < extracted.size(); ++i) {
      if (!extracted[i].has_value() ||
          extracted[i]->table_col_idx != key_col) {
        continue;
      }

      if (extracted[i]->is_prefix_like) {
        const bool lo_ok = TightenLowerBound(
            &out.range.range_low, *extracted[i]->bound_expr, /*inclusive=*/true);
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
      !has_range && out.eq_prefix_len == key_cols.size() && unique_candidate;
  return out;
}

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
    const LogicalGet& get,
    const std::set<uint32_t>& parent_needed_table_cols,
    const std::optional<TableStats>& tbl_stats, const Catalog* catalog,
    const CostParameters& cost_params, SelectivityConfig sel_cfg = {}) {
  const bool all_points = eval->spec.AllPointLookups();
  eval->is_pk_point = eval->is_pk && all_points;
  eval->is_unique_point = !eval->is_pk && index.has_value() &&
                          index->is_unique && all_points;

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
    std::unordered_set<ColumnBinding> residual_bindings;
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
    eval->no_extra_lookup =
        optimizer_detail::AreColumnsCoveredBySecondaryIndex(table, *index,
                                                            needed_vec);
  }

  const double est_table_rows =
      tbl_stats.has_value()
          ? std::max(1.0, static_cast<double>(tbl_stats->row_count))
          : CostModel::kDefaultTableRows;
  const double sel = CostModel::EstimateIndexSpecSelectivity(
      table, eval->spec, catalog, sel_cfg);
  double est_rows = est_table_rows * sel;
  if (all_points) {
    est_rows = std::min(est_rows,
                        static_cast<double>(eval->spec.ranges.size()));
  }
  eval->est_scan_rows = est_rows;
  const double table_width =
      CostModel::EstimateTableRowWidthBytes(table, tbl_stats);
  const double index_width =
      CostModel::EstimateIndexKeyWidthBytes(table, eval->spec, tbl_stats);
  eval->est_cost = CostModel::EstimateIndexScanCost(
      est_rows, eval->no_extra_lookup, eval->spec.ranges.size(), cost_params,
      eval->is_pk_point, table_width, index_width);
}

// Evaluates a single-range index candidate from top-level non-OR `conjuncts`.
std::optional<IndexCandidateEval> EvaluateSingleRangeCandidate(
    const TableCatalogEntry& table,
    const std::optional<IndexCatalogEntry>& index,
    const std::vector<uint32_t>& key_cols,
    const std::vector<std::unique_ptr<BoundExpr>>& conjuncts,
    const std::vector<std::optional<ExtractedPredicate>>& extracted,
    const LogicalGet& get,
    const std::set<uint32_t>& parent_needed_table_cols,
    const std::optional<TableStats>& tbl_stats, const Catalog* catalog,
    const CostParameters& cost_params, SelectivityConfig sel_cfg = {}) {
  const bool unique_candidate = !index.has_value() || index->is_unique;
  SingleRangeExtraction ext =
      ExtractSingleRangeForKeyCols(key_cols, unique_candidate, extracted);
  if (ext.matched_prefix == 0) {
    return std::nullopt;
  }

  IndexCandidateEval eval;
  eval.spec.index = index;
  eval.spec.ranges.push_back(std::move(ext.range));
  eval.consumed = std::move(ext.consumed);
  eval.matched_prefix = ext.matched_prefix;
  eval.min_eq_prefix = ext.eq_prefix_len;
  eval.is_pk = !index.has_value();
  eval.tie_index_id = eval.is_pk ? 0u : index->index_id;

  FinalizeCandidateEval(&eval, table, index, conjuncts, get,
                        parent_needed_table_cols, tbl_stats, catalog,
                        cost_params, sel_cfg);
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
    const std::vector<uint32_t>& key_cols,
    const std::vector<std::unique_ptr<BoundExpr>>& conjuncts,
    const std::vector<std::optional<ExtractedPredicate>>& top_extracted,
    const std::vector<size_t>& or_conjunct_indices,
    const std::vector<std::vector<const BoundExpr*>>& branch_combos,
    const LogicalGet& get,
    const std::set<uint32_t>& parent_needed_table_cols,
    const std::optional<TableStats>& tbl_stats, const Catalog* catalog,
    const CostParameters& cost_params, SelectivityConfig sel_cfg = {}) {
  if (branch_combos.empty()) {
    return std::nullopt;
  }

  std::unordered_set<size_t> active_or_set(or_conjunct_indices.begin(),
                                           or_conjunct_indices.end());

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
        ExtractedPredicate copy;
        copy.table_col_idx = top_extracted[bi]->table_col_idx;
        copy.is_prefix_like = top_extracted[bi]->is_prefix_like;
        copy.op = top_extracted[bi]->op;
        copy.bound_expr = top_extracted[bi]->bound_expr
                              ? top_extracted[bi]->bound_expr->Clone()
                              : nullptr;
        if (top_extracted[bi]->like_upper_expr.has_value()) {
          copy.like_upper_expr =
              (*top_extracted[bi]->like_upper_expr)->Clone();
        }
        copy.exact_consumable = top_extracted[bi]->exact_consumable;
        merged_preds.push_back(std::move(copy));
      } else {
        merged_preds.push_back(std::nullopt);
      }
    }
    for (const BoundExpr* bc : branch_conjuncts) {
      merged_preds.push_back(bc ? TryExtractColPredicate(*bc, get)
                                : std::nullopt);
    }

    SingleRangeExtraction ext =
        ExtractSingleRangeForKeyCols(key_cols, unique_candidate, merged_preds);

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
                          cost_params, sel_cfg);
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

  eval.matched_prefix =
      (min_matched_prefix == std::numeric_limits<size_t>::max())
          ? 0
          : min_matched_prefix;
  eval.min_eq_prefix =
      (min_eq_prefix == std::numeric_limits<size_t>::max()) ? 0 : min_eq_prefix;

  FinalizeCandidateEval(&eval, table, index, conjuncts, get,
                        parent_needed_table_cols, tbl_stats, catalog,
                        cost_params, sel_cfg);
  return eval;
}

bool IsBetterM2RboCandidate(const IndexCandidateEval& a,
                            const IndexCandidateEval& b) noexcept {
  // Single-row PK point lookup always beats multi-range/non-unique scans.
  const bool a_single_pk = a.is_pk_point && a.spec.ranges.size() == 1;
  const bool b_single_pk = b.is_pk_point && b.spec.ranges.size() == 1;
  if (a_single_pk != b_single_pk) return a_single_pk;
  if (a.is_pk_point != b.is_pk_point) return a.is_pk_point;
  if (a.is_unique_point != b.is_unique_point) return a.is_unique_point;
  if (a.matched_prefix != b.matched_prefix) {
    return a.matched_prefix > b.matched_prefix;
  }
  if (a.no_extra_lookup != b.no_extra_lookup) return a.no_extra_lookup;
  if (a.min_eq_prefix != b.min_eq_prefix) {
    return a.min_eq_prefix > b.min_eq_prefix;
  }
  if (a.consumed_count != b.consumed_count) {
    return a.consumed_count > b.consumed_count;
  }
  if (a.spec.ranges.size() != b.spec.ranges.size()) {
    return a.spec.ranges.size() < b.spec.ranges.size();
  }
  if (a.is_pk != b.is_pk) return a.is_pk;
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

std::set<uint32_t> MapBindingsToTableCols(
    const std::unordered_set<ColumnBinding>& bindings, const LogicalGet& get) {
  std::set<uint32_t> out;
  for (const ColumnBinding& b : bindings) {
    if (b.table_index == get.table_index) {
      out.insert(b.column_index);
    }
  }
  return out;
}

std::unique_ptr<LogicalPlanNode> SelectBestIndexForGetFilter(
    std::unique_ptr<LogicalFilter> filter_owner,
    const std::unordered_set<ColumnBinding>* parent_needed_bindings,
    bool preserve_all_columns, const OptimizerContext& ctx) {
  if (!ctx.config.toggles.enable_indexscan) {
    return filter_owner;
  }
  const Catalog* catalog = ctx.catalog;
  const uint64_t snapshot_read_ts = ctx.snapshot_read_ts;
  const CostParameters& cost_params = ctx.config.cost;

  auto& get = static_cast<LogicalGet&>(*filter_owner->children[0]);
  if (get.table == nullptr || filter_owner->predicate == nullptr) {
    return filter_owner;
  }

  std::set<uint32_t> parent_needed_table_cols;
  if (preserve_all_columns || parent_needed_bindings == nullptr) {
    for (uint32_t col_idx : get.projected_col_indices) {
      parent_needed_table_cols.insert(col_idx);
    }
  } else {
    parent_needed_table_cols =
        MapBindingsToTableCols(*parent_needed_bindings, get);
  }

  std::vector<std::unique_ptr<BoundExpr>> conjuncts;
  FlattenAndConjuncts(filter_owner->predicate->Clone(), &conjuncts);

  std::vector<std::optional<ExtractedPredicate>> extracted;
  extracted.reserve(conjuncts.size());

  // Identify top-level `OR` conjuncts eligible for multi-range expansion.
  struct TopOrInfo {
    size_t conjunct_idx = 0;
    std::vector<const BoundExpr*> disjuncts;
  };
  std::vector<TopOrInfo> top_ors;

  for (size_t i = 0; i < conjuncts.size(); ++i) {
    const BoundExpr* c = conjuncts[i].get();
    extracted.push_back(c ? TryExtractColPredicate(*c, get) : std::nullopt);

    if (c != nullptr && c->kind == BoundExprKind::BOOL &&
        static_cast<const BoundBoolExpr&>(*c).op == BoolOp::OR) {
      std::vector<const BoundExpr*> disjuncts;
      CollectOrDisjunctViews(c, &disjuncts);
      if (!disjuncts.empty() && disjuncts.size() <= kMaxIndexOrBranches) {
        top_ors.push_back(TopOrInfo{i, std::move(disjuncts)});
      }
    }
  }

  std::optional<TableStats> tbl_stats;
  if (catalog != nullptr) {
    tbl_stats = catalog->GetTableStats(get.table->table_id);
  }
  const bool has_stats = tbl_stats.has_value();

  std::optional<IndexCandidateEval> best;
  auto accept_if_better = [&](std::optional<IndexCandidateEval> cand) {
    if (cand.has_value() &&
        (!best.has_value() ||
         IsBetterCostedCandidate(*cand, *best, has_stats))) {
      best = std::move(cand);
    }
  };

  std::vector<std::optional<IndexCatalogEntry>> visible_indexes;
  std::vector<IndexCandidateEval> distinct_single_range_cands;

  auto index_key_cols = [&](const std::optional<IndexCatalogEntry>& idx_opt)
      -> std::vector<uint32_t> {
    std::vector<uint32_t> key_cols;
    if (!idx_opt.has_value()) {
      if (!get.table->has_hidden_rowid && !get.table->pk_col_indices.empty()) {
        key_cols = get.table->pk_col_indices;
      }
    } else if (!idx_opt->key_columns.empty()) {
      key_cols.reserve(idx_opt->key_columns.size());
      for (const IndexColumnDef& kc : idx_opt->key_columns) {
        key_cols.push_back(kc.col_idx);
      }
    }
    return key_cols;
  };

  const SelectivityConfig sel_cfg = SelectivityConfigFrom(ctx.config);

  auto consider_index = [&](const std::optional<IndexCatalogEntry>& idx_opt) {
    std::vector<uint32_t> key_cols = index_key_cols(idx_opt);
    if (key_cols.empty()) {
      return;
    }
    visible_indexes.push_back(idx_opt);

    // 1. Baseline single-range candidate from top-level non-OR predicates.
    auto single_cand = EvaluateSingleRangeCandidate(
        *get.table, idx_opt, key_cols, conjuncts, extracted, get,
        parent_needed_table_cols, tbl_stats, catalog, cost_params, sel_cfg);
    if (single_cand.has_value()) {
      if (ctx.config.toggles.enable_multi_index_scan && !get.prefer_pk_order) {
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
          *get.table, idx_opt, key_cols, conjuncts, extracted,
          {info.conjunct_idx}, combos, get, parent_needed_table_cols,
          tbl_stats, catalog, cost_params, sel_cfg));
    }

    // 3. Bounded 2-OR cross-product candidates (`a IN (1, 2) AND b IN (10, 20)`
    //    on composite index `(a, b)` when `|D1| * |D2| <= 64`).
    if (key_cols.size() >= 2 && top_ors.size() >= 2) {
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
              *get.table, idx_opt, key_cols, conjuncts, extracted,
              {top_ors[i].conjunct_idx, top_ors[j].conjunct_idx}, combos, get,
              parent_needed_table_cols, tbl_stats, catalog, cost_params,
              sel_cfg));
        }
      }
    }
  };

  consider_index(std::nullopt);
  for (const IndexCatalogEntry& idx : get.table->indexes) {
    // MVCC index snapshot safety (`created_commit_ts`): skip any secondary
    // index backfilled strictly after the caller's snapshot
    // (`idx.created_commit_ts > snapshot_read_ts`), falling back to `SeqScan`
    // (or older indexes). Uncommitted indexes in the creating transaction's
    // own overlay carry `created_commit_ts == 0` so RYOW scans succeed.
    if (idx.created_commit_ts > snapshot_read_ts) {
      continue;
    }
    consider_index(idx);
  }

  // ---------------------------------------------------------------------------
  // Phase 4.5a Multi-Index Access Paths (`BITMAP_OR` & `BITMAP_AND`)
  // ---------------------------------------------------------------------------
  struct MultiIndexCandidateEval {
    MultiIndexCombineOp combine_op = MultiIndexCombineOp::BITMAP_OR;
    std::vector<IndexScanSpec> branches;
    std::vector<bool> consumed;
    std::unique_ptr<BoundExpr> fallback_predicate;
    double est_cost = 0.0;
  };
  std::optional<MultiIndexCandidateEval> best_multi;

  const double table_rows =
      has_stats ? std::max(1.0, static_cast<double>(tbl_stats->row_count))
                : CostModel::kDefaultTableRows;
  const double table_width =
      CostModel::EstimateTableRowWidthBytes(*get.table, tbl_stats);

  if (ctx.config.toggles.enable_multi_index_scan && !get.prefer_pk_order &&
      visible_indexes.size() >= 2) {
    constexpr size_t kMaxMultiIndexBranches = 8;

    // Fault & volatility short-circuit boundary: mirror
    // `MayRaiseRuntimeErrorAllowingParam` so bare `$n` parameters remain
    // eligible for prepared-statement `MultiIndexScan`, while any faulting
    // arithmetic/cast/regex/scalar-func or `VOLATILE`/subquery expression
    // blocks eager branch evaluation and blocks consuming later conjuncts past
    // an earlier unsafe top-level conjunct.
    auto expr_may_fault_or_volatile = [](const BoundExpr* expr) noexcept {
      if (expr == nullptr) {
        return false;
      }
      if (optimizer_detail::ExprHasVolatileOrSubquery(expr)) {
        return true;
      }
      return AnyBoundExpr(*expr, [](const BoundExpr& node) {
        if (node.kind == BoundExprKind::SUBQUERY ||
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
                 op == BinaryOp::REGEX_IMATCH ||
                 op == BinaryOp::REGEX_NOT_IMATCH ||
                 op == BinaryOp::JSON_PATH || op == BinaryOp::JSON_PATH_TEXT ||
                 op == BinaryOp::JSON_EXISTS_ANY ||
                 op == BinaryOp::JSON_EXISTS_ALL ||
                 op == BinaryOp::JSON_DELETE_PATH;
        }
        return false;
      });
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
      std::unordered_set<ColumnBinding> residual_bindings;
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
    // and `EstimateLogicalAndConjunctsSelectivity` leverage Phase 4.3a extended
    // stats (`mcv`, `dependencies`) and exponential backoff.
    LogicalColumnStatMap full_logical_stats;
    full_logical_stats.reserve(get.table->columns.size());
    for (uint32_t c = 0; c < static_cast<uint32_t>(get.table->columns.size());
         ++c) {
      ColumnStatSource src;
      src.col_type = get.table->columns[c].type;
      src.table_stats = tbl_stats;
      if (tbl_stats.has_value()) {
        for (const ColumnStats& cs : tbl_stats->column_stats) {
          if (cs.col_id == get.table->columns[c].col_id) {
            src.col_stats = cs;
            break;
          }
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
          sub_ext.push_back(sc ? TryExtractColPredicate(*sc, get)
                               : std::nullopt);
        }

        std::optional<IndexCandidateEval> best_d;
        for (const auto& idx_opt : visible_indexes) {
          auto key_cols = index_key_cols(idx_opt);
          auto cand = EvaluateSingleRangeCandidate(
              *get.table, idx_opt, key_cols, sub_conjs, sub_ext, get,
              parent_needed_table_cols, tbl_stats, catalog, cost_params,
              sel_cfg);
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
        const uint64_t ikey = best_d->spec.index.has_value()
                                  ? static_cast<uint64_t>(
                                        best_d->spec.index->index_id)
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
    std::vector<const IndexCandidateEval*> and_pool;
    for (const auto& c : distinct_single_range_cands) {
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
        and_pool.push_back(&c);
      }
    }
    if (and_pool.size() >= 2) {
      std::sort(and_pool.begin(), and_pool.end(),
                [](const IndexCandidateEval* a, const IndexCandidateEval* b) {
                  return a->est_scan_rows < b->est_scan_rows;
                });
      if (and_pool.size() > 6) {
        and_pool.resize(6);
      }

      auto eval_and_tuple = [&](const std::vector<size_t>& idxs) {
        std::vector<bool> combined_cons(conjuncts.size(), false);
        double best_single_sel = 1.0;
        for (size_t pi : idxs) {
          const IndexCandidateEval& c = *and_pool[pi];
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
          IndexScanSpec sp = and_pool[pi]->spec.Clone();
          sp.is_covering = false;
          branch_range_counts.push_back(sp.ranges.size());
          branches.push_back(std::move(sp));
          branch_rows.push_back(and_pool[pi]->est_scan_rows);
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

  // Compare `SeqScan` vs best single-index vs best `MultiIndexScan`.
  const double seq_cost =
      CostModel::EstimateSeqScanCost(table_rows, cost_params, table_width,
                                     ctx.config.max_parallel_workers) +
      (ctx.config.toggles.enable_seqscan ? 0.0 : cost_params.disable_cost);

  const double best_single_cost =
      best.has_value() ? best->est_cost : std::numeric_limits<double>::infinity();

  if (best_multi.has_value() && best_multi->est_cost < seq_cost &&
      best_multi->est_cost < best_single_cost) {
    std::vector<BoundCheckConstraint> carried_checks;
    carried_checks.reserve(get.check_constraints.size());
    for (const BoundCheckConstraint& chk : get.check_constraints) {
      carried_checks.push_back(chk.Clone());
    }
    auto multi_scan = std::make_unique<LogicalMultiIndexScan>(
        get.table, best_multi->combine_op, std::move(best_multi->branches),
        get.projected_col_indices, get.schema, get.table_index,
        std::move(carried_checks), std::move(best_multi->fallback_predicate));

    if (ctx.stats != nullptr) {
      ++ctx.stats->multi_index_scans_selected;
    }

    std::vector<std::unique_ptr<BoundExpr>> residual;
    for (size_t i = 0; i < conjuncts.size(); ++i) {
      if (!best_multi->consumed[i]) {
        residual.push_back(std::move(conjuncts[i]));
      }
    }
    if (residual.empty()) {
      return multi_scan;
    }
    filter_owner->predicate = CombineAndConjuncts(std::move(residual));
    filter_owner->children[0] = std::move(multi_scan);
    filter_owner->schema = filter_owner->children[0]->schema;
    filter_owner->bindings = filter_owner->children[0]->bindings;
    return filter_owner;
  }

  if (!best.has_value()) {
    return filter_owner;
  }

  // Cost-based SeqScan vs IndexScan cutoff when TableStats is available:
  // compare width- and parallel-aware `SeqScan` vs `IndexScan`, while always
  // keeping single-row PK point lookups (`est_rows <= 1`).
  if (has_stats) {
    const bool always_prefer_pk =
        best->is_pk_point && best->spec.ranges.size() == 1 &&
        best->est_scan_rows <= 1.0;
    if (!always_prefer_pk && best->est_cost > seq_cost) {
      return filter_owner;
    }
  }

  // Preserve `get.table_index` and optimizer-only `check_constraints` metadata.
  std::vector<BoundCheckConstraint> carried_checks;
  carried_checks.reserve(get.check_constraints.size());
  for (const BoundCheckConstraint& chk : get.check_constraints) {
    carried_checks.push_back(chk.Clone());
  }
  auto index_scan = std::make_unique<LogicalIndexScan>(
      get.table, std::move(best->spec), get.projected_col_indices, get.schema,
      get.table_index, std::move(carried_checks));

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
  filter_owner->schema = filter_owner->children[0]->schema;
  filter_owner->bindings = filter_owner->children[0]->bindings;
  return filter_owner;
}

// =============================================================================
// Index Nested Loop Join (INLJ) Candidate Extraction & CBO Selection
// =============================================================================

// Lightweight snapshot of an eligible inner base-table subtree (`LogicalGet`
// wrapped by zero or more non-volatile, fault-free `LogicalFilter`s) captured
// BEFORE Pass 5 transforms the inner side into a standalone `LogicalIndexScan`.
struct InljInnerSnapshot {
  std::shared_ptr<const TableCatalogEntry> table;
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;
  std::vector<uint32_t> projected_col_indices;
  std::vector<ColumnSchema> schema;
  std::vector<std::unique_ptr<BoundExpr>> local_conjuncts;
};

bool ExprHasVolatileOrFault(const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return false;
  }
  if (optimizer_detail::MayRaiseRuntimeError(expr)) {
    return true;
  }
  bool has_volatile = false;
  VisitBoundExpr(*expr, [&has_volatile](const BoundExpr& node) -> VisitControl {
    if (node.kind == BoundExprKind::SCALAR_FUNC) {
      const auto& sf = static_cast<const BoundScalarFuncExpr&>(node);
      if (sf.func == nullptr ||
          sf.func->volatility == FunctionVolatility::VOLATILE) {
        has_volatile = true;
        return VisitControl::STOP;
      }
    }
    return VisitControl::CONTINUE;
  });
  return has_volatile;
}

std::optional<InljInnerSnapshot> TrySnapshotInljInner(
    const LogicalPlanNode& inner_node) {
  std::vector<const BoundExpr*> filter_preds;
  const LogicalPlanNode* cur = &inner_node;

  while (cur != nullptr && cur->kind == LogicalPlanKind::FILTER) {
    const auto& f = static_cast<const LogicalFilter&>(*cur);
    if (f.children.empty() || f.children[0] == nullptr) {
      return std::nullopt;
    }
    // Reject unwrapping volatile or fault-bearing inner filters because
    // per-outer-row probing alters evaluation multiplicity (0 on empty/NULL
    // outer keys, N on repeated outer rows).
    if (ExprHasVolatileOrFault(f.predicate.get())) {
      return std::nullopt;
    }
    if (f.predicate != nullptr) {
      filter_preds.push_back(f.predicate.get());
    }
    cur = f.children[0].get();
  }

  if (cur == nullptr || cur->kind != LogicalPlanKind::GET) {
    return std::nullopt;
  }

  const auto& get = static_cast<const LogicalGet&>(*cur);
  if (get.table == nullptr) {
    return std::nullopt;
  }

  InljInnerSnapshot snap;
  snap.table = get.table;
  snap.table_index = get.table_index;
  snap.projected_col_indices = get.projected_col_indices;
  snap.schema = get.schema;
  for (const BoundExpr* pred : filter_preds) {
    FlattenAndConjuncts(pred->Clone(), &snap.local_conjuncts);
  }
  return snap;
}

// Returns true iff `expr` is a valid INLJ index lookup bound expression:
// references zero inner columns, no aggregates/subqueries/volatile functions,
// and only outer `ColumnBinding`s or scan-invariant expressions. Sets
// `*out_uses_outer = true` when at least one outer column binding is referenced.
bool IsValidInljBoundExpr(
    const BoundExpr& expr,
    const std::unordered_set<ColumnBinding>& outer_bindings,
    uint64_t inner_table_index, bool* out_uses_outer) noexcept {
  bool valid = true;
  bool uses_outer = false;

  VisitBoundExpr(expr, [&](const BoundExpr& node) -> VisitControl {
    switch (node.kind) {
      case BoundExprKind::COLUMN_REF: {
        const auto& ref = static_cast<const BoundColumnRefExpr&>(node);
        if (!ref.binding.IsValid() ||
            ref.binding.table_index == inner_table_index ||
            !outer_bindings.contains(ref.binding)) {
          valid = false;
          return VisitControl::STOP;
        }
        uses_outer = true;
        return VisitControl::CONTINUE;
      }

      case BoundExprKind::AGGREGATE:
      case BoundExprKind::GROUPING_FUNC:
      case BoundExprKind::WINDOW:
      case BoundExprKind::SUBQUERY:
        valid = false;
        return VisitControl::STOP;

      case BoundExprKind::SCALAR_FUNC: {
        const auto& sf = static_cast<const BoundScalarFuncExpr&>(node);
        if (sf.func == nullptr ||
            sf.func->volatility == FunctionVolatility::VOLATILE) {
          valid = false;
          return VisitControl::STOP;
        }
        return VisitControl::CONTINUE;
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
        return VisitControl::CONTINUE;
    }

    valid = false;
    return VisitControl::STOP;
  });

  if (out_uses_outer != nullptr) {
    *out_uses_outer = valid && uses_outer;
  }
  return valid;
}

struct InljExtractedPred {
  ExtractedPredicate pred;
  bool uses_outer_binding = false;
};

std::optional<InljExtractedPred> TryExtractInljPredicate(
    const BoundExpr& expr, const InljInnerSnapshot& inner,
    const std::unordered_set<ColumnBinding>& outer_bindings) {
  if (expr.kind != BoundExprKind::BINARY || inner.table == nullptr) {
    return std::nullopt;
  }

  const auto& bin = static_cast<const BoundBinaryExpr&>(expr);
  if (bin.left == nullptr || bin.right == nullptr) {
    return std::nullopt;
  }

  // Handle constant prefix `LIKE` on inner text columns (combines cleanly with
  // an outer equality prefix on composite indexes such as `(tenant_id, name)`).
  if (bin.op == BinaryOp::LIKE) {
    LogicalGet synthetic_get(inner.table, inner.projected_col_indices,
                             inner.schema, inner.table_index);
    auto like_pred = TryExtractColPredicate(expr, synthetic_get);
    if (!like_pred.has_value()) {
      return std::nullopt;
    }
    return InljExtractedPred{std::move(*like_pred),
                             /*uses_outer_binding=*/false};
  }

  if (!IsRangeOrEqOp(bin.op)) {
    return std::nullopt;
  }

  const BoundColumnRefExpr* inner_col = nullptr;
  const BoundExpr* bound_expr = nullptr;
  BinaryOp norm_op = bin.op;
  bool uses_outer = false;

  auto is_inner_col_ref = [&](const BoundExpr* e) -> const BoundColumnRefExpr* {
    if (e == nullptr || e->kind != BoundExprKind::COLUMN_REF) {
      return nullptr;
    }
    const auto* ref = static_cast<const BoundColumnRefExpr*>(e);
    if (!ref->binding.IsValid() ||
        ref->binding.table_index != inner.table_index) {
      return nullptr;
    }
    return ref;
  };

  if (const auto* lc = is_inner_col_ref(bin.left.get());
      lc != nullptr &&
      IsValidInljBoundExpr(*bin.right, outer_bindings, inner.table_index,
                           &uses_outer)) {
    inner_col = lc;
    bound_expr = bin.right.get();
  } else if (const auto* rc = is_inner_col_ref(bin.right.get());
             rc != nullptr &&
             IsValidInljBoundExpr(*bin.left, outer_bindings, inner.table_index,
                                  &uses_outer)) {
    inner_col = rc;
    bound_expr = bin.left.get();
    norm_op = FlipComparison(bin.op);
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

  if (inner_col->return_type != bound_expr->return_type) {
    return std::nullopt;
  }

  const uint32_t table_col_idx = inner_col->binding.column_index;
  if (table_col_idx >= inner.table->columns.size() ||
      IsHiddenRowIdColumn(*inner.table, table_col_idx) ||
      inner.table->columns[table_col_idx].type != inner_col->return_type) {
    return std::nullopt;
  }

  InljExtractedPred out;
  out.pred.table_col_idx = table_col_idx;
  out.pred.is_prefix_like = false;
  out.pred.op = norm_op;
  out.pred.bound_expr = bound_expr->Clone();
  out.pred.exact_consumable = true;
  out.uses_outer_binding = uses_outer;
  return out;
}

struct InljCandidateResult {
  JoinType effective_join_type = JoinType::INNER;
  bool output_outer_first = true;
  IndexScanSpec inner_spec;
  std::unique_ptr<BoundExpr> inner_residual_filter;
  std::unique_ptr<BoundExpr> residual_condition;
  double estimated_out_rows = 0.0;
  double estimated_cost = 0.0;
};

std::optional<InljCandidateResult> BuildBestInljCandidate(
    JoinType effective_jt, bool output_outer_first,
    const CostEstimate& outer_est,
    const std::unordered_set<ColumnBinding>& outer_bindings,
    const InljInnerSnapshot& inner, const BoundExpr* join_condition,
    const std::set<uint32_t>& parent_needed_inner_cols,
    const OptimizerContext& ctx,
    std::optional<double> override_out_rows = std::nullopt) {
  const Catalog* catalog = ctx.catalog;
  const uint64_t snapshot_read_ts = ctx.snapshot_read_ts;
  const CostParameters& cost_params = ctx.config.cost;
  if (inner.table == nullptr) {
    return std::nullopt;
  }

  struct TaggedConjunct {
    const BoundExpr* expr = nullptr;
    bool from_inner_local = false;
  };

  std::vector<TaggedConjunct> tagged;
  std::vector<const BoundExpr*> join_views;
  CollectAndConjunctViews(join_condition, &join_views);
  tagged.reserve(join_views.size() + inner.local_conjuncts.size());
  for (const BoundExpr* c : join_views) {
    if (c != nullptr) {
      tagged.push_back(TaggedConjunct{c, /*from_inner_local=*/false});
    }
  }
  for (const auto& c : inner.local_conjuncts) {
    if (c != nullptr) {
      tagged.push_back(TaggedConjunct{c.get(), /*from_inner_local=*/true});
    }
  }

  std::vector<std::optional<InljExtractedPred>> inlj_preds;
  inlj_preds.reserve(tagged.size());
  for (const TaggedConjunct& tc : tagged) {
    inlj_preds.push_back(TryExtractInljPredicate(*tc.expr, inner, outer_bindings));
  }

  std::optional<InljCandidateResult> best;

  auto consider_index = [&](const std::optional<IndexCatalogEntry>& idx_opt) {
    std::vector<uint32_t> key_cols;
    if (!idx_opt.has_value()) {
      if (inner.table->has_hidden_rowid || inner.table->pk_col_indices.empty()) {
        return;
      }
      key_cols = inner.table->pk_col_indices;
    } else {
      if (idx_opt->key_columns.empty()) {
        return;
      }
      key_cols.reserve(idx_opt->key_columns.size());
      for (const IndexColumnDef& kc : idx_opt->key_columns) {
        key_cols.push_back(kc.col_idx);
      }
    }

    // Clone extracted predicates into the shared single-range extractor while
    // tracking which conjuncts depend on `outer_bindings`.
    std::vector<std::optional<ExtractedPredicate>> flat_preds;
    flat_preds.reserve(inlj_preds.size());
    for (const auto& ip : inlj_preds) {
      if (ip.has_value()) {
        ExtractedPredicate copy;
        copy.table_col_idx = ip->pred.table_col_idx;
        copy.is_prefix_like = ip->pred.is_prefix_like;
        copy.op = ip->pred.op;
        copy.bound_expr =
            ip->pred.bound_expr ? ip->pred.bound_expr->Clone() : nullptr;
        if (ip->pred.like_upper_expr.has_value()) {
          copy.like_upper_expr = (*ip->pred.like_upper_expr)->Clone();
        }
        copy.exact_consumable = ip->pred.exact_consumable;
        flat_preds.push_back(std::move(copy));
      } else {
        flat_preds.push_back(std::nullopt);
      }
    }

    const bool unique_candidate = !idx_opt.has_value() || idx_opt->is_unique;
    SingleRangeExtraction ext =
        ExtractSingleRangeForKeyCols(key_cols, unique_candidate, flat_preds);
    if (ext.matched_prefix == 0) {
      return;
    }

    // Mandatory outer-dependency invariant: at least ONE matched index key
    // predicate MUST reference an outer column binding. Static-only inner
    // filters belong on a standalone `LogicalIndexScan` + `HashJoin`.
    bool any_outer_key = false;
    for (size_t i = 0; i < ext.consumed.size(); ++i) {
      if (ext.consumed[i] && inlj_preds[i].has_value() &&
          inlj_preds[i]->uses_outer_binding) {
        any_outer_key = true;
        break;
      }
    }
    if (!any_outer_key) {
      // Also check non-exact matched expressions directly inside `ext.range`.
      std::unordered_set<ColumnBinding> range_refs;
      for (const auto& e : ext.range.eq_prefix_exprs) {
        CollectReferencedBindings(e.get(), &range_refs);
      }
      if (ext.range.range_low.has_value()) {
        CollectReferencedBindings(ext.range.range_low->expr.get(), &range_refs);
      }
      if (ext.range.range_high.has_value()) {
        CollectReferencedBindings(ext.range.range_high->expr.get(),
                                  &range_refs);
      }
      for (const ColumnBinding& b : range_refs) {
        if (outer_bindings.contains(b)) {
          any_outer_key = true;
          break;
        }
      }
    }
    if (!any_outer_key) {
      return;
    }

    // Partition unconsumed conjuncts into `inner_residual_filter` vs
    // `residual_condition`, explicitly routing zero-binding conjuncts by origin
    // so constant/param/uncorrelated conjuncts are never dropped.
    std::vector<std::unique_ptr<BoundExpr>> inner_res_list;
    std::vector<std::unique_ptr<BoundExpr>> join_res_list;
    std::set<uint32_t> needed_inner_cols = parent_needed_inner_cols;

    for (size_t i = 0; i < tagged.size(); ++i) {
      if (ext.consumed[i]) {
        continue;
      }
      std::unordered_set<ColumnBinding> refs;
      CollectReferencedBindings(tagged[i].expr, &refs);

      bool refs_outer = false;
      bool refs_inner = false;
      for (const ColumnBinding& b : refs) {
        if (b.table_index == inner.table_index) {
          refs_inner = true;
          needed_inner_cols.insert(b.column_index);
        } else {
          refs_outer = true;
        }
      }

      if (!refs_outer && (refs_inner || tagged[i].from_inner_local)) {
        inner_res_list.push_back(tagged[i].expr->Clone());
      } else {
        join_res_list.push_back(tagged[i].expr->Clone());
      }
    }

    IndexScanSpec spec;
    spec.index = idx_opt;
    spec.ranges.push_back(std::move(ext.range));

    bool no_extra_lookup = true;
    if (idx_opt.has_value()) {
      std::vector<uint32_t> needed_vec(needed_inner_cols.begin(),
                                       needed_inner_cols.end());
      no_extra_lookup = optimizer_detail::AreColumnsCoveredBySecondaryIndex(
          *inner.table, *idx_opt, needed_vec);
      spec.is_covering = no_extra_lookup;
    }

    const double per_probe_rows = CostModel::EstimateInljPerProbeRows(
        *inner.table, spec, catalog, SelectivityConfigFrom(ctx.config));

    double out_rows = 0.0;
    if (override_out_rows.has_value()) {
      out_rows = *override_out_rows;
    } else {
      double matched = outer_est.rows * per_probe_rows;
      if (!inner_res_list.empty() || !join_res_list.empty()) {
        matched *= std::pow(CostModel::kDefaultOtherSelectivity,
                            static_cast<double>(inner_res_list.size() +
                                                join_res_list.size()));
      }
      if (effective_jt == JoinType::LEFT) {
        out_rows = std::max(outer_est.rows, matched);
      } else if (effective_jt == JoinType::SEMI) {
        out_rows = std::min(outer_est.rows, std::max(0.0, matched));
      } else if (effective_jt == JoinType::ANTI) {
        out_rows =
            std::max(0.0, outer_est.rows -
                              std::min(outer_est.rows, std::max(0.0, matched)));
      } else {
        out_rows = matched;
      }
    }

    const bool has_residual = !inner_res_list.empty() || !join_res_list.empty();
    const std::optional<TableStats> inner_tbl_stats =
        (catalog != nullptr) ? catalog->GetTableStats(inner.table->table_id)
                             : std::nullopt;
    const double inner_table_width =
        CostModel::EstimateTableRowWidthBytes(*inner.table, inner_tbl_stats);
    const double inner_index_width = CostModel::EstimateIndexKeyWidthBytes(
        *inner.table, spec, inner_tbl_stats);
    const double cost = CostModel::EstimateInljCost(
        outer_est, per_probe_rows, no_extra_lookup, spec.ranges.size(),
        out_rows, has_residual, cost_params, inner_table_width,
        inner_index_width);

    if (!best.has_value() || cost < best->estimated_cost) {
      InljCandidateResult cand;
      cand.effective_join_type = effective_jt;
      cand.output_outer_first = output_outer_first;
      cand.inner_spec = std::move(spec);
      cand.inner_residual_filter =
          CombineAndConjuncts(std::move(inner_res_list));
      cand.residual_condition = CombineAndConjuncts(std::move(join_res_list));
      cand.estimated_out_rows = out_rows;
      cand.estimated_cost = cost;
      best = std::move(cand);
    }
  };

  consider_index(std::nullopt);
  for (const IndexCatalogEntry& idx : inner.table->indexes) {
    // Strictly enforce MVCC index visibility (`idx.created_commit_ts <=
    // snapshot_read_ts`) so older snapshots never probe post-snapshot indexes.
    if (idx.created_commit_ts > snapshot_read_ts) {
      continue;
    }
    consider_index(idx);
  }

  return best;
}

// Computes a toggle-aware baseline join cost for INLJ comparison in
// `SelectIndexesInSubtree`:
//   - `CostModel::EstimateLogicalPlan(*join.children[i], ctx)` already charges
//     `+disable_cost` on any `LogicalGet` leaf when `!enable_seqscan`.
//   - When `enable_hashjoin == true`, delegates directly to
//     `CostModel::EstimateLogicalPlan(join, ctx)`.
//   - When `!enable_hashjoin`, prices baseline join via
//     `CostModel::EstimateLogicalJoinBaseline` so a disabled `HashJoin` never
//     wrongly rejects a legal, enabled `INLJ`.
CostEstimate EstimateJoinBaselineForInlj(const LogicalJoin& join,
                                         const OptimizerContext& ctx,
                                         CostEstimate* out_left_est,
                                         CostEstimate* out_right_est) {
  LogicalPropertyDeriver deriver(ctx.catalog, ctx.snapshot_read_ts,
                                 ctx.cte_props,
                                 SelectivityConfigFrom(ctx.config));
  (void)deriver.Derive(join);
  OptimizerContext eval_ctx = ctx;
  eval_ctx.logical_props = &deriver;

  const CostEstimate l_est =
      CostModel::EstimateLogicalPlan(*join.children[0], eval_ctx);
  const CostEstimate r_est =
      CostModel::EstimateLogicalPlan(*join.children[1], eval_ctx);

  if (out_left_est != nullptr) {
    *out_left_est = l_est;
  }
  if (out_right_est != nullptr) {
    *out_right_est = r_est;
  }

  if (eval_ctx.config.toggles.enable_hashjoin) {
    return CostModel::EstimateLogicalPlan(join, eval_ctx);
  }

  LogicalColumnStatMap combined_stats =
      deriver.Derive(*join.children[0]).column_stats;
  const LogicalColumnStatMap& r_stats =
      deriver.Derive(*join.children[1]).column_stats;
  for (const auto& [b, src] : r_stats) {
    combined_stats.emplace(b, src);
  }

  const std::unordered_set<ColumnBinding> left_bindings(
      join.children[0]->bindings.begin(), join.children[0]->bindings.end());
  const std::unordered_set<ColumnBinding> right_bindings(
      join.children[1]->bindings.begin(), join.children[1]->bindings.end());

  bool has_equi = false;
  bool has_null_safe_equi = false;
  if (join.join_type != JoinType::CROSS && join.condition != nullptr) {
    std::vector<const BoundExpr*> conjuncts;
    CollectAndConjunctViews(join.condition.get(), &conjuncts);
    for (const BoundExpr* c : conjuncts) {
      if (c == nullptr || c->kind != BoundExprKind::BINARY) {
        continue;
      }
      const auto& bin = static_cast<const BoundBinaryExpr&>(*c);
      if (bin.op != BinaryOp::EQ && bin.op != BinaryOp::IS_NOT_DISTINCT_FROM) {
        continue;
      }
      std::unordered_set<ColumnBinding> lset;
      std::unordered_set<ColumnBinding> rset;
      CollectReferencedBindings(bin.left.get(), &lset);
      CollectReferencedBindings(bin.right.get(), &rset);
      auto all_in = [](const std::unordered_set<ColumnBinding>& refs,
                       const std::unordered_set<ColumnBinding>& side) {
        return !refs.empty() &&
               std::all_of(refs.begin(), refs.end(),
                           [&](const ColumnBinding& b) {
                             return side.contains(b);
                           });
      };
      if ((all_in(lset, left_bindings) && all_in(rset, right_bindings)) ||
          (all_in(lset, right_bindings) && all_in(rset, left_bindings))) {
        has_equi = true;
        if (bin.op == BinaryOp::IS_NOT_DISTINCT_FROM) {
          has_null_safe_equi = true;
        }
      }
    }
  }

  JoinCostContext join_ctx;
  join_ctx.catalog = ctx.catalog;
  join_ctx.snapshot_read_ts = ctx.snapshot_read_ts;
  join_ctx.work_mem_bytes = ctx.config.work_mem_bytes;
  join_ctx.max_parallel_workers = ctx.config.max_parallel_workers;
  const LogicalProperties& l_props = deriver.Derive(*join.children[0]);
  const LogicalProperties& r_props = deriver.Derive(*join.children[1]);
  join_ctx.left_width_bytes = CostModel::EstimateSchemaRowWidthBytes(
      join.children[0]->schema, join.children[0]->bindings,
      l_props.column_stats);
  join_ctx.right_width_bytes = CostModel::EstimateSchemaRowWidthBytes(
      join.children[1]->schema, join.children[1]->bindings,
      r_props.column_stats);
  join_ctx.left_parallel_eligible =
      CostModel::LogicalSubtreeHasParallelSource(*join.children[0], &eval_ctx);
  join_ctx.right_parallel_eligible =
      CostModel::LogicalSubtreeHasParallelSource(*join.children[1], &eval_ctx);
  return CostModel::EstimateLogicalJoinBaseline(
      join.join_type, l_est, r_est, join.condition.get(), combined_stats,
      has_equi, ctx.config, has_null_safe_equi, &join_ctx);
}

// Recursively selects the cheapest access path (`LogicalIndexScan` vs
// `LogicalGet`) for `Filter(Get)` subtrees while propagating
// `parent_needed_bindings` down to accurately evaluate covering-index
// eligibility.
std::unique_ptr<LogicalPlanNode> SelectIndexesInSubtree(
    std::unique_ptr<LogicalPlanNode> node,
    const std::unordered_set<ColumnBinding>* parent_needed_bindings,
    bool preserve_all_columns, const OptimizerContext& ctx) {
  if (node == nullptr) {
    return nullptr;
  }

  switch (node->kind) {
    case LogicalPlanKind::PROJECTION: {
      auto& proj = static_cast<LogicalProjection&>(*node);
      std::unordered_set<ColumnBinding> needed;
      for (const auto& expr : proj.expressions) {
        CollectReferencedBindings(expr.get(), &needed);
      }
      if (!proj.children.empty()) {
        proj.children[0] = SelectIndexesInSubtree(
            std::move(proj.children[0]), &needed, false, ctx);
      }
      return node;
    }

    case LogicalPlanKind::SUBQUERY: {
      auto& sub = static_cast<LogicalSubquery&>(*node);
      if (!sub.children.empty() && sub.children[0] != nullptr) {
        if (parent_needed_bindings != nullptr &&
            sub.bindings.size() == sub.children[0]->bindings.size()) {
          std::unordered_set<ColumnBinding> inner_needed;
          for (size_t i = 0; i < sub.bindings.size(); ++i) {
            if (parent_needed_bindings->contains(sub.bindings[i])) {
              inner_needed.insert(sub.children[0]->bindings[i]);
            }
          }
          sub.children[0] = SelectIndexesInSubtree(
              std::move(sub.children[0]), &inner_needed, preserve_all_columns,
              ctx);
        } else {
          sub.children[0] = SelectIndexesInSubtree(
              std::move(sub.children[0]), nullptr, preserve_all_columns, ctx);
        }
      }
      return node;
    }

    case LogicalPlanKind::AGGREGATE: {
      auto& agg = static_cast<LogicalAggregate&>(*node);
      std::unordered_set<ColumnBinding> needed;
      for (const auto& gb : agg.group_by) {
        CollectReferencedBindings(gb.get(), &needed);
      }
      for (const auto& a : agg.aggregates) {
        CollectReferencedBindings(a.get(), &needed);
      }
      if (!agg.children.empty()) {
        agg.children[0] = SelectIndexesInSubtree(
            std::move(agg.children[0]), &needed, false, ctx);
      }
      return node;
    }

    case LogicalPlanKind::SORT: {
      auto& sort = static_cast<LogicalSort&>(*node);
      std::unordered_set<ColumnBinding> needed;
      if (parent_needed_bindings != nullptr) {
        needed = *parent_needed_bindings;
      }
      for (const auto& ob : sort.order_by) {
        CollectReferencedBindings(ob.expr.get(), &needed);
      }
      if (!sort.children.empty()) {
        sort.children[0] = SelectIndexesInSubtree(
            std::move(sort.children[0]),
            parent_needed_bindings != nullptr ? &needed : nullptr,
            preserve_all_columns, ctx);
      }
      return node;
    }

    case LogicalPlanKind::WINDOW: {
      auto& win = static_cast<LogicalWindow&>(*node);
      std::unordered_set<ColumnBinding> needed;
      if (parent_needed_bindings != nullptr) {
        needed = *parent_needed_bindings;
      }
      for (const auto& p : win.partition_by) {
        CollectReferencedBindings(p.get(), &needed);
      }
      for (const auto& ob : win.order_by) {
        CollectReferencedBindings(ob.expr.get(), &needed);
      }
      for (const auto& w : win.windows) {
        CollectReferencedBindings(w.get(), &needed);
      }
      if (!win.children.empty() && win.children[0] != nullptr) {
        win.children[0] = SelectIndexesInSubtree(
            std::move(win.children[0]),
            parent_needed_bindings != nullptr ? &needed : nullptr,
            preserve_all_columns, ctx);
      }
      return node;
    }

    case LogicalPlanKind::PARTITIONED_TOP_N: {
      auto& ptn = static_cast<LogicalPartitionedTopN&>(*node);
      std::unordered_set<ColumnBinding> needed;
      if (parent_needed_bindings != nullptr) {
        needed = *parent_needed_bindings;
      }
      for (const auto& p : ptn.partition_by) {
        CollectReferencedBindings(p.get(), &needed);
      }
      for (const auto& ob : ptn.order_by) {
        CollectReferencedBindings(ob.expr.get(), &needed);
      }
      if (!ptn.children.empty() && ptn.children[0] != nullptr) {
        ptn.children[0] = SelectIndexesInSubtree(
            std::move(ptn.children[0]),
            parent_needed_bindings != nullptr ? &needed : nullptr,
            preserve_all_columns, ctx);
      }
      return node;
    }

    case LogicalPlanKind::LIMIT: {
      if (!node->children.empty()) {
        node->children[0] = SelectIndexesInSubtree(
            std::move(node->children[0]), parent_needed_bindings,
            preserve_all_columns, ctx);
      }
      return node;
    }

    case LogicalPlanKind::DISTINCT: {
      if (!node->children.empty() && node->children[0] != nullptr) {
        std::unordered_set<ColumnBinding> all_bindings(
            node->children[0]->bindings.begin(),
            node->children[0]->bindings.end());
        node->children[0] = SelectIndexesInSubtree(
            std::move(node->children[0]), &all_bindings, preserve_all_columns,
            ctx);
      }
      return node;
    }

    case LogicalPlanKind::LOCK_ROWS: {
      auto& lr = static_cast<LogicalLockRows&>(*node);
      std::unordered_set<ColumnBinding> needed;
      if (parent_needed_bindings != nullptr) {
        needed = *parent_needed_bindings;
      }
      for (const LogicalRowLockTarget& lt : lr.logical_targets) {
        for (const ColumnBinding& pk_b : lt.pk_col_bindings) {
          needed.insert(pk_b);
        }
      }
      if (!lr.children.empty() && lr.children[0] != nullptr) {
        lr.children[0] = SelectIndexesInSubtree(
            std::move(lr.children[0]),
            parent_needed_bindings != nullptr ? &needed : nullptr,
            preserve_all_columns, ctx);
      }
      return node;
    }

    case LogicalPlanKind::JOIN: {
      auto join_owner = std::unique_ptr<LogicalJoin>(
          static_cast<LogicalJoin*>(node.release()));
      if (join_owner->children.size() < 2 || join_owner->children[0] == nullptr ||
          join_owner->children[1] == nullptr) {
        return join_owner;
      }

      const JoinType jt = join_owner->join_type;
      const std::unordered_set<ColumnBinding> left_avail(
          join_owner->children[0]->bindings.begin(),
          join_owner->children[0]->bindings.end());
      const std::unordered_set<ColumnBinding> right_avail(
          join_owner->children[1]->bindings.begin(),
          join_owner->children[1]->bindings.end());
      const bool is_semi_anti_mark =
          (jt == JoinType::SEMI || jt == JoinType::ANTI ||
           jt == JoinType::MARK);

      std::unordered_set<ColumnBinding> left_needed;
      std::unordered_set<ColumnBinding> right_needed;

      auto split_refs = [&](const std::unordered_set<ColumnBinding>& refs) {
        for (const ColumnBinding& b : refs) {
          if (left_avail.contains(b)) {
            left_needed.insert(b);
          } else if (right_avail.contains(b)) {
            right_needed.insert(b);
          }
        }
      };

      if (parent_needed_bindings != nullptr) {
        split_refs(*parent_needed_bindings);
      }
      std::unordered_set<ColumnBinding> cond_refs;
      CollectReferencedBindings(join_owner->condition.get(), &cond_refs);
      CollectReferencedBindings(join_owner->mark_test_expr.get(), &cond_refs);
      split_refs(cond_refs);

      const bool inlj_allowed = ctx.config.toggles.enable_inlj &&
                                ctx.config.toggles.enable_nestloop &&
                                ctx.config.toggles.enable_indexscan;
      const bool allow_lr =
          inlj_allowed && (jt == JoinType::INNER || jt == JoinType::LEFT ||
                           jt == JoinType::SEMI || jt == JoinType::ANTI);
      const bool allow_rl =
          inlj_allowed && (jt == JoinType::INNER || jt == JoinType::RIGHT);

      std::optional<InljInnerSnapshot> right_snap;
      if (allow_lr) {
        right_snap = TrySnapshotInljInner(*join_owner->children[1]);
      }
      std::optional<InljInnerSnapshot> left_snap;
      if (allow_rl) {
        left_snap = TrySnapshotInljInner(*join_owner->children[0]);
      }

      const bool left_preserve_all =
          (is_semi_anti_mark || jt == JoinType::SINGLE) && preserve_all_columns;
      join_owner->children[0] = SelectIndexesInSubtree(
          std::move(join_owner->children[0]),
          left_preserve_all && parent_needed_bindings == nullptr ? nullptr
                                                                 : &left_needed,
          left_preserve_all, ctx);
      join_owner->children[1] = SelectIndexesInSubtree(
          std::move(join_owner->children[1]), &right_needed, false, ctx);

      // Compare CBO cost of the optimized baseline join against eligible INLJ
      // orientations (`left=outer, right=inner` and/or `right=outer, left=inner`).
      // Respect Stage 3 DPhyp alignment hints (`PREFER_MERGE`,
      // `PREFER_HASH_WITH_RF`, `PREFER_INLJ`) so `SelectIndexesInPlan` never
      // disagrees with DPhyp's order-preserving or RF-aware decisions.
      const bool skip_inlj_for_merge =
          join_owner->order_hint == LogicalJoin::JoinOrderHint::PREFER_MERGE;
      if (!skip_inlj_for_merge &&
          (right_snap.has_value() || left_snap.has_value())) {
        CostEstimate left_eff_est{};
        CostEstimate right_eff_est{};
        const CostEstimate baseline_est = EstimateJoinBaselineForInlj(
            *join_owner, ctx, &left_eff_est, &right_eff_est);
        double effective_baseline_cost = baseline_est.cost;
        if (join_owner->order_hint ==
            LogicalJoin::JoinOrderHint::PREFER_HASH_WITH_RF) {
          effective_baseline_cost =
              std::max(0.0, baseline_est.cost - join_owner->order_hint_credit);
        } else if (join_owner->order_hint ==
                   LogicalJoin::JoinOrderHint::PREFER_INLJ) {
          effective_baseline_cost =
              baseline_est.cost + std::max(0.0, join_owner->order_hint_credit);
        }
        std::optional<InljCandidateResult> best_inlj;
        bool best_uses_left_as_outer = true;

        auto extract_parent_inner_cols =
            [&](const InljInnerSnapshot& snap, bool force_all,
                bool zero_for_semi_anti) -> std::set<uint32_t> {
          std::set<uint32_t> cols;
          if (zero_for_semi_anti) {
            return cols;
          }
          if (force_all || parent_needed_bindings == nullptr) {
            for (uint32_t c : snap.projected_col_indices) {
              cols.insert(c);
            }
            return cols;
          }
          for (const ColumnBinding& b : *parent_needed_bindings) {
            if (b.table_index == snap.table_index) {
              cols.insert(b.column_index);
            }
          }
          return cols;
        };

        const bool prefer_inlj =
            join_owner->order_hint == LogicalJoin::JoinOrderHint::PREFER_INLJ;
        // When DPhyp set `PREFER_INLJ`, keep the ordered outer driver side:
        //   - For `RIGHT JOIN`, `children[1]` is the preserved outer driver
        //     (`left_snap` = inner), so skip `right_snap` and evaluate `left_snap`.
        //   - For all other joins, `children[0]` is the ordered outer driver
        //     (`right_snap` = inner), so evaluate `right_snap` and skip `left_snap`.
        if (right_snap.has_value() &&
            (!prefer_inlj || jt != JoinType::RIGHT)) {
          const std::unordered_set<ColumnBinding> outer_bindings(
              join_owner->children[0]->bindings.begin(),
              join_owner->children[0]->bindings.end());
          const std::set<uint32_t> needed_inner_cols =
              extract_parent_inner_cols(*right_snap,
                                        preserve_all_columns && !is_semi_anti_mark,
                                        is_semi_anti_mark);
          auto cand = BuildBestInljCandidate(
              jt, /*output_outer_first=*/true, left_eff_est, outer_bindings,
              *right_snap, join_owner->condition.get(), needed_inner_cols, ctx,
              baseline_est.rows);
          if (cand.has_value() &&
              cand->estimated_cost < effective_baseline_cost) {
            best_inlj = std::move(cand);
            best_uses_left_as_outer = true;
          }
        }

        if (left_snap.has_value() &&
            (!prefer_inlj || jt == JoinType::RIGHT)) {
          const JoinType flipped_jt =
              (jt == JoinType::RIGHT) ? JoinType::LEFT : jt;
          const std::unordered_set<ColumnBinding> outer_bindings(
              join_owner->children[1]->bindings.begin(),
              join_owner->children[1]->bindings.end());
          const std::set<uint32_t> needed_inner_cols =
              extract_parent_inner_cols(*left_snap, preserve_all_columns,
                                        /*zero_for_semi_anti=*/false);
          auto cand = BuildBestInljCandidate(
              flipped_jt, /*output_outer_first=*/false, right_eff_est,
              outer_bindings, *left_snap, join_owner->condition.get(),
              needed_inner_cols, ctx, baseline_est.rows);
          if (cand.has_value() &&
              cand->estimated_cost < effective_baseline_cost &&
              (!best_inlj.has_value() ||
               cand->estimated_cost < best_inlj->estimated_cost)) {
            best_inlj = std::move(cand);
            best_uses_left_as_outer = false;
          }
        }

        if (best_inlj.has_value()) {
          const InljInnerSnapshot& snap =
              best_uses_left_as_outer ? *right_snap : *left_snap;
          auto outer_node = std::move(
              join_owner->children[best_uses_left_as_outer ? 0 : 1]);
          auto inner_scan = std::make_unique<LogicalIndexScan>(
              snap.table, std::move(best_inlj->inner_spec),
              snap.projected_col_indices, snap.schema, snap.table_index);
          return std::make_unique<LogicalIndexNestedLoopJoin>(
              best_inlj->effective_join_type, best_inlj->output_outer_first,
              std::move(best_inlj->inner_residual_filter),
              std::move(best_inlj->residual_condition), std::move(outer_node),
              std::move(inner_scan));
        }
      }

      return join_owner;
    }

    case LogicalPlanKind::DEPENDENT_JOIN: {
      auto& dj = static_cast<LogicalDependentJoin&>(*node);
      if (dj.children.size() < 2 || dj.children[0] == nullptr ||
          dj.children[1] == nullptr) {
        return node;
      }

      const std::unordered_set<ColumnBinding> left_avail(
          dj.children[0]->bindings.begin(), dj.children[0]->bindings.end());
      const std::unordered_set<ColumnBinding> right_avail(
          dj.children[1]->bindings.begin(), dj.children[1]->bindings.end());

      std::unordered_set<ColumnBinding> left_needed;
      std::unordered_set<ColumnBinding> right_needed;
      auto split_refs = [&](const std::unordered_set<ColumnBinding>& refs) {
        for (const ColumnBinding& b : refs) {
          if (left_avail.contains(b)) {
            left_needed.insert(b);
          } else if (right_avail.contains(b)) {
            right_needed.insert(b);
          }
        }
      };

      if (parent_needed_bindings != nullptr) {
        split_refs(*parent_needed_bindings);
      }
      for (const ColumnBinding& cb : dj.correlated_bindings) {
        if (left_avail.contains(cb)) {
          left_needed.insert(cb);
        }
      }
      std::unordered_set<ColumnBinding> cond_refs;
      CollectReferencedBindings(dj.condition.get(), &cond_refs);
      CollectReferencedBindings(dj.mark_test_expr.get(), &cond_refs);
      split_refs(cond_refs);

      dj.children[0] = SelectIndexesInSubtree(
          std::move(dj.children[0]),
          preserve_all_columns && parent_needed_bindings == nullptr
              ? nullptr
              : &left_needed,
          preserve_all_columns, ctx);
      dj.children[1] = SelectIndexesInSubtree(
          std::move(dj.children[1]), &right_needed, false, ctx);
      return node;
    }

    case LogicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
      return node;
    }

    case LogicalPlanKind::UPDATE:
    case LogicalPlanKind::DELETE: {
      if (node->children.empty() || node->children[0] == nullptr) {
        return node;
      }

      const bool has_from =
          (node->kind == LogicalPlanKind::UPDATE)
              ? static_cast<const LogicalUpdate&>(*node).has_from_clause
              : static_cast<const LogicalDelete&>(*node).has_from_clause;
      if (!has_from) {
        node->children[0] = SelectIndexesInSubtree(
            std::move(node->children[0]), nullptr, /*preserve_all=*/true, ctx);
        return node;
      }

      // Multi-table `UPDATE ... FROM` / `DELETE ... USING`: allow `IndexScan`
      // on both `FROM`/`USING` and target tables while guaranteeing all target
      // table columns (including `_rowid`) remain projected.
      const TableCatalogEntry* tbl =
          (node->kind == LogicalPlanKind::UPDATE)
              ? static_cast<const LogicalUpdate&>(*node).table.get()
              : static_cast<const LogicalDelete&>(*node).table.get();
      const uint64_t target_tbl_idx =
          (node->kind == LogicalPlanKind::UPDATE)
              ? static_cast<const LogicalUpdate&>(*node).table_index
              : static_cast<const LogicalDelete&>(*node).table_index;

      std::unordered_set<ColumnBinding> child_needed;
      if (tbl != nullptr) {
        for (uint32_t c = 0; c < static_cast<uint32_t>(tbl->columns.size());
             ++c) {
          child_needed.insert(ColumnBinding{target_tbl_idx, c});
        }
      }
      if (node->kind == LogicalPlanKind::UPDATE) {
        const auto& upd = static_cast<const LogicalUpdate&>(*node);
        for (const BoundUpdateAssignment& assign : upd.assignments) {
          CollectReferencedBindings(assign.value.get(), &child_needed);
        }
      }
      if (parent_needed_bindings != nullptr) {
        child_needed.insert(parent_needed_bindings->begin(),
                            parent_needed_bindings->end());
      } else {
        child_needed.insert(node->bindings.begin(), node->bindings.end());
      }

      node->children[0] = SelectIndexesInSubtree(
          std::move(node->children[0]), &child_needed, /*preserve_all=*/false,
          ctx);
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
        std::unordered_set<ColumnBinding> child_needed;
        if (parent_needed_bindings != nullptr) {
          child_needed = *parent_needed_bindings;
        }
        CollectReferencedBindings(filter_owner->predicate.get(), &child_needed);
        filter_owner->children[0] = SelectIndexesInSubtree(
            std::move(filter_owner->children[0]),
            parent_needed_bindings != nullptr ? &child_needed : nullptr,
            preserve_all_columns, ctx);
        return filter_owner;
      }

      // Preserve PK-ordered `SeqScan` when DPhyp Pareto join ordering selected
      // it specifically to avoid a downstream `Sort` (or enable zero-sort
      // `MergeJoin` / `StreamAgg`).
      if (static_cast<const LogicalGet&>(*filter_owner->children[0])
              .prefer_pk_order) {
        return filter_owner;
      }

      return SelectBestIndexForGetFilter(std::move(filter_owner),
                                         parent_needed_bindings,
                                         preserve_all_columns, ctx);
    }

    case LogicalPlanKind::INSERT: {
      // Recurse into `INSERT ... SELECT`'s source plan so selective predicates
      // on source tables use `IndexScan` without forcing full-width scans.
      if (!node->children.empty() && node->children[0] != nullptr) {
        std::unordered_set<ColumnBinding> child_all(
            node->children[0]->bindings.begin(),
            node->children[0]->bindings.end());
        node->children[0] = SelectIndexesInSubtree(
            std::move(node->children[0]), &child_all, /*preserve_all=*/false,
            ctx);
      }
      return node;
    }

    case LogicalPlanKind::GET:
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::INDEX_SCAN:
    case LogicalPlanKind::MULTI_INDEX_SCAN:
    case LogicalPlanKind::CTE_SCAN:
    case LogicalPlanKind::WORK_TABLE_SCAN:
    case LogicalPlanKind::TABLE_FUNC:
    case LogicalPlanKind::VALUES:
      return node;

    case LogicalPlanKind::CTE_ANCHOR: {
      auto& anc = static_cast<LogicalCteAnchor&>(*node);
      if (anc.children.size() >= 2) {
        if (anc.children[0] != nullptr) {
          std::unordered_set<ColumnBinding> prod_all(
              anc.children[0]->bindings.begin(),
              anc.children[0]->bindings.end());
          anc.children[0] = SelectIndexesInSubtree(
              std::move(anc.children[0]), &prod_all, /*preserve_all=*/false,
              ctx);
        }
        if (anc.children[1] != nullptr) {
          CteLogicalPropertiesMap scoped_ctes;
          if (ctx.cte_props != nullptr) {
            scoped_ctes = *ctx.cte_props;
          }
          if (anc.children[0] != nullptr) {
            LogicalPropertyDeriver prod_deriver(
                ctx.catalog, ctx.snapshot_read_ts, ctx.cte_props,
                SelectivityConfigFrom(ctx.config));
            scoped_ctes.cte_producers[anc.cte_id] = CteProducerProperties{
                prod_deriver.Derive(*anc.children[0]),
                anc.children[0]->bindings};
          }
          OptimizerContext cons_ctx = ctx;
          cons_ctx.cte_props = &scoped_ctes;
          cons_ctx.logical_props = nullptr;
          anc.children[1] = SelectIndexesInSubtree(
              std::move(anc.children[1]), parent_needed_bindings,
              preserve_all_columns, cons_ctx);
          anc.schema = anc.children[1]->schema;
          anc.bindings = anc.children[1]->bindings;
        }
      }
      return node;
    }

    case LogicalPlanKind::UNION:
    case LogicalPlanKind::SET_OP:
    case LogicalPlanKind::RECURSIVE_UNION: {
      CteLogicalPropertiesMap scoped_rec_ctes;
      OptimizerContext branch_ctx = ctx;
      for (size_t idx = 0; idx < node->children.size(); ++idx) {
        auto& ch = node->children[idx];
        if (ch != nullptr) {
          std::unordered_set<ColumnBinding> all_bindings(ch->bindings.begin(),
                                                         ch->bindings.end());
          ch = SelectIndexesInSubtree(std::move(ch), &all_bindings, false,
                                      branch_ctx);
          if (node->kind == LogicalPlanKind::RECURSIVE_UNION && idx == 0 &&
              ch != nullptr) {
            const auto& ru = static_cast<const LogicalRecursiveUnion&>(*node);
            if (ctx.cte_props != nullptr) {
              scoped_rec_ctes = *ctx.cte_props;
            }
            LogicalPropertyDeriver anc_deriver(
                ctx.catalog, ctx.snapshot_read_ts, ctx.cte_props,
                SelectivityConfigFrom(ctx.config));
            const LogicalProperties& anc_props = anc_deriver.Derive(*ch);
            LogicalProperties wt_props;
            wt_props.estimated_rows = anc_props.estimated_rows;
            wt_props.known_empty = anc_props.known_empty;
            wt_props.column_stats = anc_props.column_stats;
            optimizer_detail::ClearPinnedConstantsLogical(
                &wt_props.column_stats);
            scoped_rec_ctes.work_table_producers[ru.cte_id] =
                CteProducerProperties{std::move(wt_props), ch->bindings};
            branch_ctx.cte_props = &scoped_rec_ctes;
            branch_ctx.logical_props = nullptr;
          }
        }
      }
      return node;
    }
  }

  return node;
}

}  // namespace

namespace optimizer_detail {

std::optional<double> EstimateBestInljJoinCost(
    JoinType join_type, const CostEstimate& outer_est,
    const std::unordered_set<ColumnBinding>& outer_bindings,
    const LogicalPlanNode& inner_node, const BoundExpr* join_condition,
    double estimated_out_rows, const OptimizerContext& ctx) {
  if (!ctx.config.toggles.enable_inlj || !ctx.config.toggles.enable_nestloop ||
      !ctx.config.toggles.enable_indexscan) {
    return std::nullopt;
  }
  if (join_type == JoinType::CROSS || join_type == JoinType::FULL) {
    return std::nullopt;
  }

  auto snap = TrySnapshotInljInner(inner_node);
  if (!snap.has_value()) {
    return std::nullopt;
  }

  // Conservatively assume all projected inner columns may be needed during
  // join ordering (index_selection & column_pruning refine exact covering).
  std::set<uint32_t> all_inner_cols;
  if (join_type != JoinType::SEMI && join_type != JoinType::ANTI) {
    for (uint32_t c : snap->projected_col_indices) {
      all_inner_cols.insert(c);
    }
  }

  const JoinType eff_jt =
      (join_type == JoinType::RIGHT) ? JoinType::LEFT : join_type;
  auto cand = BuildBestInljCandidate(
      eff_jt, /*output_outer_first=*/true, outer_est, outer_bindings, *snap,
      join_condition, all_inner_cols, ctx, estimated_out_rows);
  if (!cand.has_value()) {
    return std::nullopt;
  }
  return cand->estimated_cost;
}

}  // namespace optimizer_detail

std::unique_ptr<LogicalPlanNode> SelectIndexesInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx) {
  return SelectIndexesInSubtree(std::move(plan), nullptr, false, ctx);
}

std::unique_ptr<LogicalPlanNode> SelectIndexesInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const Catalog* catalog,
    uint64_t snapshot_read_ts) {
  OptimizerContext ctx;
  ctx.catalog = catalog;
  ctx.snapshot_read_ts = snapshot_read_ts;
  return SelectIndexesInPlan(std::move(plan), ctx);
}

std::optional<OrderedIndexCandidate> BuildIndexCandidateForOrder(
    const LogicalGet& get, const BoundExpr* filter_predicate,
    const std::optional<IndexCatalogEntry>& index, ScanDirection scan_direction,
    std::optional<bool> unique_nulls_first, const Catalog* catalog,
    const CostParameters& cost_params, SelectivityConfig sel_cfg) {
  if (get.table == nullptr) {
    return std::nullopt;
  }

  std::vector<uint32_t> key_cols;
  if (!index.has_value()) {
    if (get.table->has_hidden_rowid || get.table->pk_col_indices.empty()) {
      return std::nullopt;
    }
    key_cols = get.table->pk_col_indices;
  } else {
    if (index->key_columns.empty()) {
      return std::nullopt;
    }
    key_cols.reserve(index->key_columns.size());
    for (const IndexColumnDef& kc : index->key_columns) {
      key_cols.push_back(kc.col_idx);
    }
  }

  // Attempt to consume eligible predicates from `filter_predicate` into tight
  // single-range or multi-range index bounds before falling back to a full
  // index scan over `[prefix, PrefixUpperBound(prefix))`.
  std::optional<IndexCandidateEval> best;
  std::vector<std::unique_ptr<BoundExpr>> conjuncts;

  if (filter_predicate != nullptr) {
    FlattenAndConjuncts(filter_predicate->Clone(), &conjuncts);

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
      extracted.push_back(c ? TryExtractColPredicate(*c, get) : std::nullopt);

      if (c != nullptr && c->kind == BoundExprKind::BOOL &&
          static_cast<const BoundBoolExpr&>(*c).op == BoolOp::OR) {
        std::vector<const BoundExpr*> disjuncts;
        CollectOrDisjunctViews(c, &disjuncts);
        if (!disjuncts.empty() && disjuncts.size() <= kMaxIndexOrBranches) {
          top_ors.push_back(TopOrInfo{i, std::move(disjuncts)});
        }
      }
    }

    std::optional<TableStats> tbl_stats;
    if (catalog != nullptr) {
      tbl_stats = catalog->GetTableStats(get.table->table_id);
    }
    const bool has_stats = tbl_stats.has_value();

    auto accept_if_better = [&](std::optional<IndexCandidateEval> cand) {
      if (cand.has_value() &&
          (!best.has_value() ||
           IsBetterCostedCandidate(*cand, *best, has_stats))) {
        best = std::move(cand);
      }
    };

    accept_if_better(EvaluateSingleRangeCandidate(
        *get.table, index, key_cols, conjuncts, extracted, get,
        needed_table_cols, tbl_stats, catalog, cost_params, sel_cfg));

    for (const TopOrInfo& info : top_ors) {
      std::vector<std::vector<const BoundExpr*>> combos;
      combos.reserve(info.disjuncts.size());
      for (const BoundExpr* d : info.disjuncts) {
        combos.push_back({d});
      }
      accept_if_better(EvaluateMultiRangeCandidate(
          *get.table, index, key_cols, conjuncts, extracted,
          {info.conjunct_idx}, combos, get, needed_table_cols, tbl_stats,
          catalog, cost_params, sel_cfg));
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
    // Full-index scan: one unconstrained `IndexScanRange{}` with the entire
    // original filter preserved intact as residual above the scan.
    result.spec.index = index;
    result.spec.ranges.push_back(IndexScanRange{});
    if (filter_predicate != nullptr) {
      result.residual_predicate = filter_predicate->Clone();
    }
  }

  result.spec.scan_direction = scan_direction;
  result.spec.unique_nulls_first = unique_nulls_first;
  result.spec.is_covering = optimizer_detail::ComputeIsCovering(
      *get.table, result.spec, get.projected_col_indices);

  return result;
}

}  // namespace rocksql
