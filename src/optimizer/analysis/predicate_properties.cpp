// =============================================================================
// optimizer/analysis/predicate_properties.cpp — Predicate, FD & Uniqueness Analysis
// =============================================================================
//
// Implements:
//   - Normalization, purity, and output-scope enforcement helpers
//   - Predicate non-NULL, functional dependency (FD), single-row join matching,
//     and MVCC base-table constraint extraction
//   - `LogicalProperties` query API (`IsExactFdType`, `IsNonNull`, `IsConstant`,
//     `HasUniqueKeySubsetOf`, `Determines`, `RemapLogicalPropertiesByPosition`)
//   - `LogicalPropertyDeriver::ComputeFilterOrProjectionNode`
// =============================================================================

#include "optimizer/analysis/logical_properties_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr_utils.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "function/scalar_function.hpp"
#include "optimizer/analysis/correl_analysis.hpp"
#include "optimizer/analysis/expr_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/cbo/selectivity_estimator.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/rewrites/outer_join_simplify.hpp"

namespace rocksql {
namespace {

using namespace optimizer_detail;

// -----------------------------------------------------------------------------
// Sorting, Normalization & Purity Helpers
// -----------------------------------------------------------------------------

void SortAndDeduplicate(std::vector<ColumnBinding>* cols) {
  std::sort(cols->begin(), cols->end());
  cols->erase(std::unique(cols->begin(), cols->end()), cols->end());
}

bool IsSubsetSorted(const std::vector<ColumnBinding>& sub,
                    const std::vector<ColumnBinding>& sup) noexcept {
  if (sub.size() > sup.size()) {
    return false;
  }
  return std::includes(sup.begin(), sup.end(), sub.begin(), sub.end());
}

// Returns `true` iff `expr` is free of subqueries, outer column references,
// aggregates, window functions, and `VOLATILE` scalar functions — safe for
// deriving functional dependencies or single-row join match proofs.
bool IsPureLocalFdExpr(const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return false;
  }
  if (ContainsSubqueryExpr(expr) || ExprHasOuterRefAtMinDepth(expr, 1) ||
      ExprHasVolatile(expr)) {
    return false;
  }
  return !AnyBoundExpr(*expr, [](const BoundExpr& node) {
    return node.kind == BoundExprKind::AGGREGATE ||
           node.kind == BoundExprKind::WINDOW ||
           node.kind == BoundExprKind::GROUPING_FUNC ||
           node.kind == BoundExprKind::GAPFILL_FUNC;
  });
}

// Returns `true` iff `expr` is provably constant across every row of a single
// query execution (non-volatile, no column/outer refs, no subqueries/aggs).
bool IsPureConstantExpr(const BoundExpr* expr) noexcept {
  if (!IsPureLocalFdExpr(expr)) {
    return false;
  }
  ankerl::unordered_dense::set<ColumnBinding> refs;
  CollectReferencedBindings(expr, &refs);
  return refs.empty();
}

// Unwraps a direct `BoundColumnRefExpr` or a lossless injective widening cast
// (`INT4 -> INT8`) that strictly preserves uniqueness.
const BoundColumnRefExpr* UnwrapInjectiveColumnRef(
    const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return nullptr;
  }
  if (expr->kind == BoundExprKind::COLUMN_REF) {
    const auto* ref = static_cast<const BoundColumnRefExpr*>(expr);
    return ref->binding.IsValid() ? ref : nullptr;
  }
  if (expr->kind == BoundExprKind::CAST) {
    const auto& cast = static_cast<const BoundCastExpr&>(*expr);
    if (cast.return_type.id == TypeId::INT8 && cast.arg != nullptr &&
        cast.arg->return_type.id == TypeId::INT4 &&
        cast.arg->kind == BoundExprKind::COLUMN_REF) {
      const auto* ref = static_cast<const BoundColumnRefExpr*>(cast.arg.get());
      return ref->binding.IsValid() ? ref : nullptr;
    }
  }
  return nullptr;
}

// Collects every constant binding (`{} -> {b}`) currently recorded in `fds`.
ankerl::unordered_dense::set<ColumnBinding> CollectConstantBindings(
    const std::vector<FunctionalDependency>& fds) {
  ankerl::unordered_dense::set<ColumnBinding> out;
  for (const FunctionalDependency& fd : fds) {
    if (fd.determinant.empty()) {
      for (const ColumnBinding& b : fd.dependents) {
        out.insert(b);
      }
    }
  }
  return out;
}

// Normalizes `functional_dependencies` in place: restricts every binding to
// `allowed`, sorts/deduplicates, removes trivial dependents, merges identical
// determinants, and enforces `kMaxFunctionalDeps`.
void NormalizeFunctionalDeps(
    std::vector<FunctionalDependency>* fds,
    const ankerl::unordered_dense::set<ColumnBinding>& allowed) {
  std::vector<FunctionalDependency> cleaned;
  cleaned.reserve(fds->size());

  for (FunctionalDependency& fd : *fds) {
    bool det_ok = true;
    for (const ColumnBinding& b : fd.determinant) {
      if (!allowed.contains(b)) {
        det_ok = false;
        break;
      }
    }
    if (!det_ok) {
      continue;
    }

    SortAndDeduplicate(&fd.determinant);

    std::vector<ColumnBinding> deps;
    deps.reserve(fd.dependents.size());
    for (const ColumnBinding& b : fd.dependents) {
      if (allowed.contains(b) && !std::binary_search(fd.determinant.begin(),
                                                     fd.determinant.end(), b)) {
        deps.push_back(b);
      }
    }
    SortAndDeduplicate(&deps);
    if (deps.empty()) {
      continue;
    }

    // Merge into an existing entry with the same determinant if present.
    bool merged = false;
    for (FunctionalDependency& existing : cleaned) {
      if (existing.determinant == fd.determinant) {
        existing.dependents.insert(existing.dependents.end(), deps.begin(),
                                   deps.end());
        SortAndDeduplicate(&existing.dependents);
        merged = true;
        break;
      }
    }
    if (!merged) {
      cleaned.push_back(
          FunctionalDependency{std::move(fd.determinant), std::move(deps)});
    }
  }

  std::sort(cleaned.begin(), cleaned.end(),
            [](const FunctionalDependency& a, const FunctionalDependency& b) {
              if (a.determinant.size() != b.determinant.size()) {
                return a.determinant.size() < b.determinant.size();
              }
              return a.determinant < b.determinant;
            });
  if (cleaned.size() > kMaxFunctionalDeps) {
    cleaned.resize(kMaxFunctionalDeps);
  }
  *fds = std::move(cleaned);
}

// Normalizes `props->unique_keys` in place:
//   1. Filters out keys referencing bindings absent from `allowed`.
//   2. Promotes keys whose columns are all in `non_null_bindings` to strict.
//   3. Strips constant columns (all constants for strict keys; non-NULL
//      constants ONLY for `nulls_distinct` keys). An emptied strict key sets
//      `props->max_one_row = true` and is NOT stored as an empty key.
//   4. Removes subsumed keys and caps at `kMaxUniqueKeys`.
void NormalizeUniqueKeys(
    LogicalProperties* props,
    const ankerl::unordered_dense::set<ColumnBinding>& allowed) {
  const ankerl::unordered_dense::set<ColumnBinding> const_bindings =
      CollectConstantBindings(props->functional_dependencies);

  std::vector<UniqueKey> candidates;
  candidates.reserve(props->unique_keys.size());

  for (UniqueKey& key : props->unique_keys) {
    bool all_allowed = !key.columns.empty();
    for (const ColumnBinding& b : key.columns) {
      if (!allowed.contains(b)) {
        all_allowed = false;
        break;
      }
    }
    if (!all_allowed) {
      continue;
    }

    SortAndDeduplicate(&key.columns);

    // Promote to strict whenever every key column is provably non-NULL.
    if (key.nulls_distinct) {
      const bool all_non_null = std::all_of(
          key.columns.begin(), key.columns.end(), [&](const ColumnBinding& b) {
            return props->non_null_bindings.contains(b);
          });
      if (all_non_null) {
        key.nulls_distinct = false;
      }
    }

    // Strip constant columns soundly.
    std::vector<ColumnBinding> stripped;
    stripped.reserve(key.columns.size());
    for (const ColumnBinding& b : key.columns) {
      const bool is_const = const_bindings.contains(b);
      if (is_const &&
          (!key.nulls_distinct || props->non_null_bindings.contains(b))) {
        continue;
      }
      stripped.push_back(b);
    }

    if (stripped.empty()) {
      if (!key.nulls_distinct) {
        props->max_one_row = true;
      }
      continue;
    }

    key.columns = std::move(stripped);
    // Re-check promotion after stripping.
    if (key.nulls_distinct) {
      const bool all_non_null = std::all_of(
          key.columns.begin(), key.columns.end(), [&](const ColumnBinding& b) {
            return props->non_null_bindings.contains(b);
          });
      if (all_non_null) {
        key.nulls_distinct = false;
      }
    }
    candidates.push_back(std::move(key));
  }

  // Sort strongest & smallest keys first for deterministic subsumption.
  std::sort(candidates.begin(), candidates.end(),
            [](const UniqueKey& a, const UniqueKey& b) {
              if (a.nulls_distinct != b.nulls_distinct) {
                return !a.nulls_distinct && b.nulls_distinct;
              }
              if (a.columns.size() != b.columns.size()) {
                return a.columns.size() < b.columns.size();
              }
              return a.columns < b.columns;
            });

  std::vector<UniqueKey> minimal;
  minimal.reserve(std::min(candidates.size(), kMaxUniqueKeys));
  for (const UniqueKey& cand : candidates) {
    bool subsumed = false;
    for (const UniqueKey& kept : minimal) {
      // A strict key subsumes any superset; a `nulls_distinct` key subsumes
      // only another `nulls_distinct` superset.
      if ((!kept.nulls_distinct || cand.nulls_distinct) &&
          IsSubsetSorted(kept.columns, cand.columns)) {
        subsumed = true;
        break;
      }
    }
    if (!subsumed) {
      minimal.push_back(cand);
      if (minimal.size() >= kMaxUniqueKeys) {
        break;
      }
    }
  }

  props->unique_keys = std::move(minimal);
}

}  // namespace

namespace logical_props_detail {

// Returns `true` iff `expr` is provably SQL `FALSE` or SQL `NULL` constant.
bool IsConstFalseOrNull(const BoundExpr* expr) noexcept {
  if (expr == nullptr || expr->kind != BoundExprKind::CONSTANT) {
    return false;
  }
  const Value& v = static_cast<const BoundConstantExpr&>(*expr).value;
  if (v.IsNull()) {
    return true;
  }
  return v.Type().id == TypeId::BOOLEAN && !v.GetBool();
}

// Returns `true` iff `expr` is guaranteed to evaluate to a non-NULL value
// given `child_non_null`. `CAST` in RockSQL never converts a non-NULL input
// into SQL `NULL` (it either succeeds non-NULL or raises an error).
bool IsNonNullExpr(const BoundExpr* expr,
                   const ankerl::unordered_dense::set<ColumnBinding>&
                       child_non_null) noexcept {
  if (expr == nullptr) {
    return false;
  }
  switch (expr->kind) {
    case BoundExprKind::CONSTANT:
      return !static_cast<const BoundConstantExpr&>(*expr).value.IsNull();
    case BoundExprKind::COLUMN_REF: {
      const auto& ref = static_cast<const BoundColumnRefExpr&>(*expr);
      return ref.binding.IsValid() && child_non_null.contains(ref.binding);
    }
    case BoundExprKind::CAST:
      return IsNonNullExpr(static_cast<const BoundCastExpr&>(*expr).arg.get(),
                           child_non_null);
    default:
      return false;
  }
}

// Returns `true` if `expr` is a single `BoundColumnRefExpr` (no casts).
const BoundColumnRefExpr* AsDirectColRef(const BoundExpr* expr) noexcept {
  if (expr == nullptr || expr->kind != BoundExprKind::COLUMN_REF) {
    return nullptr;
  }
  const auto* ref = static_cast<const BoundColumnRefExpr*>(expr);
  return ref->binding.IsValid() ? ref : nullptr;
}

// Enforces all global output-scope & emptiness invariants on `props`.
void FinalizeProperties(LogicalProperties* props,
                        const std::vector<ColumnBinding>& output_bindings) {
  const ankerl::unordered_dense::set<ColumnBinding> allowed(
      output_bindings.begin(), output_bindings.end());

  // Enforce output-scope invariant on `column_stats` and `non_null_bindings`.
  for (auto it = props->column_stats.begin();
       it != props->column_stats.end();) {
    if (!allowed.contains(it->first)) {
      it = props->column_stats.erase(it);
    } else {
      ++it;
    }
  }
  for (auto it = props->non_null_bindings.begin();
       it != props->non_null_bindings.end();) {
    if (!allowed.contains(*it)) {
      it = props->non_null_bindings.erase(it);
    } else {
      ++it;
    }
  }

  NormalizeFunctionalDeps(&props->functional_dependencies, allowed);
  NormalizeUniqueKeys(props, allowed);

  if (props->known_empty) {
    props->max_one_row = true;
    props->estimated_rows = 0.0;
  }
  if (props->estimated_rows < 0.0 || !std::isfinite(props->estimated_rows)) {
    props->estimated_rows = 0.0;
  }
}

// -----------------------------------------------------------------------------
// Predicate Analysis (Non-Nulls, FDs, Single-Row Join Matching)
// -----------------------------------------------------------------------------

void ExtractNonNullsFromPredicate(
    const BoundExpr* pred,
    ankerl::unordered_dense::set<ColumnBinding>* non_nulls) {
  if (pred == nullptr) {
    return;
  }
  std::vector<const BoundExpr*> conjuncts;
  CollectAndConjuncts(pred, &conjuncts);

  for (const BoundExpr* conj : conjuncts) {
    if (conj == nullptr || ContainsSubqueryExpr(conj) ||
        ExprHasVolatile(conj)) {
      continue;
    }
    ankerl::unordered_dense::set<ColumnBinding> refs;
    CollectReferencedBindings(conj, &refs);
    for (const ColumnBinding& b : refs) {
      if (non_nulls->contains(b)) {
        continue;
      }
      const ankerl::unordered_dense::set<ColumnBinding> singleton{b};
      if (RejectsNulls(*conj, singleton)) {
        non_nulls->insert(b);
      }
    }
  }
}

void ExtractFdsFromPredicate(const BoundExpr* pred,
                             std::vector<FunctionalDependency>* fds) {
  if (pred == nullptr) {
    return;
  }
  std::vector<const BoundExpr*> conjuncts;
  CollectAndConjuncts(pred, &conjuncts);

  for (const BoundExpr* conj : conjuncts) {
    if (conj == nullptr || !IsPureLocalFdExpr(conj)) {
      continue;
    }

    // `col IS NULL` -> constant FD `{} -> {col}`.
    if (conj->kind == BoundExprKind::NULL_TEST) {
      const auto& nt = static_cast<const BoundNullTestExpr&>(*conj);
      if (nt.op == NullTestOp::IS_NULL) {
        if (const auto* ref = AsDirectColRef(nt.arg.get())) {
          fds->push_back(FunctionalDependency{{}, {ref->binding}});
        }
      }
      continue;
    }

    if (conj->kind != BoundExprKind::BINARY) {
      continue;
    }
    const auto& bin = static_cast<const BoundBinaryExpr&>(*conj);
    if (bin.op != BinaryOp::EQ && bin.op != BinaryOp::IS_NOT_DISTINCT_FROM) {
      continue;
    }

    const BoundColumnRefExpr* lref = AsDirectColRef(bin.left.get());
    const BoundColumnRefExpr* rref = AsDirectColRef(bin.right.get());

    // `col = const/param` or `col IS NOT DISTINCT FROM const/param` -> `{} -> {col}`.
    if (lref != nullptr && IsPureConstantExpr(bin.right.get())) {
      if (IsExactFdType(lref->return_type) ||
          (bin.right->kind == BoundExprKind::CONSTANT &&
           static_cast<const BoundConstantExpr&>(*bin.right).value.IsNull())) {
        fds->push_back(FunctionalDependency{{}, {lref->binding}});
      }
      continue;
    }
    if (rref != nullptr && IsPureConstantExpr(bin.left.get())) {
      if (IsExactFdType(rref->return_type) ||
          (bin.left->kind == BoundExprKind::CONSTANT &&
           static_cast<const BoundConstantExpr&>(*bin.left).value.IsNull())) {
        fds->push_back(FunctionalDependency{{}, {rref->binding}});
      }
      continue;
    }

    // `col_a = col_b` or `col_a IS NOT DISTINCT FROM col_b` for exact types.
    if (lref != nullptr && rref != nullptr && lref->binding != rref->binding &&
        lref->return_type == rref->return_type &&
        IsExactFdType(lref->return_type)) {
      fds->push_back(FunctionalDependency{{lref->binding}, {rref->binding}});
      fds->push_back(FunctionalDependency{{rref->binding}, {lref->binding}});
    }
  }
}

// Materializes functional dependencies implied by `src`'s strict unique keys
// (`!K.nulls_distinct`) and `max_one_row` into `out_fds` so key-derived FDs
// survive 1:N joins where `K` ceases to be a join-wide unique key (e.g.
// `dept d JOIN emp e ON d.id = e.dept_id` preserves `d.id -> {d.name, ...}`).
// When `nullable_side == true` (RHS of `LEFT JOIN` or LHS of `RIGHT JOIN`),
// a strict key `K` only preserves `K -> src_bindings` if every key column in
// `K` is guaranteed non-NULL in `src` (so NULL-padded outer-join rows have
// all-NULL `K` and all-NULL dependents, never colliding with matched rows).
void AppendKeyDerivedFds(const LogicalProperties& src,
                         const std::vector<ColumnBinding>& src_bindings,
                         bool nullable_side,
                         std::vector<FunctionalDependency>* out_fds) {
  if (src_bindings.empty()) {
    return;
  }

  if (src.max_one_row && !nullable_side) {
    out_fds->push_back(FunctionalDependency{{}, src_bindings});
    return;
  }

  for (const UniqueKey& k : src.unique_keys) {
    if (k.nulls_distinct || k.columns.empty()) {
      continue;
    }
    if (nullable_side) {
      bool all_non_null = true;
      for (const ColumnBinding& cb : k.columns) {
        if (!src.non_null_bindings.contains(cb)) {
          all_non_null = false;
          break;
        }
      }
      if (!all_non_null) {
        continue;
      }
    }
    out_fds->push_back(FunctionalDependency{k.columns, src_bindings});
  }
}

// Returns `true` iff every row from `other` matches AT MOST ONE row of `side`
// under `join_cond`.
bool MatchesAtMostOneRow(
    const LogicalProperties& side_props,
    const ankerl::unordered_dense::set<ColumnBinding>& other_bindings,
    const BoundExpr* join_cond) {
  if (side_props.max_one_row) {
    return true;
  }
  if (join_cond == nullptr || side_props.unique_keys.empty()) {
    return false;
  }

  std::vector<const BoundExpr*> conjuncts;
  CollectAndConjuncts(join_cond, &conjuncts);

  ankerl::unordered_dense::set<ColumnBinding> matched_by_eq;
  ankerl::unordered_dense::set<ColumnBinding> matched_by_ndf;

  auto is_valid_other_rhs = [&](const BoundExpr* rhs) -> bool {
    if (!IsPureLocalFdExpr(rhs)) {
      return false;
    }
    ankerl::unordered_dense::set<ColumnBinding> refs;
    CollectReferencedBindings(rhs, &refs);
    for (const ColumnBinding& b : refs) {
      if (!other_bindings.contains(b)) {
        return false;
      }
    }
    return true;
  };

  for (const BoundExpr* conj : conjuncts) {
    if (conj == nullptr || conj->kind != BoundExprKind::BINARY) {
      continue;
    }
    const auto& bin = static_cast<const BoundBinaryExpr&>(*conj);
    if (bin.op != BinaryOp::EQ && bin.op != BinaryOp::IS_NOT_DISTINCT_FROM) {
      continue;
    }

    const BoundColumnRefExpr* lref = AsDirectColRef(bin.left.get());
    const BoundColumnRefExpr* rref = AsDirectColRef(bin.right.get());

    if (lref != nullptr && is_valid_other_rhs(bin.right.get())) {
      if (bin.op == BinaryOp::EQ) {
        matched_by_eq.insert(lref->binding);
      } else {
        matched_by_ndf.insert(lref->binding);
      }
    }
    if (rref != nullptr && is_valid_other_rhs(bin.left.get())) {
      if (bin.op == BinaryOp::EQ) {
        matched_by_eq.insert(rref->binding);
      } else {
        matched_by_ndf.insert(rref->binding);
      }
    }
  }

  for (const UniqueKey& key : side_props.unique_keys) {
    if (key.columns.empty()) {
      continue;
    }
    const bool all_matched = std::all_of(
        key.columns.begin(), key.columns.end(), [&](const ColumnBinding& k) {
          if (matched_by_eq.contains(k)) {
            return true;
          }
          // `IS NOT DISTINCT FROM` matches multiple NULL rows on PG
          // `NULLS DISTINCT` unique keys, so only strict keys are sound here.
          return !key.nulls_distinct && matched_by_ndf.contains(k);
        });
    if (all_matched) {
      return true;
    }
  }

  return false;
}

// Appends composite join keys `K_L ∪ K_R` into `out_keys`, propagating
// `nulls_distinct = K_L.nulls_distinct || K_R.nulls_distinct`.
void AppendCompositeJoinKeys(const std::vector<UniqueKey>& left_keys,
                             const std::vector<UniqueKey>& right_keys,
                             std::vector<UniqueKey>* out_keys) {
  for (const UniqueKey& lk : left_keys) {
    for (const UniqueKey& rk : right_keys) {
      UniqueKey combined;
      combined.columns.reserve(lk.columns.size() + rk.columns.size());
      combined.columns.insert(combined.columns.end(), lk.columns.begin(),
                              lk.columns.end());
      combined.columns.insert(combined.columns.end(), rk.columns.begin(),
                              rk.columns.end());
      combined.nulls_distinct = lk.nulls_distinct || rk.nulls_distinct;
      out_keys->push_back(std::move(combined));
      if (out_keys->size() >= kMaxUniqueKeys * 2) {
        return;
      }
    }
  }
}

// Populates base-table `non_null_bindings` and `unique_keys` (respecting MVCC
// `snapshot_read_ts` on unique indexes).
void PopulateBaseTableConstraints(
    uint64_t table_index, const TableCatalogEntry& table,
    const std::vector<uint32_t>& projected_col_indices,
    uint64_t snapshot_read_ts, LogicalProperties* props) {
  ankerl::unordered_dense::set<uint32_t> projected_set(
      projected_col_indices.begin(), projected_col_indices.end());

  for (uint32_t col_idx : projected_col_indices) {
    if (col_idx < table.columns.size() && !table.columns[col_idx].nullable &&
        table.columns[col_idx].not_null_commit_ts <= snapshot_read_ts) {
      props->non_null_bindings.insert(ColumnBinding{table_index, col_idx});
    }
  }

  // Primary key (explicit PK or projected hidden `_rowid`).
  //
  // Explicit PKs added by `ALTER TABLE ... ADD PRIMARY KEY` stamp
  // `table.min_compatible_read_ts = commit_ts` (even when the key columns were
  // already `NOT NULL` with `not_null_commit_ts == 0`), so an explicit PK is
  // only snapshot-visible when `table.min_compatible_read_ts <=
  // snapshot_read_ts`. Hidden `_rowid` PKs are unconditionally row-unique
  // across all schema versions.
  const bool pk_snapshot_visible =
      table.has_hidden_rowid ||
      table.min_compatible_read_ts <= snapshot_read_ts;

  if (!table.pk_col_indices.empty() && pk_snapshot_visible) {
    UniqueKey pk_key;
    pk_key.nulls_distinct = false;
    bool all_projected = true;
    for (uint32_t col_idx : table.pk_col_indices) {
      if (!projected_set.contains(col_idx)) {
        all_projected = false;
        break;
      }
      pk_key.columns.push_back(ColumnBinding{table_index, col_idx});
    }
    if (all_projected && !pk_key.columns.empty()) {
      props->unique_keys.push_back(std::move(pk_key));
    }
  }

  // Snapshot-visible secondary unique indexes (`created_commit_ts <=
  // snapshot_read_ts`).
  for (const IndexCatalogEntry& idx : table.indexes) {
    if (!idx.IsPlainBtree() || !idx.is_unique || idx.key_columns.empty() ||
        idx.created_commit_ts > snapshot_read_ts) {
      continue;
    }
    UniqueKey uk;
    uk.nulls_distinct = false;
    bool all_projected = true;
    for (const IndexColumnDef& kc : idx.key_columns) {
      if (!projected_set.contains(kc.col_idx)) {
        all_projected = false;
        break;
      }
      if (kc.col_idx < table.columns.size() &&
          (table.columns[kc.col_idx].nullable ||
           table.columns[kc.col_idx].not_null_commit_ts > snapshot_read_ts)) {
        uk.nulls_distinct = true;
      }
      uk.columns.push_back(ColumnBinding{table_index, kc.col_idx});
    }
    if (all_projected && !uk.columns.empty()) {
      props->unique_keys.push_back(std::move(uk));
    }
  }
}

}  // namespace logical_props_detail

using logical_props_detail::AsDirectColRef;
using logical_props_detail::ExtractFdsFromPredicate;
using logical_props_detail::ExtractNonNullsFromPredicate;
using logical_props_detail::FinalizeProperties;
using logical_props_detail::IsConstFalseOrNull;
using logical_props_detail::IsNonNullExpr;

// =============================================================================
// Public Free Functions & `LogicalProperties` Query Methods
// =============================================================================

bool IsExactFdType(const LogicalType& type) noexcept {
  switch (type.id) {
    case TypeId::INT4:
    case TypeId::INT8:
    case TypeId::BOOLEAN:
    case TypeId::TEXT:
    case TypeId::NUMERIC:
    case TypeId::DATE:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
    case TypeId::UUID:
    case TypeId::BYTEA:
      return true;
    case TypeId::FLOAT8:
    case TypeId::INTERVAL:
    case TypeId::JSONB:
    case TypeId::JSONPATH:
    case TypeId::VECTOR:
    case TypeId::GEOMETRY:
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return false;
    case TypeId::ARRAY: {
      if (type.extra_info == nullptr) {
        return false;
      }
      return IsExactFdType(type.ArrayElemType());
    }
    case TypeId::STRUCT: {
      if (type.extra_info == nullptr) {
        return false;
      }
      const auto* st =
          static_cast<const StructTypeInfo*>(type.extra_info.get());
      for (const StructField& f : st->fields) {
        if (!IsExactFdType(f.type)) {
          return false;
        }
      }
      return true;
    }
  }
  return false;
}

bool LogicalProperties::IsNonNull(ColumnBinding b) const noexcept {
  return non_null_bindings.contains(b);
}

bool LogicalProperties::IsConstant(ColumnBinding b) const noexcept {
  if (max_one_row) {
    return true;
  }
  for (const FunctionalDependency& fd : functional_dependencies) {
    if (fd.determinant.empty() &&
        std::binary_search(fd.dependents.begin(), fd.dependents.end(), b)) {
      return true;
    }
  }
  return false;
}

bool LogicalProperties::HasUniqueKeySubsetOf(
    const ankerl::unordered_dense::set<ColumnBinding>& cols,
    bool require_strict) const noexcept {
  if (max_one_row) {
    return true;
  }
  for (const UniqueKey& key : unique_keys) {
    if (require_strict && key.nulls_distinct) {
      continue;
    }
    if (key.columns.empty()) {
      continue;
    }
    const bool all_in =
        std::all_of(key.columns.begin(), key.columns.end(),
                    [&](const ColumnBinding& b) { return cols.contains(b); });
    if (all_in) {
      return true;
    }
  }
  return false;
}

ankerl::unordered_dense::set<ColumnBinding> LogicalProperties::Closure(
    const ankerl::unordered_dense::set<ColumnBinding>& seed,
    const std::vector<ColumnBinding>& output_bindings) const {
  ankerl::unordered_dense::set<ColumnBinding> closure = seed;
  if (max_one_row) {
    closure.insert(output_bindings.begin(), output_bindings.end());
    return closure;
  }

  bool changed = true;
  while (changed) {
    changed = false;

    // 1. Apply explicit functional dependencies.
    for (const FunctionalDependency& fd : functional_dependencies) {
      const bool det_met = std::all_of(
          fd.determinant.begin(), fd.determinant.end(),
          [&](const ColumnBinding& b) { return closure.contains(b); });
      if (!det_met) {
        continue;
      }
      for (const ColumnBinding& dep : fd.dependents) {
        if (closure.insert(dep).second) {
          changed = true;
        }
      }
    }

    // 2. Any strict unique key covered by `closure` determines all outputs.
    for (const UniqueKey& key : unique_keys) {
      if (key.nulls_distinct || key.columns.empty()) {
        continue;
      }
      const bool key_met = std::all_of(
          key.columns.begin(), key.columns.end(),
          [&](const ColumnBinding& b) { return closure.contains(b); });
      if (key_met) {
        closure.insert(output_bindings.begin(), output_bindings.end());
        return closure;
      }
    }
  }

  return closure;
}

bool LogicalProperties::Determines(
    const ankerl::unordered_dense::set<ColumnBinding>& lhs, ColumnBinding rhs,
    const std::vector<ColumnBinding>& output_bindings) const {
  if (lhs.contains(rhs) || max_one_row) {
    return true;
  }
  return Closure(lhs, output_bindings).contains(rhs);
}

LogicalProperties RemapLogicalPropertiesByPosition(
    const LogicalProperties& prod_props,
    const std::vector<ColumnBinding>& prod_bindings,
    const std::vector<ColumnBinding>& target_bindings) {
  LogicalProperties out;
  out.estimated_rows = prod_props.estimated_rows;
  out.known_empty = prod_props.known_empty;
  out.max_one_row = prod_props.max_one_row;

  const size_t n = std::min(prod_bindings.size(), target_bindings.size());
  ankerl::unordered_dense::map<ColumnBinding, ColumnBinding> remap;
  remap.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    remap.emplace(prod_bindings[i], target_bindings[i]);
  }

  out.column_stats.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    if (const auto it = prod_props.column_stats.find(prod_bindings[i]);
        it != prod_props.column_stats.end()) {
      out.column_stats.emplace(target_bindings[i], it->second);
    }
  }

  for (const ColumnBinding& b : prod_props.non_null_bindings) {
    if (const auto it = remap.find(b); it != remap.end()) {
      out.non_null_bindings.insert(it->second);
    }
  }

  for (const UniqueKey& key : prod_props.unique_keys) {
    UniqueKey mapped;
    mapped.nulls_distinct = key.nulls_distinct;
    bool all_mapped = !key.columns.empty();
    for (const ColumnBinding& b : key.columns) {
      const auto it = remap.find(b);
      if (it == remap.end()) {
        all_mapped = false;
        break;
      }
      mapped.columns.push_back(it->second);
    }
    if (all_mapped) {
      out.unique_keys.push_back(std::move(mapped));
    }
  }

  for (const FunctionalDependency& fd : prod_props.functional_dependencies) {
    FunctionalDependency mapped;
    bool det_ok = true;
    for (const ColumnBinding& b : fd.determinant) {
      const auto it = remap.find(b);
      if (it == remap.end()) {
        det_ok = false;
        break;
      }
      mapped.determinant.push_back(it->second);
    }
    if (!det_ok) {
      continue;
    }
    for (const ColumnBinding& b : fd.dependents) {
      if (const auto it = remap.find(b); it != remap.end()) {
        mapped.dependents.push_back(it->second);
      }
    }
    if (!mapped.dependents.empty()) {
      out.functional_dependencies.push_back(std::move(mapped));
    }
  }

  FinalizeProperties(&out, target_bindings);
  return out;
}

LogicalProperties LogicalPropertyDeriver::ComputeFilterOrProjectionNode(
    const LogicalPlanNode& node) {
  switch (node.kind) {
    case LogicalPlanKind::FILTER: {
      const auto& filter = static_cast<const LogicalFilter&>(node);
      if (filter.children.empty() || filter.children[0] == nullptr) {
        return LogicalProperties{
            .estimated_rows = 0.0, .known_empty = true, .max_one_row = true};
      }

      LogicalProperties props = Derive(*filter.children[0]);
      if (props.known_empty || IsConstFalseOrNull(filter.predicate.get())) {
        props.known_empty = true;
        props.max_one_row = true;
        props.estimated_rows = 0.0;
        return props;
      }

      SelectivityConfig filter_sel_cfg = sel_cfg_;
      filter_sel_cfg.catalog = &catalog_;
      filter_sel_cfg.snapshot_read_ts = snapshot_read_ts_;
      const double sel = EstimateSelectivityLogical(
          filter.predicate.get(), props.column_stats, filter_sel_cfg);
      props.estimated_rows = props.estimated_rows * sel;
      ApplyFilterPinnedConstantsLogical(filter.predicate.get(),
                                        &props.column_stats);
      ExtractNonNullsFromPredicate(filter.predicate.get(),
                                   &props.non_null_bindings);
      ExtractFdsFromPredicate(filter.predicate.get(),
                              &props.functional_dependencies);

      // If every column of any catalog/derived unique key is pinned to a
      // non-NULL constant (e.g. `PK = c` or `UNIQUE = c`), at most one row can
      // survive regardless of whether the table has been `ANALYZE`d.
      if (!props.unique_keys.empty() && !props.column_stats.empty()) {
        ankerl::unordered_dense::set<ColumnBinding> pinned_cols;
        for (const auto& [b, src] : props.column_stats) {
          if (src.pinned_constant.has_value() &&
              !src.pinned_constant->IsNull()) {
            pinned_cols.insert(b);
          }
        }
        if (!pinned_cols.empty() &&
            props.HasUniqueKeySubsetOf(pinned_cols, /*require_strict=*/false)) {
          props.max_one_row = true;
          props.estimated_rows = std::min(props.estimated_rows, 1.0);
        }
      }
      return props;
    }

    case LogicalPlanKind::PROJECTION: {
      const auto& proj = static_cast<const LogicalProjection&>(node);
      if (proj.children.empty() || proj.children[0] == nullptr) {
        return LogicalProperties{
            .estimated_rows = 0.0, .known_empty = true, .max_one_row = true};
      }

      const LogicalProperties& child = Derive(*proj.children[0]);
      LogicalProperties out;
      out.estimated_rows = child.estimated_rows;
      out.known_empty = child.known_empty;
      out.max_one_row = child.max_one_row;

      const size_t n = std::min(proj.expressions.size(), proj.bindings.size());
      // Track direct pass-through mappings (first output alias per child
      // binding) and all injective output aliases for unique-key preservation.
      ankerl::unordered_dense::map<ColumnBinding, ColumnBinding> direct_map;
      ankerl::unordered_dense::map<ColumnBinding, std::vector<ColumnBinding>>
          all_injective;
      ankerl::unordered_dense::map<ColumnBinding, std::vector<ColumnBinding>>
          all_direct;

      for (size_t i = 0; i < n; ++i) {
        const BoundExpr* e = proj.expressions[i].get();
        const ColumnBinding out_b = proj.bindings[i];

        // Column statistics propagation (pass-through / cast / non-NULL const).
        if (const auto* ref = UnwrapCastColumnRef(e)) {
          if (const auto it = child.column_stats.find(ref->binding);
              it != child.column_stats.end()) {
            out.column_stats.emplace(out_b,
                                     ProjectColumnStatSource(e, it->second));
          }
        } else if (e != nullptr && e->kind == BoundExprKind::CONSTANT) {
          const Value& v = static_cast<const BoundConstantExpr&>(*e).value;
          if (!v.IsNull()) {
            ColumnStatSource src;
            src.col_type = e->return_type;
            src.pinned_constant = v;
            out.column_stats.emplace(out_b, std::move(src));
          }
        }

        // Non-NULL propagation (`Constant`, `ColumnRef`, recursive `CAST`).
        if (IsNonNullExpr(e, child.non_null_bindings)) {
          out.non_null_bindings.insert(out_b);
        }

        // Record direct pass-through and lossless injective mappings.
        if (const auto* dref = AsDirectColRef(e)) {
          direct_map.try_emplace(dref->binding, out_b);
          all_injective[dref->binding].push_back(out_b);
          all_direct[dref->binding].push_back(out_b);
        } else if (const auto* iref = UnwrapInjectiveColumnRef(e)) {
          all_injective[iref->binding].push_back(out_b);
        }
      }

      // Unique keys: preserve any child key whose columns all survive via
      // direct pass-through or lossless injective cast. Expand multi-alias
      // combinations (e.g., `SELECT id AS id1, id AS id2`) up to a small bound
      // so downstream `DISTINCT` / `JOIN` see uniqueness on every alias.
      constexpr size_t kMaxAliasVariantsPerKey = 8;
      for (const UniqueKey& key : child.unique_keys) {
        if (key.columns.empty()) {
          continue;
        }
        std::vector<const std::vector<ColumnBinding>*> col_aliases;
        col_aliases.reserve(key.columns.size());
        bool all_ok = true;
        for (const ColumnBinding& b : key.columns) {
          const auto it = all_injective.find(b);
          if (it == all_injective.end() || it->second.empty()) {
            all_ok = false;
            break;
          }
          col_aliases.push_back(&it->second);
        }
        if (!all_ok) {
          continue;
        }

        std::vector<std::vector<ColumnBinding>> variants(1);
        for (const auto* aliases : col_aliases) {
          std::vector<std::vector<ColumnBinding>> next;
          next.reserve(std::min(kMaxAliasVariantsPerKey,
                                variants.size() * aliases->size()));
          for (const auto& prefix : variants) {
            for (const ColumnBinding& alias_b : *aliases) {
              if (next.size() >= kMaxAliasVariantsPerKey) {
                break;
              }
              std::vector<ColumnBinding> extended = prefix;
              extended.push_back(alias_b);
              next.push_back(std::move(extended));
            }
            if (next.size() >= kMaxAliasVariantsPerKey) {
              break;
            }
          }
          variants = std::move(next);
        }
        for (auto& cols : variants) {
          out.unique_keys.push_back(
              UniqueKey{std::move(cols), key.nulls_distinct});
        }
      }

      // Functional dependencies:
      // 1. Remap child FDs surviving through direct pass-throughs, closing
      //    each surviving determinant under `child.Closure(...)` so transitive
      //    FDs (e.g. `o.cust_id -> c.id -> c.cname` in a view that projects
      //    `o.cust_id` and `c.cname` without projecting `c.id`) survive!
      for (const FunctionalDependency& fd : child.functional_dependencies) {
        FunctionalDependency mapped;
        ankerl::unordered_dense::set<ColumnBinding> det_set;
        det_set.reserve(fd.determinant.size());
        bool det_ok = true;
        for (const ColumnBinding& b : fd.determinant) {
          const auto it = direct_map.find(b);
          if (it == direct_map.end()) {
            det_ok = false;
            break;
          }
          mapped.determinant.push_back(it->second);
          det_set.insert(b);
        }
        if (!det_ok) {
          continue;
        }
        const ankerl::unordered_dense::set<ColumnBinding> closure =
            child.Closure(det_set, proj.children[0]->bindings);
        for (const ColumnBinding& b : closure) {
          if (det_set.contains(b)) {
            continue;
          }
          if (const auto it = direct_map.find(b); it != direct_map.end()) {
            mapped.dependents.push_back(it->second);
          }
        }
        if (!mapped.dependents.empty()) {
          out.functional_dependencies.push_back(std::move(mapped));
        }
      }

      // 2. Duplicate direct pass-through aliases (`SELECT x AS a, x AS b`) are
      //    mutually functionally equivalent for ALL types.
      for (const auto& [_, aliases] : all_direct) {
        if (aliases.size() < 2) {
          continue;
        }
        for (size_t i = 1; i < aliases.size(); ++i) {
          out.functional_dependencies.push_back(
              FunctionalDependency{{aliases[0]}, {aliases[i]}});
          out.functional_dependencies.push_back(
              FunctionalDependency{{aliases[i]}, {aliases[0]}});
        }
      }

      // 3. Pure local constants (`{} -> {out_b}`) and deterministic computed
      //    expressions over exact-equality projected inputs (`{refs} -> {out_b}`).
      ankerl::unordered_dense::map<ColumnBinding, LogicalType> child_types;
      const size_t cn = std::min(proj.children[0]->bindings.size(),
                                 proj.children[0]->schema.size());
      child_types.reserve(cn);
      for (size_t i = 0; i < cn; ++i) {
        child_types.emplace(proj.children[0]->bindings[i],
                            proj.children[0]->schema[i].type);
      }

      for (size_t i = 0; i < n; ++i) {
        const BoundExpr* e = proj.expressions[i].get();
        const ColumnBinding out_b = proj.bindings[i];
        if (e == nullptr || AsDirectColRef(e) != nullptr ||
            !IsPureLocalFdExpr(e)) {
          continue;
        }
        ankerl::unordered_dense::set<ColumnBinding> refs;
        CollectReferencedBindings(e, &refs);
        if (refs.empty()) {
          out.functional_dependencies.push_back(
              FunctionalDependency{{}, {out_b}});
          continue;
        }

        std::vector<ColumnBinding> det;
        det.reserve(refs.size());
        bool all_exact_and_projected = true;
        for (const ColumnBinding& r : refs) {
          const auto map_it = direct_map.find(r);
          const auto type_it = child_types.find(r);
          if (map_it == direct_map.end() || type_it == child_types.end() ||
              !IsExactFdType(type_it->second)) {
            all_exact_and_projected = false;
            break;
          }
          det.push_back(map_it->second);
        }
        if (all_exact_and_projected) {
          out.functional_dependencies.push_back(
              FunctionalDependency{std::move(det), {out_b}});
        }
      }

      return out;
    }

    case LogicalPlanKind::SUBQUERY: {
      if (node.children.empty() || node.children[0] == nullptr) {
        return LogicalProperties{
            .estimated_rows = 0.0, .known_empty = true, .max_one_row = true};
      }
      const LogicalProperties& child = Derive(*node.children[0]);
      return RemapLogicalPropertiesByPosition(child, node.children[0]->bindings,
                                              node.bindings);
    }

    default:
      return LogicalProperties{};
  }
}

}  // namespace rocksql
