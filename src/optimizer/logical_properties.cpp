// =============================================================================
// optimizer/logical_properties.cpp — LogicalProperties & Memoized Deriver
// =============================================================================
//
// Implements bottom-up derivation and O(N) scoped memoization of
// `LogicalProperties` across all 26 `LogicalPlanKind`s, strictly enforcing:
//   - PostgreSQL `NULLS DISTINCT` vs strict `IS NOT DISTINCT FROM` uniqueness
//   - MVCC `snapshot_read_ts` visibility on unique indexes
//   - Exact-equality FD type safety (excluding `FLOAT8`/`INTERVAL`/`JSONB`)
//   - Purity & locality guards (`!SUBQUERY`, `!OUTER_COLUMN_REF`, `!VOLATILE`)
//   - Separate `cte_producers` and `work_table_producers` RAII scopes
//   - Strict separation between statistical `row_count == 0` and semantic
//     `known_empty == true`
// =============================================================================

#include "optimizer/logical_properties.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr_visitor.hpp"
#include "catalog/pg_catalog_virtual.hpp"
#include "function/scalar_function.hpp"
#include "optimizer/correl_analysis.hpp"
#include "optimizer/expr_properties.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/outer_join_simplify.hpp"
#include "optimizer/selectivity_estimator.hpp"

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
           node.kind == BoundExprKind::GROUPING_FUNC;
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
bool IsNonNullExpr(
    const BoundExpr* expr,
    const ankerl::unordered_dense::set<ColumnBinding>& child_non_null) noexcept {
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

// Returns `true` if `expr` is a single `BoundColumnRefExpr` (no casts).
const BoundColumnRefExpr* AsDirectColRef(const BoundExpr* expr) noexcept {
  if (expr == nullptr || expr->kind != BoundExprKind::COLUMN_REF) {
    return nullptr;
  }
  const auto* ref = static_cast<const BoundColumnRefExpr*>(expr);
  return ref->binding.IsValid() ? ref : nullptr;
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
      if (allowed.contains(b) &&
          !std::binary_search(fd.determinant.begin(), fd.determinant.end(),
                              b)) {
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
void NormalizeUniqueKeys(LogicalProperties* props,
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

// Enforces all global output-scope & emptiness invariants on `props`.
void FinalizeProperties(LogicalProperties* props,
                        const std::vector<ColumnBinding>& output_bindings) {
  const ankerl::unordered_dense::set<ColumnBinding> allowed(output_bindings.begin(),
                                                  output_bindings.end());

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
    const BoundExpr* pred, ankerl::unordered_dense::set<ColumnBinding>* non_nulls) {
  if (pred == nullptr) {
    return;
  }
  std::vector<const BoundExpr*> conjuncts;
  CollectAndConjunctViews(pred, &conjuncts);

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
  CollectAndConjunctViews(pred, &conjuncts);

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
  CollectAndConjunctViews(join_cond, &conjuncts);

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

// Builds `LogicalColumnStatMap` for a base-table scan (`GET` / `INDEX_SCAN`).
// Stamps every projected column with a non-zero `scan_instance_id` derived
// from `table_index` so self-joins (`t t1 JOIN t t2`) never cross-contaminate
// single-scan multi-column MCV / dependency / backoff statistics.
LogicalColumnStatMap BuildBaseScanStatMap(
    uint64_t table_index, const TableCatalogEntry& table,
    const std::vector<uint32_t>& projected_col_indices, const CatalogView& catalog,
    const IndexScanSpec* spec = nullptr) {
  LogicalColumnStatMap out;
  auto sources = BuildScanColumnSources(table, projected_col_indices, catalog);
  if (spec != nullptr) {
    ApplyIndexSpecPinnedConstants(table, *spec, projected_col_indices,
                                  &sources);
  }
  const uint64_t scan_id = (table_index + 1u) & 0x7FFFFFFFFFFFFFFFULL;
  out.reserve(projected_col_indices.size());
  for (size_t i = 0; i < projected_col_indices.size() && i < sources.size();
       ++i) {
    sources[i].scan_instance_id = (scan_id == 0) ? 1u : scan_id;
    out.emplace(ColumnBinding{table_index, projected_col_indices[i]},
                std::move(sources[i]));
  }
  return out;
}

// Populates base-table `non_null_bindings` and `unique_keys` (respecting MVCC
// `snapshot_read_ts` on unique indexes).
void PopulateBaseTableConstraints(
    uint64_t table_index, const TableCatalogEntry& table,
    const std::vector<uint32_t>& projected_col_indices,
    uint64_t snapshot_read_ts, LogicalProperties* props) {
  ankerl::unordered_dense::set<uint32_t> projected_set(projected_col_indices.begin(),
                                             projected_col_indices.end());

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
    if (!idx.is_unique || idx.key_columns.empty() ||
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

// Returns `true` iff a single `IndexScanRange` has any `NULL` constant bound
// (which evaluates to 0 rows at runtime in `PhysicalIndexScan`).
bool IndexRangeHasNullConstBound(const IndexScanRange& rng) noexcept {
  auto is_null_const = [](const BoundExpr* e) noexcept {
    return e != nullptr && e->kind == BoundExprKind::CONSTANT &&
           static_cast<const BoundConstantExpr&>(*e).value.IsNull();
  };
  for (const auto& eq : rng.eq_prefix_exprs) {
    if (is_null_const(eq.get())) {
      return true;
    }
  }
  if (rng.range_low.has_value() && is_null_const(rng.range_low->expr.get())) {
    return true;
  }
  if (rng.range_high.has_value() && is_null_const(rng.range_high->expr.get())) {
    return true;
  }
  return false;
}

// Computes the exact post-LIMIT/OFFSET row count matching `cost_model.cpp`.
double EstimateLimitRowsLocal(double child_rows, const BoundExpr* limit_expr,
                              const BoundExpr* offset_expr) noexcept {
  const double offset_rows = static_cast<double>(
      CostModel::ExtractConstLimitValue(offset_expr).value_or(0));
  double rem = std::max(0.0, child_rows - offset_rows);

  if (limit_expr != nullptr) {
    if (const auto const_limit = CostModel::ExtractConstLimitValue(limit_expr);
        const_limit.has_value()) {
      rem = std::min(rem, static_cast<double>(*const_limit));
    } else {
      constexpr double kDefaultDynamicLimitRows = 10.0;
      rem = std::min(rem, kDefaultDynamicLimitRows);
    }
  }
  return rem;
}

// RAII scope guard for pushing/restoring one CTE or work-table entry inside
// `LogicalPropertyDeriver::active_ctes_`.
class ScopedCteEntry {
 public:
  ScopedCteEntry(
      ankerl::unordered_dense::map<uint64_t, CteProducerProperties>* map,
      uint64_t cte_id, CteProducerProperties entry)
      : map_(map), cte_id_(cte_id) {
    if (const auto it = map_->find(cte_id_); it != map_->end()) {
      prev_ = std::move(it->second);
      it->second = std::move(entry);
    } else {
      map_->emplace(cte_id_, std::move(entry));
    }
  }

  ~ScopedCteEntry() {
    if (prev_.has_value()) {
      (*map_)[cte_id_] = std::move(*prev_);
    } else {
      map_->erase(cte_id_);
    }
  }

  ScopedCteEntry(const ScopedCteEntry&) = delete;
  ScopedCteEntry& operator=(const ScopedCteEntry&) = delete;

 private:
  ankerl::unordered_dense::map<uint64_t, CteProducerProperties>* map_;
  uint64_t cte_id_;
  std::optional<CteProducerProperties> prev_;
};

}  // namespace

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
    const bool all_in = std::all_of(
        key.columns.begin(), key.columns.end(),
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

// =============================================================================
// `LogicalPropertyDeriver` Implementation
// =============================================================================

LogicalPropertyDeriver::LogicalPropertyDeriver(
    const CatalogView& catalog, uint64_t snapshot_read_ts,
    const CteLogicalPropertiesMap* outer_ctes, SelectivityConfig sel_cfg)
    : catalog_(catalog),
      snapshot_read_ts_(snapshot_read_ts),
      sel_cfg_(sel_cfg) {
  if (outer_ctes != nullptr) {
    active_ctes_ = *outer_ctes;
  }
}

void LogicalPropertyDeriver::Clear() noexcept {
  cache_index_.clear();
  cache_storage_.clear();
  cache_hits_ = 0;
  cache_misses_ = 0;
}

const LogicalProperties& LogicalPropertyDeriver::Derive(
    const LogicalPlanNode& node) {
  if (const auto it = cache_index_.find(&node); it != cache_index_.end()) {
    ++cache_hits_;
    return cache_storage_[it->second];
  }

  ++cache_misses_;
  LogicalProperties computed = ComputeNode(node);
  FinalizeProperties(&computed, node.bindings);

  const size_t slot = cache_storage_.size();
  cache_storage_.push_back(std::move(computed));
  cache_index_.emplace(&node, slot);
  return cache_storage_[slot];
}

LogicalProperties LogicalPropertyDeriver::ComputeNode(
    const LogicalPlanNode& node) {
  switch (node.kind) {
    case LogicalPlanKind::GET:
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::INDEX_SCAN:
    case LogicalPlanKind::MULTI_INDEX_SCAN:
    case LogicalPlanKind::VALUES:
    case LogicalPlanKind::TABLE_FUNC:
      return ComputeScanNode(node);

    case LogicalPlanKind::CTE_ANCHOR:
    case LogicalPlanKind::CTE_SCAN:
    case LogicalPlanKind::RECURSIVE_UNION:
    case LogicalPlanKind::WORK_TABLE_SCAN:
      return ComputeCteNode(node);

    case LogicalPlanKind::FILTER:
    case LogicalPlanKind::PROJECTION:
    case LogicalPlanKind::SUBQUERY:
      return ComputeFilterOrProjectionNode(node);

    case LogicalPlanKind::JOIN:
    case LogicalPlanKind::INDEX_NESTED_LOOP_JOIN:
    case LogicalPlanKind::DEPENDENT_JOIN:
      return ComputeJoinOrInljNode(node);

    case LogicalPlanKind::AGGREGATE:
    case LogicalPlanKind::WINDOW:
    case LogicalPlanKind::PARTITIONED_TOP_N:
    case LogicalPlanKind::DISTINCT:
      return ComputeAggregateOrWindowNode(node);

    case LogicalPlanKind::UNION:
    case LogicalPlanKind::SET_OP:
    case LogicalPlanKind::SORT:
    case LogicalPlanKind::LOCK_ROWS:
    case LogicalPlanKind::LIMIT:
    case LogicalPlanKind::INSERT:
    case LogicalPlanKind::UPDATE:
    case LogicalPlanKind::DELETE:
      return ComputeSetOpOrPassThroughNode(node);
  }
  return LogicalProperties{};
}

LogicalProperties LogicalPropertyDeriver::ComputeScanNode(
    const LogicalPlanNode& node) {
  switch (node.kind) {
    case LogicalPlanKind::GET: {
      const auto& get = static_cast<const LogicalGet&>(node);
      LogicalProperties props;
      if (get.table == nullptr) {
        props.estimated_rows = CostModel::kDefaultTableRows;
        return props;
      }
      props.estimated_rows =
          CostModel::EstimateSeqScanRows(*get.table, catalog_);
      props.column_stats = BuildBaseScanStatMap(
          get.table_index, *get.table, get.projected_col_indices, catalog_);
      PopulateBaseTableConstraints(get.table_index, *get.table,
                                   get.projected_col_indices, snapshot_read_ts_,
                                   &props);
      return props;
    }

    case LogicalPlanKind::VIRTUAL_SCAN: {
      const auto& vs = static_cast<const LogicalVirtualScan&>(node);
      LogicalProperties props;
      props.estimated_rows =
          EstimateVirtualTableRows(vs.virtual_table, catalog_);
      return props;
    }

    case LogicalPlanKind::INDEX_SCAN: {
      const auto& scan = static_cast<const LogicalIndexScan&>(node);
      LogicalProperties props;
      if (scan.table == nullptr) {
        props.estimated_rows = 1.0;
        return props;
      }

      const bool all_ranges_null_bound =
          !scan.spec.ranges.empty() &&
          std::all_of(scan.spec.ranges.begin(), scan.spec.ranges.end(),
                      IndexRangeHasNullConstBound);
      if (scan.spec.ranges.empty() || all_ranges_null_bound) {
        props.known_empty = true;
        props.max_one_row = true;
        props.estimated_rows = 0.0;
        return props;
      }

      const double base_rows =
          CostModel::EstimateSeqScanRows(*scan.table, catalog_);
      const double sel = CostModel::EstimateIndexSpecSelectivity(
          *scan.table, scan.spec, catalog_, sel_cfg_);
      double est_rows = base_rows * sel;
      if (scan.spec.AllPointLookups()) {
        est_rows =
            std::min(est_rows, static_cast<double>(scan.spec.ranges.size()));
      }
      props.estimated_rows = est_rows;

      props.column_stats = BuildBaseScanStatMap(scan.table_index, *scan.table,
                                                scan.projected_col_indices,
                                                catalog_, &scan.spec);
      PopulateBaseTableConstraints(scan.table_index, *scan.table,
                                   scan.projected_col_indices,
                                   snapshot_read_ts_, &props);

      // Determine the key column list of the scanned index.
      std::vector<uint32_t> key_cols;
      if (scan.spec.index.has_value()) {
        key_cols.reserve(scan.spec.index->key_columns.size());
        for (const IndexColumnDef& kc : scan.spec.index->key_columns) {
          key_cols.push_back(kc.col_idx);
        }
      } else {
        key_cols = scan.table->pk_col_indices;
      }

      // Common constrained key prefix across ALL ranges is guaranteed non-NULL
      // (RockSQL index range bounds exclude SQL NULLs).
      size_t min_constrained = key_cols.size();
      for (const IndexScanRange& rng : scan.spec.ranges) {
        size_t constrained = rng.eq_prefix_exprs.size();
        if (rng.range_low.has_value() || rng.range_high.has_value()) {
          constrained = std::min(key_cols.size(), constrained + 1);
        }
        min_constrained = std::min(min_constrained, constrained);
      }
      for (size_t i = 0; i < min_constrained && i < key_cols.size(); ++i) {
        props.non_null_bindings.insert(
            ColumnBinding{scan.table_index, key_cols[i]});
      }

      // Single-range scan: constant equality prefixes pin columns (`{} -> {b}`)
      // and MVCC-visible single point lookup guarantees `max_one_row`.
      if (scan.spec.ranges.size() == 1) {
        const IndexScanRange& rng = scan.spec.ranges[0];
        for (size_t i = 0;
             i < rng.eq_prefix_exprs.size() && i < key_cols.size(); ++i) {
          if (IsPureConstantExpr(rng.eq_prefix_exprs[i].get()) &&
              key_cols[i] < scan.table->columns.size() &&
              IsExactFdType(scan.table->columns[key_cols[i]].type)) {
            props.functional_dependencies.push_back(FunctionalDependency{
                {}, {ColumnBinding{scan.table_index, key_cols[i]}}});
          }
        }
        const bool index_visible =
            !scan.spec.index.has_value() ||
            scan.spec.index->created_commit_ts <= snapshot_read_ts_;
        if (rng.is_point_lookup && index_visible) {
          props.max_one_row = true;
        }
      }

      return props;
    }

    case LogicalPlanKind::MULTI_INDEX_SCAN: {
      const auto& scan = static_cast<const LogicalMultiIndexScan&>(node);
      LogicalProperties props;
      if (scan.table == nullptr) {
        props.estimated_rows = 1.0;
        return props;
      }

      const double base_rows =
          CostModel::EstimateSeqScanRows(*scan.table, catalog_);
      double combined_sel = 1.0;
      if (scan.fallback_predicate != nullptr) {
        std::vector<uint32_t> full_cols(scan.table->columns.size());
        for (uint32_t c = 0; c < static_cast<uint32_t>(full_cols.size()); ++c) {
          full_cols[c] = c;
        }
        LogicalColumnStatMap full_stats = BuildBaseScanStatMap(
            scan.table_index, *scan.table, full_cols, catalog_, nullptr);
        combined_sel = CostModel::EstimateLogicalSelectivity(
            scan.fallback_predicate.get(), full_stats, sel_cfg_);
      } else if (scan.combine_op == MultiIndexCombineOp::BITMAP_OR) {
        double prod_miss = 1.0;
        for (const IndexScanSpec& br : scan.branches) {
          const double bsel = CostModel::EstimateIndexSpecSelectivity(
              *scan.table, br, catalog_, sel_cfg_);
          prod_miss *= (1.0 - std::clamp(bsel, 0.0, 1.0));
        }
        combined_sel = 1.0 - prod_miss;
      } else {
        for (const IndexScanSpec& br : scan.branches) {
          const double bsel = CostModel::EstimateIndexSpecSelectivity(
              *scan.table, br, catalog_, sel_cfg_);
          combined_sel *= std::clamp(bsel, 0.0, 1.0);
        }
      }
      props.estimated_rows = std::max(1.0, base_rows * combined_sel);
      props.column_stats = BuildBaseScanStatMap(scan.table_index, *scan.table,
                                                scan.projected_col_indices,
                                                catalog_, nullptr);
      PopulateBaseTableConstraints(scan.table_index, *scan.table,
                                   scan.projected_col_indices,
                                   snapshot_read_ts_, &props);
      return props;
    }

    case LogicalPlanKind::VALUES: {
      const auto& vals = static_cast<const LogicalValues&>(node);
      LogicalProperties props;
      props.estimated_rows = static_cast<double>(vals.rows.size());
      props.known_empty = vals.rows.empty();
      props.max_one_row = (vals.rows.size() <= 1);
      if (vals.rows.empty() || vals.bindings.empty()) {
        return props;
      }

      const size_t ncols = vals.bindings.size();
      for (size_t c = 0; c < ncols; ++c) {
        bool all_const = true;
        bool all_non_null = true;
        uint64_t null_count = 0;
        std::vector<Value> distinct_non_nulls;

        for (const auto& row : vals.rows) {
          if (c >= row.size() || row[c] == nullptr ||
              row[c]->kind != BoundExprKind::CONSTANT) {
            all_const = false;
            all_non_null = false;
            break;
          }
          const Value& v = static_cast<const BoundConstantExpr&>(*row[c]).value;
          if (v.IsNull()) {
            all_non_null = false;
            ++null_count;
          } else {
            const bool seen = std::any_of(
                distinct_non_nulls.begin(), distinct_non_nulls.end(),
                [&](const Value& prev) {
                  return prev.Type() == v.Type() &&
                         CompareNonNullPgValues(prev, v) == 0;
                });
            if (!seen) {
              distinct_non_nulls.push_back(v);
            }
          }
        }

        if (all_non_null) {
          props.non_null_bindings.insert(vals.bindings[c]);
        }

        if (all_const) {
          ColumnStatSource src;
          if (c < vals.schema.size()) {
            src.col_type = vals.schema[c].type;
          }
          ColumnStats cs;
          cs.col_id = static_cast<uint32_t>(c);
          cs.null_frac = static_cast<double>(null_count) /
                         static_cast<double>(vals.rows.size());
          cs.ndv = static_cast<uint64_t>(distinct_non_nulls.size());
          src.col_stats = std::move(cs);

          if (null_count == 0 && distinct_non_nulls.size() == 1) {
            src.pinned_constant = distinct_non_nulls[0];
            if (IsExactFdType(src.col_type)) {
              props.functional_dependencies.push_back(
                  FunctionalDependency{{}, {vals.bindings[c]}});
            }
          } else if (null_count == vals.rows.size()) {
            props.functional_dependencies.push_back(
                FunctionalDependency{{}, {vals.bindings[c]}});
          }
          props.column_stats.emplace(vals.bindings[c], std::move(src));
        }
      }
      return props;
    }

    case LogicalPlanKind::TABLE_FUNC: {
      const auto& tf = static_cast<const LogicalTableFunc&>(node);
      const optimizer_detail::TableFuncEstimate est =
          optimizer_detail::EstimateTableFuncProperties(tf.func, tf.args,
                                                        tf.schema);

      LogicalProperties props;
      props.estimated_rows = est.estimated_rows;
      props.known_empty = est.known_empty;
      props.max_one_row = est.max_one_row;

      const size_t n = std::min(tf.bindings.size(), est.col_sources.size());
      for (size_t i = 0; i < n; ++i) {
        if (est.col_sources[i].col_stats.has_value()) {
          props.column_stats[tf.bindings[i]] = est.col_sources[i];
        }
      }
      if (!tf.bindings.empty()) {
        if (est.col0_non_null) {
          props.non_null_bindings.insert(tf.bindings[0]);
        }
        if (est.col0_unique) {
          props.unique_keys.push_back(
              UniqueKey{{tf.bindings[0]}, /*nulls_distinct=*/false});
        }
      }
      return props;
    }

    default:
      return LogicalProperties{};
  }
}

LogicalProperties LogicalPropertyDeriver::ComputeCteNode(
    const LogicalPlanNode& node) {
  switch (node.kind) {
    case LogicalPlanKind::CTE_ANCHOR: {
      const auto& anc = static_cast<const LogicalCteAnchor&>(node);
      if (anc.children.size() < 2 || anc.children[0] == nullptr ||
          anc.children[1] == nullptr) {
        return LogicalProperties{.estimated_rows = 0.0,
                                 .known_empty = true,
                                 .max_one_row = true};
      }

      const LogicalProperties prod_props = Derive(*anc.children[0]);
      ScopedCteEntry guard(
          &active_ctes_.cte_producers, anc.cte_id,
          CteProducerProperties{prod_props, anc.children[0]->bindings});
      return Derive(*anc.children[1]);
    }

    case LogicalPlanKind::CTE_SCAN: {
      const auto& cs = static_cast<const LogicalCteScan&>(node);
      if (const auto it = active_ctes_.cte_producers.find(cs.cte_id);
          it != active_ctes_.cte_producers.end()) {
        LogicalProperties remapped = RemapLogicalPropertiesByPosition(
            it->second.props, it->second.output_bindings, cs.bindings);

        // Assign fresh per-consumer `scan_instance_id`s for every non-zero
        // producer scan instance so CTE self-joins (`c c1 JOIN c c2`) remain
        // strictly isolated while columns from the same CTE scan stay grouped.
        ankerl::unordered_dense::map<uint64_t, uint64_t> id_remap;
        for (auto& [_, src] : remapped.column_stats) {
          if (src.scan_instance_id == 0) {
            continue;
          }
          auto [rit, inserted] = id_remap.try_emplace(src.scan_instance_id, 0u);
          if (inserted) {
            rit->second = 0x8000000000000000ULL | (++next_cte_scan_remap_id_);
          }
          src.scan_instance_id = rit->second;
        }
        return remapped;
      }
      LogicalProperties fallback;
      fallback.estimated_rows = 100.0;
      return fallback;
    }

    case LogicalPlanKind::RECURSIVE_UNION: {
      const auto& ru = static_cast<const LogicalRecursiveUnion&>(node);
      if (ru.children.size() < 2 || ru.children[0] == nullptr ||
          ru.children[1] == nullptr) {
        return LogicalProperties{.estimated_rows = 0.0,
                                 .known_empty = true,
                                 .max_one_row = true};
      }

      const LogicalProperties anchor_props = Derive(*ru.children[0]);

      // Build conservative working-table summary from `anchor_props` (clearing
      // pinned constants, keys, and non-nulls because recursive iterations may
      // produce new values, duplicates, or NULLs).
      LogicalProperties wt_props;
      wt_props.estimated_rows = anchor_props.estimated_rows;
      wt_props.known_empty = anchor_props.known_empty;
      wt_props.column_stats = anchor_props.column_stats;
      ClearPinnedConstantsLogical(&wt_props.column_stats);

      LogicalProperties rec_props;
      {
        ScopedCteEntry guard(
            &active_ctes_.work_table_producers, ru.cte_id,
            CteProducerProperties{std::move(wt_props),
                                  ru.children[0]->bindings});
        rec_props = Derive(*ru.children[1]);
      }

      LogicalProperties out;
      if (anchor_props.known_empty) {
        out.known_empty = true;
        out.max_one_row = true;
        out.estimated_rows = 0.0;
      } else {
        out.estimated_rows = std::max(1.0, anchor_props.estimated_rows * 10.0);
      }

      // Inherit anchor column stats (without pinned constants or scan instance
      // correlation IDs) positionally.
      const size_t n_anc =
          std::min(ru.children[0]->bindings.size(), ru.bindings.size());
      for (size_t i = 0; i < n_anc; ++i) {
        if (const auto it =
                anchor_props.column_stats.find(ru.children[0]->bindings[i]);
            it != anchor_props.column_stats.end()) {
          ColumnStatSource src = it->second;
          src.pinned_constant.reset();
          src.scan_instance_id = 0;
          out.column_stats.emplace(ru.bindings[i], std::move(src));
        }
      }

      // Non-null intersection of anchor and recursive term.
      const size_t n_rec =
          std::min(ru.children[1]->bindings.size(), ru.bindings.size());
      const size_t n_common = std::min(n_anc, n_rec);
      for (size_t i = 0; i < n_common; ++i) {
        if (anchor_props.non_null_bindings.contains(
                ru.children[0]->bindings[i]) &&
            rec_props.non_null_bindings.contains(ru.children[1]->bindings[i])) {
          out.non_null_bindings.insert(ru.bindings[i]);
        }
      }

      // Deduplicated `UNION` guarantees full-row strict uniqueness.
      if (!ru.union_all && !ru.bindings.empty()) {
        out.unique_keys.push_back(UniqueKey{ru.bindings, false});
      }
      return out;
    }

    case LogicalPlanKind::WORK_TABLE_SCAN: {
      const auto& wts = static_cast<const LogicalWorkTableScan&>(node);
      if (const auto it = active_ctes_.work_table_producers.find(wts.cte_id);
          it != active_ctes_.work_table_producers.end()) {
        return RemapLogicalPropertiesByPosition(
            it->second.props, it->second.output_bindings, wts.bindings);
      }
      LogicalProperties fallback;
      fallback.estimated_rows = 100.0;
      return fallback;
    }

    default:
      return LogicalProperties{};
  }
}

LogicalProperties LogicalPropertyDeriver::ComputeFilterOrProjectionNode(
    const LogicalPlanNode& node) {
  switch (node.kind) {
    case LogicalPlanKind::FILTER: {
      const auto& filter = static_cast<const LogicalFilter&>(node);
      if (filter.children.empty() || filter.children[0] == nullptr) {
        return LogicalProperties{.estimated_rows = 0.0,
                                 .known_empty = true,
                                 .max_one_row = true};
      }

      LogicalProperties props = Derive(*filter.children[0]);
      if (props.known_empty || IsConstFalseOrNull(filter.predicate.get())) {
        props.known_empty = true;
        props.max_one_row = true;
        props.estimated_rows = 0.0;
        return props;
      }

      const double sel = EstimateSelectivityLogical(
          filter.predicate.get(), props.column_stats, sel_cfg_);
      props.estimated_rows = props.estimated_rows * sel;
      ApplyFilterPinnedConstantsLogical(filter.predicate.get(),
                                        &props.column_stats);
      ExtractNonNullsFromPredicate(filter.predicate.get(),
                                   &props.non_null_bindings);
      ExtractFdsFromPredicate(filter.predicate.get(),
                              &props.functional_dependencies);
      return props;
    }

    case LogicalPlanKind::PROJECTION: {
      const auto& proj = static_cast<const LogicalProjection&>(node);
      if (proj.children.empty() || proj.children[0] == nullptr) {
        return LogicalProperties{.estimated_rows = 0.0,
                                 .known_empty = true,
                                 .max_one_row = true};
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
      ankerl::unordered_dense::map<ColumnBinding, std::vector<ColumnBinding>> all_direct;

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
          next.reserve(
              std::min(kMaxAliasVariantsPerKey, variants.size() * aliases->size()));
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
        return LogicalProperties{.estimated_rows = 0.0,
                                 .known_empty = true,
                                 .max_one_row = true};
      }
      const LogicalProperties& child = Derive(*node.children[0]);
      return RemapLogicalPropertiesByPosition(
          child, node.children[0]->bindings, node.bindings);
    }

    default:
      return LogicalProperties{};
  }
}

LogicalProperties LogicalPropertyDeriver::ComputeJoinOrInljNode(
    const LogicalPlanNode& node) {
  switch (node.kind) {
    case LogicalPlanKind::JOIN: {
      const auto& join = static_cast<const LogicalJoin&>(node);
      if (join.children.size() < 2 || join.children[0] == nullptr ||
          join.children[1] == nullptr) {
        return LogicalProperties{.estimated_rows = 0.0,
                                 .known_empty = true,
                                 .max_one_row = true};
      }

      const LogicalProperties left = Derive(*join.children[0]);
      const LogicalProperties right = Derive(*join.children[1]);

      const ankerl::unordered_dense::set<ColumnBinding> left_bindings(
          join.children[0]->bindings.begin(), join.children[0]->bindings.end());
      const ankerl::unordered_dense::set<ColumnBinding> right_bindings(
          join.children[1]->bindings.begin(), join.children[1]->bindings.end());

      const bool cond_false = IsConstFalseOrNull(join.condition.get());

      LogicalProperties out;
      // 1. Exact 9-JoinType `known_empty`.
      switch (join.join_type) {
        case JoinType::INNER:
        case JoinType::CROSS:
        case JoinType::SEMI:
          out.known_empty = left.known_empty || right.known_empty || cond_false;
          break;
        case JoinType::LEFT:
        case JoinType::ANTI:
        case JoinType::MARK:
        case JoinType::SINGLE:
          out.known_empty = left.known_empty;
          break;
        case JoinType::RIGHT:
          out.known_empty = right.known_empty;
          break;
        case JoinType::FULL:
          out.known_empty = left.known_empty && right.known_empty;
          break;
      }

      // 2. Column statistics propagation.
      out.column_stats = left.column_stats;
      LogicalColumnStatMap combined_for_est = left.column_stats;
      for (const auto& [k, v] : right.column_stats) {
        combined_for_est.emplace(k, v);
      }

      if (join.join_type != JoinType::SEMI &&
          join.join_type != JoinType::ANTI &&
          join.join_type != JoinType::MARK) {
        LogicalColumnStatMap r_stats = right.column_stats;
        if (join.join_type == JoinType::LEFT ||
            join.join_type == JoinType::FULL ||
            join.join_type == JoinType::SINGLE) {
          ClearPinnedConstantsLogical(&r_stats);
        }
        if (join.join_type == JoinType::RIGHT ||
            join.join_type == JoinType::FULL) {
          ClearPinnedConstantsLogical(&out.column_stats);
        }
        for (auto& [k, v] : r_stats) {
          out.column_stats.emplace(k, std::move(v));
        }
      }

      // 3. Cardinality estimation.
      if (out.known_empty) {
        out.estimated_rows = 0.0;
      } else {
        const CostEstimate l_est{left.estimated_rows, left.estimated_rows};
        const CostEstimate r_est{right.estimated_rows, right.estimated_rows};
        JoinCostContext join_ctx;
        join_ctx.catalog = catalog_;
        join_ctx.snapshot_read_ts = snapshot_read_ts_;
        out.estimated_rows =
            EstimateJoinStepLogical(join.join_type, l_est, r_est,
                                    join.condition.get(), combined_for_est,
                                    /*is_hash_join=*/true,
                                    kDefaultCostParameters, sel_cfg_, &join_ctx)
                .rows;
      }

      // 4. `non_null_bindings`, `functional_dependencies`, `max_one_row`, and
      //    `unique_keys`.
      const bool r_at_most_one =
          MatchesAtMostOneRow(right, left_bindings, join.condition.get());
      const bool l_at_most_one =
          MatchesAtMostOneRow(left, right_bindings, join.condition.get());

      switch (join.join_type) {
        case JoinType::INNER:
        case JoinType::CROSS:
          out.non_null_bindings = left.non_null_bindings;
          out.non_null_bindings.insert(right.non_null_bindings.begin(),
                                       right.non_null_bindings.end());
          ExtractNonNullsFromPredicate(join.condition.get(),
                                       &out.non_null_bindings);

          out.functional_dependencies = left.functional_dependencies;
          out.functional_dependencies.insert(
              out.functional_dependencies.end(),
              right.functional_dependencies.begin(),
              right.functional_dependencies.end());
          AppendKeyDerivedFds(left, join.children[0]->bindings,
                              /*nullable_side=*/false,
                              &out.functional_dependencies);
          AppendKeyDerivedFds(right, join.children[1]->bindings,
                              /*nullable_side=*/false,
                              &out.functional_dependencies);
          ExtractFdsFromPredicate(join.condition.get(),
                                  &out.functional_dependencies);

          out.max_one_row = out.known_empty ||
                            (left.max_one_row && r_at_most_one) ||
                            (right.max_one_row && l_at_most_one);
          if (r_at_most_one) {
            out.unique_keys.insert(out.unique_keys.end(),
                                   left.unique_keys.begin(),
                                   left.unique_keys.end());
          }
          if (l_at_most_one) {
            out.unique_keys.insert(out.unique_keys.end(),
                                   right.unique_keys.begin(),
                                   right.unique_keys.end());
          }
          AppendCompositeJoinKeys(left.unique_keys, right.unique_keys,
                                  &out.unique_keys);
          break;

        case JoinType::LEFT:
          out.non_null_bindings = left.non_null_bindings;
          out.functional_dependencies = left.functional_dependencies;
          AppendKeyDerivedFds(left, join.children[0]->bindings,
                              /*nullable_side=*/false,
                              &out.functional_dependencies);
          AppendKeyDerivedFds(right, join.children[1]->bindings,
                              /*nullable_side=*/true,
                              &out.functional_dependencies);
          out.max_one_row =
              left.known_empty || (left.max_one_row && r_at_most_one);
          if (r_at_most_one) {
            out.unique_keys.insert(out.unique_keys.end(),
                                   left.unique_keys.begin(),
                                   left.unique_keys.end());
          }
          AppendCompositeJoinKeys(left.unique_keys, right.unique_keys,
                                  &out.unique_keys);
          break;

        case JoinType::RIGHT:
          out.non_null_bindings = right.non_null_bindings;
          out.functional_dependencies = right.functional_dependencies;
          AppendKeyDerivedFds(right, join.children[1]->bindings,
                              /*nullable_side=*/false,
                              &out.functional_dependencies);
          AppendKeyDerivedFds(left, join.children[0]->bindings,
                              /*nullable_side=*/true,
                              &out.functional_dependencies);
          out.max_one_row =
              right.known_empty || (right.max_one_row && l_at_most_one);
          if (l_at_most_one) {
            out.unique_keys.insert(out.unique_keys.end(),
                                   right.unique_keys.begin(),
                                   right.unique_keys.end());
          }
          AppendCompositeJoinKeys(left.unique_keys, right.unique_keys,
                                  &out.unique_keys);
          break;

        case JoinType::FULL:
          out.max_one_row = out.known_empty ||
                            (left.known_empty && right.max_one_row) ||
                            (right.known_empty && left.max_one_row);
          // Emit composite key ONLY when both sides have strict non-empty keys
          // containing >= 1 provably non-NULL column (disjoint unmatched/matched
          // buckets).
          for (const UniqueKey& lk : left.unique_keys) {
            if (lk.nulls_distinct || lk.columns.empty()) {
              continue;
            }
            const bool l_has_nn = std::any_of(
                lk.columns.begin(), lk.columns.end(),
                [&](const ColumnBinding& b) {
                  return left.non_null_bindings.contains(b);
                });
            if (!l_has_nn) {
              continue;
            }
            for (const UniqueKey& rk : right.unique_keys) {
              if (rk.nulls_distinct || rk.columns.empty()) {
                continue;
              }
              const bool r_has_nn = std::any_of(
                  rk.columns.begin(), rk.columns.end(),
                  [&](const ColumnBinding& b) {
                    return right.non_null_bindings.contains(b);
                  });
              if (!r_has_nn) {
                continue;
              }
              UniqueKey combined;
              combined.columns.reserve(lk.columns.size() + rk.columns.size());
              combined.columns.insert(combined.columns.end(),
                                      lk.columns.begin(), lk.columns.end());
              combined.columns.insert(combined.columns.end(),
                                      rk.columns.begin(), rk.columns.end());
              combined.nulls_distinct = false;
              out.unique_keys.push_back(std::move(combined));
              if (out.unique_keys.size() >= kMaxUniqueKeys * 2) {
                break;
              }
            }
          }
          break;

        case JoinType::SEMI:
        case JoinType::ANTI:
        case JoinType::SINGLE:
          out.non_null_bindings = left.non_null_bindings;
          out.functional_dependencies = left.functional_dependencies;
          out.unique_keys = left.unique_keys;
          out.max_one_row = out.known_empty || left.max_one_row;
          break;

        case JoinType::MARK:
          out.non_null_bindings = left.non_null_bindings;
          if ((!join.mark_null_aware || right.known_empty) &&
              join.mark_binding.IsValid()) {
            out.non_null_bindings.insert(join.mark_binding);
          }
          out.functional_dependencies = left.functional_dependencies;
          out.unique_keys = left.unique_keys;
          out.max_one_row = out.known_empty || left.max_one_row;
          break;
      }

      return out;
    }

    case LogicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
      const auto& inlj = static_cast<const LogicalIndexNestedLoopJoin&>(node);
      if (inlj.children.size() < 2 || inlj.children[0] == nullptr ||
          inlj.children[1] == nullptr ||
          inlj.children[1]->kind != LogicalPlanKind::INDEX_SCAN) {
        return LogicalProperties{.estimated_rows = 0.0,
                                 .known_empty = true,
                                 .max_one_row = true};
      }

      // Explicitly derive BOTH children so root pre-warming caches them.
      const LogicalProperties outer = Derive(*inlj.children[0]);
      const LogicalProperties inner = Derive(*inlj.children[1]);
      const auto& inner_scan =
          static_cast<const LogicalIndexScan&>(*inlj.children[1]);

      LogicalProperties out;
      const bool residual_false =
          IsConstFalseOrNull(inlj.inner_residual_filter.get()) ||
          IsConstFalseOrNull(inlj.residual_condition.get());

      if (inlj.join_type == JoinType::INNER ||
          inlj.join_type == JoinType::SEMI) {
        out.known_empty =
            outer.known_empty || inner.known_empty || residual_false;
      } else {
        // `LEFT` and `ANTI` preserve outer rows even if inner yields 0 matches.
        out.known_empty = outer.known_empty;
      }

      out.column_stats = outer.column_stats;
      if (inlj.join_type != JoinType::SEMI &&
          inlj.join_type != JoinType::ANTI) {
        LogicalColumnStatMap inner_stats = inner.column_stats;
        if (inlj.join_type == JoinType::LEFT ||
            inlj.join_type == JoinType::FULL) {
          ClearPinnedConstantsLogical(&inner_stats);
        }
        for (auto& [k, v] : inner_stats) {
          out.column_stats.emplace(k, std::move(v));
        }
      }

      // Cardinality matching `CostModel::EstimateLogicalPlan(INLJ)`.
      if (out.known_empty || inner_scan.table == nullptr) {
        out.estimated_rows = out.known_empty ? 0.0 : outer.estimated_rows;
      } else {
        const double per_probe_rows = CostModel::EstimateInljPerProbeRows(
            *inner_scan.table, inner_scan.spec, catalog_, sel_cfg_);
        double residual_sel = 1.0;
        if (inlj.inner_residual_filter != nullptr) {
          residual_sel *= EstimateSelectivityLogical(
              inlj.inner_residual_filter.get(), inner.column_stats, sel_cfg_);
        }
        if (inlj.residual_condition != nullptr) {
          LogicalColumnStatMap combined = outer.column_stats;
          for (const auto& [b, src] : inner.column_stats) {
            combined.emplace(b, src);
          }
          residual_sel *= EstimateSelectivityLogical(
              inlj.residual_condition.get(), combined, sel_cfg_);
        }
        const double matched_rows = outer.estimated_rows * per_probe_rows *
                                    std::clamp(residual_sel, 0.0, 1.0);
        if (inlj.join_type == JoinType::LEFT) {
          out.estimated_rows = std::max(outer.estimated_rows, matched_rows);
        } else if (inlj.join_type == JoinType::SEMI) {
          out.estimated_rows =
              std::min(outer.estimated_rows, std::max(0.0, matched_rows));
        } else if (inlj.join_type == JoinType::ANTI) {
          out.estimated_rows = std::max(
              0.0, outer.estimated_rows -
                       std::min(outer.estimated_rows,
                                std::max(0.0, matched_rows)));
        } else {
          out.estimated_rows = matched_rows;
        }
      }

      // Single-range MVCC-visible point lookup guarantees at most 1 inner row
      // per outer row.
      const bool index_visible =
          !inner_scan.spec.index.has_value() ||
          inner_scan.spec.index->created_commit_ts <= snapshot_read_ts_;
      const bool inner_at_most_one =
          inner.max_one_row ||
          (inner_scan.spec.ranges.size() == 1 &&
           inner_scan.spec.AllPointLookups() && index_visible);

      if (inlj.join_type == JoinType::INNER) {
        out.non_null_bindings = outer.non_null_bindings;
        out.non_null_bindings.insert(inner.non_null_bindings.begin(),
                                     inner.non_null_bindings.end());
        ExtractNonNullsFromPredicate(inlj.inner_residual_filter.get(),
                                     &out.non_null_bindings);
        ExtractNonNullsFromPredicate(inlj.residual_condition.get(),
                                     &out.non_null_bindings);

        out.functional_dependencies = outer.functional_dependencies;
        out.functional_dependencies.insert(
            out.functional_dependencies.end(),
            inner.functional_dependencies.begin(),
            inner.functional_dependencies.end());
        ExtractFdsFromPredicate(inlj.inner_residual_filter.get(),
                                &out.functional_dependencies);
        ExtractFdsFromPredicate(inlj.residual_condition.get(),
                                &out.functional_dependencies);

        out.max_one_row =
            out.known_empty || (outer.max_one_row && inner_at_most_one);
        if (inner_at_most_one) {
          out.unique_keys.insert(out.unique_keys.end(),
                                 outer.unique_keys.begin(),
                                 outer.unique_keys.end());
        }
        AppendCompositeJoinKeys(outer.unique_keys, inner.unique_keys,
                                &out.unique_keys);
      } else if (inlj.join_type == JoinType::LEFT) {
        // Strictly preserve ONLY `outer` non-nulls & FDs (never leak inner
        // residual non-nulls across a `LEFT` join).
        out.non_null_bindings = outer.non_null_bindings;
        out.functional_dependencies = outer.functional_dependencies;
        out.max_one_row =
            outer.known_empty || (outer.max_one_row && inner_at_most_one);
        if (inner_at_most_one) {
          out.unique_keys.insert(out.unique_keys.end(),
                                 outer.unique_keys.begin(),
                                 outer.unique_keys.end());
        }
        AppendCompositeJoinKeys(outer.unique_keys, inner.unique_keys,
                                &out.unique_keys);
      } else {
        // `SEMI` / `ANTI`.
        out.non_null_bindings = outer.non_null_bindings;
        out.functional_dependencies = outer.functional_dependencies;
        out.unique_keys = outer.unique_keys;
        out.max_one_row = out.known_empty || outer.max_one_row;
      }

      return out;
    }

    case LogicalPlanKind::DEPENDENT_JOIN: {
      const auto& dj = static_cast<const LogicalDependentJoin&>(node);
      if (dj.children.size() < 2 || dj.children[0] == nullptr ||
          dj.children[1] == nullptr) {
        return LogicalProperties{.estimated_rows = 0.0,
                                 .known_empty = true,
                                 .max_one_row = true};
      }

      const LogicalProperties left = Derive(*dj.children[0]);
      const LogicalProperties right = Derive(*dj.children[1]);

      LogicalProperties out;
      if (dj.join_type == JoinType::INNER || dj.join_type == JoinType::SEMI) {
        out.known_empty = left.known_empty || right.known_empty;
      } else {
        out.known_empty = left.known_empty;
      }

      out.column_stats = left.column_stats;
      if (dj.join_type != JoinType::SEMI && dj.join_type != JoinType::ANTI &&
          dj.join_type != JoinType::MARK) {
        LogicalColumnStatMap r_stats = right.column_stats;
        if (dj.join_type == JoinType::LEFT ||
            dj.join_type == JoinType::SINGLE) {
          ClearPinnedConstantsLogical(&r_stats);
        }
        for (auto& [k, v] : r_stats) {
          out.column_stats.emplace(k, std::move(v));
        }
      }

      if (out.known_empty) {
        out.estimated_rows = 0.0;
      } else if (dj.join_type == JoinType::INNER) {
        out.estimated_rows =
            left.estimated_rows * std::max(1.0, right.estimated_rows);
      } else if (dj.join_type == JoinType::LEFT) {
        out.estimated_rows = std::max(
            left.estimated_rows, left.estimated_rows * right.estimated_rows);
      } else if (dj.join_type == JoinType::SEMI ||
                 dj.join_type == JoinType::ANTI) {
        out.estimated_rows = left.estimated_rows * 0.5;
      } else {
        out.estimated_rows = left.estimated_rows;
      }

      out.non_null_bindings = left.non_null_bindings;
      out.functional_dependencies = left.functional_dependencies;
      if (dj.join_type == JoinType::INNER) {
        out.non_null_bindings.insert(right.non_null_bindings.begin(),
                                     right.non_null_bindings.end());
        out.functional_dependencies.insert(
            out.functional_dependencies.end(),
            right.functional_dependencies.begin(),
            right.functional_dependencies.end());
        out.max_one_row =
            out.known_empty || (left.max_one_row && right.max_one_row);
        if (right.max_one_row) {
          out.unique_keys = left.unique_keys;
        }
      } else if (dj.join_type == JoinType::LEFT) {
        out.max_one_row =
            left.known_empty || (left.max_one_row && right.max_one_row);
        if (right.max_one_row) {
          out.unique_keys = left.unique_keys;
        }
      } else {
        // `SEMI` / `ANTI` / `MARK` / `SINGLE`.
        if (dj.join_type == JoinType::MARK &&
            (!dj.mark_null_aware || right.known_empty) &&
            dj.mark_binding.IsValid()) {
          out.non_null_bindings.insert(dj.mark_binding);
        }
        out.unique_keys = left.unique_keys;
        out.max_one_row = out.known_empty || left.max_one_row;
      }

      return out;
    }

    default:
      return LogicalProperties{};
  }
}

LogicalProperties LogicalPropertyDeriver::ComputeAggregateOrWindowNode(
    const LogicalPlanNode& node) {
  switch (node.kind) {
    case LogicalPlanKind::AGGREGATE: {
      const auto& agg = static_cast<const LogicalAggregate&>(node);
      if (agg.children.empty() || agg.children[0] == nullptr) {
        return LogicalProperties{.estimated_rows = 1.0, .max_one_row = true};
      }

      const LogicalProperties& child = Derive(*agg.children[0]);
      LogicalProperties out;

      // Count empty grouping sets accurately (`ROLLUP(a)` / `CUBE(a)` /
      // `GROUPING SETS ((a), ())` emit 1 row per empty set even on empty input).
      size_t empty_set_count = 0;
      if (agg.grouping_sets.empty()) {
        empty_set_count = agg.group_by.empty() ? 1 : 0;
      } else {
        for (const auto& gs : agg.grouping_sets) {
          if (gs.empty()) {
            ++empty_set_count;
          }
        }
      }

      const size_t set_count =
          agg.grouping_sets.empty() ? 1 : agg.grouping_sets.size();

      if (child.known_empty) {
        out.known_empty = (empty_set_count == 0);
        out.max_one_row = (empty_set_count <= 1);
        out.estimated_rows = static_cast<double>(empty_set_count);
      } else if (agg.group_by.empty()) {
        out.estimated_rows = static_cast<double>(set_count);
        out.max_one_row = (set_count <= 1);
      } else {
        auto estimate_set_ndv = [&](const std::vector<size_t>& indices) {
          std::vector<const BoundExpr*> active_exprs;
          active_exprs.reserve(indices.size());
          for (size_t idx : indices) {
            if (idx < agg.group_by.size()) {
              active_exprs.push_back(agg.group_by[idx].get());
            } else {
              active_exprs.push_back(nullptr);
            }
          }
          return EstimateMultiColDistinctRowsLogical(
              active_exprs, child.column_stats, child.estimated_rows,
              sel_cfg_.enable_extended_stats, /*unknown_col_default_ndv=*/10.0);
        };

        double out_rows = 0.0;
        if (agg.grouping_sets.empty()) {
          std::vector<size_t> all_idx(agg.group_by.size());
          for (size_t i = 0; i < agg.group_by.size(); ++i) {
            all_idx[i] = i;
          }
          out_rows = estimate_set_ndv(all_idx);
        } else {
          for (const auto& gs : agg.grouping_sets) {
            out_rows += gs.empty() ? 1.0 : estimate_set_ndv(gs);
          }
        }
        out.estimated_rows = std::max(1.0, out_rows);
        out.max_one_row =
            (set_count <= 1 && (empty_set_count == 1 || child.max_one_row));
      }

      // Compute the intersection of active `group_by` indices across all
      // grouping sets (columns omitted by any set get NULL-padded).
      ankerl::unordered_dense::set<size_t> common_gb_indices;
      if (agg.grouping_sets.empty()) {
        for (size_t i = 0; i < agg.group_by.size(); ++i) {
          common_gb_indices.insert(i);
        }
      } else {
        common_gb_indices.insert(agg.grouping_sets[0].begin(),
                                 agg.grouping_sets[0].end());
        for (size_t s = 1; s < agg.grouping_sets.size(); ++s) {
          ankerl::unordered_dense::set<size_t> cur(agg.grouping_sets[s].begin(),
                                         agg.grouping_sets[s].end());
          for (auto it = common_gb_indices.begin();
               it != common_gb_indices.end();) {
            if (!cur.contains(*it)) {
              it = common_gb_indices.erase(it);
            } else {
              ++it;
            }
          }
        }
      }

      // Propagate `group_by` column stats & non-nulls.
      for (size_t i = 0; i < agg.group_by.size() && i < agg.bindings.size();
           ++i) {
        const bool in_all_sets = common_gb_indices.contains(i);
        if (in_all_sets) {
          if (const auto* ref = UnwrapCastColumnRef(agg.group_by[i].get())) {
            if (const auto it = child.column_stats.find(ref->binding);
                it != child.column_stats.end()) {
              ColumnStatSource src =
                  ProjectColumnStatSource(agg.group_by[i].get(), it->second);
              out.column_stats.emplace(agg.bindings[i], std::move(src));
            }
          }
          if (IsNonNullExpr(agg.group_by[i].get(), child.non_null_bindings)) {
            out.non_null_bindings.insert(agg.bindings[i]);
          }
        }
      }

      // `COUNT(...)` aggregates and `GROUPING(...)` bitmasks are always non-NULL.
      const size_t gb_count = agg.group_by.size();
      for (size_t a = 0; a < agg.aggregates.size(); ++a) {
        const size_t slot = gb_count + a;
        if (slot < agg.bindings.size() && agg.aggregates[a] != nullptr &&
            agg.aggregates[a]->func != nullptr &&
            agg.aggregates[a]->func->name == "count") {
          out.non_null_bindings.insert(agg.bindings[slot]);
        }
      }
      const size_t gf_offset = gb_count + agg.aggregates.size();
      for (size_t f = 0; f < agg.grouping_func_args.size(); ++f) {
        const size_t slot = gf_offset + f;
        if (slot < agg.bindings.size()) {
          out.non_null_bindings.insert(agg.bindings[slot]);
        }
      }

      // Single grouping set: active `group_by` output bindings form a strict
      // unique key (`IS NOT DISTINCT FROM`).
      if (set_count == 1) {
        std::vector<ColumnBinding> key_cols;
        if (agg.grouping_sets.empty()) {
          for (size_t i = 0; i < agg.group_by.size() && i < agg.bindings.size();
               ++i) {
            key_cols.push_back(agg.bindings[i]);
          }
        } else {
          for (size_t idx : agg.grouping_sets[0]) {
            if (idx < agg.bindings.size()) {
              key_cols.push_back(agg.bindings[idx]);
            }
          }
        }
        if (!key_cols.empty()) {
          out.unique_keys.push_back(UniqueKey{std::move(key_cols), false});
        }
      }

      return out;
    }

    case LogicalPlanKind::WINDOW: {
      const auto& win = static_cast<const LogicalWindow&>(node);
      if (win.children.empty() || win.children[0] == nullptr) {
        return LogicalProperties{.estimated_rows = 0.0,
                                 .known_empty = true,
                                 .max_one_row = true};
      }

      LogicalProperties out = Derive(*win.children[0]);
      const size_t child_cols = win.children[0]->bindings.size();

      // Check whether `partition_by` consists purely of direct non-volatile
      // column references (for `ROW_NUMBER()` unique key derivation).
      std::vector<ColumnBinding> part_bindings;
      bool part_all_direct = true;
      for (const auto& p : win.partition_by) {
        if (const auto* ref = AsDirectColRef(p.get())) {
          part_bindings.push_back(ref->binding);
        } else {
          part_all_direct = false;
          break;
        }
      }

      for (size_t i = 0; i < win.windows.size(); ++i) {
        const size_t slot = child_cols + i;
        if (slot >= win.bindings.size() || win.windows[i] == nullptr) {
          continue;
        }
        const BoundWindowExpr& we = *win.windows[i];
        const ColumnBinding win_b = win.bindings[slot];

        switch (we.win_kind) {
          case WindowFuncKind::ROW_NUMBER:
            out.non_null_bindings.insert(win_b);
            if (part_all_direct) {
              std::vector<ColumnBinding> key = part_bindings;
              key.push_back(win_b);
              out.unique_keys.push_back(UniqueKey{std::move(key), false});
            }
            break;
          case WindowFuncKind::RANK:
          case WindowFuncKind::DENSE_RANK:
          case WindowFuncKind::PERCENT_RANK:
          case WindowFuncKind::CUME_DIST:
            out.non_null_bindings.insert(win_b);
            break;
          case WindowFuncKind::NTILE:
            // `NTILE(NULL)` returns SQL `NULL` (window.cpp:1234-1237).
            if (!we.args.empty() &&
                IsNonNullExpr(we.args[0].get(), out.non_null_bindings)) {
              out.non_null_bindings.insert(win_b);
            }
            break;
          case WindowFuncKind::AGGREGATE:
            if (we.agg_func != nullptr && we.agg_func->name == "count") {
              out.non_null_bindings.insert(win_b);
            }
            break;
          default:
            break;
        }
      }

      return out;
    }

    case LogicalPlanKind::PARTITIONED_TOP_N: {
      const auto& ptn = static_cast<const LogicalPartitionedTopN&>(node);
      if (ptn.children.empty() || ptn.children[0] == nullptr) {
        return LogicalProperties{.estimated_rows = 0.0,
                                 .known_empty = true,
                                 .max_one_row = true};
      }

      LogicalProperties out = Derive(*ptn.children[0]);
      if (!out.known_empty) {
        double part_ndv = 1.0;
        if (!ptn.partition_by.empty()) {
          std::vector<const BoundExpr*> part_exprs;
          part_exprs.reserve(ptn.partition_by.size());
          for (const auto& p : ptn.partition_by) {
            part_exprs.push_back(p.get());
          }
          part_ndv = EstimateMultiColDistinctRowsLogical(
              part_exprs, out.column_stats, out.estimated_rows,
              sel_cfg_.enable_extended_stats,
              /*unknown_col_default_ndv=*/10.0);
        }
        const double est_cap =
            part_ndv * static_cast<double>(std::max<int64_t>(1, ptn.limit_k));
        out.estimated_rows = std::min(out.estimated_rows, std::max(1.0, est_cap));
        if (ptn.partition_by.empty() && ptn.limit_k <= 1 &&
            ptn.func_kind == PartitionedTopNFunc::ROW_NUMBER) {
          out.max_one_row = true;
        }
      }

      if (!ptn.bindings.empty()) {
        const ColumnBinding rank_b = ptn.bindings.back();
        out.non_null_bindings.insert(rank_b);
        if (ptn.func_kind == PartitionedTopNFunc::ROW_NUMBER) {
          std::vector<ColumnBinding> part_bindings;
          bool part_all_direct = true;
          for (const auto& p : ptn.partition_by) {
            if (const auto* ref = AsDirectColRef(p.get())) {
              part_bindings.push_back(ref->binding);
            } else {
              part_all_direct = false;
              break;
            }
          }
          if (part_all_direct) {
            part_bindings.push_back(rank_b);
            out.unique_keys.push_back(UniqueKey{std::move(part_bindings), false});
          }
        }
      }
      return out;
    }

    case LogicalPlanKind::DISTINCT: {
      const auto& dist = static_cast<const LogicalDistinct&>(node);
      if (dist.children.empty() || dist.children[0] == nullptr) {
        return LogicalProperties{.estimated_rows = 0.0,
                                 .known_empty = true,
                                 .max_one_row = true};
      }

      LogicalProperties out = Derive(*dist.children[0]);
      if (out.known_empty) {
        out.estimated_rows = 0.0;
        return out;
      }

      const ankerl::unordered_dense::set<ColumnBinding> all_cols(
          dist.bindings.begin(), dist.bindings.end());
      if (!out.max_one_row &&
          !out.HasUniqueKeySubsetOf(all_cols, /*require_strict=*/true)) {
        if (const auto ext_rows = EstimateDistinctNodeRowsLogical(
                dist.bindings, out.column_stats, out.estimated_rows,
                sel_cfg_.enable_extended_stats);
            ext_rows.has_value()) {
          out.estimated_rows = *ext_rows;
        } else {
          out.estimated_rows = out.estimated_rows * 0.7;
        }
      }

      if (!dist.bindings.empty()) {
        out.unique_keys.push_back(UniqueKey{dist.bindings, false});
      }
      return out;
    }

    default:
      return LogicalProperties{};
  }
}

LogicalProperties LogicalPropertyDeriver::ComputeSetOpOrPassThroughNode(
    const LogicalPlanNode& node) {
  switch (node.kind) {
    case LogicalPlanKind::UNION: {
      LogicalProperties out;
      out.estimated_rows = 0.0;

      std::vector<const LogicalPlanNode*> non_empty_nodes;
      std::vector<LogicalProperties> non_empty_props;
      for (const auto& ch : node.children) {
        if (ch == nullptr) {
          continue;
        }
        LogicalProperties cp = Derive(*ch);
        out.estimated_rows += cp.estimated_rows;
        if (!cp.known_empty) {
          non_empty_nodes.push_back(ch.get());
          non_empty_props.push_back(std::move(cp));
        }
      }

      if (non_empty_props.empty()) {
        out.known_empty = true;
        out.max_one_row = true;
        out.estimated_rows = 0.0;
        return out;
      }

      if (non_empty_props.size() == 1) {
        return RemapLogicalPropertiesByPosition(
            non_empty_props[0], non_empty_nodes[0]->bindings, node.bindings);
      }

      out.max_one_row = false;
      const size_t ncols = node.bindings.size();
      for (size_t c = 0; c < ncols; ++c) {
        // Non-null intersection across all non-empty branches.
        bool all_nn = true;
        bool all_have_stats = true;
        bool all_same_pin = true;
        std::optional<Value> first_pin;
        double weighted_nulls = 0.0;
        double total_rows = 0.0;
        uint64_t sum_ndv = 0;

        for (size_t b = 0; b < non_empty_props.size(); ++b) {
          const auto& br_bindings = non_empty_nodes[b]->bindings;
          const auto& br_props = non_empty_props[b];
          if (c >= br_bindings.size()) {
            all_nn = false;
            all_have_stats = false;
            all_same_pin = false;
            break;
          }
          const ColumnBinding br_b = br_bindings[c];
          if (!br_props.non_null_bindings.contains(br_b)) {
            all_nn = false;
          }

          const auto sit = br_props.column_stats.find(br_b);
          if (sit == br_props.column_stats.end()) {
            all_have_stats = false;
            all_same_pin = false;
            continue;
          }

          const ColumnStatSource& src = sit->second;
          if (!src.pinned_constant.has_value()) {
            all_same_pin = false;
          } else if (!first_pin.has_value()) {
            first_pin = src.pinned_constant;
          } else if (!(first_pin->Type() == src.pinned_constant->Type() &&
                       !first_pin->IsNull() &&
                       !src.pinned_constant->IsNull() &&
                       CompareNonNullPgValues(*first_pin,
                                               *src.pinned_constant) == 0)) {
            all_same_pin = false;
          }

          if (!src.col_stats.has_value()) {
            all_have_stats = false;
          } else {
            const double br_rows = std::max(0.0, br_props.estimated_rows);
            total_rows += br_rows;
            weighted_nulls += br_rows * src.col_stats->null_frac;
            sum_ndv += src.col_stats->ndv;
          }
        }

        if (all_nn) {
          out.non_null_bindings.insert(node.bindings[c]);
        }

        if (all_have_stats || (all_same_pin && first_pin.has_value())) {
          ColumnStatSource merged;
          if (c < node.schema.size()) {
            merged.col_type = node.schema[c].type;
          }
          if (all_have_stats) {
            ColumnStats cs;
            cs.col_id = static_cast<uint32_t>(c);
            cs.null_frac = (total_rows > 0.0)
                               ? std::clamp(weighted_nulls / total_rows, 0.0, 1.0)
                               : 0.0;
            const double row_cap_d = std::max(1.0, out.estimated_rows);
            const double sum_ndv_d = static_cast<double>(sum_ndv);
            constexpr double kMaxU64Safe = 18446744073709549568.0;  // 2^64 - 2048
            const double capped_ndv =
                std::min({sum_ndv_d, row_cap_d, kMaxU64Safe});
            cs.ndv = (capped_ndv >= kMaxU64Safe)
                         ? std::numeric_limits<uint64_t>::max()
                         : static_cast<uint64_t>(capped_ndv);
            merged.col_stats = std::move(cs);
          }
          if (all_same_pin && first_pin.has_value()) {
            merged.pinned_constant = *first_pin;
          }
          out.column_stats.emplace(node.bindings[c], std::move(merged));
        }
      }

      return out;
    }

    case LogicalPlanKind::SET_OP: {
      const auto& s = static_cast<const LogicalSetOp&>(node);
      if (s.children.size() < 2 || s.children[0] == nullptr ||
          s.children[1] == nullptr) {
        return LogicalProperties{.estimated_rows = 0.0,
                                 .known_empty = true,
                                 .max_one_row = true};
      }

      const LogicalProperties left = Derive(*s.children[0]);
      const LogicalProperties right = Derive(*s.children[1]);

      const bool is_intersect = (s.op == ast::SetOpKind::INTERSECT ||
                                 s.op == ast::SetOpKind::INTERSECT_ALL);
      const bool is_dedup = (s.op == ast::SetOpKind::INTERSECT ||
                             s.op == ast::SetOpKind::EXCEPT);

      LogicalProperties out = RemapLogicalPropertiesByPosition(
          left, s.children[0]->bindings, s.bindings);

      // Set operations (`INTERSECT` / `EXCEPT`) alter joint multi-column
      // distributions across branches; clear `scan_instance_id` so downstream
      // operators do not reuse single-table extended stats over set-op outputs.
      for (auto& [_, src] : out.column_stats) {
        src.scan_instance_id = 0;
      }

      if (is_intersect) {
        out.known_empty = left.known_empty || right.known_empty;
        out.max_one_row =
            out.known_empty || left.max_one_row || right.max_one_row;
        // For `INTERSECT`, a row survives iff it appears in BOTH inputs, so
        // non-nulls and unique keys from `right` ALSO hold on output!
        const LogicalProperties right_remapped =
            RemapLogicalPropertiesByPosition(right, s.children[1]->bindings,
                                             s.bindings);
        out.non_null_bindings.insert(right_remapped.non_null_bindings.begin(),
                                     right_remapped.non_null_bindings.end());
        out.unique_keys.insert(out.unique_keys.end(),
                               right_remapped.unique_keys.begin(),
                               right_remapped.unique_keys.end());
      } else {
        out.known_empty = left.known_empty;
        out.max_one_row = out.known_empty || left.max_one_row;
      }

      if (out.known_empty) {
        out.estimated_rows = 0.0;
      } else {
        std::vector<const ColumnStatSource*> left_srcs;
        left_srcs.reserve(s.children[0]->bindings.size());
        for (const ColumnBinding& b : s.children[0]->bindings) {
          const auto it = left.column_stats.find(b);
          left_srcs.push_back(
              (it != left.column_stats.end()) ? &it->second : nullptr);
        }

        std::vector<const ColumnStatSource*> right_srcs;
        right_srcs.reserve(s.children[1]->bindings.size());
        for (const ColumnBinding& b : s.children[1]->bindings) {
          const auto it = right.column_stats.find(b);
          right_srcs.push_back(
              (it != right.column_stats.end()) ? &it->second : nullptr);
        }

        out.estimated_rows = optimizer_detail::EstimateSetOpRows(
            s.op, left.estimated_rows, right.estimated_rows, left_srcs,
            right_srcs, sel_cfg_.enable_extended_stats);
      }

      if (is_dedup && !s.bindings.empty()) {
        out.unique_keys.push_back(UniqueKey{s.bindings, false});
      }
      return out;
    }

    case LogicalPlanKind::SORT:
    case LogicalPlanKind::LOCK_ROWS: {
      if (node.children.empty() || node.children[0] == nullptr) {
        return LogicalProperties{.estimated_rows = 0.0,
                                 .known_empty = true,
                                 .max_one_row = true};
      }
      return Derive(*node.children[0]);
    }

    case LogicalPlanKind::LIMIT: {
      const auto& lim = static_cast<const LogicalLimit&>(node);
      if (lim.children.empty() || lim.children[0] == nullptr) {
        return LogicalProperties{.estimated_rows = 0.0,
                                 .known_empty = true,
                                 .max_one_row = true};
      }

      LogicalProperties out = Derive(*lim.children[0]);
      const std::optional<int64_t> const_lim =
          CostModel::ExtractConstLimitValue(lim.limit.get());
      const std::optional<int64_t> const_off =
          CostModel::ExtractConstLimitValue(lim.offset.get());

      const bool zero_limit = (const_lim.has_value() && *const_lim == 0);
      const bool skipped_single =
          (out.max_one_row && const_off.has_value() && *const_off > 0);
      if (out.known_empty || zero_limit || skipped_single) {
        out.known_empty = true;
        out.max_one_row = true;
        out.estimated_rows = 0.0;
        return out;
      }

      out.estimated_rows = EstimateLimitRowsLocal(
          out.estimated_rows, lim.limit.get(), lim.offset.get());
      if (const_lim.has_value() && *const_lim == 1) {
        out.max_one_row = true;
      }
      return out;
    }

    case LogicalPlanKind::INSERT:
    case LogicalPlanKind::UPDATE:
    case LogicalPlanKind::DELETE: {
      LogicalProperties out;
      if (!node.children.empty() && node.children[0] != nullptr) {
        const LogicalProperties& child = Derive(*node.children[0]);
        out.estimated_rows = child.estimated_rows;
        out.known_empty = child.known_empty;
        out.max_one_row = child.max_one_row;
      } else {
        out.estimated_rows = 0.0;
        out.known_empty = true;
        out.max_one_row = true;
      }
      return out;
    }

    default:
      return LogicalProperties{};
  }
}

}  // namespace rocksql
