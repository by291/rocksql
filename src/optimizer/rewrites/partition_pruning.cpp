// =============================================================================
// optimizer/rewrites/partition_pruning.cpp — Static & Dynamic Partition Pruning
// =============================================================================
//
// Implements `EvaluatePartitionPruningForPredicates` and
// `PrunePartitionsInPlan`:
//   1. Extracts per-partition-key `optimizer_detail::ValueDomain`s from
//      conjunctive `WHERE` / pushed-join predicates (handling `=`, `<>`, `<`,
//      `<=`, `>`, `>=`, `IS NULL`, `IS NOT NULL`, `IS NOT DISTINCT FROM`, and
//      bounded `OR` disjunctions / `IN (...)` lists lowered to `OR` chains).
//   2. Extracts parameterized (`$1..$n`) conjuncts on partition keys for
//      init-time dynamic pruning in `PhysicalPartitionAppendNode`.
//   3. Evaluates surviving child `table_id`s against `PartitionDirectory` with
//      zero false negatives (preserving `DEFAULT` unless gap-free coverage +
//      non-nullability are proven).
// =============================================================================

#include "optimizer/rewrites/partition_pruning.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "catalog/partition_directory.hpp"
#include "common/types/value.hpp"
#include "common/types/value_compare.hpp"
#include "optimizer/analysis/value_domain.hpp"
#include "storage/key_codec.hpp"

namespace rocksql {
namespace {

using optimizer_detail::ScalarBound;
using optimizer_detail::ValueDomain;

// Upper bounds preventing combinatorial blowup on pathological `OR` / `HASH`
// expressions; exceeding either cap conservatively retains all partitions.
constexpr size_t kMaxOrDisjuncts = 64;
constexpr size_t kMaxHashCartesianTuples = 256;

// Flips a comparison operator when swapping `(const <op> col)` -> `(col <op'> const)`.
[[nodiscard]] std::optional<BinaryOp> FlipComparisonOp(BinaryOp op) noexcept {
  switch (op) {
    case BinaryOp::EQ:
      return BinaryOp::EQ;
    case BinaryOp::NEQ:
      return BinaryOp::NEQ;
    case BinaryOp::IS_NOT_DISTINCT_FROM:
      return BinaryOp::IS_NOT_DISTINCT_FROM;
    case BinaryOp::IS_DISTINCT_FROM:
      return BinaryOp::IS_DISTINCT_FROM;
    case BinaryOp::LT:
      return BinaryOp::GT;
    case BinaryOp::LTE:
      return BinaryOp::GTE;
    case BinaryOp::GT:
      return BinaryOp::LT;
    case BinaryOp::GTE:
      return BinaryOp::LTE;
    default:
      return std::nullopt;
  }
}

// Flattens nested `AND` trees into individual conjunct pointers.
void CollectAndConjuncts(const BoundExpr* expr,
                         std::vector<const BoundExpr*>* out) {
  if (expr == nullptr) {
    return;
  }
  if (expr->kind == BoundExprKind::BOOL) {
    const auto& b = static_cast<const BoundBoolExpr&>(*expr);
    if (b.op == BoolOp::AND) {
      for (const auto& arg : b.args) {
        CollectAndConjuncts(arg.get(), out);
      }
      return;
    }
  }
  out->push_back(expr);
}

// Flattens nested `OR` trees into individual disjunct pointers (bounded by
// `kMaxOrDisjuncts`). Returns false if the disjunct count exceeds the cap.
bool CollectOrDisjuncts(const BoundExpr* expr,
                        std::vector<const BoundExpr*>* out) {
  if (expr == nullptr) {
    return false;
  }
  if (expr->kind == BoundExprKind::BOOL) {
    const auto& b = static_cast<const BoundBoolExpr&>(*expr);
    if (b.op == BoolOp::OR) {
      for (const auto& arg : b.args) {
        if (!CollectOrDisjuncts(arg.get(), out)) {
          return false;
        }
      }
      return true;
    }
  }
  if (out->size() >= kMaxOrDisjuncts) {
    return false;
  }
  out->push_back(expr);
  return true;
}

// Resolves `expr` to a partition key ordinal `0 .. key_arity - 1` iff `expr`
// is a direct `BoundColumnRefExpr` matching `{table_index, key_col_indices[k]}`.
[[nodiscard]] std::optional<uint32_t> MatchPartitionKeyCol(
    const BoundExpr* expr, uint64_t table_index,
    std::span<const uint32_t> key_col_indices) noexcept {
  if (expr == nullptr || expr->kind != BoundExprKind::COLUMN_REF) {
    return std::nullopt;
  }
  const auto& ref = static_cast<const BoundColumnRefExpr&>(*expr);
  if (ref.binding.table_index != table_index) {
    return std::nullopt;
  }
  for (uint32_t k = 0; k < static_cast<uint32_t>(key_col_indices.size()); ++k) {
    if (ref.binding.column_index == key_col_indices[k]) {
      return k;
    }
  }
  return std::nullopt;
}

// Returns true iff `expr` contains at least one `BoundParamExpr` and zero
// column/outer/subquery references (eligible for init-time dynamic pruning).
[[nodiscard]] bool IsPureParamRhsExpr(const BoundExpr* expr,
                                      bool* saw_param) noexcept {
  if (expr == nullptr) {
    return false;
  }
  switch (expr->kind) {
    case BoundExprKind::CONSTANT:
      return true;
    case BoundExprKind::PARAM:
      *saw_param = true;
      return true;
    case BoundExprKind::CAST:
      return IsPureParamRhsExpr(static_cast<const BoundCastExpr&>(*expr).arg.get(),
                                saw_param);
    case BoundExprKind::UNARY:
      return IsPureParamRhsExpr(
          static_cast<const BoundUnaryExpr&>(*expr).arg.get(), saw_param);
    case BoundExprKind::BINARY: {
      const auto& b = static_cast<const BoundBinaryExpr&>(*expr);
      return IsPureParamRhsExpr(b.left.get(), saw_param) &&
             IsPureParamRhsExpr(b.right.get(), saw_param);
    }
    default:
      return false;
  }
}

// Coerces a constant value to `target_type` (identical type passes through
// zero-cost; mismatched numeric/text literals cast via `Value::CastTo`).
[[nodiscard]] std::optional<Value> CoerceConstToType(
    const Value& v, const LogicalType& target_type) {
  if (v.IsNull()) {
    return Value::Null(target_type);
  }
  if (v.Type() == target_type) {
    return v;
  }
  auto res = v.CastTo(target_type);
  if (!res.ok()) {
    return std::nullopt;
  }
  return std::move(res).value();
}

// Extracts an `IN (v1, v2, ...)` finite constant candidate set for a single
// partition key column from an `OR` disjunction of `col = const` (or
// `col IS NULL`) terms. Returns true if every branch constrains the SAME
// partition key column `out_key_ord`.
bool TryExtractSingleKeyInListFromOr(
    const std::vector<const BoundExpr*>& disjuncts, uint64_t table_index,
    std::span<const uint32_t> key_col_indices,
    std::span<const LogicalType> key_types, uint32_t* out_key_ord,
    std::vector<Value>* out_values, bool* out_has_null) {
  if (disjuncts.size() < 2) {
    return false;
  }
  std::optional<uint32_t> key_ord;
  out_values->clear();
  *out_has_null = false;

  for (const BoundExpr* d : disjuncts) {
    if (d == nullptr) {
      return false;
    }
    if (d->kind == BoundExprKind::NULL_TEST) {
      const auto& nt = static_cast<const BoundNullTestExpr&>(*d);
      if (nt.op != NullTestOp::IS_NULL) {
        return false;
      }
      auto k = MatchPartitionKeyCol(nt.arg.get(), table_index, key_col_indices);
      if (!k.has_value()) {
        return false;
      }
      if (key_ord.has_value() && *key_ord != *k) {
        return false;
      }
      key_ord = *k;
      *out_has_null = true;
      continue;
    }
    if (d->kind != BoundExprKind::BINARY) {
      return false;
    }
    const auto& bin = static_cast<const BoundBinaryExpr&>(*d);
    if (bin.op != BinaryOp::EQ && bin.op != BinaryOp::IS_NOT_DISTINCT_FROM) {
      return false;
    }
    std::optional<uint32_t> k =
        MatchPartitionKeyCol(bin.left.get(), table_index, key_col_indices);
    const BoundExpr* rhs = bin.right.get();
    if (!k.has_value()) {
      k = MatchPartitionKeyCol(bin.right.get(), table_index, key_col_indices);
      rhs = bin.left.get();
    }
    if (!k.has_value() || rhs == nullptr ||
        rhs->kind != BoundExprKind::CONSTANT) {
      return false;
    }
    if (key_ord.has_value() && *key_ord != *k) {
      return false;
    }
    key_ord = *k;
    const Value& raw = static_cast<const BoundConstantExpr&>(*rhs).value;
    if (raw.IsNull()) {
      if (bin.op == BinaryOp::IS_NOT_DISTINCT_FROM) {
        *out_has_null = true;
      }
      continue;
    }
    auto coerced = CoerceConstToType(raw, key_types[*k]);
    if (!coerced.has_value()) {
      return false;
    }
    out_values->push_back(std::move(*coerced));
  }

  if (!key_ord.has_value()) {
    return false;
  }
  *out_key_ord = *key_ord;
  return true;
}

// Tightens `domains[k]` from a single atomic (non-`AND`, non-`OR`) predicate.
// Returns `false` if the predicate evaluates to a static contradiction (`FALSE`
// or `col = NULL`), `true` otherwise.
bool ApplyAtomicPredicateToDomains(
    const BoundExpr* expr, uint64_t table_index,
    std::span<const uint32_t> key_col_indices,
    std::span<const LogicalType> key_types, std::vector<ValueDomain>* domains) {
  if (expr == nullptr) {
    return true;
  }

  if (expr->kind == BoundExprKind::CONSTANT) {
    const Value& v = static_cast<const BoundConstantExpr&>(*expr).value;
    if (v.IsNull() || (v.Type().id == TypeId::BOOLEAN && !v.GetBool())) {
      return false;
    }
    return true;
  }

  if (expr->kind == BoundExprKind::NULL_TEST) {
    const auto& nt = static_cast<const BoundNullTestExpr&>(*expr);
    auto k = MatchPartitionKeyCol(nt.arg.get(), table_index, key_col_indices);
    if (!k.has_value()) {
      return true;
    }
    if (nt.op == NullTestOp::IS_NULL) {
      (*domains)[*k].MarkKnownNull();
    } else {
      (*domains)[*k].MarkKnownNotNull();
    }
    return !(*domains)[*k].IsContradicted();
  }

  if (expr->kind != BoundExprKind::BINARY) {
    return true;
  }

  const auto& bin = static_cast<const BoundBinaryExpr&>(*expr);
  BinaryOp op = bin.op;
  std::optional<uint32_t> k =
      MatchPartitionKeyCol(bin.left.get(), table_index, key_col_indices);
  const BoundExpr* rhs = bin.right.get();
  if (!k.has_value()) {
    auto flipped = FlipComparisonOp(op);
    if (!flipped.has_value()) {
      return true;
    }
    k = MatchPartitionKeyCol(bin.right.get(), table_index, key_col_indices);
    if (!k.has_value()) {
      return true;
    }
    op = *flipped;
    rhs = bin.left.get();
  }

  if (rhs == nullptr || rhs->kind != BoundExprKind::CONSTANT) {
    // Non-NULL comparison against a non-constant still proves the column must
    // be non-NULL for strict SQL operators (`=`, `<>`, `<`, `<=`, `>`, `>=`).
    if (op == BinaryOp::EQ || op == BinaryOp::NEQ || op == BinaryOp::LT ||
        op == BinaryOp::LTE || op == BinaryOp::GT || op == BinaryOp::GTE) {
      (*domains)[*k].MarkKnownNotNull();
    }
    return !(*domains)[*k].IsContradicted();
  }

  const Value& raw = static_cast<const BoundConstantExpr&>(*rhs).value;
  if (raw.IsNull()) {
    if (op == BinaryOp::IS_NOT_DISTINCT_FROM) {
      (*domains)[*k].MarkKnownNull();
      return !(*domains)[*k].IsContradicted();
    }
    if (op == BinaryOp::IS_DISTINCT_FROM) {
      (*domains)[*k].MarkKnownNotNull();
      return !(*domains)[*k].IsContradicted();
    }
    // Strict comparison with SQL NULL evaluates to UNKNOWN -> false in WHERE.
    return false;
  }

  auto coerced = CoerceConstToType(raw, key_types[*k]);
  if (!coerced.has_value()) {
    return true;
  }
  const Value& val = *coerced;
  ValueDomain& dom = (*domains)[*k];

  switch (op) {
    case BinaryOp::EQ:
    case BinaryOp::IS_NOT_DISTINCT_FROM:
      dom.MarkKnownNotNull();
      dom.AddEqual(val, /*tighten_bounds=*/true);
      break;
    case BinaryOp::NEQ:
      dom.MarkKnownNotNull();
      dom.AddNotEqual(val);
      break;
    case BinaryOp::IS_DISTINCT_FROM:
      // Does NOT exclude NULL, so only record exclusion if already non-NULL.
      if (dom.is_known_not_null()) {
        dom.AddNotEqual(val);
      }
      break;
    case BinaryOp::LT:
      dom.MarkKnownNotNull();
      dom.TightenUpper(val, /*inclusive=*/false, /*pin_singleton=*/true);
      break;
    case BinaryOp::LTE:
      dom.MarkKnownNotNull();
      dom.TightenUpper(val, /*inclusive=*/true, /*pin_singleton=*/true);
      break;
    case BinaryOp::GT:
      dom.MarkKnownNotNull();
      dom.TightenLower(val, /*inclusive=*/false, /*pin_singleton=*/true);
      break;
    case BinaryOp::GTE:
      dom.MarkKnownNotNull();
      dom.TightenLower(val, /*inclusive=*/true, /*pin_singleton=*/true);
      break;
    default:
      break;
  }

  return !dom.IsContradicted();
}

// Compares a single `Value` against a `PartitionBoundDatum`:
//   - `MINVALUE` is strictly less than every value (`+1` for `val > datum`).
//   - `MAXVALUE` is strictly greater than every value (`-1` for `val < datum`).
[[nodiscard]] int CompareValueToBoundDatum(
    const Value& val, const PartitionBoundDatum& datum) noexcept {
  if (datum.kind == PartitionBoundKind::MINVALUE) {
    return 1;
  }
  if (datum.kind == PartitionBoundKind::MAXVALUE) {
    return -1;
  }
  if (!datum.typed_value.has_value() || datum.typed_value->IsNull()) {
    return 0;
  }
  return CompareNonNullPgValues(val, *datum.typed_value);
}

// Tests whether a `RANGE` partition `[P_lo, P_hi)` can possibly contain any
// tuple satisfying `domains[0 .. arity - 1]` (using lexicographic prefix
// comparison across pinned leading key columns!).
[[nodiscard]] bool RangeEntryMayOverlapDomains(
    const PartitionDirectory::RangeEntry& entry,
    std::span<const ValueDomain> domains) noexcept {
  const size_t arity = domains.size();
  if (entry.lower.size() != arity || entry.upper.size() != arity) {
    return true;
  }

  // Lower-bound check: if `domains` proves every tuple `x` satisfies
  // `x >= P_hi` (lexicographically), then `[P_lo, P_hi)` cannot overlap
  // because `P_hi` is EXCLUSIVE!
  // Check prefix `k = 0 .. arity - 1`:
  //   - If `domains[k]` has a lower bound `L_k`:
  //     - `L_k > P_hi[k]` -> guaranteed `x > P_hi` -> disjoint!
  //     - `L_k == P_hi[k]` and (`L_k.inclusive` && last key, OR `domains[k].eq_const`
  //       pinned and continue to `k + 1`!):
  //       - Note: if `k == arity - 1` and `L_k == P_hi[k]` (inclusive OR strict),
  //         every `x_k >= P_hi[k]`, so tuple `x >= P_hi` -> disjoint!
  //       - If `k < arity - 1` and `domains[k]` is pinned to `P_hi[k]`, advance
  //         to `k + 1`; if `L_k == P_hi[k]` with strict `>` -> disjoint!
  //     - `L_k < P_hi[k]` -> cannot prove `x >= P_hi`.
  for (size_t k = 0; k < arity; ++k) {
    const ValueDomain& dom = domains[k];
    const PartitionBoundDatum& hi = entry.upper[k];
    if (hi.kind == PartitionBoundKind::MAXVALUE) {
      break;
    }
    if (hi.kind == PartitionBoundKind::MINVALUE) {
      return false;
    }
    if (!dom.lower().has_value()) {
      break;
    }
    const int cmp = CompareValueToBoundDatum(dom.lower()->value, hi);
    if (cmp > 0) {
      return false;
    }
    if (cmp < 0) {
      break;
    }
    // `dom.lower()->value == hi`:
    if (!dom.lower()->inclusive) {
      // Strictly greater than `hi` at column `k` -> strictly above `P_hi`.
      return false;
    }
    if (k + 1 == arity) {
      // Inclusive `>= P_hi` on the final column while `P_hi` is exclusive.
      return false;
    }
    // Multi-column: if `dom` is pinned (`x_k == hi`), continue comparing `k+1`.
    // Otherwise `x_k` could exceed `hi` (disjoint) or equal `hi` (depends on
    // `k+1`); conservatively inspect `k+1` only if `x_k == hi` is also
    // bounded at `k+1`, which is sound for lower bound!
    continue;
  }

  // Upper-bound check: if `domains` proves every tuple `x` satisfies
  // `x < P_lo` (lexicographically), then `[P_lo, P_hi)` cannot overlap!
  for (size_t k = 0; k < arity; ++k) {
    const ValueDomain& dom = domains[k];
    const PartitionBoundDatum& lo = entry.lower[k];
    if (lo.kind == PartitionBoundKind::MINVALUE) {
      break;
    }
    if (lo.kind == PartitionBoundKind::MAXVALUE) {
      return false;
    }
    if (!dom.upper().has_value()) {
      break;
    }
    const int cmp = CompareValueToBoundDatum(dom.upper()->value, lo);
    if (cmp < 0) {
      return false;
    }
    if (cmp > 0) {
      break;
    }
    // `dom.upper()->value == lo`:
    if (!dom.upper()->inclusive) {
      // Strictly `< lo` at column `k` -> strictly below `P_lo`.
      return false;
    }
    if (k + 1 == arity) {
      // Inclusive `<= P_lo` on the final column CAN match `P_lo` (inclusive)!
      break;
    }
    // Multi-column: if `x_k == lo`, check `k + 1`!
    continue;
  }

  // Exact `in_set` check on single-column `RANGE` (or leading column): if the
  // leading column has a finite `in_set`, verify at least one value falls in
  // `[P_lo[0], P_hi[0]]` (with strict `< P_hi[0]` when `arity == 1`).
  if (domains[0].in_set().has_value()) {
    bool any_match = false;
    for (const Value& cand : *domains[0].in_set()) {
      const int cmp_lo = CompareValueToBoundDatum(cand, entry.lower[0]);
      const int cmp_hi = CompareValueToBoundDatum(cand, entry.upper[0]);
      if (cmp_lo < 0) {
        continue;
      }
      if (arity == 1 ? (cmp_hi >= 0) : (cmp_hi > 0)) {
        continue;
      }
      any_match = true;
      break;
    }
    if (!any_match) {
      return false;
    }
  }

  return true;
}

// Returns true iff `surviving_ranges` (sorted ascending by `lower`) completely
// covers the single-column domain `dom` with ZERO gaps (and `dom` is known
// non-NULL), proving the `DEFAULT` partition cannot match any row.
[[nodiscard]] bool SurvivingRangesCompletelyCoverSingleKey(
    const std::vector<const PartitionDirectory::RangeEntry*>& surviving,
    const ValueDomain& dom) noexcept {
  if (!dom.is_known_not_null() || surviving.empty()) {
    return false;
  }

  // Finite point / `IN`-set check: every candidate value must land inside some
  // surviving non-default range partition.
  if (dom.in_set().has_value()) {
    for (const Value& cand : *dom.in_set()) {
      bool covered = false;
      for (const auto* re : surviving) {
        if (CompareValueToBoundDatum(cand, re->lower[0]) >= 0 &&
            CompareValueToBoundDatum(cand, re->upper[0]) < 0) {
          covered = true;
          break;
        }
      }
      if (!covered) {
        return false;
      }
    }
    return true;
  }

  if (dom.eq_const().has_value()) {
    const Value& cand = *dom.eq_const();
    for (const auto* re : surviving) {
      if (CompareValueToBoundDatum(cand, re->lower[0]) >= 0 &&
          CompareValueToBoundDatum(cand, re->upper[0]) < 0) {
        return true;
      }
    }
    return false;
  }

  // Interval coverage check: requires contiguous gap-free range partitions
  // spanning `[dom.lower(), dom.upper()]`.
  for (size_t i = 1; i < surviving.size(); ++i) {
    if (ComparePartitionBoundDatum(surviving[i - 1]->upper[0],
                                   surviving[i]->lower[0]) != 0) {
      return false;
    }
  }

  // Check lower coverage: either partition starts at `MINVALUE`, or `dom` has a
  // lower bound `>= surviving.front()->lower[0]`.
  const PartitionBoundDatum& first_lo = surviving.front()->lower[0];
  if (first_lo.kind != PartitionBoundKind::MINVALUE) {
    if (!dom.lower().has_value()) {
      return false;
    }
    if (CompareValueToBoundDatum(dom.lower()->value, first_lo) < 0) {
      return false;
    }
  }

  // Check upper coverage: either partition ends at `MAXVALUE`, or `dom` has an
  // upper bound `< last_hi` (or `<= last_hi` when `dom.upper()` is strict `<`).
  const PartitionBoundDatum& last_hi = surviving.back()->upper[0];
  if (last_hi.kind != PartitionBoundKind::MAXVALUE) {
    if (!dom.upper().has_value()) {
      return false;
    }
    const int cmp = CompareValueToBoundDatum(dom.upper()->value, last_hi);
    if (cmp > 0 || (cmp == 0 && dom.upper()->inclusive)) {
      return false;
    }
  }

  return true;
}

// Evaluates surviving child IDs for one conjunctive branch (`domains[0..arity-1]`).
void PruneConjunctiveBranch(
    const PartitionDirectory& dir, const CatalogView& catalog,
    std::span<const ValueDomain> domains,
    ankerl::unordered_dense::set<uint32_t>* out_surviving) {
  const size_t arity = domains.size();
  for (const ValueDomain& d : domains) {
    if (d.IsContradicted()) {
      return;
    }
  }

  const uint32_t def_id = dir.default_partition_id();

  switch (dir.strategy()) {
    case PartitionStrategy::RANGE: {
      // Any key column pinned to SQL NULL never matches a bounded `RANGE`
      // partition and routes exclusively to `DEFAULT`.
      for (const ValueDomain& d : domains) {
        if (d.is_known_null()) {
          if (def_id != 0) {
            out_surviving->insert(def_id);
          }
          return;
        }
      }

      // Exact full-tuple equality fast path (`RouteRow` in O(log P))!
      bool all_eq = true;
      for (const ValueDomain& d : domains) {
        if (!d.eq_const().has_value()) {
          all_eq = false;
          break;
        }
      }
      if (all_eq) {
        std::vector<std::string> enc_bufs(arity);
        std::vector<std::optional<std::string_view>> views(arity);
        for (size_t k = 0; k < arity; ++k) {
          KeyCodec::EncodeValueAsc(*domains[k].eq_const(), &enc_bufs[k]);
          views[k] = enc_bufs[k];
        }
        if (uint32_t tid = dir.RouteRow(views); tid != 0) {
          out_surviving->insert(tid);
        }
        return;
      }

      std::vector<const PartitionDirectory::RangeEntry*> matched_ranges;
      for (const PartitionDirectory::RangeEntry& re : dir.range_entries()) {
        if (RangeEntryMayOverlapDomains(re, domains)) {
          matched_ranges.push_back(&re);
          out_surviving->insert(re.table_id);
        }
      }

      if (def_id != 0) {
        const bool default_covered =
            (arity == 1) &&
            SurvivingRangesCompletelyCoverSingleKey(matched_ranges, domains[0]);
        if (!default_covered) {
          out_surviving->insert(def_id);
        }
      }
      return;
    }

    case PartitionStrategy::LIST: {
      const ValueDomain& dom = domains[0];
      if (dom.is_known_null()) {
        if (dir.null_list_partition_id() != 0) {
          out_surviving->insert(dir.null_list_partition_id());
        } else if (def_id != 0) {
          out_surviving->insert(def_id);
        }
        return;
      }

      auto route_one_list_val = [&](const Value& v) {
        std::string enc;
        KeyCodec::EncodeValueAsc(v, &enc);
        const uint32_t tid = dir.LookupListKey(enc);
        if (tid != 0) {
          out_surviving->insert(tid);
        } else if (def_id != 0) {
          out_surviving->insert(def_id);
        }
      };

      if (dom.eq_const().has_value()) {
        route_one_list_val(*dom.eq_const());
        return;
      }
      if (dom.in_set().has_value()) {
        for (const Value& v : *dom.in_set()) {
          route_one_list_val(v);
        }
        return;
      }

      // Range / `<>` / `IS NOT NULL` pruning against each child's finite list
      // values.
      if (!dom.is_known_not_null() && dir.null_list_partition_id() != 0) {
        out_surviving->insert(dir.null_list_partition_id());
      }
      for (uint32_t cid : dir.all_child_ids()) {
        if (cid == def_id) {
          continue;
        }
        auto c_res = catalog.GetTableById(cid);
        if (!c_res.ok() || c_res.value() == nullptr ||
            !c_res.value()->partition_bound.has_value()) {
          out_surviving->insert(cid);
          continue;
        }
        const PartitionBoundSpec& b = *c_res.value()->partition_bound;
        bool any_match = false;
        for (const PartitionBoundDatum& d : b.list_values) {
          if (d.typed_value.has_value() && !d.typed_value->IsNull() &&
              dom.ValueSatisfies(*d.typed_value)) {
            any_match = true;
            break;
          }
        }
        if (any_match) {
          out_surviving->insert(cid);
        }
      }
      if (def_id != 0) {
        out_surviving->insert(def_id);
      }
      return;
    }

    case PartitionStrategy::HASH: {
      // `HASH` prunes iff every partition key column has a finite candidate
      // set (equality, `IN`-set, or `IS NULL`) with bounded Cartesian product.
      std::vector<std::vector<std::optional<Value>>> candidates(arity);
      size_t total_tuples = 1;
      bool can_prune = true;
      for (size_t k = 0; k < arity; ++k) {
        const ValueDomain& d = domains[k];
        if (d.is_known_null()) {
          candidates[k].push_back(std::nullopt);
        } else if (d.eq_const().has_value()) {
          candidates[k].push_back(*d.eq_const());
        } else if (d.in_set().has_value() && !d.in_set()->empty()) {
          for (const Value& v : *d.in_set()) {
            candidates[k].push_back(v);
          }
        } else {
          can_prune = false;
          break;
        }
        if (candidates[k].empty() ||
            total_tuples > kMaxHashCartesianTuples / candidates[k].size()) {
          can_prune = false;
          break;
        }
        total_tuples *= candidates[k].size();
      }

      if (!can_prune) {
        for (uint32_t cid : dir.all_child_ids()) {
          out_surviving->insert(cid);
        }
        return;
      }

      std::vector<std::string> enc_bufs(arity);
      std::vector<std::optional<std::string_view>> views(arity);
      auto recurse = [&](const auto& self, size_t depth) -> void {
        if (depth == arity) {
          if (uint32_t tid = dir.RouteRow(views); tid != 0) {
            out_surviving->insert(tid);
          }
          return;
        }
        for (const std::optional<Value>& v : candidates[depth]) {
          if (!v.has_value() || v->IsNull()) {
            views[depth] = std::nullopt;
          } else {
            enc_bufs[depth].clear();
            KeyCodec::EncodeValueAsc(*v, &enc_bufs[depth]);
            views[depth] = enc_bufs[depth];
          }
          self(self, depth + 1);
        }
      };
      recurse(recurse, 0);
      return;
    }

    case PartitionStrategy::NONE:
      for (uint32_t cid : dir.all_child_ids()) {
        out_surviving->insert(cid);
      }
      return;
  }
}

// Extracts `$1..$n` dynamic pruning conjuncts from `expr` on `parent`'s
// partition key columns (supporting `col <op> param_expr`, `param_expr <op> col`,
// and `OR` chains of `col = param_expr` from `IN ($1, $2)`).
void ExtractDynamicPrunePredicates(
    const BoundExpr* expr, uint64_t table_index,
    std::span<const uint32_t> key_col_indices,
    std::vector<std::unique_ptr<BoundExpr>>* out_preds) {
  if (expr == nullptr) {
    return;
  }

  if (expr->kind == BoundExprKind::BINARY) {
    const auto& bin = static_cast<const BoundBinaryExpr&>(*expr);
    if (bin.op != BinaryOp::EQ && bin.op != BinaryOp::LT &&
        bin.op != BinaryOp::LTE && bin.op != BinaryOp::GT &&
        bin.op != BinaryOp::GTE) {
      return;
    }
    bool saw_param = false;
    if (MatchPartitionKeyCol(bin.left.get(), table_index, key_col_indices)
            .has_value() &&
        IsPureParamRhsExpr(bin.right.get(), &saw_param) && saw_param) {
      out_preds->push_back(expr->Clone());
      return;
    }
    saw_param = false;
    if (MatchPartitionKeyCol(bin.right.get(), table_index, key_col_indices)
            .has_value() &&
        IsPureParamRhsExpr(bin.left.get(), &saw_param) && saw_param) {
      out_preds->push_back(expr->Clone());
      return;
    }
    return;
  }

  // Recognize `OR` chains of `col = <param_or_const>` on a single partition
  // key column (e.g., `WHERE part_key IN ($1, $2)`).
  if (expr->kind == BoundExprKind::BOOL &&
      static_cast<const BoundBoolExpr&>(*expr).op == BoolOp::OR) {
    std::vector<const BoundExpr*> disjuncts;
    if (!CollectOrDisjuncts(expr, &disjuncts) || disjuncts.size() < 2) {
      return;
    }
    std::optional<uint32_t> key_ord;
    bool any_param = false;
    for (const BoundExpr* d : disjuncts) {
      if (d == nullptr || d->kind != BoundExprKind::BINARY) {
        return;
      }
      const auto& bin = static_cast<const BoundBinaryExpr&>(*d);
      if (bin.op != BinaryOp::EQ) {
        return;
      }
      auto k =
          MatchPartitionKeyCol(bin.left.get(), table_index, key_col_indices);
      const BoundExpr* rhs = bin.right.get();
      if (!k.has_value()) {
        k = MatchPartitionKeyCol(bin.right.get(), table_index, key_col_indices);
        rhs = bin.left.get();
      }
      if (!k.has_value()) {
        return;
      }
      if (key_ord.has_value() && *key_ord != *k) {
        return;
      }
      key_ord = *k;
      bool branch_param = false;
      if (!IsPureParamRhsExpr(rhs, &branch_param)) {
        return;
      }
      any_param = any_param || branch_param;
    }
    if (key_ord.has_value() && any_param) {
      out_preds->push_back(expr->Clone());
    }
  }
}

// Recursively walks the logical tree, accumulating enclosing `LogicalFilter`
// conjuncts directly above each partitioned `LogicalGet`.
void PrunePartitionsRecursive(
    LogicalPlanNode* node, std::vector<const BoundExpr*> active_conjuncts,
    const CatalogView& catalog) {
  if (node == nullptr) {
    return;
  }

  switch (node->kind) {
    case LogicalPlanKind::FILTER: {
      auto& f = static_cast<LogicalFilter&>(*node);
      CollectAndConjuncts(f.predicate.get(), &active_conjuncts);
      if (!f.children.empty()) {
        PrunePartitionsRecursive(f.children[0].get(),
                                 std::move(active_conjuncts), catalog);
      }
      return;
    }

    case LogicalPlanKind::GET: {
      auto& get = static_cast<LogicalGet&>(*node);
      if (get.table != nullptr && get.table->IsPartitionedParent()) {
        get.partition_pruning = EvaluatePartitionPruningForPredicates(
            *get.table, get.table_index, active_conjuncts, catalog);
      }
      return;
    }

    case LogicalPlanKind::JOIN: {
      // Join conditions on INNER joins can also carry single-side predicates
      // when invoked before/after pushdown; pass them safely only for INNER.
      auto& j = static_cast<LogicalJoin&>(*node);
      if (j.join_type == ast::JoinType::INNER && j.condition != nullptr) {
        std::vector<const BoundExpr*> join_conjs = active_conjuncts;
        CollectAndConjuncts(j.condition.get(), &join_conjs);
        for (auto& ch : j.children) {
          PrunePartitionsRecursive(ch.get(), join_conjs, catalog);
        }
        return;
      }
      // For outer/semi/anti joins, stop propagating enclosing outer filters
      // down into nullable/inner children (predicate_pushdown already pushed
      // all safe filters down!).
      for (auto& ch : j.children) {
        PrunePartitionsRecursive(ch.get(), {}, catalog);
      }
      return;
    }

    case LogicalPlanKind::PROJECTION:
    case LogicalPlanKind::SUBQUERY:
    case LogicalPlanKind::SORT:
    case LogicalPlanKind::LIMIT:
    case LogicalPlanKind::DISTINCT:
    case LogicalPlanKind::LOCK_ROWS:
    case LogicalPlanKind::UPDATE:
    case LogicalPlanKind::DELETE: {
      // Pass through single-child wrappers only when no renaming breaks
      // `ColumnBinding`s (every `ColumnBinding` is globally unique!). For
      // safety across projections/limits/sorts/DML, keep `active_conjuncts`
      // strictly for `FILTER` chains directly above `GET`, clearing at
      // non-filter boundaries (except `UPDATE`/`DELETE` `where_predicate`
      // which already mirrors the child `LogicalFilter`).
      for (auto& ch : node->children) {
        PrunePartitionsRecursive(ch.get(), {}, catalog);
      }
      return;
    }

    default:
      for (auto& ch : node->children) {
        PrunePartitionsRecursive(ch.get(), {}, catalog);
      }
      return;
  }
}

}  // namespace

LogicalPartitionPruningInfo EvaluatePartitionPruningForPredicates(
    const TableCatalogEntry& parent, uint64_t table_index,
    std::span<const BoundExpr* const> conjuncts, const CatalogView& catalog) {
  LogicalPartitionPruningInfo info;
  if (!parent.IsPartitionedParent() || !parent.partition_spec.has_value() ||
      !catalog) {
    return info;
  }

  auto dir = catalog.GetPartitionDirectory(parent.table_id);
  if (dir == nullptr) {
    return info;
  }

  info.static_pruning_applied = true;
  info.total_partition_count = static_cast<uint32_t>(dir->PartitionCount());

  if (dir->PartitionCount() == 0) {
    return info;
  }

  const PartitionSpec& spec = *parent.partition_spec;
  const size_t arity = spec.key_col_ids.size();
  std::vector<uint32_t> key_col_indices;
  std::vector<LogicalType> key_types;
  key_col_indices.reserve(arity);
  key_types.reserve(arity);
  for (uint32_t cid : spec.key_col_ids) {
    auto idx = parent.FindColumnIndexById(cid);
    if (!idx.has_value()) {
      info.surviving_child_ids = dir->all_child_ids();
      return info;
    }
    key_col_indices.push_back(*idx);
    key_types.push_back(parent.columns[*idx].type);
  }

  // Build ordered canonical list of all child IDs:
  //   - `RANGE`: sorted ascending by `range_entries()` + `DEFAULT` last
  //   - `LIST` / `HASH`: `all_child_ids()` with `DEFAULT` placed last
  std::vector<uint32_t> canonical_order;
  canonical_order.reserve(dir->PartitionCount());
  if (dir->strategy() == PartitionStrategy::RANGE) {
    for (const PartitionDirectory::RangeEntry& re : dir->range_entries()) {
      canonical_order.push_back(re.table_id);
    }
    if (dir->default_partition_id() != 0) {
      canonical_order.push_back(dir->default_partition_id());
    }
  } else {
    for (uint32_t cid : dir->all_child_ids()) {
      if (cid != dir->default_partition_id()) {
        canonical_order.push_back(cid);
      }
    }
    if (dir->default_partition_id() != 0) {
      canonical_order.push_back(dir->default_partition_id());
    }
  }

  // Separate top-level atomic conjuncts from top-level `OR` disjunctions, and
  // extract parameterized `$1..$n` dynamic pruning predicates.
  std::vector<const BoundExpr*> flat_conjuncts;
  for (const BoundExpr* c : conjuncts) {
    CollectAndConjuncts(c, &flat_conjuncts);
  }

  std::vector<ValueDomain> base_domains(arity);
  std::vector<std::vector<const BoundExpr*>> or_groups;
  bool base_contradicted = false;

  for (const BoundExpr* c : flat_conjuncts) {
    ExtractDynamicPrunePredicates(c, table_index, key_col_indices,
                                  &info.dynamic_prune_predicates);

    if (c != nullptr && c->kind == BoundExprKind::BOOL &&
        static_cast<const BoundBoolExpr&>(*c).op == BoolOp::OR) {
      std::vector<const BoundExpr*> disjuncts;
      if (!CollectOrDisjuncts(c, &disjuncts)) {
        // Exceeded `kMaxOrDisjuncts`: skip this OR conjunct conservatively.
        continue;
      }

      // Fast path: single-key `IN (...)` list (`col = v1 OR col = v2 ...`).
      uint32_t in_key = 0;
      std::vector<Value> in_vals;
      bool in_has_null = false;
      if (TryExtractSingleKeyInListFromOr(disjuncts, table_index,
                                          key_col_indices, key_types, &in_key,
                                          &in_vals, &in_has_null)) {
        if (!in_has_null) {
          base_domains[in_key].MarkKnownNotNull();
          base_domains[in_key].IntersectInSet(in_vals);
          if (base_domains[in_key].IsContradicted()) {
            base_contradicted = true;
            break;
          }
          continue;
        }
      }

      or_groups.push_back(std::move(disjuncts));
      continue;
    }

    if (!ApplyAtomicPredicateToDomains(c, table_index, key_col_indices,
                                       key_types, &base_domains)) {
      base_contradicted = true;
      break;
    }
  }

  if (base_contradicted) {
    // 0 surviving child partitions!
    return info;
  }

  // Evaluate surviving partitions:
  //   - If there are no general `OR` groups, prune once against `base_domains`.
  //   - If there are general `OR` groups, intersect the surviving sets of each
  //     top-level `OR` conjunct (each `OR` conjunct produces the union of its
  //     disjuncts' surviving partitions).
  ankerl::unordered_dense::set<uint32_t> surviving_set;
  PruneConjunctiveBranch(*dir, catalog, base_domains, &surviving_set);

  for (const auto& disjuncts : or_groups) {
    if (surviving_set.empty()) {
      break;
    }
    ankerl::unordered_dense::set<uint32_t> or_union;
    for (const BoundExpr* d : disjuncts) {
      std::vector<const BoundExpr*> d_conjs;
      CollectAndConjuncts(d, &d_conjs);
      std::vector<ValueDomain> branch_domains = base_domains;
      bool branch_ok = true;
      for (const BoundExpr* dc : d_conjs) {
        if (!ApplyAtomicPredicateToDomains(dc, table_index, key_col_indices,
                                           key_types, &branch_domains)) {
          branch_ok = false;
          break;
        }
      }
      if (branch_ok) {
        PruneConjunctiveBranch(*dir, catalog, branch_domains, &or_union);
      }
    }

    ankerl::unordered_dense::set<uint32_t> intersected;
    for (uint32_t cid : surviving_set) {
      if (or_union.contains(cid)) {
        intersected.insert(cid);
      }
    }
    surviving_set = std::move(intersected);
  }

  info.surviving_child_ids.reserve(surviving_set.size());
  for (uint32_t cid : canonical_order) {
    if (surviving_set.contains(cid)) {
      info.surviving_child_ids.push_back(cid);
    }
  }

  return info;
}

std::unique_ptr<LogicalPlanNode> PrunePartitionsInPlan(
    std::unique_ptr<LogicalPlanNode> root, const OptimizerContext& ctx) {
  if (root == nullptr || !ctx.catalog) {
    return root;
  }
  PrunePartitionsRecursive(root.get(), {}, ctx.catalog);
  return root;
}

}  // namespace rocksql
