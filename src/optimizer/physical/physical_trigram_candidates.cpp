// =============================================================================
// optimizer/physical/physical_trigram_candidates.cpp — Trigram Index Candidates
// =============================================================================
//
// Builds costed `PhysicalTrigramIndexScanNode` candidates for:
//   1. `PATTERN_FILTER`: `LIKE`, `ILIKE`, `~`, `~*` (including `AND`/`OR`
//      combinations on one indexed column and parameterized `$1` patterns)
//      with lossless-recall exact residual re-verification.
//   2. `SIMILARITY_FILTER`: `WHERE similarity(col, q) >= / > thresh`.
//   3. `SIMILARITY_TOPK`: `ORDER BY similarity(col, q) DESC [NULLS LAST]
//      LIMIT K [OFFSET O]`, gated on `!nulls_first || col_is_not_null` to
//      preserve exact PostgreSQL `DESC NULLS FIRST` semantics on nullable cols.
// =============================================================================

#include "optimizer/physical/physical_optimizer_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr_visitor.hpp"
#include "catalog/index_am.hpp"
#include "function/scalar_function.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/physical_properties.hpp"
#include "optimizer/cbo/cost_model.hpp"
#include "optimizer/cbo/selectivity_estimator.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_internal.hpp"
#include "optimizer/physical/physical_expr_lowering.hpp"
#include "optimizer/physical/physical_lowering_helpers.hpp"
#include "optimizer/planner_internal.hpp"
#include "optimizer/rewrites/outer_join_simplify.hpp"
#include "plan/physical_expr.hpp"
#include "text/trigram_query.hpp"

namespace rocksql::physical_opt_detail {
namespace {

using planner_detail::AnnotateNodeCost;
using planner_detail::LookupLogicalProps;
using planner_detail::LowerContext;
using planner_detail::SlotMap;
using ::rocksql::LowerBoundExprToPhysical;

[[nodiscard]] bool IsTrigramPatternOp(BinaryOp op) noexcept {
  return op == BinaryOp::LIKE || op == BinaryOp::ILIKE ||
         op == BinaryOp::REGEX_MATCH || op == BinaryOp::REGEX_IMATCH;
}

[[nodiscard]] bool BoundExprReferencesAnyColumn(const BoundExpr& expr) {
  bool found = false;
  VisitBoundExpr(expr, [&](const BoundExpr& sub) {
    if (sub.kind == BoundExprKind::COLUMN_REF) {
      found = true;
    }
  });
  return found;
}

[[nodiscard]] bool BoundExprHasVolatileOrSubquery(const BoundExpr& expr) {
  bool bad = false;
  VisitBoundExpr(expr, [&](const BoundExpr& sub) {
    if (sub.kind == BoundExprKind::SUBQUERY) {
      bad = true;
    } else if (sub.kind == BoundExprKind::SCALAR_FUNC) {
      const auto& fn = static_cast<const BoundScalarFuncExpr&>(sub);
      if (fn.func != nullptr &&
          fn.func->volatility == FunctionVolatility::VOLATILE) {
        bad = true;
      }
    }
  });
  return bad;
}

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

void CollectOrDisjuncts(const BoundExpr* expr,
                        std::vector<const BoundExpr*>* out) {
  if (expr == nullptr) {
    return;
  }
  if (expr->kind == BoundExprKind::BOOL) {
    const auto& b = static_cast<const BoundBoolExpr&>(*expr);
    if (b.op == BoolOp::OR) {
      for (const auto& arg : b.args) {
        CollectOrDisjuncts(arg.get(), out);
      }
      return;
    }
  }
  out->push_back(expr);
}

// Resolves a simple column reference through `inner_proj` back to `get`'s
// underlying expression.
[[nodiscard]] const BoundExpr* ResolveSingleProjRef(
    const BoundExpr* expr, const LogicalProjection* inner_proj) noexcept {
  if (expr == nullptr || inner_proj == nullptr ||
      expr->kind != BoundExprKind::COLUMN_REF) {
    return expr;
  }
  const auto& ref = static_cast<const BoundColumnRefExpr&>(*expr);
  for (size_t i = 0;
       i < inner_proj->bindings.size() && i < inner_proj->expressions.size();
       ++i) {
    if (inner_proj->bindings[i] == ref.binding) {
      return inner_proj->expressions[i].get();
    }
  }
  return expr;
}

// Unwraps an implicit `CAST` that keeps `TypeId::TEXT` or `FLOAT8` intact.
[[nodiscard]] const BoundExpr* StripIdentityCast(const BoundExpr* e) noexcept {
  while (e != nullptr && e->kind == BoundExprKind::CAST) {
    const auto& cast = static_cast<const BoundCastExpr&>(*e);
    if (cast.arg != nullptr && cast.arg->return_type == cast.return_type) {
      e = cast.arg.get();
    } else {
      break;
    }
  }
  return e;
}

// Single matched pattern predicate (`col <LIKE|ILIKE|~|~*> pat_expr`).
struct MatchedPatternAtom {
  uint32_t col_idx = 0;
  BinaryOp op = BinaryOp::LIKE;
  const BoundExpr* pattern_expr = nullptr;
};

[[nodiscard]] std::optional<MatchedPatternAtom> MatchSinglePatternPred(
    const BoundExpr* expr,
    const ankerl::unordered_dense::map<ColumnBinding, uint32_t>&
        get_binding_to_col) {
  if (expr == nullptr || expr->kind != BoundExprKind::BINARY) {
    return std::nullopt;
  }
  const auto& bin = static_cast<const BoundBinaryExpr&>(*expr);
  if (!IsTrigramPatternOp(bin.op) || bin.left == nullptr ||
      bin.right == nullptr) {
    return std::nullopt;
  }

  const BoundExpr* lhs = StripIdentityCast(bin.left.get());
  if (lhs == nullptr || lhs->kind != BoundExprKind::COLUMN_REF ||
      lhs->return_type.id != TypeId::TEXT ||
      bin.right->return_type.id != TypeId::TEXT) {
    return std::nullopt;
  }

  const auto& ref = static_cast<const BoundColumnRefExpr&>(*lhs);
  const auto it = get_binding_to_col.find(ref.binding);
  if (it == get_binding_to_col.end()) {
    return std::nullopt;
  }

  if (BoundExprReferencesAnyColumn(*bin.right) ||
      BoundExprHasVolatileOrSubquery(*bin.right)) {
    return std::nullopt;
  }

  return MatchedPatternAtom{
      .col_idx = it->second,
      .op = bin.op,
      .pattern_expr = bin.right.get(),
  };
}

// Attempts to match a conjunct into an OR-of-ANDs of pattern atoms all
// targeting a single `TEXT` column `out_col_idx`.
[[nodiscard]] bool MatchPatternConjunctDnf(
    const BoundExpr* conjunct,
    const ankerl::unordered_dense::map<ColumnBinding, uint32_t>&
        get_binding_to_col,
    uint32_t* out_col_idx,
    std::vector<std::vector<MatchedPatternAtom>>* out_dnf) {
  out_dnf->clear();
  std::vector<const BoundExpr*> or_arms;
  CollectOrDisjuncts(conjunct, &or_arms);
  if (or_arms.empty() ||
      or_arms.size() > trigram_query::kMaxTrigramDnfBranches) {
    return false;
  }

  std::optional<uint32_t> target_col;
  out_dnf->reserve(or_arms.size());

  for (const BoundExpr* arm : or_arms) {
    std::vector<const BoundExpr*> arm_conjs;
    CollectAndConjuncts(arm, &arm_conjs);
    std::vector<MatchedPatternAtom> branch_atoms;
    for (const BoundExpr* sub : arm_conjs) {
      auto m = MatchSinglePatternPred(sub, get_binding_to_col);
      if (!m.has_value()) {
        continue;
      }
      if (!target_col.has_value()) {
        target_col = m->col_idx;
      } else if (*target_col != m->col_idx) {
        return false;
      }
      branch_atoms.push_back(*m);
    }
    // Every disjunctive arm must contribute at least one pattern atom on
    // `target_col`; otherwise that arm would require scanning all rows.
    if (branch_atoms.empty()) {
      return false;
    }
    out_dnf->push_back(std::move(branch_atoms));
  }

  if (!target_col.has_value()) {
    return false;
  }
  *out_col_idx = *target_col;
  return true;
}

// Statically evaluates one `MatchedPatternAtom` against `spec` if
// `pattern_expr` is a constant. Returns `false` if a constant pattern cannot
// be prefiltered (`NULL` is allowed — yields 0 rows — whereas `match_all`
// cannot use the index).
[[nodiscard]] bool AnalyzePatternAtomForSpec(
    const MatchedPatternAtom& atom, const TrigramIndexSpec& spec,
    std::optional<trigram_query::TrigramDnfQuery>* out_static_dnf,
    size_t* out_gram_count) {
  out_static_dnf->reset();
  *out_gram_count = 3u;

  if (atom.pattern_expr == nullptr ||
      atom.pattern_expr->kind != BoundExprKind::CONSTANT) {
    // Parameterized / runtime expression (`$1`): eligible for runtime
    // extraction (with exact scan fallback if runtime value is `match_all`).
    return true;
  }

  const Value& val =
      static_cast<const BoundConstantExpr&>(*atom.pattern_expr).value;
  if (val.IsNull()) {
    *out_static_dnf =
        trigram_query::TrigramDnfQuery{.match_all = false, .branches = {}};
    *out_gram_count = 1u;
    return true;
  }

  const std::string_view pat = val.GetText();
  trigram_query::TrigramDnfQuery dnf;
  if (atom.op == BinaryOp::LIKE || atom.op == BinaryOp::ILIKE) {
    dnf = trigram_query::ExtractTrigramsFromLike(pat, spec.gram_size,
                                                 spec.cjk_bigram);
  } else {
    const bool icase = (atom.op == BinaryOp::REGEX_IMATCH);
    dnf = trigram_query::ExtractTrigramsFromRegex(pat, icase, spec.gram_size,
                                                  spec.cjk_bigram);
  }

  if (dnf.match_all) {
    return false;
  }

  size_t min_branch_grams = trigram_query::kMaxGramsPerBranch;
  for (const auto& b : dnf.branches) {
    min_branch_grams = std::min(min_branch_grams, b.required_grams.size());
  }
  *out_gram_count =
      (dnf.branches.empty() ? 1u : std::max<size_t>(1u, min_branch_grams));
  *out_static_dnf = std::move(dnf);
  return true;
}

// Collects all visible `USING trigram` indexes on `col_idx`, ordered with
// `gram_size = 3` before `gram_size = 2` (higher selectivity first).
[[nodiscard]] std::vector<const IndexCatalogEntry*> FindMatchingTrigramIndexes(
    const TableCatalogEntry& table, uint32_t col_idx, uint64_t snapshot_read_ts,
    bool require_gram_size_3) {
  std::vector<const IndexCatalogEntry*> gram3;
  std::vector<const IndexCatalogEntry*> gram2;
  for (const IndexCatalogEntry& idx : table.indexes) {
    const TrigramIndexSpec* tri_spec = idx.SpecAs<TrigramIndexSpec>();
    if (tri_spec == nullptr || idx.created_commit_ts > snapshot_read_ts ||
        idx.key_columns.size() != 1u || idx.key_columns[0].col_idx != col_idx) {
      continue;
    }
    if (tri_spec->gram_size == 3u) {
      gram3.push_back(&idx);
    } else if (!require_gram_size_3) {
      gram2.push_back(&idx);
    }
  }
  gram3.insert(gram3.end(), gram2.begin(), gram2.end());
  return gram3;
}

// Matched `similarity(col, query_expr)` or `similarity(query_expr, col)` call.
struct MatchedSimilarityCall {
  uint32_t col_idx = 0;
  ColumnBinding col_binding;
  const BoundExpr* query_expr = nullptr;
};

[[nodiscard]] std::optional<MatchedSimilarityCall> MatchSimilarityCall(
    const BoundExpr* expr,
    const ankerl::unordered_dense::map<ColumnBinding, uint32_t>&
        get_binding_to_col) {
  if (expr == nullptr || expr->kind != BoundExprKind::SCALAR_FUNC) {
    return std::nullopt;
  }
  const auto& fn = static_cast<const BoundScalarFuncExpr&>(*expr);
  if (fn.func == nullptr || fn.func->name != "similarity" ||
      fn.args.size() != 2u || fn.args[0] == nullptr || fn.args[1] == nullptr) {
    return std::nullopt;
  }

  for (size_t col_side : {size_t{0}, size_t{1}}) {
    const size_t q_side = 1u - col_side;
    const BoundExpr* col_arg = StripIdentityCast(fn.args[col_side].get());
    const BoundExpr* q_arg = fn.args[q_side].get();
    if (col_arg == nullptr || col_arg->kind != BoundExprKind::COLUMN_REF ||
        col_arg->return_type.id != TypeId::TEXT ||
        q_arg->return_type.id != TypeId::TEXT) {
      continue;
    }
    const auto& ref = static_cast<const BoundColumnRefExpr&>(*col_arg);
    const auto it = get_binding_to_col.find(ref.binding);
    if (it == get_binding_to_col.end()) {
      continue;
    }
    if (BoundExprReferencesAnyColumn(*q_arg) ||
        BoundExprHasVolatileOrSubquery(*q_arg)) {
      continue;
    }
    return MatchedSimilarityCall{
        .col_idx = it->second,
        .col_binding = ref.binding,
        .query_expr = q_arg,
    };
  }

  return std::nullopt;
}

// Matched `similarity(col, q) >= / > thresh` (or flipped `thresh <= / < ...`).
struct MatchedSimilarityPred {
  MatchedSimilarityCall call;
  const BoundExpr* threshold_expr = nullptr;
  bool inclusive = true;
};

[[nodiscard]] std::optional<MatchedSimilarityPred> MatchSimilarityFilterPred(
    const BoundExpr* expr,
    const ankerl::unordered_dense::map<ColumnBinding, uint32_t>&
        get_binding_to_col) {
  if (expr == nullptr || expr->kind != BoundExprKind::BINARY) {
    return std::nullopt;
  }
  const auto& bin = static_cast<const BoundBinaryExpr&>(*expr);
  if (bin.left == nullptr || bin.right == nullptr) {
    return std::nullopt;
  }

  // Case 1: `similarity(col, q) >= thresh` or `> thresh`.
  if (bin.op == BinaryOp::GTE || bin.op == BinaryOp::GT) {
    auto call = MatchSimilarityCall(bin.left.get(), get_binding_to_col);
    if (call.has_value() && !BoundExprReferencesAnyColumn(*bin.right) &&
        !BoundExprHasVolatileOrSubquery(*bin.right)) {
      return MatchedSimilarityPred{
          .call = *call,
          .threshold_expr = bin.right.get(),
          .inclusive = (bin.op == BinaryOp::GTE),
      };
    }
  }

  // Case 2: `thresh <= similarity(col, q)` or `< similarity(col, q)`.
  if (bin.op == BinaryOp::LTE || bin.op == BinaryOp::LT) {
    auto call = MatchSimilarityCall(bin.right.get(), get_binding_to_col);
    if (call.has_value() && !BoundExprReferencesAnyColumn(*bin.left) &&
        !BoundExprHasVolatileOrSubquery(*bin.left)) {
      return MatchedSimilarityPred{
          .call = *call,
          .threshold_expr = bin.left.get(),
          .inclusive = (bin.op == BinaryOp::LTE),
      };
    }
  }

  return std::nullopt;
}

[[nodiscard]] std::optional<double> TryExtractConstantDouble(
    const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return std::nullopt;
  }
  if (expr->kind == BoundExprKind::CONSTANT) {
    const Value& v = static_cast<const BoundConstantExpr&>(*expr).value;
    if (v.IsNull()) {
      return std::nullopt;
    }
    switch (v.Type().id) {
      case TypeId::FLOAT8:
        return v.GetFloat8();
      case TypeId::INT4:
        return static_cast<double>(v.GetInt4());
      case TypeId::INT8:
        return static_cast<double>(v.GetInt8());
      case TypeId::NUMERIC: {
        const double scale =
            std::pow(10.0, static_cast<double>(v.Type().scale));
        return static_cast<double>(v.GetNumeric()) / scale;
      }
      default:
        return std::nullopt;
    }
  }
  if (expr->kind == BoundExprKind::CAST) {
    const auto& cast = static_cast<const BoundCastExpr&>(*expr);
    if (cast.arg == nullptr) {
      return std::nullopt;
    }
    const TypeId dst = cast.return_type.id;
    const TypeId src = cast.arg->return_type.id;
    // Only unwrap lossless/widening numeric casts to `FLOAT8` (or `NUMERIC`
    // from exact integers/NUMERIC); never unwrap narrowing casts such as
    // `CAST(0.3 AS INT4)` which truncate the threshold value.
    const bool safe_widening =
        (dst == TypeId::FLOAT8 &&
         (src == TypeId::FLOAT8 || src == TypeId::INT4 || src == TypeId::INT8 ||
          src == TypeId::NUMERIC)) ||
        (dst == TypeId::NUMERIC &&
         (src == TypeId::INT4 || src == TypeId::INT8 ||
          src == TypeId::NUMERIC));
    if (!safe_widening) {
      return std::nullopt;
    }
    return TryExtractConstantDouble(cast.arg.get());
  }
  return std::nullopt;
}

[[nodiscard]] double EstimateResidualSelectivity(
    const LogicalGet& get,
    const ankerl::unordered_dense::map<ColumnBinding, uint32_t>&
        get_binding_to_col,
    std::span<const BoundExpr* const> conjuncts, const LowerContext& lctx) {
  if (conjuncts.empty() || get.table == nullptr) {
    return 1.0;
  }
  auto tbl_stats = lctx.opt_ctx.catalog.GetTableStats(get.table->table_id);

  double combined = 1.0;
  for (const BoundExpr* conj : conjuncts) {
    if (conj == nullptr) {
      continue;
    }
    double c_sel = 0.25;
    if (conj->kind == BoundExprKind::BINARY) {
      const auto& bin = static_cast<const BoundBinaryExpr&>(*conj);
      if (bin.op == BinaryOp::EQ) {
        c_sel = 0.05;
        const BoundColumnRefExpr* col_ref = nullptr;
        if (bin.left != nullptr &&
            bin.left->kind == BoundExprKind::COLUMN_REF &&
            bin.right != nullptr &&
            bin.right->kind == BoundExprKind::CONSTANT) {
          col_ref = static_cast<const BoundColumnRefExpr*>(bin.left.get());
        } else if (bin.right != nullptr &&
                   bin.right->kind == BoundExprKind::COLUMN_REF &&
                   bin.left != nullptr &&
                   bin.left->kind == BoundExprKind::CONSTANT) {
          col_ref = static_cast<const BoundColumnRefExpr*>(bin.right.get());
        }
        if (col_ref != nullptr && tbl_stats != nullptr) {
          const auto bit = get_binding_to_col.find(col_ref->binding);
          if (bit != get_binding_to_col.end() &&
              bit->second < get.table->columns.size()) {
            const ColumnStats* cs = tbl_stats->FindColumnStats(
                get.table->columns[bit->second].col_id);
            if (cs != nullptr && cs->ndv > 0) {
              c_sel = std::clamp(
                  (1.0 - cs->null_frac) / static_cast<double>(cs->ndv), 1e-4,
                  1.0);
            }
          }
        }
      } else if (bin.op == BinaryOp::LIKE || bin.op == BinaryOp::ILIKE ||
                 bin.op == BinaryOp::REGEX_MATCH ||
                 bin.op == BinaryOp::REGEX_IMATCH) {
        c_sel = 0.05;
      }
    }
    combined *= std::clamp(c_sel, 1e-4, 1.0);
  }
  return std::clamp(combined, 1e-4, 1.0);
}

[[nodiscard]] Result<std::unique_ptr<PhysicalExpr>>
LowerConjunctListToBaseSlots(const LogicalGet& get,
                             std::span<const BoundExpr* const> conjuncts,
                             const LowerContext& lctx) {
  if (conjuncts.empty()) {
    return std::unique_ptr<PhysicalExpr>{nullptr};
  }
  SlotMap base_slots;
  base_slots.reserve(get.bindings.size());
  for (size_t i = 0; i < get.bindings.size(); ++i) {
    base_slots.emplace(get.bindings[i], get.projected_col_indices[i]);
  }

  std::vector<std::unique_ptr<PhysicalExpr>> lowered;
  lowered.reserve(conjuncts.size());
  for (const BoundExpr* conj : conjuncts) {
    if (conj == nullptr) {
      continue;
    }
    auto res = LowerBoundExprToPhysical(conj, base_slots, lctx);
    if (!res.ok()) {
      return res.status();
    }
    lowered.push_back(std::move(res).value());
  }
  if (lowered.empty()) {
    return std::unique_ptr<PhysicalExpr>{nullptr};
  }
  if (lowered.size() == 1u) {
    return std::move(lowered[0]);
  }
  return std::unique_ptr<PhysicalExpr>(
      std::make_unique<PhysicalBoolExpr>(BoolOp::AND, std::move(lowered)));
}

// Builds a `PATTERN_FILTER` candidate from eligible `LIKE`/`ILIKE`/`~`/`~*`
// conjuncts targeting a single `USING trigram` indexed column.
[[nodiscard]] Result<std::optional<LoweredPlan>> TryBuildPatternFilterCandidate(
    const LogicalGet& get, const LogicalFilter& enclosing_filter,
    const ankerl::unordered_dense::map<ColumnBinding, uint32_t>&
        get_binding_to_col,
    std::span<const BoundExpr* const> conjuncts, const LowerContext& lctx) {
  struct MatchedConjunct {
    uint32_t col_idx = 0;
    const IndexCatalogEntry* idx = nullptr;
    std::vector<std::vector<MatchedPatternAtom>> raw_dnf;
    std::vector<std::vector<std::optional<trigram_query::TrigramDnfQuery>>>
        static_dnfs;
    size_t est_grams = 1;
  };

  // Match all conjuncts that can be accelerated by any trigram index on `get`.
  // Also retain any constant non-NULL regex atoms from unmatched conjuncts on
  // the same column so `ExecutePatternSearch` always pre-validates their RE2
  // syntax before trusting a 0-candidate short-circuit (`2201B` parity).
  std::vector<MatchedConjunct> matched_conjs;
  std::vector<std::pair<uint32_t, MatchedPatternAtom>> unmatched_regex_checks;
  for (const BoundExpr* conj : conjuncts) {
    uint32_t col_idx = 0;
    std::vector<std::vector<MatchedPatternAtom>> raw_dnf;
    if (!MatchPatternConjunctDnf(conj, get_binding_to_col, &col_idx,
                                 &raw_dnf)) {
      continue;
    }

    const auto indexes = FindMatchingTrigramIndexes(
        *get.table, col_idx, lctx.opt_ctx.snapshot_read_ts,
        /*require_gram_size_3=*/false);
    const IndexCatalogEntry* matched_idx = nullptr;
    std::vector<std::vector<std::optional<trigram_query::TrigramDnfQuery>>>
        matched_static_dnfs;
    size_t matched_est_grams = 1;
    for (const IndexCatalogEntry* idx : indexes) {
      const TrigramIndexSpec& spec = *idx->SpecAs<TrigramIndexSpec>();
      std::vector<std::vector<std::optional<trigram_query::TrigramDnfQuery>>>
          static_dnfs;
      static_dnfs.reserve(raw_dnf.size());
      bool all_branches_usable = true;
      size_t min_branch_grams = trigram_query::kMaxGramsPerBranch;

      for (const auto& branch : raw_dnf) {
        std::vector<std::optional<trigram_query::TrigramDnfQuery>> b_dnfs;
        b_dnfs.reserve(branch.size());
        bool branch_has_usable_atom = false;
        size_t branch_grams = 0;

        for (const MatchedPatternAtom& atom : branch) {
          std::optional<trigram_query::TrigramDnfQuery> sd;
          size_t g_cnt = 0;
          if (AnalyzePatternAtomForSpec(atom, spec, &sd, &g_cnt)) {
            branch_has_usable_atom = true;
            branch_grams += g_cnt;
          }
          b_dnfs.push_back(std::move(sd));
        }
        if (!branch_has_usable_atom) {
          all_branches_usable = false;
          break;
        }
        min_branch_grams = std::min(min_branch_grams, branch_grams);
        static_dnfs.push_back(std::move(b_dnfs));
      }

      if (all_branches_usable) {
        matched_idx = idx;
        matched_static_dnfs = std::move(static_dnfs);
        matched_est_grams = std::max<size_t>(1u, min_branch_grams);
        break;
      }
    }

    if (matched_idx != nullptr) {
      matched_conjs.push_back(MatchedConjunct{
          .col_idx = col_idx,
          .idx = matched_idx,
          .raw_dnf = std::move(raw_dnf),
          .static_dnfs = std::move(matched_static_dnfs),
          .est_grams = matched_est_grams,
      });
    } else {
      for (const auto& branch : raw_dnf) {
        for (const MatchedPatternAtom& atom : branch) {
          if ((atom.op == BinaryOp::REGEX_MATCH ||
               atom.op == BinaryOp::REGEX_IMATCH) &&
              atom.pattern_expr != nullptr &&
              atom.pattern_expr->kind == BoundExprKind::CONSTANT) {
            const Value& v =
                static_cast<const BoundConstantExpr&>(*atom.pattern_expr).value;
            if (!v.IsNull() && v.Type().id == TypeId::TEXT) {
              unmatched_regex_checks.emplace_back(col_idx, atom);
            }
          }
        }
      }
    }
  }

  if (matched_conjs.empty()) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  // Group matched conjuncts by chosen index and pick the group with the
  // tightest combined gram constraint (preferring single-branch AND over OR).
  const IndexCatalogEntry* best_idx = matched_conjs[0].idx;
  uint32_t best_col_idx = matched_conjs[0].col_idx;
  size_t best_score = 0;

  for (const MatchedConjunct& mc : matched_conjs) {
    size_t total_grams = 0;
    size_t max_branches = 1;
    for (const MatchedConjunct& peer : matched_conjs) {
      if (peer.idx == mc.idx) {
        total_grams += peer.est_grams;
        max_branches = std::max(max_branches, peer.raw_dnf.size());
      }
    }
    const size_t score = total_grams * 16u / std::max<size_t>(1u, max_branches);
    if (score > best_score) {
      best_score = score;
      best_idx = mc.idx;
      best_col_idx = mc.col_idx;
    }
  }

  // Combine all matched conjuncts targeting `best_idx` via DNF Cartesian
  // product (capped safely at `kMaxTrigramDnfBranches`).
  struct LoweredBranchBuilder {
    std::vector<MatchedPatternAtom> atoms;
    std::vector<std::optional<trigram_query::TrigramDnfQuery>> static_dnfs;
  };
  std::vector<LoweredBranchBuilder> combined_branches;
  size_t combined_est_grams = 0;

  for (const MatchedConjunct& mc : matched_conjs) {
    if (mc.idx != best_idx) {
      continue;
    }
    if (combined_branches.empty()) {
      for (size_t bi = 0; bi < mc.raw_dnf.size(); ++bi) {
        LoweredBranchBuilder lb;
        for (size_t ai = 0; ai < mc.raw_dnf[bi].size(); ++ai) {
          const MatchedPatternAtom& atom = mc.raw_dnf[bi][ai];
          const bool is_regex = (atom.op == BinaryOp::REGEX_MATCH ||
                                 atom.op == BinaryOp::REGEX_IMATCH);
          // Skip constant LIKE/ILIKE atoms that yielded no static_dnf
          // (`match_all`) when another atom in the same AND branch already
          // provides filtering. Always retain constant REGEX atoms (with
          // `match_all` static DNF) so `ExecutePatternSearch` validates their
          // RE2 syntax and preserves `2201B` parity on invalid patterns.
          if (atom.pattern_expr->kind == BoundExprKind::CONSTANT &&
              !mc.static_dnfs[bi][ai].has_value()) {
            if (!is_regex) {
              continue;
            }
            lb.atoms.push_back(atom);
            lb.static_dnfs.emplace_back(
                trigram_query::TrigramDnfQuery{.match_all = true});
            continue;
          }
          lb.atoms.push_back(atom);
          lb.static_dnfs.push_back(mc.static_dnfs[bi][ai]);
        }
        if (!lb.atoms.empty()) {
          combined_branches.push_back(std::move(lb));
        }
      }
      combined_est_grams = mc.est_grams;
    } else if (combined_branches.size() <=
               trigram_query::kMaxTrigramDnfBranches /
                   std::max<size_t>(1u, mc.raw_dnf.size())) {
      std::vector<LoweredBranchBuilder> next;
      next.reserve(combined_branches.size() * mc.raw_dnf.size());
      for (const auto& prev : combined_branches) {
        for (size_t bi = 0; bi < mc.raw_dnf.size(); ++bi) {
          LoweredBranchBuilder lb = prev;
          for (size_t ai = 0; ai < mc.raw_dnf[bi].size(); ++ai) {
            const MatchedPatternAtom& atom = mc.raw_dnf[bi][ai];
            const bool is_regex = (atom.op == BinaryOp::REGEX_MATCH ||
                                   atom.op == BinaryOp::REGEX_IMATCH);
            if (atom.pattern_expr->kind == BoundExprKind::CONSTANT &&
                !mc.static_dnfs[bi][ai].has_value()) {
              if (!is_regex) {
                continue;
              }
              lb.atoms.push_back(atom);
              lb.static_dnfs.emplace_back(
                  trigram_query::TrigramDnfQuery{.match_all = true});
              continue;
            }
            lb.atoms.push_back(atom);
            lb.static_dnfs.push_back(mc.static_dnfs[bi][ai]);
          }
          next.push_back(std::move(lb));
        }
      }
      combined_branches = std::move(next);
      combined_est_grams += mc.est_grams;
    }
  }

  if (combined_branches.empty()) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  // Attach any unmatched constant regex atoms on `best_col_idx` (e.g.
  // `WHERE body ~ '[unclosed' AND body LIKE '%zzz%'`) with `match_all` DNF so
  // `ExecutePatternSearch` always validates RE2 syntax before returning 0 rows.
  for (const auto& [rcol, ratom] : unmatched_regex_checks) {
    if (rcol != best_col_idx) {
      continue;
    }
    combined_branches[0].atoms.push_back(ratom);
    combined_branches[0].static_dnfs.emplace_back(
        trigram_query::TrigramDnfQuery{.match_all = true});
  }

  // Lower pattern expressions (column-free -> empty `SlotMap`).
  const SlotMap empty_slots;
  std::vector<std::vector<TrigramPatternAtom>> phys_dnf;
  phys_dnf.reserve(combined_branches.size());
  for (auto& lb : combined_branches) {
    std::vector<TrigramPatternAtom> phys_branch;
    phys_branch.reserve(lb.atoms.size());
    for (size_t i = 0; i < lb.atoms.size(); ++i) {
      auto pe_res =
          LowerBoundExprToPhysical(lb.atoms[i].pattern_expr, empty_slots, lctx);
      if (!pe_res.ok()) {
        return pe_res.status();
      }
      phys_branch.push_back(TrigramPatternAtom{
          .op = lb.atoms[i].op,
          .pattern_expr = std::move(pe_res).value(),
          .static_dnf = std::move(lb.static_dnfs[i]),
      });
    }
    phys_dnf.push_back(std::move(phys_branch));
  }

  // Lossless-recall invariant: ALL original `WHERE` conjuncts (including the
  // `LIKE`/`ILIKE`/`~`/`~*` predicates!) remain in `residual_filter` for exact
  // row verification.
  auto res_filt_res = LowerConjunctListToBaseSlots(get, conjuncts, lctx);
  if (!res_filt_res.ok()) {
    return res_filt_res.status();
  }

  // Heuristic trigram prefilter selectivity: tighter with more required grams,
  // wider with more OR branches.
  const size_t capped_grams = std::clamp<size_t>(combined_est_grams, 1u, 6u);
  const double base_branch_sel =
      std::pow(0.35, static_cast<double>(capped_grams));
  const double tri_sel = std::clamp(
      base_branch_sel * static_cast<double>(phys_dnf.size()), 0.005, 0.35);
  const double filt_sel =
      EstimateResidualSelectivity(get, get_binding_to_col, conjuncts, lctx);

  auto tscan = std::make_unique<PhysicalTrigramIndexScanNode>(
      get.table, *best_idx, best_col_idx, TrigramScanMode::PATTERN_FILTER,
      get.projected_col_indices, get.schema, std::move(res_filt_res).value(),
      tri_sel, filt_sel, combined_est_grams);
  tscan->pattern_dnf = std::move(phys_dnf);
  AnnotateNodeCost(tscan.get(), lctx,
                   LookupLogicalProps(enclosing_filter, lctx));

  return std::optional<LoweredPlan>{
      LoweredPlan{std::move(tscan), PhysicalProperties{}}};
}

// Builds a `SIMILARITY_FILTER` candidate from `WHERE similarity(col, q) >= / >
// thresh`.
[[nodiscard]] Result<std::optional<LoweredPlan>>
TryBuildSimilarityFilterCandidate(
    const LogicalGet& get, const LogicalFilter& enclosing_filter,
    const OrderSpec& required_order,
    const ankerl::unordered_dense::map<ColumnBinding, uint32_t>&
        get_binding_to_col,
    std::span<const BoundExpr* const> conjuncts, const LowerContext& lctx,
    bool zero_output_cols) {
  const IndexCatalogEntry* chosen_idx = nullptr;
  MatchedSimilarityPred chosen_pred;
  size_t absorbed_idx = conjuncts.size();

  for (size_t i = 0; i < conjuncts.size(); ++i) {
    auto m = MatchSimilarityFilterPred(conjuncts[i], get_binding_to_col);
    if (!m.has_value()) {
      continue;
    }

    // If threshold is statically `<= 0` with `>=` (or `< 0` with `>`), every
    // non-NULL row matches — decline index scan so SeqScan runs directly.
    if (const auto c_thresh = TryExtractConstantDouble(m->threshold_expr);
        c_thresh.has_value()) {
      if (*c_thresh < 0.0 || (*c_thresh == 0.0 && m->inclusive)) {
        continue;
      }
    }

    const auto indexes = FindMatchingTrigramIndexes(
        *get.table, m->call.col_idx, lctx.opt_ctx.snapshot_read_ts,
        /*require_gram_size_3=*/true);
    if (!indexes.empty()) {
      chosen_idx = indexes[0];
      chosen_pred = *m;
      absorbed_idx = i;
      break;
    }
  }

  if (chosen_idx == nullptr) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  std::vector<const BoundExpr*> remaining_conjuncts;
  for (size_t i = 0; i < conjuncts.size(); ++i) {
    if (i == absorbed_idx) {
      continue;
    }
    remaining_conjuncts.push_back(conjuncts[i]);
  }

  const SlotMap empty_slots;
  auto q_res =
      LowerBoundExprToPhysical(chosen_pred.call.query_expr, empty_slots, lctx);
  if (!q_res.ok()) {
    return q_res.status();
  }
  auto thresh_res =
      LowerBoundExprToPhysical(chosen_pred.threshold_expr, empty_slots, lctx);
  if (!thresh_res.ok()) {
    return thresh_res.status();
  }

  auto res_filt_res =
      LowerConjunctListToBaseSlots(get, remaining_conjuncts, lctx);
  if (!res_filt_res.ok()) {
    return res_filt_res.status();
  }

  const double filt_sel = EstimateResidualSelectivity(
      get, get_binding_to_col, remaining_conjuncts, lctx);
  const auto c_thresh = TryExtractConstantDouble(chosen_pred.threshold_expr);
  const double tri_sel =
      c_thresh.has_value()
          ? std::clamp(0.20 * (1.0 - std::clamp(*c_thresh, 0.0, 0.95)), 0.01,
                       0.20)
          : 0.05;

  const bool shrink_zero_cols = zero_output_cols && required_order.Empty() &&
                                res_filt_res.value() == nullptr;
  const std::vector<uint32_t> empty_cols;
  const std::vector<ColumnSchema> empty_schema;

  auto tscan = std::make_unique<PhysicalTrigramIndexScanNode>(
      get.table, *chosen_idx, chosen_pred.call.col_idx,
      TrigramScanMode::SIMILARITY_FILTER,
      shrink_zero_cols ? empty_cols : get.projected_col_indices,
      shrink_zero_cols ? empty_schema : get.schema,
      std::move(res_filt_res).value(), tri_sel, filt_sel, /*est_grams=*/6u);
  tscan->query_expr = std::move(q_res).value();
  tscan->threshold_expr = std::move(thresh_res).value();
  tscan->threshold_inclusive = chosen_pred.inclusive;
  tscan->require_match = true;
  AnnotateNodeCost(tscan.get(), lctx,
                   LookupLogicalProps(enclosing_filter, lctx));

  return std::optional<LoweredPlan>{
      LoweredPlan{std::move(tscan), PhysicalProperties{}}};
}

}  // namespace

Result<std::optional<LoweredPlan>> TryBuildTrigramFilterCandidate(
    const LogicalGet& get, const LogicalFilter& enclosing_filter,
    const OrderSpec& required_order, const LowerContext& lctx,
    bool zero_output_cols) {
  if (!lctx.opt_ctx.config.toggles.enable_indexscan || get.table == nullptr ||
      enclosing_filter.predicate == nullptr ||
      get.bindings.size() != get.projected_col_indices.size() ||
      BoundExprHasVolatileOrSubquery(*enclosing_filter.predicate)) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  // Fast exit when the table carries zero snapshot-visible trigram indexes.
  bool has_trigram_idx = false;
  for (const IndexCatalogEntry& idx : get.table->indexes) {
    if (idx.IsTrigram() &&
        idx.created_commit_ts <= lctx.opt_ctx.snapshot_read_ts) {
      has_trigram_idx = true;
      break;
    }
  }
  if (!has_trigram_idx) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  ankerl::unordered_dense::map<ColumnBinding, uint32_t> get_binding_to_col;
  get_binding_to_col.reserve(get.bindings.size());
  for (size_t i = 0; i < get.bindings.size(); ++i) {
    get_binding_to_col.emplace(get.bindings[i], get.projected_col_indices[i]);
  }

  std::vector<const BoundExpr*> conjuncts;
  CollectAndConjuncts(enclosing_filter.predicate.get(), &conjuncts);

  auto pat_res = TryBuildPatternFilterCandidate(
      get, enclosing_filter, get_binding_to_col, conjuncts, lctx);
  if (!pat_res.ok()) {
    return pat_res.status();
  }

  auto sim_res = TryBuildSimilarityFilterCandidate(
      get, enclosing_filter, required_order, get_binding_to_col, conjuncts,
      lctx, zero_output_cols);
  if (!sim_res.ok()) {
    return sim_res.status();
  }

  if (pat_res.value().has_value() && sim_res.value().has_value()) {
    if (sim_res.value()->node->estimated_cost <
        pat_res.value()->node->estimated_cost) {
      return sim_res;
    }
    return pat_res;
  }
  if (pat_res.value().has_value()) {
    return pat_res;
  }
  return sim_res;
}

Result<std::optional<LoweredPlan>> TryBuildTrigramTopKCandidate(
    const LogicalLimit& lim, const LogicalSort& sort,
    const LogicalProjection* strip_proj, uint64_t limit_val,
    uint64_t offset_val, const LowerContext& lctx) {
  if (!lctx.opt_ctx.config.toggles.enable_indexscan || limit_val == 0u) {
    return std::optional<LoweredPlan>{std::nullopt};
  }
  if (sort.order_by.size() != 1u || !sort.order_by[0].is_desc ||
      sort.order_by[0].expr == nullptr || sort.children.size() != 1u ||
      sort.children[0] == nullptr) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  const LogicalPlanNode* cur = sort.children[0].get();
  const LogicalProjection* inner_proj = nullptr;
  if (cur->kind == LogicalPlanKind::PROJECTION) {
    inner_proj = static_cast<const LogicalProjection*>(cur);
    if (inner_proj->children.size() != 1u ||
        inner_proj->children[0] == nullptr) {
      return std::optional<LoweredPlan>{std::nullopt};
    }
    cur = inner_proj->children[0].get();
  }

  std::vector<const LogicalFilter*> filters;
  while (cur != nullptr && cur->kind == LogicalPlanKind::FILTER) {
    const auto* filt = static_cast<const LogicalFilter*>(cur);
    if (filt->children.size() != 1u || filt->children[0] == nullptr) {
      return std::optional<LoweredPlan>{std::nullopt};
    }
    filters.push_back(filt);
    cur = filt->children[0].get();
  }

  if (cur == nullptr || cur->kind != LogicalPlanKind::GET) {
    return std::optional<LoweredPlan>{std::nullopt};
  }
  const auto* get = static_cast<const LogicalGet*>(cur);
  if (get->table == nullptr ||
      get->bindings.size() != get->projected_col_indices.size()) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  ankerl::unordered_dense::map<ColumnBinding, uint32_t> get_binding_to_col;
  get_binding_to_col.reserve(get->bindings.size());
  for (size_t i = 0; i < get->bindings.size(); ++i) {
    get_binding_to_col.emplace(get->bindings[i], get->projected_col_indices[i]);
  }

  const BoundExpr* sim_expr =
      ResolveSingleProjRef(sort.order_by[0].expr.get(), inner_proj);
  auto matched = MatchSimilarityCall(sim_expr, get_binding_to_col);
  if (!matched.has_value()) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  const auto indexes = FindMatchingTrigramIndexes(*get->table, matched->col_idx,
                                                  lctx.opt_ctx.snapshot_read_ts,
                                                  /*require_gram_size_3=*/true);
  if (indexes.empty()) {
    return std::optional<LoweredPlan>{std::nullopt};
  }
  const IndexCatalogEntry* chosen_idx = indexes[0];

  // PostgreSQL `DESC` defaults to `NULLS FIRST` while `similarity(NULL, q)` is
  // NULL-strict. Gate `SIMILARITY_TOPK` identically to HNSW (`!nulls_first ||
  // col_is_not_null`) so bare `ORDER BY similarity(col, q) DESC LIMIT K` on a
  // nullable column with no null-rejecting `WHERE` falls through to `SeqScan +
  // TopN` and returns `NULL` rows first.
  bool col_is_not_null = (matched->col_idx < get->table->columns.size() &&
                          !get->table->columns[matched->col_idx].nullable);
  if (!col_is_not_null) {
    const ankerl::unordered_dense::set<ColumnBinding> col_set = {
        matched->col_binding};
    for (const LogicalFilter* filt : filters) {
      if (filt->predicate != nullptr &&
          RejectsNulls(*filt->predicate, col_set)) {
        col_is_not_null = true;
        break;
      }
    }
  }
  if (sort.order_by[0].nulls_first && !col_is_not_null) {
    return std::optional<LoweredPlan>{std::nullopt};
  }

  // Inspect `WHERE` conjuncts for an absorbable `similarity(col, q) >= / >
  // thresh` predicate matching the ORDER BY target.
  const BoundExpr* absorbed_thresh_expr = nullptr;
  bool absorbed_thresh_inclusive = true;
  bool require_match = false;
  std::vector<const BoundExpr*> remaining_conjuncts;

  for (const LogicalFilter* filt : filters) {
    if (filt->predicate == nullptr) {
      continue;
    }
    if (BoundExprHasVolatileOrSubquery(*filt->predicate)) {
      return std::optional<LoweredPlan>{std::nullopt};
    }
    std::vector<const BoundExpr*> conjs;
    CollectAndConjuncts(filt->predicate.get(), &conjs);
    for (const BoundExpr* c : conjs) {
      auto m_pred = MatchSimilarityFilterPred(c, get_binding_to_col);
      if (absorbed_thresh_expr == nullptr && m_pred.has_value() &&
          m_pred->call.col_idx == matched->col_idx &&
          BoundExprEquals(*m_pred->call.query_expr, *matched->query_expr)) {
        const auto c_thresh = TryExtractConstantDouble(m_pred->threshold_expr);
        // Only absorb positive thresholds directly into `TrigramSimilarityCursor`;
        // non-positive thresholds stay in `remaining_conjuncts` so zero-similarity
        // rows are preserved cleanly on fallback.
        if (!c_thresh.has_value() || *c_thresh > 0.0 ||
            (*c_thresh == 0.0 && !m_pred->inclusive)) {
          absorbed_thresh_expr = m_pred->threshold_expr;
          absorbed_thresh_inclusive = m_pred->inclusive;
          require_match = true;
          continue;
        }
      }
      remaining_conjuncts.push_back(c);
    }
  }

  // Resolve final output expressions in terms of `get`'s bindings.
  std::vector<const BoundExpr*> final_exprs;
  std::vector<std::unique_ptr<BoundExpr>> synth_get_refs;
  if (strip_proj != nullptr) {
    final_exprs.reserve(strip_proj->expressions.size());
    for (const auto& e : strip_proj->expressions) {
      const BoundExpr* resolved = ResolveSingleProjRef(e.get(), inner_proj);
      if (resolved == nullptr || BoundExprHasVolatileOrSubquery(*resolved)) {
        return std::optional<LoweredPlan>{std::nullopt};
      }
      final_exprs.push_back(resolved);
    }
  } else if (inner_proj != nullptr) {
    final_exprs.reserve(inner_proj->expressions.size());
    for (const auto& e : inner_proj->expressions) {
      if (e == nullptr || BoundExprHasVolatileOrSubquery(*e)) {
        return std::optional<LoweredPlan>{std::nullopt};
      }
      final_exprs.push_back(e.get());
    }
  } else {
    final_exprs.reserve(get->bindings.size());
    synth_get_refs.reserve(get->bindings.size());
    for (size_t i = 0; i < get->bindings.size(); ++i) {
      synth_get_refs.push_back(std::make_unique<BoundColumnRefExpr>(
          get->bindings[i], get->schema[i].type));
      final_exprs.push_back(synth_get_refs.back().get());
    }
  }

  std::vector<uint32_t> scan_projected_cols;
  ankerl::unordered_dense::map<uint32_t, size_t> base_col_to_scan_slot;
  auto ensure_scan_col = [&](uint32_t base_col) -> size_t {
    const auto it = base_col_to_scan_slot.find(base_col);
    if (it != base_col_to_scan_slot.end()) {
      return it->second;
    }
    const size_t slot = scan_projected_cols.size();
    scan_projected_cols.push_back(base_col);
    base_col_to_scan_slot.emplace(base_col, slot);
    return slot;
  };

  bool emit_sim_col = false;
  bool direct_identity_output = true;
  std::vector<int64_t> direct_slots;
  direct_slots.reserve(final_exprs.size());

  for (const BoundExpr* expr : final_exprs) {
    if (BoundExprEquals(*expr, *sim_expr)) {
      emit_sim_col = true;
      direct_slots.push_back(-1);
      continue;
    }

    if (expr->kind == BoundExprKind::COLUMN_REF) {
      const auto& ref = static_cast<const BoundColumnRefExpr&>(*expr);
      const auto it = get_binding_to_col.find(ref.binding);
      if (it == get_binding_to_col.end()) {
        return std::optional<LoweredPlan>{std::nullopt};
      }
      const size_t slot = ensure_scan_col(it->second);
      direct_slots.push_back(static_cast<int64_t>(slot));
      continue;
    }

    direct_identity_output = false;
    bool all_refs_in_get = true;
    VisitBoundExpr(*expr, [&](const BoundExpr& sub) {
      if (sub.kind == BoundExprKind::COLUMN_REF) {
        const auto& ref = static_cast<const BoundColumnRefExpr&>(sub);
        const auto it = get_binding_to_col.find(ref.binding);
        if (it == get_binding_to_col.end()) {
          all_refs_in_get = false;
        } else {
          (void)ensure_scan_col(it->second);
        }
      }
    });
    if (!all_refs_in_get) {
      return std::optional<LoweredPlan>{std::nullopt};
    }
  }

  if (direct_identity_output) {
    const size_t expected_total =
        scan_projected_cols.size() + (emit_sim_col ? 1u : 0u);
    if (direct_slots.size() != expected_total) {
      direct_identity_output = false;
    } else {
      for (size_t i = 0; i < direct_slots.size(); ++i) {
        const int64_t want = (emit_sim_col && i == scan_projected_cols.size())
                                 ? -1
                                 : static_cast<int64_t>(i);
        if (direct_slots[i] != want) {
          direct_identity_output = false;
          break;
        }
      }
    }
  }

  const SlotMap empty_slots;
  auto q_res = LowerBoundExprToPhysical(matched->query_expr, empty_slots, lctx);
  if (!q_res.ok()) {
    return q_res.status();
  }

  std::unique_ptr<PhysicalExpr> phys_thresh;
  if (absorbed_thresh_expr != nullptr) {
    auto t_res =
        LowerBoundExprToPhysical(absorbed_thresh_expr, empty_slots, lctx);
    if (!t_res.ok()) {
      return t_res.status();
    }
    phys_thresh = std::move(t_res).value();
  }

  auto res_filt_res =
      LowerConjunctListToBaseSlots(*get, remaining_conjuncts, lctx);
  if (!res_filt_res.ok()) {
    return res_filt_res.status();
  }
  const double filt_sel = EstimateResidualSelectivity(
      *get, get_binding_to_col, remaining_conjuncts, lctx);

  std::vector<ColumnSchema> scan_schema;
  scan_schema.reserve(scan_projected_cols.size() + (emit_sim_col ? 1u : 0u));
  for (uint32_t base_col : scan_projected_cols) {
    if (base_col < get->table->columns.size()) {
      scan_schema.push_back(ColumnSchema{get->table->columns[base_col].name,
                                         get->table->columns[base_col].type});
    } else {
      scan_schema.push_back(
          ColumnSchema{"?column?", LogicalType{TypeId::INT4}});
    }
  }
  if (emit_sim_col) {
    scan_schema.push_back(
        ColumnSchema{"similarity", LogicalType{TypeId::FLOAT8}});
  }

  auto tscan = std::make_unique<PhysicalTrigramIndexScanNode>(
      get->table, *chosen_idx, matched->col_idx,
      TrigramScanMode::SIMILARITY_TOPK, scan_projected_cols,
      direct_identity_output ? lim.schema : scan_schema,
      std::move(res_filt_res).value(), /*trigram_sel=*/0.10, filt_sel,
      /*est_grams=*/6u);
  tscan->query_expr = std::move(q_res).value();
  tscan->threshold_expr = std::move(phys_thresh);
  tscan->threshold_inclusive = absorbed_thresh_inclusive;
  tscan->require_match = require_match;
  tscan->limit = limit_val;
  tscan->offset = offset_val;
  tscan->emit_similarity_col = emit_sim_col;
  AnnotateNodeCost(tscan.get(), lctx, LookupLogicalProps(lim, lctx));

  if (direct_identity_output) {
    return std::optional<LoweredPlan>{
        LoweredPlan{std::move(tscan), PhysicalProperties{}}};
  }

  SlotMap scan_slots;
  for (size_t i = 0; i < get->bindings.size(); ++i) {
    const auto it = base_col_to_scan_slot.find(get->projected_col_indices[i]);
    if (it != base_col_to_scan_slot.end()) {
      scan_slots.emplace(get->bindings[i], static_cast<uint32_t>(it->second));
    }
  }

  std::vector<std::unique_ptr<PhysicalExpr>> proj_exprs;
  proj_exprs.reserve(final_exprs.size());
  for (const BoundExpr* expr : final_exprs) {
    if (emit_sim_col && BoundExprEquals(*expr, *sim_expr)) {
      proj_exprs.push_back(std::make_unique<PhysicalColumnRefExpr>(
          static_cast<uint32_t>(scan_projected_cols.size()),
          LogicalType{TypeId::FLOAT8}));
      continue;
    }
    auto pe_res = LowerBoundExprToPhysical(expr, scan_slots, lctx);
    if (!pe_res.ok()) {
      return pe_res.status();
    }
    proj_exprs.push_back(std::move(pe_res).value());
  }

  auto proj_node = std::make_unique<PhysicalProjectionNode>(
      std::move(proj_exprs), lim.schema, std::move(tscan));
  AnnotateNodeCost(proj_node.get(), lctx, LookupLogicalProps(lim, lctx));
  return std::optional<LoweredPlan>{
      LoweredPlan{std::move(proj_node), PhysicalProperties{}}};
}

}  // namespace rocksql::physical_opt_detail
