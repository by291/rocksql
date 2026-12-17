// =============================================================================
// optimizer/cbo/selectivity_join_index.cpp — Join, Scan, Distinct & SetOp Stats
// =============================================================================
//
// Implements equi-join selectivity (`eqjoinsel` MCV overlap & FK-PK referential
// integrity), unified join-step cardinality/cost estimation, scan/filter/index
// pinned-constant propagation, multi-column `GROUP BY`/`DISTINCT` occupancy
// scaling, `TABLE_FUNC` calibration, and `SET_OP` cardinality estimation.
// =============================================================================

#include "optimizer/cbo/selectivity_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <ranges>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr_visitor.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_internal.hpp"

namespace rocksql::optimizer_detail {
namespace {

template <typename Traits>
CostEstimate EstimateJoinStepT(JoinType join_type, const CostEstimate& left_est,
                               const CostEstimate& right_est,
                               const typename Traits::Expr::Expr* condition,
                               const typename Traits::Map& combined_sources,
                               bool is_hash_join, const CostParameters& params,
                               SelectivityConfig sel_cfg = {},
                               const JoinCostContext* join_ctx = nullptr) {
  using ET = typename Traits::Expr;
  const double l_rows = std::max(0.0, left_est.rows);
  const double r_rows = std::max(0.0, right_est.rows);

  double out_rows = 0.0;
  if (join_type == JoinType::CROSS || condition == nullptr) {
    if (join_type == JoinType::SEMI) {
      out_rows = (r_rows > 0.0) ? l_rows : 0.0;
    } else if (join_type == JoinType::ANTI) {
      out_rows = (r_rows > 0.0) ? 0.0 : l_rows;
    } else if (join_type == JoinType::MARK || join_type == JoinType::SINGLE) {
      out_rows = l_rows;
    } else {
      out_rows = l_rows * r_rows;
    }
  } else {
    std::vector<const typename ET::Expr*> conjuncts;
    CollectAndConjunctViewsT<typename ET::Expr>(condition, &conjuncts);

    double total_sel = 1.0;
    std::vector<EquiJoinPairSpec> equi_pairs;
    std::vector<const typename ET::Expr*> residual_conjuncts;
    equi_pairs.reserve(conjuncts.size());
    residual_conjuncts.reserve(conjuncts.size());

    for (const typename ET::Expr* c : conjuncts) {
      if (c == nullptr) {
        continue;
      }
      if (c->kind == ET::Kind::BINARY) {
        const auto& bin = static_cast<const typename ET::Binary&>(*c);
        if (bin.op == BinaryOp::EQ ||
            bin.op == BinaryOp::IS_NOT_DISTINCT_FROM) {
          const auto* l_ref =
              UnwrapCastColumnRefT<typename ET::Expr>(bin.left.get());
          const auto* r_ref =
              UnwrapCastColumnRefT<typename ET::Expr>(bin.right.get());
          typename Traits::Key l_key{};
          typename Traits::Key r_key{};
          if (l_ref != nullptr && r_ref != nullptr &&
              Traits::ExtractKey(*l_ref, &l_key) &&
              Traits::ExtractKey(*r_ref, &r_key) && l_key != r_key) {
            const ColumnStatSource* l_src =
                Traits::Find(l_key, combined_sources);
            const ColumnStatSource* r_src =
                Traits::Find(r_key, combined_sources);
            const bool fk_cast_safe =
                (UnwrapLosslessJoinColRef(bin.left.get()) != nullptr &&
                 UnwrapLosslessJoinColRef(bin.right.get()) != nullptr);
            equi_pairs.push_back(EquiJoinPairSpec{
                l_src,
                r_src,
                bin.op == BinaryOp::IS_NOT_DISTINCT_FROM,
                fk_cast_safe,
            });
            continue;
          }
        }
      }

      residual_conjuncts.push_back(c);
    }

    if (!equi_pairs.empty()) {
      const CatalogView catalog =
          (join_ctx != nullptr) ? join_ctx->catalog : CatalogView{};
      const uint64_t snapshot_ts = (join_ctx != nullptr)
                                       ? join_ctx->snapshot_read_ts
                                       : std::numeric_limits<uint64_t>::max();
      total_sel *= EstimateEquiJoinPairsSelectivity(equi_pairs, l_rows, r_rows,
                                                    catalog, snapshot_ts);
    }

    // Evaluate all non-equijoin `ON` conjuncts together through
    // `EstimateAndConjunctsSelectivityT` so single-table multi-column filters
    // in outer-join `ON` clauses (and same-column range bounds) apply Stage 1-3
    // MCV / dependencies / exponential backoff consistently with `HashJoin` and
    // `MergeJoin`.
    if (!residual_conjuncts.empty()) {
      total_sel *= Traits::EstimateAndConjuncts(residual_conjuncts,
                                                combined_sources, sel_cfg);
    }

    const double inner_rows = l_rows * r_rows * total_sel;
    switch (join_type) {
      case JoinType::INNER:
      case JoinType::CROSS:
        out_rows = inner_rows;
        break;
      case JoinType::LEFT:
        out_rows = std::max(l_rows, inner_rows);
        break;
      case JoinType::RIGHT:
        out_rows = std::max(r_rows, inner_rows);
        break;
      case JoinType::FULL:
        out_rows = std::max(std::max(l_rows, r_rows), inner_rows);
        break;
      case JoinType::SEMI:
        out_rows = std::min(l_rows, std::max(0.0, inner_rows));
        break;
      case JoinType::ANTI:
        out_rows =
            std::max(0.0, l_rows - std::min(l_rows, std::max(0.0, inner_rows)));
        break;
      case JoinType::MARK:
      case JoinType::SINGLE:
        out_rows = l_rows;
        break;
    }
  }

  if (is_hash_join) {
    return CostModel::EstimateHashJoinStepCost(join_type, left_est, right_est,
                                               out_rows, params, join_ctx);
  }

  const double step_cost =
      left_est.cost + right_est.cost + l_rows * r_rows * params.nlj_pair_cost;
  const bool right_outer =
      (join_type == JoinType::RIGHT || join_type == JoinType::FULL);
  const double startup_cost =
      right_outer ? step_cost : (right_est.cost + left_est.startup_cost);

  return CostEstimate{out_rows, step_cost, std::min(startup_cost, step_cost)};
}

template <typename Traits>
void ApplyFilterPinnedConstantsT(const typename Traits::Expr::Expr* predicate,
                                 typename Traits::Map* col_sources) {
  using ET = typename Traits::Expr;
  if (predicate == nullptr || col_sources == nullptr) {
    return;
  }

  std::vector<const typename ET::Expr*> conjuncts;
  CollectAndConjunctViewsT<typename ET::Expr>(predicate, &conjuncts);
  for (const typename ET::Expr* c : conjuncts) {
    if (c == nullptr || c->kind != ET::Kind::BINARY) {
      continue;
    }
    const auto& bin = static_cast<const typename ET::Binary&>(*c);
    if (bin.op != BinaryOp::EQ || bin.left == nullptr || bin.right == nullptr) {
      continue;
    }

    const typename ET::ColumnRef* col_ref = nullptr;
    const typename ET::Constant* const_expr = nullptr;
    if (bin.left->kind == ET::Kind::COLUMN_REF &&
        bin.right->kind == ET::Kind::CONSTANT) {
      col_ref = static_cast<const typename ET::ColumnRef*>(bin.left.get());
      const_expr = static_cast<const typename ET::Constant*>(bin.right.get());
    } else if (bin.right->kind == ET::Kind::COLUMN_REF &&
               bin.left->kind == ET::Kind::CONSTANT) {
      col_ref = static_cast<const typename ET::ColumnRef*>(bin.right.get());
      const_expr = static_cast<const typename ET::Constant*>(bin.left.get());
    }

    if (col_ref != nullptr && const_expr != nullptr &&
        !const_expr->value.IsNull()) {
      typename Traits::Key key{};
      if (Traits::ExtractKey(*col_ref, &key)) {
        if (ColumnStatSource* dst = Traits::FindMut(key, col_sources);
            dst != nullptr) {
          dst->pinned_constant = const_expr->value;
        }
      }
    }
  }
}

template <typename ExprT>
const typename ExprTraits<ExprT>::ColumnRef* UnwrapLosslessJoinColRefT(
    const ExprT* expr) noexcept {
  using ET = ExprTraits<ExprT>;
  while (expr != nullptr) {
    if (expr->kind == ET::Kind::COLUMN_REF) {
      return static_cast<const typename ET::ColumnRef*>(expr);
    }
    if (expr->kind == ET::Kind::CAST) {
      const auto& cast = static_cast<const typename ET::Cast&>(*expr);
      if (cast.arg == nullptr) {
        return nullptr;
      }
      const LogicalType& from = cast.arg->return_type;
      const LogicalType& to = cast.return_type;
      // Allow identity casts and lossless `INT4 -> INT8` widening only; reject
      // narrowing/lossy casts (e.g. `INT8 -> INT4`, `TIMESTAMP -> DATE`).
      const bool lossless =
          (from == to) || (from.id == TypeId::INT4 && to.id == TypeId::INT8);
      if (!lossless) {
        return nullptr;
      }
      expr = cast.arg.get();
      continue;
    }
    return nullptr;
  }
  return nullptr;
}

template <typename ExprT>
void ApplyIndexSpecPinnedConstantsT(
    const TableCatalogEntry& table, const IndexScanSpecT<ExprT>& spec,
    const std::vector<uint32_t>& projected_col_indices,
    std::vector<ColumnStatSource>* sources) {
  using ET = ExprTraits<ExprT>;
  if (spec.ranges.size() != 1 || sources == nullptr) {
    return;
  }

  std::vector<uint32_t> key_cols;
  if (spec.index.has_value()) {
    key_cols.reserve(spec.index->key_columns.size());
    for (const IndexColumnDef& kc : spec.index->key_columns) {
      key_cols.push_back(kc.is_expression ? UINT32_MAX : kc.col_idx);
    }
  } else {
    key_cols = table.pk_col_indices;
  }

  const IndexScanRangeT<ExprT>& rng = spec.ranges[0];
  for (size_t i = 0; i < rng.eq_prefix_exprs.size() && i < key_cols.size();
       ++i) {
    const ExprT* eq_expr = rng.eq_prefix_exprs[i].get();
    if (eq_expr == nullptr || eq_expr->kind != ET::Kind::CONSTANT) {
      continue;
    }
    const Value& val =
        static_cast<const typename ET::Constant&>(*eq_expr).value;
    if (val.IsNull()) {
      continue;
    }

    const uint32_t key_col_idx = key_cols[i];
    for (size_t p = 0; p < projected_col_indices.size() && p < sources->size();
         ++p) {
      if (projected_col_indices[p] == key_col_idx) {
        (*sources)[p].pinned_constant = val;
      }
    }
  }
}

template <typename ExprT>
ColumnStatSource ProjectColumnStatSourceT(const ExprT* expr,
                                          const ColumnStatSource& child_src) {
  using ET = ExprTraits<ExprT>;
  ColumnStatSource out = child_src;
  if (expr == nullptr || expr->kind == ET::Kind::COLUMN_REF) {
    return out;
  }

  std::vector<LogicalType> cast_chain;
  const ExprT* cur = expr;
  while (cur != nullptr && cur->kind == ET::Kind::CAST) {
    cast_chain.push_back(cur->return_type);
    cur = static_cast<const typename ET::Cast*>(cur)->arg.get();
  }

  if (out.pinned_constant.has_value()) {
    Value folded = *out.pinned_constant;
    bool cast_ok = true;
    for (auto& it : std::views::reverse(cast_chain)) {
      auto res = folded.CastTo(it);
      if (!res.ok()) {
        cast_ok = false;
        break;
      }
      folded = std::move(res).value();
    }
    if (cast_ok) {
      out.pinned_constant = std::move(folded);
    } else {
      out.pinned_constant.reset();
    }
  }

  if (!cast_chain.empty()) {
    const LogicalType& target = cast_chain.front();
    const bool safe_widening =
        (out.col_type == target) ||
        (out.col_type.id == TypeId::INT4 && target.id == TypeId::INT8);
    if (!safe_widening) {
      out.col_stats.reset();
      out.scan_instance_id = 0;
      out.col_type = target;
    }
  }
  return out;
}

}  // namespace

const BoundColumnRefExpr* UnwrapLosslessJoinColRef(
    const BoundExpr* expr) noexcept {
  return UnwrapLosslessJoinColRefT<BoundExpr>(expr);
}

const PhysicalColumnRefExpr* UnwrapLosslessJoinColRef(
    const PhysicalExpr* expr) noexcept {
  return UnwrapLosslessJoinColRefT<PhysicalExpr>(expr);
}

// Unified PostgreSQL `eqjoinsel` equi-join selectivity estimator for a pair of
// join columns `l_col = r_col`. Checks `pinned_constant` first (avoiding
// selectivity double-counting after EC constant pushdown), then computes exact
// MCV overlap + cross-MCV + remaining non-MCV matching when MCVs exist.
double EstimateEquiJoinPairSelectivity(const ColumnStatSource* l_src,
                                       const ColumnStatSource* r_src,
                                       double l_rows, double r_rows) {
  // 1. Constant-pinned short-circuit: when BOTH columns were already filtered
  //    to a known non-NULL constant, every surviving pair either matches (1.0)
  //    or contradicts (0.0) without double-dividing by `max(ndv_L, ndv_R)`.
  if (l_src != nullptr && r_src != nullptr &&
      l_src->pinned_constant.has_value() &&
      r_src->pinned_constant.has_value()) {
    const Value& lc = *l_src->pinned_constant;
    const Value& rc = *r_src->pinned_constant;
    if (lc.Type() == rc.Type()) {
      return (CompareCanonicalAsc(lc, rc) == 0) ? 1.0 : 0.0;
    }
    const CoercedStatComparison coerced =
        CoerceConstantToColumnTypeForStats(rc, lc.Type(), BinaryOp::EQ);
    if (coerced.kind == CoercedStatComparison::Kind::EXACT) {
      return (CompareCanonicalAsc(lc, coerced.value) == 0) ? 1.0 : 0.0;
    }
    if (coerced.kind == CoercedStatComparison::Kind::ALWAYS_FALSE) {
      return 0.0;
    }
  }

  const ColumnStats* l_cs = (l_src != nullptr && l_src->col_stats != nullptr)
                                ? l_src->col_stats.get()
                                : nullptr;
  const ColumnStats* r_cs = (r_src != nullptr && r_src->col_stats != nullptr)
                                ? r_src->col_stats.get()
                                : nullptr;

  const double l_nf =
      (l_cs != nullptr) ? std::clamp(l_cs->null_frac, 0.0, 1.0) : 0.0;
  const double r_nf =
      (r_cs != nullptr) ? std::clamp(r_cs->null_frac, 0.0, 1.0) : 0.0;

  // 2. MCV-backed `eqjoinsel` when both columns have stats and at least one
  //    has MCV entries over compatible types.
  if (l_cs != nullptr && r_cs != nullptr &&
      (!l_cs->mcv.empty() || !r_cs->mcv.empty())) {
    const LogicalType l_type = InferStatColumnType(*l_src);
    const LogicalType r_type = InferStatColumnType(*r_src);
    const bool same_enc = (l_type.id != TypeId::INVALID && l_type == r_type);

    if (same_enc) {
      const double l_non_null = std::clamp(1.0 - l_nf, 0.0, 1.0);
      const double r_non_null = std::clamp(1.0 - r_nf, 0.0, 1.0);
      const double l_mcv_sum = SumMcvFrequencies(*l_cs);
      const double r_mcv_sum = SumMcvFrequencies(*r_cs);
      const double l_rem_mass = std::max(0.0, l_non_null - l_mcv_sum);
      const double r_rem_mass = std::max(0.0, r_non_null - r_mcv_sum);
      const double l_rem_ndv =
          std::max(1.0, static_cast<double>(l_cs->ndv) -
                            static_cast<double>(l_cs->mcv.size()));
      const double r_rem_ndv =
          std::max(1.0, static_cast<double>(r_cs->ndv) -
                            static_cast<double>(r_cs->mcv.size()));

      const bool r_has_enc =
          (r_cs->encoded_mcv_keys.size() == r_cs->mcv.size());
      const bool l_has_enc =
          (l_cs->encoded_mcv_keys.size() == l_cs->mcv.size());

      std::vector<std::string> r_fallback_keys;
      if (!r_has_enc) {
        r_fallback_keys.reserve(r_cs->mcv.size());
        for (const McvEntry& er : r_cs->mcv) {
          r_fallback_keys.push_back(EncodeCanonicalAsc(er.value));
        }
      }

      ankerl::unordered_dense::map<std::string_view, double> r_mcv_map;
      r_mcv_map.reserve(r_cs->mcv.size());
      for (size_t i = 0; i < r_cs->mcv.size(); ++i) {
        const std::string_view key =
            r_has_enc ? std::string_view(r_cs->encoded_mcv_keys[i])
                      : std::string_view(r_fallback_keys[i]);
        r_mcv_map.emplace(key, r_cs->mcv[i].freq);
      }

      double matched_mcv = 0.0;
      double l_unmatched_freq = 0.0;
      double r_matched_freq = 0.0;

      for (size_t i = 0; i < l_cs->mcv.size(); ++i) {
        const McvEntry& el = l_cs->mcv[i];
        std::string l_fallback;
        const std::string_view l_key =
            l_has_enc
                ? std::string_view(l_cs->encoded_mcv_keys[i])
                : std::string_view(l_fallback = EncodeCanonicalAsc(el.value));
        const auto it = r_mcv_map.find(l_key);
        if (it != r_mcv_map.end()) {
          matched_mcv += el.freq * it->second;
          r_matched_freq += it->second;
        } else {
          l_unmatched_freq += el.freq;
        }
      }

      const double r_unmatched_freq = std::max(0.0, r_mcv_sum - r_matched_freq);

      const double cross_lr =
          (r_rem_mass > 1e-12) ? (l_unmatched_freq * (r_rem_mass / r_rem_ndv))
                               : 0.0;
      const double cross_rl =
          (l_rem_mass > 1e-12) ? (r_unmatched_freq * (l_rem_mass / l_rem_ndv))
                               : 0.0;
      const double non_mcv_term =
          (l_rem_mass > 1e-12 && r_rem_mass > 1e-12)
              ? ((l_rem_mass * r_rem_mass) / std::max(l_rem_ndv, r_rem_ndv))
              : 0.0;

      return std::clamp(matched_mcv + cross_lr + cross_rl + non_mcv_term, 0.0,
                        1.0);
    }
  }

  // 3. Fallback uniform NDV formula when MCVs are absent or types differ.
  double ndv_max = 1.0;
  if (l_cs != nullptr && r_cs != nullptr) {
    ndv_max =
        static_cast<double>(std::max<uint64_t>({1, l_cs->ndv, r_cs->ndv}));
  } else if (l_cs != nullptr) {
    ndv_max = std::max(static_cast<double>(std::max<uint64_t>(1, l_cs->ndv)),
                       std::min(l_rows, r_rows));
  } else if (r_cs != nullptr) {
    ndv_max = std::max(static_cast<double>(std::max<uint64_t>(1, r_cs->ndv)),
                       std::min(l_rows, r_rows));
  } else {
    ndv_max = std::max(1.0, std::max(l_rows, r_rows));
  }

  return std::clamp(((1.0 - l_nf) * (1.0 - r_nf)) / ndv_max, 0.0, 1.0);
}

std::vector<ColumnStatSource> BuildScanColumnSources(
    const TableCatalogEntry& table,
    const std::vector<uint32_t>& projected_col_indices,
    const CatalogView& catalog) {
  LiveTableStatsView live_stats;
  std::shared_ptr<const TableStats> tbl_stats;
  if (catalog) {
    live_stats = catalog.GetLiveTableStats(table.table_id);
    tbl_stats = FilterExtendedStatsForTable(table, live_stats.base);
  }

  const std::optional<uint32_t> leading_pk_col_idx =
      (!table.has_hidden_rowid && !table.pk_col_indices.empty())
          ? std::optional<uint32_t>{table.pk_col_indices[0]}
          : std::nullopt;

  std::vector<ColumnStatSource> sources;
  sources.reserve(projected_col_indices.size());
  for (uint32_t col_idx : projected_col_indices) {
    ColumnStatSource src;
    src.table_id = table.table_id;
    if (col_idx < table.columns.size()) {
      src.col_type = table.columns[col_idx].type;
      src.col_id = table.columns[col_idx].col_id;
    }
    src.table_stats = tbl_stats;
    src.live_row_delta = live_stats.live_row_delta;
    if (leading_pk_col_idx.has_value() && col_idx == *leading_pk_col_idx) {
      src.live_min_pk_key = live_stats.live_min_pk_key;
      src.live_max_pk_key = live_stats.live_max_pk_key;
    }
    if (tbl_stats != nullptr && col_idx < table.columns.size()) {
      const ColumnStats* cs =
          FindColumnStats(*tbl_stats, table.columns[col_idx].col_id);
      if (cs != nullptr) {
        // Aliasing shared_ptr shares `tbl_stats`'s control block with zero
        // allocation and zero `ColumnStats` deep copy.
        src.col_stats = std::shared_ptr<const ColumnStats>(tbl_stats, cs);
      }
    }
    sources.push_back(std::move(src));
  }
  return sources;
}

// Populates `pinned_constant` on projected columns constrained to a single
// non-NULL constant by a single-range `IndexScanSpec::ranges[0].eq_prefix_exprs`.
void ApplyIndexSpecPinnedConstants(
    const TableCatalogEntry& table, const IndexScanSpec& spec,
    const std::vector<uint32_t>& projected_col_indices,
    std::vector<ColumnStatSource>* sources) {
  ApplyIndexSpecPinnedConstantsT<BoundExpr>(table, spec, projected_col_indices,
                                            sources);
}

void ApplyIndexSpecPinnedConstants(
    const TableCatalogEntry& table, const PhysicalIndexScanSpec& spec,
    const std::vector<uint32_t>& projected_col_indices,
    std::vector<ColumnStatSource>* sources) {
  ApplyIndexSpecPinnedConstantsT<PhysicalExpr>(table, spec,
                                               projected_col_indices, sources);
}

ColumnStatSource ProjectColumnStatSource(const BoundExpr* expr,
                                         const ColumnStatSource& child_src) {
  return ProjectColumnStatSourceT<BoundExpr>(expr, child_src);
}

ColumnStatSource ProjectColumnStatSource(const PhysicalExpr* expr,
                                         const ColumnStatSource& child_src) {
  return ProjectColumnStatSourceT<PhysicalExpr>(expr, child_src);
}

CostEstimate EstimateJoinStepPhysical(
    JoinType join_type, const CostEstimate& left_est,
    const CostEstimate& right_est, const BoundExpr* condition,
    const std::vector<ColumnStatSource>& combined_sources, bool is_hash_join,
    const CostParameters& params, SelectivityConfig sel_cfg,
    const JoinCostContext* join_ctx) {
  return EstimateJoinStepT<PhysicalColLookup>(
      join_type, left_est, right_est, condition, combined_sources, is_hash_join,
      params, sel_cfg, join_ctx);
}

CostEstimate EstimateJoinStepPhysical(
    JoinType join_type, const CostEstimate& left_est,
    const CostEstimate& right_est, const PhysicalExpr* condition,
    const std::vector<ColumnStatSource>& combined_sources, bool is_hash_join,
    const CostParameters& params, SelectivityConfig sel_cfg,
    const JoinCostContext* join_ctx) {
  return EstimateJoinStepT<PhysicalExprColLookup>(
      join_type, left_est, right_est, condition, combined_sources, is_hash_join,
      params, sel_cfg, join_ctx);
}

CostEstimate EstimateJoinStepLogical(
    JoinType join_type, const CostEstimate& left_est,
    const CostEstimate& right_est, const BoundExpr* condition,
    const LogicalColumnStatMap& combined_sources, bool is_hash_join,
    const CostParameters& params, SelectivityConfig sel_cfg,
    const JoinCostContext* join_ctx) {
  return EstimateJoinStepT<LogicalColLookup>(
      join_type, left_est, right_est, condition, combined_sources, is_hash_join,
      params, sel_cfg, join_ctx);
}

double EstimateEquiJoinPairsSelectivity(
    const std::vector<EquiJoinPairSpec>& pairs, double left_rows,
    double right_rows, const CatalogView& catalog, uint64_t snapshot_read_ts) {
  if (pairs.empty()) {
    return 1.0;
  }

  const size_t n = pairs.size();
  std::vector<bool> consumed(n, false);
  double total_sel = 1.0;

  // ---------------------------------------------------------------------------
  // Stage 1: Both-sides-pinned constant fast-path & contradiction check.
  // ---------------------------------------------------------------------------
  // Must execute BEFORE FK-PK matching so contradictory constants (`o.a = 1
  // AND p.a = 2`) always yield `0.0` and EC-pushed composite FK prefixes
  // (`o.a = 1 AND p.a = 1`) do not over-divide by full base `N_parent`.
  for (size_t i = 0; i < n; ++i) {
    const ColumnStatSource* l_src = pairs[i].left_src;
    const ColumnStatSource* r_src = pairs[i].right_src;
    if (l_src != nullptr && r_src != nullptr &&
        l_src->pinned_constant.has_value() &&
        r_src->pinned_constant.has_value()) {
      const double sel =
          EstimateEquiJoinPairSelectivity(l_src, r_src, left_rows, right_rows);
      if (sel <= 0.0) {
        return 0.0;
      }
      total_sel *= sel;
      consumed[i] = true;
    }
  }

  // ---------------------------------------------------------------------------
  // Stage 2: MVCC-safe single & composite FK-PK referential-integrity matching.
  // ---------------------------------------------------------------------------
  if (catalog) {
    // Memoize `CatalogView::GetTableById` per call so multi-column FKs look up
    // each child table at most once.
    ankerl::unordered_dense::map<uint32_t,
                                 std::shared_ptr<const TableCatalogEntry>>
        table_cache;
    auto get_table = [&](uint32_t tid) -> const TableCatalogEntry* {
      auto [it, inserted] = table_cache.try_emplace(tid, nullptr);
      if (inserted) {
        if (auto res = catalog.GetTableById(tid); res.ok()) {
          it->second = std::move(res).value();
        }
      }
      return it->second.get();
    };

    struct FkCandidateMatch {
      std::vector<size_t> pair_indices;
      size_t fk_arity = 0;
      uint64_t child_scan = 0;
      uint64_t parent_scan = 0;
      uint32_t fk_id = 0;
      double selectivity = 1.0;
    };

    struct AppliedFkKey {
      uint64_t child_scan = 0;
      uint64_t parent_scan = 0;
      uint32_t fk_id = 0;
      bool operator==(const AppliedFkKey&) const = default;
    };
    std::vector<AppliedFkKey> applied_fks;

    // Greedily consume the largest-arity matching FK constraint (tie-broken by
    // lowest `fk_id`) until no unconsumed non-null-safe FK group remains.
    while (true) {
      std::optional<FkCandidateMatch> best_match;

      // Examine both directed orientations (`dir == 0`: left=child, right=parent;
      // `dir == 1`: right=child, left=parent).
      struct DirectedKey {
        uint64_t child_scan = 0;
        uint32_t child_tid = 0;
        uint64_t parent_scan = 0;
        uint32_t parent_tid = 0;

        bool operator<(const DirectedKey& o) const noexcept {
          if (child_scan != o.child_scan)
            return child_scan < o.child_scan;
          if (child_tid != o.child_tid)
            return child_tid < o.child_tid;
          if (parent_scan != o.parent_scan)
            return parent_scan < o.parent_scan;
          return parent_tid < o.parent_tid;
        }
      };

      struct DirectedPair {
        size_t pair_idx = 0;
        const ColumnStatSource* child_src = nullptr;
        const ColumnStatSource* parent_src = nullptr;
      };

      std::map<DirectedKey, std::vector<DirectedPair>> groups;
      for (size_t i = 0; i < n; ++i) {
        if (consumed[i] || pairs[i].null_safe || !pairs[i].fk_cast_safe) {
          continue;
        }
        const ColumnStatSource* l_src = pairs[i].left_src;
        const ColumnStatSource* r_src = pairs[i].right_src;
        if (l_src == nullptr || r_src == nullptr ||
            l_src->scan_instance_id == 0 || r_src->scan_instance_id == 0 ||
            l_src->table_id == 0 || r_src->table_id == 0 ||
            l_src->scan_instance_id == r_src->scan_instance_id) {
          continue;
        }

        groups[DirectedKey{l_src->scan_instance_id, l_src->table_id,
                           r_src->scan_instance_id, r_src->table_id}]
            .push_back(DirectedPair{i, l_src, r_src});
        groups[DirectedKey{r_src->scan_instance_id, r_src->table_id,
                           l_src->scan_instance_id, l_src->table_id}]
            .push_back(DirectedPair{i, r_src, l_src});
      }

      for (const auto& [gkey, gpairs] : groups) {
        const TableCatalogEntry* child_table = get_table(gkey.child_tid);
        if (child_table == nullptr || child_table->foreign_keys.empty()) {
          continue;
        }

        for (const ForeignKeyConstraintDef& fk : child_table->foreign_keys) {
          if (fk.created_commit_ts > snapshot_read_ts ||
              fk.ref_table_id != gkey.parent_tid || fk.col_ids.empty() ||
              fk.col_ids.size() != fk.ref_col_ids.size() ||
              fk.col_ids.size() > gpairs.size()) {
            continue;
          }

          const AppliedFkKey afk{gkey.child_scan, gkey.parent_scan, fk.fk_id};
          if (std::find(applied_fks.begin(), applied_fks.end(), afk) !=
              applied_fks.end()) {
            continue;
          }

          std::vector<size_t> matched_indices;
          matched_indices.reserve(fk.col_ids.size());
          double child_non_null = 1.0;
          const TableStats* parent_tbl_stats = nullptr;
          int64_t parent_live_delta = 0;
          bool all_matched = true;

          for (size_t k = 0; k < fk.col_ids.size(); ++k) {
            const DirectedPair* first_hit = nullptr;
            for (const DirectedPair& dp : gpairs) {
              if (dp.child_src->col_id == fk.col_ids[k] &&
                  dp.parent_src->col_id == fk.ref_col_ids[k]) {
                if (first_hit == nullptr) {
                  first_hit = &dp;
                }
                // Consume every duplicate copy of the exact same FK-PK pair
                // (`b.k = a.id AND b.k = a.id`) so Stage 2 / Stage 3 never
                // square referential selectivity.
                matched_indices.push_back(dp.pair_idx);
              }
            }
            if (first_hit == nullptr) {
              all_matched = false;
              break;
            }

            // PostgreSQL `MATCH SIMPLE`: a child row joins only if every FK
            // column is non-NULL (a column pinned to a non-NULL constant has
            // effective null_frac = 0).
            if (!first_hit->child_src->pinned_constant.has_value() &&
                first_hit->child_src->col_stats != nullptr) {
              child_non_null *=
                  (1.0 - std::clamp(first_hit->child_src->col_stats->null_frac,
                                    0.0, 1.0));
            }
            if (parent_tbl_stats == nullptr &&
                first_hit->parent_src->table_stats != nullptr) {
              parent_tbl_stats = first_hit->parent_src->table_stats.get();
              parent_live_delta = first_hit->parent_src->live_row_delta;
            }
          }

          if (!all_matched) {
            continue;
          }

          // Prefer zero-copy `parent_src->table_stats`; only consult `catalog`
          // if absent on the `ColumnStatSource`.
          LiveTableStatsView fallback_parent_live;
          if (parent_tbl_stats == nullptr) {
            fallback_parent_live = catalog.GetLiveTableStats(gkey.parent_tid);
            if (fallback_parent_live.base != nullptr) {
              parent_tbl_stats = fallback_parent_live.base.get();
              parent_live_delta = fallback_parent_live.live_row_delta;
            }
          }
          if (parent_tbl_stats == nullptr) {
            continue;
          }

          LiveTableStatsView parent_live;
          parent_live.base = std::shared_ptr<const TableStats>(
              std::shared_ptr<void>{}, parent_tbl_stats);
          parent_live.live_row_delta = parent_live_delta;
          const uint64_t parent_eff_rows = parent_live.EffectiveRowCount();

          const double sel_fk =
              (parent_eff_rows == 0)
                  ? 0.0
                  : std::clamp(
                        child_non_null / static_cast<double>(parent_eff_rows),
                        0.0, 1.0);

          const bool better = !best_match.has_value() ||
                              fk.col_ids.size() > best_match->fk_arity ||
                              (fk.col_ids.size() == best_match->fk_arity &&
                               fk.fk_id < best_match->fk_id);
          if (better) {
            best_match = FkCandidateMatch{
                std::move(matched_indices), fk.col_ids.size(), gkey.child_scan,
                gkey.parent_scan,           fk.fk_id,          sel_fk};
          }
        }
      }

      if (!best_match.has_value()) {
        break;
      }

      applied_fks.push_back(AppliedFkKey{
          best_match->child_scan, best_match->parent_scan, best_match->fk_id});
      total_sel *= best_match->selectivity;
      for (size_t idx : best_match->pair_indices) {
        consumed[idx] = true;
      }
      if (total_sel <= 0.0) {
        return 0.0;
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Stage 3: Remaining unconsumed equi-join pairs via standard MCV / NDV model.
  // ---------------------------------------------------------------------------
  for (size_t i = 0; i < n; ++i) {
    if (consumed[i]) {
      continue;
    }
    double pair_sel = EstimateEquiJoinPairSelectivity(
        pairs[i].left_src, pairs[i].right_src, left_rows, right_rows);
    if (pairs[i].null_safe && pairs[i].left_src != nullptr &&
        pairs[i].right_src != nullptr &&
        pairs[i].left_src->col_stats != nullptr &&
        pairs[i].right_src->col_stats != nullptr) {
      const double l_nf =
          std::clamp(pairs[i].left_src->col_stats->null_frac, 0.0, 1.0);
      const double r_nf =
          std::clamp(pairs[i].right_src->col_stats->null_frac, 0.0, 1.0);
      pair_sel = std::clamp(pair_sel + l_nf * r_nf, 0.0, 1.0);
    }
    total_sel *= pair_sel;
  }

  return std::clamp(total_sel, 0.0, 1.0);
}

void ApplyFilterPinnedConstantsPhysical(
    const BoundExpr* predicate, std::vector<ColumnStatSource>* sources) {
  ApplyFilterPinnedConstantsT<PhysicalColLookup>(predicate, sources);
}

void ApplyFilterPinnedConstantsPhysical(
    const PhysicalExpr* predicate, std::vector<ColumnStatSource>* sources) {
  ApplyFilterPinnedConstantsT<PhysicalExprColLookup>(predicate, sources);
}

void ClearPinnedConstantsPhysical(
    std::vector<ColumnStatSource>* sources) noexcept {
  if (sources == nullptr) {
    return;
  }
  for (ColumnStatSource& src : *sources) {
    src.pinned_constant.reset();
    // Clearing nullable outer-join / set-op / recursive boundaries also clears
    // `scan_instance_id` so synthetic NULL-padded or multi-branch rows never
    // invoke base-table extended statistics or backoff.
    src.scan_instance_id = 0;
  }
}

void ApplyFilterPinnedConstantsLogical(const BoundExpr* predicate,
                                       LogicalColumnStatMap* col_sources) {
  ApplyFilterPinnedConstantsT<LogicalColLookup>(predicate, col_sources);
}

void ClearPinnedConstantsLogical(LogicalColumnStatMap* col_sources) noexcept {
  if (col_sources == nullptr) {
    return;
  }
  for (auto& [binding, src] : *col_sources) {
    src.pinned_constant.reset();
    src.scan_instance_id = 0;
  }
}

namespace {

// Shared core for multi-column `GROUP BY` and `DISTINCT` cardinality estimation
// across both logical (`ColumnBinding`) and physical (`col_idx`) plans.
//
// Invariants:
//   1. Columns are partitioned strictly by `(scan_instance_id, table_id)`,
//      skipping `scan_instance_id == 0 || table_id == 0` so self-joins,
//      nullable outer-join sides, and set-op outputs never share base-table
//      `ndistinct` entries.
//   2. Within each scan instance with `>= 2` distinct `col_id`s, greedily
//      covers the largest matching `NdistinctEntry` subset `⊆ remaining`
//      (tie-broken by lowest `ndv` for conservative deduplication, then lowest
//      `stat_id`) before multiplying remaining single-column `ndv`s.
//   3. Caps each scan instance at `table_stats.row_count` and applies smooth
//      Cardenas / Yao occupancy scaling `D * (1 - (1 - 1/D)^child_rows)` when
//      upstream filters reduced `child_rows < total_base_rows`.
double EstimateDistinctFromSources(
    const std::vector<const ColumnStatSource*>& sources,
    size_t unknown_expr_count, double child_rows, bool enable_extended_stats,
    double unknown_col_default_ndv, bool* out_used_extended_ndistinct) {
  if (out_used_extended_ndistinct != nullptr) {
    *out_used_extended_ndistinct = false;
  }

  if (child_rows <= 0.0 || !std::isfinite(child_rows)) {
    return 0.0;
  }

  constexpr double kMaxRawNdv = 1e18;

  struct ScanGroupKey {
    uint64_t scan_instance_id = 0;
    uint32_t table_id = 0;

    bool operator<(const ScanGroupKey& o) const noexcept {
      if (scan_instance_id != o.scan_instance_id) {
        return scan_instance_id < o.scan_instance_id;
      }
      return table_id < o.table_id;
    }
  };

  std::map<ScanGroupKey, std::map<uint32_t, const ColumnStatSource*>>
      scan_groups;
  double extra_ndv = 1.0;

  for (const ColumnStatSource* src : sources) {
    if (src == nullptr || src->col_stats == nullptr) {
      extra_ndv = std::min(kMaxRawNdv, extra_ndv * unknown_col_default_ndv);
      continue;
    }

    if (src->scan_instance_id != 0 && src->table_id != 0) {
      scan_groups[ScanGroupKey{src->scan_instance_id, src->table_id}]
          .try_emplace(src->col_id, src);
    } else {
      const double ndv =
          static_cast<double>(std::max<uint64_t>(1, src->col_stats->ndv));
      extra_ndv = std::min(kMaxRawNdv, extra_ndv * ndv);
    }
  }

  for (size_t i = 0; i < unknown_expr_count; ++i) {
    extra_ndv = std::min(kMaxRawNdv, extra_ndv * unknown_col_default_ndv);
  }

  double total_raw_ndv = 1.0;
  double total_base_rows = 1.0;
  bool has_base_rows = false;

  for (const auto& [_, col_map] : scan_groups) {
    std::vector<uint32_t> remaining;
    remaining.reserve(col_map.size());
    const TableStats* tbl_stats = nullptr;

    for (const auto& [cid, src] : col_map) {
      remaining.push_back(cid);
      if (tbl_stats == nullptr && src != nullptr &&
          src->table_stats != nullptr) {
        tbl_stats = src->table_stats.get();
      }
    }

    double group_ndv = 1.0;

    // Greedily cover the largest multi-column `NdistinctEntry` subset of
    // `remaining` until no entry covers `>= 2` uncovered columns.
    if (enable_extended_stats && remaining.size() >= 2 &&
        tbl_stats != nullptr && !tbl_stats->extended_stats.empty()) {
      while (remaining.size() >= 2) {
        const NdistinctEntry* best_entry = nullptr;
        uint32_t best_stat_id = std::numeric_limits<uint32_t>::max();

        for (const ExtendedStatData& ext : tbl_stats->extended_stats) {
          for (const NdistinctEntry& entry : ext.ndistinct) {
            if (entry.col_ids.size() < 2 ||
                entry.col_ids.size() > remaining.size()) {
              continue;
            }
            const bool is_subset =
                std::includes(remaining.begin(), remaining.end(),
                              entry.col_ids.begin(), entry.col_ids.end());
            if (!is_subset) {
              continue;
            }
            if (best_entry == nullptr ||
                entry.col_ids.size() > best_entry->col_ids.size() ||
                (entry.col_ids.size() == best_entry->col_ids.size() &&
                 (entry.ndv < best_entry->ndv ||
                  (entry.ndv == best_entry->ndv &&
                   ext.stat_id < best_stat_id)))) {
              best_entry = &entry;
              best_stat_id = ext.stat_id;
            }
          }
        }

        if (best_entry == nullptr) {
          break;
        }

        const double ndv =
            static_cast<double>(std::max<uint64_t>(1, best_entry->ndv));
        group_ndv = std::min(kMaxRawNdv, group_ndv * ndv);

        if (out_used_extended_ndistinct != nullptr) {
          *out_used_extended_ndistinct = true;
        }

        // Remove covered columns from `remaining` (both vectors are sorted).
        std::vector<uint32_t> next_remaining;
        next_remaining.reserve(remaining.size() - best_entry->col_ids.size());
        std::set_difference(
            remaining.begin(), remaining.end(), best_entry->col_ids.begin(),
            best_entry->col_ids.end(), std::back_inserter(next_remaining));
        remaining = std::move(next_remaining);
      }
    }

    // Multiply any remaining uncovered single columns in this scan instance.
    for (uint32_t cid : remaining) {
      const ColumnStatSource* src = col_map.at(cid);
      const double ndv =
          (src != nullptr && src->col_stats != nullptr)
              ? static_cast<double>(std::max<uint64_t>(1, src->col_stats->ndv))
              : unknown_col_default_ndv;
      group_ndv = std::min(kMaxRawNdv, group_ndv * ndv);
    }

    // Cap per-scan-instance distinct count at base table cardinality.
    if (tbl_stats != nullptr && tbl_stats->row_count > 0) {
      const double base_rows = static_cast<double>(tbl_stats->row_count);
      group_ndv = std::min(group_ndv, base_rows);
      total_base_rows = std::min(kMaxRawNdv, total_base_rows * base_rows);
      has_base_rows = true;
    }

    total_raw_ndv = std::min(kMaxRawNdv, total_raw_ndv * group_ndv);
  }

  total_raw_ndv = std::min(kMaxRawNdv, total_raw_ndv * extra_ndv);

  // Smooth Cardenas / Yao occupancy scaling when upstream filters reduced
  // `child_rows` strictly below the base-table domain cardinality.
  const double cap = std::min(child_rows, total_raw_ndv);
  if (has_base_rows && total_raw_ndv > 1.0 && child_rows < total_base_rows) {
    if (cap <= 1.0) {
      return std::max(0.0, cap);
    }
    const double exponent = child_rows * std::log1p(-1.0 / total_raw_ndv);
    const double scaled = total_raw_ndv * (-std::expm1(exponent));
    if (std::isfinite(scaled)) {
      return std::clamp(scaled, 1.0, cap);
    }
  }

  return std::max(0.0, cap);
}

}  // namespace

double EstimateMultiColDistinctRowsLogical(
    const std::vector<const BoundExpr*>& exprs,
    const LogicalColumnStatMap& col_sources, double child_rows,
    bool enable_extended_stats, double unknown_col_default_ndv) {
  if (exprs.empty()) {
    return 1.0;
  }

  std::vector<const ColumnStatSource*> sources;
  sources.reserve(exprs.size());
  ankerl::unordered_dense::set<ColumnBinding> seen_bindings;
  size_t unknown_count = 0;

  for (const BoundExpr* expr : exprs) {
    const auto* ref = UnwrapCastColumnRef(expr);
    if (ref != nullptr && ref->binding.IsValid()) {
      if (!seen_bindings.insert(ref->binding).second) {
        continue;
      }
      if (const auto it = col_sources.find(ref->binding);
          it != col_sources.end() && it->second.col_stats != nullptr) {
        sources.push_back(&it->second);
        continue;
      }
    }
    ++unknown_count;
  }

  return EstimateDistinctFromSources(sources, unknown_count, child_rows,
                                     enable_extended_stats,
                                     unknown_col_default_ndv, nullptr);
}

namespace {

template <typename ExprT>
double EstimateMultiColDistinctRowsPhysicalT(
    const std::vector<const ExprT*>& exprs,
    const std::vector<ColumnStatSource>& col_sources, double child_rows,
    bool enable_extended_stats, double unknown_col_default_ndv) {
  if (exprs.empty()) {
    return 1.0;
  }

  std::vector<const ColumnStatSource*> sources;
  sources.reserve(exprs.size());
  ankerl::unordered_dense::set<uint32_t> seen_slots;
  size_t unknown_count = 0;

  for (const ExprT* expr : exprs) {
    const auto* ref = UnwrapCastColumnRefT<ExprT>(expr);
    if (ref != nullptr && ref->col_idx < col_sources.size()) {
      if (!seen_slots.insert(ref->col_idx).second) {
        continue;
      }
      if (col_sources[ref->col_idx].col_stats != nullptr) {
        sources.push_back(&col_sources[ref->col_idx]);
        continue;
      }
    }
    ++unknown_count;
  }

  return EstimateDistinctFromSources(sources, unknown_count, child_rows,
                                     enable_extended_stats,
                                     unknown_col_default_ndv, nullptr);
}

}  // namespace

double EstimateMultiColDistinctRowsPhysical(
    const std::vector<const BoundExpr*>& exprs,
    const std::vector<ColumnStatSource>& col_sources, double child_rows,
    bool enable_extended_stats, double unknown_col_default_ndv) {
  return EstimateMultiColDistinctRowsPhysicalT<BoundExpr>(
      exprs, col_sources, child_rows, enable_extended_stats,
      unknown_col_default_ndv);
}

double EstimateMultiColDistinctRowsPhysical(
    const std::vector<const PhysicalExpr*>& exprs,
    const std::vector<ColumnStatSource>& col_sources, double child_rows,
    bool enable_extended_stats, double unknown_col_default_ndv) {
  return EstimateMultiColDistinctRowsPhysicalT<PhysicalExpr>(
      exprs, col_sources, child_rows, enable_extended_stats,
      unknown_col_default_ndv);
}

std::optional<double> EstimateDistinctNodeRowsLogical(
    const std::vector<ColumnBinding>& bindings,
    const LogicalColumnStatMap& col_sources, double child_rows,
    bool enable_extended_stats) {
  if (!enable_extended_stats || bindings.empty() || child_rows <= 0.0) {
    return std::nullopt;
  }

  std::vector<const ColumnStatSource*> sources;
  sources.reserve(bindings.size());
  ankerl::unordered_dense::set<ColumnBinding> seen;

  for (const ColumnBinding& b : bindings) {
    if (!seen.insert(b).second) {
      continue;
    }
    const auto it = col_sources.find(b);
    if (it == col_sources.end() || it->second.col_stats == nullptr) {
      return std::nullopt;
    }
    sources.push_back(&it->second);
  }

  bool used_extended = false;
  const double est = EstimateDistinctFromSources(
      sources, /*unknown_expr_count=*/0, child_rows,
      /*enable_extended_stats=*/true, /*unknown_col_default_ndv=*/10.0,
      &used_extended);
  if (!used_extended) {
    return std::nullopt;
  }
  return (child_rows >= 1.0) ? std::max(1.0, est) : est;
}

std::optional<double> EstimateDistinctNodeRowsPhysical(
    const std::vector<ColumnStatSource>& col_sources, double child_rows,
    bool enable_extended_stats) {
  if (!enable_extended_stats || col_sources.empty() || child_rows <= 0.0) {
    return std::nullopt;
  }

  std::vector<const ColumnStatSource*> sources;
  sources.reserve(col_sources.size());

  for (const ColumnStatSource& src : col_sources) {
    if (src.col_stats == nullptr) {
      return std::nullopt;
    }
    sources.push_back(&src);
  }

  bool used_extended = false;
  const double est = EstimateDistinctFromSources(
      sources, /*unknown_expr_count=*/0, child_rows,
      /*enable_extended_stats=*/true, /*unknown_col_default_ndv=*/10.0,
      &used_extended);
  if (!used_extended) {
    return std::nullopt;
  }
  return (child_rows >= 1.0) ? std::max(1.0, est) : est;
}

namespace {

// Unwraps lossless integer widening (`INT4 -> INT8`), identity, or `SQL_NULL`
// casts inserted by `BindGenerateSeries` / `BindUnnest` before inspecting a
// constant literal.
template <typename ExprT>
const ExprT* UnwrapLosslessTableFuncArgCastT(const ExprT* expr) noexcept {
  using ET = ExprTraits<ExprT>;
  while (expr != nullptr && expr->kind == ET::Kind::CAST) {
    const auto& cast = static_cast<const typename ET::Cast&>(*expr);
    if (cast.arg == nullptr) {
      return expr;
    }
    const TypeId from_id = cast.arg->return_type.id;
    const TypeId to_id = cast.return_type.id;
    const bool same_type = (cast.arg->return_type == cast.return_type);
    const bool int_widen = (from_id == TypeId::INT4 && to_id == TypeId::INT8);
    const bool null_cast = (from_id == TypeId::SQL_NULL);
    if (same_type || int_widen || null_cast) {
      expr = cast.arg.get();
      continue;
    }
    break;
  }
  return expr;
}

struct ConstIntArg {
  bool is_const = false;
  bool is_null = false;
  int64_t value = 0;
};

template <typename ExprT>
ConstIntArg ExtractConstIntArgT(const ExprT* expr) noexcept {
  using ET = ExprTraits<ExprT>;
  const ExprT* unwrapped = UnwrapLosslessTableFuncArgCastT<ExprT>(expr);
  if (unwrapped == nullptr || unwrapped->kind != ET::Kind::CONSTANT) {
    return {};
  }
  const Value& v = static_cast<const typename ET::Constant&>(*unwrapped).value;
  if (v.IsNull()) {
    return ConstIntArg{/*is_const=*/true, /*is_null=*/true, 0};
  }
  if (v.Type().id == TypeId::INT4) {
    return ConstIntArg{/*is_const=*/true, /*is_null=*/false,
                       static_cast<int64_t>(v.GetInt4())};
  }
  if (v.Type().id == TypeId::INT8) {
    return ConstIntArg{/*is_const=*/true, /*is_null=*/false, v.GetInt8()};
  }
  return {};
}

// Estimates the non-NULL serialized byte width of a constant `Value` (matching
// `stats_analyzer.cpp` `avg_width` conventions, including nested `ARRAY` and
// `STRUCT` payloads).
int32_t EstimateConstValueWidth(const Value& v) noexcept {
  if (v.IsNull()) {
    return 0;
  }
  constexpr uint64_t kMaxNestedWidth = 1ULL << 20;
  switch (v.Type().id) {
    case TypeId::TEXT:
      return static_cast<int32_t>(
          std::min<size_t>(v.GetText().size(), 1u << 20));
    case TypeId::BYTEA:
      return static_cast<int32_t>(
          std::min<size_t>(v.GetBytea().size(), 1u << 20));
    case TypeId::JSONB:
      return static_cast<int32_t>(
          std::min<size_t>(v.GetJsonb().size(), 1u << 20));
    case TypeId::JSONPATH:
      return static_cast<int32_t>(
          std::min<size_t>(v.GetJsonpath().size(), 1u << 20));
    case TypeId::VECTOR:
      return static_cast<int32_t>(
          std::min<size_t>(v.GetVectorBytes().size(), 1u << 20));
    case TypeId::GEOMETRY:
      return static_cast<int32_t>(
          std::min<size_t>(v.GetGeometryBytes().size(), 1u << 20));
    case TypeId::ARRAY: {
      uint64_t sum = 4;
      for (const Value& elem : v.GetArray()) {
        sum += static_cast<uint64_t>(EstimateConstValueWidth(elem)) + 1u;
        if (sum >= kMaxNestedWidth) {
          return static_cast<int32_t>(kMaxNestedWidth);
        }
      }
      return static_cast<int32_t>(sum);
    }
    case TypeId::STRUCT: {
      uint64_t sum = 4;
      for (const Value& field : v.GetStruct()) {
        sum += static_cast<uint64_t>(EstimateConstValueWidth(field)) + 1u;
        if (sum >= kMaxNestedWidth) {
          return static_cast<int32_t>(kMaxNestedWidth);
        }
      }
      return static_cast<int32_t>(sum);
    }
    default:
      return CostModel::DefaultTypeWidthBytes(v.Type());
  }
}

bool IsSortableScalarType(TypeId id) noexcept {
  switch (id) {
    case TypeId::BOOLEAN:
    case TypeId::INT4:
    case TypeId::INT8:
    case TypeId::FLOAT8:
    case TypeId::NUMERIC:
    case TypeId::TEXT:
    case TypeId::BYTEA:
    case TypeId::DATE:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
    case TypeId::UUID:
      return true;
    case TypeId::INTERVAL:
    case TypeId::JSONB:
    case TypeId::JSONPATH:
    case TypeId::VECTOR:
    case TypeId::GEOMETRY:
    case TypeId::ARRAY:
    case TypeId::STRUCT:
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return false;
  }
  return false;
}

// Populates `TableFuncEstimate` statistics for a constant array element list
// (used for both folded `TypeId::ARRAY` constants and constant `__make_array`).
void PopulateUnnestConstElementsStats(const std::vector<Value>& elems,
                                      const std::vector<ColumnSchema>& schema,
                                      TableFuncEstimate* out) {
  const size_t n = elems.size();
  out->estimated_rows = static_cast<double>(n);
  out->known_empty = (n == 0);
  out->max_one_row = (n <= 1);

  size_t null_count = 0;
  uint64_t total_width = 0;
  ankerl::unordered_dense::set<std::string> distinct_keys;
  distinct_keys.reserve(n);
  const Value* min_v = nullptr;
  const Value* max_v = nullptr;

  const LogicalType col_type =
      schema.empty() ? LogicalType{TypeId::INVALID} : schema[0].type;
  const bool sortable = IsSortableScalarType(col_type.id);

  for (const Value& elem : elems) {
    if (elem.IsNull()) {
      ++null_count;
      continue;
    }
    total_width +=
        static_cast<uint64_t>(std::max(1, EstimateConstValueWidth(elem)));
    // Use canonical MemComparable encoding for sortable scalar types so
    // deduplication is O(M) and treats IEEE `NaN == NaN` consistently with
    // `Distinct` / `HashAgg` / `CompareCanonicalAsc`.
    if (IsSortableScalarType(elem.Type().id)) {
      distinct_keys.insert(EncodeCanonicalAsc(elem));
    } else {
      distinct_keys.insert(elem.ToPgText());
    }
    if (sortable && elem.Type() == col_type) {
      if (min_v == nullptr || CompareCanonicalAsc(elem, *min_v) < 0) {
        min_v = &elem;
      }
      if (max_v == nullptr || CompareCanonicalAsc(elem, *max_v) > 0) {
        max_v = &elem;
      }
    }
  }

  out->col0_non_null = (null_count == 0);
  out->col0_unique = (n > 0 && null_count == 0 && distinct_keys.size() == n);

  if (!schema.empty()) {
    ColumnStatSource src;
    src.col_type = col_type;
    if (n > 0) {
      const size_t non_null_count = n - null_count;
      ColumnStats cs;
      cs.col_id = 0;
      cs.null_frac = static_cast<double>(null_count) / static_cast<double>(n);
      cs.ndv = static_cast<uint64_t>(distinct_keys.size());
      if (min_v != nullptr) {
        cs.min_val = *min_v;
      }
      if (max_v != nullptr) {
        cs.max_val = *max_v;
      }
      cs.avg_width =
          (non_null_count > 0)
              ? static_cast<int32_t>(std::clamp<uint64_t>(
                    (total_width + non_null_count / 2) / non_null_count, 1u,
                    1u << 20))
              : CostModel::DefaultTypeWidthBytes(col_type);
      auto ts = std::make_shared<TableStats>();
      ts->row_count = static_cast<uint64_t>(n);
      ts->column_stats.push_back(std::move(cs));
      ts->BuildEncodedCaches();
      const ColumnStats* cs_ptr = &ts->column_stats[0];
      src.col_stats = std::shared_ptr<const ColumnStats>(ts, cs_ptr);
      src.table_stats = std::move(ts);
    }
    out->col_sources[0] = std::move(src);
  }
}

// Clamps a row estimate safely into `[0, cap]` (or `[1, cap]` when `cap >= 1`),
// guaranteeing `lo <= hi` so `std::clamp` can NEVER exhibit undefined behavior
// when an upstream filter reduces a branch below `1.0` rows.
double SafeClampRows(double est, double cap) noexcept {
  if (cap <= 0.0) {
    return 0.0;
  }
  if (cap < 1.0) {
    return std::clamp(est, 0.0, cap);
  }
  return std::clamp(est, 1.0, cap);
}

template <typename ExprT>
TableFuncEstimate EstimateTableFuncPropertiesT(
    const TableFunction* func, const std::vector<std::unique_ptr<ExprT>>& args,
    const std::vector<ColumnSchema>& schema) {
  using ET = ExprTraits<ExprT>;
  TableFuncEstimate out;
  out.col_sources.resize(schema.size());
  for (size_t i = 0; i < schema.size(); ++i) {
    out.col_sources[i].col_type = schema[i].type;
  }

  if (func == nullptr) {
    return out;
  }

  if (func->name == "generate_series") {
    // Default calibrated row count for dynamic `generate_series` arguments
    // (matching PostgreSQL's 1000-row SRF estimate).
    out.estimated_rows = 1000.0;

    if (args.size() < 2 || args.size() > 3) {
      return out;
    }

    const ConstIntArg start_arg = ExtractConstIntArgT<ExprT>(args[0].get());
    const ConstIntArg stop_arg = ExtractConstIntArgT<ExprT>(args[1].get());
    const ConstIntArg step_arg =
        (args.size() >= 3)
            ? ExtractConstIntArgT<ExprT>(args[2].get())
            : ConstIntArg{/*is_const=*/true, /*is_null=*/false, 1};

    // Preserve runtime errors in any sibling argument before marking empty,
    // unwrapping lossless `INT4 -> INT8` / `SQL_NULL` casts inserted by
    // `BindGenerateSeries` so unfolded `generate_series(1, NULL)` still prunes.
    const bool any_arg_fault =
        std::any_of(args.begin(), args.end(), [](const auto& a) {
          return MayRaiseRuntimeError(
              UnwrapLosslessTableFuncArgCastT<ExprT>(a.get()));
        });

    if ((start_arg.is_const && start_arg.is_null) ||
        (stop_arg.is_const && stop_arg.is_null) ||
        (step_arg.is_const && step_arg.is_null)) {
      if (!any_arg_fault) {
        out.estimated_rows = 0.0;
        out.known_empty = true;
        out.max_one_row = true;
      }
      return out;
    }

    if (!start_arg.is_const || !stop_arg.is_const || !step_arg.is_const) {
      return out;
    }

    // `step == 0` raises a runtime error (`22023` / `22003`): NEVER mark
    // `known_empty = true` so empty-input pruning cannot swallow the error.
    if (step_arg.value == 0) {
      out.estimated_rows = 1.0;
      out.known_empty = false;
      out.max_one_row = false;
      return out;
    }

    if ((step_arg.value > 0 && start_arg.value > stop_arg.value) ||
        (step_arg.value < 0 && start_arg.value < stop_arg.value)) {
      out.estimated_rows = 0.0;
      out.known_empty = true;
      out.max_one_row = true;
      return out;
    }

    // Compute exact row count and endpoints in 128-bit arithmetic to avoid
    // signed 64-bit overflow on `[INT64_MIN, INT64_MAX]`.
    const __int128 s128 = static_cast<__int128>(start_arg.value);
    const __int128 e128 = static_cast<__int128>(stop_arg.value);
    const __int128 st128 = static_cast<__int128>(step_arg.value);
    const __int128 diff = (st128 > 0) ? (e128 - s128) : (s128 - e128);
    const __int128 abs_step = (st128 > 0) ? st128 : -st128;
    const __int128 cnt = diff / abs_step + 1;
    const __int128 last = s128 + (cnt - 1) * st128;
    const int64_t min_i64 = static_cast<int64_t>(std::min(s128, last));
    const int64_t max_i64 = static_cast<int64_t>(std::max(s128, last));

    out.estimated_rows = static_cast<double>(cnt);
    out.known_empty = false;
    out.max_one_row = (cnt <= 1);
    out.col0_non_null = true;
    out.col0_unique = true;

    if (!schema.empty()) {
      const LogicalType col_type = schema[0].type;
      const uint64_t ucnt =
          (cnt > static_cast<__int128>(std::numeric_limits<uint64_t>::max()))
              ? std::numeric_limits<uint64_t>::max()
              : static_cast<uint64_t>(cnt);
      ColumnStats cs;
      cs.col_id = 0;
      cs.null_frac = 0.0;
      cs.ndv = ucnt;
      if (col_type.id == TypeId::INT4) {
        cs.min_val = Value::MakeInt4(static_cast<int32_t>(min_i64));
        cs.max_val = Value::MakeInt4(static_cast<int32_t>(max_i64));
        cs.avg_width = 4;
      } else {
        cs.min_val = Value::MakeInt8(min_i64);
        cs.max_val = Value::MakeInt8(max_i64);
        cs.avg_width = 8;
      }
      auto ts = std::make_shared<TableStats>();
      ts->row_count = ucnt;
      ts->column_stats.push_back(std::move(cs));
      ts->BuildEncodedCaches();
      const ColumnStats* cs_ptr = &ts->column_stats[0];
      out.col_sources[0].col_type = col_type;
      out.col_sources[0].col_stats =
          std::shared_ptr<const ColumnStats>(ts, cs_ptr);
      out.col_sources[0].table_stats = std::move(ts);
    }
    return out;
  }

  if (func->name == "unnest") {
    out.estimated_rows = 10.0;
    if (args.empty() || args[0] == nullptr) {
      return out;
    }

    const ExprT* unwrapped =
        UnwrapLosslessTableFuncArgCastT<ExprT>(args[0].get());
    if (unwrapped == nullptr) {
      return out;
    }

    if (unwrapped->kind == ET::Kind::CONSTANT) {
      const Value& v =
          static_cast<const typename ET::Constant&>(*unwrapped).value;
      if (v.IsNull()) {
        out.estimated_rows = 0.0;
        out.known_empty = true;
        out.max_one_row = true;
        return out;
      }
      if (v.Type().id == TypeId::ARRAY) {
        PopulateUnnestConstElementsStats(v.GetArray(), schema, &out);
      }
      return out;
    }

    // Handle unfolded `ARRAY[e1, e2, ...]` (`ScalarFuncExpr` with
    // `func->name == "__make_array"`). Check `MayRaiseRuntimeError` per
    // element (never on `__make_array` itself, which is conservatively marked
    // potentially faulting) so fault-bearing elements like `1 / 0` are never
    // pruned away.
    if (unwrapped->kind == ET::Kind::SCALAR_FUNC) {
      const auto& sf = static_cast<const typename ET::ScalarFunc&>(*unwrapped);
      if (sf.func != nullptr && sf.func->name == "__make_array") {
        const size_t n = sf.args.size();
        const bool any_elem_fault = std::any_of(
            sf.args.begin(), sf.args.end(),
            [](const auto& a) { return MayRaiseRuntimeError(a.get()); });

        if (!any_elem_fault) {
          bool all_const = true;
          std::vector<Value> elems;
          elems.reserve(n);
          for (const auto& a : sf.args) {
            const ExprT* ea = UnwrapLosslessTableFuncArgCastT<ExprT>(a.get());
            if (ea == nullptr || ea->kind != ET::Kind::CONSTANT) {
              all_const = false;
              break;
            }
            elems.push_back(
                static_cast<const typename ET::Constant&>(*ea).value);
          }
          if (all_const) {
            PopulateUnnestConstElementsStats(elems, schema, &out);
            return out;
          }
        }

        out.estimated_rows = static_cast<double>(n);
        out.known_empty = (n == 0) && !any_elem_fault;
        out.max_one_row = (n <= 1);
      }
    }
    return out;
  }

  return out;
}

}  // namespace

TableFuncEstimate EstimateTableFuncProperties(
    const TableFunction* func,
    const std::vector<std::unique_ptr<BoundExpr>>& args,
    const std::vector<ColumnSchema>& schema) {
  return EstimateTableFuncPropertiesT<BoundExpr>(func, args, schema);
}

TableFuncEstimate EstimateTableFuncProperties(
    const TableFunction* func,
    const std::vector<std::unique_ptr<PhysicalExpr>>& args,
    const std::vector<ColumnSchema>& schema) {
  return EstimateTableFuncPropertiesT<PhysicalExpr>(func, args, schema);
}

double EstimateSetOpRows(SetOpKind op, double left_rows, double right_rows,
                         const std::vector<const ColumnStatSource*>& left_srcs,
                         const std::vector<const ColumnStatSource*>& right_srcs,
                         bool enable_extended_stats) {
  const double l = std::max(0.0, left_rows);
  const double r = std::max(0.0, right_rows);
  const bool is_intersect =
      (op == ast::SetOpKind::INTERSECT || op == ast::SetOpKind::INTERSECT_ALL);
  const bool is_dedup =
      (op == ast::SetOpKind::INTERSECT || op == ast::SetOpKind::EXCEPT);

  // Short-circuit provably empty branches first.
  if (l <= 0.0) {
    return 0.0;
  }
  if (is_intersect && r <= 0.0) {
    return 0.0;
  }

  auto try_estimate_distinct =
      [&](const std::vector<const ColumnStatSource*>& srcs,
          double rows) -> std::optional<double> {
    if (srcs.empty() || rows <= 0.0) {
      return std::nullopt;
    }
    for (const ColumnStatSource* src : srcs) {
      if (src == nullptr || src->col_stats == nullptr) {
        return std::nullopt;
      }
    }
    return EstimateDistinctFromSources(
        srcs, /*unknown_expr_count=*/0, rows, enable_extended_stats,
        /*unknown_col_default_ndv=*/10.0, nullptr);
  };

  const std::optional<double> d_left_opt = try_estimate_distinct(left_srcs, l);
  if (!is_intersect && r <= 0.0) {
    return (is_dedup && d_left_opt.has_value())
               ? SafeClampRows(*d_left_opt, std::min(l, *d_left_opt))
               : l;
  }

  const std::optional<double> d_right_opt =
      try_estimate_distinct(right_srcs, r);

  if (d_left_opt.has_value() && d_right_opt.has_value() && *d_left_opt > 0.0 &&
      *d_right_opt > 0.0) {
    const double d_left = *d_left_opt;
    const double d_right = *d_right_opt;
    const double overlap_ratio = std::clamp(
        std::min(d_left, d_right) / std::max(d_left, d_right), 0.0, 1.0);

    switch (op) {
      case ast::SetOpKind::INTERSECT: {
        const double cap = std::min({l, r, d_left, d_right});
        const double est = std::min(d_left, d_right) * std::sqrt(overlap_ratio);
        return SafeClampRows(est, cap);
      }
      case ast::SetOpKind::INTERSECT_ALL: {
        const double cap = std::min(l, r);
        const double est =
            cap * std::clamp(std::sqrt(overlap_ratio), 0.05, 1.0);
        return SafeClampRows(est, cap);
      }
      case ast::SetOpKind::EXCEPT: {
        const double elim_frac =
            std::clamp(d_right / std::max(d_left, d_right), 0.0, 0.9);
        const double cap = std::min(l, d_left);
        const double est = d_left * (1.0 - elim_frac);
        return SafeClampRows(est, cap);
      }
      case ast::SetOpKind::EXCEPT_ALL: {
        const double elim_frac = std::clamp(r / std::max(1.0, l + r), 0.0, 0.9);
        const double est = l * (1.0 - elim_frac);
        return SafeClampRows(est, l);
      }
      case ast::SetOpKind::UNION:
      case ast::SetOpKind::UNION_ALL:
      case ast::SetOpKind::NONE:
        break;
    }
  }

  // Fallback when column statistics are unavailable on either branch.
  const double cap = is_intersect ? std::min(l, r) : l;
  const double raw = is_intersect ? (std::min(l, r) * 0.5) : (l * 0.5);
  return SafeClampRows(raw, cap);
}

}  // namespace rocksql::optimizer_detail
