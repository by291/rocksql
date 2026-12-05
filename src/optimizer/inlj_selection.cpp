// =============================================================================
// optimizer/inlj_selection.cpp — Index Nested Loop Join Candidate Selection
// =============================================================================
//
// Implements INLJ inner-subtree snapshotting, correlated-predicate extraction,
// CBO comparison against the baseline join plan (`TrySelectInljForJoin`), and
// the DPhyp INLJ cost probe (`optimizer_detail::EstimateBestInljJoinCost`).
// =============================================================================

#include "optimizer/index_selection_internal.hpp"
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
#include "function/scalar_function.hpp"
#include "optimizer/cost_model.hpp"
#include "optimizer/logical_properties.hpp"
#include "optimizer/selectivity_estimator.hpp"

namespace rocksql {
namespace index_selection_detail {

namespace {

using optimizer_detail::AreColumnsCoveredBySecondaryIndex;
using optimizer_detail::FlipComparisonOp;
using optimizer_detail::IsHiddenRowIdColumn;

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
        *inner.table, spec, catalog, SelectivityConfigFrom(ctx));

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
                                 SelectivityConfigFrom(ctx));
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
      has_equi, ctx.config, has_null_safe_equi, &join_ctx,
      SelectivityConfigFrom(ctx));
}

}  // namespace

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


std::unique_ptr<LogicalPlanNode> TrySelectInljForJoin(
    LogicalJoin& join_owner, const std::optional<InljInnerSnapshot>& left_snap,
    const std::optional<InljInnerSnapshot>& right_snap,
    const std::unordered_set<ColumnBinding>* parent_needed_bindings,
    bool preserve_all_columns, bool is_semi_anti_mark,
    const OptimizerContext& ctx) {
  const JoinType jt = join_owner.join_type;
  const bool skip_inlj_for_merge =
      join_owner.order_hint == LogicalJoin::JoinOrderHint::PREFER_MERGE;
  if (skip_inlj_for_merge ||
      (!right_snap.has_value() && !left_snap.has_value())) {
    return nullptr;
  }

  CostEstimate left_eff_est{};
  CostEstimate right_eff_est{};
  const CostEstimate baseline_est = EstimateJoinBaselineForInlj(
      join_owner, ctx, &left_eff_est, &right_eff_est);
  double effective_baseline_cost = baseline_est.cost;
  if (join_owner.order_hint ==
      LogicalJoin::JoinOrderHint::PREFER_HASH_WITH_RF) {
    effective_baseline_cost =
        std::max(0.0, baseline_est.cost - join_owner.order_hint_credit);
  } else if (join_owner.order_hint ==
             LogicalJoin::JoinOrderHint::PREFER_INLJ) {
    effective_baseline_cost =
        baseline_est.cost + std::max(0.0, join_owner.order_hint_credit);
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
      join_owner.order_hint == LogicalJoin::JoinOrderHint::PREFER_INLJ;
  if (right_snap.has_value() && (!prefer_inlj || jt != JoinType::RIGHT)) {
    const std::unordered_set<ColumnBinding> outer_bindings(
        join_owner.children[0]->bindings.begin(),
        join_owner.children[0]->bindings.end());
    const std::set<uint32_t> needed_inner_cols =
        extract_parent_inner_cols(*right_snap,
                                  preserve_all_columns && !is_semi_anti_mark,
                                  is_semi_anti_mark);
    auto cand = BuildBestInljCandidate(
        jt, /*output_outer_first=*/true, left_eff_est, outer_bindings,
        *right_snap, join_owner.condition.get(), needed_inner_cols, ctx,
        baseline_est.rows);
    if (cand.has_value() && cand->estimated_cost < effective_baseline_cost) {
      best_inlj = std::move(cand);
      best_uses_left_as_outer = true;
    }
  }

  if (left_snap.has_value() && (!prefer_inlj || jt == JoinType::RIGHT)) {
    const JoinType flipped_jt =
        (jt == JoinType::RIGHT) ? JoinType::LEFT : jt;
    const std::unordered_set<ColumnBinding> outer_bindings(
        join_owner.children[1]->bindings.begin(),
        join_owner.children[1]->bindings.end());
    const std::set<uint32_t> needed_inner_cols =
        extract_parent_inner_cols(*left_snap, preserve_all_columns,
                                  /*zero_for_semi_anti=*/false);
    auto cand = BuildBestInljCandidate(
        flipped_jt, /*output_outer_first=*/false, right_eff_est, outer_bindings,
        *left_snap, join_owner.condition.get(), needed_inner_cols, ctx,
        baseline_est.rows);
    if (cand.has_value() && cand->estimated_cost < effective_baseline_cost &&
        (!best_inlj.has_value() ||
         cand->estimated_cost < best_inlj->estimated_cost)) {
      best_inlj = std::move(cand);
      best_uses_left_as_outer = false;
    }
  }

  if (!best_inlj.has_value()) {
    return nullptr;
  }

  const InljInnerSnapshot& snap =
      best_uses_left_as_outer ? *right_snap : *left_snap;
  auto outer_node =
      std::move(join_owner.children[best_uses_left_as_outer ? 0 : 1]);
  auto inner_scan = std::make_unique<LogicalIndexScan>(
      snap.table, std::move(best_inlj->inner_spec), snap.projected_col_indices,
      snap.schema, snap.table_index);
  return std::make_unique<LogicalIndexNestedLoopJoin>(
      best_inlj->effective_join_type, best_inlj->output_outer_first,
      std::move(best_inlj->inner_residual_filter),
      std::move(best_inlj->residual_condition), std::move(outer_node),
      std::move(inner_scan));
}

std::optional<double> EstimateBestInljJoinCostImpl(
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


}  // namespace index_selection_detail

namespace optimizer_detail {

std::optional<double> EstimateBestInljJoinCost(
    JoinType join_type, const CostEstimate& outer_est,
    const std::unordered_set<ColumnBinding>& outer_bindings,
    const LogicalPlanNode& inner_node, const BoundExpr* join_condition,
    double estimated_out_rows, const OptimizerContext& ctx) {
  return index_selection_detail::EstimateBestInljJoinCostImpl(
      join_type, outer_est, outer_bindings, inner_node, join_condition,
      estimated_out_rows, ctx);
}

}  // namespace optimizer_detail

}  // namespace rocksql
