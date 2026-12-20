// =============================================================================
// optimizer/optimizer.cpp — 4-Stage Logical Optimizer & Dirty-Flag Rewrite Loop
// =============================================================================
//
// Orchestrates RockSQL's 4-stage context-aware logical optimizer pipeline
// (`Optimizer::Optimize`) with zero-allocation structural feature gating
// (`CollectPlanFeatures`) and pass-level dirty-flag convergence:
//
//   Stage 1 — Pre-Rewrite Normalization & Decorrelation (Single Pass):
//     1a. `constant_folding`       (`constant_folding.cpp`)
//         Bottom-up constant evaluation, 3VL simplification, and `WHERE FALSE`
//         pruning prior to subquery unnesting.
//     1b. `subquery_decorrelation` (`subquery_decorrelate.cpp`)
//         Gated on `has_subquery_expr || has_dependent_join`. Runs
//         Neumann-Kemper general subquery and `LATERAL` unnesting.
//
//   Stage 2 — Bounded Dirty-Flag Fixed-Point Rewrite Group:
//     Iterates `RunStage2RewriteIteration` up to
//     `clamp(ctx.config.max_rewrite_iterations, 1, 16)` rounds until every
//     gated pass reports `changed == false`:
//       1. `outer_join_simplification` (`outer_join_simplify.cpp`)
//       2. `predicate_pushdown`        (`predicate_pushdown.cpp`)
//       3. `equivalence_classes`       (`equivalence_class.cpp`)
//       4. `constraint_rewrites`       (`constraint_rewrites.cpp`)
//       5. `partitioned_topn`          (`partitioned_topn.cpp`)
//       6. `constant_folding`          (`constant_folding.cpp`)
//
//   Stage 2.5 — Post-Rewrite CBO Structural Rewrites (Feature-Gated):
//     1. `cte_cost_optimizer` (`cte_cost_optimizer.cpp`, gated on `has_cte`)
//     2. `eager_aggregation`  (`eager_aggregation.cpp`, gated on
//                             `has_aggregate && has_join`)
//
//   Stage 3 — Pure Logical CBO Join Ordering (Single Pass):
//     1. `in_list_rewrite` (`in_list_rewrite.cpp`, gated on `has_in_or_neq`)
//        Runs BEFORE join reordering so large `IN`/`NOT IN` hash `SEMI`/`ANTI`
//        joins participate in global DPhyp join ordering while index-absorbable
//        `IN` lists (`raw_disjuncts <= kMaxIndexOrBranches` on indexed columns)
//        are preserved for `PhysicalOptimizer`.
//     2. `join_reordering` (`join_order.cpp`, gated on `has_join`)
//
//   Stage 4 — Post-Optimization Cleanup (Single Pass):
//     1. `column_pruning` (`column_pruning.cpp`)
// =============================================================================

#include "optimizer/optimizer.hpp"

#include <algorithm>
#include <memory>
#include <utility>

#include "common/obs/flight_recorder.hpp"
#include "common/obs/logging.hpp"
#include "optimizer/analysis/equivalence_class.hpp"
#include "optimizer/analysis/expr_properties.hpp"
#include "optimizer/optimizer_internal.hpp"
#include "optimizer/rewrites/constraint_rewrites.hpp"
#include "optimizer/rewrites/outer_join_simplify.hpp"
#include "optimizer/rewrites/partition_pruning.hpp"
#include "optimizer/rewrites/partitioned_topn.hpp"
#include "optimizer/rewrites/time_bucket_pushdown.hpp"

namespace rocksql {
namespace {

// Recursively scans a `LogicalFilter` predicate through nested `BoolOp::AND`
// nodes with zero heap allocations to detect whether any top-level conjunct
// contains a `BoolOp::OR` (candidate large `IN`) or `BinaryOp::NEQ` (candidate
// large `NOT IN`).
bool FilterPredicateHasInOrNeq(const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return false;
  }

  if (expr->kind == BoundExprKind::BOOL) {
    const auto& b = static_cast<const BoundBoolExpr&>(*expr);
    if (b.op == BoolOp::OR) {
      return true;
    }
    if (b.op == BoolOp::AND) {
      for (const auto& arg : b.args) {
        if (FilterPredicateHasInOrNeq(arg.get())) {
          return true;
        }
      }
    }
    return false;
  }

  if (expr->kind == BoundExprKind::BINARY) {
    return static_cast<const BoundBinaryExpr&>(*expr).op == BinaryOp::NEQ;
  }

  return false;
}

// Single-pass zero-allocation walker populating `PlanFeatures`.
void CollectPlanFeaturesRecursive(
    const LogicalPlanNode* node,
    optimizer_detail::PlanFeatures* feat) noexcept {
  if (node == nullptr) {
    return;
  }

  // Only inspect node expressions for `BoundExprKind::SUBQUERY` until the
  // first subquery expression is discovered.
  if (!feat->has_subquery_expr) {
    ForEachLogicalNodeExpr(*node, [&](const BoundExpr& expr) {
      if (!feat->has_subquery_expr &&
          optimizer_detail::ExprHasSubquery(&expr)) {
        feat->has_subquery_expr = true;
      }
    });
  }

  switch (node->kind) {
    case LogicalPlanKind::JOIN: {
      feat->has_join = true;
      const auto& join = static_cast<const LogicalJoin&>(*node);
      if (join.join_type == JoinType::LEFT ||
          join.join_type == JoinType::RIGHT ||
          join.join_type == JoinType::FULL) {
        feat->has_outer_join = true;
      }
      break;
    }

    case LogicalPlanKind::DEPENDENT_JOIN:
      feat->has_join = true;
      feat->has_dependent_join = true;
      break;

    case LogicalPlanKind::FILTER: {
      feat->has_filter = true;
      if (node->children.empty() || node->children[0] == nullptr ||
          node->children[0]->kind != LogicalPlanKind::GET) {
        feat->has_non_get_filter = true;
      }
      if (!feat->has_in_or_neq) {
        const auto& filter = static_cast<const LogicalFilter&>(*node);
        if (FilterPredicateHasInOrNeq(filter.predicate.get())) {
          feat->has_in_or_neq = true;
        }
      }
      break;
    }

    case LogicalPlanKind::UPDATE: {
      const auto& upd = static_cast<const LogicalUpdate&>(*node);
      if (upd.where_predicate != nullptr) {
        feat->has_filter = true;
      }
      break;
    }

    case LogicalPlanKind::DELETE: {
      const auto& del = static_cast<const LogicalDelete&>(*node);
      if (del.where_predicate != nullptr) {
        feat->has_filter = true;
      }
      break;
    }

    case LogicalPlanKind::GAPFILL:
      break;

    case LogicalPlanKind::WINDOW:
      feat->has_window = true;
      break;

    case LogicalPlanKind::AGGREGATE:
      feat->has_aggregate = true;
      break;

    case LogicalPlanKind::DISTINCT:
      feat->has_distinct = true;
      break;

    case LogicalPlanKind::CTE_ANCHOR:
    case LogicalPlanKind::RECURSIVE_UNION:
    case LogicalPlanKind::CTE_SCAN:
      feat->has_cte = true;
      break;

    default:
      break;
  }

  for (const auto& child : node->children) {
    CollectPlanFeaturesRecursive(child.get(), feat);
  }
}

}  // namespace

namespace optimizer_detail {

PlanFeatures CollectPlanFeatures(const LogicalPlanNode* root) noexcept {
  PlanFeatures feat;
  CollectPlanFeaturesRecursive(root, &feat);
  return feat;
}

std::unique_ptr<LogicalPlanNode> RunStage2RewriteIteration(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx,
    bool* changed, bool force_fold, PlanFeatures* io_feat,
    bool* io_feat_dirty) {
  if (plan == nullptr) {
    return nullptr;
  }

  PlanFeatures local_feat;
  bool local_dirty = true;
  PlanFeatures& feat = (io_feat != nullptr) ? *io_feat : local_feat;
  bool& feat_dirty = (io_feat_dirty != nullptr) ? *io_feat_dirty : local_dirty;

  auto ensure_feat = [&]() -> const PlanFeatures& {
    if (feat_dirty) {
      feat = CollectPlanFeatures(plan.get());
      feat_dirty = false;
      if (ctx.stats != nullptr) {
        ++ctx.stats->plan_feature_walks;
      }
    }
    return feat;
  };

  bool iter_changed = false;

  // Pass 2.1: Outer-join simplification (`LEFT/RIGHT/FULL` -> `INNER`).
  if (ensure_feat().has_outer_join) {
    bool pass_changed = false;
    plan = SimplifyOuterJoinsInPlan(std::move(plan), &pass_changed);
    if (plan == nullptr) {
      RSQL_LOG(OPTIMIZER, ERROR, "optimizer_pass_returned_null",
               KV("pass", "outer_join_simplification"));
      return nullptr;
    }
    if (pass_changed) {
      iter_changed = true;
      feat_dirty = true;
    }
  }

  // Pass 2.15: Monotonic `time_bucket` / `date_bin` range derivation. Runs
  // strictly BEFORE `PushDownPredicatesInPlan` and gated on `has_filter` (so
  // single-table `Filter(Get)`, joins, `UNION ALL` views, and pushed `HAVING`
  // filters all receive pure fault-free `col >= ... AND col < ...` bounds
  // that trigger Partition Pruning and PAX ZoneMap pruning cleanly).
  if (ensure_feat().has_filter) {
    bool pass_changed = false;
    plan = DeriveTimeBucketRangeConjuncts(std::move(plan), &pass_changed);
    if (plan == nullptr) {
      RSQL_LOG(OPTIMIZER, ERROR, "optimizer_pass_returned_null",
               KV("pass", "time_bucket_pushdown"));
      return nullptr;
    }
    if (pass_changed) {
      iter_changed = true;
      feat_dirty = true;
    }
  }

  // Pass 2.2: Predicate pushdown across joins, projections, subqueries, and
  // CTE consumers. Must run when any join exists (even without a `WHERE`, e.g.
  // single-table `JOIN ... ON` predicates) or any `FILTER` sits above a
  // non-`GET` child (including `Filter(CTE_SCAN)`).
  {
    const PlanFeatures& cur = ensure_feat();
    if (cur.has_join || (cur.has_filter && cur.has_non_get_filter)) {
      bool pass_changed = false;
      plan = PushDownPredicatesInPlan(std::move(plan), &pass_changed);
      if (plan == nullptr) {
        RSQL_LOG(OPTIMIZER, ERROR, "optimizer_pass_returned_null",
                 KV("pass", "predicate_pushdown"));
        return nullptr;
      }
      if (pass_changed) {
        iter_changed = true;
        feat_dirty = true;
      }
    }
  }

  // Pass 2.3: Equivalence-class transitive closure and contradiction folding.
  {
    const PlanFeatures& cur = ensure_feat();
    if (cur.has_join || cur.has_filter) {
      bool pass_changed = false;
      plan = ApplyEquivalenceClassesInPlan(std::move(plan), &pass_changed);
      if (plan == nullptr) {
        RSQL_LOG(OPTIMIZER, ERROR, "optimizer_pass_returned_null",
                 KV("pass", "equivalence_classes"));
        return nullptr;
      }
      if (pass_changed) {
        iter_changed = true;
        feat_dirty = true;
      }
    }
  }

  // Pass 2.4: Constraint-driven rewrites (`CHECK`, `NOT NULL`, `PK/UNIQUE`,
  // `FK-PK` join elimination).
  if (ctx.config.enable_constraint_rewrites) {
    const PlanFeatures& cur = ensure_feat();
    if (cur.has_filter || cur.has_join || cur.has_distinct ||
        cur.has_aggregate) {
      bool pass_changed = false;
      plan = ApplyConstraintRewritesInPlan(std::move(plan), ctx, &pass_changed);
      if (plan == nullptr) {
        RSQL_LOG(OPTIMIZER, ERROR, "optimizer_pass_returned_null",
                 KV("pass", "constraint_rewrites"));
        return nullptr;
      }
      if (pass_changed) {
        iter_changed = true;
        feat_dirty = true;
      }
    }
  }

  // Pass 2.5: Partitioned Top-N (`ROW_NUMBER`/`RANK`/`DENSE_RANK` + filter).
  if (ctx.config.toggles.enable_partitioned_topn) {
    const PlanFeatures& cur = ensure_feat();
    if (cur.has_window && cur.has_filter) {
      bool pass_changed = false;
      plan = RewritePartitionedTopNInPlan(std::move(plan), ctx, &pass_changed);
      if (plan == nullptr) {
        RSQL_LOG(OPTIMIZER, ERROR, "optimizer_pass_returned_null",
                 KV("pass", "partitioned_topn"));
        return nullptr;
      }
      if (pass_changed) {
        iter_changed = true;
        feat_dirty = true;
      }
    }
  }

  // Pass 2.6: Constant folding & boolean simplification. Skip when no earlier
  // pass mutated the plan and `force_fold` is false (Stage 1a already folded
  // the input tree).
  if (iter_changed || force_fold) {
    bool pass_changed = false;
    plan = FoldConstantsAndSimplifyPlan(std::move(plan), &pass_changed);
    if (plan == nullptr) {
      RSQL_LOG(OPTIMIZER, ERROR, "optimizer_pass_returned_null",
               KV("pass", "stage2_constant_folding"));
      return nullptr;
    }
    if (pass_changed) {
      iter_changed = true;
      feat_dirty = true;
    }
  }

  if (changed != nullptr && iter_changed) {
    *changed = true;
  }
  return plan;
}

}  // namespace optimizer_detail

std::unique_ptr<LogicalPlanNode> Optimizer::Optimize(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx) {
  if (plan == nullptr) {
    return nullptr;
  }

  // Stage 1a: Pre-rewrite constant folding & trivial simplification.
  // Folds expressions like `WHERE id = 1 + 2` and collapses `WHERE FALSE`
  // before feature gating and subquery decorrelation.
  plan = FoldConstantsAndSimplifyPlan(std::move(plan));
  if (plan == nullptr) {
    RSQL_LOG(OPTIMIZER, ERROR, "optimizer_pass_returned_null",
             KV("pass", "stage1a_constant_folding"));
    return nullptr;
  }

  // Shared dirty-flag structural feature cache across Stages 1b, 2, 2.5, and
  // 3: `CollectPlanFeatures` walks the logical tree ONLY when a preceding pass
  // actually mutated `plan`, reducing clean single-table OLTP plans to 1 walk.
  optimizer_detail::PlanFeatures feat;
  bool feat_dirty = true;
  auto ensure_feat = [&]() -> const optimizer_detail::PlanFeatures& {
    if (feat_dirty) {
      feat = optimizer_detail::CollectPlanFeatures(plan.get());
      feat_dirty = false;
      if (ctx.stats != nullptr) {
        ++ctx.stats->plan_feature_walks;
      }
    }
    return feat;
  };

  // Stage 1b: Subquery & `LATERAL` decorrelation, gated strictly on whether
  // any `BoundExprKind::SUBQUERY` or `LogicalPlanKind::DEPENDENT_JOIN` exists.
  bool ran_decorrelate = false;
  {
    const optimizer_detail::PlanFeatures& cur = ensure_feat();
    if (cur.has_subquery_expr || cur.has_dependent_join) {
      plan = Optimizer::DecorrelateSubqueries(std::move(plan));
      if (plan == nullptr) {
        RSQL_LOG(OPTIMIZER, ERROR, "optimizer_pass_returned_null",
                 KV("pass", "subquery_decorrelation"));
        return nullptr;
      }
      ran_decorrelate = true;
      feat_dirty = true;
    }
  }

  // Stage 2: Bounded dirty-flag fixed-point rewrite loop.
  // Every pass tracks exact tree mutation via `bool* changed`, eliminating the
  // need for whole-tree structural hashing or fragile OLTP whitelists.
  const uint32_t max_iters = std::clamp(ctx.config.max_rewrite_iterations, 1u,
                                        kMaxRewriteIterationsLimit);
  uint32_t iterations_run = 0;
  bool converged = false;

  for (uint32_t iter = 0; iter < max_iters; ++iter) {
    ++iterations_run;
    bool iter_changed = false;
    const bool force_fold = (iter == 0 && ran_decorrelate);

    plan = optimizer_detail::RunStage2RewriteIteration(
        std::move(plan), ctx, &iter_changed, force_fold, &feat, &feat_dirty);
    if (plan == nullptr) {
      return nullptr;
    }

    if (!iter_changed) {
      converged = true;
      break;
    }
  }

  if (!converged) {
    // Stage 2 hit its rewrite iteration cap without reaching a fixed point;
    // keep the last valid tree and alert operators via Flight Recorder + WARN.
    RecordFlightEvent(LogComp::OPTIMIZER, FlightEvent::OPT_NON_CONVERGE,
                      static_cast<int64_t>(iterations_run),
                      static_cast<int64_t>(max_iters));
    RSQL_LOG_EVERY_N_MS(
        OPTIMIZER, WARN, 5000, "optimizer_rewrite_non_converged",
        KV("iterations", iterations_run), KV("max_iters", max_iters));
  }

  if (ctx.stats != nullptr) {
    ctx.stats->rewrite_iterations = iterations_run;
    ctx.stats->rewrite_converged = converged;
  }

  // Stage 2.2: Static compile-time partition pruning on logical `GET` nodes
  // targeting partitioned parents. Runs strictly AFTER Stage 2 (predicate
  // pushdown, equivalence-class propagation, constant folding) and BEFORE
  // Stage 2.5/3 so DPhyp join ordering prices partitioned tables at their
  // post-pruning surviving-child cardinality while keeping 1 join relation.
  if (ctx.catalog) {
    plan = PrunePartitionsInPlan(std::move(plan), ctx);
    if (plan == nullptr) {
      RSQL_LOG(OPTIMIZER, ERROR, "optimizer_pass_returned_null",
               KV("pass", "stage2_2_partition_pruning"));
      return nullptr;
    }
  }

  // Stage 2.5: Post-rewrite CBO structural rewrites:
  //   1. Cost-Based CTE materialization vs inlining (runs before Eager Agg &
  //      Stage 3 so pushed consumer filters & inlined joins optimize globally).
  //   2. Cost-Based Eager Aggregation (runs right before Stage 3 so DPhyp join
  //      ordering sees reduced `PartialAgg(F)` cardinalities).
  if (ensure_feat().has_cte) {
    plan = OptimizeCteDecisionsInPlan(std::move(plan), ctx);
    if (plan == nullptr) {
      RSQL_LOG(OPTIMIZER, ERROR, "optimizer_pass_returned_null",
               KV("pass", "cte_cost_optimizer"));
      return nullptr;
    }
    feat_dirty = true;
  }

  {
    const optimizer_detail::PlanFeatures& cur = ensure_feat();
    if (cur.has_aggregate && cur.has_join) {
      plan = ApplyEagerAggregationInPlan(std::move(plan), ctx);
      if (plan == nullptr) {
        RSQL_LOG(OPTIMIZER, ERROR, "optimizer_pass_returned_null",
                 KV("pass", "eager_aggregation"));
        return nullptr;
      }
      feat_dirty = true;
    }
  }

  // Stage 3: Pure logical CBO join-order enumeration.
  //   1. Rewrite non-index-absorbable large `IN`/`NOT IN` filters into hash
  //      `SEMI`/`ANTI` joins BEFORE `ReorderJoinsInPlan` so DPhyp orders them
  //      globally alongside base-table joins.
  //   2. Reorder joins when any join is present (including freshly synthesized
  //      `SEMI`/`ANTI` joins), emitting strictly pure logical IR (`LogicalGet`,
  //      `LogicalFilter`, `LogicalJoin`). Physical access-path and 5-way join
  //      selection run exclusively in `PhysicalOptimizer::Optimize`.
  if (ensure_feat().has_in_or_neq) {
    plan = RewriteLargeInListsInPlan(std::move(plan), ctx);
    if (plan == nullptr) {
      RSQL_LOG(OPTIMIZER, ERROR, "optimizer_pass_returned_null",
               KV("pass", "in_list_rewrite"));
      return nullptr;
    }
    feat_dirty = true;
  }

  // Prune unneeded columns BEFORE DPhyp join ordering so wide tables with
  // ready columnar replicas are priced using their exact projected column
  // width rather than full table width.
  PruneColumnsInPlan(plan.get(), ctx.catalog);

  if (ensure_feat().has_join) {
    plan = ReorderJoinsInPlan(std::move(plan), ctx);
    if (plan == nullptr) {
      RSQL_LOG(OPTIMIZER, ERROR, "optimizer_pass_returned_null",
               KV("pass", "join_reordering"));
      return nullptr;
    }
  }

  // Stage 4: Idempotent post-reorder top-down column pruning on pure logical IR,
  // followed by an idempotent partition-pruning refresh if Stage 2.5/3 (CTE
  // inlining or `IN`-list rewrite) exposed tighter constants above a parent GET.
  PruneColumnsInPlan(plan.get(), ctx.catalog);
  if (ctx.catalog) {
    plan = PrunePartitionsInPlan(std::move(plan), ctx);
  }

  return plan;
}

std::unique_ptr<LogicalPlanNode> Optimizer::Optimize(
    std::unique_ptr<LogicalPlanNode> plan, const CatalogView& catalog,
    uint64_t snapshot_read_ts) {
  OptimizerContext ctx;
  ctx.catalog = catalog;
  ctx.snapshot_read_ts = snapshot_read_ts;
  return Optimize(std::move(plan), ctx);
}

}  // namespace rocksql
