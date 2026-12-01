// =============================================================================
// optimizer/optimizer.cpp — Declarative Logical Optimizer Pass Pipeline
// =============================================================================
//
// Orchestrates RockSQL's 8-pass logical optimizer pipeline (`Optimizer::Optimize`)
// via the declarative `kOptimizerPipeline` descriptor table in strict order:
//
//   1. `constant_folding`          (`constant_folding.cpp`)
//      Bottom-up constant evaluation, 3-valued boolean simplification, and
//      `WHERE FALSE` / redundant `Filter(TRUE)` pruning before decorrelation.
//   2. `subquery_decorrelation`    (`subquery_decorrelate.cpp`)
//      Lowers eligible `IN` and correlated `EXISTS` / `NOT EXISTS` filters into
//      `SEMI` / `ANTI` `LogicalJoin`s before outer-join simplification.
//   3. `outer_join_simplification` (`outer_join_simplify.cpp`)
//      Sound 3VL null-rejection analysis downgrading `FULL`/`LEFT`/`RIGHT`
//      outer joins whose nullable side(s) are rejected above the join.
//   4. `predicate_pushdown`        (`predicate_pushdown.cpp`)
//      Pushes `WHERE` / `ON` conjuncts through projections, derived tables, and
//      joins while strictly enforcing outer-join and `SEMI`/`ANTI` safety rules.
//   5. `equivalence_classes`       (`equivalence_class.cpp`)
//      Scope-isolated Union-Find equivalence closure deriving transitive
//      constant filters (and safe one-way outer/semi/anti constants) and
//      pushing them down to base relations for index selection.
//   6. `join_reordering`           (`join_order.cpp`)
//      Runs Selinger subset DP (`n <= 8`) or greedy pair-merging (`n > 8`) over
//      connected `INNER`/`CROSS` regions with EC-deduplicated canonical edges.
//   7. `index_selection`           (`index_selection.cpp`)
//      Converts eligible `Filter(LogicalGet)` patterns into MCV+histogram-costed
//      `LogicalIndexScan`s and eligible joins into `LogicalIndexNestedLoopJoin`.
//   8. `column_pruning`            (`column_pruning.cpp`)
//      Prunes unreferenced base/subquery columns top-down and recomputes exact
//      secondary-index `is_covering` flags over the final pruned column sets.
//
// Extending the pipeline (e.g., window lowering or CTE materialization) is a
// single pass adapter + entry in `kOptimizerPipeline`.
// =============================================================================

#include "optimizer/optimizer.hpp"

#include <array>
#include <memory>
#include <string_view>
#include <utility>

namespace rocksql {
namespace {

struct OptimizerPass {
  using RunFn = std::unique_ptr<LogicalPlanNode> (*)(
      std::unique_ptr<LogicalPlanNode>, const Catalog*, uint64_t);

  std::string_view name;
  RunFn run;
};

std::unique_ptr<LogicalPlanNode> RunConstantFoldingPass(
    std::unique_ptr<LogicalPlanNode> plan, const Catalog* /*catalog*/,
    uint64_t /*snapshot_read_ts*/) {
  return FoldConstantsAndSimplifyPlan(std::move(plan));
}

std::unique_ptr<LogicalPlanNode> RunSubqueryDecorrelationPass(
    std::unique_ptr<LogicalPlanNode> plan, const Catalog* /*catalog*/,
    uint64_t /*snapshot_read_ts*/) {
  return Optimizer::DecorrelateSubqueries(std::move(plan));
}

std::unique_ptr<LogicalPlanNode> RunOuterJoinSimplificationPass(
    std::unique_ptr<LogicalPlanNode> plan, const Catalog* /*catalog*/,
    uint64_t /*snapshot_read_ts*/) {
  return SimplifyOuterJoinsInPlan(std::move(plan));
}

std::unique_ptr<LogicalPlanNode> RunPredicatePushdownPass(
    std::unique_ptr<LogicalPlanNode> plan, const Catalog* /*catalog*/,
    uint64_t /*snapshot_read_ts*/) {
  return PushDownPredicatesInPlan(std::move(plan));
}

std::unique_ptr<LogicalPlanNode> RunEquivalenceClassesPass(
    std::unique_ptr<LogicalPlanNode> plan, const Catalog* /*catalog*/,
    uint64_t /*snapshot_read_ts*/) {
  return ApplyEquivalenceClassesInPlan(std::move(plan));
}

std::unique_ptr<LogicalPlanNode> RunJoinReorderingPass(
    std::unique_ptr<LogicalPlanNode> plan, const Catalog* catalog,
    uint64_t snapshot_read_ts) {
  return ReorderJoinsInPlan(std::move(plan), catalog, snapshot_read_ts);
}

std::unique_ptr<LogicalPlanNode> RunIndexSelectionPass(
    std::unique_ptr<LogicalPlanNode> plan, const Catalog* catalog,
    uint64_t snapshot_read_ts) {
  return SelectIndexesInPlan(std::move(plan), catalog, snapshot_read_ts);
}

std::unique_ptr<LogicalPlanNode> RunColumnPruningPass(
    std::unique_ptr<LogicalPlanNode> plan, const Catalog* /*catalog*/,
    uint64_t /*snapshot_read_ts*/) {
  PruneColumnsInPlan(plan.get());
  FinalizeCoveringFlags(plan.get());
  return plan;
}

// Authoritative Phase 3.2a logical optimization pass sequence; order is
// load-bearing.
constexpr std::array<OptimizerPass, 8> kOptimizerPipeline = {{
    {"constant_folding", &RunConstantFoldingPass},
    {"subquery_decorrelation", &RunSubqueryDecorrelationPass},
    {"outer_join_simplification", &RunOuterJoinSimplificationPass},
    {"predicate_pushdown", &RunPredicatePushdownPass},
    {"equivalence_classes", &RunEquivalenceClassesPass},
    {"join_reordering", &RunJoinReorderingPass},
    {"index_selection", &RunIndexSelectionPass},
    {"column_pruning", &RunColumnPruningPass},
}};

}  // namespace

std::unique_ptr<LogicalPlanNode> Optimizer::Optimize(
    std::unique_ptr<LogicalPlanNode> plan, const Catalog* catalog,
    uint64_t snapshot_read_ts) {
  if (plan == nullptr) {
    return nullptr;
  }

  for (const OptimizerPass& pass : kOptimizerPipeline) {
    plan = pass.run(std::move(plan), catalog, snapshot_read_ts);
    if (plan == nullptr) {
      return nullptr;
    }
  }

  return plan;
}

}  // namespace rocksql
