// =============================================================================
// optimizer/optimizer.cpp — Declarative Logical Optimizer Pass Pipeline
// =============================================================================
//
// Orchestrates RockSQL's 6-pass logical optimizer pipeline (`Optimizer::Optimize`)
// via the declarative `kOptimizerPipeline` descriptor table in strict M4 order:
//
//   1. `constant_folding`        (`constant_folding.cpp`)
//      Bottom-up constant evaluation, 3-valued boolean simplification, and
//      `WHERE FALSE` / redundant `Filter(TRUE)` pruning before decorrelation.
//   2. `subquery_decorrelation`  (`subquery_decorrelate.cpp`)
//      Lowers eligible `IN` and correlated `EXISTS` / `NOT EXISTS` filters into
//      `SEMI` / `ANTI` `LogicalJoin`s before pushdown and join ordering.
//   3. `predicate_pushdown`      (`predicate_pushdown.cpp`)
//      Pushes `WHERE` / `ON` conjuncts through projections, derived tables, and
//      joins while strictly enforcing outer-join and `SEMI`/`ANTI` safety rules.
//   4. `join_reordering`         (`join_order.cpp`)
//      Runs Selinger subset DP (`n <= 8`) or greedy pair-merging (`n > 8`) over
//      connected `INNER`/`CROSS` regions with outer joins as barriers.
//   5. `index_selection`         (`index_selection.cpp`)
//      Converts eligible `Filter(LogicalGet)` patterns into stats-costed
//      `LogicalIndexScan`s (PK, unique, or secondary prefix/range scans).
//   6. `column_pruning`          (`column_pruning.cpp`)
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

std::unique_ptr<LogicalPlanNode> RunPredicatePushdownPass(
    std::unique_ptr<LogicalPlanNode> plan, const Catalog* /*catalog*/,
    uint64_t /*snapshot_read_ts*/) {
  return PushDownPredicatesInPlan(std::move(plan));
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

// Authoritative M4 logical optimization pass sequence; order is load-bearing.
constexpr std::array<OptimizerPass, 6> kOptimizerPipeline = {{
    {"constant_folding", &RunConstantFoldingPass},
    {"subquery_decorrelation", &RunSubqueryDecorrelationPass},
    {"predicate_pushdown", &RunPredicatePushdownPass},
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
