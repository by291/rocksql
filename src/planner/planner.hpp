#pragma once

// =============================================================================
// planner/planner.hpp — Logical Plan Builder, Optimizer Entry, Lowering & EXPLAIN
// =============================================================================

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "common/status.hpp"
#include "planner/logical_plan.hpp"
#include "planner/physical_plan.hpp"

namespace rocksql {

class Planner {
 public:
  // Translates a bound DML/query statement (`SELECT`, `INSERT`, `UPDATE`, or
  // `DELETE`) into an initial unoptimized `LogicalPlanNode` tree.
  // DDL, transaction control, `EXPLAIN`, `VACUUM`, and `ANALYZE` statements do
  // not produce query plans and return `Status::Error(...)`.
  [[nodiscard]] static Result<std::unique_ptr<LogicalPlanNode>>
  CreateLogicalPlan(const BoundStatement& stmt);

  // Applies M1–M4 rule-based and cost-based optimizations in order:
  //   1. Constant folding & boolean simplification (`WHERE FALSE`
  //      short-circuits, `x AND TRUE -> x`, `x OR FALSE -> x`, preserving
  //      runtime errors).
  //   2. Subquery decorrelation (uncorrelated `IN` -> `SEMI`, correlated
  //      `EXISTS` / `NOT EXISTS` -> `SEMI` / `ANTI`; preserving `NOT IN` on
  //      three-valued `SubqueryExecutor`).
  //   3. Predicate pushdown across Projections and Joins (respecting INNER,
  //      CROSS->INNER upgrade, LEFT, RIGHT, FULL, SEMI, and ANTI soundness).
  //   4. Subset DP join ordering (2..8 tables; greedy fallback > 8; outer and
  //      SEMI/ANTI joins as optimization barriers).
  //   5. Stats-aware access-path costing & index selection (`SeqScan` vs
  //      `IndexScan` when `catalog` provides `TableStats`; M2 RBO fallback when
  //      `catalog == nullptr` or stats are absent).
  //   6. Top-down multi-table column pruning, `col_idx` remapping, and exact
  //      `spec.is_covering` recomputation.
  [[nodiscard]] static std::unique_ptr<LogicalPlanNode> OptimizeLogicalPlan(
      std::unique_ptr<LogicalPlanNode> plan, const Catalog* catalog = nullptr,
      uint64_t snapshot_read_ts = std::numeric_limits<uint64_t>::max());

  // Lowers an optimized `LogicalPlanNode` tree 1:1 into `PhysicalPlanNode`,
  // splitting hash join equi-keys vs residual conditions, choosing the smaller
  // input as HashJoin Build side (`children[0]`), eagerly pre-planning every
  // remaining `BoundSubqueryExpr` into `compiled_plan` (using `catalog` and
  // `snapshot_read_ts` for consistent inner MVCC statistics visibility), and
  // annotating every node with `estimated_rows` and `estimated_cost`.
  [[nodiscard]] static Result<std::unique_ptr<PhysicalPlanNode>>
  CreatePhysicalPlan(
      const LogicalPlanNode& logical, const Catalog* catalog = nullptr,
      uint64_t snapshot_read_ts = std::numeric_limits<uint64_t>::max());

  // Formats an optimized `PhysicalPlanNode` tree as a human-readable indented
  // multi-line execution plan for `EXPLAIN` (and `EXPLAIN ANALYZE` when
  // `actual_stats` is non-null, optionally appending total `Execution Time`
  // when `total_elapsed_ms >= 0.0`).
  [[nodiscard]] static std::string FormatExplain(
      const PhysicalPlanNode& plan,
      const std::vector<OperatorTelemetry>* actual_stats = nullptr,
      double total_elapsed_ms = -1.0);
};

}  // namespace rocksql
