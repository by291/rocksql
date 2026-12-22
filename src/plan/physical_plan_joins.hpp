#pragma once

// =============================================================================
// plan/physical_plan_joins.hpp — Physical Join Operator Plan Nodes
// =============================================================================
//
// Declares all physical join plan nodes (`HASH_JOIN`, `MERGE_JOIN`,
// `RANGE_JOIN`, `SPATIAL_JOIN`, `ASOF_JOIN`, `NESTED_LOOP_JOIN`,
// `DEPENDENT_JOIN`, and `INDEX_NESTED_LOOP_JOIN`).
//
// Includes `physical_plan_scans.hpp` one-way because
// `PhysicalIndexNestedLoopJoinNode`'s constructor takes
// `std::unique_ptr<PhysicalIndexScanNode>`.
// =============================================================================

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "common/base/expr_enums.hpp"
#include "common/base/index_enums.hpp"
#include "plan/physical_expr.hpp"
#include "plan/physical_plan_base.hpp"
#include "plan/physical_plan_scans.hpp"
#include "plan/plan_types.hpp"

namespace rocksql {

// Hash join physical operator with explicit Build/Probe orientation:
//   - `children[0]` is ALWAYS the Build side (materialized into the hash
//     table, chosen by CBO as the cheaper input for `INNER`/`OUTER` and
//     `SEMI`/`ANTI`, or pinned to right for `MARK`/`SINGLE`).
//   - `children[1]` is ALWAYS the Probe side (streamed against the hash table).
//   - `build_keys` evaluate against `children[0]->schema`; `probe_keys`
//     evaluate against `children[1]->schema` (aligned 1:1 with matching types).
//   - `join_type` follows `(children[0], children[1])` semantics: `LEFT` means
//     `children[0]` (Build) is outer-preserved, `RIGHT` means `children[1]`
//     (Probe) is outer-preserved, `FULL` preserves both, `INNER` neither.
//     When logical right was chosen as Build, `Planner` flips `LEFT <-> RIGHT`
//     and sets `output_build_first = false`.
//   - For `SEMI` and `ANTI`:
//     - When `output_build_first == false` (right/subquery Build): `schema` is
//       `children[1]->schema` (`probe`) ONLY and `residual_condition` evaluates
//       against `[probe_cols..., build_cols...]` (logical `left || right`).
//     - When `output_build_first == true` (`RIGHT_SEMI` / `RIGHT_ANTI`,
//       outer/left Build): `schema` is `children[0]->schema` (`build`) ONLY,
//       `residual_condition` evaluates against `[build_cols..., probe_cols...]`,
//       and Probe marks `build_matched` while `Drain()` emits outer rows.
//   - For `MARK` and `SINGLE`, `output_build_first` is ALWAYS `false` and
//     `residual_condition` evaluates against `[probe_cols..., build_cols...]`.
//   - For other join types, when `output_build_first == true`, `schema` is
//     `build || probe`; when `false`, `schema` is `probe || build` (preserving
//     logical `left || right`) and `residual_condition` evaluates against
//     `PhysicalHashJoinNode::schema`.
struct PhysicalHashJoinNode : PhysicalPlanNode {
  JoinType join_type;
  std::vector<std::unique_ptr<PhysicalExpr>> build_keys;
  std::vector<std::unique_ptr<PhysicalExpr>> probe_keys;
  std::unique_ptr<PhysicalExpr> residual_condition;
  bool output_build_first = true;
  // Per-key null-safe equality flag (`true` for `IS NOT DISTINCT FROM`,
  // `false` for standard SQL `=`). Aligned 1:1 with `build_keys`/`probe_keys`.
  std::vector<bool> null_safe_keys;
  // Optional 3VL test expression and flags used exclusively for `JoinType::MARK`.
  std::unique_ptr<PhysicalExpr> mark_test_expr;
  bool mark_null_aware = false;
  bool mark_uncorrelated_equi = false;
  std::vector<RuntimeFilterBuildSpec> rf_builds;

  PhysicalHashJoinNode(JoinType jt,
                       std::vector<std::unique_ptr<PhysicalExpr>> b_keys,
                       std::vector<std::unique_ptr<PhysicalExpr>> p_keys,
                       std::unique_ptr<PhysicalExpr> residual, bool build_first,
                       std::vector<ColumnSchema> out_schema,
                       std::unique_ptr<PhysicalPlanNode> build_child,
                       std::unique_ptr<PhysicalPlanNode> probe_child,
                       std::vector<bool> null_safe = {},
                       std::unique_ptr<PhysicalExpr> m_test = nullptr,
                       bool m_null_aware = false, bool m_uncorr_equi = false)
      : PhysicalPlanNode(PhysicalPlanKind::HASH_JOIN, std::move(out_schema)),
        join_type(jt),
        build_keys(std::move(b_keys)),
        probe_keys(std::move(p_keys)),
        residual_condition(std::move(residual)),
        output_build_first(build_first),
        null_safe_keys(std::move(null_safe)),
        mark_test_expr(std::move(m_test)),
        mark_null_aware(m_null_aware),
        mark_uncorrelated_equi(m_uncorr_equi) {
    if (null_safe_keys.size() < build_keys.size()) {
      null_safe_keys.resize(build_keys.size(), false);
    }
    children.push_back(std::move(build_child));
    children.push_back(std::move(probe_child));
  }
};

// Streaming sort-merge join physical source (`children[0]` = left,
// `children[1]` = right). Supports all 6 join types (`INNER`, `LEFT`, `RIGHT`,
// `FULL`, `SEMI`, `ANTI`) with optional `residual_condition` evaluated over
// `left || right`. Output schema is `left || right` (or `left` only for
// `SEMI`/`ANTI`).
struct PhysicalMergeJoinNode : PhysicalPlanNode {
  JoinType join_type;
  std::vector<std::unique_ptr<PhysicalExpr>> left_keys;
  std::vector<std::unique_ptr<PhysicalExpr>> right_keys;
  std::vector<MergeKeyOrder> key_order_specs;
  std::unique_ptr<PhysicalExpr> residual_condition;

  PhysicalMergeJoinNode(JoinType jt,
                        std::vector<std::unique_ptr<PhysicalExpr>> l_keys,
                        std::vector<std::unique_ptr<PhysicalExpr>> r_keys,
                        std::vector<MergeKeyOrder> order_specs,
                        std::unique_ptr<PhysicalExpr> residual,
                        std::vector<ColumnSchema> out_schema,
                        std::unique_ptr<PhysicalPlanNode> left_child,
                        std::unique_ptr<PhysicalPlanNode> right_child)
      : PhysicalPlanNode(PhysicalPlanKind::MERGE_JOIN, std::move(out_schema)),
        join_type(jt),
        left_keys(std::move(l_keys)),
        right_keys(std::move(r_keys)),
        key_order_specs(std::move(order_specs)),
        residual_condition(std::move(residual)) {
    children.push_back(std::move(left_child));
    children.push_back(std::move(right_child));
  }
};

// Range comparison shape for `PhysicalRangeJoinNode`:
//   - `SINGLE_INEQ`: `probe_range_key <lo_op> build_lo_key` (`<, <=, >, >=`).
//   - `INTERVAL`:    `probe_range_key <lo_op> build_lo_key` AND
//                    `probe_range_key <hi_op> build_hi_key`
//                    (`lo_op` in `{GTE, GT}`, `hi_op` in `{LTE, LT}`).
enum class RangeJoinMode : uint8_t {
  SINGLE_INEQ = 0,
  INTERVAL = 1,
};

// Sorted / interval-tree range & band join physical operator:
//   - `children[0]` is ALWAYS the Build side (materialized, sorted by
//     `(build_equi_keys..., build_lo_key)`, and augmented with a flat
//     array-backed Max-Hi Segment Tree in `INTERVAL` mode).
//   - `children[1]` is ALWAYS the Probe side (streamed against the sorted
//     index in `O(log M + K)` per row; supports parallel probe when in-memory
//     and bounded block-spill when exceeding `work_mem`).
//   - `join_type` follows `(children[0], children[1])` orientation, mirroring
//     `PhysicalHashJoinNode`: `LEFT` preserves unmatched Build rows via
//     `Drain()`, `RIGHT` preserves unmatched Probe rows, `FULL` preserves both,
//     and `SEMI`/`ANTI` ALWAYS pin logical right as Build (`output_build_first
//     = false`) and emit `children[1]->schema` only.
//   - `residual_condition` ALWAYS evaluates against logical `left || right`
//     (`build || probe` when `output_build_first`, else `probe || build`).
struct PhysicalRangeJoinNode : PhysicalPlanNode {
  JoinType join_type;
  RangeJoinMode mode = RangeJoinMode::SINGLE_INEQ;
  std::vector<std::unique_ptr<PhysicalExpr>> build_equi_keys;
  std::vector<std::unique_ptr<PhysicalExpr>> probe_equi_keys;
  std::unique_ptr<PhysicalExpr> probe_range_key;
  std::unique_ptr<PhysicalExpr> build_lo_key;
  std::unique_ptr<PhysicalExpr> build_hi_key;
  BinaryOp lo_op = BinaryOp::LT;
  BinaryOp hi_op = BinaryOp::LTE;
  std::unique_ptr<PhysicalExpr> residual_condition;
  bool output_build_first = true;

  PhysicalRangeJoinNode(JoinType jt, RangeJoinMode m,
                        std::vector<std::unique_ptr<PhysicalExpr>> b_equi_keys,
                        std::vector<std::unique_ptr<PhysicalExpr>> p_equi_keys,
                        std::unique_ptr<PhysicalExpr> p_range_key,
                        std::unique_ptr<PhysicalExpr> b_lo_key,
                        std::unique_ptr<PhysicalExpr> b_hi_key, BinaryOp l_op,
                        BinaryOp h_op, std::unique_ptr<PhysicalExpr> residual,
                        bool build_first, std::vector<ColumnSchema> out_schema,
                        std::unique_ptr<PhysicalPlanNode> build_child,
                        std::unique_ptr<PhysicalPlanNode> probe_child)
      : PhysicalPlanNode(PhysicalPlanKind::RANGE_JOIN, std::move(out_schema)),
        join_type(jt),
        mode(m),
        build_equi_keys(std::move(b_equi_keys)),
        probe_equi_keys(std::move(p_equi_keys)),
        probe_range_key(std::move(p_range_key)),
        build_lo_key(std::move(b_lo_key)),
        build_hi_key(std::move(b_hi_key)),
        lo_op(l_op),
        hi_op(h_op),
        residual_condition(std::move(residual)),
        output_build_first(build_first) {
    children.push_back(std::move(build_child));
    children.push_back(std::move(probe_child));
  }
};

// Native in-memory / block-spillable STR-Tree spatial join physical operator.
//
// Structural invariants (mirroring `PhysicalRangeJoinNode` and
// `PhysicalHashJoinNode`):
//   - `children[0]` is ALWAYS the Build input; `children[1]` is ALWAYS the
//     Probe input.
//   - `join_type` stores the flipped physical `JoinType` whenever logical right
//     is placed on `children[0]` (`output_build_first == false`), applying
//     `FlipOuterJoinType` (`LEFT <-> RIGHT`). Consequently:
//       * `build_outer = (join_type == JoinType::LEFT || join_type == JoinType::FULL)`
//       * `probe_outer = (join_type == JoinType::RIGHT || join_type == JoinType::FULL)`
//   - `pred_kind` is canonically oriented as `pred_kind(build_geom, probe_geom)`:
//     e.g., logical `ST_Within(probe, build)` normalizes to
//     `CONTAINS(build, probe)` so `build_geom_expr` is always argument 0 and
//     `probe_geom_expr` is always argument 1.
//   - `probe_radius_expr` is non-null strictly when `pred_kind` is `DWITHIN` or
//     `DWITHIN_SPHERE` and evaluates strictly against `children[1]->schema`
//     (Probe).
//   - `SEMI` and `ANTI` pin logical right as Build (`output_build_first == false`,
//     `build_outer == false`, `probe_outer == false`) and emit
//     `children[1]->schema` only.
//   - `residual_condition` (optional) ALWAYS evaluates against logical
//     `left || right` (`build || probe` when `output_build_first`, else
//     `probe || build`).
struct PhysicalSpatialJoinNode : PhysicalPlanNode {
  JoinType join_type = JoinType::INNER;
  SpatialPredKind pred_kind = SpatialPredKind::INTERSECTS;
  std::unique_ptr<PhysicalExpr> build_geom_expr;
  std::unique_ptr<PhysicalExpr> probe_geom_expr;
  std::unique_ptr<PhysicalExpr> probe_radius_expr;
  std::unique_ptr<PhysicalExpr> residual_condition;
  bool output_build_first = true;

  PhysicalSpatialJoinNode(JoinType jt, SpatialPredKind pred,
                          std::unique_ptr<PhysicalExpr> build_geom,
                          std::unique_ptr<PhysicalExpr> probe_geom,
                          std::unique_ptr<PhysicalExpr> probe_radius,
                          std::unique_ptr<PhysicalExpr> residual,
                          bool build_first,
                          std::vector<ColumnSchema> out_schema,
                          std::unique_ptr<PhysicalPlanNode> build_child,
                          std::unique_ptr<PhysicalPlanNode> probe_child)
      : PhysicalPlanNode(PhysicalPlanKind::SPATIAL_JOIN, std::move(out_schema)),
        join_type(jt),
        pred_kind(pred),
        build_geom_expr(std::move(build_geom)),
        probe_geom_expr(std::move(probe_geom)),
        probe_radius_expr(std::move(probe_radius)),
        residual_condition(std::move(residual)),
        output_build_first(build_first) {
    children.push_back(std::move(build_child));
    children.push_back(std::move(probe_child));
  }
};

// Streaming two-pointer As-Of join physical source (`children[0]` = left,
// `children[1]` = right) lowered automatically from canonical PostgreSQL
// `INNER` / `LEFT JOIN LATERAL (... WHERE [equi] AND r.ts <=|<|>=|> l.ts
// ORDER BY r.ts DESC|ASC [, tie_breakers...] LIMIT 1) ON true` patterns.
struct PhysicalAsOfJoinNode : PhysicalPlanNode {
  JoinType join_type = JoinType::LEFT;
  BinaryOp asof_op = BinaryOp::LTE;
  std::vector<std::unique_ptr<PhysicalExpr>> left_equi_keys;
  std::vector<std::unique_ptr<PhysicalExpr>> right_equi_keys;
  std::unique_ptr<PhysicalExpr> left_asof_key;
  std::unique_ptr<PhysicalExpr> right_asof_key;

  PhysicalAsOfJoinNode(JoinType jt, BinaryOp op,
                       std::vector<std::unique_ptr<PhysicalExpr>> l_equi,
                       std::vector<std::unique_ptr<PhysicalExpr>> r_equi,
                       std::unique_ptr<PhysicalExpr> l_asof,
                       std::unique_ptr<PhysicalExpr> r_asof,
                       std::vector<ColumnSchema> out_schema,
                       std::unique_ptr<PhysicalPlanNode> left_child,
                       std::unique_ptr<PhysicalPlanNode> right_child)
      : PhysicalPlanNode(PhysicalPlanKind::ASOF_JOIN, std::move(out_schema)),
        join_type(jt),
        asof_op(op),
        left_equi_keys(std::move(l_equi)),
        right_equi_keys(std::move(r_equi)),
        left_asof_key(std::move(l_asof)),
        right_asof_key(std::move(r_asof)) {
    children.push_back(std::move(left_child));
    children.push_back(std::move(right_child));
  }
};

// Nested-loop join physical operator for `CROSS` and non-equi joins.
// `children[0]` is `left_probe`, `children[1]` is `right_build`; `schema` is
// `left` ONLY for `SEMI` / `ANTI`, `left || mark:BOOLEAN` for `MARK`, and
// `left || right` otherwise, while `condition` / `mark_test_expr` ALWAYS
// evaluate against `left || right` (`nullptr` for unconditional `CROSS JOIN`).
struct PhysicalNestedLoopJoinNode : PhysicalPlanNode {
  JoinType join_type;
  std::unique_ptr<PhysicalExpr> condition;
  std::unique_ptr<PhysicalExpr> mark_test_expr;
  bool mark_null_aware = false;

  PhysicalNestedLoopJoinNode(JoinType jt, std::unique_ptr<PhysicalExpr> cond,
                             std::unique_ptr<PhysicalPlanNode> left_probe,
                             std::unique_ptr<PhysicalPlanNode> right_build,
                             std::vector<ColumnSchema> out_schema = {},
                             std::unique_ptr<PhysicalExpr> m_test = nullptr,
                             bool m_null_aware = false)
      : PhysicalPlanNode(
            PhysicalPlanKind::NESTED_LOOP_JOIN,
            out_schema.empty()
                ? JoinOutputSchema(jt, left_probe->schema, right_build->schema)
                : std::move(out_schema)),
        join_type(jt),
        condition(std::move(cond)),
        mark_test_expr(std::move(m_test)),
        mark_null_aware(m_null_aware) {
    children.push_back(std::move(left_probe));
    children.push_back(std::move(right_build));
  }
};

// Streaming correlated Dependent Join (Apply) physical operator executing
// `children[1]` per outer row from `children[0]` with `ExecContext::outer_rows`
// pushed for `outer_depth == 1`. Supports `INNER`, `LEFT`, `SEMI`, `ANTI`,
// `SINGLE` (`21000`), and `MARK` (`mark_test_expr`, `mark_null_aware`).
struct PhysicalDependentJoinNode : PhysicalPlanNode {
  JoinType join_type;
  std::unique_ptr<PhysicalExpr> condition;
  std::unique_ptr<PhysicalExpr> mark_test_expr;
  bool mark_null_aware = false;

  PhysicalDependentJoinNode(JoinType jt, std::unique_ptr<PhysicalExpr> cond,
                            std::vector<ColumnSchema> out_schema,
                            std::unique_ptr<PhysicalPlanNode> left_outer,
                            std::unique_ptr<PhysicalPlanNode> right_inner,
                            std::unique_ptr<PhysicalExpr> m_test = nullptr,
                            bool m_null_aware = false)
      : PhysicalPlanNode(PhysicalPlanKind::DEPENDENT_JOIN,
                         std::move(out_schema)),
        join_type(jt),
        condition(std::move(cond)),
        mark_test_expr(std::move(m_test)),
        mark_null_aware(m_null_aware) {
    children.push_back(std::move(left_outer));
    children.push_back(std::move(right_inner));
  }
};

// Streaming Index Nested Loop Join physical operator:
//   - `children[0]`: outer driver plan (streamed directly into
//     `IndexNestedLoopProbeOp` or AQE-2 `AdaptiveInljProbeOp`).
//   - `children[1]`: inner `PhysicalIndexScanNode` whose `spec.ranges`
//     expressions are resolved against `children[0]->schema` (outer slots!).
//   - `inner_residual_filter`: resolved against `children[1]->schema`.
//   - `residual_condition`: resolved against `children[0]->schema ||
//     children[1]->schema` (`outer || inner`, uniformly across `INNER`, `LEFT`,
//     `SEMI`, `ANTI` regardless of `output_outer_first`).
//   - `cost_spec`: session cost parameters snapshotted during physical lowering
//     so AQE-2 (`AdaptiveInljProbeOp`) honors custom cost GUCs without
//     depending on `src/optimizer/`.
struct PhysicalIndexNestedLoopJoinNode : PhysicalPlanNode {
  JoinType join_type;
  bool output_outer_first = true;
  std::unique_ptr<PhysicalExpr> inner_residual_filter;
  std::unique_ptr<PhysicalExpr> residual_condition;
  AdaptiveJoinCostSpec cost_spec;

  PhysicalIndexNestedLoopJoinNode(JoinType jt, bool outer_first,
                                  std::unique_ptr<PhysicalExpr> inner_filter,
                                  std::unique_ptr<PhysicalExpr> residual_cond,
                                  std::vector<ColumnSchema> out_schema,
                                  std::unique_ptr<PhysicalPlanNode> outer,
                                  std::unique_ptr<PhysicalIndexScanNode> inner,
                                  AdaptiveJoinCostSpec adaptive_cost_spec = {})
      : PhysicalPlanNode(PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN,
                         std::move(out_schema)),
        join_type(jt),
        output_outer_first(outer_first),
        inner_residual_filter(std::move(inner_filter)),
        residual_condition(std::move(residual_cond)),
        cost_spec(adaptive_cost_spec) {
    children.push_back(std::move(outer));
    children.push_back(std::move(inner));
  }
};

}  // namespace rocksql
