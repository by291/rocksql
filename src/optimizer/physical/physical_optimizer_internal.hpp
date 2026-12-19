#pragma once

// =============================================================================
// optimizer/physical/physical_optimizer_internal.hpp — Internal Lowering API
// =============================================================================
//
// Private to `src/optimizer/physical/physical_optimizer.cpp`,
// `src/optimizer/physical/physical_scan_candidates.cpp`,
// `src/optimizer/physical/physical_vector_candidates.cpp`,
// `src/optimizer/physical/physical_bm25_candidates.cpp`,
// `src/optimizer/physical/physical_trigram_candidates.cpp`,
// `src/optimizer/physical/physical_gin_candidates.cpp`,
// `src/optimizer/physical/physical_spatial_candidates.cpp`,
// `src/optimizer/physical/physical_dml_lowering.cpp`,
// `src/optimizer/physical/physical_join_lowering.cpp`,
// `src/optimizer/physical/physical_ordered_agg.cpp`, and
// `src/optimizer/rewrites/runtime_filter_pushdown.cpp`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>

#include <ankerl/unordered_dense.h>

#include "common/base/status.hpp"
#include "optimizer/analysis/physical_properties.hpp"
#include "optimizer/logical_plan.hpp"
#include "optimizer/physical/physical_lowering_helpers.hpp"
#include "plan/physical_plan.hpp"

namespace rocksql::physical_opt_detail {

// Lowered physical subtree paired with its bottom-up `PhysicalProperties`
// expressed in the corresponding `LogicalPlanNode::bindings` space.
struct LoweredPlan {
  std::unique_ptr<PhysicalPlanNode> node;
  PhysicalProperties props;
};

// Core recursive logical -> physical lowering helpers (defined in
// `physical_optimizer.cpp`).
//
// `zero_output_cols` is `true` strictly when the immediate parent consumes zero
// output columns from `logical` (e.g. `COUNT(*)` or a constant-only
// `Projection`), enabling zero-column covering/multi-index lowering when
// `required_order` is empty and no residual predicate remains.
[[nodiscard]] Result<LoweredPlan> LowerLogicalNode(
    const LogicalPlanNode& logical, const OrderSpec& required_order,
    std::optional<double> enclosing_limit_rows,
    const planner_detail::LowerContext& lctx, bool zero_output_cols = false);

[[nodiscard]] Result<LoweredPlan> LowerSingleChild(
    const LogicalPlanNode& logical, std::string_view node_label,
    const OrderSpec& required_order, std::optional<double> enclosing_limit_rows,
    const planner_detail::LowerContext& lctx, bool zero_output_cols = false);

[[nodiscard]] double ComputeEffectiveOrderedCost(
    const PhysicalPlanNode& node, bool satisfies_order,
    std::optional<double> enclosing_limit_rows,
    const planner_detail::LowerContext& lctx);

[[nodiscard]] bool SubtreeContainsJoin(const LogicalPlanNode* node) noexcept;

[[nodiscard]] size_t CountPhysicalSeqScans(
    const PhysicalPlanNode* node) noexcept;

// Retroactively marks leaf `SEQ_SCAN` / `INDEX_SCAN` nodes beneath unary
// order-preserving streaming chains (including `INDEX_NESTED_LOOP_JOIN` outer
// inputs) as `preserve_order = true` when a parent (`StreamAgg`,
// `SortedDistinct`, `MergeJoin`, `IndexNestedLoopJoin`) relies on native order.
void MarkSubtreePreserveOrder(PhysicalPlanNode* node) noexcept;

// Unified leaf access-path search (`SeqScan` / `Columnar` / `IndexScan` /
// `MultiIndexScan`), `SORT` elimination, and `LIMIT`/`TopN` fusion, defined
// in `physical_scan_candidates.cpp`.
[[nodiscard]] Result<LoweredPlan> LowerGetLeaf(
    const LogicalGet& get, const LogicalFilter* enclosing_filter,
    const OrderSpec& required_order, std::optional<double> enclosing_limit_rows,
    const planner_detail::LowerContext& lctx, bool zero_output_cols = false);

[[nodiscard]] Result<LoweredPlan> LowerSortNode(
    const LogicalSort& sort, std::optional<double> enclosing_limit_rows,
    const planner_detail::LowerContext& lctx);

[[nodiscard]] Result<LoweredPlan> LowerLimitNode(
    const LogicalLimit& lim, const OrderSpec& required_order,
    std::optional<double> enclosing_limit_rows,
    const planner_detail::LowerContext& lctx, bool zero_output_cols = false);

// Shared expression/projection inspection helpers for sidecar scan candidate
// matchers (defined in `physical_scan_candidates.cpp`, consumed by vector,
// BM25, and trigram candidate builders).
[[nodiscard]] bool BoundExprHasLocalColumnRef(const BoundExpr& expr) noexcept;
[[nodiscard]] bool BoundExprHasVolatileOrSubquery(
    const BoundExpr& expr) noexcept;
[[nodiscard]] const BoundExpr* ResolveSingleProjRef(
    const BoundExpr* expr, const LogicalProjection* proj) noexcept;

// Native HNSW Vector (`USING hnsw`) Top-K candidate builder (defined in
// `physical_vector_candidates.cpp`).
[[nodiscard]] Result<std::optional<LoweredPlan>> TryBuildVectorIndexCandidate(
    const LogicalLimit& lim, const LogicalSort& fused_sort,
    const LogicalProjection* strip_proj, std::optional<int64_t> const_limit,
    std::optional<int64_t> const_offset,
    const planner_detail::LowerContext& lctx);

// Native BM25 Full-Text (`USING bm25`) candidate builders & tokenizer-pinning
// rewriters (defined in `physical_bm25_candidates.cpp`).
[[nodiscard]] std::unique_ptr<BoundExpr> RewriteBm25MatchForTableTokenizers(
    const BoundExpr* pred, const TableCatalogEntry& table,
    const ankerl::unordered_dense::map<ColumnBinding, uint32_t>&
        get_binding_to_col,
    uint64_t snapshot_read_ts);

[[nodiscard]] Result<std::optional<LoweredPlan>> TryBuildBm25FilterCandidate(
    const LogicalGet& get, const LogicalFilter& enclosing_filter,
    const OrderSpec& required_order, const planner_detail::LowerContext& lctx,
    bool zero_output_cols);

[[nodiscard]] Result<std::optional<LoweredPlan>> TryBuildBm25TopKCandidate(
    const LogicalLimit& lim, const LogicalSort& fused_sort,
    const LogicalProjection* strip_proj, std::optional<int64_t> const_limit,
    std::optional<int64_t> const_offset,
    const planner_detail::LowerContext& lctx);

// Rewrites `bm25_match(...)` and `bm25_score(...)` expressions referencing a
// non-`STANDARD` BM25 index beneath `child` into internal tokenizer-pinned
// `__bm25_match_tok` / `__bm25_score_tok` calls so `Projection`, `Sort`, and
// `TopN` fallback paths preserve exact tokenizer plan invariance. Returns
// `nullptr` when no rewrite is needed.
[[nodiscard]] std::unique_ptr<BoundExpr> RewriteBm25CallsOverLogicalChild(
    const BoundExpr* expr, const LogicalPlanNode* child,
    uint64_t snapshot_read_ts);

// Native Trigram (`USING trigram`) candidate builders for `LIKE`/`ILIKE`/
// `~`/`~*` filter scans and `similarity()` filter / Top-K scans, defined in
// `physical_trigram_candidates.cpp`.
[[nodiscard]] Result<std::optional<LoweredPlan>> TryBuildTrigramFilterCandidate(
    const LogicalGet& get, const LogicalFilter& enclosing_filter,
    const OrderSpec& required_order, const planner_detail::LowerContext& lctx,
    bool zero_output_cols);

[[nodiscard]] Result<std::optional<LoweredPlan>> TryBuildTrigramTopKCandidate(
    const LogicalLimit& lim, const LogicalSort& sort,
    const LogicalProjection* strip_proj, uint64_t limit_val,
    uint64_t offset_val, const planner_detail::LowerContext& lctx);

// Inline transactional GIN (`USING gin`) candidate builder for JSONB `@>`,
// `<@`, `?`, `?|`, and `?&` filter scans (plain, expression, and partial GIN),
// defined in `physical_gin_candidates.cpp`.
[[nodiscard]] Result<std::optional<LoweredPlan>> TryBuildGinFilterCandidate(
    const LogicalGet& get, const LogicalFilter& enclosing_filter,
    const OrderSpec& required_order, const planner_detail::LowerContext& lctx,
    bool zero_output_cols);

// Native Spatial STR-Tree (`USING gist` / `USING rtree`) filter DNF and
// Euclidean/Spherical KNN Top-K candidate builders, defined in
// `physical_spatial_candidates.cpp`.
[[nodiscard]] Result<std::optional<LoweredPlan>> TryBuildSpatialFilterCandidate(
    const LogicalGet& get, const LogicalFilter& enclosing_filter,
    const OrderSpec& required_order, const planner_detail::LowerContext& lctx,
    bool zero_output_cols);

[[nodiscard]] Result<std::optional<LoweredPlan>> TryBuildSpatialKnnCandidate(
    const LogicalLimit& lim, const LogicalSort& fused_sort,
    const LogicalProjection* strip_proj, std::optional<int64_t> const_limit,
    std::optional<int64_t> const_offset,
    const planner_detail::LowerContext& lctx);

[[nodiscard]] bool IsPushableSpatialZoneMapPredicate(
    const BoundExpr* expr) noexcept;

// Row locking (`FOR UPDATE`/`SHARE` + EPQ) and DML (`INSERT`/`UPDATE`/`DELETE`)
// lowering, defined in `physical_dml_lowering.cpp`.
[[nodiscard]] Result<LoweredPlan> LowerLockRowsNode(
    const LogicalLockRows& lr, const OrderSpec& required_order,
    std::optional<double> enclosing_limit_rows,
    const planner_detail::LowerContext& lctx);

[[nodiscard]] Result<LoweredPlan> LowerInsertNode(
    const LogicalInsert& ins, const planner_detail::LowerContext& lctx);

[[nodiscard]] Result<LoweredPlan> LowerUpdateNode(
    const LogicalUpdate& upd, const planner_detail::LowerContext& lctx);

[[nodiscard]] Result<LoweredPlan> LowerDeleteNode(
    const LogicalDelete& del, const planner_detail::LowerContext& lctx);

// Five-way join algorithm selection (`HashJoin` / `MergeJoin` / `RangeJoin` /
// `IndexNestedLoopJoin` / `NestedLoopJoin`), defined in
// `physical_join_lowering.cpp`.
[[nodiscard]] Result<LoweredPlan> LowerJoinNode(
    const LogicalJoin& join, const OrderSpec& required_order,
    std::optional<double> enclosing_limit_rows,
    const planner_detail::LowerContext& lctx);

// Ordered aggregate (`StreamAgg` vs `HashAgg`, `Index-Only MIN/MAX`) and
// `SortedDistinct` selection, defined in `physical_ordered_agg.cpp`.
[[nodiscard]] Result<LoweredPlan> OptimizeAggregateNode(
    const LogicalAggregate& agg, const OrderSpec& required_order,
    std::optional<double> enclosing_limit_rows,
    const planner_detail::LowerContext& lctx);

[[nodiscard]] Result<LoweredPlan> OptimizeDistinctNode(
    const LogicalDistinct& dist, const OrderSpec& required_order,
    std::optional<double> enclosing_limit_rows,
    const planner_detail::LowerContext& lctx);

// Post-lowering HashJoin -> probe-scan Runtime Bloom/MinMax Filter pushdown,
// defined in `runtime_filter_pushdown.cpp`.
void AttachRuntimeFilters(PhysicalPlanNode* root);

// Read-only Runtime Filter scan + hash-probe savings estimator for a candidate
// physical `HashJoin` orientation (`build_node` -> `probe_node`), reusing the
// exact probe-key tracer and `ShouldSkipRuntimeFilterForTarget` filter used by
// `AttachRuntimeFilters`. Defined in `runtime_filter_pushdown.cpp`.
[[nodiscard]] double EstimatePhysicalHashJoinRfSavings(
    JoinType phys_join_type, bool output_build_first, bool spilled,
    const PhysicalPlanNode& build_node, const PhysicalPlanNode& probe_node,
    const std::vector<std::unique_ptr<BoundExpr>>& build_keys,
    const std::vector<std::unique_ptr<BoundExpr>>& probe_keys,
    const planner_detail::SlotMap& probe_slots,
    const std::vector<bool>& null_safe_keys,
    const LogicalColumnStatMap& build_stats,
    const LogicalColumnStatMap& probe_stats, const OptimizerContext& ctx);

}  // namespace rocksql::physical_opt_detail
