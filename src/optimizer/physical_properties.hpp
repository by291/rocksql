#pragma once

// =============================================================================
// optimizer/physical_properties.hpp — OrderSpec, Interesting Orders & Properties
// =============================================================================
//
// Models physical ordering guarantees (`OrderSpec`) and supporting logical
// facts (`EquivalenceClassSet`, `constant_bindings`, `non_null_bindings`) in
// logical `ColumnBinding` space so `PhysicalPlanner` can:
//
//   1. Push required orderings (`OrderSpec`) top-down from `LogicalSort` and
//      `PhysicalMergeJoin` candidates to leaf scans (`LogicalGet` /
//      `LogicalIndexScan`) across `Projection`, `Subquery`, `Filter`, `Limit`,
//      `LockRows`, and outer-preserving `IndexNestedLoopJoin`.
//   2. Derive and propagate bottom-up `PhysicalProperties` from PK-ordered
//      `PhysicalSeqScan`, `FORWARD`/`BACKWARD` `PhysicalIndexScan` (including
//      single-column unique `0x00`/`0x01` partition alignment and conservative
//      multi-column nullable unique safety), `Filter`, `Projection`,
//      `Subquery`, `INLJ`, `Sort`, and `MergeJoin`.
//   3. Decide soundly whether a child's `PhysicalProperties` satisfies a
//      required `OrderSpec` (`OrderSatisfies`), skipping constant columns,
//      honoring same-type equivalence classes (`a = b`), and ignoring
//      `NULLS FIRST` vs `NULLS LAST` strictly on provably non-NULL columns.
// =============================================================================

#include <cstddef>
#include <limits>
#include <optional>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr.hpp"
#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "optimizer/equivalence_class.hpp"
#include "planner/logical_plan.hpp"
#include "planner/physical_plan.hpp"

namespace rocksql {

// One key component in an ordering specification (logical `ColumnBinding`
// space, invariant across column pruning and slot shifts).
struct OrderKey {
  ColumnBinding binding;
  bool is_desc = false;
  bool nulls_first = false;
};

// Ordered sequence of `OrderKey`s representing either a top-down required
// ordering or a bottom-up provided ordering.
//
// When used as a top-down required ordering, `strict_prefix_count` controls how
// many leading entries of `keys` require exact order, direction, and NULL
// placement (defaults to all keys). Any trailing entries in
// `[strict_prefix_count, keys.size())` are grouping-order keys (pushed by
// `StreamAgg` / `SortedDistinct`) satisfied by ANY permutation, ANY direction,
// and ANY NULL placement on the immediately following keys of `provided.order`.
struct OrderSpec {
  std::vector<OrderKey> keys;
  size_t strict_prefix_count = std::numeric_limits<size_t>::max();

  [[nodiscard]] bool Empty() const noexcept { return keys.empty(); }
  [[nodiscard]] size_t Size() const noexcept { return keys.size(); }
};

// Bottom-up physical guarantees delivered by a lowered physical subtree,
// expressed in the corresponding `LogicalPlanNode::bindings` space.
struct PhysicalProperties {
  OrderSpec order;
  EquivalenceClassSet eq_classes;
  ankerl::unordered_dense::set<ColumnBinding> constant_bindings;
  ankerl::unordered_dense::set<ColumnBinding> non_null_bindings;
};

// -----------------------------------------------------------------------------
// Sound Order Satisfaction & Equivalence Helpers
// -----------------------------------------------------------------------------

// Returns `true` iff `b` (or any binding EC-equivalent to `b`) is guaranteed to
// hold a single constant value across all output rows of `props`.
[[nodiscard]] bool IsBindingConstantInProps(const PhysicalProperties& props,
                                            ColumnBinding b) noexcept;

// Returns `true` iff `b` (or any binding EC-equivalent to `b`) is guaranteed
// non-NULL across all output rows of `props`.
[[nodiscard]] bool IsBindingNonNullInProps(const PhysicalProperties& props,
                                           ColumnBinding b) noexcept;

// Returns `true` iff `provided` soundly guarantees every key in `required`:
//   - Constant columns (and their EC equivalents) are skipped on both sides.
//   - Duplicate or EC-equivalent keys already matched earlier in `required`
//     are automatically satisfied (ties on key `k` imply ties on `k' == k`).
//   - Binding match accepts `prov.binding == req.binding` or
//     `provided.eq_classes.AreEquivalent(...)`.
//   - Direction must match strictly (`prov.is_desc == req.is_desc`).
//   - NULL ordering must match (`prov.nulls_first == req.nulls_first`) unless
//     either `req.binding` or `prov.binding` is provably non-NULL.
[[nodiscard]] bool OrderSatisfies(const PhysicalProperties& provided,
                                  const OrderSpec& required) noexcept;

// Returns `true` iff `provided` soundly satisfies a `LogicalWindow`'s
// `(partition_by, order_by)` requirement without an additional `PhysicalSort`:
//   - Constant/parameter expressions and EC-constant bindings are skipped.
//   - Remaining distinct `partition_by` direct column bindings must appear as
//     the leading non-constant prefix of `provided.order` in ANY permutation,
//     ANY direction (`ASC`/`DESC`), and ANY NULL placement.
//   - `order_by` items must then match the immediately following keys in
//     `provided.order` in exact order, exact direction, and exact NULL order
//     (unless provably non-NULL), skipping any key constant or already
//     EC-equivalent to an earlier partition or order key.
//   - Returns `false` if any non-constant `partition_by` or `order_by` item is
//     a general computed expression (e.g. `a + 1`).
[[nodiscard]] bool WindowOrderSatisfied(
    const PhysicalProperties& provided,
    const std::vector<std::unique_ptr<BoundExpr>>& partition_by,
    const std::vector<BoundOrderByItem>& order_by) noexcept;

// Builds a top-down required `OrderSpec` to push into a `LogicalWindow`'s
// child so leaf scans (`SeqScan` / `IndexScan` / `BACKWARD` scan) can align
// their ordering with the window and eliminate the window's `PhysicalSort`:
//   - When both `partition_by` and `order_by` are empty (`OVER ()`), forwards
//     `parent_req` directly if every key references a child binding (not the
//     window's own output `table_index`).
//   - Otherwise emits direct `partition_by` bindings (aligning permutation &
//     direction with `parent_req` when possible, defaulting to `ASC NULLS LAST`)
//     followed by `order_by` keys. Returns empty `OrderSpec` if any key is a
//     computed expression.
[[nodiscard]] OrderSpec BuildWindowRequiredOrder(
    uint64_t window_table_index,
    const std::vector<std::unique_ptr<BoundExpr>>& partition_by,
    const std::vector<BoundOrderByItem>& order_by,
    const OrderSpec& parent_req);

// -----------------------------------------------------------------------------
// Top-Down Required Order Conversion & Mapping
// -----------------------------------------------------------------------------

// Converts `LogicalSort::order_by` items into a required `OrderSpec` when every
// item is either a direct `BoundColumnRefExpr` (with valid binding) or a
// non-volatile `BoundConstantExpr` / `BoundParamExpr` (skipped as constant).
// Returns `std::nullopt` if any item is a general computed expression (e.g.
// `a + 1` or a cast) that cannot be satisfied by raw column ordering alone.
[[nodiscard]] std::optional<OrderSpec> OrderSpecFromOrderByItems(
    const std::vector<BoundOrderByItem>& items);

// Maps a parent's `required` order backward through `LogicalProjection` into
// child `ColumnBinding` space. Returns an empty `OrderSpec` if any required key
// references a computed non-column expression (since a sort cannot be avoided).
[[nodiscard]] OrderSpec MapRequiredOrderThroughProjection(
    const LogicalProjection& proj, const OrderSpec& required);

// Maps a parent's `required` order positionally backward through
// `LogicalSubquery` (`sub.bindings[i] -> child.bindings[i]`).
[[nodiscard]] OrderSpec MapRequiredOrderThroughSubquery(
    const LogicalSubquery& sub, const OrderSpec& required);

// Maps a parent's `required` order to the outer child of an INLJ when every
// key in `required` references the outer child's bindings. Returns an empty
// `OrderSpec` if any key references the inner child.
[[nodiscard]] OrderSpec MapRequiredOrderThroughInljOuter(
    const LogicalIndexNestedLoopJoin& inlj, const OrderSpec& required);

// Pure overload mapping `required` to an INLJ outer child directly from its
// `outer_bindings` without requiring a `LogicalIndexNestedLoopJoin` node.
[[nodiscard]] OrderSpec MapRequiredOrderThroughInljOuter(
    const OrderSpec& required,
    const std::vector<ColumnBinding>& outer_bindings);

// -----------------------------------------------------------------------------
// Bottom-Up Property Derivation & Propagation
// -----------------------------------------------------------------------------

// Derives properties for `PhysicalSeqScanNode` lowered from `LogicalGet`:
//   - Tables with an explicit user Primary Key (`!has_hidden_rowid`) emit
//     `pk_col_indices` in `ASC NULLS LAST` order (maximal projected prefix),
//     with all catalog `NOT NULL` and PK columns in `non_null_bindings`.
[[nodiscard]] PhysicalProperties DeriveSeqScanProperties(const LogicalGet& get);

// Derives `PhysicalProperties` for `LogicalMultiIndexScan`: exposes PK
// `ASC NULLS LAST` when `!table.has_hidden_rowid && !table.pk_col_indices.empty()`
// (stopping on any pruned leading PK column), valid in both PK-merge and
// `work_mem` SeqScan fallback modes.
[[nodiscard]] PhysicalProperties DeriveMultiIndexScanProperties(
    const LogicalMultiIndexScan& scan);

// Pure overload deriving `MultiIndexScan` physical properties directly from
// catalog table metadata, projected columns, and output bindings (preserving
// PK ascending order and NOT NULL constraints without requiring a
// `LogicalMultiIndexScan` node).
[[nodiscard]] PhysicalProperties DeriveMultiIndexScanProperties(
    const TableCatalogEntry& table,
    const std::vector<uint32_t>& projected_col_indices,
    const std::vector<ColumnBinding>& bindings);

// Derives properties for `PhysicalIndexScanNode` over `table` and `spec`:
//   - Emits `OrderKey`s for single-partition scans (PK, non-unique secondary
//     index + trailing PK tie-breakers, all-non-NULL multi-column unique index,
//     or single-column unique index with `unique_nulls_first`).
//   - Conservatively emits empty `order` for multi-column unique indexes whose
//     `0x00` NULL partition may be scanned.
//   - Records single-range `eq_prefix_exprs` columns in `constant_bindings` and
//     `non_null_bindings` (skipping pruned constant prefix columns cleanly so
//     `WHERE a = 5 ORDER BY b` still exposes `b`'s ordering).
[[nodiscard]] PhysicalProperties DeriveIndexScanProperties(
    const TableCatalogEntry& table, const IndexScanSpec& spec,
    const std::vector<uint32_t>& projected_col_indices,
    const std::vector<ColumnBinding>& bindings);

// Propagates `child_props` through `LogicalFilter`, preserving `order` while
// adding `col = const/param` to `constant_bindings`, same-type `col_a = col_b`
// to `eq_classes`, and 3VL null-rejected columns (`RejectsNulls`) to
// `non_null_bindings`.
[[nodiscard]] PhysicalProperties PropagateFilterProperties(
    const PhysicalProperties& child_props, const BoundExpr* predicate);

// Propagates `child_props` forward through `LogicalProjection::expressions`,
// mapping direct `BoundColumnRefExpr` outputs (and merging duplicate references
// to the same child binding into `eq_classes`) and marking constant/parameter
// projections in `constant_bindings`.
[[nodiscard]] PhysicalProperties PropagateProjectionProperties(
    const PhysicalProperties& child_props, const LogicalProjection& proj);

// Propagates `child_props` positionally through `LogicalSubquery`
// (`child.bindings[i] -> sub.bindings[i]`).
[[nodiscard]] PhysicalProperties PropagateSubqueryProperties(
    const PhysicalProperties& child_props, const LogicalSubquery& sub);

// Propagates outer-child properties through `LogicalIndexNestedLoopJoin`
// (`INNER`/`LEFT`/`SEMI`/`ANTI`), keeping outer ordering intact and never
// leaking nullable inner-side constants/non-NULLs or cross-side ECs.
[[nodiscard]] PhysicalProperties PropagateInljProperties(
    const PhysicalProperties& outer_props, JoinType join_type);

// Derives output properties for an emitted `PhysicalSortNode`, retaining all
// child `eq_classes`, `constant_bindings`, and `non_null_bindings` while
// setting `order` to the leading prefix of direct column keys in `order_by`.
[[nodiscard]] PhysicalProperties DeriveSortProperties(
    const PhysicalProperties& child_props,
    const std::vector<BoundOrderByItem>& order_by);

// Derives output properties for a `PhysicalMergeJoinNode` over logical
// `left_keys`, `right_keys`, and `key_order_specs`:
//   - `INNER`: merges left & right constants/non-NULLs/ECs plus `l_k == r_k`
//     (and marks join keys non-NULL), emitting `key_order_specs` order.
//   - `LEFT` / `SEMI` / `ANTI`: preserves ONLY left-side constants/non-NULLs/
//     ECs and emits `key_order_specs` order on `left_keys` (never leaking right
//     nullability or cross-side ECs).
//   - `RIGHT`: preserves ONLY right-side constants/non-NULLs/ECs and emits
//     `key_order_specs` order on `right_keys`.
//   - `FULL`: conservatively returns empty `PhysicalProperties{}` (unmatched
//     right rows with NULL left keys interleave with matched rows).
[[nodiscard]] PhysicalProperties PropagateMergeJoinProperties(
    JoinType join_type, const PhysicalProperties& left_props,
    const PhysicalProperties& right_props,
    const std::vector<std::unique_ptr<BoundExpr>>& left_keys,
    const std::vector<std::unique_ptr<BoundExpr>>& right_keys,
    const std::vector<MergeKeyOrder>& key_order_specs);

// -----------------------------------------------------------------------------
// Streaming Ordered Aggregation (`StreamAgg`) & `SortedDistinct` Helpers
// -----------------------------------------------------------------------------

// Returns `true` iff `provided` soundly groups every non-constant key in
// `group_by` contiguously without an intervening `PhysicalSort`:
//   - Constant/parameter expressions and `provided.constant_bindings` are
//     skipped.
//   - Any non-constant `group_by` expression that is NOT a direct valid
//     `BoundColumnRefExpr` returns `false`.
//   - Remaining distinct (modulo `provided.eq_classes`) bindings must match a
//     leading non-constant prefix of `provided.order` in ANY permutation, ANY
//     direction, and ANY NULL placement.
//   - When `out_perm != nullptr`, populates a permutation of
//     `0 .. group_by.size() - 1` ordered by matched prefix position (followed by
//     any constant/duplicate slots).
[[nodiscard]] bool GroupByOrderSatisfied(
    const PhysicalProperties& provided,
    const std::vector<std::unique_ptr<BoundExpr>>& group_by,
    std::vector<size_t>* out_perm = nullptr,
    std::vector<OrderKey>* out_matched_keys = nullptr) noexcept;

// Builds a top-down required `OrderSpec` to push into `LogicalAggregate`'s
// child for `PhysicalStreamAggNode`:
//   - Returns empty `OrderSpec` if `agg.group_by.empty()` or any non-constant
//     `group_by` expression is not a direct valid `BoundColumnRefExpr`.
//   - Aligns leading strict prefix keys with `parent_req` (mapping output
//     `agg.bindings[i]` -> child `group_by[i]` binding and preserving exact
//     `(is_desc, nulls_first)`), then appends remaining distinct non-constant
//     `group_by` bindings as unordered grouping tail (`strict_prefix_count =
//     parent_matched`).
[[nodiscard]] OrderSpec BuildGroupByRequiredOrder(const LogicalAggregate& agg,
                                                  const OrderSpec& parent_req);

// Propagates `child_props` through `PhysicalStreamAggNode`, remapping matched
// leading child order keys into `agg.bindings[0 .. group_by.size() - 1]` with
// exact `(is_desc, nulls_first)` plus `constant_bindings`, `non_null_bindings`,
// and `eq_classes` on group-by output bindings.
[[nodiscard]] PhysicalProperties PropagateStreamAggProperties(
    const PhysicalProperties& child_props, const LogicalAggregate& agg);

// Returns `true` iff `provided` soundly groups every non-constant binding in
// `output_bindings` contiguously (in ANY permutation, direction, and NULL
// placement) so `PhysicalSortedDistinct` can deduplicate in O(1) memory.
[[nodiscard]] bool DistinctOrderSatisfied(
    const PhysicalProperties& provided,
    const std::vector<ColumnBinding>& output_bindings) noexcept;

// Builds a top-down required `OrderSpec` for `LogicalDistinct`'s child:
// aligns leading strict keys with `parent_req` and appends remaining distinct
// `output_bindings` as an unordered grouping tail.
[[nodiscard]] OrderSpec BuildDistinctRequiredOrder(
    const std::vector<ColumnBinding>& output_bindings,
    const OrderSpec& parent_req);

// Propagates `child_props` through `PhysicalSortedDistinctNode` verbatim.
[[nodiscard]] PhysicalProperties PropagateSortedDistinctProperties(
    const PhysicalProperties& child_props);

}  // namespace rocksql
