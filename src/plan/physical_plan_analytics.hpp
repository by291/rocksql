#pragma once

// =============================================================================
// plan/physical_plan_analytics.hpp — Physical Agg, Sort, Window & CTE Nodes
// =============================================================================
//
// Declares analytical, ordering, duplicate-elimination, time-series gapfill,
// and CTE / recursive-union physical plan nodes:
//   - `HASH_AGG`, `STREAM_AGG`
//   - `SORT`, `TOP_N`, `LIMIT`, `PARTITIONED_TOP_N`
//   - `WINDOW`, `GAPFILL`
//   - `DISTINCT`, `SORTED_DISTINCT`
//   - `CTE_ANCHOR`, `CTE_SCAN`, `RECURSIVE_UNION`, `WORK_TABLE_SCAN`
//
// Depends strictly on `physical_plan_base.hpp`, `physical_expr.hpp`, and
// `plan_types.hpp` (zero scan/join/DML/catalog-virtual dependencies).
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "common/types/type.hpp"
#include "plan/physical_expr.hpp"
#include "plan/physical_plan_base.hpp"
#include "plan/plan_types.hpp"

namespace rocksql {

// Hash-based grouping & aggregation physical breaker (`group_by` and
// `aggregates` evaluate against `children[0]->schema`).
// Emits `[group_by..., aggregates..., grouping_funcs...]`.
struct PhysicalHashAggNode : PhysicalPlanNode {
  std::vector<std::unique_ptr<PhysicalExpr>> group_by;
  std::vector<PhysicalAggSpec> aggregates;
  std::vector<std::vector<size_t>> grouping_sets;
  std::vector<std::vector<size_t>> grouping_func_args;

  PhysicalHashAggNode(std::vector<std::unique_ptr<PhysicalExpr>> gb,
                      std::vector<PhysicalAggSpec> aggs,
                      std::vector<ColumnSchema> out_schema,
                      std::unique_ptr<PhysicalPlanNode> child,
                      std::vector<std::vector<size_t>> gsets = {},
                      std::vector<std::vector<size_t>> gfuncs = {})
      : PhysicalPlanNode(PhysicalPlanKind::HASH_AGG, std::move(out_schema)),
        group_by(std::move(gb)),
        aggregates(std::move(aggs)),
        grouping_sets(std::move(gsets)),
        grouping_func_args(std::move(gfuncs)) {
    children.push_back(std::move(child));
  }
};

// Streaming ordered grouping & aggregation physical operator (zero pipeline
// breaker, O(1) memory per group). Expects `children[0]` to deliver input rows
// ordered by a permutation of `group_by` (`key_order_perm` / `key_order_specs`)
// and emits `[group_by..., aggregates...]` on-the-fly at each group boundary
// plus the final open group in `Drain()`.
struct PhysicalStreamAggNode : PhysicalPlanNode {
  std::vector<std::unique_ptr<PhysicalExpr>> group_by;
  std::vector<PhysicalAggSpec> aggregates;
  std::vector<size_t> key_order_perm;
  std::vector<MergeKeyOrder> key_order_specs;

  PhysicalStreamAggNode(std::vector<std::unique_ptr<PhysicalExpr>> gb,
                        std::vector<PhysicalAggSpec> aggs,
                        std::vector<ColumnSchema> out_schema,
                        std::unique_ptr<PhysicalPlanNode> child,
                        std::vector<size_t> order_perm = {},
                        std::vector<MergeKeyOrder> order_specs = {})
      : PhysicalPlanNode(PhysicalPlanKind::STREAM_AGG, std::move(out_schema)),
        group_by(std::move(gb)),
        aggregates(std::move(aggs)),
        key_order_perm(std::move(order_perm)),
        key_order_specs(std::move(order_specs)) {
    children.push_back(std::move(child));
  }
};

// Blocking sort physical breaker (`order_by` keys evaluate against
// `children[0]->schema`).
struct PhysicalSortNode : PhysicalPlanNode {
  std::vector<PhysicalOrderByItem> order_by;

  PhysicalSortNode(std::vector<PhysicalOrderByItem> items,
                   std::unique_ptr<PhysicalPlanNode> child)
      : PhysicalPlanNode(PhysicalPlanKind::SORT, child->schema),
        order_by(std::move(items)) {
    children.push_back(std::move(child));
  }
};

// Bounded heap sort fusing `LIMIT` (+ optional `OFFSET`) with `SORT` so at most
// `offset + limit` rows are retained in memory (falling back to external
// `SortState` when `work_mem` is exceeded or `offset + limit` is unbounded).
struct PhysicalTopNNode : PhysicalPlanNode {
  std::vector<PhysicalOrderByItem> order_by;
  std::unique_ptr<PhysicalExpr> limit;
  std::unique_ptr<PhysicalExpr> offset;

  PhysicalTopNNode(std::vector<PhysicalOrderByItem> items,
                   std::unique_ptr<PhysicalExpr> lim,
                   std::unique_ptr<PhysicalExpr> off,
                   std::unique_ptr<PhysicalPlanNode> child)
      : PhysicalPlanNode(PhysicalPlanKind::TOP_N, child->schema),
        order_by(std::move(items)),
        limit(std::move(lim)),
        offset(std::move(off)) {
    children.push_back(std::move(child));
  }
};

// Streaming LIMIT / OFFSET slicing operator carrying optional `INT8`-coerced
// scalar expressions evaluated once at pipeline startup.
struct PhysicalLimitNode : PhysicalPlanNode {
  std::unique_ptr<PhysicalExpr> limit;
  std::unique_ptr<PhysicalExpr> offset;

  PhysicalLimitNode(std::unique_ptr<PhysicalExpr> lim,
                    std::unique_ptr<PhysicalExpr> off,
                    std::unique_ptr<PhysicalPlanNode> child)
      : PhysicalPlanNode(PhysicalPlanKind::LIMIT, child->schema),
        limit(std::move(lim)),
        offset(std::move(off)) {
    children.push_back(std::move(child));
  }
};

// Streaming partition-by-partition window function physical operator.
// Expects its input child stream to be grouped by `partition_by` and ordered
// by `order_by` (guaranteed by either upstream index/sort order or an inserted
// `PhysicalSortNode`), appending `windows[0..m-1]` after all pass-through
// child columns.
struct PhysicalWindowNode : PhysicalPlanNode {
  std::vector<std::unique_ptr<PhysicalExpr>> partition_by;
  std::vector<PhysicalOrderByItem> order_by;
  std::vector<PhysicalWindowSpec> windows;

  PhysicalWindowNode(std::vector<std::unique_ptr<PhysicalExpr>> part_by,
                     std::vector<PhysicalOrderByItem> ord_by,
                     std::vector<PhysicalWindowSpec> win_specs,
                     std::vector<ColumnSchema> out_schema,
                     std::unique_ptr<PhysicalPlanNode> child)
      : PhysicalPlanNode(PhysicalPlanKind::WINDOW, std::move(out_schema)),
        partition_by(std::move(part_by)),
        order_by(std::move(ord_by)),
        windows(std::move(win_specs)) {
    children.push_back(std::move(child));
  }
};

// Binder-free fill strategy enum for `PhysicalGapfillNode`.
enum class PhysicalGapfillFuncKind : uint8_t {
  LOCF = 0,
  INTERPOLATE = 1,
};

// One post-aggregation fill output column evaluated by `PhysicalGapfillNode`.
struct PhysicalGapfillFillSpec {
  PhysicalGapfillFuncKind func_kind = PhysicalGapfillFuncKind::LOCF;
  bool treat_null_as_missing = true;
  std::unique_ptr<PhysicalExpr> input_expr;
  LogicalType return_type{TypeId::INVALID};
  std::string col_name;
};

// Streaming time-series gapfill operator (`time_bucket_gapfill` + `locf` /
// `interpolate`). Expects input ordered by `(group_key_col_indices,
// bucket_col_idx ASC)` and lazily emits synthetic missing buckets in O(1) RAM.
struct PhysicalGapfillNode : PhysicalPlanNode {
  uint32_t bucket_col_idx = 0;
  std::vector<uint32_t> group_key_col_indices;

  std::unique_ptr<PhysicalExpr> width_expr;
  std::unique_ptr<PhysicalExpr> start_expr;
  std::unique_ptr<PhysicalExpr> finish_expr;
  std::unique_ptr<PhysicalExpr> origin_expr;
  std::unique_ptr<PhysicalExpr> offset_expr;
  std::unique_ptr<PhysicalExpr> timezone_expr;
  bool start_exclusive = false;
  bool finish_inclusive = false;

  std::vector<PhysicalGapfillFillSpec> fill_specs;
  uint32_t num_passthrough_cols = 0;

  PhysicalGapfillNode(uint32_t bucket_col, std::vector<uint32_t> group_key_cols,
                      std::unique_ptr<PhysicalExpr> width,
                      std::unique_ptr<PhysicalExpr> start,
                      std::unique_ptr<PhysicalExpr> finish,
                      std::unique_ptr<PhysicalExpr> origin,
                      std::unique_ptr<PhysicalExpr> offset,
                      std::unique_ptr<PhysicalExpr> timezone, bool start_excl,
                      bool finish_incl,
                      std::vector<PhysicalGapfillFillSpec> fills,
                      std::vector<ColumnSchema> out_schema,
                      std::unique_ptr<PhysicalPlanNode> child)
      : PhysicalPlanNode(PhysicalPlanKind::GAPFILL, std::move(out_schema)),
        bucket_col_idx(bucket_col),
        group_key_col_indices(std::move(group_key_cols)),
        width_expr(std::move(width)),
        start_expr(std::move(start)),
        finish_expr(std::move(finish)),
        origin_expr(std::move(origin)),
        offset_expr(std::move(offset)),
        timezone_expr(std::move(timezone)),
        start_exclusive(start_excl),
        finish_inclusive(finish_incl),
        fill_specs(std::move(fills)),
        num_passthrough_cols(child != nullptr
                                 ? static_cast<uint32_t>(child->schema.size())
                                 : 0u) {
    children.push_back(std::move(child));
  }
};

// Hash-partitioned O(N log K) Top-N ranking physical breaker (`ROW_NUMBER`,
// `RANK`, `DENSE_RANK` with `rank <= K`), eliminating the global `PhysicalSort`
// and spilling seamlessly via `SortRun 0` when `work_mem` is exceeded.
struct PhysicalPartitionedTopNNode : PhysicalPlanNode {
  PartitionedTopNFunc func_kind = PartitionedTopNFunc::ROW_NUMBER;
  int64_t limit_k = 1;
  std::vector<std::unique_ptr<PhysicalExpr>> partition_by;
  std::vector<PhysicalOrderByItem> order_by;

  // When true, `children[0]` already delivers rows ordered by
  // `(partition_by, order_by)` so execution runs in O(1)-RAM streaming mode
  // (zero pipeline breaker, zero hash-partition map, preserving input order).
  bool input_presorted = false;

  PhysicalPartitionedTopNNode(
      PartitionedTopNFunc fk, int64_t k,
      std::vector<std::unique_ptr<PhysicalExpr>> part_by,
      std::vector<PhysicalOrderByItem> ord_by,
      std::vector<ColumnSchema> out_schema,
      std::unique_ptr<PhysicalPlanNode> child, bool input_presorted_in = false)
      : PhysicalPlanNode(PhysicalPlanKind::PARTITIONED_TOP_N,
                         std::move(out_schema)),
        func_kind(fk),
        limit_k(k),
        partition_by(std::move(part_by)),
        order_by(std::move(ord_by)),
        input_presorted(input_presorted_in) {
    children.push_back(std::move(child));
  }
};

// Hash-based duplicate elimination physical breaker across `children[0]->schema`.
struct PhysicalDistinctNode : PhysicalPlanNode {
  explicit PhysicalDistinctNode(std::unique_ptr<PhysicalPlanNode> child)
      : PhysicalPlanNode(PhysicalPlanKind::DISTINCT, child->schema) {
    children.push_back(std::move(child));
  }
};

// Streaming ordered duplicate elimination physical operator (zero pipeline
// breaker, O(1) memory). Expects `children[0]` to deliver rows ordered by a
// permutation of all output columns and emits the first row of each distinct
// run zero-copy while preserving input ordering.
struct PhysicalSortedDistinctNode : PhysicalPlanNode {
  explicit PhysicalSortedDistinctNode(std::unique_ptr<PhysicalPlanNode> child)
      : PhysicalPlanNode(PhysicalPlanKind::SORTED_DISTINCT, child->schema) {
    children.push_back(std::move(child));
  }
};

// Materialized CTE anchor storing `children[0]` (producer) and `children[1]`
// (consumer) in `PhysicalPlanNode::children` so telemetry, index-ts checks,
// expression visitors, and EXPLAIN traverse both subplans uniformly.
struct PhysicalCteAnchorNode : PhysicalPlanNode {
  uint64_t cte_id = 0;
  std::string cte_name;
  bool is_recursive = false;

  PhysicalCteAnchorNode(uint64_t id, std::string name, bool recursive,
                        std::unique_ptr<PhysicalPlanNode> producer,
                        std::unique_ptr<PhysicalPlanNode> consumer)
      : PhysicalPlanNode(PhysicalPlanKind::CTE_ANCHOR, consumer->schema),
        cte_id(id),
        cte_name(std::move(name)),
        is_recursive(recursive) {
    children.push_back(std::move(producer));
    children.push_back(std::move(consumer));
  }
};

// Leaf scan streaming rows from `ExecContext::cte_registry->at(cte_id)`.
struct PhysicalCteScanNode : PhysicalPlanNode {
  uint64_t cte_id = 0;
  std::string cte_name;
  std::string alias;

  PhysicalCteScanNode(uint64_t id, std::string name, std::string scan_alias,
                      std::vector<ColumnSchema> out_schema)
      : PhysicalPlanNode(PhysicalPlanKind::CTE_SCAN, std::move(out_schema)),
        cte_id(id),
        cte_name(std::move(name)),
        alias(std::move(scan_alias)) {}
};

// Lazy streaming semi-naive fixpoint operator storing `children[0]` (anchor)
// and `children[1]` (recursive term) in `PhysicalPlanNode::children`.
struct PhysicalRecursiveUnionNode : PhysicalPlanNode {
  uint64_t cte_id = 0;
  std::string cte_name;
  bool union_all = true;

  PhysicalRecursiveUnionNode(uint64_t id, std::string name, bool is_union_all,
                             std::vector<ColumnSchema> out_schema,
                             std::unique_ptr<PhysicalPlanNode> anchor,
                             std::unique_ptr<PhysicalPlanNode> recursive)
      : PhysicalPlanNode(PhysicalPlanKind::RECURSIVE_UNION,
                         std::move(out_schema)),
        cte_id(id),
        cte_name(std::move(name)),
        union_all(is_union_all) {
    children.push_back(std::move(anchor));
    children.push_back(std::move(recursive));
  }
};

// Leaf scan reading the active iteration working table from
// `ExecContext::work_table_registry->at(cte_id)`.
struct PhysicalWorkTableScanNode : PhysicalPlanNode {
  uint64_t cte_id = 0;
  std::string cte_name;
  std::string alias;

  PhysicalWorkTableScanNode(uint64_t id, std::string name,
                            std::string scan_alias,
                            std::vector<ColumnSchema> out_schema)
      : PhysicalPlanNode(PhysicalPlanKind::WORK_TABLE_SCAN,
                         std::move(out_schema)),
        cte_id(id),
        cte_name(std::move(name)),
        alias(std::move(scan_alias)) {}
};

}  // namespace rocksql
