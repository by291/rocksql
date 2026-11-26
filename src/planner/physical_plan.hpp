#pragma once

// =============================================================================
// planner/physical_plan.hpp — Physical Execution Plan Tree
// =============================================================================
//
// Lowered 1:1 from an optimized `LogicalPlanNode` tree by
// `Planner::CreatePhysicalPlan`. Consumed by `PipelineBuilder` / `Session` in
// Task 8 to construct push-based vectorized execution pipelines.
// =============================================================================

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "binder/bound_expr.hpp"
#include "catalog/catalog_types.hpp"
#include "planner/logical_plan.hpp"

namespace rocksql {

// Discriminator for physical plan nodes in M1.
enum class PhysicalPlanKind {
  SEQ_SCAN,
  VALUES,
  FILTER,
  PROJECTION,
  INSERT
};

// Base class for all physical plan nodes. Each node carries its output
// `schema` and ordered child physical plans.
struct PhysicalPlanNode {
  PhysicalPlanKind kind;
  std::vector<ColumnSchema> schema;
  std::vector<std::unique_ptr<PhysicalPlanNode>> children;

  PhysicalPlanNode(PhysicalPlanKind k, std::vector<ColumnSchema> out_schema)
      : kind(k), schema(std::move(out_schema)) {}
  virtual ~PhysicalPlanNode() = default;

  PhysicalPlanNode(const PhysicalPlanNode&) = delete;
  PhysicalPlanNode& operator=(const PhysicalPlanNode&) = delete;
  PhysicalPlanNode(PhysicalPlanNode&&) = delete;
  PhysicalPlanNode& operator=(PhysicalPlanNode&&) = delete;
};

// Sequential table scan decoding only `projected_col_indices` from `RowCodec`.
struct PhysicalSeqScanNode : PhysicalPlanNode {
  std::shared_ptr<const TableCatalogEntry> table;
  std::vector<uint32_t> projected_col_indices;

  PhysicalSeqScanNode(std::shared_ptr<const TableCatalogEntry> tbl,
                      std::vector<uint32_t> col_indices,
                      std::vector<ColumnSchema> out_schema)
      : PhysicalPlanNode(PhysicalPlanKind::SEQ_SCAN, std::move(out_schema)),
        table(std::move(tbl)),
        projected_col_indices(std::move(col_indices)) {}
};

// Inline scalar row source for `INSERT VALUES` and table-less `SELECT`.
struct PhysicalValuesNode : PhysicalPlanNode {
  std::vector<std::vector<std::unique_ptr<BoundExpr>>> rows;

  PhysicalValuesNode(std::vector<ColumnSchema> out_schema,
                     std::vector<std::vector<std::unique_ptr<BoundExpr>>> r)
      : PhysicalPlanNode(PhysicalPlanKind::VALUES, std::move(out_schema)),
        rows(std::move(r)) {}
};

// Vectorized selection filter using `predicate` (three-valued TRUE-only pass).
struct PhysicalFilterNode : PhysicalPlanNode {
  std::unique_ptr<BoundExpr> predicate;

  PhysicalFilterNode(std::unique_ptr<BoundExpr> pred,
                     std::vector<ColumnSchema> out_schema,
                     std::unique_ptr<PhysicalPlanNode> child)
      : PhysicalPlanNode(PhysicalPlanKind::FILTER, std::move(out_schema)),
        predicate(std::move(pred)) {
    children.push_back(std::move(child));
  }
};

// Vectorized expression evaluator projecting `expressions` into `schema`.
struct PhysicalProjectionNode : PhysicalPlanNode {
  std::vector<std::unique_ptr<BoundExpr>> expressions;

  PhysicalProjectionNode(std::vector<std::unique_ptr<BoundExpr>> exprs,
                         std::vector<ColumnSchema> out_schema,
                         std::unique_ptr<PhysicalPlanNode> child)
      : PhysicalPlanNode(PhysicalPlanKind::PROJECTION, std::move(out_schema)),
        expressions(std::move(exprs)) {
    children.push_back(std::move(child));
  }
};

// Table insertion sink enforcing NOT NULL / PK uniqueness and buffering writes
// into the active `Transaction`.
struct PhysicalInsertNode : PhysicalPlanNode {
  std::shared_ptr<const TableCatalogEntry> table;
  std::vector<uint32_t> column_indices;

  PhysicalInsertNode(std::shared_ptr<const TableCatalogEntry> tbl,
                     std::vector<uint32_t> col_indices,
                     std::unique_ptr<PhysicalPlanNode> child)
      : PhysicalPlanNode(PhysicalPlanKind::INSERT, {}),
        table(std::move(tbl)),
        column_indices(std::move(col_indices)) {
    children.push_back(std::move(child));
  }
};

}  // namespace rocksql
