#pragma once

// =============================================================================
// planner/logical_plan.hpp — Relational Logical Plan IR
// =============================================================================
//
// Represents high-level relational algebra trees produced from `BoundStatement`
// and transformed by rule-based optimizer passes (`OptimizeLogicalPlan`) before
// 1:1 lowering into `PhysicalPlanNode`.
//
// M1 Logical Plan Shapes:
//   - `SELECT ... FROM t [WHERE p]`:
//       `LogicalGet(t)` -> `[LogicalFilter(p)]` -> `LogicalProjection(exprs)`
//   - `SELECT exprs [WHERE p]` (no FROM):
//       `LogicalValues(1 empty row)` -> `[LogicalFilter(p)]` -> `LogicalProjection`
//   - `INSERT INTO t VALUES ...`:
//       `LogicalValues(aligned rows)` -> `LogicalInsert(t)`
// =============================================================================

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "binder/bound_expr.hpp"
#include "catalog/catalog_types.hpp"
#include "common/type.hpp"

namespace rocksql {

// Output column descriptor shared across LogicalPlan, PhysicalPlan, and
// QueryResult schemas.
struct ColumnSchema {
  std::string name;
  LogicalType type;

  bool operator==(const ColumnSchema&) const = default;
};

// Discriminator for logical plan operators.
enum class LogicalPlanKind {
  GET,
  VALUES,
  FILTER,
  PROJECTION,
  INSERT
};

// Base class for all relational logical plan nodes.
struct LogicalPlanNode {
  LogicalPlanKind kind;
  std::vector<ColumnSchema> schema;
  std::vector<std::unique_ptr<LogicalPlanNode>> children;

  LogicalPlanNode(LogicalPlanKind k, std::vector<ColumnSchema> out_schema)
      : kind(k), schema(std::move(out_schema)) {}
  virtual ~LogicalPlanNode() = default;

  LogicalPlanNode(const LogicalPlanNode&) = delete;
  LogicalPlanNode& operator=(const LogicalPlanNode&) = delete;
  LogicalPlanNode(LogicalPlanNode&&) = delete;
  LogicalPlanNode& operator=(LogicalPlanNode&&) = delete;
};

// Sequential table scan source. `projected_col_indices` holds sorted 0-based
// column indices into `table->columns`; `schema` matches those columns in order.
struct LogicalGet : LogicalPlanNode {
  std::shared_ptr<const TableCatalogEntry> table;
  std::vector<uint32_t> projected_col_indices;

  LogicalGet(std::shared_ptr<const TableCatalogEntry> tbl,
             std::vector<uint32_t> col_indices,
             std::vector<ColumnSchema> out_schema)
      : LogicalPlanNode(LogicalPlanKind::GET, std::move(out_schema)),
        table(std::move(tbl)),
        projected_col_indices(std::move(col_indices)) {}
};

// Inline scalar tuple generator (used for `INSERT VALUES` and table-less
// `SELECT`). Each row contains `schema.size()` bound scalar expressions.
struct LogicalValues : LogicalPlanNode {
  std::vector<std::vector<std::unique_ptr<BoundExpr>>> rows;

  LogicalValues(std::vector<ColumnSchema> out_schema,
                std::vector<std::vector<std::unique_ptr<BoundExpr>>> row_exprs)
      : LogicalPlanNode(LogicalPlanKind::VALUES, std::move(out_schema)),
        rows(std::move(row_exprs)) {}
};

// Row-level boolean selection filter (`predicate` must return BOOLEAN).
struct LogicalFilter : LogicalPlanNode {
  std::unique_ptr<BoundExpr> predicate;

  LogicalFilter(std::unique_ptr<BoundExpr> pred,
                std::unique_ptr<LogicalPlanNode> child)
      : LogicalPlanNode(LogicalPlanKind::FILTER, child->schema),
        predicate(std::move(pred)) {
    children.push_back(std::move(child));
  }
};

// Column expression projection (`expressions` aligned 1:1 with `schema`).
struct LogicalProjection : LogicalPlanNode {
  std::vector<std::unique_ptr<BoundExpr>> expressions;

  LogicalProjection(std::vector<std::unique_ptr<BoundExpr>> exprs,
                    std::vector<ColumnSchema> out_schema,
                    std::unique_ptr<LogicalPlanNode> child)
      : LogicalPlanNode(LogicalPlanKind::PROJECTION, std::move(out_schema)),
        expressions(std::move(exprs)) {
    children.push_back(std::move(child));
  }
};

// Sink inserting child rows into `table`. Produces 0 output columns.
struct LogicalInsert : LogicalPlanNode {
  std::shared_ptr<const TableCatalogEntry> table;
  std::vector<uint32_t> column_indices;

  LogicalInsert(std::shared_ptr<const TableCatalogEntry> tbl,
                std::vector<uint32_t> col_indices,
                std::unique_ptr<LogicalPlanNode> child)
      : LogicalPlanNode(LogicalPlanKind::INSERT, {}),
        table(std::move(tbl)),
        column_indices(std::move(col_indices)) {
    children.push_back(std::move(child));
  }
};

}  // namespace rocksql
