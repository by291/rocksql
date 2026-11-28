#pragma once

// =============================================================================
// planner/logical_plan.hpp — Relational Logical Plan IR
// =============================================================================
//
// Represents high-level relational algebra trees produced from `BoundStatement`
// and transformed by rule-based and cost-based optimizer passes
// (`OptimizeLogicalPlan`) before 1:1 lowering into `PhysicalPlanNode`.
//
// Logical Plan Shapes (M1–M3):
//   - `SELECT ... FROM t_or_join [WHERE p] [GROUP BY ...] [HAVING ...]
//                [ORDER BY ...] [LIMIT/OFFSET ...]`:
//       `Scan/Join -> [Filter(WHERE)] -> [Aggregate] -> [Filter(HAVING)]
//        -> Projection -> [Distinct] -> [Sort] -> [Top Projection] -> [Limit]`
//   - `SELECT exprs [WHERE p]` (no FROM):
//       `LogicalValues(1 empty row) -> [Filter(p)] -> Projection -> ...`
//   - `INSERT INTO t VALUES ...`:
//       `LogicalValues(aligned rows) -> LogicalInsert(t)`
//   - `UPDATE t SET ... [WHERE p]`:
//       `LogicalGet(t, full) | LogicalIndexScan(t, full) -> [LogicalFilter(p)]
//        -> LogicalUpdate(t, assignments)`
//   - `DELETE FROM t [WHERE p]`:
//       `LogicalGet(t, full) | LogicalIndexScan(t, full) -> [LogicalFilter(p)]
//        -> LogicalDelete(t)`
// =============================================================================

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "binder/bound_expr.hpp"
#include "binder/bound_stmt.hpp"
#include "catalog/catalog_types.hpp"
#include "catalog/pg_catalog_virtual.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "txn/lock_manager.hpp"

namespace rocksql {

// Output column descriptor shared across LogicalPlan, PhysicalPlan, and
// QueryResult schemas.
struct ColumnSchema {
  std::string name;
  LogicalType type;

  bool operator==(const ColumnSchema&) const = default;
};

// Inclusive or exclusive boundary value (in SQL value space) on the key column
// immediately following `IndexScanSpec::eq_prefix_values`.
struct IndexKeyBound {
  Value value;
  bool inclusive = true;

  bool operator==(const IndexKeyBound&) const = default;
};

// Access-path specification selected by the Planner/Optimizer:
//   - `index == std::nullopt`: Primary Key scan on `table->pk_col_indices`.
//   - `index.has_value()`: Secondary or unique index scan on `*index`.
//   - `eq_prefix_values`: Non-NULL constants matching leading key columns
//     `[0 .. m-1]`.
//   - `range_low` / `range_high`: Optional lower/upper bounds on key column `m`
//     expressed in SQL value space (even when `index->key_columns[m].is_desc`
//     is true; `PhysicalIndexScan` translates `DESC` bounds into bytewise
//     `[start_key, end_key)` scans).
//   - `is_point_lookup`: True iff `range_low` and `range_high` are both absent,
//     all key columns are equality-matched, and the candidate is unique
//     (PRIMARY KEY or `index->is_unique`).
//   - `is_covering`: True iff this is a secondary index scan AND every column
//     in `projected_col_indices` is present in `(index->key_columns ∪
//     table->pk_col_indices)`. Always `false` for PK scans (which already read
//     the clustered table row directly).
struct IndexScanSpec {
  std::optional<IndexCatalogEntry> index;
  std::vector<Value> eq_prefix_values;
  std::optional<IndexKeyBound> range_low;
  std::optional<IndexKeyBound> range_high;
  bool is_point_lookup = false;
  bool is_covering = false;

  bool operator==(const IndexScanSpec&) const = default;
};

// Discriminator for logical plan operators across M1–M4.
enum class LogicalPlanKind {
  GET,
  VIRTUAL_SCAN,
  INDEX_SCAN,
  TABLE_FUNC,
  VALUES,
  UNION,
  FILTER,
  PROJECTION,
  SUBQUERY,
  JOIN,
  AGGREGATE,
  SORT,
  LIMIT,
  DISTINCT,
  LOCK_ROWS,
  INSERT,
  UPDATE,
  DELETE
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

// Non-persisted virtual `pg_catalog` table scan source with pruned column
// indices into `virtual_table->columns`.
struct LogicalVirtualScan : LogicalPlanNode {
  const VirtualTable* virtual_table = nullptr;
  std::string table_name;
  std::vector<uint32_t> projected_col_indices;

  LogicalVirtualScan(const VirtualTable* vt, std::string tbl_name,
                     std::vector<uint32_t> col_indices,
                     std::vector<ColumnSchema> out_schema)
      : LogicalPlanNode(LogicalPlanKind::VIRTUAL_SCAN, std::move(out_schema)),
        virtual_table(vt),
        table_name(std::move(tbl_name)),
        projected_col_indices(std::move(col_indices)) {}
};

// Index-backed point or range scan source produced by index selection.
// `projected_col_indices` holds sorted 0-based column indices into
// `table->columns` (`[0 .. table->columns.size() - 1]` under UPDATE/DELETE).
struct LogicalIndexScan : LogicalPlanNode {
  std::shared_ptr<const TableCatalogEntry> table;
  IndexScanSpec spec;
  std::vector<uint32_t> projected_col_indices;

  LogicalIndexScan(std::shared_ptr<const TableCatalogEntry> tbl,
                   IndexScanSpec scan_spec,
                   std::vector<uint32_t> col_indices,
                   std::vector<ColumnSchema> out_schema)
      : LogicalPlanNode(LogicalPlanKind::INDEX_SCAN, std::move(out_schema)),
        table(std::move(tbl)),
        spec(std::move(scan_spec)),
        projected_col_indices(std::move(col_indices)) {}
};

// Inline scalar tuple generator (used for `INSERT VALUES`, table-less
// `SELECT`, standalone `VALUES`, and `WHERE FALSE` short-circuited empty
// relations).
struct LogicalValues : LogicalPlanNode {
  std::vector<std::vector<std::unique_ptr<BoundExpr>>> rows;

  LogicalValues(std::vector<ColumnSchema> out_schema,
                std::vector<std::vector<std::unique_ptr<BoundExpr>>> row_exprs)
      : LogicalPlanNode(LogicalPlanKind::VALUES, std::move(out_schema)),
        rows(std::move(row_exprs)) {}
};

// Table-valued function row generator (e.g., `generate_series`).
struct LogicalTableFunc : LogicalPlanNode {
  std::string func_name;
  std::vector<std::unique_ptr<BoundExpr>> args;

  LogicalTableFunc(std::string fn,
                   std::vector<std::unique_ptr<BoundExpr>> fn_args,
                   std::vector<ColumnSchema> out_schema)
      : LogicalPlanNode(LogicalPlanKind::TABLE_FUNC, std::move(out_schema)),
        func_name(std::move(fn)),
        args(std::move(fn_args)) {}
};

// Bag-union operator (`UNION ALL`) concatenating rows from `children[0]` and
// `children[1]`; set `UNION` wraps a `LogicalDistinct` above `LogicalUnion`.
struct LogicalUnion : LogicalPlanNode {
  LogicalUnion(std::vector<ColumnSchema> out_schema,
               std::unique_ptr<LogicalPlanNode> left,
               std::unique_ptr<LogicalPlanNode> right)
      : LogicalPlanNode(LogicalPlanKind::UNION, std::move(out_schema)) {
    children.push_back(std::move(left));
    children.push_back(std::move(right));
  }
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

// Derived-table or non-recursive CTE boundary wrapping an inner `SELECT`
// logical plan (`children[0]`) with its outer `alias` and renamed `schema`.
// Lowered transparently in `CreatePhysicalPlan` to `children[0]` with updated
// column names so zero extra runtime materialization occurs.
struct LogicalSubquery : LogicalPlanNode {
  std::string alias;

  LogicalSubquery(std::string sub_alias, std::vector<ColumnSchema> out_schema,
                  std::unique_ptr<LogicalPlanNode> child)
      : LogicalPlanNode(LogicalPlanKind::SUBQUERY, std::move(out_schema)),
        alias(std::move(sub_alias)) {
    children.push_back(std::move(child));
  }
};

// Binary relational join node.
// `children[0]` is left input, `children[1]` is right input. For `SEMI` and
// `ANTI`, output `schema` is `left->schema` ONLY (while `condition` still
// evaluates over `left || right` coordinates). For all other join types,
// output `schema` is `left->schema || right->schema`. `condition` is `nullptr`
// only for `JoinType::CROSS`.
struct LogicalJoin : LogicalPlanNode {
  JoinType join_type;
  std::unique_ptr<BoundExpr> condition;

  LogicalJoin(JoinType jt, std::unique_ptr<BoundExpr> cond,
              std::unique_ptr<LogicalPlanNode> left,
              std::unique_ptr<LogicalPlanNode> right)
      : LogicalPlanNode(LogicalPlanKind::JOIN,
                        JoinOutputSchema(jt, left->schema, right->schema)),
        join_type(jt),
        condition(std::move(cond)) {
    children.push_back(std::move(left));
    children.push_back(std::move(right));
  }

  [[nodiscard]] static std::vector<ColumnSchema> ConcatSchemas(
      const std::vector<ColumnSchema>& lhs,
      const std::vector<ColumnSchema>& rhs) {
    std::vector<ColumnSchema> out;
    out.reserve(lhs.size() + rhs.size());
    out.insert(out.end(), lhs.begin(), lhs.end());
    out.insert(out.end(), rhs.begin(), rhs.end());
    return out;
  }

  [[nodiscard]] static std::vector<ColumnSchema> JoinOutputSchema(
      JoinType jt, const std::vector<ColumnSchema>& lhs,
      const std::vector<ColumnSchema>& rhs) {
    if (jt == JoinType::SEMI || jt == JoinType::ANTI) {
      return lhs;
    }
    return ConcatSchemas(lhs, rhs);
  }
};

// Grouping & aggregation operator.
// Evaluates `group_by[0..g-1]` and `aggregates[0..a-1]` over `children[0]`,
// producing flat output columns `[group_by_0..g-1, agg_0..a-1]`.
// All downstream `HAVING`, `Projection`, and `ORDER BY` expressions are
// rewritten during `CreateLogicalPlan` to reference these output slots directly
// via `BoundColumnRefExpr`, ensuring `BoundAggExpr` never enters scalar
// `ExpressionExecutor`.
struct LogicalAggregate : LogicalPlanNode {
  std::vector<std::unique_ptr<BoundExpr>> group_by;
  std::vector<std::unique_ptr<BoundAggExpr>> aggregates;

  LogicalAggregate(std::vector<std::unique_ptr<BoundExpr>> gb,
                   std::vector<std::unique_ptr<BoundAggExpr>> aggs,
                   std::vector<ColumnSchema> out_schema,
                   std::unique_ptr<LogicalPlanNode> child)
      : LogicalPlanNode(LogicalPlanKind::AGGREGATE, std::move(out_schema)),
        group_by(std::move(gb)),
        aggregates(std::move(aggs)) {
    children.push_back(std::move(child));
  }
};

// Relational order-by sorting operator preserving `child->schema`.
struct LogicalSort : LogicalPlanNode {
  std::vector<BoundOrderByItem> order_by;

  LogicalSort(std::vector<BoundOrderByItem> items,
              std::unique_ptr<LogicalPlanNode> child)
      : LogicalPlanNode(LogicalPlanKind::SORT, child->schema),
        order_by(std::move(items)) {
    children.push_back(std::move(child));
  }
};

// Row count limit and offset slicing operator preserving `child->schema`.
struct LogicalLimit : LogicalPlanNode {
  std::optional<int64_t> limit;
  std::optional<int64_t> offset;

  LogicalLimit(std::optional<int64_t> lim, std::optional<int64_t> off,
               std::unique_ptr<LogicalPlanNode> child)
      : LogicalPlanNode(LogicalPlanKind::LIMIT, child->schema),
        limit(lim),
        offset(off) {
    children.push_back(std::move(child));
  }
};

// Duplicate-elimination operator across all columns of `child->schema`.
struct LogicalDistinct : LogicalPlanNode {
  explicit LogicalDistinct(std::unique_ptr<LogicalPlanNode> child)
      : LogicalPlanNode(LogicalPlanKind::DISTINCT, child->schema) {
    children.push_back(std::move(child));
  }
};

// Target base relation descriptor carried by `LogicalLockRows` and
// `PhysicalLockRowsNode`. `pk_col_positions` holds 0-based indices into the
// operator's child `DataChunk` corresponding to `table->pk_col_indices`.
struct RowLockPlanTarget {
  std::shared_ptr<const TableCatalogEntry> table;
  std::vector<uint32_t> pk_col_positions;
  RowLockMode mode = RowLockMode::EXCLUSIVE;
  LockWaitPolicy wait_policy = LockWaitPolicy::BLOCK;
};

// Row-level locking operator (`SELECT ... FOR UPDATE / FOR SHARE`) placed
// AFTER `Filter`/`Sort` and BEFORE `Top Projection`/`Limit`.
//
// Design Invariants:
//   - Ordering (`Sort -> LockRows -> Top Projection -> Limit`):
//     Sorting runs before locking so `ORDER BY ... LIMIT N FOR UPDATE` locks
//     rows in deterministic order, while placing `Top Projection` above
//     `LockRows` lets `READ COMMITTED` EPQ refresh base columns BEFORE computed
//     projection expressions evaluate.
//   - `single_base_table_epq` is true STRICTLY iff `FROM` is a single base
//     table (never on joins, even with `OF <single_table>`). When true:
//     `epq_base_col_map` maps `(child_col_pos, table_col_idx)` for surviving
//     pruned columns, and `epq_filter_predicate` holds the cloned `WHERE`
//     predicate in full-table `[0 .. ncols - 1]` coordinates.
//   - `single_row_streaming` is true whenever `LIMIT` or `OFFSET` sits above
//     `LockRows` so execution emits 1 row per `Execute()` call via
//     `HAVE_MORE_OUTPUT` instead of locking a full 1024-row batch.
struct LogicalLockRows : LogicalPlanNode {
  std::vector<RowLockPlanTarget> targets;
  bool single_base_table_epq = false;
  std::vector<std::pair<uint32_t, uint32_t>> epq_base_col_map;
  std::unique_ptr<BoundExpr> epq_filter_predicate;
  bool single_row_streaming = false;

  LogicalLockRows(std::vector<RowLockPlanTarget> lock_targets,
                  bool single_epq,
                  std::vector<std::pair<uint32_t, uint32_t>> epq_cols,
                  std::unique_ptr<BoundExpr> epq_pred,
                  bool streaming_for_limit,
                  std::unique_ptr<LogicalPlanNode> child)
      : LogicalPlanNode(LogicalPlanKind::LOCK_ROWS, child->schema),
        targets(std::move(lock_targets)),
        single_base_table_epq(single_epq),
        epq_base_col_map(std::move(epq_cols)),
        epq_filter_predicate(std::move(epq_pred)),
        single_row_streaming(streaming_for_limit) {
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

// Sink updating matched rows in `table`. Its child pipeline MUST preserve all
// `table->columns.size()` columns (including hidden `_rowid`) so execution can
// evaluate `assignments`, delete old PK/index entries, and write updated keys.
// Optional `where_predicate` preserves the full-table `WHERE` predicate for
// `READ COMMITTED` EPQ re-evaluation after acquiring row locks.
struct LogicalUpdate : LogicalPlanNode {
  std::shared_ptr<const TableCatalogEntry> table;
  std::vector<BoundUpdateAssignment> assignments;
  std::unique_ptr<BoundExpr> where_predicate;

  LogicalUpdate(std::shared_ptr<const TableCatalogEntry> tbl,
                std::vector<BoundUpdateAssignment> assigns,
                std::unique_ptr<LogicalPlanNode> child,
                std::unique_ptr<BoundExpr> where_pred = nullptr)
      : LogicalPlanNode(LogicalPlanKind::UPDATE, {}),
        table(std::move(tbl)),
        assignments(std::move(assigns)),
        where_predicate(std::move(where_pred)) {
    children.push_back(std::move(child));
  }
};

// Sink deleting matched rows from `table`. Its child pipeline MUST preserve all
// `table->columns.size()` columns (including hidden `_rowid`) so execution can
// construct and delete old PK and every secondary/unique index key.
// Optional `where_predicate` preserves the full-table `WHERE` predicate for
// `READ COMMITTED` EPQ re-evaluation after acquiring row locks.
struct LogicalDelete : LogicalPlanNode {
  std::shared_ptr<const TableCatalogEntry> table;
  std::unique_ptr<BoundExpr> where_predicate;

  LogicalDelete(std::shared_ptr<const TableCatalogEntry> tbl,
                std::unique_ptr<LogicalPlanNode> child,
                std::unique_ptr<BoundExpr> where_pred = nullptr)
      : LogicalPlanNode(LogicalPlanKind::DELETE, {}),
        table(std::move(tbl)),
        where_predicate(std::move(where_pred)) {
    children.push_back(std::move(child));
  }
};

}  // namespace rocksql
