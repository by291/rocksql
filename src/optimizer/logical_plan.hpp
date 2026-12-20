#pragma once

// =============================================================================
// optimizer/logical_plan.hpp — Relational Logical Plan IR
// =============================================================================
//
// Represents high-level relational algebra trees produced from `BoundStatement`
// and transformed by rule-based and cost-based optimizer passes
// (`OptimizeLogicalPlan`) before 1:1 lowering into `PhysicalPlanNode`.
//
// Logical Plan Shapes:
//   - `SELECT ... FROM t_or_join [WHERE p] [GROUP BY ...] [HAVING ...]
//                [ORDER BY ...] [LIMIT/OFFSET ...]`:
//       `Scan/Join -> [Filter(WHERE)] -> [Aggregate] -> [Filter(HAVING)]
//        -> Projection -> [Distinct] -> [Sort] -> [Top Projection] -> [Limit]`
//   - `SELECT exprs [WHERE p]` (no FROM):
//       `LogicalValues(1 empty row) -> [Filter(p)] -> Projection -> ...`
//   - `INSERT INTO t VALUES ...`:
//       `LogicalValues(aligned rows) -> LogicalInsert(t)`
//   - `UPDATE t SET ... [WHERE p]`:
//       `LogicalGet(t, full) -> [LogicalFilter(p)]
//        -> LogicalUpdate(t, assignments)`
//   - `DELETE FROM t [WHERE p]`:
//       `LogicalGet(t, full) -> [LogicalFilter(p)]
//        -> LogicalDelete(t)`
// =============================================================================

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "binder/bound_expr.hpp"
#include "binder/bound_stmt.hpp"
#include "catalog/catalog_types.hpp"
#include "catalog/pg_catalog_virtual.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "function/table_function.hpp"
#include "plan/plan_types.hpp"
#include "storage/scan_options.hpp"
#include "txn/lock_mode.hpp"

namespace rocksql {

// Logical index-scan specifications parameterized over `BoundExpr`.
using IndexKeyBound = IndexKeyBoundT<BoundExpr>;
using IndexScanRange = IndexScanRangeT<BoundExpr>;
using IndexScanSpec = IndexScanSpecT<BoundExpr>;

// Discriminator for pure relational logical plan operators.
enum class LogicalPlanKind {
  GET,
  VIRTUAL_SCAN,
  TABLE_FUNC,
  JSON_TABLE,
  VALUES,
  UNION,
  SET_OP,
  CTE_ANCHOR,
  CTE_SCAN,
  RECURSIVE_UNION,
  WORK_TABLE_SCAN,
  FILTER,
  PROJECTION,
  SUBQUERY,
  JOIN,
  DEPENDENT_JOIN,
  AGGREGATE,
  GAPFILL,
  WINDOW,
  PARTITIONED_TOP_N,
  SORT,
  LIMIT,
  DISTINCT,
  LOCK_ROWS,
  INSERT,
  UPDATE,
  DELETE
};

// Base class for all relational logical plan nodes.
//
// Global ColumnBinding Invariant:
//   `bindings.size() == schema.size()` on every logical plan node, where
//   `bindings[i]` is the globally unique `ColumnBinding { table_index,
//   column_index }` of output column `i` (both empty for DML sinks and
//   0-column table-less `LogicalValues`).
struct LogicalPlanNode {
  LogicalPlanKind kind;
  std::vector<ColumnSchema> schema;
  std::vector<ColumnBinding> bindings;
  std::vector<std::unique_ptr<LogicalPlanNode>> children;

  LogicalPlanNode(LogicalPlanKind k, std::vector<ColumnSchema> out_schema,
                  std::vector<ColumnBinding> out_bindings = {})
      : kind(k),
        schema(std::move(out_schema)),
        bindings(std::move(out_bindings)) {}
  virtual ~LogicalPlanNode() = default;

  LogicalPlanNode(const LogicalPlanNode&) = delete;
  LogicalPlanNode& operator=(const LogicalPlanNode&) = delete;
  LogicalPlanNode(LogicalPlanNode&&) = delete;
  LogicalPlanNode& operator=(LogicalPlanNode&&) = delete;

  // Helper building `[{table_index, 0}, ..., {table_index, count - 1}]`.
  [[nodiscard]] static std::vector<ColumnBinding> MakeSequentialBindings(
      uint64_t table_index, size_t count) {
    std::vector<ColumnBinding> out;
    out.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      out.push_back(ColumnBinding{table_index, static_cast<uint32_t>(i)});
    }
    return out;
  }

  // Helper building `[{table_index, projected_col_indices[i]}]` for leaf scans
  // so `column_index` stays pinned to the base table/virtual schema column ID.
  [[nodiscard]] static std::vector<ColumnBinding> MakeProjectedBindings(
      uint64_t table_index, const std::vector<uint32_t>& projected_cols) {
    std::vector<ColumnBinding> out;
    out.reserve(projected_cols.size());
    for (uint32_t col_idx : projected_cols) {
      out.push_back(ColumnBinding{table_index, col_idx});
    }
    return out;
  }
};

// Compile-time static partition pruning summary attached to a `LogicalGet`
// targeting a partitioned parent (`table->IsPartitionedParent()`).
struct LogicalPartitionPruningInfo {
  bool static_pruning_applied = false;
  // Ordered surviving child `table_id`s after static compile-time pruning
  // (ascending bound order for `RANGE`, directory order for `LIST`/`HASH`,
  // with `DEFAULT` placed last if surviving).
  std::vector<uint32_t> surviving_child_ids;
  // Total attached child partition count before static pruning (for EXPLAIN).
  uint32_t total_partition_count = 0;
  // Parameterized (`$1..$n`) conjuncts on partition key columns extracted for
  // init-time dynamic pruning in `PhysicalPartitionAppendNode`.
  std::vector<std::unique_ptr<BoundExpr>> dynamic_prune_predicates;

  [[nodiscard]] bool all_children_pruned() const noexcept {
    return static_pruning_applied && surviving_child_ids.empty();
  }
};

// Sequential table scan source. `projected_col_indices` holds sorted 0-based
// column indices into `table->columns`; `schema` and `bindings` match those
// columns in order (`bindings[i] = {table_index, projected_col_indices[i]}`).
struct LogicalGet : LogicalPlanNode {
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;
  std::shared_ptr<const TableCatalogEntry> table;
  std::vector<uint32_t> projected_col_indices;
  // Optimizer-only metadata: table `CHECK` constraints bound against
  // `table_index`. Intentionally NOT visited by `ForEachLogicalNodeExpr` or
  // `PruneColumnsInPlan` (not evaluated at scan runtime).
  std::vector<BoundCheckConstraint> check_constraints;
  // Optimizer-only metadata populated by `PrunePartitionsInPlan` when
  // `table->IsPartitionedParent()` is true.
  std::optional<LogicalPartitionPruningInfo> partition_pruning;

  LogicalGet(std::shared_ptr<const TableCatalogEntry> tbl,
             std::vector<uint32_t> col_indices,
             std::vector<ColumnSchema> out_schema,
             uint64_t tbl_idx = AllocateTableIndex(),
             std::vector<BoundCheckConstraint> checks = {})
      : LogicalPlanNode(LogicalPlanKind::GET, std::move(out_schema),
                        MakeProjectedBindings(tbl_idx, col_indices)),
        table_index(tbl_idx),
        table(std::move(tbl)),
        projected_col_indices(std::move(col_indices)),
        check_constraints(std::move(checks)) {}
};

// Non-persisted virtual `pg_catalog` table scan source with pruned column
// indices into `virtual_table->columns`.
struct LogicalVirtualScan : LogicalPlanNode {
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;
  const VirtualTable* virtual_table = nullptr;
  std::string table_name;
  std::vector<uint32_t> projected_col_indices;

  LogicalVirtualScan(const VirtualTable* vt, std::string tbl_name,
                     std::vector<uint32_t> col_indices,
                     std::vector<ColumnSchema> out_schema,
                     uint64_t tbl_idx = AllocateTableIndex())
      : LogicalPlanNode(LogicalPlanKind::VIRTUAL_SCAN, std::move(out_schema),
                        MakeProjectedBindings(tbl_idx, col_indices)),
        table_index(tbl_idx),
        virtual_table(vt),
        table_name(std::move(tbl_name)),
        projected_col_indices(std::move(col_indices)) {}
};

// Inline scalar tuple generator (used for `INSERT VALUES`, table-less
// `SELECT`, standalone `VALUES`, and `WHERE FALSE` short-circuited empty
// relations). When `explicit_bindings` is provided (e.g. `WHERE FALSE`
// short-circuiting a pruned/joined subtree), those exact bindings are preserved
// so parent column references continue to resolve during `CreatePhysicalPlan`.
struct LogicalValues : LogicalPlanNode {
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;
  std::vector<std::vector<std::unique_ptr<BoundExpr>>> rows;

  LogicalValues(std::vector<ColumnSchema> out_schema,
                std::vector<std::vector<std::unique_ptr<BoundExpr>>> row_exprs,
                uint64_t tbl_idx = AllocateTableIndex(),
                std::vector<ColumnBinding> explicit_bindings = {})
      : LogicalPlanNode(LogicalPlanKind::VALUES, std::move(out_schema),
                        explicit_bindings.empty()
                            ? MakeSequentialBindings(tbl_idx, 0)
                            : std::move(explicit_bindings)),
        table_index(tbl_idx),
        rows(std::move(row_exprs)) {
    if (bindings.empty() && !schema.empty()) {
      bindings = MakeSequentialBindings(table_index, schema.size());
    }
  }
};

// Table-valued function row generator backed by a `FunctionRegistry`
// `TableFunction` descriptor (e.g., `generate_series` or any multi-column TVF).
// Carries the resolved non-owning descriptor `func`, coerced bound arguments,
// and optional immutable `bind_data` forwarded to execution.
struct LogicalTableFunc : LogicalPlanNode {
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;
  const TableFunction* func = nullptr;
  std::vector<std::unique_ptr<BoundExpr>> args;
  std::shared_ptr<const TableFuncBindData> bind_data;
  // Optional 0/1 output column projection mask (`empty()` = all columns).
  std::vector<uint8_t> projected_columns;
  bool with_ordinality = false;

  LogicalTableFunc(const TableFunction* fn,
                   std::vector<std::unique_ptr<BoundExpr>> fn_args,
                   std::shared_ptr<const TableFuncBindData> bdata,
                   std::vector<ColumnSchema> out_schema,
                   uint64_t tbl_idx = AllocateTableIndex(),
                   std::vector<uint8_t> proj_cols = {},
                   bool ordinality = false)
      : LogicalPlanNode(LogicalPlanKind::TABLE_FUNC, std::move(out_schema),
                        MakeSequentialBindings(tbl_idx, 0)),
        table_index(tbl_idx),
        func(fn),
        args(std::move(fn_args)),
        bind_data(std::move(bdata)),
        projected_columns(std::move(proj_cols)),
        with_ordinality(ordinality) {
    bindings = MakeSequentialBindings(table_index, schema.size());
  }
};

// First-class SQL/JSON relational projection (`FROM [LATERAL] JSON_TABLE(...)`).
// Leaf operator (`children.empty()`); implicit/explicit `LATERAL` correlations
// are wrapped above it automatically by `LogicalPlanner::BuildJoinFromRef` as
// `LogicalDependentJoin`.
struct LogicalJsonTable : LogicalPlanNode {
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;
  std::unique_ptr<BoundExpr> context_expr;
  JsonFormatKind context_format = JsonFormatKind::DEFAULT;
  std::vector<BoundJsonPassingArg> passing;
  std::unique_ptr<BoundJsonTablePlanNode> root_plan;
  JsonBehaviorKind on_error = JsonBehaviorKind::EMPTY_ARRAY;
  std::string alias;
  // Optional 0/1 output column projection mask (`empty()` = all columns).
  // Only pure, fault-free unreferenced columns may be marked `0`.
  std::vector<uint8_t> projected_columns;

  LogicalJsonTable(std::unique_ptr<BoundExpr> ctx_expr,
                   JsonFormatKind ctx_format,
                   std::vector<BoundJsonPassingArg> pass_args,
                   std::unique_ptr<BoundJsonTablePlanNode> plan,
                   JsonBehaviorKind top_on_error, std::string tbl_alias,
                   std::vector<ColumnSchema> out_schema,
                   uint64_t tbl_idx = AllocateTableIndex(),
                   std::vector<uint8_t> proj_cols = {})
      : LogicalPlanNode(LogicalPlanKind::JSON_TABLE, std::move(out_schema),
                        MakeSequentialBindings(tbl_idx, 0)),
        table_index(tbl_idx),
        context_expr(std::move(ctx_expr)),
        context_format(ctx_format),
        passing(std::move(pass_args)),
        root_plan(std::move(plan)),
        on_error(top_on_error),
        alias(std::move(tbl_alias)),
        projected_columns(std::move(proj_cols)) {
    bindings = MakeSequentialBindings(table_index, schema.size());
  }
};

// Bag-union operator (`UNION ALL`) concatenating rows from `children[0]` and
// `children[1]`; set `UNION` wraps a `LogicalDistinct` above `LogicalUnion`.
struct LogicalUnion : LogicalPlanNode {
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;

  LogicalUnion(std::vector<ColumnSchema> out_schema,
               std::unique_ptr<LogicalPlanNode> left,
               std::unique_ptr<LogicalPlanNode> right,
               uint64_t tbl_idx = AllocateTableIndex())
      : LogicalPlanNode(LogicalPlanKind::UNION, std::move(out_schema),
                        MakeSequentialBindings(tbl_idx, 0)),
        table_index(tbl_idx) {
    bindings = MakeSequentialBindings(table_index, schema.size());
    children.push_back(std::move(left));
    children.push_back(std::move(right));
  }
};

// Binary set-operation operator for `INTERSECT [ALL]` and `EXCEPT [ALL]`
// operating over type-aligned `children[0]` (left) and `children[1]` (right).
struct LogicalSetOp : LogicalPlanNode {
  ast::SetOpKind op = ast::SetOpKind::INTERSECT;
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;

  LogicalSetOp(ast::SetOpKind set_op, std::vector<ColumnSchema> out_schema,
               std::unique_ptr<LogicalPlanNode> left,
               std::unique_ptr<LogicalPlanNode> right,
               uint64_t tbl_idx = AllocateTableIndex())
      : LogicalPlanNode(LogicalPlanKind::SET_OP, std::move(out_schema),
                        MakeSequentialBindings(tbl_idx, 0)),
        op(set_op),
        table_index(tbl_idx) {
    bindings = MakeSequentialBindings(table_index, schema.size());
    children.push_back(std::move(left));
    children.push_back(std::move(right));
  }
};

// Materialized CTE anchor evaluating `children[0]` (producer) once into a
// spillable `CteMaterializeState` keyed by `cte_id`, then executing
// `children[1]` (consumer) whose `LogicalCteScan` leaves read that buffer.
struct LogicalCteAnchor : LogicalPlanNode {
  uint64_t cte_id = 0;
  std::string cte_name;
  bool is_recursive = false;
  // True iff the SQL query wrote explicit `WITH c AS MATERIALIZED (...)`,
  // which PostgreSQL treats as an optimization fence blocking predicate
  // pushdown into the CTE producer.
  bool explicit_materialized = false;

  LogicalCteAnchor(uint64_t id, std::string name, bool recursive,
                   std::unique_ptr<LogicalPlanNode> producer,
                   std::unique_ptr<LogicalPlanNode> consumer,
                   bool explicit_mat = false)
      : LogicalPlanNode(LogicalPlanKind::CTE_ANCHOR, consumer->schema,
                        consumer->bindings),
        cte_id(id),
        cte_name(std::move(name)),
        is_recursive(recursive),
        explicit_materialized(explicit_mat) {
    children.push_back(std::move(producer));
    children.push_back(std::move(consumer));
  }
};

// Leaf scan reading from a materialized `LogicalCteAnchor` identified by
// `cte_id`. Each scan site owns its own `table_index` so self-joins
// (`FROM c a JOIN c b`) keep disjoint logical column bindings.
struct LogicalCteScan : LogicalPlanNode {
  uint64_t cte_id = 0;
  std::string cte_name;
  std::string alias;
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;

  LogicalCteScan(uint64_t id, std::string name, std::string scan_alias,
                 std::vector<ColumnSchema> out_schema,
                 uint64_t tbl_idx = AllocateTableIndex(),
                 std::vector<ColumnBinding> explicit_bindings = {})
      : LogicalPlanNode(LogicalPlanKind::CTE_SCAN, std::move(out_schema),
                        explicit_bindings.empty()
                            ? MakeSequentialBindings(tbl_idx, 0)
                            : std::move(explicit_bindings)),
        cte_id(id),
        cte_name(std::move(name)),
        alias(std::move(scan_alias)),
        table_index(tbl_idx) {
    if (bindings.empty() && !schema.empty()) {
      bindings = MakeSequentialBindings(table_index, schema.size());
    }
  }
};

// Semi-naive fixpoint operator for `WITH RECURSIVE`:
//   - `children[0]`: non-recursive anchor term
//   - `children[1]`: recursive term referencing `LogicalWorkTableScan(cte_id)`
//   - `union_all`: true for `UNION ALL`, false for deduplicated `UNION`
struct LogicalRecursiveUnion : LogicalPlanNode {
  uint64_t cte_id = 0;
  std::string cte_name;
  bool union_all = true;
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;

  LogicalRecursiveUnion(uint64_t id, std::string name, bool is_union_all,
                        std::vector<ColumnSchema> out_schema,
                        std::unique_ptr<LogicalPlanNode> anchor,
                        std::unique_ptr<LogicalPlanNode> recursive,
                        uint64_t tbl_idx = AllocateTableIndex())
      : LogicalPlanNode(LogicalPlanKind::RECURSIVE_UNION, std::move(out_schema),
                        MakeSequentialBindings(tbl_idx, 0)),
        cte_id(id),
        cte_name(std::move(name)),
        union_all(is_union_all),
        table_index(tbl_idx) {
    bindings = MakeSequentialBindings(table_index, schema.size());
    children.push_back(std::move(anchor));
    children.push_back(std::move(recursive));
  }
};

// Leaf scan reading the active iteration's working table inside a
// `LogicalRecursiveUnion`'s recursive branch (`children[1]`).
struct LogicalWorkTableScan : LogicalPlanNode {
  uint64_t cte_id = 0;
  std::string cte_name;
  std::string alias;
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;

  LogicalWorkTableScan(uint64_t id, std::string name, std::string scan_alias,
                       std::vector<ColumnSchema> out_schema,
                       uint64_t tbl_idx = AllocateTableIndex())
      : LogicalPlanNode(LogicalPlanKind::WORK_TABLE_SCAN, std::move(out_schema),
                        MakeSequentialBindings(tbl_idx, 0)),
        cte_id(id),
        cte_name(std::move(name)),
        alias(std::move(scan_alias)),
        table_index(tbl_idx) {
    bindings = MakeSequentialBindings(table_index, schema.size());
  }
};

// Row-level boolean selection filter (`predicate` must return BOOLEAN).
struct LogicalFilter : LogicalPlanNode {
  std::unique_ptr<BoundExpr> predicate;

  LogicalFilter(std::unique_ptr<BoundExpr> pred,
                std::unique_ptr<LogicalPlanNode> child)
      : LogicalPlanNode(LogicalPlanKind::FILTER, child->schema,
                        child->bindings),
        predicate(std::move(pred)) {
    children.push_back(std::move(child));
  }
};

// Column expression projection (`expressions` aligned 1:1 with `schema` and
// `bindings`).
struct LogicalProjection : LogicalPlanNode {
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;
  std::vector<std::unique_ptr<BoundExpr>> expressions;

  LogicalProjection(std::vector<std::unique_ptr<BoundExpr>> exprs,
                    std::vector<ColumnSchema> out_schema,
                    std::unique_ptr<LogicalPlanNode> child,
                    uint64_t tbl_idx = AllocateTableIndex(),
                    std::vector<ColumnBinding> explicit_bindings = {})
      : LogicalPlanNode(LogicalPlanKind::PROJECTION, std::move(out_schema),
                        explicit_bindings.empty()
                            ? MakeSequentialBindings(tbl_idx, 0)
                            : std::move(explicit_bindings)),
        table_index(tbl_idx),
        expressions(std::move(exprs)) {
    if (bindings.empty() && !schema.empty()) {
      bindings = MakeSequentialBindings(table_index, schema.size());
    }
    children.push_back(std::move(child));
  }
};

// Derived-table or non-recursive CTE boundary wrapping an inner `SELECT`
// logical plan (`children[0]`) with its outer `alias`, renamed `schema`, and
// outer `table_index` (`bindings[i]` stays 1:1 aligned with `children[0]->bindings[i]`).
struct LogicalSubquery : LogicalPlanNode {
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;
  std::string alias;

  LogicalSubquery(std::string sub_alias, std::vector<ColumnSchema> out_schema,
                  std::unique_ptr<LogicalPlanNode> child,
                  uint64_t tbl_idx = AllocateTableIndex(),
                  std::vector<ColumnBinding> explicit_bindings = {})
      : LogicalPlanNode(LogicalPlanKind::SUBQUERY, std::move(out_schema),
                        explicit_bindings.empty()
                            ? MakeSequentialBindings(tbl_idx, 0)
                            : std::move(explicit_bindings)),
        table_index(tbl_idx),
        alias(std::move(sub_alias)) {
    if (bindings.empty() && !schema.empty()) {
      bindings = MakeSequentialBindings(table_index, schema.size());
    }
    children.push_back(std::move(child));
  }
};

// Binary relational join node.
// `children[0]` is left input, `children[1]` is right input:
//   - `SEMI` / `ANTI`: output is `left` ONLY.
//   - `MARK`: output is `left || {mark_col_name, BOOLEAN}` bound at
//     `mark_binding`. When `mark_null_aware == false`, evaluates 2VL `EXISTS`
//     over `condition`; when `mark_null_aware == true`, `condition` selects
//     the subquery partition (2VL) and `mark_test_expr` evaluates 3VL (`TRUE` /
//     `FALSE` / `NULL`) across matching right rows (empty -> `FALSE`).
//   - `SINGLE`: output is `left || right` (NULL-padded on 0 matches; SQLSTATE
//     `21000` on `> 1` matches per left row).
//   - All other join types: output is `left || right`.
struct LogicalJoin : LogicalPlanNode {
  JoinType join_type;
  std::unique_ptr<BoundExpr> condition;
  std::unique_ptr<BoundExpr> mark_test_expr;
  bool mark_null_aware = false;
  ColumnBinding mark_binding;
  std::string mark_col_name;

  LogicalJoin(JoinType jt, std::unique_ptr<BoundExpr> cond,
              std::unique_ptr<LogicalPlanNode> left,
              std::unique_ptr<LogicalPlanNode> right,
              ColumnBinding m_binding = {}, std::string m_col_name = "__mark",
              std::unique_ptr<BoundExpr> m_test = nullptr,
              bool m_null_aware = false)
      : LogicalPlanNode(
            LogicalPlanKind::JOIN,
            JoinOutputSchema(jt, left->schema, right->schema, m_col_name),
            JoinOutputBindings(jt, left->bindings, right->bindings, m_binding)),
        join_type(jt),
        condition(std::move(cond)),
        mark_test_expr(std::move(m_test)),
        mark_null_aware(m_null_aware),
        mark_binding(m_binding),
        mark_col_name(std::move(m_col_name)) {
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
      const std::vector<ColumnSchema>& rhs,
      std::string_view mark_name = "__mark") {
    return ::rocksql::JoinOutputSchema(jt, lhs, rhs, mark_name);
  }

  [[nodiscard]] static std::vector<ColumnBinding> JoinOutputBindings(
      JoinType jt, const std::vector<ColumnBinding>& lhs,
      const std::vector<ColumnBinding>& rhs, ColumnBinding mark_b = {}) {
    if (jt == JoinType::SEMI || jt == JoinType::ANTI) {
      return lhs;
    }
    if (jt == JoinType::MARK) {
      std::vector<ColumnBinding> out = lhs;
      out.push_back(mark_b);
      return out;
    }
    std::vector<ColumnBinding> out;
    out.reserve(lhs.size() + rhs.size());
    out.insert(out.end(), lhs.begin(), lhs.end());
    out.insert(out.end(), rhs.begin(), rhs.end());
    return out;
  }
};

// Dependent Join (Neumann-Kemper Apply) node representing a correlated inner
// plan (`children[1]`) parameterized by depth-1 `BoundOuterColRefExpr`s from
// `children[0]` (`correlated_bindings`).
//
// Used both as the logical unnesting IR during Pass 2 (`subquery_decorrelate`)
// and as the lowered `FROM ... LATERAL` representation when unnesting falls
// back to `PhysicalDependentJoinNode` (e.g., `LATERAL` table functions or
// dynamic `LIMIT`/`OFFSET`).
struct LogicalDependentJoin : LogicalPlanNode {
  JoinType join_type;
  std::vector<ColumnBinding> correlated_bindings;
  std::unique_ptr<BoundExpr> condition;
  std::unique_ptr<BoundExpr> mark_test_expr;
  bool mark_null_aware = false;
  ColumnBinding mark_binding;
  std::string mark_col_name;

  LogicalDependentJoin(JoinType jt, std::vector<ColumnBinding> corr_bindings,
                       std::unique_ptr<BoundExpr> cond,
                       std::unique_ptr<LogicalPlanNode> left,
                       std::unique_ptr<LogicalPlanNode> right,
                       ColumnBinding m_binding = {},
                       std::string m_col_name = "__mark",
                       std::unique_ptr<BoundExpr> m_test = nullptr,
                       bool m_null_aware = false)
      : LogicalPlanNode(LogicalPlanKind::DEPENDENT_JOIN,
                        LogicalJoin::JoinOutputSchema(
                            jt, left->schema, right->schema, m_col_name),
                        LogicalJoin::JoinOutputBindings(
                            jt, left->bindings, right->bindings, m_binding)),
        join_type(jt),
        correlated_bindings(std::move(corr_bindings)),
        condition(std::move(cond)),
        mark_test_expr(std::move(m_test)),
        mark_null_aware(m_null_aware),
        mark_binding(m_binding),
        mark_col_name(std::move(m_col_name)) {
    children.push_back(std::move(left));
    children.push_back(std::move(right));
  }
};

// Grouping & aggregation operator.
// Evaluates `group_by[0..g-1]` and `aggregates[0..a-1]` over `children[0]`,
// producing output columns `[group_by_0..g-1, agg_0..a-1, grouping_0..f-1]`
// bound under `table_index`.
//   - When `grouping_sets` is empty, executes standard single-set `GROUP BY`.
//   - When `grouping_sets` is non-empty, executes all expanded grouping sets
//     in a single pass (`ROLLUP`, `CUBE`, `GROUPING SETS`, `GROUP BY ()`,
//     `GROUP BY DISTINCT`).
//   - Each entry in `grouping_func_args` holds the `group_by` slot indices for
//     one deduplicated `GROUPING(...)` `INT4` output column.
struct LogicalAggregate : LogicalPlanNode {
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;
  std::vector<std::unique_ptr<BoundExpr>> group_by;
  std::vector<std::unique_ptr<BoundAggExpr>> aggregates;
  std::vector<std::vector<size_t>> grouping_sets;
  std::vector<std::vector<size_t>> grouping_func_args;

  LogicalAggregate(std::vector<std::unique_ptr<BoundExpr>> gb,
                   std::vector<std::unique_ptr<BoundAggExpr>> aggs,
                   std::vector<ColumnSchema> out_schema,
                   std::unique_ptr<LogicalPlanNode> child,
                   uint64_t tbl_idx = AllocateTableIndex(),
                   std::vector<std::vector<size_t>> gsets = {},
                   std::vector<std::vector<size_t>> gfuncs = {},
                   std::vector<ColumnBinding> explicit_bindings = {})
      : LogicalPlanNode(LogicalPlanKind::AGGREGATE, std::move(out_schema),
                        explicit_bindings.empty()
                            ? MakeSequentialBindings(tbl_idx, 0)
                            : std::move(explicit_bindings)),
        table_index(tbl_idx),
        group_by(std::move(gb)),
        aggregates(std::move(aggs)),
        grouping_sets(std::move(gsets)),
        grouping_func_args(std::move(gfuncs)) {
    if (bindings.empty() && !schema.empty()) {
      bindings = MakeSequentialBindings(table_index, schema.size());
    }
    children.push_back(std::move(child));
  }
};

// Window function operator evaluating one or more `BoundWindowExpr`s sharing
// identical `(partition_by, order_by)` specifications over `children[0]`.
//
// Pass-Through Invariant:
//   `schema` is `[child->schema..., win_0..m-1]` and `bindings` is
//   `[child->bindings..., {table_index, 0}..{table_index, m-1}]`, so every
//   upstream column binding remains valid without remapping while window
//   outputs receive stable bindings under `table_index`.
struct LogicalWindow : LogicalPlanNode {
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;
  std::vector<std::unique_ptr<BoundExpr>> partition_by;
  std::vector<BoundOrderByItem> order_by;
  std::vector<std::unique_ptr<BoundWindowExpr>> windows;

  LogicalWindow(std::vector<std::unique_ptr<BoundExpr>> part_by,
                std::vector<BoundOrderByItem> ord_by,
                std::vector<std::unique_ptr<BoundWindowExpr>> win_exprs,
                std::vector<ColumnSchema> win_schemas,
                std::unique_ptr<LogicalPlanNode> child,
                uint64_t tbl_idx = AllocateTableIndex())
      : LogicalPlanNode(LogicalPlanKind::WINDOW, {}, {}),
        table_index(tbl_idx),
        partition_by(std::move(part_by)),
        order_by(std::move(ord_by)),
        windows(std::move(win_exprs)) {
    schema = child->schema;
    bindings = child->bindings;
    schema.reserve(schema.size() + win_schemas.size());
    bindings.reserve(bindings.size() + win_schemas.size());
    for (size_t i = 0; i < win_schemas.size(); ++i) {
      schema.push_back(std::move(win_schemas[i]));
      bindings.push_back(ColumnBinding{table_index, static_cast<uint32_t>(i)});
    }
    children.push_back(std::move(child));
  }
};

// One post-aggregation fill column computed by `LogicalGapfill` (`locf(...)` or
// `interpolate(...)`). Uses `ColumnBinding` provenance so `ColumnPruning` can
// freely drop unused child columns or unused fill specs without index drift.
struct LogicalGapfillFillSpec {
  ColumnBinding output_binding;
  GapfillFuncKind func_kind = GapfillFuncKind::LOCF;
  bool treat_null_as_missing = true;
  std::unique_ptr<BoundExpr> input_expr;
  std::string col_name;
};

// Streaming time-series gapfill operator positioned directly above
// `LogicalAggregate` and strictly below `HAVING`.
//
// Pass-Through Invariant (mirrors `LogicalWindow`):
//   `schema` is `[child->schema..., fill_specs[i].col_name...]` and `bindings`
//   is `[child->bindings..., fill_specs[i].output_binding...]`, so every
//   upstream group key, bucket column, and raw aggregate binding passes through
//   unchanged while gapfill outputs carry stable bindings under `table_index`.
//   NOTE: On synthetic missing buckets, non-key passthrough columns (including
//   `COUNT(*)`) emit SQL `NULL`!
struct LogicalGapfill : LogicalPlanNode {
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;
  ColumnBinding bucket_binding;
  std::vector<ColumnBinding> group_key_bindings;

  std::unique_ptr<BoundExpr> width_expr;
  std::unique_ptr<BoundExpr> start_expr;
  std::unique_ptr<BoundExpr> finish_expr;
  std::unique_ptr<BoundExpr> origin_expr;
  std::unique_ptr<BoundExpr> offset_expr;
  std::unique_ptr<BoundExpr> timezone_expr;
  bool start_exclusive = false;
  bool finish_inclusive = false;

  std::vector<LogicalGapfillFillSpec> fill_specs;

  LogicalGapfill(ColumnBinding bucket_col,
                 std::vector<ColumnBinding> group_keys,
                 std::unique_ptr<BoundExpr> width,
                 std::unique_ptr<BoundExpr> start,
                 std::unique_ptr<BoundExpr> finish,
                 std::unique_ptr<BoundExpr> origin,
                 std::unique_ptr<BoundExpr> offset,
                 std::unique_ptr<BoundExpr> timezone, bool start_excl,
                 bool finish_incl,
                 std::vector<LogicalGapfillFillSpec> fills,
                 std::unique_ptr<LogicalPlanNode> child,
                 uint64_t tbl_idx = AllocateTableIndex())
      : LogicalPlanNode(LogicalPlanKind::GAPFILL, {}, {}),
        table_index(tbl_idx),
        bucket_binding(bucket_col),
        group_key_bindings(std::move(group_keys)),
        width_expr(std::move(width)),
        start_expr(std::move(start)),
        finish_expr(std::move(finish)),
        origin_expr(std::move(origin)),
        offset_expr(std::move(offset)),
        timezone_expr(std::move(timezone)),
        start_exclusive(start_excl),
        finish_inclusive(finish_incl),
        fill_specs(std::move(fills)) {
    schema = child->schema;
    bindings = child->bindings;
    schema.reserve(schema.size() + fill_specs.size());
    bindings.reserve(bindings.size() + fill_specs.size());
    for (const LogicalGapfillFillSpec& fs : fill_specs) {
      schema.push_back(ColumnSchema{
          fs.col_name,
          fs.input_expr ? fs.input_expr->return_type
                        : LogicalType{TypeId::SQL_NULL},
      });
      bindings.push_back(fs.output_binding);
    }
    children.push_back(std::move(child));
  }
};

// Partitioned Top-N operator replacing `Filter(rank <= K) -> LogicalWindow`
// with an O(N log K) per-partition bounded Top-K evaluation.
//
// Pass-Through Invariant (identical to `LogicalWindow`):
//   `schema` is `[child->schema..., rank_col_schema]` and `bindings` is
//   `[child->bindings..., {table_index, 0}]`, preserving every upstream column
//   binding and the original window rank column binding verbatim.
struct LogicalPartitionedTopN : LogicalPlanNode {
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;
  PartitionedTopNFunc func_kind = PartitionedTopNFunc::ROW_NUMBER;
  int64_t limit_k = 1;
  std::vector<std::unique_ptr<BoundExpr>> partition_by;
  std::vector<BoundOrderByItem> order_by;
  ColumnSchema rank_col_schema;

  LogicalPartitionedTopN(PartitionedTopNFunc fk, int64_t k,
                         std::vector<std::unique_ptr<BoundExpr>> part_by,
                         std::vector<BoundOrderByItem> ord_by,
                         ColumnSchema rank_schema,
                         std::unique_ptr<LogicalPlanNode> child,
                         uint64_t tbl_idx = AllocateTableIndex())
      : LogicalPlanNode(LogicalPlanKind::PARTITIONED_TOP_N, {}, {}),
        table_index(tbl_idx),
        func_kind(fk),
        limit_k(k),
        partition_by(std::move(part_by)),
        order_by(std::move(ord_by)),
        rank_col_schema(std::move(rank_schema)) {
    schema = child->schema;
    bindings = child->bindings;
    schema.push_back(rank_col_schema);
    bindings.push_back(ColumnBinding{table_index, 0});
    children.push_back(std::move(child));
  }
};

// Relational order-by sorting operator preserving `child->schema` and
// `child->bindings`.
struct LogicalSort : LogicalPlanNode {
  std::vector<BoundOrderByItem> order_by;

  LogicalSort(std::vector<BoundOrderByItem> items,
              std::unique_ptr<LogicalPlanNode> child)
      : LogicalPlanNode(LogicalPlanKind::SORT, child->schema, child->bindings),
        order_by(std::move(items)) {
    children.push_back(std::move(child));
  }
};

// Row count limit and offset slicing operator preserving `child->schema` and
// `child->bindings`. `limit` and `offset` are optional `INT8`-coerced scalar
// expressions (constant literals, parameters `$n`, or uncorrelated subqueries).
struct LogicalLimit : LogicalPlanNode {
  std::unique_ptr<BoundExpr> limit;
  std::unique_ptr<BoundExpr> offset;

  LogicalLimit(std::unique_ptr<BoundExpr> lim, std::unique_ptr<BoundExpr> off,
               std::unique_ptr<LogicalPlanNode> child)
      : LogicalPlanNode(LogicalPlanKind::LIMIT, child->schema, child->bindings),
        limit(std::move(lim)),
        offset(std::move(off)) {
    children.push_back(std::move(child));
  }
};

// Duplicate-elimination operator across all columns of `child->schema`.
struct LogicalDistinct : LogicalPlanNode {
  explicit LogicalDistinct(std::unique_ptr<LogicalPlanNode> child)
      : LogicalPlanNode(LogicalPlanKind::DISTINCT, child->schema,
                        child->bindings) {
    children.push_back(std::move(child));
  }
};

// Logical base-table locking descriptor using stable `ColumnBinding`s for the
// primary key columns (`{table_index, pk_col_idx}`). Lowered to physical
// `RowLockPlanTarget::pk_col_positions` once during `CreatePhysicalPlan`.
struct LogicalRowLockTarget {
  std::shared_ptr<const TableCatalogEntry> table;
  std::vector<ColumnBinding> pk_col_bindings;
  RowLockMode mode = RowLockMode::EXCLUSIVE;
  LockWaitPolicy wait_policy = LockWaitPolicy::BLOCK;
  // Synthetic `{table_index, kPartitionTableIdColIdx}` binding when
  // `table->IsPartitionedParent()`.
  std::optional<ColumnBinding> partition_id_binding;
};

// Row-level locking operator (`SELECT ... FOR UPDATE / FOR SHARE`) placed
// AFTER `Filter`/`Sort` and BEFORE `Top Projection`/`Limit`.
// All target keys are tracked via stable `ColumnBinding`s (`logical_targets`,
// `epq_base_table_index`) and lowered once into physical `pk_col_positions`
// and `epq_base_col_map` during `Planner::CreatePhysicalPlan`.
struct LogicalLockRows : LogicalPlanNode {
  std::vector<LogicalRowLockTarget> logical_targets;
  bool single_base_table_epq = false;
  uint64_t epq_base_table_index = ColumnBinding::kInvalidTableIndex;
  std::unique_ptr<BoundExpr> epq_filter_predicate;
  bool single_row_streaming = false;

  LogicalLockRows(std::vector<LogicalRowLockTarget> logical_lock_targets,
                  bool single_epq, uint64_t epq_tbl_idx,
                  std::unique_ptr<BoundExpr> epq_pred, bool streaming_for_limit,
                  std::unique_ptr<LogicalPlanNode> child)
      : LogicalPlanNode(LogicalPlanKind::LOCK_ROWS, child->schema,
                        child->bindings),
        logical_targets(std::move(logical_lock_targets)),
        single_base_table_epq(single_epq),
        epq_base_table_index(epq_tbl_idx),
        epq_filter_predicate(std::move(epq_pred)),
        single_row_streaming(streaming_for_limit) {
    children.push_back(std::move(child));
  }
};

// Helper building the user-visible output schema of a DML operator when
// `has_returning == true` (excluding keyless tables' hidden `_rowid` column),
// or an empty schema when `has_returning == false`.
[[nodiscard]] inline std::vector<ColumnSchema> MakeDmlReturningSchema(
    const TableCatalogEntry* tbl, bool has_returning) {
  if (!has_returning || tbl == nullptr) {
    return {};
  }

  const size_t total = tbl->columns.size();
  const size_t user_cols =
      (tbl->has_hidden_rowid && total > 0) ? (total - 1) : total;

  std::vector<ColumnSchema> out;
  out.reserve(user_cols);
  for (size_t i = 0; i < user_cols; ++i) {
    out.push_back(ColumnSchema{tbl->columns[i].name, tbl->columns[i].type});
  }
  return out;
}

// Sink inserting child rows into `table`.
// When `has_returning == false`, produces 0 output columns. When
// `has_returning == true`, exposes every inserted user-visible column bound
// under `table_index` for an enclosing `LogicalProjection(returning_exprs)`.
struct LogicalInsert : LogicalPlanNode {
  std::shared_ptr<const TableCatalogEntry> table;
  std::vector<uint32_t> column_indices;
  bool has_returning = false;
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;
  std::optional<BoundOnConflict> on_conflict;
  std::vector<BoundCheckConstraint> check_constraints;
  std::vector<BoundGeneratedCol> generated_cols;
  std::vector<BoundInlineIndex> inline_indexes;
  std::shared_ptr<const FkCascadeExprMap> fk_cascade_exprs;

  LogicalInsert(std::shared_ptr<const TableCatalogEntry> tbl,
                std::vector<uint32_t> col_indices,
                std::unique_ptr<LogicalPlanNode> child,
                bool returning_flag = false,
                uint64_t tbl_idx = ColumnBinding::kInvalidTableIndex,
                std::optional<BoundOnConflict> conflict_clause = std::nullopt,
                std::vector<BoundCheckConstraint> checks = {},
                std::shared_ptr<const FkCascadeExprMap> fk_cascades = nullptr,
                std::vector<BoundGeneratedCol> gen_cols = {},
                std::vector<BoundInlineIndex> inline_idxs = {})
      : LogicalPlanNode(LogicalPlanKind::INSERT,
                        MakeDmlReturningSchema(tbl.get(), returning_flag)),
        table(std::move(tbl)),
        column_indices(std::move(col_indices)),
        has_returning(returning_flag),
        table_index(tbl_idx),
        on_conflict(std::move(conflict_clause)),
        check_constraints(std::move(checks)),
        generated_cols(std::move(gen_cols)),
        inline_indexes(std::move(inline_idxs)),
        fk_cascade_exprs(std::move(fk_cascades)) {
    if (has_returning) {
      bindings = MakeSequentialBindings(table_index, schema.size());
    }
    children.push_back(std::move(child));
  }
};

// Sink updating matched rows in `table`. Its child pipeline MUST preserve all
// `table->columns.size()` columns of the target table (including hidden
// `_rowid`) so execution can evaluate `assignments`, delete old PK/index
// entries, and write updated keys.
// Optional `where_predicate` preserves the full-table `WHERE` predicate for
// single-table `READ COMMITTED` EPQ re-evaluation (`nullptr` when
// `has_from_clause == true`).
//
// When `has_returning == true`, exposes every updated target user-visible
// column under `table_index`, followed by any joined `FROM` columns when
// `has_from_clause == true`.
struct LogicalUpdate : LogicalPlanNode {
  std::shared_ptr<const TableCatalogEntry> table;
  std::vector<BoundUpdateAssignment> assignments;
  std::unique_ptr<BoundExpr> where_predicate;
  bool has_returning = false;
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;
  bool has_from_clause = false;
  std::vector<BoundCheckConstraint> check_constraints;
  std::vector<BoundGeneratedCol> generated_cols;
  std::vector<BoundInlineIndex> inline_indexes;
  std::shared_ptr<const FkCascadeExprMap> fk_cascade_exprs;
  // Synthetic `{table_index, kPartitionTableIdColIdx}` binding when
  // `table->IsPartitionedParent()`.
  std::optional<ColumnBinding> partition_id_binding;

  LogicalUpdate(std::shared_ptr<const TableCatalogEntry> tbl,
                std::vector<BoundUpdateAssignment> assigns,
                std::unique_ptr<LogicalPlanNode> child,
                std::unique_ptr<BoundExpr> where_pred = nullptr,
                bool returning_flag = false,
                uint64_t tbl_idx = ColumnBinding::kInvalidTableIndex,
                bool from_clause_flag = false,
                std::vector<ColumnSchema> extra_returning_schema = {},
                std::vector<ColumnBinding> extra_returning_bindings = {},
                std::vector<BoundCheckConstraint> checks = {},
                std::shared_ptr<const FkCascadeExprMap> fk_cascades = nullptr,
                std::vector<BoundGeneratedCol> gen_cols = {},
                std::vector<BoundInlineIndex> inline_idxs = {})
      : LogicalPlanNode(LogicalPlanKind::UPDATE,
                        MakeDmlReturningSchema(tbl.get(), returning_flag)),
        table(std::move(tbl)),
        assignments(std::move(assigns)),
        where_predicate(std::move(where_pred)),
        has_returning(returning_flag),
        table_index(tbl_idx),
        has_from_clause(from_clause_flag),
        check_constraints(std::move(checks)),
        generated_cols(std::move(gen_cols)),
        inline_indexes(std::move(inline_idxs)),
        fk_cascade_exprs(std::move(fk_cascades)) {
    if (has_returning) {
      bindings = MakeSequentialBindings(table_index, schema.size());
      if (has_from_clause &&
          extra_returning_schema.size() == extra_returning_bindings.size()) {
        schema.insert(schema.end(), extra_returning_schema.begin(),
                      extra_returning_schema.end());
        bindings.insert(bindings.end(), extra_returning_bindings.begin(),
                        extra_returning_bindings.end());
      }
    }
    children.push_back(std::move(child));
  }
};

// Sink deleting matched rows from `table`. Its child pipeline MUST preserve all
// `table->columns.size()` columns of the target table (including hidden
// `_rowid`) so execution can construct and delete old PK and every
// secondary/unique index key.
// Optional `where_predicate` preserves the full-table `WHERE` predicate for
// single-table `READ COMMITTED` EPQ re-evaluation (`nullptr` when
// `has_from_clause == true`).
//
// When `has_returning == true`, exposes every deleted target user-visible
// column under `table_index`, followed by any joined `USING` columns when
// `has_from_clause == true`.
struct LogicalDelete : LogicalPlanNode {
  std::shared_ptr<const TableCatalogEntry> table;
  std::unique_ptr<BoundExpr> where_predicate;
  bool has_returning = false;
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;
  bool has_from_clause = false;
  std::vector<BoundInlineIndex> inline_indexes;
  std::shared_ptr<const FkCascadeExprMap> fk_cascade_exprs;
  // Synthetic `{table_index, kPartitionTableIdColIdx}` binding when
  // `table->IsPartitionedParent()`.
  std::optional<ColumnBinding> partition_id_binding;

  LogicalDelete(std::shared_ptr<const TableCatalogEntry> tbl,
                std::unique_ptr<LogicalPlanNode> child,
                std::unique_ptr<BoundExpr> where_pred = nullptr,
                bool returning_flag = false,
                uint64_t tbl_idx = ColumnBinding::kInvalidTableIndex,
                bool from_clause_flag = false,
                std::vector<ColumnSchema> extra_returning_schema = {},
                std::vector<ColumnBinding> extra_returning_bindings = {},
                std::shared_ptr<const FkCascadeExprMap> fk_cascades = nullptr,
                std::vector<BoundInlineIndex> inline_idxs = {})
      : LogicalPlanNode(LogicalPlanKind::DELETE,
                        MakeDmlReturningSchema(tbl.get(), returning_flag)),
        table(std::move(tbl)),
        where_predicate(std::move(where_pred)),
        has_returning(returning_flag),
        table_index(tbl_idx),
        has_from_clause(from_clause_flag),
        inline_indexes(std::move(inline_idxs)),
        fk_cascade_exprs(std::move(fk_cascades)) {
    if (has_returning) {
      bindings = MakeSequentialBindings(table_index, schema.size());
      if (has_from_clause &&
          extra_returning_schema.size() == extra_returning_bindings.size()) {
        schema.insert(schema.end(), extra_returning_schema.begin(),
                      extra_returning_schema.end());
        bindings.insert(bindings.end(), extra_returning_bindings.begin(),
                        extra_returning_bindings.end());
      }
    }
    children.push_back(std::move(child));
  }
};

}  // namespace rocksql

#include "optimizer/logical_plan_visitor.hpp"
