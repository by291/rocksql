#pragma once

// =============================================================================
// planner/logical_plan.hpp — Relational Logical Plan IR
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
#include "txn/spill_store.hpp"
#include "binder/bound_stmt.hpp"
#include "catalog/catalog_types.hpp"
#include "catalog/pg_catalog_virtual.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "function/table_function.hpp"
#include "txn/lock_manager.hpp"

namespace rocksql {

// Output column descriptor shared across LogicalPlan, PhysicalPlan, and
// QueryResult schemas.
struct ColumnSchema {
  std::string name;
  LogicalType type;

  bool operator==(const ColumnSchema&) const = default;
};

// Single range bound on the index key column immediately following
// `IndexScanRange::eq_prefix_exprs`. `expr` is a scan-invariant scalar
// expression (constant, parameter `$n`, outer column reference, or pure scalar
// expression; or an outer-relation column ref inside INLJ) evaluated before
// constructing RocksDB seek keys.
struct IndexKeyBound {
  std::unique_ptr<BoundExpr> expr;
  bool inclusive = true;

  [[nodiscard]] IndexKeyBound Clone() const {
    return IndexKeyBound{expr ? expr->Clone() : nullptr, inclusive};
  }
};

// One contiguous key-space interval on an index:
//   - `eq_prefix_exprs`: expressions matching leading key columns `[0 .. m-1]`,
//     coerced to each key column's exact `LogicalType`.
//   - `range_low` / `range_high`: optional SQL-space lower/upper bounds on key
//     column `m` (translated into bytewise `[start_key, end_key)` scans by
//     `PhysicalIndexScan`, including `DESC` inversion and NULL exclusion).
//   - `is_point_lookup`: true iff `range_low` and `range_high` are both absent,
//     all key columns are equality-matched, and the candidate index is unique
//     (PRIMARY KEY or `index->is_unique`).
struct IndexScanRange {
  std::vector<std::unique_ptr<BoundExpr>> eq_prefix_exprs;
  std::optional<IndexKeyBound> range_low;
  std::optional<IndexKeyBound> range_high;
  bool is_point_lookup = false;
  // When true, excludes SQL NULLs on the range column `key_cols[eq_prefix.size()]`
  // at the RocksDB storage boundary (`ASC`: `[base, base+'\x01')`; `DESC`:
  // `[base+'\xFF', PrefixUpperBound(base))`; unique: skips `0x00` NULL
  // partition). Used by `Index-Only MIN/MAX` single-seek scans.
  bool exclude_range_col_nulls = false;

  IndexScanRange() = default;
  IndexScanRange(const IndexScanRange&) = delete;
  IndexScanRange& operator=(const IndexScanRange&) = delete;
  IndexScanRange(IndexScanRange&&) noexcept = default;
  IndexScanRange& operator=(IndexScanRange&&) noexcept = default;

  [[nodiscard]] IndexScanRange Clone() const {
    IndexScanRange copy;
    copy.eq_prefix_exprs.reserve(eq_prefix_exprs.size());
    for (const auto& e : eq_prefix_exprs) {
      copy.eq_prefix_exprs.push_back(e ? e->Clone() : nullptr);
    }
    if (range_low.has_value()) {
      copy.range_low = range_low->Clone();
    }
    if (range_high.has_value()) {
      copy.range_high = range_high->Clone();
    }
    copy.is_point_lookup = is_point_lookup;
    copy.exclude_range_col_nulls = exclude_range_col_nulls;
    return copy;
  }
};

// Access-path specification selected by the Planner/Optimizer:
//   - `index == std::nullopt`: Primary Key scan on `table->pk_col_indices`.
//   - `index.has_value()`: Secondary or unique index scan on `*index`.
//   - `ranges`: One or more key-space intervals (`IN`, `OR`, `NOT BETWEEN`,
//     prefix `LIKE`, or single point/range). At runtime, `PhysicalIndexScan`
//     evaluates each range independently, drops NULL-bound ranges, and either
//     deduplicates exact point keys (`AllPointLookups()`) or sorts and
//     coalesces overlapping bytewise `[start_key, end_key)` intervals so every
//     matching row is emitted at most once.
//   - `is_covering`: True iff this is a secondary index scan AND every column
//     in `projected_col_indices` is present in `(index->key_columns U
//     table->pk_col_indices)`. Always `false` for PK scans (which already read
//     the clustered table row directly).
struct IndexScanSpec {
  std::optional<IndexCatalogEntry> index;
  std::vector<IndexScanRange> ranges;
  bool is_covering = false;

  // Direction in which RocksDB / `TxnWriteBuffer` keys are scanned (`FORWARD`
  // ascending vs `BACKWARD` descending). Used by order-driven index
  // selection (`ORDER BY col DESC LIMIT N` without `Sort`).
  ScanDirection scan_direction = ScanDirection::FORWARD;

  // Optional NULL-partition ordering override for single-column nullable unique
  // indexes (`0x00` NULLs vs `0x01` non-NULLs): `true` visits `0x00` first
  // (`NULLS FIRST`), `false` visits `0x01` first (`NULLS LAST`). When unset,
  // defaults to PostgreSQL natural index order (`is_desc ^ (BACKWARD)`).
  std::optional<bool> unique_nulls_first;

  IndexScanSpec() = default;
  IndexScanSpec(const IndexScanSpec&) = delete;
  IndexScanSpec& operator=(const IndexScanSpec&) = delete;
  IndexScanSpec(IndexScanSpec&&) noexcept = default;
  IndexScanSpec& operator=(IndexScanSpec&&) noexcept = default;

  // Returns true iff `ranges` is non-empty and every range is a full-key
  // unique point lookup eligible for the `txn_->Get` fast path.
  [[nodiscard]] bool AllPointLookups() const noexcept {
    if (ranges.empty()) {
      return false;
    }
    for (const IndexScanRange& r : ranges) {
      if (!r.is_point_lookup) {
        return false;
      }
    }
    return true;
  }

  // Returns true iff this spec represents an unbounded full-index scan
  // (single empty range with no equality prefix and no range bounds).
  [[nodiscard]] bool IsFullIndexScan() const noexcept {
    if (ranges.size() != 1) {
      return false;
    }
    const IndexScanRange& r = ranges[0];
    return !r.is_point_lookup && r.eq_prefix_exprs.empty() &&
           !r.range_low.has_value() && !r.range_high.has_value() &&
           !r.exclude_range_col_nulls;
  }

  [[nodiscard]] IndexScanSpec Clone() const {
    IndexScanSpec copy;
    copy.index = index;
    copy.ranges.reserve(ranges.size());
    for (const IndexScanRange& r : ranges) {
      copy.ranges.push_back(r.Clone());
    }
    copy.is_covering = is_covering;
    copy.scan_direction = scan_direction;
    copy.unique_nulls_first = unique_nulls_first;
    return copy;
  }
};

// Discriminator for logical plan operators.
enum class LogicalPlanKind {
  GET,
  VIRTUAL_SCAN,
  INDEX_SCAN,
  MULTI_INDEX_SCAN,
  TABLE_FUNC,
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
  INDEX_NESTED_LOOP_JOIN,
  AGGREGATE,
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
  // Optimizer-only Stage 3 alignment hint set by DPhyp Pareto join ordering
  // when PK-ordered `SeqScan` was chosen over a filter-only secondary
  // `IndexScan` to avoid a downstream `Sort` (or enable zero-sort `MergeJoin` /
  // `StreamAgg`).
  bool prefer_pk_order = false;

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

// Index-backed point or range scan source produced by index selection.
// Inherits `table_index` from the `LogicalGet` it replaces so all upstream
// `ColumnBinding` references stay valid without remapping.
struct LogicalIndexScan : LogicalPlanNode {
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;
  std::shared_ptr<const TableCatalogEntry> table;
  IndexScanSpec spec;
  std::vector<uint32_t> projected_col_indices;
  // Optimizer-only metadata carried from the replaced `LogicalGet`.
  std::vector<BoundCheckConstraint> check_constraints;

  LogicalIndexScan(std::shared_ptr<const TableCatalogEntry> tbl,
                   IndexScanSpec scan_spec,
                   std::vector<uint32_t> col_indices,
                   std::vector<ColumnSchema> out_schema,
                   uint64_t tbl_idx = AllocateTableIndex(),
                   std::vector<BoundCheckConstraint> checks = {})
      : LogicalPlanNode(LogicalPlanKind::INDEX_SCAN, std::move(out_schema),
                        MakeProjectedBindings(tbl_idx, col_indices)),
        table_index(tbl_idx),
        table(std::move(tbl)),
        spec(std::move(scan_spec)),
        projected_col_indices(std::move(col_indices)),
        check_constraints(std::move(checks)) {}
};

// Combination operator for `LogicalMultiIndexScan` /
// `PhysicalMultiIndexScanNode` PK-RID merge scans.
enum class MultiIndexCombineOp : uint8_t {
  BITMAP_OR = 0,
  BITMAP_AND = 1,
};

// Multi-index PK-RID merge scan combining `2..8` MVCC-visible index branches
// (`BITMAP_OR` union or `BITMAP_AND` intersection) before clustered ascending
// PK base-table fetches.
//   - Inherits `table_index` from the `LogicalGet` it replaces so upstream
//     bindings remain invariant.
//   - `fallback_predicate` holds ONLY the exact consumed conjunct(s) in full
//     base-table binding space `{table_index, col_idx}` for runtime `work_mem`
//     fallback to streaming `SeqScan`; it is intentionally excluded from
//     `ColumnPruner` so `projected_col_indices` stays minimal (e.g., empty for
//     `COUNT(*)`).
struct LogicalMultiIndexScan : LogicalPlanNode {
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;
  std::shared_ptr<const TableCatalogEntry> table;
  MultiIndexCombineOp combine_op = MultiIndexCombineOp::BITMAP_OR;
  std::vector<IndexScanSpec> branches;
  std::vector<uint32_t> projected_col_indices;
  std::vector<BoundCheckConstraint> check_constraints;
  std::unique_ptr<BoundExpr> fallback_predicate;

  LogicalMultiIndexScan(std::shared_ptr<const TableCatalogEntry> tbl,
                        MultiIndexCombineOp op,
                        std::vector<IndexScanSpec> scan_branches,
                        std::vector<uint32_t> col_indices,
                        std::vector<ColumnSchema> out_schema,
                        uint64_t tbl_idx = AllocateTableIndex(),
                        std::vector<BoundCheckConstraint> checks = {},
                        std::unique_ptr<BoundExpr> fallback_pred = nullptr)
      : LogicalPlanNode(LogicalPlanKind::MULTI_INDEX_SCAN,
                        std::move(out_schema),
                        MakeProjectedBindings(tbl_idx, col_indices)),
        table_index(tbl_idx),
        table(std::move(tbl)),
        combine_op(op),
        branches(std::move(scan_branches)),
        projected_col_indices(std::move(col_indices)),
        check_constraints(std::move(checks)),
        fallback_predicate(std::move(fallback_pred)) {}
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
      : LogicalPlanNode(
            LogicalPlanKind::VALUES, std::move(out_schema),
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

  LogicalTableFunc(const TableFunction* fn,
                   std::vector<std::unique_ptr<BoundExpr>> fn_args,
                   std::shared_ptr<const TableFuncBindData> bdata,
                   std::vector<ColumnSchema> out_schema,
                   uint64_t tbl_idx = AllocateTableIndex())
      : LogicalPlanNode(LogicalPlanKind::TABLE_FUNC, std::move(out_schema),
                        MakeSequentialBindings(tbl_idx, 0)),
        table_index(tbl_idx),
        func(fn),
        args(std::move(fn_args)),
        bind_data(std::move(bdata)) {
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
      : LogicalPlanNode(
            LogicalPlanKind::CTE_SCAN, std::move(out_schema),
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
      : LogicalPlanNode(
            LogicalPlanKind::PROJECTION, std::move(out_schema),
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
      : LogicalPlanNode(
            LogicalPlanKind::SUBQUERY, std::move(out_schema),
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
  // Optimizer-only Stage 3 alignment hint set by DPhyp Pareto join ordering so
  // `SelectIndexesInPlan` respects property-aware (`PREFER_MERGE` /
  // `PREFER_INLJ`) and Runtime-Filter-aware (`PREFER_HASH_WITH_RF`) join
  // algorithm choices.
  enum class JoinOrderHint : uint8_t {
    NONE = 0,
    PREFER_HASH_WITH_RF = 1,
    PREFER_MERGE = 2,
    PREFER_INLJ = 3,
  };

  JoinType join_type;
  std::unique_ptr<BoundExpr> condition;
  std::unique_ptr<BoundExpr> mark_test_expr;
  bool mark_null_aware = false;
  ColumnBinding mark_binding;
  std::string mark_col_name;
  JoinOrderHint order_hint = JoinOrderHint::NONE;
  // Cost credit associated with `order_hint`: downstream sort cost saved by
  // `PREFER_INLJ`, or expected Runtime Filter pruning savings for
  // `PREFER_HASH_WITH_RF`.
  double order_hint_credit = 0.0;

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
    if (jt == JoinType::SEMI || jt == JoinType::ANTI) {
      return lhs;
    }
    if (jt == JoinType::MARK) {
      std::vector<ColumnSchema> out = lhs;
      out.push_back(ColumnSchema{std::string(mark_name),
                                 LogicalType{TypeId::BOOLEAN}});
      return out;
    }
    return ConcatSchemas(lhs, rhs);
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
      : LogicalPlanNode(
            LogicalPlanKind::DEPENDENT_JOIN,
            LogicalJoin::JoinOutputSchema(jt, left->schema, right->schema,
                                          m_col_name),
            LogicalJoin::JoinOutputBindings(jt, left->bindings, right->bindings,
                                            m_binding)),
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

// Cost-based Index Nested Loop Join (INLJ) node selected in Pass 5:
//   - `children[0]` is the outer driver subtree (streamed without inner
//     materialization).
//   - `children[1]` is always a `LogicalIndexScan` on the inner base table
//     whose `spec.ranges` expressions reference outer `ColumnBinding`s and/or
//     scan-invariant expressions.
//   - `join_type` is one of `INNER`, `LEFT`, `SEMI`, `ANTI` (`RIGHT` joins
//     eligible for INLJ are flipped to `LEFT` with `output_outer_first = false`).
//   - When `join_type` is `SEMI`/`ANTI`, `output_outer_first` is `true` and
//     `schema`/`bindings` equal `outer` ONLY. Otherwise, `schema`/`bindings`
//     are `outer || inner` (`output_outer_first == true`) or `inner || outer`
//     (`output_outer_first == false`), preserving logical `left || right`.
//   - `inner_residual_filter` (optional) holds unconsumed inner-only predicates
//     evaluated on probed inner rows before match determination.
//   - `residual_condition` (optional) holds unconsumed join predicates over
//     `outer U inner` evaluated before match determination / NULL-padding.
struct LogicalIndexNestedLoopJoin : LogicalPlanNode {
  JoinType join_type;
  bool output_outer_first = true;
  std::unique_ptr<BoundExpr> inner_residual_filter;
  std::unique_ptr<BoundExpr> residual_condition;

  [[nodiscard]] static std::vector<ColumnSchema> InljOutputSchema(
      JoinType jt, bool outer_first, const std::vector<ColumnSchema>& outer,
      const std::vector<ColumnSchema>& inner) {
    if (jt == JoinType::SEMI || jt == JoinType::ANTI) {
      return outer;
    }
    return outer_first ? LogicalJoin::ConcatSchemas(outer, inner)
                       : LogicalJoin::ConcatSchemas(inner, outer);
  }

  [[nodiscard]] static std::vector<ColumnBinding> InljOutputBindings(
      JoinType jt, bool outer_first, const std::vector<ColumnBinding>& outer,
      const std::vector<ColumnBinding>& inner) {
    if (jt == JoinType::SEMI || jt == JoinType::ANTI) {
      return outer;
    }
    return outer_first
               ? LogicalJoin::JoinOutputBindings(JoinType::INNER, outer, inner)
               : LogicalJoin::JoinOutputBindings(JoinType::INNER, inner, outer);
  }

  LogicalIndexNestedLoopJoin(JoinType jt, bool outer_first,
                             std::unique_ptr<BoundExpr> inner_filter,
                             std::unique_ptr<BoundExpr> residual_cond,
                             std::unique_ptr<LogicalPlanNode> outer,
                             std::unique_ptr<LogicalIndexScan> inner)
      : LogicalPlanNode(
            LogicalPlanKind::INDEX_NESTED_LOOP_JOIN,
            InljOutputSchema(jt, outer_first, outer->schema, inner->schema),
            InljOutputBindings(jt, outer_first, outer->bindings,
                               inner->bindings)),
        join_type(jt),
        output_outer_first(outer_first),
        inner_residual_filter(std::move(inner_filter)),
        residual_condition(std::move(residual_cond)) {
    children.push_back(std::move(outer));
    children.push_back(std::move(inner));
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
      : LogicalPlanNode(
            LogicalPlanKind::AGGREGATE, std::move(out_schema),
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
      bindings.push_back(
          ColumnBinding{table_index, static_cast<uint32_t>(i)});
    }
    children.push_back(std::move(child));
  }
};

// Ranking function kind supported by `LogicalPartitionedTopN` and
// `PhysicalPartitionedTopNNode`.
enum class PartitionedTopNFunc : uint8_t {
  ROW_NUMBER = 0,
  RANK = 1,
  DENSE_RANK = 2,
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
};

// Target base relation descriptor carried by `PhysicalLockRowsNode`.
// `pk_col_positions` holds 0-based indices into the operator's child
// `DataChunk` corresponding to `table->pk_col_indices`.
struct RowLockPlanTarget {
  std::shared_ptr<const TableCatalogEntry> table;
  std::vector<uint32_t> pk_col_positions;
  RowLockMode mode = RowLockMode::EXCLUSIVE;
  LockWaitPolicy wait_policy = LockWaitPolicy::BLOCK;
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
                  std::unique_ptr<BoundExpr> epq_pred,
                  bool streaming_for_limit,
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

  LogicalInsert(std::shared_ptr<const TableCatalogEntry> tbl,
                std::vector<uint32_t> col_indices,
                std::unique_ptr<LogicalPlanNode> child,
                bool returning_flag = false,
                uint64_t tbl_idx = ColumnBinding::kInvalidTableIndex,
                std::optional<BoundOnConflict> conflict_clause = std::nullopt,
                std::vector<BoundCheckConstraint> checks = {})
      : LogicalPlanNode(LogicalPlanKind::INSERT,
                        MakeDmlReturningSchema(tbl.get(), returning_flag)),
        table(std::move(tbl)),
        column_indices(std::move(col_indices)),
        has_returning(returning_flag),
        table_index(tbl_idx),
        on_conflict(std::move(conflict_clause)),
        check_constraints(std::move(checks)) {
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

  LogicalUpdate(std::shared_ptr<const TableCatalogEntry> tbl,
                std::vector<BoundUpdateAssignment> assigns,
                std::unique_ptr<LogicalPlanNode> child,
                std::unique_ptr<BoundExpr> where_pred = nullptr,
                bool returning_flag = false,
                uint64_t tbl_idx = ColumnBinding::kInvalidTableIndex,
                bool from_clause_flag = false,
                std::vector<ColumnSchema> extra_returning_schema = {},
                std::vector<ColumnBinding> extra_returning_bindings = {},
                std::vector<BoundCheckConstraint> checks = {})
      : LogicalPlanNode(LogicalPlanKind::UPDATE,
                        MakeDmlReturningSchema(tbl.get(), returning_flag)),
        table(std::move(tbl)),
        assignments(std::move(assigns)),
        where_predicate(std::move(where_pred)),
        has_returning(returning_flag),
        table_index(tbl_idx),
        has_from_clause(from_clause_flag),
        check_constraints(std::move(checks)) {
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

  LogicalDelete(std::shared_ptr<const TableCatalogEntry> tbl,
                std::unique_ptr<LogicalPlanNode> child,
                std::unique_ptr<BoundExpr> where_pred = nullptr,
                bool returning_flag = false,
                uint64_t tbl_idx = ColumnBinding::kInvalidTableIndex,
                bool from_clause_flag = false,
                std::vector<ColumnSchema> extra_returning_schema = {},
                std::vector<ColumnBinding> extra_returning_bindings = {})
      : LogicalPlanNode(LogicalPlanKind::DELETE,
                        MakeDmlReturningSchema(tbl.get(), returning_flag)),
        table(std::move(tbl)),
        where_predicate(std::move(where_pred)),
        has_returning(returning_flag),
        table_index(tbl_idx),
        has_from_clause(from_clause_flag) {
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

// =============================================================================
// Generic LogicalPlanNode Expression Traversal Helpers
// =============================================================================
//
// Exhaustively visits every owned `std::unique_ptr<BoundExpr>` slot on `node`
// (without descending into `node.children`). Centralizes the 26-variant
// `LogicalPlanKind` expression dispatch so optimizer and analysis passes do
// not duplicate large per-kind switches.

template <typename Fn>
void ForEachLogicalNodeExprMut(LogicalPlanNode& node, Fn&& fn) {
  auto visit = [&](std::unique_ptr<BoundExpr>& slot) {
    if (slot != nullptr) {
      fn(slot);
    }
  };

  auto visit_ranges = [&](std::vector<IndexScanRange>& ranges) {
    for (IndexScanRange& rng : ranges) {
      for (auto& eq : rng.eq_prefix_exprs) {
        visit(eq);
      }
      if (rng.range_low.has_value()) {
        visit(rng.range_low->expr);
      }
      if (rng.range_high.has_value()) {
        visit(rng.range_high->expr);
      }
    }
  };

  switch (node.kind) {
    case LogicalPlanKind::GET:
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::UNION:
    case LogicalPlanKind::SET_OP:
    case LogicalPlanKind::CTE_ANCHOR:
    case LogicalPlanKind::CTE_SCAN:
    case LogicalPlanKind::RECURSIVE_UNION:
    case LogicalPlanKind::WORK_TABLE_SCAN:
    case LogicalPlanKind::SUBQUERY:
    case LogicalPlanKind::DISTINCT:
      return;

    case LogicalPlanKind::INDEX_SCAN: {
      visit_ranges(static_cast<LogicalIndexScan&>(node).spec.ranges);
      return;
    }

    case LogicalPlanKind::MULTI_INDEX_SCAN: {
      auto& ms = static_cast<LogicalMultiIndexScan&>(node);
      for (IndexScanSpec& br : ms.branches) {
        visit_ranges(br.ranges);
      }
      visit(ms.fallback_predicate);
      return;
    }

    case LogicalPlanKind::TABLE_FUNC: {
      for (auto& arg : static_cast<LogicalTableFunc&>(node).args) {
        visit(arg);
      }
      return;
    }

    case LogicalPlanKind::VALUES: {
      for (auto& row : static_cast<LogicalValues&>(node).rows) {
        for (auto& cell : row) {
          visit(cell);
        }
      }
      return;
    }

    case LogicalPlanKind::FILTER: {
      visit(static_cast<LogicalFilter&>(node).predicate);
      return;
    }

    case LogicalPlanKind::PROJECTION: {
      for (auto& expr : static_cast<LogicalProjection&>(node).expressions) {
        visit(expr);
      }
      return;
    }

    case LogicalPlanKind::JOIN: {
      auto& join = static_cast<LogicalJoin&>(node);
      visit(join.condition);
      visit(join.mark_test_expr);
      return;
    }

    case LogicalPlanKind::DEPENDENT_JOIN: {
      auto& dj = static_cast<LogicalDependentJoin&>(node);
      visit(dj.condition);
      visit(dj.mark_test_expr);
      return;
    }

    case LogicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
      auto& inlj = static_cast<LogicalIndexNestedLoopJoin&>(node);
      visit(inlj.inner_residual_filter);
      visit(inlj.residual_condition);
      return;
    }

    case LogicalPlanKind::AGGREGATE: {
      auto& agg = static_cast<LogicalAggregate&>(node);
      for (auto& gb : agg.group_by) {
        visit(gb);
      }
      for (auto& a : agg.aggregates) {
        if (a == nullptr) continue;
        for (auto& arg : a->args) {
          visit(arg);
        }
        visit(a->filter_expr);
      }
      return;
    }

    case LogicalPlanKind::WINDOW: {
      auto& win = static_cast<LogicalWindow&>(node);
      for (auto& p : win.partition_by) {
        visit(p);
      }
      for (auto& ob : win.order_by) {
        visit(ob.expr);
      }
      for (auto& w : win.windows) {
        if (w == nullptr) continue;
        for (auto& arg : w->args) {
          visit(arg);
        }
        visit(w->filter_expr);
        for (auto& p : w->partition_by) {
          visit(p);
        }
        for (auto& ob : w->order_by) {
          visit(ob.expr);
        }
        visit(w->frame.start.offset);
        visit(w->frame.end.offset);
      }
      return;
    }

    case LogicalPlanKind::PARTITIONED_TOP_N: {
      auto& ptn = static_cast<LogicalPartitionedTopN&>(node);
      for (auto& p : ptn.partition_by) {
        visit(p);
      }
      for (auto& ob : ptn.order_by) {
        visit(ob.expr);
      }
      return;
    }

    case LogicalPlanKind::SORT: {
      for (auto& ob : static_cast<LogicalSort&>(node).order_by) {
        visit(ob.expr);
      }
      return;
    }

    case LogicalPlanKind::LIMIT: {
      auto& lim = static_cast<LogicalLimit&>(node);
      visit(lim.limit);
      visit(lim.offset);
      return;
    }

    case LogicalPlanKind::LOCK_ROWS: {
      visit(static_cast<LogicalLockRows&>(node).epq_filter_predicate);
      return;
    }

    case LogicalPlanKind::INSERT: {
      auto& ins = static_cast<LogicalInsert&>(node);
      if (ins.on_conflict.has_value()) {
        for (BoundUpdateAssignment& assign : ins.on_conflict->assignments) {
          visit(assign.value);
        }
        visit(ins.on_conflict->where_expr);
      }
      for (BoundCheckConstraint& chk : ins.check_constraints) {
        visit(chk.expr);
      }
      return;
    }

    case LogicalPlanKind::UPDATE: {
      auto& upd = static_cast<LogicalUpdate&>(node);
      for (BoundUpdateAssignment& assign : upd.assignments) {
        visit(assign.value);
      }
      visit(upd.where_predicate);
      for (BoundCheckConstraint& chk : upd.check_constraints) {
        visit(chk.expr);
      }
      return;
    }

    case LogicalPlanKind::DELETE: {
      visit(static_cast<LogicalDelete&>(node).where_predicate);
      return;
    }
  }
}

template <typename Fn>
void ForEachLogicalNodeExpr(const LogicalPlanNode& node, Fn&& fn) {
  auto visit = [&](const std::unique_ptr<BoundExpr>& slot) {
    if (slot != nullptr) {
      fn(*slot);
    }
  };

  auto visit_ranges = [&](const std::vector<IndexScanRange>& ranges) {
    for (const IndexScanRange& rng : ranges) {
      for (const auto& eq : rng.eq_prefix_exprs) {
        visit(eq);
      }
      if (rng.range_low.has_value()) {
        visit(rng.range_low->expr);
      }
      if (rng.range_high.has_value()) {
        visit(rng.range_high->expr);
      }
    }
  };

  switch (node.kind) {
    case LogicalPlanKind::GET:
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::UNION:
    case LogicalPlanKind::SET_OP:
    case LogicalPlanKind::CTE_ANCHOR:
    case LogicalPlanKind::CTE_SCAN:
    case LogicalPlanKind::RECURSIVE_UNION:
    case LogicalPlanKind::WORK_TABLE_SCAN:
    case LogicalPlanKind::SUBQUERY:
    case LogicalPlanKind::DISTINCT:
      return;

    case LogicalPlanKind::INDEX_SCAN: {
      visit_ranges(static_cast<const LogicalIndexScan&>(node).spec.ranges);
      return;
    }

    case LogicalPlanKind::MULTI_INDEX_SCAN: {
      const auto& ms = static_cast<const LogicalMultiIndexScan&>(node);
      for (const IndexScanSpec& br : ms.branches) {
        visit_ranges(br.ranges);
      }
      visit(ms.fallback_predicate);
      return;
    }

    case LogicalPlanKind::TABLE_FUNC: {
      for (const auto& arg : static_cast<const LogicalTableFunc&>(node).args) {
        visit(arg);
      }
      return;
    }

    case LogicalPlanKind::VALUES: {
      for (const auto& row : static_cast<const LogicalValues&>(node).rows) {
        for (const auto& cell : row) {
          visit(cell);
        }
      }
      return;
    }

    case LogicalPlanKind::FILTER: {
      visit(static_cast<const LogicalFilter&>(node).predicate);
      return;
    }

    case LogicalPlanKind::PROJECTION: {
      for (const auto& expr :
           static_cast<const LogicalProjection&>(node).expressions) {
        visit(expr);
      }
      return;
    }

    case LogicalPlanKind::JOIN: {
      const auto& join = static_cast<const LogicalJoin&>(node);
      visit(join.condition);
      visit(join.mark_test_expr);
      return;
    }

    case LogicalPlanKind::DEPENDENT_JOIN: {
      const auto& dj = static_cast<const LogicalDependentJoin&>(node);
      visit(dj.condition);
      visit(dj.mark_test_expr);
      return;
    }

    case LogicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
      const auto& inlj = static_cast<const LogicalIndexNestedLoopJoin&>(node);
      visit(inlj.inner_residual_filter);
      visit(inlj.residual_condition);
      return;
    }

    case LogicalPlanKind::AGGREGATE: {
      const auto& agg = static_cast<const LogicalAggregate&>(node);
      for (const auto& gb : agg.group_by) {
        visit(gb);
      }
      for (const auto& a : agg.aggregates) {
        if (a == nullptr) continue;
        for (const auto& arg : a->args) {
          visit(arg);
        }
        visit(a->filter_expr);
      }
      return;
    }

    case LogicalPlanKind::WINDOW: {
      const auto& win = static_cast<const LogicalWindow&>(node);
      for (const auto& p : win.partition_by) {
        visit(p);
      }
      for (const auto& ob : win.order_by) {
        visit(ob.expr);
      }
      for (const auto& w : win.windows) {
        if (w == nullptr) continue;
        for (const auto& arg : w->args) {
          visit(arg);
        }
        visit(w->filter_expr);
        for (const auto& p : w->partition_by) {
          visit(p);
        }
        for (const auto& ob : w->order_by) {
          visit(ob.expr);
        }
        visit(w->frame.start.offset);
        visit(w->frame.end.offset);
      }
      return;
    }

    case LogicalPlanKind::PARTITIONED_TOP_N: {
      const auto& ptn = static_cast<const LogicalPartitionedTopN&>(node);
      for (const auto& p : ptn.partition_by) {
        visit(p);
      }
      for (const auto& ob : ptn.order_by) {
        visit(ob.expr);
      }
      return;
    }

    case LogicalPlanKind::SORT: {
      for (const auto& ob : static_cast<const LogicalSort&>(node).order_by) {
        visit(ob.expr);
      }
      return;
    }

    case LogicalPlanKind::LIMIT: {
      const auto& lim = static_cast<const LogicalLimit&>(node);
      visit(lim.limit);
      visit(lim.offset);
      return;
    }

    case LogicalPlanKind::LOCK_ROWS: {
      visit(static_cast<const LogicalLockRows&>(node).epq_filter_predicate);
      return;
    }

    case LogicalPlanKind::INSERT: {
      const auto& ins = static_cast<const LogicalInsert&>(node);
      if (ins.on_conflict.has_value()) {
        for (const BoundUpdateAssignment& assign :
             ins.on_conflict->assignments) {
          visit(assign.value);
        }
        visit(ins.on_conflict->where_expr);
      }
      for (const BoundCheckConstraint& chk : ins.check_constraints) {
        visit(chk.expr);
      }
      return;
    }

    case LogicalPlanKind::UPDATE: {
      const auto& upd = static_cast<const LogicalUpdate&>(node);
      for (const BoundUpdateAssignment& assign : upd.assignments) {
        visit(assign.value);
      }
      visit(upd.where_predicate);
      for (const BoundCheckConstraint& chk : upd.check_constraints) {
        visit(chk.expr);
      }
      return;
    }

    case LogicalPlanKind::DELETE: {
      visit(static_cast<const LogicalDelete&>(node).where_predicate);
      return;
    }
  }
}

}  // namespace rocksql
