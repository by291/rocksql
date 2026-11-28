#pragma once

// =============================================================================
// binder/bound_stmt.hpp — Semantically Bound Top-Level SQL Statements
// =============================================================================
//
// Produced by `Binder::Bind` and consumed by either `Session` (for DDL,
// transaction control, `EXPLAIN`, and `VACUUM`) or `Planner` (for `INSERT`,
// `SELECT`, `UPDATE`, and `DELETE` lowered into `LogicalPlanNode` trees).
// =============================================================================

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "binder/bound_expr.hpp"
#include "catalog/catalog_types.hpp"
#include "catalog/pg_catalog_virtual.hpp"
#include "parser/ast.hpp"
#include "txn/txn.hpp"

namespace rocksql {

// Discriminator for bound SQL statements across M1, M2, and M3.
enum class BoundStmtKind {
  CREATE_TABLE,
  DROP_TABLE,
  INSERT,
  SELECT,
  BEGIN,
  COMMIT,
  ROLLBACK,
  CREATE_INDEX,
  DROP_INDEX,
  UPDATE,
  DELETE,
  EXPLAIN,
  VACUUM,
  ANALYZE
};

// Base class for all bound statements.
struct BoundStatement {
  BoundStmtKind kind;

  explicit BoundStatement(BoundStmtKind k) noexcept : kind(k) {}
  virtual ~BoundStatement() = default;

  BoundStatement(const BoundStatement&) = delete;
  BoundStatement& operator=(const BoundStatement&) = delete;
  BoundStatement(BoundStatement&&) = delete;
  BoundStatement& operator=(BoundStatement&&) = delete;
};

// Bound `CREATE TABLE`: carries a validated `CreateTableRequest` ready for
// `Catalog::CreateTable` under an exclusive schema lock.
struct BoundCreateTable : BoundStatement {
  CreateTableRequest request;

  explicit BoundCreateTable(CreateTableRequest req)
      : BoundStatement(BoundStmtKind::CREATE_TABLE),
        request(std::move(req)) {}
};

// Bound `DROP TABLE`: carries normalized `(schema_name, table_name, if_exists)`.
struct BoundDropTable : BoundStatement {
  std::string schema_name;
  std::string table_name;
  bool if_exists = false;

  BoundDropTable(std::string sch, std::string tbl, bool missing_ok)
      : BoundStatement(BoundStmtKind::DROP_TABLE),
        schema_name(std::move(sch)),
        table_name(std::move(tbl)),
        if_exists(missing_ok) {}
};

// Bound `INSERT INTO table [(cols...)] VALUES (...), ...`.
//
// Invariant:
//   - `column_indices` records the explicitly targeted (or all) user column
//     indices from the statement.
//   - Every row in `rows` is already reordered and aligned to ALL user-visible
//     columns `[0 .. user_col_count - 1]` of `table` (excluding hidden `_rowid`),
//     coerced to each column's declared `LogicalType`, with omitted columns
//     populated as `BoundConstantExpr(Value::Null(col.type))` so
//     `PhysicalInsert` validates `NOT NULL` (`23502`) uniformly.
struct BoundInsert : BoundStatement {
  std::shared_ptr<const TableCatalogEntry> table;
  std::vector<uint32_t> column_indices;
  std::vector<std::vector<std::unique_ptr<BoundExpr>>> rows;

  BoundInsert() noexcept : BoundStatement(BoundStmtKind::INSERT) {}
};

// Single output expression in a `BoundSelect` projection list along with its
// resolved result column name (explicit `AS` alias, column name, or `?column?`).
struct BoundSelectItem {
  std::string name;
  std::unique_ptr<BoundExpr> expr;
};

struct BoundSelect;

// Discriminator for bound `FROM`-clause table expressions.
enum class BoundTableRefKind {
  BASE_TABLE,
  SUBQUERY,
  VIRTUAL_TABLE,
  JOIN,
  TABLE_FUNC
};

// Base class for bound `FROM` trees giving every joined column a flat 0-based
// `col_idx` in the combined `FROM` schema.
struct BoundTableRef {
  BoundTableRefKind kind;

  explicit BoundTableRef(BoundTableRefKind k) noexcept : kind(k) {}
  virtual ~BoundTableRef() = default;

  BoundTableRef(const BoundTableRef&) = delete;
  BoundTableRef& operator=(const BoundTableRef&) = delete;
  BoundTableRef(BoundTableRef&&) = delete;
  BoundTableRef& operator=(BoundTableRef&&) = delete;
};

// Leaf table binding in a `FROM` tree. User columns occupy flat indices
// `[col_offset, col_offset + user_col_count - 1]` in the combined `FROM` row.
struct BoundBaseTableRef : BoundTableRef {
  std::shared_ptr<const TableCatalogEntry> table;
  std::string alias;
  uint32_t col_offset = 0;

  BoundBaseTableRef(std::shared_ptr<const TableCatalogEntry> tbl,
                    std::string tbl_alias, uint32_t offset)
      : BoundTableRef(BoundTableRefKind::BASE_TABLE),
        table(std::move(tbl)),
        alias(std::move(tbl_alias)),
        col_offset(offset) {}
};

// Derived-table or non-recursive CTE binding in a `FROM` tree.
// Output columns occupy flat indices `[col_offset, col_offset +
// col_names.size() - 1]` in the combined `FROM` row, with optional column alias
// overrides already resolved in `col_names`.
struct BoundSubqueryTableRef : BoundTableRef {
  std::unique_ptr<BoundSelect> subquery;
  std::string alias;
  std::vector<std::string> col_names;
  uint32_t col_offset = 0;

  BoundSubqueryTableRef(std::unique_ptr<BoundSelect> sub,
                        std::string sub_alias, std::vector<std::string> cols,
                        uint32_t offset);
  ~BoundSubqueryTableRef() override;
};

// Virtual `pg_catalog` metadata relation leaf in a `FROM` tree.
// Materializes rows lazily from `Catalog*` via `PhysicalVirtualScan`.
struct BoundVirtualTableRef : BoundTableRef {
  const VirtualTable* virtual_table = nullptr;
  std::string table_name;
  std::string alias;
  uint32_t col_offset = 0;

  BoundVirtualTableRef(const VirtualTable* vt, std::string tbl_name,
                       std::string tbl_alias, uint32_t offset)
      : BoundTableRef(BoundTableRefKind::VIRTUAL_TABLE),
        virtual_table(vt),
        table_name(std::move(tbl_name)),
        alias(std::move(tbl_alias)),
        col_offset(offset) {}
};

// Binary relational join node inside a bound `FROM` tree.
// `condition` is `nullptr` only for `JoinType::CROSS`.
struct BoundJoinRef : BoundTableRef {
  JoinType join_type;
  std::unique_ptr<BoundTableRef> left;
  std::unique_ptr<BoundTableRef> right;
  std::unique_ptr<BoundExpr> condition;

  BoundJoinRef(JoinType jt, std::unique_ptr<BoundTableRef> lhs,
               std::unique_ptr<BoundTableRef> rhs,
               std::unique_ptr<BoundExpr> cond)
      : BoundTableRef(BoundTableRefKind::JOIN),
        join_type(jt),
        left(std::move(lhs)),
        right(std::move(rhs)),
        condition(std::move(cond)) {}
};

// Bound table-valued function leaf (`generate_series(start, stop[, step])`).
struct BoundTableFuncRef : BoundTableRef {
  std::string func_name;
  std::vector<std::unique_ptr<BoundExpr>> args;
  std::string alias;
  std::string col_name;
  LogicalType col_type;
  uint32_t col_offset = 0;

  BoundTableFuncRef(std::string fn,
                    std::vector<std::unique_ptr<BoundExpr>> fn_args,
                    std::string tbl_alias, std::string column_name,
                    LogicalType column_type, uint32_t offset)
      : BoundTableRef(BoundTableRefKind::TABLE_FUNC),
        func_name(std::move(fn)),
        args(std::move(fn_args)),
        alias(std::move(tbl_alias)),
        col_name(std::move(column_name)),
        col_type(column_type),
        col_offset(offset) {}
};

// Single bound `ORDER BY` sort key with resolved `is_desc` and `nulls_first`.
struct BoundOrderByItem {
  std::unique_ptr<BoundExpr> expr;
  bool is_desc = false;
  bool nulls_first = false;
};

// Bound `SELECT [DISTINCT] target_list [FROM from_ref] [WHERE ...]
//              [GROUP BY ...] [HAVING ...] [ORDER BY ...] [LIMIT ...] [OFFSET ...]`.
//
// Compatibility & Invariants:
//   - When the query omits `FROM`, `table` and `from_ref` are both `nullptr`.
//   - When `from_ref` is a single `BoundBaseTableRef`, `table` is ALSO set to
//     that table so M1/M2 single-table planners and tests keep working cleanly.
//   - When `from_ref` is a `BoundJoinRef` or `BoundSubqueryTableRef`, `table`
//     is `nullptr`.
//   - `aggregates` contains the deduplicated set of all `BoundAggExpr` nodes
//     referenced across `select_list`, `having_expr`, and `order_by`.
struct BoundSelect : BoundStatement {
  ast::SetOpKind set_op = ast::SetOpKind::NONE;
  std::unique_ptr<BoundSelect> set_left;
  std::unique_ptr<BoundSelect> set_right;
  std::vector<std::vector<std::unique_ptr<BoundExpr>>> values_rows;
  std::shared_ptr<const TableCatalogEntry> table;
  std::unique_ptr<BoundTableRef> from_ref;
  std::vector<BoundSelectItem> select_list;
  std::unique_ptr<BoundExpr> where_expr;
  bool is_distinct = false;
  std::vector<std::unique_ptr<BoundExpr>> group_by;
  std::vector<std::unique_ptr<BoundAggExpr>> aggregates;
  std::unique_ptr<BoundExpr> having_expr;
  std::vector<BoundOrderByItem> order_by;
  std::optional<int64_t> limit;
  std::optional<int64_t> offset;

  BoundSelect() noexcept;
  ~BoundSelect() override;
};

inline BoundSubqueryTableRef::BoundSubqueryTableRef(
    std::unique_ptr<BoundSelect> sub, std::string sub_alias,
    std::vector<std::string> cols, uint32_t offset)
    : BoundTableRef(BoundTableRefKind::SUBQUERY),
      subquery(std::move(sub)),
      alias(std::move(sub_alias)),
      col_names(std::move(cols)),
      col_offset(offset) {}

inline BoundSubqueryTableRef::~BoundSubqueryTableRef() = default;

inline BoundSelect::BoundSelect() noexcept
    : BoundStatement(BoundStmtKind::SELECT) {}

inline BoundSelect::~BoundSelect() = default;

// Bound `BEGIN` / `START TRANSACTION` with validated isolation level.
struct BoundBegin : BoundStatement {
  IsolationLevel isolation_level = IsolationLevel::REPEATABLE_READ;

  explicit BoundBegin(
      IsolationLevel iso = IsolationLevel::REPEATABLE_READ) noexcept
      : BoundStatement(BoundStmtKind::BEGIN), isolation_level(iso) {}
};

// Bound `COMMIT`.
struct BoundCommit : BoundStatement {
  BoundCommit() noexcept : BoundStatement(BoundStmtKind::COMMIT) {}
};

// Bound `ROLLBACK`.
struct BoundRollback : BoundStatement {
  BoundRollback() noexcept : BoundStatement(BoundStmtKind::ROLLBACK) {}
};

// Bound `CREATE [UNIQUE] INDEX`: carries a validated `CreateIndexRequest`
// whose column names have been resolved to 0-based user column indices.
struct BoundCreateIndex : BoundStatement {
  CreateIndexRequest request;

  explicit BoundCreateIndex(CreateIndexRequest req)
      : BoundStatement(BoundStmtKind::CREATE_INDEX),
        request(std::move(req)) {}
};

// Bound `DROP INDEX`: carries normalized `(schema_name, index_name, if_exists)`.
struct BoundDropIndex : BoundStatement {
  std::string schema_name;
  std::string index_name;
  bool if_exists = false;

  BoundDropIndex(std::string sch, std::string idx, bool missing_ok)
      : BoundStatement(BoundStmtKind::DROP_INDEX),
        schema_name(std::move(sch)),
        index_name(std::move(idx)),
        if_exists(missing_ok) {}
};

// Single validated `col_idx = coerced_value` assignment in `BoundUpdate`.
struct BoundUpdateAssignment {
  uint32_t col_idx = 0;
  std::unique_ptr<BoundExpr> value;
};

// Bound `UPDATE table SET ... [WHERE predicate]`.
// Every assignment's RHS expression is bound in the target table's scope and
// coerced to the target column's declared `LogicalType`.
struct BoundUpdate : BoundStatement {
  std::shared_ptr<const TableCatalogEntry> table;
  std::vector<BoundUpdateAssignment> assignments;
  std::unique_ptr<BoundExpr> where_expr;

  BoundUpdate() noexcept : BoundStatement(BoundStmtKind::UPDATE) {}
};

// Bound `DELETE FROM table [WHERE predicate]`.
struct BoundDelete : BoundStatement {
  std::shared_ptr<const TableCatalogEntry> table;
  std::unique_ptr<BoundExpr> where_expr;

  BoundDelete() noexcept : BoundStatement(BoundStmtKind::DELETE) {}
};

// Bound `EXPLAIN [ANALYZE] <SELECT | INSERT | UPDATE | DELETE>`.
struct BoundExplain : BoundStatement {
  std::unique_ptr<BoundStatement> inner;
  bool analyze = false;

  explicit BoundExplain(std::unique_ptr<BoundStatement> inner_stmt,
                        bool analyze_flag = false)
      : BoundStatement(BoundStmtKind::EXPLAIN),
        inner(std::move(inner_stmt)),
        analyze(analyze_flag) {}
};

// Bound `VACUUM`.
struct BoundVacuum : BoundStatement {
  BoundVacuum() noexcept : BoundStatement(BoundStmtKind::VACUUM) {}
};

// Bound `ANALYZE [table]`. `table == std::nullopt` analyzes all tables.
struct BoundAnalyze : BoundStatement {
  std::optional<std::shared_ptr<const TableCatalogEntry>> table;

  BoundAnalyze() noexcept : BoundStatement(BoundStmtKind::ANALYZE) {}
  explicit BoundAnalyze(std::shared_ptr<const TableCatalogEntry> tbl)
      : BoundStatement(BoundStmtKind::ANALYZE), table(std::move(tbl)) {}
};

}  // namespace rocksql
