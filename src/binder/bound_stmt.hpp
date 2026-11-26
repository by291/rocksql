#pragma once

// =============================================================================
// binder/bound_stmt.hpp — Semantically Bound Top-Level SQL Statements
// =============================================================================
//
// Produced by `Binder::Bind` and consumed by either `Session` (for DDL
// statements executed directly against `Catalog`) or `Planner` (for `INSERT`
// and `SELECT` queries lowered into `LogicalPlanNode` trees).
// =============================================================================

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "binder/bound_expr.hpp"
#include "catalog/catalog_types.hpp"

namespace rocksql {

// Discriminator for bound SQL statements in M1.
enum class BoundStmtKind {
  CREATE_TABLE,
  DROP_TABLE,
  INSERT,
  SELECT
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

// Bound `SELECT target_list [FROM table] [WHERE predicate]`.
// When the query omits `FROM`, `table` is `nullptr` and expressions may not
// contain column references.
struct BoundSelect : BoundStatement {
  std::shared_ptr<const TableCatalogEntry> table;
  std::vector<BoundSelectItem> select_list;
  std::unique_ptr<BoundExpr> where_expr;

  BoundSelect() noexcept : BoundStatement(BoundStmtKind::SELECT) {}
};

}  // namespace rocksql
