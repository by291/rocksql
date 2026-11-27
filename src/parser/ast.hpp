#pragma once

// =============================================================================
// parser/ast.hpp — Internal SQL Abstract Syntax Tree (Unbound Parse IR)
// =============================================================================
//
// Defines RockSQL's strongly-typed, self-contained C++20 AST produced from
// `libpg-query`'s PostgreSQL JSON parse trees. Downstream modules (`Binder` and
// `Planner`) consume only these types and never depend on `<pg_query.h>` or
// raw PostgreSQL parse-tree node names.
//
// M1 Statement Coverage:
//   - CREATE TABLE [IF NOT EXISTS] [schema.]table (...)
//   - DROP TABLE [IF EXISTS] [schema.]table
//   - INSERT INTO [schema.]table [(col, ...)] VALUES (...), ...
//   - SELECT target_list [FROM [schema.]table [AS alias]] [WHERE expr]
//
// M2 Statement Coverage:
//   - BEGIN / START TRANSACTION [ISOLATION LEVEL REPEATABLE READ | READ COMMITTED]
//   - COMMIT / ROLLBACK
//   - CREATE [UNIQUE] INDEX [IF NOT EXISTS] name ON [schema.]table (col [ASC|DESC], ...)
//   - DROP INDEX [IF EXISTS] [schema.]index
//   - UPDATE [schema.]table [AS alias] SET col = expr, ... [WHERE expr]
//   - DELETE FROM [schema.]table [AS alias] [WHERE expr]
//   - EXPLAIN <SELECT | INSERT | UPDATE | DELETE>
//   - VACUUM
//
// M1/M2 Expression Coverage:
//   - Literals (`NULL`, `BOOLEAN`, `INT4`, `INT8`, `FLOAT8`, `TEXT`)
//   - Unqualified and qualified column references (`col`, `t.col`, `s.t.col`)
//   - Star projections (`*`, `t.*`, `s.t.*`)
//   - Unary `+` / `-`, binary arithmetic/comparison (`+ - * / % = <> < <= > >=`)
//   - Boolean logic (`AND`, `OR`, `NOT`), null predicates (`IS [NOT] NULL`)
//   - Explicit casts (`expr::type`, `CAST(expr AS type)`)
//   - Desugared `BETWEEN` / `NOT BETWEEN` and `IN` / `NOT IN` predicates
// M3 Expression Coverage:
//   - `NUMERIC`/`DECIMAL[(p[,s])]`, `DATE`, `TIMESTAMP` type names
//   - `LIKE` / `NOT LIKE` / `ILIKE` / `NOT ILIKE`
//   - `IS DISTINCT FROM` / `IS NOT DISTINCT FROM`
//   - `||` string concatenation (`CONCAT`)
//   - `CASE [arg] WHEN cond THEN res ... [ELSE default] END`
//   - `COALESCE(a, b, ...)`, `NULLIF(a, b)`
//   - Scalar built-ins (`ABS`, `LOWER`, `UPPER`, `LENGTH`/`CHAR_LENGTH`)
// =============================================================================

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "common/type.hpp"
#include "common/value.hpp"
#include "txn/txn.hpp"

namespace rocksql::ast {

// Discriminator for unbound expression AST nodes.
enum class ExprKind {
  LITERAL,
  COLUMN_REF,
  UNARY_OP,
  BINARY_OP,
  BOOL_OP,
  NULL_TEST,
  TYPE_CAST,
  STAR,
  CASE,
  COALESCE,
  FUNC_CALL
};

// Unary arithmetic operators supported in M1.
enum class UnaryOp {
  PLUS,
  MINUS
};

// Binary arithmetic, string, pattern, and comparison operators.
// PostgreSQL `!=` is normalized to `NEQ` alongside `<>`.
enum class BinaryOp {
  ADD,
  SUB,
  MUL,
  DIV,
  MOD,
  EQ,
  NEQ,
  LT,
  LE,
  GT,
  GE,
  CONCAT,
  LIKE,
  ILIKE,
  IS_DISTINCT_FROM,
  IS_NOT_DISTINCT_FROM
};

// SQL three-valued boolean connectives.
enum class BoolOp {
  AND,
  OR,
  NOT
};

// SQL null-testing predicates (never evaluate to NULL themselves).
enum class NullTestKind {
  IS_NULL,
  IS_NOT_NULL
};

// Base class for all unbound SQL expression nodes.
struct Expr {
  ExprKind kind;

  explicit Expr(ExprKind k) noexcept : kind(k) {}
  virtual ~Expr() = default;

  Expr(const Expr&) = delete;
  Expr& operator=(const Expr&) = delete;
  Expr(Expr&&) = delete;
  Expr& operator=(Expr&&) = delete;
};

// Scalar constant literal (`NULL`, boolean, integer, float, or string).
struct LiteralExpr : Expr {
  Value value;

  explicit LiteralExpr(Value v)
      : Expr(ExprKind::LITERAL), value(std::move(v)) {}
};

// Column identifier with optional table/alias and schema qualifiers.
struct ColumnRefExpr : Expr {
  std::string schema_name;
  std::string table_name;
  std::string column_name;

  explicit ColumnRefExpr(std::string col, std::string tbl = {},
                         std::string sch = {})
      : Expr(ExprKind::COLUMN_REF),
        schema_name(std::move(sch)),
        table_name(std::move(tbl)),
        column_name(std::move(col)) {}
};

// Unary operator applied to a single operand expression (e.g. `+x`, `-x`).
struct UnaryOpExpr : Expr {
  UnaryOp op;
  std::unique_ptr<Expr> arg;

  UnaryOpExpr(UnaryOp unary_op, std::unique_ptr<Expr> operand)
      : Expr(ExprKind::UNARY_OP), op(unary_op), arg(std::move(operand)) {}
};

// Binary arithmetic or comparison expression (`left <op> right`).
struct BinaryOpExpr : Expr {
  BinaryOp op;
  std::unique_ptr<Expr> left;
  std::unique_ptr<Expr> right;

  BinaryOpExpr(BinaryOp bin_op, std::unique_ptr<Expr> lhs,
               std::unique_ptr<Expr> rhs)
      : Expr(ExprKind::BINARY_OP),
        op(bin_op),
        left(std::move(lhs)),
        right(std::move(rhs)) {}
};

// N-ary `AND`/`OR` (2+ operands) or unary `NOT` (1 operand), matching
// PostgreSQL's `BoolExpr` arity directly.
struct BoolOpExpr : Expr {
  BoolOp op;
  std::vector<std::unique_ptr<Expr>> args;

  BoolOpExpr(BoolOp bool_op, std::vector<std::unique_ptr<Expr>> operands)
      : Expr(ExprKind::BOOL_OP), op(bool_op), args(std::move(operands)) {}
};

// `expr IS NULL` or `expr IS NOT NULL`.
struct NullTestExpr : Expr {
  NullTestKind test_kind;
  std::unique_ptr<Expr> arg;

  NullTestExpr(NullTestKind kind_in, std::unique_ptr<Expr> expr)
      : Expr(ExprKind::NULL_TEST),
        test_kind(kind_in),
        arg(std::move(expr)) {}
};

// Explicit type cast (`expr::type` or `CAST(expr AS type)`).
struct TypeCastExpr : Expr {
  std::unique_ptr<Expr> arg;
  LogicalType target_type;

  TypeCastExpr(std::unique_ptr<Expr> expr, LogicalType type)
      : Expr(ExprKind::TYPE_CAST),
        arg(std::move(expr)),
        target_type(type) {}
};

// Wildcard target (`*`, `table.*`, or `schema.table.*`) expanded by Binder.
struct StarExpr : Expr {
  std::string schema_name;
  std::string table_name;

  explicit StarExpr(std::string tbl = {}, std::string sch = {})
      : Expr(ExprKind::STAR),
        schema_name(std::move(sch)),
        table_name(std::move(tbl)) {}
};

// Single `WHEN cond THEN result` arm inside an unbound `CaseExpr`.
struct CaseWhen {
  std::unique_ptr<Expr> cond;
  std::unique_ptr<Expr> result;
};

// SQL `CASE [arg] WHEN cond THEN result ... [ELSE default] END`.
// When `arg != nullptr`, represents simple `CASE arg WHEN v THEN ...`;
// otherwise represents searched `CASE WHEN cond THEN ...`.
struct CaseExpr : Expr {
  std::unique_ptr<Expr> arg;
  std::vector<CaseWhen> whens;
  std::unique_ptr<Expr> else_expr;

  CaseExpr(std::unique_ptr<Expr> case_arg, std::vector<CaseWhen> case_whens,
           std::unique_ptr<Expr> case_else)
      : Expr(ExprKind::CASE),
        arg(std::move(case_arg)),
        whens(std::move(case_whens)),
        else_expr(std::move(case_else)) {}
};

// SQL `COALESCE(arg0, arg1, ...)` returning the first non-NULL expression.
struct CoalesceExpr : Expr {
  std::vector<std::unique_ptr<Expr>> args;

  explicit CoalesceExpr(std::vector<std::unique_ptr<Expr>> operands)
      : Expr(ExprKind::COALESCE), args(std::move(operands)) {}
};

// Unbound scalar function call (`ABS`, `LOWER`, `UPPER`, `LENGTH`, `NULLIF`).
// `func_name` is ASCII-lowercased and stripped of `pg_catalog.` schema prefix.
struct FuncCallExpr : Expr {
  std::string func_name;
  std::vector<std::unique_ptr<Expr>> args;

  FuncCallExpr(std::string name, std::vector<std::unique_ptr<Expr>> arguments)
      : Expr(ExprKind::FUNC_CALL),
        func_name(std::move(name)),
        args(std::move(arguments)) {}
};

// Discriminator for top-level SQL statement AST nodes.
enum class StmtKind {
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
  VACUUM
};

// Base class for all top-level SQL statements produced by `Parser::Parse`.
struct Statement {
  StmtKind kind;

  explicit Statement(StmtKind k) noexcept : kind(k) {}
  virtual ~Statement() = default;

  Statement(const Statement&) = delete;
  Statement& operator=(const Statement&) = delete;
  Statement(Statement&&) = delete;
  Statement& operator=(Statement&&) = delete;
};

// Unbound column definition inside `CREATE TABLE`.
// Inline `PRIMARY KEY` sets `is_primary_key = true` and `nullable = false`.
struct ColumnSpec {
  std::string name;
  LogicalType type;
  bool nullable = true;
  bool is_primary_key = false;
};

// `CREATE TABLE [IF NOT EXISTS] [schema.]table (...)`.
// Column-level `PRIMARY KEY` sets `ColumnSpec::is_primary_key`; table-level
// `PRIMARY KEY (c1, c2, ...)` populates `table_pk_cols` in key order.
struct CreateTableStmt : Statement {
  std::string schema_name;
  std::string table_name;
  std::vector<ColumnSpec> columns;
  std::vector<std::string> table_pk_cols;
  bool if_not_exists = false;

  CreateTableStmt() noexcept : Statement(StmtKind::CREATE_TABLE) {}
};

// `DROP TABLE [IF EXISTS] [schema.]table`.
struct DropTableStmt : Statement {
  std::string schema_name;
  std::string table_name;
  bool if_exists = false;

  DropTableStmt() noexcept : Statement(StmtKind::DROP_TABLE) {}
};

// `INSERT INTO [schema.]table [(columns...)] VALUES (...), ...`.
struct InsertStmt : Statement {
  std::string schema_name;
  std::string table_name;
  std::vector<std::string> columns;
  std::vector<std::vector<std::unique_ptr<Expr>>> values_rows;

  InsertStmt() noexcept : Statement(StmtKind::INSERT) {}
};

// Single output expression in a `SELECT` projection list with optional `AS`.
struct TargetEntry {
  std::unique_ptr<Expr> expr;
  std::string alias;
};

// Table reference in a `SELECT` `FROM` clause with optional schema and alias.
struct TableRef {
  std::string schema_name;
  std::string table_name;
  std::string alias;
};

// `SELECT targets [FROM from_table] [WHERE where_clause]`.
struct SelectStmt : Statement {
  std::vector<TargetEntry> targets;
  std::optional<TableRef> from_table;
  std::unique_ptr<Expr> where_clause;

  SelectStmt() noexcept : Statement(StmtKind::SELECT) {}
};

// `BEGIN [ISOLATION LEVEL REPEATABLE READ | READ COMMITTED]` /
// `START TRANSACTION ...`. Defaults to `REPEATABLE_READ` (Snapshot Isolation)
// when no explicit isolation level is provided.
struct BeginStmt : Statement {
  IsolationLevel isolation_level = IsolationLevel::REPEATABLE_READ;

  explicit BeginStmt(
      IsolationLevel iso = IsolationLevel::REPEATABLE_READ) noexcept
      : Statement(StmtKind::BEGIN), isolation_level(iso) {}
};

// `COMMIT [TRANSACTION | WORK]`.
struct CommitStmt : Statement {
  CommitStmt() noexcept : Statement(StmtKind::COMMIT) {}
};

// `ROLLBACK [TRANSACTION | WORK]`.
struct RollbackStmt : Statement {
  RollbackStmt() noexcept : Statement(StmtKind::ROLLBACK) {}
};

// Single key column entry inside `CREATE INDEX ... (col [ASC | DESC], ...)`.
struct IndexColumnSpec {
  std::string col_name;
  bool is_desc = false;
};

// `CREATE [UNIQUE] INDEX [IF NOT EXISTS] index_name ON [schema.]table (cols)`.
struct CreateIndexStmt : Statement {
  std::string schema_name;
  std::string index_name;
  std::string table_name;
  bool is_unique = false;
  bool if_not_exists = false;
  std::vector<IndexColumnSpec> columns;

  CreateIndexStmt() noexcept : Statement(StmtKind::CREATE_INDEX) {}
};

// `DROP INDEX [IF EXISTS] [schema.]index_name`.
struct DropIndexStmt : Statement {
  std::string schema_name;
  std::string index_name;
  bool if_exists = false;

  DropIndexStmt() noexcept : Statement(StmtKind::DROP_INDEX) {}
};

// Single `col = value` assignment inside `UPDATE ... SET`.
struct UpdateAssignment {
  std::string col_name;
  std::unique_ptr<Expr> value;
};

// `UPDATE [schema.]table [AS alias] SET assignments... [WHERE where_clause]`.
struct UpdateStmt : Statement {
  TableRef target;
  std::vector<UpdateAssignment> assignments;
  std::unique_ptr<Expr> where_clause;

  UpdateStmt() noexcept : Statement(StmtKind::UPDATE) {}
};

// `DELETE FROM [schema.]table [AS alias] [WHERE where_clause]`.
struct DeleteStmt : Statement {
  TableRef target;
  std::unique_ptr<Expr> where_clause;

  DeleteStmt() noexcept : Statement(StmtKind::DELETE) {}
};

// `EXPLAIN <SELECT | INSERT | UPDATE | DELETE>`.
struct ExplainStmt : Statement {
  std::unique_ptr<Statement> inner;

  ExplainStmt() noexcept : Statement(StmtKind::EXPLAIN) {}
};

// Bare `VACUUM;` triggering on-demand MVCC version and tombstone reclamation.
struct VacuumStmt : Statement {
  VacuumStmt() noexcept : Statement(StmtKind::VACUUM) {}
};

}  // namespace rocksql::ast
