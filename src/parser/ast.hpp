#pragma once

// =============================================================================
// parser/ast.hpp — Internal SQL Abstract Syntax Tree (Unbound Parse IR)
// =============================================================================
//
// Defines RockSQL's strongly-typed, self-contained C++20 AST produced from
// `libpg-query`'s PostgreSQL protobuf parse trees. Downstream modules (`Binder`
// and `Planner`) consume only these types and never depend on `<pg_query.h>` or
// raw PostgreSQL parse-tree node names.
//
// Core Statement Coverage:
//   - CREATE TABLE [IF NOT EXISTS] [schema.]table (...)
//   - DROP TABLE [IF EXISTS] [schema.]table
//   - INSERT INTO [schema.]table [(col, ...)] VALUES (...), ...
//   - SELECT target_list [FROM [schema.]table [AS alias]] [WHERE expr]
//
// DML, Index & Utility Statement Coverage:
//   - BEGIN / START TRANSACTION [ISOLATION LEVEL REPEATABLE READ | READ COMMITTED]
//   - COMMIT / ROLLBACK
//   - CREATE [UNIQUE] INDEX [IF NOT EXISTS] name ON [schema.]table (col [ASC|DESC], ...)
//   - DROP INDEX [IF EXISTS] [schema.]index
//   - UPDATE [schema.]table [AS alias] SET col = expr, ... [WHERE expr]
//   - DELETE FROM [schema.]table [AS alias] [WHERE expr]
//   - EXPLAIN <SELECT | INSERT | UPDATE | DELETE>
//   - VACUUM
//
// Core Expression Coverage:
//   - Literals (`NULL`, `BOOLEAN`, `INT4`, `INT8`, `FLOAT8`, `TEXT`)
//   - Unqualified and qualified column references (`col`, `t.col`, `s.t.col`)
//   - Star projections (`*`, `t.*`, `s.t.*`)
//   - Unary `+` / `-`, binary arithmetic/comparison (`+ - * / % = <> < <= > >=`)
//   - Boolean logic (`AND`, `OR`, `NOT`), null predicates (`IS [NOT] NULL`)
//   - Explicit casts (`expr::type`, `CAST(expr AS type)`)
//   - Desugared `BETWEEN` / `NOT BETWEEN` and `IN` / `NOT IN` predicates
// Analytical Expression & Relational Statement Coverage:
//   - `NUMERIC`/`DECIMAL[(p[,s])]`, `DATE`, `TIMESTAMP` type names
//   - `LIKE` / `NOT LIKE` / `ILIKE` / `NOT ILIKE`
//   - `IS DISTINCT FROM` / `IS NOT DISTINCT FROM`
//   - `||` string concatenation (`CONCAT`)
//   - `CASE [arg] WHEN cond THEN res ... [ELSE default] END`
//   - `COALESCE(a, b, ...)`, `NULLIF(a, b)`
//   - Scalar built-ins (`ABS`, `LOWER`, `UPPER`, `LENGTH`/`CHAR_LENGTH`)
//   - Aggregates (`COUNT(*)`, `COUNT`, `SUM`, `AVG`, `MIN`, `MAX`)
//   - Joins (`INNER`, `LEFT`, `RIGHT`, `FULL`, `CROSS`, comma-joins, `ON`, `USING`)
//   - `DISTINCT`, `GROUP BY`, `HAVING`, `ORDER BY`, `LIMIT`, `OFFSET`
//   - `ANALYZE [table]` and `EXPLAIN [ANALYZE] <stmt>`
//
// CTE & Subquery Coverage:
//   - Positional query parameters (`$1`, `$2`, ...)
//   - Derived tables (`FROM (SELECT ...) AS alias [(col_aliases...)]`)
//   - Non-recursive CTEs (`WITH name [(col_aliases...)] AS (SELECT ...)`)
//   - Expression subqueries (`EXISTS`, `IN`, scalar `(SELECT ...)`)
//
// Transaction Control Coverage:
//   - `BEGIN` / `START TRANSACTION` with optional `ISOLATION LEVEL` and
//     `READ ONLY | READ WRITE` (inheriting session defaults when omitted)
//   - `COMMIT [AND [NO] CHAIN]` / `ROLLBACK [AND [NO] CHAIN]`
//   - `SAVEPOINT`, `ROLLBACK [WORK | TRANSACTION] TO [SAVEPOINT]`, `RELEASE`
//   - `SET TRANSACTION` and `SET SESSION CHARACTERISTICS AS TRANSACTION`
// =============================================================================

#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/index_enums.hpp"
#include "common/base/sql_enums.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "parser/ast_enums.hpp"

namespace rocksql::ast {

using JoinType = rocksql::JoinType;
using WindowFrameMode = rocksql::WindowFrameMode;
using WindowFrameBoundKind = rocksql::WindowFrameBoundKind;
using WindowFrameExclude = rocksql::WindowFrameExclude;

// Discriminator for unbound expression AST nodes.
enum class ExprKind {
  LITERAL,
  PARAM,
  COLUMN_REF,
  UNARY_OP,
  BINARY_OP,
  BOOL_OP,
  NULL_TEST,
  TYPE_CAST,
  STAR,
  CASE,
  COALESCE,
  FUNC_CALL,
  GROUPING_FUNC,
  SUBQUERY,
  DEFAULT_VALUE,
  JSON_QUERY,
  JSON_OBJECT,
  JSON_ARRAY,
  JSON_PARSE,
  JSON_SCALAR,
  JSON_SERIALIZE,
  JSON_IS_PREDICATE,
  JSON_OBJECTAGG,
  JSON_ARRAYAGG
};

// Supported expression subquery forms parsed from PostgreSQL `SubLink` or
// SQL/JSON `JSON_ARRAY(SELECT ...)`.
enum class SubqueryKind {
  EXISTS,
  IN_SUBQUERY,
  SCALAR,
  ARRAY,
  JSON_ARRAY,
  ANY_SUBQUERY,
  ALL_SUBQUERY
};

struct SelectStmt;
struct WindowDef;

// Unary arithmetic operators.
enum class UnaryOp { PLUS, MINUS };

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
  REGEX_MATCH,
  REGEX_NOT_MATCH,
  REGEX_IMATCH,
  REGEX_NOT_IMATCH,
  IS_DISTINCT_FROM,
  IS_NOT_DISTINCT_FROM,
  JSON_GET,
  JSON_GET_TEXT,
  JSON_PATH,
  JSON_PATH_TEXT,
  JSON_CONTAINS,
  JSON_CONTAINED_BY,
  JSON_EXISTS,
  JSON_EXISTS_ANY,
  JSON_EXISTS_ALL,
  JSON_DELETE_PATH,
  JSON_PATH_EXISTS,
  JSON_PATH_MATCH,
  OVERLAPS,
  VEC_L2_DIST,
  VEC_COSINE_DIST,
  VEC_NEG_IP,
  TEXT_BM25_MATCH
};

// SQL three-valued boolean connectives.
enum class BoolOp { AND, OR, NOT };

// SQL null-testing predicates (never evaluate to NULL themselves).
enum class NullTestKind { IS_NULL, IS_NOT_NULL };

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

// Single `ORDER BY` sort specification (shared by `SELECT ... ORDER BY`,
// window `OVER (ORDER BY ...)`, and per-aggregate `ORDER BY`).
// `nulls_first == std::nullopt` indicates PostgreSQL default (`DESC -> true`,
// `ASC -> false`).
struct OrderByItem {
  std::unique_ptr<Expr> expr;
  bool is_desc = false;
  std::optional<bool> nulls_first;
};

// Scalar constant literal (`NULL`, boolean, integer, float, or string).
struct LiteralExpr : Expr {
  Value value;

  explicit LiteralExpr(Value v)
      : Expr(ExprKind::LITERAL), value(std::move(v)) {}
};

// Positional query parameter reference (`$1`, `$2`, ...; 1-based index).
struct ParamExpr : Expr {
  uint32_t param_idx = 0;

  explicit ParamExpr(uint32_t idx) noexcept
      : Expr(ExprKind::PARAM), param_idx(idx) {}
};

// Unbound type reference supporting both built-in scalar/array types
// (`resolved.has_value()`) and user-defined composite types (`schema_name`,
// `type_name`, `array_dims`) resolved against `Catalog` in `Binder` / DDL.
struct TypeRef {
  std::optional<LogicalType> resolved;
  std::string schema_name;
  std::string type_name;
  uint8_t array_dims = 0;
  bool is_regclass = false;
  bool is_regtype = false;

  [[nodiscard]] bool IsResolved() const noexcept {
    return resolved.has_value();
  }

  static TypeRef FromResolved(LogicalType t, bool regclass = false,
                              bool regtype = false) {
    TypeRef r;
    r.resolved = std::move(t);
    r.is_regclass = regclass;
    r.is_regtype = regtype;
    return r;
  }
};

// Column identifier with up to 4 dotted parts (`col`, `t.col`, `col.field`,
// `s.t.col`, `t.col.field`, `s.t.col.field`). `parts` is the single source of
// truth; the read-only accessors below derive qualified components with
// bounds-safe checks for empty and 1..4+-part references without duplicate
// mirror fields.
struct ColumnRefExpr : Expr {
  std::vector<std::string> parts;

  explicit ColumnRefExpr(std::string col, std::string tbl = {},
                         std::string sch = {})
      : Expr(ExprKind::COLUMN_REF) {
    if (!sch.empty()) {
      parts.push_back(std::move(sch));
    }
    if (!tbl.empty()) {
      parts.push_back(std::move(tbl));
    }
    parts.push_back(std::move(col));
  }

  explicit ColumnRefExpr(std::vector<std::string> all_parts)
      : Expr(ExprKind::COLUMN_REF), parts(std::move(all_parts)) {}

  // Returns true iff this reference has exactly one segment (`col`).
  // Returns false for empty refs (defensive) and multi-part refs
  // (`parts.size() >= 2`).
  [[nodiscard]] bool is_unqualified() const noexcept {
    return parts.size() == 1;
  }

  // Returns the schema segment from `parts`.
  // Mapping by `parts.size()`:
  //   - 0, 1, 2: ""
  //   - 3:       parts[0]  (`schema.table.col`)
  //   - >= 4:    parts[0]  (`schema.table.col.field[...]`, chain at parts[3..])
  [[nodiscard]] std::string_view schema_name() const noexcept {
    return parts.size() >= 3 ? std::string_view{parts[0]} : std::string_view{};
  }

  // Returns the table segment from `parts`.
  // Mapping by `parts.size()`:
  //   - 0, 1: ""
  //   - 2:    parts[0]  (`table.col`)
  //   - 3:    parts[1]  (`schema.table.col`)
  //   - >= 4: parts[1]  (`schema.table.col.field[...]`, chain at parts[3..])
  [[nodiscard]] std::string_view table_name() const noexcept {
    if (parts.size() == 2) {
      return parts[0];
    }
    if (parts.size() >= 3) {
      return parts[1];
    }
    return {};
  }

  // Returns the column segment from `parts`.
  // Mapping by `parts.size()`:
  //   - 0:    ""
  //   - 1:    parts[0]  (`col`)
  //   - 2:    parts[1]  (`table.col`)
  //   - 3:    parts[2]  (`schema.table.col`)
  //   - >= 4: parts[2]  (`schema.table.col.field[...]`, chain at parts[3..])
  [[nodiscard]] std::string_view column_name() const noexcept {
    if (parts.size() == 1) {
      return parts[0];
    }
    if (parts.size() == 2) {
      return parts[1];
    }
    if (parts.size() >= 3) {
      return parts[2];
    }
    return {};
  }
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
      : Expr(ExprKind::NULL_TEST), test_kind(kind_in), arg(std::move(expr)) {}
};

// Explicit type cast (`expr::type` or `CAST(expr AS type)`).
// `is_regclass` / `is_regtype` preserve whether the cast specifically named
// `regclass` or `regtype` (both lower to `INT8`) so Binder can resolve relation
// and type names from string literals (`'users'::regclass`, `'int4'::regtype`).
struct TypeCastExpr : Expr {
  std::unique_ptr<Expr> arg;
  LogicalType target_type;
  TypeRef type_ref;
  bool is_regclass = false;
  bool is_regtype = false;

  TypeCastExpr(std::unique_ptr<Expr> expr, const LogicalType& type,
               bool regclass = false, bool regtype = false)
      : Expr(ExprKind::TYPE_CAST),
        arg(std::move(expr)),
        target_type(type),
        type_ref(TypeRef::FromResolved(type, regclass, regtype)),
        is_regclass(regclass),
        is_regtype(regtype) {}

  TypeCastExpr(std::unique_ptr<Expr> expr, TypeRef ref)
      : Expr(ExprKind::TYPE_CAST),
        arg(std::move(expr)),
        target_type(ref.resolved.value_or(LogicalType{TypeId::INVALID})),
        type_ref(std::move(ref)),
        is_regclass(type_ref.is_regclass),
        is_regtype(type_ref.is_regtype) {}
};

// Wildcard target (`*`, `table.*`, `schema.table.*`, or composite `col.*` /
// `t.col.*` / `s.t.col.*`) expanded by Binder.
struct StarExpr : Expr {
  std::string schema_name;
  std::string table_name;
  std::vector<std::string> parts;

  explicit StarExpr(std::string tbl = {}, std::string sch = {})
      : Expr(ExprKind::STAR),
        schema_name(std::move(sch)),
        table_name(std::move(tbl)) {
    if (!schema_name.empty()) {
      parts.push_back(schema_name);
    }
    if (!table_name.empty()) {
      parts.push_back(table_name);
    }
  }

  explicit StarExpr(std::vector<std::string> qualifier_parts)
      : Expr(ExprKind::STAR), parts(std::move(qualifier_parts)) {
    if (parts.size() == 1) {
      table_name = parts[0];
    } else if (parts.size() >= 2) {
      schema_name = parts[0];
      table_name = parts[1];
    }
  }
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

// Unbound scalar or aggregate function call (`ABS`, `LOWER`, `UPPER`, `LENGTH`,
// `NULLIF`, `COUNT(*)`, `COUNT`, `SUM`, `AVG`, `MIN`, `MAX`).
// Unbound SQL function, aggregate, or window invocation (`fn(arg0, ...)`).
// `func_name` is ASCII-lowercased and stripped of `pg_catalog.` schema prefix.
//   - `agg_star == true` represents `*` wildcard argument (`COUNT(*)`).
//   - `agg_distinct == true` marks aggregate-level `DISTINCT` deduplication
//     (`COUNT(DISTINCT x)`, `SUM(DISTINCT x)`, `STRING_AGG(DISTINCT x, ',')`).
//   - `agg_filter` holds the optional `FILTER (WHERE <bool_expr>)` predicate.
//   - `over` holds the optional `OVER (...)` window specification.
struct FuncCallExpr : Expr {
  std::string func_name;
  std::vector<std::unique_ptr<Expr>> args;
  std::vector<std::string> arg_names;
  bool agg_star = false;
  bool agg_distinct = false;
  std::vector<OrderByItem> agg_order;
  std::unique_ptr<Expr> agg_filter;
  std::unique_ptr<WindowDef> over;
  // True strictly when synthesized by Parser from SQL syntax (`ARRAY[...]`,
  // `ROW(...)`, `arr[i]`, `arr[lo:hi]`, `(s).f`, `(s).*`, `x op ANY/ALL arr`).
  // User-written SQL function calls always leave this `false`, preventing user
  // SQL from invoking internal `__*` helpers or triggering internal AST passes.
  bool is_internal_op = false;

  FuncCallExpr(std::string name, std::vector<std::unique_ptr<Expr>> arguments,
               bool is_agg_star = false, bool is_agg_distinct = false,
               std::unique_ptr<Expr> filter = nullptr,
               std::unique_ptr<WindowDef> window_over = nullptr,
               std::vector<std::string> named_args = {},
               bool internal_op = false,
               std::vector<OrderByItem> order_by = {});
  ~FuncCallExpr() override;
};

// Unbound SQL `GROUPING(arg0, arg1, ...)` bitmask expression returning `INT4`.
// Valid only in `SELECT`, `HAVING`, and `ORDER BY` clauses of grouped queries.
struct GroupingFuncExpr : Expr {
  std::vector<std::unique_ptr<Expr>> args;

  explicit GroupingFuncExpr(std::vector<std::unique_ptr<Expr>> arguments)
      : Expr(ExprKind::GROUPING_FUNC), args(std::move(arguments)) {}
};

// Unbound expression subquery (`EXISTS (SELECT ...)`, `test IN (SELECT ...)`,
// `test <op> ANY|ALL (SELECT ...)`, scalar `(SELECT ...)`, `ARRAY(...)`, or
// `JSON_ARRAY(SELECT ...)`).
// `test_expr` is non-null for `IN_SUBQUERY`, `ANY_SUBQUERY`, and `ALL_SUBQUERY`;
// `compare_op` specifies the quantified comparison operator (default `EQ`).
struct SubqueryExpr : Expr {
  SubqueryKind sub_kind;
  std::unique_ptr<Expr> test_expr;
  std::unique_ptr<SelectStmt> subquery;
  BinaryOp compare_op = BinaryOp::EQ;

  // Additional options populated only when `sub_kind == SubqueryKind::JSON_ARRAY`.
  bool json_absent_on_null = true;
  JsonFormatKind json_elem_format = JsonFormatKind::DEFAULT;
  std::optional<TypeRef> json_returning_type;
  JsonFormatKind json_returning_format = JsonFormatKind::DEFAULT;

  SubqueryExpr(SubqueryKind k, std::unique_ptr<Expr> test,
               std::unique_ptr<SelectStmt> sub, BinaryOp cmp_op = BinaryOp::EQ);
  ~SubqueryExpr() override;
};

// Explicit SQL `DEFAULT` keyword parsed from PostgreSQL `SetToDefault` (valid
// ONLY inside `INSERT ... VALUES (...)` cells and `UPDATE ... SET col = DEFAULT`).
struct DefaultExpr : Expr {
  DefaultExpr() noexcept : Expr(ExprKind::DEFAULT_VALUE) {}
};

// -----------------------------------------------------------------------------
// Standard SQL/JSON Expression AST Nodes (PostgreSQL 17/18)
// -----------------------------------------------------------------------------

// Single `PASSING <expr> [FORMAT JSON] AS <name>` argument.
struct JsonPassingArg {
  std::string name;
  std::unique_ptr<Expr> expr;
  JsonFormatKind format = JsonFormatKind::DEFAULT;
};

// `ON EMPTY` / `ON ERROR` behavior clause (`NULL`, `ERROR`, `EMPTY ARRAY`,
// `EMPTY OBJECT`, `TRUE`, `FALSE`, `UNKNOWN`, or `DEFAULT <expr>`).
struct JsonBehaviorClause {
  JsonBehaviorKind kind = JsonBehaviorKind::UNSPEC;
  std::unique_ptr<Expr> default_expr;
};

// Unbound SQL/JSON query expression (`JSON_EXISTS`, `JSON_VALUE`, `JSON_QUERY`).
struct JsonQueryExpr : Expr {
  JsonQueryOp op = JsonQueryOp::VALUE;
  std::unique_ptr<Expr> context_expr;
  JsonFormatKind context_format = JsonFormatKind::DEFAULT;
  std::unique_ptr<Expr> path_expr;
  std::vector<JsonPassingArg> passing;
  std::optional<TypeRef> returning_type;
  JsonFormatKind returning_format = JsonFormatKind::DEFAULT;
  JsonWrapperKind wrapper = JsonWrapperKind::UNSPEC;
  JsonQuotesKind quotes = JsonQuotesKind::UNSPEC;
  JsonBehaviorClause on_empty;
  JsonBehaviorClause on_error;

  JsonQueryExpr() noexcept : Expr(ExprKind::JSON_QUERY) {}
};

// Single `key : value [FORMAT JSON]` entry in `JSON_OBJECT(...)`.
struct JsonKeyValueItem {
  std::unique_ptr<Expr> key_expr;
  std::unique_ptr<Expr> val_expr;
  JsonFormatKind val_format = JsonFormatKind::DEFAULT;
};

// Unbound `JSON_OBJECT([k: v, ...] [NULL|ABSENT ON NULL] [WITH|WITHOUT UNIQUE]
// [RETURNING ...])`.
struct JsonObjectExpr : Expr {
  std::vector<JsonKeyValueItem> pairs;
  bool absent_on_null = false;
  bool unique_keys = false;
  std::optional<TypeRef> returning_type;
  JsonFormatKind returning_format = JsonFormatKind::DEFAULT;

  JsonObjectExpr() noexcept : Expr(ExprKind::JSON_OBJECT) {}
};

// Single `expr [FORMAT JSON]` element in `JSON_ARRAY(...)`.
struct JsonArrayElem {
  std::unique_ptr<Expr> expr;
  JsonFormatKind format = JsonFormatKind::DEFAULT;
};

// Unbound `JSON_ARRAY([v1, v2, ...] [ABSENT|NULL ON NULL] [RETURNING ...])`.
struct JsonArrayExpr : Expr {
  std::vector<JsonArrayElem> elems;
  bool absent_on_null = true;
  std::optional<TypeRef> returning_type;
  JsonFormatKind returning_format = JsonFormatKind::DEFAULT;

  JsonArrayExpr() noexcept : Expr(ExprKind::JSON_ARRAY) {}
};

// Unbound `JSON(expr [FORMAT JSON] [WITH|WITHOUT UNIQUE KEYS])`.
struct JsonParseExpr : Expr {
  std::unique_ptr<Expr> expr;
  JsonFormatKind format = JsonFormatKind::DEFAULT;
  bool unique_keys = false;
  std::optional<TypeRef> returning_type;
  JsonFormatKind returning_format = JsonFormatKind::DEFAULT;

  JsonParseExpr() noexcept : Expr(ExprKind::JSON_PARSE) {}
};

// Unbound `JSON_SCALAR(expr)`.
struct JsonScalarExpr : Expr {
  std::unique_ptr<Expr> expr;

  explicit JsonScalarExpr(std::unique_ptr<Expr> arg) noexcept
      : Expr(ExprKind::JSON_SCALAR), expr(std::move(arg)) {}
};

// Unbound `JSON_SERIALIZE(expr [FORMAT JSON] [RETURNING text|bytea])`.
struct JsonSerializeExpr : Expr {
  std::unique_ptr<Expr> expr;
  JsonFormatKind format = JsonFormatKind::DEFAULT;
  std::optional<TypeRef> returning_type;

  JsonSerializeExpr() noexcept : Expr(ExprKind::JSON_SERIALIZE) {}
};

// Unbound `expr IS JSON [VALUE|ARRAY|OBJECT|SCALAR] [WITH|WITHOUT UNIQUE KEYS]`.
// Preserved as a first-class AST node so `ast::FormatExpr` deparses `CHECK` /
// partial index predicates back to canonical PostgreSQL SQL syntax.
struct JsonIsPredicateExpr : Expr {
  std::unique_ptr<Expr> expr;
  JsonFormatKind format = JsonFormatKind::DEFAULT;
  int32_t item_type = 0;  // Matches `jsonb::JsonItemType` (0..3)
  bool unique_keys = false;

  JsonIsPredicateExpr() noexcept : Expr(ExprKind::JSON_IS_PREDICATE) {}
};

// Unbound `JSON_OBJECTAGG(k: v [FORMAT JSON] [ORDER BY ...] [NULL|ABSENT ON NULL]
// [WITH|WITHOUT UNIQUE KEYS] [RETURNING ...]) [FILTER (WHERE ...)]`.
struct JsonObjectAggExpr : Expr {
  std::unique_ptr<Expr> key_expr;
  std::unique_ptr<Expr> val_expr;
  JsonFormatKind val_format = JsonFormatKind::DEFAULT;
  bool absent_on_null = false;
  bool unique_keys = false;
  std::vector<OrderByItem> agg_order;
  std::unique_ptr<Expr> agg_filter;
  std::optional<TypeRef> returning_type;
  JsonFormatKind returning_format = JsonFormatKind::DEFAULT;

  JsonObjectAggExpr();
  ~JsonObjectAggExpr() override;
};

// Unbound `JSON_ARRAYAGG(v [FORMAT JSON] [ORDER BY ...] [ABSENT|NULL ON NULL]
// [RETURNING ...]) [FILTER (WHERE ...)]`.
struct JsonArrayAggExpr : Expr {
  std::unique_ptr<Expr> arg_expr;
  JsonFormatKind arg_format = JsonFormatKind::DEFAULT;
  bool absent_on_null = true;
  std::vector<OrderByItem> agg_order;
  std::unique_ptr<Expr> agg_filter;
  std::optional<TypeRef> returning_type;
  JsonFormatKind returning_format = JsonFormatKind::DEFAULT;

  JsonArrayAggExpr();
  ~JsonArrayAggExpr() override;
};

// Formats an unbound `ast::Expr` into canonical, unambiguously parenthesized
// PostgreSQL SQL text for persistent `DEFAULT` / `CHECK` catalog storage.
[[nodiscard]] std::string FormatExpr(const Expr& expr);

// Formats a resolved `LogicalType` into canonical PostgreSQL SQL type syntax
// (e.g., `"geometry"`, `"geometry(Point)"`, `"geometry(Polygon,4326)"`).
[[nodiscard]] std::string FormatLogicalTypeSql(const LogicalType& t);

// Discriminator for top-level SQL statement AST nodes.
enum class StmtKind {
  CREATE_SCHEMA,
  DROP_SCHEMA,
  ALTER_SCHEMA,
  CREATE_TYPE,
  DROP_TYPE,
  CREATE_VIEW,
  DROP_VIEW,
  ALTER_VIEW,
  CREATE_MATERIALIZED_VIEW,
  REFRESH_MATERIALIZED_VIEW,
  ALTER_MATERIALIZED_VIEW,
  RENAME_MATERIALIZED_VIEW,
  DROP_MATERIALIZED_VIEW,
  CREATE_TABLE,
  CREATE_TABLE_AS,
  ALTER_TABLE,
  DROP_TABLE,
  TRUNCATE,
  CREATE_SEQUENCE,
  ALTER_SEQUENCE,
  DROP_SEQUENCE,
  INSERT,
  SELECT,
  BEGIN,
  COMMIT,
  ROLLBACK,
  SAVEPOINT,
  ROLLBACK_TO_SAVEPOINT,
  RELEASE_SAVEPOINT,
  SET_TRANSACTION,
  SET_SESSION_CHARACTERISTICS,
  SET_GUC,
  SHOW_GUC,
  CREATE_INDEX,
  DROP_INDEX,
  UPDATE,
  DELETE,
  EXPLAIN,
  VACUUM,
  ANALYZE,
  CREATE_STATISTICS,
  DROP_STATISTICS,
  LISTEN,
  UNLISTEN,
  NOTIFY,
  COPY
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

// Parsed PostgreSQL sequence options shared across `CREATE SEQUENCE`,
// `ALTER SEQUENCE`, and `GENERATED ... AS IDENTITY (<sequence_options>)`.
struct SequenceOptions {
  std::optional<LogicalType> data_type;
  std::optional<int64_t> increment;
  std::optional<int64_t> min_value;
  bool no_min_value = false;
  std::optional<int64_t> max_value;
  bool no_max_value = false;
  std::optional<int64_t> start_value;
  bool has_restart = false;
  std::optional<int64_t> restart_value;
  std::optional<int64_t> cache_size;
  std::optional<bool> cycle;
  bool has_owned_by = false;
  bool owned_by_none = false;
  std::string owned_by_schema;
  std::string owned_by_table;
  std::string owned_by_col;
};

// `CREATE SEQUENCE [IF NOT EXISTS] [schema.]seq_name [options...]`.
struct CreateSequenceStmt : Statement {
  std::string schema_name;
  std::string seq_name;
  bool if_not_exists = false;
  SequenceOptions options;

  CreateSequenceStmt() noexcept : Statement(StmtKind::CREATE_SEQUENCE) {}
};

// `ALTER SEQUENCE [IF EXISTS] [schema.]seq_name [options...]`.
struct AlterSequenceStmt : Statement {
  std::string schema_name;
  std::string seq_name;
  bool if_exists = false;
  SequenceOptions options;

  AlterSequenceStmt() noexcept : Statement(StmtKind::ALTER_SEQUENCE) {}
};

// `DROP SEQUENCE [IF EXISTS] [schema.]seq_name`.
struct DropSequenceStmt : Statement {
  std::string schema_name;
  std::string seq_name;
  bool if_exists = false;

  DropSequenceStmt() noexcept : Statement(StmtKind::DROP_SEQUENCE) {}
};

// Unbound column-level or table-level `[CONSTRAINT name] CHECK (expr)`.
struct CheckConstraintSpec {
  std::string name;
  std::unique_ptr<Expr> expr;
  std::string expr_sql;
};

// Unbound table-level `[CONSTRAINT name] UNIQUE (col1, col2, ...)`.
struct UniqueConstraintSpec {
  std::string name;
  std::vector<std::string> columns;
};

// Unbound column- or table-level `[CONSTRAINT name] FOREIGN KEY (c1, ...)
// REFERENCES [schema.]parent [(p1, ...)] [MATCH SIMPLE] [ON DELETE ...]
// [ON UPDATE ...]`.
struct ForeignKeySpec {
  std::string name;
  std::vector<std::string> columns;
  std::string ref_schema;
  std::string ref_table;
  std::vector<std::string> ref_columns;
  ForeignKeyAction on_delete = ForeignKeyAction::NO_ACTION;
  ForeignKeyAction on_update = ForeignKeyAction::NO_ACTION;
};

// Unbound column definition inside `CREATE TABLE` or `ALTER TABLE ADD COLUMN`.
// Inline `PRIMARY KEY` sets `is_primary_key = true` and `nullable = false`.
struct ColumnSpec {
  std::string name;
  LogicalType type;
  TypeRef type_ref;
  bool nullable = true;
  bool is_primary_key = false;
  std::string pk_constraint_name;
  bool is_serial = false;
  IdentityKind identity = IdentityKind::NONE;
  std::optional<SequenceOptions> identity_options;
  std::unique_ptr<Expr> default_expr;
  std::string default_expr_sql;
  GeneratedKind generated_kind = GeneratedKind::NONE;
  std::unique_ptr<Expr> generated_expr;
  std::string generated_expr_sql;
  bool is_unique = false;
  std::string unique_constraint_name;
  std::vector<CheckConstraintSpec> checks;
  std::vector<ForeignKeySpec> foreign_keys;
};

// Single PostgreSQL `DefElem` storage option parsed from `CREATE TABLE ...
// WITH (...)`, `ALTER TABLE ... SET (...)`, or `ALTER TABLE ... RESET (...)`.
struct TableStorageOption {
  enum class ValueKind : uint8_t {
    NONE,     // No argument (`RESET (key)` or valueless boolean flag)
    STRING,   // Quoted string literal or bare keyword/identifier
    INTEGER,  // Signed 64-bit integer literal
    FLOAT,    // Floating-point or out-of-int64 numeric literal
    BOOLEAN,  // Explicit boolean constant (`true` / `false`)
  };

  std::string key;
  ValueKind value_kind = ValueKind::NONE;
  std::string str_val;
  int64_t int_val = 0;
  bool bool_val = false;
};

using TableStorageOptions = std::vector<TableStorageOption>;

// Table reference in a `SELECT`/`UPDATE`/`DELETE`/`DROP`/`TRUNCATE` clause
// with optional schema and alias.
struct TableRef {
  std::string schema_name;
  std::string table_name;
  std::string alias;
};

// Unbound `PARTITION BY RANGE | LIST | HASH (col1, ...)` specification parsed
// on `CREATE TABLE`.
struct PartitionSpecAst {
  PartitionStrategy strategy = PartitionStrategy::NONE;
  std::vector<std::string> key_columns;
};

// Single unbound endpoint expression inside a `RANGE` or `LIST` partition
// bound (`MINVALUE`, `MAXVALUE`, or a constant expression folded at bind time).
struct PartitionBoundDatumAst {
  PartitionBoundKind kind = PartitionBoundKind::VALUE;
  std::unique_ptr<Expr> value_expr;
};

// Unbound `FOR VALUES ...` or `DEFAULT` partition bound specification parsed
// on `CREATE TABLE ... PARTITION OF` or `ALTER TABLE ... ATTACH PARTITION`.
struct PartitionBoundAst {
  PartitionStrategy strategy = PartitionStrategy::NONE;
  bool is_default = false;
  std::vector<PartitionBoundDatumAst> range_lower;
  std::vector<PartitionBoundDatumAst> range_upper;
  std::vector<PartitionBoundDatumAst> list_values;
  int64_t hash_modulus = 0;
  int64_t hash_remainder = 0;
};

// `CREATE TABLE [IF NOT EXISTS] [schema.]table (...) [USING am]
//  [PARTITION BY ...] [WITH (...)]` or
// `CREATE TABLE [IF NOT EXISTS] [schema.]child PARTITION OF parent
//  [ (col WITH OPTIONS ..., CHECK ...) ] FOR VALUES ... | DEFAULT`.
// Column-level `PRIMARY KEY` sets `ColumnSpec::is_primary_key`; table-level
// `PRIMARY KEY (c1, c2, ...)` populates `table_pk_cols` in key order.
struct CreateTableStmt : Statement {
  std::string schema_name;
  std::string table_name;
  std::vector<ColumnSpec> columns;
  std::vector<std::string> table_pk_cols;
  std::string pk_constraint_name;
  std::vector<UniqueConstraintSpec> unique_constraints;
  std::vector<CheckConstraintSpec> check_constraints;
  std::vector<ForeignKeySpec> foreign_keys;
  TableStorageOptions storage_options;
  std::string access_method;  // Lowercased `USING <am>` (empty = default heap)
  std::optional<PartitionSpecAst> partition_spec;
  std::optional<TableRef> partition_of_parent;
  std::optional<PartitionBoundAst> partition_bound;
  bool if_not_exists = false;

  CreateTableStmt() noexcept : Statement(StmtKind::CREATE_TABLE) {}
};

// Single output expression in a `SELECT` or DML `RETURNING` list with optional
// `AS` alias.
struct TargetEntry {
  std::unique_ptr<Expr> expr;
  std::string alias;
};

// Single attribute definition inside `CREATE TYPE name AS (f1 T1, ...)`.
struct TypeFieldSpec {
  std::string name;
  TypeRef type_ref;
};

// `CREATE TYPE [schema.]name AS (field1 type1, ...)`.
struct CreateTypeStmt : Statement {
  std::string schema_name;
  std::string type_name;
  std::vector<TypeFieldSpec> fields;

  CreateTypeStmt() noexcept : Statement(StmtKind::CREATE_TYPE) {}
};

// `DROP TYPE [IF EXISTS] [schema.]t1 [, t2 ...] [RESTRICT | CASCADE]`.
struct DropTypeStmt : Statement {
  std::vector<TableRef> targets;
  bool if_exists = false;
  bool cascade = false;

  DropTypeStmt() noexcept : Statement(StmtKind::DROP_TYPE) {}
};

// `DROP TABLE [IF EXISTS] [schema.]t1 [, t2 ...] [RESTRICT | CASCADE]`.
struct DropTableStmt : Statement {
  std::vector<TableRef> targets;
  bool if_exists = false;
  bool cascade = false;

  DropTableStmt() noexcept : Statement(StmtKind::DROP_TABLE) {}
};

// `TRUNCATE [TABLE] t1 [, t2 ...] [RESTART|CONTINUE IDENTITY] [RESTRICT|CASCADE]`.
struct TruncateStmt : Statement {
  std::vector<TableRef> targets;
  bool restart_identity = false;
  bool cascade = false;

  TruncateStmt() noexcept : Statement(StmtKind::TRUNCATE) {}
};

// Discriminator for individual subcommands inside `ALTER TABLE`.
enum class AlterTableActionKind : uint8_t {
  RENAME_TABLE,
  RENAME_COLUMN,
  ADD_COLUMN,
  DROP_COLUMN,
  SET_DEFAULT,
  DROP_DEFAULT,
  DROP_EXPRESSION,
  SET_NOT_NULL,
  DROP_NOT_NULL,
  ALTER_COLUMN_TYPE,
  ADD_PRIMARY_KEY,
  ADD_UNIQUE,
  ADD_CHECK,
  ADD_FOREIGN_KEY,
  DROP_CONSTRAINT,
  SET_RELOPTIONS,
  RESET_RELOPTIONS,
  ATTACH_PARTITION,
  DETACH_PARTITION,
};

// Single unbound action inside an `ALTER TABLE` statement (either from
// `AlterTableStmt.cmds` or from `RenameStmt` for table/column rename).
struct AlterTableAction {
  AlterTableActionKind kind = AlterTableActionKind::RENAME_TABLE;
  bool if_exists = false;
  bool if_not_exists = false;
  bool cascade = false;

  std::string col_name;
  std::string new_name;
  std::string constraint_name;

  // `ADD_COLUMN`
  ColumnSpec column_spec;

  // `SET_DEFAULT`
  std::unique_ptr<Expr> default_expr;
  std::string default_expr_sql;

  // `ALTER_COLUMN_TYPE`
  LogicalType new_type;
  TypeRef new_type_ref;
  std::unique_ptr<Expr> using_expr;

  // `ADD_PRIMARY_KEY`
  std::vector<std::string> pk_columns;

  // `ADD_UNIQUE`, `ADD_CHECK`, `ADD_FOREIGN_KEY`
  UniqueConstraintSpec unique_spec;
  CheckConstraintSpec check_spec;
  ForeignKeySpec fk_spec;

  // `SET_RELOPTIONS`, `RESET_RELOPTIONS`
  TableStorageOptions storage_options;

  // `ATTACH_PARTITION`, `DETACH_PARTITION`
  TableRef partition_target;
  std::optional<PartitionBoundAst> partition_bound;
};

// `ALTER TABLE [IF EXISTS] [schema.]table <action> [, <action> ...]`.
struct AlterTableStmt : Statement {
  std::string schema_name;
  std::string table_name;
  bool if_exists = false;
  std::vector<AlterTableAction> actions;

  AlterTableStmt() noexcept : Statement(StmtKind::ALTER_TABLE) {}
};

struct SelectStmt;

// Discriminator for unbound `FROM`-clause table expressions.
enum class TableExprKind { TABLE_REF, SUBQUERY, JOIN, TABLE_FUNC, JSON_TABLE };

// Base class for unbound `FROM` tree nodes (`TableRefExpr`, `SubqueryTableExpr`,
// or `JoinTableExpr`).
struct TableExpr {
  TableExprKind kind;

  explicit TableExpr(TableExprKind k) noexcept : kind(k) {}
  virtual ~TableExpr() = default;

  TableExpr(const TableExpr&) = delete;
  TableExpr& operator=(const TableExpr&) = delete;
  TableExpr(TableExpr&&) = delete;
  TableExpr& operator=(TableExpr&&) = delete;
};

// Leaf table reference inside a `FROM` tree (`[schema.]table [AS alias]`).
struct TableRefExpr : TableExpr {
  TableRef ref;

  explicit TableRefExpr(TableRef table_ref)
      : TableExpr(TableExprKind::TABLE_REF), ref(std::move(table_ref)) {}
};

// Derived table inside a `FROM` tree:
// `[LATERAL] (SELECT ...) AS alias [(col_alias0, col_alias1, ...)]`.
struct SubqueryTableExpr : TableExpr {
  std::unique_ptr<SelectStmt> query;
  std::string alias;
  std::vector<std::string> col_aliases;
  bool is_lateral = false;

  SubqueryTableExpr(std::unique_ptr<SelectStmt> sub_query,
                    std::string sub_alias,
                    std::vector<std::string> sub_col_aliases = {},
                    bool lateral = false);
  ~SubqueryTableExpr() override;
};

// Binary relational join node (`left <JoinType> right [ON cond | USING (...)]`).
// Comma-separated `FROM a, b, c` entries are folded left-deep into
// `JoinTableExpr(JoinType::CROSS, ...)`.
struct JoinTableExpr : TableExpr {
  JoinType join_type;
  std::unique_ptr<TableExpr> left;
  std::unique_ptr<TableExpr> right;
  std::unique_ptr<Expr> condition;
  std::vector<std::string> using_cols;

  JoinTableExpr(JoinType jt, std::unique_ptr<TableExpr> lhs,
                std::unique_ptr<TableExpr> rhs,
                std::unique_ptr<Expr> on_cond = nullptr,
                std::vector<std::string> using_columns = {})
      : TableExpr(TableExprKind::JOIN),
        join_type(jt),
        left(std::move(lhs)),
        right(std::move(rhs)),
        condition(std::move(on_cond)),
        using_cols(std::move(using_columns)) {}
};

// Table-valued function in `FROM` (`[LATERAL] fn(args...) [AS alias[(c1, ...)]]`).
// One typed column definition inside a table-function column definition list
// (`FROM jsonb_to_record(...) AS t(col1 INT, col2 TEXT)`).
struct TableFuncColDef {
  std::string name;
  TypeRef type_ref;
};

struct TableFuncExpr : TableExpr {
  std::string func_name;
  std::vector<std::unique_ptr<Expr>> args;
  std::string alias;
  std::vector<std::string> col_aliases;
  bool is_lateral = false;
  bool with_ordinality = false;
  std::vector<TableFuncColDef> col_defs;

  TableFuncExpr(std::string name, std::vector<std::unique_ptr<Expr>> arguments,
                std::string tbl_alias,
                std::vector<std::string> column_aliases = {},
                bool lateral = false, bool ordinality = false,
                std::vector<TableFuncColDef> column_defs = {})
      : TableExpr(TableExprKind::TABLE_FUNC),
        func_name(std::move(name)),
        args(std::move(arguments)),
        alias(std::move(tbl_alias)),
        col_aliases(std::move(column_aliases)),
        is_lateral(lateral),
        with_ordinality(ordinality),
        col_defs(std::move(column_defs)) {}
};

// One column definition inside `JSON_TABLE(... COLUMNS (...))`, recursively
// supporting `FOR ORDINALITY`, `REGULAR`, `EXISTS`, `FORMATTED`, and `NESTED`.
struct JsonTableColumnDef {
  JsonTableColKind kind = JsonTableColKind::REGULAR;
  std::string name;
  std::optional<TypeRef> type_ref;
  std::optional<std::string> path_str;
  std::string path_name;
  JsonFormatKind format = JsonFormatKind::DEFAULT;
  JsonWrapperKind wrapper = JsonWrapperKind::UNSPEC;
  JsonQuotesKind quotes = JsonQuotesKind::UNSPEC;
  JsonBehaviorClause on_empty;
  JsonBehaviorClause on_error;
  std::vector<JsonTableColumnDef> nested_columns;
};

// Standard SQL/JSON `FROM [LATERAL] JSON_TABLE(...)` table expression.
struct JsonTableExpr : TableExpr {
  std::unique_ptr<Expr> context_expr;
  JsonFormatKind context_format = JsonFormatKind::DEFAULT;
  std::string root_path_str;
  std::string root_path_name;
  std::vector<JsonPassingArg> passing;
  std::vector<JsonTableColumnDef> columns;
  JsonBehaviorKind on_error = JsonBehaviorKind::EMPTY_ARRAY;
  std::string alias;
  std::vector<std::string> col_aliases;
  bool is_lateral = false;

  JsonTableExpr() : TableExpr(TableExprKind::JSON_TABLE) {}
  ~JsonTableExpr() override = default;
};

// Optional materialization hint on a CTE (`AS [NOT] MATERIALIZED (...)`).
enum class CteMaterialize { DEFAULT, MATERIALIZED, NOT_MATERIALIZED };

// Single Common Table Expression inside a `WITH [RECURSIVE]` clause:
// `name [(col_alias0, ...)] AS [[NOT] MATERIALIZED] (SELECT ...)`.
struct CteDef {
  std::string name;
  std::vector<std::string> col_aliases;
  std::unique_ptr<SelectStmt> query;
  CteMaterialize materialize = CteMaterialize::DEFAULT;
  bool is_recursive = false;

  CteDef() noexcept;
  CteDef(std::string cte_name, std::vector<std::string> cte_col_aliases,
         std::unique_ptr<SelectStmt> cte_query,
         CteMaterialize cte_mat = CteMaterialize::DEFAULT,
         bool cte_rec = false);
  ~CteDef();

  CteDef(const CteDef&) = delete;
  CteDef& operator=(const CteDef&) = delete;
  CteDef(CteDef&&) noexcept;
  CteDef& operator=(CteDef&&) noexcept;
};

// Single start or end boundary of a window frame.
struct WindowFrameBound {
  WindowFrameBoundKind kind = WindowFrameBoundKind::UNBOUNDED_PRECEDING;
  std::unique_ptr<Expr> offset;
};

// Unbound window frame specification decoded from `PgQuery__WindowDef::frame_options`.
struct WindowFrame {
  WindowFrameMode mode = WindowFrameMode::RANGE;
  WindowFrameBound start;
  WindowFrameBound end;
  WindowFrameExclude exclude = WindowFrameExclude::NO_OTHERS;
  bool is_default = true;
};

// Unbound window specification appearing either in `SELECT ... WINDOW w AS (...)`
// (`name` non-empty) or inline inside `func(...) OVER (...)` (`name` empty).
struct WindowDef {
  std::string name;
  std::string ref_name;
  std::vector<std::unique_ptr<Expr>> partition_by;
  std::vector<OrderByItem> order_by;
  std::optional<WindowFrame> frame;
};

// Row-level locking clause attached to a top-level non-UNION `SELECT`:
// `FOR { UPDATE | NO KEY UPDATE | SHARE | KEY SHARE } [OF rel [, ...]]
//      [NOWAIT | SKIP LOCKED]`.
struct LockingClause {
  RowLockMode mode = RowLockMode::EXCLUSIVE;
  LockWaitPolicy wait_policy = LockWaitPolicy::BLOCK;
  std::vector<std::string> locked_rels;
};

// Discriminator for recursive `GROUP BY` grouping-set specifications parsed
// from PostgreSQL `GroupingSet`.
enum class GroupingSetKind { EMPTY, SIMPLE, ROLLUP, CUBE, SETS };

// Recursive grouping-set AST element:
//   - `EMPTY`: empty grouping set `()`.
//   - `SIMPLE`: one grouping element (`exprs.size() == 1`) or composite tuple
//     `(a, b)` (`exprs.size() > 1`) treated as an indivisible unit in
//     `ROLLUP`/`CUBE`/`GROUPING SETS`.
//   - `ROLLUP` / `CUBE` / `SETS`: nested child `GroupingSetItem`s.
struct GroupingSetItem {
  GroupingSetKind kind = GroupingSetKind::SIMPLE;
  std::vector<std::unique_ptr<Expr>> exprs;
  std::vector<GroupingSetItem> children;
};

// `[WITH ctes...] SELECT [DISTINCT] targets [FROM from_expr] [WHERE ...]
//                 [GROUP BY [DISTINCT] ...] [HAVING ...] [ORDER BY ...]
//                 [LIMIT ...] [OFFSET ...] [FOR UPDATE/SHARE ...]`.
// `from_table` remains populated when `from_expr` is a single plain `TableRef`
// for simple single-table scan compatibility.
// When `GROUPING SETS`, `ROLLUP`, `CUBE`, `GROUP BY ()`, or `GROUP BY DISTINCT`
// is used, `grouping_sets` holds the structured `GROUP BY` items (while plain
// `GROUP BY a, b` continues populating `group_by`).
struct SelectStmt : Statement {
  bool with_recursive = false;
  std::vector<CteDef> ctes;
  SetOpKind set_op = SetOpKind::NONE;
  std::unique_ptr<SelectStmt> set_left;
  std::unique_ptr<SelectStmt> set_right;
  std::vector<std::vector<std::unique_ptr<Expr>>> values_rows;
  std::vector<TargetEntry> targets;
  std::optional<TableRef> from_table;
  std::unique_ptr<TableExpr> from_expr;
  std::unique_ptr<Expr> where_clause;
  bool distinct = false;
  std::vector<std::unique_ptr<Expr>> group_by;
  std::vector<GroupingSetItem> grouping_sets;
  bool group_by_distinct = false;
  std::unique_ptr<Expr> having;
  std::vector<WindowDef> window_clause;
  std::vector<OrderByItem> order_by;
  std::unique_ptr<Expr> limit;
  std::unique_ptr<Expr> offset;
  std::vector<LockingClause> locking_clauses;

  SelectStmt() noexcept;
  ~SelectStmt() override;
};

inline SubqueryTableExpr::SubqueryTableExpr(
    std::unique_ptr<SelectStmt> sub_query, std::string sub_alias,
    std::vector<std::string> sub_col_aliases, bool lateral)
    : TableExpr(TableExprKind::SUBQUERY),
      query(std::move(sub_query)),
      alias(std::move(sub_alias)),
      col_aliases(std::move(sub_col_aliases)),
      is_lateral(lateral) {}

inline SubqueryTableExpr::~SubqueryTableExpr() = default;

inline FuncCallExpr::FuncCallExpr(std::string name,
                                  std::vector<std::unique_ptr<Expr>> arguments,
                                  bool is_agg_star, bool is_agg_distinct,
                                  std::unique_ptr<Expr> filter,
                                  std::unique_ptr<WindowDef> window_over,
                                  std::vector<std::string> named_args,
                                  bool internal_op,
                                  std::vector<OrderByItem> order_by)
    : Expr(ExprKind::FUNC_CALL),
      func_name(std::move(name)),
      args(std::move(arguments)),
      arg_names(std::move(named_args)),
      agg_star(is_agg_star),
      agg_distinct(is_agg_distinct),
      agg_order(std::move(order_by)),
      agg_filter(std::move(filter)),
      over(std::move(window_over)),
      is_internal_op(internal_op) {}

inline FuncCallExpr::~FuncCallExpr() = default;

inline JsonObjectAggExpr::JsonObjectAggExpr() : Expr(ExprKind::JSON_OBJECTAGG) {}
inline JsonObjectAggExpr::~JsonObjectAggExpr() = default;

inline JsonArrayAggExpr::JsonArrayAggExpr() : Expr(ExprKind::JSON_ARRAYAGG) {}
inline JsonArrayAggExpr::~JsonArrayAggExpr() = default;

inline CteDef::CteDef() noexcept = default;

inline CteDef::CteDef(std::string cte_name,
                      std::vector<std::string> cte_col_aliases,
                      std::unique_ptr<SelectStmt> cte_query,
                      CteMaterialize cte_mat, bool cte_rec)
    : name(std::move(cte_name)),
      col_aliases(std::move(cte_col_aliases)),
      query(std::move(cte_query)),
      materialize(cte_mat),
      is_recursive(cte_rec) {}

inline CteDef::~CteDef() = default;

inline CteDef::CteDef(CteDef&&) noexcept = default;

inline CteDef& CteDef::operator=(CteDef&&) noexcept = default;

inline SelectStmt::SelectStmt() noexcept : Statement(StmtKind::SELECT) {}

inline SelectStmt::~SelectStmt() = default;

inline SubqueryExpr::SubqueryExpr(SubqueryKind k, std::unique_ptr<Expr> test,
                                  std::unique_ptr<SelectStmt> sub,
                                  BinaryOp cmp_op)
    : Expr(ExprKind::SUBQUERY),
      sub_kind(k),
      test_expr(std::move(test)),
      subquery(std::move(sub)),
      compare_op(cmp_op) {}

inline SubqueryExpr::~SubqueryExpr() = default;

// `BEGIN [ISOLATION LEVEL ...] [READ ONLY | READ WRITE] [[NOT] DEFERRABLE]` /
// `START TRANSACTION ...`.
// All fields remain `std::nullopt` when omitted so `Session` inherits its
// current `session_default_txn_chars_` at `BEGIN` execution time instead of
// baking in hardcoded parser defaults.
struct BeginStmt : Statement {
  std::optional<IsolationLevel> isolation_level;
  std::optional<AccessMode> access_mode;
  std::optional<bool> deferrable;

  BeginStmt() noexcept : Statement(StmtKind::BEGIN) {}
  BeginStmt(std::optional<IsolationLevel> iso, std::optional<AccessMode> mode,
            std::optional<bool> def = std::nullopt) noexcept
      : Statement(StmtKind::BEGIN),
        isolation_level(iso),
        access_mode(mode),
        deferrable(def) {}
};

// `COMMIT [TRANSACTION | WORK] [AND [NO] CHAIN]`.
struct CommitStmt : Statement {
  bool chain = false;

  explicit CommitStmt(bool and_chain = false) noexcept
      : Statement(StmtKind::COMMIT), chain(and_chain) {}
};

// `ROLLBACK [TRANSACTION | WORK] [AND [NO] CHAIN]`.
struct RollbackStmt : Statement {
  bool chain = false;

  explicit RollbackStmt(bool and_chain = false) noexcept
      : Statement(StmtKind::ROLLBACK), chain(and_chain) {}
};

// `SAVEPOINT <name>`.
struct SavepointStmt : Statement {
  std::string name;

  explicit SavepointStmt(std::string sp_name)
      : Statement(StmtKind::SAVEPOINT), name(std::move(sp_name)) {}
};

// `ROLLBACK [WORK | TRANSACTION] TO [SAVEPOINT] <name>`.
struct RollbackToSavepointStmt : Statement {
  std::string name;

  explicit RollbackToSavepointStmt(std::string sp_name)
      : Statement(StmtKind::ROLLBACK_TO_SAVEPOINT), name(std::move(sp_name)) {}
};

// `RELEASE [SAVEPOINT] <name>`.
struct ReleaseSavepointStmt : Statement {
  std::string name;

  explicit ReleaseSavepointStmt(std::string sp_name)
      : Statement(StmtKind::RELEASE_SAVEPOINT), name(std::move(sp_name)) {}
};

// `SET TRANSACTION <transaction_mode [, ...]>`.
// Only the explicitly supplied fields (`std::nullopt` otherwise) override the
// active transaction's characteristics.
struct SetTransactionStmt : Statement {
  std::optional<IsolationLevel> isolation_level;
  std::optional<AccessMode> access_mode;
  std::optional<bool> deferrable;

  SetTransactionStmt(std::optional<IsolationLevel> iso,
                     std::optional<AccessMode> mode,
                     std::optional<bool> def = std::nullopt) noexcept
      : Statement(StmtKind::SET_TRANSACTION),
        isolation_level(iso),
        access_mode(mode),
        deferrable(def) {}
};

// `SET SESSION CHARACTERISTICS AS TRANSACTION <transaction_mode [, ...]>`.
// Only the explicitly supplied fields (`std::nullopt` otherwise) override the
// session default characteristics for future transactions.
struct SetSessionCharacteristicsStmt : Statement {
  std::optional<IsolationLevel> isolation_level;
  std::optional<AccessMode> access_mode;
  std::optional<bool> deferrable;

  SetSessionCharacteristicsStmt(std::optional<IsolationLevel> iso,
                                std::optional<AccessMode> mode,
                                std::optional<bool> def = std::nullopt) noexcept
      : Statement(StmtKind::SET_SESSION_CHARACTERISTICS),
        isolation_level(iso),
        access_mode(mode),
        deferrable(def) {}
};

// `SET [SESSION | LOCAL] <name> = <value | DEFAULT>`, `RESET <name>`, or
// `RESET ALL`.
// Parameter `name` is normalized to ASCII lowercase (empty when
// `is_reset_all == true`). Numeric/string/bool constants are captured verbatim
// as `value_text` (and multi-argument lists such as `SET search_path = a, b`
// populate `value_list`) so `Session` validates parameter-specific syntax
// (`22023`) and unknown GUC names (`42704`) uniformly at execution time.
struct SetGucStmt : Statement {
  std::string name;
  bool is_local = false;
  bool is_default = false;
  bool is_reset = false;
  bool is_reset_all = false;
  std::string value_text;
  std::vector<std::string> value_list;

  SetGucStmt() noexcept : Statement(StmtKind::SET_GUC) {}
};

// `SHOW <name>`.
// Parameter `name` is normalized to ASCII lowercase (`SHOW ALL` is rejected at
// parse time with `0A000` until multi-row parameter enumeration is added).
struct ShowGucStmt : Statement {
  std::string name;

  explicit ShowGucStmt(std::string param_name)
      : Statement(StmtKind::SHOW_GUC), name(std::move(param_name)) {}
};

// Single key column or expression entry inside
// `CREATE INDEX ... (col | (expr) [ASC | DESC], ...)`.
// Exactly one of `col_name` (plain column) or `expr` (expression key) is set.
struct IndexColumnSpec {
  std::string col_name;
  std::unique_ptr<Expr> expr;
  bool is_desc = false;
  std::string opclass;
};

// `CREATE [UNIQUE] INDEX [IF NOT EXISTS] index_name ON [schema.]table
//  [USING btree | hnsw | bm25 | trigram | graph] (cols_or_exprs)
//  [WITH (k = v, ...)] [WHERE predicate]`.
struct CreateIndexStmt : Statement {
  std::string schema_name;
  std::string index_name;
  std::string table_name;
  std::string access_method;  // "" or "btree" or "hnsw" / "bm25" / ...
  bool is_unique = false;
  bool if_not_exists = false;
  std::vector<IndexColumnSpec> columns;
  std::vector<std::pair<std::string, std::string>> with_options;
  std::unique_ptr<Expr> where_clause;

  CreateIndexStmt() noexcept : Statement(StmtKind::CREATE_INDEX) {}
};

// `DROP INDEX [IF EXISTS] [schema.]index_name [RESTRICT | CASCADE]`.
struct DropIndexStmt : Statement {
  std::string schema_name;
  std::string index_name;
  bool if_exists = false;
  bool cascade = false;

  DropIndexStmt() noexcept : Statement(StmtKind::DROP_INDEX) {}
};

// `CREATE TABLE [IF NOT EXISTS] [schema.]table [(col_names...)] AS <SelectStmt>
//  [WITH [NO] DATA]`.
struct CreateTableAsStmt : Statement {
  std::string schema_name;
  std::string table_name;
  bool if_not_exists = false;
  bool skip_data = false;
  std::vector<std::string> col_names;
  std::unique_ptr<SelectStmt> query;

  CreateTableAsStmt() noexcept : Statement(StmtKind::CREATE_TABLE_AS) {}
};

// `CREATE SCHEMA [IF NOT EXISTS] schema_name`.
struct CreateSchemaStmt : Statement {
  std::string schema_name;
  bool if_not_exists = false;

  CreateSchemaStmt() noexcept : Statement(StmtKind::CREATE_SCHEMA) {}
};

// `DROP SCHEMA [IF EXISTS] s1 [, s2 ...] [RESTRICT | CASCADE]`.
struct DropSchemaStmt : Statement {
  std::vector<std::string> schema_names;
  bool if_exists = false;
  bool cascade = false;

  DropSchemaStmt() noexcept : Statement(StmtKind::DROP_SCHEMA) {}
};

// `ALTER SCHEMA old_name RENAME TO new_name`.
struct AlterSchemaStmt : Statement {
  std::string old_name;
  std::string new_name;

  AlterSchemaStmt() noexcept : Statement(StmtKind::ALTER_SCHEMA) {}
};

// `CREATE [OR REPLACE] VIEW [schema.]view_name [(col_names...)] AS <SelectStmt>`.
// `query_sql` holds the canonically deparsed SELECT text produced by
// `pg_query_deparse_protobuf` for persistence in `ViewCatalogEntry`.
struct CreateViewStmt : Statement {
  std::string schema_name;
  std::string view_name;
  bool or_replace = false;
  std::vector<std::string> col_names;
  std::unique_ptr<SelectStmt> query;
  std::string query_sql;

  CreateViewStmt() noexcept : Statement(StmtKind::CREATE_VIEW) {}
};

// `DROP VIEW [IF EXISTS] [schema.]v1 [, v2 ...] [RESTRICT | CASCADE]`.
struct DropViewStmt : Statement {
  std::vector<TableRef> targets;
  bool if_exists = false;
  bool cascade = false;

  DropViewStmt() noexcept : Statement(StmtKind::DROP_VIEW) {}
};

// `ALTER VIEW [IF EXISTS] [schema.]view_name RENAME TO new_name`.
struct AlterViewStmt : Statement {
  std::string schema_name;
  std::string view_name;
  bool if_exists = false;
  std::string new_name;

  AlterViewStmt() noexcept : Statement(StmtKind::ALTER_VIEW) {}
};

// `CREATE MATERIALIZED VIEW [IF NOT EXISTS] [schema.]mv_name [(col_names...)]
//  [WITH (k = v, ...)] AS <SelectStmt> [WITH [NO] DATA]`.
struct CreateMaterializedViewStmt : Statement {
  std::string schema_name;
  std::string mv_name;
  bool if_not_exists = false;
  bool skip_data = false;
  std::vector<std::string> col_names;
  std::vector<std::pair<std::string, std::string>> with_options;
  std::unique_ptr<SelectStmt> query;
  std::string query_sql;

  CreateMaterializedViewStmt() noexcept
      : Statement(StmtKind::CREATE_MATERIALIZED_VIEW) {}
};

// `REFRESH MATERIALIZED VIEW [CONCURRENTLY] [schema.]mv_name [WITH [NO] DATA]`.
struct RefreshMaterializedViewStmt : Statement {
  std::string schema_name;
  std::string mv_name;
  bool concurrent = false;
  bool skip_data = false;

  RefreshMaterializedViewStmt() noexcept
      : Statement(StmtKind::REFRESH_MATERIALIZED_VIEW) {}
};

// `ALTER MATERIALIZED VIEW [IF EXISTS] [schema.]mv_name
//  { SET (k = v, ...) | RESET (k, ...) } [, ...]`.
struct AlterMaterializedViewStmt : Statement {
  std::string schema_name;
  std::string mv_name;
  bool if_exists = false;
  std::vector<std::pair<std::string, std::string>> set_options;
  std::vector<std::string> reset_options;

  AlterMaterializedViewStmt() noexcept
      : Statement(StmtKind::ALTER_MATERIALIZED_VIEW) {}
};

// `ALTER MATERIALIZED VIEW [IF EXISTS] [schema.]mv_name RENAME TO new_name`.
struct RenameMaterializedViewStmt : Statement {
  std::string schema_name;
  std::string mv_name;
  bool if_exists = false;
  std::string new_name;

  RenameMaterializedViewStmt() noexcept
      : Statement(StmtKind::RENAME_MATERIALIZED_VIEW) {}
};

// `DROP MATERIALIZED VIEW [IF EXISTS] [schema.]mv1 [, ...] [CASCADE|RESTRICT]`.
struct DropMaterializedViewStmt : Statement {
  std::vector<TableRef> targets;
  bool if_exists = false;
  bool cascade = false;

  DropMaterializedViewStmt() noexcept
      : Statement(StmtKind::DROP_MATERIALIZED_VIEW) {}
};

// `CREATE STATISTICS [IF NOT EXISTS] [[schema.]stat_name] [(kind, ...)]
//  ON col1, col2 [, ...] FROM [schema.]table_name`.
struct CreateStatisticsStmt : Statement {
  std::string schema_name;
  std::string stat_name;  // Empty when anonymous (`CREATE STATISTICS ON ...`).
  bool if_not_exists = false;
  std::vector<std::string> stat_types;  // Lowercased kind names; empty => all.
  std::vector<std::string> column_names;
  std::string table_schema;
  std::string table_name;

  CreateStatisticsStmt() noexcept : Statement(StmtKind::CREATE_STATISTICS) {}
};

// `DROP STATISTICS [IF EXISTS] [schema.]s1 [, s2 ...] [RESTRICT | CASCADE]`.
struct DropStatisticsStmt : Statement {
  std::vector<TableRef> targets;
  bool if_exists = false;
  bool cascade = false;

  DropStatisticsStmt() noexcept : Statement(StmtKind::DROP_STATISTICS) {}
};

// Single `col = value` assignment inside `UPDATE ... SET` or
// `INSERT ... ON CONFLICT DO UPDATE SET`.
struct UpdateAssignment {
  std::string col_name;
  // Empty for plain `SET col = val`. Non-empty for subscript path targets such
  // as `SET doc['a'][0] = val` (each entry is one subscript expression).
  std::vector<std::unique_ptr<Expr>> subscripts;
  std::unique_ptr<Expr> value;
};

// Single arbiter target inside `ON CONFLICT (col | (expr), ...) [WHERE ...]`.
// Exactly one of `col_name` (plain column) or `expr` (expression key) is set.
struct OnConflictArbiterElem {
  std::string col_name;
  std::unique_ptr<Expr> expr;
};

// Unbound `ON CONFLICT [ (arbiter_elems...) [WHERE arbiter_where] |
//  ON CONSTRAINT constraint_name ]
//  DO { NOTHING | UPDATE SET assignments... [WHERE where_clause] }` clause.
// (`OnConflictAction` is imported via `parser/ast_enums.hpp` from
// `common/base/expr_enums.hpp`.)
struct OnConflictClause {
  OnConflictAction action = OnConflictAction::NONE;
  std::vector<OnConflictArbiterElem> arbiter_elems;
  std::unique_ptr<Expr> arbiter_where;
  std::string constraint_name;
  std::vector<UpdateAssignment> assignments;
  std::unique_ptr<Expr> where_clause;
};

// Identity override policy on `INSERT`:
//   - `NONE`: default PostgreSQL behavior (reject explicit non-DEFAULT values
//     for `GENERATED ALWAYS AS IDENTITY` columns with `428C9`).
//   - `SYSTEM_VALUE`: accept user-supplied values for `ALWAYS` identity cols.
//   - `USER_VALUE`: ignore user-supplied values and generate via sequence.
enum class OverridingKind : uint8_t {
  NONE = 0,
  SYSTEM_VALUE = 1,
  USER_VALUE = 2,
};

// `[WITH ctes...] INSERT INTO [schema.]table [AS alias] [(columns...)]
//  [OVERRIDING {SYSTEM | USER} VALUE]
//  { DEFAULT VALUES | VALUES (...), ... | <SelectStmt> }
//  [ON CONFLICT ...] [RETURNING ...]`.
//
// Plain `INSERT ... VALUES (...), ...` without `ORDER BY`/`LIMIT`/`WITH`/
// set-ops populates `values_rows` (`query == nullptr`). `INSERT ... SELECT`,
// `UNION`, and `VALUES ... ORDER BY / LIMIT` populate `query` (`values_rows`
// empty). `INSERT ... DEFAULT VALUES` sets `default_values = true`.
struct InsertStmt : Statement {
  std::string schema_name;
  std::string table_name;
  std::string alias;
  bool with_recursive = false;
  std::vector<CteDef> ctes;
  std::vector<std::string> columns;
  OverridingKind overriding = OverridingKind::NONE;
  bool default_values = false;
  std::vector<std::vector<std::unique_ptr<Expr>>> values_rows;
  std::unique_ptr<SelectStmt> query;
  std::optional<OnConflictClause> on_conflict;
  std::vector<TargetEntry> returning;

  InsertStmt() noexcept : Statement(StmtKind::INSERT) {}
};

// `[WITH ctes...] UPDATE [schema.]table [AS alias] SET assignments...
//  [FROM from_expr] [WHERE where_clause] [RETURNING returning...]`.
struct UpdateStmt : Statement {
  bool with_recursive = false;
  std::vector<CteDef> ctes;
  TableRef target;
  std::vector<UpdateAssignment> assignments;
  std::unique_ptr<TableExpr> from_expr;
  std::unique_ptr<Expr> where_clause;
  std::vector<TargetEntry> returning;

  UpdateStmt() noexcept : Statement(StmtKind::UPDATE) {}
};

// `[WITH ctes...] DELETE FROM [schema.]table [AS alias]
//  [USING using_expr] [WHERE where_clause] [RETURNING returning...]`.
struct DeleteStmt : Statement {
  bool with_recursive = false;
  std::vector<CteDef> ctes;
  TableRef target;
  std::unique_ptr<TableExpr> using_expr;
  std::unique_ptr<Expr> where_clause;
  std::vector<TargetEntry> returning;

  DeleteStmt() noexcept : Statement(StmtKind::DELETE) {}
};

// `EXPLAIN [ANALYZE] [(ANALYZE, BUFFERS)] <SELECT | INSERT | UPDATE | DELETE>`.
struct ExplainStmt : Statement {
  bool analyze = false;
  bool buffers = false;
  std::unique_ptr<Statement> inner;

  ExplainStmt() noexcept : Statement(StmtKind::EXPLAIN) {}
};

// `VACUUM;` (database-wide) or `VACUUM [schema.]table;` (single table or
// partitioned parent cascading to its child partitions).
struct VacuumStmt : Statement {
  std::string target_schema;
  std::string target_table;

  VacuumStmt() noexcept : Statement(StmtKind::VACUUM) {}
};

// `ANALYZE [table];` collecting persistent table and column statistics.
// When `table == std::nullopt`, all tables in the database are analyzed.
struct AnalyzeStmt : Statement {
  std::optional<TableRef> table;

  AnalyzeStmt() noexcept : Statement(StmtKind::ANALYZE) {}
};

// `LISTEN <channel>;` subscribing the session to asynchronous notifications.
struct ListenStmt : Statement {
  std::string channel;

  ListenStmt() noexcept : Statement(StmtKind::LISTEN) {}
};

// `UNLISTEN <channel>;` or `UNLISTEN *;` cancelling notification subscriptions.
struct UnlistenStmt : Statement {
  std::string channel;
  bool unlisten_all = false;

  UnlistenStmt() noexcept : Statement(StmtKind::UNLISTEN) {}
};

// `NOTIFY <channel> [, '<payload>'];` broadcasting a transactional notification.
struct NotifyStmt : Statement {
  std::string channel;
  std::string payload;

  NotifyStmt() noexcept : Statement(StmtKind::NOTIFY) {}
};

// Single key/value entry inside `COPY ... WITH (...)` (or legacy COPY option
// clauses such as `CSV HEADER`, `DELIMITER ','`, `FORCE_QUOTE *`).
struct CopyOption {
  enum class ValueKind : uint8_t {
    NONE,
    BOOL,
    INT,
    STRING,
    STAR,
    IDENT_LIST,
  };

  std::string name;
  ValueKind kind = ValueKind::NONE;
  bool bool_val = false;
  int64_t int_val = 0;
  std::string str_val;
  std::vector<std::string> ident_list;
};

// `COPY tbl [(cols)] FROM/TO {'file' | STDIN | STDOUT} [WITH (...)] [WHERE ...]`
// or `COPY (query) TO {'file' | STDOUT} [WITH (...)]`.
struct CopyStmt : Statement {
  bool is_from = true;
  bool is_program = false;
  std::string table_schema;
  std::string table_name;
  std::vector<std::string> column_names;
  std::unique_ptr<Statement> query;
  std::optional<std::string> filename;
  std::vector<CopyOption> options;
  std::unique_ptr<Expr> where_clause;

  CopyStmt() noexcept : Statement(StmtKind::COPY) {}
};

}  // namespace rocksql::ast
