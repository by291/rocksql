// =============================================================================
// binder/binder.cpp — SQL Semantic Binding, Name Resolution & Coercion Rules
// =============================================================================

#include "binder/binder.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rocksql {
namespace {

// Returns the number of user-visible columns in `table`.
// When a table was created without an explicit PRIMARY KEY, `Catalog` appends
// a hidden `_rowid` (`INT8 NOT NULL`) column at the end of `table.columns`.
// User-facing SQL operations (`SELECT *`, `INSERT` without column list, and
// direct column lookups) operate exclusively over `[0, UserColumnCount - 1]`.
uint32_t UserColumnCount(const TableCatalogEntry& table) noexcept {
  const size_t total = table.columns.size();
  if (table.has_hidden_rowid && total > 0) {
    return static_cast<uint32_t>(total - 1);
  }
  return static_cast<uint32_t>(total);
}

std::string NormalizeSchemaName(std::string_view schema) {
  return schema.empty() ? std::string(Catalog::kDefaultSchema)
                        : std::string(schema);
}

// Holds the single-table FROM scope for M1 `SELECT` binding.
// `table == nullptr` represents a table-less `SELECT` (or `INSERT VALUES`).
struct BindContext {
  std::shared_ptr<const TableCatalogEntry> table;
  std::string alias;
};

// Checks whether an optional `[schema.][table.]` qualifier on a `ColumnRef` or
// `StarExpr` matches the active `BindContext` following PostgreSQL scoping:
//   - If the FROM table defines an alias `AS a`, ONLY `a.col` (with no schema
//     prefix) or unqualified `col` is visible; the underlying table name and
//     `schema.alias` are hidden.
//   - Otherwise, optional `schema` must match `table->schema_name` and optional
//     `table` must match `table->table_name`.
Status ValidateTableQualifier(std::string_view schema_qual,
                              std::string_view table_qual,
                              const BindContext& ctx) {
  if (ctx.table == nullptr) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "missing FROM-clause entry for table \"" + std::string(table_qual) +
            "\"");
  }

  if (!ctx.alias.empty()) {
    // In PostgreSQL, an alias cannot be schema-qualified (`public.a.col`),
    // and the original table name is shadowed by the alias.
    if (!schema_qual.empty() ||
        (!table_qual.empty() && table_qual != ctx.alias)) {
      const std::string ref_name =
          schema_qual.empty()
              ? std::string(table_qual)
              : std::string(schema_qual) + "." + std::string(table_qual);
      return Status::Error(
          SqlState::UNDEFINED_TABLE,
          "missing FROM-clause entry for table \"" + ref_name + "\"");
    }
    return Status::Ok();
  }

  if (!table_qual.empty() && table_qual != ctx.table->table_name) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "missing FROM-clause entry for table \"" + std::string(table_qual) +
            "\"");
  }

  if (!schema_qual.empty() && schema_qual != ctx.table->schema_name) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "missing FROM-clause entry for table \"" + std::string(schema_qual) +
            "." + std::string(table_qual) + "\"");
  }

  return Status::Ok();
}

// Checks whether an explicit `CAST(src AS dst)` / `src::dst` conversion is
// implemented by `Value::CastTo` in M1.
bool IsExplicitCastSupported(LogicalType src, LogicalType dst) noexcept {
  if (src.id == TypeId::INVALID || dst.id == TypeId::INVALID ||
      dst.id == TypeId::SQL_NULL) {
    return false;
  }

  if (src.id == TypeId::SQL_NULL || src.id == dst.id) {
    return true;
  }

  // Every concrete type formats to TEXT via PG text output, and TEXT parses
  // into any concrete M1 type via `Value::ParseFromText`.
  if (dst.id == TypeId::TEXT || src.id == TypeId::TEXT) {
    return true;
  }

  switch (src.id) {
    case TypeId::BOOLEAN:
      return dst.id == TypeId::INT4 || dst.id == TypeId::INT8;

    case TypeId::INT4:
    case TypeId::INT8:
      return dst.id == TypeId::INT4 || dst.id == TypeId::INT8 ||
             dst.id == TypeId::FLOAT8 || dst.id == TypeId::BOOLEAN ||
             dst.id == TypeId::NUMERIC;

    case TypeId::FLOAT8:
      return dst.id == TypeId::INT4 || dst.id == TypeId::INT8 ||
             dst.id == TypeId::NUMERIC;

    case TypeId::NUMERIC:
      return dst.id == TypeId::INT4 || dst.id == TypeId::INT8 ||
             dst.id == TypeId::FLOAT8 || dst.id == TypeId::NUMERIC;

    case TypeId::DATE:
      return dst.id == TypeId::TIMESTAMP;

    case TypeId::TIMESTAMP:
      return dst.id == TypeId::DATE;

    case TypeId::TEXT:
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return false;
  }

  return false;
}

// True when `ast_expr` is an unbound SQL string literal (`'...'`).
// PostgreSQL treats bare string literals as `unknown` type so they can coerce
// implicitly to typed columns in `INSERT` values and binary comparisons.
bool IsStringLiteral(const ast::Expr& ast_expr) noexcept {
  if (ast_expr.kind != ast::ExprKind::LITERAL) {
    return false;
  }
  const auto& lit = static_cast<const ast::LiteralExpr&>(ast_expr);
  return !lit.value.IsNull() && lit.value.Type().id == TypeId::TEXT;
}

// Wraps `expr` in `BoundCastExpr` when its type differs from `target_type`.
std::unique_ptr<BoundExpr> EnsureCast(std::unique_ptr<BoundExpr> expr,
                                      LogicalType target_type) {
  if (expr->return_type == target_type ||
      target_type.id == TypeId::SQL_NULL) {
    return expr;
  }
  return std::make_unique<BoundCastExpr>(std::move(expr), target_type);
}

BinaryOp TranslateBinaryOp(ast::BinaryOp op) noexcept {
  switch (op) {
    case ast::BinaryOp::ADD:
      return BinaryOp::ADD;
    case ast::BinaryOp::SUB:
      return BinaryOp::SUB;
    case ast::BinaryOp::MUL:
      return BinaryOp::MUL;
    case ast::BinaryOp::DIV:
      return BinaryOp::DIV;
    case ast::BinaryOp::MOD:
      return BinaryOp::MOD;
    case ast::BinaryOp::EQ:
      return BinaryOp::EQ;
    case ast::BinaryOp::NEQ:
      return BinaryOp::NEQ;
    case ast::BinaryOp::LT:
      return BinaryOp::LT;
    case ast::BinaryOp::LE:
      return BinaryOp::LTE;
    case ast::BinaryOp::GT:
      return BinaryOp::GT;
    case ast::BinaryOp::GE:
      return BinaryOp::GTE;
  }
  return BinaryOp::EQ;
}

bool IsComparisonOp(ast::BinaryOp op) noexcept {
  switch (op) {
    case ast::BinaryOp::EQ:
    case ast::BinaryOp::NEQ:
    case ast::BinaryOp::LT:
    case ast::BinaryOp::LE:
    case ast::BinaryOp::GT:
    case ast::BinaryOp::GE:
      return true;
    case ast::BinaryOp::ADD:
    case ast::BinaryOp::SUB:
    case ast::BinaryOp::MUL:
    case ast::BinaryOp::DIV:
    case ast::BinaryOp::MOD:
      return false;
  }
  return false;
}

std::string BinaryOpSymbol(ast::BinaryOp op) {
  switch (op) {
    case ast::BinaryOp::ADD:
      return "+";
    case ast::BinaryOp::SUB:
      return "-";
    case ast::BinaryOp::MUL:
      return "*";
    case ast::BinaryOp::DIV:
      return "/";
    case ast::BinaryOp::MOD:
      return "%";
    case ast::BinaryOp::EQ:
      return "=";
    case ast::BinaryOp::NEQ:
      return "<>";
    case ast::BinaryOp::LT:
      return "<";
    case ast::BinaryOp::LE:
      return "<=";
    case ast::BinaryOp::GT:
      return ">";
    case ast::BinaryOp::GE:
      return ">=";
  }
  return "?";
}

// Infers PostgreSQL's default output column name when no explicit `AS alias`
// was provided on a `SELECT` target expression.
std::string InferOutputColumnName(const ast::TargetEntry& target) {
  if (!target.alias.empty()) {
    return target.alias;
  }

  const ast::Expr* cur = target.expr.get();
  while (cur != nullptr && cur->kind == ast::ExprKind::TYPE_CAST) {
    cur = static_cast<const ast::TypeCastExpr*>(cur)->arg.get();
  }
  if (cur != nullptr && cur->kind == ast::ExprKind::COLUMN_REF) {
    return static_cast<const ast::ColumnRefExpr*>(cur)->column_name;
  }
  return "?column?";
}

// Recursively binds an unbound AST expression in `ctx`.
Result<std::unique_ptr<BoundExpr>> BindExpr(const ast::Expr& expr,
                                            const BindContext& ctx) {
  switch (expr.kind) {
    case ast::ExprKind::LITERAL: {
      const auto& lit = static_cast<const ast::LiteralExpr&>(expr);
      return std::make_unique<BoundConstantExpr>(lit.value);
    }

    case ast::ExprKind::COLUMN_REF: {
      const auto& col_ref = static_cast<const ast::ColumnRefExpr&>(expr);
      if (ctx.table == nullptr) {
        return Status::Error(
            SqlState::UNDEFINED_COLUMN,
            "column \"" + col_ref.column_name + "\" does not exist");
      }

      if (!col_ref.schema_name.empty() || !col_ref.table_name.empty()) {
        Status qst = ValidateTableQualifier(col_ref.schema_name,
                                            col_ref.table_name, ctx);
        if (!qst.ok()) {
          return qst;
        }
      }

      const std::optional<uint32_t> col_idx =
          ctx.table->FindColumnIndex(col_ref.column_name);
      const uint32_t user_cols = UserColumnCount(*ctx.table);
      if (!col_idx.has_value() || *col_idx >= user_cols) {
        return Status::Error(
            SqlState::UNDEFINED_COLUMN,
            "column \"" + col_ref.column_name + "\" does not exist");
      }

      const ColumnDef& col = ctx.table->columns[*col_idx];
      return std::make_unique<BoundColumnRefExpr>(*col_idx, col.type, col.name);
    }

    case ast::ExprKind::UNARY_OP: {
      const auto& unary = static_cast<const ast::UnaryOpExpr&>(expr);
      auto bound_arg = BindExpr(*unary.arg, ctx);
      if (!bound_arg.ok()) {
        return bound_arg.status();
      }

      const LogicalType arg_type = bound_arg.value()->return_type;
      if (!arg_type.IsNumeric() && arg_type.id != TypeId::SQL_NULL) {
        const std::string op_sym =
            unary.op == ast::UnaryOp::PLUS ? "+" : "-";
        return Status::Error(
            SqlState::UNDEFINED_FUNCTION,
            "operator does not exist: " + op_sym + " " + arg_type.Name());
      }

      const UnaryOp bound_op = (unary.op == ast::UnaryOp::PLUS)
                                   ? UnaryOp::PLUS
                                   : UnaryOp::MINUS;
      return std::make_unique<BoundUnaryExpr>(bound_op, arg_type,
                                              std::move(bound_arg.value()));
    }

    case ast::ExprKind::BINARY_OP: {
      const auto& bin = static_cast<const ast::BinaryOpExpr&>(expr);
      auto bound_lhs = BindExpr(*bin.left, ctx);
      if (!bound_lhs.ok()) {
        return bound_lhs.status();
      }
      auto bound_rhs = BindExpr(*bin.right, ctx);
      if (!bound_rhs.ok()) {
        return bound_rhs.status();
      }

      std::unique_ptr<BoundExpr> lhs = std::move(bound_lhs.value());
      std::unique_ptr<BoundExpr> rhs = std::move(bound_rhs.value());
      const LogicalType lhs_type = lhs->return_type;
      const LogicalType rhs_type = rhs->return_type;

      if (IsComparisonOp(bin.op)) {
        // PostgreSQL `unknown` literal coercion: in a comparison between a
        // typed non-TEXT operand and a bare string literal ('42', 'true'),
        // coerce the string literal to the typed peer's type via BoundCastExpr.
        if (lhs_type.id != TypeId::TEXT && lhs_type.id != TypeId::SQL_NULL &&
            IsStringLiteral(*bin.right)) {
          rhs = EnsureCast(std::move(rhs), lhs_type);
        } else if (rhs_type.id != TypeId::TEXT &&
                   rhs_type.id != TypeId::SQL_NULL &&
                   IsStringLiteral(*bin.left)) {
          lhs = EnsureCast(std::move(lhs), rhs_type);
        }

        const LogicalType common =
            CommonSuperType(lhs->return_type, rhs->return_type);
        if (common.id == TypeId::INVALID) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "operator does not exist: " + lhs->return_type.Name() + " " +
                  BinaryOpSymbol(bin.op) + " " + rhs->return_type.Name());
        }

        if (common.id != TypeId::SQL_NULL) {
          lhs = EnsureCast(std::move(lhs), common);
          rhs = EnsureCast(std::move(rhs), common);
        }

        return std::make_unique<BoundBinaryExpr>(
            TranslateBinaryOp(bin.op), LogicalType{TypeId::BOOLEAN},
            std::move(lhs), std::move(rhs));
      }

      // Arithmetic binary operators (`+`, `-`, `*`, `/`, `%`):
      // Both operands must be numeric or untyped NULL (`SQL_NULL`), promoted
      // along the widening numeric lattice `INT4 -> INT8 -> FLOAT8`.
      const bool lhs_ok =
          lhs_type.IsNumeric() || lhs_type.id == TypeId::SQL_NULL;
      const bool rhs_ok =
          rhs_type.IsNumeric() || rhs_type.id == TypeId::SQL_NULL;
      if (!lhs_ok || !rhs_ok) {
        return Status::Error(
            SqlState::UNDEFINED_FUNCTION,
            "operator does not exist: " + lhs_type.Name() + " " +
                BinaryOpSymbol(bin.op) + " " + rhs_type.Name());
      }

      const LogicalType common = CommonSuperType(lhs_type, rhs_type);
      if (common.id == TypeId::INVALID) {
        return Status::Error(
            SqlState::UNDEFINED_FUNCTION,
            "operator does not exist: " + lhs_type.Name() + " " +
                BinaryOpSymbol(bin.op) + " " + rhs_type.Name());
      }

      // PostgreSQL defines `%` (modulo) only on integral and numeric types,
      // not IEEE-754 `double precision` (`FLOAT8`).
      if (bin.op == ast::BinaryOp::MOD && common.id == TypeId::FLOAT8) {
        return Status::Error(
            SqlState::UNDEFINED_FUNCTION,
            "operator does not exist: FLOAT8 % FLOAT8");
      }

      if (common.id != TypeId::SQL_NULL) {
        lhs = EnsureCast(std::move(lhs), common);
        rhs = EnsureCast(std::move(rhs), common);
      }

      return std::make_unique<BoundBinaryExpr>(
          TranslateBinaryOp(bin.op), common, std::move(lhs), std::move(rhs));
    }

    case ast::ExprKind::BOOL_OP: {
      const auto& bool_expr = static_cast<const ast::BoolOpExpr&>(expr);

      BoolOp bound_op = BoolOp::AND;
      std::string op_name = "AND";
      if (bool_expr.op == ast::BoolOp::OR) {
        bound_op = BoolOp::OR;
        op_name = "OR";
      } else if (bool_expr.op == ast::BoolOp::NOT) {
        bound_op = BoolOp::NOT;
        op_name = "NOT";
      }

      std::vector<std::unique_ptr<BoundExpr>> bound_args;
      bound_args.reserve(bool_expr.args.size());
      for (const auto& ast_arg : bool_expr.args) {
        auto arg_res = BindExpr(*ast_arg, ctx);
        if (!arg_res.ok()) {
          return arg_res.status();
        }
        std::unique_ptr<BoundExpr> arg = std::move(arg_res.value());
        const TypeId tid = arg->return_type.id;
        if (tid != TypeId::BOOLEAN && tid != TypeId::SQL_NULL) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "argument of " + op_name + " must be type BOOLEAN, not type " +
                  arg->return_type.Name());
        }
        if (tid == TypeId::SQL_NULL) {
          arg = EnsureCast(std::move(arg), LogicalType{TypeId::BOOLEAN});
        }
        bound_args.push_back(std::move(arg));
      }

      return std::make_unique<BoundBoolExpr>(bound_op, std::move(bound_args));
    }

    case ast::ExprKind::NULL_TEST: {
      const auto& nt = static_cast<const ast::NullTestExpr&>(expr);
      auto bound_arg = BindExpr(*nt.arg, ctx);
      if (!bound_arg.ok()) {
        return bound_arg.status();
      }
      const NullTestOp op = (nt.test_kind == ast::NullTestKind::IS_NULL)
                                ? NullTestOp::IS_NULL
                                : NullTestOp::IS_NOT_NULL;
      return std::make_unique<BoundNullTestExpr>(op,
                                                 std::move(bound_arg.value()));
    }

    case ast::ExprKind::TYPE_CAST: {
      const auto& tc = static_cast<const ast::TypeCastExpr&>(expr);
      auto bound_arg = BindExpr(*tc.arg, ctx);
      if (!bound_arg.ok()) {
        return bound_arg.status();
      }
      if (!IsExplicitCastSupported(bound_arg.value()->return_type,
                                   tc.target_type)) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "cannot cast type " + bound_arg.value()->return_type.Name() +
                " to " + tc.target_type.Name());
      }
      return std::make_unique<BoundCastExpr>(std::move(bound_arg.value()),
                                             tc.target_type);
    }

    case ast::ExprKind::STAR:
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "'*' is only valid in a top-level SELECT target list");
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "Binder: unknown ast::ExprKind");
}

// Applies PostgreSQL assignment coercion when storing `expr` (parsed from
// `ast_expr`) into a target column of type `target_type`.
Result<std::unique_ptr<BoundExpr>> CoerceForAssignment(
    std::unique_ptr<BoundExpr> expr, const ast::Expr& ast_expr,
    LogicalType target_type) {
  const LogicalType src_type = expr->return_type;
  if (src_type == target_type) {
    return expr;
  }

  // Untyped SQL NULL adapts to any concrete column type.
  if (src_type.id == TypeId::SQL_NULL) {
    return EnsureCast(std::move(expr), target_type);
  }

  // Numeric types assign across INT4 <-> INT8 <-> NUMERIC <-> FLOAT8 (checked
  // at runtime / constant-folding time for narrowing range violations -> 22003).
  if (src_type.IsNumeric() && target_type.IsNumeric()) {
    return EnsureCast(std::move(expr), target_type);
  }

  // DATE <-> TIMESTAMP assignment coercion (matches PostgreSQL assignment rules).
  if ((src_type.id == TypeId::DATE && target_type.id == TypeId::TIMESTAMP) ||
      (src_type.id == TypeId::TIMESTAMP && target_type.id == TypeId::DATE)) {
    return EnsureCast(std::move(expr), target_type);
  }

  // Every concrete type can be formatted to TEXT on assignment in PostgreSQL.
  if (target_type.id == TypeId::TEXT) {
    return EnsureCast(std::move(expr), target_type);
  }

  // Bare string literals behave like PostgreSQL `unknown` constants and coerce
  // to BOOLEAN / INT4 / INT8 / FLOAT8 via PG text input parsing (`22P02` /
  // `22003` if invalid).
  if (src_type.id == TypeId::TEXT && IsStringLiteral(ast_expr)) {
    return EnsureCast(std::move(expr), target_type);
  }

  return Status::Error(
      SqlState::UNDEFINED_FUNCTION,
      "column is of type " + target_type.Name() +
          " but expression is of type " + src_type.Name());
}

Result<std::unique_ptr<BoundStatement>> BindCreateTable(
    const ast::CreateTableStmt& stmt) {
  if (stmt.table_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "table name cannot be empty");
  }
  if (stmt.columns.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "table \"" + stmt.table_name +
                             "\" must have at least one column");
  }

  CreateTableRequest req;
  req.schema_name = NormalizeSchemaName(stmt.schema_name);
  req.table_name = stmt.table_name;
  req.if_not_exists = stmt.if_not_exists;
  req.columns.reserve(stmt.columns.size());

  std::unordered_map<std::string_view, uint32_t> col_indices;
  col_indices.reserve(stmt.columns.size());

  for (size_t i = 0; i < stmt.columns.size(); ++i) {
    const ast::ColumnSpec& spec = stmt.columns[i];
    if (spec.name.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "column name cannot be empty");
    }

    const uint32_t idx = static_cast<uint32_t>(i);
    req.columns.push_back(ColumnDef{
        idx,
        spec.name,
        spec.type,
        spec.nullable,
    });

    if (!col_indices.emplace(req.columns.back().name, idx).second) {
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "column \"" + spec.name + "\" specified more than once");
    }

    if (spec.is_primary_key) {
      req.columns.back().nullable = false;
      req.pk_column_names.push_back(spec.name);
    }
  }

  if (!stmt.table_pk_cols.empty()) {
    std::unordered_set<uint32_t> seen_pk;
    for (const std::string& pk_name : stmt.table_pk_cols) {
      const auto it = col_indices.find(pk_name);
      if (it == col_indices.end()) {
        return Status::Error(
            SqlState::UNDEFINED_COLUMN,
            "column \"" + pk_name + "\" named in key does not exist");
      }
      if (!seen_pk.insert(it->second).second) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "column \"" + pk_name +
                "\" appears twice in primary key constraint");
      }
      req.columns[it->second].nullable = false;
      req.pk_column_names.push_back(pk_name);
    }
  }

  if (req.pk_column_names.empty() &&
      col_indices.find(Catalog::kHiddenRowIdColumnName) != col_indices.end()) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "column name \"_rowid\" conflicts with internal row identifier");
  }

  return std::make_unique<BoundCreateTable>(std::move(req));
}

Result<std::unique_ptr<BoundStatement>> BindDropTable(
    const ast::DropTableStmt& stmt) {
  if (stmt.table_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "table name cannot be empty");
  }
  return std::make_unique<BoundDropTable>(
      NormalizeSchemaName(stmt.schema_name), stmt.table_name, stmt.if_exists);
}

Result<std::unique_ptr<BoundStatement>> BindInsert(
    const ast::InsertStmt& stmt, const Catalog& catalog) {
  auto table_res = catalog.GetTable(stmt.schema_name, stmt.table_name);
  if (!table_res.ok()) {
    return table_res.status();
  }
  std::shared_ptr<const TableCatalogEntry> table = std::move(table_res.value());

  const uint32_t user_col_count = UserColumnCount(*table);
  std::vector<uint32_t> target_col_indices;

  if (stmt.columns.empty()) {
    target_col_indices.reserve(user_col_count);
    for (uint32_t i = 0; i < user_col_count; ++i) {
      target_col_indices.push_back(i);
    }
  } else {
    target_col_indices.reserve(stmt.columns.size());
    std::unordered_set<uint32_t> seen_cols;
    for (const std::string& col_name : stmt.columns) {
      const std::optional<uint32_t> col_idx = table->FindColumnIndex(col_name);
      if (!col_idx.has_value() || *col_idx >= user_col_count) {
        return Status::Error(
            SqlState::UNDEFINED_COLUMN,
            "column \"" + col_name + "\" of relation \"" + table->table_name +
                "\" does not exist");
      }
      if (!seen_cols.insert(*col_idx).second) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "column \"" + col_name + "\" specified more than once");
      }
      target_col_indices.push_back(*col_idx);
    }
  }

  if (stmt.values_rows.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "INSERT VALUES must contain at least one row");
  }

  auto bound = std::make_unique<BoundInsert>();
  bound->table = table;
  bound->column_indices = target_col_indices;
  bound->rows.reserve(stmt.values_rows.size());

  // VALUES rows have no FROM table in scope; any ColumnRef fails with 42703.
  const BindContext empty_ctx{};

  for (const auto& ast_row : stmt.values_rows) {
    if (ast_row.size() != target_col_indices.size()) {
      const std::string msg =
          ast_row.size() > target_col_indices.size()
              ? "INSERT has more expressions than target columns"
              : "INSERT has more target columns than expressions";
      return Status::Error(SqlState::SYNTAX_ERROR, msg);
    }

    std::vector<std::unique_ptr<BoundExpr>> aligned_row(user_col_count);
    for (size_t i = 0; i < target_col_indices.size(); ++i) {
      const uint32_t col_idx = target_col_indices[i];
      auto expr_res = BindExpr(*ast_row[i], empty_ctx);
      if (!expr_res.ok()) {
        return expr_res.status();
      }

      auto coerced_res = CoerceForAssignment(
          std::move(expr_res.value()), *ast_row[i], table->columns[col_idx].type);
      if (!coerced_res.ok()) {
        return coerced_res.status();
      }
      aligned_row[col_idx] = std::move(coerced_res.value());
    }

    // Fill any omitted columns with typed NULLs so PhysicalInsert validates
    // NOT NULL constraints uniformly with SQLSTATE 23502.
    for (uint32_t c = 0; c < user_col_count; ++c) {
      if (aligned_row[c] == nullptr) {
        aligned_row[c] = std::make_unique<BoundConstantExpr>(
            Value::Null(table->columns[c].type));
      }
    }

    bound->rows.push_back(std::move(aligned_row));
  }

  return bound;
}

// Binds an optional `WHERE` clause in `ctx`, ensuring its resolved type is
// `BOOLEAN` (or untyped `SQL_NULL`, implicitly cast to `BOOLEAN`).
Result<std::unique_ptr<BoundExpr>> BindWhereClause(const ast::Expr* where_clause,
                                                   const BindContext& ctx) {
  if (where_clause == nullptr) {
    return std::unique_ptr<BoundExpr>{nullptr};
  }

  auto where_res = BindExpr(*where_clause, ctx);
  if (!where_res.ok()) {
    return where_res.status();
  }

  std::unique_ptr<BoundExpr> where = std::move(where_res.value());
  const TypeId where_tid = where->return_type.id;
  if (where_tid != TypeId::BOOLEAN && where_tid != TypeId::SQL_NULL) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "argument of WHERE must be type BOOLEAN, not type " +
            where->return_type.Name());
  }
  if (where_tid == TypeId::SQL_NULL) {
    where = EnsureCast(std::move(where), LogicalType{TypeId::BOOLEAN});
  }
  return where;
}

Result<std::unique_ptr<BoundStatement>> BindSelect(
    const ast::SelectStmt& stmt, const Catalog& catalog) {
  BindContext ctx;
  if (stmt.from_table.has_value()) {
    auto table_res = catalog.GetTable(stmt.from_table->schema_name,
                                      stmt.from_table->table_name);
    if (!table_res.ok()) {
      return table_res.status();
    }
    ctx.table = std::move(table_res.value());
    ctx.alias = stmt.from_table->alias;
  }

  auto bound = std::make_unique<BoundSelect>();
  bound->table = ctx.table;

  // Bind target list and expand `*` / `table.*` excluding hidden `_rowid`.
  for (const ast::TargetEntry& target : stmt.targets) {
    if (target.expr->kind == ast::ExprKind::STAR) {
      if (ctx.table == nullptr) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "SELECT * with no tables specified is not valid");
      }

      const auto& star = static_cast<const ast::StarExpr&>(*target.expr);
      if (!star.schema_name.empty() || !star.table_name.empty()) {
        Status qst =
            ValidateTableQualifier(star.schema_name, star.table_name, ctx);
        if (!qst.ok()) {
          return qst;
        }
      }

      const uint32_t user_cols = UserColumnCount(*ctx.table);
      for (uint32_t i = 0; i < user_cols; ++i) {
        const ColumnDef& col = ctx.table->columns[i];
        bound->select_list.push_back(BoundSelectItem{
            col.name,
            std::make_unique<BoundColumnRefExpr>(i, col.type, col.name),
        });
      }
      continue;
    }

    auto bound_expr = BindExpr(*target.expr, ctx);
    if (!bound_expr.ok()) {
      return bound_expr.status();
    }

    bound->select_list.push_back(BoundSelectItem{
        InferOutputColumnName(target),
        std::move(bound_expr.value()),
    });
  }

  auto where_res = BindWhereClause(stmt.where_clause.get(), ctx);
  if (!where_res.ok()) {
    return where_res.status();
  }
  bound->where_expr = std::move(where_res.value());

  return bound;
}

// Binds `CREATE [UNIQUE] INDEX` against `catalog`:
//   - Resolves target table (`42P01` if absent).
//   - Resolves every index column name to a 0-based user column index,
//     rejecting unknown columns and hidden `_rowid` (`42703`).
//   - Rejects duplicate column names within a single index definition (`42601`).
Result<std::unique_ptr<BoundStatement>> BindCreateIndex(
    const ast::CreateIndexStmt& stmt, const Catalog& catalog) {
  if (stmt.index_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "index name cannot be empty");
  }
  if (stmt.table_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "table name cannot be empty");
  }
  if (stmt.columns.empty()) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "index \"" + stmt.index_name + "\" must specify at least one column");
  }

  auto table_res = catalog.GetTable(stmt.schema_name, stmt.table_name);
  if (!table_res.ok()) {
    return table_res.status();
  }
  const std::shared_ptr<const TableCatalogEntry>& table = table_res.value();
  const uint32_t user_col_count = UserColumnCount(*table);

  CreateIndexRequest req;
  req.schema_name = table->schema_name;
  req.index_name = stmt.index_name;
  req.table_name = table->table_name;
  req.is_unique = stmt.is_unique;
  req.if_not_exists = stmt.if_not_exists;
  req.key_columns.reserve(stmt.columns.size());

  std::unordered_set<uint32_t> seen_cols;
  seen_cols.reserve(stmt.columns.size());

  for (const ast::IndexColumnSpec& col : stmt.columns) {
    const std::optional<uint32_t> col_idx = table->FindColumnIndex(col.col_name);
    if (!col_idx.has_value() || *col_idx >= user_col_count) {
      return Status::Error(
          SqlState::UNDEFINED_COLUMN,
          "column \"" + col.col_name + "\" does not exist");
    }
    if (!seen_cols.insert(*col_idx).second) {
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "index \"" + stmt.index_name + "\" contains duplicate column \"" +
              col.col_name + "\"");
    }
    req.key_columns.push_back(IndexColumnDef{*col_idx, col.is_desc});
  }

  return std::make_unique<BoundCreateIndex>(std::move(req));
}

Result<std::unique_ptr<BoundStatement>> BindDropIndex(
    const ast::DropIndexStmt& stmt) {
  if (stmt.index_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "index name cannot be empty");
  }
  return std::make_unique<BoundDropIndex>(
      NormalizeSchemaName(stmt.schema_name), stmt.index_name, stmt.if_exists);
}

// Binds `UPDATE [schema.]table [AS alias] SET ... [WHERE ...]`:
//   - Resolves target table (`42P01`) and establishes `BindContext` with alias
//     so both `SET` RHS expressions and `WHERE` follow PostgreSQL scoping.
//   - Rejects unknown target columns and hidden `_rowid` (`42703`).
//   - Rejects duplicate assignments to the same column (`42601`).
//   - Coerces each RHS expression to the target column's `LogicalType` using
//     `CoerceForAssignment` (numeric widening/narrowing, `unknown` string
//     literal coercion, `NULL` adaptation).
Result<std::unique_ptr<BoundStatement>> BindUpdate(
    const ast::UpdateStmt& stmt, const Catalog& catalog) {
  if (stmt.assignments.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "UPDATE must specify at least one assignment");
  }

  auto table_res =
      catalog.GetTable(stmt.target.schema_name, stmt.target.table_name);
  if (!table_res.ok()) {
    return table_res.status();
  }

  BindContext ctx;
  ctx.table = std::move(table_res.value());
  ctx.alias = stmt.target.alias;

  const uint32_t user_col_count = UserColumnCount(*ctx.table);
  auto bound = std::make_unique<BoundUpdate>();
  bound->table = ctx.table;
  bound->assignments.reserve(stmt.assignments.size());

  std::unordered_set<uint32_t> seen_cols;
  seen_cols.reserve(stmt.assignments.size());

  for (const ast::UpdateAssignment& assign : stmt.assignments) {
    const std::optional<uint32_t> col_idx =
        ctx.table->FindColumnIndex(assign.col_name);
    if (!col_idx.has_value() || *col_idx >= user_col_count) {
      return Status::Error(
          SqlState::UNDEFINED_COLUMN,
          "column \"" + assign.col_name + "\" of relation \"" +
              ctx.table->table_name + "\" does not exist");
    }
    if (!seen_cols.insert(*col_idx).second) {
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "multiple assignments to same column \"" + assign.col_name + "\"");
    }

    auto rhs_res = BindExpr(*assign.value, ctx);
    if (!rhs_res.ok()) {
      return rhs_res.status();
    }

    auto coerced_res = CoerceForAssignment(std::move(rhs_res.value()),
                                           *assign.value,
                                           ctx.table->columns[*col_idx].type);
    if (!coerced_res.ok()) {
      return coerced_res.status();
    }

    bound->assignments.push_back(
        BoundUpdateAssignment{*col_idx, std::move(coerced_res.value())});
  }

  auto where_res = BindWhereClause(stmt.where_clause.get(), ctx);
  if (!where_res.ok()) {
    return where_res.status();
  }
  bound->where_expr = std::move(where_res.value());

  return bound;
}

// Binds `DELETE FROM [schema.]table [AS alias] [WHERE ...]`.
Result<std::unique_ptr<BoundStatement>> BindDelete(
    const ast::DeleteStmt& stmt, const Catalog& catalog) {
  auto table_res =
      catalog.GetTable(stmt.target.schema_name, stmt.target.table_name);
  if (!table_res.ok()) {
    return table_res.status();
  }

  BindContext ctx;
  ctx.table = std::move(table_res.value());
  ctx.alias = stmt.target.alias;

  auto bound = std::make_unique<BoundDelete>();
  bound->table = ctx.table;

  auto where_res = BindWhereClause(stmt.where_clause.get(), ctx);
  if (!where_res.ok()) {
    return where_res.status();
  }
  bound->where_expr = std::move(where_res.value());

  return bound;
}

// Binds `EXPLAIN <inner>` and verifies `inner` is one of `SELECT`, `INSERT`,
// `UPDATE`, or `DELETE`.
Result<std::unique_ptr<BoundStatement>> BindExplain(
    const ast::ExplainStmt& stmt, const Catalog& catalog) {
  if (stmt.inner == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Binder: ExplainStmt missing inner statement");
  }

  auto inner_res = Binder::Bind(*stmt.inner, catalog);
  if (!inner_res.ok()) {
    return inner_res.status();
  }

  const BoundStmtKind k = inner_res.value()->kind;
  if (k != BoundStmtKind::SELECT && k != BoundStmtKind::INSERT &&
      k != BoundStmtKind::UPDATE && k != BoundStmtKind::DELETE) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "feature not supported: EXPLAIN for non-query/non-DML statement");
  }

  return std::make_unique<BoundExplain>(std::move(inner_res.value()));
}

}  // namespace

Result<std::unique_ptr<BoundStatement>> Binder::Bind(const ast::Statement& stmt,
                                                     const Catalog& catalog) {
  switch (stmt.kind) {
    case ast::StmtKind::CREATE_TABLE:
      return BindCreateTable(static_cast<const ast::CreateTableStmt&>(stmt));

    case ast::StmtKind::DROP_TABLE:
      return BindDropTable(static_cast<const ast::DropTableStmt&>(stmt));

    case ast::StmtKind::INSERT:
      return BindInsert(static_cast<const ast::InsertStmt&>(stmt), catalog);

    case ast::StmtKind::SELECT:
      return BindSelect(static_cast<const ast::SelectStmt&>(stmt), catalog);

    case ast::StmtKind::BEGIN:
      return std::make_unique<BoundBegin>(
          static_cast<const ast::BeginStmt&>(stmt).isolation_level);

    case ast::StmtKind::COMMIT:
      return std::make_unique<BoundCommit>();

    case ast::StmtKind::ROLLBACK:
      return std::make_unique<BoundRollback>();

    case ast::StmtKind::CREATE_INDEX:
      return BindCreateIndex(
          static_cast<const ast::CreateIndexStmt&>(stmt), catalog);

    case ast::StmtKind::DROP_INDEX:
      return BindDropIndex(static_cast<const ast::DropIndexStmt&>(stmt));

    case ast::StmtKind::UPDATE:
      return BindUpdate(static_cast<const ast::UpdateStmt&>(stmt), catalog);

    case ast::StmtKind::DELETE:
      return BindDelete(static_cast<const ast::DeleteStmt&>(stmt), catalog);

    case ast::StmtKind::EXPLAIN:
      return BindExplain(static_cast<const ast::ExplainStmt&>(stmt), catalog);

    case ast::StmtKind::VACUUM:
      return std::make_unique<BoundVacuum>();
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "Binder: unknown ast::StmtKind");
}

}  // namespace rocksql
