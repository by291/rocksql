// =============================================================================
// binder/binder.cpp — SQL Semantic Binding, Name Resolution & Coercion Rules
// =============================================================================

#include "binder/binder.hpp"

#include <algorithm>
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
    case ast::BinaryOp::CONCAT:
      return BinaryOp::CONCAT;
    case ast::BinaryOp::LIKE:
      return BinaryOp::LIKE;
    case ast::BinaryOp::ILIKE:
      return BinaryOp::ILIKE;
    case ast::BinaryOp::IS_DISTINCT_FROM:
      return BinaryOp::IS_DISTINCT_FROM;
    case ast::BinaryOp::IS_NOT_DISTINCT_FROM:
      return BinaryOp::IS_NOT_DISTINCT_FROM;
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
    case ast::BinaryOp::IS_DISTINCT_FROM:
    case ast::BinaryOp::IS_NOT_DISTINCT_FROM:
      return true;
    case ast::BinaryOp::ADD:
    case ast::BinaryOp::SUB:
    case ast::BinaryOp::MUL:
    case ast::BinaryOp::DIV:
    case ast::BinaryOp::MOD:
    case ast::BinaryOp::CONCAT:
    case ast::BinaryOp::LIKE:
    case ast::BinaryOp::ILIKE:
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
    case ast::BinaryOp::CONCAT:
      return "||";
    case ast::BinaryOp::LIKE:
      return "~~";
    case ast::BinaryOp::ILIKE:
      return "~~*";
    case ast::BinaryOp::IS_DISTINCT_FROM:
      return "IS DISTINCT FROM";
    case ast::BinaryOp::IS_NOT_DISTINCT_FROM:
      return "IS NOT DISTINCT FROM";
  }
  return "?";
}

// Normalizes `INT4`, `INT8`, and `NUMERIC` to explicit `(precision, scale)`
// modifiers for fixed-point `*` and `/` result type computation.
std::pair<uint8_t, uint8_t> EffectiveNumericPrecisionScale(
    LogicalType t) noexcept {
  if (t.id == TypeId::INT4) {
    return {10, 0};
  }
  if (t.id == TypeId::INT8) {
    return {19, 0};
  }
  if (t.precision == 0 && t.scale == 0) {
    return {LogicalType::kDefaultNumericPrecision,
            LogicalType::kDefaultNumericScale};
  }
  return {t.precision, t.scale};
}

// Binds a comparison pair (`=`, `<>`, `<`, `<=`, `>`, `>=`, `IS [NOT] DISTINCT
// FROM`, simple `CASE x WHEN v`, or `NULLIF(a, b)`), applying PostgreSQL
// `unknown` string-literal coercion and `CommonSuperType` promotion.
Result<std::unique_ptr<BoundExpr>> BindComparisonPair(
    BinaryOp bound_op, std::string_view op_symbol,
    std::unique_ptr<BoundExpr> lhs, std::unique_ptr<BoundExpr> rhs,
    const ast::Expr* ast_lhs, const ast::Expr* ast_rhs) {
  const LogicalType lhs_type = lhs->return_type;
  const LogicalType rhs_type = rhs->return_type;

  if (lhs_type.id != TypeId::TEXT && lhs_type.id != TypeId::SQL_NULL &&
      ast_rhs != nullptr && IsStringLiteral(*ast_rhs)) {
    rhs = EnsureCast(std::move(rhs), lhs_type);
  } else if (rhs_type.id != TypeId::TEXT && rhs_type.id != TypeId::SQL_NULL &&
             ast_lhs != nullptr && IsStringLiteral(*ast_lhs)) {
    lhs = EnsureCast(std::move(lhs), rhs_type);
  }

  const LogicalType common =
      CommonSuperType(lhs->return_type, rhs->return_type);
  if (common.id == TypeId::INVALID) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "operator does not exist: " + lhs->return_type.Name() + " " +
            std::string(op_symbol) + " " + rhs->return_type.Name());
  }

  if (common.id != TypeId::SQL_NULL) {
    lhs = EnsureCast(std::move(lhs), common);
    rhs = EnsureCast(std::move(rhs), common);
  }

  return std::make_unique<BoundBinaryExpr>(
      bound_op, LogicalType{TypeId::BOOLEAN}, std::move(lhs), std::move(rhs));
}

// Resolves the unified result `LogicalType` across a list of sibling branches
// (`CASE` `THEN`/`ELSE` arms or `COALESCE` arguments) and inserts implicit
// `BoundCastExpr`s to that common type:
//   - Bare string literals (`'foo'`) behave like PostgreSQL `unknown` constants
//     and adopt any concrete non-NULL, non-literal sibling type (`DATE`,
//     `NUMERIC`, etc.).
//   - If all branches are `SQL_NULL` or bare string literals, string literals
//     resolve the group to `TEXT`; pure all-NULL stays `SQL_NULL`.
Result<LogicalType> ResolveCommonBranchType(
    std::vector<std::unique_ptr<BoundExpr>>* bound_exprs,
    const std::vector<const ast::Expr*>& ast_exprs,
    std::string_view construct_name) {
  LogicalType common{TypeId::SQL_NULL};
  bool saw_string_literal = false;

  for (size_t i = 0; i < bound_exprs->size(); ++i) {
    const LogicalType t = (*bound_exprs)[i]->return_type;
    if (t.id == TypeId::SQL_NULL) {
      continue;
    }
    if (i < ast_exprs.size() && ast_exprs[i] != nullptr &&
        IsStringLiteral(*ast_exprs[i])) {
      saw_string_literal = true;
      continue;
    }

    if (common.id == TypeId::SQL_NULL) {
      common = t;
    } else {
      const LogicalType merged = CommonSuperType(common, t);
      if (merged.id == TypeId::INVALID) {
        return Status::Error(
            SqlState::UNDEFINED_FUNCTION,
            std::string(construct_name) + " types " + common.Name() +
                " and " + t.Name() + " cannot be matched");
      }
      common = merged;
    }
  }

  if (common.id == TypeId::SQL_NULL && saw_string_literal) {
    common = LogicalType{TypeId::TEXT};
  }

  if (common.id != TypeId::SQL_NULL) {
    for (auto& expr : *bound_exprs) {
      expr = EnsureCast(std::move(expr), common);
    }
  }

  return common;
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
  if (cur != nullptr && cur->kind == ast::ExprKind::CASE) {
    return "case";
  }
  if (cur != nullptr && cur->kind == ast::ExprKind::COALESCE) {
    return "coalesce";
  }
  if (cur != nullptr && cur->kind == ast::ExprKind::FUNC_CALL) {
    return static_cast<const ast::FuncCallExpr*>(cur)->func_name;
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
        return BindComparisonPair(
            TranslateBinaryOp(bin.op), BinaryOpSymbol(bin.op), std::move(lhs),
            std::move(rhs), bin.left.get(), bin.right.get());
      }

      if (bin.op == ast::BinaryOp::CONCAT) {
        const bool lhs_ok =
            lhs_type.id == TypeId::TEXT || lhs_type.id == TypeId::SQL_NULL;
        const bool rhs_ok =
            rhs_type.id == TypeId::TEXT || rhs_type.id == TypeId::SQL_NULL;
        if (!lhs_ok || !rhs_ok) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "operator does not exist: " + lhs_type.Name() + " || " +
                  rhs_type.Name());
        }
        const LogicalType text_type{TypeId::TEXT};
        lhs = EnsureCast(std::move(lhs), text_type);
        rhs = EnsureCast(std::move(rhs), text_type);
        return std::make_unique<BoundBinaryExpr>(
            BinaryOp::CONCAT, text_type, std::move(lhs), std::move(rhs));
      }

      if (bin.op == ast::BinaryOp::LIKE || bin.op == ast::BinaryOp::ILIKE) {
        const bool lhs_ok =
            lhs_type.id == TypeId::TEXT || lhs_type.id == TypeId::SQL_NULL;
        const bool rhs_ok =
            rhs_type.id == TypeId::TEXT || rhs_type.id == TypeId::SQL_NULL;
        if (!lhs_ok || !rhs_ok) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "operator does not exist: " + lhs_type.Name() + " " +
                  BinaryOpSymbol(bin.op) + " " + rhs_type.Name());
        }
        const LogicalType text_type{TypeId::TEXT};
        lhs = EnsureCast(std::move(lhs), text_type);
        rhs = EnsureCast(std::move(rhs), text_type);
        return std::make_unique<BoundBinaryExpr>(
            TranslateBinaryOp(bin.op), LogicalType{TypeId::BOOLEAN},
            std::move(lhs), std::move(rhs));
      }

      // Temporal DATE arithmetic:
      //   DATE + INT4 -> DATE, INT4 + DATE -> DATE,
      //   DATE - INT4 -> DATE, DATE - DATE -> INT4.
      if (lhs_type.id == TypeId::DATE || rhs_type.id == TypeId::DATE) {
        if (bin.op == ast::BinaryOp::SUB) {
          if (lhs_type.id == TypeId::DATE && IsStringLiteral(*bin.right)) {
            rhs = EnsureCast(std::move(rhs), LogicalType{TypeId::DATE});
          } else if (rhs_type.id == TypeId::DATE &&
                     IsStringLiteral(*bin.left)) {
            lhs = EnsureCast(std::move(lhs), LogicalType{TypeId::DATE});
          }
        }

        const LogicalType l_cur = lhs->return_type;
        const LogicalType r_cur = rhs->return_type;
        if (bin.op == ast::BinaryOp::ADD) {
          if (l_cur.id == TypeId::DATE &&
              (r_cur.id == TypeId::INT4 || r_cur.id == TypeId::SQL_NULL)) {
            rhs = EnsureCast(std::move(rhs), LogicalType{TypeId::INT4});
            return std::make_unique<BoundBinaryExpr>(
                BinaryOp::ADD, LogicalType{TypeId::DATE}, std::move(lhs),
                std::move(rhs));
          }
          if ((l_cur.id == TypeId::INT4 || l_cur.id == TypeId::SQL_NULL) &&
              r_cur.id == TypeId::DATE) {
            lhs = EnsureCast(std::move(lhs), LogicalType{TypeId::INT4});
            return std::make_unique<BoundBinaryExpr>(
                BinaryOp::ADD, LogicalType{TypeId::DATE}, std::move(lhs),
                std::move(rhs));
          }
        } else if (bin.op == ast::BinaryOp::SUB) {
          if (l_cur.id == TypeId::DATE && r_cur.id == TypeId::INT4) {
            return std::make_unique<BoundBinaryExpr>(
                BinaryOp::SUB, LogicalType{TypeId::DATE}, std::move(lhs),
                std::move(rhs));
          }
          if ((l_cur.id == TypeId::DATE || l_cur.id == TypeId::SQL_NULL) &&
              r_cur.id == TypeId::DATE) {
            lhs = EnsureCast(std::move(lhs), LogicalType{TypeId::DATE});
            return std::make_unique<BoundBinaryExpr>(
                BinaryOp::SUB, LogicalType{TypeId::INT4}, std::move(lhs),
                std::move(rhs));
          }
          if (l_cur.id == TypeId::DATE && r_cur.id == TypeId::SQL_NULL) {
            rhs = EnsureCast(std::move(rhs), LogicalType{TypeId::INT4});
            return std::make_unique<BoundBinaryExpr>(
                BinaryOp::SUB, LogicalType{TypeId::DATE}, std::move(lhs),
                std::move(rhs));
          }
        }

        return Status::Error(
            SqlState::UNDEFINED_FUNCTION,
            "operator does not exist: " + l_cur.Name() + " " +
                BinaryOpSymbol(bin.op) + " " + r_cur.Name());
      }

      // Arithmetic binary operators (`+`, `-`, `*`, `/`, `%`):
      // Both operands must be numeric or untyped NULL (`SQL_NULL`), promoted
      // along the widening lattice `INT4 -> INT8 -> NUMERIC -> FLOAT8`.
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

      // Exact fixed-point NUMERIC `*` and `/` rules:
      //   - Promote non-NUMERIC operands (INT4 -> NUMERIC(10,0),
      //     INT8 -> NUMERIC(19,0), SQL_NULL -> peer NUMERIC) without
      //     discarding input scales before multiplication/division.
      //   - `*`: NUMERIC(min(38, p1 + p2), min(38, s1 + s2))
      //   - `/`: out_s = max(6, max(s1, s2)),
      //          out_p = min(38, (p1 - s1) + s2 + out_s)
      if (common.id == TypeId::NUMERIC &&
          (bin.op == ast::BinaryOp::MUL || bin.op == ast::BinaryOp::DIV)) {
        auto to_numeric_operand = [](std::unique_ptr<BoundExpr> operand,
                                     LogicalType fallback) {
          const LogicalType t = operand->return_type;
          if (t.id == TypeId::NUMERIC) {
            if (t.precision == 0 && t.scale == 0) {
              return EnsureCast(std::move(operand), LogicalType::Numeric());
            }
            return operand;
          }
          if (t.id == TypeId::INT4) {
            return EnsureCast(std::move(operand), LogicalType::Numeric(10, 0));
          }
          if (t.id == TypeId::INT8) {
            return EnsureCast(std::move(operand), LogicalType::Numeric(19, 0));
          }
          return EnsureCast(std::move(operand), fallback);
        };

        const LogicalType peer_num =
            (lhs_type.id == TypeId::NUMERIC)
                ? ((lhs_type.precision == 0) ? LogicalType::Numeric() : lhs_type)
                : ((rhs_type.id == TypeId::NUMERIC)
                       ? ((rhs_type.precision == 0) ? LogicalType::Numeric()
                                                    : rhs_type)
                       : LogicalType::Numeric());

        lhs = to_numeric_operand(std::move(lhs), peer_num);
        rhs = to_numeric_operand(std::move(rhs), peer_num);

        const auto [p1, s1] =
            EffectiveNumericPrecisionScale(lhs->return_type);
        const auto [p2, s2] =
            EffectiveNumericPrecisionScale(rhs->return_type);

        LogicalType out_type;
        if (bin.op == ast::BinaryOp::MUL) {
          const uint8_t out_p = static_cast<uint8_t>(std::min<int>(
              LogicalType::kMaxNumericPrecision,
              static_cast<int>(p1) + static_cast<int>(p2)));
          const uint8_t out_s = static_cast<uint8_t>(std::min<int>(
              LogicalType::kMaxNumericPrecision,
              static_cast<int>(s1) + static_cast<int>(s2)));
          out_type = LogicalType::Numeric(out_p, out_s);
        } else {
          const uint8_t out_s =
              std::max<uint8_t>(LogicalType::kDefaultNumericScale,
                                std::max(s1, s2));
          const int int_digits = static_cast<int>(p1 - s1) + static_cast<int>(s2);
          const uint8_t out_p = static_cast<uint8_t>(std::min<int>(
              LogicalType::kMaxNumericPrecision,
              int_digits + static_cast<int>(out_s)));
          out_type = LogicalType::Numeric(out_p, out_s);
        }

        return std::make_unique<BoundBinaryExpr>(
            TranslateBinaryOp(bin.op), out_type, std::move(lhs),
            std::move(rhs));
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

    case ast::ExprKind::CASE: {
      const auto& cs = static_cast<const ast::CaseExpr&>(expr);

      std::unique_ptr<BoundExpr> simple_arg;
      if (cs.arg != nullptr) {
        auto arg_res = BindExpr(*cs.arg, ctx);
        if (!arg_res.ok()) {
          return arg_res.status();
        }
        simple_arg = std::move(arg_res.value());
      }

      std::vector<std::unique_ptr<BoundExpr>> conds;
      std::vector<std::unique_ptr<BoundExpr>> branches;
      std::vector<const ast::Expr*> branch_asts;
      conds.reserve(cs.whens.size());
      branches.reserve(cs.whens.size() + (cs.else_expr ? 1u : 0u));
      branch_asts.reserve(cs.whens.size() + (cs.else_expr ? 1u : 0u));

      for (const ast::CaseWhen& w : cs.whens) {
        if (simple_arg != nullptr) {
          // Desugar simple `CASE x WHEN v_i THEN ...` into searched
          // `CASE WHEN x = v_i THEN ...`, applying standard PG `=` promotion.
          auto val_res = BindExpr(*w.cond, ctx);
          if (!val_res.ok()) {
            return val_res.status();
          }
          auto cmp_res = BindComparisonPair(
              BinaryOp::EQ, "=", simple_arg->Clone(), std::move(val_res.value()),
              cs.arg.get(), w.cond.get());
          if (!cmp_res.ok()) {
            return cmp_res.status();
          }
          conds.push_back(std::move(cmp_res.value()));
        } else {
          auto cond_res = BindExpr(*w.cond, ctx);
          if (!cond_res.ok()) {
            return cond_res.status();
          }
          std::unique_ptr<BoundExpr> cond = std::move(cond_res.value());
          if (cond->return_type.id != TypeId::BOOLEAN &&
              cond->return_type.id != TypeId::SQL_NULL) {
            return Status::Error(
                SqlState::UNDEFINED_FUNCTION,
                "argument of CASE/WHEN must be type BOOLEAN, not type " +
                    cond->return_type.Name());
          }
          if (cond->return_type.id == TypeId::SQL_NULL) {
            cond = EnsureCast(std::move(cond), LogicalType{TypeId::BOOLEAN});
          }
          conds.push_back(std::move(cond));
        }

        auto res_bound = BindExpr(*w.result, ctx);
        if (!res_bound.ok()) {
          return res_bound.status();
        }
        branches.push_back(std::move(res_bound.value()));
        branch_asts.push_back(w.result.get());
      }

      if (cs.else_expr != nullptr) {
        auto else_bound = BindExpr(*cs.else_expr, ctx);
        if (!else_bound.ok()) {
          return else_bound.status();
        }
        branches.push_back(std::move(else_bound.value()));
        branch_asts.push_back(cs.else_expr.get());
      }

      auto common_res =
          ResolveCommonBranchType(&branches, branch_asts, "CASE");
      if (!common_res.ok()) {
        return common_res.status();
      }
      const LogicalType common = common_res.value();

      std::vector<BoundCaseWhen> bound_whens;
      bound_whens.reserve(cs.whens.size());
      for (size_t i = 0; i < cs.whens.size(); ++i) {
        bound_whens.push_back(BoundCaseWhen{
            std::move(conds[i]),
            std::move(branches[i]),
        });
      }

      std::unique_ptr<BoundExpr> bound_else;
      if (cs.else_expr != nullptr) {
        bound_else = std::move(branches.back());
      }

      return std::make_unique<BoundCaseExpr>(common, std::move(bound_whens),
                                             std::move(bound_else));
    }

    case ast::ExprKind::COALESCE: {
      const auto& co = static_cast<const ast::CoalesceExpr&>(expr);
      if (co.args.empty()) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "COALESCE requires at least one argument");
      }

      std::vector<std::unique_ptr<BoundExpr>> bound_args;
      std::vector<const ast::Expr*> arg_asts;
      bound_args.reserve(co.args.size());
      arg_asts.reserve(co.args.size());

      for (const auto& ast_arg : co.args) {
        auto arg_res = BindExpr(*ast_arg, ctx);
        if (!arg_res.ok()) {
          return arg_res.status();
        }
        bound_args.push_back(std::move(arg_res.value()));
        arg_asts.push_back(ast_arg.get());
      }

      auto common_res =
          ResolveCommonBranchType(&bound_args, arg_asts, "COALESCE");
      if (!common_res.ok()) {
        return common_res.status();
      }

      return std::make_unique<BoundCoalesceExpr>(common_res.value(),
                                                 std::move(bound_args));
    }

    case ast::ExprKind::FUNC_CALL: {
      const auto& fc = static_cast<const ast::FuncCallExpr&>(expr);

      if (fc.func_name == "nullif") {
        if (fc.args.size() != 2) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "function nullif requires exactly 2 arguments");
        }

        auto a_res = BindExpr(*fc.args[0], ctx);
        if (!a_res.ok()) {
          return a_res.status();
        }
        auto b_res = BindExpr(*fc.args[1], ctx);
        if (!b_res.ok()) {
          return b_res.status();
        }

        std::unique_ptr<BoundExpr> a_expr = std::move(a_res.value());
        std::unique_ptr<BoundExpr> b_expr = std::move(b_res.value());

        // Resolve NULLIF(a, b) result type: normally `a`'s type, except when
        // `a` is untyped NULL or a bare string literal paired with a concrete
        // non-TEXT peer `b`.
        LogicalType result_type = a_expr->return_type;
        if (result_type.id == TypeId::SQL_NULL &&
            b_expr->return_type.id != TypeId::SQL_NULL) {
          result_type = b_expr->return_type;
        } else if (b_expr->return_type.id != TypeId::TEXT &&
                   b_expr->return_type.id != TypeId::SQL_NULL &&
                   IsStringLiteral(*fc.args[0])) {
          result_type = b_expr->return_type;
          a_expr = EnsureCast(std::move(a_expr), result_type);
        }

        auto cmp_res = BindComparisonPair(
            BinaryOp::EQ, "=", a_expr->Clone(), std::move(b_expr),
            fc.args[0].get(), fc.args[1].get());
        if (!cmp_res.ok()) {
          return cmp_res.status();
        }

        a_expr = EnsureCast(std::move(a_expr), result_type);

        // Desugar NULLIF(a, b) cleanly to `CASE WHEN a = b THEN NULL ELSE a END`.
        std::vector<BoundCaseWhen> whens;
        whens.push_back(BoundCaseWhen{
            std::move(cmp_res.value()),
            std::make_unique<BoundConstantExpr>(Value::Null(result_type)),
        });
        return std::make_unique<BoundCaseExpr>(
            result_type, std::move(whens), std::move(a_expr));
      }

      if (fc.args.size() != 1) {
        return Status::Error(
            SqlState::UNDEFINED_FUNCTION,
            "function " + fc.func_name + " expects 1 argument, got " +
                std::to_string(fc.args.size()));
      }

      auto arg_res = BindExpr(*fc.args[0], ctx);
      if (!arg_res.ok()) {
        return arg_res.status();
      }
      std::unique_ptr<BoundExpr> arg = std::move(arg_res.value());
      const LogicalType arg_type = arg->return_type;

      if (fc.func_name == "abs") {
        if (!arg_type.IsNumeric() && arg_type.id != TypeId::SQL_NULL) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "function abs(" + arg_type.Name() + ") does not exist");
        }
        std::vector<std::unique_ptr<BoundExpr>> args;
        args.push_back(std::move(arg));
        return std::make_unique<BoundScalarFuncExpr>(
            ScalarFuncKind::ABS, arg_type, std::move(args));
      }

      if (fc.func_name == "lower" || fc.func_name == "upper") {
        if (arg_type.id != TypeId::TEXT && arg_type.id != TypeId::SQL_NULL) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "function " + fc.func_name + "(" + arg_type.Name() +
                  ") does not exist");
        }
        arg = EnsureCast(std::move(arg), LogicalType{TypeId::TEXT});
        const ScalarFuncKind kind = (fc.func_name == "lower")
                                        ? ScalarFuncKind::LOWER
                                        : ScalarFuncKind::UPPER;
        std::vector<std::unique_ptr<BoundExpr>> args;
        args.push_back(std::move(arg));
        return std::make_unique<BoundScalarFuncExpr>(
            kind, LogicalType{TypeId::TEXT}, std::move(args));
      }

      if (fc.func_name == "length" || fc.func_name == "char_length" ||
          fc.func_name == "character_length") {
        if (arg_type.id != TypeId::TEXT && arg_type.id != TypeId::SQL_NULL) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "function " + fc.func_name + "(" + arg_type.Name() +
                  ") does not exist");
        }
        arg = EnsureCast(std::move(arg), LogicalType{TypeId::TEXT});
        std::vector<std::unique_ptr<BoundExpr>> args;
        args.push_back(std::move(arg));
        return std::make_unique<BoundScalarFuncExpr>(
            ScalarFuncKind::LENGTH, LogicalType{TypeId::INT4}, std::move(args));
      }

      return Status::Error(
          SqlState::UNDEFINED_FUNCTION,
          "function " + fc.func_name + "() does not exist");
    }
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
