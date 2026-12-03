// =============================================================================
// binder/bind_expr.cpp — Scalar Expression Binding & PostgreSQL Type Coercion
// =============================================================================
//
// Implements recursive binding and PostgreSQL-compatible type coercion for all
// scalar `ast::Expr` variants:
//   - Constants (`LITERAL`) and positional parameters (`PARAM`, `$1..$n`)
//   - Qualified/unqualified column resolution with outer-scope correlation
//     capture (`BoundOuterColRefExpr`)
//   - Unary/binary operators, boolean connectives, and `IS [NOT] NULL` tests
//   - Explicit type casts (`::type`, including constant `::regclass`/`::regtype`
//     OID resolution) and DML assignment coercions (`CoerceForAssignment`)
//   - Multi-branch `CASE` / `COALESCE` common supertype unification
//   - Subqueries (`EXISTS`, `IN`, scalar `(SELECT ...)`, `ARRAY(SELECT ...)`)
//
// Function calls (`FUNC_CALL`) are delegated to `BindFuncCall` in
// `src/binder/bind_functions.cpp`.
// =============================================================================

#include "binder/binder_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "catalog/pg_catalog_virtual.hpp"
#include "function/function_registry.hpp"

namespace rocksql::binder_detail {
namespace {

// -----------------------------------------------------------------------------
// Regclass & Outer-Reference Lifting Helpers
// -----------------------------------------------------------------------------

// Resolves a constant string literal in `'...'::regclass` to a PostgreSQL OID:
//   - Numeric text (`'16385'`) parses directly as `INT8`.
//   - Optional `schema.` prefix + relation name (table, secondary index, or
//     `<tbl>_pkey`) resolves against `Catalog`.
Result<int64_t> ResolveRegclassLiteral(std::string_view raw,
                                       const Catalog* catalog) {
  std::string_view trimmed = raw;
  while (!trimmed.empty() &&
         (trimmed.front() == ' ' || trimmed.front() == '\t')) {
    trimmed.remove_prefix(1);
  }
  while (!trimmed.empty() &&
         (trimmed.back() == ' ' || trimmed.back() == '\t')) {
    trimmed.remove_suffix(1);
  }

  auto numeric_res = Value::ParseFromText(LogicalType{TypeId::INT8}, trimmed);
  if (numeric_res.ok()) {
    return numeric_res.value().GetInt8();
  }

  if (catalog == nullptr) {
    return Status::Error(SqlState::UNDEFINED_TABLE,
                         "relation \"" + std::string(raw) + "\" does not exist");
  }

  // Split optional `schema.` qualifier outside double quotes, trim whitespace,
  // unescape PostgreSQL `""` -> `"` inside quoted identifiers, and fold
  // unquoted ASCII identifiers to lowercase.
  auto trim_ws = [](std::string_view sv) {
    while (!sv.empty() &&
           (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\n' ||
            sv.front() == '\r')) {
      sv.remove_prefix(1);
    }
    while (!sv.empty() &&
           (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\n' ||
            sv.back() == '\r')) {
      sv.remove_suffix(1);
    }
    return sv;
  };

  auto parse_ident = [](std::string_view s) -> std::string {
    if (s.size() >= 2 && s.front() == '"' && s.back() == '"') {
      s.remove_prefix(1);
      s.remove_suffix(1);
      std::string out;
      out.reserve(s.size());
      for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '"' && i + 1 < s.size() && s[i + 1] == '"') {
          out.push_back('"');
          ++i;
        } else {
          out.push_back(s[i]);
        }
      }
      return out;
    }
    std::string out;
    out.reserve(s.size());
    for (char ch : s) {
      out.push_back((ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch - 'A' + 'a')
                                             : ch);
    }
    return out;
  };

  std::string schema;
  std::string rel;
  bool in_quotes = false;
  size_t dot_pos = std::string_view::npos;
  for (size_t i = 0; i < trimmed.size(); ++i) {
    if (trimmed[i] == '"') {
      if (in_quotes && i + 1 < trimmed.size() && trimmed[i + 1] == '"') {
        ++i;
      } else {
        in_quotes = !in_quotes;
      }
    } else if (trimmed[i] == '.' && !in_quotes) {
      if (dot_pos != std::string_view::npos) {
        return Status::Error(
            SqlState::UNDEFINED_TABLE,
            "relation \"" + std::string(raw) + "\" does not exist");
      }
      dot_pos = i;
    }
  }
  if (dot_pos != std::string_view::npos) {
    schema = parse_ident(trim_ws(trimmed.substr(0, dot_pos)));
    rel = parse_ident(trim_ws(trimmed.substr(dot_pos + 1)));
  } else {
    rel = parse_ident(trimmed);
  }

  // Resolve tables, views, sequences, secondary indexes, and explicit PK
  // names honoring `ScopedSearchPath` when `schema` is empty.
  if (auto rel_res = catalog->ResolveRelation(schema, rel); rel_res.ok()) {
    const ResolvedRelation& resolved = rel_res.value();
    if (resolved.kind == ResolvedRelationKind::TABLE &&
        resolved.table != nullptr) {
      return PgTableOid(resolved.table->table_id);
    }
    if (resolved.kind == ResolvedRelationKind::VIEW &&
        resolved.view != nullptr) {
      return PgViewOid(resolved.view->view_id);
    }
    if (resolved.kind == ResolvedRelationKind::SEQUENCE &&
        resolved.sequence.has_value()) {
      return PgSequenceOid(resolved.sequence->seq_id);
    }
  } else if (rel_res.status().sql_state() == SqlState::INVALID_SCHEMA_NAME) {
    return rel_res.status();
  }

  if (auto idx = catalog->ResolveIndex(schema, rel); idx.ok()) {
    return PgIndexOid(idx.value().index_id);
  }

  // Match explicit primary-key constraint/index names across `schema` (or in
  // `search_path` priority order when `schema` is empty).
  std::vector<std::string> pk_schemas;
  if (!schema.empty()) {
    pk_schemas.push_back(schema);
  } else {
    pk_schemas = catalog->ResolveEffectiveSearchPath(
        /*prepend_implicit_pg_catalog=*/false);
  }
  const auto all_tables = catalog->ListTables();
  for (const std::string& sch : pk_schemas) {
    if (sch == Catalog::kPgCatalogSchema) {
      continue;
    }
    for (const auto& tbl : all_tables) {
      if (tbl != nullptr && tbl->schema_name == sch &&
          HasExplicitPrimaryKey(*tbl) && tbl->EffectivePkName() == rel) {
        return PgPkIndexOid(tbl->table_id);
      }
    }
  }

  return Status::Error(SqlState::UNDEFINED_TABLE,
                       "relation \"" + std::string(raw) + "\" does not exist");
}

// Rewrites an unqualified outer `OutputColumnBinding::expr` (a direct
// `BoundColumnRefExpr`, or a `CAST`/`COALESCE` produced by `JOIN ... USING`)
// into `BoundOuterColRefExpr` at correlation depth `outer_depth`.
std::unique_ptr<BoundExpr> LiftExprForOuterDepth(const BoundExpr& expr,
                                                 uint32_t outer_depth) {
  std::unique_ptr<BoundExpr> copy = expr.Clone();
  TransformBoundExpr(copy, [outer_depth](std::unique_ptr<BoundExpr>& slot) {
    if (slot->kind == BoundExprKind::COLUMN_REF) {
      const auto& ref = static_cast<const BoundColumnRefExpr&>(*slot);
      slot = std::make_unique<BoundOuterColRefExpr>(
          outer_depth, ref.binding, ref.return_type, ref.col_name);
      return VisitControl::SKIP_CHILDREN;
    }
    return VisitControl::CONTINUE;
  });
  return copy;
}

// -----------------------------------------------------------------------------
// Operator Metadata & Cast Compatibility Tables
// -----------------------------------------------------------------------------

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
    case ast::BinaryOp::REGEX_MATCH:
      return BinaryOp::REGEX_MATCH;
    case ast::BinaryOp::REGEX_NOT_MATCH:
      return BinaryOp::REGEX_NOT_MATCH;
    case ast::BinaryOp::REGEX_IMATCH:
      return BinaryOp::REGEX_IMATCH;
    case ast::BinaryOp::REGEX_NOT_IMATCH:
      return BinaryOp::REGEX_NOT_IMATCH;
    case ast::BinaryOp::IS_DISTINCT_FROM:
      return BinaryOp::IS_DISTINCT_FROM;
    case ast::BinaryOp::IS_NOT_DISTINCT_FROM:
      return BinaryOp::IS_NOT_DISTINCT_FROM;
    case ast::BinaryOp::JSON_GET:
      return BinaryOp::JSON_GET;
    case ast::BinaryOp::JSON_GET_TEXT:
      return BinaryOp::JSON_GET_TEXT;
    case ast::BinaryOp::JSON_PATH:
      return BinaryOp::JSON_PATH;
    case ast::BinaryOp::JSON_PATH_TEXT:
      return BinaryOp::JSON_PATH_TEXT;
    case ast::BinaryOp::JSON_CONTAINS:
      return BinaryOp::JSON_CONTAINS;
    case ast::BinaryOp::JSON_CONTAINED_BY:
      return BinaryOp::JSON_CONTAINED_BY;
    case ast::BinaryOp::JSON_EXISTS:
      return BinaryOp::JSON_EXISTS;
    case ast::BinaryOp::JSON_EXISTS_ANY:
      return BinaryOp::JSON_EXISTS_ANY;
    case ast::BinaryOp::JSON_EXISTS_ALL:
      return BinaryOp::JSON_EXISTS_ALL;
    case ast::BinaryOp::JSON_DELETE_PATH:
      return BinaryOp::JSON_DELETE_PATH;
  }
  return BinaryOp::EQ;
}

bool IsJsonbDedicatedOp(ast::BinaryOp op) noexcept {
  switch (op) {
    case ast::BinaryOp::JSON_GET:
    case ast::BinaryOp::JSON_GET_TEXT:
    case ast::BinaryOp::JSON_PATH:
    case ast::BinaryOp::JSON_PATH_TEXT:
    case ast::BinaryOp::JSON_CONTAINS:
    case ast::BinaryOp::JSON_CONTAINED_BY:
    case ast::BinaryOp::JSON_EXISTS:
    case ast::BinaryOp::JSON_EXISTS_ANY:
    case ast::BinaryOp::JSON_EXISTS_ALL:
    case ast::BinaryOp::JSON_DELETE_PATH:
      return true;
    default:
      return false;
  }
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
    case ast::BinaryOp::REGEX_MATCH:
    case ast::BinaryOp::REGEX_NOT_MATCH:
    case ast::BinaryOp::REGEX_IMATCH:
    case ast::BinaryOp::REGEX_NOT_IMATCH:
    case ast::BinaryOp::JSON_GET:
    case ast::BinaryOp::JSON_GET_TEXT:
    case ast::BinaryOp::JSON_PATH:
    case ast::BinaryOp::JSON_PATH_TEXT:
    case ast::BinaryOp::JSON_CONTAINS:
    case ast::BinaryOp::JSON_CONTAINED_BY:
    case ast::BinaryOp::JSON_EXISTS:
    case ast::BinaryOp::JSON_EXISTS_ANY:
    case ast::BinaryOp::JSON_EXISTS_ALL:
    case ast::BinaryOp::JSON_DELETE_PATH:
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
    case ast::BinaryOp::REGEX_MATCH:
      return "~";
    case ast::BinaryOp::REGEX_NOT_MATCH:
      return "!~";
    case ast::BinaryOp::REGEX_IMATCH:
      return "~*";
    case ast::BinaryOp::REGEX_NOT_IMATCH:
      return "!~*";
    case ast::BinaryOp::IS_DISTINCT_FROM:
      return "IS DISTINCT FROM";
    case ast::BinaryOp::IS_NOT_DISTINCT_FROM:
      return "IS NOT DISTINCT FROM";
    case ast::BinaryOp::JSON_GET:
      return "->";
    case ast::BinaryOp::JSON_GET_TEXT:
      return "->>";
    case ast::BinaryOp::JSON_PATH:
      return "#>";
    case ast::BinaryOp::JSON_PATH_TEXT:
      return "#>>";
    case ast::BinaryOp::JSON_CONTAINS:
      return "@>";
    case ast::BinaryOp::JSON_CONTAINED_BY:
      return "<@";
    case ast::BinaryOp::JSON_EXISTS:
      return "?";
    case ast::BinaryOp::JSON_EXISTS_ANY:
      return "?|";
    case ast::BinaryOp::JSON_EXISTS_ALL:
      return "?&";
    case ast::BinaryOp::JSON_DELETE_PATH:
      return "#-";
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

// -----------------------------------------------------------------------------
// Specialized AST Expression Binders
// -----------------------------------------------------------------------------

Result<std::unique_ptr<BoundExpr>> BindParamExpr(const ast::ParamExpr& param,
                                                 const BindContext& ctx,
                                                 LogicalType expected_type) {
  if (ctx.params == nullptr) {
    return Status::Error(
        SqlState::INDETERMINATE_DATATYPE,
        "there is no parameter $" + std::to_string(param.param_idx));
  }
  Status st = ctx.params->EnsureSlot(param.param_idx);
  if (!st.ok()) {
    return st;
  }
  if (expected_type.id != TypeId::SQL_NULL &&
      expected_type.id != TypeId::INVALID) {
    ctx.params->InferOrWiden(param.param_idx, expected_type,
                             /*allow_widen=*/false);
  }
  return std::make_unique<BoundParamExpr>(
      param.param_idx, ctx.params->CurrentType(param.param_idx));
}

Result<std::unique_ptr<BoundExpr>> BindUnaryOpExpr(
    const ast::UnaryOpExpr& unary, const BindContext& ctx,
    LogicalType expected_type) {
  const LogicalType arg_expected =
      (expected_type.IsNumeric() || expected_type.id == TypeId::INTERVAL)
          ? expected_type
          : LogicalType{TypeId::SQL_NULL};
  auto bound_arg = BindExpr(*unary.arg, ctx, arg_expected);
  if (!bound_arg.ok()) {
    return bound_arg.status();
  }

  const LogicalType arg_type = bound_arg.value()->return_type;
  if (!arg_type.IsNumeric() && arg_type.id != TypeId::INTERVAL &&
      arg_type.id != TypeId::SQL_NULL) {
    const std::string op_sym = unary.op == ast::UnaryOp::PLUS ? "+" : "-";
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "operator does not exist: " + op_sym + " " + arg_type.Name());
  }

  const UnaryOp bound_op =
      (unary.op == ast::UnaryOp::PLUS) ? UnaryOp::PLUS : UnaryOp::MINUS;
  return std::make_unique<BoundUnaryExpr>(bound_op, arg_type,
                                          std::move(bound_arg.value()));
}

// Binds TEXT-requiring binary operators (`||` concatenation returning `TEXT`,
// and `LIKE` / `ILIKE` / POSIX regex operators returning `BOOLEAN`).
Result<std::unique_ptr<BoundExpr>> BindTextBinaryOp(
    ast::BinaryOp op, LogicalType result_type, std::unique_ptr<BoundExpr> lhs,
    std::unique_ptr<BoundExpr> rhs, ParamBindState* params) {
  const LogicalType text_type{TypeId::TEXT};
  if (lhs->return_type.id == TypeId::SQL_NULL) {
    PropagateParamType(lhs.get(), text_type, params, /*allow_widen=*/false);
  }
  if (rhs->return_type.id == TypeId::SQL_NULL) {
    PropagateParamType(rhs.get(), text_type, params, /*allow_widen=*/false);
  }

  const LogicalType lhs_type = lhs->return_type;
  const LogicalType rhs_type = rhs->return_type;
  const bool lhs_ok =
      lhs_type.id == TypeId::TEXT || lhs_type.id == TypeId::SQL_NULL;
  const bool rhs_ok =
      rhs_type.id == TypeId::TEXT || rhs_type.id == TypeId::SQL_NULL;
  if (!lhs_ok || !rhs_ok) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "operator does not exist: " + lhs_type.Name() + " " +
            BinaryOpSymbol(op) + " " + rhs_type.Name());
  }

  lhs = EnsureCast(std::move(lhs), text_type);
  rhs = EnsureCast(std::move(rhs), text_type);
  return std::make_unique<BoundBinaryExpr>(TranslateBinaryOp(op), result_type,
                                           std::move(lhs), std::move(rhs));
}

// Binds PostgreSQL dedicated JSONB operators (`->`, `->>`, `#>`, `#>>`, `@>`,
// `<@`, `?`, `?|`, `?&`, `#-`).
Result<std::unique_ptr<BoundExpr>> BindJsonbBinaryOp(
    const ast::BinaryOpExpr& bin, std::unique_ptr<BoundExpr> lhs,
    std::unique_ptr<BoundExpr> rhs, ParamBindState* params) {
  const LogicalType jsonb_t{TypeId::JSONB};
  const LogicalType text_t{TypeId::TEXT};

  auto coerce_jsonb_side = [&](std::unique_ptr<BoundExpr>& side,
                               const ast::Expr& ast_side) -> Status {
    if (side->return_type.id == TypeId::SQL_NULL) {
      PropagateParamType(side.get(), jsonb_t, params, /*allow_widen=*/false);
    }
    if (side->return_type.id == TypeId::TEXT && IsStringLiteral(ast_side)) {
      side = EnsureCast(std::move(side), jsonb_t);
    }
    if (side->return_type.id != TypeId::JSONB &&
        side->return_type.id != TypeId::SQL_NULL) {
      return Status::Error(
          SqlState::UNDEFINED_FUNCTION,
          "operator does not exist: " + lhs->return_type.Name() + " " +
              BinaryOpSymbol(bin.op) + " " + rhs->return_type.Name());
    }
    side = EnsureCast(std::move(side), jsonb_t);
    return Status::Ok();
  };

  if (Status st = coerce_jsonb_side(lhs, *bin.left); !st.ok()) {
    return st;
  }

  switch (bin.op) {
    case ast::BinaryOp::JSON_GET:
    case ast::BinaryOp::JSON_GET_TEXT: {
      if (rhs->return_type.id == TypeId::SQL_NULL) {
        PropagateParamType(rhs.get(), text_t, params, /*allow_widen=*/false);
        rhs = EnsureCast(std::move(rhs), text_t);
      } else if (rhs->return_type.id == TypeId::INT8) {
        rhs = EnsureCast(std::move(rhs), LogicalType{TypeId::INT4});
      } else if (rhs->return_type.id != TypeId::TEXT &&
                 rhs->return_type.id != TypeId::INT4) {
        return Status::Error(
            SqlState::UNDEFINED_FUNCTION,
            "operator does not exist: JSONB " + BinaryOpSymbol(bin.op) + " " +
                rhs->return_type.Name());
      }
      const LogicalType res_t = (bin.op == ast::BinaryOp::JSON_GET)
                                    ? jsonb_t
                                    : text_t;
      return std::make_unique<BoundBinaryExpr>(
          TranslateBinaryOp(bin.op), res_t, std::move(lhs), std::move(rhs));
    }

    case ast::BinaryOp::JSON_CONTAINS:
    case ast::BinaryOp::JSON_CONTAINED_BY: {
      if (Status st = coerce_jsonb_side(rhs, *bin.right); !st.ok()) {
        return st;
      }
      return std::make_unique<BoundBinaryExpr>(
          TranslateBinaryOp(bin.op), LogicalType{TypeId::BOOLEAN},
          std::move(lhs), std::move(rhs));
    }

    case ast::BinaryOp::JSON_PATH:
    case ast::BinaryOp::JSON_PATH_TEXT:
    case ast::BinaryOp::JSON_EXISTS:
    case ast::BinaryOp::JSON_EXISTS_ANY:
    case ast::BinaryOp::JSON_EXISTS_ALL:
    case ast::BinaryOp::JSON_DELETE_PATH: {
      const bool takes_text_array = (bin.op != ast::BinaryOp::JSON_EXISTS);
      const LogicalType text_arr_t = LogicalType::Array(text_t);
      if (rhs->return_type.id == TypeId::SQL_NULL) {
        const LogicalType infer_t = takes_text_array ? text_arr_t : text_t;
        PropagateParamType(rhs.get(), infer_t, params, /*allow_widen=*/false);
      }

      if (takes_text_array && rhs->return_type.id == TypeId::ARRAY) {
        const LogicalType& elem = rhs->return_type.ArrayElemType();
        if (elem.id != TypeId::TEXT && elem.id != TypeId::SQL_NULL) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "operator does not exist: JSONB " + BinaryOpSymbol(bin.op) + " " +
                  rhs->return_type.Name());
        }
        rhs = EnsureCast(std::move(rhs), text_arr_t);
      } else if (rhs->return_type.id == TypeId::TEXT) {
        // Legacy `TEXT` PG array literal (`'{a,b}'`) or `JSON_EXISTS` key.
      } else if (rhs->return_type.id == TypeId::SQL_NULL) {
        rhs = EnsureCast(std::move(rhs),
                         takes_text_array ? text_arr_t : text_t);
      } else {
        return Status::Error(
            SqlState::UNDEFINED_FUNCTION,
            "operator does not exist: JSONB " + BinaryOpSymbol(bin.op) + " " +
                rhs->return_type.Name());
      }

      LogicalType res_t = LogicalType{TypeId::BOOLEAN};
      if (bin.op == ast::BinaryOp::JSON_PATH ||
          bin.op == ast::BinaryOp::JSON_DELETE_PATH) {
        res_t = jsonb_t;
      } else if (bin.op == ast::BinaryOp::JSON_PATH_TEXT) {
        res_t = text_t;
      }
      return std::make_unique<BoundBinaryExpr>(
          TranslateBinaryOp(bin.op), res_t, std::move(lhs), std::move(rhs));
    }

    default:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "BindJsonbBinaryOp called with non-JSONB operator");
  }
}

// Binds temporal arithmetic across `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, and
// `INTERVAL`:
//   - `DATE +/- INT4/INT8 -> DATE`, `INT4/INT8 + DATE -> DATE`, `DATE - DATE -> INT4`
//   - `DATE +/- INTERVAL -> TIMESTAMP`, `INTERVAL + DATE -> TIMESTAMP`
//   - `TIMESTAMP +/- INTERVAL -> TIMESTAMP`, `INTERVAL + TIMESTAMP -> TIMESTAMP`
//   - `TIMESTAMP - TIMESTAMP -> INTERVAL`
//   - `TIMESTAMPTZ +/- INTERVAL -> TIMESTAMPTZ`, `INTERVAL + TIMESTAMPTZ -> TIMESTAMPTZ`
//   - `TIMESTAMPTZ - TIMESTAMPTZ -> INTERVAL` (also widens `TIMESTAMP` peer)
//   - `INTERVAL +/- INTERVAL -> INTERVAL`
//   - `INTERVAL * numeric -> INTERVAL`, `numeric * INTERVAL -> INTERVAL`,
//     `INTERVAL / numeric -> INTERVAL`
Result<std::unique_ptr<BoundExpr>> BindTemporalBinaryOp(
    const ast::BinaryOpExpr& bin, std::unique_ptr<BoundExpr> lhs,
    std::unique_ptr<BoundExpr> rhs, ParamBindState* params) {
  auto is_temporal_point = [](TypeId t) noexcept {
    return t == TypeId::DATE || t == TypeId::TIMESTAMP ||
           t == TypeId::TIMESTAMPTZ;
  };

  // Coerce unambiguous bare string literals and `$param` peers.
  if (bin.op == ast::BinaryOp::ADD) {
    if (lhs->return_type.id == TypeId::DATE &&
        rhs->return_type.id == TypeId::SQL_NULL) {
      PropagateParamType(rhs.get(), LogicalType{TypeId::INT4}, params, false);
    } else if (rhs->return_type.id == TypeId::DATE &&
               lhs->return_type.id == TypeId::SQL_NULL) {
      PropagateParamType(lhs.get(), LogicalType{TypeId::INT4}, params, false);
    } else if ((lhs->return_type.id == TypeId::TIMESTAMP ||
                lhs->return_type.id == TypeId::TIMESTAMPTZ ||
                lhs->return_type.id == TypeId::INTERVAL) &&
               IsStringLiteral(*bin.right)) {
      rhs = EnsureCast(std::move(rhs), LogicalType{TypeId::INTERVAL});
    } else if ((rhs->return_type.id == TypeId::TIMESTAMP ||
                rhs->return_type.id == TypeId::TIMESTAMPTZ ||
                rhs->return_type.id == TypeId::INTERVAL) &&
               IsStringLiteral(*bin.left)) {
      lhs = EnsureCast(std::move(lhs), LogicalType{TypeId::INTERVAL});
    } else if ((lhs->return_type.id == TypeId::TIMESTAMP ||
                lhs->return_type.id == TypeId::TIMESTAMPTZ ||
                lhs->return_type.id == TypeId::INTERVAL) &&
               rhs->return_type.id == TypeId::SQL_NULL) {
      PropagateParamType(rhs.get(), LogicalType{TypeId::INTERVAL}, params,
                         false);
    } else if ((rhs->return_type.id == TypeId::TIMESTAMP ||
                rhs->return_type.id == TypeId::TIMESTAMPTZ ||
                rhs->return_type.id == TypeId::INTERVAL) &&
               lhs->return_type.id == TypeId::SQL_NULL) {
      PropagateParamType(lhs.get(), LogicalType{TypeId::INTERVAL}, params,
                         false);
    }
  } else if (bin.op == ast::BinaryOp::SUB) {
    if (lhs->return_type.id == TypeId::DATE && IsStringLiteral(*bin.right)) {
      rhs = EnsureCast(std::move(rhs), LogicalType{TypeId::DATE});
    } else if (rhs->return_type.id == TypeId::DATE &&
               IsStringLiteral(*bin.left)) {
      lhs = EnsureCast(std::move(lhs), LogicalType{TypeId::DATE});
    } else if ((lhs->return_type.id == TypeId::TIMESTAMP ||
                lhs->return_type.id == TypeId::TIMESTAMPTZ) &&
               IsStringLiteral(*bin.right)) {
      // Matches PostgreSQL `42725`: `timestamp - 'literal'` is ambiguous
      // between `timestamp - timestamp` and `timestamp - interval`.
      return Status::Errorf(
          SqlState::AMBIGUOUS_FUNCTION,
          "operator is not unique: {} - unknown (add an explicit type cast)",
          lhs->return_type.Name());
    } else if (lhs->return_type.id == TypeId::INTERVAL &&
               IsStringLiteral(*bin.right)) {
      rhs = EnsureCast(std::move(rhs), LogicalType{TypeId::INTERVAL});
    } else if (rhs->return_type.id == TypeId::INTERVAL &&
               IsStringLiteral(*bin.left)) {
      lhs = EnsureCast(std::move(lhs), LogicalType{TypeId::INTERVAL});
    } else if (lhs->return_type.id == TypeId::DATE &&
               rhs->return_type.id == TypeId::SQL_NULL) {
      PropagateParamType(rhs.get(), LogicalType{TypeId::INT4}, params, false);
    } else if (rhs->return_type.id == TypeId::DATE &&
               lhs->return_type.id == TypeId::SQL_NULL) {
      PropagateParamType(lhs.get(), LogicalType{TypeId::DATE}, params, false);
    } else if (lhs->return_type.id == TypeId::INTERVAL &&
               rhs->return_type.id == TypeId::SQL_NULL) {
      PropagateParamType(rhs.get(), LogicalType{TypeId::INTERVAL}, params,
                         false);
    } else if (rhs->return_type.id == TypeId::INTERVAL &&
               lhs->return_type.id == TypeId::SQL_NULL) {
      PropagateParamType(lhs.get(), LogicalType{TypeId::INTERVAL}, params,
                         false);
    }
  } else if (bin.op == ast::BinaryOp::MUL || bin.op == ast::BinaryOp::DIV) {
    if (lhs->return_type.id == TypeId::INTERVAL &&
        rhs->return_type.id == TypeId::SQL_NULL) {
      PropagateParamType(rhs.get(), LogicalType{TypeId::FLOAT8}, params, false);
    } else if (bin.op == ast::BinaryOp::MUL &&
               rhs->return_type.id == TypeId::INTERVAL &&
               lhs->return_type.id == TypeId::SQL_NULL) {
      PropagateParamType(lhs.get(), LogicalType{TypeId::FLOAT8}, params, false);
    }
  }

  const LogicalType l_cur = lhs->return_type;
  const LogicalType r_cur = rhs->return_type;

  // 1. INTERVAL +/- INTERVAL -> INTERVAL.
  if ((bin.op == ast::BinaryOp::ADD || bin.op == ast::BinaryOp::SUB) &&
      l_cur.id == TypeId::INTERVAL && r_cur.id == TypeId::INTERVAL) {
    return std::make_unique<BoundBinaryExpr>(
        TranslateBinaryOp(bin.op), LogicalType{TypeId::INTERVAL},
        std::move(lhs), std::move(rhs));
  }

  // 2. INTERVAL * numeric, numeric * INTERVAL, INTERVAL / numeric -> INTERVAL.
  if (bin.op == ast::BinaryOp::MUL) {
    if (l_cur.id == TypeId::INTERVAL &&
        (r_cur.IsNumeric() || r_cur.id == TypeId::SQL_NULL)) {
      rhs = EnsureCast(std::move(rhs), LogicalType{TypeId::FLOAT8});
      return std::make_unique<BoundBinaryExpr>(
          BinaryOp::MUL, LogicalType{TypeId::INTERVAL}, std::move(lhs),
          std::move(rhs));
    }
    if ((l_cur.IsNumeric() || l_cur.id == TypeId::SQL_NULL) &&
        r_cur.id == TypeId::INTERVAL) {
      lhs = EnsureCast(std::move(lhs), LogicalType{TypeId::FLOAT8});
      return std::make_unique<BoundBinaryExpr>(
          BinaryOp::MUL, LogicalType{TypeId::INTERVAL}, std::move(lhs),
          std::move(rhs));
    }
  }
  if (bin.op == ast::BinaryOp::DIV && l_cur.id == TypeId::INTERVAL &&
      (r_cur.IsNumeric() || r_cur.id == TypeId::SQL_NULL)) {
    rhs = EnsureCast(std::move(rhs), LogicalType{TypeId::FLOAT8});
    return std::make_unique<BoundBinaryExpr>(
        BinaryOp::DIV, LogicalType{TypeId::INTERVAL}, std::move(lhs),
        std::move(rhs));
  }

  // 3. Point +/- INTERVAL and INTERVAL + Point.
  if (bin.op == ast::BinaryOp::ADD) {
    if (l_cur.id == TypeId::DATE && r_cur.id == TypeId::INTERVAL) {
      lhs = EnsureCast(std::move(lhs), LogicalType{TypeId::TIMESTAMP});
      return std::make_unique<BoundBinaryExpr>(
          BinaryOp::ADD, LogicalType{TypeId::TIMESTAMP}, std::move(lhs),
          std::move(rhs));
    }
    if (l_cur.id == TypeId::INTERVAL && r_cur.id == TypeId::DATE) {
      rhs = EnsureCast(std::move(rhs), LogicalType{TypeId::TIMESTAMP});
      return std::make_unique<BoundBinaryExpr>(
          BinaryOp::ADD, LogicalType{TypeId::TIMESTAMP}, std::move(lhs),
          std::move(rhs));
    }
    if ((l_cur.id == TypeId::TIMESTAMP || l_cur.id == TypeId::TIMESTAMPTZ) &&
        r_cur.id == TypeId::INTERVAL) {
      return std::make_unique<BoundBinaryExpr>(
          BinaryOp::ADD, l_cur, std::move(lhs), std::move(rhs));
    }
    if (l_cur.id == TypeId::INTERVAL &&
        (r_cur.id == TypeId::TIMESTAMP || r_cur.id == TypeId::TIMESTAMPTZ)) {
      return std::make_unique<BoundBinaryExpr>(
          BinaryOp::ADD, r_cur, std::move(lhs), std::move(rhs));
    }
    // DATE + INT4/INT8 and INT4/INT8 + DATE.
    if (l_cur.id == TypeId::DATE &&
        (r_cur.id == TypeId::INT4 || r_cur.id == TypeId::INT8 ||
         r_cur.id == TypeId::SQL_NULL)) {
      rhs = EnsureCast(std::move(rhs), LogicalType{TypeId::INT4});
      return std::make_unique<BoundBinaryExpr>(
          BinaryOp::ADD, LogicalType{TypeId::DATE}, std::move(lhs),
          std::move(rhs));
    }
    if ((l_cur.id == TypeId::INT4 || l_cur.id == TypeId::INT8 ||
         l_cur.id == TypeId::SQL_NULL) &&
        r_cur.id == TypeId::DATE) {
      lhs = EnsureCast(std::move(lhs), LogicalType{TypeId::INT4});
      return std::make_unique<BoundBinaryExpr>(
          BinaryOp::ADD, LogicalType{TypeId::DATE}, std::move(lhs),
          std::move(rhs));
    }
  }

  if (bin.op == ast::BinaryOp::SUB) {
    // DATE - INT4/INT8 -> DATE.
    if (l_cur.id == TypeId::DATE &&
        (r_cur.id == TypeId::INT4 || r_cur.id == TypeId::INT8 ||
         r_cur.id == TypeId::SQL_NULL)) {
      rhs = EnsureCast(std::move(rhs), LogicalType{TypeId::INT4});
      return std::make_unique<BoundBinaryExpr>(
          BinaryOp::SUB, LogicalType{TypeId::DATE}, std::move(lhs),
          std::move(rhs));
    }
    // DATE - DATE -> INT4.
    if ((l_cur.id == TypeId::DATE || l_cur.id == TypeId::SQL_NULL) &&
        r_cur.id == TypeId::DATE) {
      lhs = EnsureCast(std::move(lhs), LogicalType{TypeId::DATE});
      return std::make_unique<BoundBinaryExpr>(
          BinaryOp::SUB, LogicalType{TypeId::INT4}, std::move(lhs),
          std::move(rhs));
    }
    // Point - INTERVAL -> TIMESTAMP / TIMESTAMPTZ.
    if (l_cur.id == TypeId::DATE && r_cur.id == TypeId::INTERVAL) {
      lhs = EnsureCast(std::move(lhs), LogicalType{TypeId::TIMESTAMP});
      return std::make_unique<BoundBinaryExpr>(
          BinaryOp::SUB, LogicalType{TypeId::TIMESTAMP}, std::move(lhs),
          std::move(rhs));
    }
    if ((l_cur.id == TypeId::TIMESTAMP || l_cur.id == TypeId::TIMESTAMPTZ) &&
        r_cur.id == TypeId::INTERVAL) {
      return std::make_unique<BoundBinaryExpr>(
          BinaryOp::SUB, l_cur, std::move(lhs), std::move(rhs));
    }
    // TIMESTAMP / TIMESTAMPTZ - TIMESTAMP / TIMESTAMPTZ -> INTERVAL.
    if (is_temporal_point(l_cur.id) && is_temporal_point(r_cur.id)) {
      const LogicalType common = CommonSuperType(l_cur, r_cur);
      if (common.id == TypeId::TIMESTAMP || common.id == TypeId::TIMESTAMPTZ) {
        lhs = EnsureCast(std::move(lhs), common);
        rhs = EnsureCast(std::move(rhs), common);
        return std::make_unique<BoundBinaryExpr>(
            BinaryOp::SUB, LogicalType{TypeId::INTERVAL}, std::move(lhs),
            std::move(rhs));
      }
    }
  }

  return Status::Error(
      SqlState::UNDEFINED_FUNCTION,
      "operator does not exist: " + l_cur.Name() + " " +
          BinaryOpSymbol(bin.op) + " " + r_cur.Name());
}

// Binds arithmetic binary operators (`+`, `-`, `*`, `/`, `%`), propagating
// peer numeric types into parameters and applying fixed-point NUMERIC rules.
Result<std::unique_ptr<BoundExpr>> BindNumericBinaryOp(
    ast::BinaryOp op, std::unique_ptr<BoundExpr> lhs,
    std::unique_ptr<BoundExpr> rhs, ParamBindState* params) {
  if (lhs->return_type.id == TypeId::SQL_NULL &&
      rhs->return_type.IsNumeric()) {
    PropagateParamType(lhs.get(), rhs->return_type, params,
                       /*allow_widen=*/false);
  } else if (rhs->return_type.id == TypeId::SQL_NULL &&
             lhs->return_type.IsNumeric()) {
    PropagateParamType(rhs.get(), lhs->return_type, params,
                       /*allow_widen=*/false);
  } else if (lhs->return_type.IsNumeric() && rhs->return_type.IsNumeric()) {
    const bool preserve_num_int_mul_div =
        (op == ast::BinaryOp::MUL || op == ast::BinaryOp::DIV) &&
        (lhs->return_type.id == TypeId::NUMERIC ||
         rhs->return_type.id == TypeId::NUMERIC);
    if (!preserve_num_int_mul_div) {
      const LogicalType l_orig = lhs->return_type;
      const LogicalType r_orig = rhs->return_type;
      PropagateParamType(lhs.get(), r_orig, params, /*allow_widen=*/true);
      PropagateParamType(rhs.get(), l_orig, params, /*allow_widen=*/true);
    }
  }

  const LogicalType lhs_type = lhs->return_type;
  const LogicalType rhs_type = rhs->return_type;
  const bool lhs_ok = lhs_type.IsNumeric() || lhs_type.id == TypeId::SQL_NULL;
  const bool rhs_ok = rhs_type.IsNumeric() || rhs_type.id == TypeId::SQL_NULL;
  if (!lhs_ok || !rhs_ok) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "operator does not exist: " + lhs_type.Name() + " " +
            BinaryOpSymbol(op) + " " + rhs_type.Name());
  }

  const LogicalType common = CommonSuperType(lhs_type, rhs_type);
  if (common.id == TypeId::INVALID) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "operator does not exist: " + lhs_type.Name() + " " +
            BinaryOpSymbol(op) + " " + rhs_type.Name());
  }

  // PostgreSQL defines `%` (modulo) only on integral and numeric types,
  // not IEEE-754 `double precision` (`FLOAT8`).
  if (op == ast::BinaryOp::MOD && common.id == TypeId::FLOAT8) {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "operator does not exist: FLOAT8 % FLOAT8");
  }

  // Exact fixed-point NUMERIC `*` and `/` rules:
  //   - Promote non-NUMERIC operands (INT4 -> NUMERIC(10,0),
  //     INT8 -> NUMERIC(19,0), SQL_NULL -> peer NUMERIC) without discarding
  //     input scales before multiplication/division.
  //   - `*`: NUMERIC(min(38, p1 + p2), min(38, s1 + s2))
  //   - `/`: out_s = max(6, max(s1, s2)),
  //          out_p = min(38, (p1 - s1) + s2 + out_s)
  if (common.id == TypeId::NUMERIC &&
      (op == ast::BinaryOp::MUL || op == ast::BinaryOp::DIV)) {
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

    const auto [p1, s1] = EffectiveNumericPrecisionScale(lhs->return_type);
    const auto [p2, s2] = EffectiveNumericPrecisionScale(rhs->return_type);

    LogicalType out_type;
    if (op == ast::BinaryOp::MUL) {
      const uint8_t out_p = static_cast<uint8_t>(std::min<int>(
          LogicalType::kMaxNumericPrecision,
          static_cast<int>(p1) + static_cast<int>(p2)));
      const uint8_t out_s = static_cast<uint8_t>(std::min<int>(
          LogicalType::kMaxNumericPrecision,
          static_cast<int>(s1) + static_cast<int>(s2)));
      out_type = LogicalType::Numeric(out_p, out_s);
    } else {
      const uint8_t out_s = std::max<uint8_t>(
          LogicalType::kDefaultNumericScale, std::max(s1, s2));
      const int int_digits = static_cast<int>(p1 - s1) + static_cast<int>(s2);
      const uint8_t out_p = static_cast<uint8_t>(std::min<int>(
          LogicalType::kMaxNumericPrecision,
          int_digits + static_cast<int>(out_s)));
      out_type = LogicalType::Numeric(out_p, out_s);
    }

    return std::make_unique<BoundBinaryExpr>(
        TranslateBinaryOp(op), out_type, std::move(lhs), std::move(rhs));
  }

  if (common.id != TypeId::SQL_NULL) {
    lhs = EnsureCast(std::move(lhs), common);
    rhs = EnsureCast(std::move(rhs), common);
  }

  return std::make_unique<BoundBinaryExpr>(
      TranslateBinaryOp(op), common, std::move(lhs), std::move(rhs));
}

// Returns non-null `ast::FuncCallExpr*` iff `e` is a syntactic `__row_expr`.
const ast::FuncCallExpr* AsSyntacticRowExpr(const ast::Expr* e) noexcept {
  if (e != nullptr && e->kind == ast::ExprKind::FUNC_CALL) {
    const auto& fc = static_cast<const ast::FuncCallExpr&>(*e);
    if (fc.func_name == "__row_expr") {
      return &fc;
    }
  }
  return nullptr;
}

Result<std::unique_ptr<BoundExpr>> BindBinaryOpExpr(
    const ast::BinaryOpExpr& bin, const BindContext& ctx);

// Desugars SQL-standard syntactic `ROW(a1, ...) <cmp> ROW(b1, ...)` into exact
// three-valued logic (`(1, NULL) = (1, NULL) -> NULL`,
// `(1, NULL) < (2, 0) -> TRUE`), matching PostgreSQL's `RowCompareExpr`.
Result<std::unique_ptr<BoundExpr>> BindSyntacticRowComparison(
    ast::BinaryOp op, const ast::FuncCallExpr& l_row,
    const ast::FuncCallExpr& r_row, const BindContext& ctx) {
  if (l_row.args.size() != r_row.args.size()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "unequal number of entries in row expression");
  }
  const size_t n = l_row.args.size();
  if (n == 0) {
    const bool res = (op == ast::BinaryOp::EQ || op == ast::BinaryOp::LE ||
                      op == ast::BinaryOp::GE);
    return std::make_unique<BoundConstantExpr>(Value::MakeBool(res));
  }

  auto bind_pair = [&](ast::BinaryOp pair_op, const ast::Expr& a,
                       const ast::Expr& b) -> Result<std::unique_ptr<BoundExpr>> {
    if (const auto* ar = AsSyntacticRowExpr(&a); ar != nullptr) {
      if (const auto* br = AsSyntacticRowExpr(&b); br != nullptr) {
        return BindSyntacticRowComparison(pair_op, *ar, *br, ctx);
      }
    }
    auto bl = BindExpr(a, ctx);
    if (!bl.ok()) return bl.status();
    auto br = BindExpr(b, ctx);
    if (!br.ok()) return br.status();
    return BindComparisonPair(TranslateBinaryOp(pair_op),
                              BinaryOpSymbol(pair_op), std::move(bl.value()),
                              std::move(br.value()), &a, &b, ctx.params);
  };

  if (op == ast::BinaryOp::EQ || op == ast::BinaryOp::NEQ) {
    std::vector<std::unique_ptr<BoundExpr>> terms;
    terms.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      auto t = bind_pair(op, *l_row.args[i], *r_row.args[i]);
      if (!t.ok()) return t.status();
      terms.push_back(std::move(t.value()));
    }
    if (terms.size() == 1) {
      return std::move(terms[0]);
    }
    return std::make_unique<BoundBoolExpr>(
        (op == ast::BinaryOp::EQ) ? BoolOp::AND : BoolOp::OR, std::move(terms));
  }

  // Ordering comparisons (`<`, `<=`, `>`, `>=`): fold right-to-left:
  //   `(a0 < b0) OR ((a0 = b0) AND ((a1 < b1) OR ...))`
  const ast::BinaryOp strict_op =
      (op == ast::BinaryOp::LT || op == ast::BinaryOp::LE) ? ast::BinaryOp::LT
                                                           : ast::BinaryOp::GT;
  auto acc_res = bind_pair(op, *l_row.args[n - 1], *r_row.args[n - 1]);
  if (!acc_res.ok()) return acc_res.status();
  std::unique_ptr<BoundExpr> acc = std::move(acc_res.value());

  for (size_t i = n - 1; i-- > 0;) {
    auto strict_cmp = bind_pair(strict_op, *l_row.args[i], *r_row.args[i]);
    if (!strict_cmp.ok()) return strict_cmp.status();
    auto eq_cmp = bind_pair(ast::BinaryOp::EQ, *l_row.args[i], *r_row.args[i]);
    if (!eq_cmp.ok()) return eq_cmp.status();

    std::vector<std::unique_ptr<BoundExpr>> and_args;
    and_args.reserve(2);
    and_args.push_back(std::move(eq_cmp.value()));
    and_args.push_back(std::move(acc));
    auto tie_branch =
        std::make_unique<BoundBoolExpr>(BoolOp::AND, std::move(and_args));

    std::vector<std::unique_ptr<BoundExpr>> or_args;
    or_args.reserve(2);
    or_args.push_back(std::move(strict_cmp.value()));
    or_args.push_back(std::move(tie_branch));
    acc = std::make_unique<BoundBoolExpr>(BoolOp::OR, std::move(or_args));
  }
  return acc;
}

Result<std::unique_ptr<BoundExpr>> BindBinaryOpExpr(
    const ast::BinaryOpExpr& bin, const BindContext& ctx) {
  // Syntactic `ROW(a1, ...) <cmp> ROW(b1, ...)` 3VL desugaring (`=`, `<>`,
  // `<`, `<=`, `>`, `>=`; NOT `IS [NOT] DISTINCT FROM`).
  if (bin.op == ast::BinaryOp::EQ || bin.op == ast::BinaryOp::NEQ ||
      bin.op == ast::BinaryOp::LT || bin.op == ast::BinaryOp::LE ||
      bin.op == ast::BinaryOp::GT || bin.op == ast::BinaryOp::GE) {
    if (const auto* lr = AsSyntacticRowExpr(bin.left.get()); lr != nullptr) {
      if (const auto* rr = AsSyntacticRowExpr(bin.right.get()); rr != nullptr) {
        return BindSyntacticRowComparison(bin.op, *lr, *rr, ctx);
      }
    }
  }

  auto is_subscript_call = [](const ast::Expr* e) {
    return e != nullptr && e->kind == ast::ExprKind::FUNC_CALL &&
           static_cast<const ast::FuncCallExpr&>(*e).func_name ==
               "__array_subscript";
  };

  std::unique_ptr<BoundExpr> lhs;
  std::unique_ptr<BoundExpr> rhs;
  if (IsComparisonOp(bin.op) && is_subscript_call(bin.right.get()) &&
      !is_subscript_call(bin.left.get())) {
    auto bound_lhs = BindExpr(*bin.left, ctx);
    if (!bound_lhs.ok()) return bound_lhs.status();
    lhs = std::move(bound_lhs.value());
    auto bound_rhs = BindExpr(*bin.right, ctx, lhs->return_type);
    if (!bound_rhs.ok()) return bound_rhs.status();
    rhs = std::move(bound_rhs.value());
  } else if (IsComparisonOp(bin.op) && is_subscript_call(bin.left.get()) &&
             !is_subscript_call(bin.right.get())) {
    auto bound_rhs = BindExpr(*bin.right, ctx);
    if (!bound_rhs.ok()) return bound_rhs.status();
    rhs = std::move(bound_rhs.value());
    auto bound_lhs = BindExpr(*bin.left, ctx, rhs->return_type);
    if (!bound_lhs.ok()) return bound_lhs.status();
    lhs = std::move(bound_lhs.value());
  } else {
    auto bound_lhs = BindExpr(*bin.left, ctx);
    if (!bound_lhs.ok()) return bound_lhs.status();
    auto bound_rhs = BindExpr(*bin.right, ctx);
    if (!bound_rhs.ok()) return bound_rhs.status();
    lhs = std::move(bound_lhs.value());
    rhs = std::move(bound_rhs.value());
  }

  if (IsComparisonOp(bin.op)) {
    return BindComparisonPair(
        TranslateBinaryOp(bin.op), BinaryOpSymbol(bin.op), std::move(lhs),
        std::move(rhs), bin.left.get(), bin.right.get(), ctx.params);
  }

  if ((bin.op == ast::BinaryOp::JSON_CONTAINS ||
       bin.op == ast::BinaryOp::JSON_CONTAINED_BY) &&
      (lhs->return_type.id == TypeId::ARRAY ||
       rhs->return_type.id == TypeId::ARRAY)) {
    if (lhs->return_type.id == TypeId::SQL_NULL) {
      PropagateParamType(lhs.get(), rhs->return_type, ctx.params, false);
    } else if (rhs->return_type.id == TypeId::SQL_NULL) {
      PropagateParamType(rhs.get(), lhs->return_type, ctx.params, false);
    }
    if (lhs->return_type.id == TypeId::TEXT && IsStringLiteral(*bin.left)) {
      lhs = EnsureCast(std::move(lhs), rhs->return_type);
    } else if (rhs->return_type.id == TypeId::TEXT &&
               IsStringLiteral(*bin.right)) {
      rhs = EnsureCast(std::move(rhs), lhs->return_type);
    }
    const LogicalType common =
        CommonSuperType(lhs->return_type, rhs->return_type);
    if (common.id != TypeId::ARRAY) {
      return Status::Error(SqlState::UNDEFINED_FUNCTION,
                           "operator does not exist: " +
                               lhs->return_type.Name() + " " +
                               BinaryOpSymbol(bin.op) + " " +
                               rhs->return_type.Name());
    }
    lhs = EnsureCast(std::move(lhs), common);
    rhs = EnsureCast(std::move(rhs), common);
    return std::make_unique<BoundBinaryExpr>(
        TranslateBinaryOp(bin.op), LogicalType{TypeId::BOOLEAN},
        std::move(lhs), std::move(rhs));
  }

  if (IsJsonbDedicatedOp(bin.op)) {
    return BindJsonbBinaryOp(bin, std::move(lhs), std::move(rhs), ctx.params);
  }

  if (bin.op == ast::BinaryOp::CONCAT) {
    // Handle `ARRAY || ARRAY` -> `array_cat`, `ARRAY || elem` -> `array_append`,
    // `elem || ARRAY` -> `array_prepend` (including non-strict `ARRAY || NULL`).
    const TypeId lt = lhs->return_type.id;
    const TypeId rt = rhs->return_type.id;
    if (lt == TypeId::ARRAY || rt == TypeId::ARRAY) {
      auto make_arr_call = [](std::string_view fn_name, LogicalType ret_t,
                              std::unique_ptr<BoundExpr> a0,
                              std::unique_ptr<BoundExpr> a1)
          -> Result<std::unique_ptr<BoundExpr>> {
        const ScalarFunction* fn =
            FunctionRegistry::Instance().LookupScalar(fn_name);
        if (fn == nullptr) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "missing scalar function: " +
                                   std::string(fn_name));
        }
        std::vector<std::unique_ptr<BoundExpr>> args;
        args.reserve(2);
        args.push_back(std::move(a0));
        args.push_back(std::move(a1));
        return std::make_unique<BoundScalarFuncExpr>(fn, std::move(ret_t),
                                                     std::move(args));
      };

      if (lt == TypeId::ARRAY && rt == TypeId::SQL_NULL) {
        if (bin.right->kind == ast::ExprKind::PARAM) {
          PropagateParamType(rhs.get(), lhs->return_type, ctx.params, false);
          rhs = EnsureCast(std::move(rhs), lhs->return_type);
          return make_arr_call("array_cat", lhs->return_type, std::move(lhs),
                               std::move(rhs));
        }
        const LogicalType elem_t = lhs->return_type.ArrayElemType();
        rhs = EnsureCast(std::move(rhs), elem_t);
        return make_arr_call("array_append", lhs->return_type, std::move(lhs),
                             std::move(rhs));
      }
      if (lt == TypeId::SQL_NULL && rt == TypeId::ARRAY) {
        if (bin.left->kind == ast::ExprKind::PARAM) {
          PropagateParamType(lhs.get(), rhs->return_type, ctx.params, false);
          lhs = EnsureCast(std::move(lhs), rhs->return_type);
          return make_arr_call("array_cat", rhs->return_type, std::move(lhs),
                               std::move(rhs));
        }
        const LogicalType elem_t = rhs->return_type.ArrayElemType();
        lhs = EnsureCast(std::move(lhs), elem_t);
        return make_arr_call("array_prepend", rhs->return_type, std::move(lhs),
                             std::move(rhs));
      }
      if (lt == TypeId::ARRAY && rt == TypeId::ARRAY) {
        const LogicalType common =
            CommonSuperType(lhs->return_type, rhs->return_type);
        if (common.id == TypeId::ARRAY) {
          lhs = EnsureCast(std::move(lhs), common);
          rhs = EnsureCast(std::move(rhs), common);
          return make_arr_call("array_cat", common, std::move(lhs),
                               std::move(rhs));
        }
        // Check `ARRAY<ARRAY<T>> || ARRAY<T>` (append) or reverse (prepend).
        const LogicalType l_elem_common =
            CommonSuperType(lhs->return_type.ArrayElemType(), rhs->return_type);
        if (l_elem_common.id != TypeId::INVALID) {
          const LogicalType arr_t = LogicalType::Array(l_elem_common);
          lhs = EnsureCast(std::move(lhs), arr_t);
          rhs = EnsureCast(std::move(rhs), l_elem_common);
          return make_arr_call("array_append", arr_t, std::move(lhs),
                               std::move(rhs));
        }
        const LogicalType r_elem_common =
            CommonSuperType(lhs->return_type, rhs->return_type.ArrayElemType());
        if (r_elem_common.id != TypeId::INVALID) {
          const LogicalType arr_t = LogicalType::Array(r_elem_common);
          lhs = EnsureCast(std::move(lhs), r_elem_common);
          rhs = EnsureCast(std::move(rhs), arr_t);
          return make_arr_call("array_prepend", arr_t, std::move(lhs),
                               std::move(rhs));
        }
        return Status::Error(SqlState::UNDEFINED_FUNCTION,
                             "operator does not exist: " +
                                 lhs->return_type.Name() + " || " +
                                 rhs->return_type.Name());
      }
      if (lt == TypeId::ARRAY) {
        const LogicalType elem_t = lhs->return_type.ArrayElemType();
        if (rt == TypeId::TEXT && IsStringLiteral(*bin.right) &&
            elem_t.id != TypeId::TEXT && elem_t.id != TypeId::SQL_NULL) {
          rhs = EnsureCast(std::move(rhs), elem_t);
        }
        const LogicalType common_elem =
            CommonSuperType(elem_t, rhs->return_type);
        if (common_elem.id == TypeId::INVALID) {
          return Status::Error(SqlState::UNDEFINED_FUNCTION,
                               "operator does not exist: " +
                                   lhs->return_type.Name() + " || " +
                                   rhs->return_type.Name());
        }
        const LogicalType arr_t = LogicalType::Array(common_elem);
        lhs = EnsureCast(std::move(lhs), arr_t);
        rhs = EnsureCast(std::move(rhs), common_elem);
        return make_arr_call("array_append", arr_t, std::move(lhs),
                             std::move(rhs));
      }
      // `rt == TypeId::ARRAY`, `lt != TypeId::ARRAY`
      const LogicalType elem_t = rhs->return_type.ArrayElemType();
      if (lt == TypeId::TEXT && IsStringLiteral(*bin.left) &&
          elem_t.id != TypeId::TEXT && elem_t.id != TypeId::SQL_NULL) {
        lhs = EnsureCast(std::move(lhs), elem_t);
      }
      const LogicalType common_elem =
          CommonSuperType(lhs->return_type, elem_t);
      if (common_elem.id == TypeId::INVALID) {
        return Status::Error(SqlState::UNDEFINED_FUNCTION,
                             "operator does not exist: " +
                                 lhs->return_type.Name() + " || " +
                                 rhs->return_type.Name());
      }
      const LogicalType arr_t = LogicalType::Array(common_elem);
      lhs = EnsureCast(std::move(lhs), common_elem);
      rhs = EnsureCast(std::move(rhs), arr_t);
      return make_arr_call("array_prepend", arr_t, std::move(lhs),
                           std::move(rhs));
    }

    // Preserve `TEXT || TEXT -> TEXT` for two bare string literals; dispatch
    // to `JSONB || JSONB` or `BYTEA || BYTEA` only when at least one operand
    // is already typed `JSONB` or `BYTEA`.
    if (lt == TypeId::JSONB || rt == TypeId::JSONB) {
      const LogicalType jsonb_t{TypeId::JSONB};
      if (lt == TypeId::SQL_NULL) {
        PropagateParamType(lhs.get(), jsonb_t, ctx.params, false);
      }
      if (rt == TypeId::SQL_NULL) {
        PropagateParamType(rhs.get(), jsonb_t, ctx.params, false);
      }
      if (lhs->return_type.id == TypeId::TEXT && IsStringLiteral(*bin.left)) {
        lhs = EnsureCast(std::move(lhs), jsonb_t);
      }
      if (rhs->return_type.id == TypeId::TEXT && IsStringLiteral(*bin.right)) {
        rhs = EnsureCast(std::move(rhs), jsonb_t);
      }
      if ((lhs->return_type.id != TypeId::JSONB &&
           lhs->return_type.id != TypeId::SQL_NULL) ||
          (rhs->return_type.id != TypeId::JSONB &&
           rhs->return_type.id != TypeId::SQL_NULL)) {
        return Status::Error(SqlState::UNDEFINED_FUNCTION,
                             "operator does not exist: " +
                                 lhs->return_type.Name() + " || " +
                                 rhs->return_type.Name());
      }
      lhs = EnsureCast(std::move(lhs), jsonb_t);
      rhs = EnsureCast(std::move(rhs), jsonb_t);
      return std::make_unique<BoundBinaryExpr>(
          BinaryOp::CONCAT, jsonb_t, std::move(lhs), std::move(rhs));
    }

    if (lt == TypeId::BYTEA || rt == TypeId::BYTEA) {
      const LogicalType bytea_t{TypeId::BYTEA};
      if (lt == TypeId::SQL_NULL) {
        PropagateParamType(lhs.get(), bytea_t, ctx.params, false);
      }
      if (rt == TypeId::SQL_NULL) {
        PropagateParamType(rhs.get(), bytea_t, ctx.params, false);
      }
      if (lhs->return_type.id == TypeId::TEXT && IsStringLiteral(*bin.left)) {
        lhs = EnsureCast(std::move(lhs), bytea_t);
      }
      if (rhs->return_type.id == TypeId::TEXT && IsStringLiteral(*bin.right)) {
        rhs = EnsureCast(std::move(rhs), bytea_t);
      }
      if ((lhs->return_type.id != TypeId::BYTEA &&
           lhs->return_type.id != TypeId::SQL_NULL) ||
          (rhs->return_type.id != TypeId::BYTEA &&
           rhs->return_type.id != TypeId::SQL_NULL)) {
        return Status::Error(SqlState::UNDEFINED_FUNCTION,
                             "operator does not exist: " +
                                 lhs->return_type.Name() + " || " +
                                 rhs->return_type.Name());
      }
      lhs = EnsureCast(std::move(lhs), bytea_t);
      rhs = EnsureCast(std::move(rhs), bytea_t);
      return std::make_unique<BoundBinaryExpr>(
          BinaryOp::CONCAT, bytea_t, std::move(lhs), std::move(rhs));
    }

    return BindTextBinaryOp(bin.op, LogicalType{TypeId::TEXT}, std::move(lhs),
                            std::move(rhs), ctx.params);
  }

  if (bin.op == ast::BinaryOp::SUB && lhs->return_type.id == TypeId::JSONB) {
    // `jsonb - text` (remove key / matching array strings) and `jsonb - int4`
    // (remove array element at index).
    if (rhs->return_type.id == TypeId::SQL_NULL) {
      PropagateParamType(rhs.get(), LogicalType{TypeId::TEXT}, ctx.params,
                         false);
      rhs = EnsureCast(std::move(rhs), LogicalType{TypeId::TEXT});
    } else if (rhs->return_type.id == TypeId::INT8) {
      rhs = EnsureCast(std::move(rhs), LogicalType{TypeId::INT4});
    } else if (rhs->return_type.id != TypeId::TEXT &&
               rhs->return_type.id != TypeId::INT4) {
      return Status::Error(SqlState::UNDEFINED_FUNCTION,
                           "operator does not exist: JSONB - " +
                               rhs->return_type.Name());
    }
    return std::make_unique<BoundBinaryExpr>(
        BinaryOp::SUB, LogicalType{TypeId::JSONB}, std::move(lhs),
        std::move(rhs));
  }

  if (bin.op == ast::BinaryOp::LIKE || bin.op == ast::BinaryOp::ILIKE ||
      bin.op == ast::BinaryOp::REGEX_MATCH ||
      bin.op == ast::BinaryOp::REGEX_NOT_MATCH ||
      bin.op == ast::BinaryOp::REGEX_IMATCH ||
      bin.op == ast::BinaryOp::REGEX_NOT_IMATCH) {
    return BindTextBinaryOp(bin.op, LogicalType{TypeId::BOOLEAN},
                            std::move(lhs), std::move(rhs), ctx.params);
  }

  auto is_temporal_type = [](TypeId t) noexcept {
    return t == TypeId::DATE || t == TypeId::TIMESTAMP ||
           t == TypeId::TIMESTAMPTZ || t == TypeId::INTERVAL;
  };
  if (is_temporal_type(lhs->return_type.id) ||
      is_temporal_type(rhs->return_type.id)) {
    return BindTemporalBinaryOp(bin, std::move(lhs), std::move(rhs),
                                ctx.params);
  }

  return BindNumericBinaryOp(bin.op, std::move(lhs), std::move(rhs),
                             ctx.params);
}

Result<std::unique_ptr<BoundExpr>> BindBoolOpExpr(
    const ast::BoolOpExpr& bool_expr, const BindContext& ctx) {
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
    auto arg_res = BindExpr(*ast_arg, ctx, LogicalType{TypeId::BOOLEAN});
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

Result<std::unique_ptr<BoundExpr>> BindTypeCastExpr(
    const ast::TypeCastExpr& tc, const BindContext& ctx) {
  if ((tc.is_regclass || tc.is_regtype) &&
      tc.arg->kind == ast::ExprKind::LITERAL) {
    const auto& lit = static_cast<const ast::LiteralExpr&>(*tc.arg);
    if (!lit.value.IsNull() && lit.value.Type().id == TypeId::TEXT) {
      if (tc.is_regclass) {
        auto oid_res = ResolveRegclassLiteral(lit.value.GetText(), ctx.catalog);
        if (!oid_res.ok()) {
          return oid_res.status();
        }
        return std::make_unique<BoundConstantExpr>(
            Value::MakeInt8(oid_res.value()));
      }
      auto num_res =
          Value::ParseFromText(LogicalType{TypeId::INT8}, lit.value.GetText());
      if (num_res.ok()) {
        return std::make_unique<BoundConstantExpr>(num_res.value());
      }
      auto type_oid = LookupPgTypeOidByName(lit.value.GetText(), ctx.catalog);
      if (!type_oid.has_value()) {
        return Status::Error(
            SqlState::UNDEFINED_OBJECT,
            "type \"" + lit.value.GetText() + "\" does not exist");
      }
      return std::make_unique<BoundConstantExpr>(Value::MakeInt8(*type_oid));
    }
  }

  LogicalType target_type = tc.target_type;
  if (!tc.type_ref.IsResolved()) {
    if (ctx.catalog == nullptr) {
      return Status::Errorf(SqlState::UNDEFINED_OBJECT,
                            "type \"{}\" does not exist",
                            tc.type_ref.type_name);
    }
    auto resolved = Binder::ResolveTypeRef(tc.type_ref, *ctx.catalog);
    if (!resolved.ok()) {
      return resolved.status();
    }
    target_type = std::move(resolved).value();
  }

  const bool is_composite_ctor =
      (tc.arg->kind == ast::ExprKind::FUNC_CALL &&
       (static_cast<const ast::FuncCallExpr&>(*tc.arg).func_name ==
            "__make_array" ||
        static_cast<const ast::FuncCallExpr&>(*tc.arg).func_name ==
            "__row_expr" ||
        static_cast<const ast::FuncCallExpr&>(*tc.arg).func_name ==
            "__make_struct"));
  const bool direct_param_target =
      (tc.arg->kind == ast::ExprKind::PARAM) ||
      (tc.arg->kind == ast::ExprKind::UNARY_OP && target_type.IsNumeric()) ||
      is_composite_ctor;
  const LogicalType arg_expected =
      direct_param_target ? target_type : LogicalType{TypeId::SQL_NULL};
  auto bound_arg = BindExpr(*tc.arg, ctx, arg_expected);
  if (!bound_arg.ok()) {
    return bound_arg.status();
  }
  if (!IsExplicitCastSupported(bound_arg.value()->return_type, target_type)) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot cast type " + bound_arg.value()->return_type.Name() + " to " +
            target_type.Name());
  }
  if (bound_arg.value()->return_type == target_type) {
    return std::move(bound_arg.value());
  }
  return std::make_unique<BoundCastExpr>(std::move(bound_arg.value()),
                                         target_type);
}

Result<std::unique_ptr<BoundExpr>> BindCaseExpr(const ast::CaseExpr& cs,
                                                const BindContext& ctx,
                                                LogicalType expected_type) {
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
          cs.arg.get(), w.cond.get(), ctx.params);
      if (!cmp_res.ok()) {
        return cmp_res.status();
      }
      conds.push_back(std::move(cmp_res.value()));
    } else {
      auto cond_res = BindExpr(*w.cond, ctx, LogicalType{TypeId::BOOLEAN});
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

  auto common_res = ResolveCommonBranchType(&branches, branch_asts, "CASE",
                                            ctx.params, expected_type);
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

Result<std::unique_ptr<BoundExpr>> BindCoalesceExpr(
    const ast::CoalesceExpr& co, const BindContext& ctx,
    LogicalType expected_type) {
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

  auto common_res = ResolveCommonBranchType(&bound_args, arg_asts, "COALESCE",
                                            ctx.params, expected_type);
  if (!common_res.ok()) {
    return common_res.status();
  }

  return std::make_unique<BoundCoalesceExpr>(common_res.value(),
                                             std::move(bound_args));
}

Result<std::unique_ptr<BoundExpr>> BindSubqueryExpr(
    const ast::SubqueryExpr& sub_ast, const BindContext& ctx) {
  if (ctx.catalog == nullptr || sub_ast.subquery == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Binder: SubqueryExpr missing catalog or subquery");
  }

  // Inside a recursive CTE term, referencing the active recursive work table
  // inside any expression subquery (`EXISTS`, `IN`, scalar, `ARRAY`) is
  // forbidden by PostgreSQL (`42P19`).
  CteScope sub_cte_scope;
  const CteScope* sub_cte_scope_ptr = ctx.cte_scope;
  if (ctx.cte_scope != nullptr) {
    sub_cte_scope = ForbidWorkTablesInScope(*ctx.cte_scope, "a subquery");
    sub_cte_scope_ptr = &sub_cte_scope;
  }

  auto sub_res = BindSelectNode(*sub_ast.subquery, *ctx.catalog, ctx.params,
                                sub_cte_scope_ptr, &ctx);
  if (!sub_res.ok()) {
    return sub_res.status();
  }
  std::unique_ptr<BoundSelect> bound_sub = std::move(sub_res.value());

  std::set<ColumnBinding> outer_bindings_set;
  bool is_correlated = false;
  CollectSelectOuterBindings(*bound_sub, /*target_depth=*/1,
                             &outer_bindings_set, &is_correlated);
  std::vector<ColumnBinding> outer_bindings(outer_bindings_set.begin(),
                                            outer_bindings_set.end());

  if (sub_ast.sub_kind == ast::SubqueryKind::EXISTS) {
    return std::make_unique<BoundSubqueryExpr>(
        SubqueryKind::EXISTS, LogicalType{TypeId::BOOLEAN}, nullptr,
        std::move(bound_sub), std::move(outer_bindings), is_correlated);
  }

  if (bound_sub->select_list.size() != 1) {
    if (sub_ast.test_expr != nullptr &&
        sub_ast.test_expr->kind == ast::ExprKind::FUNC_CALL &&
        static_cast<const ast::FuncCallExpr&>(*sub_ast.test_expr).func_name ==
            "__row_expr") {
      return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                           "multi-column row-value quantified subquery is not "
                           "supported");
    }
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "subquery must return only one column");
  }

  if (sub_ast.sub_kind == ast::SubqueryKind::SCALAR) {
    const LogicalType ret_type = bound_sub->select_list[0].expr->return_type;
    return std::make_unique<BoundSubqueryExpr>(
        SubqueryKind::SCALAR, ret_type, nullptr, std::move(bound_sub),
        std::move(outer_bindings), is_correlated);
  }

  if (sub_ast.sub_kind == ast::SubqueryKind::ARRAY) {
    LogicalType elem_type = bound_sub->select_list[0].expr->return_type;
    if (elem_type.id == TypeId::SQL_NULL) {
      elem_type = LogicalType{TypeId::TEXT};
    }
    return std::make_unique<BoundSubqueryExpr>(
        SubqueryKind::ARRAY, LogicalType::Array(std::move(elem_type)), nullptr,
        std::move(bound_sub), std::move(outer_bindings), is_correlated);
  }

  // Quantified subqueries (`IN_SUBQUERY`, `ANY_SUBQUERY`, `ALL_SUBQUERY`):
  // bind `test_expr` in `ctx`, propagate `$n` parameter types, coerce bare
  // string literals, and unify both sides to `CommonSuperType` so runtime
  // equality/ordering comparisons see identical types.
  if (sub_ast.test_expr == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Binder: quantified subquery missing test_expr");
  }

  auto map_quant_op = [](ast::BinaryOp op) -> Result<BinaryOp> {
    switch (op) {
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
      default:
        return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                             "unsupported quantified subquery operator");
    }
  };

  auto cmp_op_res = map_quant_op(sub_ast.compare_op);
  if (!cmp_op_res.ok()) {
    return cmp_op_res.status();
  }
  const BinaryOp cmp_op = cmp_op_res.value();

  auto op_symbol = [](BinaryOp op) -> std::string_view {
    switch (op) {
      case BinaryOp::EQ:
        return "=";
      case BinaryOp::NEQ:
        return "<>";
      case BinaryOp::LT:
        return "<";
      case BinaryOp::LTE:
        return "<=";
      case BinaryOp::GT:
        return ">";
      case BinaryOp::GTE:
        return ">=";
      default:
        return "?";
    }
  };

  auto test_res = BindExpr(*sub_ast.test_expr, ctx);
  if (!test_res.ok()) {
    return test_res.status();
  }
  std::unique_ptr<BoundExpr> bound_test = std::move(test_res.value());
  std::unique_ptr<BoundExpr>& inner_expr = bound_sub->select_list[0].expr;

  const LogicalType test_t = bound_test->return_type;
  const LogicalType inner_t = inner_expr->return_type;
  if (test_t.id == TypeId::SQL_NULL && inner_t.id != TypeId::SQL_NULL) {
    PropagateParamType(bound_test.get(), inner_t, ctx.params,
                       /*allow_widen=*/true);
  } else if (inner_t.id == TypeId::SQL_NULL && test_t.id != TypeId::SQL_NULL) {
    PropagateParamType(inner_expr.get(), test_t, ctx.params,
                       /*allow_widen=*/true);
  } else if (test_t.id != TypeId::SQL_NULL && inner_t.id != TypeId::SQL_NULL) {
    PropagateParamType(bound_test.get(), inner_t, ctx.params,
                       /*allow_widen=*/true);
    if (!IsStringLiteral(*sub_ast.test_expr)) {
      PropagateParamType(inner_expr.get(), test_t, ctx.params,
                         /*allow_widen=*/true);
    }
  }

  if (inner_expr->return_type.id != TypeId::TEXT &&
      inner_expr->return_type.id != TypeId::SQL_NULL &&
      IsStringLiteral(*sub_ast.test_expr)) {
    bound_test = EnsureCast(std::move(bound_test), inner_expr->return_type);
  }

  const LogicalType common =
      CommonSuperType(bound_test->return_type, inner_expr->return_type);
  if (common.id == TypeId::INVALID) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "operator does not exist: " + bound_test->return_type.Name() + " " +
            std::string(op_symbol(cmp_op)) + " " +
            inner_expr->return_type.Name());
  }

  // Coerce `bound_test` to `common` without mutating `bound_sub->select_list`
  // in-place (which would desynchronize `VALUES` rows, `DISTINCT ORDER BY`,
  // and `UNION ORDER BY` invariants). Both `subquery_decorrelate` and
  // `SubqueryExecutor` widen RHS values to `test_expr->return_type` (`common`)
  // at comparison time.
  if (common.id != TypeId::SQL_NULL) {
    bound_test = EnsureCast(std::move(bound_test), common);
  }

  SubqueryKind bound_kind = SubqueryKind::IN_SUBQUERY;
  if (sub_ast.sub_kind == ast::SubqueryKind::ANY_SUBQUERY) {
    bound_kind = SubqueryKind::ANY_SUBQUERY;
  } else if (sub_ast.sub_kind == ast::SubqueryKind::ALL_SUBQUERY) {
    bound_kind = SubqueryKind::ALL_SUBQUERY;
  }

  return std::make_unique<BoundSubqueryExpr>(
      bound_kind, LogicalType{TypeId::BOOLEAN}, std::move(bound_test),
      std::move(bound_sub), std::move(outer_bindings), is_correlated,
      /*id=*/0, /*plan=*/nullptr, cmp_op);
}

}  // namespace

bool IsExplicitCastSupported(LogicalType src, LogicalType dst) noexcept {
  if (src.id == TypeId::INVALID || dst.id == TypeId::INVALID ||
      dst.id == TypeId::SQL_NULL) {
    return false;
  }

  if (src == dst || src.id == TypeId::SQL_NULL) {
    return true;
  }

  // Every concrete type formats to TEXT via PG text output, and TEXT parses
  // into any concrete type via `Value::ParseFromText`.
  if (dst.id == TypeId::TEXT || src.id == TypeId::TEXT) {
    return true;
  }

  if (src.id == TypeId::ARRAY) {
    if (dst.id == TypeId::ARRAY) {
      return IsExplicitCastSupported(src.ArrayElemType(), dst.ArrayElemType());
    }
    return dst.id == TypeId::JSONB;
  }

  if (src.id == TypeId::STRUCT) {
    if (dst.id == TypeId::STRUCT) {
      const auto& sf = src.StructFields();
      const auto& df = dst.StructFields();
      if (sf.size() != df.size()) {
        return false;
      }
      for (size_t i = 0; i < sf.size(); ++i) {
        if (!IsExplicitCastSupported(sf[i].type, df[i].type)) {
          return false;
        }
      }
      return true;
    }
    return dst.id == TypeId::JSONB;
  }

  if (src.id == dst.id) {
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
      return dst.id == TypeId::TIMESTAMP || dst.id == TypeId::TIMESTAMPTZ;

    case TypeId::TIMESTAMP:
      return dst.id == TypeId::DATE || dst.id == TypeId::TIMESTAMPTZ;

    case TypeId::TIMESTAMPTZ:
      return dst.id == TypeId::DATE || dst.id == TypeId::TIMESTAMP;

    case TypeId::JSONB:
      return dst.id == TypeId::BOOLEAN || dst.IsNumeric();

    case TypeId::INTERVAL:
    case TypeId::UUID:
    case TypeId::BYTEA:
    case TypeId::TEXT:
    case TypeId::ARRAY:
    case TypeId::STRUCT:
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return false;
  }

  return false;
}

// -----------------------------------------------------------------------------
// Cross-Module Coercion & Column Resolution Helpers
// -----------------------------------------------------------------------------

bool IsStringLiteral(const ast::Expr& ast_expr) noexcept {
  if (ast_expr.kind != ast::ExprKind::LITERAL) {
    return false;
  }
  const auto& lit = static_cast<const ast::LiteralExpr&>(ast_expr);
  return !lit.value.IsNull() && lit.value.Type().id == TypeId::TEXT;
}

std::unique_ptr<BoundExpr> EnsureCast(std::unique_ptr<BoundExpr> expr,
                                      LogicalType target_type) {
  if (expr->return_type == target_type || target_type.id == TypeId::SQL_NULL) {
    return expr;
  }
  return std::make_unique<BoundCastExpr>(std::move(expr), target_type);
}

void PropagateParamType(BoundExpr* expr, LogicalType target,
                        ParamBindState* params, bool allow_widen) {
  if (expr == nullptr || params == nullptr || target.id == TypeId::SQL_NULL ||
      target.id == TypeId::INVALID) {
    return;
  }

  if (expr->kind == BoundExprKind::PARAM) {
    const auto& p = static_cast<const BoundParamExpr&>(*expr);
    params->InferOrWiden(p.param_idx, target, allow_widen);
    expr->return_type = params->CurrentType(p.param_idx);
    return;
  }

  if (expr->kind == BoundExprKind::UNARY &&
      (target.IsNumeric() || target.id == TypeId::INTERVAL)) {
    auto& u = static_cast<BoundUnaryExpr&>(*expr);
    PropagateParamType(u.arg.get(), target, params, allow_widen);
    if (u.arg != nullptr) {
      u.return_type = u.arg->return_type;
    }
    return;
  }

  if (expr->kind == BoundExprKind::COALESCE) {
    auto& c = static_cast<BoundCoalesceExpr&>(*expr);
    for (auto& arg : c.args) {
      PropagateParamType(arg.get(), target, params, allow_widen);
    }
    if (c.return_type.id == TypeId::SQL_NULL) {
      c.return_type = target;
    }
    return;
  }

  if (expr->kind == BoundExprKind::CASE) {
    auto& c = static_cast<BoundCaseExpr&>(*expr);
    for (auto& w : c.whens) {
      PropagateParamType(w.result.get(), target, params, allow_widen);
    }
    PropagateParamType(c.else_expr.get(), target, params, allow_widen);
    if (c.return_type.id == TypeId::SQL_NULL) {
      c.return_type = target;
    }
  }
}

bool IsAssignmentCoercible(const LogicalType& src,
                           const LogicalType& dst) noexcept {
  if (src == dst || src.id == TypeId::SQL_NULL) {
    return true;
  }
  if (src.IsNumeric() && dst.IsNumeric()) {
    return true;
  }
  auto is_dt_point = [](TypeId t) noexcept {
    return t == TypeId::DATE || t == TypeId::TIMESTAMP ||
           t == TypeId::TIMESTAMPTZ;
  };
  if (is_dt_point(src.id) && is_dt_point(dst.id)) {
    return true;
  }
  if (dst.id == TypeId::TEXT) {
    return true;
  }
  if (src.id == TypeId::ARRAY && dst.id == TypeId::ARRAY) {
    return IsAssignmentCoercible(src.ArrayElemType(), dst.ArrayElemType());
  }
  if (src.id == TypeId::STRUCT && dst.id == TypeId::STRUCT) {
    const auto* si = src.GetStructInfo();
    const auto* di = dst.GetStructInfo();
    if (si == nullptr || di == nullptr ||
        si->fields.size() != di->fields.size()) {
      return false;
    }
    // Two distinct named composite types require an explicit cast (`42804`).
    if (si->type_oid != 0 && di->type_oid != 0 &&
        si->type_oid != di->type_oid) {
      return false;
    }
    for (size_t i = 0; i < si->fields.size(); ++i) {
      if (!IsAssignmentCoercible(si->fields[i].type, di->fields[i].type)) {
        return false;
      }
    }
    return true;
  }
  return false;
}

Result<std::unique_ptr<BoundExpr>> MakeStructFieldExpr(
    std::unique_ptr<BoundExpr> base, uint32_t field_idx,
    LogicalType field_type) {
  const ScalarFunction* fn =
      FunctionRegistry::Instance().LookupScalar("__struct_field");
  if (fn == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Binder: missing internal __struct_field function");
  }
  std::vector<std::unique_ptr<BoundExpr>> args;
  args.reserve(2);
  args.push_back(std::move(base));
  args.push_back(std::make_unique<BoundConstantExpr>(
      Value::MakeInt4(static_cast<int32_t>(field_idx))));
  return std::make_unique<BoundScalarFuncExpr>(fn, std::move(field_type),
                                               std::move(args));
}

namespace {

Result<std::unique_ptr<BoundExpr>> ResolveStructFieldChain(
    std::unique_ptr<BoundExpr> base, std::span<const std::string> field_names) {
  for (const std::string& fname : field_names) {
    if (base->return_type.id != TypeId::STRUCT) {
      return Status::Errorf(
          SqlState::DATATYPE_MISMATCH,
          "cannot select field \"{}\" from non-composite type {}", fname,
          base->return_type.Name());
    }
    const auto& fields = base->return_type.StructFields();
    std::optional<uint32_t> idx;
    for (uint32_t i = 0; i < static_cast<uint32_t>(fields.size()); ++i) {
      if (fields[i].name == fname) {
        idx = i;
        break;
      }
    }
    if (!idx.has_value()) {
      return Status::Errorf(SqlState::UNDEFINED_COLUMN,
                            "column \"{}\" not found in data type {}", fname,
                            base->return_type.Name());
    }
    auto step = MakeStructFieldExpr(std::move(base), *idx, fields[*idx].type);
    if (!step.ok()) return step.status();
    base = std::move(step.value());
  }
  return base;
}

Result<std::unique_ptr<BoundExpr>> ResolveUnqualifiedColumn(
    std::string_view col_name, const BindContext& ctx) {
  const BindContext* cur = &ctx;
  uint32_t depth = 0;
  while (cur != nullptr) {
    const OutputColumnBinding* matched_col = nullptr;
    for (const OutputColumnBinding& col : cur->columns) {
      if (col.name != col_name) {
        continue;
      }
      if (matched_col != nullptr) {
        return Status::Error(
            SqlState::AMBIGUOUS_COLUMN,
            "column reference \"" + std::string(col_name) + "\" is ambiguous");
      }
      matched_col = &col;
    }

    if (matched_col != nullptr) {
      if (depth == 0) {
        return matched_col->expr->Clone();
      }
      return LiftExprForOuterDepth(*matched_col->expr, depth);
    }

    cur = cur->parent;
    ++depth;
  }

  return Status::Error(
      SqlState::UNDEFINED_COLUMN,
      "column \"" + std::string(col_name) + "\" does not exist");
}

Result<std::unique_ptr<BoundExpr>> ResolveTableQualifiedColumn(
    std::string_view schema_name, std::string_view table_name,
    std::string_view column_name, const BindContext& ctx) {
  std::optional<Status> innermost_table_err;
  const BindContext* cur = &ctx;
  uint32_t depth = 0;

  while (cur != nullptr) {
    auto b_res = ResolveTableBinding(schema_name, table_name, *cur);
    if (!b_res.ok()) {
      if (!innermost_table_err.has_value()) {
        innermost_table_err = b_res.status();
      }
      if (b_res.status().sql_state() == SqlState::UNDEFINED_TABLE &&
          cur->parent != nullptr) {
        cur = cur->parent;
        ++depth;
        continue;
      }
      return *innermost_table_err;
    }

    const TableBinding& b = *b_res.value();
    std::optional<uint32_t> matched_idx;
    for (uint32_t i = 0; i < static_cast<uint32_t>(b.columns.size()); ++i) {
      if (b.columns[i].name != column_name) {
        continue;
      }
      if (matched_idx.has_value()) {
        return Status::Error(
            SqlState::AMBIGUOUS_COLUMN,
            "column reference \"" + std::string(column_name) +
                "\" is ambiguous");
      }
      matched_idx = i;
    }
    if (!matched_idx.has_value()) {
      return Status::Error(SqlState::UNDEFINED_COLUMN,
                           "column " + std::string(table_name) + "." +
                               std::string(column_name) + " does not exist");
    }

    const BoundRelationColumn& col = b.columns[*matched_idx];
    const ColumnBinding col_binding{b.table_index, *matched_idx};
    if (depth == 0) {
      return std::make_unique<BoundColumnRefExpr>(col_binding, col.type,
                                                  col.name);
    }
    return std::make_unique<BoundOuterColRefExpr>(depth, col_binding, col.type,
                                                  col.name);
  }

  return *innermost_table_err;
}

}  // namespace

Result<std::unique_ptr<BoundExpr>> ResolveColumnRef(
    const ast::ColumnRefExpr& col_ref, const BindContext& ctx) {
  std::vector<std::string> parts = col_ref.parts;
  if (parts.empty()) {
    if (!col_ref.schema_name.empty()) parts.push_back(col_ref.schema_name);
    if (!col_ref.table_name.empty()) parts.push_back(col_ref.table_name);
    parts.push_back(col_ref.column_name);
  }

  if (parts.size() == 1) {
    return ResolveUnqualifiedColumn(parts[0], ctx);
  }

  if (parts.size() == 2) {
    auto res = ResolveTableQualifiedColumn("", parts[0], parts[1], ctx);
    if (res.ok() || res.status().sql_state() != SqlState::UNDEFINED_TABLE) {
      return res;
    }
    auto col_res = ResolveUnqualifiedColumn(parts[0], ctx);
    if (col_res.ok() && col_res.value()->return_type.id == TypeId::STRUCT) {
      return ResolveStructFieldChain(
          std::move(col_res.value()),
          std::span<const std::string>(parts.data() + 1, 1));
    }
    return res;
  }

  if (parts.size() == 3) {
    auto res = ResolveTableQualifiedColumn(parts[0], parts[1], parts[2], ctx);
    if (res.ok() || res.status().sql_state() != SqlState::UNDEFINED_TABLE) {
      return res;
    }
    auto tbl_col = ResolveTableQualifiedColumn("", parts[0], parts[1], ctx);
    if (tbl_col.ok() && tbl_col.value()->return_type.id == TypeId::STRUCT) {
      return ResolveStructFieldChain(
          std::move(tbl_col.value()),
          std::span<const std::string>(parts.data() + 2, 1));
    }
    if (!tbl_col.ok() &&
        tbl_col.status().sql_state() != SqlState::UNDEFINED_TABLE) {
      return tbl_col;
    }
    auto col_res = ResolveUnqualifiedColumn(parts[0], ctx);
    if (col_res.ok() && col_res.value()->return_type.id == TypeId::STRUCT) {
      return ResolveStructFieldChain(
          std::move(col_res.value()),
          std::span<const std::string>(parts.data() + 1, 2));
    }
    return res;
  }

  // 4 parts: `schema.table.col.field` / `table.col.f1.f2` / `col.f1.f2.f3`.
  auto stc = ResolveTableQualifiedColumn(parts[0], parts[1], parts[2], ctx);
  if (stc.ok() && stc.value()->return_type.id == TypeId::STRUCT) {
    return ResolveStructFieldChain(
        std::move(stc.value()),
        std::span<const std::string>(parts.data() + 3, parts.size() - 3));
  }
  if (!stc.ok() && stc.status().sql_state() != SqlState::UNDEFINED_TABLE) {
    return stc;
  }
  auto tc = ResolveTableQualifiedColumn("", parts[0], parts[1], ctx);
  if (tc.ok() && tc.value()->return_type.id == TypeId::STRUCT) {
    return ResolveStructFieldChain(
        std::move(tc.value()),
        std::span<const std::string>(parts.data() + 2, parts.size() - 2));
  }
  if (!tc.ok() && tc.status().sql_state() != SqlState::UNDEFINED_TABLE) {
    return tc;
  }
  auto uc = ResolveUnqualifiedColumn(parts[0], ctx);
  if (uc.ok() && uc.value()->return_type.id == TypeId::STRUCT) {
    return ResolveStructFieldChain(
        std::move(uc.value()),
        std::span<const std::string>(parts.data() + 1, parts.size() - 1));
  }
  // Never silently drop the trailing `.field` suffix when a non-composite
  // column matched (`public.t.x.nonexistent` -> `42804`).
  if (stc.ok()) {
    return ResolveStructFieldChain(
        std::move(stc.value()),
        std::span<const std::string>(parts.data() + 3, parts.size() - 3));
  }
  if (tc.ok()) {
    return ResolveStructFieldChain(
        std::move(tc.value()),
        std::span<const std::string>(parts.data() + 2, parts.size() - 2));
  }
  if (uc.ok()) {
    return ResolveStructFieldChain(
        std::move(uc.value()),
        std::span<const std::string>(parts.data() + 1, parts.size() - 1));
  }
  return stc;
}

Result<bool> TryExpandStarTarget(
    const ast::TargetEntry& target, const BindContext& ctx,
    bool allow_no_tables, std::vector<BoundSelectItem>* out_items,
    std::vector<bool>* out_explicit_aliases) {
  auto expand_struct_expr =
      [&](std::unique_ptr<BoundExpr> base) -> Status {
    if (base->return_type.id != TypeId::STRUCT) {
      return Status::Errorf(
          SqlState::DATATYPE_MISMATCH,
          "column notation .*(...) applied to type {}, which is not a "
          "composite type",
          base->return_type.Name());
    }
    const auto& fields = base->return_type.StructFields();
    for (uint32_t i = 0; i < static_cast<uint32_t>(fields.size()); ++i) {
      auto field_expr = MakeStructFieldExpr(
          (i + 1 == fields.size()) ? std::move(base) : base->Clone(), i,
          fields[i].type);
      if (!field_expr.ok()) return field_expr.status();
      out_items->push_back(BoundSelectItem{
          fields[i].name,
          std::move(field_expr.value()),
      });
      if (out_explicit_aliases != nullptr) {
        out_explicit_aliases->push_back(false);
      }
    }
    return Status::Ok();
  };

  if (target.expr->kind == ast::ExprKind::FUNC_CALL) {
    const auto& fc = static_cast<const ast::FuncCallExpr&>(*target.expr);
    if (fc.func_name == "__struct_star") {
      if (fc.args.size() != 1 || fc.args[0] == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Binder: malformed __struct_star target");
      }
      auto base_res = BindExpr(*fc.args[0], ctx);
      if (!base_res.ok()) return base_res.status();
      if (Status st = expand_struct_expr(std::move(base_res.value()));
          !st.ok()) {
        return st;
      }
      return true;
    }
    return false;
  }

  if (target.expr->kind != ast::ExprKind::STAR) {
    return false;
  }

  const auto& star = static_cast<const ast::StarExpr&>(*target.expr);
  std::vector<std::string> parts = star.parts;
  if (parts.empty()) {
    if (!star.schema_name.empty()) parts.push_back(star.schema_name);
    if (!star.table_name.empty()) parts.push_back(star.table_name);
  }

  if (parts.empty()) {
    if (ctx.tables.empty() && !allow_no_tables) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "SELECT * with no tables specified is not valid");
    }
    for (const OutputColumnBinding& col : ctx.columns) {
      out_items->push_back(BoundSelectItem{col.name, col.expr->Clone()});
      if (out_explicit_aliases != nullptr) {
        out_explicit_aliases->push_back(false);
      }
    }
    return true;
  }

  if (parts.size() == 1 || parts.size() == 2) {
    const std::string_view sch =
        (parts.size() == 2) ? std::string_view(parts[0]) : std::string_view{};
    const std::string_view tbl = (parts.size() == 2) ? parts[1] : parts[0];
    auto b_res = ResolveTableBinding(sch, tbl, ctx);
    if (b_res.ok()) {
      const TableBinding& b = *b_res.value();
      for (uint32_t i = 0; i < static_cast<uint32_t>(b.columns.size()); ++i) {
        const BoundRelationColumn& col = b.columns[i];
        out_items->push_back(BoundSelectItem{
            col.name,
            std::make_unique<BoundColumnRefExpr>(
                ColumnBinding{b.table_index, i}, col.type, col.name),
        });
        if (out_explicit_aliases != nullptr) {
          out_explicit_aliases->push_back(false);
        }
      }
      return true;
    }
    if (b_res.status().sql_state() != SqlState::UNDEFINED_TABLE) {
      return b_res.status();
    }
  }

  // Not a table qualifier: try resolving `parts` as a composite column ref
  // (`col.*`, `t.col.*`, `s.t.col.*`) and expanding its struct fields.
  ast::ColumnRefExpr col_ast(parts);
  auto col_res = ResolveColumnRef(col_ast, ctx);
  if (col_res.ok()) {
    if (Status st = expand_struct_expr(std::move(col_res.value())); !st.ok()) {
      return st;
    }
    return true;
  }

  if (parts.size() == 1 || parts.size() == 2) {
    const std::string_view sch =
        (parts.size() == 2) ? std::string_view(parts[0]) : std::string_view{};
    const std::string_view tbl = (parts.size() == 2) ? parts[1] : parts[0];
    auto b_res = ResolveTableBinding(sch, tbl, ctx);
    return b_res.status();
  }
  return col_res.status();
}

Result<std::unique_ptr<BoundExpr>> BindComparisonPair(
    BinaryOp bound_op, std::string_view op_symbol,
    std::unique_ptr<BoundExpr> lhs, std::unique_ptr<BoundExpr> rhs,
    const ast::Expr* ast_lhs, const ast::Expr* ast_rhs,
    ParamBindState* params) {
  if (lhs->return_type.id == TypeId::SQL_NULL &&
      rhs->return_type.id != TypeId::SQL_NULL) {
    PropagateParamType(lhs.get(), rhs->return_type, params,
                       /*allow_widen=*/true);
  } else if (rhs->return_type.id == TypeId::SQL_NULL &&
             lhs->return_type.id != TypeId::SQL_NULL) {
    PropagateParamType(rhs.get(), lhs->return_type, params,
                       /*allow_widen=*/true);
  } else if (lhs->return_type.id != TypeId::SQL_NULL &&
             rhs->return_type.id != TypeId::SQL_NULL) {
    if (ast_rhs == nullptr || !IsStringLiteral(*ast_rhs)) {
      PropagateParamType(lhs.get(), rhs->return_type, params,
                         /*allow_widen=*/true);
    }
    if (ast_lhs == nullptr || !IsStringLiteral(*ast_lhs)) {
      PropagateParamType(rhs.get(), lhs->return_type, params,
                         /*allow_widen=*/true);
    }
  }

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

Result<LogicalType> ResolveCommonBranchType(
    std::vector<std::unique_ptr<BoundExpr>>* bound_exprs,
    const std::vector<const ast::Expr*>& ast_exprs,
    std::string_view construct_name, ParamBindState* params,
    LogicalType fallback_expected) {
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
            std::string(construct_name) + " types " + common.Name() + " and " +
                t.Name() + " cannot be matched");
      }
      common = merged;
    }
  }

  if (common.id == TypeId::SQL_NULL && saw_string_literal &&
      fallback_expected.id != TypeId::SQL_NULL &&
      fallback_expected.id != TypeId::INVALID) {
    common = fallback_expected;
  } else if (common.id == TypeId::SQL_NULL && saw_string_literal) {
    common = LogicalType{TypeId::TEXT};
  }
  if (common.id == TypeId::SQL_NULL &&
      fallback_expected.id != TypeId::SQL_NULL &&
      fallback_expected.id != TypeId::INVALID) {
    common = fallback_expected;
  }

  if (common.id != TypeId::SQL_NULL) {
    for (size_t i = 0; i < bound_exprs->size(); ++i) {
      const bool is_str_lit = i < ast_exprs.size() && ast_exprs[i] != nullptr &&
                              IsStringLiteral(*ast_exprs[i]);
      if (!is_str_lit) {
        PropagateParamType((*bound_exprs)[i].get(), common, params,
                           /*allow_widen=*/true);
      }
      (*bound_exprs)[i] = EnsureCast(std::move((*bound_exprs)[i]), common);
    }
  }

  return common;
}

Result<std::unique_ptr<BoundExpr>> CoerceForAssignment(
    std::unique_ptr<BoundExpr> expr, const ast::Expr& ast_expr,
    LogicalType target_type) {
  const LogicalType src_type = expr->return_type;
  if (src_type == target_type) {
    return expr;
  }

  if (IsAssignmentCoercible(src_type, target_type)) {
    return EnsureCast(std::move(expr), target_type);
  }

  // Bare string literals behave like PostgreSQL `unknown` constants and coerce
  // to target scalar or composite types via PG text input parsing (`22P02`).
  if (src_type.id == TypeId::TEXT && IsStringLiteral(ast_expr)) {
    return EnsureCast(std::move(expr), target_type);
  }

  const SqlState err_state =
      (src_type.IsComposite() || target_type.IsComposite())
          ? SqlState::DATATYPE_MISMATCH
          : SqlState::UNDEFINED_FUNCTION;
  return Status::Error(err_state,
                       "column is of type " + target_type.Name() +
                           " but expression is of type " + src_type.Name());
}

Result<std::unique_ptr<BoundExpr>> BindBooleanPredicate(
    const ast::Expr* pred_ast, const BindContext& ctx,
    std::string_view clause_name) {
  if (pred_ast == nullptr) {
    return std::unique_ptr<BoundExpr>{nullptr};
  }

  auto pred_res = BindExpr(*pred_ast, ctx, LogicalType{TypeId::BOOLEAN});
  if (!pred_res.ok()) {
    return pred_res.status();
  }

  std::unique_ptr<BoundExpr> pred = std::move(pred_res.value());
  const TypeId tid = pred->return_type.id;
  if (tid != TypeId::BOOLEAN && tid != TypeId::SQL_NULL) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "argument of " + std::string(clause_name) +
            " must be type BOOLEAN, not type " + pred->return_type.Name());
  }
  if (tid == TypeId::SQL_NULL) {
    pred = EnsureCast(std::move(pred), LogicalType{TypeId::BOOLEAN});
  }
  return pred;
}

Result<std::unique_ptr<BoundExpr>> BindExpr(const ast::Expr& expr,
                                            const BindContext& ctx,
                                            LogicalType expected_type) {
  switch (expr.kind) {
    case ast::ExprKind::LITERAL: {
      const auto& lit = static_cast<const ast::LiteralExpr&>(expr);
      return std::make_unique<BoundConstantExpr>(lit.value);
    }

    case ast::ExprKind::PARAM:
      return BindParamExpr(static_cast<const ast::ParamExpr&>(expr), ctx,
                           expected_type);

    case ast::ExprKind::COLUMN_REF:
      return ResolveColumnRef(static_cast<const ast::ColumnRefExpr&>(expr),
                              ctx);

    case ast::ExprKind::UNARY_OP:
      return BindUnaryOpExpr(static_cast<const ast::UnaryOpExpr&>(expr), ctx,
                             expected_type);

    case ast::ExprKind::BINARY_OP:
      return BindBinaryOpExpr(static_cast<const ast::BinaryOpExpr&>(expr),
                              ctx);

    case ast::ExprKind::BOOL_OP:
      return BindBoolOpExpr(static_cast<const ast::BoolOpExpr&>(expr), ctx);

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

    case ast::ExprKind::TYPE_CAST:
      return BindTypeCastExpr(static_cast<const ast::TypeCastExpr&>(expr),
                              ctx);

    case ast::ExprKind::STAR:
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "'*' is only valid in a top-level SELECT target list");

    case ast::ExprKind::DEFAULT_VALUE:
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "DEFAULT is not allowed in this context");

    case ast::ExprKind::CASE:
      return BindCaseExpr(static_cast<const ast::CaseExpr&>(expr), ctx,
                          expected_type);

    case ast::ExprKind::COALESCE:
      return BindCoalesceExpr(static_cast<const ast::CoalesceExpr&>(expr), ctx,
                              expected_type);

    case ast::ExprKind::FUNC_CALL:
      return BindFuncCall(static_cast<const ast::FuncCallExpr&>(expr), ctx,
                          expected_type);

    case ast::ExprKind::GROUPING_FUNC: {
      const auto& gf = static_cast<const ast::GroupingFuncExpr&>(expr);
      if (!ctx.allow_aggregates || ctx.inside_aggregate) {
        return Status::Error(
            SqlState::GROUPING_ERROR,
            "GROUPING must not be used in WHERE, GROUP BY, or inside an "
            "aggregate");
      }
      if (gf.args.empty()) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "GROUPING requires at least 1 argument");
      }
      if (gf.args.size() > 31) {
        return Status::Error(SqlState::PROGRAM_LIMIT_EXCEEDED,
                             "GROUPING supports at most 31 arguments");
      }

      // Arguments to `GROUPING(...)` must be plain grouping expressions (no
      // aggregates allowed inside `GROUPING(...)`).
      BindContext arg_ctx = ctx;
      arg_ctx.allow_aggregates = false;
      arg_ctx.collected_aggs = nullptr;

      std::vector<std::unique_ptr<BoundExpr>> bound_args;
      bound_args.reserve(gf.args.size());
      for (const auto& a : gf.args) {
        auto a_res = BindExpr(*a, arg_ctx);
        if (!a_res.ok()) {
          return a_res.status();
        }
        bound_args.push_back(std::move(a_res.value()));
      }
      return std::make_unique<BoundGroupingExpr>(std::move(bound_args));
    }

    case ast::ExprKind::SUBQUERY:
      return BindSubqueryExpr(static_cast<const ast::SubqueryExpr&>(expr),
                              ctx);
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "Binder: unknown ast::ExprKind");
}

}  // namespace rocksql::binder_detail
