// =============================================================================
// parser/ast_format.cpp — Canonical SQL Expression Deparser (`ast::FormatExpr`)
// =============================================================================
//
// Converts RockSQL's unbound `ast::Expr` trees into canonical, unambiguously
// parenthesized PostgreSQL SQL text for persistent `DEFAULT` and `CHECK`
// catalog definitions (`ColumnDef::default_expr_sql`,
// `CheckConstraintDef::expr_sql`) and `pg_catalog` introspection
// (`pg_attrdef.adbin`, `pg_constraint` via `pg_get_constraintdef`).
//
// Round-Trip Invariant:
//   For every scalar expression accepted in `DEFAULT` or `CHECK`,
//   `Parser::ParseExpr(ast::FormatExpr(expr))` parses back into an equivalent
//   `ast::Expr` with zero syntactic or precedence ambiguity.
// =============================================================================

#include "parser/ast.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>

namespace rocksql::ast {
namespace {

// Escapes a SQL single-quoted string literal (`'` -> `''`).
std::string FormatSqlStringLiteral(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 2);
  out.push_back('\'');
  for (char ch : s) {
    if (ch == '\'') {
      out.push_back('\'');
    }
    out.push_back(ch);
  }
  out.push_back('\'');
  return out;
}

// Returns true when `ident` is a PostgreSQL reserved / type-function keyword
// that must be double-quoted to avoid syntax errors when re-parsed via
// `Parser::ParseExpr` (e.g. column named `"order"`, `"user"`, `"default"`).
bool IsReservedSqlKeyword(std::string_view ident) noexcept {
  static constexpr std::string_view kKeywords[] = {
      "all",
      "analyse",
      "analyze",
      "and",
      "any",
      "array",
      "as",
      "asc",
      "asymmetric",
      "authorization",
      "between",
      "binary",
      "both",
      "case",
      "cast",
      "check",
      "collate",
      "collation",
      "column",
      "concurrently",
      "constraint",
      "create",
      "cross",
      "current_catalog",
      "current_date",
      "current_role",
      "current_schema",
      "current_time",
      "current_timestamp",
      "current_user",
      "default",
      "deferrable",
      "desc",
      "distinct",
      "do",
      "else",
      "end",
      "except",
      "false",
      "fetch",
      "for",
      "foreign",
      "freeze",
      "from",
      "full",
      "grant",
      "group",
      "having",
      "ilike",
      "in",
      "initially",
      "inner",
      "intersect",
      "into",
      "is",
      "isnull",
      "join",
      "lateral",
      "leading",
      "left",
      "like",
      "limit",
      "localtime",
      "localtimestamp",
      "natural",
      "not",
      "notnull",
      "null",
      "offset",
      "on",
      "only",
      "or",
      "order",
      "outer",
      "overlaps",
      "placing",
      "primary",
      "references",
      "returning",
      "right",
      "select",
      "session_user",
      "similar",
      "some",
      "symmetric",
      "system_user",
      "table",
      "tablesample",
      "then",
      "to",
      "trailing",
      "true",
      "union",
      "unique",
      "user",
      "using",
      "variadic",
      "verbose",
      "when",
      "where",
      "window",
      "with",
  };
  for (std::string_view kw : kKeywords) {
    if (ident == kw) {
      return true;
    }
  }
  return false;
}

// Formats a SQL identifier, double-quoting (`"` -> `""`) whenever it contains
// uppercase letters, punctuation, spaces, begins with a digit, or matches a
// reserved SQL keyword so re-parsing preserves the exact normalized name.
std::string FormatSqlIdentifier(std::string_view ident) {
  bool needs_quotes = ident.empty() || IsReservedSqlKeyword(ident);
  if (!needs_quotes) {
    const char first = ident.front();
    if ((first < 'a' || first > 'z') && first != '_') {
      needs_quotes = true;
    }
    for (char ch : ident) {
      if ((ch < 'a' || ch > 'z') && (ch < '0' || ch > '9') && ch != '_') {
        needs_quotes = true;
        break;
      }
    }
  }
  if (!needs_quotes) {
    return std::string(ident);
  }

  std::string out;
  out.reserve(ident.size() + 2);
  out.push_back('"');
  for (char ch : ident) {
    if (ch == '"') {
      out.push_back('"');
    }
    out.push_back(ch);
  }
  out.push_back('"');
  return out;
}

}  // namespace

std::string FormatLogicalTypeSql(const LogicalType& t) {
  switch (t.id) {
    case TypeId::BOOLEAN:
      return "boolean";
    case TypeId::INT4:
      return "integer";
    case TypeId::INT8:
      return "bigint";
    case TypeId::FLOAT8:
      return "double precision";
    case TypeId::TEXT:
      return "text";
    case TypeId::NUMERIC:
      if (t.precision > 0) {
        return "numeric(" + std::to_string(t.precision) + "," +
               std::to_string(t.scale) + ")";
      }
      return "numeric";
    case TypeId::DATE:
      return "date";
    case TypeId::TIMESTAMP:
      return "timestamp";
    case TypeId::TIMESTAMPTZ:
      return "timestamp with time zone";
    case TypeId::INTERVAL:
      return "interval";
    case TypeId::UUID:
      return "uuid";
    case TypeId::BYTEA:
      return "bytea";
    case TypeId::JSONB:
      return "jsonb";
    case TypeId::JSONPATH:
      return "jsonpath";
    case TypeId::VECTOR:
      return (t.vector_dim > 0)
                 ? ("vector(" + std::to_string(t.vector_dim) + ")")
                 : "vector";
    case TypeId::GEOMETRY: {
      const GeometrySubtype sub = t.GeomSubtype();
      const int32_t srid = t.GeomSrid();
      if (sub == GeometrySubtype::ANY && srid == 0) {
        return "geometry";
      }
      if (srid == 0) {
        return "geometry(" + std::string(GeometrySubtypeName(sub)) + ")";
      }
      return "geometry(" + std::string(GeometrySubtypeName(sub)) + "," +
             std::to_string(srid) + ")";
    }
    case TypeId::ARRAY:
      return FormatLogicalTypeSql(t.ArrayElemType()) + "[]";
    case TypeId::STRUCT: {
      const auto* info = t.GetStructInfo();
      if (info != nullptr && !info->type_name.empty()) {
        return FormatSqlIdentifier(info->type_name);
      }
      return "record";
    }
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return "text";
  }
  return "text";
}

namespace {

std::string FormatTypeRefSql(const TypeRef& ref) {
  if (ref.IsResolved()) {
    return FormatLogicalTypeSql(*ref.resolved);
  }
  std::string type_sql;
  if (!ref.schema_name.empty()) {
    type_sql += FormatSqlIdentifier(ref.schema_name) + ".";
  }
  type_sql += FormatSqlIdentifier(ref.type_name);
  for (uint8_t d = 0; d < ref.array_dims; ++d) {
    type_sql += "[]";
  }
  return type_sql;
}

std::string FormatOrderByClause(const std::vector<OrderByItem>& order_by) {
  std::string out = "ORDER BY ";
  for (size_t i = 0; i < order_by.size(); ++i) {
    if (i > 0) {
      out += ", ";
    }
    out += order_by[i].expr ? FormatExpr(*order_by[i].expr) : "NULL";
    out += order_by[i].is_desc ? " DESC" : " ASC";
    if (order_by[i].nulls_first.has_value()) {
      out += *order_by[i].nulls_first ? " NULLS FIRST" : " NULLS LAST";
    }
  }
  return out;
}

std::string FormatJsonFormatClause(JsonFormatKind fmt) {
  switch (fmt) {
    case JsonFormatKind::JSON:
      return " FORMAT JSON";
    case JsonFormatKind::DEFAULT:
      return "";
  }
  return "";
}

std::string FormatJsonReturningClause(const std::optional<TypeRef>& ret_type,
                                      JsonFormatKind ret_fmt) {
  if (!ret_type.has_value()) {
    return "";
  }
  return " RETURNING " + FormatTypeRefSql(*ret_type) +
         FormatJsonFormatClause(ret_fmt);
}

std::string FormatJsonBehaviorClause(const JsonBehaviorClause& beh,
                                     std::string_view suffix) {
  switch (beh.kind) {
    case JsonBehaviorKind::UNSPEC:
      return "";
    case JsonBehaviorKind::NULL_VAL:
      return " NULL " + std::string(suffix);
    case JsonBehaviorKind::ERROR_VAL:
      return " ERROR " + std::string(suffix);
    case JsonBehaviorKind::EMPTY_ARRAY:
      return " EMPTY ARRAY " + std::string(suffix);
    case JsonBehaviorKind::EMPTY_OBJECT:
      return " EMPTY OBJECT " + std::string(suffix);
    case JsonBehaviorKind::TRUE_VAL:
      return " TRUE " + std::string(suffix);
    case JsonBehaviorKind::FALSE_VAL:
      return " FALSE " + std::string(suffix);
    case JsonBehaviorKind::UNKNOWN_VAL:
      return " UNKNOWN " + std::string(suffix);
    case JsonBehaviorKind::DEFAULT_EXPR:
      return " DEFAULT " +
             (beh.default_expr ? FormatExpr(*beh.default_expr) : "NULL") + " " +
             std::string(suffix);
  }
  return "";
}

std::string FormatLiteralValue(const Value& val) {
  if (val.IsNull()) {
    if (val.Type().id == TypeId::SQL_NULL || val.Type().id == TypeId::INVALID) {
      return "NULL";
    }
    if (val.Type().id == TypeId::STRUCT) {
      const auto* info = val.Type().GetStructInfo();
      if (info == nullptr || info->type_name.empty()) {
        return "NULL";
      }
    }
    return "CAST(NULL AS " + FormatLogicalTypeSql(val.Type()) + ")";
  }

  switch (val.Type().id) {
    case TypeId::BOOLEAN:
      return val.GetBool() ? "true" : "false";

    case TypeId::INT4: {
      const int32_t v = val.GetInt4();
      return (v < 0) ? ("(" + std::to_string(v) + ")") : std::to_string(v);
    }

    case TypeId::INT8: {
      const int64_t v = val.GetInt8();
      if (v == std::numeric_limits<int64_t>::min()) {
        return "CAST('-9223372036854775808' AS bigint)";
      }
      return (v < 0) ? ("(" + std::to_string(v) + ")") : std::to_string(v);
    }

    case TypeId::FLOAT8: {
      const double d = val.GetFloat8();
      if (std::isnan(d)) {
        return "CAST('NaN' AS double precision)";
      }
      if (std::isinf(d)) {
        return (d < 0) ? "CAST('-Infinity' AS double precision)"
                       : "CAST('Infinity' AS double precision)";
      }
      std::string text = val.ToPgText();
      if (text.find('.') == std::string::npos &&
          text.find('e') == std::string::npos &&
          text.find('E') == std::string::npos) {
        text += ".0";
      }
      return (d < 0) ? ("(" + text + ")") : text;
    }

    case TypeId::TEXT:
      return FormatSqlStringLiteral(val.GetText());

    case TypeId::NUMERIC:
      return "CAST(" + FormatSqlStringLiteral(val.ToPgText()) + " AS " +
             FormatLogicalTypeSql(val.Type()) + ")";

    case TypeId::DATE:
      return "CAST(" + FormatSqlStringLiteral(val.ToPgText()) + " AS date)";

    case TypeId::TIMESTAMP:
      return "CAST(" + FormatSqlStringLiteral(val.ToPgText()) +
             " AS timestamp)";

    case TypeId::TIMESTAMPTZ:
      return "CAST(" + FormatSqlStringLiteral(val.ToPgText()) +
             " AS timestamp with time zone)";

    case TypeId::INTERVAL:
      return "CAST(" + FormatSqlStringLiteral(val.ToPgText()) + " AS interval)";

    case TypeId::UUID:
      return "CAST(" + FormatSqlStringLiteral(val.ToPgText()) + " AS uuid)";

    case TypeId::BYTEA:
      return "CAST(" + FormatSqlStringLiteral(val.ToPgText()) + " AS bytea)";

    case TypeId::JSONB:
      return "CAST(" + FormatSqlStringLiteral(val.ToPgText()) + " AS jsonb)";

    case TypeId::JSONPATH:
      return "CAST(" + FormatSqlStringLiteral(val.ToPgText()) + " AS jsonpath)";

    case TypeId::VECTOR:
    case TypeId::GEOMETRY:
      return "CAST(" + FormatSqlStringLiteral(val.ToPgText()) + " AS " +
             FormatLogicalTypeSql(val.Type()) + ")";

    case TypeId::ARRAY:
      return "CAST(" + FormatSqlStringLiteral(val.ToPgText()) + " AS " +
             FormatLogicalTypeSql(val.Type()) + ")";

    case TypeId::STRUCT: {
      const auto* info = val.Type().GetStructInfo();
      if (info == nullptr || info->type_name.empty()) {
        std::string out = "ROW(";
        const auto& fields = val.GetStruct();
        for (size_t i = 0; i < fields.size(); ++i) {
          if (i > 0)
            out += ", ";
          out += FormatLiteralValue(fields[i]);
        }
        out.push_back(')');
        return out;
      }
      return "CAST(" + FormatSqlStringLiteral(val.ToPgText()) + " AS " +
             FormatLogicalTypeSql(val.Type()) + ")";
    }

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return "NULL";
  }
  return "NULL";
}

std::string_view BinaryOpSql(BinaryOp op) noexcept {
  switch (op) {
    case BinaryOp::ADD:
      return "+";
    case BinaryOp::SUB:
      return "-";
    case BinaryOp::MUL:
      return "*";
    case BinaryOp::DIV:
      return "/";
    case BinaryOp::MOD:
      return "%";
    case BinaryOp::EQ:
      return "=";
    case BinaryOp::NEQ:
      return "<>";
    case BinaryOp::LT:
      return "<";
    case BinaryOp::LE:
      return "<=";
    case BinaryOp::GT:
      return ">";
    case BinaryOp::GE:
      return ">=";
    case BinaryOp::CONCAT:
      return "||";
    case BinaryOp::LIKE:
      return "LIKE";
    case BinaryOp::ILIKE:
      return "ILIKE";
    case BinaryOp::REGEX_MATCH:
      return "~";
    case BinaryOp::REGEX_NOT_MATCH:
      return "!~";
    case BinaryOp::REGEX_IMATCH:
      return "~*";
    case BinaryOp::REGEX_NOT_IMATCH:
      return "!~*";
    case BinaryOp::IS_DISTINCT_FROM:
      return "IS DISTINCT FROM";
    case BinaryOp::IS_NOT_DISTINCT_FROM:
      return "IS NOT DISTINCT FROM";
    case BinaryOp::JSON_GET:
      return "->";
    case BinaryOp::JSON_GET_TEXT:
      return "->>";
    case BinaryOp::JSON_PATH:
      return "#>";
    case BinaryOp::JSON_PATH_TEXT:
      return "#>>";
    case BinaryOp::JSON_CONTAINS:
      return "@>";
    case BinaryOp::JSON_CONTAINED_BY:
      return "<@";
    case BinaryOp::JSON_EXISTS:
      return "?";
    case BinaryOp::JSON_EXISTS_ANY:
      return "?|";
    case BinaryOp::JSON_EXISTS_ALL:
      return "?&";
    case BinaryOp::JSON_DELETE_PATH:
      return "#-";
    case BinaryOp::JSON_PATH_EXISTS:
      return "@?";
    case BinaryOp::JSON_PATH_MATCH:
      return "@@";
    case BinaryOp::OVERLAPS:
      return "&&";
    case BinaryOp::VEC_L2_DIST:
      return "<->";
    case BinaryOp::VEC_COSINE_DIST:
      return "<=>";
    case BinaryOp::VEC_NEG_IP:
      return "<#>";
    case BinaryOp::TEXT_BM25_MATCH:
      return "@@@";
  }
  return "=";
}

}  // namespace

std::string FormatExpr(const Expr& expr) {
  switch (expr.kind) {
    case ExprKind::LITERAL: {
      const auto& e = static_cast<const LiteralExpr&>(expr);
      return FormatLiteralValue(e.value);
    }

    case ExprKind::PARAM: {
      const auto& e = static_cast<const ParamExpr&>(expr);
      return "$" + std::to_string(e.param_idx);
    }

    case ExprKind::COLUMN_REF: {
      const auto& e = static_cast<const ColumnRefExpr&>(expr);
      if (!e.parts.empty()) {
        std::string out;
        for (size_t i = 0; i < e.parts.size(); ++i) {
          if (i > 0)
            out.push_back('.');
          out += FormatSqlIdentifier(e.parts[i]);
        }
        return out;
      }
      std::string out;
      if (!e.schema_name.empty()) {
        out += FormatSqlIdentifier(e.schema_name) + ".";
      }
      if (!e.table_name.empty()) {
        out += FormatSqlIdentifier(e.table_name) + ".";
      }
      out += FormatSqlIdentifier(e.column_name);
      return out;
    }

    case ExprKind::UNARY_OP: {
      const auto& e = static_cast<const UnaryOpExpr&>(expr);
      const std::string inner = e.arg ? FormatExpr(*e.arg) : "NULL";
      return (e.op == UnaryOp::MINUS) ? ("(-(" + inner + "))")
                                      : ("(+(" + inner + "))");
    }

    case ExprKind::BINARY_OP: {
      const auto& e = static_cast<const BinaryOpExpr&>(expr);
      const std::string lhs = e.left ? FormatExpr(*e.left) : "NULL";
      const std::string rhs = e.right ? FormatExpr(*e.right) : "NULL";
      return "(" + lhs + " " + std::string(BinaryOpSql(e.op)) + " " + rhs + ")";
    }

    case ExprKind::BOOL_OP: {
      const auto& e = static_cast<const BoolOpExpr&>(expr);
      if (e.op == BoolOp::NOT) {
        const std::string inner =
            (!e.args.empty() && e.args[0]) ? FormatExpr(*e.args[0]) : "NULL";
        return "(NOT " + inner + ")";
      }
      const std::string sep = (e.op == BoolOp::AND) ? " AND " : " OR ";
      std::string out = "(";
      for (size_t i = 0; i < e.args.size(); ++i) {
        if (i > 0) {
          out += sep;
        }
        out += e.args[i] ? FormatExpr(*e.args[i]) : "NULL";
      }
      out += ')';
      return out;
    }

    case ExprKind::NULL_TEST: {
      const auto& e = static_cast<const NullTestExpr&>(expr);
      const std::string inner = e.arg ? FormatExpr(*e.arg) : "NULL";
      return "(" + inner +
             ((e.test_kind == NullTestKind::IS_NULL) ? " IS NULL)"
                                                     : " IS NOT NULL)");
    }

    case ExprKind::TYPE_CAST: {
      const auto& e = static_cast<const TypeCastExpr&>(expr);
      const std::string inner = e.arg ? FormatExpr(*e.arg) : "NULL";
      if (e.is_regclass) {
        return "(" + inner + ")::regclass";
      }
      if (e.is_regtype) {
        return "(" + inner + ")::regtype";
      }
      return "CAST(" + inner + " AS " + FormatTypeRefSql(e.type_ref) + ")";
    }

    case ExprKind::STAR: {
      const auto& e = static_cast<const StarExpr&>(expr);
      std::string out;
      if (!e.parts.empty()) {
        for (const std::string& p : e.parts) {
          out += FormatSqlIdentifier(p) + ".";
        }
        out += '*';
        return out;
      }
      if (!e.schema_name.empty()) {
        out += FormatSqlIdentifier(e.schema_name) + ".";
      }
      if (!e.table_name.empty()) {
        out += FormatSqlIdentifier(e.table_name) + ".";
      }
      out += '*';
      return out;
    }

    case ExprKind::CASE: {
      const auto& e = static_cast<const CaseExpr&>(expr);
      std::string out = "(CASE";
      if (e.arg != nullptr) {
        out += " " + FormatExpr(*e.arg);
      }
      for (const CaseWhen& w : e.whens) {
        out += " WHEN " + (w.cond ? FormatExpr(*w.cond) : "NULL");
        out += " THEN " + (w.result ? FormatExpr(*w.result) : "NULL");
      }
      if (e.else_expr != nullptr) {
        out += " ELSE " + FormatExpr(*e.else_expr);
      }
      out += " END)";
      return out;
    }

    case ExprKind::COALESCE: {
      const auto& e = static_cast<const CoalesceExpr&>(expr);
      std::string out = "COALESCE(";
      for (size_t i = 0; i < e.args.size(); ++i) {
        if (i > 0) {
          out += ", ";
        }
        out += e.args[i] ? FormatExpr(*e.args[i]) : "NULL";
      }
      out += ')';
      return out;
    }

    case ExprKind::FUNC_CALL: {
      const auto& e = static_cast<const FuncCallExpr&>(expr);

      // Deparse parser-synthesized internal array/struct helpers back into
      // standard PostgreSQL SQL syntax so `CHECK`/`DEFAULT` expressions
      // round-trip cleanly through `Parser::ParseExpr` and `pg_get_constraintdef`
      // never leaks internal `__*` helper names (never rewriting user-typed
      // calls where `e.is_internal_op == false`).
      if (e.is_internal_op && e.func_name == "__array_subscript" &&
          e.args.size() == 2 && e.args[0] != nullptr && e.args[1] != nullptr) {
        const std::string base = FormatExpr(*e.args[0]);
        const std::string idx = FormatExpr(*e.args[1]);
        if (e.args[0]->kind == ExprKind::COLUMN_REF) {
          return base + "[" + idx + "]";
        }
        return "(" + base + ")[" + idx + "]";
      }

      if (e.is_internal_op && e.func_name == "__array_slice" &&
          e.args.size() == 3 && e.args[0] != nullptr) {
        const std::string base = FormatExpr(*e.args[0]);
        const bool lo_omitted =
            (e.args[1] == nullptr) ||
            (e.args[1]->kind == ExprKind::LITERAL &&
             static_cast<const LiteralExpr&>(*e.args[1]).value.IsNull());
        const bool hi_omitted =
            (e.args[2] == nullptr) ||
            (e.args[2]->kind == ExprKind::LITERAL &&
             static_cast<const LiteralExpr&>(*e.args[2]).value.IsNull());
        const std::string lo = lo_omitted ? "" : FormatExpr(*e.args[1]);
        const std::string hi = hi_omitted ? "" : FormatExpr(*e.args[2]);
        if (e.args[0]->kind == ExprKind::COLUMN_REF) {
          return base + "[" + lo + ":" + hi + "]";
        }
        return "(" + base + ")[" + lo + ":" + hi + "]";
      }

      if (e.is_internal_op && e.func_name == "__struct_field_by_name" &&
          e.args.size() == 2 && e.args[0] != nullptr && e.args[1] != nullptr &&
          e.args[1]->kind == ExprKind::LITERAL) {
        const auto& fld = static_cast<const LiteralExpr&>(*e.args[1]);
        if (!fld.value.IsNull() && fld.value.Type().id == TypeId::TEXT) {
          return "(" + FormatExpr(*e.args[0]) + ")." +
                 FormatSqlIdentifier(fld.value.GetText());
        }
      }

      if (e.is_internal_op && e.func_name == "__struct_star" &&
          e.args.size() == 1 && e.args[0] != nullptr) {
        return "(" + FormatExpr(*e.args[0]) + ").*";
      }

      if (e.is_internal_op &&
          (e.func_name == "__make_array" || e.func_name == "__make_pg_array")) {
        std::string out = "ARRAY[";
        for (size_t i = 0; i < e.args.size(); ++i) {
          if (i > 0) {
            out += ", ";
          }
          if (i < e.arg_names.size() && !e.arg_names[i].empty()) {
            out += FormatSqlIdentifier(e.arg_names[i]) + " := ";
          }
          out += e.args[i] ? FormatExpr(*e.args[i]) : "NULL";
        }
        out += ']';
        return out;
      }

      if (e.is_internal_op &&
          (e.func_name == "__row_expr" || e.func_name == "__make_struct")) {
        std::string out = "ROW(";
        for (size_t i = 0; i < e.args.size(); ++i) {
          if (i > 0) {
            out += ", ";
          }
          if (i < e.arg_names.size() && !e.arg_names[i].empty()) {
            out += FormatSqlIdentifier(e.arg_names[i]) + " := ";
          }
          out += e.args[i] ? FormatExpr(*e.args[i]) : "NULL";
        }
        out += ')';
        return out;
      }

      if (e.is_internal_op &&
          (e.func_name == "__array_op_any" ||
           e.func_name == "__array_op_all") &&
          e.args.size() == 3 && e.args[0] != nullptr && e.args[1] != nullptr &&
          e.args[2] != nullptr && e.args[0]->kind == ExprKind::LITERAL) {
        const auto& op_lit = static_cast<const LiteralExpr&>(*e.args[0]);
        if (!op_lit.value.IsNull() && op_lit.value.Type().id == TypeId::TEXT) {
          const char* quant = (e.func_name == "__array_op_any") ? "ANY" : "ALL";
          return "(" + FormatExpr(*e.args[1]) + " " + op_lit.value.GetText() +
                 " " + quant + " (" + FormatExpr(*e.args[2]) + "))";
        }
      }

      // SQL-standard niladic `SQLValueFunction` keywords (`CURRENT_TIMESTAMP`,
      // `CURRENT_DATE`, `LOCALTIMESTAMP`, etc.) are rejected by PostgreSQL's
      // grammar if followed by empty parentheses `()`. Emit bare keyword form
      // whenever they have zero arguments and no window/filter clauses.
      if (e.args.empty() && !e.agg_star && !e.agg_distinct &&
          e.agg_filter == nullptr && e.over == nullptr &&
          (e.func_name == "current_date" ||
           e.func_name == "current_timestamp" ||
           e.func_name == "localtimestamp" || e.func_name == "current_time" ||
           e.func_name == "localtime" || e.func_name == "current_user" ||
           e.func_name == "session_user" || e.func_name == "current_catalog")) {
        return e.func_name;
      }

      std::string out = e.func_name + "(";
      if (e.agg_star) {
        out += '*';
      } else {
        if (e.agg_distinct) {
          out += "DISTINCT ";
        }
        for (size_t i = 0; i < e.args.size(); ++i) {
          if (i > 0) {
            out += ", ";
          }
          if (i < e.arg_names.size() && !e.arg_names[i].empty()) {
            out += FormatSqlIdentifier(e.arg_names[i]) + " := ";
          }
          out += e.args[i] ? FormatExpr(*e.args[i]) : "NULL";
        }
        if (!e.agg_order.empty()) {
          if (!e.args.empty()) {
            out += ' ';
          }
          out += FormatOrderByClause(e.agg_order);
        }
      }
      out += ')';
      if (e.agg_filter != nullptr) {
        out += " FILTER (WHERE " + FormatExpr(*e.agg_filter) + ")";
      }
      if (e.over != nullptr) {
        const WindowDef& w = *e.over;
        const std::string& wref = !w.ref_name.empty() ? w.ref_name : w.name;
        const bool bare_ref = !wref.empty() && w.ref_name.empty() &&
                              w.partition_by.empty() && w.order_by.empty() &&
                              (!w.frame.has_value() || w.frame->is_default);
        if (bare_ref) {
          out += " OVER " + FormatSqlIdentifier(wref);
        } else {
          out += " OVER (";
          bool need_space = false;
          if (!wref.empty()) {
            out += FormatSqlIdentifier(wref);
            need_space = true;
          }
          if (!w.partition_by.empty()) {
            if (need_space)
              out += ' ';
            out += "PARTITION BY ";
            for (size_t i = 0; i < w.partition_by.size(); ++i) {
              if (i > 0)
                out += ", ";
              out +=
                  w.partition_by[i] ? FormatExpr(*w.partition_by[i]) : "NULL";
            }
            need_space = true;
          }
          if (!w.order_by.empty()) {
            if (need_space)
              out += ' ';
            out += "ORDER BY ";
            for (size_t i = 0; i < w.order_by.size(); ++i) {
              if (i > 0)
                out += ", ";
              out +=
                  w.order_by[i].expr ? FormatExpr(*w.order_by[i].expr) : "NULL";
              out += w.order_by[i].is_desc ? " DESC" : " ASC";
              if (w.order_by[i].nulls_first.has_value()) {
                out +=
                    *w.order_by[i].nulls_first ? " NULLS FIRST" : " NULLS LAST";
              }
            }
            need_space = true;
          }
          if (w.frame.has_value() && !w.frame->is_default) {
            if (need_space)
              out += ' ';
            const WindowFrame& f = *w.frame;
            out +=
                (f.mode == WindowFrameMode::ROWS)
                    ? "ROWS BETWEEN "
                    : ((f.mode == WindowFrameMode::GROUPS) ? "GROUPS BETWEEN "
                                                           : "RANGE BETWEEN ");
            auto fmt_bound = [](const WindowFrameBound& b) -> std::string {
              switch (b.kind) {
                case WindowFrameBoundKind::UNBOUNDED_PRECEDING:
                  return "UNBOUNDED PRECEDING";
                case WindowFrameBoundKind::OFFSET_PRECEDING:
                  return (b.offset ? FormatExpr(*b.offset) : "0") +
                         " PRECEDING";
                case WindowFrameBoundKind::CURRENT_ROW:
                  return "CURRENT ROW";
                case WindowFrameBoundKind::OFFSET_FOLLOWING:
                  return (b.offset ? FormatExpr(*b.offset) : "0") +
                         " FOLLOWING";
                case WindowFrameBoundKind::UNBOUNDED_FOLLOWING:
                  return "UNBOUNDED FOLLOWING";
              }
              return "CURRENT ROW";
            };
            out += fmt_bound(f.start) + " AND " + fmt_bound(f.end);
            if (f.exclude == WindowFrameExclude::CURRENT_ROW) {
              out += " EXCLUDE CURRENT ROW";
            } else if (f.exclude == WindowFrameExclude::GROUP) {
              out += " EXCLUDE GROUP";
            } else if (f.exclude == WindowFrameExclude::TIES) {
              out += " EXCLUDE TIES";
            }
          }
          out += ')';
        }
      }
      return out;
    }

    case ExprKind::GROUPING_FUNC: {
      const auto& e = static_cast<const GroupingFuncExpr&>(expr);
      std::string out = "GROUPING(";
      for (size_t i = 0; i < e.args.size(); ++i) {
        if (i > 0) {
          out += ", ";
        }
        out += e.args[i] ? FormatExpr(*e.args[i]) : "NULL";
      }
      out += ')';
      return out;
    }

    case ExprKind::SUBQUERY:
      return "(<subquery>)";

    case ExprKind::DEFAULT_VALUE:
      return "DEFAULT";

    case ExprKind::JSON_QUERY: {
      const auto& e = static_cast<const JsonQueryExpr&>(expr);
      std::string out;
      switch (e.op) {
        case JsonQueryOp::EXISTS:
          out = "JSON_EXISTS(";
          break;
        case JsonQueryOp::VALUE:
          out = "JSON_VALUE(";
          break;
        case JsonQueryOp::QUERY:
          out = "JSON_QUERY(";
          break;
      }
      out += e.context_expr ? FormatExpr(*e.context_expr) : "NULL";
      out += FormatJsonFormatClause(e.context_format);
      out += ", ";
      out += e.path_expr ? FormatExpr(*e.path_expr) : "''";

      if (!e.passing.empty()) {
        out += " PASSING ";
        for (size_t i = 0; i < e.passing.size(); ++i) {
          if (i > 0) {
            out += ", ";
          }
          out += e.passing[i].expr ? FormatExpr(*e.passing[i].expr) : "NULL";
          out += FormatJsonFormatClause(e.passing[i].format);
          out += " AS " + FormatSqlIdentifier(e.passing[i].name);
        }
      }

      if (e.op != JsonQueryOp::EXISTS) {
        out += FormatJsonReturningClause(e.returning_type, e.returning_format);
      }

      if (e.op == JsonQueryOp::QUERY) {
        switch (e.wrapper) {
          case JsonWrapperKind::UNSPEC:
            break;
          case JsonWrapperKind::NONE:
            out += " WITHOUT WRAPPER";
            break;
          case JsonWrapperKind::CONDITIONAL:
            out += " WITH CONDITIONAL WRAPPER";
            break;
          case JsonWrapperKind::UNCONDITIONAL:
            out += " WITH UNCONDITIONAL WRAPPER";
            break;
        }
        switch (e.quotes) {
          case JsonQuotesKind::UNSPEC:
            break;
          case JsonQuotesKind::KEEP:
            out += " KEEP QUOTES";
            break;
          case JsonQuotesKind::OMIT:
            out += " OMIT QUOTES";
            break;
        }
      }

      out += FormatJsonBehaviorClause(e.on_empty, "ON EMPTY");
      out += FormatJsonBehaviorClause(e.on_error, "ON ERROR");
      out += ')';
      return out;
    }

    case ExprKind::JSON_OBJECT: {
      const auto& e = static_cast<const JsonObjectExpr&>(expr);
      std::string out = "JSON_OBJECT(";
      for (size_t i = 0; i < e.pairs.size(); ++i) {
        if (i > 0) {
          out += ", ";
        }
        out += e.pairs[i].key_expr ? FormatExpr(*e.pairs[i].key_expr) : "NULL";
        out += ": ";
        out += e.pairs[i].val_expr ? FormatExpr(*e.pairs[i].val_expr) : "NULL";
        out += FormatJsonFormatClause(e.pairs[i].val_format);
      }
      if (!e.pairs.empty()) {
        out += e.absent_on_null ? " ABSENT ON NULL" : " NULL ON NULL";
        out += e.unique_keys ? " WITH UNIQUE KEYS" : " WITHOUT UNIQUE KEYS";
      }
      out += FormatJsonReturningClause(e.returning_type, e.returning_format);
      out += ')';
      return out;
    }

    case ExprKind::JSON_ARRAY: {
      const auto& e = static_cast<const JsonArrayExpr&>(expr);
      std::string out = "JSON_ARRAY(";
      for (size_t i = 0; i < e.elems.size(); ++i) {
        if (i > 0) {
          out += ", ";
        }
        out += e.elems[i].expr ? FormatExpr(*e.elems[i].expr) : "NULL";
        out += FormatJsonFormatClause(e.elems[i].format);
      }
      if (!e.elems.empty()) {
        out += e.absent_on_null ? " ABSENT ON NULL" : " NULL ON NULL";
      }
      out += FormatJsonReturningClause(e.returning_type, e.returning_format);
      out += ')';
      return out;
    }

    case ExprKind::JSON_PARSE: {
      const auto& e = static_cast<const JsonParseExpr&>(expr);
      std::string out = "JSON(";
      out += e.expr ? FormatExpr(*e.expr) : "NULL";
      out += FormatJsonFormatClause(e.format);
      out += e.unique_keys ? " WITH UNIQUE KEYS" : " WITHOUT UNIQUE KEYS";
      out += FormatJsonReturningClause(e.returning_type, e.returning_format);
      out += ')';
      return out;
    }

    case ExprKind::JSON_SCALAR: {
      const auto& e = static_cast<const JsonScalarExpr&>(expr);
      return "JSON_SCALAR(" + (e.expr ? FormatExpr(*e.expr) : "NULL") + ")";
    }

    case ExprKind::JSON_SERIALIZE: {
      const auto& e = static_cast<const JsonSerializeExpr&>(expr);
      std::string out = "JSON_SERIALIZE(";
      out += e.expr ? FormatExpr(*e.expr) : "NULL";
      out += FormatJsonFormatClause(e.format);
      if (e.returning_type.has_value()) {
        out += " RETURNING " + FormatTypeRefSql(*e.returning_type);
      }
      out += ')';
      return out;
    }

    case ExprKind::JSON_IS_PREDICATE: {
      const auto& e = static_cast<const JsonIsPredicateExpr&>(expr);
      std::string out = "(";
      out += e.expr ? FormatExpr(*e.expr) : "NULL";
      out += FormatJsonFormatClause(e.format);
      out += " IS JSON";
      switch (e.item_type) {
        case 1:
          out += " ARRAY";
          break;
        case 2:
          out += " OBJECT";
          break;
        case 3:
          out += " SCALAR";
          break;
        default:
          out += " VALUE";
          break;
      }
      if (e.unique_keys) {
        out += " WITH UNIQUE KEYS";
      }
      out += ')';
      return out;
    }

    case ExprKind::JSON_OBJECTAGG: {
      const auto& e = static_cast<const JsonObjectAggExpr&>(expr);
      std::string out = "JSON_OBJECTAGG(";
      out += e.key_expr ? FormatExpr(*e.key_expr) : "NULL";
      out += ": ";
      out += e.val_expr ? FormatExpr(*e.val_expr) : "NULL";
      out += FormatJsonFormatClause(e.val_format);
      if (!e.agg_order.empty()) {
        out += ' ' + FormatOrderByClause(e.agg_order);
      }
      out += e.absent_on_null ? " ABSENT ON NULL" : " NULL ON NULL";
      out += e.unique_keys ? " WITH UNIQUE KEYS" : " WITHOUT UNIQUE KEYS";
      out += FormatJsonReturningClause(e.returning_type, e.returning_format);
      out += ')';
      if (e.agg_filter != nullptr) {
        out += " FILTER (WHERE " + FormatExpr(*e.agg_filter) + ")";
      }
      return out;
    }

    case ExprKind::JSON_ARRAYAGG: {
      const auto& e = static_cast<const JsonArrayAggExpr&>(expr);
      std::string out = "JSON_ARRAYAGG(";
      out += e.arg_expr ? FormatExpr(*e.arg_expr) : "NULL";
      out += FormatJsonFormatClause(e.arg_format);
      if (!e.agg_order.empty()) {
        out += ' ' + FormatOrderByClause(e.agg_order);
      }
      out += e.absent_on_null ? " ABSENT ON NULL" : " NULL ON NULL";
      out += FormatJsonReturningClause(e.returning_type, e.returning_format);
      out += ')';
      if (e.agg_filter != nullptr) {
        out += " FILTER (WHERE " + FormatExpr(*e.agg_filter) + ")";
      }
      return out;
    }
  }
  return "NULL";
}

}  // namespace rocksql::ast
