// =============================================================================
// parser/parser.cpp — `libpg-query` JSON Parse Tree -> Internal AST Converter
// =============================================================================
//
// `libpg-query` parses SQL using PostgreSQL's real C lexer/Bison grammar and
// serializes the raw parse tree via protobuf-to-JSON. Two critical quirks of
// that encoding drive this converter's design:
//
//   1. Protobuf-JSON Default Omission:
//      Protobuf omits scalar fields equal to their type default (`0`, `false`,
//      `""`) and empty repeated arrays. Consequently:
//        - `0` integer literal -> `{"A_Const": {"ival": {}}}`
//        - `""` string literal -> `{"A_Const": {"sval": {}}}`
//        - `false` boolean     -> `{"A_Const": {"boolval": {}}}`
//        - Missing `"stmts"`, `"if_not_exists"`, `"missing_ok"`, `"schemaname"`,
//          `"aliasname"`, `"fromClause"`, etc. all mean empty / false.
//      Every JSON getter in this file treats missing keys as protobuf defaults
//      rather than assuming keys are always materialized.
//
//   2. Literal Promotion & Unary Negation Boundaries:
//      PostgreSQL's scanner treats integers outside `int32_t` as `FCONST`
//      (`Float` node with string `"fval"`). When `A_Const` has `fval`:
//        - If `fval` contains no decimal point or exponent and parses cleanly as
//          `int64_t`, RockSQL emits an `INT8` literal.
//        - Otherwise it emits a `FLOAT8` literal (returning `22003` if even
//          IEEE-754 `double` overflows).
//      PostgreSQL's grammar usually folds `-42` and `-9223372036854775808`
//      directly into `A_Const`, but expressions like `-(42)` or `-col` emit an
//      `A_Expr` unary `"-"` node (`lexpr` absent, `rexpr` present). We handle
//      both `A_Const` and unary `A_Expr` uniformly (and fold unary `"-"` over
//      `"9223372036854775808"` cleanly to `INT64_MIN`).
// =============================================================================

#include "parser/parser.hpp"

#include <pg_query.h>

#include <cstdint>
#include <exception>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

namespace rocksql {
namespace {

using nlohmann::json;

// RAII guard guaranteeing `pg_query_free_parse_result` runs on every exit path.
struct PgParseResultGuard {
  PgQueryParseResult result{};

  explicit PgParseResultGuard(const char* sql) noexcept
      : result(pg_query_parse(sql)) {}

  ~PgParseResultGuard() { pg_query_free_parse_result(result); }

  PgParseResultGuard(const PgParseResultGuard&) = delete;
  PgParseResultGuard& operator=(const PgParseResultGuard&) = delete;
};

// --- Safe Protobuf-JSON Accessors --------------------------------------------

Result<bool> ReadBoolField(const json& obj, std::string_view key,
                           bool default_val = false) {
  if (!obj.is_object()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: expected JSON object");
  }
  const auto it = obj.find(key);
  if (it == obj.end()) {
    return default_val;
  }
  if (!it->is_boolean()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Parser: expected boolean field '" + std::string(key) + "'");
  }
  return it->get<bool>();
}

Result<int32_t> ReadInt32Field(const json& obj, std::string_view key,
                                 int32_t default_val = 0) {
  if (!obj.is_object()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: expected JSON object");
  }
  const auto it = obj.find(key);
  if (it == obj.end()) {
    return default_val;
  }
  if (!it->is_number_integer()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Parser: expected integer field '" + std::string(key) + "'");
  }
  const int64_t raw = it->get<int64_t>();
  if (raw < std::numeric_limits<int32_t>::min() ||
      raw > std::numeric_limits<int32_t>::max()) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "integer literal out of int32 range");
  }
  return static_cast<int32_t>(raw);
}

Result<std::string> ReadStringField(const json& obj, std::string_view key,
                                    std::string default_val = {}) {
  if (!obj.is_object()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: expected JSON object");
  }
  const auto it = obj.find(key);
  if (it == obj.end()) {
    return default_val;
  }
  if (!it->is_string()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Parser: expected string field '" + std::string(key) + "'");
  }
  return it->get<std::string>();
}

bool HasNonEmptyArray(const json& obj, std::string_view key) {
  const auto it = obj.find(key);
  return it != obj.end() && it->is_array() && !it->empty();
}

bool HasField(const json& obj, std::string_view key) {
  const auto it = obj.find(key);
  return it != obj.end() && !it->is_null();
}

// Extracts the single variant `(tag, payload)` from a `libpg-query` `Node`
// wrapper object such as `{"SelectStmt": {...}}` or `{"A_Star": {}}`.
Result<std::pair<std::string_view, const json*>> UnwrapNode(const json& node) {
  if (!node.is_object() || node.size() != 1) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: malformed PostgreSQL AST node wrapper");
  }
  const auto it = node.begin();
  if (!it.value().is_object()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: PostgreSQL AST node payload is not an object");
  }
  return std::pair<std::string_view, const json*>{it.key(), &it.value()};
}

// Extracts a string from a wrapped `{"String": {"sval": "..."}}` node.
// Missing `"sval"` represents `""` due to protobuf-JSON default omission.
Result<std::string> ExtractPgStringNode(const json& node) {
  auto unwrapped = UnwrapNode(node);
  if (!unwrapped.ok()) {
    return unwrapped.status();
  }
  const auto [tag, payload] = unwrapped.value();
  if (tag != "String") {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "Parser: expected String identifier node, got " +
                             std::string(tag));
  }
  return ReadStringField(*payload, "sval", "");
}

// Checks whether a `Float.fval` string has pure integer syntax (optional sign +
// one or more ASCII digits, with no '.' decimal point or 'e'/'E' exponent).
bool LooksLikePureInteger(std::string_view s) noexcept {
  if (s.empty()) {
    return false;
  }
  if (s.front() == '+' || s.front() == '-') {
    s.remove_prefix(1);
  }
  if (s.empty()) {
    return false;
  }
  for (char ch : s) {
    if (ch < '0' || ch > '9') {
      return false;
    }
  }
  return true;
}

// Rejects unsupported non-empty array/object/boolean clauses uniformly.
Status Unsupported(std::string_view feature) {
  return Status::Error(
      SqlState::FEATURE_NOT_SUPPORTED,
      "feature not supported in M1: " + std::string(feature));
}

// --- TypeName & RangeVar Normalization ---------------------------------------

// Normalizes PostgreSQL `TypeName` nodes to RockSQL M1 `LogicalType`s.
// `libpg-query` maps SQL aliases in `TypeName.names` (often schema-qualified
// with `"pg_catalog"`, e.g. `["pg_catalog", "int4"]` for `INT`/`INTEGER`):
//   - int / integer / int4         -> TypeId::INT4
//   - bigint / int8                -> TypeId::INT8
//   - double precision / float / float8 -> TypeId::FLOAT8
//   - bool / boolean               -> TypeId::BOOLEAN
//   - text / varchar / bpchar / char    -> TypeId::TEXT
Result<LogicalType> ParseTypeName(const json& type_name) {
  if (!type_name.is_object()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: malformed TypeName object");
  }

  auto setof = ReadBoolField(type_name, "setof", false);
  if (!setof.ok()) return setof.status();
  if (setof.value()) return Unsupported("SETOF return type");

  auto pct_type = ReadBoolField(type_name, "pct_type", false);
  if (!pct_type.ok()) return pct_type.status();
  if (pct_type.value()) return Unsupported("%TYPE reference");

  if (HasNonEmptyArray(type_name, "arrayBounds")) {
    return Unsupported("array types");
  }

  if (!HasNonEmptyArray(type_name, "names")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: TypeName missing names array");
  }

  std::vector<std::string> parts;
  parts.reserve(type_name["names"].size());
  for (const auto& name_node : type_name["names"]) {
    auto s = ExtractPgStringNode(name_node);
    if (!s.ok()) return s.status();
    parts.push_back(std::move(s.value()));
  }

  // Strip an explicit or parser-synthesized `pg_catalog` schema prefix.
  std::string raw_name;
  if (parts.size() == 1) {
    raw_name = parts[0];
  } else if (parts.size() == 2 && parts[0] == "pg_catalog") {
    raw_name = parts[1];
  } else {
    return Unsupported("schema-qualified or multi-part type name");
  }

  const bool has_typmods = HasNonEmptyArray(type_name, "typmods");

  if (raw_name == "int4" || raw_name == "int" || raw_name == "integer") {
    if (has_typmods) return Unsupported("type modifiers on INT4");
    return LogicalType{TypeId::INT4};
  }
  if (raw_name == "int8" || raw_name == "bigint") {
    if (has_typmods) return Unsupported("type modifiers on INT8");
    return LogicalType{TypeId::INT8};
  }
  if (raw_name == "float8" || raw_name == "float" ||
      raw_name == "double precision") {
    if (has_typmods) return Unsupported("type modifiers on FLOAT8");
    return LogicalType{TypeId::FLOAT8};
  }
  if (raw_name == "bool" || raw_name == "boolean") {
    if (has_typmods) return Unsupported("type modifiers on BOOLEAN");
    return LogicalType{TypeId::BOOLEAN};
  }
  if (raw_name == "text") {
    if (has_typmods) return Unsupported("type modifiers on TEXT");
    return LogicalType{TypeId::TEXT};
  }
  if (raw_name == "varchar" || raw_name == "bpchar" || raw_name == "char" ||
      raw_name == "character" || raw_name == "character varying") {
    // M1 maps VARCHAR(n) / CHAR(n) to unbounded TEXT while validating that
    // any supplied length modifier is at most a single positive integer literal.
    if (has_typmods) {
      const auto& mods = type_name["typmods"];
      if (mods.size() != 1) {
        return Unsupported("multi-argument character type modifier");
      }
      auto unwrapped = UnwrapNode(mods[0]);
      if (!unwrapped.ok()) return unwrapped.status();
      if (unwrapped.value().first != "A_Const") {
        return Unsupported("non-constant type modifier");
      }
      const json& mod_const = *unwrapped.value().second;
      if (!mod_const.contains("ival")) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "length modifier must be an integer");
      }
      auto len = ReadInt32Field(mod_const["ival"], "ival", 0);
      if (!len.ok()) return len.status();
      if (len.value() < 1) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "length for type " + raw_name +
                                 " must be at least 1");
      }
    }
    return LogicalType{TypeId::TEXT};
  }

  return Unsupported("data type '" + raw_name + "'");
}

// Extracts `(schema_name, table_name, alias)` from a `RangeVar` JSON object.
Result<ast::TableRef> ParseRangeVar(const json& rv, bool allow_alias) {
  if (!rv.is_object()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: malformed RangeVar");
  }

  auto catalog = ReadStringField(rv, "catalogname", "");
  if (!catalog.ok()) return catalog.status();
  if (!catalog.value().empty()) {
    return Unsupported("cross-database catalog qualification");
  }

  // `RangeVar.inh` defaults to `true` for normal table references and becomes
  // `false` (omitted in protobuf-JSON) only when `ONLY <table>` is written.
  auto inh = ReadBoolField(rv, "inh", false);
  if (!inh.ok()) return inh.status();
  if (!inh.value()) {
    return Unsupported("ONLY table modifier");
  }

  auto relpersistence = ReadStringField(rv, "relpersistence", "");
  if (!relpersistence.ok()) return relpersistence.status();
  if (!relpersistence.value().empty() && relpersistence.value() != "p") {
    return Unsupported("TEMPORARY or UNLOGGED tables");
  }

  auto schema = ReadStringField(rv, "schemaname", "");
  if (!schema.ok()) return schema.status();

  auto relname = ReadStringField(rv, "relname", "");
  if (!relname.ok()) return relname.status();
  if (relname.value().empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: RangeVar missing relname");
  }

  ast::TableRef ref;
  ref.schema_name = std::move(schema.value());
  ref.table_name = std::move(relname.value());

  if (HasField(rv, "alias")) {
    if (!allow_alias) {
      return Unsupported("table alias in this statement");
    }
    const json& alias_obj = rv["alias"];
    if (HasNonEmptyArray(alias_obj, "colnames")) {
      return Unsupported("column alias list on FROM table");
    }
    auto alias_name = ReadStringField(alias_obj, "aliasname", "");
    if (!alias_name.ok()) return alias_name.status();
    ref.alias = std::move(alias_name.value());
  }

  return ref;
}

// --- Expression Conversion ---------------------------------------------------

Result<std::unique_ptr<ast::Expr>> ParseExpr(const json& node);

// Converts an `A_Const` payload into `ast::LiteralExpr`.
// Handles protobuf-JSON omitted defaults:
//   - `ival: {}`    -> INT4(0)
//   - `sval: {}`    -> TEXT("")
//   - `boolval: {}` -> BOOLEAN(false)
//   - `isnull: true`-> SQL_NULL
//   - `fval`        -> INT8 if pure integer fitting int64_t, else FLOAT8
Result<std::unique_ptr<ast::Expr>> ParseAConst(const json& a_const) {
  auto is_null = ReadBoolField(a_const, "isnull", false);
  if (!is_null.ok()) return is_null.status();
  if (is_null.value()) {
    return std::make_unique<ast::LiteralExpr>(Value::Null());
  }

  if (HasField(a_const, "ival")) {
    auto ival = ReadInt32Field(a_const["ival"], "ival", 0);
    if (!ival.ok()) return ival.status();
    return std::make_unique<ast::LiteralExpr>(Value::MakeInt4(ival.value()));
  }

  if (HasField(a_const, "boolval")) {
    auto bval = ReadBoolField(a_const["boolval"], "boolval", false);
    if (!bval.ok()) return bval.status();
    return std::make_unique<ast::LiteralExpr>(Value::MakeBool(bval.value()));
  }

  if (HasField(a_const, "sval")) {
    auto sval = ReadStringField(a_const["sval"], "sval", "");
    if (!sval.ok()) return sval.status();
    return std::make_unique<ast::LiteralExpr>(
        Value::MakeText(std::move(sval.value())));
  }

  if (HasField(a_const, "fval")) {
    auto fval = ReadStringField(a_const["fval"], "fval", "");
    if (!fval.ok()) return fval.status();
    const std::string& raw = fval.value();

    if (LooksLikePureInteger(raw)) {
      auto as_i64 = Value::ParseFromText(TypeId::INT8, raw);
      if (as_i64.ok()) {
        return std::make_unique<ast::LiteralExpr>(std::move(as_i64.value()));
      }
    }

    auto as_f64 = Value::ParseFromText(TypeId::FLOAT8, raw);
    if (!as_f64.ok()) {
      return as_f64.status();
    }
    return std::make_unique<ast::LiteralExpr>(std::move(as_f64.value()));
  }

  if (HasField(a_const, "bsval")) {
    return Unsupported("bit string literals");
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "Parser: A_Const node missing literal payload");
}

Result<std::unique_ptr<ast::Expr>> ParseColumnRef(const json& col_ref) {
  if (!HasNonEmptyArray(col_ref, "fields")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: ColumnRef missing fields");
  }

  const auto& fields = col_ref["fields"];
  const size_t n = fields.size();
  if (n > 3) {
    return Unsupported("catalog-qualified column reference");
  }

  std::vector<std::string> names;
  names.reserve(n);
  bool ends_with_star = false;

  for (size_t i = 0; i < n; ++i) {
    auto unwrapped = UnwrapNode(fields[i]);
    if (!unwrapped.ok()) return unwrapped.status();
    const auto [tag, payload] = unwrapped.value();

    if (tag == "A_Star") {
      if (i + 1 != n) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "improper use of '*' in column reference");
      }
      ends_with_star = true;
    } else if (tag == "String") {
      auto s = ReadStringField(*payload, "sval", "");
      if (!s.ok()) return s.status();
      names.push_back(std::move(s.value()));
    } else {
      return Unsupported("unexpected field node in ColumnRef: " +
                         std::string(tag));
    }
  }

  if (ends_with_star) {
    if (names.empty()) {
      return std::make_unique<ast::StarExpr>();
    }
    if (names.size() == 1) {
      return std::make_unique<ast::StarExpr>(std::move(names[0]));
    }
    return std::make_unique<ast::StarExpr>(std::move(names[1]),
                                           std::move(names[0]));
  }

  if (names.size() == 1) {
    return std::make_unique<ast::ColumnRefExpr>(std::move(names[0]));
  }
  if (names.size() == 2) {
    return std::make_unique<ast::ColumnRefExpr>(std::move(names[1]),
                                                std::move(names[0]));
  }
  return std::make_unique<ast::ColumnRefExpr>(
      std::move(names[2]), std::move(names[1]), std::move(names[0]));
}

Result<std::unique_ptr<ast::Expr>> ParseAExpr(const json& a_expr) {
  auto kind = ReadStringField(a_expr, "kind", "");
  if (!kind.ok()) return kind.status();
  if (kind.value() != "AEXPR_OP") {
    return Unsupported("operator expression kind '" + kind.value() + "'");
  }

  if (!HasNonEmptyArray(a_expr, "name")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: A_Expr missing operator name");
  }

  const auto& name_arr = a_expr["name"];
  std::string op_name;
  if (name_arr.size() == 1) {
    auto s = ExtractPgStringNode(name_arr[0]);
    if (!s.ok()) return s.status();
    op_name = std::move(s.value());
  } else if (name_arr.size() == 2) {
    auto sch = ExtractPgStringNode(name_arr[0]);
    if (!sch.ok()) return sch.status();
    auto op = ExtractPgStringNode(name_arr[1]);
    if (!op.ok()) return op.status();
    if (sch.value() != "pg_catalog") {
      return Unsupported("custom schema operator '" + sch.value() + "." +
                         op.value() + "'");
    }
    op_name = std::move(op.value());
  } else {
    return Unsupported("multi-part operator name");
  }

  const bool has_left = HasField(a_expr, "lexpr");
  const bool has_right = HasField(a_expr, "rexpr");

  // Prefix unary operator (`+expr` or `-expr`).
  if (!has_left && has_right) {
    ast::UnaryOp uop;
    if (op_name == "+") {
      uop = ast::UnaryOp::PLUS;
    } else if (op_name == "-") {
      uop = ast::UnaryOp::MINUS;
    } else {
      return Unsupported("unary operator '" + op_name + "'");
    }

    // Defensive INT64_MIN guard: if PostgreSQL emits unary `-` over an
    // unsigned `9223372036854775808` `Float` node instead of folding it in
    // `gram.y`, promote it directly to `INT8(INT64_MIN)` rather than letting
    // `ParseAConst` widen `9223372036854775808` to `FLOAT8`.
    if (uop == ast::UnaryOp::MINUS) {
      auto rexpr_unwrapped = UnwrapNode(a_expr["rexpr"]);
      if (rexpr_unwrapped.ok() && rexpr_unwrapped.value().first == "A_Const") {
        const json& inner_const = *rexpr_unwrapped.value().second;
        if (HasField(inner_const, "fval")) {
          auto fval = ReadStringField(inner_const["fval"], "fval", "");
          if (fval.ok() && fval.value() == "9223372036854775808") {
            return std::make_unique<ast::LiteralExpr>(
                Value::MakeInt8(std::numeric_limits<int64_t>::min()));
          }
        }
      }
    }

    auto rhs = ParseExpr(a_expr["rexpr"]);
    if (!rhs.ok()) return rhs.status();
    return std::make_unique<ast::UnaryOpExpr>(uop, std::move(rhs.value()));
  }

  if (!has_left || !has_right) {
    return Unsupported("postfix operator '" + op_name + "'");
  }

  ast::BinaryOp bop;
  if (op_name == "+") {
    bop = ast::BinaryOp::ADD;
  } else if (op_name == "-") {
    bop = ast::BinaryOp::SUB;
  } else if (op_name == "*") {
    bop = ast::BinaryOp::MUL;
  } else if (op_name == "/") {
    bop = ast::BinaryOp::DIV;
  } else if (op_name == "%") {
    bop = ast::BinaryOp::MOD;
  } else if (op_name == "=") {
    bop = ast::BinaryOp::EQ;
  } else if (op_name == "<>" || op_name == "!=") {
    bop = ast::BinaryOp::NEQ;
  } else if (op_name == "<") {
    bop = ast::BinaryOp::LT;
  } else if (op_name == "<=") {
    bop = ast::BinaryOp::LE;
  } else if (op_name == ">") {
    bop = ast::BinaryOp::GT;
  } else if (op_name == ">=") {
    bop = ast::BinaryOp::GE;
  } else {
    return Unsupported("binary operator '" + op_name + "'");
  }

  auto lhs = ParseExpr(a_expr["lexpr"]);
  if (!lhs.ok()) return lhs.status();
  auto rhs = ParseExpr(a_expr["rexpr"]);
  if (!rhs.ok()) return rhs.status();

  return std::make_unique<ast::BinaryOpExpr>(bop, std::move(lhs.value()),
                                             std::move(rhs.value()));
}

Result<std::unique_ptr<ast::Expr>> ParseBoolExpr(const json& bool_expr) {
  auto op_str = ReadStringField(bool_expr, "boolop", "");
  if (!op_str.ok()) return op_str.status();

  ast::BoolOp op;
  if (op_str.value() == "AND_EXPR") {
    op = ast::BoolOp::AND;
  } else if (op_str.value() == "OR_EXPR") {
    op = ast::BoolOp::OR;
  } else if (op_str.value() == "NOT_EXPR") {
    op = ast::BoolOp::NOT;
  } else {
    return Unsupported("boolean operator '" + op_str.value() + "'");
  }

  if (!HasNonEmptyArray(bool_expr, "args")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: BoolExpr missing args");
  }

  std::vector<std::unique_ptr<ast::Expr>> args;
  args.reserve(bool_expr["args"].size());
  for (const auto& arg_node : bool_expr["args"]) {
    auto arg = ParseExpr(arg_node);
    if (!arg.ok()) return arg.status();
    args.push_back(std::move(arg.value()));
  }

  if (op == ast::BoolOp::NOT && args.size() != 1) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: NOT BoolExpr expected 1 argument");
  }
  if ((op == ast::BoolOp::AND || op == ast::BoolOp::OR) && args.size() < 2) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: AND/OR BoolExpr expected >= 2 arguments");
  }

  return std::make_unique<ast::BoolOpExpr>(op, std::move(args));
}

Result<std::unique_ptr<ast::Expr>> ParseNullTest(const json& null_test) {
  auto argisrow = ReadBoolField(null_test, "argisrow", false);
  if (!argisrow.ok()) return argisrow.status();
  if (argisrow.value()) {
    return Unsupported("row-value IS [NOT] NULL");
  }

  auto type_str = ReadStringField(null_test, "nulltesttype", "");
  if (!type_str.ok()) return type_str.status();

  ast::NullTestKind kind;
  if (type_str.value() == "IS_NULL") {
    kind = ast::NullTestKind::IS_NULL;
  } else if (type_str.value() == "IS_NOT_NULL") {
    kind = ast::NullTestKind::IS_NOT_NULL;
  } else {
    return Unsupported("null test type '" + type_str.value() + "'");
  }

  if (!HasField(null_test, "arg")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: NullTest missing arg");
  }
  auto arg = ParseExpr(null_test["arg"]);
  if (!arg.ok()) return arg.status();

  return std::make_unique<ast::NullTestExpr>(kind, std::move(arg.value()));
}

Result<std::unique_ptr<ast::Expr>> ParseTypeCast(const json& type_cast) {
  if (!HasField(type_cast, "arg") || !HasField(type_cast, "typeName")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: TypeCast missing arg or typeName");
  }

  auto arg = ParseExpr(type_cast["arg"]);
  if (!arg.ok()) return arg.status();

  auto target_type = ParseTypeName(type_cast["typeName"]);
  if (!target_type.ok()) return target_type.status();

  return std::make_unique<ast::TypeCastExpr>(std::move(arg.value()),
                                             target_type.value());
}

Result<std::unique_ptr<ast::Expr>> ParseExpr(const json& node) {
  auto unwrapped = UnwrapNode(node);
  if (!unwrapped.ok()) return unwrapped.status();
  const auto [tag, payload] = unwrapped.value();

  if (tag == "A_Const") return ParseAConst(*payload);
  if (tag == "ColumnRef") return ParseColumnRef(*payload);
  if (tag == "A_Expr") return ParseAExpr(*payload);
  if (tag == "BoolExpr") return ParseBoolExpr(*payload);
  if (tag == "NullTest") return ParseNullTest(*payload);
  if (tag == "TypeCast") return ParseTypeCast(*payload);

  return Unsupported("expression node '" + std::string(tag) + "'");
}

// --- Statement Conversion ----------------------------------------------------

// Parses a `Constraint` node in `CREATE TABLE`.
// Returns `is_primary_key = true` when a table-level `PRIMARY KEY (cols...)`
// was encountered (populating `out_pk_cols`), or rejects unsupported
// constraints (`DEFAULT`, `CHECK`, `UNIQUE`, `FOREIGN`, etc.) with `0A000`.
Status ApplyColumnConstraint(const json& constraint, ast::ColumnSpec* col,
                             bool* saw_null, bool* saw_not_null) {
  auto contype = ReadStringField(constraint, "contype", "");
  if (!contype.ok()) return contype.status();

  if (contype.value() == "CONSTR_PRIMARY") {
    if (HasNonEmptyArray(constraint, "keys") ||
        HasNonEmptyArray(constraint, "including") ||
        HasField(constraint, "where_clause")) {
      return Unsupported("primary key options on column constraint");
    }
    col->is_primary_key = true;
    col->nullable = false;
    return Status::Ok();
  }

  if (contype.value() == "CONSTR_NOTNULL") {
    if (HasField(constraint, "is_no_inherit")) {
      auto no_inh = ReadBoolField(constraint, "is_no_inherit", false);
      if (!no_inh.ok()) return no_inh.status();
      if (no_inh.value()) return Unsupported("NO INHERIT NOT NULL constraint");
    }
    if (*saw_null) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "conflicting NULL/NOT NULL declarations for column \"" +
                               col->name + "\"");
    }
    *saw_not_null = true;
    col->nullable = false;
    return Status::Ok();
  }

  if (contype.value() == "CONSTR_NULL") {
    if (*saw_not_null || col->is_primary_key) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "conflicting NULL/NOT NULL declarations for column \"" +
                               col->name + "\"");
    }
    *saw_null = true;
    col->nullable = true;
    return Status::Ok();
  }

  return Unsupported("column constraint '" + contype.value() + "'");
}

Status ApplyTableConstraint(const json& constraint,
                            std::vector<std::string>* out_pk_cols) {
  auto contype = ReadStringField(constraint, "contype", "");
  if (!contype.ok()) return contype.status();

  if (contype.value() != "CONSTR_PRIMARY") {
    return Unsupported("table constraint '" + contype.value() + "'");
  }

  if (!out_pk_cols->empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "multiple primary keys for table are not allowed");
  }
  if (HasNonEmptyArray(constraint, "including") ||
      HasField(constraint, "where_clause")) {
    return Unsupported("primary key INCLUDE or WHERE clause");
  }
  if (!HasNonEmptyArray(constraint, "keys")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: PRIMARY KEY constraint missing keys");
  }

  for (const auto& key_node : constraint["keys"]) {
    auto col_name = ExtractPgStringNode(key_node);
    if (!col_name.ok()) return col_name.status();
    out_pk_cols->push_back(std::move(col_name.value()));
  }
  return Status::Ok();
}

Result<std::unique_ptr<ast::Statement>> ParseCreateStmt(const json& stmt) {
  if (!HasField(stmt, "relation")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: CreateStmt missing relation");
  }

  if (HasNonEmptyArray(stmt, "inhRelations")) {
    return Unsupported("table inheritance (INHERITS)");
  }
  if (HasField(stmt, "partbound") || HasField(stmt, "partspec")) {
    return Unsupported("partitioned tables");
  }
  if (HasField(stmt, "ofTypename")) {
    return Unsupported("CREATE TABLE ... OF type");
  }
  if (HasNonEmptyArray(stmt, "nnconstraints")) {
    return Unsupported("table-level NOT NULL constraints");
  }
  if (HasNonEmptyArray(stmt, "options")) {
    return Unsupported("table storage options (WITH)");
  }
  auto oncommit = ReadStringField(stmt, "oncommit", "");
  if (!oncommit.ok()) return oncommit.status();
  if (!oncommit.value().empty() && oncommit.value() != "ONCOMMIT_NOOP") {
    return Unsupported("ON COMMIT actions");
  }
  auto tablespace = ReadStringField(stmt, "tablespacename", "");
  if (!tablespace.ok()) return tablespace.status();
  if (!tablespace.value().empty()) {
    return Unsupported("TABLESPACE clause");
  }
  auto access_method = ReadStringField(stmt, "accessMethod", "");
  if (!access_method.ok()) return access_method.status();
  if (!access_method.value().empty()) {
    return Unsupported("USING access method clause");
  }

  auto rel = ParseRangeVar(stmt["relation"], /*allow_alias=*/false);
  if (!rel.ok()) return rel.status();

  auto if_not_exists = ReadBoolField(stmt, "if_not_exists", false);
  if (!if_not_exists.ok()) return if_not_exists.status();

  auto out = std::make_unique<ast::CreateTableStmt>();
  out->schema_name = std::move(rel.value().schema_name);
  out->table_name = std::move(rel.value().table_name);
  out->if_not_exists = if_not_exists.value();

  size_t inline_pk_count = 0;

  if (HasNonEmptyArray(stmt, "tableElts")) {
    for (const auto& elt : stmt["tableElts"]) {
      auto unwrapped = UnwrapNode(elt);
      if (!unwrapped.ok()) return unwrapped.status();
      const auto [tag, payload] = unwrapped.value();

      if (tag == "ColumnDef") {
        const json& col_def = *payload;
        if (HasField(col_def, "raw_default") ||
            HasField(col_def, "cooked_default")) {
          return Unsupported("column DEFAULT values");
        }
        if (HasField(col_def, "collClause")) {
          return Unsupported("column COLLATE clause");
        }
        auto identity = ReadStringField(col_def, "identity", "");
        if (!identity.ok()) return identity.status();
        if (!identity.value().empty()) {
          return Unsupported("GENERATED AS IDENTITY columns");
        }
        auto generated = ReadStringField(col_def, "generated", "");
        if (!generated.ok()) return generated.status();
        if (!generated.value().empty()) {
          return Unsupported("GENERATED ALWAYS AS columns");
        }
        if (HasNonEmptyArray(col_def, "fdwoptions")) {
          return Unsupported("FDW column options");
        }

        auto colname = ReadStringField(col_def, "colname", "");
        if (!colname.ok()) return colname.status();
        if (colname.value().empty()) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Parser: ColumnDef missing colname");
        }
        if (!HasField(col_def, "typeName")) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Parser: ColumnDef missing typeName");
        }

        auto col_type = ParseTypeName(col_def["typeName"]);
        if (!col_type.ok()) return col_type.status();

        ast::ColumnSpec spec;
        spec.name = std::move(colname.value());
        spec.type = col_type.value();

        auto is_not_null = ReadBoolField(col_def, "is_not_null", false);
        if (!is_not_null.ok()) return is_not_null.status();
        spec.nullable = !is_not_null.value();

        bool saw_null = false;
        bool saw_not_null = is_not_null.value();

        if (HasNonEmptyArray(col_def, "constraints")) {
          for (const auto& c_node : col_def["constraints"]) {
            auto c_unwrapped = UnwrapNode(c_node);
            if (!c_unwrapped.ok()) return c_unwrapped.status();
            if (c_unwrapped.value().first != "Constraint") {
              return Unsupported("unexpected column constraint node");
            }
            Status st = ApplyColumnConstraint(
                *c_unwrapped.value().second, &spec, &saw_null, &saw_not_null);
            if (!st.ok()) return st;
          }
        }

        if (spec.is_primary_key) {
          ++inline_pk_count;
        }
        out->columns.push_back(std::move(spec));
      } else if (tag == "Constraint") {
        // PostgreSQL places table-level `PRIMARY KEY (a, b)` inside `tableElts`
        // as a `Constraint` node rather than in `CreateStmt.constraints`.
        Status st = ApplyTableConstraint(*payload, &out->table_pk_cols);
        if (!st.ok()) return st;
      } else {
        return Unsupported("table element '" + std::string(tag) + "'");
      }
    }
  }

  if (HasNonEmptyArray(stmt, "constraints")) {
    for (const auto& c_node : stmt["constraints"]) {
      auto c_unwrapped = UnwrapNode(c_node);
      if (!c_unwrapped.ok()) return c_unwrapped.status();
      if (c_unwrapped.value().first != "Constraint") {
        return Unsupported("unexpected table constraint node");
      }
      Status st =
          ApplyTableConstraint(*c_unwrapped.value().second, &out->table_pk_cols);
      if (!st.ok()) return st;
    }
  }

  if (inline_pk_count > 1 ||
      (inline_pk_count > 0 && !out->table_pk_cols.empty())) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "multiple primary keys for table \"" +
                             out->table_name + "\" are not allowed");
  }

  return out;
}

Result<std::unique_ptr<ast::Statement>> ParseDropStmt(const json& stmt) {
  auto remove_type = ReadStringField(stmt, "removeType", "");
  if (!remove_type.ok()) return remove_type.status();
  if (remove_type.value() != "OBJECT_TABLE") {
    return Unsupported("DROP " + remove_type.value());
  }

  auto behavior = ReadStringField(stmt, "behavior", "");
  if (!behavior.ok()) return behavior.status();
  if (!behavior.value().empty() && behavior.value() != "DROP_RESTRICT") {
    return Unsupported("DROP TABLE ... CASCADE");
  }

  auto concurrent = ReadBoolField(stmt, "concurrent", false);
  if (!concurrent.ok()) return concurrent.status();
  if (concurrent.value()) {
    return Unsupported("DROP CONCURRENTLY");
  }

  if (!HasNonEmptyArray(stmt, "objects")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: DropStmt missing objects");
  }
  const auto& objects = stmt["objects"];
  if (objects.size() != 1) {
    return Unsupported("dropping multiple tables in one DROP TABLE statement");
  }

  // Each target in `DropStmt.objects` for OBJECT_TABLE is a `List` of `String`s
  // representing `[table]` or `[schema, table]`.
  auto list_unwrapped = UnwrapNode(objects[0]);
  if (!list_unwrapped.ok()) return list_unwrapped.status();
  if (list_unwrapped.value().first != "List") {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: expected List in DropStmt.objects");
  }
  const json& list_obj = *list_unwrapped.value().second;
  if (!HasNonEmptyArray(list_obj, "items")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: empty object name list in DropStmt");
  }

  const auto& items = list_obj["items"];
  if (items.size() > 2) {
    return Unsupported("cross-database catalog qualification in DROP TABLE");
  }

  auto out = std::make_unique<ast::DropTableStmt>();
  if (items.size() == 1) {
    auto tbl = ExtractPgStringNode(items[0]);
    if (!tbl.ok()) return tbl.status();
    out->table_name = std::move(tbl.value());
  } else {
    auto sch = ExtractPgStringNode(items[0]);
    if (!sch.ok()) return sch.status();
    auto tbl = ExtractPgStringNode(items[1]);
    if (!tbl.ok()) return tbl.status();
    out->schema_name = std::move(sch.value());
    out->table_name = std::move(tbl.value());
  }

  auto missing_ok = ReadBoolField(stmt, "missing_ok", false);
  if (!missing_ok.ok()) return missing_ok.status();
  out->if_exists = missing_ok.value();

  return out;
}

Result<std::unique_ptr<ast::Statement>> ParseInsertStmt(const json& stmt) {
  if (HasField(stmt, "withClause")) {
    return Unsupported("WITH (CTE) in INSERT");
  }
  if (HasField(stmt, "onConflictClause")) {
    return Unsupported("ON CONFLICT in INSERT");
  }
  if (HasField(stmt, "returningClause")) {
    return Unsupported("RETURNING in INSERT");
  }
  auto override_kind = ReadStringField(stmt, "override", "");
  if (!override_kind.ok()) return override_kind.status();
  if (!override_kind.value().empty() &&
      override_kind.value() != "OVERRIDING_NOT_SET") {
    return Unsupported("OVERRIDING clause in INSERT");
  }

  if (!HasField(stmt, "relation")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: InsertStmt missing relation");
  }
  auto rel = ParseRangeVar(stmt["relation"], /*allow_alias=*/false);
  if (!rel.ok()) return rel.status();

  if (!HasField(stmt, "selectStmt")) {
    return Unsupported("INSERT ... DEFAULT VALUES");
  }
  auto sel_unwrapped = UnwrapNode(stmt["selectStmt"]);
  if (!sel_unwrapped.ok()) return sel_unwrapped.status();
  if (sel_unwrapped.value().first != "SelectStmt") {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: InsertStmt.selectStmt is not SelectStmt");
  }
  const json& inner_sel = *sel_unwrapped.value().second;

  // M1 supports `INSERT INTO t [(cols)] VALUES (...), ...` only.
  // `INSERT INTO t SELECT ...` leaves `valuesLists` empty and populates
  // `targetList` / `fromClause` instead.
  if (!HasNonEmptyArray(inner_sel, "valuesLists")) {
    return Unsupported("INSERT ... SELECT");
  }
  if (HasNonEmptyArray(inner_sel, "sortClause") ||
      HasField(inner_sel, "limitCount") ||
      HasField(inner_sel, "limitOffset") ||
      HasField(inner_sel, "withClause") ||
      HasNonEmptyArray(inner_sel, "lockingClause")) {
    return Unsupported("ORDER BY / LIMIT / WITH / FOR UPDATE in INSERT VALUES");
  }

  auto out = std::make_unique<ast::InsertStmt>();
  out->schema_name = std::move(rel.value().schema_name);
  out->table_name = std::move(rel.value().table_name);

  if (HasNonEmptyArray(stmt, "cols")) {
    out->columns.reserve(stmt["cols"].size());
    for (const auto& col_node : stmt["cols"]) {
      auto c_unwrapped = UnwrapNode(col_node);
      if (!c_unwrapped.ok()) return c_unwrapped.status();
      if (c_unwrapped.value().first != "ResTarget") {
        return Unsupported("unexpected INSERT target node");
      }
      const json& rt = *c_unwrapped.value().second;
      if (HasNonEmptyArray(rt, "indirection")) {
        return Unsupported("subscripted or composite field target in INSERT");
      }
      auto name = ReadStringField(rt, "name", "");
      if (!name.ok()) return name.status();
      if (name.value().empty()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: INSERT column target missing name");
      }
      out->columns.push_back(std::move(name.value()));
    }
  }

  const auto& values_lists = inner_sel["valuesLists"];
  out->values_rows.reserve(values_lists.size());

  for (const auto& row_node : values_lists) {
    auto row_unwrapped = UnwrapNode(row_node);
    if (!row_unwrapped.ok()) return row_unwrapped.status();
    if (row_unwrapped.value().first != "List") {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: expected List for INSERT VALUES row");
    }
    const json& row_list = *row_unwrapped.value().second;
    if (!HasNonEmptyArray(row_list, "items")) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "VALUES row cannot be empty");
    }

    std::vector<std::unique_ptr<ast::Expr>> row_exprs;
    row_exprs.reserve(row_list["items"].size());
    for (const auto& val_node : row_list["items"]) {
      auto expr = ParseExpr(val_node);
      if (!expr.ok()) return expr.status();
      row_exprs.push_back(std::move(expr.value()));
    }
    out->values_rows.push_back(std::move(row_exprs));
  }

  return out;
}

Result<std::unique_ptr<ast::Statement>> ParseSelectStmt(const json& stmt) {
  // Reject every non-M1 SELECT clause explicitly with 0A000 so unsupported
  // features are never silently dropped.
  if (HasNonEmptyArray(stmt, "distinctClause")) {
    return Unsupported("SELECT DISTINCT");
  }
  if (HasField(stmt, "intoClause")) {
    return Unsupported("SELECT ... INTO");
  }
  if (HasNonEmptyArray(stmt, "groupClause")) {
    return Unsupported("GROUP BY");
  }
  if (HasField(stmt, "havingClause")) {
    return Unsupported("HAVING");
  }
  if (HasNonEmptyArray(stmt, "windowClause")) {
    return Unsupported("WINDOW clause");
  }
  if (HasNonEmptyArray(stmt, "valuesLists")) {
    return Unsupported("standalone VALUES query");
  }
  if (HasNonEmptyArray(stmt, "sortClause")) {
    return Unsupported("ORDER BY");
  }
  if (HasField(stmt, "limitCount") || HasField(stmt, "limitOffset")) {
    return Unsupported("LIMIT / OFFSET");
  }
  if (HasNonEmptyArray(stmt, "lockingClause")) {
    return Unsupported("FOR UPDATE / FOR SHARE");
  }
  if (HasField(stmt, "withClause")) {
    return Unsupported("WITH (CTE)");
  }

  auto setop = ReadStringField(stmt, "op", "");
  if (!setop.ok()) return setop.status();
  if ((!setop.value().empty() && setop.value() != "SETOP_NONE") ||
      HasField(stmt, "larg") || HasField(stmt, "rarg")) {
    return Unsupported("UNION / INTERSECT / EXCEPT");
  }

  auto out = std::make_unique<ast::SelectStmt>();

  // Target list (`SELECT expr [AS alias], ...`).
  if (!HasNonEmptyArray(stmt, "targetList")) {
    return Unsupported("SELECT with empty target list");
  }

  const auto& target_list = stmt["targetList"];
  out->targets.reserve(target_list.size());
  for (const auto& t_node : target_list) {
    auto t_unwrapped = UnwrapNode(t_node);
    if (!t_unwrapped.ok()) return t_unwrapped.status();
    if (t_unwrapped.value().first != "ResTarget") {
      return Unsupported("unexpected SELECT target node");
    }

    const json& rt = *t_unwrapped.value().second;
    if (HasNonEmptyArray(rt, "indirection")) {
      return Unsupported("indirection in SELECT target");
    }
    if (!HasField(rt, "val")) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: SELECT ResTarget missing val");
    }

    auto expr = ParseExpr(rt["val"]);
    if (!expr.ok()) return expr.status();

    auto alias = ReadStringField(rt, "name", "");
    if (!alias.ok()) return alias.status();

    out->targets.push_back(
        ast::TargetEntry{std::move(expr.value()), std::move(alias.value())});
  }

  // Optional `FROM` clause: at most one plain `RangeVar` table in M1.
  if (HasNonEmptyArray(stmt, "fromClause")) {
    const auto& from_arr = stmt["fromClause"];
    if (from_arr.size() > 1) {
      return Unsupported("comma joins / multiple FROM tables");
    }

    auto f_unwrapped = UnwrapNode(from_arr[0]);
    if (!f_unwrapped.ok()) return f_unwrapped.status();
    const auto [tag, payload] = f_unwrapped.value();
    if (tag != "RangeVar") {
      return Unsupported("FROM item '" + std::string(tag) + "'");
    }

    auto ref = ParseRangeVar(*payload, /*allow_alias=*/true);
    if (!ref.ok()) return ref.status();
    out->from_table = std::move(ref.value());
  }

  // Optional `WHERE` predicate.
  if (HasField(stmt, "whereClause")) {
    auto where_expr = ParseExpr(stmt["whereClause"]);
    if (!where_expr.ok()) return where_expr.status();
    out->where_clause = std::move(where_expr.value());
  }

  return out;
}

Result<std::unique_ptr<ast::Statement>> ParseSingleStatement(const json& node) {
  auto unwrapped = UnwrapNode(node);
  if (!unwrapped.ok()) return unwrapped.status();
  const auto [tag, payload] = unwrapped.value();

  if (tag == "SelectStmt") return ParseSelectStmt(*payload);
  if (tag == "InsertStmt") return ParseInsertStmt(*payload);
  if (tag == "CreateStmt") return ParseCreateStmt(*payload);
  if (tag == "DropStmt") return ParseDropStmt(*payload);

  return Unsupported("statement '" + std::string(tag) + "'");
}

}  // namespace

Result<std::vector<std::unique_ptr<ast::Statement>>> Parser::Parse(
    std::string_view sql) {
  if (sql.find('\0') != std::string_view::npos) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "invalid NUL byte in SQL query");
  }

  // `libpg-query` expects a null-terminated C string; copy once from
  // `std::string_view` and guarantee cleanup with `PgParseResultGuard`.
  std::string owned_sql(sql);
  PgParseResultGuard guard(owned_sql.c_str());

  if (guard.result.error != nullptr) {
    std::string msg = guard.result.error->message != nullptr
                          ? guard.result.error->message
                          : "syntax error";
    if (guard.result.error->cursorpos > 0) {
      msg += " (at position " + std::to_string(guard.result.error->cursorpos) +
             ")";
    }
    return Status::Error(SqlState::SYNTAX_ERROR, std::move(msg));
  }

  if (guard.result.parse_tree == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: libpg-query returned null parse tree");
  }

  try {
    const json root =
        json::parse(guard.result.parse_tree, nullptr, /*allow_exceptions=*/false);
    if (root.is_discarded() || !root.is_object()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: failed to parse libpg-query JSON output");
    }

    std::vector<std::unique_ptr<ast::Statement>> statements;
    if (!HasNonEmptyArray(root, "stmts")) {
      return statements;
    }

    const auto& raw_stmts = root["stmts"];
    statements.reserve(raw_stmts.size());

    for (const auto& raw_stmt : raw_stmts) {
      if (!raw_stmt.is_object()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: malformed RawStmt entry");
      }
      // Empty semicolon statements may emit a RawStmt with omitted `stmt`.
      if (!HasField(raw_stmt, "stmt")) {
        continue;
      }

      auto parsed = ParseSingleStatement(raw_stmt["stmt"]);
      if (!parsed.ok()) return parsed.status();
      statements.push_back(std::move(parsed.value()));
    }

    return statements;
  } catch (const json::exception& e) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         std::string("Parser: JSON error: ") + e.what());
  } catch (const std::exception& e) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         std::string("Parser: unexpected error: ") + e.what());
  }
}

}  // namespace rocksql
