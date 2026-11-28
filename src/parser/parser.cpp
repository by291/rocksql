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
      "feature not supported: " + std::string(feature));
}

std::string ToLowerAscii(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (char ch : s) {
    out.push_back(
        (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch - 'A' + 'a') : ch);
  }
  return out;
}

// Parses a signed 32-bit integer type modifier node (`NUMERIC(10, 2)` or
// negative literal `NUMERIC(-1)`). Rejects non-integer constants with 42601 and
// non-constant expressions with 0A000.
Result<int32_t> ParseTypeModInt(const json& mod_node) {
  auto unwrapped = UnwrapNode(mod_node);
  if (!unwrapped.ok()) return unwrapped.status();
  const auto [tag, payload] = unwrapped.value();

  if (tag == "A_Const") {
    if (!HasField(*payload, "ival")) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "type modifier must be an integer");
    }
    return ReadInt32Field((*payload)["ival"], "ival", 0);
  }

  // `libpg-query` may represent negative typmods like `NUMERIC(-1)` as unary
  // `A_Expr("-")` wrapping an integer `A_Const` rather than folding in gram.y.
  if (tag == "A_Expr") {
    auto kind = ReadStringField(*payload, "kind", "");
    if (!kind.ok()) return kind.status();
    if (kind.value() == "AEXPR_OP" && !HasField(*payload, "lexpr") &&
        HasField(*payload, "rexpr") && HasNonEmptyArray(*payload, "name") &&
        (*payload)["name"].size() == 1) {
      auto op_name = ExtractPgStringNode((*payload)["name"][0]);
      if (!op_name.ok()) return op_name.status();
      if (op_name.value() == "-" || op_name.value() == "+") {
        auto inner = UnwrapNode((*payload)["rexpr"]);
        if (!inner.ok()) return inner.status();
        if (inner.value().first == "A_Const" &&
            HasField(*inner.value().second, "ival")) {
          auto raw = ReadInt32Field((*inner.value().second)["ival"], "ival", 0);
          if (!raw.ok()) return raw.status();
          if (op_name.value() == "-") {
            if (raw.value() == std::numeric_limits<int32_t>::min()) {
              return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                   "type modifier integer out of range");
            }
            return -raw.value();
          }
          return raw.value();
        }
      }
    }
  }

  return Unsupported("non-constant type modifier");
}

// --- TypeName & RangeVar Normalization ---------------------------------------

// Normalizes PostgreSQL `TypeName` nodes to RockSQL `LogicalType`s.
// `libpg-query` maps SQL aliases in `TypeName.names` (often schema-qualified
// with `"pg_catalog"`, e.g. `["pg_catalog", "int4"]` for `INT`/`INTEGER`):
//   - int / integer / int4 / int2 / smallint   -> TypeId::INT4
//   - bigint / int8 / oid                      -> TypeId::INT8
//   - double precision / float / float8 /
//     float4 / real                            -> TypeId::FLOAT8
//   - bool / boolean                           -> TypeId::BOOLEAN
//   - text / name / varchar / bpchar / char    -> TypeId::TEXT
//   - numeric / decimal [(p[, s])]             -> TypeId::NUMERIC(p, s)
//   - date                                     -> TypeId::DATE
//   - timestamp                                -> TypeId::TIMESTAMP
//   - timestamptz / bytea / arrays / etc.      -> 0A000 (not supported)
// Extracts an unqualified lowercase PostgreSQL type name from `TypeName.names`,
// stripping an optional `pg_catalog` schema qualifier.
Result<std::string> ExtractBaseTypeName(const json& type_name) {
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

  if (parts.size() == 1) {
    return ToLowerAscii(parts[0]);
  }
  if (parts.size() == 2 && ToLowerAscii(parts[0]) == "pg_catalog") {
    return ToLowerAscii(parts[1]);
  }
  return Unsupported("schema-qualified or multi-part type name");
}

Result<LogicalType> ParseTypeName(const json& type_name, bool allow_array = false) {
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

  const bool is_array = HasNonEmptyArray(type_name, "arrayBounds");
  if (is_array && !allow_array) {
    return Unsupported("array types");
  }

  auto raw_res = ExtractBaseTypeName(type_name);
  if (!raw_res.ok()) return raw_res.status();
  const std::string& raw_name = raw_res.value();

  const bool has_typmods = HasNonEmptyArray(type_name, "typmods");

  auto maybe_array_type = [&](LogicalType scalar_t) -> LogicalType {
    // RockSQL represents catalog vector/array expressions (e.g. `int2[]` in
    // `psql` catalog queries) as PG array-formatted `TEXT`.
    return is_array ? LogicalType{TypeId::TEXT} : scalar_t;
  };

  if (raw_name == "int4" || raw_name == "int" || raw_name == "integer" ||
      raw_name == "int2" || raw_name == "smallint") {
    if (has_typmods) return Unsupported("type modifiers on INT4");
    return maybe_array_type(LogicalType{TypeId::INT4});
  }
  if (raw_name == "int8" || raw_name == "bigint" || raw_name == "oid" ||
      raw_name == "regclass" || raw_name == "regtype" ||
      raw_name == "regnamespace" || raw_name == "regproc" ||
      raw_name == "regprocedure" || raw_name == "regoper" ||
      raw_name == "regoperator" || raw_name == "regconfig" ||
      raw_name == "regdictionary" || raw_name == "regrole" ||
      raw_name == "regcollation") {
    if (has_typmods) return Unsupported("type modifiers on INT8/OID");
    return maybe_array_type(LogicalType{TypeId::INT8});
  }
  if (raw_name == "float8" || raw_name == "float" ||
      raw_name == "double precision" || raw_name == "float4" ||
      raw_name == "real") {
    if (has_typmods) return Unsupported("type modifiers on FLOAT8");
    return maybe_array_type(LogicalType{TypeId::FLOAT8});
  }
  if (raw_name == "bool" || raw_name == "boolean") {
    if (has_typmods) return Unsupported("type modifiers on BOOLEAN");
    return maybe_array_type(LogicalType{TypeId::BOOLEAN});
  }
  if (raw_name == "text" || raw_name == "name") {
    if (has_typmods) return Unsupported("type modifiers on TEXT/NAME");
    return maybe_array_type(LogicalType{TypeId::TEXT});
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
      auto len = ParseTypeModInt(mods[0]);
      if (!len.ok()) return len.status();
      if (len.value() < 1) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "length for type " + raw_name +
                                 " must be at least 1");
      }
    }
    return maybe_array_type(LogicalType{TypeId::TEXT});
  }
  if (raw_name == "numeric" || raw_name == "decimal") {
    if (!has_typmods) {
      return maybe_array_type(LogicalType::Numeric(
          LogicalType::kDefaultNumericPrecision,
          LogicalType::kDefaultNumericScale));
    }

    const auto& mods = type_name["typmods"];
    if (mods.size() > 2) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "invalid type modifier for type " + raw_name);
    }

    auto p_res = ParseTypeModInt(mods[0]);
    if (!p_res.ok()) return p_res.status();
    int32_t s_val = 0;
    if (mods.size() == 2) {
      auto s_res = ParseTypeModInt(mods[1]);
      if (!s_res.ok()) return s_res.status();
      s_val = s_res.value();
    }

    const int32_t p_val = p_res.value();
    if (p_val < 1 ||
        p_val > static_cast<int32_t>(LogicalType::kMaxNumericPrecision) ||
        s_val < 0 || s_val > p_val) {
      return Status::Error(
          SqlState::NUMERIC_OUT_OF_RANGE,
          "NUMERIC precision/scale out of range: (" + std::to_string(p_val) +
              ", " + std::to_string(s_val) + ")");
    }

    return maybe_array_type(LogicalType::Numeric(static_cast<uint8_t>(p_val),
                                                 static_cast<uint8_t>(s_val)));
  }
  if (raw_name == "date") {
    if (has_typmods) return Unsupported("type modifiers on DATE");
    return maybe_array_type(LogicalType{TypeId::DATE});
  }
  if (raw_name == "timestamp") {
    if (has_typmods) return Unsupported("type modifiers on TIMESTAMP");
    return maybe_array_type(LogicalType{TypeId::TIMESTAMP});
  }
  if (raw_name == "timestamptz") {
    return Unsupported("TIMESTAMP WITH TIME ZONE / TIMESTAMPTZ");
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

std::unique_ptr<ast::Expr> CloneExpr(const ast::Expr& expr);
std::unique_ptr<ast::SelectStmt> CloneSelectStmt(const ast::SelectStmt& st);

std::unique_ptr<ast::TableExpr> CloneTableExpr(const ast::TableExpr& node) {
  switch (node.kind) {
    case ast::TableExprKind::TABLE_REF:
      return std::make_unique<ast::TableRefExpr>(
          static_cast<const ast::TableRefExpr&>(node).ref);

    case ast::TableExprKind::JOIN: {
      const auto& j = static_cast<const ast::JoinTableExpr&>(node);
      return std::make_unique<ast::JoinTableExpr>(
          j.join_type, j.left ? CloneTableExpr(*j.left) : nullptr,
          j.right ? CloneTableExpr(*j.right) : nullptr,
          j.condition ? CloneExpr(*j.condition) : nullptr, j.using_cols);
    }

    case ast::TableExprKind::SUBQUERY: {
      const auto& s = static_cast<const ast::SubqueryTableExpr&>(node);
      return std::make_unique<ast::SubqueryTableExpr>(
          s.query ? CloneSelectStmt(*s.query) : nullptr, s.alias,
          s.col_aliases);
    }

    case ast::TableExprKind::TABLE_FUNC: {
      const auto& tf = static_cast<const ast::TableFuncExpr&>(node);
      std::vector<std::unique_ptr<ast::Expr>> cloned_args;
      cloned_args.reserve(tf.args.size());
      for (const auto& a : tf.args) {
        cloned_args.push_back(a ? CloneExpr(*a) : nullptr);
      }
      return std::make_unique<ast::TableFuncExpr>(
          tf.func_name, std::move(cloned_args), tf.alias, tf.col_alias);
    }
  }
  return nullptr;
}

std::unique_ptr<ast::SelectStmt> CloneSelectStmt(const ast::SelectStmt& st) {
  auto copy = std::make_unique<ast::SelectStmt>();
  copy->ctes.reserve(st.ctes.size());
  for (const auto& cte : st.ctes) {
    copy->ctes.push_back(ast::CteDef{
        cte.name, cte.col_aliases,
        cte.query ? CloneSelectStmt(*cte.query) : nullptr});
  }
  copy->set_op = st.set_op;
  copy->set_left = st.set_left ? CloneSelectStmt(*st.set_left) : nullptr;
  copy->set_right = st.set_right ? CloneSelectStmt(*st.set_right) : nullptr;
  copy->values_rows.reserve(st.values_rows.size());
  for (const auto& row : st.values_rows) {
    std::vector<std::unique_ptr<ast::Expr>> cloned_row;
    cloned_row.reserve(row.size());
    for (const auto& cell : row) {
      cloned_row.push_back(cell ? CloneExpr(*cell) : nullptr);
    }
    copy->values_rows.push_back(std::move(cloned_row));
  }
  copy->targets.reserve(st.targets.size());
  for (const auto& t : st.targets) {
    copy->targets.push_back(ast::TargetEntry{
        t.expr ? CloneExpr(*t.expr) : nullptr,
        t.alias,
    });
  }
  copy->from_table = st.from_table;
  copy->from_expr = st.from_expr ? CloneTableExpr(*st.from_expr) : nullptr;
  copy->where_clause = st.where_clause ? CloneExpr(*st.where_clause) : nullptr;
  copy->distinct = st.distinct;
  copy->group_by.reserve(st.group_by.size());
  for (const auto& g : st.group_by) {
    copy->group_by.push_back(g ? CloneExpr(*g) : nullptr);
  }
  copy->having = st.having ? CloneExpr(*st.having) : nullptr;
  copy->order_by.reserve(st.order_by.size());
  for (const auto& ob : st.order_by) {
    copy->order_by.push_back(ast::OrderByItem{
        ob.expr ? CloneExpr(*ob.expr) : nullptr,
        ob.is_desc,
        ob.nulls_first,
    });
  }
  copy->limit = st.limit ? CloneExpr(*st.limit) : nullptr;
  copy->offset = st.offset ? CloneExpr(*st.offset) : nullptr;
  return copy;
}

// Deep-copies an unbound expression subtree.
// Used when desugaring SQL syntactic sugar (`x BETWEEN low AND high`,
// `x IN (v1, v2, ...)`) whose left-hand side appears multiple times in the
// resulting `BoolOpExpr` conjunction/disjunction.
std::unique_ptr<ast::Expr> CloneExpr(const ast::Expr& expr) {
  switch (expr.kind) {
    case ast::ExprKind::LITERAL: {
      const auto& e = static_cast<const ast::LiteralExpr&>(expr);
      return std::make_unique<ast::LiteralExpr>(e.value);
    }
    case ast::ExprKind::PARAM: {
      const auto& e = static_cast<const ast::ParamExpr&>(expr);
      return std::make_unique<ast::ParamExpr>(e.param_idx);
    }
    case ast::ExprKind::COLUMN_REF: {
      const auto& e = static_cast<const ast::ColumnRefExpr&>(expr);
      return std::make_unique<ast::ColumnRefExpr>(
          e.column_name, e.table_name, e.schema_name);
    }
    case ast::ExprKind::UNARY_OP: {
      const auto& e = static_cast<const ast::UnaryOpExpr&>(expr);
      return std::make_unique<ast::UnaryOpExpr>(
          e.op, e.arg ? CloneExpr(*e.arg) : nullptr);
    }
    case ast::ExprKind::BINARY_OP: {
      const auto& e = static_cast<const ast::BinaryOpExpr&>(expr);
      return std::make_unique<ast::BinaryOpExpr>(
          e.op, e.left ? CloneExpr(*e.left) : nullptr,
          e.right ? CloneExpr(*e.right) : nullptr);
    }
    case ast::ExprKind::BOOL_OP: {
      const auto& e = static_cast<const ast::BoolOpExpr&>(expr);
      std::vector<std::unique_ptr<ast::Expr>> cloned_args;
      cloned_args.reserve(e.args.size());
      for (const auto& arg : e.args) {
        cloned_args.push_back(arg ? CloneExpr(*arg) : nullptr);
      }
      return std::make_unique<ast::BoolOpExpr>(e.op, std::move(cloned_args));
    }
    case ast::ExprKind::NULL_TEST: {
      const auto& e = static_cast<const ast::NullTestExpr&>(expr);
      return std::make_unique<ast::NullTestExpr>(
          e.test_kind, e.arg ? CloneExpr(*e.arg) : nullptr);
    }
    case ast::ExprKind::TYPE_CAST: {
      const auto& e = static_cast<const ast::TypeCastExpr&>(expr);
      return std::make_unique<ast::TypeCastExpr>(
          e.arg ? CloneExpr(*e.arg) : nullptr, e.target_type, e.is_regclass,
          e.is_regtype);
    }
    case ast::ExprKind::STAR: {
      const auto& e = static_cast<const ast::StarExpr&>(expr);
      return std::make_unique<ast::StarExpr>(e.table_name, e.schema_name);
    }
    case ast::ExprKind::CASE: {
      const auto& e = static_cast<const ast::CaseExpr&>(expr);
      std::vector<ast::CaseWhen> cloned_whens;
      cloned_whens.reserve(e.whens.size());
      for (const auto& w : e.whens) {
        cloned_whens.push_back(ast::CaseWhen{
            w.cond ? CloneExpr(*w.cond) : nullptr,
            w.result ? CloneExpr(*w.result) : nullptr,
        });
      }
      return std::make_unique<ast::CaseExpr>(
          e.arg ? CloneExpr(*e.arg) : nullptr, std::move(cloned_whens),
          e.else_expr ? CloneExpr(*e.else_expr) : nullptr);
    }
    case ast::ExprKind::COALESCE: {
      const auto& e = static_cast<const ast::CoalesceExpr&>(expr);
      std::vector<std::unique_ptr<ast::Expr>> cloned_args;
      cloned_args.reserve(e.args.size());
      for (const auto& arg : e.args) {
        cloned_args.push_back(arg ? CloneExpr(*arg) : nullptr);
      }
      return std::make_unique<ast::CoalesceExpr>(std::move(cloned_args));
    }
    case ast::ExprKind::FUNC_CALL: {
      const auto& e = static_cast<const ast::FuncCallExpr&>(expr);
      std::vector<std::unique_ptr<ast::Expr>> cloned_args;
      cloned_args.reserve(e.args.size());
      for (const auto& arg : e.args) {
        cloned_args.push_back(arg ? CloneExpr(*arg) : nullptr);
      }
      return std::make_unique<ast::FuncCallExpr>(
          e.func_name, std::move(cloned_args), e.agg_star);
    }
    case ast::ExprKind::SUBQUERY: {
      const auto& e = static_cast<const ast::SubqueryExpr&>(expr);
      return std::make_unique<ast::SubqueryExpr>(
          e.sub_kind, e.test_expr ? CloneExpr(*e.test_expr) : nullptr,
          e.subquery ? CloneSelectStmt(*e.subquery) : nullptr);
    }
  }
  return nullptr;
}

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

// Converts a PostgreSQL `ParamRef` (`$1`, `$2`, ...) into `ast::ParamExpr`.
// Protobuf-JSON omits `"number"` when equal to `0` (`$0`), so missing `"number"`
// defaults to `0` and is rejected cleanly with SQLSTATE `42601`.
Result<std::unique_ptr<ast::Expr>> ParseParamRef(const json& param_ref) {
  auto number = ReadInt32Field(param_ref, "number", 0);
  if (!number.ok()) {
    return number.status();
  }
  if (number.value() <= 0) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "there is no parameter $" + std::to_string(number.value()));
  }
  return std::make_unique<ast::ParamExpr>(
      static_cast<uint32_t>(number.value()));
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

// Desugars `x [NOT] BETWEEN low AND high` from `libpg-query`'s `A_Expr`:
//   - `AEXPR_BETWEEN`:     `lexpr = x`, `rexpr = List[low, high]`
//       -> `x >= low AND x <= high`
//   - `AEXPR_NOT_BETWEEN`: `lexpr = x`, `rexpr = List[low, high]`
//       -> `x < low OR x > high`
//
// Preserves exact SQL 3-valued NULL logic (e.g. `3 NOT BETWEEN NULL AND 5` ->
// `3 < NULL OR 3 > 5` -> `NULL OR FALSE` -> `NULL`; `6 NOT BETWEEN NULL AND 5`
// -> `NULL OR TRUE` -> `TRUE`) while exposing `[low, high]` directly as
// conjunctive bounds to downstream index selection.
Result<std::unique_ptr<ast::Expr>> ParseBetweenAExpr(const json& a_expr,
                                                     bool is_not_between) {
  if (!HasField(a_expr, "lexpr") || !HasField(a_expr, "rexpr")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: BETWEEN A_Expr missing lexpr or rexpr");
  }

  auto rexpr_unwrapped = UnwrapNode(a_expr["rexpr"]);
  if (!rexpr_unwrapped.ok()) return rexpr_unwrapped.status();
  if (rexpr_unwrapped.value().first != "List") {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: BETWEEN A_Expr expected List rexpr");
  }

  const json& list_obj = *rexpr_unwrapped.value().second;
  if (!HasNonEmptyArray(list_obj, "items") || list_obj["items"].size() != 2) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: BETWEEN A_Expr expected 2 bounds");
  }

  auto lhs = ParseExpr(a_expr["lexpr"]);
  if (!lhs.ok()) return lhs.status();
  auto low = ParseExpr(list_obj["items"][0]);
  if (!low.ok()) return low.status();
  auto high = ParseExpr(list_obj["items"][1]);
  if (!high.ok()) return high.status();

  const ast::BinaryOp low_op =
      is_not_between ? ast::BinaryOp::LT : ast::BinaryOp::GE;
  const ast::BinaryOp high_op =
      is_not_between ? ast::BinaryOp::GT : ast::BinaryOp::LE;
  const ast::BoolOp comb_op =
      is_not_between ? ast::BoolOp::OR : ast::BoolOp::AND;

  std::vector<std::unique_ptr<ast::Expr>> args;
  args.reserve(2);
  args.push_back(std::make_unique<ast::BinaryOpExpr>(
      low_op, CloneExpr(*lhs.value()), std::move(low.value())));
  args.push_back(std::make_unique<ast::BinaryOpExpr>(
      high_op, std::move(lhs.value()), std::move(high.value())));

  return std::make_unique<ast::BoolOpExpr>(comb_op, std::move(args));
}

// Desugars `x [NOT] IN (v1, v2, ...)` from `libpg-query`'s `A_Expr`:
//   - `kind == "AEXPR_IN"`
//   - `name == ["="]` (`IN`)   -> `x = v1 OR x = v2 OR ...`
//   - `name == ["<>"]` (`NOT IN`) -> `x <> v1 AND x <> v2 AND ...`
//   - Single-element lists collapse directly to `x = v1` / `x <> v1` because
//     `ast::BoolOpExpr(AND/OR)` requires at least 2 operands.
//
// Preserves exact SQL 3-valued logic for NULL list items:
//   `1 NOT IN (2, NULL)` -> `1 <> 2 AND 1 <> NULL` -> `TRUE AND NULL` -> `NULL`
//   `1 NOT IN (1, NULL)` -> `1 <> 1 AND 1 <> NULL` -> `FALSE AND NULL` -> `FALSE`
Result<std::unique_ptr<ast::Expr>> ParseInAExpr(const json& a_expr) {
  if (!HasNonEmptyArray(a_expr, "name") || a_expr["name"].size() != 1) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: AEXPR_IN missing operator name");
  }
  auto op_name = ExtractPgStringNode(a_expr["name"][0]);
  if (!op_name.ok()) return op_name.status();

  bool is_not_in = false;
  if (op_name.value() == "=") {
    is_not_in = false;
  } else if (op_name.value() == "<>") {
    is_not_in = true;
  } else {
    return Unsupported("IN operator '" + op_name.value() + "'");
  }

  if (!HasField(a_expr, "lexpr") || !HasField(a_expr, "rexpr")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: AEXPR_IN missing lexpr or rexpr");
  }

  auto rexpr_unwrapped = UnwrapNode(a_expr["rexpr"]);
  if (!rexpr_unwrapped.ok()) return rexpr_unwrapped.status();
  if (rexpr_unwrapped.value().first != "List") {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: AEXPR_IN expected List rexpr");
  }

  const json& list_obj = *rexpr_unwrapped.value().second;
  if (!HasNonEmptyArray(list_obj, "items")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: AEXPR_IN expected non-empty List");
  }

  auto lhs = ParseExpr(a_expr["lexpr"]);
  if (!lhs.ok()) return lhs.status();

  const auto& items = list_obj["items"];
  const ast::BinaryOp cmp_op =
      is_not_in ? ast::BinaryOp::NEQ : ast::BinaryOp::EQ;

  if (items.size() == 1) {
    auto rhs = ParseExpr(items[0]);
    if (!rhs.ok()) return rhs.status();
    return std::make_unique<ast::BinaryOpExpr>(cmp_op, std::move(lhs.value()),
                                               std::move(rhs.value()));
  }

  std::vector<std::unique_ptr<ast::Expr>> comparisons;
  comparisons.reserve(items.size());
  for (size_t i = 0; i < items.size(); ++i) {
    auto rhs = ParseExpr(items[i]);
    if (!rhs.ok()) return rhs.status();

    std::unique_ptr<ast::Expr> item_lhs =
        (i + 1 == items.size()) ? std::move(lhs.value())
                                : CloneExpr(*lhs.value());
    comparisons.push_back(std::make_unique<ast::BinaryOpExpr>(
        cmp_op, std::move(item_lhs), std::move(rhs.value())));
  }

  const ast::BoolOp comb_op = is_not_in ? ast::BoolOp::AND : ast::BoolOp::OR;
  return std::make_unique<ast::BoolOpExpr>(comb_op, std::move(comparisons));
}

// Extracts an operator symbol from `A_Expr.name` (stripping `pg_catalog.`).
Result<std::string> ExtractOperatorName(const json& a_expr) {
  if (!HasNonEmptyArray(a_expr, "name")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: A_Expr missing operator name");
  }

  const auto& name_arr = a_expr["name"];
  if (name_arr.size() == 1) {
    return ExtractPgStringNode(name_arr[0]);
  }
  if (name_arr.size() == 2) {
    auto sch = ExtractPgStringNode(name_arr[0]);
    if (!sch.ok()) return sch.status();
    auto op = ExtractPgStringNode(name_arr[1]);
    if (!op.ok()) return op.status();
    if (ToLowerAscii(sch.value()) != "pg_catalog") {
      return Unsupported("custom schema operator '" + sch.value() + "." +
                         op.value() + "'");
    }
    return op.value();
  }
  return Unsupported("multi-part operator name");
}

Result<std::unique_ptr<ast::Expr>> ParseAExpr(const json& a_expr) {
  auto kind = ReadStringField(a_expr, "kind", "");
  if (!kind.ok()) return kind.status();

  if (kind.value() == "AEXPR_BETWEEN") {
    return ParseBetweenAExpr(a_expr, /*is_not_between=*/false);
  }
  if (kind.value() == "AEXPR_NOT_BETWEEN") {
    return ParseBetweenAExpr(a_expr, /*is_not_between=*/true);
  }
  if (kind.value() == "AEXPR_IN") {
    return ParseInAExpr(a_expr);
  }

  if (kind.value() == "AEXPR_LIKE" || kind.value() == "AEXPR_ILIKE") {
    if (!HasField(a_expr, "lexpr") || !HasField(a_expr, "rexpr")) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: LIKE/ILIKE A_Expr missing lexpr or rexpr");
    }
    auto op_name_res = ExtractOperatorName(a_expr);
    if (!op_name_res.ok()) return op_name_res.status();
    const std::string& op_name = op_name_res.value();

    auto lhs = ParseExpr(a_expr["lexpr"]);
    if (!lhs.ok()) return lhs.status();
    auto rhs = ParseExpr(a_expr["rexpr"]);
    if (!rhs.ok()) return rhs.status();

    const bool is_ilike = (kind.value() == "AEXPR_ILIKE");
    const ast::BinaryOp base_op =
        is_ilike ? ast::BinaryOp::ILIKE : ast::BinaryOp::LIKE;
    const bool negated =
        is_ilike ? (op_name == "!~~*") : (op_name == "!~~");
    const bool positive =
        is_ilike ? (op_name == "~~*") : (op_name == "~~");

    if (!positive && !negated) {
      return Unsupported("LIKE operator '" + op_name + "'");
    }

    auto cmp = std::make_unique<ast::BinaryOpExpr>(
        base_op, std::move(lhs.value()), std::move(rhs.value()));
    if (!negated) {
      return cmp;
    }

    // PostgreSQL models `NOT LIKE` / `NOT ILIKE` via operator names `!~~` and
    // `!~~*`; wrap in `NOT (...)` to preserve exact SQL 3-valued NULL logic.
    std::vector<std::unique_ptr<ast::Expr>> not_args;
    not_args.push_back(std::move(cmp));
    return std::make_unique<ast::BoolOpExpr>(ast::BoolOp::NOT,
                                             std::move(not_args));
  }

  if (kind.value() == "AEXPR_DISTINCT" ||
      kind.value() == "AEXPR_NOT_DISTINCT") {
    if (!HasField(a_expr, "lexpr") || !HasField(a_expr, "rexpr")) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Parser: IS [NOT] DISTINCT FROM missing lexpr or rexpr");
    }
    auto lhs = ParseExpr(a_expr["lexpr"]);
    if (!lhs.ok()) return lhs.status();
    auto rhs = ParseExpr(a_expr["rexpr"]);
    if (!rhs.ok()) return rhs.status();
    const ast::BinaryOp bop =
        (kind.value() == "AEXPR_DISTINCT")
            ? ast::BinaryOp::IS_DISTINCT_FROM
            : ast::BinaryOp::IS_NOT_DISTINCT_FROM;
    return std::make_unique<ast::BinaryOpExpr>(bop, std::move(lhs.value()),
                                               std::move(rhs.value()));
  }

  if (kind.value() == "AEXPR_NULLIF") {
    if (!HasField(a_expr, "lexpr") || !HasField(a_expr, "rexpr")) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: AEXPR_NULLIF missing lexpr or rexpr");
    }
    auto lhs = ParseExpr(a_expr["lexpr"]);
    if (!lhs.ok()) return lhs.status();
    auto rhs = ParseExpr(a_expr["rexpr"]);
    if (!rhs.ok()) return rhs.status();
    std::vector<std::unique_ptr<ast::Expr>> args;
    args.reserve(2);
    args.push_back(std::move(lhs.value()));
    args.push_back(std::move(rhs.value()));
    return std::make_unique<ast::FuncCallExpr>("nullif", std::move(args));
  }

  if (kind.value() == "AEXPR_OP_ANY" || kind.value() == "AEXPR_OP_ALL") {
    if (!HasField(a_expr, "lexpr") || !HasField(a_expr, "rexpr")) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: AEXPR_OP_ANY/ALL missing lexpr or rexpr");
    }
    auto op_name_res = ExtractOperatorName(a_expr);
    if (!op_name_res.ok()) return op_name_res.status();
    const std::string& op_name = op_name_res.value();
    if (op_name != "=" && op_name != "<>" && op_name != "!=" &&
        op_name != "<" && op_name != "<=" && op_name != ">" &&
        op_name != ">=" && op_name != "~" && op_name != "!~" &&
        op_name != "~*" && op_name != "!~*") {
      return Unsupported("quantified array operator '" + op_name + "'");
    }

    auto lhs = ParseExpr(a_expr["lexpr"]);
    if (!lhs.ok()) return lhs.status();
    auto rhs = ParseExpr(a_expr["rexpr"]);
    if (!rhs.ok()) return rhs.status();

    std::vector<std::unique_ptr<ast::Expr>> args;
    args.reserve(3);
    args.push_back(
        std::make_unique<ast::LiteralExpr>(Value::MakeText(op_name)));
    args.push_back(std::move(lhs.value()));
    args.push_back(std::move(rhs.value()));
    const char* fn = (kind.value() == "AEXPR_OP_ALL") ? "__array_op_all"
                                                      : "__array_op_any";
    return std::make_unique<ast::FuncCallExpr>(fn, std::move(args));
  }

  if (kind.value() != "AEXPR_OP") {
    return Unsupported("operator expression kind '" + kind.value() + "'");
  }

  auto op_name_res = ExtractOperatorName(a_expr);
  if (!op_name_res.ok()) return op_name_res.status();
  const std::string& op_name = op_name_res.value();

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
  } else if (op_name == "||") {
    bop = ast::BinaryOp::CONCAT;
  } else if (op_name == "~") {
    bop = ast::BinaryOp::REGEX_MATCH;
  } else if (op_name == "!~") {
    bop = ast::BinaryOp::REGEX_NOT_MATCH;
  } else if (op_name == "~*") {
    bop = ast::BinaryOp::REGEX_IMATCH;
  } else if (op_name == "!~*") {
    bop = ast::BinaryOp::REGEX_NOT_IMATCH;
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

  auto target_type = ParseTypeName(type_cast["typeName"], /*allow_array=*/true);
  if (!target_type.ok()) return target_type.status();

  // Only scalar `::regclass` / `::regtype` casts resolve catalog OIDs;
  // array variants (`::regclass[]`, `::regtype[]`) remain PG array TEXT.
  const bool is_array = HasNonEmptyArray(type_cast["typeName"], "arrayBounds");
  auto raw_res = ExtractBaseTypeName(type_cast["typeName"]);
  const bool is_regclass =
      !is_array && raw_res.ok() && raw_res.value() == "regclass";
  const bool is_regtype =
      !is_array && raw_res.ok() && raw_res.value() == "regtype";

  return std::make_unique<ast::TypeCastExpr>(
      std::move(arg.value()), target_type.value(), is_regclass, is_regtype);
}

Result<std::unique_ptr<ast::Expr>> ParseCaseExpr(const json& case_expr) {
  if (!HasNonEmptyArray(case_expr, "args")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: CaseExpr missing WHEN clauses");
  }

  std::unique_ptr<ast::Expr> arg;
  if (HasField(case_expr, "arg")) {
    auto arg_res = ParseExpr(case_expr["arg"]);
    if (!arg_res.ok()) return arg_res.status();
    arg = std::move(arg_res.value());
  }

  std::vector<ast::CaseWhen> whens;
  whens.reserve(case_expr["args"].size());
  for (const auto& w_node : case_expr["args"]) {
    auto w_unwrapped = UnwrapNode(w_node);
    if (!w_unwrapped.ok()) return w_unwrapped.status();
    if (w_unwrapped.value().first != "CaseWhen") {
      return Unsupported("unexpected node inside CaseExpr.args");
    }
    const json& w_obj = *w_unwrapped.value().second;
    if (!HasField(w_obj, "expr") || !HasField(w_obj, "result")) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: CaseWhen missing expr or result");
    }
    auto cond = ParseExpr(w_obj["expr"]);
    if (!cond.ok()) return cond.status();
    auto res = ParseExpr(w_obj["result"]);
    if (!res.ok()) return res.status();
    whens.push_back(ast::CaseWhen{std::move(cond.value()),
                                  std::move(res.value())});
  }

  std::unique_ptr<ast::Expr> else_expr;
  if (HasField(case_expr, "defresult")) {
    auto def_res = ParseExpr(case_expr["defresult"]);
    if (!def_res.ok()) return def_res.status();
    else_expr = std::move(def_res.value());
  }

  return std::make_unique<ast::CaseExpr>(std::move(arg), std::move(whens),
                                         std::move(else_expr));
}

Result<std::unique_ptr<ast::Expr>> ParseCoalesceExpr(const json& coal_expr) {
  if (!HasNonEmptyArray(coal_expr, "args")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: CoalesceExpr missing args");
  }

  std::vector<std::unique_ptr<ast::Expr>> args;
  args.reserve(coal_expr["args"].size());
  for (const auto& a_node : coal_expr["args"]) {
    auto a_res = ParseExpr(a_node);
    if (!a_res.ok()) return a_res.status();
    args.push_back(std::move(a_res.value()));
  }

  return std::make_unique<ast::CoalesceExpr>(std::move(args));
}

// `libpg-query` parses `NULLIF(a, b)` as a `NullIfExpr` node containing
// `args: [a, b]` (or `A_Expr` `AEXPR_NULLIF` handled in `ParseAExpr`).
Result<std::unique_ptr<ast::Expr>> ParseNullIfExpr(const json& nullif_expr) {
  std::vector<std::unique_ptr<ast::Expr>> args;
  if (HasNonEmptyArray(nullif_expr, "args")) {
    args.reserve(nullif_expr["args"].size());
    for (const auto& a_node : nullif_expr["args"]) {
      auto a_res = ParseExpr(a_node);
      if (!a_res.ok()) return a_res.status();
      args.push_back(std::move(a_res.value()));
    }
  } else if (HasField(nullif_expr, "lexpr") && HasField(nullif_expr, "rexpr")) {
    auto lhs = ParseExpr(nullif_expr["lexpr"]);
    if (!lhs.ok()) return lhs.status();
    auto rhs = ParseExpr(nullif_expr["rexpr"]);
    if (!rhs.ok()) return rhs.status();
    args.push_back(std::move(lhs.value()));
    args.push_back(std::move(rhs.value()));
  } else {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: NullIfExpr missing arguments");
  }

  return std::make_unique<ast::FuncCallExpr>("nullif", std::move(args));
}

Result<std::unique_ptr<ast::Expr>> ParseFuncCall(const json& fc) {
  // M3 supports scalar built-ins plus COUNT(*), COUNT(x), SUM(x), AVG(x),
  // MIN(x), MAX(x). Aggregate modifiers (DISTINCT, FILTER, ORDER BY, WITHIN
  // GROUP), VARIADIC, and window functions (OVER) remain M4+ and return 0A000.
  auto agg_star = ReadBoolField(fc, "agg_star", false);
  if (!agg_star.ok()) return agg_star.status();

  auto agg_distinct = ReadBoolField(fc, "agg_distinct", false);
  if (!agg_distinct.ok()) return agg_distinct.status();
  if (agg_distinct.value()) return Unsupported("DISTINCT in function call");

  if (HasField(fc, "over")) return Unsupported("window functions (OVER)");
  if (HasNonEmptyArray(fc, "agg_order")) {
    return Unsupported("ORDER BY in function call");
  }
  if (HasField(fc, "agg_filter")) {
    return Unsupported("FILTER clause on function call");
  }

  auto agg_within_group = ReadBoolField(fc, "agg_within_group", false);
  if (!agg_within_group.ok()) return agg_within_group.status();
  if (agg_within_group.value()) {
    return Unsupported("WITHIN GROUP in function call");
  }

  auto func_variadic = ReadBoolField(fc, "func_variadic", false);
  if (!func_variadic.ok()) return func_variadic.status();
  if (func_variadic.value()) return Unsupported("VARIADIC function call");

  if (!HasNonEmptyArray(fc, "funcname")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: FuncCall missing funcname");
  }

  const auto& name_arr = fc["funcname"];
  std::string raw_name;
  if (name_arr.size() == 1) {
    auto s = ExtractPgStringNode(name_arr[0]);
    if (!s.ok()) return s.status();
    raw_name = std::move(s.value());
  } else if (name_arr.size() == 2) {
    auto sch = ExtractPgStringNode(name_arr[0]);
    if (!sch.ok()) return sch.status();
    auto fn = ExtractPgStringNode(name_arr[1]);
    if (!fn.ok()) return fn.status();
    if (ToLowerAscii(sch.value()) != "pg_catalog") {
      return Unsupported("schema-qualified function '" + sch.value() + "." +
                         fn.value() + "'");
    }
    raw_name = std::move(fn.value());
  } else {
    return Unsupported("multi-part function name");
  }

  const std::string func_name = ToLowerAscii(raw_name);
  const bool is_known_scalar =
      (func_name == "abs" || func_name == "lower" || func_name == "upper" ||
       func_name == "length" || func_name == "char_length" ||
       func_name == "character_length" || func_name == "nullif" ||
       func_name == "pg_get_userbyid" ||
       func_name == "pg_table_is_visible" || func_name == "format_type" ||
       func_name == "pg_get_expr" || func_name == "pg_get_indexdef" ||
       func_name == "pg_get_constraintdef" ||
       func_name == "pg_partition_ancestors" ||
       func_name == "pg_get_statisticsobjdef_columns" ||
       func_name == "pg_relation_is_publishable" ||
       func_name == "array_upper" ||
       func_name == "current_schema" || func_name == "current_database" ||
       func_name == "version" || func_name == "array_to_string");
  const bool is_known_agg =
      (func_name == "count" || func_name == "sum" || func_name == "avg" ||
       func_name == "min" || func_name == "max" || func_name == "string_agg");

  if (!is_known_scalar && !is_known_agg) {
    return Unsupported("function '" + func_name + "'");
  }

  std::vector<std::unique_ptr<ast::Expr>> args;
  if (HasNonEmptyArray(fc, "args")) {
    if (agg_star.value()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "cannot mix '*' with arguments in function call");
    }
    args.reserve(fc["args"].size());
    for (const auto& a_node : fc["args"]) {
      auto a_res = ParseExpr(a_node);
      if (!a_res.ok()) return a_res.status();
      args.push_back(std::move(a_res.value()));
    }
  }

  return std::make_unique<ast::FuncCallExpr>(func_name, std::move(args),
                                             agg_star.value());
}

Result<std::unique_ptr<ast::SelectStmt>> ParseSelectStmtNode(const json& stmt);

// Parses PostgreSQL `SubLink` expression subqueries:
//   - `EXISTS_SUBLINK` -> `SubqueryKind::EXISTS`
//   - `ANY_SUBLINK` with empty `operName` (`IN`) or `"="` (`= ANY`) ->
//     `SubqueryKind::IN_SUBQUERY`
//   - `EXPR_SUBLINK` -> `SubqueryKind::SCALAR`
//   - `ARRAY_SUBLINK` -> `SubqueryKind::ARRAY`
// Rejects `ALL_SUBLINK`, `ROWCOMPARE_SUBLINK`, `MULTIEXPR_SUBLINK`, and
// non-`=` `ANY_SUBLINK` operators with SQLSTATE `0A000`.
Result<std::unique_ptr<ast::Expr>> ParseSubLink(const json& sublink) {
  auto type_res = ReadStringField(sublink, "subLinkType", "");
  if (!type_res.ok()) return type_res.status();
  const std::string& sub_type = type_res.value();

  ast::SubqueryKind sub_kind;
  std::unique_ptr<ast::Expr> test_expr;

  if (sub_type == "EXISTS_SUBLINK") {
    sub_kind = ast::SubqueryKind::EXISTS;
    if (HasField(sublink, "testexpr")) {
      return Unsupported("EXISTS subquery with testexpr");
    }
  } else if (sub_type == "EXPR_SUBLINK") {
    sub_kind = ast::SubqueryKind::SCALAR;
    if (HasField(sublink, "testexpr")) {
      return Unsupported("scalar subquery with testexpr");
    }
  } else if (sub_type == "ARRAY_SUBLINK") {
    sub_kind = ast::SubqueryKind::ARRAY;
    if (HasField(sublink, "testexpr")) {
      return Unsupported("ARRAY subquery with testexpr");
    }
  } else if (sub_type == "ANY_SUBLINK") {
    if (HasNonEmptyArray(sublink, "operName")) {
      const auto& op_arr = sublink["operName"];
      std::string op_name;
      if (op_arr.size() == 1) {
        auto s = ExtractPgStringNode(op_arr[0]);
        if (!s.ok()) return s.status();
        op_name = std::move(s.value());
      } else if (op_arr.size() == 2) {
        auto sch = ExtractPgStringNode(op_arr[0]);
        if (!sch.ok()) return sch.status();
        auto op = ExtractPgStringNode(op_arr[1]);
        if (!op.ok()) return op.status();
        if (ToLowerAscii(sch.value()) != "pg_catalog") {
          return Unsupported("ANY subquery operator '" + sch.value() + "." +
                             op.value() + "'");
        }
        op_name = std::move(op.value());
      } else {
        return Unsupported("multi-part ANY subquery operator");
      }

      if (op_name != "=") {
        return Unsupported("ANY subquery operator '" + op_name + "'");
      }
    }

    if (!HasField(sublink, "testexpr")) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: ANY_SUBLINK missing testexpr");
    }
    auto test_res = ParseExpr(sublink["testexpr"]);
    if (!test_res.ok()) return test_res.status();
    test_expr = std::move(test_res.value());
    sub_kind = ast::SubqueryKind::IN_SUBQUERY;
  } else {
    return Unsupported("subquery link type '" + sub_type + "'");
  }

  if (!HasField(sublink, "subselect")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: SubLink missing subselect");
  }
  auto sub_unwrapped = UnwrapNode(sublink["subselect"]);
  if (!sub_unwrapped.ok()) return sub_unwrapped.status();
  if (sub_unwrapped.value().first != "SelectStmt") {
    return Unsupported("non-SELECT subquery expression");
  }

  auto inner_sel = ParseSelectStmtNode(*sub_unwrapped.value().second);
  if (!inner_sel.ok()) return inner_sel.status();

  return std::make_unique<ast::SubqueryExpr>(
      sub_kind, std::move(test_expr), std::move(inner_sel.value()));
}

// Accepts standard no-op collations (`default`, `C`, `POSIX`, optionally
// prefixed with `pg_catalog.`) by unwrapping `CollateClause.arg`; rejects
// locale-specific collations cleanly with SQLSTATE `0A000`.
Result<std::unique_ptr<ast::Expr>> ParseCollateClause(const json& coll) {
  if (!HasField(coll, "arg") || !HasNonEmptyArray(coll, "collname")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: CollateClause missing arg or collname");
  }

  const auto& names = coll["collname"];
  std::string coll_base;
  std::string full_name;
  if (names.size() == 1) {
    auto s = ExtractPgStringNode(names[0]);
    if (!s.ok()) return s.status();
    full_name = s.value();
    coll_base = ToLowerAscii(s.value());
  } else if (names.size() == 2) {
    auto sch = ExtractPgStringNode(names[0]);
    if (!sch.ok()) return sch.status();
    auto col = ExtractPgStringNode(names[1]);
    if (!col.ok()) return col.status();
    full_name = sch.value() + "." + col.value();
    if (ToLowerAscii(sch.value()) != "pg_catalog") {
      return Unsupported("collation '" + full_name + "'");
    }
    coll_base = ToLowerAscii(col.value());
  } else {
    return Unsupported("multi-part collation name");
  }

  if (coll_base != "default" && coll_base != "c" && coll_base != "posix") {
    return Unsupported("collation '" + full_name + "'");
  }

  return ParseExpr(coll["arg"]);
}

// Translates PostgreSQL's parens-free SQL value keywords (`CURRENT_SCHEMA`,
// `CURRENT_CATALOG`) into zero-argument built-in function calls.
Result<std::unique_ptr<ast::Expr>> ParseSQLValueFunction(const json& svf) {
  auto op = ReadStringField(svf, "op", "");
  if (!op.ok()) return op.status();
  if (op.value() == "SVFOP_CURRENT_SCHEMA") {
    return std::make_unique<ast::FuncCallExpr>(
        "current_schema", std::vector<std::unique_ptr<ast::Expr>>{});
  }
  if (op.value() == "SVFOP_CURRENT_CATALOG") {
    return std::make_unique<ast::FuncCallExpr>(
        "current_database", std::vector<std::unique_ptr<ast::Expr>>{});
  }
  return Unsupported("SQL value function '" + op.value() + "'");
}

Result<std::unique_ptr<ast::Expr>> ParseIndirection(const json& ind) {
  if (!HasField(ind, "arg") || !HasNonEmptyArray(ind, "indirection")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: A_Indirection missing arg or indirection");
  }

  auto cur_res = ParseExpr(ind["arg"]);
  if (!cur_res.ok()) return cur_res.status();
  std::unique_ptr<ast::Expr> cur = std::move(cur_res.value());

  for (const auto& step : ind["indirection"]) {
    auto unwrapped = UnwrapNode(step);
    if (!unwrapped.ok()) return unwrapped.status();
    if (unwrapped.value().first != "A_Indices") {
      return Unsupported("indirection node '" +
                         std::string(unwrapped.value().first) + "'");
    }
    const json& idx = *unwrapped.value().second;
    auto is_slice = ReadBoolField(idx, "is_slice", false);
    if (!is_slice.ok()) return is_slice.status();
    if (is_slice.value() || HasField(idx, "lidx") || !HasField(idx, "uidx")) {
      return Unsupported("array slice subscript");
    }
    auto idx_expr = ParseExpr(idx["uidx"]);
    if (!idx_expr.ok()) return idx_expr.status();

    std::vector<std::unique_ptr<ast::Expr>> args;
    args.reserve(2);
    args.push_back(std::move(cur));
    args.push_back(std::move(idx_expr.value()));
    cur = std::make_unique<ast::FuncCallExpr>("__array_subscript",
                                              std::move(args));
  }
  return cur;
}

Result<std::unique_ptr<ast::Expr>> ParseExpr(const json& node) {
  auto unwrapped = UnwrapNode(node);
  if (!unwrapped.ok()) return unwrapped.status();
  const auto [tag, payload] = unwrapped.value();

  if (tag == "A_Const") return ParseAConst(*payload);
  if (tag == "ParamRef") return ParseParamRef(*payload);
  if (tag == "ColumnRef") return ParseColumnRef(*payload);
  if (tag == "A_Expr") return ParseAExpr(*payload);
  if (tag == "BoolExpr") return ParseBoolExpr(*payload);
  if (tag == "NullTest") return ParseNullTest(*payload);
  if (tag == "TypeCast") return ParseTypeCast(*payload);
  if (tag == "CaseExpr") return ParseCaseExpr(*payload);
  if (tag == "CoalesceExpr") return ParseCoalesceExpr(*payload);
  if (tag == "NullIfExpr") return ParseNullIfExpr(*payload);
  if (tag == "FuncCall") return ParseFuncCall(*payload);
  if (tag == "SubLink") return ParseSubLink(*payload);
  if (tag == "CollateClause") return ParseCollateClause(*payload);
  if (tag == "SQLValueFunction") return ParseSQLValueFunction(*payload);
  if (tag == "A_Indirection") return ParseIndirection(*payload);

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
  if (remove_type.value() != "OBJECT_TABLE" &&
      remove_type.value() != "OBJECT_INDEX") {
    return Unsupported("DROP " + remove_type.value());
  }

  auto behavior = ReadStringField(stmt, "behavior", "");
  if (!behavior.ok()) return behavior.status();
  if (!behavior.value().empty() && behavior.value() != "DROP_RESTRICT") {
    return Unsupported("DROP ... CASCADE");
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
    return Unsupported("dropping multiple objects in one DROP statement");
  }

  // Each target in `DropStmt.objects` for OBJECT_TABLE and OBJECT_INDEX is a
  // `List` of `String` nodes representing `[name]` or `[schema, name]`.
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
    return Unsupported("cross-database catalog qualification in DROP");
  }

  std::string schema_name;
  std::string obj_name;
  if (items.size() == 1) {
    auto name = ExtractPgStringNode(items[0]);
    if (!name.ok()) return name.status();
    obj_name = std::move(name.value());
  } else {
    auto sch = ExtractPgStringNode(items[0]);
    if (!sch.ok()) return sch.status();
    auto name = ExtractPgStringNode(items[1]);
    if (!name.ok()) return name.status();
    schema_name = std::move(sch.value());
    obj_name = std::move(name.value());
  }

  auto missing_ok = ReadBoolField(stmt, "missing_ok", false);
  if (!missing_ok.ok()) return missing_ok.status();

  if (remove_type.value() == "OBJECT_INDEX") {
    auto out = std::make_unique<ast::DropIndexStmt>();
    out->schema_name = std::move(schema_name);
    out->index_name = std::move(obj_name);
    out->if_exists = missing_ok.value();
    return out;
  }

  auto out = std::make_unique<ast::DropTableStmt>();
  out->schema_name = std::move(schema_name);
  out->table_name = std::move(obj_name);
  out->if_exists = missing_ok.value();
  return out;
}

// Parses `SelectStmt.valuesLists` into bound expression rows shared between
// `INSERT INTO ... VALUES` and standalone `VALUES (...)` queries.
Result<std::vector<std::vector<std::unique_ptr<ast::Expr>>>> ParseValuesLists(
    const json& values_lists) {
  std::vector<std::vector<std::unique_ptr<ast::Expr>>> rows;
  rows.reserve(values_lists.size());

  for (const auto& row_node : values_lists) {
    auto row_unwrapped = UnwrapNode(row_node);
    if (!row_unwrapped.ok()) return row_unwrapped.status();
    if (row_unwrapped.value().first != "List") {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: expected List for VALUES row");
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
    rows.push_back(std::move(row_exprs));
  }

  return rows;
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

  auto rows_res = ParseValuesLists(inner_sel["valuesLists"]);
  if (!rows_res.ok()) return rows_res.status();
  out->values_rows = std::move(rows_res.value());

  return out;
}

Result<std::unique_ptr<ast::SelectStmt>> ParseSelectStmtNode(const json& stmt);

// Recursively converts a `FROM`-clause item (`RangeVar`, `RangeSubselect`, or
// `JoinExpr`) into `ast::TableExpr`. Rejects `LATERAL`, table functions,
// `NATURAL JOIN`, and aliases attached directly to parenthesized `JoinExpr`s
// with `0A000`, and requires an explicit alias on `RangeSubselect` (`42601`).
Result<std::unique_ptr<ast::TableExpr>> ParseTableExpr(const json& node) {
  auto unwrapped = UnwrapNode(node);
  if (!unwrapped.ok()) return unwrapped.status();
  const auto [tag, payload] = unwrapped.value();

  if (tag == "RangeVar") {
    auto ref = ParseRangeVar(*payload, /*allow_alias=*/true);
    if (!ref.ok()) return ref.status();
    return std::make_unique<ast::TableRefExpr>(std::move(ref.value()));
  }

  if (tag == "RangeSubselect") {
    const json& sub = *payload;

    auto lateral = ReadBoolField(sub, "lateral", false);
    if (!lateral.ok()) return lateral.status();
    if (lateral.value()) {
      return Unsupported("LATERAL subquery");
    }

    if (!HasField(sub, "alias")) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "subquery in FROM must have an alias");
    }
    const json& alias_obj = sub["alias"];
    auto alias_name = ReadStringField(alias_obj, "aliasname", "");
    if (!alias_name.ok()) return alias_name.status();
    if (alias_name.value().empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "subquery in FROM must have an alias");
    }

    std::vector<std::string> col_aliases;
    if (HasNonEmptyArray(alias_obj, "colnames")) {
      col_aliases.reserve(alias_obj["colnames"].size());
      for (const auto& col_node : alias_obj["colnames"]) {
        auto col_name = ExtractPgStringNode(col_node);
        if (!col_name.ok()) return col_name.status();
        col_aliases.push_back(std::move(col_name.value()));
      }
    }

    if (!HasField(sub, "subquery")) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: RangeSubselect missing subquery");
    }
    auto sub_unwrapped = UnwrapNode(sub["subquery"]);
    if (!sub_unwrapped.ok()) return sub_unwrapped.status();
    if (sub_unwrapped.value().first != "SelectStmt") {
      return Unsupported("non-SELECT subquery in FROM");
    }

    auto inner_sel = ParseSelectStmtNode(*sub_unwrapped.value().second);
    if (!inner_sel.ok()) return inner_sel.status();

    return std::make_unique<ast::SubqueryTableExpr>(
        std::move(inner_sel.value()), std::move(alias_name.value()),
        std::move(col_aliases));
  }

  if (tag == "RangeFunction") {
    const json& rf = *payload;
    auto lateral = ReadBoolField(rf, "lateral", false);
    if (!lateral.ok()) return lateral.status();
    if (lateral.value()) {
      return Unsupported("LATERAL table function");
    }
    auto ordinality = ReadBoolField(rf, "ordinality", false);
    if (!ordinality.ok()) return ordinality.status();
    if (ordinality.value()) {
      return Unsupported("WITH ORDINALITY table function");
    }
    auto is_rowsfrom = ReadBoolField(rf, "is_rowsfrom", false);
    if (!is_rowsfrom.ok()) return is_rowsfrom.status();
    if (is_rowsfrom.value()) {
      return Unsupported("ROWS FROM table function");
    }
    if (HasNonEmptyArray(rf, "coldeflist")) {
      return Unsupported("column definition list on table function");
    }
    if (!HasNonEmptyArray(rf, "functions") || rf["functions"].size() != 1) {
      return Unsupported("multi-function RangeFunction");
    }

    auto fn_pair = UnwrapNode(rf["functions"][0]);
    if (!fn_pair.ok()) return fn_pair.status();
    const json* fc_node = &rf["functions"][0];
    if (fn_pair.value().first == "List") {
      const json& pair_list = *fn_pair.value().second;
      if (!HasNonEmptyArray(pair_list, "items")) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: empty RangeFunction item list");
      }
      fc_node = &pair_list["items"][0];
    }

    auto fc_unwrapped = UnwrapNode(*fc_node);
    if (!fc_unwrapped.ok()) return fc_unwrapped.status();
    if (fc_unwrapped.value().first != "FuncCall") {
      return Unsupported("non-FuncCall in RangeFunction");
    }
    const json& fc = *fc_unwrapped.value().second;
    if (!HasNonEmptyArray(fc, "funcname")) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: RangeFunction FuncCall missing funcname");
    }
    const auto& name_arr = fc["funcname"];
    std::string raw_name;
    if (name_arr.size() == 1) {
      auto s = ExtractPgStringNode(name_arr[0]);
      if (!s.ok()) return s.status();
      raw_name = std::move(s.value());
    } else if (name_arr.size() == 2) {
      auto sch = ExtractPgStringNode(name_arr[0]);
      if (!sch.ok()) return sch.status();
      auto fn = ExtractPgStringNode(name_arr[1]);
      if (!fn.ok()) return fn.status();
      if (ToLowerAscii(sch.value()) != "pg_catalog") {
        return Unsupported("schema-qualified table function '" + sch.value() +
                           "." + fn.value() + "'");
      }
      raw_name = std::move(fn.value());
    } else {
      return Unsupported("multi-part table function name");
    }

    const std::string func_name = ToLowerAscii(raw_name);
    if (func_name != "generate_series") {
      return Unsupported("table function '" + func_name + "'");
    }

    std::vector<std::unique_ptr<ast::Expr>> args;
    if (HasNonEmptyArray(fc, "args")) {
      args.reserve(fc["args"].size());
      for (const auto& a_node : fc["args"]) {
        auto a_res = ParseExpr(a_node);
        if (!a_res.ok()) return a_res.status();
        args.push_back(std::move(a_res.value()));
      }
    }

    std::string alias_name = func_name;
    std::string col_alias;
    if (HasField(rf, "alias")) {
      const json& alias_obj = rf["alias"];
      auto an = ReadStringField(alias_obj, "aliasname", "");
      if (!an.ok()) return an.status();
      if (!an.value().empty()) {
        alias_name = std::move(an.value());
      }
      if (HasNonEmptyArray(alias_obj, "colnames")) {
        if (alias_obj["colnames"].size() != 1) {
          return Unsupported("multi-column table function alias");
        }
        auto cn = ExtractPgStringNode(alias_obj["colnames"][0]);
        if (!cn.ok()) return cn.status();
        col_alias = std::move(cn.value());
      }
    }

    return std::make_unique<ast::TableFuncExpr>(
        func_name, std::move(args), std::move(alias_name),
        std::move(col_alias));
  }

  if (tag == "JoinExpr") {
    const json& join = *payload;

    auto is_natural = ReadBoolField(join, "isNatural", false);
    if (!is_natural.ok()) return is_natural.status();
    if (is_natural.value()) {
      return Unsupported("NATURAL JOIN");
    }

    if (HasField(join, "alias")) {
      return Unsupported("alias on JOIN expression");
    }
    if (HasField(join, "join_using_alias")) {
      return Unsupported("JOIN USING alias");
    }

    if (!HasField(join, "larg") || !HasField(join, "rarg")) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: JoinExpr missing larg or rarg");
    }

    auto left = ParseTableExpr(join["larg"]);
    if (!left.ok()) return left.status();
    auto right = ParseTableExpr(join["rarg"]);
    if (!right.ok()) return right.status();

    const bool has_quals = HasField(join, "quals");
    const bool has_using = HasNonEmptyArray(join, "usingClause");
    if (has_quals && has_using) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "cannot specify both ON and USING in JOIN");
    }

    auto jtype_str = ReadStringField(join, "jointype", "");
    if (!jtype_str.ok()) return jtype_str.status();

    ast::JoinType jtype;
    if (jtype_str.value() == "JOIN_INNER") {
      // PostgreSQL emits `jointype: "JOIN_INNER"` with neither `quals` nor
      // `usingClause` for `a CROSS JOIN b`.
      jtype = (!has_quals && !has_using) ? ast::JoinType::CROSS
                                         : ast::JoinType::INNER;
    } else if (jtype_str.value() == "JOIN_LEFT") {
      jtype = ast::JoinType::LEFT;
    } else if (jtype_str.value() == "JOIN_RIGHT") {
      jtype = ast::JoinType::RIGHT;
    } else if (jtype_str.value() == "JOIN_FULL") {
      jtype = ast::JoinType::FULL;
    } else {
      return Unsupported("join type '" + jtype_str.value() + "'");
    }

    std::unique_ptr<ast::Expr> cond;
    if (has_quals) {
      auto cond_res = ParseExpr(join["quals"]);
      if (!cond_res.ok()) return cond_res.status();
      cond = std::move(cond_res.value());
    }

    std::vector<std::string> using_cols;
    if (has_using) {
      using_cols.reserve(join["usingClause"].size());
      for (const auto& u_node : join["usingClause"]) {
        auto col_name = ExtractPgStringNode(u_node);
        if (!col_name.ok()) return col_name.status();
        using_cols.push_back(std::move(col_name.value()));
      }
    }

    return std::make_unique<ast::JoinTableExpr>(
        jtype, std::move(left.value()), std::move(right.value()),
        std::move(cond), std::move(using_cols));
  }

  return Unsupported("FROM item '" + std::string(tag) + "'");
}

// Parses `SelectStmt.withClause` into non-recursive `ast::CteDef` entries.
// Rejects `WITH RECURSIVE`, `SEARCH`/`CYCLE` clauses, `MATERIALIZED` hints,
// and non-`SELECT` (DML) CTE bodies with SQLSTATE `0A000`.
Status ParseWithClause(const json& with_clause,
                       std::vector<ast::CteDef>* out_ctes) {
  if (!with_clause.is_object()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: malformed WithClause object");
  }

  auto recursive = ReadBoolField(with_clause, "recursive", false);
  if (!recursive.ok()) return recursive.status();
  if (recursive.value()) {
    return Unsupported("WITH RECURSIVE");
  }

  if (!HasNonEmptyArray(with_clause, "ctes")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: WithClause missing ctes array");
  }

  const auto& ctes = with_clause["ctes"];
  out_ctes->reserve(ctes.size());

  for (const auto& cte_node : ctes) {
    auto unwrapped = UnwrapNode(cte_node);
    if (!unwrapped.ok()) return unwrapped.status();
    if (unwrapped.value().first != "CommonTableExpr") {
      return Unsupported("unexpected node inside WithClause.ctes");
    }
    const json& cte = *unwrapped.value().second;

    auto cte_recursive = ReadBoolField(cte, "cterecursive", false);
    if (!cte_recursive.ok()) return cte_recursive.status();
    if (cte_recursive.value()) {
      return Unsupported("WITH RECURSIVE");
    }

    if (HasField(cte, "search_clause")) {
      return Unsupported("CTE SEARCH clause");
    }
    if (HasField(cte, "cycle_clause")) {
      return Unsupported("CTE CYCLE clause");
    }

    auto materialized = ReadStringField(cte, "ctematerialized", "");
    if (!materialized.ok()) return materialized.status();
    if (!materialized.value().empty() &&
        materialized.value() != "CTEMaterializeDefault") {
      return Unsupported("MATERIALIZED / NOT MATERIALIZED CTE modifier");
    }

    auto ctename = ReadStringField(cte, "ctename", "");
    if (!ctename.ok()) return ctename.status();
    if (ctename.value().empty()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: CommonTableExpr missing ctename");
    }

    std::vector<std::string> col_aliases;
    if (HasNonEmptyArray(cte, "aliascolnames")) {
      col_aliases.reserve(cte["aliascolnames"].size());
      for (const auto& col_node : cte["aliascolnames"]) {
        auto col_name = ExtractPgStringNode(col_node);
        if (!col_name.ok()) return col_name.status();
        col_aliases.push_back(std::move(col_name.value()));
      }
    }

    if (!HasField(cte, "ctequery")) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: CommonTableExpr missing ctequery");
    }
    auto query_unwrapped = UnwrapNode(cte["ctequery"]);
    if (!query_unwrapped.ok()) return query_unwrapped.status();
    if (query_unwrapped.value().first != "SelectStmt") {
      return Unsupported("non-SELECT CTE body");
    }

    auto cte_query = ParseSelectStmtNode(*query_unwrapped.value().second);
    if (!cte_query.ok()) return cte_query.status();

    out_ctes->push_back(ast::CteDef{std::move(ctename.value()),
                                    std::move(col_aliases),
                                    std::move(cte_query.value())});
  }

  return Status::Ok();
}

Result<std::unique_ptr<ast::SelectStmt>> ParseSelectStmtNode(const json& stmt) {
  // Reject M4+ SELECT clauses explicitly with 0A000 so unsupported features
  // are never silently dropped.
  if (HasField(stmt, "intoClause")) {
    return Unsupported("SELECT ... INTO");
  }
  if (HasNonEmptyArray(stmt, "windowClause")) {
    return Unsupported("WINDOW clause");
  }
  if (HasNonEmptyArray(stmt, "lockingClause")) {
    return Unsupported("FOR UPDATE / FOR SHARE");
  }

  auto group_distinct = ReadBoolField(stmt, "groupDistinct", false);
  if (!group_distinct.ok()) return group_distinct.status();
  if (group_distinct.value()) {
    return Unsupported("GROUP BY DISTINCT");
  }

  auto limit_option = ReadStringField(stmt, "limitOption", "");
  if (!limit_option.ok()) return limit_option.status();
  if (limit_option.value() == "LIMIT_OPTION_WITH_TIES") {
    return Unsupported("LIMIT / FETCH WITH TIES");
  }

  auto out = std::make_unique<ast::SelectStmt>();

  if (HasField(stmt, "withClause")) {
    Status w_st = ParseWithClause(stmt["withClause"], &out->ctes);
    if (!w_st.ok()) return w_st;
  }

  auto parse_order_and_limit = [&]() -> Status {
    // Optional `ORDER BY` sort specification list.
    if (HasNonEmptyArray(stmt, "sortClause")) {
      const auto& sort_arr = stmt["sortClause"];
      out->order_by.reserve(sort_arr.size());
      for (const auto& s_node : sort_arr) {
        auto s_unwrapped = UnwrapNode(s_node);
        if (!s_unwrapped.ok()) return s_unwrapped.status();
        if (s_unwrapped.value().first != "SortBy") {
          return Unsupported("unexpected node in ORDER BY");
        }
        const json& sb = *s_unwrapped.value().second;

        auto dir_res = ReadStringField(sb, "sortby_dir", "");
        if (!dir_res.ok()) return dir_res.status();
        bool is_desc = false;
        if (dir_res.value() == "SORTBY_DESC") {
          is_desc = true;
        } else if (dir_res.value().empty() ||
                   dir_res.value() == "SORTBY_DEFAULT" ||
                   dir_res.value() == "SORTBY_ASC") {
          is_desc = false;
        } else {
          return Unsupported("ORDER BY ... USING operator");
        }

        auto nulls_res = ReadStringField(sb, "sortby_nulls", "");
        if (!nulls_res.ok()) return nulls_res.status();
        std::optional<bool> nulls_first;
        if (nulls_res.value() == "SORTBY_NULLS_FIRST") {
          nulls_first = true;
        } else if (nulls_res.value() == "SORTBY_NULLS_LAST") {
          nulls_first = false;
        } else if (!nulls_res.value().empty() &&
                   nulls_res.value() != "SORTBY_NULLS_DEFAULT") {
          return Unsupported("unknown ORDER BY NULLS directive");
        }

        if (!HasField(sb, "node")) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Parser: SortBy missing node");
        }
        auto expr_res = ParseExpr(sb["node"]);
        if (!expr_res.ok()) return expr_res.status();

        out->order_by.push_back(ast::OrderByItem{
            std::move(expr_res.value()), is_desc, nulls_first});
      }
    }

    if (HasField(stmt, "limitCount")) {
      auto lim_res = ParseExpr(stmt["limitCount"]);
      if (!lim_res.ok()) return lim_res.status();
      out->limit = std::move(lim_res.value());
    }
    if (HasField(stmt, "limitOffset")) {
      auto off_res = ParseExpr(stmt["limitOffset"]);
      if (!off_res.ok()) return off_res.status();
      out->offset = std::move(off_res.value());
    }
    return Status::Ok();
  };

  auto setop = ReadStringField(stmt, "op", "");
  if (!setop.ok()) return setop.status();
  if (!setop.value().empty() && setop.value() != "SETOP_NONE") {
    if (setop.value() != "SETOP_UNION") {
      return Unsupported("INTERSECT / EXCEPT");
    }
    if (!HasField(stmt, "larg") || !HasField(stmt, "rarg")) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: UNION SelectStmt missing larg or rarg");
    }
    auto is_all = ReadBoolField(stmt, "all", false);
    if (!is_all.ok()) return is_all.status();
    out->set_op =
        is_all.value() ? ast::SetOpKind::UNION_ALL : ast::SetOpKind::UNION;

    if (!stmt["larg"].is_object() || !stmt["rarg"].is_object()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: UNION larg/rarg is not SelectStmt object");
    }

    auto left_res = ParseSelectStmtNode(stmt["larg"]);
    if (!left_res.ok()) return left_res.status();
    auto right_res = ParseSelectStmtNode(stmt["rarg"]);
    if (!right_res.ok()) return right_res.status();
    out->set_left = std::move(left_res.value());
    out->set_right = std::move(right_res.value());

    if (Status ol_st = parse_order_and_limit(); !ol_st.ok()) {
      return ol_st;
    }
    return out;
  }

  if (HasNonEmptyArray(stmt, "valuesLists")) {
    auto rows_res = ParseValuesLists(stmt["valuesLists"]);
    if (!rows_res.ok()) return rows_res.status();
    out->values_rows = std::move(rows_res.value());

    if (Status ol_st = parse_order_and_limit(); !ol_st.ok()) {
      return ol_st;
    }
    return out;
  }

  // `distinctClause`: `SELECT DISTINCT` encodes as `[{}]` (1 empty Node),
  // whereas `SELECT DISTINCT ON (expr, ...)` puts non-empty exprs in the array.
  if (HasNonEmptyArray(stmt, "distinctClause")) {
    const auto& dc = stmt["distinctClause"];
    if (dc.size() == 1 && dc[0].is_object() && dc[0].empty()) {
      out->distinct = true;
    } else {
      return Unsupported("SELECT DISTINCT ON");
    }
  }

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

  // Optional `FROM` clause: 1+ `RangeVar` or `JoinExpr` items, folding
  // comma-separated items (`FROM a, b, c`) left-deep as `JoinType::CROSS`.
  if (HasNonEmptyArray(stmt, "fromClause")) {
    const auto& from_arr = stmt["fromClause"];
    auto root_from = ParseTableExpr(from_arr[0]);
    if (!root_from.ok()) return root_from.status();
    std::unique_ptr<ast::TableExpr> cur = std::move(root_from.value());

    for (size_t i = 1; i < from_arr.size(); ++i) {
      auto next = ParseTableExpr(from_arr[i]);
      if (!next.ok()) return next.status();
      cur = std::make_unique<ast::JoinTableExpr>(
          ast::JoinType::CROSS, std::move(cur), std::move(next.value()));
    }

    if (from_arr.size() == 1 && cur->kind == ast::TableExprKind::TABLE_REF) {
      out->from_table = static_cast<const ast::TableRefExpr&>(*cur).ref;
    }
    out->from_expr = std::move(cur);
  }

  // Optional `WHERE` predicate.
  if (HasField(stmt, "whereClause")) {
    auto where_expr = ParseExpr(stmt["whereClause"]);
    if (!where_expr.ok()) return where_expr.status();
    out->where_clause = std::move(where_expr.value());
  }

  // Optional `GROUP BY` list (rejecting GROUPING SETS / ROLLUP / CUBE).
  if (HasNonEmptyArray(stmt, "groupClause")) {
    const auto& grp_arr = stmt["groupClause"];
    out->group_by.reserve(grp_arr.size());
    for (const auto& g_node : grp_arr) {
      auto g_unwrapped = UnwrapNode(g_node);
      if (!g_unwrapped.ok()) return g_unwrapped.status();
      if (g_unwrapped.value().first == "GroupingSet") {
        return Unsupported("GROUPING SETS / ROLLUP / CUBE");
      }
      auto g_expr = ParseExpr(g_node);
      if (!g_expr.ok()) return g_expr.status();
      out->group_by.push_back(std::move(g_expr.value()));
    }
  }

  // Optional `HAVING` predicate.
  if (HasField(stmt, "havingClause")) {
    auto having_expr = ParseExpr(stmt["havingClause"]);
    if (!having_expr.ok()) return having_expr.status();
    out->having = std::move(having_expr.value());
  }

  // Optional `ORDER BY`, `LIMIT`, and `OFFSET`.
  if (Status ol_st = parse_order_and_limit(); !ol_st.ok()) {
    return ol_st;
  }

  return out;
}

Result<std::unique_ptr<ast::Statement>> ParseSelectStmt(const json& stmt) {
  auto res = ParseSelectStmtNode(stmt);
  if (!res.ok()) return res.status();
  return std::move(res.value());
}

// Parses `TransactionStmt`:
//   - `TRANS_STMT_BEGIN` / `TRANS_STMT_START`:
//       `options` holds `DefElem` nodes:
//         - `transaction_isolation`: `A_Const.sval` (`"repeatable read"` or
//           `"read committed"` accepted; `"serializable"` / `"read uncommitted"`
//           rejected with `0A000`). Defaults to `REPEATABLE_READ` (Spec §8.1).
//         - `transaction_read_only`: `A_Const.ival` (`0` / omitted = `READ WRITE`
//           ignored cleanly; `1` = `READ ONLY` rejected with `0A000`).
//         - `transaction_deferrable`: `A_Const.ival` (`0` / omitted = `NOT
//           DEFERRABLE` ignored cleanly; `1` = `DEFERRABLE` rejected with `0A000`).
//   - `TRANS_STMT_COMMIT` / `TRANS_STMT_ROLLBACK`: reject `chain` (`AND CHAIN`)
//     and non-empty `options` with `0A000`.
//   - Savepoints / 2PC (`TRANS_STMT_SAVEPOINT`, etc.): reject with `0A000`.
Result<std::unique_ptr<ast::Statement>> ParseTransactionStmt(const json& stmt) {
  auto kind = ReadStringField(stmt, "kind", "");
  if (!kind.ok()) return kind.status();

  auto chain = ReadBoolField(stmt, "chain", false);
  if (!chain.ok()) return chain.status();

  if (kind.value() == "TRANS_STMT_BEGIN" ||
      kind.value() == "TRANS_STMT_START") {
    if (chain.value()) {
      return Unsupported("AND CHAIN on BEGIN");
    }

    IsolationLevel iso = IsolationLevel::REPEATABLE_READ;

    if (HasNonEmptyArray(stmt, "options")) {
      for (const auto& opt_node : stmt["options"]) {
        auto unwrapped = UnwrapNode(opt_node);
        if (!unwrapped.ok()) return unwrapped.status();
        if (unwrapped.value().first != "DefElem") {
          return Unsupported("unexpected transaction option node");
        }
        const json& de = *unwrapped.value().second;
        auto defname = ReadStringField(de, "defname", "");
        if (!defname.ok()) return defname.status();

        if (!HasField(de, "arg")) {
          return Unsupported("transaction option '" + defname.value() + "'");
        }
        auto arg_unwrapped = UnwrapNode(de["arg"]);
        if (!arg_unwrapped.ok()) return arg_unwrapped.status();
        if (arg_unwrapped.value().first != "A_Const") {
          return Unsupported("non-constant transaction option '" +
                             defname.value() + "'");
        }
        const json& a_const = *arg_unwrapped.value().second;

        if (defname.value() == "transaction_isolation") {
          if (!HasField(a_const, "sval")) {
            return Status::Error(SqlState::INTERNAL_ERROR,
                                 "Parser: transaction_isolation missing sval");
          }
          auto iso_str = ReadStringField(a_const["sval"], "sval", "");
          if (!iso_str.ok()) return iso_str.status();

          if (iso_str.value() == "repeatable read") {
            iso = IsolationLevel::REPEATABLE_READ;
          } else if (iso_str.value() == "read committed") {
            iso = IsolationLevel::READ_COMMITTED;
          } else {
            return Unsupported("isolation level '" + iso_str.value() + "'");
          }
        } else if (defname.value() == "transaction_read_only") {
          if (!HasField(a_const, "ival")) {
            return Status::Error(SqlState::INTERNAL_ERROR,
                                 "Parser: transaction_read_only missing ival");
          }
          auto ro = ReadInt32Field(a_const["ival"], "ival", 0);
          if (!ro.ok()) return ro.status();
          if (ro.value() != 0) {
            return Unsupported("READ ONLY transactions");
          }
        } else if (defname.value() == "transaction_deferrable") {
          if (!HasField(a_const, "ival")) {
            return Status::Error(SqlState::INTERNAL_ERROR,
                                 "Parser: transaction_deferrable missing ival");
          }
          auto def = ReadInt32Field(a_const["ival"], "ival", 0);
          if (!def.ok()) return def.status();
          if (def.value() != 0) {
            return Unsupported("DEFERRABLE transactions");
          }
        } else {
          return Unsupported("transaction option '" + defname.value() + "'");
        }
      }
    }

    return std::make_unique<ast::BeginStmt>(iso);
  }

  if (kind.value() == "TRANS_STMT_COMMIT") {
    if (chain.value()) {
      return Unsupported("COMMIT AND CHAIN");
    }
    if (HasNonEmptyArray(stmt, "options")) {
      return Unsupported("COMMIT options");
    }
    return std::make_unique<ast::CommitStmt>();
  }

  if (kind.value() == "TRANS_STMT_ROLLBACK") {
    if (chain.value()) {
      return Unsupported("ROLLBACK AND CHAIN");
    }
    if (HasNonEmptyArray(stmt, "options")) {
      return Unsupported("ROLLBACK options");
    }
    return std::make_unique<ast::RollbackStmt>();
  }

  return Unsupported("transaction statement kind '" + kind.value() + "'");
}

// Parses `IndexStmt` (`CREATE [UNIQUE] INDEX [IF NOT EXISTS] name ON table (...)`):
//   - Requires explicit non-empty `idxname` (`0A000` for unnamed indexes).
//   - Allows omitted or `"btree"` `accessMethod`; rejects `"hash"`/`"gin"`/etc.
//   - Rejects partial `whereClause`, `CONCURRENTLY`, `INCLUDE` columns, `WITH`
//     options, `TABLESPACE`, `NULLS NOT DISTINCT`, and exclusion options (`0A000`).
//   - Rejects expression `IndexElem.expr`, explicit `nulls_ordering`, collation,
//     and custom opclasses (`0A000`).
Result<std::unique_ptr<ast::Statement>> ParseIndexStmt(const json& stmt) {
  auto idxname = ReadStringField(stmt, "idxname", "");
  if (!idxname.ok()) return idxname.status();
  if (idxname.value().empty()) {
    return Unsupported("unnamed index (explicit index name required)");
  }

  auto access_method = ReadStringField(stmt, "accessMethod", "");
  if (!access_method.ok()) return access_method.status();
  if (!access_method.value().empty() && access_method.value() != "btree") {
    return Unsupported("index access method '" + access_method.value() + "'");
  }

  auto tablespace = ReadStringField(stmt, "tableSpace", "");
  if (!tablespace.ok()) return tablespace.status();
  if (!tablespace.value().empty()) {
    return Unsupported("TABLESPACE in CREATE INDEX");
  }

  if (HasNonEmptyArray(stmt, "indexIncludingParams")) {
    return Unsupported("INCLUDE columns in CREATE INDEX");
  }
  if (HasNonEmptyArray(stmt, "options")) {
    return Unsupported("WITH storage options in CREATE INDEX");
  }
  if (HasField(stmt, "whereClause")) {
    return Unsupported("partial index (WHERE) in CREATE INDEX");
  }
  if (HasNonEmptyArray(stmt, "excludeOpNames")) {
    return Unsupported("exclusion index operators");
  }

  auto nulls_not_distinct = ReadBoolField(stmt, "nulls_not_distinct", false);
  if (!nulls_not_distinct.ok()) return nulls_not_distinct.status();
  if (nulls_not_distinct.value()) {
    return Unsupported("NULLS NOT DISTINCT in CREATE INDEX");
  }

  auto concurrent = ReadBoolField(stmt, "concurrent", false);
  if (!concurrent.ok()) return concurrent.status();
  if (concurrent.value()) {
    return Unsupported("CREATE INDEX CONCURRENTLY");
  }

  auto deferrable = ReadBoolField(stmt, "deferrable", false);
  if (!deferrable.ok()) return deferrable.status();
  auto initdeferred = ReadBoolField(stmt, "initdeferred", false);
  if (!initdeferred.ok()) return initdeferred.status();
  if (deferrable.value() || initdeferred.value()) {
    return Unsupported("DEFERRABLE index");
  }

  auto without_overlaps = ReadBoolField(stmt, "iswithoutoverlaps", false);
  if (!without_overlaps.ok()) return without_overlaps.status();
  if (without_overlaps.value()) {
    return Unsupported("WITHOUT OVERLAPS in CREATE INDEX");
  }

  if (!HasField(stmt, "relation")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: IndexStmt missing relation");
  }
  auto rel = ParseRangeVar(stmt["relation"], /*allow_alias=*/false);
  if (!rel.ok()) return rel.status();

  if (!HasNonEmptyArray(stmt, "indexParams")) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "CREATE INDEX must specify at least one column");
  }

  auto unique = ReadBoolField(stmt, "unique", false);
  if (!unique.ok()) return unique.status();
  auto if_not_exists = ReadBoolField(stmt, "if_not_exists", false);
  if (!if_not_exists.ok()) return if_not_exists.status();

  auto out = std::make_unique<ast::CreateIndexStmt>();
  out->schema_name = std::move(rel.value().schema_name);
  out->table_name = std::move(rel.value().table_name);
  out->index_name = std::move(idxname.value());
  out->is_unique = unique.value();
  out->if_not_exists = if_not_exists.value();

  const auto& params = stmt["indexParams"];
  out->columns.reserve(params.size());
  for (const auto& param_node : params) {
    auto unwrapped = UnwrapNode(param_node);
    if (!unwrapped.ok()) return unwrapped.status();
    if (unwrapped.value().first != "IndexElem") {
      return Unsupported("unexpected node in IndexStmt.indexParams");
    }
    const json& elem = *unwrapped.value().second;

    if (HasField(elem, "expr")) {
      return Unsupported("expression index in CREATE INDEX");
    }
    if (HasNonEmptyArray(elem, "collation")) {
      return Unsupported("COLLATE in CREATE INDEX");
    }
    if (HasNonEmptyArray(elem, "opclass") ||
        HasNonEmptyArray(elem, "opclassopts")) {
      return Unsupported("custom operator class in CREATE INDEX");
    }

    auto col_name = ReadStringField(elem, "name", "");
    if (!col_name.ok()) return col_name.status();
    if (col_name.value().empty()) {
      return Unsupported("unnamed column in CREATE INDEX");
    }

    auto ordering = ReadStringField(elem, "ordering", "");
    if (!ordering.ok()) return ordering.status();
    bool is_desc = false;
    if (ordering.value() == "SORTBY_DESC") {
      is_desc = true;
    } else if (ordering.value().empty() ||
               ordering.value() == "SORTBY_ASC" ||
               ordering.value() == "SORTBY_DEFAULT") {
      is_desc = false;
    } else {
      return Unsupported("custom USING sort operator in CREATE INDEX");
    }

    auto nulls_ord = ReadStringField(elem, "nulls_ordering", "");
    if (!nulls_ord.ok()) return nulls_ord.status();
    if (!nulls_ord.value().empty() &&
        nulls_ord.value() != "SORTBY_NULLS_DEFAULT") {
      return Unsupported("explicit NULLS FIRST/LAST ordering in CREATE INDEX");
    }

    out->columns.push_back(
        ast::IndexColumnSpec{std::move(col_name.value()), is_desc});
  }

  return out;
}

// Parses `UpdateStmt`: `UPDATE [schema.]table [AS alias] SET ... [WHERE ...]`.
// Rejects `FROM`, `RETURNING`, `WITH`, and array/field `indirection` targets.
Result<std::unique_ptr<ast::Statement>> ParseUpdateStmt(const json& stmt) {
  if (HasNonEmptyArray(stmt, "fromClause")) {
    return Unsupported("UPDATE ... FROM");
  }
  if (HasField(stmt, "returningClause")) {
    return Unsupported("UPDATE ... RETURNING");
  }
  if (HasField(stmt, "withClause")) {
    return Unsupported("WITH (CTE) in UPDATE");
  }

  if (!HasField(stmt, "relation")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: UpdateStmt missing relation");
  }
  auto rel = ParseRangeVar(stmt["relation"], /*allow_alias=*/true);
  if (!rel.ok()) return rel.status();

  if (!HasNonEmptyArray(stmt, "targetList")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: UpdateStmt missing targetList");
  }

  auto out = std::make_unique<ast::UpdateStmt>();
  out->target = std::move(rel.value());

  const auto& targets = stmt["targetList"];
  out->assignments.reserve(targets.size());
  for (const auto& t_node : targets) {
    auto unwrapped = UnwrapNode(t_node);
    if (!unwrapped.ok()) return unwrapped.status();
    if (unwrapped.value().first != "ResTarget") {
      return Unsupported("unexpected UPDATE assignment target node");
    }
    const json& rt = *unwrapped.value().second;

    if (HasNonEmptyArray(rt, "indirection")) {
      return Unsupported("subscripted or composite field target in UPDATE");
    }

    auto col_name = ReadStringField(rt, "name", "");
    if (!col_name.ok()) return col_name.status();
    if (col_name.value().empty()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: UPDATE ResTarget missing column name");
    }
    if (!HasField(rt, "val")) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: UPDATE ResTarget missing val");
    }

    auto val_expr = ParseExpr(rt["val"]);
    if (!val_expr.ok()) return val_expr.status();

    out->assignments.push_back(ast::UpdateAssignment{
        std::move(col_name.value()), std::move(val_expr.value())});
  }

  if (HasField(stmt, "whereClause")) {
    auto where_expr = ParseExpr(stmt["whereClause"]);
    if (!where_expr.ok()) return where_expr.status();
    out->where_clause = std::move(where_expr.value());
  }

  return out;
}

// Parses `DeleteStmt`: `DELETE FROM [schema.]table [AS alias] [WHERE ...]`.
// Rejects `USING`, `RETURNING`, and `WITH`.
Result<std::unique_ptr<ast::Statement>> ParseDeleteStmt(const json& stmt) {
  if (HasNonEmptyArray(stmt, "usingClause")) {
    return Unsupported("DELETE ... USING");
  }
  if (HasField(stmt, "returningClause")) {
    return Unsupported("DELETE ... RETURNING");
  }
  if (HasField(stmt, "withClause")) {
    return Unsupported("WITH (CTE) in DELETE");
  }

  if (!HasField(stmt, "relation")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: DeleteStmt missing relation");
  }
  auto rel = ParseRangeVar(stmt["relation"], /*allow_alias=*/true);
  if (!rel.ok()) return rel.status();

  auto out = std::make_unique<ast::DeleteStmt>();
  out->target = std::move(rel.value());

  if (HasField(stmt, "whereClause")) {
    auto where_expr = ParseExpr(stmt["whereClause"]);
    if (!where_expr.ok()) return where_expr.status();
    out->where_clause = std::move(where_expr.value());
  }

  return out;
}

Result<std::unique_ptr<ast::Statement>> ParseSingleStatement(const json& node);

Result<bool> ParseBooleanKeyword(std::string_view text) {
  const std::string low = ToLowerAscii(text);
  if (low == "true" || low == "t" || low == "on" || low == "yes" ||
      low == "1") {
    return true;
  }
  if (low == "false" || low == "f" || low == "off" || low == "no" ||
      low == "0") {
    return false;
  }
  return Status::Error(SqlState::SYNTAX_ERROR,
                       "option requires a Boolean value");
}

Result<bool> ParseDefElemBoolean(const json& de) {
  if (!HasField(de, "arg")) {
    return true;
  }
  auto arg_unwrapped = UnwrapNode(de["arg"]);
  if (!arg_unwrapped.ok()) return arg_unwrapped.status();
  const auto [tag, payload] = arg_unwrapped.value();

  if (tag == "Integer") {
    auto ival = ReadInt32Field(*payload, "ival", 0);
    if (!ival.ok()) return ival.status();
    return ival.value() != 0;
  }
  if (tag == "Boolean") {
    return ReadBoolField(*payload, "boolval", false);
  }
  if (tag == "String") {
    auto s = ReadStringField(*payload, "sval", "");
    if (!s.ok()) return s.status();
    return ParseBooleanKeyword(s.value());
  }
  if (tag == "A_Const") {
    if (HasField(*payload, "boolval")) {
      return ReadBoolField((*payload)["boolval"], "boolval", false);
    }
    if (HasField(*payload, "ival")) {
      auto ival = ReadInt32Field((*payload)["ival"], "ival", 0);
      if (!ival.ok()) return ival.status();
      return ival.value() != 0;
    }
    if (HasField(*payload, "sval")) {
      auto s = ReadStringField((*payload)["sval"], "sval", "");
      if (!s.ok()) return s.status();
      return ParseBooleanKeyword(s.value());
    }
  }

  return Status::Error(SqlState::SYNTAX_ERROR,
                       "option requires a Boolean value");
}

// Parses `ExplainStmt` (`EXPLAIN [ANALYZE] <SELECT | INSERT | UPDATE | DELETE>`).
// Allows only the `"analyze"` option (with optional Boolean argument) and
// rejects all other options (`VERBOSE`, `FORMAT`, `BUFFERS`, etc.) and any
// non-DML/non-query inner statement with `0A000`.
Result<std::unique_ptr<ast::Statement>> ParseExplainStmt(const json& stmt) {
  bool analyze = false;
  bool saw_analyze = false;

  if (HasNonEmptyArray(stmt, "options")) {
    for (const auto& opt_node : stmt["options"]) {
      auto unwrapped = UnwrapNode(opt_node);
      if (!unwrapped.ok()) return unwrapped.status();
      if (unwrapped.value().first != "DefElem") {
        return Unsupported("unexpected EXPLAIN option node");
      }
      const json& de = *unwrapped.value().second;
      auto defname = ReadStringField(de, "defname", "");
      if (!defname.ok()) return defname.status();

      if (ToLowerAscii(defname.value()) == "analyze") {
        if (saw_analyze) {
          return Status::Error(SqlState::SYNTAX_ERROR,
                               "conflicting or redundant options");
        }
        auto flag = ParseDefElemBoolean(de);
        if (!flag.ok()) return flag.status();
        analyze = flag.value();
        saw_analyze = true;
      } else {
        return Unsupported("EXPLAIN option '" + defname.value() + "'");
      }
    }
  }

  if (!HasField(stmt, "query")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: ExplainStmt missing query");
  }

  auto inner = ParseSingleStatement(stmt["query"]);
  if (!inner.ok()) return inner.status();

  const ast::StmtKind k = inner.value()->kind;
  if (k != ast::StmtKind::SELECT && k != ast::StmtKind::INSERT &&
      k != ast::StmtKind::UPDATE && k != ast::StmtKind::DELETE) {
    return Unsupported("EXPLAIN for non-query/non-DML statement");
  }

  auto out = std::make_unique<ast::ExplainStmt>();
  out->analyze = analyze;
  out->inner = std::move(inner.value());
  return out;
}

// Parses `VacuumStmt`.
// In `libpg-query`, `VACUUM` sets `is_vacuumcmd: true` whereas standalone
// `ANALYZE` leaves `is_vacuumcmd` false/omitted:
//   - `VACUUM;`: bare command only (rejects options and table list with 0A000).
//   - `ANALYZE [table];`: empty `rels` analyzes all tables; 1 `VacuumRelation`
//     analyzes that table; >1 tables, `va_cols` column list, or options -> 0A000.
Result<std::unique_ptr<ast::Statement>> ParseVacuumStmt(const json& stmt) {
  auto is_vacuum = ReadBoolField(stmt, "is_vacuumcmd", false);
  if (!is_vacuum.ok()) return is_vacuum.status();

  if (!is_vacuum.value()) {
    if (HasNonEmptyArray(stmt, "options")) {
      return Unsupported("ANALYZE options");
    }
    auto out = std::make_unique<ast::AnalyzeStmt>();
    if (!HasNonEmptyArray(stmt, "rels")) {
      return out;
    }

    const auto& rels = stmt["rels"];
    if (rels.size() > 1) {
      return Unsupported("ANALYZE multiple tables");
    }

    auto vrel_unwrapped = UnwrapNode(rels[0]);
    if (!vrel_unwrapped.ok()) return vrel_unwrapped.status();
    if (vrel_unwrapped.value().first != "VacuumRelation") {
      return Unsupported("unexpected node in ANALYZE relation list");
    }
    const json& vrel = *vrel_unwrapped.value().second;
    if (HasNonEmptyArray(vrel, "va_cols")) {
      return Unsupported("ANALYZE column list");
    }
    if (!HasField(vrel, "relation")) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: VacuumRelation missing relation");
    }
    auto rel = ParseRangeVar(vrel["relation"], /*allow_alias=*/false);
    if (!rel.ok()) return rel.status();
    out->table = std::move(rel.value());
    return out;
  }

  if (HasNonEmptyArray(stmt, "options")) {
    return Unsupported("VACUUM options (FULL, FREEZE, ANALYZE, etc.)");
  }
  if (HasNonEmptyArray(stmt, "rels")) {
    return Unsupported("table-specific VACUUM");
  }

  return std::make_unique<ast::VacuumStmt>();
}

Result<std::unique_ptr<ast::Statement>> ParseSingleStatement(const json& node) {
  auto unwrapped = UnwrapNode(node);
  if (!unwrapped.ok()) return unwrapped.status();
  const auto [tag, payload] = unwrapped.value();

  if (tag == "SelectStmt") return ParseSelectStmt(*payload);
  if (tag == "InsertStmt") return ParseInsertStmt(*payload);
  if (tag == "UpdateStmt") return ParseUpdateStmt(*payload);
  if (tag == "DeleteStmt") return ParseDeleteStmt(*payload);
  if (tag == "CreateStmt") return ParseCreateStmt(*payload);
  if (tag == "IndexStmt") return ParseIndexStmt(*payload);
  if (tag == "DropStmt") return ParseDropStmt(*payload);
  if (tag == "TransactionStmt") return ParseTransactionStmt(*payload);
  if (tag == "ExplainStmt") return ParseExplainStmt(*payload);
  if (tag == "VacuumStmt") return ParseVacuumStmt(*payload);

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
