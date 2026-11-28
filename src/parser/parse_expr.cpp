// =============================================================================
// parser/parse_expr.cpp — Expression Parsing, Type Normalization & AST Cloning
// =============================================================================
//
// Translates `libpg-query` expression JSON nodes into RockSQL's unbound
// `ast::Expr` tree and provides shared type-name, `RangeVar`, and AST cloning
// helpers declared in `src/parser/parser_internal.hpp`.
//
// Modular Structure:
//   1. Shared qualified-name, `TypeName`, `RangeVar`, and AST deep-cloning
//      helpers used across both `parse_expr.cpp` and `parse_stmt.cpp`.
//   2. Leaf & special expression converters (`AConst`, `ParamRef`, `ColumnRef`,
//      `A_Expr` including `BETWEEN`/`IN`/`LIKE`/`DISTINCT`/`NULLIF`/quantified
//      array ops/unary/binary operators, `BoolExpr`, `NullTest`, `TypeCast`,
//      `CaseExpr`, `CoalesceExpr`, `NullIfExpr`, `FuncCall`, `SubLink`,
//      `CollateClause`, `SQLValueFunction`, `A_Indirection`).
//   3. Declarative node-tag dispatch table (`GetExprParserTable()`) invoked by
//      `ParseExpr`. Adding support for a new `libpg-query` expression node
//      requires adding one focused converter function and one entry in
//      `GetExprParserTable()`.
// =============================================================================

#include "parser/parser_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rocksql::parser_detail {
namespace {

using ExprParseHandler =
    Result<std::unique_ptr<ast::Expr>> (*)(const json& payload);

// -----------------------------------------------------------------------------
// Numeric Literal & Type Modifier Helpers
// -----------------------------------------------------------------------------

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

struct SimpleTypeSpec {
  TypeId type_id;
  const char* typmod_err_msg;
};

// Maps modifier-free PostgreSQL type names (and common catalog aliases) to
// RockSQL `TypeId`s and their corresponding unsupported-typmod diagnostic text.
const std::unordered_map<std::string_view, SimpleTypeSpec>&
GetSimpleTypeTable() {
  static const std::unordered_map<std::string_view, SimpleTypeSpec> kTable = {
      {"int4", {TypeId::INT4, "type modifiers on INT4"}},
      {"int", {TypeId::INT4, "type modifiers on INT4"}},
      {"integer", {TypeId::INT4, "type modifiers on INT4"}},
      {"int2", {TypeId::INT4, "type modifiers on INT4"}},
      {"smallint", {TypeId::INT4, "type modifiers on INT4"}},

      {"int8", {TypeId::INT8, "type modifiers on INT8/OID"}},
      {"bigint", {TypeId::INT8, "type modifiers on INT8/OID"}},
      {"oid", {TypeId::INT8, "type modifiers on INT8/OID"}},
      {"regclass", {TypeId::INT8, "type modifiers on INT8/OID"}},
      {"regtype", {TypeId::INT8, "type modifiers on INT8/OID"}},
      {"regnamespace", {TypeId::INT8, "type modifiers on INT8/OID"}},
      {"regproc", {TypeId::INT8, "type modifiers on INT8/OID"}},
      {"regprocedure", {TypeId::INT8, "type modifiers on INT8/OID"}},
      {"regoper", {TypeId::INT8, "type modifiers on INT8/OID"}},
      {"regoperator", {TypeId::INT8, "type modifiers on INT8/OID"}},
      {"regconfig", {TypeId::INT8, "type modifiers on INT8/OID"}},
      {"regdictionary", {TypeId::INT8, "type modifiers on INT8/OID"}},
      {"regrole", {TypeId::INT8, "type modifiers on INT8/OID"}},
      {"regcollation", {TypeId::INT8, "type modifiers on INT8/OID"}},

      {"float8", {TypeId::FLOAT8, "type modifiers on FLOAT8"}},
      {"float", {TypeId::FLOAT8, "type modifiers on FLOAT8"}},
      {"double precision", {TypeId::FLOAT8, "type modifiers on FLOAT8"}},
      {"float4", {TypeId::FLOAT8, "type modifiers on FLOAT8"}},
      {"real", {TypeId::FLOAT8, "type modifiers on FLOAT8"}},

      {"bool", {TypeId::BOOLEAN, "type modifiers on BOOLEAN"}},
      {"boolean", {TypeId::BOOLEAN, "type modifiers on BOOLEAN"}},

      {"text", {TypeId::TEXT, "type modifiers on TEXT/NAME"}},
      {"name", {TypeId::TEXT, "type modifiers on TEXT/NAME"}},

      {"date", {TypeId::DATE, "type modifiers on DATE"}},
      {"timestamp", {TypeId::TIMESTAMP, "type modifiers on TIMESTAMP"}},
  };
  return kTable;
}

// -----------------------------------------------------------------------------
// Leaf Expression Converters (`A_Const`, `ParamRef`, `ColumnRef`)
// -----------------------------------------------------------------------------

// Converts an `A_Const` payload into `ast::LiteralExpr`.
// Handles protobuf-JSON omitted defaults:
//   - `ival: {}`     -> INT4(0)
//   - `sval: {}`     -> TEXT("")
//   - `boolval: {}`  -> BOOLEAN(false)
//   - `isnull: true` -> SQL_NULL
//   - `fval`         -> INT8 if pure integer fitting int64_t, else FLOAT8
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

// Converts a `ColumnRef` (`col`, `t.col`, `s.t.col`, `*`, `t.*`, `s.t.*`)
// into `ast::ColumnRefExpr` or `ast::StarExpr`.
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

// -----------------------------------------------------------------------------
// Operator & Predicate `A_Expr` Converters
// -----------------------------------------------------------------------------

// Extracts an operator symbol from `A_Expr.name` (stripping `pg_catalog.`).
Result<std::string> ExtractOperatorName(const json& a_expr) {
  if (!HasNonEmptyArray(a_expr, "name")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: A_Expr missing operator name");
  }

  auto qname =
      ExtractPgQualifiedName(a_expr["name"], "multi-part operator name");
  if (!qname.ok()) return qname.status();

  if (!qname.value().schema.empty() &&
      ToLowerAscii(qname.value().schema) != "pg_catalog") {
    return Unsupported("custom schema operator '" + qname.value().schema + "." +
                       qname.value().name + "'");
  }
  return qname.value().name;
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
//   - `name == ["="]` (`IN`)      -> `x = v1 OR x = v2 OR ...`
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

// Parses `AEXPR_LIKE` / `AEXPR_ILIKE`, wrapping negated forms (`!~~`, `!~~*`)
// in `NOT (...)` to preserve exact SQL 3-valued NULL semantics.
Result<std::unique_ptr<ast::Expr>> ParseLikeAExpr(const json& a_expr,
                                                  bool is_ilike) {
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

  const ast::BinaryOp base_op =
      is_ilike ? ast::BinaryOp::ILIKE : ast::BinaryOp::LIKE;
  const bool negated = is_ilike ? (op_name == "!~~*") : (op_name == "!~~");
  const bool positive = is_ilike ? (op_name == "~~*") : (op_name == "~~");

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

// Parses `IS DISTINCT FROM` (`AEXPR_DISTINCT`) and `IS NOT DISTINCT FROM`
// (`AEXPR_NOT_DISTINCT`).
Result<std::unique_ptr<ast::Expr>> ParseDistinctAExpr(const json& a_expr,
                                                      bool is_not_distinct) {
  if (!HasField(a_expr, "lexpr") || !HasField(a_expr, "rexpr")) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Parser: IS [NOT] DISTINCT FROM missing lexpr or rexpr");
  }
  auto lhs = ParseExpr(a_expr["lexpr"]);
  if (!lhs.ok()) return lhs.status();
  auto rhs = ParseExpr(a_expr["rexpr"]);
  if (!rhs.ok()) return rhs.status();

  const ast::BinaryOp bop = is_not_distinct
                                ? ast::BinaryOp::IS_NOT_DISTINCT_FROM
                                : ast::BinaryOp::IS_DISTINCT_FROM;
  return std::make_unique<ast::BinaryOpExpr>(bop, std::move(lhs.value()),
                                             std::move(rhs.value()));
}

// Parses `AEXPR_OP_ANY` / `AEXPR_OP_ALL` (`x <op> ANY/ALL (array)`), lowering
// to internal `__array_op_any` / `__array_op_all` function calls for Binder.
Result<std::unique_ptr<ast::Expr>> ParseQuantifiedArrayAExpr(const json& a_expr,
                                                             bool is_all) {
  if (!HasField(a_expr, "lexpr") || !HasField(a_expr, "rexpr")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: AEXPR_OP_ANY/ALL missing lexpr or rexpr");
  }
  auto op_name_res = ExtractOperatorName(a_expr);
  if (!op_name_res.ok()) return op_name_res.status();
  const std::string& op_name = op_name_res.value();

  static const std::unordered_set<std::string_view> kQuantifiedOps = {
      "=", "<>", "!=", "<", "<=", ">", ">=", "~", "!~", "~*", "!~*",
  };
  if (kQuantifiedOps.find(op_name) == kQuantifiedOps.end()) {
    return Unsupported("quantified array operator '" + op_name + "'");
  }

  auto lhs = ParseExpr(a_expr["lexpr"]);
  if (!lhs.ok()) return lhs.status();
  auto rhs = ParseExpr(a_expr["rexpr"]);
  if (!rhs.ok()) return rhs.status();

  std::vector<std::unique_ptr<ast::Expr>> args;
  args.reserve(3);
  args.push_back(std::make_unique<ast::LiteralExpr>(Value::MakeText(op_name)));
  args.push_back(std::move(lhs.value()));
  args.push_back(std::move(rhs.value()));
  const char* fn = is_all ? "__array_op_all" : "__array_op_any";
  return std::make_unique<ast::FuncCallExpr>(fn, std::move(args));
}

// Maps PostgreSQL binary operator symbols (`+`, `<>`, `||`, `~`, etc.) to
// `ast::BinaryOp`. PostgreSQL `!=` normalizes to `BinaryOp::NEQ`.
const std::unordered_map<std::string_view, ast::BinaryOp>& GetBinaryOpTable() {
  static const std::unordered_map<std::string_view, ast::BinaryOp> kOps = {
      {"+", ast::BinaryOp::ADD},
      {"-", ast::BinaryOp::SUB},
      {"*", ast::BinaryOp::MUL},
      {"/", ast::BinaryOp::DIV},
      {"%", ast::BinaryOp::MOD},
      {"=", ast::BinaryOp::EQ},
      {"<>", ast::BinaryOp::NEQ},
      {"!=", ast::BinaryOp::NEQ},
      {"<", ast::BinaryOp::LT},
      {"<=", ast::BinaryOp::LE},
      {">", ast::BinaryOp::GT},
      {">=", ast::BinaryOp::GE},
      {"||", ast::BinaryOp::CONCAT},
      {"~", ast::BinaryOp::REGEX_MATCH},
      {"!~", ast::BinaryOp::REGEX_NOT_MATCH},
      {"~*", ast::BinaryOp::REGEX_IMATCH},
      {"!~*", ast::BinaryOp::REGEX_NOT_IMATCH},
  };
  return kOps;
}

// Parses standard `AEXPR_OP` nodes into unary (`+x`, `-x`) or binary operators.
Result<std::unique_ptr<ast::Expr>> ParseOpAExpr(const json& a_expr) {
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

  const auto& op_table = GetBinaryOpTable();
  const auto op_it = op_table.find(op_name);
  if (op_it == op_table.end()) {
    return Unsupported("binary operator '" + op_name + "'");
  }

  auto lhs = ParseExpr(a_expr["lexpr"]);
  if (!lhs.ok()) return lhs.status();
  auto rhs = ParseExpr(a_expr["rexpr"]);
  if (!rhs.ok()) return rhs.status();

  return std::make_unique<ast::BinaryOpExpr>(op_it->second,
                                             std::move(lhs.value()),
                                             std::move(rhs.value()));
}

Result<std::unique_ptr<ast::Expr>> ParseAExpr(const json& a_expr) {
  auto kind = ReadStringField(a_expr, "kind", "");
  if (!kind.ok()) return kind.status();
  const std::string& k = kind.value();

  if (k == "AEXPR_BETWEEN") {
    return ParseBetweenAExpr(a_expr, /*is_not_between=*/false);
  }
  if (k == "AEXPR_NOT_BETWEEN") {
    return ParseBetweenAExpr(a_expr, /*is_not_between=*/true);
  }
  if (k == "AEXPR_IN") {
    return ParseInAExpr(a_expr);
  }
  if (k == "AEXPR_LIKE" || k == "AEXPR_ILIKE") {
    return ParseLikeAExpr(a_expr, /*is_ilike=*/(k == "AEXPR_ILIKE"));
  }
  if (k == "AEXPR_DISTINCT" || k == "AEXPR_NOT_DISTINCT") {
    return ParseDistinctAExpr(a_expr,
                              /*is_not_distinct=*/(k == "AEXPR_NOT_DISTINCT"));
  }
  if (k == "AEXPR_NULLIF") {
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
  if (k == "AEXPR_OP_ANY" || k == "AEXPR_OP_ALL") {
    return ParseQuantifiedArrayAExpr(a_expr, /*is_all=*/(k == "AEXPR_OP_ALL"));
  }
  if (k == "AEXPR_OP") {
    return ParseOpAExpr(a_expr);
  }

  return Unsupported("operator expression kind '" + k + "'");
}

// -----------------------------------------------------------------------------
// Boolean, Null-Test, Cast, Conditional & Function Expression Converters
// -----------------------------------------------------------------------------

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
    whens.push_back(
        ast::CaseWhen{std::move(cond.value()), std::move(res.value())});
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
  } else if (HasField(nullif_expr, "lexpr") &&
             HasField(nullif_expr, "rexpr")) {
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

// Canonical lowercase scalar & aggregate function names recognized by RockSQL.
const std::unordered_set<std::string_view>& GetSupportedFuncSet() {
  static const std::unordered_set<std::string_view> kFuncs = {
      // Scalar built-ins
      "abs",
      "lower",
      "upper",
      "length",
      "char_length",
      "character_length",
      "nullif",
      // pg_catalog & session metadata built-ins
      "pg_get_userbyid",
      "pg_table_is_visible",
      "format_type",
      "pg_get_expr",
      "pg_get_indexdef",
      "pg_get_constraintdef",
      "pg_partition_ancestors",
      "pg_get_statisticsobjdef_columns",
      "pg_relation_is_publishable",
      "array_upper",
      "current_schema",
      "current_database",
      "version",
      "array_to_string",
      // Aggregates
      "count",
      "sum",
      "avg",
      "min",
      "max",
      "string_agg",
  };
  return kFuncs;
}

Result<std::unique_ptr<ast::Expr>> ParseFuncCall(const json& fc) {
  // Reject unsupported aggregate/window modifiers (DISTINCT, FILTER, ORDER BY,
  // WITHIN GROUP, VARIADIC, OVER) cleanly with SQLSTATE `0A000`.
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

  auto qname =
      ExtractPgQualifiedName(fc["funcname"], "multi-part function name");
  if (!qname.ok()) return qname.status();

  if (!qname.value().schema.empty() &&
      ToLowerAscii(qname.value().schema) != "pg_catalog") {
    return Unsupported("schema-qualified function '" + qname.value().schema +
                       "." + qname.value().name + "'");
  }

  const std::string func_name = ToLowerAscii(qname.value().name);
  const auto& supported = GetSupportedFuncSet();
  if (supported.find(func_name) == supported.end()) {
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

// -----------------------------------------------------------------------------
// Subquery, Collation, SQLValueFunction & Subscript Converters
// -----------------------------------------------------------------------------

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
      auto qname = ExtractPgQualifiedName(sublink["operName"],
                                          "multi-part ANY subquery operator");
      if (!qname.ok()) return qname.status();

      if (!qname.value().schema.empty() &&
          ToLowerAscii(qname.value().schema) != "pg_catalog") {
        return Unsupported("ANY subquery operator '" + qname.value().schema +
                           "." + qname.value().name + "'");
      }
      if (qname.value().name != "=") {
        return Unsupported("ANY subquery operator '" + qname.value().name +
                           "'");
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

  auto qname =
      ExtractPgQualifiedName(coll["collname"], "multi-part collation name");
  if (!qname.ok()) return qname.status();

  const std::string& sch = qname.value().schema;
  const std::string& col = qname.value().name;
  const std::string full_name = sch.empty() ? col : (sch + "." + col);
  if (!sch.empty() && ToLowerAscii(sch) != "pg_catalog") {
    return Unsupported("collation '" + full_name + "'");
  }

  const std::string coll_base = ToLowerAscii(col);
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

// Converts array subscript chains (`arr[i][j]`) into nested
// `__array_subscript` calls, rejecting array slices (`arr[1:2]`) with `0A000`.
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

// -----------------------------------------------------------------------------
// Declarative Expression Node Dispatch Table
// -----------------------------------------------------------------------------

const std::unordered_map<std::string_view, ExprParseHandler>&
GetExprParserTable() {
  static const std::unordered_map<std::string_view, ExprParseHandler> kTable = {
      {"A_Const", &ParseAConst},
      {"ParamRef", &ParseParamRef},
      {"ColumnRef", &ParseColumnRef},
      {"A_Expr", &ParseAExpr},
      {"BoolExpr", &ParseBoolExpr},
      {"NullTest", &ParseNullTest},
      {"TypeCast", &ParseTypeCast},
      {"CaseExpr", &ParseCaseExpr},
      {"CoalesceExpr", &ParseCoalesceExpr},
      {"NullIfExpr", &ParseNullIfExpr},
      {"FuncCall", &ParseFuncCall},
      {"SubLink", &ParseSubLink},
      {"CollateClause", &ParseCollateClause},
      {"SQLValueFunction", &ParseSQLValueFunction},
      {"A_Indirection", &ParseIndirection},
  };
  return kTable;
}

}  // namespace

// -----------------------------------------------------------------------------
// Shared Qualified-Name, TypeName, RangeVar & Cloning Implementations
// -----------------------------------------------------------------------------

Result<PgQualifiedName> ExtractPgQualifiedName(
    const json& name_arr, std::string_view multi_part_feature) {
  if (!name_arr.is_array() || name_arr.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: expected non-empty identifier name array");
  }

  if (name_arr.size() == 1) {
    auto name = ExtractPgStringNode(name_arr[0]);
    if (!name.ok()) return name.status();
    return PgQualifiedName{"", std::move(name.value())};
  }
  if (name_arr.size() == 2) {
    auto sch = ExtractPgStringNode(name_arr[0]);
    if (!sch.ok()) return sch.status();
    auto name = ExtractPgStringNode(name_arr[1]);
    if (!name.ok()) return name.status();
    return PgQualifiedName{std::move(sch.value()), std::move(name.value())};
  }
  return Unsupported(multi_part_feature);
}

Result<std::string> ExtractBaseTypeName(const json& type_name) {
  if (!HasNonEmptyArray(type_name, "names")) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: TypeName missing names array");
  }

  auto qname = ExtractPgQualifiedName(type_name["names"],
                                      "schema-qualified or multi-part type name");
  if (!qname.ok()) return qname.status();

  if (!qname.value().schema.empty() &&
      ToLowerAscii(qname.value().schema) != "pg_catalog") {
    return Unsupported("schema-qualified or multi-part type name");
  }
  return ToLowerAscii(qname.value().name);
}

Result<LogicalType> ParseTypeName(const json& type_name, bool allow_array) {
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

  const auto& simple_types = GetSimpleTypeTable();
  if (const auto it = simple_types.find(raw_name); it != simple_types.end()) {
    if (has_typmods) return Unsupported(it->second.typmod_err_msg);
    return maybe_array_type(LogicalType{it->second.type_id});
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
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "length for type " + raw_name + " must be at least 1");
      }
    }
    return maybe_array_type(LogicalType{TypeId::TEXT});
  }

  if (raw_name == "numeric" || raw_name == "decimal") {
    if (!has_typmods) {
      return maybe_array_type(
          LogicalType::Numeric(LogicalType::kDefaultNumericPrecision,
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

  if (raw_name == "timestamptz") {
    return Unsupported("TIMESTAMP WITH TIME ZONE / TIMESTAMPTZ");
  }

  return Unsupported("data type '" + raw_name + "'");
}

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

// -----------------------------------------------------------------------------
// Expression Dispatch Entry Point
// -----------------------------------------------------------------------------

Result<std::unique_ptr<ast::Expr>> ParseExpr(const json& node) {
  auto unwrapped = UnwrapNode(node);
  if (!unwrapped.ok()) return unwrapped.status();
  const auto [tag, payload] = unwrapped.value();

  const auto& table = GetExprParserTable();
  const auto it = table.find(tag);
  if (it == table.end()) {
    return Unsupported("expression node '" + std::string(tag) + "'");
  }
  return it->second(*payload);
}

}  // namespace rocksql::parser_detail
