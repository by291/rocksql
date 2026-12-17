// =============================================================================
// parser/parse_expr.cpp — Protobuf-C Expression Parsing, Types & AST Cloning
// =============================================================================
//
// Translates `libpg-query` `protobuf-c` expression nodes (`PgQuery__Node`) into
// RockSQL's unbound `ast::Expr` tree and provides shared type-name, `RangeVar`,
// and AST deep-cloning helpers declared in `src/parser/parser_internal.hpp`.
//
// Modular Structure:
//   1. Numeric literal and type-modifier helpers (`LooksLikePureInteger`,
//      `ParseTypeModInt`, `GetSimpleTypeTable`).
//   2. Leaf & operator expression converters (`AConst`, `ParamRef`,
//      `ColumnRef`, `AExpr` including `BETWEEN`/`IN`/`LIKE`/`DISTINCT`/
//      `NULLIF`/quantified array ops/unary/binary operators, `BoolExpr`,
//      `NullTest`, `TypeCast`, `CaseExpr`, `CoalesceExpr`, `NullIfExpr`,
//      `FuncCall`, `SubLink`, `CollateClause`, `SQLValueFunction`,
//      `AIndirection`).
//   3. Shared qualified-name, `TypeName`, `RangeVar`, and AST cloning helpers.
//   4. Typed `switch (node->node_case)` entry point (`ParseExpr`).
// =============================================================================

#include "parser/parser_internal.hpp"

#include <fmt/format.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/types/geometry_types.hpp"

namespace rocksql::parser_detail {
namespace {

// Synthesizes a parser-internal operator `FuncCallExpr` (`is_internal_op =
// true`) for SQL syntax forms (`ARRAY[...]`, `ROW(...)`, `arr[i]`,
// `arr[lo:hi]`, `(s).field`, `(s).*`, `x op ANY/ALL arr`). User-typed SQL
// function calls never set `is_internal_op`.
std::unique_ptr<ast::FuncCallExpr> MakeInternalFuncCall(
    std::string name, std::vector<std::unique_ptr<ast::Expr>> args) {
  return std::make_unique<ast::FuncCallExpr>(
      std::move(name), std::move(args), /*is_agg_star=*/false,
      /*is_agg_distinct=*/false, /*filter=*/nullptr, /*window_over=*/nullptr,
      std::vector<std::string>{}, /*internal_op=*/true);
}

// -----------------------------------------------------------------------------
// Numeric Literal & Type Modifier Helpers
// -----------------------------------------------------------------------------

// Checks whether a `PgQuery__Float.fval` string has pure integer syntax
// (optional sign + one or more ASCII digits, no '.' or 'e'/'E').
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
Result<int32_t> ParseTypeModInt(const PgQuery__Node* mod_node) {
  if (mod_node == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: null type modifier node");
  }

  if (mod_node->node_case == PG_QUERY__NODE__NODE_A_CONST &&
      mod_node->a_const != nullptr) {
    const PgQuery__AConst& c = *mod_node->a_const;
    if (c.isnull || c.val_case != PG_QUERY__A__CONST__VAL_IVAL ||
        c.ival == nullptr) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "type modifier must be an integer");
    }
    return c.ival->ival;
  }

  // `libpg-query` may represent negative typmods like `NUMERIC(-1)` as unary
  // `A_Expr("-")` wrapping an integer `A_Const` rather than folding in gram.y.
  if (mod_node->node_case == PG_QUERY__NODE__NODE_A_EXPR &&
      mod_node->a_expr != nullptr) {
    const PgQuery__AExpr& ae = *mod_node->a_expr;
    const auto names = PbNodes(ae.name, ae.n_name);
    if (ae.kind == PG_QUERY__A__EXPR__KIND__AEXPR_OP && ae.lexpr == nullptr &&
        ae.rexpr != nullptr && names.size() == 1) {
      auto op_name = ExtractPgStringNode(names[0]);
      if (!op_name.ok())
        return op_name.status();

      if (op_name.value() == "-" || op_name.value() == "+") {
        if (ae.rexpr->node_case == PG_QUERY__NODE__NODE_A_CONST &&
            ae.rexpr->a_const != nullptr && !ae.rexpr->a_const->isnull &&
            ae.rexpr->a_const->val_case == PG_QUERY__A__CONST__VAL_IVAL &&
            ae.rexpr->a_const->ival != nullptr) {
          const int32_t raw = ae.rexpr->a_const->ival->ival;
          if (op_name.value() == "-") {
            if (raw == std::numeric_limits<int32_t>::min()) {
              return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                   "type modifier integer out of range");
            }
            return -raw;
          }
          return raw;
        }
      }
    }
  }

  return Unsupported("non-constant type modifier");
}

// Parses a `GEOMETRY(...)` subtype modifier from either a single-part
// `ColumnRef` identifier (`GEOMETRY(Point)`) or a string constant
// (`GEOMETRY('Point')`), rejecting unknown or malformed names with `22023`.
Result<GeometrySubtype> ParseGeometrySubtypeMod(const PgQuery__Node* mod_node) {
  if (mod_node == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: null geometry type modifier node");
  }

  std::string_view raw_subtype;
  if (mod_node->node_case == PG_QUERY__NODE__NODE_COLUMN_REF &&
      mod_node->column_ref != nullptr) {
    const auto fields =
        PbNodes(mod_node->column_ref->fields, mod_node->column_ref->n_fields);
    if (fields.size() == 1 && fields[0] != nullptr &&
        fields[0]->node_case == PG_QUERY__NODE__NODE_STRING &&
        fields[0]->string != nullptr) {
      raw_subtype = PbStr(fields[0]->string->sval);
    }
  } else if (mod_node->node_case == PG_QUERY__NODE__NODE_A_CONST &&
             mod_node->a_const != nullptr) {
    const PgQuery__AConst& c = *mod_node->a_const;
    if (!c.isnull && c.val_case == PG_QUERY__A__CONST__VAL_SVAL &&
        c.sval != nullptr) {
      raw_subtype = PbStr(c.sval->sval);
    }
  }

  if (raw_subtype.empty()) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "invalid geometry type modifier");
  }

  const std::optional<GeometrySubtype> sub =
      ParseGeometrySubtypeName(raw_subtype);
  if (!sub.has_value()) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "Invalid geometry type modifier: {}", raw_subtype);
  }
  return *sub;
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
      {"uuid", {TypeId::UUID, "type modifiers on UUID"}},
      {"bytea", {TypeId::BYTEA, "type modifiers on BYTEA"}},
      {"jsonb", {TypeId::JSONB, "type modifiers on JSONB"}},
      {"jsonpath", {TypeId::JSONPATH, "type modifiers on JSONPATH"}},
  };
  return kTable;
}

// -----------------------------------------------------------------------------
// Leaf Expression Converters (`AConst`, `ParamRef`, `ColumnRef`)
// -----------------------------------------------------------------------------

// Converts a `PgQuery__AConst` into `ast::LiteralExpr`:
//   - `isnull`       -> SQL_NULL
//   - `VAL_IVAL`     -> INT4
//   - `VAL_BOOLVAL`  -> BOOLEAN
//   - `VAL_SVAL`     -> TEXT
//   - `VAL_FVAL`     -> INT8 if pure integer fitting int64_t, else FLOAT8
//   - `VAL_BSVAL`    -> 0A000 (bit string literals unsupported)
Result<std::unique_ptr<ast::Expr>> ParseAConst(const PgQuery__AConst& a_const) {
  if (a_const.isnull) {
    return std::make_unique<ast::LiteralExpr>(Value::Null());
  }

  switch (a_const.val_case) {
    case PG_QUERY__A__CONST__VAL_IVAL:
      if (a_const.ival == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: A_Const missing ival payload");
      }
      return std::make_unique<ast::LiteralExpr>(
          Value::MakeInt4(a_const.ival->ival));

    case PG_QUERY__A__CONST__VAL_BOOLVAL:
      if (a_const.boolval == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: A_Const missing boolval payload");
      }
      return std::make_unique<ast::LiteralExpr>(
          Value::MakeBool(a_const.boolval->boolval != 0));

    case PG_QUERY__A__CONST__VAL_SVAL:
      if (a_const.sval == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: A_Const missing sval payload");
      }
      return std::make_unique<ast::LiteralExpr>(
          Value::MakeText(std::string(PbStr(a_const.sval->sval))));

    case PG_QUERY__A__CONST__VAL_FVAL: {
      if (a_const.fval == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: A_Const missing fval payload");
      }
      const std::string_view raw = PbStr(a_const.fval->fval);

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

    case PG_QUERY__A__CONST__VAL_BSVAL:
      return Unsupported("bit string literals");

    case PG_QUERY__A__CONST__VAL__NOT_SET:
    default:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: A_Const node missing literal payload");
  }
}

// Converts a PostgreSQL `ParamRef` (`$1`, `$2`, ...) into `ast::ParamExpr`.
// Rejects `$0` or negative parameter numbers cleanly with SQLSTATE `42601`.
Result<std::unique_ptr<ast::Expr>> ParseParamRef(
    const PgQuery__ParamRef& param_ref) {
  if (param_ref.number <= 0) {
    return Status::Errorf(SqlState::SYNTAX_ERROR, "there is no parameter ${}",
                          param_ref.number);
  }
  return std::make_unique<ast::ParamExpr>(
      static_cast<uint32_t>(param_ref.number));
}

// Converts a `ColumnRef` (up to 4 parts: `col`, `t.col`, `col.field`,
// `s.t.col`, `t.col.field`, `s.t.col.field`, `*`, `t.*`, `col.*`, `s.t.*`,
// `t.col.*`, `s.t.col.*`) into `ast::ColumnRefExpr` or `ast::StarExpr`.
Result<std::unique_ptr<ast::Expr>> ParseColumnRef(
    const PgQuery__ColumnRef& col_ref) {
  const auto fields = PbNodes(col_ref.fields, col_ref.n_fields);
  if (fields.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: ColumnRef missing fields");
  }
  if (fields.size() > 4) {
    return Unsupported("catalog-qualified column reference");
  }

  std::vector<std::string> names;
  names.reserve(fields.size());
  bool ends_with_star = false;

  for (size_t i = 0; i < fields.size(); ++i) {
    const PgQuery__Node* f = fields[i];
    if (f == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: null field node in ColumnRef");
    }

    if (f->node_case == PG_QUERY__NODE__NODE_A_STAR) {
      if (i + 1 != fields.size()) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "improper use of '*' in column reference");
      }
      ends_with_star = true;
    } else if (f->node_case == PG_QUERY__NODE__NODE_STRING &&
               f->string != nullptr) {
      names.emplace_back(PbStr(f->string->sval));
    } else {
      return Unsupported(fmt::format("unexpected field node in ColumnRef: {}",
                                     PbNodeTypeName(f)));
    }
  }

  if (ends_with_star) {
    return std::make_unique<ast::StarExpr>(std::move(names));
  }

  return std::make_unique<ast::ColumnRefExpr>(std::move(names));
}

// -----------------------------------------------------------------------------
// Operator & Predicate `A_Expr` Converters
// -----------------------------------------------------------------------------

// Extracts an operator symbol from `A_Expr.name` (stripping `pg_catalog.`).
Result<std::string> ExtractOperatorName(const PgQuery__AExpr& a_expr) {
  const auto names = PbNodes(a_expr.name, a_expr.n_name);
  if (names.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: A_Expr missing operator name");
  }

  auto qname = ExtractPgQualifiedName(names, "multi-part operator name");
  if (!qname.ok())
    return qname.status();

  if (!qname.value().schema.empty() &&
      ToLowerAscii(qname.value().schema) != "pg_catalog") {
    return Unsupported(fmt::format("custom schema operator '{}.{}'",
                                   qname.value().schema, qname.value().name));
  }
  return qname.value().name;
}

// Desugars `x [NOT] BETWEEN low AND high` from `libpg-query`'s `A_Expr`:
//   - `AEXPR_BETWEEN`:     `lexpr = x`, `rexpr = List[low, high]`
//       -> `x >= low AND x <= high`
//   - `AEXPR_NOT_BETWEEN`: `lexpr = x`, `rexpr = List[low, high]`
//       -> `x < low OR x > high`
//
// Preserves exact SQL 3-valued NULL logic while exposing `[low, high]` directly
// as conjunctive bounds to downstream index selection.
Result<std::unique_ptr<ast::Expr>> ParseBetweenAExpr(
    const PgQuery__AExpr& a_expr, bool is_not_between) {
  if (a_expr.lexpr == nullptr || a_expr.rexpr == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: BETWEEN A_Expr missing lexpr or rexpr");
  }
  if (a_expr.rexpr->node_case != PG_QUERY__NODE__NODE_LIST ||
      a_expr.rexpr->list == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: BETWEEN A_Expr expected List rexpr");
  }

  const auto items =
      PbNodes(a_expr.rexpr->list->items, a_expr.rexpr->list->n_items);
  if (items.size() != 2) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: BETWEEN A_Expr expected 2 bounds");
  }

  auto lhs = ParseExpr(a_expr.lexpr);
  if (!lhs.ok())
    return lhs.status();
  auto low = ParseExpr(items[0]);
  if (!low.ok())
    return low.status();
  auto high = ParseExpr(items[1]);
  if (!high.ok())
    return high.status();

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
//   - `name == ["="]` (`IN`)      -> `x = v1 OR x = v2 OR ...`
//   - `name == ["<>"]` (`NOT IN`) -> `x <> v1 AND x <> v2 AND ...`
//   - Single-element lists collapse directly to `x = v1` / `x <> v1` because
//     `ast::BoolOpExpr(AND/OR)` requires at least 2 operands.
Result<std::unique_ptr<ast::Expr>> ParseInAExpr(const PgQuery__AExpr& a_expr) {
  const auto names = PbNodes(a_expr.name, a_expr.n_name);
  if (names.size() != 1) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: AEXPR_IN missing operator name");
  }
  auto op_name = ExtractPgStringNode(names[0]);
  if (!op_name.ok())
    return op_name.status();

  bool is_not_in = false;
  if (op_name.value() == "=") {
    is_not_in = false;
  } else if (op_name.value() == "<>") {
    is_not_in = true;
  } else {
    return Unsupported(fmt::format("IN operator '{}'", op_name.value()));
  }

  if (a_expr.lexpr == nullptr || a_expr.rexpr == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: AEXPR_IN missing lexpr or rexpr");
  }
  if (a_expr.rexpr->node_case != PG_QUERY__NODE__NODE_LIST ||
      a_expr.rexpr->list == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: AEXPR_IN expected List rexpr");
  }

  const auto items =
      PbNodes(a_expr.rexpr->list->items, a_expr.rexpr->list->n_items);
  if (items.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: AEXPR_IN expected non-empty List");
  }

  auto lhs = ParseExpr(a_expr.lexpr);
  if (!lhs.ok())
    return lhs.status();

  const ast::BinaryOp cmp_op =
      is_not_in ? ast::BinaryOp::NEQ : ast::BinaryOp::EQ;

  if (items.size() == 1) {
    auto rhs = ParseExpr(items[0]);
    if (!rhs.ok())
      return rhs.status();
    return std::make_unique<ast::BinaryOpExpr>(cmp_op, std::move(lhs.value()),
                                               std::move(rhs.value()));
  }

  std::vector<std::unique_ptr<ast::Expr>> comparisons;
  comparisons.reserve(items.size());
  for (size_t i = 0; i < items.size(); ++i) {
    auto rhs = ParseExpr(items[i]);
    if (!rhs.ok())
      return rhs.status();

    std::unique_ptr<ast::Expr> item_lhs = (i + 1 == items.size())
                                              ? std::move(lhs.value())
                                              : CloneExpr(*lhs.value());
    comparisons.push_back(std::make_unique<ast::BinaryOpExpr>(
        cmp_op, std::move(item_lhs), std::move(rhs.value())));
  }

  const ast::BoolOp comb_op = is_not_in ? ast::BoolOp::AND : ast::BoolOp::OR;
  return std::make_unique<ast::BoolOpExpr>(comb_op, std::move(comparisons));
}

// Parses `AEXPR_LIKE` / `AEXPR_ILIKE`, wrapping negated forms (`!~~`, `!~~*`)
// in `NOT (...)` to preserve exact SQL 3-valued NULL semantics.
Result<std::unique_ptr<ast::Expr>> ParseLikeAExpr(const PgQuery__AExpr& a_expr,
                                                  bool is_ilike) {
  if (a_expr.lexpr == nullptr || a_expr.rexpr == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: LIKE/ILIKE A_Expr missing lexpr or rexpr");
  }
  auto op_name_res = ExtractOperatorName(a_expr);
  if (!op_name_res.ok())
    return op_name_res.status();
  const std::string& op_name = op_name_res.value();

  auto lhs = ParseExpr(a_expr.lexpr);
  if (!lhs.ok())
    return lhs.status();
  auto rhs = ParseExpr(a_expr.rexpr);
  if (!rhs.ok())
    return rhs.status();

  const ast::BinaryOp base_op =
      is_ilike ? ast::BinaryOp::ILIKE : ast::BinaryOp::LIKE;
  const bool negated = is_ilike ? (op_name == "!~~*") : (op_name == "!~~");
  const bool positive = is_ilike ? (op_name == "~~*") : (op_name == "~~");

  if (!positive && !negated) {
    return Unsupported(fmt::format("LIKE operator '{}'", op_name));
  }

  auto cmp = std::make_unique<ast::BinaryOpExpr>(
      base_op, std::move(lhs.value()), std::move(rhs.value()));
  if (!negated) {
    return cmp;
  }

  std::vector<std::unique_ptr<ast::Expr>> not_args;
  not_args.push_back(std::move(cmp));
  return std::make_unique<ast::BoolOpExpr>(ast::BoolOp::NOT,
                                           std::move(not_args));
}

// Parses `IS DISTINCT FROM` (`AEXPR_DISTINCT`) and `IS NOT DISTINCT FROM`
// (`AEXPR_NOT_DISTINCT`).
Result<std::unique_ptr<ast::Expr>> ParseDistinctAExpr(
    const PgQuery__AExpr& a_expr, bool is_not_distinct) {
  if (a_expr.lexpr == nullptr || a_expr.rexpr == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Parser: IS [NOT] DISTINCT FROM missing lexpr or rexpr");
  }

  auto lhs = ParseExpr(a_expr.lexpr);
  if (!lhs.ok())
    return lhs.status();
  auto rhs = ParseExpr(a_expr.rexpr);
  if (!rhs.ok())
    return rhs.status();

  const ast::BinaryOp bop = is_not_distinct
                                ? ast::BinaryOp::IS_NOT_DISTINCT_FROM
                                : ast::BinaryOp::IS_DISTINCT_FROM;
  return std::make_unique<ast::BinaryOpExpr>(bop, std::move(lhs.value()),
                                             std::move(rhs.value()));
}

// Parses `AEXPR_OP_ANY` / `AEXPR_OP_ALL` (`x <op> ANY/ALL (array)`), lowering
// to internal `__array_op_any` / `__array_op_all` function calls for Binder.
Result<std::unique_ptr<ast::Expr>> ParseQuantifiedArrayAExpr(
    const PgQuery__AExpr& a_expr, bool is_all) {
  if (a_expr.lexpr == nullptr || a_expr.rexpr == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: AEXPR_OP_ANY/ALL missing lexpr or rexpr");
  }
  auto op_name_res = ExtractOperatorName(a_expr);
  if (!op_name_res.ok())
    return op_name_res.status();
  const std::string& op_name = op_name_res.value();

  static const std::unordered_set<std::string_view> kQuantifiedOps = {
      "=", "<>", "!=", "<", "<=", ">", ">=", "~", "!~", "~*", "!~*",
  };
  if (kQuantifiedOps.find(op_name) == kQuantifiedOps.end()) {
    return Unsupported(fmt::format("quantified array operator '{}'", op_name));
  }

  auto lhs = ParseExpr(a_expr.lexpr);
  if (!lhs.ok())
    return lhs.status();
  auto rhs = ParseExpr(a_expr.rexpr);
  if (!rhs.ok())
    return rhs.status();

  std::vector<std::unique_ptr<ast::Expr>> args;
  args.reserve(3);
  args.push_back(std::make_unique<ast::LiteralExpr>(Value::MakeText(op_name)));
  args.push_back(std::move(lhs.value()));
  args.push_back(std::move(rhs.value()));

  const char* fn = is_all ? "__array_op_all" : "__array_op_any";
  return MakeInternalFuncCall(fn, std::move(args));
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
      {"->", ast::BinaryOp::JSON_GET},
      {"->>", ast::BinaryOp::JSON_GET_TEXT},
      {"#>", ast::BinaryOp::JSON_PATH},
      {"#>>", ast::BinaryOp::JSON_PATH_TEXT},
      {"@>", ast::BinaryOp::JSON_CONTAINS},
      {"<@", ast::BinaryOp::JSON_CONTAINED_BY},
      {"?", ast::BinaryOp::JSON_EXISTS},
      {"?|", ast::BinaryOp::JSON_EXISTS_ANY},
      {"?&", ast::BinaryOp::JSON_EXISTS_ALL},
      {"#-", ast::BinaryOp::JSON_DELETE_PATH},
      {"@?", ast::BinaryOp::JSON_PATH_EXISTS},
      {"@@", ast::BinaryOp::JSON_PATH_MATCH},
      {"<->", ast::BinaryOp::VEC_L2_DIST},
      {"<=>", ast::BinaryOp::VEC_COSINE_DIST},
      {"<#>", ast::BinaryOp::VEC_NEG_IP},
      {"@@@", ast::BinaryOp::TEXT_BM25_MATCH},
  };
  return kOps;
}

// Parses standard `AEXPR_OP` nodes into unary (`+x`, `-x`) or binary operators.
Result<std::unique_ptr<ast::Expr>> ParseOpAExpr(const PgQuery__AExpr& a_expr) {
  auto op_name_res = ExtractOperatorName(a_expr);
  if (!op_name_res.ok())
    return op_name_res.status();
  const std::string& op_name = op_name_res.value();

  const bool has_left = (a_expr.lexpr != nullptr);
  const bool has_right = (a_expr.rexpr != nullptr);

  // Prefix unary operator (`+expr` or `-expr`).
  if (!has_left && has_right) {
    ast::UnaryOp uop;
    if (op_name == "+") {
      uop = ast::UnaryOp::PLUS;
    } else if (op_name == "-") {
      uop = ast::UnaryOp::MINUS;
    } else {
      return Unsupported(fmt::format("unary operator '{}'", op_name));
    }

    // Defensive INT64_MIN guard: if PostgreSQL emits unary `-` over an
    // unsigned `9223372036854775808` `Float` node instead of folding it in
    // `gram.y`, promote it directly to `INT8(INT64_MIN)` rather than letting
    // `ParseAConst` widen `9223372036854775808` to `FLOAT8`.
    if (uop == ast::UnaryOp::MINUS &&
        a_expr.rexpr->node_case == PG_QUERY__NODE__NODE_A_CONST &&
        a_expr.rexpr->a_const != nullptr && !a_expr.rexpr->a_const->isnull &&
        a_expr.rexpr->a_const->val_case == PG_QUERY__A__CONST__VAL_FVAL &&
        a_expr.rexpr->a_const->fval != nullptr &&
        PbStr(a_expr.rexpr->a_const->fval->fval) == "9223372036854775808") {
      return std::make_unique<ast::LiteralExpr>(
          Value::MakeInt8(std::numeric_limits<int64_t>::min()));
    }

    auto rhs = ParseExpr(a_expr.rexpr);
    if (!rhs.ok())
      return rhs.status();
    return std::make_unique<ast::UnaryOpExpr>(uop, std::move(rhs.value()));
  }

  if (!has_left || !has_right) {
    return Unsupported(fmt::format("postfix operator '{}'", op_name));
  }

  // PostgreSQL array overlap operator (`a && b`) lowers directly to
  // `array_overlap(a, b)` without adding a new `BinaryOp` enum value.
  if (op_name == "&&") {
    auto lhs = ParseExpr(a_expr.lexpr);
    if (!lhs.ok())
      return lhs.status();
    auto rhs = ParseExpr(a_expr.rexpr);
    if (!rhs.ok())
      return rhs.status();
    std::vector<std::unique_ptr<ast::Expr>> args;
    args.reserve(2);
    args.push_back(std::move(lhs.value()));
    args.push_back(std::move(rhs.value()));
    return std::make_unique<ast::FuncCallExpr>("array_overlap",
                                               std::move(args));
  }

  const auto& op_table = GetBinaryOpTable();
  const auto op_it = op_table.find(op_name);
  if (op_it == op_table.end()) {
    return Unsupported(fmt::format("binary operator '{}'", op_name));
  }

  auto lhs = ParseExpr(a_expr.lexpr);
  if (!lhs.ok())
    return lhs.status();
  auto rhs = ParseExpr(a_expr.rexpr);
  if (!rhs.ok())
    return rhs.status();

  return std::make_unique<ast::BinaryOpExpr>(
      op_it->second, std::move(lhs.value()), std::move(rhs.value()));
}

Result<std::unique_ptr<ast::Expr>> ParseAExpr(const PgQuery__AExpr& a_expr) {
  switch (a_expr.kind) {
    case PG_QUERY__A__EXPR__KIND__AEXPR_BETWEEN:
      return ParseBetweenAExpr(a_expr, /*is_not_between=*/false);

    case PG_QUERY__A__EXPR__KIND__AEXPR_NOT_BETWEEN:
      return ParseBetweenAExpr(a_expr, /*is_not_between=*/true);

    case PG_QUERY__A__EXPR__KIND__AEXPR_IN:
      return ParseInAExpr(a_expr);

    case PG_QUERY__A__EXPR__KIND__AEXPR_LIKE:
      return ParseLikeAExpr(a_expr, /*is_ilike=*/false);

    case PG_QUERY__A__EXPR__KIND__AEXPR_ILIKE:
      return ParseLikeAExpr(a_expr, /*is_ilike=*/true);

    case PG_QUERY__A__EXPR__KIND__AEXPR_DISTINCT:
      return ParseDistinctAExpr(a_expr, /*is_not_distinct=*/false);

    case PG_QUERY__A__EXPR__KIND__AEXPR_NOT_DISTINCT:
      return ParseDistinctAExpr(a_expr, /*is_not_distinct=*/true);

    case PG_QUERY__A__EXPR__KIND__AEXPR_NULLIF: {
      if (a_expr.lexpr == nullptr || a_expr.rexpr == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: AEXPR_NULLIF missing lexpr or rexpr");
      }
      auto lhs = ParseExpr(a_expr.lexpr);
      if (!lhs.ok())
        return lhs.status();
      auto rhs = ParseExpr(a_expr.rexpr);
      if (!rhs.ok())
        return rhs.status();

      std::vector<std::unique_ptr<ast::Expr>> args;
      args.reserve(2);
      args.push_back(std::move(lhs.value()));
      args.push_back(std::move(rhs.value()));
      return std::make_unique<ast::FuncCallExpr>("nullif", std::move(args));
    }

    case PG_QUERY__A__EXPR__KIND__AEXPR_OP_ANY:
      return ParseQuantifiedArrayAExpr(a_expr, /*is_all=*/false);

    case PG_QUERY__A__EXPR__KIND__AEXPR_OP_ALL:
      return ParseQuantifiedArrayAExpr(a_expr, /*is_all=*/true);

    case PG_QUERY__A__EXPR__KIND__AEXPR_OP:
      return ParseOpAExpr(a_expr);

    default:
      return Unsupported(fmt::format(
          "operator expression kind '{}'",
          PbEnumName(pg_query__a__expr__kind__descriptor, a_expr.kind)));
  }
}

// -----------------------------------------------------------------------------
// Boolean, Null-Test, Cast, Conditional & Function Expression Converters
// -----------------------------------------------------------------------------

Result<std::unique_ptr<ast::Expr>> ParseBoolExpr(
    const PgQuery__BoolExpr& bool_expr) {
  ast::BoolOp op;
  switch (bool_expr.boolop) {
    case PG_QUERY__BOOL_EXPR_TYPE__AND_EXPR:
      op = ast::BoolOp::AND;
      break;
    case PG_QUERY__BOOL_EXPR_TYPE__OR_EXPR:
      op = ast::BoolOp::OR;
      break;
    case PG_QUERY__BOOL_EXPR_TYPE__NOT_EXPR:
      op = ast::BoolOp::NOT;
      break;
    default:
      return Unsupported(fmt::format(
          "boolean operator '{}'",
          PbEnumName(pg_query__bool_expr_type__descriptor, bool_expr.boolop)));
  }

  const auto raw_args = PbNodes(bool_expr.args, bool_expr.n_args);
  if (raw_args.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: BoolExpr missing args");
  }

  std::vector<std::unique_ptr<ast::Expr>> args;
  args.reserve(raw_args.size());
  for (const PgQuery__Node* arg_node : raw_args) {
    auto arg = ParseExpr(arg_node);
    if (!arg.ok())
      return arg.status();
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

Result<std::unique_ptr<ast::Expr>> ParseNullTest(
    const PgQuery__NullTest& null_test) {
  if (null_test.argisrow) {
    return Unsupported("row-value IS [NOT] NULL");
  }

  ast::NullTestKind kind;
  switch (null_test.nulltesttype) {
    case PG_QUERY__NULL_TEST_TYPE__IS_NULL:
      kind = ast::NullTestKind::IS_NULL;
      break;
    case PG_QUERY__NULL_TEST_TYPE__IS_NOT_NULL:
      kind = ast::NullTestKind::IS_NOT_NULL;
      break;
    default:
      return Unsupported(
          fmt::format("null test type '{}'",
                      PbEnumName(pg_query__null_test_type__descriptor,
                                 null_test.nulltesttype)));
  }

  if (null_test.arg == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: NullTest missing arg");
  }
  auto arg = ParseExpr(null_test.arg);
  if (!arg.ok())
    return arg.status();

  return std::make_unique<ast::NullTestExpr>(kind, std::move(arg.value()));
}

Result<std::unique_ptr<ast::Expr>> ParseTypeCast(
    const PgQuery__TypeCast& type_cast) {
  if (type_cast.arg == nullptr || type_cast.type_name == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: TypeCast missing arg or typeName");
  }

  auto arg = ParseExpr(type_cast.arg);
  if (!arg.ok())
    return arg.status();

  auto tref = ParseTypeRef(*type_cast.type_name);
  if (!tref.ok())
    return tref.status();

  return std::make_unique<ast::TypeCastExpr>(std::move(arg.value()),
                                             std::move(tref.value()));
}

Result<std::unique_ptr<ast::Expr>> ParseCaseExpr(
    const PgQuery__CaseExpr& case_expr) {
  const auto raw_whens = PbNodes(case_expr.args, case_expr.n_args);
  if (raw_whens.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: CaseExpr missing WHEN clauses");
  }

  std::unique_ptr<ast::Expr> arg;
  if (case_expr.arg != nullptr) {
    auto arg_res = ParseExpr(case_expr.arg);
    if (!arg_res.ok())
      return arg_res.status();
    arg = std::move(arg_res.value());
  }

  std::vector<ast::CaseWhen> whens;
  whens.reserve(raw_whens.size());
  for (const PgQuery__Node* w_node : raw_whens) {
    if (w_node == nullptr ||
        w_node->node_case != PG_QUERY__NODE__NODE_CASE_WHEN ||
        w_node->case_when == nullptr) {
      return Unsupported("unexpected node inside CaseExpr.args");
    }

    const PgQuery__CaseWhen& w = *w_node->case_when;
    if (w.expr == nullptr || w.result == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: CaseWhen missing expr or result");
    }

    auto cond = ParseExpr(w.expr);
    if (!cond.ok())
      return cond.status();
    auto res = ParseExpr(w.result);
    if (!res.ok())
      return res.status();
    whens.push_back(
        ast::CaseWhen{std::move(cond.value()), std::move(res.value())});
  }

  std::unique_ptr<ast::Expr> else_expr;
  if (case_expr.defresult != nullptr) {
    auto def_res = ParseExpr(case_expr.defresult);
    if (!def_res.ok())
      return def_res.status();
    else_expr = std::move(def_res.value());
  }

  return std::make_unique<ast::CaseExpr>(std::move(arg), std::move(whens),
                                         std::move(else_expr));
}

Result<std::unique_ptr<ast::Expr>> ParseCoalesceExpr(
    const PgQuery__CoalesceExpr& coal_expr) {
  const auto raw_args = PbNodes(coal_expr.args, coal_expr.n_args);
  if (raw_args.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: CoalesceExpr missing args");
  }

  std::vector<std::unique_ptr<ast::Expr>> args;
  args.reserve(raw_args.size());
  for (const PgQuery__Node* a_node : raw_args) {
    auto a_res = ParseExpr(a_node);
    if (!a_res.ok())
      return a_res.status();
    args.push_back(std::move(a_res.value()));
  }

  return std::make_unique<ast::CoalesceExpr>(std::move(args));
}

// `libpg-query` parses `NULLIF(a, b)` as either `NullIfExpr` (`args: [a, b]`)
// or `A_Expr` (`AEXPR_NULLIF`, handled in `ParseAExpr`).
Result<std::unique_ptr<ast::Expr>> ParseNullIfExpr(
    const PgQuery__NullIfExpr& nullif_expr) {
  const auto raw_args = PbNodes(nullif_expr.args, nullif_expr.n_args);
  if (raw_args.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: NullIfExpr missing arguments");
  }

  std::vector<std::unique_ptr<ast::Expr>> args;
  args.reserve(raw_args.size());
  for (const PgQuery__Node* a_node : raw_args) {
    auto a_res = ParseExpr(a_node);
    if (!a_res.ok())
      return a_res.status();
    args.push_back(std::move(a_res.value()));
  }

  return std::make_unique<ast::FuncCallExpr>("nullif", std::move(args));
}

// PostgreSQL `parsenodes.h` `FRAMEOPTION_*` bitmask constants emitted by
// `libpg_query` inside `PgQuery__WindowDef::frame_options`.
constexpr int32_t kPgFrameOptionNonDefault = 0x00001;
constexpr int32_t kPgFrameOptionRange = 0x00002;
constexpr int32_t kPgFrameOptionRows = 0x00004;
constexpr int32_t kPgFrameOptionGroups = 0x00008;
constexpr int32_t kPgFrameOptionStartUnboundedPreceding = 0x00020;
constexpr int32_t kPgFrameOptionEndUnboundedPreceding = 0x00040;
constexpr int32_t kPgFrameOptionStartUnboundedFollowing = 0x00080;
constexpr int32_t kPgFrameOptionEndUnboundedFollowing = 0x00100;
constexpr int32_t kPgFrameOptionStartCurrentRow = 0x00200;
constexpr int32_t kPgFrameOptionEndCurrentRow = 0x00400;
constexpr int32_t kPgFrameOptionStartOffsetPreceding = 0x00800;
constexpr int32_t kPgFrameOptionEndOffsetPreceding = 0x01000;
constexpr int32_t kPgFrameOptionStartOffsetFollowing = 0x02000;
constexpr int32_t kPgFrameOptionEndOffsetFollowing = 0x04000;
constexpr int32_t kPgFrameOptionExcludeCurrentRow = 0x08000;
constexpr int32_t kPgFrameOptionExcludeGroup = 0x10000;
constexpr int32_t kPgFrameOptionExcludeTies = 0x20000;

}  // namespace

Result<ast::WindowDef> ParseWindowDef(const PgQuery__WindowDef& wd) {
  ast::WindowDef out;
  if (wd.name != nullptr && wd.name[0] != '\0') {
    out.name = wd.name;
  }
  if (wd.refname != nullptr && wd.refname[0] != '\0') {
    out.ref_name = wd.refname;
  }

  // Partition expressions (`PARTITION BY ...`).
  const auto part_nodes = PbNodes(wd.partition_clause, wd.n_partition_clause);
  out.partition_by.reserve(part_nodes.size());
  for (const PgQuery__Node* p_node : part_nodes) {
    auto p_res = ParseExpr(p_node);
    if (!p_res.ok())
      return p_res.status();
    out.partition_by.push_back(std::move(p_res.value()));
  }

  // Order expressions (`ORDER BY ...`).
  const auto order_nodes = PbNodes(wd.order_clause, wd.n_order_clause);
  if (!order_nodes.empty()) {
    auto ord_res = ParseSortByList(order_nodes, "window");
    if (!ord_res.ok()) {
      return ord_res.status();
    }
    out.order_by = std::move(ord_res.value());
  }

  // Frame options (`ROWS` / `RANGE` / `GROUPS`, bounds, and `EXCLUDE`).
  const int32_t fopt = wd.frame_options;
  if ((fopt & kPgFrameOptionNonDefault) != 0) {
    ast::WindowFrame frame;
    frame.is_default = false;

    if ((fopt & kPgFrameOptionRows) != 0) {
      frame.mode = ast::WindowFrameMode::ROWS;
    } else if ((fopt & kPgFrameOptionGroups) != 0) {
      frame.mode = ast::WindowFrameMode::GROUPS;
    } else if ((fopt & kPgFrameOptionRange) != 0) {
      frame.mode = ast::WindowFrameMode::RANGE;
    }

    if ((fopt & kPgFrameOptionStartUnboundedPreceding) != 0) {
      frame.start.kind = ast::WindowFrameBoundKind::UNBOUNDED_PRECEDING;
    } else if ((fopt & kPgFrameOptionStartOffsetPreceding) != 0) {
      frame.start.kind = ast::WindowFrameBoundKind::OFFSET_PRECEDING;
    } else if ((fopt & kPgFrameOptionStartCurrentRow) != 0) {
      frame.start.kind = ast::WindowFrameBoundKind::CURRENT_ROW;
    } else if ((fopt & kPgFrameOptionStartOffsetFollowing) != 0) {
      frame.start.kind = ast::WindowFrameBoundKind::OFFSET_FOLLOWING;
    } else if ((fopt & kPgFrameOptionStartUnboundedFollowing) != 0) {
      frame.start.kind = ast::WindowFrameBoundKind::UNBOUNDED_FOLLOWING;
    }

    if ((fopt & kPgFrameOptionEndUnboundedPreceding) != 0) {
      frame.end.kind = ast::WindowFrameBoundKind::UNBOUNDED_PRECEDING;
    } else if ((fopt & kPgFrameOptionEndOffsetPreceding) != 0) {
      frame.end.kind = ast::WindowFrameBoundKind::OFFSET_PRECEDING;
    } else if ((fopt & kPgFrameOptionEndCurrentRow) != 0) {
      frame.end.kind = ast::WindowFrameBoundKind::CURRENT_ROW;
    } else if ((fopt & kPgFrameOptionEndOffsetFollowing) != 0) {
      frame.end.kind = ast::WindowFrameBoundKind::OFFSET_FOLLOWING;
    } else if ((fopt & kPgFrameOptionEndUnboundedFollowing) != 0) {
      frame.end.kind = ast::WindowFrameBoundKind::UNBOUNDED_FOLLOWING;
    }

    if (wd.start_offset != nullptr) {
      auto s_res = ParseExpr(wd.start_offset);
      if (!s_res.ok())
        return s_res.status();
      frame.start.offset = std::move(s_res.value());
    }
    if (wd.end_offset != nullptr) {
      auto e_res = ParseExpr(wd.end_offset);
      if (!e_res.ok())
        return e_res.status();
      frame.end.offset = std::move(e_res.value());
    }

    if ((fopt & kPgFrameOptionExcludeCurrentRow) != 0) {
      frame.exclude = ast::WindowFrameExclude::CURRENT_ROW;
    } else if ((fopt & kPgFrameOptionExcludeGroup) != 0) {
      frame.exclude = ast::WindowFrameExclude::GROUP;
    } else if ((fopt & kPgFrameOptionExcludeTies) != 0) {
      frame.exclude = ast::WindowFrameExclude::TIES;
    } else {
      frame.exclude = ast::WindowFrameExclude::NO_OTHERS;
    }

    out.frame = std::move(frame);
  }

  return out;
}

Result<std::vector<ast::OrderByItem>> ParseSortByList(
    std::span<PgQuery__Node* const> nodes, std::string_view context_label) {
  std::vector<ast::OrderByItem> out;
  out.reserve(nodes.size());

  for (const PgQuery__Node* o_node : nodes) {
    if (o_node == nullptr ||
        o_node->node_case != PG_QUERY__NODE__NODE_SORT_BY ||
        o_node->sort_by == nullptr) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "Parser: {} ORDER BY expected SortBy node",
                            context_label);
    }
    const PgQuery__SortBy& sb = *o_node->sort_by;
    if (sb.sortby_dir == PG_QUERY__SORT_BY_DIR__SORTBY_USING) {
      return Unsupported(
          fmt::format("ORDER BY ... USING operator in {}", context_label));
    }
    auto expr_res = ParseExpr(sb.node);
    if (!expr_res.ok()) {
      return expr_res.status();
    }

    ast::OrderByItem item;
    item.expr = std::move(expr_res.value());
    item.is_desc = (sb.sortby_dir == PG_QUERY__SORT_BY_DIR__SORTBY_DESC);
    if (sb.sortby_nulls == PG_QUERY__SORT_BY_NULLS__SORTBY_NULLS_FIRST) {
      item.nulls_first = true;
    } else if (sb.sortby_nulls == PG_QUERY__SORT_BY_NULLS__SORTBY_NULLS_LAST) {
      item.nulls_first = false;
    }
    out.push_back(std::move(item));
  }

  return out;
}

std::vector<ast::OrderByItem> CloneOrderByList(
    const std::vector<ast::OrderByItem>& src) {
  std::vector<ast::OrderByItem> out;
  out.reserve(src.size());
  for (const auto& ob : src) {
    out.push_back(ast::OrderByItem{
        ob.expr ? CloneExpr(*ob.expr) : nullptr,
        ob.is_desc,
        ob.nulls_first,
    });
  }
  return out;
}

namespace {

ast::WindowDef CloneWindowDef(const ast::WindowDef& wd) {
  ast::WindowDef copy;
  copy.name = wd.name;
  copy.ref_name = wd.ref_name;
  copy.partition_by.reserve(wd.partition_by.size());
  for (const auto& p : wd.partition_by) {
    copy.partition_by.push_back(p ? CloneExpr(*p) : nullptr);
  }
  copy.order_by = CloneOrderByList(wd.order_by);
  if (wd.frame.has_value()) {
    ast::WindowFrame f;
    f.mode = wd.frame->mode;
    f.start.kind = wd.frame->start.kind;
    f.start.offset =
        wd.frame->start.offset ? CloneExpr(*wd.frame->start.offset) : nullptr;
    f.end.kind = wd.frame->end.kind;
    f.end.offset =
        wd.frame->end.offset ? CloneExpr(*wd.frame->end.offset) : nullptr;
    f.exclude = wd.frame->exclude;
    f.is_default = wd.frame->is_default;
    copy.frame = std::move(f);
  }
  return copy;
}

Result<std::unique_ptr<ast::Expr>> ParseFuncCall(const PgQuery__FuncCall& fc) {
  // Reject unsupported aggregate modifiers (`WITHIN GROUP`, `VARIADIC`)
  // cleanly with SQLSTATE `0A000`. Per-aggregate `ORDER BY` is parsed below
  // and validated by `Binder`.
  if (fc.agg_within_group)
    return Unsupported("WITHIN GROUP in function call");
  if (fc.func_variadic)
    return Unsupported("VARIADIC function call");

  const auto funcname_nodes = PbNodes(fc.funcname, fc.n_funcname);
  if (funcname_nodes.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: FuncCall missing funcname");
  }

  auto qname =
      ExtractPgQualifiedName(funcname_nodes, "multi-part function name");
  if (!qname.ok())
    return qname.status();

  if (!qname.value().schema.empty() &&
      ToLowerAscii(qname.value().schema) != "pg_catalog") {
    return Unsupported(fmt::format("schema-qualified function '{}.{}'",
                                   qname.value().schema, qname.value().name));
  }

  // Function name existence and internal-op access checks are owned strictly
  // by `Binder` so `rocksql_parser` stays purely syntactic with zero dependency
  // on `FunctionRegistry`.
  const std::string func_name = ToLowerAscii(qname.value().name);

  // `COUNT(DISTINCT *)` is invalid SQL syntax in PostgreSQL (`42601`).
  if (fc.agg_star && fc.agg_distinct) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "cannot use DISTINCT with '*' in function call");
  }

  const auto raw_args = PbNodes(fc.args, fc.n_args);
  std::vector<std::unique_ptr<ast::Expr>> args;
  std::vector<std::string> arg_names;
  if (!raw_args.empty()) {
    if (fc.agg_star) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "cannot mix '*' with arguments in function call");
    }
    args.reserve(raw_args.size());
    bool saw_named = false;
    bool saw_positional = false;
    for (const PgQuery__Node* a_node : raw_args) {
      if (a_node != nullptr &&
          a_node->node_case == PG_QUERY__NODE__NODE_NAMED_ARG_EXPR &&
          a_node->named_arg_expr != nullptr) {
        if (func_name != "struct_pack") {
          return Unsupported("named function arguments");
        }
        saw_named = true;
        const std::string_view aname = PbStr(a_node->named_arg_expr->name);
        if (aname.empty()) {
          return Status::Error(SqlState::SYNTAX_ERROR,
                               "struct_pack field name cannot be empty");
        }
        auto a_res = ParseExpr(a_node->named_arg_expr->arg);
        if (!a_res.ok())
          return a_res.status();
        args.push_back(std::move(a_res.value()));
        arg_names.emplace_back(aname);
      } else {
        saw_positional = true;
        auto a_res = ParseExpr(a_node);
        if (!a_res.ok())
          return a_res.status();
        args.push_back(std::move(a_res.value()));
        arg_names.emplace_back();
      }
    }
    if (!saw_named) {
      arg_names.clear();
    } else if (saw_positional) {
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "struct_pack cannot mix named and positional arguments");
    }
  }

  std::vector<ast::OrderByItem> agg_order;
  const auto order_nodes = PbNodes(fc.agg_order, fc.n_agg_order);
  if (!order_nodes.empty()) {
    auto ord_res = ParseSortByList(order_nodes, "aggregate");
    if (!ord_res.ok()) {
      return ord_res.status();
    }
    agg_order = std::move(ord_res.value());
  }

  std::unique_ptr<ast::Expr> agg_filter;
  if (fc.agg_filter != nullptr) {
    auto f_res = ParseExpr(fc.agg_filter);
    if (!f_res.ok())
      return f_res.status();
    agg_filter = std::move(f_res.value());
  }

  std::unique_ptr<ast::WindowDef> over;
  if (fc.over != nullptr) {
    auto over_res = ParseWindowDef(*fc.over);
    if (!over_res.ok())
      return over_res.status();
    over = std::make_unique<ast::WindowDef>(std::move(over_res.value()));
  }

  return std::make_unique<ast::FuncCallExpr>(
      func_name, std::move(args), fc.agg_star != 0, fc.agg_distinct != 0,
      std::move(agg_filter), std::move(over), std::move(arg_names),
      /*internal_op=*/false, std::move(agg_order));
}

// -----------------------------------------------------------------------------
// Subquery, Collation, SQLValueFunction & Subscript Converters
// -----------------------------------------------------------------------------

// Parses PostgreSQL `SubLink` expression subqueries:
//   - `EXISTS_SUBLINK` -> `SubqueryKind::EXISTS`
// Parses PostgreSQL `SubLink`:
//   - `EXISTS_SUBLINK` -> `SubqueryKind::EXISTS`
//   - `ANY_SUBLINK` with empty `oper_name` (`IN`) or `"="` (`= ANY`) ->
//     `SubqueryKind::IN_SUBQUERY` (`BinaryOp::EQ`); other comparison operators
//     (`<>`/`!=`, `<`, `<=`, `>`, `>=`) -> `SubqueryKind::ANY_SUBQUERY`
//   - `ALL_SUBLINK` with any of the 6 comparison operators ->
//     `SubqueryKind::ALL_SUBQUERY`
//   - `EXPR_SUBLINK` -> `SubqueryKind::SCALAR`
//   - `ARRAY_SUBLINK` -> `SubqueryKind::ARRAY`
// Rejects `ROWCOMPARE_SUBLINK`, `MULTIEXPR_SUBLINK`, and non-comparison
// quantified operators with SQLSTATE `0A000`.
Result<std::unique_ptr<ast::Expr>> ParseSubLink(
    const PgQuery__SubLink& sublink) {
  auto parse_quantified_op =
      [](std::string_view op_name,
         std::string_view label) -> Result<ast::BinaryOp> {
    if (op_name == "=")
      return ast::BinaryOp::EQ;
    if (op_name == "<>" || op_name == "!=")
      return ast::BinaryOp::NEQ;
    if (op_name == "<")
      return ast::BinaryOp::LT;
    if (op_name == "<=")
      return ast::BinaryOp::LE;
    if (op_name == ">")
      return ast::BinaryOp::GT;
    if (op_name == ">=")
      return ast::BinaryOp::GE;
    return Unsupported(
        fmt::format("{} subquery operator '{}'", label, op_name));
  };

  ast::SubqueryKind sub_kind;
  ast::BinaryOp compare_op = ast::BinaryOp::EQ;
  std::unique_ptr<ast::Expr> test_expr;

  switch (sublink.sub_link_type) {
    case PG_QUERY__SUB_LINK_TYPE__EXISTS_SUBLINK:
      sub_kind = ast::SubqueryKind::EXISTS;
      if (sublink.testexpr != nullptr) {
        return Unsupported("EXISTS subquery with testexpr");
      }
      break;

    case PG_QUERY__SUB_LINK_TYPE__EXPR_SUBLINK:
      sub_kind = ast::SubqueryKind::SCALAR;
      if (sublink.testexpr != nullptr) {
        return Unsupported("scalar subquery with testexpr");
      }
      break;

    case PG_QUERY__SUB_LINK_TYPE__ARRAY_SUBLINK:
      sub_kind = ast::SubqueryKind::ARRAY;
      if (sublink.testexpr != nullptr) {
        return Unsupported("ARRAY subquery with testexpr");
      }
      break;

    case PG_QUERY__SUB_LINK_TYPE__ANY_SUBLINK:
    case PG_QUERY__SUB_LINK_TYPE__ALL_SUBLINK: {
      const bool is_all =
          (sublink.sub_link_type == PG_QUERY__SUB_LINK_TYPE__ALL_SUBLINK);
      const std::string_view quant_label = is_all ? "ALL" : "ANY";

      const auto oper_nodes = PbNodes(sublink.oper_name, sublink.n_oper_name);
      if (!oper_nodes.empty()) {
        auto qname = ExtractPgQualifiedName(
            oper_nodes, is_all ? "multi-part ALL subquery operator"
                               : "multi-part ANY subquery operator");
        if (!qname.ok())
          return qname.status();

        if (!qname.value().schema.empty() &&
            ToLowerAscii(qname.value().schema) != "pg_catalog") {
          return Unsupported(fmt::format("{} subquery operator '{}.{}'",
                                         quant_label, qname.value().schema,
                                         qname.value().name));
        }

        auto op_res = parse_quantified_op(qname.value().name, quant_label);
        if (!op_res.ok())
          return op_res.status();
        compare_op = op_res.value();
      } else if (is_all) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: ALL_SUBLINK missing oper_name");
      }

      if (sublink.testexpr == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            fmt::format("Parser: {}_SUBLINK missing testexpr", quant_label));
      }
      auto test_res = ParseExpr(sublink.testexpr);
      if (!test_res.ok())
        return test_res.status();
      test_expr = std::move(test_res.value());

      if (is_all) {
        sub_kind = ast::SubqueryKind::ALL_SUBQUERY;
      } else if (compare_op == ast::BinaryOp::EQ) {
        sub_kind = ast::SubqueryKind::IN_SUBQUERY;
      } else {
        sub_kind = ast::SubqueryKind::ANY_SUBQUERY;
      }
      break;
    }

    default:
      return Unsupported(
          fmt::format("subquery link type '{}'",
                      PbEnumName(pg_query__sub_link_type__descriptor,
                                 sublink.sub_link_type)));
  }

  if (sublink.subselect == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: SubLink missing subselect");
  }
  if (sublink.subselect->node_case != PG_QUERY__NODE__NODE_SELECT_STMT ||
      sublink.subselect->select_stmt == nullptr) {
    return Unsupported("non-SELECT subquery expression");
  }

  auto inner_sel = ParseSelectStmtNode(*sublink.subselect->select_stmt,
                                       /*allow_locking_clause=*/false);
  if (!inner_sel.ok())
    return inner_sel.status();

  return std::make_unique<ast::SubqueryExpr>(
      sub_kind, std::move(test_expr), std::move(inner_sel.value()), compare_op);
}

// Accepts standard no-op collations (`default`, `C`, `POSIX`, optionally
// prefixed with `pg_catalog.`) by unwrapping `CollateClause.arg`; rejects
// locale-specific collations cleanly with SQLSTATE `0A000`.
Result<std::unique_ptr<ast::Expr>> ParseCollateClause(
    const PgQuery__CollateClause& coll) {
  const auto coll_nodes = PbNodes(coll.collname, coll.n_collname);
  if (coll.arg == nullptr || coll_nodes.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: CollateClause missing arg or collname");
  }

  auto qname = ExtractPgQualifiedName(coll_nodes, "multi-part collation name");
  if (!qname.ok())
    return qname.status();

  const std::string& sch = qname.value().schema;
  const std::string& col = qname.value().name;
  const std::string full_name =
      sch.empty() ? col : fmt::format("{}.{}", sch, col);
  if (!sch.empty() && ToLowerAscii(sch) != "pg_catalog") {
    return Unsupported(fmt::format("collation '{}'", full_name));
  }

  const std::string coll_base = ToLowerAscii(col);
  if (coll_base != "default" && coll_base != "c" && coll_base != "posix") {
    return Unsupported(fmt::format("collation '{}'", full_name));
  }

  return ParseExpr(coll.arg);
}

// Translates PostgreSQL's parens-free SQL value keywords (`CURRENT_SCHEMA`,
// `CURRENT_CATALOG`, `CURRENT_DATE`, `CURRENT_TIMESTAMP`, `LOCALTIMESTAMP`)
// into zero-argument built-in function calls.
Result<std::unique_ptr<ast::Expr>> ParseSQLValueFunction(
    const PgQuery__SQLValueFunction& svf) {
  switch (svf.op) {
    case PG_QUERY__SQLVALUE_FUNCTION_OP__SVFOP_CURRENT_SCHEMA:
      return std::make_unique<ast::FuncCallExpr>(
          "current_schema", std::vector<std::unique_ptr<ast::Expr>>{});

    case PG_QUERY__SQLVALUE_FUNCTION_OP__SVFOP_CURRENT_CATALOG:
      return std::make_unique<ast::FuncCallExpr>(
          "current_database", std::vector<std::unique_ptr<ast::Expr>>{});

    case PG_QUERY__SQLVALUE_FUNCTION_OP__SVFOP_CURRENT_DATE:
      return std::make_unique<ast::FuncCallExpr>(
          "current_date", std::vector<std::unique_ptr<ast::Expr>>{});

    case PG_QUERY__SQLVALUE_FUNCTION_OP__SVFOP_CURRENT_TIMESTAMP:
    case PG_QUERY__SQLVALUE_FUNCTION_OP__SVFOP_CURRENT_TIMESTAMP_N:
      return std::make_unique<ast::FuncCallExpr>(
          "current_timestamp", std::vector<std::unique_ptr<ast::Expr>>{});

    case PG_QUERY__SQLVALUE_FUNCTION_OP__SVFOP_LOCALTIMESTAMP:
    case PG_QUERY__SQLVALUE_FUNCTION_OP__SVFOP_LOCALTIMESTAMP_N:
      return std::make_unique<ast::FuncCallExpr>(
          "localtimestamp", std::vector<std::unique_ptr<ast::Expr>>{});

    default:
      return Unsupported(fmt::format(
          "SQL value function '{}'",
          PbEnumName(pg_query__sqlvalue_function_op__descriptor, svf.op)));
  }
}

// Translates PostgreSQL `GREATEST(a, b, ...)` / `LEAST(a, b, ...)` (`MinMaxExpr`)
// into standard built-in variadic function calls.
Result<std::unique_ptr<ast::Expr>> ParseMinMaxExpr(
    const PgQuery__MinMaxExpr& mm) {
  std::string fn_name;
  switch (mm.op) {
    case PG_QUERY__MIN_MAX_OP__IS_GREATEST:
      fn_name = "greatest";
      break;
    case PG_QUERY__MIN_MAX_OP__IS_LEAST:
      fn_name = "least";
      break;
    default:
      return Unsupported("unknown MinMaxExpr operator");
  }

  const auto raw_args = PbNodes(mm.args, mm.n_args);
  if (raw_args.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "GREATEST/LEAST requires at least 1 argument");
  }

  std::vector<std::unique_ptr<ast::Expr>> args;
  args.reserve(raw_args.size());
  for (const PgQuery__Node* a_node : raw_args) {
    auto a_res = ParseExpr(a_node);
    if (!a_res.ok())
      return a_res.status();
    args.push_back(std::move(a_res).value());
  }

  return std::make_unique<ast::FuncCallExpr>(std::move(fn_name),
                                             std::move(args));
}

// Translates PostgreSQL `ARRAY[e1, e2, ...]` (`A_ArrayExpr`) into an internal
// `__make_array(...)` constructor producing a native `ARRAY<T>`.
Result<std::unique_ptr<ast::Expr>> ParseAArrayExpr(
    const PgQuery__AArrayExpr& arr) {
  const auto elems = PbNodes(arr.elements, arr.n_elements);
  std::vector<std::unique_ptr<ast::Expr>> args;
  args.reserve(elems.size());
  for (const PgQuery__Node* elem : elems) {
    auto e_res = ParseExpr(elem);
    if (!e_res.ok())
      return e_res.status();
    args.push_back(std::move(e_res).value());
  }

  return MakeInternalFuncCall("__make_array", std::move(args));
}

// Translates PostgreSQL `ROW(e1, e2, ...)` / `(e1, e2, ...)` (`RowExpr`) into
// an internal `__row_expr(...)` node so Binder can preserve syntactic
// `RowCompareExpr` 3VL semantics (`(1, NULL) = (1, NULL) -> NULL`) when used
// directly in a comparison and lower to `__make_struct` everywhere else.
Result<std::unique_ptr<ast::Expr>> ParseRowExpr(const PgQuery__RowExpr& row) {
  const auto raw_args = PbNodes(row.args, row.n_args);
  std::vector<std::unique_ptr<ast::Expr>> args;
  args.reserve(raw_args.size());
  for (const PgQuery__Node* a_node : raw_args) {
    auto a_res = ParseExpr(a_node);
    if (!a_res.ok())
      return a_res.status();
    args.push_back(std::move(a_res).value());
  }
  return MakeInternalFuncCall("__row_expr", std::move(args));
}

// Converts indirection chains (`arr[i]`, `arr[l:u]`, `(s).field`, `(s).*`, and
// arbitrary combinations like `a[1].b[2]`) into internal helper calls.
Result<std::unique_ptr<ast::Expr>> ParseIndirection(
    const PgQuery__AIndirection& ind) {
  const auto steps = PbNodes(ind.indirection, ind.n_indirection);
  if (ind.arg == nullptr || steps.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: A_Indirection missing arg or indirection");
  }

  auto cur_res = ParseExpr(ind.arg);
  if (!cur_res.ok())
    return cur_res.status();
  std::unique_ptr<ast::Expr> cur = std::move(cur_res.value());

  for (size_t i = 0; i < steps.size(); ++i) {
    const PgQuery__Node* step = steps[i];
    if (step == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: null indirection step");
    }

    if (step->node_case == PG_QUERY__NODE__NODE_A_INDICES &&
        step->a_indices != nullptr) {
      const PgQuery__AIndices& idx = *step->a_indices;
      if (idx.is_slice) {
        std::unique_ptr<ast::Expr> lo;
        if (idx.lidx != nullptr) {
          auto l_res = ParseExpr(idx.lidx);
          if (!l_res.ok())
            return l_res.status();
          lo = std::move(l_res.value());
        } else {
          lo = std::make_unique<ast::LiteralExpr>(
              Value::Null(LogicalType{TypeId::INT4}));
        }

        std::unique_ptr<ast::Expr> hi;
        if (idx.uidx != nullptr) {
          auto u_res = ParseExpr(idx.uidx);
          if (!u_res.ok())
            return u_res.status();
          hi = std::move(u_res.value());
        } else {
          hi = std::make_unique<ast::LiteralExpr>(
              Value::Null(LogicalType{TypeId::INT4}));
        }

        std::vector<std::unique_ptr<ast::Expr>> args;
        args.reserve(3);
        args.push_back(std::move(cur));
        args.push_back(std::move(lo));
        args.push_back(std::move(hi));
        cur = MakeInternalFuncCall("__array_slice", std::move(args));
        continue;
      }

      if (idx.uidx == nullptr) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "missing array subscript expression");
      }
      auto idx_expr = ParseExpr(idx.uidx);
      if (!idx_expr.ok())
        return idx_expr.status();

      std::vector<std::unique_ptr<ast::Expr>> args;
      args.reserve(2);
      args.push_back(std::move(cur));
      args.push_back(std::move(idx_expr.value()));
      cur = MakeInternalFuncCall("__array_subscript", std::move(args));
      continue;
    }

    if (step->node_case == PG_QUERY__NODE__NODE_STRING &&
        step->string != nullptr) {
      const std::string field_name(PbStr(step->string->sval));
      std::vector<std::unique_ptr<ast::Expr>> args;
      args.reserve(2);
      args.push_back(std::move(cur));
      args.push_back(
          std::make_unique<ast::LiteralExpr>(Value::MakeText(field_name)));
      cur = MakeInternalFuncCall("__struct_field_by_name", std::move(args));
      continue;
    }

    if (step->node_case == PG_QUERY__NODE__NODE_A_STAR) {
      if (i + 1 != steps.size()) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "improper use of '*' in field selection");
      }
      std::vector<std::unique_ptr<ast::Expr>> args;
      args.push_back(std::move(cur));
      cur = MakeInternalFuncCall("__struct_star", std::move(args));
      continue;
    }

    return Unsupported(
        fmt::format("indirection node '{}'", PbNodeTypeName(step)));
  }

  return cur;
}

}  // namespace

// -----------------------------------------------------------------------------
// Shared Qualified-Name, TypeName, RangeVar & Cloning Implementations
// -----------------------------------------------------------------------------

Result<PgQualifiedName> ExtractPgQualifiedName(
    std::span<PgQuery__Node* const> name_nodes,
    std::string_view multi_part_feature) {
  if (name_nodes.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: expected non-empty identifier name array");
  }

  if (name_nodes.size() == 1) {
    auto name = ExtractPgStringNode(name_nodes[0]);
    if (!name.ok())
      return name.status();
    return PgQualifiedName{"", std::move(name.value())};
  }
  if (name_nodes.size() == 2) {
    auto sch = ExtractPgStringNode(name_nodes[0]);
    if (!sch.ok())
      return sch.status();
    auto name = ExtractPgStringNode(name_nodes[1]);
    if (!name.ok())
      return name.status();
    return PgQualifiedName{std::move(sch.value()), std::move(name.value())};
  }
  return Unsupported(multi_part_feature);
}

Result<std::string> ExtractBaseTypeName(const PgQuery__TypeName& type_name) {
  const auto name_nodes = PbNodes(type_name.names, type_name.n_names);
  if (name_nodes.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: TypeName missing names array");
  }

  auto qname = ExtractPgQualifiedName(
      name_nodes, "schema-qualified or multi-part type name");
  if (!qname.ok())
    return qname.status();

  if (!qname.value().schema.empty() &&
      ToLowerAscii(qname.value().schema) != "pg_catalog") {
    return Unsupported("schema-qualified or multi-part type name");
  }
  return ToLowerAscii(qname.value().name);
}

Result<ast::TypeRef> ParseTypeRef(const PgQuery__TypeName& type_name) {
  if (type_name.setof)
    return Unsupported("SETOF return type");
  if (type_name.pct_type)
    return Unsupported("%TYPE reference");

  const auto arr_bounds =
      PbNodes(type_name.array_bounds, type_name.n_array_bounds);
  const size_t array_dims = arr_bounds.size();
  if (array_dims > LogicalType::kMaxNestingDepth) {
    return Status::Errorf(SqlState::PROGRAM_LIMIT_EXCEEDED,
                          "array nesting depth {} exceeds maximum {}",
                          array_dims, LogicalType::kMaxNestingDepth);
  }

  const auto name_nodes = PbNodes(type_name.names, type_name.n_names);
  if (name_nodes.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: TypeName missing names array");
  }
  auto qname_res = ExtractPgQualifiedName(
      name_nodes, "cross-database catalog qualification in type name");
  if (!qname_res.ok())
    return qname_res.status();

  const std::string& raw_schema = qname_res.value().schema;
  const std::string& raw_type = qname_res.value().name;
  const std::string lower_schema = ToLowerAscii(raw_schema);
  const std::string raw_name = ToLowerAscii(raw_type);

  const auto typmods = PbNodes(type_name.typmods, type_name.n_typmods);
  const bool has_typmods = !typmods.empty();

  auto wrap_arrays = [&](LogicalType elem_type) -> LogicalType {
    LogicalType t = std::move(elem_type);
    for (size_t d = 0; d < array_dims; ++d) {
      t = LogicalType::Array(std::move(t));
    }
    return t;
  };

  const bool is_builtin_ns =
      (lower_schema.empty() || lower_schema == "pg_catalog");

  if (is_builtin_ns) {
    // Keep `regclass[]`, `regtype[]`, etc. mapped to `ARRAY<TEXT>` so catalog
    // queries like `('{users}'::regclass[])[1]` stay 100% compatible.
    static const std::unordered_set<std::string_view> kRegTypes = {
        "regclass",     "regtype",     "regproc",      "regprocedure",
        "regoper",      "regoperator", "regconfig",    "regdictionary",
        "regnamespace", "regrole",     "regcollation",
    };

    const auto& simple_types = GetSimpleTypeTable();
    if (const auto it = simple_types.find(raw_name); it != simple_types.end()) {
      if (has_typmods)
        return Unsupported(it->second.typmod_err_msg);
      const bool is_regclass = (array_dims == 0 && raw_name == "regclass");
      const bool is_regtype = (array_dims == 0 && raw_name == "regtype");
      const LogicalType base_t =
          (array_dims > 0 && kRegTypes.contains(raw_name))
              ? LogicalType{TypeId::TEXT}
              : LogicalType{it->second.type_id};
      return ast::TypeRef::FromResolved(wrap_arrays(base_t), is_regclass,
                                        is_regtype);
    }

    if (raw_name == "varchar" || raw_name == "bpchar" || raw_name == "char" ||
        raw_name == "character" || raw_name == "character varying") {
      if (has_typmods) {
        if (typmods.size() != 1) {
          return Unsupported("multi-argument character type modifier");
        }
        auto len = ParseTypeModInt(typmods[0]);
        if (!len.ok())
          return len.status();
        if (len.value() < 1) {
          return Status::Errorf(SqlState::SYNTAX_ERROR,
                                "length for type {} must be at least 1",
                                raw_name);
        }
      }
      return ast::TypeRef::FromResolved(wrap_arrays(LogicalType{TypeId::TEXT}));
    }

    if (raw_name == "numeric" || raw_name == "decimal") {
      if (!has_typmods) {
        return ast::TypeRef::FromResolved(wrap_arrays(
            LogicalType::Numeric(LogicalType::kDefaultNumericPrecision,
                                 LogicalType::kDefaultNumericScale)));
      }
      if (typmods.size() > 2) {
        return Status::Errorf(SqlState::SYNTAX_ERROR,
                              "invalid type modifier for type {}", raw_name);
      }
      auto p_res = ParseTypeModInt(typmods[0]);
      if (!p_res.ok())
        return p_res.status();
      int32_t s_val = 0;
      if (typmods.size() == 2) {
        auto s_res = ParseTypeModInt(typmods[1]);
        if (!s_res.ok())
          return s_res.status();
        s_val = s_res.value();
      }
      const int32_t p_val = p_res.value();
      if (p_val < 1 ||
          p_val > static_cast<int32_t>(LogicalType::kMaxNumericPrecision) ||
          s_val < 0 || s_val > p_val) {
        return Status::Errorf(SqlState::NUMERIC_OUT_OF_RANGE,
                              "NUMERIC precision/scale out of range: ({}, {})",
                              p_val, s_val);
      }
      return ast::TypeRef::FromResolved(wrap_arrays(LogicalType::Numeric(
          static_cast<uint8_t>(p_val), static_cast<uint8_t>(s_val))));
    }

    if (raw_name == "vector") {
      if (!has_typmods) {
        return ast::TypeRef::FromResolved(wrap_arrays(LogicalType::Vector(0)));
      }
      if (typmods.size() != 1) {
        return Status::Errorf(SqlState::SYNTAX_ERROR,
                              "invalid type modifier for type vector");
      }
      auto dim_res = ParseTypeModInt(typmods[0]);
      if (!dim_res.ok()) {
        return dim_res.status();
      }
      const int32_t dim = dim_res.value();
      if (dim < 1) {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "dimensions for type vector must be at least 1");
      }
      if (dim > static_cast<int32_t>(LogicalType::kMaxVectorDim)) {
        return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                              "dimensions for type vector cannot exceed {}",
                              LogicalType::kMaxVectorDim);
      }
      return ast::TypeRef::FromResolved(
          wrap_arrays(LogicalType::Vector(static_cast<uint16_t>(dim))));
    }

    if (raw_name == "geometry") {
      if (!has_typmods) {
        return ast::TypeRef::FromResolved(wrap_arrays(LogicalType::Geometry()));
      }
      if (typmods.size() > 2) {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "invalid type modifier for type geometry");
      }

      auto sub_res = ParseGeometrySubtypeMod(typmods[0]);
      if (!sub_res.ok()) {
        return sub_res.status();
      }

      int32_t srid = 0;
      if (typmods.size() == 2) {
        auto srid_res = ParseTypeModInt(typmods[1]);
        if (!srid_res.ok()) {
          return srid_res.status();
        }
        srid = srid_res.value();
        if (!IsValidGeometrySrid(srid)) {
          return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                                "geometry SRID {} out of range [0, {}]", srid,
                                kMaxGeometrySrid);
        }
      }

      return ast::TypeRef::FromResolved(
          wrap_arrays(LogicalType::Geometry(sub_res.value(), srid)));
    }

    if (raw_name == "timestamp" || raw_name == "timestamptz") {
      if (has_typmods) {
        if (typmods.size() != 1) {
          return Status::Errorf(SqlState::SYNTAX_ERROR,
                                "invalid type modifier for type {}", raw_name);
        }
        auto prec = ParseTypeModInt(typmods[0]);
        if (!prec.ok())
          return prec.status();
        if (prec.value() < 0 || prec.value() > 6) {
          return Status::Errorf(
              SqlState::INVALID_PARAMETER_VALUE,
              "TIMESTAMP({}) precision must be between 0 and 6", prec.value());
        }
      }
      return ast::TypeRef::FromResolved(wrap_arrays(
          LogicalType{(raw_name == "timestamptz") ? TypeId::TIMESTAMPTZ
                                                  : TypeId::TIMESTAMP}));
    }

    if (raw_name == "interval") {
      if (has_typmods) {
        if (typmods.size() > 2) {
          return Status::Error(SqlState::SYNTAX_ERROR,
                               "invalid type modifier for type interval");
        }
        auto mask_res = ParseTypeModInt(typmods[0]);
        if (!mask_res.ok())
          return mask_res.status();
        if (typmods.size() == 2) {
          auto prec = ParseTypeModInt(typmods[1]);
          if (!prec.ok())
            return prec.status();
          if (prec.value() < 0 || prec.value() > 6) {
            return Status::Errorf(
                SqlState::INVALID_PARAMETER_VALUE,
                "INTERVAL({}) precision must be between 0 and 6", prec.value());
          }
        }
      }
      return ast::TypeRef::FromResolved(
          wrap_arrays(LogicalType{TypeId::INTERVAL}));
    }

    // Reject well-known unsupported PostgreSQL built-in types upfront with
    // `0A000` while allowing arbitrary user-defined composite type names.
    static const std::unordered_set<std::string_view> kUnsupportedPgBuiltins = {
        "inet",   "cidr", "macaddr", "macaddr8", "xml",     "money", "bit",
        "varbit", "time", "timetz",  "tsvector", "tsquery", "json",  "record",
    };
    if (kUnsupportedPgBuiltins.contains(raw_name)) {
      return Unsupported(fmt::format("data type '{}'", raw_name));
    }
  }

  if (has_typmods) {
    return Unsupported(fmt::format("type modifiers on '{}'", raw_type));
  }

  ast::TypeRef ref;
  ref.schema_name = raw_schema;
  ref.type_name = raw_type;
  ref.array_dims = static_cast<uint8_t>(array_dims);
  return ref;
}

Result<LogicalType> ParseTypeName(const PgQuery__TypeName& type_name,
                                  bool allow_array) {
  auto ref = ParseTypeRef(type_name);
  if (!ref.ok())
    return ref.status();
  if (!ref.value().IsResolved()) {
    return Unsupported(fmt::format("data type '{}'", ref.value().type_name));
  }
  const LogicalType& t = *ref.value().resolved;
  if (!allow_array && t.id == TypeId::ARRAY) {
    return Unsupported("array types");
  }
  return t;
}

Result<ast::TableRef> ParseRangeVar(const PgQuery__RangeVar& rv,
                                    bool allow_alias) {
  if (!PbStr(rv.catalogname).empty()) {
    return Unsupported("cross-database catalog qualification");
  }

  // `RangeVar.inh` is `true` for normal table references and `false` when
  // `ONLY <table>` is written.
  if (!rv.inh) {
    return Unsupported("ONLY table modifier");
  }

  const std::string_view relpersistence = PbStr(rv.relpersistence);
  if (!relpersistence.empty() && relpersistence != "p") {
    return Unsupported("TEMPORARY or UNLOGGED tables");
  }

  const std::string_view relname = PbStr(rv.relname);
  if (relname.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: RangeVar missing relname");
  }

  ast::TableRef ref;
  ref.schema_name = std::string(PbStr(rv.schemaname));
  ref.table_name = std::string(relname);

  if (rv.alias != nullptr) {
    if (!allow_alias) {
      return Unsupported("table alias in this statement");
    }
    if (!PbNodes(rv.alias->colnames, rv.alias->n_colnames).empty()) {
      return Unsupported("column alias list on FROM table");
    }
    ref.alias = std::string(PbStr(rv.alias->aliasname));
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
          s.query ? CloneSelectStmt(*s.query) : nullptr, s.alias, s.col_aliases,
          s.is_lateral);
    }

    case ast::TableExprKind::TABLE_FUNC: {
      const auto& tf = static_cast<const ast::TableFuncExpr&>(node);
      std::vector<std::unique_ptr<ast::Expr>> cloned_args;
      cloned_args.reserve(tf.args.size());
      for (const auto& a : tf.args) {
        cloned_args.push_back(a ? CloneExpr(*a) : nullptr);
      }
      return std::make_unique<ast::TableFuncExpr>(
          tf.func_name, std::move(cloned_args), tf.alias, tf.col_aliases,
          tf.is_lateral);
    }

    case ast::TableExprKind::JSON_TABLE:
      return CloneJsonTable(static_cast<const ast::JsonTableExpr&>(node));
  }
  return nullptr;
}

ast::GroupingSetItem CloneGroupingSetItem(const ast::GroupingSetItem& item) {
  ast::GroupingSetItem out;
  out.kind = item.kind;
  out.exprs.reserve(item.exprs.size());
  for (const auto& e : item.exprs) {
    out.exprs.push_back(e ? CloneExpr(*e) : nullptr);
  }
  out.children.reserve(item.children.size());
  for (const auto& c : item.children) {
    out.children.push_back(CloneGroupingSetItem(c));
  }
  return out;
}

std::unique_ptr<ast::SelectStmt> CloneSelectStmt(const ast::SelectStmt& st) {
  auto copy = std::make_unique<ast::SelectStmt>();
  copy->with_recursive = st.with_recursive;
  copy->ctes.reserve(st.ctes.size());
  for (const auto& cte : st.ctes) {
    copy->ctes.emplace_back(cte.name, cte.col_aliases,
                            cte.query ? CloneSelectStmt(*cte.query) : nullptr,
                            cte.materialize, cte.is_recursive);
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
  copy->grouping_sets.reserve(st.grouping_sets.size());
  for (const auto& gs : st.grouping_sets) {
    copy->grouping_sets.push_back(CloneGroupingSetItem(gs));
  }
  copy->group_by_distinct = st.group_by_distinct;
  copy->having = st.having ? CloneExpr(*st.having) : nullptr;
  copy->window_clause.reserve(st.window_clause.size());
  for (const auto& w : st.window_clause) {
    copy->window_clause.push_back(CloneWindowDef(w));
  }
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
  copy->locking_clauses = st.locking_clauses;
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
      if (!e.parts.empty()) {
        return std::make_unique<ast::ColumnRefExpr>(e.parts);
      }
      return std::make_unique<ast::ColumnRefExpr>(e.column_name, e.table_name,
                                                  e.schema_name);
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
          e.arg ? CloneExpr(*e.arg) : nullptr, e.type_ref);
    }
    case ast::ExprKind::STAR: {
      const auto& e = static_cast<const ast::StarExpr&>(expr);
      if (!e.parts.empty()) {
        return std::make_unique<ast::StarExpr>(e.parts);
      }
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
          e.func_name, std::move(cloned_args), e.agg_star, e.agg_distinct,
          e.agg_filter ? CloneExpr(*e.agg_filter) : nullptr,
          e.over ? std::make_unique<ast::WindowDef>(CloneWindowDef(*e.over))
                 : nullptr,
          e.arg_names, e.is_internal_op, CloneOrderByList(e.agg_order));
    }
    case ast::ExprKind::GROUPING_FUNC: {
      const auto& e = static_cast<const ast::GroupingFuncExpr&>(expr);
      std::vector<std::unique_ptr<ast::Expr>> cloned_args;
      cloned_args.reserve(e.args.size());
      for (const auto& arg : e.args) {
        cloned_args.push_back(arg ? CloneExpr(*arg) : nullptr);
      }
      return std::make_unique<ast::GroupingFuncExpr>(std::move(cloned_args));
    }
    case ast::ExprKind::SUBQUERY: {
      const auto& e = static_cast<const ast::SubqueryExpr&>(expr);
      auto out = std::make_unique<ast::SubqueryExpr>(
          e.sub_kind, e.test_expr ? CloneExpr(*e.test_expr) : nullptr,
          e.subquery ? CloneSelectStmt(*e.subquery) : nullptr, e.compare_op);
      out->json_absent_on_null = e.json_absent_on_null;
      out->json_elem_format = e.json_elem_format;
      out->json_returning_type = e.json_returning_type;
      out->json_returning_format = e.json_returning_format;
      return out;
    }
    case ast::ExprKind::DEFAULT_VALUE:
      return std::make_unique<ast::DefaultExpr>();
    case ast::ExprKind::JSON_QUERY:
    case ast::ExprKind::JSON_OBJECT:
    case ast::ExprKind::JSON_ARRAY:
    case ast::ExprKind::JSON_PARSE:
    case ast::ExprKind::JSON_SCALAR:
    case ast::ExprKind::JSON_SERIALIZE:
    case ast::ExprKind::JSON_IS_PREDICATE:
    case ast::ExprKind::JSON_OBJECTAGG:
    case ast::ExprKind::JSON_ARRAYAGG:
      return CloneJsonExpr(expr);
  }
  return nullptr;
}

// -----------------------------------------------------------------------------
// Expression Dispatch Entry Point (`PgQuery__Node` -> `ast::Expr`)
// -----------------------------------------------------------------------------

Result<std::unique_ptr<ast::Expr>> ParseExpr(const PgQuery__Node* node) {
  if (node == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: null PostgreSQL expression node");
  }

  switch (node->node_case) {
    case PG_QUERY__NODE__NODE_A_CONST:
      if (node->a_const == nullptr)
        break;
      return ParseAConst(*node->a_const);

    case PG_QUERY__NODE__NODE_PARAM_REF:
      if (node->param_ref == nullptr)
        break;
      return ParseParamRef(*node->param_ref);

    case PG_QUERY__NODE__NODE_COLUMN_REF:
      if (node->column_ref == nullptr)
        break;
      return ParseColumnRef(*node->column_ref);

    case PG_QUERY__NODE__NODE_A_EXPR:
      if (node->a_expr == nullptr)
        break;
      return ParseAExpr(*node->a_expr);

    case PG_QUERY__NODE__NODE_BOOL_EXPR:
      if (node->bool_expr == nullptr)
        break;
      return ParseBoolExpr(*node->bool_expr);

    case PG_QUERY__NODE__NODE_NULL_TEST:
      if (node->null_test == nullptr)
        break;
      return ParseNullTest(*node->null_test);

    case PG_QUERY__NODE__NODE_TYPE_CAST:
      if (node->type_cast == nullptr)
        break;
      return ParseTypeCast(*node->type_cast);

    case PG_QUERY__NODE__NODE_CASE_EXPR:
      if (node->case_expr == nullptr)
        break;
      return ParseCaseExpr(*node->case_expr);

    case PG_QUERY__NODE__NODE_COALESCE_EXPR:
      if (node->coalesce_expr == nullptr)
        break;
      return ParseCoalesceExpr(*node->coalesce_expr);

    case PG_QUERY__NODE__NODE_NULL_IF_EXPR:
      if (node->null_if_expr == nullptr)
        break;
      return ParseNullIfExpr(*node->null_if_expr);

    case PG_QUERY__NODE__NODE_FUNC_CALL:
      if (node->func_call == nullptr)
        break;
      return ParseFuncCall(*node->func_call);

    case PG_QUERY__NODE__NODE_GROUPING_FUNC: {
      if (node->grouping_func == nullptr)
        break;
      const auto raw_args =
          PbNodes(node->grouping_func->args, node->grouping_func->n_args);
      std::vector<std::unique_ptr<ast::Expr>> args;
      args.reserve(raw_args.size());
      for (const PgQuery__Node* a_node : raw_args) {
        auto a_res = ParseExpr(a_node);
        if (!a_res.ok())
          return a_res.status();
        args.push_back(std::move(a_res.value()));
      }
      return std::make_unique<ast::GroupingFuncExpr>(std::move(args));
    }

    case PG_QUERY__NODE__NODE_SUB_LINK:
      if (node->sub_link == nullptr)
        break;
      return ParseSubLink(*node->sub_link);

    case PG_QUERY__NODE__NODE_COLLATE_CLAUSE:
      if (node->collate_clause == nullptr)
        break;
      return ParseCollateClause(*node->collate_clause);

    case PG_QUERY__NODE__NODE_SQLVALUE_FUNCTION:
      if (node->sqlvalue_function == nullptr)
        break;
      return ParseSQLValueFunction(*node->sqlvalue_function);

    case PG_QUERY__NODE__NODE_MIN_MAX_EXPR:
      if (node->min_max_expr == nullptr)
        break;
      return ParseMinMaxExpr(*node->min_max_expr);

    case PG_QUERY__NODE__NODE_A_ARRAY_EXPR:
      if (node->a_array_expr == nullptr)
        break;
      return ParseAArrayExpr(*node->a_array_expr);

    case PG_QUERY__NODE__NODE_ROW_EXPR:
      if (node->row_expr == nullptr)
        break;
      return ParseRowExpr(*node->row_expr);

    case PG_QUERY__NODE__NODE_MULTI_ASSIGN_REF:
      return Unsupported("multi-column UPDATE SET assignment");

    case PG_QUERY__NODE__NODE_A_INDIRECTION:
      if (node->a_indirection == nullptr)
        break;
      return ParseIndirection(*node->a_indirection);

    case PG_QUERY__NODE__NODE_SET_TO_DEFAULT:
      return std::make_unique<ast::DefaultExpr>();

    case PG_QUERY__NODE__NODE_JSON_FUNC_EXPR:
      if (node->json_func_expr == nullptr)
        break;
      return ParseJsonFuncExpr(*node->json_func_expr);

    case PG_QUERY__NODE__NODE_JSON_OBJECT_CONSTRUCTOR:
      if (node->json_object_constructor == nullptr)
        break;
      return ParseJsonObjectConstructor(*node->json_object_constructor);

    case PG_QUERY__NODE__NODE_JSON_ARRAY_CONSTRUCTOR:
      if (node->json_array_constructor == nullptr)
        break;
      return ParseJsonArrayConstructor(*node->json_array_constructor);

    case PG_QUERY__NODE__NODE_JSON_ARRAY_QUERY_CONSTRUCTOR:
      if (node->json_array_query_constructor == nullptr)
        break;
      return ParseJsonArrayQueryConstructor(
          *node->json_array_query_constructor);

    case PG_QUERY__NODE__NODE_JSON_PARSE_EXPR:
      if (node->json_parse_expr == nullptr)
        break;
      return ParseJsonParseExpr(*node->json_parse_expr);

    case PG_QUERY__NODE__NODE_JSON_SCALAR_EXPR:
      if (node->json_scalar_expr == nullptr)
        break;
      return ParseJsonScalarExpr(*node->json_scalar_expr);

    case PG_QUERY__NODE__NODE_JSON_SERIALIZE_EXPR:
      if (node->json_serialize_expr == nullptr)
        break;
      return ParseJsonSerializeExpr(*node->json_serialize_expr);

    case PG_QUERY__NODE__NODE_JSON_IS_PREDICATE:
      if (node->json_is_predicate == nullptr)
        break;
      return ParseJsonIsPredicate(*node->json_is_predicate);

    case PG_QUERY__NODE__NODE_JSON_OBJECT_AGG:
      if (node->json_object_agg == nullptr)
        break;
      return ParseJsonObjectAgg(*node->json_object_agg);

    case PG_QUERY__NODE__NODE_JSON_ARRAY_AGG:
      if (node->json_array_agg == nullptr)
        break;
      return ParseJsonArrayAgg(*node->json_array_agg);

    default:
      return Unsupported(
          fmt::format("expression node '{}'", PbNodeTypeName(node)));
  }

  return Status::Errorf(SqlState::INTERNAL_ERROR,
                        "Parser: null payload for expression node '{}'",
                        PbNodeTypeName(node));
}

}  // namespace rocksql::parser_detail
