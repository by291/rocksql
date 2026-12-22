// =============================================================================
// binder/bind_expr_ops.cpp — Unary, Binary, Boolean & Row Operator Binding
// =============================================================================
//
// Implements PostgreSQL-compatible operator binding for scalar expressions:
//   - Operator metadata & numeric precision/scale helpers
//   - Unary `+` / `-` (`BindUnaryOpExpr`)
//   - Text, JSONB, temporal (`DATE`/`TIMESTAMP`/`TIMESTAMPTZ`/`INTERVAL`),
//     numeric (`INT4`/`INT8`/`NUMERIC`/`FLOAT8`), and syntactic row-value
//     comparison binary operators (`BindBinaryOpExpr`)
//   - Boolean connectives `AND` / `OR` / `NOT` (`BindBoolOpExpr`)
// =============================================================================

#include "binder/binder_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "function/function_registry.hpp"

namespace rocksql::binder_detail {
namespace {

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
    case ast::BinaryOp::JSON_PATH_EXISTS:
      return BinaryOp::JSON_PATH_EXISTS;
    case ast::BinaryOp::JSON_PATH_MATCH:
      return BinaryOp::JSON_PATH_MATCH;
    case ast::BinaryOp::OVERLAPS:
    case ast::BinaryOp::VEC_L2_DIST:
    case ast::BinaryOp::VEC_COSINE_DIST:
    case ast::BinaryOp::VEC_NEG_IP:
    case ast::BinaryOp::TEXT_BM25_MATCH:
      // Lowered directly into canonical `BoundScalarFuncExpr` calls.
      return BinaryOp::EQ;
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
    case ast::BinaryOp::JSON_PATH_EXISTS:
    case ast::BinaryOp::JSON_PATH_MATCH:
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
    case ast::BinaryOp::JSON_PATH_EXISTS:
    case ast::BinaryOp::JSON_PATH_MATCH:
    case ast::BinaryOp::OVERLAPS:
    case ast::BinaryOp::VEC_L2_DIST:
    case ast::BinaryOp::VEC_COSINE_DIST:
    case ast::BinaryOp::VEC_NEG_IP:
    case ast::BinaryOp::TEXT_BM25_MATCH:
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
    case ast::BinaryOp::JSON_PATH_EXISTS:
      return "@?";
    case ast::BinaryOp::JSON_PATH_MATCH:
      return "@@";
    case ast::BinaryOp::OVERLAPS:
      return "&&";
    case ast::BinaryOp::VEC_L2_DIST:
      return "<->";
    case ast::BinaryOp::VEC_COSINE_DIST:
      return "<=>";
    case ast::BinaryOp::VEC_NEG_IP:
      return "<#>";
    case ast::BinaryOp::TEXT_BM25_MATCH:
      return "@@@";
  }
  return "?";
}

// Normalizes `INT4`, `INT8`, and `NUMERIC` to explicit `(precision, scale)`
// modifiers for fixed-point `*` and `/` result type computation.
std::pair<uint8_t, uint8_t> EffectiveNumericPrecisionScale(
    const LogicalType& t) noexcept {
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

Result<std::unique_ptr<BoundExpr>> BindTextBinaryOp(
    ast::BinaryOp op, const LogicalType& result_type,
    std::unique_ptr<BoundExpr> lhs, std::unique_ptr<BoundExpr> rhs,
    ParamBindState* params) {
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
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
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
        return Status::Error(SqlState::UNDEFINED_FUNCTION,
                             "operator does not exist: JSONB " +
                                 BinaryOpSymbol(bin.op) + " " +
                                 rhs->return_type.Name());
      }
      const LogicalType res_t =
          (bin.op == ast::BinaryOp::JSON_GET) ? jsonb_t : text_t;
      return std::make_unique<BoundBinaryExpr>(TranslateBinaryOp(bin.op), res_t,
                                               std::move(lhs), std::move(rhs));
    }

    case ast::BinaryOp::JSON_CONTAINS:
    case ast::BinaryOp::JSON_CONTAINED_BY: {
      if (Status st = coerce_jsonb_side(rhs, *bin.right); !st.ok()) {
        return st;
      }
      return std::make_unique<BoundBinaryExpr>(TranslateBinaryOp(bin.op),
                                               LogicalType{TypeId::BOOLEAN},
                                               std::move(lhs), std::move(rhs));
    }

    case ast::BinaryOp::JSON_PATH_EXISTS:
    case ast::BinaryOp::JSON_PATH_MATCH: {
      const LogicalType jsonpath_t{TypeId::JSONPATH};
      if (rhs->return_type.id == TypeId::SQL_NULL) {
        PropagateParamType(rhs.get(), jsonpath_t, params,
                           /*allow_widen=*/false);
      }
      if (rhs->return_type.id == TypeId::TEXT && IsStringLiteral(*bin.right)) {
        rhs = EnsureCast(std::move(rhs), jsonpath_t);
      }
      if (rhs->return_type.id != TypeId::JSONPATH &&
          rhs->return_type.id != TypeId::SQL_NULL) {
        return Status::Error(SqlState::UNDEFINED_FUNCTION,
                             "operator does not exist: JSONB " +
                                 BinaryOpSymbol(bin.op) + " " +
                                 rhs->return_type.Name());
      }
      rhs = EnsureCast(std::move(rhs), jsonpath_t);
      return std::make_unique<BoundBinaryExpr>(TranslateBinaryOp(bin.op),
                                               LogicalType{TypeId::BOOLEAN},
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
          return Status::Error(SqlState::UNDEFINED_FUNCTION,
                               "operator does not exist: JSONB " +
                                   BinaryOpSymbol(bin.op) + " " +
                                   rhs->return_type.Name());
        }
        rhs = EnsureCast(std::move(rhs), text_arr_t);
      } else if (!takes_text_array && rhs->return_type.id == TypeId::TEXT) {
        // `JSON_EXISTS` (`?`) accepts any `TEXT` key expression (columns,
        // casts, literals, and OID-25 parameters).
      } else if (takes_text_array && rhs->return_type.id == TypeId::TEXT &&
                 IsStringLiteral(*bin.right)) {
        // Match PostgreSQL 16 unknown-literal coercion: bare string literals
        // cast to `ARRAY<TEXT>` at bind time. `BoundCastExpr` carries
        // `kExprPropMayFaultCore`, so malformed literals still raise `22P02`
        // even under `FALSE AND (...)`. Non-literal `TEXT` (columns,
        // expressions, `::text`, OID-25 `$1`) falls through to `42883`.
        rhs = EnsureCast(std::move(rhs), text_arr_t);
      } else if (rhs->return_type.id == TypeId::SQL_NULL) {
        rhs =
            EnsureCast(std::move(rhs), takes_text_array ? text_arr_t : text_t);
      } else {
        return Status::Error(SqlState::UNDEFINED_FUNCTION,
                             "operator does not exist: JSONB " +
                                 BinaryOpSymbol(bin.op) + " " +
                                 rhs->return_type.Name());
      }

      LogicalType res_t = LogicalType{TypeId::BOOLEAN};
      if (bin.op == ast::BinaryOp::JSON_PATH ||
          bin.op == ast::BinaryOp::JSON_DELETE_PATH) {
        res_t = jsonb_t;
      } else if (bin.op == ast::BinaryOp::JSON_PATH_TEXT) {
        res_t = text_t;
      }
      return std::make_unique<BoundBinaryExpr>(TranslateBinaryOp(bin.op), res_t,
                                               std::move(lhs), std::move(rhs));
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
    return std::make_unique<BoundBinaryExpr>(TranslateBinaryOp(bin.op),
                                             LogicalType{TypeId::INTERVAL},
                                             std::move(lhs), std::move(rhs));
  }

  // 2. INTERVAL * numeric, numeric * INTERVAL, INTERVAL / numeric -> INTERVAL.
  if (bin.op == ast::BinaryOp::MUL) {
    if (l_cur.id == TypeId::INTERVAL &&
        (r_cur.IsNumeric() || r_cur.id == TypeId::SQL_NULL)) {
      rhs = EnsureCast(std::move(rhs), LogicalType{TypeId::FLOAT8});
      return std::make_unique<BoundBinaryExpr>(BinaryOp::MUL,
                                               LogicalType{TypeId::INTERVAL},
                                               std::move(lhs), std::move(rhs));
    }
    if ((l_cur.IsNumeric() || l_cur.id == TypeId::SQL_NULL) &&
        r_cur.id == TypeId::INTERVAL) {
      lhs = EnsureCast(std::move(lhs), LogicalType{TypeId::FLOAT8});
      return std::make_unique<BoundBinaryExpr>(BinaryOp::MUL,
                                               LogicalType{TypeId::INTERVAL},
                                               std::move(lhs), std::move(rhs));
    }
  }
  if (bin.op == ast::BinaryOp::DIV && l_cur.id == TypeId::INTERVAL &&
      (r_cur.IsNumeric() || r_cur.id == TypeId::SQL_NULL)) {
    rhs = EnsureCast(std::move(rhs), LogicalType{TypeId::FLOAT8});
    return std::make_unique<BoundBinaryExpr>(BinaryOp::DIV,
                                             LogicalType{TypeId::INTERVAL},
                                             std::move(lhs), std::move(rhs));
  }

  // 3. Point +/- INTERVAL and INTERVAL + Point.
  if (bin.op == ast::BinaryOp::ADD) {
    if (l_cur.id == TypeId::DATE && r_cur.id == TypeId::INTERVAL) {
      lhs = EnsureCast(std::move(lhs), LogicalType{TypeId::TIMESTAMP});
      return std::make_unique<BoundBinaryExpr>(BinaryOp::ADD,
                                               LogicalType{TypeId::TIMESTAMP},
                                               std::move(lhs), std::move(rhs));
    }
    if (l_cur.id == TypeId::INTERVAL && r_cur.id == TypeId::DATE) {
      rhs = EnsureCast(std::move(rhs), LogicalType{TypeId::TIMESTAMP});
      return std::make_unique<BoundBinaryExpr>(BinaryOp::ADD,
                                               LogicalType{TypeId::TIMESTAMP},
                                               std::move(lhs), std::move(rhs));
    }
    if ((l_cur.id == TypeId::TIMESTAMP || l_cur.id == TypeId::TIMESTAMPTZ) &&
        r_cur.id == TypeId::INTERVAL) {
      return std::make_unique<BoundBinaryExpr>(BinaryOp::ADD, l_cur,
                                               std::move(lhs), std::move(rhs));
    }
    if (l_cur.id == TypeId::INTERVAL &&
        (r_cur.id == TypeId::TIMESTAMP || r_cur.id == TypeId::TIMESTAMPTZ)) {
      return std::make_unique<BoundBinaryExpr>(BinaryOp::ADD, r_cur,
                                               std::move(lhs), std::move(rhs));
    }
    // DATE + INT4/INT8 and INT4/INT8 + DATE.
    if (l_cur.id == TypeId::DATE &&
        (r_cur.id == TypeId::INT4 || r_cur.id == TypeId::INT8 ||
         r_cur.id == TypeId::SQL_NULL)) {
      rhs = EnsureCast(std::move(rhs), LogicalType{TypeId::INT4});
      return std::make_unique<BoundBinaryExpr>(BinaryOp::ADD,
                                               LogicalType{TypeId::DATE},
                                               std::move(lhs), std::move(rhs));
    }
    if ((l_cur.id == TypeId::INT4 || l_cur.id == TypeId::INT8 ||
         l_cur.id == TypeId::SQL_NULL) &&
        r_cur.id == TypeId::DATE) {
      lhs = EnsureCast(std::move(lhs), LogicalType{TypeId::INT4});
      return std::make_unique<BoundBinaryExpr>(BinaryOp::ADD,
                                               LogicalType{TypeId::DATE},
                                               std::move(lhs), std::move(rhs));
    }
  }

  if (bin.op == ast::BinaryOp::SUB) {
    // DATE - INT4/INT8 -> DATE.
    if (l_cur.id == TypeId::DATE &&
        (r_cur.id == TypeId::INT4 || r_cur.id == TypeId::INT8 ||
         r_cur.id == TypeId::SQL_NULL)) {
      rhs = EnsureCast(std::move(rhs), LogicalType{TypeId::INT4});
      return std::make_unique<BoundBinaryExpr>(BinaryOp::SUB,
                                               LogicalType{TypeId::DATE},
                                               std::move(lhs), std::move(rhs));
    }
    // DATE - DATE -> INT4.
    if ((l_cur.id == TypeId::DATE || l_cur.id == TypeId::SQL_NULL) &&
        r_cur.id == TypeId::DATE) {
      lhs = EnsureCast(std::move(lhs), LogicalType{TypeId::DATE});
      return std::make_unique<BoundBinaryExpr>(BinaryOp::SUB,
                                               LogicalType{TypeId::INT4},
                                               std::move(lhs), std::move(rhs));
    }
    // Point - INTERVAL -> TIMESTAMP / TIMESTAMPTZ.
    if (l_cur.id == TypeId::DATE && r_cur.id == TypeId::INTERVAL) {
      lhs = EnsureCast(std::move(lhs), LogicalType{TypeId::TIMESTAMP});
      return std::make_unique<BoundBinaryExpr>(BinaryOp::SUB,
                                               LogicalType{TypeId::TIMESTAMP},
                                               std::move(lhs), std::move(rhs));
    }
    if ((l_cur.id == TypeId::TIMESTAMP || l_cur.id == TypeId::TIMESTAMPTZ) &&
        r_cur.id == TypeId::INTERVAL) {
      return std::make_unique<BoundBinaryExpr>(BinaryOp::SUB, l_cur,
                                               std::move(lhs), std::move(rhs));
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

  return Status::Error(SqlState::UNDEFINED_FUNCTION,
                       "operator does not exist: " + l_cur.Name() + " " +
                           BinaryOpSymbol(bin.op) + " " + r_cur.Name());
}

// Binds arithmetic binary operators (`+`, `-`, `*`, `/`, `%`), propagating
// peer numeric types into parameters and applying fixed-point NUMERIC rules.
Result<std::unique_ptr<BoundExpr>> BindNumericBinaryOp(
    ast::BinaryOp op, std::unique_ptr<BoundExpr> lhs,
    std::unique_ptr<BoundExpr> rhs, ParamBindState* params) {
  if (lhs->return_type.id == TypeId::SQL_NULL && rhs->return_type.IsNumeric()) {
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
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "operator does not exist: " + lhs_type.Name() + " " +
                             BinaryOpSymbol(op) + " " + rhs_type.Name());
  }

  const LogicalType common = CommonSuperType(lhs_type, rhs_type);
  if (common.id == TypeId::INVALID) {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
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
                                 const LogicalType& fallback) {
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
      const uint8_t out_p = static_cast<uint8_t>(
          std::min<int>(LogicalType::kMaxNumericPrecision,
                        static_cast<int>(p1) + static_cast<int>(p2)));
      const uint8_t out_s = static_cast<uint8_t>(
          std::min<int>(LogicalType::kMaxNumericPrecision,
                        static_cast<int>(s1) + static_cast<int>(s2)));
      out_type = LogicalType::Numeric(out_p, out_s);
    } else {
      const uint8_t out_s = std::max<uint8_t>(LogicalType::kDefaultNumericScale,
                                              std::max(s1, s2));
      const int int_digits = static_cast<int>(p1 - s1) + static_cast<int>(s2);
      const uint8_t out_p = static_cast<uint8_t>(
          std::min<int>(LogicalType::kMaxNumericPrecision,
                        int_digits + static_cast<int>(out_s)));
      out_type = LogicalType::Numeric(out_p, out_s);
    }

    return std::make_unique<BoundBinaryExpr>(TranslateBinaryOp(op), out_type,
                                             std::move(lhs), std::move(rhs));
  }

  if (common.id != TypeId::SQL_NULL) {
    lhs = EnsureCast(std::move(lhs), common);
    rhs = EnsureCast(std::move(rhs), common);
  }

  return std::make_unique<BoundBinaryExpr>(TranslateBinaryOp(op), common,
                                           std::move(lhs), std::move(rhs));
}

// Returns non-null `ast::FuncCallExpr*` iff `e` is a parser-synthesized
// `__row_expr`.
const ast::FuncCallExpr* AsSyntacticRowExpr(const ast::Expr* e) noexcept {
  if (e != nullptr && e->kind == ast::ExprKind::FUNC_CALL) {
    const auto& fc = static_cast<const ast::FuncCallExpr&>(*e);
    if (fc.is_internal_op && fc.func_name == "__row_expr") {
      return &fc;
    }
  }
  return nullptr;
}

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

  auto bind_pair =
      [&](ast::BinaryOp pair_op, const ast::Expr& a,
          const ast::Expr& b) -> Result<std::unique_ptr<BoundExpr>> {
    if (const auto* ar = AsSyntacticRowExpr(&a); ar != nullptr) {
      if (const auto* br = AsSyntacticRowExpr(&b); br != nullptr) {
        return BindSyntacticRowComparison(pair_op, *ar, *br, ctx);
      }
    }
    auto bl = BindExpr(a, ctx);
    if (!bl.ok())
      return bl.status();
    auto br = BindExpr(b, ctx);
    if (!br.ok())
      return br.status();
    return BindComparisonPair(TranslateBinaryOp(pair_op),
                              BinaryOpSymbol(pair_op), std::move(bl.value()),
                              std::move(br.value()), &a, &b, ctx.params);
  };

  if (op == ast::BinaryOp::EQ || op == ast::BinaryOp::NEQ) {
    std::vector<std::unique_ptr<BoundExpr>> terms;
    terms.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      auto t = bind_pair(op, *l_row.args[i], *r_row.args[i]);
      if (!t.ok())
        return t.status();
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
  if (!acc_res.ok())
    return acc_res.status();
  std::unique_ptr<BoundExpr> acc = std::move(acc_res.value());

  for (size_t i = n - 1; i-- > 0;) {
    auto strict_cmp = bind_pair(strict_op, *l_row.args[i], *r_row.args[i]);
    if (!strict_cmp.ok())
      return strict_cmp.status();
    auto eq_cmp = bind_pair(ast::BinaryOp::EQ, *l_row.args[i], *r_row.args[i]);
    if (!eq_cmp.ok())
      return eq_cmp.status();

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

// Coerces string literals, untyped `$n` params, and `SQL_NULL` to unconstrained
// `GEOMETRY` and lowers `&&` / `<->` into `st_bbox_overlaps` or
// `st_distance`, leaving plain `TEXT` columns rejected with `42883`.
Result<std::unique_ptr<BoundExpr>> BindGeometryBinaryScalarOp(
    const ast::BinaryOpExpr& bin, std::string_view fn_name,
    LogicalType ret_type, std::unique_ptr<BoundExpr> lhs,
    std::unique_ptr<BoundExpr> rhs, ParamBindState* params) {
  const LogicalType geom_type = LogicalType::Geometry();
  const LogicalType orig_lhs_type = lhs->return_type;
  const LogicalType orig_rhs_type = rhs->return_type;

  auto coerce_geom_side = [&](std::unique_ptr<BoundExpr>& side,
                              const ast::Expr& ast_side) -> Status {
    if (side->return_type.id == TypeId::GEOMETRY) {
      return Status::Ok();
    }
    if (side->return_type.id == TypeId::SQL_NULL) {
      // Infer untyped `$n` as unconstrained `GEOMETRY` even when the peer is a
      // typmod-constrained `GEOMETRY(Subtype, SRID)` column.
      PropagateParamType(side.get(), geom_type, params,
                         /*allow_widen=*/false);
      side = EnsureCast(std::move(side), geom_type);
      return Status::Ok();
    }
    if (side->return_type.id == TypeId::TEXT && IsStringLiteral(ast_side)) {
      side = EnsureCast(std::move(side), geom_type);
      return Status::Ok();
    }
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "operator does not exist: " + orig_lhs_type.Name() +
                             " " + BinaryOpSymbol(bin.op) + " " +
                             orig_rhs_type.Name());
  };

  if (Status st = coerce_geom_side(lhs, *bin.left); !st.ok()) {
    return st;
  }
  if (Status st = coerce_geom_side(rhs, *bin.right); !st.ok()) {
    return st;
  }

  const ScalarFunction* fn = FunctionRegistry::Instance().LookupScalar(fn_name);
  if (fn == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "missing scalar function: " + std::string(fn_name));
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.reserve(2);
  args.push_back(std::move(lhs));
  args.push_back(std::move(rhs));
  return std::make_unique<BoundScalarFuncExpr>(fn, std::move(ret_type),
                                               std::move(args));
}

// Preserves `array_overlap`'s `FunctionRegistry` signature resolution (while
// also coercing bare string literals like `'{2,3}'` to the peer `ARRAY` type)
// so `ARRAY && ARRAY`, `ARRAY && NULL`, `ARRAY && '{2,3}'`, and `$n && ARRAY`
// lower identically to `array_overlap`.
Result<std::unique_ptr<BoundExpr>> BindArrayOverlapOp(
    const ast::BinaryOpExpr& bin, std::unique_ptr<BoundExpr> lhs,
    std::unique_ptr<BoundExpr> rhs, const BindContext& ctx) {
  if (lhs->return_type.id == TypeId::TEXT && IsStringLiteral(*bin.left)) {
    lhs = EnsureCast(std::move(lhs), rhs->return_type);
  } else if (rhs->return_type.id == TypeId::TEXT &&
             IsStringLiteral(*bin.right)) {
    rhs = EnsureCast(std::move(rhs), lhs->return_type);
  }

  const ScalarFunction* fn =
      FunctionRegistry::Instance().LookupScalar("array_overlap");
  if (fn == nullptr || fn->resolve == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "missing scalar function: array_overlap");
  }

  FunctionBindInput input;
  input.func_name = "array_overlap";
  input.catalog = &ctx.catalog;
  input.args.push_back(BuildBoundArgInfo(*bin.left, *lhs));
  input.args.push_back(BuildBoundArgInfo(*bin.right, *rhs));

  auto resolved = fn->resolve(*fn, input);
  if (!resolved.ok()) {
    return resolved.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.reserve(2);
  args.push_back(std::move(lhs));
  args.push_back(std::move(rhs));
  if (Status st =
          ApplyBoundArgActions(&args, resolved.value().arg_actions, ctx.params);
      !st.ok()) {
    return st;
  }

  return std::make_unique<BoundScalarFuncExpr>(fn, resolved.value().return_type,
                                               std::move(args));
}

}  // namespace

Result<std::unique_ptr<BoundExpr>> BindUnaryOpExpr(
    const ast::UnaryOpExpr& unary, const BindContext& ctx,
    const LogicalType& expected_type) {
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
    if (e == nullptr || e->kind != ast::ExprKind::FUNC_CALL) {
      return false;
    }
    const auto& fc = static_cast<const ast::FuncCallExpr&>(*e);
    return fc.is_internal_op && fc.func_name == "__array_subscript";
  };

  std::unique_ptr<BoundExpr> lhs;
  std::unique_ptr<BoundExpr> rhs;
  if (IsComparisonOp(bin.op) && is_subscript_call(bin.right.get()) &&
      !is_subscript_call(bin.left.get())) {
    auto bound_lhs = BindExpr(*bin.left, ctx);
    if (!bound_lhs.ok())
      return bound_lhs.status();
    lhs = std::move(bound_lhs.value());
    auto bound_rhs = BindExpr(*bin.right, ctx, lhs->return_type);
    if (!bound_rhs.ok())
      return bound_rhs.status();
    rhs = std::move(bound_rhs.value());
  } else if (IsComparisonOp(bin.op) && is_subscript_call(bin.left.get()) &&
             !is_subscript_call(bin.right.get())) {
    auto bound_rhs = BindExpr(*bin.right, ctx);
    if (!bound_rhs.ok())
      return bound_rhs.status();
    rhs = std::move(bound_rhs.value());
    auto bound_lhs = BindExpr(*bin.left, ctx, rhs->return_type);
    if (!bound_lhs.ok())
      return bound_lhs.status();
    lhs = std::move(bound_lhs.value());
  } else if (bin.op == ast::BinaryOp::OVERLAPS) {
    auto bound_lhs = BindExpr(*bin.left, ctx);
    if (!bound_lhs.ok())
      return bound_lhs.status();
    lhs = std::move(bound_lhs.value());

    // Mirror `array_overlap`'s `HintArrayOfArg0` pre-bind hint so
    // `ARRAY[1, 2] && ARRAY[]`, `ARRAY[1, 2] && ARRAY[$1]`, and `ARRAY && $1`
    // retain identical right-hand inference.
    const LogicalType rhs_expected = (lhs->return_type.id == TypeId::ARRAY)
                                         ? lhs->return_type
                                         : LogicalType{TypeId::SQL_NULL};
    auto bound_rhs = BindExpr(*bin.right, ctx, rhs_expected);
    if (!bound_rhs.ok())
      return bound_rhs.status();
    rhs = std::move(bound_rhs.value());
  } else {
    auto bound_lhs = BindExpr(*bin.left, ctx);
    if (!bound_lhs.ok())
      return bound_lhs.status();
    auto bound_rhs = BindExpr(*bin.right, ctx);
    if (!bound_rhs.ok())
      return bound_rhs.status();
    lhs = std::move(bound_lhs.value());
    rhs = std::move(bound_rhs.value());
  }

  if (IsComparisonOp(bin.op)) {
    return BindComparisonPair(TranslateBinaryOp(bin.op), BinaryOpSymbol(bin.op),
                              std::move(lhs), std::move(rhs), bin.left.get(),
                              bin.right.get(), ctx.params);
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
    if (common.id != TypeId::ARRAY || !common.ArrayElemType().IsHashable()) {
      return Status::Error(
          SqlState::UNDEFINED_FUNCTION,
          "operator does not exist: " + lhs->return_type.Name() + " " +
              BinaryOpSymbol(bin.op) + " " + rhs->return_type.Name());
    }
    lhs = EnsureCast(std::move(lhs), common);
    rhs = EnsureCast(std::move(rhs), common);
    return std::make_unique<BoundBinaryExpr>(TranslateBinaryOp(bin.op),
                                             LogicalType{TypeId::BOOLEAN},
                                             std::move(lhs), std::move(rhs));
  }

  if (IsJsonbDedicatedOp(bin.op)) {
    return BindJsonbBinaryOp(bin, std::move(lhs), std::move(rhs), ctx.params);
  }

  // Overlap operator (`&&`) dispatches cleanly by operand family:
  //   - Mixed `ARRAY` + `GEOMETRY` -> `42883`
  //   - `ARRAY` (without `GEOMETRY`) -> `array_overlap`
  //   - `GEOMETRY` (without `ARRAY`) -> `st_bbox_overlaps` (`explain_name="&&"`)
  //   - All other type combinations -> `42883`
  if (bin.op == ast::BinaryOp::OVERLAPS) {
    const TypeId lt = lhs->return_type.id;
    const TypeId rt = rhs->return_type.id;
    if ((lt == TypeId::ARRAY && rt == TypeId::GEOMETRY) ||
        (lt == TypeId::GEOMETRY && rt == TypeId::ARRAY)) {
      return Status::Error(
          SqlState::UNDEFINED_FUNCTION,
          "operator does not exist: " + lhs->return_type.Name() + " && " +
              rhs->return_type.Name());
    }
    if (lt == TypeId::ARRAY || rt == TypeId::ARRAY) {
      return BindArrayOverlapOp(bin, std::move(lhs), std::move(rhs), ctx);
    }
    if (lt == TypeId::GEOMETRY || rt == TypeId::GEOMETRY) {
      return BindGeometryBinaryScalarOp(
          bin, "st_bbox_overlaps", LogicalType{TypeId::BOOLEAN}, std::move(lhs),
          std::move(rhs), ctx.params);
    }
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "operator does not exist: " + lhs->return_type.Name() +
                             " && " + rhs->return_type.Name());
  }

  // Spatial Euclidean distance (`<->`) dispatches to `st_distance` when either
  // operand is `GEOMETRY` and neither is `VECTOR` (`VECTOR <-> GEOMETRY`
  // falls through to the vector branch below and fails cleanly with `42883`).
  if (bin.op == ast::BinaryOp::VEC_L2_DIST &&
      (lhs->return_type.id == TypeId::GEOMETRY ||
       rhs->return_type.id == TypeId::GEOMETRY) &&
      lhs->return_type.id != TypeId::VECTOR &&
      rhs->return_type.id != TypeId::VECTOR) {
    return BindGeometryBinaryScalarOp(
        bin, "st_distance", LogicalType{TypeId::FLOAT8}, std::move(lhs),
        std::move(rhs), ctx.params);
  }

  // Vector distance operators (`<->`, `<=>`, `<#>`) lower directly into
  // canonical `BoundScalarFuncExpr` calls (`l2_distance`, `cosine_distance`,
  // `neg_inner_product`) so both operator and function syntax share identical
  // constant folding, execution, EXPLAIN, and CBO HNSW pattern matching.
  if (bin.op == ast::BinaryOp::VEC_L2_DIST ||
      bin.op == ast::BinaryOp::VEC_COSINE_DIST ||
      bin.op == ast::BinaryOp::VEC_NEG_IP) {
    LogicalType target_vec = LogicalType::Vector();
    if (lhs->return_type.id == TypeId::VECTOR &&
        lhs->return_type.vector_dim > 0) {
      target_vec = lhs->return_type;
    } else if (rhs->return_type.id == TypeId::VECTOR &&
               rhs->return_type.vector_dim > 0) {
      target_vec = rhs->return_type;
    }

    auto coerce_vec_side = [&](std::unique_ptr<BoundExpr>& side,
                               const ast::Expr& ast_side) -> Status {
      if (side->return_type.id == TypeId::SQL_NULL) {
        PropagateParamType(side.get(), target_vec, ctx.params,
                           /*allow_widen=*/false);
      }
      if (side->return_type.id == TypeId::TEXT && IsStringLiteral(ast_side)) {
        side = EnsureCast(std::move(side), target_vec);
      }
      if (side->return_type.id != TypeId::VECTOR &&
          side->return_type.id != TypeId::SQL_NULL) {
        return Status::Error(
            SqlState::UNDEFINED_FUNCTION,
            "operator does not exist: " + lhs->return_type.Name() + " " +
                BinaryOpSymbol(bin.op) + " " + rhs->return_type.Name());
      }
      if (side->return_type.id == TypeId::SQL_NULL) {
        side = EnsureCast(std::move(side), target_vec);
      }
      return Status::Ok();
    };

    if (Status st = coerce_vec_side(lhs, *bin.left); !st.ok()) {
      return st;
    }
    if (Status st = coerce_vec_side(rhs, *bin.right); !st.ok()) {
      return st;
    }
    if (lhs->return_type.vector_dim > 0 && rhs->return_type.vector_dim > 0 &&
        lhs->return_type.vector_dim != rhs->return_type.vector_dim) {
      return Status::Errorf(
          SqlState::DATA_EXCEPTION, "different vector dimensions {} and {}",
          lhs->return_type.vector_dim, rhs->return_type.vector_dim);
    }

    const std::string_view fn_name =
        (bin.op == ast::BinaryOp::VEC_L2_DIST)
            ? std::string_view("l2_distance")
            : ((bin.op == ast::BinaryOp::VEC_COSINE_DIST)
                   ? std::string_view("cosine_distance")
                   : std::string_view("neg_inner_product"));
    const ScalarFunction* fn =
        FunctionRegistry::Instance().LookupScalar(fn_name);
    if (fn == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "missing scalar function: " + std::string(fn_name));
    }

    std::vector<std::unique_ptr<BoundExpr>> args;
    args.reserve(2);
    args.push_back(std::move(lhs));
    args.push_back(std::move(rhs));
    return std::make_unique<BoundScalarFuncExpr>(
        fn, LogicalType{TypeId::FLOAT8}, std::move(args));
  }

  // Full-text BM25 match operator (`col @@@ 'query'`) lowers directly into
  // `bm25_match(col, query)` with `$n` parameter type propagation (`TEXT`) so
  // both operator and function syntax share identical CBO matching and
  // tokenizer plan invariance.
  if (bin.op == ast::BinaryOp::TEXT_BM25_MATCH) {
    const LogicalType text_type{TypeId::TEXT};
    if (lhs->return_type.id == TypeId::SQL_NULL) {
      PropagateParamType(lhs.get(), text_type, ctx.params,
                         /*allow_widen=*/false);
    }
    if (rhs->return_type.id == TypeId::SQL_NULL) {
      PropagateParamType(rhs.get(), text_type, ctx.params,
                         /*allow_widen=*/false);
    }
    const bool lhs_ok = (lhs->return_type.id == TypeId::TEXT ||
                         lhs->return_type.id == TypeId::SQL_NULL);
    const bool rhs_ok = (rhs->return_type.id == TypeId::TEXT ||
                         rhs->return_type.id == TypeId::SQL_NULL);
    if (!lhs_ok || !rhs_ok) {
      return Status::Error(
          SqlState::UNDEFINED_FUNCTION,
          "operator does not exist: " + lhs->return_type.Name() + " @@@ " +
              rhs->return_type.Name());
    }
    lhs = EnsureCast(std::move(lhs), text_type);
    rhs = EnsureCast(std::move(rhs), text_type);

    const ScalarFunction* fn =
        FunctionRegistry::Instance().LookupScalar("bm25_match");
    if (fn == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "missing scalar function: bm25_match");
    }
    std::vector<std::unique_ptr<BoundExpr>> args;
    args.reserve(2);
    args.push_back(std::move(lhs));
    args.push_back(std::move(rhs));
    return std::make_unique<BoundScalarFuncExpr>(
        fn, LogicalType{TypeId::BOOLEAN}, std::move(args));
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
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "missing scalar function: " + std::string(fn_name));
        }
        std::vector<std::unique_ptr<BoundExpr>> args;
        args.reserve(2);
        args.push_back(std::move(a0));
        args.push_back(std::move(a1));
        return std::make_unique<BoundScalarFuncExpr>(fn, std::move(ret_t),
                                                     std::move(args));
      };

      if (lt == TypeId::ARRAY && rt == TypeId::SQL_NULL) {
        const LogicalType arr_type = lhs->return_type;
        if (bin.right->kind == ast::ExprKind::PARAM) {
          PropagateParamType(rhs.get(), arr_type, ctx.params, false);
          rhs = EnsureCast(std::move(rhs), arr_type);
          return make_arr_call("array_cat", arr_type, std::move(lhs),
                               std::move(rhs));
        }
        const LogicalType& elem_t = arr_type.ArrayElemType();
        rhs = EnsureCast(std::move(rhs), elem_t);
        return make_arr_call("array_append", arr_type, std::move(lhs),
                             std::move(rhs));
      }
      if (lt == TypeId::SQL_NULL && rt == TypeId::ARRAY) {
        const LogicalType arr_type = rhs->return_type;
        if (bin.left->kind == ast::ExprKind::PARAM) {
          PropagateParamType(lhs.get(), arr_type, ctx.params, false);
          lhs = EnsureCast(std::move(lhs), arr_type);
          return make_arr_call("array_cat", arr_type, std::move(lhs),
                               std::move(rhs));
        }
        const LogicalType& elem_t = arr_type.ArrayElemType();
        lhs = EnsureCast(std::move(lhs), elem_t);
        return make_arr_call("array_prepend", arr_type, std::move(lhs),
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
        return Status::Error(
            SqlState::UNDEFINED_FUNCTION,
            "operator does not exist: " + lhs->return_type.Name() + " || " +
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
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "operator does not exist: " + lhs->return_type.Name() + " || " +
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
      const LogicalType common_elem = CommonSuperType(lhs->return_type, elem_t);
      if (common_elem.id == TypeId::INVALID) {
        return Status::Error(
            SqlState::UNDEFINED_FUNCTION,
            "operator does not exist: " + lhs->return_type.Name() + " || " +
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
        return Status::Error(
            SqlState::UNDEFINED_FUNCTION,
            "operator does not exist: " + lhs->return_type.Name() + " || " +
                rhs->return_type.Name());
      }
      lhs = EnsureCast(std::move(lhs), jsonb_t);
      rhs = EnsureCast(std::move(rhs), jsonb_t);
      return std::make_unique<BoundBinaryExpr>(BinaryOp::CONCAT, jsonb_t,
                                               std::move(lhs), std::move(rhs));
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
        return Status::Error(
            SqlState::UNDEFINED_FUNCTION,
            "operator does not exist: " + lhs->return_type.Name() + " || " +
                rhs->return_type.Name());
      }
      lhs = EnsureCast(std::move(lhs), bytea_t);
      rhs = EnsureCast(std::move(rhs), bytea_t);
      return std::make_unique<BoundBinaryExpr>(BinaryOp::CONCAT, bytea_t,
                                               std::move(lhs), std::move(rhs));
    }

    return BindTextBinaryOp(bin.op, LogicalType{TypeId::TEXT}, std::move(lhs),
                            std::move(rhs), ctx.params);
  }

  if (bin.op == ast::BinaryOp::SUB && lhs->return_type.id == TypeId::JSONB) {
    // `jsonb - text` (remove key / matching array strings), `jsonb - int4`
    // (remove array element at index), and `jsonb - text[]` (remove all listed
    // keys or matching array strings).
    if (rhs->return_type.id == TypeId::SQL_NULL) {
      PropagateParamType(rhs.get(), LogicalType{TypeId::TEXT}, ctx.params,
                         false);
      rhs = EnsureCast(std::move(rhs), LogicalType{TypeId::TEXT});
    } else if (rhs->return_type.id == TypeId::INT8) {
      rhs = EnsureCast(std::move(rhs), LogicalType{TypeId::INT4});
    } else if (rhs->return_type.id == TypeId::ARRAY &&
               rhs->return_type.ArrayElemType().id == TypeId::SQL_NULL) {
      rhs = EnsureCast(std::move(rhs),
                       LogicalType::Array(LogicalType{TypeId::TEXT}));
    } else if (rhs->return_type.id != TypeId::TEXT &&
               rhs->return_type.id != TypeId::INT4 &&
               !(rhs->return_type.id == TypeId::ARRAY &&
                 rhs->return_type.ArrayElemType().id == TypeId::TEXT)) {
      return Status::Error(
          SqlState::UNDEFINED_FUNCTION,
          "operator does not exist: JSONB - " + rhs->return_type.Name());
    }
    return std::make_unique<BoundBinaryExpr>(BinaryOp::SUB,
                                             LogicalType{TypeId::JSONB},
                                             std::move(lhs), std::move(rhs));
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

  // Element-wise vector arithmetic (`vector + vector`, `vector - vector`,
  // `vector * vector`).
  if ((lhs->return_type.id == TypeId::VECTOR ||
       rhs->return_type.id == TypeId::VECTOR) &&
      (bin.op == ast::BinaryOp::ADD || bin.op == ast::BinaryOp::SUB ||
       bin.op == ast::BinaryOp::MUL)) {
    LogicalType target_vec = LogicalType::Vector();
    if (lhs->return_type.id == TypeId::VECTOR &&
        lhs->return_type.vector_dim > 0) {
      target_vec = lhs->return_type;
    } else if (rhs->return_type.id == TypeId::VECTOR &&
               rhs->return_type.vector_dim > 0) {
      target_vec = rhs->return_type;
    }

    if (lhs->return_type.id == TypeId::SQL_NULL) {
      PropagateParamType(lhs.get(), target_vec, ctx.params, false);
    }
    if (rhs->return_type.id == TypeId::SQL_NULL) {
      PropagateParamType(rhs.get(), target_vec, ctx.params, false);
    }
    if (lhs->return_type.id == TypeId::TEXT && IsStringLiteral(*bin.left)) {
      lhs = EnsureCast(std::move(lhs), target_vec);
    }
    if (rhs->return_type.id == TypeId::TEXT && IsStringLiteral(*bin.right)) {
      rhs = EnsureCast(std::move(rhs), target_vec);
    }
    if ((lhs->return_type.id != TypeId::VECTOR &&
         lhs->return_type.id != TypeId::SQL_NULL) ||
        (rhs->return_type.id != TypeId::VECTOR &&
         rhs->return_type.id != TypeId::SQL_NULL)) {
      return Status::Error(
          SqlState::UNDEFINED_FUNCTION,
          "operator does not exist: " + lhs->return_type.Name() + " " +
              BinaryOpSymbol(bin.op) + " " + rhs->return_type.Name());
    }
    if (lhs->return_type.vector_dim > 0 && rhs->return_type.vector_dim > 0 &&
        lhs->return_type.vector_dim != rhs->return_type.vector_dim) {
      return Status::Errorf(
          SqlState::DATA_EXCEPTION, "different vector dimensions {} and {}",
          lhs->return_type.vector_dim, rhs->return_type.vector_dim);
    }
    lhs = EnsureCast(std::move(lhs), target_vec);
    rhs = EnsureCast(std::move(rhs), target_vec);
    return std::make_unique<BoundBinaryExpr>(
        TranslateBinaryOp(bin.op), target_vec, std::move(lhs), std::move(rhs));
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
      return Status::Error(SqlState::UNDEFINED_FUNCTION,
                           "argument of " + op_name +
                               " must be type BOOLEAN, not type " +
                               arg->return_type.Name());
    }
    if (tid == TypeId::SQL_NULL) {
      arg = EnsureCast(std::move(arg), LogicalType{TypeId::BOOLEAN});
    }
    bound_args.push_back(std::move(arg));
  }

  return std::make_unique<BoundBoolExpr>(bound_op, std::move(bound_args));
}

}  // namespace rocksql::binder_detail
