// =============================================================================
// binder/expr_immutability.cpp — Immutability & Column-Dependency Validator
// =============================================================================

#include "binder/expr_immutability.hpp"

#include <algorithm>
#include <string_view>

#include "binder/bound_expr_visitor.hpp"
#include "catalog/catalog.hpp"
#include "common/types/jsonpath.hpp"

namespace rocksql {
namespace {

// Returns the context-specific non-immutable error message matching PostgreSQL.
std::string_view NonImmutableMessage(ExprConstraintContext ctx) noexcept {
  switch (ctx) {
    case ExprConstraintContext::GENERATED_STORED:
      return "generation expression is not immutable";
    case ExprConstraintContext::INDEX_KEY_EXPR:
      return "functions in index expression must be marked IMMUTABLE";
    case ExprConstraintContext::INDEX_PREDICATE:
      return "functions in index predicate must be marked IMMUTABLE";
  }
  return "expression is not immutable";
}

// Returns true iff casting `from -> to` depends on the session `TimeZone` GUC
// (matching PostgreSQL's `STABLE` cast classification for `TIMESTAMPTZ`).
bool IsTimezoneDependentCast(TypeId from, TypeId to) noexcept {
  if (from == to) {
    return false;
  }

  auto is_tz_sensitive_peer = [](TypeId t) noexcept {
    return t == TypeId::TEXT || t == TypeId::TIMESTAMP || t == TypeId::DATE ||
           t == TypeId::JSONB;
  };

  if (from == TypeId::TIMESTAMPTZ && is_tz_sensitive_peer(to)) {
    return true;
  }
  if (to == TypeId::TIMESTAMPTZ && is_tz_sensitive_peer(from)) {
    return true;
  }
  return false;
}

// Returns true when `t` is `TIMESTAMPTZ` or recursively contains `TIMESTAMPTZ`
// inside an `ARRAY` or `STRUCT` (JSON serialization of such values depends on
// the session `TimeZone` GUC and is therefore `STABLE`, not `IMMUTABLE`).
bool TypeContainsTimestamptz(const LogicalType& t) noexcept {
  if (t.id == TypeId::TIMESTAMPTZ) {
    return true;
  }
  if (t.id == TypeId::ARRAY && t.ArrayElemType().id != TypeId::INVALID) {
    return TypeContainsTimestamptz(t.ArrayElemType());
  }
  if (t.id == TypeId::STRUCT) {
    const auto* info = t.GetStructInfo();
    if (info != nullptr) {
      for (const auto& field : info->fields) {
        if (TypeContainsTimestamptz(field.type)) {
          return true;
        }
      }
    }
  }
  return false;
}

Status ValidateRec(const BoundExpr& expr, const TableCatalogEntry& table,
                   ExprConstraintContext ctx,
                   std::vector<uint32_t>* out_ref_col_ids) {
  switch (expr.kind) {
    case BoundExprKind::CONSTANT:
      return Status::Ok();

    case BoundExprKind::PARAM:
      return Status::Error(
          SqlState::INVALID_OBJECT_DEFINITION,
          "query parameters are not allowed in table or index expressions");

    case BoundExprKind::OUTER_COLUMN_REF:
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "outer column references are not allowed in table or index "
          "expressions");

    case BoundExprKind::SUBQUERY:
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "cannot use subquery in generated column or index expression");

    case BoundExprKind::AGGREGATE:
    case BoundExprKind::GROUPING_FUNC:
    case BoundExprKind::GAPFILL_FUNC:
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "aggregate functions are not allowed in generated column or index "
          "expressions");

    case BoundExprKind::WINDOW:
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "window functions are not allowed in generated column or index "
          "expressions");

    case BoundExprKind::COLUMN_REF: {
      const auto& col_ref = static_cast<const BoundColumnRefExpr&>(expr);
      const uint32_t col_idx =
          (col_ref.col_idx != BoundColumnRefExpr::kInvalidSlot)
              ? col_ref.col_idx
              : col_ref.binding.column_index;
      if (col_idx >= table.columns.size()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "expression references out-of-range column index");
      }

      const ColumnDef& col = table.columns[col_idx];
      if (table.has_hidden_rowid &&
          col.name == Catalog::kHiddenRowIdColumnName) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "cannot reference internal _rowid column in generated column or "
            "index expression");
      }

      if (ctx == ExprConstraintContext::GENERATED_STORED && col.IsGenerated()) {
        return Status::Error(SqlState::INVALID_OBJECT_DEFINITION,
                             "cannot use generated column \"" + col.name +
                                 "\" in column generation expression");
      }

      out_ref_col_ids->push_back(col.col_id);
      return Status::Ok();
    }

    case BoundExprKind::CAST: {
      const auto& cast = static_cast<const BoundCastExpr&>(expr);
      if (cast.arg != nullptr &&
          IsTimezoneDependentCast(cast.arg->return_type.id,
                                  cast.return_type.id)) {
        return Status::Error(SqlState::INVALID_OBJECT_DEFINITION,
                             std::string(NonImmutableMessage(ctx)));
      }
      break;
    }

    case BoundExprKind::SCALAR_FUNC: {
      const auto& fn = static_cast<const BoundScalarFuncExpr&>(expr);
      if (fn.func == nullptr ||
          fn.func->volatility != FunctionVolatility::IMMUTABLE) {
        return Status::Error(SqlState::INVALID_OBJECT_DEFINITION,
                             std::string(NonImmutableMessage(ctx)));
      }
      if (fn.func->name == "__sql_json_object" ||
          fn.func->name == "__sql_json_array" ||
          fn.func->name == "__sql_json_scalar") {
        for (const auto& arg : fn.args) {
          if (arg != nullptr && TypeContainsTimestamptz(arg->return_type)) {
            return Status::Error(SqlState::INVALID_OBJECT_DEFINITION,
                                 std::string(NonImmutableMessage(ctx)));
          }
        }
      }
      break;
    }

    case BoundExprKind::JSON_EXPR: {
      const auto& je = static_cast<const BoundJsonExpr&>(expr);
      if (TypeContainsTimestamptz(je.return_type)) {
        return Status::Error(SqlState::INVALID_OBJECT_DEFINITION,
                             std::string(NonImmutableMessage(ctx)));
      }
      for (const auto& p : je.passing) {
        if (p.expr != nullptr && TypeContainsTimestamptz(p.expr->return_type)) {
          return Status::Error(SqlState::INVALID_OBJECT_DEFINITION,
                               std::string(NonImmutableMessage(ctx)));
        }
      }
      // Match PostgreSQL 17 immutability rules: require a constant JSONPATH
      // literal containing no timezone-sensitive `.datetime()` method call.
      if (je.path_expr == nullptr ||
          je.path_expr->kind != BoundExprKind::CONSTANT) {
        return Status::Error(SqlState::INVALID_OBJECT_DEFINITION,
                             std::string(NonImmutableMessage(ctx)));
      }
      const Value& path_val =
          static_cast<const BoundConstantExpr&>(*je.path_expr).value;
      if (!path_val.IsNull() && path_val.Type().id == TypeId::JSONPATH) {
        auto parsed = jsonpath::ParseJsonPath(path_val.GetJsonpath());
        if (!parsed.ok() || parsed.value()->uses_datetime()) {
          return Status::Error(SqlState::INVALID_OBJECT_DEFINITION,
                               std::string(NonImmutableMessage(ctx)));
        }
      }
      break;
    }

    case BoundExprKind::UNARY:
    case BoundExprKind::BINARY:
    case BoundExprKind::BOOL:
    case BoundExprKind::NULL_TEST:
    case BoundExprKind::CASE:
    case BoundExprKind::COALESCE:
      break;
  }

  Status child_status = Status::Ok();
  ForEachChildExpr(expr, [&](const BoundExpr& child) {
    child_status = ValidateRec(child, table, ctx, out_ref_col_ids);
    return child_status.ok();
  });
  return child_status;
}

}  // namespace

Result<ValidatedColumnExpr> ValidateImmutableTableExpr(
    const BoundExpr& expr, const TableCatalogEntry& table,
    ExprConstraintContext ctx) {
  ValidatedColumnExpr out;
  if (Status st = ValidateRec(expr, table, ctx, &out.referenced_col_ids);
      !st.ok()) {
    return st;
  }

  std::sort(out.referenced_col_ids.begin(), out.referenced_col_ids.end());
  out.referenced_col_ids.erase(
      std::unique(out.referenced_col_ids.begin(), out.referenced_col_ids.end()),
      out.referenced_col_ids.end());
  return out;
}

}  // namespace rocksql
