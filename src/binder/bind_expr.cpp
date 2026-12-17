// =============================================================================
// binder/bind_expr.cpp — Scalar Expression Dispatch, Coercion & Column Binding
// =============================================================================
//
// Implements recursive dispatch (`BindExpr`), column/struct resolution, star
// expansion, casts (`BindTypeCastExpr`), `CASE`/`COALESCE`, subqueries
// (`BindSubqueryExpr`), and cross-module PostgreSQL type coercion helpers
// (`EnsureCast`, `PropagateParamType`, `BindComparisonPair`,
// `ResolveCommonBranchType`, `CoerceForAssignment`, `BindBooleanPredicate`).
//
// Unary/binary/boolean operator binding lives in `src/binder/bind_expr_ops.cpp`;
// function calls live in `src/binder/bind_functions.cpp`.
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
#include "common/base/sql_ident.hpp"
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
                                       const CatalogView& catalog) {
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

  if (!catalog) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "relation \"" + std::string(raw) + "\" does not exist");
  }

  std::string schema;
  std::string rel;
  if (!ParseQualifiedIdentifier(trimmed, &schema, &rel)) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "relation \"" + std::string(raw) + "\" does not exist");
  }

  // Built-in `pg_catalog` virtual relations (e.g. `'pg_catalog.pg_class'::regclass`
  // used by `psql \d+` on sequences when joining `pg_depend`).
  if (schema.empty() || schema == Catalog::kPgCatalogSchema) {
    if (rel == "pg_class") {
      return kPgClassRelOid;
    }
    if (schema == Catalog::kPgCatalogSchema &&
        LookupVirtualCatalogTable(rel) != nullptr) {
      // Deterministic system-catalog OID below user OID range (`< 16384`).
      uint32_t h = 2166136261u;
      for (unsigned char ch : rel) {
        h ^= ch;
        h *= 16777619u;
      }
      return static_cast<int64_t>(1000u + (h % 14000u));
    }
  }

  // Resolve tables, views, sequences, secondary indexes, and explicit PK
  // names honoring `catalog`'s explicit `search_path` when `schema` is empty.
  if (auto rel_res = catalog.ResolveRelation(schema, rel); rel_res.ok()) {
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

  if (auto idx = catalog.ResolveIndex(schema, rel); idx.ok()) {
    return PgIndexOid(idx.value().index_id);
  }

  // Match explicit primary-key constraint/index names across `schema` (or in
  // `search_path` priority order when `schema` is empty).
  std::vector<std::string> pk_schemas;
  if (!schema.empty()) {
    pk_schemas.push_back(schema);
  } else {
    pk_schemas = catalog.ResolveEffectiveSearchPath(
        /*prepend_implicit_pg_catalog=*/false);
  }
  const auto all_tables = catalog.ListTables();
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

Result<std::unique_ptr<BoundExpr>> BindTypeCastExpr(const ast::TypeCastExpr& tc,
                                                    const BindContext& ctx) {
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
    if (!ctx.catalog) {
      return Status::Errorf(SqlState::UNDEFINED_OBJECT,
                            "type \"{}\" does not exist",
                            tc.type_ref.type_name);
    }
    auto resolved = Binder::ResolveTypeRef(tc.type_ref, ctx.catalog);
    if (!resolved.ok()) {
      return resolved.status();
    }
    target_type = std::move(resolved).value();
  }

  const bool is_composite_ctor =
      (tc.arg->kind == ast::ExprKind::FUNC_CALL &&
       static_cast<const ast::FuncCallExpr&>(*tc.arg).is_internal_op &&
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
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "cannot cast type " +
                             bound_arg.value()->return_type.Name() + " to " +
                             target_type.Name());
  }
  if (bound_arg.value()->return_type == target_type) {
    return std::move(bound_arg.value());
  }
  return std::make_unique<BoundCastExpr>(std::move(bound_arg.value()),
                                         target_type);
}

Result<std::unique_ptr<BoundExpr>> BindCaseExpr(
    const ast::CaseExpr& cs, const BindContext& ctx,
    const LogicalType& expected_type) {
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
      auto cmp_res = BindComparisonPair(BinaryOp::EQ, "=", simple_arg->Clone(),
                                        std::move(val_res.value()),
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
  const LogicalType& common = common_res.value();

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
    const LogicalType& expected_type) {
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
  if (!ctx.catalog || sub_ast.subquery == nullptr) {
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

  auto sub_res = BindSelectNode(
      *sub_ast.subquery, ctx.catalog, ctx.params, sub_cte_scope_ptr, &ctx,
      /*fallback_col_types=*/{}, ctx.view_expand_state);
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
        static_cast<const ast::FuncCallExpr&>(*sub_ast.test_expr)
            .is_internal_op &&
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

  if (sub_ast.sub_kind == ast::SubqueryKind::JSON_ARRAY) {
    auto ret_res = ResolveJsonConstructorReturningType(
        sub_ast.json_returning_type, LogicalType{TypeId::JSONB},
        /*allow_jsonb=*/true, "JSON_ARRAY(SELECT ...)", ctx);
    if (!ret_res.ok()) {
      return ret_res.status();
    }

    const LogicalType& elem_type = bound_sub->select_list[0].expr->return_type;
    if (sub_ast.json_elem_format == JsonFormatKind::JSON &&
        elem_type.id != TypeId::TEXT && elem_type.id != TypeId::BYTEA &&
        elem_type.id != TypeId::JSONB && elem_type.id != TypeId::SQL_NULL) {
      return Status::Errorf(
          SqlState::DATATYPE_MISMATCH,
          "cannot use type {} with FORMAT JSON in JSON_ARRAY(SELECT ...)",
          elem_type.Name());
    }

    auto out = std::make_unique<BoundSubqueryExpr>(
        SubqueryKind::JSON_ARRAY, std::move(ret_res).value(), nullptr,
        std::move(bound_sub), std::move(outer_bindings), is_correlated);
    out->json_absent_on_null = sub_ast.json_absent_on_null;
    out->json_elem_format = sub_ast.json_elem_format;
    return out;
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

  if (common.id != TypeId::SQL_NULL) {
    const bool is_eq_op = (cmp_op == BinaryOp::EQ || cmp_op == BinaryOp::NEQ);
    if ((is_eq_op && !common.IsHashable()) ||
        (!is_eq_op && !common.IsOrderable())) {
      return Status::Error(
          SqlState::UNDEFINED_FUNCTION,
          "operator does not exist: " + bound_test->return_type.Name() + " " +
              std::string(op_symbol(cmp_op)) + " " +
              inner_expr->return_type.Name());
    }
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
      /*id=*/0, cmp_op);
}

}  // namespace

Result<std::unique_ptr<BoundExpr>> BindParamExpr(
    const ast::ParamExpr& param, const BindContext& ctx,
    const LogicalType& expected_type) {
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

bool IsExplicitCastSupported(const LogicalType& src,
                             const LogicalType& dst) noexcept {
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
    return dst.id == TypeId::JSONB ||
           (dst.id == TypeId::VECTOR && src.ArrayElemType().IsNumeric());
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

    case TypeId::VECTOR:
      return dst.id == TypeId::VECTOR ||
             (dst.id == TypeId::ARRAY && dst.ArrayElemType().IsNumeric());

    case TypeId::ARRAY:
      return dst.id == TypeId::VECTOR && src.ArrayElemType().IsNumeric();

    case TypeId::BYTEA:
      return dst.id == TypeId::GEOMETRY;

    case TypeId::GEOMETRY:
      return dst.id == TypeId::BYTEA;

    case TypeId::INTERVAL:
    case TypeId::UUID:
    case TypeId::JSONPATH:
    case TypeId::TEXT:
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
                                      const LogicalType& target_type) {
  if (expr->return_type == target_type || target_type.id == TypeId::SQL_NULL) {
    return expr;
  }
  return std::make_unique<BoundCastExpr>(std::move(expr), target_type);
}

void PropagateParamType(BoundExpr* expr, const LogicalType& target,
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
    if (!step.ok())
      return step.status();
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
        return Status::Error(SqlState::AMBIGUOUS_COLUMN,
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
    if (!col_ref.schema_name.empty())
      parts.push_back(col_ref.schema_name);
    if (!col_ref.table_name.empty())
      parts.push_back(col_ref.table_name);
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

Result<bool> TryExpandStarTarget(const ast::TargetEntry& target,
                                 const BindContext& ctx, bool allow_no_tables,
                                 std::vector<BoundSelectItem>* out_items,
                                 std::vector<bool>* out_explicit_aliases) {
  auto expand_struct_expr = [&](std::unique_ptr<BoundExpr> base) -> Status {
    if (base->return_type.id != TypeId::STRUCT) {
      return Status::Errorf(
          SqlState::DATATYPE_MISMATCH,
          "column notation .*(...) applied to type {}, which is not a "
          "composite type",
          base->return_type.Name());
    }
    const auto fields = base->return_type.StructFields();
    const uint32_t field_count = static_cast<uint32_t>(fields.size());
    auto emit_field = [&](uint32_t idx,
                          std::unique_ptr<BoundExpr> arg) -> Status {
      auto field_expr =
          MakeStructFieldExpr(std::move(arg), idx, fields[idx].type);
      if (!field_expr.ok()) {
        return field_expr.status();
      }
      out_items->push_back(BoundSelectItem{
          fields[idx].name,
          std::move(field_expr.value()),
      });
      if (out_explicit_aliases != nullptr) {
        out_explicit_aliases->push_back(false);
      }
      return Status::Ok();
    };
    for (uint32_t i = 0; i + 1 < field_count; ++i) {
      if (Status st = emit_field(i, base->Clone()); !st.ok()) {
        return st;
      }
    }
    if (field_count > 0) {
      if (Status st = emit_field(field_count - 1, std::move(base)); !st.ok()) {
        return st;
      }
    }
    return Status::Ok();
  };

  if (target.expr->kind == ast::ExprKind::FUNC_CALL) {
    const auto& fc = static_cast<const ast::FuncCallExpr&>(*target.expr);
    if (fc.is_internal_op && fc.func_name == "__struct_star") {
      if (fc.args.size() != 1 || fc.args[0] == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Binder: malformed __struct_star target");
      }
      auto base_res = BindExpr(*fc.args[0], ctx);
      if (!base_res.ok())
        return base_res.status();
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
    if (!star.schema_name.empty())
      parts.push_back(star.schema_name);
    if (!star.table_name.empty())
      parts.push_back(star.table_name);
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
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "operator does not exist: " + lhs->return_type.Name() +
                             " " + std::string(op_symbol) + " " +
                             rhs->return_type.Name());
  }

  if (common.id != TypeId::SQL_NULL) {
    const bool is_eq_op = (bound_op == BinaryOp::EQ ||
                           bound_op == BinaryOp::NEQ ||
                           bound_op == BinaryOp::IS_DISTINCT_FROM ||
                           bound_op == BinaryOp::IS_NOT_DISTINCT_FROM);
    if ((is_eq_op && !common.IsHashable()) ||
        (!is_eq_op && !common.IsOrderable())) {
      return Status::Error(
          SqlState::UNDEFINED_FUNCTION,
          "operator does not exist: " + lhs->return_type.Name() + " " +
              std::string(op_symbol) + " " + rhs->return_type.Name());
    }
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
    const LogicalType& fallback_expected) {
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
        return Status::Error(SqlState::UNDEFINED_FUNCTION,
                             std::string(construct_name) + " types " +
                                 common.Name() + " and " + t.Name() +
                                 " cannot be matched");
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
    const LogicalType& target_type) {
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
  return Status::Error(err_state, "column is of type " + target_type.Name() +
                                      " but expression is of type " +
                                      src_type.Name());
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
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "argument of " + std::string(clause_name) +
                             " must be type BOOLEAN, not type " +
                             pred->return_type.Name());
  }
  if (tid == TypeId::SQL_NULL) {
    pred = EnsureCast(std::move(pred), LogicalType{TypeId::BOOLEAN});
  }
  return pred;
}

Result<std::unique_ptr<BoundExpr>> BindExpr(const ast::Expr& expr,
                                            const BindContext& ctx,
                                            const LogicalType& expected_type) {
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
      return BindBinaryOpExpr(static_cast<const ast::BinaryOpExpr&>(expr), ctx);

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
      return BindTypeCastExpr(static_cast<const ast::TypeCastExpr&>(expr), ctx);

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
      return BindSubqueryExpr(static_cast<const ast::SubqueryExpr&>(expr), ctx);

    case ast::ExprKind::JSON_IS_PREDICATE:
      return BindJsonIsPredicate(
          static_cast<const ast::JsonIsPredicateExpr&>(expr), ctx,
          expected_type);

    case ast::ExprKind::JSON_OBJECT:
      return BindJsonObjectExpr(static_cast<const ast::JsonObjectExpr&>(expr),
                                ctx, expected_type);

    case ast::ExprKind::JSON_ARRAY:
      return BindJsonArrayExpr(static_cast<const ast::JsonArrayExpr&>(expr),
                               ctx, expected_type);

    case ast::ExprKind::JSON_PARSE:
      return BindJsonParseExpr(static_cast<const ast::JsonParseExpr&>(expr),
                               ctx, expected_type);

    case ast::ExprKind::JSON_SCALAR:
      return BindJsonScalarExpr(static_cast<const ast::JsonScalarExpr&>(expr),
                                ctx, expected_type);

    case ast::ExprKind::JSON_SERIALIZE:
      return BindJsonSerializeExpr(
          static_cast<const ast::JsonSerializeExpr&>(expr), ctx, expected_type);

    case ast::ExprKind::JSON_QUERY:
      return BindJsonQueryExpr(static_cast<const ast::JsonQueryExpr&>(expr),
                               ctx, expected_type);

    case ast::ExprKind::JSON_OBJECTAGG:
      return BindJsonObjectAggExpr(
          static_cast<const ast::JsonObjectAggExpr&>(expr), ctx, expected_type);

    case ast::ExprKind::JSON_ARRAYAGG:
      return BindJsonArrayAggExpr(
          static_cast<const ast::JsonArrayAggExpr&>(expr), ctx, expected_type);
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "Binder: unknown ast::ExprKind");
}

}  // namespace rocksql::binder_detail
