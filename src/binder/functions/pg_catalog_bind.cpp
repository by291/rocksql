// =============================================================================
// binder/functions/pg_catalog_bind.cpp — PostgreSQL Metadata Function Binders
// =============================================================================

#include "binder/functions/builtin_binders.hpp"

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "binder/binder_internal.hpp"
#include "binder/bound_expr.hpp"
#include "binder/functions/function_bind_helpers.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "function/function_registry.hpp"
#include "function/scalar_function.hpp"

namespace rocksql::binder_function_detail {
namespace {

using function_detail::BindBoolArg;
using function_detail::BindIntArg;
using function_detail::BindTextArg;
using function_detail::BindUnaryOidFunc;
using function_detail::BindZeroArgTextFunc;
using function_detail::MakeScalarFunc;

// `current_schemas(include_implicit boolean)` -> `TEXT[]` (`ARRAY<TEXT>`, PG
// OID `1009`), returning the active effective search path as a native array.
Result<std::unique_ptr<BoundExpr>> BindCurrentSchemas(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 1) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function current_schemas expects 1 argument, got " +
            std::to_string(fc.args.size()));
  }

  auto arg_res = BindBoolArg(fc.func_name, *fc.args[0], ctx);
  if (!arg_res.ok()) {
    return arg_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(arg_res.value()));
  return MakeScalarFunc(self, LogicalType::Array(LogicalType{TypeId::TEXT}),
                        std::move(args));
}

Result<std::unique_ptr<BoundExpr>> BindFormatType(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 2) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function format_type expects 2 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto oid_res =
      BindIntArg(fc.func_name, *fc.args[0], ctx, LogicalType{TypeId::INT8});
  if (!oid_res.ok()) {
    return oid_res.status();
  }
  auto mod_res =
      BindIntArg(fc.func_name, *fc.args[1], ctx, LogicalType{TypeId::INT4});
  if (!mod_res.ok()) {
    return mod_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(oid_res.value()));
  args.push_back(std::move(mod_res.value()));
  return MakeScalarFunc(self, LogicalType{TypeId::TEXT}, std::move(args));
}

Result<std::unique_ptr<BoundExpr>> BindPgGetExpr(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() < 2 || fc.args.size() > 3) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function pg_get_expr expects 2 or 3 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto expr_res = BindTextArg(fc.func_name, *fc.args[0], ctx);
  if (!expr_res.ok()) {
    return expr_res.status();
  }
  auto rel_res =
      BindIntArg(fc.func_name, *fc.args[1], ctx, LogicalType{TypeId::INT8});
  if (!rel_res.ok()) {
    return rel_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(expr_res.value()));
  args.push_back(std::move(rel_res.value()));
  if (fc.args.size() == 3) {
    auto pretty_res = BindBoolArg(fc.func_name, *fc.args[2], ctx);
    if (!pretty_res.ok()) {
      return pretty_res.status();
    }
    args.push_back(std::move(pretty_res.value()));
  }

  return MakeScalarFunc(self, LogicalType{TypeId::TEXT}, std::move(args));
}

Result<std::unique_ptr<BoundExpr>> BindPgGetIndexDef(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.empty() || fc.args.size() > 3) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function pg_get_indexdef expects 1 to 3 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto oid_res =
      BindIntArg(fc.func_name, *fc.args[0], ctx, LogicalType{TypeId::INT8});
  if (!oid_res.ok()) {
    return oid_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(oid_res.value()));
  if (fc.args.size() >= 2) {
    auto col_res =
        BindIntArg(fc.func_name, *fc.args[1], ctx, LogicalType{TypeId::INT4});
    if (!col_res.ok()) {
      return col_res.status();
    }
    args.push_back(std::move(col_res.value()));
  }
  if (fc.args.size() == 3) {
    auto pretty_res = BindBoolArg(fc.func_name, *fc.args[2], ctx);
    if (!pretty_res.ok()) {
      return pretty_res.status();
    }
    args.push_back(std::move(pretty_res.value()));
  }

  return MakeScalarFunc(self, LogicalType{TypeId::TEXT}, std::move(args));
}

Result<std::unique_ptr<BoundExpr>> BindPgGetConstraintDef(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.empty() || fc.args.size() > 2) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function pg_get_constraintdef expects 1 or 2 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto oid_res =
      BindIntArg(fc.func_name, *fc.args[0], ctx, LogicalType{TypeId::INT8});
  if (!oid_res.ok()) {
    return oid_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(oid_res.value()));
  if (fc.args.size() == 2) {
    auto pretty_res = BindBoolArg(fc.func_name, *fc.args[1], ctx);
    if (!pretty_res.ok()) {
      return pretty_res.status();
    }
    args.push_back(std::move(pretty_res.value()));
  }

  return MakeScalarFunc(self, LogicalType{TypeId::TEXT}, std::move(args));
}

Result<std::unique_ptr<BoundExpr>> BindPgGetViewDef(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.empty() || fc.args.size() > 2) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function pg_get_viewdef expects 1 or 2 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto target_res = binder_detail::BindExpr(*fc.args[0], ctx);
  if (!target_res.ok()) {
    return target_res.status();
  }

  std::unique_ptr<BoundExpr> target = std::move(target_res.value());
  const TypeId tid = target->return_type.id;
  if (tid == TypeId::INT4 || tid == TypeId::INT8 || tid == TypeId::SQL_NULL) {
    target = binder_detail::EnsureCast(std::move(target),
                                       LogicalType{TypeId::INT8});
  } else if (tid != TypeId::TEXT) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function pg_get_viewdef argument 1 must be oid/regclass or text, not "
        "type " +
            target->return_type.Name());
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(target));
  if (fc.args.size() == 2) {
    auto pretty_res = BindBoolArg(fc.func_name, *fc.args[1], ctx);
    if (!pretty_res.ok()) {
      return pretty_res.status();
    }
    args.push_back(std::move(pretty_res.value()));
  }

  return MakeScalarFunc(self, LogicalType{TypeId::TEXT}, std::move(args));
}

Result<std::unique_ptr<BoundExpr>> BindZeroArgInt4Func(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& /*ctx*/, LogicalType /*expected_type*/) {
  if (!fc.args.empty()) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + "() expects 0 arguments, got " +
            std::to_string(fc.args.size()));
  }

  return MakeScalarFunc(self, LogicalType{TypeId::INT4}, {});
}

Result<std::unique_ptr<BoundExpr>> BindUnaryInt4ToBoolFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 1) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + " expects 1 argument, got " +
            std::to_string(fc.args.size()));
  }

  auto pid_res =
      BindIntArg(fc.func_name, *fc.args[0], ctx, LogicalType{TypeId::INT4});
  if (!pid_res.ok()) {
    return pid_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(pid_res.value()));
  return MakeScalarFunc(self, LogicalType{TypeId::BOOLEAN}, std::move(args));
}

Result<std::unique_ptr<BoundExpr>> BindUnaryFloat8ToTextFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 1) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + " expects 1 argument, got " +
            std::to_string(fc.args.size()));
  }

  const LogicalType target{TypeId::FLOAT8};
  auto arg_res = binder_detail::BindExpr(*fc.args[0], ctx, target);
  if (!arg_res.ok()) {
    return arg_res.status();
  }

  std::unique_ptr<BoundExpr> arg = std::move(arg_res.value());
  const bool is_str_lit = (arg->return_type.id == TypeId::TEXT &&
                           binder_detail::IsStringLiteral(*fc.args[0]));
  if (!is_str_lit && !arg->return_type.IsNumeric() &&
      arg->return_type.id != TypeId::SQL_NULL) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + " argument has incompatible type " +
            arg->return_type.Name());
  }

  arg = binder_detail::EnsureCast(std::move(arg), target);
  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(arg));
  return MakeScalarFunc(self, LogicalType{TypeId::TEXT}, std::move(args));
}

Result<std::unique_ptr<BoundExpr>> BindRocksqlDumpDiagnostics(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() > 1) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + " expects 0 or 1 argument, got " +
            std::to_string(fc.args.size()));
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  if (fc.args.size() == 1) {
    auto limit_res =
        BindIntArg(fc.func_name, *fc.args[0], ctx, LogicalType{TypeId::INT4});
    if (!limit_res.ok()) {
      return limit_res.status();
    }
    args.push_back(std::move(limit_res.value()));
  }

  return MakeScalarFunc(self, LogicalType{TypeId::TEXT}, std::move(args));
}

}  // namespace

void AttachPgCatalogBinders(FunctionRegistry& registry) {
  registry.AttachScalarBinder("current_schema", &BindZeroArgTextFunc);
  registry.AttachScalarBinder("current_schemas", &BindCurrentSchemas);
  registry.AttachScalarBinder("current_database", &BindZeroArgTextFunc);
  registry.AttachScalarBinder("version", &BindZeroArgTextFunc);
  registry.AttachScalarBinder("pg_get_userbyid",
                              &BindUnaryOidFunc<TypeId::TEXT>);
  registry.AttachScalarBinder("pg_table_is_visible",
                              &BindUnaryOidFunc<TypeId::BOOLEAN>);
  registry.AttachScalarBinder("format_type", &BindFormatType);
  registry.AttachScalarBinder("pg_get_expr", &BindPgGetExpr);
  registry.AttachScalarBinder("pg_get_constraintdef", &BindPgGetConstraintDef);
  registry.AttachScalarBinder("pg_get_viewdef", &BindPgGetViewDef);
  registry.AttachScalarBinder("pg_partition_ancestors",
                              &BindUnaryOidFunc<TypeId::INT8>);
  registry.AttachScalarBinder("pg_get_statisticsobjdef_columns",
                              &BindUnaryOidFunc<TypeId::TEXT>);
  registry.AttachScalarBinder("pg_get_indexdef", &BindPgGetIndexDef);
  registry.AttachScalarBinder("pg_relation_is_publishable",
                              &BindUnaryOidFunc<TypeId::BOOLEAN>);
  registry.AttachScalarBinder("pg_backend_pid", &BindZeroArgInt4Func);
  registry.AttachScalarBinder("pg_cancel_backend", &BindUnaryInt4ToBoolFunc);
  registry.AttachScalarBinder("pg_terminate_backend", &BindUnaryInt4ToBoolFunc);
  registry.AttachScalarBinder("pg_sleep", &BindUnaryFloat8ToTextFunc);
  registry.AttachScalarBinder("rocksql_dump_diagnostics",
                              &BindRocksqlDumpDiagnostics);
}

}  // namespace rocksql::binder_function_detail
