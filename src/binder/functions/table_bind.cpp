// =============================================================================
// binder/functions/table_bind.cpp — Built-In Table-Valued Function Binders
// =============================================================================

#include "binder/functions/builtin_binders.hpp"

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "binder/binder_internal.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "function/function_registry.hpp"
#include "function/table_function.hpp"
#include "parser/ast.hpp"

namespace rocksql::binder_function_detail {
namespace {

using binder_detail::BindContext;
using binder_detail::BindExpr;
using binder_detail::EnsureCast;

// -----------------------------------------------------------------------------
// 1. generate_series(start, stop[, step])
// -----------------------------------------------------------------------------

Result<TableFuncBindResult> BindGenerateSeries(const TableFunction& self,
                                               const ast::TableFuncExpr& tf,
                                               const BindContext& ctx) {
  if (tf.args.size() < self.min_args || tf.args.size() > self.max_args) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function generate_series expects 2 or 3 arguments, got " +
            std::to_string(tf.args.size()));
  }

  std::vector<std::unique_ptr<BoundExpr>> bound_args;
  bound_args.reserve(tf.args.size());
  bool any_int8 = false;

  for (const auto& a : tf.args) {
    auto arg_res = BindExpr(*a, ctx, LogicalType{TypeId::INT4});
    if (!arg_res.ok()) {
      return arg_res.status();
    }

    const LogicalType t = arg_res.value()->return_type;
    if (t.id == TypeId::INT8) {
      any_int8 = true;
    } else if (t.id != TypeId::INT4 && t.id != TypeId::SQL_NULL) {
      return Status::Error(
          SqlState::UNDEFINED_FUNCTION,
          "function generate_series expects integer arguments, got " +
              t.Name());
    }
    bound_args.push_back(std::move(arg_res.value()));
  }

  const LogicalType col_type =
      any_int8 ? LogicalType{TypeId::INT8} : LogicalType{TypeId::INT4};
  for (auto& ba : bound_args) {
    ba = EnsureCast(std::move(ba), col_type);
  }

  TableFuncBindResult res;
  res.bound_args = std::move(bound_args);
  res.columns.push_back(TableFuncColumn{std::string(self.name), col_type});
  return res;
}

// -----------------------------------------------------------------------------
// 2. unnest(array_expr) -> 1 column (unnest: elem_type)
// -----------------------------------------------------------------------------

Result<TableFuncBindResult> BindUnnest(const TableFunction& self,
                                       const ast::TableFuncExpr& tf,
                                       const BindContext& ctx) {
  if (tf.args.size() > 1) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "multi-argument unnest is not supported");
  }
  if (tf.args.empty()) {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "function unnest() does not exist");
  }

  auto arg_res = BindExpr(*tf.args[0], ctx);
  if (!arg_res.ok()) {
    return arg_res.status();
  }

  std::unique_ptr<BoundExpr> arg = std::move(arg_res.value());
  const LogicalType& arg_t = arg->return_type;
  if (arg_t.id != TypeId::ARRAY && arg_t.id != TypeId::SQL_NULL) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function unnest(" + arg_t.Name() + ") does not exist");
  }

  const LogicalType elem_t = (arg_t.id == TypeId::ARRAY)
                                 ? arg_t.ArrayElemType()
                                 : LogicalType{TypeId::TEXT};
  if (arg_t.id == TypeId::SQL_NULL) {
    arg = EnsureCast(std::move(arg), LogicalType::Array(elem_t));
  }

  TableFuncBindResult res;
  res.bound_args.push_back(std::move(arg));
  res.columns.push_back(TableFuncColumn{std::string(self.name), elem_t});
  return res;
}

}  // namespace

void AttachTableBinders(FunctionRegistry& registry) {
  registry.AttachTableBinder("generate_series", &BindGenerateSeries);
  registry.AttachTableBinder("unnest", &BindUnnest);
}

}  // namespace rocksql::binder_function_detail
