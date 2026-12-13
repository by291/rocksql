// =============================================================================
// binder/functions/sequence_bind.cpp — Built-In Sequence Function Binders
// =============================================================================

#include "binder/functions/builtin_binders.hpp"

#include <memory>
#include <string_view>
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
using function_detail::MakeScalarFunc;

// Binds the sequence identifier argument of `nextval`/`currval`/`setval`,
// accepting `TEXT`, `INT8` (including `'seq'::regclass`), `INT4` (widened to
// `INT8`), or untyped `SQL_NULL` (cast to `TEXT`).
Result<std::unique_ptr<BoundExpr>> BindSeqRefArg(
    std::string_view func_name, const ast::Expr& ast_arg,
    const binder_detail::BindContext& ctx) {
  auto arg_res =
      binder_detail::BindExpr(ast_arg, ctx, LogicalType{TypeId::TEXT});
  if (!arg_res.ok()) {
    return arg_res.status();
  }

  std::unique_ptr<BoundExpr> arg = std::move(arg_res.value());
  const TypeId tid = arg->return_type.id;
  if (tid == TypeId::TEXT || tid == TypeId::INT8) {
    return arg;
  }
  if (tid == TypeId::INT4) {
    return binder_detail::EnsureCast(std::move(arg), LogicalType{TypeId::INT8});
  }
  if (tid == TypeId::SQL_NULL) {
    return binder_detail::EnsureCast(std::move(arg), LogicalType{TypeId::TEXT});
  }

  return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                        "function {}({}) does not exist", func_name,
                        arg->return_type.Name());
}

Result<std::unique_ptr<BoundExpr>> BindUnarySeqFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 1) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 1 argument, got {}",
                          fc.func_name, fc.args.size());
  }

  auto seq_res = BindSeqRefArg(fc.func_name, *fc.args[0], ctx);
  if (!seq_res.ok()) {
    return seq_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(seq_res.value()));
  return MakeScalarFunc(self, LogicalType{TypeId::INT8}, std::move(args));
}

Result<std::unique_ptr<BoundExpr>> BindSetValFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() < 2 || fc.args.size() > 3) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function setval expects 2 or 3 arguments, got {}",
                          fc.args.size());
  }

  auto seq_res = BindSeqRefArg(fc.func_name, *fc.args[0], ctx);
  if (!seq_res.ok()) {
    return seq_res.status();
  }

  auto val_res =
      BindIntArg(fc.func_name, *fc.args[1], ctx, LogicalType{TypeId::INT8});
  if (!val_res.ok()) {
    return val_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.reserve(fc.args.size());
  args.push_back(std::move(seq_res.value()));
  args.push_back(std::move(val_res.value()));

  if (fc.args.size() == 3) {
    auto called_res = BindBoolArg(fc.func_name, *fc.args[2], ctx);
    if (!called_res.ok()) {
      return called_res.status();
    }
    args.push_back(std::move(called_res.value()));
  }

  return MakeScalarFunc(self, LogicalType{TypeId::INT8}, std::move(args));
}

Result<std::unique_ptr<BoundExpr>> BindLastValFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& /*ctx*/, LogicalType /*expected_type*/) {
  if (!fc.args.empty()) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function lastval() expects 0 arguments, got {}",
                          fc.args.size());
  }

  return MakeScalarFunc(self, LogicalType{TypeId::INT8}, {});
}

Result<std::unique_ptr<BoundExpr>> BindPgGetSerialSequenceFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 2) {
    return Status::Errorf(
        SqlState::UNDEFINED_FUNCTION,
        "function pg_get_serial_sequence expects 2 arguments, got {}",
        fc.args.size());
  }

  auto tbl_res = BindTextArg(fc.func_name, *fc.args[0], ctx);
  if (!tbl_res.ok()) {
    return tbl_res.status();
  }
  auto col_res = BindTextArg(fc.func_name, *fc.args[1], ctx);
  if (!col_res.ok()) {
    return col_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(tbl_res.value()));
  args.push_back(std::move(col_res.value()));
  return MakeScalarFunc(self, LogicalType{TypeId::TEXT}, std::move(args));
}

}  // namespace

void AttachSequenceBinders(FunctionRegistry& registry) {
  registry.AttachScalarBinder("nextval", &BindUnarySeqFunc);
  registry.AttachScalarBinder("currval", &BindUnarySeqFunc);
  registry.AttachScalarBinder("setval", &BindSetValFunc);
  registry.AttachScalarBinder("lastval", &BindLastValFunc);
  registry.AttachScalarBinder("pg_get_serial_sequence",
                              &BindPgGetSerialSequenceFunc);
}

}  // namespace rocksql::binder_function_detail
