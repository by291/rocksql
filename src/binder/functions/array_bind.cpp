// =============================================================================
// binder/functions/array_bind.cpp — Built-In Array & Struct Function Binders
// =============================================================================

#include "binder/functions/builtin_binders.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "binder/functions/function_bind_helpers.hpp"
#include "function/function_registry.hpp"
#include "parser/ast.hpp"

namespace rocksql::binder_function_detail {
namespace {

using binder_detail::BindContext;
using binder_detail::BindExpr;
using binder_detail::EnsureCast;
using binder_detail::IsAssignmentCoercible;
using binder_detail::IsStringLiteral;
using binder_detail::PropagateParamType;
using binder_detail::ResolveCommonBranchType;
using function_detail::BindIntArg;
using function_detail::BindTextArg;
using function_detail::MakeScalarFunc;

Result<LogicalType> UnifyArrayElementType(
    std::string_view func_name, const LogicalType& arr_elem_type,
    const LogicalType& elem_type, bool elem_is_string_lit) {
  if (arr_elem_type.id == TypeId::SQL_NULL &&
      elem_type.id == TypeId::SQL_NULL) {
    return LogicalType{TypeId::TEXT};
  }
  if (arr_elem_type.id == TypeId::SQL_NULL) {
    return elem_type;
  }
  if (elem_type.id == TypeId::SQL_NULL) {
    return arr_elem_type;
  }
  if (elem_is_string_lit && elem_type.id == TypeId::TEXT &&
      arr_elem_type.id != TypeId::TEXT) {
    return arr_elem_type;
  }
  const LogicalType common = CommonSuperType(arr_elem_type, elem_type);
  if (common.id == TypeId::INVALID) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + std::string(func_name) + " cannot combine element types " +
            arr_elem_type.Name() + " and " + elem_type.Name());
  }
  return common;
}

// Binds an argument that MUST be a native `ARRAY<T>` (or untyped `SQL_NULL`).
Result<std::unique_ptr<BoundExpr>> BindNativeArrayArg(
    std::string_view func_name, const ast::Expr& ast_arg,
    const BindContext& ctx,
    LogicalType expected_type = LogicalType{TypeId::SQL_NULL}) {
  auto res = BindExpr(ast_arg, ctx, expected_type);
  if (!res.ok()) {
    return res.status();
  }
  const LogicalType& t = res.value()->return_type;
  if (t.id != TypeId::ARRAY && t.id != TypeId::SQL_NULL) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + std::string(func_name) + "(" + t.Name() +
            ") does not exist");
  }
  return res;
}

// Walks `dim - 1` nested array levels along the first non-null sub-array to
// compute the length of dimension `dim` (1-based). Returns `std::nullopt` when
Result<std::unique_ptr<BoundExpr>> BindMakeArray(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType expected_type) {
  const LogicalType elem_expected =
      (expected_type.id == TypeId::ARRAY &&
       expected_type.ArrayElemType().id != TypeId::INVALID &&
       expected_type.ArrayElemType().id != TypeId::SQL_NULL)
          ? expected_type.ArrayElemType()
          : LogicalType{TypeId::SQL_NULL};

  if (fc.args.empty()) {
    if (elem_expected.id != TypeId::SQL_NULL &&
        elem_expected.id != TypeId::INVALID) {
      return MakeScalarFunc(self, LogicalType::Array(elem_expected), {});
    }
    return Status::Error(SqlState::INDETERMINATE_DATATYPE,
                         "cannot determine type of empty array");
  }

  std::vector<std::unique_ptr<BoundExpr>> bound_args;
  bound_args.reserve(fc.args.size());
  std::vector<const ast::Expr*> ast_ptrs;
  ast_ptrs.reserve(fc.args.size());

  bool all_unresolved_params = true;
  for (const auto& ast_arg : fc.args) {
    auto b_res = BindExpr(*ast_arg, ctx, elem_expected);
    if (!b_res.ok()) {
      return b_res.status();
    }
    if (b_res.value()->return_type.id != TypeId::SQL_NULL ||
        !ContainsUnresolvedParam(*b_res.value())) {
      all_unresolved_params = false;
    }
    bound_args.push_back(std::move(b_res.value()));
    ast_ptrs.push_back(ast_arg.get());
  }

  // Bare `ARRAY[$1]` with no contextual element type cannot infer `$1` safely.
  if (all_unresolved_params && elem_expected.id == TypeId::SQL_NULL) {
    return Status::Error(SqlState::INDETERMINATE_DATATYPE,
                         "cannot determine type of array");
  }

  auto elem_res = ResolveCommonBranchType(&bound_args, ast_ptrs, "ARRAY",
                                          ctx.params, elem_expected);
  if (!elem_res.ok()) {
    return elem_res.status();
  }

  LogicalType elem_type = elem_res.value();
  if (elem_type.id == TypeId::SQL_NULL) {
    elem_type = LogicalType{TypeId::TEXT};
    for (auto& arg : bound_args) {
      arg = EnsureCast(std::move(arg), elem_type);
    }
  }

  const LogicalType arr_type = LogicalType::Array(elem_type);
  if (arr_type.NestingDepth() > LogicalType::kMaxNestingDepth) {
    return Status::Errorf(SqlState::PROGRAM_LIMIT_EXCEEDED,
                          "array nesting depth {} exceeds maximum {}",
                          arr_type.NestingDepth(),
                          LogicalType::kMaxNestingDepth);
  }

  return MakeScalarFunc(self, arr_type, std::move(bound_args));
}
Result<std::unique_ptr<BoundExpr>> BindMakeStructDirect(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType expected_type) {
  if (fc.args.empty()) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "empty ROW() / STRUCT() with 0 fields is not supported");
  }

  const bool has_struct_hint = (expected_type.id == TypeId::STRUCT);
  const auto& hint_fields =
      has_struct_hint ? expected_type.StructFields()
                      : std::vector<StructField>{};

  std::vector<std::unique_ptr<BoundExpr>> bound_args;
  bound_args.reserve(fc.args.size());
  std::vector<StructField> out_fields;
  out_fields.reserve(fc.args.size());

  bool matches_hint =
      has_struct_hint && (hint_fields.size() == fc.args.size());

  for (size_t i = 0; i < fc.args.size(); ++i) {
    const LogicalType field_hint =
        (matches_hint) ? hint_fields[i].type : LogicalType{TypeId::SQL_NULL};
    auto b_res = BindExpr(*fc.args[i], ctx, field_hint);
    if (!b_res.ok()) {
      return b_res.status();
    }
    std::unique_ptr<BoundExpr> arg = std::move(b_res.value());

    if (matches_hint) {
      if (arg->return_type == field_hint) {
        // Already exact match.
      } else if (arg->return_type.id == TypeId::SQL_NULL ||
                 (arg->return_type.id == TypeId::TEXT &&
                  IsStringLiteral(*fc.args[i])) ||
                 IsAssignmentCoercible(arg->return_type, field_hint)) {
        arg = EnsureCast(std::move(arg), field_hint);
      } else {
        // Explicit cast caller (e.g. `ROW(1.5, 'a')::pair`) will wrap the
        // anonymous struct in a `BoundCastExpr`.
        matches_hint = false;
      }
    }

    LogicalType resolved_t = arg->return_type;
    if (resolved_t.id == TypeId::SQL_NULL && !ContainsUnresolvedParam(*arg)) {
      resolved_t = LogicalType{TypeId::TEXT};
      arg = EnsureCast(std::move(arg), resolved_t);
    }

    out_fields.push_back(StructField{"f" + std::to_string(i + 1), resolved_t});
    bound_args.push_back(std::move(arg));
  }

  const ScalarFunction* make_struct_fn =
      FunctionRegistry::Instance().LookupScalar("__make_struct");
  if (make_struct_fn == nullptr) {
    make_struct_fn = &self;
  }

  LogicalType struct_type =
      matches_hint ? expected_type : LogicalType::Struct(std::move(out_fields));
  if (struct_type.NestingDepth() > LogicalType::kMaxNestingDepth) {
    return Status::Errorf(SqlState::PROGRAM_LIMIT_EXCEEDED,
                          "composite nesting depth {} exceeds maximum {}",
                          struct_type.NestingDepth(),
                          LogicalType::kMaxNestingDepth);
  }

  return MakeScalarFunc(*make_struct_fn, std::move(struct_type),
                        std::move(bound_args));
}

Result<std::unique_ptr<BoundExpr>> BindStructPack(
    const ScalarFunction& /*self*/, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType expected_type) {
  if (fc.args.empty()) {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "struct_pack requires at least 1 named argument");
  }
  if (fc.arg_names.size() != fc.args.size()) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "struct_pack requires named arguments (key := value)");
  }

  std::unordered_set<std::string> seen;
  seen.reserve(fc.args.size());
  for (const std::string& name : fc.arg_names) {
    if (name.empty()) {
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "struct_pack requires named arguments (key := value)");
    }
    if (!seen.insert(name).second) {
      return Status::Error(
          SqlState::DUPLICATE_COLUMN,
          "duplicate field name \"" + name + "\" in struct_pack");
    }
  }

  const bool has_struct_hint = (expected_type.id == TypeId::STRUCT &&
                                expected_type.StructFields().size() ==
                                    fc.args.size());

  std::vector<std::unique_ptr<BoundExpr>> bound_args;
  bound_args.reserve(fc.args.size());
  std::vector<StructField> fields;
  fields.reserve(fc.args.size());

  for (size_t i = 0; i < fc.args.size(); ++i) {
    const LogicalType hint =
        (has_struct_hint &&
         expected_type.StructFields()[i].name == fc.arg_names[i])
            ? expected_type.StructFields()[i].type
            : LogicalType{TypeId::SQL_NULL};
    auto b_res = BindExpr(*fc.args[i], ctx, hint);
    if (!b_res.ok()) {
      return b_res.status();
    }
    std::unique_ptr<BoundExpr> arg = std::move(b_res.value());
    LogicalType ft = arg->return_type;
    if (ft.id == TypeId::SQL_NULL && !ContainsUnresolvedParam(*arg)) {
      ft = LogicalType{TypeId::TEXT};
      arg = EnsureCast(std::move(arg), ft);
    }
    fields.push_back(StructField{fc.arg_names[i], ft});
    bound_args.push_back(std::move(arg));
  }

  const LogicalType struct_type = LogicalType::Struct(std::move(fields));
  if (struct_type.NestingDepth() > LogicalType::kMaxNestingDepth) {
    return Status::Errorf(SqlState::PROGRAM_LIMIT_EXCEEDED,
                          "composite nesting depth {} exceeds maximum {}",
                          struct_type.NestingDepth(),
                          LogicalType::kMaxNestingDepth);
  }

  const ScalarFunction* make_struct_fn =
      FunctionRegistry::Instance().LookupScalar("__make_struct");
  if (make_struct_fn == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "missing internal __make_struct function");
  }
  return MakeScalarFunc(*make_struct_fn, struct_type, std::move(bound_args));
}

// -----------------------------------------------------------------------------
// 3. Internal Struct Field Extraction: __struct_field_by_name / __struct_field
// -----------------------------------------------------------------------------

Result<std::unique_ptr<BoundExpr>> BindStructFieldByName(
    const ScalarFunction& /*self*/, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 2 || fc.args[1]->kind != ast::ExprKind::LITERAL) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__struct_field_by_name expects (expr, 'field')");
  }

  const auto& field_lit = static_cast<const ast::LiteralExpr&>(*fc.args[1]);
  if (field_lit.value.IsNull() || field_lit.value.Type().id != TypeId::TEXT) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__struct_field_by_name field name must be TEXT");
  }
  const std::string field_name(field_lit.value.GetText());

  auto base_res = BindExpr(*fc.args[0], ctx);
  if (!base_res.ok()) {
    return base_res.status();
  }
  std::unique_ptr<BoundExpr> base = std::move(base_res.value());
  if (base->return_type.id != TypeId::STRUCT) {
    return Status::Error(
        SqlState::WRONG_OBJECT_TYPE,
        "column notation ." + field_name + " applied to type " +
            base->return_type.Name() + ", which is not a composite type");
  }

  const auto& fields = base->return_type.StructFields();
  for (size_t i = 0; i < fields.size(); ++i) {
    if (fields[i].name == field_name) {
      return binder_detail::MakeStructFieldExpr(
          std::move(base), static_cast<uint32_t>(i), fields[i].type);
    }
  }

  return Status::Error(
      SqlState::UNDEFINED_COLUMN,
      "column \"" + field_name + "\" not found in data type " +
          base->return_type.Name());
}

Result<std::unique_ptr<BoundExpr>> BindStructFieldByIdx(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 2 || fc.args[1]->kind != ast::ExprKind::LITERAL) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__struct_field expects (struct_expr, idx)");
  }
  auto base_res = BindExpr(*fc.args[0], ctx);
  if (!base_res.ok()) {
    return base_res.status();
  }
  const auto& idx_lit = static_cast<const ast::LiteralExpr&>(*fc.args[1]);
  if (idx_lit.value.IsNull() || idx_lit.value.Type().id != TypeId::INT4) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__struct_field index must be INT4");
  }
  const int32_t idx = idx_lit.value.GetInt4();
  if (base_res.value()->return_type.id != TypeId::STRUCT || idx < 0 ||
      static_cast<size_t>(idx) >=
          base_res.value()->return_type.StructFields().size()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__struct_field index out of range");
  }
  const LogicalType field_type =
      base_res.value()->return_type.StructFields()[static_cast<size_t>(idx)]
          .type;

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(base_res.value()));
  args.push_back(std::make_unique<BoundConstantExpr>(Value::MakeInt4(idx)));
  return MakeScalarFunc(self, field_type, std::move(args));
}

// Zero-copy columnar field projection via
Result<std::unique_ptr<BoundExpr>> BindArraySubscript(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType expected_type) {
  if (fc.args.size() != 2) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__array_subscript expects 2 arguments");
  }

  auto arr_res = BindExpr(*fc.args[0], ctx);
  if (!arr_res.ok()) {
    return arr_res.status();
  }
  auto idx_res =
      BindIntArg(fc.func_name, *fc.args[1], ctx, LogicalType{TypeId::INT4});
  if (!idx_res.ok()) {
    return idx_res.status();
  }

  std::unique_ptr<BoundExpr> arr = std::move(arr_res.value());
  const LogicalType arr_type = arr->return_type;
  LogicalType elem_type{TypeId::TEXT};

  if (arr_type.id == TypeId::ARRAY) {
    elem_type = arr_type.ArrayElemType();
  } else if (arr_type.id == TypeId::TEXT || arr_type.id == TypeId::SQL_NULL) {
    // Legacy `TEXT`-encoded array / PG catalog vector (`indkey`, `oidvector`).
    arr = EnsureCast(std::move(arr), LogicalType{TypeId::TEXT});
    elem_type = (expected_type.id != TypeId::SQL_NULL &&
                 expected_type.id != TypeId::INVALID)
                    ? expected_type
                    : LogicalType{TypeId::TEXT};
  } else {
    return Status::Error(SqlState::DATATYPE_MISMATCH,
                         "cannot subscript type " + arr_type.Name() +
                             " because it is not an array");
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(arr));
  args.push_back(std::move(idx_res.value()));
  return MakeScalarFunc(self, elem_type, std::move(args));
}
Result<std::unique_ptr<BoundExpr>> BindArraySlice(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 3) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__array_slice expects 3 arguments");
  }

  auto arr_res = BindExpr(*fc.args[0], ctx);
  if (!arr_res.ok()) {
    return arr_res.status();
  }
  const LogicalType arr_type = arr_res.value()->return_type;
  if (arr_type.id != TypeId::ARRAY && arr_type.id != TypeId::SQL_NULL) {
    return Status::Error(SqlState::DATATYPE_MISMATCH,
                         "cannot subscript type " + arr_type.Name() +
                             " because it is not an array");
  }

  auto lo_res =
      BindIntArg(fc.func_name, *fc.args[1], ctx, LogicalType{TypeId::INT4});
  if (!lo_res.ok()) {
    return lo_res.status();
  }
  auto hi_res =
      BindIntArg(fc.func_name, *fc.args[2], ctx, LogicalType{TypeId::INT4});
  if (!hi_res.ok()) {
    return hi_res.status();
  }

  const LogicalType ret_type = (arr_type.id == TypeId::ARRAY)
                                   ? arr_type
                                   : LogicalType::Array(LogicalType{TypeId::TEXT});
  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(EnsureCast(std::move(arr_res.value()), ret_type));
  args.push_back(std::move(lo_res.value()));
  args.push_back(std::move(hi_res.value()));
  return MakeScalarFunc(self, ret_type, std::move(args));
}
Result<std::unique_ptr<BoundExpr>> BindArrayQuantifiedOp(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 3) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__array_op_any/all expects 3 arguments");
  }

  auto op_res = BindTextArg(fc.func_name, *fc.args[0], ctx);
  if (!op_res.ok()) {
    return op_res.status();
  }
  auto lhs_res = BindExpr(*fc.args[1], ctx);
  if (!lhs_res.ok()) {
    return lhs_res.status();
  }

  std::unique_ptr<BoundExpr> lhs = std::move(lhs_res.value());
  const LogicalType rhs_hint =
      (lhs->return_type.id != TypeId::SQL_NULL &&
       lhs->return_type.id != TypeId::INVALID)
          ? LogicalType::Array(lhs->return_type)
          : LogicalType{TypeId::SQL_NULL};

  auto rhs_res = BindExpr(*fc.args[2], ctx, rhs_hint);
  if (!rhs_res.ok()) {
    return rhs_res.status();
  }
  std::unique_ptr<BoundExpr> rhs = std::move(rhs_res.value());

  // Infer untyped `$1` on either side (`x = ANY($1)` or `$1 = ANY(arr_col)`).
  if (lhs->return_type.id == TypeId::SQL_NULL &&
      rhs->return_type.id == TypeId::ARRAY) {
    const LogicalType elem_t = rhs->return_type.ArrayElemType();
    PropagateParamType(lhs.get(), elem_t, ctx.params, /*allow_widen=*/false);
    lhs = EnsureCast(std::move(lhs), elem_t);
  } else if (rhs->return_type.id == TypeId::SQL_NULL &&
             lhs->return_type.id != TypeId::SQL_NULL) {
    const LogicalType arr_t = LogicalType::Array(lhs->return_type);
    PropagateParamType(rhs.get(), arr_t, ctx.params, /*allow_widen=*/false);
    rhs = EnsureCast(std::move(rhs), arr_t);
  }

  if (rhs->return_type.id == TypeId::ARRAY) {
    const LogicalType elem_t = rhs->return_type.ArrayElemType();
    if (lhs->return_type.id == TypeId::TEXT && IsStringLiteral(*fc.args[1]) &&
        elem_t.id != TypeId::TEXT) {
      lhs = EnsureCast(std::move(lhs), elem_t);
    } else if (lhs->return_type != elem_t &&
               lhs->return_type.id != TypeId::SQL_NULL &&
               elem_t.id != TypeId::SQL_NULL) {
      const LogicalType common = CommonSuperType(lhs->return_type, elem_t);
      if (common.id == TypeId::INVALID) {
        return Status::Error(
            SqlState::UNDEFINED_FUNCTION,
            "operator does not exist: " + lhs->return_type.Name() + " ANY(" +
                rhs->return_type.Name() + ")");
      }
      lhs = EnsureCast(std::move(lhs), common);
      rhs = EnsureCast(std::move(rhs), LogicalType::Array(common));
    }
  } else if (rhs->return_type.id == TypeId::TEXT ||
             rhs->return_type.id == TypeId::SQL_NULL) {
    // Legacy `TEXT`-encoded array fallback.
    rhs = EnsureCast(std::move(rhs), LogicalType{TypeId::TEXT});
  } else {
    return Status::Error(
        SqlState::DATATYPE_MISMATCH,
        "op ANY/ALL (array) requires array on right side, got " +
            rhs->return_type.Name());
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(op_res.value()));
  args.push_back(std::move(lhs));
  args.push_back(std::move(rhs));
  return MakeScalarFunc(self, LogicalType{TypeId::BOOLEAN}, std::move(args));
}
template <bool AllowLegacyText>
Result<std::unique_ptr<BoundExpr>> BindArrayDimFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 2) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + " expects 2 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto arr_res = BindExpr(*fc.args[0], ctx);
  if (!arr_res.ok()) {
    return arr_res.status();
  }
  const LogicalType t = arr_res.value()->return_type;
  if (t.id != TypeId::ARRAY && t.id != TypeId::SQL_NULL &&
      !(AllowLegacyText && t.id == TypeId::TEXT)) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + "(" + t.Name() + ", integer) does not exist");
  }

  auto dim_res =
      BindIntArg(fc.func_name, *fc.args[1], ctx, LogicalType{TypeId::INT4});
  if (!dim_res.ok()) {
    return dim_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(arr_res.value()));
  args.push_back(std::move(dim_res.value()));
  return MakeScalarFunc(self, LogicalType{TypeId::INT4}, std::move(args));
}
template <TypeId RetTypeId>
Result<std::unique_ptr<BoundExpr>> BindUnaryNativeArrayFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 1) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + " expects 1 argument, got " +
            std::to_string(fc.args.size()));
  }
  auto arr_res = BindNativeArrayArg(fc.func_name, *fc.args[0], ctx);
  if (!arr_res.ok()) {
    return arr_res.status();
  }
  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(arr_res.value()));
  return MakeScalarFunc(self, LogicalType{RetTypeId}, std::move(args));
}
Result<std::unique_ptr<BoundExpr>> BindArrayToString(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() < 2 || fc.args.size() > 3) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function array_to_string expects 2 or 3 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto arr_res = BindExpr(*fc.args[0], ctx);
  if (!arr_res.ok()) {
    return arr_res.status();
  }
  const LogicalType t = arr_res.value()->return_type;
  if (t.id != TypeId::ARRAY && t.id != TypeId::TEXT &&
      t.id != TypeId::SQL_NULL) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function array_to_string(" + t.Name() + ", text) does not exist");
  }

  auto delim_res = BindTextArg(fc.func_name, *fc.args[1], ctx);
  if (!delim_res.ok()) {
    return delim_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.reserve(fc.args.size());
  args.push_back(std::move(arr_res.value()));
  args.push_back(std::move(delim_res.value()));

  if (fc.args.size() == 3) {
    auto null_res = BindTextArg(fc.func_name, *fc.args[2], ctx);
    if (!null_res.ok()) {
      return null_res.status();
    }
    args.push_back(std::move(null_res.value()));
  }

  return MakeScalarFunc(self, LogicalType{TypeId::TEXT}, std::move(args));
}
Result<std::unique_ptr<BoundExpr>> BindStringToArray(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() < 2 || fc.args.size() > 3) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function string_to_array expects 2 or 3 arguments, got " +
            std::to_string(fc.args.size()));
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.reserve(fc.args.size());
  for (const auto& a : fc.args) {
    auto res = BindTextArg(fc.func_name, *a, ctx);
    if (!res.ok()) {
      return res.status();
    }
    args.push_back(std::move(res.value()));
  }

  return MakeScalarFunc(self, LogicalType::Array(LogicalType{TypeId::TEXT}),
                        std::move(args));
}
template <bool IsPrepend>
Result<std::unique_ptr<BoundExpr>> BindArrayAppendPrepend(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 2) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + " expects 2 arguments, got " +
            std::to_string(fc.args.size()));
  }

  const size_t arr_idx = IsPrepend ? 1 : 0;
  const size_t elem_idx = IsPrepend ? 0 : 1;

  auto arr_res = BindNativeArrayArg(fc.func_name, *fc.args[arr_idx], ctx);
  if (!arr_res.ok()) {
    return arr_res.status();
  }
  const LogicalType arr_elem_hint =
      (arr_res.value()->return_type.id == TypeId::ARRAY)
          ? arr_res.value()->return_type.ArrayElemType()
          : LogicalType{TypeId::SQL_NULL};
  auto elem_res = BindExpr(*fc.args[elem_idx], ctx, arr_elem_hint);
  if (!elem_res.ok()) {
    return elem_res.status();
  }

  auto unified_res = UnifyArrayElementType(
      fc.func_name, arr_elem_hint, elem_res.value()->return_type,
      IsStringLiteral(*fc.args[elem_idx]));
  if (!unified_res.ok()) {
    return unified_res.status();
  }

  const LogicalType elem_t = unified_res.value();
  const LogicalType arr_t = LogicalType::Array(elem_t);
  if (arr_res.value()->return_type.id == TypeId::SQL_NULL &&
      elem_res.value()->return_type.id != TypeId::SQL_NULL) {
    PropagateParamType(arr_res.value().get(), arr_t, ctx.params,
                       /*allow_widen=*/false);
  }
  if (elem_res.value()->return_type.id == TypeId::SQL_NULL &&
      arr_res.value()->return_type.id != TypeId::SQL_NULL) {
    PropagateParamType(elem_res.value().get(), elem_t, ctx.params,
                       /*allow_widen=*/false);
  }
  std::unique_ptr<BoundExpr> arr = EnsureCast(std::move(arr_res.value()), arr_t);
  std::unique_ptr<BoundExpr> elem =
      EnsureCast(std::move(elem_res.value()), elem_t);

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.reserve(2);
  if constexpr (IsPrepend) {
    args.push_back(std::move(elem));
    args.push_back(std::move(arr));
  } else {
    args.push_back(std::move(arr));
    args.push_back(std::move(elem));
  }
  return MakeScalarFunc(self, arr_t, std::move(args));
}
Result<std::unique_ptr<BoundExpr>> BindArrayCat(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 2) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function array_cat expects 2 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto a_res = BindNativeArrayArg(fc.func_name, *fc.args[0], ctx);
  if (!a_res.ok()) {
    return a_res.status();
  }
  const LogicalType b_hint = (a_res.value()->return_type.id == TypeId::ARRAY)
                                 ? a_res.value()->return_type
                                 : LogicalType{TypeId::SQL_NULL};
  auto b_res = BindNativeArrayArg(fc.func_name, *fc.args[1], ctx, b_hint);
  if (!b_res.ok()) {
    return b_res.status();
  }

  const LogicalType ea = (a_res.value()->return_type.id == TypeId::ARRAY)
                             ? a_res.value()->return_type.ArrayElemType()
                             : LogicalType{TypeId::SQL_NULL};
  const LogicalType eb = (b_res.value()->return_type.id == TypeId::ARRAY)
                             ? b_res.value()->return_type.ArrayElemType()
                             : LogicalType{TypeId::SQL_NULL};
  auto unified_res = UnifyArrayElementType(fc.func_name, ea, eb, false);
  if (!unified_res.ok()) {
    return unified_res.status();
  }

  const LogicalType arr_t = LogicalType::Array(unified_res.value());
  if (a_res.value()->return_type.id == TypeId::SQL_NULL &&
      b_res.value()->return_type.id != TypeId::SQL_NULL) {
    PropagateParamType(a_res.value().get(), arr_t, ctx.params,
                       /*allow_widen=*/false);
  }
  if (b_res.value()->return_type.id == TypeId::SQL_NULL &&
      a_res.value()->return_type.id != TypeId::SQL_NULL) {
    PropagateParamType(b_res.value().get(), arr_t, ctx.params,
                       /*allow_widen=*/false);
  }
  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(EnsureCast(std::move(a_res.value()), arr_t));
  args.push_back(EnsureCast(std::move(b_res.value()), arr_t));
  return MakeScalarFunc(self, arr_t, std::move(args));
}
Result<std::unique_ptr<BoundExpr>> BindArrayPosition(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() < 2 || fc.args.size() > 3) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function array_position expects 2 or 3 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto arr_res = BindNativeArrayArg(fc.func_name, *fc.args[0], ctx);
  if (!arr_res.ok()) {
    return arr_res.status();
  }
  const LogicalType arr_elem =
      (arr_res.value()->return_type.id == TypeId::ARRAY)
          ? arr_res.value()->return_type.ArrayElemType()
          : LogicalType{TypeId::SQL_NULL};
  auto elem_res = BindExpr(*fc.args[1], ctx, arr_elem);
  if (!elem_res.ok()) {
    return elem_res.status();
  }

  auto unified_res = UnifyArrayElementType(
      fc.func_name, arr_elem, elem_res.value()->return_type,
      IsStringLiteral(*fc.args[1]));
  if (!unified_res.ok()) {
    return unified_res.status();
  }

  const LogicalType elem_t = unified_res.value();
  const LogicalType arr_t = LogicalType::Array(elem_t);
  if (arr_res.value()->return_type.id == TypeId::SQL_NULL &&
      elem_res.value()->return_type.id != TypeId::SQL_NULL) {
    PropagateParamType(arr_res.value().get(), arr_t, ctx.params,
                       /*allow_widen=*/false);
  }
  if (elem_res.value()->return_type.id == TypeId::SQL_NULL &&
      arr_res.value()->return_type.id != TypeId::SQL_NULL) {
    PropagateParamType(elem_res.value().get(), elem_t, ctx.params,
                       /*allow_widen=*/false);
  }
  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(EnsureCast(std::move(arr_res.value()), arr_t));
  args.push_back(EnsureCast(std::move(elem_res.value()), elem_t));

  if (fc.args.size() == 3) {
    auto start_res =
        BindIntArg(fc.func_name, *fc.args[2], ctx, LogicalType{TypeId::INT4});
    if (!start_res.ok()) {
      return start_res.status();
    }
    args.push_back(std::move(start_res.value()));
  }

  return MakeScalarFunc(self, LogicalType{TypeId::INT4}, std::move(args));
}
Result<std::unique_ptr<BoundExpr>> BindArrayPositions(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 2) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function array_positions expects 2 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto arr_res = BindNativeArrayArg(fc.func_name, *fc.args[0], ctx);
  if (!arr_res.ok()) {
    return arr_res.status();
  }
  const LogicalType arr_elem =
      (arr_res.value()->return_type.id == TypeId::ARRAY)
          ? arr_res.value()->return_type.ArrayElemType()
          : LogicalType{TypeId::SQL_NULL};
  auto elem_res = BindExpr(*fc.args[1], ctx, arr_elem);
  if (!elem_res.ok()) {
    return elem_res.status();
  }

  auto unified_res = UnifyArrayElementType(
      fc.func_name, arr_elem, elem_res.value()->return_type,
      IsStringLiteral(*fc.args[1]));
  if (!unified_res.ok()) {
    return unified_res.status();
  }

  const LogicalType elem_t = unified_res.value();
  const LogicalType arr_t = LogicalType::Array(elem_t);
  if (arr_res.value()->return_type.id == TypeId::SQL_NULL &&
      elem_res.value()->return_type.id != TypeId::SQL_NULL) {
    PropagateParamType(arr_res.value().get(), arr_t, ctx.params,
                       /*allow_widen=*/false);
  }
  if (elem_res.value()->return_type.id == TypeId::SQL_NULL &&
      arr_res.value()->return_type.id != TypeId::SQL_NULL) {
    PropagateParamType(elem_res.value().get(), elem_t, ctx.params,
                       /*allow_widen=*/false);
  }
  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(EnsureCast(std::move(arr_res.value()), arr_t));
  args.push_back(EnsureCast(std::move(elem_res.value()), elem_t));
  return MakeScalarFunc(self, LogicalType::Array(LogicalType{TypeId::INT4}),
                        std::move(args));
}
Result<std::unique_ptr<BoundExpr>> BindArrayRemove(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 2) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function array_remove expects 2 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto arr_res = BindNativeArrayArg(fc.func_name, *fc.args[0], ctx);
  if (!arr_res.ok()) {
    return arr_res.status();
  }
  const LogicalType arr_elem =
      (arr_res.value()->return_type.id == TypeId::ARRAY)
          ? arr_res.value()->return_type.ArrayElemType()
          : LogicalType{TypeId::SQL_NULL};
  auto elem_res = BindExpr(*fc.args[1], ctx, arr_elem);
  if (!elem_res.ok()) {
    return elem_res.status();
  }

  auto unified_res = UnifyArrayElementType(
      fc.func_name, arr_elem, elem_res.value()->return_type,
      IsStringLiteral(*fc.args[1]));
  if (!unified_res.ok()) {
    return unified_res.status();
  }

  const LogicalType elem_t = unified_res.value();
  const LogicalType arr_t = LogicalType::Array(elem_t);
  if (arr_res.value()->return_type.id == TypeId::SQL_NULL &&
      elem_res.value()->return_type.id != TypeId::SQL_NULL) {
    PropagateParamType(arr_res.value().get(), arr_t, ctx.params,
                       /*allow_widen=*/false);
  }
  if (elem_res.value()->return_type.id == TypeId::SQL_NULL &&
      arr_res.value()->return_type.id != TypeId::SQL_NULL) {
    PropagateParamType(elem_res.value().get(), elem_t, ctx.params,
                       /*allow_widen=*/false);
  }
  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(EnsureCast(std::move(arr_res.value()), arr_t));
  args.push_back(EnsureCast(std::move(elem_res.value()), elem_t));
  return MakeScalarFunc(self, arr_t, std::move(args));
}
Result<std::unique_ptr<BoundExpr>> BindArrayReplace(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 3) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function array_replace expects 3 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto arr_res = BindNativeArrayArg(fc.func_name, *fc.args[0], ctx);
  if (!arr_res.ok()) {
    return arr_res.status();
  }
  const LogicalType arr_elem =
      (arr_res.value()->return_type.id == TypeId::ARRAY)
          ? arr_res.value()->return_type.ArrayElemType()
          : LogicalType{TypeId::SQL_NULL};
  auto from_res = BindExpr(*fc.args[1], ctx, arr_elem);
  if (!from_res.ok()) {
    return from_res.status();
  }
  auto to_res = BindExpr(*fc.args[2], ctx, arr_elem);
  if (!to_res.ok()) {
    return to_res.status();
  }

  auto u1 = UnifyArrayElementType(fc.func_name, arr_elem,
                                  from_res.value()->return_type,
                                  IsStringLiteral(*fc.args[1]));
  if (!u1.ok()) {
    return u1.status();
  }
  auto u2 = UnifyArrayElementType(fc.func_name, u1.value(),
                                  to_res.value()->return_type,
                                  IsStringLiteral(*fc.args[2]));
  if (!u2.ok()) {
    return u2.status();
  }

  const LogicalType elem_t = u2.value();
  const LogicalType arr_t = LogicalType::Array(elem_t);
  const bool has_concrete =
      (arr_res.value()->return_type.id != TypeId::SQL_NULL) ||
      (from_res.value()->return_type.id != TypeId::SQL_NULL) ||
      (to_res.value()->return_type.id != TypeId::SQL_NULL);
  if (has_concrete) {
    if (arr_res.value()->return_type.id == TypeId::SQL_NULL) {
      PropagateParamType(arr_res.value().get(), arr_t, ctx.params,
                         /*allow_widen=*/false);
    }
    if (from_res.value()->return_type.id == TypeId::SQL_NULL) {
      PropagateParamType(from_res.value().get(), elem_t, ctx.params,
                         /*allow_widen=*/false);
    }
    if (to_res.value()->return_type.id == TypeId::SQL_NULL) {
      PropagateParamType(to_res.value().get(), elem_t, ctx.params,
                         /*allow_widen=*/false);
    }
  }
  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(EnsureCast(std::move(arr_res.value()), arr_t));
  args.push_back(EnsureCast(std::move(from_res.value()), elem_t));
  args.push_back(EnsureCast(std::move(to_res.value()), elem_t));
  return MakeScalarFunc(self, arr_t, std::move(args));
}
Result<std::unique_ptr<BoundExpr>> BindArrayFill(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType expected_type) {
  if (fc.args.size() != 2) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function array_fill expects 2 arguments, got " +
            std::to_string(fc.args.size()));
  }

  const LogicalType elem_hint =
      (expected_type.id == TypeId::ARRAY) ? expected_type.ArrayElemType()
                                          : LogicalType{TypeId::SQL_NULL};
  auto elem_res = BindExpr(*fc.args[0], ctx, elem_hint);
  if (!elem_res.ok()) {
    return elem_res.status();
  }
  const LogicalType int_arr_t = LogicalType::Array(LogicalType{TypeId::INT4});
  auto dims_res = BindNativeArrayArg(fc.func_name, *fc.args[1], ctx, int_arr_t);
  if (!dims_res.ok()) {
    return dims_res.status();
  }

  if (dims_res.value()->return_type.id == TypeId::ARRAY) {
    const TypeId dt = dims_res.value()->return_type.ArrayElemType().id;
    if (dt != TypeId::INT4 && dt != TypeId::INT8 && dt != TypeId::SQL_NULL) {
      return Status::Error(
          SqlState::UNDEFINED_FUNCTION,
          "array_fill second argument must be integer[]");
    }
  }

  LogicalType elem_t = elem_res.value()->return_type;
  if (elem_t.id == TypeId::SQL_NULL) {
    elem_t = (elem_hint.id != TypeId::SQL_NULL &&
              elem_hint.id != TypeId::INVALID)
                 ? elem_hint
                 : LogicalType{TypeId::TEXT};
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(EnsureCast(std::move(elem_res.value()), elem_t));
  args.push_back(EnsureCast(std::move(dims_res.value()), int_arr_t));
  return MakeScalarFunc(self, LogicalType::Array(elem_t), std::move(args));
}
Result<std::unique_ptr<BoundExpr>> BindTrimArray(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 2) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function trim_array expects 2 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto arr_res = BindNativeArrayArg(fc.func_name, *fc.args[0], ctx);
  if (!arr_res.ok()) {
    return arr_res.status();
  }
  auto n_res =
      BindIntArg(fc.func_name, *fc.args[1], ctx, LogicalType{TypeId::INT4});
  if (!n_res.ok()) {
    return n_res.status();
  }

  const LogicalType ret_t =
      (arr_res.value()->return_type.id == TypeId::ARRAY)
          ? arr_res.value()->return_type
          : LogicalType::Array(LogicalType{TypeId::TEXT});

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(EnsureCast(std::move(arr_res.value()), ret_t));
  args.push_back(std::move(n_res.value()));
  return MakeScalarFunc(self, ret_t, std::move(args));
}
Result<std::unique_ptr<BoundExpr>> BindArraySetPredicate(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 2) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + " expects 2 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto a_res = BindNativeArrayArg(fc.func_name, *fc.args[0], ctx);
  if (!a_res.ok()) {
    return a_res.status();
  }
  const LogicalType b_hint = (a_res.value()->return_type.id == TypeId::ARRAY)
                                 ? a_res.value()->return_type
                                 : LogicalType{TypeId::SQL_NULL};
  auto b_res = BindNativeArrayArg(fc.func_name, *fc.args[1], ctx, b_hint);
  if (!b_res.ok()) {
    return b_res.status();
  }

  const LogicalType ea = (a_res.value()->return_type.id == TypeId::ARRAY)
                             ? a_res.value()->return_type.ArrayElemType()
                             : LogicalType{TypeId::SQL_NULL};
  const LogicalType eb = (b_res.value()->return_type.id == TypeId::ARRAY)
                             ? b_res.value()->return_type.ArrayElemType()
                             : LogicalType{TypeId::SQL_NULL};
  auto unified_res = UnifyArrayElementType(fc.func_name, ea, eb, false);
  if (!unified_res.ok()) {
    return unified_res.status();
  }

  const LogicalType arr_t = LogicalType::Array(unified_res.value());
  if (a_res.value()->return_type.id == TypeId::SQL_NULL &&
      b_res.value()->return_type.id != TypeId::SQL_NULL) {
    PropagateParamType(a_res.value().get(), arr_t, ctx.params,
                       /*allow_widen=*/false);
  }
  if (b_res.value()->return_type.id == TypeId::SQL_NULL &&
      a_res.value()->return_type.id != TypeId::SQL_NULL) {
    PropagateParamType(b_res.value().get(), arr_t, ctx.params,
                       /*allow_widen=*/false);
  }
  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(EnsureCast(std::move(a_res.value()), arr_t));
  args.push_back(EnsureCast(std::move(b_res.value()), arr_t));
  return MakeScalarFunc(self, LogicalType{TypeId::BOOLEAN}, std::move(args));
}

}  // namespace

void AttachArrayBinders(FunctionRegistry& registry) {
  registry.AttachScalarBinder("__make_array", &BindMakeArray);
  registry.AttachScalarBinder("__row_expr", &BindMakeStructDirect);
  registry.AttachScalarBinder("__make_struct", &BindMakeStructDirect);
  registry.AttachScalarBinder("__struct_field_by_name", &BindStructFieldByName);
  registry.AttachScalarBinder("__struct_field", &BindStructFieldByIdx);
  registry.AttachScalarBinder("__array_subscript", &BindArraySubscript);
  registry.AttachScalarBinder("__array_slice", &BindArraySlice);
  registry.AttachScalarBinder("__array_op_any", &BindArrayQuantifiedOp);
  registry.AttachScalarBinder("__array_op_all", &BindArrayQuantifiedOp);

  registry.AttachScalarBinder("struct_pack", &BindStructPack);
  registry.AttachScalarBinder("array_length", &BindArrayDimFunc<false>);
  registry.AttachScalarBinder("array_upper", &BindArrayDimFunc<true>);
  registry.AttachScalarBinder("array_lower", &BindArrayDimFunc<false>);
  registry.AttachScalarBinder("cardinality",
                              &BindUnaryNativeArrayFunc<TypeId::INT4>);
  registry.AttachScalarBinder("array_ndims",
                              &BindUnaryNativeArrayFunc<TypeId::INT4>);
  registry.AttachScalarBinder("array_dims",
                              &BindUnaryNativeArrayFunc<TypeId::TEXT>);
  registry.AttachScalarBinder("array_to_string", &BindArrayToString);
  registry.AttachScalarBinder("string_to_array", &BindStringToArray);
  registry.AttachScalarBinder("array_append", &BindArrayAppendPrepend<false>);
  registry.AttachScalarBinder("array_prepend", &BindArrayAppendPrepend<true>);
  registry.AttachScalarBinder("array_cat", &BindArrayCat);
  registry.AttachScalarBinder("array_position", &BindArrayPosition);
  registry.AttachScalarBinder("array_positions", &BindArrayPositions);
  registry.AttachScalarBinder("array_remove", &BindArrayRemove);
  registry.AttachScalarBinder("array_replace", &BindArrayReplace);
  registry.AttachScalarBinder("array_fill", &BindArrayFill);
  registry.AttachScalarBinder("trim_array", &BindTrimArray);
  registry.AttachScalarBinder("array_contains", &BindArraySetPredicate);
  registry.AttachScalarBinder("array_contained_by", &BindArraySetPredicate);
  registry.AttachScalarBinder("array_overlap", &BindArraySetPredicate);
}

}  // namespace rocksql::binder_function_detail
