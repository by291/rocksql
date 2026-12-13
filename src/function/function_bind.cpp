// =============================================================================
// function/function_bind.cpp — Shared AST-Free Function Resolution Helpers
// =============================================================================

#include "function/function_bind.hpp"

#include <string>

namespace rocksql::function_detail {

// -----------------------------------------------------------------------------
// Pre-Bind Argument Hint Helpers
// -----------------------------------------------------------------------------

LogicalType HintAllText(size_t /*arg_idx*/, size_t /*total_args*/,
                        const std::vector<BoundArgInfo>& /*bound_so_far*/,
                        const LogicalType& /*expected_type*/) noexcept {
  return LogicalType{TypeId::TEXT};
}

LogicalType HintAllInt4(size_t /*arg_idx*/, size_t /*total_args*/,
                        const std::vector<BoundArgInfo>& /*bound_so_far*/,
                        const LogicalType& /*expected_type*/) noexcept {
  return LogicalType{TypeId::INT4};
}

LogicalType HintAllInt8(size_t /*arg_idx*/, size_t /*total_args*/,
                        const std::vector<BoundArgInfo>& /*bound_so_far*/,
                        const LogicalType& /*expected_type*/) noexcept {
  return LogicalType{TypeId::INT8};
}

LogicalType HintAllFloat8(size_t /*arg_idx*/, size_t /*total_args*/,
                          const std::vector<BoundArgInfo>& /*bound_so_far*/,
                          const LogicalType& /*expected_type*/) noexcept {
  return LogicalType{TypeId::FLOAT8};
}

LogicalType HintAllBool(size_t /*arg_idx*/, size_t /*total_args*/,
                        const std::vector<BoundArgInfo>& /*bound_so_far*/,
                        const LogicalType& /*expected_type*/) noexcept {
  return LogicalType{TypeId::BOOLEAN};
}

LogicalType HintJsonbArg0(size_t arg_idx, size_t /*total_args*/,
                          const std::vector<BoundArgInfo>& /*bound_so_far*/,
                          const LogicalType& /*expected_type*/) noexcept {
  return (arg_idx == 0) ? LogicalType{TypeId::JSONB}
                        : LogicalType{TypeId::INVALID};
}

// -----------------------------------------------------------------------------
// Per-Argument Validation & Coercion Helpers
// -----------------------------------------------------------------------------

Result<BoundArgAction> CheckTextArg(std::string_view func_name,
                                    const BoundArgInfo& arg) {
  if (arg.type.id != TypeId::TEXT && arg.type.id != TypeId::SQL_NULL) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {}({}) does not exist", func_name,
                          arg.type.Name());
  }

  return BoundArgAction::Cast(LogicalType{TypeId::TEXT});
}

Result<BoundArgAction> CheckIntArg(std::string_view func_name,
                                   const BoundArgInfo& arg,
                                   const LogicalType& target) {
  if (arg.type.id == TypeId::TEXT && arg.is_string_literal) {
    return BoundArgAction::Cast(target);
  }

  if (arg.type.id != TypeId::INT4 && arg.type.id != TypeId::INT8 &&
      arg.type.id != TypeId::SQL_NULL) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {}({}) does not exist", func_name,
                          arg.type.Name());
  }

  return BoundArgAction::Cast(target);
}

Result<BoundArgAction> CheckBoolArg(std::string_view func_name,
                                    const BoundArgInfo& arg) {
  const LogicalType target{TypeId::BOOLEAN};
  if (arg.type.id == TypeId::TEXT && arg.is_string_literal) {
    return BoundArgAction::Cast(target);
  }

  if (arg.type.id != TypeId::BOOLEAN && arg.type.id != TypeId::SQL_NULL) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {}({}) does not exist", func_name,
                          arg.type.Name());
  }

  return BoundArgAction::Cast(target);
}

Result<BoundArgAction> CheckFloat8Arg(std::string_view func_name,
                                      const BoundArgInfo& arg) {
  const LogicalType target{TypeId::FLOAT8};
  if (arg.type.IsNumeric() || arg.type.id == TypeId::SQL_NULL ||
      (arg.type.id == TypeId::TEXT && arg.is_string_literal)) {
    return BoundArgAction::Cast(target);
  }

  return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                        "function {}({}) does not exist", func_name,
                        arg.type.Name());
}

Result<LogicalType> ResolveCommonType(std::span<const BoundArgInfo> args,
                                      std::string_view construct_name,
                                      const LogicalType& fallback_expected) {
  LogicalType common{TypeId::SQL_NULL};
  bool saw_string_literal = false;

  for (const BoundArgInfo& arg : args) {
    if (arg.type.id == TypeId::SQL_NULL) {
      continue;
    }

    if (arg.is_string_literal) {
      saw_string_literal = true;
      continue;
    }

    if (common.id == TypeId::SQL_NULL) {
      common = arg.type;
    } else {
      const LogicalType merged = CommonSuperType(common, arg.type);
      if (merged.id == TypeId::INVALID) {
        return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                              "{} types {} and {} cannot be matched",
                              construct_name, common.Name(), arg.type.Name());
      }
      common = merged;
    }
  }

  const bool has_fallback = (fallback_expected.id != TypeId::SQL_NULL &&
                             fallback_expected.id != TypeId::INVALID);
  if (common.id == TypeId::SQL_NULL && saw_string_literal && has_fallback) {
    common = fallback_expected;
  } else if (common.id == TypeId::SQL_NULL && saw_string_literal) {
    common = LogicalType{TypeId::TEXT};
  }

  if (common.id == TypeId::SQL_NULL && has_fallback) {
    common = std::move(fallback_expected);
  }

  return common;
}

// -----------------------------------------------------------------------------
// Whole-Function Resolution Helpers
// -----------------------------------------------------------------------------

Result<FunctionBindResult> ResolveZeroArgText(const ScalarFunction& /*self*/,
                                              const FunctionBindInput& input) {
  if (!input.args.empty()) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {}() expects 0 arguments, got {}",
                          input.func_name, input.args.size());
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::TEXT},
  };
}

}  // namespace rocksql::function_detail
