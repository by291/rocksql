// =============================================================================
// function/builtins/struct.cpp — Built-In Struct & Row Functions
// =============================================================================
//
// Self-contained metadata, type resolution, and vectorized evaluators for
// composite (`STRUCT`) construction and zero-copy field projection:
//   - Internal constructors: `__row_expr`, `__make_struct`
//   - Public named constructor: `struct_pack(k := v, ...)`
//   - Internal field accessors: `__struct_field_by_name`, `__struct_field`
// =============================================================================

#include "function/builtins/builtin_registration.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/vector.hpp"
#include "function/function_bind.hpp"
#include "function/function_context.hpp"
#include "function/function_registry.hpp"

namespace rocksql::function_detail {
namespace {

constexpr size_t kUnlimitedArgs = std::numeric_limits<size_t>::max();

// Returns true iff a bound field value matches or can be implicitly coerced to
// a contextual target struct field type (PostgreSQL `ROW(...)` assignment
// coercion rules).
bool FieldMatchesStructHint(const BoundArgInfo& arg,
                            const LogicalType& hint_type) noexcept {
  return arg.type == hint_type || arg.type.id == TypeId::SQL_NULL ||
         (arg.type.id == TypeId::TEXT && arg.is_string_literal) ||
         IsAssignmentCoercible(arg.type, hint_type);
}

// -----------------------------------------------------------------------------
// 1. Pre-Bind Hints & Resolution: __row_expr / __make_struct / struct_pack
// -----------------------------------------------------------------------------

LogicalType HintMakeStruct(size_t arg_idx, size_t total_args,
                           const std::vector<BoundArgInfo>& bound_so_far,
                           const LogicalType& expected_type) noexcept {
  if (expected_type.id != TypeId::STRUCT) {
    return LogicalType{TypeId::SQL_NULL};
  }
  const auto& hint_fields = expected_type.StructFields();
  if (hint_fields.size() != total_args || arg_idx >= hint_fields.size()) {
    return LogicalType{TypeId::SQL_NULL};
  }

  // Stop hinting subsequent fields once an earlier field diverges from the
  // contextual struct shape (e.g. an explicit outer `CAST(ROW(...) AS pair)`
  // will convert the anonymous struct as a whole).
  for (size_t i = 0; i < bound_so_far.size() && i < arg_idx; ++i) {
    if (!FieldMatchesStructHint(bound_so_far[i], hint_fields[i].type)) {
      return LogicalType{TypeId::SQL_NULL};
    }
  }
  return hint_fields[arg_idx].type;
}

Result<FunctionBindResult> ResolveMakeStruct(const ScalarFunction& /*self*/,
                                             const FunctionBindInput& input) {
  if (input.args.empty()) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "empty ROW() / STRUCT() with 0 fields is not supported");
  }

  const bool has_struct_hint = (input.expected_type.id == TypeId::STRUCT);
  const auto& hint_fields = has_struct_hint ? input.expected_type.StructFields()
                                            : std::vector<StructField>{};
  bool matches_hint =
      has_struct_hint && (hint_fields.size() == input.args.size());

  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());
  std::vector<StructField> out_fields;
  out_fields.reserve(input.args.size());

  for (size_t i = 0; i < input.args.size(); ++i) {
    const BoundArgInfo& arg = input.args[i];
    LogicalType resolved_t = arg.type;
    BoundArgAction action = BoundArgAction::Keep();

    if (matches_hint) {
      const LogicalType& field_hint = hint_fields[i].type;
      if (arg.type == field_hint) {
        // Already exact match.
      } else if (FieldMatchesStructHint(arg, field_hint)) {
        action = BoundArgAction::Cast(field_hint);
        resolved_t = field_hint;
      } else {
        // Explicit cast caller (e.g. `ROW(1.5, 'a')::pair`) will wrap the
        // anonymous struct in a `BoundCastExpr`.
        matches_hint = false;
      }
    }

    if (resolved_t.id == TypeId::SQL_NULL && !arg.has_unresolved_param) {
      resolved_t = LogicalType{TypeId::TEXT};
      action = BoundArgAction::Cast(resolved_t);
    }

    out_fields.push_back(StructField{"f" + std::to_string(i + 1), resolved_t});
    actions.push_back(std::move(action));
  }

  LogicalType struct_type = matches_hint
                                ? input.expected_type
                                : LogicalType::Struct(std::move(out_fields));
  if (struct_type.NestingDepth() > LogicalType::kMaxNestingDepth) {
    return Status::Errorf(SqlState::PROGRAM_LIMIT_EXCEEDED,
                          "composite nesting depth {} exceeds maximum {}",
                          struct_type.NestingDepth(),
                          LogicalType::kMaxNestingDepth);
  }

  return FunctionBindResult{
      .return_type = std::move(struct_type),
      .arg_actions = std::move(actions),
      .redirect_scalar = std::string_view{"__make_struct"},
  };
}

LogicalType HintStructPack(size_t arg_idx, size_t total_args,
                           const std::vector<BoundArgInfo>& bound_so_far,
                           const LogicalType& expected_type) noexcept {
  if (expected_type.id != TypeId::STRUCT) {
    return LogicalType{TypeId::SQL_NULL};
  }
  const auto& hint_fields = expected_type.StructFields();
  if (hint_fields.size() != total_args || arg_idx >= hint_fields.size() ||
      arg_idx >= bound_so_far.size()) {
    return LogicalType{TypeId::SQL_NULL};
  }
  if (hint_fields[arg_idx].name != bound_so_far[arg_idx].arg_name) {
    return LogicalType{TypeId::SQL_NULL};
  }
  return hint_fields[arg_idx].type;
}

Result<FunctionBindResult> ResolveStructPack(const ScalarFunction& /*self*/,
                                             const FunctionBindInput& input) {
  if (input.args.empty()) {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "struct_pack requires at least 1 named argument");
  }

  ankerl::unordered_dense::set<std::string_view> seen;
  seen.reserve(input.args.size());
  for (const BoundArgInfo& arg : input.args) {
    if (arg.arg_name.empty()) {
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "struct_pack requires named arguments (key := value)");
    }
    if (!seen.insert(arg.arg_name).second) {
      return Status::Error(SqlState::DUPLICATE_COLUMN,
                           "duplicate field name \"" +
                               std::string(arg.arg_name) + "\" in struct_pack");
    }
  }

  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());
  std::vector<StructField> fields;
  fields.reserve(input.args.size());

  for (const BoundArgInfo& arg : input.args) {
    LogicalType ft = arg.type;
    BoundArgAction action = BoundArgAction::Keep();
    if (ft.id == TypeId::SQL_NULL && !arg.has_unresolved_param) {
      ft = LogicalType{TypeId::TEXT};
      action = BoundArgAction::Cast(ft);
    }
    fields.push_back(StructField{std::string(arg.arg_name), ft});
    actions.push_back(std::move(action));
  }

  LogicalType struct_type = LogicalType::Struct(std::move(fields));
  if (struct_type.NestingDepth() > LogicalType::kMaxNestingDepth) {
    return Status::Errorf(SqlState::PROGRAM_LIMIT_EXCEEDED,
                          "composite nesting depth {} exceeds maximum {}",
                          struct_type.NestingDepth(),
                          LogicalType::kMaxNestingDepth);
  }

  return FunctionBindResult{
      .return_type = std::move(struct_type),
      .arg_actions = std::move(actions),
      .redirect_scalar = std::string_view{"__make_struct"},
  };
}

// -----------------------------------------------------------------------------
// 2. Resolution: __struct_field_by_name / __struct_field
// -----------------------------------------------------------------------------

Result<FunctionBindResult> ResolveStructFieldByName(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() != 2 || !input.args[1].const_value.has_value()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__struct_field_by_name expects (expr, 'field')");
  }

  const Value& field_lit = *input.args[1].const_value;
  if (field_lit.IsNull() || field_lit.Type().id != TypeId::TEXT) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__struct_field_by_name field name must be TEXT");
  }
  const std::string field_name(field_lit.GetText());

  if (input.args[0].type.id != TypeId::STRUCT) {
    return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                         "column notation ." + field_name +
                             " applied to type " + input.args[0].type.Name() +
                             ", which is not a composite type");
  }

  const auto& fields = input.args[0].type.StructFields();
  for (size_t i = 0; i < fields.size(); ++i) {
    if (fields[i].name == field_name) {
      return FunctionBindResult{
          .return_type = fields[i].type,
          .arg_actions = {BoundArgAction::Keep(),
                          BoundArgAction::ReplaceConst(
                              Value::MakeInt4(static_cast<int32_t>(i)))},
          .redirect_scalar = std::string_view{"__struct_field"},
      };
    }
  }

  return Status::Error(SqlState::UNDEFINED_COLUMN,
                       "column \"" + field_name + "\" not found in data type " +
                           input.args[0].type.Name());
}

Result<FunctionBindResult> ResolveStructFieldByIdx(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() != 2 || !input.args[1].const_value.has_value()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__struct_field expects (struct_expr, idx)");
  }

  const Value& idx_lit = *input.args[1].const_value;
  if (idx_lit.IsNull() || idx_lit.Type().id != TypeId::INT4) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__struct_field index must be INT4");
  }

  const int32_t idx = idx_lit.GetInt4();
  if (input.args[0].type.id != TypeId::STRUCT || idx < 0 ||
      static_cast<size_t>(idx) >= input.args[0].type.StructFields().size()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__struct_field index out of range");
  }

  const LogicalType field_type =
      input.args[0].type.StructFields()[static_cast<size_t>(idx)].type;
  return FunctionBindResult{
      .return_type = field_type,
      .arg_actions = {BoundArgAction::Keep(),
                      BoundArgAction::ReplaceConst(Value::MakeInt4(idx))},
  };
}

// -----------------------------------------------------------------------------
// 3. Vectorized Evaluators: EvalMakeStruct & EvalStructField
// -----------------------------------------------------------------------------

Status EvalMakeStruct(const LogicalType& return_type,
                      const std::vector<Vector>& arg_vecs, bool all_const,
                      size_t count, Vector* out,
                      const FunctionContext* /*ctx*/) {
  const size_t n_fields = arg_vecs.size();
  if (all_const) {
    std::vector<Value> fields;
    fields.reserve(n_fields);
    for (size_t f = 0; f < n_fields; ++f) {
      fields.push_back(arg_vecs[f].GetValue(0));
    }
    out->SetConstant(Value::MakeStruct(return_type, std::move(fields)));
    return Status::Ok();
  }

  out->Reset(count);
  std::vector<Value> fields;
  fields.reserve(n_fields);
  for (size_t i = 0; i < count; ++i) {
    fields.clear();
    for (size_t f = 0; f < n_fields; ++f) {
      fields.push_back(arg_vecs[f].GetValue(i));
    }
    out->SetStruct(i, fields);
  }
  return Status::Ok();
}

// Zero-copy columnar struct field projection via `Vector::ProjectStructField`.
Status EvalStructField(const LogicalType& /*return_type*/,
                       const std::vector<Vector>& arg_vecs, bool all_const,
                       size_t count, Vector* out,
                       const FunctionContext* /*ctx*/) {
  if (arg_vecs.size() != 2 || arg_vecs[1].IsNull(0)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__struct_field: invalid arguments");
  }

  const int32_t field_idx = arg_vecs[1].GetInt4(0);
  if (field_idx < 0 || arg_vecs[0].type().id != TypeId::STRUCT ||
      static_cast<size_t>(field_idx) >=
          arg_vecs[0].type().StructFields().size()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__struct_field: field index out of bounds");
  }

  if (all_const) {
    if (arg_vecs[0].IsNull(0)) {
      out->SetConstant(Value::Null(out->type()));
      return Status::Ok();
    }
    const Value sv = arg_vecs[0].GetValue(0);
    out->SetConstant(sv.GetStruct()[static_cast<size_t>(field_idx)]);
    return Status::Ok();
  }

  out->ProjectStructField(arg_vecs[0], static_cast<size_t>(field_idx), count);
  return Status::Ok();
}

}  // namespace

void RegisterStructBuiltins(FunctionRegistry& registry) {
  registry.RegisterScalar(ScalarFunction{
      .name = "__row_expr",
      .explain_name = "ROW",
      .aliases = {},
      .min_args = 1,
      .max_args = kUnlimitedArgs,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintMakeStruct,
      .resolve = &ResolveMakeStruct,
      .eval = &EvalMakeStruct,
      .is_internal = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "__make_struct",
      .explain_name = "STRUCT",
      .aliases = {},
      .min_args = 1,
      .max_args = kUnlimitedArgs,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintMakeStruct,
      .resolve = &ResolveMakeStruct,
      .eval = &EvalMakeStruct,
      .is_internal = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "struct_pack",
      .explain_name = "struct_pack",
      .aliases = {},
      .min_args = 1,
      .max_args = kUnlimitedArgs,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintStructPack,
      .resolve = &ResolveStructPack,
      .eval = &EvalMakeStruct,
      .accepts_named_args = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "__struct_field_by_name",
      .explain_name = "struct_field",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .resolve = &ResolveStructFieldByName,
      .eval = &EvalStructField,
      .is_internal = true,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "__struct_field",
      .explain_name = "struct_field",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .resolve = &ResolveStructFieldByIdx,
      .eval = &EvalStructField,
      .is_internal = true,
      .is_strict = true,
  });
}

}  // namespace rocksql::function_detail
