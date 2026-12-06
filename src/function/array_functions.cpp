// =============================================================================
// function/array_functions.cpp — Native ARRAY & STRUCT Functions & Operators
// =============================================================================
//
// Co-locates binding, metadata, and vectorized execution for:
//   - Internal parser-desugared constructors & accessors (`is_internal = true`):
//       `__make_array`, `__row_expr`, `__make_struct`,
//       `__struct_field_by_name`, `__struct_field` (zero-copy columnar
//       `Vector::ProjectStructField`), `__array_subscript` (`INT32_MIN`-safe),
//       `__array_slice` (`INT32_MIN`-safe), `__array_op_any`, `__array_op_all`
//   - Public SQL array & struct built-ins (`is_internal = false`):
//       `struct_pack`, `array_length`, `cardinality`, `array_lower`,
//       `array_upper`, `array_ndims`, `array_dims`, `array_to_string`,
//       `string_to_array`, `array_append`, `array_prepend`, `array_cat`,
//       `array_position`, `array_positions`, `array_remove`, `array_replace`,
//       `array_fill`, `trim_array`, `array_contains`, `array_contained_by`,
//       `array_overlap` (`&&`)
//
// Backward Compatibility:
//   `array_upper`, `array_to_string`, `__array_subscript`, `__array_op_any`,
//   and `__array_op_all` accept native `ARRAY<T>` and retain their legacy
//   `TEXT`-encoded PostgreSQL array/vector fallback for `pg_catalog` queries
//   (e.g., `indkey`, `oidvector`, `int2vector`).
// =============================================================================

#include "function/function_helpers.hpp"
#include "function/function_registry.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "common/text_utils.hpp"
#include "execution/tuple_utils.hpp"
#include "parser/ast.hpp"

namespace rocksql::function_detail {
namespace {

using binder_detail::BindContext;
using binder_detail::BindExpr;
using binder_detail::EnsureCast;
using binder_detail::IsAssignmentCoercible;
using binder_detail::IsStringLiteral;
using binder_detail::PropagateParamType;
using binder_detail::ResolveCommonBranchType;

constexpr int32_t kMaxArrayFillLength = 1000000;

// -----------------------------------------------------------------------------
// Shared Array Element Comparison & Typing Helpers
// -----------------------------------------------------------------------------

bool ParseArrayElementOp(std::string_view op_sym, BinaryOp* out_op) noexcept {
  if (op_sym == "=") {
    *out_op = BinaryOp::EQ;
    return true;
  }
  if (op_sym == "<>" || op_sym == "!=") {
    *out_op = BinaryOp::NEQ;
    return true;
  }
  if (op_sym == "<") {
    *out_op = BinaryOp::LT;
    return true;
  }
  if (op_sym == "<=") {
    *out_op = BinaryOp::LTE;
    return true;
  }
  if (op_sym == ">") {
    *out_op = BinaryOp::GT;
    return true;
  }
  if (op_sym == ">=") {
    *out_op = BinaryOp::GTE;
    return true;
  }
  if (op_sym == "~") {
    *out_op = BinaryOp::REGEX_MATCH;
    return true;
  }
  if (op_sym == "!~") {
    *out_op = BinaryOp::REGEX_NOT_MATCH;
    return true;
  }
  if (op_sym == "~*") {
    *out_op = BinaryOp::REGEX_IMATCH;
    return true;
  }
  if (op_sym == "!~*") {
    *out_op = BinaryOp::REGEX_NOT_IMATCH;
    return true;
  }
  return false;
}

bool IsRegexArrayOp(BinaryOp op) noexcept {
  return op == BinaryOp::REGEX_MATCH || op == BinaryOp::REGEX_NOT_MATCH ||
         op == BinaryOp::REGEX_IMATCH || op == BinaryOp::REGEX_NOT_IMATCH;
}

// Evaluates a single comparison or regex operator between two non-NULL values
// of identical type, delegating ordering to `CompareNonNullPgValues`.
Status CompareArrayElementValues(BinaryOp op, const Value& lhs,
                                 const Value& rhs, bool* out_bool) {
  if (lhs.Type().id == TypeId::TEXT && IsRegexArrayOp(op)) {
    const bool case_insensitive =
        (op == BinaryOp::REGEX_IMATCH || op == BinaryOp::REGEX_NOT_IMATCH);
    const bool negated =
        (op == BinaryOp::REGEX_NOT_MATCH || op == BinaryOp::REGEX_NOT_IMATCH);
    return text_utils::EvalPosixRegex(lhs.GetText(), rhs.GetText(),
                                      case_insensitive, negated, out_bool);
  }

  const bool is_ordering_op =
      (op == BinaryOp::EQ || op == BinaryOp::NEQ || op == BinaryOp::LT ||
       op == BinaryOp::LTE || op == BinaryOp::GT || op == BinaryOp::GTE);
  if (!is_ordering_op) {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "operator unsupported in ANY/ALL array comparison");
  }

  if (lhs.Type().id == TypeId::SQL_NULL || lhs.Type().id == TypeId::INVALID) {
    *out_bool = false;
    return Status::Ok();
  }

  const int cmp = CompareNonNullPgValues(lhs, rhs);
  switch (op) {
    case BinaryOp::EQ:
      *out_bool = (cmp == 0);
      break;
    case BinaryOp::NEQ:
      *out_bool = (cmp != 0);
      break;
    case BinaryOp::LT:
      *out_bool = (cmp < 0);
      break;
    case BinaryOp::LTE:
      *out_bool = (cmp <= 0);
      break;
    case BinaryOp::GT:
      *out_bool = (cmp > 0);
      break;
    case BinaryOp::GTE:
      *out_bool = (cmp >= 0);
      break;
    default:
      *out_bool = false;
      break;
  }

  return Status::Ok();
}

// PG `IS NOT DISTINCT FROM` equality between two possibly-NULL values of
// matching type (used by `array_position`, `array_positions`, `array_remove`,
// and `array_replace`).
bool ValuesNotDistinct(const Value& a, const Value& b) noexcept {
  if (a.IsNull() && b.IsNull()) {
    return true;
  }
  if (a.IsNull() || b.IsNull()) {
    return false;
  }
  return CompareNonNullPgValues(a, b) == 0;
}

// Resolves a unified element type across an array operand and an element
// operand (or two element operands), handling untyped `SQL_NULL` and bare
// string literals.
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
// empty or `dim` is out of bounds.
std::optional<int32_t> ComputeArrayDimLength(const Value& arr_val,
                                             int32_t dim) noexcept {
  if (dim < 1 || arr_val.IsNull() || arr_val.Type().id != TypeId::ARRAY) {
    return std::nullopt;
  }

  const Value* cur = &arr_val;
  for (int32_t d = 1; d < dim; ++d) {
    const auto& elems = cur->GetArray();
    if (elems.empty()) {
      return std::nullopt;
    }
    const Value* next = nullptr;
    for (const Value& e : elems) {
      if (!e.IsNull() && e.Type().id == TypeId::ARRAY) {
        next = &e;
        break;
      }
    }
    if (next == nullptr) {
      return std::nullopt;
    }
    cur = next;
  }

  const auto& elems = cur->GetArray();
  if (elems.empty()) {
    return std::nullopt;
  }
  return static_cast<int32_t>(elems.size());
}

// Counts total leaf elements recursively across nested `ARRAY<ARRAY<...>>`.
int64_t CountArrayCardinality(const Value& arr_val) noexcept {
  if (arr_val.IsNull() || arr_val.Type().id != TypeId::ARRAY) {
    return 0;
  }
  const auto& elems = arr_val.GetArray();
  if (arr_val.Type().ArrayElemType().id != TypeId::ARRAY) {
    return static_cast<int64_t>(elems.size());
  }
  int64_t total = 0;
  for (const Value& e : elems) {
    total += CountArrayCardinality(e);
  }
  return total;
}

// Appends flattened leaf elements of `arr_val` into `joined` separated by
// `delim` (PostgreSQL `array_to_string` semantics).
void FlattenArrayToString(const Value& arr_val, std::string_view delim,
                          bool has_null_str, std::string_view null_str,
                          const TimeZoneSpec* tz, bool* first,
                          std::string* joined) {
  const auto& elems = arr_val.GetArray();
  const bool nested_array =
      (arr_val.Type().ArrayElemType().id == TypeId::ARRAY);
  for (const Value& e : elems) {
    if (e.IsNull()) {
      if (!has_null_str) {
        continue;
      }
      if (!*first) {
        joined->append(delim);
      }
      *first = false;
      joined->append(null_str);
      continue;
    }
    if (nested_array) {
      FlattenArrayToString(e, delim, has_null_str, null_str, tz, first, joined);
    } else {
      if (!*first) {
        joined->append(delim);
      }
      *first = false;
      joined->append(e.ToPgText(tz));
    }
  }
}

// -----------------------------------------------------------------------------
// 1. Internal Constructor: __make_array(e1, e2, ...) -> ARRAY<T>
// -----------------------------------------------------------------------------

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

Status EvalMakeArray(const BoundScalarFuncExpr& sf,
                     const std::vector<Vector>& arg_vecs, bool all_const,
                     size_t count, Vector* out, const ExecContext* /*ctx*/) {
  const size_t n_elems = arg_vecs.size();
  if (all_const) {
    std::vector<Value> elems;
    elems.reserve(n_elems);
    for (size_t k = 0; k < n_elems; ++k) {
      elems.push_back(arg_vecs[k].GetValue(0));
    }
    out->SetConstant(Value::MakeArray(sf.return_type, std::move(elems)));
    return Status::Ok();
  }

  out->Reset(count);
  std::vector<Value> elems;
  elems.reserve(n_elems);
  for (size_t i = 0; i < count; ++i) {
    elems.clear();
    for (size_t k = 0; k < n_elems; ++k) {
      elems.push_back(arg_vecs[k].GetValue(i));
    }
    out->SetArray(i, elems);
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 2. Internal Constructors: __row_expr / __make_struct & Public struct_pack
// -----------------------------------------------------------------------------

Status EvalMakeStruct(const BoundScalarFuncExpr& sf,
                      const std::vector<Vector>& arg_vecs, bool all_const,
                      size_t count, Vector* out, const ExecContext* /*ctx*/) {
  const size_t n_fields = arg_vecs.size();
  if (all_const) {
    std::vector<Value> fields;
    fields.reserve(n_fields);
    for (size_t f = 0; f < n_fields; ++f) {
      fields.push_back(arg_vecs[f].GetValue(0));
    }
    out->SetConstant(Value::MakeStruct(sf.return_type, std::move(fields)));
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
// `Vector::ProjectStructField`, preserving parent struct NULLs.
Status EvalStructField(const BoundScalarFuncExpr& /*sf*/,
                       const std::vector<Vector>& arg_vecs, bool all_const,
                       size_t count, Vector* out, const ExecContext* /*ctx*/) {
  if (arg_vecs.size() != 2 || arg_vecs[1].IsNull(0)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "__struct_field: invalid arguments");
  }
  const int32_t field_idx = arg_vecs[1].GetInt4(0);
  if (field_idx < 0 ||
      arg_vecs[0].type().id != TypeId::STRUCT ||
      static_cast<size_t>(field_idx) >= arg_vecs[0].type().StructFields().size()) {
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

// -----------------------------------------------------------------------------
// 4. __array_subscript(arr, idx) & __array_slice(arr, lo, hi)
// -----------------------------------------------------------------------------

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

Status EvalArraySubscriptRow(const BoundScalarFuncExpr& sf,
                             const std::vector<Vector>& arg_vecs, size_t in_idx,
                             Vector* dst, size_t out_idx,
                             const ExecContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const int32_t idx = arg_vecs[1].GetInt4(in_idx);

  if (arg_vecs[0].type().id == TypeId::ARRAY) {
    // 1-based -> 0-based adjustment in `int64_t` prevents signed overflow UB on
    // `idx == INT32_MIN`.
    const int64_t zero_based = static_cast<int64_t>(idx) - 1;
    if (arg_vecs[0].vector_type() == VectorType::FLAT) {
      const ListEntry entry = arg_vecs[0].GetListEntry(in_idx);
      if (zero_based < 0 || static_cast<uint64_t>(zero_based) >= entry.length) {
        dst->SetNull(out_idx);
      } else {
        dst->CopySlotFrom(out_idx, arg_vecs[0].ListChild(),
                          entry.offset + static_cast<size_t>(zero_based));
      }
      return Status::Ok();
    }

    const Value arr_val = arg_vecs[0].GetValue(in_idx);
    const auto& elems = arr_val.GetArray();
    if (zero_based < 0 || static_cast<uint64_t>(zero_based) >= elems.size()) {
      dst->SetNull(out_idx);
    } else {
      dst->SetValue(out_idx, elems[static_cast<size_t>(zero_based)]);
    }
    return Status::Ok();
  }

  // Legacy `TEXT` PG array / vector fallback.
  std::vector<std::optional<std::string>> elems;
  bool braced = false;
  text_utils::ParsePgArrayText(arg_vecs[0].GetText(in_idx), &elems, &braced);

  const int64_t zero_based =
      braced ? (static_cast<int64_t>(idx) - 1) : static_cast<int64_t>(idx);
  if (zero_based < 0 || static_cast<uint64_t>(zero_based) >= elems.size() ||
      !elems[static_cast<size_t>(zero_based)].has_value() ||
      sf.return_type.id == TypeId::SQL_NULL) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const TimeZoneSpec* tz = (ctx != nullptr) ? ctx->TimeZone() : nullptr;
  auto parsed_res = Value::ParseFromText(
      sf.return_type, *elems[static_cast<size_t>(zero_based)], tz);
  if (!parsed_res.ok()) {
    return parsed_res.status();
  }
  dst->SetValue(out_idx, std::move(parsed_res).value());
  return Status::Ok();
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

Status EvalArraySliceRow(const BoundScalarFuncExpr& sf,
                         const std::vector<Vector>& arg_vecs, size_t in_idx,
                         Vector* dst, size_t out_idx,
                         const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const Value arr_val = arg_vecs[0].GetValue(in_idx);
  const auto& elems = arr_val.GetArray();
  const int64_t len = static_cast<int64_t>(elems.size());

  // Compute clamped 1-based inclusive bounds in `int64_t` (immune to INT32_MIN).
  const int64_t lo =
      arg_vecs[1].IsNull(in_idx) ? 1 : static_cast<int64_t>(arg_vecs[1].GetInt4(in_idx));
  const int64_t hi =
      arg_vecs[2].IsNull(in_idx) ? len : static_cast<int64_t>(arg_vecs[2].GetInt4(in_idx));

  const int64_t start = std::max<int64_t>(1, lo);
  const int64_t end = std::min<int64_t>(len, hi);

  std::vector<Value> sliced;
  if (start <= end && len > 0) {
    sliced.reserve(static_cast<size_t>(end - start + 1));
    for (int64_t k = start; k <= end; ++k) {
      sliced.push_back(elems[static_cast<size_t>(k - 1)]);
    }
  }

  dst->SetValue(out_idx, Value::MakeArray(sf.return_type, std::move(sliced)));
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 5. __array_op_any / __array_op_all(op_sym, lhs, arr) -> BOOLEAN
// -----------------------------------------------------------------------------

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

template <bool IsAll>
Status EvalArrayQuantifiedRow(const BoundScalarFuncExpr& /*sf*/,
                              const std::vector<Vector>& arg_vecs,
                              size_t in_idx, Vector* dst, size_t out_idx,
                              const ExecContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[2].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  BinaryOp cmp_op = BinaryOp::EQ;
  if (!ParseArrayElementOp(arg_vecs[0].GetText(in_idx), &cmp_op)) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "unsupported operator '" + std::string(arg_vecs[0].GetText(in_idx)) +
            "' in ANY/ALL");
  }

  if (arg_vecs[2].type().id == TypeId::ARRAY) {
    const Value arr_val = arg_vecs[2].GetValue(in_idx);
    const auto& elems = arr_val.GetArray();
    if (elems.empty()) {
      // SQL semantics: empty array yields TRUE for ALL and FALSE for ANY even
      // when LHS is NULL.
      dst->SetBool(out_idx, IsAll);
      return Status::Ok();
    }
    if (arg_vecs[1].IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }

    const Value lhs = arg_vecs[1].GetValue(in_idx);
    bool saw_null = false;
    for (const Value& elem : elems) {
      if (elem.IsNull()) {
        saw_null = true;
        continue;
      }
      bool matched = false;
      if (Status st = CompareArrayElementValues(cmp_op, lhs, elem, &matched);
          !st.ok()) {
        return st;
      }
      if (!IsAll && matched) {
        dst->SetBool(out_idx, true);
        return Status::Ok();
      }
      if (IsAll && !matched) {
        dst->SetBool(out_idx, false);
        return Status::Ok();
      }
    }

    if (saw_null) {
      dst->SetNull(out_idx);
    } else {
      dst->SetBool(out_idx, IsAll);
    }
    return Status::Ok();
  }

  // Legacy `TEXT`-encoded array fallback.
  std::vector<std::optional<std::string>> elems;
  text_utils::ParsePgArrayText(arg_vecs[2].GetText(in_idx), &elems);
  if (elems.empty()) {
    dst->SetBool(out_idx, IsAll);
    return Status::Ok();
  }
  if (arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const Value lhs = arg_vecs[1].GetValue(in_idx);
  bool saw_null = false;
  for (const auto& elem_opt : elems) {
    if (!elem_opt.has_value()) {
      saw_null = true;
      continue;
    }
    const TimeZoneSpec* tz = (ctx != nullptr) ? ctx->TimeZone() : nullptr;
    auto rhs_res = Value::ParseFromText(lhs.Type(), *elem_opt, tz);
    if (!rhs_res.ok()) {
      return rhs_res.status();
    }
    bool matched = false;
    if (Status st =
            CompareArrayElementValues(cmp_op, lhs, rhs_res.value(), &matched);
        !st.ok()) {
      return st;
    }
    if (!IsAll && matched) {
      dst->SetBool(out_idx, true);
      return Status::Ok();
    }
    if (IsAll && !matched) {
      dst->SetBool(out_idx, false);
      return Status::Ok();
    }
  }

  if (saw_null) {
    dst->SetNull(out_idx);
  } else {
    dst->SetBool(out_idx, IsAll);
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 6. Introspection Functions: array_length, array_upper, array_lower,
//    cardinality, array_ndims, array_dims
// -----------------------------------------------------------------------------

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

template <bool ReturnLower>
Status EvalArrayDimLengthRow(const BoundScalarFuncExpr& /*sf*/,
                             const std::vector<Vector>& arg_vecs, size_t in_idx,
                             Vector* dst, size_t out_idx,
                             const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const int32_t dim = arg_vecs[1].GetInt4(in_idx);
  if (arg_vecs[0].type().id == TypeId::ARRAY) {
    auto len_opt = ComputeArrayDimLength(arg_vecs[0].GetValue(in_idx), dim);
    if (!len_opt.has_value()) {
      dst->SetNull(out_idx);
    } else {
      dst->SetInt4(out_idx, ReturnLower ? 1 : *len_opt);
    }
    return Status::Ok();
  }

  // Legacy `TEXT`-encoded array fallback (`array_upper`).
  if (dim != 1) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }
  std::vector<std::optional<std::string>> elems;
  text_utils::ParsePgArrayText(arg_vecs[0].GetText(in_idx), &elems);
  if (elems.empty()) {
    dst->SetNull(out_idx);
  } else {
    dst->SetInt4(out_idx, ReturnLower ? 1 : static_cast<int32_t>(elems.size()));
  }
  return Status::Ok();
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

Status EvalCardinalityRow(const BoundScalarFuncExpr& /*sf*/,
                          const std::vector<Vector>& arg_vecs, size_t in_idx,
                          Vector* dst, size_t out_idx,
                          const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }
  const int64_t total = CountArrayCardinality(arg_vecs[0].GetValue(in_idx));
  if (total > std::numeric_limits<int32_t>::max()) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "array cardinality exceeds int32 range");
  }
  dst->SetInt4(out_idx, static_cast<int32_t>(total));
  return Status::Ok();
}

Status EvalArrayNdimsRow(const BoundScalarFuncExpr& /*sf*/,
                         const std::vector<Vector>& arg_vecs, size_t in_idx,
                         Vector* dst, size_t out_idx,
                         const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }
  const Value val = arg_vecs[0].GetValue(in_idx);
  int32_t ndims = 0;
  for (int32_t d = 1; d <= static_cast<int32_t>(LogicalType::kMaxNestingDepth);
       ++d) {
    if (!ComputeArrayDimLength(val, d).has_value()) {
      break;
    }
    ndims = d;
  }
  if (ndims == 0) {
    dst->SetNull(out_idx);
  } else {
    dst->SetInt4(out_idx, ndims);
  }
  return Status::Ok();
}

Status EvalArrayDimsRow(const BoundScalarFuncExpr& /*sf*/,
                        const std::vector<Vector>& arg_vecs, size_t in_idx,
                        Vector* dst, size_t out_idx,
                        const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }
  const Value val = arg_vecs[0].GetValue(in_idx);
  std::string out;
  for (int32_t d = 1; d <= static_cast<int32_t>(LogicalType::kMaxNestingDepth);
       ++d) {
    auto len_opt = ComputeArrayDimLength(val, d);
    if (!len_opt.has_value()) {
      break;
    }
    out.append("[1:");
    out.append(std::to_string(*len_opt));
    out.push_back(']');
  }
  if (out.empty()) {
    dst->SetNull(out_idx);
  } else {
    dst->SetText(out_idx, out);
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 7. String Conversion: array_to_string & string_to_array
// -----------------------------------------------------------------------------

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

Status EvalArrayToStringRow(const BoundScalarFuncExpr& /*sf*/,
                            const std::vector<Vector>& arg_vecs, size_t in_idx,
                            Vector* dst, size_t out_idx,
                            const ExecContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const std::string_view delim = arg_vecs[1].GetText(in_idx);
  const bool has_null_str =
      (arg_vecs.size() >= 3 && !arg_vecs[2].IsNull(in_idx));
  const std::string_view null_str =
      has_null_str ? arg_vecs[2].GetText(in_idx) : std::string_view{};

  if (arg_vecs[0].type().id == TypeId::ARRAY) {
    std::string joined;
    bool first = true;
    const TimeZoneSpec* tz = (ctx != nullptr) ? ctx->TimeZone() : nullptr;
    FlattenArrayToString(arg_vecs[0].GetValue(in_idx), delim, has_null_str,
                         null_str, tz, &first, &joined);
    dst->SetText(out_idx, joined);
    return Status::Ok();
  }

  // Legacy `TEXT`-encoded array fallback.
  const std::string_view raw_arr = arg_vecs[0].GetText(in_idx);
  std::vector<std::optional<std::string>> elems;
  bool braced = false;
  text_utils::ParsePgArrayText(raw_arr, &elems, &braced);
  if (!braced) {
    dst->SetText(out_idx, raw_arr);
    return Status::Ok();
  }

  std::string joined;
  bool first = true;
  for (const auto& elem : elems) {
    if (!elem.has_value() && !has_null_str) {
      continue;
    }
    if (!first) {
      joined.append(delim);
    }
    first = false;
    joined.append(elem.has_value() ? *elem : null_str);
  }
  dst->SetText(out_idx, joined);
  return Status::Ok();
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

Status EvalStringToArrayRow(const BoundScalarFuncExpr& sf,
                            const std::vector<Vector>& arg_vecs, size_t in_idx,
                            Vector* dst, size_t out_idx,
                            const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const std::string_view str = arg_vecs[0].GetText(in_idx);
  const bool delim_is_null = arg_vecs[1].IsNull(in_idx);
  const bool has_null_str =
      (arg_vecs.size() >= 3 && !arg_vecs[2].IsNull(in_idx));
  const std::string_view null_str =
      has_null_str ? arg_vecs[2].GetText(in_idx) : std::string_view{};

  std::vector<Value> elems;
  auto push_seg = [&](std::string_view seg) {
    if (has_null_str && seg == null_str) {
      elems.push_back(Value::Null(LogicalType{TypeId::TEXT}));
    } else {
      elems.push_back(Value::MakeText(std::string(seg)));
    }
  };

  if (str.empty()) {
    dst->SetValue(out_idx, Value::MakeArray(sf.return_type, {}));
    return Status::Ok();
  }

  if (delim_is_null) {
    // PG: NULL delimiter splits into individual UTF-8 characters.
    size_t i = 0;
    while (i < str.size()) {
      const unsigned char c = static_cast<unsigned char>(str[i]);
      size_t char_len = 1;
      if ((c & 0xE0) == 0xC0) {
        char_len = 2;
      } else if ((c & 0xF0) == 0xE0) {
        char_len = 3;
      } else if ((c & 0xF8) == 0xF0) {
        char_len = 4;
      }
      char_len = std::min(char_len, str.size() - i);
      push_seg(str.substr(i, char_len));
      i += char_len;
    }
  } else {
    const std::string_view delim = arg_vecs[1].GetText(in_idx);
    if (delim.empty()) {
      push_seg(str);
    } else {
      size_t pos = 0;
      while (true) {
        const size_t found = str.find(delim, pos);
        if (found == std::string_view::npos) {
          push_seg(str.substr(pos));
          break;
        }
        push_seg(str.substr(pos, found - pos));
        pos = found + delim.size();
      }
    }
  }

  dst->SetValue(out_idx, Value::MakeArray(sf.return_type, std::move(elems)));
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 8. Concatenation & Mutation: array_append, array_prepend, array_cat,
//    array_remove, array_replace, array_fill, trim_array
// -----------------------------------------------------------------------------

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

template <bool IsPrepend>
Status EvalArrayAppendPrependRow(const BoundScalarFuncExpr& sf,
                                 const std::vector<Vector>& arg_vecs,
                                 size_t in_idx, Vector* dst, size_t out_idx,
                                 const ExecContext* /*ctx*/) {
  const size_t arr_idx = IsPrepend ? 1 : 0;
  const size_t elem_idx = IsPrepend ? 0 : 1;

  const Value elem_val = arg_vecs[elem_idx].GetValue(in_idx);
  if (arg_vecs[arr_idx].IsNull(in_idx)) {
    std::vector<Value> single;
    single.push_back(elem_val);
    dst->SetValue(out_idx, Value::MakeArray(sf.return_type, std::move(single)));
    return Status::Ok();
  }

  const Value arr_val = arg_vecs[arr_idx].GetValue(in_idx);
  const auto& src = arr_val.GetArray();
  std::vector<Value> out_elems;
  out_elems.reserve(src.size() + 1);
  if constexpr (IsPrepend) {
    out_elems.push_back(elem_val);
    out_elems.insert(out_elems.end(), src.begin(), src.end());
  } else {
    out_elems.insert(out_elems.end(), src.begin(), src.end());
    out_elems.push_back(elem_val);
  }
  dst->SetValue(out_idx,
                Value::MakeArray(sf.return_type, std::move(out_elems)));
  return Status::Ok();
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

Status EvalArrayCatRow(const BoundScalarFuncExpr& sf,
                       const std::vector<Vector>& arg_vecs, size_t in_idx,
                       Vector* dst, size_t out_idx,
                       const ExecContext* /*ctx*/) {
  const bool a_null = arg_vecs[0].IsNull(in_idx);
  const bool b_null = arg_vecs[1].IsNull(in_idx);
  if (a_null && b_null) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }
  if (a_null) {
    dst->SetValue(out_idx, arg_vecs[1].GetValue(in_idx));
    return Status::Ok();
  }
  if (b_null) {
    dst->SetValue(out_idx, arg_vecs[0].GetValue(in_idx));
    return Status::Ok();
  }

  const Value av = arg_vecs[0].GetValue(in_idx);
  const Value bv = arg_vecs[1].GetValue(in_idx);
  std::vector<Value> elems;
  elems.reserve(av.GetArray().size() + bv.GetArray().size());
  elems.insert(elems.end(), av.GetArray().begin(), av.GetArray().end());
  elems.insert(elems.end(), bv.GetArray().begin(), bv.GetArray().end());
  dst->SetValue(out_idx, Value::MakeArray(sf.return_type, std::move(elems)));
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 9. Search & Edit: array_position, array_positions, array_remove,
//    array_replace, array_fill, trim_array
// -----------------------------------------------------------------------------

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

Status EvalArrayPositionRow(const BoundScalarFuncExpr& /*sf*/,
                            const std::vector<Vector>& arg_vecs, size_t in_idx,
                            Vector* dst, size_t out_idx,
                            const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) ||
      (arg_vecs.size() == 3 && arg_vecs[2].IsNull(in_idx))) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const int64_t start_1based =
      (arg_vecs.size() == 3)
          ? std::max<int64_t>(1, static_cast<int64_t>(arg_vecs[2].GetInt4(in_idx)))
          : 1;
  const Value arr_val = arg_vecs[0].GetValue(in_idx);
  const Value needle = arg_vecs[1].GetValue(in_idx);
  const auto& elems = arr_val.GetArray();

  for (size_t i = static_cast<size_t>(start_1based - 1); i < elems.size();
       ++i) {
    if (ValuesNotDistinct(elems[i], needle)) {
      dst->SetInt4(out_idx, static_cast<int32_t>(i + 1));
      return Status::Ok();
    }
  }

  dst->SetNull(out_idx);
  return Status::Ok();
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

Status EvalArrayPositionsRow(const BoundScalarFuncExpr& sf,
                             const std::vector<Vector>& arg_vecs, size_t in_idx,
                             Vector* dst, size_t out_idx,
                             const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const Value arr_val = arg_vecs[0].GetValue(in_idx);
  const Value needle = arg_vecs[1].GetValue(in_idx);
  const auto& elems = arr_val.GetArray();

  std::vector<Value> positions;
  for (size_t i = 0; i < elems.size(); ++i) {
    if (ValuesNotDistinct(elems[i], needle)) {
      positions.push_back(Value::MakeInt4(static_cast<int32_t>(i + 1)));
    }
  }
  dst->SetValue(out_idx, Value::MakeArray(sf.return_type, std::move(positions)));
  return Status::Ok();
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

Status EvalArrayRemoveRow(const BoundScalarFuncExpr& sf,
                          const std::vector<Vector>& arg_vecs, size_t in_idx,
                          Vector* dst, size_t out_idx,
                          const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const Value arr_val = arg_vecs[0].GetValue(in_idx);
  const Value target = arg_vecs[1].GetValue(in_idx);
  std::vector<Value> kept;
  for (const Value& e : arr_val.GetArray()) {
    if (!ValuesNotDistinct(e, target)) {
      kept.push_back(e);
    }
  }
  dst->SetValue(out_idx, Value::MakeArray(sf.return_type, std::move(kept)));
  return Status::Ok();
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

Status EvalArrayReplaceRow(const BoundScalarFuncExpr& sf,
                           const std::vector<Vector>& arg_vecs, size_t in_idx,
                           Vector* dst, size_t out_idx,
                           const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const Value arr_val = arg_vecs[0].GetValue(in_idx);
  const Value from_val = arg_vecs[1].GetValue(in_idx);
  const Value to_val = arg_vecs[2].GetValue(in_idx);
  std::vector<Value> out_elems;
  out_elems.reserve(arr_val.GetArray().size());
  for (const Value& e : arr_val.GetArray()) {
    out_elems.push_back(ValuesNotDistinct(e, from_val) ? to_val : e);
  }
  dst->SetValue(out_idx,
                Value::MakeArray(sf.return_type, std::move(out_elems)));
  return Status::Ok();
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

Status EvalArrayFillRow(const BoundScalarFuncExpr& sf,
                        const std::vector<Vector>& arg_vecs, size_t in_idx,
                        Vector* dst, size_t out_idx,
                        const ExecContext* /*ctx*/) {
  if (arg_vecs[1].IsNull(in_idx)) {
    return Status::Error(SqlState::NULL_VALUE_NOT_ALLOWED,
                         "dimension array must not be null");
  }

  const Value dims_val = arg_vecs[1].GetValue(in_idx);
  const auto& dims = dims_val.GetArray();
  if (dims.empty()) {
    dst->SetValue(out_idx, Value::MakeArray(sf.return_type, {}));
    return Status::Ok();
  }
  if (dims.size() > 1) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "multi-dimensional array_fill is not supported");
  }
  if (dims[0].IsNull()) {
    return Status::Error(SqlState::NULL_VALUE_NOT_ALLOWED,
                         "dimension values cannot be null");
  }

  const int32_t len = dims[0].GetInt4();
  if (len < 0) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "array_fill dimension length cannot be negative");
  }
  if (len > kMaxArrayFillLength) {
    return Status::Errorf(SqlState::PROGRAM_LIMIT_EXCEEDED,
                          "array_fill length {} exceeds maximum {}", len,
                          kMaxArrayFillLength);
  }

  const Value elem = arg_vecs[0].GetValue(in_idx);
  std::vector<Value> out_elems(static_cast<size_t>(len), elem);
  dst->SetValue(out_idx,
                Value::MakeArray(sf.return_type, std::move(out_elems)));
  return Status::Ok();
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

Status EvalTrimArrayRow(const BoundScalarFuncExpr& sf,
                        const std::vector<Vector>& arg_vecs, size_t in_idx,
                        Vector* dst, size_t out_idx,
                        const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const Value arr_val = arg_vecs[0].GetValue(in_idx);
  const auto& src = arr_val.GetArray();
  const int32_t n = arg_vecs[1].GetInt4(in_idx);
  if (n < 0 || static_cast<size_t>(n) > src.size()) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "number of elements to trim ({}) must be between 0 "
                          "and {}",
                          n, src.size());
  }

  const size_t keep = src.size() - static_cast<size_t>(n);
  std::vector<Value> trimmed(src.begin(), src.begin() + static_cast<ptrdiff_t>(keep));
  dst->SetValue(out_idx, Value::MakeArray(sf.return_type, std::move(trimmed)));
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 10. Set Predicates: array_contains (@>), array_contained_by (<@),
//     array_overlap (&&)
// -----------------------------------------------------------------------------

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

enum class ArraySetPredKind { CONTAINS, CONTAINED_BY, OVERLAP };

template <ArraySetPredKind Kind>
Status EvalArraySetPredRow(const BoundScalarFuncExpr& /*sf*/,
                           const std::vector<Vector>& arg_vecs, size_t in_idx,
                           Vector* dst, size_t out_idx,
                           const ExecContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const Value lv = arg_vecs[0].GetValue(in_idx);
  const Value rv = arg_vecs[1].GetValue(in_idx);

  if constexpr (Kind == ArraySetPredKind::OVERLAP) {
    // PG `&&`: TRUE iff there exists a non-NULL element present in both arrays.
    for (const Value& le : lv.GetArray()) {
      if (le.IsNull()) {
        continue;
      }
      for (const Value& re : rv.GetArray()) {
        if (!re.IsNull() && CompareNonNullPgValues(le, re) == 0) {
          dst->SetBool(out_idx, true);
          return Status::Ok();
        }
      }
    }
    dst->SetBool(out_idx, false);
    return Status::Ok();
  } else {
    const auto& container =
        (Kind == ArraySetPredKind::CONTAINS) ? lv.GetArray() : rv.GetArray();
    const auto& probe =
        (Kind == ArraySetPredKind::CONTAINS) ? rv.GetArray() : lv.GetArray();
    for (const Value& pe : probe) {
      if (pe.IsNull()) {
        dst->SetBool(out_idx, false);
        return Status::Ok();
      }
      bool found = false;
      for (const Value& ce : container) {
        if (!ce.IsNull() && CompareNonNullPgValues(ce, pe) == 0) {
          found = true;
          break;
        }
      }
      if (!found) {
        dst->SetBool(out_idx, false);
        return Status::Ok();
      }
    }
    dst->SetBool(out_idx, true);
    return Status::Ok();
  }
}

}  // namespace

// -----------------------------------------------------------------------------
// Category Registration
// -----------------------------------------------------------------------------

void RegisterArrayFunctions(FunctionRegistry& registry) {
  // --- Internal constructors & accessors (`is_internal = true`) ---

  registry.RegisterScalar(ScalarFunction{
      .name = "__make_array",
      .explain_name = "ARRAY",
      .aliases = {},
      .min_args = 0,
      .max_args = std::numeric_limits<size_t>::max(),
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindMakeArray,
      .eval = &EvalMakeArray,
      .is_internal = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "__row_expr",
      .explain_name = "ROW",
      .aliases = {},
      .min_args = 1,
      .max_args = std::numeric_limits<size_t>::max(),
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindMakeStructDirect,
      .eval = &EvalMakeStruct,
      .is_internal = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "__make_struct",
      .explain_name = "STRUCT",
      .aliases = {},
      .min_args = 1,
      .max_args = std::numeric_limits<size_t>::max(),
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindMakeStructDirect,
      .eval = &EvalMakeStruct,
      .is_internal = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "__struct_field_by_name",
      .explain_name = "struct_field",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindStructFieldByName,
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
      .bind = &BindStructFieldByIdx,
      .eval = &EvalStructField,
      .is_internal = true,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "__array_subscript",
      .explain_name = "array_subscript",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindArraySubscript,
      .eval = &RunScalarRowLoop<&EvalArraySubscriptRow>,
      .is_internal = true,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "__array_slice",
      .explain_name = "array_slice",
      .aliases = {},
      .min_args = 3,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindArraySlice,
      .eval = &RunScalarRowLoop<&EvalArraySliceRow>,
      .is_internal = true,
      .is_strict = false,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "__array_op_any",
      .explain_name = "array_op_any",
      .aliases = {},
      .min_args = 3,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindArrayQuantifiedOp,
      .eval = &RunScalarRowLoop<&EvalArrayQuantifiedRow<false>>,
      .is_internal = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "__array_op_all",
      .explain_name = "array_op_all",
      .aliases = {},
      .min_args = 3,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindArrayQuantifiedOp,
      .eval = &RunScalarRowLoop<&EvalArrayQuantifiedRow<true>>,
      .is_internal = true,
  });

  // --- Public SQL array & struct functions (`is_internal = false`) ---

  registry.RegisterScalar(ScalarFunction{
      .name = "struct_pack",
      .explain_name = "struct_pack",
      .aliases = {},
      .min_args = 1,
      .max_args = std::numeric_limits<size_t>::max(),
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindStructPack,
      .eval = &EvalMakeStruct,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "array_length",
      .explain_name = "array_length",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindArrayDimFunc<false>,
      .eval = &RunScalarRowLoop<&EvalArrayDimLengthRow<false>>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "array_upper",
      .explain_name = "array_upper",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindArrayDimFunc<true>,
      .eval = &RunScalarRowLoop<&EvalArrayDimLengthRow<false>>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "array_lower",
      .explain_name = "array_lower",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindArrayDimFunc<false>,
      .eval = &RunScalarRowLoop<&EvalArrayDimLengthRow<true>>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "cardinality",
      .explain_name = "cardinality",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindUnaryNativeArrayFunc<TypeId::INT4>,
      .eval = &RunScalarRowLoop<&EvalCardinalityRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "array_ndims",
      .explain_name = "array_ndims",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindUnaryNativeArrayFunc<TypeId::INT4>,
      .eval = &RunScalarRowLoop<&EvalArrayNdimsRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "array_dims",
      .explain_name = "array_dims",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindUnaryNativeArrayFunc<TypeId::TEXT>,
      .eval = &RunScalarRowLoop<&EvalArrayDimsRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "array_to_string",
      .explain_name = "array_to_string",
      .aliases = {},
      .min_args = 2,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindArrayToString,
      .eval = &RunScalarRowLoop<&EvalArrayToStringRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "string_to_array",
      .explain_name = "string_to_array",
      .aliases = {},
      .min_args = 2,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindStringToArray,
      .eval = &RunScalarRowLoop<&EvalStringToArrayRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "array_append",
      .explain_name = "array_append",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindArrayAppendPrepend<false>,
      .eval = &RunScalarRowLoop<&EvalArrayAppendPrependRow<false>>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "array_prepend",
      .explain_name = "array_prepend",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindArrayAppendPrepend<true>,
      .eval = &RunScalarRowLoop<&EvalArrayAppendPrependRow<true>>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "array_cat",
      .explain_name = "array_cat",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindArrayCat,
      .eval = &RunScalarRowLoop<&EvalArrayCatRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "array_position",
      .explain_name = "array_position",
      .aliases = {},
      .min_args = 2,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindArrayPosition,
      .eval = &RunScalarRowLoop<&EvalArrayPositionRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "array_positions",
      .explain_name = "array_positions",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindArrayPositions,
      .eval = &RunScalarRowLoop<&EvalArrayPositionsRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "array_remove",
      .explain_name = "array_remove",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindArrayRemove,
      .eval = &RunScalarRowLoop<&EvalArrayRemoveRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "array_replace",
      .explain_name = "array_replace",
      .aliases = {},
      .min_args = 3,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindArrayReplace,
      .eval = &RunScalarRowLoop<&EvalArrayReplaceRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "array_fill",
      .explain_name = "array_fill",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindArrayFill,
      .eval = &RunScalarRowLoop<&EvalArrayFillRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "trim_array",
      .explain_name = "trim_array",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindTrimArray,
      .eval = &RunScalarRowLoop<&EvalTrimArrayRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "array_contains",
      .explain_name = "array_contains",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindArraySetPredicate,
      .eval = &RunScalarRowLoop<&EvalArraySetPredRow<ArraySetPredKind::CONTAINS>>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "array_contained_by",
      .explain_name = "array_contained_by",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindArraySetPredicate,
      .eval =
          &RunScalarRowLoop<&EvalArraySetPredRow<ArraySetPredKind::CONTAINED_BY>>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "array_overlap",
      .explain_name = "array_overlap",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindArraySetPredicate,
      .eval = &RunScalarRowLoop<&EvalArraySetPredRow<ArraySetPredKind::OVERLAP>>,
      .is_strict = true,
  });
}

}  // namespace rocksql::function_detail
