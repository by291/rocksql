// =============================================================================
// execution/expr/expr_eval_nodes.cpp — Per-Node Stateful Expression Evaluators
// =============================================================================
//
// Implements per-`PhysicalExprKind` stateful vectorized evaluation:
// `EvalParam`, `EvalUnary`, `EvalTextLikeBinary`, `EvalTextRegexBinary`,
// `EvalBinary`, `EvalBool`, `EvalNullTest`, `EvalCast`, `EvalCase`,
// `EvalCoalesce`, and recursive `EvaluateNode` dispatch.
// =============================================================================

#include "execution/expr/expr_internal.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/text_utils.hpp"
#include "execution/expr/vector_kernels.hpp"
#include "execution/tuple_utils.hpp"

namespace rocksql::expr_detail {

// -----------------------------------------------------------------------------
// Per-Node Core Expression Evaluators (Stateful)
// -----------------------------------------------------------------------------

Status EvalParam(const PhysicalParamExpr& param, const DataChunk& chunk,
                 Vector* out, const ExecContext* ctx) {
  if (ctx == nullptr || ctx->config.params == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ExpressionExecutor: missing ExecContext parameters for $" +
            std::to_string(param.param_idx));
  }
  if (param.param_idx == 0 || param.param_idx > ctx->config.params->size()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ExpressionExecutor: parameter $" +
                             std::to_string(param.param_idx) +
                             " index out of bounds");
  }

  const Value& val = (*ctx->config.params)[param.param_idx - 1];
  if (!val.IsNull() && val.Type() != param.return_type) {
    if (NeedsRecursiveNumericRescale(val.Type(), param.return_type)) {
      auto rescaled = val.CastTo(param.return_type,
                                 ctx != nullptr ? ctx->TimeZone() : nullptr);
      if (!rescaled.ok()) {
        return rescaled.status();
      }
      if (chunk.size() == 0) {
        out->Reset(0);
        return Status::Ok();
      }
      out->SetConstant(rescaled.value());
      return Status::Ok();
    }
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "parameter $" + std::to_string(param.param_idx) +
                             " expected type " + param.return_type.Name() +
                             ", got " + val.Type().Name());
  }

  if (chunk.size() == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  expr_detail::SetConstantPreservingType(out, val);
  return Status::Ok();
}

Status EvalUnary(const PhysicalUnaryExpr& unary, ExpressionState* state,
                 const DataChunk& chunk, Vector* out, const ExecContext* ctx,
                 CsePlan* cse) {
  if (unary.arg == nullptr || state->children.empty() ||
      state->children[0] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalUnaryExpr missing operand");
  }

  const size_t count = chunk.size();
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  ChildVecReleaseGuard release_guard{&state->child_vecs};
  Vector& arg_vec = state->child_vecs[0];
  Status st = EvaluateNode(*unary.arg, state->children[0].get(), chunk,
                           &arg_vec, ctx, cse);
  if (!st.ok()) {
    return st;
  }

  // Upfront `TypeId::SQL_NULL` and `CONSTANT`-NULL gate (strictly before any
  // typed payload access or `out->Reset(count)`).
  if (arg_vec.type().id == TypeId::SQL_NULL ||
      (arg_vec.vector_type() == VectorType::CONSTANT && arg_vec.IsNull(0))) {
    expr_detail::SetConstantPreservingType(out, Value::Null());
    return Status::Ok();
  }

  if (arg_vec.vector_type() == VectorType::CONSTANT) {
    Vector& tmp = GetConstScratch(state, out->type());
    st = EvalUnaryRow(unary.op, unary.return_type, arg_vec, 0, &tmp, 0);
    if (!st.ok()) {
      return st;
    }
    out->SetConstant(tmp.GetValue(0));
    return Status::Ok();
  }

  // Hoisted vectorized kernels (`UnaryOp::PLUS` zero-copy and `INT4`/`INT8`/
  // `FLOAT8`/`NUMERIC` checked `UnaryOp::MINUS`).
  bool handled = false;
  st = expr_detail::TryEvalUnaryVectorized(unary.op, unary.return_type, arg_vec,
                                           count, &state->left_fmt, out,
                                           &handled);
  if (handled) {
    return st;
  }

  // Cold fallback (`INTERVAL` negation and unsupported-type errors).
  out->Reset(count);
  for (size_t i = 0; i < count; ++i) {
    st = EvalUnaryRow(unary.op, unary.return_type, arg_vec, i, out, i);
    if (!st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

// Evaluates `LIKE` / `ILIKE` using `UnifiedVectorFormat` and `ExpressionState`'s
// 1-slot `CompiledLikePattern` cache (lazily compiled on the first non-NULL
// pair, zero recompilation for constant or repeated `$1` patterns).
Status EvalTextLikeBinary(BinaryOp op, const Vector& left_vec,
                          const Vector& right_vec, size_t count,
                          ExpressionState* state, Vector* out) {
  const bool icase = (op == BinaryOp::ILIKE);

  auto ensure_like = [&](std::string_view pat) {
    if (!state->has_like_cache || state->like_cache_icase != icase ||
        state->like_cache_pat != pat) {
      state->compiled_like =
          text_utils::CompiledLikePattern::Compile(pat, icase);
      state->like_cache_pat.assign(pat);
      state->like_cache_icase = icase;
      state->has_like_cache = true;
    }
  };

  if (left_vec.vector_type() == VectorType::CONSTANT &&
      right_vec.vector_type() == VectorType::CONSTANT) {
    if (left_vec.IsNull(0) || right_vec.IsNull(0)) {
      out->SetConstant(Value::Null(TypeId::BOOLEAN));
      return Status::Ok();
    }
    ensure_like(right_vec.GetText(0));
    out->SetConstant(
        Value::MakeBool(state->compiled_like.Match(left_vec.GetText(0))));
    return Status::Ok();
  }

  if (right_vec.vector_type() == VectorType::CONSTANT && right_vec.IsNull(0)) {
    out->SetConstant(Value::Null(TypeId::BOOLEAN));
    return Status::Ok();
  }

  left_vec.ToUnifiedFormat(count, &state->left_fmt);
  right_vec.ToUnifiedFormat(count, &state->right_fmt);
  const auto* l_svs = state->left_fmt.GetData<std::string_view>();
  const auto* r_svs = state->right_fmt.GetData<std::string_view>();

  out->Reset(count);
  const bool rhs_const = (right_vec.vector_type() == VectorType::CONSTANT);
  bool rhs_ready = false;

  for (size_t i = 0; i < count; ++i) {
    const uint32_t li = state->left_fmt.get_index(i);
    const uint32_t ri = state->right_fmt.get_index(i);
    if (!state->left_fmt.IsValid(li) || !state->right_fmt.IsValid(ri)) {
      out->SetNull(i);
      continue;
    }

    if (!rhs_const || !rhs_ready) {
      ensure_like(r_svs[ri]);
      rhs_ready = true;
    }
    out->SetBool(i, state->compiled_like.Match(l_svs[li]));
  }
  return Status::Ok();
}

// Evaluates `~`, `!~`, `~*`, `!~*` using `UnifiedVectorFormat` and
// `ExpressionState`'s lazy NULL-safe 1-slot `CompiledPosixRegex` (RE2) cache.
// Invalid patterns return SQLSTATE `2201B` ONLY when a non-NULL pair is
// evaluated, and never poison the cache.
Status EvalTextRegexBinary(BinaryOp op, const Vector& left_vec,
                           const Vector& right_vec, size_t count,
                           ExpressionState* state, Vector* out) {
  const bool icase =
      (op == BinaryOp::REGEX_IMATCH || op == BinaryOp::REGEX_NOT_IMATCH);
  const bool negated =
      (op == BinaryOp::REGEX_NOT_MATCH || op == BinaryOp::REGEX_NOT_IMATCH);

  auto ensure_regex = [&](std::string_view pat) -> Status {
    if (!state->has_regex_cache || state->regex_cache_icase != icase ||
        state->regex_cache_pat != pat) {
      auto compiled = text_utils::CompiledPosixRegex::Compile(pat, icase);
      if (!compiled.ok()) {
        return compiled.status();
      }
      state->compiled_regex = std::move(compiled.value());
      state->regex_cache_pat.assign(pat);
      state->regex_cache_icase = icase;
      state->has_regex_cache = true;
    }
    return Status::Ok();
  };

  if (left_vec.vector_type() == VectorType::CONSTANT &&
      right_vec.vector_type() == VectorType::CONSTANT) {
    if (left_vec.IsNull(0) || right_vec.IsNull(0)) {
      out->SetConstant(Value::Null(TypeId::BOOLEAN));
      return Status::Ok();
    }
    if (Status st = ensure_regex(right_vec.GetText(0)); !st.ok()) {
      return st;
    }
    const bool matched =
        state->compiled_regex.PartialMatch(left_vec.GetText(0));
    out->SetConstant(Value::MakeBool(negated ? !matched : matched));
    return Status::Ok();
  }

  if (right_vec.vector_type() == VectorType::CONSTANT && right_vec.IsNull(0)) {
    out->SetConstant(Value::Null(TypeId::BOOLEAN));
    return Status::Ok();
  }

  left_vec.ToUnifiedFormat(count, &state->left_fmt);
  right_vec.ToUnifiedFormat(count, &state->right_fmt);
  const auto* l_svs = state->left_fmt.GetData<std::string_view>();
  const auto* r_svs = state->right_fmt.GetData<std::string_view>();

  out->Reset(count);
  const bool rhs_const = (right_vec.vector_type() == VectorType::CONSTANT);
  bool rhs_ready = false;

  for (size_t i = 0; i < count; ++i) {
    const uint32_t li = state->left_fmt.get_index(i);
    const uint32_t ri = state->right_fmt.get_index(i);
    if (!state->left_fmt.IsValid(li) || !state->right_fmt.IsValid(ri)) {
      out->SetNull(i);
      continue;
    }

    if (!rhs_const || !rhs_ready) {
      if (Status st = ensure_regex(r_svs[ri]); !st.ok()) {
        return st;
      }
      rhs_ready = true;
    }

    const bool matched = state->compiled_regex.PartialMatch(l_svs[li]);
    out->SetBool(i, negated ? !matched : matched);
  }
  return Status::Ok();
}

bool CheckJsonPathActivityCancelled(const void* raw_act) noexcept {
  if (raw_act == nullptr) {
    return false;
  }
  return !static_cast<const SessionActivity*>(raw_act)->CheckCancelled().ok();
}

// Dedicated zero-lock cached evaluator for PostgreSQL JSONB SQL/JSON Path
// operators `@?` (`JSON_PATH_EXISTS`) and `@@` (`JSON_PATH_MATCH`). Both
// operators run with `silent = true` and `use_tz = false` per PostgreSQL spec.
Status EvalJsonPathBinary(BinaryOp op, const Vector& left_vec,
                          const Vector& right_vec, size_t count,
                          ExpressionState* state, Vector* out,
                          const ExecContext* ctx) {
  const SessionActivity* act =
      (ctx != nullptr) ? ctx->AsFunctionContext().activity : nullptr;
  jsonpath::JsonPathEvalOptions opts;
  opts.silent = true;
  opts.use_tz = false;
  opts.tz = (ctx != nullptr) ? ctx->TimeZone() : UtcTimeZone().get();
  opts.is_cancelled =
      (act != nullptr) ? &CheckJsonPathActivityCancelled : nullptr;
  opts.cancel_ctx = act;

  const bool is_match = (op == BinaryOp::JSON_PATH_MATCH);

  if (left_vec.vector_type() == VectorType::CONSTANT &&
      right_vec.vector_type() == VectorType::CONSTANT) {
    if (left_vec.IsNull(0) || right_vec.IsNull(0)) {
      expr_detail::SetConstantPreservingType(out, Value::Null());
      return Status::Ok();
    }
    auto compiled =
        state->jsonpath_cache.GetOrCompile(right_vec.GetJsonpath(0));
    if (!compiled.ok()) {
      return compiled.status();
    }
    if (is_match) {
      auto res = jsonpath::EvalJsonPathMatch(left_vec.GetJsonb(0),
                                             *compiled.value(), opts);
      if (!res.ok()) {
        return res.status();
      }
      if (!res.value().has_value()) {
        expr_detail::SetConstantPreservingType(out, Value::Null());
      } else {
        out->SetConstant(Value::MakeBool(*res.value()));
      }
    } else {
      auto res = jsonpath::EvalJsonPathExists(left_vec.GetJsonb(0),
                                              *compiled.value(), opts);
      if (!res.ok()) {
        return res.status();
      }
      out->SetConstant(Value::MakeBool(res.value()));
    }
    return Status::Ok();
  }

  left_vec.ToUnifiedFormat(count, &state->left_fmt);
  right_vec.ToUnifiedFormat(count, &state->right_fmt);
  const auto* l_svs = state->left_fmt.GetData<std::string_view>();
  const auto* r_svs = state->right_fmt.GetData<std::string_view>();

  out->Reset(count);
  const bool rhs_const = (right_vec.vector_type() == VectorType::CONSTANT);
  std::shared_ptr<const jsonpath::CompiledJsonPath> cached_const_path;

  for (size_t i = 0; i < count; ++i) {
    const uint32_t li = state->left_fmt.get_index(i);
    const uint32_t ri = state->right_fmt.get_index(i);
    if (!state->left_fmt.IsValid(li) || !state->right_fmt.IsValid(ri)) {
      out->SetNull(i);
      continue;
    }

    std::shared_ptr<const jsonpath::CompiledJsonPath> compiled =
        cached_const_path;
    if (compiled == nullptr) {
      auto c_res = state->jsonpath_cache.GetOrCompile(r_svs[ri]);
      if (!c_res.ok()) {
        return c_res.status();
      }
      compiled = std::move(c_res).value();
      if (rhs_const) {
        cached_const_path = compiled;
      }
    }

    if (is_match) {
      auto res = jsonpath::EvalJsonPathMatch(l_svs[li], *compiled, opts);
      if (!res.ok()) {
        return res.status();
      }
      if (!res.value().has_value()) {
        out->SetNull(i);
      } else {
        out->SetBool(i, *res.value());
      }
    } else {
      auto res = jsonpath::EvalJsonPathExists(l_svs[li], *compiled, opts);
      if (!res.ok()) {
        return res.status();
      }
      out->SetBool(i, res.value());
    }
  }
  return Status::Ok();
}

Status EvalBinary(const PhysicalBinaryExpr& bin, ExpressionState* state,
                  const DataChunk& chunk, Vector* out, const ExecContext* ctx,
                  CsePlan* cse) {
  if (bin.left == nullptr || bin.right == nullptr ||
      state->children.size() < 2 || state->children[0] == nullptr ||
      state->children[1] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalBinaryExpr missing operand");
  }

  const size_t count = chunk.size();
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  ChildVecReleaseGuard release_guard{&state->child_vecs};
  Vector& left_vec = state->child_vecs[0];
  Status st = EvaluateNode(*bin.left, state->children[0].get(), chunk,
                           &left_vec, ctx, cse);
  if (!st.ok()) {
    return st;
  }

  Vector& right_vec = state->child_vecs[1];
  st = EvaluateNode(*bin.right, state->children[1].get(), chunk, &right_vec,
                    ctx, cse);
  if (!st.ok()) {
    return st;
  }

  // Dedicated cached fast paths for `TEXT` `LIKE`/`ILIKE` and POSIX regex ops.
  if (left_vec.type().id == TypeId::TEXT &&
      right_vec.type().id == TypeId::TEXT) {
    if (bin.op == BinaryOp::LIKE || bin.op == BinaryOp::ILIKE) {
      return EvalTextLikeBinary(bin.op, left_vec, right_vec, count, state, out);
    }
    if (IsRegexBinaryOp(bin.op)) {
      return EvalTextRegexBinary(bin.op, left_vec, right_vec, count, state,
                                 out);
    }
  }

  // Dedicated zero-lock cached evaluator for `@?` and `@@`.
  if (bin.op == BinaryOp::JSON_PATH_EXISTS ||
      bin.op == BinaryOp::JSON_PATH_MATCH) {
    return EvalJsonPathBinary(bin.op, left_vec, right_vec, count, state, out,
                              ctx);
  }

  // Constant fast-path: compute row 0 once and emit a `CONSTANT` vector.
  if (left_vec.vector_type() == VectorType::CONSTANT &&
      right_vec.vector_type() == VectorType::CONSTANT) {
    if (expr_detail::IsDistinctOp(bin.op)) {
      bool distinct_res = false;
      st = EvalDistinctRow(bin.op == BinaryOp::IS_DISTINCT_FROM, left_vec,
                           right_vec, 0, &distinct_res);
      if (!st.ok()) {
        return st;
      }
      out->SetConstant(Value::MakeBool(distinct_res));
      return Status::Ok();
    }

    if (left_vec.IsNull(0) || right_vec.IsNull(0)) {
      expr_detail::SetConstantPreservingType(out, Value::Null());
      return Status::Ok();
    }

    Vector& tmp = GetConstScratch(state, out->type());
    const TimeZoneSpec* tz = (ctx != nullptr) ? ctx->TimeZone() : nullptr;
    st = EvalBinaryNonNullRow(bin.op, left_vec, right_vec, 0, &tmp, 0, tz);
    if (!st.ok()) {
      return st;
    }
    out->SetConstant(tmp.GetValue(0));
    return Status::Ok();
  }

  // `IS [NOT] DISTINCT FROM`: hoisted vectorized kernel (handling `SQL_NULL`
  // operands upfront before any type checks) with fallback for composite/JSONB.
  if (expr_detail::IsDistinctOp(bin.op)) {
    const bool want_distinct = (bin.op == BinaryOp::IS_DISTINCT_FROM);
    bool handled = false;
    st = expr_detail::TryEvalDistinctVectorized(
        want_distinct, left_vec, right_vec, count, &state->left_fmt,
        &state->right_fmt, out, &handled);
    if (handled) {
      return st;
    }

    out->Reset(count);
    for (size_t i = 0; i < count; ++i) {
      bool distinct_res = false;
      st =
          EvalDistinctRow(want_distinct, left_vec, right_vec, i, &distinct_res);
      if (!st.ok()) {
        return st;
      }
      out->SetBool(i, distinct_res);
    }
    return Status::Ok();
  }

  // Upfront `TypeId::SQL_NULL` and `CONSTANT`-NULL gate for strict binary ops
  // (executed strictly before `out->Reset(count)` or typed buffer access).
  if (left_vec.type().id == TypeId::SQL_NULL ||
      right_vec.type().id == TypeId::SQL_NULL ||
      (left_vec.vector_type() == VectorType::CONSTANT && left_vec.IsNull(0)) ||
      (right_vec.vector_type() == VectorType::CONSTANT &&
       right_vec.IsNull(0))) {
    expr_detail::SetConstantPreservingType(out, Value::Null());
    return Status::Ok();
  }

  // Hoisted SIMD-friendly scalar arithmetic, comparison, `CONCAT`, and batch
  // `NUMERIC` kernels.
  {
    bool handled = false;
    st = expr_detail::TryEvalBinaryVectorized(bin.op, left_vec, right_vec,
                                              count, &state->left_fmt,
                                              &state->right_fmt, out, &handled);
    if (handled) {
      return st;
    }
  }

  // Cold fallback (`JSONB`, `ARRAY`, `STRUCT`, `TIMESTAMP - TIMESTAMP`,
  // `INTERVAL` arithmetic, and unsupported-operator error parity).
  out->Reset(count);
  for (size_t i = 0; i < count; ++i) {
    // Check NULL propagation before arithmetic so e.g. `1 / NULL -> NULL`
    // never triggers division by zero.
    if (left_vec.IsNull(i) || right_vec.IsNull(i)) {
      out->SetNull(i);
      continue;
    }

    const TimeZoneSpec* tz = (ctx != nullptr) ? ctx->TimeZone() : nullptr;
    st = EvalBinaryNonNullRow(bin.op, left_vec, right_vec, i, out, i, tz);
    if (!st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

Status EvalBool(const PhysicalBoolExpr& bool_expr, ExpressionState* state,
                const DataChunk& chunk, Vector* out, const ExecContext* ctx) {
  const size_t count = chunk.size();
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  ChildVecReleaseGuard release_guard{&state->child_vecs};

  if (bool_expr.op == BoolOp::NOT) {
    if (bool_expr.args.size() != 1 || bool_expr.args[0] == nullptr ||
        state->children.empty() || state->children[0] == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "PhysicalBoolExpr(NOT) expects exactly 1 operand");
    }

    Vector& arg_vec = state->child_vecs[0];
    Status st = EvaluateNode(*bool_expr.args[0], state->children[0].get(),
                             chunk, &arg_vec, ctx);
    if (!st.ok()) {
      return st;
    }

    if (arg_vec.vector_type() == VectorType::CONSTANT) {
      if (arg_vec.IsNull(0)) {
        out->SetConstant(Value::Null(TypeId::BOOLEAN));
      } else {
        out->SetConstant(Value::MakeBool(!arg_vec.GetBool(0)));
      }
      return Status::Ok();
    }

    arg_vec.ToUnifiedFormat(count, &state->left_fmt);
    const uint8_t* flags = state->left_fmt.GetData<uint8_t>();

    out->Reset(count);
    uint8_t* out_data = out->GetData<uint8_t>();
    if (state->left_fmt.all_valid) {
      for (size_t i = 0; i < count; ++i) {
        out_data[i] = (flags[state->left_fmt.get_index(i)] == 0) ? 1u : 0u;
      }
    } else {
      for (size_t i = 0; i < count; ++i) {
        const uint32_t idx = state->left_fmt.get_index(i);
        if (!state->left_fmt.IsValid(idx)) {
          out->SetNull(i);
        } else {
          out_data[i] = (flags[idx] == 0) ? 1u : 0u;
        }
      }
    }
    return Status::Ok();
  }

  // N-ary `AND` and `OR` using SQL three-valued logic with lazy active-row
  // slicing (`DICTIONARY` wrap on a shallow `DataChunk` copy).
  const bool is_and = (bool_expr.op == BoolOp::AND);
  if (bool_expr.args.empty()) {
    out->SetConstant(Value::MakeBool(is_and));
    return Status::Ok();
  }
  if (bool_expr.args.size() == 1) {
    if (bool_expr.args[0] == nullptr || state->children.empty() ||
        state->children[0] == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "PhysicalBoolExpr missing operand");
    }
    return EvaluateNode(*bool_expr.args[0], state->children[0].get(), chunk,
                        out, ctx);
  }

  WorkingChunkClearGuard chunk_guard{state};

  out->Reset(count);
  uint8_t* out_data = out->GetData<uint8_t>();
  const uint8_t identity_val = is_and ? 1 : 0;
  for (size_t i = 0; i < count; ++i) {
    out_data[i] = identity_val;
  }

  state->active_sel.clear();
  state->next_active.clear();
  state->next_active.reserve(count);

  const DataChunk* cur_chunk = &chunk;
  bool using_selection = false;

  for (size_t arg_idx = 0; arg_idx < bool_expr.args.size(); ++arg_idx) {
    const auto& arg_ptr = bool_expr.args[arg_idx];
    if (arg_ptr == nullptr || arg_idx >= state->children.size() ||
        state->children[arg_idx] == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "PhysicalBoolExpr missing operand");
    }

    const size_t cur_count = cur_chunk->size();
    Vector& arg_vec = state->child_vecs[arg_idx];
    Status st = EvaluateNode(*arg_ptr, state->children[arg_idx].get(),
                             *cur_chunk, &arg_vec, ctx);
    if (!st.ok()) {
      return st;
    }

    arg_vec.ToUnifiedFormat(cur_count, &state->left_fmt);
    const uint8_t* flags = state->left_fmt.GetData<uint8_t>();

    state->next_active.clear();
    for (size_t j = 0; j < cur_count; ++j) {
      const uint32_t orig_i = using_selection ? state->active_sel.get_index(j)
                                              : static_cast<uint32_t>(j);
      const uint32_t phys_j = state->left_fmt.get_index(j);

      if (!state->left_fmt.IsValid(phys_j)) {
        out->SetNull(orig_i);
        state->next_active.push_back(orig_i);
        continue;
      }

      const bool val = (flags[phys_j] != 0);
      if ((is_and && !val) || (!is_and && val)) {
        out->SetBool(orig_i, val);
      } else {
        state->next_active.push_back(orig_i);
      }
    }

    if (state->next_active.empty()) {
      break;
    }

    if (arg_idx + 1 < bool_expr.args.size() &&
        state->next_active.size() < cur_count) {
      state->active_sel.indices.swap(state->next_active);
      state->working_chunk = chunk;
      state->working_chunk.Slice(state->active_sel, state->active_sel.size());
      cur_chunk = &state->working_chunk;
      using_selection = true;
    }
  }

  return Status::Ok();
}

Status EvalNullTest(const PhysicalNullTestExpr& nt, ExpressionState* state,
                    const DataChunk& chunk, Vector* out, const ExecContext* ctx,
                    CsePlan* cse) {
  if (nt.arg == nullptr || state->children.empty() ||
      state->children[0] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalNullTestExpr missing operand");
  }

  const size_t count = chunk.size();
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  ChildVecReleaseGuard release_guard{&state->child_vecs};
  Vector& arg_vec = state->child_vecs[0];
  Status st = EvaluateNode(*nt.arg, state->children[0].get(), chunk, &arg_vec,
                           ctx, cse);
  if (!st.ok()) {
    return st;
  }

  const bool want_null = (nt.op == NullTestOp::IS_NULL);

  if (arg_vec.vector_type() == VectorType::CONSTANT) {
    const bool is_null = arg_vec.IsNull(0);
    out->SetConstant(Value::MakeBool(want_null ? is_null : !is_null));
    return Status::Ok();
  }

  arg_vec.ToUnifiedFormat(count, &state->left_fmt);
  if (state->left_fmt.all_valid) {
    out->SetConstant(Value::MakeBool(!want_null));
    return Status::Ok();
  }

  out->Reset(count);
  uint8_t* out_data = out->GetData<uint8_t>();
  for (size_t i = 0; i < count; ++i) {
    const bool is_null = !state->left_fmt.IsValid(state->left_fmt.get_index(i));
    out_data[i] = (want_null ? is_null : !is_null) ? 1u : 0u;
  }
  return Status::Ok();
}

Status EvalCast(const PhysicalCastExpr& cast, ExpressionState* state,
                const DataChunk& chunk, Vector* out, const ExecContext* ctx,
                CsePlan* cse) {
  if (cast.arg == nullptr || state->children.empty() ||
      state->children[0] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalCastExpr missing operand");
  }

  const size_t count = chunk.size();
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  ChildVecReleaseGuard release_guard{&state->child_vecs};
  Vector& arg_vec = state->child_vecs[0];
  Status st = EvaluateNode(*cast.arg, state->children[0].get(), chunk, &arg_vec,
                           ctx, cse);
  if (!st.ok()) {
    return st;
  }

  // Delegate to the unboxed vectorized CAST engine (with `NUMERIC(0, 0)`
  // normalization, timezone hoisting, and `Value::CastTo` cold fallback).
  return expr_detail::EvalCastVectorized(
      arg_vec, cast.return_type, count, &state->left_fmt, out,
      ctx != nullptr ? ctx->TimeZone() : nullptr);
}

// Evaluates `CASE WHEN c_0 THEN r_0 ... [ELSE e] END` with strict per-row
// short-circuiting via reusable `SelectionVector` + `DataChunk::Slice`.
Status EvalCase(const PhysicalCaseExpr& cs, ExpressionState* state,
                const DataChunk& chunk, Vector* out, const ExecContext* ctx) {
  const size_t count = chunk.size();
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  ChildVecReleaseGuard release_guard{&state->child_vecs};
  WorkingChunkClearGuard chunk_guard{state};

  out->Reset(count);

  state->active_sel.clear();
  state->next_active.clear();
  state->matched_orig.clear();
  state->next_active.reserve(count);
  state->matched_orig.reserve(count);

  const DataChunk* cur_chunk = &chunk;
  bool using_selection = false;
  bool all_decided = false;

  for (size_t wi = 0; wi < cs.whens.size(); ++wi) {
    const PhysicalCaseWhen& w = cs.whens[wi];
    const size_t cond_slot = wi * 2;
    const size_t res_slot = wi * 2 + 1;
    if (w.cond == nullptr || w.result == nullptr ||
        res_slot >= state->children.size() ||
        state->children[cond_slot] == nullptr ||
        state->children[res_slot] == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "PhysicalCaseExpr missing condition or result");
    }

    const size_t cur_count = cur_chunk->size();
    Vector& cond_vec = state->child_vecs[cond_slot];
    Status st = EvaluateNode(*w.cond, state->children[cond_slot].get(),
                             *cur_chunk, &cond_vec, ctx);
    if (!st.ok()) {
      return st;
    }

    state->matched_orig.clear();
    state->next_active.clear();
    for (size_t j = 0; j < cur_count; ++j) {
      const uint32_t orig_i = using_selection ? state->active_sel.get_index(j)
                                              : static_cast<uint32_t>(j);
      if (!cond_vec.IsNull(j) && cond_vec.GetBool(j)) {
        state->matched_orig.push_back(orig_i);
      } else {
        state->next_active.push_back(orig_i);
      }
    }

    if (!state->matched_orig.empty()) {
      Vector& res_vec = state->child_vecs[res_slot];
      if (state->matched_orig.size() == count) {
        st = EvaluateNode(*w.result, state->children[res_slot].get(), chunk,
                          &res_vec, ctx);
        if (!st.ok()) {
          return st;
        }
        for (size_t k = 0; k < count; ++k) {
          out->CopySlotFrom(k, res_vec, k);
        }
      } else {
        state->match_sel.indices = state->matched_orig;
        state->match_chunk = chunk;
        state->match_chunk.Slice(state->match_sel, state->match_sel.size());

        st = EvaluateNode(*w.result, state->children[res_slot].get(),
                          state->match_chunk, &res_vec, ctx);
        if (!st.ok()) {
          return st;
        }
        for (size_t k = 0; k < state->matched_orig.size(); ++k) {
          out->CopySlotFrom(state->matched_orig[k], res_vec, k);
        }
        state->match_chunk.Clear();
      }
    }

    if (state->next_active.empty()) {
      all_decided = true;
      break;
    }

    if (state->next_active.size() < cur_count) {
      state->active_sel.indices.swap(state->next_active);
      state->working_chunk = chunk;
      state->working_chunk.Slice(state->active_sel, state->active_sel.size());
      cur_chunk = &state->working_chunk;
      using_selection = true;
    }
  }

  if (all_decided) {
    return Status::Ok();
  }

  const size_t rem_count = cur_chunk->size();
  if (cs.else_expr == nullptr) {
    for (size_t j = 0; j < rem_count; ++j) {
      const uint32_t orig_i = using_selection ? state->active_sel.get_index(j)
                                              : static_cast<uint32_t>(j);
      out->SetNull(orig_i);
    }
    return Status::Ok();
  }

  const size_t else_slot = cs.whens.size() * 2;
  if (else_slot >= state->children.size() ||
      state->children[else_slot] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalCaseExpr missing else state");
  }

  Vector& else_vec = state->child_vecs[else_slot];
  Status st = EvaluateNode(*cs.else_expr, state->children[else_slot].get(),
                           *cur_chunk, &else_vec, ctx);
  if (!st.ok()) {
    return st;
  }

  for (size_t j = 0; j < rem_count; ++j) {
    const uint32_t orig_i = using_selection ? state->active_sel.get_index(j)
                                            : static_cast<uint32_t>(j);
    out->CopySlotFrom(orig_i, else_vec, j);
  }
  return Status::Ok();
}

// Evaluates `COALESCE(arg0, arg1, ...)` with per-row short-circuiting so
// remaining arguments are never evaluated on rows that already yielded non-NULL.
Status EvalCoalesce(const PhysicalCoalesceExpr& co, ExpressionState* state,
                    const DataChunk& chunk, Vector* out,
                    const ExecContext* ctx) {
  const size_t count = chunk.size();
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  ChildVecReleaseGuard release_guard{&state->child_vecs};
  WorkingChunkClearGuard chunk_guard{state};

  out->Reset(count);

  state->active_sel.clear();
  state->next_active.clear();
  state->next_active.reserve(count);

  const DataChunk* cur_chunk = &chunk;
  bool using_selection = false;

  for (size_t arg_idx = 0; arg_idx < co.args.size(); ++arg_idx) {
    const auto& arg_ptr = co.args[arg_idx];
    if (arg_ptr == nullptr || arg_idx >= state->children.size() ||
        state->children[arg_idx] == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "PhysicalCoalesceExpr missing argument");
    }

    const size_t cur_count = cur_chunk->size();
    Vector& arg_vec = state->child_vecs[arg_idx];
    Status st = EvaluateNode(*arg_ptr, state->children[arg_idx].get(),
                             *cur_chunk, &arg_vec, ctx);
    if (!st.ok()) {
      return st;
    }

    state->next_active.clear();
    for (size_t j = 0; j < cur_count; ++j) {
      const uint32_t orig_i = using_selection ? state->active_sel.get_index(j)
                                              : static_cast<uint32_t>(j);
      if (arg_vec.IsNull(j)) {
        state->next_active.push_back(orig_i);
      } else {
        out->CopySlotFrom(orig_i, arg_vec, j);
      }
    }

    if (state->next_active.empty()) {
      break;
    }

    if (arg_idx + 1 < co.args.size() && state->next_active.size() < cur_count) {
      state->active_sel.indices.swap(state->next_active);
      state->working_chunk = chunk;
      state->working_chunk.Slice(state->active_sel, state->active_sel.size());
      cur_chunk = &state->working_chunk;
      using_selection = true;
    }
  }

  for (uint32_t orig_i : state->next_active) {
    out->SetNull(orig_i);
  }
  return Status::Ok();
}

Status EvaluateNode(const PhysicalExpr& expr, ExpressionState* state,
                    const DataChunk& chunk, Vector* out, const ExecContext* ctx,
                    CsePlan* cse) {
  if (out == nullptr || state == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ExpressionExecutor::Evaluate: null out or state");
  }

  auto normalize_num = [](LogicalType t) noexcept -> LogicalType {
    if (t.id == TypeId::NUMERIC && t.precision == 0 && t.scale == 0) {
      return LogicalType::Numeric(LogicalType::kDefaultNumericPrecision,
                                  LogicalType::kDefaultNumericScale);
    }
    return t;
  };

  if (expr.return_type.id != TypeId::SQL_NULL &&
      normalize_num(out->type()) != normalize_num(expr.return_type)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ExpressionExecutor::Evaluate: output vector type mismatch");
  }

  // Lazy epoch-scoped CSE lookup: evaluate each deduplicated subexpression at
  // most once per `BatchScope` over the same `chunk` and zero-copy alias the
  // cached result vector into every consumer.
  if (state->cse_slot_id >= 0 && cse != nullptr) {
    const size_t slot_idx = static_cast<size_t>(state->cse_slot_id);
    if (slot_idx >= cse->slots.size()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "ExpressionExecutor: CSE slot index out of bounds");
    }
    if (cse->batch_chunk == nullptr) {
      cse->batch_chunk = &chunk;
    } else if (cse->batch_chunk != &chunk) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "ExpressionExecutor: CSE BatchScope reused across different "
          "DataChunk instances");
    }

    CseSlot& slot = cse->slots[slot_idx];
    if (slot.eval_epoch != cse->current_epoch) {
      // Restore `slot.value` type if a prior chunk left it `SQL_NULL`
      // (without discarding normalized `NUMERIC(18, 6)` buffers).
      if (slot.value.type().id == TypeId::SQL_NULL &&
          slot.expr->return_type.id != TypeId::SQL_NULL) {
        slot.value = Vector(slot.expr->return_type, 0u);
      }
      if (Status st = EvaluateNode(*slot.expr, slot.state.get(), chunk,
                                   &slot.value, ctx, cse);
          !st.ok()) {
        slot.value.ReleaseSharedRef();
        slot.borrowed_from_input = false;
        return st;
      }
      // Exact O(1) detection of input-borrowed buffers BEFORE any consumer
      // calls `out->Reference(slot.value)`: if `HasSharedBuffer()` is true
      // right now, `slot.value` aliases an upstream `chunk` buffer (e.g.
      // zero-copy widening `CAST` or `UNARY PLUS`) or an inner `CseSlot`
      // buffer and must be released on `BatchScope` exit.
      slot.borrowed_from_input = slot.value.HasSharedBuffer();
      slot.eval_epoch = cse->current_epoch;
    }
    out->Reference(slot.value);
    return Status::Ok();
  }

  switch (expr.kind) {
    case PhysicalExprKind::CONSTANT: {
      if (chunk.size() == 0) {
        out->Reset(0);
        return Status::Ok();
      }
      const auto& c = static_cast<const PhysicalConstantExpr&>(expr);
      expr_detail::SetConstantPreservingType(out, c.value);
      return Status::Ok();
    }

    case PhysicalExprKind::PARAM:
      return EvalParam(static_cast<const PhysicalParamExpr&>(expr), chunk, out,
                       ctx);

    case PhysicalExprKind::COLUMN_REF: {
      const auto& ref = static_cast<const PhysicalColumnRefExpr&>(expr);
      if (ref.col_idx >= chunk.column_count()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "ExpressionExecutor: PhysicalColumnRefExpr col_idx out of bounds");
      }
      const Vector& src_col = chunk.data(ref.col_idx);
      if (src_col.type() != expr.return_type) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "ExpressionExecutor: PhysicalColumnRefExpr column type mismatch");
      }
      if (src_col.type().id == TypeId::SQL_NULL &&
          out->type().id != TypeId::SQL_NULL) {
        if (chunk.size() == 0) {
          out->Reset(0);
        } else {
          out->SetConstant(Value::Null(out->type()));
        }
        return Status::Ok();
      }
      out->Reference(src_col);
      return Status::Ok();
    }

    case PhysicalExprKind::OUTER_COLUMN_REF:
      return expr_detail::EvalOuterColumnRef(
          static_cast<const PhysicalOuterColRefExpr&>(expr), chunk, out, ctx);

    case PhysicalExprKind::UNARY:
      return EvalUnary(static_cast<const PhysicalUnaryExpr&>(expr), state,
                       chunk, out, ctx, cse);

    case PhysicalExprKind::BINARY:
      return EvalBinary(static_cast<const PhysicalBinaryExpr&>(expr), state,
                        chunk, out, ctx, cse);

    case PhysicalExprKind::BOOL:
      // Hard CSE barrier: `EvalBool` never propagates `cse` into children.
      return EvalBool(static_cast<const PhysicalBoolExpr&>(expr), state, chunk,
                      out, ctx);

    case PhysicalExprKind::NULL_TEST:
      return EvalNullTest(static_cast<const PhysicalNullTestExpr&>(expr), state,
                          chunk, out, ctx, cse);

    case PhysicalExprKind::CAST:
      return EvalCast(static_cast<const PhysicalCastExpr&>(expr), state, chunk,
                      out, ctx, cse);

    case PhysicalExprKind::CASE:
      // Hard CSE barrier: `EvalCase` never propagates `cse` into arms.
      return EvalCase(static_cast<const PhysicalCaseExpr&>(expr), state, chunk,
                      out, ctx);

    case PhysicalExprKind::COALESCE:
      // Hard CSE barrier: `EvalCoalesce` never propagates `cse` into arms.
      return EvalCoalesce(static_cast<const PhysicalCoalesceExpr&>(expr), state,
                          chunk, out, ctx);

    case PhysicalExprKind::SCALAR_FUNC: {
      const auto& sf = static_cast<const PhysicalScalarFuncExpr&>(expr);
      if (sf.func == nullptr || sf.func->eval == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PhysicalScalarFuncExpr missing ScalarFunction descriptor");
      }
      if (sf.args.size() < sf.func->min_args ||
          sf.args.size() > sf.func->max_args) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "PhysicalScalarFuncExpr argument count mismatch");
      }

      const size_t count = chunk.size();
      if (count == 0) {
        out->Reset(0);
        return Status::Ok();
      }

      ChildVecReleaseGuard release_guard{&state->child_vecs};
      CsePlan* arg_cse =
          (sf.func->volatility == FunctionVolatility::VOLATILE) ? nullptr : cse;
      bool all_const = true;
      for (size_t i = 0; i < sf.args.size(); ++i) {
        const auto& arg_expr = sf.args[i];
        if (arg_expr == nullptr || i >= state->children.size() ||
            state->children[i] == nullptr) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "PhysicalScalarFuncExpr encountered null argument");
        }
        Status st = EvaluateNode(*arg_expr, state->children[i].get(), chunk,
                                 &state->child_vecs[i], ctx, arg_cse);
        if (!st.ok()) {
          return st;
        }
        all_const &=
            (state->child_vecs[i].vector_type() == VectorType::CONSTANT);
      }

      // Never allow `VOLATILE` scalar functions (`nextval`, `random`, etc.) to
      // collapse a multi-row chunk into a single `CONSTANT` result.
      if (sf.func->volatility == FunctionVolatility::VOLATILE) {
        all_const = false;
      }

      FunctionContext fctx =
          (ctx != nullptr) ? ctx->AsFunctionContext() : FunctionContext{};
      fctx.jsonpath_cache = &state->jsonpath_cache;
      fctx.prepared_geom_cache = &state->prepared_geom_cache;
      return sf.func->eval(sf.return_type, state->child_vecs, all_const, count,
                           out, &fctx);
    }

    case PhysicalExprKind::SUBQUERY: {
      const auto& sub = static_cast<const PhysicalSubqueryExpr&>(expr);
      const bool needs_test = (sub.sub_kind == SubqueryKind::IN_SUBQUERY ||
                               sub.sub_kind == SubqueryKind::ANY_SUBQUERY ||
                               sub.sub_kind == SubqueryKind::ALL_SUBQUERY);
      if (needs_test && chunk.size() > 0 && sub.test_expr != nullptr &&
          !state->children.empty() && state->children[0] != nullptr) {
        ChildVecReleaseGuard release_guard{&state->child_vecs};
        Vector& test_vec = state->child_vecs[0];
        // Hard CSE barrier: never propagate `cse` inside `SUBQUERY`.
        Status st = EvaluateNode(*sub.test_expr, state->children[0].get(),
                                 chunk, &test_vec, ctx, nullptr);
        if (!st.ok()) {
          return st;
        }
        return expr_detail::EvalSubquery(sub, chunk, out, ctx, &test_vec);
      }
      return expr_detail::EvalSubquery(sub, chunk, out, ctx);
    }

    case PhysicalExprKind::JSON_EXPR:
      return expr_detail::EvalJsonExpr(
          static_cast<const PhysicalJsonExpr&>(expr), state, chunk, out, ctx);
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "ExpressionExecutor: unknown PhysicalExprKind");
}

}  // namespace rocksql::expr_detail
