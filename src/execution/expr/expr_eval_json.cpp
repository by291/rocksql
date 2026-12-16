// =============================================================================
// execution/expr/expr_eval_json.cpp — Vectorized & Lazy SQL/JSON Query Eval
// =============================================================================
//
// Evaluates first-class `PhysicalJsonExpr` (`JSON_EXISTS`, `JSON_VALUE`,
// `JSON_QUERY`) with:
//   - Zero-copy Binary JSONB context fast path and PG 17-faithful `FORMAT JSON`
//     parsing (`22032` / `22021` raised prior to `ON ERROR` handling).
//   - Lock-free 1-slot `ExpressionState::jsonpath_cache` reuse across rows and
//     chunks (supporting literals, `$n` parameters, and dynamic `jsonpath`
//     columns seamlessly).
//   - Constant-hoisted `PASSING` variable assembly (`BuildBinaryJsonbObject`).
//   - Strict row-masked lazy evaluation of `DEFAULT <expr>` on `ON EMPTY` and
//     `ON ERROR` via `DataChunk::Slice`, ensuring untaken branches (such as
//     `DEFAULT (1/0)`) are never evaluated.
// =============================================================================

#include "execution/expr/expr_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/expr_enums.hpp"
#include "common/base/status.hpp"
#include "common/types/jsonb_utils.hpp"
#include "common/types/jsonpath.hpp"
#include "common/types/sql_json_convert.hpp"
#include "common/types/timezone.hpp"
#include "common/types/value.hpp"

namespace rocksql::expr_detail {
namespace {

struct JsonChildReleaseGuard {
  std::vector<Vector>* vecs = nullptr;
  ExpressionState* state = nullptr;

  ~JsonChildReleaseGuard() {
    if (state != nullptr) {
      state->match_chunk.Clear();
    }
    if (vecs != nullptr) {
      for (Vector& v : *vecs) {
        v.ReleaseSharedRef();
      }
    }
  }
};

bool IsExecContextCancelled(const void* p) noexcept {
  const auto* ctx = static_cast<const ExecContext*>(p);
  return ctx != nullptr && !ctx->CheckCancelled().ok();
}

bool IsHardInterruptError(const Status& st) noexcept {
  return st.sql_state() == SqlState::QUERY_CANCELED ||
         st.sql_state() == SqlState::ADMIN_SHUTDOWN ||
         st.sql_state() == SqlState::OUT_OF_MEMORY;
}

// Builds a Binary JSONB object encoding all `PASSING` arguments for row `row`.
Result<std::string> BuildPassingVarsForRow(
    const std::vector<PhysicalJsonPassingArg>& passing,
    const std::vector<Vector>& child_vecs, size_t row, const TimeZoneSpec* tz) {
  std::vector<std::string> owned_vals;
  owned_vals.reserve(passing.size());

  for (size_t i = 0; i < passing.size(); ++i) {
    const Vector& pv = child_vecs[2u + i];
    if (pv.IsNull(row)) {
      auto null_bin = jsonb::ValueToJsonbBinary(Value::Null(), tz);
      if (!null_bin.ok()) {
        return null_bin.status();
      }
      owned_vals.push_back(std::move(null_bin).value());
      continue;
    }

    auto bin_res = sql_json::CoerceJsonInputToBinary(
        pv.GetValue(row), passing[i].format,
        /*check_unique_keys=*/false, /*is_context_item=*/false, tz);
    if (!bin_res.ok()) {
      return bin_res.status();
    }
    owned_vals.push_back(std::move(bin_res).value());
  }

  std::vector<std::pair<std::string_view, std::string_view>> views;
  views.reserve(passing.size());
  for (size_t i = 0; i < passing.size(); ++i) {
    views.emplace_back(passing[i].name, owned_vals[i]);
  }

  return jsonb::BuildBinaryJsonbObject(views, /*check_unique_keys=*/false);
}

// Converts an `EMPTY ARRAY` (`[]`) or `EMPTY OBJECT` (`{}`) fallback into the
// `JSON_QUERY` target `return_type`.
Result<Value> MakeEmptyContainerValue(bool is_array,
                                      const LogicalType& target_type,
                                      const TimeZoneSpec* tz) {
  auto bin_res = is_array ? jsonb::BuildBinaryJsonbArray({})
                          : jsonb::BuildBinaryJsonbObject({}, false);
  if (!bin_res.ok()) {
    return bin_res.status();
  }

  jsonpath::JsonPathQueryResult synth;
  synth.outcome = jsonpath::JsonPathOutcome::FOUND;
  synth.items_jsonb.push_back(std::move(bin_res).value());

  const auto step = sql_json::ConvertJsonQueryResult(
      synth, target_type, JsonWrapperKind::NONE, JsonQuotesKind::KEEP, tz);
  if (step.outcome == sql_json::SqlJsonStepOutcome::ERROR) {
    return step.error;
  }
  return step.value;
}

}  // namespace

Status EvalJsonExpr(const PhysicalJsonExpr& je, ExpressionState* state,
                    const DataChunk& chunk, Vector* out,
                    const ExecContext* ctx) {
  const size_t count = chunk.size();
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  const size_t passing_count = je.passing.size();
  const size_t empty_slot = 2u + passing_count;
  const size_t error_slot = 2u + passing_count + 1u;
  if (je.context_expr == nullptr || je.path_expr == nullptr ||
      state->children.size() < error_slot + 1u ||
      state->children[0] == nullptr || state->children[1] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalJsonExpr missing context, path, or state");
  }

  JsonChildReleaseGuard guard{&state->child_vecs, state};

  // Step 1: Evaluate `context_expr`, `path_expr`, and `PASSING` expressions
  // once for the chunk (hard CSE barrier: never pass `cse`).
  if (Status st = EvaluateNode(*je.context_expr, state->children[0].get(),
                               chunk, &state->child_vecs[0], ctx, nullptr);
      !st.ok()) {
    return st;
  }
  if (Status st = EvaluateNode(*je.path_expr, state->children[1].get(), chunk,
                               &state->child_vecs[1], ctx, nullptr);
      !st.ok()) {
    return st;
  }

  bool all_passing_const = true;
  for (size_t i = 0; i < passing_count; ++i) {
    const size_t slot = 2u + i;
    if (je.passing[i].expr == nullptr || state->children[slot] == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "PhysicalJsonExpr missing PASSING expression");
    }
    if (Status st = EvaluateNode(*je.passing[i].expr,
                                 state->children[slot].get(), chunk,
                                 &state->child_vecs[slot], ctx, nullptr);
        !st.ok()) {
      return st;
    }
    all_passing_const &=
        (state->child_vecs[slot].vector_type() == VectorType::CONSTANT);
  }

  const TimeZoneSpec* tz =
      (ctx != nullptr) ? ctx->TimeZone() : UtcTimeZone().get();

  // Pre-build `vars_jsonb` once per chunk when all `PASSING` args are constant.
  std::string const_vars_bin;
  bool has_const_vars = false;
  if (passing_count > 0 && all_passing_const) {
    auto vars_res =
        BuildPassingVarsForRow(je.passing, state->child_vecs, /*row=*/0, tz);
    if (!vars_res.ok()) {
      return vars_res.status();
    }
    const_vars_bin = std::move(vars_res).value();
    has_const_vars = true;
  }

  const Vector& ctx_vec = state->child_vecs[0];
  const Vector& path_vec = state->child_vecs[1];

  out->Reset(count);

  std::vector<uint32_t> empty_rows;
  std::vector<uint32_t> error_rows;
  std::string owned_ctx_bin;
  std::string row_vars_bin;

  // Step 2: Evaluate SQL/JSON path per row, recording rows that require lazy
  // `DEFAULT <expr>` evaluation for `ON EMPTY` or `ON ERROR`.
  for (size_t r = 0; r < count; ++r) {
    if (ctx != nullptr && (r & 63u) == 0u) {
      if (Status cst = ctx->CheckCancelled(); !cst.ok()) {
        return cst;
      }
    }

    // Strict NULL propagation for `context_expr` and `path_expr` per SQL:2023.
    if (ctx_vec.IsNull(r) || path_vec.IsNull(r)) {
      out->SetNull(r);
      continue;
    }

    // Parse/coerce `context_expr` BEFORE path evaluation: per PostgreSQL 17,
    // malformed `TEXT`/`BYTEA FORMAT JSON` context raises `22032` / `22021`
    // unconditionally and is NOT swallowed by `ON ERROR`.
    std::string_view ctx_bin;
    if (ctx_vec.type().id == TypeId::JSONB) {
      ctx_bin = ctx_vec.GetJsonb(r);
    } else {
      auto bin_res = sql_json::CoerceJsonInputToBinary(
          ctx_vec.GetValue(r), je.context_format,
          /*check_unique_keys=*/false, /*is_context_item=*/true, tz);
      if (!bin_res.ok()) {
        return bin_res.status();
      }
      owned_ctx_bin = std::move(bin_res).value();
      ctx_bin = owned_ctx_bin;
    }

    auto compiled_res =
        state->jsonpath_cache.GetOrCompile(path_vec.GetJsonpath(r));
    if (!compiled_res.ok()) {
      return compiled_res.status();
    }
    const jsonpath::CompiledJsonPath& compiled = *compiled_res.value();

    std::string_view vars_bin;
    if (passing_count > 0) {
      if (has_const_vars) {
        vars_bin = const_vars_bin;
      } else {
        auto vars_res =
            BuildPassingVarsForRow(je.passing, state->child_vecs, r, tz);
        if (!vars_res.ok()) {
          return vars_res.status();
        }
        row_vars_bin = std::move(vars_res).value();
        vars_bin = row_vars_bin;
      }
    }

    jsonpath::JsonPathEvalOptions opts;
    opts.vars_jsonb = vars_bin;
    opts.silent = false;
    opts.use_tz = true;
    opts.tz = tz;
    if (ctx != nullptr) {
      opts.is_cancelled = &IsExecContextCancelled;
      opts.cancel_ctx = ctx;
    }

    if (je.op == JsonQueryOp::EXISTS) {
      auto ex_res = jsonpath::EvalJsonPathExists(ctx_bin, compiled, opts);
      if (ex_res.ok()) {
        out->SetBool(r, ex_res.value());
        continue;
      }
      if (IsHardInterruptError(ex_res.status())) {
        return ex_res.status();
      }
      switch (je.on_error) {
        case JsonBehaviorKind::FALSE_VAL:
          out->SetBool(r, false);
          break;
        case JsonBehaviorKind::TRUE_VAL:
          out->SetBool(r, true);
          break;
        case JsonBehaviorKind::UNKNOWN_VAL:
        case JsonBehaviorKind::NULL_VAL:
        case JsonBehaviorKind::UNSPEC:
          out->SetNull(r);
          break;
        case JsonBehaviorKind::ERROR_VAL:
          return ex_res.status();
        default:
          return ex_res.status();
      }
      continue;
    }

    // `JSON_VALUE` or `JSON_QUERY`
    const jsonpath::JsonPathQueryResult qres =
        jsonpath::EvalJsonPathQueryCore(ctx_bin, compiled, opts);

    const sql_json::SqlJsonEvalStep step =
        (je.op == JsonQueryOp::VALUE)
            ? sql_json::ConvertJsonValueResult(qres, je.return_type, tz)
            : sql_json::ConvertJsonQueryResult(qres, je.return_type, je.wrapper,
                                               je.quotes, tz);

    if (step.outcome == sql_json::SqlJsonStepOutcome::VALUE) {
      if (step.value.IsNull()) {
        out->SetNull(r);
      } else {
        out->SetValue(r, step.value);
      }
      continue;
    }

    const bool is_empty = (step.outcome == sql_json::SqlJsonStepOutcome::EMPTY);
    if (!is_empty && IsHardInterruptError(step.error)) {
      return step.error;
    }

    const JsonBehaviorKind beh = is_empty ? je.on_empty : je.on_error;
    switch (beh) {
      case JsonBehaviorKind::UNSPEC:
      case JsonBehaviorKind::NULL_VAL:
        out->SetNull(r);
        break;
      case JsonBehaviorKind::ERROR_VAL:
        if (is_empty) {
          return Status::Error(SqlState::NO_SQL_JSON_ITEM, "no SQL/JSON item");
        }
        return step.error;
      case JsonBehaviorKind::EMPTY_ARRAY: {
        auto arr_val =
            MakeEmptyContainerValue(/*is_array=*/true, je.return_type, tz);
        if (!arr_val.ok()) {
          return arr_val.status();
        }
        out->SetValue(r, arr_val.value());
        break;
      }
      case JsonBehaviorKind::EMPTY_OBJECT: {
        auto obj_val =
            MakeEmptyContainerValue(/*is_array=*/false, je.return_type, tz);
        if (!obj_val.ok()) {
          return obj_val.status();
        }
        out->SetValue(r, obj_val.value());
        break;
      }
      case JsonBehaviorKind::DEFAULT_EXPR:
        if (is_empty) {
          empty_rows.push_back(static_cast<uint32_t>(r));
        } else {
          error_rows.push_back(static_cast<uint32_t>(r));
        }
        break;
      default:
        out->SetNull(r);
        break;
    }
  }

  // Step 3: Lazy row-masked evaluation of `DEFAULT <expr>` branches.
  auto eval_lazy_default = [&](const PhysicalExpr* def_expr, size_t slot,
                               const std::vector<uint32_t>& rows) -> Status {
    if (rows.empty()) {
      return Status::Ok();
    }
    if (def_expr == nullptr || state->children[slot] == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "PhysicalJsonExpr missing DEFAULT expression");
    }

    Vector& res_vec = state->child_vecs[slot];
    if (rows.size() == count) {
      Status st = EvaluateNode(*def_expr, state->children[slot].get(), chunk,
                               &res_vec, ctx, nullptr);
      if (!st.ok()) {
        return st;
      }
      for (size_t k = 0; k < count; ++k) {
        out->CopySlotFrom(k, res_vec, k);
      }
      return Status::Ok();
    }

    state->match_sel.indices = rows;
    state->match_chunk = chunk;
    state->match_chunk.Slice(state->match_sel, rows.size());

    Status st = EvaluateNode(*def_expr, state->children[slot].get(),
                             state->match_chunk, &res_vec, ctx, nullptr);
    if (!st.ok()) {
      state->match_chunk.Clear();
      return st;
    }
    for (size_t k = 0; k < rows.size(); ++k) {
      out->CopySlotFrom(rows[k], res_vec, k);
    }
    state->match_chunk.Clear();
    return Status::Ok();
  };

  if (Status st = eval_lazy_default(je.on_empty_expr.get(), empty_slot,
                                    empty_rows);
      !st.ok()) {
    return st;
  }
  if (Status st = eval_lazy_default(je.on_error_expr.get(), error_slot,
                                    error_rows);
      !st.ok()) {
    return st;
  }

  return Status::Ok();
}

}  // namespace rocksql::expr_detail
