// =============================================================================
// function/builtins/jsonpath.cpp — PostgreSQL SQL/JSON Path Built-In Functions
// =============================================================================
//
// Self-contained metadata, type/schema resolution, and zero-lock cached
// execution for all 10 PostgreSQL 16/17 `jsonb_path_*` built-in functions:
//
//   Scalar functions (8):
//     - `jsonb_path_exists(target, path [, vars [, silent]])`      -> BOOLEAN
//     - `jsonb_path_exists_tz(target, path [, vars [, silent]])`   -> BOOLEAN
//     - `jsonb_path_match(target, path [, vars [, silent]])`       -> BOOLEAN
//     - `jsonb_path_match_tz(target, path [, vars [, silent]])`    -> BOOLEAN
//     - `jsonb_path_query_array(target, path [, vars [, silent]])` -> JSONB
//     - `jsonb_path_query_array_tz(...)`                           -> JSONB
//     - `jsonb_path_query_first(target, path [, vars [, silent]])` -> JSONB
//     - `jsonb_path_query_first_tz(...)`                           -> JSONB
//
//   Table-valued / set-returning functions (2, supporting LATERAL + ORDINALITY):
//     - `jsonb_path_query(target, path [, vars [, silent]])`       -> SETOF JSONB
//     - `jsonb_path_query_tz(target, path [, vars [, silent]])`    -> SETOF JSONB
//
// Semantics & Volatility:
//   - Non-`_tz` functions are `FunctionVolatility::IMMUTABLE` (`use_tz = false`):
//     timezone-dependent `.datetime()` operations fail with SQLSTATE `22007`.
//   - `_tz` functions are `FunctionVolatility::STABLE` (`use_tz = true`):
//     session timezone (`ctx->TimeZone()`) applies, and index/generated-column
//     immutability checks reject `_tz` variants with SQLSTATE `42P17`.
//   - All 10 functions are `STRICT` on every provided argument (SQL NULL in
//     `target`, `path`, `vars`, or `silent` returns NULL for scalars and 0 rows
//     for `jsonb_path_query[_tz]`).
//   - Zero-lock path compilation caching reuses `ctx->jsonpath_cache` (owned by
//     `ExpressionState` or `PhysicalTableFuncSource`) across rows.
// =============================================================================

#include "function/builtins/builtin_registration.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "common/obs/session_activity.hpp"
#include "common/types/jsonpath.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/vector.hpp"
#include "function/function_bind.hpp"
#include "function/function_context.hpp"
#include "function/function_registry.hpp"
#include "function/scalar_function.hpp"
#include "function/table_function.hpp"

namespace rocksql::function_detail {
namespace {

// -----------------------------------------------------------------------------
// Shared Pre-Bind Argument Hints & Strict PostgreSQL Argument Coercion
// -----------------------------------------------------------------------------

LogicalType HintJsonPathFuncArgs(
    size_t arg_idx, size_t /*total_args*/,
    const std::vector<BoundArgInfo>& /*bound_so_far*/,
    const LogicalType& /*expected_type*/) noexcept {
  switch (arg_idx) {
    case 0:
      return LogicalType{TypeId::JSONB};
    case 1:
      return LogicalType{TypeId::JSONPATH};
    case 2:
      return LogicalType{TypeId::JSONB};
    case 3:
      return LogicalType{TypeId::BOOLEAN};
    default:
      return LogicalType{TypeId::SQL_NULL};
  }
}

Result<std::vector<BoundArgAction>> ValidateJsonPathFuncArgs(
    std::string_view func_name, const std::vector<BoundArgInfo>& args) {
  if (args.size() < 2 || args.size() > 4) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 2 to 4 arguments, got {}",
                          func_name, args.size());
  }

  auto coerce_arg = [&](const BoundArgInfo& arg,
                        TypeId target_tid) -> Result<BoundArgAction> {
    const LogicalType target{target_tid};
    if (arg.type.id == target_tid) {
      return BoundArgAction::Keep();
    }
    if (arg.type.id == TypeId::SQL_NULL) {
      return BoundArgAction::CastAndPropagate(target, /*allow_widen=*/false);
    }
    if (arg.type.id == TypeId::TEXT && arg.is_string_literal) {
      return BoundArgAction::Cast(target);
    }
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} does not accept argument of type {}",
                          func_name, arg.type.Name());
  };

  std::vector<BoundArgAction> actions;
  actions.reserve(args.size());

  const TypeId expected_tids[4] = {TypeId::JSONB, TypeId::JSONPATH,
                                   TypeId::JSONB, TypeId::BOOLEAN};
  for (size_t i = 0; i < args.size(); ++i) {
    auto act = coerce_arg(args[i], expected_tids[i]);
    if (!act.ok()) {
      return act.status();
    }
    actions.push_back(std::move(act).value());
  }
  return actions;
}

bool CheckJsonPathCancelledCb(const void* raw_act) noexcept {
  if (raw_act == nullptr) {
    return false;
  }
  return !static_cast<const SessionActivity*>(raw_act)->CheckCancelled().ok();
}

jsonpath::JsonPathEvalOptions MakeBaseEvalOptions(bool use_tz,
                                                  const FunctionContext* ctx) {
  jsonpath::JsonPathEvalOptions opts;
  opts.use_tz = use_tz;
  opts.tz = (ctx != nullptr) ? ctx->TimeZone() : UtcTimeZone().get();
  if (ctx != nullptr && ctx->activity != nullptr) {
    opts.is_cancelled = &CheckJsonPathCancelledCb;
    opts.cancel_ctx = ctx->activity;
  }
  return opts;
}

// -----------------------------------------------------------------------------
// Scalar Function Resolvers & Vectorized Evaluators (8 Built-Ins)
// -----------------------------------------------------------------------------

enum class JsonPathScalarKind : uint8_t {
  kExists = 0,
  kMatch = 1,
  kQueryArray = 2,
  kQueryFirst = 3,
};

template <JsonPathScalarKind kKind>
Result<FunctionBindResult> ResolveJsonPathScalar(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  auto actions = ValidateJsonPathFuncArgs(input.func_name, input.args);
  if (!actions.ok()) {
    return actions.status();
  }

  const LogicalType ret_type = (kKind == JsonPathScalarKind::kExists ||
                                kKind == JsonPathScalarKind::kMatch)
                                   ? LogicalType{TypeId::BOOLEAN}
                                   : LogicalType{TypeId::JSONB};

  return FunctionBindResult{
      .return_type = ret_type,
      .arg_actions = std::move(actions).value(),
  };
}

template <JsonPathScalarKind kKind, bool kUseTz>
Status EvalJsonPathScalarRow(std::string_view target_bin,
                             const jsonpath::CompiledJsonPath& compiled,
                             const jsonpath::JsonPathEvalOptions& opts,
                             Vector* out, size_t out_idx, bool set_constant) {
  if constexpr (kKind == JsonPathScalarKind::kExists) {
    auto res = jsonpath::EvalJsonPathExists(target_bin, compiled, opts);
    if (!res.ok()) {
      return res.status();
    }
    if (set_constant) {
      out->SetConstant(Value::MakeBool(res.value()));
    } else {
      out->SetBool(out_idx, res.value());
    }
    return Status::Ok();
  }

  if constexpr (kKind == JsonPathScalarKind::kMatch) {
    auto res = jsonpath::EvalJsonPathMatch(target_bin, compiled, opts);
    if (!res.ok()) {
      return res.status();
    }
    if (!res.value().has_value()) {
      if (set_constant) {
        out->SetConstant(Value::Null(LogicalType{TypeId::BOOLEAN}));
      } else {
        out->SetNull(out_idx);
      }
    } else if (set_constant) {
      out->SetConstant(Value::MakeBool(*res.value()));
    } else {
      out->SetBool(out_idx, *res.value());
    }
    return Status::Ok();
  }

  if constexpr (kKind == JsonPathScalarKind::kQueryArray) {
    auto res = jsonpath::EvalJsonPathQueryArray(target_bin, compiled, opts);
    if (!res.ok()) {
      return res.status();
    }
    if (set_constant) {
      out->SetConstant(Value::MakeJsonb(std::move(res).value()));
    } else {
      out->SetJsonb(out_idx, res.value());
    }
    return Status::Ok();
  }

  if constexpr (kKind == JsonPathScalarKind::kQueryFirst) {
    auto res = jsonpath::EvalJsonPathQueryFirst(target_bin, compiled, opts);
    if (!res.ok()) {
      return res.status();
    }
    if (!res.value().has_value()) {
      if (set_constant) {
        out->SetConstant(Value::Null(LogicalType{TypeId::JSONB}));
      } else {
        out->SetNull(out_idx);
      }
    } else if (set_constant) {
      out->SetConstant(Value::MakeJsonb(std::move(*res.value())));
    } else {
      out->SetJsonb(out_idx, *res.value());
    }
    return Status::Ok();
  }
}

template <JsonPathScalarKind kKind, bool kUseTz>
Status EvalJsonPathScalar(const LogicalType& return_type,
                          const std::vector<Vector>& arg_vecs, bool all_const,
                          size_t count, Vector* out,
                          const FunctionContext* ctx) {
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  const size_t nargs = arg_vecs.size();
  const bool has_vars = (nargs >= 3);
  const bool has_silent = (nargs >= 4);

  jsonpath::JsonPathCompileCache local_cache;
  jsonpath::JsonPathCompileCache* cache =
      (ctx != nullptr && ctx->jsonpath_cache != nullptr) ? ctx->jsonpath_cache
                                                         : &local_cache;

  jsonpath::JsonPathEvalOptions base_opts = MakeBaseEvalOptions(kUseTz, ctx);

  // Constant fast-path: evaluate row 0 once and emit a broadcast `CONSTANT`
  // vector.
  if (all_const) {
    for (size_t a = 0; a < nargs; ++a) {
      if (arg_vecs[a].IsNull(0)) {
        out->SetConstant(Value::Null(return_type));
        return Status::Ok();
      }
    }

    auto compiled = cache->GetOrCompile(arg_vecs[1].GetJsonpath(0));
    if (!compiled.ok()) {
      return compiled.status();
    }

    jsonpath::JsonPathEvalOptions opts = base_opts;
    if (has_vars) {
      opts.vars_jsonb = arg_vecs[2].GetJsonb(0);
    }
    if (has_silent) {
      opts.silent = arg_vecs[3].GetBool(0);
    }

    return EvalJsonPathScalarRow<kKind, kUseTz>(arg_vecs[0].GetJsonb(0),
                                                *compiled.value(), opts, out, 0,
                                                /*set_constant=*/true);
  }

  // Vectorized chunk evaluation with unified formats and constant-path caching.
  UnifiedVectorFormat fmts[4];
  for (size_t a = 0; a < nargs; ++a) {
    arg_vecs[a].ToUnifiedFormat(count, &fmts[a]);
  }
  const auto* target_svs = fmts[0].GetData<std::string_view>();
  const auto* path_svs = fmts[1].GetData<std::string_view>();
  const auto* vars_svs =
      has_vars ? fmts[2].GetData<std::string_view>() : nullptr;
  const auto* silent_u8s = has_silent ? fmts[3].GetData<uint8_t>() : nullptr;

  const bool path_const = (arg_vecs[1].vector_type() == VectorType::CONSTANT);
  std::shared_ptr<const jsonpath::CompiledJsonPath> cached_const_path;

  out->Reset(count);

  for (size_t i = 0; i < count; ++i) {
    const uint32_t ti = fmts[0].get_index(i);
    const uint32_t pi = fmts[1].get_index(i);
    if (!fmts[0].IsValid(ti) || !fmts[1].IsValid(pi)) {
      out->SetNull(i);
      continue;
    }

    jsonpath::JsonPathEvalOptions opts = base_opts;
    if (has_vars) {
      const uint32_t vi = fmts[2].get_index(i);
      if (!fmts[2].IsValid(vi)) {
        out->SetNull(i);
        continue;
      }
      opts.vars_jsonb = vars_svs[vi];
    }
    if (has_silent) {
      const uint32_t si = fmts[3].get_index(i);
      if (!fmts[3].IsValid(si)) {
        out->SetNull(i);
        continue;
      }
      opts.silent = (silent_u8s[si] != 0);
    }

    std::shared_ptr<const jsonpath::CompiledJsonPath> compiled =
        cached_const_path;
    if (compiled == nullptr) {
      auto c_res = cache->GetOrCompile(path_svs[pi]);
      if (!c_res.ok()) {
        return c_res.status();
      }
      compiled = std::move(c_res).value();
      if (path_const) {
        cached_const_path = compiled;
      }
    }

    if (Status st = EvalJsonPathScalarRow<kKind, kUseTz>(
            target_svs[ti], *compiled, opts, out, i, /*set_constant=*/false);
        !st.ok()) {
      return st;
    }
  }

  return Status::Ok();
}

// -----------------------------------------------------------------------------
// Table-Valued Functions (`jsonb_path_query` & `jsonb_path_query_tz`)
// -----------------------------------------------------------------------------

template <bool kUseTz>
Result<TableFuncResolveResult> ResolveJsonbPathQuery(
    const TableFunction& self, const FunctionBindInput& input) {
  auto actions = ValidateJsonPathFuncArgs(input.func_name, input.args);
  if (!actions.ok()) {
    return actions.status();
  }

  TableFuncResolveResult out;
  out.columns.push_back(
      TableFuncColumn{std::string(self.name), LogicalType{TypeId::JSONB}});
  out.arg_actions = std::move(actions).value();
  return out;
}

struct JsonbPathQueryState final : public TableFuncState {
  std::vector<std::string> items;
  size_t cursor = 0;
};

template <bool kUseTz>
Result<std::unique_ptr<TableFuncState>> InitJsonbPathQuery(
    const TableFunction& /*self*/, const std::vector<Value>& args,
    const TableFuncBindData* /*bind_data*/,
    const std::vector<LogicalType>& /*output_types*/,
    const FunctionContext* ctx) {
  auto st = std::make_unique<JsonbPathQueryState>();
  if (args.size() < 2) {
    return std::unique_ptr<TableFuncState>(std::move(st));
  }

  // Strict NULL propagation: any NULL argument yields 0 rows.
  for (const Value& a : args) {
    if (a.IsNull()) {
      return std::unique_ptr<TableFuncState>(std::move(st));
    }
  }

  jsonpath::JsonPathCompileCache local_cache;
  jsonpath::JsonPathCompileCache* cache =
      (ctx != nullptr && ctx->jsonpath_cache != nullptr) ? ctx->jsonpath_cache
                                                         : &local_cache;

  auto compiled = cache->GetOrCompile(args[1].GetJsonpath());
  if (!compiled.ok()) {
    return compiled.status();
  }

  jsonpath::JsonPathEvalOptions opts = MakeBaseEvalOptions(kUseTz, ctx);
  if (args.size() >= 3) {
    opts.vars_jsonb = args[2].GetJsonb();
  }
  if (args.size() >= 4) {
    opts.silent = args[3].GetBool();
  }

  jsonpath::JsonPathQueryResult qr = jsonpath::EvalJsonPathQueryCore(
      args[0].GetJsonb(), *compiled.value(), opts);
  if (qr.outcome == jsonpath::JsonPathOutcome::ERROR) {
    return qr.error_status;
  }

  st->items = std::move(qr.items_jsonb);
  return std::unique_ptr<TableFuncState>(std::move(st));
}

Result<bool> ScanJsonbPathQuery(TableFuncState* raw_state, DataChunk* chunk) {
  auto* st = static_cast<JsonbPathQueryState*>(raw_state);
  if (st->cursor >= st->items.size()) {
    return false;
  }

  const size_t cap = std::min<size_t>(chunk->capacity(), kStandardVectorSize);
  const size_t n = std::min<size_t>(cap, st->items.size() - st->cursor);
  Vector& dst = chunk->data(0);

  for (size_t i = 0; i < n; ++i) {
    dst.SetJsonb(i, st->items[st->cursor++]);
  }

  chunk->SetCardinality(n);
  return true;
}

}  // namespace

// -----------------------------------------------------------------------------
// Registration Entry Point
// -----------------------------------------------------------------------------

void RegisterJsonPathBuiltins(FunctionRegistry& registry) {
  // 1. jsonb_path_exists[_tz]
  registry.RegisterScalar(ScalarFunction{
      .name = "jsonb_path_exists",
      .explain_name = "jsonb_path_exists",
      .aliases = {},
      .min_args = 2,
      .max_args = 4,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintJsonPathFuncArgs,
      .resolve = &ResolveJsonPathScalar<JsonPathScalarKind::kExists>,
      .eval = &EvalJsonPathScalar<JsonPathScalarKind::kExists, false>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "jsonb_path_exists_tz",
      .explain_name = "jsonb_path_exists_tz",
      .aliases = {},
      .min_args = 2,
      .max_args = 4,
      .volatility = FunctionVolatility::STABLE,
      .arg_hint = &HintJsonPathFuncArgs,
      .resolve = &ResolveJsonPathScalar<JsonPathScalarKind::kExists>,
      .eval = &EvalJsonPathScalar<JsonPathScalarKind::kExists, true>,
      .is_strict = true,
  });

  // 2. jsonb_path_match[_tz]
  registry.RegisterScalar(ScalarFunction{
      .name = "jsonb_path_match",
      .explain_name = "jsonb_path_match",
      .aliases = {},
      .min_args = 2,
      .max_args = 4,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintJsonPathFuncArgs,
      .resolve = &ResolveJsonPathScalar<JsonPathScalarKind::kMatch>,
      .eval = &EvalJsonPathScalar<JsonPathScalarKind::kMatch, false>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "jsonb_path_match_tz",
      .explain_name = "jsonb_path_match_tz",
      .aliases = {},
      .min_args = 2,
      .max_args = 4,
      .volatility = FunctionVolatility::STABLE,
      .arg_hint = &HintJsonPathFuncArgs,
      .resolve = &ResolveJsonPathScalar<JsonPathScalarKind::kMatch>,
      .eval = &EvalJsonPathScalar<JsonPathScalarKind::kMatch, true>,
      .is_strict = true,
  });

  // 3. jsonb_path_query_array[_tz]
  registry.RegisterScalar(ScalarFunction{
      .name = "jsonb_path_query_array",
      .explain_name = "jsonb_path_query_array",
      .aliases = {},
      .min_args = 2,
      .max_args = 4,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintJsonPathFuncArgs,
      .resolve = &ResolveJsonPathScalar<JsonPathScalarKind::kQueryArray>,
      .eval = &EvalJsonPathScalar<JsonPathScalarKind::kQueryArray, false>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "jsonb_path_query_array_tz",
      .explain_name = "jsonb_path_query_array_tz",
      .aliases = {},
      .min_args = 2,
      .max_args = 4,
      .volatility = FunctionVolatility::STABLE,
      .arg_hint = &HintJsonPathFuncArgs,
      .resolve = &ResolveJsonPathScalar<JsonPathScalarKind::kQueryArray>,
      .eval = &EvalJsonPathScalar<JsonPathScalarKind::kQueryArray, true>,
      .is_strict = true,
  });

  // 4. jsonb_path_query_first[_tz]
  registry.RegisterScalar(ScalarFunction{
      .name = "jsonb_path_query_first",
      .explain_name = "jsonb_path_query_first",
      .aliases = {},
      .min_args = 2,
      .max_args = 4,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintJsonPathFuncArgs,
      .resolve = &ResolveJsonPathScalar<JsonPathScalarKind::kQueryFirst>,
      .eval = &EvalJsonPathScalar<JsonPathScalarKind::kQueryFirst, false>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "jsonb_path_query_first_tz",
      .explain_name = "jsonb_path_query_first_tz",
      .aliases = {},
      .min_args = 2,
      .max_args = 4,
      .volatility = FunctionVolatility::STABLE,
      .arg_hint = &HintJsonPathFuncArgs,
      .resolve = &ResolveJsonPathScalar<JsonPathScalarKind::kQueryFirst>,
      .eval = &EvalJsonPathScalar<JsonPathScalarKind::kQueryFirst, true>,
      .is_strict = true,
  });

  // 5. jsonb_path_query[_tz] (Set-Returning TableFunctions)
  registry.RegisterTable(TableFunction{
      .name = "jsonb_path_query",
      .aliases = {},
      .min_args = 2,
      .max_args = 4,
      .arg_hint = &HintJsonPathFuncArgs,
      .resolve = &ResolveJsonbPathQuery<false>,
      .init = &InitJsonbPathQuery<false>,
      .scan = &ScanJsonbPathQuery,
      .accepts_coldeflist = false,
  });

  registry.RegisterTable(TableFunction{
      .name = "jsonb_path_query_tz",
      .aliases = {},
      .min_args = 2,
      .max_args = 4,
      .arg_hint = &HintJsonPathFuncArgs,
      .resolve = &ResolveJsonbPathQuery<true>,
      .init = &InitJsonbPathQuery<true>,
      .scan = &ScanJsonbPathQuery,
      .accepts_coldeflist = false,
  });
}

}  // namespace rocksql::function_detail
