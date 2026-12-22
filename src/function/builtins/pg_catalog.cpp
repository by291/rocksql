// =============================================================================
// function/builtins/pg_catalog.cpp — Built-In PostgreSQL Metadata & Control
// =============================================================================
//
// Self-contained metadata, type resolution, and vectorized evaluation for
// PostgreSQL catalog introspection, session metadata, backend control, and
// engine diagnostic functions (`current_schema`, `current_schemas`,
// `current_database`, `version`, `pg_get_userbyid`, `pg_table_is_visible`,
// `format_type`, `pg_get_expr`, `pg_get_constraintdef`, `pg_get_viewdef`,
// `pg_partition_ancestors`, `pg_get_partkeydef`,
// `pg_get_partition_constraintdef`, `pg_get_statisticsobjdef_columns`,
// `pg_get_indexdef`, `pg_relation_is_publishable`, `col_description`,
// `obj_description`, `shobj_description`, `pg_table_size`, `pg_relation_size`,
// `pg_total_relation_size`, `pg_indexes_size`, `pg_size_pretty`,
// `pg_backend_pid`, `pg_cancel_backend`, `pg_terminate_backend`, `pg_sleep`,
// `rocksql_dump_diagnostics`).
// =============================================================================

#include "function/builtins/builtin_registration.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/pg_catalog_virtual.hpp"
#include "common/base/status.hpp"
#include "common/base/text_utils.hpp"
#include "common/obs/flight_recorder.hpp"
#include "common/obs/session_activity.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/vector.hpp"
#include "function/cagg_refresh_provider.hpp"
#include "function/eval_helpers.hpp"
#include "function/function_bind.hpp"
#include "function/function_context.hpp"
#include "function/function_registry.hpp"
#include "function/scalar_function.hpp"
#include "notify/notification_broker.hpp"

namespace rocksql::function_detail {
namespace {

constexpr std::string_view kDbRockSql = "rocksql";
constexpr std::string_view kPgVersion = "PostgreSQL 16.0 (RockSQL 0.2.0)";

// -----------------------------------------------------------------------------
// Argument Hints & Signature Resolvers
// -----------------------------------------------------------------------------

LogicalType HintFormatType(size_t arg_idx, size_t /*total_args*/,
                           const std::vector<BoundArgInfo>& /*bound_so_far*/,
                           const LogicalType& /*expected_type*/) noexcept {
  return (arg_idx == 0) ? LogicalType{TypeId::INT8} : LogicalType{TypeId::INT4};
}

LogicalType HintPgGetExpr(size_t arg_idx, size_t /*total_args*/,
                          const std::vector<BoundArgInfo>& /*bound_so_far*/,
                          const LogicalType& /*expected_type*/) noexcept {
  if (arg_idx == 0) {
    return LogicalType{TypeId::TEXT};
  }
  if (arg_idx == 1) {
    return LogicalType{TypeId::INT8};
  }
  return LogicalType{TypeId::BOOLEAN};
}

LogicalType HintPgGetIndexDef(size_t arg_idx, size_t /*total_args*/,
                              const std::vector<BoundArgInfo>& /*bound_so_far*/,
                              const LogicalType& /*expected_type*/) noexcept {
  if (arg_idx == 0) {
    return LogicalType{TypeId::INT8};
  }
  if (arg_idx == 1) {
    return LogicalType{TypeId::INT4};
  }
  return LogicalType{TypeId::BOOLEAN};
}

LogicalType HintOidAndOptBool(size_t arg_idx, size_t /*total_args*/,
                              const std::vector<BoundArgInfo>& /*bound_so_far*/,
                              const LogicalType& /*expected_type*/) noexcept {
  return (arg_idx == 0) ? LogicalType{TypeId::INT8}
                        : LogicalType{TypeId::BOOLEAN};
}

LogicalType HintViewDefArgs(size_t arg_idx, size_t /*total_args*/,
                            const std::vector<BoundArgInfo>& /*bound_so_far*/,
                            const LogicalType& /*expected_type*/) noexcept {
  return (arg_idx == 1) ? LogicalType{TypeId::BOOLEAN}
                        : LogicalType{TypeId::INVALID};
}

Result<FunctionBindResult> ResolveCurrentSchemas(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() != 1) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function current_schemas expects 1 argument, got {}",
                          input.args.size());
  }

  auto arg_res = CheckBoolArg(input.func_name, input.args[0]);
  if (!arg_res.ok()) {
    return arg_res.status();
  }

  return FunctionBindResult{
      .return_type = LogicalType::Array(LogicalType{TypeId::TEXT}),
      .arg_actions = {std::move(arg_res.value())},
  };
}

Result<FunctionBindResult> ResolveFormatType(const ScalarFunction& /*self*/,
                                             const FunctionBindInput& input) {
  if (input.args.size() != 2) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function format_type expects 2 arguments, got {}",
                          input.args.size());
  }

  auto oid_res =
      CheckIntArg(input.func_name, input.args[0], LogicalType{TypeId::INT8});
  if (!oid_res.ok()) {
    return oid_res.status();
  }
  auto mod_res =
      CheckIntArg(input.func_name, input.args[1], LogicalType{TypeId::INT4});
  if (!mod_res.ok()) {
    return mod_res.status();
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::TEXT},
      .arg_actions = {std::move(oid_res.value()), std::move(mod_res.value())},
  };
}

Result<FunctionBindResult> ResolvePgGetExpr(const ScalarFunction& /*self*/,
                                            const FunctionBindInput& input) {
  if (input.args.size() < 2 || input.args.size() > 3) {
    return Status::Errorf(
        SqlState::UNDEFINED_FUNCTION,
        "function pg_get_expr expects 2 or 3 arguments, got {}",
        input.args.size());
  }

  auto expr_res = CheckTextArg(input.func_name, input.args[0]);
  if (!expr_res.ok()) {
    return expr_res.status();
  }
  auto rel_res =
      CheckIntArg(input.func_name, input.args[1], LogicalType{TypeId::INT8});
  if (!rel_res.ok()) {
    return rel_res.status();
  }

  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());
  actions.push_back(std::move(expr_res.value()));
  actions.push_back(std::move(rel_res.value()));

  if (input.args.size() == 3) {
    auto pretty_res = CheckBoolArg(input.func_name, input.args[2]);
    if (!pretty_res.ok()) {
      return pretty_res.status();
    }
    actions.push_back(std::move(pretty_res.value()));
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::TEXT},
      .arg_actions = std::move(actions),
  };
}

Result<FunctionBindResult> ResolvePgGetIndexDef(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.empty() || input.args.size() > 3) {
    return Status::Errorf(
        SqlState::UNDEFINED_FUNCTION,
        "function pg_get_indexdef expects 1 to 3 arguments, got {}",
        input.args.size());
  }

  auto oid_res =
      CheckIntArg(input.func_name, input.args[0], LogicalType{TypeId::INT8});
  if (!oid_res.ok()) {
    return oid_res.status();
  }

  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());
  actions.push_back(std::move(oid_res.value()));

  if (input.args.size() >= 2) {
    auto col_res =
        CheckIntArg(input.func_name, input.args[1], LogicalType{TypeId::INT4});
    if (!col_res.ok()) {
      return col_res.status();
    }
    actions.push_back(std::move(col_res.value()));
  }
  if (input.args.size() == 3) {
    auto pretty_res = CheckBoolArg(input.func_name, input.args[2]);
    if (!pretty_res.ok()) {
      return pretty_res.status();
    }
    actions.push_back(std::move(pretty_res.value()));
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::TEXT},
      .arg_actions = std::move(actions),
  };
}

Result<FunctionBindResult> ResolvePgGetConstraintDef(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.empty() || input.args.size() > 2) {
    return Status::Errorf(
        SqlState::UNDEFINED_FUNCTION,
        "function pg_get_constraintdef expects 1 or 2 arguments, got {}",
        input.args.size());
  }

  auto oid_res =
      CheckIntArg(input.func_name, input.args[0], LogicalType{TypeId::INT8});
  if (!oid_res.ok()) {
    return oid_res.status();
  }

  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());
  actions.push_back(std::move(oid_res.value()));

  if (input.args.size() == 2) {
    auto pretty_res = CheckBoolArg(input.func_name, input.args[1]);
    if (!pretty_res.ok()) {
      return pretty_res.status();
    }
    actions.push_back(std::move(pretty_res.value()));
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::TEXT},
      .arg_actions = std::move(actions),
  };
}

Result<FunctionBindResult> ResolvePgGetViewDef(const ScalarFunction& /*self*/,
                                               const FunctionBindInput& input) {
  if (input.args.empty() || input.args.size() > 2) {
    return Status::Errorf(
        SqlState::UNDEFINED_FUNCTION,
        "function pg_get_viewdef expects 1 or 2 arguments, got {}",
        input.args.size());
  }

  const TypeId tid = input.args[0].type.id;
  BoundArgAction target_action = BoundArgAction::Keep();
  if (tid == TypeId::INT4 || tid == TypeId::INT8 || tid == TypeId::SQL_NULL) {
    target_action = BoundArgAction::Cast(LogicalType{TypeId::INT8});
  } else if (tid != TypeId::TEXT) {
    return Status::Errorf(
        SqlState::UNDEFINED_FUNCTION,
        "function pg_get_viewdef argument 1 must be oid/regclass or text, not "
        "type {}",
        input.args[0].type.Name());
  }

  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());
  actions.push_back(std::move(target_action));

  if (input.args.size() == 2) {
    auto pretty_res = CheckBoolArg(input.func_name, input.args[1]);
    if (!pretty_res.ok()) {
      return pretty_res.status();
    }
    actions.push_back(std::move(pretty_res.value()));
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::TEXT},
      .arg_actions = std::move(actions),
  };
}

Result<FunctionBindResult> ResolveZeroArgInt4(const ScalarFunction& /*self*/,
                                              const FunctionBindInput& input) {
  if (!input.args.empty()) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {}() expects 0 arguments, got {}",
                          input.func_name, input.args.size());
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::INT4},
  };
}

Result<FunctionBindResult> ResolveUnaryInt4ToBool(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() != 1) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 1 argument, got {}",
                          input.func_name, input.args.size());
  }

  auto pid_res =
      CheckIntArg(input.func_name, input.args[0], LogicalType{TypeId::INT4});
  if (!pid_res.ok()) {
    return pid_res.status();
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::BOOLEAN},
      .arg_actions = {std::move(pid_res.value())},
  };
}

Result<FunctionBindResult> ResolveUnaryFloat8ToText(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() != 1) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 1 argument, got {}",
                          input.func_name, input.args.size());
  }

  const BoundArgInfo& arg = input.args[0];
  const bool is_str_lit =
      (arg.type.id == TypeId::TEXT && arg.is_string_literal);
  if (!is_str_lit && !arg.type.IsNumeric() && arg.type.id != TypeId::SQL_NULL) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} argument has incompatible type {}",
                          input.func_name, arg.type.Name());
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::TEXT},
      .arg_actions = {BoundArgAction::Cast(LogicalType{TypeId::FLOAT8})},
  };
}

LogicalType HintOidAndOptText(size_t arg_idx, size_t /*total_args*/,
                              const std::vector<BoundArgInfo>& /*bound_so_far*/,
                              const LogicalType& /*expected_type*/) noexcept {
  return (arg_idx == 0) ? LogicalType{TypeId::INT8} : LogicalType{TypeId::TEXT};
}

Result<FunctionBindResult> ResolveColDescription(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() != 2) {
    return Status::Errorf(
        SqlState::UNDEFINED_FUNCTION,
        "function col_description expects 2 arguments, got {}",
        input.args.size());
  }

  auto oid_res =
      CheckIntArg(input.func_name, input.args[0], LogicalType{TypeId::INT8});
  if (!oid_res.ok()) {
    return oid_res.status();
  }
  auto attnum_res =
      CheckIntArg(input.func_name, input.args[1], LogicalType{TypeId::INT4});
  if (!attnum_res.ok()) {
    return attnum_res.status();
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::TEXT},
      .arg_actions = {std::move(oid_res.value()),
                      std::move(attnum_res.value())},
  };
}

Result<FunctionBindResult> ResolveObjDescription(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.empty() || input.args.size() > 2) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 1 or 2 arguments, got {}",
                          input.func_name, input.args.size());
  }

  auto oid_res =
      CheckIntArg(input.func_name, input.args[0], LogicalType{TypeId::INT8});
  if (!oid_res.ok()) {
    return oid_res.status();
  }

  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());
  actions.push_back(std::move(oid_res.value()));

  if (input.args.size() == 2) {
    auto cat_res = CheckTextArg(input.func_name, input.args[1]);
    if (!cat_res.ok()) {
      return cat_res.status();
    }
    actions.push_back(std::move(cat_res.value()));
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::TEXT},
      .arg_actions = std::move(actions),
  };
}

Result<FunctionBindResult> ResolvePgRelationSize(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.empty() || input.args.size() > 2) {
    return Status::Errorf(
        SqlState::UNDEFINED_FUNCTION,
        "function pg_relation_size expects 1 or 2 arguments, got {}",
        input.args.size());
  }

  auto oid_res =
      CheckIntArg(input.func_name, input.args[0], LogicalType{TypeId::INT8});
  if (!oid_res.ok()) {
    return oid_res.status();
  }

  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());
  actions.push_back(std::move(oid_res.value()));

  if (input.args.size() == 2) {
    auto fork_res = CheckTextArg(input.func_name, input.args[1]);
    if (!fork_res.ok()) {
      return fork_res.status();
    }
    actions.push_back(std::move(fork_res.value()));
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::INT8},
      .arg_actions = std::move(actions),
  };
}

Result<FunctionBindResult> ResolvePgSizePretty(const ScalarFunction& /*self*/,
                                               const FunctionBindInput& input) {
  if (input.args.size() != 1) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function pg_size_pretty expects 1 argument, got {}",
                          input.args.size());
  }

  const BoundArgInfo& arg = input.args[0];
  if (!arg.type.IsNumeric() && arg.type.id != TypeId::SQL_NULL) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function pg_size_pretty({}) does not exist",
                          arg.type.Name());
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::TEXT},
      .arg_actions = {BoundArgAction::Cast(LogicalType{TypeId::INT8})},
  };
}

Result<FunctionBindResult> ResolveRocksqlRefreshCagg(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() != 3) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 3 arguments, got {}",
                          input.func_name, input.args.size());
  }

  auto name_act = CheckTextArg(input.func_name, input.args[0]);
  if (!name_act.ok()) {
    return name_act.status();
  }

  auto classify_bound = [&](const BoundArgInfo& arg) -> Result<LogicalType> {
    const TypeId tid = arg.type.id;
    if (tid == TypeId::SQL_NULL) {
      return LogicalType{TypeId::SQL_NULL};
    }
    if (tid == TypeId::TIMESTAMP || tid == TypeId::TIMESTAMPTZ ||
        tid == TypeId::INT8 || tid == TypeId::TEXT) {
      return arg.type;
    }
    if (tid == TypeId::INT4) {
      return LogicalType{TypeId::INT8};
    }
    if (tid == TypeId::DATE) {
      return LogicalType{TypeId::TIMESTAMP};
    }
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {}(text, {}, {}) does not exist",
                          input.func_name, input.args[1].type.Name(),
                          input.args[2].type.Name());
  };

  auto t1_res = classify_bound(input.args[1]);
  if (!t1_res.ok()) {
    return t1_res.status();
  }
  auto t2_res = classify_bound(input.args[2]);
  if (!t2_res.ok()) {
    return t2_res.status();
  }

  LogicalType t1 = t1_res.value();
  LogicalType t2 = t2_res.value();
  if (t1.id != TypeId::SQL_NULL && t2.id != TypeId::SQL_NULL &&
      t1.id != t2.id) {
    // Allow string literal paired with concrete temporal type by casting the
    // string literal to the peer temporal type; reject incompatible pairs.
    if (t1.id == TypeId::TEXT &&
        (t2.id == TypeId::TIMESTAMP || t2.id == TypeId::TIMESTAMPTZ)) {
      t1 = t2;
    } else if (t2.id == TypeId::TEXT &&
               (t1.id == TypeId::TIMESTAMP || t1.id == TypeId::TIMESTAMPTZ)) {
      t2 = t1;
    } else {
      return Status::Errorf(
          SqlState::UNDEFINED_FUNCTION,
          "function {}(text, {}, {}) requires matching window bound types",
          input.func_name, input.args[1].type.Name(),
          input.args[2].type.Name());
    }
  }

  auto make_bound_action = [](const BoundArgInfo& arg,
                              const LogicalType& target) -> BoundArgAction {
    if (target.id == TypeId::SQL_NULL || arg.type == target) {
      return BoundArgAction{};
    }
    return BoundArgAction::CastAndPropagate(target);
  };

  std::vector<BoundArgAction> actions;
  actions.reserve(3);
  actions.push_back(std::move(name_act.value()));
  actions.push_back(make_bound_action(input.args[1], t1));
  actions.push_back(make_bound_action(input.args[2], t2));

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::INT8},
      .arg_actions = std::move(actions),
  };
}

Result<FunctionBindResult> ResolveRocksqlDumpDiagnostics(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() > 1) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 0 or 1 argument, got {}",
                          input.func_name, input.args.size());
  }

  std::vector<BoundArgAction> actions;
  if (input.args.size() == 1) {
    auto limit_res =
        CheckIntArg(input.func_name, input.args[0], LogicalType{TypeId::INT4});
    if (!limit_res.ok()) {
      return limit_res.status();
    }
    actions.push_back(std::move(limit_res.value()));
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::TEXT},
      .arg_actions = std::move(actions),
  };
}

// -----------------------------------------------------------------------------
// Vectorized Row Evaluators
// -----------------------------------------------------------------------------

// Evaluates `RowFn` unconditionally for every row in the chunk (never
// collapsing `all_const` chunks into a single row evaluation) so `VOLATILE`
// side-effectful functions like `pg_sleep` and `pg_cancel_backend` fire once
// per input row.
template <auto RowFn>
Status RunVolatileRowLoop(const LogicalType& return_type,
                          const std::vector<Vector>& arg_vecs,
                          bool /*all_const*/, size_t count, Vector* out,
                          const FunctionContext* ctx) {
  out->Reset(count);
  for (size_t i = 0; i < count; ++i) {
    Status st = RowFn(return_type, arg_vecs, i, out, i, ctx);
    if (!st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

Status EvalCurrentSchemaRow(const LogicalType& /*return_type*/,
                            const std::vector<Vector>& /*arg_vecs*/,
                            size_t /*in_idx*/, Vector* dst, size_t out_idx,
                            const FunctionContext* ctx) {
  if (ctx == nullptr || ctx->catalog == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "current_schema requires FunctionContext::catalog");
  }

  const std::vector<std::string> path =
      ctx->CatalogView().ResolveEffectiveSearchPath(
          /*prepend_implicit_pg_catalog=*/false);
  if (path.empty()) {
    dst->SetNull(out_idx);
  } else {
    dst->SetText(out_idx, path.front());
  }
  return Status::Ok();
}

Status EvalCurrentSchemasRow(const LogicalType& /*return_type*/,
                             const std::vector<Vector>& arg_vecs, size_t in_idx,
                             Vector* dst, size_t out_idx,
                             const FunctionContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }
  if (ctx == nullptr || ctx->catalog == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "current_schemas requires FunctionContext::catalog");
  }

  const bool include_implicit = arg_vecs[0].GetBool(in_idx);
  const std::vector<std::string> path =
      ctx->CatalogView().ResolveEffectiveSearchPath(include_implicit);

  std::vector<Value> elems;
  elems.reserve(path.size());
  for (const std::string& schema : path) {
    elems.push_back(Value::MakeText(schema));
  }

  dst->SetValue(out_idx,
                Value::MakeArray(LogicalType::Array(LogicalType{TypeId::TEXT}),
                                 std::move(elems)));
  return Status::Ok();
}

Status EvalPgGetUserByIdRow(const LogicalType& /*return_type*/,
                            const std::vector<Vector>& arg_vecs, size_t in_idx,
                            Vector* dst, size_t out_idx,
                            const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  dst->SetText(out_idx, "rocksql");
  return Status::Ok();
}

Status EvalPgTableIsVisibleRow(const LogicalType& /*return_type*/,
                               const std::vector<Vector>& arg_vecs,
                               size_t in_idx, Vector* dst, size_t out_idx,
                               const FunctionContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }
  if (ctx == nullptr || ctx->catalog == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "pg_table_is_visible requires FunctionContext::catalog");
  }

  dst->SetBool(out_idx, IsPgRelationVisible(ctx->CatalogView(),
                                            arg_vecs[0].GetInt8(in_idx)));
  return Status::Ok();
}

Status EvalFormatTypeRow(const LogicalType& /*return_type*/,
                         const std::vector<Vector>& arg_vecs, size_t in_idx,
                         Vector* dst, size_t out_idx,
                         const FunctionContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const int64_t type_oid = arg_vecs[0].GetInt8(in_idx);
  const int32_t typmod =
      arg_vecs[1].IsNull(in_idx) ? -1 : arg_vecs[1].GetInt4(in_idx);
  const CatalogView catalog =
      (ctx != nullptr) ? ctx->CatalogView() : CatalogView{};
  dst->SetText(out_idx, FormatPgTypeName(type_oid, typmod, catalog));
  return Status::Ok();
}

Status EvalPgGetExprRow(const LogicalType& /*return_type*/,
                        const std::vector<Vector>& arg_vecs, size_t in_idx,
                        Vector* dst, size_t out_idx,
                        const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx) ||
      (arg_vecs.size() >= 3 && arg_vecs[2].IsNull(in_idx))) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  dst->SetText(out_idx, arg_vecs[0].GetText(in_idx));
  return Status::Ok();
}

Status EvalPgGetIndexDefRow(const LogicalType& /*return_type*/,
                            const std::vector<Vector>& arg_vecs, size_t in_idx,
                            Vector* dst, size_t out_idx,
                            const FunctionContext* ctx) {
  for (const Vector& v : arg_vecs) {
    if (v.IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
  }

  if (ctx == nullptr || ctx->catalog == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "pg_get_indexdef requires FunctionContext::catalog");
  }

  const int64_t idx_oid = arg_vecs[0].GetInt8(in_idx);
  const int32_t colno =
      (arg_vecs.size() >= 2) ? arg_vecs[1].GetInt4(in_idx) : 0;
  const std::optional<std::string> def =
      FormatPgIndexDef(ctx->CatalogView(), idx_oid, colno);
  if (!def.has_value()) {
    dst->SetNull(out_idx);
  } else {
    dst->SetText(out_idx, *def);
  }
  return Status::Ok();
}

Status EvalPgGetConstraintDefRow(const LogicalType& /*return_type*/,
                                 const std::vector<Vector>& arg_vecs,
                                 size_t in_idx, Vector* dst, size_t out_idx,
                                 const FunctionContext* ctx) {
  for (const Vector& v : arg_vecs) {
    if (v.IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
  }

  if (ctx == nullptr || ctx->catalog == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "pg_get_constraintdef requires FunctionContext::catalog");
  }

  const int64_t con_oid = arg_vecs[0].GetInt8(in_idx);
  const std::optional<std::string> def =
      FormatPgConstraintDef(ctx->CatalogView(), con_oid);
  if (!def.has_value()) {
    dst->SetNull(out_idx);
  } else {
    dst->SetText(out_idx, *def);
  }
  return Status::Ok();
}

Status EvalPgGetViewDefRow(const LogicalType& /*return_type*/,
                           const std::vector<Vector>& arg_vecs, size_t in_idx,
                           Vector* dst, size_t out_idx,
                           const FunctionContext* ctx) {
  for (const Vector& v : arg_vecs) {
    if (v.IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
  }
  if (ctx == nullptr || ctx->catalog == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "pg_get_viewdef requires FunctionContext::catalog");
  }

  std::optional<std::string> def;
  if (arg_vecs[0].type().id == TypeId::TEXT) {
    auto trim_ws = [](std::string_view sv) {
      while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' ||
                             sv.front() == '\n' || sv.front() == '\r')) {
        sv.remove_prefix(1);
      }
      while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' ||
                             sv.back() == '\n' || sv.back() == '\r')) {
        sv.remove_suffix(1);
      }
      return sv;
    };

    auto parse_ident = [](std::string_view s) -> std::string {
      if (s.size() >= 2 && s.front() == '"' && s.back() == '"') {
        s.remove_prefix(1);
        s.remove_suffix(1);
        std::string out;
        out.reserve(s.size());
        for (size_t i = 0; i < s.size(); ++i) {
          if (s[i] == '"' && i + 1 < s.size() && s[i + 1] == '"') {
            out.push_back('"');
            ++i;
          } else {
            out.push_back(s[i]);
          }
        }
        return out;
      }
      std::string out;
      out.reserve(s.size());
      for (char ch : s) {
        out.push_back(text_utils::ToLowerAscii(ch));
      }
      return out;
    };

    const std::string_view raw = arg_vecs[0].GetText(in_idx);
    const std::string_view trimmed = trim_ws(raw);
    if (trimmed.empty()) {
      return Status::Error(SqlState::UNDEFINED_TABLE,
                           "relation \"\" does not exist");
    }

    bool in_quotes = false;
    size_t dot_pos = std::string_view::npos;
    for (size_t i = 0; i < trimmed.size(); ++i) {
      if (trimmed[i] == '"') {
        if (in_quotes && i + 1 < trimmed.size() && trimmed[i + 1] == '"') {
          ++i;
        } else {
          in_quotes = !in_quotes;
        }
      } else if (trimmed[i] == '.' && !in_quotes) {
        if (dot_pos != std::string_view::npos) {
          return Status::Errorf(SqlState::UNDEFINED_TABLE,
                                "relation \"{}\" does not exist", raw);
        }
        dot_pos = i;
      }
    }

    std::string schema;
    std::string name;
    if (dot_pos != std::string_view::npos) {
      schema = parse_ident(trim_ws(trimmed.substr(0, dot_pos)));
      name = parse_ident(trim_ws(trimmed.substr(dot_pos + 1)));
    } else {
      name = parse_ident(trimmed);
    }

    const CatalogView cat_view = ctx->CatalogView();
    auto rel_res = cat_view.ResolveRelation(schema, name);
    if (!rel_res.ok()) {
      return rel_res.status();
    }
    if (rel_res.value().kind != ResolvedRelationKind::VIEW ||
        rel_res.value().view == nullptr) {
      return Status::Errorf(SqlState::UNDEFINED_TABLE,
                            "relation \"{}\" is not a view or does not exist",
                            raw);
    }
    def = FormatPgViewDef(cat_view, PgViewOid(rel_res.value().view->view_id));
  } else {
    def = FormatPgViewDef(ctx->CatalogView(), arg_vecs[0].GetInt8(in_idx));
  }

  if (!def.has_value()) {
    dst->SetNull(out_idx);
  } else {
    dst->SetText(out_idx, *def);
  }
  return Status::Ok();
}

// Scalar compatibility bridge for PostgreSQL 18 `psql \d` / `\d+`, which
// emits `SELECT pg_catalog.pg_partition_ancestors('oid') UNION ALL VALUES (...)`
// without a `FROM` clause (RockSQL lacks general SELECT-list SRF expansion).
// Multi-row `FROM pg_partition_ancestors(...)` queries resolve to the real TVF
// registered in `src/function/builtins/table.cpp`. Returning `parent_table_id`
// for a child partition ensures the `UNION ALL VALUES (child_oid)` subquery in
// `psql \d` covers both parent and child OIDs for 2-level partitioning.
Status EvalPgPartitionAncestorsRow(const LogicalType& /*return_type*/,
                                   const std::vector<Vector>& arg_vecs,
                                   size_t in_idx, Vector* dst, size_t out_idx,
                                   const FunctionContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const int64_t rel_oid = arg_vecs[0].GetInt8(in_idx);
  if (ctx != nullptr && ctx->catalog != nullptr) {
    if (const auto tid_opt = DecodePgTableOid(rel_oid); tid_opt.has_value()) {
      auto tbl_res = ctx->CatalogView().GetTableById(*tid_opt);
      if (tbl_res.ok() && tbl_res.value() != nullptr &&
          tbl_res.value()->IsPartitionChild()) {
        dst->SetInt8(out_idx, PgTableOid(tbl_res.value()->parent_table_id));
        return Status::Ok();
      }
    }
  }

  dst->SetInt8(out_idx, rel_oid);
  return Status::Ok();
}

Status EvalPgGetPartKeyDefRow(const LogicalType& /*return_type*/,
                              const std::vector<Vector>& arg_vecs,
                              size_t in_idx, Vector* dst, size_t out_idx,
                              const FunctionContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }
  if (ctx == nullptr || ctx->catalog == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "pg_get_partkeydef requires FunctionContext::catalog");
  }

  const std::optional<std::string> def =
      FormatPgPartKeyDef(ctx->CatalogView(), arg_vecs[0].GetInt8(in_idx));
  if (!def.has_value()) {
    dst->SetNull(out_idx);
  } else {
    dst->SetText(out_idx, *def);
  }
  return Status::Ok();
}

Status EvalPgGetPartitionConstraintDefRow(const LogicalType& /*return_type*/,
                                          const std::vector<Vector>& arg_vecs,
                                          size_t in_idx, Vector* dst,
                                          size_t out_idx,
                                          const FunctionContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }
  if (ctx == nullptr || ctx->catalog == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "pg_get_partition_constraintdef requires FunctionContext::catalog");
  }

  const std::optional<std::string> def = FormatPgPartitionConstraintDef(
      ctx->CatalogView(), arg_vecs[0].GetInt8(in_idx));
  if (!def.has_value()) {
    dst->SetNull(out_idx);
  } else {
    dst->SetText(out_idx, *def);
  }
  return Status::Ok();
}

Status EvalPgRelationIsPublishableRow(const LogicalType& /*return_type*/,
                                      const std::vector<Vector>& arg_vecs,
                                      size_t in_idx, Vector* dst,
                                      size_t out_idx,
                                      const FunctionContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  if (ctx == nullptr || ctx->catalog == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "pg_relation_is_publishable requires FunctionContext::catalog");
  }

  dst->SetBool(out_idx, detail::IsPgRelationPublishable(
                            ctx->CatalogView(), arg_vecs[0].GetInt8(in_idx)));
  return Status::Ok();
}

Status EvalPgBackendPidRow(const LogicalType& /*return_type*/,
                           const std::vector<Vector>& /*arg_vecs*/,
                           size_t /*in_idx*/, Vector* dst, size_t out_idx,
                           const FunctionContext* ctx) {
  const int32_t pid = (ctx != nullptr && ctx->activity != nullptr)
                          ? static_cast<int32_t>(ctx->activity->pid())
                          : 0;
  dst->SetInt4(out_idx, pid);
  return Status::Ok();
}

Status EvalPgCancelBackendRow(const LogicalType& /*return_type*/,
                              const std::vector<Vector>& arg_vecs,
                              size_t in_idx, Vector* dst, size_t out_idx,
                              const FunctionContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const int32_t target_pid = arg_vecs[0].GetInt4(in_idx);
  const bool cancelled =
      (target_pid > 0 && ctx != nullptr && ctx->session_registry != nullptr)
          ? ctx->session_registry->CancelByPid(
                static_cast<uint32_t>(target_pid))
          : false;
  dst->SetBool(out_idx, cancelled);
  return Status::Ok();
}

Status EvalPgTerminateBackendRow(const LogicalType& /*return_type*/,
                                 const std::vector<Vector>& arg_vecs,
                                 size_t in_idx, Vector* dst, size_t out_idx,
                                 const FunctionContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const int32_t target_pid = arg_vecs[0].GetInt4(in_idx);
  const bool terminated =
      (target_pid > 0 && ctx != nullptr && ctx->session_registry != nullptr)
          ? ctx->session_registry->TerminateByPid(
                static_cast<uint32_t>(target_pid))
          : false;
  dst->SetBool(out_idx, terminated);
  return Status::Ok();
}

Status EvalPgSleepRow(const LogicalType& /*return_type*/,
                      const std::vector<Vector>& arg_vecs, size_t in_idx,
                      Vector* dst, size_t out_idx, const FunctionContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  if (ctx != nullptr) {
    if (Status st = ctx->CheckCancelled(); !st.ok()) {
      return st;
    }
  }

  const double seconds = arg_vecs[0].GetFloat8(in_idx);
  if (std::isnan(seconds) || seconds <= 0.0) {
    dst->SetText(out_idx, "");
    return Status::Ok();
  }
  if (std::isinf(seconds)) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "cannot sleep for an infinite amount of time");
  }

  constexpr double kMaxSleepSeconds = 100.0 * 365.0 * 86400.0;
  const double clamped_secs = std::min(seconds, kMaxSleepSeconds);
  const auto sleep_dur =
      std::chrono::duration_cast<std::chrono::steady_clock::duration>(
          std::chrono::duration<double>(clamped_secs));

  const auto now = std::chrono::steady_clock::now();
  const auto max_delta = std::chrono::steady_clock::time_point::max() - now;
  const auto wake_at = (sleep_dur >= max_delta)
                           ? std::chrono::steady_clock::time_point::max()
                           : (now + sleep_dur);

  if (ctx != nullptr && ctx->activity != nullptr) {
    Status st = ctx->activity->SleepUntilInterruptible(wake_at);
    if (!st.ok()) {
      return st;
    }
  } else {
    std::this_thread::sleep_until(wake_at);
  }

  dst->SetText(out_idx, "");
  return Status::Ok();
}

Result<FunctionBindResult> ResolvePgNotify(const ScalarFunction& /*self*/,
                                           const FunctionBindInput& input) {
  if (input.args.size() != 2u) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function pg_notify expects 2 arguments, got {}",
                          input.args.size());
  }

  FunctionBindResult res;
  res.return_type = LogicalType{TypeId::TEXT};
  res.arg_actions.reserve(2u);
  for (size_t i = 0; i < 2u; ++i) {
    const TypeId tid = input.args[i].type.id;
    if (tid == TypeId::TEXT) {
      res.arg_actions.push_back(BoundArgAction::Keep());
    } else if (tid == TypeId::SQL_NULL) {
      res.arg_actions.push_back(
          BoundArgAction::Cast(LogicalType{TypeId::TEXT}));
    } else {
      return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                            "function pg_notify expects text arguments, got {}",
                            input.args[i].type.Name());
    }
  }
  return res;
}

Status EvalPgNotifyRow(const LogicalType& /*return_type*/,
                       const std::vector<Vector>& arg_vecs, size_t in_idx,
                       Vector* dst, size_t out_idx,
                       const FunctionContext* ctx) {
  if (ctx != nullptr) {
    if (Status st = ctx->CheckCancelled(); !st.ok()) {
      return st;
    }
  }

  if (arg_vecs[0].IsNull(in_idx)) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "channel name cannot be empty");
  }

  const std::string_view channel = arg_vecs[0].GetText(in_idx);
  if (Status st = ValidateNotifyChannel(channel); !st.ok()) {
    return st;
  }

  // PostgreSQL treats a NULL payload in `pg_notify(channel, NULL)` as empty
  // string `""`.
  const std::string_view payload = arg_vecs[1].IsNull(in_idx)
                                       ? std::string_view{}
                                       : arg_vecs[1].GetText(in_idx);
  if (Status st = ValidateNotifyPayload(payload); !st.ok()) {
    return st;
  }

  if (ctx != nullptr && ctx->notify_state != nullptr) {
    ctx->notify_state->StageNotify(std::string(channel), std::string(payload));
  }

  dst->SetText(out_idx, "");
  return Status::Ok();
}

Status EvalRocksqlRefreshCaggRow(const LogicalType& /*return_type*/,
                                 const std::vector<Vector>& arg_vecs,
                                 size_t in_idx, Vector* dst, size_t out_idx,
                                 const FunctionContext* ctx) {
  if (ctx == nullptr || ctx->cagg_refresh_provider == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "rocksql_refresh_continuous_aggregate requires an active database");
  }
  if (arg_vecs[0].IsNull(in_idx)) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "materialized view name cannot be NULL");
  }

  const std::string_view mv_name = arg_vecs[0].GetText(in_idx);
  std::optional<Value> start_val;
  if (!arg_vecs[1].IsNull(in_idx)) {
    start_val = arg_vecs[1].GetValue(in_idx);
  }
  std::optional<Value> end_val;
  if (!arg_vecs[2].IsNull(in_idx)) {
    end_val = arg_vecs[2].GetValue(in_idx);
  }

  const std::span<const std::string> sp =
      (ctx->search_path != nullptr)
          ? std::span<const std::string>(*ctx->search_path)
          : CatalogReadContext::DefaultSearchPath();

  auto res = ctx->cagg_refresh_provider->RefreshWindow(
      mv_name, sp, start_val, end_val, ctx->in_explicit_txn,
      ctx->is_read_only_txn, ctx->is_parallel_worker, ctx->outer_txn_id);
  if (!res.ok()) {
    return res.status();
  }

  dst->SetInt8(out_idx, res.value());
  return Status::Ok();
}

Status EvalRocksqlDumpDiagnosticsRow(const LogicalType& /*return_type*/,
                                     const std::vector<Vector>& arg_vecs,
                                     size_t in_idx, Vector* dst, size_t out_idx,
                                     const FunctionContext* /*ctx*/) {
  size_t max_events = 100;
  if (!arg_vecs.empty()) {
    if (arg_vecs[0].IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
    const int32_t raw_limit = arg_vecs[0].GetInt4(in_idx);
    if (raw_limit <= 0) {
      return Status::Errorf(
          SqlState::INVALID_PARAMETER_VALUE,
          "rocksql_dump_diagnostics max_events must be positive (got {})",
          raw_limit);
    }
    max_events = static_cast<size_t>(raw_limit);
  }

  dst->SetText(out_idx, FormatDiagnosticsDump(max_events));
  return Status::Ok();
}

Status EvalZeroSizeRow(const LogicalType& /*return_type*/,
                       const std::vector<Vector>& arg_vecs, size_t in_idx,
                       Vector* dst, size_t out_idx,
                       const FunctionContext* /*ctx*/) {
  for (const Vector& v : arg_vecs) {
    if (v.IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
  }
  dst->SetInt8(out_idx, 0);
  return Status::Ok();
}

Status EvalPgSizePrettyRow(const LogicalType& /*return_type*/,
                           const std::vector<Vector>& arg_vecs, size_t in_idx,
                           Vector* dst, size_t out_idx,
                           const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  // Matches PostgreSQL `pg_size_pretty(bigint)`: switches unit at `10 * 1024`.
  int64_t size = arg_vecs[0].GetInt8(in_idx);
  const bool neg = (size < 0);
  uint64_t mag = neg ? (static_cast<uint64_t>(-(size + 1)) + 1u)
                     : static_cast<uint64_t>(size);

  constexpr uint64_t kLimit = 10u * 1024u;
  static constexpr std::array<std::string_view, 6> kUnits = {
      "bytes", "kB", "MB", "GB", "TB", "PB"};
  size_t unit_idx = 0;
  while (unit_idx + 1 < kUnits.size() && mag >= kLimit) {
    mag = (mag + 512u) / 1024u;
    ++unit_idx;
  }

  std::string out;
  if (neg && mag > 0) {
    out.push_back('-');
  }
  out += std::to_string(mag);
  out.push_back(' ');
  out.append(kUnits[unit_idx]);
  dst->SetText(out_idx, out);
  return Status::Ok();
}

}  // namespace

void RegisterPgCatalogBuiltins(FunctionRegistry& registry) {
  registry.RegisterScalar(ScalarFunction{
      .name = "current_schema",
      .explain_name = "current_schema",
      .aliases = {},
      .min_args = 0,
      .max_args = 0,
      .volatility = FunctionVolatility::CATALOG_DEPENDENT,
      .resolve = &ResolveZeroArgText,
      .eval = &RunScalarRowLoop<&EvalCurrentSchemaRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "current_schemas",
      .explain_name = "current_schemas",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::CATALOG_DEPENDENT,
      .arg_hint = &HintAllBool,
      .resolve = &ResolveCurrentSchemas,
      .eval = &RunScalarRowLoop<&EvalCurrentSchemasRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "current_database",
      .explain_name = "current_database",
      .aliases = {},
      .min_args = 0,
      .max_args = 0,
      .volatility = FunctionVolatility::IMMUTABLE,
      .resolve = &ResolveZeroArgText,
      .eval = &RunScalarRowLoop<&EvalConstMetadataRow<kDbRockSql>>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "version",
      .explain_name = "version",
      .aliases = {},
      .min_args = 0,
      .max_args = 0,
      .volatility = FunctionVolatility::IMMUTABLE,
      .resolve = &ResolveZeroArgText,
      .eval = &RunScalarRowLoop<&EvalConstMetadataRow<kPgVersion>>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "pg_get_userbyid",
      .explain_name = "pg_get_userbyid",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintAllInt8,
      .resolve = &ResolveUnaryOid<TypeId::TEXT>,
      .eval = &RunScalarRowLoop<&EvalPgGetUserByIdRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "pg_table_is_visible",
      .explain_name = "pg_table_is_visible",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::CATALOG_DEPENDENT,
      .arg_hint = &HintAllInt8,
      .resolve = &ResolveUnaryOid<TypeId::BOOLEAN>,
      .eval = &RunScalarRowLoop<&EvalPgTableIsVisibleRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "format_type",
      .explain_name = "format_type",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::CATALOG_DEPENDENT,
      .arg_hint = &HintFormatType,
      .resolve = &ResolveFormatType,
      .eval = &RunScalarRowLoop<&EvalFormatTypeRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "pg_get_expr",
      .explain_name = "pg_get_expr",
      .aliases = {},
      .min_args = 2,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintPgGetExpr,
      .resolve = &ResolvePgGetExpr,
      .eval = &RunScalarRowLoop<&EvalPgGetExprRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "pg_get_constraintdef",
      .explain_name = "pg_get_constraintdef",
      .aliases = {},
      .min_args = 1,
      .max_args = 2,
      .volatility = FunctionVolatility::CATALOG_DEPENDENT,
      .arg_hint = &HintOidAndOptBool,
      .resolve = &ResolvePgGetConstraintDef,
      .eval = &RunScalarRowLoop<&EvalPgGetConstraintDefRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "pg_get_viewdef",
      .explain_name = "pg_get_viewdef",
      .aliases = {},
      .min_args = 1,
      .max_args = 2,
      .volatility = FunctionVolatility::CATALOG_DEPENDENT,
      .arg_hint = &HintViewDefArgs,
      .resolve = &ResolvePgGetViewDef,
      .eval = &RunScalarRowLoop<&EvalPgGetViewDefRow>,
  });

  // Scalar bridge kept alongside the TVF in `table.cpp` for PG18 `psql \d`
  // SELECT-list subqueries; marked `CATALOG_DEPENDENT` because it reads the
  // partition parent link from the live catalog.
  registry.RegisterScalar(ScalarFunction{
      .name = "pg_partition_ancestors",
      .explain_name = "pg_partition_ancestors",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::CATALOG_DEPENDENT,
      .arg_hint = &HintAllInt8,
      .resolve = &ResolveUnaryOid<TypeId::INT8>,
      .eval = &RunScalarRowLoop<&EvalPgPartitionAncestorsRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "pg_get_partkeydef",
      .explain_name = "pg_get_partkeydef",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::CATALOG_DEPENDENT,
      .arg_hint = &HintAllInt8,
      .resolve = &ResolveUnaryOid<TypeId::TEXT>,
      .eval = &RunScalarRowLoop<&EvalPgGetPartKeyDefRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "pg_get_partition_constraintdef",
      .explain_name = "pg_get_partition_constraintdef",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::CATALOG_DEPENDENT,
      .arg_hint = &HintAllInt8,
      .resolve = &ResolveUnaryOid<TypeId::TEXT>,
      .eval = &RunScalarRowLoop<&EvalPgGetPartitionConstraintDefRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "pg_get_statisticsobjdef_columns",
      .explain_name = "pg_get_statisticsobjdef_columns",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintAllInt8,
      .resolve = &ResolveUnaryOid<TypeId::TEXT>,
      .eval = &RunScalarRowLoop<&EvalAlwaysNullRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "pg_get_indexdef",
      .explain_name = "pg_get_indexdef",
      .aliases = {},
      .min_args = 1,
      .max_args = 3,
      .volatility = FunctionVolatility::CATALOG_DEPENDENT,
      .arg_hint = &HintPgGetIndexDef,
      .resolve = &ResolvePgGetIndexDef,
      .eval = &RunScalarRowLoop<&EvalPgGetIndexDefRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "pg_relation_is_publishable",
      .explain_name = "pg_relation_is_publishable",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::CATALOG_DEPENDENT,
      .arg_hint = &HintAllInt8,
      .resolve = &ResolveUnaryOid<TypeId::BOOLEAN>,
      .eval = &RunScalarRowLoop<&EvalPgRelationIsPublishableRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "pg_backend_pid",
      .explain_name = "pg_backend_pid",
      .aliases = {},
      .min_args = 0,
      .max_args = 0,
      .volatility = FunctionVolatility::VOLATILE,
      .resolve = &ResolveZeroArgInt4,
      .eval = &RunScalarRowLoop<&EvalPgBackendPidRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "pg_cancel_backend",
      .explain_name = "pg_cancel_backend",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::VOLATILE,
      .arg_hint = &HintAllInt4,
      .resolve = &ResolveUnaryInt4ToBool,
      .eval = &RunVolatileRowLoop<&EvalPgCancelBackendRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "pg_terminate_backend",
      .explain_name = "pg_terminate_backend",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::VOLATILE,
      .arg_hint = &HintAllInt4,
      .resolve = &ResolveUnaryInt4ToBool,
      .eval = &RunVolatileRowLoop<&EvalPgTerminateBackendRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "pg_sleep",
      .explain_name = "pg_sleep",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::VOLATILE,
      .arg_hint = &HintAllFloat8,
      .resolve = &ResolveUnaryFloat8ToText,
      .eval = &RunVolatileRowLoop<&EvalPgSleepRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "pg_notify",
      .explain_name = "pg_notify",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::VOLATILE,
      .arg_hint = &HintAllText,
      .resolve = &ResolvePgNotify,
      .eval = &RunVolatileRowLoop<&EvalPgNotifyRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "col_description",
      .explain_name = "col_description",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::CATALOG_DEPENDENT,
      .arg_hint = &HintFormatType,
      .resolve = &ResolveColDescription,
      .eval = &RunScalarRowLoop<&EvalAlwaysNullRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "obj_description",
      .explain_name = "obj_description",
      .aliases = {},
      .min_args = 1,
      .max_args = 2,
      .volatility = FunctionVolatility::CATALOG_DEPENDENT,
      .arg_hint = &HintOidAndOptText,
      .resolve = &ResolveObjDescription,
      .eval = &RunScalarRowLoop<&EvalAlwaysNullRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "shobj_description",
      .explain_name = "shobj_description",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::CATALOG_DEPENDENT,
      .arg_hint = &HintOidAndOptText,
      .resolve = &ResolveObjDescription,
      .eval = &RunScalarRowLoop<&EvalAlwaysNullRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "pg_table_size",
      .explain_name = "pg_table_size",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::CATALOG_DEPENDENT,
      .arg_hint = &HintAllInt8,
      .resolve = &ResolveUnaryOid<TypeId::INT8>,
      .eval = &RunScalarRowLoop<&EvalZeroSizeRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "pg_relation_size",
      .explain_name = "pg_relation_size",
      .aliases = {},
      .min_args = 1,
      .max_args = 2,
      .volatility = FunctionVolatility::CATALOG_DEPENDENT,
      .arg_hint = &HintOidAndOptText,
      .resolve = &ResolvePgRelationSize,
      .eval = &RunScalarRowLoop<&EvalZeroSizeRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "pg_total_relation_size",
      .explain_name = "pg_total_relation_size",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::CATALOG_DEPENDENT,
      .arg_hint = &HintAllInt8,
      .resolve = &ResolveUnaryOid<TypeId::INT8>,
      .eval = &RunScalarRowLoop<&EvalZeroSizeRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "pg_indexes_size",
      .explain_name = "pg_indexes_size",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::CATALOG_DEPENDENT,
      .arg_hint = &HintAllInt8,
      .resolve = &ResolveUnaryOid<TypeId::INT8>,
      .eval = &RunScalarRowLoop<&EvalZeroSizeRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "pg_size_pretty",
      .explain_name = "pg_size_pretty",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintAllInt8,
      .resolve = &ResolvePgSizePretty,
      .eval = &RunScalarRowLoop<&EvalPgSizePrettyRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "rocksql_dump_diagnostics",
      .explain_name = "rocksql_dump_diagnostics",
      .aliases = {},
      .min_args = 0,
      .max_args = 1,
      .volatility = FunctionVolatility::VOLATILE,
      .arg_hint = &HintAllInt4,
      .resolve = &ResolveRocksqlDumpDiagnostics,
      .eval = &RunVolatileRowLoop<&EvalRocksqlDumpDiagnosticsRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "rocksql_refresh_continuous_aggregate",
      .explain_name = "rocksql_refresh_continuous_aggregate",
      .aliases = {},
      .min_args = 3,
      .max_args = 3,
      .volatility = FunctionVolatility::VOLATILE,
      .resolve = &ResolveRocksqlRefreshCagg,
      .eval = &RunVolatileRowLoop<&EvalRocksqlRefreshCaggRow>,
  });
}

}  // namespace rocksql::function_detail
