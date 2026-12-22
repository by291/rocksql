// =============================================================================
// function/builtins/kv.cpp — Unified Low-Latency KV Scalar & Table Built-Ins
// =============================================================================
//
// Registers RockSQL's unified PostgreSQL-protocol KV built-ins backed by
// `FunctionContext::kv_store` (`cf_kv`):
//
//   Scalar data functions (16):
//     - `rocksql_kv_get(ns, key)` -> `TEXT`
//     - `rocksql_kv_get_bytes(ns, key)` -> `BYTEA`
//     - `rocksql_kv_put(ns, key, val [, ttl_ms [, mode]])` -> `BOOL`
//     - `rocksql_kv_put_bytes(ns, key, val [, ttl_ms [, mode]])` -> `BOOL`
//     - `rocksql_kv_del(ns, key)` -> `BOOL`
//     - `rocksql_kv_del_prefix(ns, prefix)` -> `BOOL`
//     - `rocksql_kv_exists(ns, key)` -> `BOOL`
//     - `rocksql_kv_ttl(ns, key)` -> `BIGINT`
//     - `rocksql_kv_expire(ns, key, ttl_ms)` -> `BOOL`
//     - `rocksql_kv_incr(ns, key [, delta])` -> `BIGINT`
//     - `rocksql_kv_cas(ns, key, expected, new_val [, ttl_ms])` -> `BOOL`
//     - `rocksql_kv_cas_bytes(ns, key, expected, new_val [, ttl_ms])` -> `BOOL`
//     - `rocksql_kv_mget(ns, keys)` -> `TEXT[]`
//     - `rocksql_kv_mget_bytes(ns, keys)` -> `BYTEA[]`
//     - `rocksql_kv_mput(ns, keys, vals [, ttl_ms])` -> `BIGINT`
//     - `rocksql_kv_mput_bytes(ns, keys, vals [, ttl_ms])` -> `BIGINT`
//
//   Scalar admin function (1):
//     - `rocksql_kv_compact()` -> `BOOL`
//
//   Streaming table-valued functions (2):
//     - `rocksql_kv_scan(ns [, prefix [, limit_rows [, after_key]]])`
//     - `rocksql_kv_scan_bytes(ns [, prefix [, limit_rows [, after_key]]])`
// =============================================================================

#include "function/builtins/builtin_registration.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/vector.hpp"
#include "function/function_bind.hpp"
#include "function/function_context.hpp"
#include "function/function_registry.hpp"
#include "function/scalar_function.hpp"
#include "function/table_function.hpp"
#include "storage/kv_store.hpp"

namespace rocksql::function_detail {
namespace {

// -----------------------------------------------------------------------------
// Shared Validation, Argument Coercion & Row-Loop Helpers
// -----------------------------------------------------------------------------

[[nodiscard]] bool IsTextLike(TypeId id) noexcept {
  return id == TypeId::TEXT;
}

[[nodiscard]] bool IsIntLike(TypeId id) noexcept {
  return id == TypeId::INT4 || id == TypeId::INT8;
}

[[nodiscard]] Result<BoundArgAction> CoerceToTextArg(std::string_view fn_name,
                                                     const BoundArgInfo& arg) {
  if (arg.type.id == TypeId::TEXT) {
    return BoundArgAction::Keep();
  }
  if (arg.type.id == TypeId::SQL_NULL) {
    return BoundArgAction::CastAndPropagate(LogicalType{TypeId::TEXT},
                                            /*allow_widen=*/false);
  }
  if (IsTextLike(arg.type.id)) {
    return BoundArgAction::Cast(LogicalType{TypeId::TEXT});
  }
  return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                        "function {} expects TEXT argument, got {}", fn_name,
                        arg.type.Name());
}

[[nodiscard]] Result<BoundArgAction> CoerceToByteaArg(std::string_view fn_name,
                                                      const BoundArgInfo& arg) {
  if (arg.type.id == TypeId::BYTEA) {
    return BoundArgAction::Keep();
  }
  if (arg.type.id == TypeId::SQL_NULL) {
    return BoundArgAction::CastAndPropagate(LogicalType{TypeId::BYTEA},
                                            /*allow_widen=*/false);
  }
  if (arg.type.id == TypeId::TEXT && arg.is_string_literal) {
    return BoundArgAction::Cast(LogicalType{TypeId::BYTEA});
  }
  return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                        "function {} expects BYTEA argument, got {}", fn_name,
                        arg.type.Name());
}

[[nodiscard]] Result<BoundArgAction> CoerceToInt8Arg(std::string_view fn_name,
                                                     const BoundArgInfo& arg) {
  if (arg.type.id == TypeId::INT8) {
    return BoundArgAction::Keep();
  }
  if (arg.type.id == TypeId::SQL_NULL) {
    return BoundArgAction::CastAndPropagate(LogicalType{TypeId::INT8},
                                            /*allow_widen=*/false);
  }
  if (IsIntLike(arg.type.id)) {
    return BoundArgAction::Cast(LogicalType{TypeId::INT8});
  }
  return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                        "function {} expects BIGINT argument, got {}", fn_name,
                        arg.type.Name());
}

[[nodiscard]] Result<BoundArgAction> CoerceToArrayArg(std::string_view fn_name,
                                                      const BoundArgInfo& arg,
                                                      TypeId elem_id) {
  const LogicalType target = LogicalType::Array(LogicalType{elem_id});
  if (arg.type == target) {
    return BoundArgAction::Keep();
  }
  if (arg.type.id == TypeId::SQL_NULL) {
    return BoundArgAction::CastAndPropagate(target, /*allow_widen=*/false);
  }
  if (arg.type.id == TypeId::ARRAY && arg.type.extra_info != nullptr &&
      arg.type.extra_info->kind == ExtraTypeInfoKind::ARRAY) {
    const auto* arr_info =
        static_cast<const ArrayTypeInfo*>(arg.type.extra_info.get());
    const TypeId src_elem = arr_info->elem_type.id;
    if (src_elem == TypeId::SQL_NULL ||
        (elem_id == TypeId::TEXT && IsTextLike(src_elem))) {
      return BoundArgAction::Cast(target);
    }
  }
  if (arg.type.id == TypeId::TEXT && arg.is_string_literal) {
    return BoundArgAction::Cast(target);
  }
  return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                        "function {} expects {} argument, got {}", fn_name,
                        target.Name(), arg.type.Name());
}

[[nodiscard]] Result<KvStore*> RequireKvStore(const FunctionContext* ctx,
                                              std::string_view fn_name,
                                              bool mutating) {
  if (ctx == nullptr || ctx->kv_store == nullptr) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "{} requires an active KV store", fn_name);
  }
  if (mutating) {
    if (ctx->is_read_only_txn) {
      return Status::Errorf(SqlState::READ_ONLY_SQL_TRANSACTION,
                            "cannot execute {} in a read-only transaction",
                            fn_name);
    }
    if (ctx->is_parallel_worker) {
      return Status::Errorf(SqlState::FEATURE_NOT_SUPPORTED,
                            "cannot execute {} inside a parallel worker",
                            fn_name);
    }
  }
  return ctx->kv_store;
}

[[nodiscard]] Result<KvPutCondition> ParsePutMode(std::string_view mode) {
  std::string upper;
  upper.reserve(mode.size());
  for (unsigned char ch : mode) {
    upper.push_back(static_cast<char>(std::toupper(ch)));
  }
  if (upper.empty() || upper == "UPSERT") {
    return KvPutCondition::NONE;
  }
  if (upper == "NX") {
    return KvPutCondition::IF_NOT_EXISTS;
  }
  if (upper == "XX") {
    return KvPutCondition::IF_EXISTS;
  }
  return Status::Errorf(
      SqlState::INVALID_PARAMETER_VALUE,
      "invalid KV put mode \"{}\" (expected 'UPSERT', 'NX', or 'XX')", mode);
}

using KvRowEvalFn = Status (*)(const LogicalType& return_type,
                               const std::vector<Vector>& arg_vecs,
                               size_t in_idx, Vector* dst, size_t out_idx,
                               const FunctionContext* ctx);

// Evaluates a volatile KV scalar function row-by-row over `count` rows.
// Always emits a `FLAT` vector when `count > 1` so volatile side effects run
// independently for every input row.
template <KvRowEvalFn kRowFn>
Status RunKvRowLoop(const LogicalType& return_type,
                    const std::vector<Vector>& arg_vecs, bool /*all_const*/,
                    size_t count, Vector* out, const FunctionContext* ctx) {
  out->Reset(count);
  for (size_t i = 0; i < count; ++i) {
    if (ctx != nullptr && (i & 63u) == 0u) {
      if (Status st = ctx->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    if (Status st = kRowFn(return_type, arg_vecs, i, out, i, ctx); !st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// Pre-Bind Argument Hints
// -----------------------------------------------------------------------------

LogicalType HintTextArgs(size_t /*arg_idx*/, size_t /*total_args*/,
                         const std::vector<BoundArgInfo>& /*bound_so_far*/,
                         const LogicalType& /*expected_type*/) noexcept {
  return LogicalType{TypeId::TEXT};
}

LogicalType HintPutText(size_t arg_idx, size_t /*total_args*/,
                        const std::vector<BoundArgInfo>& /*bound_so_far*/,
                        const LogicalType& /*expected_type*/) noexcept {
  if (arg_idx == 3) {
    return LogicalType{TypeId::INT8};
  }
  return LogicalType{TypeId::TEXT};
}

LogicalType HintPutBytes(size_t arg_idx, size_t /*total_args*/,
                         const std::vector<BoundArgInfo>& /*bound_so_far*/,
                         const LogicalType& /*expected_type*/) noexcept {
  if (arg_idx == 2) {
    return LogicalType{TypeId::BYTEA};
  }
  if (arg_idx == 3) {
    return LogicalType{TypeId::INT8};
  }
  return LogicalType{TypeId::TEXT};
}

LogicalType HintExpireOrIncr(size_t arg_idx, size_t /*total_args*/,
                             const std::vector<BoundArgInfo>& /*bound_so_far*/,
                             const LogicalType& /*expected_type*/) noexcept {
  return (arg_idx == 2) ? LogicalType{TypeId::INT8} : LogicalType{TypeId::TEXT};
}

LogicalType HintCasText(size_t arg_idx, size_t /*total_args*/,
                        const std::vector<BoundArgInfo>& /*bound_so_far*/,
                        const LogicalType& /*expected_type*/) noexcept {
  return (arg_idx == 4) ? LogicalType{TypeId::INT8} : LogicalType{TypeId::TEXT};
}

LogicalType HintCasBytes(size_t arg_idx, size_t /*total_args*/,
                         const std::vector<BoundArgInfo>& /*bound_so_far*/,
                         const LogicalType& /*expected_type*/) noexcept {
  if (arg_idx == 2 || arg_idx == 3) {
    return LogicalType{TypeId::BYTEA};
  }
  if (arg_idx == 4) {
    return LogicalType{TypeId::INT8};
  }
  return LogicalType{TypeId::TEXT};
}

LogicalType HintMget(size_t arg_idx, size_t /*total_args*/,
                     const std::vector<BoundArgInfo>& /*bound_so_far*/,
                     const LogicalType& /*expected_type*/) noexcept {
  return (arg_idx == 1) ? LogicalType::Array(LogicalType{TypeId::TEXT})
                        : LogicalType{TypeId::TEXT};
}

template <TypeId kValElemId>
LogicalType HintMput(size_t arg_idx, size_t /*total_args*/,
                     const std::vector<BoundArgInfo>& /*bound_so_far*/,
                     const LogicalType& /*expected_type*/) noexcept {
  if (arg_idx == 1) {
    return LogicalType::Array(LogicalType{TypeId::TEXT});
  }
  if (arg_idx == 2) {
    return LogicalType::Array(LogicalType{kValElemId});
  }
  if (arg_idx == 3) {
    return LogicalType{TypeId::INT8};
  }
  return LogicalType{TypeId::TEXT};
}

LogicalType HintScanArgs(size_t arg_idx, size_t /*total_args*/,
                         const std::vector<BoundArgInfo>& /*bound_so_far*/,
                         const LogicalType& /*expected_type*/) noexcept {
  return (arg_idx == 2) ? LogicalType{TypeId::INT8} : LogicalType{TypeId::TEXT};
}

// -----------------------------------------------------------------------------
// Resolvers
// -----------------------------------------------------------------------------

template <TypeId kRetId>
Result<FunctionBindResult> ResolveTwoTextArgs(const ScalarFunction& /*self*/,
                                              const FunctionBindInput& input) {
  auto a0 = CoerceToTextArg(input.func_name, input.args[0]);
  if (!a0.ok()) {
    return a0.status();
  }
  auto a1 = CoerceToTextArg(input.func_name, input.args[1]);
  if (!a1.ok()) {
    return a1.status();
  }
  return FunctionBindResult{
      .return_type = LogicalType{kRetId},
      .arg_actions = {std::move(a0.value()), std::move(a1.value())},
  };
}

template <bool kAsBytes>
Result<FunctionBindResult> ResolvePut(const ScalarFunction& /*self*/,
                                      const FunctionBindInput& input) {
  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());

  auto a0 = CoerceToTextArg(input.func_name, input.args[0]);
  if (!a0.ok()) {
    return a0.status();
  }
  actions.push_back(std::move(a0.value()));

  auto a1 = CoerceToTextArg(input.func_name, input.args[1]);
  if (!a1.ok()) {
    return a1.status();
  }
  actions.push_back(std::move(a1.value()));

  auto a2 = kAsBytes ? CoerceToByteaArg(input.func_name, input.args[2])
                     : CoerceToTextArg(input.func_name, input.args[2]);
  if (!a2.ok()) {
    return a2.status();
  }
  actions.push_back(std::move(a2.value()));

  if (input.args.size() >= 4u) {
    auto a3 = CoerceToInt8Arg(input.func_name, input.args[3]);
    if (!a3.ok()) {
      return a3.status();
    }
    actions.push_back(std::move(a3.value()));
  }

  if (input.args.size() >= 5u) {
    auto a4 = CoerceToTextArg(input.func_name, input.args[4]);
    if (!a4.ok()) {
      return a4.status();
    }
    actions.push_back(std::move(a4.value()));
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::BOOLEAN},
      .arg_actions = std::move(actions),
  };
}

template <TypeId kRetId>
Result<FunctionBindResult> ResolveTwoTextOptInt8(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());

  auto a0 = CoerceToTextArg(input.func_name, input.args[0]);
  if (!a0.ok()) {
    return a0.status();
  }
  actions.push_back(std::move(a0.value()));

  auto a1 = CoerceToTextArg(input.func_name, input.args[1]);
  if (!a1.ok()) {
    return a1.status();
  }
  actions.push_back(std::move(a1.value()));

  if (input.args.size() >= 3u) {
    auto a2 = CoerceToInt8Arg(input.func_name, input.args[2]);
    if (!a2.ok()) {
      return a2.status();
    }
    actions.push_back(std::move(a2.value()));
  }

  return FunctionBindResult{
      .return_type = LogicalType{kRetId},
      .arg_actions = std::move(actions),
  };
}

template <bool kAsBytes>
Result<FunctionBindResult> ResolveCas(const ScalarFunction& /*self*/,
                                      const FunctionBindInput& input) {
  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());

  auto a0 = CoerceToTextArg(input.func_name, input.args[0]);
  if (!a0.ok()) {
    return a0.status();
  }
  actions.push_back(std::move(a0.value()));

  auto a1 = CoerceToTextArg(input.func_name, input.args[1]);
  if (!a1.ok()) {
    return a1.status();
  }
  actions.push_back(std::move(a1.value()));

  auto a2 = kAsBytes ? CoerceToByteaArg(input.func_name, input.args[2])
                     : CoerceToTextArg(input.func_name, input.args[2]);
  if (!a2.ok()) {
    return a2.status();
  }
  actions.push_back(std::move(a2.value()));

  auto a3 = kAsBytes ? CoerceToByteaArg(input.func_name, input.args[3])
                     : CoerceToTextArg(input.func_name, input.args[3]);
  if (!a3.ok()) {
    return a3.status();
  }
  actions.push_back(std::move(a3.value()));

  if (input.args.size() >= 5u) {
    auto a4 = CoerceToInt8Arg(input.func_name, input.args[4]);
    if (!a4.ok()) {
      return a4.status();
    }
    actions.push_back(std::move(a4.value()));
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::BOOLEAN},
      .arg_actions = std::move(actions),
  };
}

template <TypeId kRetElemId>
Result<FunctionBindResult> ResolveMget(const ScalarFunction& /*self*/,
                                       const FunctionBindInput& input) {
  auto a0 = CoerceToTextArg(input.func_name, input.args[0]);
  if (!a0.ok()) {
    return a0.status();
  }
  auto a1 = CoerceToArrayArg(input.func_name, input.args[1], TypeId::TEXT);
  if (!a1.ok()) {
    return a1.status();
  }
  return FunctionBindResult{
      .return_type = LogicalType::Array(LogicalType{kRetElemId}),
      .arg_actions = {std::move(a0.value()), std::move(a1.value())},
  };
}

template <TypeId kValElemId>
Result<FunctionBindResult> ResolveMput(const ScalarFunction& /*self*/,
                                       const FunctionBindInput& input) {
  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());

  auto a0 = CoerceToTextArg(input.func_name, input.args[0]);
  if (!a0.ok()) {
    return a0.status();
  }
  actions.push_back(std::move(a0.value()));

  auto a1 = CoerceToArrayArg(input.func_name, input.args[1], TypeId::TEXT);
  if (!a1.ok()) {
    return a1.status();
  }
  actions.push_back(std::move(a1.value()));

  auto a2 = CoerceToArrayArg(input.func_name, input.args[2], kValElemId);
  if (!a2.ok()) {
    return a2.status();
  }
  actions.push_back(std::move(a2.value()));

  if (input.args.size() >= 4u) {
    auto a3 = CoerceToInt8Arg(input.func_name, input.args[3]);
    if (!a3.ok()) {
      return a3.status();
    }
    actions.push_back(std::move(a3.value()));
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::INT8},
      .arg_actions = std::move(actions),
  };
}

Result<FunctionBindResult> ResolveCompact(const ScalarFunction& /*self*/,
                                          const FunctionBindInput& /*input*/) {
  return FunctionBindResult{
      .return_type = LogicalType{TypeId::BOOLEAN},
      .arg_actions = {},
  };
}

// -----------------------------------------------------------------------------
// Scalar Row Evaluators
// -----------------------------------------------------------------------------

template <bool kAsBytes>
Status EvalGetRow(const LogicalType& /*return_type*/,
                  const std::vector<Vector>& arg_vecs, size_t in_idx,
                  Vector* dst, size_t out_idx, const FunctionContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  auto kv_res =
      RequireKvStore(ctx, kAsBytes ? "rocksql_kv_get_bytes" : "rocksql_kv_get",
                     /*mutating=*/false);
  if (!kv_res.ok()) {
    return kv_res.status();
  }

  auto res = kv_res.value()->Get(arg_vecs[0].GetText(in_idx),
                                 arg_vecs[1].GetText(in_idx));
  if (!res.ok()) {
    return res.status();
  }
  if (!res.value().has_value()) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  if constexpr (kAsBytes) {
    dst->SetBytea(out_idx, *res.value());
  } else {
    dst->SetText(out_idx, *res.value());
  }
  return Status::Ok();
}

template <bool kAsBytes>
Status EvalPutRow(const LogicalType& /*return_type*/,
                  const std::vector<Vector>& arg_vecs, size_t in_idx,
                  Vector* dst, size_t out_idx, const FunctionContext* ctx) {
  auto kv_res =
      RequireKvStore(ctx, kAsBytes ? "rocksql_kv_put_bytes" : "rocksql_kv_put",
                     /*mutating=*/true);
  if (!kv_res.ok()) {
    return kv_res.status();
  }

  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx) ||
      arg_vecs[2].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const std::string_view ns = arg_vecs[0].GetText(in_idx);
  const std::string_view key = arg_vecs[1].GetText(in_idx);
  const std::string_view val =
      kAsBytes ? arg_vecs[2].GetBytea(in_idx) : arg_vecs[2].GetText(in_idx);

  int64_t ttl_ms = 0;
  if (arg_vecs.size() >= 4u && !arg_vecs[3].IsNull(in_idx)) {
    ttl_ms = arg_vecs[3].GetInt8(in_idx);
  }

  KvPutCondition condition = KvPutCondition::NONE;
  if (arg_vecs.size() >= 5u && !arg_vecs[4].IsNull(in_idx)) {
    auto mode_res = ParsePutMode(arg_vecs[4].GetText(in_idx));
    if (!mode_res.ok()) {
      return mode_res.status();
    }
    condition = mode_res.value();
  }

  auto res = kv_res.value()->Put(ns, key, val,
                                 KvWriteOptions{
                                     .ttl_ms = ttl_ms,
                                     .condition = condition,
                                     .sync_wal = ctx->kv_sync_wal,
                                 });
  if (!res.ok()) {
    return res.status();
  }

  dst->SetBool(out_idx, res.value());
  return Status::Ok();
}

Status EvalDelRow(const LogicalType& /*return_type*/,
                  const std::vector<Vector>& arg_vecs, size_t in_idx,
                  Vector* dst, size_t out_idx, const FunctionContext* ctx) {
  auto kv_res = RequireKvStore(ctx, "rocksql_kv_del", /*mutating=*/true);
  if (!kv_res.ok()) {
    return kv_res.status();
  }

  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  auto res =
      kv_res.value()->Delete(arg_vecs[0].GetText(in_idx),
                             arg_vecs[1].GetText(in_idx), ctx->kv_sync_wal);
  if (!res.ok()) {
    return res.status();
  }

  dst->SetBool(out_idx, res.value());
  return Status::Ok();
}

Status EvalDelPrefixRow(const LogicalType& /*return_type*/,
                        const std::vector<Vector>& arg_vecs, size_t in_idx,
                        Vector* dst, size_t out_idx,
                        const FunctionContext* ctx) {
  auto kv_res = RequireKvStore(ctx, "rocksql_kv_del_prefix", /*mutating=*/true);
  if (!kv_res.ok()) {
    return kv_res.status();
  }

  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  Status st = kv_res.value()->DeletePrefix(arg_vecs[0].GetText(in_idx),
                                           arg_vecs[1].GetText(in_idx),
                                           ctx->kv_sync_wal);
  if (!st.ok()) {
    return st;
  }

  dst->SetBool(out_idx, true);
  return Status::Ok();
}

Status EvalExistsRow(const LogicalType& /*return_type*/,
                     const std::vector<Vector>& arg_vecs, size_t in_idx,
                     Vector* dst, size_t out_idx, const FunctionContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  auto kv_res = RequireKvStore(ctx, "rocksql_kv_exists", /*mutating=*/false);
  if (!kv_res.ok()) {
    return kv_res.status();
  }

  auto res = kv_res.value()->Exists(arg_vecs[0].GetText(in_idx),
                                    arg_vecs[1].GetText(in_idx));
  if (!res.ok()) {
    return res.status();
  }

  dst->SetBool(out_idx, res.value());
  return Status::Ok();
}

Status EvalTtlRow(const LogicalType& /*return_type*/,
                  const std::vector<Vector>& arg_vecs, size_t in_idx,
                  Vector* dst, size_t out_idx, const FunctionContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  auto kv_res = RequireKvStore(ctx, "rocksql_kv_ttl", /*mutating=*/false);
  if (!kv_res.ok()) {
    return kv_res.status();
  }

  auto res = kv_res.value()->TtlMs(arg_vecs[0].GetText(in_idx),
                                   arg_vecs[1].GetText(in_idx));
  if (!res.ok()) {
    return res.status();
  }

  dst->SetInt8(out_idx, res.value());
  return Status::Ok();
}

Status EvalExpireRow(const LogicalType& /*return_type*/,
                     const std::vector<Vector>& arg_vecs, size_t in_idx,
                     Vector* dst, size_t out_idx, const FunctionContext* ctx) {
  auto kv_res = RequireKvStore(ctx, "rocksql_kv_expire", /*mutating=*/true);
  if (!kv_res.ok()) {
    return kv_res.status();
  }

  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx) ||
      arg_vecs[2].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  auto res = kv_res.value()->Expire(
      arg_vecs[0].GetText(in_idx), arg_vecs[1].GetText(in_idx),
      arg_vecs[2].GetInt8(in_idx), ctx->kv_sync_wal);
  if (!res.ok()) {
    return res.status();
  }

  dst->SetBool(out_idx, res.value());
  return Status::Ok();
}

Status EvalIncrRow(const LogicalType& /*return_type*/,
                   const std::vector<Vector>& arg_vecs, size_t in_idx,
                   Vector* dst, size_t out_idx, const FunctionContext* ctx) {
  auto kv_res = RequireKvStore(ctx, "rocksql_kv_incr", /*mutating=*/true);
  if (!kv_res.ok()) {
    return kv_res.status();
  }

  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }
  if (arg_vecs.size() >= 3u && arg_vecs[2].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const int64_t delta =
      (arg_vecs.size() >= 3u) ? arg_vecs[2].GetInt8(in_idx) : int64_t{1};
  auto res = kv_res.value()->IncrBy(arg_vecs[0].GetText(in_idx),
                                    arg_vecs[1].GetText(in_idx), delta,
                                    ctx->kv_sync_wal);
  if (!res.ok()) {
    return res.status();
  }

  dst->SetInt8(out_idx, res.value());
  return Status::Ok();
}

template <bool kAsBytes>
Status EvalCasRow(const LogicalType& /*return_type*/,
                  const std::vector<Vector>& arg_vecs, size_t in_idx,
                  Vector* dst, size_t out_idx, const FunctionContext* ctx) {
  auto kv_res =
      RequireKvStore(ctx, kAsBytes ? "rocksql_kv_cas_bytes" : "rocksql_kv_cas",
                     /*mutating=*/true);
  if (!kv_res.ok()) {
    return kv_res.status();
  }

  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const std::string_view ns = arg_vecs[0].GetText(in_idx);
  const std::string_view key = arg_vecs[1].GetText(in_idx);

  std::optional<std::string_view> expected;
  if (!arg_vecs[2].IsNull(in_idx)) {
    expected =
        kAsBytes ? arg_vecs[2].GetBytea(in_idx) : arg_vecs[2].GetText(in_idx);
  }

  std::optional<std::string_view> new_val;
  if (!arg_vecs[3].IsNull(in_idx)) {
    new_val =
        kAsBytes ? arg_vecs[3].GetBytea(in_idx) : arg_vecs[3].GetText(in_idx);
  }

  int64_t ttl_ms = 0;
  if (arg_vecs.size() >= 5u && !arg_vecs[4].IsNull(in_idx)) {
    ttl_ms = arg_vecs[4].GetInt8(in_idx);
  }

  auto res = kv_res.value()->CompareAndSwap(ns, key, expected, new_val, ttl_ms,
                                            ctx->kv_sync_wal);
  if (!res.ok()) {
    return res.status();
  }

  dst->SetBool(out_idx, res.value());
  return Status::Ok();
}

template <bool kAsBytes>
Status EvalMgetRow(const LogicalType& return_type,
                   const std::vector<Vector>& arg_vecs, size_t in_idx,
                   Vector* dst, size_t out_idx, const FunctionContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  auto kv_res = RequireKvStore(
      ctx, kAsBytes ? "rocksql_kv_mget_bytes" : "rocksql_kv_mget",
      /*mutating=*/false);
  if (!kv_res.ok()) {
    return kv_res.status();
  }

  const std::string_view ns = arg_vecs[0].GetText(in_idx);
  const Value keys_val = arg_vecs[1].GetValue(in_idx);
  const auto& elems = keys_val.GetArray();

  // Separate non-NULL keys for one batched native `MultiGet`; NULL key elements
  // map directly to NULL slots in the output array.
  std::vector<std::string_view> live_keys;
  std::vector<size_t> live_positions;
  live_keys.reserve(elems.size());
  live_positions.reserve(elems.size());
  for (size_t i = 0; i < elems.size(); ++i) {
    if (!elems[i].IsNull()) {
      live_keys.push_back(elems[i].GetText());
      live_positions.push_back(i);
    }
  }

  std::vector<Value> out_elems(elems.size(), Value::Null());
  auto res = kv_res.value()->MultiGet(ns, live_keys);
  if (!res.ok()) {
    return res.status();
  }
  const auto& fetched = res.value();
  for (size_t j = 0; j < live_positions.size(); ++j) {
    if (fetched[j].has_value()) {
      if constexpr (kAsBytes) {
        out_elems[live_positions[j]] = Value::MakeBytea(*fetched[j]);
      } else {
        out_elems[live_positions[j]] = Value::MakeText(*fetched[j]);
      }
    }
  }

  dst->SetValue(out_idx, Value::MakeArray(return_type, std::move(out_elems)));
  return Status::Ok();
}

template <bool kAsBytes>
Status EvalMputRow(const LogicalType& /*return_type*/,
                   const std::vector<Vector>& arg_vecs, size_t in_idx,
                   Vector* dst, size_t out_idx, const FunctionContext* ctx) {
  auto kv_res = RequireKvStore(
      ctx, kAsBytes ? "rocksql_kv_mput_bytes" : "rocksql_kv_mput",
      /*mutating=*/true);
  if (!kv_res.ok()) {
    return kv_res.status();
  }

  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx) ||
      arg_vecs[2].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const std::string_view ns = arg_vecs[0].GetText(in_idx);
  const Value keys_val = arg_vecs[1].GetValue(in_idx);
  const Value vals_val = arg_vecs[2].GetValue(in_idx);
  const auto& k_elems = keys_val.GetArray();
  const auto& v_elems = vals_val.GetArray();

  if (k_elems.size() != v_elems.size()) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "KV mput keys array length ({}) must equal values array length ({})",
        k_elems.size(), v_elems.size());
  }

  int64_t ttl_ms = 0;
  if (arg_vecs.size() >= 4u && !arg_vecs[3].IsNull(in_idx)) {
    ttl_ms = arg_vecs[3].GetInt8(in_idx);
  }

  std::vector<std::pair<std::string_view, std::string_view>> pairs;
  pairs.reserve(k_elems.size());
  for (size_t i = 0; i < k_elems.size(); ++i) {
    if (k_elems[i].IsNull() || v_elems[i].IsNull()) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "KV mput array elements cannot be NULL");
    }
    const std::string_view kv_v = kAsBytes
                                      ? std::string_view(v_elems[i].GetBytea())
                                      : std::string_view(v_elems[i].GetText());
    pairs.emplace_back(k_elems[i].GetText(), kv_v);
  }

  auto res = kv_res.value()->MultiPut(ns, pairs, ttl_ms, ctx->kv_sync_wal);
  if (!res.ok()) {
    return res.status();
  }

  dst->SetInt8(out_idx, res.value());
  return Status::Ok();
}

Status EvalCompactRow(const LogicalType& /*return_type*/,
                      const std::vector<Vector>& /*arg_vecs*/,
                      size_t /*in_idx*/, Vector* dst, size_t out_idx,
                      const FunctionContext* ctx) {
  auto kv_res = RequireKvStore(ctx, "rocksql_kv_compact", /*mutating=*/true);
  if (!kv_res.ok()) {
    return kv_res.status();
  }

  std::atomic<bool> canceled{false};
  struct CancelHookGuard {
    SessionActivity* activity = nullptr;
    ~CancelHookGuard() {
      if (activity != nullptr) {
        activity->ClearWaitCancelCallback();
      }
    }
  } guard{ctx != nullptr ? ctx->activity : nullptr};

  if (guard.activity != nullptr) {
    if (Status cancel_st = guard.activity->CheckCancelled(); !cancel_st.ok()) {
      return cancel_st;
    }
    guard.activity->SetWaitCancelCallback(
        [&canceled]() { canceled.store(true, std::memory_order_release); });
    if (Status cancel_st = guard.activity->CheckCancelled(); !cancel_st.ok()) {
      return cancel_st;
    }
  }

  Status st =
      kv_res.value()->Compact(guard.activity != nullptr ? &canceled : nullptr);
  if (!st.ok()) {
    if (guard.activity != nullptr) {
      if (Status cancel_st = guard.activity->CheckCancelled();
          !cancel_st.ok()) {
        return cancel_st;
      }
    }
    return st;
  }

  dst->SetBool(out_idx, true);
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// Streaming Table-Valued Functions (`rocksql_kv_scan` & `rocksql_kv_scan_bytes`)
// -----------------------------------------------------------------------------

template <bool kAsBytes>
Result<TableFuncResolveResult> ResolveKvScan(const TableFunction& /*self*/,
                                             const FunctionBindInput& input) {
  TableFuncResolveResult out;
  out.arg_actions.reserve(input.args.size());

  auto a0 = CoerceToTextArg(input.func_name, input.args[0]);
  if (!a0.ok()) {
    return a0.status();
  }
  out.arg_actions.push_back(std::move(a0.value()));

  if (input.args.size() >= 2u) {
    auto a1 = CoerceToTextArg(input.func_name, input.args[1]);
    if (!a1.ok()) {
      return a1.status();
    }
    out.arg_actions.push_back(std::move(a1.value()));
  }

  if (input.args.size() >= 3u) {
    auto a2 = CoerceToInt8Arg(input.func_name, input.args[2]);
    if (!a2.ok()) {
      return a2.status();
    }
    out.arg_actions.push_back(std::move(a2.value()));
  }

  if (input.args.size() >= 4u) {
    auto a3 = CoerceToTextArg(input.func_name, input.args[3]);
    if (!a3.ok()) {
      return a3.status();
    }
    out.arg_actions.push_back(std::move(a3.value()));
  }

  out.columns.push_back(TableFuncColumn{"key", LogicalType{TypeId::TEXT}});
  out.columns.push_back(TableFuncColumn{
      "value", LogicalType{kAsBytes ? TypeId::BYTEA : TypeId::TEXT}});
  out.columns.push_back(TableFuncColumn{"ttl_ms", LogicalType{TypeId::INT8}});
  return out;
}

template <bool kAsBytes>
struct KvScanState final : public TableFuncState {
  std::unique_ptr<KvPrefixScanCursor> cursor;
  std::optional<int64_t> limit_rows;
  int64_t emitted_rows = 0;
  SessionActivity* activity = nullptr;
  bool project_key = true;
  bool project_value = true;
  bool project_ttl = true;
  bool done = false;
};

template <bool kAsBytes>
Result<std::unique_ptr<TableFuncState>> InitKvScan(
    const TableFunction& /*self*/, const std::vector<Value>& args,
    const TableFuncBindData* /*bind_data*/,
    const std::vector<LogicalType>& /*output_types*/,
    const FunctionContext* ctx) {
  auto state = std::make_unique<KvScanState<kAsBytes>>();

  if (args.empty() || args[0].IsNull()) {
    state->done = true;
    return state;
  }

  if (ctx == nullptr || ctx->kv_store == nullptr) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR, "{} requires an active KV store",
        kAsBytes ? "rocksql_kv_scan_bytes" : "rocksql_kv_scan");
  }
  state->activity = ctx->activity;

  const std::string_view ns = args[0].GetText();
  const std::string_view prefix = (args.size() >= 2u && !args[1].IsNull())
                                      ? std::string_view(args[1].GetText())
                                      : std::string_view();
  if (args.size() >= 3u && !args[2].IsNull()) {
    const int64_t lim = args[2].GetInt8();
    if (lim < 0) {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "KV scan limit_rows must be non-negative (got {})",
                            lim);
    }
    state->limit_rows = lim;
  }

  const std::string_view after_key = (args.size() >= 4u && !args[3].IsNull())
                                         ? std::string_view(args[3].GetText())
                                         : std::string_view();

  if (!ctx->projected_columns.empty() && ctx->projected_columns.size() >= 3u) {
    state->project_key = (ctx->projected_columns[0] != 0u);
    state->project_value = (ctx->projected_columns[1] != 0u);
    state->project_ttl = (ctx->projected_columns[2] != 0u);
  }

  // Always construct/validate via `NewPrefixScanCursor` even when `limit_rows
  // == 0` so invalid namespaces or oversized prefixes consistently fail with
  // `22023`.
  auto cur_res = ctx->kv_store->NewPrefixScanCursor(ns, prefix, after_key);
  if (!cur_res.ok()) {
    return cur_res.status();
  }
  if (state->limit_rows.has_value() && *state->limit_rows == 0) {
    state->done = true;
    return state;
  }
  state->cursor = std::move(cur_res).value();
  return state;
}

template <bool kAsBytes>
Result<bool> ScanKvChunk(TableFuncState* base_state, DataChunk* out) {
  auto* state = static_cast<KvScanState<kAsBytes>*>(base_state);
  if (state->done || state->cursor == nullptr) {
    out->SetCardinality(0u);
    return false;
  }

  size_t batch_cap = std::min<size_t>(out->capacity(), kStandardVectorSize);
  if (state->limit_rows.has_value()) {
    const int64_t remaining = *state->limit_rows - state->emitted_rows;
    if (remaining <= 0) {
      state->done = true;
      out->SetCardinality(0u);
      return false;
    }
    batch_cap = std::min<size_t>(batch_cap, static_cast<size_t>(remaining));
  }

  out->Reset();
  Vector& key_vec = out->data(0);
  Vector& val_vec = out->data(1);
  Vector& ttl_vec = out->data(2);

  size_t rows = 0u;
  std::string_view k;
  std::string_view v;
  int64_t ttl_ms = -1;

  while (rows < batch_cap) {
    if (state->activity != nullptr && (rows & 127u) == 0u) {
      if (Status st = state->activity->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    auto next_res = state->cursor->Next(&k, &v, &ttl_ms);
    if (!next_res.ok()) {
      return next_res.status();
    }
    if (!next_res.value()) {
      state->done = true;
      break;
    }

    if (state->project_key) {
      key_vec.SetText(rows, k);
    } else {
      key_vec.SetNull(rows);
    }

    if (state->project_value) {
      if constexpr (kAsBytes) {
        val_vec.SetBytea(rows, v);
      } else {
        val_vec.SetText(rows, v);
      }
    } else {
      val_vec.SetNull(rows);
    }

    if (state->project_ttl) {
      ttl_vec.SetInt8(rows, ttl_ms);
    } else {
      ttl_vec.SetNull(rows);
    }

    ++rows;
  }

  state->emitted_rows += static_cast<int64_t>(rows);
  if (state->limit_rows.has_value() &&
      state->emitted_rows >= *state->limit_rows) {
    state->done = true;
  }
  out->SetCardinality(rows);
  return rows > 0u;
}

}  // namespace

// =============================================================================
// Public Registration Entry Point
// =============================================================================

void RegisterKvBuiltins(FunctionRegistry& registry) {
  // 1. Point Reads
  registry.RegisterScalar(ScalarFunction{
      .name = "rocksql_kv_get",
      .explain_name = "rocksql_kv_get",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::VOLATILE,
      .arg_hint = &HintTextArgs,
      .resolve = &ResolveTwoTextArgs<TypeId::TEXT>,
      .eval = &RunKvRowLoop<&EvalGetRow<false>>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "rocksql_kv_get_bytes",
      .explain_name = "rocksql_kv_get_bytes",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::VOLATILE,
      .arg_hint = &HintTextArgs,
      .resolve = &ResolveTwoTextArgs<TypeId::BYTEA>,
      .eval = &RunKvRowLoop<&EvalGetRow<true>>,
      .is_strict = true,
  });

  // 2. Conditional / TTL Writes
  registry.RegisterScalar(ScalarFunction{
      .name = "rocksql_kv_put",
      .explain_name = "rocksql_kv_put",
      .aliases = {},
      .min_args = 3,
      .max_args = 5,
      .volatility = FunctionVolatility::VOLATILE,
      .arg_hint = &HintPutText,
      .resolve = &ResolvePut<false>,
      .eval = &RunKvRowLoop<&EvalPutRow<false>>,
      .is_strict = false,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "rocksql_kv_put_bytes",
      .explain_name = "rocksql_kv_put_bytes",
      .aliases = {},
      .min_args = 3,
      .max_args = 5,
      .volatility = FunctionVolatility::VOLATILE,
      .arg_hint = &HintPutBytes,
      .resolve = &ResolvePut<true>,
      .eval = &RunKvRowLoop<&EvalPutRow<true>>,
      .is_strict = false,
  });

  // 3. Deletes
  registry.RegisterScalar(ScalarFunction{
      .name = "rocksql_kv_del",
      .explain_name = "rocksql_kv_del",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::VOLATILE,
      .arg_hint = &HintTextArgs,
      .resolve = &ResolveTwoTextArgs<TypeId::BOOLEAN>,
      .eval = &RunKvRowLoop<&EvalDelRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "rocksql_kv_del_prefix",
      .explain_name = "rocksql_kv_del_prefix",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::VOLATILE,
      .arg_hint = &HintTextArgs,
      .resolve = &ResolveTwoTextArgs<TypeId::BOOLEAN>,
      .eval = &RunKvRowLoop<&EvalDelPrefixRow>,
      .is_strict = true,
  });

  // 4. Existence & TTL
  registry.RegisterScalar(ScalarFunction{
      .name = "rocksql_kv_exists",
      .explain_name = "rocksql_kv_exists",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::VOLATILE,
      .arg_hint = &HintTextArgs,
      .resolve = &ResolveTwoTextArgs<TypeId::BOOLEAN>,
      .eval = &RunKvRowLoop<&EvalExistsRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "rocksql_kv_ttl",
      .explain_name = "rocksql_kv_ttl",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::VOLATILE,
      .arg_hint = &HintTextArgs,
      .resolve = &ResolveTwoTextArgs<TypeId::INT8>,
      .eval = &RunKvRowLoop<&EvalTtlRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "rocksql_kv_expire",
      .explain_name = "rocksql_kv_expire",
      .aliases = {},
      .min_args = 3,
      .max_args = 3,
      .volatility = FunctionVolatility::VOLATILE,
      .arg_hint = &HintExpireOrIncr,
      .resolve = &ResolveTwoTextOptInt8<TypeId::BOOLEAN>,
      .eval = &RunKvRowLoop<&EvalExpireRow>,
      .is_strict = true,
  });

  // 5. Atomic Counter & CAS
  registry.RegisterScalar(ScalarFunction{
      .name = "rocksql_kv_incr",
      .explain_name = "rocksql_kv_incr",
      .aliases = {},
      .min_args = 2,
      .max_args = 3,
      .volatility = FunctionVolatility::VOLATILE,
      .arg_hint = &HintExpireOrIncr,
      .resolve = &ResolveTwoTextOptInt8<TypeId::INT8>,
      .eval = &RunKvRowLoop<&EvalIncrRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "rocksql_kv_cas",
      .explain_name = "rocksql_kv_cas",
      .aliases = {},
      .min_args = 4,
      .max_args = 5,
      .volatility = FunctionVolatility::VOLATILE,
      .arg_hint = &HintCasText,
      .resolve = &ResolveCas<false>,
      .eval = &RunKvRowLoop<&EvalCasRow<false>>,
      .is_strict = false,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "rocksql_kv_cas_bytes",
      .explain_name = "rocksql_kv_cas_bytes",
      .aliases = {},
      .min_args = 4,
      .max_args = 5,
      .volatility = FunctionVolatility::VOLATILE,
      .arg_hint = &HintCasBytes,
      .resolve = &ResolveCas<true>,
      .eval = &RunKvRowLoop<&EvalCasRow<true>>,
      .is_strict = false,
  });

  // 6. Batch Operations
  registry.RegisterScalar(ScalarFunction{
      .name = "rocksql_kv_mget",
      .explain_name = "rocksql_kv_mget",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::VOLATILE,
      .arg_hint = &HintMget,
      .resolve = &ResolveMget<TypeId::TEXT>,
      .eval = &RunKvRowLoop<&EvalMgetRow<false>>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "rocksql_kv_mget_bytes",
      .explain_name = "rocksql_kv_mget_bytes",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::VOLATILE,
      .arg_hint = &HintMget,
      .resolve = &ResolveMget<TypeId::BYTEA>,
      .eval = &RunKvRowLoop<&EvalMgetRow<true>>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "rocksql_kv_mput",
      .explain_name = "rocksql_kv_mput",
      .aliases = {},
      .min_args = 3,
      .max_args = 4,
      .volatility = FunctionVolatility::VOLATILE,
      .arg_hint = &HintMput<TypeId::TEXT>,
      .resolve = &ResolveMput<TypeId::TEXT>,
      .eval = &RunKvRowLoop<&EvalMputRow<false>>,
      .is_strict = false,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "rocksql_kv_mput_bytes",
      .explain_name = "rocksql_kv_mput_bytes",
      .aliases = {},
      .min_args = 3,
      .max_args = 4,
      .volatility = FunctionVolatility::VOLATILE,
      .arg_hint = &HintMput<TypeId::BYTEA>,
      .resolve = &ResolveMput<TypeId::BYTEA>,
      .eval = &RunKvRowLoop<&EvalMputRow<true>>,
      .is_strict = false,
  });

  // 7. Manual Compaction
  registry.RegisterScalar(ScalarFunction{
      .name = "rocksql_kv_compact",
      .explain_name = "rocksql_kv_compact",
      .aliases = {},
      .min_args = 0,
      .max_args = 0,
      .volatility = FunctionVolatility::VOLATILE,
      .arg_hint = nullptr,
      .resolve = &ResolveCompact,
      .eval = &RunKvRowLoop<&EvalCompactRow>,
      .is_strict = false,
  });

  // 8. Streaming Prefix-Scan TVFs
  registry.RegisterTable(TableFunction{
      .name = "rocksql_kv_scan",
      .aliases = {},
      .min_args = 1,
      .max_args = 4,
      .arg_hint = &HintScanArgs,
      .resolve = &ResolveKvScan<false>,
      .init = &InitKvScan<false>,
      .scan = &ScanKvChunk<false>,
  });

  registry.RegisterTable(TableFunction{
      .name = "rocksql_kv_scan_bytes",
      .aliases = {},
      .min_args = 1,
      .max_args = 4,
      .arg_hint = &HintScanArgs,
      .resolve = &ResolveKvScan<true>,
      .init = &InitKvScan<true>,
      .scan = &ScanKvChunk<true>,
  });
}

}  // namespace rocksql::function_detail
