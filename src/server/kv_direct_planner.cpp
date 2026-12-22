// =============================================================================
// server/kv_direct_planner.cpp — AST-to-KvDirectPlan Compiler & Direct Executor
// =============================================================================

#include "server/kv_direct_planner.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "parser/ast.hpp"
#include "storage/kv_store.hpp"

namespace rocksql {
namespace {

struct KvOpSpec {
  KvDirectOp op;
  bool is_mutating;
  size_t min_args;
  size_t max_args;
  LogicalType return_type;
};

[[nodiscard]] std::optional<KvOpSpec> LookupKvOpSpec(std::string_view fn_name) {
  if (fn_name == "rocksql_kv_get") {
    return KvOpSpec{KvDirectOp::GET, false, 2, 2, LogicalType{TypeId::TEXT}};
  }
  if (fn_name == "rocksql_kv_get_bytes") {
    return KvOpSpec{KvDirectOp::GET_BYTES, false, 2, 2,
                    LogicalType{TypeId::BYTEA}};
  }
  if (fn_name == "rocksql_kv_put") {
    return KvOpSpec{KvDirectOp::PUT, true, 3, 5, LogicalType{TypeId::BOOLEAN}};
  }
  if (fn_name == "rocksql_kv_put_bytes") {
    return KvOpSpec{KvDirectOp::PUT_BYTES, true, 3, 5,
                    LogicalType{TypeId::BOOLEAN}};
  }
  if (fn_name == "rocksql_kv_del") {
    return KvOpSpec{KvDirectOp::DEL, true, 2, 2, LogicalType{TypeId::BOOLEAN}};
  }
  if (fn_name == "rocksql_kv_del_prefix") {
    return KvOpSpec{KvDirectOp::DEL_PREFIX, true, 2, 2,
                    LogicalType{TypeId::BOOLEAN}};
  }
  if (fn_name == "rocksql_kv_exists") {
    return KvOpSpec{KvDirectOp::EXISTS, false, 2, 2,
                    LogicalType{TypeId::BOOLEAN}};
  }
  if (fn_name == "rocksql_kv_ttl") {
    return KvOpSpec{KvDirectOp::TTL, false, 2, 2, LogicalType{TypeId::INT8}};
  }
  if (fn_name == "rocksql_kv_expire") {
    return KvOpSpec{KvDirectOp::EXPIRE, true, 3, 3,
                    LogicalType{TypeId::BOOLEAN}};
  }
  if (fn_name == "rocksql_kv_incr") {
    return KvOpSpec{KvDirectOp::INCR, true, 2, 3, LogicalType{TypeId::INT8}};
  }
  if (fn_name == "rocksql_kv_cas") {
    return KvOpSpec{KvDirectOp::CAS, true, 4, 5, LogicalType{TypeId::BOOLEAN}};
  }
  if (fn_name == "rocksql_kv_cas_bytes") {
    return KvOpSpec{KvDirectOp::CAS_BYTES, true, 4, 5,
                    LogicalType{TypeId::BOOLEAN}};
  }
  if (fn_name == "rocksql_kv_mget") {
    return KvOpSpec{KvDirectOp::MGET, false, 2, 2,
                    LogicalType::Array(LogicalType{TypeId::TEXT})};
  }
  if (fn_name == "rocksql_kv_mget_bytes") {
    return KvOpSpec{KvDirectOp::MGET_BYTES, false, 2, 2,
                    LogicalType::Array(LogicalType{TypeId::BYTEA})};
  }
  if (fn_name == "rocksql_kv_mput") {
    return KvOpSpec{KvDirectOp::MPUT, true, 3, 4, LogicalType{TypeId::INT8}};
  }
  if (fn_name == "rocksql_kv_mput_bytes") {
    return KvOpSpec{KvDirectOp::MPUT_BYTES, true, 3, 4,
                    LogicalType{TypeId::INT8}};
  }
  return std::nullopt;
}

[[nodiscard]] LogicalType ExpectedArgType(KvDirectOp op, size_t arg_idx) {
  switch (op) {
    case KvDirectOp::GET:
    case KvDirectOp::GET_BYTES:
    case KvDirectOp::DEL:
    case KvDirectOp::DEL_PREFIX:
    case KvDirectOp::EXISTS:
    case KvDirectOp::TTL:
      return LogicalType{TypeId::TEXT};

    case KvDirectOp::PUT:
      return (arg_idx == 3u) ? LogicalType{TypeId::INT8}
                             : LogicalType{TypeId::TEXT};

    case KvDirectOp::PUT_BYTES:
      if (arg_idx == 2u) {
        return LogicalType{TypeId::BYTEA};
      }
      if (arg_idx == 3u) {
        return LogicalType{TypeId::INT8};
      }
      return LogicalType{TypeId::TEXT};

    case KvDirectOp::EXPIRE:
    case KvDirectOp::INCR:
      return (arg_idx == 2u) ? LogicalType{TypeId::INT8}
                             : LogicalType{TypeId::TEXT};

    case KvDirectOp::CAS:
      return (arg_idx == 4u) ? LogicalType{TypeId::INT8}
                             : LogicalType{TypeId::TEXT};

    case KvDirectOp::CAS_BYTES:
      if (arg_idx == 2u || arg_idx == 3u) {
        return LogicalType{TypeId::BYTEA};
      }
      if (arg_idx == 4u) {
        return LogicalType{TypeId::INT8};
      }
      return LogicalType{TypeId::TEXT};

    case KvDirectOp::MGET:
    case KvDirectOp::MGET_BYTES:
      return (arg_idx == 1u) ? LogicalType::Array(LogicalType{TypeId::TEXT})
                             : LogicalType{TypeId::TEXT};

    case KvDirectOp::MPUT:
      if (arg_idx == 1u || arg_idx == 2u) {
        return LogicalType::Array(LogicalType{TypeId::TEXT});
      }
      if (arg_idx == 3u) {
        return LogicalType{TypeId::INT8};
      }
      return LogicalType{TypeId::TEXT};

    case KvDirectOp::MPUT_BYTES:
      if (arg_idx == 1u) {
        return LogicalType::Array(LogicalType{TypeId::TEXT});
      }
      if (arg_idx == 2u) {
        return LogicalType::Array(LogicalType{TypeId::BYTEA});
      }
      if (arg_idx == 3u) {
        return LogicalType{TypeId::INT8};
      }
      return LogicalType{TypeId::TEXT};
  }
  return LogicalType{TypeId::TEXT};
}

[[nodiscard]] std::string_view OpFunctionName(KvDirectOp op) noexcept {
  switch (op) {
    case KvDirectOp::GET:
      return "rocksql_kv_get";
    case KvDirectOp::GET_BYTES:
      return "rocksql_kv_get_bytes";
    case KvDirectOp::PUT:
      return "rocksql_kv_put";
    case KvDirectOp::PUT_BYTES:
      return "rocksql_kv_put_bytes";
    case KvDirectOp::DEL:
      return "rocksql_kv_del";
    case KvDirectOp::DEL_PREFIX:
      return "rocksql_kv_del_prefix";
    case KvDirectOp::EXISTS:
      return "rocksql_kv_exists";
    case KvDirectOp::TTL:
      return "rocksql_kv_ttl";
    case KvDirectOp::EXPIRE:
      return "rocksql_kv_expire";
    case KvDirectOp::INCR:
      return "rocksql_kv_incr";
    case KvDirectOp::CAS:
      return "rocksql_kv_cas";
    case KvDirectOp::CAS_BYTES:
      return "rocksql_kv_cas_bytes";
    case KvDirectOp::MGET:
      return "rocksql_kv_mget";
    case KvDirectOp::MGET_BYTES:
      return "rocksql_kv_mget_bytes";
    case KvDirectOp::MPUT:
      return "rocksql_kv_mput";
    case KvDirectOp::MPUT_BYTES:
      return "rocksql_kv_mput_bytes";
  }
  return "rocksql_kv";
}

// Attempts to coerce a constant literal `Value` to `expected` with identical
// semantics to SQL literal binding (`INT4 -> INT8`, `TEXT literal -> BYTEA`,
// `NULL -> Null(expected)`). Returns `std::nullopt` on unsupported casts so
// the caller falls back to the full SQL `Binder`.
[[nodiscard]] std::optional<Value> CoerceLiteral(const Value& v,
                                                 const LogicalType& expected) {
  if (v.IsNull()) {
    return Value::Null(expected);
  }
  if (v.Type() == expected) {
    return v;
  }
  if (expected.id == TypeId::INT8 && v.Type().id == TypeId::INT4) {
    return Value::MakeInt8(static_cast<int64_t>(v.GetInt4()));
  }
  if (expected.id == TypeId::BYTEA && v.Type().id == TypeId::TEXT) {
    auto parsed = Value::ParseFromText(TypeId::BYTEA, v.GetText());
    if (!parsed.ok()) {
      return std::nullopt;
    }
    return std::move(parsed).value();
  }
  return std::nullopt;
}

// Extracts a literal or `$N` parameter source from an AST argument expression.
// Returns `false` if the expression requires full SQL expression evaluation.
[[nodiscard]] bool ExtractKvArg(const ast::Expr& expr,
                                const LogicalType& expected,
                                std::span<const LogicalType> param_hints,
                                std::vector<LogicalType>* inferred_param_types,
                                KvArgSource* out) {
  // Unwrap trivial explicit `TypeCastExpr` whose resolved target matches
  // `expected` (e.g., `'\x0102'::bytea`, `60000::bigint`, `$3::bytea`).
  if (expr.kind == ast::ExprKind::TYPE_CAST) {
    const auto& cast = static_cast<const ast::TypeCastExpr&>(expr);
    if (!cast.arg || !cast.type_ref.IsResolved() || cast.is_regclass ||
        cast.is_regtype || cast.target_type != expected) {
      return false;
    }
    return ExtractKvArg(*cast.arg, expected, param_hints, inferred_param_types,
                        out);
  }

  // Handle `$N` positional parameters.
  if (expr.kind == ast::ExprKind::PARAM) {
    const auto& p = static_cast<const ast::ParamExpr&>(expr);
    if (p.param_idx == 0u) {
      return false;
    }
    const size_t idx0 = static_cast<size_t>(p.param_idx - 1u);

    // Reject if caller explicitly supplied an incompatible parameter OID hint
    // (let `Binder` report the canonical type error or insert a runtime cast).
    LogicalType bound_param_type = expected;
    if (idx0 < param_hints.size() && param_hints[idx0].id != TypeId::SQL_NULL) {
      const LogicalType& hint = param_hints[idx0];
      if (hint == expected) {
        bound_param_type = hint;
      } else if (expected.id == TypeId::INT8 && hint.id == TypeId::INT4) {
        bound_param_type = hint;
      } else {
        return false;
      }
    }

    if (inferred_param_types->size() <= idx0) {
      inferred_param_types->resize(idx0 + 1u, LogicalType{TypeId::SQL_NULL});
    }
    if ((*inferred_param_types)[idx0].id == TypeId::SQL_NULL) {
      (*inferred_param_types)[idx0] = bound_param_type;
    } else if ((*inferred_param_types)[idx0] != bound_param_type) {
      return false;
    }

    out->param_index = p.param_idx;
    out->expected_type = expected;
    out->literal_value = Value::Null();
    return true;
  }

  // Handle unary `-` / `+` on integer literals (e.g., `rocksql_kv_incr('ns', 'k', -5)`).
  if (expr.kind == ast::ExprKind::UNARY_OP && expected.id == TypeId::INT8) {
    const auto& u = static_cast<const ast::UnaryOpExpr&>(expr);
    if (u.arg == nullptr || u.arg->kind != ast::ExprKind::LITERAL) {
      return false;
    }
    const Value& lit = static_cast<const ast::LiteralExpr&>(*u.arg).value;
    if (lit.IsNull()) {
      return false;
    }
    int64_t raw = 0;
    if (lit.Type().id == TypeId::INT4) {
      raw = static_cast<int64_t>(lit.GetInt4());
    } else if (lit.Type().id == TypeId::INT8) {
      raw = lit.GetInt8();
    } else {
      return false;
    }
    if (u.op == ast::UnaryOp::MINUS) {
      if (raw == std::numeric_limits<int64_t>::min()) {
        return false;
      }
      raw = -raw;
    } else if (u.op != ast::UnaryOp::PLUS) {
      return false;
    }
    out->param_index = 0u;
    out->expected_type = expected;
    out->literal_value = Value::MakeInt8(raw);
    return true;
  }

  // Handle direct constant literals.
  if (expr.kind == ast::ExprKind::LITERAL) {
    const Value& lit = static_cast<const ast::LiteralExpr&>(expr).value;
    auto coerced = CoerceLiteral(lit, expected);
    if (!coerced.has_value()) {
      return false;
    }
    out->param_index = 0u;
    out->expected_type = expected;
    out->literal_value = std::move(*coerced);
    return true;
  }

  return false;
}

[[nodiscard]] Result<KvPutCondition> ParseDirectPutMode(std::string_view mode) {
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

[[nodiscard]] const Value& ResolveArg(const KvArgSource& src,
                                      std::span<const Value> bound_params) {
  if (src.param_index > 0u) {
    return bound_params[static_cast<size_t>(src.param_index - 1u)];
  }
  return src.literal_value;
}

[[nodiscard]] int64_t ReadInt8Arg(const Value& v) noexcept {
  return (v.Type().id == TypeId::INT4) ? static_cast<int64_t>(v.GetInt4())
                                       : v.GetInt8();
}

}  // namespace

std::shared_ptr<const KvDirectPlan> TryCompileKvDirectPlan(
    const ast::Statement& stmt, std::span<const LogicalType> param_hints) {
  if (stmt.kind != ast::StmtKind::SELECT) {
    return nullptr;
  }
  const auto& sel = static_cast<const ast::SelectStmt&>(stmt);

  // Must be a pure single-target `SELECT rocksql_kv_<op>(...)` with zero
  // clauses (`FROM`, `WHERE`, `GROUP BY`, `HAVING`, `ORDER BY`, `LIMIT`, etc.).
  if (!sel.ctes.empty() || sel.set_op != ast::SetOpKind::NONE ||
      !sel.values_rows.empty() || sel.targets.size() != 1u ||
      sel.from_table.has_value() || sel.from_expr != nullptr ||
      sel.where_clause != nullptr || sel.distinct || !sel.group_by.empty() ||
      !sel.grouping_sets.empty() || sel.having != nullptr ||
      !sel.window_clause.empty() || !sel.order_by.empty() ||
      sel.limit != nullptr || sel.offset != nullptr ||
      !sel.locking_clauses.empty()) {
    return nullptr;
  }

  const ast::TargetEntry& target = sel.targets[0];
  if (target.expr == nullptr || target.expr->kind != ast::ExprKind::FUNC_CALL) {
    return nullptr;
  }

  const auto& call = static_cast<const ast::FuncCallExpr&>(*target.expr);
  if (call.agg_star || call.agg_distinct || !call.agg_order.empty() ||
      call.agg_filter != nullptr || call.over != nullptr ||
      call.is_internal_op || !call.arg_names.empty()) {
    return nullptr;
  }

  auto spec_opt = LookupKvOpSpec(call.func_name);
  if (!spec_opt.has_value()) {
    return nullptr;
  }
  const KvOpSpec& spec = *spec_opt;
  if (call.args.size() < spec.min_args || call.args.size() > spec.max_args) {
    return nullptr;
  }

  std::vector<LogicalType> inferred_param_types(param_hints.begin(),
                                                param_hints.end());
  std::vector<KvArgSource> compiled_args;
  compiled_args.reserve(call.args.size());

  for (size_t i = 0; i < call.args.size(); ++i) {
    if (call.args[i] == nullptr) {
      return nullptr;
    }
    KvArgSource arg_src;
    const LogicalType expected = ExpectedArgType(spec.op, i);
    if (!ExtractKvArg(*call.args[i], expected, param_hints,
                      &inferred_param_types, &arg_src)) {
      return nullptr;
    }
    compiled_args.push_back(std::move(arg_src));
  }

  // Every `$1 .. $N` slot must have a resolved non-NULL parameter type (no
  // unreferenced gaps like `$2` without `$1`).
  for (const LogicalType& pt : inferred_param_types) {
    if (pt.id == TypeId::SQL_NULL) {
      return nullptr;
    }
  }

  auto plan = std::make_shared<KvDirectPlan>();
  plan->op = spec.op;
  plan->is_mutating = spec.is_mutating;
  plan->args = std::move(compiled_args);
  plan->output_column = ColumnSchema{
      target.alias.empty() ? call.func_name : target.alias,
      spec.return_type,
  };
  plan->param_types = std::move(inferred_param_types);
  return plan;
}

Result<Value> ExecuteKvDirectPlan(const KvDirectPlan& plan,
                                  std::span<const Value> bound_params,
                                  KvStore* store, bool is_read_only_txn,
                                  std::optional<bool> sync_wal_override) {
  if (store == nullptr) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "{} requires an active KV store",
                          OpFunctionName(plan.op));
  }

  if (plan.is_mutating && is_read_only_txn) {
    return Status::Errorf(SqlState::READ_ONLY_SQL_TRANSACTION,
                          "cannot execute {} in a read-only transaction",
                          OpFunctionName(plan.op));
  }

  // Defensive parameter bounds verification before indexing `bound_params`.
  if (bound_params.size() < plan.param_types.size()) {
    return Status::Errorf(SqlState::INDETERMINATE_DATATYPE,
                          "there is no parameter ${}",
                          bound_params.size() + 1u);
  }
  for (const KvArgSource& arg : plan.args) {
    if (arg.param_index > 0u &&
        static_cast<size_t>(arg.param_index) > bound_params.size()) {
      return Status::Errorf(SqlState::INDETERMINATE_DATATYPE,
                            "there is no parameter ${}", arg.param_index);
    }
  }

  // Record direct-plan execution telemetry for `pg_catalog.rocksql_kv_stats`.
  store->RecordDirectPlanHit();

  const Value& ns_v = ResolveArg(plan.args[0], bound_params);
  const Value& key_or_keys_v = ResolveArg(plan.args[1], bound_params);

  if (ns_v.IsNull() || key_or_keys_v.IsNull()) {
    return Value::Null(plan.output_column.type);
  }

  const std::string_view ns = ns_v.GetText();

  switch (plan.op) {
    case KvDirectOp::GET:
    case KvDirectOp::GET_BYTES: {
      auto res = store->Get(ns, key_or_keys_v.GetText());
      if (!res.ok()) {
        return res.status();
      }
      if (!res.value().has_value()) {
        return Value::Null(plan.output_column.type);
      }
      return (plan.op == KvDirectOp::GET_BYTES)
                 ? Value::MakeBytea(std::move(*res.value()))
                 : Value::MakeText(std::move(*res.value()));
    }

    case KvDirectOp::PUT:
    case KvDirectOp::PUT_BYTES: {
      const Value& val_v = ResolveArg(plan.args[2], bound_params);
      if (val_v.IsNull()) {
        return Value::Null(plan.output_column.type);
      }
      KvWriteOptions opts;
      opts.sync_wal = sync_wal_override;
      if (plan.args.size() >= 4u) {
        const Value& ttl_v = ResolveArg(plan.args[3], bound_params);
        if (!ttl_v.IsNull()) {
          opts.ttl_ms = ReadInt8Arg(ttl_v);
        }
      }
      if (plan.args.size() >= 5u) {
        const Value& mode_v = ResolveArg(plan.args[4], bound_params);
        if (!mode_v.IsNull()) {
          auto cond_res = ParseDirectPutMode(mode_v.GetText());
          if (!cond_res.ok()) {
            return cond_res.status();
          }
          opts.condition = cond_res.value();
        }
      }

      const std::string_view payload = (plan.op == KvDirectOp::PUT_BYTES)
                                           ? std::string_view(val_v.GetBytea())
                                           : std::string_view(val_v.GetText());
      auto res = store->Put(ns, key_or_keys_v.GetText(), payload, opts);
      if (!res.ok()) {
        return res.status();
      }
      return Value::MakeBool(res.value());
    }

    case KvDirectOp::DEL: {
      auto res = store->Delete(ns, key_or_keys_v.GetText(), sync_wal_override);
      if (!res.ok()) {
        return res.status();
      }
      return Value::MakeBool(res.value());
    }

    case KvDirectOp::DEL_PREFIX: {
      Status st =
          store->DeletePrefix(ns, key_or_keys_v.GetText(), sync_wal_override);
      if (!st.ok()) {
        return st;
      }
      return Value::MakeBool(true);
    }

    case KvDirectOp::EXISTS: {
      auto res = store->Exists(ns, key_or_keys_v.GetText());
      if (!res.ok()) {
        return res.status();
      }
      return Value::MakeBool(res.value());
    }

    case KvDirectOp::TTL: {
      auto res = store->TtlMs(ns, key_or_keys_v.GetText());
      if (!res.ok()) {
        return res.status();
      }
      return Value::MakeInt8(res.value());
    }

    case KvDirectOp::EXPIRE: {
      const Value& ttl_v = ResolveArg(plan.args[2], bound_params);
      if (ttl_v.IsNull()) {
        return Value::Null(plan.output_column.type);
      }
      auto res = store->Expire(ns, key_or_keys_v.GetText(), ReadInt8Arg(ttl_v),
                               sync_wal_override);
      if (!res.ok()) {
        return res.status();
      }
      return Value::MakeBool(res.value());
    }

    case KvDirectOp::INCR: {
      int64_t delta = 1;
      if (plan.args.size() >= 3u) {
        const Value& delta_v = ResolveArg(plan.args[2], bound_params);
        if (delta_v.IsNull()) {
          return Value::Null(plan.output_column.type);
        }
        delta = ReadInt8Arg(delta_v);
      }
      auto res =
          store->IncrBy(ns, key_or_keys_v.GetText(), delta, sync_wal_override);
      if (!res.ok()) {
        return res.status();
      }
      return Value::MakeInt8(res.value());
    }

    case KvDirectOp::CAS:
    case KvDirectOp::CAS_BYTES: {
      const bool as_bytes = (plan.op == KvDirectOp::CAS_BYTES);
      const Value& exp_v = ResolveArg(plan.args[2], bound_params);
      const Value& new_v = ResolveArg(plan.args[3], bound_params);

      std::optional<std::string_view> expected;
      if (!exp_v.IsNull()) {
        expected = as_bytes ? std::string_view(exp_v.GetBytea())
                            : std::string_view(exp_v.GetText());
      }

      std::optional<std::string_view> new_val;
      if (!new_v.IsNull()) {
        new_val = as_bytes ? std::string_view(new_v.GetBytea())
                           : std::string_view(new_v.GetText());
      }

      int64_t ttl_ms = 0;
      if (plan.args.size() >= 5u) {
        const Value& ttl_v = ResolveArg(plan.args[4], bound_params);
        if (!ttl_v.IsNull()) {
          ttl_ms = ReadInt8Arg(ttl_v);
        }
      }

      auto res = store->CompareAndSwap(ns, key_or_keys_v.GetText(), expected,
                                       new_val, ttl_ms, sync_wal_override);
      if (!res.ok()) {
        return res.status();
      }
      return Value::MakeBool(res.value());
    }

    case KvDirectOp::MGET:
    case KvDirectOp::MGET_BYTES: {
      const bool as_bytes = (plan.op == KvDirectOp::MGET_BYTES);
      const auto& elems = key_or_keys_v.GetArray();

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
      auto res = store->MultiGet(ns, live_keys);
      if (!res.ok()) {
        return res.status();
      }
      const auto& fetched = res.value();
      for (size_t j = 0; j < live_positions.size(); ++j) {
        if (fetched[j].has_value()) {
          out_elems[live_positions[j]] = as_bytes
                                             ? Value::MakeBytea(*fetched[j])
                                             : Value::MakeText(*fetched[j]);
        }
      }

      return Value::MakeArray(plan.output_column.type, std::move(out_elems));
    }

    case KvDirectOp::MPUT:
    case KvDirectOp::MPUT_BYTES: {
      const bool as_bytes = (plan.op == KvDirectOp::MPUT_BYTES);
      const Value& vals_v = ResolveArg(plan.args[2], bound_params);
      if (vals_v.IsNull()) {
        return Value::Null(plan.output_column.type);
      }
      const auto& k_elems = key_or_keys_v.GetArray();
      const auto& v_elems = vals_v.GetArray();
      if (k_elems.size() != v_elems.size()) {
        return Status::Errorf(
            SqlState::INVALID_PARAMETER_VALUE,
            "KV mput keys array length ({}) must equal values array length "
            "({})",
            k_elems.size(), v_elems.size());
      }

      int64_t ttl_ms = 0;
      if (plan.args.size() >= 4u) {
        const Value& ttl_v = ResolveArg(plan.args[3], bound_params);
        if (!ttl_v.IsNull()) {
          ttl_ms = ReadInt8Arg(ttl_v);
        }
      }

      std::vector<std::pair<std::string_view, std::string_view>> pairs;
      pairs.reserve(k_elems.size());
      for (size_t i = 0; i < k_elems.size(); ++i) {
        if (k_elems[i].IsNull() || v_elems[i].IsNull()) {
          return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                               "KV mput array elements cannot be NULL");
        }
        const std::string_view v_str =
            as_bytes ? std::string_view(v_elems[i].GetBytea())
                     : std::string_view(v_elems[i].GetText());
        pairs.emplace_back(k_elems[i].GetText(), v_str);
      }

      auto res = store->MultiPut(ns, pairs, ttl_ms, sync_wal_override);
      if (!res.ok()) {
        return res.status();
      }
      return Value::MakeInt8(res.value());
    }
  }

  return Status::Error(SqlState::INTERNAL_ERROR, "unknown KvDirectOp");
}

}  // namespace rocksql
