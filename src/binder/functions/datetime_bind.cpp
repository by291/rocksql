// =============================================================================
// binder/functions/datetime_bind.cpp — Built-In Date/Time Function Binders
// =============================================================================

#include "binder/functions/builtin_binders.hpp"

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "binder/functions/function_bind_helpers.hpp"
#include "function/function_registry.hpp"

namespace rocksql::binder_function_detail {
namespace {

using function_detail::BindIntArg;
using function_detail::BindTextArg;
using function_detail::MakeScalarFunc;

Result<std::unique_ptr<BoundExpr>> BindFloatArg(
    std::string_view func_name, const ast::Expr& ast_arg,
    const binder_detail::BindContext& ctx) {
  auto res =
      binder_detail::BindExpr(ast_arg, ctx, LogicalType{TypeId::FLOAT8});
  if (!res.ok()) {
    return res.status();
  }

  std::unique_ptr<BoundExpr> arg = std::move(res.value());
  const LogicalType t = arg->return_type;
  if (t.IsNumeric() || t.id == TypeId::SQL_NULL ||
      (t.id == TypeId::TEXT && binder_detail::IsStringLiteral(ast_arg))) {
    return binder_detail::EnsureCast(std::move(arg),
                                     LogicalType{TypeId::FLOAT8});
  }

  return Status::Error(
      SqlState::UNDEFINED_FUNCTION,
      "function " + std::string(func_name) + " expects numeric argument, got " +
          t.Name());
}

// -----------------------------------------------------------------------------
// 1. Clock & Transaction Timestamps
//    `now()` / `transaction_timestamp()` / `current_timestamp([p])`
//    `statement_timestamp()`, `clock_timestamp()`, `current_date()`,
//    `localtimestamp([p])`
// -----------------------------------------------------------------------------

template <TypeId RetType, bool AllowOptionalPrecision>
Result<std::unique_ptr<BoundExpr>> BindClockFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  const size_t max_arity = AllowOptionalPrecision ? 1 : 0;
  if (fc.args.size() > max_arity) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + " expects at most " +
            std::to_string(max_arity) + " argument(s), got " +
            std::to_string(fc.args.size()));
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  if (fc.args.size() == 1) {
    auto prec_res =
        BindIntArg(fc.func_name, *fc.args[0], ctx, LogicalType{TypeId::INT4});
    if (!prec_res.ok()) {
      return prec_res.status();
    }
    args.push_back(std::move(prec_res.value()));
  }

  return MakeScalarFunc(self, LogicalType{RetType}, std::move(args));
}
Result<std::unique_ptr<BoundExpr>> BindTimezoneFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 2) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function timezone expects 2 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto zone_res = BindTextArg(fc.func_name, *fc.args[0], ctx);
  if (!zone_res.ok()) {
    return zone_res.status();
  }

  auto ts_res = binder_detail::BindExpr(*fc.args[1], ctx);
  if (!ts_res.ok()) {
    return ts_res.status();
  }

  std::unique_ptr<BoundExpr> ts = std::move(ts_res.value());
  const LogicalType ts_type = ts->return_type;
  LogicalType ret_type{TypeId::INVALID};

  if (ts_type.id == TypeId::TIMESTAMPTZ) {
    ret_type = LogicalType{TypeId::TIMESTAMP};
  } else if (ts_type.id == TypeId::TIMESTAMP) {
    ret_type = LogicalType{TypeId::TIMESTAMPTZ};
  } else if (ts_type.id == TypeId::DATE) {
    ts = binder_detail::EnsureCast(std::move(ts),
                                   LogicalType{TypeId::TIMESTAMP});
    ret_type = LogicalType{TypeId::TIMESTAMPTZ};
  } else if (ts_type.id == TypeId::SQL_NULL ||
             (ts_type.id == TypeId::TEXT &&
              binder_detail::IsStringLiteral(*fc.args[1]))) {
    ts = binder_detail::EnsureCast(std::move(ts),
                                   LogicalType{TypeId::TIMESTAMPTZ});
    ret_type = LogicalType{TypeId::TIMESTAMP};
  } else {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function timezone(text, " + ts_type.Name() + ") does not exist");
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(zone_res.value()));
  args.push_back(std::move(ts));
  return MakeScalarFunc(self, ret_type, std::move(args));
}
Result<std::unique_ptr<BoundExpr>> BindExtractFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 2) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + " expects 2 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto field_res = BindTextArg(fc.func_name, *fc.args[0], ctx);
  if (!field_res.ok()) {
    return field_res.status();
  }

  auto src_res = binder_detail::BindExpr(*fc.args[1], ctx);
  if (!src_res.ok()) {
    return src_res.status();
  }

  std::unique_ptr<BoundExpr> src = std::move(src_res.value());
  const LogicalType src_type = src->return_type;
  if (src_type.id != TypeId::DATE && src_type.id != TypeId::TIMESTAMP &&
      src_type.id != TypeId::TIMESTAMPTZ && src_type.id != TypeId::INTERVAL &&
      src_type.id != TypeId::SQL_NULL) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + "(text, " + src_type.Name() +
            ") does not exist");
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(field_res.value()));
  args.push_back(std::move(src));
  return MakeScalarFunc(self, LogicalType{TypeId::FLOAT8}, std::move(args));
}
Result<std::unique_ptr<BoundExpr>> BindDateTruncFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() < 2 || fc.args.size() > 3) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function date_trunc expects 2 or 3 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto field_res = BindTextArg(fc.func_name, *fc.args[0], ctx);
  if (!field_res.ok()) {
    return field_res.status();
  }

  auto src_res = binder_detail::BindExpr(*fc.args[1], ctx);
  if (!src_res.ok()) {
    return src_res.status();
  }

  std::unique_ptr<BoundExpr> src = std::move(src_res.value());
  LogicalType src_type = src->return_type;
  if (src_type.id == TypeId::DATE) {
    src = binder_detail::EnsureCast(std::move(src),
                                    LogicalType{TypeId::TIMESTAMP});
    src_type = LogicalType{TypeId::TIMESTAMP};
  }

  if (fc.args.size() == 3) {
    // 3-argument `date_trunc(field, timestamptz, tz)` only applies to
    // `TIMESTAMPTZ` (per PostgreSQL).
    if (src_type.id != TypeId::TIMESTAMPTZ && src_type.id != TypeId::SQL_NULL) {
      return Status::Error(
          SqlState::UNDEFINED_FUNCTION,
          "function date_trunc(text, " + src_type.Name() +
              ", text) does not exist");
    }
    if (src_type.id == TypeId::SQL_NULL) {
      src = binder_detail::EnsureCast(std::move(src),
                                      LogicalType{TypeId::TIMESTAMPTZ});
      src_type = LogicalType{TypeId::TIMESTAMPTZ};
    }

    auto tz_res = BindTextArg(fc.func_name, *fc.args[2], ctx);
    if (!tz_res.ok()) {
      return tz_res.status();
    }

    std::vector<std::unique_ptr<BoundExpr>> args;
    args.push_back(std::move(field_res.value()));
    args.push_back(std::move(src));
    args.push_back(std::move(tz_res.value()));
    return MakeScalarFunc(self, LogicalType{TypeId::TIMESTAMPTZ},
                          std::move(args));
  }

  if (src_type.id != TypeId::TIMESTAMP && src_type.id != TypeId::TIMESTAMPTZ &&
      src_type.id != TypeId::INTERVAL && src_type.id != TypeId::SQL_NULL) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function date_trunc(text, " + src_type.Name() + ") does not exist");
  }

  const LogicalType ret_type = (src_type.id == TypeId::SQL_NULL)
                                   ? LogicalType{TypeId::TIMESTAMP}
                                   : src_type;
  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(field_res.value()));
  args.push_back(std::move(src));
  return MakeScalarFunc(self, ret_type, std::move(args));
}
Result<std::unique_ptr<BoundExpr>> BindAgeFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.empty() || fc.args.size() > 2) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function age expects 1 or 2 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto a_res = binder_detail::BindExpr(*fc.args[0], ctx);
  if (!a_res.ok()) {
    return a_res.status();
  }
  std::unique_ptr<BoundExpr> a = std::move(a_res.value());

  if (fc.args.size() == 1) {
    if (a->return_type.id == TypeId::DATE) {
      a = binder_detail::EnsureCast(std::move(a),
                                    LogicalType{TypeId::TIMESTAMP});
    } else if (a->return_type.id != TypeId::TIMESTAMP &&
               a->return_type.id != TypeId::TIMESTAMPTZ &&
               a->return_type.id != TypeId::SQL_NULL) {
      return Status::Error(
          SqlState::UNDEFINED_FUNCTION,
          "function age(" + a->return_type.Name() + ") does not exist");
    }

    std::vector<std::unique_ptr<BoundExpr>> args;
    args.push_back(std::move(a));
    return MakeScalarFunc(self, LogicalType{TypeId::INTERVAL}, std::move(args));
  }

  auto b_res = binder_detail::BindExpr(*fc.args[1], ctx);
  if (!b_res.ok()) {
    return b_res.status();
  }
  std::unique_ptr<BoundExpr> b = std::move(b_res.value());

  auto is_ts_like = [](TypeId id) {
    return id == TypeId::DATE || id == TypeId::TIMESTAMP ||
           id == TypeId::TIMESTAMPTZ || id == TypeId::SQL_NULL;
  };
  if (!is_ts_like(a->return_type.id) || !is_ts_like(b->return_type.id)) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function age(" + a->return_type.Name() + ", " + b->return_type.Name() +
            ") does not exist");
  }

  const TypeId common_id =
      (a->return_type.id == TypeId::TIMESTAMPTZ ||
       b->return_type.id == TypeId::TIMESTAMPTZ)
          ? TypeId::TIMESTAMPTZ
          : TypeId::TIMESTAMP;
  a = binder_detail::EnsureCast(std::move(a), LogicalType{common_id});
  b = binder_detail::EnsureCast(std::move(b), LogicalType{common_id});

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(a));
  args.push_back(std::move(b));
  return MakeScalarFunc(self, LogicalType{TypeId::INTERVAL}, std::move(args));
}

// Computes exact PostgreSQL symbolic calendar age (`a - b`) matching PG's
// `timestamp_age` borrow rules across microseconds, seconds, minutes, hours,
Result<std::unique_ptr<BoundExpr>> BindMakeDate(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 3) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function make_date expects 3 arguments, got " +
            std::to_string(fc.args.size()));
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.reserve(3);
  for (size_t i = 0; i < 3; ++i) {
    auto res =
        BindIntArg(fc.func_name, *fc.args[i], ctx, LogicalType{TypeId::INT4});
    if (!res.ok()) {
      return res.status();
    }
    args.push_back(std::move(res.value()));
  }

  return MakeScalarFunc(self, LogicalType{TypeId::DATE}, std::move(args));
}
template <bool WithTz>
Result<std::unique_ptr<BoundExpr>> BindMakeTimestamp(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  const size_t min_a = 6;
  const size_t max_a = WithTz ? 7 : 6;
  if (fc.args.size() < min_a || fc.args.size() > max_a) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function " + fc.func_name + " expects " +
            (WithTz ? "6 or 7" : "6") + " arguments, got " +
            std::to_string(fc.args.size()));
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.reserve(fc.args.size());
  for (size_t i = 0; i < 5; ++i) {
    auto res =
        BindIntArg(fc.func_name, *fc.args[i], ctx, LogicalType{TypeId::INT4});
    if (!res.ok()) {
      return res.status();
    }
    args.push_back(std::move(res.value()));
  }

  auto sec_res = BindFloatArg(fc.func_name, *fc.args[5], ctx);
  if (!sec_res.ok()) {
    return sec_res.status();
  }
  args.push_back(std::move(sec_res.value()));

  if (fc.args.size() == 7) {
    auto tz_res = BindTextArg(fc.func_name, *fc.args[6], ctx);
    if (!tz_res.ok()) {
      return tz_res.status();
    }
    args.push_back(std::move(tz_res.value()));
  }

  return MakeScalarFunc(
      self, LogicalType{WithTz ? TypeId::TIMESTAMPTZ : TypeId::TIMESTAMP},
      std::move(args));
}
Result<std::unique_ptr<BoundExpr>> BindMakeInterval(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() > 7) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function make_interval expects at most 7 arguments, got " +
            std::to_string(fc.args.size()));
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.reserve(fc.args.size());
  for (size_t i = 0; i < fc.args.size(); ++i) {
    if (i < 6) {
      auto res =
          BindIntArg(fc.func_name, *fc.args[i], ctx, LogicalType{TypeId::INT4});
      if (!res.ok()) {
        return res.status();
      }
      args.push_back(std::move(res.value()));
    } else {
      auto res = BindFloatArg(fc.func_name, *fc.args[i], ctx);
      if (!res.ok()) {
        return res.status();
      }
      args.push_back(std::move(res.value()));
    }
  }

  return MakeScalarFunc(self, LogicalType{TypeId::INTERVAL}, std::move(args));
}
Result<std::unique_ptr<BoundExpr>> BindToCharFunc(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType /*expected_type*/) {
  if (fc.args.size() != 2) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function to_char expects 2 arguments, got " +
            std::to_string(fc.args.size()));
  }

  auto val_res = binder_detail::BindExpr(*fc.args[0], ctx);
  if (!val_res.ok()) {
    return val_res.status();
  }
  std::unique_ptr<BoundExpr> val = std::move(val_res.value());
  const TypeId val_id = val->return_type.id;
  if (val_id != TypeId::DATE && val_id != TypeId::TIMESTAMP &&
      val_id != TypeId::TIMESTAMPTZ && val_id != TypeId::INTERVAL &&
      val_id != TypeId::SQL_NULL) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function to_char(" + val->return_type.Name() +
            ", text) does not exist");
  }

  auto fmt_res = BindTextArg(fc.func_name, *fc.args[1], ctx);
  if (!fmt_res.ok()) {
    return fmt_res.status();
  }

  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(val));
  args.push_back(std::move(fmt_res.value()));
  return MakeScalarFunc(self, LogicalType{TypeId::TEXT}, std::move(args));
}

}  // namespace

void AttachDateTimeBinders(FunctionRegistry& registry) {
  registry.AttachScalarBinder("now", &BindClockFunc<TypeId::TIMESTAMPTZ, true>);
  registry.AttachScalarBinder("statement_timestamp",
                              &BindClockFunc<TypeId::TIMESTAMPTZ, false>);
  registry.AttachScalarBinder("clock_timestamp",
                              &BindClockFunc<TypeId::TIMESTAMPTZ, false>);
  registry.AttachScalarBinder("current_date",
                              &BindClockFunc<TypeId::DATE, false>);
  registry.AttachScalarBinder("localtimestamp",
                              &BindClockFunc<TypeId::TIMESTAMP, true>);
  registry.AttachScalarBinder("timezone", &BindTimezoneFunc);
  registry.AttachScalarBinder("extract", &BindExtractFunc);
  registry.AttachScalarBinder("date_trunc", &BindDateTruncFunc);
  registry.AttachScalarBinder("age", &BindAgeFunc);
  registry.AttachScalarBinder("make_date", &BindMakeDate);
  registry.AttachScalarBinder("make_timestamp", &BindMakeTimestamp<false>);
  registry.AttachScalarBinder("make_timestamptz", &BindMakeTimestamp<true>);
  registry.AttachScalarBinder("make_interval", &BindMakeInterval);
  registry.AttachScalarBinder("to_char", &BindToCharFunc);
}

}  // namespace rocksql::binder_function_detail
