// =============================================================================
// function/builtins/datetime.cpp — Clock, Timezone, Extract, Trunc & Age
// =============================================================================
//
// Self-contained metadata, type resolution, and vectorized evaluation for
// PostgreSQL date/time clock, timezone conversion, extraction, truncation, and
// symbolic calendar age functions:
//   - `now`/`transaction_timestamp`/`current_timestamp`, `statement_timestamp`,
//     `clock_timestamp`, `current_date`, `localtimestamp`
//   - `timezone`, `extract`/`date_part`, `date_trunc`, `age`
// =============================================================================

#include "function/builtins/builtin_registration.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "common/base/text_utils.hpp"
#include "common/types/timezone.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/vector.hpp"
#include "function/builtins/datetime_internal.hpp"
#include "function/eval_helpers.hpp"
#include "function/function_bind.hpp"
#include "function/function_context.hpp"
#include "function/function_registry.hpp"
#include "function/scalar_function.hpp"

namespace rocksql::function_detail {
namespace {

using dt_internal::DayOfWeekSun0;
using dt_internal::DayOfYear;
using dt_internal::DecomposedTimestamp;
using dt_internal::DecomposePgDate;
using dt_internal::DecomposePgTimestamp;
using dt_internal::IsoDayOfWeekMon1;
using dt_internal::IsoYearAndWeek;

constexpr std::array<int64_t, 7> kFracDivisors = {
    1'000'000LL, 100'000LL, 10'000LL, 1'000LL, 100LL, 10LL, 1LL};

// Rounds a PG microsecond timestamp to `precision` fractional digits (`0..6`).
Result<int64_t> RoundTimestampPrecision(int64_t pg_usecs, int32_t precision) {
  if (precision < 0 || precision > 6) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "TIMESTAMP precision {} must be between 0 and 6",
                          precision);
  }
  if (precision == 6) {
    return pg_usecs;
  }

  const int64_t unit = kFracDivisors[static_cast<size_t>(precision)];
  const auto [days, tod] = datetime_utils::FloorDivTimestamp(pg_usecs);
  const int64_t rounded_tod = ((tod + unit / 2) / unit) * unit;
  const int64_t delta = rounded_tod - tod;

  int64_t out = 0;
  if (__builtin_add_overflow(pg_usecs, delta, &out)) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "timestamp out of range");
  }
  return out;
}

std::string ToLowerField(std::string_view raw) {
  std::string out;
  out.reserve(raw.size());
  for (char ch : raw) {
    out.push_back(text_utils::ToLowerAscii(ch));
  }
  return out;
}

int64_t PgCentury(int64_t year) noexcept {
  if (year > 0) {
    return (year + 99) / 100;
  }
  return -((-year + 100) / 100);
}

int64_t PgMillennium(int64_t year) noexcept {
  if (year > 0) {
    return (year + 999) / 1000;
  }
  return -((-year + 1000) / 1000);
}

double PgUsecsToUnixEpochSeconds(int64_t pg_usecs) noexcept {
  const int64_t whole_pg_sec = pg_usecs / kUsecsPerSec;
  const int64_t rem_usec = pg_usecs % kUsecsPerSec;
  return static_cast<double>(whole_pg_sec + kPgEpochUnixSec) +
         static_cast<double>(rem_usec) / 1e6;
}

Result<int64_t> ComposeCheckedTimestamp(int64_t year, unsigned month,
                                        unsigned day, int hour, int minute,
                                        int second, int usec) {
  const int64_t pg_days = datetime_utils::PgDaysFromCivil(year, month, day);
  int64_t day_usecs = 0;
  if (__builtin_mul_overflow(pg_days, kUsecsPerDay, &day_usecs)) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "timestamp out of range");
  }

  const int64_t tod_usecs =
      (static_cast<int64_t>(hour) * 3600LL +
       static_cast<int64_t>(minute) * 60LL + static_cast<int64_t>(second)) *
          kUsecsPerSec +
      static_cast<int64_t>(usec);

  int64_t total = 0;
  if (__builtin_add_overflow(day_usecs, tod_usecs, &total)) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "timestamp out of range");
  }
  return total;
}

int64_t ReadTxnStartUsecs(const FunctionContext* ctx) noexcept {
  if (ctx != nullptr && ctx->txn_start_pg_usecs != 0) {
    return ctx->txn_start_pg_usecs;
  }
  return datetime_utils::CurrentUtcPgUsecs();
}

int64_t ReadStmtStartUsecs(const FunctionContext* ctx) noexcept {
  if (ctx != nullptr && ctx->stmt_start_pg_usecs != 0) {
    return ctx->stmt_start_pg_usecs;
  }
  return ReadTxnStartUsecs(ctx);
}

// -----------------------------------------------------------------------------
// 1. Clock & Transaction Timestamps
// -----------------------------------------------------------------------------

template <TypeId RetType, bool AllowOptionalPrecision>
Result<FunctionBindResult> ResolveClockFunc(const ScalarFunction& /*self*/,
                                            const FunctionBindInput& input) {
  const size_t max_arity = AllowOptionalPrecision ? 1 : 0;
  if (input.args.size() > max_arity) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects at most {} argument(s), got {}",
                          input.func_name, max_arity, input.args.size());
  }

  std::vector<BoundArgAction> actions;
  if (input.args.size() == 1) {
    auto prec_res =
        CheckIntArg(input.func_name, input.args[0], LogicalType{TypeId::INT4});
    if (!prec_res.ok()) {
      return prec_res.status();
    }
    actions.push_back(std::move(prec_res.value()));
  }

  return FunctionBindResult{
      .return_type = LogicalType{RetType},
      .arg_actions = std::move(actions),
  };
}

Status EvalNowRow(const LogicalType& /*return_type*/,
                  const std::vector<Vector>& arg_vecs, size_t in_idx,
                  Vector* dst, size_t out_idx, const FunctionContext* ctx) {
  int64_t utc_usecs = ReadTxnStartUsecs(ctx);
  if (!arg_vecs.empty()) {
    if (arg_vecs[0].IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
    auto rounded =
        RoundTimestampPrecision(utc_usecs, arg_vecs[0].GetInt4(in_idx));
    if (!rounded.ok()) {
      return rounded.status();
    }
    utc_usecs = rounded.value();
  }

  dst->SetTimestampTz(out_idx, utc_usecs);
  return Status::Ok();
}

Status EvalStatementTimestampRow(const LogicalType& /*return_type*/,
                                 const std::vector<Vector>& /*arg_vecs*/,
                                 size_t /*in_idx*/, Vector* dst, size_t out_idx,
                                 const FunctionContext* ctx) {
  dst->SetTimestampTz(out_idx, ReadStmtStartUsecs(ctx));
  return Status::Ok();
}

Status EvalClockTimestampRow(const LogicalType& /*return_type*/,
                             const std::vector<Vector>& /*arg_vecs*/,
                             size_t /*in_idx*/, Vector* dst, size_t out_idx,
                             const FunctionContext* /*ctx*/) {
  dst->SetTimestampTz(out_idx, datetime_utils::CurrentUtcPgUsecs());
  return Status::Ok();
}

Status EvalCurrentDateRow(const LogicalType& /*return_type*/,
                          const std::vector<Vector>& /*arg_vecs*/,
                          size_t /*in_idx*/, Vector* dst, size_t out_idx,
                          const FunctionContext* ctx) {
  const int64_t utc_usecs = ReadTxnStartUsecs(ctx);
  const TimeZoneSpec* tz =
      (ctx != nullptr) ? ctx->TimeZone() : UtcTimeZone().get();
  const LocalTimeInfo local = tz->UtcToLocal(utc_usecs);
  const auto [pg_days, tod] =
      datetime_utils::FloorDivTimestamp(local.local_pg_usecs);
  (void)tod;
  dst->SetDate(out_idx, static_cast<int32_t>(pg_days));
  return Status::Ok();
}

Status EvalLocalTimestampRow(const LogicalType& /*return_type*/,
                             const std::vector<Vector>& arg_vecs, size_t in_idx,
                             Vector* dst, size_t out_idx,
                             const FunctionContext* ctx) {
  const int64_t utc_usecs = ReadTxnStartUsecs(ctx);
  const TimeZoneSpec* tz =
      (ctx != nullptr) ? ctx->TimeZone() : UtcTimeZone().get();
  int64_t local_usecs = tz->UtcToLocal(utc_usecs).local_pg_usecs;

  if (!arg_vecs.empty()) {
    if (arg_vecs[0].IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
    auto rounded =
        RoundTimestampPrecision(local_usecs, arg_vecs[0].GetInt4(in_idx));
    if (!rounded.ok()) {
      return rounded.status();
    }
    local_usecs = rounded.value();
  }

  dst->SetTimestamp(out_idx, local_usecs);
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 2. timezone(zone text, ts timestamp | timestamptz) (`AT TIME ZONE`)
// -----------------------------------------------------------------------------

LogicalType HintTextArg0(size_t arg_idx, size_t /*total_args*/,
                         const std::vector<BoundArgInfo>& /*bound*/,
                         const LogicalType& /*expected_type*/) noexcept {
  return (arg_idx == 0) ? LogicalType{TypeId::TEXT}
                        : LogicalType{TypeId::INVALID};
}

LogicalType HintDateTruncArgs(size_t arg_idx, size_t /*total_args*/,
                              const std::vector<BoundArgInfo>& /*bound*/,
                              const LogicalType& /*expected_type*/) noexcept {
  return (arg_idx == 0 || arg_idx == 2) ? LogicalType{TypeId::TEXT}
                                        : LogicalType{TypeId::INVALID};
}

Result<FunctionBindResult> ResolveTimezoneFunc(const ScalarFunction& /*self*/,
                                               const FunctionBindInput& input) {
  if (input.args.size() != 2) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function timezone expects 2 arguments, got {}",
                          input.args.size());
  }

  auto zone_res = CheckTextArg(input.func_name, input.args[0]);
  if (!zone_res.ok()) {
    return zone_res.status();
  }

  const BoundArgInfo& ts_arg = input.args[1];
  const LogicalType& ts_type = ts_arg.type;
  LogicalType ret_type{TypeId::INVALID};
  BoundArgAction ts_action = BoundArgAction::Keep();

  if (ts_type.id == TypeId::TIMESTAMPTZ) {
    ret_type = LogicalType{TypeId::TIMESTAMP};
  } else if (ts_type.id == TypeId::TIMESTAMP) {
    ret_type = LogicalType{TypeId::TIMESTAMPTZ};
  } else if (ts_type.id == TypeId::DATE) {
    ts_action = BoundArgAction::Cast(LogicalType{TypeId::TIMESTAMP});
    ret_type = LogicalType{TypeId::TIMESTAMPTZ};
  } else if (ts_type.id == TypeId::SQL_NULL ||
             (ts_type.id == TypeId::TEXT && ts_arg.is_string_literal)) {
    ts_action = BoundArgAction::Cast(LogicalType{TypeId::TIMESTAMPTZ});
    ret_type = LogicalType{TypeId::TIMESTAMP};
  } else {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function timezone(text, {}) does not exist",
                          ts_type.Name());
  }

  return FunctionBindResult{
      .return_type = ret_type,
      .arg_actions = {std::move(zone_res.value()), std::move(ts_action)},
  };
}

Status EvalTimezoneRow(const LogicalType& /*return_type*/,
                       const std::vector<Vector>& arg_vecs, size_t in_idx,
                       Vector* dst, size_t out_idx,
                       const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  auto tz_res = ResolveTimeZone(arg_vecs[0].GetText(in_idx));
  if (!tz_res.ok()) {
    return tz_res.status();
  }

  const TimeZoneSpec& tz = *tz_res.value();
  if (arg_vecs[1].type().id == TypeId::TIMESTAMPTZ) {
    const LocalTimeInfo local =
        tz.UtcToLocal(arg_vecs[1].GetTimestampTz(in_idx));
    dst->SetTimestamp(out_idx, local.local_pg_usecs);
  } else {
    const int64_t utc_usecs = tz.LocalToUtc(arg_vecs[1].GetTimestamp(in_idx));
    dst->SetTimestampTz(out_idx, utc_usecs);
  }

  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 3. extract(field, source) / date_part(field, source) -> FLOAT8
// -----------------------------------------------------------------------------

Result<FunctionBindResult> ResolveExtractFunc(const ScalarFunction& /*self*/,
                                              const FunctionBindInput& input) {
  if (input.args.size() != 2) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 2 arguments, got {}",
                          input.func_name, input.args.size());
  }

  auto field_res = CheckTextArg(input.func_name, input.args[0]);
  if (!field_res.ok()) {
    return field_res.status();
  }

  const LogicalType& src_type = input.args[1].type;
  if (src_type.id != TypeId::DATE && src_type.id != TypeId::TIMESTAMP &&
      src_type.id != TypeId::TIMESTAMPTZ && src_type.id != TypeId::INTERVAL &&
      src_type.id != TypeId::SQL_NULL) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {}(text, {}) does not exist",
                          input.func_name, src_type.Name());
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::FLOAT8},
      .arg_actions = {std::move(field_res.value()), BoundArgAction::Keep()},
  };
}

Result<double> ExtractFromInterval(std::string_view field,
                                   const PgInterval& iv) {
  const int64_t years = iv.months / 12;
  const int64_t rem_months = iv.months % 12;

  const int64_t total_secs = iv.usecs / kUsecsPerSec;
  const int64_t rem_usecs = iv.usecs % kUsecsPerSec;
  const int64_t hours = total_secs / 3600;
  const int64_t rem_after_h = total_secs % 3600;
  const int64_t minutes = rem_after_h / 60;
  const int64_t seconds = rem_after_h % 60;

  if (field == "millennium" || field == "millennia" || field == "mils") {
    const int64_t millennium = years / 1000;
    return static_cast<double>(millennium);
  }
  if (field == "century" || field == "centuries" || field == "c") {
    const int64_t century = years / 100;
    return static_cast<double>(century);
  }
  if (field == "decade" || field == "decades" || field == "dec") {
    const int64_t decade = years / 10;
    return static_cast<double>(decade);
  }
  if (field == "year" || field == "years" || field == "y") {
    return static_cast<double>(years);
  }
  if (field == "quarter") {
    const int64_t quarter = rem_months / 3 + 1;
    return static_cast<double>(quarter);
  }
  if (field == "month" || field == "months" || field == "mon" ||
      field == "mons") {
    return static_cast<double>(rem_months);
  }
  if (field == "day" || field == "days" || field == "d") {
    return static_cast<double>(iv.days);
  }
  if (field == "hour" || field == "hours" || field == "h") {
    return static_cast<double>(hours);
  }
  if (field == "minute" || field == "minutes" || field == "min" ||
      field == "mins") {
    return static_cast<double>(minutes);
  }
  if (field == "second" || field == "seconds" || field == "sec" ||
      field == "secs") {
    return static_cast<double>(seconds) + static_cast<double>(rem_usecs) / 1e6;
  }
  if (field == "milliseconds" || field == "millisecond" || field == "ms") {
    return static_cast<double>(seconds) * 1000.0 +
           static_cast<double>(rem_usecs) / 1000.0;
  }
  if (field == "microseconds" || field == "microsecond" || field == "us") {
    return static_cast<double>(seconds) * 1e6 + static_cast<double>(rem_usecs);
  }
  if (field == "epoch") {
    return static_cast<double>(years) * 365.25 * 86400.0 +
           static_cast<double>(rem_months) * 30.0 * 86400.0 +
           static_cast<double>(iv.days) * 86400.0 +
           static_cast<double>(total_secs) +
           static_cast<double>(rem_usecs) / 1e6;
  }

  return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                        "interval units \"{}\" not supported", field);
}

Result<double> ExtractFromDateOrTimestamp(std::string_view field,
                                          const DecomposedTimestamp& d,
                                          bool has_tz, int32_t utc_offset_sec,
                                          double epoch_secs) {
  const int64_t pg_year = (d.year <= 0) ? (d.year - 1) : d.year;

  if (field == "millennium" || field == "millennia" || field == "mils") {
    return static_cast<double>(PgMillennium(d.year));
  }
  if (field == "century" || field == "centuries" || field == "c") {
    return static_cast<double>(PgCentury(d.year));
  }
  if (field == "decade" || field == "decades" || field == "dec") {
    const int64_t decade = pg_year / 10;
    return static_cast<double>(decade);
  }
  if (field == "year" || field == "years" || field == "y") {
    return static_cast<double>(pg_year);
  }
  if (field == "isoyear") {
    const int64_t iso_y = IsoYearAndWeek(d.pg_days).first;
    return static_cast<double>((iso_y <= 0) ? (iso_y - 1) : iso_y);
  }
  if (field == "quarter") {
    const int32_t quarter = (d.month - 1) / 3 + 1;
    return static_cast<double>(quarter);
  }
  if (field == "month" || field == "months" || field == "mon" ||
      field == "mons") {
    return static_cast<double>(d.month);
  }
  if (field == "week" || field == "w") {
    return static_cast<double>(IsoYearAndWeek(d.pg_days).second);
  }
  if (field == "day" || field == "days" || field == "d") {
    return static_cast<double>(d.day);
  }
  if (field == "dow") {
    return static_cast<double>(DayOfWeekSun0(d.pg_days));
  }
  if (field == "isodow") {
    return static_cast<double>(IsoDayOfWeekMon1(d.pg_days));
  }
  if (field == "doy") {
    return static_cast<double>(DayOfYear(d.year, d.pg_days));
  }
  if (field == "hour" || field == "hours" || field == "h") {
    return static_cast<double>(d.hour);
  }
  if (field == "minute" || field == "minutes" || field == "min" ||
      field == "mins") {
    return static_cast<double>(d.minute);
  }
  if (field == "second" || field == "seconds" || field == "sec" ||
      field == "secs") {
    return static_cast<double>(d.second) + static_cast<double>(d.usec) / 1e6;
  }
  if (field == "milliseconds" || field == "millisecond" || field == "ms") {
    return static_cast<double>(d.second) * 1000.0 +
           static_cast<double>(d.usec) / 1000.0;
  }
  if (field == "microseconds" || field == "microsecond" || field == "us") {
    return static_cast<double>(d.second) * 1e6 + static_cast<double>(d.usec);
  }
  if (field == "epoch") {
    return epoch_secs;
  }
  if (field == "timezone") {
    if (!has_tz) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "timestamp units \"timezone\" not supported without time zone");
    }
    return static_cast<double>(utc_offset_sec);
  }
  if (field == "timezone_hour") {
    if (!has_tz) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "timestamp units \"timezone_hour\" not supported without time zone");
    }
    const int32_t tz_hour = utc_offset_sec / 3600;
    return static_cast<double>(tz_hour);
  }
  if (field == "timezone_minute") {
    if (!has_tz) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "timestamp units \"timezone_minute\" not supported without time "
          "zone");
    }
    const int32_t tz_min = (utc_offset_sec % 3600) / 60;
    return static_cast<double>(tz_min);
  }

  return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                        "timestamp units \"{}\" not recognized", field);
}

Status EvalExtractRow(const LogicalType& /*return_type*/,
                      const std::vector<Vector>& arg_vecs, size_t in_idx,
                      Vector* dst, size_t out_idx, const FunctionContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const std::string field = ToLowerField(arg_vecs[0].GetText(in_idx));
  const TypeId src_id = arg_vecs[1].type().id;

  if (src_id == TypeId::INTERVAL) {
    auto res = ExtractFromInterval(field, arg_vecs[1].GetInterval(in_idx));
    if (!res.ok()) {
      return res.status();
    }
    dst->SetFloat8(out_idx, res.value());
    return Status::Ok();
  }

  if (src_id == TypeId::DATE) {
    const int64_t pg_days = arg_vecs[1].GetDate(in_idx);
    const DecomposedTimestamp d = DecomposePgDate(pg_days);
    const double epoch_secs =
        static_cast<double>(pg_days + 10'957LL) * 86'400.0;
    auto res =
        ExtractFromDateOrTimestamp(field, d, /*has_tz=*/false, 0, epoch_secs);
    if (!res.ok()) {
      return res.status();
    }
    dst->SetFloat8(out_idx, res.value());
    return Status::Ok();
  }

  if (src_id == TypeId::TIMESTAMP) {
    const int64_t pg_usecs = arg_vecs[1].GetTimestamp(in_idx);
    const DecomposedTimestamp d = DecomposePgTimestamp(pg_usecs);
    auto res = ExtractFromDateOrTimestamp(field, d, /*has_tz=*/false, 0,
                                          PgUsecsToUnixEpochSeconds(pg_usecs));
    if (!res.ok()) {
      return res.status();
    }
    dst->SetFloat8(out_idx, res.value());
    return Status::Ok();
  }

  if (src_id == TypeId::TIMESTAMPTZ) {
    const int64_t utc_usecs = arg_vecs[1].GetTimestampTz(in_idx);
    const TimeZoneSpec* tz =
        (ctx != nullptr) ? ctx->TimeZone() : UtcTimeZone().get();
    const LocalTimeInfo local = tz->UtcToLocal(utc_usecs);
    const DecomposedTimestamp d = DecomposePgTimestamp(local.local_pg_usecs);
    auto res = ExtractFromDateOrTimestamp(field, d, /*has_tz=*/true,
                                          local.utc_offset_sec,
                                          PgUsecsToUnixEpochSeconds(utc_usecs));
    if (!res.ok()) {
      return res.status();
    }
    dst->SetFloat8(out_idx, res.value());
    return Status::Ok();
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "extract: unexpected source type");
}

// -----------------------------------------------------------------------------
// 4. date_trunc(field, source [, time_zone])
// -----------------------------------------------------------------------------

Result<FunctionBindResult> ResolveDateTruncFunc(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() < 2 || input.args.size() > 3) {
    return Status::Errorf(
        SqlState::UNDEFINED_FUNCTION,
        "function date_trunc expects 2 or 3 arguments, got {}",
        input.args.size());
  }

  auto field_res = CheckTextArg(input.func_name, input.args[0]);
  if (!field_res.ok()) {
    return field_res.status();
  }

  LogicalType src_type = input.args[1].type;
  BoundArgAction src_act = BoundArgAction::Keep();
  if (src_type.id == TypeId::DATE) {
    src_type = LogicalType{TypeId::TIMESTAMP};
    src_act = BoundArgAction::Cast(src_type);
  }

  if (input.args.size() == 3) {
    if (src_type.id != TypeId::TIMESTAMPTZ && src_type.id != TypeId::SQL_NULL) {
      return Status::Errorf(
          SqlState::UNDEFINED_FUNCTION,
          "function date_trunc(text, {}, text) does not exist",
          src_type.Name());
    }
    if (src_type.id == TypeId::SQL_NULL) {
      src_type = LogicalType{TypeId::TIMESTAMPTZ};
      src_act = BoundArgAction::Cast(src_type);
    }

    auto tz_res = CheckTextArg(input.func_name, input.args[2]);
    if (!tz_res.ok()) {
      return tz_res.status();
    }

    return FunctionBindResult{
        .return_type = LogicalType{TypeId::TIMESTAMPTZ},
        .arg_actions = {std::move(field_res.value()), std::move(src_act),
                        std::move(tz_res.value())},
    };
  }

  if (src_type.id != TypeId::TIMESTAMP && src_type.id != TypeId::TIMESTAMPTZ &&
      src_type.id != TypeId::INTERVAL && src_type.id != TypeId::SQL_NULL) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function date_trunc(text, {}) does not exist",
                          src_type.Name());
  }

  const LogicalType ret_type = (src_type.id == TypeId::SQL_NULL)
                                   ? LogicalType{TypeId::TIMESTAMP}
                                   : src_type;
  return FunctionBindResult{
      .return_type = ret_type,
      .arg_actions = {std::move(field_res.value()), std::move(src_act)},
  };
}

Result<int64_t> TruncateLocalTimestamp(std::string_view field,
                                       int64_t pg_usecs) {
  const DecomposedTimestamp d = DecomposePgTimestamp(pg_usecs);

  if (field == "microseconds" || field == "microsecond" || field == "us") {
    return pg_usecs;
  }
  if (field == "milliseconds" || field == "millisecond" || field == "ms") {
    return ComposeCheckedTimestamp(d.year, d.month, d.day, d.hour, d.minute,
                                   d.second, (d.usec / 1000) * 1000);
  }
  if (field == "second" || field == "seconds" || field == "sec" ||
      field == "secs") {
    return ComposeCheckedTimestamp(d.year, d.month, d.day, d.hour, d.minute,
                                   d.second, 0);
  }
  if (field == "minute" || field == "minutes" || field == "min" ||
      field == "mins") {
    return ComposeCheckedTimestamp(d.year, d.month, d.day, d.hour, d.minute, 0,
                                   0);
  }
  if (field == "hour" || field == "hours" || field == "h") {
    return ComposeCheckedTimestamp(d.year, d.month, d.day, d.hour, 0, 0, 0);
  }
  if (field == "day" || field == "days" || field == "d") {
    return ComposeCheckedTimestamp(d.year, d.month, d.day, 0, 0, 0, 0);
  }
  if (field == "week" || field == "w") {
    const int isodow = IsoDayOfWeekMon1(d.pg_days);
    const int64_t mon_days = d.pg_days - (isodow - 1);
    int64_t my = 0;
    unsigned mm = 0;
    unsigned md = 0;
    datetime_utils::CivilFromPgDays(mon_days, &my, &mm, &md);
    return ComposeCheckedTimestamp(my, mm, md, 0, 0, 0, 0);
  }
  if (field == "month" || field == "months" || field == "mon" ||
      field == "mons") {
    return ComposeCheckedTimestamp(d.year, d.month, 1, 0, 0, 0, 0);
  }
  if (field == "quarter") {
    const unsigned q_month = ((d.month - 1) / 3) * 3 + 1;
    return ComposeCheckedTimestamp(d.year, q_month, 1, 0, 0, 0, 0);
  }
  if (field == "year" || field == "years" || field == "y") {
    return ComposeCheckedTimestamp(d.year, 1, 1, 0, 0, 0, 0);
  }
  if (field == "decade" || field == "decades" || field == "dec") {
    const int64_t dec_year = (d.year / 10) * 10;
    return ComposeCheckedTimestamp(dec_year, 1, 1, 0, 0, 0, 0);
  }
  if (field == "century" || field == "centuries" || field == "c") {
    const int64_t c = PgCentury(d.year);
    const int64_t start_year = (c > 0) ? ((c - 1) * 100 + 1) : (c * 100 + 1);
    return ComposeCheckedTimestamp(start_year, 1, 1, 0, 0, 0, 0);
  }
  if (field == "millennium" || field == "millennia" || field == "mils") {
    const int64_t m = PgMillennium(d.year);
    const int64_t start_year = (m > 0) ? ((m - 1) * 1000 + 1) : (m * 1000 + 1);
    return ComposeCheckedTimestamp(start_year, 1, 1, 0, 0, 0, 0);
  }

  return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                        "timestamp units \"{}\" not recognized", field);
}

Result<PgInterval> TruncateInterval(std::string_view field,
                                    const PgInterval& iv) {
  PgInterval out = iv;
  if (field == "microseconds" || field == "microsecond" || field == "us") {
    return out;
  }
  if (field == "milliseconds" || field == "millisecond" || field == "ms") {
    out.usecs = (out.usecs / 1000LL) * 1000LL;
    return out;
  }
  if (field == "second" || field == "seconds" || field == "sec" ||
      field == "secs") {
    out.usecs = (out.usecs / kUsecsPerSec) * kUsecsPerSec;
    return out;
  }
  if (field == "minute" || field == "minutes" || field == "min" ||
      field == "mins") {
    out.usecs = (out.usecs / (60LL * kUsecsPerSec)) * (60LL * kUsecsPerSec);
    return out;
  }
  if (field == "hour" || field == "hours" || field == "h") {
    out.usecs = (out.usecs / (3600LL * kUsecsPerSec)) * (3600LL * kUsecsPerSec);
    return out;
  }
  if (field == "day" || field == "days" || field == "d") {
    out.usecs = 0;
    return out;
  }
  if (field == "month" || field == "months" || field == "mon" ||
      field == "mons") {
    out.days = 0;
    out.usecs = 0;
    return out;
  }
  if (field == "quarter") {
    out.months = (out.months / 3) * 3;
    out.days = 0;
    out.usecs = 0;
    return out;
  }
  if (field == "year" || field == "years" || field == "y") {
    out.months = (out.months / 12) * 12;
    out.days = 0;
    out.usecs = 0;
    return out;
  }
  if (field == "decade" || field == "decades" || field == "dec") {
    out.months = (out.months / 120) * 120;
    out.days = 0;
    out.usecs = 0;
    return out;
  }
  if (field == "century" || field == "centuries" || field == "c") {
    out.months = (out.months / 1200) * 1200;
    out.days = 0;
    out.usecs = 0;
    return out;
  }
  if (field == "millennium" || field == "millennia" || field == "mils") {
    out.months = (out.months / 12000) * 12000;
    out.days = 0;
    out.usecs = 0;
    return out;
  }

  return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                        "interval units \"{}\" not supported", field);
}

Status EvalDateTruncRow(const LogicalType& /*return_type*/,
                        const std::vector<Vector>& arg_vecs, size_t in_idx,
                        Vector* dst, size_t out_idx,
                        const FunctionContext* ctx) {
  for (const Vector& vec : arg_vecs) {
    if (vec.IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
  }

  const std::string field = ToLowerField(arg_vecs[0].GetText(in_idx));
  const TypeId src_id = arg_vecs[1].type().id;

  if (src_id == TypeId::INTERVAL) {
    auto res = TruncateInterval(field, arg_vecs[1].GetInterval(in_idx));
    if (!res.ok()) {
      return res.status();
    }
    dst->SetInterval(out_idx, res.value());
    return Status::Ok();
  }

  if (src_id == TypeId::TIMESTAMP) {
    auto res = TruncateLocalTimestamp(field, arg_vecs[1].GetTimestamp(in_idx));
    if (!res.ok()) {
      return res.status();
    }
    dst->SetTimestamp(out_idx, res.value());
    return Status::Ok();
  }

  if (src_id == TypeId::TIMESTAMPTZ) {
    std::shared_ptr<const TimeZoneSpec> explicit_tz;
    const TimeZoneSpec* tz =
        (ctx != nullptr) ? ctx->TimeZone() : UtcTimeZone().get();
    if (arg_vecs.size() >= 3) {
      auto tz_res = ResolveTimeZone(arg_vecs[2].GetText(in_idx));
      if (!tz_res.ok()) {
        return tz_res.status();
      }
      explicit_tz = std::move(tz_res).value();
      tz = explicit_tz.get();
    }

    const int64_t utc_usecs = arg_vecs[1].GetTimestampTz(in_idx);
    const LocalTimeInfo local = tz->UtcToLocal(utc_usecs);
    auto trunc_res = TruncateLocalTimestamp(field, local.local_pg_usecs);
    if (!trunc_res.ok()) {
      return trunc_res.status();
    }

    dst->SetTimestampTz(out_idx, tz->LocalToUtc(trunc_res.value()));
    return Status::Ok();
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "date_trunc: unexpected source type");
}

// -----------------------------------------------------------------------------
// 5. age(ts1 [, ts2]) -> INTERVAL (Symbolic PostgreSQL Calendar Diff)
// -----------------------------------------------------------------------------

Result<FunctionBindResult> ResolveAgeFunc(const ScalarFunction& /*self*/,
                                          const FunctionBindInput& input) {
  if (input.args.empty() || input.args.size() > 2) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function age expects 1 or 2 arguments, got {}",
                          input.args.size());
  }

  const LogicalType& ta = input.args[0].type;
  if (input.args.size() == 1) {
    BoundArgAction act = BoundArgAction::Keep();
    if (ta.id == TypeId::DATE) {
      act = BoundArgAction::Cast(LogicalType{TypeId::TIMESTAMP});
    } else if (ta.id != TypeId::TIMESTAMP && ta.id != TypeId::TIMESTAMPTZ &&
               ta.id != TypeId::SQL_NULL) {
      return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                            "function age({}) does not exist", ta.Name());
    }

    return FunctionBindResult{
        .return_type = LogicalType{TypeId::INTERVAL},
        .arg_actions = {std::move(act)},
    };
  }

  const LogicalType& tb = input.args[1].type;
  auto is_ts_like = [](TypeId id) {
    return id == TypeId::DATE || id == TypeId::TIMESTAMP ||
           id == TypeId::TIMESTAMPTZ || id == TypeId::SQL_NULL;
  };
  if (!is_ts_like(ta.id) || !is_ts_like(tb.id)) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function age({}, {}) does not exist", ta.Name(),
                          tb.Name());
  }

  const LogicalType common =
      (ta.id == TypeId::TIMESTAMPTZ || tb.id == TypeId::TIMESTAMPTZ)
          ? LogicalType{TypeId::TIMESTAMPTZ}
          : LogicalType{TypeId::TIMESTAMP};

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::INTERVAL},
      .arg_actions = {BoundArgAction::Cast(common),
                      BoundArgAction::Cast(common)},
  };
}

PgInterval ComputeSymbolicAge(const DecomposedTimestamp& a,
                              const DecomposedTimestamp& b) noexcept {
  int64_t years = a.year - b.year;
  int64_t months =
      static_cast<int64_t>(a.month) - static_cast<int64_t>(b.month);
  int64_t days = static_cast<int64_t>(a.day) - static_cast<int64_t>(b.day);
  const int64_t tod_a =
      (static_cast<int64_t>(a.hour) * 3600LL +
       static_cast<int64_t>(a.minute) * 60LL + static_cast<int64_t>(a.second)) *
          kUsecsPerSec +
      static_cast<int64_t>(a.usec);
  const int64_t tod_b =
      (static_cast<int64_t>(b.hour) * 3600LL +
       static_cast<int64_t>(b.minute) * 60LL + static_cast<int64_t>(b.second)) *
          kUsecsPerSec +
      static_cast<int64_t>(b.usec);
  int64_t usecs = tod_a - tod_b;

  const bool a_ge_b =
      (a.pg_days > b.pg_days) || (a.pg_days == b.pg_days && tod_a >= tod_b);

  if (a_ge_b) {
    if (usecs < 0) {
      usecs += kUsecsPerDay;
      --days;
    }
    if (days < 0) {
      int64_t prev_y = a.year;
      unsigned prev_m = a.month;
      if (prev_m == 1) {
        prev_m = 12;
        --prev_y;
      } else {
        --prev_m;
      }
      days += static_cast<int64_t>(datetime_utils::DaysInMonth(prev_y, prev_m));
      --months;
    }
    if (months < 0) {
      months += 12;
      --years;
    }
  } else {
    if (usecs > 0) {
      usecs -= kUsecsPerDay;
      ++days;
    }
    if (days > 0) {
      days -=
          static_cast<int64_t>(datetime_utils::DaysInMonth(a.year, a.month));
      ++months;
    }
    if (months > 0) {
      months -= 12;
      ++years;
    }
  }

  PgInterval out;
  out.months = static_cast<int32_t>(years * 12 + months);
  out.days = static_cast<int32_t>(days);
  out.usecs = usecs;
  return out;
}

Status EvalAgeRow(const LogicalType& /*return_type*/,
                  const std::vector<Vector>& arg_vecs, size_t in_idx,
                  Vector* dst, size_t out_idx, const FunctionContext* ctx) {
  for (const Vector& vec : arg_vecs) {
    if (vec.IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
  }

  const TimeZoneSpec* tz =
      (ctx != nullptr) ? ctx->TimeZone() : UtcTimeZone().get();
  int64_t local_a = 0;
  int64_t local_b = 0;

  if (arg_vecs.size() == 1) {
    const int64_t now_utc = ReadTxnStartUsecs(ctx);
    const LocalTimeInfo now_local = tz->UtcToLocal(now_utc);
    const auto [today_days, tod] =
        datetime_utils::FloorDivTimestamp(now_local.local_pg_usecs);
    (void)tod;
    local_a = today_days * kUsecsPerDay;

    if (arg_vecs[0].type().id == TypeId::TIMESTAMPTZ) {
      local_b =
          tz->UtcToLocal(arg_vecs[0].GetTimestampTz(in_idx)).local_pg_usecs;
    } else {
      local_b = arg_vecs[0].GetTimestamp(in_idx);
    }
  } else {
    if (arg_vecs[0].type().id == TypeId::TIMESTAMPTZ) {
      local_a =
          tz->UtcToLocal(arg_vecs[0].GetTimestampTz(in_idx)).local_pg_usecs;
      local_b =
          tz->UtcToLocal(arg_vecs[1].GetTimestampTz(in_idx)).local_pg_usecs;
    } else {
      local_a = arg_vecs[0].GetTimestamp(in_idx);
      local_b = arg_vecs[1].GetTimestamp(in_idx);
    }
  }

  dst->SetInterval(out_idx, ComputeSymbolicAge(DecomposePgTimestamp(local_a),
                                               DecomposePgTimestamp(local_b)));
  return Status::Ok();
}

}  // namespace

void RegisterDateTimeBuiltins(FunctionRegistry& registry) {
  registry.RegisterScalar(ScalarFunction{
      .name = "now",
      .explain_name = "now",
      .aliases = {"transaction_timestamp", "current_timestamp"},
      .min_args = 0,
      .max_args = 1,
      .volatility = FunctionVolatility::STABLE,
      .arg_hint = &HintAllInt4,
      .resolve = &ResolveClockFunc<TypeId::TIMESTAMPTZ, true>,
      .eval = &RunScalarRowLoop<&EvalNowRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "statement_timestamp",
      .explain_name = "statement_timestamp",
      .aliases = {},
      .min_args = 0,
      .max_args = 0,
      .volatility = FunctionVolatility::STABLE,
      .resolve = &ResolveClockFunc<TypeId::TIMESTAMPTZ, false>,
      .eval = &RunScalarRowLoop<&EvalStatementTimestampRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "clock_timestamp",
      .explain_name = "clock_timestamp",
      .aliases = {},
      .min_args = 0,
      .max_args = 0,
      .volatility = FunctionVolatility::VOLATILE,
      .resolve = &ResolveClockFunc<TypeId::TIMESTAMPTZ, false>,
      .eval = &RunScalarRowLoop<&EvalClockTimestampRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "current_date",
      .explain_name = "current_date",
      .aliases = {},
      .min_args = 0,
      .max_args = 0,
      .volatility = FunctionVolatility::STABLE,
      .resolve = &ResolveClockFunc<TypeId::DATE, false>,
      .eval = &RunScalarRowLoop<&EvalCurrentDateRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "localtimestamp",
      .explain_name = "localtimestamp",
      .aliases = {},
      .min_args = 0,
      .max_args = 1,
      .volatility = FunctionVolatility::STABLE,
      .arg_hint = &HintAllInt4,
      .resolve = &ResolveClockFunc<TypeId::TIMESTAMP, true>,
      .eval = &RunScalarRowLoop<&EvalLocalTimestampRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "timezone",
      .explain_name = "timezone",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintTextArg0,
      .resolve = &ResolveTimezoneFunc,
      .eval = &RunScalarRowLoop<&EvalTimezoneRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "extract",
      .explain_name = "extract",
      .aliases = {"date_part"},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::STABLE,
      .arg_hint = &HintTextArg0,
      .resolve = &ResolveExtractFunc,
      .eval = &RunScalarRowLoop<&EvalExtractRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "date_trunc",
      .explain_name = "date_trunc",
      .aliases = {},
      .min_args = 2,
      .max_args = 3,
      .volatility = FunctionVolatility::STABLE,
      .arg_hint = &HintDateTruncArgs,
      .resolve = &ResolveDateTruncFunc,
      .eval = &RunScalarRowLoop<&EvalDateTruncRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "age",
      .explain_name = "age",
      .aliases = {},
      .min_args = 1,
      .max_args = 2,
      .volatility = FunctionVolatility::STABLE,
      .resolve = &ResolveAgeFunc,
      .eval = &RunScalarRowLoop<&EvalAgeRow>,
  });
}

}  // namespace rocksql::function_detail
