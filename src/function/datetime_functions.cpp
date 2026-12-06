// =============================================================================
// function/datetime_functions.cpp — Built-In PostgreSQL Date/Time Functions
// =============================================================================
//
// Co-locates binding, volatility metadata, and vectorized execution for
// PostgreSQL-compatible temporal scalar functions:
//   - Clock / transaction timestamps: `now` (aliases `transaction_timestamp`,
//     `current_timestamp`), `statement_timestamp`, `clock_timestamp`,
//     `current_date`, `localtimestamp`
//   - Timezone conversion: `timezone(zone, ts)` (`AT TIME ZONE`)
//   - Field extraction & truncation: `extract` (alias `date_part`), `date_trunc`
//   - Calendar diff & constructors: `age`, `make_date`, `make_timestamp`,
//     `make_timestamptz`, `make_interval`
//   - Formatting: `to_char(temporal, fmt)`
//
// Volatility Discipline:
//   - `now`, `statement_timestamp`, `current_date`, `localtimestamp`, `age`,
//     `make_timestamptz`, `extract`, `date_trunc`, `to_char` are marked
//     `STABLE` so `ConstantFolding` does not bake transaction clocks or
//     session-dependent `TimeZone` results into reusable generic plans.
//   - `clock_timestamp` is marked `VOLATILE` so every row reads the live clock.
//   - `timezone(zone, ts)`, `make_date`, `make_timestamp`, `make_interval` are
//     `IMMUTABLE`.
// =============================================================================

#include "function/function_helpers.hpp"
#include "function/function_registry.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/text_utils.hpp"
#include "common/timezone.hpp"
#include "common/value.hpp"

namespace rocksql::function_detail {
namespace {

// -----------------------------------------------------------------------------
// Shared Calendar, Precision & Decomposition Helpers
// -----------------------------------------------------------------------------

constexpr std::array<int64_t, 7> kFracDivisors = {
    1'000'000LL, 100'000LL, 10'000LL, 1'000LL, 100LL, 10LL, 1LL};

struct DecomposedTimestamp {
  int64_t year = 2000;
  unsigned month = 1;
  unsigned day = 1;
  int hour = 0;
  int minute = 0;
  int second = 0;
  int usec = 0;
  int64_t pg_days = 0;
};

DecomposedTimestamp DecomposePgTimestamp(int64_t pg_usecs) noexcept {
  const auto [days, tod] = datetime_utils::FloorDivTimestamp(pg_usecs);
  DecomposedTimestamp d;
  d.pg_days = days;
  datetime_utils::CivilFromPgDays(days, &d.year, &d.month, &d.day);

  int64_t rem = tod;
  d.hour = static_cast<int>(rem / (3600LL * kUsecsPerSec));
  rem %= (3600LL * kUsecsPerSec);
  d.minute = static_cast<int>(rem / (60LL * kUsecsPerSec));
  rem %= (60LL * kUsecsPerSec);
  d.second = static_cast<int>(rem / kUsecsPerSec);
  d.usec = static_cast<int>(rem % kUsecsPerSec);
  return d;
}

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

// Returns PostgreSQL day-of-week (`0 = Sunday .. 6 = Saturday`), using the
// anchor fact that PostgreSQL epoch `2000-01-01` (`pg_days == 0`) was Saturday.
int DayOfWeekSun0(int64_t pg_days) noexcept {
  const int64_t r = (pg_days % 7 + 7 + 6) % 7;
  return static_cast<int>(r);
}

// Returns ISO-8601 day-of-week (`1 = Monday .. 7 = Sunday`).
int IsoDayOfWeekMon1(int64_t pg_days) noexcept {
  const int dow = DayOfWeekSun0(pg_days);
  return (dow == 0) ? 7 : dow;
}

// Returns 1-based day-of-year (`1..366`).
int DayOfYear(int64_t year, int64_t pg_days) noexcept {
  const int64_t jan1 = datetime_utils::PgDaysFromCivil(year, 1, 1);
  return static_cast<int>(pg_days - jan1 + 1);
}

// Computes exact ISO-8601 `(iso_year, iso_week)` via the Thursday-anchor rule:
// every ISO week belongs to the calendar year containing its Thursday.
std::pair<int64_t, int> IsoYearAndWeek(int64_t pg_days) noexcept {
  const int isodow = IsoDayOfWeekMon1(pg_days);
  const int64_t thu_days = pg_days + (4 - isodow);
  int64_t iso_year = 0;
  unsigned iso_m = 0;
  unsigned iso_d = 0;
  datetime_utils::CivilFromPgDays(thu_days, &iso_year, &iso_m, &iso_d);
  const int64_t iso_jan1 = datetime_utils::PgDaysFromCivil(iso_year, 1, 1);
  const int iso_week = static_cast<int>(1 + (thu_days - iso_jan1) / 7);
  return {iso_year, iso_week};
}

// Computes PostgreSQL century/millennium from civil year (year 2000 -> century
// 20, year 2001 -> century 21; BC years count negatively).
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

// Converts PG microseconds into double Unix seconds without losing precision
// on large whole-second offsets before adding fractional microseconds.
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

int64_t ReadTxnStartUsecs(const ExecContext* ctx) noexcept {
  if (ctx != nullptr && ctx->config.txn_start_pg_usecs != 0) {
    return ctx->config.txn_start_pg_usecs;
  }
  return datetime_utils::CurrentUtcPgUsecs();
}

int64_t ReadStmtStartUsecs(const ExecContext* ctx) noexcept {
  if (ctx != nullptr && ctx->config.stmt_start_pg_usecs != 0) {
    return ctx->config.stmt_start_pg_usecs;
  }
  return ReadTxnStartUsecs(ctx);
}

Status EvalNowRow(const BoundScalarFuncExpr& /*sf*/,
                  const std::vector<Vector>& arg_vecs, size_t in_idx,
                  Vector* dst, size_t out_idx, const ExecContext* ctx) {
  int64_t utc_usecs = ReadTxnStartUsecs(ctx);
  if (!arg_vecs.empty()) {
    if (arg_vecs[0].IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
    auto rounded = RoundTimestampPrecision(utc_usecs, arg_vecs[0].GetInt4(in_idx));
    if (!rounded.ok()) {
      return rounded.status();
    }
    utc_usecs = rounded.value();
  }

  dst->SetTimestampTz(out_idx, utc_usecs);
  return Status::Ok();
}

Status EvalStatementTimestampRow(const BoundScalarFuncExpr& /*sf*/,
                                 const std::vector<Vector>& /*arg_vecs*/,
                                 size_t /*in_idx*/, Vector* dst, size_t out_idx,
                                 const ExecContext* ctx) {
  dst->SetTimestampTz(out_idx, ReadStmtStartUsecs(ctx));
  return Status::Ok();
}

Status EvalClockTimestampRow(const BoundScalarFuncExpr& /*sf*/,
                             const std::vector<Vector>& /*arg_vecs*/,
                             size_t /*in_idx*/, Vector* dst, size_t out_idx,
                             const ExecContext* /*ctx*/) {
  dst->SetTimestampTz(out_idx, datetime_utils::CurrentUtcPgUsecs());
  return Status::Ok();
}

Status EvalCurrentDateRow(const BoundScalarFuncExpr& /*sf*/,
                          const std::vector<Vector>& /*arg_vecs*/,
                          size_t /*in_idx*/, Vector* dst, size_t out_idx,
                          const ExecContext* ctx) {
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

Status EvalLocalTimestampRow(const BoundScalarFuncExpr& /*sf*/,
                             const std::vector<Vector>& arg_vecs, size_t in_idx,
                             Vector* dst, size_t out_idx,
                             const ExecContext* ctx) {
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

Status EvalTimezoneRow(const BoundScalarFuncExpr& /*sf*/,
                       const std::vector<Vector>& arg_vecs, size_t in_idx,
                       Vector* dst, size_t out_idx,
                       const ExecContext* /*ctx*/) {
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
    // UTC instant -> local wall-clock TIMESTAMP in `tz`.
    const LocalTimeInfo local = tz.UtcToLocal(arg_vecs[1].GetTimestampTz(in_idx));
    dst->SetTimestamp(out_idx, local.local_pg_usecs);
  } else {
    // Local wall-clock TIMESTAMP in `tz` -> UTC TIMESTAMPTZ.
    const int64_t utc_usecs = tz.LocalToUtc(arg_vecs[1].GetTimestamp(in_idx));
    dst->SetTimestampTz(out_idx, utc_usecs);
  }

  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 3. extract(field, source) / date_part(field, source) -> FLOAT8
// -----------------------------------------------------------------------------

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
    return static_cast<double>(years / 1000);
  }
  if (field == "century" || field == "centuries" || field == "c") {
    return static_cast<double>(years / 100);
  }
  if (field == "decade" || field == "decades" || field == "dec") {
    return static_cast<double>(years / 10);
  }
  if (field == "year" || field == "years" || field == "y") {
    return static_cast<double>(years);
  }
  if (field == "quarter") {
    return static_cast<double>(rem_months / 3 + 1);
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

DecomposedTimestamp DecomposePgDate(int64_t pg_days) noexcept {
  DecomposedTimestamp d;
  d.pg_days = pg_days;
  datetime_utils::CivilFromPgDays(pg_days, &d.year, &d.month, &d.day);
  return d;
}

Result<double> ExtractFromDateOrTimestamp(std::string_view field,
                                          const DecomposedTimestamp& d,
                                          bool has_tz, int32_t utc_offset_sec,
                                          double epoch_secs) {
  // PostgreSQL omits year 0: astronomical civil year 0 is `1 BC` (`-1`),
  // civil year -1 is `2 BC` (`-2`), etc.
  const int64_t pg_year = (d.year <= 0) ? (d.year - 1) : d.year;

  if (field == "millennium" || field == "millennia" || field == "mils") {
    return static_cast<double>(PgMillennium(d.year));
  }
  if (field == "century" || field == "centuries" || field == "c") {
    return static_cast<double>(PgCentury(d.year));
  }
  if (field == "decade" || field == "decades" || field == "dec") {
    return static_cast<double>(pg_year / 10);
  }
  if (field == "year" || field == "years" || field == "y") {
    return static_cast<double>(pg_year);
  }
  if (field == "isoyear") {
    const int64_t iso_y = IsoYearAndWeek(d.pg_days).first;
    return static_cast<double>((iso_y <= 0) ? (iso_y - 1) : iso_y);
  }
  if (field == "quarter") {
    return static_cast<double>((d.month - 1) / 3 + 1);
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
    return static_cast<double>(utc_offset_sec / 3600);
  }
  if (field == "timezone_minute") {
    if (!has_tz) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "timestamp units \"timezone_minute\" not supported without time "
          "zone");
    }
    return static_cast<double>((utc_offset_sec % 3600) / 60);
  }

  return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                        "timestamp units \"{}\" not recognized", field);
}

Status EvalExtractRow(const BoundScalarFuncExpr& /*sf*/,
                      const std::vector<Vector>& arg_vecs, size_t in_idx,
                      Vector* dst, size_t out_idx, const ExecContext* ctx) {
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
    auto res = ExtractFromDateOrTimestamp(field, d, /*has_tz=*/false, 0,
                                          epoch_secs);
    if (!res.ok()) {
      return res.status();
    }
    dst->SetFloat8(out_idx, res.value());
    return Status::Ok();
  }

  if (src_id == TypeId::TIMESTAMP) {
    const int64_t pg_usecs = arg_vecs[1].GetTimestamp(in_idx);
    const DecomposedTimestamp d = DecomposePgTimestamp(pg_usecs);
    auto res = ExtractFromDateOrTimestamp(
        field, d, /*has_tz=*/false, 0, PgUsecsToUnixEpochSeconds(pg_usecs));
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
    auto res = ExtractFromDateOrTimestamp(
        field, d, /*has_tz=*/true, local.utc_offset_sec,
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
    // Truncate to Monday 00:00:00 of the ISO week containing `d`.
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
    // PG: century 21 starts at 2001-01-01; century 20 starts at 1901-01-01.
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

Status EvalDateTruncRow(const BoundScalarFuncExpr& /*sf*/,
                        const std::vector<Vector>& arg_vecs, size_t in_idx,
                        Vector* dst, size_t out_idx,
                        const ExecContext* ctx) {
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
// days (borrowing days of the preceding month), months, and years.
PgInterval ComputeSymbolicAge(const DecomposedTimestamp& a,
                              const DecomposedTimestamp& b) noexcept {
  int64_t years = a.year - b.year;
  int64_t months = static_cast<int64_t>(a.month) - static_cast<int64_t>(b.month);
  int64_t days = static_cast<int64_t>(a.day) - static_cast<int64_t>(b.day);
  int64_t tod_a =
      (static_cast<int64_t>(a.hour) * 3600LL +
       static_cast<int64_t>(a.minute) * 60LL + static_cast<int64_t>(a.second)) *
          kUsecsPerSec +
      static_cast<int64_t>(a.usec);
  int64_t tod_b =
      (static_cast<int64_t>(b.hour) * 3600LL +
       static_cast<int64_t>(b.minute) * 60LL + static_cast<int64_t>(b.second)) *
          kUsecsPerSec +
      static_cast<int64_t>(b.usec);
  int64_t usecs = tod_a - tod_b;

  const bool a_ge_b = (a.pg_days > b.pg_days) ||
                      (a.pg_days == b.pg_days && tod_a >= tod_b);

  if (a_ge_b) {
    if (usecs < 0) {
      usecs += kUsecsPerDay;
      --days;
    }
    if (days < 0) {
      // Borrow from the month immediately preceding `a`'s month.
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
      days -= static_cast<int64_t>(datetime_utils::DaysInMonth(a.year, a.month));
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

Status EvalAgeRow(const BoundScalarFuncExpr& /*sf*/,
                  const std::vector<Vector>& arg_vecs, size_t in_idx,
                  Vector* dst, size_t out_idx, const ExecContext* ctx) {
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
    // 1-arg `age(ts)`: local midnight of current transaction date minus `ts`.
    const int64_t now_utc = ReadTxnStartUsecs(ctx);
    const LocalTimeInfo now_local = tz->UtcToLocal(now_utc);
    const auto [today_days, tod] =
        datetime_utils::FloorDivTimestamp(now_local.local_pg_usecs);
    (void)tod;
    local_a = today_days * kUsecsPerDay;

    if (arg_vecs[0].type().id == TypeId::TIMESTAMPTZ) {
      local_b = tz->UtcToLocal(arg_vecs[0].GetTimestampTz(in_idx))
                    .local_pg_usecs;
    } else {
      local_b = arg_vecs[0].GetTimestamp(in_idx);
    }
  } else {
    if (arg_vecs[0].type().id == TypeId::TIMESTAMPTZ) {
      local_a = tz->UtcToLocal(arg_vecs[0].GetTimestampTz(in_idx))
                    .local_pg_usecs;
      local_b = tz->UtcToLocal(arg_vecs[1].GetTimestampTz(in_idx))
                    .local_pg_usecs;
    } else {
      local_a = arg_vecs[0].GetTimestamp(in_idx);
      local_b = arg_vecs[1].GetTimestamp(in_idx);
    }
  }

  dst->SetInterval(out_idx, ComputeSymbolicAge(DecomposePgTimestamp(local_a),
                                               DecomposePgTimestamp(local_b)));
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 6. make_date / make_timestamp / make_timestamptz / make_interval
// -----------------------------------------------------------------------------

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

Status EvalMakeDateRow(const BoundScalarFuncExpr& /*sf*/,
                       const std::vector<Vector>& arg_vecs, size_t in_idx,
                       Vector* dst, size_t out_idx,
                       const ExecContext* /*ctx*/) {
  for (const Vector& v : arg_vecs) {
    if (v.IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
  }

  const int32_t year = arg_vecs[0].GetInt4(in_idx);
  const int32_t month = arg_vecs[1].GetInt4(in_idx);
  const int32_t day = arg_vecs[2].GetInt4(in_idx);

  if (year == 0 || month < 1 || month > 12) {
    return Status::Errorf(SqlState::DATETIME_FIELD_OVERFLOW,
                          "date field value out of range: {}-{}-{}", year,
                          month, day);
  }

  // PostgreSQL `make_date`: negative year `-1` represents `1 BC` (civil year 0).
  const int64_t civil_year = (year < 0) ? static_cast<int64_t>(year) + 1 : year;
  const unsigned max_day =
      datetime_utils::DaysInMonth(civil_year, static_cast<unsigned>(month));
  if (day < 1 || static_cast<unsigned>(day) > max_day) {
    return Status::Errorf(SqlState::DATETIME_FIELD_OVERFLOW,
                          "date field value out of range: {}-{}-{}", year,
                          month, day);
  }

  const int64_t pg_days = datetime_utils::PgDaysFromCivil(
      civil_year, static_cast<unsigned>(month), static_cast<unsigned>(day));
  if (pg_days < std::numeric_limits<int32_t>::min() ||
      pg_days > std::numeric_limits<int32_t>::max()) {
    return Status::Error(SqlState::DATETIME_FIELD_OVERFLOW,
                         "date out of range");
  }

  dst->SetDate(out_idx, static_cast<int32_t>(pg_days));
  return Status::Ok();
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

Result<int64_t> BuildLocalTimestampFromParts(int32_t year, int32_t month,
                                             int32_t day, int32_t hour,
                                             int32_t minute, double sec) {
  if (year == 0 || month < 1 || month > 12 || !std::isfinite(sec) ||
      sec < 0.0 || sec >= 60.0 || minute < 0 || minute > 59 || hour < 0 ||
      hour > 24 || (hour == 24 && (minute != 0 || sec != 0.0))) {
    return Status::Error(SqlState::DATETIME_FIELD_OVERFLOW,
                         "timestamp field value out of range");
  }

  const int64_t civil_year = (year < 0) ? static_cast<int64_t>(year) + 1 : year;
  const unsigned max_day =
      datetime_utils::DaysInMonth(civil_year, static_cast<unsigned>(month));
  if (day < 1 || static_cast<unsigned>(day) > max_day) {
    return Status::Error(SqlState::DATETIME_FIELD_OVERFLOW,
                         "timestamp field value out of range");
  }

  const int64_t sec_usecs = static_cast<int64_t>(std::llround(sec * 1e6));
  const int64_t pg_days = datetime_utils::PgDaysFromCivil(
      civil_year, static_cast<unsigned>(month), static_cast<unsigned>(day));

  int64_t day_usecs = 0;
  if (__builtin_mul_overflow(pg_days, kUsecsPerDay, &day_usecs)) {
    return Status::Error(SqlState::DATETIME_FIELD_OVERFLOW,
                         "timestamp out of range");
  }

  const int64_t tod_usecs =
      (static_cast<int64_t>(hour) * 3600LL +
       static_cast<int64_t>(minute) * 60LL) *
          kUsecsPerSec +
      sec_usecs;

  int64_t total = 0;
  if (__builtin_add_overflow(day_usecs, tod_usecs, &total)) {
    return Status::Error(SqlState::DATETIME_FIELD_OVERFLOW,
                         "timestamp out of range");
  }
  return total;
}

template <bool WithTz>
Status EvalMakeTimestampRow(const BoundScalarFuncExpr& /*sf*/,
                            const std::vector<Vector>& arg_vecs, size_t in_idx,
                            Vector* dst, size_t out_idx,
                            const ExecContext* ctx) {
  for (const Vector& v : arg_vecs) {
    if (v.IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
  }

  auto local_res = BuildLocalTimestampFromParts(
      arg_vecs[0].GetInt4(in_idx), arg_vecs[1].GetInt4(in_idx),
      arg_vecs[2].GetInt4(in_idx), arg_vecs[3].GetInt4(in_idx),
      arg_vecs[4].GetInt4(in_idx), arg_vecs[5].GetFloat8(in_idx));
  if (!local_res.ok()) {
    return local_res.status();
  }

  if constexpr (!WithTz) {
    (void)ctx;
    dst->SetTimestamp(out_idx, local_res.value());
    return Status::Ok();
  } else {
    std::shared_ptr<const TimeZoneSpec> explicit_tz;
    const TimeZoneSpec* tz =
        (ctx != nullptr) ? ctx->TimeZone() : UtcTimeZone().get();
    if (arg_vecs.size() >= 7) {
      auto tz_res = ResolveTimeZone(arg_vecs[6].GetText(in_idx));
      if (!tz_res.ok()) {
        return tz_res.status();
      }
      explicit_tz = std::move(tz_res).value();
      tz = explicit_tz.get();
    }

    dst->SetTimestampTz(out_idx, tz->LocalToUtc(local_res.value()));
    return Status::Ok();
  }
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

Status EvalMakeIntervalRow(const BoundScalarFuncExpr& /*sf*/,
                           const std::vector<Vector>& arg_vecs, size_t in_idx,
                           Vector* dst, size_t out_idx,
                           const ExecContext* /*ctx*/) {
  for (const Vector& v : arg_vecs) {
    if (v.IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
  }

  const int64_t years = arg_vecs.size() > 0 ? arg_vecs[0].GetInt4(in_idx) : 0;
  const int64_t months = arg_vecs.size() > 1 ? arg_vecs[1].GetInt4(in_idx) : 0;
  const int64_t weeks = arg_vecs.size() > 2 ? arg_vecs[2].GetInt4(in_idx) : 0;
  const int64_t days = arg_vecs.size() > 3 ? arg_vecs[3].GetInt4(in_idx) : 0;
  const int64_t hours = arg_vecs.size() > 4 ? arg_vecs[4].GetInt4(in_idx) : 0;
  const int64_t mins = arg_vecs.size() > 5 ? arg_vecs[5].GetInt4(in_idx) : 0;
  const double secs = arg_vecs.size() > 6 ? arg_vecs[6].GetFloat8(in_idx) : 0.0;

  if (!std::isfinite(secs)) {
    return Status::Error(SqlState::DATETIME_FIELD_OVERFLOW,
                         "interval out of range");
  }

  const int64_t total_months = years * 12 + months;
  const int64_t total_days = weeks * 7 + days;
  if (total_months < std::numeric_limits<int32_t>::min() ||
      total_months > std::numeric_limits<int32_t>::max() ||
      total_days < std::numeric_limits<int32_t>::min() ||
      total_days > std::numeric_limits<int32_t>::max()) {
    return Status::Error(SqlState::DATETIME_FIELD_OVERFLOW,
                         "interval out of range");
  }

  const double sec_usecs_d = std::round(secs * 1e6);
  if (std::fabs(sec_usecs_d) > 9.0e18) {
    return Status::Error(SqlState::DATETIME_FIELD_OVERFLOW,
                         "interval out of range");
  }

  int64_t usecs = 0;
  if (__builtin_add_overflow((hours * 3600LL + mins * 60LL) * kUsecsPerSec,
                             static_cast<int64_t>(sec_usecs_d), &usecs)) {
    return Status::Error(SqlState::DATETIME_FIELD_OVERFLOW,
                         "interval out of range");
  }

  dst->SetInterval(
      out_idx,
      PgInterval{static_cast<int32_t>(total_months),
                 static_cast<int32_t>(total_days), usecs});
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 7. to_char(temporal, fmt) -> TEXT
// -----------------------------------------------------------------------------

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

constexpr std::array<const char*, 12> kMonthNames = {
    "January", "February", "March",     "April",   "May",      "June",
    "July",    "August",   "September", "October", "November", "December"};

constexpr std::array<const char*, 12> kMonthAbbr = {
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};

constexpr std::array<const char*, 7> kDayNames = {
    "Sunday",   "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday"};

constexpr std::array<const char*, 7> kDayAbbr = {
    "Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"};

std::string ApplyCaseAndPad(std::string_view src, bool upper, bool lower,
                            size_t pad_width, bool fill_mode) {
  std::string out;
  out.reserve(std::max(src.size(), pad_width));
  for (char ch : src) {
    if (upper) {
      out.push_back(text_utils::ToUpperAscii(ch));
    } else if (lower) {
      out.push_back(text_utils::ToLowerAscii(ch));
    } else {
      out.push_back(ch);
    }
  }
  if (!fill_mode && out.size() < pad_width) {
    out.append(pad_width - out.size(), ' ');
  }
  return out;
}

std::string FormatIntField(int64_t val, int width, bool fill_mode) {
  if (fill_mode) {
    return std::to_string(val);
  }
  if (val < 0) {
    return fmt::format("-{:0{}}", -val, width);
  }
  return fmt::format("{:0{}}", val, width);
}

// Formats a decomposed temporal value (timestamp/date/timestamptz) according
// to PostgreSQL's `to_char` template language.
std::string FormatTemporalToChar(std::string_view pattern,
                                 const DecomposedTimestamp& d, bool has_tz,
                                 int32_t utc_offset_sec,
                                 std::string_view tz_abbr) {
  std::string out;
  out.reserve(pattern.size() + 16);

  const int dow = DayOfWeekSun0(d.pg_days);
  const int isodow = IsoDayOfWeekMon1(d.pg_days);
  const int doy = DayOfYear(d.year, d.pg_days);
  const auto [iso_year, iso_week] = IsoYearAndWeek(d.pg_days);
  const int hh12 = (d.hour % 12 == 0) ? 12 : (d.hour % 12);
  const bool is_pm = (d.hour >= 12);
  const int64_t display_year = (d.year <= 0) ? (1 - d.year) : d.year;

  size_t pos = 0;
  while (pos < pattern.size()) {
    // Quoted literal text (`"..."`) emits characters verbatim (with `\"`
    // escaped quotes).
    if (pattern[pos] == '"') {
      ++pos;
      while (pos < pattern.size() && pattern[pos] != '"') {
        if (pattern[pos] == '\\' && pos + 1 < pattern.size()) {
          ++pos;
        }
        out.push_back(pattern[pos++]);
      }
      if (pos < pattern.size() && pattern[pos] == '"') {
        ++pos;
      }
      continue;
    }

    // Backslash escape emits the next character literally.
    if (pattern[pos] == '\\' && pos + 1 < pattern.size()) {
      out.push_back(pattern[pos + 1]);
      pos += 2;
      continue;
    }

    bool fm = false;
    if (pos + 2 <= pattern.size() &&
        text_utils::ToUpperAscii(pattern[pos]) == 'F' &&
        text_utils::ToUpperAscii(pattern[pos + 1]) == 'M') {
      fm = true;
      pos += 2;
      if (pos >= pattern.size()) {
        break;
      }
    }

    auto match_ci = [&](std::string_view tok) -> bool {
      if (pos + tok.size() > pattern.size()) {
        return false;
      }
      for (size_t i = 0; i < tok.size(); ++i) {
        if (text_utils::ToUpperAscii(pattern[pos + i]) !=
            text_utils::ToUpperAscii(tok[i])) {
          return false;
        }
      }
      return true;
    };

    auto match_exact = [&](std::string_view tok) -> bool {
      return pattern.substr(pos).starts_with(tok);
    };

    // Match longest tokens first to avoid prefix shadowing (`MONTH` before
    // `MON`, `HH24` before `HH`, `DDD` before `DD` before `D`, `YYYY` before
    // `YY`, etc.).
    if (match_ci("IYYY")) {
      out.append(FormatIntField(iso_year, 4, fm));
      pos += 4;
    } else if (match_ci("YYYY")) {
      out.append(FormatIntField(display_year, 4, fm));
      pos += 4;
    } else if (match_ci("YY")) {
      out.append(FormatIntField(display_year % 100, 2, fm));
      pos += 2;
    } else if (match_exact("MONTH")) {
      out.append(ApplyCaseAndPad(kMonthNames[d.month - 1], true, false, 9, fm));
      pos += 5;
    } else if (match_exact("Month")) {
      out.append(
          ApplyCaseAndPad(kMonthNames[d.month - 1], false, false, 9, fm));
      pos += 5;
    } else if (match_exact("month")) {
      out.append(ApplyCaseAndPad(kMonthNames[d.month - 1], false, true, 9, fm));
      pos += 5;
    } else if (match_exact("MON")) {
      out.append(ApplyCaseAndPad(kMonthAbbr[d.month - 1], true, false, 3, fm));
      pos += 3;
    } else if (match_exact("Mon")) {
      out.append(ApplyCaseAndPad(kMonthAbbr[d.month - 1], false, false, 3, fm));
      pos += 3;
    } else if (match_exact("mon")) {
      out.append(ApplyCaseAndPad(kMonthAbbr[d.month - 1], false, true, 3, fm));
      pos += 3;
    } else if (match_ci("MM")) {
      out.append(FormatIntField(d.month, 2, fm));
      pos += 2;
    } else if (match_exact("DAY")) {
      out.append(ApplyCaseAndPad(kDayNames[dow], true, false, 9, fm));
      pos += 3;
    } else if (match_exact("Day")) {
      out.append(ApplyCaseAndPad(kDayNames[dow], false, false, 9, fm));
      pos += 3;
    } else if (match_exact("day")) {
      out.append(ApplyCaseAndPad(kDayNames[dow], false, true, 9, fm));
      pos += 3;
    } else if (match_exact("DY")) {
      out.append(ApplyCaseAndPad(kDayAbbr[dow], true, false, 3, fm));
      pos += 2;
    } else if (match_exact("Dy")) {
      out.append(ApplyCaseAndPad(kDayAbbr[dow], false, false, 3, fm));
      pos += 2;
    } else if (match_exact("dy")) {
      out.append(ApplyCaseAndPad(kDayAbbr[dow], false, true, 3, fm));
      pos += 2;
    } else if (match_ci("DDD")) {
      out.append(FormatIntField(doy, 3, fm));
      pos += 3;
    } else if (match_ci("DD")) {
      out.append(FormatIntField(d.day, 2, fm));
      pos += 2;
    } else if (match_ci("ID")) {
      out.append(std::to_string(isodow));
      pos += 2;
    } else if (match_ci("HH24")) {
      out.append(FormatIntField(d.hour, 2, fm));
      pos += 4;
    } else if (match_ci("HH12")) {
      out.append(FormatIntField(hh12, 2, fm));
      pos += 4;
    } else if (match_ci("HH")) {
      out.append(FormatIntField(hh12, 2, fm));
      pos += 2;
    } else if (match_ci("MI")) {
      out.append(FormatIntField(d.minute, 2, fm));
      pos += 2;
    } else if (match_ci("SS")) {
      out.append(FormatIntField(d.second, 2, fm));
      pos += 2;
    } else if (match_ci("MS")) {
      out.append(FormatIntField(d.usec / 1000, 3, fm));
      pos += 2;
    } else if (match_ci("US")) {
      out.append(FormatIntField(d.usec, 6, fm));
      pos += 2;
    } else if (match_exact("A.M.") || match_exact("P.M.")) {
      out.append(is_pm ? "P.M." : "A.M.");
      pos += 4;
    } else if (match_exact("a.m.") || match_exact("p.m.")) {
      out.append(is_pm ? "p.m." : "a.m.");
      pos += 4;
    } else if (match_exact("AM") || match_exact("PM")) {
      out.append(is_pm ? "PM" : "AM");
      pos += 2;
    } else if (match_exact("am") || match_exact("pm")) {
      out.append(is_pm ? "pm" : "am");
      pos += 2;
    } else if (match_ci("TZH")) {
      const int32_t abs_sec = std::abs(utc_offset_sec);
      out.push_back(utc_offset_sec < 0 ? '-' : '+');
      out.append(fmt::format("{:02}", abs_sec / 3600));
      pos += 3;
    } else if (match_ci("TZM")) {
      const int32_t abs_sec = std::abs(utc_offset_sec);
      out.append(fmt::format("{:02}", (abs_sec % 3600) / 60));
      pos += 3;
    } else if (match_exact("TZ")) {
      if (has_tz) {
        for (char ch : tz_abbr) {
          out.push_back(text_utils::ToUpperAscii(ch));
        }
      }
      pos += 2;
    } else if (match_exact("tz")) {
      if (has_tz) {
        for (char ch : tz_abbr) {
          out.push_back(text_utils::ToLowerAscii(ch));
        }
      }
      pos += 2;
    } else if (match_ci("OF")) {
      if (has_tz) {
        out.append(FormatPgUtcOffset(utc_offset_sec));
      }
      pos += 2;
    } else if (match_ci("IW")) {
      out.append(FormatIntField(iso_week, 2, fm));
      pos += 2;
    } else if (match_ci("WW")) {
      out.append(FormatIntField((doy - 1) / 7 + 1, 2, fm));
      pos += 2;
    } else if (match_ci("Q")) {
      out.append(std::to_string((d.month - 1) / 3 + 1));
      pos += 1;
    } else if (match_ci("D")) {
      // PG `D`: Sunday = 1 .. Saturday = 7.
      out.append(std::to_string(dow + 1));
      pos += 1;
    } else {
      out.push_back(pattern[pos++]);
    }
  }

  return out;
}

std::string FormatIntervalToChar(std::string_view pattern,
                                 const PgInterval& iv) {
  // Compute unsigned magnitude of `iv.usecs` to avoid `std::abs(INT64_MIN)` UB,
  // and preserve the negative sign across all non-zero time fields (matching
  // PostgreSQL `to_char(INTERVAL '-5 minutes', 'HH24:MI:SS')` -> `00:-05:00`).
  const bool neg_time = (iv.usecs < 0);
  const uint64_t abs_u =
      neg_time ? (uint64_t{0} - static_cast<uint64_t>(iv.usecs))
               : static_cast<uint64_t>(iv.usecs);
  constexpr uint64_t kHourUs = 3600ULL * static_cast<uint64_t>(kUsecsPerSec);
  constexpr uint64_t kMinUs = 60ULL * static_cast<uint64_t>(kUsecsPerSec);
  constexpr uint64_t kSecUs = static_cast<uint64_t>(kUsecsPerSec);

  const int64_t abs_h = static_cast<int64_t>(abs_u / kHourUs);
  const int64_t abs_m = static_cast<int64_t>((abs_u % kHourUs) / kMinUs);
  const int64_t abs_s = static_cast<int64_t>((abs_u % kMinUs) / kSecUs);
  const int64_t abs_us = static_cast<int64_t>(abs_u % kSecUs);

  const int64_t signed_h = neg_time ? -abs_h : abs_h;
  const int64_t signed_m = neg_time ? -abs_m : abs_m;
  const int64_t signed_s = neg_time ? -abs_s : abs_s;
  const int64_t signed_ms = neg_time ? -(abs_us / 1000) : (abs_us / 1000);
  const int64_t signed_us = neg_time ? -abs_us : abs_us;

  // Format common interval tokens (`YYYY`, `MM`, `DD`, `HH24`, `MI`, `SS`,
  // `MS`, `US`), preserving literal text.
  std::string out;
  out.reserve(pattern.size() + 16);
  size_t pos = 0;
  while (pos < pattern.size()) {
    if (pattern[pos] == '"') {
      ++pos;
      while (pos < pattern.size() && pattern[pos] != '"') {
        out.push_back(pattern[pos++]);
      }
      if (pos < pattern.size()) {
        ++pos;
      }
      continue;
    }

    bool fm = false;
    if (pos + 2 <= pattern.size() &&
        text_utils::ToUpperAscii(pattern[pos]) == 'F' &&
        text_utils::ToUpperAscii(pattern[pos + 1]) == 'M') {
      fm = true;
      pos += 2;
      if (pos >= pattern.size()) {
        break;
      }
    }

    auto match_ci = [&](std::string_view tok) -> bool {
      if (pos + tok.size() > pattern.size()) {
        return false;
      }
      for (size_t i = 0; i < tok.size(); ++i) {
        if (text_utils::ToUpperAscii(pattern[pos + i]) !=
            text_utils::ToUpperAscii(tok[i])) {
          return false;
        }
      }
      return true;
    };

    if (match_ci("YYYY")) {
      out.append(FormatIntField(iv.months / 12, 4, fm));
      pos += 4;
    } else if (match_ci("MM")) {
      out.append(FormatIntField(iv.months % 12, 2, fm));
      pos += 2;
    } else if (match_ci("DD")) {
      out.append(FormatIntField(iv.days, 2, fm));
      pos += 2;
    } else if (match_ci("HH24") || match_ci("HH12")) {
      out.append(FormatIntField(signed_h, 2, fm));
      pos += 4;
    } else if (match_ci("HH")) {
      out.append(FormatIntField(signed_h, 2, fm));
      pos += 2;
    } else if (match_ci("MI")) {
      out.append(FormatIntField(signed_m, 2, fm));
      pos += 2;
    } else if (match_ci("SS")) {
      out.append(FormatIntField(signed_s, 2, fm));
      pos += 2;
    } else if (match_ci("MS")) {
      out.append(FormatIntField(signed_ms, 3, fm));
      pos += 2;
    } else if (match_ci("US")) {
      out.append(FormatIntField(signed_us, 6, fm));
      pos += 2;
    } else {
      out.push_back(pattern[pos++]);
    }
  }
  return out;
}

Status EvalToCharRow(const BoundScalarFuncExpr& /*sf*/,
                     const std::vector<Vector>& arg_vecs, size_t in_idx,
                     Vector* dst, size_t out_idx, const ExecContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const std::string_view fmt_str = arg_vecs[1].GetText(in_idx);
  const TypeId val_id = arg_vecs[0].type().id;

  if (val_id == TypeId::INTERVAL) {
    dst->SetText(out_idx,
                 FormatIntervalToChar(fmt_str, arg_vecs[0].GetInterval(in_idx)));
    return Status::Ok();
  }

  if (val_id == TypeId::DATE) {
    const int64_t pg_days = arg_vecs[0].GetDate(in_idx);
    dst->SetText(out_idx,
                 FormatTemporalToChar(fmt_str, DecomposePgDate(pg_days),
                                      /*has_tz=*/false, 0, ""));
    return Status::Ok();
  }

  if (val_id == TypeId::TIMESTAMP) {
    dst->SetText(
        out_idx,
        FormatTemporalToChar(fmt_str,
                             DecomposePgTimestamp(arg_vecs[0].GetTimestamp(in_idx)),
                             /*has_tz=*/false, 0, ""));
    return Status::Ok();
  }

  if (val_id == TypeId::TIMESTAMPTZ) {
    const TimeZoneSpec* tz =
        (ctx != nullptr) ? ctx->TimeZone() : UtcTimeZone().get();
    const LocalTimeInfo local =
        tz->UtcToLocal(arg_vecs[0].GetTimestampTz(in_idx));
    dst->SetText(out_idx,
                 FormatTemporalToChar(fmt_str,
                                      DecomposePgTimestamp(local.local_pg_usecs),
                                      /*has_tz=*/true, local.utc_offset_sec,
                                      local.abbr));
    return Status::Ok();
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "to_char: unexpected operand type");
}

}  // namespace

// -----------------------------------------------------------------------------
// Category Registration
// -----------------------------------------------------------------------------

void RegisterDateTimeFunctions(FunctionRegistry& registry) {
  registry.RegisterScalar(ScalarFunction{
      .name = "now",
      .explain_name = "now",
      .aliases = {"transaction_timestamp", "current_timestamp"},
      .min_args = 0,
      .max_args = 1,
      .volatility = FunctionVolatility::STABLE,
      .bind = &BindClockFunc<TypeId::TIMESTAMPTZ, true>,
      .eval = &RunScalarRowLoop<&EvalNowRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "statement_timestamp",
      .explain_name = "statement_timestamp",
      .aliases = {},
      .min_args = 0,
      .max_args = 0,
      .volatility = FunctionVolatility::STABLE,
      .bind = &BindClockFunc<TypeId::TIMESTAMPTZ, false>,
      .eval = &RunScalarRowLoop<&EvalStatementTimestampRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "clock_timestamp",
      .explain_name = "clock_timestamp",
      .aliases = {},
      .min_args = 0,
      .max_args = 0,
      .volatility = FunctionVolatility::VOLATILE,
      .bind = &BindClockFunc<TypeId::TIMESTAMPTZ, false>,
      .eval = &RunScalarRowLoop<&EvalClockTimestampRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "current_date",
      .explain_name = "current_date",
      .aliases = {},
      .min_args = 0,
      .max_args = 0,
      .volatility = FunctionVolatility::STABLE,
      .bind = &BindClockFunc<TypeId::DATE, false>,
      .eval = &RunScalarRowLoop<&EvalCurrentDateRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "localtimestamp",
      .explain_name = "localtimestamp",
      .aliases = {},
      .min_args = 0,
      .max_args = 1,
      .volatility = FunctionVolatility::STABLE,
      .bind = &BindClockFunc<TypeId::TIMESTAMP, true>,
      .eval = &RunScalarRowLoop<&EvalLocalTimestampRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "timezone",
      .explain_name = "timezone",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindTimezoneFunc,
      .eval = &RunScalarRowLoop<&EvalTimezoneRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "extract",
      .explain_name = "extract",
      .aliases = {"date_part"},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::STABLE,
      .bind = &BindExtractFunc,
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
      .bind = &BindDateTruncFunc,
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
      .bind = &BindAgeFunc,
      .eval = &RunScalarRowLoop<&EvalAgeRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "make_date",
      .explain_name = "make_date",
      .aliases = {},
      .min_args = 3,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindMakeDate,
      .eval = &RunScalarRowLoop<&EvalMakeDateRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "make_timestamp",
      .explain_name = "make_timestamp",
      .aliases = {},
      .min_args = 6,
      .max_args = 6,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindMakeTimestamp<false>,
      .eval = &RunScalarRowLoop<&EvalMakeTimestampRow<false>>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "make_timestamptz",
      .explain_name = "make_timestamptz",
      .aliases = {},
      .min_args = 6,
      .max_args = 7,
      .volatility = FunctionVolatility::STABLE,
      .bind = &BindMakeTimestamp<true>,
      .eval = &RunScalarRowLoop<&EvalMakeTimestampRow<true>>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "make_interval",
      .explain_name = "make_interval",
      .aliases = {},
      .min_args = 0,
      .max_args = 7,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &BindMakeInterval,
      .eval = &RunScalarRowLoop<&EvalMakeIntervalRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "to_char",
      .explain_name = "to_char",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::STABLE,
      .bind = &BindToCharFunc,
      .eval = &RunScalarRowLoop<&EvalToCharRow>,
  });
}

}  // namespace rocksql::function_detail
