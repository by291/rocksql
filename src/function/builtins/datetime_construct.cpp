// =============================================================================
// function/builtins/datetime_construct.cpp — Temporal Constructors & to_char
// =============================================================================
//
// Self-contained metadata, type resolution, and vectorized evaluation for
// PostgreSQL temporal constructors and formatting functions:
//   - `make_date(year, month, day)`
//   - `make_timestamp(year, month, day, hour, min, sec)`
//   - `make_timestamptz(year, month, day, hour, min, sec [, timezone])`
//   - `make_interval([years, months, weeks, days, hours, mins, secs])`
//   - `to_char(temporal, pattern)`
// =============================================================================

#include "function/builtins/builtin_registration.hpp"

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

Result<BoundArgAction> CheckDateTimeFloatArg(std::string_view func_name,
                                             const BoundArgInfo& arg) {
  if (arg.type.IsNumeric() || arg.type.id == TypeId::SQL_NULL ||
      (arg.type.id == TypeId::TEXT && arg.is_string_literal)) {
    return BoundArgAction::Cast(LogicalType{TypeId::FLOAT8});
  }

  return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                        "function {} expects numeric argument, got {}",
                        func_name, arg.type.Name());
}

// -----------------------------------------------------------------------------
// 1. make_date / make_timestamp / make_timestamptz / make_interval
// -----------------------------------------------------------------------------

Result<FunctionBindResult> ResolveMakeDate(const ScalarFunction& /*self*/,
                                           const FunctionBindInput& input) {
  if (input.args.size() != 3) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function make_date expects 3 arguments, got {}",
                          input.args.size());
  }

  std::vector<BoundArgAction> actions;
  actions.reserve(3);
  for (size_t i = 0; i < 3; ++i) {
    auto res =
        CheckIntArg(input.func_name, input.args[i], LogicalType{TypeId::INT4});
    if (!res.ok()) {
      return res.status();
    }
    actions.push_back(std::move(res.value()));
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::DATE},
      .arg_actions = std::move(actions),
  };
}

Status EvalMakeDateRow(LogicalType /*return_type*/,
                       const std::vector<Vector>& arg_vecs, size_t in_idx,
                       Vector* dst, size_t out_idx,
                       const FunctionContext* /*ctx*/) {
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

LogicalType HintMakeTimestampArgs(size_t arg_idx, size_t /*total_args*/,
                                  const std::vector<BoundArgInfo>& /*bound*/,
                                  LogicalType /*expected_type*/) noexcept {
  if (arg_idx < 5) {
    return LogicalType{TypeId::INT4};
  }
  if (arg_idx == 5) {
    return LogicalType{TypeId::FLOAT8};
  }
  return LogicalType{TypeId::TEXT};
}

template <bool WithTz>
Result<FunctionBindResult> ResolveMakeTimestamp(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  const size_t max_a = WithTz ? 7 : 6;
  if (input.args.size() < 6 || input.args.size() > max_a) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects {} arguments, got {}",
                          input.func_name, (WithTz ? "6 or 7" : "6"),
                          input.args.size());
  }

  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());
  for (size_t i = 0; i < 5; ++i) {
    auto res =
        CheckIntArg(input.func_name, input.args[i], LogicalType{TypeId::INT4});
    if (!res.ok()) {
      return res.status();
    }
    actions.push_back(std::move(res.value()));
  }

  auto sec_res = CheckDateTimeFloatArg(input.func_name, input.args[5]);
  if (!sec_res.ok()) {
    return sec_res.status();
  }
  actions.push_back(std::move(sec_res.value()));

  if (input.args.size() == 7) {
    auto tz_res = CheckTextArg(input.func_name, input.args[6]);
    if (!tz_res.ok()) {
      return tz_res.status();
    }
    actions.push_back(std::move(tz_res.value()));
  }

  return FunctionBindResult{
      .return_type =
          LogicalType{WithTz ? TypeId::TIMESTAMPTZ : TypeId::TIMESTAMP},
      .arg_actions = std::move(actions),
  };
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

  const int64_t tod_usecs = (static_cast<int64_t>(hour) * 3600LL +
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
Status EvalMakeTimestampRow(LogicalType /*return_type*/,
                            const std::vector<Vector>& arg_vecs, size_t in_idx,
                            Vector* dst, size_t out_idx,
                            const FunctionContext* ctx) {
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

LogicalType HintMakeIntervalArgs(size_t arg_idx, size_t /*total_args*/,
                                 const std::vector<BoundArgInfo>& /*bound*/,
                                 LogicalType /*expected_type*/) noexcept {
  return (arg_idx < 6) ? LogicalType{TypeId::INT4}
                       : LogicalType{TypeId::FLOAT8};
}

Result<FunctionBindResult> ResolveMakeInterval(const ScalarFunction& /*self*/,
                                               const FunctionBindInput& input) {
  if (input.args.size() > 7) {
    return Status::Errorf(
        SqlState::UNDEFINED_FUNCTION,
        "function make_interval expects at most 7 arguments, got {}",
        input.args.size());
  }

  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());
  for (size_t i = 0; i < input.args.size(); ++i) {
    if (i < 6) {
      auto res = CheckIntArg(input.func_name, input.args[i],
                             LogicalType{TypeId::INT4});
      if (!res.ok()) {
        return res.status();
      }
      actions.push_back(std::move(res.value()));
    } else {
      auto res = CheckDateTimeFloatArg(input.func_name, input.args[i]);
      if (!res.ok()) {
        return res.status();
      }
      actions.push_back(std::move(res.value()));
    }
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::INTERVAL},
      .arg_actions = std::move(actions),
  };
}

Status EvalMakeIntervalRow(LogicalType /*return_type*/,
                           const std::vector<Vector>& arg_vecs, size_t in_idx,
                           Vector* dst, size_t out_idx,
                           const FunctionContext* /*ctx*/) {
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

  dst->SetInterval(out_idx,
                   PgInterval{static_cast<int32_t>(total_months),
                              static_cast<int32_t>(total_days), usecs});
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 2. to_char(temporal, fmt) -> TEXT
// -----------------------------------------------------------------------------

LogicalType HintToCharArgs(size_t arg_idx, size_t /*total_args*/,
                           const std::vector<BoundArgInfo>& /*bound*/,
                           LogicalType /*expected_type*/) noexcept {
  return (arg_idx == 1) ? LogicalType{TypeId::TEXT}
                        : LogicalType{TypeId::INVALID};
}

Result<FunctionBindResult> ResolveToCharFunc(const ScalarFunction& /*self*/,
                                             const FunctionBindInput& input) {
  if (input.args.size() != 2) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function to_char expects 2 arguments, got {}",
                          input.args.size());
  }

  const TypeId val_id = input.args[0].type.id;
  if (val_id != TypeId::DATE && val_id != TypeId::TIMESTAMP &&
      val_id != TypeId::TIMESTAMPTZ && val_id != TypeId::INTERVAL &&
      val_id != TypeId::SQL_NULL) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function to_char({}, text) does not exist",
                          input.args[0].type.Name());
  }

  auto fmt_res = CheckTextArg(input.func_name, input.args[1]);
  if (!fmt_res.ok()) {
    return fmt_res.status();
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::TEXT},
      .arg_actions = {BoundArgAction::Keep(), std::move(fmt_res.value())},
  };
}

constexpr std::array<const char*, 12> kMonthNames = {
    "January", "February", "March",     "April",   "May",      "June",
    "July",    "August",   "September", "October", "November", "December"};

constexpr std::array<const char*, 12> kMonthAbbr = {"Jan", "Feb", "Mar", "Apr",
                                                    "May", "Jun", "Jul", "Aug",
                                                    "Sep", "Oct", "Nov", "Dec"};

constexpr std::array<const char*, 7> kDayNames = {
    "Sunday",   "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday"};

constexpr std::array<const char*, 7> kDayAbbr = {"Sun", "Mon", "Tue", "Wed",
                                                 "Thu", "Fri", "Sat"};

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
  const bool neg_time = (iv.usecs < 0);
  const uint64_t abs_u = neg_time
                             ? (uint64_t{0} - static_cast<uint64_t>(iv.usecs))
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

Status EvalToCharRow(LogicalType /*return_type*/,
                     const std::vector<Vector>& arg_vecs, size_t in_idx,
                     Vector* dst, size_t out_idx, const FunctionContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const std::string_view fmt_str = arg_vecs[1].GetText(in_idx);
  const TypeId val_id = arg_vecs[0].type().id;

  if (val_id == TypeId::INTERVAL) {
    dst->SetText(out_idx, FormatIntervalToChar(
                              fmt_str, arg_vecs[0].GetInterval(in_idx)));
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
        FormatTemporalToChar(
            fmt_str, DecomposePgTimestamp(arg_vecs[0].GetTimestamp(in_idx)),
            /*has_tz=*/false, 0, ""));
    return Status::Ok();
  }

  if (val_id == TypeId::TIMESTAMPTZ) {
    const TimeZoneSpec* tz =
        (ctx != nullptr) ? ctx->TimeZone() : UtcTimeZone().get();
    const LocalTimeInfo local =
        tz->UtcToLocal(arg_vecs[0].GetTimestampTz(in_idx));
    dst->SetText(out_idx,
                 FormatTemporalToChar(
                     fmt_str, DecomposePgTimestamp(local.local_pg_usecs),
                     /*has_tz=*/true, local.utc_offset_sec, local.abbr));
    return Status::Ok();
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "to_char: unexpected operand type");
}

}  // namespace

void RegisterDateTimeConstructBuiltins(FunctionRegistry& registry) {
  registry.RegisterScalar(ScalarFunction{
      .name = "make_date",
      .explain_name = "make_date",
      .aliases = {},
      .min_args = 3,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintAllInt4,
      .resolve = &ResolveMakeDate,
      .eval = &RunScalarRowLoop<&EvalMakeDateRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "make_timestamp",
      .explain_name = "make_timestamp",
      .aliases = {},
      .min_args = 6,
      .max_args = 6,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintMakeTimestampArgs,
      .resolve = &ResolveMakeTimestamp<false>,
      .eval = &RunScalarRowLoop<&EvalMakeTimestampRow<false>>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "make_timestamptz",
      .explain_name = "make_timestamptz",
      .aliases = {},
      .min_args = 6,
      .max_args = 7,
      .volatility = FunctionVolatility::STABLE,
      .arg_hint = &HintMakeTimestampArgs,
      .resolve = &ResolveMakeTimestamp<true>,
      .eval = &RunScalarRowLoop<&EvalMakeTimestampRow<true>>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "make_interval",
      .explain_name = "make_interval",
      .aliases = {},
      .min_args = 0,
      .max_args = 7,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintMakeIntervalArgs,
      .resolve = &ResolveMakeInterval,
      .eval = &RunScalarRowLoop<&EvalMakeIntervalRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "to_char",
      .explain_name = "to_char",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::STABLE,
      .arg_hint = &HintToCharArgs,
      .resolve = &ResolveToCharFunc,
      .eval = &RunScalarRowLoop<&EvalToCharRow>,
  });
}

}  // namespace rocksql::function_detail
