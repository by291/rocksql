// =============================================================================
// binder/bind_ddl_matview.cpp — Continuous Aggregate Materialized View Binder
// =============================================================================
//
// Semantically validates and binds Stage 3C Continuous Aggregate DDL:
//   - `CREATE MATERIALIZED VIEW ... WITH (continuous = on, ...) AS <SelectStmt>`
//   - `REFRESH MATERIALIZED VIEW [CONCURRENTLY] ... [WITH [NO] DATA]`
//   - `ALTER MATERIALIZED VIEW ... SET (...) / RESET (...)`
//   - `ALTER MATERIALIZED VIEW ... RENAME TO ...`
//   - `DROP MATERIALIZED VIEW ... [CASCADE | RESTRICT]`
//
// Enforces defining-query shape restrictions, immutable `time_bucket`/`date_bin`
// extraction, `NOT NULL` time column checks, reloption bounds and stride-to-
// partition-interval alignment, and column-level `dep_source_col_ids` tracking.
// =============================================================================

#include "binder/binder_internal.hpp"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "binder/expr_canonicalizer.hpp"
#include "catalog/partition_interval_math.hpp"
#include "common/base/config.hpp"
#include "common/base/text_utils.hpp"
#include "common/types/cagg_types.hpp"
#include "common/types/timezone.hpp"
#include "function/function_registry.hpp"

namespace rocksql::binder_detail {
namespace {

constexpr int64_t kUsecsPerMs = 1'000LL;
constexpr int64_t kUsecsPerDay = 86'400LL * 1'000'000LL;
constexpr int64_t kDefaultRefreshLagTemporalUsecs = 60LL * 1'000'000LL;

// Evaluates a strictly constant scalar expression (literal, cast, or unary
// +/- of constants) used inside `time_bucket(...)` / `date_bin(...)` arguments.
Result<Value> EvalImmutableBucketArg(const BoundExpr& expr,
                                     std::string_view arg_label) {
  switch (expr.kind) {
    case BoundExprKind::CONSTANT:
      return static_cast<const BoundConstantExpr&>(expr).value;

    case BoundExprKind::CAST: {
      const auto& c = static_cast<const BoundCastExpr&>(expr);
      if (c.arg == nullptr) {
        break;
      }
      auto inner = EvalImmutableBucketArg(*c.arg, arg_label);
      if (!inner.ok()) {
        return inner.status();
      }
      return inner.value().CastTo(c.return_type);
    }

    case BoundExprKind::UNARY: {
      const auto& u = static_cast<const BoundUnaryExpr&>(expr);
      if (u.arg == nullptr) {
        break;
      }
      auto inner = EvalImmutableBucketArg(*u.arg, arg_label);
      if (!inner.ok()) {
        return inner.status();
      }
      const Value& v = inner.value();
      if (v.IsNull()) {
        return v;
      }
      if (u.op == UnaryOp::PLUS) {
        return v;
      }
      if (u.op == UnaryOp::MINUS) {
        if (v.Type().id == TypeId::INT8) {
          return Value::MakeInt8(-v.GetInt8());
        }
        if (v.Type().id == TypeId::INT4) {
          return Value::MakeInt4(-v.GetInt4());
        }
        if (v.Type().id == TypeId::INTERVAL) {
          const PgInterval iv = v.GetInterval();
          return Value::MakeInterval(
              PgInterval{-iv.months, -iv.days, -iv.usecs});
        }
      }
      break;
    }

    default:
      break;
  }

  return Status::Errorf(
      SqlState::FEATURE_NOT_SUPPORTED,
      "continuous aggregate bucket {} argument must be an immutable constant",
      arg_label);
}

// Parses a PostgreSQL boolean reloption value (`on`/`true`/`1`/`yes` or
// `off`/`false`/`0`/`no`).
Result<bool> ParseCaggBoolOption(std::string_view key, std::string_view raw) {
  std::string lower;
  lower.reserve(raw.size());
  for (char ch : raw) {
    lower.push_back(text_utils::ToLowerAscii(ch));
  }
  if (lower == "on" || lower == "true" || lower == "1" || lower == "yes" ||
      lower == "t" || lower == "y") {
    return true;
  }
  if (lower == "off" || lower == "false" || lower == "0" || lower == "no" ||
      lower == "f" || lower == "n") {
    return false;
  }
  return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                        "invalid boolean value \"{}\" for option \"{}\"", raw,
                        key);
}

// Parses a non-negative integer value (for `INT8` `refresh_lag`).
Result<int64_t> ParseNonNegativeInt64Option(std::string_view key,
                                            std::string_view raw) {
  while (!raw.empty() && (raw.front() == ' ' || raw.front() == '\t')) {
    raw.remove_prefix(1);
  }
  while (!raw.empty() && (raw.back() == ' ' || raw.back() == '\t')) {
    raw.remove_suffix(1);
  }
  int64_t val = 0;
  const auto [ptr, ec] =
      std::from_chars(raw.data(), raw.data() + raw.size(), val);
  if (ec != std::errc{} || ptr != raw.data() + raw.size() || val < 0) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "option \"{}\" requires a non-negative integer (got \"{}\")", key, raw);
  }
  return val;
}

// Parses a non-negative fixed-width PG interval into microseconds (`months`
// must be 0). Accepts bare `"0"` as zero.
Result<int64_t> ParseNonNegativeFixedIntervalMicros(std::string_view key,
                                                    std::string_view raw) {
  std::string_view trimmed = raw;
  while (!trimmed.empty() &&
         (trimmed.front() == ' ' || trimmed.front() == '\t')) {
    trimmed.remove_prefix(1);
  }
  while (!trimmed.empty() &&
         (trimmed.back() == ' ' || trimmed.back() == '\t')) {
    trimmed.remove_suffix(1);
  }
  if (trimmed == "0") {
    return int64_t{0};
  }

  auto iv_res = Value::MakeText(std::string(trimmed))
                    .CastTo(LogicalType{TypeId::INTERVAL});
  if (!iv_res.ok()) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "invalid interval \"{}\" for option \"{}\"", raw,
                          key);
  }
  const PgInterval iv = iv_res.value().GetInterval();
  if (iv.months != 0) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "option \"{}\" requires a fixed-width interval without months/years "
        "(got \"{}\")",
        key, raw);
  }

  const __int128 total_us =
      static_cast<__int128>(iv.days) * static_cast<__int128>(kUsecsPerDay) +
      static_cast<__int128>(iv.usecs);
  if (total_us < 0 ||
      total_us > static_cast<__int128>(std::numeric_limits<int64_t>::max())) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "option \"{}\" must be non-negative and within range (got \"{}\")", key,
        raw);
  }
  return static_cast<int64_t>(total_us);
}

// Parses `refresh_interval` into milliseconds (`0` disables background refresh;
// positive sub-millisecond values clamp up to 1 ms; upper-bounded by
// `kMaxCaggRefreshIntervalMs`).
Result<int64_t> ParseRefreshIntervalMs(std::string_view raw) {
  auto us_res = ParseNonNegativeFixedIntervalMicros("refresh_interval", raw);
  if (!us_res.ok()) {
    return us_res.status();
  }
  const int64_t us = us_res.value();
  if (us == 0) {
    return int64_t{0};
  }
  const int64_t ms = std::max<int64_t>(1, us / kUsecsPerMs);
  if (ms > kMaxCaggRefreshIntervalMs) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "refresh_interval exceeds maximum of {} ms",
                          kMaxCaggRefreshIntervalMs);
  }
  return ms;
}

// Walks a bound expression tree inside a Continuous Aggregate defining query:
//   - Rejects subqueries, window calls, gapfill calls, grouping funcs, and any
//     non-IMMUTABLE scalar functions (`now()`, `random()`, etc.).
//   - Collects all referenced `source_table` `col_id`s into `dep_col_ids`.
Status ValidateCaggExprAndCollectCols(const BoundExpr* expr,
                                      uint64_t source_table_index,
                                      const TableCatalogEntry& source_table,
                                      std::vector<uint32_t>* dep_col_ids) {
  if (expr == nullptr) {
    return Status::Ok();
  }

  Status failure = Status::Ok();
  VisitBoundExpr(*expr, [&](const BoundExpr& node) -> VisitControl {
    if (!failure.ok()) {
      return VisitControl::STOP;
    }

    switch (node.kind) {
      case BoundExprKind::SUBQUERY:
        failure =
            Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                          "continuous aggregates do not support subqueries");
        return VisitControl::STOP;

      case BoundExprKind::WINDOW:
        failure = Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "continuous aggregates do not support window functions");
        return VisitControl::STOP;

      case BoundExprKind::GAPFILL_FUNC:
        failure = Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "continuous aggregates do not support time_bucket_gapfill / locf / "
            "interpolate in their defining query");
        return VisitControl::STOP;

      case BoundExprKind::GROUPING_FUNC:
        failure =
            Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                          "continuous aggregates do not support GROUPING()");
        return VisitControl::STOP;

      case BoundExprKind::PARAM:
        failure = Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "continuous aggregates cannot reference query parameters");
        return VisitControl::STOP;

      case BoundExprKind::OUTER_COLUMN_REF:
        failure = Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "continuous aggregates cannot reference correlated outer columns");
        return VisitControl::STOP;

      case BoundExprKind::SCALAR_FUNC: {
        const auto& sf = static_cast<const BoundScalarFuncExpr&>(node);
        if (sf.func != nullptr &&
            sf.func->volatility != FunctionVolatility::IMMUTABLE) {
          failure = Status::Errorf(
              SqlState::FEATURE_NOT_SUPPORTED,
              "continuous aggregate defining query cannot call non-immutable "
              "function \"{}\"",
              sf.func->name);
          return VisitControl::STOP;
        }
        break;
      }

      case BoundExprKind::COLUMN_REF: {
        const auto& cr = static_cast<const BoundColumnRefExpr&>(node);
        if (cr.binding.table_index == source_table_index &&
            cr.binding.column_index < source_table.columns.size()) {
          dep_col_ids->push_back(
              source_table.columns[cr.binding.column_index].col_id);
        }
        break;
      }

      default:
        break;
    }
    return VisitControl::CONTINUE;
  });

  return failure;
}

// Extracts and validates `CaggBucketSpec` from a top-level `time_bucket(...)`
// or `date_bin(...)` `BoundScalarFuncExpr` in the defining query's SELECT list.
Result<CaggBucketSpec> ExtractBucketSpec(
    const BoundScalarFuncExpr& sf, uint32_t bucket_col_idx,
    uint64_t source_table_index, const TableCatalogEntry& source_table) {
  CaggBucketSpec spec;
  spec.bucket_col_idx = bucket_col_idx;
  spec.func_kind = (sf.func->name == "date_bin")
                       ? CaggBucketFuncKind::DATE_BIN
                       : CaggBucketFuncKind::TIME_BUCKET;

  if (sf.args.size() < 2 || sf.args[0] == nullptr || sf.args[1] == nullptr) {
    return Status::Error(SqlState::INVALID_TABLE_DEFINITION,
                         "invalid time_bucket/date_bin call in continuous "
                         "aggregate");
  }

  // `args[1]` MUST be a direct column reference on `source_table` of type
  // `TIMESTAMP`, `TIMESTAMPTZ`, or `INT8`, and declared `NOT NULL`.
  if (sf.args[1]->kind != BoundExprKind::COLUMN_REF) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "continuous aggregate time_bucket/date_bin time argument must be a "
        "direct column reference");
  }
  const auto& ts_ref = static_cast<const BoundColumnRefExpr&>(*sf.args[1]);
  if (ts_ref.binding.table_index != source_table_index ||
      ts_ref.binding.column_index >= source_table.columns.size()) {
    return Status::Error(
        SqlState::INVALID_TABLE_DEFINITION,
        "continuous aggregate time column must belong to the source table");
  }

  const ColumnDef& ts_col = source_table.columns[ts_ref.binding.column_index];
  if (ts_col.type.id != TypeId::TIMESTAMP &&
      ts_col.type.id != TypeId::TIMESTAMPTZ && ts_col.type.id != TypeId::INT8) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "continuous aggregate time column \"{}\" must be TIMESTAMP, "
        "TIMESTAMPTZ, or INT8 (got {})",
        ts_col.name, ts_col.type.Name());
  }
  if (ts_col.nullable) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "continuous aggregate time column \"{}\" must be declared NOT NULL",
        ts_col.name);
  }

  spec.ts_col_id = ts_col.col_id;
  spec.ts_col_name = ts_col.name;
  spec.ts_type_id = ts_col.type.id;

  // Evaluate constant stride `args[0]`.
  auto stride_res = EvalImmutableBucketArg(*sf.args[0], "stride");
  if (!stride_res.ok()) {
    return stride_res.status();
  }
  const Value& stride_val = stride_res.value();
  if (stride_val.IsNull()) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "bucket width cannot be NULL");
  }

  if (!spec.IsTemporal()) {
    const int64_t step = stride_val.GetInt8();
    if (step <= 0) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "integer bucket width must be greater than zero");
    }
    spec.int_stride = step;

    if (sf.args.size() >= 3 && sf.args[2] != nullptr) {
      auto off_res = EvalImmutableBucketArg(*sf.args[2], "offset");
      if (!off_res.ok()) {
        return off_res.status();
      }
      if (!off_res.value().IsNull()) {
        spec.has_offset = true;
        spec.offset_micros = off_res.value().GetInt8();
      }
    }
    return spec;
  }

  // Temporal (`TIMESTAMP` / `TIMESTAMPTZ`) stride.
  const PgInterval iv = stride_val.GetInterval();
  const bool has_months = (iv.months != 0);
  const bool has_fixed = (iv.days != 0 || iv.usecs != 0);
  if (has_months && has_fixed) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "continuous aggregate bucket width cannot mix calendar months with "
        "days or sub-day units");
  }
  if (has_months) {
    if (iv.months <= 0) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "bucket width must be greater than zero");
    }
  } else {
    const __int128 total_us =
        static_cast<__int128>(iv.days) * static_cast<__int128>(kUsecsPerDay) +
        static_cast<__int128>(iv.usecs);
    if (total_us <= 0) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "bucket width must be greater than zero");
    }
  }
  spec.stride_months = iv.months;
  spec.stride_days = iv.days;
  spec.stride_micros = iv.usecs;

  // Extract optional origin / offset / timezone from `args[2..]` (already
  // canonically ordered by `ResolveTimeBucketFunc` / `ResolveDateBinFunc`).
  if (spec.func_kind == CaggBucketFuncKind::DATE_BIN) {
    if (sf.args.size() < 3 || sf.args[2] == nullptr) {
      return Status::Error(SqlState::INVALID_TABLE_DEFINITION,
                           "date_bin requires an origin argument");
    }
    auto orig_res = EvalImmutableBucketArg(*sf.args[2], "origin");
    if (!orig_res.ok()) {
      return orig_res.status();
    }
    if (orig_res.value().IsNull()) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "date_bin origin cannot be NULL");
    }
    spec.has_origin = true;
    spec.origin_value = orig_res.value().Type().id == TypeId::TIMESTAMPTZ
                            ? orig_res.value().GetTimestampTz()
                            : orig_res.value().GetTimestamp();
    return spec;
  }

  for (size_t i = 2; i < sf.args.size(); ++i) {
    if (sf.args[i] == nullptr) {
      continue;
    }
    const TypeId atid = sf.args[i]->return_type.id;
    auto val_res = EvalImmutableBucketArg(*sf.args[i], "optional");
    if (!val_res.ok()) {
      return val_res.status();
    }
    if (val_res.value().IsNull()) {
      continue;
    }

    if (atid == TypeId::TIMESTAMP || atid == TypeId::TIMESTAMPTZ) {
      spec.has_origin = true;
      spec.origin_value = (atid == TypeId::TIMESTAMPTZ)
                              ? val_res.value().GetTimestampTz()
                              : val_res.value().GetTimestamp();
    } else if (atid == TypeId::INTERVAL) {
      const PgInterval off_iv = val_res.value().GetInterval();
      if (off_iv.months != 0) {
        return Status::Error(
            SqlState::INVALID_PARAMETER_VALUE,
            "time_bucket offset cannot contain calendar months");
      }
      spec.has_offset = true;
      spec.offset_micros =
          static_cast<int64_t>(static_cast<__int128>(off_iv.days) *
                                   static_cast<__int128>(kUsecsPerDay) +
                               static_cast<__int128>(off_iv.usecs));
    } else if (atid == TypeId::TEXT) {
      const std::string tz_name = val_res.value().GetText();
      auto tz_res = ResolveTimeZone(tz_name);
      if (!tz_res.ok()) {
        return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                              "invalid timezone \"{}\" in time_bucket",
                              tz_name);
      }
      spec.timezone_name = tz_name;
    }
  }

  return spec;
}

// Validates that an explicit `partition_interval` is positive and an exact
// multiple of `bucket`'s stride so every bucket lands inside one backing
// partition without ever straddling a partition boundary.
Status ValidateAndApplyPartitionInterval(const CaggBucketSpec& bucket,
                                         std::optional<std::string_view> raw_pi,
                                         ContinuousAggPolicy* pol) {
  if (!bucket.IsTemporal()) {
    const int64_t stride = bucket.int_stride;
    if (!raw_pi.has_value()) {
      const __int128 raw_def =
          std::max<__int128>(static_cast<__int128>(stride) * 1000, 1000);
      const __int128 aligned = ((raw_def + stride - 1) / stride) * stride;
      if (aligned >
          static_cast<__int128>(std::numeric_limits<int64_t>::max())) {
        pol->partition_interval_int = stride;
      } else {
        pol->partition_interval_int = static_cast<int64_t>(aligned);
      }
      return Status::Ok();
    }

    auto pi_res =
        ParsePartitionIntervalOption(*raw_pi, LogicalType{TypeId::INT8});
    if (!pi_res.ok()) {
      return pi_res.status();
    }
    const int64_t step = pi_res.value().int64_step;
    if (step <= 0 || (step % stride) != 0) {
      return Status::Errorf(
          SqlState::INVALID_PARAMETER_VALUE,
          "partition_interval ({}) must be a positive multiple of bucket width "
          "({})",
          step, stride);
    }
    pol->partition_interval_int = step;
    return Status::Ok();
  }

  // Temporal (`TIMESTAMP` / `TIMESTAMPTZ`).
  if (!raw_pi.has_value()) {
    if (bucket.stride_months > 0) {
      pol->partition_interval_months =
          std::max<int32_t>(bucket.stride_months, 1);
      pol->partition_interval_days = 0;
      pol->partition_interval_micros = 0;
      return Status::Ok();
    }

    const __int128 stride_us = static_cast<__int128>(bucket.stride_days) *
                                   static_cast<__int128>(kUsecsPerDay) +
                               static_cast<__int128>(bucket.stride_micros);
    const __int128 min_target =
        std::max<__int128>(stride_us * 7, static_cast<__int128>(kUsecsPerDay));
    const __int128 aligned =
        ((min_target + stride_us - 1) / stride_us) * stride_us;
    pol->partition_interval_months = 0;
    pol->partition_interval_days =
        static_cast<int32_t>(aligned / static_cast<__int128>(kUsecsPerDay));
    pol->partition_interval_micros =
        static_cast<int64_t>(aligned % static_cast<__int128>(kUsecsPerDay));
    return Status::Ok();
  }

  auto pi_res =
      ParsePartitionIntervalOption(*raw_pi, LogicalType{bucket.ts_type_id});
  if (!pi_res.ok()) {
    return pi_res.status();
  }
  const PgInterval pi = pi_res.value().time_interval;
  if (bucket.stride_months > 0) {
    if (pi.months <= 0 || pi.days != 0 || pi.usecs != 0 ||
        (pi.months % bucket.stride_months) != 0) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "partition_interval must be a positive month multiple of calendar "
          "bucket width");
    }
  } else {
    const __int128 stride_us = static_cast<__int128>(bucket.stride_days) *
                                   static_cast<__int128>(kUsecsPerDay) +
                               static_cast<__int128>(bucket.stride_micros);
    if (pi.months > 0) {
      if (pi.days != 0 || pi.usecs != 0 ||
          (static_cast<__int128>(kUsecsPerDay) % stride_us) != 0) {
        return Status::Error(
            SqlState::INVALID_PARAMETER_VALUE,
            "calendar month partition_interval requires bucket width to divide "
            "1 day evenly");
      }
    } else {
      const __int128 pi_us =
          static_cast<__int128>(pi.days) * static_cast<__int128>(kUsecsPerDay) +
          static_cast<__int128>(pi.usecs);
      if (pi_us <= 0 || (pi_us % stride_us) != 0) {
        return Status::Error(
            SqlState::INVALID_PARAMETER_VALUE,
            "partition_interval must be a positive multiple of bucket width");
      }
    }
  }

  pol->partition_interval_months = pi.months;
  pol->partition_interval_days = pi.days;
  pol->partition_interval_micros = pi.usecs;
  return Status::Ok();
}

}  // namespace

Result<std::unique_ptr<BoundStatement>> BindCreateMaterializedView(
    const ast::CreateMaterializedViewStmt& stmt, const CatalogView& catalog) {
  if (stmt.mv_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "materialized view name cannot be empty");
  }
  if (stmt.query == nullptr) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "CREATE MATERIALIZED VIEW missing defining SELECT query");
  }
  if (stmt.schema_name == Catalog::kPgCatalogSchema ||
      stmt.schema_name.starts_with("pg_")) {
    return Status::Errorf(
        SqlState::INSUFFICIENT_PRIVILEGE,
        "cannot create materialized view in system schema \"{}\"",
        stmt.schema_name);
  }

  // 1. Pre-validate raw WITH (...) option keys & `continuous = on` requirement.
  std::unordered_set<std::string_view> seen_opts;
  bool has_continuous = false;
  bool continuous_on = false;
  std::optional<std::string_view> opt_realtime;
  std::optional<std::string_view> opt_refresh_interval;
  std::optional<std::string_view> opt_refresh_lag;
  std::optional<std::string_view> opt_partition_interval;
  std::optional<std::string_view> opt_tier_after;
  std::optional<std::string_view> opt_retention;

  for (const auto& [k, v] : stmt.with_options) {
    if (!seen_opts.insert(k).second) {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "parameter \"{}\" specified more than once", k);
    }
    if (k == "continuous") {
      has_continuous = true;
      auto b = ParseCaggBoolOption(k, v);
      if (!b.ok()) {
        return b.status();
      }
      continuous_on = b.value();
    } else if (k == "realtime") {
      opt_realtime = v;
    } else if (k == "refresh_interval") {
      opt_refresh_interval = v;
    } else if (k == "refresh_lag") {
      opt_refresh_lag = v;
    } else if (k == "partition_interval") {
      opt_partition_interval = v;
    } else if (k == "columnar_tier_after") {
      opt_tier_after = v;
    } else if (k == "retention") {
      opt_retention = v;
    } else {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "unrecognized materialized view parameter \"{}\"",
                            k);
    }
  }

  if (!has_continuous || !continuous_on) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "non-continuous materialized views are not supported; specify "
        "WITH (continuous = on)");
  }

  auto schema_res = catalog.ResolveCreationSchema(stmt.schema_name);
  if (!schema_res.ok()) {
    return schema_res.status();
  }
  const std::string resolved_schema = std::move(schema_res).value();

  // 2. Enforce defining-query AST shape rules before binding.
  const ast::SelectStmt& q = *stmt.query;
  if (q.set_op != ast::SetOpKind::NONE) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "continuous aggregates do not support UNION / INTERSECT / EXCEPT");
  }
  if (!q.ctes.empty() || q.with_recursive) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "continuous aggregates do not support WITH CTEs");
  }
  if (q.distinct) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "continuous aggregates do not support SELECT DISTINCT");
  }
  if (q.having != nullptr) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "continuous aggregates do not support HAVING");
  }
  if (!q.window_clause.empty()) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "continuous aggregates do not support WINDOW clauses");
  }
  if (!q.order_by.empty()) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "continuous aggregates do not support ORDER BY");
  }
  if (q.limit != nullptr || q.offset != nullptr) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "continuous aggregates do not support LIMIT / OFFSET");
  }
  if (!q.locking_clauses.empty()) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "continuous aggregates do not support FOR UPDATE / FOR SHARE");
  }
  if (!q.grouping_sets.empty()) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "continuous aggregates do not support GROUPING SETS / ROLLUP / CUBE");
  }
  if (q.from_expr == nullptr ||
      q.from_expr->kind != ast::TableExprKind::TABLE_REF) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "continuous aggregate query must select from a single base table");
  }

  // 3. Bind the defining SELECT query cleanly.
  ViewExpandState view_state;
  auto bound_res = BindSelect(q, catalog, /*params=*/nullptr, &view_state);
  if (!bound_res.ok()) {
    return bound_res.status();
  }
  const auto& bound_sel = static_cast<const BoundSelect&>(*bound_res.value());

  if (bound_sel.from_ref == nullptr ||
      bound_sel.from_ref->kind != BoundTableRefKind::BASE_TABLE ||
      bound_sel.table == nullptr) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "continuous aggregates require a concrete or partitioned base table "
        "as the source relation");
  }

  const auto& base_ref =
      static_cast<const BoundBaseTableRef&>(*bound_sel.from_ref);
  const TableCatalogEntry& source_table = *base_ref.table;
  if (source_table.parent_table_id != 0) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "continuous aggregates must target the root partitioned table, not an "
        "individual partition");
  }
  if (bound_sel.gapfill_spec.has_value() || !bound_sel.gapfill_exprs.empty() ||
      !bound_sel.windows.empty() || !bound_sel.grouping_funcs.empty()) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "continuous aggregates do not support window, gapfill, or GROUPING() "
        "functions in their defining query");
  }
  if (bound_sel.group_by.empty()) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "continuous aggregate query must GROUP BY the time_bucket() column");
  }

  // 4. Validate every expression in SELECT, WHERE, GROUP BY, and aggregates,
  //    collecting exact column-level dependencies on `source_table`.
  std::vector<uint32_t> dep_source_col_ids;
  if (Status st = ValidateCaggExprAndCollectCols(
          bound_sel.where_expr.get(), base_ref.table_index, source_table,
          &dep_source_col_ids);
      !st.ok()) {
    return st;
  }
  for (const auto& gb : bound_sel.group_by) {
    if (Status st = ValidateCaggExprAndCollectCols(
            gb.get(), base_ref.table_index, source_table, &dep_source_col_ids);
        !st.ok()) {
      return st;
    }
  }
  for (const auto& agg : bound_sel.aggregates) {
    if (Status st = ValidateCaggExprAndCollectCols(
            agg.get(), base_ref.table_index, source_table, &dep_source_col_ids);
        !st.ok()) {
      return st;
    }
  }
  for (const BoundSelectItem& item : bound_sel.select_list) {
    if (Status st = ValidateCaggExprAndCollectCols(
            item.expr.get(), base_ref.table_index, source_table,
            &dep_source_col_ids);
        !st.ok()) {
      return st;
    }
  }

  // 5. Locate the unique top-level `time_bucket(...)` or `date_bin(...)`
  //    output column and verify it appears in `GROUP BY`.
  std::vector<std::unique_ptr<BoundExpr>> canon_gb;
  canon_gb.reserve(bound_sel.group_by.size());
  for (const auto& gb : bound_sel.group_by) {
    canon_gb.push_back(CanonicalizeExprForIndexMatch(*gb));
  }

  std::optional<uint32_t> bucket_col_idx;
  std::vector<uint32_t> group_key_col_indices;

  for (size_t i = 0; i < bound_sel.select_list.size(); ++i) {
    const BoundExpr* e = bound_sel.select_list[i].expr.get();
    if (e == nullptr) {
      continue;
    }

    if (e->kind == BoundExprKind::SCALAR_FUNC) {
      const auto& sf = static_cast<const BoundScalarFuncExpr&>(*e);
      if (sf.func != nullptr &&
          (sf.func->name == "time_bucket" || sf.func->name == "date_bin")) {
        if (bucket_col_idx.has_value()) {
          return Status::Error(
              SqlState::FEATURE_NOT_SUPPORTED,
              "continuous aggregate query must contain exactly one "
              "time_bucket() or date_bin() output column");
        }
        bucket_col_idx = static_cast<uint32_t>(i);
        continue;
      }
    }

    // Track non-bucket GROUP BY output columns for backing `columnar_order_by`.
    std::unique_ptr<BoundExpr> canon_item = CanonicalizeExprForIndexMatch(*e);
    for (const auto& cgb : canon_gb) {
      if (BoundExprEquals(*canon_item, *cgb)) {
        group_key_col_indices.push_back(static_cast<uint32_t>(i));
        break;
      }
    }
  }

  if (!bucket_col_idx.has_value()) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "continuous aggregate query must project a top-level time_bucket() or "
        "date_bin() column");
  }

  // Verify the bucket expression itself appears in `GROUP BY`.
  const BoundExpr& bucket_expr = *bound_sel.select_list[*bucket_col_idx].expr;
  std::unique_ptr<BoundExpr> canon_bucket =
      CanonicalizeExprForIndexMatch(bucket_expr);
  bool bucket_in_group_by = false;
  for (const auto& cgb : canon_gb) {
    if (BoundExprEquals(*canon_bucket, *cgb)) {
      bucket_in_group_by = true;
      break;
    }
  }
  if (!bucket_in_group_by) {
    return Status::Error(
        SqlState::GROUPING_ERROR,
        "continuous aggregate time_bucket() / date_bin() column must appear in "
        "GROUP BY");
  }

  auto bucket_spec_res =
      ExtractBucketSpec(static_cast<const BoundScalarFuncExpr&>(bucket_expr),
                        *bucket_col_idx, base_ref.table_index, source_table);
  if (!bucket_spec_res.ok()) {
    return bucket_spec_res.status();
  }
  CaggBucketSpec bucket_spec = std::move(bucket_spec_res).value();

  // Always include `ts_col_id` in `dep_source_col_ids`.
  dep_source_col_ids.push_back(bucket_spec.ts_col_id);
  std::sort(dep_source_col_ids.begin(), dep_source_col_ids.end());
  dep_source_col_ids.erase(
      std::unique(dep_source_col_ids.begin(), dep_source_col_ids.end()),
      dep_source_col_ids.end());

  // 6. Resolve output columns & validate explicit column aliases.
  if (stmt.col_names.size() > bound_sel.select_list.size()) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "CREATE MATERIALIZED VIEW specifies more column names than columns");
  }

  std::vector<ViewColumnDef> columns;
  columns.reserve(bound_sel.select_list.size());
  std::unordered_set<std::string_view> seen_cols;
  seen_cols.reserve(bound_sel.select_list.size());

  for (size_t i = 0; i < bound_sel.select_list.size(); ++i) {
    std::string col_name =
        (i < stmt.col_names.size() && !stmt.col_names[i].empty())
            ? stmt.col_names[i]
            : bound_sel.select_list[i].name;
    if (col_name.empty()) {
      col_name = "?column?";
    }
    LogicalType col_type = bound_sel.select_list[i].expr->return_type;
    if (col_type.id == TypeId::SQL_NULL) {
      col_type = LogicalType{TypeId::TEXT};
    }
    columns.push_back(ViewColumnDef{std::move(col_name), col_type});
    if (!seen_cols.insert(columns.back().name).second) {
      return Status::Errorf(SqlState::DUPLICATE_COLUMN,
                            "column \"{}\" specified more than once",
                            columns.back().name);
    }
  }

  // 7. Resolve and validate ContinuousAggPolicy reloptions against
  //    `bucket_spec`.
  ContinuousAggPolicy policy;
  policy.continuous = true;
  policy.realtime = true;
  policy.refresh_interval_ms = 300'000;
  policy.refresh_lag_units =
      bucket_spec.IsTemporal() ? kDefaultRefreshLagTemporalUsecs : 0;

  if (opt_realtime.has_value()) {
    auto b = ParseCaggBoolOption("realtime", *opt_realtime);
    if (!b.ok()) {
      return b.status();
    }
    policy.realtime = b.value();
  }
  if (opt_refresh_interval.has_value()) {
    auto ms = ParseRefreshIntervalMs(*opt_refresh_interval);
    if (!ms.ok()) {
      return ms.status();
    }
    policy.refresh_interval_ms = ms.value();
  }
  if (opt_refresh_lag.has_value()) {
    if (bucket_spec.IsTemporal()) {
      auto us =
          ParseNonNegativeFixedIntervalMicros("refresh_lag", *opt_refresh_lag);
      if (!us.ok()) {
        return us.status();
      }
      policy.refresh_lag_units = us.value();
    } else {
      auto lag = ParseNonNegativeInt64Option("refresh_lag", *opt_refresh_lag);
      if (!lag.ok()) {
        return lag.status();
      }
      policy.refresh_lag_units = lag.value();
    }
  }

  if (Status st = ValidateAndApplyPartitionInterval(
          bucket_spec, opt_partition_interval, &policy);
      !st.ok()) {
    return st;
  }

  if (opt_tier_after.has_value()) {
    if (!bucket_spec.IsTemporal()) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "columnar_tier_after requires a temporal time_bucket column");
    }
    auto iv = ParseTemporalPolicyIntervalOption(
        *opt_tier_after, LogicalType{bucket_spec.ts_type_id},
        "columnar_tier_after");
    if (!iv.ok()) {
      return iv.status();
    }
    policy.has_columnar_tier_after = true;
    policy.columnar_tier_after_months = iv.value().time_interval.months;
    policy.columnar_tier_after_days = iv.value().time_interval.days;
    policy.columnar_tier_after_micros = iv.value().time_interval.usecs;
  }

  if (opt_retention.has_value()) {
    if (!bucket_spec.IsTemporal()) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "retention requires a temporal time_bucket column");
    }
    auto iv = ParseTemporalPolicyIntervalOption(
        *opt_retention, LogicalType{bucket_spec.ts_type_id}, "retention");
    if (!iv.ok()) {
      return iv.status();
    }
    policy.has_retention = true;
    policy.retention_months = iv.value().time_interval.months;
    policy.retention_days = iv.value().time_interval.days;
    policy.retention_micros = iv.value().time_interval.usecs;
  }

  CreateMaterializedViewRequest req;
  req.schema_name = resolved_schema;
  req.view_name = stmt.mv_name;
  req.if_not_exists = stmt.if_not_exists;
  req.query_sql = stmt.query_sql;
  req.source_table_id = source_table.table_id;
  req.source_schema_name = source_table.schema_name;
  req.source_table_name = source_table.table_name;
  req.dep_source_col_ids = std::move(dep_source_col_ids);
  req.columns = std::move(columns);
  req.bucket_spec = std::move(bucket_spec);
  req.policy = policy;
  req.group_key_col_indices = std::move(group_key_col_indices);

  return std::make_unique<BoundCreateMaterializedView>(std::move(req),
                                                       stmt.skip_data);
}

Result<std::unique_ptr<BoundStatement>> BindRefreshMaterializedView(
    const ast::RefreshMaterializedViewStmt& stmt, const CatalogView& catalog) {
  auto rel_res = catalog.ResolveRelation(stmt.schema_name, stmt.mv_name);
  if (!rel_res.ok()) {
    return rel_res.status();
  }
  const ResolvedRelation& rel = rel_res.value();
  if (rel.kind == ResolvedRelationKind::NONE) {
    return Status::Errorf(SqlState::UNDEFINED_TABLE,
                          "materialized view \"{}\" does not exist",
                          stmt.mv_name);
  }
  if (rel.kind != ResolvedRelationKind::MATVIEW || rel.matview == nullptr) {
    return Status::Errorf(SqlState::WRONG_OBJECT_TYPE,
                          "\"{}\" is not a materialized view", stmt.mv_name);
  }

  return std::make_unique<BoundRefreshMaterializedView>(
      rel.matview->schema_name, rel.matview->view_name, stmt.concurrent,
      stmt.skip_data);
}

Result<std::unique_ptr<BoundStatement>> BindAlterMaterializedView(
    const ast::AlterMaterializedViewStmt& stmt, const CatalogView& catalog) {
  auto rel_res = catalog.ResolveRelation(stmt.schema_name, stmt.mv_name);
  if (!rel_res.ok()) {
    if (stmt.if_exists &&
        rel_res.status().sql_state() == SqlState::INVALID_SCHEMA_NAME) {
      AlterMaterializedViewRequest noop;
      noop.schema_name = stmt.schema_name;
      noop.view_name = stmt.mv_name;
      noop.if_exists = true;
      return std::make_unique<BoundAlterMaterializedView>(std::move(noop));
    }
    return rel_res.status();
  }

  const ResolvedRelation& rel = rel_res.value();
  if (rel.kind == ResolvedRelationKind::NONE) {
    if (stmt.if_exists) {
      AlterMaterializedViewRequest noop;
      noop.schema_name = stmt.schema_name.empty()
                             ? std::string(Catalog::kDefaultSchema)
                             : stmt.schema_name;
      noop.view_name = stmt.mv_name;
      noop.if_exists = true;
      return std::make_unique<BoundAlterMaterializedView>(std::move(noop));
    }
    return Status::Errorf(SqlState::UNDEFINED_TABLE,
                          "materialized view \"{}\" does not exist",
                          stmt.mv_name);
  }
  if (rel.kind != ResolvedRelationKind::MATVIEW || rel.matview == nullptr) {
    return Status::Errorf(SqlState::WRONG_OBJECT_TYPE,
                          "\"{}\" is not a materialized view", stmt.mv_name);
  }

  const MaterializedViewCatalogEntry& mv = *rel.matview;
  AlterMaterializedViewRequest req;
  req.schema_name = mv.schema_name;
  req.view_name = mv.view_name;
  req.if_exists = stmt.if_exists;

  std::unordered_set<std::string_view> seen;
  for (const auto& [k, v] : stmt.set_options) {
    if (!seen.insert(k).second) {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "parameter \"{}\" specified more than once", k);
    }
    if (k == "continuous" || k == "partition_interval") {
      return Status::Errorf(
          SqlState::FEATURE_NOT_SUPPORTED,
          "materialized view option \"{}\" cannot be altered after creation",
          k);
    } else if (k == "realtime") {
      auto b = ParseCaggBoolOption(k, v);
      if (!b.ok()) {
        return b.status();
      }
      req.set_realtime = b.value();
    } else if (k == "refresh_interval") {
      auto ms = ParseRefreshIntervalMs(v);
      if (!ms.ok()) {
        return ms.status();
      }
      req.set_refresh_interval_ms = ms.value();
    } else if (k == "refresh_lag") {
      if (mv.bucket_spec.IsTemporal()) {
        auto us = ParseNonNegativeFixedIntervalMicros(k, v);
        if (!us.ok()) {
          return us.status();
        }
        req.set_refresh_lag_units = us.value();
      } else {
        auto lag = ParseNonNegativeInt64Option(k, v);
        if (!lag.ok()) {
          return lag.status();
        }
        req.set_refresh_lag_units = lag.value();
      }
    } else if (k == "columnar_tier_after") {
      if (!mv.bucket_spec.IsTemporal()) {
        return Status::Error(
            SqlState::INVALID_PARAMETER_VALUE,
            "columnar_tier_after requires a temporal time_bucket column");
      }
      auto iv = ParseTemporalPolicyIntervalOption(
          v, LogicalType{mv.bucket_spec.ts_type_id}, k);
      if (!iv.ok()) {
        return iv.status();
      }
      req.update_columnar_tier_after = true;
      req.has_columnar_tier_after = true;
      req.tier_after_months = iv.value().time_interval.months;
      req.tier_after_days = iv.value().time_interval.days;
      req.tier_after_micros = iv.value().time_interval.usecs;
    } else if (k == "retention") {
      if (!mv.bucket_spec.IsTemporal()) {
        return Status::Error(
            SqlState::INVALID_PARAMETER_VALUE,
            "retention requires a temporal time_bucket column");
      }
      auto iv = ParseTemporalPolicyIntervalOption(
          v, LogicalType{mv.bucket_spec.ts_type_id}, k);
      if (!iv.ok()) {
        return iv.status();
      }
      req.update_retention = true;
      req.has_retention = true;
      req.retention_months = iv.value().time_interval.months;
      req.retention_days = iv.value().time_interval.days;
      req.retention_micros = iv.value().time_interval.usecs;
    } else {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "unrecognized materialized view parameter \"{}\"",
                            k);
    }
  }

  for (const std::string& k : stmt.reset_options) {
    if (!seen.insert(k).second) {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "parameter \"{}\" specified more than once", k);
    }
    if (k == "continuous" || k == "partition_interval") {
      return Status::Errorf(
          SqlState::FEATURE_NOT_SUPPORTED,
          "materialized view option \"{}\" cannot be reset after creation", k);
    } else if (k == "realtime") {
      req.set_realtime = true;
    } else if (k == "refresh_interval") {
      req.set_refresh_interval_ms = 300'000;
    } else if (k == "refresh_lag") {
      req.set_refresh_lag_units =
          mv.bucket_spec.IsTemporal() ? kDefaultRefreshLagTemporalUsecs : 0;
    } else if (k == "columnar_tier_after") {
      req.update_columnar_tier_after = true;
      req.has_columnar_tier_after = false;
      req.tier_after_months = 0;
      req.tier_after_days = 0;
      req.tier_after_micros = 0;
    } else if (k == "retention") {
      req.update_retention = true;
      req.has_retention = false;
      req.retention_months = 0;
      req.retention_days = 0;
      req.retention_micros = 0;
    } else {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "unrecognized materialized view parameter \"{}\"",
                            k);
    }
  }

  return std::make_unique<BoundAlterMaterializedView>(std::move(req));
}

Result<std::unique_ptr<BoundStatement>> BindRenameMaterializedView(
    const ast::RenameMaterializedViewStmt& stmt, const CatalogView& catalog) {
  auto rel_res = catalog.ResolveRelation(stmt.schema_name, stmt.mv_name);
  if (!rel_res.ok()) {
    if (stmt.if_exists &&
        rel_res.status().sql_state() == SqlState::INVALID_SCHEMA_NAME) {
      return std::make_unique<BoundRenameMaterializedView>(
          stmt.schema_name, stmt.mv_name, stmt.new_name, /*if_exists=*/true);
    }
    return rel_res.status();
  }

  const ResolvedRelation& rel = rel_res.value();
  if (rel.kind == ResolvedRelationKind::NONE) {
    if (stmt.if_exists) {
      return std::make_unique<BoundRenameMaterializedView>(
          stmt.schema_name.empty() ? std::string(Catalog::kDefaultSchema)
                                   : stmt.schema_name,
          stmt.mv_name, stmt.new_name, /*if_exists=*/true);
    }
    return Status::Errorf(SqlState::UNDEFINED_TABLE,
                          "materialized view \"{}\" does not exist",
                          stmt.mv_name);
  }
  if (rel.kind != ResolvedRelationKind::MATVIEW || rel.matview == nullptr) {
    return Status::Errorf(SqlState::WRONG_OBJECT_TYPE,
                          "\"{}\" is not a materialized view", stmt.mv_name);
  }

  return std::make_unique<BoundRenameMaterializedView>(
      rel.matview->schema_name, rel.matview->view_name, stmt.new_name,
      stmt.if_exists);
}

Result<std::unique_ptr<BoundStatement>> BindDropMaterializedView(
    const ast::DropMaterializedViewStmt& stmt, const CatalogView& catalog) {
  if (stmt.targets.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "materialized view name cannot be empty");
  }

  std::vector<std::pair<std::string, std::string>> targets;
  targets.reserve(stmt.targets.size());
  for (const ast::TableRef& ref : stmt.targets) {
    if (ref.table_name.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "materialized view name cannot be empty");
    }
    if (ref.schema_name == Catalog::kPgCatalogSchema ||
        ref.schema_name == Catalog::kInternalSchemaName) {
      return Status::Errorf(SqlState::INSUFFICIENT_PRIVILEGE,
                            "cannot drop system relation \"{}.{}\"",
                            ref.schema_name, ref.table_name);
    }

    auto rel_res = catalog.ResolveRelation(ref.schema_name, ref.table_name);
    if (!rel_res.ok()) {
      if (stmt.if_exists &&
          rel_res.status().sql_state() == SqlState::INVALID_SCHEMA_NAME) {
        targets.emplace_back(ref.schema_name, ref.table_name);
        continue;
      }
      return rel_res.status();
    }

    const ResolvedRelation& rel = rel_res.value();
    if (rel.kind == ResolvedRelationKind::TABLE ||
        rel.kind == ResolvedRelationKind::VIEW ||
        rel.kind == ResolvedRelationKind::SEQUENCE ||
        rel.kind == ResolvedRelationKind::VIRTUAL_PG_CATALOG) {
      return Status::Errorf(SqlState::WRONG_OBJECT_TYPE,
                            "\"{}\" is not a materialized view",
                            ref.table_name);
    }

    std::string resolved_schema =
        (rel.kind == ResolvedRelationKind::MATVIEW)
            ? rel.schema_name
            : (ref.schema_name.empty() ? std::string(Catalog::kDefaultSchema)
                                       : ref.schema_name);
    targets.emplace_back(std::move(resolved_schema), ref.table_name);
  }

  return std::make_unique<BoundDropMaterializedView>(
      std::move(targets), stmt.if_exists, stmt.cascade);
}

}  // namespace rocksql::binder_detail
