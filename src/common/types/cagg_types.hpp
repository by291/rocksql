#pragma once

// =============================================================================
// common/types/cagg_types.hpp — Continuous Aggregate (Stage 3C) POD Policies
// =============================================================================
//
// Pure POD descriptors for Incremental Continuous Aggregates (`CREATE
// MATERIALIZED VIEW ... WITH (continuous = on, ...)`), strictly confined to
// `src/common/types/` so `catalog/`, `binder/`, `optimizer/`, `execution/`,
// and `server/` share identical bucket and policy definitions with zero upward
// dependencies.
// =============================================================================

#include <cstdint>
#include <string>

#include "common/types/type.hpp"

namespace rocksql {

// Time-bucketing function recognized in a Continuous Aggregate defining query.
enum class CaggBucketFuncKind : uint8_t {
  TIME_BUCKET = 0,
  DATE_BIN = 1,
};

// Immutable time-bucket specification extracted from the defining `SELECT`
// query at `CREATE MATERIALIZED VIEW` bind time.
struct CaggBucketSpec {
  CaggBucketFuncKind func_kind = CaggBucketFuncKind::TIME_BUCKET;

  // Source timestamp / integer column on `source_table`. Both persistent
  // `col_id` and `col_name` are stored so `CaggDirtyHook` and `ATTACH
  // PARTITION` always resolve child-partition column ordinals by name even when
  // an attached child has different physical column IDs or ordinals.
  uint32_t ts_col_id = 0;
  std::string ts_col_name;
  TypeId ts_type_id = TypeId::INVALID;  // TIMESTAMP, TIMESTAMPTZ, or INT8

  // Output column ordinal (0-based) of the bucket column in both the
  // materialized view and its internal `TIERED` backing table.
  uint32_t bucket_col_idx = 0;

  // Temporal stride (`PgInterval` fields) or integer stride (`INT8`).
  int32_t stride_months = 0;
  int32_t stride_days = 0;
  int64_t stride_micros = 0;
  int64_t int_stride = 0;

  // Explicit or default origin & offset (`INT8` units or PostgreSQL epoch
  // microseconds; default temporal origin is `2000-01-03 00:00:00`, i.e.,
  // `2 * 86'400'000'000` us).
  bool has_origin = false;
  int64_t origin_value = 0;
  bool has_offset = false;
  int64_t offset_micros = 0;

  // Optional IANA/POSIX timezone name for `time_bucket(interval, timestamptz,
  // text)` (empty means UTC / fixed-offset evaluation).
  std::string timezone_name;

  [[nodiscard]] bool IsTemporal() const noexcept {
    return ts_type_id == TypeId::TIMESTAMP || ts_type_id == TypeId::TIMESTAMPTZ;
  }

  [[nodiscard]] bool IsCalendarStride() const noexcept {
    return IsTemporal() && stride_months != 0;
  }

  [[nodiscard]] int64_t FixedTemporalStrideMicros() const noexcept {
    return static_cast<int64_t>(stride_days) * 86'400'000'000LL + stride_micros;
  }

  bool operator==(const CaggBucketSpec&) const = default;
};

// Runtime refresh, fusion, backing-partition, and lifecycle policy attached to
// a Continuous Aggregate (`WITH (...)` reloptions).
struct ContinuousAggPolicy {
  static constexpr int64_t kDefaultRefreshIntervalMs = 300'000;     // 5 minutes
  static constexpr int64_t kDefaultTemporalLagMicros = 60'000'000;  // 1 minute

  bool continuous = true;
  bool realtime = true;

  // Background refresh cadence in milliseconds (`0` disables automatic
  // background refresh for this materialized view).
  int64_t refresh_interval_ms = kDefaultRefreshIntervalMs;

  // Trailing lag window excluded from background materialization: microseconds
  // for `TIMESTAMP`/`TIMESTAMPTZ`, raw integer units for `INT8`.
  int64_t refresh_lag_units = kDefaultTemporalLagMicros;

  // Backing `TIERED` range-partition stride (immutable after `CREATE`).
  int32_t partition_interval_months = 0;
  int32_t partition_interval_days = 0;
  int64_t partition_interval_micros = 0;
  int64_t partition_interval_int = 0;

  // Optional `HOT -> COLD` PAX auto-sealing age forwarded to the backing
  // `TIERED` table's `PartitionLifecyclePolicy::tier_after`.
  bool has_columnar_tier_after = false;
  int32_t columnar_tier_after_months = 0;
  int32_t columnar_tier_after_days = 0;
  int64_t columnar_tier_after_micros = 0;

  // Optional independent rollup TTL forwarded to the backing `TIERED` table's
  // `PartitionLifecyclePolicy::retention`.
  bool has_retention = false;
  int32_t retention_months = 0;
  int32_t retention_days = 0;
  int64_t retention_micros = 0;

  bool operator==(const ContinuousAggPolicy&) const = default;
};

}  // namespace rocksql
