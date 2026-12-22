#pragma once

// =============================================================================
// common/types/time_bucket_math.hpp — Shared Time-Bucket & Grid Alignment Math
// =============================================================================
//
// Dependency-free leaf arithmetic shared across:
//   - Scalar functions (`date_bin`, `time_bucket` in `function/builtins/`)
//   - Optimizer monotonic range pushdown (`optimizer/rewrites/`)
//   - Streaming `PhysicalGapfillOperator` (`execution/operators/gapfill.cpp`)
//   - Continuous Aggregates watermark alignment (Stage 3C)
//
// Keeping a single source of truth in `common/types/` guarantees zero
// arithmetic drift between runtime evaluation, optimizer pruning, and gapfill
// bucket generation while obeying RockSQL's compile firewall (`common/types`
// has zero upward dependencies).
// =============================================================================

#include <cstdint>

#include "common/base/status.hpp"
#include "common/types/timezone.hpp"
#include "common/types/type.hpp"

namespace rocksql::time_bucket_math {

// Default TimescaleDB Monday epoch: 2000-01-03 00:00:00 (PG microseconds).
// PostgreSQL's epoch is 2000-01-01 00:00:00 (Saturday), so Monday is +2 days.
// Used for fixed-width intervals (weeks align to Monday; days/hours/minutes
// divide 2 days evenly and align to 00:00:00).
inline constexpr int64_t kDefaultBucketOriginUsecs =
    2LL * rocksql::kUsecsPerDay;

// Classifies a validated positive bucket stride interval.
struct BucketStride {
  // True iff `months > 0 && days == 0 && usecs == 0`.
  bool is_calendar_months = false;

  // Positive month stride when `is_calendar_months == true`.
  int32_t months = 0;

  // Positive microsecond stride when `is_calendar_months == false`.
  int64_t fixed_usecs = 0;
};

// Returns the canonical default origin for `stride`:
//   - Calendar months: `2000-01-01 00:00:00` (`0` PG usecs) so `'1 month'`
//     aligns to the 1st of each month and `'3 months'` aligns to calendar
//     quarters.
//   - Fixed-width strides: `2000-01-03 00:00:00` (Monday) so `'1 week'` aligns
//     to Monday 00:00:00 (matching TimescaleDB).
[[nodiscard]] constexpr int64_t DefaultBucketOrigin(
    const BucketStride& stride) noexcept {
  return stride.is_calendar_months ? 0LL : kDefaultBucketOriginUsecs;
}

// Complete bucket grid specification shared across `LocateBucket`,
// `FloorBucket`, `BucketStartAtIndex`, `AdvanceBucket`, and `CeilToBucketGrid`.
// Keeping `origin_usecs`, `offset_usecs`, and optional `tz` together prevents
// drift on calendar-month + offset combinations (e.g. `'1 month'` + `'30 days'`)
// and day-31 origins.
struct BucketGridSpec {
  BucketStride stride;
  int64_t origin_usecs = kDefaultBucketOriginUsecs;
  int64_t offset_usecs = 0;

  // Non-null only for `TIMESTAMPTZ` bucketing with an explicit timezone.
  // When set, `origin_usecs` is interpreted in local wall-clock time of `tz`.
  const TimeZoneSpec* tz = nullptr;
};

// Result of locating a timestamp on a bucket grid.
struct BucketPosition {
  // Signed integer bucket index `k` relative to `grid.origin_usecs`.
  int64_t bucket_index = 0;

  // Exact start timestamp (PG microseconds; UTC if `grid.tz != nullptr`) of
  // bucket `bucket_index`.
  int64_t bucket_start = 0;
};

// Validates and classifies a positive bucket width interval.
// Rejects non-positive widths or mixed intervals (`months != 0` combined with
// `days != 0 || usecs != 0`) with `22023` (`INVALID_PARAMETER_VALUE`).
// When `allow_months == false` (PostgreSQL `date_bin`), rejects any interval
// containing months with `22023`.
// When `has_timezone == true`, matches TimescaleDB by rejecting sub-day fixed
// strides (`< 1 day`) with `22023` to avoid DST fall-back fold inversions.
[[nodiscard]] Result<BucketStride> ValidateBucketInterval(
    const PgInterval& width, bool allow_months, bool has_timezone = false);

// Validates a bucket offset interval (`months` MUST be 0) and converts
// `days * kUsecsPerDay + usecs` with checked arithmetic (`22023` / `22003`).
[[nodiscard]] Result<int64_t> ValidateBucketOffset(const PgInterval& offset);

// Locates `val` (PG microseconds) on `grid`, returning both its signed
// `bucket_index` and exact `bucket_start` (checked against int64 overflow).
[[nodiscard]] Result<BucketPosition> LocateBucket(int64_t val,
                                                  const BucketGridSpec& grid);

// Convenience wrapper returning only `LocateBucket(val, grid)->bucket_start`.
[[nodiscard]] Result<int64_t> FloorBucket(int64_t val,
                                          const BucketGridSpec& grid);

// Computes the exact start timestamp of bucket `bucket_index` directly from
// `grid.origin_usecs` (+ `grid.offset_usecs`, converted back to UTC when
// `grid.tz != nullptr`). Stepping `k -> k + 1` directly from `origin` avoids
// iterative Feb-28 clamping drift on calendar-month grids.
[[nodiscard]] Result<int64_t> BucketStartAtIndex(int64_t bucket_index,
                                                 const BucketGridSpec& grid);

// Locates `bucket_start` on `grid` and advances by `delta` buckets.
[[nodiscard]] Result<int64_t> AdvanceBucket(int64_t bucket_start,
                                            const BucketGridSpec& grid,
                                            int64_t delta = 1);

// Grid-ceil helper for monotonic optimizer pushdown:
// returns `val` if `FloorBucket(val, grid) == val`, else the start of the
// immediately following bucket (`bucket_index + 1`).
[[nodiscard]] Result<int64_t> CeilToBucketGrid(int64_t val,
                                               const BucketGridSpec& grid);

// Pure integer-domain bucketing for `time_bucket(width INT8, val INT8[, offset])`:
// computes `floor((val - offset) / stride) * stride + offset` using Euclidean
// floor division (overflow-checked; rejects `stride <= 0` with `22023`).
[[nodiscard]] Result<int64_t> FloorIntBucket(int64_t val, int64_t stride,
                                             int64_t offset = 0);

// Pure integer-domain locate helper returning both bucket index and start.
[[nodiscard]] Result<BucketPosition> LocateIntBucket(int64_t val,
                                                     int64_t stride,
                                                     int64_t offset = 0);

// Computes the exact integer bucket start for integer-domain `bucket_index`.
[[nodiscard]] Result<int64_t> IntBucketStartAtIndex(int64_t bucket_index,
                                                    int64_t stride,
                                                    int64_t offset = 0);

}  // namespace rocksql::time_bucket_math
