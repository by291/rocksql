// =============================================================================
// common/types/time_bucket_math.cpp — Shared Time-Bucket & Grid Alignment Math
// =============================================================================

#include "common/types/time_bucket_math.hpp"

#include <limits>

#include "common/types/value.hpp"

namespace rocksql::time_bucket_math {
namespace {

constexpr int64_t kI64Min = std::numeric_limits<int64_t>::min();
constexpr int64_t kI64Max = std::numeric_limits<int64_t>::max();
constexpr int32_t kI32Min = std::numeric_limits<int32_t>::min();
constexpr int32_t kI32Max = std::numeric_limits<int32_t>::max();

// Euclidean floor division for signed 128-bit numerator and strictly positive
// 128-bit denominator (`den > 0`), satisfying `num == q * den + r` with
// `0 <= r < den`.
[[nodiscard]] Int128 FloorDiv128(Int128 num, Int128 den) noexcept {
  Int128 q = num / den;
  const Int128 r = num % den;
  if (r < 0) {
    --q;
  }
  return q;
}

// Converts a 128-bit intermediate into `int64_t`, returning `22003` on range
// overflow.
[[nodiscard]] Result<int64_t> CheckedI128ToI64(Int128 v, const char* err_msg) {
  if (v < static_cast<Int128>(kI64Min) || v > static_cast<Int128>(kI64Max)) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE, err_msg);
  }
  return static_cast<int64_t>(v);
}

// Computes the un-offset calendar anchor `origin + (k * stride_months) months`
// using PostgreSQL's `AddIntervalToTimestamp` clamping semantics (e.g. Jan 31
// + 1 month -> Feb 28; Jan 31 + 2 months -> Mar 31).
[[nodiscard]] Result<int64_t> CalendarAnchorAt(int64_t origin_usecs,
                                               int32_t stride_months,
                                               int64_t k) {
  const Int128 total_months_128 =
      static_cast<Int128>(k) * static_cast<Int128>(stride_months);
  if (total_months_128 < static_cast<Int128>(kI32Min) ||
      total_months_128 > static_cast<Int128>(kI32Max)) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "timestamp out of range");
  }

  PgInterval delta_iv;
  delta_iv.months = static_cast<int32_t>(total_months_128);
  return datetime_utils::AddIntervalToTimestamp(origin_usecs, delta_iv);
}

// Locates a local/UTC wall-clock timestamp on `grid` (without timezone
// conversion). Handles both fixed-microsecond and calendar-month grids.
[[nodiscard]] Result<BucketPosition> LocateLocalBucket(
    int64_t local_val, const BucketGridSpec& grid) {
  if (!grid.stride.is_calendar_months) {
    if (grid.stride.fixed_usecs <= 0) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "bucket width must be greater than zero");
    }

    // Compute `k = floor((val - offset - origin) / stride)` in 128-bit space
    // so extreme negative/positive timestamps never trigger signed overflow UB.
    const Int128 diff = static_cast<Int128>(local_val) -
                        static_cast<Int128>(grid.offset_usecs) -
                        static_cast<Int128>(grid.origin_usecs);
    const Int128 k_128 =
        FloorDiv128(diff, static_cast<Int128>(grid.stride.fixed_usecs));

    auto k_res = CheckedI128ToI64(k_128, "timestamp out of range");
    if (!k_res.ok()) {
      return k_res.status();
    }

    const Int128 start_128 =
        static_cast<Int128>(grid.origin_usecs) +
        k_128 * static_cast<Int128>(grid.stride.fixed_usecs) +
        static_cast<Int128>(grid.offset_usecs);
    auto start_res = CheckedI128ToI64(start_128, "timestamp out of range");
    if (!start_res.ok()) {
      return start_res.status();
    }

    return BucketPosition{
        .bucket_index = k_res.value(),
        .bucket_start = start_res.value(),
    };
  }

  // Calendar-month stride: preserve `origin`'s day-of-month & time-of-day and
  // handle arbitrary `offset_usecs` by locating `unoffset = val - offset` on
  // the un-offset anchor sequence `anchor(k) = origin + k * stride.months`.
  if (grid.stride.months <= 0) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "bucket width must be greater than zero");
  }

  auto unoffset_res = CheckedI128ToI64(
      static_cast<Int128>(local_val) - static_cast<Int128>(grid.offset_usecs),
      "timestamp out of range");
  if (!unoffset_res.ok()) {
    return unoffset_res.status();
  }
  const int64_t unoffset = unoffset_res.value();

  // Compute initial month-index estimate via civil (year, month) difference.
  const auto [val_days, val_tod] = datetime_utils::FloorDivTimestamp(unoffset);
  const auto [orig_days, orig_tod] =
      datetime_utils::FloorDivTimestamp(grid.origin_usecs);
  (void)val_tod;
  (void)orig_tod;

  int64_t val_y = 0;
  unsigned val_m = 0;
  unsigned val_d = 0;
  datetime_utils::CivilFromPgDays(val_days, &val_y, &val_m, &val_d);

  int64_t orig_y = 0;
  unsigned orig_m = 0;
  unsigned orig_d = 0;
  datetime_utils::CivilFromPgDays(orig_days, &orig_y, &orig_m, &orig_d);

  const Int128 delta_months =
      (static_cast<Int128>(val_y) - static_cast<Int128>(orig_y)) * 12 +
      (static_cast<Int128>(val_m) - static_cast<Int128>(orig_m));
  auto k_res = CheckedI128ToI64(
      FloorDiv128(delta_months, static_cast<Int128>(grid.stride.months)),
      "timestamp out of range");
  if (!k_res.ok()) {
    return k_res.status();
  }
  int64_t k = k_res.value();

  auto anchor_res = CalendarAnchorAt(grid.origin_usecs, grid.stride.months, k);
  if (!anchor_res.ok()) {
    return anchor_res.status();
  }
  int64_t anchor = anchor_res.value();

  // Refine at most ±1 bucket for day-of-month / time-of-day boundary alignment
  // (e.g. `origin = Jan 15` and `unoffset = Jan 10` -> step back to `k - 1`).
  while (anchor > unoffset) {
    if (k == kI64Min) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "timestamp out of range");
    }
    --k;
    auto prev_res = CalendarAnchorAt(grid.origin_usecs, grid.stride.months, k);
    if (!prev_res.ok()) {
      return prev_res.status();
    }
    anchor = prev_res.value();
  }

  while (k < kI64Max) {
    auto next_res =
        CalendarAnchorAt(grid.origin_usecs, grid.stride.months, k + 1);
    if (!next_res.ok()) {
      // Next bucket exceeds int64 timestamp range, so `unoffset` strictly
      // belongs to bucket `k`.
      break;
    }
    if (next_res.value() <= unoffset) {
      ++k;
      anchor = next_res.value();
    } else {
      break;
    }
  }

  auto start_res = CheckedI128ToI64(
      static_cast<Int128>(anchor) + static_cast<Int128>(grid.offset_usecs),
      "timestamp out of range");
  if (!start_res.ok()) {
    return start_res.status();
  }

  return BucketPosition{
      .bucket_index = k,
      .bucket_start = start_res.value(),
  };
}

}  // namespace

Result<BucketStride> ValidateBucketInterval(const PgInterval& width,
                                            bool allow_months,
                                            bool has_timezone) {
  if (width.months != 0) {
    if (!allow_months) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "timestamps cannot be binned into intervals containing months");
    }
    if (width.days != 0 || width.usecs != 0) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "bucket width cannot mix months with days or time components");
    }
    if (width.months <= 0) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "bucket width must be greater than zero");
    }

    return BucketStride{
        .is_calendar_months = true,
        .months = width.months,
        .fixed_usecs = 0,
    };
  }

  const Int128 total_usecs = static_cast<Int128>(width.days) *
                                 static_cast<Int128>(rocksql::kUsecsPerDay) +
                             static_cast<Int128>(width.usecs);
  if (total_usecs <= 0) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "bucket width must be greater than zero");
  }

  auto fixed_res = CheckedI128ToI64(total_usecs, "bucket width out of range");
  if (!fixed_res.ok()) {
    return fixed_res.status();
  }

  if (has_timezone && fixed_res.value() < rocksql::kUsecsPerDay) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "time_bucket with timezone requires a bucket width of at least 1 day");
  }

  return BucketStride{
      .is_calendar_months = false,
      .months = 0,
      .fixed_usecs = fixed_res.value(),
  };
}

Result<int64_t> ValidateBucketOffset(const PgInterval& offset) {
  if (offset.months != 0) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "bucket offset cannot contain months or years");
  }

  const Int128 total_usecs = static_cast<Int128>(offset.days) *
                                 static_cast<Int128>(rocksql::kUsecsPerDay) +
                             static_cast<Int128>(offset.usecs);
  return CheckedI128ToI64(total_usecs, "bucket offset out of range");
}

Result<BucketPosition> LocateBucket(int64_t val, const BucketGridSpec& grid) {
  if (grid.tz != nullptr) {
    const int64_t local_val = grid.tz->UtcToLocal(val).local_pg_usecs;
    auto local_pos = LocateLocalBucket(local_val, grid);
    if (!local_pos.ok()) {
      return local_pos.status();
    }

    return BucketPosition{
        .bucket_index = local_pos.value().bucket_index,
        .bucket_start = grid.tz->LocalToUtc(local_pos.value().bucket_start),
    };
  }

  return LocateLocalBucket(val, grid);
}

Result<int64_t> FloorBucket(int64_t val, const BucketGridSpec& grid) {
  auto pos = LocateBucket(val, grid);
  if (!pos.ok()) {
    return pos.status();
  }
  return pos.value().bucket_start;
}

Result<int64_t> BucketStartAtIndex(int64_t bucket_index,
                                   const BucketGridSpec& grid) {
  int64_t local_start = 0;

  if (grid.stride.is_calendar_months) {
    if (grid.stride.months <= 0) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "bucket width must be greater than zero");
    }

    auto anchor_res =
        CalendarAnchorAt(grid.origin_usecs, grid.stride.months, bucket_index);
    if (!anchor_res.ok()) {
      return anchor_res.status();
    }

    auto start_res =
        CheckedI128ToI64(static_cast<Int128>(anchor_res.value()) +
                             static_cast<Int128>(grid.offset_usecs),
                         "timestamp out of range");
    if (!start_res.ok()) {
      return start_res.status();
    }
    local_start = start_res.value();
  } else {
    if (grid.stride.fixed_usecs <= 0) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "bucket width must be greater than zero");
    }

    const Int128 start_128 = static_cast<Int128>(grid.origin_usecs) +
                             static_cast<Int128>(bucket_index) *
                                 static_cast<Int128>(grid.stride.fixed_usecs) +
                             static_cast<Int128>(grid.offset_usecs);
    auto start_res = CheckedI128ToI64(start_128, "timestamp out of range");
    if (!start_res.ok()) {
      return start_res.status();
    }
    local_start = start_res.value();
  }

  if (grid.tz != nullptr) {
    return grid.tz->LocalToUtc(local_start);
  }
  return local_start;
}

Result<int64_t> AdvanceBucket(int64_t bucket_start, const BucketGridSpec& grid,
                              int64_t delta) {
  auto pos = LocateBucket(bucket_start, grid);
  if (!pos.ok()) {
    return pos.status();
  }

  auto next_idx =
      CheckedI128ToI64(static_cast<Int128>(pos.value().bucket_index) +
                           static_cast<Int128>(delta),
                       "timestamp out of range");
  if (!next_idx.ok()) {
    return next_idx.status();
  }

  return BucketStartAtIndex(next_idx.value(), grid);
}

Result<int64_t> CeilToBucketGrid(int64_t val, const BucketGridSpec& grid) {
  auto pos = LocateBucket(val, grid);
  if (!pos.ok()) {
    return pos.status();
  }
  if (pos.value().bucket_start == val) {
    return val;
  }

  auto next_idx =
      CheckedI128ToI64(static_cast<Int128>(pos.value().bucket_index) + 1,
                       "timestamp out of range");
  if (!next_idx.ok()) {
    return next_idx.status();
  }

  return BucketStartAtIndex(next_idx.value(), grid);
}

Result<BucketPosition> LocateIntBucket(int64_t val, int64_t stride,
                                       int64_t offset) {
  if (stride <= 0) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "bucket width must be greater than zero");
  }

  const Int128 diff = static_cast<Int128>(val) - static_cast<Int128>(offset);
  const Int128 k_128 = FloorDiv128(diff, static_cast<Int128>(stride));
  auto k_res = CheckedI128ToI64(k_128, "bigint out of range");
  if (!k_res.ok()) {
    return k_res.status();
  }

  const Int128 start_128 =
      k_128 * static_cast<Int128>(stride) + static_cast<Int128>(offset);
  auto start_res = CheckedI128ToI64(start_128, "bigint out of range");
  if (!start_res.ok()) {
    return start_res.status();
  }

  return BucketPosition{
      .bucket_index = k_res.value(),
      .bucket_start = start_res.value(),
  };
}

Result<int64_t> FloorIntBucket(int64_t val, int64_t stride, int64_t offset) {
  auto pos = LocateIntBucket(val, stride, offset);
  if (!pos.ok()) {
    return pos.status();
  }
  return pos.value().bucket_start;
}

Result<int64_t> IntBucketStartAtIndex(int64_t bucket_index, int64_t stride,
                                      int64_t offset) {
  if (stride <= 0) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "bucket width must be greater than zero");
  }

  const Int128 start_128 =
      static_cast<Int128>(bucket_index) * static_cast<Int128>(stride) +
      static_cast<Int128>(offset);
  return CheckedI128ToI64(start_128, "bigint out of range");
}

}  // namespace rocksql::time_bucket_math
