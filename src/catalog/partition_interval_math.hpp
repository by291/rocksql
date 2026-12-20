#pragma once

// =============================================================================
// catalog/partition_interval_math.hpp — Canonical RANGE Bucket Math & Naming
// =============================================================================
//
// Pure, deterministic bucket-alignment, retention-cutoff, and auto-partition
// naming helpers strictly inside `rocksql_storage` (zero upward dependencies).
//
// Key Invariants:
//   1. `TIMESTAMPTZ` buckets are always aligned in UTC regardless of session
//      `TimeZone` GUC, preventing DST/timezone drift and overlapping partition
//      bounds across concurrent clients.
//   2. Temporal `partition_interval` accepts either pure fixed durations
//      (`months == 0`) or pure calendar months/years (`months > 0 && days == 0
//      && usecs == 0`), rejecting ambiguous mixed intervals with `22023`.
//   3. All fixed-step alignments (`INT4`, `INT8`, fixed `DATE`/`TIMESTAMP`)
//      compute Euclidean floor division in 128-bit `Int128` arithmetic and
//      validate narrowing bounds (`22003 NUMERIC_OUT_OF_RANGE` on overflow).
//   4. Every generated partition table name is strictly capped at PostgreSQL's
//      63-byte `NAMEDATALEN - 1` limit using only identifier-safe `[a-z0-9_]`
//      characters in its canonical tag suffix.
// =============================================================================

#include <cstdint>
#include <string>
#include <string_view>

#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"

namespace rocksql {

// Fully resolved, encoded `RANGE` partition bucket `[lower_val, upper_val)`
// ready for `PartitionDirectory` checks and `CreateTableRequest` construction.
struct ComputedPartitionBucket {
  Value lower_val;                // Inclusive lower bound (typed to `key_type`)
  Value upper_val;                // Exclusive upper bound (typed to `key_type`)
  PartitionBoundSpec bound_spec;  // Pre-encoded `KeyCodec::EncodeValueAsc` bounds
  std::string canonical_tag;      // Valid `[a-z0-9_]` identifier-safe suffix
};

// Parses and validates a `partition_interval` storage option against the parent
// table's single-column `RANGE` partition key type (`DATE`, `TIMESTAMP`,
// `TIMESTAMPTZ`, `INT4`, or `INT8`). Returns `22023` on invalid syntax,
// unsupported key type, non-positive values, mixed calendar+fixed intervals,
// sub-day `DATE` intervals, or `INT4` steps exceeding `INT32_MAX`.
[[nodiscard]] Result<PartitionIntervalValue> ParsePartitionIntervalOption(
    std::string_view raw, LogicalType key_type);

// Parses and validates a temporal lifecycle policy interval option (such as
// `retention` or future `columnar_tier_after`) against a temporal `RANGE`
// partition key type (`DATE`, `TIMESTAMP`, or `TIMESTAMPTZ`). Rejects
// non-temporal keys, non-positive durations, and sub-day `DATE` intervals with
// `22023`.
[[nodiscard]] Result<PartitionIntervalValue> ParseTemporalPolicyIntervalOption(
    std::string_view raw, LogicalType key_type, std::string_view option_name);

// Formats a `PartitionIntervalValue` back into canonical text for
// `pg_class.reloptions` and audit log rendering.
[[nodiscard]] std::string FormatPartitionIntervalValue(
    const PartitionIntervalValue& iv);

// Computes the canonical half-open bucket `[lower, upper)` containing `key_val`
// under `interval`, together with its encoded `PartitionBoundSpec` and
// identifier-safe `canonical_tag`. Returns `22023` for NULL/type mismatch or
// `22003` on arithmetic overflow.
[[nodiscard]] Result<ComputedPartitionBucket> ComputePartitionBucket(
    const Value& key_val, LogicalType key_type,
    const PartitionIntervalValue& interval);

// Computes the `bucket_offset`-th temporal bucket starting from
// `now_pg_usecs_utc` (`0` = current bucket, `1` = next bucket, etc.) for
// background lookahead pre-creation.
[[nodiscard]] Result<ComputedPartitionBucket> ComputeLookaheadBucket(
    int64_t now_pg_usecs_utc, LogicalType key_type,
    const PartitionIntervalValue& interval, uint32_t bucket_offset);

// Evaluates whether a `RANGE` partition bound is fully expired under
// `retention` at `now_pg_usecs_utc`, i.e., `range_upper <= now - retention`.
// Returns `false` unconditionally for `DEFAULT` partitions and unbounded
// `MAXVALUE` upper endpoints.
[[nodiscard]] Result<bool> IsPartitionExpiredByRetention(
    const PartitionBoundSpec& bound, LogicalType key_type,
    const PartitionIntervalValue& retention, int64_t now_pg_usecs_utc);

// Builds a deterministic PostgreSQL-legal (`<= 63` bytes) auto-partition table
// name `<parent_name>__p_<canonical_tag>[_<collision_suffix>]`. When the full
// name would exceed 63 bytes, truncates the `parent_name` prefix and embeds an
// 8-hex-character `XXH3_64bits(parent_name)` digest to prevent cross-parent
// naming collisions.
[[nodiscard]] std::string BuildAutoPartitionTableName(
    std::string_view parent_name, std::string_view canonical_tag,
    uint32_t collision_suffix = 0);

}  // namespace rocksql
