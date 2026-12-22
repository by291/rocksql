#pragma once

// =============================================================================
// catalog/catalog_partition_types.hpp — Partition, Columnar & Storage Types
// =============================================================================
//
// Zero-cycle leaf header defining native PAX columnar replica specs,
// declarative partitioning metadata, automated partition lifecycle policies,
// PAX segment ledger records, and MVCC storage-generation entries.
//
// Included by `catalog/catalog_types.hpp` for backward compatibility; focused
// callers may include this header directly.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "common/base/index_enums.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"

namespace rocksql {

// Lifecycle state of an optional per-table native PAX columnar replica.
enum class ColumnarReplicaState : uint8_t {
  BACKFILLING = 0,
  READY = 1,
  DROPPING = 2,
};

// Outer block compression mode for native PAX columnar segments.
enum class ColumnarCompression : uint8_t {
  ZSTD = 0,
  LZ4 = 1,
  NONE = 2,
};

// Static columnar storage configuration persisted on
// `TableCatalogEntry::columnar_options` iff `columnar_mode != NONE` (including
// logical partitioned parents as their child template, concrete `REPLICA`
// tables, `TIERED` hot/cold partitions, and `APPEND_ONLY` tables).
struct ColumnarStorageOptions {
  uint32_t row_group_target_rows = 65536;
  ColumnarCompression compression = ColumnarCompression::ZSTD;

  // Optional clustering sort key (`columnar_order_by`) expressed as persistent
  // `ColumnDef::col_id`s with parallel `DESC` flags.
  std::vector<uint32_t> order_by_col_ids;
  std::vector<bool> order_by_desc;

  // For `TIERED` tables: when true, `HOT` partitions also maintain a live
  // asynchronous PAX replica alongside RocksDB `cf_data`. Always false for
  // non-`TIERED` modes.
  bool hot_replica = false;

  bool operator==(const ColumnarStorageOptions&) const = default;
};

// Live asynchronous PAX replica runtime handle attached ONLY to concrete
// non-partitioned tables hosting an active async replica (`columnar_mode ==
// REPLICA`, or `columnar_mode == TIERED && storage_tier == HOT &&
// columnar_options->hot_replica`). Persisted entries always enforce
// `replica_id != 0`.
struct ColumnarReplicaRuntime {
  uint64_t replica_id = 0;
  ColumnarReplicaState state = ColumnarReplicaState::BACKFILLING;

  bool operator==(const ColumnarReplicaRuntime&) const = default;
};

// Maximum number of columns permitted in a `columnar_order_by` clustering key.
inline constexpr size_t kMaxColumnarOrderByColumns = 32;

// Returns true iff `id` is a 1D MemComparable scalar type supported by PAX
// clustering sort keys (`columnar_order_by`) and 1D ZoneMap segment bounds.
// Rejects spatial, vector, semi-structured, and composite types (`GEOMETRY`,
// `VECTOR`, `JSONB`, `JSONPATH`, `ARRAY`, `STRUCT`).
[[nodiscard]] constexpr bool IsColumnarOrderByType(TypeId id) noexcept {
  switch (id) {
    case TypeId::BOOLEAN:
    case TypeId::INT4:
    case TypeId::INT8:
    case TypeId::FLOAT8:
    case TypeId::NUMERIC:
    case TypeId::DATE:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
    case TypeId::INTERVAL:
    case TypeId::UUID:
    case TypeId::TEXT:
    case TypeId::BYTEA:
      return true;
    default:
      return false;
  }
}

[[nodiscard]] inline bool IsColumnarOrderByType(
    const LogicalType& type) noexcept {
  return IsColumnarOrderByType(type.id);
}

// One endpoint datum inside a `RANGE` or `LIST` partition bound.
// Stores canonical ascending MemComparable bytes (`KeyCodec::EncodeValueAsc`)
// for fast O(log P)/O(1) comparison alongside the optional typed `Value` used
// for `pg_catalog` rendering and Stage 1C interval arithmetic.
struct PartitionBoundDatum {
  PartitionBoundKind kind = PartitionBoundKind::VALUE;
  std::string encoded_asc_key;
  std::optional<Value> typed_value;

  [[nodiscard]] bool operator==(const PartitionBoundDatum& o) const {
    if (kind != o.kind || encoded_asc_key != o.encoded_asc_key) {
      return false;
    }
    if (typed_value.has_value() != o.typed_value.has_value()) {
      return false;
    }
    if (!typed_value.has_value()) {
      return true;
    }
    return typed_value->Type() == o.typed_value->Type() &&
           *typed_value == *o.typed_value;
  }
};

// Partitioning strategy and persistent partition key `col_id` list persisted on
// a partitioned parent table (`TableCatalogEntry::is_partitioned == true`).
struct PartitionSpec {
  PartitionStrategy strategy = PartitionStrategy::NONE;
  std::vector<uint32_t> key_col_ids;

  bool operator==(const PartitionSpec&) const = default;
};

// Complete persistent bound specification for one child partition
// (`TableCatalogEntry::parent_table_id != 0`).
struct PartitionBoundSpec {
  bool is_default = false;

  // `RANGE`: inclusive lower bounds and exclusive upper bounds (same arity as
  // parent's `partition_spec.key_col_ids`).
  std::vector<PartitionBoundDatum> range_lower;
  std::vector<PartitionBoundDatum> range_upper;

  // `LIST`: distinct non-NULL values sorted ascending by `encoded_asc_key`,
  // plus explicit `NULL` membership flag.
  std::vector<PartitionBoundDatum> list_values;
  bool list_has_null = false;

  // `HASH`: `modulus > 0` and `0 <= remainder < modulus`.
  uint32_t hash_modulus = 0;
  uint32_t hash_remainder = 0;

  bool operator==(const PartitionBoundSpec&) const = default;
};

// Time-interval or integer-step configuration value used by automatic `RANGE`
// partitioning (`partition_interval`), TTL drop (`retention`), and hot-to-cold
// tiering (`columnar_tier_after`).
struct PartitionIntervalValue {
  bool is_set = false;
  bool is_time_interval = false;
  PgInterval time_interval{};
  int64_t int64_step = 0;

  bool operator==(const PartitionIntervalValue&) const = default;
};

// Declarative automated partition lifecycle policy persisted on a partitioned
// parent table (populated in Stage 1C / 2B; proto wire format locked in 1A).
struct PartitionLifecyclePolicy {
  PartitionIntervalValue partition_interval;
  PartitionIntervalValue retention;
  PartitionIntervalValue tier_after;
  uint32_t auto_create_lookahead = 2;

  bool operator==(const PartitionLifecyclePolicy&) const = default;
};

// Durable authoritative PAX segment ledger entry persisted in `cf_sys` under
// `pax_seg:<20-digit artifact_id>:<20-digit segment_id>` (Stage 2A).
//
// MVCC visibility for a snapshot at `read_ts`:
//   `created_commit_ts <= read_ts &&
//    (retired_commit_ts == 0 || retired_commit_ts > read_ts)`.
struct PaxLedgerEntry {
  uint64_t artifact_id = 0;
  uint64_t segment_id = 0;
  uint32_t table_id = 0;
  uint32_t storage_id = 0;
  std::string pax_filename;
  uint64_t row_count = 0;
  uint64_t file_size_bytes = 0;
  uint64_t created_commit_ts = 0;
  uint64_t retired_commit_ts = 0;
  bool is_sorted = false;
  bool uses_ledger_commit_ts = false;
  uint32_t order_by_col_id = 0;
  std::string min_order_key;
  std::string max_order_key;
  uint32_t schema_version = 1;

  bool operator==(const PaxLedgerEntry&) const = default;
};

// Persisted physical storage generation superseded by an O(1) `TRUNCATE TABLE`
// `storage_id` swap. Older MVCC snapshots with `read_ts < replaced_commit_ts`
// continue reading `storage_id` while `DeferredDropQueue` defers physical
// reclamation until all older snapshots complete.
struct StorageGenerationEntry {
  uint32_t storage_id =
      0;  // Physical prefix active before `replaced_commit_ts`
  uint64_t replaced_commit_ts =
      0;  // Commit timestamp of the replacing TRUNCATE
  bool pending_commit_ts_stamp =
      false;  // Stamped to `effective_commit_ts` at COMMIT

  bool operator==(const StorageGenerationEntry&) const = default;
};

}  // namespace rocksql
