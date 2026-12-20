#pragma once

// =============================================================================
// catalog/partition_directory.hpp — Derived Partition Routing & Bound Algebra
// =============================================================================
//
// Pure, immutable, snapshot-derived partition routing and bound-validation
// directory built once per partitioned parent table inside
// `CatalogSnapshot::RebuildDerivedIndexes()`.
//
// Guarantees:
//   - `RANGE`:  strict multi-column lexicographical ordering over canonical
//               `KeyCodec::EncodeValueAsc` bytes (`MINVALUE < VALUE < MAXVALUE`),
//               O(log P) binary-search routing, and exact `[L1, U1) ∩ [L2, U2)`
//               overlap detection.
//   - `LIST`:   O(1) flat `ankerl::unordered_dense::map` routing + explicit
//               `NULL` bucket + overlap detection.
//   - `HASH`:   platform- and version-stable `XXH3_64bits_withSeed` hash over
//               length-prefixed canonical encoded keys (fixed seed
//               `0x5253514C50415254ULL` `"RSQLPART"`), exact PostgreSQL
//               `std::gcd(m1, m2)` remainder overlap validation, and O(1)/O(P)
//               routing.
//   - `DEFAULT`: at most one default partition per `RANGE`/`LIST` parent
//               (forbidden for `HASH`).
//
// Dependency Invariant:
//   Depends strictly on `common/`, `storage/key_codec.hpp`, and
//   `catalog/catalog_types.hpp` (zero Protobuf, RocksDB, or upper layers).
// =============================================================================

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "catalog/catalog_types.hpp"
#include "common/base/index_enums.hpp"
#include "common/base/status.hpp"

namespace rocksql {

// Fixed seed (`"RSQLPART"` ASCII) guaranteeing deterministic cross-platform,
// cross-version `HASH` partition assignment across restarts and upgrades.
inline constexpr uint64_t kPartitionHashSeed = 0x5253514C50415254ULL;

// Returns true iff `type` is an orderable/hashable scalar type eligible for
// declarative partition key columns (`RANGE`, `LIST`, or `HASH`).
[[nodiscard]] bool IsPartitionKeyTypeEligible(
    const LogicalType& type) noexcept;

// Computes the canonical 64-bit hash used by `PARTITION BY HASH (...)`.
// Each element in `encoded_asc_keys` MUST be produced by
// `KeyCodec::EncodeValueAsc` (including `0x01` for SQL `NULL`).
[[nodiscard]] uint64_t PartitionHashKey(
    std::span<const std::string_view> encoded_asc_keys) noexcept;

// Compares two single-column `PartitionBoundDatum` endpoints (`-1`, `0`, `+1`)
// under PostgreSQL `RANGE` order: `MINVALUE < VALUE(memcmp asc) < MAXVALUE`.
[[nodiscard]] int ComparePartitionBoundDatum(
    const PartitionBoundDatum& a, const PartitionBoundDatum& b) noexcept;

// Lexicographically compares two equal-arity `RANGE` bound tuples (`-1`, `0`,
// `+1`).
[[nodiscard]] int CompareRangeBoundTuples(
    std::span<const PartitionBoundDatum> a,
    std::span<const PartitionBoundDatum> b) noexcept;

// Compares a concrete non-NULL row key tuple (`encoded_asc_keys`) against a
// `RANGE` bound endpoint tuple (`-1`, `0`, `+1`).
[[nodiscard]] int CompareRowKeyToRangeBound(
    std::span<const std::string_view> encoded_asc_keys,
    std::span<const PartitionBoundDatum> bound) noexcept;

// Returns true iff a single row (represented by per-partition-key optional
// `KeyCodec::EncodeValueAsc` payloads; `std::nullopt` = SQL `NULL`) satisfies
// `bound` under `strategy`.
//
// Note: for a `DEFAULT` partition, callers must verify no non-default sibling
// matches the row first; calling this helper with `bound.is_default == true`
// returns `true` unconditionally.
[[nodiscard]] bool RowMatchesPartitionBound(
    PartitionStrategy strategy, const PartitionBoundSpec& bound,
    std::span<const std::optional<std::string_view>> encoded_asc_keys) noexcept;

// Immutable per-parent routing & bound-validation directory cached inside
// `CatalogSnapshot`.
class PartitionDirectory {
 public:
  struct RangeEntry {
    uint32_t table_id = 0;
    std::vector<PartitionBoundDatum> lower;
    std::vector<PartitionBoundDatum> upper;
  };

  struct HashEntry {
    uint32_t table_id = 0;
    uint32_t modulus = 0;
    uint32_t remainder = 0;
  };

  PartitionDirectory() = default;

  // Builds a validated `PartitionDirectory` for `parent` from all attached
  // `children`, enforcing non-overlapping sibling bounds and single-default
  // uniqueness.
  [[nodiscard]] static Result<PartitionDirectory> Build(
      const TableCatalogEntry& parent,
      std::span<const TableCatalogEntry* const> children);

  // Validates that a candidate child bound `bound` is structurally well-formed
  // for this parent's `strategy_` and `key_arity_`, and does not overlap any
  // currently attached sibling partition (or duplicate `DEFAULT`).
  [[nodiscard]] Status ValidateNewBound(
      const PartitionBoundSpec& bound) const;

  // Routes a single row (whose partition key columns are encoded via
  // `KeyCodec::EncodeValueAsc`, with `std::nullopt` denoting SQL `NULL`) to its
  // matching child `table_id`, or `0` if no partition (and no `DEFAULT`)
  // matches.
  [[nodiscard]] uint32_t RouteRow(
      std::span<const std::optional<std::string_view>> encoded_asc_keys)
      const noexcept;

  // Returns true iff a row satisfies a specific child partition's bound within
  // this parent (for a `DEFAULT` partition, returns true iff NO non-default
  // sibling partition matches the row!).
  [[nodiscard]] bool RowMatchesChild(
      uint32_t child_table_id,
      std::span<const std::optional<std::string_view>> encoded_asc_keys)
      const noexcept;

  [[nodiscard]] PartitionStrategy strategy() const noexcept {
    return strategy_;
  }

  [[nodiscard]] size_t key_arity() const noexcept { return key_arity_; }

  [[nodiscard]] uint32_t default_partition_id() const noexcept {
    return default_partition_id_;
  }

  [[nodiscard]] uint32_t null_list_partition_id() const noexcept {
    return null_list_partition_id_;
  }

  [[nodiscard]] const std::vector<RangeEntry>& range_entries() const noexcept {
    return range_entries_;
  }

  [[nodiscard]] const std::vector<HashEntry>& hash_entries() const noexcept {
    return hash_entries_;
  }

  [[nodiscard]] size_t PartitionCount() const noexcept {
    return all_child_ids_.size();
  }

  [[nodiscard]] const std::vector<uint32_t>& all_child_ids() const noexcept {
    return all_child_ids_;
  }

  // O(1) lookup for a non-NULL canonical `KeyCodec::EncodeValueAsc`-encoded
  // `LIST` key; returns the matching non-default child `table_id` or `0` if
  // absent.
  [[nodiscard]] uint32_t LookupListKey(
      std::string_view encoded_asc_key) const noexcept {
    if (const auto it = list_value_map_.find(encoded_asc_key);
        it != list_value_map_.end()) {
      return it->second;
    }
    return 0;
  }

 private:
  struct TransparentStringHash {
    using is_transparent = void;
    using is_avalanching = void;

    [[nodiscard]] uint64_t operator()(std::string_view s) const noexcept {
      return ankerl::unordered_dense::hash<std::string_view>{}(s);
    }
  };

  struct TransparentStringEqual {
    using is_transparent = void;

    [[nodiscard]] bool operator()(std::string_view a,
                                  std::string_view b) const noexcept {
      return a == b;
    }
  };

  PartitionStrategy strategy_ = PartitionStrategy::NONE;
  size_t key_arity_ = 0;
  uint32_t default_partition_id_ = 0;
  uint32_t null_list_partition_id_ = 0;

  // Sorted ascending by `lower` for O(log P) binary search.
  std::vector<RangeEntry> range_entries_;

  // Flat O(1) lookup from canonical `KeyCodec::EncodeValueAsc` bytes to child
  // `table_id` for `LIST` partitions.
  ankerl::unordered_dense::map<std::string, uint32_t, TransparentStringHash,
                               TransparentStringEqual>
      list_value_map_;

  // Registered `HASH` partition `(modulus, remainder)` descriptors.
  std::vector<HashEntry> hash_entries_;

  // All attached child `table_id`s in deterministic canonical order.
  std::vector<uint32_t> all_child_ids_;
};

}  // namespace rocksql
