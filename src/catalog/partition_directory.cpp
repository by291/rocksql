// =============================================================================
// catalog/partition_directory.cpp — Derived Partition Routing & Bound Algebra
// =============================================================================
//
// Implements deterministic partition key hashing (`XXH3_64bits_withSeed`),
// `RANGE` / `LIST` / `HASH` / `DEFAULT` bound validation and overlap checking,
// and snapshot-cached row routing (`PartitionDirectory`).
// =============================================================================

#include "catalog/partition_directory.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <xxhash.h>

#include "common/base/binary_codec.hpp"
#include "storage/key_codec.hpp"

namespace rocksql {
namespace {

// Canonical single-byte MemComparable NULL marker matching `KeyCodec`.
constexpr char kNullAscMarker = '\x01';

// Encodes a row's optional key slices into a contiguous stack/heap view for
// `PartitionHashKey`, translating `std::nullopt` to the 1-byte NULL marker.
uint64_t HashOptionalRowKeys(
    std::span<const std::optional<std::string_view>> encoded_asc_keys)
    noexcept {
  static constexpr std::string_view kNullKey(&kNullAscMarker, 1);

  if (encoded_asc_keys.size() <= 8) {
    std::array<std::string_view, 8> views;
    for (size_t i = 0; i < encoded_asc_keys.size(); ++i) {
      views[i] = encoded_asc_keys[i].has_value() ? *encoded_asc_keys[i]
                                                 : kNullKey;
    }
    return PartitionHashKey(
        std::span<const std::string_view>(views.data(),
                                          encoded_asc_keys.size()));
  }

  std::vector<std::string_view> views;
  views.reserve(encoded_asc_keys.size());
  for (const auto& opt : encoded_asc_keys) {
    views.push_back(opt.has_value() ? *opt : kNullKey);
  }
  return PartitionHashKey(views);
}

// Validates structural well-formedness of a single `PartitionBoundSpec` against
// `(strategy, key_arity)` without consulting existing siblings.
Status ValidateBoundStructure(PartitionStrategy strategy, size_t key_arity,
                              const PartitionBoundSpec& bound) {
  if (strategy == PartitionStrategy::NONE || key_arity == 0) {
    return Status::Error(SqlState::INVALID_OBJECT_DEFINITION,
                         "parent table is not partitioned");
  }

  if (bound.is_default) {
    if (strategy == PartitionStrategy::HASH) {
      return Status::Error(
          SqlState::INVALID_OBJECT_DEFINITION,
          "a hash-partitioned table may not have a default partition");
    }
    return Status::Ok();
  }

  switch (strategy) {
    case PartitionStrategy::RANGE: {
      if (bound.range_lower.size() != key_arity ||
          bound.range_upper.size() != key_arity) {
        return Status::Error(
            SqlState::INVALID_OBJECT_DEFINITION,
            "RANGE partition bound arity does not match partition key");
      }

      // Verify every VALUE datum carries non-empty canonical bytes.
      for (size_t i = 0; i < key_arity; ++i) {
        if (bound.range_lower[i].kind == PartitionBoundKind::VALUE &&
            bound.range_lower[i].encoded_asc_key.empty()) {
          return Status::Error(SqlState::INVALID_OBJECT_DEFINITION,
                               "empty encoded lower bound in RANGE partition");
        }
        if (bound.range_upper[i].kind == PartitionBoundKind::VALUE &&
            bound.range_upper[i].encoded_asc_key.empty()) {
          return Status::Error(SqlState::INVALID_OBJECT_DEFINITION,
                               "empty encoded upper bound in RANGE partition");
        }
      }

      // PostgreSQL invariant: lower bound must be strictly less than upper.
      if (CompareRangeBoundTuples(bound.range_lower, bound.range_upper) >= 0) {
        return Status::Error(
            SqlState::INVALID_OBJECT_DEFINITION,
            "cannot create range partition with empty range "
            "(lower bound must be strictly less than upper bound)");
      }
      return Status::Ok();
    }

    case PartitionStrategy::LIST: {
      if (key_arity != 1) {
        return Status::Error(
            SqlState::INVALID_OBJECT_DEFINITION,
            "LIST partitioning supports only a single partition key column");
      }
      if (bound.list_values.empty() && !bound.list_has_null) {
        return Status::Error(
            SqlState::INVALID_OBJECT_DEFINITION,
            "LIST partition bound must specify at least one value");
      }

      // Reject non-VALUE endpoints and duplicate values within the same bound.
      ankerl::unordered_dense::set<std::string_view> seen;
      seen.reserve(bound.list_values.size());
      for (const PartitionBoundDatum& d : bound.list_values) {
        if (d.kind != PartitionBoundKind::VALUE || d.encoded_asc_key.empty()) {
          return Status::Error(
              SqlState::INVALID_OBJECT_DEFINITION,
              "LIST partition values must be concrete non-NULL literals");
        }
        if (!seen.insert(d.encoded_asc_key).second) {
          return Status::Error(
              SqlState::INVALID_OBJECT_DEFINITION,
              "duplicate value in LIST partition bound specification");
        }
      }
      return Status::Ok();
    }

    case PartitionStrategy::HASH: {
      if (bound.hash_modulus == 0) {
        return Status::Error(
            SqlState::INVALID_OBJECT_DEFINITION,
            "modulus for hash partition must be an integer value greater than "
            "zero");
      }
      if (bound.hash_remainder >= bound.hash_modulus) {
        return Status::Error(
            SqlState::INVALID_OBJECT_DEFINITION,
            "remainder for hash partition must be less than modulus");
      }
      return Status::Ok();
    }

    case PartitionStrategy::NONE:
      break;
  }

  return Status::Error(SqlState::INVALID_OBJECT_DEFINITION,
                       "unsupported partition strategy");
}

}  // namespace

// =============================================================================
// Public Pure Helpers
// =============================================================================

bool IsPartitionKeyTypeEligible(const LogicalType& type) noexcept {
  switch (type.id) {
    case TypeId::BOOLEAN:
    case TypeId::INT4:
    case TypeId::INT8:
    case TypeId::FLOAT8:
    case TypeId::TEXT:
    case TypeId::NUMERIC:
    case TypeId::DATE:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
    case TypeId::INTERVAL:
    case TypeId::UUID:
    case TypeId::BYTEA:
      return true;

    case TypeId::JSONB:
    case TypeId::JSONPATH:
    case TypeId::VECTOR:
    case TypeId::GEOMETRY:
    case TypeId::ARRAY:
    case TypeId::STRUCT:
    case TypeId::INVALID:
    case TypeId::SQL_NULL:
      return false;
  }

  return false;
}

uint64_t PartitionHashKey(
    std::span<const std::string_view> encoded_asc_keys) noexcept {
  // Length-prefix every column's canonical MemComparable byte sequence before
  // hashing with XXH3-64 (`kPartitionHashSeed`) so composite keys like
  // `("ab", "c")` and `("a", "bc")` never collide across column boundaries.
  size_t total_bytes = 0;
  for (std::string_view key : encoded_asc_keys) {
    total_bytes += 4 + key.size();
  }

  std::array<char, 256> stack_buf{};
  std::string heap_buf;
  char* dst = stack_buf.data();
  if (total_bytes > stack_buf.size()) {
    heap_buf.resize(total_bytes);
    dst = heap_buf.data();
  }

  size_t offset = 0;
  for (std::string_view key : encoded_asc_keys) {
    binary_codec::EncodeU32Le(static_cast<uint32_t>(key.size()), dst + offset);
    offset += 4;
    if (!key.empty()) {
      std::memcpy(dst + offset, key.data(), key.size());
      offset += key.size();
    }
  }

  return XXH3_64bits_withSeed(dst, total_bytes, kPartitionHashSeed);
}

int ComparePartitionBoundDatum(const PartitionBoundDatum& a,
                               const PartitionBoundDatum& b) noexcept {
  // Strict order: MINVALUE (-1) < VALUE (0) < MAXVALUE (+1).
  auto rank = [](PartitionBoundKind k) noexcept -> int {
    switch (k) {
      case PartitionBoundKind::MINVALUE:
        return -1;
      case PartitionBoundKind::VALUE:
        return 0;
      case PartitionBoundKind::MAXVALUE:
        return 1;
    }
    return 0;
  };

  const int ra = rank(a.kind);
  const int rb = rank(b.kind);
  if (ra != rb) {
    return (ra < rb) ? -1 : 1;
  }
  if (a.kind != PartitionBoundKind::VALUE) {
    return 0;
  }

  const int cmp = a.encoded_asc_key.compare(b.encoded_asc_key);
  return (cmp < 0) ? -1 : ((cmp > 0) ? 1 : 0);
}

int CompareRangeBoundTuples(std::span<const PartitionBoundDatum> a,
                            std::span<const PartitionBoundDatum> b) noexcept {
  const size_t n = std::min(a.size(), b.size());
  for (size_t i = 0; i < n; ++i) {
    const int cmp = ComparePartitionBoundDatum(a[i], b[i]);
    if (cmp != 0) {
      return cmp;
    }
  }
  if (a.size() != b.size()) {
    return (a.size() < b.size()) ? -1 : 1;
  }
  return 0;
}

int CompareRowKeyToRangeBound(
    std::span<const std::string_view> encoded_asc_keys,
    std::span<const PartitionBoundDatum> bound) noexcept {
  const size_t n = std::min(encoded_asc_keys.size(), bound.size());
  for (size_t i = 0; i < n; ++i) {
    if (bound[i].kind == PartitionBoundKind::MINVALUE) {
      return 1;  // Every finite value is strictly greater than MINVALUE.
    }
    if (bound[i].kind == PartitionBoundKind::MAXVALUE) {
      return -1;  // Every finite value is strictly less than MAXVALUE.
    }

    const int cmp = encoded_asc_keys[i].compare(bound[i].encoded_asc_key);
    if (cmp != 0) {
      return (cmp < 0) ? -1 : 1;
    }
  }

  return 0;
}

bool RowMatchesPartitionBound(
    PartitionStrategy strategy, const PartitionBoundSpec& bound,
    std::span<const std::optional<std::string_view>> encoded_asc_keys)
    noexcept {
  if (bound.is_default) {
    return true;
  }

  switch (strategy) {
    case PartitionStrategy::RANGE: {
      if (encoded_asc_keys.size() != bound.range_lower.size() ||
          encoded_asc_keys.size() != bound.range_upper.size()) {
        return false;
      }

      // Any NULL partition key column cannot match a non-default RANGE bound.
      std::array<std::string_view, 8> stack_keys;
      std::vector<std::string_view> heap_keys;
      std::string_view* key_ptr = stack_keys.data();
      if (encoded_asc_keys.size() > stack_keys.size()) {
        heap_keys.resize(encoded_asc_keys.size());
        key_ptr = heap_keys.data();
      }

      for (size_t i = 0; i < encoded_asc_keys.size(); ++i) {
        if (!encoded_asc_keys[i].has_value()) {
          return false;
        }
        key_ptr[i] = *encoded_asc_keys[i];
      }

      const std::span<const std::string_view> keys(key_ptr,
                                                   encoded_asc_keys.size());
      return CompareRowKeyToRangeBound(keys, bound.range_lower) >= 0 &&
             CompareRowKeyToRangeBound(keys, bound.range_upper) < 0;
    }

    case PartitionStrategy::LIST: {
      if (encoded_asc_keys.size() != 1) {
        return false;
      }
      if (!encoded_asc_keys[0].has_value()) {
        return bound.list_has_null;
      }

      const std::string_view key = *encoded_asc_keys[0];
      for (const PartitionBoundDatum& d : bound.list_values) {
        if (d.kind == PartitionBoundKind::VALUE && d.encoded_asc_key == key) {
          return true;
        }
      }
      return false;
    }

    case PartitionStrategy::HASH: {
      if (bound.hash_modulus == 0 || encoded_asc_keys.empty()) {
        return false;
      }
      const uint64_t h = HashOptionalRowKeys(encoded_asc_keys);
      return (h % static_cast<uint64_t>(bound.hash_modulus)) ==
             static_cast<uint64_t>(bound.hash_remainder);
    }

    case PartitionStrategy::NONE:
      return false;
  }

  return false;
}

// =============================================================================
// PartitionDirectory Build, Overlap Validation & Routing
// =============================================================================

Result<PartitionDirectory> PartitionDirectory::Build(
    const TableCatalogEntry& parent,
    std::span<const TableCatalogEntry* const> children) {
  if (!parent.is_partitioned || !parent.partition_spec.has_value()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PartitionDirectory::Build called on non-partitioned table");
  }

  const PartitionSpec& ps = *parent.partition_spec;
  if (ps.strategy == PartitionStrategy::NONE || ps.key_col_ids.empty()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PartitionDirectory::Build: parent has invalid partition_spec");
  }

  PartitionDirectory dir;
  dir.strategy_ = ps.strategy;
  dir.key_arity_ = ps.key_col_ids.size();

  // Sort child entries deterministically by `table_id` before incremental
  // validation so `all_child_ids_` and diagnostics are order-independent.
  std::vector<const TableCatalogEntry*> sorted_children(children.begin(),
                                                        children.end());
  std::sort(sorted_children.begin(), sorted_children.end(),
            [](const TableCatalogEntry* a, const TableCatalogEntry* b) {
              return a->table_id < b->table_id;
            });

  dir.all_child_ids_.reserve(sorted_children.size());

  for (const TableCatalogEntry* child : sorted_children) {
    if (child == nullptr || !child->partition_bound.has_value()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PartitionDirectory::Build: child partition missing partition_bound");
    }

    const PartitionBoundSpec& bound = *child->partition_bound;

    // For `RANGE`, validate bound structure per child and defer sorting +
    // adjacent overlap verification to a single O(P log P) pass after the loop
    // (avoiding O(P^2 log P) incremental re-sorts on large partition tables).
    if (!bound.is_default && dir.strategy_ == PartitionStrategy::RANGE) {
      if (Status st = ValidateBoundStructure(dir.strategy_, dir.key_arity_,
                                             bound);
          !st.ok()) {
        return st;
      }
      dir.all_child_ids_.push_back(child->table_id);
      RangeEntry re;
      re.table_id = child->table_id;
      re.lower = bound.range_lower;
      re.upper = bound.range_upper;
      dir.range_entries_.push_back(std::move(re));
      continue;
    }

    if (Status st = dir.ValidateNewBound(bound); !st.ok()) {
      return st;
    }

    dir.all_child_ids_.push_back(child->table_id);

    if (bound.is_default) {
      dir.default_partition_id_ = child->table_id;
      continue;
    }

    switch (dir.strategy_) {
      case PartitionStrategy::RANGE:
        break;

      case PartitionStrategy::LIST: {
        if (bound.list_has_null) {
          dir.null_list_partition_id_ = child->table_id;
        }
        for (const PartitionBoundDatum& d : bound.list_values) {
          dir.list_value_map_.emplace(d.encoded_asc_key, child->table_id);
        }
        break;
      }

      case PartitionStrategy::HASH: {
        dir.hash_entries_.push_back(HashEntry{
            .table_id = child->table_id,
            .modulus = bound.hash_modulus,
            .remainder = bound.hash_remainder,
        });
        break;
      }

      case PartitionStrategy::NONE:
        break;
    }
  }

  if (dir.strategy_ == PartitionStrategy::RANGE &&
      dir.range_entries_.size() > 1) {
    std::sort(dir.range_entries_.begin(), dir.range_entries_.end(),
              [](const RangeEntry& a, const RangeEntry& b) {
                return CompareRangeBoundTuples(a.lower, b.lower) < 0;
              });
    for (size_t i = 1; i < dir.range_entries_.size(); ++i) {
      if (CompareRangeBoundTuples(dir.range_entries_[i - 1].upper,
                                  dir.range_entries_[i].lower) > 0) {
        return Status::Error(
            SqlState::INVALID_OBJECT_DEFINITION,
            "partition bound would overlap another RANGE partition");
      }
    }
  }

  return dir;
}

Status PartitionDirectory::ValidateNewBound(
    const PartitionBoundSpec& bound) const {
  if (Status st = ValidateBoundStructure(strategy_, key_arity_, bound);
      !st.ok()) {
    return st;
  }

  if (bound.is_default) {
    if (default_partition_id_ != 0) {
      return Status::Error(
          SqlState::INVALID_OBJECT_DEFINITION,
          "partitioned table already has a default partition");
    }
    return Status::Ok();
  }

  switch (strategy_) {
    case PartitionStrategy::RANGE: {
      // Binary search for the first existing entry whose `lower >= bound.lower`.
      // Because existing ranges are pairwise disjoint and sorted by `lower`,
      // only the immediate predecessor (if any) and successor (if any) can
      // overlap `[bound.range_lower, bound.range_upper)`.
      auto it = std::lower_bound(
          range_entries_.begin(), range_entries_.end(), bound.range_lower,
          [](const RangeEntry& entry,
             const std::vector<PartitionBoundDatum>& target_lower) {
            return CompareRangeBoundTuples(entry.lower, target_lower) < 0;
          });

      if (it != range_entries_.end()) {
        // Overlap iff `bound.upper > it->lower` (since `bound.lower <= it->lower`).
        if (CompareRangeBoundTuples(bound.range_upper, it->lower) > 0) {
          return Status::Error(
              SqlState::INVALID_OBJECT_DEFINITION,
              "partition bound would overlap existing RANGE partition");
        }
      }

      if (it != range_entries_.begin()) {
        const auto prev = std::prev(it);
        // Overlap iff `prev->upper > bound.lower` (since `prev->lower < bound.lower`).
        if (CompareRangeBoundTuples(prev->upper, bound.range_lower) > 0) {
          return Status::Error(
              SqlState::INVALID_OBJECT_DEFINITION,
              "partition bound would overlap existing RANGE partition");
        }
      }

      return Status::Ok();
    }

    case PartitionStrategy::LIST: {
      if (bound.list_has_null && null_list_partition_id_ != 0) {
        return Status::Error(
            SqlState::INVALID_OBJECT_DEFINITION,
            "partition bound would overlap existing LIST partition (NULL)");
      }
      for (const PartitionBoundDatum& d : bound.list_values) {
        if (list_value_map_.contains(std::string_view(d.encoded_asc_key))) {
          return Status::Error(
              SqlState::INVALID_OBJECT_DEFINITION,
              "partition bound would overlap existing LIST partition");
        }
      }
      return Status::Ok();
    }

    case PartitionStrategy::HASH: {
      // Exact PostgreSQL hash partition overlap theorem:
      // Two hash partitions `(m1, r1)` and `(m2, r2)` share at least one hash
      // value iff `r1 ≡ r2 (mod gcd(m1, m2))`.
      for (const HashEntry& existing : hash_entries_) {
        const uint32_t g = std::gcd(existing.modulus, bound.hash_modulus);
        if ((existing.remainder % g) == (bound.hash_remainder % g)) {
          return Status::Error(
              SqlState::INVALID_OBJECT_DEFINITION,
              "every hash partition modulus must be a factor of the next "
              "larger modulus without overlapping remainders");
        }
      }
      return Status::Ok();
    }

    case PartitionStrategy::NONE:
      break;
  }

  return Status::Error(SqlState::INVALID_OBJECT_DEFINITION,
                       "unsupported partition strategy");
}

uint32_t PartitionDirectory::RouteRow(
    std::span<const std::optional<std::string_view>> encoded_asc_keys)
    const noexcept {
  if (encoded_asc_keys.size() != key_arity_) {
    return 0;
  }

  switch (strategy_) {
    case PartitionStrategy::RANGE: {
      // Any NULL column in a RANGE key falls directly to DEFAULT (if present).
      std::array<std::string_view, 8> stack_keys;
      std::vector<std::string_view> heap_keys;
      std::string_view* key_ptr = stack_keys.data();
      if (key_arity_ > stack_keys.size()) {
        heap_keys.resize(key_arity_);
        key_ptr = heap_keys.data();
      }

      for (size_t i = 0; i < key_arity_; ++i) {
        if (!encoded_asc_keys[i].has_value()) {
          return default_partition_id_;
        }
        key_ptr[i] = *encoded_asc_keys[i];
      }

      const std::span<const std::string_view> keys(key_ptr, key_arity_);

      // Find first range whose `lower > keys`; the only candidate containing
      // `keys` is the immediately preceding entry `prev` (`prev.lower <= keys`).
      auto it = std::upper_bound(
          range_entries_.begin(), range_entries_.end(), keys,
          [](std::span<const std::string_view> target_keys,
             const RangeEntry& entry) {
            return CompareRowKeyToRangeBound(target_keys, entry.lower) < 0;
          });

      if (it != range_entries_.begin()) {
        const auto prev = std::prev(it);
        if (CompareRowKeyToRangeBound(keys, prev->upper) < 0) {
          return prev->table_id;
        }
      }

      return default_partition_id_;
    }

    case PartitionStrategy::LIST: {
      if (!encoded_asc_keys[0].has_value()) {
        return (null_list_partition_id_ != 0) ? null_list_partition_id_
                                              : default_partition_id_;
      }

      const auto it = list_value_map_.find(*encoded_asc_keys[0]);
      if (it != list_value_map_.end()) {
        return it->second;
      }
      return default_partition_id_;
    }

    case PartitionStrategy::HASH: {
      const uint64_t h = HashOptionalRowKeys(encoded_asc_keys);
      for (const HashEntry& entry : hash_entries_) {
        if ((h % static_cast<uint64_t>(entry.modulus)) ==
            static_cast<uint64_t>(entry.remainder)) {
          return entry.table_id;
        }
      }
      return 0;
    }

    case PartitionStrategy::NONE:
      return 0;
  }

  return 0;
}

bool PartitionDirectory::RowMatchesChild(
    uint32_t child_table_id,
    std::span<const std::optional<std::string_view>> encoded_asc_keys)
    const noexcept {
  if (child_table_id == 0) {
    return false;
  }
  return RouteRow(encoded_asc_keys) == child_table_id;
}

}  // namespace rocksql
