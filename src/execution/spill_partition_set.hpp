#pragma once

// =============================================================================
// execution/spill_partition_set.hpp — Shared Grace-Hash Spill Partition Helpers
// =============================================================================
//
// Centralizes the partitioned Grace-Hash spill routing constants and helpers
// shared across `Distinct`, `SetOp`, `StreamAgg`, `HashAgg`, `HashJoin`, and
// `RecursiveUnion` (all backed by single-FD `SpillBackingFile`,
// `PartitionedSpillWriter`, and `SpillPartitionHandle` in
// `runtime/resource/spill_engine.hpp`):
//   - Independent per-recursion-depth 64-bit hash seeds (`SpillHashSeedForDepth`)
//   - Upper-bit partition routing orthogonal to `LinearProbingHashTable`'s lower
//     bucket mask (`SpillPartitionOfHash`)
//   - Idempotent delta-only spill/memory telemetry reporting via
//     `execution/spill_telemetry.hpp` (backed strictly by `SpillEngine`)
// =============================================================================

#include <cstddef>
#include <cstdint>

#include "execution/exec_context.hpp"
#include "execution/spill_telemetry.hpp"
#include "runtime/resource/spill_engine.hpp"

namespace rocksql {

inline constexpr size_t kDefaultSpillPartitions = 16;
inline constexpr uint32_t kDefaultMaxSpillDepth = 4;
inline constexpr size_t kSpillCancelCheckStride = 1024;

// Produces an independent 64-bit hash seed for each Grace-Hash recursion level.
[[nodiscard]] constexpr uint64_t SpillHashSeedForDepth(
    uint32_t depth) noexcept {
  return static_cast<uint64_t>(depth) * 0x9e3779b97f4a7c15ULL;
}

// Routes a 64-bit SplitMix64-avalanched hash to `[0, num_partitions)` using
// upper bits orthogonal to `LinearProbingHashTable`'s lower-bit bucket mask.
[[nodiscard]] constexpr size_t SpillPartitionOfHash(
    uint64_t hash, size_t num_partitions = kDefaultSpillPartitions) noexcept {
  return static_cast<size_t>((hash >> 32) % num_partitions);
}

}  // namespace rocksql
