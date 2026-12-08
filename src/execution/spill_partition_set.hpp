#pragma once

// =============================================================================
// execution/spill_partition_set.hpp — Shared Grace-Hash Spill Partition Helpers
// =============================================================================
//
// Centralizes the partitioned Grace-Hash spill mechanics shared across
// `Distinct`, `SetOp`, `StreamAgg`, `HashAgg`, `HashJoin`, and `RecursiveUnion`:
//   - Independent per-recursion-depth 64-bit hash seeds (`SpillHashSeedForDepth`)
//   - Upper-bit partition routing orthogonal to `LinearProbingHashTable`'s lower
//     bucket mask (`SpillPartitionOfHash`)
//   - Bulk `SpillStream` initialization, flushing, one-shot spill telemetry
//     recording, and deterministic reset helpers (`InitSpillPartitionFiles`,
//     `FlushSpillPartitionFiles`, `FlushAndRecordSpillPartitions`,
//     `ResetSpillPartitionFiles`)
//   - Idempotent delta-only spill/memory telemetry reporting via
//     `execution/spill_telemetry.hpp` (backed strictly by `SpillEngine`)
// =============================================================================

#include <fmt/format.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/io/spill_engine.hpp"
#include "common/memory_pool.hpp"
#include "common/status.hpp"
#include "execution/exec_context.hpp"
#include "execution/spill_telemetry.hpp"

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

// Initializes `num_partitions` lazy `SpillStream`s inside `out` named
// `<prefix>_d<depth>_p<i>`. Existing handles in `out` are reset first.
inline void InitSpillPartitionFiles(
    std::vector<SpillStream>* out, std::string_view spill_dir,
    std::string_view prefix, uint32_t depth = 0,
    size_t num_partitions = kDefaultSpillPartitions,
    SpillCompressionCodec codec = SpillCompressionCodec::LZ4,
    SpillEngine* engine = nullptr, OperatorMemoryPool* mem_pool = nullptr) {
  for (SpillStream& part : *out) {
    part.Reset();
  }
  out->clear();
  out->reserve(num_partitions);
  for (size_t p = 0; p < num_partitions; ++p) {
    out->emplace_back(std::string(spill_dir),
                      fmt::format("{}_d{}_p{}", prefix, depth, p), codec,
                      engine, mem_pool);
  }
}

// Flushes every non-empty `SpillStream` in `files`.
[[nodiscard]] inline Status FlushSpillPartitionFiles(
    std::vector<SpillStream>* files) {
  for (SpillStream& part : *files) {
    if (part.RecordCount() > 0) {
      if (Status st = part.Flush(); !st.ok()) {
        return st;
      }
    }
  }
  return Status::Ok();
}

// One-shot flush + `OperatorMemoryPool::RecordSpill` for freshly written,
// unfiltered partition vectors on a single owning thread (resets empty
// partitions).
//
// WARNING: Do NOT call on streams that are appended & flushed across multiple
// iterations (such as `RecursiveUnionSource::seen_partitions_`, which tracks
// exact byte deltas), on pruned/filtered partition pairs where dropped empty-
// match partitions must not be recorded, or concurrently across worker threads.
[[nodiscard]] inline Status FlushAndRecordSpillPartitions(
    std::vector<SpillStream>* files, OperatorMemoryPool* tracker) {
  for (SpillStream& part : *files) {
    if (part.RecordCount() == 0) {
      part.Reset();
      continue;
    }
    if (Status st = part.Flush(); !st.ok()) {
      return st;
    }
    part.ReleaseWriteBuffer();
    if (tracker != nullptr) {
      tracker->RecordSpill(part.TotalUncompressedBytes(), part.TotalDiskBytes(),
                           /*runs=*/1);
    }
  }
  return Status::Ok();
}

// Deterministically closes and unlinks every `SpillStream` in `files` and
// clears the vector.
inline void ResetSpillPartitionFiles(std::vector<SpillStream>* files) noexcept {
  for (SpillStream& part : *files) {
    part.Reset();
  }
  files->clear();
}

}  // namespace rocksql
