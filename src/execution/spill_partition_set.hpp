#pragma once

// =============================================================================
// execution/spill_partition_set.hpp — Shared Grace-Hash Spill Partition Helpers
// =============================================================================
//
// Centralizes the partitioned Grace-Hash spill mechanics shared across
// `Distinct`, `SetOp`, `HashAgg`, `HashJoin`, and `RecursiveUnion`:
//   - Independent per-recursion-depth 64-bit hash seeds (`SpillHashSeedForDepth`)
//   - Upper-bit partition routing orthogonal to `LinearProbingHashTable`'s lower
//     bucket mask (`SpillPartitionOfHash`)
//   - Bulk `SequentialSpillFile` initialization, flushing, and reset helpers
//     (`InitSpillPartitionFiles`, `FlushSpillPartitionFiles`,
//     `ResetSpillPartitionFiles`)
//   - Idempotent delta-only spill/memory telemetry reporting
//     (`ReportSpillTelemetry`)
// =============================================================================

#include <fmt/format.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/status.hpp"
#include "execution/exec_context.hpp"
#include "execution/memory_manager.hpp"
#include "execution/spill_telemetry.hpp"
#include "txn/spill_store.hpp"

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

// Initializes `num_partitions` lazy `SequentialSpillFile`s inside `out` named
// `<prefix>_d<depth>_p<i>`. Existing handles in `out` are reset first.
inline void InitSpillPartitionFiles(
    std::vector<SequentialSpillFile>* out, std::string_view spill_dir,
    std::string_view prefix, uint32_t depth = 0,
    size_t num_partitions = kDefaultSpillPartitions,
    SpillCompressionCodec codec = SpillCompressionCodec::LZ4,
    TempBlockManager* manager = nullptr) {
  for (SequentialSpillFile& part : *out) {
    part.Reset();
  }
  out->clear();
  out->reserve(num_partitions);
  for (size_t p = 0; p < num_partitions; ++p) {
    out->emplace_back(std::string(spill_dir),
                      fmt::format("{}_d{}_p{}", prefix, depth, p), codec,
                      manager);
  }
}

inline void InitSpillPartitionFiles(
    std::vector<SequentialSpillFile>* out, std::string_view spill_dir,
    std::string_view prefix, uint32_t depth, size_t num_partitions,
    bool enable_compression) {
  InitSpillPartitionFiles(
      out, spill_dir, prefix, depth, num_partitions,
      enable_compression ? SpillCompressionCodec::LZ4
                         : SpillCompressionCodec::NONE,
      nullptr);
}

// Flushes every non-empty `SequentialSpillFile` in `files`.
[[nodiscard]] inline Status FlushSpillPartitionFiles(
    std::vector<SequentialSpillFile>* files) {
  for (SequentialSpillFile& part : *files) {
    if (part.RecordCount() > 0) {
      if (Status st = part.Flush(); !st.ok()) {
        return st;
      }
    }
  }
  return Status::Ok();
}

// Deterministically closes and unlinks every `SequentialSpillFile` in `files`
// and clears the vector.
inline void ResetSpillPartitionFiles(
    std::vector<SequentialSpillFile>* files) noexcept {
  for (SequentialSpillFile& part : *files) {
    part.Reset();
  }
  files->clear();
}

}  // namespace rocksql
