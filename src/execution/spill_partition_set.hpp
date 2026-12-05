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
//   - RAII `SpillPartitionSet` managing `N` `SequentialSpillFile` handles with
//     bulk initialization, flushing, and guaranteed `.spill` unlink on teardown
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
#include "txn/spill_store.hpp"

namespace rocksql {

struct PhysicalPlanNode;

// Returns true iff spill block LZ4 compression is enabled in `exec_ctx`
// (defaults to `true` when `exec_ctx == nullptr` in standalone unit tests).
[[nodiscard]] inline bool SpillCompressionEnabled(
    const ExecContext* exec_ctx) noexcept {
  return exec_ctx == nullptr || exec_ctx->enable_spill_compression;
}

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
    bool enable_compression = true) {
  for (SequentialSpillFile& part : *out) {
    part.Reset();
  }
  out->clear();
  out->reserve(num_partitions);
  for (size_t p = 0; p < num_partitions; ++p) {
    out->emplace_back(std::string(spill_dir),
                      fmt::format("{}_d{}_p{}", prefix, depth, p),
                      enable_compression);
  }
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

// RAII collection of `N` Grace-Hash spill partition files that guarantees every
// remaining `.spill` file is unlinked on scope exit (error, cancel, or unwind).
class SpillPartitionSet {
 public:
  SpillPartitionSet() = default;
  ~SpillPartitionSet() noexcept { ResetAll(); }

  SpillPartitionSet(const SpillPartitionSet&) = delete;
  SpillPartitionSet& operator=(const SpillPartitionSet&) = delete;
  SpillPartitionSet(SpillPartitionSet&&) noexcept = default;
  SpillPartitionSet& operator=(SpillPartitionSet&& other) noexcept {
    if (this != &other) {
      ResetAll();
      files_ = std::move(other.files_);
    }
    return *this;
  }

  void Init(std::string_view spill_dir, std::string_view prefix,
            uint32_t depth = 0,
            size_t num_partitions = kDefaultSpillPartitions,
            bool enable_compression = true) {
    InitSpillPartitionFiles(&files_, spill_dir, prefix, depth, num_partitions,
                            enable_compression);
  }

  [[nodiscard]] Status FlushAll() { return FlushSpillPartitionFiles(&files_); }

  void ResetAll() noexcept { ResetSpillPartitionFiles(&files_); }

  [[nodiscard]] bool empty() const noexcept { return files_.empty(); }
  [[nodiscard]] size_t size() const noexcept { return files_.size(); }
  [[nodiscard]] SequentialSpillFile& operator[](size_t i) noexcept {
    return files_[i];
  }
  [[nodiscard]] const SequentialSpillFile& operator[](size_t i) const noexcept {
    return files_[i];
  }
  [[nodiscard]] std::vector<SequentialSpillFile>& files() noexcept {
    return files_;
  }
  [[nodiscard]] const std::vector<SequentialSpillFile>& files() const noexcept {
    return files_;
  }

 private:
  std::vector<SequentialSpillFile> files_;
};

// Idempotently reports peak memory and unreported spill byte/run/uncompressed
// deltas from `tracker` into `telemetry` for `plan_node`.
template <typename TelemetryTable>
inline void ReportSpillTelemetry(
    TelemetryTable* telemetry, const PhysicalPlanNode* plan_node,
    const MemoryTracker& tracker, uint64_t* reported_spilled_bytes,
    uint32_t* reported_spill_runs,
    uint64_t* reported_spilled_uncompressed_bytes = nullptr) noexcept {
  if (telemetry == nullptr || plan_node == nullptr) {
    return;
  }

  const uint64_t total_spilled = tracker.spilled_bytes();
  const uint32_t total_runs = tracker.spill_count();
  const uint64_t total_uncompressed = tracker.spilled_uncompressed_bytes();
  const uint64_t spilled_delta = (total_spilled >= *reported_spilled_bytes)
                                     ? (total_spilled - *reported_spilled_bytes)
                                     : 0;
  const uint32_t runs_delta = (total_runs >= *reported_spill_runs)
                                  ? (total_runs - *reported_spill_runs)
                                  : 0;

  uint64_t uncompressed_delta = spilled_delta;
  if (reported_spilled_uncompressed_bytes != nullptr) {
    uncompressed_delta =
        (total_uncompressed >= *reported_spilled_uncompressed_bytes)
            ? (total_uncompressed - *reported_spilled_uncompressed_bytes)
            : 0;
  }

  if (tracker.peak_bytes() > 0 || spilled_delta > 0 || runs_delta > 0 ||
      uncompressed_delta > 0) {
    telemetry->RecordMemoryStats(plan_node, tracker.peak_bytes(), spilled_delta,
                                 runs_delta, uncompressed_delta);
  }

  *reported_spilled_bytes = total_spilled;
  *reported_spill_runs = total_runs;
  if (reported_spilled_uncompressed_bytes != nullptr) {
    *reported_spilled_uncompressed_bytes = total_uncompressed;
  }
}

}  // namespace rocksql
