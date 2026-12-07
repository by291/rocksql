#pragma once

// =============================================================================
// execution/spill_telemetry.hpp — Lightweight Spill Exec & Telemetry Helpers
// =============================================================================
//
// Decouples `TempBlockManager` / spill codec accessors and idempotent
// `ReportSpillTelemetry()` from legacy `txn/spill_store.hpp` so operators
// migrated onto `TempBlockManager` (`PhysicalWindowOperator`, etc.) carry zero
// transitive dependency on `SequentialSpillFile`.
// =============================================================================

#include <cstdint>

#include "common/io/temp_block_manager.hpp"
#include "common/memory_manager.hpp"
#include "execution/exec_context.hpp"

namespace rocksql {

struct PhysicalPlanNode;

// Returns the active `SpillCompressionCodec` from `exec_ctx` (defaults to
// `LZ4` when `exec_ctx == nullptr` in standalone unit tests).
[[nodiscard]] inline SpillCompressionCodec SpillCompressionForExec(
    const ExecContext* exec_ctx) noexcept {
  return (exec_ctx != nullptr) ? exec_ctx->config.spill_compression
                               : SpillCompressionCodec::LZ4;
}

// Returns the active `TempBlockManager*` from `exec_ctx` (or `nullptr` in
// standalone unit tests).
[[nodiscard]] inline TempBlockManager* TempBlockManagerForExec(
    const ExecContext* exec_ctx) noexcept {
  return (exec_ctx != nullptr) ? exec_ctx->services.temp_block_manager
                               : nullptr;
}

// Returns true iff spill block compression is enabled in `exec_ctx`.
[[nodiscard]] inline bool SpillCompressionEnabled(
    const ExecContext* exec_ctx) noexcept {
  return SpillCompressionForExec(exec_ctx) != SpillCompressionCodec::NONE;
}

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
