#pragma once

// =============================================================================
// server/tiered_storage_manager.hpp — Online TIERED Hot/Cold Storage Coordinator
// =============================================================================
//
// Owns all three crash-safe, two-phase online storage transitions for
// `columnar_mode = 'tiered'` child partitions:
//   1. `SealPartitionToCold` (`HOT -> COLD`): streams `S_old` (or clusters via
//      `PaxClusteringSorter` when `columnar_order_by` is set) into immutable
//      `.pax` segments under `r_<pax_ledger_artifact_id>/`, replays `(t0,
//      switch_ts]` tail deltas into a fresh `S_patch` prefix (re-externalizing
//      any TOAST blobs under `S_patch`), and atomically swaps `storage_tier =
//      COLD` + `PaxSegmentLedger` `REGISTER_SEGMENT` + `DeferredDropQueue`
//      retirement of `S_old` (and any retired hot `ColumnarReplica`).
//   2. `CompactColdPartitionPatches` (`COLD -> COLD`): merges active cold `.pax`
//      segments with `S_patch_old` into fresh sorted/PK-ordered `.pax` segments,
//      replays `(t0, switch_ts]` tail deltas into `S_patch_new`, and atomically
//      retires old segments + `S_patch_old`.
//   3. `ThawPartitionToHot` (`COLD -> HOT`): persists a crash-safe
//      `cf_sys["thaw_staging:<S_hot>"]` marker, pre-populates `S_hot` at `t0`,
//      replays `(t0, switch_ts]` tail deltas into `S_hot`, and atomically clears
//      `thaw_staging:<S_hot>`, retires all cold ledger segments, flips
//      `storage_tier = HOT`, and reactivates `hot_replica` if configured.
//
// Header Fan-In Hygiene:
//   Strictly forward-declares `Database` and `SessionActivity` so including
//   this header from `database.hpp` or `session.cpp` introduces zero upward or
//   `txn.hpp` / `lock_manager.hpp` fan-in.
// =============================================================================

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string_view>

#include "common/base/status.hpp"

namespace rocksql {

class Database;
class SessionActivity;

// Outcome summary for one online tier transition or cold-patch compaction pass.
struct TierTransitionResult {
  bool transitioned = false;
  uint64_t segments_written = 0;
  uint64_t rows_processed = 0;
  uint64_t tail_deltas_replayed = 0;
  uint32_t old_storage_id = 0;
  uint32_t new_storage_id = 0;
};

// Aggregate counters for `CompactAllEligibleColdPartitions()` (`VACUUM;` and
// background `PartitionLifecycleManager` Phase 3 sweeps).
struct ColdCompactSweepStats {
  uint64_t partitions_checked = 0;
  uint64_t partitions_compacted = 0;
  uint64_t partitions_skipped_locked = 0;
  uint64_t errors = 0;
};

class TieredStorageManager {
 public:
  explicit TieredStorageManager(Database* db) noexcept : db_(db) {}
  ~TieredStorageManager() = default;

  TieredStorageManager(const TieredStorageManager&) = delete;
  TieredStorageManager& operator=(const TieredStorageManager&) = delete;
  TieredStorageManager(TieredStorageManager&&) = delete;
  TieredStorageManager& operator=(TieredStorageManager&&) = delete;

  // Transitions a `HOT` `TIERED` child partition online to `COLD` tier.
  // Returns `transitioned = false` (O(1) no-op) if already `COLD`.
  [[nodiscard]] Result<TierTransitionResult> SealPartitionToCold(
      uint32_t child_table_id, bool non_blocking_mdl = false,
      SessionActivity* activity = nullptr,
      const std::atomic<bool>* stop_flag = nullptr,
      uint64_t lock_timeout_ms = 0, uint32_t session_pid = 0);

  // Re-compacts a `COLD` `TIERED` child partition's active `.pax` segments and
  // `S_patch` overlay into fresh `.pax` segments (`COLD -> COLD`).
  // When `force_if_any_patch_or_stale_order == true` (`VACUUM;`), runs whenever
  // `S_patch` is non-empty OR active cold segments do not match the current
  // `columnar_order_by` specification; otherwise requires `S_patch` to meet
  // `rocksql.tiered_patch_compact_rows` or `rocksql.tiered_patch_compact_bytes`.
  [[nodiscard]] Result<TierTransitionResult> CompactColdPartitionPatches(
      uint32_t child_table_id, bool force_if_any_patch_or_stale_order = false,
      bool non_blocking_mdl = false, SessionActivity* activity = nullptr,
      const std::atomic<bool>* stop_flag = nullptr,
      uint64_t lock_timeout_ms = 0, uint32_t session_pid = 0);

  // Transitions a `COLD` `TIERED` child partition online back to `HOT` tier.
  // Returns `transitioned = false` (O(1) no-op) if already `HOT`.
  [[nodiscard]] Result<TierTransitionResult> ThawPartitionToHot(
      uint32_t child_table_id, bool non_blocking_mdl = false,
      SessionActivity* activity = nullptr,
      const std::atomic<bool>* stop_flag = nullptr,
      uint64_t lock_timeout_ms = 0, uint32_t session_pid = 0);

  // Scans all `COLD` `TIERED` child partitions and compacts each eligible one
  // (used by explicit bare `VACUUM;` and background Phase 3 maintenance).
  [[nodiscard]] ColdCompactSweepStats CompactAllEligibleColdPartitions(
      bool force_if_any_patch_or_stale_order, bool non_blocking_mdl = true,
      const std::atomic<bool>* stop_flag = nullptr);

  // Test-only deterministic barrier invoked strictly AFTER Phase 1 releases
  // `SHARE_UPDATE_EXCLUSIVE` MDL and BEFORE Phase 2 acquires `ACCESS_EXCLUSIVE`
  // MDL (`op_name` is `"seal"`, `"compact"`, or `"thaw"`). Enables concurrent
  // tail-delta (`(t0, switch_ts]`) injection tests without sleeps or flakiness.
  void SetPhase1CompleteHookForTest(
      std::function<void(std::string_view op_name)> hook);

 private:
  void InvokePhase1CompleteHookIfSet(std::string_view op_name) const;

  Database* db_ = nullptr;
  mutable std::mutex test_hook_mu_;
  std::function<void(std::string_view op_name)> phase1_complete_hook_;
};

}  // namespace rocksql
