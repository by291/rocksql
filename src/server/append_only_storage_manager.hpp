#pragma once

// =============================================================================
// server/append_only_storage_manager.hpp — Online APPEND_ONLY (`USING pax`)
//                                          Staging Flush & L2 Compaction
// =============================================================================
//
// Coordinates the two online background & `VACUUM` storage maintenance
// protocols for concrete `columnar_mode = 'append_only'` (`USING pax`) tables
// (both standalone tables and partition children):
//
//   1. `FlushStagingToPax` (`S_stage_old -> .pax` + `S_stage_new`):
//      - Triggered automatically when `S_stage` reaches
//        `rocksql.pax_staging_flush_rows`, `rocksql.pax_staging_flush_bytes`,
//        or `rocksql.pax_staging_flush_interval_ms`, or unconditionally on
//        `VACUUM [table];` (`force = true`).
//      - Phase 1 (`SHARE_UPDATE_EXCLUSIVE` MDL + `pin_txn` at `t0`): streams
//        `0x01[S_stage_old]` into immutable `.pax` segments (sorted by
//        `columnar_order_by` if configured, `uses_ledger_commit_ts = true`),
//        `fsync`s files + directory, and releases `SUE` MDL while writers keep
//        inserting concurrently.
//      - Phase 2 (`ACCESS_EXCLUSIVE` MDL): replays `(t0, switch_ts]` tail
//        deltas into fresh `S_stage_new` (re-externalizing TOAST blobs under
//        `S_stage_new`), aborts `pin_txn` before commit, stages
//        `REGISTER_SEGMENT` + `storage_gen_only = true` catalog swap (zero
//        `schema_epoch` bump -> zero `40001` aborts for concurrent `RR`
//        writers!) + `DeferredDrop(S_stage_old)`, and commits atomically.
//   2. `CompactAppendOnlySegments` (`L2_OLAP` selective `.pax` compaction):
//      - Merges fragmented small/overlapping segments (`>=
//        rocksql.pax_compaction_min_segments`, capped at 64 segments / 512 MiB
//        per pass) or re-clusters all active segments when `columnar_order_by`
//        metadata changed (`stale_order`), or compacts all `>= 2` segments on
//        explicit `VACUUM [table];` (`force = true`).
//      - Phase 1 (`SUE` MDL + `pin_txn` at `t0`): merges strictly
//        `source_segment_ids` via `BuildCompactedSegmentsFromSegmentIds`.
//      - Phase 2 (`AE` MDL): verifies all `source_segment_ids` remain active,
//        stages `RETIRE_SEGMENT` + `REGISTER_SEGMENT` with ZERO
//        `TableCatalogEntry` mutation, and commits atomically.
//
// Header Fan-In Hygiene:
//   Strictly forward-declares `Database` and `SessionActivity` so including
//   this header introduces zero `txn.hpp` / `lock_manager.hpp` fan-in.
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

// Outcome summary for one online `FlushStagingToPax` pass.
struct AppendOnlyFlushResult {
  bool flushed = false;
  uint64_t segments_written = 0;
  uint64_t rows_flushed = 0;
  uint64_t tail_deltas_replayed = 0;
  uint32_t old_storage_id = 0;
  uint32_t new_storage_id = 0;
};

// Outcome summary for one online `CompactAppendOnlySegments` pass.
struct AppendOnlyCompactionResult {
  bool compacted = false;
  uint64_t segments_retired = 0;
  uint64_t segments_written = 0;
  uint64_t rows_compacted = 0;
};

// Aggregate counters returned by `MaintainAllAppendOnlyTables()`.
struct AppendOnlyMaintenanceStats {
  uint64_t tables_checked = 0;
  uint64_t tables_flushed = 0;
  uint64_t tables_compacted = 0;
  uint64_t tables_skipped_locked = 0;
  uint64_t errors = 0;
};

class AppendOnlyStorageManager {
 public:
  explicit AppendOnlyStorageManager(Database* db) noexcept : db_(db) {}
  ~AppendOnlyStorageManager() = default;

  AppendOnlyStorageManager(const AppendOnlyStorageManager&) = delete;
  AppendOnlyStorageManager& operator=(const AppendOnlyStorageManager&) = delete;
  AppendOnlyStorageManager(AppendOnlyStorageManager&&) = delete;
  AppendOnlyStorageManager& operator=(AppendOnlyStorageManager&&) = delete;

  // One-time startup recovery seed: scans committed `APPEND_ONLY` tables
  // whose volatile `writes_since_storage_swap == 0` with an O(1) prefix seek
  // on `0x01[storage_id]` and seeds `(writes = 1, first_stage_write_steady_ns
  // = now_ns)` for any non-empty `S_stage` so pre-restart rows flush
  // automatically within `rocksql.pax_staging_flush_interval_ms`.
  void SeedNonEmptyStagesOnStartup();

  // Online two-phase `S_stage -> .pax` flush for one concrete `APPEND_ONLY`
  // table. Returns `flushed = false` (O(1) no-op) when `!force` and none of
  // the row/byte/interval triggers are met, or when `S_stage` is empty.
  [[nodiscard]] Result<AppendOnlyFlushResult> FlushStagingToPax(
      uint32_t table_id, bool force = false, bool non_blocking_mdl = false,
      SessionActivity* activity = nullptr,
      const std::atomic<bool>* stop_flag = nullptr,
      uint64_t lock_timeout_ms = 0, uint32_t session_pid = 0);

  // Online two-phase `L2_OLAP` selective `.pax` compaction for one concrete
  // `APPEND_ONLY` table. Returns `compacted = false` when ineligible.
  [[nodiscard]] Result<AppendOnlyCompactionResult> CompactAppendOnlySegments(
      uint32_t table_id, bool force = false, bool non_blocking_mdl = false,
      SessionActivity* activity = nullptr,
      const std::atomic<bool>* stop_flag = nullptr,
      uint64_t lock_timeout_ms = 0, uint32_t session_pid = 0);

  // Iterates all concrete `APPEND_ONLY` tables (standalone + partition
  // children), running `FlushStagingToPax` then `CompactAppendOnlySegments`.
  [[nodiscard]] AppendOnlyMaintenanceStats MaintainAllAppendOnlyTables(
      bool force_flush = false, bool force_compact = false,
      bool non_blocking_mdl = true,
      const std::atomic<bool>* stop_flag = nullptr);

  // Test-only injectable monotonic steady clock returning nanoseconds (enables
  // deterministic zero-sleep testing of `pax_staging_flush_interval_ms`).
  void SetClockForTest(std::function<int64_t()> clock_fn);

  // Test-only deterministic barrier invoked strictly AFTER Phase 1 releases
  // `SHARE_UPDATE_EXCLUSIVE` MDL and BEFORE Phase 2 acquires `ACCESS_EXCLUSIVE`
  // MDL (`op_name` is `"stage_flush"` or `"compact"`).
  void SetPhase1CompleteHookForTest(
      std::function<void(std::string_view op_name)> hook);

 private:
  [[nodiscard]] int64_t NowSteadyNs() const noexcept;
  void InvokePhase1CompleteHookIfSet(std::string_view op_name) const;

  Database* db_ = nullptr;
  std::atomic<bool> startup_seed_done_{false};
  std::mutex startup_seed_mu_;

  mutable std::mutex test_hook_mu_;
  std::function<int64_t()> clock_for_test_;
  std::function<void(std::string_view op_name)> phase1_complete_hook_;
};

}  // namespace rocksql
