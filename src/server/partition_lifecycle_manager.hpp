#pragma once

// =============================================================================
// server/partition_lifecycle_manager.hpp — Auto-Interval & TTL Lifecycle Engine
// =============================================================================
//
// Coordinates automated declarative `RANGE` partition lifecycle operations:
//   1. Autonomous on-demand partition creation (`EnsureAutoPartitionForRow`),
//      invoked via `ExecCallbacks::ensure_auto_partition` during `INSERT`,
//      `COPY FROM`, `ON CONFLICT DO UPDATE`, and `UPDATE` cross-partition
//      moves whenever `PartitionDirectory::RouteRow` finds no child visible to
//      `caller_txn`.
//   2. Unified 3-phase periodic background maintenance (`RunMaintenancePass`),
//      driven by `ResourceScheduler`'s dedicated `PartitionLifecycleWorker`:
//        - Phase 1: Temporal lookahead pre-creation (`0..auto_create_lookahead`)
//        - Phase 2: TTL `retention` reclamation (`range_upper <= now - retention`)
//        - Phase 3: Reserved Stage 2B `TIERED` hot-to-cold sealing hook
//
// Header Fan-In Hygiene:
//   Forward-declares `Catalog`, `Database`, `LockManager`, `SessionActivity`,
//   `Transaction`, and `TxnManager` so including this header from `database.hpp`
//   or `session.cpp` never increases `txn/txn.hpp` or `txn/lock_manager.hpp`
//   fan-in across `src/`.
// =============================================================================

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>

#include "common/base/status.hpp"
#include "common/types/value.hpp"

namespace rocksql {

class Catalog;
class Database;
class LockManager;
class SessionActivity;
class Transaction;
class TxnManager;

// Clock callback returning current UTC time in PostgreSQL microseconds since
// `2000-01-01 00:00:00 UTC`. Injectable on `Database` for deterministic testing
// of lookahead pre-creation and TTL expiration boundaries.
using PartitionClockFn = std::function<int64_t()>;

// Cumulative per-pass telemetry returned by `RunMaintenancePass` and
// `Database::RunPartitionMaintenanceNow`.
struct PartitionMaintenanceStats {
  uint64_t parents_scanned = 0;
  uint64_t partitions_precreated = 0;
  uint64_t partitions_dropped_ttl = 0;
  uint64_t partitions_skipped_locked = 0;
  uint64_t partitions_skipped_fk = 0;
  uint64_t partitions_skipped_views = 0;
  uint64_t partitions_sealed = 0;  // Reserved for Stage 2B `columnar_tier_after`
  uint64_t errors = 0;
};

class PartitionLifecycleManager {
 public:
  explicit PartitionLifecycleManager(Database* db) noexcept;
  ~PartitionLifecycleManager() = default;

  PartitionLifecycleManager(const PartitionLifecycleManager&) = delete;
  PartitionLifecycleManager& operator=(const PartitionLifecycleManager&) =
      delete;
  PartitionLifecycleManager(PartitionLifecycleManager&&) = delete;
  PartitionLifecycleManager& operator=(PartitionLifecycleManager&&) = delete;

  // Resolves or autonomously creates the canonical `RANGE` child partition for
  // `(parent_table_id, key_vals)` on behalf of `caller_txn`:
  //   - Returns `0` when the parent does not have `partition_interval` enabled
  //     or when `key_vals` contains NULL (caller then raises standard `23514`).
  //   - Detects direct self-conflicts (`55000`) and cross-owner FIFO deadlocks
  //     (`40P01`) via delegated WFG cycle detection.
  //   - Uses atomic `LockManager::DowngradeAndCoGrant` before autonomous commit
  //     to transfer `ROW_EXCLUSIVE(child_new)` to `caller_txn` with zero gap
  //     and zero AB-BA deadlock risk, then records `child_new` on `caller_txn`
  //     for `REPEATABLE READ` RYOW visibility.
  [[nodiscard]] Result<uint32_t> EnsureAutoPartitionForRow(
      uint32_t parent_table_id, std::span<const Value> key_vals,
      Transaction* caller_txn, uint32_t session_pid, uint64_t lock_timeout_ms,
      SessionActivity* activity);

  // Installs a custom UTC clock for deterministic tests (`nullptr` restores
  // wall-clock `datetime_utils::CurrentUtcPgUsecs()`). Thread-safe.
  void SetClockForTest(PartitionClockFn fn);

  // Returns the current UTC PG microseconds from the active clock. Thread-safe.
  [[nodiscard]] int64_t NowUtcPgUsecs() const;

  // Executes one serialized 3-phase maintenance pass (temporal lookahead
  // pre-creation, TTL retention drop, and Stage 2B tiering slot).
  [[nodiscard]] PartitionMaintenanceStats RunMaintenancePass(
      const std::atomic<bool>* stop_flag = nullptr);

 private:
  Database* db_ = nullptr;
  mutable std::mutex clock_mu_;
  PartitionClockFn clock_fn_;
};

}  // namespace rocksql
