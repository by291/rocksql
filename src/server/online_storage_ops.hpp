#pragma once

// =============================================================================
// server/online_storage_ops.hpp — Shared Online Storage Transition Primitives
// =============================================================================
//
// Consolidates the canonical MDL acquisition, ledger-registration, orphan
// segment cleanup, TOAST tail-row re-encoding, storage-generation history
// pruning, RAII lock/txn guards, and deterministic fault-injection/phase-hook
// helpers shared across `TieredStorageManager`, `AppendOnlyStorageManager`, and
// `PartitionLifecycleManager`.
//
// Header Fan-In Hygiene:
//   Strictly forward-declares `LockManager`, `TxnManager`, `Transaction`,
//   `RocksEngine`, `SessionActivity`, `MdlLockTarget`, `TableCatalogEntry`,
//   `BuiltColdSegment`, and `StagedPaxSegmentOp` so including this header from
//   manager headers introduces zero `txn/txn.hpp` or `txn/lock_manager.hpp`
//   fan-in across `src/`.
// =============================================================================

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/sql_enums.hpp"
#include "common/base/status.hpp"

namespace rocksql {

struct BuiltColdSegment;
class LockManager;
struct MdlLockTarget;
class RocksEngine;
class SessionActivity;
struct StagedPaxSegmentOp;
struct TableCatalogEntry;
class Transaction;
class TxnManager;
enum class WriteIntent : uint8_t;

namespace online_storage_ops {

// -----------------------------------------------------------------------------
// Canonical MDL Key Encoding & Acquisition
// -----------------------------------------------------------------------------

// Encodes one `MdlLockTarget` into its canonical `LockManager` key string,
// defaulting an empty schema name to `Catalog::kDefaultSchema` (`"public"`).
[[nodiscard]] std::string EncodeMdlKeyForTarget(const MdlLockTarget& target);

// Canonicalizes `targets` (normalizing empty schemas, sorting by
// `(domain, schema, name)`, and coalescing duplicates via `MergeLockMode`),
// then acquires every lock under `owner_id` using `wait_policy` and optional
// WFG cycle-detection delegation (`delegating_owner_id`).
[[nodiscard]] Status AcquireCanonicalMdlTargets(
    LockManager& lock_mgr, std::vector<MdlLockTarget> targets,
    uint64_t owner_id, uint32_t session_pid, LockWaitPolicy wait_policy,
    uint64_t lock_timeout_ms, SessionActivity* activity,
    uint64_t delegating_owner_id = 0);

// Builds Phase-1 MDL targets (`SCHEMA(AS)` + `TABLE(table, SUE)`).
[[nodiscard]] std::vector<MdlLockTarget> BuildPhase1MdlTargets(
    const TableCatalogEntry& table);

// Builds Phase-2 MDL targets (`TABLE(table, AE)`, plus `TABLE(parent, SUE)`
// when `parent_or_null != nullptr`, with `SCHEMA(AS)` covering both schemas).
[[nodiscard]] std::vector<MdlLockTarget> BuildPhase2MdlTargets(
    const TableCatalogEntry* parent_or_null, const TableCatalogEntry& table);

// -----------------------------------------------------------------------------
// Storage Generation, Deferred-Drop, Segment Ledger & Cleanup Helpers
// -----------------------------------------------------------------------------

// Builds `[0x01[sid], upper(0x01[sid]))` and `[0x04[sid], upper(0x04[sid]))`
// deferred-drop ranges for a replaced physical table storage generation.
[[nodiscard]] std::vector<std::pair<std::string, std::string>>
BuildOldStorageDropRanges(uint32_t old_storage_id);

// Builds a `StagedPaxSegmentOp` (`PaxLedgerOpKind::REGISTER_SEGMENT`) from one
// Phase-1 `BuiltColdSegment` with `uses_ledger_commit_ts = true`.
[[nodiscard]] StagedPaxSegmentOp BuildRegisterSegmentOp(
    const TableCatalogEntry& table, uint32_t storage_id, uint64_t artifact_id,
    const BuiltColdSegment& seg);

// Best-effort non-throwing unlink of all Phase-1 pre-written `.pax` files when
// Phase-2 aborts or retries before WAL submission.
void UnlinkBuiltSegments(
    const std::vector<BuiltColdSegment>& segments) noexcept;

// Re-encodes one live `RowCodec` payload targeting `target_storage_id` whenever
// the source row carries external `cf_blob` TOAST pointers so retiring
// `0x04[old_storage_id]` never leaves dangling pointers in the new storage
// generation. Fast-paths with zero decode/encode when `!HasToastMeta(raw_val)`.
// Any newly externalized blobs are buffered on `switch_txn` using `blob_intent`
// (`WriteIntent::INSERT` for tiered transitions;
// `WriteIntent::UPDATE_OR_DELETE` for append-only staging flushes).
[[nodiscard]] Status ReencodeTailRowForTargetStorage(
    const TableCatalogEntry& table, uint32_t target_storage_id,
    std::string_view raw_val, uint64_t delta_commit_ts, RocksEngine* engine,
    Transaction* switch_txn, WriteIntent blob_intent,
    std::string* out_encoded_row, uint64_t* out_blob_bytes = nullptr);

// Trims historical `storage_history` entries already below
// `full_history_ts_low` (`<= full_history_ts_low` when `prune_inclusive` is
// true; `> 0 && < full_history_ts_low` otherwise) and appends `old_storage_id`
// marked for commit-time timestamp stamping.
void AppendReplacedStorageGeneration(TableCatalogEntry* table,
                                     uint32_t old_storage_id,
                                     uint64_t full_history_ts_low,
                                     bool prune_inclusive);

// -----------------------------------------------------------------------------
// RAII Lock & Transaction Guards
// -----------------------------------------------------------------------------

// RAII guard releasing all `LockManager` locks owned by `owner_id` on exit
// unless explicitly released early or disarmed.
class ScopedLockOwnerRelease {
 public:
  ScopedLockOwnerRelease(LockManager* lock_mgr, uint64_t owner_id) noexcept;
  ~ScopedLockOwnerRelease() noexcept;

  ScopedLockOwnerRelease(const ScopedLockOwnerRelease&) = delete;
  ScopedLockOwnerRelease& operator=(const ScopedLockOwnerRelease&) = delete;
  ScopedLockOwnerRelease(ScopedLockOwnerRelease&&) = delete;
  ScopedLockOwnerRelease& operator=(ScopedLockOwnerRelease&&) = delete;

  void ReleaseNow() noexcept;
  void Disarm() noexcept;

 private:
  LockManager* lock_mgr_ = nullptr;
  uint64_t owner_id_ = 0;
};

// RAII guard aborting an active `Transaction` via `TxnManager::Abort` on scope
// exit unless explicitly committed and disarmed (`Disarm()`) or aborted early
// (`ReleaseNow()`).
class ScopedTxnAbortGuard {
 public:
  explicit ScopedTxnAbortGuard(TxnManager* txn_mgr) noexcept;
  ScopedTxnAbortGuard(TxnManager* txn_mgr,
                      std::unique_ptr<Transaction> txn) noexcept;
  ~ScopedTxnAbortGuard() noexcept;

  ScopedTxnAbortGuard(const ScopedTxnAbortGuard&) = delete;
  ScopedTxnAbortGuard& operator=(const ScopedTxnAbortGuard&) = delete;
  ScopedTxnAbortGuard(ScopedTxnAbortGuard&&) = delete;
  ScopedTxnAbortGuard& operator=(ScopedTxnAbortGuard&&) = delete;

  [[nodiscard]] Transaction* get() const noexcept { return txn_.get(); }
  [[nodiscard]] Transaction* operator->() const noexcept { return txn_.get(); }
  explicit operator bool() const noexcept { return txn_ != nullptr; }

  // Aborts any currently owned transaction, then takes ownership of `txn`.
  void Reset(std::unique_ptr<Transaction> txn) noexcept;

  // Destroys the owned `Transaction` without calling `TxnManager::Abort`
  // (used strictly after `TxnManager::Commit` has already completed).
  void Disarm() noexcept;

  // Aborts the owned `Transaction` immediately and clears ownership.
  void ReleaseNow() noexcept;

 private:
  TxnManager* txn_mgr_ = nullptr;
  std::unique_ptr<Transaction> txn_;
};

// -----------------------------------------------------------------------------
// Deterministic Fault-Injection & Phase-1 Barrier Test Hooks
// -----------------------------------------------------------------------------

// Triggers `SIGKILL` when environment variable `env_var` is set and equals
// `point` (used for deterministic `fork() + execve()` crash-recovery tests).
void MaybeTriggerTestCrashPoint(const char* env_var,
                                std::string_view point) noexcept;

// Thread-safe holder for a test-only Phase-1 completion barrier hook invoked
// strictly outside the internal mutex (after releasing Phase-1 `SUE` MDL and
// before acquiring Phase-2 `AE` MDL).
class Phase1HookSlot {
 public:
  using HookFn = std::function<void(std::string_view op_name)>;

  Phase1HookSlot() = default;
  ~Phase1HookSlot() = default;

  Phase1HookSlot(const Phase1HookSlot&) = delete;
  Phase1HookSlot& operator=(const Phase1HookSlot&) = delete;
  Phase1HookSlot(Phase1HookSlot&&) = delete;
  Phase1HookSlot& operator=(Phase1HookSlot&&) = delete;

  void Set(HookFn hook);
  void InvokeIfSet(std::string_view op_name) const;

 private:
  mutable std::mutex mu_;
  HookFn hook_;
};

}  // namespace online_storage_ops
}  // namespace rocksql
