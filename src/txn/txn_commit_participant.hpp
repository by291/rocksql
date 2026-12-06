#pragma once

// =============================================================================
// txn/txn_commit_participant.hpp — Narrow DDL/Metadata Commit Participant API
// =============================================================================
//
// Inverts the legacy `txn -> catalog` compile-time dependency so `TxnManager`
// coordinates transactional DDL barrier commits without including any header
// from `src/catalog/`.
//
// Lock Hierarchy Preserved:
//   1. `PrepareCommit(txn_id)` runs BEFORE `TxnManager::Commit()` acquires the
//      Active Leader Role (preserving `Catalog::cache_mu_ -> [Active Leader]`).
//   2. `StageAndWriteBatch(plan, effective_commit_ts, batch, write_batch_fn)`
//      runs INSIDE the Active Leader Role so the participant can hold its leaf
//      persistence mutex (`Catalog::meta_seq_persist_mu_`) across monotonic
//      sequence HWM staging and `engine_->WriteBatch(...)`.
//   3. `ApplyCommit(txn_id, plan, effective_commit_ts)` runs strictly AFTER
//      `ReleaseOrHandoffLeader()` so `Catalog::cache_mu_` is never acquired
//      while holding the Active Leader Role.
//   4. `ReleasePreparedBarriers(txn_id)` runs via RAII guard on every exit path
//      (no-op once `ApplyCommit()` has already published and unfrozen slots).
// =============================================================================

#include <cstdint>
#include <functional>
#include <memory>
#include <string_view>
#include <unordered_set>

#include "common/status.hpp"

namespace rocksdb {
class WriteBatch;
}  // namespace rocksdb

namespace rocksql {

// Opaque prepared commit plan extracted by a `TxnCommitParticipant` prior to
// entering `TxnManager`'s commit pipeline.
class TxnCommitPlan {
 public:
  virtual ~TxnCommitPlan() = default;

  // True iff durable metadata/DDL mutations survive in this transaction.
  [[nodiscard]] virtual bool HasDdlChanges() const noexcept = 0;

  // True iff the participant requires a monotonic `commit_ts` bump even when
  // zero `cf_data` writes survive (e.g., deferred drop ranges or table
  // layout rewrites).
  [[nodiscard]] virtual bool NeedsTimestampBump() const noexcept = 0;

  // True iff `logical_key` belongs to a table or index dropped (or rolled back
  // via savepoint) in the same DDL transaction, so `TxnManager::Commit()`
  // skips conflict checks and `WriteBatch` emission for stale buffered writes.
  [[nodiscard]] virtual bool IsKeyDropped(
      std::string_view logical_key) const noexcept = 0;

  // Pre-existing committed `table_id`s dropped by this transaction (passed to
  // `SsiManager` for table-level rw-conflict detection and to
  // `TableWriteTsTracker`).
  [[nodiscard]] virtual const std::unordered_set<uint32_t>&
  DroppedCommittedTableIds() const noexcept = 0;

  // Surviving `table_id`s that underwent a destructive row-layout rewrite
  // (`ADD/DROP COLUMN`, `ALTER COLUMN TYPE`, `ADD/DROP PRIMARY KEY`).
  [[nodiscard]] virtual const std::unordered_set<uint32_t>&
  RewrittenTableIds() const noexcept = 0;

  // Surviving `table_id`s whose optimizer stats were cleared (`TRUNCATE` or
  // row-rewriting `ALTER TABLE`) — skipped for `AUTO-ANALYZE` mutation counts
  // while still recorded in `TableWriteTsTracker`.
  [[nodiscard]] virtual const std::unordered_set<uint32_t>&
  ClearedStatsTableIds() const noexcept = 0;
};

// Abstract commit-time participant implemented by `Catalog`.
class TxnCommitParticipant {
 public:
  virtual ~TxnCommitParticipant() = default;

  // Returns true iff `txn_id` has an active uncommitted DDL overlay.
  [[nodiscard]] virtual bool HasActiveOverlay(uint64_t txn_id) const = 0;

  // Extracts a prepared commit plan under participant locks strictly BEFORE
  // `TxnManager` acquires the Active Leader Role.
  [[nodiscard]] virtual Result<std::unique_ptr<TxnCommitPlan>> PrepareCommit(
      uint64_t txn_id) = 0;

  // Stages metadata puts/deletes, timestamp-stamped catalog entries, deferred
  // drop records, and monotonic sequence high-water marks into `batch`
  // (mutating `plan` for any allocated deferred-drop state) and executes
  // `write_batch_fn()` while holding any required persistence mutex.
  [[nodiscard]] virtual Status StageAndWriteBatch(
      TxnCommitPlan* plan, uint64_t effective_commit_ts,
      rocksdb::WriteBatch* batch,
      const std::function<Status()>& write_batch_fn) = 0;

  // Publishes committed metadata into the participant's in-memory cache
  // strictly AFTER `TxnManager` has released the Active Leader Role.
  // `plan` may be `nullptr` on the read-only / net-empty overlay fast path.
  virtual void ApplyCommit(uint64_t txn_id, const TxnCommitPlan* plan,
                           uint64_t effective_commit_ts) = 0;

  // Releases any per-slot sequence/`_rowid` DDL barriers installed by
  // `PrepareCommit(txn_id)` if `ApplyCommit()` did not run.
  virtual void ReleasePreparedBarriers(uint64_t txn_id) = 0;
};

}  // namespace rocksql
