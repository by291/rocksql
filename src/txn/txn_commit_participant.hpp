#pragma once

// =============================================================================
// txn/txn_commit_participant.hpp — Narrow MVCC DDL Commit Participant Interface
// =============================================================================
//
// Inverts the legacy `txn -> catalog` compile-time dependency so `TxnManager`
// coordinates transactional UDT `cf_meta` (`0x03`) barrier commits without
// including any header from `src/catalog/`.
//
// Lock Hierarchy Invariant (100% Acyclic, Zero `pending_ddl_barriers`):
//   `ValidateStageAndCommitDdl()` executes strictly INSIDE `TxnManager`'s
//   `[Active Leader Role]`. The participant acquires ONLY pure leaf locks:
//     - `SequenceManager::mu_ -> slot->mu` (in strictly ascending ID order)
//       for affected committed sequences and dropped committed `_rowid` tables,
//       held across `write_and_publish_fn()` (`WriteBatch` + `watermark_->
//       Complete()`) and in-memory catalog publication so concurrent dynamic
//       `nextval(col)` calls serialize cleanly without condition-variable
//       barriers.
//     - `CatalogStore::snapshot_mu_`, `StatsManager::mu_`,
//       `DeferredDropQueue::mu_` (pure leaf locks that never acquire
//       `LockManager`, `TxnManager`, or `[Active Leader Role]`).
// =============================================================================

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "common/base/status.hpp"

namespace rocksql {

class StorageWriteBatch;
class TxnDdlJournal;

// Raw transactional `0x03` (`cf_meta`) mutation extracted from a transaction's
// `TxnWriteBuffer` during `TxnManager::StageAndValidateTxnWrites()`.
struct StagedMetaWrite {
  std::string key;
  bool is_delete = false;
  std::string value;
};

// Abstract commit-time participant implemented by `Catalog`.
class TxnCommitParticipant {
 public:
  virtual ~TxnCommitParticipant() = default;

  // Validates `meta_writes` and `ddl_journal` against the committed
  // `CatalogSnapshot`, checks optimistic per-object concurrency against
  // `base_read_ts` when `is_snapshot_isolated` is true (`REPEATABLE READ` /
  // `SERIALIZABLE`), suppresses ghost tombstones for IDs absent from the
  // committed snapshot, checks cross-namespace `(schema, name)` uniqueness,
  // stamps `pending_*_commit_ts_stamp` fields to `effective_commit_ts`, stages
  // surviving `cf_meta` UDT puts/deletes and `cf_sys` writes (`gc_drop:*`,
  // `stats:*` deletes, `seq_val:*`, `seq:rowid:*`) into `batch`, invokes
  // `write_and_publish_fn(has_surviving_ddl_writes)`, and publishes the new
  // immutable `CatalogSnapshot` + subsystem state on success.
  //
  // Sets `*has_surviving_ddl_writes_out` to `true` iff at least one durable
  // `cf_meta` write or `cf_sys` DDL side effect survived filtering.
  [[nodiscard]] virtual Status ValidateStageAndCommitDdl(
      uint64_t txn_id, uint64_t base_read_ts, bool is_snapshot_isolated,
      uint64_t effective_commit_ts,
      const std::vector<StagedMetaWrite>& meta_writes,
      const TxnDdlJournal& ddl_journal, StorageWriteBatch* batch,
      bool* has_surviving_ddl_writes_out,
      const std::function<Status(bool has_surviving_ddl_writes)>&
          write_and_publish_fn) = 0;
};

}  // namespace rocksql
