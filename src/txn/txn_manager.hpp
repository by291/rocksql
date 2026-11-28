#pragma once

// =============================================================================
// txn/txn_manager.hpp — MVCC Timestamp Oracle, Snapshot Manager & Atomic Commit
// =============================================================================
//
// Coordinates transaction lifecycle (`Begin`, `Commit`, `Abort`), persistent
// monotonic timestamp allocation, optimistic First-Committer-Wins / INSERT
// uniqueness conflict checking, and atomic RocksDB durability.
//
// Timestamp & Crash Recovery Model:
//   - `global_ts_` holds the latest committed MVCC timestamp (`0` on a brand
//     new database before any read-write transaction has committed).
//   - Every read-write `Commit()` acquires `commit_mutex_`, allocates
//     `commit_ts = global_ts_ + 1`, and writes all `cf_data` row/tombstone
//     versions together with `cf_meta["meta:last_commit_ts"]` (8-byte big-endian)
//     in a SINGLE atomic WAL-enabled `rocksdb::WriteBatch`.
//   - `global_ts_` is published ONLY after `WriteBatch` succeeds, guaranteeing
//     that any concurrent `Begin()` reading `read_ts = CurrentTimestamp()`
//     immediately observes all writes committed at `commit_ts <= read_ts`.
//   - Because uncommitted mutations live solely in memory inside
//     `TxnWriteBuffer` and committed mutations + `meta:last_commit_ts` land in
//     one atomic WAL batch, crash recovery simply replays RocksDB's WAL and
//     restores `global_ts_` from `cf_meta["meta:last_commit_ts"]`.
// =============================================================================

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>

#include "common/status.hpp"
#include "txn/txn.hpp"

namespace rocksdb {
class WriteBatch;
}  // namespace rocksdb

namespace rocksql {

class Catalog;
class RocksEngine;

class TxnManager {
 public:
  static constexpr const char* kLastCommitTsMetaKey = "meta:last_commit_ts";

  // Initializes the manager against `engine`, recovering `global_ts_` from
  // `cf_meta["meta:last_commit_ts"]` (or 0 if absent).
  explicit TxnManager(RocksEngine* engine, bool sync_wal = true);

  ~TxnManager() = default;

  TxnManager(const TxnManager&) = delete;
  TxnManager& operator=(const TxnManager&) = delete;
  TxnManager(TxnManager&&) = delete;
  TxnManager& operator=(TxnManager&&) = delete;

  // Starts a new transaction whose snapshot `read_ts` equals
  // `CurrentTimestamp()` and registers it in the active transaction registry.
  // `SERIALIZABLE` transactions additionally register with `SsiManager`
  // atomically under `SsiManager::State::mu -> ActiveTxnRegistry::mu`.
  [[nodiscard]] std::unique_ptr<Transaction> Begin(
      IsolationLevel iso = IsolationLevel::REPEATABLE_READ,
      AccessMode mode = AccessMode::READ_WRITE, bool deferrable = false,
      uint32_t session_pid = 0);

  // Updates `txn`'s isolation level, access mode, and/or deferrable flag before
  // any query has consumed its snapshot (`!txn->query_executed()`) and outside
  // any active savepoint (`txn->savepoint_depth() == 0`); otherwise returns
  // SQLSTATE 25001. Preserves `REPEATABLE_READ` / `READ_COMMITTED` semantics
  // (refreshing `read_ts_` only when `iso` is supplied), while keeping
  // `SsiManager` synchronized for `SERIALIZABLE` transitions (including
  // refreshing `read_ts_` on pre-query `READ_ONLY -> READ_WRITE` upgrades).
  [[nodiscard]] Status SetTransactionCharacteristics(
      Transaction* txn, std::optional<IsolationLevel> iso,
      std::optional<AccessMode> mode,
      std::optional<bool> deferrable = std::nullopt);

  // Acquires a provably safe snapshot for `SERIALIZABLE READ ONLY DEFERRABLE`
  // transactions prior to their first snapshot-consuming query, using
  // zero-polling condition-variable waiting on `SsiManager` with full
  // cancellation / `statement_timeout` support (`57P01` / `57014`). No-op for
  // any transaction that is not active `SERIALIZABLE READ ONLY DEFERRABLE` or
  // is already `safe_snapshot_exempt()`.
  [[nodiscard]] Status AcquireSafeSnapshot(Transaction* txn,
                                           SessionActivity* activity = nullptr);

  // Refreshes a `READ_COMMITTED` transaction's snapshot to `CurrentTimestamp()`
  // at statement start (no-op for `REPEATABLE_READ`), while keeping the GC
  // watermark pinned at `min(new_read_ts, write_buffer_.MinWriteConflictTs())`.
  void BeginStatement(Transaction* txn);

  // Commits `txn` (and any active transactional DDL overlay in `catalog` when
  // `catalog != nullptr`):
  //   - Rejects writes or DDL overlays in a `READ_ONLY` transaction with
  //     SQLSTATE 25006 (`READ_ONLY_SQL_TRANSACTION`) as defense-in-depth.
  //   - Read-only / net-empty commits (no surviving `cf_data` writes and no
  //     durable DDL changes) fast-path without acquiring `commit_mutex_`,
  //     advancing `global_ts_`, or writing WAL, while still running SSI
  //     `OnReadOnlyCommit` before clearing any no-op overlay.
  //   - Read-write / DDL commits extract `CatalogCommitPlan` BEFORE acquiring
  //     `commit_mutex_` (preserving `schema_lock_ -> cache_mu_ ->
  //     commit_mutex_`), skip buffered writes for tables/indexes dropped in the
  //     same transaction, validate MVCC conflicts (`23505` / `40001`) and SSI
  //     dangerous structures (`40001`, including pure-metadata DDL) strictly
  //     BEFORE writing RocksDB, flush `DeleteRange` + surviving `cf_data` puts +
  //     `cf_meta` puts/deletes + `meta:last_commit_ts` in ONE single atomic WAL
  //     `WriteBatch`, publish `global_ts_` & `FinalizeCommit`, UNLOCK
  //     `commit_mutex_`, and finally call `ApplyTxnOverlayCommit`.
  [[nodiscard]] Status Commit(Transaction* txn, Catalog* catalog = nullptr);

  // Atomically commits an externally constructed RocksDB batch (such as DDL
  // index backfill + catalog metadata updates) under `commit_mutex_`:
  //   1. Allocates candidate `commit_ts = global_ts_ + 1`.
  //   2. Invokes `populate(commit_ts, &batch)`; if it returns an error, aborts
  //      immediately without writing to RocksDB or advancing `global_ts_`.
  //   3. Appends `cf_meta["meta:last_commit_ts"]` and commits the combined
  //      `WriteBatch`.
  //   4. Advances `global_ts_` ONLY after `WriteBatch` succeeds.
  [[nodiscard]] Status CommitExternalBatch(
      const std::function<Status(uint64_t commit_ts,
                                 rocksdb::WriteBatch* batch)>& populate);

  // Discards buffered writes and unregisters `txn` as aborted.
  void Abort(Transaction* txn);

  // Returns the latest committed MVCC timestamp (0 before the first commit).
  [[nodiscard]] uint64_t CurrentTimestamp() const noexcept {
    return global_ts_.load(std::memory_order_acquire);
  }

  // Returns any error encountered while recovering `meta:last_commit_ts`.
  [[nodiscard]] const Status& init_status() const noexcept {
    return init_status_;
  }

  // Active transaction observability helpers (also used to compute GC safe
  // watermarks: `min(active read_ts, global_ts_)`).
  [[nodiscard]] size_t ActiveTxnCount() const;
  [[nodiscard]] uint64_t OldestActiveReadTs() const;

  // Exposes the shared row-level `LockManager` (e.g. for `Catalog` and live
  // `pg_catalog.pg_locks` snapshots).
  [[nodiscard]] LockManager* lock_manager() const noexcept {
    return lock_manager_.get();
  }

  // Exposes the shared `SsiManager` (e.g. for `Catalog` and live
  // `pg_catalog.pg_locks` `SIReadLock` snapshots).
  [[nodiscard]] SsiManager* ssi_manager() const noexcept {
    return ssi_manager_.get();
  }

 private:
  RocksEngine* engine_ = nullptr;
  bool sync_wal_ = true;
  Status init_status_ = Status::Ok();

  std::atomic<uint64_t> global_ts_{0};
  std::atomic<uint64_t> next_txn_id_{1};

  // Serializes read-write commit validation, timestamp allocation, and
  // atomic WriteBatch submission.
  std::mutex commit_mutex_;

  // Shared with active `Transaction` objects so RAII destruction cleanly
  // unregisters forgotten transactions and releases row locks without dangling
  // pointers regardless of destruction order.
  std::shared_ptr<detail::ActiveTxnRegistry> registry_;
  std::shared_ptr<LockManager> lock_manager_;
  std::shared_ptr<SsiManager> ssi_manager_;
};

}  // namespace rocksql
