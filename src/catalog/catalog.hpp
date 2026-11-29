#pragma once

// =============================================================================
// catalog/catalog.hpp — Persistent JSON Catalog & Chunked Sequence Allocator
// =============================================================================
//
// Manages RockSQL table/index schemas and persistent monotonic ID sequences in
// RocksDB's `cf_meta` column family, backed by an in-memory cache for fast
// lookups during binding and planning.
//
// Persistence Layout (`cf_meta`):
//   - `"table:<table_id>"`       -> JSON representation of `TableCatalogEntry`
//                                   (including attached `indexes` array)
//   - `"stats:<table_id>"`       -> JSON representation of `TableStats`
//                                   (row_count + per-column null_frac/ndv/
//                                   PG-text min_val & max_val)
//   - `"seq:next_table_id"`      -> decimal string of next unassigned `table_id`
//   - `"seq:next_index_id"`      -> decimal string of next unassigned `index_id`
//   - `"seq:rowid:<table_id>"`   -> decimal string of persisted `_rowid` high-
//                                   water mark (advanced in chunks of 64)
//
// Concurrency & Lock Hierarchy:
//   Locks across `Catalog` and `TxnManager` prevent deadlocks and DDL/DML
//   races:
//     1. `schema_lock_` (`SharedGate`, temporary until Task 3 swaps `Session`
//        to unified table-level MDL in `LockManager`): Transaction/statement
//        lock acquired explicitly by `Session`. `Catalog` methods NEVER acquire
//        `schema_lock_` or MDL internally.
//     2. `cache_mu_` (`std::shared_mutex`): Protects the in-memory table/index
//        and optimizer stats maps (`tables_by_name_`, `tables_by_id_`,
//        `indexes_by_name_`, `stats_by_table_id_`), `next_table_id_`,
//        `next_index_id_`, per-transaction `txn_overlays_`, and
//        `pending_drops_`.
//     3. `TxnManager` Active Leader Role (`commit_queue_mu_`): Acquired by
//        `CreateIndex` / `DropTable` / `DropIndex` (via
//        `TxnManager::CommitExternalBatch`) while holding `cache_mu_`, and by
//        `TxnManager::Commit()` when flushing transactional DDL + DML
//        mutations in one single atomic RocksDB `WriteBatch`.
//        Strict Lock Order:
//          `schema_lock_` -> `cache_mu_` -> `[Active Leader Role]`
//                         -> `meta_seq_persist_mu_` (leaf)
//          `schema_lock_` -> `cache_mu_` -> `seq_mu_` (leaf)
//        Consequently, `TxnManager::Commit()` MUST call
//        `PrepareTxnOverlayCommit()` BEFORE entering the commit pipeline and
//        `ApplyTxnOverlayCommit()` strictly AFTER releasing leadership so
//        `cache_mu_` is NEVER acquired inside `[Active Leader Role]`.
//     4. `seq_mu_` (`std::mutex`): Protects `_rowid` chunk allocation state
//        (`rowid_seqs_` and `ov->staged_rowid_next`), allowing concurrent DML
//        transactions to allocate unique `_rowid`s safely.
//     5. `meta_seq_persist_mu_` (`std::mutex`): Leaf mutex serializing
//        `(ComputeMonotonicNext*IdToPersist + batch.Put + engine_->WriteBatch)`
//        between `Catalog::CreateTable` (holding `cache_mu_`) and
//        `TxnManager::ExecuteBarrierDdlCommit` (holding Active Leader) so
//        `cf_meta["seq:next_table_id"]` and `cf_meta["seq:next_index_id"]` can
//        never regress on disk under out-of-order concurrent DDL commits.
// =============================================================================

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "common/shared_gate.hpp"
#include "common/status.hpp"

namespace rocksdb {
class WriteBatch;
}  // namespace rocksdb

namespace rocksql {

class LockManager;
class RocksEngine;
class SessionActivity;
class SessionRegistry;
class SsiManager;
class Transaction;
class TxnManager;

// RAII thread-local catalog view selector.
//
// Why `ScopedCatalogTxnView` exists:
//   With concurrent per-transaction `TxnCatalogOverlay` entries in
//   `Catalog::txn_overlays_`, a thread executing queries or binding DDL inside
//   an explicit transaction must observe ONLY its own uncommitted schema
//   overlay (plus committed global metadata), while viewer `0` (and other
//   concurrent transactions) observe zero uncommitted DDL from any other
//   transaction. Nesting restores the prior thread-local viewer ID cleanly on
//   scope exit.
class ScopedCatalogTxnView {
 public:
  explicit ScopedCatalogTxnView(uint64_t txn_id) noexcept;
  ~ScopedCatalogTxnView();

  ScopedCatalogTxnView(const ScopedCatalogTxnView&) = delete;
  ScopedCatalogTxnView& operator=(const ScopedCatalogTxnView&) = delete;
  ScopedCatalogTxnView(ScopedCatalogTxnView&&) = delete;
  ScopedCatalogTxnView& operator=(ScopedCatalogTxnView&&) = delete;

  // Returns the calling thread's active viewer transaction ID (`0` = committed
  // global metadata only).
  [[nodiscard]] static uint64_t CurrentTxnId() noexcept;

 private:
  uint64_t prev_txn_id_ = 0;
};

// Prepared RocksDB mutations, deferred drop ranges, and drop-filter sets
// extracted from `Catalog`'s per-transaction overlay for atomic inclusion in
// `TxnManager::Commit()`'s single WAL `WriteBatch`.
struct CatalogCommitPlan {
  bool has_ddl_changes = false;

  // All `table_id`s dropped or savepoint-rolled-back in this transaction (both
  // pre-existing dropped tables AND created-then-dropped or rolled-back
  // tables) so `TxnManager::Commit()` filters out their stale buffered
  // `cf_data` writes from `TxnWriteBuffer`.
  std::unordered_set<uint32_t> dropped_table_ids;

  // Pre-existing committed `table_id`s dropped in this transaction (used to
  // enqueue deferred physical drop ranges and notify `SsiManager` of
  // table-level conflicts).
  std::unordered_set<uint32_t> dropped_committed_table_ids;

  // All dropped or rolled-back `(table_id, index_id)` pairs encoded as
  // `(uint64_t{table_id} << 32) | index_id` so `TxnManager::Commit()` filters
  // out stale buffered `cf_data` index writes from `TxnWriteBuffer`.
  std::unordered_set<uint64_t> dropped_index_keys;

  // Surviving `(table_id, index_id)` keys created inside this transaction whose
  // `created_commit_ts` must be stamped with `effective_commit_ts` inside
  // `TxnManager::ExecuteBarrierDdlCommit`.
  std::unordered_set<uint64_t> created_index_keys;

  // Surviving table snapshots containing one or more newly created indexes in
  // `created_index_keys`. Serialized into `table:<tid>` inside
  // `ExecuteBarrierDdlCommit` once `effective_commit_ts` is known.
  std::vector<std::shared_ptr<const TableCatalogEntry>>
      tables_with_created_indexes;

  // Half-open `cf_data` `[start, end)` ranges for pre-existing committed tables
  // or indexes dropped in this transaction. Persisted atomically into
  // `cf_meta["gc_drop:<20-digit-id>"]` with `drop_ts = commit_ts` rather than
  // issuing synchronous `WriteBatch::DeleteRange` during DDL commit.
  std::vector<std::pair<std::string, std::string>> deferred_drop_ranges;

  // Minimum monotonic `seq:next_table_id` / `seq:next_index_id` required on
  // disk if this transaction created surviving tables or indexes (`0` if none).
  uint32_t min_next_table_id = 0;
  uint32_t min_next_index_id = 0;

  // `cf_meta` puts (`table:<id>`, `seq:rowid:<id>`) and deletes (`table:<id>`,
  // `stats:<id>`, `seq:rowid:<id>`). Monotonic `seq:next_*_id`, stamped
  // `table:<id>` records in `tables_with_created_indexes`, and `gc_drop:<id>`
  // are appended atomically inside `TxnManager::ExecuteBarrierDdlCommit`.
  std::vector<std::pair<std::string, std::string>> meta_puts;
  std::vector<std::string> meta_deletes;
};

class Catalog {
 public:
  // `_rowid` high-water marks are persisted to `cf_meta` in batches of 64 so
  // 63 of 64 inserts allocate in memory without touching RocksDB, while crashes
  // or restarts strictly resume past the last persisted high-water mark.
  static constexpr int64_t kRowIdChunkSize = 64;

  static constexpr const char* kTableKeyPrefix = "table:";
  static constexpr const char* kStatsKeyPrefix = "stats:";
  static constexpr const char* kNextTableIdKey = "seq:next_table_id";
  static constexpr const char* kNextIndexIdKey = "seq:next_index_id";
  static constexpr const char* kRowIdSeqKeyPrefix = "seq:rowid:";
  static constexpr const char* kGcDropKeyPrefix = "gc_drop:";
  static constexpr const char* kDefaultSchema = "public";
  static constexpr const char* kHiddenRowIdColumnName = "_rowid";

  ~Catalog();

  Catalog(const Catalog&) = delete;
  Catalog& operator=(const Catalog&) = delete;
  Catalog(Catalog&&) = delete;
  Catalog& operator=(Catalog&&) = delete;

  // Loads all persisted tables, index definitions, sequence high-water marks,
  // and optimizer table statistics from `engine`'s `cf_meta` column family
  // into the in-memory cache.
  [[nodiscard]] static Result<std::unique_ptr<Catalog>> Load(
      RocksEngine* engine, bool sync_wal = true);

  // Transaction/statement-level schema lock accessors for `Session`.
  // Callers MUST NOT assume `Catalog` methods acquire `schema_lock_`.
  [[nodiscard]] std::shared_lock<SharedGate> AcquireSchemaSharedLock() const {
    return std::shared_lock<SharedGate>(schema_lock_);
  }

  [[nodiscard]] std::unique_lock<SharedGate> AcquireSchemaExclusiveLock() {
    return std::unique_lock<SharedGate>(schema_lock_);
  }

  // Interruptible schema lock accessors wired to a `Session`'s active
  // `SessionActivity` and optional `lock_timeout_ms`. Unblocks immediately on
  // `CancelRequest`, `pg_cancel_backend`, `pg_terminate_backend`, server
  // shutdown, `statement_timeout`, or `lock_timeout`.
  [[nodiscard]] Result<std::shared_lock<SharedGate>>
  TryAcquireSchemaSharedLock(SessionActivity* activity,
                             uint64_t lock_timeout_ms = 0) const;

  [[nodiscard]] Result<std::unique_lock<SharedGate>>
  TryAcquireSchemaExclusiveLock(SessionActivity* activity,
                                uint64_t lock_timeout_ms = 0);

  // Atomically upgrades a caller-held shared `schema_lock_` to exclusive
  // ownership with cooperative cancellation, `lock_timeout_ms`, dual-upgrader
  // deadlock (`40P01`), and `LockManager` cross-lock deadlock (`40P01`) checks.
  // On `Status::Ok()`, `held_shared` is released without unlocking and
  // `*out_exclusive` adopts exclusive ownership. On ANY error, `held_shared`
  // remains owned intact by the caller and `*out_exclusive` is untouched.
  [[nodiscard]] Status TryUpgradeSchemaLockToExclusive(
      std::shared_lock<SharedGate>& held_shared, SessionActivity* activity,
      uint64_t lock_timeout_ms, std::function<bool()> deadlock_check,
      std::unique_lock<SharedGate>* out_exclusive);

  // Returns true iff a transaction is currently waiting inside
  // `TryUpgradeSchemaLockToExclusive()` to upgrade its shared `schema_lock_`
  // to exclusive ownership (exact happens-before signal for deterministic
  // concurrency tests without fixed-duration sleeps).
  [[nodiscard]] bool HasActiveSchemaLockUpgrader() const {
    return schema_lock_.HasActiveUpgrader();
  }

  // Attaches `Database::session_registry_` for live `pg_catalog.pg_stat_activity`
  // inspection. Standalone catalog instances keep this `nullptr`.
  void SetSessionRegistry(SessionRegistry* registry) noexcept {
    session_registry_ = registry;
  }

  [[nodiscard]] SessionRegistry* session_registry() const noexcept {
    return session_registry_;
  }

  // Attaches `TxnManager::lock_manager()` for live `pg_catalog.pg_locks`
  // inspection and wires cross-lock deadlock wakeup notifications into
  // `schema_lock_`. Standalone catalog instances keep this `nullptr`.
  void SetLockManager(LockManager* lock_manager);

  [[nodiscard]] LockManager* lock_manager() const noexcept {
    return lock_manager_;
  }

  // Attaches `TxnManager::ssi_manager()` for live `pg_catalog.pg_locks`
  // `SIReadLock` inspection. Standalone catalog instances keep this `nullptr`.
  void SetSsiManager(SsiManager* ssi_manager) noexcept {
    ssi_manager_ = ssi_manager;
  }

  [[nodiscard]] SsiManager* ssi_manager() const noexcept {
    return ssi_manager_;
  }

  // Validates `req`, assigns a fresh `table_id`, forces `NOT NULL` on explicit
  // PK columns (or appends hidden `_rowid INT8 NOT NULL` if `pk_column_names`
  // is empty), and persists both the table JSON and updated `seq:next_table_id`
  // in a single atomic `WriteBatch`.
  //
  // Returns `42P07` (`DUPLICATE_TABLE`) if the table exists and `!if_not_exists`;
  // if `if_not_exists` is true and the table already exists, returns the
  // existing `TableCatalogEntry` without mutating storage.
  [[nodiscard]] Result<std::shared_ptr<const TableCatalogEntry>> CreateTable(
      const CreateTableRequest& req);

  // Atomically removes `"table:<id>"`, `"seq:rowid:<id>"`, and `"stats:<id>"`
  // from `cf_meta` and enqueues a persistent deferred physical drop entry
  // `cf_meta["gc_drop:<20-digit-id>"]` carrying all table and secondary-index
  // `cf_data` ranges. When `txn_mgr != nullptr`, commits via
  // `txn_mgr->CommitExternalBatch` advancing `global_ts` as `drop_ts` so older
  // active snapshots satisfy `safe_gc_ts < drop_ts`; standalone callers without
  // a `TxnManager` pass `nullptr` (`drop_ts = 0`).
  //
  // Returns `42P01` (`UNDEFINED_TABLE`) if missing and `!if_exists`.
  [[nodiscard]] Status DropTable(std::string_view schema, std::string_view name,
                                 bool if_exists, TxnManager* txn_mgr = nullptr);

  // Validates `req`, verifies the target table exists (`42P01`) and index name
  // is unique in the target schema (`42710` unless `if_not_exists`), scans all
  // live committed rows at `txn_mgr->CurrentTimestamp()` to build index KV
  // entries (enforcing PostgreSQL `UNIQUE` non-NULL uniqueness `23505` while
  // permitting multiple NULLs), stamps `created_commit_ts = commit_ts`, and
  // commits all index KV entries + updated table JSON + monotonic
  // `seq:next_index_id` atomically via `txn_mgr->CommitExternalBatch`.
  [[nodiscard]] Result<IndexCatalogEntry> CreateIndex(
      const CreateIndexRequest& req, TxnManager* txn_mgr);

  // Atomically updates `"table:<table_id>"` JSON in `cf_meta` without the
  // dropped index and enqueues a persistent deferred physical drop entry
  // `cf_meta["gc_drop:<20-digit-id>"]` for `[EncodeIndexPrefix(tid, iid), ...)`.
  // When `txn_mgr != nullptr`, advances `global_ts` as `drop_ts` atomically.
  // Preserves `seq:next_index_id` so dropped index IDs are never reused.
  //
  // Returns `42704` (`UNDEFINED_OBJECT`) if missing and `!if_exists`.
  [[nodiscard]] Status DropIndex(std::string_view schema,
                                 std::string_view index_name, bool if_exists,
                                 TxnManager* txn_mgr = nullptr);

  // --- Deferred Physical Drop Queue & Monotonic ID Helpers ------------------

  // Formats `cf_meta` key `"gc_drop:<20-digit-zero-padded-drop_id>"`.
  [[nodiscard]] static std::string GcDropMetaKey(uint64_t drop_id);

  // Serializes `table` into `table:<tid>` JSON while stamping `created_commit_ts
  // = commit_ts` on every index whose `(table_id, index_id)` belongs to
  // `created_index_keys`. Pure-memory helper requiring zero locks.
  [[nodiscard]] static Result<std::string> BuildTableMetaJsonWithStampedIndexes(
      const TableCatalogEntry& table,
      const std::unordered_set<uint64_t>& created_index_keys,
      uint64_t commit_ts);

  // Allocates the next strictly monotonic deferred-drop record ID.
  [[nodiscard]] uint64_t AllocateDeferredDropId() noexcept;

  // Lock-free CAS high-water-mark helpers ensuring out-of-order concurrent DDL
  // commits never regress `cf_meta["seq:next_table_id"]` or
  // `cf_meta["seq:next_index_id"]` on disk.
  [[nodiscard]] uint32_t ComputeMonotonicNextTableIdToPersist(
      uint32_t min_val) noexcept;
  [[nodiscard]] uint32_t ComputeMonotonicNextIndexIdToPersist(
      uint32_t min_val) noexcept;

  // Leaf mutex serializing `(ComputeMonotonicNext*IdToPersist + batch.Put +
  // engine_->WriteBatch)` across `Catalog::CreateTable` and
  // `TxnManager::ExecuteBarrierDdlCommit`.
  [[nodiscard]] std::unique_lock<std::mutex> AcquireMetaSeqPersistLock() const {
    return std::unique_lock<std::mutex>(meta_seq_persist_mu_);
  }

  // Reclaims all persisted deferred drops with `drop_ts <= safe_gc_ts`:
  // snapshots eligible entries under shared `cache_mu_`, UNLOCKS `cache_mu_`
  // BEFORE issuing one atomic `WriteBatch` containing `DeleteRange(cf_data)`
  // + `Delete(cf_meta, "gc_drop:<id>")`, then erases reclaimed IDs under
  // unique `cache_mu_`. Returns the count of reclaimed entries.
  [[nodiscard]] Result<size_t> ReclaimDeferredDrops(uint64_t safe_gc_ts);

  // Returns the number of queued deferred physical drop entries in memory.
  [[nodiscard]] size_t PendingDeferredDropCount() const;

  // Returns true iff at least one queued deferred drop satisfies
  // `drop_ts <= safe_gc_ts` (pure in-memory check under shared `cache_mu_`).
  [[nodiscard]] bool HasReclaimableDeferredDrops(uint64_t safe_gc_ts) const;

  // --- Transactional DDL Staging (`TxnCatalogOverlay`) ----------------------
  //
  // All `*InTxn` methods stage metadata mutations purely in memory inside
  // `txn_overlays_[txn_id]` (writing ZERO bytes to `cf_meta` or `cf_data`
  // before `COMMIT`) while remaining immediately visible ONLY to callers
  // wrapped in `ScopedCatalogTxnView(txn_id)` (and to `*InTxn` calls for
  // `txn_id` itself).

  // Validates `req`, assigns a fresh global monotonic `table_id`, and stages
  // the new table in `txn_overlays_[txn_id]` without touching RocksDB.
  [[nodiscard]] Result<std::shared_ptr<const TableCatalogEntry>>
  CreateTableInTxn(const CreateTableRequest& req, uint64_t txn_id,
                   size_t savepoint_depth);

  // Marks `(schema, name)` dropped inside `txn_overlays_[txn_id]` (together
  // with all attached indexes) without touching RocksDB until `COMMIT`.
  [[nodiscard]] Status DropTableInTxn(std::string_view schema,
                                      std::string_view name, bool if_exists,
                                      uint64_t txn_id, size_t savepoint_depth);

  // Validates `req`, checks `REPEATABLE READ` / `SERIALIZABLE` concurrent-DML
  // safety on pre-existing tables (`40001` if any `commit_ts > txn->read_ts()`
  // exists in `cf_data`), backfills index entries outside `cache_mu_` via
  // `txn->ScanPrefix()`, calls `txn->CommitStatement()`, and publishes the
  // index (with `created_commit_ts = 0` for RYOW) into
  // `txn_overlays_[txn_id]`.
  [[nodiscard]] Result<IndexCatalogEntry> CreateIndexInTxn(
      const CreateIndexRequest& req, Transaction* txn, size_t savepoint_depth);

  // Stages removal of `(schema, index_name)` from its owning table in
  // `txn_overlays_[txn_id]` without touching RocksDB until `COMMIT`.
  [[nodiscard]] Status DropIndexInTxn(std::string_view schema,
                                      std::string_view index_name,
                                      bool if_exists, uint64_t txn_id,
                                      size_t savepoint_depth);

  // Synchronizes `txn_overlays_[txn_id]` savepoint snapshots 1:1 with
  // `Transaction`'s savepoint stack (`SAVEPOINT`, `ROLLBACK TO`, `RELEASE`).
  void OnTxnSavepoint(uint64_t txn_id);
  void OnTxnRollbackToSavepoint(uint64_t txn_id, size_t sp_idx);
  void OnTxnReleaseSavepoint(uint64_t txn_id, size_t sp_idx);

  // Returns true iff `txn_overlays_` currently holds an overlay for `txn_id`.
  [[nodiscard]] bool HasActiveTxnOverlay(uint64_t txn_id) const;

  // Extracts deferred drop ranges, `cf_meta` puts/deletes, created-index
  // tables, monotonic ID watermarks, and dropped object filter sets for
  // `txn_id`'s overlay. Must be called by `TxnManager::Commit()` strictly
  // BEFORE entering the commit pipeline.
  [[nodiscard]] Result<CatalogCommitPlan> PrepareTxnOverlayCommit(
      uint64_t txn_id) const;

  // Promotes surviving `txn_overlays_[txn_id]` mutations into `Catalog`'s
  // global in-memory maps (stamping `created_commit_ts = commit_ts` on newly
  // created indexes), registers any `committed_drop` into `pending_drops_`, and
  // advances `rowid_seqs_` strictly AFTER `TxnManager::Commit()`'s `WriteBatch`
  // succeeds and leadership is released.
  void ApplyTxnOverlayCommit(
      uint64_t txn_id, uint64_t commit_ts = 0,
      std::optional<DeferredDropEntry> committed_drop = std::nullopt);

  // Discards `txn_overlays_[txn_id]` on transaction rollback/abort while
  // preserving monotonic in-process `next_table_id_` / `next_index_id_` so
  // aborted IDs are never reused in-process (zero `cf_meta` writes).
  void AbortTxnOverlay(uint64_t txn_id);

  // Looks up a table by `(schema, name)`. Empty `schema` defaults to `"public"`.
  // Returns `42P01` (`UNDEFINED_TABLE`) if not found.
  [[nodiscard]] Result<std::shared_ptr<const TableCatalogEntry>> GetTable(
      std::string_view schema, std::string_view name) const;

  // Looks up a table by its numeric `table_id`.
  // Returns `42P01` (`UNDEFINED_TABLE`) if not found.
  [[nodiscard]] Result<std::shared_ptr<const TableCatalogEntry>> GetTableById(
      uint32_t table_id) const;

  // Returns all cataloged tables sorted deterministically by `table_id`.
  [[nodiscard]] std::vector<std::shared_ptr<const TableCatalogEntry>>
  ListTables() const;

  // Validates `stats` against the target table (`42P01` if absent), persists
  // its JSON representation under `cf_meta["stats:<table_id>"]` via
  // `WriteBatch`, and updates the in-memory `stats_by_table_id_` cache under
  // `cache_mu_`.
  [[nodiscard]] Status UpdateTableStats(const TableStats& stats);

  // Returns persisted optimizer statistics for `table_id`, or `std::nullopt`
  // if `ANALYZE` has not been run on that table.
  [[nodiscard]] std::optional<TableStats> GetTableStats(
      uint32_t table_id) const;

  // Looks up an index by `(schema, index_name)`. Empty `schema` defaults to
  // `"public"`. Returns `42704` (`UNDEFINED_OBJECT`) if not found.
  [[nodiscard]] Result<IndexCatalogEntry> GetIndex(
      std::string_view schema, std::string_view index_name) const;

  // Allocates the next strictly monotonic `_rowid` for `table_id`, persisting a
  // new 64-ID high-water mark chunk to `cf_meta["seq:rowid:<table_id>"]`
  // whenever the in-memory chunk is exhausted.
  [[nodiscard]] Result<int64_t> AllocateRowId(uint32_t table_id);

 private:
  struct SchemaObjectKey {
    std::string schema;
    std::string name;
  };

  struct SchemaObjectView {
    std::string_view schema;
    std::string_view name;
  };

  // Transparent comparator enables zero-allocation `std::string_view` lookups
  // in `tables_by_name_` and `indexes_by_name_`.
  struct SchemaObjectLess {
    using is_transparent = void;

    bool operator()(const SchemaObjectKey& a,
                    const SchemaObjectKey& b) const noexcept {
      return std::tie(a.schema, a.name) < std::tie(b.schema, b.name);
    }
    bool operator()(const SchemaObjectKey& a,
                    SchemaObjectView b) const noexcept {
      return std::tie(a.schema, a.name) < std::tie(b.schema, b.name);
    }
    bool operator()(SchemaObjectView a,
                    const SchemaObjectKey& b) const noexcept {
      return std::tie(a.schema, a.name) < std::tie(b.schema, b.name);
    }
  };

  struct IndexLocation {
    uint32_t table_id = 0;
    uint32_t index_id = 0;
  };

  // Tracks in-memory chunk progress for one table's `_rowid` sequence.
  // Invariant: `next_id <= persisted_hwm + 1`; whenever `next_id > persisted_hwm`
  // a new chunk up to `persisted_hwm + kRowIdChunkSize` is flushed to `cf_meta`
  // before issuing `next_id`.
  struct RowIdSequence {
    int64_t next_id = 1;
    int64_t persisted_hwm = 0;
  };

  // Delta-based transactional DDL overlay owned by a single transaction
  // (`txn_overlays_[txn_id]`). Separating rollbackable `OverlayState` from
  // non-rollbackable ever-created trackers ensures `ROLLBACK TO SAVEPOINT`
  // cleanly unwinds visible schema changes while global monotonic ID
  // allocation (`Catalog::next_table_id_` / `next_index_id_`) guarantees
  // concurrent DDL transactions never collide on `table_id` or `index_id`.
  struct TxnCatalogOverlay {
    struct OverlayState {
      std::unordered_map<uint32_t, std::shared_ptr<const TableCatalogEntry>>
          upserted_tables;
      std::unordered_set<uint32_t> deleted_table_ids;
      std::map<SchemaObjectKey, std::optional<uint32_t>, SchemaObjectLess>
          name_overrides;
      std::map<SchemaObjectKey, std::optional<IndexLocation>, SchemaObjectLess>
          index_name_overrides;
      std::unordered_set<uint32_t> created_table_ids;
      std::unordered_set<uint64_t> created_index_keys;
      std::unordered_set<uint64_t> dropped_index_keys;
    };

    uint64_t txn_id = 0;
    OverlayState state;

    // Minimum monotonic ID watermarks (`next_table_id_`, `next_index_id_`)
    // observed when this transaction allocated table/index IDs, plus
    // non-rollbackable `_rowid` and ever-created trackers surviving
    // `ROLLBACK TO SAVEPOINT`.
    uint32_t min_next_table_id = 0;
    uint32_t min_next_index_id = 0;
    std::unordered_map<uint32_t, int64_t> staged_rowid_next;
    std::unordered_set<uint32_t> all_ever_created_table_ids;
    std::unordered_set<uint64_t> all_ever_created_index_keys;
    std::vector<OverlayState> savepoint_states;
  };

  Catalog(RocksEngine* engine, bool sync_wal) noexcept;

  [[nodiscard]] static constexpr uint64_t EncodeIndexKeyId(
      uint32_t table_id, uint32_t index_id) noexcept {
    return (static_cast<uint64_t>(table_id) << 32) | index_id;
  }

  [[nodiscard]] const TxnCatalogOverlay* FindOverlayLocked(
      uint64_t txn_id) const noexcept;
  [[nodiscard]] TxnCatalogOverlay* FindMutableOverlayLocked(
      uint64_t txn_id) noexcept;

  [[nodiscard]] std::shared_ptr<const TableCatalogEntry>
  ResolveTableByIdLocked(uint32_t table_id,
                         const TxnCatalogOverlay* overlay) const;

  [[nodiscard]] std::shared_ptr<const TableCatalogEntry>
  ResolveTableByNameLocked(std::string_view norm_schema, std::string_view name,
                           const TxnCatalogOverlay* overlay) const;

  [[nodiscard]] Result<std::optional<IndexCatalogEntry>> ResolveIndexLocked(
      std::string_view norm_schema, std::string_view index_name,
      const TxnCatalogOverlay* overlay) const;

  [[nodiscard]] Result<TxnCatalogOverlay*> EnsureTxnOverlayLocked(
      uint64_t txn_id, size_t savepoint_depth);

  // Atomically persists non-transactional `cf_meta` drop mutations together
  // with `cf_meta["gc_drop:<20-digit-id>"]` (via `txn_mgr->CommitExternalBatch`
  // advancing `global_ts` as `drop_ts` when `txn_mgr != nullptr`, or direct
  // `engine_->WriteBatch` with `drop_ts = 0` when `txn_mgr == nullptr`).
  // Must be called with unique `cache_mu_` held.
  [[nodiscard]] Status PersistDeferredDropBatchLocked(
      TxnManager* txn_mgr,
      std::vector<std::pair<std::string, std::string>> delete_ranges,
      const std::function<void(rocksdb::WriteBatch*)>& add_meta_mutations,
      DeferredDropEntry* out_drop);

  RocksEngine* engine_ = nullptr;
  bool sync_wal_ = true;
  SessionRegistry* session_registry_ = nullptr;
  LockManager* lock_manager_ = nullptr;
  std::weak_ptr<void> lock_manager_token_;
  SsiManager* ssi_manager_ = nullptr;

  // Transaction-level schema lock held externally by `Session` / callers
  // (temporary until Task 3 completes migration to Table-Level MDL).
  mutable SharedGate schema_lock_;

  // Protects `tables_by_name_`, `tables_by_id_`, `indexes_by_name_`,
  // `stats_by_table_id_`, `next_table_id_`, `next_index_id_`, `txn_overlays_`,
  // and `pending_drops_`.
  mutable std::shared_mutex cache_mu_;
  std::map<SchemaObjectKey, std::shared_ptr<const TableCatalogEntry>,
           SchemaObjectLess>
      tables_by_name_;
  std::unordered_map<uint32_t, std::shared_ptr<const TableCatalogEntry>>
      tables_by_id_;
  std::map<SchemaObjectKey, IndexLocation, SchemaObjectLess> indexes_by_name_;
  std::unordered_map<uint32_t, TableStats> stats_by_table_id_;
  uint32_t next_table_id_ = 1;
  uint32_t next_index_id_ = 1;
  std::unordered_map<uint64_t, std::unique_ptr<TxnCatalogOverlay>>
      txn_overlays_;
  std::map<uint64_t, DeferredDropEntry> pending_drops_;

  // Atomic high-water marks tracking the maximum `seq:next_table_id` /
  // `seq:next_index_id` committed or queued for disk persistence so concurrent
  // out-of-order DDL commits never regress persisted ID counters.
  std::atomic<uint32_t> persisted_next_table_id_{1};
  std::atomic<uint32_t> persisted_next_index_id_{1};
  std::atomic<uint64_t> next_gc_drop_id_{1};

  // Leaf mutex serializing `(ComputeMonotonicNext*IdToPersist + batch.Put +
  // engine_->WriteBatch)` across `CreateTable` and `ExecuteBarrierDdlCommit`.
  mutable std::mutex meta_seq_persist_mu_;

  // Protects `rowid_seqs_` and `ov->staged_rowid_next` independently from
  // `schema_lock_` so concurrent DML transactions allocate `_rowid`s safely.
  mutable std::mutex seq_mu_;
  std::unordered_map<uint32_t, RowIdSequence> rowid_seqs_;
};

}  // namespace rocksql
