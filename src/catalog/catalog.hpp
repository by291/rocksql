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
//   Four locks across `Catalog` and `TxnManager` prevent deadlocks and DDL/DML
//   races:
//     1. `schema_lock_` (`SharedGate`): Transaction/statement-level lock
//        acquired explicitly by `Session` via `AcquireSchemaSharedLock()` (DML,
//        `SELECT`, `EXPLAIN`, `ANALYZE`) and `AcquireSchemaExclusiveLock()`
//        (CREATE/DROP DDL). `Catalog` methods NEVER acquire `schema_lock_`
//        internally so callers that already hold it never self-deadlock, while
//        standalone `Catalog` callers remain safe via `cache_mu_` and `seq_mu_`.
//     2. `cache_mu_` (`std::shared_mutex`): Protects the in-memory table/index
//        and optimizer stats maps (`tables_by_name_`, `tables_by_id_`,
//        `indexes_by_name_`, `stats_by_table_id_`), `next_table_id_`, and
//        `next_index_id_`.
//   3. `TxnManager::commit_mutex_` (`std::mutex`): Acquired by `CreateIndex`
//      (via `TxnManager::CommitExternalBatch`) while holding `cache_mu_`, and
//      by `TxnManager::Commit()` when flushing transactional DDL + DML
//      mutations in one single atomic RocksDB `WriteBatch`.
//      Strict Lock Order:
//        `schema_lock_` -> `cache_mu_` -> `commit_mutex_`
//        `schema_lock_` -> `cache_mu_` -> `seq_mu_`
//      Consequently, `TxnManager::Commit()` MUST call
//      `PrepareTxnOverlayCommit()` BEFORE acquiring `commit_mutex_` and
//      `ApplyTxnOverlayCommit()` strictly AFTER releasing `commit_mutex_` (while
//      `Session` still holds exclusive `schema_lock_`) so `cache_mu_` is NEVER
//      acquired inside `commit_mutex_`.
//   4. `seq_mu_` (`std::mutex`): Protects `_rowid` chunk allocation state
//      (`rowid_seqs_` and `active_txn_overlay_->staged_rowid_next`), allowing
//      concurrent DML transactions holding shared `schema_lock_` to allocate
//      unique `_rowid`s safely.
// =============================================================================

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

namespace rocksql {

class LockManager;
class RocksEngine;
class SessionActivity;
class SessionRegistry;
class SsiManager;
class Transaction;
class TxnManager;

// Prepared RocksDB mutations and drop-filter sets extracted from `Catalog`'s
// active transactional overlay for atomic inclusion in `TxnManager::Commit()`'s
// single WAL `WriteBatch`.
struct CatalogCommitPlan {
  bool has_ddl_changes = false;
  bool has_delete_range = false;

  // All `table_id`s dropped or savepoint-rolled-back in this transaction (both
  // pre-existing dropped tables AND created-then-dropped or rolled-back
  // tables) so `TxnManager::Commit()` filters out their stale buffered
  // `cf_data` writes from `TxnWriteBuffer`.
  std::unordered_set<uint32_t> dropped_table_ids;

  // Pre-existing committed `table_id`s dropped in this transaction (used to
  // emit `DeleteRange` and notify `SsiManager` of table-level conflicts).
  std::unordered_set<uint32_t> dropped_committed_table_ids;

  // All dropped or rolled-back `(table_id, index_id)` pairs encoded as
  // `(uint64_t{table_id} << 32) | index_id` so `TxnManager::Commit()` filters
  // out stale buffered `cf_data` index writes from `TxnWriteBuffer`.
  std::unordered_set<uint64_t> dropped_index_keys;

  // Half-open `cf_data` `[start, end)` ranges to wipe via
  // `WriteBatch::DeleteRange` (strictly for pre-existing committed tables or
  // indexes dropped in this transaction).
  std::vector<std::pair<std::string, std::string>> data_delete_ranges;

  // `cf_meta` puts (`table:<id>`, `seq:rowid:<id>`, `seq:next_table_id`,
  // `seq:next_index_id`) and deletes (`table:<id>`, `stats:<id>`,
  // `seq:rowid:<id>`).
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

  // Atomically deletes the table's `cf_data` keyspace range
  // `[EncodeTablePrefix(id), PrefixUpperBound(EncodeTablePrefix(id)))` AND
  // every secondary index prefix `[EncodeIndexPrefix(id, idx_id), ...)` via
  // `WriteBatch::DeleteRange`, removing `"table:<id>"`, `"seq:rowid:<id>"`,
  // and `"stats:<id>"` from `cf_meta` in a single `WriteBatch`.
  //
  // Returns `42P01` (`UNDEFINED_TABLE`) if missing and `!if_exists`.
  [[nodiscard]] Status DropTable(std::string_view schema, std::string_view name,
                                 bool if_exists);

  // Validates `req`, verifies the target table exists (`42P01`) and index name
  // is unique in the target schema (`42710` unless `if_not_exists`), scans all
  // live committed rows at `txn_mgr->CurrentTimestamp()` to build index KV
  // entries (enforcing PostgreSQL `UNIQUE` non-NULL uniqueness `23505` while
  // permitting multiple NULLs), and commits all index KV entries + updated
  // table JSON + `seq:next_index_id` atomically via
  // `txn_mgr->CommitExternalBatch`.
  [[nodiscard]] Result<IndexCatalogEntry> CreateIndex(
      const CreateIndexRequest& req, TxnManager* txn_mgr);

  // Atomically updates `"table:<table_id>"` JSON in `cf_meta` without the
  // dropped index and deletes `[EncodeIndexPrefix(tid, iid), ...)` from
  // `cf_data` in a single `WriteBatch`. Preserves `seq:next_index_id` so
  // dropped index IDs are never reused.
  //
  // Returns `42704` (`UNDEFINED_OBJECT`) if missing and `!if_exists`.
  [[nodiscard]] Status DropIndex(std::string_view schema,
                                 std::string_view index_name, bool if_exists);

  // --- Transactional DDL Staging (`TxnCatalogOverlay`) ----------------------
  //
  // All `*InTxn` methods require the calling `Session` to hold exclusive
  // `schema_lock_` and own the active `Transaction`. They stage metadata
  // mutations purely in memory inside `active_txn_overlay_` (writing ZERO bytes
  // to `cf_meta` or `cf_data` before `COMMIT`) while remaining immediately
  // visible to `GetTable`, `GetTableById`, `ListTables`, `GetIndex`,
  // `GetTableStats`, and `AllocateRowId`.

  // Validates `req`, assigns a fresh monotonic `table_id`, and stages the new
  // table in `active_txn_overlay_` without touching RocksDB.
  [[nodiscard]] Result<std::shared_ptr<const TableCatalogEntry>>
  CreateTableInTxn(const CreateTableRequest& req, uint64_t txn_id,
                   size_t savepoint_depth);

  // Marks `(schema, name)` dropped inside `active_txn_overlay_` (together with
  // all attached indexes) without touching RocksDB until `COMMIT`.
  [[nodiscard]] Status DropTableInTxn(std::string_view schema,
                                      std::string_view name, bool if_exists,
                                      uint64_t txn_id, size_t savepoint_depth);

  // Validates `req`, checks `REPEATABLE READ` / `SERIALIZABLE` concurrent-DML
  // safety on pre-existing tables (`40001` if any `commit_ts > txn->read_ts()`
  // exists in `cf_data`), backfills index entries outside `cache_mu_` via
  // `txn->ScanPrefix()`, calls `txn->CommitStatement()`, and publishes the
  // index into `active_txn_overlay_`.
  [[nodiscard]] Result<IndexCatalogEntry> CreateIndexInTxn(
      const CreateIndexRequest& req, Transaction* txn, size_t savepoint_depth);

  // Stages removal of `(schema, index_name)` from its owning table in
  // `active_txn_overlay_` without touching RocksDB until `COMMIT`.
  [[nodiscard]] Status DropIndexInTxn(std::string_view schema,
                                      std::string_view index_name,
                                      bool if_exists, uint64_t txn_id,
                                      size_t savepoint_depth);

  // Synchronizes `active_txn_overlay_` savepoint snapshots 1:1 with
  // `Transaction`'s savepoint stack (`SAVEPOINT`, `ROLLBACK TO`, `RELEASE`).
  void OnTxnSavepoint(uint64_t txn_id);
  void OnTxnRollbackToSavepoint(uint64_t txn_id, size_t sp_idx);
  void OnTxnReleaseSavepoint(uint64_t txn_id, size_t sp_idx);

  // Returns true iff `active_txn_overlay_` currently belongs to `txn_id`.
  [[nodiscard]] bool HasActiveTxnOverlay(uint64_t txn_id) const;

  // Extracts all `cf_data` `DeleteRange`s, `cf_meta` puts/deletes, and dropped
  // object filter sets for `txn_id`'s overlay. Must be called by
  // `TxnManager::Commit()` strictly BEFORE acquiring `commit_mutex_`.
  [[nodiscard]] Result<CatalogCommitPlan> PrepareTxnOverlayCommit(
      uint64_t txn_id) const;

  // Promotes surviving `active_txn_overlay_` mutations into `Catalog`'s global
  // in-memory maps and advances `next_table_id_` / `next_index_id_` /
  // `rowid_seqs_` strictly AFTER `TxnManager::Commit()`'s `WriteBatch` succeeds
  // and `commit_mutex_` is released.
  void ApplyTxnOverlayCommit(uint64_t txn_id);

  // Discards `active_txn_overlay_` on transaction rollback/abort while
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

  // Delta-based transactional DDL overlay owned exclusively by the single
  // transaction holding exclusive `schema_lock_`. Separating rollbackable
  // `OverlayState` from monotonic allocators ensures `ROLLBACK TO SAVEPOINT`
  // cleanly unwinds visible schema changes while never reusing `table_id`,
  // `index_id`, or `_rowid` values.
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

    // Non-rollbackable monotonic allocators and ever-created trackers that
    // survive `ROLLBACK TO SAVEPOINT` so IDs never repeat and stale buffered
    // writes from rolled-back statements are always filtered out at `COMMIT`.
    uint32_t next_table_id = 1;
    uint32_t next_index_id = 1;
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

  [[nodiscard]] std::shared_ptr<const TableCatalogEntry>
  ResolveTableByIdLocked(uint32_t table_id) const;

  [[nodiscard]] std::shared_ptr<const TableCatalogEntry>
  ResolveTableByNameLocked(std::string_view norm_schema,
                           std::string_view name) const;

  [[nodiscard]] Result<std::optional<IndexCatalogEntry>> ResolveIndexLocked(
      std::string_view norm_schema, std::string_view index_name) const;

  [[nodiscard]] Status EnsureTxnOverlayLocked(uint64_t txn_id,
                                              size_t savepoint_depth);

  RocksEngine* engine_ = nullptr;
  bool sync_wal_ = true;
  SessionRegistry* session_registry_ = nullptr;
  LockManager* lock_manager_ = nullptr;
  std::weak_ptr<void> lock_manager_token_;
  SsiManager* ssi_manager_ = nullptr;

  // Transaction-level schema lock held externally by `Session` / callers.
  mutable SharedGate schema_lock_;

  // Protects `tables_by_name_`, `tables_by_id_`, `indexes_by_name_`,
  // `stats_by_table_id_`, `next_table_id_`, `next_index_id_`, and
  // `active_txn_overlay_`.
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
  std::unique_ptr<TxnCatalogOverlay> active_txn_overlay_;

  // Protects `rowid_seqs_` and `active_txn_overlay_->staged_rowid_next`
  // independently from `schema_lock_` so concurrent DML transactions holding
  // shared `schema_lock_` can allocate `_rowid`s safely.
  mutable std::mutex seq_mu_;
  std::unordered_map<uint32_t, RowIdSequence> rowid_seqs_;
};

}  // namespace rocksql
