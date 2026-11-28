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
//     3. `TxnManager::commit_mutex_` (`std::mutex`): Acquired by `CreateIndex`
//        (via `TxnManager::CommitExternalBatch`) while holding `cache_mu_` to
//        atomically persist backfilled MVCC index entries + catalog JSON +
//        `meta:last_commit_ts`. No code path ever acquires `cache_mu_` while
//        holding `commit_mutex_`.
//     4. `seq_mu_` (`std::mutex`): Protects `_rowid` chunk allocation state
//        (`rowid_seqs_`), allowing concurrent DML transactions holding shared
//        `schema_lock_` to allocate unique `_rowid`s safely.
//
//   Strict Lock Order:
//     `schema_lock_` -> `cache_mu_` -> `commit_mutex_`
//     `schema_lock_` -> `cache_mu_` -> `seq_mu_`
//   `commit_mutex_` and `seq_mu_` are disjoint leaf locks, and no code path
//   ever acquires a lock out of order, making deadlock impossible.
// =============================================================================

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
class TxnManager;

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

  Catalog(RocksEngine* engine, bool sync_wal) noexcept;

  RocksEngine* engine_ = nullptr;
  bool sync_wal_ = true;
  SessionRegistry* session_registry_ = nullptr;
  LockManager* lock_manager_ = nullptr;
  std::weak_ptr<void> lock_manager_token_;
  SsiManager* ssi_manager_ = nullptr;

  // Transaction-level schema lock held externally by `Session` / callers.
  mutable SharedGate schema_lock_;

  // Protects `tables_by_name_`, `tables_by_id_`, `indexes_by_name_`,
  // `stats_by_table_id_`, `next_table_id_`, and `next_index_id_`.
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

  // Protects `rowid_seqs_` independently from `schema_lock_` so concurrent DML
  // transactions holding shared `schema_lock_` can allocate `_rowid`s safely.
  std::mutex seq_mu_;
  std::unordered_map<uint32_t, RowIdSequence> rowid_seqs_;
};

}  // namespace rocksql
