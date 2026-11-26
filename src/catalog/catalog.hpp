#pragma once

// =============================================================================
// catalog/catalog.hpp — Persistent JSON Catalog & Chunked Sequence Allocator
// =============================================================================
//
// Manages RockSQL table schemas and persistent monotonic ID sequences in
// RocksDB's `cf_meta` column family, backed by an in-memory cache for fast
// lookups during binding and planning.
//
// Persistence Layout (`cf_meta`):
//   - `"table:<table_id>"`       -> JSON representation of `TableCatalogEntry`
//   - `"seq:next_table_id"`      -> decimal string of next unassigned `table_id`
//   - `"seq:rowid:<table_id>"`   -> decimal string of persisted `_rowid` high-
//                                   water mark (advanced in chunks of 64)
//
// Concurrency & Lock Hierarchy:
//   Three independent locks prevent both self-deadlocks and DDL/DML races:
//     1. `schema_lock_` (`std::shared_mutex`): Transaction/statement-level lock
//        acquired explicitly by `Session` via `AcquireSchemaSharedLock()` (DML
//        and SELECT) and `AcquireSchemaExclusiveLock()` (CREATE/DROP TABLE).
//        `Catalog` methods NEVER acquire `schema_lock_` internally so callers
//        that already hold it never self-deadlock, while standalone `Catalog`
//        callers remain safe via `cache_mu_` and `seq_mu_`.
//     2. `cache_mu_` (`std::shared_mutex`): Protects the in-memory table maps
//        (`tables_by_name_`, `tables_by_id_`) and `next_table_id_`.
//     3. `seq_mu_` (`std::mutex`): Protects `_rowid` chunk allocation state
//        (`rowid_seqs_`), allowing concurrent DML transactions holding shared
//        `schema_lock_` to allocate unique `_rowid`s safely.
//
//   Strict Lock Order: `schema_lock_` -> `cache_mu_` -> `seq_mu_`.
//   No code path ever acquires a lock out of this order, making deadlock
//   impossible.
// =============================================================================

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>

#include "catalog/catalog_types.hpp"
#include "common/status.hpp"

namespace rocksql {

class RocksEngine;

class Catalog {
 public:
  // `_rowid` high-water marks are persisted to `cf_meta` in batches of 64 so
  // 63 of 64 inserts allocate in memory without touching RocksDB, while crashes
  // or restarts strictly resume past the last persisted high-water mark.
  static constexpr int64_t kRowIdChunkSize = 64;

  static constexpr const char* kTableKeyPrefix = "table:";
  static constexpr const char* kNextTableIdKey = "seq:next_table_id";
  static constexpr const char* kRowIdSeqKeyPrefix = "seq:rowid:";
  static constexpr const char* kDefaultSchema = "public";
  static constexpr const char* kHiddenRowIdColumnName = "_rowid";

  ~Catalog() = default;

  Catalog(const Catalog&) = delete;
  Catalog& operator=(const Catalog&) = delete;
  Catalog(Catalog&&) = delete;
  Catalog& operator=(Catalog&&) = delete;

  // Loads all persisted tables and sequence high-water marks from `engine`'s
  // `cf_meta` column family into the in-memory cache.
  [[nodiscard]] static Result<std::unique_ptr<Catalog>> Load(
      RocksEngine* engine, bool sync_wal = true);

  // Transaction/statement-level schema lock accessors for `Session`.
  // Callers MUST NOT assume `Catalog` methods acquire `schema_lock_`.
  [[nodiscard]] std::shared_lock<std::shared_mutex> AcquireSchemaSharedLock()
      const {
    return std::shared_lock<std::shared_mutex>(schema_lock_);
  }

  [[nodiscard]] std::unique_lock<std::shared_mutex>
  AcquireSchemaExclusiveLock() {
    return std::unique_lock<std::shared_mutex>(schema_lock_);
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
  // `[EncodeTablePrefix(id), PrefixUpperBound(EncodeTablePrefix(id)))` via
  // `WriteBatch::DeleteRange` and removes `"table:<id>"` and
  // `"seq:rowid:<id>"` from `cf_meta` in a single `WriteBatch`.
  //
  // Returns `42P01` (`UNDEFINED_TABLE`) if missing and `!if_exists`.
  [[nodiscard]] Status DropTable(std::string_view schema, std::string_view name,
                                 bool if_exists);

  // Looks up a table by `(schema, name)`. Empty `schema` defaults to `"public"`.
  // Returns `42P01` (`UNDEFINED_TABLE`) if not found.
  [[nodiscard]] Result<std::shared_ptr<const TableCatalogEntry>> GetTable(
      std::string_view schema, std::string_view name) const;

  // Looks up a table by its numeric `table_id`.
  // Returns `42P01` (`UNDEFINED_TABLE`) if not found.
  [[nodiscard]] Result<std::shared_ptr<const TableCatalogEntry>> GetTableById(
      uint32_t table_id) const;

  // Allocates the next strictly monotonic `_rowid` for `table_id`, persisting a
  // new 64-ID high-water mark chunk to `cf_meta["seq:rowid:<table_id>"]`
  // whenever the in-memory chunk is exhausted.
  [[nodiscard]] Result<int64_t> AllocateRowId(uint32_t table_id);

 private:
  struct TableNameKey {
    std::string schema;
    std::string table;
  };

  struct TableNameView {
    std::string_view schema;
    std::string_view table;
  };

  // Transparent comparator enables zero-allocation `std::string_view` lookups
  // in `tables_by_name_`.
  struct TableNameLess {
    using is_transparent = void;

    bool operator()(const TableNameKey& a,
                    const TableNameKey& b) const noexcept {
      return std::tie(a.schema, a.table) < std::tie(b.schema, b.table);
    }
    bool operator()(const TableNameKey& a, TableNameView b) const noexcept {
      return std::tie(a.schema, a.table) < std::tie(b.schema, b.table);
    }
    bool operator()(TableNameView a, const TableNameKey& b) const noexcept {
      return std::tie(a.schema, a.table) < std::tie(b.schema, b.table);
    }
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

  // Transaction-level schema lock held externally by `Session` / callers.
  mutable std::shared_mutex schema_lock_;

  // Protects `tables_by_name_`, `tables_by_id_`, and `next_table_id_`.
  mutable std::shared_mutex cache_mu_;
  std::map<TableNameKey, std::shared_ptr<const TableCatalogEntry>, TableNameLess>
      tables_by_name_;
  std::unordered_map<uint32_t, std::shared_ptr<const TableCatalogEntry>>
      tables_by_id_;
  uint32_t next_table_id_ = 1;

  // Protects `rowid_seqs_` independently from `schema_lock_` so concurrent DML
  // transactions holding shared `schema_lock_` can allocate `_rowid`s safely.
  std::mutex seq_mu_;
  std::unordered_map<uint32_t, RowIdSequence> rowid_seqs_;
};

}  // namespace rocksql
