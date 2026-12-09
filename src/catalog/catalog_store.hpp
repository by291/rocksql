#pragma once

// =============================================================================
// catalog/catalog_store.hpp — UDT `cf_meta` Catalog Store & Immutable Snapshots
// =============================================================================
//
// Owns all transactional catalog metadata definitions persisted in UDT
// `cf_meta` (`KeyCodec::kMetaPrefix = 0x03`, Protobuf-encoded):
//   - Tables (`0x03 'T' <tid BE>`), including attached indexes, CHECKs, FKs,
//     and extended statistics definitions
//   - Schemas (`0x03 'S' <sid BE>`)
//   - Views (`0x03 'V' <vid BE>`)
//   - Composite Types (`0x03 'Y' <typid BE>`)
//   - Sequence Definitions (`0x03 'Q' <seqid BE>`)
//
// Concurrency & Read-Your-Own-Writes (RYOW) Architecture:
//   - Committed metadata lives in an immutable `CatalogSnapshot` backed by
//     `ankerl::unordered_dense::map`, swapped atomically under leaf
//     `snapshot_mu_`. Non-DDL readers (`txn == nullptr || !txn->HasMetaWrites()`)
//     take a shared pointer copy in O(1) with zero RocksDB I/O.
//   - Active DDL transactions overlay their own `0x03` mutations from
//     `txn->ForEachMetaWriteIncludingStatement(...)` onto `committed_snapshot_`
//     to build an immutable per-txn RYOW `CatalogSnapshot`, cached under leaf
//     `ryow_cache_mu_` keyed by `(txn_id, meta_mutation_epoch, ddl_epoch)`.
//     Guarding the cache with `ryow_cache_mu_` ensures concurrent
//     `CooperativeScheduler` worker threads sharing one uncommitted DDL
//     `Transaction*` are 100% TSan-safe.
//   - Commit-time validation, `pending_*_commit_ts_stamp` stamping, `cf_meta`
//     UDT staging, `cf_sys` staging, and snapshot publication run through
//     `ValidateStageAndCommitDdl(...)`, preserving an acyclic leaf-lock DAG.
// =============================================================================

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "catalog/catalog_types.hpp"
#include "common/status.hpp"
#include "txn/txn_commit_participant.hpp"

namespace rocksql {

class DeferredDropQueue;
class RocksEngine;
class SequenceManager;
class SessionActivity;
class StatsManager;
class StorageWriteBatch;
class Transaction;
class TxnDdlJournal;

// Composite `(schema, name)` lookup key supporting zero-allocation
// `SchemaObjectView` probes in `ankerl::unordered_dense::map`.
struct CatalogSchemaObjectKey {
  std::string schema;
  std::string name;

  bool operator==(const CatalogSchemaObjectKey& other) const noexcept = default;
};

struct CatalogSchemaObjectView {
  std::string_view schema;
  std::string_view name;
};

struct CatalogSchemaObjectHash {
  using is_transparent = void;
  using is_avalanching = void;

  [[nodiscard]] uint64_t operator()(
      const CatalogSchemaObjectKey& k) const noexcept {
    return HashPair(k.schema, k.name);
  }
  [[nodiscard]] uint64_t operator()(
      const CatalogSchemaObjectView& v) const noexcept {
    return HashPair(v.schema, v.name);
  }

 private:
  [[nodiscard]] static uint64_t HashPair(std::string_view a,
                                         std::string_view b) noexcept {
    const uint64_t h1 = ankerl::unordered_dense::hash<std::string_view>{}(a);
    const uint64_t h2 = ankerl::unordered_dense::hash<std::string_view>{}(b);
    return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
  }
};

struct CatalogSchemaObjectEqual {
  using is_transparent = void;

  [[nodiscard]] bool operator()(const CatalogSchemaObjectKey& a,
                                const CatalogSchemaObjectKey& b) const noexcept {
    return a.schema == b.schema && a.name == b.name;
  }
  [[nodiscard]] bool operator()(const CatalogSchemaObjectKey& a,
                                const CatalogSchemaObjectView& b) const noexcept {
    return a.schema == b.schema && a.name == b.name;
  }
  [[nodiscard]] bool operator()(const CatalogSchemaObjectView& a,
                                const CatalogSchemaObjectKey& b) const noexcept {
    return a.schema == b.schema && a.name == b.name;
  }
};

struct CatalogTransparentStringHash {
  using is_transparent = void;
  using is_avalanching = void;

  [[nodiscard]] uint64_t operator()(std::string_view s) const noexcept {
    return ankerl::unordered_dense::hash<std::string_view>{}(s);
  }
};

struct CatalogTransparentStringEqual {
  using is_transparent = void;

  [[nodiscard]] bool operator()(std::string_view a,
                                std::string_view b) const noexcept {
    return a == b;
  }
};

// Immutable point-in-time snapshot of all catalog definitions and derived
// lookup indexes (`ankerl::unordered_dense`). Shared lock-free across readers
// once retrieved via `std::shared_ptr<const CatalogSnapshot>`.
struct CatalogSnapshot {
  struct IndexLocation {
    uint32_t table_id = 0;
    uint32_t index_id = 0;
  };

  struct ExtStatLocation {
    uint32_t table_id = 0;
    uint32_t stat_id = 0;
  };

  struct ReverseFkEntry {
    uint32_t child_table_id = 0;
    ForeignKeyConstraintDef fk;
  };

  template <typename V>
  using SchemaObjMap = ankerl::unordered_dense::map<
      CatalogSchemaObjectKey, V, CatalogSchemaObjectHash,
      CatalogSchemaObjectEqual>;

  template <typename V>
  using StringMap = ankerl::unordered_dense::map<
      std::string, V, CatalogTransparentStringHash,
      CatalogTransparentStringEqual>;

  // Authoritative primary maps keyed by stable numeric ID.
  ankerl::unordered_dense::map<uint32_t, std::shared_ptr<const TableCatalogEntry>>
      tables_by_id;
  ankerl::unordered_dense::map<uint32_t, SchemaCatalogEntry> schemas_by_id;
  ankerl::unordered_dense::map<uint32_t, std::shared_ptr<const ViewCatalogEntry>>
      views_by_id;
  ankerl::unordered_dense::map<uint32_t, std::shared_ptr<const CompositeTypeEntry>>
      types_by_id;
  ankerl::unordered_dense::map<uint32_t, SequenceCatalogEntry> sequences_by_id;

  // Derived O(1) lookup maps rebuilt atomically on snapshot construction.
  SchemaObjMap<uint32_t> table_id_by_name;
  SchemaObjMap<IndexLocation> index_loc_by_name;
  SchemaObjMap<ExtStatLocation> ext_stat_loc_by_name;
  SchemaObjMap<uint32_t> pk_table_id_by_name;
  StringMap<uint32_t> schema_id_by_name;
  SchemaObjMap<uint32_t> view_id_by_name;
  SchemaObjMap<uint32_t> type_id_by_name;
  SchemaObjMap<uint32_t> seq_id_by_name;
  ankerl::unordered_dense::map<uint32_t, std::vector<ReverseFkEntry>>
      referencing_fks_by_target_id;

  uint64_t ddl_epoch = 0;

  // Per-object monotonic schema epochs used by plan and MDL caching to avoid
  // invalidating unaffected prepared statements when unrelated DDL commits.
  // Initialized to `1` for every loaded table/view and bumped only for objects
  // actually created, altered, renamed, or dropped (`0` indicates absent).
  ankerl::unordered_dense::map<uint32_t, uint64_t> table_schema_epochs;
  ankerl::unordered_dense::map<uint32_t, uint64_t> view_schema_epochs;
  uint64_t schema_ddl_epoch = 0;

  // Rebuilds all derived lookup maps from the primary ID maps, validating
  // schema-name and cross-namespace `(schema, name)` uniqueness. Retained
  // strictly for one-time startup bootstrap (`CatalogStore::LoadFromDisk`).
  [[nodiscard]] Status RebuildDerivedIndexes();

  // Discriminated single-object metadata delta consumed by
  // `ApplyObjectDelta()` and `ApplyIncrementalMetaDelta()`.
  struct ObjectDelta {
    char kind = 0;
    uint32_t obj_id = 0;
    bool is_delete = false;
    std::shared_ptr<const TableCatalogEntry> table;
    std::optional<SchemaCatalogEntry> schema;
    std::shared_ptr<const ViewCatalogEntry> view;
    std::shared_ptr<const CompositeTypeEntry> type;
    std::optional<SequenceCatalogEntry> sequence;
  };

  // Incrementally applies one object upsert or delete to both the primary ID
  // maps and all derived lookup indexes in O(object's indexes + FKs),
  // validating cross-namespace uniqueness with exact parity against
  // `RebuildDerivedIndexes()`.
  [[nodiscard]] Status ApplyObjectDelta(const ObjectDelta& delta);

  // Two-phase incremental batch delta applied by `BuildRyowSnapshot()` and
  // `ValidateStageAndCommitDdl()`:
  //   Phase 1 removes old derived-index entries for every mutated/deleted
  //     object in `deltas` and updates primary maps.
  //   Phase 2 validates cross-namespace uniqueness and inserts new
  //     derived-index entries for every surviving upserted object.
  // Two-phase execution handles multi-object swaps/drop-recreates within a
  // single transaction (e.g., `ALTER TABLE a RENAME TO tmp; ALTER TABLE b
  // RENAME TO a; ALTER TABLE tmp RENAME TO b;`) in O(delta size).
  [[nodiscard]] Status ApplyIncrementalMetaDelta(
      std::span<const ObjectDelta> deltas);

  // Returns true iff `(schema, name)` is occupied in the shared relation
  // namespace (table, view, sequence, composite type, secondary index, or
  // explicit PK constraint name).
  [[nodiscard]] bool RelationNameExists(std::string_view norm_schema,
                                        std::string_view name) const noexcept;

 private:
  void RemoveTableFromDerivedIndexes(uint32_t table_id,
                                     const TableCatalogEntry& old_tbl);
  void RemoveObjectFromDerivedIndexes(char kind, uint32_t obj_id);
  [[nodiscard]] Status InsertObjectIntoDerivedIndexes(const ObjectDelta& delta);
};

class CatalogStore {
 public:
  static constexpr const char* kSchemasInitializedKey =
      "meta:schemas_initialized";
  static constexpr const char* kDefaultSchema = "public";
  static constexpr const char* kPgCatalogSchema = "pg_catalog";
  static constexpr const char* kCurrentUserSchema = "rocksql";
  static constexpr const char* kHiddenRowIdColumnName = "_rowid";
  static constexpr uint32_t kPublicSchemaId = 1;
  static constexpr uint32_t kFirstUserTypeId = 20000;

  CatalogStore(RocksEngine* engine, bool sync_wal, SequenceManager* seq_mgr,
               StatsManager* stats_mgr, DeferredDropQueue* drop_queue) noexcept;

  CatalogStore(const CatalogStore&) = delete;
  CatalogStore& operator=(const CatalogStore&) = delete;
  CatalogStore(CatalogStore&&) = delete;
  CatalogStore& operator=(CatalogStore&&) = delete;

  // Scans UDT `cf_meta` (`[0x03, 0x04)` at `UINT64_MAX`), bootstraps built-in
  // `"public"` schema at `ts = 0` + `cf_sys["meta:schemas_initialized"] = "1"`
  // on a fresh database, builds the initial `CatalogSnapshot`, and initializes
  // `SequenceManager`, `StatsManager`, and `DeferredDropQueue`.
  [[nodiscard]] Status LoadFromDisk();

  // Returns the latest committed immutable `CatalogSnapshot` in O(1).
  [[nodiscard]] std::shared_ptr<const CatalogSnapshot> CommittedSnapshot()
      const;

  // Returns the effective `CatalogSnapshot` visible to `viewer_txn` (O(1) fast
  // path for non-DDL transactions, mutex-guarded RYOW cache for active DDL).
  [[nodiscard]] std::shared_ptr<const CatalogSnapshot> VisibleSnapshot(
      const Transaction* viewer_txn) const;

  // Returns `{visible, committed}` derived from the exact same `committed`
  // snapshot instant so callers checking `exists_committed` (such as
  // `Catalog::NextVal`, `SetVal`, and `AllocateRowId`) avoid split-snapshot
  // TOCTOU against concurrent `DROP SEQUENCE` / `DROP TABLE` commits.
  [[nodiscard]] std::pair<std::shared_ptr<const CatalogSnapshot>,
                          std::shared_ptr<const CatalogSnapshot>>
  VisibleAndCommittedSnapshots(const Transaction* viewer_txn) const;

  [[nodiscard]] uint64_t ddl_epoch() const noexcept {
    return ddl_epoch_.load(std::memory_order_acquire);
  }

  // Monotonic counter bumped strictly when a schema is created, renamed, or
  // dropped (unaffected by table, index, view, or sequence DDL).
  [[nodiscard]] uint64_t schema_ddl_epoch() const noexcept {
    return schema_ddl_epoch_.load(std::memory_order_acquire);
  }

  // Returns the current monotonic schema epoch for `table_id` (`0` if absent).
  [[nodiscard]] uint64_t GetTableSchemaEpoch(uint32_t table_id) const noexcept;

  // Returns the current monotonic schema epoch for `view_id` (`0` if absent).
  [[nodiscard]] uint64_t GetViewSchemaEpoch(uint32_t view_id) const noexcept;

  // --- Transactional DDL Staging (`0x03` UDT `cf_meta` + `TxnDdlJournal`) ---

  [[nodiscard]] Result<std::shared_ptr<const TableCatalogEntry>>
  CreateTableInTxn(const CreateTableRequest& req, Transaction* txn);

  [[nodiscard]] Status DropTableInTxn(std::string_view schema,
                                      std::string_view name, bool if_exists,
                                      Transaction* txn);

  // O(1) transactional `TRUNCATE TABLE` via physical `storage_id` swap:
  // allocates a fresh monotonic `storage_id`, appends the prior committed
  // generation to `storage_history` (stamped to `effective_commit_ts` at
  // commit for MVCC `REPEATABLE READ` isolation), enqueues `DeferredDrop` for
  // the replaced committed prefix, records `DroppedTableDataPrefix` /
  // `TableWriteEffect` / `TruncatedTable`, and stages the updated table entry.
  [[nodiscard]] Status TruncateTableInTxn(uint32_t table_id, Transaction* txn);

  [[nodiscard]] Result<IndexCatalogEntry> CreateIndexInTxn(
      const CreateIndexRequest& req, Transaction* txn,
      SessionActivity* activity = nullptr);

  [[nodiscard]] Status DropIndexInTxn(std::string_view schema,
                                      std::string_view index_name,
                                      bool if_exists, Transaction* txn);

  [[nodiscard]] Result<SequenceCatalogEntry> CreateSequenceInTxn(
      const CreateSequenceRequest& req, Transaction* txn);

  [[nodiscard]] Status AlterSequenceInTxn(const AlterSequenceRequest& req,
                                          Transaction* txn);

  [[nodiscard]] Status DropSequenceInTxn(std::string_view schema,
                                         std::string_view seq_name,
                                         bool if_exists, Transaction* txn);

  [[nodiscard]] Status DropOwnedSequenceInTxn(uint32_t seq_id,
                                              Transaction* txn);

  [[nodiscard]] Status StageTableMutationInTxn(
      Transaction* txn, std::shared_ptr<const TableCatalogEntry> updated,
      const TableOverlayMutationFlags& flags);

  [[nodiscard]] Status ClearTableStatsInTxn(uint32_t table_id,
                                            Transaction* txn);

  [[nodiscard]] Result<uint32_t> CreateExtendedStatInTxn(
      const CreateExtendedStatRequest& req, Transaction* txn);

  [[nodiscard]] Status DropExtendedStatInTxn(std::string_view schema_name,
                                             std::string_view stat_name,
                                             bool if_exists, Transaction* txn);

  [[nodiscard]] Result<SchemaCatalogEntry> CreateSchemaInTxn(
      std::string_view schema_name, bool if_not_exists, Transaction* txn);

  [[nodiscard]] Status DropSchemaInTxn(std::string_view schema_name,
                                       bool if_exists, Transaction* txn);

  [[nodiscard]] Status RenameSchemaInTxn(std::string_view old_name,
                                         std::string_view new_name,
                                         Transaction* txn);

  [[nodiscard]] Result<std::shared_ptr<const ViewCatalogEntry>> CreateViewInTxn(
      const CreateViewRequest& req, Transaction* txn);

  [[nodiscard]] Status DropViewInTxn(std::string_view schema,
                                     std::string_view name, bool if_exists,
                                     Transaction* txn);

  [[nodiscard]] Status RenameViewInTxn(std::string_view schema,
                                       std::string_view old_name,
                                       std::string_view new_name,
                                       Transaction* txn);

  [[nodiscard]] Result<std::shared_ptr<const CompositeTypeEntry>>
  CreateCompositeTypeInTxn(const CreateCompositeTypeRequest& req,
                           Transaction* txn);

  [[nodiscard]] Status DropCompositeTypeInTxn(std::string_view schema,
                                              std::string_view type_name,
                                              bool if_exists, bool cascade,
                                              Transaction* txn);

  // --- Commit-Time Validation, Stamping & Atomic Publication ---------------

  [[nodiscard]] Status ValidateStageAndCommitDdl(
      uint64_t txn_id, uint64_t effective_commit_ts,
      const std::vector<StagedMetaWrite>& meta_writes,
      const TxnDdlJournal& ddl_journal, StorageWriteBatch* batch,
      bool* has_surviving_ddl_writes_out,
      const std::function<Status(bool has_surviving_ddl_writes)>&
          write_and_publish_fn);

  // Evicts any cached RYOW snapshot entry owned by an aborted DDL transaction
  // (`txn_id`). Invoked by `TxnManager::Abort()` / `~Transaction()` strictly
  // when `txn->HasMetaWrites()` was true so non-DDL transactions pay zero cost.
  void OnTxnAborted(uint64_t txn_id) noexcept;

  // Returns the current number of cached uncommitted RYOW snapshots (for
  // observability and leak-free abort verification tests).
  [[nodiscard]] size_t RyowCacheSize() const noexcept;

  // --- Shared Static Helpers -----------------------------------------------

  [[nodiscard]] static bool HasCoveringUniqueKey(
      const TableCatalogEntry& table, const std::vector<uint32_t>& ref_col_ids,
      uint32_t excluded_index_id = 0, bool exclude_pk = false) noexcept;

  [[nodiscard]] static Status CheckTableSnapshotCompatible(
      const TableCatalogEntry& table, const Transaction& txn);

  [[nodiscard]] static std::string QuoteSqlIdent(std::string_view ident);
  [[nodiscard]] static std::string EscapeSqlSingleQuotes(std::string_view text);

 private:
  struct RyowCacheEntry {
    uint64_t meta_mutation_epoch = 0;
    uint64_t committed_ddl_epoch = 0;
    std::shared_ptr<const CatalogSnapshot> snapshot;
  };

  [[nodiscard]] std::shared_ptr<const CatalogSnapshot> BuildRyowSnapshot(
      const std::shared_ptr<const CatalogSnapshot>& base,
      const Transaction& txn) const;

  RocksEngine* engine_ = nullptr;
  bool sync_wal_ = true;
  SequenceManager* seq_mgr_ = nullptr;
  StatsManager* stats_mgr_ = nullptr;
  DeferredDropQueue* drop_queue_ = nullptr;

  mutable std::shared_mutex snapshot_mu_;
  std::shared_ptr<const CatalogSnapshot> committed_snapshot_;
  std::atomic<uint64_t> ddl_epoch_{0};
  std::atomic<uint64_t> schema_ddl_epoch_{0};

  // Mutex-guarded per-transaction RYOW snapshot cache (100% TSan-safe for
  // parallel worker threads sharing one uncommitted DDL `Transaction*`).
  mutable std::mutex ryow_cache_mu_;
  mutable ankerl::unordered_dense::map<uint64_t, RyowCacheEntry> ryow_cache_;
};

}  // namespace rocksql
