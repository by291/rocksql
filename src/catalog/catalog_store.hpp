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
//     `snapshot_lock_` (`StripedSnapshotLock`). Non-DDL readers (`txn ==
//     nullptr || !txn->HasMetaWrites()`) take a shared pointer copy in O(1)
//     from an uncontended per-reader stripe with zero RocksDB I/O.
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

#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "catalog/catalog_types.hpp"
#include "catalog/partition_directory.hpp"
#include "common/base/status.hpp"
#include "txn/txn_commit_participant.hpp"

namespace rocksql {

class DeferredDropQueue;
class PaxSegmentLedger;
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

  [[nodiscard]] bool operator()(
      const CatalogSchemaObjectKey& a,
      const CatalogSchemaObjectKey& b) const noexcept {
    return a.schema == b.schema && a.name == b.name;
  }
  [[nodiscard]] bool operator()(
      const CatalogSchemaObjectKey& a,
      const CatalogSchemaObjectView& b) const noexcept {
    return a.schema == b.schema && a.name == b.name;
  }
  [[nodiscard]] bool operator()(
      const CatalogSchemaObjectView& a,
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

// Unified per-table 4-epoch state separating schema-level DDL (`schema_epoch`)
// from non-breaking replica reloptions (`replica_epoch`), parent partition
// topology changes (`topology_epoch`), and `APPEND_ONLY` staging generation
// swaps (`storage_gen_epoch`).
//
// - `schema_epoch` governs `CheckTableWriteCompatible` (`40001`),
//   `IsTableStatsVisibleForTxn`, and plan invalidation on schema/index/FK DDL.
// - `replica_epoch`, `topology_epoch`, and `storage_gen_epoch` invalidate
//   `PlanCacheManager` without aborting concurrent `REPEATABLE READ` /
//   `SERIALIZABLE` writers on untouched partitions or hiding table statistics.
struct TableEpochState {
  uint64_t schema_epoch = 1;
  uint64_t replica_epoch = 1;
  uint64_t topology_epoch = 1;
  uint64_t storage_gen_epoch = 1;
  uint64_t cagg_epoch = 1;

  bool operator==(const TableEpochState&) const = default;
};

using TableEpochPair = TableEpochState;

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
  using SchemaObjMap = ankerl::unordered_dense::map<CatalogSchemaObjectKey, V,
                                                    CatalogSchemaObjectHash,
                                                    CatalogSchemaObjectEqual>;

  template <typename V>
  using StringMap =
      ankerl::unordered_dense::map<std::string, V, CatalogTransparentStringHash,
                                   CatalogTransparentStringEqual>;

  // Authoritative primary maps keyed by stable numeric ID.
  ankerl::unordered_dense::map<uint32_t,
                               std::shared_ptr<const TableCatalogEntry>>
      tables_by_id;
  ankerl::unordered_dense::map<uint32_t, SchemaCatalogEntry> schemas_by_id;
  ankerl::unordered_dense::map<uint32_t,
                               std::shared_ptr<const ViewCatalogEntry>>
      views_by_id;
  ankerl::unordered_dense::map<uint32_t,
                               std::shared_ptr<const CompositeTypeEntry>>
      types_by_id;
  ankerl::unordered_dense::map<uint32_t, SequenceCatalogEntry> sequences_by_id;
  ankerl::unordered_dense::map<uint32_t,
                               std::shared_ptr<const MaterializedViewCatalogEntry>>
      matviews_by_id;

  // Derived O(1) lookup maps rebuilt atomically on snapshot construction.
  SchemaObjMap<uint32_t> table_id_by_name;
  SchemaObjMap<IndexLocation> index_loc_by_name;
  SchemaObjMap<ExtStatLocation> ext_stat_loc_by_name;
  SchemaObjMap<uint32_t> pk_table_id_by_name;
  StringMap<uint32_t> schema_id_by_name;
  SchemaObjMap<uint32_t> view_id_by_name;
  SchemaObjMap<uint32_t> matview_id_by_name;
  SchemaObjMap<uint32_t> type_id_by_name;
  SchemaObjMap<uint32_t> seq_id_by_name;
  ankerl::unordered_dense::map<uint32_t, std::vector<ReverseFkEntry>>
      referencing_fks_by_target_id;
  ankerl::unordered_dense::map<uint32_t, std::vector<uint32_t>>
      caggs_by_source_table_id;
  ankerl::unordered_dense::map<uint32_t, uint32_t> matview_by_backing_table_id;

  // Derived partition topology maps rebuilt atomically on snapshot bootstrap
  // and incrementally on partition DDL (`ApplyIncrementalMetaDelta`).
  ankerl::unordered_dense::map<uint32_t, std::vector<uint32_t>>
      partitions_by_parent_id;
  ankerl::unordered_dense::map<uint32_t,
                               std::shared_ptr<const PartitionDirectory>>
      partition_dirs_by_parent_id;

  uint64_t ddl_epoch = 0;

  // Per-object monotonic epochs used by plan caching, MDL caching, and MVCC
  // write-compatibility checks to avoid invalidating unaffected prepared
  // statements when unrelated DDL commits. Initialized to `{1, 1}` for every
  // loaded or created table and `1` for every view (`0` indicates absent).
  ankerl::unordered_dense::map<uint32_t, TableEpochPair> table_epochs;
  ankerl::unordered_dense::map<uint32_t, uint64_t> view_schema_epochs;
  ankerl::unordered_dense::map<uint32_t, MatviewEpochState> matview_epochs;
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
    std::shared_ptr<const MaterializedViewCatalogEntry> matview;
  };

  // Incrementally applies one object upsert or delete to both the primary ID
  // maps and all derived lookup indexes in O(object's indexes + FKs),
  // validating cross-namespace uniqueness with exact parity against
  // `RebuildDerivedIndexes()`.
  // Precondition: call on a fresh mutable copy; on non-OK status `*this` may
  // be partially mutated and MUST be discarded by the caller.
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
  // Precondition: call on a fresh mutable copy; on non-OK status `*this` may
  // be partially mutated and MUST be discarded by the caller.
  [[nodiscard]] Status ApplyIncrementalMetaDelta(
      std::span<const ObjectDelta> deltas);

  // Returns true iff `(schema, name)` is occupied in the shared relation
  // namespace (table, view, sequence, composite type, secondary index, or
  // explicit PK constraint name).
  [[nodiscard]] bool RelationNameExists(std::string_view norm_schema,
                                        std::string_view name) const noexcept;

  // Rebuilds derived partition topology and child self-bound descriptors for
  // all partitioned parents (startup) or a specific affected subset (delta).
  [[nodiscard]] Status RebuildAllPartitionIndexes();
  [[nodiscard]] Status RebuildPartitionIndexesForParents(
      const ankerl::unordered_dense::set<uint32_t>& affected_parent_ids);

 private:
  void RemoveTableFromDerivedIndexes(uint32_t table_id,
                                     const TableCatalogEntry& old_tbl);
  void RemoveObjectFromDerivedIndexes(char kind, uint32_t obj_id);
  [[nodiscard]] Status InsertObjectIntoDerivedIndexes(const ObjectDelta& delta);
};

// One versioned immutable catalog snapshot entry in `CatalogStore`'s
// `committed_history_` MVCC ring, stamped with the DDL `commit_ts` that
// established it (`0` for the initial startup snapshot).
struct VersionedCatalogSnapshot {
  uint64_t commit_ts = 0;
  std::shared_ptr<const CatalogSnapshot> snapshot;
};

class CatalogStore {
 public:
  static constexpr const char* kSchemasInitializedKey =
      "meta:schemas_initialized";
  static constexpr const char* kNextColumnarReplicaIdKey =
      "next_columnar_replica_id";
  static constexpr const char* kDefaultSchema = "public";
  static constexpr const char* kPgCatalogSchema = "pg_catalog";
  static constexpr const char* kCurrentUserSchema = "rocksql";
  static constexpr const char* kHiddenRowIdColumnName = "_rowid";
  static constexpr uint32_t kPublicSchemaId = 1;
  static constexpr uint32_t kFirstUserTypeId = 20000;

  CatalogStore(RocksEngine* engine, bool sync_wal, SequenceManager* seq_mgr,
               StatsManager* stats_mgr, DeferredDropQueue* drop_queue,
               PaxSegmentLedger* pax_ledger = nullptr) noexcept;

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

  // Returns the effective `CatalogSnapshot` visible to `viewer_txn`:
  //   - O(1) fast path when `viewer_txn == nullptr` or `viewer_txn->read_ts()
  //     >= latest_ddl_commit_ts_`.
  //   - Binary search over `committed_history_` for historical `REPEATABLE
  //     READ` / `SERIALIZABLE` snapshots (`read_ts < latest_ddl_commit_ts_`).
  //   - Mutex-guarded RYOW cache overlay when `viewer_txn->HasMetaWrites()`.
  [[nodiscard]] std::shared_ptr<const CatalogSnapshot> VisibleSnapshot(
      const Transaction* viewer_txn) const;

  // Returns `{visible, latest_committed}` sampled atomically under a single
  // `snapshot_lock_` acquisition so callers inspecting both the transaction's
  // visible catalog and latest committed state avoid split-snapshot TOCTOU.
  [[nodiscard]] std::pair<std::shared_ptr<const CatalogSnapshot>,
                          std::shared_ptr<const CatalogSnapshot>>
  VisibleAndCommittedSnapshots(const Transaction* viewer_txn) const;

  // Returns the latest committed `CatalogSnapshot` overlaid with `viewer_txn`'s
  // uncommitted `0x03` RYOW writes (ignoring `viewer_txn->read_ts()`). Used
  // strictly by `READ COMMITTED` pre-`BeginStatement()` MDL resolution before
  // `viewer_txn->read_ts_` is refreshed to the new statement timestamp.
  [[nodiscard]] std::shared_ptr<const CatalogSnapshot> LatestSnapshotWithRyow(
      const Transaction* viewer_txn) const;

  // Lock-free (1 atomic acquire load) check returning `true` iff `viewer_txn`
  // reads a historical catalog snapshot predating the latest committed DDL
  // (`viewer_txn != nullptr && viewer_txn->read_ts() < latest_ddl_commit_ts_`).
  [[nodiscard]] bool IsHistoricalSnapshot(
      const Transaction* viewer_txn) const noexcept;

  // Verifies that `table_id` is write-compatible for `txn`:
  //   - `READ COMMITTED`: always `Status::Ok()`.
  //   - `REPEATABLE READ` / `SERIALIZABLE`: returns `40001
  //     SERIALIZATION_FAILURE` if `table_id` was dropped or had its
  //     `TableEpochPair::schema_epoch` bumped in `latest` strictly after
  //     `txn.read_ts()` (ignoring pure `replica_epoch` bumps).
  [[nodiscard]] Status CheckTableWriteCompatible(uint32_t table_id,
                                                 const Transaction& txn) const;

  // Registers the callback returning the oldest active transaction `read_ts`
  // (excluding an optional committing `txn_id`) used to prune obsolete front
  // entries from `committed_history_` on DDL commit. Defaults to `UINT64_MAX`
  // when unset so idle clusters retain strictly 1 snapshot.
  void SetOldestActiveReadTsCallback(std::function<uint64_t(uint64_t)> cb);

  // Reclaims obsolete historical snapshots from the front of
  // `committed_history_` whose successor is already `<= safe_gc_ts` (retaining
  // at least the latest committed snapshot). Called from background GC /
  // `VACUUM` alongside `DeferredDropQueue::Reclaim(safe_gc_ts)`.
  void PruneSnapshotHistory(uint64_t safe_gc_ts);

  // Returns the number of committed snapshots currently resident in
  // `committed_history_` (always `>= 1`).
  [[nodiscard]] size_t SnapshotHistorySize() const noexcept {
    return snapshot_history_size_.load(std::memory_order_acquire);
  }

  [[nodiscard]] uint64_t ddl_epoch(
      const Transaction* viewer_txn = nullptr) const noexcept;

  // Monotonic counter bumped strictly when a schema is created, renamed, or
  // dropped (unaffected by table, index, view, or sequence DDL).
  [[nodiscard]] uint64_t schema_ddl_epoch(
      const Transaction* viewer_txn = nullptr) const noexcept;

  // Returns the monotonic schema epoch for `table_id` (`0` if absent) in
  // `viewer_txn`'s visible snapshot (or latest committed when `nullptr`).
  [[nodiscard]] uint64_t GetTableSchemaEpoch(
      uint32_t table_id,
      const Transaction* viewer_txn = nullptr) const noexcept;

  // Returns the monotonic columnar-replica epoch for `table_id` (`0` if absent)
  // in `viewer_txn`'s visible snapshot (or latest committed when `nullptr`).
  [[nodiscard]] uint64_t GetTableReplicaEpoch(
      uint32_t table_id,
      const Transaction* viewer_txn = nullptr) const noexcept;
  [[nodiscard]] uint64_t GetTableTopologyEpoch(
      uint32_t table_id,
      const Transaction* viewer_txn = nullptr) const noexcept;
  [[nodiscard]] uint64_t GetTableStorageGenEpoch(
      uint32_t table_id,
      const Transaction* viewer_txn = nullptr) const noexcept;
  [[nodiscard]] uint64_t GetTableCaggEpoch(
      uint32_t table_id,
      const Transaction* viewer_txn = nullptr) const noexcept;

  // Returns sorted child partition `table_id`s attached to `parent_table_id`
  // (empty vector if absent or not partitioned).
  [[nodiscard]] std::vector<uint32_t> GetChildPartitionIds(
      uint32_t parent_table_id, const Transaction* viewer_txn = nullptr) const;

  // Returns the immutable derived `PartitionDirectory` for `parent_table_id`,
  // or `nullptr` if not a partitioned parent.
  [[nodiscard]] std::shared_ptr<const PartitionDirectory> GetPartitionDirectory(
      uint32_t parent_table_id, const Transaction* viewer_txn = nullptr) const;

  // Allocates the next strictly monotonic columnar replica ID, persisted
  // durably under `cf_sys["next_columnar_replica_id"]` so replica directory
  // names (`r_<replica_id>`) are never reused across restarts or aborts.
  // Allocates a strictly monotonic, crash-durable sidecar artifact ID shared
  // across columnar replicas and persistent HNSW vector indexes.
  [[nodiscard]] Result<uint64_t> AllocateSidecarArtifactId();

  // Compatibility alias forwarding to `AllocateSidecarArtifactId()`.
  [[nodiscard]] Result<uint64_t> AllocateColumnarReplicaId() {
    return AllocateSidecarArtifactId();
  }

  // Returns the monotonic schema epoch for `view_id` (`0` if absent) in
  // `viewer_txn`'s visible snapshot (or latest committed when `nullptr`).
  [[nodiscard]] uint64_t GetViewSchemaEpoch(
      uint32_t view_id, const Transaction* viewer_txn = nullptr) const noexcept;

  [[nodiscard]] MatviewEpochState GetMatviewEpochs(
      uint32_t matview_id,
      const Transaction* viewer_txn = nullptr) const noexcept;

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

  [[nodiscard]] Result<BackfillIndexReservation> AllocateIndexIdForBackfill(
      const CreateIndexRequest& req, Transaction* txn);

  [[nodiscard]] Result<IndexCatalogEntry> CommitIndexMetadataInTxn(
      const IndexCatalogEntry& new_index, Transaction* txn);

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
      Transaction* txn, const std::shared_ptr<const TableCatalogEntry>& updated,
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

  // --- Continuous Aggregate Materialized View DDL (Stage 3C) ---------------

  // Ensures reserved schema `pg_rocksql_internal` exists inside `txn`,
  // allocating a fresh `schema_id` lazily on the first Continuous Aggregate
  // creation without disturbing pre-existing user schema IDs.
  [[nodiscard]] Result<SchemaCatalogEntry> EnsureInternalSchemaInTxn(
      Transaction* txn);

  [[nodiscard]] Result<std::shared_ptr<const MaterializedViewCatalogEntry>>
  CreateMaterializedViewInTxn(const CreateMaterializedViewRequest& req,
                              Transaction* txn);

  [[nodiscard]] Result<std::shared_ptr<const MaterializedViewCatalogEntry>>
  AlterMaterializedViewInTxn(const AlterMaterializedViewRequest& req,
                             Transaction* txn);

  [[nodiscard]] Status RenameMaterializedViewInTxn(std::string_view schema,
                                                   std::string_view old_name,
                                                   std::string_view new_name,
                                                   Transaction* txn);

  [[nodiscard]] Status DropMaterializedViewInTxn(std::string_view schema,
                                                 std::string_view name,
                                                 bool if_exists, bool cascade,
                                                 Transaction* txn);

  // Atomically stages updated materialization progress (`is_populated`,
  // `has_materialized_watermark`, `materialized_watermark`,
  // `last_refresh_commit_ts`, `last_refresh_wall_us`) onto `txn`. Bumps ONLY
  // `mv.watermark_epoch` on commit.
  [[nodiscard]] Status UpdateMaterializedViewStateInTxn(
      const MaterializedViewCatalogEntry& updated, Transaction* txn);

  // --- Commit-Time Validation, Stamping & Atomic Publication ---------------

  [[nodiscard]] Status ValidateStageAndCommitDdl(
      uint64_t txn_id, uint64_t base_read_ts, bool is_snapshot_isolated,
      uint64_t effective_commit_ts,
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

  // 64-stripe leaf reader-writer lock replacing `std::shared_mutex` (which on
  // macOS `libc++` serializes concurrent readers on a single exclusive
  // `pthread_mutex_t`). Each stripe is `alignas(128)` so zero false sharing
  // occurs on both x86-64 (64B) and Apple Silicon (128B) cache lines.
  class alignas(128) StripedSnapshotLock {
   public:
    static constexpr size_t kNumStripes = 64;
    static constexpr size_t kStripeMask = kNumStripes - 1;

    class ReadGuard {
     public:
      explicit ReadGuard(const StripedSnapshotLock& lock,
                         uint64_t hint = 0) noexcept
          : mu_(lock.stripes_[StripeIndex(hint)].mu) {
        mu_.lock();
      }

      ~ReadGuard() { mu_.unlock(); }

      ReadGuard(const ReadGuard&) = delete;
      ReadGuard& operator=(const ReadGuard&) = delete;
      ReadGuard(ReadGuard&&) = delete;
      ReadGuard& operator=(ReadGuard&&) = delete;

 private:
      std::mutex& mu_;
    };

    class WriteGuard {
     public:
      explicit WriteGuard(const StripedSnapshotLock& lock) noexcept
          : lock_(lock) {
        for (size_t i = 0; i < kNumStripes; ++i) {
          lock_.stripes_[i].mu.lock();
        }
      }

      ~WriteGuard() {
        for (size_t i = kNumStripes; i-- > 0;) {
          lock_.stripes_[i].mu.unlock();
        }
      }

      WriteGuard(const WriteGuard&) = delete;
      WriteGuard& operator=(const WriteGuard&) = delete;
      WriteGuard(WriteGuard&&) = delete;
      WriteGuard& operator=(WriteGuard&&) = delete;

 private:
      const StripedSnapshotLock& lock_;
    };

 private:
    struct alignas(128) Stripe {
      mutable std::mutex mu;
    };

    [[nodiscard]] static size_t StripeIndex(uint64_t hint) noexcept {
      if (hint != 0) {
        return static_cast<size_t>((hint ^ (hint >> 6)) & kStripeMask);
      }
      const size_t tid_hash =
          std::hash<std::thread::id>{}(std::this_thread::get_id());
      return (tid_hash ^ (tid_hash >> 6) ^ (tid_hash >> 12)) & kStripeMask;
    }

    std::array<Stripe, kNumStripes> stripes_;
  };
  static_assert(alignof(StripedSnapshotLock) == 128);
  static_assert(sizeof(StripedSnapshotLock) ==
                StripedSnapshotLock::kNumStripes * 128);

 private:
  struct RyowCacheEntry {
    uint64_t meta_mutation_epoch = 0;
    uint64_t base_ddl_epoch = 0;
    uint64_t adopted_partition_epoch = 0;
    std::shared_ptr<const CatalogSnapshot> snapshot;
  };

  // Caller MUST hold `StripedSnapshotLock::ReadGuard` or `WriteGuard`.
  [[nodiscard]] const std::shared_ptr<const CatalogSnapshot>&
  SnapshotForReadTsLocked(uint64_t read_ts) const noexcept;

  // Caller MUST hold `StripedSnapshotLock::WriteGuard`.
  void PruneSnapshotHistoryLocked(uint64_t safe_gc_ts) noexcept;

  [[nodiscard]] uint64_t QuerySafeGcTsForCommit(uint64_t exclude_txn_id) const;

  [[nodiscard]] std::shared_ptr<const CatalogSnapshot> GetOrBuildRyowSnapshot(
      const std::shared_ptr<const CatalogSnapshot>& base,
      const std::shared_ptr<const CatalogSnapshot>& latest,
      const Transaction& txn) const;

  [[nodiscard]] std::shared_ptr<const CatalogSnapshot> BuildRyowSnapshot(
      const std::shared_ptr<const CatalogSnapshot>& base,
      const std::shared_ptr<const CatalogSnapshot>& latest,
      const Transaction& txn) const;

  RocksEngine* engine_ = nullptr;
  bool sync_wal_ = true;
  SequenceManager* seq_mgr_ = nullptr;
  StatsManager* stats_mgr_ = nullptr;
  DeferredDropQueue* drop_queue_ = nullptr;
  PaxSegmentLedger* pax_ledger_ = nullptr;

  StripedSnapshotLock snapshot_lock_;
  // Sorted strictly ascending by `commit_ts`; always non-empty with `back()`
  // holding the latest committed `CatalogSnapshot`.
  std::deque<VersionedCatalogSnapshot> committed_history_;
  std::atomic<uint64_t> latest_ddl_commit_ts_{0};
  std::atomic<size_t> snapshot_history_size_{1};
  std::atomic<uint64_t> ddl_epoch_{0};
  std::atomic<uint64_t> schema_ddl_epoch_{0};

  // Leaf mutex guarding `oldest_active_read_ts_fn_` installation/teardown;
  // never held while invoking the callback or nested inside `snapshot_lock_`.
  mutable std::mutex oldest_active_read_ts_mu_;
  std::function<uint64_t(uint64_t)> oldest_active_read_ts_fn_;

  // Leaf mutex guarding monotonic `next_columnar_replica_id_` persistence to
  // `cf_sys["next_columnar_replica_id"]`.
  mutable std::mutex replica_id_mu_;
  uint64_t next_columnar_replica_id_ = 1;

  // Mutex-guarded per-transaction RYOW snapshot cache (100% TSan-safe for
  // parallel worker threads sharing one uncommitted DDL `Transaction*`).
  mutable std::mutex ryow_cache_mu_;
  mutable ankerl::unordered_dense::map<uint64_t, RyowCacheEntry> ryow_cache_;
};

}  // namespace rocksql
