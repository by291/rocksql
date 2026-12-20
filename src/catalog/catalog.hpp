#pragma once

// =============================================================================
// catalog/catalog.hpp — Slim MVCC Protobuf Catalog Facade
// =============================================================================
//
// Facade coordinating RockSQL's four cohesive catalog subsystems:
//   - `CatalogStore`      (UDT `cf_meta` `0x03` Protobuf catalog definitions,
//                          immutable `ankerl::unordered_dense` snapshots,
//                          TSan-safe per-txn RYOW cache, transactional DDL)
//   - `SequenceManager`   (non-UDT `cf_sys` 64-chunk monotonic object-ID
//                          allocators, `_rowid` allocators, `SEQUENCE` runtime)
//   - `StatsManager`      (non-UDT `cf_sys` binary Protobuf `TableStats` &
//                          `AUTO-ANALYZE` committed mutation tracking)
//   - `DeferredDropQueue` (non-UDT `cf_sys` `gc_drop:<20-digit-id>` deferred
//                          physical `cf_data` / `cf_index` range reclamation)
//
// All DDL executes transactionally through `TxnWriteBuffer` + `TxnDdlJournal`
// and commits atomically with user data via `TxnManager::Commit(txn, catalog)`.
// Legacy non-transactional DDL, `TxnCatalogOverlay`, `CatalogCommitPlan`,
// `pending_ddl_barriers`, and `meta_seq_persist_mu_` have been removed.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "catalog/partition_directory.hpp"
#include "common/base/status.hpp"
#include "common/base/table_stats_delta.hpp"
#include "txn/txn_commit_participant.hpp"

namespace rocksql {

class Catalog;
struct CatalogSnapshot;
class CatalogStore;
class CatalogView;
class DeferredDropQueue;
class EngineTelemetryProvider;
class LockManager;
class PaxSegmentLedger;
class RocksEngine;
class SequenceManager;
class SessionActivity;
class SessionRegistry;
class SsiManager;
class StatsManager;
class StorageWriteBatch;
class Transaction;
class TxnDdlJournal;

// Explicit per-call catalog viewer context (zero thread-local session state).
//
// Empty `search_path` Semantics:
//   - `search_path` defaults to `DefaultSearchPath()` (`{"$user", "public"}`)
//     so omitted callers (e.g. unit tests reading committed metadata) get
//     standard PostgreSQL defaults.
//   - An explicitly empty `std::span<const std::string>{}` (e.g. from
//     `SET search_path = ''` or an empty `view->created_search_path`) is
//     preserved verbatim without falling back to `DefaultSearchPath()`,
//     preserving PostgreSQL's empty-path semantics (`current_schema() -> NULL`,
//     unqualified `CREATE TABLE -> 3F000`).
struct CatalogReadContext {
  [[nodiscard]] static const std::vector<std::string>&
  DefaultSearchPath() noexcept;

  // Active viewer transaction whose uncommitted `0x03` metadata writes and
  // `TxnDdlJournal` are overlaid onto the committed snapshot (`nullptr` =
  // committed global metadata only).
  Transaction* txn = nullptr;

  // Non-owning view of the session/view `search_path` list; caller must keep
  // the backing storage alive for the duration of the lookup.
  std::span<const std::string> search_path = DefaultSearchPath();

  // When true, read lookups resolve against the latest committed snapshot
  // overlaid with `txn`'s uncommitted `0x03` RYOW writes (ignoring
  // `txn->read_ts()`). Used strictly by pre-`BeginStatement()` `READ COMMITTED`
  // MDL target collection and MDL-cache validation before `txn->read_ts_` is
  // refreshed to the new statement timestamp.
  bool use_latest_committed = false;
};

class Catalog final : public TxnCommitParticipant {
 public:
  static constexpr int64_t kRowIdChunkSize = 1024;
  static constexpr int64_t kMinSeqChunkSteps = 256;

  static constexpr const char* kStatsKeyPrefix = "stats:";
  static constexpr const char* kSeqValKeyPrefix = "seq_val:";
  static constexpr const char* kSchemasInitializedKey =
      "meta:schemas_initialized";
  static constexpr const char* kNextTableIdKey = "seq:next_table_id";
  static constexpr const char* kNextIndexIdKey = "seq:next_index_id";
  static constexpr const char* kNextSeqIdKey = "seq:next_seq_id";
  static constexpr const char* kNextSchemaIdKey = "seq:next_schema_id";
  static constexpr const char* kNextViewIdKey = "seq:next_view_id";
  static constexpr const char* kNextMatviewIdKey = "seq:next_matview_id";
  static constexpr const char* kNextTypeIdKey = "seq:next_type_id";
  static constexpr const char* kNextStatIdKey = "seq:next_stat_id";
  static constexpr const char* kRowIdSeqKeyPrefix = "seq:rowid:";
  static constexpr const char* kGcDropKeyPrefix = "gc_drop:";
  static constexpr const char* kThawStagingKeyPrefix = "thaw_staging:";
  static constexpr const char* kNextColumnarReplicaIdKey =
      "next_columnar_replica_id";
  static constexpr const char* kDefaultSchema = "public";
  static constexpr const char* kPgCatalogSchema = "pg_catalog";
  static constexpr const char* kInternalSchemaName = "pg_rocksql_internal";
  static constexpr const char* kCurrentUserSchema = "rocksql";
  static constexpr const char* kHiddenRowIdColumnName = "_rowid";
  static constexpr uint32_t kPublicSchemaId = 1;
  static constexpr uint32_t kFirstUserTypeId = 20000;

  ~Catalog() override;

  Catalog(const Catalog&) = delete;
  Catalog& operator=(const Catalog&) = delete;
  Catalog(Catalog&&) = delete;
  Catalog& operator=(Catalog&&) = delete;

  // Loads all UDT `cf_meta` definitions and `cf_sys` subsystem state into
  // memory, bootstrapping `"public"` (`schema_id = 1`) on a fresh database.
  [[nodiscard]] static Result<std::unique_ptr<Catalog>> Load(
      RocksEngine* engine, bool sync_wal = true);

  // `TxnCommitParticipant` implementation invoked by `TxnManager::Commit()`.
  [[nodiscard]] Status ValidateStageAndCommitDdl(
      uint64_t txn_id, uint64_t base_read_ts, bool is_snapshot_isolated,
      uint64_t effective_commit_ts,
      const std::vector<StagedMetaWrite>& meta_writes,
      const TxnDdlJournal& ddl_journal, StorageWriteBatch* batch,
      bool* has_surviving_ddl_writes_out,
      const std::function<Status(bool has_surviving_ddl_writes)>&
          write_and_publish_fn) override;

  // Live observability hooks for virtual `pg_catalog` views.
  void SetSessionRegistry(SessionRegistry* registry) noexcept {
    session_registry_ = registry;
  }
  [[nodiscard]] SessionRegistry* session_registry() const noexcept {
    return session_registry_;
  }

  void SetLockManager(LockManager* lock_manager) noexcept {
    lock_manager_ = lock_manager;
  }
  [[nodiscard]] LockManager* lock_manager() const noexcept {
    return lock_manager_;
  }

  void SetSsiManager(SsiManager* ssi_manager) noexcept {
    ssi_manager_ = ssi_manager;
  }
  [[nodiscard]] SsiManager* ssi_manager() const noexcept {
    return ssi_manager_;
  }

  void SetTelemetryProvider(EngineTelemetryProvider* provider) noexcept {
    telemetry_provider_ = provider;
  }
  [[nodiscard]] EngineTelemetryProvider* telemetry_provider() const noexcept {
    return telemetry_provider_;
  }

  // Evicts any cached RYOW snapshot owned by an aborted DDL transaction.
  void OnTxnAborted(uint64_t txn_id) noexcept;

  // Wires the callback returning the oldest active transaction `read_ts`
  // (excluding an optional committing `txn_id`) used to prune obsolete front
  // entries from `CatalogStore::committed_history_` on DDL commit.
  void SetOldestActiveReadTsCallback(std::function<uint64_t(uint64_t)> cb);

  // Reclaims obsolete historical snapshots from `committed_history_` whose
  // successor already satisfies `commit_ts <= safe_gc_ts` (retaining at least
  // the latest committed snapshot). Invoked from `Database::RunVacuumBody()`.
  void PruneSnapshotHistory(uint64_t safe_gc_ts);

  // Observability helpers for MVCC snapshot history and RYOW cache sizing.
  [[nodiscard]] size_t SnapshotHistorySize() const noexcept;
  [[nodiscard]] size_t RyowCacheSize() const noexcept;

  // Lock-free check returning `true` iff `viewer_txn` reads a historical
  // catalog snapshot predating the latest committed DDL (`read_ts <
  // latest_ddl_commit_ts`).
  [[nodiscard]] bool IsHistoricalSnapshot(
      const Transaction* viewer_txn) const noexcept;

  // Returns the latest committed `CatalogSnapshot` overlaid with `viewer_txn`'s
  // uncommitted `0x03` RYOW writes (ignoring `viewer_txn->read_ts()`).
  [[nodiscard]] std::shared_ptr<const CatalogSnapshot> LatestSnapshotWithRyow(
      const Transaction* viewer_txn) const;

  // Verifies that `table_id` has not undergone a schema change or `DROP` in
  // `latest` strictly after `txn.read_ts()` for non-`READ_COMMITTED`
  // transactions (`40001 SERIALIZATION_FAILURE` on conflict).
  [[nodiscard]] Status CheckTableWriteCompatible(uint32_t table_id,
                                                 const Transaction& txn) const;

  // --- Deferred Physical Drop Queue ----------------------------------------

  [[nodiscard]] static std::string GcDropMetaKey(uint64_t drop_id);

  void SetSidecarDropCallback(std::function<void(SidecarKind, uint64_t)> cb);
  [[nodiscard]] Result<ReclaimedDropResult> ReclaimDeferredDrops(
      uint64_t safe_gc_ts);
  [[nodiscard]] size_t PendingDeferredDropCount() const;
  [[nodiscard]] bool HasReclaimableDeferredDrops(uint64_t safe_gc_ts) const;

  // --- Transactional DDL Staging (`0x03` UDT `cf_meta` + `TxnDdlJournal`) ---

  [[nodiscard]] Result<std::shared_ptr<const TableCatalogEntry>>
  CreateTableInTxn(const CreateTableRequest& req, Transaction* txn);

  [[nodiscard]] Status DropTableInTxn(std::string_view schema,
                                      std::string_view name, bool if_exists,
                                      Transaction* txn);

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

  [[nodiscard]] Status StageTableMutationInTxn(
      Transaction* txn, const std::shared_ptr<const TableCatalogEntry>& updated,
      const TableOverlayMutationFlags& flags);

  [[nodiscard]] Result<uint32_t> AllocateIndexId();
  [[nodiscard]] Result<uint32_t> AllocateStorageId();
  [[nodiscard]] Result<uint64_t> AllocateSidecarArtifactId();
  [[nodiscard]] Result<uint64_t> AllocateColumnarReplicaId();
  [[nodiscard]] Result<uint64_t> AllocatePaxSegmentId();

  [[nodiscard]] std::pair<uint64_t, uint64_t> GetColdPatchCounters(
      uint32_t table_id) const noexcept;
  void ResetColdPatchCounters(uint32_t table_id, uint64_t initial_writes = 0,
                              uint64_t initial_bytes = 0);
  void SubtractColdPatchCounters(uint32_t table_id, uint64_t sub_writes,
                                 uint64_t sub_bytes) noexcept;
  [[nodiscard]] uint64_t GetFirstStageWriteSteadyNs(
      uint32_t table_id) const noexcept;
  void SeedStageWriteIfUnset(uint32_t table_id, uint64_t writes,
                             uint64_t now_steady_ns);

  // Returns the latest committed active physical `storage_id` for `table_id`
  // (bypassing any older transaction snapshot). Returns `0` if `table_id` is
  // not committed (e.g., created uncommitted in the current transaction).
  [[nodiscard]] uint32_t CurrentActiveStorageId(
      uint32_t table_id) const noexcept;

  [[nodiscard]] Status DropOwnedSequenceInTxn(uint32_t seq_id,
                                              Transaction* txn);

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

  [[nodiscard]] Status UpdateMaterializedViewStateInTxn(
      const MaterializedViewCatalogEntry& updated, Transaction* txn);

  // Constructs a zero-allocation `CatalogView` binding this `Catalog` to an
  // explicit `(txn, search_path)` viewer context.
  [[nodiscard]] CatalogView View(
      Transaction* txn = nullptr,
      std::span<const std::string> search_path =
          CatalogReadContext::DefaultSearchPath()) const noexcept;

  // --- Snapshot Compatibility & Foreign-Key Helpers ------------------------

  [[nodiscard]] Result<bool> HasPostSnapshotCommittedWrites(
      uint32_t table_id, const Transaction& txn) const;

  [[nodiscard]] std::vector<std::pair<std::shared_ptr<const TableCatalogEntry>,
                                      ForeignKeyConstraintDef>>
  ListReferencingForeignKeys(uint32_t parent_table_id,
                             CatalogReadContext ctx = {}) const;

  [[nodiscard]] static bool HasCoveringUniqueKey(
      const TableCatalogEntry& table, const std::vector<uint32_t>& ref_col_ids,
      uint32_t excluded_index_id = 0, bool exclude_pk = false) noexcept;

  [[nodiscard]] static Status CheckTableSnapshotCompatible(
      const TableCatalogEntry& table, const Transaction& txn);

  // --- Read Lookups (Explicit Viewer Context via `CatalogReadContext`) -----

  [[nodiscard]] Result<std::shared_ptr<const TableCatalogEntry>> GetTable(
      std::string_view schema, std::string_view name,
      CatalogReadContext ctx = {}) const;
  [[nodiscard]] Result<std::shared_ptr<const TableCatalogEntry>> GetTableById(
      uint32_t table_id, CatalogReadContext ctx = {}) const;
  [[nodiscard]] std::vector<std::shared_ptr<const TableCatalogEntry>>
  ListTables(CatalogReadContext ctx = {}) const;

  [[nodiscard]] Result<IndexCatalogEntry> GetIndex(
      std::string_view schema, std::string_view index_name,
      CatalogReadContext ctx = {}) const;

  [[nodiscard]] Result<SequenceCatalogEntry> GetSequence(
      std::string_view schema, std::string_view seq_name,
      CatalogReadContext ctx = {}) const;
  [[nodiscard]] Result<SequenceCatalogEntry> GetSequenceById(
      uint32_t seq_id, CatalogReadContext ctx = {}) const;
  [[nodiscard]] std::vector<SequenceCatalogEntry> ListSequences(
      CatalogReadContext ctx = {}) const;
  [[nodiscard]] std::vector<SequenceCatalogEntry> ListOwnedSequences(
      uint32_t table_id, CatalogReadContext ctx = {}) const;

  [[nodiscard]] bool RelationNameExists(std::string_view schema,
                                        std::string_view name,
                                        CatalogReadContext ctx = {}) const;

  [[nodiscard]] Result<ResolvedExtendedStat> GetExtendedStat(
      std::string_view schema_name, std::string_view stat_name,
      CatalogReadContext ctx = {}) const;
  [[nodiscard]] Result<ResolvedExtendedStat> ResolveExtendedStat(
      std::string_view schema_name, std::string_view stat_name,
      CatalogReadContext ctx = {}) const;
  [[nodiscard]] std::vector<ResolvedExtendedStat> ListExtendedStats(
      CatalogReadContext ctx = {}) const;
  [[nodiscard]] std::vector<std::shared_ptr<const TableCatalogEntry>>
  ListTablesWithExtendedStatsInSchema(std::string_view schema_name,
                                      CatalogReadContext ctx = {}) const;
  [[nodiscard]] std::string SynthesizeAnonymousStatName(
      std::string_view schema_name, std::string_view table_name,
      const std::vector<std::string>& col_names,
      CatalogReadContext ctx = {}) const;

  [[nodiscard]] std::vector<std::string> ResolveEffectiveSearchPath(
      bool prepend_implicit_pg_catalog = false,
      CatalogReadContext ctx = {}) const;
  [[nodiscard]] Result<std::string> ResolveCreationSchema(
      std::string_view explicit_schema, CatalogReadContext ctx = {}) const;
  [[nodiscard]] Result<ResolvedRelation> ResolveRelation(
      std::string_view explicit_schema, std::string_view name,
      CatalogReadContext ctx = {}) const;

  [[nodiscard]] Result<std::shared_ptr<const TableCatalogEntry>> ResolveTable(
      std::string_view explicit_schema, std::string_view name,
      CatalogReadContext ctx = {}) const;
  [[nodiscard]] Result<std::shared_ptr<const ViewCatalogEntry>> ResolveView(
      std::string_view explicit_schema, std::string_view name,
      CatalogReadContext ctx = {}) const;
  [[nodiscard]] Result<std::shared_ptr<const MaterializedViewCatalogEntry>>
  ResolveMaterializedView(std::string_view explicit_schema,
                          std::string_view name,
                          CatalogReadContext ctx = {}) const;
  [[nodiscard]] Result<SequenceCatalogEntry> ResolveSequence(
      std::string_view explicit_schema, std::string_view name,
      CatalogReadContext ctx = {}) const;
  [[nodiscard]] Result<IndexCatalogEntry> ResolveIndex(
      std::string_view explicit_schema, std::string_view index_name,
      CatalogReadContext ctx = {}) const;

  [[nodiscard]] Result<SchemaCatalogEntry> GetSchema(
      std::string_view schema_name, CatalogReadContext ctx = {}) const;
  [[nodiscard]] bool SchemaExists(std::string_view schema_name,
                                  CatalogReadContext ctx = {}) const;
  [[nodiscard]] std::optional<int64_t> GetSchemaOid(
      std::string_view schema_name, CatalogReadContext ctx = {}) const;
  [[nodiscard]] std::vector<SchemaCatalogEntry> ListSchemas(
      CatalogReadContext ctx = {}) const;

  [[nodiscard]] Result<std::shared_ptr<const ViewCatalogEntry>> GetView(
      std::string_view schema, std::string_view name,
      CatalogReadContext ctx = {}) const;
  [[nodiscard]] Result<std::shared_ptr<const ViewCatalogEntry>> GetViewById(
      uint32_t view_id, CatalogReadContext ctx = {}) const;
  [[nodiscard]] std::vector<std::shared_ptr<const ViewCatalogEntry>> ListViews(
      CatalogReadContext ctx = {}) const;

  [[nodiscard]] std::vector<std::shared_ptr<const ViewCatalogEntry>>
  ListViewsInSchema(std::string_view schema, CatalogReadContext ctx = {}) const;
  [[nodiscard]] std::vector<std::shared_ptr<const TableCatalogEntry>>
  ListTablesInSchema(std::string_view schema,
                     CatalogReadContext ctx = {}) const;
  [[nodiscard]] std::vector<SequenceCatalogEntry> ListSequencesInSchema(
      std::string_view schema, CatalogReadContext ctx = {}) const;

  [[nodiscard]] std::vector<std::shared_ptr<const ViewCatalogEntry>>
  ListDependentViewsOfTable(uint32_t table_id,
                            CatalogReadContext ctx = {}) const;
  [[nodiscard]] std::vector<std::shared_ptr<const ViewCatalogEntry>>
  ListDependentViewsOfTableColumn(uint32_t table_id, uint32_t col_id,
                                  CatalogReadContext ctx = {}) const;
  [[nodiscard]] std::vector<std::shared_ptr<const ViewCatalogEntry>>
  ListDependentViewsOfView(uint32_t view_id, CatalogReadContext ctx = {}) const;
  [[nodiscard]] std::vector<std::shared_ptr<const ViewCatalogEntry>>
  ListDependentViewsOfMatview(uint32_t matview_id,
                              CatalogReadContext ctx = {}) const;
  [[nodiscard]] std::vector<std::shared_ptr<const ViewCatalogEntry>>
  ListViewsDependingOnSchema(std::string_view schema,
                             CatalogReadContext ctx = {}) const;

  // --- Continuous Aggregate Materialized View Read Lookups -----------------

  [[nodiscard]] Result<std::shared_ptr<const MaterializedViewCatalogEntry>>
  GetMaterializedView(std::string_view schema, std::string_view name,
                      CatalogReadContext ctx = {}) const;
  [[nodiscard]] Result<std::shared_ptr<const MaterializedViewCatalogEntry>>
  GetMaterializedViewById(uint32_t matview_id,
                          CatalogReadContext ctx = {}) const;
  [[nodiscard]] std::vector<std::shared_ptr<const MaterializedViewCatalogEntry>>
  ListMaterializedViews(CatalogReadContext ctx = {}) const;
  [[nodiscard]] std::vector<std::shared_ptr<const MaterializedViewCatalogEntry>>
  ListMaterializedViewsInSchema(std::string_view schema,
                                CatalogReadContext ctx = {}) const;
  [[nodiscard]] std::vector<std::shared_ptr<const MaterializedViewCatalogEntry>>
  ListDependentMatviewsOfTable(uint32_t table_id,
                               CatalogReadContext ctx = {}) const;
  [[nodiscard]] std::vector<std::shared_ptr<const MaterializedViewCatalogEntry>>
  ListDependentMatviewsOfTableColumn(uint32_t table_id, uint32_t col_id,
                                     CatalogReadContext ctx = {}) const;
  // O(1) hot-path lookup returning all Continuous Aggregates tracking mutations
  // on `table_id` (and `parent_table_id` when `table_id` is a child partition).
  [[nodiscard]] std::vector<std::shared_ptr<const MaterializedViewCatalogEntry>>
  GetDependentCaggsForTable(uint32_t table_id, uint32_t parent_table_id = 0,
                            CatalogReadContext ctx = {}) const;
  [[nodiscard]] std::shared_ptr<const MaterializedViewCatalogEntry>
  GetMatviewByBackingTableId(uint32_t backing_table_id,
                             CatalogReadContext ctx = {}) const;

  // Computes the transitive closure of views depending on `seed_views`
  // (including `seed_views` themselves) in reverse topological order (dependent
  // outer views strictly before the inner views they reference) so cascading
  // drops satisfy `DropViewInTxn`'s defense-in-depth `RESTRICT` check.
  [[nodiscard]] std::vector<std::shared_ptr<const ViewCatalogEntry>>
  CollectTransitiveDependentViewsReverseTopo(
      std::span<const std::shared_ptr<const ViewCatalogEntry>> seed_views,
      CatalogReadContext ctx = {}) const;

  [[nodiscard]] Result<std::shared_ptr<const CompositeTypeEntry>>
  ResolveCompositeType(std::string_view explicit_schema,
                       std::string_view type_name,
                       CatalogReadContext ctx = {}) const;
  [[nodiscard]] Result<std::shared_ptr<const CompositeTypeEntry>>
  GetCompositeType(std::string_view schema, std::string_view type_name,
                   CatalogReadContext ctx = {}) const;
  [[nodiscard]] Result<std::shared_ptr<const CompositeTypeEntry>>
  GetCompositeTypeByOid(uint32_t type_id, CatalogReadContext ctx = {}) const;
  [[nodiscard]] std::vector<std::shared_ptr<const CompositeTypeEntry>>
  ListCompositeTypes(CatalogReadContext ctx = {}) const;
  [[nodiscard]] std::vector<std::shared_ptr<const CompositeTypeEntry>>
  ListCompositeTypesInSchema(std::string_view schema,
                             CatalogReadContext ctx = {}) const;

  // --- Optimizer Statistics & AUTO-ANALYZE ---------------------------------

  [[nodiscard]] Status UpdateTableStats(
      const TableStats& stats,
      std::optional<uint64_t> analyzed_at_mods = std::nullopt,
      bool force_bump_version = true, Transaction* txn = nullptr,
      std::optional<uint64_t> analyzed_read_ts = std::nullopt);

  [[nodiscard]] std::shared_ptr<const TableStats> GetTableStats(
      uint32_t table_id, const Transaction* txn = nullptr) const;

  [[nodiscard]] LiveTableStatsView GetLiveTableStats(
      uint32_t table_id, const Transaction* txn = nullptr) const;

  void BeginAnalyze(uint32_t table_id);
  void AbortAnalyze(uint32_t table_id) noexcept;
  [[nodiscard]] Status FlushDirtyMutationCounters();

  void RecordCommittedTableMutations(
      const std::unordered_map<uint32_t, TableCommitStatsDelta>& deltas);
  [[nodiscard]] uint64_t SnapshotTableModificationCount(
      uint32_t table_id) const noexcept;
  [[nodiscard]] uint64_t GetTablePendingModifications(
      uint32_t table_id) const noexcept;
  void ResetTableMutations(uint32_t table_id) noexcept;
  void EraseTableMutations(uint32_t table_id) noexcept;
  [[nodiscard]] std::vector<uint32_t> GetTablesDueForAutoAnalyze(
      uint64_t threshold, double scale_factor) const;

  [[nodiscard]] uint64_t ddl_epoch(
      const Transaction* viewer_txn = nullptr) const noexcept;
  [[nodiscard]] uint64_t schema_ddl_epoch(
      const Transaction* viewer_txn = nullptr) const noexcept;
  [[nodiscard]] uint64_t GetTableSchemaEpoch(
      uint32_t table_id,
      const Transaction* viewer_txn = nullptr) const noexcept;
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

  // Partition topology lookup helpers (Stage 1A).
  [[nodiscard]] std::vector<uint32_t> GetChildPartitionIds(
      uint32_t parent_table_id, const Transaction* viewer_txn = nullptr) const;
  [[nodiscard]] std::shared_ptr<const PartitionDirectory> GetPartitionDirectory(
      uint32_t parent_table_id, const Transaction* viewer_txn = nullptr) const;
  [[nodiscard]] uint64_t GetViewSchemaEpoch(
      uint32_t view_id, const Transaction* viewer_txn = nullptr) const noexcept;
  [[nodiscard]] MatviewEpochState GetMatviewEpochs(
      uint32_t matview_id,
      const Transaction* viewer_txn = nullptr) const noexcept;
  [[nodiscard]] uint64_t GetTableStatsVersion(uint32_t table_id) const noexcept;

  // --- Sequence Runtime & `_rowid` Allocation ------------------------------

  [[nodiscard]] Result<int64_t> NextVal(uint32_t seq_id,
                                        Transaction* txn = nullptr);
  [[nodiscard]] Status SetVal(uint32_t seq_id, int64_t val,
                              bool is_called = true,
                              Transaction* txn = nullptr);
  [[nodiscard]] Result<int64_t> AllocateRowId(uint32_t table_id,
                                              Transaction* txn = nullptr);

  // Allocates a contiguous monotonic range `[base, base + count)` of hidden
  // `_rowid`s in a single batched `SequenceManager` operation (returning `base`,
  // or `0` when `count == 0`).
  [[nodiscard]] Result<int64_t> AllocateRowIdRange(uint32_t table_id,
                                                   uint64_t count,
                                                   Transaction* txn = nullptr);

  // Direct subsystem accessors for targeted component tests.
  [[nodiscard]] SequenceManager* sequence_manager() const noexcept {
    return seq_mgr_.get();
  }
  [[nodiscard]] StatsManager* stats_manager() const noexcept {
    return stats_mgr_.get();
  }
  [[nodiscard]] DeferredDropQueue* deferred_drop_queue() const noexcept {
    return drop_queue_.get();
  }
  [[nodiscard]] PaxSegmentLedger* pax_segment_ledger() const noexcept {
    return pax_ledger_.get();
  }
  [[nodiscard]] CatalogStore* store() const noexcept { return store_.get(); }

 private:
  Catalog(RocksEngine* engine, bool sync_wal);

  [[nodiscard]] std::shared_ptr<const CatalogSnapshot> SnapshotForContext(
      CatalogReadContext ctx) const;
  [[nodiscard]] bool IsTableStatsVisibleForTxn(
      uint32_t table_id, const Transaction* viewer_txn) const;

  std::unique_ptr<SequenceManager> seq_mgr_;
  std::unique_ptr<StatsManager> stats_mgr_;
  std::unique_ptr<DeferredDropQueue> drop_queue_;
  std::unique_ptr<PaxSegmentLedger> pax_ledger_;
  std::unique_ptr<CatalogStore> store_;

  SessionRegistry* session_registry_ = nullptr;
  LockManager* lock_manager_ = nullptr;
  SsiManager* ssi_manager_ = nullptr;
  EngineTelemetryProvider* telemetry_provider_ = nullptr;
};

// Lightweight, zero-allocation value handle binding a `Catalog` to an explicit
// `(Transaction*, search_path)` viewer context.
//
// Construction from `const Catalog*` is deliberately `explicit` so production
// code paths (Binder, Planner, Optimizer, MDL, DDL, virtual `pg_catalog`
// scans) cannot accidentally drop an active transaction or session
// `search_path` via implicit pointer conversion.
//
// Lifetime: non-owning; the caller must keep `*catalog_`, `*txn_` (if non-null),
// and the `search_path_` backing container alive across all lookups on this
// view.
class CatalogView {
 public:
  CatalogView() = default;

  explicit CatalogView(const Catalog* catalog, Transaction* txn = nullptr,
                       std::span<const std::string> search_path =
                           CatalogReadContext::DefaultSearchPath(),
                       bool use_latest_committed = false) noexcept
      : catalog_(catalog),
        txn_(txn),
        search_path_(search_path),
        use_latest_committed_(use_latest_committed) {}

  [[nodiscard]] const Catalog* catalog() const noexcept { return catalog_; }
  [[nodiscard]] Transaction* txn() const noexcept { return txn_; }
  [[nodiscard]] std::span<const std::string> search_path() const noexcept {
    return search_path_;
  }
  [[nodiscard]] bool use_latest_committed() const noexcept {
    return use_latest_committed_;
  }
  [[nodiscard]] CatalogReadContext read_ctx() const noexcept {
    return CatalogReadContext{txn_, search_path_, use_latest_committed_};
  }
  [[nodiscard]] explicit operator bool() const noexcept {
    return catalog_ != nullptr;
  }

  // Returns a derived view sharing `catalog_`, `txn_`, and
  // `use_latest_committed_` with an overridden `search_path` (e.g. view
  // expansion using `view->created_search_path`; an empty span explicitly
  // preserves PostgreSQL empty-path semantics).
  [[nodiscard]] CatalogView WithSearchPath(
      std::span<const std::string> override_path) const noexcept {
    return CatalogView(catalog_, txn_, override_path, use_latest_committed_);
  }

  // Returns a derived view sharing `catalog_` and `search_path_` with a
  // different viewer transaction (clearing `use_latest_committed_` when
  // switching to an explicit transaction snapshot or `nullptr`).
  [[nodiscard]] CatalogView WithTxn(Transaction* override_txn) const noexcept {
    return CatalogView(catalog_, override_txn, search_path_,
                       /*use_latest_committed=*/false);
  }

  // Returns a derived view reading the latest committed catalog plus `txn_`'s
  // uncommitted RYOW writes (ignoring `txn_->read_ts()`).
  [[nodiscard]] CatalogView WithLatestCommitted() const noexcept {
    return CatalogView(catalog_, txn_, search_path_,
                       /*use_latest_committed=*/true);
  }

  // --- Forwarding Read Lookups (Zero-Overhead Delegation) ------------------

  [[nodiscard]] std::vector<std::pair<std::shared_ptr<const TableCatalogEntry>,
                                      ForeignKeyConstraintDef>>
  ListReferencingForeignKeys(uint32_t parent_table_id) const {
    return catalog_->ListReferencingForeignKeys(parent_table_id, read_ctx());
  }

  [[nodiscard]] Result<std::shared_ptr<const TableCatalogEntry>> GetTable(
      std::string_view schema, std::string_view name) const {
    return catalog_->GetTable(schema, name, read_ctx());
  }
  [[nodiscard]] Result<std::shared_ptr<const TableCatalogEntry>> GetTableById(
      uint32_t table_id) const {
    return catalog_->GetTableById(table_id, read_ctx());
  }
  [[nodiscard]] std::vector<std::shared_ptr<const TableCatalogEntry>>
  ListTables() const {
    return catalog_->ListTables(read_ctx());
  }

  [[nodiscard]] Result<IndexCatalogEntry> GetIndex(
      std::string_view schema, std::string_view index_name) const {
    return catalog_->GetIndex(schema, index_name, read_ctx());
  }

  [[nodiscard]] Result<SequenceCatalogEntry> GetSequence(
      std::string_view schema, std::string_view seq_name) const {
    return catalog_->GetSequence(schema, seq_name, read_ctx());
  }
  [[nodiscard]] Result<SequenceCatalogEntry> GetSequenceById(
      uint32_t seq_id) const {
    return catalog_->GetSequenceById(seq_id, read_ctx());
  }
  [[nodiscard]] std::vector<SequenceCatalogEntry> ListSequences() const {
    return catalog_->ListSequences(read_ctx());
  }
  [[nodiscard]] std::vector<SequenceCatalogEntry> ListOwnedSequences(
      uint32_t table_id) const {
    return catalog_->ListOwnedSequences(table_id, read_ctx());
  }

  [[nodiscard]] bool RelationNameExists(std::string_view schema,
                                        std::string_view name) const {
    return catalog_->RelationNameExists(schema, name, read_ctx());
  }

  [[nodiscard]] Result<ResolvedExtendedStat> GetExtendedStat(
      std::string_view schema_name, std::string_view stat_name) const {
    return catalog_->GetExtendedStat(schema_name, stat_name, read_ctx());
  }
  [[nodiscard]] Result<ResolvedExtendedStat> ResolveExtendedStat(
      std::string_view schema_name, std::string_view stat_name) const {
    return catalog_->ResolveExtendedStat(schema_name, stat_name, read_ctx());
  }
  [[nodiscard]] std::vector<ResolvedExtendedStat> ListExtendedStats() const {
    return catalog_->ListExtendedStats(read_ctx());
  }
  [[nodiscard]] std::vector<std::shared_ptr<const TableCatalogEntry>>
  ListTablesWithExtendedStatsInSchema(std::string_view schema_name) const {
    return catalog_->ListTablesWithExtendedStatsInSchema(schema_name,
                                                         read_ctx());
  }
  [[nodiscard]] std::string SynthesizeAnonymousStatName(
      std::string_view schema_name, std::string_view table_name,
      const std::vector<std::string>& col_names) const {
    return catalog_->SynthesizeAnonymousStatName(schema_name, table_name,
                                                 col_names, read_ctx());
  }

  [[nodiscard]] std::vector<std::string> ResolveEffectiveSearchPath(
      bool prepend_implicit_pg_catalog = false) const {
    return catalog_->ResolveEffectiveSearchPath(prepend_implicit_pg_catalog,
                                                read_ctx());
  }
  [[nodiscard]] Result<std::string> ResolveCreationSchema(
      std::string_view explicit_schema) const {
    return catalog_->ResolveCreationSchema(explicit_schema, read_ctx());
  }
  [[nodiscard]] Result<ResolvedRelation> ResolveRelation(
      std::string_view explicit_schema, std::string_view name) const {
    return catalog_->ResolveRelation(explicit_schema, name, read_ctx());
  }

  [[nodiscard]] Result<std::shared_ptr<const TableCatalogEntry>> ResolveTable(
      std::string_view explicit_schema, std::string_view name) const {
    return catalog_->ResolveTable(explicit_schema, name, read_ctx());
  }
  [[nodiscard]] Result<std::shared_ptr<const ViewCatalogEntry>> ResolveView(
      std::string_view explicit_schema, std::string_view name) const {
    return catalog_->ResolveView(explicit_schema, name, read_ctx());
  }
  [[nodiscard]] Result<std::shared_ptr<const MaterializedViewCatalogEntry>>
  ResolveMaterializedView(std::string_view explicit_schema,
                          std::string_view name) const {
    return catalog_->ResolveMaterializedView(explicit_schema, name, read_ctx());
  }
  [[nodiscard]] Result<SequenceCatalogEntry> ResolveSequence(
      std::string_view explicit_schema, std::string_view name) const {
    return catalog_->ResolveSequence(explicit_schema, name, read_ctx());
  }
  [[nodiscard]] Result<IndexCatalogEntry> ResolveIndex(
      std::string_view explicit_schema, std::string_view index_name) const {
    return catalog_->ResolveIndex(explicit_schema, index_name, read_ctx());
  }

  [[nodiscard]] Result<SchemaCatalogEntry> GetSchema(
      std::string_view schema_name) const {
    return catalog_->GetSchema(schema_name, read_ctx());
  }
  [[nodiscard]] bool SchemaExists(std::string_view schema_name) const {
    return catalog_->SchemaExists(schema_name, read_ctx());
  }
  [[nodiscard]] std::optional<int64_t> GetSchemaOid(
      std::string_view schema_name) const {
    return catalog_->GetSchemaOid(schema_name, read_ctx());
  }
  [[nodiscard]] std::vector<SchemaCatalogEntry> ListSchemas() const {
    return catalog_->ListSchemas(read_ctx());
  }

  [[nodiscard]] Result<std::shared_ptr<const ViewCatalogEntry>> GetView(
      std::string_view schema, std::string_view name) const {
    return catalog_->GetView(schema, name, read_ctx());
  }
  [[nodiscard]] Result<std::shared_ptr<const ViewCatalogEntry>> GetViewById(
      uint32_t view_id) const {
    return catalog_->GetViewById(view_id, read_ctx());
  }
  [[nodiscard]] std::vector<std::shared_ptr<const ViewCatalogEntry>> ListViews()
      const {
    return catalog_->ListViews(read_ctx());
  }

  [[nodiscard]] std::vector<std::shared_ptr<const ViewCatalogEntry>>
  ListViewsInSchema(std::string_view schema) const {
    return catalog_->ListViewsInSchema(schema, read_ctx());
  }
  [[nodiscard]] std::vector<std::shared_ptr<const TableCatalogEntry>>
  ListTablesInSchema(std::string_view schema) const {
    return catalog_->ListTablesInSchema(schema, read_ctx());
  }
  [[nodiscard]] std::vector<SequenceCatalogEntry> ListSequencesInSchema(
      std::string_view schema) const {
    return catalog_->ListSequencesInSchema(schema, read_ctx());
  }

  [[nodiscard]] std::vector<std::shared_ptr<const ViewCatalogEntry>>
  ListDependentViewsOfTable(uint32_t table_id) const {
    return catalog_->ListDependentViewsOfTable(table_id, read_ctx());
  }
  [[nodiscard]] std::vector<std::shared_ptr<const ViewCatalogEntry>>
  ListDependentViewsOfTableColumn(uint32_t table_id, uint32_t col_id) const {
    return catalog_->ListDependentViewsOfTableColumn(table_id, col_id,
                                                     read_ctx());
  }
  [[nodiscard]] std::vector<std::shared_ptr<const ViewCatalogEntry>>
  ListDependentViewsOfView(uint32_t view_id) const {
    return catalog_->ListDependentViewsOfView(view_id, read_ctx());
  }
  [[nodiscard]] std::vector<std::shared_ptr<const ViewCatalogEntry>>
  ListDependentViewsOfMatview(uint32_t matview_id) const {
    return catalog_->ListDependentViewsOfMatview(matview_id, read_ctx());
  }
  [[nodiscard]] std::vector<std::shared_ptr<const ViewCatalogEntry>>
  ListViewsDependingOnSchema(std::string_view schema) const {
    return catalog_->ListViewsDependingOnSchema(schema, read_ctx());
  }

  [[nodiscard]] Result<std::shared_ptr<const MaterializedViewCatalogEntry>>
  GetMaterializedView(std::string_view schema, std::string_view name) const {
    return catalog_->GetMaterializedView(schema, name, read_ctx());
  }
  [[nodiscard]] Result<std::shared_ptr<const MaterializedViewCatalogEntry>>
  GetMaterializedViewById(uint32_t matview_id) const {
    return catalog_->GetMaterializedViewById(matview_id, read_ctx());
  }
  [[nodiscard]] std::vector<std::shared_ptr<const MaterializedViewCatalogEntry>>
  ListMaterializedViews() const {
    return catalog_->ListMaterializedViews(read_ctx());
  }
  [[nodiscard]] std::vector<std::shared_ptr<const MaterializedViewCatalogEntry>>
  ListMaterializedViewsInSchema(std::string_view schema) const {
    return catalog_->ListMaterializedViewsInSchema(schema, read_ctx());
  }
  [[nodiscard]] std::vector<std::shared_ptr<const MaterializedViewCatalogEntry>>
  ListDependentMatviewsOfTable(uint32_t table_id) const {
    return catalog_->ListDependentMatviewsOfTable(table_id, read_ctx());
  }
  [[nodiscard]] std::vector<std::shared_ptr<const MaterializedViewCatalogEntry>>
  ListDependentMatviewsOfTableColumn(uint32_t table_id, uint32_t col_id) const {
    return catalog_->ListDependentMatviewsOfTableColumn(table_id, col_id,
                                                        read_ctx());
  }
  [[nodiscard]] std::vector<std::shared_ptr<const MaterializedViewCatalogEntry>>
  GetDependentCaggsForTable(uint32_t table_id,
                            uint32_t parent_table_id = 0) const {
    return catalog_->GetDependentCaggsForTable(table_id, parent_table_id,
                                               read_ctx());
  }
  [[nodiscard]] std::shared_ptr<const MaterializedViewCatalogEntry>
  GetMatviewByBackingTableId(uint32_t backing_table_id) const {
    return catalog_->GetMatviewByBackingTableId(backing_table_id, read_ctx());
  }
  [[nodiscard]] std::vector<std::shared_ptr<const ViewCatalogEntry>>
  CollectTransitiveDependentViewsReverseTopo(
      std::span<const std::shared_ptr<const ViewCatalogEntry>> seed_views)
      const {
    return catalog_->CollectTransitiveDependentViewsReverseTopo(seed_views,
                                                                read_ctx());
  }

  [[nodiscard]] Result<std::shared_ptr<const CompositeTypeEntry>>
  ResolveCompositeType(std::string_view explicit_schema,
                       std::string_view type_name) const {
    return catalog_->ResolveCompositeType(explicit_schema, type_name,
                                          read_ctx());
  }
  [[nodiscard]] Result<std::shared_ptr<const CompositeTypeEntry>>
  GetCompositeType(std::string_view schema, std::string_view type_name) const {
    return catalog_->GetCompositeType(schema, type_name, read_ctx());
  }
  [[nodiscard]] Result<std::shared_ptr<const CompositeTypeEntry>>
  GetCompositeTypeByOid(uint32_t type_id) const {
    return catalog_->GetCompositeTypeByOid(type_id, read_ctx());
  }
  [[nodiscard]] std::vector<std::shared_ptr<const CompositeTypeEntry>>
  ListCompositeTypes() const {
    return catalog_->ListCompositeTypes(read_ctx());
  }
  [[nodiscard]] std::vector<std::shared_ptr<const CompositeTypeEntry>>
  ListCompositeTypesInSchema(std::string_view schema) const {
    return catalog_->ListCompositeTypesInSchema(schema, read_ctx());
  }

  [[nodiscard]] std::shared_ptr<const TableStats> GetTableStats(
      uint32_t table_id) const {
    return catalog_->GetTableStats(table_id, txn_);
  }

  [[nodiscard]] LiveTableStatsView GetLiveTableStats(uint32_t table_id) const {
    return catalog_->GetLiveTableStats(table_id, txn_);
  }

  [[nodiscard]] uint64_t ddl_epoch() const noexcept {
    return catalog_->ddl_epoch(use_latest_committed_ ? nullptr : txn_);
  }
  [[nodiscard]] uint64_t schema_ddl_epoch() const noexcept {
    return catalog_->schema_ddl_epoch(use_latest_committed_ ? nullptr : txn_);
  }
  [[nodiscard]] uint64_t GetTableSchemaEpoch(uint32_t table_id) const noexcept {
    return catalog_->GetTableSchemaEpoch(
        table_id, use_latest_committed_ ? nullptr : txn_);
  }
  [[nodiscard]] uint64_t GetTableReplicaEpoch(
      uint32_t table_id) const noexcept {
    return catalog_->GetTableReplicaEpoch(
        table_id, use_latest_committed_ ? nullptr : txn_);
  }
  [[nodiscard]] uint64_t GetTableTopologyEpoch(
      uint32_t table_id) const noexcept {
    return catalog_->GetTableTopologyEpoch(
        table_id, use_latest_committed_ ? nullptr : txn_);
  }
  [[nodiscard]] uint64_t GetTableStorageGenEpoch(
      uint32_t table_id) const noexcept {
    return catalog_->GetTableStorageGenEpoch(
        table_id, use_latest_committed_ ? nullptr : txn_);
  }
  [[nodiscard]] uint64_t GetTableCaggEpoch(uint32_t table_id) const noexcept {
    return catalog_->GetTableCaggEpoch(table_id,
                                       use_latest_committed_ ? nullptr : txn_);
  }
  [[nodiscard]] std::vector<uint32_t> GetChildPartitionIds(
      uint32_t parent_table_id) const {
    return catalog_->GetChildPartitionIds(
        parent_table_id, use_latest_committed_ ? nullptr : txn_);
  }
  [[nodiscard]] std::shared_ptr<const PartitionDirectory> GetPartitionDirectory(
      uint32_t parent_table_id) const {
    return catalog_->GetPartitionDirectory(
        parent_table_id, use_latest_committed_ ? nullptr : txn_);
  }
  [[nodiscard]] uint64_t GetViewSchemaEpoch(uint32_t view_id) const noexcept {
    return catalog_->GetViewSchemaEpoch(view_id,
                                        use_latest_committed_ ? nullptr : txn_);
  }
  [[nodiscard]] MatviewEpochState GetMatviewEpochs(
      uint32_t matview_id) const noexcept {
    return catalog_->GetMatviewEpochs(matview_id,
                                      use_latest_committed_ ? nullptr : txn_);
  }
  [[nodiscard]] bool IsHistoricalSnapshot() const noexcept {
    return !use_latest_committed_ && catalog_->IsHistoricalSnapshot(txn_);
  }
  [[nodiscard]] uint64_t GetTableStatsVersion(
      uint32_t table_id) const noexcept {
    return catalog_->GetTableStatsVersion(table_id);
  }
  [[nodiscard]] SessionRegistry* session_registry() const noexcept {
    return catalog_->session_registry();
  }
  [[nodiscard]] LockManager* lock_manager() const noexcept {
    return catalog_->lock_manager();
  }
  [[nodiscard]] SsiManager* ssi_manager() const noexcept {
    return catalog_->ssi_manager();
  }
  [[nodiscard]] EngineTelemetryProvider* telemetry_provider() const noexcept {
    return catalog_->telemetry_provider();
  }

 private:
  const Catalog* catalog_ = nullptr;
  Transaction* txn_ = nullptr;
  std::span<const std::string> search_path_ =
      CatalogReadContext::DefaultSearchPath();
  bool use_latest_committed_ = false;
};

inline CatalogView Catalog::View(
    Transaction* txn, std::span<const std::string> search_path) const noexcept {
  return CatalogView(this, txn, search_path);
}

}  // namespace rocksql
