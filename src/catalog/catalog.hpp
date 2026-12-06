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
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "common/status.hpp"
#include "txn/txn_commit_participant.hpp"

namespace rocksql {

class CatalogStore;
class DeferredDropQueue;
class LockManager;
class RocksEngine;
class SequenceManager;
class SessionActivity;
class SessionRegistry;
class SsiManager;
class StatsManager;
class StorageWriteBatch;
class Transaction;
class TxnDdlJournal;

// RAII thread-local catalog view selector.
//
// Carries the active `Transaction*` in TLS so `CatalogStore` overlays the
// transaction's uncommitted `0x03` metadata writes (`ForEachMetaWriteIncluding-
// Statement`) onto the committed snapshot, and `SequenceManager` stages
// uncommitted sequence / `_rowid` state into `txn->ddl_journal()`. Nesting
// restores the prior thread-local pointer cleanly on scope exit.
class ScopedCatalogTxnView {
 public:
  explicit ScopedCatalogTxnView(Transaction* txn) noexcept;
  ~ScopedCatalogTxnView();

  ScopedCatalogTxnView(const ScopedCatalogTxnView&) = delete;
  ScopedCatalogTxnView& operator=(const ScopedCatalogTxnView&) = delete;
  ScopedCatalogTxnView(ScopedCatalogTxnView&&) = delete;
  ScopedCatalogTxnView& operator=(ScopedCatalogTxnView&&) = delete;

  // Returns the calling thread's active viewer `Transaction*` (`nullptr` =
  // committed global metadata only).
  [[nodiscard]] static Transaction* CurrentTxn() noexcept;

  // Convenience accessor returning `CurrentTxn()->txn_id()` or `0` if null.
  [[nodiscard]] static uint64_t CurrentTxnId() noexcept;

 private:
  Transaction* prev_txn_ = nullptr;
};

// RAII thread-local session `search_path` selector.
class ScopedSearchPath {
 public:
  explicit ScopedSearchPath(std::vector<std::string> path);
  ~ScopedSearchPath();

  ScopedSearchPath(const ScopedSearchPath&) = delete;
  ScopedSearchPath& operator=(const ScopedSearchPath&) = delete;
  ScopedSearchPath(ScopedSearchPath&&) = delete;
  ScopedSearchPath& operator=(ScopedSearchPath&&) = delete;

  [[nodiscard]] static const std::vector<std::string>& Current() noexcept;
  [[nodiscard]] static const std::vector<std::string>& DefaultPath() noexcept;

 private:
  std::vector<std::string> prev_path_;
  bool had_prev_ = false;
};

class Catalog final : public TxnCommitParticipant {
 public:
  static constexpr int64_t kRowIdChunkSize = 64;
  static constexpr int64_t kMinSeqChunkSteps = 32;

  static constexpr const char* kStatsKeyPrefix = "stats:";
  static constexpr const char* kSeqValKeyPrefix = "seq_val:";
  static constexpr const char* kSchemasInitializedKey =
      "meta:schemas_initialized";
  static constexpr const char* kNextTableIdKey = "seq:next_table_id";
  static constexpr const char* kNextIndexIdKey = "seq:next_index_id";
  static constexpr const char* kNextSeqIdKey = "seq:next_seq_id";
  static constexpr const char* kNextSchemaIdKey = "seq:next_schema_id";
  static constexpr const char* kNextViewIdKey = "seq:next_view_id";
  static constexpr const char* kNextTypeIdKey = "seq:next_type_id";
  static constexpr const char* kNextStatIdKey = "seq:next_stat_id";
  static constexpr const char* kRowIdSeqKeyPrefix = "seq:rowid:";
  static constexpr const char* kGcDropKeyPrefix = "gc_drop:";
  static constexpr const char* kDefaultSchema = "public";
  static constexpr const char* kPgCatalogSchema = "pg_catalog";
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
      uint64_t txn_id, uint64_t effective_commit_ts,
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

  // --- Deferred Physical Drop Queue ----------------------------------------

  [[nodiscard]] static std::string GcDropMetaKey(uint64_t drop_id);

  [[nodiscard]] Result<size_t> ReclaimDeferredDrops(uint64_t safe_gc_ts);
  [[nodiscard]] size_t PendingDeferredDropCount() const;
  [[nodiscard]] bool HasReclaimableDeferredDrops(uint64_t safe_gc_ts) const;

  // --- Transactional DDL Staging (`0x03` UDT `cf_meta` + `TxnDdlJournal`) ---

  [[nodiscard]] Result<std::shared_ptr<const TableCatalogEntry>>
  CreateTableInTxn(const CreateTableRequest& req, Transaction* txn);

  [[nodiscard]] Status DropTableInTxn(std::string_view schema,
                                      std::string_view name, bool if_exists,
                                      Transaction* txn);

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

  [[nodiscard]] Status StageTableMutationInTxn(
      Transaction* txn, std::shared_ptr<const TableCatalogEntry> updated,
      const TableOverlayMutationFlags& flags);

  [[nodiscard]] Result<uint32_t> AllocateIndexId();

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

  // --- Snapshot Compatibility & Foreign-Key Helpers ------------------------

  [[nodiscard]] Result<bool> HasPostSnapshotCommittedWrites(
      uint32_t table_id, const Transaction& txn) const;

  [[nodiscard]] std::vector<
      std::pair<std::shared_ptr<const TableCatalogEntry>,
                ForeignKeyConstraintDef>>
  ListReferencingForeignKeys(uint32_t parent_table_id) const;

  [[nodiscard]] static bool HasCoveringUniqueKey(
      const TableCatalogEntry& table, const std::vector<uint32_t>& ref_col_ids,
      uint32_t excluded_index_id = 0, bool exclude_pk = false) noexcept;

  [[nodiscard]] static Status CheckTableSnapshotCompatible(
      const TableCatalogEntry& table, const Transaction& txn);

  // --- Read Lookups (Viewer-Aware via `ScopedCatalogTxnView`) --------------

  [[nodiscard]] Result<std::shared_ptr<const TableCatalogEntry>> GetTable(
      std::string_view schema, std::string_view name) const;
  [[nodiscard]] Result<std::shared_ptr<const TableCatalogEntry>> GetTableById(
      uint32_t table_id) const;
  [[nodiscard]] std::vector<std::shared_ptr<const TableCatalogEntry>>
  ListTables() const;

  [[nodiscard]] Result<IndexCatalogEntry> GetIndex(
      std::string_view schema, std::string_view index_name) const;

  [[nodiscard]] Result<SequenceCatalogEntry> GetSequence(
      std::string_view schema, std::string_view seq_name) const;
  [[nodiscard]] Result<SequenceCatalogEntry> GetSequenceById(
      uint32_t seq_id) const;
  [[nodiscard]] std::vector<SequenceCatalogEntry> ListSequences() const;
  [[nodiscard]] std::vector<SequenceCatalogEntry> ListOwnedSequences(
      uint32_t table_id) const;

  [[nodiscard]] bool RelationNameExists(std::string_view schema,
                                        std::string_view name) const;

  [[nodiscard]] Result<ResolvedExtendedStat> GetExtendedStat(
      std::string_view schema_name, std::string_view stat_name) const;
  [[nodiscard]] Result<ResolvedExtendedStat> ResolveExtendedStat(
      std::string_view schema_name, std::string_view stat_name) const;
  [[nodiscard]] std::vector<ResolvedExtendedStat> ListExtendedStats() const;
  [[nodiscard]] std::vector<std::shared_ptr<const TableCatalogEntry>>
  ListTablesWithExtendedStatsInSchema(std::string_view schema_name) const;
  [[nodiscard]] std::string SynthesizeAnonymousStatName(
      std::string_view schema_name, std::string_view table_name,
      const std::vector<std::string>& col_names) const;

  [[nodiscard]] std::vector<std::string> ResolveEffectiveSearchPath(
      bool prepend_implicit_pg_catalog = false) const;
  [[nodiscard]] Result<std::string> ResolveCreationSchema(
      std::string_view explicit_schema) const;
  [[nodiscard]] Result<ResolvedRelation> ResolveRelation(
      std::string_view explicit_schema, std::string_view name) const;

  [[nodiscard]] Result<std::shared_ptr<const TableCatalogEntry>> ResolveTable(
      std::string_view explicit_schema, std::string_view name) const;
  [[nodiscard]] Result<std::shared_ptr<const ViewCatalogEntry>> ResolveView(
      std::string_view explicit_schema, std::string_view name) const;
  [[nodiscard]] Result<SequenceCatalogEntry> ResolveSequence(
      std::string_view explicit_schema, std::string_view name) const;
  [[nodiscard]] Result<IndexCatalogEntry> ResolveIndex(
      std::string_view explicit_schema, std::string_view index_name) const;

  [[nodiscard]] Result<SchemaCatalogEntry> GetSchema(
      std::string_view schema_name) const;
  [[nodiscard]] bool SchemaExists(std::string_view schema_name) const;
  [[nodiscard]] std::optional<int64_t> GetSchemaOid(
      std::string_view schema_name) const;
  [[nodiscard]] std::vector<SchemaCatalogEntry> ListSchemas() const;

  [[nodiscard]] Result<std::shared_ptr<const ViewCatalogEntry>> GetView(
      std::string_view schema, std::string_view name) const;
  [[nodiscard]] Result<std::shared_ptr<const ViewCatalogEntry>> GetViewById(
      uint32_t view_id) const;
  [[nodiscard]] std::vector<std::shared_ptr<const ViewCatalogEntry>>
  ListViews() const;

  [[nodiscard]] std::vector<std::shared_ptr<const ViewCatalogEntry>>
  ListViewsInSchema(std::string_view schema) const;
  [[nodiscard]] std::vector<std::shared_ptr<const TableCatalogEntry>>
  ListTablesInSchema(std::string_view schema) const;
  [[nodiscard]] std::vector<SequenceCatalogEntry> ListSequencesInSchema(
      std::string_view schema) const;

  [[nodiscard]] std::vector<std::shared_ptr<const ViewCatalogEntry>>
  ListDependentViewsOfTable(uint32_t table_id) const;
  [[nodiscard]] std::vector<std::shared_ptr<const ViewCatalogEntry>>
  ListDependentViewsOfTableColumn(uint32_t table_id, uint32_t col_id) const;
  [[nodiscard]] std::vector<std::shared_ptr<const ViewCatalogEntry>>
  ListDependentViewsOfView(uint32_t view_id) const;
  [[nodiscard]] std::vector<std::shared_ptr<const ViewCatalogEntry>>
  ListViewsDependingOnSchema(std::string_view schema) const;

  // Computes the transitive closure of views depending on `seed_views`
  // (including `seed_views` themselves) in reverse topological order (dependent
  // outer views strictly before the inner views they reference) so cascading
  // drops satisfy `DropViewInTxn`'s defense-in-depth `RESTRICT` check.
  [[nodiscard]] std::vector<std::shared_ptr<const ViewCatalogEntry>>
  CollectTransitiveDependentViewsReverseTopo(
      std::span<const std::shared_ptr<const ViewCatalogEntry>> seed_views)
      const;

  [[nodiscard]] Result<std::shared_ptr<const CompositeTypeEntry>>
  ResolveCompositeType(std::string_view explicit_schema,
                       std::string_view type_name) const;
  [[nodiscard]] Result<std::shared_ptr<const CompositeTypeEntry>>
  GetCompositeType(std::string_view schema, std::string_view type_name) const;
  [[nodiscard]] Result<std::shared_ptr<const CompositeTypeEntry>>
  GetCompositeTypeByOid(uint32_t type_id) const;
  [[nodiscard]] std::vector<std::shared_ptr<const CompositeTypeEntry>>
  ListCompositeTypes() const;
  [[nodiscard]] std::vector<std::shared_ptr<const CompositeTypeEntry>>
  ListCompositeTypesInSchema(std::string_view schema) const;

  // --- Optimizer Statistics & AUTO-ANALYZE ---------------------------------

  [[nodiscard]] Status UpdateTableStats(
      const TableStats& stats,
      std::optional<uint64_t> analyzed_at_mods = std::nullopt,
      bool force_bump_version = true);

  [[nodiscard]] std::optional<TableStats> GetTableStats(
      uint32_t table_id) const;

  void RecordCommittedTableMutations(
      const std::unordered_map<uint32_t, uint64_t>& counts);
  [[nodiscard]] uint64_t SnapshotTableModificationCount(
      uint32_t table_id) const noexcept;
  [[nodiscard]] uint64_t GetTablePendingModifications(
      uint32_t table_id) const noexcept;
  void ResetTableMutations(uint32_t table_id) noexcept;
  void EraseTableMutations(uint32_t table_id) noexcept;
  [[nodiscard]] std::vector<uint32_t> GetTablesDueForAutoAnalyze(
      uint64_t threshold, double scale_factor) const;

  [[nodiscard]] uint64_t ddl_epoch() const noexcept;
  [[nodiscard]] uint64_t GetTableStatsVersion(uint32_t table_id) const noexcept;

  // --- Sequence Runtime & `_rowid` Allocation ------------------------------

  [[nodiscard]] Result<int64_t> NextVal(uint32_t seq_id);
  [[nodiscard]] Status SetVal(uint32_t seq_id, int64_t val,
                              bool is_called = true);
  [[nodiscard]] Result<int64_t> AllocateRowId(uint32_t table_id);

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
  [[nodiscard]] CatalogStore* store() const noexcept { return store_.get(); }

 private:
  Catalog(RocksEngine* engine, bool sync_wal);

  std::unique_ptr<SequenceManager> seq_mgr_;
  std::unique_ptr<StatsManager> stats_mgr_;
  std::unique_ptr<DeferredDropQueue> drop_queue_;
  std::unique_ptr<CatalogStore> store_;

  SessionRegistry* session_registry_ = nullptr;
  LockManager* lock_manager_ = nullptr;
  SsiManager* ssi_manager_ = nullptr;
};

}  // namespace rocksql
