// =============================================================================
// catalog/catalog.cpp — Slim MVCC Protobuf Catalog Facade & Read Lookups
// =============================================================================
//
// Implements:
//   - Explicit `CatalogReadContext::DefaultSearchPath()`.
//   - Slim `Catalog` facade delegating storage, DDL, sequence runtime, stats,
//     and deferred physical drops to `CatalogStore`, `SequenceManager`,
//     `StatsManager`, and `DeferredDropQueue`.
//   - Viewer-aware read lookups and `search_path` resolution over immutable
//     `CatalogSnapshot` objects (`ankerl::unordered_dense`), with zero
//     thread-local session state.
// =============================================================================

#include "catalog/catalog.hpp"

#include <algorithm>
#include <charconv>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "catalog/catalog_store.hpp"
#include "catalog/deferred_drop_queue.hpp"
#include "catalog/pax_segment_ledger.hpp"
#include "catalog/pg_catalog_virtual.hpp"
#include "catalog/sequence_manager.hpp"
#include "catalog/stats_manager.hpp"
#include "common/base/binary_codec.hpp"
#include "common/obs/logging.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/txn.hpp"

namespace rocksql {
namespace {

[[nodiscard]] std::string_view NormalizeSchema(
    std::string_view schema) noexcept {
  return schema.empty() ? std::string_view{Catalog::kDefaultSchema} : schema;
}

[[nodiscard]] bool IsReservedSchemaName(std::string_view schema_name) noexcept {
  return schema_name.starts_with("pg_");
}

[[nodiscard]] std::vector<std::string> ResolveEffectiveSearchPathInSnap(
    const CatalogSnapshot& snap, std::span<const std::string> raw_search_path,
    bool prepend_implicit_pg_catalog) {
  std::vector<std::string> out;
  std::unordered_set<std::string> seen;
  bool has_pg_catalog = false;

  for (const std::string& raw : raw_search_path) {
    std::string resolved =
        (raw == "$user") ? std::string(Catalog::kCurrentUserSchema) : raw;
    if (resolved.empty()) {
      continue;
    }

    if (resolved == Catalog::kPgCatalogSchema) {
      if (seen.insert(resolved).second) {
        out.push_back(std::move(resolved));
        has_pg_catalog = true;
      }
      continue;
    }

    if (!snap.schema_id_by_name.contains(resolved)) {
      continue;
    }
    if (seen.insert(resolved).second) {
      out.push_back(std::move(resolved));
    }
  }

  if (prepend_implicit_pg_catalog && !has_pg_catalog) {
    out.insert(out.begin(), std::string(Catalog::kPgCatalogSchema));
  }
  return out;
}

}  // namespace

// =============================================================================
// Explicit `CatalogReadContext` Defaults
// =============================================================================

const std::vector<std::string>&
CatalogReadContext::DefaultSearchPath() noexcept {
  static const std::vector<std::string> kDefault{"$user",
                                                 Catalog::kDefaultSchema};
  return kDefault;
}

// =============================================================================
// Catalog Lifecycle & `TxnCommitParticipant` Delegation
// =============================================================================

Catalog::Catalog(RocksEngine* engine, bool sync_wal)
    : seq_mgr_(std::make_unique<SequenceManager>(engine, sync_wal)),
      stats_mgr_(std::make_unique<StatsManager>(engine, sync_wal)),
      drop_queue_(std::make_unique<DeferredDropQueue>(engine)),
      pax_ledger_(std::make_unique<PaxSegmentLedger>(engine, sync_wal)),
      store_(std::make_unique<CatalogStore>(engine, sync_wal, seq_mgr_.get(),
                                            stats_mgr_.get(), drop_queue_.get(),
                                            pax_ledger_.get())) {}

Catalog::~Catalog() = default;

Result<std::unique_ptr<Catalog>> Catalog::Load(RocksEngine* engine,
                                               bool sync_wal) {
  if (engine == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog::Load called with null RocksEngine");
  }

  std::unique_ptr<Catalog> catalog(new Catalog(engine, sync_wal));
  if (Status st = catalog->store_->LoadFromDisk(); !st.ok()) {
    return st;
  }
  if (Status st = catalog->pax_ledger_->Load(); !st.ok()) {
    return st;
  }
  catalog->seq_mgr_->HarmonizePaxSegmentIdFloor(
      catalog->pax_ledger_->MaxSegmentId());

  // Sweep any orphaned `cf_sys["thaw_staging:<storage_id>"]` markers left by a
  // Phase-1 `COLD -> HOT` thaw that crashed (`SIGKILL`) before Phase-2 atomic
  // switchover. Deletes the partial `0x01[S_hot]` + `0x04[S_hot]` ranges and
  // removes the staging key in one durable WriteBatch.
  {
    auto iter = engine->NewSysPrefixIterator(kThawStagingKeyPrefix);
    if (!iter) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog::Load: failed to open thaw_staging prefix iterator");
    }

    uint64_t last_commit_ts = 0;
    auto ts_res = engine->GetSys("meta:last_commit_ts");
    if (!ts_res.ok()) {
      return ts_res.status();
    }
    if (ts_res.value().has_value() && ts_res.value()->size() == 8) {
      last_commit_ts = binary_codec::DecodeU64Be(ts_res.value()->data());
    }

    StorageWriteBatch sweep_batch = engine->NewWriteBatch();
    size_t swept_count = 0;
    const std::string_view prefix(kThawStagingKeyPrefix);

    for (iter->SeekToFirst(); iter->Valid(); iter->Next()) {
      const std::string_view key = iter->Key();
      const std::string_view val = iter->Value();
      if (!key.starts_with(prefix)) {
        continue;
      }

      const std::string_view sid_text = key.substr(prefix.size());
      uint32_t sid = 0;
      const auto [ptr, ec] = std::from_chars(
          sid_text.data(), sid_text.data() + sid_text.size(), sid);
      if (ec != std::errc{} || ptr != sid_text.data() + sid_text.size() ||
          sid == 0) {
        sweep_batch.DeleteSys(key);
        ++swept_count;
        continue;
      }

      uint64_t staged_t0 = 0;
      if (!val.empty()) {
        (void)std::from_chars(val.data(), val.data() + val.size(), staged_t0);
      }
      const uint64_t delete_ts =
          std::max({engine->FullHistoryTsLow(), last_commit_ts, staged_t0,
                    uint64_t{1}});

      const std::string data_prefix = KeyCodec::EncodeTablePrefix(sid);
      const std::string data_upper = KeyCodec::PrefixUpperBound(data_prefix);
      if (!data_upper.empty()) {
        sweep_batch.DeleteRangeUdt(data_prefix, data_upper, delete_ts);
      }

      const std::string blob_prefix = KeyCodec::EncodeBlobTablePrefix(sid);
      const std::string blob_upper = KeyCodec::PrefixUpperBound(blob_prefix);
      if (!blob_upper.empty()) {
        sweep_batch.DeleteRangeUdt(blob_prefix, blob_upper, delete_ts);
      }

      sweep_batch.DeleteSys(key);
      ++swept_count;
    }
    if (Status st = iter->status(); !st.ok()) {
      return st;
    }

    if (swept_count > 0) {
      if (Status st = engine->WriteBatch(&sweep_batch, sync_wal); !st.ok()) {
        return st;
      }
      engine->NotifyDataRangeDeleted();
      RSQL_LOG(OPS, INFO, "thaw_staging_orphans_swept",
               KV("count", swept_count));
    }
  }

  return catalog;
}

Status Catalog::ValidateStageAndCommitDdl(
    uint64_t txn_id, uint64_t base_read_ts, bool is_snapshot_isolated,
    uint64_t effective_commit_ts,
    const std::vector<StagedMetaWrite>& meta_writes,
    const TxnDdlJournal& ddl_journal, StorageWriteBatch* batch,
    bool* has_surviving_ddl_writes_out,
    const std::function<Status(bool has_surviving_ddl_writes)>&
        write_and_publish_fn) {
  return store_->ValidateStageAndCommitDdl(
      txn_id, base_read_ts, is_snapshot_isolated, effective_commit_ts,
      meta_writes, ddl_journal, batch, has_surviving_ddl_writes_out,
      write_and_publish_fn);
}

void Catalog::OnTxnAborted(uint64_t txn_id) noexcept {
  store_->OnTxnAborted(txn_id);
}

void Catalog::SetOldestActiveReadTsCallback(
    std::function<uint64_t(uint64_t)> cb) {
  store_->SetOldestActiveReadTsCallback(std::move(cb));
}

void Catalog::PruneSnapshotHistory(uint64_t safe_gc_ts) {
  store_->PruneSnapshotHistory(safe_gc_ts);
}

size_t Catalog::SnapshotHistorySize() const noexcept {
  return store_->SnapshotHistorySize();
}

size_t Catalog::RyowCacheSize() const noexcept {
  return store_->RyowCacheSize();
}

bool Catalog::IsHistoricalSnapshot(
    const Transaction* viewer_txn) const noexcept {
  return store_->IsHistoricalSnapshot(viewer_txn);
}

std::shared_ptr<const CatalogSnapshot> Catalog::LatestSnapshotWithRyow(
    const Transaction* viewer_txn) const {
  return store_->LatestSnapshotWithRyow(viewer_txn);
}

Status Catalog::CheckTableWriteCompatible(uint32_t table_id,
                                          const Transaction& txn) const {
  return store_->CheckTableWriteCompatible(table_id, txn);
}

std::shared_ptr<const CatalogSnapshot> Catalog::SnapshotForContext(
    CatalogReadContext ctx) const {
  return ctx.use_latest_committed ? store_->LatestSnapshotWithRyow(ctx.txn)
                                  : store_->VisibleSnapshot(ctx.txn);
}

// =============================================================================
// Deferred Physical Drop Queue Delegation
// =============================================================================

std::string Catalog::GcDropMetaKey(uint64_t drop_id) {
  return DeferredDropQueue::GcDropKey(drop_id);
}

void Catalog::SetSidecarDropCallback(
    std::function<void(SidecarKind, uint64_t)> cb) {
  drop_queue_->SetSidecarDropCallback(std::move(cb));
}

Result<ReclaimedDropResult> Catalog::ReclaimDeferredDrops(uint64_t safe_gc_ts) {
  return drop_queue_->Reclaim(safe_gc_ts);
}

size_t Catalog::PendingDeferredDropCount() const {
  return drop_queue_->PendingCount();
}

bool Catalog::HasReclaimableDeferredDrops(uint64_t safe_gc_ts) const {
  return drop_queue_->HasReclaimable(safe_gc_ts);
}

// =============================================================================
// Transactional DDL Delegation
// =============================================================================

Result<std::shared_ptr<const TableCatalogEntry>> Catalog::CreateTableInTxn(
    const CreateTableRequest& req, Transaction* txn) {
  return store_->CreateTableInTxn(req, txn);
}

Status Catalog::DropTableInTxn(std::string_view schema, std::string_view name,
                               bool if_exists, Transaction* txn) {
  return store_->DropTableInTxn(schema, name, if_exists, txn);
}

Status Catalog::TruncateTableInTxn(uint32_t table_id, Transaction* txn) {
  return store_->TruncateTableInTxn(table_id, txn);
}

Result<IndexCatalogEntry> Catalog::CreateIndexInTxn(
    const CreateIndexRequest& req, Transaction* txn,
    SessionActivity* activity) {
  return store_->CreateIndexInTxn(req, txn, activity);
}

Result<BackfillIndexReservation> Catalog::AllocateIndexIdForBackfill(
    const CreateIndexRequest& req, Transaction* txn) {
  return store_->AllocateIndexIdForBackfill(req, txn);
}

Result<IndexCatalogEntry> Catalog::CommitIndexMetadataInTxn(
    const IndexCatalogEntry& new_index, Transaction* txn) {
  return store_->CommitIndexMetadataInTxn(new_index, txn);
}

Status Catalog::DropIndexInTxn(std::string_view schema,
                               std::string_view index_name, bool if_exists,
                               Transaction* txn) {
  return store_->DropIndexInTxn(schema, index_name, if_exists, txn);
}

Result<SequenceCatalogEntry> Catalog::CreateSequenceInTxn(
    const CreateSequenceRequest& req, Transaction* txn) {
  return store_->CreateSequenceInTxn(req, txn);
}

Status Catalog::AlterSequenceInTxn(const AlterSequenceRequest& req,
                                   Transaction* txn) {
  return store_->AlterSequenceInTxn(req, txn);
}

Status Catalog::DropSequenceInTxn(std::string_view schema,
                                  std::string_view seq_name, bool if_exists,
                                  Transaction* txn) {
  return store_->DropSequenceInTxn(schema, seq_name, if_exists, txn);
}

Status Catalog::StageTableMutationInTxn(
    Transaction* txn, const std::shared_ptr<const TableCatalogEntry>& updated,
    const TableOverlayMutationFlags& flags) {
  return store_->StageTableMutationInTxn(txn, updated, flags);
}

Result<uint32_t> Catalog::AllocateIndexId() {
  return seq_mgr_->AllocateIndexId();
}

Result<uint32_t> Catalog::AllocateStorageId() {
  return seq_mgr_->AllocateTableId();
}

Result<uint64_t> Catalog::AllocateSidecarArtifactId() {
  return store_->AllocateSidecarArtifactId();
}

Result<uint64_t> Catalog::AllocateColumnarReplicaId() {
  return store_->AllocateSidecarArtifactId();
}

Result<uint64_t> Catalog::AllocatePaxSegmentId() {
  return seq_mgr_->AllocatePaxSegmentId();
}

std::pair<uint64_t, uint64_t> Catalog::GetColdPatchCounters(
    uint32_t table_id) const noexcept {
  return stats_mgr_->GetColdPatchCounters(table_id);
}

void Catalog::ResetColdPatchCounters(uint32_t table_id, uint64_t initial_writes,
                                     uint64_t initial_bytes) {
  stats_mgr_->ResetColdPatchCounters(table_id, initial_writes, initial_bytes);
}

void Catalog::SubtractColdPatchCounters(uint32_t table_id, uint64_t sub_writes,
                                        uint64_t sub_bytes) noexcept {
  stats_mgr_->SubtractColdPatchCounters(table_id, sub_writes, sub_bytes);
}

uint64_t Catalog::GetFirstStageWriteSteadyNs(uint32_t table_id) const noexcept {
  return stats_mgr_->GetFirstStageWriteSteadyNs(table_id);
}

void Catalog::SeedStageWriteIfUnset(uint32_t table_id, uint64_t writes,
                                    uint64_t now_steady_ns) {
  stats_mgr_->SeedStageWriteIfUnset(table_id, writes, now_steady_ns);
}

uint32_t Catalog::CurrentActiveStorageId(uint32_t table_id) const noexcept {
  if (store_ == nullptr || table_id == 0) {
    return 0;
  }
  const auto committed = store_->CommittedSnapshot();
  if (committed == nullptr) {
    return 0;
  }
  const auto it = committed->tables_by_id.find(table_id);
  if (it == committed->tables_by_id.end() || it->second == nullptr) {
    return 0;
  }
  return it->second->effective_storage_id();
}

Status Catalog::DropOwnedSequenceInTxn(uint32_t seq_id, Transaction* txn) {
  return store_->DropOwnedSequenceInTxn(seq_id, txn);
}

Status Catalog::ClearTableStatsInTxn(uint32_t table_id, Transaction* txn) {
  return store_->ClearTableStatsInTxn(table_id, txn);
}

Result<uint32_t> Catalog::CreateExtendedStatInTxn(
    const CreateExtendedStatRequest& req, Transaction* txn) {
  return store_->CreateExtendedStatInTxn(req, txn);
}

Status Catalog::DropExtendedStatInTxn(std::string_view schema_name,
                                      std::string_view stat_name,
                                      bool if_exists, Transaction* txn) {
  return store_->DropExtendedStatInTxn(schema_name, stat_name, if_exists, txn);
}

Result<SchemaCatalogEntry> Catalog::CreateSchemaInTxn(
    std::string_view schema_name, bool if_not_exists, Transaction* txn) {
  return store_->CreateSchemaInTxn(schema_name, if_not_exists, txn);
}

Status Catalog::DropSchemaInTxn(std::string_view schema_name, bool if_exists,
                                Transaction* txn) {
  return store_->DropSchemaInTxn(schema_name, if_exists, txn);
}

Status Catalog::RenameSchemaInTxn(std::string_view old_name,
                                  std::string_view new_name, Transaction* txn) {
  return store_->RenameSchemaInTxn(old_name, new_name, txn);
}

Result<std::shared_ptr<const ViewCatalogEntry>> Catalog::CreateViewInTxn(
    const CreateViewRequest& req, Transaction* txn) {
  return store_->CreateViewInTxn(req, txn);
}

Status Catalog::DropViewInTxn(std::string_view schema, std::string_view name,
                              bool if_exists, Transaction* txn) {
  return store_->DropViewInTxn(schema, name, if_exists, txn);
}

Status Catalog::RenameViewInTxn(std::string_view schema,
                                std::string_view old_name,
                                std::string_view new_name, Transaction* txn) {
  return store_->RenameViewInTxn(schema, old_name, new_name, txn);
}

Result<std::shared_ptr<const CompositeTypeEntry>>
Catalog::CreateCompositeTypeInTxn(const CreateCompositeTypeRequest& req,
                                  Transaction* txn) {
  return store_->CreateCompositeTypeInTxn(req, txn);
}

Status Catalog::DropCompositeTypeInTxn(std::string_view schema,
                                       std::string_view type_name,
                                       bool if_exists, bool cascade,
                                       Transaction* txn) {
  return store_->DropCompositeTypeInTxn(schema, type_name, if_exists, cascade,
                                        txn);
}

Result<SchemaCatalogEntry> Catalog::EnsureInternalSchemaInTxn(
    Transaction* txn) {
  return store_->EnsureInternalSchemaInTxn(txn);
}

Result<std::shared_ptr<const MaterializedViewCatalogEntry>>
Catalog::CreateMaterializedViewInTxn(const CreateMaterializedViewRequest& req,
                                     Transaction* txn) {
  return store_->CreateMaterializedViewInTxn(req, txn);
}

Result<std::shared_ptr<const MaterializedViewCatalogEntry>>
Catalog::AlterMaterializedViewInTxn(const AlterMaterializedViewRequest& req,
                                    Transaction* txn) {
  return store_->AlterMaterializedViewInTxn(req, txn);
}

Status Catalog::RenameMaterializedViewInTxn(std::string_view schema,
                                            std::string_view old_name,
                                            std::string_view new_name,
                                            Transaction* txn) {
  return store_->RenameMaterializedViewInTxn(schema, old_name, new_name, txn);
}

Status Catalog::DropMaterializedViewInTxn(std::string_view schema,
                                          std::string_view name, bool if_exists,
                                          bool cascade, Transaction* txn) {
  return store_->DropMaterializedViewInTxn(schema, name, if_exists, cascade,
                                           txn);
}

Status Catalog::UpdateMaterializedViewStateInTxn(
    const MaterializedViewCatalogEntry& updated, Transaction* txn) {
  return store_->UpdateMaterializedViewStateInTxn(updated, txn);
}

// =============================================================================
// Snapshot Compatibility & Foreign-Key Helpers
// =============================================================================

Result<bool> Catalog::HasPostSnapshotCommittedWrites(
    uint32_t table_id, const Transaction& txn) const {
  if (txn.isolation_level() == IsolationLevel::READ_COMMITTED) {
    return false;
  }
  auto committed = store_->CommittedSnapshot();
  if (!committed->tables_by_id.contains(table_id)) {
    return false;
  }
  return txn.HasTableWritesAfter(table_id);
}

std::vector<std::pair<std::shared_ptr<const TableCatalogEntry>,
                      ForeignKeyConstraintDef>>
Catalog::ListReferencingForeignKeys(uint32_t parent_table_id,
                                    CatalogReadContext ctx) const {
  auto snap = SnapshotForContext(ctx);
  const auto it = snap->referencing_fks_by_target_id.find(parent_table_id);
  if (it == snap->referencing_fks_by_target_id.end()) {
    return {};
  }

  std::vector<std::pair<std::shared_ptr<const TableCatalogEntry>,
                        ForeignKeyConstraintDef>>
      out;
  out.reserve(it->second.size());
  for (const auto& entry : it->second) {
    if (const auto tbl_it = snap->tables_by_id.find(entry.child_table_id);
        tbl_it != snap->tables_by_id.end() && tbl_it->second != nullptr) {
      out.emplace_back(tbl_it->second, entry.fk);
    }
  }
  return out;
}

bool Catalog::HasCoveringUniqueKey(const TableCatalogEntry& table,
                                   const std::vector<uint32_t>& ref_col_ids,
                                   uint32_t excluded_index_id,
                                   bool exclude_pk) noexcept {
  return CatalogStore::HasCoveringUniqueKey(table, ref_col_ids,
                                            excluded_index_id, exclude_pk);
}

Status Catalog::CheckTableSnapshotCompatible(const TableCatalogEntry& table,
                                             const Transaction& txn) {
  return CatalogStore::CheckTableSnapshotCompatible(table, txn);
}

// =============================================================================
// Viewer-Aware Read Lookups (`CatalogSnapshot`)
// =============================================================================

Result<std::shared_ptr<const TableCatalogEntry>> Catalog::GetTable(
    std::string_view schema, std::string_view name,
    CatalogReadContext ctx) const {
  const std::string_view norm_schema = NormalizeSchema(schema);
  auto snap = SnapshotForContext(ctx);
  const auto it =
      snap->table_id_by_name.find(CatalogSchemaObjectView{norm_schema, name});
  if (it == snap->table_id_by_name.end()) {
    return Status::Error(SqlState::UNDEFINED_TABLE,
                         "table \"" + std::string(norm_schema) + "." +
                             std::string(name) + "\" does not exist");
  }
  return snap->tables_by_id.at(it->second);
}

Result<std::shared_ptr<const TableCatalogEntry>> Catalog::GetTableById(
    uint32_t table_id, CatalogReadContext ctx) const {
  auto snap = SnapshotForContext(ctx);
  const auto it = snap->tables_by_id.find(table_id);
  if (it == snap->tables_by_id.end() || !it->second) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "table with id " + std::to_string(table_id) + " does not exist");
  }
  return it->second;
}

std::vector<std::shared_ptr<const TableCatalogEntry>> Catalog::ListTables(
    CatalogReadContext ctx) const {
  auto snap = SnapshotForContext(ctx);
  std::vector<std::shared_ptr<const TableCatalogEntry>> out;
  out.reserve(snap->tables_by_id.size());
  for (const auto& [tid, tbl] : snap->tables_by_id) {
    (void)tid;
    if (tbl) {
      out.push_back(tbl);
    }
  }
  std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
    return a->table_id < b->table_id;
  });
  return out;
}

Result<IndexCatalogEntry> Catalog::GetIndex(std::string_view schema,
                                            std::string_view index_name,
                                            CatalogReadContext ctx) const {
  const std::string_view norm_schema = NormalizeSchema(schema);
  auto snap = SnapshotForContext(ctx);
  const auto it = snap->index_loc_by_name.find(
      CatalogSchemaObjectView{norm_schema, index_name});
  if (it == snap->index_loc_by_name.end()) {
    return Status::Error(SqlState::UNDEFINED_OBJECT,
                         "index \"" + std::string(norm_schema) + "." +
                             std::string(index_name) + "\" does not exist");
  }
  const auto& tbl = snap->tables_by_id.at(it->second.table_id);
  for (const IndexCatalogEntry& idx : tbl->indexes) {
    if (idx.index_id == it->second.index_id) {
      return idx;
    }
  }
  return Status::Error(SqlState::UNDEFINED_OBJECT,
                       "index \"" + std::string(norm_schema) + "." +
                           std::string(index_name) + "\" does not exist");
}

Result<SequenceCatalogEntry> Catalog::GetSequence(
    std::string_view schema, std::string_view seq_name,
    CatalogReadContext ctx) const {
  const std::string_view norm_schema = NormalizeSchema(schema);
  auto snap = SnapshotForContext(ctx);
  const auto it =
      snap->seq_id_by_name.find(CatalogSchemaObjectView{norm_schema, seq_name});
  if (it == snap->seq_id_by_name.end()) {
    return Status::Error(SqlState::UNDEFINED_TABLE,
                         "sequence \"" + std::string(norm_schema) + "." +
                             std::string(seq_name) + "\" does not exist");
  }
  return snap->sequences_by_id.at(it->second);
}

Result<SequenceCatalogEntry> Catalog::GetSequenceById(
    uint32_t seq_id, CatalogReadContext ctx) const {
  auto snap = SnapshotForContext(ctx);
  const auto it = snap->sequences_by_id.find(seq_id);
  if (it == snap->sequences_by_id.end()) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "sequence with id " + std::to_string(seq_id) + " does not exist");
  }
  return it->second;
}

std::vector<SequenceCatalogEntry> Catalog::ListSequences(
    CatalogReadContext ctx) const {
  auto snap = SnapshotForContext(ctx);
  std::vector<SequenceCatalogEntry> out;
  out.reserve(snap->sequences_by_id.size());
  for (const auto& [sid, seq] : snap->sequences_by_id) {
    (void)sid;
    out.push_back(seq);
  }
  std::sort(out.begin(), out.end(),
            [](const SequenceCatalogEntry& a, const SequenceCatalogEntry& b) {
              return a.seq_id < b.seq_id;
            });
  return out;
}

std::vector<SequenceCatalogEntry> Catalog::ListOwnedSequences(
    uint32_t table_id, CatalogReadContext ctx) const {
  auto snap = SnapshotForContext(ctx);
  std::vector<SequenceCatalogEntry> out;
  for (const auto& [sid, seq] : snap->sequences_by_id) {
    (void)sid;
    if (seq.owned_by_table_id == table_id) {
      out.push_back(seq);
    }
  }
  std::sort(out.begin(), out.end(),
            [](const SequenceCatalogEntry& a, const SequenceCatalogEntry& b) {
              return a.seq_id < b.seq_id;
            });
  return out;
}

bool Catalog::RelationNameExists(std::string_view schema, std::string_view name,
                                 CatalogReadContext ctx) const {
  const std::string_view norm_schema = NormalizeSchema(schema);
  auto snap = SnapshotForContext(ctx);
  return snap->RelationNameExists(norm_schema, name);
}

Result<ResolvedExtendedStat> Catalog::GetExtendedStat(
    std::string_view schema_name, std::string_view stat_name,
    CatalogReadContext ctx) const {
  const std::string_view norm_schema = NormalizeSchema(schema_name);
  auto snap = SnapshotForContext(ctx);
  const auto it = snap->ext_stat_loc_by_name.find(
      CatalogSchemaObjectView{norm_schema, stat_name});
  if (it == snap->ext_stat_loc_by_name.end()) {
    return Status::Error(SqlState::UNDEFINED_OBJECT,
                         "statistics object \"" + std::string(norm_schema) +
                             "." + std::string(stat_name) +
                             "\" does not exist");
  }
  const auto& tbl = snap->tables_by_id.at(it->second.table_id);
  for (const ExtendedStatDef& def : tbl->extended_stats) {
    if (def.stat_id == it->second.stat_id) {
      return ResolvedExtendedStat{tbl->table_id, def};
    }
  }
  return Status::Error(
      SqlState::UNDEFINED_OBJECT,
      "statistics object \"" + std::string(stat_name) + "\" does not exist");
}

Result<ResolvedExtendedStat> Catalog::ResolveExtendedStat(
    std::string_view schema_name, std::string_view stat_name,
    CatalogReadContext ctx) const {
  auto snap = SnapshotForContext(ctx);
  if (!schema_name.empty()) {
    if (schema_name != kPgCatalogSchema &&
        !snap->schema_id_by_name.contains(schema_name)) {
      return Status::Error(
          SqlState::INVALID_SCHEMA_NAME,
          "schema \"" + std::string(schema_name) + "\" does not exist");
    }
    return GetExtendedStat(schema_name, stat_name, ctx);
  }

  for (const std::string& sch :
       ResolveEffectiveSearchPathInSnap(*snap, ctx.search_path, false)) {
    if (sch == kPgCatalogSchema) {
      continue;
    }
    if (const auto it = snap->ext_stat_loc_by_name.find(
            CatalogSchemaObjectView{sch, stat_name});
        it != snap->ext_stat_loc_by_name.end()) {
      const auto& tbl = snap->tables_by_id.at(it->second.table_id);
      for (const ExtendedStatDef& def : tbl->extended_stats) {
        if (def.stat_id == it->second.stat_id) {
          return ResolvedExtendedStat{tbl->table_id, def};
        }
      }
    }
  }

  return Status::Error(
      SqlState::UNDEFINED_OBJECT,
      "statistics object \"" + std::string(stat_name) + "\" does not exist");
}

std::vector<ResolvedExtendedStat> Catalog::ListExtendedStats(
    CatalogReadContext ctx) const {
  auto snap = SnapshotForContext(ctx);
  std::vector<ResolvedExtendedStat> out;
  for (const auto& [tid, tbl] : snap->tables_by_id) {
    if (!tbl) {
      continue;
    }
    for (const ExtendedStatDef& def : tbl->extended_stats) {
      out.push_back(ResolvedExtendedStat{tid, def});
    }
  }
  std::sort(out.begin(), out.end(),
            [](const ResolvedExtendedStat& a, const ResolvedExtendedStat& b) {
              return a.def.stat_id < b.def.stat_id;
            });
  return out;
}

std::vector<std::shared_ptr<const TableCatalogEntry>>
Catalog::ListTablesWithExtendedStatsInSchema(std::string_view schema_name,
                                             CatalogReadContext ctx) const {
  const std::string_view norm_schema = NormalizeSchema(schema_name);
  auto snap = SnapshotForContext(ctx);
  std::vector<std::shared_ptr<const TableCatalogEntry>> out;
  for (const auto& [tid, tbl] : snap->tables_by_id) {
    (void)tid;
    if (!tbl) {
      continue;
    }
    for (const ExtendedStatDef& def : tbl->extended_stats) {
      if (def.schema_name == norm_schema) {
        out.push_back(tbl);
        break;
      }
    }
  }
  std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
    return a->table_id < b->table_id;
  });
  return out;
}

std::string Catalog::SynthesizeAnonymousStatName(
    std::string_view schema_name, std::string_view table_name,
    const std::vector<std::string>& col_names, CatalogReadContext ctx) const {
  constexpr size_t kMaxPgIdentBytes = 63;
  const std::string_view norm_schema = NormalizeSchema(schema_name);

  std::string stem(table_name);
  for (const std::string& col : col_names) {
    stem.push_back('_');
    stem.append(col);
  }
  const std::string suffix = "_stat";

  auto make_candidate = [&](uint32_t seq) -> std::string {
    std::string tail = suffix;
    if (seq > 0) {
      tail.push_back('_');
      tail += std::to_string(seq);
    }
    const size_t max_stem =
        (kMaxPgIdentBytes > tail.size()) ? (kMaxPgIdentBytes - tail.size()) : 1;
    size_t cut = std::min(stem.size(), max_stem);
    if (cut < stem.size()) {
      while (cut > 0 &&
             (static_cast<unsigned char>(stem[cut]) & 0xC0u) == 0x80u) {
        --cut;
      }
    }
    std::string cand = stem.substr(0, cut);
    cand += tail;
    return cand;
  };

  auto snap = SnapshotForContext(ctx);
  for (uint32_t seq = 0; seq < 1000000; ++seq) {
    std::string cand = make_candidate(seq);
    if (!snap->ext_stat_loc_by_name.contains(
            CatalogSchemaObjectView{norm_schema, cand})) {
      return cand;
    }
  }
  return make_candidate(1000000);
}

// =============================================================================
// Schema, View, Composite Type & `search_path` Resolution Lookups
// =============================================================================

std::vector<std::string> Catalog::ResolveEffectiveSearchPath(
    bool prepend_implicit_pg_catalog, CatalogReadContext ctx) const {
  auto snap = SnapshotForContext(ctx);
  return ResolveEffectiveSearchPathInSnap(*snap, ctx.search_path,
                                          prepend_implicit_pg_catalog);
}

Result<std::string> Catalog::ResolveCreationSchema(
    std::string_view explicit_schema, CatalogReadContext ctx) const {
  auto snap = SnapshotForContext(ctx);
  if (!explicit_schema.empty()) {
    if (explicit_schema == kPgCatalogSchema ||
        IsReservedSchemaName(explicit_schema)) {
      return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                           "cannot create object in system schema \"" +
                               std::string(explicit_schema) + "\"");
    }
    if (!snap->schema_id_by_name.contains(explicit_schema)) {
      return Status::Error(
          SqlState::INVALID_SCHEMA_NAME,
          "schema \"" + std::string(explicit_schema) + "\" does not exist");
    }
    return std::string(explicit_schema);
  }

  for (const std::string& sch :
       ResolveEffectiveSearchPathInSnap(*snap, ctx.search_path, false)) {
    if (sch == kPgCatalogSchema) {
      continue;
    }
    return sch;
  }

  return Status::Error(SqlState::INVALID_SCHEMA_NAME,
                       "no schema has been selected to create in");
}

Result<ResolvedRelation> Catalog::ResolveRelation(
    std::string_view explicit_schema, std::string_view name,
    CatalogReadContext ctx) const {
  auto snap = SnapshotForContext(ctx);

  auto lookup_in_schema = [&](std::string_view sch) -> ResolvedRelation {
    if (sch == kPgCatalogSchema) {
      if (LookupVirtualCatalogTable(name) != nullptr) {
        return ResolvedRelation{
            .kind = ResolvedRelationKind::VIRTUAL_PG_CATALOG,
            .schema_name = std::string(kPgCatalogSchema),
        };
      }
      return ResolvedRelation{};
    }
    if (const auto tit =
            snap->table_id_by_name.find(CatalogSchemaObjectView{sch, name});
        tit != snap->table_id_by_name.end()) {
      return ResolvedRelation{
          .kind = ResolvedRelationKind::TABLE,
          .schema_name = std::string(sch),
          .table = snap->tables_by_id.at(tit->second),
      };
    }
    if (const auto vit =
            snap->view_id_by_name.find(CatalogSchemaObjectView{sch, name});
        vit != snap->view_id_by_name.end()) {
      return ResolvedRelation{
          .kind = ResolvedRelationKind::VIEW,
          .schema_name = std::string(sch),
          .view = snap->views_by_id.at(vit->second),
      };
    }
    if (const auto mvit =
            snap->matview_id_by_name.find(CatalogSchemaObjectView{sch, name});
        mvit != snap->matview_id_by_name.end()) {
      return ResolvedRelation{
          .kind = ResolvedRelationKind::MATVIEW,
          .schema_name = std::string(sch),
          .matview = snap->matviews_by_id.at(mvit->second),
      };
    }
    if (const auto sit =
            snap->seq_id_by_name.find(CatalogSchemaObjectView{sch, name});
        sit != snap->seq_id_by_name.end()) {
      return ResolvedRelation{
          .kind = ResolvedRelationKind::SEQUENCE,
          .schema_name = std::string(sch),
          .sequence = snap->sequences_by_id.at(sit->second),
      };
    }
    return ResolvedRelation{};
  };

  if (!explicit_schema.empty()) {
    if (explicit_schema != kPgCatalogSchema &&
        !snap->schema_id_by_name.contains(explicit_schema)) {
      return Status::Error(
          SqlState::INVALID_SCHEMA_NAME,
          "schema \"" + std::string(explicit_schema) + "\" does not exist");
    }
    return lookup_in_schema(explicit_schema);
  }

  bool searched_pg_catalog = false;
  for (const std::string& sch :
       ResolveEffectiveSearchPathInSnap(*snap, ctx.search_path,
                                        /*prepend_implicit_pg_catalog=*/
                                        false)) {
    if (sch == kPgCatalogSchema) {
      searched_pg_catalog = true;
    }
    ResolvedRelation rel = lookup_in_schema(sch);
    if (rel.kind != ResolvedRelationKind::NONE) {
      return rel;
    }
  }
  if (!searched_pg_catalog) {
    ResolvedRelation pg_rel = lookup_in_schema(kPgCatalogSchema);
    if (pg_rel.kind != ResolvedRelationKind::NONE) {
      return pg_rel;
    }
  }

  return ResolvedRelation{};
}

Result<std::shared_ptr<const TableCatalogEntry>> Catalog::ResolveTable(
    std::string_view explicit_schema, std::string_view name,
    CatalogReadContext ctx) const {
  auto rel_res = ResolveRelation(explicit_schema, name, ctx);
  if (!rel_res.ok()) {
    return rel_res.status();
  }
  const ResolvedRelation& rel = rel_res.value();
  if (rel.kind == ResolvedRelationKind::NONE) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "relation \"" +
            (explicit_schema.empty()
                 ? std::string(name)
                 : (std::string(explicit_schema) + "." + std::string(name))) +
            "\" does not exist");
  }
  if (rel.kind == ResolvedRelationKind::TABLE && rel.table != nullptr) {
    return rel.table;
  }
  return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                       "\"" + std::string(name) + "\" is not a table");
}

Result<std::shared_ptr<const ViewCatalogEntry>> Catalog::ResolveView(
    std::string_view explicit_schema, std::string_view name,
    CatalogReadContext ctx) const {
  auto rel_res = ResolveRelation(explicit_schema, name, ctx);
  if (!rel_res.ok()) {
    return rel_res.status();
  }
  const ResolvedRelation& rel = rel_res.value();
  if (rel.kind == ResolvedRelationKind::NONE) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "view \"" +
            (explicit_schema.empty()
                 ? std::string(name)
                 : (std::string(explicit_schema) + "." + std::string(name))) +
            "\" does not exist");
  }
  if (rel.kind == ResolvedRelationKind::VIEW && rel.view != nullptr) {
    return rel.view;
  }
  return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                       "\"" + std::string(name) + "\" is not a view");
}

Result<std::shared_ptr<const MaterializedViewCatalogEntry>>
Catalog::ResolveMaterializedView(std::string_view explicit_schema,
                                 std::string_view name,
                                 CatalogReadContext ctx) const {
  auto rel_res = ResolveRelation(explicit_schema, name, ctx);
  if (!rel_res.ok()) {
    return rel_res.status();
  }
  const ResolvedRelation& rel = rel_res.value();
  if (rel.kind == ResolvedRelationKind::NONE) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "materialized view \"" +
            (explicit_schema.empty()
                 ? std::string(name)
                 : (std::string(explicit_schema) + "." + std::string(name))) +
            "\" does not exist");
  }
  if (rel.kind == ResolvedRelationKind::MATVIEW && rel.matview != nullptr) {
    return rel.matview;
  }
  return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                       "\"" + std::string(name) +
                           "\" is not a materialized view");
}

Result<SequenceCatalogEntry> Catalog::ResolveSequence(
    std::string_view explicit_schema, std::string_view name,
    CatalogReadContext ctx) const {
  auto rel_res = ResolveRelation(explicit_schema, name, ctx);
  if (!rel_res.ok()) {
    return rel_res.status();
  }
  const ResolvedRelation& rel = rel_res.value();
  if (rel.kind == ResolvedRelationKind::NONE) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "relation \"" +
            (explicit_schema.empty()
                 ? std::string(name)
                 : (std::string(explicit_schema) + "." + std::string(name))) +
            "\" does not exist");
  }
  if (rel.kind == ResolvedRelationKind::SEQUENCE && rel.sequence.has_value()) {
    return *rel.sequence;
  }
  return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                       "\"" + std::string(name) + "\" is not a sequence");
}

Result<IndexCatalogEntry> Catalog::ResolveIndex(
    std::string_view explicit_schema, std::string_view index_name,
    CatalogReadContext ctx) const {
  auto snap = SnapshotForContext(ctx);
  if (!explicit_schema.empty()) {
    if (explicit_schema != kPgCatalogSchema &&
        !snap->schema_id_by_name.contains(explicit_schema)) {
      return Status::Error(
          SqlState::INVALID_SCHEMA_NAME,
          "schema \"" + std::string(explicit_schema) + "\" does not exist");
    }
    return GetIndex(explicit_schema, index_name, ctx);
  }

  for (const std::string& sch :
       ResolveEffectiveSearchPathInSnap(*snap, ctx.search_path, false)) {
    if (sch == kPgCatalogSchema) {
      continue;
    }
    if (const auto it = snap->index_loc_by_name.find(
            CatalogSchemaObjectView{sch, index_name});
        it != snap->index_loc_by_name.end()) {
      const auto& tbl = snap->tables_by_id.at(it->second.table_id);
      for (const IndexCatalogEntry& idx : tbl->indexes) {
        if (idx.index_id == it->second.index_id) {
          return idx;
        }
      }
    }
  }

  return Status::Error(
      SqlState::UNDEFINED_OBJECT,
      "index \"" + std::string(index_name) + "\" does not exist");
}

Result<SchemaCatalogEntry> Catalog::GetSchema(std::string_view schema_name,
                                              CatalogReadContext ctx) const {
  auto snap = SnapshotForContext(ctx);
  const auto it = snap->schema_id_by_name.find(schema_name);
  if (it == snap->schema_id_by_name.end()) {
    return Status::Error(
        SqlState::INVALID_SCHEMA_NAME,
        "schema \"" + std::string(schema_name) + "\" does not exist");
  }
  return snap->schemas_by_id.at(it->second);
}

bool Catalog::SchemaExists(std::string_view schema_name,
                           CatalogReadContext ctx) const {
  if (schema_name == kPgCatalogSchema) {
    return true;
  }
  auto snap = SnapshotForContext(ctx);
  return snap->schema_id_by_name.contains(schema_name);
}

std::optional<int64_t> Catalog::GetSchemaOid(std::string_view schema_name,
                                             CatalogReadContext ctx) const {
  if (schema_name == kPgCatalogSchema) {
    return kPgCatalogNsOid;
  }
  auto snap = SnapshotForContext(ctx);
  const auto it = snap->schema_id_by_name.find(schema_name);
  if (it == snap->schema_id_by_name.end()) {
    return std::nullopt;
  }
  return PgSchemaOid(it->second);
}

std::vector<SchemaCatalogEntry> Catalog::ListSchemas(
    CatalogReadContext ctx) const {
  auto snap = SnapshotForContext(ctx);
  std::vector<SchemaCatalogEntry> out;
  out.reserve(snap->schemas_by_id.size());
  for (const auto& [sid, sch] : snap->schemas_by_id) {
    (void)sid;
    out.push_back(sch);
  }
  std::sort(out.begin(), out.end(),
            [](const SchemaCatalogEntry& a, const SchemaCatalogEntry& b) {
              return a.schema_id < b.schema_id;
            });
  return out;
}

Result<std::shared_ptr<const ViewCatalogEntry>> Catalog::GetView(
    std::string_view schema, std::string_view name,
    CatalogReadContext ctx) const {
  const std::string_view norm_schema = NormalizeSchema(schema);
  auto snap = SnapshotForContext(ctx);
  const auto it =
      snap->view_id_by_name.find(CatalogSchemaObjectView{norm_schema, name});
  if (it == snap->view_id_by_name.end()) {
    return Status::Error(SqlState::UNDEFINED_TABLE,
                         "view \"" + std::string(norm_schema) + "." +
                             std::string(name) + "\" does not exist");
  }
  return snap->views_by_id.at(it->second);
}

Result<std::shared_ptr<const ViewCatalogEntry>> Catalog::GetViewById(
    uint32_t view_id, CatalogReadContext ctx) const {
  auto snap = SnapshotForContext(ctx);
  const auto it = snap->views_by_id.find(view_id);
  if (it == snap->views_by_id.end() || !it->second) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "view with id " + std::to_string(view_id) + " does not exist");
  }
  return it->second;
}

std::vector<std::shared_ptr<const ViewCatalogEntry>> Catalog::ListViews(
    CatalogReadContext ctx) const {
  auto snap = SnapshotForContext(ctx);
  std::vector<std::shared_ptr<const ViewCatalogEntry>> out;
  out.reserve(snap->views_by_id.size());
  for (const auto& [vid, v] : snap->views_by_id) {
    (void)vid;
    if (v) {
      out.push_back(v);
    }
  }
  std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
    return a->view_id < b->view_id;
  });
  return out;
}

std::vector<std::shared_ptr<const ViewCatalogEntry>> Catalog::ListViewsInSchema(
    std::string_view schema, CatalogReadContext ctx) const {
  const std::string_view norm_schema = NormalizeSchema(schema);
  auto all = ListViews(ctx);
  std::erase_if(all, [&](const auto& v) {
    return v == nullptr || v->schema_name != norm_schema;
  });
  return all;
}

std::vector<std::shared_ptr<const TableCatalogEntry>>
Catalog::ListTablesInSchema(std::string_view schema,
                            CatalogReadContext ctx) const {
  const std::string_view norm_schema = NormalizeSchema(schema);
  auto all = ListTables(ctx);
  std::erase_if(all, [&](const auto& t) {
    return t == nullptr || t->schema_name != norm_schema;
  });
  return all;
}

std::vector<SequenceCatalogEntry> Catalog::ListSequencesInSchema(
    std::string_view schema, CatalogReadContext ctx) const {
  const std::string_view norm_schema = NormalizeSchema(schema);
  auto all = ListSequences(ctx);
  std::erase_if(all, [&](const SequenceCatalogEntry& s) {
    return s.schema_name != norm_schema;
  });
  return all;
}

std::vector<std::shared_ptr<const ViewCatalogEntry>>
Catalog::ListDependentViewsOfTable(uint32_t table_id,
                                   CatalogReadContext ctx) const {
  auto all = ListViews(ctx);
  std::erase_if(all, [&](const auto& v) {
    return v == nullptr ||
           std::find(v->dep_table_ids.begin(), v->dep_table_ids.end(),
                     table_id) == v->dep_table_ids.end();
  });
  return all;
}

std::vector<std::shared_ptr<const ViewCatalogEntry>>
Catalog::ListDependentViewsOfTableColumn(uint32_t table_id, uint32_t col_id,
                                         CatalogReadContext ctx) const {
  auto all = ListViews(ctx);
  const std::pair<uint32_t, uint32_t> target{table_id, col_id};
  std::erase_if(all, [&](const auto& v) {
    return v == nullptr ||
           std::find(v->dep_table_cols.begin(), v->dep_table_cols.end(),
                     target) == v->dep_table_cols.end();
  });
  return all;
}

std::vector<std::shared_ptr<const ViewCatalogEntry>>
Catalog::ListDependentViewsOfView(uint32_t view_id,
                                  CatalogReadContext ctx) const {
  auto all = ListViews(ctx);
  std::erase_if(all, [&](const auto& v) {
    return v == nullptr ||
           std::find(v->dep_view_ids.begin(), v->dep_view_ids.end(), view_id) ==
               v->dep_view_ids.end();
  });
  return all;
}

std::vector<std::shared_ptr<const ViewCatalogEntry>>
Catalog::ListDependentViewsOfMatview(uint32_t matview_id,
                                     CatalogReadContext ctx) const {
  auto all = ListViews(ctx);
  std::erase_if(all, [&](const auto& v) {
    return v == nullptr ||
           std::find(v->dep_matview_ids.begin(), v->dep_matview_ids.end(),
                     matview_id) == v->dep_matview_ids.end();
  });
  return all;
}

Result<std::shared_ptr<const MaterializedViewCatalogEntry>>
Catalog::GetMaterializedView(std::string_view schema, std::string_view name,
                             CatalogReadContext ctx) const {
  const std::string_view norm_schema = NormalizeSchema(schema);
  auto snap = SnapshotForContext(ctx);
  const auto it =
      snap->matview_id_by_name.find(CatalogSchemaObjectView{norm_schema, name});
  if (it == snap->matview_id_by_name.end()) {
    return Status::Error(SqlState::UNDEFINED_TABLE,
                         "materialized view \"" + std::string(norm_schema) +
                             "." + std::string(name) + "\" does not exist");
  }
  return snap->matviews_by_id.at(it->second);
}

Result<std::shared_ptr<const MaterializedViewCatalogEntry>>
Catalog::GetMaterializedViewById(uint32_t matview_id,
                                 CatalogReadContext ctx) const {
  auto snap = SnapshotForContext(ctx);
  const auto it = snap->matviews_by_id.find(matview_id);
  if (it == snap->matviews_by_id.end() || !it->second) {
    return Status::Error(SqlState::UNDEFINED_TABLE,
                         "materialized view with id " +
                             std::to_string(matview_id) + " does not exist");
  }
  return it->second;
}

std::vector<std::shared_ptr<const MaterializedViewCatalogEntry>>
Catalog::ListMaterializedViews(CatalogReadContext ctx) const {
  auto snap = SnapshotForContext(ctx);
  std::vector<std::shared_ptr<const MaterializedViewCatalogEntry>> out;
  out.reserve(snap->matviews_by_id.size());
  for (const auto& [mvid, mv] : snap->matviews_by_id) {
    (void)mvid;
    if (mv) {
      out.push_back(mv);
    }
  }
  std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
    return a->matview_id < b->matview_id;
  });
  return out;
}

std::vector<std::shared_ptr<const MaterializedViewCatalogEntry>>
Catalog::ListMaterializedViewsInSchema(std::string_view schema,
                                       CatalogReadContext ctx) const {
  const std::string_view norm_schema = NormalizeSchema(schema);
  auto all = ListMaterializedViews(ctx);
  std::erase_if(all, [&](const auto& mv) {
    return mv == nullptr || mv->schema_name != norm_schema;
  });
  return all;
}

std::vector<std::shared_ptr<const MaterializedViewCatalogEntry>>
Catalog::ListDependentMatviewsOfTable(uint32_t table_id,
                                      CatalogReadContext ctx) const {
  auto snap = SnapshotForContext(ctx);
  const auto it = snap->caggs_by_source_table_id.find(table_id);
  if (it == snap->caggs_by_source_table_id.end()) {
    return {};
  }
  std::vector<std::shared_ptr<const MaterializedViewCatalogEntry>> out;
  out.reserve(it->second.size());
  for (uint32_t mvid : it->second) {
    if (const auto mvit = snap->matviews_by_id.find(mvid);
        mvit != snap->matviews_by_id.end() && mvit->second != nullptr) {
      out.push_back(mvit->second);
    }
  }
  return out;
}

std::vector<std::shared_ptr<const MaterializedViewCatalogEntry>>
Catalog::ListDependentMatviewsOfTableColumn(uint32_t table_id, uint32_t col_id,
                                            CatalogReadContext ctx) const {
  auto all = ListDependentMatviewsOfTable(table_id, ctx);
  std::erase_if(all, [&](const auto& mv) {
    return mv == nullptr ||
           std::find(mv->dep_source_col_ids.begin(),
                     mv->dep_source_col_ids.end(),
                     col_id) == mv->dep_source_col_ids.end();
  });
  return all;
}

std::vector<std::shared_ptr<const MaterializedViewCatalogEntry>>
Catalog::GetDependentCaggsForTable(uint32_t table_id, uint32_t parent_table_id,
                                   CatalogReadContext ctx) const {
  auto snap = SnapshotForContext(ctx);
  if (snap->caggs_by_source_table_id.empty()) {
    return {};
  }

  std::vector<std::shared_ptr<const MaterializedViewCatalogEntry>> out;
  auto append_for = [&](uint32_t tid) {
    if (tid == 0) {
      return;
    }
    const auto it = snap->caggs_by_source_table_id.find(tid);
    if (it == snap->caggs_by_source_table_id.end()) {
      return;
    }
    for (uint32_t mvid : it->second) {
      if (const auto mvit = snap->matviews_by_id.find(mvid);
          mvit != snap->matviews_by_id.end() && mvit->second != nullptr) {
        out.push_back(mvit->second);
      }
    }
  };

  append_for(table_id);
  if (parent_table_id != 0 && parent_table_id != table_id) {
    append_for(parent_table_id);
  }
  return out;
}

std::shared_ptr<const MaterializedViewCatalogEntry>
Catalog::GetMatviewByBackingTableId(uint32_t backing_table_id,
                                    CatalogReadContext ctx) const {
  auto snap = SnapshotForContext(ctx);
  const auto it = snap->matview_by_backing_table_id.find(backing_table_id);
  if (it == snap->matview_by_backing_table_id.end()) {
    return nullptr;
  }
  const auto mvit = snap->matviews_by_id.find(it->second);
  return (mvit != snap->matviews_by_id.end()) ? mvit->second : nullptr;
}

std::vector<std::shared_ptr<const ViewCatalogEntry>>
Catalog::CollectTransitiveDependentViewsReverseTopo(
    std::span<const std::shared_ptr<const ViewCatalogEntry>> seed_views,
    CatalogReadContext ctx) const {
  std::vector<std::shared_ptr<const ViewCatalogEntry>> ordered;
  std::unordered_set<uint32_t> visited;

  auto dfs = [&](auto&& self,
                 const std::shared_ptr<const ViewCatalogEntry>& view) -> void {
    if (view == nullptr || !visited.insert(view->view_id).second) {
      return;
    }
    for (const auto& dep_view : ListDependentViewsOfView(view->view_id, ctx)) {
      self(self, dep_view);
    }
    ordered.push_back(view);
  };

  for (const auto& seed : seed_views) {
    dfs(dfs, seed);
  }
  return ordered;
}

std::vector<std::shared_ptr<const ViewCatalogEntry>>
Catalog::ListViewsDependingOnSchema(std::string_view schema,
                                    CatalogReadContext ctx) const {
  auto snap = SnapshotForContext(ctx);
  std::unordered_set<uint32_t> tids;
  std::unordered_set<uint32_t> vids;
  std::unordered_set<uint32_t> mvids;
  std::unordered_set<uint32_t> typids;
  for (const auto& [tid, tbl] : snap->tables_by_id) {
    if (tbl != nullptr && tbl->schema_name == schema) {
      tids.insert(tid);
    }
  }
  for (const auto& [vid, v] : snap->views_by_id) {
    if (v != nullptr && v->schema_name == schema) {
      vids.insert(vid);
    }
  }
  for (const auto& [mvid, mv] : snap->matviews_by_id) {
    if (mv != nullptr && mv->schema_name == schema) {
      mvids.insert(mvid);
    }
  }
  for (const auto& [typid, ct] : snap->types_by_id) {
    if (ct != nullptr && ct->schema_name == schema) {
      typids.insert(typid);
    }
  }

  std::vector<std::shared_ptr<const ViewCatalogEntry>> out;
  for (const auto& [vid, v] : snap->views_by_id) {
    (void)vid;
    if (!v) {
      continue;
    }
    bool dep = false;
    for (uint32_t dt : v->dep_table_ids) {
      if (tids.contains(dt)) {
        dep = true;
        break;
      }
    }
    if (!dep) {
      for (uint32_t dv : v->dep_view_ids) {
        if (vids.contains(dv)) {
          dep = true;
          break;
        }
      }
    }
    if (!dep) {
      for (uint32_t dmv : v->dep_matview_ids) {
        if (mvids.contains(dmv)) {
          dep = true;
          break;
        }
      }
    }
    if (!dep) {
      for (uint32_t dy : v->dep_type_ids) {
        if (typids.contains(dy)) {
          dep = true;
          break;
        }
      }
    }
    if (dep) {
      out.push_back(v);
    }
  }
  std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
    return a->view_id < b->view_id;
  });
  return out;
}

Result<std::shared_ptr<const CompositeTypeEntry>> Catalog::ResolveCompositeType(
    std::string_view explicit_schema, std::string_view type_name,
    CatalogReadContext ctx) const {
  auto snap = SnapshotForContext(ctx);
  if (!explicit_schema.empty()) {
    if (explicit_schema != kPgCatalogSchema &&
        !snap->schema_id_by_name.contains(explicit_schema)) {
      return Status::Error(
          SqlState::INVALID_SCHEMA_NAME,
          "schema \"" + std::string(explicit_schema) + "\" does not exist");
    }
    return GetCompositeType(explicit_schema, type_name, ctx);
  }

  for (const std::string& sch :
       ResolveEffectiveSearchPathInSnap(*snap, ctx.search_path, false)) {
    if (sch == kPgCatalogSchema) {
      continue;
    }
    if (const auto it =
            snap->type_id_by_name.find(CatalogSchemaObjectView{sch, type_name});
        it != snap->type_id_by_name.end()) {
      return snap->types_by_id.at(it->second);
    }
  }

  return Status::Error(
      SqlState::UNDEFINED_OBJECT,
      "type \"" + std::string(type_name) + "\" does not exist");
}

Result<std::shared_ptr<const CompositeTypeEntry>> Catalog::GetCompositeType(
    std::string_view schema, std::string_view type_name,
    CatalogReadContext ctx) const {
  const std::string_view norm_schema = NormalizeSchema(schema);
  auto snap = SnapshotForContext(ctx);
  const auto it = snap->type_id_by_name.find(
      CatalogSchemaObjectView{norm_schema, type_name});
  if (it == snap->type_id_by_name.end()) {
    return Status::Error(SqlState::UNDEFINED_OBJECT,
                         "type \"" + std::string(norm_schema) + "." +
                             std::string(type_name) + "\" does not exist");
  }
  return snap->types_by_id.at(it->second);
}

Result<std::shared_ptr<const CompositeTypeEntry>>
Catalog::GetCompositeTypeByOid(uint32_t type_id, CatalogReadContext ctx) const {
  auto snap = SnapshotForContext(ctx);
  const auto it = snap->types_by_id.find(type_id);
  if (it == snap->types_by_id.end() || !it->second) {
    return Status::Error(
        SqlState::UNDEFINED_OBJECT,
        "type with oid " + std::to_string(type_id) + " does not exist");
  }
  return it->second;
}

std::vector<std::shared_ptr<const CompositeTypeEntry>>
Catalog::ListCompositeTypes(CatalogReadContext ctx) const {
  auto snap = SnapshotForContext(ctx);
  std::vector<std::shared_ptr<const CompositeTypeEntry>> out;
  out.reserve(snap->types_by_id.size());
  for (const auto& [typid, ct] : snap->types_by_id) {
    (void)typid;
    if (ct) {
      out.push_back(ct);
    }
  }
  std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
    return a->type_id < b->type_id;
  });
  return out;
}

std::vector<std::shared_ptr<const CompositeTypeEntry>>
Catalog::ListCompositeTypesInSchema(std::string_view schema,
                                    CatalogReadContext ctx) const {
  const std::string_view norm_schema = NormalizeSchema(schema);
  auto all = ListCompositeTypes(ctx);
  std::erase_if(all, [&](const auto& ct) {
    return ct == nullptr || ct->schema_name != norm_schema;
  });
  return all;
}

// =============================================================================
// Optimizer Statistics & AUTO-ANALYZE Delegation
// =============================================================================

Status Catalog::UpdateTableStats(const TableStats& stats,
                                 std::optional<uint64_t> analyzed_at_mods,
                                 bool force_bump_version, Transaction* txn,
                                 std::optional<uint64_t> analyzed_read_ts) {
  const uint32_t tid = stats.table_id;
  const Transaction* viewer_txn = txn;

  // Reject `ANALYZE` targeting uncommitted transactional DDL changes so
  // uncommitted schema/stats never leak into global `cf_sys["stats:<tid>"]`.
  if (viewer_txn != nullptr &&
      (viewer_txn->HasMetaWrites() || !viewer_txn->ddl_journal().Empty())) {
    auto committed = store_->CommittedSnapshot();
    auto visible = store_->VisibleSnapshot(viewer_txn);
    const auto vis_it = visible->tables_by_id.find(tid);
    if (vis_it == visible->tables_by_id.end() || !vis_it->second) {
      return Status::Error(
          SqlState::UNDEFINED_TABLE,
          "table with id " + std::to_string(tid) + " does not exist");
    }
    const auto comm_it = committed->tables_by_id.find(tid);
    if (comm_it == committed->tables_by_id.end() ||
        comm_it->second != vis_it->second ||
        viewer_txn->ddl_journal().HasClearedStatsForTable(tid)) {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "ANALYZE cannot run on uncommitted transactional DDL changes");
    }
  }

  return stats_mgr_->UpdateTableStats(
      stats,
      [this](uint32_t table_id) -> std::shared_ptr<const TableCatalogEntry> {
        auto committed = store_->CommittedSnapshot();
        const auto it = committed->tables_by_id.find(table_id);
        return (it != committed->tables_by_id.end()) ? it->second : nullptr;
      },
      analyzed_at_mods, force_bump_version, analyzed_read_ts);
}

bool Catalog::IsTableStatsVisibleForTxn(uint32_t table_id,
                                        const Transaction* viewer_txn) const {
  if (viewer_txn == nullptr) {
    return true;
  }
  if (viewer_txn->ddl_journal().HasClearedStatsForTable(table_id)) {
    return false;
  }
  const bool is_historical = store_->IsHistoricalSnapshot(viewer_txn);
  if (is_historical || viewer_txn->HasMetaWrites()) {
    const auto [visible, latest] =
        store_->VisibleAndCommittedSnapshots(viewer_txn);
    const auto vis_it = visible->tables_by_id.find(table_id);
    const auto latest_it = latest->tables_by_id.find(table_id);
    if (vis_it == visible->tables_by_id.end() ||
        latest_it == latest->tables_by_id.end() || vis_it->second == nullptr ||
        latest_it->second == nullptr) {
      return false;
    }
    if (is_historical) {
      if (vis_it->second->effective_storage_id() !=
          latest_it->second->effective_storage_id()) {
        return false;
      }
      const auto vis_ep_it = visible->table_epochs.find(table_id);
      const auto latest_ep_it = latest->table_epochs.find(table_id);
      const uint64_t vis_epoch = (vis_ep_it != visible->table_epochs.end())
                                     ? vis_ep_it->second.schema_epoch
                                     : 0u;
      const uint64_t latest_epoch = (latest_ep_it != latest->table_epochs.end())
                                        ? latest_ep_it->second.schema_epoch
                                        : 0u;
      if (vis_epoch != latest_epoch) {
        return false;
      }
    }
  }
  return true;
}

std::shared_ptr<const TableStats> Catalog::GetTableStats(
    uint32_t table_id, const Transaction* txn) const {
  if (!IsTableStatsVisibleForTxn(table_id, txn)) {
    return nullptr;
  }
  return stats_mgr_->GetTableStats(table_id);
}

LiveTableStatsView Catalog::GetLiveTableStats(uint32_t table_id,
                                              const Transaction* txn) const {
  if (!IsTableStatsVisibleForTxn(table_id, txn)) {
    return LiveTableStatsView{};
  }
  return stats_mgr_->GetLiveTableStats(table_id);
}

void Catalog::BeginAnalyze(uint32_t table_id) {
  stats_mgr_->BeginAnalyze(table_id);
}

void Catalog::AbortAnalyze(uint32_t table_id) noexcept {
  stats_mgr_->AbortAnalyze(table_id);
}

Status Catalog::FlushDirtyMutationCounters() {
  return stats_mgr_->FlushDirtyMutationCounters();
}

void Catalog::RecordCommittedTableMutations(
    const std::unordered_map<uint32_t, TableCommitStatsDelta>& deltas) {
  stats_mgr_->RecordCommittedTableMutations(deltas);
}

uint64_t Catalog::SnapshotTableModificationCount(
    uint32_t table_id) const noexcept {
  return stats_mgr_->SnapshotTableModificationCount(table_id);
}

uint64_t Catalog::GetTablePendingModifications(
    uint32_t table_id) const noexcept {
  return stats_mgr_->GetTablePendingModifications(table_id);
}

void Catalog::ResetTableMutations(uint32_t table_id) noexcept {
  stats_mgr_->ResetTableMutations(table_id);
}

void Catalog::EraseTableMutations(uint32_t table_id) noexcept {
  stats_mgr_->EraseTableMutations(table_id);
}

std::vector<uint32_t> Catalog::GetTablesDueForAutoAnalyze(
    uint64_t threshold, double scale_factor) const {
  auto committed = store_->CommittedSnapshot();
  return stats_mgr_->GetTablesDueForAutoAnalyze(
      threshold, scale_factor, [&](uint32_t tid) -> bool {
        const auto it = committed->tables_by_id.find(tid);
        return it != committed->tables_by_id.end() && it->second != nullptr &&
               it->second->schema_name != kPgCatalogSchema;
      });
}

uint64_t Catalog::ddl_epoch(const Transaction* viewer_txn) const noexcept {
  return store_->ddl_epoch(viewer_txn);
}

uint64_t Catalog::schema_ddl_epoch(
    const Transaction* viewer_txn) const noexcept {
  return store_->schema_ddl_epoch(viewer_txn);
}

uint64_t Catalog::GetTableSchemaEpoch(
    uint32_t table_id, const Transaction* viewer_txn) const noexcept {
  return store_->GetTableSchemaEpoch(table_id, viewer_txn);
}

uint64_t Catalog::GetTableReplicaEpoch(
    uint32_t table_id, const Transaction* viewer_txn) const noexcept {
  return store_->GetTableReplicaEpoch(table_id, viewer_txn);
}

uint64_t Catalog::GetTableTopologyEpoch(
    uint32_t table_id, const Transaction* viewer_txn) const noexcept {
  return store_->GetTableTopologyEpoch(table_id, viewer_txn);
}

uint64_t Catalog::GetTableStorageGenEpoch(
    uint32_t table_id, const Transaction* viewer_txn) const noexcept {
  return store_->GetTableStorageGenEpoch(table_id, viewer_txn);
}

uint64_t Catalog::GetTableCaggEpoch(
    uint32_t table_id, const Transaction* viewer_txn) const noexcept {
  return store_->GetTableCaggEpoch(table_id, viewer_txn);
}

std::vector<uint32_t> Catalog::GetChildPartitionIds(
    uint32_t parent_table_id, const Transaction* viewer_txn) const {
  return store_->GetChildPartitionIds(parent_table_id, viewer_txn);
}

std::shared_ptr<const PartitionDirectory> Catalog::GetPartitionDirectory(
    uint32_t parent_table_id, const Transaction* viewer_txn) const {
  return store_->GetPartitionDirectory(parent_table_id, viewer_txn);
}

uint64_t Catalog::GetViewSchemaEpoch(
    uint32_t view_id, const Transaction* viewer_txn) const noexcept {
  return store_->GetViewSchemaEpoch(view_id, viewer_txn);
}

MatviewEpochState Catalog::GetMatviewEpochs(
    uint32_t matview_id, const Transaction* viewer_txn) const noexcept {
  return store_->GetMatviewEpochs(matview_id, viewer_txn);
}

uint64_t Catalog::GetTableStatsVersion(uint32_t table_id) const noexcept {
  return stats_mgr_->GetTableStatsVersion(table_id);
}

// =============================================================================
// Sequence Runtime & `_rowid` Delegation
// =============================================================================

Result<int64_t> Catalog::NextVal(uint32_t seq_id, Transaction* txn) {
  // Hot OLTP fast path: when the transaction has no uncommitted DDL overlay,
  // bypass `CatalogStore::snapshot_mu_` completely and allocate directly from
  // `SequenceManager`'s 64-shard lock-free packed-CAS atomic lease.
  if (txn == nullptr || (!txn->HasMetaWrites() && txn->ddl_journal().Empty())) {
    return seq_mgr_->NextValFastById(seq_id);
  }

  auto [visible, committed] = store_->VisibleAndCommittedSnapshots(txn);
  const auto it = visible->sequences_by_id.find(seq_id);
  if (it == visible->sequences_by_id.end()) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "sequence with id " + std::to_string(seq_id) + " does not exist");
  }
  const bool exists_committed = committed->sequences_by_id.contains(seq_id);
  return seq_mgr_->NextVal(seq_id, it->second, exists_committed, txn);
}

Status Catalog::SetVal(uint32_t seq_id, int64_t val, bool is_called,
                       Transaction* txn) {
  auto [visible, committed] = store_->VisibleAndCommittedSnapshots(txn);
  const auto it = visible->sequences_by_id.find(seq_id);
  if (it == visible->sequences_by_id.end()) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "sequence with id " + std::to_string(seq_id) + " does not exist");
  }
  const bool exists_committed = committed->sequences_by_id.contains(seq_id);
  return seq_mgr_->SetVal(seq_id, it->second, exists_committed, val, is_called,
                          txn);
}

Result<int64_t> Catalog::AllocateRowId(uint32_t table_id, Transaction* txn) {
  // Hot OLTP fast path: bypass `CatalogStore::snapshot_mu_` completely and
  // allocate directly from the eagerly registered `AtomicRowIdSlot` in
  // `SequenceManager` (symmetric with `NextValFastById`, preventing any
  // post-`DROP TABLE` slot resurrection).
  if (txn == nullptr || (!txn->HasMetaWrites() && txn->ddl_journal().Empty())) {
    return seq_mgr_->AllocateRowIdFastById(table_id);
  }

  auto [visible, committed] = store_->VisibleAndCommittedSnapshots(txn);
  if (!visible->tables_by_id.contains(table_id)) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "table with id " + std::to_string(table_id) + " does not exist");
  }
  const bool exists_committed = committed->tables_by_id.contains(table_id);
  return seq_mgr_->AllocateRowId(table_id, exists_committed, txn);
}

Result<int64_t> Catalog::AllocateRowIdRange(uint32_t table_id, uint64_t count,
                                            Transaction* txn) {
  if (count == 0) {
    return int64_t{0};
  }
  if (count == 1) {
    return AllocateRowId(table_id, txn);
  }
  if (txn == nullptr || (!txn->HasMetaWrites() && txn->ddl_journal().Empty())) {
    return seq_mgr_->AllocateRowIdRangeFastById(table_id, count);
  }

  auto [visible, committed] = store_->VisibleAndCommittedSnapshots(txn);
  if (!visible->tables_by_id.contains(table_id)) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "table with id " + std::to_string(table_id) + " does not exist");
  }
  const bool exists_committed = committed->tables_by_id.contains(table_id);
  return seq_mgr_->AllocateRowIdRange(table_id, count, exists_committed, txn);
}

}  // namespace rocksql
