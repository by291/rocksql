// =============================================================================
// catalog/catalog_store.cpp — CatalogStore Lifecycle, Startup Load & RYOW
// =============================================================================
//
// Implements:
//   - UDT `cf_meta` (`0x03`) bootstrap (`schema:1 "public"` at `ts = 0`),
//     startup scan (`LoadFromDisk`), and MVCC snapshot history pruning.
//   - Per-transaction RYOW snapshot caching (`BuildRyowSnapshot`,
//     `GetOrBuildRyowSnapshot`, `VisibleSnapshot`, `OnTxnAborted`).
//   - Epoch / columnar replica-ID allocation and shared static helpers.
// =============================================================================

#include "catalog/catalog_store.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catalog/catalog_codec.hpp"
#include "catalog/catalog_store_internal.hpp"
#include "catalog/deferred_drop_queue.hpp"
#include "catalog/sequence_manager.hpp"
#include "catalog/stats_manager.hpp"
#include "common/obs/logging.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/txn.hpp"

namespace rocksql {
namespace {

[[nodiscard]] inline uint64_t SnapshotReaderHint(
    const Transaction* viewer_txn) noexcept {
  return viewer_txn != nullptr ? viewer_txn->txn_id() : 0;
}

[[nodiscard]] bool ParseUnsignedDecimalU64(std::string_view text,
                                           uint64_t* out) noexcept {
  if (text.empty()) {
    return false;
  }
  uint64_t val = 0;
  const char* begin = text.data();
  const char* end = text.data() + text.size();
  const auto [ptr, ec] = std::from_chars(begin, end, val);
  if (ec != std::errc{} || ptr != end) {
    return false;
  }
  *out = val;
  return true;
}

}  // namespace

namespace catalog_detail {

[[nodiscard]] bool IsValidColumnStorageType(const LogicalType& type) noexcept {
  if (type.id == TypeId::INVALID || type.id == TypeId::SQL_NULL) {
    return false;
  }
  if (type.id == TypeId::NUMERIC) {
    return LogicalType::IsValidNumericSpec(type.precision, type.scale);
  }
  if (type.id == TypeId::ARRAY) {
    return type.extra_info != nullptr &&
           IsValidColumnStorageType(type.ArrayElemType());
  }
  if (type.id == TypeId::STRUCT) {
    const StructTypeInfo* si = type.GetStructInfo();
    if (si == nullptr || si->fields.empty()) {
      return false;
    }
    for (const StructField& f : si->fields) {
      if (f.name.empty() || !IsValidColumnStorageType(f.type)) {
        return false;
      }
    }
  }
  return true;
}

[[nodiscard]] bool LogicalTypeReferencesOid(const LogicalType& t,
                                            uint32_t target_oid) noexcept {
  if (t.id == TypeId::ARRAY && t.extra_info != nullptr) {
    return LogicalTypeReferencesOid(t.ArrayElemType(), target_oid);
  }
  if (t.id == TypeId::STRUCT) {
    const StructTypeInfo* si = t.GetStructInfo();
    if (si == nullptr) {
      return false;
    }
    if (si->type_oid == target_oid) {
      return true;
    }
    for (const StructField& f : si->fields) {
      if (LogicalTypeReferencesOid(f.type, target_oid)) {
        return true;
      }
    }
  }
  return false;
}

Result<std::string> ComputePrefixUpper(std::string_view prefix,
                                       std::string_view context) {
  std::string upper = KeyCodec::PrefixUpperBound(prefix);
  if (upper.empty()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string(context) + ": failed to compute exclusive upper bound");
  }
  return upper;
}

}  // namespace catalog_detail

// =============================================================================
// CatalogStore Lifecycle & Startup Load (`cf_meta` UDT + `cf_sys` Subsystems)
// =============================================================================

CatalogStore::CatalogStore(RocksEngine* engine, bool sync_wal,
                           SequenceManager* seq_mgr, StatsManager* stats_mgr,
                           DeferredDropQueue* drop_queue,
                           PaxSegmentLedger* pax_ledger) noexcept
    : engine_(engine),
      sync_wal_(sync_wal),
      seq_mgr_(seq_mgr),
      stats_mgr_(stats_mgr),
      drop_queue_(drop_queue),
      pax_ledger_(pax_ledger) {
  committed_history_.push_back(
      VersionedCatalogSnapshot{0, std::make_shared<CatalogSnapshot>()});
  snapshot_history_size_.store(1, std::memory_order_release);
}

Status CatalogStore::LoadFromDisk() {
  if (engine_ == nullptr || seq_mgr_ == nullptr || stats_mgr_ == nullptr ||
      drop_queue_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CatalogStore::LoadFromDisk called with null dependency");
  }

  const auto load_start = std::chrono::steady_clock::now();

  auto snap = std::make_shared<CatalogSnapshot>();
  SequenceManager::LoadedIdFloors floors;

  // 1. Scan all live transactional catalog records in UDT `cf_meta`
  //    (`[0x03, 0x04)` at `UINT64_MAX`).
  const std::string meta_prefix = KeyCodec::EncodeMetaPrefix();
  const std::string meta_upper = KeyCodec::EncodeMetaPrefixUpperBound();
  auto iter = engine_->NewStorageIterator(meta_prefix,
                                          std::numeric_limits<uint64_t>::max(),
                                          meta_prefix, meta_upper);
  if (!iter) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CatalogStore::LoadFromDisk failed to open UDT cf_meta iterator");
  }

  for (iter->Seek(meta_prefix); iter->Valid(); iter->Next()) {
    char kind = 0;
    uint32_t obj_id = 0;
    if (!KeyCodec::DecodeMetaKey(iter->Key(), &kind, &obj_id) || obj_id == 0) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "CatalogStore::LoadFromDisk encountered malformed "
                           "cf_meta key");
    }

    if (Status st = catalog_detail::ApplyDecodedMetaEntry(
            snap.get(), kind, obj_id,
            /*is_delete=*/false, iter->Value());
        !st.ok()) {
      return st;
    }

    switch (kind) {
      case KeyCodec::kMetaTableKind: {
        floors.max_table_id = std::max(floors.max_table_id, obj_id);
        const auto& tbl = snap->tables_by_id.at(obj_id);
        for (const IndexCatalogEntry& idx : tbl->indexes) {
          floors.max_index_id = std::max(floors.max_index_id, idx.index_id);
        }
        for (const ExtendedStatDef& ext : tbl->extended_stats) {
          floors.max_stat_id = std::max(floors.max_stat_id, ext.stat_id);
        }
        break;
      }
      case KeyCodec::kMetaSchemaKind:
        floors.max_schema_id = std::max(floors.max_schema_id, obj_id);
        break;
      case KeyCodec::kMetaViewKind:
        floors.max_view_id = std::max(floors.max_view_id, obj_id);
        break;
      case KeyCodec::kMetaTypeKind:
        floors.max_type_id = std::max(floors.max_type_id, obj_id);
        break;
      case KeyCodec::kMetaSequenceKind:
        floors.max_seq_id = std::max(floors.max_seq_id, obj_id);
        break;
      case KeyCodec::kMetaMatviewKind:
        floors.max_matview_id = std::max(floors.max_matview_id, obj_id);
        break;
      default:
        break;
    }
  }
  if (Status st = iter->status(); !st.ok()) {
    return st;
  }

  // 2. Bootstrap built-in `"public"` schema (`schema_id = 1`) at `ts = 0` on a
  //    fresh database and persist `cf_sys["meta:schemas_initialized"] = "1"`
  //    so `DROP SCHEMA public; COMMIT; VACUUM;` never resurrects `"public"`.
  auto init_res = engine_->GetSys(kSchemasInitializedKey);
  if (!init_res.ok()) {
    return init_res.status();
  }
  if (!init_res.value().has_value()) {
    if (!snap->schemas_by_id.contains(kPublicSchemaId)) {
      SchemaCatalogEntry pub{kPublicSchemaId, std::string(kDefaultSchema)};
      auto encoded = catalog_detail::SerializeSchemaProto(pub);
      if (!encoded.ok()) {
        return encoded.status();
      }

      StorageWriteBatch batch = engine_->NewWriteBatch();
      batch.PutUdt(KeyCodec::EncodeMetaSchemaKey(kPublicSchemaId), /*ts=*/0,
                   encoded.value());
      batch.PutSys(kSchemasInitializedKey, "1");
      if (Status st = engine_->WriteBatch(&batch, sync_wal_); !st.ok()) {
        return st;
      }
      snap->schemas_by_id.emplace(kPublicSchemaId, std::move(pub));
    } else {
      if (Status st = engine_->PutSys(kSchemasInitializedKey, "1", sync_wal_);
          !st.ok()) {
        return st;
      }
    }
  }

  if (Status st = snap->RebuildDerivedIndexes(); !st.ok()) {
    return st;
  }

  // Initialize every loaded live table to `{1, 1, 1, 1}` and view to `1` (`0`
  // remains the sentinel for dropped or absent objects).
  uint64_t max_replica_id = 0;
  snap->table_epochs.reserve(snap->tables_by_id.size());
  for (const auto& [tid, tbl] : snap->tables_by_id) {
    snap->table_epochs.emplace(tid, TableEpochState{1u, 1u, 1u, 1u, 1u});
    if (tbl != nullptr) {
      if (tbl->columnar_replica.has_value()) {
        max_replica_id =
            std::max(max_replica_id, tbl->columnar_replica->replica_id);
      }
      if (tbl->pax_ledger_artifact_id != 0) {
        max_replica_id = std::max(max_replica_id, tbl->pax_ledger_artifact_id);
      }
      for (const IndexCatalogEntry& idx : tbl->indexes) {
        max_replica_id = std::max(max_replica_id, idx.sidecar_artifact_id);
      }
    }
  }
  snap->view_schema_epochs.reserve(snap->views_by_id.size());
  for (const auto& [vid, view] : snap->views_by_id) {
    (void)view;
    snap->view_schema_epochs.emplace(vid, 1u);
  }
  snap->matview_epochs.reserve(snap->matviews_by_id.size());
  for (const auto& [mvid, mv] : snap->matviews_by_id) {
    (void)mv;
    snap->matview_epochs.emplace(mvid, MatviewEpochState{1u, 1u});
  }

  // 3. Load non-transactional `cf_sys` subsystems against the loaded catalog.
  ankerl::unordered_dense::set<uint32_t> committed_table_ids;
  committed_table_ids.reserve(snap->tables_by_id.size());
  for (const auto& [tid, tbl] : snap->tables_by_id) {
    (void)tbl;
    committed_table_ids.insert(tid);
  }
  if (Status st = seq_mgr_->LoadFromDisk(floors, snap->sequences_by_id,
                                         committed_table_ids);
      !st.ok()) {
    return st;
  }
  if (Status st = stats_mgr_->LoadFromDisk(snap->tables_by_id); !st.ok()) {
    return st;
  }
  if (Status st = drop_queue_->LoadFromDisk(); !st.ok()) {
    return st;
  }

  // Initialize monotonic sidecar artifact ID allocator strictly above the
  // persisted `cf_sys["seq:next_sidecar_artifact_id"]` watermark AND the max
  // artifact ID across both live tables and pending deferred drops.
  max_replica_id =
      std::max(max_replica_id, drop_queue_->MaxRetiredArtifactId());
  uint64_t persisted_next_sidecar_id = 1;
  auto rep_id_res = engine_->GetSys(kNextSidecarArtifactIdKey);
  if (!rep_id_res.ok()) {
    return rep_id_res.status();
  }
  if (rep_id_res.value().has_value()) {
    uint64_t parsed = 0;
    if (!ParseUnsignedDecimalU64(*rep_id_res.value(), &parsed) || parsed == 0) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "CatalogStore: corrupt cf_sys seq:next_sidecar_artifact_id");
    }
    persisted_next_sidecar_id = parsed;
  }
  const size_t schema_count = snap->schemas_by_id.size();
  const size_t table_count = snap->tables_by_id.size();
  const size_t view_count = snap->views_by_id.size();
  const size_t type_count = snap->types_by_id.size();
  const size_t seq_count = snap->sequences_by_id.size();
  const size_t pending_drops = drop_queue_->PendingCount();
  uint64_t resolved_next_sidecar_id = 0;
  {
    std::lock_guard<std::mutex> rep_lock(sidecar_artifact_id_mu_);
    const uint64_t next_above_max =
        (max_replica_id < std::numeric_limits<uint64_t>::max())
            ? (max_replica_id + 1)
            : std::numeric_limits<uint64_t>::max();
    next_sidecar_artifact_id_ =
        std::max<uint64_t>(persisted_next_sidecar_id, next_above_max);
    resolved_next_sidecar_id = next_sidecar_artifact_id_;
  }

  {
    StripedSnapshotLock::WriteGuard lock(snapshot_lock_);
    snap->ddl_epoch = 0;
    snap->schema_ddl_epoch = 0;
    committed_history_.clear();
    committed_history_.push_back(VersionedCatalogSnapshot{0, std::move(snap)});
    latest_ddl_commit_ts_.store(0, std::memory_order_release);
    snapshot_history_size_.store(1, std::memory_order_release);
    ddl_epoch_.store(0, std::memory_order_release);
    schema_ddl_epoch_.store(0, std::memory_order_release);
  }

  const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - load_start)
                                .count();
  RSQL_LOG(OPS, INFO, "catalog_recovered", KV("schemas", schema_count),
           KV("tables", table_count), KV("views", view_count),
           KV("types", type_count), KV("sequences", seq_count),
           KV("pending_drops", pending_drops),
           KV("next_sidecar_artifact_id", resolved_next_sidecar_id),
           KV("elapsed_ms", LogFixed2{elapsed_ms}));

  return Status::Ok();
}

const std::shared_ptr<const CatalogSnapshot>&
CatalogStore::SnapshotForReadTsLocked(uint64_t read_ts) const noexcept {
  assert(!committed_history_.empty());

  // O(1) fast path (99.9% of queries): single snapshot or `read_ts >= latest`.
  if (committed_history_.size() == 1 ||
      read_ts >= committed_history_.back().commit_ts) {
    return committed_history_.back().snapshot;
  }

  // Binary search `committed_history_` (sorted strictly ascending by
  // `commit_ts`) for the newest entry with `entry.commit_ts <= read_ts`.
  auto it = std::upper_bound(
      committed_history_.begin(), committed_history_.end(), read_ts,
      [](uint64_t ts, const VersionedCatalogSnapshot& entry) noexcept {
        return ts < entry.commit_ts;
      });
  if (it == committed_history_.begin()) {
    return committed_history_.front().snapshot;
  }
  --it;
  return it->snapshot;
}

void CatalogStore::PruneSnapshotHistoryLocked(uint64_t safe_gc_ts) noexcept {
  // Always keep at least 1 snapshot (`back()` is latest). Front entry `[0]` is
  // unreachable once its successor `[1]` satisfies `commit_ts <= safe_gc_ts`.
  while (committed_history_.size() > 1 &&
         committed_history_[1].commit_ts <= safe_gc_ts) {
    committed_history_.pop_front();
  }
  snapshot_history_size_.store(committed_history_.size(),
                               std::memory_order_release);
}

uint64_t CatalogStore::QuerySafeGcTsForCommit(uint64_t exclude_txn_id) const {
  std::function<uint64_t(uint64_t)> fn;
  {
    std::lock_guard<std::mutex> lock(oldest_active_read_ts_mu_);
    fn = oldest_active_read_ts_fn_;
  }
  if (!fn) {
    return std::numeric_limits<uint64_t>::max();
  }
  return fn(exclude_txn_id);
}

void CatalogStore::SetOldestActiveReadTsCallback(
    std::function<uint64_t(uint64_t)> cb) {
  std::lock_guard<std::mutex> lock(oldest_active_read_ts_mu_);
  oldest_active_read_ts_fn_ = std::move(cb);
}

void CatalogStore::PruneSnapshotHistory(uint64_t safe_gc_ts) {
  // Lock-free fast path when idle clusters already retain strictly 1 snapshot.
  if (snapshot_history_size_.load(std::memory_order_acquire) <= 1) {
    return;
  }
  StripedSnapshotLock::WriteGuard lock(snapshot_lock_);
  PruneSnapshotHistoryLocked(safe_gc_ts);
}

std::shared_ptr<const CatalogSnapshot> CatalogStore::CommittedSnapshot() const {
  StripedSnapshotLock::ReadGuard lock(snapshot_lock_);
  return committed_history_.back().snapshot;
}

bool CatalogStore::IsHistoricalSnapshot(
    const Transaction* viewer_txn) const noexcept {
  if (viewer_txn == nullptr) {
    return false;
  }
  return viewer_txn->read_ts() <
         latest_ddl_commit_ts_.load(std::memory_order_acquire);
}

Status CatalogStore::CheckTableWriteCompatible(uint32_t table_id,
                                               const Transaction& txn) const {
  if (txn.isolation_level() == IsolationLevel::READ_COMMITTED) {
    return Status::Ok();
  }

  // O(1) lock-free fast path when no DDL committed after `txn.read_ts()`.
  if (!IsHistoricalSnapshot(&txn)) {
    return Status::Ok();
  }

  StripedSnapshotLock::ReadGuard lock(snapshot_lock_, txn.txn_id());
  const std::shared_ptr<const CatalogSnapshot>& latest =
      committed_history_.back().snapshot;
  if (txn.read_ts() < committed_history_.front().commit_ts) {
    // Base snapshot predates the oldest retained snapshot (e.g., standalone
    // component test without `SetOldestActiveReadTsCallback`): conservatively
    // reject writes to any table present in `latest` while still allowing
    // writes to uncommitted tables created inside `txn`.
    if (latest->table_epochs.contains(table_id)) {
      return Status::Error(
          SqlState::SERIALIZATION_FAILURE,
          "could not serialize access due to concurrent schema change");
    }
    return Status::Ok();
  }
  const std::shared_ptr<const CatalogSnapshot>& base =
      SnapshotForReadTsLocked(txn.read_ts());
  if (base.get() == latest.get()) {
    return Status::Ok();
  }

  const auto base_ep = base->table_epochs.find(table_id);
  if (base_ep == base->table_epochs.end()) {
    // Table did not exist at `txn.read_ts()` (e.g., created in this txn's own
    // uncommitted RYOW overlay).
    return Status::Ok();
  }

  // Strictly compare `schema_epoch` (never `replica_epoch`) so enabling,
  // disabling, or reconfiguring a table's columnar replica never aborts
  // concurrent in-flight `REPEATABLE READ` / `SERIALIZABLE` OLTP writers.
  const auto latest_ep = latest->table_epochs.find(table_id);
  if (latest_ep == latest->table_epochs.end() ||
      latest_ep->second.schema_epoch != base_ep->second.schema_epoch) {
    return Status::Error(
        SqlState::SERIALIZATION_FAILURE,
        "could not serialize access due to concurrent schema change");
  }
  return Status::Ok();
}

uint64_t CatalogStore::ddl_epoch(const Transaction* viewer_txn) const noexcept {
  if (viewer_txn == nullptr) {
    return ddl_epoch_.load(std::memory_order_acquire);
  }
  StripedSnapshotLock::ReadGuard lock(snapshot_lock_,
                                      SnapshotReaderHint(viewer_txn));
  return SnapshotForReadTsLocked(viewer_txn->read_ts())->ddl_epoch;
}

uint64_t CatalogStore::schema_ddl_epoch(
    const Transaction* viewer_txn) const noexcept {
  if (viewer_txn == nullptr) {
    return schema_ddl_epoch_.load(std::memory_order_acquire);
  }
  StripedSnapshotLock::ReadGuard lock(snapshot_lock_,
                                      SnapshotReaderHint(viewer_txn));
  return SnapshotForReadTsLocked(viewer_txn->read_ts())->schema_ddl_epoch;
}

uint64_t CatalogStore::GetTableSchemaEpoch(
    uint32_t table_id, const Transaction* viewer_txn) const noexcept {
  StripedSnapshotLock::ReadGuard lock(snapshot_lock_,
                                      SnapshotReaderHint(viewer_txn));
  const std::shared_ptr<const CatalogSnapshot>& snap =
      (viewer_txn == nullptr) ? committed_history_.back().snapshot
                              : SnapshotForReadTsLocked(viewer_txn->read_ts());
  if (snap == nullptr) {
    return 0;
  }
  const auto it = snap->table_epochs.find(table_id);
  return (it != snap->table_epochs.end()) ? it->second.schema_epoch : 0;
}

uint64_t CatalogStore::GetTableReplicaEpoch(
    uint32_t table_id, const Transaction* viewer_txn) const noexcept {
  StripedSnapshotLock::ReadGuard lock(snapshot_lock_,
                                      SnapshotReaderHint(viewer_txn));
  const std::shared_ptr<const CatalogSnapshot>& snap =
      (viewer_txn == nullptr) ? committed_history_.back().snapshot
                              : SnapshotForReadTsLocked(viewer_txn->read_ts());
  if (snap == nullptr) {
    return 0;
  }
  const auto it = snap->table_epochs.find(table_id);
  return (it != snap->table_epochs.end()) ? it->second.replica_epoch : 0;
}

uint64_t CatalogStore::GetTableTopologyEpoch(
    uint32_t table_id, const Transaction* viewer_txn) const noexcept {
  StripedSnapshotLock::ReadGuard lock(snapshot_lock_,
                                      SnapshotReaderHint(viewer_txn));
  const std::shared_ptr<const CatalogSnapshot>& snap =
      (viewer_txn == nullptr) ? committed_history_.back().snapshot
                              : SnapshotForReadTsLocked(viewer_txn->read_ts());
  if (snap == nullptr) {
    return 0;
  }
  const auto it = snap->table_epochs.find(table_id);
  return (it != snap->table_epochs.end()) ? it->second.topology_epoch : 0;
}

uint64_t CatalogStore::GetTableStorageGenEpoch(
    uint32_t table_id, const Transaction* viewer_txn) const noexcept {
  StripedSnapshotLock::ReadGuard lock(snapshot_lock_,
                                      SnapshotReaderHint(viewer_txn));
  const std::shared_ptr<const CatalogSnapshot>& snap =
      (viewer_txn == nullptr) ? committed_history_.back().snapshot
                              : SnapshotForReadTsLocked(viewer_txn->read_ts());
  if (snap == nullptr) {
    return 0;
  }
  const auto it = snap->table_epochs.find(table_id);
  return (it != snap->table_epochs.end()) ? it->second.storage_gen_epoch : 0;
}

uint64_t CatalogStore::GetTableCaggEpoch(
    uint32_t table_id, const Transaction* viewer_txn) const noexcept {
  StripedSnapshotLock::ReadGuard lock(snapshot_lock_,
                                      SnapshotReaderHint(viewer_txn));
  const std::shared_ptr<const CatalogSnapshot>& snap =
      (viewer_txn == nullptr) ? committed_history_.back().snapshot
                              : SnapshotForReadTsLocked(viewer_txn->read_ts());
  if (snap == nullptr) {
    return 0;
  }
  const auto it = snap->table_epochs.find(table_id);
  return (it != snap->table_epochs.end()) ? it->second.cagg_epoch : 0;
}

std::vector<uint32_t> CatalogStore::GetChildPartitionIds(
    uint32_t parent_table_id, const Transaction* viewer_txn) const {
  auto snap = VisibleSnapshot(viewer_txn);
  if (snap == nullptr) {
    return {};
  }
  const auto it = snap->partitions_by_parent_id.find(parent_table_id);
  if (it == snap->partitions_by_parent_id.end()) {
    return {};
  }
  return it->second;
}

std::shared_ptr<const PartitionDirectory> CatalogStore::GetPartitionDirectory(
    uint32_t parent_table_id, const Transaction* viewer_txn) const {
  auto snap = VisibleSnapshot(viewer_txn);
  if (snap == nullptr) {
    return nullptr;
  }
  const auto it = snap->partition_dirs_by_parent_id.find(parent_table_id);
  if (it == snap->partition_dirs_by_parent_id.end()) {
    return nullptr;
  }
  return it->second;
}

Result<uint64_t> CatalogStore::AllocateSidecarArtifactId() {
  if (engine_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CatalogStore::AllocateSidecarArtifactId called with null RocksEngine");
  }

  std::unique_lock<std::mutex> lock(sidecar_artifact_id_mu_);
  if (next_sidecar_artifact_id_ == std::numeric_limits<uint64_t>::max()) {
    lock.unlock();
    RSQL_LOG(TXN, ERROR, "sidecar_artifact_id_exhausted");
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CatalogStore::AllocateSidecarArtifactId exhausted uint64_t IDs");
  }

  const uint64_t allocated = next_sidecar_artifact_id_;
  const uint64_t persisted_next = allocated + 1;
  if (Status st = engine_->PutSys(kNextSidecarArtifactIdKey,
                                  std::to_string(persisted_next), sync_wal_);
      !st.ok()) {
    return st;
  }

  next_sidecar_artifact_id_ = persisted_next;
  return allocated;
}

uint64_t CatalogStore::GetViewSchemaEpoch(
    uint32_t view_id, const Transaction* viewer_txn) const noexcept {
  StripedSnapshotLock::ReadGuard lock(snapshot_lock_,
                                      SnapshotReaderHint(viewer_txn));
  const std::shared_ptr<const CatalogSnapshot>& snap =
      (viewer_txn == nullptr) ? committed_history_.back().snapshot
                              : SnapshotForReadTsLocked(viewer_txn->read_ts());
  if (snap == nullptr) {
    return 0;
  }
  const auto it = snap->view_schema_epochs.find(view_id);
  return (it != snap->view_schema_epochs.end()) ? it->second : 0;
}

MatviewEpochState CatalogStore::GetMatviewEpochs(
    uint32_t matview_id, const Transaction* viewer_txn) const noexcept {
  StripedSnapshotLock::ReadGuard lock(snapshot_lock_,
                                      SnapshotReaderHint(viewer_txn));
  const std::shared_ptr<const CatalogSnapshot>& snap =
      (viewer_txn == nullptr) ? committed_history_.back().snapshot
                              : SnapshotForReadTsLocked(viewer_txn->read_ts());
  if (snap == nullptr) {
    return MatviewEpochState{0u, 0u};
  }
  const auto it = snap->matview_epochs.find(matview_id);
  return (it != snap->matview_epochs.end()) ? it->second
                                            : MatviewEpochState{0u, 0u};
}

namespace {

// Tests whether two single-column `RANGE` partition bounds `[lo1, hi1)` and
// `[lo2, hi2)` overlap (used when overlaying an adopted post-snapshot child
// partition onto an older `base` snapshot whose stale dropped sibling might
// occupy the same range under a different partition name).
bool RangeBoundsOverlapForOverlay(const PartitionBoundSpec& a,
                                  const PartitionBoundSpec& b) noexcept {
  if (a.is_default || b.is_default || a.range_lower.empty() ||
      a.range_upper.empty() || b.range_lower.empty() || b.range_upper.empty()) {
    return false;
  }
  auto cmp_bound = [](const PartitionBoundDatum& x,
                      const PartitionBoundDatum& y) -> int {
    if (x.kind != y.kind) {
      if (x.kind == PartitionBoundKind::MINVALUE ||
          y.kind == PartitionBoundKind::MAXVALUE) {
        return -1;
      }
      return 1;
    }
    if (x.kind != PartitionBoundKind::VALUE) {
      return 0;
    }
    return x.encoded_asc_key.compare(y.encoded_asc_key);
  };
  return cmp_bound(a.range_lower[0], b.range_upper[0]) < 0 &&
         cmp_bound(b.range_lower[0], a.range_upper[0]) < 0;
}

}  // namespace

std::shared_ptr<const CatalogSnapshot> CatalogStore::BuildRyowSnapshot(
    const std::shared_ptr<const CatalogSnapshot>& base,
    const std::shared_ptr<const CatalogSnapshot>& latest,
    const Transaction& txn) const {
  std::vector<CatalogSnapshot::ObjectDelta> adopted_deltas;
  if (txn.HasAdoptedAutoPartitions() && latest != nullptr) {
    const std::vector<uint32_t> adopted_ids = txn.CopyAdoptedAutoPartitionIds();
    ankerl::unordered_dense::set<uint32_t> adopted_id_set(adopted_ids.begin(),
                                                          adopted_ids.end());
    ankerl::unordered_dense::set<uint32_t> reconciled_stale_tids;

    // Reconciles a table `old_tid` in `base` that collides with `adopted_tbl`
    // (by relation name, PK name, secondary index name, or overlapping range
    // bound on the same parent). Because `adopted_tbl` is live in `latest`,
    // `old_tid` was either dropped (absent from `latest`) or detached/renamed
    // in `latest`. When `old_tid` still exists as a detached/renamed standalone
    // table whose latest names do not collide with any other `base` table,
    // upsert its `latest` entry; otherwise delete `old_tid` from the overlay so
    // `ApplyIncrementalMetaDelta` never fails and drops `adopted_tbl`.
    auto schedule_stale_reconcile = [&](uint32_t old_tid,
                                        uint32_t adopted_tid) {
      if (old_tid == 0 || old_tid == adopted_tid ||
          adopted_id_set.contains(old_tid)) {
        return;
      }
      if (!reconciled_stale_tids.insert(old_tid).second) {
        return;
      }

      const auto lat_old_it = latest->tables_by_id.find(old_tid);
      bool can_upsert_latest = false;
      std::shared_ptr<const TableCatalogEntry> latest_old;
      if (lat_old_it != latest->tables_by_id.end() &&
          lat_old_it->second != nullptr &&
          lat_old_it->second->parent_table_id == 0) {
        latest_old = lat_old_it->second;
        can_upsert_latest = true;

        auto collides_other = [&](uint32_t existing_tid) {
          return existing_tid != 0 && existing_tid != old_tid;
        };
        if (const auto it = base->table_id_by_name.find(CatalogSchemaObjectView{
                latest_old->schema_name, latest_old->table_name});
            it != base->table_id_by_name.end() && collides_other(it->second)) {
          can_upsert_latest = false;
        }
        if (can_upsert_latest) {
          const std::string lat_pk = latest_old->EffectivePkName();
          if (!lat_pk.empty()) {
            if (const auto it = base->pk_table_id_by_name.find(
                    CatalogSchemaObjectView{latest_old->schema_name, lat_pk});
                it != base->pk_table_id_by_name.end() &&
                collides_other(it->second)) {
              can_upsert_latest = false;
            }
          }
        }
        if (can_upsert_latest) {
          for (const IndexCatalogEntry& idx : latest_old->indexes) {
            if (const auto it = base->index_loc_by_name.find(
                    CatalogSchemaObjectView{latest_old->schema_name,
                                            idx.index_name});
                it != base->index_loc_by_name.end() &&
                collides_other(it->second.table_id)) {
              can_upsert_latest = false;
              break;
            }
          }
        }
      }

      CatalogSnapshot::ObjectDelta delta;
      delta.kind = KeyCodec::kMetaTableKind;
      delta.obj_id = old_tid;
      if (can_upsert_latest) {
        delta.is_delete = false;
        delta.table = std::move(latest_old);
      } else {
        delta.is_delete = true;
      }
      adopted_deltas.push_back(std::move(delta));
    };

    for (uint32_t adopted_tid : adopted_ids) {
      const auto lat_it = latest->tables_by_id.find(adopted_tid);
      if (lat_it == latest->tables_by_id.end() || lat_it->second == nullptr) {
        continue;
      }
      const std::shared_ptr<const TableCatalogEntry>& adopted_tbl =
          lat_it->second;

      if (const auto base_it = base->tables_by_id.find(adopted_tid);
          base_it != base->tables_by_id.end() && base_it->second != nullptr &&
          *base_it->second == *adopted_tbl) {
        continue;
      }

      // Reconcile any stale table in `base` (dropped, detached, or renamed
      // between `base` and `latest`) that collides with `adopted_tbl`'s
      // relation name, PK index name, cloned secondary index names, or range
      // bound on the same parent.
      if (const auto it = base->table_id_by_name.find(CatalogSchemaObjectView{
              adopted_tbl->schema_name, adopted_tbl->table_name});
          it != base->table_id_by_name.end()) {
        schedule_stale_reconcile(it->second, adopted_tid);
      }

      const std::string pk_name = adopted_tbl->EffectivePkName();
      if (!pk_name.empty()) {
        if (const auto it = base->pk_table_id_by_name.find(
                CatalogSchemaObjectView{adopted_tbl->schema_name, pk_name});
            it != base->pk_table_id_by_name.end()) {
          schedule_stale_reconcile(it->second, adopted_tid);
        }
      }

      for (const IndexCatalogEntry& idx : adopted_tbl->indexes) {
        if (const auto it = base->index_loc_by_name.find(
                CatalogSchemaObjectView{adopted_tbl->schema_name,
                                        idx.index_name});
            it != base->index_loc_by_name.end()) {
          schedule_stale_reconcile(it->second.table_id, adopted_tid);
        }
      }

      if (adopted_tbl->parent_table_id != 0 &&
          adopted_tbl->partition_bound.has_value()) {
        if (const auto pit =
                base->partitions_by_parent_id.find(adopted_tbl->parent_table_id);
            pit != base->partitions_by_parent_id.end()) {
          for (uint32_t old_child_tid : pit->second) {
            if (old_child_tid == adopted_tid ||
                adopted_id_set.contains(old_child_tid)) {
              continue;
            }
            const auto old_it = base->tables_by_id.find(old_child_tid);
            if (old_it != base->tables_by_id.end() &&
                old_it->second != nullptr &&
                old_it->second->partition_bound.has_value() &&
                RangeBoundsOverlapForOverlay(*old_it->second->partition_bound,
                                             *adopted_tbl->partition_bound)) {
              schedule_stale_reconcile(old_child_tid, adopted_tid);
            }
          }
        }
      }

      CatalogSnapshot::ObjectDelta put;
      put.kind = KeyCodec::kMetaTableKind;
      put.obj_id = adopted_tid;
      put.is_delete = false;
      put.table = adopted_tbl;
      adopted_deltas.push_back(std::move(put));
    }
  }

  std::vector<CatalogSnapshot::ObjectDelta> meta_deltas;
  Status apply_st = Status::Ok();
  Status scan_st = Status::Ok();
  if (txn.HasMetaWrites()) {
    scan_st = txn.ForEachMetaWriteIncludingStatement(
        [&](std::string_view key, const WriteEntry& entry) -> bool {
          char kind = 0;
          uint32_t obj_id = 0;
          if (!KeyCodec::DecodeMetaKey(key, &kind, &obj_id) || obj_id == 0) {
            apply_st = Status::Error(
                SqlState::INTERNAL_ERROR,
                "CatalogStore::BuildRyowSnapshot encountered malformed 0x03 "
                "key");
            return false;
          }
          CatalogSnapshot::ObjectDelta delta;
          apply_st = catalog_detail::DecodeMetaWriteToDelta(
              kind, obj_id, entry.is_delete, entry.value, &delta);
          if (!apply_st.ok()) {
            return false;
          }
          meta_deltas.push_back(std::move(delta));
          return true;
        });
  }

  if (!scan_st.ok() || !apply_st.ok()) {
    // Defensive fallback: should never happen because all staged `0x03` writes
    // were validated and encoded by `CatalogStore`. Log ERROR so any corrupted
    // or mismatched RYOW delta is immediately visible rather than silently
    // serving a stale snapshot.
    const Status& fail_st = !scan_st.ok() ? scan_st : apply_st;
    RSQL_LOG(TXN, ERROR, "catalog_ryow_snapshot_fallback",
             KV("txn_id", txn.txn_id()), KV("sqlstate", fail_st.sql_state()),
             KV("msg", fail_st.message()));
    return base;
  }

  if (adopted_deltas.empty() && meta_deltas.empty()) {
    return base;
  }

  // Shallow-copy `*base` (zero `TableCatalogEntry` deep copies) and apply
  // adopted auto-partition deltas first, followed by uncommitted `0x03` deltas.
  auto merged = std::make_shared<CatalogSnapshot>(*base);
  if (!adopted_deltas.empty()) {
    if (const Status merge_st = merged->ApplyIncrementalMetaDelta(adopted_deltas);
        !merge_st.ok()) {
      RSQL_LOG(TXN, ERROR, "catalog_adopted_partition_overlay_fallback",
               KV("txn_id", txn.txn_id()), KV("sqlstate", merge_st.sql_state()),
               KV("msg", merge_st.message()));
      return base;
    }
  }
  if (!meta_deltas.empty()) {
    if (const Status merge_st = merged->ApplyIncrementalMetaDelta(meta_deltas);
        !merge_st.ok()) {
      RSQL_LOG(TXN, ERROR, "catalog_ryow_snapshot_fallback",
               KV("txn_id", txn.txn_id()), KV("sqlstate", merge_st.sql_state()),
               KV("msg", merge_st.message()));
      return base;
    }
  }
  return merged;
}

std::shared_ptr<const CatalogSnapshot> CatalogStore::GetOrBuildRyowSnapshot(
    const std::shared_ptr<const CatalogSnapshot>& base,
    const std::shared_ptr<const CatalogSnapshot>& latest,
    const Transaction& txn) const {
  const uint64_t tid = txn.txn_id();
  const uint64_t meta_epoch = txn.MetaMutationEpoch();
  const uint64_t base_epoch = base->ddl_epoch;
  const uint64_t adopted_epoch = txn.AdoptedPartitionEpoch();

  {
    std::lock_guard<std::mutex> cache_lock(ryow_cache_mu_);
    if (const auto it = ryow_cache_.find(tid);
        it != ryow_cache_.end() &&
        it->second.meta_mutation_epoch == meta_epoch &&
        it->second.base_ddl_epoch == base_epoch &&
        it->second.adopted_partition_epoch == adopted_epoch &&
        it->second.snapshot != nullptr) {
      return it->second.snapshot;
    }
  }

  std::shared_ptr<const CatalogSnapshot> built =
      BuildRyowSnapshot(base, latest, txn);

  {
    std::lock_guard<std::mutex> cache_lock(ryow_cache_mu_);
    if (ryow_cache_.size() >= 64) {
      ryow_cache_.clear();
    }
    ryow_cache_[tid] =
        RyowCacheEntry{meta_epoch, base_epoch, adopted_epoch, built};
  }
  return built;
}

std::pair<std::shared_ptr<const CatalogSnapshot>,
          std::shared_ptr<const CatalogSnapshot>>
CatalogStore::VisibleAndCommittedSnapshots(
    const Transaction* viewer_txn) const {
  std::shared_ptr<const CatalogSnapshot> base;
  std::shared_ptr<const CatalogSnapshot> latest;
  {
    StripedSnapshotLock::ReadGuard lock(snapshot_lock_,
                                        SnapshotReaderHint(viewer_txn));
    latest = committed_history_.back().snapshot;
    if (viewer_txn == nullptr) {
      return {latest, latest};
    }
    base = SnapshotForReadTsLocked(viewer_txn->read_ts());
  }

  if (!viewer_txn->HasMetaWrites() && !viewer_txn->HasAdoptedAutoPartitions()) {
    return {std::move(base), std::move(latest)};
  }

  auto vis = GetOrBuildRyowSnapshot(base, latest, *viewer_txn);
  return {std::move(vis), std::move(latest)};
}

std::shared_ptr<const CatalogSnapshot> CatalogStore::LatestSnapshotWithRyow(
    const Transaction* viewer_txn) const {
  std::shared_ptr<const CatalogSnapshot> latest;
  {
    StripedSnapshotLock::ReadGuard lock(snapshot_lock_,
                                        SnapshotReaderHint(viewer_txn));
    latest = committed_history_.back().snapshot;
  }
  if (viewer_txn == nullptr || !viewer_txn->HasMetaWrites()) {
    return latest;
  }
  return GetOrBuildRyowSnapshot(latest, latest, *viewer_txn);
}

std::shared_ptr<const CatalogSnapshot> CatalogStore::VisibleSnapshot(
    const Transaction* viewer_txn) const {
  return VisibleAndCommittedSnapshots(viewer_txn).first;
}

void CatalogStore::OnTxnAborted(uint64_t txn_id) noexcept {
  std::lock_guard<std::mutex> cache_lock(ryow_cache_mu_);
  ryow_cache_.erase(txn_id);
}

size_t CatalogStore::RyowCacheSize() const noexcept {
  std::lock_guard<std::mutex> cache_lock(ryow_cache_mu_);
  return ryow_cache_.size();
}

// =============================================================================
// Shared Static Helpers
// =============================================================================

bool CatalogStore::HasCoveringUniqueKey(
    const TableCatalogEntry& table, const std::vector<uint32_t>& ref_col_ids,
    uint32_t excluded_index_id, bool exclude_pk) noexcept {
  if (ref_col_ids.empty()) {
    return false;
  }

  std::vector<uint32_t> target = ref_col_ids;
  std::sort(target.begin(), target.end());

  if (!exclude_pk && !table.has_hidden_rowid &&
      table.pk_col_indices.size() == target.size()) {
    std::vector<uint32_t> pk_cids;
    pk_cids.reserve(table.pk_col_indices.size());
    for (uint32_t idx : table.pk_col_indices) {
      if (idx < table.columns.size()) {
        pk_cids.push_back(table.columns[idx].col_id);
      }
    }
    std::sort(pk_cids.begin(), pk_cids.end());
    if (pk_cids == target) {
      return true;
    }
  }

  for (const IndexCatalogEntry& idx : table.indexes) {
    if (!idx.is_unique || !idx.IsPlainBtree() ||
        idx.index_id == excluded_index_id ||
        idx.key_columns.size() != target.size()) {
      continue;
    }
    std::vector<uint32_t> idx_cids;
    idx_cids.reserve(idx.key_columns.size());
    for (const IndexColumnDef& kc : idx.key_columns) {
      if (kc.col_idx < table.columns.size()) {
        idx_cids.push_back(table.columns[kc.col_idx].col_id);
      }
    }
    std::sort(idx_cids.begin(), idx_cids.end());
    if (idx_cids == target) {
      return true;
    }
  }

  return false;
}

Status CatalogStore::CheckTableSnapshotCompatible(
    const TableCatalogEntry& table, const Transaction& txn) {
  if (table.min_compatible_read_ts > 0 &&
      txn.read_ts() < table.min_compatible_read_ts) {
    return Status::Error(
        SqlState::SERIALIZATION_FAILURE,
        "could not serialize access due to concurrent schema change on "
        "relation \"" +
            table.table_name + "\"");
  }
  return Status::Ok();
}

std::string CatalogStore::QuoteSqlIdent(std::string_view ident) {
  bool simple = !ident.empty();
  if (simple) {
    const unsigned char c0 = static_cast<unsigned char>(ident[0]);
    if ((c0 < 'a' || c0 > 'z') && c0 != '_') {
      simple = false;
    }
  }
  for (size_t i = 1; simple && i < ident.size(); ++i) {
    const unsigned char ch = static_cast<unsigned char>(ident[i]);
    if ((ch < 'a' || ch > 'z') && (ch < '0' || ch > '9') && ch != '_') {
      simple = false;
    }
  }
  if (simple) {
    return std::string(ident);
  }

  std::string out;
  out.reserve(ident.size() + 2);
  out.push_back('"');
  for (char ch : ident) {
    if (ch == '"') {
      out.push_back('"');
    }
    out.push_back(ch);
  }
  out.push_back('"');
  return out;
}

std::string CatalogStore::EscapeSqlSingleQuotes(std::string_view text) {
  std::string out;
  out.reserve(text.size());
  for (char ch : text) {
    if (ch == '\'') {
      out.push_back('\'');
    }
    out.push_back(ch);
  }
  return out;
}

}  // namespace rocksql
