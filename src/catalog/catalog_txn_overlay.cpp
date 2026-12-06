// =============================================================================
// catalog/catalog_txn_overlay.cpp — Transactional DDL Overlay & Deferred Drop GC
// =============================================================================
//
// Implements `ScopedCatalogTxnView`, persistent deferred physical drop
// garbage collection (`ReclaimDeferredDrops`, monotonic `seq:next_*_id` CAS
// watermarks), and per-transaction `TxnCatalogOverlay` DDL staging, savepoint
// synchronization, commit planning (`PrepareTxnOverlayCommit`), and atomic
// post-commit cache publication (`ApplyTxnOverlayCommit`).
//
// Lock Hierarchy & Invariants (see `catalog/catalog.hpp` for full lattice):
//   - `cache_mu_` -> `seq_mu_` (leaf)
//   - `PrepareTxnOverlayCommit()` runs BEFORE `TxnManager::Commit()` enters
//     the Active Leader Role; `ApplyTxnOverlayCommit()` runs strictly AFTER
//     leadership is released so `cache_mu_` is NEVER acquired inside
//     `[Active Leader Role]`.
//   - `ReclaimDeferredDrops()` snapshots eligible drops under shared
//     `cache_mu_`, UNLOCKS `cache_mu_` BEFORE issuing RocksDB `WriteBatch`
//     (`DeleteRange(cf_data)` + `Delete(cf_meta, "gc_drop:<id>")`), and erases
//     reclaimed IDs under unique `cache_mu_` only after disk persistence.
// =============================================================================

#include "catalog/catalog.hpp"
#include "catalog/catalog_codec.hpp"
#include "catalog/catalog_internal.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include <rocksdb/iterator.h>
#include <rocksdb/options.h>
#include <rocksdb/slice.h>
#include <rocksdb/comparator.h>
#include <rocksdb/write_batch.h>

#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"
#include "txn/txn_write_buffer.hpp"

namespace rocksql {
namespace {

// Thread-local catalog viewer transaction ID (`0` = committed global metadata
// only). Controlled exclusively via RAII `ScopedCatalogTxnView`.
thread_local uint64_t tls_catalog_viewer_txn_id = 0;

// Computes the chunk-aligned high-water mark to persist in `seq:rowid:<tid>`
// when a newly created keyless table commits with `next_id > 1` staged IDs.
int64_t ComputeStagedRowIdHwm(int64_t next_id) noexcept {
  const int64_t used = next_id - 1;
  constexpr int64_t kMaxRowId = std::numeric_limits<int64_t>::max();
  const int64_t chunks = (used - 1) / Catalog::kRowIdChunkSize + 1;
  if (chunks > kMaxRowId / Catalog::kRowIdChunkSize) {
    return kMaxRowId;
  }
  return chunks * Catalog::kRowIdChunkSize;
}

}  // namespace

ScopedCatalogTxnView::ScopedCatalogTxnView(uint64_t txn_id) noexcept
    : prev_txn_id_(tls_catalog_viewer_txn_id) {
  tls_catalog_viewer_txn_id = txn_id;
}

ScopedCatalogTxnView::~ScopedCatalogTxnView() {
  tls_catalog_viewer_txn_id = prev_txn_id_;
}

uint64_t ScopedCatalogTxnView::CurrentTxnId() noexcept {
  return tls_catalog_viewer_txn_id;
}

// =============================================================================
// Deferred Physical Drop Queue & Monotonic Persistence Helpers
// =============================================================================

std::string Catalog::GcDropMetaKey(uint64_t drop_id) {
  // 20-digit zero-padding aligns lexicographical `cf_meta` prefix iteration
  // with ascending numeric `drop_id` order.
  return fmt::format("{}{:020}", kGcDropKeyPrefix, drop_id);
}

Result<std::string> Catalog::BuildTableMetaJsonForCommit(
    const TableCatalogEntry& table, const CatalogCommitPlan& plan,
    uint64_t commit_ts) {
  TableCatalogEntry stamped = table;
  const uint32_t tid = stamped.table_id;

  for (IndexCatalogEntry& idx : stamped.indexes) {
    if (plan.created_index_keys.contains(EncodeIndexKeyId(tid, idx.index_id))) {
      idx.created_commit_ts = commit_ts;
    }
  }

  if (const auto chk_it = plan.created_check_names.find(tid);
      chk_it != plan.created_check_names.end()) {
    for (CheckConstraintDef& chk : stamped.check_constraints) {
      if (chk_it->second.contains(chk.name)) {
        chk.created_commit_ts = commit_ts;
      }
    }
  }

  if (const auto fk_it = plan.created_fk_ids.find(tid);
      fk_it != plan.created_fk_ids.end()) {
    for (ForeignKeyConstraintDef& fk : stamped.foreign_keys) {
      if (fk_it->second.contains(fk.fk_id)) {
        fk.created_commit_ts = commit_ts;
      }
    }
  }

  if (const auto nn_it = plan.set_not_null_col_ids.find(tid);
      nn_it != plan.set_not_null_col_ids.end()) {
    for (ColumnDef& col : stamped.columns) {
      if (!col.nullable && nn_it->second.contains(col.col_id)) {
        col.not_null_commit_ts = commit_ts;
      }
    }
  }

  if (plan.rewritten_table_ids.contains(tid)) {
    stamped.min_compatible_read_ts = commit_ts;
  }

  return catalog_detail::SerializeTableJson(stamped);
}

uint64_t Catalog::AllocateDeferredDropId() noexcept {
  return next_gc_drop_id_.fetch_add(1, std::memory_order_relaxed);
}

uint32_t Catalog::ComputeMonotonicNextTableIdToPersist(
    uint32_t min_val) noexcept {
  // Lock-free CAS high-water mark: when concurrent DDL transactions commit
  // out of ID-allocation order (`T2` with `tid=2` commits before `T1` with
  // `tid=1`), `persisted_next_table_id_` advances once to `3` and never drops
  // back to `2`.
  uint32_t cur = persisted_next_table_id_.load(std::memory_order_acquire);
  while (cur < min_val &&
         !persisted_next_table_id_.compare_exchange_weak(
             cur, min_val, std::memory_order_acq_rel,
             std::memory_order_acquire)) {
  }
  return std::max(cur, min_val);
}

uint32_t Catalog::ComputeMonotonicNextIndexIdToPersist(
    uint32_t min_val) noexcept {
  uint32_t cur = persisted_next_index_id_.load(std::memory_order_acquire);
  while (cur < min_val &&
         !persisted_next_index_id_.compare_exchange_weak(
             cur, min_val, std::memory_order_acq_rel,
             std::memory_order_acquire)) {
  }
  return std::max(cur, min_val);
}

uint32_t Catalog::ComputeMonotonicNextStatIdToPersist(
    uint32_t min_val) noexcept {
  uint32_t cur = persisted_next_stat_id_.load(std::memory_order_acquire);
  while (cur < min_val &&
         !persisted_next_stat_id_.compare_exchange_weak(
             cur, min_val, std::memory_order_acq_rel,
             std::memory_order_acquire)) {
  }
  return std::max(cur, min_val);
}

Result<size_t> Catalog::ReclaimDeferredDrops(uint64_t safe_gc_ts) {
  if (engine_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::ReclaimDeferredDrops called with null RocksEngine");
  }

  // Phase 1: Snapshot all deferred drop records eligible for physical purge
  // (`drop_ts <= safe_gc_ts`) under shared `cache_mu_`.
  std::vector<DeferredDropEntry> eligible;
  {
    std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
    for (const auto& [drop_id, entry] : pending_drops_) {
      (void)drop_id;
      if (entry.drop_ts <= safe_gc_ts) {
        eligible.push_back(entry);
      }
    }
  }

  if (eligible.empty()) {
    return size_t{0};
  }

  // Phase 2: UNLOCK `cache_mu_` strictly BEFORE issuing RocksDB `WriteBatch`
  // disk I/O so concurrent readers and unrelated DDL never stall behind range
  // tombstone persistence. Putting both UDT `DeleteRange(cf, start, end, ts)`
  // and `Delete(cf_meta, "gc_drop:<id>")` in ONE atomic `WriteBatch` guarantees
  // crash atomicity (either both replay or neither replays on WAL recovery).
  const uint64_t delete_ts =
      std::max(safe_gc_ts, engine_->FullHistoryTsLow());
  std::string ts_buf;
  rocksdb::EncodeU64Ts(delete_ts, &ts_buf);
  const rocksdb::Slice ts_slice(ts_buf);

  rocksdb::WriteBatch batch;
  for (const DeferredDropEntry& entry : eligible) {
    for (const auto& [start, end] : entry.data_delete_ranges) {
      batch.DeleteRange(engine_->DataCfForKey(start), start, end, ts_slice);
    }
    batch.Delete(engine_->cf_meta(), GcDropMetaKey(entry.drop_id));
  }

  if (Status st = engine_->WriteBatch(&batch, /*sync_wal=*/false); !st.ok()) {
    return st;
  }

  // Notify `RocksEngine::ddl_delete_gen_` ONLY once physical `DeleteRange` keys
  // are actually written to `cf_data` / `cf_index`, never prematurely during
  // deferred drop registration when an older snapshot still pins
  // `safe_gc_ts < drop_ts`.
  engine_->NotifyDataRangeDeleted();

  // Phase 3: Remove reclaimed entries from `pending_drops_` ONLY after the
  // atomic `WriteBatch` succeeds.
  {
    std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);
    for (const DeferredDropEntry& entry : eligible) {
      pending_drops_.erase(entry.drop_id);
    }
  }

  return eligible.size();
}

size_t Catalog::PendingDeferredDropCount() const {
  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
  return pending_drops_.size();
}

bool Catalog::HasReclaimableDeferredDrops(uint64_t safe_gc_ts) const {
  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
  for (const auto& [drop_id, entry] : pending_drops_) {
    (void)drop_id;
    if (entry.drop_ts <= safe_gc_ts) {
      return true;
    }
  }
  return false;
}

// =============================================================================
// Transactional DDL Overlay Helpers & Staging Methods
// =============================================================================

const Catalog::TxnCatalogOverlay* Catalog::FindOverlayLocked(
    uint64_t txn_id) const noexcept {
  if (txn_id == 0) {
    return nullptr;
  }
  const auto it = txn_overlays_.find(txn_id);
  return (it != txn_overlays_.end()) ? it->second.get() : nullptr;
}

Catalog::TxnCatalogOverlay* Catalog::FindMutableOverlayLocked(
    uint64_t txn_id) noexcept {
  if (txn_id == 0) {
    return nullptr;
  }
  const auto it = txn_overlays_.find(txn_id);
  return (it != txn_overlays_.end()) ? it->second.get() : nullptr;
}

std::shared_ptr<const TableCatalogEntry> Catalog::ResolveTableByIdLocked(
    uint32_t table_id, const TxnCatalogOverlay* overlay) const {
  if (overlay != nullptr) {
    const auto& st = overlay->state;
    if (st.deleted_table_ids.contains(table_id)) {
      return nullptr;
    }
    if (const auto up_it = st.upserted_tables.find(table_id);
        up_it != st.upserted_tables.end()) {
      return up_it->second;
    }
  }

  const auto it = tables_by_id_.find(table_id);
  return (it != tables_by_id_.end()) ? it->second : nullptr;
}

std::shared_ptr<const TableCatalogEntry> Catalog::ResolveTableByNameLocked(
    std::string_view norm_schema, std::string_view name,
    const TxnCatalogOverlay* overlay) const {
  if (overlay != nullptr) {
    const auto& overrides = overlay->state.name_overrides;
    if (const auto ov_it = overrides.find(SchemaObjectView{norm_schema, name});
        ov_it != overrides.end()) {
      if (!ov_it->second.has_value()) {
        return nullptr;
      }
      return ResolveTableByIdLocked(*ov_it->second, overlay);
    }
  }

  const auto it = tables_by_name_.find(SchemaObjectView{norm_schema, name});
  if (it == tables_by_name_.end()) {
    return nullptr;
  }
  return ResolveTableByIdLocked(it->second->table_id, overlay);
}

Result<std::optional<IndexCatalogEntry>> Catalog::ResolveIndexLocked(
    std::string_view norm_schema, std::string_view index_name,
    const TxnCatalogOverlay* overlay) const {
  std::optional<IndexLocation> loc;
  if (overlay != nullptr) {
    const auto& overrides = overlay->state.index_name_overrides;
    if (const auto ov_it =
            overrides.find(SchemaObjectView{norm_schema, index_name});
        ov_it != overrides.end()) {
      if (!ov_it->second.has_value()) {
        return std::optional<IndexCatalogEntry>{std::nullopt};
      }
      loc = *ov_it->second;
    }
  }

  if (!loc.has_value()) {
    const auto idx_it =
        indexes_by_name_.find(SchemaObjectView{norm_schema, index_name});
    if (idx_it == indexes_by_name_.end()) {
      return std::optional<IndexCatalogEntry>{std::nullopt};
    }
    loc = idx_it->second;
  }

  if (overlay != nullptr &&
      overlay->state.dropped_index_keys.contains(
          EncodeIndexKeyId(loc->table_id, loc->index_id))) {
    return std::optional<IndexCatalogEntry>{std::nullopt};
  }

  const std::shared_ptr<const TableCatalogEntry> owner =
      ResolveTableByIdLocked(loc->table_id, overlay);
  if (!owner) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: missing owning table for index \"" +
            std::string(index_name) + "\"");
  }

  for (const IndexCatalogEntry& entry : owner->indexes) {
    if (entry.index_id == loc->index_id) {
      return std::optional<IndexCatalogEntry>{entry};
    }
  }

  return Status::Error(
      SqlState::INTERNAL_ERROR,
      "Catalog: inconsistent indexes_by_name_ entry for index \"" +
          std::string(index_name) + "\"");
}

Result<Catalog::TxnCatalogOverlay*> Catalog::EnsureTxnOverlayLocked(
    uint64_t txn_id, size_t savepoint_depth) {
  if (txn_id == 0) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::EnsureTxnOverlayLocked called with invalid txn_id 0");
  }

  if (const auto it = txn_overlays_.find(txn_id); it != txn_overlays_.end()) {
    return it->second.get();
  }

  auto overlay = std::make_unique<TxnCatalogOverlay>();
  overlay->txn_id = txn_id;
  // Pre-pad empty `OverlayState` snapshots for any savepoints established
  // earlier in the transaction before its first DDL so rolling back to an
  // outer pre-DDL savepoint restores a clean empty overlay.
  overlay->savepoint_states.resize(savepoint_depth);
  TxnCatalogOverlay* ptr = overlay.get();
  txn_overlays_.emplace(txn_id, std::move(overlay));
  return ptr;
}

Result<std::shared_ptr<const TableCatalogEntry>> Catalog::CreateTableInTxn(
    const CreateTableRequest& req, uint64_t txn_id, size_t savepoint_depth) {
  if (engine_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::CreateTableInTxn called with null RocksEngine");
  }

  TableCatalogEntry new_entry;
  if (Status st = catalog_detail::BuildValidatedTableEntry(req, &new_entry);
      !st.ok()) {
    return st;
  }

  std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* existing_ov = FindOverlayLocked(txn_id);

  if (!ResolveSchemaByNameLocked(new_entry.schema_name, existing_ov)
           .has_value()) {
    return Status::Error(
        SqlState::INVALID_SCHEMA_NAME,
        "schema \"" + new_entry.schema_name + "\" does not exist");
  }

  if (const std::shared_ptr<const TableCatalogEntry> existing =
          ResolveTableByNameLocked(new_entry.schema_name, new_entry.table_name,
                                   existing_ov);
      existing != nullptr) {
    if (req.if_not_exists) {
      return existing;
    }
    return Status::Error(
        SqlState::DUPLICATE_TABLE,
        "relation \"" + new_entry.table_name + "\" already exists");
  }
  if (RelationNameExistsLocked(new_entry.schema_name, new_entry.table_name,
                               existing_ov)) {
    return Status::Error(
        SqlState::DUPLICATE_TABLE,
        "relation \"" + new_entry.table_name + "\" already exists");
  }

  if (next_table_id_ == std::numeric_limits<uint32_t>::max()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::CreateTableInTxn exhausted uint32_t table IDs");
  }

  const uint32_t assigned_id = next_table_id_;
  new_entry.table_id = assigned_id;

  uint32_t next_idx_cursor = next_index_id_;
  uint32_t next_seq_cursor = next_seq_id_;
  std::vector<SequenceCatalogEntry> extra_sequences;
  if (Status st = PrepareCreateTableExtrasLocked(
          req, &new_entry, existing_ov, &next_idx_cursor, &next_seq_cursor,
          &extra_sequences);
      !st.ok()) {
    return st;
  }

  // Validate JSON serialization eagerly before advancing global monotonic IDs
  // or publishing into `ov->state`.
  auto serialized = catalog_detail::SerializeTableJson(new_entry);
  if (!serialized.ok()) {
    return serialized.status();
  }
  for (const SequenceCatalogEntry& seq : extra_sequences) {
    if (auto seq_json = catalog_detail::SerializeSequenceJson(seq);
        !seq_json.ok()) {
      return seq_json.status();
    }
  }

  auto ov_res = EnsureTxnOverlayLocked(txn_id, savepoint_depth);
  if (!ov_res.ok()) {
    return ov_res.status();
  }
  TxnCatalogOverlay* ov = ov_res.value();

  // Allocate directly from global `Catalog::next_*_id_` under unique `cache_mu_`
  // so concurrent transactional DDL overlays never collide on IDs.
  next_table_id_ = assigned_id + 1;
  next_index_id_ = next_idx_cursor;
  next_seq_id_ = next_seq_cursor;
  ov->min_next_table_id = std::max(ov->min_next_table_id, next_table_id_);
  if (!new_entry.indexes.empty()) {
    ov->min_next_index_id = std::max(ov->min_next_index_id, next_index_id_);
  }
  if (!extra_sequences.empty()) {
    ov->min_next_seq_id = std::max(ov->min_next_seq_id, next_seq_id_);
  }
  ov->all_ever_created_table_ids.insert(assigned_id);

  auto entry_ptr =
      std::make_shared<const TableCatalogEntry>(std::move(new_entry));
  auto& st = ov->state;
  st.upserted_tables[assigned_id] = entry_ptr;
  st.name_overrides[SchemaObjectKey{entry_ptr->schema_name,
                                    entry_ptr->table_name}] = assigned_id;
  st.created_table_ids.insert(assigned_id);

  for (const IndexCatalogEntry& idx : entry_ptr->indexes) {
    const uint64_t idx_key = EncodeIndexKeyId(assigned_id, idx.index_id);
    st.index_name_overrides[SchemaObjectKey{idx.schema_name, idx.index_name}] =
        IndexLocation{assigned_id, idx.index_id};
    st.created_index_keys.insert(idx_key);
    ov->all_ever_created_index_keys.insert(idx_key);
  }

  if (!extra_sequences.empty()) {
    std::lock_guard<std::mutex> seq_lock(seq_mu_);
    for (const SequenceCatalogEntry& seq : extra_sequences) {
      st.upserted_sequences[seq.seq_id] = seq;
      st.seq_name_overrides[SchemaObjectKey{seq.schema_name, seq.seq_name}] =
          seq.seq_id;
      st.created_seq_ids.insert(seq.seq_id);
      st.staged_seq_runtime[seq.seq_id] = SequenceRuntimeState{
          seq.start_value, /*is_called=*/false, seq.start_value,
          /*persisted_is_called=*/false};
    }
  }

  return entry_ptr;
}

Status Catalog::DropTableInTxn(std::string_view schema, std::string_view name,
                               bool if_exists, uint64_t txn_id,
                               size_t savepoint_depth) {
  if (engine_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::DropTableInTxn called with null RocksEngine");
  }

  const std::string_view norm_schema = catalog_detail::NormalizeSchema(schema);
  std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* existing_ov = FindOverlayLocked(txn_id);

  const std::shared_ptr<const TableCatalogEntry> entry =
      ResolveTableByNameLocked(norm_schema, name, existing_ov);
  if (!entry) {
    if (if_exists) {
      return Status::Ok();
    }
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "table \"" + std::string(name) + "\" does not exist");
  }

  auto ov_res = EnsureTxnOverlayLocked(txn_id, savepoint_depth);
  if (!ov_res.ok()) {
    return ov_res.status();
  }
  TxnCatalogOverlay* ov = ov_res.value();

  // Enforce `RESTRICT` referential integrity against all visible surviving
  // tables (ignoring self-FKs on `entry` itself).
  auto check_fk_dep = [&](const TableCatalogEntry* other_tbl) -> Status {
    if (other_tbl == nullptr || other_tbl->table_id == entry->table_id) {
      return Status::Ok();
    }
    for (const ForeignKeyConstraintDef& fk : other_tbl->foreign_keys) {
      if (fk.ref_table_id == entry->table_id) {
        return Status::Errorf(
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
            "cannot drop table \"{}\" because constraint \"{}\" on table "
            "\"{}\" depends on it",
            entry->table_name, fk.name, other_tbl->table_name);
      }
    }
    return Status::Ok();
  };
  for (const auto& [ctid, ctbl] : tables_by_id_) {
    (void)ctbl;
    const auto resolved_tbl = ResolveTableByIdLocked(ctid, ov);
    if (Status st = check_fk_dep(resolved_tbl.get()); !st.ok()) {
      return st;
    }
  }
  for (const auto& [utid, utbl] : ov->state.upserted_tables) {
    if (ov->state.deleted_table_ids.contains(utid) ||
        tables_by_id_.find(utid) != tables_by_id_.end()) {
      continue;
    }
    if (Status st = check_fk_dep(utbl.get()); !st.ok()) {
      return st;
    }
  }

  // Defense-in-depth `RESTRICT` view dependency check: reject dropping a table
  // while any surviving view still references `entry->table_id` (callers
  // handling `CASCADE` drop dependent views before `DropTableInTxn`).
  for (const auto& view : ListAllViewsLocked(ov)) {
    if (view == nullptr) {
      continue;
    }
    if (std::find(view->dep_table_ids.begin(), view->dep_table_ids.end(),
                  entry->table_id) != view->dep_table_ids.end()) {
      return Status::Errorf(
          SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
          "cannot drop table \"{}\" because view \"{}\" depends on it",
          entry->table_name, view->view_name);
    }
  }

  auto& st = ov->state;
  st.deleted_table_ids.insert(entry->table_id);
  st.upserted_tables.erase(entry->table_id);
  st.name_overrides[SchemaObjectKey{entry->schema_name, entry->table_name}] =
      std::nullopt;
  for (const IndexCatalogEntry& idx : entry->indexes) {
    st.index_name_overrides[SchemaObjectKey{idx.schema_name, idx.index_name}] =
        std::nullopt;
    st.dropped_index_keys.insert(
        EncodeIndexKeyId(entry->table_id, idx.index_id));
  }
  for (const ExtendedStatDef& ext : entry->extended_stats) {
    st.ext_stat_name_overrides[SchemaObjectKey{ext.schema_name,
                                               ext.stat_name}] = std::nullopt;
  }

  // Cascade-drop all visible sequences owned by this table (`SERIAL`,
  // `IDENTITY`, or explicit `OWNED BY`).
  std::vector<SequenceCatalogEntry> owned_seqs;
  for (const auto& [sid, seq] : sequences_by_id_) {
    if (st.deleted_seq_ids.contains(sid)) {
      continue;
    }
    const auto resolved = ResolveSequenceByIdLocked(sid, ov);
    if (resolved.has_value() && resolved->owned_by_table_id == entry->table_id) {
      owned_seqs.push_back(*resolved);
    }
  }
  for (const auto& [sid, seq] : st.upserted_sequences) {
    if (st.deleted_seq_ids.contains(sid) ||
        sequences_by_id_.find(sid) != sequences_by_id_.end()) {
      continue;
    }
    if (seq.owned_by_table_id == entry->table_id) {
      owned_seqs.push_back(seq);
    }
  }
  if (!owned_seqs.empty()) {
    std::lock_guard<std::mutex> seq_lock(seq_mu_);
    for (const SequenceCatalogEntry& seq : owned_seqs) {
      st.deleted_seq_ids.insert(seq.seq_id);
      st.upserted_sequences.erase(seq.seq_id);
      st.seq_name_overrides[SchemaObjectKey{seq.schema_name, seq.seq_name}] =
          std::nullopt;
      st.staged_seq_runtime.erase(seq.seq_id);
    }
  }

  return Status::Ok();
}

Result<IndexCatalogEntry> Catalog::CreateIndexInTxn(
    const CreateIndexRequest& req, Transaction* txn, size_t savepoint_depth) {
  if (engine_ == nullptr || txn == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::CreateIndexInTxn called with null RocksEngine or Transaction");
  }
  if (txn->state() != Transaction::State::ACTIVE) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::CreateIndexInTxn called on non-active transaction");
  }
  if (txn->is_read_only()) {
    return Status::Error(
        SqlState::READ_ONLY_SQL_TRANSACTION,
        "cannot execute CREATE INDEX in a read-only transaction");
  }
  if (Status st = catalog_detail::ValidateCreateIndexRequest(req); !st.ok()) {
    return st;
  }

  const std::string_view norm_schema =
      catalog_detail::NormalizeSchema(req.schema_name);
  std::shared_ptr<const TableCatalogEntry> old_table_ptr;
  bool is_created_in_txn = false;

  // Phase 1: Validate target table, duplicate index name (`if_not_exists`),
  // and key columns under unique `cache_mu_` against `txn`'s own overlay.
  {
    std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);
    const TxnCatalogOverlay* existing_ov = FindOverlayLocked(txn->txn_id());

    old_table_ptr =
        ResolveTableByNameLocked(norm_schema, req.table_name, existing_ov);
    if (!old_table_ptr) {
      return Status::Error(
          SqlState::UNDEFINED_TABLE,
          "relation \"" + std::string(norm_schema) + "." + req.table_name +
              "\" does not exist");
    }

    auto existing_idx =
        ResolveIndexLocked(norm_schema, req.index_name, existing_ov);
    if (!existing_idx.ok()) {
      return existing_idx.status();
    }
    if (existing_idx.value().has_value()) {
      if (req.if_not_exists) {
        return *existing_idx.value();
      }
      return Status::Error(
          SqlState::DUPLICATE_OBJECT,
          "relation \"" + req.index_name + "\" already exists");
    }

    // Reject collisions against tables, implicit `<tbl>_pkey` PKs, or
    // sequences in the same schema.
    if (RelationNameExistsLocked(norm_schema, req.index_name, existing_ov)) {
      return Status::Error(
          SqlState::DUPLICATE_TABLE,
          "relation \"" + req.index_name + "\" already exists");
    }

    if (Status st = catalog_detail::ValidateIndexKeyColumns(
            *old_table_ptr, req.index_name, req.key_columns);
        !st.ok()) {
      return st;
    }

    is_created_in_txn =
        (existing_ov != nullptr &&
         existing_ov->state.created_table_ids.contains(
             old_table_ptr->table_id));
  }

  const std::string table_prefix =
      KeyCodec::EncodeTablePrefix(old_table_ptr->table_id);

  // Phase 2: Under `REPEATABLE READ` / `SERIALIZABLE`, reject concurrent table
  // writes committed after `txn->read_ts()` in O(1) via `TableWriteTsTracker`
  // (covering INSERT, UPDATE, DELETE, TRUNCATE, and destructive ALTER TABLE).
  if (!is_created_in_txn &&
      txn->isolation_level() != IsolationLevel::READ_COMMITTED &&
      txn->HasTableWritesAfter(old_table_ptr->table_id)) {
    return Status::Error(
        SqlState::SERIALIZATION_FAILURE,
        "could not serialize access due to concurrent update on table "
        "during CREATE INDEX");
  }

  // Phase 3: Allocate `assigned_index_id` directly from global
  // `Catalog::next_index_id_` under `cache_mu_` right after validation +
  // concurrency checks pass, and validate JSON eagerly before releasing
  // `cache_mu_` for backfill. Keep `created_commit_ts = 0` inside the
  // uncommitted overlay so the creating transaction can scan its own index via
  // RYOW; `ExecuteBarrierDdlCommit` and `ApplyTxnOverlayCommit` stamp the real
  // commit timestamp at `COMMIT`.
  uint32_t assigned_index_id = 0;
  TableCatalogEntry updated_table = *old_table_ptr;
  IndexCatalogEntry new_index;
  {
    std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);
    if (next_index_id_ == std::numeric_limits<uint32_t>::max()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog::CreateIndexInTxn exhausted uint32_t index IDs");
    }

    auto ov_res = EnsureTxnOverlayLocked(txn->txn_id(), savepoint_depth);
    if (!ov_res.ok()) {
      return ov_res.status();
    }
    TxnCatalogOverlay* ov = ov_res.value();

    assigned_index_id = next_index_id_;
    new_index = IndexCatalogEntry{
        assigned_index_id,
        old_table_ptr->table_id,
        old_table_ptr->schema_name,
        req.index_name,
        req.is_unique,
        req.key_columns,
        /*created_commit_ts=*/0,
    };
    updated_table.indexes.push_back(new_index);
    if (auto serialized = catalog_detail::SerializeTableJson(updated_table);
        !serialized.ok()) {
      return serialized.status();
    }

    next_index_id_ = assigned_index_id + 1;
    ov->min_next_index_id = std::max(ov->min_next_index_id, next_index_id_);
    ov->all_ever_created_index_keys.insert(
        EncodeIndexKeyId(old_table_ptr->table_id, assigned_index_id));
  }

  // Phase 4: Backfill strictly OUTSIDE `cache_mu_` (preventing any
  // `cache_mu_ <-> SsiManager::State::mu` nesting) via `txn->ScanPrefix()`,
  // covering both committed rows at `txn->read_ts()` and uncommitted rows
  // buffered earlier in `txn`.
  std::unique_ptr<TxnIterator> iter =
      txn->ScanPrefix(table_prefix, kOlapScanReadOptions);
  if (!iter) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::CreateIndexInTxn failed to open TxnIterator");
  }

  Status backfill_st = catalog_detail::CollectIndexBackfillEntries(
      *old_table_ptr, assigned_index_id, req, iter.get(),
      [&](std::string idx_key, std::string idx_val) -> Status {
        return txn->BufferPut(std::move(idx_key), std::move(idx_val),
                              WriteIntent::INSERT);
      });
  // Close `iter` strictly BEFORE `CommitStatement()` / `RollbackStatement()`
  // so no live `TxnIterator` remains active across statement boundaries.
  iter.reset();
  if (!backfill_st.ok()) {
    txn->RollbackStatement();
    return backfill_st;
  }

  if (Status commit_stmt_st = txn->CommitStatement(); !commit_stmt_st.ok()) {
    txn->RollbackStatement();
    return commit_stmt_st;
  }

  // Phase 5: Publish the new index into `txn_overlays_[txn_id]->state`.
  {
    std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);
    TxnCatalogOverlay* ov = FindMutableOverlayLocked(txn->txn_id());
    if (ov == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog::CreateIndexInTxn overlay lost during backfill");
    }

    auto updated_ptr =
        std::make_shared<const TableCatalogEntry>(std::move(updated_table));
    auto& st = ov->state;
    st.upserted_tables[old_table_ptr->table_id] = std::move(updated_ptr);
    st.index_name_overrides
        [SchemaObjectKey{new_index.schema_name, new_index.index_name}] =
        IndexLocation{old_table_ptr->table_id, assigned_index_id};
    st.created_index_keys.insert(
        EncodeIndexKeyId(old_table_ptr->table_id, assigned_index_id));
  }

  return new_index;
}

Status Catalog::DropIndexInTxn(std::string_view schema,
                               std::string_view index_name, bool if_exists,
                               uint64_t txn_id, size_t savepoint_depth) {
  if (engine_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::DropIndexInTxn called with null RocksEngine");
  }

  const std::string_view norm_schema = catalog_detail::NormalizeSchema(schema);
  std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* existing_ov = FindOverlayLocked(txn_id);

  auto resolved = ResolveIndexLocked(norm_schema, index_name, existing_ov);
  if (!resolved.ok()) {
    return resolved.status();
  }
  if (!resolved.value().has_value()) {
    if (if_exists) {
      return Status::Ok();
    }
    return Status::Error(
        SqlState::UNDEFINED_OBJECT,
        "index \"" + std::string(index_name) + "\" does not exist");
  }

  const IndexCatalogEntry& target_idx = *resolved.value();
  if (target_idx.is_constraint) {
    return Status::Error(
        SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
        "cannot drop index \"" + target_idx.index_name +
            "\" because constraint \"" + target_idx.index_name +
            "\" requires it");
  }
  const std::shared_ptr<const TableCatalogEntry> tbl =
      ResolveTableByIdLocked(target_idx.table_id, existing_ov);
  if (!tbl) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::DropIndexInTxn missing owning table for index \"" +
            std::string(index_name) + "\"");
  }

  // Reject dropping a standalone UNIQUE index when any visible FK relies on
  // it as its sole covering unique key.
  if (target_idx.is_unique) {
    auto check_idx_fk_dep = [&](const TableCatalogEntry* other_tbl) -> Status {
      if (other_tbl == nullptr) return Status::Ok();
      for (const ForeignKeyConstraintDef& fk : other_tbl->foreign_keys) {
        if (fk.ref_table_id == tbl->table_id &&
            !HasCoveringUniqueKey(*tbl, fk.ref_col_ids,
                                  /*excluded_index_id=*/target_idx.index_id)) {
          return Status::Errorf(
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
              "cannot drop index \"{}\" because constraint \"{}\" on table "
              "\"{}\" depends on it",
              target_idx.index_name, fk.name, other_tbl->table_name);
        }
      }
      return Status::Ok();
    };
    for (const auto& [ctid, ctbl] : tables_by_id_) {
      (void)ctbl;
      const auto resolved_tbl = ResolveTableByIdLocked(ctid, existing_ov);
      if (Status st = check_idx_fk_dep(resolved_tbl.get()); !st.ok()) {
        return st;
      }
    }
    if (existing_ov != nullptr) {
      for (const auto& [utid, utbl] : existing_ov->state.upserted_tables) {
        if (existing_ov->state.deleted_table_ids.contains(utid) ||
            tables_by_id_.find(utid) != tables_by_id_.end()) {
          continue;
        }
        if (Status st = check_idx_fk_dep(utbl.get()); !st.ok()) {
          return st;
        }
      }
    }
  }

  TableCatalogEntry updated_table = *tbl;
  const size_t removed = std::erase_if(
      updated_table.indexes, [&](const IndexCatalogEntry& entry) {
        return entry.index_id == target_idx.index_id;
      });
  if (removed != 1) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::DropIndexInTxn failed to locate index entry on owning table");
  }

  auto serialized = catalog_detail::SerializeTableJson(updated_table);
  if (!serialized.ok()) {
    return serialized.status();
  }

  auto ov_res = EnsureTxnOverlayLocked(txn_id, savepoint_depth);
  if (!ov_res.ok()) {
    return ov_res.status();
  }
  TxnCatalogOverlay* ov = ov_res.value();

  auto& st = ov->state;
  st.upserted_tables[target_idx.table_id] =
      std::make_shared<const TableCatalogEntry>(std::move(updated_table));
  st.index_name_overrides
      [SchemaObjectKey{target_idx.schema_name, target_idx.index_name}] =
      std::nullopt;
  st.dropped_index_keys.insert(
      EncodeIndexKeyId(target_idx.table_id, target_idx.index_id));

  return Status::Ok();
}

void Catalog::OnTxnSavepoint(uint64_t txn_id) {
  std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);
  if (TxnCatalogOverlay* ov = FindMutableOverlayLocked(txn_id);
      ov != nullptr) {
    ov->savepoint_states.push_back(ov->state);
  }
}

void Catalog::OnTxnRollbackToSavepoint(uint64_t txn_id, size_t sp_idx) {
  std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);
  if (TxnCatalogOverlay* ov = FindMutableOverlayLocked(txn_id);
      ov != nullptr && sp_idx < ov->savepoint_states.size()) {
    ov->state = ov->savepoint_states[sp_idx];
    // Preserve savepoint frame `sp_idx` for repeated rollbacks while
    // discarding inner savepoints, matching `TxnWriteBuffer`.
    ov->savepoint_states.resize(sp_idx + 1);
  }
}

void Catalog::OnTxnReleaseSavepoint(uint64_t txn_id, size_t sp_idx) {
  std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);
  if (TxnCatalogOverlay* ov = FindMutableOverlayLocked(txn_id);
      ov != nullptr && sp_idx < ov->savepoint_states.size()) {
    ov->savepoint_states.resize(sp_idx);
  }
}

bool Catalog::HasActiveTxnOverlay(uint64_t txn_id) const {
  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
  return FindOverlayLocked(txn_id) != nullptr;
}

Result<CatalogCommitPlan> Catalog::PrepareTxnOverlayCommit(uint64_t txn_id) {
  std::vector<std::shared_ptr<RowIdSequenceSlot>> frozen_rowid_slots;
  std::vector<std::shared_ptr<SequenceRuntimeSlot>> frozen_seq_slots;
  bool barriers_transferred = false;

  // Declared strictly BEFORE `cache_lock` so any early error return releases
  // `cache_mu_` first and then decrements `pending_ddl_barriers` + wakes
  // blocked `AllocateRowId`/`NextVal`/`SetVal` waiters with zero `cache_mu_`
  // held.
  struct PrepareBarrierRollback {
    std::vector<std::shared_ptr<RowIdSequenceSlot>>* rowid_slots;
    std::vector<std::shared_ptr<SequenceRuntimeSlot>>* seq_slots;
    bool* transferred;
    ~PrepareBarrierRollback() {
      if (*transferred) {
        return;
      }
      for (const auto& s : *rowid_slots) {
        {
          std::lock_guard<std::mutex> lock(s->mu);
          if (s->pending_ddl_barriers > 0) {
            --s->pending_ddl_barriers;
          }
        }
        s->ddl_cv.notify_all();
      }
      for (const auto& s : *seq_slots) {
        {
          std::lock_guard<std::mutex> lock(s->mu);
          if (s->pending_ddl_barriers > 0) {
            --s->pending_ddl_barriers;
          }
        }
        s->ddl_cv.notify_all();
      }
    }
  } barrier_rollback{&frozen_rowid_slots, &frozen_seq_slots,
                     &barriers_transferred};

  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
  TxnCatalogOverlay* ov_ptr = FindMutableOverlayLocked(txn_id);
  if (ov_ptr == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::PrepareTxnOverlayCommit called without matching active "
        "overlay");
  }

  const TxnCatalogOverlay& ov = *ov_ptr;
  const TxnCatalogOverlay::OverlayState& st = ov.state;
  CatalogCommitPlan plan;

  // 1. Dropped tables: record deferred `DeleteRange` intervals and `cf_meta`
  //    deletes strictly for pre-existing committed tables, while recording ALL
  //    dropped/rolled-back `table_id`s so `TxnManager::Commit` filters out
  //    their stale buffered writes.
  for (uint32_t tid : st.deleted_table_ids) {
    plan.dropped_table_ids.insert(tid);
    const auto global_it = tables_by_id_.find(tid);
    if (global_it == tables_by_id_.end()) {
      continue;
    }

    plan.dropped_committed_table_ids.insert(tid);
    if (Status range_st = catalog_detail::AppendTableAndIndexDeleteRanges(
            tid, *global_it->second, "Catalog::PrepareTxnOverlayCommit",
            &plan.deferred_drop_ranges);
        !range_st.ok()) {
      return range_st;
    }
    for (const IndexCatalogEntry& idx : global_it->second->indexes) {
      plan.dropped_index_keys.insert(EncodeIndexKeyId(tid, idx.index_id));
    }
    plan.meta_deletes.push_back(catalog_detail::TableMetaKey(tid));
    plan.meta_deletes.push_back(catalog_detail::StatsMetaKey(tid));
    plan.meta_deletes.push_back(catalog_detail::RowIdSeqMetaKey(tid));
  }

  // Freeze committed `_rowid` slots for every pre-existing table being dropped
  // so concurrent `AllocateRowId` calls cannot resurrect `seq:rowid:<tid>` in
  // `cf_meta` across the `Prepare -> Commit -> Apply` window.
  if (!plan.dropped_committed_table_ids.empty()) {
    std::lock_guard<std::mutex> seq_lock(seq_mu_);
    for (uint32_t tid : plan.dropped_committed_table_ids) {
      auto& slot_ptr = rowid_seqs_[tid];
      if (!slot_ptr) {
        slot_ptr = std::make_shared<RowIdSequenceSlot>();
      }
      {
        std::lock_guard<std::mutex> slot_lock(slot_ptr->mu);
        ++slot_ptr->pending_ddl_barriers;
      }
      frozen_rowid_slots.push_back(slot_ptr);
    }
  }

  for (uint32_t ever_tid : ov.all_ever_created_table_ids) {
    if (st.deleted_table_ids.contains(ever_tid) ||
        st.upserted_tables.find(ever_tid) == st.upserted_tables.end()) {
      plan.dropped_table_ids.insert(ever_tid);
    }
  }

  // 2. Dropped indexes: include explicit drops AND savepoint-rolled-back
  //    indexes for write-buffer filtering, and enqueue deferred drop ranges
  //    strictly for pre-existing committed indexes removed from surviving
  //    tables.
  for (uint64_t idx_key : st.dropped_index_keys) {
    plan.dropped_index_keys.insert(idx_key);
  }

  for (uint64_t ever_idx_key : ov.all_ever_created_index_keys) {
    const uint32_t tid = static_cast<uint32_t>(ever_idx_key >> 32);
    const uint32_t iid = static_cast<uint32_t>(ever_idx_key & 0xFFFFFFFFu);
    if (st.deleted_table_ids.contains(tid)) {
      plan.dropped_index_keys.insert(ever_idx_key);
      continue;
    }
    const auto up_it = st.upserted_tables.find(tid);
    bool surviving = false;
    if (up_it != st.upserted_tables.end()) {
      for (const IndexCatalogEntry& idx : up_it->second->indexes) {
        if (idx.index_id == iid) {
          surviving = true;
          break;
        }
      }
    }
    if (!surviving) {
      plan.dropped_index_keys.insert(ever_idx_key);
    }
  }

  for (const auto& [tid, updated_entry] : st.upserted_tables) {
    if (st.deleted_table_ids.contains(tid)) {
      continue;
    }
    const auto global_it = tables_by_id_.find(tid);
    if (global_it == tables_by_id_.end()) {
      continue;
    }
    for (const IndexCatalogEntry& g_idx : global_it->second->indexes) {
      bool still_present = false;
      for (const IndexCatalogEntry& u_idx : updated_entry->indexes) {
        if (u_idx.index_id == g_idx.index_id) {
          still_present = true;
          break;
        }
      }
      if (!still_present) {
        const std::string idx_prefix =
            KeyCodec::EncodeIndexPrefix(tid, g_idx.index_id);
        auto idx_upper_res = catalog_detail::ComputePrefixUpper(
            idx_prefix, "Catalog::PrepareTxnOverlayCommit index");
        if (!idx_upper_res.ok()) {
          return idx_upper_res.status();
        }
        plan.deferred_drop_ranges.emplace_back(
            idx_prefix, std::move(idx_upper_res).value());
        plan.dropped_index_keys.insert(EncodeIndexKeyId(tid, g_idx.index_id));
      }
    }
  }

  // 3. Surviving upserted tables (`table:<tid>` JSON and staged
  //    `seq:rowid:<tid>`). Tables containing newly created indexes defer
  //    JSON serialization until `ExecuteBarrierDdlCommit` assigns
  //    `effective_commit_ts` so `created_commit_ts` matches the commit batch.
  //
  // First, enforce global cross-namespace relation-name uniqueness against
  // committed catalog state (excluding objects dropped by THIS transaction) so
  // concurrent `CREATE TABLE` (with auto-named `SERIAL`/`UNIQUE`), `CREATE
  // SEQUENCE`, and `CREATE INDEX` can NEVER commit duplicate `(schema, name)`
  // entries into `cf_meta`.
  auto committed_name_conflicts = [&](const std::string& schema,
                                      const std::string& name,
                                      uint32_t self_tid,
                                      uint32_t self_iid,
                                      uint32_t self_sid,
                                      uint32_t self_vid) -> bool {
    if (const auto tit = tables_by_name_.find(SchemaObjectView{schema, name});
        tit != tables_by_name_.end() &&
        tit->second->table_id != self_tid &&
        !st.deleted_table_ids.contains(tit->second->table_id)) {
      // Resolve through `st.upserted_tables` so a table renamed AWAY from
      // `(schema, name)` earlier in the same transaction does not block reuse
      // or swap-rename (`RENAME a -> tmp; RENAME b -> a`).
      const uint32_t hit_tid = tit->second->table_id;
      const std::shared_ptr<const TableCatalogEntry> eff_tbl =
          st.upserted_tables.contains(hit_tid) ? st.upserted_tables.at(hit_tid)
                                               : tit->second;
      if (eff_tbl != nullptr && eff_tbl->schema_name == schema &&
          eff_tbl->table_name == name) {
        return true;
      }
    }
    if (const auto vit = views_by_name_.find(SchemaObjectView{schema, name});
        vit != views_by_name_.end() &&
        vit->second->view_id != self_vid &&
        !st.deleted_view_ids.contains(vit->second->view_id)) {
      const uint32_t hit_vid = vit->second->view_id;
      const std::shared_ptr<const ViewCatalogEntry> eff_view =
          st.upserted_views.contains(hit_vid) ? st.upserted_views.at(hit_vid)
                                              : vit->second;
      if (eff_view != nullptr && eff_view->schema_name == schema &&
          eff_view->view_name == name) {
        return true;
      }
    }
    if (const auto sit = sequences_by_name_.find(SchemaObjectView{schema, name});
        sit != sequences_by_name_.end() &&
        sit->second != self_sid &&
        !st.deleted_seq_ids.contains(sit->second)) {
      const uint32_t hit_sid = sit->second;
      if (const auto us_it = st.upserted_sequences.find(hit_sid);
          us_it != st.upserted_sequences.end()) {
        if (us_it->second.schema_name == schema &&
            us_it->second.seq_name == name) {
          return true;
        }
      } else {
        return true;
      }
    }
    if (const auto iit = indexes_by_name_.find(SchemaObjectView{schema, name});
        iit != indexes_by_name_.end() &&
        iit->second.index_id != self_iid &&
        !st.deleted_table_ids.contains(iit->second.table_id)) {
      // Check whether this committed index was dropped/renamed in
      // `st.upserted_tables`.
      bool still_holds_name = true;
      if (const auto ut_it = st.upserted_tables.find(iit->second.table_id);
          ut_it != st.upserted_tables.end()) {
        still_holds_name = false;
        for (const IndexCatalogEntry& u_idx : ut_it->second->indexes) {
          if (u_idx.index_id == iit->second.index_id &&
              u_idx.schema_name == schema && u_idx.index_name == name) {
            still_holds_name = true;
            break;
          }
        }
      }
      if (still_holds_name) {
        return true;
      }
    }
    // Check explicit PK constraint/index names (`EffectivePkName()`) across
    // BOTH committed tables AND newly created tables in `st.upserted_tables`.
    for (const auto& [ctid, ctbl] : tables_by_id_) {
      if (ctid == self_tid || st.deleted_table_ids.contains(ctid)) {
        continue;
      }
      const std::shared_ptr<const TableCatalogEntry> effective_tbl =
          st.upserted_tables.contains(ctid) ? st.upserted_tables.at(ctid)
                                            : ctbl;
      if (effective_tbl != nullptr && effective_tbl->schema_name == schema &&
          effective_tbl->EffectivePkName() == name) {
        return true;
      }
    }
    for (const auto& [utid, utbl] : st.upserted_tables) {
      if (utid == self_tid || st.deleted_table_ids.contains(utid) ||
          tables_by_id_.contains(utid)) {
        continue;
      }
      if (utbl != nullptr && utbl->schema_name == schema &&
          utbl->EffectivePkName() == name) {
        return true;
      }
    }
    return false;
  };

  std::vector<uint32_t> surviving_tids;
  surviving_tids.reserve(st.upserted_tables.size());
  for (const auto& [tid, entry_ptr] : st.upserted_tables) {
    (void)entry_ptr;
    if (!st.deleted_table_ids.contains(tid)) {
      surviving_tids.push_back(tid);
    }
  }
  std::sort(surviving_tids.begin(), surviving_tids.end());

  for (uint32_t tid : surviving_tids) {
    const std::shared_ptr<const TableCatalogEntry>& entry_ptr =
        st.upserted_tables.at(tid);
    const auto global_it = tables_by_id_.find(tid);
    const bool is_created = st.created_table_ids.contains(tid);
    const bool is_renamed =
        !is_created && global_it != tables_by_id_.end() &&
        (global_it->second->schema_name != entry_ptr->schema_name ||
         global_it->second->table_name != entry_ptr->table_name);

    if (is_created || is_renamed) {
      if (committed_name_conflicts(entry_ptr->schema_name,
                                   entry_ptr->table_name, tid, 0, 0, 0)) {
        return Status::Error(
            SqlState::DUPLICATE_TABLE,
            "relation \"" + entry_ptr->table_name + "\" already exists");
      }
    }

    const std::string new_pk_name = entry_ptr->EffectivePkName();
    const std::string old_pk_name =
        (global_it != tables_by_id_.end())
            ? global_it->second->EffectivePkName()
            : std::string{};
    const bool schema_changed =
        !is_created && global_it != tables_by_id_.end() &&
        global_it->second->schema_name != entry_ptr->schema_name;
    if (!new_pk_name.empty() &&
        (is_created || schema_changed || new_pk_name != old_pk_name)) {
      if (committed_name_conflicts(entry_ptr->schema_name, new_pk_name, tid, 0,
                                   0, 0)) {
        return Status::Error(
            SqlState::DUPLICATE_TABLE,
            "relation \"" + new_pk_name + "\" already exists");
      }
    }

    for (const IndexCatalogEntry& idx : entry_ptr->indexes) {
      const uint64_t key_id = EncodeIndexKeyId(tid, idx.index_id);
      if (st.created_index_keys.contains(key_id) || is_created ||
          schema_changed) {
        if (committed_name_conflicts(idx.schema_name, idx.index_name, 0,
                                     idx.index_id, 0, 0)) {
          return Status::Error(
              SqlState::DUPLICATE_TABLE,
              "relation \"" + idx.index_name + "\" already exists");
        }
      }
    }
  }

  for (uint32_t tid : st.cleared_stats_table_ids) {
    if (!st.deleted_table_ids.contains(tid) &&
        tables_by_id_.find(tid) != tables_by_id_.end()) {
      plan.meta_deletes.push_back(catalog_detail::StatsMetaKey(tid));
      // Only suppress mutation counting for pure `TRUNCATE` (not row-rewriting
      // `ALTER TABLE`), so an altered table whose stats were cleared still
      // qualifies for background `AUTO-ANALYZE`.
      if (!st.rewritten_table_ids.contains(tid)) {
        plan.cleared_stats_table_ids.insert(tid);
      }
    }
  }

  bool has_surviving_created_table = false;
  {
    std::lock_guard<std::mutex> seq_lock(seq_mu_);
    for (uint32_t tid : surviving_tids) {
      const std::shared_ptr<const TableCatalogEntry>& entry_ptr =
          st.upserted_tables.at(tid);

      bool has_created_index = false;
      for (const IndexCatalogEntry& idx : entry_ptr->indexes) {
        const uint64_t key_id = EncodeIndexKeyId(tid, idx.index_id);
        if (st.created_index_keys.contains(key_id)) {
          plan.created_index_keys.insert(key_id);
          has_created_index = true;
        }
      }

      bool has_stamped_constraints = false;
      if (const auto chk_it = st.created_check_names.find(tid);
          chk_it != st.created_check_names.end()) {
        for (const CheckConstraintDef& chk : entry_ptr->check_constraints) {
          if (chk_it->second.contains(chk.name)) {
            plan.created_check_names[tid].insert(chk.name);
            has_stamped_constraints = true;
          }
        }
      }
      if (const auto fk_it = st.created_fk_ids.find(tid);
          fk_it != st.created_fk_ids.end()) {
        for (const ForeignKeyConstraintDef& fk : entry_ptr->foreign_keys) {
          if (fk_it->second.contains(fk.fk_id)) {
            plan.created_fk_ids[tid].insert(fk.fk_id);
            has_stamped_constraints = true;
          }
        }
      }
      if (const auto nn_it = st.set_not_null_col_ids.find(tid);
          nn_it != st.set_not_null_col_ids.end()) {
        for (const ColumnDef& col : entry_ptr->columns) {
          if (!col.nullable && nn_it->second.contains(col.col_id)) {
            plan.set_not_null_col_ids[tid].insert(col.col_id);
            has_stamped_constraints = true;
          }
        }
      }

      const bool is_rewritten = st.rewritten_table_ids.contains(tid);
      if (is_rewritten) {
        plan.rewritten_table_ids.insert(tid);
      }

      if (has_created_index || has_stamped_constraints || is_rewritten) {
        plan.tables_to_stamp.push_back(entry_ptr);
      } else {
        auto serialized = catalog_detail::SerializeTableJson(*entry_ptr);
        if (!serialized.ok()) {
          return serialized.status();
        }
        plan.meta_puts.emplace_back(catalog_detail::TableMetaKey(tid),
                                    std::move(serialized).value());
      }

      if (st.created_table_ids.contains(tid)) {
        has_surviving_created_table = true;
        if (const auto seq_it = ov.staged_rowid_next.find(tid);
            seq_it != ov.staged_rowid_next.end() && seq_it->second > 1) {
          const int64_t hwm = ComputeStagedRowIdHwm(seq_it->second);
          plan.meta_puts.emplace_back(catalog_detail::RowIdSeqMetaKey(tid),
                                      std::to_string(hwm));
        }
      }
    }
  }

  // 4. Sequences: emit `cf_meta` deletes for dropped pre-existing sequences,
  //    and `seq_def:<sid>` + `seq_val:<sid>` puts for surviving created/altered
  //    sequences.
  for (uint32_t sid : st.deleted_seq_ids) {
    if (sequences_by_id_.find(sid) != sequences_by_id_.end()) {
      plan.meta_deletes.push_back(catalog_detail::SeqDefMetaKey(sid));
      plan.meta_deletes.push_back(catalog_detail::SeqValMetaKey(sid));
    }
  }

  std::vector<uint32_t> surviving_sids;
  surviving_sids.reserve(st.upserted_sequences.size());
  for (const auto& [sid, seq_entry] : st.upserted_sequences) {
    (void)seq_entry;
    if (!st.deleted_seq_ids.contains(sid)) {
      surviving_sids.push_back(sid);
    }
  }
  std::sort(surviving_sids.begin(), surviving_sids.end());

  bool has_surviving_created_seq = false;
  {
    std::lock_guard<std::mutex> seq_lock(seq_mu_);

    // Freeze committed `SequenceRuntimeSlot`s for every pre-existing sequence
    // being dropped so concurrent `NextVal`/`SetVal` cannot resurrect
    // `seq_val:<sid>` in `cf_meta` across the barrier commit window.
    for (uint32_t sid : st.deleted_seq_ids) {
      const auto prev_seq_it = sequences_by_id_.find(sid);
      if (prev_seq_it == sequences_by_id_.end()) {
        continue;
      }
      auto& slot_ptr = seq_runtime_[sid];
      if (!slot_ptr) {
        const SequenceCatalogEntry& prev_def = prev_seq_it->second;
        slot_ptr = std::make_shared<SequenceRuntimeSlot>(
            prev_def,
            SequenceRuntimeState{prev_def.start_value, /*is_called=*/false,
                                 prev_def.start_value,
                                 /*persisted_is_called=*/false});
      }
      {
        std::lock_guard<std::mutex> slot_lock(slot_ptr->mu);
        ++slot_ptr->pending_ddl_barriers;
      }
      frozen_seq_slots.push_back(slot_ptr);
    }

    for (uint32_t sid : surviving_sids) {
      const SequenceCatalogEntry& seq_entry = st.upserted_sequences.at(sid);
      const auto prev_seq_it = sequences_by_id_.find(sid);
      const bool seq_renamed =
          !st.created_seq_ids.contains(sid) &&
          prev_seq_it != sequences_by_id_.end() &&
          (prev_seq_it->second.schema_name != seq_entry.schema_name ||
           prev_seq_it->second.seq_name != seq_entry.seq_name);
      if (st.created_seq_ids.contains(sid) || seq_renamed) {
        if (committed_name_conflicts(seq_entry.schema_name, seq_entry.seq_name,
                                     0, 0, sid, 0)) {
          return Status::Error(
              SqlState::DUPLICATE_TABLE,
              "relation \"" + seq_entry.seq_name + "\" already exists");
        }
      }

      // Freeze pre-existing committed sequence slots BEFORE validating
      // `live_rt` and staging `seq_val:<sid>` puts so concurrent `NextVal` /
      // `SetVal` cannot advance past tightened bounds or race with the barrier
      // commit `WriteBatch`.
      std::shared_ptr<SequenceRuntimeSlot> existing_slot;
      if (prev_seq_it != sequences_by_id_.end()) {
        auto& slot_ptr = seq_runtime_[sid];
        if (!slot_ptr) {
          const SequenceCatalogEntry& prev_def = prev_seq_it->second;
          slot_ptr = std::make_shared<SequenceRuntimeSlot>(
              prev_def,
              SequenceRuntimeState{prev_def.start_value, /*is_called=*/false,
                                   prev_def.start_value,
                                   /*persisted_is_called=*/false});
        }
        {
          std::lock_guard<std::mutex> slot_lock(slot_ptr->mu);
          ++slot_ptr->pending_ddl_barriers;
        }
        frozen_seq_slots.push_back(slot_ptr);
        existing_slot = slot_ptr;
      }

      auto def_json = catalog_detail::SerializeSequenceJson(seq_entry);
      if (!def_json.ok()) {
        return def_json.status();
      }
      plan.meta_puts.emplace_back(catalog_detail::SeqDefMetaKey(sid),
                                  std::move(def_json).value());

      if (const auto rt_it = st.staged_seq_runtime.find(sid);
          rt_it != st.staged_seq_runtime.end()) {
        auto val_json = catalog_detail::SerializeSequenceValueJson(
            rt_it->second.cur_val, rt_it->second.is_called);
        if (!val_json.ok()) {
          return val_json.status();
        }
        plan.meta_puts.emplace_back(catalog_detail::SeqValMetaKey(sid),
                                    std::move(val_json).value());
      } else if (prev_seq_it != sequences_by_id_.end() &&
                 existing_slot != nullptr) {
        // Pre-existing sequence altered WITHOUT `RESTART`: re-validate frozen
        // committed `cur_val` against the new `[min_value, max_value]` and
        // flush `seq_val` whenever increment direction flipped or
        // `persisted_hwm` fell outside the tightened bounds.
        std::lock_guard<std::mutex> slot_lock(existing_slot->mu);
        const SequenceRuntimeState& live_rt = existing_slot->rt;
        if (live_rt.is_called &&
            (live_rt.cur_val < seq_entry.min_value ||
             live_rt.cur_val > seq_entry.max_value)) {
          return Status::Errorf(
              SqlState::INVALID_PARAMETER_VALUE,
              "current value ({}) of sequence \"{}\" is out of bounds "
              "({}..{})",
              live_rt.cur_val, seq_entry.seq_name, seq_entry.min_value,
              seq_entry.max_value);
        }
        const bool dir_flipped =
            (prev_seq_it->second.increment > 0) != (seq_entry.increment > 0);
        if (dir_flipped || live_rt.persisted_hwm < seq_entry.min_value ||
            live_rt.persisted_hwm > seq_entry.max_value) {
          auto val_json = catalog_detail::SerializeSequenceValueJson(
              live_rt.cur_val, live_rt.is_called);
          if (!val_json.ok()) {
            return val_json.status();
          }
          plan.meta_puts.emplace_back(catalog_detail::SeqValMetaKey(sid),
                                      std::move(val_json).value());
        }
      }

      if (st.created_seq_ids.contains(sid)) {
        has_surviving_created_seq = true;
      }
    }
  }

  // 4b. Schemas: emit `cf_meta` deletes for dropped pre-existing schemas,
  //     puts for surviving created/renamed schemas, and
  //     `("meta:schemas_initialized", "1")` + any lazily seeded pre-existing
  //     schemas (such as `"public"` on a fresh/legacy DB) so an explicit
  //     `DROP SCHEMA public` never resurrects on reopen.
  const bool touched_schemas =
      !st.deleted_schema_ids.empty() || !st.upserted_schemas.empty();
  for (uint32_t sch_id : st.deleted_schema_ids) {
    if (schemas_by_id_.find(sch_id) != schemas_by_id_.end()) {
      plan.meta_deletes.push_back(catalog_detail::SchemaMetaKey(sch_id));
    }
  }

  std::vector<uint32_t> surviving_sch_ids;
  surviving_sch_ids.reserve(st.upserted_schemas.size());
  for (const auto& [sch_id, sch_entry] : st.upserted_schemas) {
    (void)sch_entry;
    if (!st.deleted_schema_ids.contains(sch_id)) {
      surviving_sch_ids.push_back(sch_id);
    }
  }
  std::sort(surviving_sch_ids.begin(), surviving_sch_ids.end());

  bool has_surviving_created_schema = false;
  for (uint32_t sch_id : surviving_sch_ids) {
    const SchemaCatalogEntry& sch_entry = st.upserted_schemas.at(sch_id);
    const auto prev_it = schemas_by_id_.find(sch_id);
    const bool is_created = st.created_schema_ids.contains(sch_id);
    const bool is_renamed = !is_created && prev_it != schemas_by_id_.end() &&
                            prev_it->second.schema_name != sch_entry.schema_name;
    if (is_created || is_renamed) {
      if (const auto sit = schemas_by_name_.find(sch_entry.schema_name);
          sit != schemas_by_name_.end() && sit->second != sch_id &&
          !st.deleted_schema_ids.contains(sit->second)) {
        const uint32_t hit_id = sit->second;
        const std::string& eff_name =
            st.upserted_schemas.contains(hit_id)
                ? st.upserted_schemas.at(hit_id).schema_name
                : schemas_by_id_.at(hit_id).schema_name;
        if (eff_name == sch_entry.schema_name) {
          return Status::Error(
              SqlState::DUPLICATE_SCHEMA,
              "schema \"" + sch_entry.schema_name + "\" already exists");
        }
      }
    }

    auto sch_json = catalog_detail::SerializeSchemaJson(sch_entry);
    if (!sch_json.ok()) {
      return sch_json.status();
    }
    plan.meta_puts.emplace_back(catalog_detail::SchemaMetaKey(sch_id),
                                std::move(sch_json).value());
    if (is_created) {
      has_surviving_created_schema = true;
    }
  }

  if (touched_schemas) {
    plan.meta_puts.emplace_back(kSchemasInitializedKey, "1");
    if (!schemas_initialized_on_disk_) {
      // Materialize any surviving lazily-seeded schemas (such as built-in
      // `"public"` `schema_id = 1`) onto disk alongside
      // `meta:schemas_initialized = "1"` so they survive restart while any
      // dropped schema stays dropped.
      std::vector<uint32_t> seeded_ids;
      seeded_ids.reserve(schemas_by_id_.size());
      for (const auto& [sid, entry] : schemas_by_id_) {
        (void)entry;
        if (!st.deleted_schema_ids.contains(sid) &&
            !st.upserted_schemas.contains(sid)) {
          seeded_ids.push_back(sid);
        }
      }
      std::sort(seeded_ids.begin(), seeded_ids.end());
      for (uint32_t sid : seeded_ids) {
        auto sch_json =
            catalog_detail::SerializeSchemaJson(schemas_by_id_.at(sid));
        if (!sch_json.ok()) {
          return sch_json.status();
        }
        plan.meta_puts.emplace_back(catalog_detail::SchemaMetaKey(sid),
                                    std::move(sch_json).value());
      }
    }
  }

  // 4c. Views: emit `cf_meta` deletes for dropped pre-existing views and
  //     `view:<vid>` puts for surviving created/replaced/renamed views.
  for (uint32_t vid : st.deleted_view_ids) {
    if (views_by_id_.find(vid) != views_by_id_.end()) {
      plan.meta_deletes.push_back(catalog_detail::ViewMetaKey(vid));
    }
  }

  std::vector<uint32_t> surviving_vids;
  surviving_vids.reserve(st.upserted_views.size());
  for (const auto& [vid, vptr] : st.upserted_views) {
    (void)vptr;
    if (!st.deleted_view_ids.contains(vid)) {
      surviving_vids.push_back(vid);
    }
  }
  std::sort(surviving_vids.begin(), surviving_vids.end());

  bool has_surviving_created_view = false;
  for (uint32_t vid : surviving_vids) {
    const std::shared_ptr<const ViewCatalogEntry>& vptr =
        st.upserted_views.at(vid);
    const auto prev_it = views_by_id_.find(vid);
    const bool is_created = st.created_view_ids.contains(vid);
    const bool is_renamed =
        !is_created && prev_it != views_by_id_.end() &&
        (prev_it->second->schema_name != vptr->schema_name ||
         prev_it->second->view_name != vptr->view_name);
    if (is_created || is_renamed) {
      if (committed_name_conflicts(vptr->schema_name, vptr->view_name, 0, 0, 0,
                                   vid)) {
        return Status::Error(
            SqlState::DUPLICATE_TABLE,
            "relation \"" + vptr->view_name + "\" already exists");
      }
    }

    auto view_json = catalog_detail::SerializeViewJson(*vptr);
    if (!view_json.ok()) {
      return view_json.status();
    }
    plan.meta_puts.emplace_back(catalog_detail::ViewMetaKey(vid),
                                std::move(view_json).value());
    if (is_created) {
      has_surviving_created_view = true;
    }
  }

  // 4d. Composite types: emit `cf_meta` deletes for dropped pre-existing types
  //     and `type:<tid>` puts for surviving created/moved types.
  for (uint32_t typid : st.deleted_type_ids) {
    if (types_by_id_.find(typid) != types_by_id_.end()) {
      plan.meta_deletes.push_back(catalog_detail::TypeMetaKey(typid));
    }
  }

  std::vector<uint32_t> surviving_typids;
  surviving_typids.reserve(st.upserted_types.size());
  for (const auto& [typid, tptr] : st.upserted_types) {
    (void)tptr;
    if (!st.deleted_type_ids.contains(typid)) {
      surviving_typids.push_back(typid);
    }
  }
  std::sort(surviving_typids.begin(), surviving_typids.end());

  bool has_surviving_created_type = false;
  for (uint32_t typid : surviving_typids) {
    const std::shared_ptr<const CompositeTypeEntry>& tptr =
        st.upserted_types.at(typid);
    const auto prev_it = types_by_id_.find(typid);
    const bool is_created = st.created_type_ids.contains(typid);
    const bool is_moved =
        !is_created && prev_it != types_by_id_.end() &&
        (prev_it->second->schema_name != tptr->schema_name ||
         prev_it->second->type_name != tptr->type_name);
    if (is_created || is_moved) {
      if (const auto hit = types_by_name_.find(
              SchemaObjectView{tptr->schema_name, tptr->type_name});
          hit != types_by_name_.end() && hit->second->type_id != typid &&
          !st.deleted_type_ids.contains(hit->second->type_id)) {
        // Resolve the existing type through `st.upserted_types` so a same-txn
        // `ALTER SCHEMA RENAME` + `CREATE TYPE` reuse never falsely conflicts.
        const auto up_it = st.upserted_types.find(hit->second->type_id);
        const bool still_at_same_name =
            (up_it == st.upserted_types.end()) ||
            (up_it->second->schema_name == tptr->schema_name &&
             up_it->second->type_name == tptr->type_name);
        if (still_at_same_name) {
          return Status::Error(
              SqlState::DUPLICATE_OBJECT,
              "type \"" + tptr->type_name + "\" already exists");
        }
      }
    }

    auto type_json = catalog_detail::SerializeCompositeTypeJson(*tptr);
    if (!type_json.ok()) {
      return type_json.status();
    }
    plan.meta_puts.emplace_back(catalog_detail::TypeMetaKey(typid),
                                std::move(type_json).value());
    if (is_created) {
      has_surviving_created_type = true;
    }
  }

  // 5. Record minimum monotonic sequence watermarks to enforce inside
  //    `ExecuteBarrierDdlCommit` so concurrent out-of-order commits never
  //    regress persisted `seq:next_*_id` counters on disk.
  if (has_surviving_created_table) {
    plan.min_next_table_id = ov.min_next_table_id;
  }
  if (!plan.created_index_keys.empty()) {
    plan.min_next_index_id = ov.min_next_index_id;
  }
  if (has_surviving_created_seq) {
    plan.min_next_seq_id = ov.min_next_seq_id;
  }
  if (has_surviving_created_schema) {
    plan.min_next_schema_id = ov.min_next_schema_id;
  }
  if (has_surviving_created_view) {
    plan.min_next_view_id = ov.min_next_view_id;
  }
  if (has_surviving_created_type) {
    plan.min_next_type_id = ov.min_next_type_id;
  }
  if (ov.min_next_stat_id > 0) {
    plan.min_next_stat_id = ov.min_next_stat_id;
  }

  plan.has_ddl_changes = !plan.deferred_drop_ranges.empty() ||
                         !plan.meta_puts.empty() || !plan.meta_deletes.empty() ||
                         !plan.tables_to_stamp.empty();

  // Transfer barrier ownership to `ov_ptr` under `seq_mu_` strictly before
  // returning `plan`; `TxnManager::Commit()` guarantees either
  // `ApplyTxnOverlayCommit()` or `ReleasePreparedOverlayBarriers()` drains
  // them on every exit path.
  if (!frozen_rowid_slots.empty() || !frozen_seq_slots.empty()) {
    std::lock_guard<std::mutex> seq_lock(seq_mu_);
    ov_ptr->frozen_rowid_slots.insert(
        ov_ptr->frozen_rowid_slots.end(),
        std::make_move_iterator(frozen_rowid_slots.begin()),
        std::make_move_iterator(frozen_rowid_slots.end()));
    ov_ptr->frozen_seq_slots.insert(
        ov_ptr->frozen_seq_slots.end(),
        std::make_move_iterator(frozen_seq_slots.begin()),
        std::make_move_iterator(frozen_seq_slots.end()));
  }
  barriers_transferred = true;
  return plan;
}

void Catalog::ReleasePreparedOverlayBarriers(uint64_t txn_id) noexcept {
  std::vector<std::shared_ptr<RowIdSequenceSlot>> rowid_slots;
  std::vector<std::shared_ptr<SequenceRuntimeSlot>> seq_slots;
  {
    std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
    if (TxnCatalogOverlay* ov = FindMutableOverlayLocked(txn_id);
        ov != nullptr) {
      std::lock_guard<std::mutex> seq_lock(seq_mu_);
      rowid_slots.swap(ov->frozen_rowid_slots);
      seq_slots.swap(ov->frozen_seq_slots);
    }
  }

  for (const auto& slot : rowid_slots) {
    {
      std::lock_guard<std::mutex> slot_lock(slot->mu);
      if (slot->pending_ddl_barriers > 0) {
        --slot->pending_ddl_barriers;
      }
    }
    slot->ddl_cv.notify_all();
  }
  for (const auto& slot : seq_slots) {
    {
      std::lock_guard<std::mutex> slot_lock(slot->mu);
      if (slot->pending_ddl_barriers > 0) {
        --slot->pending_ddl_barriers;
      }
    }
    slot->ddl_cv.notify_all();
  }
}

void Catalog::ApplyTxnOverlayCommit(
    uint64_t txn_id, uint64_t commit_ts,
    std::optional<DeferredDropEntry> committed_drop) {
  bool has_deferred_drop = false;
  std::vector<uint32_t> dropped_for_mutations;
  std::vector<uint32_t> cleared_for_mutations;
  std::vector<std::shared_ptr<RowIdSequenceSlot>> frozen_rowid_to_release;
  std::vector<std::shared_ptr<SequenceRuntimeSlot>> frozen_seq_to_release;
  {
    std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);
    const auto ov_it = txn_overlays_.find(txn_id);
    if (ov_it == txn_overlays_.end()) {
      return;
    }

    std::unique_ptr<TxnCatalogOverlay> ov = std::move(ov_it->second);
    txn_overlays_.erase(ov_it);
    const auto& st = ov->state;
    dropped_for_mutations.assign(st.deleted_table_ids.begin(),
                                 st.deleted_table_ids.end());
    for (uint32_t tid : st.cleared_stats_table_ids) {
      if (!st.deleted_table_ids.contains(tid) &&
          !st.rewritten_table_ids.contains(tid)) {
        cleared_for_mutations.push_back(tid);
      }
    }

    // 1. Remove dropped pre-existing tables first (clearing old names,
    //    attached index names, stats, and `_rowid` sequence state before
    //    inserting any same-name recreated objects).
    for (uint32_t tid : st.deleted_table_ids) {
      if (const auto git = tables_by_id_.find(tid);
          git != tables_by_id_.end()) {
        for (const IndexCatalogEntry& idx : git->second->indexes) {
          const auto idx_it = indexes_by_name_.find(
              SchemaObjectView{idx.schema_name, idx.index_name});
          if (idx_it != indexes_by_name_.end() &&
              idx_it->second.table_id == tid &&
              idx_it->second.index_id == idx.index_id) {
            indexes_by_name_.erase(idx_it);
          }
        }
        for (const ExtendedStatDef& ext : git->second->extended_stats) {
          const auto ext_it = ext_stats_by_name_.find(
              SchemaObjectView{ext.schema_name, ext.stat_name});
          if (ext_it != ext_stats_by_name_.end() &&
              ext_it->second.table_id == tid &&
              ext_it->second.stat_id == ext.stat_id) {
            ext_stats_by_name_.erase(ext_it);
          }
        }
        const auto tbl_it = tables_by_name_.find(SchemaObjectView{
            git->second->schema_name, git->second->table_name});
        if (tbl_it != tables_by_name_.end() &&
            tbl_it->second->table_id == tid) {
          tables_by_name_.erase(tbl_it);
        }
        UnindexTableForeignKeysLocked(*git->second);
        tables_by_id_.erase(git);
      }
      stats_by_table_id_.erase(tid);
      versioned_stats_by_table_id_.erase(tid);
      {
        std::shared_ptr<RowIdSequenceSlot> dropped_slot;
        {
          std::lock_guard<std::mutex> seq_lock(seq_mu_);
          if (const auto rit = rowid_seqs_.find(tid);
              rit != rowid_seqs_.end()) {
            dropped_slot = rit->second;
            rowid_seqs_.erase(rit);
          }
        }
        if (dropped_slot) {
          std::lock_guard<std::mutex> slot_lock(dropped_slot->mu);
          dropped_slot->dropped = true;
        }
      }
    }

    // 1b. Remove dropped pre-existing sequences before promoting recreated
    //     same-name sequences.
    for (uint32_t sid : st.deleted_seq_ids) {
      if (const auto sit = sequences_by_id_.find(sid);
          sit != sequences_by_id_.end()) {
        const auto name_it = sequences_by_name_.find(
            SchemaObjectView{sit->second.schema_name, sit->second.seq_name});
        if (name_it != sequences_by_name_.end() && name_it->second == sid) {
          sequences_by_name_.erase(name_it);
        }
        sequences_by_id_.erase(sit);
      }
      {
        std::shared_ptr<SequenceRuntimeSlot> dropped_slot;
        {
          std::lock_guard<std::mutex> seq_lock(seq_mu_);
          if (const auto sit = seq_runtime_.find(sid);
              sit != seq_runtime_.end()) {
            dropped_slot = sit->second;
            seq_runtime_.erase(sit);
          }
        }
        if (dropped_slot) {
          std::lock_guard<std::mutex> slot_lock(dropped_slot->mu);
          dropped_slot->dropped = true;
        }
      }
    }

    // 1c. Remove dropped pre-existing views and schemas before promoting
    //     recreated same-name entries.
    for (uint32_t vid : st.deleted_view_ids) {
      if (const auto vit = views_by_id_.find(vid); vit != views_by_id_.end()) {
        const auto name_it = views_by_name_.find(SchemaObjectView{
            vit->second->schema_name, vit->second->view_name});
        if (name_it != views_by_name_.end() &&
            name_it->second->view_id == vid) {
          views_by_name_.erase(name_it);
        }
        views_by_id_.erase(vit);
      }
    }

    for (uint32_t sch_id : st.deleted_schema_ids) {
      if (const auto sit = schemas_by_id_.find(sch_id);
          sit != schemas_by_id_.end()) {
        const auto name_it = schemas_by_name_.find(sit->second.schema_name);
        if (name_it != schemas_by_name_.end() && name_it->second == sch_id) {
          schemas_by_name_.erase(name_it);
        }
        schemas_by_id_.erase(sit);
      }
    }

    for (uint32_t typid : st.deleted_type_ids) {
      if (const auto tit = types_by_id_.find(typid);
          tit != types_by_id_.end()) {
        const auto name_it = types_by_name_.find(SchemaObjectView{
            tit->second->schema_name, tit->second->type_name});
        if (name_it != types_by_name_.end() &&
            name_it->second->type_id == typid) {
          types_by_name_.erase(name_it);
        }
        types_by_id_.erase(tit);
      }
    }

    // 2. Remove dropped pre-existing index names on surviving tables before
    //    applying recreated same-name indexes.
    for (uint64_t idx_key : st.dropped_index_keys) {
      const uint32_t tid = static_cast<uint32_t>(idx_key >> 32);
      const uint32_t iid = static_cast<uint32_t>(idx_key & 0xFFFFFFFFu);
      const auto git = tables_by_id_.find(tid);
      if (git == tables_by_id_.end()) {
        continue;
      }
      for (const IndexCatalogEntry& idx : git->second->indexes) {
        if (idx.index_id == iid) {
          const auto idx_it = indexes_by_name_.find(
              SchemaObjectView{idx.schema_name, idx.index_name});
          if (idx_it != indexes_by_name_.end() &&
              idx_it->second.table_id == tid &&
              idx_it->second.index_id == iid) {
            indexes_by_name_.erase(idx_it);
          }
          break;
        }
      }
    }

    // 2b. Remove old `*_by_name_` entries for renamed surviving tables,
    //     indexes, sequences, views, and schemas BEFORE promoting any new names
    //     (so swap renames and schema renames never overwrite each other).
    for (const auto& [tid, entry_ptr] : st.upserted_tables) {
      if (st.deleted_table_ids.contains(tid)) {
        continue;
      }
      if (const auto git = tables_by_id_.find(tid);
          git != tables_by_id_.end()) {
        if (git->second->schema_name != entry_ptr->schema_name ||
            git->second->table_name != entry_ptr->table_name) {
          const auto old_name_it = tables_by_name_.find(SchemaObjectView{
              git->second->schema_name, git->second->table_name});
          if (old_name_it != tables_by_name_.end() &&
              old_name_it->second->table_id == tid) {
            tables_by_name_.erase(old_name_it);
          }
        }
        if (git->second->schema_name != entry_ptr->schema_name) {
          for (const IndexCatalogEntry& old_idx : git->second->indexes) {
            const auto old_idx_it = indexes_by_name_.find(
                SchemaObjectView{old_idx.schema_name, old_idx.index_name});
            if (old_idx_it != indexes_by_name_.end() &&
                old_idx_it->second.table_id == tid &&
                old_idx_it->second.index_id == old_idx.index_id) {
              indexes_by_name_.erase(old_idx_it);
            }
          }
        }
        for (const ExtendedStatDef& old_ext : git->second->extended_stats) {
          const auto old_ext_it = ext_stats_by_name_.find(
              SchemaObjectView{old_ext.schema_name, old_ext.stat_name});
          if (old_ext_it != ext_stats_by_name_.end() &&
              old_ext_it->second.table_id == tid &&
              old_ext_it->second.stat_id == old_ext.stat_id) {
            ext_stats_by_name_.erase(old_ext_it);
          }
        }
      }
    }

    for (const auto& [sid, seq_entry] : st.upserted_sequences) {
      if (st.deleted_seq_ids.contains(sid)) {
        continue;
      }
      if (const auto prev_it = sequences_by_id_.find(sid);
          prev_it != sequences_by_id_.end() &&
          (prev_it->second.schema_name != seq_entry.schema_name ||
           prev_it->second.seq_name != seq_entry.seq_name)) {
        const auto old_name_it = sequences_by_name_.find(SchemaObjectView{
            prev_it->second.schema_name, prev_it->second.seq_name});
        if (old_name_it != sequences_by_name_.end() &&
            old_name_it->second == sid) {
          sequences_by_name_.erase(old_name_it);
        }
      }
    }

    for (const auto& [vid, vptr] : st.upserted_views) {
      if (st.deleted_view_ids.contains(vid)) {
        continue;
      }
      if (const auto prev_it = views_by_id_.find(vid);
          prev_it != views_by_id_.end() &&
          (prev_it->second->schema_name != vptr->schema_name ||
           prev_it->second->view_name != vptr->view_name)) {
        const auto old_name_it = views_by_name_.find(SchemaObjectView{
            prev_it->second->schema_name, prev_it->second->view_name});
        if (old_name_it != views_by_name_.end() &&
            old_name_it->second->view_id == vid) {
          views_by_name_.erase(old_name_it);
        }
      }
    }

    for (const auto& [sch_id, sch_entry] : st.upserted_schemas) {
      if (st.deleted_schema_ids.contains(sch_id)) {
        continue;
      }
      if (const auto prev_it = schemas_by_id_.find(sch_id);
          prev_it != schemas_by_id_.end() &&
          prev_it->second.schema_name != sch_entry.schema_name) {
        const auto old_name_it =
            schemas_by_name_.find(prev_it->second.schema_name);
        if (old_name_it != schemas_by_name_.end() &&
            old_name_it->second == sch_id) {
          schemas_by_name_.erase(old_name_it);
        }
      }
    }

    for (const auto& [typid, tptr] : st.upserted_types) {
      if (st.deleted_type_ids.contains(typid)) {
        continue;
      }
      if (const auto prev_it = types_by_id_.find(typid);
          prev_it != types_by_id_.end() &&
          (prev_it->second->schema_name != tptr->schema_name ||
           prev_it->second->type_name != tptr->type_name)) {
        const auto old_name_it = types_by_name_.find(SchemaObjectView{
            prev_it->second->schema_name, prev_it->second->type_name});
        if (old_name_it != types_by_name_.end() &&
            old_name_it->second->type_id == typid) {
          types_by_name_.erase(old_name_it);
        }
      }
    }

    // 2c. Invalidate in-memory optimizer stats cleared by `TRUNCATE` or
    //     row-rewriting `ALTER TABLE` and advance per-table stats versions.
    for (uint32_t tid : st.deleted_table_ids) {
      stats_versions_.erase(tid);
    }
    for (uint32_t tid : st.cleared_stats_table_ids) {
      stats_by_table_id_.erase(tid);
      versioned_stats_by_table_id_.erase(tid);
      if (!st.deleted_table_ids.contains(tid)) {
        stats_versions_[tid] = next_stats_version_++;
      }
    }

    // 3. Promote all surviving upserted tables (stamping `created_commit_ts =
    //    commit_ts` on newly created indexes and `min_compatible_read_ts =
    //    commit_ts` on row-rewritten tables), their index-name entries, and
    //    staged `_rowid` high-water marks into global maps.
    for (const auto& [tid, entry_ptr] : st.upserted_tables) {
      if (st.deleted_table_ids.contains(tid)) {
        continue;
      }

      std::shared_ptr<const TableCatalogEntry> promoted = entry_ptr;
      if (commit_ts != 0) {
        bool has_created_idx = false;
        if (!st.created_index_keys.empty()) {
          for (const IndexCatalogEntry& idx : entry_ptr->indexes) {
            if (st.created_index_keys.contains(
                    EncodeIndexKeyId(tid, idx.index_id))) {
              has_created_idx = true;
              break;
            }
          }
        }
        const bool has_created_checks =
            st.created_check_names.find(tid) != st.created_check_names.end() &&
            !st.created_check_names.at(tid).empty();
        const bool has_created_fks =
            st.created_fk_ids.find(tid) != st.created_fk_ids.end() &&
            !st.created_fk_ids.at(tid).empty();
        const bool has_set_not_null =
            st.set_not_null_col_ids.find(tid) !=
                st.set_not_null_col_ids.end() &&
            !st.set_not_null_col_ids.at(tid).empty();
        const bool is_rewritten = st.rewritten_table_ids.contains(tid);
        if (has_created_idx || has_created_checks || has_created_fks ||
            has_set_not_null || is_rewritten) {
          TableCatalogEntry stamped = *entry_ptr;
          if (has_created_idx) {
            for (IndexCatalogEntry& idx : stamped.indexes) {
              if (st.created_index_keys.contains(
                      EncodeIndexKeyId(tid, idx.index_id))) {
                idx.created_commit_ts = commit_ts;
              }
            }
          }
          if (has_created_checks) {
            const auto& chk_names = st.created_check_names.at(tid);
            for (CheckConstraintDef& chk : stamped.check_constraints) {
              if (chk_names.contains(chk.name)) {
                chk.created_commit_ts = commit_ts;
              }
            }
          }
          if (has_created_fks) {
            const auto& fk_ids = st.created_fk_ids.at(tid);
            for (ForeignKeyConstraintDef& fk : stamped.foreign_keys) {
              if (fk_ids.contains(fk.fk_id)) {
                fk.created_commit_ts = commit_ts;
              }
            }
          }
          if (has_set_not_null) {
            const auto& nn_cols = st.set_not_null_col_ids.at(tid);
            for (ColumnDef& col : stamped.columns) {
              if (!col.nullable && nn_cols.contains(col.col_id)) {
                col.not_null_commit_ts = commit_ts;
              }
            }
          }
          if (is_rewritten) {
            stamped.min_compatible_read_ts = commit_ts;
          }
          promoted =
              std::make_shared<const TableCatalogEntry>(std::move(stamped));
        }
      }

      // Unindex any previous committed table entry FIRST, then publish and
      // index the post-stamp `promoted` entry (which carries stamped
      // `fk.created_commit_ts = commit_ts`).
      if (const auto old_tbl_it = tables_by_id_.find(tid);
          old_tbl_it != tables_by_id_.end() && old_tbl_it->second != nullptr) {
        UnindexTableForeignKeysLocked(*old_tbl_it->second);
      }

      tables_by_id_[tid] = promoted;
      tables_by_name_[SchemaObjectKey{promoted->schema_name,
                                      promoted->table_name}] = promoted;
      IndexTableForeignKeysLocked(*promoted);
      for (const IndexCatalogEntry& idx : promoted->indexes) {
        indexes_by_name_[SchemaObjectKey{idx.schema_name, idx.index_name}] =
            IndexLocation{tid, idx.index_id};
      }

      std::unordered_set<uint32_t> surviving_stat_ids;
      surviving_stat_ids.reserve(promoted->extended_stats.size());
      for (const ExtendedStatDef& ext : promoted->extended_stats) {
        ext_stats_by_name_[SchemaObjectKey{ext.schema_name, ext.stat_name}] =
            ExtStatLocation{tid, ext.stat_id};
        surviving_stat_ids.insert(ext.stat_id);
      }

      // Pure in-memory pruning of orphaned `ExtendedStatData` on commit
      // (zero disk I/O inside `ApplyTxnOverlayCommit`; persisted orphans are
      // lazily dropped by `ValidateAndNormalizeTableStats` on restart/ANALYZE).
      if (const auto stat_it = stats_by_table_id_.find(tid);
          stat_it != stats_by_table_id_.end()) {
        auto& ext_vec = stat_it->second.extended_stats;
        const size_t before_cnt = ext_vec.size();
        std::erase_if(ext_vec, [&](const ExtendedStatData& d) {
          return !surviving_stat_ids.contains(d.stat_id);
        });
        if (ext_vec.size() != before_cnt) {
          versioned_stats_by_table_id_[tid] = stat_it->second;
          stats_versions_[tid] = next_stats_version_++;
        }
      }

      if (st.created_table_ids.contains(tid)) {
        std::lock_guard<std::mutex> seq_lock(seq_mu_);
        if (const auto seq_it = ov->staged_rowid_next.find(tid);
            seq_it != ov->staged_rowid_next.end() && seq_it->second > 1) {
          const int64_t hwm = ComputeStagedRowIdHwm(seq_it->second);
          rowid_seqs_[tid] =
              std::make_shared<RowIdSequenceSlot>(seq_it->second, hwm);
        }
      }
    }

    // 3b. Promote surviving created/altered sequences and their staged runtime
    //     states into global maps (synchronizing per-sequence `slot->def` and
    //     `slot->rt` under `slot->mu` so lock-free-catalog `NextVal`/`SetVal`
    //     immediately sees updated bounds/increment/cycle).
    if (!st.upserted_sequences.empty()) {
      for (const auto& [sid, seq_entry] : st.upserted_sequences) {
        if (st.deleted_seq_ids.contains(sid)) {
          continue;
        }
        const auto prev_it = sequences_by_id_.find(sid);
        const bool had_prev = (prev_it != sequences_by_id_.end());
        const bool dir_flipped =
            had_prev &&
            ((prev_it->second.increment > 0) != (seq_entry.increment > 0));
        sequences_by_id_[sid] = seq_entry;
        sequences_by_name_[SchemaObjectKey{seq_entry.schema_name,
                                           seq_entry.seq_name}] = sid;

        std::shared_ptr<SequenceRuntimeSlot> slot;
        bool had_staged_rt = false;
        SequenceRuntimeState staged_rt{};
        {
          std::lock_guard<std::mutex> seq_lock(seq_mu_);
          if (const auto rt_it = st.staged_seq_runtime.find(sid);
              rt_it != st.staged_seq_runtime.end()) {
            had_staged_rt = true;
            staged_rt = rt_it->second;
          }
          auto& slot_ptr = seq_runtime_[sid];
          if (!slot_ptr) {
            const SequenceRuntimeState init_rt =
                had_staged_rt
                    ? staged_rt
                    : SequenceRuntimeState{seq_entry.start_value,
                                           /*is_called=*/false,
                                           seq_entry.start_value,
                                           /*persisted_is_called=*/false};
            slot_ptr =
                std::make_shared<SequenceRuntimeSlot>(seq_entry, init_rt);
            continue;
          }
          slot = slot_ptr;
        }

        std::lock_guard<std::mutex> slot_lock(slot->mu);
        slot->def = seq_entry;
        if (had_staged_rt) {
          slot->rt = staged_rt;
        } else if (dir_flipped ||
                   slot->rt.persisted_hwm < seq_entry.min_value ||
                   slot->rt.persisted_hwm > seq_entry.max_value) {
          // `PrepareTxnOverlayCommit()` froze this slot via
          // `pending_ddl_barriers` and persisted `(cur_val, is_called)`
          // atomically in the barrier commit `WriteBatch`; mirror that HWM
          // strictly in memory with zero disk I/O inside `cache_mu_`.
          slot->rt.persisted_hwm = slot->rt.cur_val;
          slot->rt.persisted_is_called = slot->rt.is_called;
        }
      }
    }

    // 3c. Promote surviving created/renamed schemas and created/replaced/
    //     renamed views into global maps.
    if (!st.deleted_schema_ids.empty() || !st.upserted_schemas.empty()) {
      schemas_initialized_on_disk_ = true;
    }
    for (const auto& [sch_id, sch_entry] : st.upserted_schemas) {
      if (st.deleted_schema_ids.contains(sch_id)) {
        continue;
      }
      schemas_by_id_[sch_id] = sch_entry;
      schemas_by_name_[sch_entry.schema_name] = sch_id;
    }
    for (const auto& [vid, vptr] : st.upserted_views) {
      if (st.deleted_view_ids.contains(vid)) {
        continue;
      }
      views_by_id_[vid] = vptr;
      views_by_name_[SchemaObjectKey{vptr->schema_name, vptr->view_name}] =
          vptr;
    }
    for (const auto& [typid, tptr] : st.upserted_types) {
      if (st.deleted_type_ids.contains(typid)) {
        continue;
      }
      types_by_id_[typid] = tptr;
      types_by_name_[SchemaObjectKey{tptr->schema_name, tptr->type_name}] =
          tptr;
    }

    // 4. Register any committed deferred physical drop entry so `VACUUM` /
    //    background GC reclaims its ranges once `safe_gc_ts >= drop_ts`.
    if (committed_drop.has_value()) {
      pending_drops_.emplace(committed_drop->drop_id,
                             std::move(*committed_drop));
      has_deferred_drop = true;
    }

    next_table_id_ = std::max(next_table_id_, ov->min_next_table_id);
    next_index_id_ = std::max(next_index_id_, ov->min_next_index_id);
    next_seq_id_ = std::max(next_seq_id_, ov->min_next_seq_id);
    next_schema_id_ = std::max(next_schema_id_, ov->min_next_schema_id);
    next_view_id_ = std::max(next_view_id_, ov->min_next_view_id);
    next_type_id_ = std::max(next_type_id_, ov->min_next_type_id);
    next_stat_id_ = std::max(next_stat_id_, ov->min_next_stat_id);

    // Advance `ddl_epoch_` strictly when this committed overlay altered any
    // schema, table, index, view, type, or sequence catalog metadata.
    const bool any_ddl_mutation =
        !st.upserted_tables.empty() || !st.deleted_table_ids.empty() ||
        !st.created_index_keys.empty() || !st.dropped_index_keys.empty() ||
        !st.upserted_sequences.empty() || !st.deleted_seq_ids.empty() ||
        !st.upserted_schemas.empty() || !st.deleted_schema_ids.empty() ||
        !st.upserted_views.empty() || !st.deleted_view_ids.empty() ||
        !st.upserted_types.empty() || !st.deleted_type_ids.empty();
    if (any_ddl_mutation) {
      ddl_epoch_.fetch_add(1, std::memory_order_release);
    }

    // Detach frozen slots under `seq_mu_` so we wake waiters strictly AFTER
    // releasing `cache_mu_` (preventing woken threads from immediately piling
    // onto our exclusive `cache_mu_`).
    {
      std::lock_guard<std::mutex> seq_lock(seq_mu_);
      frozen_rowid_to_release.swap(ov->frozen_rowid_slots);
      frozen_seq_to_release.swap(ov->frozen_seq_slots);
    }
  }

  for (const auto& slot : frozen_rowid_to_release) {
    {
      std::lock_guard<std::mutex> slot_lock(slot->mu);
      if (slot->pending_ddl_barriers > 0) {
        --slot->pending_ddl_barriers;
      }
    }
    slot->ddl_cv.notify_all();
  }
  for (const auto& slot : frozen_seq_to_release) {
    {
      std::lock_guard<std::mutex> slot_lock(slot->mu);
      if (slot->pending_ddl_barriers > 0) {
        --slot->pending_ddl_barriers;
      }
    }
    slot->ddl_cv.notify_all();
  }

  // Update per-table `AUTO-ANALYZE` mutation counters strictly AFTER releasing
  // `cache_mu_` so `mutation_mu_` remains an independent leaf mutex.
  for (uint32_t tid : dropped_for_mutations) {
    EraseTableMutations(tid);
  }
  for (uint32_t tid : cleared_for_mutations) {
    ResetTableMutations(tid);
  }

  // Deferred drops wake background GC via `HasReclaimableDeferredDrops(safe_gc_ts)`
  // once `safe_gc_ts >= drop_ts`, avoiding wasted compactions while pinned.
  (void)has_deferred_drop;
}

void Catalog::AbortTxnOverlay(uint64_t txn_id) {
  std::vector<std::shared_ptr<RowIdSequenceSlot>> frozen_rowid_to_release;
  std::vector<std::shared_ptr<SequenceRuntimeSlot>> frozen_seq_to_release;
  {
    std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);
    if (const auto ov_it = txn_overlays_.find(txn_id);
        ov_it != txn_overlays_.end()) {
      {
        std::lock_guard<std::mutex> seq_lock(seq_mu_);
        frozen_rowid_to_release.swap(ov_it->second->frozen_rowid_slots);
        frozen_seq_to_release.swap(ov_it->second->frozen_seq_slots);
      }
      // Erasing `txn_id`'s overlay discards staged metadata while keeping
      // global `next_table_id_` / `next_index_id_` monotonic so aborted IDs
      // never reuse in-process (and writes zero `cf_meta` bytes).
      txn_overlays_.erase(ov_it);
    }
  }

  for (const auto& slot : frozen_rowid_to_release) {
    {
      std::lock_guard<std::mutex> slot_lock(slot->mu);
      if (slot->pending_ddl_barriers > 0) {
        --slot->pending_ddl_barriers;
      }
    }
    slot->ddl_cv.notify_all();
  }
  for (const auto& slot : frozen_seq_to_release) {
    {
      std::lock_guard<std::mutex> slot_lock(slot->mu);
      if (slot->pending_ddl_barriers > 0) {
        --slot->pending_ddl_barriers;
      }
    }
    slot->ddl_cv.notify_all();
  }
}

// =============================================================================
// Transactional Alter / Cascade Overlay Primitives
// =============================================================================

Result<uint32_t> Catalog::AllocateIndexIdInTxn(uint64_t txn_id,
                                               size_t savepoint_depth) {
  std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);
  if (next_index_id_ == std::numeric_limits<uint32_t>::max()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::AllocateIndexIdInTxn exhausted uint32_t index IDs");
  }

  auto ov_res = EnsureTxnOverlayLocked(txn_id, savepoint_depth);
  if (!ov_res.ok()) {
    return ov_res.status();
  }
  TxnCatalogOverlay* ov = ov_res.value();

  const uint32_t assigned_id = next_index_id_;
  ++next_index_id_;
  ov->min_next_index_id = std::max(ov->min_next_index_id, next_index_id_);
  return assigned_id;
}

Status Catalog::StageTableMutationInTxn(
    uint64_t txn_id, size_t savepoint_depth,
    std::shared_ptr<const TableCatalogEntry> updated,
    const TableOverlayMutationFlags& flags) {
  if (updated == nullptr || updated->table_id == 0) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::StageTableMutationInTxn called with invalid table entry");
  }

  // Validate JSON serialization eagerly before mutating overlay maps so
  // malformed entries never leave partial overlay state.
  if (auto json_res = catalog_detail::SerializeTableJson(*updated);
      !json_res.ok()) {
    return json_res.status();
  }

  std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);
  auto ov_res = EnsureTxnOverlayLocked(txn_id, savepoint_depth);
  if (!ov_res.ok()) {
    return ov_res.status();
  }
  TxnCatalogOverlay* ov = ov_res.value();
  auto& st = ov->state;

  const uint32_t tid = updated->table_id;
  const std::shared_ptr<const TableCatalogEntry> cur =
      ResolveTableByIdLocked(tid, ov);
  if (cur == nullptr) {
    return Status::Error(SqlState::UNDEFINED_TABLE,
                         "relation \"" + updated->table_name +
                             "\" does not exist");
  }

  // 1. Validate & stage table rename if `(schema_name, table_name)` changed.
  const bool renamed = (cur->schema_name != updated->schema_name ||
                        cur->table_name != updated->table_name);
  if (renamed) {
    if (RelationNameExistsLocked(updated->schema_name, updated->table_name,
                                 ov)) {
      return Status::Error(
          SqlState::DUPLICATE_TABLE,
          "relation \"" + updated->table_name + "\" already exists");
    }
  }

  // 2. Validate any newly added or changed PK constraint/index name against
  //    the schema relation namespace (excluding the table's own prior PK name).
  const std::string cur_pk_name = cur->EffectivePkName();
  const std::string new_pk_name = updated->EffectivePkName();
  if (!new_pk_name.empty() && new_pk_name != cur_pk_name) {
    if (new_pk_name == updated->table_name ||
        RelationNameExistsLocked(updated->schema_name, new_pk_name, ov)) {
      return Status::Error(SqlState::DUPLICATE_TABLE,
                           "relation \"" + new_pk_name + "\" already exists");
    }
  }

  // 2b. Validate any newly added or renamed index names on `updated->indexes`
  //     against the schema relation namespace (excluding index names already
  //     owned by `cur` so index rebuilds keeping the same name pass cleanly).
  std::unordered_set<std::string> existing_self_index_names;
  for (const IndexCatalogEntry& old_idx : cur->indexes) {
    existing_self_index_names.insert(old_idx.schema_name + "\x1f" +
                                     old_idx.index_name);
  }
  std::unordered_set<std::string> seen_new_index_names;
  for (const IndexCatalogEntry& idx : updated->indexes) {
    const std::string key = idx.schema_name + "\x1f" + idx.index_name;
    if (!seen_new_index_names.insert(key).second) {
      return Status::Error(SqlState::DUPLICATE_TABLE,
                           "relation \"" + idx.index_name +
                               "\" already exists");
    }
    if (existing_self_index_names.contains(key)) {
      continue;
    }
    if (idx.index_name == updated->table_name ||
        (!new_pk_name.empty() && idx.index_name == new_pk_name) ||
        RelationNameExistsLocked(idx.schema_name, idx.index_name, ov)) {
      return Status::Error(SqlState::DUPLICATE_TABLE,
                           "relation \"" + idx.index_name +
                               "\" already exists");
    }
  }

  // 3. Apply table-name overrides for rename.
  if (renamed) {
    st.name_overrides[SchemaObjectKey{cur->schema_name, cur->table_name}] =
        std::nullopt;
    st.name_overrides[SchemaObjectKey{updated->schema_name,
                                      updated->table_name}] = tid;
  }

  // 4. Clear index-name overrides and record `dropped_index_keys` for removed
  //    or replaced indexes first so same-name replacements (e.g., index rebuild
  //    with fresh `index_id` during `ALTER COLUMN TYPE`) cleanly re-bind below.
  for (uint32_t old_iid : flags.replaced_or_dropped_index_ids) {
    for (const IndexCatalogEntry& old_idx : cur->indexes) {
      if (old_idx.index_id == old_iid) {
        st.index_name_overrides[SchemaObjectKey{old_idx.schema_name,
                                                old_idx.index_name}] =
            std::nullopt;
        break;
      }
    }
    const uint64_t old_key = EncodeIndexKeyId(tid, old_iid);
    st.created_index_keys.erase(old_key);
    st.dropped_index_keys.insert(old_key);
  }

  // 5. Register newly allocated index IDs and bind every surviving index name.
  for (uint32_t new_iid : flags.newly_created_index_ids) {
    const uint64_t new_key = EncodeIndexKeyId(tid, new_iid);
    st.created_index_keys.insert(new_key);
    ov->all_ever_created_index_keys.insert(new_key);
  }
  for (const IndexCatalogEntry& idx : updated->indexes) {
    st.index_name_overrides[SchemaObjectKey{idx.schema_name, idx.index_name}] =
        IndexLocation{tid, idx.index_id};
  }

  // 5b. Keep extended statistics name overrides synchronized across table
  //     mutations (e.g., `ALTER TABLE DROP COLUMN` auto-dropping dependent
  //     extended statistics or `DROP SCHEMA CASCADE` stripping cross-schema
  //     extended statistics).
  for (const ExtendedStatDef& old_ext : cur->extended_stats) {
    st.ext_stat_name_overrides[SchemaObjectKey{old_ext.schema_name,
                                               old_ext.stat_name}] =
        std::nullopt;
  }
  for (const ExtendedStatDef& ext : updated->extended_stats) {
    st.ext_stat_name_overrides[SchemaObjectKey{ext.schema_name,
                                               ext.stat_name}] =
        ExtStatLocation{tid, ext.stat_id};
  }

  if (flags.row_layout_rewritten) {
    st.rewritten_table_ids.insert(tid);
  }
  if (flags.clear_stats) {
    st.cleared_stats_table_ids.insert(tid);
  }

  for (const std::string& chk_name : flags.newly_added_check_names) {
    st.created_check_names[tid].insert(chk_name);
  }
  for (uint32_t fk_id : flags.newly_added_fk_ids) {
    st.created_fk_ids[tid].insert(fk_id);
  }
  for (uint32_t col_id : flags.newly_set_not_null_col_ids) {
    st.set_not_null_col_ids[tid].insert(col_id);
  }
  if (const auto nn_it = st.set_not_null_col_ids.find(tid);
      nn_it != st.set_not_null_col_ids.end()) {
    for (uint32_t col_id : flags.dropped_not_null_col_ids) {
      nn_it->second.erase(col_id);
    }
  }

  st.upserted_tables[tid] = std::move(updated);
  return Status::Ok();
}

Status Catalog::DropOwnedSequenceInTxn(uint32_t seq_id, uint64_t txn_id,
                                       size_t savepoint_depth) {
  std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);
  auto ov_res = EnsureTxnOverlayLocked(txn_id, savepoint_depth);
  if (!ov_res.ok()) {
    return ov_res.status();
  }
  TxnCatalogOverlay* ov = ov_res.value();
  auto& st = ov->state;

  const auto seq_opt = ResolveSequenceByIdLocked(seq_id, ov);
  if (!seq_opt.has_value()) {
    return Status::Ok();
  }

  st.deleted_seq_ids.insert(seq_id);
  st.upserted_sequences.erase(seq_id);
  st.created_seq_ids.erase(seq_id);
  st.staged_seq_runtime.erase(seq_id);
  st.seq_name_overrides[SchemaObjectKey{seq_opt->schema_name,
                                        seq_opt->seq_name}] = std::nullopt;
  return Status::Ok();
}

Status Catalog::ClearTableStatsInTxn(uint32_t table_id, uint64_t txn_id,
                                     size_t savepoint_depth) {
  std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);
  auto ov_res = EnsureTxnOverlayLocked(txn_id, savepoint_depth);
  if (!ov_res.ok()) {
    return ov_res.status();
  }
  ov_res.value()->state.cleared_stats_table_ids.insert(table_id);
  return Status::Ok();
}

Result<bool> Catalog::HasPostSnapshotCommittedWrites(
    uint32_t table_id, const Transaction& txn) const {
  if (engine_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::HasPostSnapshotCommittedWrites called with null RocksEngine");
  }

  // `READ COMMITTED` refreshes `read_ts_` at statement start under `EXCLUSIVE`
  // MDL, so there can be no concurrent post-snapshot writes on the locked table.
  if (txn.isolation_level() == IsolationLevel::READ_COMMITTED) {
    return false;
  }

  // Tables created inside `txn` itself have zero committed rows in RocksDB.
  {
    std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
    if (const TxnCatalogOverlay* ov = FindOverlayLocked(txn.txn_id());
        ov != nullptr && ov->state.created_table_ids.contains(table_id)) {
      return false;
    }
  }

  return txn.HasTableWritesAfter(table_id);
}

// =============================================================================
// TxnCommitParticipant Adapter (`TxnManager` <-> `Catalog` Inversion)
// =============================================================================

namespace {

class CatalogCommitPlanAdapter final : public TxnCommitPlan {
 public:
  explicit CatalogCommitPlanAdapter(CatalogCommitPlan plan)
      : plan_(std::move(plan)) {}

  [[nodiscard]] bool HasDdlChanges() const noexcept override {
    return plan_.has_ddl_changes;
  }

  [[nodiscard]] bool NeedsTimestampBump() const noexcept override {
    return !plan_.deferred_drop_ranges.empty() ||
           !plan_.rewritten_table_ids.empty();
  }

  [[nodiscard]] bool IsKeyDropped(
      std::string_view logical_key) const noexcept override {
    const uint32_t tid = SsiManager::DecodeKeyTableId(logical_key);
    if (plan_.dropped_table_ids.contains(tid)) {
      return true;
    }

    if (logical_key.size() >= 9 &&
        static_cast<uint8_t>(logical_key[0]) == KeyCodec::kIndexPrefix) {
      const uint32_t iid =
          (static_cast<uint32_t>(static_cast<uint8_t>(logical_key[5])) << 24) |
          (static_cast<uint32_t>(static_cast<uint8_t>(logical_key[6])) << 16) |
          (static_cast<uint32_t>(static_cast<uint8_t>(logical_key[7])) << 8) |
          static_cast<uint32_t>(static_cast<uint8_t>(logical_key[8]));
      const uint64_t idx_key = (static_cast<uint64_t>(tid) << 32) | iid;
      if (plan_.dropped_index_keys.contains(idx_key)) {
        return true;
      }
    }

    return false;
  }

  [[nodiscard]] const std::unordered_set<uint32_t>& DroppedCommittedTableIds()
      const noexcept override {
    return plan_.dropped_committed_table_ids;
  }

  [[nodiscard]] const std::unordered_set<uint32_t>& RewrittenTableIds()
      const noexcept override {
    return plan_.rewritten_table_ids;
  }

  [[nodiscard]] const std::unordered_set<uint32_t>& ClearedStatsTableIds()
      const noexcept override {
    return plan_.cleared_stats_table_ids;
  }

  CatalogCommitPlan plan_;
  std::optional<DeferredDropEntry> committed_drop_;
};

}  // namespace

bool Catalog::HasActiveOverlay(uint64_t txn_id) const {
  return HasActiveTxnOverlay(txn_id);
}

Result<std::unique_ptr<TxnCommitPlan>> Catalog::PrepareCommit(uint64_t txn_id) {
  auto plan_res = PrepareTxnOverlayCommit(txn_id);
  if (!plan_res.ok()) {
    return plan_res.status();
  }
  return std::unique_ptr<TxnCommitPlan>(
      std::make_unique<CatalogCommitPlanAdapter>(std::move(plan_res).value()));
}

Status Catalog::StageAndWriteBatch(
    TxnCommitPlan* base_plan, uint64_t effective_commit_ts,
    rocksdb::WriteBatch* batch,
    const std::function<Status()>& write_batch_fn) {
  if (base_plan == nullptr || batch == nullptr || !write_batch_fn) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::StageAndWriteBatch called with null arguments");
  }

  auto* adapter = static_cast<CatalogCommitPlanAdapter*>(base_plan);
  const CatalogCommitPlan& plan = adapter->plan_;

  for (const std::string& meta_del_key : plan.meta_deletes) {
    batch->Delete(engine_->cf_meta(), meta_del_key);
  }
  for (const auto& [meta_key, meta_val] : plan.meta_puts) {
    batch->Put(engine_->cf_meta(), meta_key, meta_val);
  }

  for (const std::shared_ptr<const TableCatalogEntry>& tbl_ptr :
       plan.tables_to_stamp) {
    auto stamped_json =
        BuildTableMetaJsonForCommit(*tbl_ptr, plan, effective_commit_ts);
    if (!stamped_json.ok()) {
      return stamped_json.status();
    }
    batch->Put(engine_->cf_meta(),
               std::string(kTableKeyPrefix) + std::to_string(tbl_ptr->table_id),
               stamped_json.value());
  }

  if (!plan.deferred_drop_ranges.empty()) {
    const uint64_t drop_id = AllocateDeferredDropId();
    DeferredDropEntry drop_entry{drop_id, effective_commit_ts,
                                 plan.deferred_drop_ranges};
    auto drop_json = catalog_detail::SerializeDeferredDropJson(drop_entry);
    if (!drop_json.ok()) {
      return drop_json.status();
    }
    batch->Put(engine_->cf_meta(), GcDropMetaKey(drop_id), drop_json.value());
    adapter->committed_drop_ = std::move(drop_entry);
  }

  // Serialize `(ComputeMonotonicNext*IdToPersist + batch->Put + WriteBatch)`
  // under `meta_seq_persist_mu_` so concurrent out-of-order commits or
  // `Catalog::CreateTable` calls never regress persisted sequence high-water
  // marks on disk.
  if (plan.min_next_table_id > 0 || plan.min_next_index_id > 0 ||
      plan.min_next_seq_id > 0 || plan.min_next_schema_id > 0 ||
      plan.min_next_view_id > 0 || plan.min_next_type_id > 0 ||
      plan.min_next_stat_id > 0) {
    auto persist_lock = AcquireMetaSeqPersistLock();
    if (plan.min_next_table_id > 0) {
      const uint32_t next_tid =
          ComputeMonotonicNextTableIdToPersist(plan.min_next_table_id);
      batch->Put(engine_->cf_meta(), kNextTableIdKey, std::to_string(next_tid));
    }
    if (plan.min_next_index_id > 0) {
      const uint32_t next_iid =
          ComputeMonotonicNextIndexIdToPersist(plan.min_next_index_id);
      batch->Put(engine_->cf_meta(), kNextIndexIdKey, std::to_string(next_iid));
    }
    if (plan.min_next_seq_id > 0) {
      const uint32_t next_sid =
          ComputeMonotonicNextSeqIdToPersist(plan.min_next_seq_id);
      batch->Put(engine_->cf_meta(), kNextSeqIdKey, std::to_string(next_sid));
    }
    if (plan.min_next_schema_id > 0) {
      const uint32_t next_sch_id =
          ComputeMonotonicNextSchemaIdToPersist(plan.min_next_schema_id);
      batch->Put(engine_->cf_meta(), kNextSchemaIdKey,
                 std::to_string(next_sch_id));
    }
    if (plan.min_next_view_id > 0) {
      const uint32_t next_vid =
          ComputeMonotonicNextViewIdToPersist(plan.min_next_view_id);
      batch->Put(engine_->cf_meta(), kNextViewIdKey, std::to_string(next_vid));
    }
    if (plan.min_next_type_id > 0) {
      const uint32_t next_typid =
          ComputeMonotonicNextTypeIdToPersist(plan.min_next_type_id);
      batch->Put(engine_->cf_meta(), kNextTypeIdKey,
                 std::to_string(next_typid));
    }
    if (plan.min_next_stat_id > 0) {
      const uint32_t next_stat_id =
          ComputeMonotonicNextStatIdToPersist(plan.min_next_stat_id);
      batch->Put(engine_->cf_meta(), kNextStatIdKey,
                 std::to_string(next_stat_id));
    }
    return write_batch_fn();
  }

  return write_batch_fn();
}

void Catalog::ApplyCommit(uint64_t txn_id, const TxnCommitPlan* base_plan,
                          uint64_t effective_commit_ts) {
  if (base_plan == nullptr) {
    ApplyTxnOverlayCommit(txn_id);
    return;
  }

  const auto* adapter =
      static_cast<const CatalogCommitPlanAdapter*>(base_plan);
  ApplyTxnOverlayCommit(txn_id, effective_commit_ts, adapter->committed_drop_);
}

void Catalog::ReleasePreparedBarriers(uint64_t txn_id) {
  ReleasePreparedOverlayBarriers(txn_id);
}

// =============================================================================
// Transactional Extended Statistics DDL Staging (`TxnCatalogOverlay`)
// =============================================================================

std::optional<ResolvedExtendedStat> Catalog::ResolveExtStatLocked(
    std::string_view norm_schema, std::string_view stat_name,
    const TxnCatalogOverlay* overlay) const {
  std::optional<ExtStatLocation> loc;
  if (overlay != nullptr) {
    const auto& overrides = overlay->state.ext_stat_name_overrides;
    if (const auto ov_it =
            overrides.find(SchemaObjectView{norm_schema, stat_name});
        ov_it != overrides.end()) {
      if (!ov_it->second.has_value()) {
        return std::nullopt;
      }
      loc = *ov_it->second;
    }
  }

  if (!loc.has_value()) {
    const auto it =
        ext_stats_by_name_.find(SchemaObjectView{norm_schema, stat_name});
    if (it == ext_stats_by_name_.end()) {
      return std::nullopt;
    }
    loc = it->second;
  }

  const auto tbl = ResolveTableByIdLocked(loc->table_id, overlay);
  if (tbl == nullptr) {
    return std::nullopt;
  }

  for (const ExtendedStatDef& def : tbl->extended_stats) {
    if (def.stat_id == loc->stat_id) {
      return ResolvedExtendedStat{tbl->table_id, def};
    }
  }
  return std::nullopt;
}

Result<uint32_t> Catalog::CreateExtendedStatInTxn(
    const CreateExtendedStatRequest& req, uint64_t txn_id,
    size_t savepoint_depth) {
  if (req.stat_name.empty()) {
    return Status::Error(SqlState::INVALID_TABLE_DEFINITION,
                         "extended statistics name must not be empty");
  }
  if (req.col_ids.size() < 2 || req.col_ids.size() > kMaxExtendedStatColumns) {
    return Status::Errorf(
        SqlState::PROGRAM_LIMIT_EXCEEDED,
        "extended statistics require between 2 and {} columns",
        kMaxExtendedStatColumns);
  }
  if (req.kinds == kExtStatNone || (req.kinds & ~kExtStatAll) != 0) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "invalid extended statistics kinds bitmask");
  }

  const std::string_view norm_schema =
      catalog_detail::NormalizeSchema(req.schema_name);
  if (norm_schema == kPgCatalogSchema || norm_schema.starts_with("pg_")) {
    return Status::Error(
        SqlState::RESERVED_NAME,
        "permission denied to create statistics in system schema");
  }

  std::vector<uint32_t> sorted_cids = req.col_ids;
  std::sort(sorted_cids.begin(), sorted_cids.end());
  for (size_t i = 1; i < sorted_cids.size(); ++i) {
    if (sorted_cids[i] == sorted_cids[i - 1]) {
      return Status::Error(SqlState::DUPLICATE_COLUMN,
                           "duplicate column in extended statistics");
    }
  }

  std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* existing_ov = FindOverlayLocked(txn_id);

  if (req.require_schema_exists &&
      !ResolveSchemaByNameLocked(norm_schema, existing_ov).has_value()) {
    return Status::Errorf(SqlState::INVALID_SCHEMA_NAME,
                          "schema \"{}\" does not exist", norm_schema);
  }

  // Enforce schema-unique statistics object name (`42710` unless
  // `IF NOT EXISTS`).
  if (auto existing =
          ResolveExtStatLocked(norm_schema, req.stat_name, existing_ov);
      existing.has_value()) {
    if (req.if_not_exists) {
      return existing->def.stat_id;
    }
    return Status::Errorf(SqlState::DUPLICATE_OBJECT,
                          "statistics object \"{}.{}\" already exists",
                          norm_schema, req.stat_name);
  }

  const auto cur_tbl = ResolveTableByIdLocked(req.table_id, existing_ov);
  if (cur_tbl == nullptr) {
    return Status::Error(SqlState::UNDEFINED_TABLE,
                         "target table for extended statistics does not exist");
  }

  const size_t user_col_cnt =
      (cur_tbl->has_hidden_rowid && !cur_tbl->columns.empty())
          ? (cur_tbl->columns.size() - 1)
          : cur_tbl->columns.size();
  for (uint32_t cid : sorted_cids) {
    const auto idx_opt = cur_tbl->FindColumnIndexById(cid);
    if (!idx_opt.has_value() || *idx_opt >= user_col_cnt) {
      return Status::Error(
          SqlState::UNDEFINED_COLUMN,
          "extended statistics column does not exist on target table");
    }
  }

  if (next_stat_id_ == std::numeric_limits<uint32_t>::max()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog: extended statistics ID space exhausted");
  }

  auto ov_res = EnsureTxnOverlayLocked(txn_id, savepoint_depth);
  if (!ov_res.ok()) {
    return ov_res.status();
  }
  TxnCatalogOverlay* ov = ov_res.value();

  const uint32_t assigned_stat_id = next_stat_id_++;
  ov->min_next_stat_id = std::max(ov->min_next_stat_id, next_stat_id_);

  ExtendedStatDef def;
  def.stat_id = assigned_stat_id;
  def.schema_name = std::string(norm_schema);
  def.stat_name = req.stat_name;
  def.col_ids = std::move(sorted_cids);
  def.kinds = req.kinds;

  TableCatalogEntry updated = *cur_tbl;
  updated.extended_stats.push_back(std::move(def));

  auto& st = ov->state;
  st.ext_stat_name_overrides[SchemaObjectKey{std::string(norm_schema),
                                             req.stat_name}] =
      ExtStatLocation{cur_tbl->table_id, assigned_stat_id};
  st.upserted_tables[cur_tbl->table_id] =
      std::make_shared<const TableCatalogEntry>(std::move(updated));

  return assigned_stat_id;
}

Status Catalog::DropExtendedStatInTxn(std::string_view schema_name,
                                      std::string_view stat_name,
                                      bool if_exists, uint64_t txn_id,
                                      size_t savepoint_depth) {
  const std::string_view norm_schema =
      catalog_detail::NormalizeSchema(schema_name);

  std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* existing_ov = FindOverlayLocked(txn_id);

  auto existing = ResolveExtStatLocked(norm_schema, stat_name, existing_ov);
  if (!existing.has_value()) {
    if (if_exists) {
      return Status::Ok();
    }
    return Status::Errorf(SqlState::UNDEFINED_OBJECT,
                          "statistics object \"{}.{}\" does not exist",
                          norm_schema, stat_name);
  }

  const auto cur_tbl = ResolveTableByIdLocked(existing->table_id, existing_ov);
  if (cur_tbl == nullptr) {
    if (if_exists) {
      return Status::Ok();
    }
    return Status::Errorf(SqlState::UNDEFINED_OBJECT,
                          "statistics object \"{}.{}\" does not exist",
                          norm_schema, stat_name);
  }

  auto ov_res = EnsureTxnOverlayLocked(txn_id, savepoint_depth);
  if (!ov_res.ok()) {
    return ov_res.status();
  }
  TxnCatalogOverlay* ov = ov_res.value();

  TableCatalogEntry updated = *cur_tbl;
  std::erase_if(updated.extended_stats, [&](const ExtendedStatDef& def) {
    return def.stat_id == existing->def.stat_id;
  });

  auto& st = ov->state;
  st.ext_stat_name_overrides[SchemaObjectKey{existing->def.schema_name,
                                             existing->def.stat_name}] =
      std::nullopt;
  st.upserted_tables[cur_tbl->table_id] =
      std::make_shared<const TableCatalogEntry>(std::move(updated));

  return Status::Ok();
}

}  // namespace rocksql
