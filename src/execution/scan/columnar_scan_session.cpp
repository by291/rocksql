// =============================================================================
// execution/scan/columnar_scan_session.cpp — Vectorized PAX Columnar TableScanSession
// =============================================================================

#include "execution/scan/columnar_scan_session.hpp"

#include <algorithm>
#include <cassert>
#include <limits>
#include <utility>

#include "catalog/table_row_codec.hpp"
#include "columnar/columnar_manager.hpp"
#include "columnar/pax_codec.hpp"
#include "common/base/scope_exit.hpp"
#include "common/obs/logging.hpp"
#include "common/obs/session_activity.hpp"
#include "common/vector/type_traits.hpp"
#include "execution/tuple_utils.hpp"
#include "plan/plan_types.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"

namespace rocksql {
namespace {

constexpr uint32_t kNoSlot = std::numeric_limits<uint32_t>::max();

// Filters `[0, count)` using `keep_fn(idx)` while keeping `sel->indices`
// empty (identity representation) whenever every element survives.
template <typename KeepFn>
uint32_t CompactIdentitySelection(uint32_t count, SelectionVector* sel,
                                  KeepFn&& keep_fn) {
  sel->indices.clear();
  uint32_t first_rejected = count;
  for (uint32_t i = 0; i < count; ++i) {
    if (!keep_fn(i)) {
      first_rejected = i;
      break;
    }
  }
  if (first_rejected == count) {
    return count;
  }

  sel->indices.reserve(count);
  for (uint32_t i = 0; i < first_rejected; ++i) {
    sel->indices.push_back(i);
  }
  for (uint32_t i = first_rejected + 1u; i < count; ++i) {
    if (keep_fn(i)) {
      sel->indices.push_back(i);
    }
  }
  return static_cast<uint32_t>(sel->indices.size());
}

// Composes `local_sel[0 .. local_count - 1]` onto `*target` in place,
// preserving the empty-vector identity representation.
void ComposeSelectionInPlace(SelectionVector* target,
                             const SelectionVector& local_sel,
                             uint32_t local_count) {
  if (local_sel.empty()) {
    if (!target->empty()) {
      assert(target->indices.size() >= local_count);
      target->indices.resize(local_count);
    }
    return;
  }

  assert(local_sel.indices.size() >= local_count);
  if (target->empty()) {
    target->indices.resize(local_count);
    for (uint32_t k = 0; k < local_count; ++k) {
      target->indices[k] = local_sel.indices[k];
    }
    return;
  }

  for (uint32_t k = 0; k < local_count; ++k) {
    const uint32_t idx = local_sel.indices[k];
    assert(idx >= k && idx < target->indices.size());
    target->indices[k] = target->indices[idx];
  }
  target->indices.resize(local_count);
}

// Compacts `count` rows indexed by `map` from a `FLAT` Stage-1 `src` vector
// into a freshly reset `FLAT` Stage-2 `dst` vector without sharing `StringHeap`
// or child buffers across Mini-Blocks.
void GatherFlatVector(const Vector& src, const SelectionVector& map,
                      uint32_t count, Vector* dst) {
  assert(src.vector_type() == VectorType::FLAT);
  assert(dst != nullptr);
  assert(dst->vector_type() == VectorType::FLAT);
  assert(dst->type() == src.type());
  assert(!dst->HasSharedBuffer());
  assert(!map.empty());
  assert(map.indices.size() >= count);

  if (count == 0) {
    return;
  }

  const LogicalType& type = src.type();
  const ValidityMask& src_val = src.validity();
  const bool all_valid = src_val.AllValid();
  const uint32_t* map_idx = map.indices.data();

  if (VisitFixedType(type.id, [&]<TypeId T>(TypeTag<T>) {
        using StorageT = typename TypeTraits<T>::VectorStorageType;
        const auto* src_data = src.GetData<StorageT>();
        auto* dst_data = dst->GetData<StorageT>();
        if (all_valid) {
          for (uint32_t k = 0; k < count; ++k) {
            dst_data[k] = src_data[map_idx[k]];
          }
        } else {
          ValidityMask& dst_val = dst->validity();
          for (uint32_t k = 0; k < count; ++k) {
            const uint32_t src_i = map_idx[k];
            if (src_val.RowIsValid(src_i)) {
              dst_data[k] = src_data[src_i];
            } else {
              dst_val.SetInvalid(k);
            }
          }
        }
      })) {
    return;
  }

  if (type.IsVarLenBytes()) {
    const auto* src_data = src.GetData<std::string_view>();
    auto* dst_data = dst->GetData<std::string_view>();
    StringHeap& dst_heap = dst->GetStringHeapMutable();
    if (all_valid) {
      for (uint32_t k = 0; k < count; ++k) {
        dst_data[k] = dst_heap.AddString(src_data[map_idx[k]]);
      }
    } else {
      ValidityMask& dst_val = dst->validity();
      for (uint32_t k = 0; k < count; ++k) {
        const uint32_t src_i = map_idx[k];
        if (src_val.RowIsValid(src_i)) {
          dst_data[k] = dst_heap.AddString(src_data[src_i]);
        } else {
          dst_val.SetInvalid(k);
        }
      }
    }
    return;
  }

  // Composite (`ARRAY`, `STRUCT`) and `SQL_NULL` / `INVALID` types:
  // `CopySlotFrom` deep-copies nested children and string heaps cleanly.
  for (uint32_t k = 0; k < count; ++k) {
    dst->CopySlotFrom(k, src, map_idx[k]);
  }
}

}  // namespace

ColumnarScanSession::ColumnarScanSession(ColumnarManager* manager) noexcept
    : manager_(manager) {}

ColumnarScanSession::~ColumnarScanSession() noexcept {
  Close();
}

Status ColumnarScanSession::Open(const TableScanRequest& req) {
  Close();

  if (req.table == nullptr || req.txn == nullptr) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "ColumnarScanSession::Open: table and txn must be non-null");
  }

  table_ = req.table;
  txn_ = req.txn;
  memory_pool_ = req.memory_pool;
  read_ts_ = req.txn->read_ts();
  max_batch_rows_ =
      req.max_batch_rows > 0 ? req.max_batch_rows : kStandardVectorSize;
  workload_budget_ = req.workload_budget;
  activity_ = req.activity;
  cancel_flag_ = req.cancel_flag;

  projected_col_indices_ = req.projected_col_indices;
  pushed_predicates_ = req.pushed_predicates;
  pushed_rfs_ = req.pushed_rfs;
  pushed_spatial_predicates_ = req.pushed_spatial_predicates;

  const uint32_t read_sid = table_->effective_storage_id_for_read_ts(read_ts_);
  const std::string table_prefix = KeyCodec::EncodeTablePrefix(read_sid);
  const std::string table_prefix_end = KeyCodec::PrefixUpperBound(table_prefix);

  // ---------------------------------------------------------------------------
  // 1. Mandatory `SERIALIZABLE` SSI Predicate Lock Registration
  // ---------------------------------------------------------------------------
  // Must execute unconditionally BEFORE checking fallback or ZoneMap pruning so
  // empty/pruned columnar scans still detect concurrent write-skew and phantom
  // inserts under `SERIALIZABLE`.
  req.txn->RecordStorageTableMapping(read_sid, table_->table_id);
  if (Status ssi_st =
          req.txn->RecordSsiReadRange(table_prefix, table_prefix_end);
      !ssi_st.ok()) {
    return ssi_st;
  }

  // ---------------------------------------------------------------------------
  // 2. Authoritative Append-Only vs. Tiered-Cold vs. Ledger vs. Replica Dispatch
  // ---------------------------------------------------------------------------
  if (table_->IsAppendOnly()) {
    return OpenAppendOnly(req, read_sid, table_prefix, table_prefix_end);
  }

  if (table_->IsTieredCold()) {
    return OpenTieredCold(req, table_prefix, table_prefix_end);
  }

  if (!table_->HasReadyColumnarReplica() &&
      table_->pax_ledger_artifact_id != 0) {
    return OpenLedger(req);
  }

  if (manager_ == nullptr || !table_->HasReadyColumnarReplica() ||
      (table_->min_compatible_read_ts > 0 &&
       read_ts_ < table_->min_compatible_read_ts)) {
    needs_row_store_fallback_ = true;
    closed_telemetry_.fell_back_to_row_store = true;
    opened_ = true;
    return Status::Ok();
  }

  const uint64_t expected_replica_id = table_->columnar_replica->replica_id;
  std::shared_ptr<ColumnarReplica> replica =
      manager_->GetReplica(table_->table_id);
  if (replica == nullptr || replica->replica_id() != expected_replica_id ||
      replica->storage_id() != read_sid || !replica->IsReadyForScan()) {
    needs_row_store_fallback_ = true;
    closed_telemetry_.fell_back_to_row_store = true;
    opened_ = true;
    return Status::Ok();
  }

  if (replica->visible_ts() < read_ts_) {
    auto wait_res = manager_->WaitForVisibleTs(
        table_->table_id, expected_replica_id, read_ts_, req.catchup_timeout_ms,
        activity_, cancel_flag_);
    if (!wait_res.ok()) {
      return wait_res.status();
    }
    if (!wait_res.value()) {
      RSQL_LOG_EVERY_N_MS(
          COLUMNAR, WARN, 5000, "columnar_scan_fallback",
          KV("reason", "catchup_timeout"), KV("table_id", table_->table_id),
          KV("table", table_->table_name),
          KV("replica_id", expected_replica_id), KV("read_ts", read_ts_),
          KV("visible_ts", replica->visible_ts()),
          KV("timeout_ms", req.catchup_timeout_ms),
          KV("fallback", "row_store"));
      needs_row_store_fallback_ = true;
      closed_telemetry_.fell_back_to_row_store = true;
      opened_ = true;
      return Status::Ok();
    }
  }

  snapshot_ = replica->PinSnapshot();
  if (snapshot_ == nullptr || snapshot_->replica_id != expected_replica_id ||
      snapshot_->storage_id != read_sid || snapshot_->visible_ts < read_ts_ ||
      read_ts_ < snapshot_->min_visible_snapshot_ts ||
      !replica->IsReadyForScan()) {
    snapshot_.reset();
    needs_row_store_fallback_ = true;
    closed_telemetry_.fell_back_to_row_store = true;
    opened_ = true;
    return Status::Ok();
  }

  // ---------------------------------------------------------------------------
  // 3. Halloween-Safe, Spill-Aware Same-Transaction RYOW Overlay
  // ---------------------------------------------------------------------------
  if (req.txn->HasCommittedDataWrites()) {
    auto it = req.txn->NewCommittedDataIterator(table_prefix, table_prefix_end);
    while (it != nullptr && it->Valid()) {
      if (!it->status().ok()) {
        snapshot_.reset();
        return it->status();
      }
      if (ryow_overlay_.size() >= kMaxRyowOverlayEntries) {
        ryow_overlay_.clear();
        ryow_live_rows_.clear();
        snapshot_.reset();
        needs_row_store_fallback_ = true;
        closed_telemetry_.fell_back_to_row_store = true;
        opened_ = true;
        return Status::Ok();
      }

      const std::string_view key = it->Key();
      if (key.size() >= 6) {
        std::string pk(key.data() + 6, key.size() - 6);
        const WriteEntry& entry = it->Entry();
        ryow_overlay_[pk] = RyowEntry{
            .is_delete = entry.is_delete,
            .raw_value = entry.is_delete ? std::string{} : entry.value,
        };
        if (!entry.is_delete) {
          ryow_live_rows_.push_back(RyowLiveRow{
              .logical_pk = std::move(pk),
              .raw_value = entry.value,
          });
        }
      }
      it->Next();
    }
    if (it != nullptr && !it->status().ok()) {
      snapshot_.reset();
      return it->status();
    }
  }

  // Snapshot `DeltaStore` strictly at `read_ts_` now that `visible_ts >=
  // read_ts_` is guaranteed (any newer concurrent appends have `commit_ts >
  // read_ts_` and are ignored).
  if (snapshot_->delta_store != nullptr) {
    delta_snapshot_ = snapshot_->delta_store->BuildSnapshotAt(read_ts_);
  }

  // ---------------------------------------------------------------------------
  // 4. Build Column Materialization Plan & Parallel Morsel List
  // ---------------------------------------------------------------------------
  BuildColumnPlans();

  // A composite Runtime Filter (`col_idx == kCompositeColSentinel`) indexes
  // into projected output slots and cannot evaluate on a zero-column
  // (`SELECT COUNT(*)`) output schema; fall back cleanly to RowStore.
  if (projected_col_indices_.empty() && !composite_rf_indices_.empty()) {
    snapshot_.reset();
    delta_snapshot_ = DeltaSnapshot{};
    ryow_overlay_.clear();
    ryow_live_rows_.clear();
    needs_row_store_fallback_ = true;
    closed_telemetry_.fell_back_to_row_store = true;
    opened_ = true;
    return Status::Ok();
  }

  for (uint32_t s = 0; s < snapshot_->segments.size(); ++s) {
    const std::shared_ptr<LiveSegment>& seg = snapshot_->segments[s];
    if (seg == nullptr || seg->reader == nullptr) {
      continue;
    }
    if (seg->reader->CanPruneSegment(pushed_predicates_, pushed_rfs_,
                                     table_.get()) !=
        ZoneMapPruneResult::KEEP) {
      ++closed_telemetry_.segments_pruned;
      continue;
    }
    const uint32_t rg_count = seg->reader->RowGroupCount();
    for (uint32_t g = 0; g < rg_count; ++g) {
      morsels_.push_back(Morsel{MorselKind::ROW_GROUP, s, g});
    }
  }

  if (!delta_snapshot_.visible_rows.empty()) {
    morsels_.push_back(Morsel{MorselKind::DELTA_STORE, 0, 0});
  }
  if (!ryow_live_rows_.empty()) {
    morsels_.push_back(Morsel{MorselKind::RYOW_OVERLAY, 0, 0});
  }

  next_morsel_idx_.store(0, std::memory_order_relaxed);
  opened_ = true;
  return Status::Ok();
}

Status ColumnarScanSession::OpenLedger(const TableScanRequest& /*req*/) {
  // Authoritative PAX ledger segments have no row-store fallback: any missing
  // manager or missing/corrupt committed `.pax` file fails closed immediately.
  if (manager_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ColumnarScanSession::OpenLedger: ColumnarManager unavailable");
  }

  BuildColumnPlans();

  // A composite Runtime Filter (`col_idx == kCompositeColSentinel`) indexes
  // into projected output slots and cannot be evaluated on a zero-column
  // (`SELECT COUNT(*)`) output schema; unlike replica mode, authoritative
  // ledger scans have no RowStore fallback and must fail explicitly rather
  // than silently skipping the composite filter.
  if (projected_col_indices_.empty() && !composite_rf_indices_.empty()) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "ColumnarScanSession::OpenLedger: composite runtime filters require "
        "non-empty projected columns");
  }

  uint64_t pre_open_pruned = 0;
  auto pin_res = manager_->PinLedgerSegments(table_->pax_ledger_artifact_id,
                                             read_ts_, txn_, pushed_predicates_,
                                             pushed_rfs_, &pre_open_pruned);
  if (!pin_res.ok()) {
    return pin_res.status();
  }

  ledger_mode_ = true;
  closed_telemetry_.segments_pruned += pre_open_pruned;
  pinned_ledger_segments_ = std::move(pin_res).value();

  for (uint32_t s = 0; s < pinned_ledger_segments_.size(); ++s) {
    const PinnedLedgerSegment& seg = pinned_ledger_segments_[s];
    if (seg.reader == nullptr) {
      continue;
    }
    // Second-pass segment pruning on the opened footer catches nullability
    // predicates (`IS NULL` / `IS NOT NULL`) using exact footer `null_count`.
    if (seg.reader->CanPruneSegment(pushed_predicates_, pushed_rfs_,
                                    table_.get()) != ZoneMapPruneResult::KEEP) {
      ++closed_telemetry_.segments_pruned;
      continue;
    }
    const uint32_t rg_count = seg.reader->RowGroupCount();
    for (uint32_t g = 0; g < rg_count; ++g) {
      morsels_.push_back(Morsel{MorselKind::ROW_GROUP, s, g});
    }
  }

  next_morsel_idx_.store(0, std::memory_order_relaxed);
  opened_ = true;
  return Status::Ok();
}

Status ColumnarScanSession::OpenAppendOnly(const TableScanRequest& /*req*/,
                                           uint32_t snap_sid,
                                           std::string_view table_prefix,
                                           std::string_view table_prefix_end) {
  // Authoritative `APPEND_ONLY` (`USING pax`) tables have no RowStore
  // fallback: Layer 1 (`.pax` ledger + RYOW), Layer 2 (`S_stage_snap`), and
  // Layer 3 (cross-swap same-txn RYOW) are the sole source of truth.
  if (manager_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ColumnarScanSession::OpenAppendOnly: ColumnarManager unavailable");
  }

  BuildColumnPlans();

  if (projected_col_indices_.empty() && !composite_rf_indices_.empty()) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "ColumnarScanSession::OpenAppendOnly: composite runtime filters "
        "require non-empty projected columns");
  }

  // Layer 1: Pin all visible authoritative `.pax` segments (committed +
  // Halloween-safe same-txn RYOW, with pre-`TRUNCATE` RYOW filtered inside
  // `PinLedgerSegments`). Fails closed on missing/corrupt committed files.
  uint64_t pre_open_pruned = 0;
  if (table_->pax_ledger_artifact_id != 0) {
    auto pin_res = manager_->PinLedgerSegments(
        table_->pax_ledger_artifact_id, read_ts_, txn_, pushed_predicates_,
        pushed_rfs_, &pre_open_pruned);
    if (!pin_res.ok()) {
      return pin_res.status();
    }
    pinned_ledger_segments_ = std::move(pin_res).value();
  }

  ledger_mode_ = true;
  append_only_mode_ = true;
  closed_telemetry_.segments_pruned += pre_open_pruned;

  for (uint32_t s = 0; s < pinned_ledger_segments_.size(); ++s) {
    const PinnedLedgerSegment& seg = pinned_ledger_segments_[s];
    if (seg.reader == nullptr) {
      continue;
    }
    if (seg.reader->CanPruneSegment(pushed_predicates_, pushed_rfs_,
                                    table_.get()) != ZoneMapPruneResult::KEEP) {
      ++closed_telemetry_.segments_pruned;
      continue;
    }
    const uint32_t rg_count = seg.reader->RowGroupCount();
    for (uint32_t g = 0; g < rg_count; ++g) {
      morsels_.push_back(Morsel{MorselKind::ROW_GROUP, s, g});
    }
  }

  // Layer 2: O(1) non-emptiness probe on `0x01[snap_sid]` (`TxnIterator`
  // merges committed RocksDB rows `<= read_ts_` + Halloween-safe committed
  // local writes in `snap_sid`, strictly excluding `stmt_write_set_`).
  {
    auto stage_probe = txn_->ScanRangeNoSsi(table_prefix, table_prefix_end,
                                            ScanDirection::FORWARD,
                                            kOlapScanReadOptions, activity_);
    if (stage_probe == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "ColumnarScanSession::OpenAppendOnly: null S_stage probe iterator");
    }
    if (Status pst = stage_probe->status(); !pst.ok()) {
      return pst;
    }
    if (stage_probe->Valid()) {
      has_snap_stage_rows_ = true;
      patch_prefix_.assign(table_prefix.data(), table_prefix.size());
      patch_prefix_end_.assign(table_prefix_end.data(),
                               table_prefix_end.size());
    }
  }

  // Layer 3: Cross-swap same-txn RYOW (`extra_sid != snap_sid`). When a
  // background `FlushStagingToPax` rotated `S_old -> S_new` after `read_ts_`,
  // this transaction's own small inserts landed in `S_new` (`extra_sid`). Read
  // strictly `txn_->ForEachCommittedLocalWriteInPrefix(0x01[extra_sid])` with
  // ZERO RocksDB reads so concurrent `T2` rows committed at `> read_ts_` in
  // `S_new` are never exposed, while skipping any prefix dropped by a same-txn
  // `TRUNCATE`.
  const std::vector<uint32_t> written_sids =
      txn_->GetWrittenStorageIdsForTable(table_->table_id);
  if (!written_sids.empty()) {
    ankerl::unordered_dense::set<uint32_t> dropped_sids;
    for (const TxnDdlJournal::DroppedDataPrefix& pref :
         txn_->ddl_journal().dropped_data_prefixes()) {
      if (pref.kind == TxnDdlJournal::DroppedPrefixKind::TABLE &&
          pref.table_id != 0) {
        dropped_sids.insert(pref.table_id);
      }
    }

    for (uint32_t extra_sid : written_sids) {
      if (extra_sid == snap_sid || dropped_sids.contains(extra_sid)) {
        continue;
      }
      const std::string extra_prefix = KeyCodec::EncodeTablePrefix(extra_sid);
      Status walk_st = txn_->ForEachCommittedLocalWriteInPrefix(
          extra_prefix,
          [&](std::string_view /*key*/, std::string_view raw_value) -> Status {
            if (!RowCodec::IsColdPatchTombstone(raw_value)) {
              extra_stage_ryow_rows_.emplace_back(raw_value.data(),
                                                  raw_value.size());
            }
            return Status::Ok();
          });
      if (!walk_st.ok()) {
        return walk_st;
      }
    }
  }

  // O(1) fast path: when both `S_stage_snap` and cross-swap RYOW are empty,
  // schedule zero `STAGE_SCAN` morsels (pure multi-worker parallel PAX scan).
  if (has_snap_stage_rows_ || !extra_stage_ryow_rows_.empty()) {
    morsels_.push_back(Morsel{MorselKind::STAGE_SCAN, 0, 0});
  }

  next_morsel_idx_.store(0, std::memory_order_relaxed);
  opened_ = true;
  return Status::Ok();
}

Status ColumnarScanSession::OpenTieredCold(const TableScanRequest& req,
                                           std::string_view table_prefix,
                                           std::string_view table_prefix_end) {
  // Cold tiered partitions have NO RowStore fallback: cold `.pax` segments
  // merged with `S_patch` + RYOW ARE the authoritative source of truth.
  if (manager_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ColumnarScanSession::OpenTieredCold: ColumnarManager unavailable");
  }

  BuildColumnPlans();

  if (projected_col_indices_.empty() && !composite_rf_indices_.empty()) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "ColumnarScanSession::OpenTieredCold: composite runtime filters "
        "require non-empty projected columns");
  }

  // 1. Pin all visible authoritative cold `.pax` segments at `read_ts_`.
  //    Fails closed with `DATA_CORRUPTED` if any committed file is missing or
  //    corrupt. Historical pre-seal snapshots (`read_ts_` < seal commit_ts)
  //    naturally receive 0 ledger segments and serve strictly from `S_old`.
  uint64_t pre_open_pruned = 0;
  if (table_->pax_ledger_artifact_id != 0) {
    auto pin_res = manager_->PinLedgerSegments(
        table_->pax_ledger_artifact_id, read_ts_, txn_, pushed_predicates_,
        pushed_rfs_, &pre_open_pruned);
    if (!pin_res.ok()) {
      return pin_res.status();
    }
    pinned_ledger_segments_ = std::move(pin_res).value();
  }

  ledger_mode_ = true;
  tiered_cold_mode_ = true;
  closed_telemetry_.segments_pruned += pre_open_pruned;

  for (uint32_t s = 0; s < pinned_ledger_segments_.size(); ++s) {
    const PinnedLedgerSegment& seg = pinned_ledger_segments_[s];
    if (seg.reader == nullptr) {
      continue;
    }
    if (seg.reader->CanPruneSegment(pushed_predicates_, pushed_rfs_,
                                    table_.get()) != ZoneMapPruneResult::KEEP) {
      ++closed_telemetry_.segments_pruned;
      continue;
    }
    const uint32_t rg_count = seg.reader->RowGroupCount();
    for (uint32_t g = 0; g < rg_count; ++g) {
      morsels_.push_back(Morsel{MorselKind::ROW_GROUP, s, g});
    }
  }

  // 2. Load `S_patch` + Halloween-safe same-txn RYOW overlay from
  //    `0x01[read_sid]`.
  //      - Fast path (0 patch entries): `has_patch_overlay_ = false`, 0%
  //        patch-merge overhead, full multi-worker parallel cold scan.
  //      - Normal path (<= budget): materialize `patch_suppressed_pks_` +
  //        `ryow_live_rows_` under `memory_pool_`, full multi-worker parallel.
  //      - Streaming fallback path (> budget or pool denied): release memory,
  //        engage O(1)-RAM streaming fallback with `RecommendedWorkers() == 1`.
  const uint64_t patch_cap = (req.max_in_memory_patch_bytes > 0)
                                 ? req.max_in_memory_patch_bytes
                                 : kDefaultMaxInMemoryPatchBytes;

  auto patch_iter = txn_->ScanRangeNoSsi(table_prefix, table_prefix_end,
                                         ScanDirection::FORWARD,
                                         kOlapScanReadOptions, activity_);
  if (patch_iter == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ColumnarScanSession::OpenTieredCold: null S_patch scan iterator");
  }

  uint64_t patch_bytes_used = 0;
  uint64_t in_mem_tombstones = 0;

  for (; patch_iter->Valid(); patch_iter->Next()) {
    if (Status st = CheckCancelled(); !st.ok()) {
      ReleasePatchMemory();
      return st;
    }

    const std::string_view key = patch_iter->LogicalKey();
    if (key.size() < 6) {
      continue;
    }
    has_patch_overlay_ = true;

    const std::string_view pk = key.substr(6);
    const std::string_view raw_val = patch_iter->Value();
    const bool is_tombstone = RowCodec::IsColdPatchTombstone(raw_val);

    const uint64_t entry_bytes =
        pk.size() + sizeof(std::string) + 32u +
        (is_tombstone ? 0u
                      : (pk.size() + raw_val.size() + sizeof(RyowLiveRow)));

    const bool exceeds_cap = (patch_bytes_used + entry_bytes > patch_cap);
    bool pool_denied = false;
    if (!exceeds_cap && memory_pool_ != nullptr) {
      if (!memory_pool_->TryReserve(entry_bytes, MemoryClass::STANDARD,
                                    /*is_spillable=*/true)) {
        pool_denied = true;
      } else {
        patch_reserved_bytes_ += entry_bytes;
      }
    }

    if (exceeds_cap || pool_denied) {
      // Switch cleanly to O(1)-RAM streaming `S_patch` fallback mode.
      ReleasePatchMemory();
      patch_suppressed_pks_.clear();
      ryow_live_rows_.clear();
      spilled_patch_mode_ = true;
      patch_prefix_.assign(table_prefix.data(), table_prefix.size());
      patch_prefix_end_.assign(table_prefix_end.data(),
                               table_prefix_end.size());
      break;
    }

    patch_bytes_used += entry_bytes;
    patch_suppressed_pks_.emplace(pk.data(), pk.size());

    if (is_tombstone) {
      ++in_mem_tombstones;
    } else {
      ryow_live_rows_.push_back(RyowLiveRow{
          .logical_pk = std::string(pk.data(), pk.size()),
          .raw_value = std::string(raw_val.data(), raw_val.size()),
      });
    }
  }

  if (!spilled_patch_mode_) {
    if (Status iter_st = patch_iter->status(); !iter_st.ok()) {
      ReleasePatchMemory();
      return iter_st;
    }
    closed_telemetry_.cold_tombstones_applied += in_mem_tombstones;
    if (!ryow_live_rows_.empty()) {
      morsels_.push_back(Morsel{MorselKind::PATCH_OVERLAY, 0, 0});
    }
  } else {
    morsels_.push_back(Morsel{MorselKind::PATCH_OVERLAY, 0, 0});
  }

  next_morsel_idx_.store(0, std::memory_order_relaxed);
  opened_ = true;
  return Status::Ok();
}

void ColumnarScanSession::ReleasePatchMemory() noexcept {
  if (memory_pool_ != nullptr && patch_reserved_bytes_ > 0) {
    memory_pool_->Release(patch_reserved_bytes_,
                          MemoryPoolKind::OLAP_SPILLABLE);
    patch_reserved_bytes_ = 0;
  }
}

size_t ColumnarScanSession::RecommendedWorkers(
    size_t max_workers) const noexcept {
  if (needs_row_store_fallback_ || spilled_patch_mode_ ||
      morsels_.size() <= 1 || max_workers <= 1) {
    return 1;
  }
  return std::min(morsels_.size(), max_workers);
}

Status ColumnarScanSession::OpenWorker(size_t worker_id, size_t num_workers) {
  if (!opened_) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ColumnarScanSession::OpenWorker: session not open");
  }
  if (needs_row_store_fallback_) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ColumnarScanSession::OpenWorker: caller must fall back to RowStore");
  }

  std::lock_guard<std::mutex> lock(workers_mu_);
  const size_t needed = std::max(worker_id + 1, num_workers);
  if (workers_.size() < needed) {
    workers_.resize(needed);
  }

  auto w = std::make_unique<WorkerState>();
  w->opened = true;
  if (!output_types_.empty()) {
    w->mb_chunk.Initialize(output_types_, kMiniBlockRows);
    w->rf_chunk.Initialize(output_types_, kMiniBlockRows);
    w->delta_out_chunk.Initialize(output_types_, max_batch_rows_);
  }
  if (!delta_needed_types_.empty()) {
    w->delta_needed_chunk.Initialize(delta_needed_types_, max_batch_rows_);
  }
  w->stage1_vecs.reserve(stage1_groups_.size());
  w->stage1_out_maps.resize(stage1_groups_.size());
  w->stage1_single_col_rf_chunks.resize(stage1_groups_.size());
  for (size_t g = 0; g < stage1_groups_.size(); ++g) {
    const Stage1ColGroup& grp = stage1_groups_[g];
    const LogicalType& col_type = table_->columns[grp.col_idx].type;
    w->stage1_vecs.emplace_back(col_type, kMiniBlockRows);
    if (grp.use_single_col_rf_chunk) {
      const LogicalType single_type[1] = {col_type};
      w->stage1_single_col_rf_chunks[g].Initialize(single_type, kMiniBlockRows);
    }
  }
  if (projected_col_indices_.empty() && !pushed_rfs_.empty()) {
    w->delta_single_col_rf_chunks.resize(pushed_rfs_.size());
    for (size_t i = 0; i < pushed_rfs_.size(); ++i) {
      const PushedRuntimeFilter& rf = pushed_rfs_[i];
      if (rf.col_idx != PushedRuntimeFilter::kCompositeColSentinel &&
          rf.col_idx < table_->columns.size()) {
        const LogicalType single_type[1] = {table_->columns[rf.col_idx].type};
        w->delta_single_col_rf_chunks[i].Initialize(single_type,
                                                    max_batch_rows_);
      }
    }
  }

  workers_[worker_id] = std::move(w);
  return Status::Ok();
}

Status ColumnarScanSession::NextChunk(size_t worker_id, DataChunk* out) {
  if (out == nullptr) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "ColumnarScanSession::NextChunk: null output chunk");
  }
  out->Clear();

  WorkerState* w = nullptr;
  {
    std::lock_guard<std::mutex> lock(workers_mu_);
    if (worker_id < workers_.size() && workers_[worker_id] != nullptr &&
        workers_[worker_id]->opened) {
      w = workers_[worker_id].get();
    }
  }
  if (w == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ColumnarScanSession::NextChunk: worker not open");
  }

  for (;;) {
    if (Status st = CheckCancelled(); !st.ok()) {
      return st;
    }

    // Fast path 1: emit remaining zero-column rows from current Mini-Block.
    if (w->pending_zero_col_rows > 0) {
      const uint32_t take = static_cast<uint32_t>(
          std::min<size_t>(w->pending_zero_col_rows, max_batch_rows_));
      w->pending_zero_col_rows -= take;
      out->Initialize({}, take);
      out->SetCardinality(take);
      if (workload_budget_ != nullptr) {
        workload_budget_->OnBatchCheckpoint(
            take, /*spilled_now=*/false, &w->last_clock_ns, &w->chunk_counter);
      }
      return Status::Ok();
    }

    // Fast path 2: emit next `<= max_batch_rows_` slice from the already-
    // decoded surviving Mini-Block chunk.
    if (w->mb_chunk_ready) {
      EmitChunkSliceFromMb(w, out);
      if (workload_budget_ != nullptr) {
        workload_budget_->OnBatchCheckpoint(out->size(), /*spilled_now=*/false,
                                            &w->last_clock_ns,
                                            &w->chunk_counter);
      }
      return Status::Ok();
    }

    // If no morsel is active, claim the next one lock-free.
    if (!w->has_active_morsel) {
      const size_t idx =
          next_morsel_idx_.fetch_add(1, std::memory_order_relaxed);
      if (idx >= morsels_.size()) {
        out->Initialize(output_types_, 0);
        out->SetCardinality(0);
        return Status::Ok();
      }

      w->active_morsel = morsels_[idx];
      w->has_active_morsel = true;
      w->row_cursor = 0;

      if (w->active_morsel.kind == MorselKind::ROW_GROUP) {
        const PaxSegmentReader& reader =
            ledger_mode_
                ? *pinned_ledger_segments_[w->active_morsel.seg_idx].reader
                : *snapshot_->segments[w->active_morsel.seg_idx]->reader;
        const uint32_t rg_idx = w->active_morsel.rg_idx;

        ++w->telemetry.row_groups_total;

        // O(1) RowGroup ZoneMap + RuntimeFilter + spatial ZoneMap pruning.
        const ZoneMapPruneResult prune =
            reader.CanPruneRowGroup(rg_idx, pushed_predicates_, pushed_rfs_,
                                    table_.get(), pushed_spatial_predicates_);
        if (prune == ZoneMapPruneResult::PRUNED_BY_PREDICATE) {
          ++w->telemetry.row_groups_pruned_zonemap;
          w->has_active_morsel = false;
          continue;
        }
        if (prune == ZoneMapPruneResult::PRUNED_BY_RUNTIME_FILTER) {
          ++w->telemetry.row_groups_pruned_rf;
          w->has_active_morsel = false;
          continue;
        }

        w->next_mb_idx = 0;
        w->mb_count = reader.RowGroup(rg_idx).MiniBlockCount();
      }
    }

    // Drive the active morsel.
    if (w->active_morsel.kind == MorselKind::ROW_GROUP) {
      if (Status st = AdvanceRowGroupMiniBlock(w); !st.ok()) {
        return st;
      }
      continue;
    }

    if (w->active_morsel.kind == MorselKind::DELTA_STORE ||
        w->active_morsel.kind == MorselKind::RYOW_OVERLAY ||
        w->active_morsel.kind == MorselKind::PATCH_OVERLAY ||
        w->active_morsel.kind == MorselKind::STAGE_SCAN) {
      Status st;
      if (w->active_morsel.kind == MorselKind::STAGE_SCAN) {
        st = EmitFromStageScanMorsel(w, out);
      } else if (w->active_morsel.kind == MorselKind::PATCH_OVERLAY &&
                 spilled_patch_mode_) {
        st = EmitFromStreamingPatchMorsel(w, out);
      } else {
        const bool is_patch =
            (w->active_morsel.kind == MorselKind::PATCH_OVERLAY);
        const bool is_ryow =
            is_patch || (w->active_morsel.kind == MorselKind::RYOW_OVERLAY);
        st = EmitFromDeltaOrRyowMorsel(w, is_ryow, is_patch, out);
      }
      if (!st.ok()) {
        return st;
      }
      if (out->size() > 0) {
        if (workload_budget_ != nullptr) {
          workload_budget_->OnBatchCheckpoint(
              out->size(),
              /*spilled_now=*/spilled_patch_mode_, &w->last_clock_ns,
              &w->chunk_counter);
        }
        return Status::Ok();
      }
      // Morsel exhausted; loop to claim the next morsel.
      w->streaming_patch_iter.reset();
      w->streaming_patch_started = false;
      w->has_active_morsel = false;
      continue;
    }
  }
}

void ColumnarScanSession::CloseWorker(size_t worker_id) noexcept {
  std::lock_guard<std::mutex> lock(workers_mu_);
  if (worker_id < workers_.size() && workers_[worker_id] != nullptr) {
    MergeTelemetryLocked(workers_[worker_id]->telemetry);
    workers_[worker_id].reset();
  }
}

TableScanTelemetry ColumnarScanSession::Telemetry() const {
  std::lock_guard<std::mutex> lock(workers_mu_);
  TableScanTelemetry agg = closed_telemetry_;
  for (const std::unique_ptr<WorkerState>& w : workers_) {
    if (w == nullptr) {
      continue;
    }
    agg.rows_scanned += w->telemetry.rows_scanned;
    agg.rows_filtered_pushed += w->telemetry.rows_filtered_pushed;
    agg.rows_filtered_rf += w->telemetry.rows_filtered_rf;
    agg.segments_pruned += w->telemetry.segments_pruned;
    agg.row_groups_total += w->telemetry.row_groups_total;
    agg.row_groups_pruned_zonemap += w->telemetry.row_groups_pruned_zonemap;
    agg.row_groups_pruned_rf += w->telemetry.row_groups_pruned_rf;
    agg.mini_blocks_total += w->telemetry.mini_blocks_total;
    agg.mini_blocks_skipped_late_mat +=
        w->telemetry.mini_blocks_skipped_late_mat;
    agg.delta_rows_merged += w->telemetry.delta_rows_merged;
    agg.patch_rows_merged += w->telemetry.patch_rows_merged;
    agg.stage_rows_scanned += w->telemetry.stage_rows_scanned;
    agg.cold_tombstones_applied += w->telemetry.cold_tombstones_applied;
    agg.pax_bytes_read += w->telemetry.pax_bytes_read;
    agg.toast_fetches += w->telemetry.toast_fetches;
    agg.toast_bytes_read += w->telemetry.toast_bytes_read;
  }
  return agg;
}

void ColumnarScanSession::Close() noexcept {
  {
    std::lock_guard<std::mutex> lock(workers_mu_);
    for (std::unique_ptr<WorkerState>& w : workers_) {
      if (w != nullptr) {
        MergeTelemetryLocked(w->telemetry);
        w.reset();
      }
    }
    workers_.clear();
  }

  ReleasePatchMemory();
  ledger_mode_ = false;
  append_only_mode_ = false;
  has_snap_stage_rows_ = false;
  tiered_cold_mode_ = false;
  has_patch_overlay_ = false;
  spilled_patch_mode_ = false;
  patch_prefix_.clear();
  patch_prefix_end_.clear();
  extra_stage_ryow_rows_.clear();
  patch_suppressed_pks_.clear();
  memory_pool_ = nullptr;
  snapshot_.reset();
  pinned_ledger_segments_.clear();
  delta_snapshot_ = DeltaSnapshot{};
  ryow_overlay_.clear();
  ryow_live_rows_.clear();
  morsels_.clear();
  stage1_groups_.clear();
  out_slot_to_stage1_group_.clear();
  composite_rf_indices_.clear();
  delta_needed_col_indices_.clear();
  delta_needed_types_.clear();
  col_idx_to_delta_slot_.clear();
  output_slot_to_delta_slot_.clear();
  full_schema_.clear();
  output_types_.clear();
  pushed_spatial_predicates_.clear();
  table_.reset();
  txn_ = nullptr;
  workload_budget_.reset();
  activity_ = nullptr;
  cancel_flag_ = nullptr;
  opened_ = false;
  needs_row_store_fallback_ = false;
  any_rf_always_false_ = false;
}

// =============================================================================
// Private Helpers
// =============================================================================

Status ColumnarScanSession::CheckCancelled() const {
  if (activity_ != nullptr) {
    if (Status st = activity_->CheckCancelled(); !st.ok()) {
      return st;
    }
  }
  if (cancel_flag_ != nullptr &&
      cancel_flag_->load(std::memory_order_acquire)) {
    return Status::Error(SqlState::QUERY_CANCELED,
                         "canceling statement due to user request");
  }
  return Status::Ok();
}

void ColumnarScanSession::BuildColumnPlans() {
  full_schema_.clear();
  full_schema_.reserve(table_->columns.size());
  for (const ColumnDef& col : table_->columns) {
    full_schema_.push_back(col.type);
  }

  output_types_.clear();
  output_types_.reserve(projected_col_indices_.size());
  ankerl::unordered_dense::map<uint32_t, uint32_t> col_idx_to_output_slot;
  col_idx_to_output_slot.reserve(projected_col_indices_.size());
  for (uint32_t slot = 0; slot < projected_col_indices_.size(); ++slot) {
    const uint32_t col_idx = projected_col_indices_[slot];
    output_types_.push_back(ResolveProjectedColumnType(*table_, col_idx));
    col_idx_to_output_slot.emplace(col_idx, slot);
  }

  // Group single-column predicates and single-column RFs by `col_idx` so each
  // filter column is decoded at most once per 4K Mini-Block.
  stage1_groups_.clear();
  composite_rf_indices_.clear();
  any_rf_always_false_ = false;

  ankerl::unordered_dense::map<uint32_t, size_t> col_idx_to_group;
  auto get_or_add_group = [&](uint32_t col_idx) -> Stage1ColGroup& {
    auto it = col_idx_to_group.find(col_idx);
    if (it != col_idx_to_group.end()) {
      return stage1_groups_[it->second];
    }
    const size_t idx = stage1_groups_.size();
    Stage1ColGroup grp;
    grp.col_idx = col_idx;
    grp.col_id = table_->columns[col_idx].col_id;
    const auto slot_it = col_idx_to_output_slot.find(col_idx);
    grp.output_slot =
        (slot_it != col_idx_to_output_slot.end()) ? slot_it->second : kNoSlot;
    stage1_groups_.push_back(std::move(grp));
    col_idx_to_group.emplace(col_idx, idx);
    return stage1_groups_.back();
  };

  for (uint32_t i = 0; i < pushed_predicates_.size(); ++i) {
    const PushedColumnPredicate& pred = pushed_predicates_[i];
    if (pred.col_idx < table_->columns.size()) {
      get_or_add_group(pred.col_idx).pred_indices.push_back(i);
    }
  }

  for (uint32_t i = 0; i < pushed_rfs_.size(); ++i) {
    const PushedRuntimeFilter& rf = pushed_rfs_[i];
    if (rf.always_false) {
      any_rf_always_false_ = true;
    }
    if (rf.col_idx != PushedRuntimeFilter::kCompositeColSentinel &&
        rf.col_idx < table_->columns.size()) {
      Stage1ColGroup& grp = get_or_add_group(rf.col_idx);
      const auto slot_it = col_idx_to_output_slot.find(rf.col_idx);
      if (slot_it != col_idx_to_output_slot.end()) {
        grp.rf_indices.push_back(i);
        continue;
      }
      // Single-column RF on a non-projected column (including zero-column
      // `SELECT COUNT(*)` scans): evaluate cleanly in Stage 1 via a dedicated
      // 1-column `DataChunk` bound at slot 0.
      grp.use_single_col_rf_chunk = true;
      grp.rf_indices.push_back(i);
      continue;
    }
    composite_rf_indices_.push_back(i);
  }

  // Precompute `out_slot -> Stage-1 group` index once per scan session so
  // Stage 2 reuses Stage-1 decoded filter vectors directly without re-reading
  // or re-decoding from PAX.
  out_slot_to_stage1_group_.assign(projected_col_indices_.size(), -1);
  for (size_t g = 0; g < stage1_groups_.size(); ++g) {
    const uint32_t slot = stage1_groups_[g].output_slot;
    if (slot != kNoSlot && slot < out_slot_to_stage1_group_.size()) {
      out_slot_to_stage1_group_[slot] = static_cast<int32_t>(g);
    }
  }

  // Build union of columns needed for `DeltaStore` / `RYOW` decoding (all
  // projected columns + any non-projected filter columns).
  delta_needed_col_indices_.clear();
  delta_needed_types_.clear();
  col_idx_to_delta_slot_.clear();

  auto ensure_delta_col = [&](uint32_t col_idx) -> uint32_t {
    auto it = col_idx_to_delta_slot_.find(col_idx);
    if (it != col_idx_to_delta_slot_.end()) {
      return it->second;
    }
    const uint32_t slot =
        static_cast<uint32_t>(delta_needed_col_indices_.size());
    delta_needed_col_indices_.push_back(col_idx);
    delta_needed_types_.push_back(ResolveProjectedColumnType(*table_, col_idx));
    col_idx_to_delta_slot_.emplace(col_idx, slot);
    return slot;
  };

  output_slot_to_delta_slot_.clear();
  output_slot_to_delta_slot_.reserve(projected_col_indices_.size());
  for (uint32_t col_idx : projected_col_indices_) {
    output_slot_to_delta_slot_.push_back(ensure_delta_col(col_idx));
  }
  for (const Stage1ColGroup& grp : stage1_groups_) {
    (void)ensure_delta_col(grp.col_idx);
  }
}

Status ColumnarScanSession::AdvanceRowGroupMiniBlock(WorkerState* w) {
  const PaxSegmentReader* reader_ptr = nullptr;
  const SegmentDeleteMap* delete_map = nullptr;
  bool all_inserts_visible = false;

  if (ledger_mode_) {
    const PinnedLedgerSegment& lseg =
        pinned_ledger_segments_[w->active_morsel.seg_idx];
    reader_ptr = lseg.reader.get();
    // Authoritative ledger segments with `uses_ledger_commit_ts == true` (or
    // uncommitted same-txn RYOW segments) have already proven segment-level
    // visibility at `OpenLedger()` -> skip per-row `_commit_ts` decode in O(1).
    all_inserts_visible = lseg.entry.uses_ledger_commit_ts ||
                          lseg.is_uncommitted_ryow ||
                          reader_ptr->Footer().uses_ledger_commit_ts ||
                          (reader_ptr->Footer().max_commit_ts <= read_ts_);
  } else {
    const std::shared_ptr<LiveSegment>& seg =
        snapshot_->segments[w->active_morsel.seg_idx];
    reader_ptr = seg->reader.get();
    delete_map = seg->delete_map.get();
    all_inserts_visible = (reader_ptr->Footer().max_commit_ts <= read_ts_);
  }

  const PaxSegmentReader& reader = *reader_ptr;
  const uint32_t rg_idx = w->active_morsel.rg_idx;
  const RowGroupMeta& rg = reader.RowGroup(rg_idx);

  const bool need_pk_suppression =
      (tiered_cold_mode_ && has_patch_overlay_) ||
      (!ledger_mode_ &&
       (!delta_snapshot_.override_pks.empty() || !ryow_overlay_.empty()));

  while (w->next_mb_idx < w->mb_count) {
    if (Status st = CheckCancelled(); !st.ok()) {
      return st;
    }

    const uint32_t mb_idx = w->next_mb_idx++;
    const uint32_t mb_start_in_rg = mb_idx * rg.mini_block_rows;
    const uint32_t mb_rows =
        std::min<uint32_t>(rg.mini_block_rows, rg.row_count - mb_start_in_rg);
    if (mb_rows == 0) {
      continue;
    }

    ++w->telemetry.mini_blocks_total;

    // O(1) pre-decode Mini-Block spatial ZoneMap pruning (zero disk I/O for
    // `_commit_ts`, `_pk`, or any user column).
    if (!pushed_spatial_predicates_.empty() &&
        reader.CanPruneMiniBlockSpatial(
            rg_idx, mb_idx, pushed_spatial_predicates_, table_.get())) {
      ++w->telemetry.mini_blocks_skipped_late_mat;
      continue;
    }

    // -------------------------------------------------------------------------
    // Step 1: Build Initial MVCC + DeleteMap Live Selection
    // -------------------------------------------------------------------------
    uint32_t mb_sel_count = 0;
    const uint64_t mb_base_row_id = rg.base_row_id + mb_start_in_rg;
    const bool has_deletes = (delete_map != nullptr && !delete_map->Empty());

    if (all_inserts_visible && !has_deletes) {
      // Every physical row in this segment is committed `<= read_ts_` and no
      // deletes exist: skip `_commit_ts` I/O and filtering in O(1).
      w->mb_sel.indices.clear();
      mb_sel_count = mb_rows;
    } else if (all_inserts_visible && has_deletes) {
      // All inserts are visible (`max_commit_ts <= read_ts_`), so skip
      // `_commit_ts` I/O and check only timestamped deletes.
      delete_map->FilterVisibleMiniBlockRows(mb_base_row_id, mb_rows,
                                             /*commit_ts=*/nullptr, read_ts_,
                                             &w->mb_sel, &mb_sel_count);
      // Preserve empty `w->mb_sel` (identity) when every row survives so
      // Stage-1 PAX decoding hits the zero-mapping `is_identity` fast path.
      if (mb_sel_count == mb_rows) {
        w->mb_sel.indices.clear();
      }
    } else {
      if (Status st = reader.DecodeMiniBlockCommitTs(
              rg_idx, mb_idx, &w->commit_ts_buf, &w->telemetry.pax_bytes_read,
              &w->decode_scratch);
          !st.ok()) {
        return st;
      }

      if (has_deletes) {
        delete_map->FilterVisibleMiniBlockRows(
            mb_base_row_id, mb_rows, w->commit_ts_buf.data(), read_ts_,
            &w->mb_sel, &mb_sel_count);
        if (mb_sel_count == mb_rows) {
          w->mb_sel.indices.clear();
        }
      } else {
        mb_sel_count = CompactIdentitySelection(
            mb_rows, &w->mb_sel,
            [&](uint32_t r) { return w->commit_ts_buf[r] <= read_ts_; });
      }
    }

    if (mb_sel_count == 0) {
      continue;
    }

    // Suppress physical `.pax` rows overridden by `S_patch`/RYOW (cold tiered
    // mode) or `DeltaStore`/RYOW (`REPLICA` mode).
    if (need_pk_suppression) {
      if (Status st = reader.DecodeMiniBlockPkBytes(
              rg_idx, mb_idx, &w->pk_vec, &w->mb_sel, mb_sel_count,
              &w->telemetry.pax_bytes_read, &w->decode_scratch);
          !st.ok()) {
        return st;
      }

      UnifiedVectorFormat pk_uf;
      w->pk_vec.ToUnifiedFormat(mb_sel_count, &pk_uf);
      const auto* pk_views = pk_uf.GetData<std::string_view>();

      if (tiered_cold_mode_ && spilled_patch_mode_) {
        // O(1)-RAM streaming fallback: batched `Transaction::MultiGet` over at
        // most `kMiniBlockRows` surviving keys leveraging RocksDB Block Cache +
        // Bloom filters.
        w->streaming_probe_keys.resize(mb_sel_count);
        std::vector<std::string_view> key_views;
        key_views.reserve(mb_sel_count);
        for (uint32_t k = 0; k < mb_sel_count; ++k) {
          const uint32_t phys = pk_uf.get_index(k);
          const std::string_view pk = pk_views[phys];
          w->streaming_probe_keys[k].assign(patch_prefix_);
          w->streaming_probe_keys[k].append(pk.data(), pk.size());
          key_views.emplace_back(w->streaming_probe_keys[k]);
        }

        auto mg_res = txn_->MultiGet(key_views, kOltpScanReadOptions);
        if (!mg_res.ok()) {
          return mg_res.status();
        }
        const auto& found_vals = mg_res.value();

        auto keep_idx = [&](uint32_t k) -> bool {
          if (!found_vals[k].has_value()) {
            return true;
          }
          if (RowCodec::IsColdPatchTombstone(*found_vals[k])) {
            ++w->telemetry.cold_tombstones_applied;
          }
          return false;
        };

        if (w->mb_sel.empty()) {
          mb_sel_count =
              CompactIdentitySelection(mb_sel_count, &w->mb_sel, keep_idx);
        } else {
          uint32_t out_n = 0;
          for (uint32_t k = 0; k < mb_sel_count; ++k) {
            if (!keep_idx(k)) {
              continue;
            }
            w->mb_sel.indices[out_n++] = w->mb_sel.indices[k];
          }
          w->mb_sel.indices.resize(out_n);
          mb_sel_count = out_n;
          if (mb_sel_count == mb_rows) {
            w->mb_sel.indices.clear();
          }
        }
      } else {
        auto is_suppressed = [&](std::string_view pk) -> bool {
          if (tiered_cold_mode_) {
            return patch_suppressed_pks_.contains(pk);
          }
          return delta_snapshot_.override_pks.contains(pk) ||
                 ryow_overlay_.contains(pk);
        };

        if (w->mb_sel.empty()) {
          mb_sel_count = CompactIdentitySelection(
              mb_sel_count, &w->mb_sel, [&](uint32_t k) {
                const uint32_t phys = pk_uf.get_index(k);
                return !is_suppressed(pk_views[phys]);
              });
        } else {
          uint32_t out_n = 0;
          for (uint32_t k = 0; k < mb_sel_count; ++k) {
            const uint32_t phys = pk_uf.get_index(k);
            if (is_suppressed(pk_views[phys])) {
              continue;
            }
            w->mb_sel.indices[out_n++] = w->mb_sel.indices[k];
          }
          w->mb_sel.indices.resize(out_n);
          mb_sel_count = out_n;
          if (mb_sel_count == mb_rows) {
            w->mb_sel.indices.clear();
          }
        }
      }
      if (mb_sel_count == 0) {
        continue;
      }
    }

    w->telemetry.rows_scanned += mb_sel_count;

    // -------------------------------------------------------------------------
    // Step 2: Zero-Column Fast Path (`SELECT COUNT(*)` with no filters)
    // -------------------------------------------------------------------------
    if (projected_col_indices_.empty() && stage1_groups_.empty() &&
        composite_rf_indices_.empty()) {
      w->pending_zero_col_rows = mb_sel_count;
      return Status::Ok();
    }

    // -------------------------------------------------------------------------
    // Step 3: Stage 1 — Compact Predicate & Single-Column RF Late Materialization
    // -------------------------------------------------------------------------
    for (size_t g = 0; g < stage1_groups_.size(); ++g) {
      const Stage1ColGroup& grp = stage1_groups_[g];
      const ColumnDef& col = table_->columns[grp.col_idx];
      Vector& filter_vec = w->stage1_vecs[g];
      w->stage1_out_maps[g].indices.clear();

      if (Status st = reader.DecodeMiniBlockColumn(
              rg_idx, mb_idx, grp.col_id, col.type, &filter_vec, &w->mb_sel,
              mb_sel_count, col.missing_default_value,
              &w->telemetry.pax_bytes_read, &w->decode_scratch);
          !st.ok()) {
        return st;
      }

      // Compact-vector selection contract: evaluate on fresh local `[0,
      // mb_sel_count)` indices, then remap surviving local positions back onto
      // `w->mb_sel` and any projected prior Stage-1 group's `stage1_out_maps`.
      SelectionVector local_sel;
      uint32_t local_count = mb_sel_count;

      for (uint32_t pred_idx : grp.pred_indices) {
        const uint32_t before = local_count;
        EvalPushedPredicateOnVector(pushed_predicates_[pred_idx], filter_vec,
                                    mb_sel_count, &local_sel, &local_count);
        w->telemetry.rows_filtered_pushed += (before - local_count);
        if (local_count == 0) {
          break;
        }
      }

      if (local_count > 0 && !grp.rf_indices.empty()) {
        DataChunk* rf_eval_chunk = nullptr;
        Vector* rf_slot_vec = nullptr;
        if (grp.output_slot != kNoSlot) {
          rf_slot_vec = &w->rf_chunk.data(grp.output_slot);
          rf_eval_chunk = &w->rf_chunk;
        } else if (grp.use_single_col_rf_chunk) {
          rf_slot_vec = &w->stage1_single_col_rf_chunks[g].data(0);
          rf_eval_chunk = &w->stage1_single_col_rf_chunks[g];
        }

        if (rf_eval_chunk != nullptr) {
          // Swap `filter_vec` into and out of `rf_eval_chunk` so `filter_vec`
          // keeps `use_count() == 1` across Mini-Blocks for in-place reuse.
          std::swap(*rf_slot_vec, filter_vec);
          rf_eval_chunk->SetCardinality(mb_sel_count);
          ScopeExit restore_rf_slot(
              [&]() noexcept { std::swap(*rf_slot_vec, filter_vec); });

          for (uint32_t rf_idx : grp.rf_indices) {
            const PushedRuntimeFilter& rf = pushed_rfs_[rf_idx];
            if (rf.always_false) {
              w->telemetry.rows_filtered_rf += local_count;
              local_count = 0;
              break;
            }
            if (rf.eval_fn) {
              const uint32_t before = local_count;
              rf.eval_fn(*rf_eval_chunk, &local_sel, &local_count);
              w->telemetry.rows_filtered_rf += (before - local_count);
              if (local_count == 0) {
                break;
              }
            }
          }
        }
      }

      if (local_count == 0) {
        ++w->telemetry.mini_blocks_skipped_late_mat;
        mb_sel_count = 0;
        break;
      }

      if (local_count < mb_sel_count) {
        for (size_t p = 0; p <= g; ++p) {
          if (stage1_groups_[p].output_slot != kNoSlot) {
            ComposeSelectionInPlace(&w->stage1_out_maps[p], local_sel,
                                    local_count);
          }
        }
        if (w->mb_sel.empty() && !local_sel.empty()) {
          w->mb_sel.indices.swap(local_sel.indices);
          w->mb_sel.indices.resize(local_count);
        } else {
          ComposeSelectionInPlace(&w->mb_sel, local_sel, local_count);
        }
        mb_sel_count = local_count;
      }
    }

    if (mb_sel_count == 0) {
      continue;
    }

    // Zero-column scan (`SELECT COUNT(*)` with optional predicates and
    // single-column RFs): never touch uninitialized `w->mb_chunk`.
    if (projected_col_indices_.empty()) {
      w->pending_zero_col_rows = mb_sel_count;
      return Status::Ok();
    }

    // -------------------------------------------------------------------------
    // Step 4: Stage 2 — Late Materialize & Hand Off Projected Columns
    // -------------------------------------------------------------------------
    w->mb_chunk.SetCardinality(0);
    for (size_t out_slot = 0; out_slot < projected_col_indices_.size();
         ++out_slot) {
      const int32_t stage1_group = out_slot_to_stage1_group_[out_slot];
      Vector& out_vec = w->mb_chunk.data(out_slot);
      if (stage1_group >= 0) {
        const size_t g = static_cast<size_t>(stage1_group);
        const SelectionVector& out_map = w->stage1_out_maps[g];
        if (out_map.empty()) {
          // 100% pass-through from Stage 1: swap `stage1_vecs[g]` directly
          // into `mb_chunk` with zero copies; the next Mini-Block's
          // `DecodeMiniBlockColumn` safely resets or detaches the swapped slot.
          std::swap(out_vec, w->stage1_vecs[g]);
        } else {
          out_vec.Reset(kMiniBlockRows);
          GatherFlatVector(w->stage1_vecs[g], out_map, mb_sel_count, &out_vec);
        }
        continue;
      }

      if (out_vec.HasSharedBuffer()) {
        out_vec.Reset(kMiniBlockRows);
      }
      const uint32_t col_idx = projected_col_indices_[out_slot];
      if (col_idx == kPartitionTableIdColIdx) {
        const Value tid_val =
            Value::MakeInt4(static_cast<int32_t>(table_->table_id));
        for (uint32_t r = 0; r < mb_sel_count; ++r) {
          out_vec.SetValue(r, tid_val);
        }
        continue;
      }
      const ColumnDef& col = table_->columns[col_idx];
      if (Status st = reader.DecodeMiniBlockColumn(
              rg_idx, mb_idx, col.col_id, col.type, &out_vec, &w->mb_sel,
              mb_sel_count, col.missing_default_value,
              &w->telemetry.pax_bytes_read, &w->decode_scratch);
          !st.ok()) {
        return st;
      }
    }
    w->mb_chunk.SetCardinality(mb_sel_count);

    // Evaluate any composite Runtime Filters over the materialized chunk.
    if (!composite_rf_indices_.empty()) {
      w->comp_sel.clear();
      uint32_t comp_count = mb_sel_count;
      for (uint32_t rf_idx : composite_rf_indices_) {
        const PushedRuntimeFilter& rf = pushed_rfs_[rf_idx];
        if (rf.always_false) {
          w->telemetry.rows_filtered_rf += comp_count;
          comp_count = 0;
          break;
        }
        if (rf.eval_fn) {
          const uint32_t before = comp_count;
          rf.eval_fn(w->mb_chunk, &w->comp_sel, &comp_count);
          w->telemetry.rows_filtered_rf += (before - comp_count);
          if (comp_count == 0) {
            break;
          }
        }
      }

      if (comp_count == 0) {
        continue;
      }
      if (comp_count < mb_sel_count && !w->comp_sel.empty()) {
        w->mb_chunk.Slice(w->comp_sel, comp_count);
      }
    }

    w->mb_chunk_offset = 0;
    w->mb_chunk_ready = true;
    return Status::Ok();
  }

  // RowGroup fully exhausted.
  w->has_active_morsel = false;
  return Status::Ok();
}

void ColumnarScanSession::EmitChunkSliceFromMb(WorkerState* w, DataChunk* out) {
  const size_t total = w->mb_chunk.size();
  const size_t remaining = total - w->mb_chunk_offset;
  const size_t take = std::min(remaining, max_batch_rows_);

  if (w->mb_chunk_offset == 0 && take == total) {
    out->Reference(w->mb_chunk);
    w->mb_chunk_offset = total;
    w->mb_chunk_ready = false;
    return;
  }

  w->slice_sel.indices.resize(take);
  for (size_t i = 0; i < take; ++i) {
    w->slice_sel.indices[i] = static_cast<uint32_t>(w->mb_chunk_offset + i);
  }
  out->Reference(w->mb_chunk);
  out->Slice(w->slice_sel, take);

  w->mb_chunk_offset += take;
  if (w->mb_chunk_offset >= total) {
    w->mb_chunk_ready = false;
  }
}

Status ColumnarScanSession::EmitFromDeltaOrRyowMorsel(WorkerState* w,
                                                      bool is_ryow,
                                                      bool is_patch_overlay,
                                                      DataChunk* out) {
  if (any_rf_always_false_) {
    out->Initialize(output_types_, 0);
    out->SetCardinality(0);
    return Status::Ok();
  }

  const size_t total_rows =
      is_ryow ? ryow_live_rows_.size() : delta_snapshot_.visible_rows.size();

  while (w->row_cursor < total_rows) {
    if (Status st = CheckCancelled(); !st.ok()) {
      return st;
    }

    // Zero-column fast path when no columns are projected or filtered.
    if (delta_needed_col_indices_.empty()) {
      uint32_t count = 0;
      while (w->row_cursor < total_rows && count < max_batch_rows_) {
        const size_t idx = w->row_cursor++;
        if (!is_ryow && ryow_overlay_.contains(
                            delta_snapshot_.visible_rows[idx].logical_pk)) {
          continue;
        }
        ++count;
      }
      if (count == 0) {
        continue;
      }
      w->telemetry.rows_scanned += count;
      if (is_patch_overlay) {
        w->telemetry.patch_rows_merged += count;
      } else if (!is_ryow) {
        w->telemetry.delta_rows_merged += count;
      }
      out->Initialize({}, count);
      out->SetCardinality(count);
      return Status::Ok();
    }

    std::vector<std::string_view> raw_batch;
    raw_batch.reserve(std::min(max_batch_rows_, total_rows - w->row_cursor));

    while (w->row_cursor < total_rows && raw_batch.size() < max_batch_rows_) {
      const size_t idx = w->row_cursor++;
      if (is_ryow) {
        raw_batch.push_back(ryow_live_rows_[idx].raw_value);
      } else {
        const DeltaVisibleRow& drow = delta_snapshot_.visible_rows[idx];
        if (ryow_overlay_.contains(drow.logical_pk)) {
          continue;
        }
        raw_batch.push_back(drow.raw_row_payload);
      }
    }

    if (raw_batch.empty()) {
      continue;
    }

    if (Status st = FilterAndEmitDecodedRowBatch(w, raw_batch, is_ryow,
                                                 is_patch_overlay,
                                                 /*is_stage_scan=*/false, out);
        !st.ok()) {
      return st;
    }
    if (out->size() > 0) {
      return Status::Ok();
    }
  }

  out->Initialize(output_types_, 0);
  out->SetCardinality(0);
  return Status::Ok();
}

Status ColumnarScanSession::EmitFromStreamingPatchMorsel(WorkerState* w,
                                                         DataChunk* out) {
  if (any_rf_always_false_) {
    out->Initialize(output_types_, 0);
    out->SetCardinality(0);
    return Status::Ok();
  }

  if (!w->streaming_patch_started) {
    w->streaming_patch_iter = txn_->ScanRangeNoSsi(
        patch_prefix_, patch_prefix_end_, ScanDirection::FORWARD,
        kOlapScanReadOptions, activity_);
    if (w->streaming_patch_iter == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "ColumnarScanSession::EmitFromStreamingPatchMorsel: null iterator");
    }
    w->streaming_patch_started = true;
  }

  TxnIterator* iter = w->streaming_patch_iter.get();
  while (iter != nullptr && iter->Valid()) {
    if (Status st = CheckCancelled(); !st.ok()) {
      return st;
    }

    if (delta_needed_col_indices_.empty()) {
      uint32_t count = 0;
      while (iter->Valid() && count < max_batch_rows_) {
        const std::string_view raw_val = iter->Value();
        iter->Next();
        if (RowCodec::IsColdPatchTombstone(raw_val)) {
          continue;
        }
        ++count;
      }
      if (Status st = iter->status(); !st.ok()) {
        return st;
      }
      if (count == 0) {
        continue;
      }
      w->telemetry.rows_scanned += count;
      w->telemetry.patch_rows_merged += count;
      out->Initialize({}, count);
      out->SetCardinality(count);
      return Status::Ok();
    }

    w->streaming_raw_rows.clear();
    w->streaming_raw_rows.reserve(max_batch_rows_);
    while (iter->Valid() && w->streaming_raw_rows.size() < max_batch_rows_) {
      const std::string_view raw_val = iter->Value();
      if (!RowCodec::IsColdPatchTombstone(raw_val)) {
        w->streaming_raw_rows.emplace_back(raw_val.data(), raw_val.size());
      }
      iter->Next();
    }
    if (Status st = iter->status(); !st.ok()) {
      return st;
    }
    if (w->streaming_raw_rows.empty()) {
      continue;
    }

    std::vector<std::string_view> raw_batch;
    raw_batch.reserve(w->streaming_raw_rows.size());
    for (const std::string& row : w->streaming_raw_rows) {
      raw_batch.emplace_back(row);
    }

    if (Status st = FilterAndEmitDecodedRowBatch(w, raw_batch, /*is_ryow=*/true,
                                                 /*is_patch_overlay=*/true,
                                                 /*is_stage_scan=*/false, out);
        !st.ok()) {
      return st;
    }
    if (out->size() > 0) {
      return Status::Ok();
    }
  }

  if (iter != nullptr) {
    if (Status st = iter->status(); !st.ok()) {
      return st;
    }
  }

  out->Initialize(output_types_, 0);
  out->SetCardinality(0);
  return Status::Ok();
}

Status ColumnarScanSession::EmitFromStageScanMorsel(WorkerState* w,
                                                    DataChunk* out) {
  if (any_rf_always_false_) {
    out->Initialize(output_types_, 0);
    out->SetCardinality(0);
    return Status::Ok();
  }

  // Phase A (Layer 2): stream committed RocksDB + same-txn committed RYOW
  // rows from `0x01[snap_sid]` via `TxnIterator` (`include_statement = false`).
  if (has_snap_stage_rows_) {
    if (!w->streaming_patch_started) {
      w->streaming_patch_iter = txn_->ScanRangeNoSsi(
          patch_prefix_, patch_prefix_end_, ScanDirection::FORWARD,
          kOlapScanReadOptions, activity_);
      if (w->streaming_patch_iter == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "ColumnarScanSession::EmitFromStageScanMorsel: null iterator");
      }
      w->streaming_patch_started = true;
    }

    TxnIterator* iter = w->streaming_patch_iter.get();
    while (iter != nullptr && iter->Valid()) {
      if (Status st = CheckCancelled(); !st.ok()) {
        return st;
      }

      if (delta_needed_col_indices_.empty()) {
        uint32_t count = 0;
        while (iter->Valid() && count < max_batch_rows_) {
          const std::string_view raw_val = iter->Value();
          iter->Next();
          if (RowCodec::IsColdPatchTombstone(raw_val)) {
            continue;
          }
          ++count;
        }
        if (Status st = iter->status(); !st.ok()) {
          return st;
        }
        if (count == 0) {
          continue;
        }
        w->telemetry.rows_scanned += count;
        w->telemetry.stage_rows_scanned += count;
        out->Initialize({}, count);
        out->SetCardinality(count);
        return Status::Ok();
      }

      w->streaming_raw_rows.clear();
      w->streaming_raw_rows.reserve(max_batch_rows_);
      while (iter->Valid() && w->streaming_raw_rows.size() < max_batch_rows_) {
        const std::string_view raw_val = iter->Value();
        if (!RowCodec::IsColdPatchTombstone(raw_val)) {
          w->streaming_raw_rows.emplace_back(raw_val.data(), raw_val.size());
        }
        iter->Next();
      }
      if (Status st = iter->status(); !st.ok()) {
        return st;
      }
      if (w->streaming_raw_rows.empty()) {
        continue;
      }

      std::vector<std::string_view> raw_batch;
      raw_batch.reserve(w->streaming_raw_rows.size());
      for (const std::string& row : w->streaming_raw_rows) {
        raw_batch.emplace_back(row);
      }

      if (Status st = FilterAndEmitDecodedRowBatch(
              w, raw_batch, /*is_ryow=*/true, /*is_patch_overlay=*/false,
              /*is_stage_scan=*/true, out);
          !st.ok()) {
        return st;
      }
      if (out->size() > 0) {
        return Status::Ok();
      }
    }

    if (iter != nullptr) {
      if (Status st = iter->status(); !st.ok()) {
        return st;
      }
    }
  }

  // Phase B (Layer 3): stream cross-swap same-txn committed RYOW rows written
  // to newer `extra_sid != snap_sid` prefixes (strictly in-memory local writes;
  // zero RocksDB reads).
  const size_t extra_total = extra_stage_ryow_rows_.size();
  while (w->row_cursor < extra_total) {
    if (Status st = CheckCancelled(); !st.ok()) {
      return st;
    }

    if (delta_needed_col_indices_.empty()) {
      const uint32_t count = static_cast<uint32_t>(
          std::min<size_t>(max_batch_rows_, extra_total - w->row_cursor));
      w->row_cursor += count;
      w->telemetry.rows_scanned += count;
      w->telemetry.stage_rows_scanned += count;
      out->Initialize({}, count);
      out->SetCardinality(count);
      return Status::Ok();
    }

    std::vector<std::string_view> raw_batch;
    raw_batch.reserve(
        std::min<size_t>(max_batch_rows_, extra_total - w->row_cursor));
    while (w->row_cursor < extra_total && raw_batch.size() < max_batch_rows_) {
      raw_batch.emplace_back(extra_stage_ryow_rows_[w->row_cursor++]);
    }

    if (Status st = FilterAndEmitDecodedRowBatch(w, raw_batch, /*is_ryow=*/true,
                                                 /*is_patch_overlay=*/false,
                                                 /*is_stage_scan=*/true, out);
        !st.ok()) {
      return st;
    }
    if (out->size() > 0) {
      return Status::Ok();
    }
  }

  out->Initialize(output_types_, 0);
  out->SetCardinality(0);
  return Status::Ok();
}

Status ColumnarScanSession::FilterAndEmitDecodedRowBatch(
    WorkerState* w, std::span<const std::string_view> raw_batch, bool is_ryow,
    bool is_patch_overlay, bool is_stage_scan, DataChunk* out) {
  const uint32_t batch_rows = static_cast<uint32_t>(raw_batch.size());
  if (batch_rows == 0) {
    out->Initialize(output_types_, 0);
    out->SetCardinality(0);
    return Status::Ok();
  }

  w->delta_needed_chunk.Reset();
  TxnToastResolver toast_resolver(txn_, /*include_statement=*/false,
                                  kOlapScanReadOptions);
  if (Status dec_st = DecodeLiveRowBatchToChunk(
          raw_batch, *table_, full_schema_, delta_needed_col_indices_,
          &w->delta_needed_chunk, &toast_resolver);
      !dec_st.ok()) {
    return dec_st;
  }
  w->delta_needed_chunk.SetCardinality(batch_rows);
  w->telemetry.toast_fetches += toast_resolver.toast_fetches();
  w->telemetry.toast_bytes_read += toast_resolver.toast_bytes();
  w->telemetry.rows_scanned += batch_rows;
  if (is_stage_scan) {
    w->telemetry.stage_rows_scanned += batch_rows;
  }

  // Apply pushed column predicates.
  SelectionVector sel;
  uint32_t sel_count = batch_rows;
  for (const PushedColumnPredicate& pred : pushed_predicates_) {
    const auto slot_it = col_idx_to_delta_slot_.find(pred.col_idx);
    if (slot_it == col_idx_to_delta_slot_.end()) {
      continue;
    }
    const uint32_t before = sel_count;
    EvalPushedPredicateOnVector(pred,
                                w->delta_needed_chunk.data(slot_it->second),
                                batch_rows, &sel, &sel_count);
    w->telemetry.rows_filtered_pushed += (before - sel_count);
    if (sel_count == 0) {
      break;
    }
  }

  if (sel_count == 0) {
    out->Initialize(output_types_, 0);
    out->SetCardinality(0);
    return Status::Ok();
  }

  if (projected_col_indices_.empty()) {
    for (size_t i = 0; i < pushed_rfs_.size(); ++i) {
      const PushedRuntimeFilter& rf = pushed_rfs_[i];
      if (rf.always_false) {
        w->telemetry.rows_filtered_rf += sel_count;
        sel_count = 0;
        break;
      }
      if (rf.eval_fn &&
          rf.col_idx != PushedRuntimeFilter::kCompositeColSentinel) {
        const auto slot_it = col_idx_to_delta_slot_.find(rf.col_idx);
        if (slot_it == col_idx_to_delta_slot_.end()) {
          continue;
        }
        DataChunk& single_chunk = w->delta_single_col_rf_chunks[i];
        single_chunk.data(0) = w->delta_needed_chunk.data(slot_it->second);
        single_chunk.SetCardinality(batch_rows);
        const uint32_t before = sel_count;
        rf.eval_fn(single_chunk, &sel, &sel_count);
        w->telemetry.rows_filtered_rf += (before - sel_count);
        if (sel_count == 0) {
          break;
        }
      }
    }

    if (sel_count == 0) {
      out->Initialize(output_types_, 0);
      out->SetCardinality(0);
      return Status::Ok();
    }

    if (is_patch_overlay) {
      w->telemetry.patch_rows_merged += sel_count;
    } else if (!is_ryow) {
      w->telemetry.delta_rows_merged += sel_count;
    }
    out->Initialize({}, sel_count);
    out->SetCardinality(sel_count);
    return Status::Ok();
  }

  w->delta_out_chunk.Reset();
  for (size_t out_slot = 0; out_slot < output_slot_to_delta_slot_.size();
       ++out_slot) {
    w->delta_out_chunk.data(out_slot) =
        w->delta_needed_chunk.data(output_slot_to_delta_slot_[out_slot]);
  }
  w->delta_out_chunk.SetCardinality(batch_rows);

  for (const auto& rf : pushed_rfs_) {
    if (rf.always_false) {
      w->telemetry.rows_filtered_rf += sel_count;
      sel_count = 0;
      break;
    }
    if (rf.eval_fn) {
      const uint32_t before = sel_count;
      if (rf.col_idx != PushedRuntimeFilter::kCompositeColSentinel &&
          std::find(projected_col_indices_.begin(),
                    projected_col_indices_.end(),
                    rf.col_idx) == projected_col_indices_.end()) {
        const auto slot_it = col_idx_to_delta_slot_.find(rf.col_idx);
        if (slot_it != col_idx_to_delta_slot_.end()) {
          const LogicalType single_type[1] = {table_->columns[rf.col_idx].type};
          DataChunk single_chunk;
          single_chunk.Initialize(single_type, batch_rows);
          single_chunk.data(0) = w->delta_needed_chunk.data(slot_it->second);
          single_chunk.SetCardinality(batch_rows);
          rf.eval_fn(single_chunk, &sel, &sel_count);
        }
      } else {
        rf.eval_fn(w->delta_out_chunk, &sel, &sel_count);
      }
      w->telemetry.rows_filtered_rf += (before - sel_count);
      if (sel_count == 0) {
        break;
      }
    }
  }

  if (sel_count == 0) {
    out->Initialize(output_types_, 0);
    out->SetCardinality(0);
    return Status::Ok();
  }

  if (is_patch_overlay) {
    w->telemetry.patch_rows_merged += sel_count;
  } else if (!is_ryow) {
    w->telemetry.delta_rows_merged += sel_count;
  }

  out->Reference(w->delta_out_chunk);
  if (!sel.empty()) {
    out->Slice(sel, sel_count);
  }
  return Status::Ok();
}

void ColumnarScanSession::MergeTelemetryLocked(
    const TableScanTelemetry& src) noexcept {
  closed_telemetry_.rows_scanned += src.rows_scanned;
  closed_telemetry_.rows_filtered_pushed += src.rows_filtered_pushed;
  closed_telemetry_.rows_filtered_rf += src.rows_filtered_rf;
  closed_telemetry_.segments_pruned += src.segments_pruned;
  closed_telemetry_.row_groups_total += src.row_groups_total;
  closed_telemetry_.row_groups_pruned_zonemap += src.row_groups_pruned_zonemap;
  closed_telemetry_.row_groups_pruned_rf += src.row_groups_pruned_rf;
  closed_telemetry_.mini_blocks_total += src.mini_blocks_total;
  closed_telemetry_.mini_blocks_skipped_late_mat +=
      src.mini_blocks_skipped_late_mat;
  closed_telemetry_.delta_rows_merged += src.delta_rows_merged;
  closed_telemetry_.patch_rows_merged += src.patch_rows_merged;
  closed_telemetry_.stage_rows_scanned += src.stage_rows_scanned;
  closed_telemetry_.cold_tombstones_applied += src.cold_tombstones_applied;
  closed_telemetry_.pax_bytes_read += src.pax_bytes_read;
  closed_telemetry_.toast_fetches += src.toast_fetches;
  closed_telemetry_.toast_bytes_read += src.toast_bytes_read;
}

}  // namespace rocksql
