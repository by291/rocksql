// =============================================================================
// server/tiered_storage_manager.cpp — Online TIERED Hot/Cold Storage Coordinator
// =============================================================================
//
// Implements the two-phase online protocols (`SealPartitionToCold`,
// `CompactColdPartitionPatches`, `ThawPartitionToHot`, and
// `CompactAllEligibleColdPartitions`) with strict compliance to:
//   - `pin_txn` lifetime invariant: Phase-1 read-only `REPEATABLE READ`
//     snapshot (`t0`) stays alive across Phase-2 `ForEachRawDataDeltaInRange`
//     tail replay and aborts strictly BEFORE `switch_txn` commits, pinning
//     `FullHistoryTsLow() <= t0` and preventing premature GC of `S_old`,
//     `S_patch_old`, `cf_blob`, or retired `.pax` segments.
//   - TOAST re-externalization invariant: any tail-replayed live row carrying
//     `RowCodec::kRowFlagHasToastMeta` is detoasted from `S_old` and
//     re-encoded via `ToastCodec::EncodeRowWithToast()` under the new target
//     `storage_id` so `DeferredDropQueue` reclaiming `0x04[S_old]` never leaves
//     dangling external blob pointers.
//   - Crash-safe `thaw_staging:<S_hot>` protocol: persisted to `cf_sys` with
//     `sync_wal = true` before writing any key to `S_hot`, cleaned up on error
//     or startup recovery after `SIGKILL`, and deleted atomically inside
//     Phase-2's `StorageWriteBatch` via `TxnDdlJournal::RecordSysDelete`.
//   - Canonical sorted MDL acquisition (`SCHEMA` -> sorted `TABLE` targets)
//     matching `MetadataLockPlanner` and `PartitionLifecycleManager`.
// =============================================================================

#include "server/tiered_storage_manager.hpp"

#include <fcntl.h>
#include <signal.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/pax_segment_ledger.hpp"
#include "catalog/table_row_codec.hpp"
#include "columnar/columnar_manager.hpp"
#include "common/obs/logging.hpp"
#include "common/obs/session_activity.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/scan/columnar_scan_session.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "server/database.hpp"
#include "server/mdl_extractor.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "storage/toast_codec.hpp"
#include "txn/lock_manager.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

constexpr int kMaxTierTransitionRetries = 3;
constexpr size_t kTableKeyPrefixBytes = 6;
constexpr size_t kThawWriteBatchFlushBytes = 4u * 1024u * 1024u;

// Optional fault-injection hook for deterministic `fork() + execve()` `SIGKILL`
// crash-recovery tests (`ROCKSQL_TEST_TIERED_CRASH_POINT`).
void MaybeTriggerTestCrashPoint(std::string_view point_name) noexcept {
  const char* env_val = std::getenv("ROCKSQL_TEST_TIERED_CRASH_POINT");
  if (env_val != nullptr && std::string_view(env_val) == point_name) {
    (void)::raise(SIGKILL);
  }
}

// `fsync`s a directory path after atomic `.pax` file creation so newly renamed
// segment directory entries are durable before Phase-2 commits their ledger
// records.
Status FsyncDirectoryBestEffort(const std::string& dir_path) {
  if (dir_path.empty()) {
    return Status::Ok();
  }
  const int fd = ::open(dir_path.c_str(), O_RDONLY);
  if (fd < 0) {
    return Status::Ok();
  }
  const int rc = ::fsync(fd);
  ::close(fd);
  if (rc != 0) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "TieredStorageManager: fsync failed on directory {}",
                          dir_path);
  }
  return Status::Ok();
}

// Unlinks all Phase-1 pre-written `.pax` files when Phase-2 aborts or retries
// before WAL submission.
void UnlinkBuiltSegments(
    const std::vector<BuiltColdSegment>& segments) noexcept {
  std::error_code ec;
  for (const BuiltColdSegment& seg : segments) {
    if (!seg.full_path.empty()) {
      fs::remove(seg.full_path, ec);
    }
  }
}

// RAII guard releasing all locks owned by `owner_id` on scope exit.
struct ScopedLockOwnerRelease {
  LockManager* lock_mgr = nullptr;
  uint64_t owner_id = 0;

  void ReleaseNow() noexcept {
    if (lock_mgr != nullptr && owner_id != 0) {
      lock_mgr->ReleaseAll(owner_id);
      owner_id = 0;
    }
  }

  ~ScopedLockOwnerRelease() noexcept { ReleaseNow(); }
};

// RAII guard aborting a transaction if not explicitly committed or closed.
struct ScopedTxnAbortGuard {
  TxnManager* txn_mgr = nullptr;
  std::unique_ptr<Transaction> txn;

  void CloseNow() noexcept {
    if (txn_mgr != nullptr && txn != nullptr) {
      txn_mgr->Abort(txn.get());
      txn.reset();
    }
  }

  ~ScopedTxnAbortGuard() noexcept { CloseNow(); }
};

// Encodes one `MdlLockTarget` into its canonical `LockManager` key string.
std::string EncodeMdlKeyForTarget(const MdlLockTarget& target) {
  const std::string_view sch = target.schema.empty()
                                   ? std::string_view{Catalog::kDefaultSchema}
                                   : std::string_view{target.schema};
  switch (target.domain) {
    case MdlObjectDomain::SCHEMA:
      return LockManager::EncodeSchemaMdlKey(sch);
    case MdlObjectDomain::TABLE:
      return LockManager::EncodeTableMdlKey(sch, target.name);
    case MdlObjectDomain::INDEX:
      return LockManager::EncodeIndexMdlKey(sch, target.name);
    case MdlObjectDomain::SEQUENCE:
      return LockManager::EncodeSequenceMdlKey(sch, target.name);
    case MdlObjectDomain::TYPE:
      return LockManager::EncodeTypeMdlKey(sch, target.name);
    case MdlObjectDomain::STATISTIC:
      return LockManager::EncodeStatisticMdlKey(sch, target.name);
  }
  return LockManager::EncodeTableMdlKey(sch, target.name);
}

// Acquires MDL targets in canonical sorted `(domain, schema, name)` order.
Status AcquireCanonicalMdlTargets(LockManager& lock_mgr,
                                  std::vector<MdlLockTarget> targets,
                                  uint64_t owner_id, uint32_t session_pid,
                                  bool non_blocking_mdl,
                                  uint64_t lock_timeout_ms,
                                  SessionActivity* activity) {
  std::sort(targets.begin(), targets.end(),
            [](const MdlLockTarget& a, const MdlLockTarget& b) {
              if (a.domain != b.domain) {
                return static_cast<uint8_t>(a.domain) <
                       static_cast<uint8_t>(b.domain);
              }
              if (a.schema != b.schema) {
                return a.schema < b.schema;
              }
              return a.name < b.name;
            });

  // Coalesce duplicate targets, promoting to the stronger lock mode.
  std::vector<MdlLockTarget> dedup;
  dedup.reserve(targets.size());
  for (MdlLockTarget& t : targets) {
    if (!dedup.empty() && dedup.back().domain == t.domain &&
        dedup.back().schema == t.schema && dedup.back().name == t.name) {
      if (static_cast<uint8_t>(t.mode) >
          static_cast<uint8_t>(dedup.back().mode)) {
        dedup.back().mode = t.mode;
      }
      continue;
    }
    dedup.push_back(std::move(t));
  }

  const LockWaitPolicy policy =
      non_blocking_mdl ? LockWaitPolicy::NOWAIT : LockWaitPolicy::BLOCK;

  for (const MdlLockTarget& target : dedup) {
    const std::string key = EncodeMdlKeyForTarget(target);
    auto acq = lock_mgr.Acquire(owner_id, session_pid, /*table_id=*/0, key,
                                target.mode, policy, activity, lock_timeout_ms,
                                target.kind);
    if (!acq.ok()) {
      return acq.status();
    }
  }
  return Status::Ok();
}

// Builds canonical Phase-1 MDL targets (`SCHEMA(AS)` + `TABLE(child, SUE)`).
std::vector<MdlLockTarget> BuildPhase1MdlTargets(
    const TableCatalogEntry& child) {
  return {
      MdlLockTarget{LockResourceKind::OBJECT, child.schema_name, "",
                    RowLockMode::ACCESS_SHARE, MdlObjectDomain::SCHEMA},
      MdlLockTarget{LockResourceKind::RELATION, child.schema_name,
                    child.table_name, RowLockMode::SHARE_UPDATE_EXCLUSIVE,
                    MdlObjectDomain::TABLE},
  };
}

// Builds canonical Phase-2 MDL targets (`SCHEMA(AS)` + `TABLE(parent, SUE)` +
// `TABLE(child, AE)`).
std::vector<MdlLockTarget> BuildPhase2MdlTargets(
    const TableCatalogEntry& parent, const TableCatalogEntry& child) {
  std::vector<MdlLockTarget> targets;
  targets.reserve(4);
  targets.emplace_back(LockResourceKind::OBJECT, parent.schema_name, "",
                       RowLockMode::ACCESS_SHARE, MdlObjectDomain::SCHEMA);
  if (child.schema_name != parent.schema_name) {
    targets.emplace_back(LockResourceKind::OBJECT, child.schema_name, "",
                         RowLockMode::ACCESS_SHARE, MdlObjectDomain::SCHEMA);
  }
  targets.emplace_back(LockResourceKind::RELATION, parent.schema_name,
                       parent.table_name, RowLockMode::SHARE_UPDATE_EXCLUSIVE,
                       MdlObjectDomain::TABLE);
  targets.emplace_back(LockResourceKind::RELATION, child.schema_name,
                       child.table_name, RowLockMode::ACCESS_EXCLUSIVE,
                       MdlObjectDomain::TABLE);
  return targets;
}

// Builds `[0x01[sid], upper(0x01[sid]))` and `[0x04[sid], upper(0x04[sid]))`
// deferred-drop ranges for a replaced physical table storage generation.
std::vector<std::pair<std::string, std::string>> BuildOldStorageDropRanges(
    uint32_t old_storage_id) {
  const std::string data_prefix = KeyCodec::EncodeTablePrefix(old_storage_id);
  const std::string blob_prefix =
      KeyCodec::EncodeBlobTablePrefix(old_storage_id);
  return {
      {data_prefix, KeyCodec::PrefixUpperBound(data_prefix)},
      {blob_prefix, KeyCodec::PrefixUpperBound(blob_prefix)},
  };
}

// Builds a `StagedPaxSegmentOp` (`PaxLedgerOpKind::REGISTER_SEGMENT`) from one
// Phase-1 `BuiltColdSegment`.
StagedPaxSegmentOp BuildRegisterSegmentOp(const TableCatalogEntry& table,
                                          uint32_t new_storage_id,
                                          uint64_t artifact_id,
                                          const BuiltColdSegment& built) {
  StagedPaxSegmentOp op;
  op.op = PaxLedgerOpKind::REGISTER_SEGMENT;
  op.artifact_id = artifact_id;
  op.segment_id = built.segment_id;
  op.table_id = table.table_id;
  op.storage_id = new_storage_id;
  op.pax_filename = built.pax_filename;
  op.staging_file_path = built.full_path;
  op.row_count = built.meta.total_rows;
  op.file_size_bytes = built.meta.file_size_bytes;
  op.is_sorted = built.meta.is_sorted;
  op.uses_ledger_commit_ts = true;
  op.order_by_col_id = built.meta.order_by_col_id;
  op.min_order_key = built.meta.min_order_key;
  op.max_order_key = built.meta.max_order_key;
  op.schema_version = table.schema_version;
  return op;
}

// Re-encodes one live `RowCodec` payload targeting `new_storage_id` whenever
// the source row contains external `cf_blob` TOAST pointers (so retiring
// `0x04[old_storage_id]` never leaves dangling pointers in `S_patch` or
// `S_hot`). Fast-paths with zero decode/encode when `!HasToastMeta(raw_val)`.
Status ReencodeTailRowForTargetStorage(
    const TableCatalogEntry& table, uint32_t new_storage_id,
    std::string_view raw_val, uint64_t delta_commit_ts, RocksEngine* engine,
    Transaction* switch_txn, std::string* out_encoded_row,
    uint64_t* out_blob_bytes = nullptr) {
  if (!RowCodec::HasToastMeta(raw_val)) {
    out_encoded_row->assign(raw_val);
    return Status::Ok();
  }

  SnapshotToastResolver resolver(engine, delta_commit_ts, kOltpScanReadOptions);
  auto decoded_res = DecodeFullTableRow(table, raw_val, &resolver);
  if (!decoded_res.ok()) {
    return decoded_res.status();
  }

  std::vector<uint32_t> col_ids;
  col_ids.reserve(table.columns.size());
  for (const ColumnDef& col : table.columns) {
    col_ids.push_back(col.col_id);
  }

  auto enc_res = ToastCodec::EncodeRowWithToast(
      table.schema_version, new_storage_id, col_ids, decoded_res.value(),
      table.toast_options, engine);
  if (!enc_res.ok()) {
    return enc_res.status();
  }

  for (auto& [blob_key, blob_payload] : enc_res.value().new_blobs) {
    if (out_blob_bytes != nullptr) {
      *out_blob_bytes += blob_key.size() + blob_payload.size();
    }
    if (Status st = switch_txn->BufferPut(blob_key, std::move(blob_payload),
                                          WriteIntent::INSERT);
        !st.ok()) {
      return st;
    }
  }
  *out_encoded_row = std::move(enc_res.value().encoded_row);
  return Status::Ok();
}

// Returns true iff `child_v2` preserved all Phase-1 structural invariants so
// Phase-1's pre-built segments or pre-populated `S_hot` remain valid.
bool PreconditionsUnchangedBetweenPhases(const TableCatalogEntry& v1,
                                         const TableCatalogEntry& v2) noexcept {
  if (v2.parent_table_id != v1.parent_table_id ||
      v2.EffectiveColumnarMode() != v1.EffectiveColumnarMode() ||
      v2.storage_tier != v1.storage_tier ||
      v2.effective_storage_id() != v1.effective_storage_id() ||
      v2.schema_version != v1.schema_version ||
      v2.pax_ledger_artifact_id != v1.pax_ledger_artifact_id ||
      v2.indexes.size() != v1.indexes.size()) {
    return false;
  }

  const bool has_spec1 = v1.columnar_replica.has_value();
  const bool has_spec2 = v2.columnar_replica.has_value();
  if (has_spec1 != has_spec2) {
    return false;
  }
  if (has_spec1) {
    const ColumnarReplicaSpec& s1 = *v1.columnar_replica;
    const ColumnarReplicaSpec& s2 = *v2.columnar_replica;
    if (s1.compression != s2.compression ||
        s1.row_group_target_rows != s2.row_group_target_rows ||
        s1.order_by_col_ids != s2.order_by_col_ids ||
        s1.order_by_desc != s2.order_by_desc) {
      return false;
    }
  }
  return true;
}

// Returns true iff active cold `.pax` segments do not satisfy the table's
// current `columnar_order_by` specification (e.g., after an online `ALTER TABLE
// ... SET (columnar_order_by = ...)` metadata change).
bool ColdSegmentsHaveStaleOrderBy(
    const TableCatalogEntry& table,
    std::span<const PaxLedgerEntry> active_segments) noexcept {
  if (active_segments.empty() || !table.columnar_replica.has_value() ||
      table.columnar_replica->order_by_col_ids.empty()) {
    return false;
  }
  const uint32_t want_col_id = table.columnar_replica->order_by_col_ids[0];
  for (const PaxLedgerEntry& seg : active_segments) {
    if (!seg.is_sorted || seg.order_by_col_id != want_col_id) {
      return true;
    }
  }
  return false;
}

// Returns true iff `0x01[patch_storage_id]` has at least one visible committed
// key at `read_ts` (O(1) single-seek check).
Result<bool> HasAnyPatchRowAtTimestamp(RocksEngine* engine,
                                       uint32_t patch_storage_id,
                                       uint64_t read_ts) {
  const std::string prefix = KeyCodec::EncodeTablePrefix(patch_storage_id);
  const std::string end_key = KeyCodec::PrefixUpperBound(prefix);
  auto iter = engine->NewStorageIterator(prefix, read_ts, prefix, end_key,
                                         kOltpScanReadOptions,
                                         ScanDirection::FORWARD);
  if (iter == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "TieredStorageManager: failed to open S_patch existence iterator");
  }
  iter->Seek(prefix);
  if (!iter->status().ok()) {
    return iter->status();
  }
  return iter->Valid() && iter->Key().starts_with(prefix);
}

// Deletes a staged `S_hot` prefix (`0x01[S_hot]` + `0x04[S_hot]`) and its
// crash marker `cf_sys["thaw_staging:<S_hot>"]` after an aborted/retried
// Phase-1 thaw.
void CleanupAbortedThawStaging(RocksEngine* engine, uint32_t s_hot,
                               uint64_t delete_ts, bool sync_wal) noexcept {
  if (engine == nullptr || s_hot == 0) {
    return;
  }
  const std::string data_prefix = KeyCodec::EncodeTablePrefix(s_hot);
  const std::string blob_prefix = KeyCodec::EncodeBlobTablePrefix(s_hot);
  StorageWriteBatch batch = engine->NewWriteBatch();
  batch.DeleteRangeUdt(data_prefix, KeyCodec::PrefixUpperBound(data_prefix),
                       delete_ts);
  batch.DeleteRangeUdt(blob_prefix, KeyCodec::PrefixUpperBound(blob_prefix),
                       delete_ts);
  batch.DeleteSys(std::string(Catalog::kThawStagingKeyPrefix) +
                  std::to_string(s_hot));
  if (engine->WriteBatch(&batch, sync_wal).ok()) {
    engine->NotifyDataRangeDeleted();
  }
}

// Prunes historical `storage_history` entries already below `FullHistoryTsLow`
// and appends `old_storage_id` for commit-time timestamp stamping.
void AppendReplacedStorageGeneration(TableCatalogEntry* updated,
                                     uint32_t old_storage_id,
                                     uint64_t gc_ts_low) {
  std::erase_if(updated->storage_history,
                [gc_ts_low](const StorageGenerationEntry& gen) {
                  return !gen.pending_commit_ts_stamp &&
                         gen.replaced_commit_ts <= gc_ts_low;
                });
  updated->storage_history.push_back(StorageGenerationEntry{
      .storage_id = old_storage_id,
      .replaced_commit_ts = 0,
      .pending_commit_ts_stamp = true,
  });
}

}  // namespace

// =============================================================================
// 0. Test-Only Deterministic Phase-1 Complete Barrier Hook
// =============================================================================

void TieredStorageManager::SetPhase1CompleteHookForTest(
    std::function<void(std::string_view op_name)> hook) {
  std::lock_guard<std::mutex> lock(test_hook_mu_);
  phase1_complete_hook_ = std::move(hook);
}

void TieredStorageManager::InvokePhase1CompleteHookIfSet(
    std::string_view op_name) const {
  std::function<void(std::string_view)> hook;
  {
    std::lock_guard<std::mutex> lock(test_hook_mu_);
    hook = phase1_complete_hook_;
  }
  if (hook) {
    hook(op_name);
  }
}

// =============================================================================
// 1. `SealPartitionToCold` (`HOT -> COLD`)
// =============================================================================

Result<TierTransitionResult> TieredStorageManager::SealPartitionToCold(
    uint32_t child_table_id, bool non_blocking_mdl, SessionActivity* activity,
    const std::atomic<bool>* stop_flag, uint64_t lock_timeout_ms,
    uint32_t session_pid) {
  if (db_ == nullptr || db_->catalog() == nullptr ||
      db_->txn_manager() == nullptr || db_->engine() == nullptr ||
      db_->columnar_manager() == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "TieredStorageManager::SealPartitionToCold: uninitialized Database");
  }

  Catalog* catalog = db_->catalog();
  TxnManager* txn_mgr = db_->txn_manager();
  RocksEngine* engine = db_->engine();
  ColumnarManager* col_mgr = db_->columnar_manager();
  LockManager& lock_mgr = *txn_mgr->lock_manager();

  auto check_cancelled = [&]() -> Status {
    if (stop_flag != nullptr && stop_flag->load(std::memory_order_acquire)) {
      return Status::Error(SqlState::QUERY_CANCELED,
                           "tiered seal operation cancelled");
    }
    if (activity != nullptr) {
      return activity->CheckCancelled();
    }
    return Status::Ok();
  };

  for (int attempt = 0; attempt < kMaxTierTransitionRetries; ++attempt) {
    if (Status st = check_cancelled(); !st.ok()) {
      return st;
    }

    auto peek_res = catalog->GetTableById(child_table_id);
    if (!peek_res.ok()) {
      return peek_res.status();
    }
    const std::shared_ptr<const TableCatalogEntry>& peek = peek_res.value();
    if (!peek->IsPartitionChild() ||
        peek->EffectiveColumnarMode() != ColumnarStorageMode::TIERED) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "columnar_tier can only be set on a child partition of a tiered "
          "partitioned table");
    }
    if (peek->storage_tier == PartitionStorageTier::COLD) {
      return TierTransitionResult{.transitioned = false};
    }
    if (!peek->indexes.empty()) {
      return Status::Errorf(
          SqlState::FEATURE_NOT_SUPPORTED,
          "cannot seal tiered partition \"{}\" with secondary or unique "
          "indexes",
          peek->table_name);
    }

    // -------------------------------------------------------------------------
    // Phase 1: Non-Blocking `.pax` Build (`SHARE_UPDATE_EXCLUSIVE` MDL)
    // -------------------------------------------------------------------------
    ScopedTxnAbortGuard pin_guard{txn_mgr, nullptr};
    std::shared_ptr<const TableCatalogEntry> child_v1;
    uint32_t s_old = 0;
    uint64_t artifact_id = 0;
    uint64_t t0 = 0;
    std::vector<BuiltColdSegment> built_segments;

    {
      const uint64_t p1_owner = txn_mgr->AllocateLockOwnerId();
      ScopedLockOwnerRelease p1_mdl{&lock_mgr, p1_owner};
      if (Status st = AcquireCanonicalMdlTargets(
              lock_mgr, BuildPhase1MdlTargets(*peek), p1_owner, session_pid,
              non_blocking_mdl, lock_timeout_ms, activity);
          !st.ok()) {
        return st;
      }

      // Open `pin_txn` BEFORE reading catalog & data so `OldestActiveReadTs <=
      // t0` stays pinned across BOTH Phase 1 AND Phase 2 tail replay!
      pin_guard.txn = txn_mgr->Begin(IsolationLevel::REPEATABLE_READ,
                                     AccessMode::READ_ONLY,
                                     /*deferrable=*/false, session_pid);
      if (pin_guard.txn == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "TieredStorageManager::SealPartitionToCold: failed to begin "
            "pin_txn");
      }
      t0 = pin_guard.txn->read_ts();

      auto v1_res = catalog->GetTableById(child_table_id);
      if (!v1_res.ok()) {
        return v1_res.status();
      }
      child_v1 = v1_res.value();
      if (child_v1->schema_name != peek->schema_name ||
          child_v1->table_name != peek->table_name) {
        continue;  // Renamed concurrently before MDL; retry.
      }
      if (!child_v1->IsPartitionChild() ||
          child_v1->EffectiveColumnarMode() != ColumnarStorageMode::TIERED) {
        return Status::Error(
            SqlState::INVALID_PARAMETER_VALUE,
            "columnar_tier can only be set on a child partition of a tiered "
            "partitioned table");
      }
      if (child_v1->storage_tier == PartitionStorageTier::COLD) {
        return TierTransitionResult{.transitioned = false};
      }
      if (!child_v1->indexes.empty()) {
        return Status::Errorf(
            SqlState::FEATURE_NOT_SUPPORTED,
            "cannot seal tiered partition \"{}\" with secondary or unique "
            "indexes",
            child_v1->table_name);
      }

      s_old = child_v1->effective_storage_id();
      artifact_id = child_v1->pax_ledger_artifact_id;
      if (artifact_id == 0) {
        auto aid_res = catalog->AllocateColumnarReplicaId();
        if (!aid_res.ok()) {
          return aid_res.status();
        }
        artifact_id = aid_res.value();
      }

      ColdSegmentBuildOptions build_opts;
      build_opts.stop_flag = stop_flag;
      build_opts.cancel_check = check_cancelled;

      auto built_res = col_mgr->BuildColdSegmentsFromRowStore(
          child_v1, s_old, artifact_id, t0, /*next_segment_id_io=*/nullptr,
          build_opts);
      if (!built_res.ok()) {
        return built_res.status();
      }
      built_segments = std::move(built_res).value();

      if (!built_segments.empty()) {
        if (Status sync_st =
                FsyncDirectoryBestEffort(col_mgr->ReplicaDirPath(artifact_id));
            !sync_st.ok()) {
          UnlinkBuiltSegments(built_segments);
          return sync_st;
        }
      }
    }  // Release Phase-1 MDL while keeping `pin_txn` alive!

    // Fault-injection point: simulate `SIGKILL` after Phase-1 `.pax` files are
    // durable on disk but BEFORE Phase-2 WAL switchover commits.
    MaybeTriggerTestCrashPoint("seal_phase1_before_commit");
    InvokePhase1CompleteHookIfSet("seal");

    // -------------------------------------------------------------------------
    // Phase 2: Brief Atomic Switchover (`ACCESS_EXCLUSIVE` MDL on child)
    // -------------------------------------------------------------------------
    auto parent_peek_res = catalog->GetTableById(child_v1->parent_table_id);
    if (!parent_peek_res.ok()) {
      UnlinkBuiltSegments(built_segments);
      return parent_peek_res.status();
    }
    const std::shared_ptr<const TableCatalogEntry>& parent_peek =
        parent_peek_res.value();

    ScopedTxnAbortGuard switch_guard{
        txn_mgr, txn_mgr->Begin(IsolationLevel::READ_COMMITTED,
                                AccessMode::READ_WRITE, /*deferrable=*/false,
                                session_pid)};
    if (switch_guard.txn == nullptr) {
      UnlinkBuiltSegments(built_segments);
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "TieredStorageManager::SealPartitionToCold: failed to begin "
          "switch_txn");
    }

    if (Status st = AcquireCanonicalMdlTargets(
            lock_mgr, BuildPhase2MdlTargets(*parent_peek, *child_v1),
            switch_guard.txn->txn_id(), session_pid, non_blocking_mdl,
            lock_timeout_ms, activity);
        !st.ok()) {
      UnlinkBuiltSegments(built_segments);
      return st;
    }

    // Re-verify parent & child identity and Phase-1 preconditions under AE MDL.
    auto v2_res = catalog->GetTableById(child_table_id);
    if (!v2_res.ok()) {
      UnlinkBuiltSegments(built_segments);
      return v2_res.status();
    }
    const std::shared_ptr<const TableCatalogEntry>& child_v2 = v2_res.value();
    auto parent_v2_res = catalog->GetTableById(child_v2->parent_table_id);
    if (!parent_v2_res.ok()) {
      UnlinkBuiltSegments(built_segments);
      return parent_v2_res.status();
    }
    if (child_v2->storage_tier == PartitionStorageTier::COLD) {
      UnlinkBuiltSegments(built_segments);
      return TierTransitionResult{.transitioned = false};
    }
    if (parent_v2_res.value()->schema_name != parent_peek->schema_name ||
        parent_v2_res.value()->table_name != parent_peek->table_name ||
        child_v2->schema_name != child_v1->schema_name ||
        child_v2->table_name != child_v1->table_name ||
        !PreconditionsUnchangedBetweenPhases(*child_v1, *child_v2)) {
      UnlinkBuiltSegments(built_segments);
      continue;  // Concurrent DDL changed schema/options; retry cleanly.
    }

    auto s_patch_res = catalog->AllocateStorageId();
    if (!s_patch_res.ok()) {
      UnlinkBuiltSegments(built_segments);
      return s_patch_res.status();
    }
    const uint32_t s_patch = s_patch_res.value();

    // Replay all committed deltas on `0x01[S_old]` in `(t0, switch_ts]` into
    // `S_patch` while `pin_txn` guarantees `FullHistoryTsLow() <= t0`.
    const uint64_t switch_ts = txn_mgr->CurrentTimestamp();
    uint64_t tail_deltas_replayed = 0;
    uint64_t tail_patch_bytes = 0;
    if (switch_ts > t0) {
      const std::string old_prefix = KeyCodec::EncodeTablePrefix(s_old);
      const std::string old_end = KeyCodec::PrefixUpperBound(old_prefix);
      const std::string new_prefix = KeyCodec::EncodeTablePrefix(s_patch);

      Status replay_st = engine->ForEachRawDataDeltaInRange(
          old_prefix, old_end, t0 + 1, switch_ts,
          [&](std::string_view logical_key, uint64_t delta_commit_ts,
              bool is_delete, std::string_view value) -> Status {
            if (logical_key.size() <= kTableKeyPrefixBytes) {
              return Status::Ok();
            }
            const std::string_view pk_suffix =
                logical_key.substr(kTableKeyPrefixBytes);
            std::string patch_key;
            patch_key.reserve(new_prefix.size() + pk_suffix.size());
            patch_key.append(new_prefix);
            patch_key.append(pk_suffix);

            if (is_delete) {
              const std::string_view tomb = RowCodec::ColdPatchTombstoneView();
              tail_patch_bytes += patch_key.size() + tomb.size();
              ++tail_deltas_replayed;
              return switch_guard.txn->BufferPut(patch_key, std::string(tomb),
                                                 WriteIntent::UPDATE_OR_DELETE);
            }

            std::string encoded_row;
            if (Status enc_st = ReencodeTailRowForTargetStorage(
                    *child_v2, s_patch, value, delta_commit_ts, engine,
                    switch_guard.txn.get(), &encoded_row, &tail_patch_bytes);
                !enc_st.ok()) {
              return enc_st;
            }
            tail_patch_bytes += patch_key.size() + encoded_row.size();
            ++tail_deltas_replayed;
            // Use `WriteIntent::UPDATE_OR_DELETE` (not `INSERT`) so
            // `StageAndValidateTxnWrites` records `net_row_delta = 0`: the
            // original concurrent transaction already accounted for its row
            // delta against the previous storage generation.
            return switch_guard.txn->BufferPut(patch_key,
                                               std::move(encoded_row),
                                               WriteIntent::UPDATE_OR_DELETE);
          });
      if (!replay_st.ok()) {
        UnlinkBuiltSegments(built_segments);
        return replay_st;
      }
      if (tail_deltas_replayed > 0) {
        if (Status st = switch_guard.txn->CommitStatement(); !st.ok()) {
          UnlinkBuiltSegments(built_segments);
          return st;
        }
      }
    }

    // Abort `pin_txn` strictly AFTER tail replay completes and BEFORE
    // committing `switch_txn`.
    pin_guard.CloseNow();

    // Stage ledger registrations, `TableCatalogEntry` update, `DeferredDrop` of
    // `S_old` + any retired hot replica in ONE atomic barrier transaction.
    uint64_t total_rows_sealed = 0;
    for (const BuiltColdSegment& seg : built_segments) {
      total_rows_sealed += seg.meta.total_rows;
      switch_guard.txn->ddl_journal().RecordPaxSegmentOp(
          BuildRegisterSegmentOp(*child_v2, s_patch, artifact_id, seg));
    }

    TableCatalogEntry updated = *child_v2;
    updated.storage_tier = PartitionStorageTier::COLD;
    updated.storage_id = s_patch;
    updated.pax_ledger_artifact_id = artifact_id;
    AppendReplacedStorageGeneration(&updated, s_old,
                                    engine->FullHistoryTsLow());

    TableOverlayMutationFlags mut_flags;
    mut_flags.replica_only = false;  // Bump `schema_epoch` to fence writers.
    if (updated.columnar_replica.has_value() &&
        updated.columnar_replica->replica_id != 0) {
      const uint64_t old_hot_rid = updated.columnar_replica->replica_id;
      mut_flags.retired_sidecars.push_back(
          RetiredSidecarArtifact{SidecarKind::COLUMNAR_REPLICA, old_hot_rid});
      updated.columnar_replica->replica_id = 0;
      updated.columnar_replica->state = ColumnarReplicaState::BACKFILLING;
    }

    if (Status st = catalog->StageTableMutationInTxn(
            switch_guard.txn.get(),
            std::make_shared<const TableCatalogEntry>(std::move(updated)),
            mut_flags);
        !st.ok()) {
      UnlinkBuiltSegments(built_segments);
      return st;
    }

    switch_guard.txn->ddl_journal().RecordDeferredDrop(
        BuildOldStorageDropRanges(s_old), /*dropped_committed_table_id=*/0);
    switch_guard.txn->RecordStorageTableMapping(s_patch, child_table_id);

    // Sample pre-swap cold-patch counters while `ACCESS_EXCLUSIVE` MDL still
    // fences all concurrent writers so post-commit saturating subtraction never
    // clobbers newly committed writes on `s_patch`.
    const auto [pre_patch_writes, pre_patch_bytes] =
        catalog->GetColdPatchCounters(child_table_id);

    const Status commit_st = txn_mgr->Commit(switch_guard.txn.get(), catalog);
    if (!commit_st.ok()) {
      // `TxnManager::Commit` / `~Transaction` unlinks `staging_file_path`
      // strictly when `!pax_submitted_to_wal_` (never unlinking WAL-submitted
      // segments).
      switch_guard.txn.reset();
      return commit_st;
    }
    switch_guard.txn.reset();

    catalog->SubtractColdPatchCounters(child_table_id, pre_patch_writes,
                                       pre_patch_bytes);

    RSQL_LOG(AUDIT, INFO, "partition_tiered_sealed",
             KV("table_id", child_table_id), KV("table", child_v2->table_name),
             KV("old_storage_id", s_old), KV("new_storage_id", s_patch),
             KV("artifact_id", artifact_id),
             KV("segments", built_segments.size()),
             KV("rows", total_rows_sealed),
             KV("tail_deltas", tail_deltas_replayed));

    return TierTransitionResult{
        .transitioned = true,
        .segments_written = built_segments.size(),
        .rows_processed = total_rows_sealed,
        .tail_deltas_replayed = tail_deltas_replayed,
        .old_storage_id = s_old,
        .new_storage_id = s_patch,
    };
  }

  return Status::Error(
      SqlState::SERIALIZATION_FAILURE,
      "TieredStorageManager::SealPartitionToCold exceeded max retries due to "
      "concurrent DDL");
}

// =============================================================================
// 2. `CompactColdPartitionPatches` (`COLD -> COLD` Patch Re-Compaction)
// =============================================================================

Result<TierTransitionResult> TieredStorageManager::CompactColdPartitionPatches(
    uint32_t child_table_id, bool force_if_any_patch_or_stale_order,
    bool non_blocking_mdl, SessionActivity* activity,
    const std::atomic<bool>* stop_flag, uint64_t lock_timeout_ms,
    uint32_t session_pid) {
  if (db_ == nullptr || db_->catalog() == nullptr ||
      db_->txn_manager() == nullptr || db_->engine() == nullptr ||
      db_->columnar_manager() == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "TieredStorageManager::CompactColdPartitionPatches: uninitialized "
        "Database");
  }

  Catalog* catalog = db_->catalog();
  TxnManager* txn_mgr = db_->txn_manager();
  RocksEngine* engine = db_->engine();
  ColumnarManager* col_mgr = db_->columnar_manager();
  PaxSegmentLedger* ledger = catalog->pax_segment_ledger();
  LockManager& lock_mgr = *txn_mgr->lock_manager();
  if (ledger == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "TieredStorageManager::CompactColdPartitionPatches: null ledger");
  }

  auto check_cancelled = [&]() -> Status {
    if (stop_flag != nullptr && stop_flag->load(std::memory_order_acquire)) {
      return Status::Error(SqlState::QUERY_CANCELED,
                           "tiered cold patch compaction cancelled");
    }
    if (activity != nullptr) {
      return activity->CheckCancelled();
    }
    return Status::Ok();
  };

  for (int attempt = 0; attempt < kMaxTierTransitionRetries; ++attempt) {
    if (Status st = check_cancelled(); !st.ok()) {
      return st;
    }

    auto peek_res = catalog->GetTableById(child_table_id);
    if (!peek_res.ok()) {
      return peek_res.status();
    }
    const std::shared_ptr<const TableCatalogEntry>& peek = peek_res.value();
    if (!peek->IsTieredCold() || peek->pax_ledger_artifact_id == 0) {
      return TierTransitionResult{.transitioned = false};
    }

    // Quick O(1) eligibility check when invoked from background threshold mode.
    if (!force_if_any_patch_or_stale_order) {
      const auto [patch_writes, patch_bytes] =
          catalog->GetColdPatchCounters(child_table_id);
      const uint64_t thresh_rows = db_->tiered_patch_compact_rows();
      const uint64_t thresh_bytes = db_->tiered_patch_compact_bytes();
      bool eligible =
          (patch_writes >= thresh_rows) || (patch_bytes >= thresh_bytes);
      if (!eligible) {
        const std::string pfx =
            KeyCodec::EncodeTablePrefix(peek->effective_storage_id());
        const std::pair<std::string, std::string> range{
            pfx, KeyCodec::PrefixUpperBound(pfx)};
        const uint64_t approx_bytes =
            engine->EstimateRangesApproximateBytes({&range, 1});
        eligible = (approx_bytes >= thresh_bytes);
      }
      if (!eligible) {
        return TierTransitionResult{.transitioned = false};
      }
    }

    // -------------------------------------------------------------------------
    // Phase 1: Non-Blocking Merged `.pax` Build (`SHARE_UPDATE_EXCLUSIVE` MDL)
    // -------------------------------------------------------------------------
    ScopedTxnAbortGuard pin_guard{txn_mgr, nullptr};
    std::shared_ptr<const TableCatalogEntry> child_v1;
    uint32_t s_patch_old = 0;
    uint64_t artifact_id = 0;
    uint64_t t0 = 0;
    std::vector<PaxLedgerEntry> old_segments;
    std::vector<BuiltColdSegment> built_segments;

    {
      const uint64_t p1_owner = txn_mgr->AllocateLockOwnerId();
      ScopedLockOwnerRelease p1_mdl{&lock_mgr, p1_owner};
      if (Status st = AcquireCanonicalMdlTargets(
              lock_mgr, BuildPhase1MdlTargets(*peek), p1_owner, session_pid,
              non_blocking_mdl, lock_timeout_ms, activity);
          !st.ok()) {
        return st;
      }

      // Sample counters BEFORE opening `pin_txn` (`t0`) so if `S_patch_old` is
      // empty at `t0`, saturating subtraction never wipes concurrent writes
      // committed strictly after `t0`.
      const auto [pre_t0_writes, pre_t0_bytes] =
          catalog->GetColdPatchCounters(child_table_id);

      pin_guard.txn = txn_mgr->Begin(IsolationLevel::REPEATABLE_READ,
                                     AccessMode::READ_ONLY,
                                     /*deferrable=*/false, session_pid);
      if (pin_guard.txn == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "TieredStorageManager::CompactColdPartitionPatches: failed to "
            "begin pin_txn");
      }
      t0 = pin_guard.txn->read_ts();

      auto v1_res = catalog->GetTableById(child_table_id);
      if (!v1_res.ok()) {
        return v1_res.status();
      }
      child_v1 = v1_res.value();
      if (child_v1->schema_name != peek->schema_name ||
          child_v1->table_name != peek->table_name) {
        continue;
      }
      if (!child_v1->IsTieredCold() || child_v1->pax_ledger_artifact_id == 0) {
        return TierTransitionResult{.transitioned = false};
      }

      s_patch_old = child_v1->effective_storage_id();
      artifact_id = child_v1->pax_ledger_artifact_id;
      old_segments = ledger->GetActiveSegments(artifact_id, t0);

      auto has_patch_res = HasAnyPatchRowAtTimestamp(engine, s_patch_old, t0);
      if (!has_patch_res.ok()) {
        return has_patch_res.status();
      }
      const bool stale_order =
          ColdSegmentsHaveStaleOrderBy(*child_v1, old_segments);
      if (!has_patch_res.value() && !stale_order) {
        catalog->SubtractColdPatchCounters(child_table_id, pre_t0_writes,
                                           pre_t0_bytes);
        return TierTransitionResult{.transitioned = false};
      }

      ColdSegmentBuildOptions build_opts;
      build_opts.stop_flag = stop_flag;
      build_opts.cancel_check = check_cancelled;

      auto built_res = col_mgr->BuildColdSegmentsFromColdMerged(
          child_v1, s_patch_old, artifact_id, t0,
          /*next_segment_id_io=*/nullptr, build_opts);
      if (!built_res.ok()) {
        return built_res.status();
      }
      built_segments = std::move(built_res).value();

      if (!built_segments.empty()) {
        if (Status sync_st =
                FsyncDirectoryBestEffort(col_mgr->ReplicaDirPath(artifact_id));
            !sync_st.ok()) {
          UnlinkBuiltSegments(built_segments);
          return sync_st;
        }
      }
    }  // Release Phase-1 MDL while keeping `pin_txn` alive!

    InvokePhase1CompleteHookIfSet("compact");

    // -------------------------------------------------------------------------
    // Phase 2: Brief Atomic Switchover (`ACCESS_EXCLUSIVE` MDL)
    // -------------------------------------------------------------------------
    auto parent_peek_res = catalog->GetTableById(child_v1->parent_table_id);
    if (!parent_peek_res.ok()) {
      UnlinkBuiltSegments(built_segments);
      return parent_peek_res.status();
    }
    const std::shared_ptr<const TableCatalogEntry>& parent_peek =
        parent_peek_res.value();

    ScopedTxnAbortGuard switch_guard{
        txn_mgr, txn_mgr->Begin(IsolationLevel::READ_COMMITTED,
                                AccessMode::READ_WRITE, /*deferrable=*/false,
                                session_pid)};
    if (switch_guard.txn == nullptr) {
      UnlinkBuiltSegments(built_segments);
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "TieredStorageManager::CompactColdPartitionPatches: failed to begin "
          "switch_txn");
    }

    if (Status st = AcquireCanonicalMdlTargets(
            lock_mgr, BuildPhase2MdlTargets(*parent_peek, *child_v1),
            switch_guard.txn->txn_id(), session_pid, non_blocking_mdl,
            lock_timeout_ms, activity);
        !st.ok()) {
      UnlinkBuiltSegments(built_segments);
      return st;
    }

    auto v2_res = catalog->GetTableById(child_table_id);
    if (!v2_res.ok()) {
      UnlinkBuiltSegments(built_segments);
      return v2_res.status();
    }
    const std::shared_ptr<const TableCatalogEntry>& child_v2 = v2_res.value();
    auto parent_v2_res = catalog->GetTableById(child_v2->parent_table_id);
    if (!parent_v2_res.ok()) {
      UnlinkBuiltSegments(built_segments);
      return parent_v2_res.status();
    }
    if (!child_v2->IsTieredCold()) {
      UnlinkBuiltSegments(built_segments);
      return TierTransitionResult{.transitioned = false};
    }

    const uint64_t switch_ts = txn_mgr->CurrentTimestamp();
    const std::vector<PaxLedgerEntry> live_segments_v2 =
        ledger->GetActiveSegments(artifact_id, switch_ts);
    auto seg_ids_match = [&]() -> bool {
      if (live_segments_v2.size() != old_segments.size()) {
        return false;
      }
      for (size_t i = 0; i < old_segments.size(); ++i) {
        if (live_segments_v2[i].segment_id != old_segments[i].segment_id) {
          return false;
        }
      }
      return true;
    };

    if (parent_v2_res.value()->schema_name != parent_peek->schema_name ||
        parent_v2_res.value()->table_name != parent_peek->table_name ||
        child_v2->schema_name != child_v1->schema_name ||
        child_v2->table_name != child_v1->table_name ||
        !PreconditionsUnchangedBetweenPhases(*child_v1, *child_v2) ||
        !seg_ids_match()) {
      UnlinkBuiltSegments(built_segments);
      continue;
    }

    auto s_patch_new_res = catalog->AllocateStorageId();
    if (!s_patch_new_res.ok()) {
      UnlinkBuiltSegments(built_segments);
      return s_patch_new_res.status();
    }
    const uint32_t s_patch_new = s_patch_new_res.value();

    // Replay tail deltas written to `S_patch_old` in `(t0, switch_ts]` into
    // `S_patch_new` (preserving both live puts with re-toasted blobs and
    // `{0x00, 0x00}` cold tombstones!).
    uint64_t tail_deltas_replayed = 0;
    uint64_t tail_patch_bytes = 0;
    if (switch_ts > t0) {
      const std::string old_prefix = KeyCodec::EncodeTablePrefix(s_patch_old);
      const std::string old_end = KeyCodec::PrefixUpperBound(old_prefix);
      const std::string new_prefix = KeyCodec::EncodeTablePrefix(s_patch_new);

      Status replay_st = engine->ForEachRawDataDeltaInRange(
          old_prefix, old_end, t0 + 1, switch_ts,
          [&](std::string_view logical_key, uint64_t delta_commit_ts,
              bool is_delete, std::string_view value) -> Status {
            if (logical_key.size() <= kTableKeyPrefixBytes) {
              return Status::Ok();
            }
            const std::string_view pk_suffix =
                logical_key.substr(kTableKeyPrefixBytes);
            std::string patch_key;
            patch_key.reserve(new_prefix.size() + pk_suffix.size());
            patch_key.append(new_prefix);
            patch_key.append(pk_suffix);

            if (is_delete || RowCodec::IsColdPatchTombstone(value)) {
              const std::string_view tomb = RowCodec::ColdPatchTombstoneView();
              tail_patch_bytes += patch_key.size() + tomb.size();
              ++tail_deltas_replayed;
              return switch_guard.txn->BufferPut(patch_key, std::string(tomb),
                                                 WriteIntent::UPDATE_OR_DELETE);
            }

            std::string encoded_row;
            if (Status enc_st = ReencodeTailRowForTargetStorage(
                    *child_v2, s_patch_new, value, delta_commit_ts, engine,
                    switch_guard.txn.get(), &encoded_row, &tail_patch_bytes);
                !enc_st.ok()) {
              return enc_st;
            }
            tail_patch_bytes += patch_key.size() + encoded_row.size();
            ++tail_deltas_replayed;
            // Use `WriteIntent::UPDATE_OR_DELETE` (not `INSERT`) so
            // `StageAndValidateTxnWrites` records `net_row_delta = 0`: the
            // original concurrent transaction already accounted for its row
            // delta against the previous storage generation.
            return switch_guard.txn->BufferPut(patch_key,
                                               std::move(encoded_row),
                                               WriteIntent::UPDATE_OR_DELETE);
          });
      if (!replay_st.ok()) {
        UnlinkBuiltSegments(built_segments);
        return replay_st;
      }
      if (tail_deltas_replayed > 0) {
        if (Status st = switch_guard.txn->CommitStatement(); !st.ok()) {
          UnlinkBuiltSegments(built_segments);
          return st;
        }
      }
    }

    // Abort `pin_txn` strictly AFTER tail replay and BEFORE Phase-2 commit.
    pin_guard.CloseNow();

    // Stage atomic `RETIRE_SEGMENT` for all `old_segments` + `REGISTER_SEGMENT`
    // for all `built_segments` + `storage_id = s_patch_new` + `DeferredDrop`.
    for (const PaxLedgerEntry& old_seg : old_segments) {
      StagedPaxSegmentOp retire_op;
      retire_op.op = PaxLedgerOpKind::RETIRE_SEGMENT;
      retire_op.artifact_id = old_seg.artifact_id;
      retire_op.segment_id = old_seg.segment_id;
      retire_op.table_id = old_seg.table_id;
      retire_op.storage_id = old_seg.storage_id;
      retire_op.pax_filename = old_seg.pax_filename;
      switch_guard.txn->ddl_journal().RecordPaxSegmentOp(std::move(retire_op));
    }

    uint64_t total_rows_compacted = 0;
    for (const BuiltColdSegment& seg : built_segments) {
      total_rows_compacted += seg.meta.total_rows;
      switch_guard.txn->ddl_journal().RecordPaxSegmentOp(
          BuildRegisterSegmentOp(*child_v2, s_patch_new, artifact_id, seg));
    }

    TableCatalogEntry updated = *child_v2;
    updated.storage_id = s_patch_new;
    AppendReplacedStorageGeneration(&updated, s_patch_old,
                                    engine->FullHistoryTsLow());

    TableOverlayMutationFlags mut_flags;
    mut_flags.replica_only = false;  // Bump `schema_epoch` to fence writers.
    if (Status st = catalog->StageTableMutationInTxn(
            switch_guard.txn.get(),
            std::make_shared<const TableCatalogEntry>(std::move(updated)),
            mut_flags);
        !st.ok()) {
      UnlinkBuiltSegments(built_segments);
      return st;
    }

    switch_guard.txn->ddl_journal().RecordDeferredDrop(
        BuildOldStorageDropRanges(s_patch_old),
        /*dropped_committed_table_id=*/0);
    switch_guard.txn->RecordStorageTableMapping(s_patch_new, child_table_id);

    const auto [pre_patch_writes, pre_patch_bytes] =
        catalog->GetColdPatchCounters(child_table_id);

    const Status commit_st = txn_mgr->Commit(switch_guard.txn.get(), catalog);
    if (!commit_st.ok()) {
      // `TxnManager::Commit` / `~Transaction` unlinks `staging_file_path`
      // strictly when `!pax_submitted_to_wal_` (never unlinking WAL-submitted
      // segments).
      switch_guard.txn.reset();
      return commit_st;
    }
    switch_guard.txn.reset();

    catalog->SubtractColdPatchCounters(child_table_id, pre_patch_writes,
                                       pre_patch_bytes);

    RSQL_LOG(AUDIT, INFO, "partition_tiered_patch_compacted",
             KV("table_id", child_table_id), KV("table", child_v2->table_name),
             KV("old_storage_id", s_patch_old),
             KV("new_storage_id", s_patch_new),
             KV("retired_segments", old_segments.size()),
             KV("new_segments", built_segments.size()),
             KV("rows", total_rows_compacted),
             KV("tail_deltas", tail_deltas_replayed));

    return TierTransitionResult{
        .transitioned = true,
        .segments_written = built_segments.size(),
        .rows_processed = total_rows_compacted,
        .tail_deltas_replayed = tail_deltas_replayed,
        .old_storage_id = s_patch_old,
        .new_storage_id = s_patch_new,
    };
  }

  return Status::Error(
      SqlState::SERIALIZATION_FAILURE,
      "TieredStorageManager::CompactColdPartitionPatches exceeded max retries");
}

// =============================================================================
// 3. `ThawPartitionToHot` (`COLD -> HOT`)
// =============================================================================

Result<TierTransitionResult> TieredStorageManager::ThawPartitionToHot(
    uint32_t child_table_id, bool non_blocking_mdl, SessionActivity* activity,
    const std::atomic<bool>* stop_flag, uint64_t lock_timeout_ms,
    uint32_t session_pid) {
  if (db_ == nullptr || db_->catalog() == nullptr ||
      db_->txn_manager() == nullptr || db_->engine() == nullptr ||
      db_->columnar_manager() == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "TieredStorageManager::ThawPartitionToHot: uninitialized Database");
  }

  Catalog* catalog = db_->catalog();
  TxnManager* txn_mgr = db_->txn_manager();
  RocksEngine* engine = db_->engine();
  ColumnarManager* col_mgr = db_->columnar_manager();
  PaxSegmentLedger* ledger = catalog->pax_segment_ledger();
  LockManager& lock_mgr = *txn_mgr->lock_manager();
  if (ledger == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "TieredStorageManager::ThawPartitionToHot: null ledger");
  }

  auto check_cancelled = [&]() -> Status {
    if (stop_flag != nullptr && stop_flag->load(std::memory_order_acquire)) {
      return Status::Error(SqlState::QUERY_CANCELED,
                           "tiered thaw operation cancelled");
    }
    if (activity != nullptr) {
      return activity->CheckCancelled();
    }
    return Status::Ok();
  };

  for (int attempt = 0; attempt < kMaxTierTransitionRetries; ++attempt) {
    if (Status st = check_cancelled(); !st.ok()) {
      return st;
    }

    auto peek_res = catalog->GetTableById(child_table_id);
    if (!peek_res.ok()) {
      return peek_res.status();
    }
    const std::shared_ptr<const TableCatalogEntry>& peek = peek_res.value();
    if (!peek->IsPartitionChild() ||
        peek->EffectiveColumnarMode() != ColumnarStorageMode::TIERED) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "columnar_tier can only be set on a child partition of a tiered "
          "partitioned table");
    }
    if (peek->storage_tier == PartitionStorageTier::HOT) {
      return TierTransitionResult{.transitioned = false};
    }

    // -------------------------------------------------------------------------
    // Phase 1: Crash-Safe `S_hot` Pre-Population (`SHARE_UPDATE_EXCLUSIVE` MDL)
    // -------------------------------------------------------------------------
    ScopedTxnAbortGuard pin_guard{txn_mgr, nullptr};
    std::shared_ptr<const TableCatalogEntry> child_v1;
    uint32_t s_patch_old = 0;
    uint32_t s_hot = 0;
    uint64_t artifact_id = 0;
    uint64_t t0 = 0;
    uint64_t rows_thawed = 0;

    {
      const uint64_t p1_owner = txn_mgr->AllocateLockOwnerId();
      ScopedLockOwnerRelease p1_mdl{&lock_mgr, p1_owner};
      if (Status st = AcquireCanonicalMdlTargets(
              lock_mgr, BuildPhase1MdlTargets(*peek), p1_owner, session_pid,
              non_blocking_mdl, lock_timeout_ms, activity);
          !st.ok()) {
        return st;
      }

      // Open `pin_txn` BEFORE reading catalog/data AND BEFORE stamping `S_hot`
      // keys at `t0`, pinning `FullHistoryTsLow() <= t0` throughout Phase 1
      // and Phase 2 tail replay!
      pin_guard.txn = txn_mgr->Begin(IsolationLevel::REPEATABLE_READ,
                                     AccessMode::READ_ONLY,
                                     /*deferrable=*/false, session_pid);
      if (pin_guard.txn == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "TieredStorageManager::ThawPartitionToHot: failed to begin "
            "pin_txn");
      }
      t0 = pin_guard.txn->read_ts();

      auto v1_res = catalog->GetTableById(child_table_id);
      if (!v1_res.ok()) {
        return v1_res.status();
      }
      child_v1 = v1_res.value();
      if (child_v1->schema_name != peek->schema_name ||
          child_v1->table_name != peek->table_name) {
        continue;
      }
      if (!child_v1->IsPartitionChild() ||
          child_v1->EffectiveColumnarMode() != ColumnarStorageMode::TIERED) {
        return Status::Error(
            SqlState::INVALID_PARAMETER_VALUE,
            "columnar_tier can only be set on a child partition of a tiered "
            "partitioned table");
      }
      if (child_v1->storage_tier == PartitionStorageTier::HOT) {
        return TierTransitionResult{.transitioned = false};
      }

      s_patch_old = child_v1->effective_storage_id();
      artifact_id = child_v1->pax_ledger_artifact_id;

      auto s_hot_res = catalog->AllocateStorageId();
      if (!s_hot_res.ok()) {
        return s_hot_res.status();
      }
      s_hot = s_hot_res.value();

      // Persist durable crash-recovery marker `cf_sys["thaw_staging:<S_hot>"]`
      // carrying `t0` strictly BEFORE writing any key into `0x01[S_hot]` or
      // `0x04[S_hot]` so startup orphan sweep always deletes at `ts >= t0`.
      const std::string staging_key =
          std::string(Catalog::kThawStagingKeyPrefix) + std::to_string(s_hot);
      if (Status st =
              engine->PutSys(staging_key, std::to_string(t0), /*sync_wal=*/true);
          !st.ok()) {
        return st;
      }

      // Stream the merged live view `(cold .pax + S_patch_old)` at `t0` using
      // `ColumnarScanSession` (`OpenTieredCold`), encoding each live row into
      // `0x01[S_hot]` (+ `0x04[S_hot]` TOAST blobs) stamped at `t0`.
      const size_t ncols = child_v1->columns.size();
      std::vector<uint32_t> all_col_indices;
      std::vector<uint32_t> all_col_ids;
      std::vector<LogicalType> all_types;
      all_col_indices.reserve(ncols);
      all_col_ids.reserve(ncols);
      all_types.reserve(ncols);
      for (size_t c = 0; c < ncols; ++c) {
        all_col_indices.push_back(static_cast<uint32_t>(c));
        all_col_ids.push_back(child_v1->columns[c].col_id);
        all_types.push_back(child_v1->columns[c].type);
      }

      ColumnarScanSession scan(col_mgr);
      TableScanRequest scan_req;
      scan_req.table = child_v1;
      scan_req.txn = pin_guard.txn.get();
      scan_req.projected_col_indices = all_col_indices;
      scan_req.read_opts_override = kOlapScanReadOptions;
      scan_req.memory_pool = db_->memory_pool();
      scan_req.activity = activity;
      scan_req.workload_budget = nullptr;

      Status scan_st = scan.Open(scan_req);
      if (scan_st.ok()) {
        scan_st = scan.OpenWorker(/*worker_id=*/0, /*num_workers=*/1);
      }

      if (scan_st.ok()) {
        DataChunk chunk;
        chunk.Initialize(all_types);
        StorageWriteBatch batch = engine->NewWriteBatch();
        std::vector<Value> row_vals(ncols);
        std::vector<Value> pk_vals(child_v1->pk_col_indices.size());
        CooperativeScheduler* sched = db_->scheduler();

        for (;;) {
          if (Status cst = check_cancelled(); !cst.ok()) {
            scan_st = cst;
            break;
          }
          if (sched != nullptr &&
              sched->ShouldYieldFast(WorkloadTier::L2_OLAP)) {
            sched->YieldIfHigherPriorityWaiting(WorkloadTier::L2_OLAP, nullptr,
                                                stop_flag);
          }

          chunk.Reset();
          scan_st = scan.NextChunk(/*worker_id=*/0, &chunk);
          if (!scan_st.ok() || chunk.size() == 0) {
            break;
          }

          const size_t n = chunk.size();
          for (size_t r = 0; r < n; ++r) {
            for (size_t c = 0; c < ncols; ++c) {
              row_vals[c] = chunk.data(c).GetValue(r);
            }
            for (size_t k = 0; k < child_v1->pk_col_indices.size(); ++k) {
              pk_vals[k] = row_vals[child_v1->pk_col_indices[k]];
            }
            const std::string pk_key =
                KeyCodec::EncodeTableLogicalKey(s_hot, pk_vals);

            auto enc_res = ToastCodec::EncodeRowWithToast(
                child_v1->schema_version, s_hot, all_col_ids, row_vals,
                child_v1->toast_options, engine);
            if (!enc_res.ok()) {
              scan_st = enc_res.status();
              break;
            }
            for (const auto& [bkey, bval] : enc_res.value().new_blobs) {
              batch.PutUdt(bkey, t0, bval);
            }
            batch.PutUdt(pk_key, t0, enc_res.value().encoded_row);
            ++rows_thawed;

            if (batch.ApproximateDataSize() >= kThawWriteBatchFlushBytes) {
              scan_st = engine->WriteBatch(&batch, /*sync_wal=*/false);
              batch.Clear();
              if (!scan_st.ok()) {
                break;
              }
            }
          }
          if (!scan_st.ok()) {
            break;
          }
        }

        if (scan_st.ok() && batch.Count() > 0) {
          scan_st = engine->WriteBatch(&batch, /*sync_wal=*/false);
          batch.Clear();
        }
        scan.CloseWorker(/*worker_id=*/0);
      }
      scan.Close();

      if (!scan_st.ok()) {
        CleanupAbortedThawStaging(engine, s_hot, txn_mgr->CurrentTimestamp(),
                                  db_->config().sync_wal);
        return scan_st;
      }
    }  // Release Phase-1 MDL while keeping `pin_txn` alive!

    // Fault-injection point: simulate `SIGKILL` after Phase-1 wrote
    // `thaw_staging:<S_hot>` + partial/full `S_hot` rows, BEFORE Phase-2 WAL
    // commit. Reopening MUST sweep `thaw_staging:<S_hot>` cleanly!
    MaybeTriggerTestCrashPoint("thaw_phase1_before_commit");
    InvokePhase1CompleteHookIfSet("thaw");

    // -------------------------------------------------------------------------
    // Phase 2: Brief Atomic Switchover (`ACCESS_EXCLUSIVE` MDL)
    // -------------------------------------------------------------------------
    auto parent_peek_res = catalog->GetTableById(child_v1->parent_table_id);
    if (!parent_peek_res.ok()) {
      CleanupAbortedThawStaging(engine, s_hot, txn_mgr->CurrentTimestamp(),
                                db_->config().sync_wal);
      return parent_peek_res.status();
    }
    const std::shared_ptr<const TableCatalogEntry>& parent_peek =
        parent_peek_res.value();

    ScopedTxnAbortGuard switch_guard{
        txn_mgr, txn_mgr->Begin(IsolationLevel::READ_COMMITTED,
                                AccessMode::READ_WRITE, /*deferrable=*/false,
                                session_pid)};
    if (switch_guard.txn == nullptr) {
      CleanupAbortedThawStaging(engine, s_hot, txn_mgr->CurrentTimestamp(),
                                db_->config().sync_wal);
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "TieredStorageManager::ThawPartitionToHot: failed to begin "
          "switch_txn");
    }

    if (Status st = AcquireCanonicalMdlTargets(
            lock_mgr, BuildPhase2MdlTargets(*parent_peek, *child_v1),
            switch_guard.txn->txn_id(), session_pid, non_blocking_mdl,
            lock_timeout_ms, activity);
        !st.ok()) {
      CleanupAbortedThawStaging(engine, s_hot, txn_mgr->CurrentTimestamp(),
                                db_->config().sync_wal);
      return st;
    }

    auto v2_res = catalog->GetTableById(child_table_id);
    if (!v2_res.ok()) {
      CleanupAbortedThawStaging(engine, s_hot, txn_mgr->CurrentTimestamp(),
                                db_->config().sync_wal);
      return v2_res.status();
    }
    const std::shared_ptr<const TableCatalogEntry>& child_v2 = v2_res.value();
    auto parent_v2_res = catalog->GetTableById(child_v2->parent_table_id);
    if (!parent_v2_res.ok()) {
      CleanupAbortedThawStaging(engine, s_hot, txn_mgr->CurrentTimestamp(),
                                db_->config().sync_wal);
      return parent_v2_res.status();
    }
    if (child_v2->storage_tier == PartitionStorageTier::HOT) {
      CleanupAbortedThawStaging(engine, s_hot, txn_mgr->CurrentTimestamp(),
                                db_->config().sync_wal);
      return TierTransitionResult{.transitioned = false};
    }
    if (parent_v2_res.value()->schema_name != parent_peek->schema_name ||
        parent_v2_res.value()->table_name != parent_peek->table_name ||
        child_v2->schema_name != child_v1->schema_name ||
        child_v2->table_name != child_v1->table_name ||
        !PreconditionsUnchangedBetweenPhases(*child_v1, *child_v2)) {
      CleanupAbortedThawStaging(engine, s_hot, txn_mgr->CurrentTimestamp(),
                                db_->config().sync_wal);
      continue;
    }

    // Replay tail deltas on `S_patch_old` in `(t0, switch_ts]` into `S_hot`:
    //   - First tombstone any Phase-1 external TOAST blobs under `0x04[S_hot]`
    //     for the superseded/deleted `hot_key` so zero `cf_blob` entries leak.
    //   - Live put -> re-encode TOAST under `S_hot` and `BufferPut`.
    //   - Cold tombstone `{0x00, 0x00}` or raw delete -> `BufferDelete` on
    //     `S_hot` so Phase-1's pre-populated row is cleanly removed!
    const uint64_t switch_ts = txn_mgr->CurrentTimestamp();
    uint64_t tail_deltas_replayed = 0;
    uint64_t tail_hot_bytes = 0;
    if (switch_ts > t0) {
      const std::string old_prefix = KeyCodec::EncodeTablePrefix(s_patch_old);
      const std::string old_end = KeyCodec::PrefixUpperBound(old_prefix);
      const std::string hot_prefix = KeyCodec::EncodeTablePrefix(s_hot);
      const bool has_toast_cols = child_v2->HasToastEligibleColumn();

      Status replay_st = engine->ForEachRawDataDeltaInRange(
          old_prefix, old_end, t0 + 1, switch_ts,
          [&](std::string_view logical_key, uint64_t delta_commit_ts,
              bool is_delete, std::string_view value) -> Status {
            if (logical_key.size() <= kTableKeyPrefixBytes) {
              return Status::Ok();
            }
            const std::string_view pk_suffix =
                logical_key.substr(kTableKeyPrefixBytes);
            std::string hot_key;
            hot_key.reserve(hot_prefix.size() + pk_suffix.size());
            hot_key.append(hot_prefix);
            hot_key.append(pk_suffix);

            // Reclaim any Phase-1 external TOAST blobs written into
            // `0x04[S_hot]` at `t0` before overwriting or deleting `hot_key`.
            if (has_toast_cols) {
              std::string phase1_raw;
              auto p1_res = engine->GetAtTimestamp(hot_key, t0, &phase1_raw);
              if (!p1_res.ok()) {
                return p1_res.status();
              }
              if (p1_res.value() && RowCodec::HasToastMeta(phase1_raw)) {
                std::vector<ExternalToastPointer> old_ptrs;
                if (Status ptr_st = ToastCodec::ExtractExternalToastPointers(
                        phase1_raw, &old_ptrs);
                    !ptr_st.ok()) {
                  return ptr_st;
                }
                for (const ExternalToastPointer& ptr : old_ptrs) {
                  if (Status del_st =
                          switch_guard.txn->BufferDelete(ptr.BlobKey());
                      !del_st.ok()) {
                    return del_st;
                  }
                }
              }
            }

            ++tail_deltas_replayed;
            if (is_delete || RowCodec::IsColdPatchTombstone(value)) {
              tail_hot_bytes += hot_key.size();
              return switch_guard.txn->BufferDelete(hot_key);
            }

            std::string encoded_row;
            if (Status enc_st = ReencodeTailRowForTargetStorage(
                    *child_v2, s_hot, value, delta_commit_ts, engine,
                    switch_guard.txn.get(), &encoded_row);
                !enc_st.ok()) {
              return enc_st;
            }
            tail_hot_bytes += hot_key.size() + encoded_row.size();
            return switch_guard.txn->BufferPut(hot_key, std::move(encoded_row),
                                               WriteIntent::UPDATE_OR_DELETE);
          });
      if (!replay_st.ok()) {
        CleanupAbortedThawStaging(engine, s_hot, txn_mgr->CurrentTimestamp(),
                                  db_->config().sync_wal);
        return replay_st;
      }
      if (tail_deltas_replayed > 0) {
        if (Status st = switch_guard.txn->CommitStatement(); !st.ok()) {
          CleanupAbortedThawStaging(engine, s_hot, txn_mgr->CurrentTimestamp(),
                                    db_->config().sync_wal);
          return st;
        }
      }
    }

    // Abort `pin_txn` strictly AFTER tail replay and BEFORE Phase-2 commit.
    pin_guard.CloseNow();

    // Atomically delete `cf_sys["thaw_staging:<S_hot>"]` inside the barrier
    // commit batch, retire all active cold ledger segments, flip `storage_tier`
    // to `HOT`, and re-enable `hot_replica` if configured.
    switch_guard.txn->ddl_journal().RecordSysDelete(
        std::string(Catalog::kThawStagingKeyPrefix) + std::to_string(s_hot));

    if (artifact_id != 0) {
      for (const StagedPaxSegmentOp& retire_op :
           ledger->BuildRetireAllOpsForArtifact(artifact_id)) {
        switch_guard.txn->ddl_journal().RecordPaxSegmentOp(retire_op);
      }
    }

    TableCatalogEntry updated = *child_v2;
    updated.storage_tier = PartitionStorageTier::HOT;
    updated.storage_id = s_hot;
    AppendReplacedStorageGeneration(&updated, s_patch_old,
                                    engine->FullHistoryTsLow());

    TableOverlayMutationFlags mut_flags;
    mut_flags.replica_only = false;  // Bump `schema_epoch` to fence writers.
    if (updated.columnar_replica.has_value() &&
        updated.columnar_replica->hot_replica) {
      auto new_hot_rid_res = catalog->AllocateColumnarReplicaId();
      if (!new_hot_rid_res.ok()) {
        CleanupAbortedThawStaging(engine, s_hot, txn_mgr->CurrentTimestamp(),
                                  db_->config().sync_wal);
        return new_hot_rid_res.status();
      }
      updated.columnar_replica->replica_id = new_hot_rid_res.value();
      updated.columnar_replica->state = ColumnarReplicaState::READY;
    }

    if (Status st = catalog->StageTableMutationInTxn(
            switch_guard.txn.get(),
            std::make_shared<const TableCatalogEntry>(std::move(updated)),
            mut_flags);
        !st.ok()) {
      CleanupAbortedThawStaging(engine, s_hot, txn_mgr->CurrentTimestamp(),
                                db_->config().sync_wal);
      return st;
    }

    switch_guard.txn->ddl_journal().RecordDeferredDrop(
        BuildOldStorageDropRanges(s_patch_old),
        /*dropped_committed_table_id=*/0);
    switch_guard.txn->RecordStorageTableMapping(s_hot, child_table_id);

    const auto [pre_patch_writes, pre_patch_bytes] =
        catalog->GetColdPatchCounters(child_table_id);

    const Status commit_st = txn_mgr->Commit(switch_guard.txn.get(), catalog);
    if (!commit_st.ok()) {
      switch_guard.txn.reset();
      CleanupAbortedThawStaging(engine, s_hot, txn_mgr->CurrentTimestamp(),
                                db_->config().sync_wal);
      return commit_st;
    }
    switch_guard.txn.reset();

    catalog->SubtractColdPatchCounters(child_table_id,
                                       pre_patch_writes + tail_deltas_replayed,
                                       pre_patch_bytes + tail_hot_bytes);

    RSQL_LOG(AUDIT, INFO, "partition_tiered_thawed",
             KV("table_id", child_table_id), KV("table", child_v2->table_name),
             KV("old_storage_id", s_patch_old), KV("new_storage_id", s_hot),
             KV("rows", rows_thawed), KV("tail_deltas", tail_deltas_replayed));

    return TierTransitionResult{
        .transitioned = true,
        .segments_written = 0,
        .rows_processed = rows_thawed,
        .tail_deltas_replayed = tail_deltas_replayed,
        .old_storage_id = s_patch_old,
        .new_storage_id = s_hot,
    };
  }

  return Status::Error(
      SqlState::SERIALIZATION_FAILURE,
      "TieredStorageManager::ThawPartitionToHot exceeded max retries due to "
      "concurrent DDL");
}

// =============================================================================
// 4. `CompactAllEligibleColdPartitions` (`VACUUM;` & Background Maintenance)
// =============================================================================

ColdCompactSweepStats TieredStorageManager::CompactAllEligibleColdPartitions(
    bool force_if_any_patch_or_stale_order, bool non_blocking_mdl,
    const std::atomic<bool>* stop_flag) {
  ColdCompactSweepStats stats;
  if (db_ == nullptr || db_->catalog() == nullptr) {
    return stats;
  }

  const std::vector<std::shared_ptr<const TableCatalogEntry>> tables =
      db_->catalog()->ListTables();
  for (const auto& tbl : tables) {
    if (stop_flag != nullptr && stop_flag->load(std::memory_order_acquire)) {
      break;
    }
    if (tbl == nullptr || !tbl->IsTieredCold()) {
      continue;
    }
    ++stats.partitions_checked;

    auto res = CompactColdPartitionPatches(
        tbl->table_id, force_if_any_patch_or_stale_order, non_blocking_mdl,
        /*activity=*/nullptr, stop_flag);
    if (!res.ok()) {
      if (res.status().sql_state() == SqlState::LOCK_NOT_AVAILABLE) {
        ++stats.partitions_skipped_locked;
      } else {
        ++stats.errors;
        LogIfError(LogComp::GOVERNANCE, LogLevel::WARN,
                   "tiered_cold_patch_compact_failed", res.status(),
                   KV("table_id", tbl->table_id), KV("table", tbl->table_name));
      }
      continue;
    }
    if (res.value().transitioned) {
      ++stats.partitions_compacted;
    }
  }

  return stats;
}

}  // namespace rocksql
