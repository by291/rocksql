// =============================================================================
// server/online_storage_ops.cpp — Shared Online Storage Transition Primitives
// =============================================================================

#include "server/online_storage_ops.hpp"

#include <signal.h>

#include <cstdlib>
#include <filesystem>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/table_row_codec.hpp"
#include "columnar/columnar_manager.hpp"
#include "server/mdl_extractor.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "storage/toast_codec.hpp"
#include "txn/lock_manager.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"
#include "txn/txn_pax_write_buffer.hpp"
#include "txn/txn_write_buffer.hpp"

namespace rocksql::online_storage_ops {

namespace fs = std::filesystem;

// =============================================================================
// Canonical MDL Key Encoding & Acquisition
// =============================================================================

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

Status AcquireCanonicalMdlTargets(LockManager& lock_mgr,
                                  std::vector<MdlLockTarget> targets,
                                  uint64_t owner_id, uint32_t session_pid,
                                  LockWaitPolicy wait_policy,
                                  uint64_t lock_timeout_ms,
                                  SessionActivity* activity,
                                  uint64_t delegating_owner_id) {
  // Reuse `CanonicalizeMdlTargets` to normalize empty schemas, sort by
  // `(domain, schema, name)`, and merge duplicates via PostgreSQL's lock
  // lattice join (`MergeLockMode`).
  CanonicalizeMdlTargets(&targets);

  for (const MdlLockTarget& target : targets) {
    const std::string key = EncodeMdlKeyForTarget(target);
    auto acq = lock_mgr.Acquire(
        owner_id, session_pid, /*table_id=*/0, key, target.mode, wait_policy,
        activity, lock_timeout_ms, target.kind, delegating_owner_id);
    if (!acq.ok()) {
      return acq.status();
    }
  }
  return Status::Ok();
}

std::vector<MdlLockTarget> BuildPhase1MdlTargets(
    const TableCatalogEntry& table) {
  return {
      MdlLockTarget{LockResourceKind::OBJECT, table.schema_name, "",
                    RowLockMode::ACCESS_SHARE, MdlObjectDomain::SCHEMA},
      MdlLockTarget{LockResourceKind::RELATION, table.schema_name,
                    table.table_name, RowLockMode::SHARE_UPDATE_EXCLUSIVE,
                    MdlObjectDomain::TABLE},
  };
}

std::vector<MdlLockTarget> BuildPhase2MdlTargets(
    const TableCatalogEntry* parent_or_null, const TableCatalogEntry& table) {
  std::vector<MdlLockTarget> targets;
  targets.reserve(4);
  if (parent_or_null != nullptr) {
    targets.emplace_back(LockResourceKind::OBJECT, parent_or_null->schema_name,
                         "", RowLockMode::ACCESS_SHARE,
                         MdlObjectDomain::SCHEMA);
    targets.emplace_back(
        LockResourceKind::RELATION, parent_or_null->schema_name,
        parent_or_null->table_name, RowLockMode::SHARE_UPDATE_EXCLUSIVE,
        MdlObjectDomain::TABLE);
  }
  if (parent_or_null == nullptr ||
      table.schema_name != parent_or_null->schema_name) {
    targets.emplace_back(LockResourceKind::OBJECT, table.schema_name, "",
                         RowLockMode::ACCESS_SHARE, MdlObjectDomain::SCHEMA);
  }
  targets.emplace_back(LockResourceKind::RELATION, table.schema_name,
                       table.table_name, RowLockMode::ACCESS_EXCLUSIVE,
                       MdlObjectDomain::TABLE);
  return targets;
}

// =============================================================================
// Storage Generation, Deferred-Drop, Segment Ledger & Cleanup Helpers
// =============================================================================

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

StagedPaxSegmentOp BuildRegisterSegmentOp(const TableCatalogEntry& table,
                                          uint32_t storage_id,
                                          uint64_t artifact_id,
                                          const BuiltColdSegment& seg) {
  StagedPaxSegmentOp op;
  op.op = PaxLedgerOpKind::REGISTER_SEGMENT;
  op.artifact_id = artifact_id;
  op.segment_id = seg.segment_id;
  op.table_id = table.table_id;
  op.storage_id = storage_id;
  op.pax_filename = seg.pax_filename;
  op.staging_file_path = seg.full_path;
  op.row_count = seg.meta.total_rows;
  op.file_size_bytes = seg.meta.file_size_bytes;
  op.is_sorted = seg.meta.is_sorted;
  op.uses_ledger_commit_ts = true;
  op.order_by_col_id = seg.meta.order_by_col_id;
  op.min_order_key = seg.meta.min_order_key;
  op.max_order_key = seg.meta.max_order_key;
  op.schema_version = table.schema_version;
  return op;
}

void UnlinkBuiltSegments(
    const std::vector<BuiltColdSegment>& segments) noexcept {
  std::error_code ec;
  for (const BuiltColdSegment& seg : segments) {
    if (!seg.full_path.empty()) {
      fs::remove(seg.full_path, ec);
    }
  }
}

Status ReencodeTailRowForTargetStorage(
    const TableCatalogEntry& table, uint32_t target_storage_id,
    std::string_view raw_val, uint64_t delta_commit_ts, RocksEngine* engine,
    Transaction* switch_txn, WriteIntent blob_intent,
    std::string* out_encoded_row, uint64_t* out_blob_bytes) {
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
      table.schema_version, target_storage_id, col_ids, decoded_res.value(),
      table.toast_options, switch_txn->storage_access());
  if (!enc_res.ok()) {
    return enc_res.status();
  }

  ToastEncodedRow toast_enc = std::move(enc_res).value();
  for (auto& [blob_key, blob_payload] : toast_enc.new_blobs) {
    if (out_blob_bytes != nullptr) {
      *out_blob_bytes += blob_key.size() + blob_payload.size();
    }
    if (Status st = switch_txn->BufferPut(std::move(blob_key),
                                          std::move(blob_payload), blob_intent);
        !st.ok()) {
      return st;
    }
  }
  *out_encoded_row = std::move(toast_enc.encoded_row);
  return Status::Ok();
}

void AppendReplacedStorageGeneration(TableCatalogEntry* table,
                                     uint32_t old_storage_id,
                                     uint64_t full_history_ts_low,
                                     bool prune_inclusive) {
  if (table == nullptr) {
    return;
  }

  // Trim historical generations already below `full_history_ts_low` so
  // `storage_history` stays bounded across repeated storage swaps.
  std::erase_if(table->storage_history,
                [full_history_ts_low,
                 prune_inclusive](const StorageGenerationEntry& gen) noexcept {
                  if (gen.pending_commit_ts_stamp) {
                    return false;
                  }
                  if (prune_inclusive) {
                    return gen.replaced_commit_ts <= full_history_ts_low;
                  }
                  return gen.replaced_commit_ts > 0 &&
                         gen.replaced_commit_ts < full_history_ts_low;
                });
  table->storage_history.push_back(StorageGenerationEntry{
      .storage_id = old_storage_id,
      .replaced_commit_ts = 0,
      .pending_commit_ts_stamp = true,
  });
}

// =============================================================================
// RAII Lock & Transaction Guards
// =============================================================================

ScopedLockOwnerRelease::ScopedLockOwnerRelease(LockManager* lock_mgr,
                                               uint64_t owner_id) noexcept
    : lock_mgr_(lock_mgr), owner_id_(owner_id) {}

ScopedLockOwnerRelease::~ScopedLockOwnerRelease() noexcept {
  ReleaseNow();
}

void ScopedLockOwnerRelease::ReleaseNow() noexcept {
  if (lock_mgr_ != nullptr && owner_id_ != 0) {
    lock_mgr_->ReleaseAll(owner_id_);
    owner_id_ = 0;
  }
}

void ScopedLockOwnerRelease::Disarm() noexcept {
  owner_id_ = 0;
}

ScopedTxnAbortGuard::ScopedTxnAbortGuard(TxnManager* txn_mgr) noexcept
    : txn_mgr_(txn_mgr) {}

ScopedTxnAbortGuard::ScopedTxnAbortGuard(
    TxnManager* txn_mgr, std::unique_ptr<Transaction> txn) noexcept
    : txn_mgr_(txn_mgr), txn_(std::move(txn)) {}

ScopedTxnAbortGuard::~ScopedTxnAbortGuard() noexcept {
  ReleaseNow();
}

void ScopedTxnAbortGuard::Reset(std::unique_ptr<Transaction> txn) noexcept {
  ReleaseNow();
  txn_ = std::move(txn);
}

void ScopedTxnAbortGuard::Disarm() noexcept {
  txn_.reset();
}

void ScopedTxnAbortGuard::ReleaseNow() noexcept {
  if (txn_mgr_ != nullptr && txn_ != nullptr) {
    txn_mgr_->Abort(txn_.get());
    txn_.reset();
  }
}

// =============================================================================
// Deterministic Fault-Injection & Phase-1 Barrier Test Hooks
// =============================================================================

void MaybeTriggerTestCrashPoint(const char* env_var,
                                std::string_view point) noexcept {
  if (env_var == nullptr) {
    return;
  }
  const char* env_val = std::getenv(env_var);
  if (env_val != nullptr && std::string_view(env_val) == point) {
    (void)::raise(SIGKILL);
  }
}

void Phase1HookSlot::Set(HookFn hook) {
  std::lock_guard<std::mutex> lock(mu_);
  hook_ = std::move(hook);
}

void Phase1HookSlot::InvokeIfSet(std::string_view op_name) const {
  HookFn hook;
  {
    std::lock_guard<std::mutex> lock(mu_);
    hook = hook_;
  }
  if (hook) {
    hook(op_name);
  }
}

}  // namespace rocksql::online_storage_ops
