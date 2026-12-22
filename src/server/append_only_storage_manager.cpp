// =============================================================================
// server/append_only_storage_manager.cpp — Online APPEND_ONLY (`USING pax`)
//                                          Staging Flush & L2 Compaction
// =============================================================================

#include "server/append_only_storage_manager.hpp"

#include <signal.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "catalog/catalog.hpp"
#include "catalog/pax_segment_ledger.hpp"
#include "catalog/table_row_codec.hpp"
#include "columnar/columnar_manager.hpp"
#include "common/obs/logging.hpp"
#include "common/obs/session_activity.hpp"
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

constexpr int kMaxAppendOnlyTransitionRetries = 3;
constexpr size_t kTableKeyPrefixBytes = 6;

// Bounded background compaction window limits (spec §3.5): avoids rewriting
// huge or already-full segments on every small flush unless `force` or
// `stale_order`. A segment is considered "small" only when BOTH its compressed
// on-disk size is below 64 MiB AND its row count is below half of
// `ColdSegmentBuildOptions::target_segment_rows` (2,000,000 rows), preventing
// infinite 1 Hz rewrites of compressible 4M-row ZSTD segments.
constexpr uint64_t kTargetCompactedSegmentBytes = 64ULL * 1024ULL * 1024ULL;
constexpr uint64_t kSmallSegmentMaxRows = 2'000'000ULL;
constexpr uint64_t kMaxCompactionInputBytes = 512ULL * 1024ULL * 1024ULL;
constexpr size_t kMaxCompactionInputSegments = 64u;

// Optional fault-injection hook for deterministic `fork() + execve()` `SIGKILL`
// crash-recovery tests (`ROCKSQL_TEST_APPEND_ONLY_CRASH_POINT`).
void MaybeTriggerTestCrashPoint(std::string_view point_name) noexcept {
  const char* env_val = std::getenv("ROCKSQL_TEST_APPEND_ONLY_CRASH_POINT");
  if (env_val != nullptr && std::string_view(env_val) == point_name) {
    (void)::raise(SIGKILL);
  }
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

std::vector<MdlLockTarget> BuildPhase1MdlTargets(
    const TableCatalogEntry& tbl) {
  return {
      MdlLockTarget{LockResourceKind::OBJECT, tbl.schema_name, "",
                    RowLockMode::ACCESS_SHARE, MdlObjectDomain::SCHEMA},
      MdlLockTarget{LockResourceKind::RELATION, tbl.schema_name, tbl.table_name,
                    RowLockMode::SHARE_UPDATE_EXCLUSIVE,
                    MdlObjectDomain::TABLE},
  };
}

std::vector<MdlLockTarget> BuildPhase2MdlTargets(
    const TableCatalogEntry* parent_or_null, const TableCatalogEntry& tbl) {
  std::vector<MdlLockTarget> targets;
  targets.reserve(4);
  if (parent_or_null != nullptr) {
    targets.emplace_back(LockResourceKind::OBJECT, parent_or_null->schema_name,
                         "", RowLockMode::ACCESS_SHARE,
                         MdlObjectDomain::SCHEMA);
    targets.emplace_back(LockResourceKind::RELATION,
                         parent_or_null->schema_name,
                         parent_or_null->table_name,
                         RowLockMode::SHARE_UPDATE_EXCLUSIVE,
                         MdlObjectDomain::TABLE);
  }
  targets.emplace_back(LockResourceKind::OBJECT, tbl.schema_name, "",
                       RowLockMode::ACCESS_SHARE, MdlObjectDomain::SCHEMA);
  targets.emplace_back(LockResourceKind::RELATION, tbl.schema_name,
                       tbl.table_name, RowLockMode::ACCESS_EXCLUSIVE,
                       MdlObjectDomain::TABLE);
  return targets;
}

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
                                          const BuiltColdSegment& built) {
  StagedPaxSegmentOp op;
  op.op = PaxLedgerOpKind::REGISTER_SEGMENT;
  op.artifact_id = artifact_id;
  op.segment_id = built.segment_id;
  op.table_id = table.table_id;
  op.storage_id = storage_id;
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

StagedPaxSegmentOp BuildRetireSegmentOp(const TableCatalogEntry& table,
                                        uint64_t artifact_id,
                                        uint64_t segment_id) {
  StagedPaxSegmentOp op;
  op.op = PaxLedgerOpKind::RETIRE_SEGMENT;
  op.artifact_id = artifact_id;
  op.segment_id = segment_id;
  op.table_id = table.table_id;
  return op;
}

// Re-encodes one live `RowCodec` payload targeting `new_storage_id` whenever
// the source row contains external `cf_blob` TOAST pointers so reclaiming
// `0x04[old_storage_id]` never leaves dangling pointers in `S_stage_new`.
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
      table.toast_options, switch_txn->storage_access());
  if (!enc_res.ok()) {
    return enc_res.status();
  }

  ToastEncodedRow toast_enc = std::move(enc_res).value();
  for (auto& [blob_key, blob_payload] : toast_enc.new_blobs) {
    if (out_blob_bytes != nullptr) {
      *out_blob_bytes += blob_key.size() + blob_payload.size();
    }
    if (Status bst = switch_txn->BufferPut(std::move(blob_key),
                                           std::move(blob_payload),
                                           WriteIntent::UPDATE_OR_DELETE);
        !bst.ok()) {
      return bst;
    }
  }
  *out_encoded_row = std::move(toast_enc.encoded_row);
  return Status::Ok();
}

void AppendReplacedStorageGeneration(TableCatalogEntry* updated,
                                     uint32_t old_storage_id,
                                     uint64_t full_history_ts_low) {
  // Trim historical generations already below `full_history_ts_low` so
  // `storage_history` stays bounded across repeated `S_stage` swaps.
  auto& hist = updated->storage_history;
  hist.erase(std::remove_if(hist.begin(), hist.end(),
                            [full_history_ts_low](
                                const StorageGenerationEntry& gen) noexcept {
                              return !gen.pending_commit_ts_stamp &&
                                     gen.replaced_commit_ts > 0 &&
                                     gen.replaced_commit_ts <
                                         full_history_ts_low;
                            }),
             hist.end());
  hist.push_back(StorageGenerationEntry{
      .storage_id = old_storage_id,
      .replaced_commit_ts = 0,
      .pending_commit_ts_stamp = true,
  });
}

[[nodiscard]] bool ColumnarStorageOptionsEqual(
    const TableCatalogEntry& v1, const TableCatalogEntry& v2) noexcept {
  const bool h1 = v1.columnar_options.has_value();
  const bool h2 = v2.columnar_options.has_value();
  if (h1 != h2) {
    return false;
  }
  if (!h1) {
    return true;
  }
  const ColumnarStorageOptions& s1 = *v1.columnar_options;
  const ColumnarStorageOptions& s2 = *v2.columnar_options;
  return s1.compression == s2.compression &&
         s1.row_group_target_rows == s2.row_group_target_rows &&
         s1.order_by_col_ids == s2.order_by_col_ids &&
         s1.order_by_desc == s2.order_by_desc;
}

[[nodiscard]] bool FlushPreconditionsUnchanged(
    const TableCatalogEntry& v1, const TableCatalogEntry& v2) noexcept {
  if (!v2.IsAppendOnly() || v1.schema_version != v2.schema_version ||
      v1.effective_storage_id() != v2.effective_storage_id() ||
      v1.pax_ledger_artifact_id != v2.pax_ledger_artifact_id ||
      v1.parent_table_id != v2.parent_table_id) {
    return false;
  }
  return ColumnarStorageOptionsEqual(v1, v2);
}

[[nodiscard]] bool IsSmallCompactionCandidate(
    const PaxLedgerEntry& seg) noexcept {
  return seg.file_size_bytes < kTargetCompactedSegmentBytes &&
         seg.row_count < kSmallSegmentMaxRows;
}

[[nodiscard]] size_t CountOverlappingKeyRangePairs(
    std::span<const std::pair<std::string_view, std::string_view>>
        ranges) noexcept {
  size_t overlaps = 0;
  for (size_t i = 0; i < ranges.size(); ++i) {
    if (ranges[i].first.empty() || ranges[i].second.empty()) {
      continue;
    }
    for (size_t j = i + 1; j < ranges.size(); ++j) {
      if (ranges[j].first.empty() || ranges[j].second.empty()) {
        continue;
      }
      const bool disjoint = (ranges[i].second < ranges[j].first) ||
                            (ranges[j].second < ranges[i].first);
      if (!disjoint) {
        ++overlaps;
      }
    }
  }
  return overlaps;
}

[[nodiscard]] bool IsAnySegmentOrderStale(
    const TableCatalogEntry& tbl,
    std::span<const PaxLedgerEntry> active_segs) noexcept {
  if (!tbl.columnar_options.has_value() ||
      tbl.columnar_options->order_by_col_ids.empty()) {
    return false;
  }
  const uint32_t desired_col_id = tbl.columnar_options->order_by_col_ids[0];
  for (const PaxLedgerEntry& seg : active_segs) {
    if (!seg.is_sorted || seg.order_by_col_id != desired_col_id) {
      return true;
    }
  }
  return false;
}

// Selects active segment IDs eligible for one compaction pass according to
// spec §3.5:
//   - Stale `columnar_order_by`: select all active segments (`>= 1`).
//   - Explicit `force` (`VACUUM [table];`): select all active segments when
//     `active_segs.size() >= 2`.
//   - Automatic background pass: select small (`< 64 MiB`) or overlapping
//     `order_by` segments up to `64` segments / `512 MiB`, requiring at least
//     `min_segments` eligible inputs.
[[nodiscard]] std::vector<uint64_t> SelectCompactionSourceSegments(
    const TableCatalogEntry& tbl, std::span<const PaxLedgerEntry> active_segs,
    bool force, uint64_t min_segments) {
  std::vector<uint64_t> out;
  if (active_segs.empty()) {
    return out;
  }

  if (IsAnySegmentOrderStale(tbl, active_segs)) {
    out.reserve(active_segs.size());
    for (const PaxLedgerEntry& seg : active_segs) {
      out.push_back(seg.segment_id);
    }
    return out;
  }

  if (force) {
    if (active_segs.size() < 2u) {
      return out;
    }
    out.reserve(active_segs.size());
    for (const PaxLedgerEntry& seg : active_segs) {
      out.push_back(seg.segment_id);
    }
    return out;
  }

  if (active_segs.size() < min_segments) {
    return out;
  }

  // Mark segments that are genuinely small (`< 64 MiB` AND `< 2M` rows) OR
  // whose primary `order_by` key range has an improvable overlap with another
  // sorted segment (excluding pairs of already-full segments that contain only
  // the exact same single key value, which compaction cannot separate).
  const bool has_order = tbl.columnar_options.has_value() &&
                         !tbl.columnar_options->order_by_col_ids.empty();
  std::vector<bool> is_small(active_segs.size(), false);
  std::vector<bool> eligible(active_segs.size(), false);
  for (size_t i = 0; i < active_segs.size(); ++i) {
    if (IsSmallCompactionCandidate(active_segs[i])) {
      is_small[i] = true;
      eligible[i] = true;
    }
  }
  if (has_order) {
    for (size_t i = 0; i < active_segs.size(); ++i) {
      if (active_segs[i].min_order_key.empty() ||
          active_segs[i].max_order_key.empty()) {
        continue;
      }
      for (size_t j = i + 1; j < active_segs.size(); ++j) {
        if (active_segs[j].min_order_key.empty() ||
            active_segs[j].max_order_key.empty()) {
          continue;
        }
        const bool disjoint =
            (active_segs[i].max_order_key < active_segs[j].min_order_key) ||
            (active_segs[j].max_order_key < active_segs[i].min_order_key);
        if (!disjoint) {
          const bool both_full_same_singleton =
              !is_small[i] && !is_small[j] &&
              active_segs[i].min_order_key == active_segs[i].max_order_key &&
              active_segs[j].min_order_key == active_segs[j].max_order_key &&
              active_segs[i].min_order_key == active_segs[j].min_order_key;
          if (!both_full_same_singleton) {
            eligible[i] = true;
            eligible[j] = true;
          }
        }
      }
    }
  }

  // Pick smallest eligible segments first within the bounded compaction window.
  std::vector<size_t> idxs;
  idxs.reserve(active_segs.size());
  for (size_t i = 0; i < active_segs.size(); ++i) {
    if (eligible[i]) {
      idxs.push_back(i);
    }
  }
  std::sort(idxs.begin(), idxs.end(), [&](size_t a, size_t b) {
    if (active_segs[a].file_size_bytes != active_segs[b].file_size_bytes) {
      return active_segs[a].file_size_bytes < active_segs[b].file_size_bytes;
    }
    return active_segs[a].segment_id < active_segs[b].segment_id;
  });

  uint64_t total_bytes = 0;
  for (size_t i : idxs) {
    const uint64_t sz = active_segs[i].file_size_bytes;
    if (out.size() >= kMaxCompactionInputSegments ||
        (!out.empty() && total_bytes + sz > kMaxCompactionInputBytes)) {
      break;
    }
    out.push_back(active_segs[i].segment_id);
    total_bytes += sz;
  }

  if (out.size() < min_segments) {
    out.clear();
  }
  return out;
}

}  // namespace

// =============================================================================
// Public API
// =============================================================================

int64_t AppendOnlyStorageManager::NowSteadyNs() const noexcept {
  std::function<int64_t()> custom_clock;
  {
    std::lock_guard<std::mutex> lk(test_hook_mu_);
    custom_clock = clock_for_test_;
  }
  if (custom_clock) {
    return custom_clock();
  }
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

void AppendOnlyStorageManager::SetClockForTest(
    std::function<int64_t()> clock_fn) {
  std::lock_guard<std::mutex> lk(test_hook_mu_);
  clock_for_test_ = std::move(clock_fn);
}

void AppendOnlyStorageManager::SetPhase1CompleteHookForTest(
    std::function<void(std::string_view op_name)> hook) {
  std::lock_guard<std::mutex> lk(test_hook_mu_);
  phase1_complete_hook_ = std::move(hook);
}

void AppendOnlyStorageManager::InvokePhase1CompleteHookIfSet(
    std::string_view op_name) const {
  std::function<void(std::string_view)> hook;
  {
    std::lock_guard<std::mutex> lk(test_hook_mu_);
    hook = phase1_complete_hook_;
  }
  if (hook) {
    hook(op_name);
  }
}

void AppendOnlyStorageManager::SeedNonEmptyStagesOnStartup() {
  if (startup_seed_done_.load(std::memory_order_acquire)) {
    return;
  }
  std::lock_guard<std::mutex> lk(startup_seed_mu_);
  if (startup_seed_done_.load(std::memory_order_relaxed)) {
    return;
  }
  if (db_ == nullptr || db_->catalog() == nullptr || db_->engine() == nullptr ||
      db_->txn_manager() == nullptr) {
    startup_seed_done_.store(true, std::memory_order_release);
    return;
  }

  Catalog* catalog = db_->catalog();
  RocksEngine* engine = db_->engine();
  const uint64_t snap_ts = db_->txn_manager()->CurrentTimestamp();
  const int64_t now_ns = NowSteadyNs();

  for (const std::shared_ptr<const TableCatalogEntry>& tbl :
       catalog->ListTables()) {
    if (tbl == nullptr || !tbl->IsAppendOnly()) {
      continue;
    }
    const auto [writes, bytes] = catalog->GetColdPatchCounters(tbl->table_id);
    (void)bytes;
    if (writes > 0) {
      continue;
    }

    const std::string prefix =
        KeyCodec::EncodeTablePrefix(tbl->effective_storage_id());
    const std::string end_key = KeyCodec::PrefixUpperBound(prefix);
    auto iter = engine->NewStorageIterator(prefix, snap_ts, prefix, end_key,
                                           kOlapScanReadOptions);
    if (iter == nullptr) {
      continue;
    }
    iter->Seek(prefix);
    if (iter->Valid() && iter->status().ok() &&
        iter->Key().starts_with(prefix)) {
      catalog->SeedStageWriteIfUnset(tbl->table_id, /*min_writes=*/1u, now_ns);
    }
  }

  startup_seed_done_.store(true, std::memory_order_release);
}

Result<AppendOnlyFlushResult> AppendOnlyStorageManager::FlushStagingToPax(
    uint32_t table_id, bool force, bool non_blocking_mdl,
    SessionActivity* activity, const std::atomic<bool>* stop_flag,
    uint64_t lock_timeout_ms, uint32_t session_pid) {
  if (db_ == nullptr || db_->catalog() == nullptr ||
      db_->txn_manager() == nullptr || db_->engine() == nullptr ||
      db_->columnar_manager() == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "AppendOnlyStorageManager::FlushStagingToPax: uninitialized database");
  }

  Catalog* catalog = db_->catalog();
  TxnManager* txn_mgr = db_->txn_manager();
  RocksEngine* engine = db_->engine();
  ColumnarManager* col_mgr = db_->columnar_manager();
  LockManager& lock_mgr = *txn_mgr->lock_manager();

  auto check_cancelled = [&]() -> Status {
    if (activity != nullptr) {
      if (Status st = activity->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    if (stop_flag != nullptr && stop_flag->load(std::memory_order_acquire)) {
      return Status::Error(SqlState::QUERY_CANCELED,
                           "canceling statement due to shutdown");
    }
    return Status::Ok();
  };

  // O(1) lock-free pre-check before acquiring any MDL or RocksDB iterator.
  {
    auto peek_res = catalog->GetTableById(table_id);
    if (!peek_res.ok() || peek_res.value() == nullptr ||
        !peek_res.value()->IsAppendOnly() ||
        peek_res.value()->pax_ledger_artifact_id == 0) {
      return AppendOnlyFlushResult{.flushed = false};
    }

    if (!force) {
      const auto [writes, bytes] = catalog->GetColdPatchCounters(table_id);
      const int64_t first_ns = catalog->GetFirstStageWriteSteadyNs(table_id);
      const int64_t now_ns = NowSteadyNs();
      const uint64_t row_thresh = db_->pax_staging_flush_rows();
      const uint64_t byte_thresh = db_->pax_staging_flush_bytes();
      const uint64_t interval_ns =
          db_->pax_staging_flush_interval_ms() * 1'000'000ULL;

      const bool row_due = (writes >= row_thresh);
      const bool byte_due = (bytes >= byte_thresh);
      const bool age_due =
          (writes > 0 && first_ns > 0 && now_ns >= first_ns &&
           static_cast<uint64_t>(now_ns - first_ns) >= interval_ns);
      if (!row_due && !byte_due && !age_due) {
        return AppendOnlyFlushResult{.flushed = false};
      }
    }
  }

  for (int attempt = 0; attempt < kMaxAppendOnlyTransitionRetries; ++attempt) {
    if (Status st = check_cancelled(); !st.ok()) {
      return st;
    }

    auto peek_res = catalog->GetTableById(table_id);
    if (!peek_res.ok() || peek_res.value() == nullptr ||
        !peek_res.value()->IsAppendOnly() ||
        peek_res.value()->pax_ledger_artifact_id == 0) {
      return AppendOnlyFlushResult{.flushed = false};
    }
    const std::shared_ptr<const TableCatalogEntry> peek_tbl = peek_res.value();

    // -------------------------------------------------------------------------
    // Phase 1: Online Snapshot & Streaming `.pax` Build (`SUE` MDL)
    // -------------------------------------------------------------------------
    ScopedTxnAbortGuard pin_guard{txn_mgr, nullptr};
    std::shared_ptr<const TableCatalogEntry> tbl_v1;
    uint32_t s_stage_old = 0;
    uint64_t artifact_id = 0;
    uint64_t t0 = 0;
    std::vector<BuiltColdSegment> built_segments;

    {
      const uint64_t p1_owner = txn_mgr->AllocateLockOwnerId();
      ScopedLockOwnerRelease p1_lock_guard{&lock_mgr, p1_owner};
      if (Status st = AcquireCanonicalMdlTargets(
              lock_mgr, BuildPhase1MdlTargets(*peek_tbl), p1_owner, session_pid,
              non_blocking_mdl, lock_timeout_ms, activity);
          !st.ok()) {
        return st;
      }

      auto v1_res = catalog->GetTableById(table_id);
      if (!v1_res.ok() || v1_res.value() == nullptr ||
          !v1_res.value()->IsAppendOnly() ||
          v1_res.value()->pax_ledger_artifact_id == 0) {
        return AppendOnlyFlushResult{.flushed = false};
      }
      tbl_v1 = v1_res.value();
      if (tbl_v1->schema_name != peek_tbl->schema_name ||
          tbl_v1->table_name != peek_tbl->table_name) {
        continue;
      }

      s_stage_old = tbl_v1->effective_storage_id();
      artifact_id = tbl_v1->pax_ledger_artifact_id;

      // Sample pre-`t0` staging counters strictly BEFORE opening `pin_txn` so
      // if `0x01[s_stage_old]` is already empty at `t0` (e.g. concurrent swap
      // or stale startup seed), we subtract only the pre-`t0` snapshot without
      // erasing writes arriving after `t0` (spec §6.2(2)).
      const auto [pre_t0_writes, pre_t0_bytes] =
          catalog->GetColdPatchCounters(table_id);

      // Open `pin_txn` at `t0` so `FullHistoryTsLow() <= t0` remains pinned
      // across Phase-2 tail-delta replay.
      pin_guard.txn = txn_mgr->Begin(IsolationLevel::REPEATABLE_READ,
                                     AccessMode::READ_ONLY,
                                     /*deferrable=*/false, session_pid);
      if (pin_guard.txn == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "AppendOnlyStorageManager::FlushStagingToPax: failed to begin "
            "pin_txn");
      }
      t0 = pin_guard.txn->read_ts();

      // O(1) prefix seek check: if `0x01[s_stage_old]` has zero rows at `t0`,
      // clear stale pre-`t0` staging counters and skip building empty segments.
      {
        const std::string old_prefix = KeyCodec::EncodeTablePrefix(s_stage_old);
        const std::string old_end = KeyCodec::PrefixUpperBound(old_prefix);
        auto probe = engine->NewStorageIterator(old_prefix, t0, old_prefix,
                                                old_end, kOlapScanReadOptions);
        if (probe == nullptr) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "AppendOnlyStorageManager::FlushStagingToPax: null probe iter");
        }
        probe->Seek(old_prefix);
        if (!probe->status().ok()) {
          return probe->status();
        }
        if (!probe->Valid() || !probe->Key().starts_with(old_prefix)) {
          if (pre_t0_writes > 0 || pre_t0_bytes > 0) {
            catalog->SubtractColdPatchCounters(table_id, pre_t0_writes,
                                               pre_t0_bytes);
          }
          return AppendOnlyFlushResult{.flushed = false};
        }
      }

      ColdSegmentBuildOptions build_opts;
      build_opts.stop_flag = stop_flag;
      build_opts.cancel_check = check_cancelled;

      auto built_res = col_mgr->BuildColdSegmentsFromRowStore(
          tbl_v1, s_stage_old, artifact_id, t0, /*next_segment_id_io=*/nullptr,
          build_opts);
      if (!built_res.ok()) {
        return built_res.status();
      }
      built_segments = std::move(built_res).value();
    }  // Release Phase-1 `SUE` MDL while keeping `pin_txn` alive!

    MaybeTriggerTestCrashPoint("stage_flush_phase1_before_commit");
    InvokePhase1CompleteHookIfSet("stage_flush");

    // -------------------------------------------------------------------------
    // Phase 2: Brief Atomic `S_stage_old -> S_stage_new` Swap (`AE` MDL)
    // -------------------------------------------------------------------------
    std::shared_ptr<const TableCatalogEntry> parent_peek;
    if (tbl_v1->IsPartitionChild()) {
      auto p_res = catalog->GetTableById(tbl_v1->parent_table_id);
      if (!p_res.ok() || p_res.value() == nullptr) {
        UnlinkBuiltSegments(built_segments);
        return p_res.ok() ? Status::Error(SqlState::UNDEFINED_TABLE,
                                          "parent table dropped concurrently")
                          : p_res.status();
      }
      parent_peek = p_res.value();
    }

    ScopedTxnAbortGuard switch_guard{
        txn_mgr, txn_mgr->Begin(IsolationLevel::READ_COMMITTED,
                                AccessMode::READ_WRITE, /*deferrable=*/false,
                                session_pid)};
    if (switch_guard.txn == nullptr) {
      UnlinkBuiltSegments(built_segments);
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "AppendOnlyStorageManager::FlushStagingToPax: failed to begin "
          "switch_txn");
    }

    if (Status st = AcquireCanonicalMdlTargets(
            lock_mgr, BuildPhase2MdlTargets(parent_peek.get(), *tbl_v1),
            switch_guard.txn->txn_id(), session_pid, non_blocking_mdl,
            lock_timeout_ms, activity);
        !st.ok()) {
      UnlinkBuiltSegments(built_segments);
      return st;
    }

    // Re-verify preconditions under `ACCESS_EXCLUSIVE` MDL.
    auto v2_res = catalog->GetTableById(table_id);
    if (!v2_res.ok() || v2_res.value() == nullptr ||
        !v2_res.value()->IsAppendOnly()) {
      UnlinkBuiltSegments(built_segments);
      return AppendOnlyFlushResult{.flushed = false};
    }
    const std::shared_ptr<const TableCatalogEntry>& tbl_v2 = v2_res.value();
    if (tbl_v2->schema_name != tbl_v1->schema_name ||
        tbl_v2->table_name != tbl_v1->table_name ||
        !FlushPreconditionsUnchanged(*tbl_v1, *tbl_v2)) {
      UnlinkBuiltSegments(built_segments);
      continue;  // Concurrent swap/DDL raced; retry cleanly.
    }
    if (parent_peek != nullptr) {
      auto pv2_res = catalog->GetTableById(tbl_v2->parent_table_id);
      if (!pv2_res.ok() || pv2_res.value() == nullptr ||
          pv2_res.value()->schema_name != parent_peek->schema_name ||
          pv2_res.value()->table_name != parent_peek->table_name) {
        UnlinkBuiltSegments(built_segments);
        continue;
      }
    }

    auto s_new_res = catalog->AllocateStorageId();
    if (!s_new_res.ok()) {
      UnlinkBuiltSegments(built_segments);
      return s_new_res.status();
    }
    const uint32_t s_stage_new = s_new_res.value();

    // Replay concurrent `(t0, switch_ts]` tail inserts from `0x01[s_stage_old]`
    // into `0x01[s_stage_new]`, re-externalizing TOAST blobs under
    // `s_stage_new` while `pin_txn` guarantees `FullHistoryTsLow() <= t0`.
    const uint64_t switch_ts = txn_mgr->CurrentTimestamp();
    uint64_t tail_deltas_replayed = 0;
    uint64_t tail_stage_bytes = 0;
    if (switch_ts > t0) {
      const std::string old_prefix = KeyCodec::EncodeTablePrefix(s_stage_old);
      const std::string old_end = KeyCodec::PrefixUpperBound(old_prefix);
      const std::string new_prefix = KeyCodec::EncodeTablePrefix(s_stage_new);

      Status replay_st = engine->ForEachRawDataDeltaInRange(
          old_prefix, old_end, t0 + 1, switch_ts,
          [&](std::string_view logical_key, uint64_t delta_commit_ts,
              bool is_delete, std::string_view value) -> Status {
            if (is_delete || RowCodec::IsColdPatchTombstone(value) ||
                logical_key.size() <= kTableKeyPrefixBytes) {
              return Status::Ok();
            }
            const std::string_view pk_suffix =
                logical_key.substr(kTableKeyPrefixBytes);
            std::string new_key;
            new_key.reserve(new_prefix.size() + pk_suffix.size());
            new_key.append(new_prefix);
            new_key.append(pk_suffix);

            std::string encoded_row;
            if (Status enc_st = ReencodeTailRowForTargetStorage(
                    *tbl_v2, s_stage_new, value, delta_commit_ts, engine,
                    switch_guard.txn.get(), &encoded_row, &tail_stage_bytes);
                !enc_st.ok()) {
              return enc_st;
            }
            tail_stage_bytes += new_key.size() + encoded_row.size();
            ++tail_deltas_replayed;
            // `WriteIntent::UPDATE_OR_DELETE` keeps `net_row_delta = 0` since
            // the original concurrent transaction already accounted its insert.
            return switch_guard.txn->BufferPut(std::move(new_key),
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

    // Abort `pin_txn` strictly AFTER tail replay and BEFORE commit.
    pin_guard.CloseNow();

    uint64_t total_rows_flushed = 0;
    for (const BuiltColdSegment& seg : built_segments) {
      total_rows_flushed += seg.meta.total_rows;
      switch_guard.txn->ddl_journal().RecordPaxSegmentOp(
          BuildRegisterSegmentOp(*tbl_v2, s_stage_new, artifact_id, seg));
    }

    TableCatalogEntry updated = *tbl_v2;
    updated.storage_id = s_stage_new;
    AppendReplacedStorageGeneration(&updated, s_stage_old,
                                    engine->FullHistoryTsLow());

    // `storage_gen_only = true` bumps ONLY `storage_gen_epoch`, leaving
    // `schema_epoch` untouched so concurrent `REPEATABLE READ` / `SERIALIZABLE`
    // writers NEVER abort with `40001` across background `S_stage` swaps!
    TableOverlayMutationFlags mut_flags;
    mut_flags.storage_gen_only = true;
    if (Status st = catalog->StageTableMutationInTxn(
            switch_guard.txn.get(),
            std::make_shared<const TableCatalogEntry>(std::move(updated)),
            mut_flags);
        !st.ok()) {
      UnlinkBuiltSegments(built_segments);
      return st;
    }

    switch_guard.txn->ddl_journal().RecordDeferredDrop(
        BuildOldStorageDropRanges(s_stage_old),
        /*dropped_committed_table_id=*/0);
    switch_guard.txn->RecordStorageTableMapping(s_stage_new, table_id);

    // Sample pre-swap counters under `ACCESS_EXCLUSIVE` MDL so post-commit
    // saturating subtraction clears flushed rows while keeping any replayed
    // tail deltas eligible for the next flush interval.
    const auto [pre_swap_writes, pre_swap_bytes] =
        catalog->GetColdPatchCounters(table_id);

    const Status commit_st = txn_mgr->Commit(switch_guard.txn.get(), catalog);
    if (!commit_st.ok()) {
      switch_guard.txn.reset();
      return commit_st;
    }
    switch_guard.txn.reset();

    const uint64_t sub_writes = (pre_swap_writes > tail_deltas_replayed)
                                    ? (pre_swap_writes - tail_deltas_replayed)
                                    : 0u;
    const uint64_t sub_bytes = (pre_swap_bytes > tail_stage_bytes)
                                   ? (pre_swap_bytes - tail_stage_bytes)
                                   : 0u;
    catalog->SubtractColdPatchCounters(table_id, sub_writes, sub_bytes);
    if (tail_deltas_replayed > 0) {
      catalog->SeedStageWriteIfUnset(table_id, tail_deltas_replayed,
                                     NowSteadyNs());
    }

    RSQL_LOG(COLUMNAR, INFO, "append_only_stage_flushed",
             KV("table_id", table_id), KV("table", tbl_v2->table_name),
             KV("old_storage_id", s_stage_old),
             KV("new_storage_id", s_stage_new), KV("artifact_id", artifact_id),
             KV("segments", built_segments.size()),
             KV("rows", total_rows_flushed),
             KV("tail_deltas", tail_deltas_replayed));

    return AppendOnlyFlushResult{
        .flushed = true,
        .segments_written = built_segments.size(),
        .rows_flushed = total_rows_flushed,
        .tail_deltas_replayed = tail_deltas_replayed,
        .old_storage_id = s_stage_old,
        .new_storage_id = s_stage_new,
    };
  }

  return Status::Error(
      SqlState::SERIALIZATION_FAILURE,
      "AppendOnlyStorageManager::FlushStagingToPax exceeded retry limit due to "
      "concurrent DDL");
}

Result<AppendOnlyCompactionResult>
AppendOnlyStorageManager::CompactAppendOnlySegments(
    uint32_t table_id, bool force, bool non_blocking_mdl,
    SessionActivity* activity, const std::atomic<bool>* stop_flag,
    uint64_t lock_timeout_ms, uint32_t session_pid) {
  if (db_ == nullptr || db_->catalog() == nullptr ||
      db_->txn_manager() == nullptr || db_->columnar_manager() == nullptr ||
      db_->catalog()->pax_segment_ledger() == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "AppendOnlyStorageManager::CompactAppendOnlySegments: uninitialized "
        "database");
  }

  Catalog* catalog = db_->catalog();
  TxnManager* txn_mgr = db_->txn_manager();
  ColumnarManager* col_mgr = db_->columnar_manager();
  PaxSegmentLedger* ledger = catalog->pax_segment_ledger();
  LockManager& lock_mgr = *txn_mgr->lock_manager();
  const uint64_t min_segments = db_->pax_compaction_min_segments();

  auto check_cancelled = [&]() -> Status {
    if (activity != nullptr) {
      if (Status st = activity->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    if (stop_flag != nullptr && stop_flag->load(std::memory_order_acquire)) {
      return Status::Error(SqlState::QUERY_CANCELED,
                           "canceling statement due to shutdown");
    }
    return Status::Ok();
  };

  // O(1) lock-free pre-check before taking any MDL.
  {
    auto peek_res = catalog->GetTableById(table_id);
    if (!peek_res.ok() || peek_res.value() == nullptr ||
        !peek_res.value()->IsAppendOnly() ||
        peek_res.value()->pax_ledger_artifact_id == 0) {
      return AppendOnlyCompactionResult{.compacted = false};
    }
    const std::vector<PaxLedgerEntry> active = ledger->GetActiveSegments(
        peek_res.value()->pax_ledger_artifact_id, txn_mgr->CurrentTimestamp());
    if (SelectCompactionSourceSegments(*peek_res.value(), active, force,
                                       min_segments)
            .empty()) {
      return AppendOnlyCompactionResult{.compacted = false};
    }
  }

  for (int attempt = 0; attempt < kMaxAppendOnlyTransitionRetries; ++attempt) {
    if (Status st = check_cancelled(); !st.ok()) {
      return st;
    }

    auto peek_res = catalog->GetTableById(table_id);
    if (!peek_res.ok() || peek_res.value() == nullptr ||
        !peek_res.value()->IsAppendOnly() ||
        peek_res.value()->pax_ledger_artifact_id == 0) {
      return AppendOnlyCompactionResult{.compacted = false};
    }
    const std::shared_ptr<const TableCatalogEntry> peek_tbl = peek_res.value();

    // -------------------------------------------------------------------------
    // Phase 1: Online Selective Compaction (`SUE` MDL + `pin_txn` at `t0`)
    // -------------------------------------------------------------------------
    ScopedTxnAbortGuard pin_guard{txn_mgr, nullptr};
    std::shared_ptr<const TableCatalogEntry> tbl_v1;
    uint64_t artifact_id = 0;
    std::vector<uint64_t> source_segment_ids;
    std::vector<BuiltColdSegment> built_segments;

    {
      const uint64_t p1_owner = txn_mgr->AllocateLockOwnerId();
      ScopedLockOwnerRelease p1_lock_guard{&lock_mgr, p1_owner};
      if (Status st = AcquireCanonicalMdlTargets(
              lock_mgr, BuildPhase1MdlTargets(*peek_tbl), p1_owner, session_pid,
              non_blocking_mdl, lock_timeout_ms, activity);
          !st.ok()) {
        return st;
      }

      auto v1_res = catalog->GetTableById(table_id);
      if (!v1_res.ok() || v1_res.value() == nullptr ||
          !v1_res.value()->IsAppendOnly() ||
          v1_res.value()->pax_ledger_artifact_id == 0) {
        return AppendOnlyCompactionResult{.compacted = false};
      }
      tbl_v1 = v1_res.value();
      if (tbl_v1->schema_name != peek_tbl->schema_name ||
          tbl_v1->table_name != peek_tbl->table_name) {
        continue;
      }
      artifact_id = tbl_v1->pax_ledger_artifact_id;

      pin_guard.txn = txn_mgr->Begin(IsolationLevel::REPEATABLE_READ,
                                     AccessMode::READ_ONLY,
                                     /*deferrable=*/false, session_pid);
      if (pin_guard.txn == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "AppendOnlyStorageManager::CompactAppendOnlySegments: failed to "
            "begin pin_txn");
      }
      const uint64_t t0 = pin_guard.txn->read_ts();

      const std::vector<PaxLedgerEntry> active_at_t0 =
          ledger->GetActiveSegments(artifact_id, t0);
      const bool is_stale_order = IsAnySegmentOrderStale(*tbl_v1, active_at_t0);
      source_segment_ids = SelectCompactionSourceSegments(*tbl_v1, active_at_t0,
                                                          force, min_segments);
      if (source_segment_ids.empty()) {
        return AppendOnlyCompactionResult{.compacted = false};
      }

      const bool has_order = tbl_v1->columnar_options.has_value() &&
                             !tbl_v1->columnar_options->order_by_col_ids.empty();
      size_t source_overlap_pairs = 0;
      if (has_order && !force && !is_stale_order) {
        ankerl::unordered_dense::set<uint64_t> src_id_set(
            source_segment_ids.begin(), source_segment_ids.end());
        std::vector<std::pair<std::string_view, std::string_view>> src_ranges;
        src_ranges.reserve(source_segment_ids.size());
        for (const PaxLedgerEntry& e : active_at_t0) {
          if (src_id_set.contains(e.segment_id)) {
            src_ranges.emplace_back(e.min_order_key, e.max_order_key);
          }
        }
        source_overlap_pairs = CountOverlappingKeyRangePairs(src_ranges);
      }

      ColdSegmentBuildOptions build_opts;
      build_opts.stop_flag = stop_flag;
      build_opts.cancel_check = check_cancelled;

      auto built_res = col_mgr->BuildCompactedSegmentsFromSegmentIds(
          tbl_v1, artifact_id, source_segment_ids, t0,
          /*next_segment_id_io=*/nullptr, build_opts);
      if (!built_res.ok()) {
        return built_res.status();
      }
      built_segments = std::move(built_res).value();

      // Defense-in-depth guard against zero-progress background write
      // amplification: when neither `force` nor `stale_order` requested a full
      // rewrite, skip committing if compaction neither reduced segment count
      // nor reduced `order_by` key-range overlap.
      if (!force && !is_stale_order &&
          built_segments.size() >= source_segment_ids.size()) {
        bool overlap_improved = false;
        if (has_order && source_overlap_pairs > 0) {
          std::vector<std::pair<std::string_view, std::string_view>>
              built_ranges;
          built_ranges.reserve(built_segments.size());
          for (const BuiltColdSegment& seg : built_segments) {
            built_ranges.emplace_back(seg.meta.min_order_key,
                                      seg.meta.max_order_key);
          }
          overlap_improved =
              CountOverlappingKeyRangePairs(built_ranges) < source_overlap_pairs;
        }
        if (!overlap_improved) {
          UnlinkBuiltSegments(built_segments);
          return AppendOnlyCompactionResult{.compacted = false};
        }
      }
    }  // Release Phase-1 `SUE` MDL while keeping `pin_txn` alive!

    MaybeTriggerTestCrashPoint("compaction_phase1_before_commit");
    InvokePhase1CompleteHookIfSet("compact");

    // -------------------------------------------------------------------------
    // Phase 2: Atomic Ledger Swap (`AE` MDL, zero `TableCatalogEntry` mutation)
    // -------------------------------------------------------------------------
    std::shared_ptr<const TableCatalogEntry> parent_peek;
    if (tbl_v1->IsPartitionChild()) {
      auto p_res = catalog->GetTableById(tbl_v1->parent_table_id);
      if (!p_res.ok() || p_res.value() == nullptr) {
        UnlinkBuiltSegments(built_segments);
        return AppendOnlyCompactionResult{.compacted = false};
      }
      parent_peek = p_res.value();
    }

    ScopedTxnAbortGuard switch_guard{
        txn_mgr, txn_mgr->Begin(IsolationLevel::READ_COMMITTED,
                                AccessMode::READ_WRITE, /*deferrable=*/false,
                                session_pid)};
    if (switch_guard.txn == nullptr) {
      UnlinkBuiltSegments(built_segments);
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "AppendOnlyStorageManager::CompactAppendOnlySegments: failed to "
          "begin switch_txn");
    }

    if (Status st = AcquireCanonicalMdlTargets(
            lock_mgr, BuildPhase2MdlTargets(parent_peek.get(), *tbl_v1),
            switch_guard.txn->txn_id(), session_pid, non_blocking_mdl,
            lock_timeout_ms, activity);
        !st.ok()) {
      UnlinkBuiltSegments(built_segments);
      return st;
    }

    auto v2_res = catalog->GetTableById(table_id);
    if (!v2_res.ok() || v2_res.value() == nullptr ||
        !v2_res.value()->IsAppendOnly() ||
        v2_res.value()->pax_ledger_artifact_id != artifact_id) {
      UnlinkBuiltSegments(built_segments);
      return AppendOnlyCompactionResult{.compacted = false};
    }
    const std::shared_ptr<const TableCatalogEntry>& tbl_v2 = v2_res.value();
    if (tbl_v2->schema_name != tbl_v1->schema_name ||
        tbl_v2->table_name != tbl_v1->table_name ||
        tbl_v2->schema_version != tbl_v1->schema_version ||
        tbl_v2->parent_table_id != tbl_v1->parent_table_id ||
        !ColumnarStorageOptionsEqual(*tbl_v1, *tbl_v2)) {
      UnlinkBuiltSegments(built_segments);
      continue;
    }
    if (parent_peek != nullptr) {
      auto pv2_res = catalog->GetTableById(tbl_v2->parent_table_id);
      if (!pv2_res.ok() || pv2_res.value() == nullptr ||
          pv2_res.value()->schema_name != parent_peek->schema_name ||
          pv2_res.value()->table_name != parent_peek->table_name) {
        UnlinkBuiltSegments(built_segments);
        continue;
      }
    }

    // Verify every compacted source segment is still active (`retired_commit_ts
    // == 0`); if a concurrent `TRUNCATE` or peer compaction retired any source
    // segment while Phase-1 ran unlocked, discard cleanly without corruption.
    const std::vector<PaxLedgerEntry> active_now =
        ledger->GetActiveSegments(artifact_id, txn_mgr->CurrentTimestamp());
    ankerl::unordered_dense::set<uint64_t> active_id_set;
    active_id_set.reserve(active_now.size());
    for (const PaxLedgerEntry& e : active_now) {
      active_id_set.insert(e.segment_id);
    }
    bool all_still_active = true;
    for (uint64_t src_id : source_segment_ids) {
      if (!active_id_set.contains(src_id)) {
        all_still_active = false;
        break;
      }
    }
    if (!all_still_active) {
      UnlinkBuiltSegments(built_segments);
      pin_guard.CloseNow();
      return AppendOnlyCompactionResult{.compacted = false};
    }

    // Abort `pin_txn` strictly BEFORE committing `switch_txn`.
    pin_guard.CloseNow();

    // Pure `PaxSegmentLedger` retirement + registration (zero catalog metadata
    // mutation, zero `schema_epoch` bump).
    for (uint64_t src_id : source_segment_ids) {
      switch_guard.txn->ddl_journal().RecordPaxSegmentOp(
          BuildRetireSegmentOp(*tbl_v2, artifact_id, src_id));
    }
    uint64_t total_rows_compacted = 0;
    const uint32_t current_sid = tbl_v2->effective_storage_id();
    for (const BuiltColdSegment& seg : built_segments) {
      total_rows_compacted += seg.meta.total_rows;
      switch_guard.txn->ddl_journal().RecordPaxSegmentOp(
          BuildRegisterSegmentOp(*tbl_v2, current_sid, artifact_id, seg));
    }

    const Status commit_st = txn_mgr->Commit(switch_guard.txn.get(), catalog);
    if (!commit_st.ok()) {
      switch_guard.txn.reset();
      return commit_st;
    }
    switch_guard.txn.reset();

    RSQL_LOG(COLUMNAR, INFO, "append_only_segments_compacted",
             KV("table_id", table_id), KV("table", tbl_v2->table_name),
             KV("artifact_id", artifact_id),
             KV("segments_retired", source_segment_ids.size()),
             KV("segments_written", built_segments.size()),
             KV("rows", total_rows_compacted));

    return AppendOnlyCompactionResult{
        .compacted = true,
        .segments_retired = source_segment_ids.size(),
        .segments_written = built_segments.size(),
        .rows_compacted = total_rows_compacted,
    };
  }

  return Status::Error(
      SqlState::SERIALIZATION_FAILURE,
      "AppendOnlyStorageManager::CompactAppendOnlySegments exceeded retry "
      "limit due to concurrent DDL");
}

AppendOnlyMaintenanceStats AppendOnlyStorageManager::MaintainAllAppendOnlyTables(
    bool force_flush, bool force_compact, bool non_blocking_mdl,
    const std::atomic<bool>* stop_flag) {
  AppendOnlyMaintenanceStats stats;
  if (db_ == nullptr || db_->catalog() == nullptr) {
    return stats;
  }

  SeedNonEmptyStagesOnStartup();

  const std::vector<std::shared_ptr<const TableCatalogEntry>> tables =
      db_->catalog()->ListTables();
  for (const std::shared_ptr<const TableCatalogEntry>& tbl : tables) {
    if (stop_flag != nullptr && stop_flag->load(std::memory_order_acquire)) {
      break;
    }
    if (tbl == nullptr || !tbl->IsAppendOnly()) {
      continue;
    }

    ++stats.tables_checked;
    auto flush_res = FlushStagingToPax(
        tbl->table_id, force_flush, non_blocking_mdl,
        /*activity=*/nullptr, stop_flag);
    if (!flush_res.ok()) {
      if (flush_res.status().sql_state() == SqlState::LOCK_NOT_AVAILABLE) {
        ++stats.tables_skipped_locked;
        continue;
      }
      if (flush_res.status().sql_state() == SqlState::QUERY_CANCELED) {
        break;
      }
      ++stats.errors;
      RSQL_LOG(COLUMNAR, WARN, "append_only_stage_flush_failed",
               KV("table_id", tbl->table_id), KV("table", tbl->table_name),
               KV("sqlstate", flush_res.status().sql_state()),
               KV("msg", flush_res.status().message()));
      continue;
    }
    if (flush_res.value().flushed) {
      ++stats.tables_flushed;
    }

    auto comp_res = CompactAppendOnlySegments(
        tbl->table_id, force_compact, non_blocking_mdl,
        /*activity=*/nullptr, stop_flag);
    if (!comp_res.ok()) {
      if (comp_res.status().sql_state() == SqlState::LOCK_NOT_AVAILABLE) {
        ++stats.tables_skipped_locked;
        continue;
      }
      if (comp_res.status().sql_state() == SqlState::QUERY_CANCELED) {
        break;
      }
      ++stats.errors;
      RSQL_LOG(COLUMNAR, WARN, "append_only_compaction_failed",
               KV("table_id", tbl->table_id), KV("table", tbl->table_name),
               KV("sqlstate", comp_res.status().sql_state()),
               KV("msg", comp_res.status().message()));
      continue;
    }
    if (comp_res.value().compacted) {
      ++stats.tables_compacted;
    }
  }

  return stats;
}

}  // namespace rocksql
