// =============================================================================
// catalog/deferred_drop_queue.cpp — Deferred Physical Data/Index Drop Queue
// =============================================================================

#include "catalog/deferred_drop_queue.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <charconv>
#include <mutex>
#include <string_view>

#include "catalog/catalog_codec.hpp"
#include "common/obs/logging.hpp"
#include "storage/rocks_engine.hpp"

namespace rocksql {
namespace {

bool ParseUnsignedDecimalU64(std::string_view text, uint64_t* out) noexcept {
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

std::string DeferredDropQueue::GcDropKey(uint64_t drop_id) {
  return fmt::format("{}{:020}", kGcDropKeyPrefix, drop_id);
}

Status DeferredDropQueue::LoadFromDisk() {
  if (engine_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeferredDropQueue::LoadFromDisk called with null "
                         "RocksEngine");
  }

  ankerl::unordered_dense::map<uint64_t, DeferredDropEntry> loaded;
  uint64_t max_drop_id = 0;

  const std::string_view prefix(kGcDropKeyPrefix);
  auto iter = engine_->NewSysPrefixIterator(prefix);
  for (iter->Seek(prefix); iter->Valid(); iter->Next()) {
    const std::string_view key = iter->Key();
    if (!key.starts_with(prefix)) {
      break;
    }

    uint64_t parsed_id = 0;
    if (!ParseUnsignedDecimalU64(key.substr(prefix.size()), &parsed_id) ||
        parsed_id == 0) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "DeferredDropQueue: invalid cf_sys key '" + std::string(key) + "'");
    }

    auto dec_res =
        catalog_detail::DeserializeDeferredDropProto(iter->Value(), parsed_id);
    if (!dec_res.ok()) {
      return dec_res.status();
    }

    max_drop_id = std::max(max_drop_id, parsed_id);
    loaded.emplace(parsed_id, std::move(dec_res).value());
  }

  if (Status st = iter->status(); !st.ok()) {
    return st;
  }

  bool has_range_drops = false;
  for (const auto& [drop_id, entry] : loaded) {
    (void)drop_id;
    if (!entry.data_delete_ranges.empty()) {
      has_range_drops = true;
      break;
    }
  }
  const size_t loaded_count = loaded.size();
  {
    std::unique_lock<std::shared_mutex> lock(mu_);
    pending_drops_ = std::move(loaded);
    next_drop_id_.store(max_drop_id + 1, std::memory_order_release);
  }

  if (loaded_count > 0) {
    RSQL_LOG(OPS, INFO, "deferred_drops_recovered", KV("count", loaded_count),
             KV("max_drop_id", max_drop_id),
             KV("has_range_drops", has_range_drops));
  }

  if (has_range_drops) {
    // Wake background GC on startup so any KV range drops persisted before a
    // crash reclaim promptly once `safe_gc_ts >= drop_ts`.
    engine_->NotifyDataRangeDeleted();
  }

  return Status::Ok();
}

Status DeferredDropQueue::StageDeferredDrop(
    uint64_t drop_ts, std::vector<std::pair<std::string, std::string>> ranges,
    StorageWriteBatch* batch, DeferredDropEntry* staged_out,
    std::vector<uint64_t> columnar_replica_ids,
    std::vector<uint64_t> vector_artifact_ids,
    std::vector<uint64_t> text_artifact_ids) {
  if (batch == nullptr || staged_out == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeferredDropQueue::StageDeferredDrop null argument");
  }

  DeferredDropEntry entry;
  entry.drop_id = AllocateDropId();
  entry.drop_ts = drop_ts;
  entry.data_delete_ranges = std::move(ranges);
  entry.columnar_replica_ids = std::move(columnar_replica_ids);
  entry.vector_artifact_ids = std::move(vector_artifact_ids);
  entry.text_artifact_ids = std::move(text_artifact_ids);

  auto encoded = catalog_detail::SerializeDeferredDropProto(entry);
  if (!encoded.ok()) {
    return encoded.status();
  }

  batch->PutSys(GcDropKey(entry.drop_id), encoded.value());
  *staged_out = std::move(entry);
  return Status::Ok();
}

void DeferredDropQueue::OnCommitted(DeferredDropEntry entry) {
  std::unique_lock<std::shared_mutex> lock(mu_);
  pending_drops_.emplace(entry.drop_id, std::move(entry));
}

void DeferredDropQueue::SetColumnarDropCallback(
    std::function<void(uint64_t)> cb) {
  std::lock_guard<std::mutex> lock(callback_mu_);
  columnar_drop_cb_ = std::move(cb);
}

void DeferredDropQueue::SetVectorIndexDropCallback(
    std::function<void(uint64_t)> cb) {
  std::lock_guard<std::mutex> lock(callback_mu_);
  vector_drop_cb_ = std::move(cb);
}

void DeferredDropQueue::SetTextIndexDropCallback(
    std::function<void(uint64_t)> cb) {
  std::lock_guard<std::mutex> lock(callback_mu_);
  text_drop_cb_ = std::move(cb);
}

Result<ReclaimedDropResult> DeferredDropQueue::Reclaim(uint64_t safe_gc_ts) {
  if (engine_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeferredDropQueue::Reclaim called with null "
                         "RocksEngine");
  }

  // Phase 1: Snapshot all deferred drop records eligible for physical purge
  // (`drop_ts <= safe_gc_ts`) under shared `mu_`.
  std::vector<DeferredDropEntry> eligible;
  {
    std::shared_lock<std::shared_mutex> lock(mu_);
    for (const auto& [drop_id, entry] : pending_drops_) {
      (void)drop_id;
      if (entry.drop_ts <= safe_gc_ts) {
        eligible.push_back(entry);
      }
    }
  }

  if (eligible.empty()) {
    return ReclaimedDropResult{};
  }

  // Phase 2: Release `mu_` strictly BEFORE issuing RocksDB `WriteBatch` I/O so
  // concurrent readers and unrelated DDL commits never stall. Putting UDT
  // `DeleteRangeUdt` (when present) and `DeleteSys("gc_drop:<id>")` in ONE
  // atomic batch guarantees crash atomicity across WAL recovery; columnar
  // directory unlinking runs strictly AFTER the batch commits.
  const uint64_t delete_ts = std::max(safe_gc_ts, engine_->FullHistoryTsLow());

  std::vector<std::pair<std::string, std::string>> reclaimed_ranges;
  std::vector<uint64_t> reclaimed_columnar_ids;
  std::vector<uint64_t> reclaimed_vector_ids;
  std::vector<uint64_t> reclaimed_text_ids;
  StorageWriteBatch batch = engine_->NewWriteBatch();
  for (DeferredDropEntry& entry : eligible) {
    for (auto& [start, end] : entry.data_delete_ranges) {
      batch.DeleteRangeUdt(start, end, delete_ts);
      reclaimed_ranges.emplace_back(std::move(start), std::move(end));
    }
    for (uint64_t rid : entry.columnar_replica_ids) {
      reclaimed_columnar_ids.push_back(rid);
    }
    for (uint64_t aid : entry.vector_artifact_ids) {
      reclaimed_vector_ids.push_back(aid);
    }
    for (uint64_t aid : entry.text_artifact_ids) {
      reclaimed_text_ids.push_back(aid);
    }
    batch.DeleteSys(GcDropKey(entry.drop_id));
  }

  if (Status st = engine_->WriteBatch(&batch, /*sync_wal=*/false); !st.ok()) {
    return st;
  }

  // Signal `RocksEngine::ddl_delete_gen_` ONLY when physical `DeleteRange`
  // tombstones actually entered `cf_data` / `cf_index` (skipping columnar-only
  // drops so background GC does not trigger redundant KV compactions).
  if (!reclaimed_ranges.empty()) {
    engine_->NotifyDataRangeDeleted();
  }

  // Phase 3: Remove reclaimed entries from `pending_drops_` after durable write.
  {
    std::unique_lock<std::shared_mutex> lock(mu_);
    for (const DeferredDropEntry& entry : eligible) {
      pending_drops_.erase(entry.drop_id);
    }
  }

  // Phase 4: Invoke sidecar directory drop callbacks strictly AFTER the
  // `DeleteSys("gc_drop:<id>")` WriteBatch committed and with zero locks held.
  if (!reclaimed_columnar_ids.empty()) {
    std::function<void(uint64_t)> cb;
    {
      std::lock_guard<std::mutex> lock(callback_mu_);
      cb = columnar_drop_cb_;
    }
    if (cb) {
      for (uint64_t rid : reclaimed_columnar_ids) {
        cb(rid);
      }
    } else {
      RSQL_LOG(COLUMNAR, WARN, "deferred_drop_columnar_callback_unset",
               KV("count", reclaimed_columnar_ids.size()),
               KV("safe_gc_ts", safe_gc_ts));
    }
  }

  if (!reclaimed_vector_ids.empty()) {
    std::function<void(uint64_t)> cb;
    {
      std::lock_guard<std::mutex> lock(callback_mu_);
      cb = vector_drop_cb_;
    }
    if (cb) {
      for (uint64_t aid : reclaimed_vector_ids) {
        cb(aid);
      }
    } else {
      RSQL_LOG(OPS, WARN, "deferred_drop_vector_callback_unset",
               KV("count", reclaimed_vector_ids.size()),
               KV("safe_gc_ts", safe_gc_ts));
    }
  }

  if (!reclaimed_text_ids.empty()) {
    std::function<void(uint64_t)> cb;
    {
      std::lock_guard<std::mutex> lock(callback_mu_);
      cb = text_drop_cb_;
    }
    if (cb) {
      for (uint64_t aid : reclaimed_text_ids) {
        cb(aid);
      }
    } else {
      RSQL_LOG(OPS, WARN, "deferred_drop_text_callback_unset",
               KV("count", reclaimed_text_ids.size()),
               KV("safe_gc_ts", safe_gc_ts));
    }
  }

  ReclaimedDropResult result;
  result.reclaimed_entries = eligible.size();
  result.ranges = std::move(reclaimed_ranges);
  result.columnar_replica_ids = std::move(reclaimed_columnar_ids);
  result.vector_artifact_ids = std::move(reclaimed_vector_ids);
  result.text_artifact_ids = std::move(reclaimed_text_ids);
  return result;
}

uint64_t DeferredDropQueue::MaxColumnarReplicaId() const {
  std::shared_lock<std::shared_mutex> lock(mu_);
  uint64_t max_rid = 0;
  for (const auto& [drop_id, entry] : pending_drops_) {
    (void)drop_id;
    for (uint64_t rid : entry.columnar_replica_ids) {
      max_rid = std::max(max_rid, rid);
    }
  }
  return max_rid;
}

uint64_t DeferredDropQueue::MaxVectorArtifactId() const {
  std::shared_lock<std::shared_mutex> lock(mu_);
  uint64_t max_aid = 0;
  for (const auto& [drop_id, entry] : pending_drops_) {
    (void)drop_id;
    for (uint64_t aid : entry.vector_artifact_ids) {
      max_aid = std::max(max_aid, aid);
    }
  }
  return max_aid;
}

uint64_t DeferredDropQueue::MaxTextArtifactId() const {
  std::shared_lock<std::shared_mutex> lock(mu_);
  uint64_t max_aid = 0;
  for (const auto& [drop_id, entry] : pending_drops_) {
    (void)drop_id;
    for (uint64_t aid : entry.text_artifact_ids) {
      max_aid = std::max(max_aid, aid);
    }
  }
  return max_aid;
}

size_t DeferredDropQueue::PendingCount() const {
  std::shared_lock<std::shared_mutex> lock(mu_);
  return pending_drops_.size();
}

bool DeferredDropQueue::HasReclaimable(uint64_t safe_gc_ts) const {
  std::shared_lock<std::shared_mutex> lock(mu_);
  for (const auto& [drop_id, entry] : pending_drops_) {
    (void)drop_id;
    if (entry.drop_ts <= safe_gc_ts) {
      return true;
    }
  }
  return false;
}

}  // namespace rocksql
