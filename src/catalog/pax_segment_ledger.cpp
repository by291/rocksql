// =============================================================================
// catalog/pax_segment_ledger.cpp — Authoritative `cf_sys` PAX Segment Ledger
// =============================================================================

#include "catalog/pax_segment_ledger.hpp"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <mutex>
#include <utility>

#include "catalog/catalog_codec.hpp"
#include "common/obs/logging.hpp"
#include "storage/rocks_engine.hpp"

namespace rocksql {
namespace {

[[nodiscard]] PaxLedgerEntry BuildEntryFromRegisterOp(
    const StagedPaxSegmentOp& op, uint64_t commit_ts) {
  PaxLedgerEntry entry;
  entry.artifact_id = op.artifact_id;
  entry.segment_id = op.segment_id;
  entry.table_id = op.table_id;
  entry.storage_id = op.storage_id;
  entry.pax_filename = op.pax_filename;
  entry.row_count = op.row_count;
  entry.file_size_bytes = op.file_size_bytes;
  entry.created_commit_ts = commit_ts;
  entry.retired_commit_ts = 0;
  entry.is_sorted = op.is_sorted;
  entry.uses_ledger_commit_ts = op.uses_ledger_commit_ts;
  entry.order_by_col_id = op.order_by_col_id;
  entry.min_order_key = op.min_order_key;
  entry.max_order_key = op.max_order_key;
  entry.schema_version = op.schema_version;
  return entry;
}

// Inserts `entry` into a segment_id-sorted vector (replacing in-place if the
// same `segment_id` already exists).
void UpsertSortedSegment(std::vector<PaxLedgerEntry>* vec,
                         PaxLedgerEntry entry) {
  auto it = std::lower_bound(vec->begin(), vec->end(), entry.segment_id,
                             [](const PaxLedgerEntry& e, uint64_t seg_id) {
                               return e.segment_id < seg_id;
                             });
  if (it != vec->end() && it->segment_id == entry.segment_id) {
    *it = std::move(entry);
  } else {
    vec->insert(it, std::move(entry));
  }
}

[[nodiscard]] const PaxLedgerEntry* FindSegmentInSorted(
    const std::vector<PaxLedgerEntry>& vec, uint64_t segment_id) noexcept {
  auto it = std::lower_bound(vec.begin(), vec.end(), segment_id,
                             [](const PaxLedgerEntry& e, uint64_t seg_id) {
                               return e.segment_id < seg_id;
                             });
  if (it != vec.end() && it->segment_id == segment_id) {
    return &(*it);
  }
  return nullptr;
}

[[nodiscard]] PaxLedgerEntry* FindSegmentInSortedMut(
    std::vector<PaxLedgerEntry>* vec, uint64_t segment_id) noexcept {
  auto it = std::lower_bound(vec->begin(), vec->end(), segment_id,
                             [](const PaxLedgerEntry& e, uint64_t seg_id) {
                               return e.segment_id < seg_id;
                             });
  if (it != vec->end() && it->segment_id == segment_id) {
    return &(*it);
  }
  return nullptr;
}

}  // namespace

std::string PaxSegmentLedger::EncodeKey(uint64_t artifact_id,
                                        uint64_t segment_id) {
  char buf[64];
  const int n = std::snprintf(buf, sizeof(buf), "pax_seg:%020llu:%020llu",
                              static_cast<unsigned long long>(artifact_id),
                              static_cast<unsigned long long>(segment_id));
  return std::string(buf, static_cast<size_t>(n));
}

bool PaxSegmentLedger::ParseKey(std::string_view key, uint64_t* artifact_id_out,
                                uint64_t* segment_id_out) noexcept {
  if (!key.starts_with(kKeyPrefix)) {
    return false;
  }
  const std::string_view rest = key.substr(kKeyPrefix.size());
  const size_t sep = rest.find(':');
  if (sep == std::string_view::npos || sep == 0 || sep + 1 >= rest.size()) {
    return false;
  }

  const std::string_view art_sv = rest.substr(0, sep);
  const std::string_view seg_sv = rest.substr(sep + 1);
  uint64_t art_id = 0;
  uint64_t seg_id = 0;

  const auto r1 =
      std::from_chars(art_sv.data(), art_sv.data() + art_sv.size(), art_id);
  if (r1.ec != std::errc{} || r1.ptr != art_sv.data() + art_sv.size() ||
      art_id == 0) {
    return false;
  }

  const auto r2 =
      std::from_chars(seg_sv.data(), seg_sv.data() + seg_sv.size(), seg_id);
  if (r2.ec != std::errc{} || r2.ptr != seg_sv.data() + seg_sv.size() ||
      seg_id == 0) {
    return false;
  }

  if (artifact_id_out != nullptr) {
    *artifact_id_out = art_id;
  }
  if (segment_id_out != nullptr) {
    *segment_id_out = seg_id;
  }
  return true;
}

Status PaxSegmentLedger::Load() {
  if (engine_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PaxSegmentLedger::Load called with null RocksEngine");
  }

  std::array<
      ankerl::unordered_dense::map<uint64_t, std::vector<PaxLedgerEntry>>,
      kNumStripes>
      loaded;
  size_t total_entries = 0;

  auto iter = engine_->NewSysPrefixIterator(kKeyPrefix);
  for (iter->Seek(kKeyPrefix); iter->Valid(); iter->Next()) {
    const std::string_view key = iter->Key();
    if (!key.starts_with(kKeyPrefix)) {
      break;
    }

    uint64_t artifact_id = 0;
    uint64_t segment_id = 0;
    if (!ParseKey(key, &artifact_id, &segment_id)) {
      return Status::Error(
          SqlState::DATA_CORRUPTED,
          "PaxSegmentLedger::Load: corrupt cf_sys ledger key '" +
              std::string(key) + "'");
    }

    auto entry_res = catalog_detail::DeserializePaxLedgerEntryProto(
        iter->Value(), artifact_id, segment_id);
    if (!entry_res.ok()) {
      return entry_res.status();
    }

    UpsertSortedSegment(&loaded[StripeIndex(artifact_id)][artifact_id],
                        std::move(entry_res).value());
    ++total_entries;
  }
  if (Status st = iter->status(); !st.ok()) {
    return st;
  }

  for (size_t i = 0; i < kNumStripes; ++i) {
    std::unique_lock<std::shared_mutex> lk(stripes_[i].mu);
    stripes_[i].by_artifact = std::move(loaded[i]);
  }

  if (total_entries > 0) {
    RSQL_LOG(OPS, INFO, "pax_segment_ledger_loaded",
             KV("entries", total_entries));
  }
  return Status::Ok();
}

uint64_t PaxSegmentLedger::MaxSegmentId() const noexcept {
  uint64_t max_id = 0;
  for (size_t i = 0; i < kNumStripes; ++i) {
    std::shared_lock<std::shared_mutex> lk(stripes_[i].mu);
    for (const auto& [artifact_id, entries] : stripes_[i].by_artifact) {
      (void)artifact_id;
      if (!entries.empty() && entries.back().segment_id > max_id) {
        max_id = entries.back().segment_id;
      }
    }
  }
  return max_id;
}

std::vector<PaxLedgerEntry> PaxSegmentLedger::GetActiveSegments(
    uint64_t artifact_id, uint64_t read_ts) const {
  if (artifact_id == 0) {
    return {};
  }

  std::vector<PaxLedgerEntry> out;
  const Stripe& stripe = stripes_[StripeIndex(artifact_id)];
  std::shared_lock<std::shared_mutex> lk(stripe.mu);
  const auto it = stripe.by_artifact.find(artifact_id);
  if (it == stripe.by_artifact.end()) {
    return out;
  }

  out.reserve(it->second.size());
  for (const PaxLedgerEntry& entry : it->second) {
    if (entry.created_commit_ts <= read_ts &&
        (entry.retired_commit_ts == 0 || entry.retired_commit_ts > read_ts)) {
      out.push_back(entry);
    }
  }
  return out;
}

std::vector<PaxLedgerEntry> PaxSegmentLedger::GetAllEntries(
    uint64_t artifact_id) const {
  if (artifact_id == 0) {
    return {};
  }

  const Stripe& stripe = stripes_[StripeIndex(artifact_id)];
  std::shared_lock<std::shared_mutex> lk(stripe.mu);
  const auto it = stripe.by_artifact.find(artifact_id);
  if (it == stripe.by_artifact.end()) {
    return {};
  }
  return it->second;
}

std::vector<uint64_t> PaxSegmentLedger::GetAllArtifactIds() const {
  std::vector<uint64_t> ids;
  for (size_t i = 0; i < kNumStripes; ++i) {
    std::shared_lock<std::shared_mutex> lk(stripes_[i].mu);
    for (const auto& [artifact_id, entries] : stripes_[i].by_artifact) {
      if (!entries.empty()) {
        ids.push_back(artifact_id);
      }
    }
  }
  std::sort(ids.begin(), ids.end());
  return ids;
}

size_t PaxSegmentLedger::ActiveSegmentCount(uint64_t artifact_id) const {
  if (artifact_id == 0) {
    return 0;
  }

  const Stripe& stripe = stripes_[StripeIndex(artifact_id)];
  std::shared_lock<std::shared_mutex> lk(stripe.mu);
  const auto it = stripe.by_artifact.find(artifact_id);
  if (it == stripe.by_artifact.end()) {
    return 0;
  }

  size_t count = 0;
  for (const PaxLedgerEntry& entry : it->second) {
    if (entry.retired_commit_ts == 0) {
      ++count;
    }
  }
  return count;
}

Status PaxSegmentLedger::StageOpsIntoBatch(
    std::span<const StagedPaxSegmentOp> ops, uint64_t commit_ts,
    StorageWriteBatch* batch) const {
  if (ops.empty()) {
    return Status::Ok();
  }
  if (batch == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PaxSegmentLedger::StageOpsIntoBatch called with null batch");
  }

  // Coalesce intra-batch `REGISTER_SEGMENT` + `RETIRE_SEGMENT` pairs on the
  // same `(artifact_id, segment_id)` (e.g., same-txn bulk load + truncate).
  struct PairHash {
    size_t operator()(const std::pair<uint64_t, uint64_t>& p) const noexcept {
      return ankerl::unordered_dense::hash<uint64_t>{}(p.first) ^
             (ankerl::unordered_dense::hash<uint64_t>{}(p.second) *
              0x9E3779B97F4A7C15ULL);
    }
  };
  ankerl::unordered_dense::map<std::pair<uint64_t, uint64_t>, PaxLedgerEntry,
                               PairHash>
      staged_by_pair;
  ankerl::unordered_dense::set<std::pair<uint64_t, uint64_t>, PairHash>
      cancelled_pairs;

  for (const StagedPaxSegmentOp& op : ops) {
    if (op.artifact_id == 0 || op.segment_id == 0) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PaxSegmentLedger: staged op has zero artifact_id or segment_id");
    }

    const std::pair<uint64_t, uint64_t> key_pair{op.artifact_id, op.segment_id};
    const Stripe& stripe = stripes_[StripeIndex(op.artifact_id)];

    if (op.op == PaxLedgerOpKind::REGISTER_SEGMENT) {
      if (op.pax_filename.empty()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PaxSegmentLedger: REGISTER_SEGMENT op has empty pax_filename");
      }
      if (staged_by_pair.contains(key_pair) ||
          cancelled_pairs.contains(key_pair)) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PaxSegmentLedger: duplicate REGISTER_SEGMENT for same segment_id");
      }

      {
        std::shared_lock<std::shared_mutex> lk(stripe.mu);
        if (const auto it = stripe.by_artifact.find(op.artifact_id);
            it != stripe.by_artifact.end() &&
            FindSegmentInSorted(it->second, op.segment_id) != nullptr) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "PaxSegmentLedger: segment_id already registered in ledger");
        }
      }

      staged_by_pair.emplace(key_pair, BuildEntryFromRegisterOp(op, commit_ts));
      continue;
    }

    // `RETIRE_SEGMENT`: if registered earlier in this same batch, cancel both
    // cleanly; otherwise verify the committed entry is still active (`== 0`).
    if (const auto sit = staged_by_pair.find(key_pair);
        sit != staged_by_pair.end()) {
      if (sit->second.retired_commit_ts != 0) {
        return Status::Error(
            SqlState::SERIALIZATION_FAILURE,
            "could not serialize access due to duplicate segment retirement");
      }
      staged_by_pair.erase(sit);
      cancelled_pairs.insert(key_pair);
      continue;
    }
    if (cancelled_pairs.contains(key_pair)) {
      return Status::Error(
          SqlState::SERIALIZATION_FAILURE,
          "could not serialize access due to duplicate segment retirement");
    }

    PaxLedgerEntry existing;
    {
      std::shared_lock<std::shared_mutex> lk(stripe.mu);
      const auto it = stripe.by_artifact.find(op.artifact_id);
      const PaxLedgerEntry* found =
          (it != stripe.by_artifact.end())
              ? FindSegmentInSorted(it->second, op.segment_id)
              : nullptr;
      if (found == nullptr || found->retired_commit_ts != 0) {
        return Status::Error(
            SqlState::SERIALIZATION_FAILURE,
            "could not serialize access due to concurrent PAX segment "
            "retirement");
      }
      existing = *found;
    }

    existing.retired_commit_ts = commit_ts;
    staged_by_pair.emplace(key_pair, std::move(existing));
  }

  // Emit `cf_sys` writes in deterministic `(artifact_id, segment_id)` order.
  std::vector<const PaxLedgerEntry*> ordered;
  ordered.reserve(staged_by_pair.size());
  for (const auto& [kp, entry] : staged_by_pair) {
    (void)kp;
    ordered.push_back(&entry);
  }
  std::sort(ordered.begin(), ordered.end(),
            [](const PaxLedgerEntry* a, const PaxLedgerEntry* b) {
              if (a->artifact_id != b->artifact_id) {
                return a->artifact_id < b->artifact_id;
              }
              return a->segment_id < b->segment_id;
            });

  for (const PaxLedgerEntry* entry : ordered) {
    auto encoded = catalog_detail::SerializePaxLedgerEntryProto(*entry);
    if (!encoded.ok()) {
      return encoded.status();
    }
    batch->PutSys(EncodeKey(entry->artifact_id, entry->segment_id),
                  encoded.value());
  }
  return Status::Ok();
}

void PaxSegmentLedger::PublishCommittedOps(
    std::span<const StagedPaxSegmentOp> ops, uint64_t commit_ts) {
  if (ops.empty()) {
    return;
  }

  // Group ops by stripe index and acquire affected stripes in strictly
  // ascending stripe order to preserve a cycle-free leaf lock DAG.
  std::vector<size_t> stripe_indices;
  stripe_indices.reserve(ops.size());
  for (const StagedPaxSegmentOp& op : ops) {
    if (op.artifact_id != 0 && op.segment_id != 0) {
      stripe_indices.push_back(StripeIndex(op.artifact_id));
    }
  }
  std::sort(stripe_indices.begin(), stripe_indices.end());
  stripe_indices.erase(
      std::unique(stripe_indices.begin(), stripe_indices.end()),
      stripe_indices.end());

  std::vector<std::unique_lock<std::shared_mutex>> locks;
  locks.reserve(stripe_indices.size());
  for (size_t idx : stripe_indices) {
    locks.emplace_back(stripes_[idx].mu);
  }

  // Mirror `StageOpsIntoBatch` intra-batch REGISTER+RETIRE cancellation so the
  // in-memory index remains bit-identical to `cf_sys`.
  struct PairHash {
    size_t operator()(const std::pair<uint64_t, uint64_t>& p) const noexcept {
      return ankerl::unordered_dense::hash<uint64_t>{}(p.first) ^
             (ankerl::unordered_dense::hash<uint64_t>{}(p.second) *
              0x9E3779B97F4A7C15ULL);
    }
  };
  ankerl::unordered_dense::set<std::pair<uint64_t, uint64_t>, PairHash>
      registered_this_batch;

  for (const StagedPaxSegmentOp& op : ops) {
    if (op.artifact_id == 0 || op.segment_id == 0) {
      continue;
    }

    Stripe& stripe = stripes_[StripeIndex(op.artifact_id)];
    const std::pair<uint64_t, uint64_t> key_pair{op.artifact_id, op.segment_id};

    if (op.op == PaxLedgerOpKind::REGISTER_SEGMENT) {
      UpsertSortedSegment(&stripe.by_artifact[op.artifact_id],
                          BuildEntryFromRegisterOp(op, commit_ts));
      registered_this_batch.insert(key_pair);
    } else {
      auto it = stripe.by_artifact.find(op.artifact_id);
      if (it == stripe.by_artifact.end()) {
        continue;
      }
      if (registered_this_batch.contains(key_pair)) {
        auto& vec = it->second;
        auto vit =
            std::lower_bound(vec.begin(), vec.end(), op.segment_id,
                             [](const PaxLedgerEntry& e, uint64_t seg_id) {
                               return e.segment_id < seg_id;
                             });
        if (vit != vec.end() && vit->segment_id == op.segment_id) {
          vec.erase(vit);
        }
        if (vec.empty()) {
          stripe.by_artifact.erase(it);
        }
      } else if (PaxLedgerEntry* existing =
                     FindSegmentInSortedMut(&it->second, op.segment_id);
                 existing != nullptr) {
        existing->retired_commit_ts = commit_ts;
      }
    }
  }
}

Result<size_t> PaxSegmentLedger::ReclaimRetiredSegments(
    uint64_t safe_gc_ts,
    const std::function<void(uint64_t artifact_id, uint64_t segment_id,
                             std::string_view pax_filename)>& unlink_cb,
    bool reclaim_all_retired) {
  if (engine_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PaxSegmentLedger::ReclaimRetiredSegments called with null engine");
  }

  struct ReclaimCandidate {
    uint64_t artifact_id = 0;
    uint64_t segment_id = 0;
    std::string pax_filename;
  };
  std::vector<ReclaimCandidate> victims;

  // Step 1: Collect reclaimable retired entries under brief leaf shared locks
  // (zero disk I/O while holding any stripe lock).
  for (size_t i = 0; i < kNumStripes; ++i) {
    std::shared_lock<std::shared_mutex> lk(stripes_[i].mu);
    for (const auto& [artifact_id, entries] : stripes_[i].by_artifact) {
      for (const PaxLedgerEntry& entry : entries) {
        const bool eligible =
            entry.retired_commit_ts > 0 &&
            (reclaim_all_retired || entry.retired_commit_ts <= safe_gc_ts);
        if (eligible) {
          victims.push_back(ReclaimCandidate{
              artifact_id,
              entry.segment_id,
              entry.pax_filename,
          });
        }
      }
    }
  }

  if (victims.empty()) {
    return size_t{0};
  }

  // Step 2: Durably delete all victim `cf_sys` keys BEFORE unlinking physical
  // `.pax` files so a crash mid-reclaim can never leave a committed ledger
  // entry pointing at a missing file.
  StorageWriteBatch del_batch = engine_->NewWriteBatch();
  for (const ReclaimCandidate& v : victims) {
    del_batch.DeleteSys(EncodeKey(v.artifact_id, v.segment_id));
  }
  if (Status st = engine_->WriteBatch(&del_batch, sync_wal_); !st.ok()) {
    return st;
  }

  // Step 3: Remove purged entries from the in-memory stripes (one stripe at a
  // time, ascending order).
  std::sort(victims.begin(), victims.end(),
            [](const ReclaimCandidate& a, const ReclaimCandidate& b) {
              const size_t sa = StripeIndex(a.artifact_id);
              const size_t sb = StripeIndex(b.artifact_id);
              if (sa != sb) {
                return sa < sb;
              }
              if (a.artifact_id != b.artifact_id) {
                return a.artifact_id < b.artifact_id;
              }
              return a.segment_id < b.segment_id;
            });

  size_t pos = 0;
  while (pos < victims.size()) {
    const size_t stripe_idx = StripeIndex(victims[pos].artifact_id);
    size_t end = pos + 1;
    while (end < victims.size() &&
           StripeIndex(victims[end].artifact_id) == stripe_idx) {
      ++end;
    }

    {
      std::unique_lock<std::shared_mutex> lk(stripes_[stripe_idx].mu);
      for (size_t j = pos; j < end; ++j) {
        const ReclaimCandidate& v = victims[j];
        auto it = stripes_[stripe_idx].by_artifact.find(v.artifact_id);
        if (it == stripes_[stripe_idx].by_artifact.end()) {
          continue;
        }
        auto& vec = it->second;
        auto vit =
            std::lower_bound(vec.begin(), vec.end(), v.segment_id,
                             [](const PaxLedgerEntry& e, uint64_t seg_id) {
                               return e.segment_id < seg_id;
                             });
        if (vit != vec.end() && vit->segment_id == v.segment_id) {
          vec.erase(vit);
        }
        if (vec.empty()) {
          stripes_[stripe_idx].by_artifact.erase(it);
        }
      }
    }
    pos = end;
  }

  // Step 4: Invoke physical file unlink callback strictly OUTSIDE all locks.
  if (unlink_cb) {
    for (const ReclaimCandidate& v : victims) {
      unlink_cb(v.artifact_id, v.segment_id, v.pax_filename);
    }
  }

  RSQL_LOG(OPS, INFO, "pax_segment_ledger_reclaimed",
           KV("reclaimed_segments", victims.size()),
           KV("safe_gc_ts", safe_gc_ts),
           KV("reclaim_all_retired", reclaim_all_retired));
  return victims.size();
}

bool PaxSegmentLedger::HasReclaimableRetired(uint64_t safe_gc_ts) const {
  for (const Stripe& stripe : stripes_) {
    std::shared_lock<std::shared_mutex> lk(stripe.mu);
    for (const auto& [artifact_id, entries] : stripe.by_artifact) {
      (void)artifact_id;
      for (const PaxLedgerEntry& entry : entries) {
        if (entry.retired_commit_ts > 0 &&
            entry.retired_commit_ts <= safe_gc_ts) {
          return true;
        }
      }
    }
  }
  return false;
}

std::vector<StagedPaxSegmentOp> PaxSegmentLedger::BuildRetireAllOpsForArtifact(
    uint64_t artifact_id) const {
  if (artifact_id == 0) {
    return {};
  }

  std::vector<StagedPaxSegmentOp> out;
  const Stripe& stripe = stripes_[StripeIndex(artifact_id)];
  std::shared_lock<std::shared_mutex> lk(stripe.mu);
  const auto it = stripe.by_artifact.find(artifact_id);
  if (it == stripe.by_artifact.end()) {
    return out;
  }

  for (const PaxLedgerEntry& entry : it->second) {
    if (entry.retired_commit_ts != 0) {
      continue;
    }
    StagedPaxSegmentOp op;
    op.op = PaxLedgerOpKind::RETIRE_SEGMENT;
    op.artifact_id = entry.artifact_id;
    op.segment_id = entry.segment_id;
    op.table_id = entry.table_id;
    op.storage_id = entry.storage_id;
    op.pax_filename = entry.pax_filename;
    out.push_back(std::move(op));
  }
  return out;
}

}  // namespace rocksql
